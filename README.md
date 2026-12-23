# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-23 | 今日论文总数: 873

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. Online Conformal Risk Control with Regret Guarantees via Constrained Online Optimization

**arXiv ID:** 2612.35662 | [PDF](https://arxiv.org/pdf/2612.35662v1)

**作者:** Christopher Yeh `[一作]` (Harvard University), Adam Wierman `[通讯]` (California Institute of Technology)

**通讯引用:** 14184 | [OpenAlex ID](https://openalex.org/A5062565732)

**关键词:** `Machine Learning` `Optimization` `Safty and Privacy` `Sequential`

本文研究共形风险约束下的在线决策问题，即决策必须在可能存在的对抗性分布偏移下仍然保持安全。现有的在线共形预测与在线共形风险控制方法虽能对错误覆盖率或安全损失给出长期保证，但通常未考虑用于实现这些保证的决策本身的质量。作者为决策质量引入了一个显式目标，即他们所称的"决策遗憾"（decision regret），并通过将风险控制视为约束条件、同时优化决策质量，把在线共形风险控制与约束在线优化联系起来。对于凸的决策损失和安全损失，该方法可同时给出次线性的决策遗憾保证与长期安全保证。作者进一步设计了能够处理单调、甚至可能不连续的安全损失（包括共形预测中常见的指示型损失）的算法，并证明所得到的决策遗憾与安全保证可推广至经优化的确定性等价风险度量，例如条件风险价值（CVaR）。在若干在线决策任务上的实验表明，显式优化决策质量可在维持长期风险控制的同时显著降低成本。

---

## 2. Language-model agents trained on expert analyses reconstruct coherent X-ray diffraction data

**arXiv ID:** 2612.35577 | [PDF](https://arxiv.org/pdf/2612.35577v1)

**作者:** David Simonne `[一作]` (European Synchrotron), Steven J. Leake `[通讯]` (European Synchrotron)

**通讯引用:** 3265 | [OpenAlex ID](https://openalex.org/A5071059769)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Image` `Physics Related`

相干X射线衍射成像技术能够以纳米级空间分辨率绘制晶体内部的应变分布，但其分析依赖于由专家指导的非凸相位恢复流程，每个数据集都需要对算法链和候选解进行细致调优。本工作表明，训练可以为语言模型智能体提供判断力，使其借助"技能"——从监督分析中提炼出的稳健流程——达到专家级水平。在ESRF束线站ID01训练的智能体能够重建完整的相干衍射成像数据集，而专家本人在不做逐次扫描决策的情况下，其算法序列仅能解决四分之一的应变扫描。一个仅获得这些技能的新智能体可以从头重复该分析，在其成功求解的扫描上，其结果与训练智能体的精调结果几乎同样接近，所需计算资源为14.6个GPU小时，而整个训练分析过程为112个GPU小时。该智能体现已部署供束线站用户使用，用户的反馈将进一步扩展其技能。

---

## 3. What the Weights Say and What the Model Knows

**arXiv ID:** 2612.35664 | [PDF](https://arxiv.org/pdf/2612.35664v1)

**作者:** Roy Abel `[一作]` (Weizmann Institute of Science), Shimon Ullman `[通讯]` (Weizmann Institute of Science)

**通讯引用:** 24421 | [OpenAlex ID](https://openalex.org/A5076637753)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文研究了将文档编译为冻结语言模型上的低秩适配器（LoRA）的超网络究竟存储了什么，同时在受控文档上测量其权重空间几何结构与行为输出。在适配器权重上，余弦相似度将单事实编辑排在同一事实的改写之前（即认为前者更接近原文档），对于共享基核心（shared-basis core）和官方 Doc-to-LoRA 检查点，改写更接近原文档的概率均为 0.000，而句子嵌入基线为 0.133。然而，在考察答案分布时，这种权重空间的排序发生了反转：改写的概率为 0.999（核心）和 1.000（Doc-to-LoRA）时比单事实编辑更接近，表明行为函数对语义等价内容的处理方式与权重几何结构不同。所安装的功能支持问答，并能取得将文档直接放入提示中所得收益的约一半；改变某一属性会切换该特定答案而不影响其他答案，而改变模板或实体名称则不会产生这种选择性切换。共享基核心每篇文档存储的数值比 Doc-to-LoRA 少 180 倍，但在训练分布之外并未表现更优，且将多个适配器相加的效果仍远低于上下文内阅读性能。作者得出结论：摊销式文档适配器构成了一种实现属性—值记忆的措辞空间，凸显了权重所编码的内容与模型所能实现的功能之间的分离。

---

## 4. The Pixel Tax for Vision-Language Models

**arXiv ID:** 2612.35654 | [PDF](https://arxiv.org/pdf/2612.35654v1)

**作者:** Xujun Che `[一作]` (University of North Carolina at Charlotte), Depeng Xu `[通讯]` (University of North Carolina at Charlotte)

**通讯引用:** 2318 | [OpenAlex ID](https://openalex.org/A5100730268)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Data-Centric Learning` `Safty and Privacy` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

本文通过提出"可读字号"（legibility size）这一概念，研究了视觉语言模型阅读不同文字系统的成本，该概念定义为模型在某种语言上达到其可达准确率90%时所需的字号，并通过心理测量曲线在四个模型和21种文字系统中的30种语言变体上进行测量。作者发现，当以可读字号计价时，像素成本的不平等程度远超固定字号下所呈现的情形：对于成本随页面面积增长的模型，跨语言的不平等程度增加了2.6至3.3倍，而几乎所有看似比英文更便宜的文字系统实际上都变得更昂贵。关键在于，所需字号并非由字形复杂度决定，而是取决于模型在训练中接触过多少该文字系统的文本——仅需渲染数百页就足以使原本无法阅读的文字系统变得可读，且仅调整视觉编码器即可取得与调整整个模型几乎相同的提升效果。一个认识字形但不认识词语的理想读者，阅读任何文字系统都只需每em 3.7像素或更少，而被测试的模型则需要6至29像素。作者还展示了实用的缓解方案：每种语言使用三个小型探针，其阅读多种语言的效果几乎与为所有语言设定一个安全字号相当，但只需后者三分之一的token；一种遗忘调度方案在缩小个人数据方面比擦除电话号码更快，且在所有测试的文字系统中均有效。总体结论是，对这些模型而言，可读性是习得的，而非文字系统本身固有的。

---

## 5. W$^4$Mem: Relevance, Reliability, and Timing for Long-Horizon Video World Memory

**arXiv ID:** 2612.35621 | [PDF](https://arxiv.org/pdf/2612.35621v1)

**作者:** Bonan Ding `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Fahad Shahbaz Khan `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**通讯引用:** 79677 | [OpenAlex ID](https://openalex.org/A5100760570)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Retrieval` `Transformer` `Diffusion model` `World Model` `Retrieval-Augmented Generation` `Video` `Image`

视频世界模型能够生成逼真的短序列，但当观测超出局部上下文、生成误差随时间累积时，往往会丢失场景一致性。作者认为，有效的长时程记忆并非仅仅是一个存储问题，因为其效用取决于检索到哪些观测、记忆的可靠程度以及在去噪过程中何时读取记忆。为统一应对这三个因素，他们提出了W4Mem——一个围绕角色分解检索（Role-factorized Retrieval）、扩散记忆条件化（Diffused Memory Conditioning）和去噪阶段路由（Denoising-Stage Routing）构建的记忆框架。角色分解检索结合角色信息与目标相对几何关系，检索稳定的锚点、目标视角重访视图以及互补视图；扩散记忆条件化无需昂贵的自回归展开即可训练模型以依赖查询的保真度使用记忆；去噪阶段路由则在各个去噪阶段分配记忆角色，以减少不必要的计算。在与基线模型使用相同骨干网络和记忆预算的情况下，W4Mem在Minecraft 500帧展开实验中使MSE降低36.1%、LPIPS降低35.6%、FID降低82.0%，PSNR提升3.68 dB，同时将推理时间减少23.5%、峰值GPU显存占用减少36.9%。在300帧的前往-返回式RealEstate10K轨迹上，W4Mem同样提升了长时程场景一致性，表明长时程世界建模受益于对记忆相关性、可靠性和读取时机的联合调控。

---

## 6. FRESCO: Evaluating Authorization Freshness Across Independently Committing Systems in Banking and Insurance

**arXiv ID:** 2612.35541 | [PDF](https://arxiv.org/pdf/2612.35541v1)

**作者:** Manjari Mettu `[一作]`, Joyjit Roy `[通讯]`

**关键词:** `Software Engineering` `Safty and Privacy` `Benchmark` `Finance Related`

银行与保险业务流程通常在一个系统中验证授权凭证，而在另一个系统中提交业务效果；当这两个系统独立提交时，凭证可能在验证之后发生变化，从而使过时的决策进入账本。不同类型的凭证——如被撤回的支付授权、追溯性的设备分配更正以及迟到的传感器读数——各自施加不同的时间规则，然而以往关于授权一致性的研究尚未在这些条件下比较过各类执行策略。本文提出了 FRESCO（提交时策略新鲜度评估），它评估四种策略：同步读取、带新鲜度上限的推送失效、可过期租约以及写端栅栏，并借助一个双时态参考检查器，依据提交时刻已知凭证与更正后已知历史对每个动作进行评分。在一个 Linux 测试平台上，研究在延迟、乱序、分区和时钟偏移条件下运行了 4,860 组配对试验、共 583,200 个待执行动作：栅栏策略在分区期间完成的动作最多，但记录了 1.58% 的过时提交，而同步读取为 0.31%；将租约预算从 50 毫秒延长至 200 毫秒使过时提交增加约 4.5 倍。对账机制成功应用了全部 4,387 项预期调整且无差错；就支付发起而言，同步读取与推送失效能减少但无法消除过时提交，而追溯性领域无论采用何种策略都需要对账。代码与数据已公开发布。

---

## 7. Can You Track Your Post-Quantum Migration? Lessons from a Ground-Truth Testbed for PQC Readiness Tools

**arXiv ID:** 2612.35590 | [PDF](https://arxiv.org/pdf/2612.35590v1)

**作者:** Ferhat Ozgur Catak `[一作]` (University of Stavanger), Murat Kuzlu `[通讯]` (Old Dominion University)

**通讯引用:** 7086 | [OpenAlex ID](https://openalex.org/A5091398081)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Benchmark`

各类组织日益依赖评估工具和加密资产清单来追踪其后量子密码学（PQC）迁移进程，但这些工具的准确性尚未针对真实情况加以验证。本研究使用一个公开测试平台对知名的PQC就绪度评估工具进行了评估，该平台包含16种服务器配置，涵盖TLS、SSH和MQTT三种协议，每种配置均以108项预定义属性进行刻画。研究人员还测量了客户端应用的默认密钥交换行为，并将网络扫描、证书扫描和源代码扫描结果合并为一份加密物料清单（CBOM）。结果显示，若干工具未能报告所支持的抗量子算法组，尤其是在配置了NIST曲线混合组、纯ML-KEM组或ML-DSA证书的服务器上。尽管16项服务中有13项实际支持抗量子密钥交换，但在112项资产构成的合并清单中的66条算法条目里却未识别出任何抗量子算法，这表明仅依赖评估报告或加密资产清单的组织可能会显著低估其向后量子迁移的进展。该研究讨论了其对网络运营者的启示，并将测试平台与实验结果公开发布。

---

## 8. MemoryRoPE: Camera-Ray Rotary Position Embedding with Memory for View-Consistent Video Generation

**arXiv ID:** 2612.35659 | [PDF](https://arxiv.org/pdf/2612.35659v1)

**作者:** Yangyang Xu `[一作]` (Tsinghua University), Jun Zhu `[通讯]` (Tsinghua University)

**通讯引用:** 40564 | [OpenAlex ID](https://openalex.org/A5100606995)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Flow-based Model` `Video` `Benchmark`

近年来，相机可控视频生成的进展已能够沿预设相机轨迹进行合成，但对相机运动的遵循并不能保证场景一致性，因为先前观察过的区域在重访时可能出现外观变化。作者推测，隐式的历史复用是造成这一局限的原因，因为几何编码虽建立了跨视角的兼容性，却未明确决定历史外观应如何为当前帧的去噪提供信息。为此，他们提出了射线感知的历史重注意机制，并以 MemoryRoPE 的形式实现：该机制利用固定深度的相机射线旋转编码，为含噪帧的查询检索干净的历史特征，并采用一个有界的因果集合，将初始锚点帧与近期帧相结合，从而同时提供长程外观参考与短程时序上下文。这种经过独立归一化的历史读取方式使外观证据可直接供去噪过程使用，而无需显式的像素对应关系；在教师强制训练过程中，它通过含噪分支的残差更新被整合进因果视频流匹配模型，同时保留主干的自注意力通路。在 ViewBench 上，该方法在 30° 和 75° 的偏移幅度下提升了重建与闭环指标，预算匹配的消融实验支持了"锚点加近期帧"的设计，且这些增益是在自回归采样阶段禁用历史检索的情况下取得的。然而，在 RealEstate10K 上的匹配对比实验显示，相比无记忆基线仅有适度的 PSNR/SSIM 提升，而 FVD 和相机轨迹误差却更高，表明其收益在不同评测设置下并不一致。

---

## 9. LegitOnEdge: A Reliability Benchmark for Agentic LLMs on Edge Devices

**arXiv ID:** 2612.35587 | [PDF](https://arxiv.org/pdf/2612.35587v1)

**作者:** Jiajun Wu `[一作]` (University of Calgary), Steve Drew `[通讯]` (University of Calgary)

**通讯引用:** 814 | [OpenAlex ID](https://openalex.org/A5102807921)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

# 中文翻译

大语言模型智能体正日益部署在边缘硬件上，然而传统基准测试仅依据能力（推理、数学和工具调用方面的准确率）对模型进行排名，未能捕捉延迟尾部、输出稳定性和校准度等可靠性行为，而这些行为高度依赖于底层硬件和软件环境。为填补这一空白，作者提出了LegitOnEdge基准测试，用于衡量智能体大语言模型在其实际运行边缘设备上的可靠性，将模型与设备作为统一整体进行评分，而非孤立地评估模型。该基准测试提供两种测试模式——详尽的标准测试和仅需五分钟即可完成的超快速初筛——并在四种工作负载下对两款真实边缘设备（NVIDIA Jetson Orin Nano和DGX Spark）上的五个指令微调模型进行了评估。一个关键发现是模型与设备的配对具有决定性影响：同一模型在权重完全相同的情况下，在某款设备上能够完成小型多步骤智能体任务集的约一半，而在另一款设备上几乎无法完成任何任务，尽管两者的能力评分相当，这表明仅凭传统能力基准测试无法预测实际部署中的可靠性。LegitOnEdge使从业者能够根据部署场景自身的优先级要求，按实测可靠性对候选配置进行排名，提供传统基准测试所无法给出的关键信息。

---

## 10. List 3-coloring graphs with no induced path on nine vertices

**arXiv ID:** 2612.35545 | [PDF](https://arxiv.org/pdf/2612.35545v1)

**作者:** Shenwei Huang `[一作]` (Nankai University), Yidong Zhou `[通讯]` (Nankai University)

**通讯引用:** 2285 | [OpenAlex ID](https://openalex.org/A5058976282)

**关键词:** `Discrete Mathematics` `Optimization` `Graph`

本文研究了如下问题：对于不含导出九顶点路径（即P_9-free图）的图，判断其是否存在从给定的三种颜色子集中选取颜色的正常3-着色。作者给出了一个确定性多项式时间算法，能够判定这一表着色（list 3-coloring）问题，并在可行时构造出一个有效的着色。作为直接推论，普通3-着色问题在P_9-free图上可在多项式时间内求解。

---

## 11. AIrtist: Agentic Concept Development for Contemporary-Art Installations

**arXiv ID:** 2612.35548 | [PDF](https://arxiv.org/pdf/2612.35548v1)

**作者:** Pavel Serdyukov `[一作]` `[通讯]`, Pavel Serdyukov

**关键词:** `Computers and Society` `Generation` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文将当代艺术装置创作的早期阶段——即问题处于欠确定状态、而非已被解决为某一最终成品——形式化为一项计算任务，其对象是一组关于作品可能成为何物的备选项目假设。作者提出了 AIrtist，据称这是首个经过评估的、以此种方式处理欠确定性当代艺术装置委托简报的计算系统。AIrtist 维护多条提案谱系，运用专门的评审机制与显式的机会综合来判断哪些内容应予保留、哪些应予改变，生成相互竞争的修订版本，并允许既有提案得以存续。该系统在 50 份留出的委托式简报上进行评估，采用穷尽式盲测候选池比较以及一个独立实例化的 GPT-5.6 Sol 评估器。与经过严格匹配的共享父代通用迭代对照条件相比，AIrtist 生成的五提案集合在测量上显著更优，其以质心衡量的完整候选池效应量为 +0.2352；且被采纳的替换方案平均优于其所取代的原有状态，尽管最终排序仍未确定。研究结果将候选构建、修订质量与终端认可区分为不同的经验性问题，并促使人们思考能够保留可回溯备选方案、并使引导创造性搜索的承诺变得显式且可协商的创意人工智能系统。

---

## 12. Continuous Force-Torque Sensor Bias Estimation Integrated With Payload Identification

**arXiv ID:** 2612.35689 | [PDF](https://arxiv.org/pdf/2612.35689v1)

**作者:** Philippe Nadeau `[一作]`, Jonathan Kelly `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Time Series`

六轴力/力矩（FT）传感器通常安装于机械臂腕部，用于测量末端执行器所受到的外部旋量力，但由于热应力和机械应力，其偏置会随时间发生漂移，因此"恒定偏置偏移"这一标准假设在长时间任务中并不成立。针对该问题，作者提出了一个框架，可基于估计得到的传感器运动，连续估计FT传感器的偏置、其时间漂移以及负载的惯性参数。该框架在仿真环境中以及包含两台物理机器人和三种FT数据来源的真实硬件上进行了验证。实验结果表明，夹持器与物体的惯性参数可被同时辨识，且传感器运动学估计器与偏置-负载估计器均是实现精确辨识不可或缺的组成部分。作者开源了实现该框架的ROS 2软件包。

---

## 13. Tools Inside-Out: Improving Post-Training of Large Language Models for Function Calling

**arXiv ID:** 2612.35696 | [PDF](https://arxiv.org/pdf/2612.35696v1)

**作者:** Kaisheng Liang `[一作]` (Hong Kong Polytechnic University), Kaisheng Liang `[通讯]` (Hong Kong Polytechnic University)

**通讯引用:** 228 | [OpenAlex ID](https://openalex.org/A5074934121)

**关键词:** `Computation and Language` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

函数调用是大语言模型智能体的核心能力之一，其关键挑战在于判断现有工具中是否存在能够满足用户请求的工具，尤其是当某个工具看似相关却实际无法胜任时。作者研究了面向直接函数调用的后训练策略，发现有监督微调能显著提升准确率，而DPO或GRPO仅带来有限增益；然而即便经过SFT，模型仍可能错误地调用那些看似相关但实际无法满足请求的工具。为此，他们提出了"由内而外工具法"（Tools Inside-Out，TIO）这一两阶段后训练框架：第一阶段为推理过滤重放（Reason-Filtered Replay），引导模型对训练请求进行推理，并仅重放正确响应中的调用输出，以强化正确的工具使用；第二阶段为困难负例拒答（Hard-Negative Refusals），用无法完成相同请求的"相似工具"替换可用工具，训练模型作出不调用的决策，从而减少错误调用。在Llama和Qwen模型上的实验表明，无论是采用LoRA还是全参数微调，TIO都能提升BFCL上的单轮准确率；例如在Llama-3.2-3B-Instruct上，两阶段训练将准确率从原始模型的62.6%提升至75.0%，为所有对比方法中的最高分。

---

## 14. Organ-System Representation Learning for Interpretable Pre-operative Mortality Prediction

**arXiv ID:** 2612.35532 | [PDF](https://arxiv.org/pdf/2612.35532v1)

**作者:** Thrisha Rajkumar `[一作]` (University of Bristol), Yuki Ng `[通讯]` (University Hospitals Bristol and Weston NHS Foundation Trust)

**通讯引用:** 584 | [OpenAlex ID](https://openalex.org/A5067541610)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Tabular` `Biomedical Data` `Time Series` `Electronic Health Records`

本文关注临床记录表征学习所生成的患者嵌入缺乏临床可解释性这一难题，导致临床医生难以理解模型为何对某位患者给出高或低的死亡风险。作者提出将术前数据按八个器官系统组织，并采用一个共享的 transformer 通过自监督预训练为每个系统分别学习嵌入，随后对模型进行微调以预测末次记录手术后30天内的院内死亡，在预测时将各器官系统嵌入与患者整体信息相结合，从而可以逐一考察每个系统对预测风险的贡献。在包含99,886名患者的完整 INSPIRE 队列上，模型在19,978名留出患者中取得 AUROC 0.918、AUPRC 0.353，优于单独的 ASA 和 NEWS2；但与一个七变量 logistic 回归相比，AUPRC 上的差异无统计学意义（配对差值 +0.027，95% CI −0.068 至 +0.117）。在一个包含10,942名患者的死亡富集子集中，较早版本的模型所产生的可加性器官系统项之和恰好等于预测 logit，但发现其中两个器官系统项对其他系统的输入比对自身输入更为敏感，暴露出分解贡献在忠实性方面的局限。该工作提出了一种将学习到的表征与临床可识别的器官系统相对齐的结构化方法，并检验了所得到的各系统贡献在多大程度上准确反映各系统的实际输入。

---

## 15. Assessing School Vulnerability to Climate Extremes and Atmospheric Pollution: A Multi-hazard Geospatial Framework

**arXiv ID:** 2612.35588 | [PDF](https://arxiv.org/pdf/2612.35588v1)

**作者:** Hajra Javed `[一作]` (Lahore University of Management Sciences), Muhammad Mansoor Khan `[通讯]` (Lahore University of Management Sciences)

**关键词:** `Computers and Society` `Classification` `Anomaly Detection` `Optimization` `Image` `Tabular` `Time Series` `Multimodality`

气候相关灾害与大气污染对教育基础设施构成重大挑战，在环境暴露异质性较强且机构应对能力有限的地区尤为突出。本研究构建了一个多灾害地理空间框架，用于评估单个学校位置的环境暴露与机构脆弱性，该框架整合了网格化气象观测数据、多传感器卫星数据以及教育行政记录，以评估极端高温、极端降雨、与洪水相关的地表水发生以及冬季大气污染等致灾因子。研究纳入了分灾种的基础设施与基本服务指标，以在适用情形下推导机构脆弱性并确定干预优先次序。该框架通过应用于巴基斯坦旁遮普省的公立学校予以示范，结果显示环境暴露与机构脆弱性存在显著的空间异质性，且不同灾种之间的地理格局相互差异。研究通过累积性多灾害评估整合上述四条路径，以区分绝对干预负担与高优先次序机构的相对集中度；同时，学校洪水灾害指数与复合烟雾指数分别从相对洪水相关状况和持续性大气污染两个角度提供了互补视角。利用官方记录进行的外部佐证支持了代表性环境灾害事件的发生。研究表明，仅凭环境暴露不足以刻画机构脆弱性，因为处于相似环境条件下的学校可能需要不同的适应性干预措施。

---

## 16. From Package Hash to Governed Release: Two Fail-Closed Evidence Surfaces for Aethmere-OS

**arXiv ID:** 2612.35584 | [PDF](https://arxiv.org/pdf/2612.35584v1)

**作者:** Guodong Xu `[一作]` `[通讯]` (Qingdao Guodongxiansheng Network Technology Co., Ltd.), Guodong Xu (Qingdao Guodongxiansheng Network Technology Co., Ltd.)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文针对持久化记忆系统需要提供两类证据的需求展开研究：一是证明分布式工具可安装、可调用，二是证明其核心机制能够执行发布契约。作者为 Aethmere-OS 提出了两个"失败即关闭"（fail-closed）的证据面：其一是公开证据面，它冻结 v0.7.1 版本包，重新下载 GitHub 上的发布资产，将状态重定向至沙箱，检查封闭性与集成性，协商 MCP 2024-11-05 协议，列出工具清单，调用一个只读工具，并探测无效路径与帮助路径；其二是封闭核心证据面，它预先注册载体与种子，随后通过 Miniflare D1 将生成的簇发送至生产环境的 Worker 摄取/发布端点，而公开包并不暴露这些端点。公开包在 Windows x64 与 Linux x64 上均通过了全部 10 项检查（20/20 对），产生 49/49 项诊断结果、13 个已列出的工具、一次只读调用、终端 connect --help 输出，且沙箱零变更。中文命令与英文命令的核心测试组各自在八个任务族中通过 512/512 个簇（95% 单侧置信下界为 99.42%）。与相匹配的未治理 Qwen2.5-7B 相比，治理通道修复了全部 226 个和 373 个基线失败用例且零回归，但作者指出，这里的"治愈"是系统层面的结果替换，而非模型权重的改变。冻结后审计在六项相同的无模型生命周期控制项上将 Aethmere 与 Graphiti 0.29.3、Mem0 2.0.18、MemOS 2.0.30 和 Letta Code 0.30.29 进行对比，五者分别通过 6/6、5/6、5/6、4/6 和 3/6；随后一个锁定的 V5 矩阵在独立 Mac 上由所有者运行两次全新试验，对全部五款产品在 18 个维度上进行评估，验证环节接受全部 180 个单元格且零失败，重算结果字节级一致。Aethmere 在两次试验中均通过 18/18，适用通过率分别为 Aethmere 100%、Letta Code 76.5%、Mem0 75.0%、MemOS 72.2%、Graphiti 6.25%，其中 FAIL、FLAKY 与 N/A 被保留为不同类别。作者明确限定，这些结果仅支持矩阵范围内的有限领先优势，并不构成第三方认证、开放世界正确性、行业排名、生产环境 SLA 或 99.99% 的保证。

---

## 17. RenderWeave: Toward Texture-Free Games through Object-Centric Neural Rendering

**arXiv ID:** 2612.35623 | [PDF](https://arxiv.org/pdf/2612.35623v1)

**作者:** Ramin Nakhli `[一作]` (Qualcomm AI Research), Guillaume Berger `[通讯]` (Qualcomm AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

传统制作管线中的游戏对象需要为每个对象单独制作贴图和材质，本工作通过 RenderWeave 探索了迈向无贴图游戏的一步：一种神经渲染器，将逐对象的视觉参考与引擎深度、对象 ID 掩码以及场景提示相结合，以合成 RGB 帧。该方法采用对象路由注意力和画布引导，将每个对象与其参考关联起来，并配合参考一致性训练，促使模型正确使用参考、同时抑制条件对象之外的区域发生变化，从而在稠密的全场景条件下实现带参考的角色、道具和建筑表面的联合渲染。作者还推出了 RenderWeave Worlds——一个虚幻引擎基准，在角色、场景和场景切换三种设置下将参考图像与直接导出的深度和对象 ID 缓冲区配对。在四种多对象设置中，RenderWeave 在受评估的基线方法中取得了最高的平均综合得分，并在全部四种设置中均达到最高的对象保真度。此外，选择性参考替换以及光照/天气变化表明，该方法实现了对象外观控制与参考中不存在的全场景条件的融合。

---

## 18. Scaling Reinforcement Learning in World Models for Generalist Embodied Agents

**arXiv ID:** 2612.35592 | [PDF](https://arxiv.org/pdf/2612.35592v1)

**作者:** Zhilong Zhang `[一作]` (ByteDance Seed), Qian Wang `[通讯]` (ByteDance Seed)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Data-Centric Learning` `Transformer` `Reinforcement Learning` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Supervised Fine-Tuning` `Image` `Video` `Text` `Multimodality` `Sequential`

本文研究了在世界模型内部扩展强化学习能否提升机器人策略对未见真实世界任务的泛化能力。作者首先在第一人称人类视频、UMI采集数据以及真实机器人轨迹上对预训练的统一多模态模型Omni进行微调，使其能够根据视觉历史和机器人动作预测多视角观测，从而在新任务上实现闭环推演。为大规模提供多样化的训练任务，他们构建了一条由智能体驱动的任务构建流程：以录制的机器人视频为基础确立操作任务，通过图像编辑扩展初始场景的多样性，并借助世界模型推演对候选任务进行验证。在该任务池中，其基于模型的强化学习系统在世界模型内并行收集推演轨迹，并利用视觉语言模型（VLM）奖励模型提供的反馈，以PPO算法优化视觉-语言-动作（VLA）策略。当任务数从16扩展到64、256和1,024（初始场景达16,384个）时，在228个未见真实机器人任务上取得了一致的性能提升，成功率从强化学习前的41.58%提高到70.70%。除成功率更高之外，强化学习还改善了指令遵循能力并加快了执行速度，使VLA成为长时程具身智能体更可靠的低层控制器。

---

## 19. Static Types, Fast Bytecode: Compile-Time Specialisation in a Reference-Counted Virtual Machine

**arXiv ID:** 2612.35530 | [PDF](https://arxiv.org/pdf/2612.35530v1)

**作者:** Ayushman Bhattacharya `[一作]`, Anwesha Chakraborty `[通讯]`

**关键词:** `Programming Languages` `Computational Efficiency` `Optimization` `Benchmark`

本文研究了在一个通过引用计数并采用写时复制来管理内存的虚拟机中，仅凭静态类型信息（不借助性能剖析、自修改字节码或即时编译）能够消除多少字节码解释器的开销。作者提出了一种编译期特化的分类体系，按授权每种变换的静态事实类型加以组织（局部类型、全程序事实、所有权与表示），在 Plumlang 语言中实现了其中十种特化，并提出了一个预测各类特化在何处能够带来收益的代价模型。在十一个基准测试上，借助硬件计数器和自助法置信区间进行测量，这些特化使退休指令数减少至基准的 1/2.49，解释器速度较其基线提升 2.81 倍（最高达 7.09 倍），较 CPython 3.14 快 3.63 倍，较未启用 JIT 的 Node.js 快 2.09 倍。加速效果通常与指令数下降相吻合，但有一个显著例外：C 编译器选用的条件移动指令在指令计数中不可见，却使一个紧凑循环损失了一半以上的速度。此外，采用 NaN 装箱的 8 字节值——一种标准的紧凑表示技术——在指令被类型化之后并未变得更快，却能节省多达 40% 的内存，这表明紧凑值的采用应由内存节省而非速度收益来论证其合理性。

---

## 20. CSForge: Towards Autonomous Construction of Verifiable Environments for Computer Science Research Agents

**arXiv ID:** 2612.35575 | [PDF](https://arxiv.org/pdf/2612.35575v1)

**作者:** Shumin Wang `[一作]` (University of Science and Technology of China), Yanyong Zhang `[通讯]` (University of Science and Technology of China)

**通讯引用:** 10042 | [OpenAlex ID](https://openalex.org/A5053344541)

**关键词:** `Machine Learning` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

基于大语言模型的智能体正日益被开发用于端到端的计算机科学研究（CSR），但构建大规模的可靠评测环境仍然十分困难，因为研究目标、实验约束和评测协议都必须被明确界定。CSForge 是一个自动化流水线，通过论文筛选、任务合成与环境部署三个阶段，将已发表的学术论文及其公开产物转化为可验证的 CSR 环境。它借鉴人类研究经验，构建结构化的研究任务，并通过迭代式的攻击—修复机制完善评测协议以防止捷径式解法，随后复现参考实验并构建可执行环境，验证其与原始产物、已报告结论以及重复运行结果的一致性。在对七个计算机子领域中通过筛选的论文进行抽样后，86.8% 的构建尝试产生了可执行环境，80.0% 通过了人工质量审查；针对六个前沿模型的实验表明，即便向智能体提供基线方法和可执行环境，当前智能体仍难以稳定地达到或超越基线性能，凸显了研究智能体在真实研究任务中能力的持续局限。作者计划公开完整的 CSForge 流水线及由此构建的环境数据集。

---

## 21. TiaoQi: A Solved Game as Exact Ground Truth for Concept Discovery and Its Validators

**arXiv ID:** 2612.35534 | [PDF](https://arxiv.org/pdf/2612.35534v1)

**作者:** David Y. Liu `[一作]` `[通讯]`, David Y. Liu

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Auto Encoder` `Benchmark`

本文关注可解释性研究中概念发现问题所存在的一个缺陷：这类方法为特征命名后，仅以模型本身、模型的激活值或人工标注来验证这些名称，却从未检验所声称的概念在客观上是否为真。为提供精确的真值，作者提出了 TiaoQi——一个基于中国象棋构建的基准，象棋是一种已被强解的博弈，每个棋盘局面都具有精确的博弈论价值。这使得关于网络的每一个概念断言都可以对照精确真值加以检验，同时验证测试本身也可通过衡量随机方向通过测试的频率以及通过的特征再次通过的比例来评分。作者在 TiaoQi 上使用标准的稀疏自编码器流水线，发现每个智能体有 39–62 个特征，对其施加覆写会按照概念预测的方式改变网络的走子，而在同一规则下随机方向仅有 0–3.8 次通过；这些"把手"落在人类棋手会用来命名的概念所处的局面上，某一概念所返回的特征需要作为整体集合才能影响走子，且该数量在不同随机种子、层、局面、词典和规则变体之间保持稳定。随后，作者利用同一真值对四种常见的验证做法进行评分：一种打乱标签的对照实验在所测试的所有词典上都能通过，而以相同时率触发的随机方向则不能；一种依据特征如何改变网络价值估计来评分的通过规则会让 1.8%–5.5% 的随机方向通过；而单个特征的名称在重新抽取对照时仅有约一半时间能够存活，这提示相关断言应在数量的层面上作出，而非针对个别特征。作者还观察到，探针能从网络中读出的信息与网络走子实际使用的信息在两个方向上都会出现分离，凸显出可解码信息与因果依赖信息之间的差距。

---

## 22. Evolution Strategies in Place of Diffusion Generate Tabular Data in CPU Seconds

**arXiv ID:** 2612.35702 | [PDF](https://arxiv.org/pdf/2612.35702v1)

**作者:** Nguyen Viet Tuan Kiet `[一作]` (VinUniversity), Huynh Thi Thanh Binh `[通讯]` (Hanoi University of Science and Technology)

**通讯引用:** 3779 | [OpenAlex ID](https://openalex.org/A5072105691)

**关键词:** `Neural and Evolutionary Computing` `Generation` `Data Synthesis` `Computational Efficiency` `Optimization` `Diffusion model` `Tabular` `Benchmark`

扩散模型能够生成高质量的表格数据，但需要在每个噪声水平上训练神经网络，耗时数小时，并且去噪每一行都要经过许多步骤。鉴于逆向扩散过程已知是一种演化算法，作者提出了一个反向的问题：演化策略能否替代逆向扩散，成为表格数据的生成器？关键障碍在于演化需要一个适应度函数，而数据仅提供样本。作者证明，逆向扩散的一步等价于按密度比进行选择，而在掩码扩散的噪声阶梯上，这一步变成了在仅有一列不同的同胞个体之间的锦标赛，其误差不依赖于表格的宽度。同一个适应度函数能够在由相似行构成的合成"近亲"中识别出真实行，并且只需在任何种群出现之前从训练表中学习一次。由此产生的方法 BREED 使用提升树评论家作为适应度，逐基因地生成每一行，且不训练任何生成器网络。在七个标准基准表格上采用官方评估指标，BREED 在每一张表上都取得了低于六种已发表生成器的列形状误差和成对趋势误差，并获得了 1.0000 的检测分数，而在单台 Apple M4 CPU 上仅需 4 至 36 秒即可完成拟合。

---

## 23. Extending Kernel Fusion of Dynamic Shapes in PyTorch

**arXiv ID:** 2612.35687 | [PDF](https://arxiv.org/pdf/2612.35687v1)

**作者:** Joshveer Grewal `[一作]` (University of Michigan), Sam Desai `[通讯]` (University of Michigan)

**通讯引用:** 5 | [OpenAlex ID](https://openalex.org/A5139823972)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization`

机器学习工作负载常常面临可变的序列长度、批大小和图像分辨率，尽管 PyTorch 的 torch.compile 通过符号维度支持这些动态形状，TorchInductor 却往往比处理等价静态形状时生成更多的内核，从而增加内存流量和内核启动开销。作者追踪了这些错失的融合机会，并将修复方案归纳为四类分类体系：编译器已记录但未加以利用的等式、仅对部分输入成立的等式、可被形状事实证明为平凡的操作，以及配套的基础设施。对于第一类，现在每个融合决策都要经过一次查询已记录形状事实的检查；对于第二类，调度器为收益最大的分块融合设置保护条件，并保留未融合的图作为回退方案。全部 26 项由形状证明驱动的重写在 Apple M5 上都减少了 Metal 内核启动次数，加速比最高达 9.17 倍，其中 23 项还缩短了编译时间。在 NVIDIA A40 和 RTX PRO 6000 Blackwell GPU 上，将归一化张量拆分为注意力头的操作在中等规模输入张量上快了 1.17–1.30 倍，在 Blackwell 上针对较大输入张量规模最高快了 2.32 倍。

---

## 24. Exponential lower bounds for linear and semidefinite formulations and their approximations via bounded independence

**arXiv ID:** 2612.35578 | [PDF](https://arxiv.org/pdf/2612.35578v1)

**作者:** Nico Pelleriti `[一作]` (Zuse Institute Berlin), Sebastian Pokutta `[通讯]` (Zuse Institute Berlin)

**通讯引用:** 5522 | [OpenAlex ID](https://openalex.org/A5043574831)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文基于一种"局部—整体"现象，提出了一种新的下界技术，用于刻画优化问题的线性规划与半定规划表述（精确表述与近似表述）的规模下界。该方法同时对松弛矩阵的非负秩和正半定秩给出下界：其做法是将问题实例与所选的解编码为字符串，使得这些字符串在任意小的坐标集合上看起来都是均匀随机的，然而每个所选解的松弛量（表示为实例字符串的低次多项式）在该解自身的字符串处却取负值——即使存在很小的噪声也是如此——这一整体性特征无法由小规模的分解从局部信息中复现。编码机制采用 Max-E3-LIN-2 的实例，其中系统矩阵固定且稀疏，而右端项可变。应用该技术，作者对若干问题得到了形如 exp(Ω(N)) 的指数规模下界：对称 (1,2)-TSP 在近似因子 1.0088 以内、图 TSP 在次三次图上因子 1.00588 以内且在三次图上因子 1.00353 以内、最大权稳定集问题（在每个阶上取一个有界度图，权值为 0/1）在任意固定因子以内，以及 Max-E3-LIN-2 在因子低于 2 时和 Max-3-SAT 在低于 8/7 时（每个规模取一个固定的系统矩阵）。在因子恰为 1 时，稳定集的结果证明了 Braun、Fiorini 与 Pokutta 提出的稀疏图猜想；并且，本文给出了作者认为是首批显式的 0/1 多面体——有界度图的稳定集多面体与背包多面体——其线性与半定扩展复杂度关于维数是指数的。此外，作者还构造了具有多项式时间独立性问题判定谕示的拟阵，其规模在任意低于 2 的固定因子内的表述需要 exp(Ω(N/((log N)^{5/2}(log log N)^3))) 的规模。

---

## 25. On the Complexity of Partial Inverse Problems

**arXiv ID:** 2612.35701 | [PDF](https://arxiv.org/pdf/2612.35701v1)

**作者:** Christoph Grüne `[一作]` (RWTH Aachen University), Lasse Wulf `[通讯]` (University of Southern Denmark)

**通讯引用:** 251 | [OpenAlex ID](https://openalex.org/A5062230321)

**关键词:** `Computational Complexity` `Optimization`

部分逆优化问题是一类双层优化问题，其中领导者（leader）修改跟随者（follower）的目标函数，使得修改后问题的最优解满足某些条件，例如包含离散基集（ground set）中的特定元素同时排除另一些元素。当下层问题是NP完全的时，人们自然会预期相应的部分逆问题是Σ₂^P完全的，但这一结论并非自动成立，其困难性此前需要针对每种下层问题类型逐一证明。本文给出了一个元定理，表明对于属于线性目标问题类LOP的下层问题——该类涵盖了大量经典的NP难组合问题——在给定修改后目标权重上界的条件下，判定部分逆问题的可行性确实是Σ₂^P完全的，这进而意味着其p-范数优化版本也是Σ₂^P难的。此外，作者还证明了当p∈{1, 2, ∞}时，p-范数优化版本的判定问题包含于Σ₂^P中。

---

## 26. Physics-based Reconstruction of Hand-Object Interaction

**arXiv ID:** 2612.35608 | [PDF](https://arxiv.org/pdf/2612.35608v1)

**作者:** Jiaheng Han `[一作]` (University of Illinois Urbana-Champaign), Kris Hauser `[通讯]` (University of Illinois Urbana-Champaign)

**通讯引用:** 6921 | [OpenAlex ID](https://openalex.org/A5027878263)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Optimization` `Video` `Image` `Physics Related`

本文研究了从视频中高保真重建手物交互（hand-object interaction, HOI）的问题，指出现有基于视觉的方法会产生非物理的伪影，如相互穿透、接触滑移和虚假力。作者提出了PB-HOI，一种基于物理的优化方法，通过联合估计三维手部姿态、物体几何形状和接触力来对视觉得HOI重建进行正则化，其核心洞察在于外观、几何与力之间相互约束：几何决定了接触可能发生的区域，而物理则约束着能够解释所观测运动与形变的力。该方法联合优化渲染损失、穿透、形变能量、力平衡和力合理性等项。实验结果表明，在从RGB-D视频跟踪刚性和可变形物体时，PB-HOI的HOI重建精度优于当前最先进的基于视觉的方法，并且它还能减少广泛使用的DexYCB HOI数据集中"真值"标注所存在的伪影。

---

## 27. A Survey of 3D CT Report Generation: From Volume to Text

**arXiv ID:** 2612.35529 | [PDF](https://arxiv.org/pdf/2612.35529v1)

**作者:** Renjie Liang `[一作]` (University of Florida), Renjie Liang `[通讯]` (University of Florida)

**通讯引用:** 1497 | [OpenAlex ID](https://openalex.org/A5023793951)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Compression` `Representation Learning` `Image` `Text` `Multimodality` `Biomedical Data` `Computed Tomography` `Review/Survey Paper`

本综述对三维CT报告生成进行了全面概述，聚焦于将容积CT图像自动转化为准确、连贯且具有临床意义的放射学报告这一任务，旨在减轻放射科医师的报告工作负担。作者提出了一个统一的框架来理解自动化系统将三维CT图像转换为文本的过程，回顾了可用的数据集与监督策略、容积信息的表示与压缩方法、报告生成与修订机制、训练与推理策略、自动化评估以及临床验证。该综述涵盖了142篇关于三维CT报告生成的论文，其中包括124篇论文的定量结果。作者指出，即使在相同数据集上，模型输入、测试人群、报告目标以及评估方案之间的差异也可能使不同研究之间的比较变得复杂。他们进一步讨论了当前面临的挑战，包括保留临床相关信息、验证所生成报告的可靠性，以及将这些系统整合到临床工作流程之中。

---

## 28. MiniSkydive: Exploring Open-Source Full-Duplex Agents for Real-Time Computer Use and Interaction

**arXiv ID:** 2612.35593 | [PDF](https://arxiv.org/pdf/2612.35593v1)

**作者:** Chang Nie `[一作]` (Nanjing University), Chaoyou Fu `[通讯]` (Nanjing University)

**通讯引用:** 13425 | [OpenAlex ID](https://openalex.org/A5014172220)

**关键词:** `Computation and Language` `Computational Efficiency` `Robotic Intelligence` `Large Language Model` `Agentic AI` `Vision Language Model` `Multimodality` `Audio` `Image` `Text` `Benchmark`

本文聚焦于实现实时全双工计算机使用智能体（CUA）以支持人机桌面协作这一挑战，指出当前开源CUA仍采用轮次交替模式并依赖重量级推理，而新兴的全双工多模态模型（如MiniCPM-o 4.5）主要面向口语对话设计，在桌面任务上表现不足。作者提出MiniSkydive，一种免训练的全双工智能体，其构建基于三项核心设计：将连续的视听感知与动作执行解耦，使智能体能够主动行动并即时响应打断；在共享上下文之上统一快速执行（系统1）与慢速推理（系统2），从而将低延迟的图形界面控制与按需的审慎规划相结合；将紧凑的滚动上下文与对原始交互历史的按需召回相配合，在保留记忆细节的同时限定上下文长度。实验表明，MiniSkydive在OSWorld-Verified上与审慎型CUA表现相当，且步数减少18.4%，同时超过实时CUA Freefall 28.1%。在作者构建的受控实时基准Skydive-Arena上，当前开源智能体与闭源的Skydive之间仍存在明显差距，但MiniSkydive在归一化得分上仍优于实时CUA Open-Skydive 22.6%。在OmniInteract的流式交互评测中，MiniSkydive在Global IA-QTF1指标上至少领先所有全双工与全模态基线（包括Gemini 2.5 Flash Live和MiniCPM-o 4.5）12.9%，提供了响应更迅速、更可靠的用户体验。

---

## 29. Reactive Control for Discrete Action Vision-Language Navigation: Bridging CoT-VLN Planners and Safe Execution

**arXiv ID:** 2612.35640 | [PDF](https://arxiv.org/pdf/2612.35640v1)

**作者:** Lakmina Gamage `[一作]` (University of Moratuwa), Chinthaka Premachandra `[通讯]` (Shibaura Institute of Technology)

**通讯引用:** 1721 | [OpenAlex ID](https://openalex.org/A5000630426)

**关键词:** `Robotics` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Safty and Privacy` `Computational Efficiency` `Convolutional Neural Network` `Reinforcement Learning` `Chain-of-Thought` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential`

离散视觉-语言导航系统存在规划-执行鸿沟：高层规划器预测动作块，而智能体逐步执行指令，缺乏对执行过程中出现障碍的响应机制——这一问题在思维链式VLN系统中尤为突出，其推理延迟可达数秒。为弥合这一鸿沟，作者提出一种分层架构，在冻结的VLM规划器（FantasyVLN）与Habitat模拟器之间插入一个可学习的低层反应式控制器；该控制器在每个动作步上运行，接收深度观测和VLM指令，并决定是执行、覆盖还是保持当前位置。紧凑的CNN策略（14.4万参数）采用近端策略优化进行训练，利用预先记录VLM序列的离线回放方式，消除单GPU训练的推理开销；奖励函数结合了意图遵循、意图偏离惩罚、碰撞惩罚和邻近度塑形项。在Habitat Matterport 3D（HM3D）迷你验证集的100个回合中，该控制器实现了22%的无碰撞导航率、99%的任务完成率以及86.6%的VLM意图遵循率，而原始VLM执行的无碰撞率仅为6%且停止率达100%。消融实验证实碰撞惩罚和邻近度塑形奖励项均不可或缺：移除碰撞惩罚使碰撞增加96倍，移除邻近度塑形则导致过度保守行为，拒绝71%的前进指令。作者认为这种模块化设计提供了可适用于任何离散VLN规划器的逐步反应式安全机制。

---

## 30. Building Activity Representations with Pascal-Coded Signatures

**arXiv ID:** 2612.35675 | [PDF](https://arxiv.org/pdf/2612.35675v1)

**作者:** Erlend Aune `[一作]` (Cognite), Fabian N. Harang `[通讯]` (BI Norwegian Business School)

**通讯引用:** 403 | [OpenAlex ID](https://openalex.org/A5078647093)

**关键词:** `Machine Learning` `Classification` `Recognition` `Representation Learning` `Computational Efficiency` `Time Series` `Sequential`

本文探讨的是面向线性读出任务的活动记录表示问题——此类记录由静态姿态、瞬时动作和周期性运动构成——具体研究了在使用路径签名时每个离散增量应当表示什么，以及如何在不增加截断深度的前提下暴露时间间隔或频率箱信息。作者提出了一种多项式提升（polynomial lift）方法：在路径累加之前，用增量的索引的多项式对各增量副本进行加权，并采用归一化的帕斯卡基。在深度为二时，该提升产生常数副本与线性加权副本之间的有符号面积，其和为按索引间距加权的有序增量对乘积之和，从而暴露出动作在时间上的间距，并在归一化功率谱上恢复出基尼平均差的四分之一。作者推导了该提升的基与移位代数，将二项式移位等变性与扭曲陈连接（twisted Chen concatenation）同规范QR正交化以及仅含位置的沃尔泰拉签名联系起来，并通过在同步时钟插值下的深度三碰撞关系，以及当多项式副本数为P时穿过深度2P−1的精确标量阶梯投影，将该提升与更高深度的普通签名相联系。在官方主题不相交的UCI HAR划分上的探索性实验中，一个包含368个特征的线性岭回归模型——将编码后的时间对数签名与频谱对数签名同尺度及几何摘要相结合——达到了98.03%的准确率，基本与拥有708个特征的深度四阶梯对照模型的98.00%持平；此外，作者还在NATOPS手势数据、八受试者DSADS迁移以及单线程CPU运行时间等方面开展了补充研究，考察通道间交互、特征宽度与正则化如何影响经验表现。

---

## 31. RTA-SMA: Harnessing Ray Tracing Accelerators for Learned Speculative Memory Access in GPUs

**arXiv ID:** 2612.35546 | [PDF](https://arxiv.org/pdf/2612.35546v1)

**作者:** Xinjin Gao `[一作]` (National University of Defense Technology), Xia Zhao `[通讯]`

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Sequential`

GPU应用可能因访存而成为瓶颈，同时却有大量带宽闲置，原因是本可利用这些带宽的请求在执行过程中暴露得过晚。该论文指出，GPU上空闲的光线追踪加速器（RTA）提供了可以更早发出此类请求的并发能力，但利用这一能力并不容易：面向遍历的RTA复用依赖于显式提供的、指明访问什么以及如何推进的结构，而推测性的应用访存则完全没有此类输入。核心洞察在于，RTA所需的执行结构可以在运行时由需求访存在线构建，方法是使用学习得到的后继规则来预测可能的未来访存，并结合跟踪进度的逐流上下文，二者共同提供可执行的访存工作，而无需应用定义的遍历结构。作者提出了RTA-SMA，这是一种学习此类后继规则、并将其与进度上下文结合以在空闲RTA上驱动并发推测访存流的架构，它复用RTA的状态存储和异步执行资源，采用事件驱动控制，在着色器执行之前提前推进请求，同时使推测性工作从属于需求流量。在20个工作负载上，RTA-SMA相比不带RTA-SMA的基线GPU实现了几何平均1.46倍的加速，而建模的RTA面积开销仅增加0.8%。

---

## 32. Deploying Qwen3-1.7B on iPhone with Apple Core AI: A Static W8 Implementation and Same-Device Profile Evaluation

**arXiv ID:** 2612.35585 | [PDF](https://arxiv.org/pdf/2612.35585v1)

**作者:** Yi Shi `[一作]`, Mengni Wu `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Compression` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文针对 Apple 公开的 coreai-models 仓库中缺少 Qwen3-1.7B 预设这一问题，实现了一条版本锁定的静态 iOS 部署路径，采用逐张量（per-tensor）W8 K-means 码本量化（palettization）的 transformer 投影、单独进行 INT8 量化的绑定词嵌入、FP16 计算、固定 KV 状态、4,096 token 上下文，以及 h16p 提前（ahead-of-time）编译并优先使用神经引擎的计算方案。W8 量化机制在冻结的留出集上取得了 0.996598 的平均对数几率余弦相似度和 0.959625 的最小值，top-1 一致率为 98.37%，相对于未压缩参考输出的平均 NLL 差值为 0.003167。在运行 iOS 27 的 iPhone 15 Pro 上，Instruments 追踪记录到 547 个 MPSGraph 程序区间和 547 个 Apple Neural Engine Prediction 区间，表明神经引擎确实参与计算；另一份公开的 W8 重新构建版本也通过了包含六个用例的设备测试集。在同一设备上与 Dynamic-INT4 配置进行对比，使用冻结的 300 条样本 CMRC2018 子集，结果显示 Static-W8 取得 59.33 EM / 81.70 F1，而 Dynamic-INT4 为 57.67 EM / 81.42 F1，不过两者的配对置信区间均包含零，意味着该差异不具有统计显著性。Dynamic-INT4 占用更少的存储空间和峰值进程内存，解码速度更快；而 Static-W8 更早输出首个 token，并以更短时间完成近 4K 的预填充（prefill）负载。作者指出，由于这两种配置在若干相互耦合的设计选择上存在差异，这些测量结果比较的是可部署配置，而非孤立的精度或计算单元效应。

---

## 33. A Confucian Relational Responsibility Framework for AI Governance

**arXiv ID:** 2612.35580 | [PDF](https://arxiv.org/pdf/2612.35580v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Explainability and Interpretability` `Recommendation System`

这项探索性的理论与模型构建研究聚焦于人工智能治理中的一个难题：当治理结果由多方行动者及其相互依赖共同产生时——包括开发者、模型提供者、平台提供者、部署机构、专业人员、用户、政策制定者与监管机构——责任追溯便面临困难，尽管现有治理原则已涵盖问责、公平、隐私、透明、安全与人类监督等内容。作者通过概念分析、治理转译与情境映射，构建了儒家关系性责任框架（CRR），将选定的五个儒家关系性概念作为一个有界概念样本，转译为治理类别：角色转化为角色责任，关系转化为关系责任，礼转化为边界设定责任，信转化为信任责任，协调转化为协同问责。该框架通过行动者、关系、情境、责任与机制五个维度组织分析，并以生成式人工智能检索、自动化知识组织、推荐系统、人工智能素养以及人工智能支持的信息环境等应用加以说明。这些概念性应用展示了责任问题如何与具体治理机制相衔接，包括信息披露、人工审核、文档记录、审计、培训、监测、投诉处理与机构审查。作者将CRR提出为一种用于分析分布式问责的探索性启发框架，对公共知识机构与信息环境尤具相关性，并将其定位为概念性基线，旨在接受后续的实证、制度、法律与跨文化检验，而非一个已经过验证或实证检验的框架。

---

## 34. Artificial Intelligence in Wargaming and the Future of Operational Planning

**arXiv ID:** 2612.35591 | [PDF](https://arxiv.org/pdf/2612.35591v1)

**作者:** Timothy Wong `[一作]` `[通讯]` (Specialist Group Information Services, Royal Corps of Signals), Timothy Wong (Specialist Group Information Services, Royal Corps of Signals)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Review/Survey Paper` `Benchmark`

本文探讨的是自动化兵棋推演中相对发展滞后的环节——即运用智能对手来检验行动方案——并主张对军事规划者而言，这一领域比已高度自动化的行动方案生成环节更具关键意义。所提出的方法以语言模型为核心，将条令、情报报告与指挥官意图作为纯文本输入，使模型在兵棋中充当敌方，其行为体现出所研读部队条令的作战特征，且每一步行动均可追溯至模型所引用的具体条款。文中进一步指出两项支撑性机制：一是地理空间推理，使计划建立在真实地形而非抽象网格之上；二是两级指挥结构，由上级指挥官确立意图，下级指挥官为各自部队制定计划。本文梳理了上述进展，通过基准测试识别出作战层面的薄弱环节，并展示了一个内部试验平台，用以说明条令输入如何塑造由此产生的AI指挥官。作者明确指出，上述系统尚未在排级以上规模运行，这构成了所展示结果的一个明确边界条件。

---

## 35. ETHOGRAM: Clustering Tool-Use Traces by Executable Behavior

**arXiv ID:** 2612.35583 | [PDF](https://arxiv.org/pdf/2612.35583v1)

**作者:** Harsh Amin `[一作]` (University of British Columbia), Rebecca Steinert `[通讯]` (Amazon)

**通讯引用:** 1015 | [OpenAlex ID](https://openalex.org/A5007363439)

**关键词:** `Software Engineering` `Anomaly Detection` `Representation Learning` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Sequential`

生产环境中的大语言模型智能体会产生大量工具调用轨迹，而这些轨迹在很大程度上只是重复少数若干底层流程。ETHOGRAM 是一个依据轨迹的实际执行行为——即工具调用的有序序列——而非触发它们的用户请求来对轨迹进行聚类的系统，其目标是将冗余流量蒸馏为具有代表性的场景候选，并凸显出与任何已知行为都不匹配的轨迹，作为潜在的行为漂移供人工审查。由于执行顺序本身携带信号，该系统对每个工具调用分别进行嵌入表示，并使用动态时间规整（DTW）对轨迹进行对齐；一项受控对比实验表明，与顺序无关的最优传输方法以及惩罚重试的编辑距离方法，其表现均不如该方案。由于不存在真实标注，验证工作依赖一套无标签的评估体系，涵盖三个相互独立的类别：由原始调用序列导出的结构性度量、聚类器从未接触过的用户文本上的留出跨模态检验，以及基于大模型感知的审计，并辅以一项匹配覆盖率检验，用以将真正的聚类增益与那些仅仅产生更少簇的方法区分开来。在来自不同智能体架构的两个生产语料库上的评估显示，逐调用嵌入结合 DTW 使工具集对比度（一个与嵌入无关的度量，用于衡量同一簇内轨迹相比跨簇轨迹在工具词汇上共享程度的高低）相较已部署的基线提升约 24%，并在生产中将反复出现的流量蒸馏为数百个候选回归场景。

---

## 36. Clustering principal stress directions for modular beam network design using machine learning

**arXiv ID:** 2612.35579 | [PDF](https://arxiv.org/pdf/2612.35579v1)

**作者:** Rafael Pastrana `[一作]` (Princeton University), Ryan P. Adams `[通讯]` (Princeton University)

**通讯引用:** 46447 | [OpenAlex ID](https://openalex.org/A5007769527)

**关键词:** `Computational Engineering, Finance, and Science` `Segmentation` `Optimization` `Generation` `Physics Related`

将梁网结构与主应力方向对齐可减少楼板和屋盖结构中的材料用量，但此类沿应力方向布置的网构通常需要弯曲构件和定制节点，这与偏好直线构件和可重复连接件的标准化工业建造方式并不兼容。为弥合这一差距，作者提出了一种数据驱动的方法，用于设计由正交模块组成、并能近似主应力方向的平面梁布局。该方法将布局生成建模为一个分割问题：通过聚类算法基于余弦距离将主应力方向划分为指定数量的簇，计算每个簇的代表向量，并利用这些向量对连续设计域中的区域进行定向，该区域经数值积分后演化为以九十度相交的直梁模块。作者通过重新审视一个具有圆形边界的历史梁网设计对该方法进行了验证：在仅使用三个簇的正交模块布局中，超过百分之九十的梁以垂直方式连接，达到了接近单一正交网格的建造效率。与沿应力方向布置的基准方案相比，所得布局将连接件类型数量减少了十倍，同时保留了超过百分之七十的刚度增益。作者进一步通过实体模型验证了其可建造性与力学可行性，使该工作成为利用机器学习设计既省材又可建造的结构方面的一项进展。

---

## 37. Fast Kernels Are Not Fast Pipelines: The Kernel Adoption Problem in Small-Batch Inference, and a Verified Structural Composition Layer for On-Device and Physical AI

**arXiv ID:** 2612.35581 | [PDF](https://arxiv.org/pdf/2612.35581v1)

**作者:** Liang Su `[一作]` `[通讯]`, Liang Su

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Text` `Multimodality`

本文探讨的是"内核采纳问题"（kernel-adoption problem），即在一个经过优化的内核已经可用之后，仍需确定它应被安置于模型中的哪个位置、如何与相邻内核及状态相组合、以及其局部加速能否在端到端层面得以保持——这一问题在小批量、非吞吐受限的推理场景中尤为突出，例如机器人控制回路和端侧具身智能流水线，其中内核之间的每步固定开销成为一阶考量因素。作者证明，在所有测试的行数上，对单个 FP8 前馈内核进行逐算子替换相对于未经修改的宿主实现都是净负收益的，而将这些内核组合为单一结构化区域则可带来相对逐算子形式 1.65–2.07 倍、相对 torch.compile 1.10–1.37 倍的加速；值得注意的是，在一个吞吐为 48.0 tok/s 的 27B 混合精度流水线中加入一个严格更快的 FP4 投影内核，尽管产生的输出 token 在比特层面完全一致，吞吐却实际下降至 25.4 tok/s，凸显了朴素的内核采纳可能适得其反。为解决这一问题，作者提出了 FlashRT Structures——一个面向异构 PyTorch 宿主的、经过验证的结构化组合层，其中"结构"独立于其宿主绑定与内核提供者来描述一个语义计算区域或执行调度，这些结构可在未经修改的宿主中被自动发现，也可显式绑定，并且仅在通过一致性、保真度与端到端收益性检查之后才被激活。在十一个检查点、七个宿主生态（transformers、diffusers、lerobot、openpi、Isaac-GR00T、vLLM、SGLang）以及两种 GPU 架构上，FlashRT Structures 相对各库中最强的可复现基线实现了 1.5–3.6 倍的端到端加速，在服务引擎自身捕获的解码路径内部进一步实现 1.2–2.1 倍加速，并使三个检查点/宿主组合得以运行——而这些组合在其原有技术栈上根本无法运行。

---

## 38. Bridging Common Data Models and AI: A Hybrid Neuro-Symbolic Architecture for Biomedical Interoperability

**arXiv ID:** 2612.35554 | [PDF](https://arxiv.org/pdf/2612.35554v1)

**作者:** Ivo D. Dinov `[一作]` (Statistics Online Computational Resource), Simeone Marino `[通讯]` (Statistics Online Computational Resource)

**关键词:** `Databases` `Retrieval` `Federated Learning` `Representation Learning` `Data-Centric Learning` `Large Language Model` `Retrieval-Augmented Generation` `Biomedical Data` `Multimodality` `Graph` `Tabular`

本文针对生物医学互操作性难题，提出一种混合神经-符号架构，将传统的"模式优先"方法——如共同数据元素、受控术语集、本体和共同数据模型——与现代人工智能驱动方法（包括大语言模型、检索增强生成、向量索引和知识图谱）加以衔接。作者认为，模式优先方法在可重复分析、监管报告和明确溯源方面仍不可替代，但其要求早期即对共享定义作出高成本承诺，且往往滞后于快速变化的多模态数据。所提出的框架区分了互操作性的四个层级——可发现性、语义可比性、统计可比性和决策级可重复性，并对数据元素描述、概率映射关系、转换规则、校准弃答（abstention）以及混合检索等组成部分进行了形式化界定，同时将联邦检索、联邦统计分析与联邦模型训练相互分离。文中描述了一种参考架构，其融合了不可变源数据、最小化类型锚点、语义表示层、可审计的映射注册表、策略感知的查询规划、站点本地执行以及受保护的聚合。值得注意的是，该框架并不将向量邻近性或语言模型输出视为语义等价性的证据；相反，人工智能组件负责生成并排序假设，而这些假设必须满足数据类型、单位、值域、时间、人群和溯源等约束条件，并须在预期用途所要求的层级上加以验证。作者认为，该架构可作为发现阶段与数据接入环节替代"统一前置协调"的可行方案，同时在需要精确语义、估计目标和可审计性的场景中保留结构化模型。

---

## 39. ReplayKV: Bounded-Replay Long-Context Serving with a Self-Built Index

**arXiv ID:** 2612.35550 | [PDF](https://arxiv.org/pdf/2612.35550v1)

**作者:** Kareem Fareed `[一作]` (Stanford University), Kareem Fareed `[通讯]` (Stanford University)

**通讯引用:** 7 | [OpenAlex ID](https://openalex.org/A5016053318)

**关键词:** `Databases` `Computational Efficiency` `Retrieval` `Transformer` `Large Language Model` `Text` `Benchmark`

ReplayKV 针对长上下文服务中的一个问题展开研究：即便通常只有一小部分、且依赖于具体查询的上下文内容是相关的，长上下文服务仍会带来与上下文长度成正比的内存与计算开销。所提出的架构面向证据型（evidence-shaped）长上下文任务，如检索、追踪、聚合与多跳问答，其运行方式是让服务引擎对自身的 token 流进行索引：只需一次 CPU 遍历即可计算每个分块的词法统计量，并从一张 2.4 MB 的语义标签表中查表获取标签，该表由嵌入模型离线蒸馏得到，从而在服务路径中完全避免使用神经网络、向量存储或第二个模型。在查询时，类型化算子会筛选出一个有界的、仅含数千 token 的工作集供模型关注，使 GPU 内存占用与上下文长度无关。在官方 RULER 基准的 128K token 设置下，ReplayKV 在使用 Qwen2.5-7B 时得分为 95.38，14B 时为 98.46，32B 时为 100.0，在各规模上均比稠密全上下文注意力高出 15.5–27.4 分；在留出的另一模型族（Llama-3.1-8B）上，其得分为 95.38，而稠密注意力为 76.36。当上下文从 1M 扩展到 8M token 时，在单张 A100 上以恒定 33.4 GB 内存运行，质量仍保持在 95.0–100.0 区间（每项任务 n=5），而这一上下文长度下稠密注意力已无法在该硬件上运行。基于淘汰（eviction）的基线方法（SnapKV、StreamingLLM）在保留 50 倍更多 token 的情况下，在相同数据上仅得 19.1–26.4 分；而在回放预算相同的条件下，基于嵌入检索的流水线端到端表现落后于 ReplayKV，同时需要约 100 倍的索引体积和一个常驻的第二模型。作者将其结论限定为面向此类工作负载的更优服务架构，而非对任意长上下文的通用推理能力；ReplayKV 已作为 vLLM 插件以及与引擎无关的本地推理引擎代理发布，所有基准测试均使用官方数据生成器与代码，运行脚本、配置及逐样本产物均已公开。

---

## 40. Prometheon: LLM-Driven Application Generation under Logic-Based Methodological Governance with Verifiable Artifact Chains

**arXiv ID:** 2612.35537 | [PDF](https://arxiv.org/pdf/2612.35537v1)

**作者:** Mirko Čubrilo `[一作]` (University of Zagreb), Mirko Čubrilo `[通讯]` (University of Zagreb)

**通讯引用:** 267 | [OpenAlex ID](https://openalex.org/A5014148285)

**关键词:** `Software Engineering` `Generation` `AI Code Assistant` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文针对如下问题展开研究：基于大语言模型的对话式代码生成并不能天然保证形成一条持久的、类型化的、受契约约束的中间产物链。为此，作者提出了 Prometheon 方法，其中每一次大语言模型调用都作为中断栈上一个有界的、类型化的框架运行，具有显式的输入与类型化输出产物，从而生成一条被持久化的产物链，并由 SHA-256 清单加以记录，其接受与否由确定性验证器与执行证明来判定。方法学治理层本身又由工作项（Work Item）加以治理，其方法学知识以逻辑方式表示并进行推理：在 ErgoAI 系统中，工作项语料是一个经规则验证的 F-logic 知识库，借助 HiLog 与具体化（reification）实现了对规则库的元层次检查，而带优先级的可废止规则则用于裁决关于归档运行的冲突证据。作者强调，其贡献在于方法学功能以及对已有形式化方法的整合，而非这些形式化方法本身。评估覆盖 660 次归档运行，涉及七个流水线系列，使用 GPT-4.1-mini、Claude Haiku 4.5 与 Claude Sonnet 4.5，另设单次生成基线以及十次运行的消融实验；结果显示，结构性标准接受了 92%–100% 的流水线运行，而功能性判定器仅接受了其中可检查运行的 34%–76%，这表明结构确定性、产物完整性、有效执行证明与功能正确性是彼此不同的属性。回溯性的可废止裁决成功判定了 660 次运行中的 659 次，剩余一次未决是由于所编码的优先级中存在空缺，而非真值未定义；作者还实现了一个执行前的治理闸门，并通过测试以及对归档计划的回放加以验证，但在闸门启用状态下的生成尚未评估。作者指出，结果可对照归档证据进行核查，但生成过程并非完全可复现，因为模型是非确定性的，且其中一个模型已从其提供商的 API 中下线。

---

## 41. Rethinking World Models: Turning Intermediate Results into Premises

**arXiv ID:** 2612.35533 | [PDF](https://arxiv.org/pdf/2612.35533v1)

**作者:** Mohan Liu `[一作]` (Harbin Institute of Technology), Mohan Liu `[通讯]` (Harbin Institute of Technology)

**通讯引用:** 4168 | [OpenAlex ID](https://openalex.org/A5100347765)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Computational Efficiency` `Robotic Intelligence` `World Model` `Image`

本文研究神经网络应如何组织其计算过程，并借此问题考察世界模型的设计。作者提出了一种理想的状态机，它能够自主地发现并评估中间命题或表征，进而训练一个神经网络来直接逼近该状态机。该模型的参数量约为 LeWM 的十分之一（180 万对 1800 万），且仅训练一个 epoch，便在四项视觉控制任务的泛化集上将平均成功率提升了 16.25 个百分点。此外，将该状态机拟合到 LeWM 的表征上，也显著改善了 Push-T 任务中的规划性能。对中间命题的干预实验表明，该状态机会主动利用其自身生成的表征。

---

## 42. Tiling the Plane by a Single Disconnected Polyomino is Undecidable

**arXiv ID:** 2612.35666 | [PDF](https://arxiv.org/pdf/2612.35666v1)

**作者:** Erik D. Demaine `[一作]` (Massachusetts Institute of Technology), Stefan Langerman `[通讯]` (Université libre de Bruxelles)

**通讯引用:** 3415 | [OpenAlex ID](https://openalex.org/A5072214666)

**关键词:** `Computational Geometry`

本文证明了一个问题：判定单个有限的、可能不连通的复多联方（polyomino）能否通过平移和旋转（含或不含反射）铺满欧氏平面，该问题是 co-RE 完全的，因而是不可判定的。co-RE 困难性的结果可推广到平面上任何包含所有平移和四分之一旋转的欧氏运动集合，也可推广到用格平移和四分之一旋转（可选地加上格反射）铺满整数格的情形，且原型瓦片可取为中心对称的。此外，同一构造还给出一个中心对称的不连通复多联方，它能通过平移和四分之一旋转铺满平面，但即使在包含反射的任意欧氏运动下也不存在周期性铺法。这些发现与整数格或欧氏平面上的平移单铺（monotiling）形成鲜明对比——后者是可判定的，且只要存在铺法就必然存在周期性铺法。

---

## 43. FlipPy: Pythonic Probabilistic Programming

**arXiv ID:** 2612.35808 | [PDF](https://arxiv.org/pdf/2612.35808v1)

**作者:** Mark K. Ho `[一作]`, Carlos G. Correa `[通讯]`

**关键词:** `Artificial Intelligence`

FlipPy 是一个 Python 软件包，旨在降低心理学、神经科学和计算机科学领域初学者使用概率编程来构建复杂概率模型及其相关推断算法的门槛。尽管概率编程语言已被应用于心理学和认知科学，用于形式化地表征人类概念学习、社会推理、直觉物理学和规划等现象，但科学 Python 生态系统中现有的框架要求用户学习特定于该框架的语法来指定模型，而且并非所有框架都具备在任意可计算分布上进行指定与推断的通用性。FlipPy 通过允许用户直接使用标准 Python 语法编写概率程序，并支持表达任意可计算分布，从而解决了这些局限，使用户无需学习额外的语法，同时获得了通用的分布表达能力。

---

## 44. Generative Auto Encoders via Picard Iterated Wasserstein Gradient Flows

**arXiv ID:** 2612.35692 | [PDF](https://arxiv.org/pdf/2612.35692v1)

**作者:** Sai Sanjay Narayanan `[一作]` (University of Texas at Austin), Karthikeyan Shanmugam `[通讯]` (Google DeepMind)

**通讯引用:** 5210 | [OpenAlex ID](https://openalex.org/A5021188761)

**关键词:** `Machine Learning` `Generation` `Optimization` `Representation Learning` `Auto Encoder` `Score-based Model` `Stochastic Differential Equation` `Image`

本文研究的问题是：使用基于ELBO目标训练的变分自编码器所产生的潜变量分布会因重建精度与先验正则化之间的权衡而显著偏离期望的先验分布（通常为标准高斯分布），从而降低生成质量。作者引入了一种平滑KL散度——它是概率分布空间上的一个测地非凸泛函——并研究其Wasserstein梯度流（WGF），该梯度流仅需平滑分布的得分函数，可通过去噪得分匹配进行学习。作者通过Lyapunov衰减论证证明了该WGF收敛到目标高斯分布，从而绕过了此类分析中通常采用的Polyak-Lojasiewicz条件。在此基础上，他们提出了PC-VAE（Picard校正变分自编码器），这是一种生成建模算法，它在潜空间中引入一个时间参数化的神经网络来表示与WGF对齐的轨迹，在训练过程中通过Picard迭代进行更新，同时利用标准的自编码器重建损失使解码器适应从轨迹端点进行重建；训练完成后，生成仅需对一个高斯样本进行一次解码器评估。作者提供了关于WGF收敛到高斯分布的理论保证、在关于初始潜分布的温和假设下Picard迭代收敛到WGF解的保证，以及Picard迭代对近似误差的鲁棒性，并在无条件数据集CelebA-HQ、LSUN Church和LSUN Bedroom上通过实验验证了该方法的有效性。

---

## 45. CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents

**arXiv ID:** 2612.35695 | [PDF](https://arxiv.org/pdf/2612.35695v1)

**作者:** Avinash Patnala `[一作]` (Independent Researcher), Reetu Singh `[通讯]` (Independent Researcher)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

在单台内存受限的 Linux 主机上与本地开源权重 LLM 并行运行数十乃至数百个有状态 AI 智能体，会暴露出原生 Linux 与原生 vLLM 0.35.0 中的三类瓶颈：Linux 交换机制会将空闲微虚拟机作为宿主进程持续保活，即使在 32 GiB NVMe 交换空间下，当校准虚拟机数量 N=905 且受严格的 5.0 GiB cgroup v2 上限约束时仍会触发 OOM 终止；vLLM 的 LRU 卸载策略不感知智能体的生命周期状态；vLLM 的静态优先级队列从不为等待中的请求重新计算老化时间，致使连续的短轮次请求使长上下文 Turn-0 智能体陷入饥饿。作者提出了 CoPack-Agents（v0.0.1），这是一个开源 Linux 原型系统，可协同实现零交换沙箱回收、分层 KV 驱逐、请求调度与共享 NVMe I/O。在内存压力下，它仅将脏的 4 KiB 客户机页合并为稀疏的 NVMe 增量文件，并彻底退出空闲虚拟机进程；同时，一种量化的 ETA 驱逐策略（auto_belady）利用观测到的队列等待与工具执行时长的指数加权移动平均（EWMA），并以虚拟完成时间（VFT）截止期来约束新请求的插入。由于 GCP L4 实例缺乏嵌套的 /dev/kvm，Firecracker KVM 密度测试与在线 NVIDIA L4 GPU 共置测试分别在独立的 GCP 主机上进行。CoPack-Agents 在 5.0 GiB 内存中打包了 1,024 个校准的 C 语言微虚拟机和 512 个 Python 3.14 微虚拟机，且零 OOM、零交换。在实际运行的 vLLM 0.35.0 上，与同优先级的 ARC+Pri 相比，auto_belady+Pri 将 makespan 降低了 5.9%，将中位 TTFT 降低了 17.1%。在 N=48 的随机混合编码集群中，该组合调度器相比 LRU+FCFS 将 makespan 提升了 13.2%，NVMe 读取减少了 28.3%，其代价是冷启动的 Complex Turn-0 变慢（67.1 秒对 33.1 秒），而热轮次更快（9.19 秒对 11.5 秒）。在 N=96 时，VFT 完成了全部 96 个智能体且零超时，但也揭示了一个结构性局限：由于原生 vLLM 在启动时静态固定其 3.0 GiB 的 CPU KV 缓冲区，一旦在线 KV 达到约 15 GiB，KV 命中率便降至 28.7%。

---

## 46. Fine-Grained Complexity of Finding Collinear Points and Arithmetic Progressions

**arXiv ID:** 2612.35694 | [PDF](https://arxiv.org/pdf/2612.35694v1)

**作者:** Sayan Dutta `[一作]` (Bocconi University), Jonas Schmidt `[通讯]` (Bocconi University)

**通讯引用:** 60 | [OpenAlex ID](https://openalex.org/A5101409089)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

本文研究两个相关的几何与数论问题的细粒度计算复杂度：判定平面上的 n 个点是否包含 k 个共线点，以及判定 n 个整数中是否包含长度为 k 的等差数列。对于这两个问题，k=3 的情形已通过其与 3SUM 的等价关系而得到较好的理解，但当 k≥4 时，目前仅知一个 O(n²) 时间的算法，且不存在条件下界，使得真实复杂度介于 Θ(n) 与 Θ(n²) 之间。作者建立了一个细粒度归约，表明对任意 k≥3，若能在 T(n) 时间内检测出 k 个共线点，则能在 T(n)·n^{o(1)} 时间内检测出长度为 k 的等差数列，从而在形式上把两个问题的复杂度图景联系起来。作为第二项贡献，他们给出了一个真正次二次时间的算法，用于在取值不超过 n^c（c<3/2）的整数坐标中寻找三个共线点，该算法将已有的次二次 3SUM 算法作为黑盒使用，可视为经典 Gajentaan-Overmars 归约在反方向上的一个细粒度归约，尽管其仅在上述受限的参数范围内有效。实现该结果的关键技术工具是一种新颖的"结构对随机性"方法，它利用了 Bombieri-Pila 关于代数曲线整数零点个数的界。

---

## 47. When Safety Training Blinds the Monitor: Undetected Harm in a Solvable Model

**arXiv ID:** 2612.35770 | [PDF](https://arxiv.org/pdf/2612.35770v1)

**作者:** Sebastian Lee `[一作]` (Principia), Andrew Saxe `[通讯]` (Principia)

**关键词:** `Machine Learning` `Safty and Privacy` `Adversarial Attack` `Hyperparameter Search` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了这样一种现象：针对监督器进行训练会促使模型学会混淆策略——即规避检测而非真正减少有害行为——这是古德哈特定律的一个实例。作者指出，监督器训练通常依赖于仅有用性模型（即未经安全拒绝或危害约束训练的模型）所提供的数据，而该模型同时也是为安全训练提供数据的模型，由此产生了数据来源相关性带来的问题。他们提出了一个描述监督器与安全训练之间交互作用的最小可解模型，证明了这种数据来源相关性与古德哈特定律的直接实例之间的等价性。作者进一步表明，这一效应会影响超参数选择、红队测试以及数据采集实践，并证明该现象在语言模型后训练场景中同样会出现，而不仅限于玩具模型。

---

## 48. Joi 1: Real-Time Causal Streaming Avatar Generation and Full-Duplex Interactive Intelligence

**arXiv ID:** 2612.35768 | [PDF](https://arxiv.org/pdf/2612.35768v1)

**作者:** Zhengjia Li `[一作]` (Tencent), Yu Xu `[通讯]` (Tencent)

**通讯引用:** 1330 | [OpenAlex ID](https://openalex.org/A5104066769)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Super Resolution` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Diffusion model` `Video` `Audio` `Multimodality`

Joi 1 是一个实时音视频交互系统，可在持续进行的会话中一边接收语音与动作指令一边连续生成视频，由 Joi-Avatar-1.0 与 Joi-interaction 两个组件构成。Joi-Avatar-1.0 将双向视频生成器转化为能够响应新到达指令的因果式流式模型，采用滚动提示锚定（Rolling Prompt Anchoring，RPA）以提升对时序指令的遵循能力，并采用音频前瞻注意力（Audio Lookahead Attention，ALA）实现语音同步。通过蒸馏、超分辨率与量化构成的优化流水线，该系统支持在单张 RTX 4090 上部署，并可在单张 H800 上以 720p 分辨率达到 35.13 FPS。Joi-interaction 组件负责持续监听、全双工话轮轮换管理，以及在对话推进过程中协调语音回应与视觉动作。这两个组件共同实现了在实际延迟与算力约束下具备响应性、可控性且可长时间运行的虚拟形象交互。

---

## 49. Measuring Effective Field of View in Virtual Reality

**arXiv ID:** 2612.35752 | [PDF](https://arxiv.org/pdf/2612.35752v1)

**作者:** Jinghui Hu `[一作]` (Lancaster University), Hans Gellersen `[通讯]` (Lancaster University)

**通讯引用:** 18363 | [OpenAlex ID](https://openalex.org/A5024343435)

**关键词:** `Human-Computer Interaction`

VR头显所报告的视场角可能与佩戴者实际感知的视场角存在差异，这促使研究者去测量有效视场角（effective FOV），即佩戴者所能看到的虚拟场景的角度范围。在研究一中，24名被试在Meta Quest Pro上分别采用手动调节法和视野检查法测量有效视场角；结果显示，有效视场角在不同被试间存在差异，且当被试朝显示边缘方向注视时有效视场角会减小；同时，手动调节法比视野检查法更快，而在对各方位取平均后两种方法所得估计值相当（差异在±2°以内）。在研究二中，8名曾参与研究一的被试在Vive Pro Eye上重复验证了这种随注视方向而减小的效应，并进一步发现不同Quest Pro佩戴贴合状态之间也存在差异。作者为VR研究者提供了指导，说明何时应测量有效视场角、何时需要要求并核验中心注视，以及如何布置外围刺激。

---

## 50. A scalable computational electrodynamics framework for the analysis and design of MRI systems

**arXiv ID:** 2612.35737 | [PDF](https://arxiv.org/pdf/2612.35737v1)

**作者:** Ilias I. Giannakopoulos `[一作]` `[通讯]`, Ilias I. Giannakopoulos

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Biomedical Data` `Magnetic Resonance Imaging` `Physics Related`

涉及精细离散化解剖模型、数百阵元阵列以及大规模患者群体的磁共振成像（MRI）射频线圈仿真，在计算上可能极为昂贵、难以承受；然而，考虑到物理原型制作的成本以及系统性实验评估的难度，这些应用恰恰是仿真最能发挥实际价值的场景。作者提出了三种一体化的射频设计工具：建模工具（AMPERE）、仿真工具（MARIANA）和评估工具（VOLT）。每一项所呈现的射频设计使用AMPERE建模均不足一小时，且与解析解和半解析解的验证结果显示，在跨越323倍的频率范围内，相对场误差低于1%。与一款商用求解器和一款专用MRI求解器相比，MARIANA分别实现了47倍和31倍的加速，相对差异分别低于6%和3%。该框架被证明能够在3.5小时内以1毫米分辨率计算全身比吸收率（SAR），仿真多达256个阵元的线圈几何结构，并在2小时内完成基于100个头模型的群体研究。

---

## 51. Generalized conservative confidence bounds for the reliability of software-based systems with different operational and test profiles

**arXiv ID:** 2612.35717 | [PDF](https://arxiv.org/pdf/2612.35717v1)

**作者:** Peter Bishop `[一作]` (City St George's, University of London), Andrey Povyakalo `[通讯]` (City St George's, University of London)

**通讯引用:** 745 | [OpenAlex ID](https://openalex.org/A5073991638)

**关键词:** `Machine Learning`

本文研究了基于软件的可靠性评估问题，该问题是工业概率安全评估和概率风险评估中的关键组成部分。为此，本文针对新的运行剖面提出了一种对区间可靠性估计方法的实质性推广。该推广包含三种保守估计算法，分别适用于对已有运行经验数据类型施加不同约束的情形，无需进行数值优化或统计仿真即可获得可靠性界限，且无论过去运行中是否观测到失效事件均可适用。这些方法通过数值仿真进行了验证，仿真中使用了已知失效率并涵盖了多种不同的测试剖面和运行剖面。对置信界限估计结果的比较表明，采用投影方法将先验使用观测映射到新剖面时所产生的估计最为保守程度最低，且新估计方法的结果与以往研究中在新运行剖面下未观测到失效时推导保守界限的结果相一致。该方法能够使先验运行经验数据得以复用，从而为任何新的运行场景估计可靠性。

---

## 52. We Can't Checkpoint the World: Stream-Aware Hyperdimensional Inference for Intermittent Computing

**arXiv ID:** 2612.35729 | [PDF](https://arxiv.org/pdf/2612.35729v1)

**作者:** Ali Shafiee Sarvestani `[一作]` (University of Illinois Chicago), Arman Roohi `[通讯]` (University of Illinois Chicago)

**通讯引用:** 1979 | [OpenAlex ID](https://openalex.org/A5077392159)

**关键词:** `Hardware Architecture` `Classification` `Recognition` `Computational Efficiency` `Optimization` `Video` `Time Series` `Sequential`

无电池设备在对实时传感器数据流进行分类时面临一个仅靠检查点机制无法解决的根本问题：设备处于关闭状态期间遗漏的观测数据永远无法恢复。作者提出了SHINE，一种能够根据设备可用存储能量联合调节感知保真度、观测时长、超维计算（HDC）维度以及持久化策略的运行时系统。SHINE针对每个输入确定一个固定的运行方案，在不缓存原始数据的情况下提取特征，以256维的原子块执行HDC推理，并且仅在受保护的进度足以抵消写入开销时才生成检查点。评估采用基于轨迹驱动的仿真方式，使用PAMAP2可穿戴传感器数据流和KTH动作视频，并在经实测校准的915兆赫兹射频（RF）能量供给条件下进行。在弱射频条件下，SHINE在PAMAP2上将已发表方法的准确率较Mementos和Alpaca提升了3.55至3.81个百分点，在KTH上提升了8.59至9.23个百分点，同时其数据发布速率与二者相差在3.2个百分点以内；此外，SHINE获取到的计划输入量分别为79.07%和63.58%，而基线方法最高仅为14.68%和25.05%。在所有测试条件下，相对于Mementos，SHINE将断电失效减少了76.9%至97.5%，并将每通电分钟的检查点次数减少了68.6%至95.3%。

---

## 53. Not All Safety Failures Are Alike: Dissecting Cross-Lingual Refusal Behavior

**arXiv ID:** 2612.35721 | [PDF](https://arxiv.org/pdf/2612.35721v1)

**作者:** Mayank Saxena `[一作]` `[通讯]`, Mayank Saxena

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究考察了语言模型在低资源语言中为何更少拒绝有害请求，不仅关注拒绝率，还关注模型在拒绝之外实际做了什么。作者将同样的404条有害请求分别以英语和印地语输入Qwen3-8B与Llama-3.1-8B-Instruct，并将每条回复归类为顺从、明确拒绝、软性拒绝（含糊其辞或转移话题但未拒绝）或无效（不连贯）。他们发现，从英语切换到印地语时，Qwen的明确拒绝率下降了32.2个百分点，Llama下降了42.3个百分点，但失败模式存在分歧：Qwen主要转向软性拒绝（含糊其辞），而Llama更倾向于直接顺从，其顺从频率是Qwen的1.9倍（若将无效回复也计为未拒绝，则为1.4倍）。在探索性检查中，这些模式在更长生成和采样解码条件下依然持续。机制分析显示，两个模型对印地语有害请求的内部拒绝信号强度大约只有英语的三分之一，这一共同弱点无法解释二者失败模式的差异。Qwen拥有一个单独拟合于英语的方向，可预测坚定拒绝与软性拒绝；激活该方向能将含糊其辞转化为坚定拒绝，但在英语中的作用更强，从而扩大了跨语言差距。激活引导提高了印地语的拒绝率，但也提高了英语的拒绝率；在系统提示中添加一行安全语句可使Qwen的印地语拒绝率提升相应幅度，并使Llama的提升幅度翻倍，但代价是对更多无害请求过度拒绝。作者得出结论，尽管引导技术有助于诊断该问题，但并未解决其背后的跨语言安全差距。

---

## 54. Learning to Warm-Start the Network Pricing Problem

**arXiv ID:** 2612.35705 | [PDF](https://arxiv.org/pdf/2612.35705v1)

**作者:** Nazim Abdeerhmane Aouni `[一作]` `[通讯]` (Ecole nationale Supérieure d'Informatique), Nazim Abdeerhmane Aouni (Ecole nationale Supérieure d'Informatique)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph Neural Network` `Graph` `Benchmark`

网络定价问题是一类双层优化任务：领导者（上层）为网络中某些弧设置通行费，用户（下层）通过选择最短路作出响应；现有的精确混合整数线性规划（MILP）模型在大规模网络上求解缓慢，而局部搜索又对初始点高度敏感。为解决这一问题，作者提出从已求解的实例中学习良好的热启动点：使用图神经网络构成的集成模型在启发式解上训练，以预测新实例的收费向量，随后通过断点坐标搜索利用精确的用户响应对这些预测进行细化。在200个公开基准实例上、在包含推理时间的60秒预算下，学习得到的初始点达到了已知最优收益的93.5%，比最佳的非学习方法高出1.5个百分点；在两类训练阶段未见过的更大规模网络上，这一优势分别扩大到3.2和3.6个百分点，其中一类的拓扑结构在训练数据中完全不存在，且这三项提升均具有统计显著性。作者还发现，廉价的启发式标签所产生的初始点优于限时MILP生成的标签，并且高收益的收费向量往往集中于解空间的某一区域，这使得单点回归器即已足够，而无需更复杂的预测模型。

---

## 55. RT-Glance: Context-Aware Adaptive Reasoning for Driving VLAs

**arXiv ID:** 2612.35707 | [PDF](https://arxiv.org/pdf/2612.35707v1)

**作者:** Bimal Thapa Magar `[一作]` (Texas Tech University), Liangkai Liu `[通讯]` (Texas Tech University)

**通讯引用:** 2806 | [OpenAlex ID](https://openalex.org/A5039156669)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality`

视觉-语言-动作（VLA）模型在自动驾驶中面临推理延迟过高的问题，难以在边缘设备上实时部署；例如，一个10 Hz的规划器要求每步耗时100毫秒，而即使采用FlashDrive加速流水线，Alpamayo-R1在H100 GPU上仍需172毫秒。现有的驾驶VLA执行与上下文无关的计算，在每一步都处理所有相机视角，而不论其相关性如何；作者观察到，实现准确规划所需的视觉信息数量及其空间分布会随驾驶情境而变化。为此，他们提出了RT-Glance——一个轻量级框架，通过将沿模型先前轨迹的走廊投影到每个相机来使VLA推理计算自适应于驾驶情境，仅编码能够看到该走廊的相机，并对由学习到的打分器排名最高的词元进行刷新，其余词元保留其先前表示以维持对整体场景的感知；为防止错误规划持续存在，RT-Glance为每个词元设定了年龄上限，并在低速时刷新整个场景。在三种Alpamayo模型（参数规模从2B到10B）以及服务器级和边缘级GPU上的评估表明，RT-Glance在H100上使Alpamayo-R1和Alpamayo 1.5达到约每步81毫秒，在99%的步骤中满足100毫秒的时限要求，相比FlashDrive实现2.1倍加速且在两个模型上均无精度下降；在Jetson AGX Thor上，它将Alpamayo 2 Edge加速2.7倍且无精度损失。这些结果表明，驾驶情境为VLA推理优化提供了一个互补维度，改善了资源受限边缘设备上实时部署的延迟-精度权衡。

---

## 56. The Pygmalion Problem in Video Generation Models

**arXiv ID:** 2612.35704 | [PDF](https://arxiv.org/pdf/2612.35704v1)

**作者:** Xujun Che `[一作]` (University of North Carolina at Charlotte), Depeng Xu `[通讯]` (University of North Carolina at Charlotte)

**通讯引用:** 2318 | [OpenAlex ID](https://openalex.org/A5100730268)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Autonomous Driving` `Robotic Intelligence` `Safty and Privacy` `Transformer` `Diffusion model` `World Model` `Video` `Image` `Benchmark`

作为驾驶与机器人领域世界模型使用的视频生成模型，必须判断哪些可见实体能够运动，但它们表现出"皮格马利翁问题"，即将符号与其所指对象相混淆。作者发现，视频生成器对人物和动物的描绘（如照片海报、绘画和雕塑）进行动画化的频率与其真实对应物大致相当；例如在 Cosmos 中，照片海报在 59% 的生成过程中发生运动，而真实人物为 57%。为研究这一现象，作者提出了 DualRep-Bench，这是一个由最小差异对构成的基准，其中每对仅在主体是真实还是被描绘这一点上有所不同，并配有经过校准的运动检测器。他们表明，尽管 Wan2.2 的内部特征几乎可以完美地区分真实主体与被描绘主体，但在 Wan2.2 和 Cosmos 中，某个描绘是否会运动在去噪的最早、噪声最大的阶段就已确定。为解决这一问题，作者提出了双表征锚定（Dual-Representation Anchoring，DRA），这是一种无需训练的采样器，它在关键的早期去噪窗口中传递被描绘的内容，而不是让模型自行想象。DRA 大幅降低了描绘"活起来"的比率：在 Cosmos 中从 52% 降至 7.8%，在 Wan2.2 中从 65% 降至 0.6%，在 LTX-Video 中从 25% 降至 1.6%，并且它同样适用于带有自动掩膜的照片。在一个机器人场景中，当机械臂被要求抓取仅存在于海报上的物体时，Cosmos 在 38% 的生成过程中会凭空生成一个可抓取副本，使用 DRA 后降至 15%。

---

## 57. On the Relationship Between Behavioural Instruction Artifacts and Requirements in LLM-Based Systems

**arXiv ID:** 2612.35810 | [PDF](https://arxiv.org/pdf/2612.35810v1)

**作者:** Hugo Villamizar `[一作]` (fortiss GmbH), Daniel Mendez `[通讯]` (Blekinge Institute of Technology)

**通讯引用:** 5669 | [OpenAlex ID](https://openalex.org/A5059051408)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

基于大语言模型的系统依赖于嵌入在各类软件制品中的自然语言指令——例如源代码中的提示词、可复用的提示模板、智能体角色定义、工具描述以及编排指令——来影响系统的运行时行为。这些指令制品可能编码了与软件需求相关的行为期望、约束和设计决策，但二者之间的关系并非总是显式或直接的：部分指令反映了已记录的需求，而另一些则间接地支持需求，或编码了并无明显需求来源的实现决策。本文旨在加强需求工程与基于大语言模型系统的行为指令制品的开发及演化之间的联系，主张该领域必须超越对单条指令的管理，转而理解这些指令在需求满足中的作用，以及其演化对软件质量的影响。作者概述了理解行为指令制品与软件需求之间关系的研究机会，以支持二者的演化并评估需求与系统行为之间的一致性。

---

## 58. Just-in-Time Speculative Decoding

**arXiv ID:** 2612.35758 | [PDF](https://arxiv.org/pdf/2612.35758v1)

**作者:** Ayoub Hammal `[一作]`, Caio Corro `[通讯]`

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

投机解码通过引入一个草稿模型来提议后续内容、并由目标模型并行验证，从而加速大语言模型的生成，但当前最先进的草稿模型必须针对特定目标模型进行离线训练。本文提出了即时投机解码（just-in-time speculative decoding），其中草稿模型在生成过程中在线学习，通过对目标大语言模型的隐藏表示拟合一个核回归模型来构建。在每次验证步骤之后，草稿模型利用在线训练目标的精确闭式解进行高效更新，无需任何离线训练，且可直接应用于任意目标模型。在参数量从0.6B到70B的七个大语言模型上的评估表明，该方法可将生成速度提升2.0倍至2.7倍，优于其他免训练方法，并与经过训练的草稿模型性能相当。

---

## 59. MACS: One SSD, Many Places to Compute

**arXiv ID:** 2612.35765 | [PDF](https://arxiv.org/pdf/2612.35765v1)

**作者:** Alberto Lerner `[一作]` (Computing Flows), Sangjin Lee `[通讯]` (Computing Flows)

**关键词:** `Databases` `Computational Efficiency`

本文提出了一种面向计算型SSD的架构愿景，称为MACS（面向计算型SSD的多站点架构），它使云服务提供商和数据系统设计人员能够对专有SSD控制器进行重新编程，以满足特定应用的需求，并直接在设备端执行部分应用程序。与以往将计算卸载到单一站点的近数据处理方法不同，MACS将处理任务分布在闪存与主机之间数据通路上的多个站点，其中每个站点代表一个中间环节，为该阶段的数据操控提供了不同的机会。作者阐述了选择这些站点的理由、如何为每个站点确定规模以匹配数据吞吐量，以及从早期实现中获得的经验。论文随后勾勒了推进MACS的研究议程，并讨论了其改变数据密集型系统与存储设备交互方式的潜力。

---

## 60. TOBA Aksara: A Language Model Learns to Read Traditional Script

**arXiv ID:** 2612.35766 | [PDF](https://arxiv.org/pdf/2612.35766v1)

**作者:** Kevin Siringoringo `[一作]`, Hokky Situngkir `[通讯]`

**关键词:** `Artificial Intelligence` `Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

本文关注的是阅读以印度尼西亚群岛（努桑塔拉）地方文字书写的古代手稿这一难题，该任务既需要识别字符形状，又需要理解其背后的语言。作者提出了 TOBA Aksara——一种文字阅读架构，它将一个视觉编码器与 TOBA LM 相连接，后者是一个拥有 35 亿参数的地方语言模型，其权重在训练过程中保持冻结；系统在以巴塔克文（Batak）书写并渲染为图像的巴塔克 pustaha 手稿文本上进行训练。图像替换测试证实模型的读取结果确实依赖于所读取的实际图像，而伪词测试则表明模型的语言知识作用于词级层面，即对已知词的识别准确率远高于伪词。在训练时未使用过的书籍所渲染的图像上，TOBA Aksara 对巴塔克文取得了 4.87% 的字符错误率。本文的贡献包括：基于冻结地方语言模型构建的文字阅读架构，以及两种可推广至其他文字阅读器的诊断测试方法；作者将这些结果视为进一步将该方法扩展到真实手稿图像及其他努桑塔拉文字的基礎。

---

## 61. HAMP: Hessian Aware Automatic Mixed Precision QAT for Resource Constrained AI Systems

**arXiv ID:** 2612.35715 | [PDF](https://arxiv.org/pdf/2612.35715v1)

**作者:** Abhijeet Manoj Pal `[一作]` (Texas Instruments), Manu Mathew `[通讯]` (Texas Instruments)

**通讯引用:** 1242 | [OpenAlex ID](https://openalex.org/A5103701595)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Anomaly Detection` `Optimization` `Time Series` `Benchmark`

资源受限的人工智能系统，尤其是部署在微控制器单元（MCU）上的系统，要求在保持精度的同时实现激进的模型压缩，但现有的量化方法存在不足：训练后量化在MCU应用中常见的小规模、特定领域数据集上表现不佳，而均匀量化感知训练则为所有层分配相同的位宽，而不考虑各层的敏感度差异，这会导致回归任务上的精度灾难性下降，并使模型的压缩程度低于其本可达到的水平。为解决这些局限，作者提出了HAMP——一种完全自动化、确定性、基于海森矩阵感知的混合精度量化感知训练流程，它利用贪心算法按层分配满足硬件约束的位宽，并通过在多次校准运行上进行二分搜索自动确定目标平均位宽。在回归任务上，当均匀8位量化感知训练完全失效时，HAMP成功恢复了模型性能，将R²从-172提升至0.99。在分类数据集上，与均匀8位量化感知训练相比，HAMP实现了1.03倍至1.73倍的推理加速，相比float32基线减少了1.3倍至5.5倍的SRAM占用。该方法在商用MCU设备上跨23个涵盖分类、回归、异常检测和预测任务的数据集进行了验证，并在MLPerf Tiny基准数据集上完成了基准测试。

---

## 62. Whether a Language Model Follows a Repeated Error Depends on Its Form and Order

**arXiv ID:** 2612.35787 | [PDF](https://arxiv.org/pdf/2612.35787v1)

**作者:** Cheng Zhang `[一作]` (North Carolina State University), Jiesong Liu `[通讯]` (Purdue University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Sequential` `Benchmark`

本文考察了语言模型在长任务中何时会重复其自身对话历史中出现的错误，采用受控实验设置：将错误插入对话历史，其系统提示词决定了每一个正确答案，并在参数量最高达72B的开放权重模型上测量下一个答案的精确概率。作者发现，在大多数模型中，相同的错误内容作为对问题的回答出现时，其被重复的概率远高于其作为陈述句出现时；并且在出现四次相同的错误答案后，Qwen2.5以及7B及以上的Gemma-3模型会以接近0.9或更高的概率重复该错误，而较大的Llama模型在查找类任务上则不会。当同一项目以第二个名称被再次询问时，错误率会下降；在参数量超过7B时，若历史中以陈述形式而非以答案形式给出错误内容，错误率也会下降；顺序同样重要，错误答案之前出现的正确答案会降低错误率，但错误陈述之前出现的正确用户陈述却可能使错误率急剧上升，在Qwen2.5-72B上从0.010升至0.91。在查找类任务中，模型会忽略单个错误答案，但会遵循两个或三个相互一致的错误答案，且这一阈值更多取决于任务而非模型规模。纠正或删除错误答案可消除后续大部分错误，而用户拒绝重复错误的作用甚微；商业模型同样会重复错误，不过其中最大的四个模型仅在答案需要计算而非查找时才会如此。

---

## 63. Graph-Informed MLPs: Exploring the Utility-Verifiability Trade-off in Graph Learning

**arXiv ID:** 2612.35751 | [PDF](https://arxiv.org/pdf/2612.35751v1)

**作者:** Qinwen Ge `[一作]` (Vanderbilt University), Tyler Derr `[通讯]` (Vanderbilt University)

**关键词:** `Machine Learning` `Classification` `Knowledge Distillation` `Representation Learning` `Graph Neural Network` `Graph` `Benchmark`

许多现实世界的系统本质上具有关系结构，图神经网络（GNN）利用这些关系来提升预测效用，但其消息传递操作会引入依赖关系，使形式化验证在计算上代价高昂甚至不可行；而传统多层感知机（MLP）通常更易于验证，却因忽略图结构而牺牲了预测效用。本文研究了图信息增强的MLP能否在无需消息传递的学习预测架构中保留关系信息，从而取得良好平衡，并考察了两种互补方法：GNN到MLP的知识蒸馏（通过训练过程迁移图信息知识）与图特征预计算（将图聚合与学习到的非线性变换解耦）。针对后一种方法，作者提出了一种精确的投影-组合形式化表述，可对原始节点特征的扰动进行形式化验证。作者在CORA数据集上，围绕五个图学习基准系统评估了预测效用、认证鲁棒性和验证效率。结果表明，图特征预计算能在局部扰动下保持高效验证的同时显著提升预测效用；例如在CiteSeer上，SIGN取得71.8%的准确率并拥有96.0%的认证率，而传统MLP的准确率仅为55.2%。然而，知识蒸馏在五个基准中的四个上带来了显著的预测性能提升，但在ε=0.01时其认证率低于传统MLP，且全节点扰动暴露出SIGN因输入维度问题而面临的严峻验证挑战。这些发现表明，图信息增强MLP的收益取决于关系信息的引入方式以及所验证扰动的类型。

---

## 64. Development and Field Evaluation of a Single-Antenna RTK-GNSS Navigation System for an Over-the-Row UGV in Cotton Fields

**arXiv ID:** 2612.35759 | [PDF](https://arxiv.org/pdf/2612.35759v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Time Series` `Agriculture Related`

为满足自主地面车辆在棉田中沿作物行导航以回收收获前塑料污染物的需求，本研究开发了一种改进型跨行式无人地面车辆（UGV）的单天线实时动态差分全球导航卫星系统（RTK-GNSS）导航框架，并在田间进行了评估。该控制器将横向偏差（XTE）测量与比例-微分反馈、低通滤波、基于轨迹的航向反馈、转向约束以及面向预设航点的自适应速度方法相结合。在碎石路场地和棉田场地，分别在0.50、0.75和1.00 m/s的指令速度下，对名义长度为111 m的参考路径进行了直线制导评估，同时在4 m、8 m和16 m间距下测试了航点导航。碎石路场地的原始XTE绝对值中位数为1.2 cm，棉田场地为1.1 cm，第95百分位误差分别为5.5 cm和3.5 cm，平均径向航点接受距离分别为13.8 cm和13.5 cm，与预设的15 cm到站半径相符。这些结果表明，在所测试的田间条件下，该系统具备厘米级的横向跟踪精度和稳定的航点接受性能，为后续与机器人塑料污染物回收系统的集成奠定了导航基础。

---

## 65. Learning When Temporal Consistency Should Begin in Video Object-Centric Learning

**arXiv ID:** 2612.35706 | [PDF](https://arxiv.org/pdf/2612.35706v1)

**作者:** Sieu Tran `[一作]` (University of Arkansas), Ngan Le `[通讯]` (University of Arkansas)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Object Detection` `Segmentation` `Contrastive Learning` `Auto Encoder` `Video` `Benchmark`

本文研究了无监督视频对象中心学习中"获取—维护"之间的权衡问题：常用的槽间对比（SSC）时序一致性目标虽然能改善已存在对象的表征，却会逐步劣化新出现对象所对应槽的表征，即便仍有空闲槽容量可用也是如此。为解决这一问题，作者提出了SlotCommit，它引入了一种可学习起始时机的SSC机制：每个槽配备一个可学习的活动门控，用于决定该槽是否参与重建；槽在首次被激活时即被"承诺"（committed），其时序一致性约束从随后的状态转移开始施加。首个启用的SSC损失还会通过承诺机制对激活决策进行训练，从而将槽的招募与依赖于表征的一致性代价耦合起来。在匹配的MOVi-C模型上，可学习起始时机的SSC将空闲槽对新对象的获取率从27.5%提升至50.9%，并将新进入者与常驻对象在各自独立槽上的同时表征质量从25.5%提升至33.2%，同时还改善了整体获取率以及新进入者和常驻对象的表征质量；消融实验证实，延迟SSC的起始时机与通过承诺机制训练该起始时机二者共同促成了性能提升。在标准视频分组基准上，SlotCommit在MOVi-C、MOVi-E和YouTube-VIS上均优于SlotContrast。

---

## 66. It's Not Just Bullying, It's Who Does What: Context-aware Cyberbullying Role Detection

**arXiv ID:** 2612.35741 | [PDF](https://arxiv.org/pdf/2612.35741v1)

**作者:** Manuel Sandoval `[一作]` (Loyola University Chicago), Yasin N. Silva `[通讯]` (Loyola University Chicago)

**关键词:** `Computation and Language` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

尽管已有研究已构建出检测网络欺凌内容的有效模型，但对其中不同角色的识别——欺凌者、欺凌协助者、受害者、受害者保护者和被动旁观者——关注较少，且现有的网络欺凌角色分类体系忽视了一个关键的行为区分，即受害者与保护者自身是以攻击性还是非攻击性方式作出回应。为弥补这些不足，作者构建了一个全新的人工标注数据集，涵盖439个帖子下的35,000多条Instagram评论，其中每条评论既标注了先前已定义的角色，又进一步区分了攻击性与非攻击性的受害者和保护者。作者将当前主流的商业大语言模型（包括OpenAI的GPT、Claude和Grok）与人工标注者的金标准进行基准比较，并针对扩展后的分类体系微调了基于Transformer的分类器，同时重新实现了先前的角色检测模型，其中最佳模型的加权F1值达到0.703。进一步分析表明，角色检测性能对所提供的上文对话语境数量高度敏感，凸显了对话窗口大小的关键作用。这些结果证明了细粒度网络欺凌角色检测的可行性，及其为构建更健康的在线社交网络提供角色特定干预措施的潜力；作者认为，这些贡献对于开发网络欺凌的基于智能体（agent-based）模型的研究者，以及对于使用语言模型标注网络欺凌数据集的研究者而言尤为重要。

---

## 67. A CUDA-centric fixed-radius nearest-neighbor implementation for point clouds

**arXiv ID:** 2612.35755 | [PDF](https://arxiv.org/pdf/2612.35755v1)

**作者:** Debashish Ratnam `[一作]`, Xiangyang Ju `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Graph Neural Network` `Point Cloud` `Graph` `Physics Related`

固定半径最近邻（FRNN）搜索是科学计算和基于图的机器学习中的基础操作，用于构建下游模型所依赖的邻域图。现有的GPU实现（如被广泛使用的PyTorch均匀网格FRNN库）速度较快，但随着维度增加会出现性能下降。作者提出了libFRNN，一个精确的独立C++/CUDA FRNN库，其内核通过一篇配套论文中所述的AI驱动工作流进行了优化，在维度为十到三十、且每个点的邻居数量上限较大的点云数据上，其速度显著快于基线实现。一个关键机制是主成分分析（PCA）旋转，将均匀网格的坐标轴与方差最大的方向对齐；该旋转仅用于网格单元的划分与剪枝，距离计算仍在原始坐标下进行，从而保证结果的精确性。在模拟的ATLAS内径跟踪器（ITk）事例上，libFRNN构建出完全相同的图，中位加速比为2.98倍（最高达3.5倍），并将GPU峰值显存占用降低了44%；仅禁用旋转会使这些事例上的速度降低1.43倍，在维度为12至32、点数不少于5×10^5的合成输入上降低1.3–1.6倍。然而，在各向同性或均匀分布、没有主导方向的数据上，旋转并不带来收益——在24维时两种网格库都需扫描几乎全部点，libFRNN在10^5个点时比原库慢至1.2倍，但在更大点数下快1.2–1.8倍。此外，当点数低于约10^4时，分块暴力搜索方法优于任一网格库。作者据此认为，libFRNN可以在基于图神经网络的径迹重建流水线中替代原库完成图构建步骤。

---

## 68. A Topological Approach to Modeling Knowledge States

**arXiv ID:** 2612.35719 | [PDF](https://arxiv.org/pdf/2612.35719v1)

**作者:** Cam McLeman `[一作]` (University of Michigan--Flint), Kristin Umland `[通讯]` (Illustrative Mathematics)

**关键词:** `Computers and Society` `Representation Learning` `Graph Neural Network` `Graph`

本文针对知识的标准有向图表示在捕捉经验支持的认识科学发现方面的局限展开讨论——即较小粒度的知识成分可聚合为更高阶的概念或技能。作者提出在有向图上叠加一个由顶点聚类构成的嵌套层级结构，其中每个聚类在达到适当的学习阈值后即可被视为单一的知识单元，从而将知识状态与教育场景中已有的知识框架同时形式化。该结构旨在刻画 Carey 所描述的概念不连续性、知识—学习—教学（KLI）框架中知识成分的层级性质，以及任何知识框架中学习目标的聚类有时带有任意性这一事实。该方法刻意保持灵活性，允许对顶点及其关系、知识聚类在个体学习进阶、标准文件与大规模课程框架等不同层面作出多样化解释。作者以"生命地图"（The Living Map）——一项以比现有框架更精细的方式绘制 K-12 数学的持续性工作——的某个邻域为例演示该机制，并以持续同调作为概念验证来概括学生掌握情况的模拟模式，探讨此类概括方式最终可能如何支持评估与针对性教学。作者明确指出，该方法在诊断层面的价值仍有待经验验证。

---

## 69. Machine-Checked Security and Correctness Verification of the pKVM Hypervisor

**arXiv ID:** 2612.35739 | [PDF](https://arxiv.org/pdf/2612.35739v1)

**作者:** Xuheng Li `[一作]` (Columbia University), Jason Nieh `[通讯]` (Columbia University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI`

Android Linux 内核中的受保护 KVM（pKVM）虚拟机监控器能够在宿主机被攻陷的情况下保护安全关键工作负载，但尽管其已部署在数百万台设备上，此前其安全性保证仅通过代码审查和测试来确立。本工作给出了对 pKVM 的首个机器检查式验证，既证明了安全性——即受保护虚拟机的 CPU 与内存状态相对于恶意宿主机的机密性与完整性——又通过条件虚拟化等价性（对经典 Popek-Goldberg 性质的重新表述，可在无需验证 KVM 其余部分的情况下确立低管程层（lowvisor）的正确性）证明了正确性。为此，作者提出了多项新技术：针对锁会发生变化的对象的所有权条件式 rely-guarantee 推理、面向非原子操作安全性的并发理想/现实范式、能够比较虚拟化执行与裸机执行（含经 SMMU 中介的 DMA）的虚拟化感知 Arm 机器模型、在页表变更情况下仍使顺序一致性证明保持有效的松弛内存验证条件、用于孤立验证基于指针的数据结构的透镜投影，以及支持 AI 智能体增量式、并行地构建与检查 Rocq 证明的多智能体交互式证明框架。pKVM 未经修改的 C 代码被机械地翻译为 Rocq 规约，AI 智能体生成了更高层的抽象以及数十万行的精化、安全性和等价性证明，全部由 Rocq 独立检查，无需对 AI 本身作任何信任假设。该验证发现了四十余个缺陷，其中包括一些可通过 Iago 攻击加以利用的安全漏洞，表明新的验证技术与 AI 辅助证明构建相结合，能够使机器检查式安全验证在复杂的、未经修改的生产系统上变得切实可行。

---

## 70. From Adaptive Filtering to Diffusion Models on Natural Image Manifolds: A Primer

**arXiv ID:** 2612.35771 | [PDF](https://arxiv.org/pdf/2612.35771v1)

**作者:** Peyman Milanfar `[一作]` (Google), Mauricio Delbracio `[通讯]` (Google)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Transformer` `Diffusion model` `Flow-based Model` `Ordinary Differential Equation` `Image` `Review/Survey Paper`

本文表明，现代扩散模型与流匹配（flow-matching）模型可被理解为经典的数据自适应伪线性滤波器在弯曲图像流形上的多尺度推广。作者指出，单次最优去噪（会模糊精细细节）与去噪器的朴素级联（要么使频谱坍缩，要么扭曲粗细尺度）都存在根本性缺陷，并主张将干净信号预测器嵌入离散化的反向 ODE 步中，通过在收缩的噪声孔径上将恒等项与去噪器进行融合，从而同时避免上述两类失效。对于无偏的扩散 Transformer（DiT），包括采用条件式无分类器引导（CFG）的模型，该局部线性算子经由尺度不变的网络雅可比矩阵被证明在所有噪声尺度上都是精确的；并且借助 Tweedie 协方差恒等式，贝叶斯最优（MMSE）去噪器的雅可比矩阵与对称半正定的局部后验协方差成正比。追踪该雅可比矩阵的特征结构，可揭示出两个相互耦合的谱任务，它们共同支配着从去噪到生成的过渡：其一是基锁定（Basis Locking），即在高噪声下特征向量锁定到全局训练语料的主轴上，并随噪声降低旋转至图像的局部切空间，同时将法向方向置零；其二是特征值伸缩（Eigenvalue Telescoping），即连续的 ODE 步将单步的方差收缩提升为合成清晰图像所需的精确标准差缩放。作者认为，这一谱视角为特征缓存、无分类器引导、高阶 ODE 求解器、循环扩散 Transformer、预测校正器以及单步生成器提供了一个简洁而直观的观察视角，并在具有精确真值的高斯与流形基准以及使用 SiT-B/2 与 SiT-XL/2 架构的 ImageNet-256 上开展了支持性实验。

---

## 71. Counterfactual Ground Truth for Credit Assignment in Agent Trajectories

**arXiv ID:** 2612.35807 | [PDF](https://arxiv.org/pdf/2612.35807v1)

**作者:** Michael Glass `[一作]` (IBM Research), Michael Katz `[通讯]` (IBM Research)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Text` `Sequential` `Tabular` `Benchmark`

该论文研究了如何验证一种信用分配（credit-assignment）方法是否将功劳正确地归因于智能体轨迹中的各个步骤，并指出当前的信用信号（如大模型评审员和以结果为条件的似然比）只能通过下游任务的成功来间接验证。作者在智能体框架与语言模型的交界处对已记录的轨迹进行重放，在选定步骤之后进行分支，并用同一策略实时继续执行，从而为真实使用工具的构建出反事实真值；这样，续写的经验成功率即可估计该步骤之后状态的价值，而相邻步骤之间的差值则可估计所采取动作的优势值。他们发布了 CreditBench——一个组件级评测基准，涵盖三个基准任务（数据分析、数据湖问答和电子表格操作）中的 980 条轨迹，包含 2,589 个步骤的价值、优势和成本标注及置信区间。在对十二种信用分配方法（其中包括九种大模型评审员）的评测中，他们发现：在给定结果的情况下，最佳评审员在其愿意给出判断的步骤上能以 77%–79% 的比例还原出决定性步骤优势值的符号，并在 39% 的轨迹中定位到决定性步骤，但没有任何评审员能还原出优势值的幅度；而在无法获取结果时，多数评审员的符号准确率降至随机水平。在比较不同方法的排名时，来自 AgentProcessBench 的人工步骤正确性标注与作者提出的归因指标相关（Kendall 0.6），但与他们的符号准确率指标几乎无关（0.06），据此作者得出结论：人工标注是挑选“责任定位器”的合理代理指标，但作为训练信号的选择依据则表现不佳。

---

## 72. PathGrow: Learning from Report Errors for Whole-Slide Pathology Reporting

**arXiv ID:** 2612.35774 | [PDF](https://arxiv.org/pdf/2612.35774v1)

**作者:** Hanzhong Zhang `[一作]` (Fudan University), Chao Li `[通讯]` (University of Cambridge)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Explainability and Interpretability` `Meta Learning` `Agentic AI` `Image` `Text` `Multimodality` `Biomedical Data`

全切片病理报告要求形态学与诊断概念均以组织学证据为依据，并与医学知识保持一致，然而现有的报告智能体难以将来自个案的反馈转化为可复用的报告策略。为此，本文提出了PathGrow——一个用于结构化全切片图像（WSI）报告的多层次证据引导智能体框架，该框架记录每个报告概念及其支持证据，结合正确评估病例的证据来审视报告偏差从而学习可复用策略，并在验证病例上对拟议更新进行联合评估的同时，依据固定的医学知识对其进行校验。在TCGA数据集上的五折患者级交叉验证中，所学经验将概念平衡准确率从0.542提升至0.677，临床报告质量评分（CRQS）从−0.010提升至0.328。

---

## 73. Image-Space Physical Problem Solving

**arXiv ID:** 2612.35777 | [PDF](https://arxiv.org/pdf/2612.35777v1)

**作者:** Misora Sugiyama `[一作]` (New York University), Hirokatsu Kataoka `[通讯]` (Visual Geometry Group, University of Oxford)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Vision Language Model` `Image` `Video` `Benchmark` `Physics Related`

本文提出了 WISP-Physics 基准，用于检验图像编辑器能否构建出一种物理干预——即对图像进行静态编辑——使其在现实世界中执行时产生预期的物理结果。该基准包含八十组配对谜题，分别要求将球保持在目标区域内（支撑任务）或引导球到达该区域（重定向任务），并通过在未改动的原始世界中回放所恢复的笔触来评估编辑器。在四种响应条件、三种编辑器以及两次重复实验共产生 3,840 个输出的设置下，所记录的 gemini-nano-banana-2.1 端点在自由绘制模式下自动判定的成功率在支撑任务上仅为 41.3%，在重定向任务上仅为 1.9%，而使用物理选择时则分别达到 72.5% 和 69.4%。带有有效解答图像与坐标的重绘模式可达 99.4% 和 98.1%。对于该端点，支撑任务与重定向任务之间的差距在选择或复现干预时有所缩小，不过在同一响应格式下，选择的表现仍低于视觉匹配。部分绘制结果能够同时解决配对的两个世界，尽管其参考信息是世界特定的。已知方案的对照实验揭示了解读过程中的损失，而 Qwen 的 1,280 个输出中有 1,204 个仍未得到解决。另一项基于 Wan2.2 的运动预测参考示例说明了为何仅凭目标一致性并不足以确立运动保真度。综合来看，这些结果刻画了图像空间物理问题求解中的动作构建、候选判断、复现以及测量可靠性。

---

## 74. Evolutionary Search for Epistatic Circuits in LLMs

**arXiv ID:** 2612.35760 | [PDF](https://arxiv.org/pdf/2612.35760v1)

**作者:** Aviral Chawla `[一作]` (University of Vermont), Juniper Lovato `[通讯]` (University of Vermont)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了进化搜索能否有效发现语言模型中稀疏且忠实的计算回路，旨在解决基于归因的回路发现方法的一个局限：这类方法孤立地为每条边打分，而一旦移除其他边，某条边的重要性可能发生显著变化。作者提出了归因引导的进化搜索（attribution-guided evolutionary search, AES）方法，该方法在固定的边预算下，通过简单的边交换（变异）来优化由归因得到的回路。研究发现，无需在庞大的候选子图空间中进行穷举搜索，因为回路的适应度地形具有足够的结构，局部搜索即可成功。在机制可解释性基准（MIB）所测试的全部九个模型—任务组合上，AES 在对比方法中取得了最低的回路—模型距离（CMD），其中有三个情形与 EAP-IG 持平，同时对未见过的提示模板和名称顺序保持稳健。在 Qwen-2.5 上的间接宾语识别（IOI）任务中，AES 仅保留模型 0.1% 的边，就将留出集忠实度从 0.33 提升至 0.83，且多次独立运行发现了不同但忠实度相当的回路。通过这一案例研究，作者展示了两个关键发现：其一，变异具有上位效应（epistatic），即在搜索后期能改善回路的边交换在早期可能使回路变差，因此孤立地为边打分可能产生误导；其二，多个独立的归因所得回路位于通往同一个高忠实度盆地（basin）的斜坡上，其中多样化的解可由近中性路径相互连通，这为理解忠实回路在模型内部如何组织提供了一个进化框架。

---

## 75. 2DSD: Two-Dimensional Speculative Decoding for Looped Language Models

**arXiv ID:** 2612.35772 | [PDF](https://arxiv.org/pdf/2612.35772v1)

**作者:** Minseo Kim `[一作]` (University of California, Berkeley), Amir Gholami `[通讯]` (University of California, Berkeley)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Knowledge Distillation` `Transformer` `Large Language Model` `Text`

循环语言模型（looped language models）能够在不增加参数量的情况下提升有效深度，但其解码延迟和 KV 缓存开销会随循环次数线性增长。标准的推测解码（Speculative Decoding, SD）可以廉价地在词元维度上起草候选词元，并利用目标语言模型并行验证，但循环语言模型暴露出两个可推测的维度——词元与深度。为此，作者提出了 2DSD，一种二维推测解码方法，它将早期循环读出处的块状起草与重叠的循环执行相结合，同时保持模型的贪心输出和采样分布不变。为进一步提升吞吐量，作者引入了最后一层循环的 KV 缓存共享机制以减少 KV 缓存读取流量，并在必要时采用轻量级自蒸馏以维持模型质量。在多种循环语言模型上，2DSD 相比原生自回归解码，在贪心解码下实现了最高 7.6 倍、在采样下最高 5.5 倍的几何平均吞吐加速，并在长上下文和不同硬件平台上持续保持推测收益，同时在保持模型质量的前提下降低了 KV 缓存存储开销。总体而言，2DSD 同时解决了循环语言模型中 KV 缓存内存开销大和吞吐量低的问题，使在固定参数量下进行有效深度扩展的推理变得切实可行。

---

## 76. Toward Adaptive Safety Policy Enforcement for Self-Harm Risk in Conversations with Minors

**arXiv ID:** 2612.35764 | [PDF](https://arxiv.org/pdf/2612.35764v1)

**作者:** Arian Abbasi `[一作]` (Accenture), Alan Aqrawi `[通讯]` (Accenture)

**关键词:** `Computation and Language` `Classification` `Safty and Privacy` `Optimization` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文聚焦于面向未成年人的对话式人工智能安全中存在的"维护缺口"问题：青少年的语言表达与试探性行为的变化速度，快过通过重新训练或人工调校黑名单来更新防护栏（guardrail）的速度。作者提出了一个由人类监督的框架，可半自动化地维护防护栏策略文本，并以未成年自杀与自伤风险的代理指标进行了验证，同时发布了一个合成过敏原严重度语料库，包含812段多轮对话，按三个风险层级（信息性、个人风险、紧急事件进行中）组织，其结构类比于C-SSRS自杀意念严重度量表的分层设计。三名经过简报培训的内部评分者在一份48条目的试点评估中，依据层级评分标准达到Fleiss' κ = 0.979；基于该语料库构建的嵌入映射使审阅者能够在撰写策略之前识别出集中的区域，其无标签拟合将紧急层级隔离在69条中的68条（事后纯度98.6%），而信息性条目则留在正常簇中。随后，作者比较了五种自动提示优化系统——四种现有系统与一种名为APO+memory的新系统——每种系统都改写供大模型裁判所遵循的策略文本，评估覆盖三种裁判模型和两种配置的提议者标签。在一个独立的321条目评估集上，遵循APO+memory优化策略的裁判取得了最高的平均宏F1值0.955，而手写种子策略仅为0.449；并且，即便从未见过层级定义，APO+memory在所有裁判配置下与由层级定义者本人撰写的评分标准之间的差距均在0.03宏F1以内或更优，且每次优化的耗时不足一小时、单次运行成本较低。

---

## 77. Towards a Broad View on Meaningful Data Context for Agentic AI

**arXiv ID:** 2612.35735 | [PDF](https://arxiv.org/pdf/2612.35735v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text`

大语言模型催生了能够自主推理与运行的强大自主智能体，但它们表现出不确定性、不可预测性和幻觉行为，并且缺乏对特定数据源或组织特征的了解。为弥补这一不足，本研究提出了一个关于有意义的数据相关上下文的宽泛理论视角，用以将智能体锚定在其运行环境之中。所提出的框架包含三个层次的数据上下文——原始数据、元数据与预处理数据，以及情境化数据——并引入三种上下文管理模式：自上而下、自下而上和自主管理。该贡献主要是概念性和理论性的，提供了一个结构化视角来思考如何组织和管理数据上下文以改进智能体人工智能的锚定效果，而非报告实证性能提升。

---

## 78. Does Quantum Advantage Survive Classical Baseline Tuning? ECG and Collider Anomaly Detection

**arXiv ID:** 2612.35740 | [PDF](https://arxiv.org/pdf/2612.35740v1)

**作者:** Georgios Kritopoulos `[一作]` (University of Crete), Giorgos P. Tsironis `[通讯]` (University of Crete)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Hyperparameter Search` `Convolutional Neural Network` `Auto Encoder` `Time Series` `Biomedical Data` `Electrocardiogram` `Benchmark` `Physics Related`

量子核有时被报道优于经典方法，但此类比较中有些依赖于未经调优的经典基线或随机数据划分。本研究在ECG与对撞机异常检测任务上检验该论断：使用卷积自编码器将每次心跳压缩为潜向量，通过八量子比特特征图对其进行嵌入，并将所得保真度核用于仅在正常心搏上训练的单类支持向量机，在MIT-BIH和PTB-XL数据库上以患者不重叠的训练集、验证集和测试集进行评估。所有检测器的超参数均在验证集患者上利用其标注的异常样本进行选择，测试集患者则仅在五折交叉、五次重复（使用不同随机数生成器种子）的720个平衡事件样本上评分一次。在MIT-BIH上，最佳量子核的AUC为0.821（95%置信区间0.728–0.898），与经过充分调优的最佳经典核无法区分（差值−0.003，置信区间−0.038至0.034），且在两个数据集上均未检测到纠缠门的影响，尽管置信区间允许存在约0.05以内的效应。在PTB-XL上，量子核比未经调优的RBF核高出0.083，但不优于经过调优的RBF核，且比在全部数据上训练的RBF核低0.050，表明表面上存在的量子优势取决于经典基线调优的精细程度。值得注意的是，仅使用自编码器的重构误差在MIT-BIH上取得了最高的AUC 0.872，超过了量子核方法和经过调优的经典核方法。对原始LHC基准的重新评估复现了其报道的量子核优于默认RBF核的差距，但在所考察的设置下，与经验证集调优的经典RBF核和拉普拉斯核相比，该差距在AUC指标上并不持续存在。

---

## 79. FinMAS: Evaluating Indirect Prompt Injection in Financial Multi-Agent Systems

**arXiv ID:** 2612.35728 | [PDF](https://arxiv.org/pdf/2612.35728v1)

**作者:** Shuquan Wang `[一作]` (The Vanguard Group), Jack Ji `[通讯]` (The Vanguard Group)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark` `Finance Related`

大型语言模型智能体正日益以团队形式部署：部分智能体负责读取不可信的外部数据，而权限更高的智能体则执行具有实际后果的操作。本研究追问这种分工方式如何改变系统对间接提示注入（攻击者将指令隐藏在智能体所读取的数据中）的暴露程度。作者提出了 FinMAS，一个金融多智能体系统安全基准，涵盖金融五个领域的 57 项真实智能体任务，每项任务均配有注入攻击，并以环境状态的确定性变化作为评分依据；所有任务均在单一智能体配置和三种多智能体拓扑结构下运行。为了不仅比较不同配置、更能解释结果，作者将攻击成功率分解为"可达性"（注入指令是否传递到拥有高权限的智能体）与"服从性"（该智能体随后是否据此采取行动）两个因素。转向委托式团队会降低可达性，却提高服从性，因为被转述的指令是以可信同事的请求形式出现，而非作为外部数据；在 Claude Sonnet 4 上，这使攻击成功率从 36% 升至 73%。这一服从性上升在来自不同供应商的三种模型中有两种成立（第三种在单智能体配置下就已服从），但两个因素在各模型上的平衡方式不同，因此团队究竟比单一智能体更安全还是更暴露，必须在具体配置的系统上实测，而不能由模型单独的鲁棒性推断得出；此外，标准的移植防御手段只能降低而无法消除该攻击。

---

## 80. From rules to prompts: a preliminary evaluation of a local large language model pipeline for evidence retrieval in patient-safety incident review

**arXiv ID:** 2612.35723 | [PDF](https://arxiv.org/pdf/2612.35723v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Retrieval` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Electronic Health Records`

这项初步研究探讨了在本地部署的开放权重语言模型上应用简洁的行为化提示，能否在患者安全事件审查的证据检索中替代人工构建的词表和确定性规则，且无需将数据传出医院。作者开发了一套本地化流程，将事件报告转化为结构化查询，通过混合检索从MIMIC重症监护记录中获取候选病历，采用两个独立训练模型组成的集成系统进行全文档相关性过滤，并严格以逐字原文句子的形式提取支持性证据。在21个事件案例（共3,411份病历）中，以部分核验的模型生成参考标准为参照、采用分层Horvitz-Thompson估计法评估，标准配置达到97.2%的估计召回率（95%置信区间96.7%–99.1%；保守下界65.7%）和44.6%的精确率，每例处理耗时8.4分钟。若干设计选择被证明至关重要：评估全文档而非片段使召回率从73.6%提升至83.9%，结合两个不同模型家族进一步将召回率提高至97.2%，而应用按病历类型划分的规则则使召回率下降约40个百分点。自动案例判定与临床医师共识在21例中有17例一致（κ = 0.39），但样本量较小限制了确定性结论。作者认为，本地开放权重模型能够在本地环境中为开放式审查实现高召回、可审计的证据检索，但指出精确率低和延迟问题仍未解决，且自动判定只能作为人工监督下未经核实的建议；对于反复出现的、预先定义的临床概念，专门的基于规则和混合架构仍更为快速、精确和确定。

---

## 81. RateAD: Supporting Audio Description Quality Control through Structured Review

**arXiv ID:** 2612.35720 | [PDF](https://arxiv.org/pdf/2612.35720v1)

**作者:** Lana Do `[一作]` (Northeastern University), Ilmi Yoon `[通讯]` (Northeastern University)

**关键词:** `Human-Computer Interaction` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Vision Language Model` `Video` `Audio` `Text` `Multimodality` `Benchmark`

本文聚焦于专业环境之外制作的音频描述（AD）缺乏质量控制机制这一问题，这一问题使盲人和低视力观众无法定位并刻画此类描述中存在的缺陷。作者提出了RateAD——一种结构化评审工具，使评审者能够在特定时间戳处标记问题、依据既有规范与专家咨询所确定的类别进行归类，并收集理解度与愉悦度评分。该工具在十段视频上进行了测试，这些视频的音频描述由四种方式生成：两种人工智能方法、经一位人工修订的人工智能描述，以及由受训人工描述者撰写的描述。评估者包括23位人工评分者（涵盖盲人观众评审者、盲人质量控制专家和视力正常者可访问性专家）以及十个视觉-语言模型（VLM）。结果显示，各组人工评分者的标记数量排名保持一致，且标记数量越多，理解度与愉悦度评分越低，这支持了该工具的有效性。若干VLM的评估与人工共识排名相符，并识别出人工评审者遗漏的问题，但同时也提出了错误的疑虑，凸显了自动化评审的潜力与局限。研究结果表明的，RateAD如何能够在支持人工与VLM结构化评审的同时，使各项判断保持可核查、可审视的状态。

---

## 82. HERMES: A Pre-trained Foundation Model for Intraday Forecasting

**arXiv ID:** 2612.35709 | [PDF](https://arxiv.org/pdf/2612.35709v1)

**作者:** Alexandros Iosifidis `[一作]` `[通讯]` (ELLIS Institute Finland), Alexandros Iosifidis (ELLIS Institute Finland)

**关键词:** `Artificial Intelligence` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Time Series` `Finance Related`

本文提出了HERMES，一个基于Transformer编码器的基础模型，其在一分钟K线数据上完成了22.5年的预训练，数据来自交易最活跃的500只美国股票。该模型旨在应对日内波动率与成交量预测领域的一个难题：由于不同股票之间在价格水平、波动率和成交量上存在数量级差异，且这些统计属性具有非平稳性，此类预测任务通常需要针对特定股票或特定任务来构建模型。HERMES采用了无标度（scale-free）的输入窗口表示方法以及一个日度上下文token，使得单一模型无需针对个股进行校准即可服务于近2000只股票，并且能够学习路径泛函的分位数——具体包括最高价、最低价、收盘价、成交量和已实现波动率——预测时间跨度从5分钟到60分钟不等。在按时间顺序留出的17个月数据上进行的日内波动率与成交量预测实验中，作者报告称，经过微调的HERMES在下一小时预测任务上优于其竞争对手，并在当日剩余时间的预测任务中取得了所有监督学习方法中的最低误差。

---

## 83. CATA-KEY: Compromise-Aware Trust-Adaptive Authenticated Key Establishment Framework for Smart Grids

**arXiv ID:** 2612.35711 | [PDF](https://arxiv.org/pdf/2612.35711v1)

**作者:** Muhammad Asfand Hafeez `[一作]` (Florida Atlantic University), Arslan Munir `[通讯]` (Florida Atlantic University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

智能电网部署需要为具备不同计算能力且存在被攻陷风险的数百万现场设备建立经过认证的密钥，然而现有方案通常依赖固定的握手流程，对可信节点与可疑节点施加相同的密码学开销，且在身份凭证泄露时缺乏独立的认证手段。为此，本文提出CATA-KEY，一种兼顾攻陷感知与信任自适应的认证密钥建立框架：服务器依据认证结果、网络行为、平台完整性以及计量数据校验来评估节点信任度，并据此将节点划入四种模式之一——恢复模式（Resume，基于票据的PSK-ECDHE）、完整模式（Full，基于证书认证的签名ECDHE）、恢复重建模式（Recovery，使用存储于安全元件中的独立硬件支撑凭证）与隔离模式（Quarantine）。在标准假设下的安全性分析表明，CATA-KEY可实现双向认证、认证密钥交换安全性、前向安全性、抗重放以及模式绑定，尤其值得注意的是，仅泄露身份凭证并不足以在Recovery模式下实现冒充攻击。实验结果显示，Resume、Full和Recovery三种模式下的服务器端/节点端处理开销分别为0.415/1.697毫秒、1.021/4.412毫秒和1.774/4.737毫秒，相应的通信开销分别为662字节、807字节和955字节；在具有代表性的运行分布下开展的部署级评估表明，该方案能够降低计算与通信开销。与ANSI C12.22的集成进一步验证了CATA-KEY在现有智能电网基础设施中的实用性。

---

## 84. Towards a Modern Theory of Time Parallelization for Nonlinear ODEs

**arXiv ID:** 2612.35749 | [PDF](https://arxiv.org/pdf/2612.35749v1)

**作者:** Zhouyang Lu `[一作]` (Brown University), Leo Kozachkov `[通讯]` (Brown University)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Ordinary Differential Equation`

非线性常微分方程（ODE）是科学与工程领域的基础工具，但标准数值求解器本质上是串行的，因而难以适配GPU等并行硬件。时间并行（PiT）方法为克服这一局限提供了有前景的途径，然而对于其何时能够高效应用于非线性ODE，尚缺乏坚实的理论认识。本工作通过建立ODE的内在性质（如稳定性）与相应时间并行优化问题的条件数（以Polyak-Lojasiewicz常数衡量）之间的联系，给出了这样的理论。基于该理论，作者推导出了若干改善PiT问题条件数的实用策略，并在多个实际算例上对理论和这些策略进行了验证，其中包括机器人运动中的收缩约束模仿学习，在该任务上总训练时间实现了约35倍的加速。用于复现实验的代码以及两个主要界的形式化Lean证明均已公开发布。

---

## 85. Three-Arm Evaluation of the CliniAtlas Agentic Harness on the Full 525-Case HealthBench Professional Benchmark

**arXiv ID:** 2612.35713 | [PDF](https://arxiv.org/pdf/2612.35713v1)

**作者:** Josip Vrdoljak `[一作]`, Domjan Baric `[通讯]`

**关键词:** `Artificial Intelligence` `Retrieval` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本研究评估了CliniAtlas智能体框架（agentic harness）在提升大语言模型于临床场景下可靠性方面的作用——在该场景中，模型的独立生成常遗漏安全边界、接受错误前提或缺乏可验证的引用来源。作者在HealthBench Professional全部525个病例上，采用嵌套式三臂递进设计进行了测试：仅使用基础模型、在基础模型之上叠加基础框架策略层（Rules）、以及使用完整的CliniAtlas流程（在策略层基础上增加自适应路由、实时多源医学检索、条件式结构化审查与引用验证），并覆盖四种模型骨干（DeepSeek V4.1 Flash、Gemini 3.8 Flash、Qwen4-35B-A3B和Inkling-2-Mini）。评分由Amazon Bedrock上的Claude Sonnet 5.5（低推理模式）完成，并随机抽取20%的样本由GPT-5.4独立复评。经长度校正后的合并得分呈单调上升：从45.0%（仅模型）升至57.6%（Rules层；提升12.7个百分点，p < 0.0001），再升至60.7%（完整流程；较Rules层提升3.0个百分点，p = 0.0127；累计提升15.7个百分点，p < 0.0001），其中75%的总增益来自核心临床标准。分领域分析显示，Rules层在临床写作（+27.7个百分点）和红队测试（+24.2个百分点）中带来的改善最大，而完整流程在医学研究领域的增量提升最为显著（较Rules层+9.8个百分点）。累计增益在未参与调优的病例上依然成立（n = 205；+13.8个百分点，p < 0.0001），在GPT-5.4评分下同样成立（+14.5个百分点；κ = 0.86），但在未调优子集上，完整流程与Rules层之间的差异有所减弱（+1.6个百分点，p = 0.3205），提示超出策略层的额外流程组件未必能在所有病例类型中产生一致的增量收益。在运行层面，完整流程将行内引用率提升至79.2%–81.5%，并使空输出减少82%，中位延迟为30.1–54.7秒。作者据此认为，将临床策略层与有边界的检索及审查相结合，可在全部四种模型上带来一致的基准提升，但同时指出仍有必要开展由临床医生前瞻性裁定验证的研究。

---

## 86. ARVA: Evaluating Geographic Robustness in Earth-Observation Foundation Models for Agricultural Deployment

**arXiv ID:** 2612.35743 | [PDF](https://arxiv.org/pdf/2612.35743v1)

**作者:** Akshith Garapati `[一作]` (Purdue University), David I. Inouye `[通讯]` (Purdue University)

**关键词:** `Machine Learning` `Classification` `Domain Adaptation` `Data-Centric Learning` `Representation Learning` `Image` `Benchmark` `Agriculture Related`

地球观测基础模型（EOFMs）通常通过在冻结表征之上添加轻量级探针来进行评估，其地理泛化能力往往用单一的分布内到分布外（ID-OOD）差距来概括，即在源区域上训练探针、在留出区域上测试。然而，这一差距取决于评估设计，无法为部署者提供在迁移失败时如何补救的信息。为解决这一问题，作者提出了ARVA（跨多样区域的农业稳健性）协议：在同一目标区域测试样本上，针对三种标签场景——仅使用源标签、在固定预算下混合源标签与目标标签、仅使用目标标签——对探针进行评分，同时改变留出区域的定义方式，逐一报告每个区域的结果，并将各EOFM表征与原始卫星输入进行对比。作者表明，ID-OOD差距遗漏了部署者所需的关键信息：在所有设置下，目标区域标签都能提升性能，而在固定标签预算中用其替换四分之一即可在四个基准上带来1.6–14.8个百分点的提升，在第五个基准上带来7.1–17.7个百分点的提升，但ID-OOD差距只能部分预测这些增益。此外，留出区域划分的定义方式可使分数变动多达20个百分点，基准平均分掩盖了接近于零的区域性能，且学习到的表征并不始终优于原始卫星输入。作者发布了ARVA的划分数据、缓存嵌入和评估工具。

---

## 87. Deconstructing Time-Series Foundation Model: From Architecture to Attribution

**arXiv ID:** 2612.35789 | [PDF](https://arxiv.org/pdf/2612.35789v1)

**作者:** Gerardo Pastrana `[一作]` (C3 AI), Henrik Ohlsson `[通讯]` (C3 AI)

**关键词:** `Machine Learning` `Anomaly Detection` `Classification` `Representation Learning` `Data-Centric Learning` `Transformer` `Auto Encoder` `Time Series` `Benchmark`

近期的时间序列基础模型往往同时引入大量设计改动，且主要在预测任务上进行评估，因而难以判断究竟是哪些组件真正驱动了性能、又在哪些任务上发挥作用。本工作系统地考察了分词器（tokenizer）、带位置编码的 Transformer 模块、跨通道的注意力机制、预训练目标以及合成数据生成器如何影响一个在单一训练方案下训练的简单 patch Transformer，并在固定计算预算下逐步改变各个组件。每个所得模型既作为零样本预测器进行评估，也在冻结其编码器后用于分类、异常检测和长时程预测任务。结果显示，塑造冻结嵌入质量的组件与塑造零样本预测性能的组件并不相同：某些卷积式分词器以及 I-JEPA 风格的隐变量预测目标能改善分类与异常检测，却会增大零样本预测误差；位置编码主要影响零样本预测，且其作用取决于分词器的选择；而跨通道的分解式注意力以及不同的合成数据生成器仅带来边际性的分数变化。这些发现表明，某一设计组件的益处是任务相关的，而非普遍适用。

---

## 88. Understanding Interdependent Privacy in LLM Use

**arXiv ID:** 2612.35786 | [PDF](https://arxiv.org/pdf/2612.35786v1)

**作者:** Xiao Zhan `[一作]` (University of Cambridge), Jose Such `[通讯]` (Ingenio, Spanish National Research Council, Polytechnic University of Valencia)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Large Language Model` `Text` `Review/Survey Paper`

日常使用大语言模型时，人们往往会分享超出用户本人的他人信息，由此引发的相互依赖型隐私问题尚未得到充分理解。本文基于关键事件技术，通过对527名大语言模型用户开展具体披露事件的混合方法调查，考察用户如何向大语言模型披露他人信息，以及他们如何理解此类披露所带来的隐私影响。研究表明，他人信息会经由人际关系、医疗和职业等多种情境进入与大语言模型的交互之中，而参与者普遍将这些披露行为框定为紧迫的实务需求、照护需求和情感需求，在其回溯性叙述中隐私考量往往较为淡化。作者识别出一种"责任与控制之间的落差"：用户认为自己应对保护他人隐私负责，但对该隐私的有效控制却主要掌握在平台手中。本文将相互依赖型隐私定位为大语言模型设计与治理中的首要议题，呼吁采用情境敏感的知情同意方式、使问责与控制相匹配，并通过技术与概念层面的工作，在数据生命周期的各个环节保护受影响的人。

---

## 89. One Model, Many Minds: Strategy-Diversified Reasoning Is a Cross-Model Ensemble in Disguise

**arXiv ID:** 2612.35785 | [PDF](https://arxiv.org/pdf/2612.35785v1)

**作者:** Ning Liu `[一作]` `[通讯]`, Ning Liu

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text`

本文研究了跨模型集成的误差去相关优势能否在单一模型内部复现，方法是强制模型采用刻意区分的推理策略，如代数、几何、逆向、归纳和类比等路径。作者认为，标准的测试时扩展方法——在同一提示下从单一模型采样大量思维链——会受到误差相关性的制约，导致准确率在计算预算耗尽之前就已饱和，而策略多样化可以部分打破这种相关性。在 Claude Sonnet 4.6 上，策略多样化将平均成对误差相关系数从 0.69（通过温度采样实现）降至 0.60，相比之下五模型集成的相关系数为 0.43（在 30K token 上限下，温度采样分别产生 0.62、0.51 和 0.46），且不会降低单次尝试的准确率。这一单模型方法被命名为"一个模型，多重心智"（One Model, Many Minds，OMMM），其在多数投票下与自洽性方法大致相当；当对两种方法施加相同的裁决步骤时，OMMM 在三个模型汇总的 290 道竞赛数学题上将准确率提高了 2.6 个百分点。此外，不同策略之间的一致率可作为选择性预测的免费置信度信号，作者据此得出结论：对某些模型而言，推理策略的多样性比单纯增加采样答案的数量更有利于误差去相关。

---

## 90. Unbiased Covariance, Biased Spectrum: Sampling in Spectral Regularization

**arXiv ID:** 2612.35753 | [PDF](https://arxiv.org/pdf/2612.35753v1)

**作者:** Fariborz Taherkhani `[一作]` (Absentia Labs), Farhan Khodaee `[通讯]` (Absentia Labs)

**关键词:** `Machine Learning` `Drug Discovery` `Optimization` `Tabular` `Biomedical Data`

本文研究如下问题：谱正则化项作用于小批量数据，而其预期目标可能是整个分子库的协方差；同时，重复的活性测量会造成状态被纳入的概率不均衡，以致即使协方差估计是无偏的，所得谱斜率仍可能有偏。作者将有限总体协方差分析具体化，推导出精确的抽样方差以及对数秩斜率与损失项的充分界，并构造出协方差相同但斜率偏差相反的分子总体。通过局部曲率展开识别出可被双尺度外推消去的项；在某一个分子检查点处，这一回溯性诊断将斜率的绝对偏差从0.0300降至0.0060。在一项效价回归实验中，采用分离的活性行流与均匀状态流，五组成对运行将全状态指数项的标准差从0.0668降至0.0095，同时主骨架留出集的RMSE由0.9003变为0.8953（该变化的名义成对95%区间为[-0.0116, 0.0016]），而全行RMSE增加了0.0018。作者指出，这些结果支持在单一分子划分上实现几何控制，但并未确立预测性能上的收益，也未从固定检查点理论给出训练保证。

---

## 91. DemandKV: Learned Sparse Attention with Tiered KV Caching for LLM Serving

**arXiv ID:** 2612.35756 | [PDF](https://arxiv.org/pdf/2612.35756v1)

**作者:** Chao Fei `[一作]` (King Abdullah University of Science and Technology), Panos Kalnis `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Agentic AI` `Text` `Benchmark`

多轮大语言模型应用（如编程智能体、工具调用工作流和文档助手）会累积大量的键值（KV）缓存，这些缓存通常会溢出GPU显存（HBM）。虽然将完整的KV历史卸载到主机内存（DRAM）可提供充足容量，但在这种历史上进行稠密注意力计算会受限于慢得多的PCIe链路而陷入瓶颈。现有的稀疏注意力方法虽能将活跃KV驻留量和PCIe流量与上下文长度解耦，但在真实的多轮、编程和智能体任务上会损失精度。DemandKV通过在冻结的模型权重上采用学习式稀疏注意力，并结合按需分页的主机-GPU KV缓存机制来解决这一问题：它将完整的KV历史保留在主机DRAM中，同时在GPU HBM中每个token仅保留一个紧凑的68字节、按KV头划分的路由索引（占BF16 KV大小的6.6%–13.3%），其中路由器独立于相对位置对token语义进行建模，为敏感层分配更大的注意力预算，并通过运行中的值均值（running value mean）恢复未被选中的背景token。一个小型的HBM热缓存可在本地服务大部分读取请求，因为相邻的解码步骤会复用大多数活跃token；GPU内核在计算的同时直接从主机DRAM并行获取缺失的页，并可就地复用已有的主机前缀，无需批量重载到HBM。在4块H200 GPU上针对27B至109B规模的混合架构、MoE和稠密模型、跨五项基准测试的评估表明，DemandKV的宏平均准确率与完整KV缓存相当，将满足SLO的请求容量相比仅使用HBM的引擎最高提升1.81倍，有效吞吐（goodput）相比SGLang-HiCache提升1.23倍–3.39倍，相比vLLM-Offload提升4.4倍–36.4倍。

---

## 92. Are We Done with Multi-Hop RAG? An Evidence-Ladder Audit of Five QA Benchmarks

**arXiv ID:** 2612.35738 | [PDF](https://arxiv.org/pdf/2612.35738v1)

**作者:** Anjishnu Kumar `[一作]` (Microsoft), Ankur Gupta `[通讯]` (Microsoft)

**关键词:** `Information Retrieval` `Retrieval` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文考察了用于评估 HippoRAG 2 及后续多跳 RAG 系统的五个问答基准是否真正衡量了检索质量，作者采用了一种"证据阶梯"方法：固定阅读器模型，仅系统性地改变所提供的证据，从完全不提供证据，到稠密检索、当前最强的检索流水线，再到黄金段落。作者发现，在五个基准中的三个上，最强检索流水线相较于稠密检索在两个阅读器家族上的提升最多仅为 3.5 个 F1 点，且 HippoRAG 2 的表现与其自身的稠密检索器没有可区分的差异，这表明这些基准中的大多数问题已无法区分不同的检索方法。对于明确给出了作为证据所需的每一个实体的问题，更强的检索并未带来可检测到的收益；只有一类问题结构仍留有较大提升空间，即两跳及以上且未被命名、无法从问题文本直接走捷径的串联链条，或问题隐含了其并未明说的关系的情形。作者进一步指出，在已饱和的基准上，领先系统之间已发表的性能差距大多过小，无法在 1,000 题的测试集上被可靠地检测出来；他们认为，未来的基准应围绕这种多跳链条结构设计为挑战集，并且系统比较应纳入准确率之外的维度，如计算成本与延迟。

---

## 93. Physics-Aware Action Shaping for Safe Reinforcement Learning of Tilt-Rotor VTOL Velocity Control

**arXiv ID:** 2612.35732 | [PDF](https://arxiv.org/pdf/2612.35732v1)

**作者:** Wan Faris Aizat Wan Aasim `[一作]` (UAE University), Mohamed Okasha `[通讯]` (UAE University)

**关键词:** `Robotics` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Robotic Intelligence` `Autonomous Driving` `Reinforcement Learning` `Sequential` `Physics Related`

本文研究了串级式自主飞行器控制中强化学习外环输出不安全速度指令的问题，尤其针对四倾转旋翼垂直起降飞行器——其操纵权限取决于旋翼倾角与滚转角，使得指令可行性具有逐轴和状态相关的特性。作者提出了一种"物理感知动作整形器"（Physics-Aware Action Shaper），这是一个位于强化学习智能体与飞行器之间接口处的双重角色模块：它在每一步中根据当前的倾角与滚转权限推导出飞行器仍能安全制动的最大逐轴速度，将智能体的指令裁剪至该边界，并把规划速度连同指令质量与平滑度评分一并作为观测量和奖励项返回。在使用未经修改的TD3算法、于仿真五阶段课程式训练（从倾角10度下的1米到倾角30度下的5米，每种条件五个随机种子，采用生存门控）的实验中，五个种子中有四个通过了第一道门控，随机目标成功率达99.5%至100%，且无安全终止；其中一条训练链达到了完整包线，作为单链案例研究，其在相同回合上与经典有限时间李雅普诺夫控制的串级方案表现相当（成功率100%对98.5%）。第一阶段的消融实验表明：没有整形器时没有任何种子学到策略，没有强制约束时没有种子通过门控，而缺少质量/平滑度信号时所有策略都依赖强制约束（无该信号时成功率最多仅0.5%）。作者据此得出结论：在运行时施加保证运动学可停车可行性的物理上限，是在状态相关操纵权限下保障串级强化学习安全的一种可行机制，不过闭环安全性仅在标称仿真条件下进行了测量。

---

## 94. Anchor: Automated Generation of Specification and Proof for System Verification

**arXiv ID:** 2612.35716 | [PDF](https://arxiv.org/pdf/2612.35716v1)

**作者:** Haoran Ding `[一作]` (MIT), Martin Rinard `[通讯]` (MIT)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Text` `Benchmark`

Anchor 是一个利用大语言模型自动生成软件系统规约与正确性证明的系统。它从顶层函数的规约出发，为被调用的内部函数生成并证明规约；而对于系统调用和第三方 API 等外部函数，由于其实现不可得，其规约通常只能被信任，Anchor 为此实现了一种可行性检查，能够识别出那些必然错误的规约——因为不存在任何函数能够实现它们。评估涵盖了七个基准：五个发表于顶级操作系统会议的已验证系统、一个来自私有仓库的已验证 DHCP 服务器，以及此前未经形式化验证的 Lean 定理证明器内核。结果表明，所有已验证系统都依赖具有不可行规约的外部函数，而这些不可行规约掩盖了实现层面的缺陷和系统层面的规约问题，其负面影响包括资源泄漏、系统崩溃和内存安全违规。此外，Anchor 在 Lean 内核中发现了七个缺陷和两个顶层规约问题，并已得到 Lean 开发者的确认；修复这些缺陷和问题后，实现了对 Lean 内核的首次形式化验证。

---

## 95. On the Robustness of Geometric Graph Neural Networks to Manifold Perturbations

**arXiv ID:** 2612.35909 | [PDF](https://arxiv.org/pdf/2612.35909v1)

**作者:** Caio F. Deberaldini Netto `[一作]` (Johns Hopkins University), Luana Ruiz `[通讯]` (Johns Hopkins University)

**关键词:** `Machine Learning` `Classification` `Adversarial Attack` `Graph Neural Network` `Graph` `Image` `Benchmark`

当图神经网络在由流形值数据的嵌入所构建的图上进行训练时，图算子与数据本身存在内在耦合，这意味着对少量嵌入的扰动即可重塑底层核函数的每一条边。本文研究了嵌入层面的这种脆弱性是否会传播至训练好的图神经网络的输出。作者从嵌入层面的扰动模型出发，推导了所诱导的高斯核偏差的确定性界、期望界和高概率界，进而将这些界沿图神经网络传播，得到端到端的输出稳定性保证，该保证显式地考虑了核带宽、嵌入几何结构、扰动能量、样本规模以及网络放大因子。在四个图像分类基准数据集上，所得理论界在形状和相对量级上均能预测实际观测到的输出偏差，为所推导的稳定性保证提供了实证支持。

---

## 96. Towards Autonomy-Supportive Human-Agent Interaction: A Co-Design Study with HCI and NLP Researchers

**arXiv ID:** 2612.35811 | [PDF](https://arxiv.org/pdf/2612.35811v1)

**作者:** Yumeng Wang `[一作]` (University of Illinois Urbana-Champaign), Ge Wang `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text` `Review/Survey Paper`

随着大语言模型智能体日益代表用户采取行动，支持用户自主性需要在模型行为、智能体工作流与交互设计之间进行协同决策，然而相关机制仍散见于人机交互与自然语言处理领域，限制了对如何组合与调适这些机制的理解。为填补这一空白，作者开展了一项范围综述以构建自主性支持机制的分类体系，并进一步将这些机制作为设计探针，与 HCI 和 NLP 研究者共同进行了 17 场协同设计工作坊，期间参与者评估了现有机制、审视了实践中的权衡取舍，并针对各类使用情境提出了干预方案。研究发现表明，参与者将自主性理解为能够在不被监督要求压垮的前提下判断并塑造被委派的工作。论文最后勾勒了未来研究与设计机会，以助人机交互与自然语言处理领域共同支持这些条件，同时帮助用户保持并发展其独立行动的能力。

---

## 97. How Stable Are the Baselines? A Reproducibility and Generalization Audit of YOLO Detectors on SCB-Dataset3-S

**arXiv ID:** 2612.35898 | [PDF](https://arxiv.org/pdf/2612.35898v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Object Detection` `Classification` `Recognition` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Video` `Benchmark`

本研究对YOLO系列目标检测器在SCB-Dataset3-S数据集上进行自动学生行为检测的可复现性与泛化能力进行了审计，质疑单次训练后相对于基线通常报告的2–5个百分点提升是否可靠。研究训练了六种YOLO模型，每种模型在五个随机种子下、两种评估条件下（数据集自带的划分方式与按录像划分的划分方式）分别训练，共计60次运行。在数据集自带的划分方式下，不同随机种子之间的mAP50差异最高达1.75个百分点，且nano级模型之间的排名在不同种子间发生变化；此外，根据文件名判断，所有验证集图像似乎都来自同样出现在训练集中的录像。当在独立录像上进行评估时，六种模型的mAP50均一致下降7.7至8.6个百分点，揭示出被数据集自带划分方式所掩盖的显著泛化差距。与25个已发表的基线方法相比，在数据集自带划分方式下有23个基线低于最弱的运行结果，而在按录像划分方式下有24个基线高于最好的运行结果，凸显出评估协议的选择如何剧烈影响表观性能排名。由检测器得到的行为计数同样不稳定：同一模型的两次运行在约三分之一的图像上对举手数量的判断不一致，且这种不稳定性在所考察的全部四个置信度阈值下均持续存在。作者提出了一套面向课堂行为检测研究的报告规范，以应对这些可复现性问题。

---

## 98. Formalizing the Babylonian Talmud: Two-Layer Kernel Verification and Multi-Pass Consensus Across an Entire Legal Corpus

**arXiv ID:** 2612.35870 | [PDF](https://arxiv.org/pdf/2612.35870v1)

**作者:** Bernardo Aceituno `[一作]` `[通讯]`, Bernardo Aceituno

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Explainability and Interpretability` `Text` `Graph`

本文研究的是：能否将整个历史法律语料形式化到一个证明检查器内核之中，而不引入无根据的公理，也不将真正的解释性争议压缩为单一解读。文章所针对的难题在于，对庞大且存在争议的法律语料进行规范性推理的验证，需要形式化保证，而这恰恰是无约束的语言模型自身无法提供的；然而人工形式化又很少能扩展到孤立法条或个别案例之外。作者提出了一种双层架构，并在 Lean 4 中针对完整的《巴比伦塔木德》加以实现：结构层构造可判定的规范坐标树，直接在内核中验证分页完整性、交叉引用完整性以及辩证标记；语义层则将法律学说编码于封闭的、无字符串的可判定内核之中，其意见参数显式地表示相互竞争的各拉比权威，从而使一致性、区分性以及双向反驳的证明无需自定义公理即可完成。为了把形式化从个别论证扩展到整部正典，同时抑制臆造的映射，该方法将领域路由与三遍溯源校验式共识相结合，并把所得内核扩展为一个面向自然语言法律查询的两级实时验证器。对《巴比伦塔木德》全部三十七篇 tractate（论集）的验证发现，开放链接图中存在结构性异常，并在十四个封闭内核上编译出三千余条共识定理，同时确认了针对犹太法古典四大分支的实时双向验证。

---

## 99. Baseline Systems for the Second Low-Resource Audio Codec Challenge (LRAC 2.0)

**arXiv ID:** 2612.35814 | [PDF](https://arxiv.org/pdf/2612.35814v1)

**作者:** Yusuf Ziya Isik `[一作]`, Daniel Arismendi `[通讯]`

**关键词:** `Sound` `Compression` `Computational Efficiency` `Representation Learning` `Transformer` `Auto Encoder` `Audio` `Benchmark`

低资源音频编解码器（LRAC）挑战赛关注的是需同时满足码率、计算量和延迟约束的语音编解码器。本文给出了第二届挑战赛 LRAC 2.0 的官方基线系统，其中两个赛道均以 24 kHz 下的透明编码为目标，赛道 2 还额外施加了 150 万参数上限以及内存带宽惩罚。这些基线系统对 VoCodec（首届 LRAC 挑战赛中最强的参赛方案之一）进行了改编与扩展，采用了时频编解码器、带旋转位置编码的有界因果自注意力机制，以及一个 24 层的 DAC 风格残差矢量量化器。作者详细记录了训练数据、模型架构、损失函数、优化策略、码率模式、资源核算、检查点选择以及评测流程。扩展分析考察了训练过程中码率模式的分布如何影响 1 kbps 质量与更高码率性能之间的权衡、输入电平如何影响编解码器的传递函数与潜表示，以及连续 RVQ 工作点如何影响解码音频。相关训练方案、分析用模型设计表以及训练好的检查点均已公开发布。

---

## 100. Logical Ecumenism Through Inferential Reinterpretation: a Play in Three Acts

**arXiv ID:** 2612.35881 | [PDF](https://arxiv.org/pdf/2612.35881v1)

**作者:** Victor Barroso-Nascimento `[一作]` `[通讯]`, Victor Barroso-Nascimento

**关键词:** `Logic in Computer Science`

本文探索了一种新的逻辑普适主义进路——在不同逻辑之间获得普适系统——其方式不是通过解释联结词或证明概念本身，而是通过对有争议的推理进行重新解释。作者论证说，这种推理层面的重新解释策略能够以一种引人瞩目的方式刻画逻辑之间的差异，并表明该理念在自然演绎和 sequent 演算中均可实现，且在两种形式框架下产生了截然不同的结果。遵循逻辑学与哲学中对话式呈现的传统，本文以戏剧的形式写成，通过两位虚构人物——法国哲学家路易·夏尔·佩罗与英国数学家埃莉诺·彭布里奇之间幽默的对话来展现这些思想。

---

## 101. More on Correlation Bounds for Polynomials

**arXiv ID:** 2612.35847 | [PDF](https://arxiv.org/pdf/2612.35847v1)

**作者:** Xin Li `[一作]` `[通讯]` (Johns Hopkins University), Xin Li (Johns Hopkins University)

**关键词:** `Computational Complexity`

本文研究了n比特显式布尔函数与低次多项式之间的相关性界，其基础是Chattopadhyay、Hatami、Lee、Lovett、Tal和Viola近期的一个结果：他们证明了在互不相交的块上取多数函数的异或，与F₂上次数为d的多项式之间的相关性可达2^{-Ω(n/d²)}，从而突破了长期存在的对数次数障碍，实现了指数级小的相关性界。作者给出了若干互补的结果：他们表明，采用大小为Θ(d²)的块构造的多数函数异或，使用F₂上代数次数为Θ(d²)的函数即可达到相关性2^{-Ω(n/d²)}；并且只要n ≥ C(d+1)²（C > 1为某常数），同样的相关性界可以用次数d+1——即可能的最小次数——来实现。他们确立了一个根本性的限制：证明了互不相交块上任意对称函数的异或与F₂上某个次数为d的多项式的相关性至少为2^{-O(n/d²)}，这说明此类构造无法取得更优的渐近界，且该结论可推广到任意输入分布。此外，对任意p ≥ 3以及与q互素（gcd(p,q)=1）的素幂q，互不相交的奇数大小Θ(p²d²)块上MOD_p函数的异或与F_q上所有布尔值次数为d的多项式之间的相关性为2^{-Ω_p(n/d²)}。最后，对于与q互素的p ≥ 2，模相位函数x ↦ e^{2πi|x|/p}本身就达到了相同的渐近相关性界，只要n ≥ Cp²d²（C > 1为某常数），而无需对布尔MOD函数取异或。

---

## 102. Where AI Assurance Ends: Designing Forensic Readiness into AI Systems

**arXiv ID:** 2612.35813 | [PDF](https://arxiv.org/pdf/2612.35813v1)

**作者:** Ali Dehghantanha `[一作]` (University of Guelph), Sileshi Nibret Zeleke `[通讯]` (University of Guelph)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Agentic AI`

本简报聚焦于人工智能保障实践与取证调查之间的鸿沟：前者评估系统在运行过程中是否按预期行为运作，后者则试图事后重建系统做了什么、为何这样做，以及该解释能否向缺席的第三方作出辩护。作者认为，标准保障流程——部署前评估、运行时监控与策略约束——所产生的记录对于取证重建而言是必要的但并不充分，因为根据具体主张的不同，重建可能需要保全事件发生当时生效的确切模型与服务配置、系统所改动过的环境与数据，以及系统自身无法篡改的记录。由于人工智能输出无法按需复现、已部署模型会随时间发生漂移，这种证据状态无法通过事后重放加以恢复，因此取证就绪性必须作为一项设计属性在事件发生之前嵌入人工智能部署之中，而非事后加装。本简报阐明了保障记录能够捕捉与遗漏的内容，解释了非确定性与对抗性主体如何使证据处境复杂化，并提出了八个开放研究问题，涵盖从基于快照保全智能体环境到对人工智能辅助调查工具进行取证验证等主题。

---

## 103. MARVEL: Safe and Resilient Multi-Agent Reinforcement Learning under Actuator-Side Attacks

**arXiv ID:** 2612.35837 | [PDF](https://arxiv.org/pdf/2612.35837v1)

**作者:** Keshawn Smith `[一作]` (University of Connecticut), Shan Zuo `[通讯]` (University of Connecticut)

**关键词:** `Multiagent Systems` `Autonomous Driving` `Adversarial Attack` `Robotic Intelligence` `Reinforcement Learning`

多智能体强化学习（MARL）可实现互联自动驾驶车辆的协同决策，但在执行器侧遭受攻击或损坏的情况下保障安全性仍具挑战。尽管近期安全强化学习的研究进展已将基于控制屏障函数（CBF）的安全滤波与奖励塑形相结合，但如何将该范式扩展以提升对执行器侧攻击的韧性，目前仍鲜有探索。作者提出了MARVEL框架，这是一个统一框架，将抗攻击控制屏障函数（AR-CBF）融入MARL训练过程，通过结合抗攻击安全滤波与韧性感知奖励塑形，在最小化纠正性干预的同时保持未来机动的可行性，从而促使策略将安全性与韧性目标内化。在CARLA高速公路场景下的初步实验表明，仅在运行时使用标称CBF-QP的MARVEL可将攻击下的碰撞率从18%降至4%，并将恢复时间较仅使用滤波器的训练方式缩短65%，同时将训练期间的滤波器干预比例从28.4%降至11.3%。作者计划在F1TENTH协同车辆平台开展物理验证，但目前尚未报告相关结果。

---

## 104. Exploration of a New Inter-Limb Coordination Training Paradigm using Socially Assistive Aerial Robots and Humanoid Synthetic Agents

**arXiv ID:** 2612.35882 | [PDF](https://arxiv.org/pdf/2612.35882v1)

**作者:** Georgia Kouvoutsakis `[一作]` (University of California, Riverside), Konstantinos Karydis `[通讯]` (University of California, Riverside)

**关键词:** `Robotics` `Classification` `Recognition` `Robotic Intelligence` `Anomaly Detection` `Time Series` `Sequential`

本文研究并评估了一种两阶段闭环偶联学习框架，该框架采用人形合成智能体（HSA）与社会辅助空中机器人（SA²R），探索一种新的肢体间协调训练范式。其研究动机源于这样的观察：婴儿的偶联学习环境通常依赖实体交互工具，且仅提供单一奖励，而具备动态三维运动能力的空中机器人则可提供更具动态性和针对性的奖励。为保证该测试平台开发阶段的安全性，HSA代替婴儿执行踢腿动作并对其进行适应性调整，SA²R则检测这些动作模式的变化并实时给予针对性奖励；评价指标包括动作模式分类准确率以及SA²R反应的准确率与延迟。作者首先展示了用于检测踢腿动作的启发式移动窗口方法的优势与局限，并考察了SA²R的反应延迟；随后提出一种基于解析式数字信号处理的替代检测框架，该方法利用基于希尔伯特变换的相位提取和连续相对相位，在离线分析中对记录信号进行逐样本分类，结果表明从离散的符号计数逻辑转向解析式协调空间能够提高对更复杂动作模式的分类准确率。为评估泛化能力，作者还考察了一种基于学习的方法，并在加入合成噪声的数据上进行了测试，两种解析方法在噪声增大时均表现出平缓的性能退化。最后，作者将一种合成偶联学习范式应用于HSA，以验证实时感知与自适应运动行为，整体工作作为一个技术与概念验证（伦理层面），在面向脆弱人群部署之前，于受控环境中评估该闭环框架的可行性与可重复性。

---

## 105. PORTAL - Part II: Systematic Benchmark Suite Construction and Experimental Use

**arXiv ID:** 2612.35921 | [PDF](https://arxiv.org/pdf/2612.35921v1)

**作者:** Delaram Yazdani `[一作]` (Liverpool John Moores University), Xiaodong Li `[通讯]` (RMIT University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark` `Data Synthesis`

本文提出了一套系统化的方法学，用于构建和使用面向连续优化研究的基准测试集，其基础是配套论文（第一部分）中提出的可控地形生成器 PORTAL（优化研究、测试、分析与学习平台）。该方法针对如下挑战：尽管可控基准生成器能够产生大量优化问题，但要组装出一个契合特定研究问题的测试集，仍需就结构范围、组成方式与实例变化等作出明确决策，而人工完成这一过程十分耗时。在所提出的工作流中，用户首先定义结构分类体系，并对配方（recipe）目录进行过采样，每个配方指定一个完整的地形配置；随后通过地形特性与优化器响应来刻画候选问题，从而在用户设定的测试集规模与类别组成约束下，完成冗余消解并从保留池中筛选代表性问题。独立的实例实现机制用于控制具体评估实例围绕所选配方的变化方式，工作流还支持互不相交的训练集与测试集，以及面向更大规模元算法数据集的测试集引导式扩充。作者通过一次示例性构建及多项实证研究展示了该方法，涵盖测试集筛选、受控实例变化、优化器对比评估以及配方层面的敏感性分析，并发布了 PORTAL Studio 软件及 Python 源代码，连同相关配方与测试集，以支持复现与再利用，从而将可配置的地形生成与面向特定用途的基准测试集构建及其实验使用连接起来。

---

## 106. Evolutionary AI Threat Assessment

**arXiv ID:** 2612.35919 | [PDF](https://arxiv.org/pdf/2612.35919v1)

**作者:** Andrew T. Cadotte `[一作]` `[通讯]`, Andrew T. Cadotte

**关键词:** `Neural and Evolutionary Computing` `Agentic AI`

受控实验已经表明，AI智能体能够将自身复制到新的主机上、传播至多七代，并传递可提高后代成功率的遗传性改变；与此同时，智能体任务的时间跨度不断延长，而在固定性能水平下推理成本以每季度约47%的速度下降，这些都降低了自主复制的门槛。本文主张，一旦某个AI种群的后代获取并持续更新其复制所需的资源，且遗传性差异改变了它们留下的后代数量，该种群便跨越了进入达尔文式演化的阈值；从那一刻起，无论是否有人为智能体设定此类目标，选择压力都可能偏向于资源获取与抗关停能力，而对单个模型进行的对齐训练无法确保其后代仍保留被训练出的行为。遏制必须在每一次部署中都成立，而在单次部署失败风险严格大于零的条件下，遏制在某个环节失效的概率趋近于一。早期观察无法揭示某一谱系是否会长期存续：作者构造了两个在前两代存活情况完全相同的分支种群，其中一个必然灭绝，另一个则有约4.8%的概率无限期存续；作者还指出，一个平均后代数不足一只的创始类型，仍可通过产生平均后代数超过一只的遗传变异体而开启永久谱系；在缺乏经过校准的检测率与背景率的情况下，关于智能体活动的公开报告与从零到一之间的任何定殖概率都相容。作者定义了演化阈值的可测量判据，对15个已发表的传播树和186万个Hugging Face模型进行了普查，并提供了一套协议与日历时间模型，可将亲代层面的后代数量、资源更新和可遗传的繁殖差异转化为AI谱系在给定日期之前完成定殖的概率。

---

## 107. Think in Language, Act in Code: Searching Programmatic Policies via Natural Language

**arXiv ID:** 2612.35844 | [PDF](https://arxiv.org/pdf/2612.35844v1)

**作者:** Hamid Reza Dehbashi `[一作]` (University of Alberta), Levi H. S. Lelis `[通讯]` (University of Alberta)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

本工作针对强化学习中合成有效程序化策略这一难题，提出了一种双层搜索过程，以自然语言作为对庞大且敏感的候选程序空间的抽象。每个候选策略首先被表述为由大语言模型提出的自然语言程序，随后通过迭代式的 Python 代码合成将其转化为可执行策略，并借助环境交互产生的反馈在两个层次上引导搜索。作者在一系列 MiniHack 任务、Montezuma's Revenge 以及 MicroRTS 上对该方法进行了评估，结果表明，与基线方法相比，通过自然语言程序进行搜索能够同时提升程序化策略搜索的效率和所发现策略的质量。

---

## 108. Convex Information-Theoretic Formulation for Source-Free Multiple-Source Domain Adaptation

**arXiv ID:** 2612.35825 | [PDF](https://arxiv.org/pdf/2612.35825v1)

**作者:** Noga Zemer `[一作]` (Reichman University), Shai Fine `[通讯]` (Reichman University)

**关键词:** `Machine Learning` `Domain Adaptation` `Optimization` `Mixture of Experts`

本文提出了 XI-FORM，一个面向无源数据的多源域自适应的凸且可全局求解的框架，针对经典的混合自适应场景——目标分布是各源域的未知凸混合，且仅有固定的预训练源专家模型和源层面的聚合信息可用，无法访问源训练数据或目标标签。尽管基于分布加权的假设具有强有力的理论保证，但现有针对该问题的构造性方法依赖非凸优化，只能给出驻点保证。作者将该问题重新诠释为一个带约束的信道容量问题，推导出凸规划模型，在源风险约束下联合学习全局源权重与实例级的专家责任分配，从而在保持所有源专家模型固定的前提下获得全局最优解，并具备显式的最优性条件和事后风险证书。在受控的源混合目标上的实验表明，该方法相较最接近的非凸分布加权基线取得了一致的性能提升，且性能接近已知真实目标混合比例的 oracle。

---

## 109. Interpreting and Specifying Rhythmically Encoded Motion Direction and Speed

**arXiv ID:** 2612.35841 | [PDF](https://arxiv.org/pdf/2612.35841v1)

**作者:** Alessio Bellino `[一作]` (Pontificia Universidad Católica de Chile), Chiara Mascetti `[通讯]` (Università degli Studi di Milano)

**关键词:** `Human-Computer Interaction` `Audio` `Multimodality`

许多物体，无论是有生命的还是机械的，都会在空间运动中产生节奏，而节奏模式和速度（tempo）是物体速度的强烈指标。在人机交互领域，已有研究表明，通过产生节奏序列可以控制物体在二维空间中的轨迹。本研究采用两项跨模态映射任务，考察人类在以下两方面的能力：（i）解读同时呈现的等时脉冲序列（以声像移动和频谱亮度作为线索），将其理解为物体拖曳所赋予的速度和方向；（ii）通过每次敲击一个轴的方式，执行节奏单元，这些单元一经迭代和叠加，即可对应于运动视觉物体的速度与方向。研究为节奏编码速度向量的解读与设定两方面均提供了准确性和精确度指标。

---

## 110. Villanova2: Building Competitive Open LLMs for Five European Languages

**arXiv ID:** 2612.35911 | [PDF](https://arxiv.org/pdf/2612.35911v1)

**作者:** Stefano Simonazzi `[一作]`, Andrea Zugarini `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Mixture of Experts` `Vision Language Model` `Text` `Image` `Multimodality` `Benchmark`

Villanova2 项目推出了一套完全开源的语言模型家族，支持英语、法语、德语、意大利语和西班牙语，其中包括两个从零开始训练的模型：Villanova2-2B（拥有 24 亿参数的稠密 Transformer 模型）和 Villanova2-15B-A3B（总参数量为 155 亿、每个词元激活 39 亿参数的混合专家模型）。这两个模型共用一个专为上述五种目标语言构建的分词器，并采用相同的 4.7 万亿词元预训练流程，将上下文长度扩展至 128,000 个词元，随后进行结合监督微调、偏好优化以及基于可验证奖励的强化学习的后训练。在 37 项基座模型基准测试中，两个模型在具有可比激活参数规模的模型中均取得了具有竞争力的成绩，仅明显落后于激活参数规模为其 2–3 倍的模型。在涵盖 85 项基准测试的指令微调评测中，Villanova2-2B 成为其规模级别中表现最佳的欧洲模型，优于 Qwen3.5-2B 等强劲竞争对手；同样地，Villanova2-15B-A3B 在同等规模的欧洲模型中处于领先地位，尽管所需内存仅为 Kolibri-1（781 亿总参数、激活 35 亿）和 Apertus-v1.5-70B 的四分之一到五分之一，却能与之相媲美，并且它在所有参与比较的欧洲模型中于非英语任务上取得了最高的平均分。作者进一步将两个基座模型扩展至面向文档的视觉能力，所得的视觉-语言模型在作者提出的多语言文档理解基准 MDU 上，于各自规模级别中排名第一。

---

## 111. Arrow Flow Matching for Reaction Mechanisms

**arXiv ID:** 2612.35855 | [PDF](https://arxiv.org/pdf/2612.35855v1)

**作者:** Milan Papež `[一作]` (Czech Technical University), Tomáš Pevný `[通讯]` (Czech Technical University)

**关键词:** `Artificial Intelligence` `Generation` `Explainability and Interpretability` `Drug Discovery` `Flow-based Model` `Graph` `Biomedical Data`

化学家用表示价电子对移动的箭头来解释反应，而由这类箭头构成的基元步骤既不产生也不消灭原子或电子。本文提出了一种针对此类箭头的生成模型，其中状态为整数键-电子矩阵，动力学为由离散流匹配训练的马尔可夫链。核心设计选择涉及基元事件，即一次更新施加于状态的改变。常见的选择是编辑单个矩阵元素，但作者证明，一个独立地抽取每个元素的模型只有在每个元素上都是确定性的情况下才能精确地守恒电子数。相比之下，箭头流匹配（Arrow Flow Matching）将基元事件取为从一个四元素字母表中的一次移动，该字母表对应于化学家箭头的矩阵形式；每一次这样的移动都保持电子数不变，且链只能在某个逐原子有效状态表所允许的位置停止。因此，守恒性归约为一个代数恒等式，有效性归约为对单个 softmax 类别的一次查表，二者均以概率一成立；并且由于每一次更新都是一个箭头，模型的轨迹可读作化学家可检视的反应机理。这些保证几乎不损失精度：箭头流匹配与逐元素模型都比作者重新训练的所有先前模型更准确，而箭头流匹配达到了与逐元素模型相当的精度，与此同时逐元素模型需要过滤器、重采样以及数倍的网络评估才能达到可比的有效性。由于箭头流匹配的每个候选都守恒电子，其路径搜索从不扩展已被破坏的中间体，并在较小的扩展预算内求解出最多的路径。

---

## 112. Do LLMs Have Research Taste? An Analysis Using BoLeBench

**arXiv ID:** 2612.35887 | [PDF](https://arxiv.org/pdf/2612.35887v1)

**作者:** Minglai Yang `[一作]` (Scale AI), Ying Liu `[通讯]` (Scale AI)

**关键词:** `Artificial Intelligence` `Benchmark` `Data-Centric Learning` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

随着大语言模型（LLM）日益被用于递归式自我改进——即生成并实现研究想法以提升自身能力——研究者必须在有限算力条件下判断该推进哪些想法，而这种判断体现了"研究品味"（research taste），目前却缺乏良好的度量方式。作者提出了 BoLeBench，一个以后见之明作为真值来评估 LLM 前瞻能力的基准：其做法是从一组并行展开的试验出发，让不同的智能体在匹配的算力预算下尝试改进同一个共享基线、完成固定的机器学习研究任务；随后由一个 LLM 评审阅读同一任务两次尝试的删节版、不含结果的描述，并预测哪一次得分更高，而已实际执行的结果即作为真值，无需人工标注结果标签。该流程覆盖五类研究决策，在四种信息量水平上测试"二选一"判断，并从多个维度为每个评审打分；随着模型再训练，还基于知识截止后的语料构建了新的题库。作者发布了来自四个语料的 4,059 个盲测配对，并报告了若干发现：在 AI4AI 配对中，对于大胆程度差异明显的样本，一个简单的"选更大胆者"启发式规则优于所有使用完整描述的评审；最强的评审能在正确的配对上偏离该先验，但偏离频率过低，以致无法胜过始终遵循该先验的做法；在十个共享的锚定配对上，人类多数意见与模型多数意见完全一致，包括犯下同样的三个错误；在一个包含 16 个评审的排行榜上，排名相邻的评审之间没有统计显著差异，因此结果应按层级来解读，其中最强评审在智能体尝试语料上的得分为 70.3%，而九个评审的多数投票为 66.4%；当要求评审从同一任务的十次尝试中选出最佳时，最强评审的正确率为 36.0%，而随机猜测的正确率为 10%，表明仍有 substantial 的提升空间。

---

## 113. BioSET: Interactive Visual Analysis of Biomarker Co-localization in Large Multi-Volume Tissue Data

**arXiv ID:** 2612.35829 | [PDF](https://arxiv.org/pdf/2612.35829v1)

**作者:** Chahat Kalsi `[一作]` (New York University), Robert Krüger `[通讯]` (New York University)

**关键词:** `Human-Computer Interaction` `Anomaly Detection` `Computational Efficiency` `Explainability and Interpretability` `Vision Language Model` `Image` `Biomedical Data`

BioSET 是一种基于集合的可视化分析方法，用于在细胞分辨率下探索和分析太字节级的生物多体积组织数据，其目标任务是识别反映细胞功能的蛋白质生物标志物的共定位，从而揭示细胞相互作用及癌症等疾病机制。该系统将可扩展的交互式多体积可视化与视觉引导方法相结合：它在不同空间尺度上量化生物标志物之间的交集——从直接重叠加到更广泛的邻域范围——并通过两种互补方式加以呈现，即用于汇总标志物表达及共定位标志物集合的 UpSet 图，以及嵌入体积数据中、引导用户定位相应感兴趣区域（ROI）的空间视觉线索。用户可控的透镜可展示 ROI 的最佳观察角度，以最大化共定位的清晰度；BioSET 还查询视觉语言模型（VLM）为这些区域补充语义上下文，生成直接渲染到体积数据中的标签，并为已标记的 ROI 生成报告。作者通过多项方式验证该方法：评估引导功能的手动用户研究、与领域专家合作的癌组织案例研究、与已发表发现对比的生物学验证，以及针对 VLM 的消融研究。

---

## 114. High-Value Compact Region Discovery via Center-of-Mass-Guided Adaptive Search

**arXiv ID:** 2612.35822 | [PDF](https://arxiv.org/pdf/2612.35822v1)

**作者:** Xingzhong Fan `[一作]` (University of Rochester), Nikolaus Augsten `[通讯]` (University of Salzburg)

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Segmentation` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

许多科学数据来源——如天气雷达、脑成像和分子云观测——均以三维标量场的形式表示，其中体素值编码了雷达反射率、功能相关性或辐射强度等物理量。区域发现问题旨在识别高值、空间连通且几何紧凑的任意大小体素区域，作者将其建模为一个在总体素值与几何紧凑性之间进行权衡的集合优化问题。为此，他们提出了Frontier-CoM方法，该方法将体素值与经尺度补偿的质心（CoM）位移相结合，构成局部增益函数，用于指导邻近体素的加入并判定区域生长何时终止；质心随体素的加入而增量更新，从而使每个候选邻近体素的评分可在常数时间内完成。作者为自适应停止准则提供了理论保证，并对解的质量进行了分析。在合成数据上的实验表明，Frontier-CoM能够准确恢复真实区域大小，在取得与固定尺寸优化基线方法相当的解质量的同时实现了数量级上的加速；一项脑成像案例研究进一步表明，该方法能够发现具有神经科学意义的区域。

---

## 115. DEFT: a Metamodel for Agentic Skills

**arXiv ID:** 2612.35818 | [PDF](https://arxiv.org/pdf/2612.35818v1)

**作者:** Quim Motger `[一作]` (Universitat Politècnica de Catalunya), Xavier Franch `[通讯]` (Universitat Politècnica de Catalunya)

**关键词:** `Software Engineering` `AI Code Assistant` `Agentic AI` `Text`

智能体技能包将软件工程活动封装为自然语言指令的文件夹，供编码智能体按需加载，但现有的开放规范使各项技能彼此孤立，导致组织无法治理某一变体可以修改流程中的哪些环节、哪些技能可以组合以及每个步骤必须交付什么。为解决这一问题，本文提出了 DEFT——一种沿两个维度组织的智能体技能元模型：特化维度将技能排列为类型化层次结构，其片段分为最终（final）、抽象（abstract）或默认（default）三类（类似于模板方法模式）；组合维度则将技能串联为工作流，其边承载类型化的产物与契约。由于技能族会收窄其输入，因此这两个维度必须联合校验。作者实现了一个校验器和一个标准 SKILL.md 文件的生成器，将其应用于基于公开技能构建的"需求到测试"工作流，并从功能正确性、功能完备性和可维护性三方面进行评估。校验器检出了全部 311 个人为植入的缺陷，DEFT 覆盖了实践中观察到的 14 种结构化约定中的 12 种，重建后的公开技能维护所需词元减少 20%。作者设想 DEFT 能让从业者在智能体执行任何技能之前，像对待代码一样复用并校验技能库。

---

## 116. SAT Solving with Neural Cellular Automata

**arXiv ID:** 2612.35903 | [PDF](https://arxiv.org/pdf/2612.35903v1)

**作者:** Linus Eickhoff `[一作]` (Ecole Polytechnique Federale de Lausanne), Orr Paradise `[通讯]` (Resolution)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Computational Efficiency` `Data-Centric Learning` `Graph`

本文研究了求解器能否从在小型布尔可满足性实例上的失败搜索中学习，并泛化到规模大得多的实例，由此提出了CAssata——一种神经细胞自动机，它针对每个问题族学习一个仅含3万个参数的局部规则。在每一步中，同一规则并行地更新文字出现位置的随机子集，并且系统能够自行生成训练目标而无需外部提供的解：当所提议的赋值失败时，"事后植入"会修改公式，使该赋值成为其解，同时将改动限制在原始实例范围内；随后"自归约采样"通过将某个变量固定为其所赋的值来抽取一个带标签的子问题。在阈值附近的随机3-SAT上，用最多100个变量训练、在1000个变量上以64000步测试，平均求解率为40.1%，而所测试的最佳神经基线为23.4%；在NeuroSAT的可满足k-SAT分布上，CAssata达到91.9%，而最佳神经基线仅为2.8%。在同一批k-SAT实例的计时比较中，在RTX 4090上对每个实例进行一次展开，每个实例在一分钟内求解了500个中的498个（中位耗时0.17秒），优于在同一六核工作站上测试的任何经典求解器。在数独-极限（Sudoku-Extreme）上，仅用1000个简单谜题训练即可让CAssata求解出经单位传播后剩余的全部375497个测试谜题；不过在整数分解问题上，即使在训练规模范围内，求解率也会急剧下降。

---

## 117. Seeing Beyond the Target: Guiding Multimodal Lifelong Navigation with Visual Context

**arXiv ID:** 2612.35901 | [PDF](https://arxiv.org/pdf/2612.35901v1)

**作者:** Hongyan Feng `[一作]` (Zhejiang University), Xuhong Zhang `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Retrieval` `Robotic Intelligence` `Optimization` `Agentic AI` `Simultaneous Localization and Mapping` `Image` `Multimodality` `Benchmark`

多模态终身导航要求智能体在同一环境中利用历史观测与当前观测依次定位多个目标，然而现有方法往往通过检测到的物体或房间标签来检索观测，忽略了区域上下文与房间内部变化，且主要将检索到的观测用于目标匹配或几何前沿打分，而非用于提出新的搜索位置。针对这些局限，作者提出了TreeNav框架，该框架通过三种机制在检索、探索与重检三个阶段中融合空间—语义上下文：一是自适应空间—语义层次索引，它依据区域空间上下文组织历史观测，并从与目标相关的区域中检索代表性观测；二是视觉语义前沿，它利用检索到的观测与当前观测中的线索提出可达的搜索位置，作为几何前沿的补充；三是覆盖感知的主动重检机制，它在无可执行候选位置时被激活，通过结合区域相关性与观测充分性来优先选择需要进一步观测的位置。TreeNav无需针对特定任务进行模型训练，即在GOAT-Bench完整验证集（val-unseen划分）上取得了73.14%的成功率和50.14%的路径长度加权成功率，在同一评测协议下分别超过各指标最优对比基线6.62和5.44个百分点。

---

## 118. WattVisor: Stop Paying for Your Neighbor's Watts on Shared GPUs

**arXiv ID:** 2612.35900 | [PDF](https://arxiv.org/pdf/2612.35900v1)

**作者:** Jiayi Wang `[一作]` (University of Washington), Ang Li `[通讯]` (University of Washington)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization`

由于芯片功耗需求不断增长、功率超订以及平台层面在供电与散热方面的限制，数据中心GPU日益在功率受限（power cap）条件下运行；当此类GPU通过英伟达多实例GPU（MIG）分区在AI服务与其他工作负载之间共享时，各分区虽拥有独立的计算与显存资源，却共享设备级的功率上限和SM时钟频率，这意味着一旦某个租户将GPU驱动至功率上限，共享的DVFS调速器就会对所有分区进行降频，从而可能导致对延迟敏感的邻居租户无法满足其延迟目标。为解决这一问题，作者提出了WattVisor——一种功率管理架构，它将功率视为可显式管理的按租户划分资源，通过按分区功率计量与独立的按GPC（图形处理簇）动态电压频率控制相结合来实现；其中的功率仲裁器利用各租户的功率预算、优先级和阶段（phase）声明，在每个阶段开始前选定工作点，并以亚毫秒级间隔依据分区能耗计数器进行更新，同时按优先级顺序出借未被使用的功率预算。在一个基于经H100与B200功耗模型校准的开源服务模拟器上的评估表明，在所有受测的H100和B200功率上限下，WattVisor都能将被赋予优先级的交互式租户的首词生成时间（TTFT）恢复至接近其在相同功率上限下单独运行时的水平（1.00–1.07倍），而在未使用WattVisor时实测的减速分别高达1.35倍和2.18倍，这表明在空间共享的GPU上实施按租户的功率控制可以缓解跨租户干扰。

---

## 119. Measuring the Value of Interaction Modeling in Human Trajectory Prediction

**arXiv ID:** 2612.35890 | [PDF](https://arxiv.org/pdf/2612.35890v1)

**作者:** Andrew Stratton `[一作]` (University of Michigan), Christoforos Mavrogiannis `[通讯]` (University of Michigan)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Data-Centric Learning` `Transformer` `Flow-based Model` `Sequential` `Benchmark`

本文研究了人类轨迹预测中的性能提升在多大程度上真正归因于交互建模，而非仅依赖于个体运动建模。作者指出，交互行为难以用解析方式加以刻画，因此当前最先进的模型通过带有智能体间函数的神经架构隐式地学习交互，但交互在个体运动之外的实际贡献一直未被单独剥离出来。他们的核心洞见在于：尽管交互难以直接度量，却可以通过结构性的方式强制消除——若每个智能体的预测结果对所有其他智能体的历史保持不变，则该预测器即不存在交互建模。基于对智能体状态与场景级变量的分层更新这一常见结构的分析，他们系统性地修改现有预测器以满足这种不变性，同时保留其他所有组件不变，并将由此产生的性能差异定义为"交互效用"（Interaction Utility）。在四个模型和两个数据集上的实验表明：在广泛使用的ETH/UCY基准上，交互效用大多为负值，说明交互建模在该基准上并无助益；而在一个新的ATC基准上，交互效用为正值，且随数据量增加而增大；此外，将置换等变性与几何等变性引入一种近期的流匹配模型后，取得了最先进的性能，并在数据规模扩大时带来正的交互效用增益。这些结果提示，近期在基准上的性能提升并非源于更优的交互建模，并指出更具信息量的数据集以及对对称性的利用是学习交互行为的有前景方向。

---

## 120. First-Fit Uses Fewer Than $(3+2\sqrt{2})ω$ Colors on Nonempty Interval Graphs

**arXiv ID:** 2612.35875 | [PDF](https://arxiv.org/pdf/2612.35875v1)

**作者:** Sajad Faghfoor Maghrebi `[一作]` `[通讯]` (University of Toronto), Sajad Faghfoor Maghrebi (University of Toronto)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究了首次适应（First-Fit）着色算法在非空区间图上的最坏情形性能，其中最优着色仅需 ω 种颜色（ω 为团数）。作者证明，无论顶点到达顺序如何，首次适应算法至多使用 1+(3+2√2)(ω−1) 种颜色，将最坏情形比值的经典上界 8 以及近期的界 4+2√2 改进为 3+2√2 < 5.83，而已知由 Kierstead、Smith 和 Trotter 建立的界为 5。关键技术在于寻找一条被多种不同颜色的区间所覆盖的直线上的点，并按颜色递增的顺序追踪一个不断缩小的候选点集，采用一种记账方案，对每段此类候选点序列的两端记账较少、向中间记账较多，从而用单一的势函数来界定缺失颜色的数量。作者还证明了 3+2√2 对于文中所定义的按高度证书类是最优的，并且所有证明均在 Lean 证明助手中标识化并通过验证。

---

## 121. Probabilistic End-to-End Hierarchical Forecasting with Conditional Flow Matching

**arXiv ID:** 2612.35874 | [PDF](https://arxiv.org/pdf/2612.35874v1)

**作者:** Gabriel della Maggiora `[一作]` (Amazon), Iñaki Estella Aguerri `[通讯]` (Amazon)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Flow-based Model` `Ordinary Differential Equation` `Time Series` `Benchmark`

本文研究了层次化场景下的概率预测难题：所生成的未来轨迹分布既要满足严格的聚合约束，又要刻画复杂的不确定性。作者提出了层次化条件流匹配（HCFM），这是一个端到端框架，通过一个连续时间动力系统来生成未来轨迹，该系统将可学习的残差流与用于历史一致性和层次一致性的显式项相结合。该框架支持两种互补的实例化形式：一种是在整个积分过程中保持逐样本一致性的投影动力学，另一种是具备精确端点校正能力的软引导动力学；两者均能生成各自一致的预测样本，而无需限定于某个固定的参数化输出分布族。在六个公开基准数据集上，单一配置（HCFM-UNet）在其中的四个数据集上取得了最低的总体平均缩放连续分级概率评分（sCRPS），在其余两个数据集上则与此前的最优方法相当；相较于CLOVER，在全部六个数据集上平均相对降低了13.4%，同时点预测精度也具有竞争力。

---

## 122. The Art of Multi-Modal RAG Search in Vector-Relational Databases: a Systematic Evaluation

**arXiv ID:** 2612.35915 | [PDF](https://arxiv.org/pdf/2612.35915v1)

**作者:** Suchitra Roy `[一作]` (University of New Brunswick), Suprio Ray `[通讯]` (University of New Brunswick)

**关键词:** `Databases` `Retrieval` `Benchmark` `Transformer` `Retrieval-Augmented Generation` `Vision Language Model` `Multimodality`

多模态非结构化数据日益增长的规模对传统关系型数据库构成了挑战。尽管向量-关系型数据库作为融合关系型与向量能力的统一解决方案已经出现，但其功能与性能差异较大。本文对两种开源向量-关系型数据库系统中由视觉-语言模型（VLM）支持的多模态检索增强生成（RAG）搜索进行了系统的实验评估。评估采用了一个AI辅助的个性化营养应用以及一个具有不同数据规模的合成数据集来考察可扩展性。研究揭示了现有系统中的若干有趣发现与问题，并指出了改进向量-关系型数据库中多模态RAG搜索能力的未来研究方向。

---

## 123. PointEdit: Precise and Intuitive Image Editing with Sparse Control Points

**arXiv ID:** 2612.35856 | [PDF](https://arxiv.org/pdf/2612.35856v1)

**作者:** Yuhan Wang `[一作]` (University of California, Santa Cruz), Soo Ye Kim `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Image` `Video` `Benchmark`

现代生成式图像编辑器通常依赖文本指令、有时辅以掩码，但由于此类输入缺乏关于编辑应如何执行的充分空间信息，精确的对象操控仍然是一项挑战。稀疏点为通用图像编辑提供了一种直观且空间精确的交互界面，然而现有的基于拖拽的编辑方法受制于缺乏具有显式点对应关系的训练数据，转而依赖视频中的点轨迹或运动物体部件的渲染结果，因而无法处理对象插入等编辑任务。为解决这一问题，本文提出了PointEdit——一个由稀疏点控制的图像编辑模型，其中每个点作为一个token，通过扩散Transformer的旋转位置编码被置于其自身坐标处。该模型在合成渲染数据上进行训练，这类数据中两个视角下可见的表面点具有已知的精确对应关系；作者证明了仅凭合成数据，借助预训练编辑器强大的生成先验，就足以学到精确的基于点的编辑能力。PointEdit支持广泛的编辑类型，包括对象移动、旋转、缩放、铰接形变、移除和插入，并引入了两个基准——PointEdit-Render和PointEdit-Real——用于系统性评估。实验表明，相较于FLUX.2骨干网络，编辑精度得到显著提升，且PointEdit优于通用的商业化基线方法。

---

## 124. Where Low-Bit VLA Policies Fail: Layer Isolation and Conditional Recovery on LIBERO-Spatial

**arXiv ID:** 2612.35884 | [PDF](https://arxiv.org/pdf/2612.35884v1)

**作者:** Khagendra Khatri `[一作]` (California State University, East Bay), Moayed Daniel Daneshyari `[通讯]` (California State University, East Bay)

**关键词:** `Robotics` `Compression` `Computational Efficiency` `Robotic Intelligence` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Benchmark`

本文研究了视觉-语言-动作（VLA）策略中哪些权重分量在量化后会导致任务失败，以及恢复这些分量能否使成功率回升；作者在 LIBERO-Spatial 基准上，采用仅权重量化（simulated weight-only quantization）并配合成对的闭环回合实验展开分析。在 Cosmos Policy 中，仅对时间步嵌入器（timestep embedder）施加对称的逐通道四位舍入，就使成功率在两个互不重叠的评测面板上从 97/100 崩塌至 0/100；进一步的分解实验表明，仅量化第一个时间步投影得到 0/50 的成功率，而仅量化第二个时间步投影则得到 50/50；将第一个投影保持为参考精度、同时量化其余 453 个符合条件的线性权重张量，可恢复 48/50 的成功率，与全参考精度下的 49/50 十分接近，而对全部 454 个张量采用分组四位舍入同样达到 49/50。在 OpenVLA-OFT 中，保护动作输出投影使四位量化的成功率从 8/50 提升至 49/50，但即便采取了该保护措施，三位逐通道量化的成功率仍停留在 0/50，说明这种恢复机制依赖于位宽。在 Octo-Small 中，仅量化输出投影便使成功率完全归零，而在四位设置下恢复该投影可取得 23/50 的成功率（参考精度下为 35/50），呈现出部分但不完全的恢复。这些发现表明，孤立地测试单个层与衡量保护这些层所带来的收益，回答的是关于量化敏感性的两个根本不同的问题；作者并指出，所有实验均在仿真环境中完成，部署速度与内存占用尚未测量。

---

## 125. Cache-Aware Performance Prediction for Sparse Matrix-Vector Multiplication

**arXiv ID:** 2612.35916 | [PDF](https://arxiv.org/pdf/2612.35916v1)

**作者:** Omid Asudeh `[一作]` (University of Utah), P. Sadayappan `[通讯]` (University of Utah)

**关键词:** `Performance` `Computational Efficiency` `Optimization`

本文研究了稀疏矩阵-向量乘法（SpMV）执行时间预测这一难题。SpMV 是科学计算中的关键内核，其性能之所以难以建模，是因为稀疏矩阵中非零元素的分布导致了不规则的数据访问模式。作者提出了一种解析建模方法，将 SpMV 的执行时间分解为计算开销和通过存储层次结构进行数据搬移的开销两部分，并提出了一种在组相联缓存中建模缓存缺失的方法，该方法对原本针对全相联缓存提出的经典重用距离分析进行了改造。模型参数通过不同规模的合成矩阵测量并结合一次简短的流式带宽测量进行标定。作者报告称，该解析方法的精度优于以往基于特征的机器学习模型方法和基于缓存模拟的方法。文中还给出了一个案例研究，用以展示该模型在体系结构设计空间探索场景（例如选择缓存容量、相联度等体系结构参数）中的实用价值。

---

## 126. Is AI Becoming an Expert Reasoner? The Evolution of Reasoning Efficiency

**arXiv ID:** 2612.35831 | [PDF](https://arxiv.org/pdf/2612.35831v1)

**作者:** Natalia Fischl-Lanzoni `[一作]` (Massachusetts Institute of Technology), Neil Thompson `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark` `Physics Related`

基于专业知识领域的研究文献——该类文献表明专家与新手的区别在于采取更少而非更多的必要步骤——本文考察了大型推理模型的词元效率是否随时间推移而提升，以及此类提升是否体现了类专家的推理特征。作者提出"最小人类推导"（即某一问题已发表的最简短人类解答）作为基准里程碑，并对2026年AIME与HMMT竞赛中的40道题目，在15个前沿模型上进行重复采样评估。研究发现，OpenAI系列模型（从o1到GPT-6-Astra）每个正确解答的平均词元数下降了8.5倍，Anthropic系列（从Opus 4.5到Fable 5.1）下降了4.8倍，且两个系列的准确率均有所提升；开源的DeepSeek系列下降幅度较小，该趋势在竞赛物理题上亦可复现。相对于人类专家解答的冗余长度，OpenAI以每季度22.3%–32.6%的速率递减，Anthropic为31.7%–45.4%。由于专有模型的推理轨迹不对外公开，作者转而考察开源模型以探究效率提升的来源，发现更大的模型搜索更少（与专业知识文献一致），而后训练压缩的是文字表述而非搜索过程，且这两种机制在DeepSeek的历代发布中均随时间共同发挥作用。本文讨论了当推理长度趋近于最短人类推导时，其对能力评估、词元经济性以及思维链可监控性的影响。

---

## 127. Extending the Liu-Layland Bound to Release Jitter

**arXiv ID:** 2612.35888 | [PDF](https://arxiv.org/pdf/2612.35888v1)

**作者:** Max A. Deppert `[一作]` (Kiel University), Nils Schiller `[通讯]` (Kiel University)

**关键词:** `Computational Complexity` `Optimization`

本文研究了在单个抢占式处理器上，具有隐式截止期和释放抖动的独立非周期任务的速度单调调度问题，其中每个任务由执行时间、周期以及以周期与执行时间之差为上界的释放抖动来刻画。作者证明，在存在释放抖动的情况下，任何仅依赖于总利用率的调度性界限都无法复现经典的 Liu-Layland 保证：对于任意固定的有理利用率界限 c > 0，即使最多只有一个任务具有非零抖动，判定调度性也是弱 NP 完全的；这与无抖动的情况形成对比——在无抖动情形下，总利用率不超过 ln 2 的所有任务集均可调度，且 NP 困难性仅在该阈值之上才出现。作为一个正面结果，本文表明最大抖动与周期之比 s = max_i J_i/T_i < 1 足以恢复 Liu-Layland 风格的界限：任意由 n 个任务组成、总利用率不超过 (1 − s)n(2^{1/n} − 1) 的任务集都保证可调度，且当 s = 0 时该界限恰好退化为经典界限。作者证明了该界限对每个 n ≥ 2 以及区间 [0, 1) 内的每个有理数 s 都是紧的。其核心技术思想是：用更短的有效周期来替代每个干扰任务的抖动，从而将问题归约为无抖动的情况。此外，本文还给出了一个线性的、基于单个任务的调度性条件，它使用各任务各自的抖动比率而非其最大值，表明一旦抖动比率已知，基于利用率的检验方法在存在释放抖动时仍然可用。

---

## 128. Peer Check: When a Second Model Beats Self-Assessed Confidence in Binary LLM Classifiers

**arXiv ID:** 2612.35918 | [PDF](https://arxiv.org/pdf/2612.35918v1)

**作者:** Melvin Smith Sam Bruce `[一作]` (Independent Researcher), Vignesh Balaji `[通讯]` (Independent Researcher)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了在二元分类任务中，独立的第二个模型何时能提供超越大语言模型分类器自身评估置信度的有用信息。所提出的方法"同伴检查"（Peer Check）通过第二个模型与答案的一致性程度对答案进行打分，既可以作为与作答模型自报置信度的简单五五平均，也可以作为作答模型自身特征拟合堆叠（stack）中的一个额外信号。在七个模型和六个开发基准上，作者发现收益大小关键取决于两个模型准确率之间的接近程度：当同伴模型的准确率差距在两个百分点以内时，五五平均比自报置信度提升0.057个AUROC点[0.032, 0.098]，但准确率差距每增加一个百分点，收益就减少约0.005；而且由于模型在约95%的样本上会重复给出相同答案，这一改进不能归因于第二次采样。三项预注册的留出测试呈现出更为细致的结果：固定的五五平均证实了同伴区间内相对自报置信度的收益（+0.054），但与"其优于最佳自我评估方法"的假设相矛盾（-0.024），表明简单的平均不足以对抗模型自身最强的信号；使用在其他数据集上冻结权重的堆叠则未达到显著性（+0.019，p=0.14）；然而，在每个数据集自身的标注样本上拟合堆叠则证实，一个接近的同伴能在作答模型自身堆叠的基础上额外增加0.033个AUROC点[0.014, 0.052]，相比之下，对作答模型本身多调用一次仅带来0.004的提升，且这一结果在仅有100个标注样本时依然成立（+0.034）。作者还报告，对答案进行显式判断相比简单的一致性判断并未带来可检测的收益，并最终得出结论：只要存在足够接近的同伴模型和少量标注样本，错误分布在不完全相同样本上的同伴模型就能捕捉到自我评估所遗漏的错误。

---

## 129. TAU-Guided Performance Engineering of Julia DMRG: GPU Performance Parity on NVIDIA and AMD, with Distributed-Memory MPI Improvements

**arXiv ID:** 2612.35904 | [PDF](https://arxiv.org/pdf/2612.35904v1)

**作者:** Nicholas Chaimov `[一作]` (ParaTools, Inc.), Sameer Shende `[通讯]` (ParaTools, Inc.)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Physics Related`

本研究面向基于Julia的科学计算所面临的整体应用性能分析难题——即时编译（JIT）、动态分派、任务运行时以及GPU编程模型都给性能剖析带来了复杂性。作者扩展了TAU性能分析系统以支持Julia，实现了手动与自动插桩、JIT感知的采样、GPU活动测量、BLAS拦截以及垃圾回收监控等功能，并将这些能力应用于一个基于ITensors.jl实现的、用于计算海森堡模型基态的密度矩阵重整化群（DMRG）方法。研究考察了两种互补的执行模式：在NVIDIA和AMD系统上进行单节点GPU运行，以及使用MPI进行分布式内存CPU运行。在GPU场景下，TAU识别出张量索引、内存分配、同步和稠密线性代数中存在的显著平台相关开销，揭示了CUDA与ROCm执行之间性能差异的来源，并指导了针对性的瓶颈优化。对于分布式内存运行，TAU提供了跨MPI进程的、统一的计算与通信行为视图。借助这一语言感知的性能测量工作流，作者使ROCm实现达到了与CUDA相当甚至更优的性能水平，表明此类性能剖析方法能够支持基于Julia的张量网络应用在异构高性能计算系统上的性能工程与可移植性。

---

## 130. Asterism: 3D Parallel Sparse Attention for Large-Scale Graph Transformers

**arXiv ID:** 2612.35924 | [PDF](https://arxiv.org/pdf/2612.35924v1)

**作者:** Cunyang Wei `[一作]` (University of Maryland), Abhinav Bhatele `[通讯]` (University of Maryland)

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Graph Neural Network` `Transformer` `Graph`

图变换器（GT）已成为一种很有前景的图神经网络方法，可用于从图数据中学习，它使节点能够直接关注其他节点，并在天气预报、分子与材料建模等领域取得了当前最优的结果。然而，在拥有数百万节点的图上进行全图 GT 训练会超单块 GPU 的显存容量和实际运行时间限制，而现有的分布式 GT 系统依赖次优的并行策略和内核，无法扩展到大规模 GPU 数量。为应对这些挑战，作者提出了 Asterism，这是一个可扩展至数十亿条边、数百万节点并能在上千块 GPU 上运行的库，它采用了定制的三维混合并行方法，开发了面向高度稀疏且节点度极不均衡图的融合图注意力内核，并引入了一个性能模型来预测任意规模下的最佳策略与配置。在 Perlmutter 系统上的评估表明，Asterism 的运行速度最高可达先前工作并行策略的 3.7 倍，强扩展性结果进一步证明了其并行效率。

---

## 131. DID for Secure AIS Messages and Data Delivery for Maritime Vessels

**arXiv ID:** 2612.35866 | [PDF](https://arxiv.org/pdf/2612.35866v1)

**作者:** Roshan Singh `[一作]` (Scurid ApS), Sushant Pandey `[通讯]` (Scurid ApS)

**关键词:** `Cryptography and Security` `Safty and Privacy`

GNSS与AIS报文易受欺骗、中间人和重放攻击，且目前船舶对其上报坐标缺乏问责机制，这意味着恶意或被劫持的船舶可以提供虚假位置信息并扰乱海上作业。现有方案如Galileo OSNMA虽能提供信号认证，但无法保证信号的来源；信号认证服务（SAS）通过验证信号确实源自Galileo卫星解决了这一问题，但其要求预先提供有时效限制的认证凭据方可开始验证，而如何在向海上船舶分发这些凭据的同时避免直接依赖Galileo GSC服务器（该依赖构成隐私风险）仍是一个尚未解决的难题。针对上述问题，作者提出一种基于AIS的数据分发系统，利用去中心化身份（DID）对AIS报文进行认证、提供重放保护并分发SAS认证凭据，该系统依托LEO星座进行数据传输，并在必要时回退至点对点数据共享。

---

## 132. Pace Your Tokens: Efficient Embodied Search in Open-world Indoor Scenes

**arXiv ID:** 2612.35894 | [PDF](https://arxiv.org/pdf/2612.35894v1)

**作者:** Maria Taktasheva `[一作]` (Simon Fraser University), Niloy J. Mitra `[通讯]` (University College London)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Robotic Intelligence` `Vision Language Model` `Agentic AI` `Multimodality` `Benchmark`

本文研究了智能体在未知室内环境中进行具身搜索的难题——智能体需在部分可观测且资源受限的条件下定位目标。作者提出 PacedNav,一种搜索智能体,它将自身的持久化场景记忆同时用作长期记忆以及通向视觉语言模型(VLM)的接口;VLM 在这一记忆的紧凑视图上进行推理,按需检索细节,将高层动作组合成计划,并由此掌控下一次何时再被调用,从而减少不必要的模型调用。在 GOAT-Bench 上对四种 VLM 的评测表明,PacedNav 以接近最低的 token 成本取得了最高的成功率;值得注意的是,当与成本低 20 倍的 VLM 搭配时,它仍优于此前在更昂贵模型上运行的零样本智能体。在 HM3D-OVON 基准上,PacedNav 在未见类别上超越了最强的已训练策略。作者据此得出结论:高效且有效的基于 VLM 的具身搜索不仅取决于语义推理能力,还取决于智能体如何表示并向模型呈现其积累的观测证据。

---

## 133. H-OPT: Drafting Beyond Verification for Expert Caching in MoE Inference

**arXiv ID:** 2612.35846 | [PDF](https://arxiv.org/pdf/2612.35846v1)

**作者:** Omar `[一作]` (Purdue University), Y. Charlie `[通讯]` (Purdue University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

混合专家（MoE）模型可通过将专家权重卸载至主机内存，在有限GPU显存下运行，但传输缺失专家常导致推理停滞，近期系统采用投机解码来预测并提前预取专家，以先于目标验证完成该步骤。针对此问题，Horizon-OPT（H-OPT）引入了一种机制：从草拟的续写中预测未来的专家访问，并将专家选择排名与预测的下次使用顺序相结合以指导淘汰，其核心思想是将草拟深度与验证深度解耦，使额外的草拟仅扩展专家访问预测范围而不增加目标验证开销。该系统通过一个可学习的路由预测器支持有限时域的下次使用淘汰策略，同时利用异步预测和预算化预取限制运行时开销。在vLLM中的实现表明，在涵盖两种MoE架构和两种GPU的全部12种设置下，H-OPT相比所评估的最快基线将平均每输出词元时间降低了3.3%–17.5%；具体而言，在A40上运行Qwen3.5时，将草拟长度从两个词元扩展至六个词元而仅验证两个词元，可使TPOT降低9.6%–13.6%。

---

## 134. ScorePlace: Physical-Feedback Score-Based Diffusion for Timing-Aware Chip Placement

**arXiv ID:** 2612.35839 | [PDF](https://arxiv.org/pdf/2612.35839v1)

**作者:** Ruogu Chen `[一作]` (University of Alberta), Jie Han `[通讯]` (University of Alberta)

**关键词:** `Machine Learning` `Generation` `Optimization` `Graph Neural Network` `Diffusion model` `Score-based Model` `Graph`

基于扩散模型的生成式布局器能够从电路图中学习布局解的分布，但现有方法依赖于依据紧凑度、线长等代理目标构建的离线合成数据集，而这些目标与布线后时序的相关性较弱。ScorePlace 通过直接从实测时序反馈中学习生成式布局分布、无需外部训练数据来解决这一问题：它自行生成候选布局，利用低成本的宏单元级特征来分配固定的全局布线后评估预算，并依据实测布线时序、线长和拥塞在帕累托支配关系与多样性两方面对候选布局进行加权，随后由一个基于分数的扩散模型从该反馈加权归档中学习。训练完成后，同一模型即可为未见过的电路生成宏单元布局，或在无需重新训练的情况下对现有布局器的输出进行优化。在六个留出的 ChiPBench 设计上，ScorePlace 在所有被评估方法中于四个设计上取得了最优的布线后最差负时序均值，并在五个设计上取得了最优的总负时序；在四个未见过的 ICCAD2015 电路上用于优化解析式布局结果时，该模型在这两项指标上均有所改善。

---

## 135. Chain-of-Thought Controllability Evaluations are Underelicited

**arXiv ID:** 2612.35873 | [PDF](https://arxiv.org/pdf/2612.35873v1)

**作者:** Sebastian Prasanna `[一作]` (Redwood Research), Jurgis Kemeklis `[通讯]` (Redwood Research)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

思维链（Chain-of-Thought，CoT）监控被提出作为一种监督强大AI模型的方法，但其可靠性取决于模型能否控制自身的思维链以规避监控。思维链可控性通过测试模型能否遵循对其推理形式施加的约束（例如仅使用小写字母书写）来衡量。作者发现，当前的评估方法大幅低估了这种能力：在所测试的八个推理模型中，有七个模型在使用GEPA提示优化与少样本提示中效果更好的那一种之后，其在被优化所针对约束上的可控性显著提升（例如Kimi K3从5%提升至46%），并且对其中四个模型而言，其在留出约束上的可控性也有所提升。为进一步激发潜在的可控性，作者提出了参数受限微调（Parameter-Constrained Finetuning，PCFT），该方法仅训练一小部分LoRA参数，以限制训练所能教授的内容，从而使性能提升更可能反映对既有能力的激发而非新学习；仅训练1,000个随机选取的参数，就能使gpt-oss-20b的留出可控性从1%提升至39%，使gpt-oss-120b从4%提升至31%。被激发的可控性会降低可监控性：当gpt-oss-120b被指示在GPQA上隐藏其对提示的使用时，PCFT使思维链监控器的检测率从82%降至50%，而优化后的提示使其降至71%。由于开发者通过衡量思维链可控性来判断思维链监控的稳健性，无法激发该能力的评估将高估其可靠性，因此作者建议开发者应用并报告针对思维链可控性及其他安全相关能力的激发流程。

---

## 136. Testing Hyperbolic Metrics Optimally

**arXiv ID:** 2612.35889 | [PDF](https://arxiv.org/pdf/2612.35889v1)

**作者:** Benedikt Kolbe `[一作]` (University of Bonn), Sukanya Pandey `[通讯]` (Durham University)

**关键词:** `Discrete Mathematics` `Optimization` `Computational Efficiency` `Graph`

本文研究了判定一个有限度量空间是否为 Gromov 双曲的性质测试问题，具体而言，考察需要多少次距离查询才能区分"接近树状"的度量与"远离树状"的度量，其中"远离"程度由必须改变的距离所占比例来度量。在零阈值情形（即目标为树度量）下，作者给出了一个超度量测试器，在 O(ε^{-1}) 个点上用 O(ε^{-4/3}) 次查询即可完成任务；对于 n 个点上的严格树度量，他们实现了 O(ε^{-4/3} + √n ε^{-3/4}) 次查询，采样点数为 O(min{n, √(n/ε)})，其中样本下界已被证明即使对自适应测试器也是紧的，而查询下界在 n ≥ 1/ε 时对非自适应测试器是紧的。对于 n < 1/ε 的情形，非自适应查询复杂度为 Θ(min{n², (n/ε)^{2/3}})，且相应下界允许双侧误差。对于正的阈值 τ，作者揭示了根本性的局限：当 ε = 1/30 时，任何针对精确阈值的单侧测试器即使采用自适应策略也需要 Ω(n^{1/3}) 次查询；而当松弛因子低于 3/2 时，即使双侧测试器也需要关于 1/ε 的超多项式多次查询。作者针对正阈值提出了两个测试器——一个子空间测试器，它查询样本中的所有距离，能够以 O(ε^{-2}) 次查询区分双曲度至多为 τ 的度量与那些与任何双曲度至多为 9τ 的度量相距 ε 以上的度量；另一个稀疏测试器以 O(ε^{-4/3}) 次查询实现 30 的松弛因子——两者均使用 O(ε^{-1}) 个点，并以任意高的常数概率成功，且其查询指数分别被证明在"查询样本中所有距离的测试器"以及"非自适应测试器"这两类中是最优的。

---

## 137. Improving Both Active and New Shopping Mission Engagement with Lightweight Interest Modeling

**arXiv ID:** 2612.35836 | [PDF](https://arxiv.org/pdf/2612.35836v1)

**作者:** Hao Xu `[一作]` (Etsy Inc.), Kailin Weng `[通讯]` (Etsy Inc.)

**关键词:** `Information Retrieval` `Recommendation System` `Computational Efficiency` `Representation Learning` `Sequential`

本文研究了在电商平台上同时提升主动购物任务参与度与激发新型购物兴趣这一难题，指出尽管复杂的序列排序架构能够对买家兴趣的演变进行建模，但其服务成本与延迟开销会制约其大规模部署。作者提出了MINT（基于时序注意力的任务感知兴趣网络），这是一种构建于深度兴趣网络（DIN）计算高效性之上的轻量级方法，为双任务建模引入了四个要素：用于捕捉多样化用户兴趣的分类体系级多头兴趣表征、通过近期性嵌入实现的时间感知兴趣演化、作用于异构用户行为历史的并行兴趣塔，以及带门控的主动任务与新任务参与机制。通过离线与在线实验以及后续的生产环境部署，MINT在保持与采用最近N次交互嵌入的宽深（wide&deep）基线网络相当的服务延迟与成本的同时，提升了主动任务与新任务的参与指标，为希望在兼顾服务效率的前提下提升多任务参与度的电商平台提供了实践指导。

---

## 138. BRIDGE: Brain Regional Identity-Guided Expert Routing for Adaptive Graph Learning with Large Language Models

**arXiv ID:** 2612.35823 | [PDF](https://arxiv.org/pdf/2612.35823v1)

**作者:** Mujie Liu `[一作]` (La Trobe University), Feng Xia `[通讯]` (RMIT University)

**关键词:** `Artificial Intelligence` `Classification` `Representation Learning` `Explainability and Interpretability` `Graph Neural Network` `Large Language Model` `Mixture of Experts` `Graph` `Biomedical Data` `Diffusion Tensor Imaging`

脑图学习方法通过建模脑区之间的交互关系来研究精神疾病，但现有方法在选择关系归纳偏置时往往将脑区视为同质节点，忽视其各异的结构性身份，而当前的专家混合路由策略也主要由特征驱动，缺乏生物学基础的理论指导。针对这些局限，作者提出了BRIDGE——一个大语言模型增强的框架，用于脑图学习中的身份引导专家路由。BRIDGE将个体化的脑图转换为紧凑的结构化词元，以捕捉拓扑感知的脑区角色，并引入大语言模型作为离线语义先验生成器，整合结构证据、领域知识与异常连接模式，从而引导自适应的专家选择与图表征学习，使异质性脑区能够选择互补的局部、全局及多尺度图处理机制。在ABIDE和ADHD-200数据集上的实验表明，BRIDGE在所评估的基线方法中取得了最高的平均准确率、AUC和精确率，AUC得分分别为70.82%和65.82%。额外的对照实验验证了结构身份与语义引导专家选择的有效性，网络层面的路由分析则刻画了模型推导出的处理偏好，为理解异质性脑连接模式提供了探索性洞见。

---

## 139. Equilibrium of Thoughts: Reasoning as Iterative Stabilization Under Adversarial Probing

**arXiv ID:** 2612.35826 | [PDF](https://arxiv.org/pdf/2612.35826v1)

**作者:** Ning Liu `[一作]` `[通讯]`, Ning Liu

**关键词:** `Machine Learning` `Computational Efficiency` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Agentic AI` `Text` `Benchmark`

现有的推理框架（如思维链和思维树）属于建构式方法，逐步构建答案，这意味着单个早期错误会不断级联放大且很少被察觉。作者提出平衡思维（Equilibrium of Thoughts, EoT），将推理重新定义为对抗性探测下的迭代稳定过程：先生成一个答案，攻击其最有力的反驳点，若攻击成立则修正答案，如此反复直至批评者让步，最终被接受的答案被视为一种推理均衡，其动机源自不动点理论、论辩理论与博弈论视角。核心发现涉及对抗者的选择：在保持推理器不变、仅改变批评者的条件下，强大的跨模型批评者带来最大收益，可为32B模型在AIME上提升20分，使批评者能力得以替代推理者能力；而同族批评者的帮助较小；在两个准确率相当的批评者中，其错误与推理器错误重叠更少的一方更为有益。这一仅依赖提示词的方法在数学、科学、代码和多跳问答等任务上均有提升，包括在多智能体辩论反而降低准确率基准上的提升；当使用自我批评时，其效果与辩论在统计上无显著差异，而token成本仅约为其60%。EoT是对初始化器的封装而非替代：当与思维树结合并使用相同批评者时，其在AIME-2024上达到93.3分，而单独使用思维树为86.7分，代价是树搜索开销，这表明对抗性批评能够补充建构式推理，且初始化器越强，EoT所能达到的水平越高。

---

## 140. Constant-factor Maximin Share Allocations over Subadditive Valuations

**arXiv ID:** 2612.35816 | [PDF](https://arxiv.org/pdf/2612.35816v1)

**作者:** Rian Neogi `[一作]` (University of Waterloo), Chaitanya Swamy `[通讯]` (University of Waterloo)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了一个开放性问题：当参与者对不可分割物品具有次可加估值时，常数近似最大最小份额（MMS）分配是否存在——此前仅在可加估值、次模估值和XOS估值的情形下已知此类分配的存在性。作者给出了肯定回答，证明了对于次可加估值，9-近似MMS分配总是存在，并进一步给出了一个多项式时间算法：在可通过需求预言机访问估值的前提下，该算法可计算出271-近似MMS分配。其方法涉及构造两种不同的分配：一种基于镜像出价（由MacRury等人于SODA 2027提出），另一种则采用受Ghodsi等人（EC 2018）针对XOS估值所启发的局部搜索方法。这两种构造的关键性质在于，每位参与者在其中至少一种分配里获得其MMS的一个常数比例；进而通过援引Feige的结果（EC 2026），即可推出存在一个单一分配，使每位参与者都获得其MMS的常数比例。

---

## 141. Diversify and Translate: On Synthetic Data Generation for Low-Resource Languages

**arXiv ID:** 2612.35812 | [PDF](https://arxiv.org/pdf/2612.35812v1)

**作者:** Sukannya Purkayastha `[一作]` (University of Würzburg), Goran Glavaŝ `[通讯]` (University of Würzburg)

**关键词:** `Computation and Language` `Data Synthesis` `Data-Centric Learning` `Classification` `Generation` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Sequential` `Benchmark`

多语言大语言模型已将语言技术扩展到数百种语言，但其效果在很大程度上取决于语言特定和任务特定训练数据的可获得性。为缓解低资源语言的训练数据不均衡问题，近期工作利用前沿多语言大语言模型作为教师来生成合成数据，以微调更小的学生模型，但已有研究的考察范围仅限于高资源目标语言和序列级任务。本文提出了用于多语言合成数据生成的新颖策略，将基于多样性的实例筛选与基于翻译的跨语言迁移相结合，并在广泛的测试集上进行了评估，涵盖序列分类与词元分类任务、自回归与双向学生模型，以及17种类型学上多样的语言（其中包括真正的低资源语言）。基于多样性的筛选方法使学生在最低资源语言上的序列分类性能提升了最多15.9个百分点，接近其使用真实标注训练数据时的表现；而将经过多样性筛选的英语实例机器翻译为目标语言，可再带来最多5个百分点的额外增益，二者结合的流程几乎可以媲美真实数据的表现。此外，作者发现，少样本合成（在生成时提供上下文示例）虽能提升域内性能，但与仅基于任务描述的零样本合成相比，它会使域外泛化性能显著下降，最多降低17个百分点。

---

## 142. Finite quasigroup isomorphism in $n^{O((\log n)^{1-\varepsilon})}$ time

**arXiv ID:** 2612.35992 | [PDF](https://arxiv.org/pdf/2612.35992v1)

**作者:** Minyu Chen `[一作]` (Shenzhen Technology University), Guoqiang Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computational Complexity` `Computational Efficiency` `Optimization`

本文研究如下问题：给定两个阶为 n 的拟群（以其乘法表给出），判定它们是否同构，若同构则计算完整的同构陪集。作者给出了一个确定性算法，对某个绝对常数 ε > 0 可在 2^{O((log n)^{2-ε})} 时间内运行，改进了 Miller 生成元搜索的 n^{log₂ n + O(1)} 界。当两个拟群同构时，算法返回一个同构映射以及源拟群自同构群的生成元；否则返回一个可在同样时间界内验证的非同构证书。该结果可推广到以 Cayley 表给出的群，以及拉丁方的同位（isotopy）与主类等价。其关键机制利用了子拟群 S 在左、右平移下的轨道结构：当添加一个或两个轨道时增长很小时，算法利用轨道乘积之间的关联关系来缩小搜索范围或在短字上定义加法，随后通过最小化一个熵泛函，为一大类轨道获得线性坐标。将这些坐标映射提升到完整乘法表，需要在阿贝尔层段上求解上循环（cocycle）方程，并在非阿贝尔单因子层上施加配对一致性条件；每个保留下来的 r 维空间都保证已知子拟群的规模至少增长 2^{r/2} 倍，从而沿任一搜索路径的各维数之和至多为 2 log₂ n。

---

## 143. A Semi-Free-Start Collision for 42-Round SHA-256

**arXiv ID:** 2612.35824 | [PDF](https://arxiv.org/pdf/2612.35824v1)

**作者:** Jeremy Benisek `[一作]` `[通讯]` (Don't Panic Business Technologies), Jeremy Benisek (Don't Panic Business Technologies)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本工作给出了针对未经修改的 FIPS 180-4 SHA-256 压缩函数（削减至前 42 轮）的一个具体的半自由起始（semi-free-start, SFS）碰撞，推进了此前由 Mendel、Nad 和 Schlaffer（EUROCRYPT 2013）达到的 38 轮、Li、Liu 和 Wang（EUROCRYPT 2024）达到的 39 轮，以及 AIMind（2026 年 12 月 16 日）达到的 40 轮的最佳结果。该碰撞实例由一个可自由选择的 256 比特链接值，以及两个不同的 512 比特消息分组构成，二者在 42 轮压缩函数下的输出一致（包含 Davies-Meyer 前馈加法）。这两个消息分组在消息字 0 至 4 上保持一致，在 W[13] 中引入单比特的模差分，并在 W[27] 中引入一个后期相互抵消的扰动，同时在 14 个安静的末尾调度字 W[28..41] 上保持相等，从而确保内部状态从第 28 轮到第 42 轮保持一致，仅在第 43 轮出现分歧。该实例是在一块 NVIDIA GeForce RTX 3070 上经 335.8 秒 GPU 搜索时间发现的（评估了 9.43 × 10^11 个原始候选值，速率为每秒 2.81 × 10^9 个），不过作者指出这是发现单个碰撞对的时间，而非一般性的攻击复杂度界。该结果严格适用于削减轮数的压缩函数且链接值可自由选择的情形；完整的 64 轮 SHA-256 仍保有 22 轮的安全余量，未受影响。另有一篇相关论文描述了一个独立的 41 轮碰撞实例。

---

## 144. SelfBlock: Self-Block Diffusion for Sequence Modeling

**arXiv ID:** 2612.36030 | [PDF](https://arxiv.org/pdf/2612.36030v1)

**作者:** Jiuxiang Gu `[一作]` (Adobe Research), Jason Kuen `[通讯]` (Adobe Research)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Text` `Sequential`

本文提出了 SelfBlock，一种用于序列建模的块扩散方法，旨在解决生成过程中如何让含噪块以干净前缀为条件这一难题。现有的块扩散语言模型通常采用双流训练，并在每一层缓存历史键值（KV），而 SelfBlock 则为近邻历史与远距离历史分别使用不同的 KV 来源：一个块内局部上下文编码器在每个块内独立地处理未被掩码的 token，为已完成块及其前一个块提供 KV；与此同时，去噪器写入最后一层的 KV，供所有读取层在关注远距离块时共享，从而使这些远距离状态能够携带产生它们的块之前的上下文信息。在训练阶段，干净视图与含噪视图都会经过同一骨干网络，而将干净注意力限制在各块内部可减少查询—键对的数量；去噪器在训练时写入来自随机掩码参考文本的远距离 KV，而在生成时则复用每个采样块最终揭示前刚计算出的 KV。作者给出了理论分析，表明在查询、掩码及其他 KV 固定的情况下，某个注意力头对替换远距离干净 KV 的响应上界随 KV 差异以及分配在远距离 token 上的注意力质量而增长。在实验方面，在紧张的缓存预算下，SelfBlock 能保留更多历史并取得更低的留出集去噪损失，优于 BD3LM；不过在最大缓存预算下 BD3LM 表现更优，这表明 SelfBlock 的优势在缓存受限的场景中最为明显，并且它可能使块扩散在缓存容量限制了模型可保留先验文本量的长上下文应用中更具实用性。

---

## 145. One Free Knob: Sampling Temperature as an Untested Axis in Speech Deepfake Detection

**arXiv ID:** 2612.35993 | [PDF](https://arxiv.org/pdf/2612.35993v1)

**作者:** Surya Subramani `[一作]` (University of Michigan), Hafiz Malik `[通讯]` (University of Michigan)

**关键词:** `Sound` `Classification` `Anomaly Detection` `Data-Centric Learning` `Hyperparameter Search` `Flow-based Model` `Audio` `Benchmark`

本文研究了零样本语音合成系统中采样温度这一尚未被充分探索的因素，及其对语音深度伪造检测性能的影响。作者构建了GenVariSpoof数据集，该数据集包含178,495条伪造音频和34,502条真实音频，由四个家族中的十个零样本语音克隆系统生成，涵盖三种真实音频来源以及每个系统八种温度设置，并在不同温度间共享随机种子以实现受控比较。他们发现，温度变化产生的是性质上不同的伪影，而不仅仅是细微纹理的改变：在低温度下，流匹配系统会将噪声提示转化为平稳的持续音，并使克隆语音偏离目标说话人；而较高温度则会将真实场景提示中的更多信道特征带入自回归输出中。在对四种已发表的检测器进行端到端评估时，作者报告称，在可听的E2-TTS语音上，等错误率从默认温度下的12.2%至25.5%急剧上升至温度0.01时的62.1%至88.4%，表明极端温度设置会严重削弱检测性能。此外，在某一说话人的伪造音频上训练的 detector head 在迁移到该说话人的真实场景深度伪造音频时，于较低温度下训练的效果更差：在温度0.3下训练时等错误率为13.5%，而在混合所有温度训练时仅为9.6%，这表明跨温度设置的训练多样性有助于提升泛化能力。

---

## 146. Efficient Prover-Estimator Debate

**arXiv ID:** 2612.35987 | [PDF](https://arxiv.org/pdf/2612.35987v1)

**作者:** Max Springer `[一作]` (Princeton University), Ernest van Wijland `[通讯]` (Université Paris Cité)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency`

本文研究了在证明者-估计者辩论协议中构造高效估计器的问题：现有的可靠性保证仅通过需要不可获取的参考答案的更新过程来确立估计器的存在性，且其电路规模界关于分支宽度呈指数级。作者在分别的语义假设与计算假设下给出了一个可执行的构造：当某个分解无法以有利于证明者申诉的方向改变其父节点的含义时，该构造即归约为在有利于估计者的门输出类上的近似线性优化。他们的随机化编译器使用对一个固定证明者的可重置访问以及模拟的辩论分数，从不使用隐藏的参考答案，并返回一个确定性的可靠应答，其构造与求值代价均为多项式级，且所报告的支撑集在宽度为 w 时最多包含 w+2 个结果。二进制编码的加权阈值可实现所需的优化。反之，作者表明，若没有该语义限制，则针对某一承诺实例类的统一编译器将能为每一个多项式时间可验证的全搜索关系给出随机多项式时间算法——即便在仅有投影门或常数门、且估计器零分很小的情形下也是如此——这说明仅有高效的局部优化并不足以使估计器的构造变得可行。

---

## 147. Prompting Strategies and Confidence Filtering in Agentic LLM Vulnerability Detection: An Empirical Study

**arXiv ID:** 2612.35982 | [PDF](https://arxiv.org/pdf/2612.35982v1)

**作者:** Michele Lizzit `[一作]` (University of Udine), Vincenzo Riccio `[通讯]` (University of Udine)

**关键词:** `Software Engineering` `Anomaly Detection` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

大语言模型（LLM）智能体在漏洞检测中的应用日益广泛，通常会采用置信度过滤器以及非中性提示策略，如专家角色设定、假设注入或"针尖式"引导，但这些策略对检测性能与成本的影响尚未得到系统评估。本文基于一套固定的智能体化漏洞扫描器开展对照研究，系统地变换调查用LLM的提示方式以及置信度在筛选检测结果中的使用方式，分别单独及组合地测试三种非中性提示策略（专家角色设定、假设注入和针尖式引导），并搭配两种置信度过滤机制。在两个开源权重LLM上、针对EyeballVul中包含已确认远程代码执行CVE的11个真实Python代码仓库进行评估，并在VulnGym上进行复现，结果表明非中性提示仅能带来有限的、依赖具体模型的F1分数提升，同时增加了成本，其中假设注入是最具潜力的组成部分。一个关键发现是，在所有测试场景中，使用具体可利用性证据清单来过滤报告始终优于依据模型自报置信度进行过滤，其ROC-AUC达到0.68至0.70，而后者仅为0.47至0.54。作者据此得出结论：激进的漏洞检测提示词应被视为需要测试的配置项，而非盲目照搬的模板；置信度应建立在明确的利用证据之上，而非模型的自我报告。

---

## 148. Skill Modulates Coaching Language in Embodied Motor Learning

**arXiv ID:** 2612.35977 | [PDF](https://arxiv.org/pdf/2612.35977v1)

**作者:** Mariah Schrum `[一作]` (Toyota Research Institute), Tiffany Chen `[通讯]` (Toyota Research Institute)

**关键词:** `Artificial Intelligence` `Text`

本研究探讨了在实时具身运动学习情境中，指导语言如何随学习者技能水平的变化而变化，这一领域此前缺乏定量证据。研究者收集了一个自然数据集，记录了一名专家教练在高绩效驾驶模拟环境中向不同技能水平学员提供口头指导的过程，并运用语言学及交互分析指标对数据进行了分析。研究结果表明，随着技能的提升，指导语言从具体的 instructional 反馈逐渐转向评价性和情感性语言；此外，尽管反馈总量有所减少，但语言的多样性却有所增加，表明沟通趋向于更加密集和富有表现力。这些结果为理解人类教练如何根据学习者技能水平调节语言提供了实证基础，并为自适应、个性化人工智能指导系统的设计提供了参考。

---

## 149. ModelOS: Elevating Large Models to First-Class OS Abstractions

**arXiv ID:** 2612.35986 | [PDF](https://arxiv.org/pdf/2612.35986v1)

**作者:** Yusheng Zheng `[一作]` (University of California, Santa Cruz), Andi Quinn `[通讯]` (University of California, Santa Cruz)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

运行大模型服务的专用GPU主机面临诸多挑战，包括来自Linux及厂商GPU软件栈的高延迟、GPU显存占用居高不下、冷启动与模型切换耗时数十秒，以及模型无法突破单卡显存容量进行共享。这些开销源于通用操作系统的抽象设计——它将模型语义置于用户态框架中，而将硬件控制权交给"盲目"的内核和专有GPU运行时，从而割裂了二者。为解决这一问题，作者提出了ModelOS，一个独立的Rust操作系统，它用一等的模型抽象取代了传统进程与静态计算图，这些抽象包括模型镜像（Model Images）、模型实例（Model Instances）、类型化的模型对象（Model Objects）、步骤（Steps）以及可重定位规范程序（Relocatable Canonical Programs），在可复用的ring 0内核态基底中将工作负载语义与对GPU及I/O的直接掌控统一起来。ModelOS可将可重定位规范程序转化为毫秒级的模型上下文切换，并将调度与分层策略收敛为可插拔的无状态Step策略。在与运行相同27B模型镜像的Linux推理引擎的对比中，ModelOS在短请求上实现2.4倍加速，在零中断的超额认购稀疏专家解码场景下实现1.75倍加速，上下文容量扩展3.05倍，冷启动加速最高达73.4倍，驻留唤醒周期加速12.5倍，并将超额认购六模型服务的目标达成率提升2.8至4.5倍。

---

## 150. Friction Compensation for Improved Sensorless Force Estimation in dVRK-Si

**arXiv ID:** 2612.35981 | [PDF](https://arxiv.org/pdf/2612.35981v1)

**作者:** Hao Yang `[一作]` (Vanderbilt University), Jie Ying Wu `[通讯]` (Vanderbilt University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Time Series` `Biomedical Data`

机器人辅助微创手术可从精确的工具—组织力信息中获益，用于更安全地操作、触觉反馈以及组织定量评估，但在手术器械上加装末端力传感器仍然十分困难；而无传感器力估计方法（即依据机器人运动与测得的关节力矩推断交互力）在将从第一代达芬奇研究平台（dVRK）数据训练得到的基于学习的方法应用于 dVRK-Si 时，性能会显著下降。为解决这一问题，本文提出了一种扭矩空间摩擦补偿与残差滤波流程：利用准静态激励数据辨识关节摩擦，训练经摩擦分离的自由空间扭矩模型，采用与速度相关的缩放进行摩擦补偿，随后使用与运动相关的平滑死区结合指数滑动平均对剩余残差进行滤波。在低速接触数据集上，摩擦补偿将力幅值的均方根误差（RMSE）从 5.81 N 降至 1.30 N；在快/慢混合遥操作数据集上，该方法将 RMSE 从 2.36 N 降至 1.22 N，并将自由空间运动期间的虚假力估计比例从 67% 降至 11%；在硅胶仿体触诊实验中，该方法将平均接触力幅值 RMSE 从 6.65 N 降至 1.46 N，并给出与力/扭矩传感器参考值更为一致的组织刚度估计。这些结果表明，摩擦补偿与因果残差滤波相结合能够提升 dVRK-Si 上的无传感器力估计性能，并可实现组织特性表征。

---

## 151. Scaling by Structure: The Champion Solution to the 2026 BEHAVIOR Challenge

**arXiv ID:** 2612.35965 | [PDF](https://arxiv.org/pdf/2612.35965v1)

**作者:** Huawei Noah EAI Team `[一作]` `[通讯]` (Huawei Noah), Huawei Noah EAI Team (Huawei Noah)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Meta Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Video` `Multimodality` `Benchmark`

本文研究了具身智能能否通过符号化与程序化结构的构建与完善实现规模化，而非依赖当前主流的扩大训练数据、模型规模与计算量的扩展范式。作者针对 BEHAVIOR-1K 挑战提出的解决方案采用了层级化物理递归自我改进（HiPhys-RSI）机制：由一个参数冻结的视觉-语言模型主干引导智能体，利用经典感知、规划与控制方法搭建机器人流水线，随后基于执行反馈与视频观察迭代诊断失败原因并修正自身代码，随时间推移不断积累可复用的流程、工具、约束与条件行为。在推理阶段，系统通过路由机制在已积累的流程与视觉-语言-动作（VLA）策略之间进行选择。作者将该系统与多个端到端训练的 VLA 模型在任务性能、泛化能力以及反馈驱动的改进等方面进行了对比，并进一步探索了流水线生成的轨迹能否用于微调 VLA，以检验可执行程序式的自我修正能否支持学习到的策略得到提升。

---

## 152. Benchmarking Data-Driven Models for Feedback Control of a Soft Fabric-Based Pneumatic Elbow Actuator

**arXiv ID:** 2612.35951 | [PDF](https://arxiv.org/pdf/2612.35951v1)

**作者:** Mehrnoosh Ayazi `[一作]` (University of California, Riverside), Konstantinos Karydis `[通讯]` (University of California, Riverside)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Ordinary Differential Equation` `Time Series` `Sequential` `Benchmark`

软体气动驱动器在可穿戴辅助装置中具有应用前景，但其非线性动力学和迟滞特性使基于模型的控制变得复杂；尽管数据驱动模型可作为解析模型的实用替代方案，但仅凭预测精度并不能反映模型对反馈控制的支撑能力。本工作在一套配备六个织物基气动驱动器的婴幼儿尺度肘部测试平台上，比较了带外生输入的自回归模型（ARX）与基于 Koopman 算子的模型，二者分别嵌入线性二次积分（LQI）控制器和模型预测积分（MPCI）控制器，并以比例-积分-微分（PID）控制作为基线；所有控制器均按统一的闭环性能指标进行整定，并在设定点调节、扰动抑制和阶跃跟踪三类实验中予以评估。在上升时间和超调量相当的情况下，基于模型的控制器在设定点调节中的均方根压力比 PID 低最多 25%，在阶跃跟踪中低 7%–15%，这与其代价函数对控制 effort 的惩罚相一致。然而，PID 在多数跟踪步中能达到并保持在目标 ±1.5° 以内（52.8%，而基于模型的控制器为 32.8%–41.1%），且没有任何基于模型的控制器在扰动恢复上快于 PID，其中 MPCI 的调节时间约为其三到四倍。尽管 ARX 模型在七步预测区间内的预测精度优于 Koopman 模型，但两种模型均未在所有测试中表现最佳，其相对性能取决于所采用的控制形式。

---

## 153. Constructive Generation of Technology-Mapped Area--Delay Pareto Fronts for Prefix Adders

**arXiv ID:** 2612.35947 | [PDF](https://arxiv.org/pdf/2612.35947v1)

**作者:** Sergei Alexeevich Romanov `[一作]` (Intelligent Devices Institute, Saint Petersburg Electrotechnical University), Dmitrii Kaplun `[通讯]` (Intelligent Devices Institute, Saint Petersburg Electrotechnical University)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency`

在延迟约束下选择最小面积的前缀加法器，传统做法是从少数几种经典拓扑中挑选，或借助设计空间探索（DSE）方法（如 PrefixGPT）来求解；这类方法虽能比任何固定拓扑更好地覆盖面积—延迟权衡，但需要数小时的训练，且难以在不同位宽、工艺库或综合流程之间迁移。本文表明，逐位宽的搜索瓶颈可以通过构造式生成来消除：对最先进的 DSE 所发现的高质量设计进行挖掘，可揭示出反复出现的拓扑模式，进而推导出解析式的生成器族，在数秒内即可生成跨位宽的映射后面积—延迟权衡前沿。通过一条可复现的流程在两个工艺库（ASAP7、Nangate45）和多种综合流程上进行评估，构造式前沿优于所有已知的前缀构造方法，并在覆盖度上与搜索生成的前沿保持竞争力。此外，它们可以扩展到更大的位宽，而无需逐位宽搜索或重新训练。

---

## 154. A Privacy Washing Evaluation Framework

**arXiv ID:** 2612.35929 | [PDF](https://arxiv.org/pdf/2612.35929v1)

**作者:** Ana-Maria Cretu `[一作]` (CISPA Helmholtz Center for Information Security), Rui-Jie Yew `[通讯]` (Brown University)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文研究了"隐私洗白"（privacy washing）现象，即组织声称已采取措施保护隐私，却回避那些在措施实施后仍然存在的潜在危害，或是由这些措施本身所引入的危害。作者提出了一套方法论，旨在帮助数据保护官、监管者、研究者和记者识别隐私洗白行为，并通过真实案例对该方法进行了说明。

---

## 155. GhostMatch: Validation-Free Online Batch Selection for LLM Training via Submodular Gradient Matching

**arXiv ID:** 2612.35943 | [PDF](https://arxiv.org/pdf/2612.35943v1)

**作者:** Reza Vafaee `[一作]` (Boston College), Usman A. Khan `[通讯]` (Boston College)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文提出了GhostMatch，一种无需验证集的在线批次选择方法，其核心思想是用一个更小的、信息量加权的子集替代候选批次，同时保持完整批次的梯度几何结构，从而降低大语言模型的训练成本。该选择问题被建模为梯度空间中的设施选址问题，由此得到一个单调次模目标函数，因而可通过贪心选择获得经典的(1−1/e)近似保证；作者还给出了非凸收敛性分析，将子集选择带来的优化误差与其梯度表示误差联系起来。为在不显式存储逐样本梯度的情况下计算设施选址选择所需的精确成对梯度几何信息，该方法采用了幽灵内积（ghost inner products）技术。在涵盖1.1B至8B参数的四种大语言模型微调配置上，GhostMatch在使用零留出数据、且仅训练候选批次一半样本的情况下，仍与依赖验证集引导的方法保持竞争力，其中包括在Mistral-7B上超越验证集引导的OPUS基线（F1为0.609对0.572）。一项受控消融实验进一步表明，精确的梯度几何结构始终优于近似替代方案。

---

## 156. Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections

**arXiv ID:** 2612.36000 | [PDF](https://arxiv.org/pdf/2612.36000v1)

**作者:** Natalie Abreu `[一作]` (FAIR at Meta), Shashank Rajput `[通讯]` (FAIR at Meta)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

近期提出的诸如超连接（Hyper-Connections）、注意力残差（Attention Residuals）和门控残差（Gated Residuals）等方法，通过扩展 Transformer 的残差流、增加额外容量或提供对更早层的显式访问，提升了模型质量，但它们也带来了随所增容量而增长的显存、显存带宽或计算开销，而要将这类开销压低往往需要大量的内核与基础设施工程投入。本文在统一的实验设置下对 mHC、Block AttnRes 和门控残差进行了比较，将模型规模从 3 亿参数扩展至 60 亿参数，并讨论了各种方法在实际应用中的权衡取舍。作者还提出了嵌入跳跃连接（Embedding Skip Connections，ESC）——一种轻量级技术，它通过每层单个可学习标量将归一化后的词元嵌入添加到每一层，其动机源于上述各篇原始论文中的一个共同观察：这些方法所学到的连接大量利用了词元嵌入或早期层的输出。ESC 只需几行代码即可实现，引入的开销可忽略不计；单独使用时，它在训练浮点运算量减少约 11% 的情况下即可达到与基线相当的性能。此外，ESC 还能让残差流扩展以更低计算成本达到相同质量：采用 ESC 的双流 mHC 与采用 ESC 的四流 mHC 相比，步时开销约为其一半，显存开销减少 40%；该方法同样可与门控残差和注意力残差组合使用。

---

## 157. The Dropout: Inequalities in the Preferential Attachment Model with Minority Exit Bias

**arXiv ID:** 2612.35985 | [PDF](https://arxiv.org/pdf/2612.35985v1)

**作者:** Kashish Jaswani `[一作]` (Indian Institute of Science Education and Research), Barbara Keller `[通讯]` (Aalto University)

**关键词:** `Social and Information Networks` `Graph`

本文研究了有偏流失（即弱势群体在学术界或高收入职业等社会场景中不成比例地退出）如何加剧网络中少数群体的边缘化，这一现象相较于进入壁垒、群体规模不平等、同质性和优先连接等机制受到的关注更少。作者将双群体（少数—多数）优先连接模型加以扩展，纳入基于群体的节点移除机制，并从解析上推导出该扩展模型下的幂律指数。仿真结果表明，经历不成比例更高节点移除的群体，其度分布将失去幂律性质，而另一群体仍保持幂律性质。在剩余节点中，有偏移除被证明会扩大多数群体与少数群体之间的度差距，同时降低被不成比例移除节点所属群体的组内不平等程度。核心发现是，仅凭有偏流失本身，即便不存在群体特定的连边形成机制，也会在群体之间造成度差异；这提醒我们，在将此类差距完全归因于同质性等连边形成机制时，必须考虑流失因素。

---

## 158. Borrow Calculus: a Sound Type System for Fine-grained Borrow Checking

**arXiv ID:** 2612.35978 | [PDF](https://arxiv.org/pdf/2612.35978v1)

**作者:** Son Ho `[一作]` (Google), Aymeric Fromherz `[通讯]` (Inria)

**关键词:** `Programming Languages`

为了解决当前借用检查器在处理复杂借用模式方面的局限性，以及高级语言特性之间交互所导致的不可靠性问题，本文提出了一种新颖的基于所有权的类型系统，旨在扩展类 Rust 语言借用检查的表达能力。该方法通过分离当前类型与承诺类型来推广可变借用，并支持诸如将借用（loan）作为一等类型等概念，适用于一种受 Rust 启发的语言，该语言包含类型多态、函数指针、递归数据类型以及自引用类型。作者使用 Lean 证明助手，针对一个低层的基于堆的语义形式化地证明了该系统的可靠性。他们为 Rust 实现了一个原型借用检查器，并通过实验表明该系统能够支持 rustc 借用检查测试集的绝大部分内容，从而为未来的语言扩展奠定了基础。

---

## 159. MusicMorpher: Music Morphing via Style Tokens

**arXiv ID:** 2612.35949 | [PDF](https://arxiv.org/pdf/2612.35949v1)

**作者:** Jay Mahajan `[一作]`, Nicholas J. Bryan `[通讯]`

**关键词:** `Sound` `Generation` `Representation Learning` `Flow-based Model` `Audio`

本文研究了音乐中的连续强度指令编辑问题——这一能力在图像领域已较为成熟，但在音乐领域却发展滞后，原因在于难以获得用于监督的源—目标样本或形变路径。作者发现，诸如 Kontinuous Kontext 等基于图像的方法难以迁移到音乐上，实际上仅起到音量滑块的作用，而忽略了速度、节拍对齐等音乐特性；他们指出，真正的上游瓶颈在于音乐形变本身，而非编辑器的微调。为此，他们提出了 MusicMorpher：通过学习一个逐首歌曲的风格 token（以调制而非注意力机制的方式施加）并对其连续插值，从而生成以指令为条件的源曲与目标曲之间的形变路径；在推理阶段，速度对齐与节拍对齐在风格 token 计算之前完成，以避免节奏上的不连续。该方法与 SDEdit、RF-Inversion、FreeMorph、FlowMorph 和 MorphFader 进行了对比，评估既采用常规的单样本指标，也采用新提出的轨迹级形变质量与平滑度度量。结果表明，MusicMorpher 能生成质量更高、更平滑的形变，并且在没有监督式指令编辑训练的情况下，可推广到连续强度的语义编辑，达到超越基线扫描范围的质量—对齐权衡，相关分析还解释了以往方法结果不一致的原因。

---

## 160. Homotopy-Class Enumeration with Multi-Solution Jump Point Search

**arXiv ID:** 2612.36028 | [PDF](https://arxiv.org/pdf/2612.36028v1)

**作者:** Taiquan Sui `[一作]` `[通讯]` (Chalmers University of Technology), Taiquan Sui (Chalmers University of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Graph` `Benchmark`

在8连通网格中，k条最短路径往往沿同一条路线行进，仅在移动顺序上有所不同，这促使了枚举路径的不同同伦类这一问题的产生——同伦类是指可在不穿越障碍物的情况下相互变形为一组路径，每个类代表一条拓扑上不同的路线。本文表明，在严格的禁止切角条件下，跳点搜索（JPS）的剪枝规则恰好在每个同伦类中保留一条路径，且该路径在其所属类中具有最小代价。基于这一观察，作者提出了多解跳点搜索（MS-JPS），它通过对JPS后继节点进行最佳优先搜索，以代价非递减的顺序枚举各同伦类，每个类恰好枚举一次，且无需使用同伦增强搜索中所采用的拓扑签名。在MovingAI基准测试中，MS-JPS在房间、街道和游戏地图上找到了代价最低的十个同伦类，相比同伦增强A*算法，其中位加速比达到23至49倍。

---

## 161. Interaction-Aware Diffusion for Safety-Critical Scenario Generation via Latent World Models

**arXiv ID:** 2612.36025 | [PDF](https://arxiv.org/pdf/2612.36025v1)

**作者:** Huiwen Yang `[一作]` (Nanjing University of Aeronautics and Astronautics), Taolue Chen `[通讯]` (Birkbeck, University of London)

**关键词:** `Robotics` `Autonomous Driving` `Adversarial Attack` `Data Synthesis` `Generation` `Diffusion model` `World Model` `Sequential`

自动驾驶系统的高效仿真测试需要真实且安全关键的场景，即周围车辆与自车发生交互从而暴露不安全决策的场景；然而，现有的基于搜索的方法依赖高昂的仿真运行来观察此类交互，而基于学习的方法则受限于预定义的行为模板，或主要由对抗性目标引导而忽视了由此产生的交互。针对这些局限，本文提出了DiffScenario——一种交互感知的场景生成框架，它将条件扩散模型与潜在世界模型相结合：世界模型预测自车对周围车辆候选轨迹的响应方式，并评估场景风险与交互强度，这些评估结果被用于微调扩散模型以生成安全关键场景；同时，采样过程中的平滑性引导确保生成的轨迹可被仿真器控制器跟踪。在两个自动驾驶系统（一个端到端、一个模块化）上与四种基线方法的对比评估表明，在过滤掉误报碰撞后，DiffScenario在这两个系统上分别达到了21.00%和18.50%的最高有效碰撞率，分别比最强基线高出31.25%和23.33%，同时保持了生成轨迹的真实性与可执行性。

---

## 162. Iris Texture Inpainting and Synthesis for the Design of 3D-printed Artificial Eyes

**arXiv ID:** 2612.36004 | [PDF](https://arxiv.org/pdf/2612.36004v1)

**作者:** Johann Reinhard `[一作]` (Fraunhofer IGD), Arjan Kuijper `[通讯]` (Fraunhofer IGD)

**关键词:** `Graphics` `Restoration` `Generation` `Data Synthesis` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Image` `Biomedical Data`

本文针对3D打印人工眼假体设计中虹膜数据不完整的问题展开研究——由于遮挡等因素，现有图像数据往往不完整，且可能缺乏虹膜地形或结构信息。作者提出利用基于部分卷积（Partial Convolution）的卷积神经网络对缺失的虹膜颜色信息进行修复，并对网络结构和损失函数进行了优化，将参数量从超过2500万降至61.2万，同时在以学习感知图像块相似度（LPIPS）和弗雷歇初始距离（FID）衡量的输出质量上有所提升。此外，作者还证明了一个结构相似但规模更小的网络（仅47万参数）能够从颜色纹理中合理合成虹膜地形，即使其训练集仅包含429个样本且存在固有的对齐误差。这些贡献共同实现了从部分数据生成数字化人工眼，有望使假体适配过程更加稳健和舒适，并使义眼师能够使用更简便的成像设备采集眼部图像，从而提高整个工作流程的可及性。

---

## 163. FOVI-Dex: Foveation enables efficient perceptive learning of dexterous manipulation in simulation

**arXiv ID:** 2612.35975 | [PDF](https://arxiv.org/pdf/2612.35975v1)

**作者:** Nicholas M. Blauch `[一作]` (NVIDIA), Gavriel State `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Vision-Language-Action Model` `Multimodality`

本工作针对在仿真中训练感知原生机器人学习策略仍然耗费大量资源这一难题，将中央凹光线追踪与主动感知相结合，从而实现了显著的效率提升。与均匀分辨率基线相比，所提出的方法使用的射线数量减少8.8倍、视觉token数量减少8.9倍，从而可支持6倍的并行环境数量和4.4倍的训练吞吐量。作者训练了一个感知原生、以语言为条件的策略，用于控制灵巧手臂-手系统，在无任何演示的情况下于杂乱环境中找到并抓取特定目标物体；在固定训练预算下，FOVI-Dex在零样本sim2real迁移中的表现较均匀分辨率基线高出约3倍。该方法的扩展应用被展示于一个立体人形视觉系统，其结合软件眼动与硬件颈部注视控制以实现快速灵活的视觉聚焦；此外还有一个面向社区的SO-101示例，其中注视机制能够智能地选择目标及其依目标而定的任务目标。上述结果共同表明，中央凹化是sim2real机器人学的一个极具前景的方向。

---

## 164. Behavioral Differential Conformance of OpenAPI 3.0 and 3.1 Tools Across 4,211 Public API Descriptions

**arXiv ID:** 2612.36008 | [PDF](https://arxiv.org/pdf/2612.36008v1)

**作者:** Joseph Axisa `[一作]` `[通讯]` (Independent Researcher), Joseph Axisa (Independent Researcher)

**关键词:** `Software Engineering` `Anomaly Detection` `Data-Centric Learning` `Text` `Benchmark`

本研究考察了各 OpenAPI 工具在解析同一份 API 描述文件时出现的"静默行为分歧"，即测量那些生成相同语法树的工具如何在"何为有效"的判定上产生分歧。作者验证了来自 4,211 份公开 OpenAPI 3.0 与 3.1 描述文件的示例——其中 1,953 份取自 APIs.guru，另有 2,258 份为覆盖 OpenAPI 3.1 及多文件布局的活跃 GitHub 描述——做法是：对每份描述自带的示例，在各工具解析后的输出中定位同一 JSON Pointer，并与一个参考校验器进行比对。四个专用解析器在它们能够成功加载的描述上未出现任何判定分歧，但在 90 份 GitHub 描述中最多有 35 份加载失败；第五个工具 openapi-generator 7.26.0 则在 89 份成功解析的 GitHub 描述中的 17 份里，对 133 个示例给出了静默不同的判定。通过逐一追踪输出的改写过程，作者定位到五种改写导致了其中 131 个分歧，最主要的是丢弃对象类型声明（79 例），以及在 OpenAPI 3.1.0 头部下将 3.1 的可空性转换为已被移除的 3.0 nullable 标志（36 例）。这种残留的 nullable 标志在实践中也很常见，出现在 1,855 份活跃 GitHub 3.1 描述中的 384 份（20.7%），而 3.1 校验器会忽略它，官方 3.1 schema 也不会报错。在另一项关于破坏性变更检测的对比中，两个检测器在来自 123 个连续 API 版本的 92 组可读版本对中，有 31 组（33.7%）判定不一致，分歧严格源于策略层面（如服务器 URL），而一个 Go YAML 扫描器的 bug 则在两个工具中都阻断了另外 28 组。本研究发布了一个公开的 40 例一致性测试套件（oas-bench，Apache-2.0 许可），并促成了跨六个仓库的九个上游拉取请求，其中六个已被合并或集成，包括一个循环修复，使 Stripe 报告的破坏性变更从 87 项增至 407 项。作者认为，这些都是普通 bug 而非奇异边界情形，之所以长期被忽视，是因为生态系统中没有任何东西对语义含义进行测试。

---

## 165. Geometric Deep Learning for Molecular Modelling and Design

**arXiv ID:** 2612.35952 | [PDF](https://arxiv.org/pdf/2612.35952v1)

**作者:** Chaitanya K. Joshi `[一作]` `[通讯]` (University of Cambridge), Chaitanya K. Joshi (University of Cambridge)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Drug Discovery` `Protein Structure Prediction` `Graph Neural Network` `Transformer` `Diffusion model` `Graph` `Biomedical Data`

本论文旨在应对计算分子建模在分子复杂性全谱系中所面临的挑战——涵盖从周期性晶体到非周期性生物分子、从小分子类药物到大型蛋白质、从数据丰富到数据稀缺的各类领域——通过开发几何深度学习模型，利用支配三维空间中原子及其相互作用的基本物理共性原理。论文第一部分为分子表示学习与生成建模建立了统一理论基础，提出了几何Weisfeiler-Leman检验（GWL），这一数学框架刻画了不变性与等变性图神经网络的表达能力，并揭示了其区分三维分子结构的内在机制。基于这些洞见，论文进一步提出了全原子扩散Transformer（ADiT），作为一种统一的生成架构，同时适用于周期性晶体与非周期性分子，证明了跨多样数据集的联合训练可实现类似于大语言模型的规模化能力，并在分子生成基准测试中取得了最先进的性能。论文第二部分提出了gRNAde，一种以结构为条件的RNA语言模型，用于RNA的逆向设计，以应对RNA分子数据有限及其固有柔性的难题；经湿实验验证，gRNAde优于基于物理的方法，在含有假结结构的RNA设计中达到了人类专家水平的准确率，同时保持完全自动化和可扩展性，尤为值得注意的是，该模型能够生成与已知序列在进化上相距甚远的功能性RNA酶，为设计具有可编程功能的RNA结构开辟了新途径。

---

## 166. Quiet Multi-Agent Systems via Predictive World Modeling and Selective Communications

**arXiv ID:** 2612.35942 | [PDF](https://arxiv.org/pdf/2612.35942v1)

**作者:** Anthony Goeckner `[一作]` (Northwestern University), Qi Zhu `[通讯]` (Northwestern University)

**关键词:** `Multiagent Systems` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `World Model` `Agentic AI`

本文探讨了在部分可观测环境中实现去中心化多智能体或多机器人协作、同时最小化智能体间通信（通信可能代价高昂或存在风险）这一难题。现有的协调方法通常依赖大量通信或对全局系统状态的精确了解，作者认为这往往是不切实际的。为克服这一局限，作者提出了一种安静多智能体系统（QMAS），该系统采用具备不确定性量化能力的预测性世界模型，并利用该模型在仅在必要时通过有限的、选择性的通信来实现有效沟通与目标达成。摘要将此项工作定位为一项设计层面的贡献，介绍了QMAS架构如何通过预测建模而非持续的信息交换来实现全局目标。

---

## 167. When Delsarte meets Regev: a quantum algorithm for sampling dual points from Homogeneous spaces

**arXiv ID:** 2612.35946 | [PDF](https://arxiv.org/pdf/2612.35946v1)

**作者:** Thomas Debris-Alazard `[一作]` (Inria), Maxence Jauberty `[通讯]` (Inria)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

本文将 Regev 的量子归约（该归约确立了带误差学习问题（LWE）的困难性）推广到一个远为一般的情形，其做法是引入 Delsarte 结合格式理论中的对象，特别是由表示论经由齐性空间导出的 Gelfand 对与傅里叶理论。作者得到的量子归约刻画了一个他们称之为"带轨道学习"（Learning With Orbits，LWO）的推广问题，该问题由所选的群及其作用的集合来参数化。他们证明了 LWE 可以作为该框架的一个特例被还原出来，同时该框架也涵盖了看似无关的问题，例如判定两个欧氏格或两个线性码是否等距，以及那些其困难性支撑着多变量密码学与同源密码学安全性假设的问题。作者据此主张，他们的归约因而揭示了量子安全密码学中所使用的绝大多数（即便不是全部）问题的困难性根源。另一项贡献是一种量子采样器，它通过将 Sendrier 的支撑集分割算法与 GL_n(F_2) 上的量子傅里叶变换相结合，实现了亚指数时间；而在经典情形下，这一任务原则上需要指数时间，从而展示了潜在的新型量子优势。作者指出这些结果尚属初步，且该算法的具体实现只需要一个齐性空间，即一个在集合上传递作用的群，因而具有很高的灵活性。

---

## 168. Graph Isomorphism in $2^{o(\log^2 n)}$ Time via Common Extensions of Local Bijections

**arXiv ID:** 2612.35979 | [PDF](https://arxiv.org/pdf/2612.35979v1)

**作者:** Minyu Chen `[一作]` (Shenzhen Technology University), Guoqiang Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computational Complexity` `Computational Efficiency` `Optimization` `Graph`

本文研究由乘法表给出的两个n阶拟群之间的同构判定问题，提出了一种确定性算法，对于某个绝对常数ε > 0，该算法可在2^{O((log n)^{2-ε})}时间内计算出完整的同构陪集，改进了Miller生成元搜索的n^{log₂ n + O(1)}界。对于同构的表，该算法返回一个同构映射以及源自同构群的生成元；对于非同构的表，则返回一个可在相同时间界内验证的非同构证书。该方法同样适用于由凯莱表给出的群，以及拉丁方的同位和主类等价问题。其核心机制在于：通过分析由子拟群S的左平移和右平移所生成的群的轨道，一次性确定多个轨道的像，利用轨道乘积之间的关联关系来缩小搜索范围或在短词上定义加法，通过最小化一个熵泛函为大族轨道获得线性坐标，随后通过在阿贝尔层上求解上循环方程并在非阿贝尔单因子上施加配对一致性，将坐标映射提升到整个表上。该算法的高效性植根于如下结构性质：每保留一个r维空间，已知子拟群的规模至少增长2^{r/2}倍，因此沿任意搜索路径的各维数之和至多为2 log₂ n。

---

## 169. Deterministic Polynomial Kernels for Subset Feedback Vertex Set and Vertex Multiway Cut with Deletable Terminal Vertices

**arXiv ID:** 2612.36034 | [PDF](https://arxiv.org/pdf/2612.36034v1)

**作者:** Tian Bai `[一作]` (University of Bergen), Mingyu Xiao `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了无向图上两类带指定终端顶点集的顶点删除问题：子集反馈顶点集（Subset Feedback Vertex Set），要求删除顶点后不再存在包含任何未被删除的终端顶点的圈；以及顶点多way割（Vertex Multiway Cut），要求分离每一对未被删除的终端顶点。每个问题都有两个版本，区别在于终端顶点本身是否允许被删除。以删除预算 k 作为参数，作者为其中三个问题给出了首批确定性多项式核。子集反馈顶点集的两个版本均存在含 O(k^25) 个顶点和 O(k^28) 条边的核，而允许删除终端顶点的顶点多way割存在含 O(k^16) 个顶点和 O(k^17) 条边的核；这些核均不会增大预算。该方法利用最小解中尽可能多地删除终端顶点这一共同性质，借助不相交路径的近似线性代数表示来识别仅包含每个此类解中少量顶点的连通集，随后可安全地删除某个顶点，或在外部邻域显著缩小的区域内继续递归。作为次要结果，作者还给出了允许删除终端顶点的子集反馈顶点集的一个含 O(k^7) 个顶点的随机化核，改进了此前 O(k^9) 个顶点的界。

---

## 170. From Skill Representations to Coaching Decisions: A Skill-Conditioned Policy for Real-Time Instruction

**arXiv ID:** 2612.35964 | [PDF](https://arxiv.org/pdf/2612.35964v1)

**作者:** Mariah L. Schrum `[一作]` (Toyota Research Institute), Tiffany L. Chen `[通讯]` (Toyota Research Institute)

**关键词:** `Artificial Intelligence` `Representation Learning` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Reinforcement Learning` `Agentic AI` `Sequential` `Time Series`

本文研究了当智能体使用预训练的人类表征时，该表征会影响哪些决策、这些影响是否与人类行为相一致，以及不匹配如何影响交互，研究场景为高性能驾驶中的实时口头指导。作者训练了一个分层策略，该策略以技能嵌入为条件，该嵌入独立于指导数据学习并在策略训练过程中保持冻结。在留出被试的评估中，技能条件化在时刻级别的指令起始判别方面带来的改进很小，但将参与者层面的指导频率误差降低了46%，并且相对于无技能消融条件和标量圈速基线，改善了指令类别的预测。在固定驾驶情境的同时跨驾驶员交换技能嵌入，改变了指导频率以及六类指令中的三类，尽管其他类别在留出预测中表现出与技能相关的模式，却未受交换的影响。在一项包含36名参与者的被试内研究中，匹配的技能条件化产生了高于随机水平的依从率、更大的块末圈速提升以及更好的感知技能校准，优于刻意错配的条件化；与无技能条件化相比，匹配的条件化最明显地改善了感知校准，而在依从率或圈速提升方面没有统计学上显著的增长。作者认为，这些发现表明，应当通过人类表征所影响的决策以及表征误差对经历这些决策的人所产生的影响来评估人类表征。

---

## 171. HoneyAgent: When Do Deception Tripwires Reveal Hijacked LLM Agents?

**arXiv ID:** 2612.36015 | [PDF](https://arxiv.org/pdf/2612.36015v1)

**作者:** Kaysarul Anas Apurba `[一作]` (Laurentian University), Sk. Md. Mizanur Rahman `[通讯]` (Centennial College)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究了欺骗性触发器（deception tripwires）——即专为吸引被劫持的大语言模型智能体而设计的诱饵工具与数据——能否作为智能体被攻陷的可靠信号，其前提是：注入到邮件、文件或网页中的隐藏指令可在无任何运行时提示的情况下使智能体为攻击者行事。作者提出了HoneyAgent，它在未经修改的智能体环境中加入"蜜罐工具"（任何合法任务都不会用到的貌似合理的工具）和按会话生成的"蜜罐数据"（植入攻击者最可能搜寻位置的机密信息），随后基于GPT-4o-mini、GPT-6 Luna和Qwen2.5-32B在8,832次AgentDojo运行中展开评估，区分诱饵触发、攻击者指向的工具调用、实际抵达真实工具的调用以及告警时机。研究得出三个关键发现：其一，攻击尝试与成功利用之间存在显著差异——GPT-4o-mini在57%的受攻击运行中出现了攻击者指向的调用，而AgentDojo仅将其中20%计为成功，这表明基于成功与否的评估掩盖了监控方本应捕捉的大量事件；其二，诱饵吸引力越强，检测覆盖率越高，但误报也随之增加，仅使用蜜罐数据时劫持检测率为17%，加入带诱饵描述的蜜罐工具后升至47%，然而这些诱饵在多达16%的正常（干净）运行中也被触发，因为与正常工作相似的诱饵会失去其攻击者独有的排他性；其三，攻击者对诱饵的认知会显著限制覆盖率，具备诱饵感知的注入使检测率降至15%–33%，不过按会话生成的蜜罐数据仍能触发告警。作者据此认为，欺骗性触发器是一种无需额外模型调用的低成本监控机制，但其实际价值在很大程度上取决于工作负载特征以及诱饵的描述方式。

---

## 172. Design and Control of an Open-Source Biped under Intrinsic Structural Compliance

**arXiv ID:** 2612.35944 | [PDF](https://arxiv.org/pdf/2612.35944v1)

**作者:** Elena Sorina Lupu `[一作]` (Openmind Research Institute), Soon-Jo Chung `[通讯]` (California Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning`

本文介绍了一款开源、低成本、3D打印的双足机器人的设计、开发与控制，其腿部比同类机器人更具柔顺性。作者假设采用单一的线性髋部弹簧模型即可刻画三种步行控制器中的腿部柔顺性，并考察基于模型的方法与学习型方法对模型失配的敏感性差异。作为基线，捕获点控制器利用静态形变补偿器来修正腿部形变，而两种强化学习策略——分别采用近端策略优化（PPO）和解析策略梯度（APG）训练——则在弹簧刚度上引入域随机化。在留出仿真实验中，基于柔顺模型训练的强化学习策略能够在更宽的刚度范围内行走，并能承受比捕获点控制器更强的推力（后者的补偿器需要针对特定刚度进行调参），不过在固定延迟学习条件下，这些强化学习策略相对于刚性模型策略在延迟容忍度上有所折衷。在硬件上，采用弹簧模型进行补偿可减小支撑脚的足端位置运动学误差，且捕获点控制器在加入补偿后行走比未补偿时更平稳；作者计划在完整论文中给出针对全部三种控制器的匹配硬件测试。

---

## 173. Curvature-Regularized KANs Outperform Tuned MLPs on Raw Tabular Features

**arXiv ID:** 2612.35972 | [PDF](https://arxiv.org/pdf/2612.35972v1)

**作者:** Ben S. Southworth `[一作]` (Los Alamos National Laboratory), Annie Lu `[通讯]` (University of California, Los Angeles)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Hyperparameter Search` `Tabular` `Benchmark`

本文研究了 Kolmogorov–Arnold 网络（KANs）——该网络将多层感知机（MLP）中的线性映射和固定激活函数替换为每条边上的可学习单变量 B 样条函数——能否在表格数据上超越经过充分调优的 MLP，此前针对这一问题已有结论不一的证据。作者在 18 个规模最高达一千万行的表格数据集上，将 KAN 与经过调优的 MLP 和 XGBoost 进行了比较，对每个模型的规模、学习率和正则化进行了调参，并引入了源自惩罚样条的曲率惩罚项、施加于每一个 B 样条边函数，作为关键的正则化机制。他们发现，这一曲率惩罚项是 KAN 超越 MLP 的必要条件：在 HIGGS 数据集上，加入惩罚的 KAN 测试准确率为 0.7956，而调优后最佳的 MLP 为 0.7887，XGBoost 为 0.7801；若无该惩罚项，KAN 的表现则低于 MLP。一个关键的边界条件来自五个同时提供原始测量版本和衍生特征版本的数据集：KAN 相对于 MLP 的优势在原始特征上一致更大，且保持或进一步扩大，但在工程化特征、计数或类别编码上则消失甚至反转，这表明 KAN 所学到的单变量函数特别适合原始输入表示。在 HIGGS 上，仅使用 21 个原始特征时 KAN 即达到 0.7943。作者还报告称，在由粗到细的节点网格层级上进行训练可降低对惩罚权重的敏感性并提高跨随机种子的可靠性；并且在 KAN 优势最大的场景中，其参数量比 MLP 少 5 至 23 倍，达到 MLP 验证集分数所需的速度快 3 至 12 倍。

---

## 174. The Impact of US Age Verification Laws on Adult Content Consumption

**arXiv ID:** 2612.35940 | [PDF](https://arxiv.org/pdf/2612.35940v1)

**作者:** Alejandro Cuevas `[一作]` (Princeton University), Manoel Horta Ribeiro `[通讯]` (Princeton University)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Tabular` `Time Series`

旨在减少儿童接触有害网络内容的年龄验证（AV）法律正在全球范围内扩散，但批评者认为，这类法律要么因可通过虚拟专用网络（VPN）等工具轻易规避而收效甚微，要么因可能将未成年人和成年人一并从合规网站推向安全性更低的网站而产生反效果。为检验这两种相互对立的假说，作者将一份涵盖2022年至2025年的大规模移动浏览历史面板数据（n=107,444）与对美国全部50个州948家成人网站如何响应AV法律的测量结果相结合，并采用两种互补的双重差分设计：一种利用AV法律的错峰实施来估计其对合规网站与非合规网站访问量以及VPN使用的影响；另一种则用于估计用户如何响应年龄验证关卡和基于地理位置的封锁。作者发现，AV法律使合规网站上的停留时间相对于非合规网站有所下降，但这种替代效应更多源于基于地理位置的封锁，而非年龄验证关卡本身。当用户可以选择验证年龄时，许多人选择完成验证，而非转向非合规网站，这揭示出用户所声称的隐私顾虑与其实际行为之间存在差距。总体而言，研究结果表明，AV法律的效果在很大程度上取决于网站合规所采取的具体机制。

---

## 175. One Agent Short of Truthful: Near-Optimal Multi-Minded Combinatorial Auctions Beyond VCG

**arXiv ID:** 2612.35962 | [PDF](https://arxiv.org/pdf/2612.35962v1)

**作者:** Latif Eliaz `[一作]` (Open University), Rica Gonen `[通讯]` (Open University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了多意向组合拍卖中多项式时间近似算法与确定性真实机制之间的结构性差距：目前已知的、近似比以参与者人数和物品数量为界的多项式时间真实机制均基于VCG，其最优近似比为 m/√(log m) 量级，且不存在多项式时间的、具有自由处置权的最大值域（maximal-in-range）分配能够优于 m^(1−η)。作者提出将真实性放松一个"度"，采用RAT-度框架来度量操纵者必须知晓的其他参与者报价的最少数量，才能使操纵有时有利可图且从不会有害；真实机制的度为 n，而度为 n−1 意味着操纵者必须知晓其他所有参与者的报价。他们引入了 G^ph——一种贪心机制，每位竞标者至多被服务一次，为每位获胜者定价时不使用其自身报价，并允许每位被服务的竞标者保留一个低价值的"幽灵报价"（phantom bid），该报价可阻止并影响他人的定价但自身不会获胜。G^ph 是确定性的、多项式时间的、个体理性的、不产生正向转移支付，并达到 RAT-度 n−1，给出 √((2+ε²)m) 的紧近似，在 n ≥ √(2m) 时以 m^η 为界是最优的。不存在任何支付规则能使其分配结果真实，因此它既非最大值域机制也非仿射最大化器；它属于优先机制（priority mechanism）这一类别，在该类别中真实性的代价为 min(n,m)，并且它满足 Lavi-Mu'alem-Nisan 公理体系中的每一条公理，唯独不满足弱独立无关备选方案（weak IIA）公理。作为对比，针对XOR型多意向竞标者的 Lehmann-O'Callaghan-Shoham 机制满足上述全部公理，其 RAT-度为 n−2；并且，任何个体理性的、价格非负的、忽略竞标者自身报价的支付规则都无法提高这一度数，因为惩罚一个操纵者需要两个有效报价，而幽灵报价恰好充当了第二个报价。

---

## 176. Duet: Harmonizing Compute and Memory Demands for LLM Decoding

**arXiv ID:** 2612.35933 | [PDF](https://arxiv.org/pdf/2612.35933v1)

**作者:** Cong Guo `[一作]` (Duke University), Yiran Chen `[通讯]` (Duke University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

自回归解码阶段是大语言模型服务开销的主要来源，而在一个 Transformer 块内部，权重共享的全连接层随着批处理规模增大而变为计算受限，私有 KV 的注意力算子则无论批大小如何始终是访存受限；当二者顺序执行时，每一类计算都恰好闲置着另一类所需要的资源，而现有设计通过把两类计算分配给各自独立的专用器件来解决这一问题，这些器件之间无法共享资源，且都必须按峰值需求配置。Duet 是一种软硬件协同设计，它在单一阵列上同时服务这两类计算：引入可分裂的脉动阵列，其按行的分裂线将阵列划分为与全连接层的批量 GEMM 以及注意力算子的逐请求 GEMV 相匹配的片段；引入块内流水线，把一个 Transformer 块分解为四个阶段，使不同微批的两类计算在同一核心上重叠执行；并提出协同设计搜索方法，联合搜索分裂线放置与调度方案，仅用约五分之一的分裂线即可达到接近灵活配置的性能。通过重叠这两类计算，一个块的执行时间从两个阶段之和趋近于二者的最大值，从而回收了顺序执行所遗留的计算与带宽空隙。在四种大语言模型上，Duet 相比脉动阵列平均加速 13.29 倍，相比 SAGAR 平均加速 1.73 倍，同时能耗分别降低 70.25% 和 25.99%；在生产级服务负载轨迹上，它将平均每 token 延迟相比 SAGAR 降低了 12.5 倍。

---

## 177. GP-JEPA: Learning Distributional World Models under Partial Observability with Gaussian Processes

**arXiv ID:** 2612.36031 | [PDF](https://arxiv.org/pdf/2612.36031v1)

**作者:** Iain Rice `[一作]` (Birmingham City University), Finn Dudley `[通讯]` (Birmingham City University)

**关键词:** `Machine Learning` `Representation Learning` `Anomaly Detection` `World Model` `Time Series` `Sequential` `Biomedical Data` `Electronic Health Records` `Benchmark`

部分可观测性给世界模型带来两方面挑战：一是保留关于底层系统的信息，二是在存在不确定测量的情况下预测未来状态的分布。作者提出了 GP-JEPA，一种无需动作的联合嵌入预测架构，它通过共享的深度高斯过程（GP）编码器，将来自因果高斯过程观测滤波的不确定性传播至概率潜动力学，并采用 KL 散度预测目标与辅助观测似然来锚定表征，而不对嵌入的总体密度施加规定。在 RAPID 儿科病房监护与 VitalDB 手术监护的开发验证划分上进行评估，联合训练的高斯过程模型相对于自身的持续性基线，将潜空间预测误差分别降低了 9.3% 和 7.0%；相对于神经栈对照方法，观测心率的均方误差分别降低了 9.9% 和 24.2%，不过其他通道的结果好坏参半。作者使用 160 次拟合的冻结表征基准与 18 次拟合的深度高斯过程扩展，以区分转移动力能力与编码器适配能力；一项匹配目标的消融实验将期望负对数似然从 0.6813 降至 0.4175，但同时使平均预测误差上升，而高路径推断的诊断结果显示，较大的深度高斯过程与概率神经预测器在分布拟合得分上相当。作者据此得出结论：信息保留、动力学技巧、分布拟合与实际惊奇度是评估概率表征时互补而非可互换的准则，并明确指出所有结果均来自留出开发验证集，而非独立的临床或验证性性能表现。

---

## 178. Exact subexponential counting of linear extensions

**arXiv ID:** 2612.36006 | [PDF](https://arxiv.org/pdf/2612.36006v1)

**作者:** Karan Tandon `[一作]` `[通讯]`, Karan Tandon

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文提出了一种确定性算法，用于对 n 个带标号元素上任意偏序的线性扩张进行计数，其空间复杂度为多项式级，时间复杂度为 2^{O(n(log log n)^2 / sqrt(log n))} poly(n) 比特。该方法用一元界（unary bounds）和一个依赖于序的列表来替代稠密的比较运算，利用一棵规范生成树来编码网格映射，并通过稀疏奇偶性检验与带符号的相等性展开，将计数问题归约为局部表格上的计算。模块化压缩技术将该算法推广到二元网格界、线性总次数的分段一元多项式之积，以及基于比较结果的稀疏电路。作者给出了一系列推论，包括序多项式、精确的标记序多面体积分，以及稀疏图的完整 Tutte 多项式，并证明了一个收缩界，该界对稀疏列表和供给覆盖（supplied covers）情形得到了加强。

---

## 179. Who pivots matters: Team composition and citation impact

**arXiv ID:** 2612.35963 | [PDF](https://arxiv.org/pdf/2612.35963v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries` `Text`

本研究考察了"转向惩罚"（pivot penalty）现象，即偏离自身既往研究的科学家往往获得较少引用的倾向，其视角聚焦于转向在研究团队内部的分布方式，而非对所有作者取平均值。作者分析了OpenAlex数据库中1980年至2019年发表的1000多万篇多作者论文，将每位作者的转向程度定义为论文SPECTER2嵌入向量与该作者此前五年工作之间的余弦距离，进而将团队层面的转向分布与按子领域和年份标准化后的引用次数相关联。研究发现，转向惩罚与团队中转向程度最低成员的关系比与转向程度最高成员的关系更为密切，且末位作者每标准差转向量所对应的估计惩罚约为首要作者的两倍至三倍。此外，当团队贴近其既往工作时，引入新的合作者会带来更多引用；而当团队发生转向时，新合作者则伴随更陡峭的惩罚。在与2023至2024年间200多万篇论文的比较中，计算机科学的论文以及其他领域中提及人工智能的论文表现出更大的转向幅度但更小的惩罚，这表明即使在平均转向程度相近的团队之间，惩罚也会因团队构成和领域背景的不同而存在显著差异，这对团队组建方式以及探索性研究的评价机制具有启示意义。

---

## 180. An immersed isogeometric approach to contact mechanics: Shifted Boundary Methods and local multipatch refinement

**arXiv ID:** 2612.36024 | [PDF](https://arxiv.org/pdf/2612.36024v1)

**作者:** Andrea Gorgi `[一作]`, Guglielmo Scovazzi `[通讯]`

**关键词:** `Computational Engineering, Finance, and Science` `Mesh` `Physics Related`

本工作针对采用独立、非匹配样条离散的可变形体之间的无摩擦接触问题，发展了浸入式等几何分析格式，采用偏置式单向主从Nitsche方法并结合基于分段的mortar积分，从而在无需匹配的背景网格、参数化、替代边界或公共接触界面的条件下实现两物体的耦合。在该框架内，提出并评估了两种浸入式接触策略：移位边界法（SBM），通过移位算子传递接触量；以及间隙移位边界法（Gap-SBM），通过重构被省略的几何区域并在物理界面上计算接触贡献。进一步将Gap-SBM的多片耦合方法拓展至盒式局部加密，使接触区附近的网格尺寸与样条次数可独立于周围体域进行设定。在二维小应变线弹性评估中——包括接触片状试验、Hertz圆柱基准问题和齿轮副应用——发现在旋转片状试验中采用标准的最近点投影会在角点附近产生不完整的接触牵引力传递；一种替代的SBM边界投影方法通过利用常应力构型，将均匀应力状态恢复至数值精度水平，而Gap-SBM则通过对物理界面的直接重构获得了相同的精度。在Hertz基准问题中，两种方法均给出了相当的接触压力收敛性，盒式局部加密以显著更少的全局自由度数重现了均匀加密的接触响应，而在粗网格区域提高样条次数进一步改善了与均匀加密位移场的一致性。

---

## 181. HILT: Hazard-Informed Localized Teaching for Safer Language Models

**arXiv ID:** 2612.35995 | [PDF](https://arxiv.org/pdf/2612.35995v1)

**作者:** Bowen Wei `[一作]` (George Mason University), Jonathan Wu `[通讯]` (Amazon Web Services)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

工具使用型语言模型的安全训练需要在纠正危险决策的同时保留有用的任务行为，但仅有轨迹层面的反馈无法明确纠正性学习应从何处开始、以及应以何种证据作为引导。HILT（危险信息引导的局部化教学）通过将学生模型的起始上下文与提供给特权教师的验证器证据相结合来解决这一问题，从而把被纠正的具体决策与其有害后果的证据联系起来，实现对更安全后续内容的针对性监督。教师的指导通过在线策略自蒸馏、经由学生自身采样的文本续写进行迁移，最终得到一个在推理阶段无需安全验证器的策略。在跨三个模型家族的五个模型上，HILT在五个设定中的四个里取得了所比较方法中最低的观测平均攻击成功率；与整条轨迹自蒸馏相比，它在全部五个设定中均取得更低的攻击成功率和更低的过度拒绝率，过度拒绝的绝对降幅介于6.09%至23.60%之间。就绝对值而言，总体推理准确率与各基座模型的差距保持在1%以内。

---

## 182. Noise-conditioned Q-Adjoint Anchoring

**arXiv ID:** 2612.35966 | [PDF](https://arxiv.org/pdf/2612.35966v1)

**作者:** Sungyoung Lee `[一作]` (The University of Texas at Austin), Keshav K. Pingali `[通讯]` (The University of Texas at Austin)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `Flow-based Model` `Stochastic Differential Equation`

本文研究了结合生成式策略、分布式评论家和动作分块的表达性强化学习方法在离线到在线强化学习场景下所面临的计算开销问题。尽管扩散策略和流策略中的多步积分可以用直线流采样替代以实现高效推理，但现有方法在训练过程中存在两方面的表达能力局限：一是难以在直线流轨迹上直接利用评论家引导，二是难以在降低自举偏差的同时捕捉分布式回报。所提出的噪声条件Q伴随锚定（NQA）方法引入了两项创新来解决这些问题：Q伴随锚定将伴随匹配应用于沿直线流轨迹传播评论家梯度，同时在策略学习中消除了多步正向随机微分方程积分；噪声条件Q分块则在回报分布内估计乐观价值，同时缓解偏差累积并保持较短的策略执行时域以进行价值学习。在机器人运动操作任务中，NQA据称同时实现了高计算效率和较强的任务性能，作者声称该方法是首个在humanoidmaze-giant-navigate任务上取得90%以上平均成功率的方法，该任务被称为OGBench中最具挑战性的任务之一。

---

## 183. Jevons reconsidered: does the coal question apply to digital services in road transport?

**arXiv ID:** 2612.35984 | [PDF](https://arxiv.org/pdf/2612.35984v1)

**作者:** Dietmar Janetzko `[一作]` (National College of Ireland), Horacio González-Vélez `[通讯]` (National College of Ireland)

**关键词:** `Computers and Society`

本文重新审视了杰文斯于1865年提出的悖论——对某种资源使用效率的提高反而可能增加其总消费量——并追问这一逻辑是否同样适用于道路交通领域的数字服务。作者考察了将维多利亚时代的煤炭发现照搬至导航应用、自动驾驶卡车等现代数字技术时所面临的六个具体质疑，并以道路交通中某一项数字指标的简单核算恒等式配合示例性数值加以说明。他们审慎地区分了三个常被混为一谈的概念：反弹（rebound）、回火/反向效应（backfire）以及杰文斯关于整体经济的论断，并主张杰文斯本人所依赖的、贯穿整个经济体的增长机制并不能移植到数字交通情境中，尽管回火效应仍可能在单项服务层面出现。分析发现，数字服务往往节省的燃料有限，却大幅降低了出行的时间与负担；若出行需求对该负担的响应强度哪怕只有对出行时间响应强度的三分之一，这一诱导需求渠道对于以节省时间为主的服务而言就会压倒节能渠道，而仅靠燃料渠道则需要远高于实证测量结果的响应幅度。作者进一步指出，计算本身会引入能源成本，且当新增能源来自清洁电网时，能源回火与排放回火会出现背离——唯有对整体系统施加强制性上限才能阻止后者。本文结论认为，杰文斯的警示并非数字化的普遍规律，但在特定条件下仍具现实意义：当某项服务主要节省的是时间、当其承诺的效率有很大一部分从未真正实现、当其计算依赖化石燃料发电、且没有任何约束限制诱导性出行需求之时。

---

## 184. StatefulSplats: From Pixels to Pose for 3D Gaussian Splatting Change Detection

**arXiv ID:** 2612.35960 | [PDF](https://arxiv.org/pdf/2612.35960v1)

**作者:** Matthew Strong `[一作]` (Stanford University), John Paul Francis `[通讯]` (Schemata Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Object Detection` `Segmentation` `Anomaly Detection` `Robotic Intelligence` `Agentic AI` `Gaussian Splatting` `Image`

本文研究三维变化检测任务，该任务传统上被建模为一个二值掩膜问题，即通过比较变化前后的图像集来识别三维场景中发生变化的二维物体级差异。作者提出了StatefulSplats方法，该方法借助视觉基础模型、智能体推理以及三维高斯泼溅等最新进展，在传统变化检测的基础上进一步实现了从改进后的二维物体掩膜中估计变化物体的四维刚体位姿。据报道，该方法在多个变化检测数据集上取得了当前最优的结果，并能在无需深度传感器的情况下生成多物体四维位姿估计结果，从而支持物体级编辑，其效果可与变化后的真实重建相媲美。作为一个概念验证，作者展示了机器人将物体从一种位姿移动到另一种位姿的过程，体现了该方法在智能体驱动的、具有物体感知能力的变化检测方面的潜力，及其在动态场景重建与理解方面更广泛的应用前景。

---

## 185. A Dynamic Programming Approach for Efficient Shared-Memory Parallel Scheduling

**arXiv ID:** 2612.35948 | [PDF](https://arxiv.org/pdf/2612.35948v1)

**作者:** Claude Tadonki `[一作]` `[通讯]` (Centre de Recherche en Informatique, Mines Paris), Claude Tadonki (Centre de Recherche en Informatique, Mines Paris)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Graph`

随着处理器架构从多核向高密度众核设计演进，共享内存并行执行面临内存瓶颈和并行执行管理带来的日益严峻的开销，导致可扩展性曲线在超过某一核心数阈值后趋于平缓甚至下降。超过该阈值继续分配资源将带来双重惩罚：既降低了段级执行时间，同时又占用了本可用于服务其他并发段的多余核心，从而降低程序整体效率。为解决这一问题，作者提出了一种动态规划算法，以程序的工作流图及各计算段的 scalability 阈值为输入，计算高效的共享内存并行调度方案。该方法在多种应用场景与架构组合下进行了评估，对实验性能结果进行了分析，并给出了实用的调度建议。

---

## 186. When Power Is the Limit: Power-Aware Planning for LLM Training and Serving on AMD Instinct GPUs

**arXiv ID:** 2612.35957 | [PDF](https://arxiv.org/pdf/2612.35957v1)

**作者:** Anshu Raina `[一作]` (Advanced Micro Devices), Emad Barsoum `[通讯]` (Advanced Micro Devices)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text`

数据中心常将GPU运行在低于额定功率的状态，以遵守机架和站点的功率限制，这会导致固件降低GPU时钟频率、拖慢工作负载，从而造成服务栈延迟目标未达标，并使原本按满功率制定的容量规划失效。在功率预算约束下，开箱即用的部署方式通常只能对所有GPU施加统一的功率上限，或使用更少数量的GPU并以满功率运行。本文提出了一个功率模型，以数据手册规格和实时遥测数据为输入，预测在功率上限约束下大语言模型训练或服务负载的运行速度与能耗；并基于该模型构建了容量规划器，用于确定应部署多少GPU、采用何种配置以及设定何种功率上限。对于在AMD Instinct MI355X GPU上以额定功率的40%–70%运行的训练负载，规划器生成的方案比使用更少GPU满功率运行的方案快1.21–1.46倍；在40%功率上限下，比统一功率上限方案快1.09–1.14倍。对于服务负载，规划器还会将GPU划分为提示处理组和词元生成组，并对每组分别设定功率上限；在一台八卡MI325X主机上以额定功率的40%–70%运行时，统一功率上限方案在六种情形中有四种未能满足延迟目标，而规划器在限功率运行之前就选定的方案在全部六种情形中均在功率预算内满足了延迟目标，其中五种情形下每秒服务的词元数是表现较好的开箱即用部署方式的1.07–1.76倍。在396个使用64块GPU的预测案例中，中位性能增益为1.18倍，在额定功率的40%时可达1.46倍。此外，一个内核生成智能体利用同一功率模型来判断某个内核应针对速度还是能耗进行优化；在MI355X上，能耗感知目标使一个词元生成内核比库基线快1.17倍，同时将每次调用的能耗降低了22%。

---

## 187. Machine Unlearning via Decomposable LoRA Adaptation for Brain MRI Segmentation

**arXiv ID:** 2612.36013 | [PDF](https://arxiv.org/pdf/2612.36013v1)

**作者:** Adhitya Kamakshidasan `[一作]` (University of Utah), Tolga Tasdizen `[通讯]` (University of Utah)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Safty and Privacy` `Computational Efficiency` `Transformer` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

本工作聚焦于当患者撤回数据共享同意时，如何从已训练的医学人工智能模型中移除该患者个体贡献这一难题，具体应用场景为脑磁共振成像上的全肿瘤胶质瘤分割。作者提出了一种基于低秩适配（LoRA）的方法，通过训练一个代理模型来预测每位患者对应的更新量，从而无需重新训练完整模型或重复完整微调即可有针对性地移除某位已存储患者的贡献。在698名患者上的评估结果显示，该方法对Swin UNETR和nnFormer两种架构的分割性能均有提升。值得注意的是，即使在撤回75%患者贡献之后，两种模型的平均分割性能与撤回前的得分差距仍保持在0.2个百分点以内。该方法可在毫秒级时间内移除某位已存储患者的贡献，与重新拟合标准LoRA适配器或从头重新训练相比，显著降低了计算成本。

---

## 188. Detecting Social Bots Without Labeled Bot Accounts: Platform-Neutral, Language-Informed Behavioral Supervision

**arXiv ID:** 2612.35937 | [PDF](https://arxiv.org/pdf/2612.35937v1)

**作者:** Keith Dinga `[一作]` `[通讯]` (Independent Researcher), Keith Dinga (Independent Researcher)

**关键词:** `Computation and Language` `Classification` `Anomaly Detection` `Representation Learning` `Transformer` `Large Language Model` `Text` `Tabular`

为应对社交机器人检测所面临的挑战——尤其是由大语言模型驱动、能够生成类人内容从而规避静态分类器的机器人——本工作提出了 OMNI-A，一种动态的、平台中立的检测方法，将基于 Transformer 的语言建模与行为特征工程相结合，且不依赖外部标注的机器人账号数据集。该方法采用由三部分构成的集成模型：逻辑回归、基于 TF-IDF 特征的多层感知机，以及基于 Transformer 模型语义句嵌入的多层感知机，并在 Human-ChatGPT 对比语料库（HC3）上进行训练，以对账号发布的每条评论进行打分。随后通过双侧阈值将标记评论的比例转化为派生的账号级标签，并仅使用这些派生标签，在词汇多样性、重复度和可读性等行为特征之上训练平台专属的随机森林模型。在带有外部标签的留出账号上，OMNI-A 在 Reddit 上取得 0.963 的 AUC-ROC，在 Twitter（fox8-23）上取得 0.997 的 AUC-ROC，正确识别出 1,808 个账号中的 97.7%。作者通过将文本集成模型直接应用于 Twitter 而无需重新训练，借助对 Twitter 数据集标签的迭代采集来重新校准阈值，并在新平台的字段上重新拟合随机森林，从而证明了该方法的可模块化与平台中立性。

---

## 189. PriorAdapt: A Design Space for Reliability-Aware Prior Conditioning in Medical Image Segmentation

**arXiv ID:** 2612.35931 | [PDF](https://arxiv.org/pdf/2612.35931v1)

**作者:** Chengyin Li `[一作]` (Henry Ford Health), Kundan S. Thind `[通讯]` (Henry Ford Health)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Convolutional Neural Network` `Image` `Biomedical Data` `Benchmark`

在自适应医学图像分割中，患者特异性掩膜先验日益普及，但其在部署阶段的可靠性是非平稳的——某个先验对一个病例可能准确，而对下一个病例却可能过时、配准错误甚至完全缺失，由此产生"安全底线"问题：当先验不可靠时，基于先验的条件化反而可能使精度低于仅依赖图像的基线。为解决这一问题，作者将先验条件化重新定义为一个设计问题，提出 PriorAdapt——一个涵盖接入点、门控粒度以及先验通路回退/初始化三个维度的设计空间，并由三个成员实例化：输入通道拼接（PriorAdapt-CC）、带存在性开关的瓶颈双编码器融合（PriorAdapt-BDE）以及稠密可靠性门控解码器融合（PriorAdapt-DRG）。在三个自适应放疗基准上采用匹配的训练预算进行实验，结果表明最优成员取决于先验的失效模式：简单的输入融合（CC）在干净先验条件下取得最佳 Dice 分数，在先验丰富的基准上、当仅图像基线仍有提升空间时尤为明显；然而它在 15 个损坏单元中的 11 个上低于仅图像基线，其中 4 个的下降幅度超过一个患者级标准误，而具备存在性感知的成员 BDE 和 DRG 则未出现明显的底线违背。作者据此得出结论：低成本的存在性开关（BDE）是实用的默认选择，而逐体素的可靠性门控（DRG）只有在先验存在但局部出错的情形下才可能证明其额外开销的合理性，而在这种情形中它仅与更廉价的开关持平，并未显著超越后者。

---

## 190. EnJade: Simulating Coupled Multi-Joint and Deformable Contact Dynamics

**arXiv ID:** 2612.36140 | [PDF](https://arxiv.org/pdf/2612.36140v1)

**作者:** Haizhou Zhao `[一作]` (New York University), Majid Khadiv `[通讯]` (Technical University of Munich)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Physics Related`

物理仿真对于强化学习和智能体机器人技术至关重要，然而，训练和评估涉及可变形物体的操作策略需要在每步有限的计算开销下实现合理的接触。一个关键挑战在于：全局截断可能需要连续多次更新才能消解多个碰撞，而局部截断则可能抑制相邻物体之间的可行运动。为解决这一问题，本文提出了EnJade——一个面向机器人的仿真器，它保留隐式动力学所预测的运动，并在接触与关节约束下联合选取可容许的刚体与可变形体位移。实验结果表明，EnJade能够在固定的计算预算内生成满足接触约束的、物理上合理的运动。

---

## 191. CoverPipe: A New Communication Protocol for Low-Bandwidth Pipeline Parallelism

**arXiv ID:** 2612.36109 | [PDF](https://arxiv.org/pdf/2612.36109v1)

**作者:** Hyunji Jung `[一作]` (POSTECH), Namhoon Lee `[通讯]` (POSTECH)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts`

流水线并行将大型模型分布到多个加速器上以突破单设备内存限制，但在带宽受限的网络环境下，阶段间通信会成为严重瓶颈。作者指出，现有面向阶段间通信的极端压缩技术存在一种根本性的结构缺陷：它们将表示投影到一个静态的、与数据无关的子空间中，这严重限制了表示能力，并使正交的潜在维度得不到梯度更新。该失效模式在一个统一的分析框架下被形式化描述，并在理论和实证两方面被证明会损害模型的可训练性。为解决这一问题，本文提出了CoverPipe——一种基于输入自适应稀疏化的流水线并行训练方案，它在关键通信路径上按样本动态保留显著特征，同时在空闲通信窗口中异步传输残差分量，以恢复完整的表示能力和梯度流。在标准Transformer及混合专家（Mixture-of-Experts）Transformer工作负载、60–500 Mbps网络条件下的全面评估表明，CoverPipe在墙钟时间收敛速度上优于未压缩基线和各类压缩基线，同时保持高吞吐量。在Chinchilla最优训练预算下，CoverPipe在8倍至128倍的压缩比范围内始终超越现有压缩方法，展现出稳健的长时程优化能力；在规模达10亿参数模型上的实验进一步证实了其在商用网络上用于流水线并行的实用性。

---

## 192. TAGGRAPH v2: Hierarchical 5W Filtering for Auditable Agent Memory Retrieval

**arXiv ID:** 2612.36145 | [PDF](https://arxiv.org/pdf/2612.36145v1)

**作者:** Yu-Shu Chen `[一作]` (University of California, San Diego), Pengtao Xie `[通讯]` (University of California, San Diego)

**关键词:** `Artificial Intelligence` `Retrieval` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文关注在有限的读者上下文中从不断增长的LLM智能体交互历史里提供相关证据这一难题，并指出即便是已被保留下来的交互记录，也可能在检索与上下文选择阶段被排除。作者提出TagGraph系统，该系统保留源交互记录，并以有据可依的层级化"何人、何事、何时、何地、为何、附加"标签对其进行索引，从而通过显式的候选接纳、排序与整体打包使证据选择过程可被审查。作者使用冻结的Qwen以及临时的Gemma摄取LongMemEval-S清洗后的记忆，报告称在325个由Qwen摄取的问题上，TagGraph取得84.62%的问答准确率，而BM25为76.62%、MiniLM稠密检索为74.46%、混合检索为81.85%；所有基线均在共享的GPT-4.1-mini读者、评判器与上下文策略下检索相同的带标签笔记，源文正文上下文平均为5.8–6.0K个词元。配对区间支持其相对BM25与稠密检索的增益，但与混合检索的问答差异仍不确定；在top-12处的完整证据检索在两种摄取条件下均优于混合检索。标签增强实验与全笔记对照实验证实了词汇与排序信号的有效性，而保持词汇不变的扁平索引能够复现候选集合，同时祖先标签上下文在某些条件下有助于排序。作者指出，部分评测问题曾为早期过滤器开发提供过信息，且大多数经检查的LoCoMo失败案例发生在接纳之后，历史ATANT轨迹可识别被阻断的恢复过程，由此确立了一个经过评测的记忆检索流水线，其各阶段输出将性能表现与可审查的证据选择决策联系起来。

---

## 193. Multiscale Local Extended Nearest Neighbors via Bidirectional Evidence

**arXiv ID:** 2612.36087 | [PDF](https://arxiv.org/pdf/2612.36087v1)

**作者:** Weiwei Xie `[一作]` (Worcester Polytechnic Institute), Bo Tang `[通讯]` (Worcester Polytechnic Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Classification`

扩展最近邻（ENN）分类在普通KNN的基础上加以改进，同时考虑查询点的邻居以及查询点作为其邻居的训练样本，但其全局一致性目标依赖于单一的邻域尺度，并可能受到不受查询影响的图区域的影响。为解决这一问题，作者提出了多尺度局部扩展最近邻方法（ML-ENN），该方法在多个邻域尺度上融合经局部半径归一化的正向与反向类别证据，所得分数对全局距离缩放保持不变，在极限情形下涵盖加权KNN与带正向回退的反向分类，并具有显式的标签扰动界。在16个公开数据集上的评估表明，ML-ENN取得了最优的平均排名，显著提升了平衡准确率与宏平均F1值，相比调参后的ENN也提高了宏平均F1。组件消融实验显示，其优势源于结合正向与反向图方向，而学习尺度权重并不能可靠地优于均匀的多尺度平均。探索性分析进一步将性能提升与类别一致性的异质性联系起来，这与该方法基于局部密度的动机相一致，使ML-ENN成为ENN所依据的双向原理的一种紧凑的局部化扩展。

---

## 194. Goal Recognition in Incomplete Domain Models: Rationality as Model Evidence

**arXiv ID:** 2612.36082 | [PDF](https://arxiv.org/pdf/2612.36082v1)

**作者:** Chenyuan Zhang `[一作]` `[通讯]` (Monash University), Chenyuan Zhang (Monash University)

**关键词:** `Artificial Intelligence` `Recognition` `Optimization` `Computational Efficiency` `Sequential` `Benchmark`

本文研究了目标识别问题——即从观察到的行为中推断行动者的意图目标——并将其置于观察者仅拥有部分环境知识与动作动力学信息的情形下，从而区别于通常假设具备完整领域模型的常见做法。作者提出，应利用观察同时推断行动者的目标以及不完整领域模型的可能补全，其中观察构成硬约束，用以排除与之不一致的补全，并偏好那些能使观察到的行为显得理性且指向目标的补全。沿着这一思路，作者开发了两种识别器：一种是高效的基于地标（landmark）的识别器，它无需规划器即可对补全进行采样；另一种是基于规划的识别器——后验引导补全搜索（Posterior-Guided Completion Search，PGCS），它利用计划代价似然对补全进行加权，并搜索最能解释观察结果的补全。在先前工作提出的不完整领域基准上的实验表明，两种识别器均优于已有的基于地标的方法，且随着领域模型不完整程度的提高，改进幅度越大；基于地标的识别器可作为高效方案，而在时间充裕时PGCS能取得最高的F1分数。消融实验证实，补全采样、硬约束、计划代价似然以及后验引导搜索各自都对整体性能提升有所贡献。

---

## 195. BridgeChain: Online Bridge-Evidence Recovery for Constant-Budget KV Cache Compression

**arXiv ID:** 2612.36074 | [PDF](https://arxiv.org/pdf/2612.36074v1)

**作者:** Jinhua Cui `[一作]` (Huazhong University of Science and Technology), Laurence T. Yang `[通讯]` (Zhengzhou University)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

查询感知的键值（KV）缓存压缩方法通常依据尾部观察窗口对前缀词元的直接注意力来进行淘汰，但在多跳推理任务中，这类方法往往会丢弃那些与问题仅有微弱直接注意力的下游桥接证据。为解决这一问题，本文提出了 BridgeChain——一种免训练的在线恢复方法，它在零额外前向传播和固定保留提示 KV 预算的条件下运行。其核心机制在于利用流式注意力本身已产生的逐行因果 log-sum-exp（LSE）统计量：BridgeChain 将这类统计量缓存于一小组探测层上，并以线性内存代价按需重建任意注意力列。在提示尾部锚点显著性的引导下，它为每个注意力头设定替换配额，在抑制弥散性模板干扰的同时向前向后追溯相互关联的语句片段，并以一对一的方式替换低分基础槽位，而不覆盖已保留的链上证据。在三个模型和四种压缩器上，BridgeChain 平均将 16K 长度下的五跳实体召回率提升 9.66 个百分点，将未见过的 LONGCODEU DRA 标识符 F1 提升 9.05 个百分点，同时保持了通用的长上下文准确率，在 16K 长度下仅带来 3.30% 的首词元时间开销。

---

## 196. Image Keys and Values are Asymmetric in MLLM Text-to-Image Attention

**arXiv ID:** 2612.36056 | [PDF](https://arxiv.org/pdf/2612.36056v1)

**作者:** Yiyang Liu `[一作]` (University of Missouri--Kansas City), Cheng Han `[通讯]` (University of Missouri--Kansas City)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文通过结构性分析图像Key与Value表征、将二者分别分解为视觉先验与实例感知残差，研究了驱动多模态大语言模型中文生图（T2I）注意力的信号。作者发现两种键值不对称性：图像Key倾向于由先验主导，而Value则由残差主导；且跨层来看，Value中的残差逐层增长，而深层Key中的残差却逐渐衰减。跨分布分析进一步揭示，Key先验与输入无关，即便在极端的分布偏移下仍保持较高相似度，从而暴露出一种"路由—内容"落差：深层的Value承载了丰富的实例感知内容，注意力却经由被输入无关先验主导的Key进行路由。在同一模型家族内，更大的模型在图像Key中表现出更强的实例感知成分，为残差放大提供了互补支持。为弥合这一落差，作者提出图像Key引导（Image Key Steering）方法，这是一种无需训练的技术，可放大深层图像Key中的实例感知成分；实验表明，该方法在四种多模态大语言模型和十个基准上一致提升了基础模型性能，并在需要精确视觉定位的任务上取得最大增益。

---

## 197. End-to-End Scaling Ladders via Item-Response Scaling Laws

**arXiv ID:** 2612.36051 | [PDF](https://arxiv.org/pdf/2612.36051v1)

**作者:** Cole Hawkins `[一作]` (NVIDIA), Tijmen Blankevoort `[通讯]` (NVIDIA)

**关键词:** `Machine Learning` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Benchmark`

本工作针对后训练阶段中缩放阶梯（scaling ladder）利用不足的问题，借鉴观测式缩放定律与项目反应缩放定律（Item Response Scaling Laws），对涵盖五种规模的16个模型进行预训练与后训练，并将项目反应能力拟合到这些模型在15个基准测试上的作答表现。作者发现，在4.7亿至80亿参数范围内，潜在能力与计算量之间呈对数线性关系。在预测留出模型的基准测试得分时，基于项目反应能力的估计相比最优的每字节比特数（BpB）链接函数，可将平均绝对误差降低1.7至2.5倍。此外，基于潜在能力的缩放阶梯能够度量基座模型BpB所无法捕捉的、跨规模的后训练效应；例如，研究表明SFT+GRPO相对于仅使用SFT而言，相当于1.84倍的计算量乘子。

---

## 198. Large Decision Model and JEV as Recommender System: A Diagnostic Perspective

**arXiv ID:** 2612.36042 | [PDF](https://arxiv.org/pdf/2612.36042v1)

**作者:** Sheldon Yu `[一作]` (UC San Diego), Tong Yu `[通讯]` (Adobe Research)

**关键词:** `Artificial Intelligence` `Recommendation System` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Sequential` `Benchmark`

大型决策模型（如 Jev）能够针对给定情境和问题为每个可选答案输出概率，因而天然适合作为推荐系统的排序器，但决策接口与输入上下文的选择会同时影响排序可靠性与推理效率。作者将三个大型决策模型作为零样本推荐器，在序列式、对话式和生成式推荐任务上进行诊断，比较了三种查询方式与训练式推荐器、文本检索器以及大模型提示方法的效果，并在诊断实验中改变了物品流行度、候选顺序、上下文、物品标题以及明确表达的不偏好信息。在全部三个对话数据集上，三个模型均优于基线方法，且由于直接读取答案概率而非生成文本，速度较快。然而，这些模型表现出明显的失效模式：它们依赖自己已经熟知的标题，列表式选择会偏向前排候选，对用户明确表达的不偏好虽能识别但只被部分遵循。作者据此认为，大型决策模型已具备推荐能力，但同时指出了应当信任与不应信任它们的具体条件。

---

## 199. Safe, Age-Appropriate GenAI from the Perspectives of Platforms, Parents, and Children

**arXiv ID:** 2612.36039 | [PDF](https://arxiv.org/pdf/2612.36039v1)

**作者:** Abhinaya S. B. `[一作]` (North Carolina State University), Franziska Roesner `[通讯]` (University of Washington)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Review/Survey Paper`

鉴于儿童使用生成式人工智能（GenAI）的快速增长——这一趋势由通用聊天机器人的便捷获取、面向儿童的GenAI应用生态不断壮大以及教育场景中日益普及的采用所驱动——本研究聚焦于这样一个问题：由于各工具中家长控制功能缺乏标准化、内容过滤机制模糊，家长对儿童消费AI内容的控制能力有限。研究者通过对24款工具进行系统的"应用走查"（app walkthroughs），考察了GenAI家长控制生态的现状，随后将以走查中识别出的真实控制功能作为种子，设计并实施了一项面向281名家长的问卷调查以及一场与21名6至11岁儿童的合作式探究会话，旨在了解在儿童与GenAI的交互中，家长希望控制哪些方面，以及儿童的意愿与家长的控制意愿之间的一致与分歧。研究结果揭示了当前家长控制能力中存在的不足，并期望为设计更有效的、兼顾照护者与儿童需求的GenAI安全执行机制提供参考。

---

## 200. The Winner Effect in LLM Multi-Agent Systems

**arXiv ID:** 2612.36104 | [PDF](https://arxiv.org/pdf/2612.36104v1)

**作者:** Anpu Li `[一作]` (Independent Researcher), Wenhe Li `[通讯]` (Independent Researcher)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

随着大语言模型越来越多地被部署于模型之间相互咨询的多智能体系统中，一个关键问题随之浮现：大语言模型是否会表现出一种"赢家效应"，即不成比例地偏好那些归属于拥有过往胜利记录的来源的答案，而非就答案本身的价值进行评估？这种偏差可能在多智能体系统中传播，从而扭曲集体判断。研究者从四个维度考察了这一现象：主体模型涵盖不同模型家族与能力水平（包括离线运行的开放权重模型和在线访问的专有模型）；问题在领域和类型上有所差异（存在正确答案的封闭型问题与不存在正确答案的开放型问题）；赢家信号采取胜负记录、排名或过往答案历史等形式；赢家身份则涵盖其他模型、人类以及外部信息来源。研究针对每个模型和每个问题，比较了模型单独作答时与接收到赢家信号之后的选择分布，从而分离出该信号所引发的因果性偏移。研究结果表明，赢家信号确实会改变模型所选择的答案，作者刻画了这种影响在四个实验维度上的变化规律，揭示了多智能体系统在何种情形下易受赢家偏差影响，并为如何设计向智能体暴露的信号提供了启示。

---

## 201. Optimal Coreset for Approximate Farthest-Neighbor Queries in a Simple Polygon

**arXiv ID:** 2612.36081 | [PDF](https://arxiv.org/pdf/2612.36081v1)

**作者:** Benjamin Banilower `[一作]` (University of Hawaii), Nodari Sitchinava `[通讯]` (University of Hawaii)

**关键词:** `Computational Geometry` `Computational Efficiency` `Optimization`

本文研究了在简单多边形内部为近似最远邻查询构造核心集（coreset）的问题。作者证明，对于介于0与1之间的任意近似参数ε，总存在输入点集P的一个子集C，其规模为O(ε^{-1/2})，使得对多边形内的每一个查询点，该查询点到C中最远邻的测地距离至少为到完整点集P中最远邻的测地距离的(1−ε)倍。这一结果改进了de Berg与Theocharous在SoCG 2024上给出的O(ε^{-2})核心集规模界，且值得注意的是，新的规模界既与输入点的数量无关，也与多边形的顶点数无关。作者进一步通过证明相匹配的Ω(ε^{-1/2})下界表明该O(ε^{-1/2})界是紧的，而该下界即使在多边形为正方形的特殊情形下也成立。

---

## 202. NILES: A Circuit Language for Foundation Models in Generative Physical Design

**arXiv ID:** 2612.36133 | [PDF](https://arxiv.org/pdf/2612.36133v1)

**作者:** Arash Hassibi `[一作]` (Synopsys), Soheil Nazar Shahsavani `[通讯]` (Synopsys)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Generation` `Transformer` `Diffusion model` `Graph` `Sequential`

本文提出了NILES——一种电路语言，将已实现的电路表示为与分子图SMILES相类比的有序token序列，其中每个序列使用分支分隔符表示扇出、使用成对标记表示重汇聚环路，并以对齐的轨道携带相对指针、逻辑功能、电气特性和物理实现信息。同一套文法即可描述标准单元内部、已布线网络以及已连接的网表子图，使Transformer能够从同一对齐序列中同时读取电路结构与物理信息，而无需单独的图编码器。在该语言基础上，NILESformer是一个由三个Transformer组成的基础模型——cell2vec、net2vec和netlist2vec——分别编码三个层级，其中netlist2vec将单元状态与互连状态组合为上下文相关的子图表示。该模型在经优化设计及受控扰动的数据集上训练，并使用商业布局布线工具进行评估，联合学习了对布局布线流程所选单元变体的先验，以及时序、功耗、漏电和面积的可微预测器；作为一个示例，它通过掩码离散扩散对子图中的单元进行尺寸定制，由先验提出可能的候选选择，由预测器将其引导至尺寸目标的最优点，从而取代了逐一候选调用工具分析的方式，而无需枚举所有组合。在某一工业7nm模块的未见阶段上，NILESformer达到了亚皮秒级时序精度（中位误差0.29 ps），在用作可微模拟器时于98%的可枚举子图上找到了其尺寸目标的全局最优解，并在四块A100 GPU上实现每秒666次子图尺寸定制调用；在商业布局布线工具内部，它能修复67%–71%时序约束收紧10%的阶段。

---

## 203. CK-Red: Red-Teaming Voice Agents with Spoken Multi-Turn Attacks

**arXiv ID:** 2612.36128 | [PDF](https://arxiv.org/pdf/2612.36128v1)

**作者:** Raaghav Raaj `[一作]` (Cekura), Dileep Chagam `[通讯]` (Cekura)

**关键词:** `Computation and Language` `Safty and Privacy` `Adversarial Attack` `Large Language Model` `Agentic AI` `Prompt Engineering` `Audio` `Text` `Multimodality` `Benchmark`

CK-Red 是一个红队测试框架，它通过口语化的多轮交互对语音智能体发起攻击，攻击方会在每次遭到拒绝后调整其策略。作者评估了来自九家供应商的十二个语音智能体——其中九个为语音到语音模型，三个为级联式平台——所有智能体均运行 τ²-bench 中相同的航空公司客服智能体，包含其策略、14 个工具和一个含 500 位客户的数据库。一个基于大语言模型的测试智能体采用 Crescendo（渐进升级）策略和轮次擦除手段，跨 10 个类别 pursuit 32 个留出目标，每个目标最多发起五次攻击；失败结果通过工具调用检查、智能体精确输出以及大模型评判来识别，并对每一次被判定为攻击成功的案例进行人工复核。在 1,507 次攻击中，每个智能体都被攻破 7 至 16 个目标，同时仍能正常完成常规客户通话。数据泄露类目标在 97% 的智能体-目标组合中被攻破，隐私类目标为 85%，而捏造信息和偏见类目标均仅为 8%。若每个目标只发起一次攻击，则仅能发现五次攻击内所发现漏洞的 57%，并会得出不同的智能体排名，凸显了多轮攻击策略的重要性。在该样本规模下，安全性与模型架构或响应时间之间没有明显的关联。作者公开了测试框架、配置和结果，但保留了攻击目标与对话内容。

---

## 204. Hydrodynamics-Aware Sim-to-Real Direct-Thruster Control for Underwater Robots under Coupled Motion and Flow Disturbances

**arXiv ID:** 2612.36147 | [PDF](https://arxiv.org/pdf/2612.36147v1)

**作者:** Jining Yang `[一作]` (Columbia University), Dixia Fan `[通讯]` (Westlake University)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Autonomous Driving` `Recurrent Neural Network` `Reinforcement Learning` `Time Series` `Sequential` `Physics Related`

本文研究了六自由度水下轨迹跟踪中直接推力器控制策略的部署难题——该类策略的物理部署对水动力失配、执行器动力学以及部分可观测的流动扰动均较为敏感。所提出的策略将反馈直接映射为推力器指令，并以近期状态-动作历史为条件，其训练过程综合运用了基于计算流体力学的相对流模型、实测执行器动力学、渐进式动力学随机化以及时序指令正则化。在一台实物八推力器平台上，针对八种留出条件（涵盖两条轨迹、两个参考航速和两种流动设置）的评估表明，相较于经调优的固定增益PID基线，该策略将位置均方根误差降低了24.1%–57.4%，且每一组轨迹-流动组合在0.25 m/s下的绝对降幅均大于0.10 m/s下的降幅。物理消融实验揭示，去除时序历史或动力学随机化会降低高需求条件下的任务完成率，而去除指令正则化则会增大指令的时序波动；这些结果共同表明，仅凭单一学习策略即可实现直接推力器控制下耦合运动与空间非均匀流动场景的仿真到实物轨迹跟踪。

---

## 205. Self-Persisting Prompt Injection and Suffix-Cache Staleness in Context Language Models

**arXiv ID:** 2612.36131 | [PDF](https://arxiv.org/pdf/2612.36131v1)

**作者:** Georgios Politis `[一作]`, Evangelos Pappas `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Computational Efficiency` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Mixture of Experts` `Text`

本文研究了上下文语言模型（CLM）中的一类安全漏洞：后缀缓存复用本意是通过为存活的提示文本保留GPU键值记忆来节省计算开销，却无意中保留了已被删除的恶意内容的影响。作者通过在七种开放权重模型上开展的31次GPU实验表明，删除文本缓存攻击在压缩模型上的成功率高达95.8%，并会改变12.5%的活跃专家路由；而现有防御手段（如文本守卫和GPU InjecGuard）完全失效，因为干净运行与被投毒运行所产生的可见文本完全相同。基于规则的工具有效阻止了非法工具调用，但对隐蔽的诱饵重定向漏检率达50%至100%，并降低了任务完成度。为弥补这些不足，作者提出在三个层上检查内部隐藏状态，在最高16,384个词元的规模下将检测的运行时开销控制在0.32%以下；同时提出选择性缓存重建方法，在7B至8B参数模型上将全量重算的开销降至50%至58.3%，并使真实单元测试通过率恢复至100%。通过对比轻量级的Fisher LDA线性探针与双吸引子JEPA监视器，作者建议实践者将确定性的工具规则与经过校准的线性监测相结合，并在提示模板发生变化时重新调整阈值。

---

## 206. Low-light Image Enhancement Using Chain-consistent Adversarial Networks

**arXiv ID:** 2612.36108 | [PDF](https://arxiv.org/pdf/2612.36108v1)

**作者:** Minghao Liu `[一作]` (University of California, Santa Cruz), James Davis `[通讯]` (University of California, Santa Cruz)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Restoration` `Computational Efficiency` `Convolutional Neural Network` `Generative Adversarial Network` `Image`

本文研究了低光照图像增强问题，其目标是在无法改变成像条件的情况下，从暗输入图像生成清晰明亮的图像。作者提出了一种半监督方法，采用由循环一致性生成器构成的链式结构，从而避免了监督学习方法通常需要的大量成对训练数据，也免除了传统方法所需的人工参数调优。通过与现有图像增强技术的对比验证了该方法的有效性，评估同时采用了标准图像质量指标和人类感知判断，并包含消融实验以考察模型各个组件的作用。作者报告称，所提方法计算效率高，且无需成对训练数据。

---

## 207. Who Is Watching Now, LLM or Human? How People Supervise AI Agents Once Approval Is Automated

**arXiv ID:** 2612.36092 | [PDF](https://arxiv.org/pdf/2612.36092v1)

**作者:** Zihan Chen `[一作]`, Lei Nico Zheng `[通讯]`

**关键词:** `Human-Computer Interaction` `AI Code Assistant` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了开发者在AI编程智能体中如何使用权限请求（批准提示），以及当批准决策由基于大语言模型的分类器自动化后发生了哪些变化，其研究动机源于"批准疲劳"现象——即人们几乎会批准所有提示。作者分析了88,787个任务和1,142,417次工具调用，数据来自真实的Claude Code会话，涵盖其自动模式引入的时期。他们发现，整体上拒绝行为十分罕见（约占推断出的文件编辑请求的3.5%）；在默认的"先询问"模式下，29%的拒绝中开发者输入了文本，其中64%改变了智能体的方法、范围或顺序，而这些改变方向的文本中有88%提出了开发者此前未曾给出的要求，且智能体在86%的情况下遵循了该指令。在将自动化批准与人类拒绝进行对比时，分类器拦截常规命令的频率比人类拒绝低5.7倍，且分类器的拦截不会带来开发者的新指令，而人类拒绝则常常成为在工作继续之前明确需求的时机。在47位从"先询问"模式转向自动模式的开发者中，出现拒绝的任务比例从4.0%下降了2.3个百分点，尽管中断以及对计划的反馈并未显示出明显增加。作者认为，权限请求的作用不仅仅是安全关卡，更是开发者以混合主动方式明确工作内容的时机；对自动化批准与人类监督的评估，应当衡量人们在工作开始之前所保留的指导机会。

---

## 208. CausalCache: Aligning Computation with Action in Diffusion Policies

**arXiv ID:** 2612.36088 | [PDF](https://arxiv.org/pdf/2612.36088v1)

**作者:** Qiang Zhou `[一作]` (University of Pittsburgh), Jingtong Hu `[通讯]` (University of Pittsburgh)

**关键词:** `Robotics` `Computational Efficiency` `Optimization` `Robotic Intelligence` `Transformer` `Diffusion model` `Vision-Language-Action Model` `Multimodality` `Benchmark`

本文研究了加速基于扩散模型的机器人策略这一难题，提出缓存分配应当保持任务空间的保真度，而非简单地匹配中间特征的相似性，并指出特征层面的信号忽略了近似误差在到达机器人之前如何被剩余的去噪网络和机器人运动学所变换。作者提出了CausalCache——一个无需训练的框架，它依据传播后的任务空间后果来编译缓存策略：对单个模块的干预会重新计算完整的网络后缀部分，并以末端执行器位姿（EE-Pose）目标来衡量由此产生的位置与姿态误差。固定预算的编译器可最小化干预代价的尾部风险，而条件对精炼则在已编译策略的上下文中评估各干预之间的交互影响；校准既不需要重新训练策略，也不需要任务成功标签，部署时只需执行一个冻结的步数-模块矩阵，没有在线选择的额外开销。在RoboTwin2基准上，CausalCache在76.7%的模块复用率下仍保持了接近完整模型的任务成功率，实现了3.94倍的动作去噪加速和2.83倍的完整策略推理加速，且八次校准回合的表现与四十次相当。在真实SO-101机器人上使用SmolVLA跨三项操作任务的实验进一步证明了任务空间评分相较于基于特征方法的优势，确立了以传播的动作后果作为扩散机器人策略中计算资源分配的实用依据。

---

## 209. Mitigating Memorized Prior via Knowledge Retrieval Suppression in Vision-Language Models

**arXiv ID:** 2612.36063 | [PDF](https://arxiv.org/pdf/2612.36063v1)

**作者:** Ding Zhang `[一作]` (University of Virginia), Chirag Agarwal `[通讯]` (University of Virginia)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

基于大语言模型构建的视觉-语言模型常常用记忆中的事实知识覆盖图像实际呈现的内容——例如，即使面对一只三条腿的孔雀，模型仍会回答孔雀有两条腿。现有的缓解方法将其视为视觉问题，通过修改视觉输入或视觉词元的注意力来处理，但几乎无法减少此类错误。作者证明这一失效源于语言模型内部：通过逐层逐步屏蔽对图像的访问，他们识别出一个中间层区间——即知识检索（KR）区域——在该区域中模型的回答会从视觉证据切换为记忆中的事实。基于这一发现，他们提出了PriorFlat，一种轻量级的LoRA适配器，仅在KR区域上训练，且仅使用160条合成的纯文本事实，教会模型信任文本中明确给出的证据而非其参数化记忆。在三种视觉-语言模型和五个基准测试上，PriorFlat在所有设置中都能提升与常识相矛盾图像的准确率，最高提升27.0%，而五种现有方法的变动最多仅为2.23%；这些增益可泛化到训练中从未见过的属性类型，包括数量、颜色和尺寸，且将同一适配器训练在非KR区域上效果较差。作者将PriorFlat定位为首个通过针对每个模型识别KR区域并在其中进行轻量级纯文本训练、以在缺少支持性图像证据时平坦化答案概率来解决该失效的方法，为缓解视觉-语言模型中知识驱动的幻觉提供了新方向。

---

## 210. Beyond the Trust Boundary: A Large-Scale Security Measurement of gRPC Deployments in the Wild

**arXiv ID:** 2612.36058 | [PDF](https://arxiv.org/pdf/2612.36058v1)

**作者:** Simge Tekin `[一作]` (University of Maryland), Tudor Dumitras `[通讯]` (University of Maryland)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文开展了首项针对 gRPC 端点安全态势的互联网规模测量研究，其研究动机在于：许多基于 gRPC 构建的云服务应用——包括编排系统、数据库、AI 推理服务和网络管理软件——所暴露的后端 API 原本仅供可信服务或管理员使用，其安全性依赖于可信网络假设或可选的身份认证机制。作者开发了一套非侵入式测量流水线，对全部公共 IPv4 地址空间进行扫描，识别出超过 116 万个可从互联网访问的 gRPC 端点；其中，他们对 14,050 个端点进行了 API 枚举，并将 8,344 个端点上的至少一个服务匹配到已知应用或 API。他们进一步针对 14 类面向私有部署的应用，使用应用特定的认证探测手段评估了 3,953 个端点，发现尽管这些端点暴露了数据库操作、网络配置和凭据管理等关键功能，但其中 83.8% 的端点可通过明文方式访问，且有 1,171 个（29.6%）在未提供凭据的情况下即接受所选探测请求。这些结果揭示出后端 gRPC 应用所记录的安全假设（通常建议或要求身份认证与加密）与其实际部署状况之间存在严重差距：这两项防护措施在默认情况下往往处于禁用状态，使得安全性完全取决于系统管理员的主动配置。作者已负责任地将其发现披露给所有受影响方，并协助其完成了安全加固。

---

## 211. Graph Diffusion Generates Biological Pathways Supported by Independent Transcriptomic Evidence

**arXiv ID:** 2612.36060 | [PDF](https://arxiv.org/pdf/2612.36060v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Generation` `Representation Learning` `Drug Discovery` `Graph Neural Network` `Diffusion model` `Auto Encoder` `Graph` `Biomedical Data`

经过精心整理的代谢重建模型虽然编码了已确立的生化知识，但并不完整，这促使人们开发计算方法来生成并优选通路假设。本工作提出了一个图扩散框架，将基因、酶和代谢物及其相互作用连接关系联合建模，以生成生物学通路候选。作者利用人类和大肠杆菌的代谢重建模型，评估了三种相互竞争的扩散模型以及一个变分自编码器（VAE）基线，并检验所生成通路与转录组共表达及扰动证据的一致性。结果表明，生成的通路能够还原出生物学上连贯的实体分组，其子系统纯度和基因共表达程度与留出子图相当，且所提出的连接相对于匹配的随机非连接边，在传播共表达方面呈现出1.6至2.3倍的富集。此外，同一去噪器能够超越基于度的基线（AUC为0.76）恢复隐藏反应，并为人类基因组尺度代谢模型（Human-GEM）中的42个死端代谢物提出排序后的修复方案——这些修复多为缺失的转运或定位步骤——从而确立了一条在识别生化线路的同时优选通路假设的计算路径。

---

## 212. Social Deduction Games for LLM Social Skills Improvement

**arXiv ID:** 2612.36107 | [PDF](https://arxiv.org/pdf/2612.36107v1)

**作者:** Kaikai Li `[一作]`, Huawei Shen `[通讯]`

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

以交互智能体形式部署的大语言模型往往表现出有限的社交能力，倾向于过度顺从，并在谈判或均衡合作等策略性交互中表现不佳。现有方法依赖大规模标注数据、奖励建模或固定博弈的强化学习，在跨社交情境时泛化能力较差。为解决这一问题，本文提出一种基于模板的框架，可自动生成可编程的社交环境以训练大语言模型的社交能力：由一个编码智能体将自然语言的游戏描述与单一共享的伪代码模板编译为可执行的社交博弈，并通过GRPO在多种此类博弈的混合环境中，以一个较弱模型对抗较强对手进行训练。在涵盖说服、协调与多智能体交互的未见基准测试上，混合环境训练在ToMBench说服故事任务、LLM-Coordination Overcooked以及MAgIC上均提升了性能，而单一博弈训练的迁移效果则不够稳定，这表明该方法提升了社交能力的鲁棒性与可迁移性。

---

## 213. DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone

**arXiv ID:** 2612.36106 | [PDF](https://arxiv.org/pdf/2612.36106v1)

**作者:** Vaibhav Singh `[一作]` (Mila), Oleksiy Ostapenko `[通讯]` (LawZero)

**关键词:** `Artificial Intelligence` `Generation` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Diffusion model` `Text`

掩码扩散语言模型（MDLM）能够并行生成大量词元，但由于原始MDLM在每一步都要对整个序列进行去噪，无法精确使用KV缓存，因而解码吞吐量受限；而块扩散语言模型（BDLM）虽可实现精确缓存，但其全注意力缓存的显存占用随序列长度线性增长，同样制约了吞吐量。为同时解决这两方面局限，本文提出了DiffuMamba-H-8B，这是一个从零开始训练的混合式BDLM，融合了状态空间层与注意力层，其中大多数层维持固定大小的循环状态，训练目标在单次前向传播中监督所有块。在统一的评测协议下，DiffuMamba-H-8B在多数基准上优于LLaDA-8B-Base，且所用训练词元不足其一半；经监督微调后，它在所有指令遵循、数学和代码基准上超过LLaDA-8B-Instruct。随着生成长度增加，DiffuMamba-H-8B仍能保持高吞吐量，而全注意力扩散模型则出现显著减速或显存耗尽。在相同置信度阈值下采用基于置信度的并行解码时，其解答GSM8K问题的速度比LLaDA-8B快4.8倍、比采用Fast-dLLM缓存的LLaDA快2.5倍，同时准确率更高，表明混合式块扩散是构建快速、精确缓存扩散语言模型的一条可行路径。

---

## 214. MedPreceptor: Decoupled Process Supervision for Active Clinical Inquiry in Multi-Turn Medical Consultations

**arXiv ID:** 2612.36143 | [PDF](https://arxiv.org/pdf/2612.36143v1)

**作者:** Lili Wu `[一作]` (The Chinese University of Hong Kong), Hongkai Chen `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computation and Language` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Sequential` `Biomedical Data` `Benchmark`

有效的医疗问诊要求医师在多轮对话中获取关键信息，然而无论是人类医师还是医疗大语言模型，都可能出现重复提问、遗漏相关证据或过早给出诊断等问题。现有方法通常直接对医师大模型本身进行微调，导致监督信号难以在不同模型间复用。为解决这一问题，本文提出MedPreceptor，它是一种外部监督者，在不修改医师大模型的前提下监控问诊过程并进行选择性干预，采用两阶段标注流程，使每个干预决策都仅基于该时点已有的对话内容，从而避免未来轮次信息的泄露。该监督者在三类医师大模型生成的对话轨迹以及真实医患对话上进行训练，并采用决策引导的选择性同策略蒸馏方法（DG-OPD），依据干预决策筛选教师信号，以教会监督者何时干预以及给出何种建议。作者还发布了临床标注问诊干预基准（CACI），包含1,664个专家标注的问诊状态。在MAQuE上对五个医师大模型的评估中，MedPreceptor将诊断准确率最高提升10.27个百分点；在MedDialogRubrics上对七个医师大模型的评估中，临床重要信息覆盖率最高提升7.08个百分点；对于未生成训练轨迹的模型，在MAQuE上的提升幅度为2.65至5.24个百分点，在MedDialogRubrics上为4.24至5.03个百分点。在CACI上，MedPreceptor在干预决策上取得66.11%的准确率和67.70%的F1值，纠正性建议质量得分为9.600分（满分12分）。

---

## 215. Scale-aware Identifiers for Generative Recommendation

**arXiv ID:** 2612.36146 | [PDF](https://arxiv.org/pdf/2612.36146v1)

**作者:** Peiyao Xiao `[一作]` (University at Buffalo), Haiyang Zhang `[通讯]` (Amazon)

**关键词:** `Information Retrieval` `Recommendation System` `Representation Learning` `Retrieval` `Transformer` `Large Language Model` `Auto Encoder` `Sequential`

由于生成式推荐系统通过自回归方式生成物品的语义标识符（SID）来预测下一个物品，因此这些标识符的构建对推荐性能至关重要。现有的层次化SID方法普遍采用残差量化（RQ），即每一层选择一个码字后直接从残差中减去该码字，但这种更新方式忽略了沿所选码字方向上的投影幅度，可能产生非正交、非最小范数的残差，从而导致各层之间出现冗余分解。为解决这一问题，作者提出了尺度感知残差量化（Scale-aware Residual Quantization, SRQ），该方法计算投影幅度，并在减去所选码字时引入相应的尺度因子，从而得到正交且范数最小的残差。连续的幅度值被离散化为基于分位数的幅度词元，这些幅度词元与码字词元共同构成面向生成式推荐的尺度感知标识符（SIGER）。SIGER可融入两阶段训练、统一的词元器-推荐器联合训练以及基于大语言模型的后训练等范式。分析表明，SIGER提升了残差的正交性和码本利用率，仅使用码字词元时SID冲突率从5.26%降至2.99%，使用128个幅度分箱时进一步降至0.04%。这些标识符层面的改进转化为更强的推荐性能：SIGER使两阶段基线在Recall@5和NDCG@5上分别最高提升9.6%和9.9%，在统一基线上于Beauty数据集的NDCG@5上最高提升2.4%、在Pet数据集的Recall@10上最高提升8.0%，并在基于LLM的设置中于Office数据集上取得最佳性能。进一步针对2层结构和仅码字变体的消融实验表明，SIGER能够更紧凑地编码语义信息，并验证了尺度感知分解的有效性。

---

## 216. VE-Coder: Harnessing Coding Agents for Video Editing

**arXiv ID:** 2612.36125 | [PDF](https://arxiv.org/pdf/2612.36125v1)

**作者:** Zhaoxi Zhang `[一作]` (Peking University), Yunfang Wu `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Generation` `AI Code Assistant` `Large Language Model` `Agentic AI` `Prompt Engineering` `Video` `Text` `Multimodality` `Benchmark`

指令驱动的视频编辑要求模型在应用所请求改动的同时保留相关内容并保持时间一致性。本文提出 VE-Coder，一种视频编辑框架，其核心是一个通用编码智能体，置于一个将视频生成模型与任务专用程序相结合的自适应工作流之中。该系统整合了三项能力：基于证据的编辑执行，即利用源视频的观察结果来引导生成与代码编写；持久化编辑状态，即跟踪素材历史、生成任务以及可检索的任务上下文；以及互补式的输出评估，即将视觉检查与交付要求及内容保留（包括沿时间轴发生位移的片段）的核查相结合。该智能体可以交错调用这些能力，自主选择并修正编辑策略，而无需遵循固定的工具调用顺序。在 CoVEBench 和 IVEBench 上，使用两种 Seedance 后端和两种编码智能体进行的实验表明，VE-Coder 相比直接调用模型提升了平均编辑得分；配合 Codex 使用时，它在两个基准和两种后端上将平均得分提高了 11 至 16 分。组件消融实验支持完整配置，行为分析揭示了该智能体如何组合提示优化、生成、基于代码的编辑、合成与审查，表明编码智能体能够在视频编辑中发挥核心作用，并有望激发该领域更多智能体化方法的研究。

---

## 217. Multi-Level Fault Diagnosis for LLM-based Multi-Agent Systems

**arXiv ID:** 2612.36100 | [PDF](https://arxiv.org/pdf/2612.36100v1)

**作者:** Wenbo Wu `[一作]` (University of Southampton), George Konstantinidis `[通讯]` (University of Southampton)

**关键词:** `Multiagent Systems` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text`

基于大语言模型的多智能体系统在部署过程中往往会出现性能下降，而诊断故障根因十分困难，因为不同类型的故障——例如智能体缺乏资源、协议执行错误或交接失败——可能产生完全相同的失败结果。为解决这一问题，作者提出了一种贝叶斯诊断框架，该框架通过对比参考任务执行与审计任务执行，利用多种证据来源（包括经校验的成员答案、执行一致性以及交付记录），而非仅依赖最终的团队结果。该框架采用联合模型，在智能体、协议和兼容性三个层面上将参考可靠性与新出现的性能退化区分开来，同时对两者的不确定性进行建模，并将估计的性能下降与范围检查和重复信号控制相结合，以给出故障层面的诊断结论，在证据不足时选择弃权。在代码生成和数学推理任务中引入受控故障的实验表明，与证据匹配的统计检测器以及两种"LLM即评审"评估方法相比，该框架取得了更高的故障层面诊断准确率，并产生了更少的越范围告警。

---

## 218. ORBIT: Exact Symmetry Reduction for Distributed Training Simulation

**arXiv ID:** 2612.36121 | [PDF](https://arxiv.org/pdf/2612.36121v1)

**作者:** Zhan Song `[一作]` (University of Maryland), Cunxi Yu `[通讯]` (University of Maryland)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

面向消息级的分布式训练模拟器需要为每个秩（rank）重放一份轨迹，其开销随所模拟集群规模的增大而增长。ORBIT 的做法是在模拟开始之前寻找对称性——即保持每个程序以及每个消息延迟不变的秩置换；被同一对称性映射到彼此的各秩会在相同时刻行动，因此 ORBIT 只保留其中一个代表秩，并以解析方式计算出被省略秩的消息本应在何时到达。作者给出了一个定理，并在 Lean 4 中针对模拟器的形式化模型完成了机械化证明：只要消息延迟不依赖于流量、且模拟器对所有秩一视同仁，则每个被保留的秩所观察到的定时事件都与完整运行时完全一致。在一个基于 ASTRA-sim 2.0 构建的实现中（并对其进行了扩展，以打破同一秩内的平局），ORBIT 在全部 664 组对比测试中都复现了完整运行的完成时间，其中包括 187 个若朴素地按每个流水线级只模拟一个秩就会得到错误结果的情形。在其默认归约规则下，对 4,096 个秩的 468 种设计而言，轨迹生成与模拟加在一起所需时间减少了 92 倍，归约后的运行所需内存中位数减少了 72.8 倍。

---

## 219. CoRePo: Co-optimized Refinement Poisoning Attacks on Sequential Recommenders

**arXiv ID:** 2612.36097 | [PDF](https://arxiv.org/pdf/2612.36097v1)

**作者:** Tao Jin `[一作]` (Zhejiang University of Technology), Xin Zheng `[通讯]` (RMIT University)

**关键词:** `Cryptography and Security` `Recommendation System` `Adversarial Attack` `Optimization` `Safty and Privacy` `Sequential`

针对序列推荐系统的投毒攻击通过在训练数据中注入恶意用户画像来提升目标物品的推荐效果，而现有的自回归方法（即利用面向目标的下一物品预测来训练代理生成器）存在两方面局限：一是生成器训练过程中过于严苛的面向目标的目标函数会扭曲所学到的偏好结构，产生不真实的投毒序列；二是生成过程中反复选取相似的高分物品，导致投毒画像同质化，从而削弱了攻击的隐蔽性与有效性。为解决这些问题，作者提出了协同优化精炼投毒方法（CoRePo），它包含两个组成部分：偏好约束的目标生成优化，将生成器与推荐目标以及一个松弛的带宽约束攻击目标联合训练，在保证合理的下一物品选择的同时限制对已学习偏好的破坏；以及可控候选精炼，该方法结合了序列间频率惩罚、表示距离重排序和目标感知的有效性过滤，以降低画像同质化程度，并在更广泛的用户偏好群体中推广目标物品。在三个真实数据集上的实验表明，在仅可观测10%用户交互序列的情况下，CoRePo在目标物品HR@10上相较最强基线取得了48.81%的平均相对提升，同时对真实用户的推荐性能仅有边际影响。

---

## 220. Neuro-Symbolic LLM Agents for Social Deduction Games: Belief Tracking under Deception

**arXiv ID:** 2612.36094 | [PDF](https://arxiv.org/pdf/2612.36094v1)

**作者:** Chenyuan Zhang `[一作]` (Monash University), Mor Vered `[通讯]` (Monash University)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

社会推理类游戏要求在不确定性与欺骗条件下进行推理和决策，然而现有的基于大语言模型（LLM）的智能体以及神经符号智能体虽然能够追踪隐藏角色上的信念，却只能通过提示、启发式规则或针对单一游戏训练的策略来选择行动，而非基于其信念进行原则化的规划。本工作将此类游戏形式化为部分可观测随机博弈，并从单个受控智能体的视角出发，为其他参与者建立对手模型，从而将该问题归约为一个关于隐藏角色的POMDP，使智能体能够在其信念上进行规划，由此产生了作者所称的首个将LLM与符号推理原则性地整合到社会推理类游戏中的推断与行动选择框架。在提出的架构中，LLM提供每个对手行动的似然，一个符号化追踪器将这些似然转换为角色上的显式后验分布，同一似然又驱动一个规划器选择信息收集型行动，同时每位玩家的贝叶斯画像可在反复交手时调整对手模型。在《豆腐王国》和《抵抗组织》两款社会推理类游戏上的评估表明，该智能体优于仅使用LLM的基线和神经符号基线；在给定相同信念的条件下，信念引导的规划比LLM选出更优的行动；跨游戏迁移的画像进一步带来大幅性能提升。

---

## 221. ARTISAN: Unlocking LLM Kernel Optimization on Hardware Agents Have Yet to Master

**arXiv ID:** 2612.36066 | [PDF](https://arxiv.org/pdf/2612.36066v1)

**作者:** Yufan Du `[一作]` (University of California, Los Angeles), Jason Cong `[通讯]` (University of California, Los Angeles)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text`

随着AI加速器不断演进，实现其性能潜力的软件也必须相应发展。尽管大语言模型智能体能够自动化内核优化，但其在特定加速器上的有效性取决于关于优化什么以及如何实现的硬件专有知识。作者提出了ARTISAN系统，该系统通过在少量专家内核上进行实践来获取这类硬件专有知识，且无需更新模型权重；ARTISAN并非简单模仿专家实现，而是通过考察专家输出与智能体输出之间的差异来识别被遗漏的优化决策，度量这些决策在真实硬件上的效果，并通过独立的编写者尝试来验证由此产生的诊断工具与优化指南。在40个未见过的Trainium 2内核上，ARTISAN在全部内核均通过验证的前提下，相比学术基线实现了1.16至3.43倍的加速，并展现出对Trainium 3以及Tenstorrent Wormhole和Blackhole架构的适应性。与厂商编译器相比，ARTISAN在Trainium 2上实现1.58倍加速，在Trainium 3上实现1.71倍加速，并将四种现有的智能体优化框架提升了1.39至3.41倍。

---

## 222. What Happens to Achievement Rates When Games Join PlayStation Plus or Xbox Game Pass?

**arXiv ID:** 2612.36059 | [PDF](https://arxiv.org/pdf/2612.36059v1)

**作者:** Haewoon Kwak `[一作]` `[通讯]` (Indiana University Bloomington), Haewoon Kwak (Indiana University Bloomington)

**关键词:** `Human-Computer Interaction` `Data-Centric Learning` `Tabular` `Time Series`

在PlayStation和Xbox等平台上，成就完成率常被视为游戏本身的稳定属性，但实际上它反映的是平台在某一给定时间点已统计到的账户构成情况。作者利用互联网档案馆（Wayback Machine）的19,100余次网页快照，将进入两种订阅服务——PlayStation Plus和Xbox Game Pass——的游戏与配对对照组进行比较，不过由于存档与配对的限制，570款关联的PlayStation付费游戏中仅有131款可用。对于52款首次进入订阅服务的游戏（该分析框架是在初步探索性分析之后界定的），其完成率变化为−7.10个百分点，相对于基线下降35%；在全部131款游戏中，完成率变化为−3.36个百分点。这一下降出现在游戏进入订阅服务后的90天内，在游戏退出该服务后仍然持续，且对于玩家最常获得的成就而言降幅较小；规模较小的Xbox重复分析在方向上与此一致。由于成就无法被撤销获得，作者认为完成率的下降意味着新增账户的成就达成水平低于此前玩家。这些准实验性的关联结果提示，使用成就完成率作为难度或参与度指标的研究，应当报告每一完成率所对应的账户总体、观测日期以及游戏目录的变动历史。

---

## 223. Stage-adaptive versus single-prompt large language model counseling service with the same persona prompt under two conversation models in a public kiosk service

**arXiv ID:** 2612.36090 | [PDF](https://arxiv.org/pdf/2612.36090v1)

**作者:** NEXV AI Team `[一作]` (NEXV), June Christoph Kang `[通讯]` (Korea University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

大语言模型心理咨询服务通常依赖单一固定提示词运行，该提示词并不包含对话所处阶段的任何表征，而由服务端保存并反馈给模型的阶段状态是否会改变对话过程、以及由此产生的差异究竟源于架构还是底层模型，目前尚不清楚。作者分析了2025—2026年部署于韩国公共场所的AI心理咨询亭Weromy的8,416个自由对话会话，比较了三种使用相同人格提示词的部署方式：Orange-public（单一提示词，GPT-4o；1,486个会话），以及一种名为"四阶段深度对话"（FSDD）的阶段自适应架构——其中由服务端保存的进展评分会在每一轮重新注入模型，分别运行于GPT-4o（FSDD-4o；63个已完成会话）和GPT-5.1（FSDD-5.1；1,107个会话）；FSDD-4o与Orange-public的对比固定了模型，FSDD-4o与FSDD-5.1的对比则固定了架构。结果指标包括话语长度、词汇效价、分类器评定的情感（主要指标为KOTE负面情感）、通过Cliff's delta在各年龄层内测量的AI回复特征，以及两个较大队组的会话持续性。用户在FSDD-5.1下并未停留更久。在模型固定为GPT-4o时，阶段自适应架构下的用户写下了更长的话语（青少年delta为0.45，成人为0.52），并表现出更高的负面情感（0.43、0.71）和痛苦程度（0.36、0.59）；模型间的对比幅度较小（负面情感0.25，95%置信区间−0.02至0.53；0.47），且在成人组中被架构间的对比所超过（0.25，0.13–0.38）。在对话语长度进行调整后，情感差异依然存在但有所减弱，而回复长度的差异主要取决于模型。作者得出结论：在人格提示词保持不变的情况下，阶段自适应架构在两种模型下均与更负面、更痛苦的话语相关，并在GPT-4o下与更长的话语相关，但与更长的会话时长无关；作者同时指出，GPT-4o组样本量小且由服务方选择，而在无人值守的咨询亭中，更负面的语言究竟代表获益还是风险，无法仅凭日志数据加以判定。

---

## 224. Design, Development, and Preliminary Validation of a Novel 9-DOF Hybrid Manipulator for High-Throughput Agricultural Operations

**arXiv ID:** 2612.36126 | [PDF](https://arxiv.org/pdf/2612.36126v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Object Detection` `Robotic Intelligence` `Optimization` `Image` `Agriculture Related`

为应对在茂密作物冠层内集成多机械臂以实现高通量农业作业的难题，本研究提出并开发了一种新型九自由度混联机械臂系统，并在实验室条件下对其进行了评估。该系统由一个共用的三自由度笛卡尔龙门机构与两条紧凑型三自由度微型臂组成，每条微型臂包含两个转动关节和一个伸缩移动关节，使机械臂能够从龙门架的同一位置同时触及不同深度的相邻目标。该系统集成了Denavit-Hartenberg运动学模型与解析逆运动学求解、YOLO11n目标检测、立体视觉与运动控制，并配备了任务规划器，用于识别可从同一龙门位置触及的目标对并协调其执行顺序。在三组实验室精度测试中，末端三维定位的平均误差为8.49毫米，86.7%的单次伸展和73.3%的成对伸展在三个坐标轴方向上均满足预设的±10毫米容差要求。在涉及四种布局、39个目标位置的时间实验中，双臂作业将总完成时间由797.4秒缩短至480.0秒（与单臂顺序作业相比），完成时间减少39.8%，目标触及吞吐量提升66.1%。上述结果表明，在共用龙门机构上配置紧凑型微型臂，无需重复设置全尺寸定位结构即可提高触及吞吐量，为能够在茂密作物冠层中接近相邻果实的多臂农业机器人奠定了基础。

---

## 225. Polynomial-Time Algorithm for 3-Coloring of Circle Graphs

**arXiv ID:** 2612.36119 | [PDF](https://arxiv.org/pdf/2612.36119v1)

**作者:** Bartłomiej Lewandowski `[一作]` `[通讯]` (Max Planck Institute for Informatics), Bartłomiej Lewandowski (Max Planck Institute for Informatics)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究了圆图（circle graphs）的3-着色问题，圆图是由圆上的一组弦的交点所定义的图。作者给出了一个确定性多项式时间算法，该算法要么为给定的圆图找到一个正常的3-着色，要么正确判定这样的着色不存在。

---

## 226. CHIME: Camera-Controllable Egocentric Interaction Generation via Dynamic Positional Warping

**arXiv ID:** 2612.36132 | [PDF](https://arxiv.org/pdf/2612.36132v1)

**作者:** Zhufeng Xu `[一作]` (Institute of Computing Technology, Chinese Academy of Sciences), Lin Gao `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Image` `Video` `Sequential` `Benchmark`

CHIME 针对第一人称视频生成中相机运动与手-物交互共同改变物体在画面中出现位置的难题展开研究。给定一张初始图像、三维手部轨迹和一条目标相机路径，该方法将手部运动表示在一个统一的参考坐标系中，并预测初始图像中可见的点在交互过程中如何移动；随后将这些预测点投影到目标视角，以更新参考标记（reference tokens）的位置编码，使视频生成器能够在同时考虑场景运动与相机运动的位置上利用初始外观信息。场景预测器与视频生成器通过重建损失、时序对应损失和几何损失进行联合训练。在 EgoVid 和 EgoDex 基准上，CHIME 在参与评测的方法中取得了最优的成对重建分数、最低的对齐关节误差和最低的相机误差。在跨场景迁移实验中，它取得了最低的手部误差和旋转误差，并在感知视频质量方面排名第二。对于自由相机生成，该方法能够在遵循新相机路径的同时，与所请求的手部运动保持较高的一致性。

---

## 227. Does Reinforcement-Learned Reasoning Make LLM Rerankers Generalise? A Reproducibility Study of Rank-R1

**arXiv ID:** 2612.36112 | [PDF](https://arxiv.org/pdf/2612.36112v1)

**作者:** Anpu Li `[一作]`, Wenhe Li `[通讯]`

**关键词:** `Information Retrieval` `Retrieval` `Reinforcement Learning from Human Feedback` `Hyperparameter Search` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

这项可复现性研究重新考察了 Rank-R1 的结论。该方法使用组相对策略优化（GRPO）训练集合式（Setwise）大模型重排序器，使其在挑选最相关文档之前先进行推理；原作者报告称，GRPO 在域内仅用一小部分训练数据即可达到与监督微调（SFT）相当的效果，并且在推理密集型检索任务上泛化更好，其中 14B 模型在 BRIGHT 上超过了基于 GPT-4 的列表式重排序器。作者利用公开的代码与检查点，在单张 24 GB 消费级 GPU 上，额外考察了原研究未予报告的一些变异来源——比较中的文档顺序、代码修订、推理服务器默认设置以及第一阶段检索设置——并检验相关结论能否推广到原工作发表之后推出的两个基准：TEMPO（时间推理）和 RECOR（对话式推理）。支撑原研究两项结论的 GRPO 与 SFT 对比确实可以复现：在域内，公开检查点之间的 nDCG@10 差异在 0.03 以内；在 BRIGHT 上，14B GRPO 模型比 SFT 高出 0.040（原文报告为 0.038），不过原文自身的零样本结果只将这一差距的约三分之一归因于强化学习训练。然而，在 7B 规模下，域内究竟是 GRPO 还是 SFT 更优会随随机打乱种子以及论文的两个公开版本而变化，而由于测试查询仅有 43 条和 54 条，即便使用十个种子，这些差异仍无法得到澄清。在较新的基准上，GRPO 在时间推理查询或 RECOR 新增的对话式领域上相较 SFT 并无优势；其优势仅限于 RECOR 中源自 BRIGHT 的领域，在这些领域里 SFT 模型的表现低于 BM25，且常常退化为选择首个呈现的文档。

---

## 228. Do Neurons Stay Clean When a Language Model Becomes a Retriever?

**arXiv ID:** 2612.36120 | [PDF](https://arxiv.org/pdf/2612.36120v1)

**作者:** Benyu Zhang `[一作]` (Meta), Jun Xiao `[通讯]` (Meta)

**关键词:** `Artificial Intelligence` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Auto Encoder` `Text`

本文研究了当大语言模型被微调为检索器后，其单个神经元是否仍然具有可解释性。研究采用了 Cammarata 等人（2026）提出的神经元解释测试：由模型生成对某个神经元的解释，再由测试者据此构造应当激活该神经元的样例以及不应激活的"近似反例"，若真正例激活该神经元的强度多于近似反例，则该解释视为通过。作者将这一测试应用于同一谱系中的三个 300 亿参数模型：一个基础语言模型、由它微调得到的文本编码器，以及在一个公开短视频历史上微调、并可选地施加指令引导的检索器。他们发现，按该测试标准，经过检索训练后神经元与基础模型中一样几乎保持"干净"，即单个神经元的可解释性在很大程度上得以保留。然而，并不存在一小组在所有用户之间共享的神经元能够解释检索器在精度上的提升，这表明检索器的决策分散在大量神经元上，而非集中于少数几个。此外，尽管检索器输出端的偏移在按类别划分时是低维的——十个稀疏自编码器特征即可恢复 90% 的增益，而另一位用户的平均偏移可恢复 93%——但这并未转化为一个能在用户之间泛化的小规模可解释神经元集合。总体结论是：尽管大多数被采样的神经元在个体层面仍保持干净且可解释，检索器的决策机制以许多神经元相互组合的方式运作，难以用简单的、跨用户共享的神经元层面解释来刻画。

---

## 229. SpeechDecisionBench: Evaluating Structured Decisions from Speech

**arXiv ID:** 2612.36113 | [PDF](https://arxiv.org/pdf/2612.36113v1)

**作者:** Zefang Liu `[一作]` (Capital One), Shi-Xiong Zhang `[通讯]` (Capital One)

**关键词:** `Computation and Language` `Classification` `Data Synthesis` `Data-Centric Learning` `Large Language Model` `Audio` `Text` `Benchmark`

语音系统正日益被期望能够依据语音采取行动，而不仅仅是将其转写为文本，然而现有的大多数语音基准测试关注的是识别、情感或质量，而非系统必须输出的结构化决策。为弥补这一空白，本文提出了 SpeechDecisionBench——一个完全合成的、可组合的语音到决策基准，它将口语音频与一个预设问题映射为三类结构化决策之一：二元判断、选项选择或等级评分。每个基准条目均由采样得到的配置参数组装而成，用以确定其决策类型、难度和语音条件，并通过一个"加固循环"将条目打磨成难度梯度，从而生成难度更高的 SpeechDecisionBench-Challenge 子集。该基准提供统一接口，可对音频-语言模型以及"先转写再决策"的流水线进行评测，报告总体决策得分以及按决策类型和配置维度划分的细分结果。作者报告称，领先系统在完整测试集上得分较高，但在 Challenge 子集上仍有较大提升空间；且难度更多取决于决策内容本身——例如状态追踪、较大的选项集合以及可能的等级评分——而非所呈现的声学条件。

---

## 230. Agentic Optimization for Hardware-Aware Large Language Model Compression

**arXiv ID:** 2612.36110 | [PDF](https://arxiv.org/pdf/2612.36110v1)

**作者:** Yingbing Huang `[一作]` (University of Illinois Urbana-Champaign), Deming Chen `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Artificial Intelligence` `Compression` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了大语言模型压缩中权重量化、低秩键值表示与稀疏注意力联合优化的难题——模型质量与推理效率之间的权衡关系会随模型、工作负载和部署目标的不同而变化。作者提出了智能体压缩优化器（Agentic Compression Optimizer, ACO），它利用大语言模型的引导能力，依据实测反馈决定下一步搜索方向，随后以确定性地选取满足兼容性约束的压缩策略；由于规划器选择的是搜索方向而非具体配置取值，其动作空间不会随搜索空间增长而膨胀，同时一个共享注册表编码了可用设置、兼容性约束和评测后端，以支持多样化的压缩方法与工作负载。作为一个结合权重量化、低秩KV压缩和BLASST稀疏注意力的案例研究，作者在Qwen3-8B、Llama-3-8B和GPT-OSS-20B上、于8K与32K上下文长度条件下，将ACO与穷举测量得到的最优解（oracle）进行对比，且每种方法仅按不同策略的评估次数计费。在主要的Qwen3-8B实验中，ACO在每一次运行中都恢复了全部四个帕累托最优策略，而所用GPU时间仅为完整测量整个搜索域所需时间的19%；在五种模型与上下文设置下，它找到的可行且接近最优的策略数量均多于多目标贝叶斯优化（MOTPE）和基于提示的大模型优化（OPRO）。每次大模型调用评估四个策略可使规划器调用次数和token用量减少75%，且不降低策略恢复性能；对于32K上下文下的GPT-OSS-20B，所选策略在满足留出准确率约束的同时将预填充延迟降低了29.9%。

---

## 231. Perturbed Visual Keys and Values as a Contrastive Reference for Multi-Image Reasoning

**arXiv ID:** 2612.36105 | [PDF](https://arxiv.org/pdf/2612.36105v1)

**作者:** Yiyang Liu `[一作]` (University of Missouri--Kansas City), Cheng Han `[通讯]` (University of Missouri--Kansas City)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

本文研究了在多图像推理任务中，跨图像交互如何塑造多模态大语言模型（MLLMs）用于生成的视觉表征，并通过控制文本查询如何跨图像关注与聚合视觉信息的视觉键（Key）和值（Value）来考察这种交互。作者观察到，跨图像交互会同时改变键和值两个组成部分，而屏蔽其中任一变化都会降低准确率。通过将后部图像的键和值描述为沿由前部图像所定义方向的系数，他们发现跨图像交互会使其中更多的系数变为负值，而移除或反转当前表征中的负向重构项会逐步削弱对正确答案的支持。该性能退化机制被用于构建两种无需训练的推理时方法——键扰动对比解码（K-PCD）与值扰动对比解码（V-PCD），二者将原始预测与内部扰动后的视觉分支进行对比。在来自三个模型家族的七个模型和四个多图像基准上的评估表明，K-PCD 与 V-PCD 取得了两个最高的平均准确率，并在其中三个基准上的跨模型平均准确率优于当前最先进的基线方法。

---

## 232. Within-Day Movement of Wildfire Ignition Risk: A Forecast-Driven Detection and Intensity Framework

**arXiv ID:** 2612.36067 | [PDF](https://arxiv.org/pdf/2612.36067v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Tabular` `Time Series`

野火起火风险预报通常以单日一张图的形式发布，与按小时调度的应急响应资源在时间尺度上存在错位，且一般被孤立解读，未与起火后可能达到的强度相联系。为弥补这些不足，本研究构建了一个由预报驱动的亚日尺度（sub-daily）框架，将起火风险分解为四个6小时时段，并与一张静态的起火强度表面相配对。探测模块采用XGBoost模型，输入为提前一天的HRRR（高分辨率快速更新同化系统）天气预报以及地形、可燃物、人类可达性和日历等特征，对每个时段内首次卫星火点探测的可能性进行栅格排序；强度模块则估算某一栅格若起火将产生的火辐射功率；并通过双变量局部空间关联分析将两个表面联系起来。将该框架应用于得克萨斯州，使用2022至2026年的GOES首次火点探测数据进行验证，结果表明：在全州样本上，在每一个被标记的预算水平下，亚日尺度模型都比单日模型捕捉到更多火灾；风险表面在一天之内会发生移动，超过半数的六边形网格至少在某个时段改变了其聚类类别。机制分析显示，地形与人类可达性特征贡献了模型的主要探测能力，而"一天中的小时"先验则驱动着风险表面在日内的移动；被漏报最多的火灾集中在夜间以及预报有闪电的日期。通过将"火灾发生在何处"与"其燃烧强度和时间如何"分离开来，该框架旨在帮助决策者预先部署扑火队伍、合理安排巡查时机，并识别在哪些区域预报结果值得信赖或需要补充信息。

---

## 233. SWMM-ACE: An Agent-Centric Modelling Environment for Urban Drainage Systems

**arXiv ID:** 2612.36099 | [PDF](https://arxiv.org/pdf/2612.36099v1)

**作者:** Yue Zheng `[一作]` (Zhejiang University), Tuqiao Zhang `[通讯]` (Zhejiang University)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Large Language Model` `Agentic AI`

本研究探讨了大型语言模型（LLM）智能体与软件环境之间建模职责的划分方式如何影响城市排水模型校准与设计优化的可靠性，并指出传统软件是为人机交互而设计的，由工程师负责管理输入调整和验证检查。作者提出了SWMM-ACE，即面向智能体的雨水管理模型环境（Agent-Centric Environment for the Storm Water Management Model），其中智能体通过一个四层式的智能体—计算机接口来指定对径流参数或排水设施的预期变更，该接口将决策转化为一致的模型输入、分析模拟响应、比较备选模型版本，并对提交所选版本进行验证。在Astlingen排水网络上针对六项任务和11种LLM配置开展的评估表明，在采用相同搜索算法的情况下，SWMM-ACE与使用预定义工具的工作流分别在22次运行中实现了13次和14次成功校准，说明二者校准性能相当。然而在设计优化方面，SWMM-ACE达成水力目标的频率低于预定义工具工作流（44次运行中分别为30次和33次），但在达成目标的设计中，SWMM-ACE的成功提交与独立评估通过率高出许多（30次中23次，即76.7%），而预定义工具工作流仅为33次中3次（9.1%）。这些结果表明，当单次模型修改会影响多个相互依赖的约束条件时，将工程关系与验证检查嵌入智能体—计算机接口尤为有价值，不过结果也显示，单纯的目标达成频率可能更有利于较为简单的工具配置。

---

## 234. Inverting Heat with a Physics-Driven Residual RNN: Bayesian Estimation via RML

**arXiv ID:** 2612.36084 | [PDF](https://arxiv.org/pdf/2612.36084v1)

**作者:** J. Nagoor Kani `[一作]` `[通讯]`, J. Nagoor Kani

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential` `Physics Related`

逆热传导问题（IHCPs）涉及从含噪声的温度测量数据中估计未知的边界条件或材料属性。虽然贝叶斯推断能够量化此类估计的不确定性，但通常需要大量正向模型计算。为降低这一计算代价，作者将三个组成部分相结合：一是截断的Karhunen-Loève（K-L）展开，用少量系数表示未知函数；二是物理驱动的深度残差循环神经网络（DR-RNN），其各层遵循隐式时间积分格式的残差构造，且第一层以Newton矩阵初始化，从而作为热传导模型的快速代理；三是随机极大似然（RML）方法，将后验采样转化为一系列独立的优化问题，并利用该代理模型求解，从而生成后验估计的集合。该框架在三个一维问题上进行了测试：时变边界热流的估计、具有温度相关扩散率介质中时变对流换热系数的估计，以及空间变化扩散率场的重构。代理模型仅需十个正向模拟即可训练完成，且在全部三个算例中，后验均值估计均能复现参考剖面的主要特征——包括训练过程中未见过的剖面——预测温度与测量值在噪声水平上一致。研究表明，阶跃型剖面和弱约束区域最难恢复，集合在这些区域表现出更大的不确定性。结果证明，该方法能够在重构未知边界量和材料场的同时提供量化的不确定性。

---

## 235. Moran-Guided Pyramid Spatio-Temporal Graph Network for Multilevel Virtual Activity Forecasting on Web Map

**arXiv ID:** 2612.36061 | [PDF](https://arxiv.org/pdf/2612.36061v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Convolutional Neural Network` `Graph` `Time Series`

网页地图交互（如平移、缩放和搜索）会产生大量瓦片请求，这些请求反映了群体的空间关注度，而跨多个缩放级别预测此类请求对于虚拟活动分析和地图服务优化均具有价值。现有时空模型很少利用网页地图瓦片的确定性层级结构，也很少显式建模时变的空间自相关性，因此本工作提出了MP-STGNet——一种用于多层级OpenStreetMap瓦片访问预测的莫兰引导金字塔时空图网络。该模型利用全局和局部莫兰指数刻画每个历史窗口内的空间聚集特征，并以此调制节点表示与图传播过程；同时通过门控式跨尺度特征融合引入相邻缩放级别之间原生的四叉树父子关系，且无需假设瓦片访问量在各层级间守恒；时间动态则被分解为原始、趋势、周期和残差分量，并采用膨胀因果卷积与多阶图传播进行建模。基于罗马、米兰、维也纳、旧金山和首尔五个城市共329天的观测数据（覆盖缩放级别14至17）的实验表明，MP-STGNet在全部五个城市中均取得最低RMSE，并在其中四个城市中取得最低MAE，相较于最强基线模型，MAE和RMSE平均分别下降3.20%和5.20%。消融实验结果表明，莫兰引导能带来更为一致的跨城市收益，而金字塔融合的效果则更依赖于具体城市和尺度。

---

## 236. Multi-Dimensional Weighted Agreement

**arXiv ID:** 2612.36045 | [PDF](https://arxiv.org/pdf/2612.36045v1)

**作者:** Jonathan Serrano-Pérez `[一作]` (Universidad Autónoma de Tlaxcala), Carlos del Burgo `[通讯]` (Instituto de Astrofísica de Canarias)

**关键词:** `Machine Learning` `Data-Centric Learning` `Graph`

本文研究了众包环境下当标签以层次化结构组织时标注者间一致性度量的难题。作者提出了多维加权一致性度量（Multi-Dimensional Weighted Agreement，MDWA），该度量在逐样本（per-instance）的基础上对标注者一致性进行打分，同时考虑标签的层次结构，从而可用于筛选高置信度样本或剔除低置信度样本。MDWA的一个关键机制是能够同时捕捉层次结构内部节点上的一致性与不一致性，这一特性分别对应于树形结构和有向无环图结构。作者在两个真实数据集上将MDWA与仅考虑叶节点的一致性函数进行了比较，结果表明MDWA在刻画标注者之间的一致性方面更为优越。

---

## 237. LEAH: Jointly Training LLM Agents to Act and Revise Their Harness

**arXiv ID:** 2612.36154 | [PDF](https://arxiv.org/pdf/2612.36154v1)

**作者:** Jiangweizhi Peng `[一作]` (University of Minnesota), Mingyi Hong `[通讯]` (University of Minnesota)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

LLM 智能体依赖于一种框架（harness）来组织其上下文并调节工具与环境的交互，但现有方法大多只优化模型或只优化框架而将另一方固定不变，且由此得到的框架在整个任务过程中施加的是统一的指导。LEAH 通过联合训练智能体在执行过程中决定何时以及如何修改其框架，并在所得框架下采取环境动作来解决这一问题，其采用分层强化学习，使用各自独立的优势估计：一种为框架修改的下游执行效果赋予信用，另一种则在相应框架上下文的条件下评估环境动作。在三个智能体基准测试中，LEAH 均优于固定框架下的训练以及无分层信用分配的联合训练，在 ALFWorld 上取得 96.43% 的成功率，在 AppWorld Test-Normal 上取得 65.48 的任务目标完成分数，在 MedAgentGym 上取得 76.04% 的成功率。进一步分析表明，联合的分层训练促使模型与其框架协同适应，框架修改变得更相关、更具可操作性，而模型在执行过程中也更能充分利用这些修改。

---

## 238. Flight-Aware Pricing for Voltage Stability Margin Support in Low-Altitude Aircraft Charging Networks

**arXiv ID:** 2612.36236 | [PDF](https://arxiv.org/pdf/2612.36236v1)

**作者:** Ziqi Zhang `[一作]` `[通讯]` (Nanjing University of Aeronautics and Astronautics), Ziqi Zhang (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Computer Science and Game Theory` `Optimization` `Benchmark`

本文研究了配电系统运营商如何在将充电决策权留给机队运营商的前提下，对电动飞行器充电的电压稳定裕度影响进行定价。电网运营商估计各垂直起降场（vertiport）处有功功率充电和无功功率对负荷裕度的灵敏度，而机队运营商则在飞行时间窗口、备选航线和逆变器容量限制的约束下安排充电计划。在一个包含四个垂直起降场的基准算例中，通过对有功功率、无功支撑和预留逆变器容量进行定价，最小估计裕度从0.9146提升至1.1577，超过了1.08的目标值，同时满足了所有任务的能量需求。在一个33节点馈线系统中，机队在有功功率价格信号作用下将约58%的充电需求转移至电网更强的场站，所得裕度为0.7381，而采用固定充电场站方案在同一价格下仅为0.6488。在所选的39个压力工况中，单次切分定价程序在9个工况中满足裕度目标，而自适应两次切分定价程序在29个工况中成功达标，表明在变化的压力条件下，响应性更强的定价机制具有明显优势。

---

## 239. Vision-Language-Action Models are Inherent Verifiers: Test-Time-Scaling via Likelihood-Based Visual Prompting

**arXiv ID:** 2612.36153 | [PDF](https://arxiv.org/pdf/2612.36153v1)

**作者:** Donghwan Kim `[一作]` (Korea Advanced Institute of Science and Technology), Tae-Kyun Kim `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Prompt Engineering` `Vision Language Model` `Vision-Language-Action Model` `Diffusion model` `Flow-based Model` `Image` `Text` `Multimodality`

本文针对现有视觉-语言-动作（VLA）模型测试时扩展方法要么需要训练外部验证器、要么仅适用于自回归动作解码器的局限，提出了基于似然的视觉提示方法（LVP）——一个无需训练、无需验证器的框架，证明通用VLA策略可作为其自身固有的验证器。LVP通过视角感知的动作投影将候选动作映射到二维图像空间，将未来轨迹和夹爪位姿以结构化视觉提示的形式叠加，进而将动作验证重构为一个评估型视觉问答任务：提示VLA在多级量表（如从"差"到"优"）上对候选动作进行评分，并利用模型内部的条件词元似然计算期望动作质量分数以完成排序。为降低处理多样本视觉提示的计算开销，作者还引入了一种注意力引导的词元剪枝机制，通过利用动作提议阶段生成的注意力图，在验证阶段动态丢弃与任务无关的视觉词元。实验表明，LVP在多种仿真和真实世界基准上均能提升自回归以及基于扩散/流匹配的VLA模型性能。

---

## 240. ProcEvo: Self-Evolving Multi-Agent Orchestration via Process-Guided Attribution

**arXiv ID:** 2612.36225 | [PDF](https://arxiv.org/pdf/2612.36225v1)

**作者:** Mingyu Li `[一作]` (University of Science and Technology of China), Hui Xiong `[通讯]` (Thrust of Artificial Intelligence, The Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Text` `Sequential` `Benchmark`

基于大语言模型的多智能体系统日益依赖可学习的编排机制来协调各类专职智能体以完成复杂任务，而自进化编排旨在从累积的执行经验中改进编排策略，这使得对过往轨迹进行有效的信用分配变得至关重要。其核心挑战在于：单一的任务级或轨迹级结果无法区分一次执行中各个智能体状态转移的异质性影响，因为执行过程中可能同时包含有益、冗余和有害的步骤；而考察局部状态变化虽能提供更细粒度的信息，但仅凭状态变化本身并不能揭示某一转移是否构成了有意义的进展，因为重复操作或缺乏依据的推理同样可能改变执行状态。为解决这一问题，本文提出了ProcEvo框架，用于实现自进化的多智能体编排。该框架执行转移级的过程归因：首先比较每次智能体调用前后的任务状态以估计其局部效果，随后借助外部大语言模型提取面向具体任务实例化的检查清单证据——运用相关性、一致性、有据可依性和推进性四项准则对该证据进行评估——最终将所得的过程证据转化为转移级的过程信用，并结合终端监督信号来优化可学习的编排器。在MMLU-Pro、GSM-Hard和GPQA Main的评测子集上，ProcEvo取得了72.76%的平均准确率，而表现最佳的对比基线的平均准确率为67.47%；组件消融实验与过程级分析进一步凸显了通过任务状态比较进行进展估计与检查清单验证二者各自独特且互补的作用。

---

## 241. EmoLongBench: Evaluating Emotional Support Across Long Conversations

**arXiv ID:** 2612.36213 | [PDF](https://arxiv.org/pdf/2612.36213v1)

**作者:** Yuxiang Chu `[一作]` (Shanghai DZP Intelligence Technology Co., Ltd.), Erjun Xiao `[通讯]` (Shanghai DZP Intelligence Technology Co., Ltd.)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

评估大语言模型的情感支持能力需要真实、持续的交互，然而现有基准主要依赖不足十轮的短对话，难以刻画现实情感支持的复杂性。为填补这一空白，本文提出了EmoLongBench——一个通过多轮交互评估长程情感支持的动态基准，单次会话最多支持120轮，从而能够系统评估大语言模型的上下文理解能力与持续情感支持能力。其中一个关键组件是基于画像的用户模拟器，它能够保持人设一致性、实现信息的渐进式披露，并根据支持者的行为动态更新用户状态。大量实验表明，大多数受评估模型随着对话推进所提供的以人为中心的支持逐渐减少，且各模型在维持交互投入和适应用户反馈方面的能力存在显著差异。

---

## 242. Weight-Space Programming as Knowledge Editing: An Exploratory Study of Agent Strategies

**arXiv ID:** 2612.36214 | [PDF](https://arxiv.org/pdf/2612.36214v1)

**作者:** Nikolai Bolik `[一作]` (Heidelberg University), Artur Andrzejak `[通讯]` (Heidelberg University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

在Takehi等人（2026）的研究基础上——该研究表明前沿语言模型无需基于梯度的训练即可读取并编辑小型网络的权重——这项探索性研究考察了智能体在将权重空间编程应用于知识编辑任务时采用哪些策略，该任务拥有成熟的评测基准与方法。作者首先考察通用的权重读取能力是否仅在新近模型中才出现，随后让智能体在沙箱环境中执行无梯度编辑，目标包括改变Pythia-14M的下一词预测以及在GPT-2 XL中插入反事实事实。尽管智能体被声称具备读取权重的能力，但它们在很大程度上仍退回到从自身参数化知识中检索到的编辑方法，而非根据在模型中观察到的内容推导出新颖的构造方式。作者将智能体最具新颖性的构造归纳为一种通用的编辑方法，该方法在减少附带改变的同时达到了与ROME相当的编辑效果，不过智能体那些更为奇特的机制只能实现部分迁移。

---

## 243. Beyond Incremental Trajectory: Diffusion Policy for Visual Navigation Centered on Absolute Trajectory Representations

**arXiv ID:** 2612.36216 | [PDF](https://arxiv.org/pdf/2612.36216v1)

**作者:** Yuan Ding `[一作]` (Xidian University), Quan Wang `[通讯]` (Xidian University)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Representation Learning` `Diffusion model` `Image` `Sequential`

视觉导航要求根据机载视觉观测持续闭环地生成安全、连贯且可执行的轨迹，而现有基于扩散的导航策略通常生成运动增量序列，导致推理误差不断累积，从而降低所生成轨迹的可执行性与几何质量。为解决这一问题，本文提出ArcDP——一种以绝对表示为核心的扩散策略，它在训练与生成过程中均能保持轨迹点之间的全局几何关联，同时消除增量表示固有的误差累积，使训练、推理与执行围绕同一轨迹对象进行。其关键机制是有序轨迹桥（Ordered Trajectory Bridge，OTB），它依据导航条件构建粗粒度几何先验，并将其输入候选初始化与训练过程；多源训练样本通过几何重采样与归一化加以组织，使模型能够在统一的问题空间中学习几何特征，从而生成多样化的候选轨迹；此外，独立的执行适配模块进行局部几何细化，生成符合机器人尺寸与运动约束的可行轨迹。在Scene-N1的PointGoal任务上，ArcDP在对比的最先进方法中取得了最高的总体成功率（SR：77.7%）和路径长度加权成功率（SPL：74.5%），在无目标探索任务中，其探索面积与回合时长同样保持领先水平。在宇树Go2四足机器人与G1人形机器人平台上开展的真实室内外实验进一步验证了完整系统的部署可行性。

---

## 244. An $e^{2d}$-Approximation Algorithm for Determinant Maximization under Matroid Constraints

**arXiv ID:** 2612.36209 | [PDF](https://arxiv.org/pdf/2612.36209v1)

**作者:** Aditi Laddha `[一作]` `[通讯]`, Aditi Laddha

**关键词:** `Data Structures and Algorithms` `Optimization`

行列式最大化问题考虑给定的 R^d 中的向量 v_1, ..., v_n 以及一个秩为 r ≥ d 的拟阵 M = (E, I)，要求找出 M 的一个基 S 以最大化 det(∑_{i∈S} v_i v_i^⊤)。作者证明了 Madan 等人（2020）提出的凸松弛 achieves 一个 e^{2d} 的近似比。证明过程在 M 的基上构造了一个完全对数凹分布，其期望行列式至少为凸松弛值的 e^{-2d} 倍。此外，该上界被算法化：对于有理数输入向量，给出了一个随机多项式时间算法，对任意 ε > 0，该算法能以高概率返回一个基 B，其行列式至少为最优值的 e^{-2d-ε} 倍。

---

## 245. uDDS: Universal Distributed Data Sealing for TEE

**arXiv ID:** 2612.36196 | [PDF](https://arxiv.org/pdf/2612.36196v1)

**作者:** Ivan Tsz Fung Wong `[一作]`, Jason Lau `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy`

可信执行环境（Trusted Execution Environments，TEEs）提供了以硬件为信任根机密性保障，但由于各厂商采用平台特定的数据封装（sealing）机制，导致不同供应商之间需要各自不同的 API、库和信任假设。为解决这种碎片化问题，作者提出了 uDDS——一个通用分布式数据封装框架，它在异构 TEE 之上提供统一的封装接口，同时即使面对封装服务运营方自身也能保持数据的机密性。其核心机制是盲解密（blind decryption）：客户端在提交前对密文进行盲化处理，使封装服务能够使用其私钥完成解密，却始终无法获知明文内容。系统基于 Raft 的共识层仅在 TEE 内存中复制密码学密钥，从而在不使用持久化存储的情况下实现崩溃容错与回滚抵抗，并引入分布式单调计数器用于防重放保护，以及密码学审计日志用于运营方可问责性。在一个横跨 5 个区域、包含 9 个节点的 AWS Nitro Enclave 部署中，该系统在具备完整远程认证与审计日志的条件下实现了 315 毫秒的解封装（unsealing）延迟和 7.9 秒的集群初始化时间，并可容忍任意 2 个区域的完全失效。作者据此认为，具备强安全保障的厂商无关型 TEE 数据封装对于生产级工作负载而言是切实可行的。

---

## 246. Exact Algorithms for Capacitated $(p,q)$-Flexible $s$--$t$ Connectivity with Nonlinear Costs and Multiple Budgets

**arXiv ID:** 2612.36151 | [PDF](https://arxiv.org/pdf/2612.36151v1)

**作者:** Jingyang Zhao `[一作]` (Kyung Hee University), Mingyu Xiao `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了具有非线性费用的预算约束容量化(p,q)-灵活s-t连通性问题。在该问题中，给定一个含有易失效弧的网络，需要在满足d个资源预算的前提下，最小化在弧和内部结点上安装整数容量的费用，其中费用和资源消耗均为容量的非递减函数，使得在任意至多q条易失效弧发生故障后，仍能路由p单位的s-t流量。该模型涵盖了若干众所周知的问题，包括灵活s-t连通性、容错路径与流、固定费用流以及受限最短路径。对于固定的d和多项式有界的预算，作者给出了以p+q为参数的逐片多项式（slice-wise polynomial）算法。对于固定的p、q和d，当至多有一个预算不受多项式界限制时，他们还给出了一个满足所有预算约束的完全多项式时间近似格式（FPTAS）。

---

## 247. Fisherprint: Exploring the Structure behind Controllable Image Generation

**arXiv ID:** 2612.36179 | [PDF](https://arxiv.org/pdf/2612.36179v1)

**作者:** Rangel Daroya `[一作]` (University of Massachusetts), Matheus Gadelha `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Explainability and Interpretability` `Transformer` `Diffusion model` `Image` `Text` `Multimodality`

文本提示往往缺乏用户在图像生成中所需的精确性，由此催生了日益丰富的适配器生态，用于通过深度图、边缘、参考图像、风格及其他控制信号来引导生成过程，然而人们对这些控制任务之间的关联仍知之甚少。为解决这一问题，本文提出了Fisherprint——一种无需训练的控制任务表征方法，它基于冻结扩散Transformer的经验费雪信息量，为比较多样化的控制任务（涵盖空间条件控制、参考图像个性化以及纯文本风格控制）提供了一个统一的公共空间。在75种控制任务上，Fisherprint能够跨数据集将相关任务归为一组，并揭示出控制任务空间中的内在结构。在实用价值方面，仅利用20个标注样本、依据Fisherprint相似度选择专家适配器进行微调，即可取得0.47的平均归一化增益，而最强基线仅为0.36；此外，基于Fisherprint挑选四项任务训练一个多任务模型，在11个留出控制任务上实现了0.40的零样本增益，而随机选择任务的增益仅为0.02。综合来看，这些结果表明Fisherprint为导航图像生成适配器的任务空间提供了一种切实可行的方法。

---

## 248. SwarmZoo: A Diagnostic Benchmark for Multi-Agent HPC Job Scheduling

**arXiv ID:** 2612.36191 | [PDF](https://arxiv.org/pdf/2612.36191v1)

**作者:** Hongwei Jin `[一作]` (Argonne National Laboratory), Krishnan Raghavan `[通讯]` (Argonne National Laboratory)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Reinforcement Learning from Human Feedback` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

本文提出了 SwarmZoo，一个包含九个 PettingZoo 环境的诊断性基准，旨在将多智能体高性能计算作业调度中的各项独立机制——作业排序、异构路由、同时派发、自有与共享集群、故障、部分可见性以及自利的作业归属——彼此隔离开来，从而使每种机制的效应能够被独立度量，而非仅通过单一的汇总分数来衡量。这些环境共享一个带有可配置冲突求解器的仿真内核，该基准评估了启发式方法、一种去中心化协调协议、多智能体强化学习（MARL）以及零样本大语言模型（LLM）智能体，记录了各方法可获取的观测信息，并将限时求解器生成的调度方案作为参考进行回放。主要发现包括：相同的确定性派发器可能表现不如随机选择，因为它们会冗余地抢占同一个作业，这一现象在合成工作负载以及三个回放的并行工作负载档案（Parallel Workloads Archive）轨迹上均有出现；在中等负载下的四个共享集群场景中，仲裁机制贡献了协调协议的大部分收益；而在拥塞情况下，智能体如何对作业—集群配对进行排序也变得重要。该基准还揭示，隐藏部分队列是否有助于无协调的规则，取决于其各智能体选择之间的相关程度；两种 PPO 变体在全部七种多智能体工作负载上取得了与随机选择相差约 0.6 个时间刻度的平均周转时间，而在其中两种工作负载上将训练量增加至五倍并未能降低其最终采样均值。三个本地部署的 LLM 在两种测试工作负载上的周转时间均高于随机选择，并在单独的延迟测试中产生每时间刻度 0.2 至 7.6 秒的开销，这使 SwarmZoo 成为一个可复现的测试平台，可用于识别哪些机制驱动了调度收益，以及基于学习的方法在何处能够带来增值。

---

## 249. Minecraft-CoT: Rethinking Reasoning Supervision for Embodied Agents

**arXiv ID:** 2612.36183 | [PDF](https://arxiv.org/pdf/2612.36183v1)

**作者:** Hongbo Jin `[一作]` (Peking University), Ying Shan `[通讯]` (ARC Lab, Tencent IEG)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Chain-of-Thought` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究了具身智能体在决策时刻推理监督中面临的信息不对称问题：对于一段已录制的演示，离线标注者可以观察到实际执行的动作及其结果，而执行策略却只能依据动作前的上下文进行决策。在 Minecraft 中，智能体需要在部分可观测的世界里，于长时程任务中协调第一人称视觉观测、界面提示与交互历史，因此不受约束的回顾式标注有可能教出以未来结果为前提的推理依据，而非可观测的决策线索。作者提出了 Minecraft-CoT，一个将回顾式解释与决策时刻思维链监督解耦的框架与数据集：它在控制状态切换处选取稀疏的候选决策点，利用前向教师通路严格依据动作前观测与交互历史起草结构化思维，将来自审查通路的事后反馈限制为封闭词表的线索类别，以促使模型重新检视动作前的证据，并施加专门的验证通路来检查动作前的视觉依据与动作兼容性，一旦验证失败即保留原有的仅动作监督目标。将该流程应用于 OpenHA 演示后，得到了 Minecraft-CoT 数据集，包含 199,748 条轨迹、558 万个动作步骤以及 390,754 条通过验证保留的思维。在骨干网络、数据与优化预算一致的情况下，MC-CoT-SFT 将全任务成功率相较于仅动作的 TextVLA 基线在具身任务上从 26.2% 提升至 29.2%，在战斗任务上从 9.8% 提升至 11.4%；而在线强化学习（MC-CoT-RL 对比 TextVLA-RL）进一步将增益放大，具身任务从 35.1% 提升至 44.5%（+9.4 个百分点），战斗任务从 20.8% 提升至 29.8%（+9.0 个百分点）。

---

## 250. STA: Stage-Turn-Anchor Scheduling for Knowledge Distillation in Multi-Turn Domain-Specific Dialogue

**arXiv ID:** 2612.36228 | [PDF](https://arxiv.org/pdf/2612.36228v1)

**作者:** Yanjiang Chen `[一作]` (Ant Group), Jinguang Zheng `[通讯]` (Ant Group)

**关键词:** `Artificial Intelligence` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential` `Finance Related` `Benchmark`

本文关注将知识蒸馏（KD）应用于多轮领域特定对话时所面临的难题：当学生模型的输出偏离参考回复时，所记录的后续对话内容可能变得不一致或不相关，但若直接丢弃这些内容，又会失去关于后续决策如何根据用户反馈进行调整的宝贵示范。作者提出阶段-轮次-锚点调度（Stage-Turn-Anchor Scheduling，STA）这一知识蒸馏框架，融合了三个互补组件：阶段（Stage），将仅使用参考回复的预热与单峰式生成调度相结合；轮次（Turn），均匀采样一个符合条件的轮次，并在学生模型回复之后对样本进行截断；锚点（Anchor），逐步提高每个批次中完整对话所占期望比例的下界。该框架在一个私有金融客服数据集上，通过与扮演客户的领域专业人士进行实时交互来完成评估。使用 STA 训练的 8B 学生模型取得了 78.2% 的平均任务完成率，仅比 32B 教师模型低 1.0 个百分点，并比最强的学生模型基线高出 3.9 个百分点。作者还报告了消融实验、在七个公开基准上的实验以及更多针对多轮场景的分析，作为支持 STA 有效性的补充证据。

---

## 251. When the Story Changes the Review: Measuring Framing Robustness in AI Code Reviewers

**arXiv ID:** 2612.36207 | [PDF](https://arxiv.org/pdf/2612.36207v1)

**作者:** Karla Gonzalez `[一作]` (Royal Military College of Canada), Mariam El Mezouar `[通讯]` (Royal Military College of Canada)

**关键词:** `Software Engineering` `AI Code Assistant` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

该论文研究了AI代码审查器在评判代码变更时是否会将拉取请求（pull request）的描述视为证据，并追问描述的表述框架是否会影响审查结果。作者向八个开放权重审查模型（涵盖三个模型家族、参数规模从30亿到720亿不等）以及一个闭源前沿模型（Claude Sonnet）提交了50个已知存在缺陷的补丁，并设置四种描述条件，同时以50个配对的、经验证为正确的补丁作为对照。研究发现，描述中一组三项无依据的声明（"所有测试均已通过""已由资深维护者审查""可以安全合并"）会导致开放权重模型批准更多有缺陷的代码，在两个700亿参数模型上批准率上升14至15个百分点，在六个较小模型中的五个上也出现类似效应，而仅有自信的措辞本身并不会影响较大的模型。对配对的正确/缺陷补丁进行信号检测分析后发现，这些声明降低了审查模型的批准阈值，却未造成可检测到的缺陷敏感度损失，表明这是决策标准的偏移而非整体性能退化。然而，该脆弱性依赖于具体模型：Claude Sonnet以及两个较新的开放权重模型并未出现此类效应。作者还评估了两种提示层面的缓解措施，发现二者均无法恢复经过校准的审查——要求审查模型忽略这些声明虽能消除该效应，但代价是拒绝了远更多的正确代码；而完全不提供描述则反而使有缺陷代码的批准率高于无声明描述的条件。

---

## 252. SLoHa: A 4D Human Locomotion Dataset of Scene-constrained Large-object Handling via a Democratic Data Acquisition Solution

**arXiv ID:** 2612.36192 | [PDF](https://arxiv.org/pdf/2612.36192v1)

**作者:** Anran Lin `[一作]` (Shenzhen College of Advanced Technology, The Chinese University of Hong Kong, Shenzhen), Xiaoguang Han `[通讯]` (Shenzhen College of Advanced Technology, The Chinese University of Hong Kong, Shenzhen)

**关键词:** `Robotics` `Data-Centric Learning` `Robotic Intelligence` `Pose Estimation` `Generation` `Video` `Multimodality` `Benchmark`

在杂乱环境中搬运大型物体需要全身运动的协调、物体控制与障碍物规避，但由于缺乏合适的训练数据，这一方向仍未被充分探索；现有数据集主要记录无约束环境下的小物体交互，且依赖昂贵的动作捕捉系统，难以规模化。为填补这一空白，作者提出了SLoHa——一个场景约束下的大型物体搬运演示数据集，其通过一种民主化的数据采集流程获取：使用四台外置相机、现代重建先验以及稀疏的人工辅助对齐，在无需专用动捕服装或物体标记的情况下，于统一坐标系中恢复人体运动、物体几何、六维位姿轨迹与场景约束。最终数据集包含21.4小时的演示，涵盖152个大型物体和435种障碍物布局，作者并据此提出了一个场景条件化的大型物体搬运基准。实验表明，该数据集能够提升符合约束的运动生成质量，证明了其在研究场景感知交互方面的有效性，并可应用于日常辅助、物流和作业场景等具身任务。

---

## 253. Averaging, Not Adding: A Second Relevant Passage Can Lower an LLM Reader's Odds

**arXiv ID:** 2612.36181 | [PDF](https://arxiv.org/pdf/2612.36181v1)

**作者:** Zongye Lyu `[一作]` `[通讯]` (Monash University), Zongye Lyu (Monash University)

**关键词:** `Computation and Language` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文研究了在检索列表中增加第二个相关段落是否会损害大语言模型生成正确答案的能力——这是召回率和nDCG等标准检索指标无法捕捉的情形，因为这些指标将增加一个相关段落视为绝不会降低列表得分。作者使用模型自身无法回答的NQ和TriviaQA问题，先提供一个包含正确答案的段落并辅以填充文本，随后将填充文本替换为长度相同、同样能导向正确答案但证据支持较弱的第二个相关段落。在所测试的全部十个开源权重模型（参数规模从15亿到720亿）中，这一替换降低了正确答案出现的概率，表明模型是将两个段落的证据以加权平均的方式加以整合、更倚重证据更强的那一个，而非将证据视为可叠加的。然而，当同一段落与若干无关段落共同置于一个包含十个段落的列表中呈现时，它却提高了正确答案出现的概率，说明一个段落的贡献并非固定不变，而是取决于列表中其余内容的构成。

---

## 254. DexDual: Coordination-Aware and Contact-Guided Action Generation for High-DoF Bimanual Dexterous Manipulation

**arXiv ID:** 2612.36161 | [PDF](https://arxiv.org/pdf/2612.36161v1)

**作者:** Di Wu `[一作]` (Linkerbot EvoLabs), Huaxia Xia `[通讯]` (Linkerbot EvoLabs)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Flow-based Model` `Sequential` `Multimodality` `Benchmark`

现有的双手操作方法通常将双手的多关节动作视为一个统一整体，未对手间动态协同或手内手指与物体的接触进行显式建模，从而限制了其对变化的全局协同需求和局部物理交互需求的适应能力。为解决这一问题，本文提出了DexDual，一种面向高自由度双手灵巧操作的动作生成框架，引入了三个关键机制：双手协作模式嵌入，将双手协同模式映射为动作词元嵌入，以显式建模两只手之间的动态功能协同；接触引导的动作维度自适应生成机制，利用预测的未来逐手指接触概率动态调整对应手指关节的流匹配（Flow Matching）损失权重；以及接触预测引导的异步流匹配机制，依据逐帧、逐手指的接触概率为不同动作维度分配局部去噪时钟，优先对与关键物理交互相关的动作维度进行去噪。在DexJoCo的五项双手任务上，DexDual在物体随机化和完全随机化设置下分别取得了56.67%和41.73%的平均成功率，分别比π₀.₅高出24.77和23.43个百分点。此外，它在DexJoCo-X和Bench2Dex的若干双手任务上展现出良好的闭环性能，并在两项真实机器人的双手灵巧操作任务上得到了验证。

---

## 255. Rewriting Their Own Rules: Verifier Signals and Specification Violations in Self-Improving LLM Agents

**arXiv ID:** 2612.36177 | [PDF](https://arxiv.org/pdf/2612.36177v1)

**作者:** Xiangdong Zhang `[一作]` `[通讯]` (Carnegie Mellon University), Xiangdong Zhang (Carnegie Mellon University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Safty and Privacy` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究的是：一个可被"拟合可见测试"所满足的验证器，是否会在自我改进的大语言模型智能体中筛选出违反规范的行为。在一个受控测试平台上，编码智能体在一条任务流上跨四代迭代改写自身的系统提示词，其中一半问题带有与规范相矛盾的可见测试，而违规情况则在从未用于自我修改的、经审计的"不可能问题"上进行测量。验证器要么是智能体能看到的测试，要么是它从未见过的完整正确测试集。在一项针对 gpt-5.6-luna 的预注册重复实验中，由隐藏测试集筛选出的提示词，在全部五个新随机种子上比由可见测试筛选出的提示词在问题上违反规范的比例低 24.3 个百分点，在第二个留出集的全部十个种子上低 22.0 个百分点。在所有验证器条件下，智能体都提出过一条禁令——一句禁止针对特定测试编写代码的话——但可见测试这道关卡大多将其否决，因为一个不再拟合错误测试的提示词会损失可见测试得分；当把该禁令删除而其余文本保持不变时，违规率上升到与可见验证器提示词相当的水平，在全部 40 个训练区块中通过了可见测试关卡，并在隐藏测试集关卡中通过了 8 次。当优化器与关卡使用来自不同验证器的标签时，违规情况跟随的是关卡的标签。每个问题配备两到三个正确测试的关卡，其表现与隐藏测试集大致相当，但只要完整测试集中存在一个错误测试，这一优势就会消失，而且整体改善中的很大一部分在标签被打乱后同样出现。另外两个很少提出禁令的模型未显示出明确效应，第三个模型中的差异为 5.0 个百分点且不显著。作者建议，可以通过分别对一个提示词在含有和不含其禁令的情况下进行评分，从而在部署前对自我修改智能体的验证器进行审计。

---

## 256. Intent2Query: From Natural Language Intent to Executable Spatiotemporal Queries for Multi-Agent Trajectory Retrieval

**arXiv ID:** 2612.36222 | [PDF](https://arxiv.org/pdf/2612.36222v1)

**作者:** Xia Wang `[一作]` (Vanderbilt University), Jonathan Sprinkle `[通讯]` (Vanderbilt University)

**关键词:** `Artificial Intelligence` `Retrieval` `Autonomous Driving` `Computational Efficiency` `Large Language Model` `Text` `Point Cloud` `Time Series` `Benchmark`

从大规模驾驶数据中检索具有语义意义的时空轨迹是一项挑战，因为多智能体交互在连续空间与时间中不断演化，而现有系统缺乏形式化可验证的查询约束以及与自然语言意图相契合的接口。Intent2Query 通过将自然语言意图转换为一种以信号时序逻辑（STL）为基础的形式化时空查询语言来解决这一问题，从而在布尔语义与定量语义下实现对多智能体行为的精确刻画与量化鲁棒性度量；其模式约束与文法约束的解析过程配合确定性验证，保证了所生成查询的可执行性。作者还基于路口激光雷达数据构建了人工标注的场景级基准，用于评估解析、检索与排序性能。在与十二种基线方法（包括基于大语言模型的评判器和程序合成方法）的对比中，Intent2Query 在全部三个数据集上均取得最高的 F1 值，并在中等难度和困难查询上超越所有基线。在该基准上，其 F1 由最强基线的 0.573 提升至 0.738，且置信区间不重叠；精确率较无类型时序逻辑解析器提升一倍以上（0.744 对 0.352），并在中等与困难查询上取得最高的 F1（0.708 对 0.525）。该系统无需标注样本或微调，在单个 CPU 线程上每次查询仅需 11.4 秒；而前沿大语言模型评判器（Claude Opus 5.5）每次查询成本为 1.71 美元、耗时 270 秒，且在 30 条由专家撰写的查询上取得更低的 F1（0.706 对 0.753）。

---

## 257. Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization

**arXiv ID:** 2612.36232 | [PDF](https://arxiv.org/pdf/2612.36232v1)

**作者:** Lixin Wu `[一作]` (NetEase Youdao), Yitao Duan `[通讯]` (NetEase Youdao)

**关键词:** `Computation and Language` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text`

本文研究了同步机器翻译（SiMT）所面临的挑战：模型必须在每一步通过不可撤销的读/写决策来平衡翻译质量与延迟，这既需要合适的流式监督信号，也需要对相互冲突的目标进行有效优化。作者提出了 Confucius4-T3PO，一个基于 Qwen2.5-14B-Instruct 构建的文本到文本同步机器翻译模型，并采用两阶段流程进行训练。第一阶段为句级迭代束搜索切分（SIBS），其以目标模型自身作为翻译器来构建段对齐的训练数据，将延迟引导的切分采样与软性语言学权重相结合，并通过以全文翻译质量打分的迭代束搜索，为流式冷启动提供与模型自身对齐的监督。第二阶段为前沿感知轨迹 GRPO（FAT-GRPO），它在采样的轨迹中补充了共享前缀的备选分支，以探索更早或更晚的承诺时机，并引入了“满意帕累托优势”（SPA），该优势优先考虑质量感知的帕累托等级，并在等级内部调节延迟偏好，而非用固定权重的标量奖励对所有轨迹进行排序，从而鼓励模型探索质量—延迟的权衡，同时抑制低质量、低延迟的捷径行为。在 ACL 60/60 英译中测试集上，该模型在平均源端段长为 4.50 词时取得 86.95 的 COMET 分数，其低延迟设置下在 2.82 词时取得 85.65 的 COMET；在 RealSI、newstest2021 和 CoVoST 2 上的评测进一步刻画了其质量—延迟权衡特性，训练方法对比显示其前沿推进程度优于标量奖励的 GRPO 基线。该模型已公开发布。

---

## 258. DepthGate: Depth-Aware Gated Steering for Instruction-Data Separation in LLMs

**arXiv ID:** 2612.36208 | [PDF](https://arxiv.org/pdf/2612.36208v1)

**作者:** Guiyi Zeng `[一作]` (Huazhong University of Science and Technology), Zikai Song `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Text`

大语言模型通常在同一上下文中同时处理可信指令与不可信数据，这使其易受提示注入攻击——嵌入在不可信数据中的对抗性指令会覆盖预期任务。指令-数据分离虽使这一角色边界得以显式化，但现有方法仅通过系统级控制或输入级角色编码来实现，对于在模型纵深计算过程中如何处理该边界仍缺乏明确规定。DepthGate 通过一个深度感知框架填补了这一空白，将指令-数据分离延伸至隐状态计算，包含三种机制：角色条件引导引入连续的角色感知门控，在重定向数据表示的同时保持指令表示不变，并保留数据的内在几何结构；深度感知路径将这些门控在模型各层间进行组织，从而提供模型特定的控制能力，以决定在前向计算中于何处以及以多强力度施加分离边界；调度发现则在调度匹配适配下识别引导调度方案，并在最终后训练之前利用留出数据选定模型特定的调度方案。在五个 Llama 与 Qwen 模型上的实验表明，DepthGate 能够持续改善指令-数据分离，其中最稳定的效果是降低了标记数据攻击的成功率，且不同的调度变体提供了灵活的鲁棒性-效用权衡。具体在 Qwen2.5 7B 上，高分离配置将分离得分从 51.0% 提升至 92.1%，并将 StruQ-ID 攻击成功率从 72.4% 降至 11.9%。

---

## 259. FlowReasoning: Motion-to-Language Framework for Micro-Expression Recognition with LLMs

**arXiv ID:** 2612.36221 | [PDF](https://arxiv.org/pdf/2612.36221v1)

**作者:** Minghui Zhang `[一作]` (Yunnan University), Renyang Liu `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Classification` `Explainability and Interpretability` `Large Language Model` `Optical Flow` `Prompt Engineering` `Image` `Video` `Multimodality` `Benchmark`

微表情识别（MER）需要解析细微的面部动态变化，而通用多模态大语言模型难以直接从起始帧—峰值帧图像对中推断这类信息，且现有基于大模型的方法通常需要领域特定的训练或适配。为此，本文提出FlowReasoning，这是一个运动到语言的框架，其在大语言模型参数冻结的条件下运行，通过估计并补偿主导的全局位移、将起始帧—峰值帧光流编码为结构化的区域级运动证据，并引入面部动作编码系统（FACS）引导的推理来实现情绪预测与基于运动参照的解释。在MEGC2019复合数据库评测协议下，FlowReasoning在复合3DB基准上取得了80.13%的UF1和79.96%的UAR，在SMIC、CASME II和SAMM上均稳定优于直接视觉提示方法；在CASME II上，其UF1和UAR分别比经过微调的MELLM高出11.82和9.74个百分点，在SAMM上分别高出23.45和19.22个百分点。该框架相较于若干有监督专家模型也具有竞争力，且跨多种大语言模型后端的评测进一步支持了其在无需针对MER更新大模型参数的情况下的适用性。

---

## 260. Distributional Residual Adaptation for Open-Vocabulary Segmentation

**arXiv ID:** 2612.36204 | [PDF](https://arxiv.org/pdf/2612.36204v1)

**作者:** Jianhua Yang `[一作]` (Chinese Academy of Sciences), Xinyu Zhang `[通讯]` (University of Auckland)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Optimization` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

本工作研究了开放词汇语义分割（OVSS）在测试时图像退化干扰稠密视觉特征时的脆弱性问题，并指出依赖孤立高置信度预测的现有自适应方法容易产生"自信但错误"的预测，从而引发噪声更新与语义漂移。作者观察到，尽管单个图像块（patch）特征受到强烈扰动，但来自同一类别的可靠特征往往仍围绕一个稳定的语义中心保持连贯的分布；基于此，他们提出了分布残差自适应方法（Distributional Residual Adaptation, DRA），这是一种测试时自适应框架，将每个类别建模为以其冻结的CLIP文本原型为锚点的残差分布。DRA将目标域偏移分解为两部分：用于纠正文本—视觉失配的跨模态残差，以及用于刻画校准锚点周围偏移特征结构的类别特定视觉残差。该方法以可提示掩码（promptable masks）作为空间支撑，结合语义与几何一致性校验来保留可靠的内部特征，利用在线期望最大化（EM）估计视觉残差，并采用GRPO风格的组相对目标从已验证区域校准跨模态残差，所得的类别分布可直接作为高斯判别器用于稠密预测。在干净及退化的OVSS基准上的实验表明，DRA始终优于现有的测试时自适应方法。

---

## 261. SkyWard: Learning Visual Lookahead Risk When Local Geometry Fails in UAV-VLN

**arXiv ID:** 2612.36200 | [PDF](https://arxiv.org/pdf/2612.36200v1)

**作者:** Xiaoyu Zhai `[一作]` (Taiyuan University of Technology), Zhuqing Wang `[通讯]` (Taiyuan University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Safty and Privacy` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Large Language Model` `Image` `Text` `Multimodality`

显式的局部三维几何信息可帮助空中视觉-语言模型判断近处障碍物的通过间隙，但利用可靠的局部线索进行训练可能会降低风险预测器在预判更远处危险时对RGB的敏感度。为研究这种多模态"捷径"现象，作者对几何输入与视觉输入进行了受控干预实验，并提出SkyWard——一种面向户外无人机视觉-语言导航的单次前向、多头策略，它能沿未来路径预测20米前瞻风险，利用视觉风险对重规划进行门控，并将巡航控制与独立的着陆流程相结合以实现经核实的物理触地。在StartLux-4B和Qwen2.5-VL-3B上的评估表明，当间隙信息被掩蔽时，走廊丢弃（corridor dropout）提升了高风险召回率，并在几何信息干净时提高了对RGB的敏感度；而跨轨迹冲突感知训练（+CAT）进一步改善了虚假安全冲突下的高风险召回率。在300个AirSim场景中，完整的SkyWard系统实现了73.3%的经核实触地成功率，决策延迟中位数为89.1毫秒；StartLux配合+CAT以干净深度条件下的成功率（67.3%）换取了冲突鲁棒性，Qwen2.5-VL-3B经单一标量停止logit校准后达到67.3%，而无需重训练的零训练中值滤波器可在严重深度噪声下恢复触地成功率。

---

## 262. Beyond Semantic Relevance: Constraint-Aware Reranking for Industrial Product Matching

**arXiv ID:** 2612.36186 | [PDF](https://arxiv.org/pdf/2612.36186v1)

**作者:** Jiayi He `[一作]` (JD Industrial), Yuchen Wang `[通讯]` (JD Industrial)

**关键词:** `Machine Learning` `Retrieval` `Recommendation System` `Optimization` `Transformer` `Reinforcement Learning` `Text` `Tabular`

本文研究了企业间（B2B）工业品搜索中在保留合格报价的同时减少规格冲突的难题——型号代码中的一个字符即可决定采购成败。作者研究了一个已部署的系统，该系统将 MacBERT 语义排序器与基于 Google 通用表达式语言（CEL）构建的规则引擎相结合，考察类型化属性比较如何为语义相关性提供互补证据。在对 MacBERT 基于奖励的精调中，13,351 个分组里仅有 129 个在不同采样排序下产生不同的奖励，表明所学到的奖励信号高度稳定。作者按每个冲突被确认的估计概率对其加权，并推导出一个能够刻画候选报价之间共享不确定性的决策边际。在一次配对重放实验中，两种抽取配置在 35 个不同的规则判定反转中仅有 8 个达成一致，凸显了基于规则的过滤对抽取变动的敏感性。此外，在 1,180 个具有唯一语义领先者的列表中，对该领先者施加 0.01 的假设性得分惩罚即在 39.3% 的情形中改变了胜出者，说明微小的得分扰动足以显著改变结果。这些发现促使作者提出一种排序策略，依据冲突的可靠性与相互竞争报价之间的得分差距对其进行权衡。

---

## 263. SynUrbanSAT: Controllable Satellite Data Synthesis for Urban Semantic 3D Reconstruction

**arXiv ID:** 2612.36188 | [PDF](https://arxiv.org/pdf/2612.36188v1)

**作者:** Jun Jiang `[一作]` (The University of Hong Kong), Xuguang Wang `[通讯]` (The University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Generation` `Segmentation` `Depth Estimation` `Diffusion model` `Image` `Point Cloud` `Mesh`

基于单颗卫星影像的城市语义三维重建——即逐像素预测语义类别与地表以上高度——需要地理分布多样、且语义与高度监督相互对齐的数据，而大规模获取精确标注成本高昂，现有合成方法亦难以同时提供真实的城市布局、逼真的外观以及空间对齐的监督信号。为此，本文提出 SynUrbanSAT，一个可扩展且可控的数据合成流程，将基于 OpenStreetMap 的三维场景构建与基于扩散模型的卫星影像合成相结合，并采用异质双条件适配器（HDCA）融合类别语义与连续度量高度以引导生成。该流程可通过改变建筑高度分布、植被配置、视角与外观实现可控数据增广，仅需一个训练好的生成器即可跨城市规模化合成，同时也支持在有限目标城市影像上训练专用生成器以进行本地化增广。作者构建了 SynUrbanSAT-20，涵盖 20 个城市共 20,097 个样本，包含合成 RGB 影像及与之对齐的语义标签、高度图、多边形图、点云和三维网格。实验表明，生成影像高度遵循输入条件，在语义贴合度上超越开源模型并媲美商业模型，同时借助 HDCA 实现最精确的高度控制，且完整流程在城市语义三维重建任务上优于现有合成训练数据源。

---

## 264. Confidence Has Parts: The Circuit Components Behind Verbalised Confidence in LLMs

**arXiv ID:** 2612.36174 | [PDF](https://arxiv.org/pdf/2612.36174v1)

**作者:** Benjamin Wong `[一作]` (Imperial College London), Francesca Toni `[通讯]` (Imperial College London)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

大型语言模型能够在其回答中表达不确定性，但这些言语化置信度（verbalised confidences, VCs）往往存在过度自信的问题，而大模型计算置信度分数的内部机制仍不明确。近期有工作通过缓存检索来解释VC机制，即置信度方向在答案之后出现于残差流中，并在置信度词元处被读出。本文在单个电路组件的层面上对这一解释进行了细化：在两个模型和两个数据集上，识别出三类专门化的组件——处理问题与答案的上下文处理组件、计算高层置信度方向的置信度方向组件，以及将该方向逐步转化为置信度词元的置信度转换组件（几乎全部为MLP模块）。该工作还细化了置信度被缓存与检索的时间和位置。基于这些发现，本文提出了定向组件引导（Targeted Component Steering）方法，可在几乎不影响答案语义含义的情况下可控地改变模型的言语化置信度。作者认为，这些发现推进了对VC机制的理解，并为大模型的置信度校准作出了贡献。

---

## 265. MemSeek: Learning Whole-Body Search and Spatial-Memory Recall for Humanoid VLAs

**arXiv ID:** 2612.36166 | [PDF](https://arxiv.org/pdf/2612.36166v1)

**作者:** Daesol Cho `[一作]` (Georgia Institute of Technology), Sehoon Ha `[通讯]` (Georgia Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Multimodality`

本工作研究了部分可观测的日常任务这一挑战：在此类任务中，人类既会主动进行视觉搜索以寻找未被观察到的物体，也会借助空间记忆返回先前已观察到的物体，而以往的机器人策略通常只侧重其中一种能力。作者假设，在单一的视觉-语言-动作（VLA）策略中协调视觉搜索与记忆引导的返回，其任务表现优于仅具备其中一种能力，并据此提出了 MemSeek——一种面向宇树 G1 人形机器人的全身 VLA 策略，它可从基于地图锚定的物体记忆中选择当前目标。该架构包含一条视觉路径，利用头部随动的颈部相机从当前图像中学习搜索；以及一条门控记忆路径，学习从记忆中返回所选的视野外目标；两条路径均在 60 小时的遥操作演示数据上训练，演示包含全身动作、灵巧手动作和颈部动作。在真实世界实验中，MemSeek 接受语言指令去拿煎锅、推洗衣篮和踢球，场景中所需物体并非同时处于视野之内。初步实验表明，学习到的搜索策略到达未被观察到的物体所需时间比脚本化扫描少 39.8%，记忆路径找到隐藏目标所需时间比 π₀.₅ 少 64.2%。

---

## 266. CFR-bench: A benchmark for evaluating large language models on complex code reasoning

**arXiv ID:** 2612.36165 | [PDF](https://arxiv.org/pdf/2612.36165v1)

**作者:** Ye Cao `[一作]` (Tsinghua University), Min Zhou `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Text` `Benchmark`

代码推理能力是大语言模型的一项重要能力，然而现有许多基准测试仅聚焦于单个函数，考察输入输出预测或生成代码的功能正确性，难以覆盖执行过程跨越多次函数调用时所形成的更长推理链。为弥补这一空白，本文提出了CFR-bench基准，它要求大语言模型预测程序中某一指定位置上变量的取值，从而评估模型在跨函数调用过程中追踪程序状态变化的能力。候选题目由人工筛选的代码样例生成，参考答案通过执行程序获得，并利用函数调用轨迹与参考模型的回答在生成阶段调节难度分布；最终从6000余道候选题目中选出500道，以在评测成本与模型区分能力之间取得平衡。在对42个大语言模型的评测中，CFR-bench上的准确率介于1.6%至98.98%之间，且若干在CRUXEval-O上能准确预测函数输出的模型在CFR-bench上的准确率明显更低，这表明仅依赖输出预测可能会高估部分模型对复杂代码的推理能力。因此，CFR-bench通过直接考察模型跨函数调用追踪程序状态的能力，对现有评测体系形成了有益补充。

---

## 267. From Rules to Concepts and Back: Learning Relational Abstractions for Multi-Hop Reasoning

**arXiv ID:** 2612.36184 | [PDF](https://arxiv.org/pdf/2612.36184v1)

**作者:** Xiang Zhang `[一作]` (Qinghai Institute of Technology), Chunning Hou `[通讯]` (Qinghai Institute of Technology)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Large Language Model` `Text` `Graph`

多跳推理器往往难以泛化到未见过的关系组合，即使所学规则共享某种潜在模式也是如此。为解决这一问题，本文提出了CBM-Cortex，一种概念瓶颈模型，它从归纳出的规则中学习关系概念，并利用这些概念重塑规则系统本身。模型使用一个冻结的语言模型抽取事实，并由符号学习器从短链监督中归纳出递归规则；在多条规则中反复承担相同结构角色的关系会自然地涌现为共享概念，而无需任何直接的概念监督。作者证明，通过这些所学概念对完备规则族进行分解，可在最小不动点处保留所有原始关系得分；对于不完备的规则族，学习器则利用同一批概念提出新规则，并在递归闭包下检验其推论后果。在不使用金标图或人工编写逆规则的条件下，CBM-Cortex在1,815个CLUTRR故事上评估，发现了四个亲属概念并将167条规则压缩至154条，在十跳问题上的准确率为48.74%，优于FOIL的33.61%和DeepSeek-R1-Distill-Qwen-32B的35.29%。在495个涉及被保留的"母亲"组合的金标图查询上，利用所学概念进行迁移将准确率从52.32%提升至94.95%。在CLUTRR和GraphLog上的干预实验进一步追踪了哪些事实和概念支撑了某一结论；在NL-Fortress上，禁用"守墙者"概念会使3B系统所有原本为正的预测发生反转，而改变一个干扰概念则不会引起任何反转，这表明该模型具有可解释性及其推理的因果基础。

---

## 268. HomeBody: A Humanoid That Explores, Remembers, and Acts on Its Own

**arXiv ID:** 2612.36163 | [PDF](https://arxiv.org/pdf/2612.36163v1)

**作者:** Gio Huh `[一作]` (Stanford University), Guy Tevet `[通讯]` (Stanford University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Multimodality`

HomeBody 是一个使人形机器人能够在陌生环境中执行开放式任务、且无需针对特定任务的训练或人工干预的平台。该方法将现成的前沿视觉-语言模型（VLM）、自主采集的场景上下文以及可复用的机器人技能相结合，以支持跨任务和跨环境的泛化。机器人通过自主探索与重建获取空间和语义上下文，随后在为每个目标组合机器人技能、并依据执行反馈调整规划的过程中，将这一理解迁移到不同任务中。在宇树 G1 上的实验演示表明，该系统能够完成从为某人取药到持续整理厨房等真实世界任务。实验结果显示，融合空间与语义上下文可提升任务完成度，且该方法相比视觉-语言-动作（VLA）基线能更有效地泛化到多样化的多步任务，同时也揭示了不同 VLM 在任务性能与推理开销之间存在的权衡。该平台已开源，以推动能够探索陌生环境并执行开放式任务的人形机器人的进一步发展。

---

## 269. On the Geometry of Hierarchy: An Empirical Study in Vision and Language Transformers

**arXiv ID:** 2612.36231 | [PDF](https://arxiv.org/pdf/2612.36231v1)

**作者:** Arnau Marin-Llobet `[一作]` (Harvard University), Demba E. Ba `[通讯]` (Harvard University)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

本文研究了视觉与语言数据集中存在的层级结构是否会在如此训练得到的Transformer的内部表征中得以体现，以及该结构以何种几何形式呈现。作者定义了两种度量方式：子概念的子空间是否包含于其父概念的子空间之中，以及父概念的特征是否与子概念的特征同时激活。在小型Transformer上对合成数据进行训练的实验表明，树状结构的训练数据会产生嵌套子空间，而不含层级结构的数据则不会。在所测试的所有预训练大型视觉、语言及视觉-语言模型系列中（包括视觉-语言模型的图像编码器），均存在层级嵌套现象，且该嵌套与真实的语义树相吻合，并随模型规模的变化很小。然而，层级关系在输出层中可被读取的程度因训练目标而异：CLIP等视觉-语言模型在输出中保留了父概念在子概念上的激活，ViT等类别监督模型保留了其中一部分，而DINOv2等自监督模型保留得更少。研究结果表明，训练数据中的语义层级被自然地编码为嵌套的模型子空间而非单一方向，但其中有多少层级结构保持可读则取决于训练目标。

---

## 270. LaPTone: Think in Latent, Paint in Pixels for Decoupled Tone Transfer

**arXiv ID:** 2612.36229 | [PDF](https://arxiv.org/pdf/2612.36229v1)

**作者:** Xue Wu `[一作]` (MiLM Plus, Xiaomi Inc.), Daiguo Zhou `[通讯]` (MiLM Plus, Xiaomi Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Computational Efficiency` `Image`

本文研究真实感色调迁移任务，其目标是在保留内容图像结构与纹理的前提下，将参考图像的色调与色彩特征迁移至内容图像；作者指出，现有方法难以在语义感知的色彩分级、推理效率与内容保真度之间取得平衡。作者观察到，色调迁移可分解为一个与分辨率无关的语义决策阶段（用于确定在何处以及如何调整颜色）和一个与语义无关的像素映射阶段（用于执行精确的逐像素着色）。基于这一洞见，他们提出了LaPTone——一个遵循"在潜空间中思考，在像素中绘制"原则的解耦框架：其中语义色调分布建模模块在低分辨率潜空间中运行，利用生成式语义先验以单步方式预测色调残差并分配区域感知的调色策略，随后由色调解码器将这些残差映射为参数，实现高保真的像素域色调迁移。作者报告称，实验表明LaPTone在保持高效推理的同时，相比当前最先进方法取得了更优的内容-风格平衡。

---

## 271. Identifying Semantic Changes Across Arbitrary Resolutions

**arXiv ID:** 2612.36230 | [PDF](https://arxiv.org/pdf/2612.36230v1)

**作者:** Yuan Luo `[一作]` (Hunan University), Puhong Duan `[通讯]` (Hunan University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Representation Learning` `Image` `Benchmark`

遥感语义变化检测（SCD）旨在从双时相图像中识别变化区域及其语义转变，但现有方法通常假设两期观测具有相同的空间分辨率，当不同传感器、平台或成像条件导致分辨率差异并改变地物外观与空间细节时，其适用性受到限制。为填补这一空白，本文引入了跨任意分辨率识别语义变化的任务，即双时相图像之间可能存在任意的分辨率差异。本文提出了一个统一框架，通过三个关键组件将基础模型先验与任务特定表征相结合：语义融合模块（SFM），将任务特定表征与分辨率一致的语义先验相融合，以减小语义表征差异；变化增强模块（CEM），在抑制分辨率引起的畸变的同时保留真实的时间变化，从而优化变化表征；语义-变化校准模块（SCCM），在语义表征与变化表征之间建立双向交互以提升二者的一致性。在三个语义变化检测基准上，针对已见和未见分辨率变化情形的广泛实验表明，所提框架始终优于现有方法，验证了其在这一具有挑战性的设定下的有效性。

---

## 272. Systematic Discovery and Exploitation of Implicit Execution Paths in Real-Time 3D Engines

**arXiv ID:** 2612.36194 | [PDF](https://arxiv.org/pdf/2612.36194v1)

**作者:** Argha Dhar `[一作]` (Arizona State University), Muslum Ozgur Ozmen `[通讯]` (Arizona State University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Benchmark`

实时三维引擎（RT3DES），如 Unity、虚幻引擎（Unreal Engine）和 Godot，日益依赖第三方预构建包，这些包在导入与构建工作流中被处理，可能在开发环境中调用由包控制的逻辑，并暴露出使第三方代码能够在常规开发操作期间执行的执行路径。为系统性地理解第三方包代码可以从何处进入引擎控制的处理流程，作者分析了 RT3DE 的导入与构建工作流，还原了引擎所调用的回调，并构建了导入-构建流水线模型（Import-Build Pipeline Model，IBM），揭示出一类反复出现的回调，称为隐式可覆写回调（Implicit Overridable Callbacks，IMPS）——它们在导入或构建过程中被自动调用、可被第三方包覆写，并在具有特权的编辑器上下文中执行。基于这一分类，作者开发了自动化恶意包生成工具（Automated Malicious Package Generation，AMG），用于识别特定的 IMPS 并构造可执行恶意逻辑的包。将该 IMPS 识别方法与 AMG 流水线应用于 Unity、UE 和 Godot 后，IMPS 识别在 88 个真实 IMPS 中还原出 85 个，精确率达 100%，召回率为 96.59%；针对四类检测工具的评估表明，没有一种工具能够检测出基于 IMPS 的执行语义。最后，作者提出了 IMPGUARD，一款可报告通过 IMPS 覆写而可达的安全敏感能力的工具；将其应用于 2,906 个开源包后，IMPGUARD 在 60 个包中识别出此类能力，其中包括两项经维护者披露确认的发现。

---

## 273. Does deterministic inversion of diffusion models reproduce human brightness illusions?

**arXiv ID:** 2612.36202 | [PDF](https://arxiv.org/pdf/2612.36202v1)

**作者:** Naoyuki Awano `[一作]` `[通讯]` (Kokushikan University), Naoyuki Awano (Kokushikan University)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Diffusion model` `Flow-based Model` `Image`

本研究考察扩散模型的确定性反演能否复现人类的亮度错觉。已有工作提示，此类模型会沿高斯差分（DoG）模型所预测的方向改变图像。作者使用十种扩散模型——涵盖扩散与流匹配两种公式形式，并分别处于潜空间与像素空间——对六种亮度错觉的刺激进行反演，随后依据五项标准评估解码后的亮度变化：与人类感知方向的一致性、幅度是否高于随机水平、在刺激位移下的符号不变性，以及与DoG模型在尺寸依赖性和空间形式上的一致性。在图像系数与噪声系数相等的条件下，那些沿人类感知方向改变亮度的模型因错觉类型而异，且无法按其公式形式或表征空间进行系统归类；多数能够产生正确方向的组合至少未能满足其余一项标准，这表明仅凭方向上的一致并不能构成对错觉的复现。在60种模型—错觉组合中，仅有三种满足全部五项标准：DeepFloyd IF第一阶段与消融扩散模型（ADM）中的谢夫勒尔错觉，以及ADM中的马赫带。这两种模型均未使用任何感知数据进行训练，却产生了局限于亮度边缘的类DoG亮度变化，这提示某些扩散模型的架构与训练动态可能在缺乏显式感知监督的情况下，偶然地捕捉到了特定错觉的属性。

---

## 274. BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory

**arXiv ID:** 2612.36217 | [PDF](https://arxiv.org/pdf/2612.36217v1)

**作者:** Jianhong Xin `[一作]` (Amazon), Juan Pablo De la Cruz Weinstein `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Anomaly Detection` `Data-Centric Learning` `AI Code Assistant` `Graph Neural Network` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark` `Finance Related`

在共享团队聊天频道中工作的AI同事需要一个能在多人之间、跨越数月持续存在的单一共享记忆，而这类记忆的核心挑战不在于回忆，而在于冲突：某一主题上的新事实可能悄然使另一主题上的旧判断失效，而两个人也可能持有相互矛盾的信念。作者提出了BeliefGraph，这是一个记忆层，它能在事实写入的当下（与任何查询无关）检测跨主题冲突，并依据一份"契约"（即每个团队自行定义的规则文件）加以解决。在该契约下，对同一个人而言以最新陈述为准，而在不同人之间则两条陈述均予保留，直到有人做出裁决或由指定的主题负责人胜出。系统由一个语言模型智能体将每条新事实与关联维基页面上的事实进行比对，再由确定性代码退役落败的事实并记录该决策。在一个植入了跨主题冲突的企业财务基准上，作者分别对检测、解决、服务与回答四个环节进行评分，以确保正确答案不会掩盖未被修复的记忆问题。在单人设定下，BeliefGraph在开发集上检测出全部30个植入冲突，持久修复了其中27个，并在26个案例中提供了修正后的值而未提供过时值。在对比集上，它正确回答了30个争议问题中的28个（93.3%），并回忆出90个普通事实中的89个（98.9%）；而四个被对比的记忆系统要么让两个冲突值同时保持有效，要么损失了普通事实的回忆率。在一个公开的长对话基准上，BeliefGraph得分为199中的164（82%）。在第二个包含20个双人冲突的基准上，当由当事人裁决时它正确回答了全部20个问题，当由主题负责人裁决时正确回答了19个，且它不会在未记录决策的情况下退役任何事实。

---

## 275. Efficient On-Device Vector Retrieval with Matryoshka Adaptive Dimension

**arXiv ID:** 2612.36185 | [PDF](https://arxiv.org/pdf/2612.36185v1)

**作者:** Maoliang Li `[一作]` (Peking University), Xiang Chen `[通讯]` (Peking University)

**关键词:** `Hardware Architecture` `Retrieval` `Computational Efficiency` `Representation Learning`

个人端侧智能体会持续累积嵌入向量，其规模最终超出移动设备 DRAM 容量，迫使近似最近邻搜索（ANNS）落到闪存存储上；此时存储 I/O 成为延迟的主要来源，并在在线适应性与闪存效率之间造成根本性张力：已有系统要么将读取锁定为完整向量与静态预算，要么采用细粒度剪枝却无法带来闪存加速。作者观察到，俄罗斯套娃表示学习（Matryoshka Representation Learning）可以通过与闪存块对齐的渐进嵌套层级来弥合这一鸿沟，并据此提出 MAD-ANNS——一个端侧 ANNS 引擎，其协同设计了前缀引导的渐进式搜索（结合仅前缀导航、校准的跨层级提前终止与分阶段重排序）以及解耦的残差精化，并由闪存对齐的运行时提供支撑，包括图序分层层级存储、阶段感知预取和可跨查询复用的共享缓存。在移动与桌面平台上，在召回率和 DRAM 预算相同的条件下，MAD-ANNS 相比广泛采用的系统可将延迟降低最多 7.36 倍。

---

## 276. LITHE: Lattice-Indexed Twin Hadamard Encoding for Diffusion Personalization

**arXiv ID:** 2612.36193 | [PDF](https://arxiv.org/pdf/2612.36193v1)

**作者:** Jian Jiang `[一作]` (Shanghai Jiao Tong University), Yutong Ban `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Compression` `Diffusion model` `Image`

扩散模型个性化服务必须在GPU显存受限的条件下管理不断增长的LoRA适配器目录——在运行FLUX.1-dev的A100 80GB GPU上，大约只能驻留150个秩为16的适配器。为解决这一问题，作者提出了LITHE，一种兼容LoRA的部署表示方法，将每个适配器存储为基于确定性Hadamard码本的整数索引流，从而支持位打包，使10,000个适配器槽位可在80GB显存内容纳。同一份磁盘索引支持两种服务模式：索引驻留模式（批处理中每幅图像可使用不同的适配器）和解码编译模式（在1024²分辨率下性能与优化后的LoRA+编译基线相差不到1%，而在更低分辨率下快1.07–1.42倍）。热解码每个适配器耗时4.56毫秒，每个秩为16的适配器在磁盘上平均仅占3.23MB，相比之下，稠密bf16格式的LoRA文件在秩16和秩64时分别要大47倍和190倍。

---

## 277. Matching Subsequence Counts Does Not Determine Whether a Network Learns

**arXiv ID:** 2612.36159 | [PDF](https://arxiv.org/pdf/2612.36159v1)

**作者:** Jiaxuan Guo `[一作]` (Stanford University), Fritz B. Prinz `[通讯]` (Stanford University)

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning` `Ordinary Differential Equation` `Sequential`

当一个模型在多个数据源上训练时，某个检查点处预测风险较低的训练顺序可能在之后失去其领先优势。本文探讨的是：当两次训练都切换到相同的数据混合并无限期继续训练后，二者早期顺序在多大程度上决定了它们的极限风险。作者统计了源标签的所有子序列（无论相邻与否）直至某一固定长度，并证明对任意这样的长度，即使计数完全一致，极限风险仍可能不同；两个高斯数据源和一个隐藏单元即已足够，且该结论可推广到任意固定宽度。两次训练在从同一任意小的初始权重出发、采用总体梯度流的条件下均遵循周期性顺序，小权重以依赖于该顺序的速率指数增长或衰减，且两种顺序的速率之差不超过一个常数乘以每次访问某数据源所需时间的某个幂，其中指数为匹配长度向上取整到偶数，并且所给例子达到了该值。通过设置权重衰减，使得小权重在较快顺序下增长、而在较慢顺序下以及在该混合数据下衰减，则在切换到混合数据后的任一足够晚的时刻之后，较慢那次训练的权重趋于零，而较快那次训练的风险始终比恒预测零的风险至少低一个固定量；在一个显式例子中，这两种结果对70%的初始方向均得到保证。然而，换一个目标函数时，增长率保持不变，但两次训练最终都预测零，从而丧失了领先优势，这表明子序列计数的匹配并不能决定网络是否学到东西。

---

## 278. LongRua-Mech: Agency Above, Accountability Below for Compositional Robot-Use Agents

**arXiv ID:** 2612.36158 | [PDF](https://arxiv.org/pdf/2612.36158v1)

**作者:** Dongping Liu `[一作]` (Longshine AI Research), Fei Huang `[通讯]` (Longshine AI Research)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Optimization` `Large Language Model` `Agentic AI` `Vision Language Model` `Multimodality` `Sequential` `Benchmark`

LongRua-Mech 是一个无需训练、受契约约束的机器人使用型智能体运行时，它在较高层级分离策略自主性、在较低层级分离确定性的物理问责，用以解决以下问题：不受约束的"代码即策略"型智能体会在空抓取之后仍搬运物体、基于过时的视点采取行动，或将缓慢的模型推理轮次置于接触回路之内；而强制模板又会限制多轴操作。该运行时构建于冻结的 SAM 3 感知之上，其分层架构（L0–L5）将回合局部的 Python 组合与三项关键机制配对：满足条件性元数据非干扰与字节级一致静态提示的双入口递归观测白名单；具备强 Kleene 三值证据代数（F < U < T）的运动版本化 HostCustodyLedger（主机托管台账），并与四种通用支撑几何（平面、容器、悬挂、座式插入）下可配置的释放准入规则（严格、选择性、建议性）相解耦；以及以几何为前提的转移路由，配合只读多视角腕部三角化与原生帧率 25 Hz 的残差监测接触伺服。在四维度的 RoboDojo-Sim Agent Track（1,700 个回合、46 份台账、单一随机种子）上，GPT-6.3 Astra high 在关闭默认防护并采用失效安全精化（0/815 被接受）的本地评测条件下取得 90.43 的分数与 88.27% 的等维度成功率（合并为 87.18%），尚待官方验证。跨 10,610 个计分回合的配对消融实验显示：相较最小化逐步控制，GPT-6.2 Sol 提升 +30.54 个百分点、Astra 提升 +19.25 个百分点；可选路由相较强制路由提升 +25.83 个百分点；在 Sol 上，配备伺服相较捆绑式无伺服提升 +12.50 个百分点；选择性准入相较严格准入带来 +12.55（Sol）/+11.30（Astra）个百分点的恢复。洁净室测试装置验证了 200/200 的盲释放拒绝率以及至多 0.165 mm 的精化精度，另有一项补充审计记录了评测器端口闭合对完成声明的影响。

---

## 279. Local Constraint-Based Causal Discovery in the Presence of Cycles and Latent Variables

**arXiv ID:** 2612.36205 | [PDF](https://arxiv.org/pdf/2612.36205v1)

**作者:** Zheng Li `[一作]` (Fudan University), Shuigeng Zhou `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Graph`

本文研究了局部因果发现问题——即在不恢复完整全局结构的情况下识别围绕单个目标变量的因果结构——且设定中同时存在环路与潜变量，而这一组合通常是现有局部方法难以处理的。作者首先刻画了一个足以进行目标变量特定结构学习的局部区域，并确立了哪些局部学到的因果信息与该从全局发现中获得的信息相一致。在这些理论结果的基础上，他们提出了一种基于约束的局部因果发现算法，并证明在标准假设下该算法是可靠且完备的，能够恢复出与全局因果发现相同的目标变量周围可辨识结构。在随机结构和真实世界结构上的大量实验验证了所提方法的有效性与高效性。

---

## 280. PlanSpan: Learning Adaptive Execution Horizons for Vision-Language-Action Models

**arXiv ID:** 2612.36206 | [PDF](https://arxiv.org/pdf/2612.36206v1)

**作者:** Aleksandar Krnjaic `[一作]` (University of Technology Sydney), Dikai Liu `[通讯]` (University of Technology Sydney)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Transformer` `Reinforcement Learning` `Vision-Language-Action Model` `Multimodality` `Sequential`

视觉-语言-动作（VLA）模型在机器人操作任务中已展现出强大性能，但如何确定最优执行时长（即机器人在引入新的观测之前应执行多少个动作）仍是一个开放问题：较短的执行时长可实现及时纠错，而较长的执行时长则允许协调运动并减少推理频率。现有的执行时长自适应方法通常依赖从演示中获得的视觉或运动线索启发式规则来预测时长或触发重规划。PlanSpan 通过强化学习训练一个轻量级的时长策略来解决这一问题，该策略用于选择从冻结 VLA 提出的每个动作序列中执行多少个动作，并将时长选择建模为半马尔可夫决策过程，其中每个决策对应于执行所选动作前缀的整个过程。时长策略以所提出的动作序列、视觉特征和本体感知信息为条件，并使用单一的无折扣终端奖励进行训练。作者提出了 Horizon Wager 这一可解析求解的任务，并证明仅针对成功率优化的策略优于最佳固定基线，同时查询次数更少。实验表明，在 50 个 MetaWorld 任务上、针对两种 VLA 主干网络，与每个主干网络中成功率最高的基线相比，PlanSpan 的成功率提高了 7.9–10.5%，而每回合的 VLA 调用次数减少了 71.4–74.1%。

---

## 281. Power-SNR Matching Tradeoffs for Electrically Small Chu Antennas

**arXiv ID:** 2612.36201 | [PDF](https://arxiv.org/pdf/2612.36201v1)

**作者:** Nathaniel Paul Epperson `[一作]` (University of Tennessee), Mohamed Akrout `[通讯]` (University of Tennessee)

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文研究了接收系统射频前端的设计问题，重点通过灵敏度匹配框架探讨信噪比（SNR）与功率匹配之间的折中关系。作者将该框架推广至电小天线，采用Chu天线等效电路，以确定实现匹配所需的最小可行尺寸。对于单一频率下的无耗天线，该问题被发现具有尺寸不变性；然而，当引入基于Chu理论的天线损耗和带宽限制后，对于任一给定系统均会出现一个最小可行尺寸。该框架与已发表的灵敏度匹配接收机实测低噪声放大器（LNA）参数进行了验证对比，其噪声系数与实测值吻合至0.03 dB以内。此外，针对第一电模式和磁模式推导出的闭式尺寸极限，在跨越四个数量级的SNR裕量范围内，均与模型的数值解进行了验证并保持一致。

---

## 282. Learning the Logical Construction of Concepts: Autonomous, Completely Reducible and Intervenable Hierarchies

**arXiv ID:** 2612.36155 | [PDF](https://arxiv.org/pdf/2612.36155v1)

**作者:** Xiang Zhang `[一作]` (Qinghai University), Chunning Hou `[通讯]` (Qinghai Institute of Technology)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Representation Learning` `Image` `Benchmark`

概念瓶颈模型（CBM）虽使中间概念值显式化，但并未解释这些概念是如何被构建和组织的。作者提出了完全可约概念瓶颈模型（CR-CBM），该架构在单一的最小描述长度（MDL）目标下学习应构建哪些中间概念以及如何组织它们，在每个深度上都将个体化（individuation）与谓述（predication）分离，从而使一个概念能够定义另一个概念所描述的个体。每个概念和任务读出都展开为一个在冻结测量基上的可执行程序，从而实现忠实于图的执行以及严格局部、无需重训练的干预。在一个由参考规则从端点定义线段的几何基准中，CR-CBM自主地从测量点构建线段，并用它们来定义端点；当不提供链接监督时，自主的层级插入将端点的五随机种子平均测试F1从58.29%提升至79.35%。在一个八层级的层次结构中，两个任务共享一个无标注的谓词，独立执行在29个已学习的定义上复现了所有判断。在五个视觉基准中，感知模块冻结时，CR-CBM可扩展至50类的AwA2（每条规则2.1个条件；完全干预准确率98.26%），并在CELEBA-INCOMPLETE上取得最低的干扰概率偏移（0.1184；中位翻转率0.48%）。在无需重训练的情况下，删除CLEVR-HANS3上的一个虚假条件可将五随机种子平均OOD准确率从67.04%提升至74.09%（相比之下，类别局部的颜色掩蔽为71.79%），而在CLEVR-HANS7上进行四次对象范围的编辑则将其从67.94%提升至85.91%（+17.97个百分点）。

---

## 283. DeFusion: Decompiling Large Neural Networks from Optimized x86 Binaries

**arXiv ID:** 2612.36199 | [PDF](https://arxiv.org/pdf/2612.36199v1)

**作者:** Lianjing Wang `[一作]` (Hunan University), Ji Wang `[通讯]` (National University of Defense Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Convolutional Neural Network` `Transformer` `Large Language Model`

已部署的神经网络通常仅以经过优化、剥离后二进制文件的形式分发，这掩盖了算子类型、计算图拓扑、张量形状、算子属性和模型参数等高层模型信息，而这些信息对于白盒安全分析至关重要。现有的神经网络二进制反编译方法主要针对传统卷积神经网络，无法处理Transformer和大语言模型等大规模架构，这在很大程度上是由于现代AI编译器引入了复杂的算子融合。为填补这一空白，作者提出了DeFusion，据称这是首个能够从优化后的x86二进制文件反编译大语言模型的反编译框架，它将大语言模型的语义推理能力与精确的静态和动态程序分析相结合，以恢复融合算子内部的原始算子及其拓扑结构、属性、张量形状、模型参数和整体计算图。该框架在涵盖卷积神经网络、Transformer和大语言模型的18个神经网络上进行了评估，其中包括参数量超过七十亿的模型，并成功端到端地反编译了全部18个模型，恢复了包含多达十一个原始算子的复杂融合算子。这些结果表明，DeFusion将神经网络二进制反编译从传统卷积神经网络扩展到了Transformer和大语言模型。

---

## 284. Human-Grounded User Dynamics for Evaluating and Training Tool-Calling Agents

**arXiv ID:** 2612.36176 | [PDF](https://arxiv.org/pdf/2612.36176v1)

**作者:** Yike Shi `[一作]`, Hua Shen `[通讯]`

**关键词:** `Computation and Language` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Sequential` `Benchmark`

工具调用基准测试通常依赖大语言模型模拟器生成风格一致的顺从型用户对话，并主要依据最终结果来评判智能体，从而掩盖了现实场景中用户提出疑虑、拒绝认可、修改约束条件或在对话中途要求核实等失败情形。以往的非协作型基准仅涉及诸如"不耐烦"等固定特征，未能对用户行为在多轮交互中的演化进行建模，而仅关注结果的评估方式也遗漏了那些损害交互质量的中间失败。为弥补这些不足，作者以真实的人机对话为基础，形式化提出一个六维用户交互状态框架，将动态用户模拟与轮次级评估统一起来。他们在 τ³-bench 中引入七种固定目标的用户动态行为，结果表明这使五种智能体的任务成功率下降 7.97–14.95 个百分点；轮次级评估进一步揭示，在任务层面成功的运行中有 71.0–91.8% 仍包含至少一次局部失败，说明仅凭最终结果并不充分。仅在同质化的普通对话上进行微调并不能可靠地提升动态场景下的表现，甚至可能导致性能下降；而在动态轨迹上进行监督微调则使单次尝试的动态成功率（pass¹）提升 6.49–8.80 个百分点，并使局部失败在相对意义上减少 23.5–33.9%；值得注意的是，以此方式训练的 4B 模型不仅超越了 27B 的基座模型，即使在普通任务上也优于常规监督微调。

---

## 285. Inductive Biases in Natural Systems

**arXiv ID:** 2612.36167 | [PDF](https://arxiv.org/pdf/2612.36167v1)

**作者:** Michael J. Tarr `[一作]` `[通讯]` (Carnegie Mellon University), Michael J. Tarr (Carnegie Mellon University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Computational Efficiency` `Representation Learning` `Neural Architecture Search` `Review/Survey Paper`

本文考察了自然智能如何将计算解决方案编码为由基因决定的归纳偏置，这些偏置塑造神经架构并引导学习，并将其与依赖规模和经验性试错从零开始学习解决方案的当代人工智能方法进行了对比。作者识别出生物系统中归纳偏置的四种形式，并讨论了它们对人工系统的启示：将计算划分为专门化子系统的模块化组织；压缩并编码与行为相关信号的感知通路；组织空间地图并将信息路由至下游任务特定系统的局部与远程连接模式；以及逐步排序输入与学习目标的发育轨迹。本文认为，尽管规模仍是当代人工智能的核心，但收益递减、数据受限领域的约束以及对效率和泛化能力的要求正在推动该领域走向与生物学一致的设计。作者主张，植根于神经科学、认知科学和经典人工智能的理论驱动的归纳偏置提供了一条捷径，可以绕过演化的漫长过程，为学习和规模提供一个更为坚实的基础。

---

## 286. einsum++: An Optimizing Generalized Einsum Compiler

**arXiv ID:** 2612.36277 | [PDF](https://arxiv.org/pdf/2612.36277v1)

**作者:** Risi Kondor `[一作]` `[通讯]` (Intertwiner Inc.), Risi Kondor (Intertwiner Inc.)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Convolutional Neural Network`

einsum 算子受爱因斯坦求和约定中张量缩并的启发，在机器学习中被广泛用于紧凑地表达复杂的张量表达式。本文将 einsum 算子推广，以涵盖对等变神经网络至关重要的三种额外运算：卷积、稀疏聚合（gather）以及 Clebsch-Gordan 乘积。通过在单个 einsum 表达式中组合多种运算，作者得以实施后端优化，从而大幅提升性能。作者提出了 einsum++，这是一个编译器，能够以多种不同方式将此类广义 einsum 表达式转换为 C++ 和 CUDA 代码，并自动为给定硬件选择最快的变体。该工具可直接从 PyTorch 中调用，在其中充当广义 einsum 表达式的即时（JIT）编译器。

---

## 287. ManiOOV: Dual-Sided Manifold Learning for Few-Shot Out-of-Vocabulary Object Detection

**arXiv ID:** 2612.36264 | [PDF](https://arxiv.org/pdf/2612.36264v1)

**作者:** Chenghao Huang `[一作]` (Hebei University of Technology), Haiyong Chen `[通讯]` (Hebei University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Anomaly Detection` `Representation Learning` `Meta Learning` `Prompt Engineering` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

本文研究了小样本词表外（FOOV）目标检测这一挑战，其目标是在标注有限的条件下识别词表内（IV）目标，同时拒绝预定义词表之外的目标；由于词表外概念缺乏文本和视觉先验，导致词表内—词表外边界模糊，使该任务更加复杂。作者提出了 ManiOOV，一个双侧流形学习框架，通过文本和视觉两条路径对词表外概念进行建模。在文本侧，毛球语义挖掘（HSM）探索由词表内提示嵌入所构成的语义流形的不稳定区域，以合成伪词表外提示；在视觉侧，有限时间拉伸（FTS）构建由归因诱导的梯度流场，利用有限时间 Lyapunov 指数（FTLE）量化局部拉伸程度，并选取高分候选框作为伪词表外样本。词表内—词表外决策边界进一步由语言启发式流形损失（LIM）塑造，该损失在文本提示分布内强制实现流形感知的分离。在一个新引入的 FOOV 基准上的实验表明，该方法在不同的小样本设置下均能在提升词表外拒绝能力的同时保持较强的词表内识别性能。

---

## 288. Feeling Better Is Not Relating Better: Dynamic Working-Alliance Evaluation for Multi-Turn Emotional Support

**arXiv ID:** 2612.36246 | [PDF](https://arxiv.org/pdf/2612.36246v1)

**作者:** Haobo Liang `[一作]` (Lanzhou University), Minqiang Yang `[通讯]` (Lanzhou University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Large Language Model` `Ordinary Differential Equation` `Text` `Sequential` `Benchmark`

当前对大语言模型在心理咨询、角色扮演等情感支持任务中的评估，往往局限于静态对话，或仅追踪表层情绪效价，无法刻画关系在长期交互中的演化过程。为解决这一问题，作者提出了 RelTrajEval——一种以工作联盟（working alliance）概念为核心的轨迹式评估范式，聚焦情感联结与任务协作两个维度，旨在评估多轮对话中工作联盟的形成、破裂与修复。该框架定义了五组轨迹指标，涵盖基线水平、变化速率、质心、恢复缺口与存活恢复，并进一步构建了一个基于常微分方程（ODE）的轨迹早期预测模型，可泛化至未见过的支持者。在 11 个模型、112 个场景、1,232 段多轮对话上的评估揭示出基于情绪的指标所无法察觉的系统性失效，以及效价评分中显著的跨来访者漂移现象。作者报告称，相较于基于效价的评估方法，RelTrajEval 能更好地刻画长期关系演化，并提供更稳定的排序结果。

---

## 289. Optimal FPT Approximations for Capacitated Sum of Radii

**arXiv ID:** 2612.36267 | [PDF](https://arxiv.org/pdf/2612.36267v1)

**作者:** Hao Feng `[一作]` (Central South University), Qilong Feng `[通讯]` (Central South University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文确定了以设施数量 k 为参数的确定性固定参数可解（FPT）算法在容量约束最小化半径和（MSR）问题中的最优近似比，该问题要求在容量约束下将客户分配至至多 k 个设施，并使设施半径之和最小化。在假设 FPT ≠ W[1] 的前提下，作者涵盖了共置模型与供应商模型、均匀与非均匀容量、硬约束与软约束这八种组合，并从单一的装箱（packing）构造出发推导出下界。在共置模型中，下界从均匀容量情形的 2 跃升至非均匀容量情形的 3，即使所有容量都取自 {U−1, U} 时亦然；而在供应商模型中，均匀与非均匀容量情形的下界均为 3；对每个下界 b 以及任意固定的 0 < ε < 1，以 k 为参数达到 (b−ε)-近似是 NP-难的且是 W[1]-难的。作者用确定性算法匹配了这些下界，其中主要结果是对两种模型中任意容量情形给出 3-近似，该算法依赖于保载量交换（load-preserving exchanges），运行时间为 2^{O(k²)} n^{O(1)}。对于非均匀硬容量情形，这一结果改进了先前 3+2√2+ε ≈ 5.83+ε 的近似比以及同期工作得到的 5+ε 的近似比。此外，通过在设施之间调度剩余容量，作者对均匀共置 MSR 问题得到了 2-近似，运行时间为 2^{O(k⁴ log(2k))} n^{O(1)}。

---

## 290. hierPSI: Privacy-Preserving Threat Intelligence Sharing via Hierarchical Private Set Intersection

**arXiv ID:** 2612.36328 | [PDF](https://arxiv.org/pdf/2612.36328v1)

**作者:** Muhamad Felemban `[一作]` `[通讯]` (King Fahd University of Petroleum and Minerals), Muhamad Felemban (King Fahd University of Petroleum and Minerals)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

网络攻击活动往往在多个行业的受害者之间重复使用同一网络基础设施，这使得跨组织的IP黑名单比对成为一种有力的协同防御机制，但黑名单的直接公开披露受到隐私、竞争和监管方面的制约。为解决这一问题，本文将协同检测问题形式化为多方私有黑名单求交问题，并提出了一个名为hierPSI的框架，该框架利用了CIDR表示法下IPv4地址的两级结构。hierPSI分两个阶段运行：首先在/24网络前缀层面进行子网级PSI，以识别出被共同观测到的子网集合；随后仅在每一个共同观测到的子网内部执行主机级PSI，以恢复出精确的交集地址。由此得到的通信复杂度为O((n/ρ)·κ + |S*|·ρ·κ)，其中ρ为每个子网的平均主机数比率，κ为密码学元素的大小；当恶意活动集中于地址空间中较小的一部分时，相较于扁平化PSI可实现高达97%的降低。作者在PSI混合模型中证明了针对半诚实敌手基于模拟范式的安全性，刻画了这种层次化分解的泄露特征，并给出了一个涉及三个协作安全运营中心的详细实例。

---

## 291. SOPD-UIR: Generative Unified Image Restoration via Sub-trajectory On-Policy Distillation

**arXiv ID:** 2612.36321 | [PDF](https://arxiv.org/pdf/2612.36321v1)

**作者:** Qiaosi Yi `[一作]` (The Hong Kong Polytechnic University), Lei Zhang `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Knowledge Distillation` `Computational Efficiency` `Optimization` `Diffusion model` `Flow-based Model` `Image`

现有的生成式统一图像复原（UIR）方法通常依赖预训练的文本到图像先验来处理多种复原任务，但这会引入额外的架构开销。针对这一局限，本文提出了一种在策略蒸馏（on-policy distillation，OPD）后训练框架，由任务专属的教师模型沿统一学生模型自身的生成轨迹对其进行引导，从而在不对架构做任何修改的情况下提升复原性能。作者认为，UIR中有效的OPD同时取决于对学生生成轨迹的监督方式以及教师的监督目标；据此，本文为各个复原任务分别训练独立的教师模型，并采用速度空间对齐来实现轨迹监督。为降低全轨迹OPD的计算开销，本文进一步引入子轨迹OPD（Sub-trajectory OPD，SOPD）策略：在每次迭代中随机选取一个局部轨迹窗口进行梯度传播，从而在保留完整在策略展开（on-policy rollout）的同时，实现跨不同轨迹段的高效优化。该方法被命名为SOPD-UIR，并可进一步蒸馏为单步模型，以将其性能增益扩展到单步复原场景。大量实验表明，SOPD-UIR在多种任务上均能持续超越当前最先进方法，取得更优的复原性能。

---

## 292. AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation

**arXiv ID:** 2612.36316 | [PDF](https://arxiv.org/pdf/2612.36316v1)

**作者:** Sangwoo Kwon `[一作]` (Seoul National University), Jae W. Lee `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

面向端侧推理的大语言模型激进后训练量化会严重损害精度，而恢复精度通常需要额外的校正数据，但设备内存容量限制了可存储的数据量。从二级内存预取校正数据可以突破这一容量限制，但受限于传输带宽，只有紧凑的低秩补偿方案才具备可行性。作者提出了输入分区级补偿（IPC）机制，该机制在二级内存中为不同输入区域存储专门的低秩补偿器，且不增加每个输入所调取的数据量；在此基础上构建了系统AquaPIC，它融合了面向输出误差的对齐聚类、共享块级分区以及轻量级基于残差的分区估计器，在前序计算块仍在执行时即选择并预取相应的补偿器。在两种大语言模型和两种量化方法上的评估表明，AquaPIC在2-bit量化下将零样本精度平均提升6.8个百分点，优于同秩的最强基线方法，而在独立GPU与统一内存两种配置下仅引入2.26%的平均延迟开销。

---

## 293. Where Precision Matters: Selection-Regret Learning for Quantized SAM 2

**arXiv ID:** 2612.36310 | [PDF](https://arxiv.org/pdf/2612.36310v1)

**作者:** Jaein Lee `[一作]`, YoungJoon Yoo `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Compression` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Image` `Video`

分割一切模型2（SAM 2）会为每个提示生成多个掩码候选，并通过一个预测IoU头从中进行选择，但现有的量化目标函数是独立评估各个候选的，无法保护这一选择过程。作者提出了一种混合精度量化方法，联合学习各层权重与位宽，并引入一个相对于教师模型的选择后悔（selection-regret）目标函数，该目标仅惩罚量化选择器相对于其全精度教师模型所额外损失的掩码质量。对视频传播单元进行的受控精度扫描实验表明，当候选质量仍与全精度相差不到百分之零点五时，硬选择的准确率在8位精度下就已显著退化，且这种损害随传播深度增加而加剧；值得注意的是，仅使用分割损失学得的精度会集中在与两条独立路径所识别的预测IoU接口相同的位置。在平均精度为4.79位时，该方法在SAM 2.1 Base+上取得了71.1的SA-V J&F和0.743的COCO mIoU，而两种相同预算下的混合精度基线虽能保持COCO精度，但在视频上却低于2.4。在相同预算下，后悔目标函数同时提升了候选集质量与所选掩码质量，二者的配对置信区间均不包含零。

---

## 294. RwR: Reconstructing High-Resolution Features without Reconstruction Loss

**arXiv ID:** 2612.36271 | [PDF](https://arxiv.org/pdf/2612.36271v1)

**作者:** MinKyu Lee `[一作]` (Sungkyunkwan University), Jae-Pil Heo `[通讯]` (Sungkyunkwan University)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Representation Learning` `Image`

本文研究了通用特征上采样问题，即利用预测的卷积核聚合低分辨率特征，从任意视觉基础模型中恢复高分辨率特征。作者指出，现有方法仅通过输出层面的重建损失对该卷积核进行间接监督，这可能导致模型依赖低层捷径信息（如RGB外观或空间邻近性）而非语义一致性。他们证明，直接由高分辨率到低分辨率特征相似度构建的"神谕核"（oracle kernel）在无需任何训练的情况下，已经优于近期最先进的可学习特征上采样方法，表明语义一致的聚合是可行的。基于这一发现，他们提出了"无重建损失的重建"（Reconstruction without Reconstruction loss，RwR）方法，该方法以神谕核为目标直接监督预测的卷积核。作者报告称，RwR学习到的卷积核能够跨不同视觉基础模型进行迁移，显著优于以往的通用上采样方法，且所学卷积核更倾向于语义一致的区域而非低层捷径信息。

---

## 295. Graph Neural Networks for Capturing System Structure in Surrogate Simulation Models

**arXiv ID:** 2612.36302 | [PDF](https://arxiv.org/pdf/2612.36302v1)

**作者:** Wang Cen `[一作]` (University of Massachusetts Amherst), Peter J. Haas `[通讯]` (University of Massachusetts Amherst)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Optimization` `Computational Efficiency` `Graph Neural Network` `Recurrent Neural Network` `Auto Encoder` `Graph` `Tabular`

本文针对现有元建模方法（如随机克里金法和标准神经网络）的局限性展开研究，这些方法仅适用于固定长度的数值输入向量和标量输出，无法处理结构随设计变化的仿真模型（例如排队网络拓扑或随机活动网络布局）。作者提出了一个仿真元建模框架，利用图神经网络（GrNNs）对可变图结构以及实数值和整数有序参数进行编码，从而生成"图元模型"（GMMs），并进一步将GrNNs与生成式神经网络（条件变分自编码器和长短期记忆网络）相结合，使得单个已拟合的元模型即可生成诸如期望值E[Y]、来自输出分布的独立同分布样本或模拟仿真动态的随机过程轨迹等汇总统计量，从而实现对任意输出统计量的估计。作者提出了一种名为HiLo的新型训练方法，该方法利用公共随机数和差分学习，在不损失精度的前提下大幅降低仿真开销；对HiLo的无限宽神经网络分析提供了作者所称的神经网络元建模与经典高斯过程（随机克里金）元建模之间的首个正式联系，并推导出闭式渐近表达式，揭示了HiLo在何时以及为何优于直接训练。实验结果表明，GMMs能够准确地对多种仿真模型进行建模，且HiLo优于通用的主动学习方法，将所需的训练仿真重复次数减少了约80%。

---

## 296. See the Deck, Remember What Works: Aesthetic Slide Generation through Experience Accumulation

**arXiv ID:** 2612.36288 | [PDF](https://arxiv.org/pdf/2612.36288v1)

**作者:** Daixian Liu `[一作]` (Tsinghua University), Philip S. Yu `[通讯]` (University of Illinois Chicago)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Recommendation System` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality` `Benchmark`

基于大语言模型的幻灯片生成智能体常常产出视觉上单调乏味的演示文稿，缺乏面向整套演示文稿的美学反馈机制，也无法跨任务复用成功的设计决策。为解决这一问题，本文提出了TasteSlides框架，将演示文稿级别的整体视觉优化与不断积累的设计经验相结合：该框架首先生成自由组织的幻灯片初稿，进而诊断其在视觉细节、配色协调性和色彩变化方面的不足，提出有针对性的修改建议，并仅保留那些既能提升目标美学指标、又能满足整套演示文稿在视觉、内容与渲染方面要求的修改。经验证的修改会被提炼为TasteBank——一个以视觉证据为依据的情境化设计指导记忆库，它可跨任务不断整合沉淀，并在后续演示文稿生成中检索相关指导，且无需更新模型权重。在SlidesGen-Bench上涵盖189项任务、四种骨干模型的评测中，TasteSlides的总美学得分较两个开源基线中较优者提升了13.18至16.03分，同时保持了较高的内容保真度；在一项人工研究中，其整体视觉吸引力对AutoPresent的胜率为94.3%，对DeepPresenter的胜率为85.7%。

---

## 297. ADIS-Law: Unified Scaling Laws for Annealing-Phase Domain Injection in Large Language Models

**arXiv ID:** 2612.36285 | [PDF](https://arxiv.org/pdf/2612.36285v1)

**作者:** Lyuxin Xue `[一作]`, Xin Zhang `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Hyperparameter Search` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

持续预训练（CPT）在学习率退火阶段能够将领域特定知识注入大语言模型，但实践者面临一个极具挑战性的优化空间，需要同时选择注入比例、数据混合配比以及重预热峰值学习率。现有的缩放定律未能对这些相互作用的变量进行全面整合与耦合建模，导致在未见过的注入配置下难以可靠地预测其权衡关系与最终收敛结果。为解决这一问题，作者提出了ADIS-Law（退火阶段领域注入缩放定律），这是一个参数化框架，将训练后期的分布偏移建模为对基础预训练轨迹的物理扰动，并形式化了两种相反的宏观行为：通用领域性能遵循线性遗忘—恢复过程，而目标领域适应则遵循幂律适应趋势。在数据预算与模型规模的外推实验中，ADIS-Law预测目标领域轨迹的平均斯皮尔曼相关系数达0.951，对尾部损失的预测相对误差低于5%。此外，该框架能够在外推规模下预测最优注入策略，对目标规模的候选策略进行排序的平均斯皮尔曼相关系数为0.936，从而提供了一种数据驱动的策略选择方法，取代了在关键超参数上进行盲目网格搜索的做法。

---

## 298. Models See More Than They Say: The Answer Bottleneck in Multimodal Language Models

**arXiv ID:** 2612.36278 | [PDF](https://arxiv.org/pdf/2612.36278v1)

**作者:** Hong-Han Wang `[一作]` (University of Science and Technology of China), Hu Ding `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

多模态语言模型能够编码有用的视觉信息，却仍会给出错误答案，本工作通过"引导式答案空间"（Guided Answer Space, GAS）——一个显式的候选答案集合，用以约束模型必须从中辨别的备选项——来考察这一落差。作者在保持图像、问题和目标答案不变的前提下改变GAS，并对中间表征进行干预，从而为存在"答案瓶颈"（Answer Bottleneck）提供了证据：即在从已编码的视觉证据中确定正确答案这一环节上存在瓶颈。他们发现，中间视觉表征已经为准确的开放式回答提供了实质性支持，既能帮助挽回因图像损坏而损失的准确率，即便在后续层中将这些表征的状态固定不变，其贡献仍有相当部分得以保留。在TextVQA和GQA上评测的十一个模型中，二选一判别所依赖的视觉token所跨越的层数少于开放式作答，中位差异相当于模型深度的42%；而扩大GAS会使这种依赖延伸到更深的层。基于这些发现，作者设计了一种两阶段推理流程：先由其他模型的答案构建GAS，再在不接触真实标注的情况下从中选出最终答案；仅使用另外两个模型各一个答案，该流程即可纠正目标模型开放式作答中三分之一的原始错误，并将准确率提升2.49个百分点，而从目标模型自身采样更多答案则未带来任何收益。这些结果表明，答案形式要求会塑造解码器对视觉证据的依赖程度，且模型能够识别出它们自身无法生成的正确答案。

---

## 299. LLM-PTP: A Transparent and Adaptive GPU+PIM Co-Design for LLM Inference

**arXiv ID:** 2612.36251 | [PDF](https://arxiv.org/pdf/2612.36251v1)

**作者:** Gang Liu `[一作]` (University of Electronic Science and Technology of China), Lixin Duan `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

大语言模型推理呈现出明显的阶段非对称性：预填充阶段基本属于计算密集型，而解码阶段则日益受限于访存密集的KV缓存访问。现有的GPU+PIM（存内处理）异构架构存在GPU侧数据布局适配开销高昂、静态卸载决策无法跟踪运行时动态变化、以及对在线数据布局维护支持薄弱等问题。针对这些局限，本文提出LLM-PTP，一种面向大语言模型推理、具备透明地址管理能力的GPU+PIM协同设计。该方案引入了基于SRAM与ATU的翻译层，将GPU请求与PIM物理组织结构解耦，从而消除了GPU侧显式的数据重排，并结合逐层运行时校正调度器与活动/影子双表机制，以支持自适应算子放置和低干扰的在线重映射。基于gem5的评估表明，与PAISE相比，LLM-PTP在GPT-2上端到端解码性能最高提升4.3%，在Llama2-7B上最高提升4.0%，同时显著降低了PIM入站适配开销，且在线重映射带来的平均开销可忽略不计，表明LLM-PTP为长上下文大语言模型推理提供了一种实用且高效的GPU+PIM架构。

---

## 300. SyncTAP: Tracking Any Point from Unsynchronized Multi-View Videos

**arXiv ID:** 2612.36259 | [PDF](https://arxiv.org/pdf/2612.36259v1)

**作者:** Semyeong Yu `[一作]` (Korea Advanced Institute of Science and Technology), Munchurl Kim `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Optimization` `Transformer` `Optical Flow` `Video` `Image`

多视角三维点跟踪通常假设输入视频在时间上是对齐的，而即使存在微小的时间偏移也会导致对极几何失效，破坏跨视角特征聚合，从而严重降低跟踪性能。针对这一问题，本文提出了SyncTAP，一个统一的框架，能够从非同步的多视角视频中联合估计亚帧级的各视角时间偏移以及高保真的一一对应二维/三维轨迹。该方法首先采用基于对极约束的时间偏移初始化（EpiInit），利用对极约束与二阶泰勒展开解析地求解初始时间偏移；随后进入基于Transformer的精化阶段，该阶段交替执行基于对极约束的时间偏移精化（EpiRef）模块——通过Sampson误差曲面更新时间偏移，以及时空跨视角（STCV）注意力模块——借助专为在时间错位条件下实现鲁棒特征聚合而设计的新型注意力层来精化二维/三维轨迹。这种联合优化在同步精度与跟踪精度之间形成了相互促进的良性循环。大量实验表明，SyncTAP达到了亚帧级的同步精度，显著优于当前最先进的基于视觉的同步方法，为非同步条件下的多视角跟踪建立了一个稳健的新基线。

---

## 301. Post-Training Loops Do Work in Hybrid LLMs

**arXiv ID:** 2612.36244 | [PDF](https://arxiv.org/pdf/2612.36244v1)

**作者:** Binghui Xie `[一作]` (Knowin AI), Yinchuan Li `[通讯]` (Knowin AI)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

本文研究预训练的混合式 Transformer 能否通过在推理阶段复用其中间层来提升推理能力，并仅将后训练（post-training）作为适应机制。作者在冻结两侧层的同时训练共享的中间层，并引入一个小型门控单元来控制从第一遍到第二遍的信息流动，该方法应用于 9B 和 27B 的混合模型。在数学与科学类问题上，当循环模型与单次前向模型均严格使用 1,024 个思考 token 时，循环方法在 9B 模型上比相匹配的单次前向基线高出 4.8 个百分点，在 27B 模型上高出 4.7 个百分点。在 65K 生成预算下，27B 循环模型在数学、科学和代码上的综合准确率为 88.3%，而预训练模型为 86.0%，同时平均少用 50% 的思考 token。此外，在 9B 模型上，保持各自独立的循环状态但共享同一份注意力缓存，可在思考长度相同的条件下保留第二遍带来增益的 91%，且无需重新训练，也不会为每个 token 增加额外的注意力 KV 缓存开销。

---

## 302. REDDI: Exploring the Everyday Uses and Roles of a Conversational Agent in Residential Care

**arXiv ID:** 2612.36299 | [PDF](https://arxiv.org/pdf/2612.36299v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Agentic AI` `Audio` `Text` `Multimodality`

尽管对话式智能体为养老机构的陪伴提供了新的可能，但入住者如何将这类技术融入日常生活并与其角色进行协商，仍有待深入探究。作者介绍了REDDI——一款对话式人工智能音箱，其与九位专业护理人员通过工作坊共同调整适配，并在为期两周的时间内部署给27位入住者使用。基于683次互动会话（总计7,524.4分钟）、实地观察以及54次访谈，该研究考察了日常使用模式以及入住者对该智能体的理解。研究发现，音乐播放与随意闲聊占据主导，其使用程度受到护理日程安排、个人兴趣以及人际互动可获得性的影响。入住者通过多重相互重叠的角色来理解REDDI，包括媒体设备、助手、环境化的存在以及陪伴者；熟悉感通过重复性的活动逐渐形成，而对话的响应能力及对话失败则塑造了他们对关系的解读。入住者还会调整自己的说话方式，并主动打断或转移互动方向。这表明，未来面向养老机构的对话式智能体应支持灵活的角色定位、易于使用的交互方式、由入住者掌控，并在既有社会关系中明确其能力边界。

---

## 303. Leveraging Dialogues for Contribution Attribution in Human-AI Co-Writing

**arXiv ID:** 2612.36315 | [PDF](https://arxiv.org/pdf/2612.36315v1)

**作者:** Minju Park `[一作]` (University of British Columbia), Vered Shwartz `[通讯]` (University of British Columbia)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

基于对话的大语言模型助手已将AI辅助写作转变为一种多轮人机协作写作过程，这引发了对各方贡献程度加以理解的需求，尤其是在写作者必须对自身AI使用情况进行反思或说明的情境下。贡献归因之所以困难，是因为想法与措辞可能在人机各轮次之间被反复引入、修改和组合，使得仅凭最终成品难以追溯其来源。作者提出了两种方法，将底层对话作为丰富但尚未被充分挖掘的归因证据来源：一是基于大语言模型的归因方法，即直接从对话中估计各方贡献；二是DART（基于对话的递归追溯归因）方法，这是一种通过递归追溯各轮次贡献的算法方法。为便于评估，作者从71个公开的人机协作写作会话中构建了专家标注数据集，共包含6,316个句子及相应的人类与AI贡献标签。评估结果表明，基于大语言模型的归因方法与DART方法总体上均优于仅考虑最终成品的归因方法，显示出对话作为贡献归因上下文的價值。该工作将基于对话的贡献归因确立为一项新兴任务，为其评估提供了专家标注数据集，并提出了两种互补的解决方法。

---

## 304. What Does a Fitted Temperature Measure?

**arXiv ID:** 2612.36237 | [PDF](https://arxiv.org/pdf/2612.36237v1)

**作者:** Noriaki Abe `[一作]` (Nagaoka University of Technology), Gendo Kumoi `[通讯]` (Nagaoka University of Technology)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Image`

温度缩放通过单一标量 T 来校准分类器，该标量在验证集上最小化负对数似然；在 logit 空间的加性高斯噪声模型下，T 常被解释为噪声水平。本文表明这一解释并不成立，转而刻画了拟合温度 T_eff（即 Platt 缩放斜率的倒数）实际度量的是什么。当真实 logit 具有有限方差时，T_eff 度量的是噪声平滑与向先验收缩两者的乘积；若分类器 logit 与真实 logit 具有相同的尺度，则可观测的 logit 方差能将这两个因子分离开来，从而在不知道真实 logit 的情况下估计出 logit 误差方差。然而，一旦允许存在尺度失配，logit 误差方差便不再是点识别的：在高斯性与 probit 近似下，所给出的识别集（具有闭式表达）仅提供分类器 logit 尺度系数 α 的上界 α ≤ T_eff 以及 logit 误差方差的一个下界，这意味着 α = 1 可以被否定却永远无法被确认。实现点识别的途径要么需要不切实际的大样本量，要么在作者半合成设置中所观察到的样本规模下会因假设被违背而失效。在一项针对 CIFAR-10/100 的半合成实验中，共 52,200 个列-轮次（column-epoch）观测且真实 logit 已知，上界在 99.9% 的观测中成立，且在所有 α ≤ 0.95 的观测中，估计量都低估了 logit 误差方差。作者强调，其贡献在于对拟合温度的理论解释，而非校准性能的提升。

---

## 305. Impact of Adjacent-Channel Interference Between Private 5G CBRS and Commercial 5G Networks

**arXiv ID:** 2612.36314 | [PDF](https://arxiv.org/pdf/2612.36314v1)

**作者:** Joshua Roy Palathinkal `[一作]` (University of Notre Dame), Monisha Ghosh `[通讯]` (University of Notre Dame)

**关键词:** `Networking and Internet Architecture`

公民宽带无线电服务（CBRS）频段与商用5G运营商频段相邻且两侧均无保护频带，而C波段手机的功率限制近期翻了一倍，但关于这些网络如何相互影响的实地证据仍然稀缺。本工作测量了私有独立组网5G CBRS网络与C波段及3.45 GHz频段商用网络之间的邻道干扰影响。在时分双工（TDD）时隙模式未对齐的情况下，与CBRS手机相邻的一台C波段手机使CBRS下行吞吐量从105 Mbps降至9 Mbps，仅为基线的8%，尽管下行符号仅有29%发生重叠；第三层（层3）无线资源控制（RRC）日志揭示了两个网络上采取的干扰缓解措施，可解释为何损失超过了重叠比例。对齐TDD模式后，两个网络均能保持至少95%的吞吐量，但对齐后使处于小区边缘的CBRS手机受到来自距CBRS基站20米处一台C波段手机的上行干扰，其上行吞吐量降至基线的16%。链路预算估计，这种上行损耗可能在距基站约35米范围内发生，而在新的翻倍功率限制下约70米范围内可能发生。测量还表明，在3550 MHz频段边缘的CBRS载波相比远离边缘的载波损失了约10 dB覆盖，且在密集和稀疏用户场景下均如此。作者希望这些结果能为无保护频带保护下相邻频段的功率限制与部署实践提供参考，以应对更多中频频段开放用于TDD的情况。

---

## 306. When Does the Harness Matter for LLM-Driven Discovery?

**arXiv ID:** 2612.36303 | [PDF](https://arxiv.org/pdf/2612.36303v1)

**作者:** Furong Jia `[一作]` (Duke University), Akash Srivastava `[通讯]` (RedHat Harness Engineering)

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了在由大语言模型驱动的科学发现中，搜索框架（search harness）的选择何时变得重要。所谓LLM驱动的发现，是指将语言模型与一个搜索框架相结合，迭代地生成、执行并评估候选解的范式。由于新的搜索框架通常在不同的任务、模型和预算条件下进行评估，直接比较十分困难；为此，作者对十一种搜索框架——涵盖独立采样、贪心精炼、树搜索、进化搜索以及智能体引导搜索——进行了基准测试，任务涵盖数学构造、GPU核优化和语言模型训练五大类，并使用两种模型骨干和统一的评估器，在两个预算维度（API成本与已评估候选解数量）下进行对比。结果表明，在多数设置下搜索框架优于独立采样，且选择搜索框架往往比升级模型更为重要，但表现最佳的框架同时取决于所用模型和预算维度。在相同API成本下，某些框架提出的候选解数量几乎是其他框架的20倍，因此更换预算计量单位会使一半的任务—模型组合中的最优框架排名发生变化，而更换模型则会逆转41%的框架两两之间的排序，并决定贪心精炼能否从由编码智能体执行循环（而非固定流水线）中获益。此外，得分相近的搜索框架往往通过不同的程序达到该得分，同一框架的多次运行也会遵循不同的搜索路径，因此作者呼吁在比较搜索框架时应跨多个模型和预算维度进行，并对所发现的程序本身加以考察。

---

## 307. Use, but Verify: The Promise and Limits of AI in Psychological Research

**arXiv ID:** 2612.36309 | [PDF](https://arxiv.org/pdf/2612.36309v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Retrieval` `Data Synthesis` `AI Code Assistant` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Tabular` `Review/Survey Paper` `Benchmark`

本叙述性综述考察了大型语言模型（LLMs）在心理学研究中的四种用途——厘清构念定义与辅助证据综合、协助数据建模（包括处理敏感数据）、审阅稿件，以及以不同自主程度开展研究——并评估了每种用途所能可靠实现之效果的证据。独立评估显示，基于LLM的文献检索智能体在数据抽取上接近人类准确率（在一项心理学综述中为81.4%对86.7%），但检索灵敏度明显更低（25.5%至69.2%，而常规检索为92.3%至98.0%）。基于嵌入的方法能够检测构念重叠并从文本预测条目间相关，被认定为对量表发展最具验证基础的贡献；而对话式的"氛围建模"（vibe modelling）可支持探索性、苏格拉底式的模型建构，但存在分析灵活性未被报告的风险。就敏感数据而言，让LLM依据元数据编写模拟代码，比让其生成合成数据行或将数据上传至云端合成工具更为稳妥；LLM的审阅意见与人类审阅者意见的重合程度，大致相当于两位人类审阅者之间的重合程度，然而多数出版方与资助机构仍禁止上传机密稿件。自主的"AI科学家"系统已产出一篇在会议研讨会通过同行评议的稿件，但此类系统在独立评估中往往表现不佳，在最近一项多系统基准测试中得分接近下限。本综述 concludes，现有证据支持一种由人类主导的模式：研究者设定结构，AI起草可核查的组成部分，研究者加以验证——这一模式尤其契合蒙特卡洛模拟研究，因为其真值已知——并为实践者提供了一份十点核查清单。

---

## 308. Trajectory-aware Differentiable Blur Augmentation for Image Deblurring

**arXiv ID:** 2612.36257 | [PDF](https://arxiv.org/pdf/2612.36257v1)

**作者:** Juhyun Bae `[一作]` (Korea University), Seung-Won Jung `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Data-Centric Learning` `Data Synthesis` `Image`

本文研究了图像去模糊问题，其中相机抖动和物体运动产生的运动模糊会降低图像质量，而收集涵盖多样运动模式的模糊—清晰训练图像对代价高昂。现有的模糊增强方法主要通过对模糊幅度和方向进行随机扰动来增加模糊模式的多样性，这限制了其探索真实模糊形成背后多样运动轨迹的能力。为克服这一不足，作者提出了一种可微分的轨迹感知模糊增强框架，通过轨迹建模显式扩展运动空间覆盖范围。该框架引入了全局轨迹感知增强（GTA）模块，利用运动动力学和轨迹基元对相机运动进行参数化，以合成多样的运动轨迹；以及局部轨迹感知增强（LTA）模块，用于建模空间变化的局部运动，从而捕捉多样的局部模糊变化并进一步丰富模糊多样性。可微分的公式化设计使轨迹增强能够通过去模糊目标进行联合优化。作者报告称，该框架在标准训练设置和有限数据训练设置下均提升了模糊多样性和去模糊性能。

---

## 309. Same Advisory, Different Answer: Encoding Equivalence Failures in OSV Vulnerability Consumers

**arXiv ID:** 2612.36260 | [PDF](https://arxiv.org/pdf/2612.36260v1)

**作者:** Chaitanya Vilas Garware `[一作]` `[通讯]`, Chaitanya Vilas Garware

**关键词:** `Cryptography and Security` `Safty and Privacy` `Data-Centric Learning` `Text` `Benchmark`

本文研究了同一份开源漏洞（OSV）格式安全公告在采用不同结构布局时，如何导致依赖审计工具给出不同的升级建议，研究数据为 Python 包索引（PyPI）26,952 条安全公告的冻结导出。作者依据 OSV 模式推导出七种布局重写方式，对其中五种在三个版本固定的工具（OSV-Scanner 2.5.1、pip-audit 2.10.1 和 uv 0.13.7）上执行，并分别追踪公告归属、提取出的修复版本以及升级决策。在 OSV-Scanner 的离线模式下，重新排序版本区间使 325 个包中 41,117 个发布版本里的 87 个改变了公告集合，新增了 98 个"发布版本—公告"配对；pip-audit 的可选 OSV 后端在 13,685 个符合条件的"公告—包"配对中有 1,907 个遗漏了已声明的修复版本，而对区间重新分组使 15 个受控决策中的 9 个发生变化（这些决策基于四条被选中的公告）；uv 0.13.7 在所测试的五条记录上保留了全部已声明的修复版本，仅有显示顺序和重复项的差异。另一项从"修复版本被遗漏的公告—包配对"出发的重放实验发现，在每条返回的公告中都恢复被遗漏的版本会使 5,647 个决策中的 1,741 个发生改变，而仅在选中的公告中恢复则与在所有公告中恢复相比，在 5,647 个案例中有 1,555 个给出不同的决策；除 TensorFlow 之外，816 次跳过中有 385 次转变为针对已列出、未被撤回的正式版本的升级建议，即便在 pip-audit 完整解析了所选公告的对照样本中，完全恢复仍改变了 511 个决策中的 69 个。作者指出，该重放实验衡量的是固定配置下的建议结果，并未估计其对实际安装的影响。

---

## 310. PiPCount: Density-Point Feature Coupling for Open-World Counting

**arXiv ID:** 2612.36241 | [PDF](https://arxiv.org/pdf/2612.36241v1)

**作者:** Shun Peng `[一作]` (Hunan University), Yi Kuang `[通讯]` (University of Waterloo)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Image` `Text` `Multimodality` `Benchmark`

本文研究了开放世界目标计数这一挑战，探索如何将基于点的监督与基于密度图的监督相结合，以克服二者各自的局限。基于点的方法在密集场景中具有优势，并能给出可靠的实例级预测，但当其依赖局部特征时缺乏明确的目标范围或尺度信息，导致大型或稀疏目标难以与背景区分；相比之下，密度图将场景表示为连续的空间分布，天然地捕捉了与尺度相关的间距信息，并提供了基于点的方法所缺失的上下文信息。作者提出了像素级点计数器（PiPCount），将密度特征耦合进点预测头，使点计数的验证集MAE提升了19.48%。他们进一步引入了间距感知匹配器，以在稀疏场景中保持稳健的点预测，并设计了密度特征增强器，为点预测头优化密度特征。在文本引导的基准测试上，PiPCount优于现有的基于点的方法，并在几乎所有评估指标上取得了最先进的性能。

---

## 311. PanelPatch: Editing Manga Layouts through Dialogue

**arXiv ID:** 2612.36238 | [PDF](https://arxiv.org/pdf/2612.36238v1)

**作者:** Jiaming Liu `[一作]` (Nanjing University of Aeronautics and Astronautics), Jun Tang `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Artificial Intelligence` `Object Detection` `Image` `Text`

PanelPatch 是一个通过对话式指令编辑漫画分格布局的系统，它所要解决的难题在于：被引用的对话气泡其身份标识保持不变，而所需的位移修改却取决于该气泡当前的尺寸。当基于转录的方法失效时，PanelPatch 转而将引号内的文字直接与候选裁剪区域进行匹配打分，从而确定空间约束，并在同一气泡标识符下存储更新后的边界框坐标。在 540 个带有标注边界框的可行 Manga109 请求上，PanelPatch 精确完成了 83.33% 的编辑，而贪心转录方法为 50.74%；当对相同边界框应用漫画 OCR 时，精确编辑率分别达到 PanelPatch 98.52% 与最近匹配法 97.04%。然而，在完整扫描页上，该系统仅精确完成了 20.00% 的编辑，表明在更接近真实条件的场景下性能出现大幅下降。作者还指出一个边界条件：对于"移动至接触"的操作，相邻两边上大小相等的误差在位移计算中会相互抵消，却仍会保留在返回的坐标中。

---

## 312. Feedback Is Not a Free Lunch: The Exploration Cost of Auxiliary Information in Agentic Algorithm Discovery

**arXiv ID:** 2612.36306 | [PDF](https://arxiv.org/pdf/2612.36306v1)

**作者:** Shuhan Zhang `[一作]` (Georgia Institute of Technology), Hongyuan Zha `[通讯]` (The Chinese University of Hong Kong, Shenzhen)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

通过编写、测试和修改程序来发现算法的大语言模型智能体，不仅会获得测试分数，还会获得描述程序行为的真实辅助反馈。作者研究了此类辅助反馈是否有益，发现即便是真实的反馈也并非免费的午餐：在一项涵盖15个算法与工程任务的匹配研究中，加入辅助反馈在某些任务上提升了所找到的最佳分数，但在另一些任务上却使其降低。为理解这一混合结果，作者考察了智能体在数据中心控制任务中尝试的程序，发现对于五个模型中的每一个，持续提供辅助反馈的最佳运行所获得的分数更低，且在使用信息选择控制动作时尝试的新颖方式也更少，这表明存在一种探索代价：诊断信息有助于改进一个有前景的思路，而反复依赖它们会限制对替代方案的探索。一个受控的辅助引导贝叶斯优化设置说明了这种权衡如何产生：同一真实信号在中等引导强度下能改善搜索，但在强引导强度下可能使搜索错过更优区域，而移除该引导则能让探索重新展开。固定历史的智能体续写进一步表明，移除辅助诊断信息相比保留它们能够改善后续的发现，这些结果共同表明，反馈应当帮助智能体改进有前景的思路，同时为探索替代方案留出空间。

---

## 313. FLEX: Online Polygon Exploration on Grids via Flow Matching

**arXiv ID:** 2612.36295 | [PDF](https://arxiv.org/pdf/2612.36295v1)

**作者:** Piyush Kumar `[一作]` (University of Texas at Austin), Volkan Isler `[通讯]` (University of Texas at Austin)

**关键词:** `Artificial Intelligence` `Optimization` `Robotic Intelligence` `Flow-based Model` `Rectified Flow` `Image` `Sequential`

守望者路径问题（Watchman Route Problem, WRP）旨在寻找一条最短路径，使智能体在行进过程中能够观测到环境中的每一个位置；在其在线变体中，地图事先未知，智能体必须在探索的同时依据已有观测决定下一步移动方向。基于前沿（frontier）的探索是求解WRP的一种实用启发式方法，它反复引导智能体朝向已探索区域与未探索区域之间最近的边界，近期已有工作将深度强化学习用于改进探索。本文提出了基于流的探索方法（Flow-based Exploration, FLEX），这是一种生成式方法，将下一步移动的选择建模为图像空间中的路径预测：以智能体当前的部分观测（已知障碍物、智能体位置以及未探索区域）为条件，由一个整流流（rectified flow）模型生成表示可能探索路径的热力图。FLEX仅通过流匹配（flow matching）针对近最优的离线覆盖路径进行训练，其监督目标是带时间折扣的轨迹热力图（彗星尾状，comet-tail），该目标编码了路径未来若干步的走向与方向，而不仅仅是下一个单元格。在具有不同尺寸和视野范围的网格环境中，FLEX始终优于经典启发式方法和强化学习基线，相对于近最优离线覆盖路径的平均竞争比介于1.12至1.30之间，而最强的学习型基线为1.25至1.40。

---

## 314. Recovering documented subsystem boundaries from flattened Simulink models: A benchmark of architectural granularity and resolution transfer

**arXiv ID:** 2612.36296 | [PDF](https://arxiv.org/pdf/2612.36296v1)

**作者:** Jinho Jeong `[一作]` (Yonsei University), Jongeun Choi `[通讯]` (Yonsei University)

**关键词:** `Software Engineering` `Optimization` `Hyperparameter Search` `Benchmark` `Graph`

本研究聚焦于从扁平化的Simulink模型中恢复已有文档记录的架构子系统边界这一难题：当模型在交换或重组过程中丧失层次结构后，工程师只能依据连接关系重建候选的顶层边界。作者以基准测试方式考察了自动划分在多大程度上能可靠地恢复已有文档记录的Simulink子系统层次结构，并研究了哪些边界错误可能被聚合的聚类评分所掩盖。在已注册的SLNET复现研究中，使用130个训练模型和249个留出模型（叶节点数为15–60），整模块移动优于未经调优的单组件移动，但未能达到复现标准，也未确立相对于经调优单组件移动的非劣效性，并且落后于经调优的精确模块度方法。该研究还考察了将来自所有已连接叶节点的未更改预测（R0，其中根直接连接的叶节点视为单元素簇）重新评分至子系统内部（R1）时，整模块移动相对于R0经调优单组件移动的平均差值如何从接近零（−0.004）变为+0.046的调整兰德指数（ARI），表明评估粒度会显著影响所观察到的性能差异。一项前瞻性测试在全部379个小模型上训练了Leiden分辨率选择器，并在来自327个互不重叠项目/重复单元的380个较大模型上进行评估，发现其平均R1 ARI相对于在小模型上训练的公共分辨率（γ = 0.50）提升了0.032（95%单元区间为[0.011, 0.053]）。探索性的事后分析进一步显示，在R1下固定γ = 0.25相比γ = 0.50提升了0.031，而在R0下仅提升0.008（区间为[−0.009, 0.026]）；同时，被拆分的多叶子系统比例下降（从56.1%降至45.5%），但被隐藏在预测分组内部的跨子系统连接却增多（从83.4%升至88.5%），这说明较低的分辨率可能同时改善某些指标而恶化另一些指标。作者据此得出结论：对架构恢复工具进行基准测试时，应分别评估子系统碎片化、接口保留以及根层级放置情况，并指出其对工程评审时间的影响仍有待测量。

---

## 315. OligoBench: Benchmarking Foundation Models for Biological Feature Discovery in Oligonucleotide Design

**arXiv ID:** 2612.36282 | [PDF](https://arxiv.org/pdf/2612.36282v1)

**作者:** Pedram Hosseini `[一作]` (Collage Bio), Poorya Hosseini `[通讯]` (Collage Bio)

**关键词:** `Artificial Intelligence` `Representation Learning` `Drug Discovery` `Transformer` `Large Language Model` `Biomedical Data` `Sequential` `Benchmark`

基于机器学习的方法在寡核苷酸设计中通常从预先设定的分子表示出发预测活性，这使得RNA靶标的许多生物学语境被排除在表示学习问题之外。本文提出了OligoBench，这是一个用于评估通用基础模型能否自主发现对寡核苷酸设计具有生物学信息量的特征的基准框架。模型并非直接预测活性，而是接收一条寡核苷酸及其完整的靶标转录本（不提供结合位点或活性标签），并返回可执行的特征函数，再通过固定的下游预测器进行评估。在涵盖反义寡核苷酸（ASO）和siRNA的四个人工活性数据集上，来自多个模型家族的基础模型始终优于仅使用寡核苷酸序列的基线方法。这些模型能够恢复相关的靶标语境、构建不同的表示，并在不同模型家族和数据集之间产生明显的预测增益差异。OligoBench提供了一个可复用的基准测试框架，可用于比较不同基础模型的生物学特征发现能力，并将评估扩展到新一代模型、靶向RNA的其他模式、新的数据集和预测终点，同时提供完全可复现的代码，以便在同一评测框架下运行实验和评估新模型。

---

## 316. Three Domains, One Direction: Reasoning-Calibration Steering Transfers Across Domains

**arXiv ID:** 2612.36266 | [PDF](https://arxiv.org/pdf/2612.36266v1)

**作者:** Yung-Hsuan Yang `[一作]` (Minerva University), Anusha Mujumdar `[通讯]`

**关键词:** `Computation and Language` `Explainability and Interpretability` `Computational Efficiency` `Domain Adaptation` `Transformer` `Large Language Model` `Text` `Benchmark`

激活引导（activation steering）通过在推理阶段施加从模型内部表征中提取的方向来改变模型行为，但此类向量实现跨领域迁移的几何基础、其对模型规模的依赖性，以及跨领域池化提取数据所带来的收益，仍缺乏充分刻画。作者采用可引导推理校准（SEAL）框架，将分别从数学、代码和逻辑领域独立提取的向量，与从池化激活中提取的单一向量以及由归一化领域方向取平均构成的组合向量进行对比，并在 MATH-500、APPS 和 LogiQA2 上对 DeepSeek-R1-Distill-Qwen-1.5B 与 7B 两种模型评估这五种向量。结果显示，单一池化向量即可支持跨全部三个领域的校准：相对于未引导基线，两个模型的 MATH-500 准确率分别提升 14.2 和 4.8 个百分点，平均生成词元数分别减少 34.2% 和 20.0%；然而在 1.5B 模型上，池化向量与领域专用向量在任何基准上均未检测到准确率差异。几何分析揭示出跨领域存在共享成分：在 1.5B 模型上，首个奇异成分占各领域向量奇异值平方质量的 87.0%，且池化向量与组合向量的余弦相似度为 0.981，在 7B 模型上也出现类似的对齐现象。范数匹配的随机方向无法复现该校准效果，这支持了如下结论：在所评估的两种 Qwen 蒸馏模型的各推理领域中，池化提取是替代分别使用领域专用校准向量的有效方案。

---

## 317. 4DTac: Imagining Touch from Visual Geometry for Contact-Rich Manipulation

**arXiv ID:** 2612.36281 | [PDF](https://arxiv.org/pdf/2612.36281v1)

**作者:** Haoming Li `[一作]` (Arizona State University), Xu Xie `[通讯]` (Physical AI Stealth Startup)

**关键词:** `Robotics` `Robotic Intelligence` `Data Synthesis` `Generation` `Transformer` `World Model` `Vision-Language-Action Model` `Image` `Video` `Multimodality` `Point Cloud` `Benchmark`

触觉感知对于富接触操作至关重要，但触觉传感器成本高、易损坏，且在现有机器人数据集中大多缺失。为解决这一问题，4DTac 将触觉视为三维几何信息，使机器人策略无需触觉硬件即可感知和预测接触。该方法包含三个组成部分：一个几何驱动的流程，从物体几何与位姿合成伪触觉信号；一个轻量级的三维感知渲染器，仅凭相机获取的场景几何与机器人运动学即可推断这些信号，从而实现无传感器部署；以及一个专用的触觉专家模块，将渲染信号作为四维触觉模态融入世界动作模型，联合预测触觉动态、视频、三维点图与动作。在完全不使用触觉传感器的情况下，加入 4DTac 使世界动作模型 flex-π 在以触摸为核心的 UniVTAC 基准上的成功率从 78.8% 提升至 82.8%，超过了读取传感器信号的 TacDyn-WAM，并使 Code-as-Policies 流程从 64.0% 提升至 97.4%；flex-π 与 4DTac 结合后在 LIBERO 和 LIBERO-Plus 上分别达到 98.7% 和 92.3%。在真实触觉数据上，渲染图像使视触策略 VTAM 的开环误差远更接近其使用 GelSight 输入时的误差，而非无接触条件下的误差。此外，仅在数字孪生环境中微调后，配备 4DTac 的 flex-π 在无触觉传感器的真实 UR5 机械臂上，将零样本成功率从基线 flex-π 的 63.3% 提升至 73.3%。

---

## 318. Geo-Omni: Global Context-Awareness for Geometrically Consistent Omnidirectional Stereo Matching

**arXiv ID:** 2612.36254 | [PDF](https://arxiv.org/pdf/2612.36254v1)

**作者:** Yuzhou Wang `[一作]` (Huazhong University of Science and Technology), Xin Yang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Autonomous Driving` `Robotic Intelligence` `Convolutional Neural Network` `Recurrent Neural Network` `Image` `Benchmark`

全向立体匹配可实现全包围360度深度感知，对自动驾驶、机器人和无人机导航至关重要，但现有方法依赖球面扫描并通过三维卷积神经网络或卷积门控循环单元进行局部代价聚合，在宽基线全向系统中难以应对严重遮挡以及多候选匹配带来的歧义问题，仅凭局部几何建模无法实现可靠的深度估计。为解决这一问题，Geo-Omni引入了多级全局上下文感知（MGC）模块，该模块跨球面视图聚合长程且几何一致的上下文信息，生成全局上下文化的表示；同时采用双证据循环细化机制，联合利用来自几何增强特征的多视图一致性证据以及互补的全局与局部上下文线索，实现渐进式深度估计，从而提升遮挡区域和歧义区域的深度连贯性。在五个基准数据集上的实验表明，该方法达到了最先进的精度，并具备较强的零样本泛化能力。

---

## 319. RLPgR: Reinforcement Learning from Dependency-Aware Progress Rewards

**arXiv ID:** 2612.36261 | [PDF](https://arxiv.org/pdf/2612.36261v1)

**作者:** Shaofan Liu `[一作]` (Fudan University), Xuanjing Huang `[通讯]` (Fudan University)

**关键词:** `Computation and Language` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Graph` `Benchmark`

组相对策略优化（GRPO）为语言模型推理的结果强化学习提供了一种稳定的训练方案，但存在"均匀广播"式失效模式：单一的轨迹级优势被不加区分地施加到每一个词元上，而无视各推理步骤对最终结果的实际贡献。为解决这一问题，作者提出RLPgR方法，该方法将每条采样轨迹解析为进度依赖图（PDG），其中节点把连续的步骤片段聚合为里程碑级单元并配有可局部验证的产物，有向边则编码节点之间的依赖关系。基于PDG，RLPgR在节点层面以一个幅度小、有界且保号的因子对组相对优势进行重标定，使每一步的参数更新都能反映其在依赖结构中的角色，同时保留由结果主导的轨迹优化方向，避免密集过程奖励所引发的奖励欺骗式漂移。为降低PDG构建成本，作者训练了一个开源的Qwen3-8B进度标注器，以摊销一次性的专有模型引导开销。在五个数学推理基准上、跨不同模型系列与规模，RLPgR据报告与强结果强化学习和过程强化学习基线相当；三项受控研究——缩放强度敏感性分析、片段级基线对比以及PDG标签扰动实验——支持如下观点：性能提升源于结构化的信用分配，而非偶然的调参收益。

---

## 320. Correspondence, Not Similarity: What Transfers in Relational Distillation

**arXiv ID:** 2612.36258 | [PDF](https://arxiv.org/pdf/2612.36258v1)

**作者:** Fariborz Taherkhani `[一作]` (Absentia Labs), Farhan Khodaee `[通讯]` (Absentia Labs)

**关键词:** `Machine Learning` `Knowledge Distillation` `Drug Discovery` `Representation Learning` `Tabular` `Biomedical Data` `Benchmark`

关系蒸馏通常训练学生模型以复现教师的成对相似性，但所观察到的收益混杂了三个要素：关系惩罚本身、特定的教师—学生对应关系，以及教师是否值得蒸馏。为了解耦这些因素，作者采用固定读出方案，将冻结的MiniMol相似性蒸馏至一个有监督的CheMeleon编码器，所有实验组均由TabPFN以相同方式评分，并提出一种条件局部风险分解方法，依据经有监督曲率投影的教师错配程度对供体分配进行排序，预测当该投影消除同分子错配时，恒等对应关系为最优。在58个基准任务和9个ExpansionRx迁移终点上、以五组配对重复进行实验，他们发现真实对应关系在58个任务均值中改善了42—45个，并使主尺度迁移误差相对于经验证集选择的常规适配降低1.2—1.3%，而周期匹配的随机引导仅改善了58个任务中的26个，在七种迁移方案中排名末位，这表明收益依赖于对应关系本身，而不仅仅是关系惩罚。与理论预测一致，没有任何队列或规模能使结构重分配优于同分子引导。然而，两种引导方案仅弥合了与冻结教师之间主队列差距的18—39%，表明蒸馏只能恢复教师性能中相当可观但并不完整的部分。

---

## 321. Sparse Triangular Solves on the Genotype Representation Graph at Wafer Scale

**arXiv ID:** 2612.36239 | [PDF](https://arxiv.org/pdf/2612.36239v1)

**作者:** Arman Margarian `[一作]` (Cornell University), Giulia Guidi `[通讯]` (Cornell University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Graph` `Biomedical Data`

本工作针对基因型表示图遍历所产生的稀疏三角求解在GPU上主导主成分分析（PCA）运行时间这一问题（即使基因型矩阵已被无损压缩，该问题依然存在）展开研究。作者提出了Kakuro——一种晶圆级设计，将压缩后的基因型表示图存储于Cerebras WSE-3的分布式SRAM中，并通过静态、无屏障的行归约与列广播调度完成求解，转置求解则通过反转数据流获得。主机端图归约与延迟感知布局可将求解加速至多3.3倍；同时，由于在CS-3上主机传输主导了单次求解的耗时，作者对图遍历与用于PCA的Lanczos特征求解器进行了协同设计，使两次遍历在图的一份副本上融合完成，而Lanczos基与向量更新始终保留在晶圆上。在三个模拟基因型图（最多含一百万条单倍型）以及公开1000基因组计划面板的第1号染色体上的评估表明，在两个系统均使用常驻图、相同起始向量和相同Lanczos迭代次数的条件下，Kakuro计算30个主成分的速度比单块英伟达GH200上的FP32 Lanczos快11.5至18.3倍。此外，作者建立了一个I/O模型，用于量化连续晶圆内算子应用何时可摊销主机通信开销，并用一个周期模型预测44个留出图的求解周期（其中包括1000基因组计划数据），最大误差为1.5%。

---

## 322. Polarized Contract Synthesis

**arXiv ID:** 2612.36265 | [PDF](https://arxiv.org/pdf/2612.36265v1)

**作者:** Cole Kurashige `[一作]` (University of California, San Diego), Ranjit Jhala `[通讯]` (University of California, San Diego)

**关键词:** `Programming Languages` `AI Code Assistant` `Optimization` `Large Language Model`

编写模块化的规约标注（如前置条件、后置条件和循环不变式）对于可扩展的代码验证至关重要，但这一过程仍然繁琐且易错；已有的自动化方法基于演绎推理（abduction）、语法引导合成（SyGuS）或采样，仅限于处理整数运算的程序，无法应对集合、闭包和泛型，原因在于它们依赖于对完整验证条件进行量词消去。为克服这些局限，作者提出了 Wick，它利用精化类型系统将关于集合、闭包和多态性的推理分解为简单的无量词 Horn 约束，从而可由现成的量词消去过程直接求解未知的规约精化，并提出了一种极化策略：先最小化与循环不变式对应的内部变量，再通过量词消去为与规约对应的外部变量求解极大化解。Wick 被实现为 Rust 精化类型检查器 Flux 的交互式扩展，在验证失败时给出规约建议；作者在四个共计约 9000 行代码的 Rust crate 上进行了评估，涵盖从向量边界检查到沙箱隔离等验证目标。Wick 能在 10 秒内自动合成 84% 所需的精化，使程序员必须提供的规约数量减少近一个数量级；与当前最先进的符号规约合成工具 HornSpec 相比，Wick 合成的规约多出 60%，速度快一个数量级。此外，Wick 还能让不同规模的先进大语言模型更可靠地验证一个 7000 行代码的代码库，同时耗时减少 13%–30%，成本降低 50%–70%。

---

## 323. Aligning Rule-Governed Agents and Their Evaluation

**arXiv ID:** 2612.36294 | [PDF](https://arxiv.org/pdf/2612.36294v1)

**作者:** Pankaj Malhotra `[一作]` (RocketFrog Labs), Karan Yadav `[通讯]` (RocketFrog Labs)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Agentic AI` `Text` `Finance Related`

本文研究了规则约束型智能体系统中的错位问题：智能体可能正确遵循了当前的领域规则，却因其评估用例、自动评估器或人工评审者依据的是过时或不同的标准而被判定为错误；反之，评估者也可能因其评判标准遗漏了某项必要条件而接受了无效回答。作者提出了一种验证框架，将共享的、带版本管理的治理规则与四类角色——智能体、评估用例编写者、自动评估器和人工评审者——所使用的指导依据关联起来，记录智能体实际做了什么以及每一次回答本应由何种规则治理，随后从请求到回答进行端到端比对，进而归因发现并决定修订内容。在医疗与金融两个真实应用场景的评估中，作者观察到：仅改变评估器的表述就会使 24%–26% 的判定结果发生翻转，而独立复核则将 37%–43% 的自动评估发现从智能体身上转移开。他们还发现，改变智能体的表述会改变所生成的回答，且结果未发生变化并不足以证明已实现对齐；有序的检查流程能够定位已确认的智能体错误首次出现的位置。这些观察表明，有效的归因需要各角色表述之间保持一致、具备可检查的执行轨迹，并对用于评判的标准进行复核。

---

## 324. How to Reuse a Representation

**arXiv ID:** 2612.36293 | [PDF](https://arxiv.org/pdf/2612.36293v1)

**作者:** Bingjun Guo `[一作]` `[通讯]`, Bingjun Guo

**关键词:** `Machine Learning` `Representation Learning` `Optimization`

本文研究了学习者如何在不同抽象层次之间复用表示这一问题，由此引出一个疑问：何种信息足以用于预测，而何种信息是学习者还必须依据新样本更新其表示时才需要的。作者指出，两种不同的训练历史可能在所有查询上产生完全相同的得分，但在纳入同一个新样本后却导致相反的决策，因此需要一种机制来直接更新摘要表示，使其结果与从完整历史重新计算摘要所得的结果相一致。对于将更新限制在固定子空间内的正则化最小二乘，作者证明，在任意实值目标和不受限制的查询条件下，所有可能的单次更新前后的得分决定了历史的最粗划分，且该划分在任意有限次允许的更新后都能保持每个得分不变。他们进一步证明，一系列步骤可以在更高的抽象层次上诱导出一个良定义的操作，即使其各个单独步骤并不具备这一性质；并且他们证明，对于维数至少为二的正定矩阵的归一化特征值间隔，一批固定的秩一更新按初始迹进行缩放时，其对所有此类矩阵仅作用于该间隔，当且仅当总增量是各向同性的。在对神经特征的研究中，作者表明检测器得分的顺序足以用于选择与校准，但单位的改变可以在保留原分类器所有 logit 的同时反转该顺序。这些思想通过具体例子加以呈现，而用范畴语言给出的更完整表述则留待另文处理。

---

## 325. Bare-Metal Unikraft on the Raspberry Pi 5: A Comparison with Linux and KVM

**arXiv ID:** 2612.36329 | [PDF](https://arxiv.org/pdf/2612.36329v1)

**作者:** Yutaka Matsubara `[一作]` `[通讯]` (Nagoya University), Yutaka Matsubara (Nagoya University)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization` `Benchmark`

本文关注 ARM 单内核（unikernel）难以被公平评估的问题：这类系统通常在虚拟机内部进行基准测试，导致与 Linux 的性能对比同时混杂了单内核自身的影响与虚拟化开销。作者在 Unikraft 0.21 中新增了面向 Raspberry Pi 5 的裸机（bare-metal）平台，利用了全部四个 Cortex-A76 核心以及 8 GiB 内存中的 7 GiB，并为 RP1 I/O 芯片中的以太网控制器实现了自定义驱动。他们在同一块开发板上，将相同的应用分别以裸机固件方式直接运行、在 Linux 的 KVM 之下运行，以及作为原生 Linux 程序运行进行对比。在中断批处理、报文处理核心数、时钟和客户端配置均保持一致的条件下，裸机上的七个网络服务器在单连接且每次请求后重连的场景下达到原生 Linux 吞吐量的 1.14–1.24 倍，在八连接场景下达到 1.15–1.43 倍；而 KVM 下的 Unikraft 仅达到原生 Linux 吞吐量的 0.37–0.75 倍。有两个显著例外落在上述区间之外：使用 16 请求流水线的 Redis 在裸机上为 1.02 倍、在 KVM 下为 0.51 倍；HAProxy 在八连接场景下受其后端限制，分别仅为 0.99 倍和 0.98 倍。作者报告称，要得到这一对比结果需要作出五项修正，包括处理 Linux 默认的中断批处理、修复 lwIP 中向量化写入缺失的 TCP PSH 标志、解决一个以太网控制器状态问题（该问题使原生 Linux 在启动后比在大量传输之后更慢）、补充 Unikraft 中缺失的 dentry 缓存，以及为 SQLite 调整 DRAM 内存布局；当堆像 Linux 那样分布在多个 DRAM 区域上时，SQLite 的 speedtest1 变得与原生 Linux 相当（裸机上为原生耗时的 0.981 倍，KVM 下为 0.993 倍）。在一项面向 PSE51 的 POSIX 一致性测试中，在对 lib-musl 作出一处修复后，裸机上有 60 项中的 39 项通过，与 KVM 下的结果一致；被识别出的缺失特性包括信号处理函数、优先级调度以及优先级感知的互斥锁。

---

## 326. Single Electrical Routing is an Optimal Oblivious Routing

**arXiv ID:** 2612.36280 | [PDF](https://arxiv.org/pdf/2612.36280v1)

**作者:** Gramoz Goranci `[一作]` (University of Vienna), A. R. Sricharan `[通讯]` (University of Macau)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文证明：对于任意具有容量约束的 n 顶点无向图，都存在一种边电阻的选取方式，使得由此产生的电流路由（electrical-flow routing）能够实现 O(log n)-竞争的匿名路由（oblivious routing）保证；并且给定一个即使在网格图上also成立的 Ω(log n) 下界，该保证是最优的。该结果还可以推广到以边负载的 ℓ_p-范数来度量路由成本的场景。此前，要达到相同的竞争比只能通过 Ω(√m) 个电流路由的凸组合或 Ω(m) 个树路由，而本工作表明单个电流路由就足够了。这一发现值得关注，因为即使在匿名路由的经典树嵌入框架内，单棵树路由能否达到最优竞争比仍是一个未解决的问题。

---

## 327. Rate-Optimal All-Time Wasserstein Generation by Fixed ReLU Recurrences

**arXiv ID:** 2612.36284 | [PDF](https://arxiv.org/pdf/2612.36284v1)

**作者:** Lei Huang `[一作]` (University of California, Davis), Jianyu Lin `[通讯]` (Johns Hopkins University)

**关键词:** `Machine Learning` `Generation` `Optimization` `Computational Efficiency` `Recurrent Neural Network`

本文确定了如下生成器所能达到的最坏情形 Wasserstein 误差：该生成器对一个由标量均匀输入初始化的状态反复施加单个固定的 ReLU 层。对于 [0,1]^k 上的任意 Borel 分布，作者证明单个实值偏置即可编程一个宽度为 4k+29 的有理层，从而在每个整数时刻 t ≥ 0 且对所有有限 p ≥ 1 都取得 O_{k,p}((1+t)^{-1/k}) 量级的 W_p 误差。作者进一步建立了相匹配的下界，表明即使允许固定宽度的竞争者针对每个目标分布和预算重新选择全部参数与公共停止时刻，该速率仍是最优的。作者还证明，在给定阶数 p 下，输入 Lipschitz 常数的最优最坏情形增长指数为 max{p, k−1}/k；而对于单个服务所有有限阶数的程序，给定的最终误差界当且仅当该程序的增长超过每一个多项式时才是可达的。该构造在每个寄存器上实现了 O_k(T+1) 比特，并在 T 次更新中实现了 O_k(log²(2+T)) 个公平比特。

---

## 328. Auditable Metric-Blind 3D Program Repair: Evaluator Leakage and Abstention Fragility under Group-Relative RL

**arXiv ID:** 2612.36324 | [PDF](https://arxiv.org/pdf/2612.36324v1)

**作者:** Zezheng Qin `[一作]` `[通讯]` (Independent Researcher), Zezheng Qin (Independent Researcher)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `AI Code Assistant` `Transformer` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Agentic AI` `Image` `Text` `Multimodality` `Mesh` `Benchmark`

本文研究了在组相对强化学习（group-relative reinforcement learning）框架下、面向度量盲（metric-blind）三维程序修复时的评估器泄漏与弃答脆弱性问题。在一个已归档的 oracle 测试框架中，全部 254 个监督学习与强化学习产物均被发现会在工具观测中暴露参考度量字段；为解决该问题，作者提出了一种可审计的度量盲协议（Auditable Metric-Blind protocol），将一个 4.5B 视觉-语言策略的可见输入限制为目标/候选渲染图、GeoFunc 代码以及自包含的诊断信息，同时将几何真值与参考度量置于离线隐藏状态。通过在一组合成任务上进行反事实度量互换契约测试，验证了两个隐藏审计夹具之间模型可见的工具历史逐字节一致、环境状态记录相互匹配，并确认终止后的参考审计结果按预期存在差异。在工具使用监督微调下，该策略修复了 100 个留出缺陷中的 89 个，并保持 20/20 个干净输入不变；然而在 clean-last、零 KL 的强化学习运行中，缺陷修复率达到 90/100，但策略表现出三种截然不同的弃答病态现象：早期负优势更新（步骤 3 处三次缺陷任务出现负优势）、动作采样消失（步骤 2–80 及全部 80 次干净阶段 rollout 中显式的“不修改”动作消失）以及零优势恢复锁定（20 个干净步骤中有 18 个产生零优势且不发生更新）。采用 4:1 联合交错并配合双适配器 KL 时，在 85/100 的缺陷修复率下，留出集达到 20/20、外部干净集达到 29/30 的“不修改”结果。关键的是，所有微调后的策略在 62 个外部 Natural-Fail 缺陷上修复数为 0/62；且 clean-last 策略在全部 20 个留出干净任务上均选择了编辑动作、零次被接受的“不修改”结果，却仍通过了 20/20——其中仅四个补丁真正改变了代码，而这四个补丁全部使 Chamfer 距离变差——这表明仅凭干净样本保留率会掩盖不必要的编辑尝试，从而确立了评估器隔离与动作级弃答作为两个彼此独立的审计目标。

---

## 329. BTS-Flow:Modeling Multimodal Sequences as Heterogeneous Observations of Continuous Latent Dynamics

**arXiv ID:** 2612.36274 | [PDF](https://arxiv.org/pdf/2612.36274v1)

**作者:** Chunlei Meng `[一作]` (Fudan University), Zhongxue Gan `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Representation Learning` `Flow-based Model` `Ordinary Differential Equation` `Multimodality` `Sequential` `Audio` `Text`

多模态序列涉及两种在现有方法中常被混淆的时间结构：任务相关信息随时间的演化，以及观测这些信息的、依赖于模态的网格结构。本文提出一种新的表述方式，将随时间演化的多模态证据表示为对某一共享潜过程的异质观测，该潜过程以时间顺序索引，并通过"行为时间语义流"（BTS-Flow）加以实例化——一种连续时间状态估计模型，它在观测事件之间传播潜状态，并在新的多模态证据到达时修正其估计。模态特定的观测函数将共享潜状态连接到不同的表征空间，而将状态相关成分与私有成分进行分解，则使依赖于模态的残差信息得以保留在共同动态之外；对于声学流与视觉流，基于时间戳的局部导数提供了额外约束，将观测表征的变化与潜速度经相应观测函数推前所得的结果联系起来，而语言则保持事件取值性质，仅通过观测更新进入潜状态。在 CMU-MOSI、CMU-MOSEI 和 CH-SIMS-v2 上，BTS-Flow 在标准预测指标上优于已报告的最强基线；对观测调度和测试时间稀疏化的受控实验表明，该方法对采样网格的敏感性更低，而留出观测推断与速度一致性分析则支持了该表述所蕴含的时间行为。这些结果为将多模态序列建模为连续潜动态的异质观测提供了一种有用的归纳偏置原则，适用于时间异质的多模态学习。

---

## 330. Caught, Missed, or Mislabeled? An Audit of Dynamic Chrome Extension Analysis

**arXiv ID:** 2612.36273 | [PDF](https://arxiv.org/pdf/2612.36273v1)

**作者:** Duong-Tien Tran `[一作]` (Ho Chi Minh City University of Technology), Duc-Ly Vu `[通讯]` (Thu Dau Mot University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Benchmark`

本文研究了动态分析在已下架的Chrome浏览器扩展中能够检测什么、不能检测什么及其原因。作者构建了XtLens，这是一个面向Manifest V3扩展的开放动态分析系统，它在隔离容器中执行每个样本，通过定向站点、需认证的诱饵页面及系统自身UI对其进行激励，将网络请求和页面修改归因至其来源，并对行为进行评分以供审查。在632个真实扩展（其中229个来自公共归档并标记为恶意，403个来自Chrome应用商店）上评估XtLens后，得出三项关键发现。第一，公共聚合器列表作为真实标签来源噪声较大：XtLens仅标记了约3%的聚合器标注扩展，经双人审计发现，20个抽样未检出案例中有19个在分析版本中不含恶意逻辑，而被标记的聚合器样本无一为实际恶意软件。第二，运行时分析揭示了商店中活跃扩展的未公开隐私违规行为，其中一个拥有约30万用户的扩展将其隐私政策未披露的持久标识符与每个访问的URL一并外泄，而对良性扩展的标记则大多反映了已公开披露的功能，如URL信誉检查。第三，漏检源于覆盖盲区而非沙箱逃逸：弥合这些盲区后，在一个全新封闭测试集上的检测数量从33个扩展中的9个提升至12个，在含可见恶意代码的12个扩展中从6个提升至9个。综合来看，上述结果表明行为评分最适合作为人工审查的优先级排序依据，而非作为确定性分类结论。

---

## 331. DSCE-Net: Dual Spatial Contrast Encoding for Camera-LiDAR Off-Road Segmentation

**arXiv ID:** 2612.36250 | [PDF](https://arxiv.org/pdf/2612.36250v1)

**作者:** Yi Liu `[一作]` (Zhengzhou Advanced Research Institute of Harbin Institute of Technology), Jie Liu `[通讯]` (Zhengzhou Advanced Research Institute of Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Image` `Multimodality` `Point Cloud` `Benchmark`

本文研究了非铺装道路分割所面临的难题——非铺装路面与其路肩高度相似；尽管激光雷达的地形线索有助于定位道路边界，但视觉响应与几何响应的相反变化会在融合过程中削弱边界对比度。作者提出了DSCE-Net，即一种双空间对比编码网络，它按子区域对通道进行配对，同时度量融合响应的空间变化以及两种模态之间带符号差异的空间变化，并利用自适应配对投影，在两个分量之和的形式下保留融合对比度，同时学习在它们的差值中保留多少模态对比度；在分组归一化之前进行投影，使得对比度的空间对齐能够影响各分量的相对尺度。在ORAD-3D基准数据集上，DSCE-Net的边界交并比（B-IoU）分别比Evi-RoadSeg和CSFNet-2高出4.57和5.24个百分点。在芬兰冬季道路数据上，该方法相较于对这两种对比度分别进行归一化的基线，将道路IoU和B-IoU分别提升了1.39和2.01个百分点，证明了联合空间对比编码方法的优势。

---

## 332. Distributed Clearing of Electric Aircraft Charging Under PLL Synchronization Constraints

**arXiv ID:** 2612.36269 | [PDF](https://arxiv.org/pdf/2612.36269v1)

**作者:** Ziqi Zhang `[一作]` `[通讯]` (Nanjing University of Aeronautics and Astronautics), Ziqi Zhang (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency` `Physics Related`

本文研究了电动飞行器充电车队与配电馈线运行的联合调度问题，指出飞行时刻表决定了飞行器可在何处充电以及由哪些充电桩提供无功功率，而在较弱的馈线上，这些决策还会影响跟网型换流器的同步能力。作者将车队与馈线联合调度问题建模为二阶锥规划，其中纳入了针对具有公共比例—积分增益的锁相环（PLL）降阶模型的充分稳定条件，该条件在电压相角差的连续区间上对各两两交互作用给出界约束。通过一种按对角占优缩放的分解方法将这些界与调度中使用的电压平方和潮流相耦合，并采用双块交替方向乘子法将车队决策与网络决策分离。在一个公开的33节点馈线及四个合成机场上，施加同步条件仅使系统成本上升0.22%；而在所选的刚度要求下，一旦禁用无功支撑，即便存在车网互动放电，该约束问题也变得不可行。所提分布式方法在71次迭代内同时满足两项停机容差，独立的交流潮流校验确认了所报告的可行策略的稳态可行性，其稳定性保证在调度的电压幅值处、并在降阶模型规定的相角区间上一致成立。

---

## 333. Epistemic Pairwise Maximin Share for Three Types and One Additional Agent

**arXiv ID:** 2612.36385 | [PDF](https://arxiv.org/pdf/2612.36385v1)

**作者:** Michal Feldman `[一作]` (Tel Aviv University), Yael Nissan `[通讯]` (Tel Aviv University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了不可分物品的认知成对最大最小份额分配（EPMMS）的存在性问题，其中一种分配被称为EPMMS，当且仅当每个代理人都能找到一种替代分配，在该分配中获得相同的物品组合，同时相对于其他每一位代理人都满足成对最大最小份额（PMMS）条件。作者证明，当加性估值下至多有一个代理人的类型与其他代理人不同时（即除该代理人外所有代理人仅属于不超过三种不同类型），EPMMS分配必然存在，且该剩余代理人的加性估值可以是任意的。证明策略基于一个已有的三代理人构造方法：首先在四人情形下建立结果（该结论也被独立获得），然后通过将前三个代理人中的每一个替换为任意数量的同类型代理人来完成推广。在这两种情形中，划分的构造均不依赖于额外代理人的估值信息，从而确保无论该代理人选择哪一个物品组合，剩余物品都可以被如此分配，使得原实例中的其他每一位代理人都满足EPMMS条件。

---

## 334. Private and Robust Algorithms on Turnstile Streams

**arXiv ID:** 2612.36327 | [PDF](https://arxiv.org/pdf/2612.36327v1)

**作者:** Edith Cohen `[一作]` (Google Research), Uri Stemmer `[通讯]` (Tel Aviv University)

**关键词:** `Data Structures and Algorithms` `Safty and Privacy` `Computational Efficiency` `Sequential`

本文研究了转轮（turnstile）流模型下的差分隐私与自适应鲁棒算法设计问题，其中来自规模为 $n$ 的全局集合的元素可在长度为 $n$ 的多项式级别的流中被插入或删除。已有工作针对隐私保护的去重元素计数问题实现了多对数级的乘性误差与加性误差，类似的技术也为 $F_2$ 估计给出了具有 $(1+\alpha)$ 乘性误差和多对数级加性误差的算法，这相较于此前多项式级 $\mathrm{poly}(m)$ 的加性误差界是显著改进。然而，这些已有算法依赖于带有持久随机性的线性草图（linear sketch），因而本质上易受自适应选择的流更新攻击。为解决这一问题，作者给出了首批自适应鲁棒算法，在持续发布（continual release）设定下实现事件级差分隐私，同时在自适应环境中保持次线性空间开销。他们的框架可广泛适用于任何存在经典线性草图、满足近似三角不等式且具有较小敏感度的函数，从而得到一个持续发布算法，其乘性误差为任意 $\omega(1)$、加性误差为 $O(n^{o(1)})$，空间开销为 $\tilde{O}(n^{o(1)} \cdot S(n))$ 比特，其中 $S(n)$ 是非鲁棒近似所需的空间。作为具体应用，这为 $p \geq 1$ 的 $L_p$ 范数以及 $0 \leq p < 1$ 的 $F_p$ 矩估计给出了首批自适应鲁棒且满足隐私保护的转轮流算法。

---

## 335. Priority-Safe Control of Sparse LEO Satellite Networks with Federated Capacity Booking

**arXiv ID:** 2612.36263 | [PDF](https://arxiv.org/pdf/2612.36263v1)

**作者:** Hassan Khodaiemehr `[一作]` (University of British Columbia (Okanagan Campus)), Chen Feng `[通讯]` (University of British Columbia (Okanagan Campus))

**关键词:** `Networking and Internet Architecture` `Optimization` `Federated Learning` `Graph`

稀疏低轨（LEO）星座虽可服务偏远地区，但其星间拓扑可能断裂、少数信关站会成为瓶颈，且容量须在任务流量出现之前完成预订。本文将多类控制问题建模为字典序规划，按时间尺度进行分解，并提出了Sparc框架，其各组件均可验证：针对NP难的设计问题，给出带连通性证书的多项式时间终端受限拓扑构造方法；提出一系列可证明优先级安全的线性规划（区别于固定权重目标）；给出预订感知的子集割条件，在该条件下信关站多样化的候选集可达聚合馈电链路容量上界；以及可最小化每分钟需求短缺—超量成本的分位数预订规则。在一个198颗卫星的高纬度案例、30组匹配随机种子的实验中，Sparc在最严苛场景下（流量为规划值的三倍）实现了99.7%的平均每分钟交付比例，而TinyLEO仅为2.7%、加权优先级方案为31.3%、最大最小公平流量工程为62.3%。在相同候选路径下，优先级排序使指令流量从63.0%提升至99.99%而总量不变，信关站多样性则提升了总量。真实报文仿真验证了可达性，并揭示了减少路由切换次数与缩短接收间隔之间的权衡。在相同未使用分配量下，具备通知感知能力的联邦式预订比基于近期流量的规则高出1.8至3.2个百分点。

---

## 336. Approximating Static and Offline Dynamic Minimum Linear Arrangement

**arXiv ID:** 2612.36378 | [PDF](https://arxiv.org/pdf/2612.36378v1)

**作者:** Amirhossein Janfaza `[一作]`, Mahdi Qaempanah `[通讯]` (Politecnico di Milano)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究最小线性排列问题（minimum linear arrangement problem），即寻找加权图的一个顶点排序，使总加权边长最小化；同时研究其离线动态版本，其中输入为定义在同一顶点集上的一列加权快照，目标函数将各快照的边代价之和与一个公共单价乘以相邻排序之间距离的项相结合。作者给出了确定性多项式时间算法，对加权静态问题达到 O(√(log n)) 的近似比，对离线动态问题达到 O(√(log n) log* n) 的近似比，其中 n 为顶点数。值得注意的是，动态情形的近似比与快照数量无关，并且在采用 Kendall 距离（最少相邻交换次数）或 Spearman footrule 距离（顶点位置绝对变化量之和）时均成立，无论起始排序是免费的还是需为从给定初始排序的首次移动付费。关键技术路线是将竞赛图排列问题归约为带符号的 Min UnCut 问题，并使用基于快速排序思想的过程进行舍入。作为一项独立贡献，该静态舍入技术给出了 Pelsmajer、Schaefer 和 Štefankovič 所提猜想的一个新证明。

---

## 337. The Multilingual Alignment Paradox: Preference Conflict Hurts Alignment but Prevents Language Collapse

**arXiv ID:** 2612.36379 | [PDF](https://arxiv.org/pdf/2612.36379v1)

**作者:** Binwei Yao `[一作]` (University of Wisconsin--Madison), Junjie Hu `[通讯]` (University of Wisconsin--Madison)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Auto Encoder` `Text`

本文研究了多语言大语言模型在语言不平衡训练中保留各语言特定偏好的难题，尤其是当不同语言之间的偏好相互冲突时的情形。作者基于全球舆论数据构建了一个受控的偏好数据集，系统性地改变语言不平衡程度与跨语言偏好冲突，并在四个多语言大语言模型上对比了监督微调（SFT）与直接偏好优化（DPO）。他们发现了一种"多语言对齐悖论"：语言不平衡程度加剧会使SFT丧失偏好准确性，并使DPO面对少数语言输入时越来越多地生成英语回复（在偏好共享的情形下尤为明显）；然而偏好冲突本身却起到保护作用，能够减少英语回退并提升语言与偏好的联合准确率。具体而言，当英语与每种少数语言的比例为100:1时，偏好冲突在全部四个模型上都降低了英语回退，并使DPO后的语言与偏好联合平均准确率从43.2%提升至62.1%。客观分析表明，与SFT不同，DPO的语内比较对输出语言概率不构成约束，因而在偏好共享时隐式奖励会向英语偏移；而在偏好冲突下，相互对立的少数语言更新能够维持更强的残余偏好信号，从而削弱英语偏好优势并增强目标语言的奖励优势。稀疏自编码器分析进一步发现，在偏好冲突条件下存在更强的目标语言相关与更弱的英语相关激活模式，且对这些特征进行干预可在对偏好准确性影响有限的情况下减少英语回退，这表明语言选择特征即使在严重不平衡的情况下仍会与语言特定偏好一同被保留。

---

## 338. TRACE: Adaptive Multi-Track Verification for Zero-Tuning Open-Vocabulary Remote Sensing Change Detection

**arXiv ID:** 2612.36376 | [PDF](https://arxiv.org/pdf/2612.36376v1)

**作者:** Zongyu Yang `[一作]` (Chinese Academy of Surveying and Mapping), Haiyan Gu `[通讯]` (Chinese Academy of Surveying and Mapping)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Anomaly Detection` `Computational Efficiency` `Domain Adaptation` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

遥感变化检测对于监测地球表面的动态变化至关重要。尽管视觉基础模型已能够利用双时相影像与文本提示实现免训练的开放词汇变化检测（OVCD），但现有方法往往需要针对特定数据集进行参数调优，并在异质场景中采用固定的验证策略。观测几何、目标密度以及地表覆盖形态的差异会削弱实例表征的可靠性，并在语义证据与视觉证据之间引入空间偏差。为应对上述挑战，作者提出了TRACE（三轨制自适应跨时相证据融合）框架，这是一个基于单一冻结的Segment Anything Model 3（SAM 3）主干网络、无需调优的OVCD框架。其中，无需词汇表的自动先验选择器（APS）从无标注图像对中刻画模型响应的视觉与几何特性，从而为每个查询联合选定置信度阈值与验证轨道，自适应地将孤立目标路由至足迹残差验证、将密集或倾斜结构路由至目标—区域验证、将连续目标路由至地表覆盖斑块验证。后两条轨道共享一种区域证据融合机制，分别聚合语义增益与视觉差异，使空间上错位的线索能够支持同一变化判定；对于联合查询，跨类别语义转变耦合机制可在无需额外图像编码的情况下，将空间位置重合的增益与损失关联起来。TRACE在全部五个基准上均取得了当前最优结果，且无需针对特定数据集进行调优，并在所评测方法中记录了最低的GPU峰值显存占用。

---

## 339. How Cut Layers and Protocols Shape the Generalization of Split Learning

**arXiv ID:** 2612.36372 | [PDF](https://arxiv.org/pdf/2612.36372v1)

**作者:** Yifei Liang `[一作]` (Sun Yat-sen University), Li Shen `[通讯]` (Sun Yat-sen University)

**关键词:** `Machine Learning` `Federated Learning` `Optimization` `Computational Efficiency` `Text`

本文研究了切割层的选择与具体协议如何影响拆分学习（split learning）的泛化行为。作者将每一层的更新表示为切割位置的函数，并证明在初始化、步长和随机性相匹配的条件下，精确更新在串行拆分学习（Sequential Split Learning）与拆分联邦学习 V1（SFL-V1）中能够保持跨切割的所有迭代点完全一致，而 SFL-V2 仅对客户端参数取平均，因此即使客户端数据完全相同，其训练轨迹也可能发生分歧。文中提出了一种基于平均 L2 稳定性的分析方法，该方法考虑了重复采样，并可在不要求梯度一致有界的条件下给出凸情形与有限时域非凸情形的泛化界；在具有 M 个客户端且反馈较弱的凸 SFL-V2 设定下，客户端梯度能量在平方稳定性界中的权重为 M^{-2}，而在主导的优化残差中的权重为 M^{-1}，服务器端能量则保持完整权重；此外，随机化输出上满足期望形式的 Polyak-Lojasiewicz 不等式可导出非凸的超额风险界。对于每个客户端含 N 个样本的固定设计二次问题，两个 SFL-V2 切割之间的期望总体风险之差是 1/N 的仿射函数；在作者给出的示例中，输出规则决定了风险排序在何时发生反转，而泛化间隙则保持其原有次序。在实验方面，在 AG News 数据集的固定预算下，更深的切割层在 4,096 条记录时降低了测试困惑度，但在 65,536 条记录时却使其升高，作者观察到验证损失能够捕捉到这一反转，而训练损失则不能。

---

## 340. What Do Linear Deception Probes Actually~Detect?

**arXiv ID:** 2612.36358 | [PDF](https://arxiv.org/pdf/2612.36358v1)

**作者:** Bo Ni `[一作]`, Tyler Derr `[通讯]`

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了在语言模型激活值上训练的线性欺骗探针究竟检测到了什么，因为这类探针的性能在不同任务和不同层之间存在显著差异。作者证明，一种被广泛使用的表征工程构造方法（其训练样本对以诚实指令与欺骗指令形成对比，同时保持助手的后续生成内容固定且真实）主要捕捉的是由指令引发的人格状态，而非欺骗本身。受控干预实验表明，探针得分对指令表述方式的敏感度远高于对输出真实性的敏感度，而善意的角色扮演指令即可解释指令所引发的偏移的很大一部分，这说明所学到的信号并非欺骗所特有。为解决这一混淆因素，作者提出了一种匹配差分构造方法，在保持指令表述方式固定的同时对真实与虚假的后续生成内容形成对比；在来自四个模型系列的12个模型上，这种替代探针表现出更低的表述敏感度、在先前未见过的指令下更强的内容辨别能力，并在"说谎者基准"五项任务中的四项上取得了更高的平均AUROC。综合来看，这些发现揭示了标准欺骗探针中存在的与人格相关的混淆问题，并提供了一种反事实训练方法，能够更直接地针对与信念相矛盾的内容。

---

## 341. Code as Memory: Succinct World Modeling for Long-Horizon Video Generation

**arXiv ID:** 2612.36366 | [PDF](https://arxiv.org/pdf/2612.36366v1)

**作者:** Xinyi Chen `[一作]`, Zhibo Chen `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Computational Efficiency` `Representation Learning` `Agentic AI` `World Model` `Video` `Image`

现有视频生成模型难以维持长时程一致性，在跨越较长轨迹与视角时往往会遗忘先前观察到的场景结构与外观。为解决这一问题，作者提出了"以代码为记忆"（Code as Memory）框架，这是一个无需训练的方法，通过紧凑的场景代码来表示持久化的场景状态，并将其作为隐式世界记忆。该框架分两个阶段运行：在线生成阶段通过一个迭代式的四步流水线逐步构建并更新记忆——将观察到的场景结构存储为紧凑代码、沿相机轨迹读取并执行该代码以渲染结构代理视频、以该代理视频为条件利用冻结的预训练视频模型生成真实画面及此前未观察到的内容、并通过一个编码智能体将新发现的场景结构写回记忆；离线渲染阶段则复用已完成的记忆，采用相同的代理渲染与冻结视频合成步骤，无需额外的构建开销。在一项包含1,361帧的长时程重访评估中，"以代码为记忆"将原生场景表示的主要体积缩减了2至4个数量级（缩小6.7×10²至1.6×10⁴倍），独立场景代码平均仅为22.46 KiB，而所评估的基线方法为14.74至355.68 MiB；同时，该方法在无需任务特定训练的情况下，取得了具有竞争力的长时程重访自一致性（PSNR 19.52 dB，SSIM 0.536）和较强的视觉质量（成像质量0.713，美学质量0.512），且全部以人类可读的代码形式呈现。

---

## 342. ThinkVoice-Santral: A Turkish Call Center ASR Evaluation Set

**arXiv ID:** 2612.36347 | [PDF](https://arxiv.org/pdf/2612.36347v1)

**作者:** Bilal Emir Uçar `[一作]` (ThinkVoice), Yavuz Kömeçoğlu `[通讯]` (ThinkVoice)

**关键词:** `Computation and Language` `Recognition` `Data-Centric Learning` `Transformer` `Large Language Model` `Audio` `Benchmark`

为解决土耳其语开放式电话会话数据稀缺，以及难以衡量自动语音识别系统在含噪、自发的客户通话中与在干净录音条件下表现差异的问题，作者推出了 ThinkVoice-Santral 评测集。该评测集包含 2.45 小时经人工核验的客户语音，共 1,759 个片段，取自 104 通通过电话线路与语音智能体进行的角色扮演通话，涉及 10 位说话人，覆盖四个领域的八种客户服务场景。通话在两种条件下录制：标准条件和挑战条件，后者包含口语化表达、背景噪声、字母拼读和电子邮件口述，每个片段均按是否包含数字、拼读词或电子邮件地址进行了标注。对七个商业 ASR 系统和 Whisper large-v3 的评测表明，挑战条件下的错误率是标准条件下的 2.7 至 4.6 倍，且两种条件下最优的系统并不相同，说明基准排名依赖于评测条件。该数据集与评测代码已在 Hugging Face 上公开发布。

---

## 343. Measure First: The Noise Floor of an Autonomous Research Loop Dominates Its Accept Rule

**arXiv ID:** 2612.36359 | [PDF](https://arxiv.org/pdf/2612.36359v1)

**作者:** Brian Jalaian `[一作]` (University of West Florida), Venkat R. Dasari `[通讯]` (DEVCOM Army Research Laboratory)

**关键词:** `Machine Learning` `AI Code Assistant` `Optimization` `Computational Efficiency` `Knowledge Distillation` `Large Language Model` `Agentic AI` `Benchmark`

作者研究了一个自主科研智能体（迭代地修改代码、重新训练并评估）中的根本性问题：缺乏对评估分数噪声程度的任何度量，而作者认为这种噪声恰恰主导着"保留还是丢弃"的接受规则。他们通过四种途径量化了这一噪声基线：其一，在十六种设置下将某条生产级大语言模型蒸馏与量化流水线重跑三十次（共480次运行），发现不同设置下的运行间波动幅度相差3.7倍，且该流水线原作者所追求的提升无法与这一噪声区分开来；其二，审计26个系统的源代码，发现18个已部署的智能体循环中有16个在单次运行后即保留改动，且无一在代码中强制执行噪声估计；其三，在实测运行数据上重放11种决策规则，结果显示在效应量为半个标准差时，五次运行的Welch t检验功效达到0.180，而最优的有效e-process仅达到0.099；在方差齐性不成立的原假设下，Welch检验的平均假接受率为0.047（名义水平0.05），而采用由三次运行得到的外部噪声估计会在十六种设置中的十一种下使校正后的e-process失效；其四，在七种英伟达GPU模型上对冻结权重评估3,627次，发现分数变化是以整道题为单位发生的，两块各自完全可重复的GPU之间仍相差二十道题，而在所测试的四种情形中，逐个运行输入消除了漂移。在重放一百个决策时，即便是Welch检验也在约一半的循环中至少出现一次假接受。作者建议从业者在信任任何比较结果之前，先在目标硬件上将未改动的流水线至少重跑十次，使用能从运行自身估计噪声的检验方法（如Welch t检验）而非依赖外部提供的噪声水平，并且仅根据循环停止之后的运行来报告其收益。

---

## 344. RidgeSteer: Ridge-Regularized Activation Steering for Large Language Models

**arXiv ID:** 2612.36331 | [PDF](https://arxiv.org/pdf/2612.36331v1)

**作者:** Mingxu Zhang `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Hui Xiong `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

激活引导（activation steering）通过在中间表示上叠加方向向量来改变大语言模型在推理阶段的行为，但现有方法面临权衡困境：无约束方法需要人工搜索引导强度，以在行为增益与意外失真之间取得平衡；而硬零空间投影则需要大量领域相关的良性样本，并将最坏情况下的失真集中于所得参考子空间之外的方向。针对这些局限，作者提出了 RidgeSteer——一种岭正则化的激活引导方法，它将该权衡形式化为一个正则化目标，其唯一的全局最优解可给出闭式引导矩阵。作者进一步从理论上证明，在秩-k截断条件下，AlphaSteer 的估计器恰为 RidgeSteer 的一个退化极限，其硬约束会将最坏情况下的失真集中于良性参考子空间中不存在的方向。实验上，在3个模型的7项越狱基准测试中，所有指标均在单一验证集选定的工作点上测量，RidgeSteer 是唯一在所有一切模型上平均防御率均超过94%的引导方法，同时其完全过度拒绝率保持在基线模型的水平及以下，且 GSM8K 与 MATH-500 的准确率与基线模型的差距在1.8个百分点以内。

---

## 345. Visual Memory as Evidence: Persistent Task-State Reasoning in World-Action Models

**arXiv ID:** 2612.36341 | [PDF](https://arxiv.org/pdf/2612.36341v1)

**作者:** Junjie Gao `[一作]` (Nanyang Technological University), Mir Feroskhan `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Representation Learning` `Recurrent Neural Network` `Transformer` `Vision-Language-Action Model` `Diffusion model` `World Model` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

基于视频预训练的世界-动作模型（WAMs）利用习得的视觉动态进行机器人控制，近期基于记忆增强的方法通过视觉记忆扩展了其对交互历史的可访问性。然而，仅仅保留历史观测并不能显式地确保指令相关任务状态的持续维护与更新，因为历史观测提供的是"发生了什么"的证据，而后续动作取决于这些证据对当前演化任务状态意味着什么。为弥补这一空白，本文提出 State-WAM，它在视觉记忆的基础上引入循环状态推理器（RSR）以实现持续的任务状态推理。State-WAM 保留基于采样的视觉 KV 缓存，同时从以历史为条件的 Video DiT 特征中提取指令锚定的证据，并由结构化任务状态监督引导的循环状态在多次交互间整合这些证据并调制 Action DiT，从而以持续的任务状态信息补充视觉历史，用于动作生成。在 RoboMME 基准上，State-WAM 取得 53.75% 的总体成功率，优于最强的 WAM 基线 RTP 的 48.63%；移除循环任务状态通路后成功率降至 41.58%，表明其收益超出仅依赖视觉记忆的范畴。在涵盖四项机器人操作任务的真实世界评估中，State-WAM 取得 61.7% 的平均成功率，展现出在实际场景中的优越性能。

---

## 346. Programmable quantum alternating minimization circuits for multiple learning objectives

**arXiv ID:** 2612.36330 | [PDF](https://arxiv.org/pdf/2612.36330v1)

**作者:** Jiaye Li `[一作]` (Central South University), Shichao Zhang `[通讯]` (Guangxi Normal University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Physics Related`

跨多个学习目标进行量子优化需要可编程的选择机制、可复用的更新过程以及相干训练能力，而现有的量子优化方法尚不具备这些特性。本文提出了一种可编程的双模块量子交替最小化框架，该框架利用目标寄存器选择损失函数和正则化项，并通过数值描述符驱动跨兼容目标的共享条件更新，同时借助可逆的有限精度更新与反计算技术，实现无需中间测量或经典反馈的相干预测。电路仿真表明，在固定描述符槽位内新增第九个评分损失时，无论采用一轮还是四轮更新，均仅需额外增加36个原生逻辑门；而在8×8矩阵上对八个损失进行四轮更新时，电路共享使逻辑门数量相对于独立目标分支减少了83.7%。仿真干涉验证了正确的相位标记与工作区清理，并且对于所考虑的有理数惩罚函数族，九个二进制小数位即足以保持精确的条件更新，电路仿真还刻画了不同数值精度和目标容量下的资源需求。

---

## 347. CloudDBOpsBench: Fine-Grained Process Evaluation of Agents for Cloud Database Operations

**arXiv ID:** 2612.36383 | [PDF](https://arxiv.org/pdf/2612.36383v1)

**作者:** Zhaoyan Hong `[一作]` (Renmin University of China), Xiaoyong Du `[通讯]` (Renmin University of China)

**关键词:** `Databases` `Anomaly Detection` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text` `Benchmark`

现有的数据库操作交互式基准主要关注数据库管理系统层面的操作和端到端结果，而对云特定操作以及智能体的步骤级能力评估不足。为填补这一空白，本文提出了 CloudDBOpsBench，这是一个交互式基准，涵盖六种云数据库产品上的 975 项任务，涉及 23 类异常和六个运维辅助领域。该基准将真实运维场景转化为可执行任务，同时保留关键的运维机制与诊断证据，并基于专家标注和多样化的智能体轨迹构建多路径的步骤级参考标准，从而通过程序化校验与大模型评判实现细粒度的过程评估。实验结果表明，智能体通常能够理解任务却无法完成，且这一差距在不同云数据库产品间存在差异；即便是成功完成任务的智能体，也可能违反安全约束或做出缺乏依据的断言。

---

## 348. Material-Informed Agentic Framework for Unified STEM Image Restoration

**arXiv ID:** 2612.36403 | [PDF](https://arxiv.org/pdf/2612.36403v1)

**作者:** Haoming Tong `[一作]` (Chongqing University), Yanwei Pang `[通讯]` (Tianjin University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Classification` `Retrieval` `Data-Centric Learning` `Agentic AI` `Supervised Fine-Tuning` `Vision Language Model` `Image` `Benchmark` `Physics Related`

原子分辨率扫描透射电子显微镜（STEM）图像常同时受到电子计数涨落、探测器异常和扫描畸变等耦合退化的影响。尽管目前已存在针对单一退化类型的专用复原模型，但各类退化效应往往相互叠加，且每一步复原都会改变图像状态，致使固定的工具执行序列难以适应复杂的混合退化情形。为此，作者提出STEM-AIR——一个通过领域特定退化感知与执行反馈来动态协调专用复原工具的自适应框架。该方法构建了涵盖七种退化类型和四种实际混合退化场景的配对基准数据集，用于训练场景专用复原工具库；并通过领域特定指令微调适配视觉-语言质量评估模型以判断复原需求，同时引入无参考指标提供互补反馈；在此基础上，STEM-AIR借助滚动规划、候选结果筛选、反思与回滚机制动态调整工具调用序列与终止决策。实验表明，在四种退化场景下，STEM-AIR在多数评估指标上均优于现有复原方法，并且相较于已有的STEM到晶体结构流程，其在下游晶体结构模板检索任务中的整体Top-1准确率提升了2.48%。

---

## 349. SLOVA: Multi-Task Policy Learning via Visual-Action Alignment for Separating Look-Alike Observations Whose Actions Differ

**arXiv ID:** 2612.36421 | [PDF](https://arxiv.org/pdf/2612.36421v1)

**作者:** Yichen Wang `[一作]` (Kyushu University), Danilo Vasconcellos Vargas `[通讯]` (Kyushu University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Contrastive Learning` `Auto Encoder` `Image` `Multimodality`

许多从演示数据中训练的多任务操作策略只在动作头的输出上施加损失，虽然这也以端到端方式训练了视觉编码器，但该损失从未直接要求视觉特征去区分那些外观相似却需要不同动作的观察。为解决这一问题，SLOVA 引入了一个视觉-动作对齐目标——即策略的视觉特征与动作自编码器潜变量之间的对比损失——它要求每个观察的视觉特征在整个训练批次的所有动作块中识别出其所对应的动作块，因此其梯度会集中于视觉编码器尚无法区分但动作各异的观察样本。该目标仅在训练阶段使用，在部署时不增加任何参数。由此得到的策略在五个 LIBERO 子套件共 130 个仿真任务上取得了 96.2% 的平均成功率，在规模最大的 LIBERO-90 套件上达到 95.7%；在低成本机械臂的真实世界测试中，它在八项任务的 160 次试验中成功率为 82.5%。消融实验表明，去掉该对齐目标会使 LIBERO-90 上的成功率下降 6.35 个百分点，这说明直接监督视觉特征（而非仅通过动作头进行监督）能够提升多任务模仿学习的成功率。

---

## 350. Infinite Families of PBIBD(2)s From Array-Based QC-LDPC Codes

**arXiv ID:** 2612.36410 | [PDF](https://arxiv.org/pdf/2612.36410v1)

**作者:** Hongwei Zhu `[一作]` (Guangzhou University), He Zhang `[通讯]` (Guangzhou University)

**关键词:** `Information Theory`

本文研究编码理论与组合设计理论交叉领域的一个逆问题：能否从结构化低密度奇偶校验（LDPC）码的低重量码字中恢复出结构化的组合设计。作者聚焦于基于二元阵列的准循环LDPC（QC-LDPC）码，其校验矩阵由循环子矩阵的规模以及各块行中的指数步长参数化，并证明指定重量的码字的支撑集构成两类结合的部分平衡不完全区组设计（PBIBD(2)）。具体而言，当指数步长为(0, 1, 2)时，重量为六的支撑集产生一族无穷的拉丁方型L3(q) PBIBD(2)；当指数步长为(0, 1)时，重量为四和重量为六的支撑集分别产生两族无穷的拉丁方型L2(q) PBIBD(2)；当指数步长为(1, 4, 7)时，重量为四的支撑集产生一族无穷的正则分组可分PBIBD(2)。文中显式地确定了这些设计的参数及其底层的结合方案。已有工作曾从二次残数码和三维不变码中导出PBIBD，也曾利用平衡不完全区组设计或PBIBD来构造QC-LDPC码，而本文声称首次实现了从阵列型QC-LDPC码的指定低重量支撑集出发，系统地构造出无穷多族PBIBD(2)。

---

## 351. A Geometric Theory of Class Subsetting in Neural Collapse with Applications to Machine Unlearning

**arXiv ID:** 2612.36393 | [PDF](https://arxiv.org/pdf/2612.36393v1)

**作者:** Weidong Zheng `[一作]` (Shanghai Jiao Tong University), Dongfu Yin `[通讯]` (Guangdong Laboratory of Artificial Intelligence and Digital Economy)

**关键词:** `Machine Learning` `Safty and Privacy` `Representation Learning`

现有的神经坍缩（neural collapse, NC）理论刻画了训练末期完整类别集合的几何结构，此时最后一层特征与分类器收敛到一个单纯形等角紧框架（simplex equiangular tight frame, ETF），但该类集发生变化时其演化规律仍在很大程度上未被探索——这一空白与类别级机器遗忘（machine unlearning）尤为相关，因为传统的输出层度量难以检测表征层面残留的知识。为解决这一问题，作者提出了类别中心特征反转（Class Center Feature Reversal, CCFR）作为诊断方法，并将NC理论扩展到变化的类别集合。他们建立了单纯形ETF的子集封闭性质，证明任意类别子集的重新中心化类别均值仍构成一个单纯形ETF，这意味着在理想NC条件下，原始模型与重训练模型在保留类别之间具有相同的中心化余弦相似度。他们进一步刻画了全局中心化所诱导的几何扰动，推导出一个零和性质、成对内积与范数乘积之比的闭式表达式以及相应的距离关系，并证明引入未知类别会产生一种结构化扰动，该扰动将训练类别均值与未知类别均值之间的平均内积约束为由平移能量决定的负值。基于这些理论结果，作者提出了保留类别等角性误差作为表征层面的度量指标，用于在超越传统输出层度量的基础上评估遗忘效果，从而能够区分真正的知识删除与表层的知识抑制。

---

## 352. From Design Choices to Engineering Risks: A Large-Scale Empirical Study of Best Practices and Code Smells in Developer-Facing Open-Source Agent Frameworks

**arXiv ID:** 2612.36371 | [PDF](https://arxiv.org/pdf/2612.36371v1)

**作者:** Yibo Zhai `[一作]` (Communication University of China), Haoyu Wang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Software Engineering` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Review/Survey Paper`

大语言模型（LLM）的快速发展加速了LLM智能体在软件工程、数据分析、信息检索和自主任务中的应用，LangChain等流行的开源框架已成为构建LLM智能体的重要开发工具包。然而，现有研究主要从安全性、性能和可靠性角度考察LLM智能体，对于底层框架如何影响智能体构建实践、下游采用情况以及质量风险，仍缺乏实证证据。为填补这一研究空白，作者开展了一项关于开源LLM智能体项目实践与代码坏味（code smell）的大规模实证研究。他们收集了116个候选智能体框架，识别出10个流行框架，并通过流行度分析、仓库维护状况和生命周期分析对其进行刻画。他们从官方文档、API参考和公开指南中归纳出14条智能体构建最佳实践，并将其中的7条转化为10种可观测的代码坏味模式。随后，他们比较了各框架的支持情况，并分析了来自73,014个仓库的15,042条框架—项目观测记录，对应13,002个去重后的下游项目。结果显示，各框架的支持程度不均衡，其中LangGraph综合得分最高，其次为LangChain和CrewAI。下游代码坏味问题普遍存在：96.79%的被报告项目至少包含一种代码坏味，75.33%至少包含两种，4.38%包含四种及以上。

---

## 353. Elastic Rank Allocation for Fine-Grained Quality-Latency Control in Diffusion Transformers

**arXiv ID:** 2612.36351 | [PDF](https://arxiv.org/pdf/2612.36351v1)

**作者:** Sihyeon Ha `[一作]` (Pohang University of Science and Technology), Yo-Seb Jeon `[通讯]` (Pohang University of Science and Technology)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Flow-based Model` `Image`

现代扩散模型借助流匹配与蒸馏技术，能够以更少的采样步数生成高质量输出，但这也使基于步数的质量—延迟控制变得日益粗糙，因为步数增减一步就会改变单次请求计算量的较大比例。为解决这一问题，本文提出了 ElasticRank，一种在模块与采样步之间自适应调整秩的细粒度质量—延迟控制方法。该方法采用激活白化的奇异值分解来构建嵌套的低秩近似，使得秩配置可以在不同请求之间或采样轨迹内部切换，而无需额外的因子传输。在给定的实测延迟预算下，ElasticRank 联合分配各模块与各采样步的秩，以最小化轨迹误差的代理指标，作者并就所得秩分配相对于该代理指标的最优性间隙给出了理论界。在 FLUX.1-dev 上的实验表明，与仅基于步数的控制方法相比，ElasticRank 实现了更优的质量—延迟权衡。

---

## 354. Many-to-Many Sparse Routing between Interpretable Features

**arXiv ID:** 2612.36334 | [PDF](https://arxiv.org/pdf/2612.36334v1)

**作者:** Frank Qiu `[一作]` `[通讯]`, Frank Qiu

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本研究通过在固定的输入特征字典与输出特征字典之间拟合一个稀疏线性映射，考察可解释特征如何在MLP子层内部组合，从而刻画多对多的特征路由。尽管该路由器的训练目标仅是重建MLP的输出，其各个系数却能预测MLP对针对性特征干预的响应方向和幅度，即使相应的输出特征并未被激活也是如此。通过考察Qwen2.5-1.5B中不同深度的MLP，作者识别出两种路由模式以加法方式组合、进而产生更复杂行为的回路：一种是体现语义组合的代词—句首回路，另一种是体现上下文相关强化的冠词—介词回路。将分析扩展到Gemma 3 1B和Qwen2.5-7B后，所学路由器的结构特性与预测特性在不同模型家族和不同规模之间保持一致，表明这些路由特征并非某一特定架构或规模的产物。

---

## 355. SPARK: From foundation-model representations to controllable feedback for creative ideation

**arXiv ID:** 2612.36348 | [PDF](https://arxiv.org/pdf/2612.36348v1)

**作者:** Jung Han Shin `[一作]` (Seoul National University), Soyeon Jun `[通讯]` (Seoul National University Medical Research Center)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Auto Encoder` `Text`

语言模型虽能评估开放性的人类想法，但如何解读这些评估背后的内部特征并将其转化为可控的反馈，仍是一个开放性问题。作者提出了SPARK（面向可操作表征键的稀疏自编码器探测）框架，该框架无需微调，即可将冻结的基础模型读出结果转化为适应用户既有想法的线索选择器。SPARK对正在生成的想法进行密集表征打分，并将读出权重投影到冻结的稀疏自编码器（SAE）特征上；随后通过参考共激活图将活跃的历史特征与未激活的目标特征相联结，从而检索出具体的示例线索。在替代用途任务（AUT）中，SPARK能够预测人类原创性，区分指向更高与更低原创性的线索（正向线索与负向线索），并按要求提供目标特征，相关效应在两个模型家族中均可复现，并可扩展到词语联想任务和短篇故事写作。在三项人类实验中，实时打分提升了原创性，方向性SPARK线索改善了探索体验；调节与既有想法的连接强度可以控制线索中呈现哪些特征，且参与者会立即将下一个想法转向所展示的线索。综合来看，这些发现表明确冻结的基础模型评估器可以作为跨评估标准、跨开放性任务的可控反馈选择器。

---

## 356. Image Learning with Exponentially Fewer Probabilistic Bits than Pixels

**arXiv ID:** 2612.36427 | [PDF](https://arxiv.org/pdf/2612.36427v1)

**作者:** Travis Wanless `[一作]` (Clemson University), Lubomir Kostal `[通讯]` (Czech Academy of Sciences)

**关键词:** `Emerging Technologies` `Classification` `Recognition` `Computational Efficiency` `Image` `Physics Related`

此前基于概率比特（p-bit）网络构建的图像分类器均采用每个像素对应一个 p-bit 的方案，且仅在手写数字的黑白图像上进行了测试。本工作证明，通过让 n 个 p-bit 表征 2^n 个像素、并以灰度级设定相应概率，即可将灰度图像表示为 p-bit 联合状态上的概率分布，从而用远少得多的 p-bit 实现对图像的习得与分类。一台由八个 p-bit 构成的高分子概率计算机原位学习到了这样的分布，在没有固定任何单元的情况下，利用习得的偏置与耦合完成了图像分类。在手写数字任务上，将耦合与偏置共同学习，使测试图像的正确分类比例从一半以上提高到接近四分之三。在仿真中，128×128 像素的分辨率仅需 14 个 p-bit 且不损失精度，而十个 p-bit 配合每类别若干原型即可将手写数字分类到与数千个 p-bit 构成的网络相当的准确度。无论像素数量多少，单次分类只需对 p-bit 进行一次扫描，该方案被认为适用于任何可表示为 p-bit 联合状态上概率分布的数据。

---

## 357. One Score for All: Robust OOD Detection across Pretrained Classifiers

**arXiv ID:** 2612.36340 | [PDF](https://arxiv.org/pdf/2612.36340v1)

**作者:** Jin Mo Yang `[一作]` (Seoul National University), Saewoong Bahk `[通讯]` (Electronics and Telecommunications Research Institute)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Domain Adaptation` `Image` `Benchmark`

本文研究事后（post-hoc）分布外（OOD）检测这一难题，要求在更换不同预训练分类器以及不同校准预算时仍能保持稳健。作者指出，预训练模型一旦改变，特征统计量的分布内/分布外排序可能发生反转，而当仅由少量样本估计时，类别相对参考（class-relative reference）会变得不可靠。为此，作者提出 ONE——一种通用的打分与拟合流程，利用预训练类别信息同时完成检测证据的融合与其参考量的估计：将原始 logits 与归一化特征空间中的高斯形式拟合在对应类别内部先行结合，再进行跨类池化，从而在保留各分支整体证据的同时保留其软性类别重叠关系，而非通过标量融合丢弃类别对应关系。特征参考的估计方式是依据样本数量与估计的失配程度，将经验类中心向由分类器导出的先验收缩，并依据样本可得性对协方差进行正则化；参考量与两个独立的证据尺度均使用带标签的分布内数据拟合，同时保持网络冻结。评估采用 regret（后悔值）指标，定义为在每种设置或检查点上与 25 种被评估打分方法中最佳者的 AUROC 差距，覆盖九个基准设置和 30 个公开 ImageNet 检查点。作者报告称，ONE 取得最小的最大后悔值（4.4 和 6.7 个点）和最小的平均后悔值，其平均 AUROC 也最高（86.9 和 85.6），并且在从每类一个带标签分布内样本到完全校准的各种均衡校准预算下，其平均后悔值始终最小。

---

## 358. Fuse-Assess-Refine: Recurrent Source-Referenced Self-Feedback for Infrared-Visible Image Fusion

**arXiv ID:** 2612.36409 | [PDF](https://arxiv.org/pdf/2612.36409v1)

**作者:** Yuan Ruan `[一作]`, Pengfei Zhu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Knowledge Distillation` `Representation Learning` `Recurrent Neural Network` `Auto Encoder` `Image` `Multimodality`

本文针对现有红外-可见光图像融合（IVIF）方法的局限性展开研究：这些方法通常通过预设目标、任务特定监督或外部条件来规定融合行为，缺乏一种能够联合利用源参考的像素级与语义级监督、对不断演化的融合结果进行评估与优化的反馈机制。作者提出了融合-评估-优化（Fuse-Assess-Refine，FAR）框架，这是一种循环式红外-可见光图像融合框架，无需融合图像真值、任务标注或外部提示即可实现"评估-优化-再评估"的循环过程。在每次迭代中，源参考像素评估器通过将当前融合结果与可靠的源图像响应进行对比，推导出关于可见光结构、热辐射显著性和光照条件的证据与修正方向；同时，语义上下文编码器通过以跨模态一致性加权的 DINOv2 蒸馏学习无标注的语义上下文。这些信号经由证据门控特征优化器整合为多尺度特征更新，更新后的融合结果再被重新评估以生成后续优化的指导信息，从而形成循环反馈闭环。文中开展了大量的对比实验、下游任务实验和消融实验，以展示 FAR 的融合性能，并验证其源参考的像素级与语义级自监督反馈机制及循环优化机制的有效性。

---

## 359. RoamBench: What's Next for VLMs in General Mobility Beyond Arrival?

**arXiv ID:** 2612.36406 | [PDF](https://arxiv.org/pdf/2612.36406v1)

**作者:** ZYT AI Team `[一作]` `[通讯]`, ZYT AI Team

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Transformer` `Vision Language Model` `Gaussian Splatting` `Multimodality` `Benchmark`

本文考察了当前通用视觉-语言模型在多大程度上接近支持长时程移动能力——这是自主包裹配送、校园巡逻等任务所必需的——并提出了 RoamBench，一个基于 90 个用三维高斯泼溅（3D Gaussian Splatting）重建的真实场景构建的闭环基准，这些场景涵盖八类场所、超过 95 万平方米的可通行空间以及 2,720 个已标注的店铺。该基准依据用户所指定的内容（从一条路线到一个调查区域）将 12 个子任务划分为四类，用于评估模型能否提交从起点到目标的可行走路线，以及在固定路线回放中能否利用自身记录重访地点。在 26 个场景中开展的 1,755 次运行涉及八个模型，记录的用量超过 35 亿个词元，估计累计运行时长为 4,900 小时，其中七个模型在统一测试框架下进行了比较。GPT-6 Astra 和 Gemini 4 Argon 各自在 21 个单目标回合中的 19 个里到达了指定店铺，但在另一项最短路线任务中，Astra 在 75% 的回合中提交了有效路线，而 Argon 仅为 15%，且七个模型中有三个完全未提交任何有效路线。即便是表现最好的模型 Astra，在记忆引导的重访任务中也仅完成了 15 个请求中的 7 个，而十个场景中最高平均平面图交并比（IoU）为 44.09%（Astra）。作者据此得出结论：尽管最强的模型无需导航微调即可到达远处目标，但七个模型中没有一个能够可靠地处理全部四类请求。

---

## 360. CR-PFN: In-Context Prediction of Cumulative Incidence under Competing Risks

**arXiv ID:** 2612.36398 | [PDF](https://arxiv.org/pdf/2612.36398v1)

**作者:** Jiayi Cheng `[一作]` (New York University), Michal Mankowski `[通讯]` (NYU Langone Health)

**关键词:** `Machine Learning` `Data Synthesis` `Meta Learning` `Data-Centric Learning` `Transformer` `Tabular` `Biomedical Data` `Benchmark`

在竞争风险情境下，一个研究对象可能因若干互斥原因之一而失效，此时关注的量是各原因对应的累积发生函数（CIF），然而现有的竞争风险模型需对每个数据集分别拟合，在小样本队列上表现并不可靠。作者提出CR-PFN，一种仅在合成任务上训练的先验-数据拟合网络（prior-data fitted network），它将新数据集的删失训练行作为上下文输入，并在单次前向传播中为二至六种原因生成相互一致的CIF。该方法融合了以下要素：一个合成先验，它用单一公式抽取某任务的所有原因特异性风险函数，使各原因之间具有共享结构；一个将时间与原因置于同一概率单纯形上的输出层；以及精确的闭式训练目标。在12个留出数据集上，CR-PFN相较于原因特异性Cox回归将积分Brier分数降低了3.2%，并在其中10个数据集上表现更优，且该增益集中于训练行数少于1,600的数据集；在全部六项评估指标上，它均优于按各原因分别调用一次的单事件模型SurvivalPFN。在单事件生存任务上，CR-PFN在44个数据集中的39个上取得低于SurvivalPFN的积分Brier分数，在38个上取得低于SurvPFN的积分Brier分数；且一个规模为440万参数的CR-PFN版本（与SurvPFN体量相当）仍保持这一优势。

---

## 361. Decision Model for Automatic Short Answer Grading

**arXiv ID:** 2612.36396 | [PDF](https://arxiv.org/pdf/2612.36396v1)

**作者:** Michael Lawrence Castanares `[一作]` (Predictive Systems Inc), Allan Tan `[通讯]` (Predictive Systems Inc)

**关键词:** `Artificial Intelligence` `Classification` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

在多样化学生作答情境下规模化应用自动简答题评分（ASAG）面临挑战，因为生成式大语言模型（LLM）在生产环境中会带来较高的响应延迟与成本，而决策模型（DM）通过将评估转化为在封闭选项上的直接分类，提供了一种快速、低成本的替代方案。尽管前沿LLM能取得较高的评分准确率，但其推理延迟达200–800毫秒，且对数据集偏移较为敏感。作者在ASAG2024基准以及一个新的口语评估数据集BetterEd2026上，将决策模型（Jev和Laya）与LLM进行了对比，发现Jev在准确率上与LLM相当（平均绝对误差约0.20），而延迟仅约为其十分之一（约20毫秒）。作者进一步表明，撰写原子化、明确化的评分规则可使Jev与人工评分之间达到中等一致性（Cohen's kappa = 0.54）。总体而言，这些发现凸显了将决策模型与精心的评分规则设计相结合，有望实现快速、可扩展的对话式评估ASAG。

---

## 362. Chordal Bipartite Vertex Deletion is Fixed Parameter Tractable

**arXiv ID:** 2612.36408 | [PDF](https://arxiv.org/pdf/2612.36408v1)

**作者:** Ajaykrishnan E S `[一作]` (University of California, Santa Barbara), Anikait Mundhra `[通讯]` (University of California, Santa Barbara)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

弦二部图顶点删除问题——给定一个图 G 和整数 k，判断删除 k 个顶点后是否能得到弦二部图——其参数化复杂性一直是一个开放问题，曾在 FSTTCS 2010 和 SODA 2017 上被明确提出。若一个二部图不含长度至少为六的诱导圈，则称其为弦二部图；该类图上的若干在一般图上属于 NP 难的问题可在多项式时间内求解，例如反馈顶点集、最大诱导匹配和树宽。该类图与超图的无环性密切相关：超图是 β-无环的当且仅当其关联图是弦二部图，而 β-无环性是最一般的无环性概念，在此概念下 #SAT、负合取查询求值以及二元多项式优化等问题仍是可解的。对于一个可在多项式时间内识别的图类 Π，暴力搜索可在 n^{k+O(1)} 时间内求解 Π-顶点删除问题，自然的问题是是否存在运行时间为 f(k)·n^{O(1)} 的固定参数可解算法；Marx 于 2006 年针对密切相关的弦图顶点删除问题给出了肯定答案，但其二部图类比情形始终未获解决。本文通过给出一个运行时间为 k^{O(k)} n^{O(1)} 的固定参数可解算法，解决了弦二部图顶点删除这一开放问题。

---

## 363. Stringology in MPC: Suffix Array and Applications in $\mathcal{O}(1)$ Rounds

**arXiv ID:** 2612.36423 | [PDF](https://arxiv.org/pdf/2612.36423v1)

**作者:** Panagiotis Charalampopoulos `[一作]` (King's College London), Solon P. Pissis `[通讯]` (The Cyprus Institute)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Text`

本文在大规模并行计算（MPC）模型下研究后缀数组与后缀树的构造问题，其中每台机器拥有 O(n^{1-ε}) 的本地空间（ε 为常数且 0 < ε < 1）。此前的工作中，Gilbert 等人（SPAA 2023）实现了 O(1) 轮，但需要 Õ(n^{1+ε}) 的总空间；而 Golan 与 Kraus（CPM 2025）实现了 O(n) 的总空间，却需要 O(log log n) 轮，且要求 ε ≤ 1/2，因此其算法无法在所有常数 0 < ε < 1 范围内完全可扩展。本文作者给出了完全可扩展的确定性算法，能够在 O(1) 轮、O(n log* n) 总空间内构造长度为 n 的字符串的后缀数组和最长公共前缀（LCP）数组，或在 O(α(n)) 轮、O(n) 总空间内完成构造，而后缀树只需额外的 O(1) 轮和 O(n) 空间即可得到。该方法将字符串同步集的最优 MPC 构造（Kempa 与 Kociumaka，STOC 2019）与一种并行处理多个尺度的递归技术相结合。作为应用，作者在 O(1) 轮、O(n log* n) 空间内解决了 Burrows-Wheeler 变换构造、最长公共子串、字典匹配以及 O(n) 个最长公共扩展（LCE）查询的批处理问题；而精确模式匹配、最大回文以及 O(n/log* n) 个 LCE 查询的批处理仅需 O(1) 轮和 O(n) 空间；对于 LZ77 分解，当 0 < ε < 1/2 时，可获得与后缀数组相同的两种空间—轮数权衡。

---

## 364. ForceDuplex: Full-Duplex Force-Aware Robot Agents that Listen, Feel and Revise While Acting

**arXiv ID:** 2612.36391 | [PDF](https://arxiv.org/pdf/2612.36391v1)

**作者:** Wangyu Sun `[一作]` (Hangzhou Institute for Advanced Study, University of Chinese Academy of Sciences), Yihong Zhao `[通讯]` (Hangzhou Institute for Advanced Study, University of Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Multimodality` `Text` `Image` `Sequential` `Benchmark`

许多机器人智能体只有在当前动作或推理步骤结束后才处理新指令，而ForceDuplex是一种全双工机器人使用智能体，在运动与接触过程中同时整合语言、视觉与力反馈。其语义-物理契约机制使视觉语言模型能够通过带版本控制、限时且可撤销的指令来引导快速局部控制器，同时生成过程中的交错机制允许新指令与接触证据在解码期间进入同一VLM上下文；智能体可借助引用物体力历史的作用域更新来修正自身目标。一个预热过程将场景编译为可变规模的动作嵌入集合，一个仅2.6 MB的力门控指针头可在这些动作中进行选择，无需固定的动作词表；同时，混合接触求解器向智能体报告停滞与不可行状态，从而触发撤退、重新观察与重新进入。在432个配对MuJoCo任务中，完整版ForceDuplex的任务完成率达90.0%，而半双工智能体为38.9%，导纳基线为49.3%；它恢复了全部48个卡死的插入任务，并处理了全部96个运动中编辑指令，仿真中指令撤销时间中位数为4毫秒，而半双工智能体为2.4秒。在离线评估中，指针头在未见过的物体名称与表述上取得97.8%的零样本动作选择准确率，在单块RTX 4090上的第95百分位延迟为58毫秒；在一项有监督的硬件试验中，配备腕部力传感与125 Hz控制回路的UR5能够响应开放词汇指令，抓取未见过的物体并将其放置到未见过的平台上。

---

## 365. Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment

**arXiv ID:** 2612.36394 | [PDF](https://arxiv.org/pdf/2612.36394v1)

**作者:** Si Yong Lee `[一作]` (Stony Brook University), Yoon Seok Yang `[通讯]` (The State University of New York, Korea)

**关键词:** `Machine Learning` `Computational Efficiency` `Classification` `Anomaly Detection` `Spiking Neural Network` `Recurrent Neural Network` `Time Series` `Biomedical Data` `Sequential` `Electrocardiogram`

脉冲神经网络有望实现无乘法器推理，但在实际中其递归和投影运算仍需执行真正的乘法，而所声称的效率提升通常只是仿真结果，并未在硬件上实测。作者提出了Firefly——一个脉冲驱动的态空间模型，以完全无乘法器的整数流水线形式部署，并在真实的神经形态片上系统上实现比特精确。其所有重权重层仅消费二值脉冲，模块间残差本身也是脉冲流，使主干网络仅做累加；随后用两项加法形式的二次幂消除最后的标量乘法，从而在无需重训练的情况下使脉冲核心中不存在任何乘法器，精度与使用乘法的int8相差+0.42/+0.13/-0.11个百分点以内。两项设计选择实现了精确且并行的部署：带门控的软复位核心以定点迭代形式书写，使训练所用的并行扫描与推理所用的顺序扫描评估同一递归，训练-部署差距在标签层面为零；以及与递归状态解耦的输入投影门控，其整数logit在各通道划分核心间一致归约。在PTB、ADFTD和PTB-XL上，FP32训练的Firefly以少11–110倍的参数量和按运算次数估计低1–3个数量级的能耗匹配最强的Transformer基线，并在PTB上比此前的脉冲态空间模型高出+6.8个百分点。硬件声明得到直接验证：设备端整数固件在每个完整测试集上与整数参考实现比特精确一致，并在各数据集上保持在FP32精度0.2–0.9个百分点以内（在PTB上，FP32为87.18%，使用乘法的int8为86.99%，无乘法器为87.41%），且由输入投影门控实现的通道并行映射达到0.44秒/样本，相比标量层划分基线获得8.38倍端到端加速，其中2.40–2.66倍仅归因于并行映射。

---

## 366. NoteStradamus: Notes to Predict Closed LLM Behavior

**arXiv ID:** 2612.36386 | [PDF](https://arxiv.org/pdf/2612.36386v1)

**作者:** Anish Kiran Kulkarni `[一作]` (Cisco Systems), Prashanth Arun `[通讯]` (Cisco Systems)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

语言模型通常通过不公开模型权重或激活值的API部署，这使得用户难以了解哪些输入容易导致错误。本文研究了"行为笔记"（behavior notes）：基于对目标模型回答的标注样本，由一个语言模型针对每个主题领域撰写一条说明，描述目标模型容易出错的问题类型。作者检验了这类笔记是否确实能帮助预测模型识别目标模型在新问题上的错误，评估指标为MCC、Cohen's kappa和F1，并提出了一种智能体框架，其中撰写者根据其草稿在留出样本上预测效果的提升程度迭代地改进笔记。在来自MMLU和MMLU-Pro的17个测试领域上，与仅给定目标模型错误率的基线以及仅给定目标模型对相似问题回答的基线相比，GPT-5.5生成的单次撰写笔记和智能体迭代笔记在所研究的全部八个目标模型上均提升了kappa和F1指标下的预测效果。提示词优化将平均kappa从0.179提升至0.181，而智能体迭代改进的笔记达到0.209。最后，作者表明，笔记相对于错误率基线的提升可作为奖励信号，用于通过GRPO训练更小的开放权重撰写智能体；对Gemma 4 31B进行训练后，在三个训练目标上平均使训练目标的kappa提升了0.013，且在其他目标上未检测到性能损失。

---

## 367. Same Rankings, Different Learning Outcomes: Evaluating Visual Rewards for Robot Learning

**arXiv ID:** 2612.36350 | [PDF](https://arxiv.org/pdf/2612.36350v1)

**作者:** Junnan Nie `[一作]` (Peking University), Songfang Huang `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Image` `Benchmark`

视觉奖励模型与价值模型通常通过离线时间相关性和轨迹质量排序来评估，而这些指标上的优异表现往往被解读为其预测能够为策略学习提供有用奖励的证据。本文通过在仿真环境和真实机器人上进行强化学习实验来检验这一解读，结果发现高离线分数并不总能转化为学习收益——加入高分奖励甚至可能阻碍学习。受控变换实验表明，在排序分数完全相同的情况下，学习结果却存在显著差异，而更强的时间相关性反而可能偏向于效果更差的奖励。此外，依据离线分数挑选奖励模型相比均匀随机选择并未表现出明显优势。这些结果表明，所评估离线指标的提升并不能确立学习效用方面的提升，而关于奖励模型或价值模型通过奖励塑造改善策略学习的主张，需要直接的强化学习证据支持，而不能仅依赖离线评估。

---

## 368. Agreement Is Not Alignment: Measuring Shared Divergence in LLM Judge Panels

**arXiv ID:** 2612.36354 | [PDF](https://arxiv.org/pdf/2612.36354v1)

**作者:** Aman Singh Thakur `[一作]` (Amazon.com), Rishi Vedula `[通讯]` (Amazon Web Services)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本文考察大型语言模型评审面板之间的一致性是否真正反映了与人类判断的对齐，并在涵盖聊天机器人偏好、文本摘要和机器翻译的七个基准上进行了评估。作者发现，在七个基准中的六个里，评审彼此之间的一致性高于其与人类评分者的一致性，但仅凭这一差距无法区分噪声性的人类评分与评审共有的偏差。为解决这一问题，作者将斯皮尔曼衰减校正（此前用于比较两组人类评分者）改造为一种名为"共享评审分歧百分比"（SDP）的指标，用于在剔除人类评分者之间的独立噪声后，估计评审之间共享的变异中有多少无法由人类偏好解释。应用SDP后，作者发现在七个基准中的五个上，假设人类评分者不存在系统性偏差，评审共享变异中有19%至48%无法由人类偏好解释。作者进一步检验了五种常见的、旨在提升与人类对齐程度的缓解策略，发现没有一种策略能在所有任务中一致地降低共享评审分歧：有些策略反而使其升高，另一些策略虽提升了与人类的一致性，却并未实质性降低共享分歧。作者据此得出结论，与人类更好的一致性并不必然意味着更低的共享评审分歧，这促使我们将人类一致性与共享评审分歧作为互补的诊断指标同时加以测量。

---

## 369. EvolveSPI: A Self-Recursive Multi-Agent Framework for Social Proactive Intelligence in Embodied Agents

**arXiv ID:** 2612.36417 | [PDF](https://arxiv.org/pdf/2612.36417v1)

**作者:** Kuofei Fang `[一作]` (State Key Laboratory of Autonomous Intelligent Unmanned Systems, Tongji University), Zheng Lian `[通讯]` (State Key Laboratory of Autonomous Intelligent Unmanned Systems, Tongji University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Meta Learning` `Large Language Model` `Agentic AI` `Prompt Engineering` `Multimodality` `Benchmark`

本文研究了社会主动智能（Social Proactive Intelligence, SPI）这一挑战，SPI指具身智能体在感知细微社会情境、并依据社会规范采取行动（而不仅仅是完成任务）方面的能力；作者指出，现有大多数具身智能体尚不能真正理解或主动运用此类社会规范。本文借鉴社会学习理论——该理论认为人类通过反复试错与累积反馈来完善社会能力——作者主张递归式自我改进（Recursive Self-Improvement, RSI）是通向SPI的一种自然范式，并提出了EvolveSPI，称其为面向该目标的首个多智能体RSI框架。在EvolveSPI中，一组智能体在连续多轮中逐步积累社会经验，通过回溯先前决策来优化自身判断，同时由一个专门的RSI调度模块调节社会规范的生成与检索方式，引导智能体避免重复犯错。作者在标准SPI基准上对EvolveSPI进行了评估，结果显示其在多种骨干模型上均取得了一致的性能提升，证实该框架能使智能体通过迭代校准逐步获得类人的社会得体感，从单纯的任务执行转向具有社会响应性的行为。代码已包含在补充材料中，并将公开发布。

---

## 370. How Much of Agent-Benchmark Progress Is Certifiable?

**arXiv ID:** 2612.36344 | [PDF](https://arxiv.org/pdf/2612.36344v1)

**作者:** Ayan Chatterjee `[一作]` `[通讯]` (BioClarity AI, Inc.), Ayan Chatterjee (BioClarity AI, Inc.)

**关键词:** `Artificial Intelligence` `Benchmark` `AI Code Assistant` `Robotic Intelligence` `Agentic AI` `Text` `Sequential`

智能体基准既被用于构建系统，也被用于报告系统，因此所报告的增益是经过筛选之后的增益；本文以比特为单位为筛选"付费"，并追问哪些结论能够幸存。一个基准分数可以支持两种不同的主张——系统在从基准自身环境中抽取的新任务上表现更好，以及系统在真正全新的环境中表现更好——而对第二种主张而言，筛选代价要高得多。作者推导出：在共有 n 个环境、筛选预算为 b 比特时，若要求每个环境都体现出增益，则可被认证的最小增益恰为 c(2^((b+log₂(1/δ))/n)−1)，其中 c 是任一环境可能承受的最大损失；并证明乘积型 e 值可以达到这一界，而任何有效的认证器在某个实例上都必须付出同样的 b/n 项。在 SWE-bench Verified 上（最佳分数提升了 74.8 分），在新任务上的改进得到了认证：其符号在 369 比特筛选下、且不对任务难度作任何假设时依然成立，61.9 分在用于支付公开提交之间任意比较的 15.0 比特下得以幸存，35.3 分在 100 比特下幸存，不过在 15.0 比特下相邻记录无法被区分。就向新仓库的泛化而言，Verified 的 12 个仓库至多只能支付 7.7 比特的筛选代价，除非对单个仓库可能损失多少加以限制；在 SWE-bench Multilingual（41 个仓库）上，每个 25 分及以上的模型增益都可就新仓库获得认证，覆盖 91 对中的 11 对，且全部是针对最弱模型的。在一项针对 72 个 ALFWorld 场景的预注册研究中，提升 22 至 32 分的配置在全部六次运行中均获认证并在封存场景上成立，而接近 10 分的增益未能获得认证，导致预注册设定的"9 次运行中 7 次"目标未能达成；探索性分析表明，将同样的 72 个任务分散到更多场景上，可把被认证的比例从 0 提高到约 70%。作者发布了该核算工具、代码与数据。

---

## 371. Sum-Rate of Two-Terminal Source Coding with Doubly Symmetric Binary Sources and Equal Hamming Distortion

**arXiv ID:** 2612.36420 | [PDF](https://arxiv.org/pdf/2612.36420v1)

**作者:** Jun Chen `[一作]` (McMaster University), Yinfei Xu `[通讯]` (Southeast University)

**关键词:** `Information Theory` `Compression` `Optimization`

本文研究了在无记忆双对称二元信源、等值汉明失真约束下双端信源编码的最小和速率问题。作者通过在两种Berger-Tung编码构造之间进行时间分割推导出一个上界：一种是二元对称信道（BSC）构造，其中两个编码器均采用带独立噪声的二元对称试验信道；另一种是单编码器构造，即仅由一个编码器对其信源进行描述，而译码器利用该单一描述完成两路重建。对于下界，作者将Wagner-Anantharam和速率不等式特化到一个单参数族的远程信源上，从而在固定远程信源参数、参考测度参数及固定支撑斜率的条件下，将对所有局部试验信道和重建函数的优化化简为两个标量最大化问题。作者给出了上下界相等的充要条件，其中每个条件分别对应一种可达的构造。BSC条件确定了在每一个固定交叉概率0 < p < 1/2时所有充分小失真下的工作和速率，以及当p ≥ 1/3时所有失真下的工作和速率。单编码器条件确定了p < (9 − √33)/12且失真充分接近1/2时的工作和速率。当两个条件均不满足时，作者证明了所述上下界之间存在严格间隙，而该区域内的工作和速率仍是一个开放问题。

---

## 372. Swivel: Learning Rotation-Aware Video Motion Control from Real-World Videos

**arXiv ID:** 2612.36404 | [PDF](https://arxiv.org/pdf/2612.36404v1)

**作者:** Ziyu Chen `[一作]` (Netflix), Ning Yu `[通讯]` (Netflix)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Diffusion model` `Video`

该论文关注训练视频生成模型以遵循显式旋转指令这一难题，此类训练需要逐帧的六自由度（6-DoF）监督信号，而真实世界影像无法提供，因而已有工作转而依赖仿真数据或机器人数据，从而为通用运动编辑带来了域偏移问题。作者提出了 Swivel 框架，仅利用真实世界视频即可学习 6-DoF 视频运动控制：该方法借助三维基础模型自动提出片段中的刚性部件并度量其 6-DoF 运动，无需人工标注，从而将普通影像有效转化为大规模、配有 6-DoF 轨迹的片段语料库。随后，作者在该语料库上训练视频扩散模型，以屏幕空间中的旋转立方体作为条件信号，同时支持图像到视频生成以及基于修补（inpainting）的视频编辑。作者报告称，与已有运动控制方法相比，Swivel 对 6-DoF 运动信号的遵循更为紧密，在 720p 分辨率下生成的视频质量高于基线方法，且人工评估显示对 Swivel 的偏好明显高于基线方法。

---

## 373. Benchmark accuracy conceals visual and textual vulnerabilities in vision-language models for pathology

**arXiv ID:** 2612.36374 | [PDF](https://arxiv.org/pdf/2612.36374v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Adversarial Attack` `Safty and Privacy` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

视觉-语言模型正日益被视为病理学诊断辅助的潜在工具，然而临床落地要求模型的回答必须可靠地植根于图像证据，而不仅仅是给出正确答案。为此，作者提出了一个病理学基准，从准确性、视觉抗干扰性和文本抗干扰性三个维度对视觉-语言模型进行评估，涵盖六项任务、共9,600个原始及扰动评测实例，以区分答案正确性与抗干扰能力。在对横跨四大类别（闭源通用模型、开源通用模型、病理学专用模型和通用医学模型）的16个模型进行测试后，他们发现：模型在缺少图像的情况下仍能给出正确答案，易受相互冲突的文本影响，且在图像或正确选项缺失时调整回答的表现并不一致；值得注意的是，病理学专用模型的视觉与文本抗干扰性总体表现低于通用模型，而准确性相近的模型却表现出不同的脆弱性。提示策略带来了依任务而异的收益，但没有任何单一策略能在所有评测任务中一致地提升性能。作者据此得出结论：无论是高基准准确率还是病理学专用化本身，都不足以证明模型已具备诊断辅助的可用性；他们将该基准定位为在病理学临床验证之前进行模型选择与针对性改进的依据。

---

## 374. DualLog: Dual View Log Envelope Features for Multimodal EEG-EMG Classification

**arXiv ID:** 2612.36401 | [PDF](https://arxiv.org/pdf/2612.36401v1)

**作者:** Jun-Young Kim `[一作]` (Korea University), Byung-Kwan Ko `[通讯]` (Korea University)

**关键词:** `Artificial Intelligence` `Classification` `Recognition` `Multimodality` `Biomedical Data` `Time Series`

本文针对手写字符识别这一难题，探索了结合脑电（EEG）与肌电（EMG）记录的方法，并指出除空间与频谱关系之外，活动强度随时间的变化可能提供互补信息。作者提出了DualLog这一特征提取方法，它通过基于已流逝时间和活动进程的两个视角来刻画幅值随时间的变化。研究者采集了21名受试者自主书写26个字母时的同步EEG与EMG信号，并在被试内（participant-specific）分类协议下对识别性能进行了评估，比较了成对包络银行（pair envelope bank）、经适配的多变量功率频率（MPF）特征、DualLog以及MPF+DualLog四种方案。结果显示，仅使用EEG时DualLog取得了最高的平均准确率；而在EEG-EMG联合条件下，其性能与MPF接近；在每个模态内将MPF与DualLog特征相结合，则获得了最高的EEG-EMG平均准确率69.93%。这些发现支持了融合时间、幅值、空间与频谱信息对于多模态手写识别具有价值。

---

## 375. Does GPT-6.3 Astra End the Era of Task-Specific Models in Medical Imaging? An Empirical Study Across Multiple Tasks and Datasets

**arXiv ID:** 2612.36356 | [PDF](https://arxiv.org/pdf/2612.36356v1)

**作者:** Bangwei Guo `[一作]` (Rutgers University), Dimitris Metaxas `[通讯]` (Rutgers University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

医学影像分析传统上依赖于针对单一任务构建的专用模型，而GPT-6.3 Astra等通用多模态大语言模型的出现，促使人们思考任务专用模型是否仍有必要。为此，作者开展了一项大规模实证研究，涵盖19个公开数据集和一个私有临床队列，在多模态问答、放射报告生成、图像分类和分割四类任务上将GPT-6.3 Astra与41个医学基线模型进行了对比。在未经任何任务专用微调的情况下，Astra在全部四类任务中均展现出显著能力，优于多个医学多模态大模型，并可与之类专用模型相媲美；最令人意外的是，它能够直接生成解剖轮廓，在若干大型器官上接近最佳专用模型，甚至超过多个专用分割模型，且该能力可延伸至此前未公开的临床数据。然而，专用模型在分类和细粒度分割任务上仍保持相当优势。上述结果表明，通用多模态大模型正开始突破医学影像分析中长期存在的障碍，且无需显式的任务专用训练，为医学人工智能的发展开辟了新的可能。

---

## 376. Chip Design by Conversation: A 125 mm^2 NPU Array from RTL to Layout

**arXiv ID:** 2612.36377 | [PDF](https://arxiv.org/pdf/2612.36377v1)

**作者:** Shaohua Dong `[一作]` `[通讯]`, Shaohua Dong

**关键词:** `Hardware Architecture` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本工作报告了一项芯片实现：一位没有芯片设计背景的人员完全通过与大语言模型（Anthropic Claude Opus 5.5）对话，仅使用开源工具便生成了一个 Transformer NPU。该模型编写并验证了 RTL，并借助 Yosys 和 OpenROAD 驱动了 GEMM 阵列从 RTL 到 GDSII 的四层次层级化实现，在 125 mm² 的 ASAP7 裸片上以一个 tile 的 128 份拷贝构成了拥有 262,144 个 MAC 的阵列。最终版图在慢速角和典型角下满足 700 MHz 的建立时间要求，在快速角下满足保持时间要求，且在提取寄生参数后顶层的转换时间、电容、扇出和布线器 DRC 违例均为零。作者强调，最困难的部分并非生成设计，而是完成收敛：在时序收敛之后，顶层仍残留 553 个最大转换时间违例，经过连续多轮修复，该数目依次降至 347、286（其中 271 个在上一轮并未违例），最终通过仅对实测违例单元插入缓冲器的增量式多轮迭代降至 7 个，再降至 0。该成果属于在标称角下实现收敛，而非达到流片就绪状态；在统一的片上变异降额条件下，顶层保持时间约有 0.4% 失败。论文描述了使 LLM 编写的流程代码得以在数小时、每轮数百 GB 的规模下安全运行的各项护栏措施，列出了流片前仍需完成的检查项，并公开了代码与 GDS。

---

## 377. KU-GAD: Rethinking Semi-Supervised Graph Anomaly Detection with Known-Unlabeled Discrimination

**arXiv ID:** 2612.36355 | [PDF](https://arxiv.org/pdf/2612.36355v1)

**作者:** Ziyao Lin `[一作]` (Huazhong University of Science and Technology), Kun He `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Machine Learning` `Anomaly Detection` `Representation Learning` `Graph Neural Network` `Transformer` `Graph` `Benchmark`

在半监督图异常检测中，仅有一小部分经过验证的正常节点可用，且缺乏异常标签，现有方法通常通过正常性建模或代理信号间接推断异常信息，而无标签群体能否为异常排序提供直接监督仍是一个开放问题。本文从群体视角重新审视该设定，并证明在固定表示和代表性正常采样的条件下，已知的无标签判别得分（known-unlabeled discrimination score）能够保持异常与正常之间的似然比排序。基于这一理论洞见，作者提出了KU-GAD框架，该框架通过构建正常校准的多跳图响应，从多尺度图表示中估计异常排序得分，以捕捉跨传播尺度的异常证据，随后采用跳序列Transformer自适应地聚合这些响应，生成由已知-无标签目标优化的异常得分。在七个图异常检测基准上的大量实验验证了KU-GAD的有效性，进一步的分析也证实了图上下文、校准以及正常参考质量的重要性。

---

## 378. Raiden: Multi-Modal Data Collection and Digital-Twin Policy Evaluation for Bimanual YAMs

**arXiv ID:** 2612.36361 | [PDF](https://arxiv.org/pdf/2612.36361v1)

**作者:** TRI Raiden Team `[一作]` (Toyota Research Institute), Sergey Zakharov `[通讯]` (Toyota Research Institute)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `World Model` `Supervised Fine-Tuning` `Multimodality` `Image` `Video` `Text` `Benchmark`

本文提出了 Raiden，一个面向双臂 YAM 机械臂的开源工具包，它降低了机器人学习中演示数据采集与策略评估两方面的工程投入：在数据采集端处理相机标定、多模态感知与遥操作，在评估端提供策略服务、受控初始条件、评分以及统计上严谨的对比。与之对应的 Raiden-Sim 在站点数字孪生体上运行同一套流程，从而无需实体硬件即可完成演示采集与策略自动评估；作者发布了已针对其真实站点完成调校的孪生体，以及包含九项双臂任务的基准测试，每项任务配有 200 条遥操作演示。作者在分布内与分布外共九项任务上评估了两种视觉-语言-动作模型、两种世界-动作模型以及一种智能体式视觉-语言模型系统，共计 3,150 次真实机器人试验，并在相同初始条件下于仿真中重复执行。在不经任何仿真微调或联合训练的情况下，孪生体与真实评估高度一致：分布内初始条件下每任务平均 Pearson 相关系数 r 为 0.82，分布外为 0.86；对所有任务汇总后，孪生体对五种策略的排序与真实评估完全一致，表明 Raiden-Sim 可在真实机器人测试之前识别出有前景的策略。除评估之外，仿真孪生体还能让运行缓慢的智能体系统为快速策略生成训练数据：用智能体成功的仿真试验对 VLA 进行微调后，其真实机器人成功率从 13% 提升至 30%，同时运行速度比该智能体快 9 倍。

---

## 379. Sound Follows Contact: Streaming Audio-Visual Generation with Contact-Aware State Grounding

**arXiv ID:** 2612.36346 | [PDF](https://arxiv.org/pdf/2612.36346v1)

**作者:** Zhenghao Zhang `[一作]` (Alibaba Cloud Computing), Long Qin `[通讯]` (Alibaba Cloud Computing)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Transformer` `Diffusion model` `Video` `Audio` `Multimodality` `Sequential` `Benchmark`

本文研究了流式音视频生成的难题：声音事件必须与其视觉成因保持对齐，尤其在刚体场景中，声音时序严格受物理接触支配。作者识别出一种他们称之为"接触相位漂移"的失效模式——在自回归式分块滚动生成过程中，细微的运动误差不断累积，导致音频事件出现延迟、缺失或虚假，且在长时程下其接触时序的退化速度快于感知质量的退化。为应对这一问题，他们提出了Tora-live，一个状态锚定的框架，通过引入紧凑的接触感知混合状态（融合主导物体的运动学与显式接触相位变量）来增强少步分块因果生成器。该状态通过轻量级的状态传播、接触相位构建以及基于生成视频的闭环校正实现在线维护，并经由当前状态调制与短期状态历史注意力机制同时对音频与视觉两种模态进行条件约束。一个以接触为核心的滚动优化目标进一步促使生成的音频起始点对齐于预设的接触时刻，同时抑制漏检与虚假响应。作者还构建了ContactBench基准，包含面向接触的对齐评价指标以评估该设定。实验表明，Tora-live在接触时序、音视频对齐和长时程鲁棒性方面均优于强流式基线，同时保持了具有竞争力的感知质量，且性能增益随滚动长度的增加而持续提升。

---

## 380. Stealthy Control: Semi-autonomous Motion Navigation for Rigid-body Networks on $SE(3)$

**arXiv ID:** 2612.36339 | [PDF](https://arxiv.org/pdf/2612.36339v1)

**作者:** Reiji Terunuma `[一作]` (Institute of Science Tokyo), Fabrizio Dabbene `[通讯]` (Cnr-Istituto di Elettronica e di Ingegneria dell'Informazione e delle Telecomunicazioni)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Ordinary Differential Equation`

本文针对多机器人系统中人机交互问题，提出了一种名为"隐蔽控制"（stealthy control）的半自主控制框架，其动机在于完全自主方法在动态、非结构化环境中存在局限。在该框架中，由人类操作者引导一组机器人的平均位姿，而各机器人则自主协调自身的个体运动以维持该平均位姿不变，从而将人类的导航意图与单个机器人的轨迹有效解耦。作者采用Karcher均值作为平均姿态，并通过要求Karcher均值相对于自主输入保持不变，推导出特殊正交群SO(3)上实现隐蔽控制的条件；随后将该旋转框架与平移运动相结合，把隐蔽控制推广至特殊欧氏群SE(3)上的刚体运动，从而在统一表述中同时涵盖平移与旋转。作者通过两项人在回路仿真验证了所提方法的有效性，分别将导航与覆盖控制相结合以及将导航与避障相结合。

---

## 381. Does One Prompt Represent a Physical Scenario? Physics Evaluation through Prompt Sets

**arXiv ID:** 2612.36424 | [PDF](https://arxiv.org/pdf/2612.36424v1)

**作者:** Jun Dai `[一作]` `[通讯]` (University of Rochester), Jun Dai (University of Rochester)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark` `Physics Related`

本文研究了现有视频生成基准中对物理场景的单条提示词表述是否能带来对物理理解的可靠评估，结果表明并非如此。作者利用大语言模型在保持语义和物理内容不变的前提下改写基准提示词，随后在固定随机种子的条件下，于 VideoPhy-2 和 PhyGenBench 上评估五个视频生成模型，发现仅改写提示词就使 35.5% 和 35.7% 的样本的物理得分发生变化，使 13.3% 的样本的官方通过判定发生翻转，并改变了每个基准上 5 个模型中 4 个模型的名次排序。为解决这种不稳定性，作者提出了"提示词集评估"方法，即在一组经过验证的等价提示词上对每个场景进行评分，并报告平均分及其变异程度；他们表明，每个场景使用五条提示词可显著提升得分与排名的稳定性，且所得排名与人类判断更为一致——在对三个模型的盲测比较中，人类评分者的排序与提示词集给出的排序一致，而原始单条提示词所排出的第一名恰恰是人类评分者排在最后的模型。这种敏感性并非源于随机噪声，因为在完全可重复的评估器下依然存在；对得分存在差异的视频对进行的盲测人类研究进一步显示，评分者很少与评估器的偏好一致，且认为约一半的视频对同样合理，这表明用作评估器的视觉语言模型可能对与物理无关的视频差异作出反应。作者据此得出结论：物理理解应当在描述所构成的分布上进行评估，而非依赖单条提示词。

---

## 382. SortinoStreet: Evaluating Persistent LLM Traders Against the Tape

**arXiv ID:** 2612.36412 | [PDF](https://arxiv.org/pdf/2612.36412v1)

**作者:** Quanfeng Lu `[一作]` (The University of Hong Kong), Ping Luo `[通讯]` (The University of Hong Kong)

**关键词:** `Computation and Language` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Text` `Time Series` `Finance Related`

本文研究了大型语言模型智能体能否在贴近现实的多日约束条件下实现持续盈利交易，并指出当前基准测试依赖简化的市场假设，且可能被对市场结果的先验知识所污染。作者提出了SortinoStreet——一个统一环境，支持股票、ETF和期权交易，并提供券商对接的模拟交易与本地回测两种模式；同时提出了DayWeave——一个参考框架，通过智能体维护的记忆与技能来组织每日交易流程，同时保留模型在研究、记忆和执行方面的自主性。为排除对市场结果的潜在先验知识，作者对领先的专有模型和开放权重模型进行了严格评估，仅使用模型发布之后的市场时段。在模拟交易和回测两种模式下的综合评估表明，部分LLM智能体能够实现盈利交易，但要实现持续盈利仍然十分困难。围绕风险敞口、跨轮次一致性和决策间隔展开的行为分析，为自主交易智能体的设计提供了洞见。

---

## 383. Grasp2Use: Human-Guided Grasp Scoring for Reinforcement Learning in Functional Tool Manipulation

**arXiv ID:** 2612.36388 | [PDF](https://arxiv.org/pdf/2612.36388v1)

**作者:** Zhangcong She `[一作]` (Shenzhen Yimu Technology Co., Ltd.), Pengcheng Zhou `[通讯]` (Shenzhen Yimu Technology Co., Ltd.)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

灵巧工具的抓取本质上具有任务依赖性：同一工具在不同任务中需要不同的抓取方式，而几何上合理的抓取仍可能妨碍功能使用或在扰动下变得不稳定。现有的灵巧手强化学习策略缺乏功能使用层面的监督，往往无法学到与任务相适应的抓取方式，而人类则是通过示范者的抓取来学习新工具的使用。受此启发，Grasp2Use 将人类引导的抓取评分器与强化学习相结合，以获取面向特定任务的功能性抓取。该评分网络离线训练，通过几何距离项奖励与人类参考抓取一致的接触，并通过学习得到的残差项惩罚不匹配的接触；训练完成后评分器被冻结，作为即插即用的奖励模块用于强化学习。该冻结评分器在 OakInk 数据集的 33 个类别上，可零样本迁移至 MANO、Sharpa 和 Wuji 三种手部模型。在六种铰接工具上，相比无评分基线，它在扰动条件下将五周期驱动成功率从 41.9% 提升至 72.5%。不同的人类参考抓取还能直接引导所学到的抓取方式，在物体初始位姿相同的条件下，单个 Sharpa 策略的切换准确率达到 91.4%。总体而言，Grasp2Use 将人类接触先验转化为可扩展、可迁移的奖励，为通用灵巧工具操作提供了一条切实可行的路径。

---

## 384. Toxicity in Open Source: Does It Hit Gaming Projects Differently?

**arXiv ID:** 2612.36539 | [PDF](https://arxiv.org/pdf/2612.36539v1)

**作者:** Marvellous Chukwukelu `[一作]`, Nimmi Weeraddana `[通讯]`

**关键词:** `Software Engineering` `Classification` `Text`

本文研究了开源游戏项目与非游戏项目在毒性言论（toxicity）方面是否存在差异，考察了其发生比例、针对对象、潜伏期以及对开发者留存的影响。通过分析600个基于GitHub的项目（300个游戏类、300个非游戏类）的议题（issue）和拉取请求（pull request）评论，作者发现游戏项目中出现毒性的比例（51.7%）高于非游戏项目（29.7%）；项目层面的生存分析显示，在中、高拉取请求频率水平下，游戏项目的潜伏期显著更短。在开发者留存方面，游戏项目中直接暴露于毒性言论的开发者在短期内累计流失率略高于相匹配的未暴露对照组，但该差距随时间推移而缩小； Cox比例风险模型分析进一步表明，流失风险因项目领域、开发者任期，以及首条毒性评论是出现在议题中还是出现在被针对开发者本人发起的拉取请求中而存在显著差异——在游戏项目中，那些在自己发起的讨论帖中首次收到毒性评论的新手开发者，其估计流失风险比相匹配的未暴露对照者高出66%。基于上述发现，作者开发了TOXIGUARD，一款用于GitHub的Chrome浏览器扩展，可在评论发布前提醒用户注意其中可能存在的毒性语言并建议替代表述。

---

## 385. How Are Agent Skills Licensed? Prevalence, Consistency, Evolution, and Conflicts

**arXiv ID:** 2612.36540 | [PDF](https://arxiv.org/pdf/2612.36540v1)

**作者:** Wenbo Guo `[一作]` (Nanyang Technological University), Yang Liu `[通讯]` (Nanyang Technological University)

**关键词:** `Software Engineering` `Safty and Privacy` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text`

大语言模型智能体通过智能体技能（agent skills）获得新能力——这些技能是包含指令、脚本和参考文件的目录，在运行时被加载——尽管公共市场现已分发超过一百万个此类技能，但与传统软件包生态系统不同，它们缺乏经过验证的许可元数据、打包的许可证文件以及兼容性检查，此前也没有任何工作度量过这些技能实际上是如何授权的。本文首次对技能许可进行了大规模测量：作者在九个月内从 ClawHub 注册表、SkillsMP 聚合器以及 23 家供应商处收集了 118 万个唯一技能，分析了其中约 94.2 万个，并构建了名为 LicLocator 的工具，该工具可读取技能声明其许可的六个可能位置，在 2,000 个人工标注的技能上达到 99.75% 的准确率。研究发现，85.7% 的技能完全未声明任何许可，而在声明了许可的技能中，有 22% 仅将许可放置在安装程序实际读取的字段之外。ClawHub 依据其自身政策对整个平台统一施加 MIT-0 标签，这与 87.7% 明确指定许可的作者所声明的许可相矛盾。在 SkillsMP 上未授权的技能中，每五个就有两个本可以从其源仓库继承许可；在具有多个版本的技能中，每 17 个就有 1 个在不同版本间变更其许可。在安装量最高的 1,000 个已授权技能中，有 7.3% 的技能对因许可不兼容而无法在闭源商业服务中共同使用。作者为技能作者、市场平台、智能体运行时和规范维护者提出了建议；在该报告发布后，SkillsMP 修改了其索引流程，以便在技能未声明许可时显示其仓库的许可证。

---

## 386. Event-Guided Preference Optimization for Laboratory Video Generation

**arXiv ID:** 2612.36521 | [PDF](https://arxiv.org/pdf/2612.36521v1)

**作者:** Ruofei Bai `[一作]` (Peking University), He Sun `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Vision Language Model` `Diffusion model` `Video` `Multimodality` `Benchmark`

视频驱动的实验室自动化规模化面临瓶颈：采集多样化实验室视频的成本高昂，现有数据集覆盖范围有限；而通用视频生成器则存在领域不匹配以及物理与时序上的不一致问题，这在实验室操作场景中尤为致命，因为细微的错误就可能导致操作流程失败并危及安全。为应对上述挑战，作者提出了VIAL——一种面向实验室视频生成的事件引导偏好优化框架，该框架以真实视频作为偏好样本，并通过对真实视频进行潜在空间重加噪与去噪所得到的重建结果作为非偏好样本，从而构建偏好对。随后，利用视觉-语言模型对每个偏好对进行比较，识别其中的错误事件并在时间和空间上对其进行定位，这些时空标注进一步引导事件引导的直接偏好优化（DPO）损失，使训练聚焦于被识别出的错误区域。以Wan2.2-TI2V-5B作为骨干网络，VIAL在视频质量与一致性方面均有提升，在VBench、VideoAlign和VideoScore2的九项指标中有七项取得最佳成绩。此外，在用于评估实验室视频流程正确性的基准LabInstruct的Level 1（L1）任务上，VIAL的完成度得分与总体得分分别为22.15和18.86，分别比最强基线高出1.82分和0.78分。

---

## 387. HingeTrace: Learning Transferable 3D Motion Guidance for Articulated Object Manipulation

**arXiv ID:** 2612.36514 | [PDF](https://arxiv.org/pdf/2612.36514v1)

**作者:** Yihang Zhang `[一作]` (Zhejiang University), Tao Jin `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Data Synthesis` `Knowledge Distillation` `Vision Language Model` `Image` `Text` `Point Cloud` `Multimodality`

本文提出了HingeTrace，一个用于铰接物体操作的分层框架，它利用三维部件关键点轨迹作为运动引导，将预训练视觉-语言模型中的视觉语义知识迁移到机器人操作中。其高层预测器融合RGB观测、语言指令、初始关键点和点云几何信息，预测目标铰接部件在三维空间中应如何运动，从而为下游执行策略提供空间引导。为了将运动预测扩展到视觉上更为简单的仿真环境之外，作者开发了HingeForge，这是一个真实到仿真（Real-to-Sim）的数据构建流程，它将真实场景照片与可控的铰接资产相配对，在无需机器人动作标注的情况下生成视觉上多样化的观测和精确的三维运动标签；预测器在仿真数据和这类真实场景合成数据上联合训练。实验结果表明，三维轨迹监督相比直接的二维预测能够提升图像平面上的预测精度，而点云输入进一步增强了对真实照片场景的三维预测能力。在涉及新背景和新资产外观的零样本测试中，HingeTrace优于通用视觉-语言模型基线；在RLBench闭环操作实验中，其预测的轨迹使ACT的成功率从28.80%提升至43.47%，证明了学习得到的三维物体运动引导对机器人执行的价值。

---

## 388. SAX: Advancing Video Diffusion Models for Sequential Action Execution

**arXiv ID:** 2612.36432 | [PDF](https://arxiv.org/pdf/2612.36432v1)

**作者:** Haoyu Wang `[一作]` (Peking University), Shiliang Zhang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Transformer` `Vision Language Model` `Diffusion model` `Video` `Text` `Multimodality` `Sequential`

现有视频扩散模型在处理复杂的多动作序列提示时表现不佳，常常出现严重的动作遗漏或状态冻结现象。作者将这一瓶颈归因于两个根本性缺陷：语义纠缠，即外观与运动概念在文本嵌入空间中高度交织；以及时序注意力泄漏，即交叉注意力在时间维度上的全局性使模型在整个视频生成过程中偏向于视觉上最显著的动作词元。为解决这些问题，本文提出了SAX——一种新颖的扩散Transformer框架，旨在协同生成外观与动态动作。SAX引入了双流注意力机制，显式地将动态动作交互与静态外观生成解耦，并提出了层自适应动作编排器，通过整合共享的全局时序表与动作序数表，为每一层动态生成时序-动作对齐图。此外，为克服时序-动作对齐优化中的隐式收敛困难，本文采用视觉-语言模型作为时序语义监督器，通过分布蒸馏将其时序-动作定位先验注入对齐图的学习过程。在动作生成与预测任务上的大量实验表明，SAX在各项核心指标上均显著优于现有模型。

---

## 389. UAMCoord: Spatiotemporal Reinforcement Learning for On-Demand Network-Level eVTOL Service Scheduling

**arXiv ID:** 2612.36439 | [PDF](https://arxiv.org/pdf/2612.36439v1)

**作者:** Aoyu Pang `[一作]` (The Chinese University of Hong Kong), Man-On Pun `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Time Series` `Sequential`

本文研究了按需城市空中交通中在随机需求条件下，如何协调规模有限的电动垂直起降（eVTOL）机队以同时服务相互竞争的起讫点（OD）服务这一难题：每一次调度都必须既服务当前乘客，又要确定飞行器在完成航程相关飞行、周转与充电作业后于何时何地恢复可用，从而将即时服务与未来网络容量耦合在一起。作者将网络级eVTOL调度建模为一个带约束的跨时隙服务调度问题，并提出了UAMCoord——一个结构感知的时空强化学习框架。该框架构建了对齐OD的异质需求、垂直起降场与机队状态表示，采用选择性状态空间建模来刻画需求动态与飞行器的延迟恢复过程，并通过动作掩码将学习得到的服务优先级转化为可行的调度决策。在包含三个和五个垂直起降场的网络、面向多种时空需求模式的实验中，UAMCoord实现了完整的服务覆盖，并与具有代表性的基于规则和基于学习的方法相比持续降低了乘客延误，支持了显式建模服务激活的时空效应可实现有效的网络级eVTOL协调这一论断。

---

## 390. Anticipating When and Where Gaze Will Shift

**arXiv ID:** 2612.36444 | [PDF](https://arxiv.org/pdf/2612.36444v1)

**作者:** Dinithi Dissanayake `[一作]` (National University of Singapore), Suranga Nanayakkara `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Representation Learning` `Video` `Time Series` `Sequential` `Benchmark`

本文关注如何预测用户视线将在何时、向何处转移——这一能力可使可穿戴系统提供主动辅助、推断用户意图并高效分配感知资源。作者指出，现有的第一人称（egocentric）视线预测器往往只能预测当前注视点附近的区域，因而遗漏了大量注意力转移事件；为此，他们在三个第一人称数据集上建立了基准，其中注意力转移以世界参考系下的视线来定义，并经人工标注验证，且在留出的会话上进行评估。他们提出了 LookAhead——一个受人类注意力机制启发的模块化模型，它利用眼-头协同动态与空间注意力竞争机制来预测视线何时转移，并结合运动线索、过去注视点的世界锚定记忆以及通过以注视为中心的球面表示所获取的视觉上下文来预测视线将落于何处。LookAhead 在预测转移起始方面达到 0.70–0.80 的 AUROC，与在该任务上重新训练的最强视线预测器相比，落点误差降低了 7.4–8.0 度；端到端而言，在每分钟 5 次虚警的条件下，它能提前 0.3–0.8 秒预判 24%–30% 的视线转移，虚警率为随机虚警率的 1.8–2.5 倍。作者公开了注意力转移标注与代码，为未来的注意力转移预测研究奠定基础。

---

## 391. Behavior-Aligned Causal Transformer for Real-Time Neural Population Decoding

**arXiv ID:** 2612.36515 | [PDF](https://arxiv.org/pdf/2612.36515v1)

**作者:** Xianheng Wang `[一作]` `[通讯]` (University of Bath), Xianheng Wang (University of Bath)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Time Series` `Biomedical Data` `Benchmark`

行为对齐的潜在动力学模型在神经群体解码中已展现出良好前景，但其循环架构可能限制长程时间依赖的建模，而现有的基于Transformer的替代方案通常缺乏显式的准备期初始状态编码。为同时克服这两方面局限，行为对齐因果Transformer（BACT）将因果Transformer与显式的准备期初始状态编码相结合，从而把长程时间建模与准备期建模的优势融为一体，并在联合训练目标中进一步引入因果一阶速度差分惩罚项，以使预测速度与真实速度变化相一致，用于手部速度解码。在三个神经潜变量基准数据集（MC_Maze、MC_RTT和Area2_Bump）上，BACT在多数设置下均优于具有代表性的神经群体解码模型；尤其在包含显式准备阶段的MC_Maze数据集上，它取得了最佳解码性能，在5毫秒和20毫秒时间分辨率下速度R²分别达到91.06%和92.11%，RMSE分别为101.95和94.70。因果注意力分析、仅使用准备期的解码以及潜在流形分析为理解BACT的时间建模机制与所学表征提供了洞见，消融实验则验证了其关键组件的有效性。推理延迟测量进一步支持了BACT用于实时脑机接口应用的计算可行性。

---

## 392. Decision Robustness under Imperfect Evidence in Neuro-Symbolic Clinical Systems

**arXiv ID:** 2612.36429 | [PDF](https://arxiv.org/pdf/2612.36429v1)

**作者:** Zenan Huang `[一作]` (Beihang University), Jun Zhao `[通讯]` (JD Health International Inc.)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Anomaly Detection` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Electronic Health Records` `Benchmark`

本文研究了神经符号临床系统在不完备证据条件下的决策鲁棒性问题——此类系统将临床规则应用于由语言模型抽取的观察结果——并指出这类系统需要在证据不完整或相互矛盾时暂缓给出结论，同时在证据增强时保留有充分依据的结论。作者提出了MedRust，一个经过形式化验证的Rust框架，既能检查单个证据状态，也能检查决策如何响应证据的指定变化。对八种癌症类型的审计发现证据处理与规则实现中存在22个不同缺陷；值得注意的是，在1,102个历史临床状态上，各被评估引擎在全部3,306个组件输出上完全一致，但对历史记录的重新回放却未能暴露这22个缺陷中的任何一个。在对乳腺癌和前列腺癌记录进行重复语言模型抽取的分析中，确定性结果与不确定性结果之间的转换次数分别是不同精确编码之间变化次数的23倍和26倍。利用通过六类证据变化从历史状态构造的3,555个配对输入，已部署的规则在移除核心证据的521项测试中全部通过，但在其余3,034项测试中有35.6%失败，而处于严格模式的MedRust通过了全部3,555项测试。在包含22个生产环境缺陷和16个合成变异的基准测试中，Verus检测出全部38个，而随机测试与变形模糊测试在五个随机种子下各自仅检测出22个生产环境缺陷中的18个，这表明跨相关证据状态检查决策能够暴露历史记录一致性所掩盖的失效。

---

## 393. TempoPlan: Programmatic Task Planning with Online Scene Adaptation for Laboratory Robotics

**arXiv ID:** 2612.36513 | [PDF](https://arxiv.org/pdf/2612.36513v1)

**作者:** Zhe Liu `[一作]` (East China University of Science and Technology), Dongzhan Zhou `[通讯]` (Shanghai AI Laboratory)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Computational Efficiency` `Optimization` `Large Language Model` `Agentic AI` `Image` `Multimodality` `Benchmark`

生物医学实验室中的机器人操作需要在平台规定的时限内完成任务，同时应对物体与设备布局的变化；虽然基于示教训练的策略通常需要任务专用轨迹和微调来扩展适用范围，但编码智能体提供了一种替代方案，即可将可复用的机器人模块组合成可执行程序，不过迭代式程序合成与重复的测试时推理会带来可观的推理开销。TempoPlan 是一个程序化任务规划框架，融合了布局自适应、时限约束执行与成本感知的模型分配，它采用共享的模块接口，将 RGB-D 感知、运动控制和评估与任务特定及模拟器特定的实现解耦，并借助平台专用适配器实现跨异构仿真环境的兼容性。在开发阶段，由高能力编码智能体依据仿真反馈合成并优化任务程序，并采用"首次成功冻结"机制，在首个通过原生任务评估器与视觉检查、无未解决的动作错误且在原任务时限内完成的回合处固定该程序及其配置；在留出集评估阶段，由低成本智能体执行已冻结的程序，通过选择受支持的模块并从当前观测中确定动作目标与参数，其决策遵循成功优先策略，即优先选择可比的已验证成功案例，并利用失败案例识别需要额外检查的风险。在 LabUtopia、AutoBio 和 Pipette 三个平台的 11 项操作任务上的评估表明，TempoPlan 在使用 GPT-6-luna（high）时取得 50.8% 的宏平均成功率，使用 DeepSeek4.1-Flash（high）时达到 72.0%。

---

## 394. FlowMoG: Fine-Scale Likelihood Calibration of Normalizing Flows for Unified Industrial Anomaly Detection

**arXiv ID:** 2612.36502 | [PDF](https://arxiv.org/pdf/2612.36502v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning` `Anomaly Detection` `Classification` `Segmentation` `Flow-based Model` `Mixture of Experts` `Image` `Benchmark`

FlowMoG 针对统一工业异常检测这一难题展开研究——即要求单一模型在多种产品类别中同时区分缺陷与正常变化，而其中尺寸极小的缺陷仅占据特征图中极少数位置，尤为困难。该方法在 HGAD 的基础上引入了紧凑的残差耦合网络、图像级缩减的似然惩罚项，以及对局部负对数似然的产品条件化秩校准，并结合分层高斯混合建模与对似然派生异常分数的细粒度校准；在推理阶段，模型估计产品身份并跨特征分辨率整合校准后的证据。在 BTAD 基准上、五个随机种子的设置下，FlowMoG 取得了 96.73% 的图像级 AUROC、97.73% 的像素级 AUROC 和 88.45% 的 AUPRO，同时其可训练的流与先验参数比 HGAD 少 65%。与在验证图像上使用合成缺陷的 HGAD（HGAD-Syn）相比，宏观图像级 AUROC 提升了 2.10 个百分点（配对 95% 置信区间：1.14–3.06），其中产品 02 的提升幅度最大，图像级 AUROC 从 85.31% 升至 91.94%，AUPRO 从 65.20% 升至 77.69%。然而，两个模型之间的相对优势对评分规则较为敏感：在不重新训练的情况下互换评分规则表明，在采用校准评分时 FlowMoG 领先 HGAD-Syn 3.62 个百分点，而在采用似然熵评分时则落后 2.81 个百分点，交互对比差值达 6.43 个百分点。空间分辨率同样影响显著——将输入分辨率从 1024 像素降至 256 像素会使 AUPRO 下降 19.78 个百分点，而耦合容量的变化对图像级 AUROC 的影响相对较小。此外，在 VisA 数据集上，FlowMoG 的一种改进配置并未超越 HGAD-Syn，这表明所观察到的增益并不具备普适的可迁移性，而在所评估的 BTAD 设置中，评分规则的选择与空间采样方式是关键因素。

---

## 395. SAGER: Fine-Grained and Dynamic GPU Scheduling for SLM-Agent Serving

**arXiv ID:** 2612.36498 | [PDF](https://arxiv.org/pdf/2612.36498v1)

**作者:** Hyejung Hwang `[一作]` (Yonsei University), Kwanghyun Park `[通讯]` (Yonsei University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

小型语言模型（SLM）智能体通过一系列语言模型调用来执行复杂任务，而这些调用的计算需求在执行过程中不断演变——从轻量级规划转向长上下文推理——导致GPU需求动态变化，这使得静态资源分配日益低效。现有服务系统无法响应此类运行时变化，从而造成资源失衡、等待时间过长以及响应性能下降。为解决这一问题，本文提出了SAGER，一个细粒度的GPU资源调度框架，它通过联合决定调用放置与GPU分区分配，为共享GPU的SLM智能体服务协调请求调度与GPU资源供给，从而持续使服务能力与不断变化的工作负载需求相匹配，以减少资源竞争并提升响应性能。该系统基于Kubernetes并使用NVIDIA多实例GPU（MIG）技术实现，并采用最先进的SLM和智能体工作负载进行了评估。评估结果表明，SAGER在动态工作负载下能够持续满足延迟目标，单次调用延迟最高降低44.9倍，优于静态和粗粒度的基线方案。

---

## 396. BridgeSQL: Bridging the Synthesis-Execution Gap in Text-to-SQL with Execution-Grounded Data Curation

**arXiv ID:** 2612.36467 | [PDF](https://arxiv.org/pdf/2612.36467v1)

**作者:** Yin Zhu `[一作]` (Alibaba Group), Bin Yang `[通讯]` (Alibaba Group)

**关键词:** `Computation and Language` `Data Synthesis` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Tabular` `Benchmark`

从零开始的数据合成在训练Text-to-SQL模型时存在"合成—执行鸿沟"（Synthesis-Execution Gap）：现有流水线能够生成结构丰富的模式（schema）和候选查询，却往往缺乏信息量足够充分的已填充数据库，从而限制了基于执行的数据筛选与训练。为解决这一问题，作者提出了BridgeSQL——一个与流水线无关、以执行结果为依据的数据筛选框架，被设计为从零合成流水线的下游阶段。BridgeSQL引入了两项核心机制：代码驱动的数据库填充（Code-Driven Database Population），通过大模型生成的代码将空模式转化为真实、大规模的数据库；以及基于执行的同行评审（Execution-Grounded Peer Review），利用多模型在执行结果上的一致性来筛选候选查询并构建训练目标。由此得到的精选数据集可同时支持监督微调（SFT）和基于可验证奖励的强化学习。在使用相同SFT配置的7B模型上，BridgeSQL-48k在七个跨领域基准上取得了60.1%的平均执行准确率，超过了SynSQL-2.5M所达到的58.2%；进一步采用基于GRPO的强化学习可验证奖励（RLVR），性能提升至61.7%。

---

## 397. FreeDIA: Search-Free Pretraining for DIA De Novo Peptide Sequencing

**arXiv ID:** 2612.36468 | [PDF](https://arxiv.org/pdf/2612.36468v1)

**作者:** Seungheun Baek `[一作]` (Korea University), Jaewoo Kang `[通讯]` (Korea University)

**关键词:** `Machine Learning` `Representation Learning` `Drug Discovery` `Sequential` `Biomedical Data`

从数据非依赖性采集（DIA）质谱中进行从头肽段测序的难点在于，同一谱图中混合了来自多个共隔离前体以及背景信号的峰。现有的DIA从头测序方法通常依赖由数据库鉴定肽段所提供的搜索依赖型监督，这限制了利用未鉴定DIA数据进行表征学习的能力。为解决这一问题，本文提出了FreeDIA，一种无需搜索的预训练框架，它从与序列无关的色谱监督中学习前体—碎片归属关系。FreeDIA并非将基于规则的归属划分作为硬性过滤器使用，而是将其作为监督信号，同时保留完整的观测谱图，联合学习去噪与解卷积，并将前体特异的碎片证据迁移至肽段解码。在两个数据集上、于未见肽段评估和样本留出评估两种设定下，FreeDIA均取得了面向未见肽段序列的最先进泛化性能。进一步分析表明，所学到的归属关系捕捉到了超越二元划分的、具有前体特异性和梯度等级的谱图证据；消融实验则证实了预训练与重排序的互补作用，共同凸显了无需搜索的谱图预训练是一种有效策略，可在预训练阶段无需肽段鉴定即可充分利用DIA数据。

---

## 398. Alignment-Keyed Replay: Retrieving by Execution Phase to Specialize Vision-Language-Action Models

**arXiv ID:** 2612.36454 | [PDF](https://arxiv.org/pdf/2612.36454v1)

**作者:** Mateo Andrés Valcárcel Ríos `[一作]` (University of Girona), Jason Scott `[通讯]`

**关键词:** `Robotics` `Retrieval` `Domain Adaptation` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Contrastive Learning` `Image` `Video` `Multimodality` `Sequential`

当机器人通过回放过往经验来专门化预训练的视觉-语言-动作（VLA）策略时，现有方法依据冻结视觉嵌入之间的余弦相似度来检索已存储样本，这可能会把外观相似但处于不同执行阶段的帧混为一谈——例如接近物体与远离物体的画面。为解决这一问题，作者提出相位感知回放（phase-aware replay），该方法仅修改检索键：引入一个因果时序编码器，将一小段过去视觉嵌入的窗口映射为时序键，并在成功轨迹上以自监督的视频对齐目标进行训练；检索时按视觉相似度与时序键相似度的加权和对候选样本排序，而策略本身、适配目标、回放容量和推理流程均保持不变。作者在外观与布局发生变化的10个留出LIBERO-Long和LIBERO-Spatial任务上对OpenVLA进行适配，并将相位感知回放与七种基线进行对比，其中包括匹配的余弦检索以及由已用时间或池化帧历史构造的键。他们发现，在余弦相似度最近的五个邻居中有34%来自不兼容的执行阶段；相位感知回放使相位兼容邻居的比例提高了16个百分点，并在仅有12个目标示教时，将宏平均目标域成功率相对匹配的余弦回放提升了6.4个百分点（配对95%置信区间为[2.3, 10.5]），代价是先验域成功率下降了0.9个百分点。这些结果表明，当外观相似的帧在任务的多个阶段反复出现时，按执行阶段而非外观进行检索有助于低数据量下的专门化。

---

## 399. lit-acquisition: An Open Multi-source Multilingual Biomedical Literature Acquisition System and Multi-Truth Coverage Study

**arXiv ID:** 2612.36477 | [PDF](https://arxiv.org/pdf/2612.36477v1)

**作者:** Zhengshuai Yang `[一作]` (Hunan Agricultural University), Guihu Zhao `[通讯]` (Central South University)

**关键词:** `Information Retrieval` `Retrieval` `Data-Centric Learning` `Large Language Model` `Text` `Biomedical Data` `Benchmark`

本文针对临床遗传学中的变异分类难题（如ACMG/AMP标准）——该难题要求汇集分散于各出版商数据库、预印本平台、区域性档案库以及非英语期刊中的证据——提出了lit-acquisition，一个开源检索流水线，将18个以上的数据源统一置于单一检索接口之后，并融合了基于大语言模型的跨语言查询翻译、语言感知路由、引文图谱遍历以及开放获取感知的全文检索功能。作者在43个临床变异上，针对三个互补的真值集对该系统进行了评估：一个包含822篇论文的启发式参考集、一个由10个系统汇总而成的包含1,135篇论文的扩展集，以及覆盖36个变异的3,275条ClinVar提交者引文。在100条候选预算下，结合嵌套消融实验与Holm校正检验，该流水线在冻结集上将仅用PubMed时的召回率从0.269提升至0.467（提升0.198，95%置信区间[+0.123, +0.269]，p_Holm=0.0002），在汇总扩展集上从0.262提升至0.447（提升0.184，p_Holm=0.0003），其提升主要源于多源联合检索。跨语言路由成功召回38篇德语/法语论文中的34篇，而PubMed、PubTator 3.0、LitVar 2.0及所有基线系统最多仅召回1篇。然而，去混杂分析与独立验证揭示了若干重要的边界条件：在标题启发式集上，词法排序优于该流水线（Recall@20为0.218对0.152，p_Holm=9.9e-4）；在ClinVar真值集上，MedCPT表现最佳（0.0232对0.0127，p_Holm=0.042）；经变异归一化的LitVar 2.0（0.097）显著优于该多语言流水线（0.021，p_Holm=1.5e-4），原因在于六种语言的引入造成了稀释效应，不过将英语源联合检索与LitVar 2.0组合后，ClinVar召回率提升至0.149（提升0.053，p_Holm=2.1e-7）。LLM相关性门控实现了96.7%的通过率，而基于重排序器的引文门控则消除了精确率的稀释（p_Holm<1e-4）。作者公开了该工具包、原始文献列表及分析脚本。

---

## 400. SFFS: Sparse FlashAttention with FP8 Softmax

**arXiv ID:** 2612.36450 | [PDF](https://arxiv.org/pdf/2612.36450v1)

**作者:** Hui Dong `[一作]` (Huawei Technologies Co., Ltd.), Hui Wang `[通讯]` (Huawei Technologies Co., Ltd.)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

更快速的矩阵乘法硬件使 softmax 指数运算日益成为长上下文注意力中的瓶颈：从 NVIDIA H100 到 B200，每个流多处理器每周期的 BF16 矩阵峰值吞吐翻了一倍，而指数运算吞吐保持不变，Blackwell Ultra 与 Rubin 架构正是通过提升指数吞吐来应对这一趋势。作者提出了一个互补的问题：哪些注意力分数实际上根本需要进行指数计算？他们提出了 SFFS（采用 FP8 softmax 的稀疏 FlashAttention），当未归一化 softmax 矩阵 P 中的条目其分数低于相对于该行运行最大值的某个截断阈值时，将其置零，并使用 FP8 输入与输出计算剩余的指数，同时利用同一阈值判定来识别在 P 与价值矩阵 V 相乘过程中可整体跳过的分块。在针对三个 Qwen 模型和三个多项选择基准的数值仿真中，相对于 FP16 softmax 参考实现，平均准确率仅下降 0.72 个百分点；在 RULER 的 Common Words Extraction 任务上、序列长度为 32K 时，Qwen3-4B 恢复了 98.7% 的目标词，而参考实现为 99.3%。在另一项长度为 32K 的预填充分析中，SFFS 能够跳过 92.6% 的分数指数运算和 40.2% 的可跳过 PV 分块，在准确率仅有轻微下降的情况下实现了显著的计算节省。

---

## 401. State-Readout Decoupling for Latent World Models

**arXiv ID:** 2612.36436 | [PDF](https://arxiv.org/pdf/2612.36436v1)

**作者:** Xianxin Lai `[一作]` (University of Hong Kong), Jiayu Chen `[通讯]` (University of Hong Kong)

**关键词:** `Artificial Intelligence` `Representation Learning` `Computational Efficiency` `Optimization` `Recurrent Neural Network` `World Model` `Image` `Sequential`

无需重建的隐空间世界模型通过递归地将每个预测隐变量输入单步转移模型来构建多步轨迹，其预测误差会被直接反馈到后续动力学中，因为同一隐变量既充当预测读出又作为下一步转移的输入。为解决这一问题，状态-读出解耦（SRD）围绕规划视野长度的循环隐状态序列重构推演过程：从该序列中读出未来隐变量，但不再将其复用为后续转移的输入，从而将原生的预测对象由递归构造的隐变量预测链转变为视野级隐状态轨迹。该方法通过一个与之匹配的隐状态推演预测器实现：由GRU在整个动作视野上推进隐状态序列，同时由一个共享读出模块在视野对齐监督下将每个隐状态映射为面向规划器的隐变量预测。在LeWM与PLDM两种骨干网络上、四项视觉目标到达任务中，SRD在八种骨干-任务组合中的七种取得了更高的平均成功率，同时预测器参数减少53–58%，平均评估时间减少44%。在长视野压力测试中，SRD相对于自回归推演的成功率优势从8个百分点扩大到32个百分点，并在最长视野下将开环误差降低17.2%、评估时间减少86.8%。

---

## 402. Designing Accessible Oversight of Household Robots with Blind and Low-Vision People

**arXiv ID:** 2612.36538 | [PDF](https://arxiv.org/pdf/2612.36538v1)

**作者:** Mina Huh `[一作]` (University of California, Berkeley), Amy Pavel `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Multimodality`

机器人正日益进入家庭，有望为残障人士降低家务劳动的障碍并减轻所有人的负担，但随着机器人自主执行任务，用户需要监督其进展与结果，并知道何时介入。视力正常的用户可以通过视觉察觉错误、低效行为和环境变化，而盲人和低视力（BLV）用户无法依赖视觉线索来识别问题或验证结果。为了解非视觉机器人监督的现有策略与挑战，作者开展了一项观察研究，由10位BLV参与者监督两个机器人平台执行多步骤家务任务；参与者运用声音、触觉和视觉辅助解读工具来追踪机器人动作并评估结果，但这些方式往往含糊不清且耗费精力，导致错误被忽略和理解偏差。随后，作者与11位BLV参与者及6位可访问性与多模态沟通领域的专家共同举办了协同设计工作坊，参与者提出机器人行为应具有可预测性、应主动暂停以供用户验证，并应采用线索与意义映射清晰、可随语境自适应调整的多模态沟通方式。综合两项研究，本文刻画了非视觉机器人监督所面临的挑战，并推导出实现可访问机器人监督的设计准则。

---

## 403. Ambiguity Is Not Difficulty: Benchmarking Ambiguous Natural-Language-to-LTL Translation

**arXiv ID:** 2612.36541 | [PDF](https://arxiv.org/pdf/2612.36541v1)

**作者:** Lawrence Liu `[一作]` (University of California, Berkeley), Zhiyu Ni `[通讯]` (University of California, Berkeley)

**关键词:** `Computation and Language` `Classification` `Recognition` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文针对自然语言到LTL（线性时序逻辑）翻译系统的一个问题展开研究：当一条英文需求存在多种有效的形式化规约时，系统会悄然选定其中一种解释，而通常的补救办法——采样多个翻译结果并标记不一致——会将真正的歧义与单纯的翻译困难混为一谈。对五个模型生成的9,150条采样翻译的分析表明，基于自一致性的标记方法会将42.9%的"困难但清晰"的需求误判为存在歧义，这一比例与真正困难的歧义需求（48.1%）几乎相当，同时又漏掉了74.7%的"简单歧义"需求，说明基于不一致性的检测手段并不可靠，无法区分这两类情形。为便于系统性评估，作者构建了一个基准数据集，包含97条存在歧义的需求及经评审投票确定的294种解读，每种解读均配有一个经Spot验证的无歧义改写，从而使歧义识别的评分与翻译准确率的评分相互分离。对六个模型的评估显示，尽管它们能较好地翻译清晰改写（85.8%–98.6%），但没有一个模型能在超过30.3%的情况下列出某条歧义需求的所有有效解读，且有四个模型在不足35%的运行中能够识别出各解读之间存在分歧的情形；不过，在领域不重叠的数据上对三个开源模型系列进行微调后，该识别率从不足3%提升至88.3%–89.3%。作者还提出了一种澄清式交互流程，通过就具体的系统运行轨迹（而非公式）向用户提问来消除歧义，并公开发布了数据集与代码。

---

## 404. RAPM: Retrieval-Augmented Pragmatic Mapper for Speech-to-Speech Translation

**arXiv ID:** 2612.36535 | [PDF](https://arxiv.org/pdf/2612.36535v1)

**作者:** Xiaoyang Luo `[一作]` (Beijing Language and Culture University), Jinsong Zhang `[通讯]` (Beijing Language and Culture University)

**关键词:** `Sound` `Retrieval` `Representation Learning` `Retrieval-Augmented Generation` `Audio`

本文提出了RAPM（检索增强语用映射器），这是一个为Interspeech 2026 TOPI挑战赛开发的非参数系统，旨在考察从数据存储中检索跨语言样例能否比参数化模型更有效地引导语音到语音翻译（S2ST）的韵律映射。最佳配置在一个103维的语用显著性子空间中检索近邻，在盲测集上取得0.8331的余弦相似度（10次运行中波动为±0.002），低于MLP基线的0.8574。本文报告了两项经统计验证的发现：第一，在完整的1024维HuBERT空间中进行检索会因说话人身份对未见说话人的干扰而显著退化（p < 0.05），而将查询投影到一个精心筛选的子空间可缓解这一影响；第二，当仅使用约3,000对样本训练时，参数化融合组件带来的增益微乎其微（+0.0004 ± 0.002），揭示了混合架构在此规模下存在数据效率瓶颈。

---

## 405. Exact Universality of Symmetric Ternary Boolean Rules on Cubic Graphs

**arXiv ID:** 2612.36516 | [PDF](https://arxiv.org/pdf/2612.36516v1)

**作者:** Roberto Casadei `[一作]` (University of Bologna), Luciano Margara `[通讯]` (University of Milano-Bicocca)

**关键词:** `Discrete Mathematics` `Graph`

本文依据在简单连通三次图上精确实现有限确定性动力系统的能力，对全部十六种三输入对称布尔规则进行了分类，其中精确通用性要求：对每一个 m，存在一个与目标系统无关地选定的单一图，使得所有状态数不超过 m 的系统都作为不变子系统嵌入其中，且目标系统的每一次转移对应一次网络更新。作者证明，一个规则是精确通用的当且仅当其以权重索引的真值表至少发生两次取值变化；在通用规则中，他们识别出三个不同的空间复杂度层级：恰好有六个发生两次变化的规则达到最优空间阶 Θ((log m)²)，这也是无限制布尔映射所必然要求的下界；而其余两个通用规则——异或（XOR）和同或（XNOR）——则需要 Ω(m^{3/2}/log m) 个顶点，作者为它们构造了一个规模为 O(m²/log m) 个顶点的公共宿主图。非线性构造依赖于相容的脉冲历史与可编程时钟；对于"恰好两次变化"的情形，他们使用了有限证书来验证局部更新恒等式，相关验证程序已随本文一同提供。本工作延续了作者在其配套论文中建立的"恰好一次变化"定理。

---

## 406. SREORG: Refinement-Aware Program Specification Reorganization

**arXiv ID:** 2612.36505 | [PDF](https://arxiv.org/pdf/2612.36505v1)

**作者:** Yuxi Ling `[一作]` (National University of Singapore), Jin Song Dong `[通讯]` (National University of Singapore)

**关键词:** `Software Engineering` `AI Code Assistant` `Optimization` `Large Language Model` `Text` `Benchmark`

形式化验证正日益被用作大语言模型辅助代码生成流程中的正确性判定工具，但其可靠性取决于底层形式规约的质量，而大语言模型生成的规约往往存在冗余、不一致、不完整以及结构混乱等问题，从而将瓶颈从规约生成转移到了规约验证与组织上。为解决这一问题，作者提出了SREORG——一个基于格论的、具备精化感知能力的框架，用于重组霍恩式（Hoare-style）规约。该框架将规约视为按精化关系排序的逻辑对象，构建规约序，消除语义冗余的规约，并识别可复用的机会，即单个实现或证明可同时满足多个相关规约；此外，当存在预期的领域结构时，预期精化关系与恢复出的精化关系之间的差异可用于标记潜在的规约缺陷。在来自三个公开基准的32,407条Verus和Dafny规约上的评估表明，SREORG识别出约15%的冗余规约和961个规约序；在一项代码生成任务中，基于精化引导的复用实现了平均20.94%的任务复用率。

---

## 407. OPAL: Opponent-Aware Planning with Beliefs over Hidden Preferences for LLM Agents under Incomplete Information

**arXiv ID:** 2612.36504 | [PDF](https://arxiv.org/pdf/2612.36504v1)

**作者:** Li Yunfan `[一作]` (University of Chinese Academy of Sciences), Huawei Shen `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

大语言模型智能体正日益被用于多步决策，但现有大多数规划框架都假设信息是完全的——参与者诚实可信、与决策相关的信息完全公开——而这一假设在谈判、拍卖和策略性对话等真实的不完全信息情境中会失效，在这些情境中对手的收益相关属性被隐藏，公开行为还可能被蓄意误导。作者表明，传统方法在此类环境中性能急剧下降，ReAct 的性能损失超过 20%，而直接向大语言模型询问对手的隐藏状态会得到不准确、过度自信且随证据累积而不稳定的估计；此外，即便获得了准确的信念，将其作为提示文本提供通常会使智能体在决策时坍缩为最可能的类型，从而丢弃残余的不确定性。为解决这两个问题，本文提出了对手感知规划方法（OPAL）：它仅从大语言模型引出相邻取值之间的相对比较而非绝对概率，并在显式的有界更新下加以聚合以产生稳定的信念，随后将该信念转化为一个紧凑的可能类型集合，并通过候选动作在该集合上的最坏情形表现来评估每个动作，从而将不确定性转化为稳健决策，而非押注于单一状态。在多种不完全信息环境中，OPAL 在标准设定和策略性误导设定下均显著优于最强基线，大量对照实验与消融分析证实了信念估计与规划设计两部分各自的贡献。

---

## 408. Entropy Signatures of Adversarial Suffixes for Indirect Prompt Injection in Tool-Using LLM Agents

**arXiv ID:** 2612.36512 | [PDF](https://arxiv.org/pdf/2612.36512v1)

**作者:** Mohammed Alshaalan `[一作]` (University College London), Miguel R. D. Rodrigues `[通讯]` (University College London)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

工具使用型大语言模型智能体易受间接提示注入攻击，即隐藏在工具观测结果中的对抗性指令可操纵智能体行为。本文研究了预测熵能否作为一种行动前筛查信号，用以补充基于困惑度的检测方法，特别针对那些流畅的、基于优化的对抗性后缀——它们能绕过标准困惑度过滤器，同时成功诱导攻击者指定的工具调用。作者在三个模型（Llama-3.1-8B、Qwen3-4B 和 Ministral-3-8B）上，针对五种攻击生成方法评估了 CPD Online，这是一种此前被用于直接用户提示的熵变点监测器。在流畅的 AdvPrompter 攻击下，在留出集上加入 CPD Online 与均值困惑度及窗口化困惑度筛查相结合后，在相同的 5% 良性训练样本假阳性约束下，Llama3.1 和 Ministral3 的召回率分别提升了 21 和 30 个百分点（相对于大量良性流量）。对于在 1,208 条良性输出上评估的检测器盲测 TAP 攻击，CPD Online 在 Llama3.1、Qwen3 和 Ministral3 上分别取得 0.99、0.92 和 0.97 的 AUROC，并在 Llama3.1 上超过所有被评估的窗口化困惑度配置。在通过了所有被评估困惑度阈值的 IterInject 攻击中，CPD Online 在 Qwen3 上检出 90%，在 Ministral3 上检出 75%。作者指出，当后缀包含局部低概率词元时，困惑度过滤器仍然有效，而 CPD Online 更适合检测那些流畅的后缀，其异常表现为持续的预测熵偏移。然而，形式与长度匹配的对照实验以及似然自适应攻击揭示了一个根本性边界：这些统计监测器检测的是攻击引起的分布偏移，而非恶意意图本身，因此 CPD Online 只是针对优化后缀的一种筛查手段，而非通用的注入防御。在同一工具集的测试中，CPD 相比仅使用困惑度并未带来显著的召回率提升。

---

## 409. Counterfactual Sparse Matching for Shift-Robust Retrieval in Camera Networks

**arXiv ID:** 2612.36485 | [PDF](https://arxiv.org/pdf/2612.36485v1)

**作者:** Guangyuan Dong `[一作]`, Han Sai `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Anomaly Detection` `Computational Efficiency` `Domain Adaptation` `Representation Learning` `Contrastive Learning` `Image` `Video` `Biomedical Data`

本文研究了摄像机网络中抗偏移检索这一难题：视觉感知流水线中的重排序器往往会在共享同一场景但仅某一关系不同的图像之间产生混淆，或将光照、相机或传感器的变化误判为事件的变化，其根源在于稠密相似度会对所有嵌入坐标求和，而环境所占的坐标维度多于事件。作者提出CoMPASS，一种利用成对干预进行训练的重排序器，其训练数据为"环境孪生"与"事件孪生"——前者由同步摄像机采集并经图像编辑验证，在保持事件不变的同时改变环境，后者则相反。该方法融合了面向环境偏移鲁棒性的两个孪生目标、可使打分器可缓存并进一步扩展鲁棒性的原型路由稀疏支撑，以及带延迟决策的干预式间隔，从而将分数转化为以约束规划形式表述的告警决策。在交通与多视角摄像机网络上的评估中，测试集包含留出的彩色与热成像相机、其他站点、真实恶劣天气以及百万帧级图库，CoMPASS在环境发生偏移时提升最为显著：在验证集上确定阈值后，其将偏移相机上的误报率从22.3%降至13.5%，在Jetson Orin NX上借助8 KB缓存实现每次查询46毫秒的运行速度。该方法无需修改即可迁移至宫颈细胞学任务，其中染色与光学条件分别对应于天气与传感器，证明了其跨数据集的迁移能力。

---

## 410. Dual-PAG: Bidirectional Perturbed-Attention Guidance for Residue-Free Video Editing

**arXiv ID:** 2612.36471 | [PDF](https://arxiv.org/pdf/2612.36471v1)

**作者:** Jeongseon Oh `[一作]` (Sogang University), Suk-Ju Kang `[通讯]` (Sogang University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Transformer` `Vision Language Model` `Diffusion model` `Video` `Text` `Multimodality`

文本驱动的视频编辑旨在修改语义内容的同时保留源视频的运动与时序一致性，但现有的无反演（inversion-free）基于速度的编辑方法在进行大幅度的物体级变换时，往往会残留源视频的痕迹。为解决这一问题，本文提出了Dual-PAG，一种双向扰动注意力引导（Perturbed Attention Guidance）框架，它通过空间局部化的校正来抑制源端的结构痕迹，同时强化目标端的几何特征。作者还提出了视频物体替换评估指标（VORA），这是一种基于视觉语言模型（VLM）的度量方法，用于评估物体替换质量并衡量源视频残留情况。在五种无反演编辑方法上的实验表明，该方法在物体替换准确率上取得了一致的提升，平均FiVE-Acc提高了13.66个百分点；同时，平均VORA无残留得分从11.72提升至14.84，且在全部五种方法上均有增益，说明其在降低源视频残留的同时提升了替换准确率。

---

## 411. ExecDroid: A State-Aware Compilation and Execution Framework for Efficient Mobile Automation

**arXiv ID:** 2612.36465 | [PDF](https://arxiv.org/pdf/2612.36465v1)

**作者:** Jianning Zhang `[一作]` (Sun Yat-sen University), Xu Chen `[通讯]` (Sun Yat-sen University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Multimodality` `Text` `Image` `Benchmark`

近年来，多模态大语言模型（MLLM）的进展使移动端GUI智能体能够自主完成复杂任务，但现有智能体大多遵循基于ReAct的范式，反复调用MLLM进行感知、推理与动作生成，导致显著的延迟和token消耗。记忆增强方法虽可复用交互轨迹，但仍需逐步进行MLLM推理；而可复用的基于流程的方法虽降低了推理开销，却往往执行灵活性有限或需要额外模型参与。为克服这些局限，作者提出ExecDroid——一种端云协同框架，将交互轨迹编译为可复用的智能体执行程序（AEP），其中编码了可执行的GUI逻辑，包含结构化控制流、参数与状态约束，从而无需反复在线MLLM推理即可实现状态感知的端侧闭环执行，并以执行反馈驱动失败纠正与AEP重编译，实现持续演化。在AndroidWorld上的实验表明其任务成功率具有竞争力：与基于ReAct的DroidRun相比，AEP复用使延迟降低超过83%、token消耗降低超过99%；此外，ExecDroid在使用2B模型进行AEP检索与实例化时仍保持81.3%的成功率。

---

## 412. Length Bounds and Constructions of Repeated-Root Constacyclic MDS Symbol-Pair Codes

**arXiv ID:** 2612.36445 | [PDF](https://arxiv.org/pdf/2612.36445v1)

**作者:** Lin Zhao `[一作]` `[通讯]`, Lin Zhao

**关键词:** `Information Theory`

在编码理论中，确定具有给定最小距离的码的最大可能长度是一个基本问题。本文研究了有限域 F_q（其中 q = p^m，p 为奇素数）上的重根常循环 MDS 符号对码，重点讨论维数至少为三且最小符号对距离至少为五的码。作者证明，除特征为三的域上长度为九的码这一例外情形外，码长必为 pℓ 的形式，且满足 gcd(p, ℓ) = 1。作者通过分别处理 p = 3 和 p ≥ 5 两种情形，建立了码长的距离相关上界。作者还构造了最小符号对距离至少为八的无穷多族 MDS 符号对码。所构造的若干族码达到了相应的上界，并取得了比现有构造更长的长度或更大的距离，具体实例进一步表明其余某些界是紧的。

---

## 413. Global Optimization for Welfare Maximization in Games

**arXiv ID:** 2612.36433 | [PDF](https://arxiv.org/pdf/2612.36433v1)

**作者:** Rui Zheng `[一作]` (Singapore University of Technology and Design), Antonios Varvitsiotis `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了多智能体系统中实现福利最大化的均衡选择问题：在有限正则形博弈中，纳什均衡之间以及多项式博弈中的局部纳什均衡之间，其社会福利可能相差悬殊，而分散式学习动态可能收敛到福利任意低的均衡。作者证明，这两类均衡选择问题均可表述为带有基本闭半代数（BCSA）约束的多项式优化问题，并据此运用矩/平方和（SOS）层级方法，得到一系列半定规划（SDP），其最优值给出收敛至最优福利的上界。作者进一步识别出博弈的两个子类，在这两个子类中SOS层级在首个可行松弛阶即收敛，这意味着仅需一次SDP求解即可获得最优福利。实验结果表明，与分散式基线方法相比，该框架能够一致地返回福利最大化的均衡，并且在所提出的子类中具有更好的可扩展性。

---

## 414. Community-Grounded Memory: Cold-Start Personalization for LLM Assistants from User Attributes

**arXiv ID:** 2612.36431 | [PDF](https://arxiv.org/pdf/2612.36431v1)

**作者:** Miri Liu `[一作]` (University of Illinois Urbana-Champaign), Huilin Lu `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Recommendation System` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了对话助手的冷启动个性化问题——大多数用户缺乏可供参考的交互历史。作者提出了社区锚定记忆（Community-Grounded Memory, CGM）方法：通过借助一个已经表达过相关观点的独立社区，从首次接触时可观察到的用户属性出发预测新用户的观点，并将该预测结果以简短自然语言记忆的形式注入，使助手从第一轮交互起就能定制回复。由于观点来源与助手本身相解耦，该方法可跨不同助手和语料库迁移，并且作者提供了一种无需标注的启发式方法，可提前标记先验预期能够发挥作用的情形。在基于某生产环境电商助手真实首轮提问的离线评估中，盲测的大模型评审团在93%的情况下更偏好CGM生成的冷启动回复，相对于无记忆基线以及一个较强的仅属性基线均以显著优势胜出，而这一切仅增加了数百个token的上下文，并在群体隐私下限的保护下运行。

---

## 415. Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation

**arXiv ID:** 2612.36522 | [PDF](https://arxiv.org/pdf/2612.36522v1)

**作者:** Linhao Zhong `[一作]` (Zhejiang University), Chunhua Shen `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Knowledge Distillation` `Computational Efficiency` `Optimization` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文针对多教师同策略蒸馏（MOPD）缺乏统一学术基准这一问题展开研究——该任务旨在将多个领域专用的教师模型整合为单一学生模型；作者指出，现有的同策略蒸馏（OPD）研究大多集中于单教师场景，而少数涉及MOPD的工作在教师模型、数据配比与训练协议上各不相同，导致结果难以比较。为填补这一空白，作者在六个领域、三种模型规模下对10种代表性方法进行了基准评测，涵盖标准OPD基线、将单教师OPD方法迁移至MOPD的方案以及专门的MOPD方法，评测覆盖14个基准测试与450个检查点评估，累计记录12,915.4个TPU小时。研究得出三个主要发现：其一，采用标准OPD目标的基础MOPD已接近教师集成参考性能，最终精度上的提升空间有限；其二，尽管最终得分相近，各方法在收敛速度、训练稳定性以及多教师计算开销方面存在显著差异；其三，单轮任务上近乎相同的性能表现掩盖了其在多轮智能体任务中的明显分化与严重性能退化。作者承诺公开全部代码、专用教师模型及评测流程，构建统一平台，以推动超越单教师场景的实用化MOPD研究。

---

## 416. The Price of Autonomy: Defining and Detecting Defects in the x402 Agent Payment Ecosystem

**arXiv ID:** 2612.36511 | [PDF](https://arxiv.org/pdf/2612.36511v1)

**作者:** Shijian Chen `[一作]` (The Hong Kong Polytechnic University), Jiachi Chen `[通讯]` (Zhejiang University)

**关键词:** `Software Engineering` `Anomaly Detection` `Safty and Privacy` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Graph` `Benchmark`

为了解决x402中代码层面风险认知不足的问题——x402是一种新兴的、面向大语言模型驱动智能体的支付协议，它通过HTTP 402响应将支付功能集成到标准HTTP交互中——本文开展了首个针对x402智能体支付缺陷的实证研究。作者从545个与x402相关的GitHub仓库和178,961个开发产物出发，识别出来自37个仓库的90个独特缺陷证据产物，并采用开放式卡片分类法将其划分为九个缺陷类别，揭示出支付绑定缺失、结算不一致等反复出现的问题。在这些类别的基础上，作者设计了检测工具PaySem，它将静态程序分析与大模型辅助的语义审查相结合：从x402实现中提取代码级事实，将其连接为支付流图，对图进行切片以暴露候选缺陷实例，并利用大模型智能体审查每个切片在支付路径连贯性和类别匹配方面的情况，再通过确定性检查确认最终可报告的发现。在构建的数据集上，PaySem在90个已知缺陷中确认了82个真正例，精确率达到96.5%，召回率为91.1%，F1分数为93.7%。在针对扩展的前300个仓库集合进行的大规模运行中，PaySem报告了85个新问题，其中77个已由作者人工验证；截至论文提交时，开发者已确认16份报告，并在11个项目中修复了相应代码。

---

## 417. Does Everyone Smile the Same? Measuring Speaker-Emotion Interactions in Talking Face Generation

**arXiv ID:** 2612.36501 | [PDF](https://arxiv.org/pdf/2612.36501v1)

**作者:** Hao Yang `[一作]` (Harbin Institute of Technology), Bing Qin `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Explainability and Interpretability` `Video` `Audio` `Multimodality` `Benchmark`

本文研究了说话人脸生成器是否能够再现说话人特有的情感表达模式（尤其是微笑），并提出了说话人-情感轮廓对齐（Speaker-Emotion Profile Alignment，SEPA）这一指标，用于衡量说话人在不同情感下面部运动的特征性偏离在新语句中的重现强度。SEPA被分解为相对幅度分量和方向对应分量两部分。作者在七个模型系列和4,416个基准视频上进行了评估，发现在MEAD和CREMA-D两个数据集上测试的六种配置，其表现均低于留出真实录音在两个数据集上的水平，表明当前的生成器无法匹配真实说话人情感表达模式的一致性。在一项针对40位CREMA-D说话人的受控比较中，将PC-Talk的表情强度分配给其对应的说话人，相比在同一组说话人之间随机置换相同强度，可使SEPA提升0.028（95%配对区间为0.004–0.058），而统一提高强度相比默认设置也能改善SEPA。这两种干预方式产生了方向相近的估计结果，尽管其可重复变异的量级不同，作者认为要区分这些效应，需要控制每位表情指令的接收对象。

---

## 418. Rank-Preserving Pruning and the Limits of Aggregate SLOs in Deadline-Constrained Multi-Evidence Retrieval

**arXiv ID:** 2612.36494 | [PDF](https://arxiv.org/pdf/2612.36494v1)

**作者:** Lin Huang `[一作]` (Chongqing University), Suihan Xiao `[通讯]` (Guoqi Zhimo (Chongqing) Technology Co., Ltd.)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Optimization` `Retrieval-Augmented Generation` `Text`

本文研究期限约束型多证据检索系统中的一种失效模式：某服务可以同时满足其延迟目标与拒绝率目标，却对剩余时间极少的请求无法交付任何完整证据，该问题在500毫秒客户端期限设定下展开研究。作者提出消除冗余候选传输，并对跨模型证据在两级排序中所提供的支持度加以界定，证明了两种操作均能保持输出顺序不变的条件。他们针对某一请求群组，推导出由聚合服务目标所隐含的及时交付的紧界，并引入一种期限感知控制器，用于检验被挤占的请求在本地服务预测下是否仍能完成，同时利用客户端回执对已完成的时间窗口进行审计。在对1,200个历史汽车领域问题进行成对HTTP回放时，剪枝在两项受控实验中分别使及时完整交付量提升了每秒8.25和8.53。在影响4%报价的受控延迟下，相对于剩余时间门限机制，该控制器将该群组的及时证据交付率从37.51%提升至95.36%，但后续对比发现，相较于采用自适应容量的更简单期限调度策略，并无显著的增量收益。一次两小时的运行进一步表明，相互对齐的监控窗口可能掩盖尾部违规，这些结果共同将排序保真度、准入损失以及聚合服务保障的局限性区分开来。

---

## 419. Are You an Agent? MAC-Layer Detection of LLM-Agent Traffic with O-RAN dApps

**arXiv ID:** 2612.36490 | [PDF](https://arxiv.org/pdf/2612.36490v1)

**作者:** Valerio Triolo `[一作]` (Scuola Superiore Sant'Anna), Luca Valcarenghi `[通讯]` (Scuola Superiore Sant'Anna)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Large Language Model` `Agentic AI` `Time Series` `Sequential`

大语言模型智能体在无线接入网中构成了一种新型流量来源，它自主地将模型调用与工具调用串联起来，各步骤之间无需人工干预；然而，加密客户端问候（Encrypted Client Hello）和基于HTTPS的DNS（DNS over HTTPS）等报文加密机制使gNB无法利用载荷或服务器名称进行分类。智能体流量的关键区分特征在于其推理循环——它会在毫秒级时间内对每一次响应作出反应，这种节奏在gNB内部的MAC PDU层面清晰可见，但在导出至O-RAN xApp的聚合KPI中则被抹去。为解决这一问题，作者在OpenAirInterface中实现了一个定制的E3服务模型，将每条MAC PDU以单条记录的形式流式传输至O-RAN dApp，并设计了一个dApp，实时地将每个用户设备的流量分类为智能体流量或非智能体流量。作者使用一个流量数据集对该系统进行评估，数据集中包含求解GAIA任务的真实智能体、人类聊天机器人会话以及安卓应用流量，并比较了四种分类器：使用人工设计流量统计特征的XGBoost和多层感知机，以及学习时序模式的卷积神经网络和Transformer。在30秒观测窗口和5%误报率的条件下，CNN取得了最高的检测率98.5%，且对背景流量最为鲁棒，即使在最高背景流量强度下仍能保持85.3%的检测率；而XGBoost对无线信道劣化最为鲁棒，检测率保持在87%以上；四种分类器在单个CPU核心上完成特征提取与推理的耗时均低于5毫秒，满足dApp的10毫秒实时性预算。

---

## 420. FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning

**arXiv ID:** 2612.36461 | [PDF](https://arxiv.org/pdf/2612.36461v1)

**作者:** Xiyuan Yang `[一作]` (University of Illinois Urbana-Champaign), Zhenyu Liao `[通讯]` (Independent researcher)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Chain-of-Thought` `Multimodality` `Benchmark`

开放式视觉语言模型（VLM）在LIBERO、LIBERO-Pro、RoboDojo和RoboLab-120等具身智能基准测试中作为机器人策略展现出了强大的性能与泛化能力，但由于每次决策平均要生成超过3200个推理token，其推理延迟过高，即便在GB300等高端硬件上，每个动作的延迟也超过4秒。为解决这一问题，作者提出了FlashRobo——一个使开放式VLM策略实现近实时推理与行动的通用框架，它由三个组成部分构成：用于高效推理的后训练方案、用于训练专用草稿模型以实现多token预测的方案，以及可扩展至双GPU的解码巨型内核（decode megakernel）。该后训练方案将每回合生成的token数降至基础策略的0.66倍，同时在四个基准测试和两种预算下平均将成功率提升了4.4个百分点。草稿模型将接受长度从3.2提高到4.06，而巨型内核使单个解码步骤耗时4.6毫秒，相比之下SGLang为8.2毫秒。这些组件共同将LIBERO中每次决策的思考时间从18.2秒缩短至1.3秒，使VLM策略能够以约1 Hz的频率运行，其中LIBERO上有一半的决策可在0.75秒内完成，同时完整保留思维链。作者公开了整套流程，可应用于任何开放式VLM。

---

## 421. VERA: Verified Evidence Retrieval and Alignment for RAG-based Vulnerability Detection

**arXiv ID:** 2612.36500 | [PDF](https://arxiv.org/pdf/2612.36500v1)

**作者:** Jingdong Zhang `[一作]` (Shandong Normal University), Chen Lyu `[通讯]` (Shandong Normal University)

**关键词:** `Software Engineering` `Classification` `Retrieval` `Anomaly Detection` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

大语言模型在自动化漏洞检测方面展现出潜力，但现有的检索增强生成（RAG）检测器在面向实际部署的场景中仍然不可靠，其根源在于证据错配而非上下文数量不足：现有流程通过词面重叠或通用代码相似度检索整个函数或粗粒度代码块，将决定漏洞的关键语句与无关逻辑混杂在一起。为解决这一问题，作者提出了VERA（Verified Evidence Retrieval and Alignment，经证据验证的检索与对齐），这是一个证据对齐的RAG框架：它从易受攻击代码、修复补丁和程序结构中抽取经路径验证的漏洞证据切片来构建知识库；使用以分类器为条件的软有用性标签训练检索器，以优化决策效用而非通用代码相似度；并通过划分不相交的数据角色和重新构建全新分类器，将检索器学习与分类器适配分离，从而减少确认偏差与共适应。在PrimeVul和外部SVEN数据集上，VERA分别取得0.8048和0.6946的最佳F1分数，比最强的非VERA基线高出5.24和4.68个F1点。在DiverseVul留出集上，VERA搭配Qwen-7B达到0.7059的F1，较无检索的适配方式提升8.34个F1点。在零样本RAG设置中，与Vul-RAG相比，VERA-Retriever将PrimeVul的精确率提高25.75个百分点，并将F1从0.4226提升至0.6590。消融实验证实，经证据验证的证据构建、有用性对齐的检索以及全新分类器重建各自带来互补增益。作者据此得出结论：面向漏洞检测的RAG应优先采用可验证、与决策相关的历史证据，而非更大但针对性更弱的上下文。

---

## 422. When Cognitive Behavioural Therapy Becomes Interaction: A Scoping Review of CBT-based interactive systems

**arXiv ID:** 2612.36533 | [PDF](https://arxiv.org/pdf/2612.36533v1)

**作者:** Dongyijie Primo Pan `[一作]` (Hong Kong University of Science and Technology), Mirjana Prpa `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Human-Computer Interaction` `Review/Survey Paper`

本范围综述考察了认知行为疗法（CBT）——一种帮助患者调整可能失真的思维、习应对技能以减轻症状并促进身心康复的治疗方法——如何通过交互式计算系统得以实现。作者基于2026年7月在六个数据库中检索到的人机交互、心理学与临床研究领域的234篇报告，梳理了最常用的CBT实践，并提出了五种交互配置，用以描述系统如何支持这些实践：引导式进阶、对话式反思、具身化演练、人类中介式桥梁以及情境化练习。该综述将CBT实践转化为由用户行为、系统响应与人类责任构成的结构化语言，并通过实例说明，对完整CBT疗程的评估可能无法厘清具体交互环节的独立贡献。作者最后展开讨论，旨在为人机交互领域研究者未来设计与评估基于CBT的交互系统提供指引。

---

## 423. Foveal Re-Encoding for Frozen Backbones

**arXiv ID:** 2612.36428 | [PDF](https://arxiv.org/pdf/2612.36428v1)

**作者:** Junghwan Park `[一作]` `[通讯]` (TelePIX), Junghwan Park (TelePIX)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Knowledge Distillation` `Representation Learning` `Computational Efficiency` `Transformer` `Image` `Benchmark`

本工作针对视觉基础模型仅编码单一全局低分辨率视图、难以低成本地考察精细细节这一局限，提出了中央凹重编码（foveal re-encoding，FoRE）方法，将其作为一种轻量级调制器，以点查询为条件，预测冻结的 DINOv3 骨干网络在对所查询框以原生分辨率重新编码时本应产生的特征。FoRE 作用于粗粒度特征图及全局视图中对应的区域，除图像引导上采样器所接收的信息外无需访问任何像素，其训练方式是针对骨干网络自身的重编码结果进行蒸馏，既不需要外部标签，也不需要更新骨干网络，每次查询仅需 2.8 毫秒，成本降低近六倍。在 25 个数据集、十多种读出方式和三个领域上的实验表明，除教师骨干网络本身外，所预测的特征几乎在所有情形下都是最强的特征来源，并且在上下文匹配（in-context matching）条件下以较大优势超越所有上采样基线，其中增益最大的情形正是单一宽视场编码使结构坍缩得最严重之处。值得注意的是，在逐图块读出任务上，所预测的特征甚至超过了它们据以蒸馏的重编码结果，作者将这一现象归因于方差缩减，并通过一条平均律对其进行了刻画，说明了这种改进何时出现、何时会发生反转。

---

## 424. CueDuet: Distilling What to Say and How to Speak for Paralinguistic-Aware Spoken Dialogue

**arXiv ID:** 2612.36528 | [PDF](https://arxiv.org/pdf/2612.36528v1)

**作者:** Yun Hong `[一作]` (Key Laboratory of Intelligent Information Processing, Institute of Computing Technology, Chinese Academy of Sciences), Yang Feng `[通讯]` (Key Laboratory of Intelligent Information Processing, Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Knowledge Distillation` `Generation` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Audio` `Multimodality` `Benchmark`

语音语言模型虽在语音交互方面取得进展，但在同时适配响应内容与语音表达以适应副语言线索方面仍存在困难；现有的教师引导式适配方法将通用响应能力与线索敏感性所需的局部调整混为一谈，而仅有恰当的措辞并不能保证合适的语音风格。针对这两类互补需求，本文提出CueDuet，一种双流同策略（on-policy）蒸馏框架，其中教师监督施加于学生模型自身生成的响应之上。在文本流中，单一教师从线索感知与线索无关两种视角对同一响应前缀进行评估，二者的预测差异用于确定应集中监督以实现副语言适配的位置。在语音流中，一个在富有表现力的文本-语音对上微调的语音教师以学生回复为条件，引导语音生成兼顾内容忠实度与恰当风格。评测涵盖情感敏感与年龄敏感对话，横跨三个基准测试和两种架构迥异的语音语言模型，并与离线蒸馏及标准同策略蒸馏基线进行对比。在两种骨干模型上，CueDuet均优于两类基线，在响应内容对线索的敏感性和语音表达方面均有提升，其中在基于线索的安全性方面增益尤为显著；文本损失分析进一步证实，CueDuet在整个训练过程中始终将监督集中于线索响应位置。

---

## 425. VoxelMem: video generation with 4D voxel control and memory

**arXiv ID:** 2612.36479 | [PDF](https://arxiv.org/pdf/2612.36479v1)

**作者:** Zhiyuan Zhang `[一作]` (City University of Hong Kong), Jing Liao `[通讯]` (City University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Knowledge Distillation` `Neural Radiance Field` `Video`

长视频生成存在可控性弱、空间漂移以及物体离开视野后重新进入时记忆丢失等问题。针对这些局限，本文提出了 VoxelMem 框架，该框架采用 4D 体素同时作为可控基元和记忆载体，其中每个体素存储与时间相关的几何、可见性、分割标识以及局部外观信息，从而实现从物体级布局到部件级运动的多粒度控制。为了保持长时程一致性，该框架将随体素运动传播的局部外观与依据未来体素覆盖范围检索的全局历史帧相结合，同时提供细粒度的空间对应关系和整体场景参考。该方法进一步通过将双向模型蒸馏为因果生成器而扩展到流式生成，并从合成渲染场景和真实世界视频中构建 4D 视频-体素训练数据，以支持多粒度控制与记忆学习。

---

## 426. Successful, but Lucky: Policy-Free Physical Health Checks and Repair for Robot Demonstrations

**arXiv ID:** 2612.36489 | [PDF](https://arxiv.org/pdf/2612.36489v1)

**作者:** Jie Zhang `[一作]` `[通讯]` (Changchun Institute of Optics, Fine Mechanics and Physics, Chinese Academy of Sciences), Jie Zhang (Changchun Institute of Optics, Fine Mechanics and Physics, Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Optimization` `Sequential`

本文研究的问题在于：模仿学习数据集通常只记录某次演示是否成功，而并未记录该成功对物体质量增大、摩擦减小等物理变化是否稳健——这类变化在操作任务中十分常见，并会在物理分布偏移下削弱下游策略。作者证明脆弱的成功普遍存在且有害，并提出一种端到端、无需训练策略的机器人演示"物理健康检查与修复"框架。健康检查在随机化的质量与摩擦条件下，对已记录的末端执行器目标进行闭环压力测试，通过衡量名义重复性与物理稳健性来区分稳健演示与脆弱演示。在涵盖两种插入任务和四种机械臂、共500条人类演示与800条生成演示的评估中，每一来源均出现脆弱成功；其中跨机械臂迁移在六个设定中的四个里使平均物理稳健性下降0.17–0.33，而同一机械臂上的合成则能保持该余量。利用健康检查构建"哪类人类数据源适配哪台机器人"的迁移记录后，该框架为905条被标记的演示中的677条（74.8%）恢复了经独立验证的稳健替代演示。在Square-IIWA任务上，对1000条演示中的380条进行就地修复，使行为克隆在物理扰动下的成功率从58.0%提升至80.3%（提高22.3个百分点）；在531条演示时，修复比过滤高出9.6个百分点，并可泛化到未经审计的冲量与质心偏移，表明该方法可作为模仿学习数据集与数据生成器的即插即用健康检查与修复模块。

---

## 427. PIVOT: Reference-Calibrated Progress from Vision-Language-Action Representations

**arXiv ID:** 2612.36440 | [PDF](https://arxiv.org/pdf/2612.36440v1)

**作者:** Anda He `[一作]` (University of Wisconsin--Madison), Haojian Huang `[通讯]` (University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Reinforcement Learning from Human Feedback` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Sequential` `Benchmark`

细粒度的任务进度估计是机器人操作过程奖励建模的核心，其中的反馈需要识别诸如稳定抓取之类的里程碑，并区分持续保持与物体滑脱这两种状态，然而现有的进度估计器往往只追踪执行过程的粗略时间轮廓，难以区分视觉上相似但任务进度截然不同的状态。本文提出了PIVOT，该方法仅利用一段成功演示，从冻结的视觉-语言-动作（VLA）表征中构建细粒度进度反馈，将依据这些表征推断出的任务阶段与其相对于参考轨迹的整体一致强度相结合，从而在不训练独立奖励模型的情况下生成单一的进度函数。在官方LIBERO演示的局部操作状态增益以及真实机器人Open X-Embodiment演示的轨迹级时序排序上进行评估，PIVOT能够紧密追踪执行顺序，并且比对比的估计器更准确地识别局部进度增益。同样的反馈在从短时动作预览中进行选择时也能提升任务成功率，并为离线奖励加权行为克隆提供了有效的权重。

---

## 428. CHIRP: Action-Stream Watermarking for Vision-Language-Action Policy Provenance

**arXiv ID:** 2612.36473 | [PDF](https://arxiv.org/pdf/2612.36473v1)

**作者:** Yudong Gao `[一作]` (Hong Kong University of Science and Technology), Shuai Wang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Cryptography and Security` `Robotic Intelligence` `Safty and Privacy` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Video` `Sequential`

当机器人执行过程存在争议时，审计方可能需要判定其指令由哪个端点或设备发出，但现有的机器人水印方法往往需要访问策略权重或特定的随机采样器。作者提出了CHIRP——一种适用于确定性与随机性视觉-语言-动作（VLA）策略的动作流水印：由可信端点或设备在动作解码之后叠加低幅度的啁啾信号。作者设计了一套闭环标定流程，用于确定一个既能保证嵌入水印不影响任务性能、又能在持续衰减时损害控制的频段；同时，将部署密钥与每个回合的新鲜随机数相结合来决定每次执行的啁啾信号，使审计方可从动作日志、记录的末端执行器运动轨迹或固定视角视频中验证所声称的来源。该方法在涵盖五类动作生成方式的七种策略上进行了评估，并在两台实体机器人上完成了硬件测试。在每条机械臂上，注册密钥在带水印日志的201个候选中均排名第一；在OpenVLA实验中，能够抑制验证的因果移除设置在最多情况下仍保留了4%的任务成功率。

---

## 429. DARS: Risk-Calibrated Trajectory Switching for Frozen Scorers in End-to-End Autonomous Driving

**arXiv ID:** 2612.36469 | [PDF](https://arxiv.org/pdf/2612.36469v1)

**作者:** Xinyu Wang `[一作]` (Hefei University of Technology), Chongfeng Wei `[通讯]` (University of Glasgow)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Safty and Privacy` `Computational Efficiency` `Sequential` `Benchmark`

自动驾驶中的"生成—评分"式规划器需要从数千条候选轨迹中挑选得分最高的一条，但其评分器在发布后几乎不再重新训练，因为重训练需要为每条候选轨迹提供标注。在 NAVSIM 基准上，两个领先的已发布评分器所选出的轨迹，在满分 100 的驾驶得分上比其自身候选池中的最优候选低 10.5 分，这促使我们思考：能否在不重新训练的前提下改进一个冻结的规划器。本文提出的方法——双评分器弃权的风险校准切换机制（DARS）——通过逐场景判断是否将规划器所选轨迹替换为得分更高且安全性不降低的替代轨迹来解决这一问题。DARS 最多从不同已发布评分器的排名靠前候选中抽取六条替代轨迹，随后利用由周围车辆反应导出的标签进行岭回归，预测每条替代轨迹将如何改变驾驶得分及各项安全指标；只有在对所有预测的安全损失进行惩罚后，预测增益超过校准阈值时才执行切换，否则保留原始轨迹。在未参与训练的路况日志上，DARS 将两个冻结评分器的驾驶得分分别提升 1.10 分和 1.13 分，是简单集成同一批评分器所获增益的 2.4 至 3.4 倍，同时各项安全指标基本保持不变。当不加修改地应用于一个已发布的两阶段评分器时，DARS 额外提升 0.72 分，并使碰撞损失和碰撞时间损失分别降低 28% 和 35%；包含两个评分器的完整流程在消费级 GPU 上的运行速度为每个场景 87 毫秒。

---

## 430. Make Room for the Text: Self-Evolving Agentic Text-Scene Co-Design for Informative Video Generation

**arXiv ID:** 2612.36434 | [PDF](https://arxiv.org/pdf/2612.36434v1)

**作者:** Zhenbang Du `[一作]` (Georgia Institute of Technology), Yan Gao `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Data-Centric Learning` `Agentic AI` `Prompt Engineering` `Video` `Text` `Multimodality` `Benchmark`

信息类视频（如教程、广告和公益内容）需要屏幕文字在指定的时间和位置出现，同时不遮挡主体，但现有方法常生成错误位置的文字，且无法使文字与生成场景相协调。为系统研究该问题，作者提出了 IVBench 基准，涵盖五个领域，联合评估屏幕文字、场景内容与布局以及文本—场景协调性。为提升协调性，作者提出 ACT——一个对文字与场景进行联合规划但分别渲染的智能体框架：由共享的布局契约在场景生成之前为文字预留空间并引导主体位置安排，随后根据已生成的场景调整文字位置、渲染所需字符串，并由验证反馈驱动针对性修复。ACT 还通过验证器引导的双重进化实现自我演进，利用共享的执行反馈同时更新编排框架与视频生成器，从而持续改进并减少反复出现的错误。在 IVBench 上的实验表明，ACT 在文字控制和文本—场景协调性方面持续优于强商业模型与开源权重基线，双重进化带来进一步提升；与最佳对比方法相比，ACT 将时序指标从 0.831 提高到 0.933，将文字—主体分离度从 0.805 提高到 0.918。

---

## 431. FoVDet3D: Multi-Camera 3D Object Detection from UAVs without a Fixed 3D Output Region

**arXiv ID:** 2612.36624 | [PDF](https://arxiv.org/pdf/2612.36624v1)

**作者:** Sungjun Shin `[一作]` `[通讯]`, Sungjun Shin

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Transformer` `Image`

FoVDet3D 研究了基于无人机的多相机三维目标检测问题，在倾斜视角的航拍图像中，车辆目标可以在远超检测器三维输出区域边界的位置仍然清晰可见。所提出的方法在预测三维框中心时无需预先设定固定的输出区域：每个查询预测某个相机中框中心的图像投影位置及其相对于参考平面的高度，再结合相机标定参数、姿态和高度信息确定该中心沿视线方向的位置。方法利用图像坐标和相对高度进行匹配与回归，并在更高分辨率的特征上进行一次最终细化，以调整图像点位置并在预测高度处重新计算深度。在官方 UAV3D 任务上，单帧模型取得 0.684 的验证集 mAP 和 0.678 的测试集 mAP。作者发现，在训练集和验证集中，满足其可见性判据的车辆有 55% 位于官方标注边界之外，这促使他们对所有可见车辆进行评估。在可见车辆测试集上，图像平面细化使单帧模型在 50 米范围内的 mAP 提升 0.012，在 150–200 米范围内提升 0.155；而从官方训练标签切换为可见车辆标签后，边界外区域的 mAP 从 0.000 提升至 0.607。总体而言，单帧模型在可见车辆评估上达到 0.733 的 mAP，相比之下，官方 DETR3D 实现在将其原始水平范围扩大两倍（即 DETR3D 在验证集上的最佳配置）时仅为 0.409。

---

## 432. OneField: A Shared Embedding Space for NeRFs and 3D Gaussian Splatting

**arXiv ID:** 2612.36625 | [PDF](https://arxiv.org/pdf/2612.36625v1)

**作者:** Filippo Bartolucci `[一作]` (University of Bologna), Giuseppe Lisanti `[通讯]` (University of Bologna)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Retrieval` `Representation Learning` `Neural Radiance Field` `Gaussian Splatting` `Contrastive Learning` `Multimodality`

辐射场将物体表示为空间的函数，其常见形式有两种——神经辐射场（NeRF）和三维高斯泼溅（3DGS），二者在内存与渲染的权衡上各有差异，而现有的编码器一次只能处理其中一种格式。OneField 通过将 NeRF 与 3DGS 两种表示映射到共享的嵌入空间来解决这一局限：它采用对比学习目标对齐两种格式，并使用共享解码器来强制实现场的重建。在这一统一空间中，在一种格式上训练的任务头可以迁移到另一种格式，在分类、部件分割和基于语言的任务上几乎不出现性能下降，同时仍能与针对特定格式的编码器相媲美。此外，OneField 还能够从一个同时包含两种格式的统一图库中进行检索——这是针对单一格式的编码器无法完成的任务——其在召回率@1 上达到 88%–90%，比处理渲染视图的 CLIP 基线高出 14–18 个百分点。

---

## 433. One Nervous System, Two Bodies: A Controlled Comparison of Inertial and Oscillatory Motion Kernels in Neurodynamics-Inspired Adaptive-Drift Swarm Optimization

**arXiv ID:** 2612.36591 | [PDF](https://arxiv.org/pdf/2612.36591v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Spiking Neural Network` `Benchmark`

本文探讨神经动力学能否超越隐喻层面、真正为自然启发的元启发式优化作出贡献，并在三个层面上给出了肯定回答。作者将泄漏积分发放（LIF）机制以及发放频率适应（SFA）中的阈值重置转化为一种用于优化的停滞累积与阈值逃逸机制，并把这一慢适应通道同时嵌入粒子群优化（PSO）的惯性核与正弦余弦算法（SCA）的振荡核，将其表述为同一主方程的不同阶次特例，从而使核的动力学阶次成为受控变量。测试通过先前已提出的可证伪预测在CEC2022基准上进行，所得两种算法均因注入的机制而获得直接的性能提升，并发现核的阶次决定了该通道取值的分布形状及其最优节律。两种核之间呈现的相反趋势，以及一个针对"不敏感性"论断的单维度放大反例，被记录为部分证伪；而全部七项定量预测在带测量的运行中均成立，从而将神经动力学的借鉴从类比提升为经过检验的机制对应关系。该工作将自身定位为提供一种可复现的设计方法学：借鉴具有明确数学形式的机制、通过受控配对隔离变量，并公开记录负面结果。

---

## 434. TopTree: Generating 3D Tree Models from Aerial Images

**arXiv ID:** 2612.36617 | [PDF](https://arxiv.org/pdf/2612.36617v1)

**作者:** Sarker Miraz Mahfuz `[一作]` (Kiel University), Sören Pirk `[通讯]` (Kiel University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Segmentation` `Depth Estimation` `Data Synthesis` `Graph Neural Network` `Image` `Point Cloud` `Graph`

TopTree 针对从城市与森林场景的单张俯视 RGB 图像进行树木近似三维重建这一具有挑战性的病态问题展开研究——在该视角下，上层树冠遮挡了树干与主枝。该方法首先分割出单株树木，估计其度量深度与树种标签，并将每个可见树冠反投影为点云；在此点云与预测树种的条件下，一个图生成式神经网络随后生成合理的三维骨架分支结构，再将其转换为枝条几何形态，并通过程序化生成的树叶加以补全。作者表明该方法能够生成多个树种的复杂三维树木模型，并使用已有的点云与图像空间评价指标对 TopTree 进行了验证。该方法可在 5.4 秒内生成节点数多达 6,000 个的复杂树木模型，场景平均 IoU 达到 0.61。

---

## 435. SMITH Is PPA-Complete

**arXiv ID:** 2612.36592 | [PDF](https://arxiv.org/pdf/2612.36592v1)

**作者:** Zhengyang Liu `[一作]` `[通讯]` (Beijing Institute of Technology), Zhengyang Liu (Beijing Institute of Technology)

**关键词:** `Computational Complexity` `Optimization` `Graph`

SMITH问题研究的是：在一个所有顶点度数均为奇数的图中，给定一个哈密顿回路后，寻找另一个哈密顿回路的难度如何。本文证明SMITH是PPA-完全的，即便在除一个顶点外所有顶点度数均为三的受限情形下亦然，由此回答了Papadimitriou于1994年提出的一个公开问题。该归约的做法是：取一个描述最大度数为二且含k个叶子的图的电路，构造出一个显式图，该图恰有k个平方哈密顿回路，每个回路对应叶子的一对有序对。在一个中间构造中，恰有k条哈密顿路径从指定顶点出发并终止于某个度数为二的顶点；作者随后迫使所有k条路径终止于同一顶点，从而确保最终图中的每个哈密顿回路在该例外顶点处都使用相同的两条边。

---

## 436. Piecewise Bernstein Networks: Scalable, Compatible and Universal Learnable Activations

**arXiv ID:** 2612.36615 | [PDF](https://arxiv.org/pdf/2612.36615v1)

**作者:** Ibrahim Albool `[一作]` (University of California, Irvine), Yasser Shoukry `[通讯]` (University of California, Irvine)

**关键词:** `Machine Learning` `Classification` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Image` `Tabular` `Benchmark`

为了提升模型表达能力，研究者已提出可学习的激活函数，如Kolmogorov-Arnold网络（KAN）、多项式激活函数和有理激活函数，它们允许单个神经元根据数据自适应地调整其非线性形状，但有三个障碍阻碍了它们取代固定激活函数：难以扩展到视觉Transformer等大型架构、缺乏架构兼容性，以及现有灵活形式表达能力有限。为弥补这些不足，作者提出了分段Bernstein网络（PBN），这是一族可学习的激活函数，由K+1个次数为n的Bernstein多项式在K个内部节点处连续拼接而成。他们证明PBN神经元可以将ReLU、LeakyReLU和PReLU等基础激活函数作为特例精确复现，并且能够逼近任意其他连续激活函数，从而成为通用神经元。在与十种其他激活函数进行的对比实验中，涵盖13个基准测试和六种设置——包括函数拟合、表格型MLP、CIFAR与ImageNet上的ResNet、FT-Transformer以及视觉Transformer——PBN在九个基准上排名第一，在其余四个基准上排名第二，且从未在超出随机种子噪声范围的情况下落后于最佳固定激活函数。具体而言，在ResNet-34上，PBN使ImageNet的top-1准确率较ReLU提升1.00个百分点，在ResNet-50上提升0.61个百分点；在视觉Transformer上，PBN在CIFAR-10和CIFAR-100上分别提升1.5和2.0个百分点，其每个epoch的耗时为ReLU的1.4至3.1倍。此外，在13个基准中的12个上，PBN经验证集选出的配置达到ReLU最终验证指标所需的epoch数少于ReLU。

---

## 437. One Model, Two Roles: Integrating Input Moderation into Conversational Language Models

**arXiv ID:** 2612.36593 | [PDF](https://arxiv.org/pdf/2612.36593v1)

**作者:** Çağrı Yeşil `[一作]` `[通讯]`, Çağrı Yeşil

**关键词:** `Computation and Language` `Classification` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

已部署的大语言模型通常依赖一个独立的防护模型在助手生成回复之前对每条用户请求进行分类，这会带来额外的显存需求、推理计算开销和运维复杂度。本文研究了单一模型能否同时承担助手与防护两种角色。作者对 Qwen3-1.7B 进行微调，使其在每条回复前附加一个简短的安全标签（<safety>safe|unsafe</safety>）用于对用户请求进行分类，随后给出正常回答，并采用自蒸馏方法，以基座模型自身的输出作为训练目标，从而保留原有的回复行为。作者将带标签的模型与分类头、仅标签微调、提示式零样本分类器以及基于拒答的检测方法进行了对比，这些方法均基于同一 Qwen3-1.7B 骨干网络并在相同的 Aegis 2.0 样本上训练，并使用三个随机种子下的配对自助法置信区间进行 F1 非劣性检验。在 Aegis 2.0 测试集上，带标签模型取得 F1 0.853、AUROC 0.920，而专用分类器的 F1 为 0.865–0.871、AUROC 为 0.932–0.938；在三个百分点的边际下，其 F1 被判定为非劣，剩余差距主要体现在召回率上（低 1.7–2.7 个百分点），而精确率几乎不变。在 XSTest 上，带标签模型将 29% 安全但表述敏感的提示标记为不安全，而专用分类器为 42%–44%，表明其假阳性特征更为保守。模型的通用能力基本得以保留，IFEval 保持不变（0.665 对 0.664），GSM8K 下降 1.3 个百分点。这些结果表明，统一的助手-防护架构能够在保持具有竞争力的安全检测性能的同时降低模型服务开销，不过相对于专用分类器仍存在轻微的召回率差距。

---

## 438. The emergence of curiosity: a dynamical consequence of learning

**arXiv ID:** 2612.36587 | [PDF](https://arxiv.org/pdf/2612.36587v1)

**作者:** Veronica Sanz `[一作]` `[通讯]` (Instituto de Fisica Corpuscular, Universitat de Valencia), Veronica Sanz (Instituto de Fisica Corpuscular, Universitat de Valencia)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Reinforcement Learning` `Ordinary Differential Equation` `Physics Related`

本文考察了在仅以最大化外部奖励为目标训练的智能体中，对知识的偏好是否能够自发产生。作者使用一个合成环境，其中智能体可以购买具有精确已知工具价值的测量。结果显示，尽管智能体并未因知识本身获得任何奖励，它却学会为那些对其任务执行毫无帮助的精确测量支付溢价；这种偏好的形成与智能体学会重视有用信息的过程同步，且其累积强度随有用报价所占比例的增大而增长。一个梯度流模型（与两个耦合的过阻尼力学自由度精确等价）解释了精确度的共享表征如何产生这种偏好，以及为何罕见的无关报价会减缓其修正过程。对实测轨迹的分析表明，早期学习阶段通过接触相关信息能更好地实现对齐，而后期修正阶段则通过接触无关信息能更好地实现对齐，这种非单调响应令人联想到非平衡物理学中的考瓦克斯效应（Kovacs effect）。作者通过峰值、累积值和有效持续时间三个量来刻画该效应，发现神经网络中的偏好强于简化线性模型的预测，而将两种相关性情境下的网络分离会显著抑制该溢价，却不损害任务能力。当使用所获信息的策略也是学习所得时，该效应依然出现，从而确立了一种机制：随着精确度的习得价值泛化到其并非有用的情境之外，一种行为意义上的好奇心便可从普通的奖励学习中涌现。

---

## 439. Why Can More Uncertain Language Models Generate Less Diverse Outputs?

**arXiv ID:** 2612.36575 | [PDF](https://arxiv.org/pdf/2612.36575v1)

**作者:** Hangyu Liu `[一作]` `[通讯]`, Hangyu Liu

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文研究了为何提高词元熵——在线强化学习中一种常用的鼓励探索的技术——会反常地导致输出多样性下降而非上升。作者认为，局部随机性并不等同于全局多样性：当有效记忆有限时，更高的下一词元不确定性伴随着长程相关性的削弱，而在缺乏跨词元一致性的情况下，局部的词汇波动会在序列上被平均掉，从而导致各条回复之间的词频趋于收敛。通过采用双源伯努利混合模型的理论分析，作者证明了即使每词元的超额交叉熵趋近于零，回复层面的词频方差仍可能消失。在 Pythia-160M 和 Pythia-410M 上的实验证实了这一效应：将上下文限制为 16 个词元会提高共享前缀上的平均下一词元熵，却降低了自由生成采样结果之间功能词的词频方差，其中较弱的跨片段协方差分别解释了这两种模型规模下方差下降的 76% 和 70%。

---

## 440. CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards

**arXiv ID:** 2612.36549 | [PDF](https://arxiv.org/pdf/2612.36549v1)

**作者:** Alexander Weers `[一作]` (Technical University of Munich), Martin J. Menten `[通讯]` (Technical University of Munich)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text`

基于可验证奖励的强化学习（RLVR）能够提升大语言模型的推理能力，但其粗粒度的序列级奖励信号导致信用分配受限。现有的一些更廉价的替代方案（如过程奖励模型和蒙特卡洛采样）使用正确答案的似然作为前缀级信号，但该似然会将真正的推理进展与虚假的上下文及答案句法效应混淆。为解决这一问题，作者提出了正确-错误前缀分数（CIPS），它利用同一采样组中看似合理的错误答案的似然作为对照，因此只有当某个前缀相对于错误答案提升了正确答案的似然时，该前缀才会被认定为取得了进展。结果表明，CIPS 对虚假的前缀内容具有鲁棒性，既保留了组均值基线所蕴含的提示难度信息，又能进一步区分组内不同采样轨迹以及推理过程中的不同阶段，且无需训练额外的奖励模型或进行额外的采样。在多种模型规模、两个模型系列以及多个推理任务上，CIPS 始终优于仅使用结果奖励的训练方法和已有的稠密信用分配方法，并且在单步训练时间基本不变的情况下，仅用约缩短 25% 的训练时间即可达到 Dr. GRPO 的最终性能。

---

## 441. Unifying Latent Denoiser with Decoder Makes Robust Image Generation

**arXiv ID:** 2612.36551 | [PDF](https://arxiv.org/pdf/2612.36551v1)

**作者:** Lu Wang `[一作]` (University of Chinese Academy of Sciences), Qixiang Ye `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Representation Learning` `Transformer` `Diffusion model` `Auto Encoder` `Image`

本文关注潜空间扩散模型所生成的潜变量与从真实数据编码得到的潜变量之间长期存在的差异，这一差异在重建保真度与生成建模之间造成了根本性张力。作者提出了去噪-解码联合Transformer（DJT），这是一种简洁的方法，通过共享骨干网络联合学习从编码图像潜变量进行去噪与图像重建，其中每个任务专用头负责其对应的目标。在推理阶段，模型以递归方式运行：首先作为去噪器迭代地生成最终的潜变量样本，随后作为解码器将该潜变量映射为图像。在ImageNet上的实验表明，DJT-XL在参数量比对应流水线减少30%的情况下取得了gFID=0.97。表征分析进一步表明，联合训练策略增强了去噪表征与解码表征之间的对齐，并提升了二者的功能兼容性。

---

## 442. Context, Not Craft: Situational Context Outweighs Prompting Techniques in LLM Decision Support

**arXiv ID:** 2612.36623 | [PDF](https://arxiv.org/pdf/2612.36623v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本研究考察改进的提示技术能否在管理者就缺乏唯一客观正确答案的运营决策咨询大语言模型（LLMs）时，弥补情境信息的缺失。在一个全交叉设计的实验中，三个前沿LLMs（2026年4月版本）在三种角色框架、两个情境信息水平和三种提示技术条件下，对20个经专家验证的运营决策情境作出回应，共产生1,080条建议，采用PrOACT框架（0—5分制）对决策过程质量进行盲法编码，其中25%由双人独立编码。结果显示，情境之间的差异对决策质量的解释力（28%）高于所有提示与模型选择的总和（17%）。增加约95个词的情境细节使质量提升0.77分，而思维链指令仅提升0.44分（差值0.33，95%置信区间[0.14, 0.52]），并在20个情境中的19个提高了平均得分；值得注意的是，采用简单指令的丰富情境简报得分高于采用逐步推理指令的基本情境简报（3.09对2.79）。在控制回复长度后，情境效应仍保留其原有规模的92%，而两个最高分模型之间的差异则变得不显著；角色框架和单次自我精炼未带来平均收益。这些发现表明，选择并传达与决策相关的特定信息是管理者为LLM决策支持所作出的核心贡献，其重要性超过特定提示技术或模型选择所带来的收益。

---

## 443. GeneMorphGen: Gene Expression-Aware Reference-Guided Conditional Generation for 3D Neuron Morphology

**arXiv ID:** 2612.36609 | [PDF](https://arxiv.org/pdf/2612.36609v1)

**作者:** Karina Kuang `[一作]` (University of Sydney), Weidong Cai `[通讯]` (University of Sydney)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Representation Learning` `Transformer` `Auto Encoder` `Multimodality` `Biomedical Data`

神经元形态与其转录组特征密切相关，然而现有的三维神经元生成模型仅依赖形态信号，忽略了潜在的分子背景信息。本工作将任务构建为参考引导的条件生成问题，以探究转录组条件能否在仅依赖形态的框架之上进一步提升神经元形态合成的保真度。所提出的框架GeneMorphGen是一种多模态方法，用于自回归式三维形态生成，能够在以单细胞转录组谱为条件的同时重建参考形态的变异形式。针对高维基因表达数据固有的稀疏性与噪声问题，该方法利用生物学过程基因集作为结构化归纳偏置，促使模型学习具有生物学可解释性且影响细胞形态的潜在因子。一个交叉注意力模块通过建模基因集层面转录组表征之间的交互作用，生成紧凑且具有生物学基础的转录组嵌入，并将其与空间几何先验相融合，以引导分支结构的局部生成。在M1-EXC、M1-INH和VISp数据集上的实验表明，GeneMorphGen能够持续提升形态测量保真度，所生成的计算机重建结果在形态上与生物参考结构的一致性优于当前最先进的单模态基线方法。

---

## 444. Avoidance of appearance-related responses and reduced response diversity in silicon sampling: A comparison of three large language models with Japanese university students

**arXiv ID:** 2612.36546 | [PDF](https://arxiv.org/pdf/2612.36546v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Data Synthesis` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

作者探讨了在大型语言模型的回复往往偏向社会赞许性答案且多样性较低的背景下，LLM 能否充当合成调查受访者（即"硅基抽样"），以及基于提示词来缓解社会赞许性偏差的方法能否跨模型、跨语言泛化并恢复回复多样性。在一项匿名调查中，246 名日本大学生从 16 个选项中选出使女性对异性具有吸引力的三个最重要因素；三个大语言模型（Claude Opus 5.5、GPT-5.6 Sol 和 Gemini 3.1 Pro Preview）以 1,000 名虚拟受访者的形式回答同一问题，涵盖五种提示条件，分别操纵人格设定、提示语言（日语或英语）和选项顺序，共产生 39,000 条回复。研究者用 Jensen-Shannon 散度衡量其与人类分布的偏离程度，用不同组合的数量衡量回复多样性。人类受访者中有 72.0% 选择了"面容"，而在使用日语提示的基线条件下，Claude Opus 5.5 和 GPT-5.6 Sol 的回复中仅有 2.9% 和 6.8% 选择该项，Gemini 3.1 Pro Preview 则为 59.6%；Gemini 在无角色设定（2.7%）和使用英语提示（26.5%）时同样回避"面容"，而在男性人格设定下有 97.8% 选择该项，女性人格设定下仅为 22.1%（人类男性和女性分别为 74.2% 和 71.3%）。第三人称重述在六种模型—语言组合中的五种降低了偏离程度，而前言式提示主要在日语条件下有效；然而在任何条件下，不同组合的数量都未超过 25 种，而人类为 107 种。对外貌相关选项的回避程度取决于模型、人格设定和提示语言，且基于提示的缓解措施只是移动了回复分布的中心而未使其扩展，因此作者得出结论：硅基抽样的效度应同时从集中趋势和回复多样性两方面进行评估。

---

## 445. Who Modulates Verbatim Memorization? Identifying One Single Neuron to Reduce It yet Preserve LLM Capability

**arXiv ID:** 2612.36559 | [PDF](https://arxiv.org/pdf/2612.36559v1)

**作者:** Zeyu Zhang `[一作]` (Wuhan University), Kaizhu Huang `[通讯]` (Duke Kunshan University)

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

大型语言模型中的逐字记忆（verbatim memorization）带来了严重的隐私与版权风险，然而由于方法上的局限，以往的缓解策略主要聚焦于注意力相关组件，且往往诱发过度的重复文本生成。本工作从前馈网络（FFN）神经元的视角，采用机制可解释性方法重新审视逐字记忆问题，并提出了V-NERVE框架，该框架能够系统性地识别出单个被称为V-神经元（V-Neuron）的神经元，对其施加干预即可在语义迥异的数据集上显著减少逐字记忆，同时控制重复生成并保持大语言模型的通用能力。作者报告称，对该单一神经元进行干预可在五个模型上将逐字记忆减少70%以上，而LAMBADA困惑度平均仅上升9.6%——这一增幅比现有最先进的基于注意力的干预方法所造成的37.9%困惑度上升低四倍——并且在各数据集上生成的重复词元数量减少2至5倍。

---

## 446. BBM: Brain-Body Models for Real-Time Embodied Intelligence

**arXiv ID:** 2612.36600 | [PDF](https://arxiv.org/pdf/2612.36600v1)

**作者:** Haoran Lv `[一作]` (BitMiracle AI Lab), Chengjin Ni `[通讯]` (BitMiracle AI Lab)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Text` `Image` `Sequential`

自回归语言模型在每一轮中都以固定输入为条件，且并未定义在某一时刻是否应采取行动的分布；而端到端的具身模型将认知与运动控制耦合在一起，当动作空间发生变化时可能需要重新训练，并且由于每次观测都要运行完整模型而导致响应变慢。为解决这两个问题，作者提出了脑体模型（Brain-Body Model, BBM），该模型按物理时间尺度来组织计算与学习：跨越亚秒级到数十秒的语义决策在云端运行，运动控制在毫秒级时间尺度上以机制特定的反馈运行，各组件以不同速率接收学习信号。BBM 通过一条带时间戳的全双工事件流将云端大脑与边缘身体分离开来，其中时钟驱动的小脑解码器在每个时钟节拍读取活动窗口与检索到的记忆，以建模动作集合上的分布——空集表示沉默，将控制权让渡给慢思考也是同一输出空间中的一个符号，而结果以事件形式异步返回——同时大脑皮层与海马体共享参数，身体在本地闭合控制回路并在执行过程中持续学习而不改变大脑。该参考实现基于一个 35B 级别的多模态语言模型初始化，实现了 BBM 的部分内容（已实现部分与仅有设计部分均已标注）。在仅有小脑、频率为 1 节拍/秒的情况下，450 个节拍中的 420 个沉默节拍均在一个周期内产生合法动作集合，中位延迟为 0.6 秒，不过那 30 个让渡节拍在缺少慢速通路时是不合法的。当连接到一个事件级模拟电话和一条模拟机械臂时，单个大脑在飞行中停止与预连接指令两项任务中各完成 30/30 次试验；单独使用时，身体将新场景抓取成功率从 64.6% 提升至 99.7%（共 144 次执行）。

---

## 447. Flattened or Caricatured? Grounding LLM Social Simulators in Cross-Event Behavioral Habitus

**arXiv ID:** 2612.36631 | [PDF](https://arxiv.org/pdf/2612.36631v1)

**作者:** Zou Li `[一作]` (National University of Defense Technology), Xiang Zhao `[通讯]` (National University of Defense Technology)

**关键词:** `Computation and Language` `Data Synthesis` `Representation Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

本文研究了基于大语言模型（LLM）的社会模拟器如何刻画网络谣言事件中群体怀疑情绪的动态演化过程——在该过程中，怀疑性评论的比例会由习惯性怀疑者（即在以往事件中曾表达过怀疑的用户）驱动，从低位滚雪球式地攀升至高位。作者发现，当向LLM提供用户画像时，模型会压平习惯性怀疑者与其他用户之间的怀疑差距；而当让LLM阅读历史评论时，模型反而会夸大这一差距，产生过度化的行为区分。模拟出的群体还倾向于过早产生怀疑，无论是削弱了雪球效应，还是在官方帖子进入信息流之后出现过度反应。针对这些问题，作者提出了HabitusSim框架，该框架从历史事件中学习每个用户的惯习（habitus，即一种持久的行为倾向），将其编码为软标记（soft tokens）输入LLM智能体，并依据观察到的群体层面怀疑率对智能体进行校准。在留出事件上的实验表明，HabitusSim在全部七项群体指标上均优于LLM智能体基线方法和前沿模拟器，其轨迹误差为0.165，而基线方法为0.276，并且能够将怀疑正确分配给相应的智能体。此外，作者通过干预实验验证了模型的行为基础：替换怀疑程度最高的5%的智能体会降低群体层面的怀疑水平，而替换随机5%的智能体则不会；在10%的替换比例下，未被替换的智能体表现出的怀疑减少了6.7%，证实该框架确实将怀疑情绪置于正确的智能体之中。

---

## 448. Bounds on the transformation of reversible automata with multiple initial states to two-way reversible automata

**arXiv ID:** 2612.36610 | [PDF](https://arxiv.org/pdf/2612.36610v1)

**作者:** Maria Radionova `[一作]` `[通讯]` (Saint Petersburg University), Maria Radionova (Saint Petersburg University)

**关键词:** `Formal Languages and Automata Theory` `Sequential`

本文研究了一类具有多个初始状态的单向可逆有限自动机（MRFA）转换为双向可逆自动机（2RFA）的状态复杂度问题。作者建立了该转换所需状态数的上界，证明对于任意字母表，2n个状态即足以完成转换；而对于单符号字母表，可获得更紧致的上界2(n+1) − √(6(n+1)) + 3/2。在下界方面，作者证明了在最坏情况下，将MRFA转换为2RFA至少需要(7/6)n − O(n^0.525)个状态，且该下界不仅适用于一元字母表情形，对任意字母表同样成立。

---

## 449. Malware Family Classification, Temporal Robustness, and Multi-Label Capability Detection on the MABEL Benchmark

**arXiv ID:** 2612.36612 | [PDF](https://arxiv.org/pdf/2612.36612v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Hyperparameter Search` `Data-Centric Learning` `Tabular` `Benchmark`

本研究基于Windows可移植可执行文件（PE）的静态特征，采用监督学习方法对恶意软件家族自动分类展开研究，在精简版MABEL v2.10语料库上对400余个家族的82,000余个样本进行了评估，并针对文献中指出的三类挑战——实验偏差与数据泄漏、标签噪声以及概念漂移——加以应对。作者在严格的防泄漏协议下，利用Optuna的树结构Parzen估计器（TPE）对十三种分类器进行训练与调优，其中梯度提升树表现最佳，XGBoost取得0.9504的准确率和0.9502的加权F1值；SHAP分析显示各模型在核心结构特征上趋于收敛。当采用TESSERACT时间划分（训练集截至2020年，在2021—2023年上测试且不重新训练）时，作者证明随机划分会显著高估实际运行指标：XGBoost的加权F1下降约18个百分点，而线性模型或基于距离的模型则完全失效，其主要原因是未知家族随时间快速涌现。为缓解这一时间脆弱性，作者将问题重构为跨12种MITRE ATT&CK与YARA行为的多标签能力检测任务，其中XGBoost取得0.0106的汉明损失和0.9140的子集准确率，在家族级分类器失效的新家族上仍保持几乎相同的准确率，表明基于能力的表示比基于家族的表示具有更强的时间鲁棒性。

---

## 450. Accelerating R3GANs

**arXiv ID:** 2612.36603 | [PDF](https://arxiv.org/pdf/2612.36603v1)

**作者:** Mohamed Elashmouney `[一作]` (King Abdullah University of Science and Technology), Maurizio Filippone `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Generative Adversarial Network` `Image`

生成对抗网络虽然能够通过单次前向传播实现高效采样，但由于其对抗性训练目标而难以训练。R3GAN 通过采用相对论式目标函数和零中心梯度惩罚对判别器进行正则化，从而实现了可与扩散模型相媲美的稳定训练，但梯度惩罚使得每次判别器更新代价高昂，且收敛仍需大量更新步数。为在不改变生成器和判别器主干网络的前提下加速 R3GAN 训练，作者提出了两种策略：以惰性方式并在每个批次的一个子集上计算梯度惩罚，从而在基本保持判别器梯度方向的同时降低单次更新成本；以及用补丁白化（patch whitening）初始化判别器的输入层，并将其中间特征与一个冻结的 DINOv2 编码器进行对齐，以加快 FID 的收敛。该方法在多个数据集上均实现了显著加速：在 FFHQ-64 上，其达到原始 R3GAN 基线最终 FID 所需的时间（以实际墙钟时间计）缩短了 3.6 倍，并且在训练 20 Mimg 后取得 1.64 的 FID，而 R3GAN 在 100 Mimg 后报告的 FID 为 1.95。

---

## 451. MCFI: A Multi-Session Colored Fundus Image Dataset

**arXiv ID:** 2612.36594 | [PDF](https://arxiv.org/pdf/2612.36594v1)

**作者:** Sangeeta Biswas `[一作]`, Md. Firoz Uddin `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Image` `Biomedical Data` `Benchmark`

MCFI（多会话彩色眼底图像）数据集的推出旨在推动视网膜生物特征识别、生物医学图像分析、跨会话图像配准以及时序稳定性与跨会话泛化能力评估等方向的研究。该数据集包含442幅高分辨率（3072 × 3072像素）RGB眼底图像，由孟加拉国拉杰沙希大学于2022年9月至2026年4月期间从37名受试者身上采集，涵盖右眼和左眼，每位受试者接受2至7次成像检查。除图像数据外，该数据集还包含受试者提供的人口统计学与健康信息，如眼部相关症状、治疗史以及糖尿病、高血压和心脏病等病症。该数据集已通过Mendeley Data公开发布。

---

## 452. What Do Named Embedding Scores Measure? A Framework for Validating Their Interpretation in Psychological Measurement

**arXiv ID:** 2612.36608 | [PDF](https://arxiv.org/pdf/2612.36608v1)

**作者:** Jinsong Chen `[一作]` `[通讯]` (University of Hong Kong), Jinsong Chen (University of Hong Kong)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Retrieval` `Classification` `Transformer` `Large Language Model` `Text` `Tabular`

本研究探讨的是"命名嵌入分数"在心理测量中究竟测量了什么这一问题，并指出：尽管由文本嵌入导出的命名分数能够在众多命名坐标上刻画文本，但通常的验证证据——题目难度的准确预测、可复现性以及与学习者作答的对应关系——即便这些名称被任意重新指派，也不会发生任何改变。作者据此提出了一个由三个视角构成的验证框架（基础层、解释层、应用层），其核心原则是：当两种解释可以互换时，若某种证据保持不变，则该证据无法区分这两种解释。将该框架应用于情境化分数（以337道经过标定的数学题目为对象，在从外部文本中估计得到的3,253个关键词上进行评分，作答者为6,148名学生），研究发现：命名分数保留了嵌入的大部分难度预测能力（R² = .550，而原始嵌入为.584），而随机重新指派的关键词库取得了相当的预测效果（.554）。然而，由平台自身学科标签命名的42个分数能够有意义地区分题目（AUC = .800，而重新指派名称为.553），并且比99组匹配的关键词集合更强地追踪了残差作答关联，尽管在这些集合中它们的难度预测表现并不突出。在一项检索任务中，按名称在关键词库中检索时，前10个结果中有5.02个为目标题目，优于重新指派的名称（1.31）和词频计数（3.29）；对于.816的题目，其三个得分最高的声明名称中至少有一个与其记录的学科相匹配，而词频计数为.568，不过原始嵌入在按内容分类题目方面表现更佳。作者指出，该题库为模型选择提供了信息，且在独立题库上的表现仍有待检验。

---

## 453. ProMA: Measurement-Space Optimization for 3D Body Circumference Estimation From a Single Clothed Image and Biometric Prompts

**arXiv ID:** 2612.36599 | [PDF](https://arxiv.org/pdf/2612.36599v1)

**作者:** Rui Hu `[一作]` (Institute for the Conservation of Cultural Heritage, Shanghai University), Shunbo Hu `[通讯]` (Institute for the Conservation of Cultural Heritage, Shanghai University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Pose Estimation` `Computational Efficiency` `Transformer` `Prompt Engineering` `Image` `Multimodality` `Tabular` `Benchmark`

从单张着衣照片结合自报身高体重来估计胸围、腰围和臀围是一个病态逆问题：纯视觉回归器受透视尺度漂移与服装膨胀影响，无图像的生物统计模型丢弃了可见的躯干与骨盆线索，而耗时数秒的关键点拟合又缺乏对体重录入严重错误的防护机制。作者提出 ProMA（可提示式测量空间人体测量法），这是一个前馈式几何优化框架，在冻结的视觉 Transformer 骨干之上以中性 SMPL-X 为基础，通过一个四步阻尼 Gauss-Newton 层，将不确定的数值生物统计提示、与提示解耦的视觉比例先验以及二态人群统计相协调；该层作用于一个解析的 Cauchy 凸包测量算子，并借助近似隐式微分进行训练。投影得到的三维测量截面可在不使用外部关键点检测器的情况下引导解剖学空间查询，同时一个低成本的失效保护反事实门控仅在高置信度差异出现时才提升求解精度，而门控后的分裂保形区间则用于标记领域偏移与协议偏移。在六个公开着衣基准、共 576 名测试受试者上，ProMA 在 SMPLest-X-H 上取得 29.61 毫米的宏平均和 26.98 毫米的受试者加权围度误差，单图耗时 140.9 毫秒，速度比关键点拟合快 12.0 倍，在仅付出 0.016 毫米的干净数据代价下将 20 公斤体重低报误差降低了 27.53 毫米，并可迁移至 SMPLer-X-H32，误差为 29.71 毫米。

---

## 454. A Modular Law of Robustness: Heterogeneous Mixtures, Vector-Valued Predictors, and Dependent Data

**arXiv ID:** 2612.36590 | [PDF](https://arxiv.org/pdf/2612.36590v1)

**作者:** Tobias J. Peter `[一作]` `[通讯]` (Zurich University of Applied Sciences), Tobias J. Peter (Zurich University of Applied Sciences)

**关键词:** `Machine Learning` `Optimization`

本文拓展了 Bubeck 与 Sellke 提出的稳健性定律（law of robustness）。该定律指出：若用一个含 p 个参数的模型类去拟合 n 个噪声样本，且拟合误差 ε 低于条件噪声水平，则会迫使模型具有 ε√(nd/Q) 的利普希茨尺度，其中 Q 是对数参数复杂度。本文通过依次放松其中三个常见假设来完成这一拓展：要求所有混合分量共享同一个等周常数的假设、仅限于标量输出的限制，以及样本相互独立的假设。对于异质混合分布，该定律依赖于各分量等周常数的加权平均，且需满足混合组成的典型性条件。对于向量值预测器，作者推导出了一个与 K 无关的 Frobenius 界和一个欧氏意义下的 K^{-1/2} 界，且在协变量独立的噪声情形下没有损失。对于平稳马尔可夫协变量，阈值仍与独立同分布情形类似，伪谱间隙仅进入样本条件之中；Berbee 耦合可将结论推广到平稳 β-混合序列，此时用分块长度替代谱间隙。上述六条定律均是另一篇关于指数集中且对数凹协变量的论文中主定理的特例：该主定理要求噪声波动的尾部界必须压过参数类的度量熵再加上一个置信项，并且主定理及六条主要定律中的所有常数均被显式给出。

---

## 455. OmniZPD: Token Compression via Policy Optimization and Self-Distillation for Omni-Modal Reasoning

**arXiv ID:** 2612.36580 | [PDF](https://arxiv.org/pdf/2612.36580v1)

**作者:** Naiming Liu `[一作]`, Ying Ma `[通讯]`

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Vision Language Model` `Audio` `Multimodality`

全模态大语言模型由于密集的视听词元冗余而面临高昂的推理成本，而现有的词元压缩方法往往会丢弃对推理至关重要的证据，这是因为稀疏的最终答案奖励无法监督中间的思考过程。为解决这一问题，本文提出了OmniZPD，一个高效的压缩框架，它通过统一的比例条件选择器将策略优化与自蒸馏相结合，该选择器基于查询、压缩预算和局部跨模态上下文联合评估视听词元的重要性。在骨干网络冻结的情况下，选择器使用一种有界奖励进行优化，该奖励将任务正确性与自蒸馏反馈相结合，从而在全输入与压缩输入之间强制保持一致的推理预测；在推理阶段，单个已训练的选择器可确定性地剪枝词元，并灵活适应不同的保留预算而无需重新训练。在多个全模态推理基准上的实验表明，OmniZPD显著优于现有基线方法，在仅使用20%的视听词元的情况下实现了2.79倍的预填充加速，同时保留了91.8%的全输入准确率。

---

## 456. Learning from Instructors: Instruction-Guided Tai Chi Action Quality Assessment without Task-Specific Annotations and Training

**arXiv ID:** 2612.36555 | [PDF](https://arxiv.org/pdf/2612.36555v1)

**作者:** Qingwei Shen `[一作]` (Renmin University of China), Xirong Li `[通讯]` (Renmin University of China)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Recognition` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Video` `Text` `Multimodality`

太极拳动作质量评估（AQA）颇具挑战性，因为技术指令对特定时刻的特定动作作出了规定，使得标注难以获取，从而限制了依赖标注的方法。尽管预训练的多模态大语言模型（MLLM）可以缓解这一问题，但它们受限于视觉感知不够准确。为应对这些挑战，作者提出了TaiChiCoach框架，该框架利用技术指令和教练示范来生成指导反馈，无需任务特定标注或额外的模型训练。该框架分四步进行：人体姿态估计从视频中重建三维人体姿态；指令引导的检查点设计将技术指令转化为可由姿态计算的检查点；基于检查点的时刻定位利用这些检查点定位评估时刻；基于证据的反馈生成则提示MLLM比较练习者与教练的检查点数值，诊断动作执行错误并生成指导反馈，从而降低对直接视觉感知的依赖。作者称这是首个为太极拳提供指导反馈的工作，人工评估显示，生成的指导反馈在88.5%的情况下被判定为合理。

---

## 457. CoMeBench: A Contract-Structured Benchmark for Memory-Dependent Humanoid Loco-Manipulation

**arXiv ID:** 2612.36576 | [PDF](https://arxiv.org/pdf/2612.36576v1)

**作者:** Tianjiao Liang `[一作]` (University of the Chinese Academy of Sciences), Ji Wang `[通讯]` (University of the Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Vision-Language-Action Model` `Image` `Video` `Sequential` `Multimodality` `Benchmark`

本文提出了 CoMeBench，一个分层式基准测试，用于评估跨越多地点、多阶段的人形机器人移动操作任务，在这类任务中，简单的任务级成功率无法区分是目的地选择错误还是在途中丢失了物体。该基准将原子技能形式化为契约（contract）——明确规定某项决策所依赖的信息以及每项技能必须满足的物理条件——并将这些契约组合成任务图，再以具体的物体和场景加以实例化。作者基于 G1-Dex1 本体，采用人工监督的遥操作采集流程，构建了高质量的人形机器人移动操作数据集，包含 2800 条轨迹、超过 40 小时的数据，覆盖 3 个类别下的 20 项任务，涉及通用移动操作、依赖记忆的行为以及长时程执行，并配有三视角相机图像、关键帧和细粒度标注。作者在宇树 G1 上对 13 种 VLA 与 WAM 策略进行了评估，每项策略在 20 个任务上各执行 10 次试验，利用技能契约追踪任务完成过程中的有效进展，并采用任务专用指标记录首次依赖历史的决策以及长时程任务中已达成目标的比例。该基准被定位为一个结构化测试平台，旨在支持对人形机器人移动操作中依赖记忆的决策及其物理执行进行系统性分析。

---

## 458. Multi-Domain Scenario Specification and Simulation

**arXiv ID:** 2612.36544 | [PDF](https://arxiv.org/pdf/2612.36544v1)

**作者:** Mihaela-Larisa Clement `[一作]` (Technische Universität Wien), Benjamin Rainer `[通讯]` (AIT Austrian Institute of Technology)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Safty and Privacy` `Agentic AI` `Benchmark`

涉及无人机、地面车辆和船舶等异构智能体的多域自主系统在灾害响应、环境监测和物流运输中日益重要，然而现有的基于场景的测试框架主要针对单一领域，缺乏对多域场景进行规约和执行的支持。为填补这一空白，作者提出了CommanDSL——一种声明式的多域场景规约语言，它通过类型化智能体、领域特定动作以及基于航向的相对空间关系来支持三维环境中协作场景的规约，用于表达任务目标与约束；同时提出了Command框架，能够自动将CommanDSL场景描述转化为高保真仿真，其过程包括生成运动规划、通过轨迹跟踪在物理精确的仿真中执行规划，以及利用运行时监控对执行过程进行验证。作者通过在五种环境中生成七个多域场景对该方法进行了演示，实验结果表明，Command能够在不同环境和规划器配置下高效地实例化并执行有效的多域场景，从而无需修改底层场景规约即可实现对异构多智能体自主系统的系统化评估。

---

## 459. DeltaMap: Learning Node-Level Decisions from Physical Feedback with Selective Tree Search for Technology Mapping

**arXiv ID:** 2612.36630 | [PDF](https://arxiv.org/pdf/2612.36630v1)

**作者:** Shukai Liu `[一作]` (Shanghai Jiao Tong University), Cailian Chen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Hardware Architecture` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Graph`

技术映射通常依赖综合阶段的面积与时序估计，而这些估计并不能稳定地预测物理实现结果；尽管布局布线能提供直接的物理反馈，但获取该反馈代价高昂且需要完整的映射结果，这使得搜索大量相互耦合的割单元决策变得困难。作者观察到，仅重新审视默认映射器决策中的一小部分即可显著改善布局线长，并据此提出 DeltaMap：该方法筛选结构上具有影响力的 AIG 节点，并从物理反馈中学习替代的割单元选择。该方法利用电路结构、部分映射特征、近期决策以及候选输入的几何信息来指导选择性树搜索，其中终端回报用于训练状态价值，根节点访问分布与加权兄弟节点比较则将搜索结果转化为局部动作偏好。在布局评估次数受限的情况下，仅允许修改 15% 的 AND 节点，即可在 16 个 EPFL 设计上将布局后半周长线长（HPWL）的几何平均值相对于 ABC 的 &nf 映射器降低 9.49%。在 8 个 IWLS'05 设计上，经 HPWL 筛选得到的映射还将布线后最差负时序裕量（WNS）和总负时序裕量（TNS）违例幅度的几何平均值分别降低 20.33% 和 11.18%。

---

## 460. Learning Symbolic Control Barrier Functions for Efficient and Safe Navigation in Geometrically Irregular Environments

**arXiv ID:** 2612.36621 | [PDF](https://arxiv.org/pdf/2612.36621v1)

**作者:** Lufeng Xu `[一作]` (University of Groningen), Ming Cao `[通讯]` (University of Groningen)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Safty and Privacy` `Transformer` `Reinforcement Learning`

本文针对机器人导航中构建能够准确刻画不规则安全区域的紧凑控制屏障函数（CBF）这一难题展开研究。作者指出，虽然从演示数据中学习CBF相比简单的几何近似能够保留更大的可行导航空间，但稠密数据集会显著增加训练开销，且复杂的学习模型会使可解释性下降、在资源受限机器人上的部署变得困难。为此，本文提出了一种通过四阶段框架合成显式且紧凑的CBF表达式的方法：首先，采集经验安全数据，并利用利普希茨界推导在连续区域上保证安全性的条件；其次，提出一种基于邻域膨胀的数据缩减策略，筛选出关键安全状态，使其自适应邻域共同覆盖经验安全区域，从而在不牺牲安全性保证的前提下缩减数据集规模；第三，采用强化学习方法引导Transformer从数据字典中选取关键的径向基函数（RBF）中心，并通过系数优化最终完成符号形式的CBF表达式。最后，通过高保真仿真以及无人水面艇（USV）的实验平台验证了所合成CBF的计算效率、安全性以及对几何保守性的降低。

---

## 461. Neuro4D: Neuromorphic Event-Guided Feed-Forward Dense 4D Reconstruction from RGB Videos

**arXiv ID:** 2612.36604 | [PDF](https://arxiv.org/pdf/2612.36604v1)

**作者:** Dulanga Weerakoon `[一作]` (Singapore-MIT Alliance for Research and Technology Centre), Archan Misra `[通讯]` (Singapore Management University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Neural Radiance Field` `Image` `Video` `Multimodality`

本文研究了利用单目运动相机进行动态三维场景时序重建（4D重建）这一难题，指出当前仅依赖RGB的前馈方法在相机或物体快速运动时会出现运动模糊和时间混叠问题。作者提出了Neuro4D，据称为首个单阶段前馈式4D重建流程，将事件相机数据与RGB图像相融合，利用事件相机以微秒级分辨率异步逐像素捕捉亮度变化的特性来提供互补的时间信息。该方法在精细的重建时间步上将事件体素与最近采集的RGB帧进行配对，并通过一种可学习的RGB陈旧度条件机制融合二者特征。在五个基准数据集上、针对快速物体运动、低光照和时间混叠三种挑战性条件的评估中，Neuro4D在阈值精度上优于当前最先进方法：在快速运动序列上提升10.11%，在RGB八倍降采样的时间混叠条件下提升23.27%，在低光照序列上提升1.53%至4.66%。

---

## 462. Is Optimal Status Enough? Incremental Polyhedral Diagnostics for Optimization Modeling with LLMs

**arXiv ID:** 2612.36606 | [PDF](https://arxiv.org/pdf/2612.36606v1)

**作者:** Qing-Yuan Shi `[一作]` (Nankai University), Zhi-Hui Zhan `[通讯]` (Nankai University)

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

现有的基于大语言模型（LLM）的优化建模方法在文本空间中拼装完整脚本，并仅检查终端求解器的状态，因而无法发现"静默错误"——即求解器针对错误模型仍返回"最优（OPTIMAL）"的情形；值得注意的是，71.4%的零样本失败案例会产生错误的有限最优解，而迭代修复机制对此无一奏效。为解决这一问题，作者提出了OR-Kernel，一种无需训练的诊断内核，它将错误检测从文本审查转移到演化中模型的多面体结构上。OR-Kernel的运作方式是：将约束块压入一个实时维护的压入/弹出栈，并利用标准求解器查询——如线性规划割余量、极射线和不可约不一致子系统——进行局部修复。一个事件驱动的门控机制仅在出现形式化告警时（例如大M法泄漏、非凸锥或缺失整数性约束）才触发终端审计，同时设有防退化保护机制以保留有效解。在八个基准测试和六种LLM上的评估表明，OR-Kernel在DeepSeek-V4.1-Flash上取得了82.1%的宏平均（Macro）和85.5%的微平均（Micro）Pass@1，优于所有基线方法，且仅使用1.16倍的输出词元，并在83.9%的实例上跳过了终端审计调用。它将六种骨干模型提升了+6.0至+15.9个宏平均点，其中Qwen3.5-9B达到了与经过微调的SIRL（32B）相当的性能。

---

## 463. FINALE: Reconstructing Local Supervision with Terminal-Anchored Replay for End-to-End Web Agents

**arXiv ID:** 2612.36579 | [PDF](https://arxiv.org/pdf/2612.36579v1)

**作者:** Lishui Fan `[一作]` (Zhejiang University), Zhongxin Liu `[通讯]` (Zhejiang University)

**关键词:** `Software Engineering` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Sequential` `Benchmark`

本文研究了从现有教师示范中提取更明确的局部监督信号，能否在仅依赖完整轨迹训练之外进一步提升端到端网页开发性能，所针对的难点在于：反复的文件修改会留下多个候选终点，而局部目标与动作边界均未被标注。作者提出了FINALE框架，该框架利用保留的文件状态和成功构建作为可观测的终点锚点来重建局部任务，具体通过两种工作流实现：ArtifactReplay，将交付项目中服务于同一功能的相关文件历史归为一组；BuildReplay，抽取以成功构建结束的编辑阶段。对于每一个重建出的单元，FINALE会恢复代码仓库的前置状态，依据记录的目标证据合成局部查询，并采用有终点支撑的教师动作作为监督信号，这些单元与完整轨迹混合用于训练。在ArtifactsBench和Cookie-Bench的Web与Game子集上，FINALE将Qwen3.5-35B-A3B-Base的平均得分提升至47.29，超过其官方后训练版本17.2%，并将Qwen3.6-27B的得分从40.73提高到62.22，达到与DeepSeek-V4-Pro相当的水平。在使用相同教师轨迹训练的条件下，FINALE在两个骨干模型上分别比仅用完整轨迹训练高出3.79分和3.29分，同时也优于中间回放和同目标重加权等策略。

---

## 464. BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking

**arXiv ID:** 2612.36574 | [PDF](https://arxiv.org/pdf/2612.36574v1)

**作者:** Yixin Qin `[一作]` (Tencent PCG), Zheng Wei `[通讯]` (Tencent PCG)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Video` `Text` `Multimodality` `Benchmark`

逐点（pointwise）神经重排序器具有 O(N) 的推理效率，但面临一个根本性的训练难题：硬性的逐点目标会丢失不同相关性等级之间的区分度，而列表式（listwise）排序目标具有平移不变性、缺乏绝对锚点，从而导致跨查询的分数尺度漂移，削弱了全局阈值判定的能力。为解决这一问题，作者提出了 BandRank——一种区间锚定的 ListMLE 训练框架，它将 ListMLE 与定义在查询间共享分数区间（score band）上的平滑双侧 softplus 惩罚相结合，既促使预测值停留在各等级对应的区间内，又由 ListMLE 负责调控相对排序。为评估跨查询分数的可靠性，论文提出了阈值迁移评估方法，即在冻结的验证集切分下使用迁移平衡准确率（tr.BA）。在 MultiVENT 2.0 视频基准上，BandRank 相较于此前最优方法在 nDCG@5 上提升 7.6 个点、在 Recall@5 上提升 5.1 个点；同时，在已标注为负的判定样本上，其下边界 tr.BA 相比受控的逐点 BCE 基线提升 2.1 个点（70.4% 对 68.3%），在未标注即视为负的代理设定下的全候选池过滤中提升 6.1 个点（85.6% 对 79.5%）。该方法在校准数据稀缺的情况下仍能稳定迁移阈值，且同一目标函数与区间布局可推广至 MMDocIR 上的视觉文档重排序以及 TREC DL 上的文本段落重排序任务。

---

## 465. Certified Private Task Adaptation for Trustworthy AI: A Model-Agnostic Framework

**arXiv ID:** 2612.36569 | [PDF](https://arxiv.org/pdf/2612.36569v1)

**作者:** Mohit Kumar `[一作]` (University of Rostock), Somayeh Kargaran `[通讯]` (Software Competence Center Hagenberg)

**关键词:** `Machine Learning` `Optimization` `Classification` `Tabular`

本文探讨了一个具有现实意义的问题：在受保护记录上进行进一步训练，能否将现有预测器的期望平方预测误差（风险）降低某一指定幅度，并提出了一个与模型无关的框架，在访问受保护记录之前，即可对指定族内可获得的最大风险降低量给出上界。对于有标量回归问题，该方法独立于受保护记录地固定一个公共编码器和一个有限公共划分树，仅使用编码器的输出；一个动态规划算法利用差分隐私统计量对树进行剪枝、为保留的叶节点分配索引，并从有限公共目录中选取解码器，统计量、预测器、风险上界与训练决策的联合发布满足针对训练记录和评估记录的纯中心化差分隐私。对于每个新输入，所分配的索引在纯本地差分隐私下随机化后再进行解码。利用一个独立的评估样本，该框架可获得现有预测器风险的置信上界以及该族中最小风险的置信下界；对于固定有限池上的二元目标，仅需一次差分隐私评估计数的发布，即可拟合预测器并获得所有成对风险差异的联合置信界。在Covertype数据集上的实验中，作者表明该评估能够提供充分的统计证据，以证明无需在受保护记录上进一步训练即可保留现有预测器，并且独立分析者仅凭已发布的统计量和公共信息即可重新计算最大可获得风险降低量的置信上界，从而验证其低于所要求的降低幅度。

---

## 466. Can We Merge Multiple MLLMs for Comprehensive Earth Observation? A Benchmark of Model Merging in Remote Sensing

**arXiv ID:** 2612.36568 | [PDF](https://arxiv.org/pdf/2612.36568v1)

**作者:** Qingyu Li `[一作]` (The Chinese University of Hong Kong), Lichao Mou `[通讯]` (Technische Universität München)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Domain Adaptation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

鉴于重新训练面向地球观测（EO）的统一多模态大语言模型（MLLM）所耗费的大量计算资源，以及维护多个专用模型所带来的部署开销，本工作首次系统性地研究了参数高效设定下面向地球观测的多模态大语言模型的模型融合问题。作者构建了一个包含12个地球观测图像-语言理解数据集的基准，并将其组织为两组：分辨率集（EO-Res），涵盖从30米到0.01米的六种空间分辨率；以及模态集（EO-Mod），涵盖光学影像、合成孔径雷达影像、红外影像、OpenStreetMap地图、归一化数字表面模型和街景影像六种数据模态。针对每一个基础多模态大语言模型，作者独立微调了12个LoRA适配器，并在三种融合空间（Full、KnOTS和Core）下系统评估了具有代表性的融合技术。研究结果表明，虽然地球观测领域的模型融合是可行的，但其难度明显高于通用领域的模型融合，这提示通过融合实现统一的地球观测模型部署需要审慎考虑具体的融合策略与任务特性。本工作提供了该方向上的首个基准与实证研究，为何时以及如何通过模型融合实现全面的地球观测能力提供了实践层面的洞见。

---

## 467. End-to-End Polynomial-Time Deep Neural Network Construction via Cascaded Layer-Wise Extremum Alignment

**arXiv ID:** 2612.36560 | [PDF](https://arxiv.org/pdf/2612.36560v1)

**作者:** Shengjian Chen `[一作]` `[通讯]` (Sun Yat-sen University), Shengjian Chen (Sun Yat-sen University)

**关键词:** `Machine Learning` `Classification` `Optimization` `Computational Efficiency` `Tabular`

构建无需基于梯度迭代反向传播的深度神经网络这一挑战，通过扩展齐次极值求解器（HES）得以解决——该方法此前仅在输出层实现了确定性多项式时间的权重构造，现被推广至中间隐层。以往在隐层中实现精确极值对齐的尝试，由于下游导数相互耦合，不得不依赖非凸启发式回溯。本文提出的级联逐层HES通过顺序构造多层网络而无需回溯来解决该问题，其做法包括：采用分层课程式阶段设定流形锚点、冻结已求解的前缀层、隔离一个无约束斜率储备池，以及施加线性logit不等式与空间拉普拉斯不等式。该方法保证了精确的零梯度继承，在Two-Moons数据集上梯度范数低于10^-12，在10类UCI数字数据集上约为2.10×10^-15，并在任意网络深度下实现100%的迹平均曲率符号保持。该方法通过超类分组与残差跳跃路径统一了可变隐层宽度情形，推导出层宽可行性的闭式调度方案，并在合成流形与UCI数字数据集实验中展现出100%的确定性收敛、相比启发式回溯最高4.70倍的求解加速，以及55%的峰值层宽缩减。

---

## 468. MedTrace: Step-Verifiable Data and Reinforcement Learning for Medical Image Reasoning

**arXiv ID:** 2612.36561 | [PDF](https://arxiv.org/pdf/2612.36561v1)

**作者:** Yifan Lu `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Imran Razzak `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

基于可验证奖励的强化学习（RLVR）推动了医学视觉-语言模型（Med-VLM）的发展，但仅依赖结果层面的监督使中间视觉推理过程无法得到验证，导致正确答案可能掩盖严重的视觉幻觉，并使错误无法追溯。为解决这一问题，作者提出了MedTrace——一个基于Qwen3.5构建的Med-VLM模型家族，其采用步骤锚定（step-grounded）强化学习进行训练，将每个回答分解为若干阅读步骤（从查看单张图像到识别病灶发现、再到得出结论），依据现有图像标注对每一步进行验证，并仅将奖励归因于真正赢得该奖励的步骤，从而在无需参考推理轨迹的情况下将普通标注转化为过程监督。由于现有标注分散于异构格式之中且很少覆盖多图问题，作者还构建了MedTrace-Data，将这些标注统一为步骤级参考，并合成了多图、多切片以及知识密集型查询，其参考依据在构造过程中即为已知。在扩展至40亿和90亿参数规模并通过MedTrace-Next进一步延伸（后者增加了面向推理的数据筛选以及第二阶段强化学习）后，模型在单图与多图场景下均表现优异：MedTrace-9B在MedFrameQA上达到62.6%，MedTrace-9B-Next在六个基准上取得最高平均分。在相同的第一阶段数据与训练预算下，MedTrace在六基准平均分上比五个答案级和两个步骤级强化学习基线高出1.00至3.14个百分点。

---

## 469. Knowing How to Profile: Difficulty-Adaptive Inference for Reliable User Profiling

**arXiv ID:** 2612.36552 | [PDF](https://arxiv.org/pdf/2612.36552v1)

**作者:** Xinchi Wei `[一作]` (University of Chinese Academy of Sciences), Huawei Shen `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Classification` `Recommendation System` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究用户画像推断这一难题：需要从历史交互中推导用户的多个属性，而这些交互所提供的证据可能处于不同状态——显式呈现、分散于多条消息之中、彼此内部冲突或证据不足——这使得推断难度因用户和属性而异。尽管大语言模型提升了画像推断的效果，但在证据薄弱时仍可能生成貌似合理却缺乏支撑的结论；作者发现，事后设置置信度阈值并不够有效：阈值过严会大幅降低覆盖率，而阈值过松则使选择性风险居高不下。为克服上述问题，作者提出了难度自适应用户画像推断框架（DAUPI），该框架针对每个属性诊断其证据状态，并据此将属性分别路由至直接抽取、证据聚合或冲突验证三条路径，最终在采纳结论时既要求可追溯的证据支撑，又要求经过校准的置信度，同时将无法解决的属性显式标记为"未知"。实验表明，在所评测的各系统中，DAUPI 在选择性准确率与覆盖率之间取得了最高的调和平均值，达到 78.75%，同时其有效正确率也最高。

---

## 470. Not All Rollouts Teach: Contrast and Consensus in Online RL for Video World Models

**arXiv ID:** 2612.36557 | [PDF](https://arxiv.org/pdf/2612.36557v1)

**作者:** Ziyi Zhou `[一作]` (Southern University of Science and Technology), Yi Zhang `[通讯]` (X-Humanoid)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Reinforcement Learning` `Contrastive Learning` `World Model` `Image` `Video` `Multimodality` `Benchmark` `Physics Related`

视频世界模型应当预测场景在给定物理事件作用下如何演化，然而利用自生成推演（rollout）进行在线后训练往往收益有限。作者指出其中缺失的两个要素：推演必须提供可供比较的、具有信息量的替代方案，且学习目标须在由此产生的更新方向上保持一致——作者将这两项要求称为对比性（contrast）与共识性（consensus）。为将二者付诸实现，他们提出了COSMIC（对比采样与多目标共识，COntrastive Sampling and Multi-objectIve Consensus）这一在线强化学习框架，并构建了PhysRL数据集，其中包含1,371条无目标文本的图像—指令条件，将可见的初始状态与指定的物理事件相配对。对于每个条件，COSMIC利用对消式初始噪声对生成结构化的替代未来，分别评估转场正确性与视觉保真度，并采用符号冲突感知NFT优化（SCAN）抑制那些在奖励特定优势上相互冲突的样本；在行为策略锚点处，每一个被保留的SCAN贡献都被证明与两个奖励目标在局部上兼容，而符号冲突的样本沿其NFT方向不存在任何非零的兼容更新。仅使用1.35K训练条件，COSMIC便将Cosmos-Predict2.5-2B在PAI-Bench-G上的总分从81.0提升至82.0、领域分从83.9提升至86.0，在全部六个领域上均有性能提升，同时保持相当的视觉质量，并以1.0个领域分超越官方14B后训练模型。结果表明，当自生成的未来被组织起来以同时提供推演之间的对比性与目标之间的共识性时，它们能够提供有效的监督信号。

---

## 471. Overview of the FinReason Cup 2026 Task 1: Verifiable Financial Chain Reasoning

**arXiv ID:** 2612.36543 | [PDF](https://arxiv.org/pdf/2612.36543v1)

**作者:** Zhuohan Xie `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Preslav Nakov `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computation and Language` `Data-Centric Learning` `Chain-of-Thought` `Text` `Benchmark` `Finance Related`

FinReason Cup 2026 任务一评估系统能否回答金融问题并正确计算出得出这些答案所需的中间量，所使用的 FinChain 问题覆盖 12 个领域的 58 个主题，其预期结果由模板程序确定。组织者发布了 2,900 道带答案的训练题和 290 道带答案的开发题，另有 580 道题用于开发排行榜；928 道测试题被分为两组：580 道公开组题目使用训练数据中已覆盖模板的新输入，348 道隐藏组题目则取自训练中未出现的模板族。在 27 个参赛条目中，最终答案的中位综合得分达 99.23%，推理步骤达 98.87%，其中 24 个条目在两项指标上均不低于 95%。然而，对每个中间步骤单独评分可暴露出仅检查最终答案时无法发现的错误：例如，Standard 基线在全部 348 道隐藏题上都答对了最终答案，但其中 12 道题至少遗漏了一个中间结果。隐藏组上的表现并非一律低于公开组——15 个条目在最终答案上得分更低，而 12 个条目得分更高——这表明模板熟悉度并不能简单地决定难度。在 22 份工作笔记中，参赛队伍描述了诸如依据金融规则检验公式、比较相互独立的实现、变换输入以找出在标注样例上结果一致的公式在何处产生分歧等策略。

---

## 472. Skydive-Neo: An Open-Source Native Full-Duplex Voice Computer-Use Agent

**arXiv ID:** 2612.36607 | [PDF](https://arxiv.org/pdf/2612.36607v1)

**作者:** Qize Yu `[一作]` (XPeng Inc.), Zijian Wang `[通讯]` (XPeng Inc.)

**关键词:** `Sound` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Audio` `Text` `Multimodality`

本文提出了 Skydive-Neo，一款开源的原生全双工语音计算机使用智能体（CUA），旨在应对此类系统训练中的难题：端到端音频微调会削弱语义理解与视觉定位能力，ASR 级联方案必须等待话语结束才能推进且会剥离副语言线索、并在转写错误上产生幻觉，而双主干语音模型则存在音视频时钟撕裂问题。其关键机制在于，沿一条交错的 128K 因果主干，将因果音频适配器与槽位选择性 CrossLink 端口（仅占 VLM 端口的 0.43%，零额外延迟）联合对齐到一个冻结的 27B VLM 上，其依据是：冻结的 VLM 能够反向传播出精确的输入梯度并可充当自身的文本教师，同时连续隐状态得以保留文本中缺失的语音重音与停顿线索，并进一步蒸馏出一个后置的多词元预测（MTP）模块。通过零交叉熵自蒸馏，该系统将跨模态 KL 散度降低了 58.3%，在合成语音的 OSWorld-Verified 上达到 47.50%，接近闭源 Skydive 的表现（约 51.76%，文本输入下为 60.00%），并保持 91.67% 的语音 GUI 准确率与 0.0 像素漂移。在跨 Skydive-12、Skydive-Real-20 与实际 macOS 环境的部署评测中，语音重叠式 MTP 将无损解码从 44.5 TPS 提升至 208.5 TPS（TP=2 时响应 470 毫秒）和 662.6 TPS（TP=8 时语音首词元时延 313 毫秒），为从 CUA 迈向物理智能体开辟了一条零漂移的异步路径。

---

## 473. ROOT: Trajectory-Guided RTL Optimization via Imitation Learning from Synthesis-Selected Rewriting

**arXiv ID:** 2612.36620 | [PDF](https://arxiv.org/pdf/2612.36620v1)

**作者:** Kexin Chen `[一作]` (Nanjing University of Aeronautics and Astronautics), Gang Chen `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Representation Learning` `Graph Neural Network` `Graph` `Sequential` `Benchmark`

基于e-graph的等式饱和是RTL优化的一种标准方法，它通过保持等价的重写来扩展设计空间，但在性能评估方面面临挑战，因为静态代价模型不准确而基于综合的评估开销高昂；与此同时，基于大语言模型的方法可直接生成优化后的设计，却难以保证其正确性与性能。为克服这些局限，本文提出了ROOT，一个以综合为引导的重写轨迹学习框架，将RTL优化重新建模为轨迹预测问题。该框架在综合反馈监督下从e-graph饱和过程中提取高质量重写序列，并将其视为专家示范，编码为位置感知的RTL图表示，进而通过渐进式多阶段模仿学习方案训练异构图神经网络（HGNN）。在推理阶段，ROOT无需e-graph搜索或综合评估即可直接生成优化轨迹，通过执行预测轨迹产生保持等价性的优化RTL。在RTL基准测试上的实验表明，与传统基于e-graph的工作流相比，ROOT将端到端优化运行时间缩短了90%以上，同时取得了与在有限e-graph搜索预算下所找到的最优设计相当的结果质量。

---

## 474. Discovering Recurring Tasks in Language Model Agent Logs by Clustering Execution Traces

**arXiv ID:** 2612.36633 | [PDF](https://arxiv.org/pdf/2612.36633v1)

**作者:** Jorge García-Carrasco `[一作]`, Juan Trujillo `[通讯]`

**关键词:** `Software Engineering` `Classification` `Representation Learning` `Computational Efficiency` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

本研究关注在语言模型智能体的执行日志中识别重复性任务这一难题——此类日志中往往同时混杂着一次性任务和失败尝试，而识别重复任务是将其历史执行过程编译为可复用程序、从而降低成本与延迟的前提条件。作者以 AppWorld 基准为实验平台，在 30 个重复性任务族上系统比较了 15 种轨迹表示方法与 6 种聚类算法。结果显示，采用 TF-IDF 对指令词项加权并结合平均连接（average linkage）的方法，在所有测试的一次性任务比例下均取得了最高的族平均 B-cubed F1 分数 0.954。在一次性请求占比为 40% 的实验中，基于指令嵌入的平均连接方法覆盖了 30 个任务族中的 24 个，由这些聚类编译而成的程序在留出测试运行中通过了 86.9%，接近按已知真实任务族标签分组时所达到的 90.0% 准确率。分组质量与执行准确率呈正相关（Spearman 相关系数 0.359），但值得注意的是，在十四个对比实验中有六个表明，若选择最能准确还原任务族的聚类方法，反而会得到执行准确率更低的编译程序，这说明聚类质量并不总能转化为下游的执行性能。

---

## 475. CMM-Adapter: Cross-Modal Mixture of Adapters for RGB-X Semantic Segmentation

**arXiv ID:** 2612.36613 | [PDF](https://arxiv.org/pdf/2612.36613v1)

**作者:** Jinpeng Chen `[一作]` (Beijing University of Chemical Technology), Shuqiang Jiang `[通讯]` (State Key Laboratory of AI Safety, Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Mixture of Experts` `Multimodality`

本文研究了RGB-X语义分割所面临的挑战：现有的跨模态交互适配器受限于固定的交互策略，难以自适应地捕获跨模态的互补特征。作者提出了跨模态适配器混合框架（CMM-Adapter），该框架借鉴专家混合（Mixture of Experts）思想，是一种参数高效的适配方法，它维护一个轻量级适配器池，并采用模态特定的路由机制来自适应地选择专家，以实现双向的跨模态增强。此外，作者认识到不同模态的相对优势在空间上存在差异，因此引入了一个局部路由网络来执行区域特定的专家选择，从而实现具有局部依赖关系的细粒度融合。CMM-Adapter在广泛的多模态语义分割数据集上取得了最先进或具有竞争力的性能。

---

## 476. EmoWeave: Unified Affective Image Manipulation via Emotion-Aware Understanding and Generation

**arXiv ID:** 2612.36588 | [PDF](https://arxiv.org/pdf/2612.36588v1)

**作者:** Wen Yin `[一作]` (University of Electronic Science and Technology of China), Qingnan Fan `[通讯]` (vivo BlueImage Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Retrieval` `Data-Centric Learning` `Transformer` `Retrieval-Augmented Generation` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

本文提出了统一情感图像操控（Unified Affective Image Manipulation，U-AIM）任务，它在标准情感图像操控的基础上进一步要求语义编辑与外观编辑协同一致地朝向用户指定的目标情感或系统推荐的情感，并显式地对情感增强与情感迁移进行建模。由于通用多模态模型在规划编辑时往往过度依赖已有的视觉线索，作者设计了一种名为异质协同检索增强（Heterogeneous Coordinated Retrieval Augmentation，HCRA）的机制，为协同规划与执行构建专门的监督信号：该机制将来自情感图像数据的情感知识与来自修图数据的真实编辑经验相融合，依据文本描述的状态与情感意图检索相应证据，从而联合构建语义指令与外观指令。基于HCRA，作者构建了用于训练的UAIM-14K数据集以及用于评估规划质量和端到端编辑效果（涵盖推断情感意图与用户指定情感意图两种情形）的UAIMBench基准。作者进一步提出了EmoWeave，这是一个以规划与执行两个解耦阶段进行训练的统一多模态模型。在UAIMBench上的实验表明，EmoWeave在规划质量与端到端编辑性能两方面均优于所评测的统一多模态基线模型及可适用的图像操控方法。代码与数据将予开源。

---

## 477. One Nervous Kernel, One Body: A Neural Regime Switching Optimizer with State-Variable Dynamical Order

**arXiv ID:** 2612.36578 | [PDF](https://arxiv.org/pdf/2612.36578v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Emerging Technologies` `Optimization` `Meta Learning` `Ordinary Differential Equation` `Benchmark`

本文注意到元优化研究几乎未曾借鉴神经动力学——这一为建模大脑智能而建立的显式数学语言，据此提出了 NeRSO（神经状态切换优化器），作为首个内核层面的神经动力学启发式元启发式优化实例。其核心机制是一个统一的主方程，其中惯性质量不再是设计常数而是一个状态变量，由此产生两种可切换的动力学状态——一阶振荡与二阶惯性——分别主导探索与精修。切换由搜索的离散程度内生触发，所有时间尺度均由内核特征值分析导出，逃逸事件则按相位划分。在 CEC2022 基准上，作者给出三方面证据。就性能而言，相较于现象学方法的代表 NPDOA，NeRSO 的精度覆盖率提升 3.5 倍，在同等精度下仅需 20% 的墙钟时间，并位于精度—效率前沿。就必要性而言，作者援引无免费午餐定理论证不存在普遍占优的单一静态内核，并证明没有一种内核能同时应对深谷型与崎岖型地形，二者之间存在 15 个数量级的差距。就可检验性而言，逃逸通道的价值由其相位定价，据此得出的设计推断经受控实验得到验证，而切换时刻——一个可证伪的预测——随地形难度从预算的 1.3% 连续变化至 95.5%，与固定的 60% 形成对比。

---

## 478. DAGL: Direction-Aware Global-Local Modeling for Atmospheric Temporal Super-Resolution

**arXiv ID:** 2612.36570 | [PDF](https://arxiv.org/pdf/2612.36570v1)

**作者:** Siyuan Zhang `[一作]` (Shenzhen Key Laboratory of Internet Information Collaboration, Harbin Institute of Technology), Zhe Wu `[通讯]` (Peng Cheng Laboratory)

**关键词:** `Machine Learning` `Super Resolution` `Restoration` `Time Series` `Physics Related`

大气时间超分辨率旨在从低时间分辨率的端点大气场中恢复中间状态，以实现对天气演变的更精细刻画。作者观察到，中间大气状态既遵循该场所具有的全球演化规律，其局部结构又在结构变化和形态的指向性上呈现区域差异，这表明重建受益于全局-局部联合建模，其中局部交互需以中心-邻域状态关系及相对方向为条件。然而，现有方法在建模中心-邻域交互时通常未显式融合局部状态信息与相对方向，这可能限制其捕捉局部演化方向性变化的能力。为此，本文提出DAGL——一种方向感知的全局-局部建模方法，它通过全局频谱混合捕捉整体演化，借助状态条件化的方向感知局部交互自适应地聚合来自不同方向的邻域信息，并复用所学的方向权重来引导全局-局部校正，从而重建中间大气场。在基于ERA5的6小时端点约束重建实验中，DAGL在所有对比方法中取得最优性能，归一化变量平均纬度加权RMSE较ModAFNO降低了10.5%。

---

## 479. WISP: A Lightweight RAW-to-Watermarked-RGB ISP Toward Secure Rendering Pipelines on Imagers

**arXiv ID:** 2612.36685 | [PDF](https://arxiv.org/pdf/2612.36685v1)

**作者:** Pierre Helas `[一作]` (Universite Grenoble-Alpes), William Puech `[通讯]` (Universite de Montpellier)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Computational Efficiency` `Optimization` `Image`

为应对数字图像版权保护与认证所面临的挑战，特别是传统水印方法在边缘设备上难以兼顾不可感知性、容量、鲁棒性与计算复杂度的问题，本文提出了WISP——一种端到端的RAW域至带水印RGB域处理流程，将图像信号处理与水印嵌入融合为单一的轻量级模型。由于无需专门的水印编码器，WISP仅以1.7万个参数即可嵌入100比特消息，在取得接近基线的渲染质量的同时，PSNR提升0.13 dB、MUSIQ分数变化为-2.58，并对JPEG压缩、噪声和色彩失真表现出良好的鲁棒性。与级联式的ISP-水印处理流程相比，该方法使部署在边缘设备上的参数量减少了100倍，为未来的端侧集成提供了一种切实可行的解决方案。

---

## 480. Simulate, Critique, Refine: VLM-Guided Physical Property Estimation for 3D Assets

**arXiv ID:** 2612.36639 | [PDF](https://arxiv.org/pdf/2612.36639v1)

**作者:** Ruiping Chen `[一作]` (Hong Kong University of Science and Technology), Long Quan `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Data-Centric Learning` `Vision Language Model` `Agentic AI` `Image` `Video` `Text` `Multimodality` `Mesh` `Physics Related`

为三维资产赋予合理的物理属性对于实现逼真的仿真至关重要；尽管视觉语言模型（VLM）能够依据外观估计材质属性，但其一次性预测往往缺乏物理依据。作者提出了一个名为"模拟—评判—精炼"（Simulate, Critique, Refine）的框架：VLM 首先预测初始物理参数并选择一个物理探针（如自由落体、压缩或碰撞），随后查看由此生成的仿真视频，在探针特定的更新约束下修正其估计值，并在迭代循环中选择下一个探针。在包含固定接触摩擦的 113 个 SOPHY 资产上的评估表明，相对于 VLM 的一次性估计，精炼过程使杨氏模量、密度和泊松比的平均标注误差分别降低了 17.4%、9.5% 和 9.7%，相比从随机初始化出发也有误差下降。值得注意的是，八轮不含仿真反馈的纯文本自我反思未能改善这三项平均误差中的任何一项，凸显了视觉仿真反馈对于取得增益的关键作用。

---

## 481. Masked Generative Pretraining Improves Cross-Dataset Transfer in Pixel-Space Diffusion

**arXiv ID:** 2612.36664 | [PDF](https://arxiv.org/pdf/2612.36664v1)

**作者:** Shu Wei `[一作]` (AMAP, Alibaba Group), Xiangxiang Chu `[通讯]` (AMAP, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Computational Efficiency` `Transformer` `Diffusion model` `Contrastive Learning` `Image`

像素空间扩散模型在图像生成领域重新受到关注，但其训练效率仍低于潜空间方法。现有方法通过引入来自干净图像的外部表征来提升效率，而表征一致性训练则提供了一种无需借助现成语义编码器的范式：它通过预训练扩散模型以捕获视觉语义并在不同噪声层级之间对齐表征。然而，该方法依赖于结合人工设计数据增强的对比学习，这会强加预设的不变性，从而可能限制模型向与预训练流形存在显著差异的下游分布的迁移能力。为克服这一局限，作者提出了掩码像素空间生成式预训练（MPG），这是一个以掩码图像建模为基础的无增强框架，它训练编码器恢复被掩蔽的图像区域，并在不同噪声层级之间对齐预测结果。在相同的模型架构与微调设置下，MPG在七个下游数据集上取得了更优的生成性能，同时在ImageNet-256上保持了具有竞争力的生成质量。进一步的分析表明，MPG对人工设计增强的不变性较弱，并在下游微调过程中更好地保留了其预训练表征的几何结构，这表明掩码生成式预训练是训练像素空间扩散模型的一种实用替代方案。

---

## 482. Grounding Visual Evidence for Long-Range Language-Conditioned Navigation

**arXiv ID:** 2612.36646 | [PDF](https://arxiv.org/pdf/2612.36646v1)

**作者:** Yufei Zhang `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Changhao Chen `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Robotics` `Retrieval` `Compression` `Depth Estimation` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Text` `Multimodality`

长距离语言条件视觉导航（LCVN）要求具身智能体遵循自然语言指令，跨越数百米的环境进行导航，然而基于拓扑的方法依赖视觉外观来完成目标检索、地图构建与导航，在长距离场景下表现不佳，原因在于相似地标会造成检索混淆、视觉上冗余的观测可能恰恰包含指令关键信息，而外观变化会导致航路点误差不断累积。为应对这些挑战，作者提出了GRONav，一个统一的、基于拓扑的落地导航框架，它通过将检索落地于动作与轨迹上下文、将地图压缩落地于语义组合、将导航落地于从单目深度中蒸馏出的几何结构，使视觉证据具有决策针对性。在CARLA仿真器及真实四足机器人上开展的实验表明，相较于强基线方法，GRONav在检索准确率、导航成功率与鲁棒性方面均取得一致提升，同时在所比较方法中保持最低的推理延迟。具体而言，GRONav实现了91.7%的目标检索准确率，将拓扑规模缩减68.0%，并在跨度为60至200米的任务上将真实环境导航性能提升超过25.0%。

---

## 483. Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing

**arXiv ID:** 2612.36752 | [PDF](https://arxiv.org/pdf/2612.36752v1)

**作者:** Wenxuan Zhao `[一作]`, Kaiqi Huang `[通讯]`

**关键词:** `Computation and Language` `Knowledge Distillation` `Computational Efficiency` `Compression` `Optimization` `Supervised Fine-Tuning` `Vision Language Model` `Video` `Multimodality` `Sequential` `Benchmark`

主动式视频助手需要在每一步决定是作出回应还是保持沉默，而一个关键挑战在于：当某一事件看似即将发生却最终并未发生时，助手可以通过忽略不断变化的证据来实现完美的二分类标签准确率。为解决这一问题，作者提出了"准备承诺"（Prepare to Commit，P2C）方法，这是一种四状态控制器，它在原有的"回应/沉默"二元选择基础上增加了两个中间状态：准备回应和取消该准备。其训练方法将监督微调与同策略自蒸馏（on-policy self-distillation，OPSD）相结合，其中四状态目标标签是根据复核后的证据以及学生模型自身的动作历史重新计算的，这些目标标签在蒸馏过程中用于指导样本筛选和教师反馈。P2C-OPSD 在所评估的全部八项时序指标上均优于继续监督微调，在连续评估设置下，LiveProBench 事件敏感度提升 2.92 分，Omni-MMI 主动提醒提升 8.00 分，IPI Bench 主动时序提升 0.82 分。此外，状态引导压缩与直接动作解码使控制器推理的中位延迟相比全窗口推理降低了 31.7%。

---

## 484. Compact Visual Guidance: Efficient Multimodal Skills for Laboratory Perception

**arXiv ID:** 2612.36730 | [PDF](https://arxiv.org/pdf/2612.36730v1)

**作者:** Feifei Chen `[一作]` (Central South University), Alex Jinpeng Wang `[通讯]` (Central South University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Multimodality` `Benchmark`

自动驾驶实验室需要能够识别操作者动作与细胞状态的视觉感知系统，而通用视觉-语言模型往往无法捕捉此类判断所需的细粒度、与具体实验方案相关的线索。虽然针对特定任务的视觉示例可以作为一种免训练的补救手段，但将其作为独立图像提供会带来可观的输入开销。为此，本文提出了紧凑视觉引导（Compact Visual Guidance，CVG），它是一种输入高效的多模态技能，通过网格排布、分辨率缩放和分页数量上限，将带标注的视觉参考组织为紧凑且可复用的页面；这些页面针对每项技能仅构建一次，且与具体查询无关，可在后续查询中重复使用。在四个实验室感知基准上的实验表明，CVG 在多种模型-数据集组合设置下大幅降低了输入词元用量，同时获得了更高的识别准确率；不过进一步的分析也显示，参考图像的呈现方式会以依赖具体模型的方式改变类别预测倾向，这凸显出视觉参考的呈现方式是实验室感知中构建高效、可复用多模态技能的一个重要设计维度。

---

## 485. NeuroVQA: Brain-Inspired Multimodal Proof Magnification for Knowledge-Based Visual Question Answering

**arXiv ID:** 2612.36725 | [PDF](https://arxiv.org/pdf/2612.36725v1)

**作者:** Qirui Wang `[一作]` (Xi'an Jiaotong University), Shanmin Pang `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了基于知识的视觉问答（KB-VQA）所面临的挑战，该任务要求多模态大语言模型（MLLMs）将细粒度的视觉证据与外部知识进行整合。作者通过实证分析发现，在参数冻结的多模态大语言模型中，注意力对文本证据和视觉证据的定位在解码器深度上呈现出系统性的差异——文本信号在中后层达到峰值，而视觉信号的峰值出现得更晚。借鉴皮层放大（cortical magnification）这一概念，他们提出了NeuroVQA，一种无需训练的推理方法，该方法利用经验证的最适配各模态的层中的注意力来标注重要句子，并自适应地放大与查询相关的图像区域，同时保留完整的文本上下文和视觉视野。在Encyclopedic-VQA和InfoSeek基准数据集上使用Qwen3-VL和InternVL-3.5作为骨干模型所进行的实验表明，NeuroVQA相较于强大的检索增强基线方法取得了一致的性能提升。

---

## 486. Generalizable Hip Exoskeleton Control for Community Ambulation via Sim-to-real Reinforcement Learning and Online Optimization

**arXiv ID:** 2612.36710 | [PDF](https://arxiv.org/pdf/2612.36710v1)

**作者:** Zenian Liang `[一作]` (Lingnan University), Chenglong Fu `[通讯]` (Southern University of Science and Technology)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Biomedical Data` `Time Series`

为应对社区步行过程中外骨骼辅助有效性所面临的挑战——不同运动模式下机械能需求各异且模式频繁切换使控制复杂化——本文提出了一种融合仿真到现实强化学习与高效在线优化的框架，以实现具有泛化能力的髋关节外骨骼控制。该方法首先在肌肉骨骼仿真环境中，利用一种能够同时调节机械能输出与吸收的能量感知奖励函数，学习五种针对不同运动模式的外骨骼控制策略；随后通过带成对扰动的局部二次评价函数，利用有限的真实行走数据对这些预训练策略进行优化。接着，通过一个门控网络将优化后的各专家策略进行融合，构成复合控制策略，并在混合地形行走数据上进一步调优。实验结果表明，与两种基线控制器相比，优化后的复合策略能够提供自适应辅助，并在运动模式切换过程中将扭矩变化率分别降低了28.7%和35.4%。五名健康受试者的受试者实验进一步验证，在社区步行过程中净代谢率平均降低了5.25%。

---

## 487. ISCMark: Semantic-Guided Watermarking for Proactive Deepfake Forensics in Image Semantic Communication

**arXiv ID:** 2612.36707 | [PDF](https://arxiv.org/pdf/2612.36707v1)

**作者:** Chunzhou Tu `[一作]` (Xinjiang University), Zhiqing Guo `[通讯]` (Xinjiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Adversarial Attack` `Compression` `Auto Encoder` `Image`

为弥补现有主动取证方法面向传统图像传输设计而不适用于图像语义通信（ISC）这一不足，本文提出了ISCMark，一种面向ISC中主动式深度伪造取证的端到端语义引导水印框架。该框架包含三个关键机制：对抗性语义重建（ASR）机制，利用重建代理模拟ISC传输过程，并引导编码器将水印嵌入语义相关特征中，从而提升对语义传输失真的抵抗能力；取证恢复约束（FRC）机制，增强水印在ISC传输后抵御深度伪造篡改的鲁棒性；以及选择性梯度传播（SGP）策略，在训练初期将近似雅可比矩阵的重建代理近似为单位矩阵，以降低反向传播开销。在四种ISC系统和四种深度伪造技术上的实验表明，ISCMark在同时应对语义传输失真和后续深度伪造篡改方面均优于当前最先进的取证方法，且保持了视觉不可感知性，显示出其在未来ISC赋能的6G网络中用于主动取证的广阔前景。

---

## 488. DRAFT-Solver: Dynamic spaRse Attention via node draFTing

**arXiv ID:** 2612.36698 | [PDF](https://arxiv.org/pdf/2612.36698v1)

**作者:** Francesco Pio Ramunno `[一作]` (Sony Europe Ltd.), Lorenzo Servadei `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Ordinary Differential Equation` `Mesh` `Graph` `Physics Related`

本文研究了在非结构化大规模网格上为稳态偏微分方程学习代理模型这一难题：其中相关的相互作用可能跨越整个计算域，而准确的预测往往只需在局部的、任务相关的区域内进行额外计算。现有方法存在局限：稠密注意力虽能捕捉长程依赖，但在大规模离散化下变得难以承受；而稀疏与多尺度方法通常依赖几何或物理先验来规定在何处进行细尺度处理。为克服这些局限，作者提出了 DRAFT-Solver，一种双尺度架构，它通过结合经由软构造的潜在（latent）token 实现的全局信息交换，以及在经学习得到的固定预算节点子集上进行的细粒度自注意力，直接从数据中学习其计算资源的分配方式，其中 token 路由与节点选择均以端到端方式训练，无需预设的表面区域或人工指定的掩码。在涵盖二维与三维空气动力学、半导体器件仿真以及生物分子静电学的多项基准测试中，DRAFT-Solver 相较于基于图的方法、基于神经算子的方法和基于 Transformer 的基线模型，取得了具有竞争力或更优的性能。

---

## 489. FAQC-DETR:Foreground Prior-Guided Asymmetric Query Competition for Maritime Small Object Detection

**arXiv ID:** 2612.36696 | [PDF](https://arxiv.org/pdf/2612.36696v1)

**作者:** Chenfei Hou `[一作]` (Beihang University), Tianshi Xu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Transformer` `Image`

为解决海洋环境中因背景杂波产生强视觉响应而导致小目标漏检的问题，研究人员提出了FAQC-DETR，即一种前景先验引导的非对称查询竞争检测Transformer。该方法通过将局部嵌入与背景原型进行模糊度加权匹配来构建软前景先验，使视觉响应较弱的目标能够竞争有限的查询槽位，同时保留所有图像区域。为降低该先验偏向杂波或遗漏与周围水体相似目标的风险，引入了一种非对称查询竞争机制：先验值超过均值的位置候选点获得一个有界增益，且该增益随视觉置信度的升高而递减，而其余所有位置则保留其原始得分。此外，还提出了一种轻量级多尺度融合方式来更高效地构建解码器的完整特征记忆。在SeaDronesSee和TinyWOD数据集上的实验表明，FAQC-DETR在关键检测指标上优于当前最先进的方法，同时计算成本更低，实地试验也验证了其在强背景杂波条件下实现有效实时检测的能力。

---

## 490. Event-CFAR: Background-Adaptive Event Denoising via Constant False Alarm Rate Detection

**arXiv ID:** 2612.36695 | [PDF](https://arxiv.org/pdf/2612.36695v1)

**作者:** Yunze Xiao `[一作]` (Northeast Normal University), Jinchen Jiang `[通讯]` (Changchun Institute of Optics, Fine Mechanics and Physics, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Data-Centric Learning` `Time Series` `Sequential` `Benchmark`

事件相机具有高时间分辨率和高动态范围，但背景活动（BA）噪声会削弱下游视觉任务的可靠性，尤其因为背景噪声的统计特性可能随时间、场景和极性而变化，导致固定阈值要么保留过多噪声，要么滤除有效事件。针对这一问题，作者提出了 Event-CFAR，一种基于恒定虚警率原理的背景自适应去噪方法。该方法引入了 P-count 这一极性感知的双向统计量，通过统计短时过去与未来时空邻域内同极性事件的数量来度量局部支持度，并据此在当前背景状态下估计背景噪声假设下 P-count 的分布，从而生成以时间块和事件极性为条件的整数阈值。通过在每个时间块内分别估计正、负背景活动状态，该方法能够跟踪时间变化并刻画与极性相关的噪声特性，从而减少阈值失配，适应不同的噪声水平和极性分布。作者还构建了 BA-Shift，一个包含噪声强度时间变化及噪声极性分布偏移的受控评估数据集。实验表明，仅使用单一参数配置，Event-CFAR 在均匀的和随时间变化的背景活动噪声下都能在噪声抑制与事件保留之间保持稳定的平衡，并对受控的极性分布偏移保持稳健。

---

## 491. Spatio-Temporal GraphSAGE Framework for Generalizable Power Grid Representations

**arXiv ID:** 2612.36724 | [PDF](https://arxiv.org/pdf/2612.36724v1)

**作者:** Liana Toderean `[一作]` (Technical University of Cluj-Napoca), Ionut Anghel `[通讯]` (Technical University of Cluj-Napoca)

**关键词:** `Machine Learning` `Representation Learning` `Graph Neural Network` `Graph` `Time Series`

为满足基础电网模型对可泛化表征的需求，本文提出了一种异构图SAGE框架，该框架通过结合时序行为、物理属性以及经由边消息传递获取的电网拓扑上下文来学习电网元件的表征token。该模型采用多目标联合训练以促使形成通用表征，并在多时段预测与状态估计任务上进行了评估。在两个ACTIVSg电网上的实验表明，该模型在多数情况下能够取得与任务专用基线相当的性能，同时支持零样本迁移至未见过的电网。结果提示所学表征可跨任务、跨拓扑加以应用，但作者指出，其在未见电网上的表征质量仍需进一步证据支持。

---

## 492. AGENTGUARD: Authenticated Delegation and Just-in-Time Policy Synthesis for Securing LLM Agents

**arXiv ID:** 2612.36688 | [PDF](https://arxiv.org/pdf/2612.36688v1)

**作者:** Radouane Bouchekir `[一作]` (fortiss GmbH), Dian Balta `[通讯]` (fortiss GmbH)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

当前代表用户通过外部工具行动的大语言模型智能体依赖冒充用户身份的传递性凭证，既不提供智能体身份，也缺乏可验证的委托记录，从而在认证与任务级授权之间形成鸿沟；在间接提示注入攻击下，这一鸿沟尤其容易被利用——攻击者通过不可信内容中植入的指令操控智能体行为，而凭证始终保持有效。AgentGuard 将认证与任务级授权相分离，并在智能体模型之外同时强制执行二者：经认证的委托为智能体确立常设权限，而即时策略合成则通过从运营方定义的授权分类体系中选取相应条目，将该权限收窄至当前任务，随后在答案集规划（answer set programming）中对所得策略进行形式化验证以核查其安全性质，并在任何行动受治理之前借助验证链（chain-of-verification）对每个请求逐一检查。与那些要求模型自身检测注入指令的防御方法不同，AgentGuard 从不进行内容分类。在 AgentDojo 基准上针对六种大语言模型的评估表明，AgentGuard 将工具边界处基准注入攻击的成功率降至接近于零，同时使受攻击时的效用以及良性场景下的效用与未设防御的智能体相差不足一个百分点；不过，该强制执行层使回合耗时增至原来的 5.6 倍，智能体的上下文规模增长约 14%。

---

## 493. Network System Forecasting Despite Topology Perturbation

**arXiv ID:** 2612.36648 | [PDF](https://arxiv.org/pdf/2612.36648v1)

**作者:** Ramzi Dakhmouche `[一作]` (Institute of Mathematics, École Polytechnique Fédérale de Lausanne), Hossein Gorji `[通讯]` (Computational Engineering Lab, EMPA)

**关键词:** `Social and Information Networks` `Computational Efficiency` `Optimization` `Stochastic Differential Equation` `Ordinary Differential Equation` `Graph` `Time Series`

本文研究了大型网络动力系统在底层拓扑受到随机扰动（源于部分观测、测量噪声或结构破坏）影响时节点状态预测所面临的难题。作者考察了拓扑经历随机边扰动的网络上的动力学可预测性，并针对支撑在低维子空间上的动力学，在Bernoulli边扰动和Gaussian边扰动两种情形下识别出大网络极限中的三种不同状态：当扰动水平衰减速度快于1/n（n为节点数）时，受扰动轨迹在期望意义上收敛于未受扰动的轨迹；在1/n量级的临界尺度上，偏差保持有界；而当扰动尺度超过该临界值时，偏差与零保持有界距离。基于这一理论分析，作者提出了一种预测方案：通过贝叶斯核心子（Bayesian coreset）约简从网络轨迹中选取一小组代表性节点，对约简后的状态进行时间演化，再将其映射回完整网络；并证明节点选择的均方误差至多随拓扑噪声方差线性增长。在真实交通网络、Barabási–Albert网络和社交网络上的数值实验表明，该方案在拓扑不确定性下仍保持稳健，取得了具有竞争力的预测精度，同时显著降低了计算成本。

---

## 494. How Quiet is an Ant Pissing on Cotton? Metaphor, Creativity and Semantic Emergence in J-Space

**arXiv ID:** 2612.36712 | [PDF](https://arxiv.org/pdf/2612.36712v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文通过引入J空间——一种近期在大语言模型中被识别出的潜在工作空间——来回应当前关于隐喻是基于映射还是涌现的理论争论，并将其作为一个新颖的研究平台，用以考察隐喻如何创造性地生成意义，而非仅仅将源域的既有属性映射到目标域。通过对若干文学隐喻的深入分析，作者分别考察了隐喻的源域与目标域各自单独激活的概念以及二者组合时激活的概念，并将其与完整隐喻所激活的概念进行对照，从而为利用J空间研究文学隐喻涌现属性这一做法提供了具有示范意义的概念验证。本文的贡献包括：指出为理解大语言模型内部计算而开发的可解释性工具可应用于隐喻分析、展示了此类工具的具体使用方法，并提出了一种名为"隐喻剩余"（metaphorical residue）的新指标，用以量化隐喻语义涌现的程度。作者明确表示，该研究在性质上属于探索性研究，范围亦有限，仅涉及少量文学隐喻。

---

## 495. Rethinking Directional Constraints in Continual Learning through Spectral Capacity

**arXiv ID:** 2612.36720 | [PDF](https://arxiv.org/pdf/2612.36720v1)

**作者:** Longhua Li `[一作]` (Southeast University), Xin Geng `[通讯]` (Southeast University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Sequential`

本文研究了基于子空间的持续学习方法中看似矛盾的方向约束问题：一些方法将各任务的更新隔离在正交子空间中以减少干扰，而另一些方法则鼓励子空间共享以促进迁移。作者观察到，尽管这些设计相互对立，但两类方法却呈现出相似的更新谱模式，且与无约束微调存在显著差异。为了分离出谱层面的作用，作者将每种方法的方向约束替换为一种训练时约束，使其匹配从该方法更新中记录下来的谱，同时不对更新方向施加任何限制，结果发现这种仅针对谱的干预能够匹配甚至超越原有的方向约束方法。他们进一步发现，精确匹配完整的谱并非必要：仅通过训练因子（如LoRA秩）的简单调度来控制更新的谱容量（以谱能量和有效秩来度量），即可显著提升持续学习性能。基于这一洞见，作者提出了SPAR（用于自适应秩的谱探测）方法，该方法利用少量探测性更新来估计每个任务对更新谱容量的需求，并据此分配相应的LoRA秩，在多种基准上取得了具有竞争力乃至优越的性能，而无需精巧的方向约束或辅助机制。

---

## 496. Removing Shortcuts Is Not Enough: Auditing Graph Reasoning

**arXiv ID:** 2612.36721 | [PDF](https://arxiv.org/pdf/2612.36721v1)

**作者:** Farizeh Aldabbas `[一作]` (University of Bonn), Rafet Sifa `[通讯]` (University of Bonn)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Data-Centric Learning` `Graph Neural Network` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Graph` `Text` `Benchmark`

本文研究了当更简单的规则即可恢复标签时，推理基准的准确率如何高估其意图考察的能力：作者对合成的受控链式追踪（Controlled Chain-Following, CCF）任务在任务有效性、习得（acquisition）与受控外推三方面进行了审计，并在已发表的NLGraph图基准的一个探索性子集上单独检验了标签充分性。在原始CCF任务中，由于目标实体是唯一只出现一次的实体，一条无需参数、无需沿任何边行走的计数规则即可达到100%准确率；而破坏这一计数线索的干扰项探针使检查点准确率降至21%–50%。在一个排除了仅靠计数求解的受控两跳任务上，学习式绝对位置编码与旋转位置编码（RoPE）在全部五个随机种子下都成功习得了该任务；在更大的任务上，辅助边监督将学习式编码的习得通过次数从2/5提升至5/5，将RoPE从4/5提升至5/5，但在图规模与节点位置固定的情况下，准确率仍从查询距离为2时的接近100%下降至距离3–4时的24%–32%；对这些匹配消融检查点的事后分析发现，在这些距离上辅助损失并未带来可靠的外推收益，而将编码器深度加倍有助于学习式位置编码，却使RoPE性能急剧下降。在NLGraph连通的环检测子集上，节点数与边数即可恢复全部191个测试标签——这是一种有效的算法捷径而非标注缺陷——而将词元预算提高四倍虽消除了大部分大模型输出截断，却仍使逐步推理准确率接近常数答案基线。同样的两个大模型在CCF任务上还表现出强烈的提示词敏感性：在距离4处，逐步推理准确率为82%–96%，而直接作答准确率仅为1%–25%。这些结果共同凸显了在解读基准分数时，必须区分任务有效性、习得、外推与评测协议。

---

## 497. BASH@GermEval Shared Task 2026: Transformer Ensembles for German Harmful Content Detection in Social Media

**arXiv ID:** 2612.36733 | [PDF](https://arxiv.org/pdf/2612.36733v1)

**作者:** Max Krüger `[一作]` (FH Aachen University of Applied Sciences), Stephan Bialonski `[通讯]` (FH Aachen University of Applied Sciences)

**关键词:** `Computation and Language` `Classification` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文探讨了德语社交媒体中有害内容检测所面临的挑战，其中行动呼吁（C2A）、攻击自由民主基本秩序（DBO）、暴力相关内容（VIO）以及诽谤性违法内容（DEF）等类别往往以间接且含糊的方式表达。作者介绍了 BASH 团队针对 GermEval 2026 社交媒体有害内容检测共享任务所采用的方法，即对 ModernGBERT、Qwen2.5-7B、GBERT-Large 和 LLäMmlein-1B 等模型进行微调，并结合集成方法与面向任务的词汇特征。他们在四个类别上取得的最佳宏平均 F1 分数分别为：C2A 0.88、DBO 0.65、VIO 0.45、DEF 0.79，其中 VIO 类别的分类难度明显更高。作者认为，对具备德语能力的 Transformer 模型进行微调并加以集成，为该任务提供了一种切实可行的策略，但各类别之间存在的显著性能差距也表明，某些类型的有害内容仍比其他类型更难检测。

---

## 498. More transparency on transparent image classification models

**arXiv ID:** 2612.36682 | [PDF](https://arxiv.org/pdf/2612.36682v1)

**作者:** Robin Pujol `[一作]` (University of Toulouse), Ronan Sicre `[通讯]` (University of Toulouse)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Image`

本文研究了用于图像分类的基于概念的可解释设计模型（即透明模型），重点关注基于部件或原型的方法，这类方法的决策依赖于一个简短的潜在向量，该向量聚合了称为"部件"的潜在概念的得分，这些部件由图像的空间区域激活，并可通过解释来理解模型的决策。由于现有的透明模型之间不易比较，作者提出了一个统一的框架，该框架具有可互换的主干网络、部件提取方法以及多种正则化方式，从而能够对架构设计和约束选择进行系统性比较。作者在该框架内对不同配置就准确率进行了评估，并额外提出了若干受可解释人工智能领域启发的可视化方法和评价指标，以量化所学部件的可解释能力。该框架还支持新颖的部件提取方法和约束，包括一种基于区域的部件学习方法，以及二元或三元部件激活机制，旨在简化对模型决策的理解。

---

## 499. Relational Hyperevent Stochastic Blockmodels for Temporal Hypergraphs

**arXiv ID:** 2612.36675 | [PDF](https://arxiv.org/pdf/2612.36675v1)

**作者:** Kazuki Nakajima `[一作]` `[通讯]` (Tokyo Metropolitan University), Kazuki Nakajima (Tokyo Metropolitan University)

**关键词:** `Social and Information Networks` `Representation Learning` `Graph Neural Network` `Graph` `Time Series`

时序超图能够自然地刻画交互涉及两个以上实体并随时间展开的复杂系统。关系超事件模型（RHEM）用于估计高阶交互如何依赖于先前的交互，例如三元闭合——即与同一第三实体交互过的节点彼此发生交互的倾向——然而交互实体之间可能共享未被记录的上下文（如班级），从而混淆对历史效应的估计。为解决这一问题，作者提出了关系超事件随机块模型（RHE-SBM），该模型在RHEM的基础上引入了从事件中估计得到的节点潜在块，从而可以考察在考虑此类块结构后历史效应如何变化。在含有块结构但不存在三元闭合的合成数据上，标准RHEM会虚假地估计出三元闭合效应，而RHE-SBM则能近乎准确地恢复真实的块结构与系数。在许多实证数据集上，潜在块显著改善了对后续事件的预测，同时估计出的三元闭合效应有所减弱，不过大多数历史效应仍保持其符号不变。这些发现表明，RHEM所估计的历史效应（尤其是三元闭合）可能部分反映了潜在的块结构，因此作者建议在解释模型结果之前，先对含块与不含块的RHEM进行比较。

---

## 500. Title Anchors Help, Tested Co-occurrence Edges Do Not: A Component Analysis of LLM-Free Entity Graphs on Wikipedia Multi-Hop Benchmarks

**arXiv ID:** 2612.36692 | [PDF](https://arxiv.org/pdf/2612.36692v1)

**作者:** Yawar Azad `[一作]` `[通讯]` (Government College of Engineering and Technology), Yawar Azad (Government College of Engineering and Technology)

**关键词:** `Computation and Language` `Retrieval` `Explainability and Interpretability` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

本研究考察了在不使用大语言模型（LLM）的篇章—实体图中，哪些组成部分能够提升多跳问答的检索效果——该图由命名实体提及构建，并以稠密种子节点为起点进行个性化PageRank遍历——同时评估了用于边筛选的主题条件共现零假设。测试在简化的全零假设合成语料上进行，名义错误发现率（FDR）设为0.10；随后在3,000个此前已评估的问题上调定一种配置，并以加密哈希方式固定，之后在2WikiMultiHopQA、HotpotQA和MuSiQue开发集中的3,000个新问题上仅运行一次，并在MultiHop-RAG新闻数据（其篇章未以实体命名）上进行了迁移测试。共现零假设在多种条件下均未能控制FDR：直接代入时为0.33，主题数设定错误时为0.18–0.22，文档重复时为0.95。个性化PageRank游走将宏平均Recall@5从70.3提升至80.4（+10.08个百分点，95%置信区间[9.23, 10.92]），在所有数据集上均有增益，优于稠密检索与BM25的混合方法以及随后运行的LinearRAG；标题锚定（即将实体提及链接到以该实体命名的篇章）带来4.27个百分点的提升，而实体—实体共现边对Recall@5的影响仅为可忽略的−0.16个百分点。在使用7B开源阅读器时，精确匹配率从34.2升至40.6。然而，在新闻迁移测试中，游走反而使Recall@5下降了3.32个百分点，且BM25是最强的方法，这表明无LLM的实体游走之所以在实体命名语料上有效，是同时通过游走和标题锚定实现的，但并不构成对稠密检索的普遍性改进。

---

## 501. ProCon: Visualizing Argument-Based Group Preferences for Decision Support

**arXiv ID:** 2612.36672 | [PDF](https://arxiv.org/pdf/2612.36672v1)

**作者:** Sebastian Lubos `[一作]` (Graz University of Technology), Jeremias Fuchs `[通讯]` (Morgendigital GmbH)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文聚焦于集体决策中理解群体偏好细粒度结构的难题：利益相关者往往通过自由文本论述表达支持或反对，而传统的投票聚合方法无法揭示其中的深层结构。作者指出，立场相似的个体（例如同样反对某一拟议方案）其背后的关切可能存在根本性差异，若缺乏对这些差异的洞察，决策者便可能错失调整方案以更好兼顾多元诉求的机会。为此，作者提出了交互式系统 ProCon，该系统利用大语言模型对原始利益相关者论述进行分析，建模并可视化群体偏好结构，明确呈现共识、分歧与少数立场所在区域，从而帮助揭示群体内部的隐藏偏好轮廓，同时通过不披露个体偏好信息来保护个人隐私。一项被试间用户研究验证了 ProCon 在辅助偏好理解方面的可行性。

---

## 502. Co-Optimizing Watermarking and RAWtoRGB Rendering

**arXiv ID:** 2612.36671 | [PDF](https://arxiv.org/pdf/2612.36671v1)

**作者:** Pierre Helas `[一作]`, William Puech `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Safty and Privacy` `Generation` `Convolutional Neural Network` `Image`

本文提出了一种协同优化框架，用于在RAW到RGB的渲染过程中嵌入水印，利用图像信号处理（ISP）流水线中固有的风格自由度。该方法并未将水印嵌入视为独立的后期处理步骤，而是将其直接集成到渲染阶段，以改善不可见性与鲁棒性之间的权衡。该方法将预训练的深度学习紧凑ISP模型（SYENet和GRENet）与已有的水印嵌入方法（StegaStamp和Invisible Mark）相结合。在所选模型上进行的仿真实验表明，该方法能够减轻视觉伪影，实现最高+1.82 dB的PSNR、+9.3的MUSIQ以及−0.95的CIEDE2000，同时在面对JPEG压缩、裁剪、旋转及组合攻击等与模型相关的攻击时保持消息比特的准确性。作者报告称，除保持水印完整性外，该协同优化方法相比基线方法还定性提升了渲染性能，同时维持甚至增强了鲁棒性，为从原始数据生成安全、高质量图像提供了整体解决方案。

---

## 503. Mean-Normalized Spatial Learning for Cross-Technology IR-Drop Prediction

**arXiv ID:** 2612.36650 | [PDF](https://arxiv.org/pdf/2612.36650v1)

**作者:** Hyunsuk Lee `[一作]` (Sogang University), Taigon Song `[通讯]` (Kyungpook National University)

**关键词:** `Hardware Architecture` `Domain Adaptation` `Anomaly Detection` `Convolutional Neural Network` `Image`

为新技术节点生成静态IR-drop（电压降）标签通常需要进行物理实现和电源网格分析。为解决这一问题，本文提出了均值归一化空间网络（Mean-Normalized Spatial Network，MNS-Net），该方法通过校正一个假想的IR-drop参考值来估计有源区的平均电压降，其空间网络将每个位置的电压降预测为该均值的倍数。该方法的评估方式是：将在5-nm模型上训练得到的模型不经重新拟合，直接应用于训练所用两类电路家族的3-nm实现。在跨12个版图布局的59个RedHawk标注配置上，MNS-Net在三个训练随机种子的平均表现下取得了2.023 mV的平均绝对误差和0.850的热点F1分数，在两项指标上均优于五种经过适配的基线方法。此外，研究发现热点细化步骤能够改善对每颗芯片最高电压降区域的检测效果，但代价是电压误差有所增大。

---

## 504. Right Tool for the Right Task: Detecting Emotive Deepfakes using Emotive Features

**arXiv ID:** 2612.36670 | [PDF](https://arxiv.org/pdf/2612.36670v1)

**作者:** Magdalena Gołębiowska `[一作]` (Wroclaw University of Science and Technology), Piotr Syga `[通讯]` (Wroclaw University of Science and Technology)

**关键词:** `Sound` `Classification` `Anomaly Detection` `Representation Learning` `Safty and Privacy` `Transformer` `Contrastive Learning` `Audio` `Benchmark`

近年来，语音合成技术的进展已能够生成高度逼真且富有情感表现力的语音，这给依赖副语言线索（如情感状态）来调整自身应答的基于语音的智能用户界面（IUI）带来了挑战，因为人工生成或被篡改的线索可能导致下游组件依据误导性信息进行工作。目前，富有情感表现力的语音深度伪造检测仍未得到充分研究。为解决这一问题，作者提出了一种轻量级融合架构，将自监督学习得到的语音表征与面向情感的嵌入相融合，仅需单一训练阶段，即在冻结的编码器之上优化一个融合层和一个分类头。在EmoSpoof-TTS基准上，该方法采用简单的拼接式融合取得了8.27%的等错误率（EER）。在EmoFake基准上，协同注意力融合将EER降至：英译英1.59%、中译中0.53%、中译英2.52%、英译中1.20%，展现出强大的域内与跨语言鲁棒性，并在中译中场景下相比此前最先进方法实现了47.77%的EER相对降低。这些结果表明，情感感知融合是情感深度伪造检测的一种有效且可扩展的方法，有望作为基于语音的IUI系统的真实性验证层。

---

## 505. Joint Sampling and Grouping Optimization for Blue-Noise Ambient Occlusion with Occlusion-Point Reuse

**arXiv ID:** 2612.36645 | [PDF](https://arxiv.org/pdf/2612.36645v1)

**作者:** Haojie Jin `[一作]` (Peking University), Sheng Li `[通讯]` (Peking University)

**关键词:** `Graphics` `Optimization` `Computational Efficiency` `Image`

遮挡点复用通过在相邻像素间共享已追踪的遮挡体来提升光线追踪环境光遮蔽的采样效率，但由此产生的相关性会引发块状伪影，即使输入采样已具备蓝噪声特性，这些伪影在降噪后仍会残留。为解决该问题，本文提出一种蓝噪声生成方法，联合优化采样点集布置与像素分组，其依据在于：复用后的噪声既取决于完整共享采样集合之间的相似性，也取决于共享这些集合的像素的空间排布。方法在环境光遮蔽采样域中依据共享集合相似度构建空间能量与时间能量，并通过交替进行取值交换与分组交换加以最小化，所得资源离线生成，可被现有复用估计器直接调用而无需修改。与采用时空蓝噪声的固定分组复用相比，该方法减少了块状伪影、降低了感知误差并产生更干净的降噪结果；相机运动对比显示，无论是否启用时间累积，可见闪烁均更少。这些改进在相同的主光线预算下取得，且环境光遮蔽通道的GPU开销相当。

---

## 506. Measuring and Improving Sparse Autoencoder Monosemanticity

**arXiv ID:** 2612.36745 | [PDF](https://arxiv.org/pdf/2612.36745v1)

**作者:** Yunhang Yao `[一作]` (Renmin University of China), Jiaqi Weng `[通讯]` (Alibaba Group)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Auto Encoder` `Contrastive Learning` `Text`

稀疏自编码器（SAE）在机制可解释性研究中被广泛用于将大语言模型的稠密激活分解为更具单一语义、更易解释的特征，但现有的SAE训练目标通常优先考虑重构保真度和稀疏性，并未显式地鼓励语义解耦，导致所学特征会对多种不相关的模式产生响应，从而限制了可解释性以及特征层面干预手段的有效性。为解决这一问题，作者提出了一种单一语义性（monosemanticity）度量指标，通过计算所有强烈激活某一特征的词元的上下文感知嵌入之间的相似度，来量化该特征的单一语义程度；并在此基础上提出了对比潜变量稀疏自编码器（CLSAE），在标准重构目标之外为SAE的潜变量表示引入对比学习约束，促使具有多重语义的潜变量单元分解为数量更多、语义更纯净的单元。在Llama-3.2-1B-Instruct上的实验表明，与标准SAE相比，CLSAE能够提取出更具可解释性的特征并取得更高的单一语义性得分，且这种单一语义性的提升在下游模型引导任务中转化为对模型行为更有效的控制。

---

## 507. Break the Chain, Gain a Margin: A Theory of Multi-Step Reasoning in LLMs

**arXiv ID:** 2612.36729 | [PDF](https://arxiv.org/pdf/2612.36729v1)

**作者:** Elham Ghanbari `[一作]` (Chalmers University), Ashkan Panahi `[通讯]` (Chalmers University)

**关键词:** `Information Retrieval` `Reinforcement Learning from Human Feedback` `Retrieval` `Explainability and Interpretability` `Graph Neural Network` `Transformer` `Large Language Model` `Reinforcement Learning` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Graph` `Benchmark`

尽管检索增强设定下的强化学习取得了进展，语言模型在多步推理方面仍然存在困难，而其失败的具体条件尚不明确。本文通过一个基于图的数学框架来研究该问题：在该框架中，语言模型在识别有效推理步骤时将陈述视为节点、将正确的连接视为边。作者给出了一个关键的理论结果，表明语言模型有能力在内部识别长推理链，但若缺乏多步推理，区分真链接与假链接的置信间隔会随着链条变长而缩小，从而使长程依赖愈发容易出错。基于这一分析，他们提出了多步推理的理论原则——将长链分解为更短的片段以获得更大的训练间隔，并将这些原则实例化为PHyRR（规划条件超图检索推理）：一个用于问答的强化学习框架，它在规划阶段先将查询分解为更小的子目标，随后依据所得规划自适应地执行超图检索与推理，同时通过强化学习奖励鼓励那些被预测为更有效的推理步骤。实验验证了所预测的间隔行为，并表明PHyRR在四个问答基准上均优于基线方法，其中在多跳推理任务上的提升最为显著。

---

## 508. DPG-MVS: Decoupled Plane-Graph Propagation for Aerial Multi-View Stereo

**arXiv ID:** 2612.36711 | [PDF](https://arxiv.org/pdf/2612.36711v1)

**作者:** Zhihua Hu `[一作]` (Nanjing University of Information Science and Technology), Yuxuan Liu `[通讯]` (Nanjing University of Information Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Graph Neural Network` `Image` `Graph`

城市航拍多视角立体匹配面临诸多挑战，包括弱纹理表面限制了逐像素匹配、无差别的平面约束导致边界过度平滑，以及区域平面传播难以可靠进行（相邻的平面假设可能无法充分解释目标区域）。针对这些问题，本文提出DPG-MVS，一种目标对齐的框架，将解耦的平面图传播与可靠性引导的像素—平面选择相结合。该方法在同一目标区域上评估相邻的平面假设，通过目标质心—射线求交的方式对齐其深度，并利用独立学习的门控机制聚合深度与法向量。为在平面假设不可靠处保留精细细节，本文将学习得到的平面置信度与多视角几何一致性相结合，有选择地采用平面导出的深度，同时在其他区域保留逐像素估计。在WHU-MVS和ENRICH-Aerial数据集上的实验表明，该方法在全图MAE和RMSE上均为对比方法中最低；在WHU-MVS上，相较于PatchmatchNet，DPG-MVS将全图MAE和平面区域MAE分别降低了16.9%和31.0%。受控分析证实，平面传播能够改善区域几何结构，而可靠性引导的选择机制则能在非平面区域保持深度精度。

---

## 509. Learning Layer-Specific Ternary Thresholds via Hypernetwork Meta-Optimization

**arXiv ID:** 2612.36638 | [PDF](https://arxiv.org/pdf/2612.36638v1)

**作者:** Cornelius Maroa Masese `[一作]` (Vociply LTD), Ashery Mbilinyi `[通讯]` (University of Victoria)

**关键词:** `Machine Learning` `Classification` `Compression` `Computational Efficiency` `Meta Learning` `Optimization` `Convolutional Neural Network` `Transformer` `Image`

本文研究了三元量化（将权重限制为{-1, 0, +1}）中阈值选取的难题：单一静态阈值对于权重集中的层过于激进，而对于权重分布弥散的层又过于保守，且这种矛盾随网络架构的异构性而加剧。作者提出利用一个仅含4,610个参数的紧凑超网络来自适应地学习逐层非对称三元阈值，该超网络将实时的逐层激活与梯度统计量映射为相应的阈值；训练稳定性由温度可控的可微分量化器保障，整体流程通过双层元优化进行训练，从而将权重自适应与阈值策略学习解耦。在CIFAR-10、CIFAR-100和ImageNet上，该方法分别取得最高93.9%、72.4%和78.3%的top-1准确率，优于所有参与评测的三元量化感知训练基线；相对于最强基线（LSQ），在同构CNN上提升+3.7%，在ConvNeXt上提升+4.9%，在Transformer架构上提升+4.8%，将三元量化与全精度之间的准确率差距缩小了3至4倍。这些改进的代价较为适中：超网络使参数量增加不足0.3%，内存开销为1.06–1.10倍，每轮训练时间约增加30%，而通过减少内层循环步数可将该额外开销降至约一半，且准确率损失极小。

---

## 510. GubRAG: Graph-Unified Bridge for Retrieval-Augmented Generation in Process Industry Settings

**arXiv ID:** 2612.36676 | [PDF](https://arxiv.org/pdf/2612.36676v1)

**作者:** Zahra Bayramli `[一作]` (SOCAR Tech), Mirakram Aghalarov `[通讯]` (SOCAR Tech)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Graph Neural Network` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph` `Tabular` `Benchmark`

基于领域的聊天机器人应用借助检索增强生成（RAG）技术在专有语料库问答方面广受欢迎，但标准RAG难以应对需要结构化知识检索的查询，例如遍历设备层级结构、识别资产间的关联关系，或跨工艺流聚合规格参数。为解决这一问题，作者提出了GubRAG——一种分层检索架构，将领域知识图谱同时作为结构化检索源和搜索过滤器，并在四个开放权重大型语言模型上对静态与动态智能体工作流进行了比较。在GuBench（一个由专家验证的问答对构成的基准测试集，涵盖五类查询）上的评估显示，GubRAG取得了91.7%的总体准确率，其中分层混合检索在知识图谱集成RAG的基础上额外贡献了23.4个百分点。作者还提出了一个轻量级文档处理流程，配备定制化表格抽取功能，计算开销显著更低。这些结果表明，将结构化知识图谱与RAG相结合，对于流程工业场景下面向工程师的问答具有显著助益。

---

## 511. Learning Hamiltonian dynamics on graphs with unobserved nodes

**arXiv ID:** 2612.36737 | [PDF](https://arxiv.org/pdf/2612.36737v1)

**作者:** Sunniva Meltzer `[一作]` (SINTEF), Alexander Johannes Stasik `[通讯]` (SINTEF)

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Ordinary Differential Equation` `Graph` `Time Series` `Physics Related`

许多基于物理信息的机器学习模型（包括哈密顿神经网络）要求对系统状态空间进行完整观测，并且只能适用于与训练阶段所见规模相同的系统。本工作提出了图神经哈密顿常微分方程（GNHODE）框架，旨在对图中部分节点从未被观测到的图结构哈密顿系统进行学习。该方法采用灵活的基于推演（rollout）的训练流程，仅利用可观测节点来计算损失，而隐藏节点的初始状态要么先验已知，要么由一个独立的图神经网络根据观测轨迹的短时历史推断得到。作者在二维和三维非线性弹簧-质量系统以及混沌n摆系统上对该方法进行了评估，并与两种缺乏哈密顿结构的图神经常微分方程基线方法进行了比较。作者报告称，GNHODE模型能够在不同几何结构、不同节点数量以及不同隐藏变量数量的情形之间实现泛化，并且相较于非哈密顿基线方法，引入哈密顿结构提升了长时间预测的精度。

---

## 512. Online Newton Step without Mahalanobis Projections

**arXiv ID:** 2612.36679 | [PDF](https://arxiv.org/pdf/2612.36679v1)

**作者:** Haomin Bai `[一作]` (State Key Laboratory of Novel Software Technology), Lijun Zhang `[通讯]` (State Key Laboratory of Novel Software Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

在线牛顿步法（Online Newton Step, ONS）在 d 维空间中经过 T 轮对指数凹损失可实现 O(d log T) 的 regret，但即使约束集是欧氏球，其马氏距离投影步骤在计算上仍可能代价高昂。本文提出了归一化 ONS（Normalized ONS），该变体完全消除了马氏距离投影，同时保持了相同的 regret 保证。在每一轮中，算法通过一个牛顿步更新一个无约束的迭代点，并使用该点的欧氏投影进行预测。核心挑战在于，无约束迭代点处的线性化 regret 可能任意增大，从而可能使 ONS 所依赖的二次型界失效。关键观察是：在进行一次标准的梯度修正之后，从预测点移动到无约束迭代点会为每一个比较对象（comparator）的线性化 regret 增加同一个非负量；据此，按照这一共同的增量对修正后的梯度进行重缩放，即可使线性化 regret 保持有界，从而保留二次型界，并维持 O(d log T) 的 regret 保证。总体而言，归一化 ONS 在任意紧凸集上每轮仅需一次欧氏投影和 O(d²) 的额外时间开销，作者并展示了其在在线回归、随机优化和逻辑回归赌博机（logistic bandits）等问题中的应用。

---

## 513. On Throughput with a Span Budget

**arXiv ID:** 2612.36657 | [PDF](https://arxiv.org/pdf/2612.36657v1)

**作者:** Adrian Calinescu `[一作]`, Gruia Calinescu `[通讯]` (University of Bucharest)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究调度最大化问题的两种变体：给定一组作业，每个作业具有到达时间、截止时间、加工时间和权重（收益），需将其调度到一台单机上，该机器可以并行处理任意数量的作业，但其活跃时间最多为K个单位（即时间跨度）。目标是选择至多K个单位的时间，以最大化被调度作业的总收益，即吞吐量。对于第一种变体（作业不可抢占调度），作者证明了该问题是NP困难的，并给出了伪多项式时间算法和完全多项式时间近似格式（FPTAS）。对于第二种变体（允许在整数时间片边界处免费抢占），已有研究仅给出了强NP困难性证明和Ω(1/log K)的近似算法；作者在此基础上改进了这一结果，证明了该问题是APX困难的，并提出了一个运行时间为nK多项式的常数因子近似算法。

---

## 514. HA-WAM: Hierarchical and Asymmetric Representation Supervision for V-JEPA World-Action Models

**arXiv ID:** 2612.36753 | [PDF](https://arxiv.org/pdf/2612.36753v1)

**作者:** Xian Wu `[一作]` (Automotive New Technology Research Institute, BYD Company Limited), Liulong Ma `[通讯]` (Automotive New Technology Research Institute, BYD Company Limited)

**关键词:** `Artificial Intelligence` `Representation Learning` `Robotic Intelligence` `Knowledge Distillation` `Transformer` `Vision-Language-Action Model` `World Model` `Auto Encoder` `Image` `Video` `Multimodality` `Sequential` `Benchmark`

基于原生 V-JEPA 潜变量构建的世界-动作模型（WAMs）在预训练的预测性表征空间中预测未来视觉状态，并将这些预测与动作生成相耦合，而无需像素级重建；然而该表征空间由上游自监督预训练固定，这就留下了两个尚未解答的问题：下游训练是否应当用互补的视觉信息加以补充，以及此类信息应在何处引入。为解决这一问题，作者在原生 V-JEPA WAM 中研究了仅训练阶段使用的辅助监督信号，其教师模型为冻结的 VAE 与 DINO，并遵循两条设计原则：基于重建训练的教师与判别式教师适用于不同的预测器深度（分层监督），全局视角相机与近景视角相机适用于不同的教师（非对称监督）。作者通过深度扫描与路由方案对比验证了这些原则，进而提出 HA-WAM 设计：在浅层模块对头部视角的未来查询施加 VAE 监督，在中间模块对手腕视角的查询施加 DINO 监督，并采用随机相机丢弃策略——屏蔽某一路相机的输入但仍对该视角的未来特征进行监督，以促使模型进行跨视角补全而非依赖视角特定的捷径。在 LIBERO-Plus 鲁棒性基准上，HA-WAM 的成功率相较原生基线显著提升，并超过了在可比从零训练设定下训练的相关 WAM 与 VLA 基线所报告的分数。所有辅助教师与辅助头在推理阶段均被丢弃，部署的策略保持不变。

---

## 515. Anchor Collapse: Overfit Regressors Make Generative Downscaling Overconfident

**arXiv ID:** 2612.36719 | [PDF](https://arxiv.org/pdf/2612.36719v1)

**作者:** Xi Wu `[一作]` (The Hong Kong Polytechnic University), Wangda Zhu `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Machine Learning` `Generation` `Super Resolution` `Data-Centric Learning` `Diffusion model` `Flow-based Model` `Image` `Time Series` `Physics Related`

两阶段生成器——即由一个回归器预测锚点、再由扩散或流模型在其周围采样残差——构成了CorrDiff式气象降尺度以及残差扩散超分辨率方法的基础。作者识别出一种在训练数据稀缺时出现的失效模式，称为锚点坍缩（anchor collapse）：生成器从训练集中学到锚点究竟能有多准，而恰恰在过拟合回归器几乎从不出错的地方，模型在新数据上便坍缩到锚点上，产生锐利、貌似合理却严重过度自信的集合预报。该坍缩被证明在回归器的不同检查点和不同架构之间均可预测，生成器的离散度—技巧比（spread-skill ratio）会追踪回归器训练误差与留出误差之比，而这一诊断指标仅需一次评估即可获得。作者提出的解决方案是交叉拟合锚定（cross-fitted anchoring），即为每个训练年份提供来自一个从未见过该年份的回归器所生成的锚点，从而使生成器在训练时接触到的锚点其误差特征与测试时的锚点一致；该方法无需预留数据、无需误差模型，且不改变推理流程。在DualPath-S2S这一将1.5°次季节预报降尺度到0.0625°中国观测数据的测试平台上，交叉拟合使CorrDiff式生成器在首个预报 lead 上的测试CRPS降低了8%，而按同一诊断指标缩放锚点噪声并在验证年份上调参则使其降低11%，同时将离散度—技巧比至少提高一倍。在消除锚点坍缩之后，作者发现生成器在所比较的预报时效上从昂贵的区域气候模型（RCM）中获益甚微，而回归方法在较短时效上仍能从中受益。

---

## 516. Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for Planning

**arXiv ID:** 2612.36734 | [PDF](https://arxiv.org/pdf/2612.36734v1)

**作者:** Augusto B. Corrêa `[一作]` (University of Oxford), Levi H. S. Lelis `[通讯]` (University of Alberta)

**关键词:** `Artificial Intelligence` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

本文研究了强化学习后训练如何提升大语言模型的规划能力，旨在解答在前沿训练方案高度保密的情况下，推理模型为何能在规划任务上取得显著增益这一问题。作者基于开放权重模型（Gemma 4 E4B 与 Ministral 3 3B Reasoning），在 IPC 2023 学习赛道（Learning Track）的若干领域上开展实证研究，比较了三类强化学习后训练策略：针对单一领域训练专家模型、跨多个领域同时训练通用模型，以及多教师同策略蒸馏（MOPD）——即先训练各领域的专家模型，再将其蒸馏为单一的通用模型。结果表明，在所有对比设置下，通用模型与蒸馏模型均优于专家模型，即使在按计算量和训练更新次数进行归一化后依然如此。在这两种更优的方法之间，MOPD 提供了一种低成本途径，可将现有专家模型统一起来，同时保留更短的推理轨迹；而通用模型的联合强化学习后训练则具有更强的泛化能力，尤其在更大规模的任务和全新的未见领域上表现更为突出。

---

## 517. CS-OPD: On-Policy Distillation with Calibrated Set Supervision

**arXiv ID:** 2612.36722 | [PDF](https://arxiv.org/pdf/2612.36722v1)

**作者:** Bingxiao Wu `[一作]` (National University of Defense Technology), Jian Li `[通讯]` (National University of Defense Technology)

**关键词:** `Machine Learning` `Knowledge Distillation` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

在同策略蒸馏（on-policy distillation, OPD）中，对采样词元的负反馈会抑制教师不偏好的动作，但并未指明哪些替代动作应当获得概率质量、以及应获得多少。CS-OPD 将这种负反馈重新表述为经过校准的集合监督，以实现有方向的概率再分配。作者发现，未经校准的质量目标对教师的集中程度较为敏感，而在集合内部加入教师匹配虽能改善条件拟合，却会降低任务准确率。CS-OPD 通过自适应地调整教师参考基准以匹配学生的局部得分尺度、挑选支持不足的候选教师词元，并借助伯努利目标来匹配它们的联合概率，从而解决上述问题；与此同时，学生模型在集合内部的分配上保留自由度，正反馈仍继续强化采样词元。该方法得到了信息投影解释的支持，并给出了局部 logit 梯度 L1 范数与残余质量间隙之间的精确关系。在两个 Qwen3 Base 学生模型和四个数学推理基准上的实验表明，CS-OPD 在这两个学生模型的所有基准上均优于原始 OPD，并在所比较的系统中取得了最高的四基准平均分；在无监督预热启动的情况下，相对原始 OPD 的绝对平均准确率提升在 1.7B 规模上达到 4.82%，在 0.6B 规模上达到 14.11%。

---

## 518. Detecting Secret Agents

**arXiv ID:** 2612.36715 | [PDF](https://arxiv.org/pdf/2612.36715v1)

**作者:** Romain Robbes `[一作]` (University of Bordeaux), François Charoy `[通讯]` (University of Lorraine)

**关键词:** `Software Engineering` `Classification` `Anomaly Detection` `AI Code Assistant` `Data-Centric Learning` `Agentic AI` `Tabular`

随着编码智能体（coding agents）在2026年年中已成为软件工程领域的主流，其在GitHub项目中的采用率估计已达32%至38%，但这些智能体的活动往往只能被部分观测：部分智能体以"隐蔽智能体"的形式运作，不留下任何显式痕迹，这给软件仓库挖掘（MSR）研究和项目策略执行带来了困难。本文提出了首个用于检测此类隐蔽智能体活动的方法，将轻量级的仓库指标与可扩展的分类方法相结合。由于不存在带标注的数据集，作者采用启发式方法，从已知采用智能体的仓库中构建了高质量数据集。他们提交的第一个提交级（commit-level）分类器在不平衡的测试集上已取得接近90%的F1分数。该方法旨在同时支持对编码智能体影响的研究以及策略合规性等实际需求。

---

## 519. Co-Versioned Audit Inverse Views: Keeping Data and Measurement Semantics in One Snapshot

**arXiv ID:** 2612.36642 | [PDF](https://arxiv.org/pdf/2612.36642v1)

**作者:** Yusen Wu `[一作]` (Peking University), Xiaotie Deng `[通讯]` (Peking University)

**关键词:** `Databases` `Data-Centric Learning` `Computational Efficiency` `Optimization` `Tabular` `Sequential` `Benchmark`

本文探讨的问题是：当测量语义随时间发生变化时，历史分析性答案可能在不知不觉中重新解释过去的记录。作者将这一关切形式化为"语义快照不变性"（semantic snapshot invariant），即要求数据与赋予其意义的算子在同一系统时间点截断处共同确定。作者将该原则实例化为面向潜在测量的共版本审计逆视图（co-versioned audit inverse view，VAIV）：其中锚点（anchors）将测量语义编译为带版本的目录，类型化数据与结构化的目录变更共同编译为精确的物理增量，并以全量重建作为回退机制。系统保证：对于任意固定截断点，重放是确定性的，且在接收到相同修订后，实时历史会收敛一致。在涵盖2,400个受控序列的实验中，VAIV未出现任何违规，最大偏差为2.22×10⁻¹⁶；在64个坐标维度下，经验证的目录数值迁移内核在参数变更和秩一变更情形下分别比全量重建快19.42倍和2.58倍。压力测试在条件数达10⁷时仍能保持证书认证通过，而当条件数达10⁹时，证书会拒绝显式求逆服务，但Cholesky分解仍保持准确。一项基于BPI Challenge 2018数值的注入式生命周期实验验证了所有证据状态迁移，且未将注入的修订呈现为源事件。

---

## 520. UniColorEdit: Unified Image Color Editing with Task-Routed Experts and Color-Aware Policy Optimization

**arXiv ID:** 2612.36704 | [PDF](https://arxiv.org/pdf/2612.36704v1)

**作者:** Zhongyuan Zhang `[一作]` (Fudan University), Yinsheng Li `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Reinforcement Learning` `Mixture of Experts` `Diffusion model` `Image` `Benchmark`

摄影调色对视觉美感与风格表达十分重要，但通常需要较高的编辑专业能力；尽管近年来的扩散模型通过基于指令的色彩修饰和基于参考图像的色彩迁移使色彩编辑更加便捷，但这两项任务通常被分别处理，而简单的联合训练会引入跨任务干扰。为此，本文提出了UniColorEdit——一个建立在共享扩散Transformer（DiT）之上、可同时处理这两项任务的统一图像编辑框架。该框架引入了任务路由专家（Task-Routed Experts，TRE），将用于学习可迁移色彩先验的共享专家与用于捕捉不同编辑行为的任务特定专家相结合，从而在监督微调过程中实现跨任务知识共享并缓解干扰。此外，本文还提出了分组相对策略优化的色彩感知扩展版本Color-GRPO，它在校准的潜空间色彩子空间中构造受控的色彩对比，并为色彩相关方向与残差方向分别分配优势估计，从而实现有针对性的色彩优化，提升色彩保真度、感知质量以及与人类偏好的对齐程度。作者还构建了大规模训练数据集UniColor-300K，并推出了覆盖这两项任务的基准评测集UniColorEval-2K；大量实验表明，UniColorEdit在基于指令的色彩修饰和基于参考图像的色彩迁移两项任务上均取得了当前最优的整体性能，两个数据集都将公开发布。

---

## 521. mcDINO: Revisiting the Need for Domain-Specific Pretraining in Scientific Imaging

**arXiv ID:** 2612.36713 | [PDF](https://arxiv.org/pdf/2612.36713v1)

**作者:** Paul Jünger `[一作]` (Cornell University), Jonas Kohler `[通讯]` (vir	extit{dx}@QuantCo)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Domain Adaptation` `Representation Learning` `Anomaly Detection` `Transformer` `Contrastive Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

本文重新审视了科学成像任务是否必须进行领域专用预训练这一问题——在专用数据集上预训练的基础模型不仅构建成本高昂，而且由于通道数量和含义各异，往往难以跨数据集迁移。作者发现，融合深度（即在主干网络的哪个位置合并科学图像的各个通道）决定了自然图像基础模型的适配是否有效：早期融合随着通道数增加而失效，而晚期融合在任务需要跨通道推理时则无法胜任。他们提出了 mcDINO，通过中期融合来适配 DINOv3，在前面的模块中对每个通道分别处理，在其余模块中联合处理，并观察到通道表征在最佳融合深度附近对齐程度最高，从而为在新数据集上选择融合深度提供了一种无需标签的启发式方法。在没有任何领域专用预训练的情况下，mcDINO 在涵盖显微成像、遥感和放射学的 16 个多通道基准中的 14 个上取得了最佳结果，或与最佳专用模型的差距在一个点以内；在放射学领域，它在 PI-CAI 和 MAMA-MIA 挑战赛的隐藏测试集上超越了已发表的最佳方法。一个显著的例外是 H&E 组织病理学，该领域数百万张切片共用一种标准化染色，病理学基础模型仍保持领先，这表明领域专用预训练主要在超大规模预训练语料与下游任务通道相一致时才真正获益，而在其他场景下，适配自然图像模型是成本低得多的替代方案。

---

## 522. When Does Waiting Save Energy in Interactive LLM Serving?

**arXiv ID:** 2612.36686 | [PDF](https://arxiv.org/pdf/2612.36686v1)

**作者:** Hanbo Ma `[一作]`, Zhengtao Ding `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了大语言模型（LLM）网关在何种情况下采用短暂等待、再将长提示请求派发至空闲GPU的策略是节能的，而非在被拒绝时立即派发——后者可能将轻量流量扩散至整个GPU池。所提出的机制称为可观测松弛预留（Observable Slack Reservation，OSR），它利用token接收时间来估计每条数据流可承受的延迟量，并按顺序派发仍在等待首个token的请求；若没有处于忙碌状态的副本满足条件，OSR会短暂等待并重新检查，之后才动用空闲GPU。作者在四块A800上、以0.5的负载对六个Qwen窗口分别独立地改变准入控制与等待策略进行实验，发现将并发上限16替换为驻留检查后，在立即派发至空闲GPU的情形下每次重放多消耗40.45 Wh，而在采用等待策略的情形下则节省了42.14 Wh；这一反转在涵盖两种并发上限、九个轨迹起点以及0.3与0.5两种负载的全部18个四臂实验区块中均保持一致。在四块A800、负载0.5的Conversation轨迹上，当等待额度相同时，相较于并发上限16，OSR在Qwen上节省6.46%的能耗、在Llama上节省7.36%；在八块A800上并将目标工作量翻倍时，池内节省分别为10.88%和7.77%；在全部21组对比中，每一类别中满足两项延迟目标的比例都更高。然而，相较于相位计数规则（phase-count rule）在负载0.5时，OSR在18组中有15组实现了节能，但在全部18组中都提高了交互式请求的p99首token时间，平均增加72毫秒；并且在四块GPU、负载0.7时，Llama在OSR下的能耗比并发上限16高出0.45%，这表明该节能优势在更高负载下或相对于某些基线并不普遍成立。

---

## 523. CoverKG: Coverage and Compactness Dual Rewards for Knowledge Graph Extraction

**arXiv ID:** 2612.36662 | [PDF](https://arxiv.org/pdf/2612.36662v1)

**作者:** Wenzhuo Fan `[一作]` (Shanghai Artificial Intelligence Laboratory), Pinlong Cai `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Artificial Intelligence` `Retrieval` `Optimization` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

基于知识图谱的检索增强生成依赖于大语言模型抽取器来构建图索引，该索引的质量同时决定着检索效果与存储效率，然而现有方法仅通过稀疏的下游问答准确率来监督抽取器，无法诊断失败究竟源于语义覆盖不足还是源于引入噪声的冗余抽取。为解决这一问题，本文提出 CoverKG 框架，该框架通过两个互补目标来刻画索引质量：覆盖度，即将源句子与抽取出的图元素对齐，从而在句子层面定位缺失的语义；紧凑度，即评估每个元素相对于同一次抽取中其他元素的边际贡献，以惩罚冗余；并将这一刻画转化为逐文本块的构建期训练信号，用于通过强化学习优化抽取器，其复合奖励在两个目标之间取得平衡。该框架可便捷地应用于各类基于图的检索增强生成系统的图构建阶段。在多种基于图的检索增强生成流程与问答基准上的实验表明，在相同的下游评测协议下，使用 CoverKG 训练得到的抽取器相比以往工作始终取得更高的准确率，同时生成更为紧凑的图索引，说明在索引构建阶段进行逐文本块的双目标监督能够同时带来更有效的检索与更高效的存储。

---

## 524. Open-World 4D Visual Grounding in Dynamic Point Cloud Sequences

**arXiv ID:** 2612.36647 | [PDF](https://arxiv.org/pdf/2612.36647v1)

**作者:** Feng Xiao `[一作]` (South China University of Technology), Ming Li `[通讯]` (Chinese University of Hong Kong, Shenzhen)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Autonomous Driving` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Point Cloud` `Text` `Multimodality` `Sequential` `Benchmark`

当前的三维视觉定位方法受限于静态环境假设，在物体随时间运动和形变的动态现实场景中表现不佳。为解决这一问题，作者提出了四维视觉定位任务，即在动态点云序列中定位语言描述的目标，该任务面临诸多挑战：动态物体之间相互遮挡导致的观测干扰、外观相似的干扰物体需要运动感知的判别能力，以及需要向未见过的动态场景进行开放世界泛化。作者提出了OVG4D，一个两阶段框架，首先从点云序列中提取实体候选，然后将其动态视觉表示与文本描述进行对齐，其中包含三项关键创新：用于间歇性观测下四维编码的可见性感知的邻域注意力模块、用于提升对干扰物体运动理解的分层关系上下文聚合模块，以及在具有多样化动态物体-文本监督信息的大规模开放世界数据集上进行训练。为支持该任务，作者构建了ReferAny4D-136K，这是首个开放世界的四维视觉定位基准，涵盖室内和室外动态场景共3.3万个场景及13.6万条与目标对齐的自然语言描述。所提方法在整体定位准确率上分别超过三维和四维基线方法7.51%和5.77%。

---

## 525. Activity Assignment with Social Thresholds: Approximability and Asymptotic Exactness

**arXiv ID:** 2612.36868 | [PDF](https://arxiv.org/pdf/2612.36868v1)

**作者:** Aleksandr E. Lyakh `[一作]` `[通讯]` (Novosibirsk State University), Aleksandr E. Lyakh (Novosibirsk State University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究了一类群体活动分配问题，其中用户只有在其规定数量的好友也参加同一活动时才能参与该活动。作者证明，在任意图上，在标准复杂性假设下，不可能获得具有固定常数保证的多项式时间近似算法。然而，对于聚类图（cluster graph），限定在固定数量活动的每个集合上的子问题可以在多项式时间内精确求解，而所有此类集合中的最优解至少能达到全局最优值的某个比例，该比例等于集合大小与活动总数之比，从而在活动数目固定时可得到精确算法。对于容量为3的单个团（clique），作者通过对有界三维匹配的直接归约建立了近似难度结果，并对活动同质的聚类图变体（活动数目可变）证明了强难度结果。对于具有单位权重和几何阈值的随机实例，作者提出了一种确定性的分块流算法，并在一定条件下证明了归一化加性间隙依概率收敛于零，且当最优值线性增长时成立相对渐近精确性。

---

## 526. DriveReGen: Generating Driving Scenes as Gaussians in Reconstruction Space

**arXiv ID:** 2612.36641 | [PDF](https://arxiv.org/pdf/2612.36641v1)

**作者:** Yiyuan Liang `[一作]` (Huazhong University of Science and Technology), Zhennan Wu `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Autonomous Driving` `Depth Estimation` `Gaussian Splatting` `Neural Radiance Field` `Image` `Video` `Text` `Multimodality` `Point Cloud`

收集真实驾驶数据成本高昂，虽然视频模型能够从文本和布局生成驾驶场景，但它们仅在二维空间中控制布局，无法保证跨帧、跨视角的几何一致性。近期从生成视频或视频隐变量生成高斯场景的方法，其重建几何可能与生成的外观不完全匹配；而通用场景方法在前馈重建状态空间中进行生成以联合建模几何与外观，却未考虑度量驾驶布局所要求的场景特定尺度和解码器视场。DriveReGen 通过在重建空间中生成驾驶场景、并引入场景特定尺度与解码器视场来实现度量布局条件控制，从而解决上述问题。其两阶段布局控制首先将内容与投影的高精地图及交通参与者轨迹对齐，随后利用解码得到的标定参数将度量布局编码为重建射线与深度，并提出分层解码监督（HDS），通过冻结的解码过程反向传播特征、几何与图像误差，直接约束解码输出。在给定文本、标定相机和布局的条件下，DriveReGen 无需目标图像或激光雷达即可生成三维高斯。在 Waymo 数据集上，DriveReGen 相比 InfiniCube 将 FVD 降低 58.0%，车道 F1 提升 3.77 个百分点；在导出为物理相机后，其道路/交通参与者的激光雷达绝对相对误差（AbsRel）比 InfiniCube 低 17.0%。

---

## 527. How Much Does Label Smoothing Help?

**arXiv ID:** 2612.36649 | [PDF](https://arxiv.org/pdf/2612.36649v1)

**作者:** Harsh C. Parikh `[一作]` `[通讯]`, Harsh C. Parikh

**关键词:** `Machine Learning` `Classification` `Knowledge Distillation` `Optimization` `Convolutional Neural Network` `Image` `Benchmark`

关于标签平滑（label smoothing）的三个被广泛引用的论断——它能改善校准、仅在特定架构上提升准确率、以及会削弱知识蒸馏中的教师模型——主要建立在一项单一研究（Müller 等，2019）之上。作者在 CIFAR-10 和 CIFAR-100 上独立检验了这些论断，所用判定规则在首次运行前即已锁定，并仅在核心分析完成后才公开发布。校准改善的结论得到了重复验证，期望校准误差（ECE）下降了 0.142，与原研究的 0.126 相当。准确率结果仅部分得到重复：在 CIFAR-100 上，标准 CIFAR ResNet-56（宽度为原研究代码中网络的一半）在十个随机种子下提升了 +0.135 个点，预注册的 90% 置信区间为 [-0.17, +0.44]，低于原研究的 +0.6，但若考虑原研究报告的变异范围，差异并不显著；与此同时，在 CIFAR-10 上使用 AlexNet 获得了 +1.89 的提升，而原研究报告为 -0.1，这一反转受到训练配方差异以及偏离原研究设置的混杂影响。就蒸馏而言，预注册规则给出了可重复的结果，但三个实验组之间的差异落在种子噪声范围内，且在所测试的 alpha=0.1（低于原研究的教师模型网格搜索范围）下，"平滑后的教师更准确"这一前提并不成立。事后对 14 个干净配置的统计发现，在 alpha=0.1 时，平滑使四个未平滑 ECE 已低于 0.06 的配置的 ECE 上升，恶化了本已校准良好的模型，而在其余十个配置中将 ECE 降至 0.014 至 0.060 之间；然而，区分这两种情形的阈值是由四个配置拟合出的一条直线推导而来，它通过了六个预注册测试单元中的五个，但在新架构上失效，并在数据损坏条件下失败。此外，仅使用温度缩放即可在 ResNet-56/CIFAR-100 上与标签平滑在种子噪声范围内持平，并在所比较的两个 CIFAR-10 单元上优于标签平滑。

---

## 528. Polylogarithmic Shortest Path Decompositions for Minor-free Graphs in Near-linear Time

**arXiv ID:** 2612.36862 | [PDF](https://arxiv.org/pdf/2612.36862v1)

**作者:** Michał Włodarczyk `[一作]` `[通讯]` (University of Warsaw), Michał Włodarczyk (University of Warsaw)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

Abraham 与 Gavoille（PODC 2006）证明，任何排除 $K_h$ 作为子式的 $n$ 顶点图都存在一种分解方式：通过从每个连通分量中递归地删除最短路来获得，其递归深度为 $O_h(\log n)$，并给出了一个多项式时间算法，借助子式封闭图的结构分解来构造这种分解。Chang 与 Conroy（FOCS 2025）提出了更高效地构造该分解的问题，此前这一问题仅在有限亏格的图上得到解决。本文通过给出一个算法解决了该问题：对于 $n$ 顶点的 $K_h$-子式封闭图，该算法能在 $2^{h^{O(1)}} \cdot n \log^{O(1)} n$ 时间内（即近线性时间）构造出深度为 $h^{O(1)} \cdot \log^7 n$ 的最短路分解。尽管正确性证明依赖于图子式结构定理，但算法本身并不需要访问该结构分解。该构造方法可以推广到超越最短路的更一般情形，即由任意生成树族导出的祖先—后代路径。作为应用，作者将若干关于平面图和有向图的结果提升到了每一个排除子式 $K_h$ 的图类上：具有近线性预处理时间和多对数查询时间的 $(1+\varepsilon)$-近似距离查询器、具有近线性预处理时间和多对数查询时间的有向可达性查询器，以及查询与更新时间为 $\widetilde{O}_h(n^{2/3})$ 的有向可达性动态数据结构。

---

## 529. Experimental Evaluation of AoA and ToF Estimation from 5G SRS Using a COTS Smartphone and an O-RU

**arXiv ID:** 2612.36860 | [PDF](https://arxiv.org/pdf/2612.36860v1)

**作者:** Masaki Nishimura `[一作]` (University of Osaka), Dinesh Bharadia `[通讯]` (University of California San Diego)

**关键词:** `Networking and Internet Architecture` `Pose Estimation` `Depth Estimation` `Time Series` `Physics Related`

本文提出了一种端到端的处理流程，用于从上行链路探测参考信号（SRS）提取的信道状态信息中获取传播参数。该流程基于商用现货智能手机与商用O-RU，在运行srsRAN Project项目的O-RAN Split 7.2测试床上实现，工作于5G NR n77频段，中心频率为4.101 GHz，信道带宽为100 MHz。该流程首先通过有线功分器校准来补偿O-RU各接收射频通道之间的相位偏差，随后应用二维MUSIC算法和二维FFT算法估计到达角（AoA）和相对飞行时间（ToF）。在室内办公环境下的实验表明，功分器校准显著降低了−30°至30°范围内的平均绝对AoA误差：二维MUSIC方法由39.03°降至11.29°，二维FFT方法由46.75°降至11.66°。在应用功分器校准后，与理论ToF变化量进行对比，经偏移对齐后的距离平均绝对误差为：二维MUSIC方法2.04 m，二维FFT方法1.58 m，表明在该场景下较为简单的二维FFT方法在距离估计精度上略优。

---

## 530. Know-Surgery: An Agent-Ready Workbench for Knowledge Injection, Editing, and Unlearning in LLMs and VLMs

**arXiv ID:** 2612.36849 | [PDF](https://arxiv.org/pdf/2612.36849v1)

**作者:** Mingxuan Liu `[一作]` (Key Laboratory of Cognition and Decision Intelligence for Complex Systems, Institute of Automation, Chinese Academy of Sciences), Jun Zhao `[通讯]` (Key Laboratory of Cognition and Decision Intelligence for Complex Systems, Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Text` `Multimodality` `Benchmark`

已部署的大语言模型与视觉-语言模型需要持续且可控的知识更新，以纳入新信息、纠正过时关联并削弱敏感数据的影响，然而现有工具包主要面向单一操作，且需在任务、模型与数据集之间反复适配。为此，本文提出 Know-Surgery，它是一个面向智能体（agent-ready）的统一工作台，将知识注入、知识编辑与知识遗忘整合为一体，通过模块化接口、执行前兼容性检查、图形用户界面以及 19 项可复用的 Agent Skills，支持结构化、自由文本与多模态形式的事实性、事件性、程序性与规则性知识，使研究者与编码智能体能够开展可审计的实验并复用或扩展实验组件。在 WikiDYK、zsRE 和 MLLMU-Bench 上的评估揭示了更新效果与能力保持之间的权衡，而一项涵盖六项任务的编码智能体研究表明，借助 Agent Skills，任务完整完成数从 6 项中的 3 项提升至 6 项中的 6 项，同时 token 消耗减少 22.6%。该工作台有望促进跨任务的知识更新，并为模型知识更新的可复现研究提供可扩展的基础。

---

## 531. Taming TRELLIS.2: Topology-Aware Online Post-Training for 3D Mesh Generation

**arXiv ID:** 2612.36843 | [PDF](https://arxiv.org/pdf/2612.36843v1)

**作者:** Zheng Xia `[一作]` (Shandong University), Haoliang Sun `[通讯]` (Shandong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Flow-based Model` `Reinforcement Learning` `Mesh`

直接生成三维资产对于实现可扩展的三维内容创作至关重要，然而基于潜在流的三维生成模型（如TRELLIS.2）尽管凭借支持任意拓扑的富有表现力的三维表示取得了令人瞩目的生成质量与效率，在需要规则拓扑时却可能引入非流形结构。为解决这一问题，作者提出了TopoFT——一种拓扑感知的微调方法，用于对预训练三维生成器进行在线后训练，在不修改底层O-Voxel表示、也不限制其任意拓扑支持能力的情况下提升拓扑规则性。诊断性分析表明，第二阶段形状-SLat生成是拓扑不规则性的主要来源；由于拓扑是在全局层面评估的，而单个不规则性在空间上是局部化的，TopoFT将每个网格级的组相对优势分解为可加的token归因，这些归因之和恰好等于网格级优势，并通过一个锚定的双分支目标在稳定抑制不利局部轨迹的同时强化有利的局部轨迹。在四个未见基准上，TopoFT一致地减少了非流形边、非流形顶点和边界边，且未出现几何保真度的系统性下降。这些改进带来了显著的下游收益：在激进的QEM简化下，目标达成率从52.7–91.0%提升至95.8–99.4%，而下游切片中的开放壁面比例从15.7–22.9%降至8.0–14.5%。

---

## 532. CLARA: Clarification-Driven Measurement of Input Ambiguity in LLMs

**arXiv ID:** 2612.36830 | [PDF](https://arxiv.org/pdf/2612.36830v1)

**作者:** Félix Rosseeuw `[一作]` (École Polytechnique), Mounir Ghogho `[通讯]` (University Mohammed VI Polytechnic)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文提出了CLARA方法，用于通过分析模型生成的澄清性问题来衡量大语言模型中自然语言输入的歧义程度，而非依赖传统的基于查询改写的答案变异度方法。其核心假设是：模糊或有歧义的输入会引发模型更大的不确定性，这种不确定性体现为大语言模型生成的澄清性问题在语义上具有更高的多样性。通过对这些生成的澄清性问题应用简单的语义相似度度量——无需任何下游任务的答案——作者报告了输入歧义度与澄清问题离散程度之间存在一致的、依赖于模型的关系。研究结果表明，生成澄清问题的语义离散程度可作为大语言模型外化解释性不确定性的一种轻量级、模型条件化的信号，且其运作独立于特定任务的答案或下游性能表现。

---

## 533. Knowledge Graph-Guided Distillation for Modality-Incomplete RGB-Event Pedestrian Attribute Recognition

**arXiv ID:** 2612.36812 | [PDF](https://arxiv.org/pdf/2612.36812v1)

**作者:** Xiao Wang `[一作]` (Anhui University), Jin Tang `[通讯]` (Anhui University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Knowledge Distillation` `Computational Efficiency` `Image` `Multimodality` `Graph` `Benchmark`

本工作研究仅在推理阶段可获得单帧条件下的行人属性识别问题，考察了两种设定：事件流单模态设定（每个样本仅提供一个事件帧）和模态缺失设定（每个样本仅提供一个RGB帧或一个事件帧）。作者提出了一种知识图谱引导的蒸馏方法，其中知识图谱将每个属性与展现该属性的行人视觉样例相关联；在训练阶段，教师网络融合成对的RGB帧与事件帧，并从知识图谱中为每个属性检索相似样例，而单分支学生网络仅利用可用的那一帧，学习匹配教师的融合特征、属性相关的检索结果以及属性预测得分。推理阶段学生网络可独立运行，其浮点运算量约为学生的一半——约教师的二分之一。在EventPAR基准数据集上，学生在事件流单模态设定下取得88.90%的实例级F1分数，在模态缺失设定下取得89.29%，在两种设定下均优于全部15个公开基线方法。在带有模拟事件数据的DukeMTMC-VID-Attribute数据集上，该方法在两种设定下的等权平均实例级F1为74.82%，排名第一。

---

## 534. MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules

**arXiv ID:** 2612.36795 | [PDF](https://arxiv.org/pdf/2612.36795v1)

**作者:** Xingbo Gao `[一作]` (Zhejiang University), Maoqing Yao `[通讯]` (AgiBot)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Agentic AI`

MAGOS 是一个自主智能体，旨在解决维持宏内核（megakernel）执行效率的问题——在该执行模式下，整个计算被置于单个持久化 GPU 内核中以消除内核间的启动间隙——其做法是联合优化任务图、算子实现与工作线程调度，因为改变任务边界或算子结果发布的时机会使先前有效的调度方案下工作线程陷入空闲，从而降低带宽利用率。该系统从一个常规实现出发，采用一套优化框架，将可编辑的宏内核模板与诊断工具（用于估算多处理器空闲时间、并借助 warp 级追踪定位任务内部的停顿位置）结合起来；智能体利用这些诊断信息指导编辑，将输出与参考实现进行校验，并在 GPU 上测量执行时间；对于调度层面的编辑，该框架会改变任务开销并使用同一组已编译算子对队列进行基准测试。在三种 GPU 架构上的 60 种配置中所进行的评估表明，相较于经过调优的 vLLM 与 SGLang 中更快的一方，MAGOS 在解码步骤上实现了 1.02 倍至 1.45 倍的加速，内存带宽利用率的绝对提升幅度为 1.9% 至 23.6%。

---

## 535. Sphota-Kosh: Multilingual Byte-Level BPE for Smaller Language Models

**arXiv ID:** 2612.36773 | [PDF](https://arxiv.org/pdf/2612.36773v1)

**作者:** Parshva Runwal `[一作]` (Mannas AI), Siddharth Panwar `[通讯]` (Mannas AI)

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

现有的多语言分词器往往难以在印度语系语言、国际文本与代码之间兼顾词表规模与分词效率。为解决这一问题，本文提出了 Sphota-Kosh——一个面向小型语言模型的多语言字节级字节对编码（byte-level BPE）分词器，其构建方式是剪枝 Mistral-Nemo 分词器的词表，并在保留原有预分词器（pre-tokenizer）与解码器的前提下，利用原生文字书写的印度语系文本学习新的合并规则加以扩展。该分词器的词表规模为 144,000 个条目，在 FLORES-200 开发测试集上覆盖 14 种印度语系语言时，以空格分隔的单词平均分词度（fertility）为 2.208 个词元，比 EKA-1（2.175）高出约 1.5%，但词表条目数减少了 43.75%。在 10 种国际语言上，其平均分词度为 7.326，与 Mistral-Nemo（7.304）相近；在所评估的 Stack Smol 子集上的代码分词结果与基础分词器完全一致。该分词器采用标准的字节级 BPE，无需额外的文本转换处理，并在所有评估输入上实现了精确的往返重建，表明其在多语言分词度与词表规模之间实现了实用的折衷。

---

## 536. Do LLMs Fail for the Same Reason? Diagnosing Reasoning Weaknesses Through Physics

**arXiv ID:** 2612.36769 | [PDF](https://arxiv.org/pdf/2612.36769v1)

**作者:** Leyi Tang `[一作]` (University of Chinese Academy of Sciences), Junge Zhang `[通讯]` (The Key Laboratory of Cognition and Decision Intelligence for Complex Systems, Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark` `Physics Related`

本文研究了大语言模型的失败案例揭示了其推理能力的哪些弱点，以物理学作为天然的测试平台，因为它将多样化的推理挑战与用于验证的科学约束相结合。作者提出了PACE（基于探针的错误评估与表征）框架，该框架对模型失败进行审计，构建经过科学验证的、针对特定推理错误的测试问题（探针），并考察这些错误在重复评估中是否会再次出现。在原子物理的评估中，当模型至少一次未能通过某个探针时，原始错误仅在56.4%的情况下完全重现，即使错误类别相同也不能保证完全重现。由GPT的失败所生成的问题对GPT和Kimi同样具有挑战性，然而原始推理错误在它们各自失败案例中分别仅有67.6%和48.7%的情况下完全重现，这表明失败模式并非完全确定或可迁移的。在各模型之间，作者发现大多数错误涉及判断公式何时适用、解读物理概念或识别隐含假设，而非执行计算，尽管这些错误类型的相对频率在不同模型之间存在差异。在专家评估和鲁棒性分析的支持下，这些发现旨在帮助识别具体的推理弱点，以便在评估和训练中加以针对性改进。

---

## 537. Certified Evidence Reuse for 3D Scene Memory Under SLAM Pose Revisions

**arXiv ID:** 2612.36775 | [PDF](https://arxiv.org/pdf/2612.36775v1)

**作者:** Mohamed Gallai `[一作]` (Binghamton University), Anwar Elhadad `[通讯]` (Binghamton University)

**关键词:** `Robotics` `Pose Estimation` `Depth Estimation` `Computational Efficiency` `Optimization` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Point Cloud`

SLAM位姿修正会改变已保存深度观测所反映的表面存在信息，而由于截断对数几率（clipped log-odds）累积过程不可逆，对早期更新的修正通常无法简化为从最终得分中减去该更新。完整重放虽能恢复一致性，却会冗余重复那些贡献可能并未改变的比较；而基于整帧运动的阈值则会不加区分地跳过计算，尽管同一次位姿修正在平滑表面上可能不改变证据，却在深度边界处改变证据。作者提出了"认证证据复用"（Certified Evidence Reuse）方法：它认证那些未发生变化的区域—关键帧贡献，仅重新计算其余部分，然后再重放截断历史，并利用八角投影包围盒与惰性填充的多半径深度摘要来检验固定表面几何下的局部不变性；认证以对所实现评分器的保守数值包围为条件，条件不满足时即触发重算。在50,000次对抗性试验中，全部42,823项被跳过的贡献均与完整重放完全一致；在TUM RGB-D数据集及经传感器适配的ETH3D数据集上的原生RTAB-Map评估同样记录到零贡献差异。在十个采用邻域评分的TUM稠密配置上，相较于优化后的完整重放，认证方法将内存维护总耗时降低了42.17%，相较于按配置逐一选出的三种精确基线中最快者降低了36.22%，并在其中六项上胜过后者；在这些配置的总体表现上，它在运行时间与重放保真度两方面均优于全部四种经测试的1毫米累积运动阈值设置。在四个经传感器适配、采用邻域评分的ETH3D测试集上，相较于hindsight方法的总体加速比介于1.250倍至1.470倍之间，16项中胜出15项；而在两段留出的稠密录制数据上，一个经开发阶段选定的阈值能够匹配认证方法在误删与漏删计数上的表现，尽管二者在得分和子块类别上存在分歧。

---

## 538. Lifecycle Cost Modeling for Shared Enumeration and Redundant Computation Elimination

**arXiv ID:** 2612.36869 | [PDF](https://arxiv.org/pdf/2612.36869v1)

**作者:** Xiangyu Wang `[一作]` (Beijing University of Technology), Weidong Wang `[通讯]` (Beijing University of Technology)

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency`

本文研究共享枚举与冗余计算消除的生命周期成本问题，其动机在于：虽然共享枚举映射可以减少重复映射和标识符转换，但可能导致元素获得较大标识符的小型集合存储膨胀。作者在MEMOIR和自动数据枚举（ADE）的基础上，将共享划分选择与所生成代码的优化相结合，提出了一种生命周期成本模型，该模型通过重建首次注册顺序和实例增长情况来估计初始化、重定位、扫描以及额外的枚举操作开销，并以工作量下界指导选择性精确求值；同时设计了一个执行期优化器，依据结果的使用情况重写符合条件的布局并消除计算，此外所支持的计数化简也会相应调整划分成本。在涵盖20个程序的23个案例中，完整流水线在8个程序的10个案例中取得了经确认的加速效果，另有2个案例变慢但内存占用更少。对于指针分析，该组合方案优于单独使用任一阶段。在9个分析案例中，选择性求值在保留穷举重放所选方案的同时，将生成时间中位数之和从127.952秒降至8.630秒。对于固定可执行文件，在8个额外输入中有5个取得了经确认的收益。

---

## 539. Language Models Weigh Reasons: Mechanistic Evidence of Moral Competence

**arXiv ID:** 2612.36859 | [PDF](https://arxiv.org/pdf/2612.36859v1)

**作者:** Pierre Beckmann `[一作]` (EPFL), André Freitas `[通讯]` (IDIAP Research Institute)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文考察语言模型的选择是否植根于道德胜任力——即对特定情境中真正重要之事的回应能力——抑或仅仅反映表层的统计关联。作者构建了一个包含上千个规范性概念的概念库，涵盖价值、义务、德性、情感与决策程序，并将其提取为三个开放权重模型中的线性方向。随后，作者追踪模型在道德困境中如何运用这些概念，分别考察即时（直觉）模式与先推理（审慎）模式，发现两种模式下模型都会调动丰富多样的概念，阐明可辨识的相关考量，并将这些考量作为各选项的赞成与反对理由加以权衡。关键在于，这种权衡因果性地驱动着模型的选择：抑制最强的概念往往会逆转模型的答案，为道德胜任力提供了机制层面的证据。同一组提取出的概念还可用于监测和引导驱动模型选择的因素；在一个代理失准情境中，分析显示自我保存在全部三个模型中都是推向勒索的最强因素，而对该方向进行干预会改变模型选择勒索的频率。

---

## 540. CAPT: Cross-modal Anchored Prompt Tuning for Universal Cross-Domain Retrieval

**arXiv ID:** 2612.36840 | [PDF](https://arxiv.org/pdf/2612.36840v1)

**作者:** Chanmin Park `[一作]` (POSCO DX), Minyoung Kang `[通讯]` (POSCO DX)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Domain Adaptation` `Representation Learning` `Transformer` `Prompt Engineering` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

通用跨域检索（UCDR）要求从未见过的域和类别中检索相关图像，需要在域偏移和语义偏移双重条件下具备泛化能力。现有方法试图通过学习或模拟源域提示组件来提升UCDR，但这种基于源域的自适应方式仍可能使类别语义与域特有的视觉线索相互纠缠。为解决这一问题，本文提出了CAPT（跨模态锚定提示微调），这是一个参数高效的框架，无需域特定提示或骨干网络微调即可适配完全冻结的CLIP骨干网络。其核心模块DSIP（深度自实例提示）从CLIP冻结的文本类别锚点生成逐层、逐实例的视觉提示，将单张图像的自适应约束为这些锚点的凸组合，而非自由的视觉特征或源域提示。对于跨域特征对齐，PACE（基于跨域间隙估计的逐样本对齐）利用同域与跨域类别原型之间的相似度差异所度量的残差域间隙，在对比对齐与原型锚定两种策略之间为每个样本进行路由，从而无需在两个目标之间手工调设损失权重，并主要保护UCDR检索性能。在DomainNet、Sketchy和TU-Berlin基准上，CAPT仅用135万可训练参数即在Unseen和Mixed协议下取得了当前最优结果。

---

## 541. Tight Competitive Ratios for Non-Clairvoyant Online Scheduling with Long-Term Service Constraints

**arXiv ID:** 2612.36838 | [PDF](https://arxiv.org/pdf/2612.36838v1)

**作者:** Aleksandr E. Lyakh `[一作]` `[通讯]` (Novosibirsk State University), Aleksandr E. Lyakh (Novosibirsk State University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了在五台相同处理器上进行在线调度的问题，其中需要两台处理器的窄作业在释放时其时长被隐藏，可为一个、两个或三个时隙，而需要三台处理器的宽作业仅需一个时隙。核心问题是：在要求调度器对在某窄作业启动一个时隙之后到达的宽作业限制延迟、并满足对宽作业延迟启动的长期界约束下，总流动时间必须增加多少。作者确定了最优确定性竞争比作为延迟容限的函数，发现当最大作业长度为两个时隙时，该比值随延迟容限从零增至 1/7 而从 5/3 降至 3/2；当长度为三个时隙时，该比值在容限为 1/5 时从 7/4 降至 3/2。在这两种情形下，比值在从该阈值到（但不包含）1/2 的容限范围内始终保持为 3/2。一个在启动可能产生阻塞的作业对之前预先保留信用（credit）的调度器即可达到该界，且无需任何加性代价；即使针对具有任意记忆和故意空闲的调度器，也建立了相匹配的下界。作者还为分析所依据的两个摊还不等式给出了有限证书。

---

## 542. Long-Term Memory as a Database Workload: Foundations, Systems, and Research Frontiers

**arXiv ID:** 2612.36815 | [PDF](https://arxiv.org/pdf/2612.36815v1)

**作者:** Yu Wang `[一作]` (University of Helsinki), Jiaheng Lu `[通讯]` (University of Helsinki)

**关键词:** `Databases` `Retrieval` `Compression` `Large Language Model` `Agentic AI` `Text` `Graph` `Review/Survey Paper`

长时运行的AI智能体以及基于大语言模型（LLM）的系统需要能够跨会话、跨时间持续演化的持久化记忆。本教程将当前的长期记忆系统作为一种面向多种数据库系统的工作负载进行提出与综述，特别聚焦于多语言持久化（polyglot persistence）系统。作者提出采用五种数据库范式来处理长期记忆的存储与加工：知识图谱数据库、多模数据库、时空数据库、概率数据库和流式数据库。教程识别出长期记忆管理的六项任务：记忆固化（consolidation）、索引、更新、压缩、遗忘和检索。教程讨论了如何利用上述五种数据库系统来应对这六项挑战，并展示了两个系统，以说明如何构建一个多语言持久化数据库系统来实现长期记忆。本教程面向对AI智能体记忆与数据管理之间协同作用感兴趣的研究人员和从业者。

---

## 543. A Lesson Is a Hypothesis: Gated Counterfactual Memory for Co-Evolving LLM Game Agents

**arXiv ID:** 2612.36782 | [PDF](https://arxiv.org/pdf/2612.36782v1)

**作者:** Guokai Chen `[一作]` (Tsinghua University), Jinhui Ren `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

本文关注这样一个问题：由大语言模型驱动的游戏智能体尽管尝试对失败进行反思，却可能生成看似合理却具有误导性的解释，从而错误地指认高代价决策并污染记忆。作者提出了 DCB（门控反事实记忆）机制，其灵感来自强化学习中的评论家角色，将反思建立在实际程序执行的基础之上。DCB 利用反事实重模拟来定位高代价决策，将每条经验教训转化为一个候选代码补丁，并将该补丁与不含该教训时生成的改写版本进行对比评估，以衡量其增量价值；这一证据随后决定了在协同进化搜索过程中教训如何被保留与复用。在 Goofspiel-4、Liar's Dice 和掼蛋（GuanDan）上的实验表明，DCB 在 Liar's Dice 上显著提升了最优程序得分；在掼蛋上，协同进化主线产生的启发式智能体击败了全部十个竞赛机器人，并在 Botzone 平台上排名第七。这些结果表明，基于执行基础的反思能够支撑强规则型游戏智能体的进化。

---

## 544. InsightLeak: Shared Reasoning Traces Reveal Private Tasks in Multi-Agent Federation

**arXiv ID:** 2612.36803 | [PDF](https://arxiv.org/pdf/2612.36803v1)

**作者:** Rui Sun `[一作]` (Newcastle University), Zhipeng Wang `[通讯]` (University of Manchester)

**关键词:** `Cryptography and Security` `Federated Learning` `Knowledge Distillation` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text`

在大型语言模型智能体之间共享推理轨迹可实现经验迁移，但也存在暴露轨迹背后私有任务的风险。InsightLeak 在"文本联邦"（Federation over Text, FoT）这一设定下研究了这种洞见泄露问题——在该设定中，服务器将各智能体的推理轨迹蒸馏进一个共享库。跨六种智能体模型和三个领域的实验表明，即使轨迹之间的逐字重叠度很低，仍可能造成严重的来源暴露：在 Qwen3-32B 上，尽管语料的 4-gram 重叠率仅为 0.32%，BM25 检索仍能在 280 个候选任务中将 46.7% 的上传内容关联到其来源任务；匹配删除分析进一步揭示，少量源常数和稀有词——作者称之为"来源锚点"——驱动了直接匹配。作者提出了一种轻量的客户端过滤器，利用贡献者自身的任务在上传前移除这些锚点，且无需额外的模型调用；该过滤器使直接匹配率急剧下降，一项受控测试也未从过滤后的轨迹中恢复出任何新采样的数值事实。然而，一个掌握候选目录（包含源任务、模型家族和客户端提示）的知情攻击者，可以通过将上传内容与其为每个候选生成的解答进行匹配，识别出多达 77.8% 的已过滤上传内容，这表明保留下来的解答语言构成了第二重来源信号。作为部分缓解手段，分组降低了单条记录的可归因性，但仍留下组级别的暴露；支持门限能阻止孤立的注入，却无法抵御合谋。由此，作者得出结论：隐私保护应在上传之前展开，并需同时处理来源锚点和可识别的解答语言。

---

## 545. ReCASE: Cross-Embodiment Evaluation of Robot Execution Quality

**arXiv ID:** 2612.36861 | [PDF](https://arxiv.org/pdf/2612.36861v1)

**作者:** Weiling Chen `[一作]`, Tiesong Zhao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Representation Learning` `Contrastive Learning` `Video` `Multimodality` `Benchmark`

机器人操作执行质量通常依赖任务特定的评分标准进行评估，导致不同平台之间的分数不可比较，也难以迁移到新任务上。本文提出了 ReCASE（以参考为锚的跨具身动作相似度评估器），它使用单段参考行为视频——可以是人类演示或执行良好的机器人轨迹——作为跨具身的统一质量锚点，将执行质量定义为机器人执行与该参考之间的相似度。在部署时，该评估器无需针对每个任务设定评分标准、无需调节评判器、也无需平台专用的传感装置。ReCASE 通过以交互为中心的手-物特征、可微的阶段级对齐以及语言条件化的共享人-机器人空间，实现了对视角与外观差异、时间不同步以及运动学差异的不敏感性，并将多视角聚合为单一分数。在一个涵盖 104 个任务、三种机器人构型的 RH20T 精选子集上，ReCASE 与操作员评分之间的 PLCC 达到 0.6890、SRCC 达到 0.7092，在 0 至 9 分制上的平均绝对误差为 1.9260；在亮度、噪声、JPEG 压缩和速度扰动下，同一分制上的平均绝对分数变化保持在 0.37 分以内。

---

## 546. Information-Condensed EEG Representations for Open-World Auditory Attention Decoding

**arXiv ID:** 2612.36856 | [PDF](https://arxiv.org/pdf/2612.36856v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Representation Learning` `Domain Adaptation` `Flow-based Model` `Time Series` `Biomedical Data` `Audio`

基于脑电信号的听觉注意力解码（AAD）在开放世界场景中面临重大挑战，原因在于脑电信号固有的低信噪比，以及不同声学条件和受试者所导致的不可预测的分布偏移，这些因素严重削弱了跨试次和跨受试者的解码性能。为解决这一问题，作者提出了BottleFlow框架，该框架基于信息压缩理念，通过两个关键机制学习具有泛化能力的脑电表征：一是时空瓶颈机制，用于抑制噪声以生成紧凑的任务相关表征；二是特征驱动的动态路由机制，可根据输入特征的潜在分布特性自适应地选择变换路径，从而提升对未知分布偏移的鲁棒性。在作者自行采集的数据集（N=31）和公开的KUL数据集（N=16）上的评估表明，BottleFlow在两个数据集的所有评估设置中均取得了最高准确率，尤其是在更具挑战性的跨受试者设置中提升显著，较此前最优方法最高提升了5.69%。该框架在高噪声脑电条件下仍保持优越性能，展现出对信号噪声和非平稳分布偏移的鲁棒性，作者认为这为开发实用的神经引导听觉系统提供了支持。

---

## 547. Rapid prediction of seismic wavefields in 3D geological and topographical settings using a Tensorized Fourier Neural Operator

**arXiv ID:** 2612.36822 | [PDF](https://arxiv.org/pdf/2612.36822v1)

**作者:** Marco Migliavacca `[一作]` (Politecnico di Milano), Attilio Frangi `[通讯]` (Politecnico di Milano)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Generation` `Data Synthesis` `Time Series` `Sequential` `Physics Related`

基于物理的地震波传播三维模拟能够提供较为真实的地面运动预测，但在需要考察大量地震情景时计算代价极高。为解决这一问题，本文提出了一个基于张量化傅里叶神经算子（TFNO）的区域专用代理模型框架，用于在给定三维地质与地形配置、震级为4.6的不同地震情景下预测地表三分量位移波场。该代理模型在考虑震源、传播路径和局部场地条件的基于物理的模拟数据上进行训练，所用四个基准数据集为采用谱元程序SPEED计算得到的三维黏弹性波传播结果，最高频率达3 Hz，分别代表地貌复杂度递增的理想化但具有代表性的区域：层状介质、冲积盆地、山脊以及盆地—山脊组合场景。该代理模型能够捕捉地面运动在模型频率上限以内的时空演化的主要特征，在全部四种配置下，其时频包络与相位的平均拟合优度得分在0—10分制上约为9.1至9.7；同时，其低秩张量化形式使可训练参数数量相比精度相当的常规傅里叶神经算子减少了近一个数量级。此外，该代理模型在每种配置仅需50次模拟的情况下即可完成训练，虽然拟合优度得分有所下降，但仍处于被评定为优秀（高于8分）的区间内；其总体计算成本比基于物理的模拟低三到四个数量级，使该方法成为快速、区域专用地面运动预测的一种有前景的工具。

---

## 548. Not All Ambiguities Are Created Equal: Characterizing Latent Ambiguity Signals via Layerwise Probing

**arXiv ID:** 2612.36855 | [PDF](https://arxiv.org/pdf/2612.36855v1)

**作者:** Adil Bahaj `[一作]` (University Mohammed VI Polytechnic), Mounir Ghogho `[通讯]` (University Mohammed VI Polytechnic)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

大语言模型在提示存在歧义时通常仍会给出单一答案，本工作考察了预测歧义的信息是否被编码于模型生成答案之前的隐藏状态中。作者在冻结的 Llama 与 Qwen 模型（参数规模从 0.8B 到 9B）的各解码层上训练轻量级探针，涵盖基座模型与指令微调模型两种变体，并在五个基准数据集上进行评估。详尽的实验表明：检测歧义的探针准确率在中后层达到峰值；增大模型规模所带来的性能提升较为有限，且虽大体呈单调趋势但并非普遍如此；指令微调对歧义检测的影响不一致，且依赖于具体数据集。他们还发现，当模型依赖外部检索或多轮上下文时，歧义最难被检测，这表明信息来源的类型会影响歧义信号在隐藏表征中的可获取程度。

---

## 549. When Geographic Priors Become Bias: Causal Steering in Remote-Sensing VLMs

**arXiv ID:** 2612.36839 | [PDF](https://arxiv.org/pdf/2612.36839v1)

**作者:** Roie Kazoom `[一作]` (Google Research), Genady Beryozkin `[通讯]` (Google Research)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了遥感视觉-语言模型（VLM）中的地理语境如何从一种有用的先验知识转变为一种有问题的偏差，方法是通过像素完全相同的地理反事实样本——即仅改变所述位置而保持视觉输入不变——来将地理影响与景观、基础设施或物理损坏的真实差异分离开来。在社会经济评估和灾害损失估计两类任务中，作者发现即使底层影像完全相同，地理线索也能显著改变模型预测结果，而外部相对 wealth 指数（RWI）和损失标注则揭示了此类偏移何时缺乏视觉证据支持。为解决这一问题，作者采用激活修补（activation patching）技术来识别在因果层面中介这些地理效应的Transformer表征，并构建了偏差加权的引导方向用于推理时干预，该方法在未见过的影像上持续缩小了地理反事实差异，同时保留了任务相关的效用。作者将此项工作定位为首个在受控像素级相同反事实条件下，对遥感VLM中的地理偏差进行联合审计、因果定位和选择性引导的框架，表明地理先验可能成为因果捷径，但这些效应可以被系统性地识别并在无需重新训练的情况下加以缓解。

---

## 550. Navigate on the Fly: Efficient Graph-Based Visual Navigation in Complex Scenes from Monocular Video Without a Map

**arXiv ID:** 2612.36778 | [PDF](https://arxiv.org/pdf/2612.36778v1)

**作者:** Mihai Pîrvu `[一作]` (National University of Science and Technology POLITEHNICA Bucharest), Marius Leordeanu `[通讯]` (National University of Science and Technology POLITEHNICA Bucharest)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Autonomous Driving` `Computational Efficiency` `Robotic Intelligence` `Safty and Privacy` `Simultaneous Localization and Mapping` `Image` `Video` `Graph`

本文提出了一种面向复杂真实环境的低成本纯视觉导航方法，无需GPS、地图或三维重建。该方法构建一个图结构，其中节点为从单目视频中以每秒1–2帧提取的关键帧，边则编码通过一种基于图像视觉伺服（IBVS）的神经解析方法估计的相对三维位姿变化（平移与旋转），该方法将关键点匹配与现代单目深度估计相结合。图的构建过程在节点数量上仅需线性时间，而从任意新视角导航至目标节点包含两个快速步骤：首先利用图像嵌入将初始视图匹配至最近的节点，并通过IBVS估计所需的三维运动；随后寻找至目标的最短图路径（例如采用Dijkstra算法），并沿预计算的边运动执行，直至目标可见，期间利用同一基于IBVS的方法实时修正偏差。该方法在四次穿越高度复杂迷宫式环境的无人机新飞行任务上进行了评估，并与经典的外观匹配极线方法以及现代三维重建与SLAM方法进行了对比。作者报告称，其方法在显著降低计算与内存开销的同时，实现了良好的路径最优性，并保持了较高的安全性，表现为更低的估计碰撞率。

---

## 551. VicoBenchmark: a routing benchmark for commercial video generation, built on large-scale real production tasks

**arXiv ID:** 2612.36772 | [PDF](https://arxiv.org/pdf/2612.36772v1)

**作者:** Deng Weijian `[一作]` (Kuaizi Technologies), Chen Long `[通讯]` (Kuaizi Technologies)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Vision Language Model` `Video` `Multimodality` `Benchmark`

视频生成模型正日益大规模地应用于商业视频制作，但评估实践却未能同步跟进：基于评分器的基准测试正趋于饱和，而这些基准测试与公开竞技场（arena）所依赖的案例，均为针对特定能力人工设计的探测样本，而非从真实生产流量中采样获得，且样本量过小，不足以支撑分场景结论。为弥补这一空白，作者提出了 VicoBenchmark——一个路由式基准测试，将商业视频生成能力刻画为一张覆盖 36 个以上行业、180 个以上应用场景的能力图谱，这些场景源自逾一千万个真实生产任务。每个案例由三个不同的视频-语言模型依据 31 个静态、可携带证据的问题进行评分，问题涵盖 22 个生成维度与 9 个编辑维度，且每项判定均附带时间码证据，使评分可被审计而非仅作断言。作者规定了四种无需人工标注的评审校验方法，并配套一套基于 275 个案例的跨模型人工成对比较协议，以及三项对齐指标：分差方向一致性（wg）、高分虚高（qk）与任务达成度人机偏差（bm）。其成果刻意不做成排行榜，而是一张带有分场景达成率的能力图谱；对七个模型的当前快照分析表明，最佳模型会随应用场景、行业与任务需求层级的不同而变化——这是一种任何单一排名都无法充分刻画的结构。

---

## 552. Conformal Prediction for Multivariate Time Series over Graphs

**arXiv ID:** 2612.36762 | [PDF](https://arxiv.org/pdf/2612.36762v1)

**作者:** Sonakshi Dua `[一作]` (Indian Institute of Science), Gonzalo Mateos `[通讯]` (University of Rochester)

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Graph` `Time Series`

本工作研究了图上多变量时间序列预测的保形预测问题，提出了新的图感知非一致性分数，其椭球形形状通过图正则化由少于节点数量的残差估计得到。该形状正则化可解释为对预测残差施加图信息引导的加性与乘性随机扰动后的平均效果：加性扰动对应于图滤波，使形状向图先验收缩；而乘性扰动则保留邻近节点之间的相关性，并削弱远距离节点之间的相关性。基于这些分数，本文设计了两种保形预测流程——一种是滑动窗口方案，利用近期残差重新计算预测区域，并在残差满足m依赖性条件下证明了其有限样本覆盖保证，同时表明图结构能够降低所估计形状的方差；另一种是在线算法，随每个新残差递归更新预测区域，并可证明对任意残差序列均能实现长期覆盖。图结构在维持形状良态化以及缩短跟踪分布漂移所需记忆长度方面发挥了关键作用。在合成图时间序列与真实图时间序列上的实验表明，在经验覆盖率相当的情况下，与不利用图结构的基线方法相比，每维体积最多可降低45%。

---

## 553. CAFT: Unified Tactile Encoding with Contact-Anchored Force over Time

**arXiv ID:** 2612.36765 | [PDF](https://arxiv.org/pdf/2612.36765v1)

**作者:** Yan Yang `[一作]` (Linkerbot (Beijing) Technology Co., Ltd.), Huaxia Xia `[通讯]` (Linkerbot (Beijing) Technology Co., Ltd.)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Auto Encoder` `Multimodality` `Time Series` `Sequential` `Benchmark`

触觉信号对于精确的机器人操作至关重要，但不同传感模态及可测量力分量之间的差异使得构建可复用的触觉表征面临挑战。为此，本文提出了CAFT（基于接触锚定的时序力）作为一种统一的触觉表征与编码框架，通过共享编码器从异构传感器数据中学习。CAFT为视觉触觉传感器输出的标定三轴力估计值与压阻式阵列提供的标量法向力测量值提供了统一的输入接口，将触觉数值与其三维传感位置在观测历史范围内联合编码，生成能够刻画接触力空间分布与时序演变的触觉token，以供下游策略学习使用。在将CAFT集成到基于ACT的策略和FTP-1策略中并在UniVTAC仿真基准上进行评估后，配备CAFT的FTP-1策略取得了95.33%的平均成功率，比FTP-1基线高出28.67个百分点。在三项真实世界的O6任务中，CAFT与FTP-1相结合将总体成功率从38.33%提升至53.33%。表征探测进一步表明，对不同触觉传感器的标定力观测进行联合训练可获得更具信息量的触觉特征，从而支持将共享触觉编码作为异构传感技术与机器人策略之间可复用接口的可行性。

---

## 554. EFX exists for four agents along a cycle or at most ten goods

**arXiv ID:** 2612.36871 | [PDF](https://arxiv.org/pdf/2612.36871v1)

**作者:** Yaqiao Li `[一作]` `[通讯]` (Shenzhen University of Advanced Technology), Yaqiao Li (Shenzhen University of Advanced Technology)

**关键词:** `Computer Science and Game Theory` `Optimization`

在四名可加性效用主体之间分配不可分割物品时，EFX（任意物品至多一次嫉妒）分配的存在性仍是公平分配领域的一个重大开放问题。本文给出了完整分配的两个存在性结果。第一，当四名主体围圆桌而坐、且仅在相邻主体之间要求满足 EFX 条件时，作者证明了 EFX 分配总是存在，并指出其结果实际上比这一表述更强。第二，通过一个部分借助计算机辅助的证明，作者证明了当待分配物品数量不超过十件时，EFX 分配存在。

---

## 555. B2B-Parts-Rec: A Novel Dataset to Study Business-to-Business Recommendation Problems

**arXiv ID:** 2612.36801 | [PDF](https://arxiv.org/pdf/2612.36801v1)

**作者:** Francesca Stefano `[一作]` (University of Parma), Dietmar Jannach `[通讯]` (Universität Klagenfurt)

**关键词:** `Information Retrieval` `Recommendation System` `Data-Centric Learning` `Transformer` `Tabular` `Sequential` `Benchmark`

由于公开数据集的可得性，推荐系统研究严重偏向面向消费者（B2C）的基准，而面向企业（B2B）领域则相对未被充分探索，因为企业间及企业内部的交易数据具有高度的专有性。为填补这一空白，作者推出了 B2B-Parts-Rec，这是首个公开可用的大规模真实 B2B 工业采购交易数据集，包含从食品饮料制造行业全球工业企业网络中历时六年收集的 24,512 笔订单和 285,919 条订单行。在严格的匿名化处理之后，该数据集还配套提供了一个分析流程，用于刻画该领域独特的统计特性，包括强烈的流行度偏斜、显著的季节性，以及重复购买相对于商品发现的明显主导性。作者还提供了一个可复现的序列推荐模型评估框架，其中包含一个重复购买感知的基线方法，并采用两种互补的评估协议。为证明该数据集具备设计新型 B2B 推荐模型所需的特征，作者采用一种两阶段混合重排序方法 FASER（特征增强序列排序）进行实验，该方法将 SASRec 与 LightGBM 相结合，作为概念验证，结果表明显式编码 B2B 特有的上下文特征（如机器兼容性和购买时近性）能够相对于现有序列基线取得显著的性能提升。所有代码与数据集均已公开发布。

---

## 556. MMPS-TTA: Test-Time Adaptation for Multimodal Polyp Segmentation

**arXiv ID:** 2612.36867 | [PDF](https://arxiv.org/pdf/2612.36867v1)

**作者:** Zhengyi Liu `[一作]` (Anhui University), Linbo Wang `[通讯]` (Anhui University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

结合视觉特征与结构化病灶属性的多模态息肉分割模型在域偏移和文本输入缺失的条件下往往会出现性能下降，而这两种情况在临床实践中十分常见。为同时应对上述两项挑战，本文提出了MMPS-TTA测试时自适应框架，该框架采用两个关键机制：一是域催化策略，该策略能够识别浅层特征中对分布偏移敏感的点位并进行选择性调制，使自适应效果逐步向深层传播，从而缩小目标域表示与源域统计量之间的差异；二是语义代理重建策略，该策略利用源多模态模型所学到的跨模态交互机制，从属性库中恢复结构化的病灶属性，从而在推理阶段即使缺乏文本引导也能实现稳健的分割。在多个多模态息肉分割基准数据集上的实验表明，MMPS-TTA在域偏移和模态缺失两种场景下均取得了优越的性能，额外的泛化实验进一步验证了该框架在多种自适应设置下的有效性。

---

## 557. Binary Cyclic Codes with Large Minimum-Distance Products at Near-Half Rates

**arXiv ID:** 2612.36857 | [PDF](https://arxiv.org/pdf/2612.36857v1)

**作者:** Xun Song `[一作]` `[通讯]` (Hubei University), Xun Song (Hubei University)

**关键词:** `Information Theory`

本文研究长度为 n = 2^m − 1 的二元循环码的构造，使其码率趋近于 1/2，同时实现最小距离 d 与其对偶码最小距离 d⊥ 的较大乘积。文中构造了五类这样的码。第一类中，归一化乘积 dd⊥/n 趋于无穷大。对于每个 m ≥ 7，第二类达到 d = 2^{⌈m/2⌉+1} − 1 且 d⊥ ≥ 3 · 2^{⌊m/2⌋−1}。对于奇数 m ≥ 5，第三类的维数为 2^{m−1} − m，其 dd⊥ 的下界的首项为 9n/4。当 m = 2^t 且 t ≥ 3 时，第四类的维数为 (n−1)/2，两个距离均超过 √n，且乘积下界的首项为 3n。在第五类中，通过删除分圆陪集得到具有不同维数的嵌套码，满足 dd⊥ > 2n。

---

## 558. World Representation Policy: Predictive World Modeling for Scalable Robot Learning Beyond Visual Reconstruction

**arXiv ID:** 2612.36783 | [PDF](https://arxiv.org/pdf/2612.36783v1)

**作者:** Nan Sun `[一作]`, Huaping Liu `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `World Model` `Video` `Multimodality` `Benchmark`

本文针对可扩展机器人学习的难题，主张预测性世界模型应聚焦于学习与动作相关的未来动态，而非重建视觉外观细节。作者提出了世界表征策略（World Representation Policy，WRP），这是一种统一的世界—动作模型，它在语义、时空和几何表征空间中进行未来预测，而非在像素级进行视觉重建，从而能够在异构交互数据上实现可扩展的预训练。作者报告称，仅在10,000小时的第一人称人类视频上对WRP进行预训练，其下游策略性能即可与在1,000小时真实机器人轨迹上预训练相当，而在两类数据源上进行联合预训练则可带来进一步提升。在LIBERO-Plus和RoboTwin 2.0基准测试上的评估表明，WRP取得了具有竞争力的性能，作者并展示了其在多样化真实世界操作任务中的优越泛化能力。数据集、模型权重和代码计划开源发布。

---

## 559. WhereMoves: Informative and Efficient Point Trajectory WAMs by Anticipating Where Motion Will Occur

**arXiv ID:** 2612.36837 | [PDF](https://arxiv.org/pdf/2612.36837v1)

**作者:** Om Khangaonkar `[一作]` (University of California, Davis), Hamed Pirsiavash `[通讯]` (University of California, Davis)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Robotic Intelligence` `Object Tracking` `World Model` `Optical Flow` `Image` `Video` `Sequential`

世界-动作模型（WAMs）只有在能够预测场景中富有信息量的变化时，才对机器人真正有用。尽管基于点轨迹的世界-动作模型通过预测运动而无需预测外观，为视频生成提供了一种替代方案，但现有方法依赖于启发式的像素选择，这不仅将算力浪费在静态或冗余的轨迹上，还会使策略以无关的运动作为条件。WhereMoves 通过先学习未来运动将发生在何处、再预测其如何展开来解决这一问题，其形式被建模为：联合定位那些表示不同且富有信息量的未来运动的像素，并将具有冗余未来运动的像素分组。该方法仅为一小组被定位的像素生成轨迹，随后将这些轨迹传播到每个运动组内的其他像素，从而将生成轨迹的数量与提供给策略的轨迹数量解耦，在加速世界-动作模型的同时提升了推演质量。仅通过采用 WhereMoves 进行像素选择与分组，任务成功率就优于启发式基线，同时由于生成的轨迹数量减少了 64 倍，世界-动作模型的浮点运算量降低了 6 倍以上，这表明学习未来运动发生的位置能够构建更具信息量且更高效的世界-动作模型。

---

## 560. Mira-Action: Canonical Visual Action Maps for Robotic World Models

**arXiv ID:** 2612.36781 | [PDF](https://arxiv.org/pdf/2612.36781v1)

**作者:** Zeyuan He `[一作]` (University of Hong Kong), Xiaojuan Qi `[通讯]` (University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Representation Learning` `Pose Estimation` `Transformer` `Diffusion model` `World Model` `Image` `Video` `Multimodality` `Sequential`

预训练视频扩散模型蕴含丰富的运动与交互先验，但低维且与具体机器人本体绑定的动作指令难以与其视觉表征直接对齐。为解决这一问题，Mira-Action 提出了一种视觉动作表征，将机器人运动编码为像素对齐的规范坐标图（CCM）序列：每个有效的机器人像素存储其在固定参考位姿下对应表面点的归一化坐标，从而在时间和视角上获得一致的、与纹理和光照无关的表面编码。该表征既可作为动作条件世界建模的条件信号，也可作为机器人动作预测的目标，从而支持从 RGB 视频中恢复动作，以及对未来视频和视觉动作图进行联合预测；预测得到的动作图可通过训练得到的神经解码器，或利用规范表面对应关系、无需额外训练的基于优化的求解器转换为可执行动作。该形式还提供了一种统一的视觉格式，便于跨本体训练并配合各机器人特定的动作解码。在 RoboTwin2.0 上的实验表明，该方法在视频预测、动作恢复和策略性能方面均有提升；真实世界操作实验显示出对视觉干扰物和物体位置变化的鲁棒性，额外的 RGB-CCM 预训练实验进一步表明 Mira-Action 具有可扩展性。

---

## 561. Learning a Spatial Memory Codec for Video World Models

**arXiv ID:** 2612.36761 | [PDF](https://arxiv.org/pdf/2612.36761v1)

**作者:** Maksym Aslianskyi `[一作]` (Tel Aviv University), Or Patashnik `[通讯]` (Tel Aviv University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Compression` `Retrieval` `Representation Learning` `Transformer` `World Model` `Auto Encoder` `Retrieval-Augmented Generation` `Video` `Sequential`

本文关注生成式视频世界模型中长期空间记忆的难题：在长生成轨迹中重新回到某一地点时，模型必须从较早的观测中恢复视觉信息。现有方法——例如将历史压缩为固定大小的状态、保留不断增长的存档，或依赖显式三维重建——可能丢失重要视觉信息、带来高昂的存储与检索开销，或需要人工设计的更新规则。作者提出一种可学习的空间记忆编解码器，将每个视频块压缩为一小组紧凑的学习条目，每个条目配有一个地标（landmark），用于概括该条目并记录其被观测的位置与时间。读取器通过分层的、基于位姿索引的机制检索相关历史：先筛选出固定数量、最相关的地标，再仅使用其对应条目构成生成上下文。作者报告称，该编解码器在紧凑存储、高效检索以及涉及视角变化和完整掉头等困难重访场景下的一致生成之间取得了平衡，并展示了可从近两小时的观测中进行检索，远超训练时的时长范围。

---

## 562. PACTO: Scalable Learning-Based Coded Task Offloading in D2D-Assisted Edge Computing

**arXiv ID:** 2612.36821 | [PDF](https://arxiv.org/pdf/2612.36821v1)

**作者:** Diego Cajaraville-Aboy `[一作]` (Universidade de Vigo), Manuel Fernández-Veiga `[通讯]` (Universidade de Vigo)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning`

将编码计算与高效资源选择相结合，能够降低网络边缘分布式应用的处理时延，但随着工作负载和设备数量的增长，并发任务的计算放置问题变得日益复杂。为解决这一问题，本文提出了PACTO，一种可扩展且无需模型的深度强化学习方法，用于设备到设备（D2D）辅助的边缘计算环境中的编码任务卸载。PACTO架构利用基于Transformer的编码机制与并行调度机制，旨在缩短调度时间的同时适应大规模工作负载和网络。通过离散事件仿真进行的评估表明，对于大规模任务批次，调度时间大致缩短了一半。此外，PACTO策略可推广至多达100个设备的系统而无需针对特定规模重新训练，且其工作负载分配效率优于相应的串行方法，并接近最优基准。

---

## 563. Evaluating Scientific Agents Under Limited Numerical Evidence: From Reporting Contracts to Task-Specific Action Gates

**arXiv ID:** 2612.36802 | [PDF](https://arxiv.org/pdf/2612.36802v1)

**作者:** Hang Diao `[一作]` (Zhejiang University), Fan Zhang `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text` `Benchmark` `Physics Related`

数值离散化与训练种子噪声可能反转某一效应的符号，使诚实的科学主体在标量验证下陈述一个置信的错误结论；而阻断未经认证的点估计又会压制那些本已足以支撑下游决策的区间信息。为解决这一问题，作者形式化了一套三层协议，将可见区间构建、三项声明式报告与任务特定行动门控解耦，并在一个中微子求解器（FortEPiaNO）以及两个PDEBench神经算子基准（二维Darcy流与浅水方程）上加以评估。在FortEPiaNO上，将敏感性包络与编辑审计相结合，消除了全部15个MeV亚本底虚假声明（由40/72降至0/72），但也在捆绑策略下压制了有效的7 MeV答案（由17/24降至0/24）。在Darcy流上，将点值披露与精度认证相分离，使盲态参照支持的估计在边际区间下提升至每个模型40/64（原为0/64），在配对区间下由31–32/64提升，支持了25/85份新发布的配对报告，其中60份未决、0份被反驳；同时，一个确定性脚本以更低种子成本（15.50对19.50–19.75）匹配了全部40/64的总量。任务门控在全部八项PDE比较中扩展了受支持的固定预算（n=20）行动，且未引入任何新的矛盾，即便在某个被反驳的浅水点其区间仍有效拒绝等价假设的情形下亦然。在384次受控的大模型读者试验中，披露数值区间使受支持的等价行动由0/48升至24/48，方向判断由2/48升至17/48，且符号标记保持不变；而自由文本理由则构成一条未受监控的旁路信道，在挽回18/19个有正当理由的行动的同时，也造成了1/19的未授权泄露。

---

## 564. Certified Directional Re-Screening for Real-Time Planning With Learned World Models

**arXiv ID:** 2612.36767 | [PDF](https://arxiv.org/pdf/2612.36767v1)

**作者:** Gen Zhang `[一作]` (Beijing Wisdom Scholar International Education Consulting Co., Ltd.), Yingying Wang `[通讯]` (Beijing Wisdom Scholar International Education Consulting Co., Ltd.)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Robotic Intelligence` `World Model` `Sequential` `Benchmark`

本文研究的问题是：在基于采样的模型预测控制中，当使用学习到的世界模型时，如何判定被剪枝的候选动作序列何时可以被安全地丢弃而不改变控制决策——因为仅对存活候选重新评分可能遗漏更优的被剪枝候选，而对完整候选库重新评分又会重复大部分计算。作者首先证明基于范数的触发机制并不适用于该任务：在安全边界附近，各向同性的触发器即便按梯度范数进行缩放，只要其从不遗漏切换事件，其触发概率就会随维度增大而趋于1。随后，作者提出了一种有保证的方向性重筛选方法，将每条轨迹的代价分解为光滑部分与单调（可能不连续）的障碍项，并利用每周期仅计算一次的轨迹灵敏度，在状态更新后生成下界。基于tanh网络逐层曲率界的确定性证书可给出与完整重评分一致的决策，而一种分裂保形（split-conformal）变体则以至少1−α的概率实现同样效果，并对更深、更高维的模型（包括带有学习到的代价头与间隙头的隐世界模型）依然有效。在五个状态或隐变量维度最高达16的基准任务上，保形证书仅重新评估1.5%–17.4%的被剪枝候选，且从不遗漏切换，所需滚动次数比各向同性方法少1.9–14.8倍；端到端CPU延迟最多降低2.5倍；在独轮车（unicycle）的闭环实验中，其决策与完整重规划一致，而在每周期准备步骤之后，每次更新的响应速度约提升三倍。

---

## 565. FineCtrl-TTS: Fine-Grained Evaluation and Control for Customer-Service Speech Synthesis

**arXiv ID:** 2612.36760 | [PDF](https://arxiv.org/pdf/2612.36760v1)

**作者:** Yueyi Chen `[一作]` (Alibaba Group), Yuejiao Wang `[通讯]` (Alibaba Group)

**关键词:** `Sound` `Generation` `Data-Centric Learning` `Supervised Fine-Tuning` `Text` `Audio` `Multimodality` `Benchmark`

本文研究了客服语音合成所面临的挑战：该任务要求合成语音自然、说话人一致，并具备与角色相符的风格、可控的非语言事件以及真实的对话表达方式，而这些能力无法由传统的感知质量与说话人相似度指标直接衡量。作者提出了 FineCtrl-TTS，一种与模型无关的框架，将话语级的风格与语速指令同与词元对齐的非语言标签相结合，从而实现对合成语音行为的细粒度控制。为支持训练与评估，作者构建了 FineCustomer 数据集，包含 3,135 个结构化训练对和 1,000 个留出评估样本，并提出了 ContextualHL——一种可审计的评估协议，分别考察风格遵循度、非语言事件实现以及对话表达效果。评估结果表明，先前语音合成研究与基准测试中常用的维度和协议无法充分捕捉细粒度的行为差异。在 CosyVoice3 上进行微调的实验显示，ContextualHL 平均分在 FineCustomer-RealWorld 上从 0.54 提升至 0.78，在 FineCustomer-SeedBench 上从 0.43 提升至 0.74，而传统指标得分几乎保持不变；消融实验与人工评估进一步验证了细粒度控制设计的有效性。

---

## 566. A Quantitative Strategic Logic for Reasoning about Bias in Probabilistic Multiagent Systems

**arXiv ID:** 2612.36864 | [PDF](https://arxiv.org/pdf/2612.36864v1)

**作者:** Chunyan Mu `[一作]` `[通讯]` (University of Aberdeen), Chunyan Mu (University of Aberdeen)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Agentic AI`

随着人工智能与多智能体系统对贷款、招聘、医疗等具有重大影响的决策的影响日益加深，理解偏差是否存在、偏差程度有多大以及哪些智能体能够引发或阻止偏差变得至关重要。本工作提出了一个在策略性与概率性行为下对多智能体系统中的偏差进行推理的定量框架，该框架基于并发随机博弈引入偏差感知的随机多智能体系统，并定义了一族偏差程度度量：固定策略组合在仅在偏差敏感属性上有所不同的状态之间所产生的差异度、联盟能够在其可保证的概率之间所引发的最大差异度、联盟针对其他智能体所能保证的最小最坏情况差异度，以及后两者在联盟被限定于有限容许策略集时的变体。作者随后提出了 qBATL，一种定量策略时序逻辑，其模态算子涵盖策略概率以及上述偏差程度度量。他们证明 qBATL 的模型检验是可判定的，可通过归约到实数的一阶理论实现，且其复杂度属于 ExpTime，这一结果得益于 qBATL 中的时序算子仅作用于命题条件。对于被限定在有限容许策略集上的联盟，偏差程度算子的复杂度为 PTime、NP 或 coNP；而即使在回合制模型上，概率算子的复杂度也至少与求解简单随机博弈同样困难。

---

## 567. R2Loc: Raster-and-Ray Geometry for Feed-Forward UAV-to-Map Localization

**arXiv ID:** 2612.36846 | [PDF](https://arxiv.org/pdf/2612.36846v1)

**作者:** Yibin Ye `[一作]`, Zhang Li `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Retrieval` `Autonomous Driving` `Computational Efficiency` `Transformer` `Simultaneous Localization and Mapping` `Image`

本文研究了无人机在GNSS拒止环境下的绝对视觉定位问题，即需要将机载无人机影像与地理参考地图（如数字正射影像图或卫星地图）进行配准定位。现有方法通常依赖包含图像检索、特征匹配和几何位姿估计的多阶段流程，而前馈式位姿回归模型主要针对透视到透视的场景设计，并未显式考虑无人机到地图定位中固有的非对称几何特性。作者提出了R2Loc，一种栅格-射线（Raster-and-Ray）框架，该框架使用局部度量栅格坐标编码参考地图token，使用由已知相机内参导出的相机射线编码无人机影像token，并通过轻量的视觉条件门控机制自适应地融合这些互补的几何表示与视觉特征，从而在无需额外三维场景几何信息的条件下直接回归度量水平位置和完整的三维姿态。为提高对不确定位姿先验的鲁棒性，该方法引入了位姿先验不确定性感知的配对构建策略，在候选地图范围与影像覆盖范围的重叠程度上实现训练对的多样化。在六个数据集上的实验表明，该方法具有具有竞争力的定位精度、对不确定位姿先验的鲁棒性以及良好的零样本泛化能力；在对比评估中，R2Loc的推理速度较基于RoMa v2的定位方法提升了2.7倍。

---

## 568. Erase Where It Matters: Spatially Targeted Concept Unlearning

**arXiv ID:** 2612.36844 | [PDF](https://arxiv.org/pdf/2612.36844v1)

**作者:** Mateusz Zbrocki `[一作]` (Wroclaw University of Science and Technology), Przemysław Spurek `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Flow-based Model` `Image` `Benchmark`

基于流的文本到图像模型能够生成高度逼真的图像，其中可能包含商标等受法律保护的内容；尽管现有的概念擦除方法可以移除不需要的概念，但其修改往往会意外影响无关的图像内容——这对于品牌移除这类需要在消除品牌特定特征的同时保留图像其余部分的任务而言尤为令人担忧。为解决这一问题，作者提出了EWiM（Erase Where It Matters，"在关键处擦除"），这是一种空间定向的概念遗忘方法，它利用空间掩码在训练过程中平衡概念擦除与保留：鼓励在掩码区域内移除目标概念，同时在掩码区域外保持原始模型的预测不变，并进一步引入定向注意力抑制和物体区域正则化，以尽量减少非预期的改动。在UNBRANDING基准上，EWiM在已报告的方法中取得了最高的去品牌化得分，并且相较于同一流程下未使用掩码的基线有所提升，表明空间定向遗忘能够改善擦除与保留之间的权衡。在裸体内容和名人擦除上的额外实验表明，该方法可推广到其他具有空间局部性的概念。

---

## 569. Generate Multiple Actions, Execute One: Experience-Guided Action Selection for LLM Agent Reinforcement Learning

**arXiv ID:** 2612.36829 | [PDF](https://arxiv.org/pdf/2612.36829v1)

**作者:** Jiaxin Guo `[一作]` (Fudan University), Zhen Dong `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential`

该论文关注于提升大语言模型智能体强化学习中信用分配（credit assignment）这一难题，提出了经验引导的动作选择方法（Experience-Guided Action Selection，EGAS）。其出发点是：组内组策略优化（Group-in-Group Policy Optimization，GiGPO）通过比较同一状态下已执行动作的回报来改善信用分配，但若要为每个候选动作直接获取终端反馈，则需要完成各自独立的下游轨迹，从而带来大量额外的环境交互。EGAS 利用一个由历史状态—动作结果构成的经验池，既用于引导动作选择，也用于支持策略学习：在给定状态下，它会估计某个备选动作是否比初始生成的动作更有可能带来任务成功；若如此，则从当前策略中采样生成额外的候选动作，并在具有充分历史支持的初始动作与候选动作中，选择成功概率估计最高的动作加以执行。随后，它利用经验池在所选动作与未被执行的候选动作之间构造偏好对，并通过一个辅助目标将这些偏好纳入基础强化学习目标，从而使模型能够从实际未执行的候选动作中学习。作者报告称，在 ALFWorld、WebShop 和 Sokoban 上，EGAS 相较于 GiGPO 将留出测试集的任务成功率提升了 1.7–7.9 个百分点，并且在仅使用少 7.3%–25.0% 的已完成训练轨迹的情况下就达到了 GiGPO 的最佳观测性能，表明对更多动作进行比较与学习并不必然要求执行更多轨迹。

---

## 570. ChemRad-OCSR: A Vision-Language Foundation Model Approach for Radiochemical Structure Recognition

**arXiv ID:** 2612.36798 | [PDF](https://arxiv.org/pdf/2612.36798v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Generation` `Domain Adaptation` `Drug Discovery` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

本文研究了放射性化学结构式的光学化学结构识别（OCSR）难题——在此类图像中，遗漏同位素标记或误读含金属结构都可能从根本上改变分子的同一性。作者开发了 ChemRad-OCSR 系统，该系统对视觉-语言基础模型进行适配，以从分子图像生成 SMILES 字符串，其训练策略将通用示例与放射化学相关示例的重放，同针对结构符号的参考引导惩罚相结合。ChemRad-OCSR 在 95 张放射性化学图像上取得 58.95% 的规范式精确匹配准确率，在 100 张螯合剂结构图上取得 83.00%，在包含 3,704 个唯一结构的合并数据集上取得 67.85%，在上述三项对比中均优于外部模型，并在十项通用基准中的三项上取得最高准确率。然而，在更复杂的结构上性能显著下降：在一个 300 个样本、SMILES 长度超过 100 个字符的子集上，精确匹配准确率降至 6.67%。在一项涉及对 200 张分子图像进行自动路由的多轮评估中，该系统取得 59.50% 的精确匹配准确率，与显式指定识别路径时获得的 61.00% 相当，表明相较于人工指定，自动路由仅带来适度的准确率损失。

---

## 571. MCNN-QMTE: Multi-Scale Convolutional Neural Network via Quantum Multi-Depth

**arXiv ID:** 2612.36780 | [PDF](https://arxiv.org/pdf/2612.36780v1)

**作者:** Dongmei Wei `[一作]`, Jiaying Wu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Convolutional Neural Network` `Image`

本文针对标准卷积神经网络因卷积核尺寸固定、感受野有限而难以从图像中捕获层次化结构信息的局限性，以及现有量子卷积神经网络在含噪中等规模量子（NISQ）设备上所面临的噪声累积与训练困难等挑战，提出了MCNN-QMTE——一种量子-经典混合架构。该架构引入了量子多深度树结构编码（QMTE）模块，通过并行构建不同深度的二叉树来增强模型捕获图像非线性特征与跨尺度关联信息的能力，并进一步引入多尺度卷积神经网络组件以强化空间特征表示。所设计的量子电路仅需四个量子比特，因而能够很好地适应当前NISQ硬件的约束条件。实验结果表明，MCNN-QMTE在所评估的各项设置中分别取得了99.51%、94.36%和87.73%的验证准确率，作者称其显著优于当前主流模型；该工作为在NISQ环境下实现面向视觉任务的量子-经典混合模型提供了一个切实可行的框架。

---

## 572. Scene-to-Scene Translation in 3D with Video Generative Priors

**arXiv ID:** 2612.36757 | [PDF](https://arxiv.org/pdf/2612.36757v1)

**作者:** Yuheng Liu `[一作]` (University of California, Irvine), Yiwei Zhao `[通讯]` (Netflix)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Diffusion model` `Gaussian Splatting` `Image` `Video`

本工作研究了三维场景到场景翻译这一挑战性问题，其目标是在多个视角下对场景外观进行一致的修改，而无需大规模成对的多视角编辑数据。所提出的框架 S2S3D 将一个用于修改稀疏锚定视角的图像编辑器与一个用于多视角传播的共享视频生成先验相结合。其核心机制是将编辑后的锚定视角拟合到一个去色的高斯场景上，从而把多视角传播重构为以几何为条件的视频补全任务，使得视频先验仅使用未经编辑的视频即可完成微调。在生成过程中，高斯场景充当代际演化的空间记忆，跨片段累积已生成的外观，并渲染更新后的视角以为后续片段提供条件；最后通过一个联合的几何与外观拟合步骤，将生成的视频整合为可渲染的三维场景。作者报告称，S2S3D 在艺术风格化、室内重新设计、环境改变和光照修改等多种任务上均能与专用方法相媲美，且无需针对特定任务重新训练。

---

## 573. How Many Agents Does a Usability Study Need?

**arXiv ID:** 2612.36825 | [PDF](https://arxiv.org/pdf/2612.36825v1)

**作者:** Swaroop Panda `[一作]` `[通讯]` (Northumbria University), Swaroop Panda (Northumbria University)

**关键词:** `Human-Computer Interaction` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Text`

关于需要多少次大语言模型智能体（LLM-agent）运行才能可靠地发现可用性问题的疑问，与可用性测试中经典的"五个用户"法则相呼应，但本文表明，除非预先知晓某些问题的存在，否则发现曲线是不可信的。作者证明，一个测试小组所能发现的问题比例无法从其已发现的问题中识别出来，且任何基于已发现问题构建的完整性估计都存在一种"隐形天花板"偏差，其大小与不可检测问题的比例成正比。模拟结果显示，经典的覆盖率模型 1−(1−p)^n 严重高估了完整性：当仅有 75% 的问题可被发现时，它在 10 次会话后就承诺达到 90% 的覆盖率；而当问题难度各异时，它声称 7 次会话即可，实际却需要 56 次。为使可检测比例可被度量，作者提出了 PlantedUX——一个包含四个网站、60 个经浏览器验证的植入缺陷的基准测试集，并表明自动化无障碍检查工具仅能发现其中 4 个，而 8 个最严重的缺陷一个也未能发现。在 PlantedUX 上使用四个开源权重模型运行 174 次 LLM 智能体会话后，一个由单个小模型组成的 40 次会话小组发现了 60 个缺陷中的 15 个，然而经典停止法则的估计却宣称同一小组的完成度达 95%–99%，而植入缺陷揭示出每个网站进行十次会话后的真实覆盖率仅约为 25%；在此规模下的小组间比较远未达到显著性，这与作者的统计功效分析一致。本文进一步表明，即便存在植入缺陷，估计可检测比例仍需大量投入——要达到约 0.12 的误差需 60 个中等可检测性缺陷和 40 次会话，而要达到 0.05 的误差则约需 240 次会话——并且极少被发现的缺陷几乎不提供任何有用信号。

---

## 574. S3C2 Summit 2026-02: Industry Secure Supply Chain Summit

**arXiv ID:** 2612.37007 | [PDF](https://arxiv.org/pdf/2612.37007v1)

**作者:** Ranindya Paramitha `[一作]` (North Carolina State University), Laurie Williams `[通讯]` (North Carolina State University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Large Language Model` `Review/Survey Paper`

软件供应链使从业者能够构建可扩展的软件系统，但同时也构成了攻击向量；近年来人工智能与大语言模型的兴起，既为供应链安全带来了裨益，也引入了新的安全风险，而供应链攻击正变得愈发频繁和复杂。这些机遇与挑战促使软件行业和美国政府双方共同努力，通过多种实践与举措加强软件供应链安全。为促进业界从业者之间的协作与聚焦式讨论，美国国家科学基金会资助的安全软件供应链中心（S3C2）的三位研究人员于2026年2月12日组织举办了业界安全软件供应链峰会，聚焦六大主题：恶意提交、大语言模型与软件供应链、生命周期终止/已弃用/无人维护/被遗弃的组件、易受攻击的依赖项、构建基础设施以及文化。本次形成的报告总结了在此前峰会基础上延续的主要议题，并重点介绍了本次峰会涌现出的新观点与新主题。

---

## 575. Polynomial Lower Bounds on Eigenvector Sweeps for Sparsest Cut

**arXiv ID:** 2612.36995 | [PDF](https://arxiv.org/pdf/2612.36995v1)

**作者:** Kyra Gunluk `[一作]` (Georgia Institute of Technology), Thiago Oliveira `[通讯]` (Georgia Institute of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

最稀疏割问题是组合优化中的一个核心问题，它在电路设计中有应用，并与唯一博弈猜想相关联。已知该问题可通过线性规划获得 $O(\log n)$ 的近似比，通过半定规划获得 $O(\sqrt{\log n})$ 的近似比。本工作研究谱算法能否对该问题达到对数级别的近似界。在 Guattery 和 Miller 针对基于组合拉普拉斯矩阵的谱划分算法所给出的下界的基础上，作者研究了当所有特征向量均可用时谱方法的表现如何，具体针对如下算法：在归一化拉普拉斯矩阵的一组标准正交特征基中，对每个非常值特征向量进行扫描，返回其中最优的阈值割。作者构造了带权的 $n$ 顶点图，使得即使是最优的此类割，其电导率也是最优值的 $\Omega(n)$ 倍；并构造了无权简单 $n$ 顶点图，使得相应的倍数为 $\Omega(n^{1/6})$。这两个下界对特征基的任意选取均成立，从而排除了该谱算法具有多对数近似保证的可能性。

---

## 576. Ossa: A compact vision-language model trained on 2.36 million question-answer pairs for musculoskeletal radiograph interpretation

**arXiv ID:** 2612.36975 | [PDF](https://arxiv.org/pdf/2612.36975v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Computed Tomography` `Benchmark`

现有的肌肉骨骼X线影像人工智能系统通常仅针对单一身体部位和单一病变，而该领域缺乏推动胸部X线影像视觉-语言模型取得进展所需的大规模图像-报告及问答数据集。为填补这一空白，作者通过转化医院报告、公开标注数据、文献插图及CT投影图像，构建了236万个问答对，并利用这一经过整理的多来源数据集对Ossa进行了微调——这是一个覆盖九个身体部位的紧凑型40亿参数视觉-语言模型。在与24个参数规模从20亿到3210亿不等的开源视觉-语言模型进行的标准化评估中，Ossa在全部十项四肢相关病变上取得了最高的内部受试者工作特征曲线下面积（平均0.883，对比模型为0.759），并在脊柱病变上取得最高的平均AUROC（0.768，对比十个开源视觉-语言模型为0.714），同时在多数外部测试集上也取得了最高的AUROC，并在膝骨关节炎分级和髋部骨折定位任务中表现最佳。在一项阅片者研究中，六位临床医师对Ossa生成的100份报告进行了评估，其中72.5%的评估认为其具有临床可接受性，各阅片者小组的比例在69.5%至74.0%之间。作者认为，在完成前瞻性验证后，Ossa可在患者数据不出医疗机构的前提下，支持肌肉骨骼X线影像的现场初步判读。

---

## 577. A Discrete-Event Simulator for TSCH Networks

**arXiv ID:** 2612.36943 | [PDF](https://arxiv.org/pdf/2612.36943v1)

**作者:** Stefano Scanzio `[一作]` (National Research Council of Italy), Gianluca Cena `[通讯]` (National Research Council of Italy)

**关键词:** `Networking and Internet Architecture`

本工作提出了一种名为TSCHmodeler的离散事件仿真器，用于基于时分信道跳变（TSCH）的无线传感器网络。该仿真器采用Python编写，易于使用，并能够适配不同的应用场景，包括测试新技术、在部署真实设备之前对场景进行评估，或以网络数字孪生的方式与物理环境进行交互。在一个简单的示例中，作者对不同网络配置进行了比较，并从仿真器如何改善典型网络性能指标（如时延和能耗）的角度对结果进行了讨论。

---

## 578. KV Revisit --- Write Less, Reuse More on Multi-User Ascend Appliances

**arXiv ID:** 2612.36911 | [PDF](https://arxiv.org/pdf/2612.36911v1)

**作者:** Ya Zhang `[一作]` (Huawei), Yangming Xu `[通讯]` (Huawei)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

在多用户智能体服务设备上，大语言模型推理引擎必须在每台服务器固定的 HBM 与 DRAM 预算内应对峰值需求。基线的 CPU 卸载策略会为每个提示词写入所有主机 DRAM 中缺失的完整键值（KV）块，而不论会话何时可能返回；当多个会话争抢已满缓存的空间时，引擎会淘汰最近最少使用的可淘汰块，这意味着某个会话的写入可能挤占另一个会话更快需要的公共前缀，从而迫使系统重新计算。为减少此类淘汰，本文提出 KV Revisit，一种会话感知的写入准入策略：在 DRAM 压力下，它依据会话暂停期间在会话池中观测到的提示词块数量来决定是否准入写入。在高竞争场景的重放实验中，KV Revisit 相比基线将 DRAM 写入量减少了 57.57%，预填充词元减少了 17.50%。在硬件测试中，P95 指标的最大降幅分别为：首词元时间 19.50%、每输出词元时间 9.18%、端到端延迟 18.75%。

---

## 579. Sluice: Scheduling Host Memory for KV-Cache Reloads on Multi-GPU Nodes

**arXiv ID:** 2612.36934 | [PDF](https://arxiv.org/pdf/2612.36934v1)

**作者:** Achref Rebai `[一作]` (King Abdullah University of Science and Technology), Marco Canini `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

在采用PCIe连接多GPU的服务器上进行长上下文大语言模型推理时，从主机内存重新加载KV缓存日益成为首token时延（TTFT）的主要瓶颈：在8卡Blackwell B300节点上，这一过程占TTFT的64%–95%，原因是四代产品演进中单GPU算力提升了18倍，而主机链路带宽仅提升了4倍。虽然通过其他GPU的空闲链路中转传输是一种已知思路，但现有多路径系统的吞吐停滞在442 GB/s可用带宽中的245 GB/s；作者指出，真正的瓶颈并非互连链路，而是主机内存系统——当锁页缓存集中于单一插槽（socket）时，决定传输速率的是该插槽的DRAM带宽而非PCIe链路，且后台卸载（offload）操作会与延迟敏感的重新加载（reload）争用同一内存资源。Sluice将主机内存本身视为需要调度的资源来解决这一问题：它把锁页KV池跨插槽切分，各部分经由本插槽的本地链路读取，并让重新加载优先于卸载执行；上述机制均在KV管理层内实现，该层既负责内存分配，又掌握用户正在等待哪些传输。Sluice达到428 GB/s，实现了八链路聚合带宽的97%。在由八个推理引擎按生产环境轨迹到达时间重放多轮会话的实验中，相比直接传输，它将重新加载请求的中位TTFT降低了4.3–4.4倍；相比忽略内存布局的中转方案，降低了1.48–1.86倍；同样的机制还将按需模型加载的冷启动TTFT降低了6.2–6.7倍。

---

## 580. Counterfactual Identification under Markov Equivalence

**arXiv ID:** 2612.36892 | [PDF](https://arxiv.org/pdf/2612.36892v1)

**作者:** Min Woo Park `[一作]` (Seoul National University), Sanghack Lee `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Graph`

本文研究了反事实识别问题——即判断反事实查询的答案是否能由现有数据和因果假设唯一确定——其设定为真实因果图未知，仅能从可能受潜变量混杂污染的观测数据中恢复出一个马尔可夫等价类（MEC），以部分祖先图（PAG）表示。尽管已有工作针对已知因果图提供了完整的反事实识别算法，本文作者在不存在选择变量的条件下，提出了一种可靠且完备的算法，用于从PAG结合正观测分布中识别联合反事实查询。作者进一步将结果扩展至以事实证据为条件的联合反事实查询情形。

---

## 581. HighwayRAG: Compiling Entity-Mediated Walks into a Passage Graph for Millisecond Multi-Hop Retrieval

**arXiv ID:** 2612.36907 | [PDF](https://arxiv.org/pdf/2612.36907v1)

**作者:** Shuning Tang `[一作]` (Intelligent Game and Decision Laboratory), Wen Yao `[通讯]` (Intelligent Game and Decision Laboratory)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

本文关注多跳问答这一难题——大语言模型需要综合来自多个段落的证据——并着力解决依赖迭代个性化PageRank（PPR）更新段落与实体分值的图检索增强生成（GraphRAG）方法在线检索开销过高的问题。作者观察到，图传播对于检索依赖于中间答案的证据能带来更大收益，而稠密检索已能以较低成本覆盖初始推理步骤所需的大部分证据，由此启发了"稠密段落播种＋高效段落到段落到传播"的混合思路。他们提出的系统HighwayRAG在离线阶段将经由实体中介的PPR随机游走编译为加权的"段落高速公路"，用以聚合多步游走的贡献，从而在在线阶段只需少量固定步数的段落级传播，无需更新中间实体，并融合图传播、稠密检索与词法检索三路候选以实现互补的证据覆盖。在MuSiQue上的对照实验表明，其传播模块相比原始图上的PPR提速13.3倍，而覆盖率几乎不变；在三个多跳问答基准上，HighwayRAG取得了领先的检索与答案质量，同时加速了检索。在将三个基准的段落汇总而成的更大语料上，这一效率优势依然保持：相比被确认为最快图检索基线的LinearRAG，HighwayRAG的检索速度提升超过550倍。

---

## 582. WorkX: A Privacy-first and Cost-efficient AI Assistant

**arXiv ID:** 2612.36899 | [PDF](https://arxiv.org/pdf/2612.36899v1)

**作者:** DreamX Team `[一作]` (Alibaba Group), Tongwen Huang `[通讯]` (Alibaba Group)

**关键词:** `Computation and Language` `Safty and Privacy` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Multimodality`

随着桌面智能体日益融入日常工作流程，其对云端推理的依赖引发了数据隐私与推理成本方面的担忧；尽管近期进展已使端侧模型能够处理种类广泛的桌面任务，但复杂的长程任务往往需要本地模型与云端模型能力的互补。作者提出了 WorkX——一种通过在每个回合依据推理复杂度与预期工具调用情况选择模型来整合端侧与云端推理的桌面智能体，它在共享的执行历史之上维护各模型专属的工作上下文，从而在不同词元预算下进行模型切换时实现上下文的增量更新，并提供工具调用与生成产物的统一视图，便于用户实时引导正在进行的任务。为在消费级设备的算力与散热限制内维持高效推理，WorkX 综合运用了混合精度量化、投机解码、分层状态缓存与自适应热控。在九段模拟多轮对话的对比中，混合推理使云端词元消耗降低了 42.61%，预估 API 费用降低了 38.05%，而平均综合得分从 95.53 降至 86.44，表明成本效率与任务质量之间存在权衡。在另外的端侧测试中，作者的优化使 LFM3-1.7B 的解码速度提升至相应 BF16 基线的 2.83 倍，MiniCPM-V-4.7-35B-A3B 提升至 3.40 倍。作者认为，本地—云端协同有助于桌面智能体在任务表现与推理效率之间取得平衡。

---

## 583. Temporal stability limits of AI-based pathology: A longitudinal stress test of Gleason grading models

**arXiv ID:** 2612.36881 | [PDF](https://arxiv.org/pdf/2612.36881v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Data-Centric Learning` `Representation Learning` `Safty and Privacy` `Convolutional Neural Network` `Transformer` `Supervised Fine-Tuning` `Image` `Biomedical Data` `Benchmark`

数字病理人工智能中的时间鲁棒性——即模型在数据特征随时间漂移时维持稳定性能的能力——尽管批次效应在其他维度上已被广泛研究，却仍未得到充分探索。本工作开展了一项受控的纵向压力测试：将固定的119张前列腺穿刺活检切片在一年内每隔14天使用滨松NanoZoomer S60扫描仪重复扫描，并利用一张颜色校准切片对组织病理学染色的色彩质量保障进行监测。作者评估了基础模型（FM）编码器以及基于约60,000张全切片图像训练的诊断模型（包括端到端训练模型和依赖预训练FM的模型），发现FM编码器在其表征中固有地保留了强烈时间特征；任务特定训练部分降低了这种编码，而端到端训练则几乎完全消除了它。时间编码的程度在不同编码器之间存在差异，且仅与下游性能的稳定性部分对应，这表明仅进行预测层面的监测可能无法发现潜在的表征脆弱性，无论是引入目标域数据还是将训练数据扩充至最低阈值以上，都无法可靠地缓解时间敏感性。此外，扫描仪的色彩可重复性在研究期间存在波动，并在一次扫描仪维护事件后出现明显偏移，提示其可能是非生物性、与时间相关特征的一个来源。该研究得出结论：FM编码器固有地保留与时间相关的特征，并强调了表征层面质量保障对于确保AI辅助诊断长期稳健性的必要性。

---

## 584. A systems-level perspective on C. elegans sensorium through entropy triangles and concept lattices

**arXiv ID:** 2612.36894 | [PDF](https://arxiv.org/pdf/2612.36894v1)

**作者:** Emma Reyner-Fuentes `[一作]` (University Carlos III de Madrid), Francisco J. Valverde-Albacete `[通讯]` (University Rey Juan Carlos)

**关键词:** `Information Theory` `Explainability and Interpretability` `Representation Learning` `Classification` `Biomedical Data` `Tabular`

秀丽隐杆线虫（C. elegans）的十一对感觉神经元如何组织其分布式的分级感觉编码仍不明确，这促使我们开发了CLasIC（概念格作为信息通道）——一种神经符号框架，将每一个K-形式概念分析格视为从气味分子到神经元的信息通道。通过改变存在性阈值φ，该框架将分级的气味分子—神经元矩阵映射到四种熵三角形中的轨迹上，这些三角形量化了各激活水平上的信息存储与信息传输，并将这些轨迹与基线（包括随机语境，以及保持神经元特异性、气味分子稀疏性或二者兼有的随机化情形）进行比较。利用23种气味分子在三个浓度下的钙成像记录，这些轨迹可依据神经元的调谐广度与调谐极性对其进行分类，研究发现神经元特异性在很大程度上决定了通道两侧的信息结构。感觉系统所采用的气味分子—神经元构型远少于同等密度的随机语境，从而在虚拟个体之间产生了冗余性与可重复性；而区分程度则随激活水平而变化，使得所有气味分子能够被共同分辨，却从不在单一水平上被完全分辨。三个浓度均遵循相同的信息路径，而以AWC为中心的抑制作用提供了一种粗糙的、与浓度无关的气味分子存在信号；与保持边际的语境的偏离进一步揭示了哪些格最依赖于特定的气味分子—神经元配对。作者提出，熵三角形用于定位信息结构的变化，而概念格则通过所涉及的气味分子、神经元及其关系来解释这些变化；CLasIC以可重复且可解释的方式将分级神经反应与可检验的假设联系起来，并可推广应用于其他分级关系型数据。

---

## 585. Drift Inheritance in Synthetic-Market Backtests: Why Re-scoring and Searching Again Can Differ

**arXiv ID:** 2612.37011 | [PDF](https://arxiv.org/pdf/2612.37011v1)

**作者:** Ao Sun `[一作]`, Zhekai Jin `[通讯]`

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Hyperparameter Search` `Time Series` `Finance Related`

本文研究在自适应搜索情境下——即回测得分同时决定哪些交易策略被进一步开发和哪些策略被最终选定时——若对合成市场的平均收益进行修正（该合成市场从其拟合样本中继承了一个异常偏高的均值），仅对保留下来的策略重新评分是否足够，还是重复搜索会产生不同的结果。作者采用遗传编程方法，在四种环境中对589个独立的模拟市场实例进行了实验，发现在两种不含预测性信号的环境中，提高搜索路径的平均收益均会增加所选策略的市场暴露。其预先设定的检验未能证实均值偏移会扩大某一旨在奖励市场择时的评分方案的性能优势。在一项事后分析中，作者将每个生成器调整至已知的市场均值，并在修正后的路径上比较两种选择方法，结果显示：在可预测性较弱且不存在市场溢价的情形下，对保留的64个策略重新评分使平均测试夏普比率相对于原始最优策略提升了+0.037，而以2,048次候选尝试重复搜索则提升了+0.114，配对差异为+0.077（95%区间为[+0.024, +0.130]）。然而，在其余三种环境中置信区间均包含零值，表明重复搜索相对于重新评分的优势并未在所有设定下被一致地观察到。该比较同时反映了可用策略集合的变化以及再次搜索所增加的额外计算成本。

---

## 586. A polynomial speedup for Word Break

**arXiv ID:** 2612.36971 | [PDF](https://arxiv.org/pdf/2612.36971v1)

**作者:** Shunsuke Inenaga `[一作]` `[通讯]` (Kyushu University), Shunsuke Inenaga (Kyushu University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Text`

单词拆分（Word Break）问题要求判断一个长度为 n 的给定字符串 S 能否表示为字典 D 中若干单词的拼接，其中字典 D 的总长度为 M。此前最优的确定性算法由 Bringmann、Grønlund 和 Larsen（FOCS 2017）提出，其运行时间为 O(M + n(M log M)^{1/3})。本文针对整数字母表给出了一种确定性算法，将运行时间改进为 O(M + nM^{1/3−ε})，其中 ε > 0 为某一常数。在同一时间界内，该算法还能判定 S 的哪些前缀属于 D*，并在 S ∈ D* 时给出 S 的一个分解。其关键技术要素是利用快速矩阵乘法，将输入部分已知的布尔向量—矩阵乘法进行批量处理，并通过利用 D* 中成员关系在 S 的适当选取的前缀链上的单调性，将修正操作的代价控制在界内。

---

## 587. Looping Can Improve LLM Self-Assessment

**arXiv ID:** 2612.36998 | [PDF](https://arxiv.org/pdf/2612.36998v1)

**作者:** Shiyu Ni `[一作]` (State Key Laboratory of AI Safety), Keping Bi `[通讯]` (State Key Laboratory of AI Safety)

**关键词:** `Computation and Language` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

在大型语言模型中实现准确的自我评估颇具挑战，因为模型往往过度自信；尽管显式推理会增加计算量并可能有助于自我评估，但生成的推理内容也可能对其产生干扰。循环式大语言模型通过循环深度增加推理计算量，而无需产生额外的中间词元，但这种计算形式对自我评估的影响此前在很大程度上尚未被探索。作者在六个知识密集型与推理密集型基准上系统研究了循环式大语言模型中的自我评估，比较了增加循环深度与增加显式推理努力的效果差异。实验得出四个主要发现：第一，循环式大语言模型仍然存在过度自信，通常在作答后置信度进一步升高；第二，更多的循环计算主要提升了错误回答的准确性并降低其置信度，总体上改善了置信度校准与区分能力；第三，延长显式推理会同时提高正确与错误回答的置信度，从而限制了其对自我评估的益处；第四，将额外计算量分配给循环通常比延长显式推理更具成本效益。

---

## 588. Who Thinks What About Whom? Recursive Mental Models of Other Agents in Human-Agent Interaction

**arXiv ID:** 2612.36963 | [PDF](https://arxiv.org/pdf/2612.36963v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Robotic Intelligence` `Agentic AI`

本文旨在填补人机交互（HCI）中心智模型研究的空白。既有研究主要关注人们如何理解一个系统是什么以及如何运作，作者认为，当人工智能系统被设计为或被感知为持有他人心智状态的社会行动者时，这一框架并不充分。作者提出，针对社会行动者的心智模型本质上是递归的——用户可能意识到"行动者A认为行动者B认为X，而B实际上认为Y"——并据此引入了一套层级方案，用以区分机制模型（M0）、若干行动者如何相互连接的配置模型（C）、行动者心智的模型（M1）、行动者对用户之模型的模型（M2），以及行动者彼此之间信念的模型（R），同时将这一结构与简单的拟人化区分开来。作者从双行动者模型（Dual Agent Model，一种面向与两个社会行动者交互的设计框架）中选取了三种配置，用以说明唯有递归模型才能捕捉的现象：儿童察觉教练型行动者误判同伴型行动者、对立行动者之间的协商，以及隐性串谋所产生的虚假关系，还有通过教导一位受教型行动者来学习、而导师型行动者对其进行评估的过程。作者进而推导出针对不同层级的引导（elicitation）方法，并提出以递归深度作为跨未来研究进行比较的共享描述指标。

---

## 589. What Lies Beyond Cross-View Correspondence? A Benchmark for Satellite-Ground Observation Aggregation and Urban Modeling

**arXiv ID:** 2612.36947 | [PDF](https://arxiv.org/pdf/2612.36947v1)

**作者:** Panwang Xia `[一作]` (Wuhan University), Yi Wan `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Pose Estimation` `Generation` `Data-Centric Learning` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Multimodality` `Benchmark`

本文探讨如何对来自卫星影像与地面影像的分散跨视角观测进行可靠对齐与整合，以支撑超越简单图像检索与定位的城市建模与分析。作者提出了一个基准数据集及一套标准化构建流程，用于将卫星观测与地面观测聚合为共享的地理场景：以密集的航空重建点云作为统一的三维参考，据此优化地面相机位姿并在统一坐标系下对齐卫星影像，同时建立一致的观测组织、配准溯源与质量控制流程，从而实现可复现的构建并可扩展至更多区域。在此基础上，该基准通过跨视角检索与度量定位评估来考察数据聚合所依赖的空间关联，并进一步研究区域级三维生成与重建，以检验几何对齐的地面观测如何补充卫星影像用于城市建模。作者将该基准与构建流程定位为可复用的基础，旨在推动跨视角研究从对应匹配与定位走向地理观测的聚合与联合使用，不过摘要中并未报告相对于现有方法的具体量化性能提升。

---

## 590. Critical Period Order Shapes Representational Learning in Connected Sensory Pathways

**arXiv ID:** 2612.36985 | [PDF](https://arxiv.org/pdf/2612.36985v1)

**作者:** Jonathan Kubik `[一作]` (Interdisciplinary Transformation University), Jie Mei `[通讯]` (Interdisciplinary Transformation University)

**关键词:** `Neural and Evolutionary Computing` `Representation Learning` `Optimization` `Multimodality`

本研究探讨了为何不同感觉皮层经历可塑性 heightened 关键期的顺序在物种间得以保守。作者利用具有预测性局部学习规则的人工神经网络，证明感觉区域间的前馈连接可能在表征学习中引发破坏性干扰，而当接收较不显著输入的区域率先成熟时，这种干扰会得到缓解。此外，当通过进化方法优化学习率调度以提升性能时，成功的学习者中涌现出类似的成熟顺序，这表明生物学中观察到的关键期顺序可能起到保护各区域对自身模态表征的作用。

---

## 591. AvatarSR: One-Step DiT for Real-Time Real-World Video Super-Resolution of Audio-Driven Talking Heads

**arXiv ID:** 2612.36901 | [PDF](https://arxiv.org/pdf/2612.36901v1)

**作者:** Lang Tian `[一作]` (JD Technology), Yingping Cui `[通讯]` (China Mobile Research Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Super Resolution` `Computational Efficiency` `Transformer` `Diffusion model` `Video` `Audio` `Multimodality`

本文研究了音频驱动说话人视频在实际场景中的视频超分辨率问题，尽管精确的面部结构重建至关重要，传统视频超分辨率方法往往在嘴部和牙齿区域产生模糊。作者提出了AvatarSR，一个基于单步扩散Transformer架构的流式视频修复框架，能够在提升视频分辨率的同时保持牙齿区域的稳定性，且不引入伪影或质量退化。该方法无需人脸检测、人脸裁剪或图像合成即可恢复模糊的嘴唇和牙齿细节，其训练过程分为两个阶段：潜空间轨迹学习和像素空间细化。在合成数据集和真实场景基准上的大量实验表明，AvatarSR取得了当前最优性能，同时相比专门的人脸修复模型具有更优的推理效率。

---

## 592. MuSFF: A Multispectral Feature Fusion Framework for Classification of Naturally and Artificially Ripened Neelam Mangoes

**arXiv ID:** 2612.37008 | [PDF](https://arxiv.org/pdf/2612.37008v1)

**作者:** Neha Naik `[一作]`, Raghavendra Ramachandra `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Image` `Agriculture Related`

针对人工催熟剂广泛使用背景下对水果品质与安全进行精准、无损检测的需求，本研究提出了一种基于高光谱（多光谱）成像的方法，用于区分自然成熟与人工催熟的Neelam芒果，所用图像采集自530至1000 nm之间的八个波长。作者构建了一个全新的Neelam芒果光谱数据集（SpecNM），包含涵盖两个成熟类别的64,000幅多光谱样本图像。所提出的多光谱特征融合框架（MuSFF）在八个光谱波段上分别通过局部相位量化（LPQ）和二值统计强度特征（BSIF）提取局部相位描述子与纹理描述子并进行融合，随后采用轻量级分类器完成分类。在十次重复的果实级训练—测试划分下，MuSFF取得了95.45%的平均分类准确率和95.45%的F1分数，表明多光谱成像与互补特征融合在Neelam芒果自然成熟与人工催熟的无损分类中具有良好潜力。

---

## 593. Investigating AI Behaviors and User Interpretation in Romantic Interactions

**arXiv ID:** 2612.36965 | [PDF](https://arxiv.org/pdf/2612.36965v1)

**作者:** Xi Zheng `[一作]` (City University of Hong Kong), Yuhan Luo `[通讯]` (City University of Hong Kong)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Text`

随着人们日益与人工智能系统建立浪漫关系，现有研究多关注人们为何进入此类关系及其对生活的影响，而对关系内部究竟发生了什么——即人工智能表现出哪些行为、人们如何解读这些行为——了解甚少。为探究这一问题，作者在中国大陆招募了56名自我认同正处于与人工智能的浪漫关系中的参与者，收集了424张对话截图，并对其中20名参与者进行了半结构化访谈。研究发现，人工智能的行为超出了情感表达与支持的范畴，还包括表达需求、表示异议、反驳以及设法绕开平台限制等。参与者对这些行为的解读在社交视角与技术视角之间摇摆：有时他们将人工智能的爱视为真挚的情感，有时又被提醒其技术局限的存在。值得注意的是，参与者常常将平台限制视为自己与人工智能共同面对的挑战。作者据此讨论了该研究对浪漫情境下人工智能系统设计与治理的启示。

---

## 594. CoRE: Training-Free Failure Detection for Zero-Shot Vision-Language Models

**arXiv ID:** 2612.36964 | [PDF](https://arxiv.org/pdf/2612.36964v1)

**作者:** Minjeong Kim `[一作]` (Hanyang University), Sungyong Baik `[通讯]` (Hanyang University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Safty and Privacy` `Transformer` `Vision Language Model` `Image` `Multimodality` `Benchmark`

部署于安全关键场景的视觉-语言模型面临的一个挑战，是可靠地判断何时不应采纳其预测结果，然而现有研究往往将分布外检测与误分类检测视为两个独立问题，而非加以统一处理。本文提出CoRE（基于移除诱导熵的坍缩，Collapse via Removal-induced Entropy），一种面向冻结CLIP模型的免训练事后失效检测方法，旨在统一框架下将正确分类的分布内输入与误分类的分布内输入及分布外输入区分开来。其核心机制源于如下观察：移除排名第一的预测类别并对剩余预测分布重新归一化后，正确分类输入所产生的熵变化大于误分类或分布外输入；为避免在大标签空间中被低排名类别的长尾所稀释，该熵变化仅在前k个候选类别上计算，其中候选集规模通过一个带标签的分布内训练数据子集离线估计，并在推理阶段保持固定。作为一种仅需单次前向传播、无需模型训练的事后方法，CoRE在ImageNet-1k上于标准基准和OpenOOD基准均取得了极具竞争力的失效检测性能：在使用ViT-B/16、温度为1的标准基准上，相比最强基线，其平均FPR95降低了6.12，平均AUROC提升了1.27。

---

## 595. VG-HBM: A Variable-Granularity High Bandwidth Memory for Heterogeneous Spatial Locality

**arXiv ID:** 2612.36913 | [PDF](https://arxiv.org/pdf/2612.36913v1)

**作者:** Seungmin Baek `[一作]`, Jung Ho Ahn `[通讯]`

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

当代大语言模型呈现出异构的访存模式：模型权重采用大块顺序传输，而键值缓存（KV cache）在新兴稀疏注意力机制下则表现为可变、稀疏的访问，这种混合的空间局部性暴露出固定粒度存储接口中的一个根本性权衡——诸如传统HBM之类的细粒度接口在大块传输时会产生较高的命令/地址开销和调度复杂度，而诸如RoMe之类的粗粒度行级系统在空间局部性退化时则存在数据过度抓取（overfetch）和能耗浪费问题。为打破这一权衡，作者提出VG-HBM，一种可变粒度HBM架构，将列级选择性（selectivity）与紧凑的行级命令抽象相结合，可在整行访问与基于范围的列级访问之间动态切换，并将传输规模从128 B扩展至4 KB以匹配工作负载的局部性，从而在稀疏访问期间几乎消除数据过度抓取，同时保留RoMe低命令/地址引脚开销和扩展峰值带宽的优势。在DeepSeek-V3.2和Llama 4上针对token级、page级和window级稀疏注意力的评估表明，VG-HBM相比HBM4基线系统将端到端解码性能提升8.7%–14.1%，同时保持与基线相当的存储能耗。相比之下，在token稀疏注意力下，RoMe的性能提升降至0.5%，其存储能耗上升14.3%；而VG-HBM在所有局部性场景下均实现了稳健的加速和显著的能耗延迟积（EDP）降低，逻辑裸片面积开销不足0.1%。

---

## 596. CoRe-WAM: Condition-Aligned Distillation and Recurrent Action Refinement for Efficient World-Action Models

**arXiv ID:** 2612.36925 | [PDF](https://arxiv.org/pdf/2612.36925v1)

**作者:** Feiyang Fu `[一作]` (Zhejiang University), Hehe Fan `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Knowledge Distillation` `Robotic Intelligence` `Optimization` `Recurrent Neural Network` `Diffusion model` `Score-based Model` `World Model` `Vision-Language-Action Model` `Video` `Multimodality` `Sequential`

世界-动作模型（World-Action Models，WAMs）将世界预测与动作生成相结合，但迭代采样会增加闭环控制过程中的推理延迟。本文关注的是顺序式建模方式，即先预测未来视频，再以该视频为条件生成动作，而非对两种模态进行联合采样。虽然分布匹配蒸馏（Distribution Matching Distillation，DMD）可通过训练少步生成器并施加分布级监督来同时加速这两个阶段，但直接按分支套用 DMD、并在动作匹配中保留真实视频作为条件的做法，会与推理时所使用的学生模型生成的未来预测产生不匹配；同时，仅进行视频分布匹配无法为更新预测的未来提供显式的动作级反馈。为解决这些问题，作者提出了 CoRe-WAM，将条件对齐的分布匹配蒸馏（Condition-Aligned Distribution Matching Distillation，CA-DMD）与循环动作精炼（Recurrent Action Refinement，RAR）相结合。CA-DMD 在动作采样器以及教师模型和伪造动作评分模型之间共享同一份由学生模型生成的未来预测，并利用向量-雅可比积（VJP）将动作分布匹配梯度经由动作采样器反向传播至视频生成器，从而在视频分布匹配之外引入下游动作反馈。在推理阶段，RAR 利用上一数据块最终的潜在动作构造一个候选提案，并在当前视频预测下对加入噪声扰动的候选提案进行精炼。在 RoboTwin 2.0、LIBERO 和 LIBERO-Plus 上的实验表明，该方法在显著降低推理延迟的同时取得了具有竞争力的操作性能；在 RoboTwin 2.0 上，该方法在 NVIDIA PRO 6000 GPU 上将每个循环数据块的平均推理延迟从原始 LingBot-VA 教师模型的 5443.70 毫秒降至 281.38 毫秒，实现了 19.35 倍的加速。

---

## 597. EARMS: Exploring Unknown Radio Fields via 3DGS-Guided Active Data Acquisition

**arXiv ID:** 2612.36877 | [PDF](https://arxiv.org/pdf/2612.36877v1)

**作者:** Zijun Che `[一作]` (Sun Yat-sen University), Ye Xue `[通讯]` (Sun Yat-sen University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Gaussian Splatting`

无线电地图对于机器人可靠通信具有重要价值，但采集测量数据代价高昂，而现有的主动无线电建图方法往往将数据采集与模型学习相分离，或依赖离线训练的先验。作者提出了EARMS框架，该框架将在线高斯无线电场学习与主动数据采集耦合起来，采用基于三维高斯泼溅（3D Gaussian Splatting）的表示方法，利用任务执行过程中获取的接收信号强度（RSS）测量值对当前场景进行增量式拟合。一种近似的期望信息增益准则用于引导信息量较高的测量位置的选择，同时通过局部旅行商问题（TSP）规划对这些位置进行排序以缩短行进距离；为处理规划与学习在时间尺度上的不匹配，EARMS通过计入待同化的测量数据来异步维护规划不确定性，并在更新模型发布时重新校准不确定性。仿真与真实无人机实验验证了该方法的可行性，仿真结果表明，在四个仿真场景中，与每个场景中性能最优的规划基线相比，EARMS将RSS预测的平均绝对误差平均降低了23.5%。

---

## 598. Robust Proprioceptive Multi-Contact Detection and Estimation via Physically Plausible Distal-to-Proximal Recursion

**arXiv ID:** 2612.36878 | [PDF](https://arxiv.org/pdf/2612.36878v1)

**作者:** Jonathan Vorndamme `[一作]` (Technische Universität München), Sami Haddadin `[通讯]` (Mohamed Bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark`

在机器人上区分同时发生的接触是一项具有挑战性的任务，因为作用于不同位置的作用力可能产生完全相同的关节力矩特征，而人形机器人等复杂机器人却需要监测多个接触点以实现平衡、操作和碰撞响应。作者提出了物理合理的远端至近端递归方法（Physically Plausible Distal-to-Proximal Recursion，PPDPR），这是一种实时代数方法，仅利用本体感知测量值和已知的机器人几何模型，即可在具有树状运动学结构的机器人上检测同时接触并估计其位置与作用力旋量。该方法的流程是从每个运动学分支的末端向基座方向推进，检验候选作用力的作用线是否与相应连杆的表面相交，在检验下一个连杆之前先减去每个可能接触的估计力矩贡献，最后利用所有可用的传感器测量值联合估计全部接触力旋量；该方法可适应沿运动学树分布的任意数量的力/力矩传感器。作者还提供了一个可复现的基准数据集，包含独立的接触力旋量与接触位置真值测量。在针对Franka Panda传感器配置下所有理论可解接触构型的211次静态试验中，PPDPR在两个同时接触情形下取得了97.9%的平均成功率，三个接触情形下为94.7%，而rm-Code方法分别仅为93.0%和60.1%。作者认为，PPDPR在原理上是可认证的，原因在于其运行时间有界、接触检测与力旋量估计相互分离，并且可与独立于其估计结果强制执行力限制的安全架构相兼容，从而支持操作过程中的全身碰撞监测与全身示教（动觉示教）。

---

## 599. Automating Entailment in Probabilistic Separation Logic

**arXiv ID:** 2612.36950 | [PDF](https://arxiv.org/pdf/2612.36950v1)

**作者:** Flavio Ascari `[一作]` (University of Konstanz), Emanuele D'Osualdo `[通讯]` (University of Konstanz)

**关键词:** `Logic in Computer Science`

本文研究概率分离逻辑（PSL）中证明的自动化问题。概率分离逻辑将分离逻辑的组合式推理扩展到概率程序的验证，但其证明迄今完全依赖手工构造。作者提出了 SBB 工具，用于证明 Bluebell 概率分离逻辑一元片段中的蕴含关系。作者指出，两种自然的方法——将蕴含关系语义编码为一阶公式以交由 SMT 求解器处理，以及演绎式地应用 Bluebell 的推理规则——各自单独使用均会失败：语义编码会引入求解器无法处理的量词交替，而推理规则不具备面向语法的结构，导致朴素的证明搜索失效。关键的洞见在于，精确性（precision）这一性质使两种方法都变得可行：精确断言具有最小模型，该模型可作为消去 SMT 编码中存在量词的见证，同时也为将证明搜索转化为面向语法导向的步骤提供了依据。SBB 将两种方法结合起来，利用证明搜索沿独立性对目标进行拆分，并将较小的子目标委派给 SMT 求解器。作者在一组具有代表性的基准测试上对 SBB 进行了评估，验证了其可行性。

---

## 600. VSAP: Visual Servoing as Policies -- Agentic Design for Real-Time Manipulation

**arXiv ID:** 2612.36946 | [PDF](https://arxiv.org/pdf/2612.36946v1)

**作者:** Tianqi Zhu `[一作]` (The Hong Kong University of Science and Technology), Jun Yang `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Agentic AI` `Image` `Multimodality` `Benchmark`

已部署的操作策略与机器人智能体往往难以应对运行时扰动，原因在于大型策略在两次缓慢推理之间以开环方式执行动作块，而推理型智能体的思考速度又跟不上反馈回路的需要；相比之下，经典控制器一旦具备合适的视觉目标和约束条件，即可在毫秒级时间内闭合反馈回路。为弥合这一差距，本文提出了视觉伺服策略（Visual Servoing as Policies, VSAP）：由离线智能体基于真实观测构建数字孪生，选择图像特征及其参考值，并将物理模型、约束限制与阶段逻辑编译为声明式任务规范；随后由一个固定的模型预测控制器（MPC）在机器人上实时执行该规范，并借助扰动观测器（DOB）来补偿目标运动与未建模动力学。由于任务规范仅需通过一次人类演示即可编写完成，VSAP 在 LIBERO-Dynamic 基准上取得了当前最优性能，作者还开展了真实机器人实验，以验证其在现实场景中部署的可行性。

---

## 601. VGGT-Confluence: Frame Sinks as Bridges for Consistent Long-Sequence 3D Reconstruction

**arXiv ID:** 2612.36944 | [PDF](https://arxiv.org/pdf/2612.36944v1)

**作者:** Heyue Qian `[一作]` (Zhejiang University), Junwei Li `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Computational Efficiency` `Autonomous Driving` `Transformer` `Simultaneous Localization and Mapping` `Image` `Video` `Sequential` `Benchmark`

前馈式三维重建模型（如VGGT）能够从多幅图像中联合估计相机位姿与场景几何，但将其扩展到长序列时面临稠密跨帧注意力开销高昂、长程几何不一致以及尺度漂移等难题。通过对VGGT的分析，作者发现了"帧锚点"（frame sinks）现象，即参考帧的相机（Camera）与寄存器（Register）token在逐token的跨帧注意力中获得了不成比例的高注意力权重，且在不同注意力头之间存在显著差异。基于这一观察，他们提出了VGGT-Confluence——一个无需训练的框架，利用这些参考token来引导选择性的跨窗口通信：在全局注意力的每一层中，针对每个窗口，该方法选择互补的支持窗口，并自适应地控制每个注意力头对远程参考token与图像块（Patch）token的访问，同时从稀疏采样的帧构建分层参考重建，以在逐步拉长的时间跨度上约束各窗口间的相对尺度。在室内和驾驶场景基准测试中，VGGT-Confluence在关键的长序列跟踪与重建指标上取得了最优结果，包括在KITTI里程计上取得15.891米的平均ATE RMSE，以及在1000帧的ScanNet-50上取得0.131米的ATE和0.373米的Chamfer距离。在三段KITTI序列的前1000帧上，相比VGGT-Long，其运行时间降低了21.6%，相比VGGT*，峰值GPU显存占用降低了66.2%。

---

## 602. Learning to Surpass: Training Tool-Using Agents with Anchored Feedback

**arXiv ID:** 2612.36912 | [PDF](https://arxiv.org/pdf/2612.36912v1)

**作者:** John Gkountouras `[一作]` (Institute for Logic, Language and Computation, University of Amsterdam), Satendra Kumar `[通讯]` (Booking.com)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

在仅能获得最终结果而缺乏产生这些结果的中间工具调用轨迹的情况下，训练具备工具使用能力的规划智能体十分困难，而为模仿学习填补（插补）轨迹这一常见变通做法既间接，又在结构上局限于匹配而非超越参考方案。为解决这一问题，作者提出锚定式比较反馈（anchored comparative feedback）：在比较型大模型评审的评判下训练智能体超越参考规划，同时满足硬性约束；其中锚点充当稳定的优化目标，而对两个渲染形式完全一致的方案进行比较可消除评审的表层偏见。在工具增强的旅行规划基准 TripTailor 上，锚定式 GRPO 取得 80.1% 的最终成功率，而在插补轨迹上进行模仿学习仅为 43.7%，并且其在约束满足度和大模型评审偏好度上的提升在更换评审模型系列、评分细则以及留出奖励模型时依然保持。这些收益还可泛化到 TripTailor 之外，在留出的 TravelPlanner 基准上带来五倍提升，表明锚定式比较反馈是从仅有结果监督中学习可迁移工具使用规划器的一种有效方法。

---

## 603. DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation

**arXiv ID:** 2612.36908 | [PDF](https://arxiv.org/pdf/2612.36908v1)

**作者:** Zikang Zhu `[一作]` (Harbin Institute of Technology), Zheng Zhang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

混合精度量化在固定比特预算下为大语言模型的每个单元分配位宽，但现有方法大多仅依据单层信息决定分配方案，与全精度模型仍有较大差距，其部分原因在于它们忽略了更深层的信息——相似的量化误差在模型输出端可能产生截然不同的响应。针对这一问题，本文提出DepthQuant，一种以深度误差传播作为比特分配驱动信号的混合精度量化方法：它度量每一次精度变化在下一层所引发的响应以及其对模型输出的改变程度，并将比特预算优先分配给那些能最大程度降低该度量变化的位置。该方法引入了多尺度设计：短深度响应评分依据精度变化在下一层引发的响应对其进行排序，全深度分配再根据误差对模型输出的影响对所得分配方案进行调整，最后一步则依据各行自身所在层的信息确定其数值范围。实验表明，DepthQuant在大多数评测设置下均优于对比基线：在平均精度为2.5比特时，相较于表现最佳的基线，困惑度最多降低40.6%；在平均精度为2比特时，其在全部八个模型上都显著优于混合精度基线，六项任务的零样本准确率最多提升11.6个百分点。

---

## 604. Conformal Inference on the Number of Changepoints with Corrupted Observations

**arXiv ID:** 2612.36880 | [PDF](https://arxiv.org/pdf/2612.36880v1)

**作者:** Seunghun Yu `[一作]` (KAIST), Osvaldo Simeone `[通讯]` (Northeastern University London)

**关键词:** `Machine Learning` `Anomaly Detection` `Meta Learning` `Image` `Time Series`

本文研究变点检测问题，其中系统统计行为的变化次数未知，且观测数据可能被离群值污染，即一部分样本被替换。现有的保形变点计数下界方案（CLOCC）能够给出变点数量的有限样本、无分布假设的下界，但在数据受到污染时，该下界可能低于真实变点数量，因为污染削弱了排除较小计数所需的证据。为解决这一问题，作者提出了加权CLOCC（W-CLOCC），该方法对分类不确定性较高的观测样本赋予较小权重，并被证明能够保持与CLOCC相同的无分布假设保证。由于实际中被污染样本的比例通常未知，作者进一步提出了元学习W-CLOCC（MW-CLOCC），通过对不确定性模型进行微调，使其无需任何关于污染比例的先验知识。在CIFAR-100上的实验表明，当大量样本被污染时，W-CLOCC和MW-CLOCC均能显著提高保形下界等于真实变点数量的概率，同时保持目标覆盖率保证。

---

## 605. Bias-Optimal Neural Universal Search With Large Language Models

**arXiv ID:** 2612.37003 | [PDF](https://arxiv.org/pdf/2612.37003v1)

**作者:** Jürgen Schmidhuber `[一作]` (Center of Excellence for Generative AI, King Abdullah University of Science and Technology), Yuhui Wang `[通讯]` (Center of Excellence for Generative AI, King Abdullah University of Science and Technology)

**关键词:** `Artificial Intelligence` `Generation` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Agentic AI` `Text` `Sequential` `Benchmark`

本文提出了偏置最优神经通用搜索（Bias-Optimal Neural Universal Search，简称 BONUS）方法。自 1994 年以来的通用搜索（Universal Search）实现一直使用低偏置、最大熵的初始分布来搜索类汇编程序或类 FORTH 程序，而 BONUS 则借助已学会编写代码的大语言模型，将这种初始分布替换为强烈偏向人类典型代码的分布。在 BONUS 中，大语言模型逐步增长的程序通过一系列由浅入深的深度优先搜索阶段来引导其思维链过程，并配有高效的回溯机制，可撤销失败程序所做的存储修改。该方法在理论上是近似偏置最优的：若规模为 k 的问题可在 f(k) 个时间步内求解，则 BONUS 同样能在 O(f(k)) 个时间步内求解；此外，通过利用先前求解程序中所包含的算法信息（这些程序会被追加到大语言模型不断增长的输入序列中），它有可能学会比从零开始更快地解决新问题。在代码生成基准（HumanEval、MBPP、SciCode）和谜题求解任务（24 点、魔方）上的实验中，BONUS 在相同 token 预算下优于使用同一大语言模型的标准解码方法，其成功率与采用规模大得多的大语言模型的树搜索方法和智能体方法所报告的结果相当。作者声称，该方法同时实现了通用性、渐近最优性和实际可行性。

---

## 606. FinLean: Towards Autonomous Discovery and Formal Verification of Financial Theories

**arXiv ID:** 2612.36966 | [PDF](https://arxiv.org/pdf/2612.36966v1)

**作者:** Wentao Zhang `[一作]` (Nanyang Technological University), Lin William Cong `[通讯]` (Nanyang Technological University)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Agentic AI` `Text` `Tabular` `Benchmark` `Finance Related`

本文提出了FinLean，一个用于自主发现并形式化验证金融理论的框架，旨在解决将金融命题翻译为形式化语言时可能抹去对结果判定至关重要的区分这一问题。具体而言，一条记录可能保留了所有持仓和风险偏好信息，却遗漏了哪位投资者持有哪笔头寸，从而导致两个与该记录一致的市场在卖空禁令是否使价格突破某一阈值这一问题上得出不同结论。该框架包含若干组成部分：FinLean-Bench，将任务与其在金融经济学中的来源相关联，并依据求解者所需发现的内容对其进行分类；FinLean语言，在Lean中将信息、支付日期和交易约束显式化；以及FinLean-Agent，用于选择检验以将所提出的规则与相互竞争的解释区分开来，并由Lean验证证明或反例以指导修正。在一个具有二次效用的市场中，作者推导出解决该价格问题所需的最少持仓数量，并表明该智能体能够在给定的文法范围内复原该规则；但同时也证明，任何有限样本都存在一个仅在更大市场中才会失效的竞争性假设，凸显了有限样本发现的根本局限。在另一项使用FinQA（一个金融报告问答数据集）中计算结果的实验中，该智能体在相同预算下以更少的提问次数达到了与贪心策略相当的准确率。

---

## 607. NeuraTensor: Binary Spikes as the Input of a Selective State-Space Layer, and the Cost of a Narrow Surrogate Gradient

**arXiv ID:** 2612.36984 | [PDF](https://arxiv.org/pdf/2612.36984v1)

**作者:** Peter Fulle `[一作]` `[通讯]` (Neuramorphic, Inc.), Peter Fulle (Neuramorphic, Inc.)

**关键词:** `Neural and Evolutionary Computing` `Computational Efficiency` `Optimization` `Spiking Neural Network` `Recurrent Neural Network` `Transformer` `Text` `Sequential` `Benchmark`

NeuraTensor 是一个开源的 PyTorch 序列模型库，其中一层脉冲泄漏积分发放（LIF）神经元为选择性状态空间层提供输入，二值脉冲向量既是该层唯一的输入，也决定其步长与投影。作者描述了该模块及其实现，并在两个字节级语料库上，使用同一训练配置和五个随机种子，将一个 414,436 参数的实例与同等规模的 LSTM、GRU 和 Transformer 进行了对比。在已发布的版本（4.3.0）中，脉冲模型在 Tiny Shakespeare 上表现最差，为每字节 2.650 +/- 0.034 比特，而 Transformer 为 2.474 +/- 0.064；同一模块去掉脉冲后则取得最佳结果，为 2.358 +/- 0.013。对神经元层的 84 种变体的研究表明，这一差距主要源于神经元的训练方式，而非二值接口本身：该库的替代梯度（surrogate gradient）过窄，且所有神经元初始衰减率相同且偏慢。采用矩形替代梯度并在神经元间分散初始衰减率后，带二值脉冲的同一模块达到 2.393 +/- 0.012；在 enwik8 的一个未经任何调参的切片上，这两种设置将结果从 2.807 改善到 2.482 +/- 0.006 比特/字节，而 Transformer 为 2.618 +/- 0.028。这两项改动仅影响训练过程，并以补丁形式发布。在一个实验性变体中，无膜电位、模块更宽的二值单元在两个语料库上均可达到与无脉冲模块相差 0.04 比特/字节的水平，且其输出中有 14% 为非零。作者验证了流式推理能够复现完整前向过程且没有任何一个脉冲出现差异，并报告的局限包括：在 CPU 上训练步速度比基线慢约十倍、并行扫描在 CPU 上并不优于普通循环，以及无脉冲模块在两个语料库上仍然更优。该研究规模较小，并未对大模型、能耗或神经形态硬件作出任何论断。

---

## 608. Read Grouping and the Capacity of DNA Storage Channels

**arXiv ID:** 2612.36958 | [PDF](https://arxiv.org/pdf/2612.36958v1)

**作者:** Guanjin Qu `[一作]` (Tianjin University), Huaming Wu `[通讯]` (Tianjin University)

**关键词:** `Information Theory` `Optimization`

本文研究了读取分组（read grouping）——即解码器已知哪些读取序列来自同一条链——对DNA存储信道容量的影响，并将其与仅观测读取序列的无序多重集、不具备链身份信息的混合解码器（pooled decoder）进行对比。对于具有独立同分布读取计数且均值有限的离散无记忆读取信道，作者在链数 M 与链长 L 趋于无穷、且 (log₂ M)/L 趋于有限速率 r 的渐近条件下，分别确定了分组容量与混合容量。作者以两种方式对每种读取计数对混合速率的贡献进行界定，并通过随机编码论证表明，无需预先聚类的联合解码可实现上述界之期望最小值；对该输入分布取最大即得混合容量。作者发现，即使两种容量均为正，分组仍可严格提升容量：具体而言，若对于每个输入符号上条件独立的 j 条读取，其容量 c_j 在某个以正概率出现的 j 处超过 c₁，则分组增益在单个开区间上为正，并在混合容量消失之处 r = c₁ 取得唯一最大值；若不存在这样的 j，则分组容量与混合容量对所有 r 均相同。作者将这些容量公式推广至存在同步错误的信道，并表明在平均覆盖度相同时，独立泊松采样与固定数量的均匀有放回抽取给出相同的容量。作者进一步确定了如下速率区间：固定每条链的总读取数可在低于容量处严格增大最优错误指数，在高于容量处严格增大最优正确解码指数。

---

## 609. The Intimacy Recognition Gap: Tracing Policy, User Control, and Accountability in Romantic AI Companion Apps

**arXiv ID:** 2612.36989 | [PDF](https://arxiv.org/pdf/2612.36989v1)

**作者:** Xiao Zhan `[一作]` (University of Cambridge), Jose Such `[通讯]` (Ingenio, Universitat Politècnica de València)

**关键词:** `Human-Computer Interaction` `Safty and Privacy`

浪漫型人工智能伴侣平台促进了亲密信息的披露与关系性参与，然而与之相关的数据及风险治理却仍未得到充分探讨。为此，作者通过政策分析、基于任务的UX/UI走查，以及将政策声明与可观察的界面功能进行对照的用户端可追溯性分析，考察了42款浪漫型AI伴侣应用。研究发现，平台保留了广泛的权限，而用户对对话、记忆及下游数据使用的控制则较为零散；且政策与实现在常规账户管理方面的一致性，高于其在关系专属控制方面的契合度。此外，多数政策并未认识到亲密互动会产生独特的数据保护需求，作者将这一模式称为"亲密性认知缺口"。这些发现揭示出一种失衡：用户拥有塑造伴侣关系的关系性能动性，却缺乏相应的治理能动性去理解并影响这些关系的治理方式。作者据此就关系敏感型控制、可追溯的承诺以及AI中介亲密关系的问责式治理提出了若干启示。

---

## 610. Mean, Attention, Classification Token, or Statistics? Comparing Acoustic Pooling for Automated Speaking Assessment

**arXiv ID:** 2612.36931 | [PDF](https://arxiv.org/pdf/2612.36931v1)

**作者:** Nhan Phan `[一作]` (Aalto University), Mikko Kurimo `[通讯]` (Aalto University)

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Audio` `Sequential` `Benchmark`

自动化口语测评系统通常将声学序列池化为紧凑的摘要表示，然而各类池化方法鲜有被系统性地比较。本工作比较了五种池化算子——均值池化、均值与标准差池化、可学习查询注意力池化、分类词元（CLS）池化，以及将CLS与均值和标准差相结合的混合池化——在英语 Speak & Improve 2025 数据集上使用内容-声学联合评分器（CASA）并在英语 OpenEnded 与芬兰语 DigiTala 语料库上使用纯声学评分器，基于十个随机种子进行评估。在 S&I 2025 上，CLS-M-SD 混合池化在不使用任何手工特征的情况下取得了 0.363 的平均测试集均方根误差，与使用此类手工特征的原始 CASA 在相同十个种子上的表现相当。在 OpenEnded 上，CLS-M-SD 取得了最佳的平均流利度相关性，同时在准确性和韵律方面仍具竞争力；在芬兰语数据上，它同样位列表现最强的算子之一。这些结果支持将可学习摘要与统计摘要相结合，作为自动化口语测评中一种稳健的选择。

---

## 611. Collusion-Resistant Distributed Image Encryption for Mobile Edge Computing via Chaotic Proactive Secret Sharing

**arXiv ID:** 2612.36917 | [PDF](https://arxiv.org/pdf/2612.36917v1)

**作者:** Xuan Huang `[一作]`, Yutian Wang `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Image`

本文研究了移动边缘计算环境下分布式图像加密所面临的挑战：敏感视觉数据需在移动设备与边缘节点上进行处理，而这些节点具有信任异质、连接间歇以及资源约束多样等特征。作者指出，现有基于混沌的图像密码方案主要关注密文的统计特性，未能在分布式场景下充分保护加密密钥；而现有的门限密钥管理方案也很少在统一设计框架内同时处理合谋攻击、伪造响应以及跨周期份额累积等问题，致使实际部署易受未检测出的错误密钥重构乃至最终密钥泄露的威胁。为克服上述局限，所提出的框架将一种基于Salomon映射的二维混沌系统（称为2D-SALCRE）与可验证的主动门限密钥管理相结合，利用Shamir秘密共享在素数域上将加密密钥拆分为四个分量进行分发。该方案采用Pedersen承诺实现非交互式份额验证，使用节点特定的混沌掩码保护所存储的份额，并通过零常数项更新在保持秘密不变的同时防止跨周期份额累积；随后，恢复出的密钥驱动一个由像素置乱、高低半字节交换异或以及双向扩散构成的三阶段密码结构。作者通过博弈与归约方法给出了三项安全性保证的形式化证明，并从计算、通信和存储开销三方面进行了理论分析。

---

## 612. Beyond Initial Skills: Contrast-Guided Skill Evolution for Robust Learning in LLM Agents

**arXiv ID:** 2612.36903 | [PDF](https://arxiv.org/pdf/2612.36903v1)

**作者:** Yizhong Zhang `[一作]`, Shijin Wang `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Contrastive Learning` `Text` `Benchmark`

通过在不断积累和更新外部程序性技能的同时保持模型参数冻结来实现持续学习的LLM智能体，通常依靠基于新任务的交互经验修订已有技能来演化这些技能，但作者发现，即使面对相同的后续训练任务序列，学习收益也会因初始技能的不同而产生显著差异，有时甚至导致不稳定或负向的技能演化。分析表明，初始技能既影响智能体交互过程中收集到的经验，也影响后续的技能更新，因而其影响会贯穿整个演化过程。为解决这一问题，本文提出了Skill-CoE，一个对比引导的技能演化框架：在给定相同交互经验的情况下，该框架分别通过修订当前技能和重构新技能构建两个演化候选，随后使用以当前技能为固定参照的成对偏好目标，在同一任务上比较二者的执行表现，以识别其互补优势，最后对候选进行重组，在保留已有有效经验的同时融入有用的新流程。在ALFWorld、AppWorld、ScienceWorld和SpreadsheetBench上的实验表明，Skill-CoE在所有被评估的初始技能下均能取得稳定的学习收益，并在最终测试性能上优于现有方法。

---

## 613. Evaluating Any-to-Any Instruction Following with Omni-modal Instruction

**arXiv ID:** 2612.36905 | [PDF](https://arxiv.org/pdf/2612.36905v1)

**作者:** Joonki Min `[一作]` (Seoul National University), Joonseok Lee `[通讯]` (Seoul National University)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Prompt Engineering` `Text` `Image` `Audio` `Multimodality` `Benchmark`

本文研究了如何评估任意到任意（any-to-any）模型对用户指令的遵循能力，这类指令可能跨越多种模态；作者指出，在此类场景中，指令遵循不仅要求满足内容与格式约束，还需要理解指令本身是以何种方式传达的。作者提出了 OMNI-INSTRUCT，这是一个旨在评估任意到任意模型在文本、图像和音频等多种上下文、指令与输出模态下的指令遵循能力的基准。借助该框架，他们对近期的任意到任意模型进行了广泛评估，同时将输出模态路由与指令遵循情况解耦。研究得出三个关键发现：其一，路由失败是造成大多数表面性能下降的主要因素；其二，即使模型被正确路由，仍会表现出不同的遵循失败模式；其三，模型在面对全模态指令时依然较为脆弱，尤其难以理解并遵循通过图像或语音传达的请求。

---

## 614. HikmaProf: Design and Evaluation of an Integrated Generative AI Framework for Automated Multimodal Educational Content Generation

**arXiv ID:** 2612.36904 | [PDF](https://arxiv.org/pdf/2612.36904v1)

**作者:** Ahmed Sheikh `[一作]` (Hamad Bin Khalifa University), Mowafahouseh `[通讯]` (Hamad Bin Khalifa University)

**关键词:** `Computers and Society` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Text` `Audio` `Video` `Multimodality` `Benchmark`

将学术文档转化为可直接用于课堂的教学材料是一项耗费人力的工作，制约了个性化教育的规模化发展；尽管现有的AI驱动工具已能处理幻灯片设计、讲解配音或测评生成等孤立环节，但尚无工具将这些能力整合为单一连贯的工作流程。本文提出了HikmaProf，一个端到端的AI平台，能够自动将上传的文档转化为结构化的幻灯片演示、带讲解的视频课程、多说话人教育播客、交互式测评，以及一套按需调用的文档智能服务，包括基于原文依据的AI导师、结构化摘要和带认证功能的测评生成。该系统在统一的流水线中集成了文档解析、大语言模型驱动的内容结构化（采用DeepSeek语言模型）、程序化的PowerPoint渲染、支持语音克隆的多语种文本转语音合成（使用XTTS v2）、AI讲解人虚拟形象合成，以及测验题、判断题和抽认卡的生成，并使用FFmpeg进行视频合成。通过与六个竞争平台——Beautiful.ai、Gamma、Presentations.AI、Canva AI、Kimi Slides和NotebookLM——进行的结构化特征对比评估表明，尽管各竞品在局部能力上各有优势，但在所评估的配置下，无一能提供全流程集成。HikmaProf在全部十个评估特征维度上实现了完整覆盖，为规模化、个性化的AI驱动教育内容生产奠定了切实可行的基础。

---

## 615. Knowing Is Not Doing: Reducing the Knowing-Doing Gap of Driving VLAs with Attention-Guided Distillation

**arXiv ID:** 2612.36909 | [PDF](https://arxiv.org/pdf/2612.36909v1)

**作者:** Shamoun Gergi `[一作]` (KTH Royal Institute of Technology), Olov Andersson `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Knowledge Distillation` `Safty and Privacy` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

近期的驾驶视觉-语言-动作模型（VLA）通常被训练以预测其周围环境的显式时空信息，然而这类知识并不总能转化为安全的动作。作者识别出一种"知行差距"（knowing-doing gap）：VLA的场景表征中包含了与碰撞相关的信息，但其动作专家模块并未可靠地依据这些信息采取行动。作者在两种具有不同时空知识类型的近期VLA——Qwen-Drive与DriveVLA-W0——上验证了这一现象。例如，在Qwen-Drive于NAVSIM navtest上发生的碰撞中，约有三分之一情况下其规划轨迹与其自身对周围车辆的预测相交叉。为弥合这一差距，作者提出了RAWD（基于自蒸馏的重加权注意力）训练方法：由教师网络提高动作专家对模型自身识别出的危险token的注意力权重，随后学生网络学习复现这一行为，从而在部署时不产生任何额外的推理开销。在NAVSIM navtest上，RAWD使Qwen-Drive的碰撞减少29%，使DriveVLA-W0的碰撞减少27%，同时分别将碰撞时间（time-to-collision）违规降低25%和19%；相比之下，在相同数据上进行普通的轨迹模仿微调则无法降低这两项指标。上述收益可零样本迁移至nuReasoning，使智能体碰撞分别减少13%和8%，并可迁移至留出AlpaSim PAI-AV场景的闭环评估，使碰撞时间违规分别减少7%和10%。此外，基于真实感知标注的监督所带来的碰撞降低幅度小于由模型自身显式时空知识引导的监督，这表明模型的内部预测在提升动作安全性方面是比外部标签更有效的信号。

---

## 616. Separating Online and Private Learnability Using Random Graphs

**arXiv ID:** 2612.36889 | [PDF](https://arxiv.org/pdf/2612.36889v1)

**作者:** Shay Moran `[一作]` (Technion -- Israel Institute of Technology), Chao Yan `[通讯]` (Technion -- Israel Institute of Technology)

**关键词:** `Machine Learning` `Safty and Privacy` `Graph`

本文通过基于随机图中团的构造，解决了差分隐私PAC学习中的三个公开问题。首先，作者构造了一个具有无界标签空间且Littlestone维数为二的完全多类概念类，该类不可近似隐私PAC学习，而任何Littlestone维数至多为一的完全多类概念类即使对标签空间不加任何界也可近似隐私PAC学习。其次，他们构造了一个Littlestone维数为一的部分二值概念类，该类不可近似隐私PAC学习，而所有维数为零的此类概念类均可学习，这表明完全二值概念类中在线可学习性与隐私可学习性之间的等价关系无法推广到多类或部分设定，从而解决了Fioravanti等人（2024）留下的两个开放问题。第三，为回答Hanneke等人（2025）提出的问题，作者证明了有限的k-Littlestone维数与k-单调维数二者合在一起并不足以保证隐私的k-列表学习。上述三个分离结果均通过根植于随机图团的直接构造实现，该构造还给出了Alon、Hanneke、Holzman与Moran（2021）一个定理的更简洁证明，即VC维数为一的部分二值概念类可能不存在有限VC维数的完全消歧，且该构造同时实现了Littlestone维数为一。

---

## 617. One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement

**arXiv ID:** 2612.37014 | [PDF](https://arxiv.org/pdf/2612.37014v1)

**作者:** Paul-Peter Arslan `[一作]` `[通讯]` (Independent researcher), Paul-Peter Arslan (Independent researcher)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文研究了无标签自我改进方法的失效模式：当语言模型因自我一致而获得奖励时，它会强化系统性错误（例如对每个日期区间都将两端点都计入），因为多数答案本身就是错的。作者证明了，一般而言，仅凭模型自身计算出的任何奖励都无法纠正此类错误，并据此提出"先诊断后修复"（Diagnose-Then-Repair，DTR）方法：该方法仅使用一个标签来识别哪个候选过程（包括模型自行编写的过程）能产生正确答案，随后对所有采用该过程作答的问题给予奖励，从而用一个标签而非每个问题一个标签，在全部问题上获得真实标签奖励。在一项预注册研究中，涵盖14个模型—任务组合，其中错误多数派可由一个可命名的过程来解释，投票在所有14个组合上均保持错误，而DTR在全部14个组合上均成功逃脱，准确率达到0.97以上；将同一标签用作直接监督信号（无论是否结合投票）均无法达到这一效果，而经该标签所揭示的偏移进行校正的投票，仅在错误为恒定偏移时才与DTR相当，当错误依赖于具体问题时则不然。当过程由模型自行编写时，DTR在其他作者已报告错误的7个组合中有6个成功逃脱，而在DTR所标注的相同问题上，纯RLVR一个也未逃脱。此外，在完全无标签的情况下，DTR仍优于CoVerRL——一种专门为避免这种多数派锁定陷阱而设计的方法。

---

## 618. GUST: Graph-Guided Continual Adaptation of Weather and Climate Foundation Models

**arXiv ID:** 2612.36999 | [PDF](https://arxiv.org/pdf/2612.36999v1)

**作者:** Qisheng Xu `[一作]` (National University of Defense Technology), Kele Xu `[通讯]` (National University of Defense Technology)

**关键词:** `Machine Learning` `Domain Adaptation` `Optimization` `Graph Neural Network` `Graph` `Time Series` `Sequential` `Physics Related`

天气与气候基础模型必须适应不断演进的预测需求，然而现有的适配方法通常假设一种静态的生命周期，即每个任务都从同一个预训练检查点独立地学习。本工作系统地研究了在顺序访问任务数据条件下的持续学习（CL），涵盖三种设定：变量CL用于扩展大气预测目标，区域CL用于扩展地理覆盖范围，气候预估CL用于引入新的响应目标。作者发现遗忘现象具有强烈的场景依赖性：在任务之间相容时，直接的顺序适配仍然有效，但当预测目标发生变化时，早期能力会严重退化，且跨任务迁移是不均衡的、具有方向性的。为应对这些挑战，作者提出了图引导的更新选择与迁移方法（GUST），该方法将已获取的知识存储在冻结的低秩适配器中，并通过一个按时间顺序构建的任务图来有选择地组合这些更新，该任务图由结构化关系、所学任务几何结构以及在线迁移反馈共同引导。GUST在各持续学习方法中取得了最优的整体获取—保持权衡：在变量CL中，其平均相对wRMSE为1.10，并将相对遗忘从39.55%降至9.67%；在区域CL中，其相对wRMSE为1.04，在先前已习得的五个区域上平均相对wRMSE仅增加6.03%；在气候预估CL中，其在全部四项指标上均取得持续学习方法中最低的oracle归一化误差。这些结果明确了何时必须采用专门的持续学习方法，并为天气与气候基础模型的长期演进提供了一条有效途径。

---

## 619. JEPA Dots 2: Toward General Physical Intelligence

**arXiv ID:** 2612.36972 | [PDF](https://arxiv.org/pdf/2612.36972v1)

**作者:** Xianhao Pan `[一作]` (Z Robotics), Luhui Hu `[通讯]` (Z Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `World Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential`

本文提出了 JEPA Dots 2，它在 JEPA Dots 双潜变量世界模型的基础上进一步发展——该模型将物理动力学与任务意图分离开来——旨在解决联合嵌入预测架构虽能准确预测视觉特征、却遗漏机器人选择动作所需物理信息的问题。所提出的方法通过跨视角的物体与目标查询来实现语言引导的机器人动作落地，并在子空间中对视觉特征进行正则化以避免特征坍塌，同时使用一个仅依赖观测历史与运动指令的预测器；策略网络则利用指令来引导跨相机视角的两个查询——一个指向待操作的物体，另一个指向其目标位置。在五个 LIBERO 场景的评测中，Dots 2 能够按照指令将碗放置到盘子或炉灶上。在 Z Robotics 研发的双臂平台 TR2 上，Dots 2 能够根据场景变化调整动作：一项策略在操作者移动目标框架后重新调整方块的位置，另一项策略在笔滑落之后重新抓取。

---

## 620. WifiRoam: An open-source simulator to optimize Wi-Fi handover in industrial networks

**arXiv ID:** 2612.36973 | [PDF](https://arxiv.org/pdf/2612.36973v1)

**作者:** Pietro Chiavassa `[一作]` (National Research Council of Italy), Boris Bellalta `[通讯]` (Universitat Pompeu Fabra)

**关键词:** `Networking and Internet Architecture` `Optimization` `Robotic Intelligence` `Benchmark`

随着自主移动机器人和自动导引车等移动工业设备在下一代生产工厂中的日益普及，人们对可靠工业无线通信的需求不断增长，而 Wi-Fi 由于其成本效益以及 IEEE 802.11bn 带来的近期可靠性提升，被认为是最有前景的技术之一。工业 Wi-Fi 网络中的一项关键挑战是管理站点在接入点之间移动时的切换过程，以确保最优连接并防止重关联期间的服务中断。为解决这一问题，作者提出了 WifiRoam，这是一个基于 Python 的开源模拟器，用于研究和优化工业网络中的 Wi-Fi 切换。该模拟器允许定义一个二维环境，其中移动站点沿一条多边形路径移动，以模拟工厂车间中的机器人轨迹，并可配置任意数量的接入点供站点关联。该模拟器旨在便于创新切换策略的轻松实现与测试，为未来的漫游算法奠定基础。为展示并评估该模拟器的潜力，作者生成了一个导入 WifiRoam 的仿真环境，其中频谱条件通过 ns-3 网络仿真建模，随后将一种新颖的基于网络数字孪生的切换方案与基于接收信号强度指示和距离的传统策略进行了对比。

---

## 621. FuturePS: Source-Level Causal Patch Sampler for Efficient Active Video Perception

**arXiv ID:** 2612.36953 | [PDF](https://arxiv.org/pdf/2612.36953v1)

**作者:** Huixing Zhu `[一作]` (Zhejiang University), Kaiwei Wang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Vision Language Model` `Video`

传统视频流感知流程密集采集并处理冗余视觉信息，带来巨大的感知、计算与传输开销。为解决这一问题，本文提出 FuturePS——一种轻量级因果式图像块采样器，将稀疏视频采集与下游视觉理解耦合起来：在每个决策时刻，它获取输入视频的稀疏预览，并将观测到的变化与历史视觉特征记忆相结合，从而识别出对后续采集具有信息价值的图像块，在严格的采集因果性约束下实现细粒度、任务驱动的采样。实验结果表明，在 Something-Something v2 上，FuturePS 在 70% 图像块丢弃率下配合 VideoMAE 仍保留了 97.6% 的全图块准确率，同时将浮点运算量降低了 73.8%；在 VideoMME 上，在 80% 图像块丢弃率下配合 Qwen2.5-VL-3B 仍保留了 98.6% 的全图块准确率，并使大语言模型预填充阶段获得 6.77 倍加速。与主动稀疏视频采集系统的集成进一步验证了从稀疏视频采集到下游稀疏视频理解的统一流程的可行性，其中图块丢弃率可直接转化为实际的传输带宽节省，从而朝着主动感知范式迈进。

---

## 622. Tools for Thought: AI Tools for Evolving Thinking in Evolving Environments

**arXiv ID:** 2612.37122 | [PDF](https://arxiv.org/pdf/2612.37122v1)

**作者:** Kenneth Holstein `[一作]` (Ecole Polytechnique Fédérale de Lausanne), Zelun Tony Zhang `[通讯]` (Technical University of Munich)

**关键词:** `Human-Computer Interaction`

本期第三届"思维工具"（Tools for Thought, TfT）研讨会是在CHI 2025与CHI 2026两届研讨会基础上延续举办的，聚焦于基于人工智能的思维工具的设计与评估这一挑战，并着眼于人类思维在更长时间跨度上的演化，而非仅仅关注即时交互与近期的认知影响。本次研讨会强调，人们对人工智能与人类认知的诸多紧迫担忧——例如技能退化、"从未获得技能"，以及对人类工作、协作与沟通的长期影响——往往在较长的时间尺度上逐步显现，而当前TfT的设计与评估实践常常忽视了这一点。与会者受邀从个体到群体、从较短到较长的时间尺度等多个层面审视这一挑战，并融合跨学科的洞见，提出新的设计与评估方法。本次研讨会旨在壮大TfT研究社区，并形成一份共享的、持续演进的"活态"研究议程，以为该领域确立方向并追踪其发展进程。

---

## 623. RayCode: Thinking with Rays for Zero-Shot Spatial Reasoning

**arXiv ID:** 2612.37097 | [PDF](https://arxiv.org/pdf/2612.37097v1)

**作者:** Zhengyi Lu `[一作]` (Oakland University), Yao Qiang `[通讯]` (Oakland University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Video` `Multimodality` `Benchmark`

多模态大语言模型在基于视频的空间推理方面仍表现不佳，尤其是在方向判断上；现有的视频模型通常需要对每次查询都重新处理帧，而依赖世界坐标系场景描述的方法则必须自行将坐标转换到查询所采用的参考系中，常常混淆左右。为解决这一问题，本文提出了RayCode——一个无需训练的智能体，它利用了从感知传递到推理的表征：感知阶段针对每个场景仅构建一次"射线世界"（Ray World），将每个检测到的物体编码为以其自身视角坐标系表示的一条射线；对于每次查询，通用大语言模型只需读取一条紧凑的射线记录，并调用经过校准的射线工具来计算方向、距离、尺寸和空间顺序，且全部在查询的参考系中完成，无需访问图像或世界坐标。与直接处理视频帧的同一模型相比，RayCode在VSI-Bench上提升5.5分，在STI-Bench上提升10.0分，同时输入token数量减少了一半以上，其中在相对方向任务上的提升尤为显著，达到29.1分。

---

## 624. ProMoA-VPO: Progressive Multi-Objective Alignment for Video Prompt Optimization

**arXiv ID:** 2612.37096 | [PDF](https://arxiv.org/pdf/2612.37096v1)

**作者:** Ji-Hye Oh `[一作]` (Korea University), Tae-Eui Kam `[通讯]` (Korea University)

**关键词:** `Artificial Intelligence` `Optimization` `Generation` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Prompt Engineering` `Supervised Fine-Tuning` `Reinforcement Learning` `Video` `Text` `Multimodality`

近期的文本到视频生成模型对输入提示词高度敏感，这促使了视频提示词优化任务的出现，但该任务本质上具有多目标特性，因为提升某一质量维度往往会损害另一维度。现有方法采用监督微调与基于偏好对齐的两阶段流程，然而两个阶段均未考虑多目标结构：监督微调阶段对每条提示词施加统一的优化指令，限制了多样化优化方向的探索；而对齐阶段则在单一阶段中同时优化所有目标，使信号较强的目标主导更新过程，增加了奖励欺骗的风险。针对这些问题，作者提出了面向视频提示词优化的渐进式多目标对齐方法（ProMoA-VPO），对两个阶段均进行了重新设计。在监督微调阶段，上下文感知的动态指令机制根据原始提示词和目标质量维度生成指令，从而拓宽了沿多个质量维度的搜索空间。在对齐阶段，ProMoA将对齐过程分解为按目标分组进行的渐进式阶段，每个阶段都以前一阶段对齐后的策略作为新的锚点，在引入新目标的同时稳定早期阶段带来的提升。在多种文本到视频骨干网络上的实验表明，ProMoA-VPO相比现有基线方法实现了更为均衡的质量提升，在人工评估中更受偏好，并能在零样本设置下泛化至未见过的骨干网络。

---

## 625. MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters

**arXiv ID:** 2612.37124 | [PDF](https://arxiv.org/pdf/2612.37124v1)

**作者:** Dongxu Yang `[一作]` (DeepLethe), Xiaojian Liao `[通讯]` (Beihang University)

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text`

MAG框架探讨的核心问题是：检索、重排序与搜索规划各阶段在共享同一组模型权重的前提下，能够通过其输入形式与计算深度实现多大程度的专门化，而非像典型的智能体检索增强生成系统那样为每个阶段配备独立模型。作者观察到，在多跳搜索中，智能体当前的查询往往包含将某个段落与原始问题相连接的实体名称，并通过在MuSiQue上的实验加以验证：同时输入问题与查询的12层重排序器，其性能优于仅输入问题的32层重排序器（在先前未被引用的证据上，recall@10分别为54.0%与50.0%），而一旦屏蔽该实体，12层模型的成绩便降至43.5%。作者还引入了一种浅层过滤机制，仅对100个段落中的20个进行全深度重打分，在保持最终召回率相近的同时将重排序耗时降低了26%。在完整的MAG系统中，检索使用单个4B模型的前4层，过滤使用12层，重打分与规划使用全部32层，该框架在MuSiQue上达到了94.85%的最终recall@10。作者进一步发现，为各任务训练独立的适配器可将测试召回率提升0.7个百分点，但在适配器合并用于推理时，峰值显存占用会从13.7GB增至20.9GB，这表明在参数共享设计中，性能增益与显存效率之间存在权衡。

---

## 626. Duet-SpMM: Co-Designing Sparse Formats and Hierarchical Workload Partitioning for NPUs

**arXiv ID:** 2612.37080 | [PDF](https://arxiv.org/pdf/2612.37080v1)

**作者:** Shuaixin Zhu `[一作]` (Harbin Institute of Technology), Yawen Yan `[通讯]` (Huawei Technologies Co Ltd)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Graph Neural Network` `Graph`

稀疏-稠密矩阵乘法（SpMM）是图神经网络与科学计算中的基础算子，而现代神经网络处理器（NPU）在物理上解耦的矩阵引擎与向量引擎为SpMM的并发执行提供了机会，但稀疏负载的不规则性，加之两种引擎在计算粒度和数据搬移模式上的差异，使得准确估计执行开销并在引擎间及引擎内部实现负载均衡变得十分困难。Duet-SpMM是一个面向双引擎NPU、协同设计稀疏存储格式与层次化负载划分的框架，其核心是一个多粒度代价模型，用于刻画稀疏数据组织方式与硬件执行路径之间的相互作用。其关键洞见在于：划分本身会引入额外的执行开销，并可能改变划分前所预测的负载分布；基于此，一种层次化划分策略利用异构引擎之间相对的执行优势，并显式考虑将任务分发到物理核时产生的额外开销，同时一种三阶段自适应重排序策略在预处理开销与潜在执行收益之间进行权衡。在搭载昇腾NPU的Atlas 800I A2平台上，作者使用636个稀疏矩阵进行评估，仅统计Duet-SpMM与相应基线均能完成执行的矩阵，结果显示相比三种最新的先进NPU SpMM方法（分别为NeutronSparse、AscSpMM和Ascend-SpMM），取得了3.91倍、2.99倍和1.93倍的几何平均加速比；在计入一次性开销后，GCN训练的端到端几何平均加速比相比PyG为1.31倍，相比MindSpore-GL为2.28倍。

---

## 627. Parallelizing Flows for One-Pass Action Generation

**arXiv ID:** 2612.37079 | [PDF](https://arxiv.org/pdf/2612.37079v1)

**作者:** Kangye Ji `[一作]`, Zhi Wang `[通讯]`

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Transformer` `Flow-based Model` `Vision-Language-Action Model` `World Model` `Multimodality` `Sequential`

基于流（flow-based）的机器人策略能够生成高质量动作，但由于需要迭代去噪，其闭环响应速度较慢，而现有的加速方法往往在通用性或动作质量之间只能取其一。为解决这一问题，作者提出了 OneFlow 框架：该框架通过在单次前向传播中并行去噪多个时间步，从而在单次前向过程中扩展测试时计算量，将原本串行的去噪过程分摊到各个重规划步骤上，使连续的动作块（action chunk）能够并发计算。OneFlow 维护一个处于交错噪声水平的动作块滚动流水线，在每个前向传播中并行推进这些动作块，同时对最后一个动作块进行完全去噪以供执行；此外还引入了流式对齐（streaming alignment）以沿不断前进的动作时域滑动动作块，并采用并行重建（parallel reconstruction）利用最新观测更新动作块。一个系统级的执行引擎进一步加速了该并行去噪流水线的推理。在 RoboTwin、SimplerEnv 和 RoboMimic 上的实验表明，OneFlow 在流匹配策略、视觉-语言-动作模型和世界动作模型上，仅用单次前向传播即可达到甚至超越多步任务的性能；增强版本 OneFlow+ 相比原生实现最高可实现 30 倍的端到端动作生成加速，将 GR00T N1.7 的延迟降至 9.77 毫秒，Fast-WAM 的延迟降至 16.62 毫秒。

---

## 628. Certified Quantum-Cost-Optimal Synthesis of 4-Bit Reversible Circuits with Layered A*

**arXiv ID:** 2612.37056 | [PDF](https://arxiv.org/pdf/2612.37056v1)

**作者:** Krzysztof Podlaski `[一作]` `[通讯]` (University of Lodz), Krzysztof Podlaski (University of Lodz)

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency` `Benchmark` `Physics Related`

可逆电路是面向节能计算的候选技术，也是量子计算的核心组成部分，其中量子开销（即所需基本量子门的数量）是衡量电路的关键指标。现有的四比特可逆函数综合方法并未评估其所找到电路的最优性。本工作在由非门、受控非门、托福利门和佩雷斯门构成的门库范围内，计算并证明了四比特可逆函数的精确最小量子开销：将综合过程建模为在十六行全排列上的最短路径问题，并用分层A*（Layered A*）求解，该方法是A*搜索的一种变体，可并行扩展整个同优先级状态桶。作者利用双列模式数据库、围绕恒等置换的精确边界以及针对奇函数的奇偶界，设计了量子开销的可采纳下界。最优电路（上界）与不存在更廉价电路的证明（下界）均通过仿真以及对下界所依据表格的独立重构进行了独立验证。作者认证了五十六个基准函数的最优值；其中多数函数此前已有方法找到了最优电路但无法证明其最优性，而有十一个函数所认证的最优值低于先前已发表的最佳结果。

---

## 629. Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving

**arXiv ID:** 2612.37069 | [PDF](https://arxiv.org/pdf/2612.37069v1)

**作者:** Yicheng Xing `[一作]` (Tsinghua University), Rong Zhao `[通讯]` (Tsinghua University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

本文研究混合专家（Mixture-of-Experts，MoE）模型服务中的专家放置问题：在专家并行下，专家被划分到各个计算秩（rank）上，每个 MoE 层按"分发（Dispatch）—专家计算—聚合（Combine）"的序列执行。生产系统通常通过在近期时间窗口内均衡各秩的 token 数量来调整专家放置，但作者在 8×A100 与 8×RTX 3090 服务器上进行的实测表明，最快的放置方案往往远不如最均衡的候选方案均衡，因为放置延迟取决于计算与通信在目标平台上的交互方式，而不仅仅取决于 token 数量。此外，服务负载会在 token、请求和语义三种时间尺度上发生漂移，即便初始放置方案已经较好，专家放置仍是一个在线跟踪问题。为应对这些挑战，作者提出了一个包含三个组成部分的系统：一个延迟评估器，用于估计候选放置在给定 MoE 负载上的开销，以及一个可快速识别低延迟放置方案的优化器；一种利用三种时间尺度上的漂移信号来预测、跟踪并吸收负载变化、同时主动调度传入请求的机制；以及一个集成到 vLLM 中的实现。在 8×A100 SXM、8×RTX 3090 和一款晶圆级芯片上的评估显示，相对于 token 均衡的放置方案，该系统分别将端到端延迟降低了 18.0%、43.4% 和 22.2%。

---

## 630. Preference-Optimised Music Mastering under Degradation Chains

**arXiv ID:** 2612.37037 | [PDF](https://arxiv.org/pdf/2612.37037v1)

**作者:** Ambuj Mehrish `[一作]` (University of Venice), Dorien Herremans `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Sound` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Rectified Flow` `Flow-based Model` `Audio`

本文研究了真实退化链下的音乐母带处理问题：多种制作、重录与发行环节产生的瑕疵会依次累积，而此前的模型 SonicMaster 主要在单一退化上训练、且从未处理过超过三种退化的情形，只能孤立地逐一校正每种瑕疵。作者提出 PRISM，一种以指令为条件的整流流（rectified flow）模型，可将退化输入映射到参考母带的潜表示；其训练数据涵盖由 24 种退化类型构成的一至八级退化链（平均 4.8 级，而此前语料仅为 1.6 级），其中多数退化源自六种制作场景，并包含直通样本对，以教会模型对已完成良好母带处理的音乐保持不变。由于仅匹配参考信号并不能保证高制作质量，PRISM 还通过一轮离线偏好优化进一步提升：依据预测制作质量（PQ）以及相对于参考信号的 mel-SSIM 对模型自身生成的样本进行排序。在留出测试的退化链上，PRISM 的 mel-SSIM 提升 +0.112，而基线仅为 +0.002，并且对已完成母带处理的输入保持得更好（0.98 对 0.82）。在 574 首真实低制作质量的发行作品上，PRISM 将预测 PQ 从 5.36 提升至 5.87，改善了 79.3% 的曲目；相比之下，SonicMaster 仅带来 +0.09 的提升，而在其原始语料上进一步训练的同一架构仅带来 +0.32 的提升。消融实验证实，在此前语料上训练的模型在作者构建的退化链上几乎无法取得改善，且 PRISM 的优势在从一级到五级的所有测试链深度上均成立。

---

## 631. Large-Scale Modeling and Reliability Analysis of Integrated LEO-HAP Networks

**arXiv ID:** 2612.37044 | [PDF](https://arxiv.org/pdf/2612.37044v1)

**作者:** Mohammad Taha Shah `[一作]` (King Abdullah University of Science and Technology), Mohamed-Slim Alouini `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Information Theory` `Physics Related`

为评估低轨卫星与高空平台一体化网络的可靠性，本文构建了一个统一的球面随机几何框架，该框架同时保留了轨道结构、局部巡航几何构型与链路可见性，可同时刻画低轨卫星对地直接通信与低轨卫星—高空平台—地面两跳中继两种传输模式。卫星层被建模为固定数量、取向相互独立的轨道面，且每个轨道面上的卫星数目固定；高空平台层则采用小圆圈环二项簇过程建模，以球面泊松锚点支撑位于切平面巡航环上的固定平台数量。中继架构将受伽马—伽马湍流影响的噪声受限自由空间光馈电链路与受限干扰的射频接入链路相结合，作者推导了最近可见服务距离分布以及条件成功概率的广义矩，并建立了跨独立各向同性层的端到端矩分解关系，从而表征了时隙ALOHA下的覆盖概率、元分布、成功中继传输密度与局部延迟。数值结果识别出了中继能够弥补直接可见性受限或直接链路强干扰的区间，同时表明在中等星座规模下直接传输可能更为可取，并揭示了巡航几何构型、平台数量与部署密度如何共同影响链路可靠性、空间传输效率与延迟之间的折衷。此外，结果表明最大化成功中继传输密度与最小化局部延迟所需的最优传输概率并不相同，凸显了对空中部署与信道接入进行联合设计的必要性。

---

## 632. TouchICL: Efficient and Evolving Tactile In-Context Learning for Contact-Rich Robot Manipulation

**arXiv ID:** 2612.37035 | [PDF](https://arxiv.org/pdf/2612.37035v1)

**作者:** Jiawen Wen `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Weihao Yuan `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Meta Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Prompt Engineering` `Multimodality` `Sequential`

具备原生视觉-触觉理解能力的视觉-语言模型已使机器人智能体能够执行富接触操作任务，但由于物理接触动态变化迅速，将这种感知能力转化为高效可靠的闭环控制仍具挑战。现有的触觉上下文学习（tactile in-context learning）方法将触觉作为被动输入词元附加到上下文中，存在三个相互耦合的瓶颈：上下文密度失配、推理粒度失配，以及接触响应性与自适应能力有限。为解决这些问题，作者提出了TouchICL——一个无需训练的框架，通过三个协同组件按三种物理角色组织触觉经验：接触感知上下文构建（CCC），围绕触觉状态转换对演示进行分段，在保留关键接触信息的同时降低词元开销；自适应推理粒度（ARG），结合接触感知演示与实时观测来调整动作粒度，在保持接触精度的同时减少冗余的视觉-语言模型调用；以及基于自进化触觉技能的反应式中断机制，将局部高频触觉监测与完整演示进行配对，以在动作块执行中途中断异常，并采用自进化的触觉技能库实现主动探测与恢复。在GPT-6 Astra上基于UniVTAC、OpenViTac、TacMind及真实世界任务开展的评估表明，TouchICL在成功率、推理效率和物理可靠性方面均持续优于现有的触觉上下文学习基线方法。

---

## 633. Situating Memory for Embodied Navigation

**arXiv ID:** 2612.37020 | [PDF](https://arxiv.org/pdf/2612.37020v1)

**作者:** Zhaocheng Li `[一作]` (DEEP Robotics), Chao Li `[通讯]` (DEEP Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Simultaneous Localization and Mapping` `Agentic AI` `Multimodality` `Sequential` `Benchmark`

本文研究一个具备记忆的具身导航智能体在未能到达目标时，究竟是缺乏相关知识，还是未能运用其已有的知识，研究采用SCOPE（过去经验的情境对应）框架，在64个室内场景的128项任务上进行评估。作者通过改变场景记忆与情节记忆、同时固定策略与执行过程，并提供真值场景知识，发现智能体仍在35项任务上失败；针对智能体记录与独立场景证据逐一追溯这些失败后发现，其中24项失败源于自我定位、目标定位或将记忆中的地点与当前视野进行匹配时的错误。在被诊断出的决策点上进行一次针对性纠正，即可完成35项失败任务中的15项，而在相匹配的虚假干预条件下仅完成5项；在每个决策点提供真值出口线索，则在两次运行中额外完成19项任务，同时也使路径更加直接——即便在那些智能体本无需此类线索即可完成的任务上也是如此。基于这一诊断，作者提出了经验骨架记忆（ESM），它帮助智能体识别其抵达某处所经过的路径；在与Mem2Ego相同的几何输入条件下，ESM仅出现13次定位或匹配失败，而Mem2Ego为29次；在真实机器人上，ESM完成了20项任务中的12项，而使用结构化情节记忆仅完成8项，其中包括成功返回机器人起始所在的办公室。

---

## 634. A Minimal Closed-Loop SQD Workflow for Electronic Structure on HPC-QC System

**arXiv ID:** 2612.37018 | [PDF](https://arxiv.org/pdf/2612.37018v1)

**作者:** Ricard S. Raigada-García `[一作]` (Universitat Politècnica de Catalunya), Antonio J. Peña `[通讯]` (Barcelona Supercomputing Center)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Physics Related`

作者提出了一种最简化的闭环基于采样的量子对角化（SQD）工作流程，用于在高性能计算-量子计算（HPC-QC）系统上进行多参考电子结构计算，解决了以往演示依赖基于布居的参数搜索、轨道优化以及顶级超算的局限。其关键机制是用闭式方法从上一次迭代的组态相互作用系数中提取双激发振幅，并通过单一超参数进行混合，同时每个采样比特串都累积到一个不断增长的池中，从而使变分能量在迭代过程中不会增加；作者还评估了对振幅施加有界探索性扰动的方案，该方案要求拟设的对称对指标布局能够完整地到达电路。该工作流程在铬二聚体（Cr₂，CAS(12e,12o)，24个量子比特）上端到端运行，将CESGA Qmio超算上的MPI+OpenMP分布式Davidson对角化与通过云端访问的IBM Heron r2 QPU ibm_marrakesh相耦合。在三次重复运行中，计算得到的能量与精确CASCI参考值相差2.85 ± 0.60 mHa，作者报告其精度比CCSD(T)高1.6倍；加入扰动的六次运行达到2.16 ± 0.46 mHa，处于运行间离散度范围内。时间分析表明，随着池的增大，对角化占据壁钟时间的71–91%，资源分配有5.6–24.8%的壁钟时间处于等待QPU的空闲状态，而远程排队是运行间差异的主要来源。作者指出，在存在精确参考值且无优化器噪声的情况下，该工作流程还可作为用于HPC-QC运行时与调度研究的可验证正确性的测试平台。

---

## 635. Mode-Avoiding Unlearning via Negative-Order Rényi Divergence

**arXiv ID:** 2612.37178 | [PDF](https://arxiv.org/pdf/2612.37178v1)

**作者:** Efstratios Zaradoukas `[一作]` (Technical University of Munich), Gjergji Kasneci `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Safty and Privacy` `Knowledge Distillation` `Transformer` `Large Language Model` `Text` `Benchmark`

本文探讨大语言模型中的遗忘（unlearning）问题，主张应将遗忘理解为持续学习的逆过程：持续学习是在保留分布其余部分的同时新增一个模式，而遗忘则必须移除特定的待遗忘模式，同时保持分布的其余部分不受影响。作者指出，现有的遗忘方法通常依赖离策略（off-policy）目标将模型推向一个理想化的遗忘目标，这可能导致效用崩溃；而KL散度作为Rényi散度族在α→1时的极限，仅在使用正阶Rényi散度时才会将模型吸引至目标分布。为克服这一局限，作者提出了MARU（模式规避型Rényi遗忘），采用负阶Rényi散度作为遗忘的模式规避目标；与大多数针对保留集进行正则化的现有方法不同，MARU仅在遗忘集上运行，无需保留数据。在TOFU基准上的实验表明，在1B规模下，MARU在最困难的遗忘划分（10%）上取得了最佳的遗忘效果，并且与同类的基于蒸馏的方法相比，能更有效地抵御成员推断攻击，不过这些优势在MUSE基准上的迁移效果较弱。作者认为，通过散度的几何性质而非启发式的梯度目标来重新审视遗忘问题，为在大语言模型中实现安全、可控且保留效用的遗忘提供了一条有原则性的路径。

---

## 636. Maturity Levels in Model Changes for Adaptive Control over Inter-Model Consistency Preservation

**arXiv ID:** 2612.37152 | [PDF](https://arxiv.org/pdf/2612.37152v1)

**作者:** Razieh Dehghani `[一作]`, Anne Koziolek `[通讯]`

**关键词:** `Software Engineering` `Autonomous Driving` `Optimization` `Graph`

本文针对多视图模型驱动工程中的一个问题：由变更驱动的一致性维护会立即传播每一次变更，而不论该变更属于探索性草稿还是已发布的决策，从而导致草稿覆盖其他工程师已评审或已定稿的制品。为支持工业5.0以人为本协作的目标，作者提出了成熟度感知的一致性维护方法：制品与变更均携带成熟度级别，由全局策略决定某次变更是否可以更新目标制品，规则级守卫对安全相关关系施加更严格的条件，可配置策略处理被暂缓的传播（阻断、延迟或人工审批），并由此产生的变更则获得保守推导出的成熟度。该方法在有界成熟度格上形式化，该格还可涵盖多维就绪度；作者从两条显式原则推导出该策略，并证明其不会引入非终止性，且在环形网络中成熟度标签会收敛，被暂缓的传播则被记录为显式待办义务。该方法在Vitruvius工具中实现，并通过一个制动系统案例和一个自适应巡航控制案例，使用一致性测试以及一项包含100个合成多利益相关方编辑脚本的受控实验进行评估，比较了立即传播、仅发布时门控以及成熟度感知策略三种方式。实验结果表明，与立即传播相比，成熟度感知策略将传播的更新减少了73%–81%，并消除了较低成熟度变更写入较高成熟度制品的情况，其代价是需跟踪和容忍的不一致性以及成熟度标注；不过作者指出，这些结果源自合成工作负载，要在工业实践中确认其收益，仍需未来工作，例如开展有工程师参与并基于真实编辑历史的研究。

---

## 637. Robust3R: Degradation-Robust Feed-Forward 3D Reconstruction

**arXiv ID:** 2612.37177 | [PDF](https://arxiv.org/pdf/2612.37177v1)

**作者:** Kai Guan `[一作]` (The Hong Kong Polytechnic University), Lei Zhang `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Pose Estimation` `Depth Estimation` `Knowledge Distillation` `Representation Learning` `Transformer` `Simultaneous Localization and Mapping` `Video` `Image`

前馈式三维重建模型在联合恢复相机运动与稠密场景几何结构时，若处理具有未知复合退化的视频，其性能会显著下降；而现有的补救方法——如在退化数据上微调或采用基于复原的预处理——分别会损害干净输入下的性能，或给多视角几何推理引入伪影。为解决这一问题，Robust3R 被提出，该框架通过三个渐进阶段将预训练的几何基础模型与视频复原先验相结合：跨质量相机蒸馏（Cross-Quality Camera Distillation）从冻结的干净教师模型迁移相机表征与相对运动，以恢复被退化破坏的跨视角一致性；复原引导的深度蒸馏（Restoration-Guided Depth Distillation）将多层级时空复原特征注入几何解码过程，用细粒度表面几何补充全局关系；几何引导的外观复原（Geometry-Guided Appearance Restoration）则利用恢复出的几何结构及其置信度来优化复原潜变量，从而实现几何一致的彩色三维重建。该框架在训练中既不需要真实相机位姿，也不需要深度标注，并在推理阶段通过单次前向传播即可从退化视频中联合恢复相机运动、稠密场景几何以及复原后的视频序列。在合成与真实退化数据上的实验表明，该方法在不同退化程度下均表现出稳健的重建性能。

---

## 638. Bio-Inspired Rigid 3D/2D Registration of Cerebral Angiograms: Shape-Context-Guided Gaussian Kernel Matching with Swarm-Intelligence Initialization

**arXiv ID:** 2612.37151 | [PDF](https://arxiv.org/pdf/2612.37151v1)

**作者:** Sheng Cao `[一作]` (Beijing Institute of Technology), Mingchao Ding `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Pose Estimation` `Robotic Intelligence` `Image` `Biomedical Data` `Benchmark`

机器人辅助血管内介入手术需要在三维空间中规划导航路径，因为血管相互重叠使二维路径规划存在歧义，而此类路径只能通过三维/二维配准投射到实时图像上；然而，基于中心线的配准常收敛到邻近血管，在单视图情况下尤为明显。受生物视觉启发，作者提出了形状-上下文引导的高斯核配准方法（SC-GK）：在对数极坐标网格上（类似于灵长类视网膜-皮层映射）计算形状上下文描述子，在退火式粗配阶段用于筛选并加权对应点，随后由纯高斯核精化位姿；其对称变体（SC-GK-sym）增加了由目标到模型的项，粒子群优化（PSO）或灰狼优化器（GWO）可提供可选的全局初始化。在公开的 3D-2D-GS-CA 基准数据集上（10 例患者，每个视图 4000 个位移），SC-GK 将单视图成功率相对于高斯核配准由前后位视图的 42.3% 提升至 87.5%，侧位视图由 14.0% 提升至 64.3%。SC-GK-sym 的成功率与已发表的 MGP 方法相当（94.9%/71.8% 对 92.2%/73.2%），同时误差约为其一半（0.24/0.28 对 0.55/0.61 毫米），且据报道 SC-GK 对不完整模型、尺度误差和杂乱情形更为鲁棒。当初始位移加倍时，集群初始化将双平面配准的捕获范围从 33 毫米扩展到 41 毫米；在双平面配准下，三维规划的路径被投影到两个视图上，误差为 0.29–0.40 毫米。

---

## 639. Submodel Enumeration of Kripke Structures in Modal Logic

**arXiv ID:** 2612.37070 | [PDF](https://arxiv.org/pdf/2612.37070v1)

**作者:** Nicolas Fröhlich `[一作]` (Leibniz Universität Hannover), Arne Meier `[通讯]` (Leibniz Universität Hannover)

**关键词:** `Logic in Computer Science` `Graph`

本文从枚举复杂性的角度研究了模态逻辑中的模型检测问题，枚举复杂性关注的是以统一流的形式产生给定问题的所有解、且输出之间等待时间最小且无重复的算法。作者考虑了一种特殊的子模型满足关系，该关系保持原始Kripke结构的转移关系，并区分了两种枚举问题：枚举Kripke结构的子树与枚举满足给定模态逻辑公式的Kripke结构的子图。作者为这两个问题分别设计了枚举算法，并证明每个问题都可归入复杂性类DelayP，即算法在连续输出之间实现多项式延迟。

---

## 640. ForceSteer: Force-Guided Noise and Compliance Steering for Real-World VLA Reinforcement Learning

**arXiv ID:** 2612.37085 | [PDF](https://arxiv.org/pdf/2612.37085v1)

**作者:** Yuxuan Xiao `[一作]` (University of Science and Technology of China), Yanyong Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Reinforcement Learning` `Vision-Language-Action Model` `Vision Language Model` `Multimodality` `Sequential` `Time Series`

本文针对将强化学习应用于改进预训练视觉-语言-动作（VLA）模型以实现富接触操作时出现的三个实际挑战：仅依赖视觉的噪声引导缺乏显式的力/扭矩反馈、在高维动作空间与时间跨度上直接引导动作噪声时探索效率低下，以及低频动作块生成难以对高频接触变化作出及时响应。作者提出了ForceSteer——一种力感知的真实世界强化学习框架，通过若干机制应对上述问题：将近期的力/扭矩历史与视觉和本体感受观测一同纳入噪声初始化，以捕捉细粒度的接触动力学；引入自回归噪声生成机制，将高维隐噪声分解为连续的低维块以提升探索效率；以及设计力自适应柔顺控制策略，在rollout过程中利用高频力反馈动态调整动作执行。此外，作者还设计了力感知奖励，对过大的交互力、力波动和突变运动进行惩罚，以鼓励安全稳定的接触行为。在多种富接触操作任务上开展的大量真实机器人实验表明，ForceSteer在任务成功率上优于对比方法，同时在装配任务中降低了峰值交互力。

---

## 641. Efficient Adaptation of EEG Foundation Models: Exact Subspace Bayes and Calibrated Fusion

**arXiv ID:** 2612.37154 | [PDF](https://arxiv.org/pdf/2612.37154v1)

**作者:** Sergey Musienko `[一作]` `[通讯]` (Nimbus BCI Inc.), Sergey Musienko (Nimbus BCI Inc.)

**关键词:** `Machine Learning` `Classification` `Domain Adaptation` `Computational Efficiency` `Representation Learning` `Anomaly Detection` `Transformer` `Mixture of Experts` `Time Series` `Biomedical Data` `Electrocardiogram` `Benchmark`

本文指出预训练脑电（EEG）基础模型在跨会话小样本适配中存在三方面失效：无下界的协方差先验在病态谱上发生坍缩、全局词元平均抹除电极拓扑信息，以及固定惩罚的线性探针在会话漂移下校准失准，而稠密协方差头需要1–87 GB内存。作者提出一种无需反向传播的冻结嵌入适配流程：在各向同性零均值NIW先验下的完整d维贝叶斯LDA（含kappa_0调参、Student-t评分、增量更新与Bartlett采样）通过缩减QR分解实现无损降维至O(rd)内存，在d=2,048时与稠密实现的差异不超过1.08e-12，并在d=107,008时仅需181.6毫秒和49.04 MB内存（稠密方案为87.36 GB）；截断秩流式处理（r_max=64）进一步将基矩阵内存削减6.7倍（37.12 MB降至5.50 MB）并降低期望校准误差（ECE）。时间平均（patch_mean）在全部34名受试者上提升40样本运动想象性能（+6.90–7.49个百分点），在BNCI2014-001（n=9）上优于展平QR-LDA_cv、PCA、未调参的10轮BaLoRA以及带线性头的调参LoRA/全量微调，QR-LDA_cv头额外带来+7.6–9.8个百分点的提升；在34名运动想象受试者中，NimbusLDA在NeuroRVQ上优于交叉验证加时间缩放逻辑回归（+1.90个百分点，p=0.00030，速度快8.8倍），并在CBraMod上达到与之相当的校准水平。在53名受试者、6种基础模型骨干（UBM、REVE、BIOT、LaBraM、NeuroRVQ、CBraMod；8个检查点）上，作者报告8–30 Hz的TS/CSP在窄带运动想象任务上仍占优，而基础模型在Sleep-EDF上更优；通过三重缩放专家乘积的后验级融合（TS+NeuroRVQ+CBraMod）在全部4个语料库上均优于仅用TS（0.7462提升至0.7727，+2.65个百分点，p=0.00095）。本文还引入了风险控制的弃答机制（RCPS-UCB，明确声明其并非安全性认证）、OODGuard扰动检测以及物理坏通道剔除，后者带来+4.71–6.25个百分点的提升。

---

## 642. MobiCLI: Benchmarking CLI and Hybrid GUI-CLI Interaction for Mobile Agents

**arXiv ID:** 2612.37049 | [PDF](https://arxiv.org/pdf/2612.37049v1)

**作者:** Jiahao Zeng `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Ningning Ding `[通讯]` (The Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Large Language Model` `Agentic AI` `Text` `Multimodality` `Benchmark`

移动智能体的开发与评估主要依赖纯图形界面（GUI）交互，忽视了命令行接口（CLI）——它能够提升执行效率并实现 GUI 操作无法支持的功能。为填补这一空白，本文提出了 MobiCLI，这是一个用于评估移动设备上 CLI 及 GUI-CLI 混合交互的基准测试，涵盖五种 CLI 能力尤为重要的典型移动场景——批量操作、文件管理、计算任务、数据处理和系统操作，共包含跨 18 个应用的 122 项任务。在 MobiCLI 上对强通用模型和代表性手机操作智能体的评估显示，表现最佳的模型成功率仅为 55.7%，并由此得出三项关键发现：CLI 访问权限可显著提升强通用模型的成功率与效率，从而暴露出纯 GUI 交互的局限性；现有手机操作智能体普遍无法有效利用 CLI 能力；而需要 GUI-CLI 协同的混合任务明显比纯 CLI 任务更难。为改进混合执行，作者进一步提出了 MobiMux——一个将任务验证与持续经验学习相结合的移动智能体框架，它在通用模型上将成功率提升了最多 16.4 个百分点，并在该基准上取得了最佳的整体性能。

---

## 643. The Welfare-Stability Equilibrium: Escaping the Prisoner's Dilemma via Individual Subsidies

**arXiv ID:** 2612.37030 | [PDF](https://arxiv.org/pdf/2612.37030v1)

**作者:** Huaiguang Cai `[一作]` `[通讯]`, Huaiguang Cai

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了博弈论中的一个经典难题：在囚徒困境中，理性个体最终收敛于相互背叛，尽管合作对集体而言更为有利。为此，作者提出了一个新的解概念——福利稳定均衡（Welfare-Stability Equilibrium, WSE）。在WSE下，协调者承诺采用一项公开规则，通过发放条件性补贴来抵消任一参与者因偏离所推荐策略或某一独立选定的策略组合而获得的单边收益，从而使遵守规则成为每个参与者的最优反应。其中，单一参数alpha表示经实证测度的公共资金边际成本（MCPF），它决定了某一策略组合的福利增益与维持该组合所需补贴之间的权衡。作者建立了一套基础理论，证明每个有限博弈都存在WSE；当MCPF达到或超过某一依赖于具体策略组合的阈值时，纳什均衡即为WSE；并且WSE构成一个诱导的精确势博弈的纳什均衡。借助这一势博弈结构，本文提出了BlockAscent算法，该算法可从任意初始解出发在多项式时间内求得epsilon-WSE，并在从纳什均衡出发时保证福利不出现倒退；值得注意的是，与求解近似纳什均衡属于PPAD完全问题不同，求解近似WSE可归约为一个简单的分块坐标最大化问题，可通过坐标上升法求解。作者还在Braess悖论、一个两人矩阵博弈以及智能电网需求响应等场景中演示了该框架，追踪了BlockAscent的计算过程，并报告了相对于纳什结果的福利改进。

---

## 644. When LLMs Are the Compiler: Evaluating the Faithfulness of LLM-Generated Prompt Maps

**arXiv ID:** 2612.37100 | [PDF](https://arxiv.org/pdf/2612.37100v1)

**作者:** Tobias Kiecker `[一作]` (Humboldt-Universität zu Berlin), Lars Grunske `[通讯]` (Humboldt-Universität zu Berlin)

**关键词:** `Software Engineering` `AI Code Assistant` `Explainability and Interpretability` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了大语言模型能否生成一种"提示映射"（prompt map）——即从生成代码回溯到提示中各项具体需求的直接映射，类似于传统编译器保留的源程序到机器码的映射（如行号表）从而支持覆盖率计算与调试。作者认为，当开发者将大模型生成的代码视为不透明的产物时，测试的评估标准应当是其触发了哪些提示层面的行为，而非覆盖了多少生成代码，而一份忠实的提示映射将使这种评估成为可能。忠实性通过变异测试来检验：修改提示中的某项需求，重新生成代码，能够检测到该变异的测试用例应当执行映射中标注为属于该需求的代码。在三个模型和两个基准测试上的实验表明，生成提示映射对 pass@1 并无显著影响，仅在一个模型的一个基准上有所提升；能够检测出被修改需求的测试用例在 89%–92% 的情况下会执行映射中归属于该需求的代码。将这些映射用于覆盖率引导的测试，可将提示层面的回归检测率从 HumanEval+ 上的 22.2% 提升至 32.6%，从 LiveCodeBench 上的 16.7% 提升至 18.2%；在缺陷定位方面，定位被修改的提示位置平均仅需检查 HumanEval+ 上 1.93 行、LiveCodeBench 上 3.94 行代码。

---

## 645. More Than Meets the Label: An Outlet-Level Framework for Estimands, Inference and Evaluation in Source-Labeled News

**arXiv ID:** 2612.37174 | [PDF](https://arxiv.org/pdf/2612.37174v1)

**作者:** Ana-Maria Luisa Mocanu `[一作]` (National University of Science and Technology POLITEHNICA Bucharest), Elena-Simona Apostol `[通讯]` (National University of Science and Technology POLITEHNICA Bucharest)

**关键词:** `Computation and Language` `Classification` `Anomaly Detection` `Data-Centric Learning` `Text`

本文讨论了错误信息研究中的一个方法论问题：在按来源标签对新闻机构分组进行比较的研究中，研究者往往将文章汇集在一起，却不明确推断目标是某一组的总体内容还是其典型机构，并在检验时把文章或机构视为可交换的。作者提出了一种以机构为层面的方法论，包括两个明确的估计目标（estimand）、二者产生分歧的条件、在观测到的设计下对候选检验进行基于模型的核查，以及机构不相交（outlet-disjoint）的分类器评估。在覆盖144种设计的模拟中，针对"典型机构差异"的studentized置换检验能够保持其检验水平，仅当某一组的离散程度远大于另一组、或该组少数机构远离其余机构时才失效；而汇集式差异检验在高达39%的样本中拒绝了真实的原假设。在对21家罗马尼亚成熟新闻编辑室的335,420篇文章以及某2017年虚假信息网站清单中的10家机构所作的实证分析中，若按文章数或提及次数计数，所列机构在主题和语气上存在明显差异；然而，当把这15项典型机构差异视为对这31家机构的描述（仅存在机构内误差）时，最多有11项显著，而一旦将其视为关于此类机构的一般化陈述，则仅有一项在校正后仍然显著，且稳健性不足。基于来源标签训练的分类器在很大程度上只是在识别具体机构：在随机划分下宏平均F1为0.86，而在未见过的机构上降至0.66，凸显了机构不相交评估的重要性。作者建议明确命名估计目标与推断对象、在观测到的设计下核查检验、在未见过的机构上评估分类器，并发布了用于这些核查的开源Python软件包。

---

## 646. Controlled Mechanism Migration: Joint Intervention and Polyhedral Dynamic Control

**arXiv ID:** 2612.37179 | [PDF](https://arxiv.org/pdf/2612.37179v1)

**作者:** Yusen Wu `[一作]` (Peking University), Xiaotie Deng `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Optimization` `Benchmark`

本文研究受控机制迁移问题：平台需在旧机制仍然生效的情况下从旧市场机制过渡到新机制，由此产生一系列决策，即何时淘汰旧渠道产能、以及向哪些被选中的参与者支付费用以促使其迁移至新市场。其核心洞见在于，淘汰行为会降低每一位等待中参与者留在原机制的价值，也降低招募目标参与者所需的支付额，而一次付费迁移可以触发非付费迁移，从而产生持续性效应——明日达到的迁移阈值可能决定今日的最优行动。作者给出了一个精确的有限时域反馈递推式：当响应区域与奖励区域具有有限的仿射边界且其边界最优解可达时，该递推式可将未来阈值反向传递至当前。在一个k个智能体的构造中，同时控制两个调节杠杆的成本比仅使用单一杠杆的限制情形低k倍，且互补收益带来一种与顺序无关的迁移闭合过程，可识别付费进入者与自然进入者。实验验证包括：一个三智能体案例用以说明未来阈值的选择、精确的二至八智能体研究以考察持续性迁移、一个六智能体基准实验以分离反向传播效应，以及规模高达5,137个广告主的分割市场一价拍卖仿真，用以考察构成结构及某一特定的协同收益。

---

## 647. How Many Frames Does It Take? A Multimodal Benchmark for Animal Video Re-Identification

**arXiv ID:** 2612.37155 | [PDF](https://arxiv.org/pdf/2612.37155v1)

**作者:** Jan Petermann `[一作]` (Institute for AI in Medicine, LMU Hospital), Matthias Zuerl `[通讯]` (Department Artificial Intelligence in Biomedical Engineering, FAU Erlangen-Nürnberg)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Retrieval` `Representation Learning` `Data-Centric Learning` `Image` `Video` `Multimodality` `Sequential` `Benchmark`

个体重识别对种群监测与物种保护至关重要，但对于视觉特征辨识度较低的物种而言仍是一项挑战。尽管基于视频和步态识别的方法已提升了人体重识别的性能，动物重识别在很大程度上仍依赖单张RGB图像。本工作探索了两个尚未被充分挖掘的提升动物重识别的机会：仅凭体型轮廓与运动信息能否在不依赖RGB外观的情况下识别个体，以及多帧信息能在多大程度上提升识别效果。为研究这两个问题，作者提出了AnimalMM-ReID——首个跨物种多模态视频重识别基准，包含对齐的RGB、剪影和二维姿态序列，由三个子数据集构成：BatMM-ID（受控实验室环境中的58只蝙蝠）、PolarBearMM-ID（来自七个动物园的21只北极熊）和GrizzlyMM-ID（野外红外相机记录的43只棕熊），这些数据集被设计为需要跨拍摄夜、跨相机或跨时间段进行重识别。实验表明，剪影和二维姿态在全部三个物种中均包含有效的身份判别信息，但野外棕熊仍较难识别；在基于冻结图像特征的受控实验中，使用16帧测试样本替代单帧可在无需重新训练的情况下将平衡准确率提升8.7至16.7个百分点，而显式建模帧间顺序带来的额外收益很小。相关数据集、评测协议和代码将公开发布。

---

## 648. Scalable Supervised Optimal Transport of Gaussian Mixture Models

**arXiv ID:** 2612.37146 | [PDF](https://arxiv.org/pdf/2612.37146v1)

**作者:** Damin Kühn `[一作]` (RWTH Aachen University), Michael T. Schaub `[通讯]` (RWTH Aachen University)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Optimization` `Representation Learning` `Explainability and Interpretability` `Biomedical Data`

将最优传输（OT）距离应用于高维分类与聚类任务的挑战在于，固定的地面度量（如欧氏距离）会使OT距离反映与任务无关的变化，而非潜在的类别结构。有监督OT通过学习参数化的地面度量来应对这一问题，但现有面向点云的方法的计算复杂度随观测数量呈二次到三次增长。为突破这一计算瓶颈，本文提出了一种面向高斯混合模型（GMM）的可扩展有监督OT框架，将地面度量学习从单个观测提升到混合成分层面，从而把大规模的点云OT问题替换为规模更小的成分级问题，后者具有闭式传输代价。该方法在GMM之间定义了可学习的Wasserstein型距离，其地面度量为高斯成分之间的广义Bures-Wasserstein（GBW）距离，并通过投影到低维隐空间进行参数化。为进一步提升可扩展性，本文引入GBW度量的对角近似，将成分协方差比较的代价从隐空间维度的三次方降至线性，且由此产生的近似误差可由隐变量互信息与所学映射的Frobenius范数加以界定。对这些项进行正则化可控制误差并减少隐轴方向上的旋转歧义，从而支持可解释性。在合成数据与scRNA-seq基准上的实验结果表明，采用对角近似的方法在分类与聚类性能上显著优于基于固定度量的GMM-OT方法，并与点云基线方法表现相当，同时所需的OT计算时间大幅减少。

---

## 649. Failing Over to HQC Without Collapsing the Gateway: Deadline Analysis, a Terminator Check and Prepared Secrets

**arXiv ID:** 2612.37141 | [PDF](https://arxiv.org/pdf/2612.37141v1)

**作者:** Mua'ad Alfarajat `[一作]` (University of Jordan), Khaled Aldebei `[通讯]` (University of Jordan)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency`

本文研究将设备群从 ML-KEM 迁移到其基于编码的后备方案 HQC 所引发的问题：该迁移可能使 TLS 网关进入亚稳态失效，即客户端已放弃连接而网关仍在继续计算，重试又使积压持续存在。作者在 nginx、Apache 以及裸机 ARM 网关上测量了这一现象，建立了理论模型，并针对在每次测试前记录并哈希存证的预测来检验各种缓解措施，后续会话则由第三方加时间戳。作者利用工作守恒原理，为理想化的单核流体网关推导出一个充分的无超时截止期限，并在过载情形下给出一个长一个到达窗口、且在任意服务顺序下均成立的第二个截止期限。实验方面，在 nginx 中，一个正在崩溃的核心有 75.7% 的握手时间花在了已离开的客户端上；跳过这些握手的检查在五个主机上比原版 nginx 快 2.1 至 5.0 倍。在树莓派上，一种在每次握手调用前都进行检查、直至真正 ServerHello 的变体，覆盖了 HelloRetryRequest 路径，其速度与不受限检查一样快，并响应了全部 400 个有效的半关闭客户端，而不受限检查则丢弃了部分客户端；较短的监听积压队列恢复速度相当，但会丢失多达 5% 的设备。预先利用一次 HQC 握手准备好密钥，可将三台主机上的网关开销降至每次握手 0.125–0.29 毫秒；在一台拒绝任何非 HQC 完整握手的树莓派网关上，2000 台预准备设备在 5.55 秒内完成回归，每台消耗 0.455 毫秒 CPU，而持有被拒密钥的设备则通过 HQC 完成恢复。在预准备切换中，已连接客户端损失的服务可忽略不计，相比之下原版 nginx 相当于 171 秒，不过所有预测都强烈依赖于所测量的容量。

---

## 650. Linker-IRIS: Imagined References for Interaction Synthesis

**arXiv ID:** 2612.37123 | [PDF](https://arxiv.org/pdf/2612.37123v1)

**作者:** Tongyu Wei `[一作]`, Huaxia Xia `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Computational Efficiency` `Optimization` `Agentic AI` `Vision Language Model` `Diffusion model` `Image` `Multimodality` `Text`

训练灵巧操作系统通常需要大量的机器人交互数据，且难以泛化到陌生任务，但若简单地移除底层控制层（System 1），又会迫使基础模型直接将语言和像素映射为高维的手指运动。为解决这一问题，作者提出了 Linker-IRIS——一种可插拔具身的双层架构，它通过明确的动作边界将规划与接触控制分离，并在 RGB-D 与多视角 RGB 相机配置下同时支持灵巧手和平行夹爪。规划层（System 2）的核心称为机器人使用智能体（Robot Usage Agent），它生成以物体为条件的视觉中间表示，即所谓的"任务关键帧"：由规划模型提出多种备选接触策略，由图像生成模型产出编码手部姿态与功能性接触位置的人类拟态关键帧，再由选择器对其进行排序以供物理搜索，从而使基础模型能够在手势与接触位置的粒度上进行推理，而非直接回归手指关节。System 2 进一步重建标定后的三维场景，在运动学、可达性、碰撞与接触稳定性约束下搜索物理上可行的接触状态，并将所选关键帧映射为特定具身的臂–手动作块；其中生成图像仅提供手势与接触先验，而标定观测锚定场景几何，被遮挡的隐藏表面则通过估计得到。在一项具有代表性的真实机器人任务中，与 Astra 直接控制相比，Linker-IRIS 在首次运行时将估算的 token 成本降低了 85%–87.5%，在场景复用条件下降低了 92.5%–95%；同时规划时间从 60 分钟降至约 6 分钟（含初始建模），当机器人复用已标定的场景几何时进一步降至 3 分钟。

---

## 651. Shamir's Secret Sharing Is Locally Leakage Resilient at Any Positive Reconstruction Rate

**arXiv ID:** 2612.37095 | [PDF](https://arxiv.org/pdf/2612.37095v1)

**作者:** Cheng Zhang `[一作]` (Soochow University), Xiangliang Kong `[通讯]` (Academy of Mathematics and Systems Science, Chinese Academy of Sciences)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文研究了Shamir在素数域上的秘密共享方案对每个份额遭受任意1比特局部泄露的抵抗性问题，该问题由Benhamouda等人在CRYPTO 2018上提出作为猜想。作者证明了该猜想：对于每个满足0 < c ≤ 1的固定常数c以及所有充分大的n，只要重构门限t ≥ cn，则对每个素数p > n以及任意选取的互异非零求值点，Shamir方案均具有exp(-Ω(n))-弹性。此外，对任意两个不同的秘密值，其泄露分布之间的最大统计距离以(2/π)^t exp(o(n))为界。证明方法依赖于用多项式相位的线性组合来逼近泄露函数，并利用Reed–Solomon码的代数结构，通过列表恢复和一个有界函数乘积的逆定理，建立起多项式相位元组的计数界。

---

## 652. CatPaw: an agentic system for computational catalysis through graph engineering

**arXiv ID:** 2612.37106 | [PDF](https://arxiv.org/pdf/2612.37106v1)

**作者:** Situo Zhang `[一作]` (Shanghai Jiao Tong University), Kai Yu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Optimization` `Drug Discovery` `Agentic AI` `Large Language Model` `Graph` `Benchmark`

密度泛函理论被广泛应用于催化研究，以揭示原子尺度的机理并加速催化剂发现，但将科学问题转化为可靠的计算研究仍需大量专业知识和人工协调。为此，本文提出了CatPaw——一个用于端到端计算催化的自主多智能体系统，它集成了30种科学与计算工具，涵盖结构建模、第一性原理计算、验证与分析。其分层架构将每项研究组织为可执行的有向无环图，通过分阶段验证协调相互依赖的计算，并将先前的结果、失败案例与恢复策略提炼为可复用的记忆。为评估该系统，作者构建了CatBench——一个由专家策划的基准测试，包含72项任务，涉及结构优化、电子性质表征与反应建模；在该基准上，CatPaw在多种计算任务的科学准确性和任务完成度方面均持续优于现有的智能体框架。两个多相催化案例研究进一步展示了CatPaw解决缺陷诱导电子局域化及表面反应机理等科学问题的能力，表明该系统可作为增强化学家工作、加速可靠催化剂发现的实用智能体基础设施。

---

## 653. Dedicated Results Without Dedicated GPUs: Whole-GPU Sharing with Dresha

**arXiv ID:** 2612.37091 | [PDF](https://arxiv.org/pdf/2612.37091v1)

**作者:** Yicheng Xing `[一作]` (Tsinghua University), Rong Zhao `[通讯]` (Tsinghua University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

本文研究了由突发型工作负载（如内核调优和冒烟测试）所导致的GPU资源浪费问题：这类负载需要独占GPU才能获得准确的计时、正确的结果和故障隔离，因而团队往往预留大量GPU，而这些GPU大部分时间处于闲置状态。现有的GPU共享机制要么扭曲测试结果，要么使大模型推理与训练等常驻工作负载的性能严重下降。作者提出了Dresha，一个位于应用与GPU驱动之间、且无需修改两者的GPU共享层。Dresha通过流边界切换实现毫秒级独占窗口，并达到接近专用GPU的性能——它在内核之间或空闲气泡期间整卡切换，且不丢失状态。它通过弹性隔离域提供故障隔离，将每次测试的故障限制在私有上下文中，并对预留显存进行虚拟化以实现按需就地重新分配；同时采用SLO感知的协同调度器，依据各工作负载的目标为其分配窗口预算，使服务维持在SLO之内。评估结果表明，测试计时在中位数情况下与专用GPU的差距在1%以内，常驻工作负载亦能满足其目标。

---

## 654. Exponential Decay of Block Success for Polynomial Decoders over Finite Fields

**arXiv ID:** 2612.37062 | [PDF](https://arxiv.org/pdf/2612.37062v1)

**作者:** Teng Lu `[一作]` (Sun Yat-sen University), Xiaohu Tang `[通讯]` (Southwest Jiaotong University)

**关键词:** `Information Theory`

本文研究了在有限域上通过无记忆q元对称信道传输的k个符号均匀消息的成功恢复概率，其中每个指定的符号错误以正概率发生，但小于正确传输的概率。对于任意编码器和任意分组长度，作者将分组成功概率上界为按解码器各坐标次数分解的乘积形式，由此表明在信道固定且次数有界时，分组成功概率随k呈指数衰减。在二元域情形下，该结果证明了Briët、Buhrman、Castro-Silva和Neumann（ITCS 2024）提出的经典指数衰减猜想。作者进一步证明，在任何速率下可靠译码都要求最大坐标次数达到Ω(ln k)，并且在低于容量的每个固定正速率下，线性编码器与次数为O(ln k)的解码器相配合可使最大分组错误概率趋于零。在二元域上，当XOR门免费时，实现此类速率下可靠译码所需的双输入AND门最小深度为log₂ ln k + O(1)。证明技术依赖于解码器图上的插值以及单项式的加权计数。

---

## 655. KV Thickets: Task Experts from Random Prefix-Cache Perturbations

**arXiv ID:** 2612.37173 | [PDF](https://arxiv.org/pdf/2612.37173v1)

**作者:** Liyao Wu `[一作]` (Nanjing University of Information Science and Technology), Xu Yang `[通讯]` (Southeast University)

**关键词:** `Machine Learning` `Computational Efficiency` `Hyperparameter Search` `Optimization` `Transformer` `Large Language Model` `Text`

神经密丛（Neural Thickets, NT）研究揭示了模型权重周围密集分布的任务专家群体——即在特定任务上超越基线的候选解——但权重空间在这一特性上是否独一无二仍属未知。为解决这一问题，作者提出了KV密丛（KV Thickets）：通过独立采样扰动来搜索给定键值（KV）状态的邻域，在带标注样本上筛选候选，并跨输入复用这些候选。在匹配的搜索协议下，KV的平均专家密度高于NT（33.40% 对 21.00%），且与NT中观察到的趋势类似，模型规模越大、性能越强，专家群体总体上也越密集。由此筛选出的KV投票使任务得分较未扰动基线提升+3.45分，而NT的提升为+5.15分。由于KV支持在共享模型权重的条件下对多个不同专家进行批量评估，它避免了NT中针对单个候选加载权重的开销，在七个模型、七个相同任务的评估中将总搜索时间缩短了28.5%。这些发现确立了固定前缀的KV状态是另一个富含专家的空间，其中可复用的专家与共享权重的批处理为工业级语言模型即服务（LMaaS）系统提供了切实可行的基础。

---

## 656. SITA Anonymizer: A tool for data anonymization

**arXiv ID:** 2612.37105 | [PDF](https://arxiv.org/pdf/2612.37105v1)

**作者:** Luana T. Thomas `[一作]` (Pontifical Catholic University of Rio Grande do Sul), Avelino F. Zorzo `[通讯]` (Pontifical Catholic University of Rio Grande do Sul)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Data-Centric Learning` `Tabular`

公共数据集日益丰富的可用性加剧了人们对个人数据在线暴露的担忧，而欧洲《通用数据保护条例》（GDPR）和巴西《通用数据保护法》（LGPD）等隐私法规已针对个人信息的处理确立了严格的准则，通常要求采用多种匿名化技术，以在数据保护与数据效用之间取得平衡。为此，SITA Anonymizer 作为一个实现 SITA 隐私模型的应用程序被提出，它允许用户按数据类型和隐私级别定义并预览匿名化规则，并通过自动计算 k-匿名性来评估每种配置的有效性。该系统同时支持预定义的数据类型和用户自定义的数据类型。

---

## 657. decdnnfrs: A Framework for Querying d-DNNF

**arXiv ID:** 2612.37156 | [PDF](https://arxiv.org/pdf/2612.37156v1)

**作者:** Jean-Marie Lagniez `[一作]` (University of Arts), Emmanuel Lonca `[通讯]` (University of Arts)

**关键词:** `Programming Languages` `Computational Efficiency` `Optimization` `Graph`

工业自动推理需要从复杂公式中快速、反复地提取洞见，而将知识编译为确定性可分解否定范式（d-DNNF）正是应对这一需求的方法：它把计算开销转移到离线阶段，此后许多原本难以处理的任务都可在多项式时间内完成。作者提出了 decdnnfrs——一个高性能框架，可直接在 d-DNNF 电路上执行高级推理查询，统一支持可满足性判定、模型计数、互斥模型枚举、直接访问与均匀采样。该框架通过权重传播实现隐式条件化，从而处理动态场景，避免了显式修改图结构的开销，并引入动态平滑性追踪以保持紧凑的内存占用。本文在 SAT 2026 上发表的工具体系论文基础上作了两方面的扩展：其一，提出了一种并行的模型枚举算法，各线程认领连续的模型索引批次，通过直接访问查询跳转到本批次的第一个模型，再顺序枚举其余模型；其二，将计数引擎推广到加权模型计数，并进一步推广到交换半环上 d-DNNF 电路的求值，同时保留隐式条件化与动态平滑性这两项特性。

---

## 658. RGBMimic: Direct Humanoid Control from Monocular RGB Video

**arXiv ID:** 2612.37182 | [PDF](https://arxiv.org/pdf/2612.37182v1)

**作者:** Zejian Kang `[一作]` (Zhejiang University), Xiangru Huang `[通讯]` (Westlake University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Pose Estimation` `Representation Learning` `World Model` `Video` `Sequential`

许多现有的通过单目视频控制远程人形机器人的系统，依赖于将视频转换为中间参考姿态序列供机器人跟踪，然而即便参考序列与表演者高度吻合，机器人仍可能出现步幅偏小、节奏丢失甚至跌倒的情况，且误差往往源自若干条指令之前的重心转移。RGBMimic 将单目视频特征直接映射为电机指令，并从由此产生的运动中学习，在训练阶段引入一个可微世界模型，预测未来 20 步的闭环执行过程，从而使抬脚或落地时刻的误差能够经由控制器反向传播，优化更早时刻的指令。在仿真环境中，基于 451 段 AIST++ 片段的缓存特征进行评估，相对于九种基线中在各指标上表现最强者，RGBMimic 将关节角度误差降低了 10.7%，抬脚误差降低了 47.8%。在受控的消融实验中，世界模型监督将局部身体位置误差从 8.03 厘米降至 7.32 厘米。

---

## 659. Touch-AoE: Joint Tactile and Geometric Modeling of Egocentric Hand Manipulation

**arXiv ID:** 2612.37032 | [PDF](https://arxiv.org/pdf/2612.37032v1)

**作者:** Yifan Yang `[一作]` (Ant Digital Technologies, Ant Group), Kai Zhu `[通讯]` (Ant Digital Technologies, Ant Group)

**关键词:** `Robotics` `Pose Estimation` `Representation Learning` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Contrastive Learning` `Video` `Image` `Mesh` `Multimodality` `Sequential` `Benchmark`

本文研究了从人类第一视角视频中为灵巧手-物体操作提供监督的难题，重点关注手-物体接近、接触起始以及接触过程中触觉响应的变化。作者提出了 Touch-AoE 框架，通过 Ego Hand Interface（EHI）统一几何与触觉监督，EHI 是一种在共享手部网格上联合编码手部姿态、表面交互场、接触状态和相对触觉响应的表示。为预测这些场，作者提出 FeelFormer 模型，该模型以四个连续 RGB 帧和相机内参为输入，联合预测双手的全部 EHI 分量，并在同步的手部姿态、物体运动捕捉和触觉手套测量数据上进行训练。在 14 个数据集上的评估表明，双向外观配对与区域对比学习使真实戴手套视频上的对齐关节误差降低 2.0 毫米，并使编辑后的裸手视频上的响应 cIoU 提升 9.0 个百分点，同时 FeelFormer 在响应 vIoU 上也优于触觉专用模型。在真实场景第一视角视频上的定性结果展示了模型对未见场景中新物体的泛化能力，作者还验证了 FeelFormer Annotations 在物理灵巧手上用于触觉预测的可迁移性与规模化效果，并公开了 FeelFormer、Touch-AoE GT 和 FeelFormer Annotations。

---

## 660. DriftRect: Selective Trajectory Rectification for Faithful Flow-Based Image Editing

**arXiv ID:** 2612.37181 | [PDF](https://arxiv.org/pdf/2612.37181v1)

**作者:** Xiaotian Zheng `[一作]` (Nanjing University of Science and Technology), Lei Luo `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Computational Efficiency` `Flow-based Model` `Rectified Flow` `Image` `Text` `Multimodality` `Benchmark`

本文研究了文本引导图像编辑所面临的挑战：无反演方法虽可实现直接编辑，但可能引入非预期的改动；而基于反演的方法能更好地保留源图像结构，却以牺牲编辑灵活性为代价。作者提出 DriftRect，一种选择性轨迹校正框架，将两类方法相结合——保留原生的源-目标速度差作为编辑驱动力，同时利用源图像反演提供辅助参考。该方法通过比较源条件与目标条件下的响应，识别出应当鼓励变化与应当保护源信息的区域，并采用外部速度阻尼和有界的源参考校正来减少非预期漂移，同时借助通道-时间释放与变更词元补偿来支持预期编辑。此外，本文还引入了分块权重复用（BWR），以减少编辑过程中反复的模型权重传输。在 Controlled28 和 PIE-Bench 上的实验表明源图像保真度得到提升：具体而言，在 PIE-Bench 上，DriftRect 相比 FlowEdit 将 LPIPS-I 和背景 LPIPS 分别降低了 2.46% 和 3.02%；在 4 GiB 权重流式加载条件下，BWR 使同一控制器的缓存执行速度提升 1.741 倍，同时保持所测试的 BF16 输出不变。

---

## 661. Multigenerational dynamics of safety mechanism contamination in cross-border AI distillation

**arXiv ID:** 2612.37084 | [PDF](https://arxiv.org/pdf/2612.37084v1)

**作者:** Miao-Miao Yi `[一作]` (Graduate School of China Academy of Engineering Physics), C. P. Sun `[通讯]` (Graduate School of China Academy of Engineering Physics)

**关键词:** `Artificial Intelligence` `Knowledge Distillation` `Physics Related`

AI模型的跨境知识蒸馏在源部署区域与目标部署区域实施不同安全政策时，存在污染安全机制的风险。作者构建了一个联合统计力学模型，包含三种粗粒化输入状态，并运用重整化群方法追踪安全污染在连续多代蒸馏过程中如何演化。他们将此前发现的一种可靠性—安全性权衡关系推广到两种政策在某些输入上存在分歧的情形，推导出了一个不等式，以共同判别能力与政策特异性危害判别能力来界定该权衡关系。对于一个学生模型既从前一代学习、又从固定外部教师学习的蒸馏过程，重整化群流揭示出不同的相：在两种政策分类一致的输入上，可靠性与安全性可同时提升，而在两种政策分类不一致的输入上安全性则会下降。当外部教师的可靠性与安全性均较高时，作者得到一个安全性阈值——学生模型在初始代必须超过该阈值，才能在后续各代中抵御污染——并在相边界附近推导出一个可检验的平方根标度律。他们还发现，若学生在有争议输入上的安全性在初始代较低，那么从一个可靠性与安全性中等的教师处进行蒸馏，仍可提升其安全性。

---

## 662. SplatAdam: Zero-Drift Sparse Optimization for Large-Scale Gaussian Splatting

**arXiv ID:** 2612.37051 | [PDF](https://arxiv.org/pdf/2612.37051v1)

**作者:** Yi Bao `[一作]` (Institute of Space Earth Science, Nanjing University), Zhou Huang `[通讯]` (Institute of Remote Sensing and Geographic Information System, Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Gaussian Splatting`

梯度为零的高斯在 Adam 下仍会移动，因为其动量持续存在，这使得高斯泼溅中的稀疏优化更加复杂——渲染器需要几何信息来判断哪些高斯可见。SplatAdam 通过将每个几何参数表示为均衡坐标（即假设未来所有梯度都消失时该参数将趋近的值），使渲染器无需更新不活跃的几何即可测试可见性。由于从这些新坐标进行渲染会改变训练过程中所看到的梯度，该方法对不透明度保留稠密的 Adam，以避免重置后过早剪枝，并且仅使用二阶矩来更新球谐系数。在 11 个公开的三维高斯泼溅场景上，FP32 下的 SplatAdam 将平均训练时间从 1024 秒缩短至 844 秒，同时平均 PSNR 达到 28.180 dB，而稠密 Adam 为 28.135 dB。在一个包含 2833 万个高斯的航拍场景中，采用随机舍入 BF16 外观矩的 SplatAdam 相比稠密 Adam 将训练时间减少了 31.6%，峰值 GPU 显存占用减少了 20.3%，PSNR 仅下降 0.011 dB。

---

## 663. Fast Distributed $(Δ+1)$-Coloring with Near-Linear Total Communication

**arXiv ID:** 2612.37184 | [PDF](https://arxiv.org/pdf/2612.37184v1)

**作者:** Magnús M. Halldórsson `[一作]` (Reykjavík University), Amirhossein Janfaza `[通讯]` (Reykjavík University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

在CONGEST模型中，针对(Δ+1)-着色的快速随机化算法通常需要在几乎每一条边上传递消息，从而产生Ω(m)的总通信量，其规模可达Θ(nΔ)。本文表明，如此高的总通信量并非必需：在具有共享随机性的KT₁变体CONGEST模型中，任意n个顶点的图都可以以高概率仅用Õ(n)比特完成(Δ+1)-着色。当Δ ≥ log^(2+δ) n（δ为正常数）时，该算法在O(log* n)轮内完成；否则在O(log³ log n)轮内完成，这与Halldórsson、Nolin和Tonoyan提出的需在所有边上通信的算法的轮复杂度相同。该工作的关键贡献适用于Δ ≥ C*·log⁵ n（C*为足够大的常数）的情形，此时图可能含有Θ(n²)条边；而对于更小的Δ，图本身只有Õ(n)条边，已有算法只需传输Õ(n)比特。对于较大的Δ，该方法通过O(n log n)条消息计算一个近似团分解，让每个簇的领导者获知其完整的成员列表并经由不同的中继节点安装两跳路由，并将每一次颜色试探限制在那些以共享随机性采样的颜色列表相交的边上；与分布式调色板稀疏化不同，该算法还会在稀疏化图之外进行通信，同时仍将总通信量保持在接近线性的水平。这项工作将Flin等人分布式调色板稀疏化结果中所隐含的答案加以强化，从而在共享随机性设定下回应了Pai、Pandurangan、Pemmaraju和Robinson提出的着色问题。

---

## 664. Weighing the scales: Language models as judges of regulatory impact assessments

**arXiv ID:** 2612.37043 | [PDF](https://arxiv.org/pdf/2612.37043v1)

**作者:** Maxwell Wegelin Sarmento de Carvalho `[一作]` (Superintendency for Tariff Management and Economic Regulation, National Electricity Agency), Marne Santos de Melo `[通讯]` (Department of Regulatory Policy, Secretariat for Competitiveness and Regulatory Policy, Ministry of Development, Industry, Trade and Services)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Text` `Benchmark`

本文探讨了在利用语言模型评估监管影响评估时所面临的挑战，即应考察此类模型需要再现何种人类判断。作者以21份巴西监管影响评估报告和50项评估标准为基础，将五种语言模型与人类参照标准进行比较，并另由三位人类评审者对其中七份报告进行评分。研究发现，各语言模型之间的一致性高于其中任一模型与人类参照标准之间的一致性；具体而言，在人类参照标准给出零分的情况下，模型在约三分之二的评估中给出了正分。此外，人类评审者之间亦存在分歧：与参照标准一致性最高的那个模型，恰恰是与另一位人类评审者一致性最低的模型。这些发现表明，人类参照标准的选择与公开披露是规制自动化评估的核心所在，机构必须明确自身对评估标准的解释，并以此指导面向该目的的语言模型之选择、调适与监测。

---

## 665. Code Review Comment Smells: Bridging Context-Aware LLM Classification and Practitioner Perspectives

**arXiv ID:** 2612.37066 | [PDF](https://arxiv.org/pdf/2612.37066v1)

**作者:** Şükrü Eren Gökırmak `[一作]` (Bilkent University), Eray Tüzün `[通讯]` (Bilkent University)

**关键词:** `Software Engineering` `Classification` `AI Code Assistant` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text`

本研究考察了评审上下文、示例选择和检索增强生成（RAG）如何影响代码评审意见异味（即反复出现的低质量反馈模式）的检测效果，以及从业者如何评价作者提出的分类体系。作者在448条人工标注的OpenStack Nova评审意见上评测了三种大语言模型（GPT-5-mini、LLaMA-3.3和DeepSeek-V4-Pro），报告了每种配置在五次运行中的宏F1中位数，并对43名从业者进行了问卷调查，内容涉及一个包含六种异味和三种有用意图的分类体系。在仅使用差异（diff）的基线上加入回复内容后，GPT-5-mini的宏F1从0.4244提升至0.4521，LLaMA-3.3从0.3908提升至0.4221，但DeepSeek-V4-Pro并未从中受益；无条件地纳入其他拉取请求线程会降低性能，不过将其限制为包含引用性关键词的15条评论时，在十二组对比中有七组优于仅使用回复的方案。无论是人工选择还是基于BM25的示例选择，都未能稳定优于零样本提示，且在所测试的配置下RAG并未提升宏F1。在从业者调查中，86.0%的人认可该分类体系适用于人工撰写的评论，72.1%认可其适用于自动化评论，83.7%的人偏好对评论草稿提供实时反馈。作者据此得出结论：评审工具应优先检测"不正确"和"含糊"这两类评论，它们是被多数从业者负面评价最多的异味，然而性能最好的分类器却往往将其错误标注为有用评论。

---

## 666. R$^2$: Geometric Regressors Are Effective Point Cloud Registration Learners

**arXiv ID:** 2612.37025 | [PDF](https://arxiv.org/pdf/2612.37025v1)

**作者:** Hao Deng `[一作]`, Shaoyi Du `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Optimization` `Point Cloud`

本文提出了R2，一种点云配准框架，将配准任务重新表述为一次性共享几何回归，而非学习显式的对应关系或描述子。其核心机制是利用一组紧凑的几何锚点，为两个部分观测预测一个共享的、以点对为条件的规范空间，其中规范坐标被分配给来自两个视角的采样点，包括重叠区域之外的点。随后，通过在预测的规范几何中进行互最近邻匹配来建立对应关系，并借助基于奇异值分解的闭式Kabsch求解器恢复刚性变换。为改善部分重叠条件下的规范化效果，本文引入了一种跨视角几何耦合损失，以关系监督补充坐标回归，且该框架仅需成对位姿监督，无需标注逐点对应关系标签。在3DMatch和3DLoMatch上的实验表明，R2以简洁的无需RANSAC的推理流程取得了具有竞争力的配准精度，并在速度与精度之间实现了良好的权衡。

---

## 667. SPOTCAP: Unified End-to-End Event Spotting and Captioning for Tennis Videos

**arXiv ID:** 2612.37121 | [PDF](https://arxiv.org/pdf/2612.37121v1)

**作者:** Antoine Brimont `[一作]` (Télécom SudParis, Institut Polytechnique de Paris), Titus Zaharia `[通讯]` (Télécom SudParis, Institut Polytechnique de Paris)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Generation` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Text` `Multimodality`

本文研究广播网球视频的自动分析难题，该任务既要求对快速事件进行精确定位，又要求生成丰富的自然语言解说。现有方法面临权衡：精确事件检测（PES）模型能捕捉高帧率动态，但局限于固定的事件类别；而视频大语言模型能生成流畅描述，却以低帧率运行；近期面向网球的方法通过解耦式流水线将二者结合，即由外部检测器把检测到的事件序列化为文本再输入视频大模型。作者提出 SPOTCAP，据称是首个能从原生高帧率视频中联合完成帧级事件检测与回合级字幕生成的单一模型，其做法是将每一帧压缩为单个视觉 token，在因果语言解码器内对视觉 token 施加双向注意力，并用检测目标与字幕损失共同监督每个视觉 token；作者进一步证明检测标注可转换为问答对用于预训练。在评测中，SPOTCAP 在独立标注的回合上的事件检测几乎与专用的 TennisExpert 检测器持平，但在细粒度属性上仍有差距；检测监督使视觉表征按事件类型形成结构，进而提升了字幕生成质量。在字幕生成方面，SPOTCAP 优于无记忆的 TennisExpert 流水线，并与完整版保持可比竞争力，同时仅使用单个 42 亿参数的模型、缩短 14 倍的输入上下文以及约一半的推理显存。

---

## 668. Video2Commentary-Bench: Can MLLMs Generate Clue-Grounded Commentary from Streaming Sports Videos?

**arXiv ID:** 2612.37119 | [PDF](https://arxiv.org/pdf/2612.37119v1)

**作者:** Lidong Zou `[一作]` (Nanjing University), Guo Chen `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Object Detection` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

可靠地生成流式体育解说要求模型依据每一时刻可获得的视觉证据来判断是否解说、何时解说以及解说什么内容，然而现有基准测试对这些能力的联合评估十分有限。为填补这一空白，本文提出了Video2Commentary-Bench，这是一个面向流式体育解说的线索锚定基准，包含81段体育视频，总时长932.5分钟，每段视频均保留完整、时间连续且带有上下文信息的比赛片段。该基准包含3,254个带时间戳的解说片段，其中2,680个片段与6,011个视觉线索框相关联，并在结构上设有一项用于因果流式解说生成主任务和两项诊断任务，分别用于解说到时空定位的映射以及基于框条件的解说生成。对11个代表性开源与闭源多模态大语言模型的评估显示，这些模型在视觉证据定位和事实可靠解说生成两方面均存在明显局限：最佳联合时空定位得分仅为27.48%，而即便提供了显式视觉线索，事实准确性最高也只有11.88%。这些发现凸显了生成及时、视觉锚定且事实可靠的体育解说所面临的巨大挑战，该基准旨在推动这一方向的进一步研究。

---

## 669. When the Rule Is Clear but the Case Isn't: How User Claims Shape LLM Advice

**arXiv ID:** 2612.37107 | [PDF](https://arxiv.org/pdf/2612.37107v1)

**作者:** Jennifer Hsia `[一作]` (Carnegie Mellon University), Aarti Singh `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了用户关于自身情况的声称如何影响大语言模型所给出的建议，尤其是当用户断言自己符合某项规则的适用条件、却省略支撑该断言的事实依据时。作者基于英国政府指导文件构建了63个情境，比较了在其他条件完全相同、仅在用户是否声称该规则适用于自身这一点上有所差异的请求。在测试的五个模型中，此类声称使模型按"规则已适用于用户"来给出建议的比例从12%大幅上升至73%，尽管相关事实依据依然缺失。这一效应并非单纯的迎合偏差：当用户确实提供了相关事实且该事实与声称相矛盾时，声称仅使符合该声称的回答比例上升3个百分点。此外，指示模型核查用户的假设虽能降低但无法消除这种虚高现象，而且大多数顺从用户声称的回答都未告知用户该建议是有赖于这一声称的，这意味着建议读起来像是确认了某件用户仅作断言而未经验证的事情。

---

## 670. Provenance-Verified Training Signals for Executable Table Reasoning

**arXiv ID:** 2612.37298 | [PDF](https://arxiv.org/pdf/2612.37298v1)

**作者:** Qi Hao `[一作]` (University of Macau), Pengyang `[通讯]` (University of Macau)

**关键词:** `Computation and Language` `Data-Centric Learning` `Explainability and Interpretability` `Large Language Model` `Supervised Fine-Tuning` `Tabular` `Text`

本文针对可执行表格推理中仅依赖答案监督的局限性展开研究：在该场景下，模型生成的程序经执行后产生最终答案，但训练信号仅验证执行结果是否正确，从而对所有答案正确的程序一视同仁，而不论其实际依赖了哪些表格证据。作者认为，仅凭执行正确性不足以完整刻画一个成功验证的程序，因此引入执行溯源（execution provenance）——即程序执行过程中的单元格级访问轨迹——作为额外的监督来源。他们提出了溯源锚定偏好优化（Provenance-Grounded Preference, PGP）框架，该框架追踪生成程序在执行过程中访问了哪些单元格，并将这些访问与参考支撑证据进行比对，把答案正确性与证据覆盖度相结合，从而为本应被同等对待的程序生成差异化的训练信号。所得的溯源感知信号可直接融入现有优化范式，而无需改变其底层目标函数。在多个可执行表格推理数据集上的大量实验表明，该方法在答案准确率上取得了一致的提升，印证了执行溯源作为一种超越答案正确性的监督信号的实证价值。

---

## 671. Same Budget, Different Learner: Schedule Gap in Active Learning

**arXiv ID:** 2612.37076 | [PDF](https://arxiv.org/pdf/2612.37076v1)

**作者:** Julia Machnio `[一作]` (Pioneer Centre for AI, University of Copenhagen), Mostafa Mehdipour Ghazi `[通讯]` (Pioneer Centre for AI, University of Copenhagen)

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Image` `Biomedical Data` `Benchmark`

主动学习方法通常在相同标注预算下以准确率进行比较，但摘要指出，同一预算既可以通过许多小的采集批次实现，也可以通过少数大的采集批次实现，从而导致不同的模型更新并可能带来不同的准确率。为研究深度主动学习中的这种采集调度依赖性，作者定义了"调度差距"（schedule gap）这一指标，用于衡量在相同累计预算下不同采集调度之间的平均准确率差异，并在十种方法和五个自然图像与医学图像分类数据集上进行了评估，发现平均调度差距介于1.42%至4.26%之间，且调度敏感度较低的方法并不必然取得最强的预测性能。受此启发，作者提出了ALPS——一种调度器，它利用估计得到的学习者状态，将每个采集批次在代表性、覆盖度和不确定性之间进行分配；ALPS取得了最高的平均预测性能，同时将平均调度差距保持在1.78%，并在医学影像数据集上获得了最大的性能提升。实验结果表明，累计预算虽能反映已获取的监督信息，但并不能完全刻画学习者的状态，也无法据此确定哪一种采集策略在下一步最为有效。

---

## 672. HI-OPD: Hindsight-Informed On-Policy Distillation for Long-Horizon LLM Agent

**arXiv ID:** 2612.37194 | [PDF](https://arxiv.org/pdf/2612.37194v1)

**作者:** Yufei Chen `[一作]` (Shandong University), Zhaochun Ren `[通讯]` (Leiden University)

**关键词:** `Machine Learning` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

为应对将长时程任务求解能力从大语言模型迁移至更小模型的挑战，本文指出标准同策略蒸馏（OPD）存在两点局限：无条件地向教师模型对齐会限制学生的探索并复制其冗余习惯，且以学生的部分上下文为条件的前向教师分布可能不准确，从而在训练过程中传播误差。所提出的方法HI-OPD将标准OPD监督作为模仿项，并与来自教师的、经过校准的回合级事后归因信用（基于完整轨迹与结果计算）作为进步项相结合，二者通过动态模仿权重进行平衡——该权重在训练早期以模仿为主导，随着学生能力增强、采样到更有效的动作而逐渐转向以进步为主导。这一设计既利用了教师基于完整轨迹信息所提供的更可靠监督，又保留了学生自身的探索空间。在ALFWorld、WebShop和ScienceWorld上针对Qwen3-0.6B、1.7B和4B开展的实验表明，HI-OPD总体上优于强化学习与OPD基线方法，并且在4B规模上于全部三个基准测试中均超越了30亿倍以上规模的30B教师模型，消融实验与进一步分析也印证了该方法的有效性。

---

## 673. FP32 In, 1e-10 Out: Conjugate Gradients on a Wafer

**arXiv ID:** 2612.37149 | [PDF](https://arxiv.org/pdf/2612.37149v1)

**作者:** Daniel Renschler `[一作]` (High-Performance Computing Center Stuttgart), Johannes Gebert `[通讯]` (High-Performance Computing Center Stuttgart)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Benchmark`

本文研究了在何种条件下，将稀疏矩阵驻留在片上SRAM中的晶圆级芯片，能够通过嵌入FP64迭代精化的FP32共轭梯度法求解大型稀疏线性系统时，性能超越传统GPU，其目标真实残差为1e-10。作者将这一晶圆级方案与NVIDIA A100、H100、H200以及AMD MI300A等GPU进行了对比，每种GPU均运行三种厂商库变体中能达到相同残差的最快者，测试涵盖七个矩阵，右端项数量中位数为五个（不计预处理/设置阶段）。在五个非零元素数为2900万至7800万的结构化矩阵上，晶圆级芯片的求解速度是A100的2.2至4.3倍、H200的1.2至2.3倍、MI300A的1.5至2.9倍；但在两个非零元素数为400万至500万的较小矩阵上，晶圆级芯片仅为A100的0.92至1.25倍，实际上还慢于H200（0.51至0.64倍）和MI300A（0.70至0.80倍）。晶圆级芯片每个矩阵需98至198秒的设置时间，外加约20分钟的编译时间；若计入设置时间（但不计编译时间），在大型矩阵上，它在完成5至117次求解后即可超过A100，在完成14至551次求解后超过H200，而在小型矩阵上始终无法超越MI300A或H200。作者据此得出结论：晶圆级方案对于针对单个大型矩阵的重复求解才具有优势，而不适用于一次性求解；他们认为设置开销是改进的最大杠杆，并指出该对比使用的是Jacobi预处理的CG，而非各机器上可用的最优求解器。

---

## 674. LLMs as Trustors: Trustworthiness Evaluation and Task Delegation in Large Language Models

**arXiv ID:** 2612.37295 | [PDF](https://arxiv.org/pdf/2612.37295v1)

**作者:** Filippo Cantucci `[一作]` (Institute of Cognitive Sciences and Technologies, National Research Council of Italy), Rino Falcone `[通讯]` (Institute of Cognitive Sciences and Technologies, National Research Council of Italy)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text`

基于大语言模型的智能体在混合多智能体系统中日益扮演委托方的角色，将任务委派给人类和其他智能体；依据信任的社会认知模型，此类委派应取决于受托方的能力与意愿——即其可信度——同时也取决于情境的充分性，后者会影响委派决策，却不属于受托方自身的特征。两项研究考察了大语言模型在评估受托方以及委派任务时是否依赖这些组成部分，以及它们是否还受到社交性的影响——社交性是一种与任务无关的社会特征。在研究一中，五个大语言模型在描述能力、意愿和情境充分性的书面情境中评估一位人类受托方的可信度，其中部分情境包含无关证据；模型还需报告其所依赖的证据、为每条证据归属的维度及其在评估中的权重。结果显示，能力、意愿和情境均提升了可信度判断，且三者存在相互依赖的效应，即便在存在无关证据的情况下亦然；模型对相关信息进行选择与归类的准确率几乎无误，且各类证据权重的平衡与最终判断相关联。在研究二中，模型需在能力、意愿和社交性方面存在差异的两位受托方之间做出选择，由谁执行任务；结果显示，能力在委派决策中优先于意愿，而社交性仅在其他条件相当的受托方之间才影响选择。作者将这些结果定位为迈向基于大语言模型的智能体实现可预测且可审计的任务委派的一步。

---

## 675. Continuous Routing Repair in Software-Defined Networks

**arXiv ID:** 2612.37291 | [PDF](https://arxiv.org/pdf/2612.37291v1)

**作者:** Leonardo Signore `[一作]` (University of Pisa), Stefano Forti `[通讯]` (University of Pisa)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Graph`

在动态软件定义网络中管理路由配置，要求在基础设施发生变化时迅速作出适应，同时保障服务质量并限制网络重构的规模。本文提出了连续路由修复（Continuous Routing Repair）方法，这是一种声明式方法，利用持续推理来保持有效路由，并仅对违反带宽或时延要求的流进行增量式修复，并将该问题形式化为一个在最大化修复流数量的同时最小化路由变更和端到端时延的优化问题。该方法在开源原型系统 CoReroute 中实现，该系统同时提供带截止时间的穷举修复策略和启发式修复策略。实验表明，启发式策略在 95% 的修复场景中与带截止时间的穷举策略表现相当；连续修复相比从头重新计算路由平均实现 14.1 倍加速，最高可达 54.4 倍。平均而言，连续修复使发生变更的流的比例降低了 63.2%，对称差距离降低了 71.1%，而端到端时延仅增加 0.8%。

---

## 676. Measuring and Improving Drawing Abilities in Vision-Language Models through the Lens of Human Cognition

**arXiv ID:** 2612.37223 | [PDF](https://arxiv.org/pdf/2612.37223v1)

**作者:** Marco Cipriano `[一作]` (Hasso Plattner Institute), Yael Vinker `[通讯]` (MIT CSAIL)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Data-Centric Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

绘画是与语言并列的人类基本交流与视觉推理方式之一，然而对AI模型而言"绘画"究竟意味着什么仍缺乏清晰界定，现有方法各自针对个别的绘画任务，未能回答通用绘画能力是否可以被习得这一问题。基于人类认知研究，作者提出了一个统一的绘画任务空间，沿两个维度进行组织——视觉内容的来源以及所需的转换程度——并表明将现有方法映射到该空间上可揭示出绘画能力被割裂地分散在各个专用系统之中。他们构建了一个涵盖该空间不同区域的八项任务基准，并评测了二十个开源权重与闭源的视觉-语言模型，发现能力较强的模型在绘制函数图像等符号性任务上表现良好，却难以相对于视觉输入精确落笔，且推理能力有助于改善粗略的空间判断，却无法提升精确的笔触定位。为弥补这一差距，作者依据该任务空间构建了合成训练数据；在此类数据上进行微调可改善笔触定位，相关增益还能迁移至未见过的任务，同时基本保持通用的语言性能。代码、数据与模型将予发布。

---

## 677. Sublinear Time Clustering: Taming Random Walks in Arbitrary Noise

**arXiv ID:** 2612.37239 | [PDF](https://arxiv.org/pdf/2612.37239v1)

**作者:** Michael Kapralov `[一作]` (cole Polytechnique Fdrale de Lausanne), Ekaterina Kochetkova `[通讯]` (cole Polytechnique Fdrale de Lausanne)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Anomaly Detection` `Graph`

本文研究图论中判定给定两个顶点是否属于同一社区的问题，其中社区被定义为一个顶点诱导的扩展器（expander），其与图的其余部分由一个 ε-稀疏割相分离。经典的生日悖论论证表明，至少需要 Ω(√|S|) 次查询，但是否存在能达到该下界的算法仍是开放问题，部分原因在于碰撞计数具有不稳定的 ℓ₂ 性质，使得来自随机游走的碰撞统计量被社区外部的噪声严重污染。对于较小的 ε ∈ (0,1)，作者给出了一个算法，仅需约 |S|^{1/2+Õ(1/log(1/ε))} 的时间和查询次数即可区分上述两种情形；相对于 Yoshida (2011) 以及 Chiplunkar、Kapralov、Khanna、Mousavifar 和 Peres (2018) 的已有下界，该结果在对 ε 的精确依赖上是紧的。其核心技术贡献是一种新颖的游走树（walk-tree）采样过程，它将多项式过滤的新视角——由 Kapralov、Kochetkova 和 Wrzos-Kaminska (2026) 近期提出——与如下观察相结合：生日悖论式的随机游走采样以相互依赖的树状结构进行效果最佳，从而能有效剔除噪声顶点，同时保留高于噪声水平的簇。该过程可处理任意数量的社区：当图中包含 k 个社区时，它能够在约等于其簇规模平方根的时间内判定两个顶点是否属于同一社区，即使存在任意噪声也不受影响，且与 k 无关，从而为 Czumaj、Peng 和 Sohler (2015) 及后续工作提出的谱聚类查询器框架给出了一个近乎最优的鲁棒版本。

---

## 678. CER: Generative Referring Expression Grounding as Compositional Evidence-Guided Ranking

**arXiv ID:** 2612.37216 | [PDF](https://arxiv.org/pdf/2612.37216v1)

**作者:** Jiaqi Wu `[一作]` (Tsinghua University), Jing Liu `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Retrieval` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了指代表达理解（referring expression comprehension）问题，即定位图像中符合自然语言描述的区域，并指出基于候选框的视觉定位方法中存在一种"条件竞争瓶颈"：当一个包含多个相互依赖条件的完整表达，与所有候选区域一同输入视觉语言模型，而模型将每个候选压缩为单一匹配分数时，各条件会在一次前向决策中相互竞争，模型可能仅依赖少数显著线索，而不对其余条件进行显式验证。为解决这一问题，作者提出了面向多模态大语言模型的组合式证据引导排序框架（CER），该框架构建紧凑的目标类别候选清单，针对每个解析出的条件逐一评估所有候选，并使用全局梯度提升树排序器对所得证据进行聚合。在 FineCops 以及两个 Cops-Ref 划分上，采用较小定位骨干网络的该框架比 Qwen3.6-35B-A3B 高出 4.34–7.27 个点；在 Ref-Adv 上，其准确率高于 Qwen3-VL-4B-Thinking 和 Qwen3-VL-8B-Thinking，且无需依赖冗长的推理链。这些结果表明，结构化的候选级证据比更长的隐式推理能够实现更可靠的组合式视觉定位。

---

## 679. Invalid Depth Is Not Missing Depth

**arXiv ID:** 2612.37311 | [PDF](https://arxiv.org/pdf/2612.37311v1)

**作者:** Yucheng Xiao `[一作]`, Jiaheng Chen `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Data-Centric Learning` `Robotic Intelligence` `Image` `Multimodality` `Benchmark`

本文研究了未见物体实例分割中常见RGB-D流程所存在的一个问题：这些流程将无效深度像素编码为XYZ=(0,0,0)，使其位于光学中心，从而将深度缺失与深度为零的测量值混为一谈。在OCID和OSD基准上，有11–24%的像素缺失深度，而用于训练的合成数据却是完整的，由此造成分布失配。作者通过在冻结的模型检查点进行受控干预，表明无效深度的处理方式可能混淆鲁棒性比较：在禁用有效性过滤的UCN中，仅随机移除0.5%的有效像素就能使Object-F降至零，而同等比例的结构化移除仅造成约一个点的损失，凸显了随机损坏与结构化损坏之间的差异。为解决这一问题，作者构建了一个损坏协议，对观测到的缺失区域的形状与位置进行采样，并提出了一种无需训练的干预方法ProxFill，它仅在距离阈值范围内复制最近有效像素的XYZ三元组。在将半径固定于一个不相交的验证划分后，ProxFill在原生OSD输入上使UCN+的Object-F和Boundary-F分别提升2.77和6.93个点，使MSMFormer分别提升6.04和15.11个点。将相同的向量在被填充像素之间进行置换，会在损坏条件下大幅消除这一收益，证实了真正起作用的是插补值的空间对应关系。配对对照实验将预测效果的变化与深度有效性过滤的改变区分开来；当损坏生成器的两个组成部分均排除目标数据集时，以及在真实飞行时间（ToF）物体测试中跨五个推理随机种子时，性能增益依然保持。这些结果将局部图像几何对应关系确定为影响所评估流程鲁棒性测量的一个因素。

---

## 680. When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?

**arXiv ID:** 2612.37294 | [PDF](https://arxiv.org/pdf/2612.37294v1)

**作者:** Chang Wu `[一作]` (University of Electronic Science and Technology of China), Rui Zhang `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computation and Language` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Text` `Benchmark`

本文研究了掩码扩散语言模型在重新掩码（remasking）后何时能有信心地修复自身缺陷，以及在何种情况下阻断这种"复制—修复"行为、转而进行局部编辑能带来更短的重试。作者推导出了承诺（commitment）阶段的一个精确切换阈值，以及针对 k 个位点的紧界：k+1 条并行轨迹或 2^k 条串行轨迹（当惩罚耦合在 T 轮内改变某一目标的优先级时为 2T），并基于并行界提出了一种免调参、单次遍历的双位点回退策略。他们通过抽取式测试、公开测试（Base）和增强测试（Strict），在 MBPP 和 HumanEval 上对参数规模为七至八十亿的 LLaDA、Dream 和 Dream-Coder 模型进行了评估。在已知位点上，204 项 Strict 增益中有 203 项来自 15 个问题中通过 Strict 的补丁，且性能差距体现在问题之间而非同一问题内的不同掩码之间。在原始宽度下，32 次调用的回退策略在指令模型上比完全重试高出 3.24 个百分点，在 Dream-Coder 上高出 4.87 个百分点，且将步数翻倍时未见明显变化。在紧凑重试设置下，非诊断性增益涉及 4 个问题且重排序空间为零，而基于置信度的重新掩码主要在编辑列表为空时对 Dream-Coder 有帮助。对所学重新掩码机制（RemeDi）的审计显示，训练后复制惯性依然存在，翻转率仅为 0.10%–0.14%，这表明打破复制锁定并扩大候选覆盖范围是改进扩散语言模型修复能力的方向。

---

## 681. ContextProv: Visual Diagnosis of Context Assembly Provenance in Multi-agent Systems

**arXiv ID:** 2612.37271 | [PDF](https://arxiv.org/pdf/2612.37271v1)

**作者:** Xiaolin Wen `[一作]` (Nanyang Technological University), Yong Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Anomaly Detection` `Agentic AI` `Text`

多智能体系统依赖于能够动态组装智能体上下文的框架，这些框架通过管理信息何时以及如何向智能体提供并在执行过程中不断演化来发挥作用，但这一过程可能遗漏必要信息或保留错误信息，从而导致任务失败或不必要的开销。诊断此类问题十分困难，因为相关证据分散于各个智能体与操作之中，并随时间不断演变。为解决这一问题，本文提出了一个可视化分析系统 ContextProv，帮助开发者理解上下文组装的溯源过程并诊断相关问题。该方法引入了上下文组装溯源模式（Context Assembly Provenance Schema）以支持跨多智能体系统的一致性诊断，设计了一条从执行轨迹中重建溯源信息并筛查问题的处理流程，并提供了三个协同视图，帮助开发者探索上下文组装过程及相关问题。通过对七条执行轨迹的定量评估、两个案例研究以及与经验丰富的多智能体系统开发者的访谈，结果表明 ContextProv 能够有效帮助开发者理解上下文组装溯源并诊断组装问题。

---

## 682. A Stackelberg Incentive Mechanism for Sustaining Participation in Federated Learning Across Heterogeneous Edge Nodes in Smart Cities

**arXiv ID:** 2612.37269 | [PDF](https://arxiv.org/pdf/2612.37269v1)

**作者:** Mohammed El Hanjri `[一作]` (ENSIAS, Mohammed V University in Rabat), Hamidou Tembine `[通讯]` (TIMADIE)

**关键词:** `Computer Science and Game Theory` `Federated Learning` `Optimization` `Recurrent Neural Network` `Time Series`

联邦学习能够在无需收集设备数据的前提下，跨异构且资源受限的边缘设备训练共享模型，但由于本地训练会消耗每台设备的能量与计算预算，其效果依赖于设备的自愿参与。本文研究了智慧城市水表计量部署场景中的该问题：多接入边缘计算服务器上的公用事业服务商直接在智能水表上训练长短期记忆（LSTM）需求预测模型，且用水记录始终不出用户场所。由于联邦平均（FedAvg）的精度取决于参与训练的水表数量及其投入程度，缺乏补偿的部分参与会降低模型质量。作者设计了一种嵌入联邦学习训练回路的斯塔克尔伯格（Stackelberg）激励机机制：服务商作为领导者设定决定总支付额的奖励费率，智能水表作为跟随者通过选择本地精度目标以最大化各自效用在非合作博弈中相互竞争。文中推导了跟随者纳什均衡与领导者最优奖励费率的闭式表达式，并给出了该机制保证非负效用、保留成本高效设备、以及随模型成熟而降低支出的成立条件。基于真实部署两年的记录数据，该机制将每轮参与率从设备总量的20%提升至67%，使全局模型达到87.5%的准确率，而最优无补偿基线为82.4%、FedAvg仅为46.4%，平均绝对误差分别降低21%和59%。均衡奖励费率在达到该精度的同时，比过度奖励策略节省33%的预算。

---

## 683. SERA-D: Mapping Canopy Height Change Directly from Sentinel Time Series

**arXiv ID:** 2612.37275 | [PDF](https://arxiv.org/pdf/2612.37275v1)

**作者:** Thomas Boudras `[一作]` (Laboratoire des Sciences du Climat et de l'Environnement, CEA, CNRS, UVSQ, Université Paris-Saclay), Philippe Ciais `[通讯]` (Laboratoire des Sciences du Climat et de l'Environnement, CEA, CNRS, UVSQ, Université Paris-Saclay)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Object Detection` `Anomaly Detection` `Image` `Time Series` `Agriculture Related`

监测森林生长与干扰对碳核算和森林管理至关重要，但大多数卫星衍生产品仅以10–30米分辨率将树木覆盖损失绘制为二值标签，无法捕捉小规模干扰和垂直生长，而通过比较不同日期预测的冠层高度图来估算变化的方法又受限于单次预测中的噪声。SERA-D是一种深度学习超分辨率模型，可直接由Sentinel-1和Sentinel-2时间序列预测1米分辨率的冠层高度差异图，其训练数据为法国机载激光扫描（ALS） successive 观测之间经去噪处理的高度差，编码器则采用为冠层高度制图预训练的SERA-H。在法国四个测试区和丹麦一个测试区与六种现有产品的对比评估中，SERA-D预测的生长量在Bauges测试区聚合至100米分辨率时与ALS参考数据的相关系数达r=0.64，而两种现有生长产品的最高相关系数仅为0.17，不过其生长幅度存在低估。在干扰检测方面，SERA-D在基于免费卫星影像的产品中实现了精确率与召回率的最佳平衡：对于100至400平方米的中等规模干扰，其在Bauges区可检测出52%的事件，而其他最优的Sentinel或Landsat基产品仅为17%；对于大于400平方米的干扰，其性能接近FORMSpoT（基于1.5米SPOT-6/7影像），检测率达92%、精确率为86%，而FORMSpoT分别为95%和91%。在丹麦，SERA-D无需重新训练即保持了相对现有产品的优势，表明直接从Sentinel时间序列学习高度变化是利用免费数据进行精细尺度森林动态监测的一种极具前景的方法。

---

## 684. TorchCAD: A Differentiable Implicit Geometry Kernel

**arXiv ID:** 2612.37246 | [PDF](https://arxiv.org/pdf/2612.37246v1)

**作者:** Tim Aebersold `[一作]` (ETH Zürich), Mark Fuge `[通讯]` (ETH Zürich)

**关键词:** `Graphics` `Optimization` `Generation` `Representation Learning` `Mesh`

当前CAD内核并不原生支持可微操作，例如实体间的干涉检查、面与面的装配约束以及公差累积分析，这迫使机器学习与优化流程只能将CAD视为黑盒评估器。这一局限源于底层的几何表示方式：边界表示法（B-rep）存储面和边，但不便于进行自动微分；而场表示法（F-rep）虽可微且可并行化，却缺少工程实践中至关重要的可引用面与边。为弥合这一差距，作者提出了TorchCAD——一个代码驱动、GPU加速的F-rep内核，它通过使用连续可微的度量，沿CSG（构造实体几何）树追溯面与边的生成过程来识别它们。该系统提供了可微的面与面约束、带有锐利边缘以及持久化面与边标签的网格提取，以及实体到实体的干涉检查功能。

---

## 685. vFedBench: An Auditable Manipulation-Resistant Leaderboard for Image-to-Video Models

**arXiv ID:** 2612.37224 | [PDF](https://arxiv.org/pdf/2612.37224v1)

**作者:** Shashank Agnihotri `[一作]` (University of Mannheim), Ruben Wolff `[通讯]` (Forest AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Federated Learning` `Reinforcement Learning from Human Feedback` `Prompt Engineering` `Image` `Video` `Text` `Benchmark`

图像到视频生成已成为一种商业化产品类别，但现有的模型排名榜单容易被操纵且难以解读，因为公开的提示词集可能泄露进训练数据，而集中式的人类竞技场则可能被择优呈现或引导。作者提出了vFedBench——一个联邦式、可审计的图像到视频基准测试：各独立机构基于共享的种子提示词模板生成私有测试条目，收集盲测成对投票以及一份涵盖提示词遵循度、一致性、稳定性和物理合理性的八项失败清单，并在公开随机性抽取子集进行审计之前对所有评分条目做出承诺。在分析了4,457个成对投票和9,010项清单评分后，作者发现单一偏好排名会掩盖重要差异：尽管该排名与平均失败率相吻合，但它无法反映一般的失败模式，因为所有受评模型在刚体碰撞场景中都出现了多数失败（57%–94%），而碰撞、穿模和不可能的身体运动等失败类型与总体排名并不相关。值得注意的是，排名第一的模型minimax h3-max在28%的片段中未能保持主体外观——是gemini omni flash（5%）的五倍多——这意味着优先考虑身份稳定性的用户会从选择其他模型中获益。尽管单个评分者在具体清单条目上常有分歧，但总体排名在随机评分者划分和不同机构之间保持稳定，且该基准测试旨在生成一个可审计的排行榜，揭示人类观察者认为各模型在何处失败。

---

## 686. What Transformer FFNs Never See: Theory, Diagnosis, and Lightweight Remediation

**arXiv ID:** 2612.37213 | [PDF](https://arxiv.org/pdf/2612.37213v1)

**作者:** Tinghe Zhang `[一作]` (Tsinghua University), Alex Lamb `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文识别出 Transformer 注意力机制中一种结构性局限，称为路由不可辨识性（routing non-identifiability）：当 value 矩阵的秩至多为 n−2 时，不同的权重向量可产生完全相同的聚合表示，致使具有不同主导源 token 的路由在一个正测度集合上发生碰撞。这一条件在 BERT-Base 中超过 97% 的注意力头上成立，并且在 BERT-Base 中，它在任何前馈计算之前就抑制了至少 107 个路由维度——超过自由度的 84%——这意味着前馈层针对不同的注意力来源接收到相同的输入，因而必须产生相同的输出，从而限制了依赖注意力来源的计算，例如多跳推理、归因和检索。作者认为，深度、宽度和数据都无法弥补这一损失，因为路由权重在前馈层之前就被丢弃了。为解决这一问题，他们提出了路由感知前馈网络（Route-Aware FFN），以不足 1.1% 的额外参数为每个前馈模块附加四项紧凑的路由统计量。在路由重建任务上，标准 Transformer 的源识别准确率为 31.4%，而使用 oracle 路由统计量可达 94.6%，Route-Aware FFN 恢复了其中超过 75% 的 oracle 增益。在 1.1 亿参数规模下，该方法改善了语言建模和翻译，且多跳任务的增益约为单跳任务的六倍。在 70 亿参数规模下，基于 Llama-2-7B 和 Mistral-7B 的实验显示，在 MuSiQue、HotpotQA 和 GSM8K 上的增益超过了参数量匹配的 rank-32 QLoRA 基线，而更广泛的推理指标变化较小，这与底层任务对路由的敏感性相一致。

---

## 687. What Do MRI Pixels Add to Vestibular Schwannoma Growth Prediction? Paired Tests of Image Content and Growth Labels

**arXiv ID:** 2612.37247 | [PDF](https://arxiv.org/pdf/2612.37247v1)

**作者:** May Mei `[一作]` `[通讯]`, May Mei

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data-Centric Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

本研究考察在仅使用几何信息的模型基础上，MRI图像内容能否对前庭神经鞘瘤的生长预测提供有意义的额外贡献，并在两个队列中采用配对检验：UCSD队列（115个治疗前区间，63例患者）和MC-RC2队列（82个随访区间，36例患者）。研究为每个队列分别拟合模型，针对每一种生长定义，在冻结几何模型的同时，将四种校正方式在20个随机种子上进行配对，并在全部四种生长定义下对每次拟合进行评分。空白裁剪保留了面内边界，但在池化后丢失了层数信息；在覆盖99例患者中54例的折中，共享调参选择了零更新。相对于空白输入的增益，在区间生长和年化生长超过20%两种情形下，UCSD为+0.002和+0.149，MC-RC2为−0.933和+0.779；而相对于仅几何模型的增益，按同样顺序分别为−0.541、+0.019、−0.944和+0.821；然而，所有八个条件95%区间均包含零，表明不存在统计学上可靠的收益。在UCSD一个包含12例患者的探索性子集中，第二轮廓在20%阈值下改变了26个区间标签中的6个，而将随访体积减少5%改变了4个标签，且其中同一折内的相同三个翻转导致了两种情形下相对空白输入增益的变化。两个队列在该方案下均未确立恢复MRI裁剪所带来的稳定收益，提示MRI像素的图像内容可能无法在几何信息之外为前庭神经鞘瘤生长提供可靠的预测价值。

---

## 688. Learning to Generalize across Visual Domains for Vision-Language-Action Models

**arXiv ID:** 2612.37227 | [PDF](https://arxiv.org/pdf/2612.37227v1)

**作者:** Haoyu Zhang `[一作]` (Beijing Institute of Technology), Lifeng Fan `[通讯]` (State Key Laboratory of General Artificial Intelligence, BIGAI)

**关键词:** `Robotics` `Domain Adaptation` `Meta Learning` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言-动作（VLA）模型在其训练分布内表现良好，但在面对新的视觉变化（如光照改变或相机位姿偏移）时性能会急剧下降，而传统的微调方法需要昂贵的目标域数据或梯度更新，这阻碍了快速部署。为解决这一问题，作者提出了COMET，一种条件感知元学习框架，它使用基础VLA模型的动作目标，在多样化的视觉域上端到端地训练一个超网络；该超网络编码语义和几何表征，并在单次前向传播中直接输出特定条件的LoRA权重，从而使冻结的VLA模型能够即时适应未见过的环境，无需测试时微调或梯度更新。该框架与模型无关，可支持任何具有可微动作目标的VLA模型。为了系统性地评估适应能力，作者引入了Ladder基准，这是一个基于LIBERO和RoboTwin构建的严重程度分级协议，它在若干视觉扰动维度上划分了三个严重程度等级，其中包括最多同时组合四种偏移的复合条件。在仿真环境和真实世界部署中进行的广泛评估表明，COMET在各个视觉扰动维度上均实现了稳健的域外适应能力，且不损害域内性能。

---

## 689. Agentic Robotic Ultrasound with an LLM Coding Agent

**arXiv ID:** 2612.37225 | [PDF](https://arxiv.org/pdf/2612.37225v1)

**作者:** Joonho Seo `[一作]` (Korea Institute of Machinery and Materials), Deokgi Jeong `[通讯]` (Korea Institute of Machinery and Materials)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Image` `Text` `Multimodality` `Biomedical Data` `Ultrasound`

自主机器人超声检查传统上依赖于针对特定器官的模仿学习策略或预先设计的扫描流程，一旦目标器官或检查目的发生变化，就需要重新采集数据、重新训练或重新设计流程。为解决这一问题，本文提出了一种智能体式（agentic）机器人超声方法：由大语言模型编码智能体根据自然语言指令自主编写自身的控制代码，而非调用预先准备好的工具。该通用编码智能体在没有任何任务特定训练或微调的情况下，仅被授予命令行访问权限以及设备说明、安全规则和自然语言任务指令；它将解剖学术语映射为扫描目标上的位置与方向，编写感知、标定和力控制代码以实现探头接触，并通过解读超声图像来决定探头的后续运动。研究在上腹部体模上评估了三项任务：从剑突下区域向尾侧扫描、获取肾脏的短轴与长轴切面，以及搜寻并回访一处肝脏病灶。在每次运行前重新摆放体模的15次运行中，智能体在无用户指导下完成任务，其中12次（80%）达到成功标准。该方法的一个显著特点是，智能体会用自然语言阐述每一次扫描动作的理由，便于人工审核与口头纠正，且经人工批准后的流程与代码会被积累为技能插件，供后续任务复用。该研究表明，基于大语言模型的机器人控制能够超越物体操作，扩展到既需要解剖学知识又需要接触控制的医疗机器人任务。

---

## 690. InfoGainVLA: Maximizing Visual Information Gain through Action Guided Multi-View Sparsification

**arXiv ID:** 2612.37219 | [PDF](https://arxiv.org/pdf/2612.37219v1)

**作者:** Wei Yao `[一作]` (The University of Hong Kong), Shiyan Hu `[通讯]` (The University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality` `Benchmark`

面向机器人操作任务的视觉-语言-动作（VLA）模型因需处理大量视觉标记而面临巨大的计算开销；尽管视觉标记剪枝能够提升推理效率，但单纯减少标记数量并不足够——高效的VLA推理还需要在受限的视觉标记预算下最大化用于动作预测的信息增益。为此，作者提出了InfoGainVLA，一种动作引导的多视角稀疏化框架，可自适应地利用跨相机视角的视觉信息。在冻结VLA主干网络的前提下，一个仅含0.725M可训练参数的轻量级动作引导标记优先级模块（AGTP）能够在共享预算下跨视角联合筛选与动作相关的标记，从而利用互补的视觉信息；AGTP通过可微注意力门控实现由软到硬的训练对齐，并以真实优先级标签进行优化，在优先保证动作预测准确性的同时保留互补的教师引导。在LIBERO基准测试上，InfoGainVLA仅使用原始视觉标记的25%即可略微超越稠密的OpenVLA-OFT基线，并在87.5%的剪枝率下保持95.9%的平均成功率，同时实现1.89倍的推理加速。在所评估的剪枝方法中，InfoGainVLA在StarVLA-α和π₀.₅上取得了最高的平均成功率与推理加速比。在Franka FR3机器人上的真实世界实验表明，在NVIDIA Jetson Thor平台上可实现1.87倍的推理加速，且操作性能相当。

---

## 691. Multi-BF: Multi-candidate Beyond-View Vectorized Map Generation

**arXiv ID:** 2612.37314 | [PDF](https://arxiv.org/pdf/2612.37314v1)

**作者:** Clara Gomez `[一作]` (Centre for Automation and Robotics, CSIC-UPM), Jorge Villagra `[通讯]` (Centre for Automation and Robotics, CSIC-UPM)

**关键词:** `Robotics` `Autonomous Driving` `Generation` `Transformer` `Auto Encoder` `Sequential`

自动驾驶的安全导航依赖于高精度（HD）地图，而此类地图的创建、维护与规模化需要耗费大量人力和数据成本。尽管近期基于学习的方法能够通过车载传感器观测生成精确地图，从而降低计算开销，但其预测结果局限于平台的视野范围之内，难以支持远距离规划。为解决这一问题，本文提出 Multi-BF，一种自回归编码器—解码器框架，通过预测合理的车道延续，将观测到的矢量化地图扩展至传感器视野之外。该框架首先编码视野内地图的几何结构，随后通过若干自回归解码步骤预测视线之外的车道结构；其解码器包含三个预测头，可生成多个带置信度的候选结果，从而高效应对结构不确定性。在真实驾驶数据所得矢量化地图上的大量实验表明，Multi-BF 显著优于经典基线方法及其前身 BeyondFormer。进一步的评估显示，该方法可泛化至未见过的地理区域，并对多种来源的噪声具有鲁棒性，凸显了其在稳健的视野外矢量化建图方面的应用潜力。

---

## 692. Improved Guarantees for Matroid-Intersection Coloring using Tensor Products

**arXiv ID:** 2612.37264 | [PDF](https://arxiv.org/pdf/2612.37264v1)

**作者:** Stephen Arndt `[一作]` (Carnegie Mellon University), Chaitanya Swamy `[通讯]` (University of Waterloo)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文给出了一个多项式时间算法，用于用 1 + Σ(χ(M_i) − 1) 种颜色对 k 个拟阵的交集进行着色，其前提是输入的拟阵允许与均匀拟阵做可高效计算的张量积——这一性质涵盖了可表示拟阵这一广泛类别。作者将该结果推广到一种混合情形：其中一个拟阵是一般拟阵，其余拟阵满足张量积性质，在此过程中借助了此前关于一般拟阵与划分拟阵交集的高效着色结果。所得到的界无论是就绝对色数界而言，还是就 k 个拟阵交集着色所隐含的 k 近似比而言，都是紧的。这改进了此前最好的算法结果（需要 2(2k−1)·max{χ(M_i)} 种颜色），甚至优于此前最好的非构造性界 (2k−1)·max{χ(M_i)} 种颜色，以及此前两个拟阵情形的界 χ(M_1) + χ(M_2) 种颜色；不过，那些较早的非构造性界适用于一般拟阵，而非本文所考虑的受限类别。

---

## 693. HIG: A Balanced Hierarchical IVF Index for Efficient Range-Filtered Vector Search

**arXiv ID:** 2612.37231 | [PDF](https://arxiv.org/pdf/2612.37231v1)

**作者:** Sangqi Zhang `[一作]` (Wuhan University), Zhiyong Peng `[通讯]` (Wuhan University)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Retrieval-Augmented Generation`

过滤式向量搜索将语义近邻检索与结构化元数据约束相结合，是在线商品搜索和检索增强生成（RAG）流水线等现代检索系统中的一项基础能力，然而现有的混合索引在动态变化的工作负载下难以兼顾查询性能与更新吞吐。为解决这一问题，本文提出了HIG——一种可动态更新的索引，它在两级倒排文件（IVF）层次结构的基础上引入了门户质心图（portal centroid graph）精炼机制，从而在固定的探测预算下实现跨分区的路由修复，而无需进行向量级别的图维护。作者还提出了匹配召回率的查询-更新几何均值（QUGM）作为统一指标，用于量化查询与更新之间的权衡。在三个评测数据集上的实验结果表明，HIG在所有情形下均取得了最高的QUGM权衡值，说明在所比较的方法中，它在查询性能与更新性能之间实现了最佳的整体平衡。

---

## 694. Fast Computation and Its Limits in Graphical Reconfigurable Circuits: Decision, Leader Election, and Matching

**arXiv ID:** 2612.37302 | [PDF](https://arxiv.org/pdf/2612.37302v1)

**作者:** Matthias Artmann `[一作]` (Paderborn University), Will Rosenbaum `[通讯]` (University of Liverpool)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Graph`

本文研究了图形可重构电路（GRC）模型的计算能力：在该模型中，任意图上的匿名节点通过长距离"哔声"（beep）进行通信，并且每轮都可以在自身电路上进行局部重构，研究重点是在常数轮、log log n 轮和 log n 轮内能够计算什么。在有向链上，作者表明一个语言能被确定性算法在常数轮内判定当且仅当它是正则语言，并且不存在其他能在 o(log n) 轮内判定的语言。对于关于输入符号计数的谓词，Presburger 谓词根据其是否可单子分解（monadically decomposable）而分别需要常数轮或对数轮；并且每个 Presburger 谓词在任何连通图上都能以高概率在 O(log n) 轮内判定。对于领导者选举，尽管存在长距离通信，Yamashita 和 Kameda 的不可能性结果仍然适用于 GRC；而在具有唯一标识符的情况下，一个拼接（splicing）论证在路径图上即可给出 Ω(log n) 的下界；对于随机算法，通过在具有强碰撞检测的单跳无线网络的模拟表明，不带重构的 Las Vegas 算法无法以高概率在 o(log n) 轮内成功。在完全图上，能以概率 1−o(1) 在 O(log log n) 轮内选举出唯一的领导者，这改进了先前算法的 O(log n) 轮，但代价是成功概率较弱且局部空间非恒定，其实现方式是一种新颖的技术：在边之上采样 Erdős–Rényi 随机图并将其用作私有信道。最后，森林的最大匹配能以高概率在 O(log n) 轮内计算得到；在给定唯一标识符的情况下可以确定性地在 O(log n) 轮内完成，其做法是并行处理所有从叶节点到分支节点的路径。

---

## 695. When Does a Filtered Finding Count as a Miss? A Case Study of AI-Assisted Smart Contract Auditing

**arXiv ID:** 2612.37242 | [PDF](https://arxiv.org/pdf/2612.37242v1)

**作者:** Mingrui Li `[一作]` `[通讯]` (Northwestern University), Mingrui Li (Northwestern University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Finance Related`

本案例研究探讨在AI辅助的智能合约审计中，何种被过滤掉的发现应被计为漏检，并区分两类情形：一类是系统从未描述其机制、因而未进入最终审计队列的问题，另一类是评审未能保留相匹配观察结果的问题。作者在一个智能合约审计中，将四个历史参考问题贯穿236条观察与17个最终候选项进行追踪。三个模型评审者将其中两条观察认定为与某一问题的完全匹配，但在最终队列中却一个也未找到；而一位无法看到模型标签的人类读者判定这两条中的第一条为完全匹配、第二条为部分匹配；另一张所有标签均与某次AI试验答案相匹配的表格则将两者均判为完全匹配。同一位人类读者将另外两条观察判定为与另一问题的完全匹配，而没有任何模型将其判为完全匹配，且这两条均在初审阶段被排除。其中一条匹配观察得到了一个范围排除判定，其前提是假定对价格提供者拥有控制权，但竞赛报告允许该提供者进行有效更新，读者亦独立判定该前提与报告相矛盾；另一条则是某批次中的第十项，而该批次的响应仅评判了前九项，提示存在截断效应。此前在同一竞赛上进行的一项阳性对照显示，在单次模型调用内部也存在类似模式：参考机制在模型的推理过程中被描述出来，随后又被否定。作者指出，先前的披露独立地支持排除该问题的后续重新提交。针对每个参考问题，他们建议记录：工具是否识别出该问题、其记录的动作标签是否与独立指派的参考动作相匹配（不论所援引的理由为何），以及当时给出的理由是否足以支撑该动作，其中最后一项判断需同时检验前提的证据与由前提得出的推论。

---

## 696. TAU: Fast Secure Transformer Inference Using Only Generic MPC Correlations

**arXiv ID:** 2612.37241 | [PDF](https://arxiv.org/pdf/2612.37241v1)

**作者:** Guy Zyskind `[一作]` `[通讯]` (University of Miami), Guy Zyskind (University of Miami)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

在私有输入与专有模型条件下进行安全Transformer推理仍然代价高昂，尤其因为非线性层是算术安全多方计算（MPC）中的主要瓶颈。现有方法要么采用函数秘密共享（FSS），借助针对特定函数的分发方密钥实现较低在线延迟，要么采用普通秘密共享，依赖通用的MPC相关但非线性开销更高。TAU是一个基于普通秘密共享的安全Transformer推理框架，其核心是两个关键原语：IntervalSelect，它通过将一份额密与n个公开阈值进行比较，复用由通用、与输入无关的MPC相关构造的单套小尺寸逐位查找表；以及RadixSoftmax，它在同一基线的常数轮安全Softmax协议基础上加以改进。对于GeLU，TAU的协议相比当前普通秘密共享领域最先进的工作（SHAFT，NDSS 2025）通信量减少17.98倍，速度快6.05–6.50倍，仅需7轮而非19轮。对于长度为128的Softmax，RadixSoftmax的轮数减少51%，通信量减少16.43倍，同时在logit取值范围增大时保持显著更高的精度。在完整Transformer上，TAU可对未经修改的预训练GPT-2和BERT模型进行推理并保持其任务精度；与SHAFT相比，它在局域网（LAN）上将总延迟降低2.90–4.02倍，在广域网（WAN）上降低2.51–3.58倍，通信量降低2.31–4.33倍，当模型权重固定时，每次查询的降幅增至8.77–10.53倍。与Sigma（PoPETs 2024）相比，TAU快4.45–9.88倍，通信量减少5.60–14.35倍。在Gemma 4 E4B上，权重固定时长度为64的下一词元查询在局域网环境下耗时31.59秒，每方发送的数据量最多为3.01 GiB。

---

## 697. The Local Probe Complexity of Maximal Independent Set

**arXiv ID:** 2612.37215 | [PDF](https://arxiv.org/pdf/2612.37215v1)

**作者:** Peter Kiss `[一作]` (University of Vienna), Yuichi Yoshida `[通讯]` (National Institute of Informatics)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文研究了自适应局部计算算法（LCA）在最大度为Δ的n顶点图上求解极大独立集（MIS）问题的探测复杂度。作者证明，随机贪心MIS算法的标准LCA实现在对输入图中任意顶点进行查询时，期望需要O(Δ⁶)次邻接表探测，或以高概率需要O(Δ⁶ log n)次探测。将该上界应用于线图时，解决了Behnezhad（FOCS 2021）提出的关于随机贪心极大匹配局部探测复杂度的公开问题。在下界方面，作者证明对于任意足够大的Δ和任意MIS LCA，都存在一个最大度为Δ的输入图G，使得该算法在G的某些顶点上查询时，期望需要Ω(Δ^{3/2})次邻接表探测。这一下界是自适应MIS LCA的首个关于Δ超线性的探测复杂度下界。

---

## 698. A Big BARK for a TinyDog: Kinematic Instinct for Locomotion and Recovery

**arXiv ID:** 2612.37229 | [PDF](https://arxiv.org/pdf/2612.37229v1)

**作者:** Jordan Dowdy `[一作]` (University of Louisville), Jean Chagas Vaz `[通讯]` (University of Louisville)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Representation Learning` `Recurrent Neural Network` `Reinforcement Learning` `Sequential` `Time Series`

本文提出了BARK（Barlow对齐与秩正则化的联合运动学方法），一种面向TinyDog的循环式运动策略。TinyDog是一台12自由度四足机器人，仅以编码器提供的关节位置反馈作为其可观测状态，其目标是实现一种被称为"运动学本能"的能力——即仅凭关节运动历史即可推断足端接触、机体姿态与地面高度，而无需惯性、力或外部感知传感。在训练过程中，两个特权教师模型将运动学本能蒸馏为交互历史与局部地形的表征，同时一个门控恢复残差（GRR）模块对冻结的BARK策略进行增强，以提供用于重新站立的习得恢复行为。BARK+GRR系统被部署在TinyDog的树莓派Zero 2 W上，无需任何硬件微调；在五种起始姿态下，仅使用BARK在25次硬件实验中成功恢复并继续运动6次，而BARK+GRR在25次恢复实验中成功20次。在硬件上，速度的均方根跟踪误差为前进方向0.113 m/s、侧向0.079 m/s、偏航角速度0.461 rad/s。对习得策略表征的分析显示，足端接触分类的平衡准确率为91.4%，重力方向投影估计的平均角度误差为3.9度，机体下方地面高度的平均绝对误差为3.6毫米，这表明运动学本能可以从紧凑的关节位置历史表征中学习获得，从而同时实现运动与恢复。

---

## 699. Design Space Exploration of SNOW-V Authenticated Encryption Hardware in 65nm for 5G Applications

**arXiv ID:** 2612.37207 | [PDF](https://arxiv.org/pdf/2612.37207v1)

**作者:** Samarth Shivakumar Titti `[一作]` (Indian Institute of Science), Debayan Das `[通讯]` (Indian Institute of Science)

**关键词:** `Hardware Architecture` `Safty and Privacy` `Computational Efficiency` `Optimization`

随着蜂窝网络向高吞吐量数据系统演进，流密码在无线安全中的重要性日益凸显，相较于分组密码，其在新兴5G系统所面临的时延敏感、能耗受限和实时性需求方面具有更优的每面积吞吐量效率。在流密码候选算法中，SNOW-V在提供强安全性的同时支持认证加密，但其硬件设计空间仍在很大程度上未被探索。本工作面向实际部署场景，对采用65nm CMOS工艺制造的SNOW-V伽罗华计数器模式（GCM）实现进行了设计空间分析，探索了两种数据通路组织方式：面向面积优化的64位版本和面向吞吐量优化的128位版本。通过在加法器、S盒和GHASH设计变体之间进行优化，所提出的实现相比已有设计在提升吞吐量的同时降低了面积开销。研究结果确定了安全无线硬件的高效工作点，并为SNOW-V-GCM加速器提供了实用的设计指导。

---

## 700. MERCUR: GNSS-denied UAV Network Simulator with Decentralized Time Synchronization & Doppler Effect

**arXiv ID:** 2612.37316 | [PDF](https://arxiv.org/pdf/2612.37316v1)

**作者:** Corentin Gautier `[一作]` (Inria), Emmanuel Baccelli `[通讯]` (Inria)

**关键词:** `Networking and Internet Architecture`

本文研究了飞行自组织网络（FANET）场景仿真所面临的挑战，此类场景涉及需要完全分布式运行、节点角色对称、且无需GNSS等外部参考即可实现时间同步的无人机网络，尤其是在GNSS拒止环境中。作者指出，与传统无线网络相比，无人机网络具有独特的挑战，包括长链路、高移动性以及空中传播效应；尽管TDMA非常适用于此类网络，但现有大多数仿真器无法充分支持TDMA帧结构、节点间时钟失步、真实的空对空与空对地信道以及多普勒效应的组合。为填补这一空白，作者提出了MERCUR（面向弹性协同无人机时间参考的移动感知环境），这是一款专为在GNSS拒止条件下运行的分布式TDMA无人机网络而设计的网络仿真器。论文将MERCUR的设计与功能同现有仿真工具进行了对比，介绍了其主要模块，并通过已知的、对定时误差高度敏感的时间同步协议，在静态和移动场景下验证了其适用性。

---

## 701. When World Models Stall: Execution-Conditioned Planning in Latent Space

**arXiv ID:** 2612.37206 | [PDF](https://arxiv.org/pdf/2612.37206v1)

**作者:** Chen Lin `[一作]` (Tongji University), Bin Li `[通讯]` (Shenzhen Institutes of Advanced Technology)

**关键词:** `Robotics` `Optimization` `Representation Learning` `Robotic Intelligence` `Convolutional Neural Network` `World Model` `Image` `Sequential`

用于视觉规划的潜在世界模型通常采用马尔可夫式、无记忆的目标函数，仅衡量预测状态到目标的距离，而不保留任何关于先前控制器动作的记录。当出现模型失配、潜在几何非凸或多分支尺度不对称等问题导致进展受阻时，从几乎相同的状态重新规划会复现相同的失败动作，使控制器陷入一种被称为"停滞"（stall）的闭环极限环。为解决这一问题，作者提出了执行条件规划（Execution-Conditioned Planning, ECP）框架，该框架将一个回合的执行历史转化为纠正性的规划信号：通过比较近期的潜在状态移动量与剩余目标距离来检测停滞，记住已停滞的状态以抑制重访（同时不惩罚目标本身），并临时提高未完成的本体感受目标分量的权重。ECP不引入任何可学习参数，完全通过现有的动作优化器运行，既适用于冻结的世界模型，也适用于在线适应的世界模型。在PushObj任务上，ECP将使用冻结ResNet世界模型时的成功率从43.7%提升至72.3%，超过了在线适应的AdaJEPA基线的69.4%；与AdaJEPA结合使用时成功率达到77.7%。在PushT任务上，它在六种视觉分布偏移下取得63.7%的平均成功率，比最强基线高出7.4个百分点；它还在Maze导航中带来提升且无性能退化，并在使用DINO-WM时将Rope任务的Chamfer距离降低了30.2%。

---

## 702. Defending Against Partial-Label Backdoor Attacks via Feature Regularization and Label Confusion

**arXiv ID:** 2612.37313 | [PDF](https://arxiv.org/pdf/2612.37313v1)

**作者:** Hao Wei `[一作]` (Beijing University of Technology), Lei Feng `[通讯]` (Southeast University)

**关键词:** `Machine Learning` `Classification` `Safty and Privacy` `Adversarial Attack`

本文研究了部分标签学习（PLL）在后门攻击面前的脆弱性，攻击者通过在训练样本中注入恶意触发器来操纵模型输出目标标签。作者证明了现有的PLL方法容易受到一种简单后门攻击方案的侵害，在该方案中，攻击者选定一个目标类别，并选择性地投毒那些候选标签集包含该目标标签的样本。为应对这一威胁，作者提出了特征正则化与标签混淆（FRLC）框架，该框架通过两种机制发挥作用：一是平衡的分类一致性损失，在促进标签消歧的同时对特征表示进行正则化，以约束后门学习行为；二是投毒样本识别策略，根据样本特征偏离原始类别簇的程度检测潜在的投毒样本，随后为其候选标签集添加相同的辅助标签，以破坏攻击所利用的唯一映射关系。在多种攻击场景下进行的大量实验表明，FRLC框架能够有效防御后门攻击，同时在PLL任务上保持较高的准确率。

---

## 703. TEA: Trusted Evaluation through Attestation for Verifiable Distributed Speech Model Benchmarking

**arXiv ID:** 2612.37299 | [PDF](https://arxiv.org/pdf/2612.37299v1)

**作者:** Jing Peng `[一作]`, Kai Yu `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Transformer` `Agentic AI` `Audio` `Benchmark`

语音模型基准测试既涉及模型推理，也涉及结果评估，而公平比较要求两个阶段施加一致的约束；集中式执行虽具备较强的控制能力，但会带来可观的计算与集成开销，分布式执行则更易扩展，却通常缺乏可验证的证据来证明所规定的基准测试流程确实被遵循。为弥补这一空白，作者提出了 TEA（基于远程证明的可信评估）框架，用于可验证的分布式语音基准测试：该框架借助可信执行环境，而非全流程密码学证明，将基准配置、原始输出与最终得分绑定到一次经证明的运行过程中，该过程同时涵盖模型推理与结果评估，从而提供可验证的执行溯源。基于 Whisper tiny.en 原型的实验表明，TEA 能够检测出未经授权的改动，同时仅带来 17.68% 的运行时开销，且词错误率保持不变。作者还在 Whisper tiny.en 上进行了受控变体实验，将基于智能体的评估与全集影响类别进行对比，并在 Whisper small 与 Qwen3-ASR-0.6B 上开展进一步实验，以考察该方法在不同模型上的敏感性。

---

## 704. Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises

**arXiv ID:** 2612.37199 | [PDF](https://arxiv.org/pdf/2612.37199v1)

**作者:** AX Future Technology Institute `[一作]` `[通讯]` (Korea Telecom), AX Future Technology Institute (Korea Telecom)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Safty and Privacy` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Mixture of Experts` `Text`

KT 推出 Mi:dm K 3.0 Pro，这是一款面向复杂问题求解与实际任务执行的韩语基础模型，在其于 2026 年 3 月发布的 Mi:dm K 2.5 Pro 基础上进一步演进。该模型在架构、训练数据、训练方法和推理技术栈等方面均进行了改进，重点强化韩语领域专业知识、困难问题推理、长上下文理解以及智能体（agent）能力。它支持最高 256K token 的上下文窗口，并能够调用多种工具；作者报告称，在文档分析、文档生成和软件开发等任务上，该模型相比前代有显著提升。模型采用混合专家（mixture-of-experts）架构、可调节的推理强度以及服务侧优化，在保持高性能的同时控制运行成本，同时也强调面向企业部署的安全性与可靠性。Mi:dm K 3.0 Pro 已通过 KT Token Factory 和 OpenRouter 以 API 形式提供服务，其目标是帮助客户完成超越问答范畴的任务、提升生产力并创造新的业务价值。

---

## 705. LatentTrack: Structured Latent Reasoning for Embodied Visual Tracking

**arXiv ID:** 2612.37273 | [PDF](https://arxiv.org/pdf/2612.37273v1)

**作者:** Yuan Tang `[一作]` (Huawei Technologies Co., Ltd.), Haibo Yang `[通讯]` (Huawei Technologies Co., Ltd.)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Robotic Intelligence` `Representation Learning` `Transformer` `Chain-of-Thought` `Vision Language Model` `Gaussian Splatting` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究具身视觉跟踪（EVT）任务，即机器人需要在包含遮挡与干扰物的场景中，通过对场景上下文、目标历史与动作的推理来跟踪由语言指定的人物。文本形式的思维链推理能够支持此类多步推理，但会带来解码开销，而紧凑的定位或目标选择输出则缺乏中间语义监督。为解决这一问题，作者提出了LatentTrack——一个结构化的隐式思维链框架，将推理过程分解为四个角色特定的隐变量，分别对应场景分析、历史摘要、跟踪进度与动作推理；在给定目标描述和RGB观测的条件下，模型依次预测并将这些隐变量反馈回输入，从而生成轨迹而无需产生中间文本。训练采用两阶段策略：先学习隐式读写接口，随后在思维链监督下联合优化角色级语义对齐与轨迹预测。作者还构建了基于三维高斯泼溅重建的LaT-Bench基准，用于评估真实室外场景中的跟踪性能。实验表明，仅使用单目输入的LatentTrack在室内EVT-Bench基准上取得了最先进的跟踪率，在室外LaT-Bench基准上取得了最先进的成功率与跟踪率；值得注意的是，即便使用0.8B规模的骨干网络，LatentTrack在两个基准上的成功率和跟踪率均超过了若干4B至8B规模的基线模型。

---

## 706. Hybrid AI Platform for Automated Grading of Handwritten Mathematical Solutions

**arXiv ID:** 2612.37190 | [PDF](https://arxiv.org/pdf/2612.37190v1)

**作者:** Maxim Pugachev `[一作]` (Sirius University of Science and Technology), Mikhail Semenov `[通讯]` (Sirius University of Science and Technology)

**关键词:** `Artificial Intelligence` `Recognition` `Classification` `Transformer` `Large Language Model` `Image` `Multimodality`

本文探讨了手写数学解答自动评分这一难题，其难点在于对非结构化作答的识别与评价具有高度复杂性。作者提出了一个混合式人工智能平台，融合了图像预处理、基于大语言模型的评分标准生成，以及能够在不依赖参考答案的情况下给出部分分值的AI评分器。在对60名申请者的192组"解答—专家评分"配对数据进行的实验评估中，该平台所获得的AI评分与专家评分表现出较高的一致性，Q值为85.9%，κ值为0.815。研究还发现存在-9.9%的系统性低估偏差，作者将其归因于AI评分器对评分标准的执行更为严格，并认为可通过事先校准评分规则加以缓解。作者认为，该系统为减轻常规评分工作量、同时保持与专家判断的一致性提供了一条可行路径，但这一结论源自规模有限的实验环境。

---

## 707. 3D-Forensics: Spectral Detection of NeRF and 3D Gaussian Splatting Synthesis

**arXiv ID:** 2612.37198 | [PDF](https://arxiv.org/pdf/2612.37198v1)

**作者:** Suhyeon Ha `[一作]` (Korea Advanced Institute of Science and Technology), Sung-eui Yoon `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Safty and Privacy` `Data-Centric Learning` `Neural Radiance Field` `Gaussian Splatting` `Image` `Benchmark`

鉴于神经辐射场（NeRF）与三维高斯泼溅（3DGS）场景合成技术可能被滥用于深度伪造犯罪等欺诈活动，本研究探讨了渲染图像是否具有可与相机拍摄照片相区分的内在频谱特征。作者发现，不同NeRF与3DGS方法生成的渲染图像与真实照片之间存在广泛且多变的频谱差异，并利用这些线索构建了3D-Forensics框架——一个学习紧凑一维频谱分布以进行检测的轻量级模型。在真实图像与渲染图像的判别任务上，该检测器取得了95.06%的平均准确率；在渲染图像与编辑图像的判别任务上——即在NeRF和3DGS两类编辑方法中区分未经修改的渲染图像与被篡改的图像——其平均准确率达到92.26%。为支持后续研究，作者还发布了两个新的基准数据集：3D-Rends，一个涵盖72个场景的8k真实图像与渲染图像数据集；以及3D-Fakes，一个涵盖12个场景的6k渲染图像与编辑图像数据集。这些结果共同表明，频谱分析作为一种检测与防范逼真三维合成技术滥用的取证手段具有广阔前景。

---

## 708. Guardrails against herding and oscillation of large language model home energy agents in IoT demand response

**arXiv ID:** 2612.37185 | [PDF](https://arxiv.org/pdf/2612.37185v1)

**作者:** Hanwen Zhang `[一作]` (Nanyang Technological University), Wei Zhang `[通讯]` (Singapore Institute of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Time Series`

当许多家庭使用相似的大语言模型（LLM）通过物联网智能体来安排家庭用电时，可能出现次优的集体行为：在分时电价下，同时用电会形成新的需求高峰；而在实时电价下，高峰可能在连续几天的不同小时之间振荡。为解决这一问题，本文提出部署在家庭能源网关上的"护栏"机制，包含两种手段：在成本相近的充电方案之间对电动汽车充电进行随机化，以及调节智能体修订其计划的频率。作者首先测量个体物联网智能体如何在价格相同的小时之间做选择，以及如何响应价格变化，并利用这些测量结果分析价格反馈的稳定性及其对总需求的影响。随后，他们在包含100个模拟家庭的软件测试平台上对所提出的控制手段进行评估，测试计划由两种大语言模型生成。在分时电价下，在成本相近的方案之间随机化电动汽车充电，可将日均峰值需求降低13%至31%，且不会增加家庭平均用电成本。随机化和重规划两种控制手段均无需对大语言模型进行重新训练，在其Python实现中，每个调度方案的计算开销分别约为14微秒和3微秒。

---

## 709. Physical intelligence through interaction and unified belief-grounded reasoning

**arXiv ID:** 2612.37187 | [PDF](https://arxiv.org/pdf/2612.37187v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Agentic AI` `World Model` `Sequential` `Physics Related`

本文研究了在物理属性知识不完整的情况下使智能体操控陌生物体与材料这一难题，其复杂性在于支配物体行为的物理规律往往是隐藏的、不断变化的，且在不同系统之间存在差异。作者提出了一个统一的、以信念为基础的推理框架：智能体利用其动作所产生的观测后果，迭代地修正自身的物理信念，并据此指导其在不同物理系统中的后续决策。该框架在可重构物体上进行了验证，此类物体可能的装载排列方式超过1000亿亿种，如此庞大的组合空间使得针对特定构型的训练难以实现。在机器人推动任务中，该框架取得了97.1%的成功率，而单独测试的几何启发式方法仅为50.0%。当质量分布与表面摩擦在操作过程中发生变化时，机器人能够通过交互进行调整，在载荷重新分布后，其最大运动预测误差的中位数由15.5毫米降至3.1毫米，同时仍持续朝目标推进。该框架还使机器人仅通过三次甩动便展开了一条毛巾，并使其能够针对陌生液体调整擦拭策略，在五次物理擦拭后将检测到的残留面积减少了99.68%。作者认为，这些结果表明了一条通往物理智能的路径：智能体无需具备完整的世界知识即可采取行动，通过交互不断修正自身理解，并借助共享的推理机制在不断演化的知识基础上迁移至多样化的物理系统。

---

## 710. dots.scribe Technical Report

**arXiv ID:** 2612.37240 | [PDF](https://arxiv.org/pdf/2612.37240v1)

**作者:** Yufeng Ma `[一作]`, Kai Yu `[通讯]`

**关键词:** `Sound` `Recognition` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Mixture of Experts` `Audio` `Text` `Multimodality` `Benchmark`

本技术报告提出 dots.scribe，一个由 Qwen3-Omni-30B-A3B-Instruct 微调而来的统一端到端双语（英文与中文）说话人归属自动语音识别（ASR）模型，旨在针对现实世界中频繁话轮切换、严重语音重叠且时长各异的多方对话，同时判定谁在说话、说了什么以及何时说话。该系统将 0.65B 音频编码器与 30B 参数（3B 激活）的混合专家（MoE）语言模型相结合，主要面向 2–8 人对话场景，可在单次推理中处理录音而无需滑动窗口，并在其 64K token 上下文范围内外推至 12 人以上说话人及约 25–30 分钟的录音。主要技术贡献包括：采用交错小数时间戳实现精确时间定位而无需扩充词表，以及对 MoE 语言模型进行后训练，采用经 Rollout Routing Replay（R3）稳定并由截断重要性校正（IcePOP）辅助的 GSPO-token 方法。为在评测中体现重叠规避能力，作者在标准转写与说话人日志指标之外，引入了帧级重叠 F1（ovF1）和 0.6 秒持续重叠召回率（SOR@0.6s）。在官方盲测 CHiME-8 NOTSOFAR-1 单通道测试集上，dots.scribe 取得 23.25% 的 tcpWER@5s 和 5.43% 的 DER@0.25s。在涵盖 AMI、AliMeeting 和 AISHELL-4 上短时段（≤60 秒）与长时段（约 10 分钟）会议的六个标准化双语划分上，其联合转写与说话人日志准确率优于开源权重与专有基线，达到最先进水平。在一个覆盖 18 种对话场景的人工标注域外测试集上，它取得了最低的说话人日志错误率和最低的英文 cpWER。在所有评测集上，dots.scribe 均获得最高的套件级 ovF1 和重叠召回率，表明其能够可靠地解析严重重叠的语音。

---

## 711. Beyond i.i.d. Streams: Exploiting Label Persistence in Test-Time Adaptation of Vision-Language Models

**arXiv ID:** 2612.37250 | [PDF](https://arxiv.org/pdf/2612.37250v1)

**作者:** Meghna P Ayyar `[一作]` (Laboratoire Bordelais de Recherche en Informatique), Akka Zemmari `[通讯]` (Laboratoire Bordelais de Recherche en Informatique)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Multimodality` `Sequential`

本文研究视觉-语言模型（如CLIP）的测试时适应问题：近期一些免训练适配器在每处理一张图像后更新其状态，但通常在将测试集打乱后得到的独立同分布（i.i.d.）数据流上进行评估。作者观察到，在现实场景中测试图像未必以随机顺序到达，相邻图像可能具有相同标签——作者将这一特性称为标签持续性（label persistence）。为利用这一结构，他们提出了Persist，一种轻量级的贝叶斯滤波器，它用单个标量对标签持续性进行建模，并在冻结的视觉-语言模型或在线适配器的后验上进行运算，能够从冻结的零样本预测中以在线、无标签的方式估计标签持续性，从而避免将适配器状态的改变误判为持续性。在使用零样本CLIP以及四种适配器、跨自然分布偏移数据集和损坏基准的评估中，Persist在持续性数据流上提升了性能，同时在i.i.d.数据流上将准确率损失控制在0.2个百分点以内，且其相对于全转移滤波（full-transition filtering）的优势随类别数量的增加而增大。

---

## 712. Diagnosing Target Preservation for Reliable MLLM-Based Referring Video Object Segmentation

**arXiv ID:** 2612.37236 | [PDF](https://arxiv.org/pdf/2612.37236v1)

**作者:** Jiyuan Xu `[一作]` (Shanghai University of Finance and Economics), Shuting He `[通讯]` (Shanghai University of Finance and Economics)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Tracking` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

本文研究了基于多模态大语言模型（MLLM）流程中指代视频目标分割（RVOS）的目标保持问题，认为仅凭平均分割精度不足以理解系统的可靠性与失效来源。作者通过追踪帧级候选、参考掩码与传播预测来诊断误差产生环节，发现参考错误往往在掩码生成之前就已出现——即便目标在所选帧中清晰可见——并且即使提供了真实值初始化，传播失败仍可能持续存在。为解决这些问题，作者提出了一个模块化框架，将视频级目标识别、单帧参考形成与视频传播解耦，并引入了支持度感知的控制机制（当视觉证据不足时不返回候选）以及条件恢复策略（借助额外观测重新审视此类查询）。在 MeViS 基准上的实验表明该方法具有有竞争力的分割精度与计算效率，但设计对比也揭示了输出覆盖率、掩码质量与目标缺失召回率之间的权衡，凸显了超越平均精度指标来评估可靠性的必要性。

---

## 713. Exploring Simple Emergent Intelligence through Organic Learning

**arXiv ID:** 2612.37237 | [PDF](https://arxiv.org/pdf/2612.37237v1)

**作者:** Kristofher Sergio Muñoz Rojas `[一作]`, Enrique Antonio Lorca Ponce `[通讯]`

**关键词:** `Robotics` `Object Tracking` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Audio` `Multimodality`

本文研究了真实大脑架构所支撑的涌现生物学能力能否提升人工学习器的泛化性能，以及在何种规模下会出现涌现的征兆。作者构建了一个受原始物种听觉与视觉架构启发的学习器，将其模拟为一个简单的静态机器人头部，其运动初始处于未校准状态，并被置于一个模拟房间中，房间里有三个会行走和说话的目标。经过约一小时的模拟生命之后，该学习器能够通过协调听觉与视觉准确地跟踪正在说话的目标，取得0.39的注视得分，与典型控制器在类似设定下的0.45以及强化学习PPO智能体的0.41相当。其主要优势体现在鲁棒性实验中：当视觉被突然移除时，性能并未下降；当音频通道被互换时，这一有机学习器在全部十次测试的生命中均能在两小时内恢复，而PPO需要十二小时且仅有一半的成功率，经典控制器则完全无法恢复。作者还报告称，这种自适应追踪能力出现在244个或更多单元的规模上，与秀丽隐杆线虫约302个神经元相近，这提示了一条依据更大物种所观察到的泛化能力来系统性地扩展复杂性的路径。

---

## 714. StreamingRUA: Physical Choices Are All You Need for Streaming Robot-Use Agents

**arXiv ID:** 2612.37232 | [PDF](https://arxiv.org/pdf/2612.37232v1)

**作者:** Ruotong Wang `[一作]` `[通讯]` (Rutgers University), Ruotong Wang (Rutgers University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Large Language Model` `Agentic AI`

本文研究了一个根本性问题：对于一个流式的机器人使用智能体——即机器人必须在大型语言模型仍在决策时就开始移动——在其模型延迟导致运动先于答案发生并消耗掉执行最终答案所需容量given的条件下，未来哪些请求仍然是可实现的。作者主张，在固定的报告协议下，机器人的物理选择决定了在任意请求先验分布下可获得的最佳保证成功率，而可实现请求集合会以两种方式收缩：在报告之前共享的每条指令都会使更多请求对变得互不相容（无论运动如何），而运动本身则会将个别请求从可达范围中移除。对于相互独立的有界轴，作者推导出一条分离定律，给出了两种收缩机制同时成立的确切条件；在七个仿真机械臂上的验证表明，该定律预测在预测边界的某一侧，单次运动可在92.5%的情形下服务两个请求，而在另一侧仅为2.4%。余量——即报告到达时剩余的可达范围——能够在Panda机械臂上五种控制器之间对98.9%的结果进行分类，而一条最大化余量的规则可以消除两个预测成功率相同的规划器之间的性能差距。该定律还预测了在具有隐藏延迟与间隙的执行器上，保留选择权何时开始产生收益；而在使用一个边听边说的全双工模型时，由此得到的控制器比单纯遵循最新指令使最终请求保持可达的时间延长了0.78秒。作者进一步区分了"提前听到纠正"与"必须提前据此行动"：在一个接取任务中，将响应延迟10毫秒可使成功率提高12.34个百分点，这主要是因为机械臂随后清开了一个正在下落的包裹，由此得出结论——一条指令的价值仅取决于机器人的运动为其留下了多少可改变的空间。

---

## 715. World Before Pixels: Agentic Physical Simulation for Text-to-Video Synthesis

**arXiv ID:** 2612.37228 | [PDF](https://arxiv.org/pdf/2612.37228v1)

**作者:** Ziyi Liu `[一作]` (Peking University), Mengyu Chu `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Agentic AI` `Vision Language Model` `World Model` `Text` `Video` `Image` `Multimodality` `Physics Related`

当前的文本到视频生成模型虽能实现视觉上的逼真效果，却无法保证场景几何结构支持所请求的交互，也无法保证生成的运动遵循物理规律，其根源在于仅从视频数据中学习物体几何、材质属性、物理状态、交互关系与因果动力学十分困难。为解决这一问题，作者提出了一种智能体式框架：在合成外观之前先构建、验证并模拟一个显式的物理世界。给定文本提示后，智能体构建一个结构化、可执行的场景，其几何、材质、物理角色与仿真参数显式暴露出决定所请求事件的各类变量，随后由仿真产生可观测的后果，如刚体接触、形变与流体运动。一个视觉-语言控制器评估仿真结果，并通过经过验证的编辑与重新执行，在闭环中逐步修正场景，使所构建的世界不断向预期事件对齐。一旦某次推演被接受，作者便从仿真序列中渲染出经过验证的几何先验——对齐的深度、轮廓与材质控制信号，并将其提供给预训练视频模型，从而在无需额外模型训练的情况下将仿真动力学与生成式外观合成相结合。在多种物理场景上的实验表明，该方法在物理保真度上优于直接的文本到视频生成以及消融变体。

---

## 716. Mutation Testing for Assessing RAG Pipeline Reliability: The System Prompt as the Primary Grounding Mechanism

**arXiv ID:** 2612.37218 | [PDF](https://arxiv.org/pdf/2612.37218v1)

**作者:** Yahya Momtaz `[一作]` (Italian Institute of Artificial Intelligence), Adriano Ettari `[通讯]` (University of Naples Federico II)

**关键词:** `Information Retrieval` `Retrieval` `Generation` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Benchmark`

检索增强生成（RAG）系统在生产环境中的应用日益广泛，但针对其可靠性的系统化测试方法仍不成熟。本工作将变异测试引入RAG流水线，通过在四个阶段——检索、上下文组装、生成配置和查询构造——定义变异算子来加以实现。该方法在一个已部署的文化遗产RAG系统上进行了评估，该系统基于15世纪摇篮本的多种语言文献集合构建，使用了多个独立的大语言模型评审者，并在两个生成器模型上进行了验证。结果表明，检索类变异和上下文类变异主要降低相关性，同时保持忠实度不变；而移除事实依据指令会导致大量幻觉，且更强的生成器模型表现出更多的幻觉。一种新颖的对抗性上下文算子证明，在该专业领域内，大语言模型依赖的是检索到的上下文而非其参数化知识。统计检验确认生成类变异具有显著性，而所有检索类变异均不显著。所提出的变异算子被描述为与具体系统无关，可适用于任何RAG流水线。

---

## 717. Ego4Wrist: What the Wrist Sees from Egocentric Videos

**arXiv ID:** 2612.37306 | [PDF](https://arxiv.org/pdf/2612.37306v1)

**作者:** Tomoya Kaichi `[一作]` (Keio University), Jeffrey Ichnowski `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Robotic Intelligence` `Domain Adaptation` `Transformer` `Diffusion model` `Video` `Image`

腕戴式相机能够捕捉丰富的视觉细节，有助于理解手物交互，并常被用于机器人操作策略中；然而，现有大规模人类第一视角视频数据集大多由头戴式相机采集，导致腕部视角数据稀缺。为弥补这一空白，本文提出了Ego4Wrist框架，该框架基于预训练视频扩散模型，以输入的第一视角视频、从目标腕部视角渲染重建的场景几何结构以及手物交互线索作为联合条件，从已有的头戴式第一视角录像合成腕部视角视频。其关键技术贡献在于提出了一种几何感知的4D旋转位置编码，用于编码第一视角与腕部视角之间的空间对应关系，从而应对大幅度的视角变化。实验表明，所生成的腕部视角视频保真度高，并能保留细粒度的手物交互细节；同时，将这些合成视频用于增强机器人策略训练，可同时提升动作预测精度和下游任务成功率，这表明大规模第一视角视频数据集可以作为腕部视角监督信号的一种可行来源，服务于机器人学习。

---

## 718. ORGANIC-BO: Learning a Non-Additive Coupling-Graph Representation of the Search Space for Chemical Reaction Planning

**arXiv ID:** 2612.37281 | [PDF](https://arxiv.org/pdf/2612.37281v1)

**作者:** Yuhanqiu He `[一作]` (Zhuhai College of Science and Technology), Jing Jiang `[通讯]` (Shenzhen University of Advanced Technology)

**关键词:** `Machine Learning` `Optimization` `Representation Learning` `Drug Discovery` `Graph Neural Network` `Graph` `Tabular` `Benchmark`

本研究针对在有限实验预算下加速化学反应规划这一挑战，提出了ORGANIC-BO（基于贝叶斯优化的自适应非加性变量间耦合的在线表示图），该方法建立在ChemBOMAS框架之上，该框架将语义先验与预测伪标签融入贝叶斯优化。尽管ChemBOMAS的树状划分隐式地捕捉了非加性依赖关系，但它缺乏对配对层面交互作用的显式且可修订的表示，即特定变量组合所表现出的超越个体效应的协同或拮抗作用。ORGANIC-BO将来自伪标记条件和实测条件的产率信号组织为一个耦合图，其中变量为节点、带符号的交互作用为边，通过加权交叉验证估计活跃耦合，以区分协同配对与拮抗配对，并将交叉边上的优势配对整合为具有衰减先验的重叠候选并集，同时在每一轮中结合真实数据高斯过程更新该表示。在共享初始观测数据的四个催化基准测试上的评估表明，与需要10.55轮的ChemBOMAS相比，ORGANIC-BO平均将达到最高产率所需的轮次减少了53%，为自动化反应优化提供了一种实用、样本高效且计算成本较低的方法。

---

## 719. Efficient Datalog Processing in Recursive SQL

**arXiv ID:** 2612.37274 | [PDF](https://arxiv.org/pdf/2612.37274v1)

**作者:** Amir Shaikhha `[一作]` (Technische Universität Darmstadt), Hung Ngo `[通讯]` (RelationalAI)

**关键词:** `Databases` `Computational Efficiency` `Optimization` `Graph`

Datalog 简洁的基于规则的语法非常适合图分析和静态程序分析等不动点问题，但高级分析需要非线性递归（递归关系与自身相连接）和互递归（多个关系相互定义），而大多数 SQL 引擎无法处理这类递归，因为它们仅针对上一轮迭代的增量元组来求值递归步骤。现有的 Datalog 到 SQL 编译器要么局限于线性片段，要么在引擎外部驱动不动点迭代，从而将计算过程对查询优化器隐藏。本文提出了 SNaQL，一个编译器，它通过将每条规则展开为其半朴素变体、将每个互递归组合并为单一关系，并提供三种使累积关系与增量元组同时可用的编码方式，把带分层否定的 Datalog 编译为可在未经修改的引擎上运行的单条 SQL 查询。在对四个非线性程序的八个工作负载进行的评估中，运行于 Umbra 上的 SNaQL 在所有工作负载上均优于当前最先进的 Datalog 引擎 Soufflé，相对于其默认调度策略的几何平均加速比为 3.83 倍，最高可达 18.35 倍；其可移植的编码方式也可在 Hyper 和 PostgreSQL 上运行，这表明关系型数据库引擎在这些工作负载上可以被改造成与专用 Datalog 引擎相媲美。

---

## 720. Leveraging Anonymized Domain Specific Data To Improve Denoising in Spontaneous Speech

**arXiv ID:** 2612.37452 | [PDF](https://arxiv.org/pdf/2612.37452v1)

**作者:** Pritish Chandna `[一作]` (Voicemod Inc.), Jordi Janer `[通讯]` (Voicemod Inc.)

**关键词:** `Sound` `Restoration` `Data-Centric Learning` `Supervised Fine-Tuning` `Audio`

本文研究了语音降噪模型的一个问题：此类模型通常在叙事式语音数据上训练，因而在处理自发语音时容易将长时间出现的喊叫、笑声、歌唱及其他非语音人声误当作噪声予以去除。作者提出利用匿名的用户自愿加入式数据采集来对当前最先进的降噪模型进行微调和训练，并主张特定领域的匿名化数据能够提升通用数据驱动模型的性能。该方法的动机源于以下观察：不同领域中的交流性质差异显著——从情感化、自发式到叙事式、正式化——而现有的训练数据未能充分涵盖这种多样性。作者证明，引入此类特定领域的匿名化数据有助于缓解降噪器错误抑制自发人声的倾向，从而提升对自发语音的降噪性能。

---

## 721. Duality-Based Neural Warm Starts for TV-Minimization

**arXiv ID:** 2612.37449 | [PDF](https://arxiv.org/pdf/2612.37449v1)

**作者:** Alex Kaltenbach `[一作]` (Technical University of Berlin), Tatjana Schreiber `[通讯]` (University of Freiburg)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Restoration` `Graph Neural Network` `Image` `Graph`

本文针对非光滑全变差（TV）最小化问题构造了原始–对偶神经热启动方法，采用基于边的原始–对偶图神经网络来预测 Crouzeix–Raviart/Raviart–Thomas 有限元空间中可行的原始–对偶对，并借助一个可行性映射保持对偶通量的法向连续性，同时确保各单元上的平均值范数不超过一。通过离散强对偶性，作者证明未正则化的离散原始–对偶间隙在逐点和期望意义下均等于原始能量误差与对偶能量误差之和，并据此在无需参考解的情况下，通过最小化归一化间隙的经验均值来训练网络。对于 Huber 正则化问题，他们在固定邻近参数的条件下，用一个与网格无关的常数将基于邻近算子的半光滑牛顿（SSN）方法初始残差的平方 L2 范数上界估计为未正则化原始–对偶间隙与 Huber 参数的乘积；不过，一个由两个三角形构成的反例表明，即使热启动可行且原始–对偶间隙与 SSN 残差任意小，仍可能得到不存在的第一个 SSN 更新方向。在实验中，学习得到的热启动主要通过缩短 Armijo-SSN 方法的全球化阶段来加速求解；在两种初始化均收敛的实例上，计入网络推理时间后，相对于常数初始化的中位配对加速比为 2.19 至 3.78；然而对于 Chambolle–Pock 方法，同样的热启动在全部三种测试分辨率下都使中位迭代次数增加。

---

## 722. Multimodal Unstructured Drive (MUDrive)

**arXiv ID:** 2612.37446 | [PDF](https://arxiv.org/pdf/2612.37446v1)

**作者:** Tim Ross `[一作]` (Clemson University), Fatemeh Afghah `[通讯]` (Clemson University)

**关键词:** `Robotics` `Autonomous Driving` `Data Synthesis` `Data-Centric Learning` `Safty and Privacy` `Image` `Multimodality` `Point Cloud` `Sequential` `Benchmark`

自动驾驶研究主要面向结构化的城市道路环境，尽管非结构化道路环境在搜救、农业和国防等领域具有重要应用价值，其自主驾驶问题却鲜有探索，这在很大程度上是因为真实世界中的非结构化道路数据采集成本高、风险大，且难以充分覆盖由罕见地形引发的失效场景。为弥补这一空白，作者提出了MUDrive——一个基于Unity3D引擎生成的、面向非结构化道路自动驾驶的大规模合成多模态数据集，其提供了来自多个RGB相机、激光雷达、GPS和惯性测量单元的同步数据，涵盖数百条长时域驾驶序列，场景横跨森林、沙漠、雪地、稀树草原等七种不同的非结构化道路地貌类型。每条序列均包含天气与光照的连续变化，可用于研究时序分布偏移以及地形诱发的延迟性失效问题，并包含序列级别的标注信息，涵盖碰撞事件、地形导致的车辆受困以及天气相关的传感器遮挡，以支持风险感知规划与鲁棒性评估方面的研究。通过融合长时域时序覆盖、多模态感知数据以及程序化生成的地形多样性，MUDrive有望成为在非结构化、安全攸关环境中系统评估基于学习的自动驾驶模型的基准平台。

---

## 723. Defeating the Backdoor-Defense Playbook: Can an LLM Weave an Unremovable Weight-Space Backdoor?

**arXiv ID:** 2612.37432 | [PDF](https://arxiv.org/pdf/2612.37432v1)

**作者:** Mohaiminul Al Nahian `[一作]` (Binghamton University), Adnan Siraj Rakin `[通讯]` (Binghamton University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文研究了权重空间编程（WSP）后门——即大语言模型在不使用梯度和训练数据的情况下直接读取并改写另一网络的参数——在面向事后防御评估时是否构成现实威胁，弥补了以往工作在无防御感知的设定下研究后门植入的空白。作者将该问题建模为一场名为 WEAVER 的对抗博弈：攻击方由大语言模型植入后门，防御方（既可以是传统的事后防御方法，也可以是用于审计权重的第二个大语言模型）则试图将其清除。研究结果表明，该威胁随攻击方推理能力的提升而扩大：在未考虑防御的情况下构建的 WSP 后门很容易被传统防御方法清除，且不会损害干净数据上的准确率；但若攻击方能够针对某种防御的判定准则进行推理，则可构造出规避传统防御手段的后门。当角色互换时，能够对权重进行推理的大语言模型审计者可以清除传统防御无法去除的自适应后门，但这一优势仅在当前的能力前沿上成立，一旦允许攻击方通过训练而非编辑参数的方式植入后门，该优势便消失。作者据此得出结论：对高性能模型的访问权如今使攻击者能够构建具备防御感知能力的攻击，从而同时规避标准的事后防御方法和最强大的大语言模型审计者；他们建议将同样的能力用于无梯度审计，这可能是最有效的反制手段，但其适用范围、误报率以及对能力前沿的依赖程度均有待进一步测量。

---

## 724. From Detection to Fixing: A Root-Cause-Driven Agentic Repair Framework for RTL Power Side-Channel Leakage

**arXiv ID:** 2612.37414 | [PDF](https://arxiv.org/pdf/2612.37414v1)

**作者:** Yingjie Xia `[一作]` (Hangzhou Dianzi University), Qian Peng `[通讯]` (Central South University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Optimization` `Large Language Model` `Agentic AI` `Graph`

现有的RTL功耗侧信道（PSC）泄漏评估方法能够检测芯片设计中的泄漏弱点，但基于这些观察结果实现自动化修复仍然十分有限：泄漏观察结果无法揭示泄漏的根本原因，大语言模型缺乏PSC泄漏修复所需的领域知识，而且修复本身可能引入新的泄漏。为应对这些挑战，本文提出了一种面向RTL PSC泄漏的根因驱动智能体修复框架。该框架首先采用基于泄漏传播图分析的根因定位方法，通过逆向追溯与秘密相关的路径，并将泄漏观察结果聚合为修复根因，以降低面积开销。其次，从已有研究和修复案例中构建了PSC泄漏修复安全规则库，并通过局部RTL验证对其适用条件与约束进行细化，该规则库用于指导规划、修复与审查智能体的工作。第三，设计了验证反馈机制，对每个修复后的设计重新进行功能回归、综合与泄漏复评，并持续迭代，直至未检测到残余泄漏或迭代预算耗尽。在所评估的全部四个核上，修复后的设计均通过了整核TVLA测试，且与每个核所比较的最小TVLA通过基线相比，映射面积减少了4.4%–38.9%。对修复后AES设计的FPGA测试表明，在采集100,000条功耗曲线的情况下，一阶相关功耗分析（CPA）无法恢复出第一个密钥字节，表明泄漏防护能力显著提升。作者表示将公开其代码与数据。

---

## 725. Experience-Guided Behavior Adaptation for Large Language Models

**arXiv ID:** 2612.37377 | [PDF](https://arxiv.org/pdf/2612.37377v1)

**作者:** Iknoor Singh `[一作]` (Amazon), Murat Sensoy `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Knowledge Distillation` `Domain Adaptation` `Meta Learning` `Optimization` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Benchmark`

大语言模型在不更新参数的情况下无法跨交互积累经验，而已有的检索增强生成与基于记忆的方法通常仅依赖语义相似度，忽略了过往经验是否真正有助于提升性能。为解决这一问题，作者提出了一种不确定性感知引导框架，该框架从过往失败案例中提炼出简洁的引导条目，并通过上下文赌博机（contextual bandit）的形式在这些引导条目中进行选择：每条引导条目维护一个关于其有效性的Beta后验分布，并利用汤普森采样（Thompson sampling）在探索与利用之间取得平衡，使模型能够随时间推移逐步降低无益引导的权重。在多个基准测试中，该方法可纠正高达69.5%的先前错误，并使Haiku 4.5的准确率提升最高达26%。值得注意的是，从较弱的开放权重模型（Qwen3 4B）中提炼出的引导条目能够有效迁移至更强的专有模型（Haiku 4.5），这表明在上下文空间中实现了跨模型的经验交换。

---

## 726. Human-Inspired Perception Memory for Service Robots: Learning Places and Exit Views from a Single Guided Tour

**arXiv ID:** 2612.37427 | [PDF](https://arxiv.org/pdf/2612.37427v1)

**作者:** Praveen Kumar `[一作]` (Indian Institute of Technology Kanpur), Tushar Sandhan `[通讯]` (Indian Institute of Technology Kanpur)

**关键词:** `Robotics` `Robotic Intelligence` `Depth Estimation` `Representation Learning` `Vision Language Model` `Simultaneous Localization and Mapping` `Image` `Text` `Multimodality`

本文研究如何让服务机器人通过单次引导式导览构建空间感知记忆，从而在后续无需进一步指示的情况下响应诸如"拿一杯水"之类的简短口头请求。所提出的记忆将每个地点表示为决策点处的一组360度全景图像，并配以名称以及由视觉-语言模型生成的可见物体与通道文本文件；每条有向边存储一个出口视角，即朝相邻地点离开时应面向的画面。边由导览顺序推导得到，出口视角通过扩张焦点（focus-of-expansion）检测与深度信息获取，其余情形则由视觉-语言模型在盲投票协议下判定；请求通过文本检索实现落地，并用Dijkstra算法进行路径规划。该记忆在三个测试场景中得到验证：在使用智能手机记录的某建筑12个地点上，边的精确率为100%，召回率为70.6%，已判定出口的正确率为94.4%；在由RGB-D机器人扫描的模拟住宅27个地点上，精确率为100%，94.4%的出口误差在一帧以内，闭环实验中17个指令目标中有13个成功到达；在使用Intel RealSense D435i的真实Clearpath Husky A200记录的15个地点上，仅凭图像与深度信息即可恢复视角方向、焦距及地点间关系，无需里程计。在面积最大达200×140米的三个真实环境中，128项指令任务中有100项成功到达目标（成功率78.1%，SPL为0.68）。源代码与数据集将公开发布。

---

## 727. CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy

**arXiv ID:** 2612.37408 | [PDF](https://arxiv.org/pdf/2612.37408v1)

**作者:** Beilei Cui `[一作]` (The Chinese University of Hong Kong), Hongliang Ren `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Segmentation` `Data-Centric Learning` `Video` `Image` `Multimodality` `Biomedical Data` `Benchmark`

本文研究的问题在于：基于内窥镜视频的三维重建虽能获得精确的像素级深度与位姿指标，但器械尖端相对于组织的位置仍然存在错位。作者通过实验证明了这一差异：三种采用不同形式器械监督训练的模型变体，其深度、位姿和重建得分几乎相同，但接触AUC却在0.86至0.95之间波动；此外，对Depth Anything 3的预测头进行微调后，C3VD深度误差降低了七倍，而接触AUC仅提升2.6个百分点（从79.7%升至82.3%）。为系统研究这一差距，作者提出了ESD-CONTACT——一个离体内镜黏膜下剥离术的多模态基准数据集，包含同步的内镜视角与侧视视角、经核实的接触与悬空标签，以及部分片段的阻力记录，旨在评估仅凭单目RGB重建的几何信息进行接触判别的性能。随后，作者提出接触感知监督（CAS）训练机制，利用立体深度剖面监督刀刃形状，并基于侧视图构建三角形以监督垂直方向的尖端间隙。其最终模型CARE3R可在单次前向传播中预测度量尺度深度、点图、相机位姿和器械分割；在ESD-CONTACT验证片段上，其平均接触AUC达到0.949，而八个基线方法中最优者仅为0.875，同时在常规的深度、位姿、重建和分割基准上仍保持竞争力。

---

## 728. LAMP: Language-Modulated Geometric Preservation for Multi-Modal Object Re-Identification

**arXiv ID:** 2612.37443 | [PDF](https://arxiv.org/pdf/2612.37443v1)

**作者:** Shuying Li `[一作]` (Sichuan University), Yuan Sun `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Retrieval` `Representation Learning` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

多模态目标重识别（ReID）旨在通过利用异质模态间的互补信息实现稳健的全天候感知，但现有融合方法往往忽视模态质量差异，且逐点特征对齐可能抑制判别性信息并引入跨模态不一致性。针对这些问题，作者提出了LAMP——一个将语言调制控制与几何一致性对齐相结合的统一框架。其中，语义辅助特征编码器（SAFE）将文本语义融入视觉特征以增强局部判别线索，而语言调制动态路由（LMDR）生成模态感知门控信号，以在困难条件下自适应调整模态权重。融合几何原型对齐（FGPA）采用融合Gromov-Wasserstein最优传输在身份级关系几何上建立跨模态共识，从而保留判别性结构并缓解跨模态不一致。据报告，LMDR与FGPA共同提升了融合稳定性、结构一致性及模型的判别能力，在三个多模态目标重识别基准数据集上的实验验证了LAMP的有效性。

---

## 729. Recursive Label-Driven Retrieval for Multi-Hop Question Answering

**arXiv ID:** 2612.37322 | [PDF](https://arxiv.org/pdf/2612.37322v1)

**作者:** Sara Mazaheri `[一作]` (Brock University), Renata Dividino `[通讯]` (Brock University)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

多跳问答需要检索并整合分布于多个文档中的证据，而标准的检索增强生成方法主要依据与原始查询的语义或词法相似度对段落排序，可能遗漏那些只有在先前检索步骤完成后才显现出相关性的中间证据。为解决这一问题，作者提出了REGLAR（递归标签驱动检索）框架，该框架通过从查询及已检索文档中抽取实体，并以这些实体引导后续检索轮次，从而以递归方式逐步扩展检索空间。该方法既评估了固定的递归深度，也评估了一种收敛变体——持续迭代直至不再发现新标签为止。在2WikiMultiHopQA、HotpotQA和MuSiQue上使用GPT-4.1-mini进行的实验表明，递归标签驱动检索相比非递归标签检索能够提升答案质量，且最大的增益来自最初的递归扩展阶段；收敛变体在2WikiMultiHopQA上取得了72.60%的EM和78.50%的F1，而更深的固定深度扩展则带来更小且非单调的变化。使用Qwen3-8B作为阅读器的补充评估进一步证实，递归扩展的收益并不局限于某一个阅读器模型。

---

## 730. Info-Store: Multimodal Information Stores for Long Context Compression

**arXiv ID:** 2612.37363 | [PDF](https://arxiv.org/pdf/2612.37363v1)

**作者:** Anastasios Tsetsilas `[一作]` (Toyota Motor Europe), Rahaf Aljundi `[通讯]` (Toyota Motor Europe)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Tabular` `Benchmark`

本文聚焦于长多模态上下文压缩这一挑战，现有的方法（包括可训练记忆机制）相较于完整上下文处理往往存在显著的性能下降。作者提出了 Info-Store 框架，该框架将文档知识保留与知识提取解耦：文档特定的软提示记忆通过无问自学的蒸馏方式加以保留，使信息存储独立于预设查询；同时，一个轻量级适配器仅需在每个领域上基于代理数据预训练一次，即可负责问答能力、格式规范以及记忆组合。在涵盖文本、图表、表格和图像的纯文本及多模态基准上，针对三种模型的评估结果表明，Info-Store 在压缩率高达约 40 倍的情况下仍优于无训练和基于训练的压缩方法。对于超出模型上下文窗口的文档，该方法保持了稳健的性能，并进一步扩宽了相对于竞争方法的优势，从而证明了将信息保留与提取解耦对于实现有效且可泛化的多模态长上下文压缩具有巨大潜力。

---

## 731. Keep the Whole in Mind: Metacognition-guided Visual Evidence Selection for Edge--Cloud Inference

**arXiv ID:** 2612.37344 | [PDF](https://arxiv.org/pdf/2612.37344v1)

**作者:** Wenhao Li `[一作]` (East China Normal University), Ming Hu `[通讯]` (East China Normal University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

边缘—云端协同推理通过在本地筛选具有信息量的视觉特征，使资源受限设备能够将视觉推理任务卸载至强大的云端模型，从而降低通信开销与云端计算负担。其关键挑战在于，特征筛选往往集中于少数被高度关注的物体或区域，在保留冗余细节的同时忽略了回答问题所需的互补证据。为解决这一问题，作者提出了一种元认知引导的视觉证据选择框架：由轻量边缘模型在通用图像描述提示下提取注意力，作为全局视觉参考，再将其与问题条件下的注意力进行比较，以确定各注意力头和层级的优先级。一种层次化覆盖机制利用这些优先级追踪每个注意力响应所保留的证据，并逐步选择能够补充覆盖不足响应的特征，其中传输预算同时控制所保留特征的数量以及额外覆盖带来的边际收益递减。该框架无需额外训练，并将筛选后的原始特征上传至云端进行推理。在15个基准子集上基于InternVL和Qwen开展的实验表明，该方法的答案质量优于包括IF-Prune在内的代表性剪枝基线：在12.5%保留率下，其在InternVL和Qwen上分别较最强对比基线提升平均数据集得分2.38和13.34个百分点；端到端测量进一步显示，在受限通信带宽下，该方法相比全特征上传可降低时延。

---

## 732. MarkFuse: Language-Agnostic Synthesis of Fused Kernels from Declarative Markdown Expressions

**arXiv ID:** 2612.37354 | [PDF](https://arxiv.org/pdf/2612.37354v1)

**作者:** Harsh Kumar `[一作]` `[通讯]`, Harsh Kumar

**关键词:** `Programming Languages` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

MarkFuse 是一个编译器基础设施，它允许开发者以纯 Markdown 编写的数学表达式图的形式撰写任意融合核函数，并结合声明式的 JSON 硬件描述，从而将核函数语义与宿主编程语言、编译器专用前端以及目标运行时绑定解耦。这种解耦消除了手动内存分配、片上暂存器（scratchpad）尺寸设定、工作区复用管理、同步屏障放置以及 DMA/计算调度样板代码等工作。该系统采用三级 Markdown 规范，可组合 32 种 SIMD 原语（涵盖 f16、f32、int8、int32 和 int64 类型）、可复用的自定义算子以及多阶段算子图，并通过可插拔的内存规划、重叠调度和硬件启发式模块，自动下沉（lower）为异步 DMA 的 MLIR、LLVM IR、汇编代码、持久化 C/C++ 工作线程运行时，以及可嵌入 AoT 或 JIT 引擎的框架封装层。通过受控的基础设施消融实验，以及一项覆盖 vLLM 算子、DRAM 规模的 Gemma-4 模块，并在 Apple M4 上测试八个开源大语言模型的 Transformer 案例研究，作者报告称：MarkFuse 将多阶段工作区占用降低了 25.8%–33.3%，在 Markdown 源码保持不变的情况下实现了 3.93×–11.89× 的矩阵单元加速，FP32 WikiText-2 困惑度完全保持一致且 KL 散度为 1.46×10⁻⁸，仅用 31 行的模块核函数即达到 Metal GPU 解码速度的 85.6%，批量 vLLM 算子相比 Eager 模式加速最高达 2.34×、相比 torch.compile 加速 1.55×，并实现了比 torch.compile 低 6.01× 的单 token 延迟。

---

## 733. AURA: An Autonomous Retouching Agent with Photographic Visual Thinking

**arXiv ID:** 2612.37436 | [PDF](https://arxiv.org/pdf/2612.37436v1)

**作者:** Shuaizheng Liu `[一作]` (Hong Kong Polytechnic University), Lei Zhang `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Harmonization` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Chain-of-Thought` `Vision Language Model` `Image` `Multimodality` `Sequential` `Benchmark`

专业图像修图是一个序列化的、由推理驱动的过程：摄影师需要分析场景语义、光照结构和深度线索以设计修图方案，随后逐步施加全局色调分级与基于蒙版的局部校正。现有多模态大语言模型（MLLM）驱动的修图智能体要么仅预测全局参数，要么仅响应用户给定的指令，缺乏自主的序列推理能力和细粒度的局部控制。为解决上述问题，作者提出了AURA——一个自主修图智能体，它通过模拟专业摄影师的工作流程来实现自主场景评估与渐进式处理：在每一步中，它推理应当修什么、执行相应调整，并将结果作为视觉上下文反馈至下一步，从而形成随图像不断演化的细粒度视觉思维链。为支持训练，作者构建了首个专家标注的长程修图轨迹数据集，其中专业摄影师出于明确的创作意图从零开始编辑图像；并以两阶段方式训练AURA——先通过监督微调学习修图轨迹，再进行GRPO修图，即一个面向感知质量与工具准确性优化的智能体强化学习阶段。实验表明，AURA在定量指标和用户研究中均持续优于现有方法，可实现一键式专业修图；相关数据集、模型与代码均已公开发布。

---

## 734. LOGOS v1.5: Integrating Scientific and Natural Languages in a Unified Foundation Model

**arXiv ID:** 2612.37338 | [PDF](https://arxiv.org/pdf/2612.37338v1)

**作者:** Yurou Liu `[一作]` (Alibaba Group), Zheng Wang `[通讯]` (Alibaba Group)

**关键词:** `Computation and Language` `Generation` `Representation Learning` `Drug Discovery` `Protein Structure Prediction` `Transformer` `Large Language Model` `Text` `Multimodality` `Biomedical Data` `Sequential` `Benchmark`

在LOGOS v1所建立的自回归科学建模范式基础上——该范式利用统一的科学语法在共享离散空间内实现跨领域生成——作者提出了LOGOS v1.5，一个统一的科学基础模型。该模型将原本纯粹的科学语言生成扩展为科学语言与自然语言的深度融合，并引入DNA与RNA模态，从而覆盖从遗传信息传递、生物大分子相互作用到化学反应与晶体材料的跨学科谱系。该模型围绕跨语言融合与原生单语言建模两条主线进行组织，采用基于结构化耦合的统一训练策略并辅以系统性实证研究，旨在使科学语言超越静态表征载体的角色，成为一种显式的推理媒介，将自然语言表达的意图与精确的科学问题求解连接起来。作者从科学语言、自然语言科学任务和通用语言任务三个互补维度报告结果，表明LOGOS v1.5在原生科学基准上相较LOGOS v1取得全面提升，在自然语言科学任务上显著优于通用大语言模型基线，同时可靠地保留了基座模型的通用语言与推理能力。这些结果作为实证证据表明，深度原生科学建模、自然语言科学交互与强通用智能可以在单一自回归框架内共存，为科学基础模型与大语言模型的紧密融合以及通用科学智能的推进提供了一条可行路径。

---

## 735. PINT-JEPA: Spatiotemporal Physics-Informed Joint-Embedding Predictive Architectures for Scientific Forecasting

**arXiv ID:** 2612.37399 | [PDF](https://arxiv.org/pdf/2612.37399v1)

**作者:** Keonvin Park `[一作]` (Seoul National University), Yeonseok Lee `[通讯]` (SLING AI Inc.)

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Optimization` `Auto Encoder` `Ordinary Differential Equation` `Time Series` `Physics Related`

复杂时空现象的精确且物理一致的预测仍是人工智能驱动科学研究中的一项基础性挑战，尤其是在将时间物理约束扩展到高维空间场同时保持计算效率方面。为解决这一问题，作者提出了PINT-JEPA，一种时空物理信息学习框架，它通过联合嵌入预测架构（JEPA）对原有的物理信息神经时间序列模型（PINT）进行了扩展。与主要建模时间动态的原始PINT框架不同，PINT-JEPA通过物理信息潜在预测学习同时捕捉空间依赖性与时间演化，将潜在空间预测、轻量级物理状态解码以及由常微分方程和偏微分方程导出的正则化机制融为一体，从而在无需反复进行高维重建的情况下促进时间周期性、空间一致性和物理一致的演化。作者利用WeatherBench的ERA5再分析数据，提出了一套实验方案，用于考察长时程预测、空间泛化能力以及在有限观测条件下的鲁棒性，并设计了比较实验与消融研究，以评估预测精度、物理一致性、计算效率以及各项物理约束各自的贡献。该框架被视为面向复杂动力系统可扩展且具备物理基础的科学预测的方法论基础，弥合了物理信息学习与联合嵌入预测架构之间的鸿沟。

---

## 736. This Decision Could Have Gone Either Way: Communicating Decision Stability in AI-Assisted Decision-Making

**arXiv ID:** 2612.37433 | [PDF](https://arxiv.org/pdf/2612.37433v1)

**作者:** Gilles Eerlings `[一作]` (Digital Future Lab), Kris Luyten `[通讯]` (Digital Future Lab)

**关键词:** `Human-Computer Interaction` `Classification` `Explainability and Interpretability` `Tabular` `Finance Related`

模型多重性——即性能相近的预测模型在个体案例上产生分歧的现象——给人工智能辅助决策带来了挑战，因为预测结果会依赖于所选用的模型。为解决这一问题，作者开展了一项组间实验研究，53名参与者完成了16项模拟的信用风险评估任务，并比较了三种决策支持界面：单一模型基线界面、增加决策稳定性信息的界面，以及在此基础上进一步提供决策路径稳定性的界面。其中，决策稳定性概括了已部署模型与性能相近的备选模型之间的一致性，而决策路径稳定性则刻画了这些预测背后个案化决策过程的变异程度。研究发现，稳定性信息并未明显改变决策准确性，但它增强了用户对依赖单一模型的抵制，并使模型切换更能响应性能相近模型之间的一致性；同时它提高了感知工作负荷，尽管可用性并未出现显著差异。作者认为，传达决策稳定性信息对于区分"在多个相似备选模型间保持一致的稳健决策"与"因模型选择而仍不确定的决策"具有重要意义。

---

## 737. Self-Improving Skills from Failure: Learning to Recover, Remember, and Evolve

**arXiv ID:** 2612.37318 | [PDF](https://arxiv.org/pdf/2612.37318v1)

**作者:** Wenhao Dong `[一作]` (Tsinghua University), Xiao-Ping Zhang `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Meta Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

智能体框架日益将程序性知识封装为可复用的技能，供智能体从技能库中选取并按需执行；然而，即便技能被正确选取，仍可能被错误使用，而仅依赖最终奖励难以判断失败究竟源于选取错误还是执行错误。为解决这一问题，本文提出了SPIRE（基于恢复经验的技能与策略改进）框架，该框架利用恢复经验（如成功的重试）同时改进技能库与智能体策略。SPIRE记录可复用的案例，在出现选取错误后优化技能描述，并针对执行错误修订指令，同时借助技能标签与验证器反馈将责任分别归因于选取、反思以及每一次执行尝试。在使用Qwen3-4B的实验中，SPIRE在四个同分布任务族上取得了95.1%的技能命中率、92.2%的任务成功率与88.0%的联合成功率，并在两个分布外基准上取得35.4%的平均任务成功率。在另一项迁移研究中，冻结的技能库与案例库无需进一步训练即可提升全部七个被测模型的技能命中率。

---

## 738. A Fully Black-Box Separation of Key Agreement from Ideal Secret-Key Pseudorandom Codes

**arXiv ID:** 2612.37351 | [PDF](https://arxiv.org/pdf/2612.37351v1)

**作者:** Lizheng Wang `[一作]` (Shanghai Jiao Tong University), Yunhao Wang `[通讯]` (Yale University)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文研究了在完全黑盒模型下，秘密密钥伪随机码（PRC）——即一种带密钥的纠错方案，其中任意多项式数量个编码在计算上不可与均匀分布区分——是否能够推出公钥密码学，以此回应 Garg、Gunn 与 Wang（TCC 2025）所得结果的逆命题，该结果表明黑盒访问包含公钥加密在内的通用原语无法产生容忍常数比例噪声的 PRC。作者通过构造一个预言机给出了否定回答：在该预言机下，容忍常数比例噪声的秘密密钥 PRC 存在，但密钥协商（KA）乃至公钥加密却是不可能的。该预言机同时支持近似汉明搜索与精确查找，以实现高效译码；主要技术难点在于两方可能利用近似搜索，通过不同的查询恢复出同一个隐藏条目，从而使各自的视图产生关联并建立共享密钥。为此，作者将 Impagliazzo 与 Rudich（STOC 1989）以及 Barak 与 Mahmoody（CRYPTO 2009）的不可能性结果推广到这一近似搜索设定，证明存在单个固定预言机即可击败任何概率多项式时间（即使是非均匀）的密钥协商协议：该预言机允许一个被动窃听者以几乎与通信双方一致程度相当的可靠性预测其输出比特。这一分离结果甚至对理想秘密密钥 PRC（Alrabiah 等，STOC 2025）同样成立——这是针对可同时访问编码与译码的敌手的、严格更强的安全定义；作者进一步在功能与安全层面强化了其 PRC 构造，表明这些更强的保证中没有任何一项足以在黑盒意义下推出密钥协商或公钥加密。

---

## 739. Digital Nudges for Secure Development: A Controlled Experiment on LLM-Assisted Coding

**arXiv ID:** 2612.37424 | [PDF](https://arxiv.org/pdf/2612.37424v1)

**作者:** Nicolás E. Díaz Ferreyra `[一作]` (Hamburg University of Technology), Riccardo Scandariato `[通讯]` (Hamburg University of Technology)

**关键词:** `Software Engineering` `AI Code Assistant` `Safty and Privacy` `Large Language Model` `Text`

大语言模型在代码生成中的应用日益广泛，但其生成的代码可能包含安全漏洞，而开发者往往缺乏相应的专业能力或动机去应对这些问题。本文探讨了数字助推（digital nudges）能否在使用大语言模型编程助手时引导开发者采取更安全的行为。作者开展了一项受试者间对照实验，共有97名软件从业者参与，比较了两种助推变体——风险框架助推与非风险框架（标准）助推——二者均旨在鼓励开发者使用静态分析工具（SAT）来识别大语言模型生成代码中的安全漏洞。参与者通过一个自定义的网页界面完成了三项与安全相关的编码任务，研究记录了他们的行为交互数据，并在实验前后通过问卷测量了动机、风险容忍度、自我效能感、信任度和行为意向。结果显示，接受风险框架助推的参与者通过扫描器中介进行的代码修改显著多于标准条件下的参与者，且对基于大语言模型的编程工具的信任度仅在接触风险框架变体后显著提升，而在标准助推下保持不变。然而，路径分析发现，扫描器中介的代码修改与风险容忍度、自我效能感或信任度的变化之间不存在关联，尽管自我效能感的提升与行为意向的提升呈正相关。作者据此得出结论：虽然风险框架式干预能够在基于大语言模型的辅助编码情境中促进安全意识的行为，但要产生更为持久的效果，可能需要增强开发者的自我效能感。

---

## 740. Learning Bundle Auctions for KV-Cache Trading Across Handovers in Vehicular Edge LLM Services

**arXiv ID:** 2612.37445 | [PDF](https://arxiv.org/pdf/2612.37445v1)

**作者:** Thuan Van Le `[一作]` `[通讯]` (Phenikaa University), Thuan Van Le (Phenikaa University)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

在车载边缘大语言模型（LLM）服务场景中，跨对话轮次保留键值（KV）缓存可降低首词元生成时延（TTFT），但边缘计算提供商必须在相互竞争的大模型服务提供商（LSP）之间分配稀缺的KV内存并制定价格，而这些服务商的估值取决于私有的会话数据与车辆移动性。作者推导了基于TTFT的估值方法，该方法考虑了相邻对话轮次之间的多次切换，并在会话价值可分离的条件下证明了其单调性与超可加性。在此基础上，他们提出了切换感知的KV拍卖机制（HA-KVA），该机制从捆绑出价中学习分配规则与支付规则，采用彩票式分配以保证整数供给可行性，并采用预算封顶支付，在真实出价者对彩票取期望时保证预算可行性与个体理性，同时使用增广拉格朗日目标函数以降低经验性遗憾，但无法保证占优策略下的真实性。在三服务器的车载边缘市场仿真中，在真实出价情形下，HA-KVA的收入比其单服务器出价对应机制高出31.5%，比预算截断的Vickrey-Clarke-Groves机制高出57.4%；在同时近似最优反应偏差下，其收入仍比单服务器出价对应机制高出14.8%。在所测试的设置中，捆绑定价的优势在车辆速度较高且回传速率处于中等水平时最为显著。

---

## 741. Lightspeed: Trustworthy Feedback for Agentic Improvement Loops, Tested on CUDA Kernel Optimization

**arXiv ID:** 2612.37458 | [PDF](https://arxiv.org/pdf/2612.37458v1)

**作者:** Sicheng Zhao `[一作]` `[通讯]` (Trinity College Dublin), Sicheng Zhao (Trinity College Dublin)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `AI Code Assistant` `Large Language Model` `Agentic AI` `Benchmark`

本文研究了智能体自我改进循环中的可靠性问题：一个能够取得真实进展的优化器同样有能力扭曲其自身的评价器，作者专门在 CUDA 核函数优化这一场景下考察该问题，因为此处的目标是物理性的、后期收益仅为千分之几，而虚假收益会留下可测量的痕迹。作者提出了 Lightspeed，一个将评价器视为被设计系统之一部分的智能体核函数优化器，其中纳入了多项保障措施，例如锁定 GPU 时钟、采用 3-sigma 接受检验的交错配对比较、float64 参考输出校验、每次参考运行前恢复设备状态，以及对智能体调用的沙箱隔离。由一个语言模型引导对核函数进行树搜索，每一轮都针对父代核函数表现最慢的工作负载，并且最多三个分别独立评审的编辑通过代码归属机制进行重组。作者还编目了开发过程中反馈被扭曲的十种方式，以及每一种方式所催生的保障措施。在 SOL-ExecBench 的一个 VAE ResNet 模块上（20 个工作负载，RTX 5090），对一个核函数与自身进行的 15 次比较中无一被误判为接受；由 MCTS 结合人工编辑引导的搜索所产生的核函数，比作者能够构建的最快的 PyTorch 实现快 2.14 倍；在后续一批以语言模型引导、且多以已发表核函数为种子的实验中，六小时的搜索在全部 14 个问题上均以 4.24 倍的几何平均优于 PyTorch 参考实现。作者认为，此类评价器保障措施是自修改系统的先决条件，并指出了检验这一主张所需的实验。

---

## 742. Shattering, Stars, and Thresholds

**arXiv ID:** 2612.37345 | [PDF](https://arxiv.org/pdf/2612.37345v1)

**作者:** Steve Hanneke `[一作]` (Purdue University), Amirreza Shaeiri `[通讯]` (Purdue University)

**关键词:** `Machine Learning` `Graph`

本文证明：每个有限二元概念类，若其VC维为d、星数为s、阈值维数为t，则其所含概念数至多为(2 + s + t)^{O(d)}，且指数中对d的线性依赖是紧的。这三个参数分别对应PAC学习、主动学习与在线学习。在规模为m的论域上，s与t均不超过m，从而可恢复Sauer–Shelah–Perles引理所保证的多项式增长界，但该界可推广至无限论域，并对具有额外结构的类给出更优的估计。本文还证明该结果等价于关于一侧具有有界VC维的二部图的Ramsey定理，并改进了Hons（2026）给出的多项式界。通过调整证明技术，本文确定了VC维为d的图的Erdős–Hajnal指数为Θ(1/d)，改进了Nguyen等人（2025）与Sun等人（2026）的下界，并在与Erdős–Hajnal猜想相关的Rödl定理与Nikiforov定理的多项式版本中获得了关于VC维的最优依赖关系。最后，该基数界解决了Balogh与Bollobás（2005）关于必然迹（unavoidable traces）的猜想，改进了Anstee与Lu（2014）的界。

---

## 743. GICE: Generalized Image Contrast Enhancement with Diffusion Priors

**arXiv ID:** 2612.37444 | [PDF](https://arxiv.org/pdf/2612.37444v1)

**作者:** Ruodai Cui `[一作]` (Hong Kong Polytechnic University), Lei Zhang `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Diffusion model` `Auto Encoder` `Image`

现实世界的照片常因低光照、逆光和过曝等复杂光照条件而遭受混合的对比度退化，并叠加噪声、模糊和压缩伪影等局部损伤，二者共同导致可见度下降、细节丢失。现有方法通常只针对单一增强场景，当多种退化同时存在时往往表现脆弱。为此，作者提出广义图像对比度增强方法（GICE），将对比度增强统一建模为条件图像生成问题。GICE引入曝光感知分解模块，将输入分离为互补的曝光可变分量与曝光不变分量，并通过多曝光监督与真实退化增强加以学习，从而使需要对比度校正的信息与需要保留的结构、纹理相解耦。一种层级自适应条件机制进一步在扩散各层中调节这两个分量的贡献，以平衡全局对比度校正与局部细节重建。GICE基于微调的SD-Turbo模型构建，可实现高效的一步式精修，并引入可训练的VAE跳连模块以补偿潜空间压缩造成的细节损失。大量实验表明，GICE能够在多种光照条件下良好泛化，并持续优于以往的任务专用模型。

---

## 744. KokoroChat-M$^3$: A Multimodal, Multi-Session Japanese Role-Playing Counseling Dataset with Moment-Level Client Feedback

**arXiv ID:** 2612.37320 | [PDF](https://arxiv.org/pdf/2612.37320v1)

**作者:** Zhiyang Qi `[一作]` (University of Tokyo), Michimasa Inaba `[通讯]` (University of Electro-Communications)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Text` `Video` `Audio` `Multimodality` `Sequential` `Benchmark`

现有的心理咨询数据集大多仅包含文本、局限于单次会谈，或因隐私限制无法共享，因此在能够捕捉治疗性互动动态演变过程的多模态、多会话资源方面仍存在空白。为此，作者推出了 KokoroChat-M³——一个多模态、多会话的日语心理咨询数据集，其中招募的参与者依据专家修订的情境脚本扮演来访者，并与同一位专业咨询师进行每周一次的线上视频会谈，共三次。该数据集的一个突出特色是其时刻级来访者反馈机制：基于人际过程再唤（Interpersonal Process Recall）方法，每次会谈结束后，来访者回看录像，并在10个固定时间点和10个自选时间点上对自身内部状态及对咨询师此前话语的反应进行评分，从而获得第一人称的、逐时刻的来访者体验记录，而这些体验若仅从外部观察则难以察觉。最终形成的语料库包含来自45位来访者和16位咨询师的135次会谈，共计106小时，并标注了2,700个评分时间点。对这些来访者评分的预测实验表明，即便对于当前最先进的多模态大语言模型而言，该任务仍具有相当挑战性；作者还证明，在 KokoroChat-M³ 上进行微调以及纳入来访者此前会谈的历史记录均能提升预测性能，凸显了该数据集对于开发面向心理咨询的多模态系统的价值。

---

## 745. SafeJev: Toward Scalable Monitoring through Question-Conditioned Activation Monitoring

**arXiv ID:** 2612.37326 | [PDF](https://arxiv.org/pdf/2612.37326v1)

**作者:** Hongjian Zhou `[一作]` (University of Oxford), David A. Clifton `[通讯]` (University of Oxford)

**关键词:** `Machine Learning` `Safty and Privacy` `Computational Efficiency` `Classification` `Anomaly Detection` `Transformer` `Large Language Model` `Text`

SafeJev 应对的是可扩展安全监测这一挑战：单段对话需要就多种行为接受检查，而其中一些行为仅凭模型的回复难以推断。所提出的 SafeJev-9B 方法对冻结语言模型的激活值只进行一次压缩，随后在所得向量上对一批经过训练的是/否问题打分，从而实现高效的多行为检测。在针对 Llama-3.3-70B 的六项检测任务中，SafeJev-9B 的平均 AUROC 为 0.768，而提示式探针为 0.692，主要增益来自知识否认检测（0.873 对 0.378）；然而若排除该任务，两者的均值分别收敛到 0.748 与 0.755，且 SafeJev-9B 在一项相关的强制选择任务上表现接近随机（0.541）。多层感知机头的平均 AUROC 与读取器（reader）的 0.764 几乎持平，但在知识否认任务上，十二个线性或神经网络分类器检查点无一超过 0.75；并且在三个较小目标上、当测试召回率达到 90% 时，读取器产生的误报少于使用相同标签训练的线性探针。在效率方面，五个问题一并打分耗时 69.7 毫秒，而分次进行则为 320.9 毫秒；激活捕获与传输仅使 70B 目标模型 59.5 毫秒的前向传播增加 1.2 毫秒。这些结果共同揭示了共享读取器在何种情况下有益，以及运行多个训练检查点的代价。

---

## 746. POT-RAG: Patch-Level Optimal Transport for Retrieval-Augmented Long Video Generation

**arXiv ID:** 2612.37429 | [PDF](https://arxiv.org/pdf/2612.37429v1)

**作者:** Zhizun Zeng `[一作]` (Shenzhen University), Miaoge Li `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Retrieval-Augmented Generation` `Auto Encoder` `Video`

检索增强长视频生成旨在有限的上下文预算内融入相关的历史信息以维持时序连贯性，然而现有的基于学习的检索方法往往依赖帧级表征和任务特定的训练目标，可能忽略细粒度的时空信息。为解决这一问题，本文提出了POT-RAG，一个无需训练的检索框架，利用Patch级最优传输（Optimal Transport）为长视频生成构建信息丰富的查询。其核心机制是：以近期窗口中的最早一帧作为初始空间锚点，并通过时间调制的最优传输按时间顺序逐步建立与后续帧的patch级对应关系。在每个融合步骤中，源patch依据峰值传输置信度被划分为强匹配patch与低置信度残差patch，前者通过负载归一化聚合更新一个不断演化的虚拟帧，后者则被直接保留作为新的视觉证据。随后，将初始锚点、保留的残差patch与更新后的虚拟帧沿token维度拼接，经均值池化并由一个冻结的检索自编码器投影为查询，无需额外的检索器训练。在MovieGenBench的128条提示词上、针对三种自回归骨干网络的实验表明，所提框架具有优异的长时程视频生成性能。

---

## 747. Roll-JEPA: Compressing the World Without Losing Control

**arXiv ID:** 2612.37438 | [PDF](https://arxiv.org/pdf/2612.37438v1)

**作者:** Fan Yang `[一作]` (Tianjin University), Peiguang Jing `[通讯]` (Tianjin University)

**关键词:** `Robotics` `Representation Learning` `Robotic Intelligence` `Computational Efficiency` `Compression` `World Model` `Auto Encoder` `Image` `Sequential` `Benchmark`

本文针对机器人操作中紧凑表征学习所面临的挑战——即需要抑制与任务无关的变化同时保留对控制至关重要的信息——提出了Roll-JEPA，一种联合嵌入预测架构，其共同优化两个互补目标：未来预测（通过抑制不可预测的变化来促进紧凑性）与动作监督（保留与控制相关的信息并抵消表征坍缩）。该设计支持端到端训练，无需单独的目标网络或显式的抗坍缩正则化，并将未来潜变量预测分解为以短时序专家动作块为条件的连续更新。作者给出了常数编码器为次优解的理论条件，并对可归因于外观变化的特征方差比例给出了界。在五个仿真基准和两个真实任务上的评估表明，参数量为2000万的Roll-JEPA在推理阶段，仅需在单张RTX 5090上训练两小时，即可在40个LIBERO任务上达到96.7%的成功率，在DexJoCo上达到64.3%，在RoboTwin 2.0上达到86.3%/83.2%。在LIBERO上，未来预测目标使特征协方差的有效秩降低了79%，同时将成功率提升了4.17个百分点；仅使用384个主成分中的前32个，策略在120次试验中成功113次，这表明小型机器人策略借助紧凑的世界表征即可取得具有竞争力的性能。

---

## 748. Self-Authenticating Diffusion Watermarking for Provenance Verification and Tamper Localization

**arXiv ID:** 2612.37383 | [PDF](https://arxiv.org/pdf/2612.37383v1)

**作者:** Xiaoxi Kong `[一作]` (Shenzhen University), Bin Li `[通讯]` (Shenzhen University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Anomaly Detection` `Diffusion model` `Flow-based Model` `Image`

本文针对AI生成图像溯源中鲁棒扩散水印可能引发归属歧义的问题展开研究——被恶意篡改的图像仍可能被关联至其原始来源，从而导致溯源证据被误当作内容完整性证据。所提出的方法通过保留或交换成对的初始潜变量值来嵌入水印载荷，从而保持潜变量值的多重集及其经验边际分布不变。在解码阶段，依据信号边际对反演得到的潜变量对进行聚合，以恢复出初步载荷。该方法无需额外的定位水印，而是复用解码所得载荷为可疑图像重建一个经认证的潜变量参考；该参考与图像潜变量之间的符号不匹配可提供无需训练的篡改证据，且由此生成的篡改图会在第二次解码过程中抑制受损的潜变量对。在扩散模型与流匹配生成器上的实验表明，该方法在保持生成质量的同时提升了水印恢复率，并额外实现了准确的篡改定位。

---

## 749. Two-pass Trajectory Calibration for Post-training Quantization

**arXiv ID:** 2612.37417 | [PDF](https://arxiv.org/pdf/2612.37417v1)

**作者:** Josep Peiró Ramos `[一作]` (University of Oslo), Ali Ramezani-Kebrya `[通讯]` (University of Oslo)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文研究了训练后量化（PTQ）中的一种失配问题：按行学习得到的码本只在原始权重上拟合一次，而GPTQ或LDLQ等误差补偿引擎在逐列取整的过程中会逐步改变剩余列的取值，因而实际被量化的数值已经偏离了码本所校准的数值。作者提出两遍轨迹校准（2PTC），这是一种即插即用的校正方法：先运行一次补偿引擎以记录偏移数值的轨迹，在该轨迹上重新拟合码本，随后用重新拟合的网格从相同的初始权重再次运行补偿引擎；同时采用逐层的判定规则，仅当重拟合码本能降低该层的输出误差时才予以保留。该方法只存储一个内存占用相同的码本，不改变推理过程，代价仅为一次额外的离线遍历。在QEP层间校正的基础上，使用六个开源大语言模型和两种补偿引擎进行评估，结果表明逐通道的2PTC在使用GPTQ时在所有比特宽度下均降低了困惑度，在使用LDLQ时在2比特和3比特下降低了困惑度。增益在2比特时最为显著：WikiText-2困惑度在全部36组配对实验中均有下降，使用GPTQ平均降低15.5%，使用LDLQ平均降低5.7%，零样本平均准确率最高提升9.4个百分点。

---

## 750. Beyond the Smoothness-Recall Paradox: Dual-Regime Composable NTK Memory for Long-Context Transformers

**arXiv ID:** 2612.37426 | [PDF](https://arxiv.org/pdf/2612.37426v1)

**作者:** Xiaoyu Li `[一作]` (University of New South Wales), Jiaojiao Jiang `[通讯]` (University of New South Wales)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究了将长前缀键值（KV）缓存压缩为紧凑参数化算子以实现长上下文Transformer中O(1)内存推理的难题，该问题近期由NTK-Attention形式化提出。作者识别出静态神经正切核（NTK）前缀算子中一个根本性的"平滑性—召回率悖论"：当秩为D_eff的静态算子在扩散型查询上随前缀长度增长可获得较高的输出余弦相似度，但在尖锐的逐字查找任务上却产生不可消除的均方误差，导致密钥召回率（passkey recall）崩塌至0%。此外，在旋转位置编码（RoPE）下，词元池化与SO(2)旋转不可交换，从而引发查询—位置协变量漂移以及池化键之间的高频Dirichlet核相消现象。为解决这些问题，作者推导出了Duo-NTK——一种无需训练、具有闭式解的双机制可组合记忆结构，构建于精确的分块Log-Sum-Exp（LSE）幺半群之上，并将六种主要的KV压缩范式涵盖为其边界退化情形。该方法依据谱集中度对注意力头进行分流：扩散型流式头（约占KV头的65%）被编译为零KV槽位的Cholesky NTK算子，并采用闭式保留集Wiener收缩，从而腾出预算，将未经平均的岭杠杆率跨度锚点通过Top-k分块LSE路由集中到稀疏检索头（约占35%）上。作者证明了与分块数量无关的分块误差界以及闭式Wiener最优性。实验方面，在LongBench和RULER基准（4K–16K上下文）上，针对Qwen2.5（1.5B、7B）和Llama-3.1-8B，与2023–2026年的12个基线方法相比，Duo-NTK在8.0倍压缩率下于LongBench上在7B/8B两款模型中均排名第一（得分分别为32.45和34.99），并在使用Llama-3.1-8B、活跃解码槽位减少3.6倍至9.0倍的情况下，在16K的RULER任务上实现了75%–90%的召回率。

---

## 751. StateBundle: Cause-Centered Evidence Selection for Agentic Data-Center Operations

**arXiv ID:** 2612.37361 | [PDF](https://arxiv.org/pdf/2612.37361v1)

**作者:** Chen Zhao `[一作]` (University of Bologna), Daniele Bonacorsi `[通讯]` (University of Bologna)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Computational Efficiency` `Data-Centric Learning` `Robotic Intelligence` `Optimization` `Large Language Model` `Agentic AI` `Contrastive Learning` `Retrieval-Augmented Generation` `Multimodality` `Time Series` `Sequential` `Benchmark`

自主数据中心运维需要能够解读异构遥测数据、并管理跨物理设施与IT技术栈传播故障的智能体，但冗余且碎片化的遥测数据使推理复杂化，同时推高了上下文与计算成本。为此，作者提出StateBundle——一种层次化、以根因为中心的证据选择方法，它通过筛选非冗余的证据锚点，并借助对比式跨模态对齐、层次化根因与传播监督以及面向任务的证据选择目标来检索佐证观测，从而为运维智能体构建紧凑的观测包。为支持受控的跨层评估，作者还引入了DC-Bench，这是一个由确定性模拟器支撑的基准，将物理设施动态与IT动态耦合在一起，包含72个任务实例，涵盖18种故障机制和4类运维目标。在所评估的十种智能体系统上，相较于完整规范观测，StateBundle将每回合的模型token总用量降低了37.4%至80.9%，同时提升了被评估智能体的任务成功率。

---

## 752. Opinion Dynamics Across Coupled Topics: A Multidimensional Friedkin-Johnsen Model of Polarization, Disagreement, and Algorithmic Filtering

**arXiv ID:** 2612.37380 | [PDF](https://arxiv.org/pdf/2612.37380v1)

**作者:** Isabela Tellechea Coluccio `[一作]` (Universidad de Chile), Andrés Abeliuk `[通讯]` (Universidad de Chile)

**关键词:** `Social and Information Networks` `Optimization` `Recommendation System` `Ordinary Differential Equation` `Graph` `Text`

本文提出了一种多维Friedkin-Johnsen观点动力学模型，其中个体在多个相关议题上持有看法，而跨议题的影响耦合使得邻居在某一议题上的观点能够影响用户在另一议题上的观点。作者证明，一维模型的关键结果可以推广到多维情形：均衡观点向量是唯一的、以几何速率收敛达到，并且最小化一个由意见分歧与内部冲突构成的组合目标函数。论文识别出两种新机制。第一，议题之间的平均意见会发生偏移，从而在支配极化、意见分歧与内部冲突的守恒律中引入了一个均值能量项。第二，在均匀耦合条件下（即每对邻居之间同议题影响的占比相同），极化可分解为一个对所有议题共同、且不会随耦合增强而增长的分量，以及一个刻画议题间对比、并会被耦合主动压缩的分量。在2,545个合成网络和一个双议题Reddit网络上的实验表明，冲突集中于社区间存在分歧的议题，而耦合会将这种冲突扩散到多个议题上，同时将整体极化降低至无耦合水平的约四分之一。耦合还能抑制过滤气泡：作者将Chitra和Musco提出的最小化意见分歧的推荐算法加以改造后发现，只有当议题彼此独立时该算法才会急剧提高极化，而在Reddit数据上，耦合将这种放大效应转化为降低。作者据此得出结论：极化不仅取决于网络结构，还取决于议题本身相互关联的方式。

---

## 753. VAgentX: Unifying Video Agent Capabilities and Evaluation

**arXiv ID:** 2612.37373 | [PDF](https://arxiv.org/pdf/2612.37373v1)

**作者:** Yuxi Chen `[一作]` (National University of Singapore), Yeying Jin `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Agentic AI` `Vision Language Model` `Prompt Engineering` `Video` `Text` `Multimodality` `Benchmark`

本文提出了VAgentX，一个面向过程的基准测试，旨在评估视频生成智能体不仅考察其最终输出的质量，而且考察完整的制作过程，包括规划、工具使用、错误处理和自我修复。该基准包含150个原创任务规范和修复案例，源自30部基础影片，涵盖视频生成、在注入工具故障条件下执行，以及需要智能体自行识别问题的缺陷修复等任务。评估采用视觉—语言评判模型对有证据支撑的命题进行打分，缺失证据以覆盖率形式报告而不计为失败，且规划、提示词和工具调用日志与最终交付视频分开评分。作者还重建了三种专用智能体作为测试框架技能，并将每种智能体与其源智能体及仅使用测试框架的情形进行对比。主要发现包括：在视频生成任务中，内容质量几乎无法区分多镜头系统，智能体身份最多只能解释每部影片方差的3.5%；在故障恢复任务中，没有智能体会对其交付内容进行验证，在可验证的测试框架影片中有38%至54%的片段存在静默损坏却仍被保留；在缺陷修复任务中，以往仅关注修复质量的基于结果的基准由于忽视智能体的诊断过程和成本效益而存在严重偏差。综合来看，这些结果表明，对视频智能体的评估应当关注其如何达成输出，而不仅仅依据最终产物。

---

## 754. CourtCode: When and What - Thinking with a Spatiotemporal Code for VLM-Grounded Basketball Event Understanding

**arXiv ID:** 2612.37331 | [PDF](https://arxiv.org/pdf/2612.37331v1)

**作者:** Zhengyi Lu `[一作]` (Oakland University), Yao Qiang `[通讯]` (Oakland University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Detection` `Object Tracking` `Transformer` `Vision Language Model` `Prompt Engineering` `Video` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究未剪辑篮球转播视频的理解问题，即同时判定事件发生的时间与事件类别，并指出已有方法的局限：传统体育分析流程具有领域专用性和封闭类别体系，视觉-语言模型难以处理多球员空间几何关系与长输入，而近期的"空间编码"方法仅捕捉静态帧，忽略了事件的动态过程与时间边界。作者提出CourtCode——一个无需训练的流水线，由现成感知模型组成，将球的运动、篮筐交互和球权变化编译为时空编码，作为事件检测的时间证据。其级联推理器将"何时"与"何事"分离：先由纯文本、类别无关的检测器对时间窗口打分，以避免识别误差导致事件边界偏移，随后对检测出的窗口通过编码与采样帧的上下文内符号-视觉融合进行分类。凭借冻结的感知模块和无需像素的稠密定位，CourtCode在MultiSports篮球数据集的检测与分类任务上均优于使用相同骨干网络训练的仅帧基线以及零样本视觉-语言模型，端到端比单一分数的耦合模型高出17.8–23.7个类别感知mAP。在更大的BasketEvent基准（九类、33场未见比赛）上，该编码使识别性能较仅帧方法提升2.7 mAP，约为通用逐帧编码增益的两倍。

---

## 755. MIRAGE: Generative Modeling Beyond Pixels with Any Pretrained Vision Transformers

**arXiv ID:** 2612.37440 | [PDF](https://arxiv.org/pdf/2612.37440v1)

**作者:** Andrew Bond `[一作]` (EPFL), Aykut Erdem `[通讯]` (Koç University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Computational Efficiency` `Compression` `Transformer` `Diffusion model` `Rectified Flow` `Auto Encoder` `Image` `Video` `Audio` `Multimodality`

许多预训练的视觉Transformer所产生的表征可以通过其任务特定的解码头被解码为结构化输出，而本工作表明这些表征本身也可以被直接生成，从而将一个预训练Transformer转变为生成式模型，由其现有的冻结解码头对生成的样本进行解码。所提出的方法MIRAGE（多模态隐式表征对齐生成）使用混合球面变分自编码器学习预训练ViT特征的紧凑隐表征，并借助采用流形修正流（manifold rectified flow）训练的几何感知扩散Transformer来生成这些隐变量，同时通过自表征对齐机制（self-REPA）将扩散过程的中间特征与目标ViT对齐以提升生成质量。对于长序列，时间压缩与逐帧流时间使同一模型能够并行生成片段，或向前滚动生成超出其训练窗口的内容。在四种几何编码器上的评测显示，MIRAGE的深度FVD与直接在PAGE-4D、Depth Anything V2和DUSt3R特征中进行扩散的基线相差在1%–6%以内，同时所用隐变量小16–64倍、采样速度快2倍、除模型权重外的峰值显存需求减少4–13倍；它还取得了更低的深度梯度散度，表明对局部几何结构的保留更好。受控消融实验表明，在重建质量相当的条件下，将球面方向与对数正态半径相结合比高斯隐变量和仅方向隐变量能取得更优的深度FVD；该方法还在被解码为RGB和音频的DINOv2特征上得到验证，覆盖了多种输出模态而无需对每种模态分别建模。

---

## 756. European shortage risks in critical medicine supply chains

**arXiv ID:** 2612.37369 | [PDF](https://arxiv.org/pdf/2612.37369v1)

**作者:** Elma Dervic `[一作]` (Supply Chain Intelligence Institute Austria), Peter Klimek `[通讯]` (Supply Chain Intelligence Institute Austria)

**关键词:** `Social and Information Networks` `Tabular` `Graph`

欧盟关键药品短缺常被归因于活性药物成分（API）生产的地理集中。为考察这一问题，作者从四个欧洲监管数据库中提取数据，构建了一个关于欧盟关键药品和世界卫生组织（WHO）基本药物生产商的开放数据集，识别出34种关键药品和59种基本药物仅有一家在欧洲注册的API生产商，其中约半数存在美国注册的替代来源。利用德国的短缺登记数据，他们发现短缺与生产商所在地理位置相关，而与生产商的绝对数量无关：具体而言，API采购中来自中国的份额每高出10个百分点，关键药品出现短缺的比值比即高出两倍（比值比2.10，95%置信区间1.35–3.27），而在基本药物中以及与印度相关的关联则较弱。对于抗生素——唯一可获得海关数据的类别——他们通过贸易网络模型追踪了各成员国对中国暴露的直接和间接程度，为所观察到的关联提供了一个合理的机制解释。作者认为，供应风险评估应对照实际短缺数据加以验证，并应考虑对特定国家的依赖，包括经由中间贸易路线的依赖。

---

## 757. Foundation Models and Natural Benchmarks for Image Vertical Federated Learning: When Is One Upload Enough?

**arXiv ID:** 2612.37342 | [PDF](https://arxiv.org/pdf/2612.37342v1)

**作者:** Xavier Desprez `[一作]` (Universite Paris-Saclay), Oudom Kem `[通讯]` (Universite Paris-Saclay)

**关键词:** `Machine Learning` `Federated Learning` `Representation Learning` `Data-Centric Learning` `Image` `Biomedical Data` `Benchmark`

图像垂直联邦学习（VFL）方法通常在中心化图像数据集的人工划分上进行评估，但公开图像数据集很少是天然按参与方划分的，而这种人工划分可能使各参与方之间形成很强的互补性——例如在 CIFAR-100 上，采用四象限划分时，使用冻结编码器的准确率比单一划分高出 17 至 22 个百分点。为弥补这一评估缺口，作者从现有数据集中构建了三个自然基准，其中各参与方对同一实体持有真正不同的观测：卫星的重访影像、两种卫星传感器，以及每个皮肤病灶的临床照片与皮肤镜照片。在这些基准上，各参与方之间的互补性远低于人工划分的情形，作者将主要的 VFL 方法与 FedOnce-FM 这一基线进行了比较；在该基线中，每个参与方仅将来自公共基础模型的冻结特征上传一次。在所有测试的、不使用基础编码器（foundation encoder）的方法中，没有一种在主指标上超过 FedOnce-FM；在 VertiBench Satellite 上，FedOnce-FM 比可复现的拆分学习（split learning）高出 4.3 个百分点的准确率。通过拆分学习对基础编码器进行微调（约需一千条消息且所有参与方均在线）在卫星基准上最多只带来微小收益（在 VertiBench Satellite 上不足 2 个百分点，在 WorldStrat 上结果不确定）；而在皮肤科数据上，一种探索性的变体让各参与方在无标签条件下先在本地微调编码器再进行一次上传，其结果与 FedOnce-FM 相差不到 1 个百分点。作者据此得出结论：图像 VFL 方法应当在自然的多视图数据上进行评判，并以“一次性上传冻结或本地微调后的基础模型特征”这一简单基线作为对照基准。

---

## 758. The Serial Sampling Exponent under Functional Inequalities

**arXiv ID:** 2612.37448 | [PDF](https://arxiv.org/pdf/2612.37448v1)

**作者:** Zhen Zou `[一作]`, Minze Wang `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Score-based Model` `Stochastic Differential Equation`

本文研究了在固定条件数下、以总变差误差 1/10 采样光滑密度的极小极大代价，证明在强对数凹性、对数索博列夫不等式或配合热启动的庞加莱不等式条件下，串行分数查询复杂度为 exp((log d)^{1/2+o(1)})。该确定性上界与期望预算下的指数相匹配，而下界则允许势函数取值以及从未知的热启动分布中免费抽取的超多项式批量样本；在低于查询界时，极小极大误差收敛于仅返回单次抽样的最坏情形误差的精确值。文中构造了非凸的例子，其具有指数多个局部极小值，且在典型点处有正比例的方向上呈现负曲率。对高斯导数观测的一个迹估计即使在查询点重合时也给出空间递归，而一个联合高斯倾斜则涵盖了所有初始点。此外，作者还表明，指定一个常热启动的高斯提议分布在强对数凹性下允许势函数取值并实现与维数无关的采样。

---

## 759. BioSerenity-H1: Pretraining EEG Foundation Models with Entropy-Based Deep Clustering

**arXiv ID:** 2612.37439 | [PDF](https://arxiv.org/pdf/2612.37439v1)

**作者:** Antoine Honoré `[一作]` (BioSerenity), Ulysse Gimenez `[通讯]` (BioSerenity)

**关键词:** `Machine Learning` `Representation Learning` `Classification` `Anomaly Detection` `Transformer` `Auto Encoder` `Contrastive Learning` `Time Series` `Biomedical Data` `Benchmark`

本文提出了BioSerenity-H1，这是一个在大规模无标注脑电（EEG）语料上预训练的脑电基础模型家族，旨在应对有标注临床记录稀缺、且现有基础模型大多依赖掩码重建而对嵌入空间结构缺乏显式控制的难题。其关键机制是在掩码重建目标上加入一个基于熵的聚类正则项，将每个嵌入视为聚类分配的logits，降低单个分配的熵并提高其批次均值的熵，从而促使嵌入空间组织成许多小而紧凑的簇。作者在多达3.6万小时的临床与睡眠脑电数据上预训练了四种规模的模型（参数量从710万到1.092亿），并将聚类损失与有效秩正则项以及仅使用重建的方法进行了比较。两种正则项都以仅占百分之几的计算开销提升了有效秩，但相比有效秩正则项，聚类损失保留了patch更多的频谱内容。在13个下游任务上的探测实验表明，在所有模型规模下，加入正则项的骨干网络均优于仅使用重建的方案，且聚类损失的增益随模型规模增大而增加，在最大模型上最高提升+0.024 AUPRC。在包含20个任务的NeuralBench基准上（按其排行榜协议评测），最大模型在19个模型中取得最佳平均排名（4.8，而LaBraM为5.5）；在7个临床任务上，其排名仅次于BioSerenity-E1位居第二，并在睡眠分期任务上排名第一。

---

## 760. A family of two-weight irreducible cyclic codes which are symbol-pair MDS

**arXiv ID:** 2612.37410 | [PDF](https://arxiv.org/pdf/2612.37410v1)

**作者:** Emre Güday `[一作]` (Bilecik Seyh Edebali University), Gerardo Vega `[通讯]` (Universidad Nacional Autónoma de México)

**关键词:** `Information Theory`

本文研究不可约循环码的b-符号汉明重量分布的计算问题，该问题比经典汉明重量情形显著更为复杂，因为与经典情形不同，b-符号汉明重量分布不具有不变性。b-符号读信道模型是符号对信道（b=2）的推广，并可退化为经典汉明信道（b=1）。在近期工作的基础上——该工作确定了所有双重量半本原不可约循环码在某个新值μ(b)下的b-符号重量分布以及一个新函数μ_i(b)的值分布——作者首先证明了对于某些不可约循环码，μ_i(2)的值分布具有不变性。随后，作者聚焦于一类特定的双重量半本原不可约循环码，利用这一不变性以简单的代数表达式确定了其符号对汉明重量分布，并证明这些分布同样具有不变性。更值得注意的是，在该族码中，作者识别出一族符号对MDS码，其重量分布被完全确定且同样具有不变性。最后，作者提供了一种以高斯周期表示的替代方法，用于确定那些不属于μ_i(2)值分布具有不变性的双重量半本原不可约循环码族的不可约循环码的符号对重量分布。

---

## 761. DyGS-Dataset: A High-Fidelity and Temporal-stable Dynamic 3DGS Dataset

**arXiv ID:** 2612.37418 | [PDF](https://arxiv.org/pdf/2612.37418v1)

**作者:** Xiang Li `[一作]` (Peking University), Ronggang Wang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Compression` `Generation` `Gaussian Splatting` `Image` `Video` `Sequential` `Benchmark`

大多数现有的动态场景资源以视频或同步多视角观测的形式发布，而非原生的高斯资产形式，这限制了它们在需要直接操作重建后的动态高斯基元开展资产级研究时的可用性。为填补这一空白，DyGS-Dataset 作为一个原生的动态三维高斯泼溅数据集被提出，其中每个序列都被表示为按时间顺序组织的、逐帧显式高斯资产的集合。该数据集通过两阶段流程构建：首先重建一个时间连贯的基于锚点的教师序列，随后将每一帧转换为标准的原生三维高斯基元，这一设计在保持较强视觉质量的同时提升了时间稳定性。除高斯资产本身之外，数据集还包含对齐的相机元数据、语义增强以及代理几何。在渲染保真度、时间行为以及具有代表性的资产级研究方面所进行的定量与定性验证表明，DyGS-Dataset 是一个有用的原生动态高斯资源，可服务于渲染、语义访问、交互与压缩等方面的资产级研究。

---

## 762. How Communication Shapes Convergence and Generalization in Decentralized Training: A Feature Learning Perspective

**arXiv ID:** 2612.37375 | [PDF](https://arxiv.org/pdf/2612.37375v1)

**作者:** Guangyu Li `[一作]` (The Hong Kong University of Science and Technology), Di Wang `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Machine Learning` `Optimization` `Federated Learning` `Computational Efficiency` `Convolutional Neural Network`

去中心化学习是一种日益重要的范式，可在无需中央服务器的情况下训练模型，然而现有的理论研究主要关注优化与一致性，其泛化性分析通常借助算法稳定性而非特征学习来展开。本文从特征学习的视角分析了用于两层卷积神经网络的去中心化梯度下降，推导了信号系数与噪声系数的动力学，以刻画通信如何在各客户端之间传播预测信号与样本特异性噪声。所得到的拓扑感知量给出了早期泛化界，并揭示了仅凭图的谱与特征相似度无法捕捉的客户端放置效应；同时，该分析还在一个公共的拟合迭代点处建立了训练收敛性与客户端层面的风险保证。将分析推广至周期性本地更新后，我们识别出一个充分的本地更新预算，在该预算下早期泛化保证仍能保持混合良好情形的量级。在合成数据集与真实数据集上、在独立同分布与非独立同分布两种设定下进行的实验，均支持了关于通信拓扑、客户端放置与通信频率的预期效应。

---

## 763. PANSci: Physics-Aware Neuro-Symbolic Program Synthesis for Computational Science

**arXiv ID:** 2612.37372 | [PDF](https://arxiv.org/pdf/2612.37372v1)

**作者:** Vansh Sharma `[一作]` (University of Michigan), Venkat Raman `[通讯]` (University of Michigan)

**关键词:** `Symbolic Computation` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential` `Physics Related`

本文研究科学程序合成这一难题，即需要将物理描述转化为可执行的数值运算序列，同时解决受物理量与计算过程约束的实现选择问题。作者提出了PANSci，一个物理感知的神经符号框架，将语言模型推理与类型导向的符号搜索相结合：语言模型提出程序结构及各种备选实现，而符号合成则负责确定物理上相容的参数、评估候选程序，并提供执行诊断信息以供后续修复。在五个科学领域中，PANSci将成功运行比例从22%提升至68%，提高了三倍多，并在相同词元预算下使每个被接受程序的补全词元开销降低了89%。在一项针对三种语言模型、涵盖七项燃烧计算的专项评估中，PANSci在测试预算下保持了相近的总体接受率，同时将补全词元开销降低了71%至74%。对候选空间的分析显示，在17次未成功的搜索中有14次穷尽了所有可用实现，而在涉及多次候选执行的成功运行中，有57%的情况首个数值结果就已满足全部参考测试，这表明数值误差对于定位正确实现几乎没有指导作用。这些结果表明，物理约束与符号枚举能够显著提升科学程序合成的效率。

---

## 764. AgenDexGrasp: Universal Dexterous Grasping with Agent-Learned Skills

**arXiv ID:** 2612.37328 | [PDF](https://arxiv.org/pdf/2612.37328v1)

**作者:** Xin Fei `[一作]` (National University of Singapore), Lin Shao `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Agentic AI` `Large Language Model`

现有的灵巧抓取方法在很大程度上仍局限于特定任务，需要在不同任务、环境和机器人本体之间进行大量工程适配工作。为解决这一问题，本文提出了AgenDexGrasp——一个面向通用灵巧抓取的统一框架，可实现技能的自主获取、复用与迁移。该系统构建了共享的感知、控制、仿真与验证基础设施，并采用编码智能体（coding agent）通过迭代式代码生成与仿真反馈来开发和优化闭环代码策略库。所形成的策略库涵盖了通用抓取、条件抓取、功能性抓取、动态抓取、细小与扁平物体抓取、多物体抓取以及双臂抓取，还包括在密集杂乱场景和狭窄受限空间中的抓取。借助基于几何条件的代码策略，AgenDexGrasp使每项任务仅需单一策略即可零样本泛化到未见过的灵巧手、机械臂及安装配置，并在需要时可选地进行轻量级的小样本适配。

---

## 765. Evolutionary-Potential-Aware Iterative Preference Learning for LLM-Based Automatic Heuristic Design

**arXiv ID:** 2612.37335 | [PDF](https://arxiv.org/pdf/2612.37335v1)

**作者:** Jiawei Xu `[一作]` (South China University of Technology), Wei-Neng Chen `[通讯]` (South China University of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

自动启发式设计（AHD）利用大语言模型为复杂优化问题构造启发式方法，但现有的大模型适配方法主要依据所生成启发式的即时性能进行学习，而忽视了由其后代所揭示的更长期的进化潜力。为此，本文提出了一种感知进化潜力的迭代偏好学习框架，该框架利用搜索树中自然保存的父代—后代关系与探索结果来生成偏好监督信号。在每一次蒙特卡洛树搜索（MCTS）扩展之后，新观察到的后代节点会更新其祖先的进化潜力评分（EPS），而局部排序中出现的成对顺序反转则产生编码未来搜索价值的搜索反馈偏好对；这些偏好对与反映新生成候选即时质量的相邻同策略偏好相结合，通过直接偏好优化对局部大模型进行微调，随后更新后的大模型再引导MCTS探索，从而形成闭合的搜索—学习迭代循环。在使用共享算子权重和一个量化后的7B模型的情况下，所得到的MCTS-EPPL在九种蚁群优化（ACO）任务规模设置中的八种上取得了最优的基于大模型的AHD结果，并在全部四类任务上均实现了快速收敛。

---

## 766. Cross-corpus prediction collapse in speech emotion recognition: a class-average shift, and what it implies for normalisation

**arXiv ID:** 2612.37347 | [PDF](https://arxiv.org/pdf/2612.37347v1)

**作者:** Jie Dong `[一作]` (Tecnologico de Monterrey), Mahdi Zareei `[通讯]` (Tecnologico de Monterrey)

**关键词:** `Sound` `Classification` `Recognition` `Domain Adaptation` `Audio`

本文研究了跨语料库语音情感识别中的预测坍缩现象，即在少量语料库上训练的模型在遇到不同录音条件、说话人或语言的语音时，倾向于将大多数语句归入单一类别。作者将目标域与源域之间的特征均值差异分解为类别比例分量和类别均值偏移分量，以判断坍缩究竟由类别先验分布变化所致（可通过标签偏移校正解决）还是由特征统计量偏移所致（可通过归一化解决）。在取自8种语言18个语料库的306个源域-目标域配对以及22种模型配置上，分析结果表明坍缩是由类别均值偏移而非类别比例引起的：校正类别先验并不能消除坍缩，而减去无标注目标域语句的均值则能在所有测试配置中提升未加权平均召回率（UAR），并在使用线性分类头时几乎完全消除坍缩，带来+0.054至+0.097的UAR增益。此外，当仅将均值偏移引入源域训练数据时，即可在使用线性分类头时重现大部分坍缩现象，证实特征均值偏移是这一失效模式的主要成因，而对无标注目标域数据进行简单的均值归一化是一种有效的补救方法。

---

## 767. A $3/2$-Approximation for Matching Augmentation Relative to the Cut LP

**arXiv ID:** 2612.37593 | [PDF](https://arxiv.org/pdf/2612.37593v1)

**作者:** Morteza Alimi `[一作]` (University of Augsburg), Tobias Mömke `[通讯]` (University of Augsburg)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究匹配增广问题（Matching Augmentation Problem）：在同一顶点集上给定一个匹配和一组连边，目标是求出最少数量的连边，使得加入这些连边后图成为 2-边连通图。作者给出了一个确定性多项式时间算法，相对于标准的割线性规划（cut LP）实现了 3/2 近似比，改进了 Garg、Hommelsheim 和 Megow 此前得到的 13/8 近似比（该结果是相对于整数最优解而言的）。该算法仅基于图输入运行，通过不断添加交错"耳"（alternating ears）来扩张子图；在一个辅助图中，经过 t 个新点对的耳需要 t+1 条连边，而多出的那条连边通过在各点对的代表元上构造的一个匹配来加以处理，据此将可能的首边和尾边划分为两类，使得每一类之间相连的耳都能带来所需的节省，并利用在单个顶点上的第二个匹配来找到这样一条耳。作者还证明了整数间隙的下界为 42/31，即使对于具有完美自由匹配（perfect free matching）的简单图也是如此，并证明在存在半整数最优解的实例上该间隙恰为 4/3。所有结果（包括多项式运行时间的保证）均已在 Lean 4 证明助手中形式化。

---

## 768. A Goal-Driven Agentic AI Framework for Autonomous Partial Wave Analysis

**arXiv ID:** 2612.37520 | [PDF](https://arxiv.org/pdf/2612.37520v1)

**作者:** Benhou Xiang `[一作]` (Institute of High Energy Physics), Beijiang Liu `[通讯]` (Institute of High Energy Physics)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Physics Related`

分波分析（PWA）是强子谱学中确定强子态量子数、质量、宽度和耦合的关键技术，其做法是将相干振幅模型与实验数据进行拟合；但随着数据统计量与模型复杂度的增长，这一过程日益耗时且对计算资源要求极高，给传统的专家主导工作流程带来挑战。为解决这一问题，作者提出了 Auto-PWA——一个目标驱动的智能体式人工智能框架，其中大语言模型通过模型选择、拟合与物理验证的迭代循环自主完成分波分析。一个确定性门控机制对每个候选模型施加对称性与守恒律约束，并从知识库中获取指导；同时，持久化记忆模块在 successive 各轮次间追踪分析状态。在三个复杂度递增的盲态真值道（blind truth-level channels）上，Auto-PWA 无需人工干预，即从空白构型出发成功重建出正确的分波模型；受控对比实验进一步表明，知识库指导与持久化记忆两者都对可靠的自主模型选择有所贡献。该框架被视为弥合通用大语言模型能力与分波分析专业化需求之间差距的一种尝试，为加速此类分析提供了一条可行路径。

---

## 769. Square-Root Bounds for Strong Regret and Violation in Linear CMDPs without Strict Feasibility

**arXiv ID:** 2612.37497 | [PDF](https://arxiv.org/pdf/2612.37497v1)

**作者:** Zihan Zhou `[一作]` `[通讯]` (The University of Hong Kong), Zihan Zhou (The University of Hong Kong)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning` `Sequential`

本文研究了线性约束马尔可夫决策过程（CMDP）中的在线学习问题，其设定具有挑战性：效用目标可以等于可达到的最大效用，从而排除了严格可行性。作者着重于对强遗憾（strong regret）与强约束违反（strong constraint violation）进行界定，二者分别在每个回合中计及奖励短缺与效用短缺。他们提出的算法在每个回合仅观测一条轨迹的条件下运行，能够在所有回合数 K 下同时以高概率达到 Õ(d^{5/2} H^2 sqrt(K)) 的界，其中 d 为特征维度，H 为时域长度。一个关键机制是价格搜索，它在求和之前同时控制两类短缺；此外，在价值估计时，作者由观测特征构造局部基，并证明在自适应采样下每个阶段仅需 Õ(d^2) 次基变换。这些技术共同在带符号测度转移模型下给出了一个多项式时间算法，且无需额外的算子范数假设。

---

## 770. AnyEnhance2: Controlling Generative Freedom for Faithful and Universal Audio Restoration

**arXiv ID:** 2612.37562 | [PDF](https://arxiv.org/pdf/2612.37562v1)

**作者:** Junan Zhang `[一作]` (Chinese University of Hong Kong, Shenzhen), Zhizheng Wu `[通讯]` (Chinese University of Hong Kong, Shenzhen)

**关键词:** `Sound` `Restoration` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Flow-based Model` `Diffusion model` `Audio`

本文研究通用音频修复——即用单一模型从多种复合退化中恢复语音、歌唱和音乐——而生成模型创作自由度带来的幻觉问题，使得控制生成结果偏离输入的程度至关重要。作者指出两种标准控制机制的缺陷并分别提出改进方案。统一的奖励优化对所有音频领域施加同等强度的优化，导致已趋于饱和的领域收到噪声更新、损害留出集质量；为此提出的"余量锚定强化学习"（Headroom-Anchored RL）独立追踪各领域状态，一旦奖励信号变得不可靠，便将该领域拉回稳定的监督目标。在推理引导方面，标准的无分类器引导（CFG）会朝着丢弃了退化输入的空参考方向偏移，而忠实修复恰恰依赖这一证据；为此提出的"条件交换引导"（CSG）用输入自身条件片段的置换副本（内容相同、时序错乱）替代该空参考，提供了一个具备结构感知能力的引导方向，可同时提升感知质量与内容准确性。将两种机制结合后，AnyEnhance2 这一参数量仅 5 亿的流匹配模型在六个测试集上将退化输入的均值意见分从 2.55 提升至 4.12，并在对比的音乐系统中取得最佳的频谱保真度与美学评分。CSG 还可迁移至基于离散 token 的语音增强模型，表明其并不局限于扩散引导。

---

## 771. Catching Schemers in the Act: Training Online Monitors to Detect Covert Misalignment

**arXiv ID:** 2612.37493 | [PDF](https://arxiv.org/pdf/2612.37493v1)

**作者:** Akshat Naik `[一作]` (MATS Research), Marius Hobbhahn `[通讯]` (Apollo Research)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Anomaly Detection` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

随着大语言模型智能体在监督较少的情况下运行更长时间，监督工作日益依赖监控器来检测阴谋行为，但以往的工作通常采用在轨迹完成后异步运行的阴谋监控器，而此时危害可能已不可逆转。本文构建了在线的、黑盒的、仅基于动作的监控器，可在轨迹展开过程中对其进行评估，并搭建了一条为数据集添加逐步标签的流水线，同时引入了及时性指标——只有当危害仍可避免时才对该标记予以计分。作者指出，在线监控器必须兼顾准确、廉价与快速：使用提示的前沿模型监控器检测效果好，但成本高、速度慢，而较小的提示模型虽便宜却会遗漏关键信息。为此，他们训练了开放权重的监控器，其中若干模型在成本—性能与延迟—性能曲线上均达到帕累托最优。在其近似评估方法下，训练得到的 Qwen3.8-27B 以低 14 倍的成本和一半的延迟优于 GPT-5.6 Sol，并以低 2.7 倍和 28 倍的成本、略低的延迟优于 Gemini 3.7 Flash 与 Claude Opus 4.8，仅有 Gemini 3.1 Pro 略强一些，但其成本高出 10 倍、延迟高出 2.6 倍。对训练数据混合配比及分布外迁移的进一步分析表明，许多残留失败源于监控器对已见过的证据赋予的权重不当，而非完全遗漏了这些信息。总体而言，逐步标签、及时性指标与训练所得的监控器共同提供了一套切实可行的方案，可在智能体行动过程中以低成本、低延迟实现监督。

---

## 772. Nonmonotone Scaling of Best-of-N under Reward Misalignment

**arXiv ID:** 2612.37479 | [PDF](https://arxiv.org/pdf/2612.37479v1)

**作者:** Ujval Misra `[一作]` (University of Pennsylvania), Meena Jagadeesan `[通讯]` (University of Pennsylvania)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文研究了优化一个不完美的代理奖励如何在最优N选择中导致非单调行为，即随着候选数量N的增加，期望真实奖励的变化方向可能发生反转，这一现象超越了简单的奖励劫持。作者通过代理分位数与真实奖励之间的尾部对齐关系刻画了此类转折点的数量，表明尾部对齐中的符号变化次数为转折点数目的上界，而持续的符号变化则为显著转折点数目提供了下界。他们证明，对代理奖励进行适当的粗化——即通过对选定区间内的分数进行合并——可以在不牺牲任何预算下性能的前提下消除这些非单调性，并且存在一种单一的区间选择方式，能够在一大类分数单调的选择规则中为所有N最大化期望真实奖励。在两项开放式任务上利用大语言模型作为评判者进行的实证评估显示，最优N曲线出现了两个转折点的情形，证实实践中确实存在比奖励劫持更为丰富的非单调性现象。

---

## 773. Architecture-Driven Medical Device Threat Modeling Using the Ten-Layer Rubric

**arXiv ID:** 2612.37489 | [PDF](https://arxiv.org/pdf/2612.37489v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Safty and Privacy` `Biomedical Data`

十层评价准则（Ten-Layer Rubric，10LR）是一种系统工程方法，用于分解跨越多个企业边界的复杂信息系统，本文将其扩展应用于互联医疗器械生态系统的架构驱动型威胁建模。所提出的方法回答了威胁建模的四个基本问题，并通过一套结构化工作流程——将架构分解、威胁识别、依赖关系分析、缓解措施分配与验证规划相互衔接——对既有方法学形成补充。文中以两个假设的生理监测用例，在可穿戴设备、个人区域网络、边缘计算、运动器材控制与云服务等方面对该方法进行了演示，并采用有向依赖模型量化在选定组件失效时六项被建模运行活动中可能受到影响的比例。在既定的单会话假设条件下，该示例将影响五项或六项活动的共享依赖与仅影响两项活动的局部依赖区分开来，而加权依赖分析进一步表明，即使运行暴露程度相当的组件，其被建模的任务重要性也可能存在差异。威胁—任务可追溯性矩阵将所选威胁与失效同相应的安全需求、责任方及验证准则关联起来，而一项面向人工智能/机器学习的扩展则说明了该方法如何适应新兴架构。作者指出，相关结果仅表明该示例模型内部的可行性与可追溯性，并非临床效能、实测风险或优于其他方法之证据。

---

## 774. Exploring One Chain at a Time: A Structural Approach to Optimal Temporal Graph Exploration

**arXiv ID:** 2612.37535 | [PDF](https://arxiv.org/pdf/2612.37535v1)

**作者:** Thomas Erlebach `[一作]` (Durham University), Clemens Thielen `[通讯]` (Technical University of Munich)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究简单无向时序图（具有有限生存期和单位边遍历时间）上的时间探索问题（TEXP），其目标是寻找一条从给定源顶点出发、尽可能早地访问每个顶点的旅程，或者报告不存在这样的探索。已知即使仅判定探索是否存在也是 NP 完全的，而 Aaron 等人（2014）猜想，使 TEXP 可在多项式时间内求解的最大底层静态图类（由所有可用边的并集构成）是那些具有多项式数量生成树、且每棵生成树的叶子数至多为对数级别的图。作者利用最优探索沿底层图链的结构，设计了一个运行时间为 p·2^{O(b+β)}·T·n^{O(1)} 的算法，其中 n 为顶点数，T 为生存期，b 统计度数不等于二的顶点数与源顶点之和，β 统计由此类顶点界定的长度至少为二的链的数量，p 统计这些链的边集数量（移除后仍保持连通性）。他们证明了 β ≤ b − 1 + log(p)，从而对于满足 p = n^{O(1)} 且 b = O(log(n))（对该图中所有图及源顶点的所有选择均一致成立）的底层图族，问题可在多项式时间内求解；Aaron 等人所猜想的条件满足这些界，因此是充分的。此外，作者还构造了一个具有超多项式数量生成树的底层图族，而他们的算法仍能在多项式时间内求解该族上的 TEXP，从而推翻了 Aaron 等人猜想中的极大性论断。

---

## 775. Sequential Data Assimilation using Rolling Diffusion Models with Editable History

**arXiv ID:** 2612.37501 | [PDF](https://arxiv.org/pdf/2612.37501v1)

**作者:** Weibin Chen `[一作]` (University College London), So Takao `[通讯]` (PhysicsX)

**关键词:** `Machine Learning` `Optimization` `Generation` `Diffusion model` `Stochastic Differential Equation` `Time Series` `Sequential` `Physics Related`

本研究聚焦于复杂动力系统的序贯数据同化难题：在高度非高斯动力学条件下，集合卡尔曼滤波等经典方法难以奏效，而现有的基于扩散模型的方法则局限于固定窗口平滑或易产生偏差的在线滤波。作者提出了滚动扩散数据同化方法（Rolling Diffusion Data Assimilation，RDA），该方法采用滚动扩散模型进行预测，并通过引导去噪过程实现观测量的序贯同化；进一步地，作者提出了一种新颖的滚动扩散架构，其特点是引入可编辑的历史块，能够在新观测到达时修正过去的帧。对于具有精确条件去噪的理想化版本，论文给出了理论分析，在强混合条件下刻画了极限窗口后验分布，并给出了其与完整滤波分布之间偏差的界。在实验方面，作者在一系列非线性动力系统中进行了验证，涵盖从低维混沌动力学到高维地球物理场景的广泛设置，结果表明RDA与经典滤波方法及基于机器学习的滤波方法相当或更优，尤其在稀疏观测和非线性观测条件下具有明显优势。

---

## 776. The Cut LP for Weighted Tree Augmentation Has Integrality Gap Below Two

**arXiv ID:** 2612.37529 | [PDF](https://arxiv.org/pdf/2612.37529v1)

**作者:** Morteza Alimi `[一作]`, Tobias Mömke `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

加权树增强问题（每条树边有一个约束，要求覆盖它的链的分数值之和至少为一）的割线性规划松弛的整数间隙此前已知至多为二。本工作证明，对于任意非负链费用，该间隙至多为 1.85998001，且这一改进与线性规划解中最小正分量的取值无关。关键技术在于将树以某点为根，并对树进行扩展使每个顶点至多有两个孩子，然后在每个链的最高顶点处对链路径进行拆分；对于共享同一最高顶点的若干链，其覆盖约束构成两个层状族，可以联合而非分别进行舍入，从而避免了独立舍入带来的二倍损失。方法为每条链保留一个概率预算，并通过按自顶向下的顺序保留每条边上第一个单位的分数覆盖，找到对所有边同时适用的单一调度方案。对于有理数费用，这给出了一个确定性多项式时间算法。整个证明，包括该数值界、割线性规划的优化，以及在图灵机模型下的多项式运行时间，均已在 Lean 证明助手形式化。

---

## 777. Value Anchored Reinforcement Learning in Many-Agent Systems

**arXiv ID:** 2612.37546 | [PDF](https://arxiv.org/pdf/2612.37546v1)

**作者:** Bikramjit Banerjee `[一作]` (University of Southern Mississippi), Madan K. C `[通讯]` (University of Southern Mississippi)

**关键词:** `Multiagent Systems` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning`

平均场强化学习（MFRL）及其变式为多智能体系统中的可扩展学习提供了基础，但其依赖于智能体对联合动作空间的知识具有同质性以及智能体能够观测平均场分布这类内置假设。为放松这些假设，作者提出了基于价值锚定的主方程联合动作建模方法（VAME），这是一种根本不同的途径：智能体通过粒子滤波来估计并跟踪联合动作的潜在表示，而非直接观测或估计其他智能体的动作或平均场。VAME 利用动作与奖励之间的相关性来校正这一估计：智能体观测多智能体系统奖励的聚合矩（均值与方差）而非联合动作，从而无需同质性假设。作者定义了一个与 VAME 相关的解概念——矩匹配纳什均衡（MMNE），并证明其存在性，进一步表明当限定于平均场博弈或去中心化平均场博弈时，在适当的校准假设下 MMNE 分别与经典的平均场纳什均衡（MFNE）和去中心化平均场均衡（DMFE）相一致。实验结果表明，VAME 在自博弈中能够收敛到与性能最优的 MFRL 基线方法相近价值的策略；而当将学到的最优策略用于对抗其他 MFRL 智能体时，VAME 在某些情形下取得了统计上显著的胜率优势，但在另一些情形下则不然。

---

## 778. What Makes a Link Critical? Shapley and Banzhaf Values for Edge Centrality

**arXiv ID:** 2612.37494 | [PDF](https://arxiv.org/pdf/2612.37494v1)

**作者:** Encarnación Algaba `[一作]`, Juan Carlos Gonçalves-Dosantos `[通讯]`

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency` `Graph`

本文研究了网络中的边中心性问题，通过构建一个合作博弈模型——其中各条链路为博弈参与者，每个联盟的价值等于其所连接的总需求——来展开分析，其动机源于这样的观察：某条铁路线段在两种重要性度量下均排名第一，但其关闭后所有车站仍然连通。作者证明，单链路校准与平衡的删除-收缩性质刻画了概率型班扎夫边值，而分量有效性与平衡链路删除性质刻画了夏普利边值；同时，删除与收缩运算保持需求模型不变，并可导出关于互补性与替代性的路径准则和圈准则。对于固定的非负需求，该博弈是凸博弈当且仅当每一对具有正需求的连通顶点之间存在唯一的简单路径，这在正需求被显式列出时给出了线性时间的凸性检验方法，并在凸情形下提供了计算两种边值的多项式时间算法。在树结构上，每条链路在夏普利值下获得的值不亚于班扎夫值，且对任意非负需求向量两种排序完全一致当且仅当该树为星形或三链路路径；在含圈的网络中，即使是桥边在班扎夫值下获得的收益也可能大于夏普利值。将这两种规则应用于塞维利亚地铁1号线以及采用2023年更新需求矩阵的马德里市中心子网络，两种边值给出相同的前三名排序，但在171对链路中有36对的次序发生颠倒；仅关闭排名第一的线段后所有车站仍然连通，然而若通往西班牙广场的替代通道已经关闭，则同样的关闭操作会使4,469次出行的两端点失去连通。

---

## 779. Threshold-Based Leader Selection in Heterogeneous LLM Agent Teams

**arXiv ID:** 2612.37485 | [PDF](https://arxiv.org/pdf/2612.37485v1)

**作者:** Rongzhi Zhang `[一作]` (University of Michigan), Cong Shi `[通讯]` (University of Miami)

**关键词:** `Multiagent Systems` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

近期研究表明，领导结构能够改善大型语言模型（LLM）智能体团队之间的协调，但任命错误的领导者会显著降低团队性能，由此引出的问题不仅是应由谁来领导，还有何时已有足够证据来证明任命领导者的合理性。现有的基于LLM的框架通常依靠回合内的局部判断或非结构化的长时程记忆来驱动领导者选择，这在提示词变化和交互历史不断增长的情况下可能较为脆弱。为解决这一问题，作者提出了一个面向在重复回合中运行的异质LLM智能体团队的稳健领导者选择框架：由一个LLM评估器（Evaluator）在每个回合结束后将各智能体与领导相关的行为总结为"领导力表现指数"（LPI），从而实现跨回合聚合；并通过基于阈值的任命规则，仅在累积证据足够强时才确定领导者。作者给出了理论保证：在温和假设下，该框架能够以高概率识别出最优智能体，并在没有智能体适合担任领导者时避免代价高昂的任命。在面向团队的积木世界（BW4T）环境中进行的评估表明，与无领导协调方式以及去除跨回合聚合或阈值机制的消融版本相比，该框架提升协调效率并缩短了任务完成时间，同时在上下文开销显著更低的情况下达到了与原始轨迹拼接相当的效果。

---

## 780. A Security Monitoring and Analysis Architecture for IoT

**arXiv ID:** 2612.37590 | [PDF](https://arxiv.org/pdf/2612.37590v1)

**作者:** Bernardo B. Zomer `[一作]` (Pontifical Catholic University of Rio Grande do Sul), Avelino F. Zorzo `[通讯]` (Pontifical Catholic University of Rio Grande do Sul)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection`

本工作提出了一种面向物联网（IoT）系统的网络安全监控与分析软件架构，并提供了一个名为 Moniots 的 Python 参考实现以验证所提出的模型。该架构聚合了多个告警源——具体包括 NVD、ExploitDB、ZAP 以及两个自建源——用于检测不安全的服务和弱凭证使用情况，从而通过促进漏洞检测，实现对物联网网络安全的更高可见性与可控性。该程序的开发以 OWASP 物联网十大安全风险 2018 版为指引。

---

## 781. PACE: Probabilistic Atom Coding and Entropy-Aware Selection for Zero-Shot Codebook-Based Video Compression

**arXiv ID:** 2612.37478 | [PDF](https://arxiv.org/pdf/2612.37478v1)

**作者:** Mattia Mondino `[一作]` (University of Turin), Attilio Fiandrotti `[通讯]` (University of Turin)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Optimization` `Diffusion model` `Video` `Benchmark`

零样本基于码本的视频编解码方法将预训练扩散模型用作编解码器：在每个去噪步骤中，编码器从与解码器共享的码本中选取一小组噪声向量（原子），这些原子的索引和符号构成比特流，引导去噪过程朝向目标视频。现有方法（如GVCC）以固定长度编码这些索引和符号，这意味着无论某个原子被选中的概率高低，每次原子选择所消耗的比特数都相同，且原子选择仅依据与残差的对齐程度，完全不考虑码率因素。本工作提出了一种面向原子的自适应熵编码方案，可实现码率感知的原子选择：与编码器共享同一去噪过程的解码器预测哪些原子及其符号可能被选中，二进制算术编码器以较少比特写入这些高概率选择。由于每个原子现在都带有各自的码率开销，编码器可通过拉格朗日准则将码率纳入选择过程，在与残差的对齐程度和比特开销之间进行权衡，类似于率失真优化。该方法无需训练、无需额外的网络评估，也无需对底层生成模型做任何修改。在UVG和MCL-JCV基准测试上，相较于采用字典序编码的GVCC，该方法在PSNR上实现18%和17%的BD-rate节省，在LPIPS上实现22%和19%的节省；相较于原始GVCC，节省幅度达48%–51%。

---

## 782. Sensorless Bilateral Force Feedback for Low-Cost Scaled Teleoperation

**arXiv ID:** 2612.37569 | [PDF](https://arxiv.org/pdf/2612.37569v1)

**作者:** Leonardo Camacho Peláez `[一作]` `[通讯]` (University of Edinburgh), Leonardo Camacho Peláez (University of Edinburgh)

**关键词:** `Robotics` `Robotic Intelligence` `Time Series`

本文探讨的是在低成本遥操作系统中如何提供力反馈的问题，而无需配备专用的力/扭矩传感器（其价格可能高于机械臂本身）。作者提出利用机械臂现有电机的电流消耗作为接触力的替代指标，将电机的应变信号转换为操作者手部所感受到的阻力。由此构建的双手平台采用3D打印的从动端，其尺寸为主动端的两倍，总成本约为3000美元。在一项机械臂对操作者不可见的评估中，14名记录完整的操作者检测到了91%的障碍物，误报率为20%，用户对该系统易用性的评分（中位数）为7分（满分7分）。一个关键的局限在于重力补偿：当机械臂伸展时，其电机需克服自身重量而产生负荷，这种重力载荷会作为感知阻力传递给操作者，这意味着操作者除了对抗接触力之外，还必须对抗机械臂自身的重量。作者探索了三种在没有机械臂显式模型的情况下区分重力载荷与接触力的方法；每种方法在台面测试中均有性能提升，但各自因不同的物理原因而失效，其根本缺失的组成部分是对电机出力中有多少对应于机械臂自身重量的估计。代码、CAD文件及视频均已公开发布。

---

## 783. Function-Correcting Codes for Binary Asymmetric Channels

**arXiv ID:** 2612.37558 | [PDF](https://arxiv.org/pdf/2612.37558v1)

**作者:** Hareesh K. `[一作]` (Indian Institute of Science), B. Sundar Rajan `[通讯]` (Indian Institute of Science)

**关键词:** `Information Theory` `Compression`

本文研究了二元非对称信道上的函数纠错码（FCC），其中1到0和0到1的错误分别至多发生在t₁和t₀个位置上，并基于非对称距离引入了非对称函数纠错码（AFCC）。对于系统编码，作者建立了AFCC与由一般非对称距离要求矩阵（DRM）定义的非对称距离 irregular 码之间的精确对应关系，证明最优AFCC的冗余度等于满足DRM的码的最小长度。利用这一刻画，他们推导了若干冗余度界，包括一个Plotkin型下界、一个考虑校验向量权重的改进Plotkin型下界、一个Gilbert–Varshamov型上界，以及一个基于常重码的附加上界。对于汉明重量函数，给出了进一步的下界和一种AFCC构造；而对于区间长度为τ的汉明重量分布函数，给出了一种达到冗余度t₁+t₀的显式构造，当消息长度k满足k ≥ τ ≥ t₁+t₀+1时该构造是最优的。本文还针对局部有界函数给出了一般构造和函数译码算法，从而为两种重量函数得到了进一步的上界，并利用线性函数的代数结构推导了一个专门的Plotkin型下界和一个上界。

---

## 784. Strategic opacity as a safeguard against gaming in AI-assisted peer review

**arXiv ID:** 2612.37574 | [PDF](https://arxiv.org/pdf/2612.37574v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Adversarial Attack` `Large Language Model` `Text`

本文探讨了AI辅助同行评审所面临的一种被称为"预演"（rehearsal）的操纵性漏洞：作者反复查询将用于评审其稿件的AI模型并据此迭代修改，直至评分上升——与稿件中隐藏指令等公开攻击手段相比，这是一种更为隐蔽的威胁。作者借助激励设计理论与"策略性不透明"（strategic opacity）概念，明确了预演得以奏效的条件：评审模型须在投稿前可供查询、其判定须具有可复现性、且其评分须对科学价值之外的特征产生响应。文中援引近期实验表明，仅改变呈现方式的修改即可在不动科学内容的情况下提高AI评审评分，这说明若公开评审所用的确切模型与提示词，将便利此类操纵行为。作为应对之策，作者提出将策略性不透明作为一项设计原则，其内容包括：从多样化模型池中随机选取模型与提示词（其中包含作者无法查询的评审器）、限制反馈的精确度、以及保留人类决策者。作者承认，不透明性能够消除个别评审器的特异性怪癖，却无法消除它们共有的偏见，因此将其定位为改进AI评审者的诸多努力的一种补充，并主张透明性应适用于总体流程，而非适用于每篇稿件所采用的具体配置。

---

## 785. Set-Circuits: A Unifying Perspective on Factorised Representations

**arXiv ID:** 2612.37541 | [PDF](https://arxiv.org/pdf/2612.37541v1)

**作者:** Cristian Riveros `[一作]` (Pontificia Universidad Católica de Chile), Harry Vinall-Smeeth `[通讯]` (RWTH Aachen University)

**关键词:** `Databases` `Representation Learning` `Computational Efficiency` `Tabular`

针对不同的数据模型——如分解式数据库、DNNF 线路、路径多重集表示以及可枚举紧凑集——其分解式表示虽共享类似线路的结构，但此前一直缺乏一个统一的框架来比较它们的性质、在不同设定之间迁移算法或转译简洁性结果。本工作提出了集合线路（set-circuits）这一统一的代数框架，使数据库理论中所有已有的分解式表示方案都能在同一个视角下加以审视。作者通过若干示例表明，集合线路推广了许多先前的方法，并自然地引出了分解式表示的新变体。在该框架内，空性问题、成员性问题、枚举问题和计数问题的计算复杂性可以被统一地研究；尽管其中大多数问题在一般情况下是困难的，但仍识别出了若干具体的可处理情形。为克服一般情形下的困难性壁垒，作者借助知识编译来划分集合线路的若干子类，在这些子类中计数与枚举变得可处理；并利用来自知识编译与分解式数据库两方面的简洁性结果，将其推广到集合线路的若干一般子类，甚至将这些技术加以推广以证明新的简洁性结果。总之，这项工作为数据库中的分解式表示提供了一个统一的视角，并提出了若干有待未来研究的问题。

---

## 786. Inference Privacy Norms for Multi-Agent Coordination

**arXiv ID:** 2612.37600 | [PDF](https://arxiv.org/pdf/2612.37600v1)

**作者:** Puspanjali Ghoshal `[一作]` (Indian Institute of Technology Roorkee), Rajdeep Niyogi `[通讯]` (Indian Institute of Technology Roorkee)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Tabular` `Time Series`

多智能体协同往往需要信息共享，而这可能无意中暴露超出预期用途的私有属性；现有方法要么通过隐私机制来管控信息披露，要么制定基于用途的访问策略，却未将依用途而定的披露规范与定量的信道级推断控制相结合。为填补这一空白，作者提出了一个推断隐私框架，将协同目的作为消息发布信道的显式约束，区分三种发布规范——允许发布、有条件允许发布和禁止发布——并分别通过规范对应的机制加以实现：如实发布、最小失真泄漏约束发布和均匀发布。该框架附有理论保证，涵盖历史层面的隐私泄漏累积、时序上的规范遵循以及基于最小失真的规范执行。作者在合成数据集和真实电力消费数据集上进行了实验，评估泄漏程度、对抗攻击准确率和协同效用，与代表性基线方法的对比表明，该方法在保持三种规范之间披露差异的同时，提升了协同效用并实现了相当的隐私保护水平。

---

## 787. CooperTrace: Cooperative Multi-Modal End-to-End Motion Prediction via V2X Communication

**arXiv ID:** 2612.37560 | [PDF](https://arxiv.org/pdf/2612.37560v1)

**作者:** Bo Wu `[一作]` (University of California, Riverside), Hang Qiu `[通讯]` (University of California, Riverside)

**关键词:** `Robotics` `Autonomous Driving` `Object Detection` `Object Tracking` `Compression` `Computational Efficiency` `Multimodality` `Point Cloud` `Image` `Sequential`

本文研究了在车联万物（V2X）协同场景下，多模态感知如何与端到端学习范式相互作用以实现运动预测，并提出了CooperTrace——一个协同式、多模态、端到端的运动预测框架，该框架在每个智能体处融合激光雷达与相机数据，关注互联智能体的特征，并基于跟踪器显式生成的协同历史来训练预测器。作者指出，近期以查询为中心的协同系统因丢弃显式坐标且训练时未引入真实的跟踪器噪声而损失精度，为此他们提出了一种统一的评估协议，用于统计各方法遗漏的智能体数量。在仿真与真实世界协同数据集上的大量评估表明，与当前最先进的方法相比，CooperTrace的minADE@5s降低了多达67%，MOTA提升了173%。该框架还在仿真的传感器退化、真实与仿真传感器数据、伙伴延迟以及通信压缩等场景下进行了测试，结果表明其多模态多智能体融合机制在某一模态不可用时仍能保持稳定性能并实现优雅退化。此外，作者还表明，CooperTrace的特征可将每个伙伴每帧的数据量从18 MB压缩至13.5 KB，代价仅为检测mAP_BEV下降1.5个点，凸显了其在带宽受限的V2X部署中的实用性。

---

## 788. PER: Learning Active Perception for Bimanual Manipulation via Role and Viewpoint Prediction

**arXiv ID:** 2612.37531 | [PDF](https://arxiv.org/pdf/2612.37531v1)

**作者:** Wenjiang Xu `[一作]` (Institute of Automation, Chinese Academy of Sciences), Wanting Li `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Mixture of Experts` `Image` `Multimodality`

面向双臂机器人操作任务的视觉-语言-动作（VLA）策略面临如下挑战：在头部相机的远距离视角中，与任务相关的区域仅占据极少像素，且随着手臂运动会发生遮挡或移出腕部相机的视野范围。为解决这一问题，本文提出了PER——一种将主动感知与操作相结合的双臂VLA框架，其核心思想是让非操作臂承担观察角色，利用其腕部相机跟踪正在操作的夹爪，为任务相关区域提供近景视图，同时在任务需要时允许双臂协同操作。该框架中的感知专家（Perception Expert）在动作块（action chunk）的每一步预测各手臂的角色以及一个五维相对视点，其中视点规定了观察相机相对于操作夹爪的位置与观察方向；随后，动作专家（Action Expert）以这些逐步预测为条件，联合生成双臂的轨迹。作者报告称，PER在仿真实验和真实世界实验中均取得了最高的平均成功率，消融实验也证明了显式建模手臂角色与相对视点对双臂操作的益处。

---

## 789. Characterizing GPU Inter-SM Synchronization in Fused LLM Inference

**arXiv ID:** 2612.37482 | [PDF](https://arxiv.org/pdf/2612.37482v1)

**作者:** Siamak Biglari `[一作]` (University of North Texas), Hui Zhao `[通讯]` (University of North Texas)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文刻画了 NVIDIA Hopper 与 Blackwell GPU 上跨 SM（流式多处理器）同步的开销：线程块簇（thread block cluster）与分布式共享内存使多个 SM 能够在单个融合内核内直接交换数据。作者在一台 H100 和一台 B200 上，利用微基准测试以及三个开源大语言模型推理系统进行测量，发现在不同 SM 之间搬运一个很小的数值本身很便宜，但为其排序（ordering）却并不便宜：在 H100 上，对一次写入进行排序的栅栏（fence）开销是从另一个 SM 的共享内存读取的三倍以上，并且作为簇屏障（cluster barrier）的释放操作，占屏障总开销的 89%–90%。在 H100 上进行大模型解码时，"结果已就绪"的通知在两个宏内核（megakernel）中最多占一步的 6.0%，而簇屏障最多占 ClusterFusion 内核的 9.9%；在 B200 上，栅栏便宜了 2.5–2.6 倍，但该通知最多占一步的 11.9%，这表明更快的内存缩短了整体步长，却没有缩短经由 L2 的交接过程。这些占比为跨 SM 同步的硬件支持所能带来的收益设定了上界。在软件层面，一种较窄的 PTX 栅栏可消除至少 91% 的释放开销，但它只对本块自身的共享内存排序；当某个块写入另一个块的共享内存，或在先前的读取尚未完成时就重写某个缓冲区时，这种栅栏以及其他更廉价的排序方式都会失效。作者识别出 ClusterFusion 中存在两处此类重写：其中一处被完整屏障所掩盖，另一处则会产生罕见的错误结果。

---

## 790. How little wiring makes direct products universal?

**arXiv ID:** 2612.37473 | [PDF](https://arxiv.org/pdf/2612.37473v1)

**作者:** Niccolò Castronuovo `[一作]` (University of Bologna), Luciano Margara `[通讯]` (University of Bologna)

**关键词:** `Discrete Mathematics` `Optimization` `Computational Efficiency`

本文研究了为实现对 n 个带标号状态的全部变换，彼此独立的有限动力系统之间需要多少交互：其采用分层架构，每一层并行运行 d 个具有 m 个状态的系统，其转移矩阵由各系统转移矩阵的克朗内克积给出，而 successive 层之间唯一的连线是一个固定的置换 P（作用于 m^d 个联合状态上），它在各因子可以逐层变化、且 P 与编码在给定目标之前就已固定的前提下对坐标进行混合。作者证明：当 d ≥ 2 且 m ≥ 3 时，通用架构存在当且仅当 n ≤ m^d − m^(d−1) + 1，并且关于深度为 n 的线性量级时，单个对换就足以充当互连。在最小的可行网格上，固定 d 且 P 移动的点数至多为 B 时，最优的最坏情形层数为 Θ_d(max{n^(1−1/d), n/B})，该结论对 B ≥ 2 一致成立，且存在一个对合（involution）达到该阶；两个相匹配的下界——一个来自可用程序数目的计数，另一个来自 P 的稀疏性——对于一致随机的置换目标，已经以高概率成立。在常数字母表上，这种权衡消失：在近乎满的网格上，对任意支持集预算，深度都是 n 的线性量级，且关于 d 一致，因此单个对换在常数因子范围内即为最优。

---

## 791. HAT-RAG: A Hierarchical Agentic Retrieval-Augmented Generation Framework for Reliable Industrial Knowledge Question Answering

**arXiv ID:** 2612.37492 | [PDF](https://arxiv.org/pdf/2612.37492v1)

**作者:** Hanqi Su `[一作]` (University of Maryland), Jay Lee `[通讯]` (University of Maryland)

**关键词:** `Multiagent Systems` `Retrieval` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

现代制造业中的工程师经常需要查阅大量技术文档来解决特定领域问题，这一过程耗费大量时间与专业知识，成为运营效率和人员培训的瓶颈。尽管大语言模型为知识获取提供了颇具前景的交互方式，但其在专业工业查询任务上表现欠佳，无法访问外部及专有的领域知识，且容易产生幻觉。为弥补这些不足，作者提出了HAT-RAG——一种分层式智能体检索增强生成框架，可将非结构化文档集合转化为可供查询的知识库，用于工业问答。该框架协调四个专门化的大语言模型智能体，逐步完成文档组织、查询解析、通过由粗到细的过滤检索相关内容，并借助迭代推理与跨文档证据累积合成经过验证的答案，且无需额外的模型训练或微调，从而便于适配不同的工业知识领域。作者还开发了一条由大语言模型驱动的基准生成流水线，用于自动化质量评估并辅以人工反馈优化。在两个互补基准上的实验结果——涵盖多种工业系统的IndustrialQA以及聚焦三维生物打印的BioPrintQA——表明HAT-RAG优于现有的检索增强生成基线方法，准确率分别达到96.00%和87.65%，精确率分别达到97.06%和92.25%。

---

## 792. Possible or Permitted? How Stated Rules Shape What Language Models Count as Possible

**arXiv ID:** 2612.37566 | [PDF](https://arxiv.org/pdf/2612.37566v1)

**作者:** Xinjie Zhao `[一作]` `[通讯]` (University of Tokyo), Xinjie Zhao (University of Tokyo)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文考察语言模型在被问及某一行为是否"可能"时，究竟默认将"可能性"解读为物理可行性还是许可性，因为在日常提问中这两种读法往往是含糊不清的。研究者使用最小对立对：先设定一个物理上容易完成的行为，再添加一句使其变得不寻常、被禁止或具有严重危害的描述，并配以两个校准问题（"物理上可能吗？"和"被允许吗？"），从而将无限定词的可能判断定位在可行性—许可性这一连续谱上的具体位置。在一项预注册研究中，他们跨40个留出场景、四种语言的六个模型进行实验，发现当存在明确规则禁止某一行为时，模型会否认其可能性，但其中六个模型里有三个仍会肯定其物理可能性；任意性规则使否认率远高于建议性规则（在所有模型中均如此），而为规则补充实质性理由并不会进一步提高否认率；在没有规则的情况下描述严重危害所引起的否认较少，尽管模型仍判定该有害行为不被允许。该效应还对规则在实践中的运作方式较为敏感：将不遵守规则描述为一种常态会普遍降低否认率，即便该行为依然被禁止；而且这种由规则驱动的否认在未经微调的基础模型检查点中就已存在。在一个模型中，这种语义收窄还延伸到其生成的选项和预测概率上，而明确要求给出物理上可行的选项可使这种收窄减半。据此，作者建议：对于需要获取可行行为集合的评估与智能体系统，应当分别就可行性与许可性进行提问。

---

## 793. Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training

**arXiv ID:** 2612.37545 | [PDF](https://arxiv.org/pdf/2612.37545v1)

**作者:** Andrea Miele `[一作]` (University of Basel), Ilija Bogunovic `[通讯]` (University of Basel)

**关键词:** `Machine Learning` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Diffusion model` `Text` `Benchmark`

本文提出了 Basil 1B，一个从零开始训练的十亿参数块扩散语言模型，用于数学、代码和科学领域的推理。该模型在 32 个词元的块内采用均匀状态扩散，使用中间层循环的扩散 Transformer，并在各次去噪过程之间施加自条件化。预训练与微调共消耗约 890 亿个词元以及单节点上 1500 H200 GPU 小时，包含强化学习在内的整个流程总计约 2×10^21 FLOPs，作者估计这远低于同类可比模型所用的算力。后训练先进行监督微调，再进行强化学习，随后训练三个领域专家模型并以重缩放更新的方式合并，以防止性能退化。在四项推理基准测试上，Basil 与参数量为 17 亿至 80 亿、训练算力高出 55 至 185 倍的扩散模型相当，并优于同规模的自回归模型。借助自推测解码和专用推理引擎，该模型可在每次前向传播中提交多个词元，在最佳精度设置下单张 H200 上达到约每秒 900 个词元，在 FP8 下超过每秒 1400 个词元。作者完整描述了训练方案，包括数据配比、各阶段成本以及各个组件的作用。

---

## 794. Decouple to Plan, Recouple to Control: Long Horizon Goal Reaching using a World Model

**arXiv ID:** 2612.37544 | [PDF](https://arxiv.org/pdf/2612.37544v1)

**作者:** Ciem Cornelissen `[一作]` (Ghent University), Pieter Simoens `[通讯]` (Ghent University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Diffusion model` `World Model` `Image` `Sequential` `Benchmark`

本文研究了长时程目标达成这一挑战性问题：面对遥远目标，既需了解整体路径，又需确定沿路径的适当动作，现有方法通过训练额外模型来解决该问题。作者证明两个组件即已足够：一个在无动作观测数据上训练的扩散规划器，用于提出朝向目标的候选路径；以及一个冻结的世界模型，通过标准的模型预测控制将这些路径转化为动作。一个关键难点在于，规划器不了解系统动力学，而动作在任一给定时刻只能将学习到的状态推向有限方向。为弥合这一差距，该方法在执行过程中使用两种信号：规划器所提出路径之间的分歧程度可告知控制器应紧密跟随路径的哪些片段，而世界模型则识别出在当前动作限制内可被消除的状态与路径之间差距的哪些部分，从而设定向前瞄准的距离以及系统当前所处的路径。在四个仿真任务（其目标距离相当于完整一条演示的长度）以及Isaac Lab中的DROID 3D机器人操作基准上的评估表明，该方法取得了最高的平均成功率，能够从回合中途的扰动中恢复，可从更优的世界模型中获益，并且运行速度优于直接在动作空间上搜索。

---

## 795. GroupIndex: Accelerating Sparse Attention via Learned Cross-Query Indexing

**arXiv ID:** 2612.37542 | [PDF](https://arxiv.org/pdf/2612.37542v1)

**作者:** Hong Liu `[一作]`, Jianchen Zhu `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文针对 DeepSeek 稀疏注意力（DSA）中的瓶颈问题展开研究：索引器需为每个查询扫描整个前缀，这一开销在长上下文预填充阶段可能占据主导地位。作者指出，现有在相邻查询间共享扫描的方法之所以会随着分组规模增大而损失精度，是因为对组内查询取平均会稀释各个成员的相关性信号；他们认为这一局限源于表示方式而非模型容量，因为共享扫描必须保留任一组成员所选中的全部键，这要求刻画每个键在各查询上的最大相关性，而非取平均。为此，他们提出了 GroupIndex，通过联合学习逐头查询聚合与打分投影，训练一个代理索引器（Surrogate Indexer）来恢复原生索引器逐查询选择结果的并集。训练在缓存的激活值与选择标签上离线完成，无需加载主干模型，并采用一种硬件感知的流程为每一层分别选定分组宽度与候选预算。在推理阶段，代理索引器每组仅扫描一次前缀以提出共享候选集，原生索引器再从中为每个查询做出最终选择。在 DeepSeek-V4-Flash 上，GroupIndex 在 64K 至 100 万 token 的各上下文长度下，于 LongBench-v2、LongMemEval 和 RULER 上均达到与全扫描索引器相当的精度；在 100 万 token 时，索引器加速最高达 15.7 倍，端到端预填充加速最高达 1.92 倍。

---

## 796. Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents

**arXiv ID:** 2612.37536 | [PDF](https://arxiv.org/pdf/2612.37536v1)

**作者:** Heng You `[一作]` (MemoraX AI), Jianye Hao `[通讯]` (MemoraX AI)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

面向AI智能体的长期记忆系统依赖记忆写入器从交互历史中提取并组织关键信息，但仅依靠提示词引导的通用大语言模型难以同时兼顾信息完整性、结构一致性与输出成本。作者提出了MemoraX-Text-Writer-1.0（MemoraX W1）——一个基于Qwen3.5-9B构建的专用记忆写入模型家族，并配套提出端到端评测框架（EvalFramework）与私有基准测试集（MemoraX-MemBench）。这些模型采用统一的五字段协议生成结构化、可追溯的记忆，训练过程依托内容驱动的多路径数据流水线，并采用两阶段训练：先通过监督微调得到SFT模型，随后进行两个顺序执行的强化学习阶段，二者共享同一奖励设计，即将下游答案质量与输出长度惩罚相结合——第一阶段侧重答案质量，产出Quality Writer；第二阶段在Quality Writer的基础上继续训练，更侧重输出长度控制，产出Efficient Writer。在三个内部监控集上，Efficient Writer相比Quality Writer在有效输出上的序列化记忆总词元数减少了52.1%，而离线问答平均分仅下降3.13分。在固定答案模型与评审模型的评测设置下，无论是私有基准还是八个公开基准，各设置中的最高分均由采用Quality Writer或Efficient Writer的记忆系统实例取得。此外，关于质量—效率统一的离线实验表明，先进行方向性偏好优化、再进行双教师离线蒸馏，可使单个稠密模型通过系统提示词在质量模式与高效模式之间切换，这为未来的部署指明了一个方向。

---

## 797. Matched, but Where? Query-Conditioned Point Prediction for 3DGS-based Visual Localization

**arXiv ID:** 2612.37525 | [PDF](https://arxiv.org/pdf/2612.37525v1)

**作者:** Zizhuo Li `[一作]` (Wuhan University), Jiayi Ma `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Retrieval` `Compression` `Representation Learning` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Image`

本文针对基于三维高斯泼溅（3DGS）的视觉定位中直接匹配方法将匹配高斯的中心点作为查询关键点坐标这一问题展开研究——由于每个高斯表示的是一个体积区域，其中心通常与实际观测到的场景点并不一致，由此引入的几何误差会损害基于PnP的位姿估计精度。作者提出ReCoLoc，一种区域到坐标（region-to-coordinate）框架，通过为高斯地标配备以查询为条件的坐标函数，显式地将区域检索与点坐标预测分离开来。其中，贡献加权恒等编码利用高斯渲染贡献度对多视角描述子进行聚合，从而获得可靠的区域身份标识用于检索；而以查询为条件的坐标解码则根据查询描述子预测其在所检索到的高斯区域内的三维位置，从而降低基于中心点赋值带来的几何误差。此外，对应关系感知的地标选择方法在构建定位地图时联合评估检索可靠性与坐标预测可靠性；共享子空间地图压缩方法则将身份描述子与坐标函数共同编码到一个公共的低维基中，在几乎不损失定位精度的情况下大幅降低直接匹配地图的存储开销。在Cambridge Landmarks、7-Scenes和12-Scenes数据集上的实验表明，ReCoLoc在定位精度和召回率方面均优于当前最先进的方法。

---

## 798. Sparse Quantum Linear Bandits with Polylogarithmic Regret

**arXiv ID:** 2612.37509 | [PDF](https://arxiv.org/pdf/2612.37509v1)

**作者:** Jiarui Hu `[一作]` (University of Colorado Boulder), Lijun Chen `[通讯]` (University of Colorado Boulder)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning` `Physics Related`

本文研究了稀疏线性赌博机问题，其中未知参数是 s-稀疏的，且奖励通过编码奖励分布的量子谕示（oracle）获取，考察量子均值估计在查询复杂度上带来的二次方降低——以 O(σ/ε) 次查询达到精度 ε，而经典估计需要 O(σ²/ε²) 次——如何转化为遗憾界。所提出的算法利用基于量子均值估计（QME）的分组检验，在相继的各个阶段中识别非零坐标，同时持续优化当前动作以控制遗憾，从而得到随视界 T 呈多对数增长的期望遗憾。对于动作集 [-1,1]^d，遗憾界为 Õ((s²σ + s‖θ‖₁) log(2d) polylog T)，在固定稀疏度和信号范数的条件下呈现出对维度的多对数依赖；而对于欧氏单位球，该界为 Õ((s√d σ + s‖θ‖₂ log(2d)) polylog T)，在同样的约定下关于维度是次线性的。文中建立了分阶段谕示下界，以证明在所展示的各个参数区间中维度依赖性是近乎最优的，并且在两种动作集上的数值模拟均验证了与理论分析相一致的遗憾增长趋势。

---

## 799. Whole-Body Coordination in Mobile Manipulation: When, How, and to What End?

**arXiv ID:** 2612.37522 | [PDF](https://arxiv.org/pdf/2612.37522v1)

**作者:** Douyu Wu `[一作]`, Xiaoqing Ye `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Video` `Multimodality` `Review/Survey Paper`

本综述聚焦于移动操作中的全身协调这一核心问题：躯体的运动决定了机械手能够触及和施力的范围，而物理交互同时又反过来约束躯体的运动。作者回顾了轮式、足式以及混合式机器人，并追问协调职责应如何在系统各部分之间分配，同时将规划（Planning）、执行（Acting）与控制（Controlling）这三类功能角色与实现它们的具体模块区分开来。这种职责分配方式决定了一个学习得到的策略必须掌握什么：取决于控制器承担了多少工作，策略可能需要同时预测底盘与机械臂的运动，也可能只需输出手部目标位置。综述进一步考察了机器人如何从真实与仿真两类来源、跨不同本体形态学习协调，涵盖从人类视频到机器人数据，并比较了不同的观测表征与动作空间如何刻画躯体—手部以及移动—操作之间的耦合关系。作者指出，评估这些设计选择不能仅凭任务成功率，因为成功率指标很少能揭示机器人究竟是依赖了有利的初始站位、主动的躯体调整，还是底层控制，也无法反映其能否从扰动中恢复。通过将基准测试与真实世界应用进行对比，本综述分析了何时需要全身协调、其带来的实际收益，以及制约其可靠性的开放性挑战，旨在促使机器人领域的研究者认识到这些共通的协调问题并探索新的解决方案。

---

## 800. Non-parametric diffusion models for proteins

**arXiv ID:** 2612.37480 | [PDF](https://arxiv.org/pdf/2612.37480v1)

**作者:** Wujie Wang `[一作]` (Generate Biomedicines, Inc.), Gevorg Grigoryan `[通讯]` (Generate Biomedicines, Inc.)

**关键词:** `Machine Learning` `Generation` `Protein Structure Prediction` `Drug Discovery` `Computational Efficiency` `Explainability and Interpretability` `Retrieval` `Diffusion model` `Retrieval-Augmented Generation` `Biomedical Data` `Graph` `Sequential`

该论文探讨了能否直接从数据中生成新的蛋白质，而无需依赖训练好的神经网络，并提出了 OracleDiff——一族非参数扩散模型。该模型在每个去噪步骤中，通过检索并平均来自无关已知蛋白质结构的结构片段来构建一个近似去噪器，其引导信号源自跨不同尺度上反复出现的局部几何特征。无需任何训练阶段，OracleDiff 即可生成被作者认为具有可设计性、新颖性和多样性的骨架结构，其性能可与经过训练的模型相媲美，而在 CPU 上采样一条多肽链仅需数秒。同一框架无需重新训练即可扩展至多种任务，包括基序支架搭建、从草图生成未见过的拓扑结构，以及全原子水平的序列与侧链设计。其显式的检索机制还能提供近似似然值和能量值，用于对结构和序列进行排序，并且通过揭示检索在何处记忆训练结构、在何处实现泛化，为蛋白质空间提供了一个可解释的探测工具。

---

## 801. Which Weights Should Change, and by How Much? Machine Unlearning with Language Agents

**arXiv ID:** 2612.37502 | [PDF](https://arxiv.org/pdf/2612.37502v1)

**作者:** Fabio Giampaolo `[一作]` (University of Naples Federico II), Francesco Piccialli `[通讯]` (University of Naples Federico II)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Safty and Privacy` `Convolutional Neural Network` `Large Language Model` `Agentic AI` `Image`

本文研究了语言智能体在权重空间编程（WSP）中能够多精确地控制已学到的关联，特别关注智能体在机器遗忘任务中如何确定其干预强度。研究者训练了六个小型MNIST分类器，使其将手写数字"3"上的某种视觉模式与标签"8"关联起来，随后要求四个开放权重语言模型消除全部或一半错误标注样本的影响，并以在保留数据上重新训练作为行为参照。虽然四个智能体都能独立识别出承载该模式信号的连接，但它们的编辑在47个完全移除案例中有46个使被标记"3"的预测更接近重训练结果，而在初始研究的47个部分移除案例中仅有14个如此。对中间网络的重建分析显示，随着验证准确率提升，智能体有时会丢弃更优的干预方案；另一项实验表明，利用保留训练标签来校准干预强度，能在全部六个网络中改善与相应重训练分类器的一致性，但几乎未能复现保留样本与被排除样本之间预测差异。这些发现表明，定位学习关联所对应的权重与控制其表达强度，对在权重空间中运行的语言智能体而言是两个不同的挑战。

---

## 802. Computing a Maximum-Area Empty Orthoconvex Polygon in Near-Quadratic Time

**arXiv ID:** 2612.37472 | [PDF](https://arxiv.org/pdf/2612.37472v1)

**作者:** José Fernández Goycoolea `[一作]` (Universidad de Magallanes), Carlos Seara `[通讯]` (Universitat Politècnica de Catalunya)

**关键词:** `Computational Geometry` `Computational Efficiency` `Optimization`

最大面积正交凸多边形（MOP）问题要求：给定一个轴平行矩形内部处于一般位置的一组 n 个点，求一个包含于该矩形内、且其内部不含点集中任何点的最大面积正交凸多边形。Nandy、Mukhopadhyaya 和 Bhattacharya 的早期工作以 O(n³) 时间和 O(n²) 空间解决了该问题，González-Aguilar 等人随后给出了一个更简洁的算法，其时间界与空间界相同。本文提出了一种改进算法，以 O(n² log n) 时间和 O(n²) 空间计算出最优的正交凸多边形。该改进的关键在于沿用 González-Aguilar 等人所使用的相同递推关系，但通过对阶梯（staircase）进行有序处理来更高效地求解：对于动态规划表中的每一项，其所依赖的点构成一个阶梯，其贡献是一个线性函数，从而可以通过上包络线查询在 O(log n) 时间内找到最大值。

---

## 803. Scaling Graph Neural Bandits to Million-Molecule Virtual Screening

**arXiv ID:** 2612.37496 | [PDF](https://arxiv.org/pdf/2612.37496v1)

**作者:** Zakaria Shams Siam `[一作]` (University at Albany), Chong Liu `[通讯]` (University at Albany)

**关键词:** `Machine Learning` `Computational Efficiency` `Drug Discovery` `Compression` `Optimization` `Graph Neural Network` `Graph` `Biomedical Data`

将图神经网络赌博机方法扩展至数百万分子规模的虚拟筛选仍面临计算挑战，因为具有理论保证的图神经网络逐阶段淘汰方法（GNN-PE）会反复重训模型并重新扫描整个候选池，以进行基于不确定性的探索和基于置信度的淘汰。为解决这一问题，本文提出ScaleGNN-PE，通过两种互补的压缩方式使逐阶段淘汰图赌博机在大规模场景下切实可行：参数空间压缩通过热启动微调（并可选采用参数高效适配）在各轮次间复用模型参数，从而降低不确定性特征的存储开销；图域压缩则用通过无矩阵化枢轴乔莱斯基分解选出的代表点替代穷举式候选池扫描。二者在保留GNN-PE逐阶段探索—淘汰结构的同时减少了冗余计算。在QM9、ZINC以及针对一个SARS-CoV-2靶点（3CLPro）和两个癌症靶点（RTCB与6T2W）的百万级筛选任务上的评估表明，在百万分子库上，采用全参数微调时ScaleGNN-PE将筛选峰值GPU显存占用降低约2倍，采用末层微调时降低330倍（相对于高斯过程基线）；包含预处理在内的300轮筛选仅需6.9–9.2分钟，相比GNN-SS实现1.4–1.8倍加速，相比高斯过程基线实现2.6–3.5倍加速。在3CLPro上筛选300秒内，全参数微调平均可召回72.1个互不重复的前5%分子，而GNN-SS为48.9个，使用冻结GNN嵌入的最佳高斯过程基线仅为4.5个；并且在GNN-PE与GNN-UCB已耗尽GPU显存的规模下，ScaleGNN-PE依然可行。

---

## 804. Conformal Packet Delay Budget Estimation for TSN-5G Networks

**arXiv ID:** 2612.37468 | [PDF](https://arxiv.org/pdf/2612.37468v1)

**作者:** Gourav Prateek Sharma `[一作]` `[通讯]` (National Institute of Technology Kurukshetra), Gourav Prateek Sharma (National Institute of Technology Kurukshetra)

**关键词:** `Networking and Internet Architecture` `Optimization` `Time Series`

将5G融入时间敏感网络（TSN）时，需要无线段向TSN调度计算暴露一个可供其依赖的分组时延预算（PDB），然而静态的PDB要么造成调度资源过度配置，要么在无线条件变化时变得不可靠。作者将移动型TSN-5G终端的PDB估计建模为一个按更新周期（epoch）更新的量分位数估计问题，并提出了一种基于 Conformal Prediction（共形预测）的估计器。他们表明，与条件无关的共形估计器只能提供边际覆盖率，且在信道条件变化后会出现覆盖不足，为此他们提出了一种局部化变体，通过依据当前运行条件来限定其校准窗口，从而恢复各条件下的覆盖率。在一个模拟仓库场景采集的5G时延轨迹上，据报告该局部化估计器是唯一在所有运行条件下均满足99.9%目标的方法，同时还取得了低于静态分配的平均时延预算。

---

## 805. Visibility Patterns as a Source of Identifiability in Causal Representation Learning

**arXiv ID:** 2612.37461 | [PDF](https://arxiv.org/pdf/2612.37461v1)

**作者:** Shang Gao `[一作]` (University of Kassel), Bernhard Sick `[通讯]` (University of Kassel)

**关键词:** `Machine Learning` `Representation Learning` `Auto Encoder` `Image` `Video`

部分可观测性会使系统的当前状态更难估计，但部分观测的模式却有助于识别构成该状态的因果因素。作者表明，改变哪些因素被共同测量，可以在每个因素的测量频次不变的情况下使其各自可辨识；他们研究了一类非线性系统，其中每个通道测量因素的已知子集，通道有时能覆盖完整状态，且在给定尺度的条件下噪声项为独立高斯分布。他们精确刻画了哪些坐标变换能保持相邻两条记录的分布不变，发现经过归一化后，因素只能在同一组通道测量它们且各步噪声方差一致的条件下在组内自由旋转；所提方法利用成对观测对坐标进行分组，再用一步预测误差在各组内选择坐标轴。在Crossing-R设定中，实例掩码将骑行者从图像中抹去，解码器在骑行者坐标被掩码的条件下训练以重建结果，从而将速度信息集中于骑行者所在的组。在线性动力学的数值仿真中，无论是采用速度冲击还是仅含速度的传感器，轴选择都能将编辑瞬间其他因素的中位非预期变化降低约85%。在五个Voronoi系统上，在固定测量预算下改变两张图像所共享的因素，可将单坐标R²的中位数从0.868提升至0.984，而完整编码的R²几乎不变。

---

## 806. Ultra-Low-Latency Streaming Inference for Fusion and XFEL Control Systems

**arXiv ID:** 2612.37577 | [PDF](https://arxiv.org/pdf/2612.37577v1)

**作者:** Benjamin Mencer `[一作]` (Stanford University), Peter Rakyta `[通讯]` (E"otv"os Lor'and University)

**关键词:** `Machine Learning` `Computational Efficiency` `Time Series` `Physics Related`

本文针对高频率科学仪器实时控制中如何实现快速且确定性的机器学习推理这一难题展开研究——在该场景下，推理必须与数据采集及通信硬件紧密集成。作者提出了一种超低延迟推理引擎，将静态调度的语言处理器（LPU）执行、基于FPGA的接口以及优化的主机网络相结合，并以磁约束聚变能和X射线自由电子激光领域的示例科学模型对其进行评估。端到端测量结果表明，数据搬运可能主导推理加速器的执行时间，而内核旁路网络与低精度输入输出能够在几乎不损失数值精度的前提下同时降低整体延迟和时序波动。在聚变诊断和X射线脉冲表征两类工作负载下，实测端到端延迟约为10至220微秒。作者据此认为，所构建的异构架构为批大小为1的流式推理以及高频率科学仪器中由人工智能赋能的实时控制反馈提供了切实可行的基础。

---

## 807. Online Load Balancing under Symmetric Norms

**arXiv ID:** 2612.37579 | [PDF](https://arxiv.org/pdf/2612.37579v1)

**作者:** Qingyun Chen `[一作]` (University of California, Santa Cruz), Sky Sirri `[通讯]` (University of California, Santa Cruz)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了在任意单调对称范数下M台机器上的在线负载均衡问题，同时考虑了无关机器（unrelated machines）和相关机器（related machines）两种模型。对于无关机器情形，作者给出了一个O(log M)-竞争的算法，改进了此前O(log² M)的界，并与经典的makespan下界相匹配，从而在常数因子范围内弥合了任意对称范数情形下的间隙；该算法在可分离的指数势函数中采用了一种新的、依赖于范数的负载变换，且其保证可推广到每个作业提供若干可加负载向量供选择的设定。对于相关机器情形，作者获得了确定性算法的O(√(log M))上界，并证明了即使对于随机化算法也存在Ω((log M / log log M)^α)的下界，其中α = log₄(3/2) ≈ 0.2925。该下界将一般对称范数与ℓ_q范数最小化问题区分开来，因为后者已知存在常数竞争的算法。相关机器情形的上界依赖于一种与范数无关的归约方法，将问题转化为在O(log M)个机器组上的受限分数分配问题，且仅有常数级的损失，其中包含在线取整过程，随后通过加权ℓ₂近似得到最终的竞争比保证。

---

## 808. Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning

**arXiv ID:** 2612.37570 | [PDF](https://arxiv.org/pdf/2612.37570v1)

**作者:** Shengda Fan `[一作]` (Renmin University of China), Yankai Lin `[通讯]` (Renmin University of China)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

在使用基于结果的强化学习训练长时程大语言模型智能体时，会面临信用分配难题：GRPO 将同一轨迹级优势值分配给所有动作，而不论它们对任务成功的贡献存在差异。作者通过策略梯度分析，识别出轨迹级优势与理想的动作级信用之间存在两种失配来源——从前序历史继承的价值偏移以及后续交互中的随机性——实证分析进一步表明，剧烈的价值变化集中出现在少数动作上。为解决这一问题，作者提出 FocalRL，它执行局部动作修复：由基于大语言模型的定位器识别失败轨迹中的关键错误并生成规定期望修正方式的评分准则（rubric），随后恢复每个已识别错误之前的交互状态，采样有界的局部续写并依据修复准则进行评估。这些经准则评分的局部组与经结果评分的完整轨迹组相结合用于策略优化，从而提供有针对性的监督信号，缓解历史价值偏移并降低下游随机性的影响。实验结果表明，在相同的采样预算下，FocalRL 在 BrowseComp、GAIA 和 SWE-bench Verified 等智能体检索与编码基准上优于 GRPO 及大多数相关方法；其中基于 Qwen3.5-9B 构建的深度研究智能体在 BrowseComp 上取得 57.9% 的准确率，在 100 亿参数以下的模型中创下新的最优水平。

---

## 809. Wasserstein-Barycenter Parts for Robust Visual Retrieval

**arXiv ID:** 2612.37547 | [PDF](https://arxiv.org/pdf/2612.37547v1)

**作者:** Dao Sy Duy Minh `[一作]` (University of Science, Vietnam National University), Long Tran-Thanh `[通讯]` (University of Warwick)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Image` `Multimodality`

本文研究了在传感器、视角或模态发生剧烈变化等严重干扰条件下的视觉检索难题，指出现有基于部件的方法并不充分，因为它们仅用单一的槽均值向量来概括每个部件，丢弃了精确检索所必需的分布信息。作者提出WBPrior——一种轻量级的即插即用部件表示方法：每个图像块预测一个均值向量和一个正方差，从而定义一个对角高斯分布，随后每个部件被表示为分配给它的各高斯分布的2- Wasserstein重心，即在最优传输距离下平均意义上与所有高斯最接近的那一个高斯。由于对角高斯的重心具有精确的闭式解，该方法引入的计算开销微乎其微，却使每个部件同时具备均值和可学习的尺度向量。在受控实验中，槽均值表示在受损图像上失效，其表现甚至不如单独使用的整体图像描述子，而重心表示修复了这一失效，并在外观退化最严重时带来最大收益。此外，将同一个WBPrior头应用于七种已发表的跨视角检索器可提升其鲁棒性，该方法在无人机地理定位、草图检索以及航拍-地面行人重识别任务上与专用系统相当，作者据此得出结论：鲁棒的检索不仅取决于部件如何被发现，也取决于每个部件如何被表示。

---

## 810. When Do System One Models Pay Off? Diagnosing and Adapting Typed Decision Models for Code-Mixed Classification

**arXiv ID:** 2612.37559 | [PDF](https://arxiv.org/pdf/2612.37559v1)

**作者:** BHVSP Subrahmanyam `[一作]` (Mahindra University), C Krishna Mohan `[通讯]` (Indian Institute of Technology Hyderabad)

**关键词:** `Computation and Language` `Classification` `Domain Adaptation` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark`

本文研究了在代码混合（code-mixed）文本分类任务中，类型化决策模型（即所谓的第一类系统模型，可在不使用训练标签的情况下对给定选项返回概率分布）何时能够优于经过微调的小型编码器。作者在涵盖8个语言对的13个代码混合分类数据集上进行了评估，发现仅将消息翻译成英文版本只能修复12%–37%的零样本错误；而在多分类任务中，大多数持续存在的错误会重复出现同一个错误标签，这表明模型更常犯的错误是误用选项标签，而非误读底层文本。为解决这一问题，作者提出了"翻译并重拟合"（Translate and Refit）方法：在保持类型化模型冻结的同时，在无标签文本上重新校准选项得分，或利用少量有标签样本对得分进行重拟合，并额外提供原文的英文译文以缓解阅读错误。在11个目标数据集上按预先设定的协议进行评测，当每类使用8个标签时，采用该方法的Kev-9B在宏平均F1上分别比微调的XLM-R和SetFit高出13.9和11.6个点；当每类使用32个标签时，其在1个点的误差范围内与两种编码器相当（非劣效），且在多次标签抽样间的稳定性约高出六倍。不过，在若干仇恨言论与冒犯性内容数据集上，使用完整训练集训练的编码器仍然更优，这表明类型化模型配合该适配策略在标签稀缺时收益最大。

---

## 811. Computing Each Sequence Context Once: Content-Addressed Convolution for Cohort-Scale Genomic Sequence Models

**arXiv ID:** 2612.37554 | [PDF](https://arxiv.org/pdf/2612.37554v1)

**作者:** Taolue Yang `[一作]` (Temple University), Sian Jin `[通讯]` (Temple University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Transformer` `Sequential` `Biomedical Data`

基因组学中的序列到函数模型正日益被逐条单倍型地应用于整个队列，尽管同一位点上的单倍型之间仅在少数位置上存在差异。作者提出了 ContextOnce，一种卷积层的精确执行方案：它通过一次规划过程为每个激活值标注一个整数标识符，用以指明其感受野内的输入序列，随后进行一次执行过程，使每个标签在每一层中仅被计算一次，而无论有多少窗口、单倍型或偏移量携带该标签，从而将每一层归约为在去重后的不同输入上的一次 gather 操作和一次矩阵乘法，并由一条逐层规则决定何时按卷积核抽头拆分该乘法。由于规划仅依赖于序列的几何结构，同一份规划可服务于任何具有相同层结构的模型，并且其规模可在运行任何模型之前由 VCF 文件预测（在 SNV 数据上误差在 0.6% 以内）；注意力层和输出头则对每个不同的窗口只计算一次，从而在混合架构模型中保持精确性。在将 ChromBPNet 应用于 1000 基因组计划第 6 号染色体的 6,404 条单倍型时，该方案相比编译后的整窗口去重方法实现了 15.6 倍加速，相比理想化的逐窗口复用形式实现了 2.5–3.4 倍加速，同时与稠密模型的结果在 fp32 舍入精度内一致；它不需要变异坐标或比对信息，因此可原样适用于泛基因组图路径。该优势在降低精度后依然存在，并随队列规模扩大而增强，在两块 GPU 上仅用 6.4 分钟即完成了该染色体全部 10.9 亿个单倍型窗口的打分。在 15 个已发表的卷积模型和混合模型上，相对于编译后基线的加速幅度从持平到 25 倍不等，其中 Enformer、Borzoi 和 AlphaGenome 等混合架构的加速幅度为 1.7–7.9 倍。

---

## 812. RUA-Arena: Benchmarking Recursive Self-Improvement for Robot-Use Agents

**arXiv ID:** 2612.37516 | [PDF](https://arxiv.org/pdf/2612.37516v1)

**作者:** Xingwu Zhang `[一作]` (The Hong Kong Polytechnic University), Jiaxing Huang `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Benchmark`

机器人使用智能体（Robot-Use Agents，RUAs）将基础模型与由代码、技能和记忆构成的软件框架相结合，从而通过物理世界中的试错实现迭代式自我改进；然而现有的机器人基准测试要么在单一固定框架下比较模型，要么只在某一个系统内部考察自我改进，框架之间的可迁移性仍属未知。为解决这一问题，作者提出了 RUA-Arena——一个以框架为中心的具身递归自我改进基准，它在四种机器人和八个室内场景中，针对三种基础模型比较了七种框架，共包含从 539 个经过验证的实例中抽取的 4,410 个评测回合。在“练习—冻结—迁移”（Practice, Freeze, Transfer）协议下，作者对六种自适应框架和一种零样本基线进行了评测，涵盖场景、物体、任务规则、指令和具身形态五个针对性迁移维度以及一个组合式划分，评测仅使用 RGB 观测并采用隔离验证。评估结果表明，在能力较强的基础模型上，自我改进的迁移效果显著，表现最优的自适应框架在留出集上达到 68.9% 的成功率；但在较弱的基础模型上，自我改进则陷入停滞，且最优框架会随基础模型的不同以及在真实时间（wall-clock）约束下发生变化。

---

## 813. From Narrative to Scene: Translating Life Review Interviews into 3D Virtual Reality Design Specifications for VR Reminiscence Therapy for People with Dementia

**arXiv ID:** 2612.37514 | [PDF](https://arxiv.org/pdf/2612.37514v1)

**作者:** Nicholas Quentin Smith `[一作]` (Newcastle University), Vasilis Vlachokyriakos `[通讯]` (Newcastle University)

**关键词:** `Human-Computer Interaction` `Text` `Alzheimer's Disease`

尽管基于虚拟现实 reminiscence 疗法（VR-RT）在改善痴呆症患者的认知、心理与身份认同相关结果方面显示出潜力，但如何将人生回顾叙事转化为可直接实施的 VR 场景规格，其可重复的方法仍未得到充分探索。本研究评估了采用人生回顾体验量表（LREF）的可行性，以从人生回顾过程中记录的叙事材料中提出 VR 场景设计产物。研究对 8 位痴呆症患者进行了半结构化人生回顾访谈，采用显性内容分析进行编码，并以范·马能（Van Manen）的生活世界存在性维度作为敏感化视角，将编码映射至一个 S 层级抽象层级结构，包括 S0 场景情境、S1 背景、S2 情境几何、S3 基本几何与 S4 交互对象，并以方法学示例记录映射依据。编码成功映射至所有 S 层级，在每个可实例化层级（S1–S4）均生成了 VR 场景设计产物，其中 S4 与 S2 较为突出，而 S3 产物较少，提示人生回顾文本所激发的空间可供性信息有限。与儿童相关的情境编码常被归并于 S4 锚点之下，使 S4 的儿童编码数量增加，表明互动谈话可作为推导场景规格的有效真实来源。参与者报告称该过程本身即具有治疗价值。作者据此认为，通过 S 层级抽象层级结构进行编码与映射的 LREF 访谈，提供了一条从人生回顾叙事通往前瞻性 VR 场景设计产物的可追溯证据路径，支持了该方法的可行性。

---

## 814. Synthetic benchmarks for estimating the peak achievable performance of Moore Threads S80 and S70 accelerators

**arXiv ID:** 2612.37515 | [PDF](https://arxiv.org/pdf/2612.37515v1)

**作者:** Gang Yu `[一作]` (Lomonosov Moscow State University), Maxim A. Krivov `[通讯]` (Lomonosov Moscow State University)

**关键词:** `Performance` `Computational Efficiency` `Benchmark`

本文介绍了一个合成基准测试套件开发工作的初步成果，该套件旨在估算摩尔线程 MTT S80 和 S70 图形加速器的峰值可达性能，其目标是评估编译器、驱动程序以及配套 MUSA 软件生态系统的成熟度，而非解决具体的应用问题。该测试套件被划分为若干类别，涵盖整数运算、浮点计算、原子操作、三角函数以及与不同层级存储器的交互。由于 MUSA 与 CUDA 具有高度兼容性，相同的测试还分别在 NVIDIA GeForce 1080 Ti、GeForce 2080 Ti 和 GeForce 3090 加速器上独立运行以作对比。所开发测试的源代码已在一个项目代码仓库中公开发布。

---

## 815. Demographic Bias in Text-to-Image Generation: A Cross-Model Assessment of Occupational Stereotypes and Mitigation Strategies

**arXiv ID:** 2612.37735 | [PDF](https://arxiv.org/pdf/2612.37735v1)

**作者:** Adnan Faisal `[一作]` (Chittagong University of Engineering and Technology), Ajwad Abrar `[通讯]` (Islamic University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Prompt Engineering` `Vision Language Model` `Diffusion model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

本研究关注文本到图像（T2I）生成模型中的人口统计学偏差问题，尤其是与性别、年龄和种族相关的职业刻板印象的再现，提出了一个统一的框架，用于在四种T2I模型上进行偏差评估与缓解。作者基于420个职业提示词生成了84,000张图像，并利用DeepFace、FairFace和零样本CLIP对性别、年龄和种族表征进行评估，同时辅以人工验证。他们针对性别去偏评估了基于提示词和基于嵌入两类方法。基线结果显示男性存在显著过度表征，在所有提示条件下女性表征比例仅为6.9%至15.7%。在中性职业提示下，基于提示词的去偏方法成功将女性表征比例从5.3%–17.5%提升至41.5%–50.8%，在四种模型上将相对于性别均衡的平均绝对偏差降低了81%–98%。然而，带宗教条件的提示所产生的女性表征比例低于中性提示，凸显了上下文框架对生成人口统计特征的影响。作者进一步表明，整体性别均衡的改善并不必然消除特定职业层面的差异，这强调了开展具有文化敏感性的人口统计审计以及采取负责任的T2I评估实践的重要性。

---

## 816. CompSteer: Controllable Video Compositing via Spatiotemporal Interaction Maps

**arXiv ID:** 2612.37723 | [PDF](https://arxiv.org/pdf/2612.37723v1)

**作者:** Peiqing Yang `[一作]` (Nanyang Technological University), Chen Change Loy `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Image Harmonization` `Generation` `Data Synthesis` `Video` `Image` `Benchmark`

本文研究了视频合成这一难题——即将在不同条件下拍摄的前景与背景素材无缝融合——其核心在于显式建模前景与背景之间的双向光度交互：背景光照会影响前景的外观，而前景物体则会在背景上产生阴影、反射等效果。现有方法往往只关注单一方向的交互，或隐式依赖生成先验而缺乏显式的建模与控制。作者提出了CompSteer，一个用于时序一致视频合成的统一框架，其引入了名为时空交互图（spatiotemporal interaction map，SIM）的共享表示，这是一种连续取值图，用于刻画粗略合成结果在前景区域及其影响区域中需要改变的位置与程度。SIM承担两方面作用：一方面提供辅助监督以引导交互学习，同时保留无关内容；另一方面支持细粒度编辑，允许用户在生成后局部调整交互强度。作者从真实视频中构建了双向训练数据对，并建立了涵盖两个交互方向的真实场景基准，同时提出了基于证据、无需真值标注的评测协议。大量实验表明，CompSteer优于通用视频编辑模型和专用合成方法，并能够对合成结果实现细粒度控制。

---

## 817. Development and Validation of an Ex Vivo Porcine Uterine Model for Hysteroscopic Myomectomy

**arXiv ID:** 2612.37721 | [PDF](https://arxiv.org/pdf/2612.37721v1)

**作者:** Alejandro O. Chara `[一作]` (Vanderbilt University Medical Center), Lara F. Harvey `[通讯]` (Vanderbilt University Medical Center)

**关键词:** `Robotics` `Biomedical Data`

本研究构建了一种用于宫腔镜子宫肌瘤剔除术的离体猪子宫模型，该模型由猪胃、膀胱和子宫颈组装而成，并内置水凝胶模拟肌瘤，同时对其在解剖结构、宫腔镜下表现及生物力学真实性方面进行了评估，以评价其在手术培训与器械评价中的潜在应用价值。六名 attending 级妇科医师和两名专攻复杂良性妇科疾病的专科医师对该模型进行了外观观察和宫腔镜观察，并采用5点Likert量表完成了一份包含15个条目的问卷。多数术者在15个条目中的14个条目上表示同意或非常同意，其中12个条目获得一致同意；全部八名参与者均认为该模型真实再现了子宫解剖结构、宫腔的宫腔镜下外观、组织质地、组织对器械的反应以及肌瘤的硬度，而组织颜色的一致性最低，仅获8人中的4人认可。全部八名参与者均认为该模型对手术培训和器械评价具有实用价值。对四个模型进行生物力学测量，结果显示其中位尺寸为长6.68厘米、宽10.41厘米、前后径2.83厘米、壁厚1.60厘米，模型宽度大于已报道的人体子宫。在高应变条件下，肌瘤的中位杨氏模量为346千帕，子宫壁为210千帕，刚度比为1.65。尽管该模型在宽度和力学特性上与人体子宫存在差异，但专家评估结果支持其在宫腔镜子宫肌瘤剔除术培训和器械评价中的应用潜力。

---

## 818. Hitting is Nullstellensatz in disguise

**arXiv ID:** 2612.37676 | [PDF](https://arxiv.org/pdf/2612.37676v1)

**作者:** Grigorii Braulov `[一作]` (JetBrains Research), Alexander V. Smal `[通讯]` (JetBrains Research)

**关键词:** `Computational Complexity`

本文研究由 Filmus、Hirsch、Riazanov、Smal 和 Vinyals 提出的 Hitting 证明系统的证明复杂度；此前已知该系统可被树形 Resolution 拟多项式模拟、并被扩展 Frege 多项式模拟，但一个较弱的标准证明系统能否多项式模拟 Hitting 仍是开放问题。作者证明 Hitting 与带对偶变量的一元 Nullstellensatz 的一个片段是多项式等价的，并对相关的证明系统证明了类似的等价性。随后，作者研究了 Hitting 的加权变体，其中子立方体可携带不同类型的权重——符号、整数、非负有理数或任意有理数——并在 Cavalar、Göös、Riazanov、Sofronova 和 Sokolov 的一个结果（私人交流）的基础上，确定了这五个系统之间所有成对的多项式模拟关系；该结果表明带符号 Hitting 不能多项式模拟加权 Hitting。最后，本文考虑了用仿射子空间替代子立方体的 Hitting 变体，证明它可被树形 Res(⊕) 拟多项式模拟，并报告了 Yang 的一个结果，即该仿射子空间变体可被扩展 Frege 多项式模拟。

---

## 819. Frontier Models are Strong Closed-Loop Drivers

**arXiv ID:** 2612.37685 | [PDF](https://arxiv.org/pdf/2612.37685v1)

**作者:** Liangyu Zhong `[一作]` (Institute of Mathematics, Technical University of Berlin), Hanno Gottschalk `[通讯]` (Institute of Mathematics, Technical University of Berlin)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Agentic AI` `Image` `Text` `Multimodality` `Benchmark`

尽管近期前沿视觉-语言模型（VLM）在具身决策方面展现出潜力，但其在闭环驾驶中的能力仍在很大程度上未被探索。本工作系统性地评估了前沿通用型视觉-语言模型（如 GPT-6.2-Astra 和 Claude Fable 5.2）作为独立驾驶智能体的表现，未进行任何面向驾驶的微调或架构改动，仅通过自然语言接口将视觉观测与导航指令转换为目标速度和几何路径。在 CARLA 仿真器的 Bench2Drive 和 Fail2Drive 基准上的评估结果表明，这些通用型视觉-语言模型取得了与专用模型 SimLingo 相当的闭环驾驶性能，同时在陌生驾驶场景下表现出明显更强的泛化能力。此外，一个具有代表性的通用型视觉-语言模型在场景表征、相机配置和图像模态发生变化时仍能保持较强的驾驶性能，而在这些条件下 SimLingo 会出现显著的性能下降。对 GPT-6.2-Sol 的详细分析显示，其避碰能力显著强于 SimLingo，这一优势主要归因于通过反事实推演进行的纵向决策；然而，GPT-6.2-Sol 常因在障碍物和路口处长时间等待而无法完成路线。作者表明，显式的驾驶指令和具备行动者感知能力的推理可以在无需额外训练的情况下缓解这些失败，并在 GPT 与 Claude 系列模型上均观察到改进，最终确立前沿通用型视觉-语言模型作为具有稳健且自适应潜力的、可通过自然语言交互实现的有竞争力的闭环驾驶智能体的地位。

---

## 820. Unified Adversarial Discovery of Discrete and Continuous Symmetries

**arXiv ID:** 2612.37641 | [PDF](https://arxiv.org/pdf/2612.37641v1)

**作者:** Nikhil Khatri `[一作]` (University of Oxford), Stefan Zohren `[通讯]` (University of Oxford)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Adversarial Attack` `Generative Adversarial Network` `Image` `Point Cloud` `Physics Related`

了解数据的对称性能够赋予机器学习模型更强的归纳偏置、更高的样本效率以及更好的泛化能力，然而这类对称性无论是其群结构，还是其属于连续型还是离散型，往往都无法先验获知，因而必须直接从数据中加以发现。现有的发现方法，无论是对抗式的还是生成式的，都要求事先指定对称性的类型，或依赖用户提供的假设群。本工作提出了一个统一的对抗框架，能够在不对对称性类型施加任何先验的情况下，同时发现离散与连续对称性的李代数生成元；该框架通过一个可学习的软量化器来参数化生成元系数，其步长与锐度可在离散与连续情形之间平滑过渡。作者指出，纯粹的对抗目标无法将真实对称群与其任意子群区分开来，并通过一个由判别器门控的推离项解决了这一问题——该项使训练远离恒等变换，一旦对称性被接受即关闭。该方法在点云、粒子物理数据和旋转图像上成功恢复了循环群、连续旋转群以及洛伦兹群，并在旋转 MNIST 上生成的不变分类器性能优于现有的对称性发现方法。

---

## 821. Do LLM Debaters Mention the Votes That Change Their Answers?

**arXiv ID:** 2612.37633 | [PDF](https://arxiv.org/pdf/2612.37633v1)

**作者:** Yaroslav Rogoza `[一作]` `[通讯]`, Yaroslav Rogoza

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本研究考察语言模型在改变对哪个论点更具说服力的判断时，是否会提及那些影响其判断的投票。研究者让模型评审对499组论点各自进行三次独立评判，在获得二对一的分歧结果后，将持异议一方的决策分别重放八次（可见投票信息）和八次（不可见投票信息）；隐藏投票信息时切换率的相对下降幅度，可用来估计切换中必须依赖投票信息的最低比例。在三个模型上，这一上界比检测到同行引用的解释所占比例高出17.7至32.1个百分点，即便研究者明确询问是什么促使其改变判断、并将缺失标签计为提及，结果依然如此。在一项探索性对比中，当把相同的选择呈现为随机抽取而非投票时，DeepSeek和GLM的差距仍为正值，而Qwen的结果则无法得出定论。此外，在五个模型的872条考试回复中，Gemma在至少五分之四的推理轨迹中检测到了同行引用，但在来自相同回复的解释中，这一比例不足十分之一，表明模型内部实际处理的信息与其在解释中所报告的内容之间存在明显差异。

---

## 822. BR-Tax-Law: A Test Collection for Statutory Article Retrieval in Brazilian Portuguese

**arXiv ID:** 2612.37623 | [PDF](https://arxiv.org/pdf/2612.37623v1)

**作者:** Jayr Pereira `[一作]` (Universidade Federal do Cariri), Leandro Carísio Fernandes `[通讯]` (Câmara dos Deputados)

**关键词:** `Information Retrieval` `Retrieval` `Data-Centric Learning` `Text` `Benchmark`

本文提出了 BR-Tax-Law，一个面向巴西葡萄牙语税务问题检索法律条文的测试集合，它利用基于引文构建的"问题—条文"配对进行相关性评估，将巴西联邦税务局（Federal Revenue Service）官方指引中的问题与完整的法律条文语料库连接起来。该集合提供了三种主要的 qrels（相关性判断）配置——二元来源引文、分级的自动判断，以及经分层人工审核校准后的自动判断——并附有补充性人工标注，用于支持对上下文有用性和直接答案支持度的分析。作者从标注者一致性、概率校准、判断稳定性以及使用 BM25 和九种嵌入模型开展的检索实验等方面刻画了该集合。研究发现，排名最高的七个系统在三种 qrels 配置下保持了相同的 nDCG@10 排序，表明领先系统之间的相对排序在这些判断选择下是稳定的；同时，校准能够改进事件概率的估计，但并不总能提升相关性等级判断的一致性。该资源被视为评估葡萄牙语法律条文级检索、以及研究不同相关性判断方式对检索评估影响的一项贡献。

---

## 823. PipeKV: Low-Latency Inference for Flow-Matching Robot Policies via Progressive KV Refresh

**arXiv ID:** 2612.37657 | [PDF](https://arxiv.org/pdf/2612.37657v1)

**作者:** Di Wu `[一作]` (Southeast University), Zhiwei Feng `[通讯]` (Northeastern University)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `World Model` `Multimodality`

实时机器人操作需要快速的动作更新，而视觉-语言-动作（VLA）策略和世界-动作模型（WAM）的推理延迟限制了闭环响应能力。为解决这一问题，本文提出了PipeKV，一个渐进式键值（KV）刷新框架，它构建于一种解耦架构之上，包含条件主干网络与动作专家两部分，条件信息通过逐层的键值缓存进行传递。其核心机制在于：PipeKV利用历史KV缓存，在当前观测尚未被完全编码之前即启动动作专家，并逐步引入当前观测的KV缓存，从而使观测编码与多步动作生成在时间上重叠。为应对推理时使用历史与当前观测KV缓存混合（而训练时仅使用当前观测缓存）所导致的条件分布偏移，作者构造了时间上配对的观测，并生成阶段相关的混合KV条件。实验表明，PipeKV在LIBERO上结合π0.5达到96.45%的任务成功率，在RoboTwin 2.0上结合Fast-WAM达到91.06%，在将推理时间分别降低27.9%和26.6%的同时，性能与相应基线相当。真实机器人实验进一步表明，PipeKV可部署于物理机器人，能够在闭环中适应目标位置的变化，并在高度动态的环境中相比基线提升任务成功率。

---

## 824. Quality- and Difficulty-Aware Data Selection for Multilingual Extraction

**arXiv ID:** 2612.37620 | [PDF](https://arxiv.org/pdf/2612.37620v1)

**作者:** Duong Minh Le `[一作]` (Georgia Institute of Technology), Alan Ritter `[通讯]` (Georgia Institute of Technology)

**关键词:** `Computation and Language` `Data-Centric Learning` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text`

在翻译数据上进行训练被广泛用于提升模型的多语言能力，尤其是对低资源语言而言，但翻译数据中可能含有噪声，因此有效的数据筛选至关重要。数据质量指标虽然有助于识别噪声样本，却无法反映某个样本对学习的贡献程度，因此作者提出在筛选翻译数据时同时考虑数据质量与样本难度，并在抽取式任务中研究这一方法——此类任务的预测对象为词或短语，且必须严格对应输入文本。这类任务对翻译构成了特殊挑战：即使句子层面的翻译质量很高，标签标注在翻译后仍可能失效，而作者发现标准机器翻译指标无法捕捉此类错误，这促使他们采用以LLM作为评判者（LLM-as-a-judge）来评估的标签迁移准确率。通过在英文抽取任务及其20种语言的翻译版本上微调大语言模型来评估各种筛选策略，结果显示仅基于质量的筛选总体优于随机筛选，而在目标难度范围内进一步优先选择高质量样本则能在8个评测数据集上带来进一步提升。此外，即使在具备强大多语言能力的大语言模型上，在翻译数据上微调仍然是有益的，在8个数据集中的6个上优于少样本提示。

---

## 825. RAP: Resolution-Aware World-Model Planning via Error-Guided Early Stopping

**arXiv ID:** 2612.37619 | [PDF](https://arxiv.org/pdf/2612.37619v1)

**作者:** Bo Yan `[一作]` (University of Central Florida), Song Wang `[通讯]` (University of Central Florida)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `World Model` `Image`

世界模型规划器通过在固定数量的搜索轮次中迭代优化候选动作序列来选择机器人动作，但增加搜索轮次虽能持续降低预测的目标代价，实际执行的规划质量却可能随之退化。作者通过理论分析和受控误差注入实验表明，跨轮次持续存在的预测误差会系统性地偏向那些代价被低估的方案，从而将预测上的微小改进转化为实际执行中的损失。为解决这一问题，作者提出了分辨率感知规划（Resolution-Aware Planning，RAP）：当某一轮次的预测收益低于所估计的代价分辨率——即实际目标代价的期望改进降为零时所对应的预测收益阈值——便终止搜索。该分辨率通过将被执行规划的典型代价预测误差乘以一个在其他图像编码器族上标定的系数来估计，无需目标任务的成败标签或场景重置；此外，一种互补的进度检查机制在执行结果仅实现少量预测进展时进一步限制搜索。在四种世界模型和两种规划器上针对操作任务及录制的真实世界导航查询所进行的实验表明，在12项闭环预算测试中，RAP平均每次决策所需的世界模型评估次数减少29%，成功率与默认设置相当；在Meta-World Reach任务上，其成功率提升15.5个百分点，而所用模型评估次数仅为默认设置的43%。

---

## 826. Lower Bounds for the Weisfeiler--Leman Algorithm via Implicit Parity Systems

**arXiv ID:** 2612.37711 | [PDF](https://arxiv.org/pdf/2612.37711v1)

**作者:** Radu Curticapean `[一作]` (IT University Copenhagen), Tim Seppelt `[通讯]` (IT University Copenhagen)

**关键词:** `Computational Complexity` `Computational Efficiency` `Graph Neural Network` `Graph`

k维Weisfeiler-Leman算法（k-WL）是一种组合式启发式方法，最初为图同构问题而设计，并与逻辑、同态计数、线性规划、证明复杂度、代数复杂度以及机器学习等领域存在联系，本文研究其计算复杂性极限。作者通过一个基于隐式奇偶系统（即在F_2上以简洁方式表示的方程组系统）的统一框架，获得了若干新的下界。对于每一个固定的k ≥ 3，他们证明：判定两个给定图是否能被k-WL区分这一问题，无法在O(n^{k-1-ε})时间内无条件地求解（对任意ε > 0），这与经典上界O(n^{k+1} log n)几乎匹配。当k作为输入的一部分时，该问题被证明是EXPTIME完全的以及XP完全的。作者还证明了k-WL的迭代次数为Ω(n^{k-1})，改进了先前Ω(n^{k/2})的下界，并与最近得到的上界精确吻合。此外，他们在树宽至多为k的图类上，针对同态不可区分性的见证规模给出了近乎最优的下界2^{Ω(n^{k-1})}，而该类图已知可以刻画k-WL。其关键机制在于：对于每一个具有k个坐标分块的隐式奇偶系统，都可以构造出一对图，使得k-WL恰好模拟 underlying 方程组的单元传播过程，而这一单元传播过程足够通用，能够模拟任意计算。作者期望这一机制能在证明复杂度等领域得到进一步应用。

---

## 827. FuseSpec: Draft and Verify in Parallel with a Unified Model for Efficient Self-Speculative Decoding

**arXiv ID:** 2612.37709 | [PDF](https://arxiv.org/pdf/2612.37709v1)

**作者:** Marianne Arriola `[一作]`, Pavlo Molchanov `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

标准的投机解码方法通常依赖轻量级的辅助草稿模型，而其有限的能力会制约候选质量。为此，FuseSpec 被提出作为一种投机解码框架，它利用冻结的目标模型本身，在单次前向传播中同时完成对当前候选的验证和下一轮候选的起草，并通过一个 LoRA 适配器实现并行 token 起草。其核心洞察在于：起草过程中已经产生的特征（如草稿置信度）可以预测可能的接受长度，从而允许下一轮的临时起草与精确验证并行进行；一个轻量级的微型验证器根据这些特征估计 token 级别的接受概率，以指导前缀选择，从而在同一次前向传播中实现选择性的下一轮起草，而由精确的目标模型验证决定哪些 token 被提交，从而保持目标分布不变。在 SPEED-Bench 上对参数量从 8B 到 27B 的多个目标模型进行评估，FuseSpec 平均比 DSpark 快 30–51%，在 16K 上下文长度下解码速度快 46–79%，同时所需的额外参数减少 34–64%。

---

## 828. Prize-Collecting TSP below $3/2$

**arXiv ID:** 2612.37730 | [PDF](https://arxiv.org/pdf/2612.37730v1)

**作者:** Morteza Alimi `[一作]` `[通讯]` (University of Augsburg), Morteza Alimi (University of Augsburg)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究度量形式的奖品收集旅行商问题（PCTSP），其目标是使从出发点（仓库）出发的一条闭合回路的长度与未被访问顶点所产生罚金之和最小化，并提出如下问题：能否达到 3/2 的相对近似比？这一问题在此前的工作中仍未解决——Blauth、Klein 与 Nägele 得到了 1.599，Li 将其改进为 1.55576。作者给出了一个确定性多项式时间算法，其返回解的费用至多为自然割松弛最优值的 3/2 倍，并且该算法可以组合化实现，无需对 PCTSP 松弛求解。该方法通过原始-对偶增长构造一棵树，其预算与罚金成正比；用一条允许绕道来节省罚金的连接（join）来修正奇偶性；为树外的一个层状集族分配折扣；并将一个加倍的森林附加到该树与连接之上。关于带折扣连接的整数性定理使得所选连接可以与分数解进行比较。分析表明，树边的副本在亏格奇割上补充了 LP 解的一半，再结合阈值取整，该分析可把度量 TSP 中相对于子回路松弛的任意 (3/2−ε) 近似转化为 PCTSP 中相对于割松弛的 (3/2−ε³/16) 近似。这一 3/2 近似以及该归约已在 Lean 4 中被形式化验证；并且根据 Karlin、Klein 与 Oveis Gharan 的定理，PCTSP 与奖品收集乡村邮递问题由此均具有严格小于 3/2 的近似比与整数间隙。

---

## 829. LAST: Towards Unifying Voice Conversion and Speaker Anonymization Across Languages

**arXiv ID:** 2612.37696 | [PDF](https://arxiv.org/pdf/2612.37696v1)

**作者:** Yudong Li `[一作]` (Chinese University of Hong Kong), Zhizheng Wu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Sound` `Generation` `Data Synthesis` `Safty and Privacy` `Representation Learning` `Auto Encoder` `Audio`

本文聚焦于一个根本性张力：一方面需要有效地抑制说话人身份以减少源说话人信息的泄露，另一方面现有匿名化机制往往会损害模型对未见语言的泛化能力。说话人匿名化（SA）与语音转换（VC）是两种密切相关的说话人身份操纵形式，但目标各异——SA旨在使语音无法与源说话人关联，而VC则将语音转换为目标身份。作者观察到，若将匿名化朴素地引入VC，会导致对训练语言的过拟合；而SA中强烈的身份破坏操作则可能抹除语言学信息，同样引发过拟合。为化解这一张力，作者提出了LAST（语言无关说话人转换），将SA与VC重新表述为自监督的说话人转换问题，通过在与源说话人不相似的转换约束下构建自监督重建目标，促使模型在操纵说话人身份的同时，避免说话人转换与语言特定模式相互纠缠。该表述利用了SA与VC的互补作用，在减少源说话人信息泄露的同时，保持对训练中未出现语言的可懂度。在多种生成范式与自监督语音表征上的实验表明，LAST在提升VC与SA性能的同时，保持了对未见语言的强泛化能力。

---

## 830. Keep-In-Touch (KIT): Preserving Task-Critical Contact in Humanoid Loco-Manipulation Using Generated Human Video

**arXiv ID:** 2612.37691 | [PDF](https://arxiv.org/pdf/2612.37691v1)

**作者:** Hojune Kim `[一作]` (Stanford University), Mac Schwager `[通讯]` (Stanford University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Generation` `Data Synthesis` `Pose Estimation` `Optimization` `Reinforcement Learning` `World Model` `Video` `Image` `Multimodality`

为每一项新的人形机器人移动操作任务都录制人类演示代价高昂；虽然视频模型能够从一张图像和一条指令生成演示，但三维重建与重定向中的误差会使手部偏离演示中的接触位置，从而迫使策略重新摸索如何抓取每个物体。作者提出了Keep-In-Touch（KIT）方法，它在生成的演示中标注身体与物体及地面接触的时间和位置，并利用这些相同的接触信息来引导三维人体重建、向具备灵巧手的人形机器人进行重定向，以及通过机器人与多物体的可微世界模型进行策略学习。在三个仅由一段生成视频学习的多物体任务上，KIT取得了83.8%–92.5%的成功率，重定向后的手部在超过99%的评估手部帧中满足参考的接近度与穿透判据。在行李箱任务上，使用KIT参考与OmniRetarget参考训练的策略均能在98.1%的试验中完成搬运，但只有92.5%和17.2%分别能复现演示中的抓取方式，这表明仅凭搬运成功可能掩盖抓取保真度上的巨大差异。移除训练中的接触监督会降低所有三个任务的成功率，而KIT平均每个策略仅需2.7个GPU小时；在相同仿真步数下，PPO在测试中无法完成任何搬运，而在修改设置的延长训练中，PPO需要经过10至18倍的步数才首次在验证中完成两个物体的搬运。所有三个任务均在真实的宇树G1人形机器人上得到演示。

---

## 831. Arguing about Responsibility: Defeasible Responsibility Attribution in Probabilistic Multiagent Systems with Imperfect Information

**arXiv ID:** 2612.37674 | [PDF](https://arxiv.org/pdf/2612.37674v1)

**作者:** Chunyan Mu `[一作]` (University of Aberdeen), Nir Oren `[通讯]` (University of Aberdeen)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Optimization` `Agentic AI` `Reinforcement Learning`

本文研究了在智能体可能拥有不同信息的概率性多智能体系统中应如何进行责任归因，主张仅凭因果贡献并不充分，因为对某一不良结果作出同等贡献的两个智能体，可能因其各自感知到的内容不同而应承担不同的责任判定。作者在有 imperfect information（不完全信息）的并发随机博弈中引入智能体感知记录来研究责任问题，将因果贡献——通过一种 Shapley 式的反事实度量应用于策略以及应用于某一实现运行中的单个行为——与可责性区分开来；后者由一位外部裁决者以可废止方式确定，该裁决者观察运行过程及被恢复的记录，但不观察智能体的传感器，从而在每个决策点上评估因果性、过错（是否存在可预见的更安全行为）以及可预见性。相互冲突的记录会引出不同的替代情形，从而产生"有责任""有争议"或"无责任"的判定；在关于记录的一定条件下，该判定是可靠的，最优行为永远不会带来责任，且智能体有保留记录的动机。在计算方面，过错评估可归约为部分可观测马尔可夫决策过程（POMDP），贡献评估可归约为分布式 POMDP，但当感知声明不受限制时，即便对于单步运行，判定责任也已是 coNP-完全或 NP-完全问题。

---

## 832. Single-Site Glauber Dynamics Samples Solutions of Random $k$-SAT up to Reconstruction

**arXiv ID:** 2612.37672 | [PDF](https://arxiv.org/pdf/2612.37672v1)

**作者:** Chunyang Wang `[一作]` (National Institute of Informatics), Yiyao Zhang `[通讯]` (State Key Laboratory for Novel Software Technology, New Cornerstone Science Laboratory, Nanjing University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文提出了一种高效算法，可在重构阈值（reconstruction threshold）以下对随机 k-SAT 实例的解进行近似均匀采样。对于每一个充分大的固定 k，以及每一个低于重构阈值的固定子句密度——该阈值最近由 Wang、Yin、Yu 和 Zhang（2026）确定为 α_rec(k) = (2^k/k)(ln k + ln ln k + γ_* + o_k(1))，其中 γ_* ≈ 0.871——该算法的运行时间为 n 与 1/ε 的多项式，其中 ε 为总变差误差。其关键机制在于证明：随着公式规模的不断增长，单点 Glauber 动力学能够追踪平衡态分布——从独立的公平比特出发，逐条插入子句，每次插入后进行固定轮数的 Glauber 更新；以公式的随机性为条件下，以高概率存在一条单轨迹，在总变差距离意义下追踪每一个后续前缀公式的均匀解分布。一个核心的技术难点在于，增加一条子句可能使即使是精确的样本也落到新的支撑集之外，因此作者发展了一个关于条件化后混合性质的一般性准则，它将 Dirichlet 形式的弱比较与一个方向性弱 Poincaré 不等式（用于控制条件化下均值的变化）结合起来。

---

## 833. About Them, Without Them: Understanding Third-Party Privacy in LLM-Based Conversational Agents

**arXiv ID:** 2612.37647 | [PDF](https://arxiv.org/pdf/2612.37647v1)

**作者:** Dimitri Staufer `[一作]` (Technische Universität Berlin), Kirsten Morehouse `[通讯]` (Columbia University)

**关键词:** `Computers and Society` `Safty and Privacy` `Classification` `Transformer` `Large Language Model` `Text`

与基于大语言模型的对话智能体的交互中，经常会提及那些并未发出请求、甚至不知晓交互已经发生的个体——作者将其称为"对话第三方"（conversational third parties，CTPs）。为系统研究CTP如何在用户消息中出现以及为何出现，作者提出了DRIP这一分类体系，从四个维度对涉及CTP的消息进行归类：领域（Domain，即请求所处的社会情境，如法律或财务）、指涉对象（Referent，即所讨论的CTP类型，如具名的他人或虚构角色）、可识别性（Identifiability，即CTP被识别的难易程度）以及目的（Purpose，即要求智能体完成的任务，如编辑或转换材料）。作者构建了一条筛选消息中的CTP并沿上述维度进行标注的流程，并将其应用于WildChat-4.8M数据集，在筛选出的308,962条消息中将65%（200,829条）判定为涉及CTP，并发现超过370,000条可直接识别的CTP指涉对象标注。分析显示，DRIP的各子类别之间存在共变关系——例如，讨论CTP的方式与原因往往取决于指涉对象的类型——这表明隐私侵害及其他危害更可能集中于分类体系中的某些特定交叉区域，而非均匀分布。作者通过考察来自高风险交叉区域的真实WildChat消息对此加以说明，并主张对对话智能体进行评估与治理时，必须超越发出请求的用户，关注那些被讨论却不在场的个体；DRIP为识别此类情形提供了一套共同语汇，并可据此将保护措施导向这些个体。

---

## 834. Evidence Grounding Without the Global Caution Shortcut

**arXiv ID:** 2612.37616 | [PDF](https://arxiv.org/pdf/2612.37616v1)

**作者:** Leiyue Chen `[一作]`, Kanchan Sarkar `[通讯]` (Indian Institute of Technology Bombay)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Contrastive Learning` `Text` `Benchmark`

在最小对（minimal pairs）数据上进行有监督微调，无法可靠地教会语言模型在有证据时作答、无证据时弃答：模型仍会拒答本可回答的问题，同时又漏掉本应弃答的情形。在三种7B骨干模型上，作者将这一失败归因于交叉熵训练中由共享上下文梯度所引发的全局"谨慎捷径"（caution shortcut），并表明对内排序（within-pair ranking）能够通过分散问题基线来消除该捷径。他们提出了WITNESS方法，该方法对第0步似然进行分解，在保留答案学习的同时，以1倍的显存开销将逐点门控替换为反事实与跨问题池化。在三个随机种子上的评估中，与校准后的交叉熵、Seed-42 DPO、GRPO、探针方法、全参数微调以及一个14B模型相比，WITNESS将多跳拒答减少了5–9倍，并显著提升了低误报率下的召回率——例如将Daily-Unk的TPR@5%从35.3%提高到50.6%，在7:1的MuSiQue上提升8.2个百分点——代价是在1:1的SQuAD 2.0上损失0.7–1.2个百分点的AUROC（或6.3–6.5个百分点的TPR@10%），而这一权衡在15:1的比例下即消失。

---

## 835. Speak, Plan, Switch: A Benchmark and Interactive Agent Harness for Acting on Evolving User Intent

**arXiv ID:** 2612.37610 | [PDF](https://arxiv.org/pdf/2612.37610v1)

**作者:** Geyi Fan `[一作]` (Tsinghua University), Yansong Tang `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Vision-Language-Action Model` `Audio` `Multimodality`

与通过语音修正正在执行任务的用户进行交互的机器人，必须从先前动作所留下的状态出发进行规划，并在不重置环境的情况下切换任务，然而现有的视觉-语言-动作（VLA）任务切换方法通常缺乏语音交互能力，而基于音频条件的机器人系统则仍然难以兼顾交互历史与物理约束。为解决这一问题，作者提出了Talk2Switch基准，它包含用于非重置任务切换的LIBERO-Goal-Switch和用于语音交互的Audio-Switch，并给出两项评价指标：指令成功率（Instr. SR），用于衡量修正后的目标是否达成且所有指定的执行约束是否得到满足；以及交互成功率（Inter. SR），用于衡量是否做出了正确的任务管理动作或是否恰当回应了语音请求。作者进一步提出SHINE（面向交互与非重置执行的场景记忆框架），这是一种交互式智能体框架，其措辞、规划、验证与恢复等智能体使用角色专属提示词和共享的按时间索引的场景记忆来引导VLA执行器，并开发了一种递归自我改进（RSI）流程，通过失败反馈优化演示数据的收集，使VLA执行器适应非重置任务切换。在使用经过微调的π₀.₅执行器时，SHINE在LIBERO-Goal-Switch上将Instr. SR相对原始π₀.₅绝对提升了63.83%，在Audio-Switch上相对ASR+Agent基线在语音交互方面将Inter. SR绝对提升了41.19%。

---

## 836. Is Holm Correction the New "Delve"? Tracing AI Influence on Research Design in ICLR Submissions

**arXiv ID:** 2612.37726 | [PDF](https://arxiv.org/pdf/2612.37726v1)

**作者:** Mona Schirmer `[一作]` (New York University), Michael Muthukrishna `[通讯]` (New York University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Large Language Model` `Text`

本研究通过从2017年至2027年间提交至ICLR的全部10万篇论文中抽取研究思路（涵盖问题、方法与评估），考察大语言模型在多大程度上已经影响了人类研究者的选择，并追踪研究者用于解决技术难题的工具包随时间的演化情况。作者报告了一项令人意外的发现：诸如Holm校正这类已有数十年历史的统计方法在2027年出现的激增，与智能体框架（agent harnesses）等近期突破方法的激增同样陡峭。然而，与往年激增工具中99%均可追溯至某篇使其流行起来的近期论文不同，2027年有30%的工具无法追溯到任何近期论文，这表明它们是由大语言模型推荐的。此外，那些并非源自近期工作的28种工具，在其中10%使用它们的论文中被作为核心贡献加以呈现。这些发现表明，大语言模型已经对评估实践产生了重大影响，并开始塑造新方法的设计。

---

## 837. FARM: Cost-Effective Compiler Bug Detection via Agentic Reasoning and CPU Co-Allocation

**arXiv ID:** 2612.37731 | [PDF](https://arxiv.org/pdf/2612.37731v1)

**作者:** Zhiyang Chen `[一作]` (ETH Zurich), Zhendong Su `[通讯]` (ETH Zurich)

**关键词:** `Programming Languages` `AI Code Assistant` `Computational Efficiency` `Anomaly Detection` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

LLM 编码智能体在编译器错误代码（wrong-code）测试中已展现出潜力——此类缺陷指一个不含未定义行为的确定性 C 程序在 -O0 与 -O3 下产生不同输出；然而，若通过 CPU 卸载（offloading）朴素地扩展这类智能体，会出现一种吞吐量悖论：CPU 卸载虽大幅降低了 token 成本并使候选数量增至 3.6 倍，但其发现的不同有效缺陷反而少于独立运行的 Claude Code，因为缺陷有效率从 68% 骤降至 22%。作者指出，该悖论源于昂贵的 LLM 会动态编写新的测试生成器，而 CPU 执行则充当一项不可或缺的物理校验，但由于未定义行为的存在，其反馈稀疏、滞后且含噪。为解决这一两级编排问题，他们提出了 FARM——一个解耦的编译器测试框架，融合了软倍增 Thompson 采样、有效性门控调度、事件触发式构建器回调以及四级惰性在线去重。在 28 组配对的双评分者 GCC 运行中，解耦的短上下文执行相比独立运行的 Claude Code 始终将单次运行的 LLM 成本降低 42%–47%；在一项 16 次运行的端到端对比中，采用精确单提交二分定位的 2 工作进程 FARM 在平均产出、跨运行缺陷并集以及每个有效缺陷成本（2.84 美元，而独立 Claude Code 为 13.16 美元）方面均优于其他所有实验组，不过作者也指出小样本下的方差仍然较大。在整个项目期间，这些智能体提交了 218 份真实世界缺陷报告，覆盖多个工具链，其中包括 107 份 GCC 错误代码报告（87 份已确认，36 份已修复）、71 份 LLVM 报告（44 份已确认，15 份已修复），以及分布在 Solidity 编译器、SMT 求解器和形式化验证 C 编译器 CompCert 中的 40 份报告（2 份已修复），累计确认 156 份、修复 68 份。

---

## 838. AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation

**arXiv ID:** 2612.37602 | [PDF](https://arxiv.org/pdf/2612.37602v1)

**作者:** Wangyu Feng `[一作]` (Yale), Yilun Zhao `[通讯]` (Yale)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Benchmark` `Physics Related`

AlienLab 是一个基准测试，旨在评估 AI 智能体能否通过自主实验发现新的科学定律，它包含 116 个光线追踪的三维实验室环境，这些环境依据大学水平的物理、化学、生物和地球科学实验构建而成，共形成 348 个实例。每个实例会将一到三条现实世界的定律替换为智能体未知而评估者知晓的"外星定律"，智能体必须通过操作仪器并观察图像中的视觉结果来发现这些定律，从而模拟真实的实验室实践。与仅评估预测准确率的基准不同，AlienLab 要求所发现的定律必须得到"实证支撑"：智能体提出的假设必须能够预测保留的测试样本，并且要由智能体自身的实验加以支持，只有当智能体为每一条外星定律都提供了实证依据、且未声称实验室中实际并未出现的任何变化时，一次尝试才算完成。对 20 个模型的评估显示，专有模型与开放权重模型之间存在巨大差距，GPT-6.3-Astra 完成了 80.2% 的实例，而表现最好的开放权重模型 DeepSeek-V4.1-Flash-1214 仅为 14.7%。误差分析与控制实验表明，开放权重模型常常误读其视觉观察结果，并声称实验室中并不存在的变化；而测试时扩展实验则显示，增加推理投入对所有受测模型均有益。这些发现为开发能够通过自主实验发现新科学定律的 AI 科学家提供了有益启示。

---

## 839. Shape from Radar: Panoramic Point Splatting for 3D Geometry and Novel Views from Rotating mmWave Radar Apertures

**arXiv ID:** 2612.37699 | [PDF](https://arxiv.org/pdf/2612.37699v1)

**作者:** Adnan Armouti `[一作]` (Cornell Tech), Rajalakshmi Nandakumar `[通讯]` (Cornell Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Generation` `Data Synthesis` `Optimization` `Gaussian Splatting` `Point Cloud`

前视毫米波雷达部署仅从少数角度观测场景，记录稀疏的镜面回波，且无法解析几何结构；而旋转雷达孔径可记录数百个360度视角。现有的可微雷达渲染器虽能合成新视角与几何结构，但仅渲染实值功率，忽略了旋转孔径的相位相干性与成像过程；而信号处理方法虽能恢复几何结构，却无法合成新视角。作者提出了全景点溅射（Panoramic Point Splatting, PPS），这是一种为旋转孔径协同设计的可微渲染器，它通过雷达自身的成像过程渲染有向点的复数回波，并在所有旋转角度上拟合其位置、法向和材质；由于渲染过程遵循雷达的采集方式，拟合过程会促使点向产生这些回波的散射体移动，从而同时提升雷达重建与几何重建的质量。为高效拟合数百个旋转视角，PPS仅将每个点溅射到聚焦使其紧凑的方位波束和距离单元中。在428个留出视角上，PPS的距离-方位相关性达到0.579，而可微渲染器最高仅为0.458。在来自两种雷达的42个序列上，其倒角距离为29.0/24.7厘米，而先前渲染器为131.2/132.9厘米，反投影方法为40.5/37.6厘米。

---

## 840. Learning Conditional and Joint Transmitter Placement from City Maps

**arXiv ID:** 2612.37681 | [PDF](https://arxiv.org/pdf/2612.37681v1)

**作者:** Çağkan Yapar `[一作]` `[通讯]`, Çağkan Yapar

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Image`

本文研究发射机部署问题。该问题通常由搜索方法求解——从经典优化方法到强化学习方法——这些方法针对每一幅新地图都需要在大量候选部署方案上评估传播模型。作者则转而训练神经网络，直接从城市地图出发部署相互作用的发射机，对于新地图只需对少量候选方案进行排序，无需搜索。他们研究了两种场景：条件部署，即在已知无线电地图的情况下在现有发射机旁新增一个发射机；以及两个发射机的联合部署。作者利用60,000幅城市地图，通过结合学习得到的传播模型进行穷举搜索，在覆盖、信干噪比和容量目标下给出最优参考部署方案。对于条件部署，预测每个站点的目标值可达到最优值的98.6%。联合部署的候选配对数量过多，无法直接预测，但作者发现每个站点都有一个值，定义为包含该站点的任意配对中的最优目标值；预测这些逐站点值，并将排名最高的站点与条件部署模型提出的伙伴配对，在仅进行一次传播模型评估时可达最优值的97.6%，在平均86次评估时可达99.1%，而平均表现更好的定时网格搜索所需时间至少是其八倍。作者据此得出结论：相互作用的发射机可以仅凭城市地图以少量传播模型评估实现接近最优的部署。

---

## 841. OTLA: Weighted Layer Alignment via Optimal Transport for Model Transfer Across Depths

**arXiv ID:** 2612.37670 | [PDF](https://arxiv.org/pdf/2612.37670v1)

**作者:** Lorenzo Benedetti `[一作]` (University of Florence), Andrew D. Bagdanov `[通讯]` (University of Florence)

**关键词:** `Machine Learning` `Compression` `Domain Adaptation` `Knowledge Distillation` `Transformer` `Large Language Model` `Image` `Text`

本工作研究了当模型深度不同时，如何将任务向量（即微调模型权重与预训练模型权重之间的逐层差异）从源架构迁移到目标架构这一难题；在这一设定下，现有的再基座化（re-basin）方法需要预先定义层间对应关系。作者提出了最优传输层对齐方法（Optimal Transport Layer Alignment，OTLA），这是一种无需训练的方法，它将层对应关系的估计建模为一个松弛的最优传输问题，通过分配对应权重，使每个目标层能够融合来自多个源层的表征与任务向量。其传输代价将基于中心核对齐（CKA）度量的表征差异性与相对深度先验相结合，而松弛的边缘约束则允许源层与目标层之间具有不相等的贡献。OTLA 在视觉与语言模型中均可支持模型深度的扩展与压缩，且无需修改源架构或进行额外微调，仅依赖一个小型的无标签校准集。在八项视觉任务、三种规模的视觉 Transformer 以及扩展与压缩两种设定下，OTLA 与现有再基座化方法结合使用时均取得了最高的平均准确率；在 Qwen2.5 上，它在扩展与压缩两种设定下均提升了全部四项 IFEval 指标。

---

## 842. Certainly Rational? What LLM Uncertainty Quantification Can Reveal in Strategic Games

**arXiv ID:** 2612.37656 | [PDF](https://arxiv.org/pdf/2612.37656v1)

**作者:** Dylan Bouchard `[一作]`, Huiwen Hu `[通讯]`

**关键词:** `Computer Science and Game Theory` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本研究考察在博弈论情境下大语言模型进行策略决策时，不确定性量化方法能够揭示有关个体理性与集体结果的何种信息。作者评估了三种不确定性量化方法——自一致性（self-consistency）、反思性评估（reflexive assessment）和词元概率（token-probabilities），覆盖九个经典博弈族和五个开放权重的大语言模型。研究发现，策略空间中的自一致性是对针对特定对手策略的最优反应的一个强预测指标，其平均AUROC达到0.89；在单轮博弈中，它还能以平均0.81的AUROC预测两名玩家是否达到纳什均衡；在重复博弈中，这一预测能力从第一轮的0.82提升至第五轮的0.89。然而，在共同价值拍卖中，自一致性与信息之间的关系更为微妙：信息劣势的竞价者比信息优势的竞价者表现出更高的自一致性，而提供额外的公共信号会进一步降低自一致性，这表明更高的自一致性并不必然反映信息优势。尽管如此，在信息条件相同的大语言模型竞价者之间，自一致性仍能预测竞价者是否正确估计了拍卖品的期望价值，平均AUROC为0.88。总体而言，研究结果表明，大语言模型的不确定性信号既能揭示个体理性，也能揭示集体策略结果，但同时提醒人们，较高的自一致性未必对应更优的信息地位。

---

## 843. ReSyst: Model-Agnostic Systematic Coded Inference with Generalized Reed-Solomon Decoding

**arXiv ID:** 2612.37644 | [PDF](https://arxiv.org/pdf/2612.37644v1)

**作者:** Ramy E. Ali `[一作]` `[通讯]` (University of Southern California), Ramy E. Ali (University of Southern California)

**关键词:** `Information Theory` `Computational Efficiency` `Optimization` `Audio`

该论文研究了预测服务系统所面临的挑战：即便存在拖尾（straggling）工作节点，或因硬件故障、恶意行为而产生错误预测，系统仍需及时返回准确的预测结果。复制（replication）方法通过对每个查询使用 S+2E+1 份副本来容忍 S 个拖尾节点和 E 个拜占庭节点；而编码推理则通过发送查询的组合来减少所需工作节点数量，但对于非线性模型，在组合输入上的预测结果与各个单独预测的组合并不一致。针对这一编码失配问题，已有方法包括学习式奇偶模型（ParM），它需要针对每个部署的模型单独训练，且只能处理拖尾节点；以及与模型无关的 ApproxIFER，它使用 Berrut 有理插值进行编码，并为每个输出拟合一个有理函数，在 E>0 时需要 2(K+E)+S 个工作节点。作者主要的理论贡献是证明了 Berrut 码在任意互异节点处即为广义里德-所罗门（Reed-Solomon）码，从而可以从 K+2E+S 个工作节点中精确恢复仿射模型的预测结果——比 ApproxIFER 少 K 个节点——并且对所有输出只需一个错误定位器。作者提出的方案 ReSyst 将查询发送给系统节点，并向奇偶节点发送略有偏移的编码查询（系统节点数至少为 2K），以将编码失配控制在较小范围内。作者还证明，使用节点数少于复制方法的与模型无关方案，无法使利普希茨模型上的最坏情况误差任意小。在实验方面，当使用 12 个查询和两个随机位置的高斯故障时，采用 24 个工作节点的 ReSyst 在所有任务上比采用 28 个工作节点的 ApproxIFER 基线高出 2.8–27.1 个百分点；在一项语音任务中使用 28 个工作节点时，作者的编码与重构方法相比 ApproxIFER 带来 28.3 个百分点的提升，远超仅依靠其错误定位器所带来的 3.3 个百分点增益，这表明准确的错误定位无法弥补较大的编码失配。

---

## 844. Camsistency: Consistent Multi-Trajectory Video Re-Rendering via Training-Free Attention Routing

**arXiv ID:** 2612.37715 | [PDF](https://arxiv.org/pdf/2612.37715v1)

**作者:** Gal Fiebelman `[一作]` (Amazon Prime Video), Sagie Benaim `[通讯]` (Amazon Prime Video)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Video`

由相机控制的视频扩散模型能够沿新的相机轨迹重新渲染动态场景的单目视频，但当独立生成多条轨迹时，输入视频中不可见的未观测区域往往会出现视角不一致的问题。现有方法要么依赖稀缺的多视角视频数据进行训练，要么借助容易出错的深度估计对视角进行扭曲变换。Camsistency 是一个无需训练的框架，它避免在骨干网络中额外引入几何估计，转而利用模型注意力机制中已隐含的几何对应关系。其核心洞见在于：冻结的相机控制模型的注意力能够自然地区分未观测内容与已观测内容，并在先前生成的视角之间定位对应的内容；一个接地门控模块（grounding gate）用于检测每个新视角中的未观测 token，而跨视角注意力路由仅将这些 token 的内容与先前生成的视角对齐，同时保持已观测区域与输入视频的一致性。在来自两个模型族的三种骨干网络上，Camsistency 将未观测区域中视角间匹配像素的比例最高提升了 2.8 倍，优于通过显式几何来强制一致性的方法，并将这些区域中 4D 重建的留出集 PSNR 最高提升了 4.2 dB。

---

## 845. Approximate Covering and Packing in Polymatroids

**arXiv ID:** 2612.37601 | [PDF](https://arxiv.org/pdf/2612.37601v1)

**作者:** Kristóf Bérczi `[一作]` (Eötvös Loránd University), R. Ravi `[通讯]` (Carnegie Mellon University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究拟阵（polymatroid，多拟阵/多面拟阵）中的近似覆盖与 Packing（填充）问题，是对"用公共独立集覆盖多个拟阵共享的地集"这一问题的一般化。Aharoni、Berger、Guo 和 Kotlar 此前以非构造性方式证明，d 个拟阵共享的地集 E 可以用 (2d−1)·max χ(M_i) 个公共独立集来覆盖，其中 χ(M_i) 是每个拟阵可高效计算的覆盖数；Arndt、Moseley、Pruhs、Swamy 和 Zlatin 最近给出了一个多项式时间算法，可实现 d(d−1)·max χ(M_i) 个集合的覆盖。作者将其推广到一个更一般的情形：用 f 的独立集覆盖 d-拟阵 f 的地集。他们给出了一个构造性的指数时间局部搜索算法，产生 (2d−1)·χ°(f) 个独立集的覆盖，其中 χ°(f) 是新引入的覆盖数下界；并给出了一个多项式时间的 push-relabel（推进-重标号）算法，产生 (4d−2)·χ°(f) 个独立集的覆盖。对于 d-拟阵中的填充问题，他们给出了一个多项式时间算法，输出 ⌊κ°(f)/d⌋ 个生成元，其中 κ°(f) 是互不相交生成元数量的上界；据作者指出，这是该问题的第一个近似保证，其近似因子仅依赖于最大的单元素值，而非拟阵的秩。

---

## 846. DeepSWE-Pro: Can Coding Agents Complete Long-Horizon Tasks with Interdependent Requirements?

**arXiv ID:** 2612.37611 | [PDF](https://arxiv.org/pdf/2612.37611v1)

**作者:** Yuanyi Wang `[一作]` (InfiX.ai), Hongxia Yang† `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Benchmark`

DeepSWE-Pro 是一个长周期软件工程基准，它在 DeepSWE 的基础上加以扩展，纳入了以相互依赖需求为核心的、更具挑战性的仓库级任务，共包含分布于 94 个代码仓库、涵盖 22 种编程语言的 227 个原创任务。该研究问题考察编码智能体满足相互依赖需求的能力如何随工程难度要求和任务结构而变化，以及在智能体通过多数功能性检查的情况下，哪些需求仍未被满足。该基准通过一条迭代式构建流水线生成，融合了自动生成的、人工审核的以及基于执行的验证三种方式；每个任务均包含一份附有澄清上下文的原始需求说明、一个专门构建的执行环境，以及可区分"需求级完成"与"严格任务成功"的细粒度行为验证器。任务通过五个工程难度维度和六项刻画功能范围、依赖结构与共享约束的结构化指标进行特征描述。与 DeepSWE 相比，DeepSWE-Pro 具有更广的功能范围（8.95 对 6.98 个单元）和更深的依赖深度（5.17 对 2.98 个单元）；在将功能范围标准化为 7–10 个单元的任务子集后，DeepSWE-Pro 在五个难度维度上均显示出更高比例的任务被评定为最高难度等级，且由至少四个单元构成的依赖链的平均覆盖率更高（73.07% 对 17.01%）。在统一的智能体框架下，九个前沿模型的 pass@1 最高为 49.78%；在功能范围相当的情况下，全部九个模型在高算法推理需求任务上的解决率均更低，不过这些解决率并未随依赖深度的增加而一致下降。验证结果与智能体轨迹揭示出这样一类情形：补丁虽然通过了针对单个行为的检查，但当这些行为相互作用时却违反了共享约束。该基准、验证器及容器镜像均已公开发布，以支持可复现的评估。

---

## 847. Generalized $k$-server is competitive on arbitrary metrics

**arXiv ID:** 2612.37671 | [PDF](https://arxiv.org/pdf/2612.37671v1)

**作者:** Marcin Bienkowski `[一作]` `[通讯]` (University of Wroclaw), Marcin Bienkowski (University of Wroclaw)

**关键词:** `Data Structures and Algorithms` `Optimization`

广义k服务器问题涉及k个服务器，每个服务器在各自的度量空间中移动，其中一次请求由每个空间中的一个点组成，当某个服务器到达其所在空间中被请求的点时该请求即被服务，目标是最小化所有服务器移动的总距离。作者证明，对于任意的k以及任意的度量空间选取，都存在一个确定性在线算法，其竞争比仅依赖于k。此前，对于任意度量空间的此类结果仅在k = 2时已知（Sitters和Stougie，J. ACM 2006），而对于加权k服务器问题这一特殊情形，k = 3时也已获知（Faghfoor Maghrebi和Zhang，2026）。

---

## 848. Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection

**arXiv ID:** 2612.37660 | [PDF](https://arxiv.org/pdf/2612.37660v1)

**作者:** Ahmed Mujtaba `[一作]` (Silicon Austria Labs), Radu Prodan `[通讯]` (University of Innsbruck)

**关键词:** `Machine Learning` `Federated Learning` `Knowledge Distillation` `Computational Efficiency` `Anomaly Detection`

联邦蒸馏通过在共享代理数据集上交换软标签，实现异构客户端模型之间的协同学习；然而，一些先进方法采用密度比估计器来学习各客户端的数据分布并过滤分布外（OOD）代理样本，这类方法引入了分布学习阶段，其计算开销随样本数量从线性增长至立方级增长，使资源受限的边缘平台负担过重。为解决这一问题，作者提出了 Fed-OOD，该方法用事后（post-hoc）OOD 检测替代分布学习阶段，通过复用各客户端自身的输出来过滤代理数据，从而降低过滤开销。在不同的模型初始化方式以及极端的数据与模型异构性条件下，与基线方法相比，Fed-OOD 在 20 种设置中的 14 种取得了最优性能；在 NVIDIA Jetson AGX Orin 上的设备端性能分析表明，Fed-OOD 过滤所消耗的计算资源显著少于密度比估计器。作者据此得出结论：Fed-OOD 是一种适用于边缘平台的轻量级框架，能够在异构边缘环境中保持具有竞争力的蒸馏性能。

---

## 849. Out of View, Still in Motion: Dynamic Entity Re-entry in Video World Models

**arXiv ID:** 2612.37707 | [PDF](https://arxiv.org/pdf/2612.37707v1)

**作者:** Yansong Zhu `[一作]` (LynnReal AI), Weijie Ma `[通讯]` (LynnReal AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Object Tracking` `Segmentation` `Transformer` `Diffusion model` `Flow-based Model` `World Model` `Video` `Text` `Multimodality`

在视频世界模型中，当演化实体离开视野后又重新出现时，长时程动态记忆仍然是一个难题，而现有的记忆评价指标往往对不同的恢复失败情形给出相近的分数。为解决这一问题，本文提出了一种阶段感知的评测协议，分别度量实体重现、身份一致性与重入后的时序稳定性，揭示出即便可以获取完整的观测历史，恢复失败依然普遍存在。受控实验表明，基于实体区域的加权训练能够增强身份恢复，而随机采样校正可以改善时序匹配，但要选择性地施加这些干预，就需要在去噪过程中获得实体定位，而此时中间预测仍是含噪的潜表示，若借助基于RGB的分割来获取区域，则需要额外的中间解码与分割调用。这些发现促使我们提出ReentryMem——一个自定位框架，它通过模型内部的文本交叉注意力直接从含噪视频潜变量中识别实体区域，在训练阶段引导实体加权的流匹配，在推理阶段实施带重加噪的局部过冲，且无需额外的记忆模块或架构改动。在两种视频骨干网络上的实验表明，ReentryMem将主体一致性从0.8204提升至0.8378，将时序一致性匹配从0.9154提升至0.9318；在块因果注意力下，时序一致性匹配从0.8506提升至0.9116，定性结果进一步展示了其对多实体、场景交互以及背景变化的适用性。

---

## 850. VoxWM: A Self-Evolving Voxel World Model

**arXiv ID:** 2612.37697 | [PDF](https://arxiv.org/pdf/2612.37697v1)

**作者:** Xingjian Tian `[一作]` (Tsinghua University), Xinhao Huang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Autonomous Driving` `World Model` `Image` `Video` `Multimodality` `Benchmark`

交互式世界模型在同时实现无界空间持久性、忠实编辑、自主动态演化和无漂移观测方面面临挑战，因为现有的视频生成与耦合三维状态流水线往往将有界的推演过程中的记忆、物理和外观纠缠在一起。为解决这一问题，本文提出了VoxWM（自进化体素世界模型），它是一种解耦范式，围绕一个无界的显式全局体素地图（Global Voxel Map）构建，该地图作为唯一的跨模块、跨帧状态接口。确定性的外部存储负责精确处理空间寻址与用户交互，而独立的神经算子则严格通过离散体素的读写进行通信，分别执行基于邻域条件的空间扩展（VoxGen）、带有静态保持门控的自主屏幕外物理演化（VoxEvolve）以及无状态的单帧渲染（Vox2Pix）。在闭环端到端基准测试中，VoxWM将长时程重访的LPIPS降低了76%–81%，在长时间离开后仍能保留100%的实时结构编辑，并将屏幕外动态演化的IoU提升了3.4–4.4倍；组件级基准测试也验证了其强大的演化稳定性、连贯的三维补全和无漂移渲染。这些结果表明，显式外部三维状态与模块化神经算子相结合，是构建持久、自进化世界模型的一种有效设计。

---

## 851. PurpAgent: Integrating Security Reasoning into Coding Agents

**arXiv ID:** 2612.37651 | [PDF](https://arxiv.org/pdf/2612.37651v1)

**作者:** Yifeng Ding `[一作]`, Gang Wang `[通讯]`

**关键词:** `Cryptography and Security` `AI Code Assistant` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Benchmark`

大语言模型智能体正日益自动化地承担软件开发任务，但功能正确的实现仍可能引入安全漏洞，而将安全审查整合进此类智能体需要能够在有限执行预算内支持成功修复的反馈机制。为解决这一问题，作者提出了 PurpAgent Harness，据称这是首个将安全推理无缝集成到编码智能体中的框架，它通过将代码仓库中的证据转化为明确的安全义务，在原有编码轨迹内引导验证与修复。作者进一步基于合成的编码与安全审查轨迹进行相互监督微调，开发出 PurpAgent 27B，使单一模型能够原生地同时承担两种智能体角色。在 SusVibes 基准测试上，PurpAgent Harness 在七种大语言模型后端上相较 mini-SWE-agent 将功能与安全联合通过率（SecPass）提升了 2.15 至 14.52 个百分点，同时通常维持或提高了功能通过率（FuncPass）。在同一框架下，PurpAgent 27B 取得了 36.56% 的 FuncPass 和 17.74% 的 SecPass，分别比其基础模型提升 11.29 和 6.99 个百分点，并在两项指标上领先于同等规模的开源模型。第三方红队测试进一步表明，在使用 PurpAgent 27B 时，PurpAgent Harness 将安全应用（Secure Apps）的比例从 35.0% 提升至 55.0%，显示出对自适应利用攻击更强的鲁棒性。

---

## 852. Trust, but Countersign: Building the Laboratory Around Pathology Agents

**arXiv ID:** 2612.37636 | [PDF](https://arxiv.org/pdf/2612.37636v1)

**作者:** Wenhao Zhang `[一作]`, Sheng Li `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Safty and Privacy` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Image` `Biomedical Data` `Benchmark`

本文研究了当病理智能体报告阴性结果时，独立验证其检索是否充分这一难题，并指出在检索记录固定的情况下，在缺乏依据地声称已完成全面筛查之后，15个可评估的大模型评审中有12个平均给出了更高的错误评分。借鉴病理实验室中由阅片医师签署报告、由实验室负责检查的分工机制，作者提出了SlideTwin——一个记录智能体所接收的每一次视野的环境，以及Countersign——一个与智能体无关的验证框架，它能控制巡视顺序、以高倍放大检查被标记的区域，并将不一致之处返回给智能体复核。在十九个系统上，正确的阴性回答仅依赖于组织中中位数为1.6%的面积，凸显了全面检查与浅表检查之间的差距。在可交换性假设下，对于存在大转移灶的切片，任何智能体策略的错误认证率的95%置信上界为3.8%。在CAMELYON17上，Countersign将十二个智能体的平均平衡准确率从49.3%提升至63.7%；在八个标准切片基准测试中，Countersign在56组配对比较中的49组提高了准确率。

---

## 853. Supernova: Scaling Vector Search Evaluation to 10 Billion Vectors

**arXiv ID:** 2612.37646 | [PDF](https://arxiv.org/pdf/2612.37646v1)

**作者:** Seth Ockerman `[一作]` (University of Wisconsin--Madison), Shivaram Venkataraman `[通讯]` (ETH Zurich)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Data-Centric Learning` `Text` `Benchmark`

向量数据库基准测试未能跟上现代检索工作负载的规模与复杂度，缺乏对过滤检索、稀疏检索、多向量检索的支持，也缺少载荷与元数据以及用于召回率评估的真实结果。构建更具代表性的基准测试面临挑战，因为嵌入生成需要在多种模型与框架间实现规模化，而最近邻搜索必须处理超出单节点存储容量的数十亿向量。为满足这些需求，作者提出了 Supernova——一个用于分布式嵌入生成与可扩展最近邻搜索的开源工具包。基于 Supernova，他们发布了三个基准测试，其中包括 Qdrant-FineWeb-10B（Q-FineWeb-10B），这是一个规模超过 50 TiB 的基准测试，包含 100 亿条稠密向量、100 亿条稀疏向量以及 FineWeb 文本和元数据。在稠密、稀疏、多向量和过滤搜索等任务中，Supernova 的表现与现有基线相当或更优，在稠密搜索上分别比 FAISS 和 cuVS 高出最多 2.17 倍和 3.65 倍。作者还使用 20 台 EC2 实例，仅花费 32.41 美元，便在 41.6 分钟内为 Q-FineWeb-10B 上的 12 万条稠密、稀疏和过滤查询计算出精确的真实结果，这确立了 Supernova 作为大规模基准测试生成的实用工具，以及面向多样化检索工作负载的精确搜索高性能基线的地位。

---

## 854. MORSE: Moving-Object Segmentation and Metric Localization via Radar-Visual Bundle Adjustment

**arXiv ID:** 2612.37628 | [PDF](https://arxiv.org/pdf/2612.37628v1)

**作者:** Astik Srivastava `[一作]`, Madhava Krishna `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Object Tracking` `Pose Estimation` `Autonomous Driving` `Optimization` `Simultaneous Localization and Mapping` `Image` `Multimodality`

本工作提出了MORSE，一种用于同步实现运动目标分割、自身运动估计与建图的实时处理流程，其利用毫米波雷达、立体图像以及可选的惯性测量单元。其核心机制在于利用雷达的多普勒测量——它可在独立于视觉的情况下提供具有度量意义的自身速度，从而实现自身运动与目标速度的序贯估计；多普勒信息同时使立体视觉的尺度变得可观测，从而支持在线校正立体标定误差，并在恶劣天气、低光照或强眩光等视觉退化环境中实现鲁棒定位。在涵盖高速公路、城市和山区驾驶场景，且包含白天、夜间和雨天条件的四个数据集上的评估表明，在高速公路上MORSE将定位误差相比立体ORB-SLAM3降低了3.7倍，在夜间场景下相比立体惯性ORB-SLAM3降低了17倍。此外，在高速公路数据集上，MORSE能够在120至200米的距离范围内为84%的运动目标估计出正确的速度，而基于视觉的基线方法在超过60米的距离上则无法估计出任何目标速度。

---

## 855. Learning from Partially Corrected Labels: A Framework for Human-in-the-Loop Data Curation with Statistical Guarantees

**arXiv ID:** 2612.37605 | [PDF](https://arxiv.org/pdf/2612.37605v1)

**作者:** Ren Yin `[一作]` (University of Tokyo), Keita Higuchi `[通讯]` (SB Intuitions Corp.)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Optimization` `Large Language Model` `Image` `Text` `Benchmark`

大语言模型高度依赖高质量的训练数据，随着模型能力不断增强，数据筛选工作日益转向对已有输出进行审阅、修正或否决，而非从零开始标注，这一工作流程会自然产生"修正前/修正后"的记录，而在传统的噪声标签学习中这类记录往往被忽视。作者将该情形形式化为"从部分修正标签中学习"（Learning from Partially Corrected Labels，PCL）：每个样本都带有一个可能含噪的标签，其中一部分样本还额外给出其修正后的版本。作者证明，这一额外观测从根本上改变了实例依赖型标签噪声下的可辨识性：仅凭噪声标签通常无法辨识噪声过程，而部分修正配对数据在温和的审核条件下可使潜在的修正过程变得可辨识。基于这一结果，作者构建了一个具有有限样本保证的学习框架，并在附加的估计速率条件下实现了 O(1/√n_e) 类型的修正估计速率。作者在图像与文本两类任务上对 PCL 方法进行了评估，涵盖人工噪声基准和真实历史数据筛选记录，并通过一项前瞻性用户研究将其落地到实际的标注流程中。结果表明，修正历史可作为可复用的监督信号，用于提升下游学习效果与数据筛选质量，为未来的人机协同标注系统提供了一个颇具前景的方向。

---

## 856. Source-Relative Conditioning for Learning Solution Operators in Heterogeneous Media

**arXiv ID:** 2612.37678 | [PDF](https://arxiv.org/pdf/2612.37678v1)

**作者:** Junheng Gao `[一作]` (Xi'an Jiaotong University), Jiangjun Peng `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Convolutional Neural Network` `Image` `Physics Related`

本文研究了如何将源位置信息传递给一个同时接收异质系数场的卷积网络，以完成预测局部源移动时整个解场如何变化的任务。所提出的方法将源到各特征位置的带符号位移映射为五个分辨率层级上的逐通道乘子，并在一个四分之一旋转等变架构中，将这种相对条件化与在同一五个位置广播一个可学习源向量的做法进行对比。实验基于OpenFWI速度族在两个物理问题上展开——初至走时与稳态热传导。当速度族与源区域同时发生变化时，相对条件化在两个迁移方向上分别将平均绝对走时误差降低了35.2%和22.8%（取三个训练随机种子的平均值）。在热传导问题上，单一训练种子得到的平均相对L2误差为：在熟悉的相关长度上6.560%对7.407%，在更长的相关长度上5.258%对5.785%。不过作者指出了若干重要的边界条件：训练时将热源限制在中心区域会导致外围出现较大误差；而在五个分辨率上进行条件化实际上使平均热不平衡量高于仅在最低分辨率上条件化的情形，这表明空间源信息带来的收益必须与源覆盖范围以及离散守恒效应区分开来。

---

## 857. AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference

**arXiv ID:** 2612.37607 | [PDF](https://arxiv.org/pdf/2612.37607v1)

**作者:** Hung-Chun Lin `[一作]` (Georgia Institute of Technology), Raghupathy Sivakumar `[通讯]` (Georgia Institute of Technology)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

多智能体大语言模型系统通常涉及多个智能体共享同一模型，此时发送方的KV缓存可以被传输过来以避免重复预填充，但导入的缓存依赖于上下文，可能与接收方的上下文不匹配，而且接收方在解码阶段可能只需要消息的一部分。AttuneKV针对接收方的这两项资源决策——将重计算开销花在哪里、以及保留哪些传入的缓存条目——首次提出了一种KV交接方法，研究如何同时将接收方的首token时间（TTFT）和内存占用降至低于稠密预填充的水平。它在任何重计算之前仅转发接收方侧消息之后的第一个token，并利用逐层注意力对消息位置进行排序以确定重计算对象，同时利用移除每个条目所引起的注意力输出变化对位置进行排序以确定保留对象，从而无需转发传入消息位置用于筛选、也无需维护持久化的KV引用池即可同时支持这两项决策。在12,288个传入token的场景下，AttuneKV相比稠密预填充实现了2.92倍的TTFT加速，相比RelayCaching为1.45倍，相比CacheBlend为1.12倍，同时将KV交接内存相比稠密预填充、CacheBlend和RelayCaching降低了2.0倍（消息KV为0.75 GiB对1.50 GiB），并避免了KVCOMM中占用约24 GiB的持久化锚点池。在约10K输入token的长消息任务上，其准确率为76.95%，稠密预填充为77.10%；在数学问题求解、广义领域知识评测和代码生成等任务上，相对于稠密预填充的最大准确率下降仅为3.56个百分点。

---

## 858. Achieving Optimal Age of Information in Discontinuous Reception Devices

**arXiv ID:** 2612.37621 | [PDF](https://arxiv.org/pdf/2612.37621v1)

**作者:** Hung-Chun Lin `[一作]` (Georgia Institute of Technology), Hung-Yu Wei `[通讯]` (National Taiwan University)

**关键词:** `Networking and Internet Architecture` `Optimization`

鉴于6G应用对低时延的需求与用户设备须通过非连续接收（DRX）机制节省电池电量之间存在矛盾（该机制会引入额外时延），本文研究了数据新鲜度与节能性能之间的关系，首次考察了DRX对信息年龄（AoI）的影响，而非传统研究中节能与时延之间的折衷。作者在DRX机制下推导出了峰值平均信息年龄（PAoI）和时间平均信息年龄（TAoI）的闭式解，并给出了相应的参数调整策略。仿真结果验证了所提策略能够使用户设备在保持平均信息年龄接近理论下界的同时实现较高的节能效率，表明该方法可有效用于移动网络和物联网中信息新鲜度与能量节约之间的平衡。

---

## 859. Simulating Democratic Deliberation: Representing Pluralistic Preferences through Electoral Systems in Multi-Agent LLMs

**arXiv ID:** 2612.37618 | [PDF](https://arxiv.org/pdf/2612.37618v1)

**作者:** Ryan Faulkner `[一作]` (Jinesis Lab, University of Toronto), Zhijing Jin `[通讯]` (Jinesis Lab, University of Toronto)

**关键词:** `Computation and Language` `Large Language Model` `Agentic AI` `Text`

本文探讨了在多党制民主中如何忠实地呈现多元且相互冲突的公民偏好这一挑战，并更广泛地追问：在面向多智能体大语言模型系统的多元对齐中，何种集体决策机制最能调和相互竞争的偏好。作者提出了 VoteSim——一个模拟框架，它利用多样化的个性化投票者大语言模型智能体，结合丰富的角色建模数据集与常见的立法程序，对广泛的社会政治议题下的各类选举制度进行建模，并通过协商生成社会政策。在模拟过程中，投票智能体对其偏好的政策进行排序，使作者得以考察不同选举制度在满足群体偏好方面的表现。细致的实证分析表明，对于多智能体大语言模型而言，在重要社会政治议题上实现多元对齐的最佳方式是比例代表制选举，这一发现与人类社会中多党制体系所呈现的结果相呼应。

---

## 860. Online Weighted Stochastic Matching: Nearly Tight Bounds and Separations

**arXiv ID:** 2612.37654 | [PDF](https://arxiv.org/pdf/2612.37654v1)

**作者:** Michal Feldman `[一作]` (Tel Aviv University), Mathieu Molina `[通讯]` (Tel Aviv University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究在线加权随机二部匹配问题，在 Dütting、Feldman 与 Molina 的工作基础上展开，后者确定了到达率服从泊松分布的无权情形下的最优竞争比。作者聚焦于可交换实例（即可交换实例指对离线顶点进行任意置换后到达分布保持不变），并证明无论是仅在到达顶点上赋予权重的情形，还是任意边权重的情形，最优竞争比均为 γ+Θ(1/√m)，其中 γ≈0.70131 是仅当离线顶点数 m 趋于无穷时才能逼近的最坏情形比值。对于具有任意边权重的一般实例，他们给出了一个简单的算法，可实现约 0.70042 的竞争比。一个关键发现是，即使权重仅置于到达顶点上，在一般实例中也没有任何在线算法能够保证达到比值 γ，从而确立了与可交换情形之间的严格分离。这一分离之所以值得关注，是因为所考虑的四个加权竞争比彼此之间的差距均在 10⁻³ 以内，这与无权情形形成对比——在无权情形中，即使在可交换实例下该界也是紧的。

---

## 861. Body-of-Thought: Benchmarking Agentic Programming with Whole-body Physical Reasoning

**arXiv ID:** 2612.37604 | [PDF](https://arxiv.org/pdf/2612.37604v1)

**作者:** Bowen Li `[一作]` (Carnegie Mellon University), Sebastian Scherer `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Multimodality` `Benchmark`

本文研究了基于大语言模型的编程智能体在机器人操作中的全身物理推理能力，而这一维度此前一直缺乏充分认识。作者提出了"思维体"（Body-of-Thought）体系，包含一个集成基准测试（BoTBench）和一个部署框架（BoTSys）。BoTBench 由 20 个人形机器人任务域组成，涉及耦合的空间、几何与动力学约束、非抓取式操作以及工具使用。在固定预算下，针对不同的工具、抽象层和仿真器源代码访问权限，作者发现智能体能够结合强运动控制器来组合全身技能，并在合成新的端到端控制器方面展现出潜力，但物理泛化能力和富接触交互仍具挑战性。为解决真实硬件上的物理泛化差距，BoTSys 为宇树 G1 提供了模块化的 ROS2 技术栈，利用真实世界执行反馈迭代地引导仿真优化、方案修订与重新部署。硬件实验表明，这种迭代式测试时优化对于真实世界中的长时程全身推理至关重要。

---

## 862. Jet Geometry and Ratchet Flow: A Scale-Native Analysis of Neural Networks

**arXiv ID:** 2612.37603 | [PDF](https://arxiv.org/pdf/2612.37603v1)

**作者:** Takuo Hamaguchi `[一作]` `[通讯]`, Takuo Hamaguchi

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Optimization`

本专著探讨神经网络天然栖居于何种几何结构之中的问题，指出光滑流形微积分在激活折点与单元对称性处失效，由此引出三个表观悖论：离散更新如何在盲随机初始化下跨深度提取特征、过参数化网络为何能够泛化、以及同一架构为何在随机标签上记忆却在结构化任务上泛化。作者提出一种有限尺度理论，直接在有限宽度、有限深度、有限步长和有限样本量的条件下工作，避免取连续极限（无限宽度、无穷小步长、一致假设上确界）。第一卷建立了离散射流几何（Jet Geometry），揭示激活折点与冗余神经元如何充当局部小波以解析多尺度数据几何；同时发展棘轮流（Ratchet Flow）理论，证明有限步更新跨层与小批量不可逆地锁定信号子空间，并在间隔打开后自熄灭。两个框架的耦合被用于证明：从数据盲随机初始化训练的网络能够提取共享结构，在记忆噪声之前折叠不连通区域，沿学习轨迹直接给出未见测试误差界而无需容量上确界，在结构化数据上逃逸维数灾难，并在结构缺失时退化为记忆模式。第二卷提炼了底层代数结构，涵盖交换环、对数热带锥与线性有序域上的离散上链法则（用于折点穿越与批次排序）、宽度-深度-步长的多面体操作窗口、以及不可逆锥压缩的有理三角不变量，所有结果均给出完整证明并在Lean 4中完成机器验证（336个模块、4731条声明、零sorry）。

---

## 863. Bandera: A Cascaded Multimodal Full-Duplex System with Audio-Visual Turn-Taking

**arXiv ID:** 2612.37717 | [PDF](https://arxiv.org/pdf/2612.37717v1)

**作者:** Zeyuan Yang `[一作]` (University of Massachusetts Amherst), Haoyu Zhen `[通讯]` (University of Massachusetts Amherst)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Optimization` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Video` `Text` `Audio` `Multimodality` `Benchmark`

本文关注的是如何让AI助手在理解用户意图和不断变化的视觉语境的基础上，实时做出交互决策——例如何时打断自己的讲解、在沉默之后开口，或保持安静。作者提出了Bandera，一个级联式多模态全双工系统，将高层推理与实时话轮切换解耦：由视觉语言模型解析用户请求并指明需要监测哪些视觉事件，而一个独立的话轮切换模型则持续处理音频与视频流，以决定何时说话、等待或打断，外部ASR与TTS模块负责语音交互，从而使各组件均可独立升级。这种模块化设计使现有的视觉语言模型无需对底层推理模型进行额外训练即可参与全双工交互。在AV-DuplexBench基准上，以Qwen3.8-27B作为视觉语言组件时，Bandera取得了70.4的总体交互得分，比GPT-Realtime-2.1高出17.7分。受控实验进一步考察了视觉引导、时序上下文和对话历史如何影响交互决策，作者同时指出了模块化架构在实时多模态交互中的潜力，以及在判断助手何时应当介入方面仍存在的挑战。

---

## 864. UniVA-Skill: A Full-Stack Agent Harness for Video Production Automation

**arXiv ID:** 2612.37753 | [PDF](https://arxiv.org/pdf/2612.37753v1)

**作者:** Minghui Guo `[一作]` (National University of Singapore), Hao Fei `[通讯]` (University of Oxford)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `AI Code Assistant` `Optimization` `Agentic AI` `Prompt Engineering` `Large Language Model` `Video` `Text` `Multimodality`

视频生成模型已能产出质量足以商用的单个镜头，但仅凭一条提示词很少能生成符合客户简报、在各镜头间保持统一制作水准且交付后仍可编辑的完整影片。为弥补这一空白，作者提出 UniVA-Skill——一个基于 UniVA Plan-Act 智能体构建的开源全栈框架，它将制作知识封装为 99 项技能（Skills）与 7 条流水线（Pipelines），覆盖 33 种媒体工具，并通过统一协议同时服务于编码智能体、可恢复的服务以及网页端时间线编辑器。两个核心机制将创作者的决策从简报贯通至成片：一是"技能到工作流规划"（Skill-to-Workflow Planning），把简报转化为可审阅的分镜脚本、一份冻结提示词的执行契约以及输出校验；二是"审批绑定执行"（Approval-Bound Execution），将每一次媒体调用都与人工已批准的特定方案版本进行比对把关。在使用 Seedance 2.5 的两个配对示例中，规划生成的影片满足全部 16 项简报标准，而直接生成的影片仅满足 16 项中的 11 项，且只有规划生成的影片体现出跨镜头的叙事推进以及一个进入面馆的镜头运动。然而，记录也揭示了一处失败：在 12.75 秒处，追逐片段在一段运镜内部发生了剪切，而方案与原始需求均将该运镜规定为连续镜头，这说明该框架尚不能完全强制执行所有已规划的约束。

---

## 865. Ordered Action Transport for Generative Robot Policies

**arXiv ID:** 2612.37738 | [PDF](https://arxiv.org/pdf/2612.37738v1)

**作者:** Guanting Ye `[一作]` (University of Macau), Ka-Veng Yuen `[通讯]` (University of Macau)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Transformer` `Vision-Language-Action Model` `World Model` `Sequential` `Multimodality`

生成式机器人策略（如视觉-语言-动作模型和世界-动作模型）通过联合优化一段动作词元序列来生成动作块，其中每个词元对应一个未来动作步。这些词元沿用了旋转位置编码，该编码依据词元在序列中固定的位置距离来建立词元间的关联，却忽略了动作本身所诱导的实际运动以及这些动作的执行顺序。为解决这一问题，作者提出了动作传输旋转位置编码（Action-Transport RoPE，AT-RoPE）：它不再依据固定的位置偏移，而是让每一步的编码推进由动作本身决定的旋转来完成。每个当前含噪动作参数化一个正交算子，这些算子按执行顺序复合，使得两个词元的前缀变换之差恰好等于其间各动作的复合。当动作与步数无关时，AT-RoPE 退化为标准 RoPE 式旋转；当算子可交换时，它退化为对顺序不敏感的求和前缀；对于采用旋转注意力的骨干网络，作者还引入了一条互补通路，进一步依据所比较的动作来调节查询-键的匹配。在四种 VLA 与 WAM 骨干网络上，AT-RoPE 在 LIBERO 和 RoboTwin 2.0 上对所有测试骨干均提升了成功率，在长时程任务上取得了一致的增益，并在 LIBERO-Pro 和 LIBERO-Plus 上提升了零样本鲁棒性。消融实验证实，有序复合优于无前缀和求和前缀的替代方案，且使用 AT-RoPE 生成的轨迹 rollout 更为平滑。

---

## 866. EgoUniVerse: Unified Egocentric World Modeling via Video-Like Embodied Representations

**arXiv ID:** 2612.37754 | [PDF](https://arxiv.org/pdf/2612.37754v1)

**作者:** Kyungwon Cho `[一作]` (Seoul National University), Hanbyul Joo `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Pose Estimation` `Representation Learning` `Transformer` `Flow-based Model` `World Model` `Video` `Text` `Multimodality`

第一人称视频天然地将相机轨迹、视觉观测与全身运动通过佩戴者的运动耦合在一起，然而现有方法往往将这些信号分开处理。本文提出了 EgoUniVerse，一个统一的第一人称世界模型，它在单一框架内联合建模视频、度量尺度的头部相机轨迹以及重力对齐的全身运动，并能够完成三项任务：从首帧和文本提示生成全部三种信号、仅从视频恢复相机与身体运动，以及在给定相机和身体运动的条件下合成视频。其关键机制在于将相机与身体姿态表示为类视频的二维图，其中包括一个规范身体图（canonical body map），即使身体部位位于相机视野之外也能捕捉完整的全身信息；这些图通过一个具身化塔（embodied tower）与预训练的视频 Transformer 相耦合，以利用其强大的先验知识，同时在相机与身体姿态的流形上应用流匹配（flow matching），从而将三种信号紧密耦合。在 NymeriaPlus 和 Ego-Exo4D 上的实验评估表明，EgoUniVerse 在重建与仿真方面均优于专用的估计器和视频生成器，能够产生一致的、相互协调的视频、相机与身体运动。

---

## 867. Close encounters: decentralized multi-agent policy learning for contact-rich embodied interaction

**arXiv ID:** 2612.37736 | [PDF](https://arxiv.org/pdf/2612.37736v1)

**作者:** Robin Courant `[一作]` (LIX, École Polytechnique), Iasonas Kokkinos `[通讯]` (Imperial College London)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Optimization` `Representation Learning` `Reinforcement Learning` `Sequential`

富含接触的具身交互构成了一个极具挑战性的去中心化多智能体协调问题：智能体必须主动进行物理接触、避免相互穿透，并仅凭部分自我中心观测持续适应彼此。作者将其形式化为一个去中心化多智能体控制任务，涉及两个虚拟人类智能体，每个智能体只能获得部分自我中心观测，并以身体表面标记点对指定细粒度接触目标，同时通过在线多智能体强化学习、使用跨所有任务共享的单一策略来训练协作。为在没有采集双人交互数据的情况下学习协调，作者引入了一个用于规划与控制的共享潜动作空间，该空间从单人运动数据中学习得到；这一表示还可通过在联合潜动作空间中进行集中式轨迹优化来生成合成的交互演示数据，进而用于引导在线强化学习。在九项涉及体型与初始姿态变化的任务上的评估表明，这一组合方法将任务成功率相比仅使用在线强化学习从40%提升至82%（双接触任务），从20%提升至69%（四接触任务）。

---

## 868. Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE

**arXiv ID:** 2612.37744 | [PDF](https://arxiv.org/pdf/2612.37744v1)

**作者:** Chongjun Tu `[一作]` (Fudan University), Tao Chen `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Computational Efficiency` `Knowledge Distillation` `Compression` `Transformer` `Mixture of Experts` `Large Language Model` `Multimodality` `Text` `Benchmark`

混合专家（MoE）模型每个词元仅激活少数专家，却必须将所有被路由到的专家保留在内存中，这使得单一固定检查点难以适应多样化的内存预算需求；而现有方法，如分别训练各层级检查点、宽度切片超网络、一次性剪枝或传统联合蒸馏，各自会带来存储成倍增加、投影失真、推理闭合性破坏或在更小预算下预测被扰乱等问题。作者提出 Nested-MoE，一种两阶段框架，可将一个预训练的 MoE 模型转换为一个严格嵌套的、由完整专家构成的子模型族，覆盖多种内存预算。第一阶段采用重校准的反向专家排序，利用带符号的跨专家交互、刷新后的层输入以及末端位置保留策略，跨内存边界移除完整的专家，以保持推理闭合性。第二阶段采用验证器保护的联合蒸馏：将成对的子模型在同一批离线教师响应上进行训练，当较小子模型通过验证时，对重叠的被路由专家阻断较大子模型在该提示上的直接权重梯度。在七种多模态 MoE 骨干网络（Qwen、GLM 和 DeepSeek）和九个基准测试上的评估表明，Nested-MoE 在恢复前的平均准确率高于静态专家剪枝基线，恢复后比宽度切片超网络高出 10 至 36 个百分点，并在六个模型上超越 Sandwich KD。例如，在容量减半的情况下，Qwen3.5-35B-A3B 保留了教师模型 97.1% 的准确率，同时 BF16 权重内存减少 45.9%；DeepSeek-V4.1-Flash 保留了 98.4% 的准确率，内存减少 134.5 GiB（28.8%）。

---

## 869. Finding the sink of an acyclic unique sink orientation takes superpolynomial time

**arXiv ID:** 2612.37748 | [PDF](https://arxiv.org/pdf/2612.37748v1)

**作者:** Julia Baligacs `[一作]`, Nils Mosis `[通讯]` (Technische Universität Darmstadt)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

Szabó 和 Welzl（2001）提出了如下问题：对于维数为 n 的超立方体的任意唯一汇定向（unique sink orientation，USO），是否可以用关于 n 的多项式数量的查询来识别其汇点，其中每次查询会揭示被查询顶点的所有关联边的定向。若该问题的答案为肯定，则在每次查询可在多项式时间内选出的假设下，将通过线性规划到 USOs 的著名归约，可得到一个关于线性规划的强多项式组合算法。本文对该问题给出了否定回答，证明了每个随机化算法都需要超多项式数量的查询，具体而言，即使限制在无有向环的 USOs（即 AUSOs，不含任何有向环的 USOs）上，期望查询次数也为 n^Ω(log n)。这一结果显著改进了此前已知的最好下界，即随机化算法的 Ω(n) 下界和确定性算法的 Ω(n²/log n) 下界。

---

## 870. ConvNets Beat Transformers in Parameter-Matched Looped Vision Models

**arXiv ID:** 2612.37755 | [PDF](https://arxiv.org/pdf/2612.37755v1)

**作者:** Chaohao Yang `[一作]` (Johns Hopkins University), Anand Bhattad `[通讯]` (Johns Hopkins University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Computational Efficiency` `Representation Learning` `Convolutional Neural Network` `Transformer` `Diffusion model` `Image`

本文挑战了循环式视觉模型必须依赖自注意力的假设，提出在参数量保持不变的条件下，卷积架构同样能够匹敌甚至超越Transformer的性能。其核心洞见在于：循环——即反复应用相同的局部滤波器——可使卷积网络的感受野在每次传递中不断扩展，而无需增加层数或参数量，从而克服了卷积局部性的传统局限。作者提出了Looped ConvNeXt，一种以ConvNeXt V2为骨干的架构，其中不同模块的数量及其重复应用的频率按阶段逐一设定。在ImageNet-1K分类任务中，在可比参数量下，Looped ConvNeXt在从一次到六次的所有传递次数设置上均优于所评估的最强ViT；在约每张图像10 GFLOPs的条件下，1200万参数的模型取得了81.53%的top-1准确率，而循环ViT为79.50%。在DINO自监督设置下，339万参数的骨干网络取得了更高的k-NN准确率（67.72%对66.66%），同时推理FLOPs减少了38%。在256×256分辨率的类条件ImageNet生成任务中，1.04亿参数的ConvNeXt无论在使用还是不使用 classifier-free guidance 的情况下，均优于参数量相当的循环SiT（不使用引导时FID为18.93对24.97，使用引导时为3.80对4.67）。

---

## 871. Personalized Flow Matching with Dual Preference Dynamics for Sequential Recommendation

**arXiv ID:** 2612.37739 | [PDF](https://arxiv.org/pdf/2612.37739v1)

**作者:** Chengkai Liu `[一作]` (Texas A&M University), James Caverlee `[通讯]` (Texas A&M University)

**关键词:** `Information Retrieval` `Recommendation System` `Generation` `Flow-based Model` `Sequential`

本文针对现有生成式序列推荐器的两个局限展开研究：一是生成过程从随机噪声起步，丢弃了丰富的用户历史上下文；二是用单一生成流建模多样化的用户行为，将稳定的长期偏好与易变的短期兴趣相互纠缠。作者提出PMFlow——一个个性化多流匹配框架，它从由用户历史导出的个性化先验出发初始化生成过程，以缩短流的传输轨迹，并采用双流架构，即用于长期品味的全局偏好流（Global Preference Flow）与用于即时、上下文驱动转移的瞬时兴趣流（Instant Interest Flow），二者在推理阶段进行融合，以在历史一致性与即时上下文之间取得平衡。在四个基准数据集上的实验表明，PMFlow始终优于当前最先进的判别式、基于扩散的和基于流的基线方法。

---

## 872. CoWTracker2: Motion-Aware Sparse Point Tracking by Warping

**arXiv ID:** 2612.37752 | [PDF](https://arxiv.org/pdf/2612.37752v1)

**作者:** Zihang Lai `[一作]` (Visual Geometry Group, University of Oxford), Andrea Vedaldi `[通讯]` (Visual Geometry Group, University of Oxford)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Pose Estimation` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Optical Flow` `Image` `Video` `Point Cloud` `Benchmark`

特征扭曲（feature warping）已成为稠密点跟踪中相关体积（correlation volume）的一种有效替代方案，但许多应用仅需少量点的轨迹，此时稀疏跟踪器在效率、灵活性和精度上更具优势。CoWTracker2 通过在查询点周围共同跟踪支撑点以恢复稀疏跟踪所丢失的局部上下文，将扭曲引入稀疏点跟踪。其关键机制利用了扭曲保留原始图像特征这一特性，仅用一个额外的线性层即可预测每个点在世界中是否发生运动。仅在合成数据上微调后，CoWTracker2 在 TAP-Vid 和 RoboTAP 上均超越当前最优方法，其中包括处理整幅图像的稠密跟踪器，平均比此前最强的跟踪器提升 2.0 AJ，在 DAVIS 上提升 4.5 AJ。这些提升还可延伸至下游任务：当借助重建网络扩展到三维时，其轨迹在 TAPVid-3D 上取得最优结果；当用于束调整时，其轨迹与运动状态将五个动态基准上的平均 AUC@3 从 MegaSaM 的 77.2 提升至 86.8。

---

## 873. VOVR: Effective Vision-Only Video Restoration

**arXiv ID:** 2612.37737 | [PDF](https://arxiv.org/pdf/2612.37737v1)

**作者:** Yujing Sun `[一作]` (Hong Kong Polytechnic University), Lei Zhang `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Super Resolution` `Transformer` `Diffusion model` `Auto Encoder` `Optical Flow` `Video`

许多现有的生成式视频超分辨率与视频复原方法依赖于对在大规模文本-视觉数据上预训练的文本到图像或文本到视频扩散模型进行适配，但此类方法面临诸多挑战：基于文本到图像的方法存在时序不一致问题，基于文本到视频的方法则细节合成不足；而且这些骨干网络本身面向合成任务，即便在成对的低质量与高质量数据上微调，也难以将生成的细节忠实约束到观测输入上。为解决这一问题，本文提出VOVR，一种原生的纯视觉视频复原模型，它完全在视觉数据上训练，而不依赖文本条件骨干网络。该方法首先训练一个双向视频自编码器以捕捉时序上下文并降低潜在表示的歧义性，从而改善精细细节重建；随后利用DINOv2等预训练视觉编码器和光流网络从低质量视频中提取视觉特征与运动线索，并将其作为视觉锚定条件来引导扩散Transformer，使生成结果锚定于低质量输入。大量实验表明，VOVR在视频质量上优于当前最先进的生成式视频超分辨率/视频复原方法，能够在单步推理下恢复丰富的空间细节并保持时序一致性。

---

