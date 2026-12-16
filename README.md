# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-16 | 今日论文总数: 910

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. Totally Correct Local Solvers for (Side-Effecting) Constraint Systems

**arXiv ID:** 2612.23025 | [PDF](https://arxiv.org/pdf/2612.23025v1)

**作者:** Kalmer Apinis `[一作]` (University of Tartu), Simmo Saan `[通讯]` (University of Tartu)

**通讯引用:** 284 | [OpenAlex ID](https://openalex.org/A5005162193)

**关键词:** `Programming Languages`

本文关注静态分析器中局部求解器（local solver）的终止性与正确性保障问题：在计算过程中会动态出现新的依赖关系，求解一个约束可能更新另一个未知量，而 widening（加宽）与 narrowing（收窄）操作必须在强制收敛的同时仍允许对先前的近似结果加以精化，这使得该问题更为复杂。作者给出了六个可执行的局部求解器，在 Rocq（Coq）中完成了形式化验证并可抽取为 OCaml 代码，且在无需单调性假设的条件下证明了其全正确性，但前提是所查询的未知量只有有限个，并且右端的求值能够终止。在额外的假设下，这些求解器能够计算出最小解；其中某些变体可以避免放弃 narrowing，而其中一个变体则被保证一定返回所给 narrowing 算子的不动点。据报告，这些新求解器的性能平均而言与 Goblint 静态分析框架中所使用的手写求解器实现相当。

---

## 2. Synthetic Relational Priors (SRP) for Enhancing Relational Foundation Model Pretraining

**arXiv ID:** 2612.23023 | [PDF](https://arxiv.org/pdf/2612.23023v1)

**作者:** Xuanming Hu `[一作]` (Arizona State University), Giri Iyengar `[通讯]` (Capital One)

**通讯引用:** 16 | [OpenAlex ID](https://openalex.org/A5136161451)

**关键词:** `Databases` `Data Synthesis` `Representation Learning` `Data-Centric Learning` `Classification` `Transformer` `Graph` `Tabular` `Time Series`

真实世界关系数据库上的隐私限制给关系基础模型（RFM）的预训练带来了数据瓶颈。尽管诸如 PLUREL 之类的合成生成器能够从零开始生成数据库，但它们对外键连通性、时间动态和缺失值的简化处理无法刻画真实数据集复杂的结构与分布模式。为解决这一问题，作者提出了合成关系先验（SRP）框架，该框架通过度校正的流行度参数建模异质的外键连通性、通过连续事件时间采样建模不规则的时间动态、并利用混合机制生成具有信息量的缺失模式，从而联合建模图几何结构与数据分布。作者报告称，SRP 成功复现了真实世界的重尾拓扑结构、突发性时间模式以及多样化的缺失行为，并且相较于基线方法，它将对抗判别器的检测 AUROC 降低了 4%，表明合成的关系结构与时间模式更难与真实数据区分开来。当用于预训练关系 Transformer 时，SRP 持续提升了下游零样本分类与回归任务的性能，证明了其在可扩展表示学习方面的实用价值。

---

## 3. Evaluating Storage and I/O Efficiency of Geospatial Data Formats

**arXiv ID:** 2612.23004 | [PDF](https://arxiv.org/pdf/2612.23004v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Data-Centric Learning` `Benchmark`

随着感知技术的不断进步，地理空间数据呈指数级增长，同时人工智能驱动的地理空间基础模型和大规模地理计算对高效数据管理的需求日益增加，使得地理空间数据格式的存储与输入/输出（I/O）效率成为一个日益重要的问题。本文通过两种互补的方法评估了常用地理空间数据格式的存储与I/O效率：一是基于数据表示和访问模式评估其理论效率，二是利用代表性数据样本评估其实际性能。结果表明，尽管当前数据格式周围已形成完善的开源地理空间生态系统，但在存储利用率和I/O性能方面仍存在显著的低效问题。这些发现凸显了改进数据格式设计的必要性，并为在计算机系统内开发更高效、更具可扩展性的地理空间数据表示指明了潜在方向。

---

## 4. Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets

**arXiv ID:** 2612.23018 | [PDF](https://arxiv.org/pdf/2612.23018v1)

**作者:** Zhenyu Wang `[一作]` (Rutgers University), Yifan Hu `[通讯]` (Rutgers University)

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

大语言模型可以通过生成多个采样结果（rollout）并加以聚合来提升测试时准确率，但这引入了一个根本性的成本—准确率权衡：在给定固定词元预算的情况下，应如何分配预算以最大化准确率？现有方法通常只调整每个查询的采样次数，而将投票规则保持固定，然而不同的投票规则对不同查询的偏好各异，并会导致不同的准确率上限。作者表明，常用的固定投票规则，如自一致性（self-consistency）和 best-of-n，都是一个由标量 τ ≥ 0 参数化的统一玻尔兹曼加权投票族的特例，并据此在词元预算约束下，对采样次数与投票规则进行自适应的、依赖查询的联合选择建模。他们证明，没有任何固定投票规则能在所有预算水平上一致最优，而自适应地同时选择采样次数与投票规则所得到的成本—准确率帕累托前沿优于任何固定投票规则的前沿；他们进一步刻画了大预算下的渐近性质，确定了无限预算下可达的准确率上限以及向其收敛的速率。基于这些结构性结果，作者提出了 PRICE——一种在词元预算下实现自适应查询级联合决策的实用算法，并在 MATH-500 上证明，它在所有评估的预算水平上均一致优于六种测试时计算基线方法，仅用 2.8–3.5 倍更少的词元即可达到相当的准确率。

---

## 5. Stochastic Entropy-Regularized Deep Reinforcement Learning for TCP Congestion Control

**arXiv ID:** 2612.23002 | [PDF](https://arxiv.org/pdf/2612.23002v1)

**作者:** Mohammad Mosafer `[一作]` `[通讯]`, Mohammad Mosafer

**关键词:** `Networking and Internet Architecture` `Optimization` `Reinforcement Learning` `Stochastic Differential Equation` `Sequential`

本文研究TCP拥塞控制问题：New Reno、CUBIC、BBR等启发式控制器依赖固定规则，难以自适应动态网络状况，而现有的深度强化学习控制器通常通过确定性的贝尔曼备份将含噪的未来值估计视为精确量。作者提出SER-DQN，即一种随机熵正则化深度Q网络，将价值演化建模为几何布朗运动，以反映吞吐量与时延中的比例性而非加性波动。在该机制中，Double-DQN的动作价值对经熵软化处理的状态价值提供乘性增益，而布朗扩散项按价值本身进行缩放；作者对所导出的算子进行了解析刻画，表明其确定性表格形式是一种二次自举（quadratic bootstrap），具有稳定不动点吸引域 |Q| < 1/(2γ) 和显式的发散边界，并通过慢速软更新目标网络（τ = 0.005，每20个回合更新一次）进一步稳定。该方法在ns-3中通过OpenGym实现，采用三流哑铃型拓扑，在饱和报价协议下与New Reno和CUBIC进行对比评估：训练得到的SER-DQN控制器达到1.36 Mbps吞吐量（为1.5 Mbps瓶颈带宽的90.8%），稳态零丢包，同时相比CUBIC将平均往返时延降低9.7%、95分位时延降低3.5%。在瓶颈容量变化且报价均等设为10 Mbps的场景下，SER-DQN是唯一能够利用扩容后4 Mbps瓶颈带宽的被测控制器，并在6秒内重新收敛且零丢包。

---

## 6. Self-Evolving LLM Counseling Agents with Auditable Human-in-the-Loop Control

**arXiv ID:** 2612.23032 | [PDF](https://arxiv.org/pdf/2612.23032v1)

**作者:** Joongho Ahn `[一作]` (ICT Polytech Institute of Korea), Moonsoo Kim `[通讯]` (CEO Business School)

**关键词:** `Human-Computer Interaction` `AI Code Assistant` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文关注在不削弱既有能力的前提下提升面向客户的大语言模型智能体的难题——尤其是当频繁修订与评价标准不断变动使改动难以追溯时——并提出了一种受控的自我进化循环，应用于某韩国AI服务中的五位就业咨询师。在每个循环中，由AI编程助手起草修订后的咨询师指令，模拟客户与基线版及修订版进行对话，由盲评的大模型评审（后续运行中辅以代码检查）对对话打分，只有通过在每次运行前设定的决策规则，修订才会被自动晋升；改动分别以单独、组合及打包重构的形式进行测试，人工评审者设定修订方向并阅读对话，而发布权限保留给管理层。在四十二次运行中（主要比较由两家供应商的评审者按同一套标准重新评判），该研究围绕四个研究问题报告了若干发现：指令形式很重要，情境化的规则语句降低了其针对的失败情形，而同样知识以列表形式给出时并未带来可测量的变化，重构主要缩短了输入长度；窄范围规则消除或减少了特定风险行为，其中对未作答的资格类问题最为明显；人工阅读揭示出一种被评分标准本身所奖励的"附和"习惯；在循环内部，收益取决于规则的组合方式以及评审者。在十个预留场景中，采用事先固定的协议，循环筛选出的版本在全部三种咨询师-模型与评审条件下均优于生产版本。作者认为，只要晋升必须在不同评审者之间保持一致，咨询类智能体便可在 largely 自动进化的同时保持可审计并处于人类控制之下。

---

## 7. Adaptation by design in piezoelectric architected materials

**arXiv ID:** 2612.23027 | [PDF](https://arxiv.org/pdf/2612.23027v1)

**作者:** Rodolfo Subert `[一作]` (Italian Institute of Artificial Intelligence), Marco Maurizi `[通讯]` (Italian Institute of Artificial Intelligence)

**通讯引用:** 5 | [OpenAlex ID](https://openalex.org/A5153404924)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Physics Related`

本文聚焦于设计能够在外部机械载荷下维持功能的主动结构材料这一挑战，其灵感源自有生命系统通过将感知与物理响应相耦合而实现适应的方式。作者在闭环框架下对承载型压电点阵的结构拓扑、传感构型与驱动策略进行协同优化。所得构型沿可能的扰动方向得到增强，并扩大了可用于纠正性驱动变形的范围，在各向异性载荷下，其适应性能相较仅针对驱动进行设计、随后再施加反馈控制的材料提升了20倍。另一项发现是，能够最精确重建外部载荷的传感布局并不一定带来最佳的适应效果；电学测量量的选取必须服务于恢复目标功能所需的纠正运动，这表明传感保真度与自适应效能之间存在区别。该工作将结构材料的设计范式从既定的力学响应拓展至自适应行为，提供了一条在承载体内部集成感知、驱动与控制的机器人物质实现路径，并在更广泛的意义上提出了使材料能够通过将所获取的力学信息与纠正响应相耦合、从而学习在变化载荷下维持功能的设计原则。

---

## 8. Same Polls, Different Forecasts: AI Assistants and Prediction Markets before Brazil's 2026 First Round

**arXiv ID:** 2612.23022 | [PDF](https://arxiv.org/pdf/2612.23022v1)

**作者:** Anderson Luis Bento Soares `[一作]` (University of Campinas), Zanoni Dias `[通讯]` (University of Campinas)

**关键词:** `Computers and Society` `Benchmark` `Transformer` `Large Language Model` `Text` `Tabular` `Time Series` `Finance Related`

作者考察了ChatGPT、Claude和Gemini针对2026年10月4日巴西总统选举首轮投票所生成的24份事后记录的每日预测，将各助手的得票率预测与事后整理的民调清单基准，以及从Polymarket和Kalshi转录的历史价格进行对比，并以实际选举结果（弗拉维奥·博索纳罗47.03%、卢拉45.16%，首轮未产生明确胜者）作为评估参照。就最终绝对差距误差而言，Claude为1.07个百分点，ChatGPT为2.27，Gemini为4.67，而"每家机构取最新一期民调"的基准为3.99；当采用各助手自行筛选的民调集合与权重时，差距误差分别为Claude 3.60、ChatGPT 3.48，但由此残留的差异无法识别单个模型调整各自的因果贡献。在10月3日发布的八项民调中，显示弗拉维奥·博索纳罗领先的三项民调所对应的统一口径差距误差最小（不超过2.15个百分点），但作者指出这并不能证明相关机构具备预测能力或成功捕捉到了选前动向。在明确的卢拉对弗拉维奥两人对比设定下，平均布赖尔分数为：Claude 0.309、ChatGPT 0.364、Gemini 0.725、Polymarket 0.513、Kalshi 0.516，而固定的50:50参照基准为0.250；对内部市场数据的核查确认了转录的一致性，但并未对外部真实性加以验证。作者强调，发布时间、观测时效性与数据来源溯源等因素限制了结果的解释，且仅有一场选举、其每日记录之间存在强相关性，因此只支持描述性比较，不足以就校准水平或一般性预测能力作出推断。

---

## 9. RoSC: Robust Semantic Communication for Cross-Modal Retrieval

**arXiv ID:** 2612.22995 | [PDF](https://arxiv.org/pdf/2612.22995v1)

**作者:** Yiming Du `[一作]` (Old Dominion University), Lusi Li `[通讯]` (Old Dominion University)

**通讯引用:** 2295 | [OpenAlex ID](https://openalex.org/A5006167598)

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Domain Adaptation` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

在失真无线信道上进行跨模态检索对语义通信系统构成了重大挑战，因为在干净条件下表现优异的CLIP等模型，当信道噪声破坏跨模态相似性关系时（尤其是在低信噪比场景下）会经历显著的性能退化。为解决这一问题，本文提出了鲁棒语义通信（RoSC）框架，该框架无需修改预训练编码器即可提升跨模态检索的抗噪能力。RoSC采用一个轻量级的共享残差适配器，在传输前对语义特征进行精炼，在保持跨模态对齐的同时增强其对信道失真的适应性；并在训练过程中引入批次级信噪比感知噪声注入策略，使模型能够在无需针对特定信噪比进行微调的情况下泛化至广泛的信噪比条件。该框架与骨干网络无关，可与不同的CLIP变体集成，同时保持其预训练编码器冻结。实验表明，RoSC能够学习到鲁棒且具有判别性的表征，在多种信噪比条件下均一致地提升了图像到文本和文本到图像的检索性能。

---

## 10. Shortest-Path Multiplicity as a Routing Design Space: Theory and Low-Entropy Navigation in Hyperbolic Complex Networks

**arXiv ID:** 2612.22978 | [PDF](https://arxiv.org/pdf/2612.22978v1)

**作者:** Dániel Ficzere `[一作]` (Budapest University of Technology and Economics), József Bíró `[通讯]` (Budapest University of Technology and Economics)

**通讯引用:** 801 | [OpenAlex ID](https://openalex.org/A5081387612)

**关键词:** `Networking and Internet Architecture` `Optimization` `Graph` `Physics Related`

在复杂网络中，当最短路径路由存在多条等长的可选路径时，确定性实现通常通过隐式的平局裁决机制来消除这种多重性。本工作表明，暴露所有与最短路径兼容的下一跳，可对完整的确定性基于目的地的逐跳最短路径设计空间给出精确的参数化描述。作者利用这一自由度，提出了一种贪心相容最短路径（GCSP）规则，该规则选择双曲距离最近的可行下一跳，将几何上的目的地感知能力与精确的最短路径保证结合起来。在若干双曲复杂网络集合上的实验表明，GCSP 与角度节点排序相结合，能够持续地产生显著低于传统确定性最短路径选择的一阶平均转发熵，在所考察的设置中熵的降低幅度接近一个数量级。这些结果表明，贪心导航所具有的很大一部分有序性可以在不放弃最短路径路由的前提下得以恢复。

---

## 11. FinOps over Heterogeneous Systems: Enabling Agentic Workflows via GraphQL

**arXiv ID:** 2612.22973 | [PDF](https://arxiv.org/pdf/2612.22973v1)

**作者:** Ngoc Phuoc An Vo `[一作]` (IBM Research), Chandrasekhar Narayanaswami `[通讯]` (IBM Research)

**通讯引用:** 1833 | [OpenAlex ID](https://openalex.org/A5043854372)

**关键词:** `Databases` `Optimization` `Recommendation System` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Tabular` `Graph` `Finance Related`

本文聚焦于FinOps（财务+运营）云成本优化中的一项核心挑战：当相关数据分散于多个异构系统（包括云服务提供商、可观测性平台和财务工具）时，这些系统在模式结构、访问方式和语义层面各不相同，如何实现统一分析并从中提炼出可操作的洞察。作者提出了一个FinOps智能体，该智能体集成了基于GraphQL的抽象层，以统一访问这些差异化的数据源，从而实现结构化、一致性的数据检索，并在此基础上利用大语言模型将自然语言查询转换为可执行的GraphQL查询，同时编排多步骤的分析工作流。作者在多种模型和场景下对该系统进行了评估，评估重点包括查询生成的正确性、执行的可靠性以及所获洞察的质量。结果表明，智能体方法在真实FinOps环境中既展现出有效性，也存在局限性，作者据此强调了模式锚定（schema grounding）与结构化数据访问对于提升此类系统可靠性的重要意义。

---

## 12. Adaptive Execution for Out-of-Core LLM Inference

**arXiv ID:** 2612.22987 | [PDF](https://arxiv.org/pdf/2612.22987v1)

**作者:** Jiawei Luo `[一作]` (University of St Andrews), Blesson Varghese `[通讯]` (University of St Andrews)

**通讯引用:** 5955 | [OpenAlex ID](https://openalex.org/A5074563743)

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

离线（out-of-core）大语言模型推理允许单一计算平台运行权重规模超出可用内存的模型，其做法是在推理过程中从存储设备加载权重，但反复加载权重可能使计算停滞并导致性能下降。现有系统通过三种策略来应对这一问题——减少权重I/O、将权重加载与计算重叠、以及并行加载权重——但作者指出，这些策略的选择与配置（称为执行计划）是一个此前被忽视的性能波动来源，它需要针对具体的大模型、设备以及不断变化的运行时条件进行自适应调整；若缺乏这种自适应，推理可能几乎无法获得加速，甚至变得更慢。为解决这一问题，本文提出了AdapLLM，它通过一种新颖的逐层异步权重加载框架、部署感知的规划方法以及运行时执行自适应机制来协调上述三种策略。在16种大模型与设备的组合上进行的评估表明，AdapLLM优于所有被评估的基线系统，相比默认的llama.cpp最高可获得2.58倍加速，并且在所有测试的运行时变化过程中始终保持最高的加速比。

---

## 13. Blockchain-Enabled P2P Energy Trading in Interconnected Microgrids Using Hybrid PSO-DE Optimization

**arXiv ID:** 2612.23029 | [PDF](https://arxiv.org/pdf/2612.23029v1)

**作者:** Iulia Olivia Cipleu `[一作]` (Technical University of Cluj-Napoca), Ionut Anghel `[通讯]` (Technical University of Cluj-Napoca)

**通讯引用:** 4438 | [OpenAlex ID](https://openalex.org/A5019681375)

**关键词:** `Artificial Intelligence` `Optimization` `Time Series`

为弥补现有方法多聚焦于点对点（P2P）能源交易的孤立环节、未能将交易优化、技术可行性与交易执行整合于统一运行框架之中的不足，本文提出了一种适用于互联微电网的分布式双层P2P能源交易框架。该方法将考虑约束条件的链下优化与基于区块链的交易执行相结合：采用混合粒子群优化—差分进化（PSO-DE）算法动态识别可行的卖方—买方配对并确定双边能量交换，同时在优化过程中计入网络损耗、逆变器效率、储能约束、电池荷电状态以及短期产量与需求预测；所得交易决策随后被传送至基于区块链的协调层，由智能合约以去中心化且可审计的方式完成交易的验证、记录与结算。针对50个互联微电网的仿真实验表明，该方法可使从主网导入的电量减少45%，平均稳定度达90.083%，验证了所提框架在时变运行条件下的有效性。

---

## 14. AudioLoop: Program-Guided Iterative Reasoning Over Long-Form Speech

**arXiv ID:** 2612.23024 | [PDF](https://arxiv.org/pdf/2612.23024v1)

**作者:** Akhil Pothanapalli `[一作]` (Centific Global Solutions), Abhishek Mukherji `[通讯]` (Centific Global Solutions)

**关键词:** `Sound` `Classification` `Recognition` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Audio` `Text` `Multimodality` `Benchmark`

当前的音频-语言模型（ALMs）即便录音在名义上处于其上下文窗口范围内，在处理长篇语音时性能仍会下降。为解决这一问题，本文提出了 AudioLoop——一个任务条件化、程序引导的框架，其中由一个根语言模型编写代码，用于对录音进行分段、调用局部化的音频或文本子模型，并在持久化的执行环境中累积证据。作者在多跳辩论问答、矛盾检测、韵律轨迹估计以及开放领域语音问答等任务上进行评估，比较了记忆持久化方式、分段策略和输入模态。研究结果表明，持久化且具备上下文感知的配置优于无状态的统一处理方式，而直接音频推理在任务依赖韵律而非词汇内容时最具价值。与单次全上下文推理相比，结构化的迭代处理在多跳推理上表现相当，在韵律轨迹估计和矛盾检测上则明显更强，同时还暴露出定位与证据聚合这两个可控接口。作者还发布了 IQ2-QA，这是一组基于现有 Intelligence Squared 辩论录音标注的 39 个多跳问题，并将外部记忆与音频工具定位为长上下文语音推理的一种实用接口，指出将该框架扩展至可复用记忆和开放式查询是自然的下一步方向。

---

## 15. Pushdown Is Not Free: A Small-Scale Measurement of Storage-Side PII Redaction in Text-Cleaning Pipelines

**arXiv ID:** 2612.22970 | [PDF](https://arxiv.org/pdf/2612.22970v1)

**作者:** Feilian Huang `[一作]` `[通讯]` (Independent Researcher), Feilian Huang (Independent Researcher)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `Computational Efficiency` `Data-Centric Learning` `Large Language Model` `Text` `Benchmark`

本文研究了在面向大语言模型的文本清洗流水线中将个人身份信息（PII）脱敏下推至存储节点的代价，通过在类 FineWeb 流水线上使用 2 万篇含合成 PII 的文档、设置三种密度水平，度量仅脱敏下推策略的最低开销。作者发现，在顺序执行且存储 CPU 配额为 25% 时，仅脱敏下推的"就绪时间"（time-to-ready）开销为基线的 1.19 倍，但在分块流式执行下实际达到 0.95 倍（即略快于基线），而将整条流水线下推至存储在同一配额下开销为 3.45 倍。对 CPU 限流器的校准显示，其实际授予的 CPU 高于名义配额（名义配额 0.25 对应有效配额 0.29）；在按有效配额重新拟合后，测得该流水线的计算强度为 9.6 秒/MB；一阶模型进一步表明，在有效配额为 52% 时，超过约 0.90 Mbps 后全量下推便无法优于基线。作者还证明，脱敏方法的选择比数据放置决策更具主导性：将基于正则的脱敏替换为使用 Presidio 的基于命名实体识别（NER）的脱敏，其开销达到"全部拉取"基线的 54 倍。代码、数据与分析脚本均已公开，所有报告数值均由该仓库中的脚本生成。

---

## 16. UFOP-EEG: A two-session eight-channel dry-electrode EEG dataset for biometric and motor-task analysis

**arXiv ID:** 2612.23006 | [PDF](https://arxiv.org/pdf/2612.23006v1)

**作者:** Ederson N. F. G. Júnior `[一作]` (Federal University of Ouro Preto), Pedro Silva `[通讯]` (Federal University of Ouro Preto)

**关键词:** `Human-Computer Interaction` `Data-Centric Learning` `Time Series` `Biomedical Data` `Benchmark`

UFOP-EEG 数据集是一个公开发布的原始匿名化脑电（EEG）记录集合，采集自巴西欧鲁普雷图联邦大学，使用 Unicorn Hybrid Black 可穿戴八通道脑电头环（干电极），采样率为 250 Hz，受试者为 51 名志愿者。每位参与者完成两次采集会话，两次之间至少间隔 15 天；每次会话中均执行八种实验条件：睁眼静息态、闭眼静息态、真实左手运动、真实右手运动、双手同时真实运动，以及与之对应的运动想象任务。所发布的数据为匿名化的 CSV 文件，包含每项任务中间 60 秒的原始脑电信号，按受试者分文件夹存放并遵循统一的命名规范，同时附有用于读取这些文件的脚本。该数据集旨在支持基于脑电的生物特征识别、可穿戴低密度脑电采集、运动任务脑电分析、跨会话变异性以及可复现的数据加载流程等方面的研究，但其摘要并未报告使用该数据集所得的具体实验结果或性能基准。

---

## 17. An Approach to Quantifying the Impact of Artificial Intelligence on the Sciences: Perspectives from Biomedicine

**arXiv ID:** 2612.23016 | [PDF](https://arxiv.org/pdf/2612.23016v1)

**作者:** Francis Simpatico `[一作]` (SymbyAI), Ashia Livaudais `[通讯]` (SymbyAI)

**关键词:** `Computers and Society` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Review/Survey Paper`

本文研究了机器学习在生物医学科学中的采用情况，旨在解决以往证据依赖人工系统综述、无法扩展至数百篇以上文献的局限。作者利用基于大语言模型的流程对 OpenAlex 中 27,200 篇开放获取的生物医学论文进行了文献尺度的审计，其中 11,736 篇被归类为使用了机器学习，并依据已发表的泄漏分类体系对这些论文进行评估。该流程纳入了频率匹配的非机器学习对照臂、跨模型家族验证、对分层验证集的双盲人工评审，以及对每一项代码可用性声明的沙箱执行审计。研究结果揭示了一场严峻的可复现性危机：在 2,056 篇声称代码可用的论文中，仅 640 篇（31%）的代码链接仍然可解析，18 篇发布了与论文方法相符的代码，而只有一篇能在隔离沙箱中成功构建并运行——然而即便是这一篇，其核心结论仍无法验证，因为所发布的代码遗漏了产生该结果的分析部分。尽管存在这些可复现性失败，机器学习论文在调整后仍比匹配的非机器学习论文多获得 78% 的引用（IRR 1.78，95% CI 1.64–1.94），发表于中位影响因子高出 3.5 倍的期刊，且当代码可用性声明未通过审计时并未受到引用惩罚。对 200 篇论文的取证式深度阅读表明，自动化标记所识别的是被夸大的声明（中位报告提升幅度为 16.5%，而非机器学习论文为 4.3%，p = .0003），而非泄漏本身的文本证据，这使得作者将该研究定性为既是对测量工具本身的失效分析，也是对文献状况的测量：一个为可靠检测某种认知属性而构建的筛选工具，实际上可靠地检测到了另一种不同的属性，唯有基于执行验证的层级才能将二者区分开来。

---

## 18. Conditioning-aware surface parameterization for finite spectral geometry

**arXiv ID:** 2612.22991 | [PDF](https://arxiv.org/pdf/2612.22991v1)

**作者:** Zixi Yi `[一作]` (Central South University), Gary P. T. Choi `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computational Geometry` `Optimization` `Mesh` `Physics Related`

表面参数化是几何处理与形状分析中的一项基础任务。对于亏格为0的闭合曲面，球面参数化通常以角度失真和面积失真来评估，然而后续的形态分析却往往对有限的谱重建结果加以区分。本文研究了参数化如何影响这些微分计算的条件性，为此针对亏格0闭合曲面的有限球谐重建，构造了一个微分传递算子，将输入的法向扰动映射为平均曲率、高斯曲率以及Laplace–Beltrami坐标向量的变化。作者首先证明有限谱投影在旋转下是等变的，但在一般的重新参数化下并非如此；进而证明标量的角度失真与面积失真度量一般并不能决定局部的二阶微分响应。他们的稳定性分析将采样、有限频带微分与几何敏感性三者的影响加以分离，而算子分解则进一步识别出估计量敏感性、形变尺度与方向耦合；他们还推导出了一个有限探针界，将经验微分风险与通过探针标架条件数和形变空间覆盖所刻画的受限最坏情形放大率联系起来。基于这些结果，他们提出先进行保真度约束下的谱阶数选择，再对球面参数化施加固定阶数的切向细化；在39个测试曲面和三种基线映射族上的实验表明，在独立扰动下有117个配置中的114个降低了组合归一化微分响应风险。该工作提供了一种表示感知的表面参数化选择与细化方式，其依据是下游微分计算的稳定性。

---

## 19. Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act

**arXiv ID:** 2612.22981 | [PDF](https://arxiv.org/pdf/2612.22981v1)

**作者:** Luyang Si `[一作]` (Tsinghua University), Lijie Wen `[通讯]` (Tsinghua University)

**通讯引用:** 7977 | [OpenAlex ID](https://openalex.org/A5030845033)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文探讨了一个问题：计算机使用智能体在某项任务上的失败，究竟反映了任务求解本身的难度，还是与其界面交互的难度，并指出任务完成与视觉接地的界面控制是相关但并不相同的两个目标。作者提出了 ScreenPlay，这是一个包含 90 项任务的基准，取自六个原生开源游戏项目，提供截图观测、键鼠控制以及原生结果验证；其中 45 项任务还额外提供了自然语言状态和有界符号动作，同时保留初始场景、游戏规则与目标。在对五个模型的评估中，作者报告称更换界面会改变哪个模型处于领先地位，尽管所有模型从图形界面转向文本界面时性能均有提升。在这 45 项配对任务上，GPT-6 Sol 在图形界面执行中领先，达到 84.4%，但其提升至 86.7% 的文本得分却在五个模型中排名末位，而 DeepSeek V4.1 Flash 从 75.6% 上升至文本界面的首位，达到 95.6%。这些总体提升还掩盖了任务层面相反的效应：所有模型在 Net 上均有提升，而五个模型中有四个在 Fifteen 上出现下降。作者据此得出结论：界面既塑造了智能体所面临的挑战，也决定了基准所奖励的能力倾向。

---

## 20. Albus: Network-Aware Expert Localization and Dynamic Balancing with Unified Scheduling for MoE Serving

**arXiv ID:** 2612.23026 | [PDF](https://arxiv.org/pdf/2612.23026v1)

**作者:** Xuhao Lu `[一作]` (Meituan), Xunliang Cai `[通讯]` (Meituan)

**通讯引用:** 2308 | [OpenAlex ID](https://openalex.org/A5068562468)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

混合专家（Mixture-of-Experts，MoE）模型通过每个词元仅激活部分专家参数，从而获得比稠密模型更大的容量，但在多节点上部署此类模型时，分层网络拓扑会带来严峻挑战——节点间通信速度显著慢于节点内链路。现有的负载均衡方法通过冗余专家部署来缓解 GPU 负载不均衡问题，但在优化过程中未能充分考虑分层的网络结构。为此，本文提出了 Albus，一个面向分层网络上 MoE 推理、联合优化通信开销与负载均衡的服务系统。Albus 引入了专家局部性增强与通信感知负载均衡机制，以同时优化路由决策和冗余专家部署，并将其与适配分层网络特性的预测式调度和专家副本预取相结合，构成完整的执行流水线。在 GLM-4.7 和 DeepSeek-R1 上，于涵盖知识、推理、语言理解和真实性的六项基准测试中的评估表明，Albus 在与原生推理相当的精度下，相比原生 SGLang 推理实现了 1.71 倍的预填充加速和 1.56 倍的解码吞吐提升。

---

## 21. AI-assisted Validation of Inverter-based Resource Dynamic Models: The AIMS Model Quality Testing Framework

**arXiv ID:** 2612.22971 | [PDF](https://arxiv.org/pdf/2612.22971v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Computational Efficiency` `Large Language Model` `Agentic AI` `Time Series`

北美地区并网排队中基于逆变器的资源（IBR）迅速增长，使得PSS/E与PSCAD中动态模型的模型质量测试（MQT）流程成为主要瓶颈：截至2023年底，超过12000个在建项目、约2600 GW容量仍在等待完成并网研究，排队时间中位数已接近五年。为解决这一问题，本文提出了自动并网管理系统（AIMS）模型验证框架，这是一项AI辅助工具，可自动完成IBR并网核准所需的MQT测试套件。该系统可读取PSS/E和PSCAD动态模型，并执行一系列测试，包括潮流初值启动、低/高电压穿越、小电压与小频率扰动、系统强度、相角跳变以及频率阶跃测试，这些测试与ERCOT的MQT要求保持一致，同时设计上可适配其他ISO/RTO框架。其架构包括：区分PSS/E与PSCAD模型包的文件路由层、并行运行两种仿真器的编排器、对信号名称与并网并接点评估进行归一化的通道对齐层，以及由路由、比较、摘要和问答子智能体构成的多智能体AI层；该层将皮尔逊相关系数、归一化均方根误差、峰值/均值偏差等确定性指标与大语言模型的判定相融合，从而生成带有校准置信度的通过/失败结论。文中通过一个典型的高电压穿越（HVRT）场景对流程进行了演示，作者并指出了近期优先方向，包括扩展对其他ISO/RTO框架的兼容性、覆盖更广泛的发电技术类型，以及满足受监管并网研究中对AI应用可接受性所要求的可复现性与审计要求。

---

## 22. Contractible Industrial AI: Evidence and Conditional Adoption

**arXiv ID:** 2612.23011 | [PDF](https://arxiv.org/pdf/2612.23011v1)

**作者:** Yu Zhang `[一作]` `[通讯]` (China National Chemical Equipment Co., Ltd), Yu Zhang (China National Chemical Equipment Co., Ltd)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Finance Related`

本文聚焦于将人工智能性能指标转化为可执行商业协议这一难题，提出了一种工业验证协议（Industrial Verification Protocol），该协议明确规定哪些事件计入质量考核、需要何种证明、结果何时视为最终以及验证成本如何承担。该协议在给出建议之前即固定事件范围，仅允许事先约定的排除项从质量计数中剔除，将缺失证明视为未知状态而非已知失败，并将工程结果与财务条款相分离。作者构建了一个报价公示模型（posted-offer model），该模型在现金预算和留存报酬上限的约束下，提供了对高类型进入与低类型严格排除的检验方法，并提供了第二项检验，用于评估在计入设置成本、审计成本与争议成本之后，买方是否应当采用该协议而非其最优可行替代方案。三项研究分别检验不同组成部分：田纳西-伊斯曼过程的留出样本在160个合同窗口中产生16项绿色结果，但延迟标注未产生任何结果；一名操作员在四项任务上获得三次有效的首次模型输出，随后完成四次辅助补全；一项定价规则研究计算了80个主窗口金额，并进行了非盲独立核查；一项密封挑战测试在45个注册案例中的42个可比案例中与核心结果相符。作者披露了已知缺陷与不足，并明确指出这些结果并不能证明工厂层面的成本节约或企业的有利可图的采用行为。

---

## 23. Human-LLM Workflows in Knowledge Engineering: Patterns, Design Dimensions and Opportunities

**arXiv ID:** 2612.23005 | [PDF](https://arxiv.org/pdf/2612.23005v1)

**作者:** Lise Stork `[一作]` (University of Amsterdam), Milan Markovic `[通讯]` (University of Aberdeen)

**通讯引用:** 1107 | [OpenAlex ID](https://openalex.org/A5001900239)

**关键词:** `Human-Computer Interaction` `Data-Centric Learning` `Large Language Model` `Text` `Review/Survey Paper`

知识工程需要知识工程师与领域专家之间的紧密协作，才能将人类专业知识转化为形式化的语义表示，而这一过程难度大、耗时长、成本高。融合大语言模型与人类专长的混合式工作流程旨在结合二者互补优势，以获得更高的可靠性与可扩展性，但要实现这一潜力，需要系统性地考虑工作如何在人类与大语言模型智能体之间进行分解、分配与协调。本文从众包与人机交互研究的视角考察混合式人机工作流程，提炼出若干设计维度，并将其操作化为一套编码方案，用于对混合式知识工程工作流程的相关论文进行标注。对25篇论文的分析表明：当前工作流程大多是围绕粗粒度任务组织的顺序式流水线，这些任务只是对传统知识工程方法步骤的映射；人类主要充当大语言模型生成内容的操作者与审核者，而非平等的协作者；众包中一项关键的质量保障机制——并行冗余——在大语言模型生成环节基本缺失；任务分解仍有待深入探索，限制了实施针对性人类监督与质量控制的机会。基于这些发现，作者讨论了混合式知识工程工作流程中存在的空白与尚未被充分探索的设计机会。

---

## 24. Measure Once, Search Anywhere: Cross-GPU Energy Prediction for Sustainable Model Design

**arXiv ID:** 2612.22986 | [PDF](https://arxiv.org/pdf/2612.22986v1)

**作者:** Zeyu Yang `[一作]` (University of Oxford), Wes Armour `[通讯]` (University of Oxford)

**通讯引用:** 1719 | [OpenAlex ID](https://openalex.org/A5080149070)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Classification` `Computational Efficiency` `Neural Architecture Search` `Optimization` `Convolutional Neural Network` `Transformer` `Image` `Tabular`

已部署视觉模型的能耗同时取决于其模型架构与所运行的GPU，然而当前面向目标设备进行模型设计时，必须直接在该设备上对候选模型进行实测。作者提出了MOSA（Measure Once, Search Anywhere，一次测量、随处搜索）——一种硬件感知型模型设计框架，其能耗预测器（能耗代理模型）仅需在一组参考GPU上测量一次，即可迁移至未见过的设备而无需额外性能剖析。该框架采用基于主成分分析（PCA）的异常路由器，仅依据硬件规格参数即可判断：对于给定的目标GPU，应由梯度提升树还是由表格Transformer集成模型来充当能耗预测器；这一机制使跨GPU的能耗预测在训练阶段未见过的设备上仍将平均绝对百分比误差（MAPE）保持在10%以下。模型精度则通过零成本代理指标的对数z分数集成来估计，无需训练任何候选模型。这两个代理模型共同支撑起一种多目标进化搜索方法，可在硬性能 joule（焦耳）预算约束下，为实践者尚未拥有的GPU搜索模型，并在单个工作站上于30分钟内返回帕累托最优的卷积神经网络（ConvNet）。据报告，在ImageNet-1K上采用统一训练方案训练时，与强高效基线模型相比，所发现的模型在精度相当的情况下能耗降低约40%，或在能耗相当的情况下将top-1精度提升2.5%。

---

## 25. From dietary data to dietary decisions: building reliable agentic AI systems for precision nutrition

**arXiv ID:** 2612.22979 | [PDF](https://arxiv.org/pdf/2612.22979v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Recommendation System` `Safty and Privacy` `Data-Centric Learning` `Agentic AI` `Multimodality` `Time Series` `Biomedical Data` `Review/Survey Paper`

这篇观点性论文聚焦于构建可靠人工智能精准营养系统所面临的挑战，考察了膳食、行为与生理数据日益丰富（这些数据通过食物影像、可穿戴传感器、连续血糖监测和自我追踪等方式产生）与用于解读这些数据的营养学知识碎片化、代表性不均之间的落差。作者指出，最具价值的纵向膳食数据中有一部分掌握在商业平台的专有系统之中，由此造成了个体层面的精细化暴露与反应数据同可用于解读的证据基础之间的根本性错配。论文综述了数据基础、新兴的智能体架构，以及在从膳食评估向由多模态信息整合与预测模型支持的个性化、自适应膳食决策转变过程中所涉及的治理挑战。作者认为，要可信地部署此类系统，将需要具有代表性的数据基础设施、透明的验证框架、保护隐私的数据共享机制，以及与赋予日益自适应的人工智能系统的决策权限相匹配的监管。

---

## 26. MIA: Runtime-Reconfigurable Access to Model Internals in LLM Inference Engines

**arXiv ID:** 2612.22967 | [PDF](https://arxiv.org/pdf/2612.22967v1)

**作者:** Yunhua Fang `[一作]` (Rensselaer Polytechnic Institute), Pin-Yu Chen `[通讯]` (IBM Research)

**通讯引用:** 32628 | [OpenAlex ID](https://openalex.org/A5050344371)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

随着大语言模型与智能体的部署范围不断扩大，运行时监控与干预变得日益重要，这要求推理引擎在单个批处理步骤中接受面向不同层、不同词元和不同向量的多样化请求，同时仍要满足延迟目标。现有推理引擎主要为高吞吐文本生成而优化，并未针对此类异构请求进行高效处理，而近期一些弥合这一差距的系统则各自付出了代价，即以吞吐量、写访问权限、模型支持或内部数据类型为交换。作者提出了 MIA，这是一个面向原生 vLLM 服务器的插件，可通过两个组件以接近原生的效率捕获并引导模型内部状态：调度器（Scheduler）在每一步之前根据当前批次决定每个请求应读取或写入什么内容，并将该决策转化为一条路由条目；信使（Courier）则在后台将 CUDA 图产生的结果移出 GPU，并与模型自身的输出一起返回。在开环到达、且请求涉及不同层的场景下，在每秒 1 至 16 个请求的范围内，MIA 生成每个输出词元的速度比现有支持在服务期间按请求捕获隐藏状态的系统快 2.9–14.1 倍。该实现已开源发布。

---

## 27. W3alpha: A News-to-Alpha Benchmark for Utility-Driven Web3 Recommendation and Trading Backtesting

**arXiv ID:** 2612.23017 | [PDF](https://arxiv.org/pdf/2612.23017v1)

**作者:** Jining Luan `[一作]` (CoinMeta), Youhua Li `[通讯]` (City University of Hong Kong)

**通讯引用:** 1421 | [OpenAlex ID](https://openalex.org/A5061574958)

**关键词:** `Information Retrieval` `Recommendation System` `Data-Centric Learning` `Text` `Time Series` `Benchmark` `Finance Related`

面向新闻平台的推荐系统传统上以点击率等用户参与度指标进行优化，但在Web3这类信息具有高度时效性和决策导向性的专业领域中，仅凭排序质量无法完整刻画推荐价值。为弥补这一不足，作者提出了W3alpha——一个基于工业级Web3信息平台的News-to-Alpha基准数据集，其涵盖长达四年的人工标注新闻与多样化的用户交互行为，并配有与市场数据对齐的毫秒级时间戳。除标准的推荐基准评测之外，W3alpha还提供了一套量化交易评估协议，可将推荐的新闻转化为结构化的情绪化语境，并在统一的执行约束与市场摩擦条件下衡量下游效用。作者使用多种推荐模型和受控回测对W3alpha进行了评估，同时考察排序质量与下游交易效用。结果表明，回测能够补充排序指标，揭示不同市场条件下的收益与风险模式以及情绪一致性。

---

## 28. Multimodal Learning Analytics for Engagement Pattern Recognition in Collaborative Learning

**arXiv ID:** 2612.23008 | [PDF](https://arxiv.org/pdf/2612.23008v1)

**作者:** Stella Xin Yin `[一作]` (Nanyang Technological University), Nancy F. Chen `[通讯]` (Agency for Science, Technology and Research)

**通讯引用:** 5166 | [OpenAlex ID](https://openalex.org/A5014190404)

**关键词:** `Human-Computer Interaction` `Recognition` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality`

本文旨在解决协作学习环境中对学生投入状态进行理解的难题，提出了一种分层式多模态学习分析（MMLA）框架，利用大语言模型动态识别投入模式。作者指出，现有的多模态学习分析方法往往聚焦于个体学习者，偏重视觉信号而忽视对话交互动态，并将丰富的行为数据简化为数值预测，因而无法捕捉主动学习的内在机制。他们的方法整合了言语对话与非言语行为线索，超越了静态评分，转而以可解释的描述性形式识别并表征不断演变的投入轨迹。该框架在一项包含1,072段视频录像的数据集上进行了评估，这些数据来自13个小组在计算思维课程中完成的102项结对编程任务，结果表明该框架能够有效提取并聚合多模态特征以追踪投入模式。作者认为，这项工作提供了可操作的、数据驱动的协作学习过程洞见，对教学实践与干预设计具有启示意义。

---

## 29. Understand Once, Retrieve Many Times: SAADI for Single-Pass Retrieval of Distributed Evidence in Long Documents

**arXiv ID:** 2612.23014 | [PDF](https://arxiv.org/pdf/2612.23014v1)

**作者:** Zeinab Sadat Taghavi `[一作]` (Ecole Polytechnique Fédérale de Lausanne), Andreas Marfurt `[通讯]` (Lucerne University of Applied Sciences and Arts)

**通讯引用:** 266 | [OpenAlex ID](https://openalex.org/A5061833911)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

长文档检索在相关证据分散于相距较远的段落或需要多跳推理时变得尤为困难，尤其是在检索预算有限的情况下。单次检索的 top-k 检索器在查询时具有可预测的计算开销与延迟，而智能体式（agentic）系统则通过分多步阅读文档来追求更高的召回率。本工作将渐进式文档理解前移至索引阶段，使单次检索的 top-k 检索器无需查询时的大模型调用或自适应轨迹即可从中受益。所提出的方法 SAADI（文档信息的有状态累积）通过每个分块一次状态更新调用构建与查询无关的文档状态，维护一个活跃实体记忆和前缀的层次化摘要，同时原始分块仍作为检索与证据单元。在查询时，辅助记忆与摘要分数在一个 top-k 检索过程中与稀疏或稠密基础检索器融合。索引阶段的调用（包括摘要折叠）在任何查询到来之前即已固定，默认配置下每个分块最多 1.25 次；每次调用的上下文长度仅随文档长度对数增长，新增分块可扩展状态而无需重建。在四个数据集和五种检索器上，SAADI 将 HR@10 相比基础检索器提升 0.3 至 12.4 个点（在 BM25 下为 1.1 至 4.0 个点），在 40 个数据集-检索器-深度组合中有 34 个排名第一或第二，并在 20 组对比中的 16 组优于智能体式检索器，且平均证据暴露量相当。这些增益在 256K token 上下文以及不同证据跳数下依然保持。在超过每个文档的盈亏平衡查询次数后，智能体式的查询时开销将超过 SAADI 的一次性构建成本。消融实验表明，实体记忆与摘要信号各自都能独立提升检索效果，而融合两者在所有设置下均为最佳。作者认为，分布式与多跳证据背后的文档级关联因此可以在索引阶段一次性建立，其成本在首次查询之前即已可知。

---

## 30. Client-Side Measurement of Free-Tier LLM Inference: Server-Side TTFT Tails and Reasoning Overhead across Three Providers

**arXiv ID:** 2612.22965 | [PDF](https://arxiv.org/pdf/2612.22965v1)

**作者:** Feilian Huang `[一作]` `[通讯]` (Independent Researcher), Feilian Huang (Independent Researcher)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Anomaly Detection` `Large Language Model` `Text` `Time Series` `Benchmark`

本研究基于2026年9月25日至2026年9月29日期间采集的6,604个客户端探测样本，在三个免费层大模型推理服务（Groq gpt-oss-20b、Gemini flash-lite 和 Mistral ministral-3b）上以每3分钟每提供商一次请求的节奏进行探测，对HTTP 429限流响应与首token时延（TTFT）分布展开取证式分析。作者发现，Groq 36.2%的拒绝率源于探测自身20万token/日配额的耗尽——其超额订阅token预算达1.52倍（每请求631.3个token，在480次/日的探测节奏下约产生317次请求）；而Gemini 23.6%的拒绝则反映免费层请求配额耗尽，且按日呈间歇性分布；按日累积分析在数学上要求存在探测之外的共同消费者，这与其他实验的日志记录相吻合。Mistral仅产生一次429，且为真实的提供商侧backend_out_of_capacity错误。9月28日观察到一种不同的提供商侧现象：Gemini返回107个HTTP 5xx错误、11次超时和71个慢样本，且429数为零，其中包括在太平洋标准时间06:00–09:00达到峰值的5xx风暴，随后是11:00–14:00达到峰值的慢尾事件。这一发现迫使作者明确撤回其先前关于Gemini日间服务远差于夜间的论断，并将其归因于配额伪影；平滑的按小时429梯度被揭示为配额污染日、提供商故障日与平静日混合而成的伪影。在成功请求中，9.8%的Gemini样本TTFT超过10秒（1,547个中的151个；p99为44.8秒，95%置信区间[31.7, 61.8]秒），12小时分箱的慢样本比例介于2.3%至28.8%之间，且该肥尾集中于新架构样本（慢样本比例12.92%对6.60%，置信区间不重叠），使得新增的探测前握手成为一个未解决的混杂因素。Groq表现出中位数为574毫秒的推理token前缀，约占其可见TTFT的一半；Mistral则达到99.9%的成功率。本研究的方法论贡献在于将429响应体、按日累积分析与跨实验日志相结合，以区分自致的配额耗尽与真实的提供商侧限流，但需注意所有测量仅基于免费层且依赖客户端时钟。

---

## 31. Let Solvers Reason and Models Understand: Proof-Obligation-Guided Bridging

**arXiv ID:** 2612.22994 | [PDF](https://arxiv.org/pdf/2612.22994v1)

**作者:** Huan Sun `[一作]` (Shanghai Artificial Intelligence Laboratory), Xia Hu `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**通讯引用:** 38355 | [OpenAlex ID](https://openalex.org/A5068477431)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

将用于自然语言理解的大语言模型与用于严格推理的符号求解器相结合的神经符号方法面临一项关键挑战：即使各个自然语言语句都被忠实地形式化，语义相关的表达式仍可能被映射为符号上互不相关的谓词，从而导致下游符号推理失败。为解决这一问题，作者提出了义务制导桥接（Proof-Obligation-Guided Bridging，POGB）方法，该方法在自动形式化过程中维护一张接地表，记录每个形式化元素所对应的自然语言语义接地。当符号求解器遇到未能解决的证明义务时，POGB 会识别候选的语义桥接，并利用大语言模型依据所记录的接地信息对其进行评估，从而在恢复形式化表示中缺失的语义关系的同时，将所有逻辑推理保留在求解器的控制之下。理论分析证明了 POGB 的可靠性（可靠性/正确性），并且在多种逻辑推理基准上的大量实验表明了其优越的性能。

---

## 32. Chain-of-Thought Reliance does not Guarantee Monitorability

**arXiv ID:** 2612.22997 | [PDF](https://arxiv.org/pdf/2612.22997v1)

**作者:** Connor Dilgren `[一作]` (University of Maryland), Sarah Wiegreffe `[通讯]` (University of Maryland)

**通讯引用:** 12224 | [OpenAlex ID](https://openalex.org/A5079108871)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Adversarial Attack` `Transformer` `Large Language Model` `Chain-of-Thought` `Prompt Engineering` `Text`

本文首次对思维链（CoT）可监控性——即监控器判断模型是否正在采取不良行为的能力——如何随任务难度和CoT依赖度变化进行了系统的实证研究，对"提高任务难度会迫使模型更依赖CoT并减少事后合理化，从而提升可监控性"这一主流假设提出了挑战。在基于提示的可监控性评估中（监控器检查模型是否使用了带偏的输入特征），提高CoT依赖度并未改善可监控性，反而可能使其下降最多30个百分点；在某些设置下，这种下降与模型在更难的任务上生成更长的CoT相关，作者提出了一种简单的截断启发式方法，可挽回最多16个百分点。在秘密副任务评估中（模型被对抗性地诱导在不被监控器察觉的情况下完成隐藏副任务），提高CoT依赖度消除了模型在不进行言语化的情况下完成副任务的能力，但其他监控规避策略依然存在，且不会因依赖度提高而减弱。总体而言，作者发现，尽管提高CoT依赖度有助于解决因缺乏言语化而导致的这一狭义类别的监控错误，但仅凭这一点并不能保证CoT的可监控性。

---

## 33. Episod: KV-Cache Affinity Routing for Distributed Multi-Turn LLM Serving

**arXiv ID:** 2612.22988 | [PDF](https://arxiv.org/pdf/2612.22988v1)

**作者:** Hemanth HM `[一作]` `[通讯]`, Hemanth HM

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

大语言模型推理引擎会缓存共享序列前缀的键值（Key-Value）激活值，以避免对提示词进行重复计算；但当多个工作节点位于轮询或最小连接数等无状态负载均衡器之后时，多轮请求仅有 1/K 的概率抵达持有其先前 KV 缓存的那个副本（K 为工作节点数），由此产生的缓存未命中会迫使系统重新计算，从而拉长首词元时间（TTFT）。作者提出了 Episod——一个用 Rust 编写的异步反向代理网关，它通过对会话标识符或共享提示词前缀进行哈希，将其映射到由带权虚拟节点构成的一致性哈希环上，从而将多轮请求路由至持有相应缓存 KV 状态的副本，并配备健康检查熔断机制以绕开故障工作节点。在集群成员关系稳定的情况下，Episod 能够保持近乎完美的副本亲和性。在一个包含 4 个工作节点、共享前缀长度为 4,096 个词元、每轮 512 个词元的分析模型中，Episod 将前缀缓存命中率从 25.0% 提升至 98.2%，将第 2 轮的 TTFT 从 865 毫秒降至 104 毫秒（降幅达 88.0%），并使预填充阶段的浮点运算量减少了 75.9%。在针对本地推理引擎的实际 HTTP/SSE 套接字基准测试中，该代理仅引入 1 毫秒的额外开销，同时将第 2 轮和第 3 轮的 TTFT 分别降低了 47.5% 和 54.5%。

---

## 34. Making Every Willow Area Contiguous: Observations on Storage and Range Reconciliation

**arXiv ID:** 2612.22983 | [PDF](https://arxiv.org/pdf/2612.22983v1)

**作者:** Elvio G. Amparore `[一作]` `[通讯]` (Universit`a di Torino), Elvio G. Amparore (Universit`a di Torino)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency`

本文研究了可同步的层级式对等数据所采用的 Willow 数据模型中的存储与范围协调问题，该模型被 Earthstar 分布式存储协议所使用：命名空间内的条目（Entry）由三个坐标（子空间、层级路径和时间戳）来描述，而其规范既定义了一般性的三维范围，也定义了一种更受限的"区域"（Area）概念——其子空间要么取某个精确值、要么不受限制，其路径表示一个前缀锥，其时间戳则是一个普通区间。文中分析了两种具体实现作为参照：一种 TypeScript 实现在条目集合上维护三种字典序坐标顺序，一种 Rust 实现维护一种"子空间—路径—时间戳"顺序，并在查询与该顺序不对齐时对较大的边界扫描进行过滤；两者在每个被维护的坐标索引中都为每个逻辑条目存储一个代表项。作者证明，在这一设计族中，不存在任何一种对子空间、路径和时间戳的字典序排列能使所有 Willow 区域都连续，即便同时维护全部六种排列，仍会有某些形状的区域不连续。为克服这一点，本文提出了 AreaScopeIndex，它对条目与区域作用域之间派生的归属关系进行反规范化：为每个条目物化其在所有祖先路径前缀上的归属关系，既包括条目所属的精确子空间，也包括子空间不受限制的作用域，且每个物化作用域内的条目按一种以时间戳优先的规范顺序存储。在该方案下，每个 Willow 区域——包括"路径加时间戳"以及"子空间加路径加时间戳"的情形——都恰好成为一个有序索引中的一段连续范围，从而将一次区域查询归约为一个物化作用域加一个时间戳区间。

---

## 35. An Evidence-Constrained Multi-Agent Framework Driven by LLM for Auditable Mechanical Design with Closed-Loop Design-Analysis Verification

**arXiv ID:** 2612.22966 | [PDF](https://arxiv.org/pdf/2612.22966v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Multimodality`

本文针对将大语言模型智能体应用于长周期机械设计时存在的若干不足展开研究，具体包括：通过检索增强生成获取的知识未被强制作为计算前提、仅以对话历史表示工程状态时可靠性不足、由于缺乏面向参数变更的依赖感知失效机制而导致过时结果不断传播，以及过程规范依赖脆弱的提示词而非代码级强制约束。为解决这些问题，作者提出了一种证据约束的多智能体框架，该框架围绕建构性可审计性范式构建，包含三个相互关联的机制：证据准入规则，要求每个参数在向下游传播之前必须具备来源、依据、理由和生命周期状态；依赖感知的递归失效机制，在输入发生变更时将受影响的计算与几何数据标记为过期；以及代码层面的硬编码门控机制，在工具层拒绝无效或不完整的操作。一个主控设计智能体负责协调CAD建模与CAE分析智能体，通过MCP桥接驱动Autodesk Inventor与ANSYS Workbench，并将冻结参数编译为建模契约，从结构上防止几何生成使用无效数据。该方法通过四项机构性实验和两个工程案例研究进行了验证。递归失效机制使过时数值向下游泄漏的比例降低了86.9%，且无误报；代码级门控机制将错误工具执行序列的成功率从9.2%降至2.6%。两个案例研究均实现了Inventor与ANSYS之间的闭环集成，并具备完整的参数可追溯性。

---

## 36. OPTAgent: From Standalone Solvers to Deployment-Aware Solver Ecosystems

**arXiv ID:** 2612.23020 | [PDF](https://arxiv.org/pdf/2612.23020v1)

**作者:** Hanyang Jiang `[一作]` (Georgia Institute of Technology), Russell Bent `[通讯]` (Los Alamos National Laboratory)

**通讯引用:** 6118 | [OpenAlex ID](https://openalex.org/A5088880250)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Agentic AI`

本文研究了为给定问题实例选择合适的优化方法与配置这一难题——随着数值优化算法工具箱的不断扩充，该任务正变得日益困难。作者提出了OPTAgent，一个智能体式策略合成框架，它利用大语言模型从一组优化求解器中构建方法选择与配置策略。在离线发现阶段，大语言模型提出并搜索一个紧凑的决策树策略空间，这些策略用于将计算预算分配给特定方法及其配置，以求解问题集合。在部署阶段，所得的编译后确定性策略将完全取代大语言模型，从而避免执行过程中黑箱式方法选择所带来的可靠性风险。该框架的设计将可用计算资源作为方法选择中的一个重要维度加以考虑，这在必须在有限时间和共享资源约束下求解大量问题时尤为相关。

---

## 37. The Social Mind of LLMs: Psychometric and Decision Bias Profiling of Large Language Models

**arXiv ID:** 2612.23021 | [PDF](https://arxiv.org/pdf/2612.23021v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

随着人类心理测评量表日益被应用于大语言模型（LLMs），本研究考察了LLMs中显式问卷得分是否能够反映类人的潜在心理结构，并能否预测内隐决策偏差。研究对Llama、GPT和DeepSeek三个大语言模型进行了100次重复施测，使用的测量工具包括大五人格量表、矛盾性别主义量表以及针对移民的经典偏见与现代偏见量表，提示词在语言（英语与葡萄牙语）、文化情境（爱尔兰与巴西）和人格框架（中性、特权化、边缘化）等方面进行了变化。内隐偏差通过模拟招聘决策进行测量，涉及六个职业，候选人在性别、社会经济背景和移民身份上有所不同。验证性因子分析、法则网络检验和内部一致性检验表明，在标准的效度与信度标准下，LLMs未能再现人类的潜在心理构念，但反应剖面稳定性作为一种更适用于人工智能系统的信度指标显现出来。招聘模拟揭示出显著偏差：所有模型均表现出排外倾向，Llama呈现强烈的性别角色刻板印象并系统性地排斥移民候选人，DeepSeek始终偏好本土男性，而GPT的偏差在领导型与技术型岗位上因语言不同而变化。尽管未能复制人类的法则网络，显式得分——包括敌意性别主义与善意性别主义以及经典种族主义——仍能显著预测候选人选择，揭示出交叉性刻板印象。作者据此认为，人类心理问卷不应直接应用于大语言模型，并建议优先采用反应剖面稳定性指标、题目层面的分析以及针对人工智能的专门心理测量学验证。

---

## 38. QueEn: Query Enrichment for KV Cache Eviction in Long Reasoning

**arXiv ID:** 2612.23010 | [PDF](https://arxiv.org/pdf/2612.23010v1)

**作者:** Hyunwoo Je `[一作]` (Seoul National University), Jonghyun Choi `[通讯]` (Seoul National University)

**通讯引用:** 6169 | [OpenAlex ID](https://openalex.org/A5073483751)

**关键词:** `Databases` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本工作针对现有长推理推理场景下KV缓存淘汰方法的一个问题：这些方法仅依据最近若干token的查询（query）对缓存的键值对进行打分，从而低估了后续解码步骤仍然需要的KV对，因为这些查询只覆盖了近期上下文，且在因果掩码下无法关注窗口内更靠后的token。作者提出了查询增强方法（Query Enrichment，QueEn），这是一种无需训练的方法，它对近期token的查询进行优化，使每个查询都能反映窗口内的全部token（窗口内优化），并复用来自先前推理步骤和输入提示的已优化查询（跨上下文复用），同时辅以一种批次可扩展的复用调度机制，以降低复用查询所占的峰值GPU显存，从而实现更高吞吐的服务。在三个长推理基准上的评估表明，QueEn始终优于现有的淘汰方法；其中在LiveCodeBench上，它在KV显存占用减少5.2倍的情况下达到了与完整KV缓存相当的准确率，并实现了4.1倍的吞吐提升。

---

## 39. A Network Tomography Approach to Impute Missing OD-Data in an IP/MPLS Network

**arXiv ID:** 2612.23007 | [PDF](https://arxiv.org/pdf/2612.23007v1)

**作者:** C. Risso `[一作]` (Instituto de Computación, Facultad de Ingeniería, UdelaR), M. Lucero `[通讯]` (Instituto de Computación, Facultad de Ingeniería, UdelaR)

**关键词:** `Networking and Internet Architecture` `Optimization` `Graph` `Tabular`

在IP/MPLS转运网络中，准确估计接入点（PoP）之间的源宿（OD）流量矩阵对网络运营与规划至关重要，然而OD矩阵对应的是由标签交换路径（LSP）所承载的流量，其统计信息不像物理接口测量那样完全标准化且始终可靠。本文提出了一种网络层析成像方法，将部分且可能不可靠的LSP测量与准确的接口流量统计相结合以估计OD流量。作者利用真实测量数据刻画流量模式，并在依据这些观测结果校准的合成数据集上评估所提出的模型。实验结果表明，即使LSP测量不完整且不完善，该方法仍能准确重建OD流量。

---

## 40. Mixture-of-Quants: Hosting High-Precision LLMs at Low-Precision Memory Bandwidth

**arXiv ID:** 2612.23031 | [PDF](https://arxiv.org/pdf/2612.23031v1)

**作者:** Junade Ali `[一作]` (Alan Turing Institute), Chris Hicks `[通讯]` (Alan Turing Institute)

**通讯引用:** 726 | [OpenAlex ID](https://openalex.org/A5080048241)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Compression` `Transformer` `Large Language Model` `Text`

单用户大语言模型推理受限于内存带宽，因为每生成一个 token 都需要从内存中读取全部权重；虽然将权重量化到 4 比特可使传输量相对 8 比特减半，但会可测量地降低推理质量。为解决这一问题，本文提出了混合量化（Mixture-of-Quants，MoQ）机制，其利用了如下观察：在每个解码步骤中，4 比特模型最高两个 token 概率之差（top-2 softmax 间隔）可以指示 8 比特权重是否会给出不同的输出。默认情况下，MoQ 以 4 比特解码每个新 token，但当该间隔低于某一阈值时，会用 8 比特权重重新计算该 token；这些 8 比特权重被存储为一个 4 比特主平面加一个 4 比特残差，因此总存储量与 8 比特模型相当，而对大多数 token 只需读取每个权重 4 比特。在三种 27B–31B 参数规模的架构上、约 30 万个评分位置上，该间隔以 0.93–0.95 的 AUROC 预测 4 比特与 8 比特的输出不一致，能捕获 80% 的不一致，而仅需对 12%–16% 的位置进行升级。在 3,000 道配对的 SuperGPQA 问题、32,768 token 推理预算下，对 31% 的 token 进行升级可将准确率从 57.2%（4 比特）提升至 58.9%，与 8 比特模型完全一致（58.9%，McNemar p = 1.000），并显著优于 4 比特（p = 0.010）。通过在 GH200 超级芯片上进行物理实验，在 HBM3（3,850 GB/s）与 Grace LPDDR（84 GB/s）之间迁移权重，作者表明 MoQ 相对 8 比特的吞吐优势随带宽下降而从 1.38× 单调提升至 1.70×，并且将很少被读取的残差平面放置在慢速内存中，相比将这些字节均匀分布可获得 3.9× 的加速——这是统一的 8 比特模型无法利用的权衡。

---

## 41. Decoding User Satisfaction from EEG During Generated Image Evaluation

**arXiv ID:** 2612.23009 | [PDF](https://arxiv.org/pdf/2612.23009v1)

**作者:** Junzi Zhang `[一作]` (Shandong University), Tom Gedeon `[通讯]` (Curtin University)

**通讯引用:** 10273 | [OpenAlex ID](https://openalex.org/A5030379402)

**关键词:** `Human-Computer Interaction` `Classification` `Reinforcement Learning from Human Feedback` `Transformer` `Image` `Biomedical Data` `Time Series` `Benchmark`

文生图生成质量的评估通常依赖于自动指标或显式的用户评分，而这些方式只能捕捉用户满意度中既有价值又不完整的侧面。本工作考察在生成图像评估过程中记录到的脑电（EEG）活动能否用于推断用户对生成图像的满意度，并将该问题建模为一个脑电解码问题。作者构建了BLID，一个面向生成图像评估的脑电数据集，采集自10名被试，包含1,300个试次，并附有一致性校验过的满意/不满意标签；同时，作者对手工特征分类器与端到端脑电解码模型在二分类满意度解码任务上进行了基准测试。在跨试次（within-subject）协议下，LaBraM取得了最佳性能，准确率为80.68%，AUROC为87.91%；SVM则达到77.85%的准确率和86.58%的AUROC。时间维度、空间维度以及被试层面的进一步分析刻画了解码性能在脑电时间窗、通道和被试之间的差异。这些结果为“脑电信号在生成图像评估过程中确实携带与满意度相关的信息”这一论断提供了初步证据。

---

## 42. Preserving batch authorization under recipient aggregation

**arXiv ID:** 2612.23000 | [PDF](https://arxiv.org/pdf/2612.23000v1)

**作者:** Juliana Tsui `[一作]` `[通讯]`, Juliana Tsui

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Safty and Privacy` `Optimization` `Finance Related`

本文研究的问题是：批量支付虽可摊销审批开销，但重复收款方仍会导致地址的冗余传输与余额更新，而简单地将支付聚合则会改变签名者所批准的有序对象并抹去记录级别的可审计性。作者提出一种执行变换方法，可解码批量内的收款方字典、对原始扁平式或索引式 Merkle 承诺进行认证，并在保留每一个有序结算事件的前提下合并余额写入；同时给出了一个条件性精化定理，证明经授权的账本状态转移与事件载荷的等价性。作者配套实现了 Solidity 版本，保留所继承的直接执行器，并可独立地关闭编码压缩与写入合并，从而能够在由四个节点组成的 FISCO-BCOS 网络上将这两种机制分离考察，覆盖 480 个确认性工作负载与 48 个状态/顺序鲁棒性工作负载。在 1024 笔支付义务、102 个不同收款方的设置下，组合方法在使用扁平承诺时使生命周期 gas 降低 54.33%，在使用重建的 Merkle 根时降低 44.93%，执行输入字节数减少 41.63%；然而仅做编码本身会增加 gas 开销，且当所有收款方均唯一时会暴露出变换开销，这促使作者提出一条在确认前即被冻结的选择规则，在保守的复用区域之外保留直接执行，以避免所观察到的性能回退。上述结果基于合成工作负载以及单一主机上的封闭应用账本，作者指出外部代币行为及其他 gas 计价规则仍需单独验证。

---

## 43. What If Recommender Systems Were Circuits?

**arXiv ID:** 2612.22996 | [PDF](https://arxiv.org/pdf/2612.22996v1)

**作者:** Matteo Attimonelli `[一作]` (Politecnico di Bari), Pasquale Minervini `[通讯]` (University of Edinburgh)

**通讯引用:** 8907 | [OpenAlex ID](https://openalex.org/A5019106673)

**关键词:** `Information Retrieval` `Recommendation System` `Representation Learning` `Computational Efficiency`

推荐系统研究大多集中于学习更丰富的用户与物品表示以及设计新的目标函数，然而许多方法仍将用户—物品交互建模为通过点积实现的简单因式分解。本文从概率视角重新审视这一因式分解组件，探讨在不重新设计底层推荐架构的前提下，它能否支持可处理（tractable）的概率推断与学习。作者提出了 CiRe——一种可插拔的交互头，用非负的平方电路多项式（squared circuit polynomial）替代通常的点积，从而得到一个可处理的生成式模型，可通过极大似然进行训练，由此避免了负采样，并支持对用户—物品交互进行概率查询。在九种推荐架构和五个数据集上，CiRe 常常能够持平或提升 top-k 排序性能，其中电路参数化与似然训练相结合时效果最佳。对于简单的编码器，去除负采样还能缩短训练时间，不过更丰富的架构会表现出不同的计算权衡，作者对此进行了分析。

---

## 44. Cascade-Balanced Optimization: Learning to Interact with Rules for E-commerce Relevance Modeling

**arXiv ID:** 2612.22992 | [PDF](https://arxiv.org/pdf/2612.22992v1)

**作者:** Xizi Luo `[一作]` (Beihang University), Zian Zhai `[通讯]` (Shanghai Dewu Information Group Co., Ltd.)

**关键词:** `Information Retrieval` `Classification` `Recommendation System` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究了电商搜索相关性建模这一难题，该问题往往依赖于细粒度的领域规则，而现有大语言模型方法通常通过提示工程、外部检索或奖励设计来处理这些规则。作者提出了一种可学习的规则交互机制：模型从紧凑的规则索引中为每个查询-商品对选取适用规则，环境再返回其完整文本以供后续推理和分阶段决策。由于由此产生的结构化轨迹在组件长度和决策深度上差异显著，标准的词元级目标函数会将优化权重与词元数量及轨迹深度隐式耦合；为解决这一问题，作者提出了级联平衡优化（Cascade-Balanced Optimization, CBO），该方法在语义单元和激活决策阶段两个层级上对目标进行分层归一化，并同时应用于监督微调和分组相对策略优化。在一个包含6万个查询-商品对的工业基准数据集上，该方法取得了85.83%的准确率和83.77%的宏平均F1值，分别比最强的结构化强化学习基线高出1.24和1.53个百分点；消融实验也验证了可学习规则交互、级联平衡聚合与动态采样各自的贡献。

---

## 45. SkillRefiner: Offline Skill Refinement from Historical Agent Traces

**arXiv ID:** 2612.22969 | [PDF](https://arxiv.org/pdf/2612.22969v1)

**作者:** Anirudh Khatry `[一作]` (The University of Texas at Austin), Graham Neubig `[通讯]` (OpenHands)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

技能能够捕捉程序性知识，帮助智能体完成复杂任务，但现有的技能优化方法需要通过生成带有候选技能的新轨迹来改进指令，当环境不可重放或监督信号仅在部署之后才出现时，这类方法可能代价高昂甚至不可行。为此，本文提出了 SkillRefiner，一种离线方法，它利用历史执行轨迹和观测到的结果来优化已部署的智能体技能，而无需新的环境交互。该方法对长轨迹进行摘要，对重复出现的行为和失败模式进行聚类，并从每个聚类中导出有针对性的编辑：成功聚类用于强化有效行为，失败聚类则生成防护规则与流程性纠正，并对照支撑证据进行校验。作者在电子表格操作、数学推理和生产环境拉取请求（pull-request）审查三类任务上进行了评估，报告称 SkillRefiner 在所有设置下均优于大模型撰写和人工撰写的技能，同时其优化所消耗的 token 数量比同类优化方法少 1.4–42 倍。

---

## 46. Balanced Hypergraph Partitioning in the Hyperedge-Stream Model

**arXiv ID:** 2612.22993 | [PDF](https://arxiv.org/pdf/2612.22993v1)

**作者:** Christian Schulz `[一作]` (Heidelberg University), Christian Schulz `[通讯]` (Heidelberg University)

**通讯引用:** 13844 | [OpenAlex ID](https://openalex.org/A5101948098)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Graph` `Benchmark`

平衡k路超图划分是许多应用中的关键预处理步骤，但高质量的多层划分器要求将整个超图置于内存中，对于超大规模实例这并不可行，当所需划分仅占其所支撑计算时间的一小部分时，这种开销也难以承受。现有的流式超图划分器工作在顶点流模型下，即每个顶点到达时附带其关联的网（net）列表。本工作提出了HedgeStream，一种面向超边流模型的流式算法，它可直接读取hMetis格式输入，并在每个流式遍中对文件进行一次顺序扫描。HedgeStream用固定容量的Misra-Gries草图替代了精确的逐顶点块亲和度，使其持久化状态的规模随顶点数加上一个关于块数的加性项增长，而与网数和引脚数无关；仅在第一遍中用于缓存常数条超边引脚的缓冲区会临时增加这一开销。当网数量达到顶点数量的数倍时（在本文实现的常数下约为两到五倍），逐顶点状态反而更小；低于该阈值时，顶点流式工具的逐网状态仍更小，这表明该模型将内存依赖从网转移到了顶点，而不仅仅是改变了流的顺序。在310个基准超图和六种k值上，HedgeStream单次遍历在连通性上较最先进的顶点流算法FREIGHT提升1.51倍，割网数在几何平均意义下改善1.15倍，而每引脚耗时约为FREIGHT的三倍；平均而言，它还以更低的时间和内存开销优于两种内存内划分器，在两个目标上均胜过HYPE，并在稀疏矩阵类实例上的连通性方面优于SIGHP。

---

## 47. Cognitive Digital Twins for Low-Altitude Networks: Environment-Aware Radio Modeling and Proactive Network Control

**arXiv ID:** 2612.22964 | [PDF](https://arxiv.org/pdf/2612.22964v1)

**作者:** Xinyi Wang `[一作]` (Beijing Institute of Technology), Zesong Fei `[通讯]` (Beijing Institute of Technology)

**通讯引用:** 10429 | [OpenAlex ID](https://openalex.org/A5005456828)

**关键词:** `Networking and Internet Architecture` `Optimization` `Reinforcement Learning from Human Feedback` `World Model` `Time Series` `Review/Survey Paper`

低空无线网络运行于高度动态的三维环境中，无线电传播与周边几何结构及网络配置强耦合，传统的测量触发式调整可能带来可观的信令与训练开销。为解决这一问题，本文提出了一种面向自治低空网络的三层数字孪生框架，由物理环境孪生、无线电环境孪生和网络决策孪生构成，共同支撑环境感知、无线电状态预测、候选动作的虚拟评估以及主动式网络控制，从而将传统仅做状态同步的数字孪生拓展为具备认知决策能力的支撑体系。文中特别梳理了无线电孪生从静态无线电地图向三维感知、干扰感知、可微分及动作感知模型的演进路径，该演进可支持预测式移动性优化、波束管理以及波束成形与切换的联合优化。文章还讨论了若干开放挑战，包括在不完整且时变的环境知识下进行孪生的持续更新、预测不确定性下的可信决策，以及实时复杂度约束下相互耦合的网络动作的协同优化。

---

## 48. Retry Safety in LLM Agents: Do Models Use or Misuse Idempotency Keys and Record Lookups?

**arXiv ID:** 2612.22975 | [PDF](https://arxiv.org/pdf/2612.22975v1)

**作者:** Boao Dong `[一作]` (Cornell University), Boao Dong `[通讯]` (Cornell University)

**通讯引用:** 78 | [OpenAlex ID](https://openalex.org/A5089920560)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究了当具有副作用的工具调用以结果未知的状态失败时，大语言模型智能体是否能恰当地利用 API 所能提供的安全机制，具体考察三种"杠杆"：可查询操作是否已实际执行的查询接口、可选的幂等键，以及错误信息本身。作者提出了 SafeRetry-Bench，该基准将 30 项任务的故障变体与控制变体配对，覆盖三种后端语义，并改变查询接口是暴露实际记录还是仅暴露聚合信息（如计数）。在六种智能体配置共 6840 次运行中，能够访问记录查询接口的智能体很少重复产生副作用（在错误信息含糊且无幂等键的故障运行中仅 0–7%），但当只有聚合信息可用时，所有智能体都出现退化：有的重复发送率高达 70%（不安全的重复执行），有的中止率高达 82%，且 95% 的重复执行运行最终以"成功"报告结束。另外两种杠杆并未弥合这一差距——错误信息只是在重复与中止之间做了取舍；探索性分析显示，幂等键仅对首次写入时就附带该键的智能体有效，而五种模型中有三种主要在重试时才添加该键，此时它已无法发挥去重作用。在智能体侧，一条仅两句话的指令（要求在写入前先读取状态）使完成率提升了 32–65 个百分点，但六种智能体中有四种的完成率仍比具备记录查询接口时低 23–28 个百分点。作者由此得出结论：重试安全性取决于两个层面——API 暴露了什么以及智能体做了什么——而对大多数智能体而言，记录查询是更可靠的一层，因为它不需要智能体预先预判失败的发生。

---

## 49. EDMA: An On-device Dynamic Neural Network Mapping Engine for Extreme-edge Accelerators

**arXiv ID:** 2612.23110 | [PDF](https://arxiv.org/pdf/2612.23110v1)

**作者:** Davide Nadalini `[一作]` (KU Leuven), Manuele Rusci `[通讯]` (KU Leuven)

**通讯引用:** 1550 | [OpenAlex ID](https://openalex.org/A5030025275)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Convolutional Neural Network`

当前面向极端边缘硬件加速器的部署框架所生成的映射调度方案均针对固定的DNN结构和输入维度进行定制，因而无法支持新兴自适应AI应用在运行时产生的计算可变性——此类应用中张量形状和算子参数会动态变化。为解决这一问题，作者提出了Edge Dynamic Mapper（EDMA），一种轻量级的在设备端映射引擎，可为极端边缘加速器上的动态DNN算子生成执行调度方案。在给定运行时张量维度的情况下，EDMA首先利用一个由学习型代价模型引导的、以吞吐量为目标的贪心搜索确定内存可行的主分块（main tile），该代价模型仅占用116字节内存；随后在第二阶段对分块顺序进行优化，以最大化数据复用并最小化内存传输。在一个由8核RISC-V加速器（配备256 KB片上便签存储器）构成的极端边缘平台上进行的评估表明，EDMA为卷积类工作负载生成的调度方案在吞吐量上与穷举搜索及当前最先进搜索方法相当，而所需的调度评估次数减少了6–12倍。在端到端动态DNN推理任务中，EDMA相较于当前最先进的动态映射器取得了1.65–5.81倍的加速，同时与静态部署方案的性能差距保持在10.9%以内，且仅引入4.3%的运行时开销。

---

## 50. A Memory-efficient Representation of the Quantum State Vector

**arXiv ID:** 2612.23101 | [PDF](https://arxiv.org/pdf/2612.23101v1)

**作者:** Suhas N Bharadwaj `[一作]` (PES University), Kaustav Bhowmick `[通讯]` (PES University)

**通讯引用:** 95 | [OpenAlex ID](https://openalex.org/A5036670136)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Physics Related`

本工作研究了面向量子线路模拟器的几何表示方法，并提出了一种量化态矢量，以尽可能降低存储需求并实现基于FPGA的硬件加速器。该方法采用非线性量化，在使用8比特时相比双精度浮点态矢量可将存储占用降低8倍。该硬件加速器使周期数减少了76–87倍，在50 MHz下相对于667 MHz的桌面CPU上以相同表示方式运行的软件实现，对10量子比特QFT而言获得了5.7倍的墙钟时间加速。然而，对于同一任务，它仍比桌面CPU上的优化软件模拟器慢7–25倍。此外，幅值估计器会随着需要转换的门的数量增加而使态的范数膨胀，因此8比特硬件结果对置换门和相位门是精确的，但对叠加门和旋转门而言会随线路深度增加而退化。

---

## 51. What Should a Planner Tell an Action Model? An Empirical Study of Context Conditioning in Vision-Language-Action Models

**arXiv ID:** 2612.23105 | [PDF](https://arxiv.org/pdf/2612.23105v1)

**作者:** Shuai Liu `[一作]` (S-Lab, Nanyang Technological University), Ziwei Liu `[通讯]` (S-Lab, Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Prompt Engineering` `Text` `Multimodality` `Benchmark`

本研究探讨了在智能体式机器人系统中，视觉-语言模型（VLM）规划器应向视觉-语言-动作（VLA）模型传递何种信息，从而回答VLA中的上下文条件化应如何最优组织这一问题。作者将上下文分解为四个层次——感知、知识、记忆与预测，并在六个VLA模型家族和三个基准测试上开展每次仅改变一个因素的受控实验。研究结果表明：文本上下文中可见的细节信息无助于提升性能，而未被观测到的信息只有在VLA训练时即使用该类信息才能带来收益；逐层探测显示，VLA会将不含任何有用信号的文本编码进动作预测中；冗余上下文并非没有代价，更长的改写文本和其他替代格式并未带来一致的增益，而完全移除上下文时成功率最多下降91个百分点；在七项RoboMME任务的主要对比中，使用9B和27B规划器的完整输出训练VLA，相比仅使用指令的基线可将成功率提升15至35个百分点，且以真实子目标训练的VLA同样能从两种规模的规划器中获益。作者据此得出结论：传递策略无法看到或推断出的、简洁且与动作相关的信息，并使训练上下文与部署上下文相匹配，是实现有效的规划器到VLA通信的关键原则。

---

## 52. Large Language Models as Graph Computational Solvers via Topology-aware Residual Attention

**arXiv ID:** 2612.23088 | [PDF](https://arxiv.org/pdf/2612.23088v1)

**作者:** Wei Zhuo `[一作]` (Nanyang Technological University), Siqiang Luo `[通讯]` (Nanyang Technological University)

**通讯引用:** 2984 | [OpenAlex ID](https://openalex.org/A5077949136)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Transformer` `Graph Neural Network` `Large Language Model` `Reinforcement Learning` `Text` `Graph`

大型语言模型（LLM）作为通用推理引擎展现出良好前景，但在图计算任务上仍不可靠，这类任务具有离散性、置换等价性和算法性输入的特点。为解决这一问题，作者提出了TRACER——一个后训练框架，针对三类已识别的失效根源：词元顺序掩盖了图的对称性、自注意力机制偏向文本邻近性而非图拓扑结构、以及自回归解码对算法轨迹的约束较弱。TRACER在三个相互耦合的层面上运作：在输入层面，它引入置换不变的图编码，促使大模型将同一图的不同序列化变体映射到共享的内部表示，从而保留图的对称性；在表示层面，它采用拓扑感知残差注意力机制，将图拓扑信号注入注意力核；在推理层面，它利用过程奖励强化学习来鼓励忠实地执行图算法轨迹。作者报告称，在线性时间、多项式时间和NP完全图任务上，TRACER相较于基线方法均取得了显著提升，这表明为大型语言模型配备图感知的内部计算，为构建可靠的结构化算法推理神经求解器提供了一条切实可行的路径。

---

## 53. AME and PETRA: A Method for Federated Engineering Data Orchestration and Drawing-Based Parameter Extraction

**arXiv ID:** 2612.23045 | [PDF](https://arxiv.org/pdf/2612.23045v1)

**作者:** Eduardo Seton Sampaio da Silveira `[一作]` (Federal University of Alagoas), Fábio Martins Gonçalves Ferreira `[通讯]` (Federal University of Alagoas)

**关键词:** `Databases` `Retrieval` `Federated Learning` `Object Detection` `Vision Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Image` `Text` `Multimodality` `Tabular`

本预印本聚焦于整合来自多个结构化工程系统与源文档的信息这一难题，提出了两种方案：AME——一种面向方法的架构，用于遍历联邦式工程记录；以及PETRA——一种图纸抽取服务，由类型化的缺失信息报告触发调用。AME将平台模块表示为模型上下文协议（Model Context Protocol）工具，并采用命名空间与语义检索来缩小候选工具范围，再由模型侧进行选择；而PETRA则将可选的检测器提示与视觉—语言推理相结合，同时保留原始页面图像供模型使用。本文侧重于设计与方法而非实证验证：通过一个合成的建筑移交场景演练，展示了查询、类型化缺口报告与文档任务之间如何建立关联，并以若干图纸示例演示了抽取接口。作者明确指出，该演练与示例均未确立端到端性能、字段级准确率或跨图纸族的迁移能力，且本预印本并未基于系统性文献综述主张优先权。定量评估以及相关的源数据、模型标识符和可复现性细节将保留至完整论文中给出。

---

## 54. Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input

**arXiv ID:** 2612.23074 | [PDF](https://arxiv.org/pdf/2612.23074v1)

**作者:** Mike Sun `[一作]` `[通讯]` (Acti), Mike Sun (Acti)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential`

本文针对拼音及九键（T9）手机输入中因果字符语言模型的同音字消歧部署难题——通用神经网络运行时需占用数十兆字节的脏堆内存，且在大规模词表上对多字候选打分时，输出 softmax 计算与共享前缀上的冗余投影会带来显著开销——作者提出了一个独立的 C++17 与 ARM NEON 重排序器，其权重以只读内存映射方式加载，每次按键的中位延迟仅 0.14 毫秒（端到端 0.29 毫秒），神经堆占用仅 338 KiB。关键机制包括：用一个小型 log Z 回归头替代全词表 softmax，每个字符只需一次量化行点积；跨按键持久化已提交的左侧上下文 KV 状态；以及将候选前缀折叠进一棵有界广度优先树，通过单次 INT8 GEMM 调用完成评估。在一个对比性多义词消歧数据集上，该因果重排序方法比同等预算的双编码器神经混合方案将 Top-1 准确率提升 21.37 个百分点；在另一项格（lattice）消融实验中，将精确 Viterbi 桶与容错 Viterbi 桶分离，使干净短语的误纠正率降低了 88.9%。

---

## 55. Aligning Theory and Practice in Undergraduate Secure Software Development Education: A Constructive Alignment Approach

**arXiv ID:** 2612.23111 | [PDF](https://arxiv.org/pdf/2612.23111v1)

**作者:** Zainab Masood `[一作]` (Prince Sultan University), Chaima Boufaied `[通讯]` (University of Calgary)

**关键词:** `Software Engineering`

为应对安全软件开发（SSD）教育中理论教学与实践应用之间存在鸿沟这一长期难题，本文探讨了如何运用建构性对齐理念指导本科SSD课程中体验式学习活动的设计迭代。作者基于连续三个学期开设的一门独立课程的质性案例研究，运用结构化反思方法对四类学习活动——基于工具的实验、案例分析、研究活动和项目——进行了分析，评估其与课程学习成果（CLOs）的对齐程度、实施中面临的挑战、各轮迭代中所作的改进，以及对齐程度随时间推移而提升的证据。研究结果表明，建构性对齐可作为识别理论与实践差距并指导课程持续改进的诊断框架，评估结果显示对齐程度持续提升，尤其是在直接评估预期学习成果的作业和活动中表现更为明显。作者提炼出五项可迁移的设计原则，分别涉及工具的可获取性、案例的复杂性、课程内容的时效性、协作学习以及专业标准，并认为这些发现可为本科SSD课程设计的迭代优化提供参考。

---

## 56. VulDelta: Difference-Centric Pairwise Vulnerability Detection via Joint Role Attribution

**arXiv ID:** 2612.23102 | [PDF](https://arxiv.org/pdf/2612.23102v1)

**作者:** Wenjing Cai `[一作]` (Northwestern Polytechnical University), Lipeng Gao `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Cryptography and Security` `Classification` `Safty and Privacy` `Retrieval` `Graph Neural Network` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

本文研究成对漏洞检测任务，其目标是判定两段高度相似的代码片段中哪一段存在漏洞、哪一段已被修复。作者指出，现有检测器存在三类失效模式：独立打分导致在近乎相同的代码上出现标签坍缩；大量相同代码稀释了少数具有决定性的代码行；知识检索往往沦为标签捷径，而非提供方向性证据。针对这些问题，他们提出了VulDelta——一个以差异为核心的框架，将成对检测建模为联合角色归因，采用对称的四向假设空间、以差异为核心的画像（刻画差异、双方行为与共享上下文），以及用于对称证据检索的双层知识图谱。在Prime Vul基准上，VulDelta的成对准确率达到84.60%，比单一联合提示基线（C1）的71.72%高出12.9个百分点，比基于检索与辩论的成对检测器（Vul-RAG和Vul Trial）各高出64.4个百分点，但代价是token开销增加6.7倍。消融实验证实，联合归因是主要且具统计显著性的性能提升来源；误差分析进一步显示，剩余错误中97.0%为方向反转，表明方向性安全语义是取得进一步进展的关键挑战。

---

## 57. PreGuard: Pre-LLM Guardrails for Implicit Malicious Detection

**arXiv ID:** 2612.23078 | [PDF](https://arxiv.org/pdf/2612.23078v1)

**作者:** Yichen Sun `[一作]` (State Key Laboratory of Blockchain and Data Security, Zhejiang University), Kui Ren `[通讯]` (State Key Laboratory of Blockchain and Data Security, Zhejiang University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Adversarial Attack` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Benchmark`

大语言模型在面临利用看似无害的表述并结合风险背景知识构成的隐式恶意提示时，仍易生成有害内容，而现有聚焦于显式有害内容的安全防护方法难以应对这一威胁类别。为系统评估这一空白，作者提出了"上下文隐式有害提示"（Contextual Implicit Harmful Prompts）的概念，并构建了 ImplicitHarmBench 基准，该基准包含源自 9 个恶意类别、200 个背景事件的 10,000 条提示，用于测试安全防护机制检测隐式恶意的能力。通过因果分析，作者识别出传统安全防护方法中的混杂因素，并提出 PreGuard 框架，该框架将外部结构化知识与推理路径作为工具变量引入：PreGuard 从输入提示中抽取实体，检索相关背景知识，并运用逻辑推理评估潜在危害。综合实验表明，PreGuard 在 ImplicitHarmBench 上的表现优于现有方法，同时在显式有害内容检测上仍保持具有竞争力的性能，此外该方法还可实现可解释的安全评估以及对隐式有害提示的优化。PreGuard 的代码与数据已公开发布。

---

## 58. BitVLA on an Edge FPGA: Ternary Vision-Language-Action Inference End to End

**arXiv ID:** 2612.23092 | [PDF](https://arxiv.org/pdf/2612.23092v1)

**作者:** Sangram Rout `[一作]` `[通讯]`, Sangram Rout

**关键词:** `Hardware Architecture` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Large Language Model` `Multimodality`

本工作提出了 BitVLA，一个拥有 28.2 亿参数的三值（1.58 比特）视觉-语言-动作模型，可在 AMD Kria KV260 边缘 FPGA 开发板上端到端运行，旨在回答此类高度量化的 VLA 模型能否部署在资源受限的边缘硬件（而非 GPU）上的问题。该系统利用四个可编程逻辑引擎从 DDR 流式传输三值矩阵，并采用一个定制的整数注意力单元同时服务于语言模型与视觉编码器。其方法论受三条准则约束：每次构建都必须在开发板上复现其基线的输出字节；每一次算术运算的改动都会产生一个新的基线，并通过 PC 模型和 GPU 模拟器与闭环任务成功率相绑定；每次上板运行之前都要先给出一个冻结的速度预测。在结果方面，一个包含 8 个动作的动量块（action chunk）在 96 瓦模块功耗下耗时 15.24 秒，相比仅使用开发板 CPU 核心实现了 51 倍加速。在仿真中，所部署的三值算术在 500 个 LIBERO-Spatial 回合中成功完成 488 个，而浮点参考实现为 483 个，表明三值量化相对于浮点基线并未降低任务成功率。作者表示，据其所知，这是首个在 FPGA 上端到端运行的三值 VLA 模型。

---

## 59. Decoupling Sequence Reading from Target-Selective Latent Recurrence via Asymmetric Two-Sweep Modelin

**arXiv ID:** 2612.23081 | [PDF](https://arxiv.org/pdf/2612.23081v1)

**作者:** Keqin Xie `[一作]` `[通讯]` (Independent Researcher), Keqin Xie (Independent Researcher)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Recurrent Neural Network` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Sequential`

标准的自回归模型在单一同构的层堆叠中耦合上下文读取与目标计算，迫使存储在长历史与预测前沿上对称扩展；而同构的循环 Transformer 虽通过权重复用放宽了固定深度限制，却仍需重复完整的序列遍历并覆写共享的残差工作区。为解决这一问题，作者提出了非对称双扫描架构（Asymmetric Two-Sweep Architecture, ATSA），这是一种与骨干网络无关的范式，将线性时间的读取与独占式前缀维护同目标选择性的隐层精炼分离开来：在第一遍扫描中，全部 N 个词元仅经由线性时间循环编码器、基于共享过程库的稠密隐层扫描以及独占的 FP32 前缀存储被处理一次；而在第二遍扫描中，仅收集 M 个目标（其中 M 远小于 N），并使用相同的过程权重、以前缀存储为条件重新执行，同时辅以仅属于第二遍扫描的稀疏专家混合（Mixture-of-Experts）模块库。作者证明了 bfloat16 的停滞界，说明前缀存储的累加必须采用 FP32，并表明以凸方式池化的共享权重多工作区分支会产生共线的终端梯度，这一坍缩现象在 W=3 时以 0.99895 的余弦相似度得到实证确认。在一项参数量匹配为 1.24 亿、于 10 亿 FineWeb-Edu 词元上从头训练的研究中，ATSA 在 FineWeb-Edu 困惑度上优于现代化 Transformer 1.67，在 WikiText-103 困惑度上优 2.74，在 2 倍长度外推下优 4.31 困惑度，并在 LAMBADA 上提升 2.4 个百分点，同时以更少的参数与同等 3:1 单遍混合架构的差距保持在 0.19 困惑度以内，其中第二遍扫描贡献了 -9.62 的困惑度。在 8.8 亿规模下，仅第二遍扫描的专家混合模块在关闭专家的干预下表现出日益增强的因果依赖性，经强化学习后可验证准确率从 6.0% 翻倍至 13.4%，并在 75.0% 未见过的评测框架上实现智能体式迁移；双扫描雅可比透镜分析显示，跨扫描的因果编辑存活率为 93.5%–100.0%，而同构循环架构仅为 18.7%；该分析还诊断出记忆增益系数 alpha 为 0.1 时前缀槽幅值受限的原因。精确的流式基础原语支持在单块 16 GiB GPU 上零卸载地完成 25.6 万词元训练，并使经边际验证的解码速度提升 5.44–5.67 倍。

---

## 60. Deep Latent State Propagation for Autoregressive Transformers

**arXiv ID:** 2612.23076 | [PDF](https://arxiv.org/pdf/2612.23076v1)

**作者:** Tobias Kerner `[一作]` `[通讯]`, Tobias Kerner

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential`

本文提出了深度潜状态传播（Deep Latent State Propagation，DLSP），一种采用双倍宽度的"前奏—核心—尾声"（Prelude-Core-Coda）自回归 Transformer 架构，它在因果自注意力的同时，将连续的潜状态直接从一个 token 的输出端附近传递到下一个 token 的输入端附近。为了在不扭曲其序列前向轨迹的前提下训练 DLSP，作者在 200 亿 token 上训练的 3500 万和 1.25 亿参数模型中，将并行的 W 项 Neumann 反向求解器（Neumann-4）与批处理的精确逆时 BPTT 基线（Reverse-BPTT）同结构相同的无状态对照（NoState）进行了比较。携带潜状态使预训练困惑度降低了 10.5%–12.4%，该增益在指令微调后得以保持，并在 1.25 亿参数模型上将零样本准确率提升了最多 +1.28 个百分点，且不增加每 token 的解码计算量，但代价是提示预填充和每步训练速度变慢。在初始的恒定学习率预训练阶段，更高的 token 效率抵消了求解器开销，使达到 NoState 的 Stage-0 损失所需的总训练 FLOPs 减少 13%，并在 RTX 5090 上的 1.25 亿参数运行中达到墙钟时间持平（在 RTX 4090 上预计为 1.04 倍）。与精确的 Reverse-BPTT 相比，Neumann-4 在验证损失相当的情况下，每个完整上下文步骤的运行速度快 2 倍以上（在打包运行中端到端快 1.7 倍–1.9 倍），峰值显存占用不到其一半；在推理阶段，无需重训练的并行 Picard 迭代可将单条提示的预填充加速最多 20 倍。作者还讨论了在离散文本流之外跨 token 携带连续潜状态所带来的对齐监测风险。

---

## 61. Artificial Intelligence for Predicting Patient Reported Outcome Measures (PROMs) Scores from Free Text: A Proof-of-Concept Study with the EuroQol-5D-3L and Transformer Models

**arXiv ID:** 2612.23052 | [PDF](https://arxiv.org/pdf/2612.23052v1)

**作者:** Arivazhagan Karunakaran `[一作]` (National University of Singapore), Jose M. Valderas `[通讯]` (National University of Singapore)

**关键词:** `Computation and Language` `Data-Centric Learning` `Data Synthesis` `Transformer` `Supervised Fine-Tuning` `Large Language Model` `Text` `Biomedical Data`

这项概念验证研究探讨了基于Transformer的自然语言处理模型能否从患者自由文本叙述中预测EQ-5D-3L评分，并考察了样本量、叙述长度和数据增强对预测性能的影响。研究者使用代表全部243种EQ-5D-3L健康状态的合成患者叙述文本，在样本量为100至850、叙述长度为100至1000词的不同条件下对BERT、BioBERT和DistilBERT进行回归任务微调，并设置了不同的数据增强条件。采用五折交叉验证以及由ChatGPT和DeepSeek生成的额外数据集对模型性能进行评估。所有模型在所评估的各种配置下均能成功预测EQ-5D-3L评分，其中在样本量为850、叙述长度为100词时达到最佳性能，均方误差为0.03，平均绝对误差为0.13，解释方差为0.77，组内相关系数为0.85。值得注意的是，较短的叙述文本通常优于较长的文本，而数据增强可提升预测性能，即使在样本量低至250时仍可获得可靠结果。虽然这些结果证明了基于人工智能从合成叙述文本预测患者报告结局指标（PROM）的可行性，并为后续研究提供了方法学基础，但作者强调，在任何临床应用之前，仍必须使用患者真实撰写的叙述文本进行验证。

---

## 62. H2MTP: Hierarchical Hyperbolic Learning with Predictive Route Contrast for Trajectory Prediction

**arXiv ID:** 2612.23073 | [PDF](https://arxiv.org/pdf/2612.23073v1)

**作者:** Jiayang Wu `[一作]` (Westlake University), Philip S. Yu `[通讯]` (University of Illinois Chicago)

**关键词:** `Machine Learning` `Autonomous Driving` `Representation Learning` `Contrastive Learning` `Sequential` `Graph` `Time Series`

本工作研究城市环境中基于GPS轨迹的未来轨迹预测问题，该问题中出行观测在空间上分布极不均匀——主干道路采样密集，而居住区街道和低频转弯处观测稀少。作者指出，单一分辨率编码器面临粒度权衡：细粒度网格能捕捉街道级细节，但在稀疏情况下估计不可靠；粗粒度网格虽能稳定估计，却掩盖了局部路径差异。现有方法多以并行方式处理不同分辨率，或通过扁平拼接进行融合，忽略了区域级、街区级与局部网格之间严格的父子包含关系，难以区分共享同一走廊后才分岔的轨迹。为克服上述局限，本文提出H2MTP——一种双几何框架：在欧氏空间中保留连续运动学与道路拓扑，同时将嵌套的三尺度网格嵌入庞加莱球（曲率κ = −1），利用其体积的指数增长特性来容纳层级分支。两个关键机制支撑该设计：层级尺度传递（HST）通过可学习的门控将稠密的父级状态级联下传，在不抹去局部动态的前提下增强稀疏的局部单元；以及仅在训练阶段使用的双曲多尺度预测对比（HMPC）损失，将观测状态与真实后续轨迹对齐，同时在全部三个尺度上排斥可行的Dijkstra路径备选方案，且不带来任何推理开销。在六个真实世界数据集上，H2MTP在24项预测指标中的23项上排名第一（MAE最高降低21.9%），并在全部12项掩码恢复指标上取得最优，其中在观测稀疏和路径蜿蜒的情形下提升最为显著。

---

## 63. Bridging the Visual-to-Code Gap in Android Fault Localization via Polyglot Code Graphs

**arXiv ID:** 2612.23051 | [PDF](https://arxiv.org/pdf/2612.23051v1)

**作者:** Hridya Dhulipala `[一作]` (University of Texas at Dallas), Tien N. Nguyen `[通讯]` (University of Texas at Dallas)

**关键词:** `Human-Computer Interaction` `AI Code Assistant` `Anomaly Detection` `Graph Neural Network` `Large Language Model` `Vision Language Model` `Image` `Video` `Text` `Graph` `Multimodality`

本文研究了Android应用中功能性UI缺陷的定位难题——此类缺陷难以诊断，其表现为GUI行为异常而非崩溃或异常，且根因往往横跨UI交互、XML布局、Kotlin/Java代码、资源绑定与框架回调等多个层面。作者提出了Raven框架，该框架利用视觉-语言模型从复现步骤、截图或视频中重建UI交互序列，并在Android模拟器上进行自适应回放，从而将GUI层面的症状锚定到运行时证据之上。随后，Raven构建一种执行引导的多语言异构依赖图（HDG），融合了解析器推导出的候选依赖关系、模拟器执行轨迹，以及经LLM辅助验证的跨制品关联，涵盖UI操作、控件、XML布局、资源、Kotlin/Java代码、生成的绑定代码和生命周期回调。根因定位通过对执行锚定的HDG进行迭代的图引导遍历来完成：在逐步检查相互关联的源码制品的同时保留定位历史，直至找出最能解释所观察到的失效现象的代码。

---

## 64. From Description to Interactive VR Scene: An LLM Agent for Authoring Immersive Experiences

**arXiv ID:** 2612.23044 | [PDF](https://arxiv.org/pdf/2612.23044v1)

**作者:** Rongqian Chen `[一作]` (George Washington University), Tian Lan `[通讯]` (George Washington University)

**关键词:** `Human-Computer Interaction` `Generation` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Text` `Image` `Multimodality`

为医疗培训和患者教育编写交互式沉浸式VR场景，通常需要开发者、三维建模美术人员和临床医师之间的协作，这使得沉浸式医学可视化超出了大多数领域专家的能力范围。为解决这一问题，作者提出了一种基于大语言模型的多模块智能体，能够将单条自然语言描述转化为内容完整、可交互的VR场景，从而以自然语言指令取代代码编写和三维工具操作。该系统在Python推理核心与Unity运行时之间构建闭环，将前沿大语言模型规划器与基于三张正交视角截图的轻量级视觉语言模型评估器相结合；同时，独立的交互层将可供性和叙事逻辑编译为JSON格式，使运行时响应无需大语言模型参与即可执行。在涵盖十五个多样化医疗场景、共45次试验的评估中，该智能体在每个场景中均恢复了正确的物体集合，平均每次试验需要5.1次前沿大语言模型调用、耗时113秒，并生成了连贯的多节拍故事线，平均每个场景5.0个节拍。

---

## 65. AI Disruption and Falling Costs in Theory Research

**arXiv ID:** 2612.23038 | [PDF](https://arxiv.org/pdf/2612.23038v1)

**作者:** Gabriel Manso `[一作]` (Massachusetts Institute of Technology), Neil Thompson `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Computers and Society` `AI Code Assistant` `Transformer` `Large Language Model` `Text` `Benchmark` `Physics Related`

这篇理论性论文考察了人工智能如何改变理论数学与定量科学中高成本专家知识的生产方式，并指出尽管早期模型未能对理论研究有所贡献，前沿模型如今却宣称取得了重要发现，其中部分成果尚存争议。为系统评估AI不断演进的能力，作者比较了2024年12月至2026年4月期间发布的各类模型在解答前沿理论问题上的表现，所用案例取自数学、物理和经济学七个科学领域共254篇近期arXiv论文，且在模型作答时无法获知人类给出的真实答案。作者报告称进展极为巨大：在所考察的十六个月中，模型得出与人类作者相同结论的问题比例从2.8%（o1）上升至34.6%（GPT-5.5），相当于每年增长22个百分点，且各领域子学科的提升幅度相近。这些成果的成本极低，GPT-5.5每次尝试约5美元，每次成功约15美元。作者认为，这些发现表明科学正在经历一场迅速演变的变革，某些领域变得在成本效益上大幅提升，并可能使强大的理论工具惠及更广泛的科学家群体。

---

## 66. FlourishFinder: Expert-Guided Similarity Search for Medieval Pen Flourishing

**arXiv ID:** 2612.23094 | [PDF](https://arxiv.org/pdf/2612.23094v1)

**作者:** Florian Kibler `[一作]` (University of Applied Sciences St. Pölten), Djordje Slijepčević `[通讯]` (University of Applied Sciences St. Pölten)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Convolutional Neural Network` `Contrastive Learning` `Image`

对中世纪手稿中花体装饰笔画（pen flourish）的人工分析是一项极为耗时的工作，随着数字化进程不断扩充可获取的历史文献数量，这一任务的难度也日益增加。为解决这一问题，本文提出了 FlourishFinder——一个面向领域专家的 Web 应用程序，支持基于相似性的花体装饰纹样检索，将度量学习与人在回路（human-in-the-loop）反馈相结合。该系统将手稿页面扫描件切分为图块（patches），利用孪生神经网络（Siamese Neural Network）对其进行嵌入表示，从而检索视觉上相似的纹样；同时，相似特征激活图（Similar Feature Activation Maps）为检索到的匹配结果提供可视化解释，专家反馈则用于模型的周期性微调。由领域专家参与的初步可用性评估表明，该系统获得了良好评价，为专家指导下的标注与优化工作流程提供了切实可行的基础。作者据此认为，度量学习与专家反馈相结合是数字人文领域中人工智能驱动的风格分析的可行途径，能够显著降低人工比对手稿装饰特征所需的工作量。

---

## 67. Asymmetric 2D Transform-Coding Autoencoders for Low-Compute LLM Weight Compression

**arXiv ID:** 2612.23087 | [PDF](https://arxiv.org/pdf/2612.23087v1)

**作者:** Harsh Kumar `[一作]` `[通讯]` (Indian Institute of Science), Harsh Kumar (Indian Institute of Science)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Large Language Model` `Auto Encoder`

本文研究了利用可学习自编码器压缩大语言模型（LLM）权重所面临的挑战，并指出制约朴素方法的两个关键障碍：其一，采用2倍潜变量缩减的连续型降维瓶颈在FP16精度下受限于约3.01 dB的信噪比上限（信息论意义上），这是因为训练得到的LLM权重分块在局部上接近白噪声，而非像自然图像那样具有低通特性；其二，标准的Conv2d/ConvTranspose2d编解码器对每个重建权重需要数百次乘加运算，使得反量化的开销远高于MXFP6等微缩放格式。为克服这些局限，作者提出了2D-TCAE，一种在LLM所有目标线性层之间共享的非对称单编解码器架构。其离线编码器采用深度可分离二维卷积（98.5 MACs/权重），在8×8权重分块（保留64个维度）上围绕一个正交的4×4沃尔什-阿达玛骨干预测残差式离群值平滑校正，并在直通估计器量化与方差归一化NMSE损失下进行训练。其在线解码器是一种轻量的分裂矩阵非线性设计，结合了分组1×1卷积、SiLU激活、零MAC的跨组转置混洗以及逆4×4阿达玛变换，每个权重仅需8.0次乘加运算（其中4.0次为无乘法的加法），且整个模型的编解码器可训练参数总数不足5K（4,784个）。作者报告称，在INT8（8.25 BPW）和打包INT4（4.25 BPW）两种设置下，2D-TCAE弥合了神经权重编解码器与快速硬件友好量化之间的差距。

---

## 68. SpillScan: Black-Box Detection and Functional Reconstruction of Natural-Language Backdoor Triggers in LLMs

**arXiv ID:** 2612.23082 | [PDF](https://arxiv.org/pdf/2612.23082v1)

**作者:** Yichen Liu `[一作]` (Peking University), Zhonghai Wu `[通讯]` (Peking University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Text`

大语言模型易受后门攻击威胁，此类攻击将隐藏触发器与攻击者指定的行为相关联，而现有的后门扫描与触发器反演方法往往需要访问模型内部结构、已知攻击目标，或在庞大的离散触发器空间中进行穷举搜索，因而难以适用于仅能通过API访问的大语言模型。基于此前关于自然语言触发器在语义变体下仍然有效的观察——这一现象被称为语义溢出（semantic spillover），但此前尚未被系统研究或用于黑盒扫描——作者系统地评估了语义溢出在模型架构、触发器类型、语义关系和目标行为等维度上的表现，证明语义相关的表达能够诱导出功能一致的后门行为。基于这一发现，他们提出了SpillScan，一个用于后门检测与触发器重建的黑盒框架：该框架通过扫描语义邻域来识别那些在良性提示上相对于语义远距离对照样本引发一致偏差的候选触发器，随后对可疑区域进行扩展，以重建多词元触发器或功能等价的表达。在2种攻击设置下针对4种架构的6个大语言模型上的评估表明，SpillScan在检测与重建两方面均表现良好，同时相比穷举触发器搜索大幅降低了查询开销。

---

## 69. Structural Composite Feature Triangulation for Visual Object Search

**arXiv ID:** 2612.23062 | [PDF](https://arxiv.org/pdf/2612.23062v1)

**作者:** Sinduja Subbhuraam `[一作]` `[通讯]` (Nanyang Technological University), Sinduja Subbhuraam (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Retrieval` `Image`

本文提出了一种结构复合特征三角化（Structural Composite Feature Triangulation, SCFT）框架，用于视觉物体搜索，旨在解决现有特征匹配方法的局限性——这些方法依赖于词袋（Bag-of-Words）图像表示和几何验证，无法处理图像中的多个物体实例，也未能利用匹配特征对之间的联合局部结构信息。其核心机制在于基于德劳内三角剖分（Delaunay Triangulation）构建并检测复合结构，从而实现对图像中多个物体实例的检测与定位。在Belgalogos数据集和交通标志数据集上的实验结果表明，所提方法能够检测多个物体实例并有效检索相关图像，其中SCFT在Belgalogos数据集上的平均精度均值（mean Average Precision）相较于当前最先进的方法提升了约4%。

---

## 70. Joint Token Reduction and Resource Allocation for Collaborative Vision Transformer Inference over Wireless Edge Networks

**arXiv ID:** 2612.23070 | [PDF](https://arxiv.org/pdf/2612.23070v1)

**作者:** Luyan Xu `[一作]` (University of Electronic Science and Technology of China), Geyong Min `[通讯]` (University of Exeter)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Classification` `Optimization` `Computational Efficiency` `Transformer` `Image`

视觉Transformer在视觉理解任务中取得了优异性能，但其高昂的计算与通信开销阻碍了其在边缘智能环境中的部署。为此，本文提出了一种设备—边缘协同推理框架：设备在分割点处依据注意力分数保留信息量较高的词元（token），并将其传输至服务器以完成推理。作者在局部稳定性条件下，以分割层处的词元重构失真给出了输出logits失真的上界，并在校准的重构误差缩放假设下推导出与保留比例相关的失真界，该假设刻画了词元保留与模型划分如何影响推理失真。在此分析基础上，本文构建了失真界最小化问题，在满足时延要求、能量预算和资源约束的前提下，联合优化词元保留比例、分割点、发射功率与计算频率，并针对所得的混合整数非凸问题设计了高效求解算法。在CIFAR-100和ImageNet-1K上的评估表明，所建立的解析模型能够刻画失真随词元保留比例和分割点变化的趋势，且所提出的联合设计在测试的时延与能量约束下取得了高于对比基准方案的分类准确率。

---

## 71. A bottom-up approach to Probabilistic Multiparty Session Types

**arXiv ID:** 2612.23061 | [PDF](https://arxiv.org/pdf/2612.23061v1)

**作者:** Kashish Raimalani `[一作]` `[通讯]`, Kashish Raimalani

**关键词:** `Programming Languages` `Safty and Privacy`

本论文致力于解决分布式系统中正确性保障的难题，提出了一种概率型多方会话类型（PMPSTs）的变体，其研究动机在于并发消息传递协议中诸如死锁等缺陷难以修复，以及概率分析在诸如比特币工作量证明共识协议等系统中已被证明具有显著价值。作者将自底向上的方法应用于多方会话类型，以给出PMPSTs的完整刻画，引入了新的类型规则与一项安全性质的定义，证明了主题归约定理（Subject Reduction Theorem），并给出了会话保真性（Session Fidelity）证明的思路，该结果使得在编译阶段对运行时性质进行验证成为可能。所提方法利用马尔可夫决策过程将PMPSTs的类型上下文编码为PRISM模块，并将无死锁性、安全性等性质编码为概率计算树逻辑，相关编码已在PRISM中实现，从而便于高效地验证无死锁性。该工作为将概率模型检验与并发系统类型检查相结合的统一框架奠定了基础，既借助了现有模型检验器的高效性，又保留了会话类型所提供的安全性保障。

---

## 72. Render, Retrieve, Refine: Test-Time Evolution for Structured Visual Generation

**arXiv ID:** 2612.23069 | [PDF](https://arxiv.org/pdf/2612.23069v1)

**作者:** Kaijie Chen `[一作]` (University of Virginia), Junli Wang `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Optimization` `Agentic AI` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality` `Benchmark`

单次生成的文本到图像模型与固定的智能体工作流难以产出图、图表、表格等结构化知识图像——这类图像要求每个节点、边和坐标轴都准确无误——其根本原因在于缺乏跳级（hop-level）的结构化约束，而已有的基准仅评估单次生成质量，且仅依赖相似度的技能检索在长程复用过程中往往会坍缩为冗余模式。为弥补这些不足，作者提出了 EvoCanvas，这是一个"规划器—执行器"框架：规划器根据查询、检索到的参考技能以及验证器反馈，动态构建并优化图像生成工作流，执行器则完成由此产生的生成与编辑步骤。其关键机制是帕累托感知的参考技能检索（Pareto-aware Reference Skill Retrieval），该机制先在新颖性与效用诱导的局部竞争力两个维度上筛选出非支配技能，再按任务相似度进行排序，从而在技能池跨轮次不断增长的条件下减少冗余检索与检索坍缩。作者还构建了 VisHop 基准，涵盖三种结构类型、七个主题领域以及多跳难度设置，并从四个维度评估系统：跳级准确率（Accuracy）、PickScore、衡量测试时提升能力的轮次级 AUC（E-AUC）以及归一化推理成本（NIC）。在开源与智能体类基线方法中，EvoCanvas 在 VisHop 上取得了最优的平均准确率 0.59 和 E-AUC 0.61，同时位于成本—性能帕累托前沿之上。

---

## 73. Characterizing LLM Artificial Societies with the Standard Cross-Cultural Sample

**arXiv ID:** 2612.23033 | [PDF](https://arxiv.org/pdf/2612.23033v1)

**作者:** Ryuji Hashimoto `[一作]` (University of Tokyo), Kiyoshi Izumi `[通讯]` (University of Tokyo)

**关键词:** `Computers and Society` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

基于大语言模型的社会模拟能够生成多维度的社会，其特性超出了预先设定的现象范围，但现有的评估通常只关注特定现象是否被再现，对于如何刻画多个社会领域的结果组合成何种社会结构这一问题，提供的表征手段十分有限。为解决这一问题，作者提出了一个以标准跨文化样本（SCCS）为基础的社会层面评估框架，该框架将模拟输出映射到一个外部定义的多维表征空间中。借助大语言模型标注器，该框架构建出人工社会的SCCS画像，从而能够对社会层面多维结构进行系统性刻画，并分析其对模拟设计选择的依赖关系。作者将该框架应用于一个基于大语言模型的狩猎采集者模拟中在八种条件下生成的80个人工社会。所得画像呈现出多样的社会结构，其中包括并非由模拟设置直接规定的特征，以及相对于经验性SCCS参照集而言属于非典型的画像。配对分析进一步识别出与模拟设计选择相关的系统性差异，并表明这些效应会随设计因素组合的不同而变化。上述结果说明，一种共通的社会层面表征可以支持对人工社会进行刻画，并有助于系统分析其特性如何随模拟设计选择而变化。

---

## 74. From Undersampling to Latent Shifts: Characterizing Spatiotemporal Degradation Sensitivity of a Frozen V-JEPA Encoder in Accelerated Cardiac Cine MRI

**arXiv ID:** 2612.23060 | [PDF](https://arxiv.org/pdf/2612.23060v1)

**作者:** Christina Washington `[一作]` (Clark Atlanta University), Khalil Shujaee `[通讯]` (Clark Atlanta University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Representation Learning` `Explainability and Interpretability` `Transformer` `Auto Encoder` `Image` `Video` `Biomedical Data` `Magnetic Resonance Imaging`

心脏电影MRI中的笛卡尔k空间欠采样可缩短采集时间，但会引入混叠伪影并造成空间细节损失，本研究利用冻结的Video联合嵌入预测架构（V-JEPA 2.1）考察此类物理测量层面的退化如何传播至学习得到的时空表征。作者使用俄亥俄州立大学心脏MRI原始数据（OCMR）数据集中的全采样心脏电影序列，在不同加速因子和不同磁场强度下施加受控欠采样，并建立了一个定量分析框架，涵盖潜空间位移测量、空间误差定位以及基于轻量级视觉Transformer解码器的图像重建。他们提出了潜空间退化缩放模型（LDSM），这是一种经验性幂律公式，将所移除k空间测量的比例与全局潜空间位移关联起来；研究发现，全局潜空间漂移与以PSNR、SSIM和NMSE度量的扫描内图像退化高度吻合，且在不同采样掩码、时间上下文、编码器架构和磁场强度下均呈现一致趋势。空间分析区分了全局退化敏感性与局部重建误差检测，线性探测实验表明冻结表征中仍可获取误差信息，尽管图像域线索取得了相当或更优的性能。解码器实验发现，即使在全采样条件下也存在重建保真度上限，而自适应微调主要缓解强度偏置，在高加速因子下可使PSNR接近零填充基线。该工作共同为加速MRI中的表征感知重建与可靠性评估提供了定量基础。

---

## 75. PACE: Progress-Aware Curriculum from Execution Feedback for Agentic Reinforcement Learning

**arXiv ID:** 2612.23090 | [PDF](https://arxiv.org/pdf/2612.23090v1)

**作者:** Hongyu Wang `[一作]` (Qwen Large Model Application Team, Alibaba), Guanjun Jiang `[通讯]` (Qwen Large Model Application Team, Alibaba)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential`

面向大语言模型智能体的强化学习代价高昂，因为轨迹采集需要反复进行模型生成与环境交互；虽然利用历史"出错前"上下文进行部分回滚可以避免重新生成前缀，并将探索集中于失败点附近，但其分配必须兼顾各类失败模式的学习进展以及历史上下文对不断演化的策略的相关性变化。作者提出PACE（基于执行反馈的进度感知课程学习），融合了分层课程调度、技能条件化的同策略自蒸馏以及错误发生率加权的策略更新。PACE维护一个按任务类型和诊断错误类型分组的出错前上下文池，优先选取近期诊断错误发生率下降幅度较大的类别；在每个选定类别内部，则偏好前缀策略漂移较小、近期复用较少、且相对该任务初始上下文具有更大预测熵差异的上下文。当前策略通过结果优势与技能导出的词元级优势，联合学习新采集的部分回滚轨迹与完整任务轨迹，并以当前类别错误发生率对二者组合进行缩放以指导局部更新，同时完整任务轨迹保留了对初始状态的学习并持续刷新错误统计与上下文池。在ALFWorld、WebShop以及基于检索的问答任务上、跨两种模型规模的实验验证了PACE的有效性。

---

## 76. Would It Say That About Any System? Swap Tests Expose Generic Credit in LLM Threat-Model Evaluation

**arXiv ID:** 2612.23106 | [PDF](https://arxiv.org/pdf/2612.23106v1)

**作者:** Samrudh Vandakudari `[一作]` (Independent Researcher), Pranav Aggarwal `[通讯]` (Independent Researcher)

**关键词:** `Cryptography and Security` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

LLM 威胁建模工具通常以覆盖率来评估——即模型能复现专家威胁清单的多大比例（由 LLM 评审判定）——但仅凭覆盖率无法区分针对特定系统定制的威胁模型与适用于任意系统的威胁模型。为解决这一问题，作者在现有的 ACSE-Eval 基准中引入了三项控制条件：一项交换测试（将每个输出与另一个系统的专家清单进行比对评分）、一份包含 20 项通用 STRIDE 云威胁的固定清单，以及两个无需模型的组件模板（将预设威胁附加到系统自身的组件上）。在一种近似常见做法的宽松覆盖率指标下，通用清单无法与九个前沿模型及开源权重模型可靠地区分开来：一位评审将其排在十个对象中的第一位，而另一位评审将其排在第八位。在严格的、考虑组件的评审标准下（该标准在近失诱饵上得到验证，并与人工裁定标签达到中等一致性，kappa 为 0.44–0.57），每个模型经交换折扣后的特异性在 20 个试点系统上均比通用清单高出 +0.43 至 +0.68；那些仅仅点出系统组件名称的清单已捕获了其中大部分差距；而在全部 100 个系统上，模型比表现更好的模板高出 +0.11 至 +0.24；在同样限制为 20 项威胁的条件下，最强的单一无需模型清单在每位评审的评分中分别低 +0.11 至 +0.17 和 +0.11 至 +0.21，且所有置信区间均高于零。然而，在试点集上，模型相对于通用清单和模板所增加的内容中约有一半仅凭系统名称即可推断获得；而在十个 CNCF 项目上，相对于一份组件命名式云原生清单（该清单并非在盲测条件下撰写）的差距经校正后并不显著。作者指出，评审对模型的排序并不一致，因此特异性应用于将模型与基线进行对比检验，而非用于对模型排名；他们公开了代码、数据、人工标签以及全部生成结果。

---

## 77. Zonal Decomposition and Polynomial-Time Algorithms for Size--Delay Fronts of Prefix Networks with Real Arrival Times

**arXiv ID:** 2612.23095 | [PDF](https://arxiv.org/pdf/2612.23095v1)

**作者:** Sergei Romanov `[一作]` (Saint Petersburg Electrotechnical University), Dmitrii Kaplun `[通讯]` (Saint Petersburg Electrotechnical University)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency`

本文研究了在非均匀输入到达时间条件下设计并行前缀电路的问题，其中需要在电路规模与延迟之间进行权衡。作者研究了两类前沿：精确延迟前沿（在可达延迟下给出最小电路规模）和预算前沿（在给定延迟界下给出最小电路规模）。其核心方法是将延迟谱分解为三个区域——亏区间、相等区间和严格尾部，并针对每个区域设计专门的算法。在到达时间跨度固定或对数级的条件下，并假设整数动态规划具有显式的精确性前提，这种分区分解使得对整数到达时间分布可以在多项式时间内计算出完整的精确延迟前沿和预算前沿，对实值分布则可计算出完整的预算前沿。这些算法还能恢复达到最优值的网络结构，从而使所计算的前沿可直接应用于前缀网络的综合。

---

## 78. Scraping with Jev: hybrid web extraction with structured decisions

**arXiv ID:** 2612.23053 | [PDF](https://arxiv.org/pdf/2612.23053v1)

**作者:** Harshee Jignesh Shah `[一作]`, Jiya Jignesh Shah `[通讯]`

**关键词:** `Information Retrieval` `Computational Efficiency` `Data-Centric Learning` `Classification` `Large Language Model` `Text`

生产环境中的数据管道、检索系统以及语言模型智能体日益依赖从公开网页中抽取的结构化信息，而当前主流做法是对每个页面调用一次大语言模型以生成类型化记录，这种方式带来了若干问题：成本随流量线性增长、输出在不同运行间存在波动，且模型偶尔会生成源页面中并不存在的值。本文重新审视了经典的监督式包装器归纳（wrapper induction）方法，并将其与一种结构化决策模型 Jev 相结合，利用 Jev 输出的类型化质量标志充当调度器：被 Jev 标记为"健康"的页面由确定性抽取器直接返回，其余页面则交由大语言模型重新抽取。在覆盖全部八个 SWDE 垂直领域的 8,000 个留出页面上进行评估，该调度式混合方法的平均每页 F1 值为 0.709，而仅使用确定性抽取器为 0.591，仅通过同一 API 网关使用零样本 gpt-4o-mini 为 0.556；基于站点与页面的分层自助抽样得到的 F1 差值 95% 置信区间，相对于确定性基线为 [+0.054, +0.191]，相对于大语言模型基线为 [+0.106, +0.205]，二者均严格为正。该调度方法的成本为每 1,000 个页面 0.88 美元，约为始终调用大语言模型成本的 1/2.3，并且在每个垂直领域中，按 Jev 质量标志排序的每页 F1 值均呈单调关系。作者公开了代码以及一个模型上下文协议（Model Context Protocol）工具。

---

## 79. Temporal Processing with Delays in Spiking Neural Networks for Intracortical Phoneme Decoding

**arXiv ID:** 2612.23091 | [PDF](https://arxiv.org/pdf/2612.23091v1)

**作者:** Aleksandra Wisniewska `[一作]` (Korea University), Seong-Whan Lee `[通讯]` (Korea University)

**关键词:** `Neural and Evolutionary Computing` `Classification` `Recognition` `Explainability and Interpretability` `Spiking Neural Network` `Audio` `Biomedical Data` `Sequential`

脉冲神经网络近期在高效的皮层内音素解码方面展现出潜力，连接延迟可在模型容量受限的条件下提升性能，但这些延迟发挥作用的具体机制仍不明确。本研究考察了连接延迟如何影响时间信息处理与音素解码，研究对象为三名独立受试者，分析了隐藏表征中保留的历史神经信息量，以及在连接主义时间分类（CTC）目标下音素可解码性相对于估计发射时刻的演变情况。结果表明，延迟在全部三名受试者中均显著降低了音素错误率，相对降幅介于9.9%至27.4%之间。此外，带延迟的脉冲神经网络保留了更多可恢复的过往神经活动信息，并在相应CTC发射时刻之前表现出更高的音素可解码性。这些发现提示，突触延迟有助于保存与音素辨别相关的时间分布式神经信息，为理解其对皮层内语音解码的贡献提供了洞见。

---

## 80. VulRef: Historical Fixes as References Help LLMs Tell Vulnerable Code from Its Patch

**arXiv ID:** 2612.23103 | [PDF](https://arxiv.org/pdf/2612.23103v1)

**作者:** Wenjing Cai `[一作]` (Northwestern Polytechnical University), Lipeng Gao `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Anomaly Detection` `Graph Neural Network` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Graph` `Benchmark`

大型语言模型往往难以区分存在漏洞的函数与其已修补的版本；例如，在 Prime Vul 的 435 个测试样本对中，采用思维链提示的 Qwen3.8-Max 在 329 对（76%）中将两个版本同时标记出来。为解决这一问题，本文提出了 VulRef，一种利用历史修复作为参考的两阶段漏洞检测器。它构建了一个无需大语言模型的索引，该索引基于代码属性图，通过将补丁所修改的操作与目标函数中的操作进行匹配来检索三个训练集中的修复样本；每个检索到的修复样本都与相匹配的目标操作相关联，并以代码差异（code diff）的形式呈现给大语言模型进行审查，同时由第二阶段的安全保护检查对已被标记的函数进行重新核查。在一项预注册的同模型评估中，VulRef 正确区分了 435 对 Prime Vul 样本中的 96 对（22.1%），而思维链提示仅为 55 对（12.6%），二者 9.4 个百分点差异的 95% 置信区间为 5.7–13.2，且在全部三次运行中均具有统计显著性。它将 MCC 从 0.122 提升至 0.204，每个函数仅需 1.81 次大语言模型调用，在参与比较的检测器中取得了最高的 MCC；与此同时，多智能体基线和检索增强基线分别需要 2.2 倍和约 12 倍的调用次数。在 Pair Vul 数据集上，VulRef 正确区分了 586 对中的 183 对（31.2%），相比之下思维链提示为 107 对（18.3%），构成了统计学上显著的改进。

---

## 81. Can a weight editor still identify its target after quantization?

**arXiv ID:** 2612.23086 | [PDF](https://arxiv.org/pdf/2612.23086v1)

**作者:** Dekun Yang `[一作]` `[通讯]` (Zhejiang University), Dekun Yang (Zhejiang University)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文考察权重编辑器在量化之后是否仍能识别其目标对象，研究的是通过先前指派来识别某一实体、且合法移动要求恰好有一个持有者的修正机制。作者将站点计数编码进一个已有的投影中，并证明在某一跨度条件下，秩一扰动可以在保持固定转录序列上所有 logit 不变的同时改变被推断出的计数；他们还推导出一个整数唯一性检验方法，以及在存储过程中将计数响应集中到单一列时的一个紧的最坏情形界。在 48 个新面板上，直接读出在四位舍入后恢复了 Qwen2.5-3B-Instruct 的全部决策三元组；而在 SmolLM2-135M-Instruct 上，同样的读出在使用稠密探针时未能通过任何面板，但使用坐标探针时通过了全部 48 个面板，且该模型在 29 个面板上对两个移动者均给出了正确回答。在另一项包含 32 个面板的 SmolLM2 实验中，仅存储的反射在所有面板上都保留了全部去程与返程决策，而角度匹配的随机反射则一个也未保留，随机舍入同样保留了每一个决策循环。然而，只有十个对齐的面板恢复了全部四个移动者的答案，且没有任何面板能在整个循环中恢复所有人的答案，据此作者得出结论：这些结果将授权一次编辑所需的信息与生成其后果所需的信息区分了开来。

---

## 82. Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller

**arXiv ID:** 2612.23085 | [PDF](https://arxiv.org/pdf/2612.23085v1)

**作者:** Deepak Babu Piskala `[一作]` `[通讯]`, Deepak Babu Piskala

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文研究了在不依赖模型自行书写推理过程的情况下，一个冻结的40亿参数决策模型（仅对调用方给定的候选选项返回校准后的概率分布，不生成任何文本）在多大程度上能够求解多步约束问题，这与大多数依赖模型输出推理文本的语言模型推理方法形成对比。该方法采用一个符号化控制器，由它掌握状态、调度查询、锁定并擦除答案，但它从不校验约束条件，也不删除任何选项；所有判断均来自模型本身。控制器会重新陈述每个数独单元（行、列、宫）所包含的数字，而相当一部分性能提升正依赖于这些单元列表。逐次求解的校准消除了标签先验，而基于置信度排序的解码——其灵感来自掩码扩散模型的自适应去掩码调度——会锁定最确定的答案并在必要时重新提问。在60道留出的9×9数独题上，该方法解出15/60（95%置信区间为16%–37%），而一次性预测以及16k词元预算下的Qwen3-4B推理（其多数思维链会耗尽该预算）均未能解出任何一题。对于可从单元列表中直接读出数字的被锁定单元格，模型未出现任何错误（683/683），而在非强制锁定的单元格上正确率为53%。加入有监督的读出头后，解题数提升至23/60。在ZebraLogic上，该流程将一次性求解数提高了一倍以上（从27/200增至61/200），但启用思考模式的Qwen3-4B在50道题上表现更好（33/50对15/50），表明该方法相对于具备推理能力的模型的优势取决于具体任务。

---

## 83. One-Shot Collaborative Learning via Generative Data Synthesis

**arXiv ID:** 2612.23079 | [PDF](https://arxiv.org/pdf/2612.23079v1)

**作者:** William Weijia Zheng `[一作]` (Chinese University of Hong Kong), Ying-Jun Angela Zhang `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Machine Learning` `Classification` `Data Synthesis` `Federated Learning` `Optimization` `Data-Centric Learning` `Image`

为应对分布式深度学习中训练数据采集于边缘设备与物联网传感器所带来的通信开销挑战，本文提出了一种一次性协同学习方法：各客户端将本地训练得到的参数化生成器上传至服务器，服务器据此选择性地合成训练数据集以用于集中式下游学习。作者从理论上证明，下游学习性能由真实数据分布与合成数据分布之间的 Wasserstein 距离所决定，并进一步设计了一种数据混合算法，通过最小化特征域 Fréchet 距离（作为分布匹配的可处理替代目标）来优化来自各个生成器的样本混合比例。与现有的一次性协同学习方法（这些方法上传本地训练的模型或本地预测器以供服务器端聚合，可能存在本地数据表征不充分或对数据异质性过于敏感的问题）不同，所提方法利用本地数据分布的表征，为服务器合成训练样本提供了充分的信息。在真实图像分类数据集上的实验表明，所提方法优于现有基线方法，在数据分布异质的情形下尤为明显。

---

## 84. Barriers to Scaling AI Companion Evaluations

**arXiv ID:** 2612.23067 | [PDF](https://arxiv.org/pdf/2612.23067v1)

**作者:** Nari Johnson `[一作]` (Transluce), Conrad Stosz `[通讯]` (Transluce)

**关键词:** `Computers and Society` `Safty and Privacy` `Large Language Model` `Text`

本文聚焦于对人工智能伴侣系统进行独立评估的迫切需求，考察了研究者在尝试测试十二款广泛使用的消费级AI聊天机器人时所面临的法律与技术障碍。作者发现，全部十二款应用均存在程度不一的此类障碍，从而制约了严格的独立测试；即便在技术上可以对消费级应用进行测试的情况下，测试过程往往仍然复杂且成本高昂，这极大地限制了实践中独立评估所能开展的范围。作者在结论中提出了扩大访问权限的具体措施，包括法律上的"安全港"条款以及可信访问机制，使善意评估者能够绕过技术反制手段。

---

## 85. ClinCards: Turning Clinical Error Descriptions into Training Data for Rehabilitation Exercise Assessment

**arXiv ID:** 2612.23072 | [PDF](https://arxiv.org/pdf/2612.23072v1)

**作者:** Wenyue He `[一作]` (Harbin Medical University), Hanyuan Zhang `[通讯]` (Hawkes Institute, University College London)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data Synthesis` `Data-Centric Learning` `Anomaly Detection` `Transformer` `Video` `Biomedical Data` `Sequential` `Benchmark`

康复运动评估需要对具体的动作错误进行分类，但带标注的录制数据稀缺，而通用的合成扰动又缺乏具体的错误信息。为解决这一问题，ClinCards 引入了由受训的康复专业人员撰写的结构化"错误卡片"，用以指明错误发生的位置、程度和时刻；随后由一个确定性的运动学引擎将每张卡片施加到正确的动作重复上，从而为任意骨架分类器生成带标注的错误训练样本，且推理阶段无需做任何改动。在 REHAB26 数据集上，ClinCards 在留一被试（LOSO）和跨视角两种协议下改进了十一个分类器中的八个，其中包括七个已发表康复模型中的五个，配对 95% 置信区间均高于零；其中 MotionBERT 取得最佳整体性能，LOSO 平衡准确率为 0.644，跨视角为 0.616。对照实验将这些性能增益归因于卡片内容以及最困难的错误类型。值得注意的是，在完全没有真实错误标签的情况下，仅凭卡片即可将 KERAAL 患者错误检测至与指导录制数据相当的水平（AUROC 0.830）。论文被接收后将公开卡片、代码和视频。

---

## 86. Deep Reinforcement Learning Based Coordinated TDMA for IEEE 802.11bn (Wi-Fi 8)

**arXiv ID:** 2612.23046 | [PDF](https://arxiv.org/pdf/2612.23046v1)

**作者:** Seungmin Lee `[一作]` (Newratek), Joonsoo Lee `[通讯]` (Newracom)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Reinforcement Learning`

本文研究了协调式TDMA（Co-TDMA）中在传输机会（TXOP）内进行传输调度的难题，Co-TDMA是IEEE 802.11bn（Wi-Fi 8）中提出的一种多接入点协调技术，旨在支持下一代超高可靠性应用。作者提出了一种基于内存与计算高效的深度强化学习（DRL）算法的端侧在线学习框架，用于Co-TDMA调度，并结合了一种可调节时延—吞吐量权衡的奖励设计。作者证明，所提方法能够降低在视频（VI）业务拥塞的网络中语音（VO）业务的最坏时延，同时还分析了其对重叠传统网络的影响。

---

## 87. PAIR-V: A Probe-Guided Agent for Optimizing Instruction Sequences and Register Use in LLVM

**arXiv ID:** 2612.23059 | [PDF](https://arxiv.org/pdf/2612.23059v1)

**作者:** Xiaoxiao Chen `[一作]` (Shanghai University), Xueying Guo `[通讯]` (DeepTranscend Ltd.)

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency` `AI Code Assistant` `Agentic AI` `Contrastive Learning`

将编译器后端适配到不断演进的向量处理器微架构需要大量人工投入，本工作提出了PAIR-V——一个探测引导的智能体，通过两个互补模块实现向量处理器LLVM后端优化的自动化。第一个模块为优化机会识别，利用目标RTL构建对比性探测（probe），比较功能等价指令序列的周期数；第二个模块为伪依赖诊断，检查寄存器分配后的机器码，以判定物理寄存器复用是否制约了指令调度带来的收益。该智能体将探测发现与反复出现的工作负载模式综合为可复用的后端补丁，并通过正确性检查、机器码审查和周期测量对其进行精炼。在每个目标八轮优化的预算下，该智能体在四款RISC-V向量处理器（Ara、Venus、Saturn和Spatz）的RTL仿真中，将LDPC译码周期数相对于LLVM -O3基线降低了33.20%–71.44%，并在其他通信类工作负载和AI推理内核上观察到额外的周期削减。在全部四个目标上，完整的双模块智能体配置所取得的最佳译码周期数均低于任一单模块变体，也低于在同等条件下（可访问相同的RTL、工作负载代码和性能反馈）的直接智能体。

---

## 88. Fast Decisions Like Jev: Dissecting System One Modeling for Multimodal Medical Reasoning

**arXiv ID:** 2612.23041 | [PDF](https://arxiv.org/pdf/2612.23041v1)

**作者:** Raza Imam `[一作]` (Mohamed Bin Zayed University of Artificial Intelligence), Mohammad Yaqub `[通讯]` (Mohamed Bin Zayed University of Artificial Intelligence)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Classification` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Large Language Model` `Multimodality` `Text` `Image` `Biomedical Data` `Benchmark`

许多医疗决策涉及在一组有限的诊断备选方案或预定义结果中进行选择，而非生成任意文本，然而现代视觉-语言模型通常仍以自回归生成的方式处理此类任务。以Typesafe的Jev为代表的"系统一"（System One）范式提出，当可能的结果已知时，模型可以直接做出决策而无需自回归解码。为系统性地评估这一设计空间，作者提出了Medical SysOne——一项跨七个医疗问答与视觉问答基准的受控实证研究，逐步考察了移除自回归解码、面向决策进行专门训练、适配底层模型以及从自回归模型转向非自回归决策模型所带来的影响，同时也探讨了模型置信度如何在推理阶段支持选择性作答与弃答。研究表明，从生成式转向直接医疗决策并非一步到位的改进：有利于效率的取舍未必能带来最佳预测，而提升准确率的取舍也未必产生更可靠的置信度估计。这些权衡在文本任务与视觉任务之间、在自回归与非自回归模型之间还存在差异，这挑战了"存在一条通往系统一医疗推理的最优路径"这一假设，并揭示出一组相互依存的设计选择，用以决定何时可以移除生成过程、何时决策专用训练有效，以及模型何时应当完全弃答。

---

## 89. MPMMine Leaderboard: a platform for systematic evaluation of Mathematical Programming model mining algorithms

**arXiv ID:** 2612.23039 | [PDF](https://arxiv.org/pdf/2612.23039v1)

**作者:** Tomasz P. Pawlak `[一作]` (Poznan University of Technology), Rafał Stachowiak `[通讯]` (Poznan University of Technology)

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning` `Large Language Model` `Text` `Benchmark`

从领域知识工件中获取约束并挖掘数学规划（MP）模型，由于缺乏广泛认可的实验协议、使用各自定制的基准、临时设定的质量度量、互不兼容的数据格式以及各异的MP模型表示方式，一直难以进行比较和复现。为解决这一问题，本文提出了MPMMine排行榜，作为一个基准测试与报告平台，支持在统一实验基础上对MP模型发现方法进行公平、可复现且具有统计学依据的比较。每个算法在独立的容器中运行，通过轻量级适配器将标准化训练数据映射为各实现所需的输入格式，并将挖掘出的MP模型转换回MiniZinc表示；源自MPMMine数据集的基准既可在本地执行，也可通过Slurm在分布式集群上运行。评估采用k折交叉验证，覆盖多个真实公式化方案、参数实例和训练集规模，生成信息丰富的度量指标以及聚合均值与置信区间。该平台使研究者能够考察可从不同类型的领域知识（包括解、非解、自然语言描述及其组合）中恢复出多少MP模型结构，并支持回归测试、消融研究和可复现性验证。它还可对原本互不兼容的实现方式进行受控比较，涵盖符号方法、进化搜索、形式化技术以及生成式人工智能。

---

## 90. The Deepfake Hydra: An empirical audit of open-weights deepfake models post-takedown

**arXiv ID:** 2612.23104 | [PDF](https://arxiv.org/pdf/2612.23104v1)

**作者:** Will Hawkins `[一作]` (University of Oxford), Brent Mittelstadt `[通讯]` (University of Oxford)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Image`

本研究对2025年5月Civitai平台开展的大规模下架行动之后开放权重深度伪造模型的持续性进行了实证审计。该次下架行动移除了数万个旨在生成特定可识别人物（以女性为主）图像的模型权重。作者追踪了此前托管于Civitai的34,439个深度伪造模型，发现尽管其中99.3%确实已从该平台移除，但根据Civitai Archive（一个通过SHA-256哈希值追踪模型文件的索引服务）的记录，这些模型中有98.9%仍在线上有索引。具体而言，83.5%的被下架模型都能找到哈希值完全一致的镜像文件，其中大多数镜像集中在两个平台上——TensorFiles和Hugging Face——镜像总数达50,767个，部分模型被镜像超过100次。尽管Hugging Face已针对深度伪造模型采取了零散的执行措施，但仍有更多此类模型被持续上传，由此形成了作者所称的"九头蛇效应"，即已被删除的模型通过跨平台的镜像网络持续存续。研究结果表明，从单一平台移除模型权重并不能确保其在更广泛的生态系统中消失。作者建议部署和维护哈希匹配数据库，并可能将其建设为跨行业的哈希索引，作为为试图访问或分享深度伪造模型的用户制造障碍的第一步，同时就这些发现与建议所涉及的开放性政策问题展开了讨论。

---

## 91. Understanding External Input Surfaces in Agentic Systems: A Taint-Guided Study of OpenClaw

**arXiv ID:** 2612.23098 | [PDF](https://arxiv.org/pdf/2612.23098v1)

**作者:** Chijin Zhou `[一作]` (East China Normal University), Bin Gu `[通讯]` (Beijing Institute of Control Engineering)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI` `Text`

智能体系统（Agentic systems）允许用户以自然语言指定目标，并由系统自主地跨工具、应用和资源进行规划与执行，随着其获得真实权限，也带来了显著的安全风险。尽管已有研究考察了提示注入、工具滥用和过度代理等威胁，并探索了访问控制与执行隔离等防御手段，但这些理解大多仍聚焦于交互边界，对于不可信外部输入如何被纳入系统并在真实智能体软件内部生效，仍缺乏深入探讨。本文以 OpenClaw 作为代表性智能体系统，设计了一套污点引导的工作流来研究外部输入风险：该工作流识别面向智能体执行的语义汇聚点（sink）类别，通过定制化的跨过程污点分析恢复从源到汇聚点的传播路径，并追踪所发现的暴露面在真实运行过程中如何被触发。研究发现，OpenClaw 所暴露的外部输入面比以提示为中心的视角所暗示的更为广泛，这些输入面在执行过程中的贡献并不均衡，且与风险相关的路径和保护覆盖的分布也不均衡。通过展示不可信输入如何经由具体的软件路径传播，进而塑造模型可见的上下文、运行时状态或执行控制，本文的结果凸显了从基于实现的软件工程视角审视智能体安全的必要性。

---

## 92. FleetAlign: Aligning Embodied Multi-Agent Systems against Compounding Gray Failure

**arXiv ID:** 2612.23083 | [PDF](https://arxiv.org/pdf/2612.23083v1)

**作者:** Wonyong Jeong `[一作]` (Korea Advanced Institute of Science and Technology), Gunhee Kim `[通讯]` (Seoul National University)

**关键词:** `Multiagent Systems` `Robotic Intelligence` `Safty and Privacy` `Optimization` `Agentic AI` `World Model` `Multimodality` `Benchmark`

本文研究了具身多智能体系统中的复合灰色失效（Compounding Gray Failure, CGF）问题，即在智能体之间进行交接时，物理状态中的微小误差会持续存在并在后续工作中不断累积放大，从而危及共享目标的实现。作者指出，现有方法虽然利用视觉-语言模型或世界模型能够检测局部错误，却忽视了那些看似可接受的输出如何损害下游工作；同时，实际部署中往往涉及来自不同供应商的黑箱智能体，这限制了需要检查内部模型的方法的适用性。为解决这一问题，他们提出了FleetAlign，该方法在关于未来输入不确定的条件下，通过跨交接环节进行规划，将黑箱智能体的决策与共享目标对齐；它会估计当前选择是否使执行角色剩余的工作仍然可完成，并在必要时利用一个预测下一状态与违约概率的世界模型，对采样得到的未来输入进行推演比较。作者还构建了CGF-Bench，这是一个用于评估具身智能体之间在线物理交接中误差传播的基准测试。实验表明，在较大交接规模下，FleetAlign取得的平均CGF和任务失败程度均低于所有被评估的基线方法。

---

## 93. Length Feedback and Reversed Sample Rankings in Direct Preference Optimization

**arXiv ID:** 2612.23080 | [PDF](https://arxiv.org/pdf/2612.23080v1)

**作者:** Hua Qu `[一作]`, Zhaodong Wang `[通讯]`

**关键词:** `Machine Learning` `Generation` `Optimization` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Text`

本文研究了摘要任务中直接偏好优化（DPO）的一种问题现象：即使元学习器的输入能够区分被翻转的偏好对与未被翻转的偏好对，学习得到的权重却可能反常地赋予翻转（含噪）样本对更高的权重，作者将这种反转称为"样本排序反转"（reversed sample rankings）。作者在注入标签噪声的双网络DPO设定下验证了这一现象：在观测标签偏向更短摘要的样本对中，隐式奖励间隔（implicit reward margin）能够正确地将未翻转样本对排在翻转样本对之上，AUC为0.739，但学习得到的加权方案却将这一排序颠倒，AUC仅为0.261。他们解释说，监督式的外层损失会强化这种反转，因为当翻转标签与策略相冲突且其偏向更短的回复时，会产生强烈的朝向简洁性的梯度；他们在Dr.DPO中沿长度坐标推导出一条负反馈定律，量化了自适应权重如何削弱该效应。在基于Llama 2 7B、30%标签噪声的实验中，作者提出了两种干预方法：SDR从加权分数中移除拟合得到的长度成分，使偏向简洁性的样本对的权重AUC从0.266提升至0.687；SH1-Align则将外层的长度均衡状态与近期训练情况对齐，在观测偏好偏向简洁性的样本对上达到0.742的AUC，而共享网络基线仅为0.458。相对于同一参照模型，这两种干预方法分别将胜率提升了8.66和8.85个百分点，表明纠正由长度驱动的权重反转能够在生成质量上带来切实的增益。

---

## 94. GaussW: Momentum with Per-Weight Step Sizes from the Weight Distribution

**arXiv ID:** 2612.23077 | [PDF](https://arxiv.org/pdf/2612.23077v1)

**作者:** Muhammad Irfan `[一作]` `[通讯]`, Muhammad Irfan

**关键词:** `Machine Learning` `Optimization` `Classification` `Transformer` `Image` `Text`

作者研究了一种用于自适应优化的替代信号——利用每个权重在其所属张量中的自身位置，而非其梯度的二阶矩估计——并提出了 GaussW 方法：该方法仅维护单一动量缓冲区，将其按张量或按行归一化为单位均方根，并依据权重的 z 分数以高斯函数 exp(-z²/2τ²) 对每个坐标的步长进行缩放，且仅当该步长使权重远离张量均值时才施加此因子。若去掉高斯因子，该方法即退化为归一化动量 SGD，从而构成一个直接的消融对照。在一个小型字符级 GPT 上的探索性实验中，GaussW 取得了低于经调优的 AdamW 的验证损失（1.448 对 1.496），但在预注册、使用留出设置和 8 个新随机种子的确认实验中，这一优势未能复现：在 GPT、CIFAR-10 和 SST-2 上，与 AdamW 的配对差异的 95% 置信区间均包含零，而 GaussW 在这三项任务上始终优于动量 SGD，且优化器状态仅为 AdamW 的一半。移除高斯因子会损害 GaussW 在两项从零训练任务上的表现，证实了其贡献。在仅进行单遍数据训练的语言模型上（此情形下过拟合无从获益），AdamW 优于 GaussW（测试损失差异 +0.044，区间 [+0.036, +0.052]）。一个结合了梯度预归一化和基于中位数的 z 分数的变体，在第二次预注册的 8 个额外种子上测试，在 CIFAR-10 上优于 AdamW（+0.59 个百分点），但在 GPT 和语言模型上更差，在 SST-2 上持平；在这些种子上，GaussW 本身在 GPT 和 SST-2 上也落后于 AdamW。作者得出结论：所测试的 GaussW 各个版本总体上均不优于 AdamW，且所有结果均来自小型模型。

---

## 95. LogiClose: Timing-Guided Logic Restructuring for Post-Route Timing Closure in 3D ICs

**arXiv ID:** 2612.23075 | [PDF](https://arxiv.org/pdf/2612.23075v1)

**作者:** Shuo Ren `[一作]` (The Chinese University of Hong Kong), Tsung-Yi Ho `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Hardware Architecture` `Optimization` `Large Language Model` `Agentic AI`

传统的布线后时序修复依赖于门尺寸调整和缓冲器插入，无法解决结构性时序瓶颈；而在面对面（face-to-face）3D IC中，逻辑重构尤为困难，因为重写的时序影响只有在重新布线之后才能确定，而重新布线可能改变共享负载和层间连接。为解决这一问题，本文提出了LogiClose——一个时序引导的布线后局部逻辑重构框架，它在关键锥（critical cone）内构建到达时间剖面（arrival-profile）上下文，涵盖输入到达时间、共享负载、布局位置和层信息，并利用基于大语言模型的智能体引擎在该上下文的引导下提出功能等价的局部重写。每一项候选重写都通过一套时序收敛流程进行评估，包括匹配的一致性回放、新的寄生参数提取、签核时序分析和等价性检查，只有在通过布线后时序与等价性验证后，该修改才会被接受。在基于Nangate45和ASAP7的八个已完成布线的面对面3D设计技术案例中，LogiClose在每个案例上都将签核WNS相比布线后修复改善了最多45 ps，将最高频率提升了最多5.0%，并消除了布线后修复所遗留时序违例的最多24%，而OpenROAD的重构方法则导致时序恶化。消融实验进一步表明，移除到达时间剖面上下文会使相对于修复的时序增益降低约一半，凸显了该上下文在引导有效逻辑重构中的重要性。

---

## 96. Grid2Lane: Cells Estimate Geometry, Queries Decide Lanes for Monocular 3D Lane Detection

**arXiv ID:** 2612.23065 | [PDF](https://arxiv.org/pdf/2612.23065v1)

**作者:** Xiang Jia `[一作]` (Independent Researcher), Aizierjiang Aiersilan `[通讯]` (George Washington University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Image` `Benchmark`

本文研究了面向车载嵌入式处理器实时部署的单目三维车道线检测问题，聚焦于稠密方法的一个缺陷：这类方法在鸟瞰图网格中逐格预测横向位置与高度，却依赖事后聚类或图搜索来确定哪些格子构成车道以及车道在何处终止，并由分数阈值决定这些结果。作者发现，在一个较强的稠密基线上，聚类产生的误检中有84%源于这两个逐车道决策的错误。为此，他们提出Grid2Lane（G2L）：保留稠密头对逐格几何量的预测（预测物体性、横向位置和高度，并采用道路剖面先验以在坡道上维持逆透视变换的对齐），但将逐车道决策交给一组固定数量的查询，每个查询预测其对各个格子的归属概率，与真值车道一对一匹配并在整条车道上进行监督；解码阶段应用两个阈值并对稠密几何量做归属加权平均，从而生成单一静态图。在相同的稠密输出下，G2L在完整精确率-召回率曲线上均优于聚类、逐行连接以及带图搜索的学习式邻接方法，在相同召回率下精确率比聚类高3.7个百分点；当用G2L查询替换BEV-LaneDet中的聚类而不改动其他架构时，F1提升1.4。在OpenLane基准上，G2L在测试的三种骨干网络上均取得最高F1：使用ResNet-18时F1为67.5（超过所有使用ResNet骨干的已发表方法，包括使用激光雷达、多帧或地图先验的方法），使用ResNet-50时为68.3，使用冻结的DINOv3 ViT-B时为69.1，在上述每种情况下均超越所有已发表方法。G2L-S在Jetson Orin Nano Super上运行耗时12.1毫秒，且当检测车道数从零增至十条以上时，延迟仅增加0.3毫秒。

---

## 97. Autonomous Intracardiac Echocardiography View Acquisition by Closed-loop Robotic Control from Catheter-tip Ultrasound

**arXiv ID:** 2612.23042 | [PDF](https://arxiv.org/pdf/2612.23042v1)

**作者:** Jaeyoung Huh `[一作]` (Digital Technology & Innovation, Siemens Healthineers), Dorin Comaniciu `[通讯]` (Digital Technology & Innovation, Siemens Healthineers)

**关键词:** `Robotics` `Robotic Intelligence` `Autonomous Driving` `Optimization` `Simultaneous Localization and Mapping` `Image` `Sequential` `Biomedical Data` `Mesh` `Ultrasound`

获取和重新获取诊断用心脏内超声（ICE）切面在技术上要求很高且依赖操作者经验，因为成像传感器嵌入于在跳动心脏内运动的柔性导管之中。为解决这一问题，作者提出了一种闭环的"图像到动作"机器人系统，可基于导管头端超声自主获取临床定义的ICE切面：系统利用连续采集的超声观测与临床医师指定的目标切面，估计当前成像与目标成像之间的关系，并据此生成导管控制更新。该系统采用模块化的"感知到驱动"架构，将目标切面推断与导管驱动映射相分离，从而在使用一次性导管时、部署过程中无需外部定位跟踪即可运行，同时由可靠性估计来调控重规划与停止。作者利用858例临床病例的ICE图像及重建的心脏网格模型、台架导管实验、流体驱动的心脏仿体以及两例在体猪实验对该系统进行了评估。在回顾性临床评估中，预测的成像扇区在六个目标类别上定位目标解剖结构的平均中心—扇区距离为6.5–11.3毫米；在仿体实验中，机器人经1–3次闭环重规划迭代即获取到目标切面；在体实验则在生理成像条件下重现了目标切面的表现。这些结果表明，基于超声驱动的闭环机器人控制用于ICE切面自动获取与恢复是可行的。

---

## 98. VI-DFER: A Vietnamese audio-visual dataset for dynamic facial expression recognition with soft labels

**arXiv ID:** 2612.23063 | [PDF](https://arxiv.org/pdf/2612.23063v1)

**作者:** Cong Khanh Nguyen `[一作]` (FPT University), Van Thong Huynh `[通讯]` (FPT University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Data-Centric Learning` `Large Language Model` `Video` `Audio` `Text` `Multimodality` `Benchmark`

现有的视听情绪识别基准主要以英语或中文为主，越南语则严重缺乏代表性。为填补这一空白，作者提出了VI-DFER，一个越南语动态面部表情识别数据集，包含来自881个YouTube频道的13,532个真实场景语音片段，总时长11.0小时，每个片段均包含主体人脸轨迹、场景音频和文字转录。在软标签构建方面，作者使用两个多模态大语言模型以及三个分别针对面部、语音和动作单元的模型对每个片段的七类情绪进行打分，并依据类别特定的可靠性对这些分数进行加权，再在开发集片段上校准至人类投票比例；硬标签则对327个片段取人类多数意见，其余片段取软标签中得分最高的类别。在一个包含254个片段、具有人类多数标签的金标准测试集上，机器标签与多数意见的一致率为74.0%；在随机抽样的130个片段中，达到置信度阈值的66个机器标签里有62个与多数意见一致，而低于阈值的64个被标记为待复核的片段中包含了30个错误中的26个（按随机期望仅为14.8个），表明基于置信度的复核规则具有实用价值。在五个频道不重叠的数据划分上对六种音频、视觉及视听基线进行评测，以硬标签计算的非加权平均召回率（UAR）从AudioMAE的22.92%到ABVnet的60.13%不等；值得注意的是，从视听基线中移除音频会使其UAR下降4.7至7.4个百分点，而软标签训练虽在相对人类投票的交叉熵上表现更低，却未能带来一致的UAR提升，说明软标签方法并不能普遍改善识别性能。

---

## 99. Scalable Algorithms for Sum-of-Radii Clustering with Bounded Radii

**arXiv ID:** 2612.23288 | [PDF](https://arxiv.org/pdf/2612.23288v1)

**作者:** Mehrshad Taziki `[一作]` (ETH Zurich), Ali Vakilian `[通讯]` (Rutgers University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究了半径和（sum-of-radii，SoR）聚类问题。该方法在资源分配与数据摘要等领域被广泛研究，其目标是使各簇半径之和最小化，但其目标函数往往会产生规模过大的簇，这在实际应用中并不理想。作者通过证明 SoR 目标与 k-中心目标在同时近似下的紧双准则下界，对这一局限性进行了形式化刻画，由此引出了有界半径半径和聚类问题（bounded-radius sum-of-radii clustering，BRSoR），其目标是在每个簇满足给定最大半径约束的前提下使簇半径之和最小化。为求解 BRSoR，作者提出了一个可扩展的贪心算法，其近似比为 O(log n)，并通过用精心构造的聚类对算法进行初始化，进一步将近似比改进为 O(log k)。在大规模数据集上的实验评估表明，该贪心算法既具有可扩展性又高效，在运行时间上优于基于线性规划的方法，同时取得相当的解质量。作者还将结果推广到更一般的形式，例如有界半径半径和的 p 次幂目标（BRSoR^p），并为其提供了具有较强理论保证的高效算法。

---

## 100. Validate, Diagnose, Distill: Meaning-First Evaluation of LLM Text Simplification for Accessible Psychosocial Counselling

**arXiv ID:** 2612.23275 | [PDF](https://arxiv.org/pdf/2612.23275v1)

**作者:** Eric Rudolph `[一作]` (Technische Hochschule Nürnberg Georg Simon Ohm), Jens Albrecht `[通讯]` (Technische Hochschule Nürnberg Georg Simon Ohm)

**关键词:** `Computation and Language` `Knowledge Distillation` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文探讨德语无障碍心理社会心理咨询中的文本简化难题——在该场景下，简化错误会扭曲治疗含义，给有认知或语言障碍的读者带来误导。作者在一个移动心理咨询应用中提出了三阶段研究流程（验证、诊断、蒸馏），该应用按需将咨询师的消息转换为简化语言。在验证阶段，使用领域特定的通俗语言规则进行提示的成对大模型评审，其与人类评分的相关性与受训评分者相当（基于1,465条人类评分），且对位置偏差和自我偏好具有稳健性。在诊断阶段，由该评审构建的"批评—改进"循环在按简洁性评分时赢得对决，但作者表明这一标准偏袒简洁性而牺牲意义保留：当优先评分意义时，结论发生反转，该循环悄然丢弃或稀释的核心信息量是更大的零样本模型的两倍，这一反转在一项盲测人类研究中得到确认。在蒸馏阶段，一个30亿参数的本地部署学生模型在从意义保留的零样本输出（而非循环输出）进行蒸馏后，达到了与约大40倍的教师模型相当的意义保留水平，不过教师在简洁性上仍保持优势（胜负比为65:35）。

---

## 101. AnaMorph: Efficient Analog-Initialized Latent Transport for Probabilistic Downscaling across Regional Domains

**arXiv ID:** 2612.23252 | [PDF](https://arxiv.org/pdf/2612.23252v1)

**作者:** Oph{é}lia Miralles `[一作]` (Norwegian Meteorological Institute), Aram Farhad Shafiq Salihi `[通讯]` (Norwegian Meteorological Institute)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Super Resolution` `Retrieval` `Compression` `Domain Adaptation` `Representation Learning` `Computational Efficiency` `Auto Encoder` `Flow-based Model` `Image` `Time Series` `Physics Related`

业务级全球天气预报能够刻画天气尺度系统的演变，但缺乏公里级的区域细节。本工作提出了 AnaMorph——一种以相似类比（analog）初始化、基于潜空间传输的模型，它从相似的全球环流状态中检索完整的历史区域残差，并将其适配到当前条件下。大气残差被编码到压缩的潜空间中，生成式模型在该空间内训练，并由一个共享解码器利用高分辨率地形与地表覆盖信息（包括高程、粗糙度、水体、植被和城市比例）在原生网格上重建场。该模型在欧洲多个具有不同几何结构、分辨率和更新频率的区域分析数据集上完成训练。从类比样本库中抽取的单个成员能够还原出组织化的锋面、地形性和对流性结构，同时与大范围环流保持一致。完整训练流程需要 3840 GPU 小时，约 30 小时的累计墙钟时间；一个 20 成员的集合预报在单块 GPU 上生成耗时不足五分钟，从而为从业务全球预报快速生成跨越异构欧洲区域的、类似分析场的概率性区域场提供了一条高效途径。

---

## 102. Multimodal Authority Routing for Inference-Time Jailbreak Defense

**arXiv ID:** 2612.23209 | [PDF](https://arxiv.org/pdf/2612.23209v1)

**作者:** Yuyu Guo `[一作]` (Ant Group), Jingkuan Song `[通讯]` (Tongji University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

多模态大语言模型（MLLMs）继承了语言模型的安全机制，但通过视觉输入面临额外的失效模式——场景文字、排版式提示或类OCR载荷都可能携带不安全指令。作者识别出一种他们称之为"权威转移"（authority transfer）的现象：视觉内容从充当上下文证据转变为充当模型会予以执行的指令来源，而这种"读取—执行"的转变为一种尚未被充分探索的内部调控信号。为解决这一问题，他们提出了多模态权威路由（Multimodal Authority Routing, MAR）——一种无需更新模型参数的推理时防御方法，它利用离线校准的方向与阈值计算每个输入的隐状态路由分数，并仅在非良性路由上对视觉与文本token施加针对性的键/值干预。与未做防御的Qwen3-VL-8B模型相比，MAR在JailbreakV-20K上将攻击成功率从18.1%降至5.9%，在MM-SafetyBench上从5.3%降至3.0%，在FigStep上从41.4%降至8.2%。总体而言，MAR在三种不同骨干模型上均降低了三个多模态安全基准的攻击成功率，同时在两个标准多模态基准上保持了模型效用。

---

## 103. Prompt Optimization for Decision Models

**arXiv ID:** 2612.23206 | [PDF](https://arxiv.org/pdf/2612.23206v1)

**作者:** Benjamin Jacob Bodner `[一作]` `[通讯]` (Independent Researcher), Benjamin Jacob Bodner (Independent Researcher)

**关键词:** `Machine Learning` `Optimization` `Classification` `Hyperparameter Search` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

本文研究的是决策模型（decision models）中选项描述的优化问题——此类大语言模型API接收一份带有简短描述的命名选项列表，并为每个选项返回一个概率——其中选项文本是用户最主要可控的调节手段。作者将六种开源提示优化器（MIPROv2、GEPA、TextGrad、Trace/OptoPrime、ReAPO 和 FAPO）适配到该场景：把每个选项描述视为可优化字段，以决策模型本身作为评价指标，提供同时指明被选中选项与正确选项的反馈，并在代码中强制执行文本规则，所有设置均在统一的数据、划分与预算框架下进行。在五个意图识别与工具选择数据集（60–199 个选项）上使用 Jev 1.14 进行的实验表明，为每个选项撰写一句话描述相比仅使用选项名称可带来 +3.5 分的提升；在此基础上，各优化器在 5,035 个留出样本上汇总带来 +0.02 分（MIPROv2，其仅修改指令）到 +5.3 分（ReAPO）的增益；其中两个可改写全部描述的代理式（agentic）优化器收益最大，而受限于每步仅可编辑两个选项的库式优化器带来 +1.3 至 +1.9 分的提升。增益在 MetaTool（199 个相互重叠的工具）上最为显著（最高 +15.6），在可测量的新测试集上依然持续，并能迁移到另外两个决策模型；但在 Banking77 上，四种额外优化器在新样本上均未超过单行描述基线，这表明所观察到的改进存在边界条件。作者发布了适配器、配置清单以及全部逐样本评分文件。

---

## 104. CapabilityBench: A Persistent-Life Benchmark for Embodied Agent Capabilities

**arXiv ID:** 2612.23203 | [PDF](https://arxiv.org/pdf/2612.23203v1)

**作者:** Anatoly Onishchenko `[一作]` (Moscow Independent Research Institute of Artificial Intelligence), Alexey K. Kovalev `[通讯]` (Moscow Independent Research Institute of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Large Language Model` `Agentic AI` `Benchmark`

在真实家庭中部署由大语言模型驱动的智能体，所需的能力远超在洁净模拟环境中执行一次性指令：一个实用的家用机器人必须能够记住此前发生的事件、对持续变化的世界作出反应，并在连续时间中的恰当时刻采取行动。现有的具身智能基准很少强调这些方面，通常将智能体置于静态环境中，每个任务都可孤立地完成，与先前的交互无关。为弥补这一空白，作者提出了 LivingGrid——一个基于网格的、可持续运行数天的家庭模拟器，其中世界通过自主动力学不断演化，人类智能体的日常作息会在机器人任务之前、期间和之后持续进行。在 LivingGrid 之上，作者构建了 CapabilityBench，这是一个包含 23 个场景的终身学习基准，涵盖真实部署所必需的四类能力：基础性的短时程与长时程操作、跨时间间隔的记忆、对变化世界的动态在线适应，以及基于时间和事件条件的时序化行动。作者评估了 SayPlan、LookPlanGraph、AutoGPT+P 以及带记忆机制的 ReAct 等现有强方法在多大程度上能够满足这些要求，并公开了代码与数据。

---

## 105. Acceleration of Adjoint-Based Adaptation through Sub-Iterations for Unsteady Simulations

**arXiv ID:** 2612.23266 | [PDF](https://arxiv.org/pdf/2612.23266v1)

**作者:** Kaihua Ding `[一作]` (ANSYS Inc.), Krzysztof J. Fidkowski `[通讯]` (University of Michigan)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Mesh` `Physics Related`

本文将基于伴随方法的网格自适应次迭代技术从定常可压缩纳维-斯托克斯模拟拓展至非定常问题。次迭代通过在多次自适应迭代中复用原始状态量和细空间伴随量来构造近似但相对精确的自适应指标，该方法此前在定常问题上已显著节省了CPU时间。定常问题的次迭代仅需空间重构即可复用上一次自适应迭代的原始状态量和细空间伴随量，而非定常问题的次迭代由于自适应后的时间历程不匹配，还额外需要时间重构。作者给出了采用p型自适应的非定常纳维-斯托克斯方程模拟结果。

---

## 106. Maximum $d$-Clique in Unit Disk Graphs: A Constant-Factor Approximation Algorithm for Arbitrary $d$

**arXiv ID:** 2612.23285 | [PDF](https://arxiv.org/pdf/2612.23285v1)

**作者:** Gautam K. Das `[一作]` (Indian Institute of Technology Guwahati), Kaustav Paul `[通讯]` (Tel Aviv University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

最大d-团（Max-d-Clique）问题要求在图中找出最大的顶点集合，使得其中任意一对顶点之间的距离至多为d；在一般的n个顶点的图上，该问题存在O(√n)-近似算法，但要近似到n^(1/2−ε)（对任意ε>0）则是NP困难的。该问题在单位圆盘图上是否存在与d无关的常数因子多项式时间近似算法，由Abu-Affash等人（SoCG'18，Discrete & Computational Geometry 2021）留为公开问题，他们仅解决了d=2的情形并给出3/2-近似（CCCG'25），而d≥3的情形仍未解决。本文首先证明，一个简单的算法——返回半径为⌊d/2⌋的最大球——在单位圆盘图上对偶数d可获得13.2的近似比，对奇数d≥3可获得250.8的近似比。随后，作者设计了一个多项式时间的13.2-近似算法，适用于奇数d≥3，从而对每个d≥2都确立了统一的13.2近似比。这两个算法仅使用输入图的邻接表表示即可运行。

---

## 107. When the Agent's Model Is the Attacker: Prompt-Injection Defenses as Control Protocols

**arXiv ID:** 2612.23265 | [PDF](https://arxiv.org/pdf/2612.23265v1)

**作者:** Markiian Chaklosh `[一作]` (AGH University of Krakow), Bartłomiej Śnieżyński `[通讯]` (AGH University of Krakow)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

针对提示注入的架构性防御手段——CaMeL、Progent、ROPE 和 FORGE——其原理是约束工具调用参数的来源或限定哪些调用被允许，但它们都假定攻击者控制的是智能体所读取的数据，而非智能体自身的模型。作者追问：在 AI 控制（AI control）场景中，即攻击者正是智能体自身模型时，这些防御是否依然有效；为此，他们将四种防御全部移植到两个 ControlArena 设置中，由一个较弱的可信模型撰写其策略，并使用三个不可信模型对其发起攻击。作为阻断手段，这些防御均告失败：没有任何一种配置既能保持有用又能保证安全，因为模型会改写被拒绝的调用。作为检测手段，基于拒绝的信号仅在攻击者按其字面目标执行、且允许审计 9% 的诚实运行时才有效；一旦攻击者知道拒绝会触发审计，FORGE 的漏检率便随模型不同达到 33%–89%。在 gpt-5-mini 的运行中，FORGE 漏检 40% 的攻击，而由同一个弱模型担任的可信监控器在 3.5% 的误报率下仅漏检 2%。作者进一步表明，某项防御能否检测出副任务取决于该副任务的具体要求；而通过“预言机”策略（oracle policies）可以发现，对于 shell 类任务，真正的约束在于防御能观察到什么，而非其策略撰写得多好。

---

## 108. AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks

**arXiv ID:** 2612.23279 | [PDF](https://arxiv.org/pdf/2612.23279v1)

**作者:** Kirill Borodin `[一作]` (lab260), Grach Mkrtchian `[通讯]` (lab260)

**关键词:** `Sound` `Classification` `Anomaly Detection` `Data-Centric Learning` `Domain Adaptation` `Representation Learning` `Graph Neural Network` `Transformer` `Audio` `Benchmark`

本文针对语音深度伪造检测器往往难以泛化到训练基准之外的新生成器、语言和信道音频这一问题，提出了AASIST4——一个以W2V-BERT 2.0为前端、结合经过扩展且更深的AASIST图后端构建的语音深度伪造检测系统，其训练数据来自42个语料库、共计26,000小时、涵盖40多种语言。作者在15个公开测试基准以及5个新引入的基准（涵盖阿拉伯语、俄语和构音障碍语音）上对AASIST4进行了评估，结果显示该系统在15个公开基准上的合并等错误率（EER）为4.05%，比此前在所有这些基准上表现最好的已发布检测器（16.3%）低四倍，并且AASIST4在20个测试集中的16个上均为最优系统。该系统在十个基准上保持低于1%的EER，即使在强噪声和时间拉伸条件下，其准确率仍高于任何已发布系统在干净音频上的表现。对80多个训练模型的研究发现：前端表征最为关键；与已发布系统之间的差距主要源于训练数据而非模型架构；数据增强不可或缺（缺少数据增强会使合并EER上升59%）；而KAN层在大规模设置下并未带来收益。迁移实验与失败分析表明，剩余的困难包括未见过的生成器家族、对抗性滤波、单元选择以及商业合成语音。为推动该领域的进一步发展，作者推出了Speech Anti-Spoofing Arena——一个覆盖34个数据集、76个系统的开放排行榜，同时发布了三个新基准：LRLspoof（66种语言）、EchoOfDysarthria（构音障碍语音）和RuASD（真实信道下的俄语），并公开了模型、代码、数据和该排行榜。

---

## 109. When Recursion is Better than Permutation: Breaking the Factorial Barrier for Directed Feedback Vertex Set

**arXiv ID:** 2612.23251 | [PDF](https://arxiv.org/pdf/2612.23251v1)

**作者:** Daniel Lokshtanov `[一作]` (University of California Santa Barbara), Saket Saurabh `[通讯]` (Institute of Mathematical Sciences)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文解决了长期悬而未决的问题：有向反馈顶点集（DFVS）问题能否在指数小于阶乘壁垒的时间内求解——自2008年该问题首次被证明为固定参数可解以来，这一壁垒始终存在。此前最优的算法，从 Chen、Liu、Lu、O'Sullivan 和 Razgon 提出的 4^k k! n^{O(1)} 时间算法开始，虽经后续工作不断改进（包括 Xiong 与 Xiao 得到的 k! 2^{o(k)}(n+m) 界），但都保留了一个 k! 因子，该因子源于对删除后至多 k+1 个特殊顶点（终端）在拓扑序中出现的顺序进行猜测。作者给出的算法能在 2^{O(k(1+log* k))}(n+m) 时间内、以多项式空间求解一个 n 个顶点、m 条弧的有向图，找到大小至多为 k 的最小反馈顶点集，或正确报告其不存在，其中 log* 为迭代对数。这一结果仅借助初等的分隔集技术，就在任意有向图上实现了近乎单指数级的运行时间，消除了在近二十年间历经每一次改进都得以存留的 k! 因子，指数中仅留下增长极为缓慢的迭代对数因子。

---

## 110. Semantics from Structure: Unsupervised Representation Learning from Multi-View Images via Distillation with Feature Fields

**arXiv ID:** 2612.23249 | [PDF](https://arxiv.org/pdf/2612.23249v1)

**作者:** Jordan A. James `[一作]` (University of Texas at Arlington), William J. Beksi `[通讯]` (University of Texas at Dallas)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Knowledge Distillation` `Segmentation` `Neural Radiance Field` `Image`

本工作针对无监督表征学习对大规模数据增强和海量数据集的依赖问题——在难以进行大规模数据采集的领域中，这种依赖往往难以实现。作者提出了"从结构中获取语义"（Semantics from Structure）这一范式，用于从多视角观测中进行无监督表征学习，利用三维几何结构从有限数据中学习鲁棒的视觉表征。其核心机制为"基于特征场的蒸馏"（Distillation with Feature Fields），在辐射场与一个随机初始化的图像编码器之间进行双向蒸馏。作者报告称，该框架能够在不使用任何数据增强和动量编码器的情况下，仅从少量图像集合中成功学习到多视角一致的语义表征，且所学表征在多种场景下的二维和三维多视角分割任务中无需额外微调即可取得较强的下游性能。这些结果表明，利用结构性先验可以在大幅降低数据需求的同时获得鲁棒的表征。

---

## 111. VideoGeneralist: Coding Agents Are Strong Video Reasoners

**arXiv ID:** 2612.23244 | [PDF](https://arxiv.org/pdf/2612.23244v1)

**作者:** Joseph Fioresi `[一作]` (University of Central Florida), Pankaj Nathani `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Video` `Multimodality`

回答关于长视频或多个相关视频的问题，需要从其视觉内容中定位并关联极小的一部分，而哪些时刻是关键的往往取决于先前的观察，这使得视觉检查成为推理过程中反复迭代的一环。现有的智能体式视频方法虽然支持这一过程，但依赖为其特定目标场景设计的专用工具、记忆结构和搜索流程。VideoGeneralist 表明，编码智能体——即为在终端中进行开放式、多步骤问题求解而设计的系统——无需专门设计即可成为强大的视频推理器：它通过一个视觉-语言模型查询接口来组合视觉推理流程，而非依靠人工设计的视觉工具集，从而以最小化配置适配视频理解任务。对于每一次查询，智能体会自主选择视频、时间窗口和帧率，并根据返回结果决定下一步检查什么，而初始指令仅描述该接口，并不规定具体的推理策略。在跨视频推理、长视频理解和时序动作定位等任务上，VideoGeneralist 在使用相同骨干模型的情况下，达到了与人工设计的智能体框架相当甚至更优的性能。该系统还能从经验中学习：一个独立的提议者智能体会根据执行轨迹和任务反馈提炼出可复用的指令（即技能），而所有模型参数保持冻结。借助习得的技能，VideoGeneralist 在 CrossVid 上取得 65.6% 的准确率，比此前最佳方法高出 2.7 个百分点；作者还展示了跨数据集的技能迁移能力，即在一个数据集上演化出的技能能够提升其在其他基准上的表现。

---

## 112. Subliminal Learning Leaves Traceable Representations in MNIST Autoencoders

**arXiv ID:** 2612.23168 | [PDF](https://arxiv.org/pdf/2612.23168v1)

**作者:** Chayanon Kitkana `[一作]` (Independent), Shivam Arora `[通讯]` (Equivariant Labs)

**关键词:** `Machine Learning` `Knowledge Distillation` `Representation Learning` `Explainability and Interpretability` `Auto Encoder` `Image`

本简短笔记研究了知识蒸馏中的潜意识学习现象，即学生模型在显式蒸馏目标之外从教师模型继承了非预期的特性。作者基于MNIST自编码器的辅助logit蒸馏设置，通过梯度路由分析证明：仅在随机噪声输入上学习模仿辅助logit的学生模型，会在其编码器中潜意识地获取与重建相关的信息和教师特有的表征。这一发现拓展了先前关于行为特征通过分类器性能实现迁移的研究，表明机制层面的表征特征同样会在蒸馏过程中传递。此外，作者进一步表明，通过比较内部表征可以追溯教师模型，即使在蒸馏目标并未显式针对重建任务的情况下，教师模型的影响仍会留下可追溯的证据。

---

## 113. Bundle Within, Hand Off Across: Decision Ownership for LLM Kernel Optimization

**arXiv ID:** 2612.23217 | [PDF](https://arxiv.org/pdf/2612.23217v1)

**作者:** Lin Gao `[一作]` (Carnegie Mellon University), Zhe Xiao `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Optimization` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Mixture of Experts` `Text` `Benchmark`

大语言模型智能体虽然能够编写GPU核函数，但其优化步骤通常仅以单一实测加速比来评判，且各项优化决策缺乏明确的归属：自由范围型智能体在一次编辑中混杂多项改动，难以判断哪项改动真正有效，编辑历史也难以解读；而分阶段型智能体遵循预设顺序，无法追踪核函数在优化过程中不断转移的瓶颈。为解决这一问题，作者提出决策归属（decision ownership）原则，将每个调优决策分配给明确的负责方，并将其实现于MEAKO（面向核函数优化的专家智能体混合系统）之中。在MEAKO里，调优决策被划分为若干优化方向，每个方向由一位专家负责，该专家利用自身的画像过滤器、策略手册和私有记忆，将本方向内的相关改动打包为一次编辑；同时由一个独立的LLM路由器负责搜索决策，它通过阅读候选核函数的画像与谱系，从动态候选池中选出一个，并在各方向之间转交给能够处理其当前实测瓶颈的专家，此外还由一个基于规则的进度监视器控制探索模式。在KernelBench上、使用NVIDIA A100 GPU并采用封堵了已知漏洞的评测协议进行评估时，MEAKO在全部三个层级上相对PyTorch实现了几何平均3.23倍的加速，是现有智能体框架的1.28至1.54倍，并且在同等成本下同样优于它们。

---

## 114. CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining

**arXiv ID:** 2612.23219 | [PDF](https://arxiv.org/pdf/2612.23219v1)

**作者:** Gaochen Wu `[一作]` (Shenzhen University of Advanced Technology), Min Yang `[通讯]` (Shenzhen University of Advanced Technology)

**关键词:** `Machine Learning` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Time Series` `Sequential` `Finance Related`

Alpha挖掘——即从金融市场中发现具有预测能力的信号——面临高维度、时变波动性、厚尾分布以及低信噪比等多重挑战，使得难以找到在发现期之后仍然有效的alpha。现有基于大语言模型的方法要么在多智能体框架中调度冻结的专有LLM，将经验积累在外部记忆中而非模型权重内，要么通过强化学习训练单一智能体，但其稀疏的轨迹级奖励只能对长时程交互提供粗粒度的信用分配。为克服这些局限，作者提出CoCo-Alpha——一个持续共进化框架，将alpha挖掘形式化为长时程智能体任务，建模为部分可观测马尔可夫决策过程，并通过与股票市场的交互训练单一大语言模型智能体。其核心机制在于：智能体对自身与市场的交互历史进行分析和归纳，提炼为结构化的alpha技能，随后以自身为教师，通过同策略自蒸馏（OPSD）提供token级稠密监督；策略网络与alpha技能研究者共享参数，并在组相对策略优化（GRPO）的联合优化下实现共进化，且部署阶段的智能体无需外部记忆或独立的研究者组件。在中证500市场的未见测试种子集上，基于Qwen3-4B-Thinking训练的CoCo-Alpha-4B在进化窗口内实现年化超额收益（AER）0.582，在窗口外仍保持AER 0.407和信息比率（IR）3.657，而由Kimi-K3、DeepSeek-V4-Pro等前沿LLM驱动的所有单智能体与多智能体基线方法的AER和IR均为负值。

---

## 115. Global Fidelity Hides Queue Churn: Evaluating Compressed Tree Ensembles for Retrospective Fraud Review

**arXiv ID:** 2612.23208 | [PDF](https://arxiv.org/pdf/2612.23208v1)

**作者:** Zhaoyi Li `[一作]` (Independent Researcher), Gangzhen Qian `[通讯]` (Google)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Compression` `Computational Efficiency` `Knowledge Distillation` `Tabular` `Finance Related`

欺诈检测系统通常会压缩提升树集成模型以降低评分成本，但分析人员只能复核一小部分流入交易，而压缩效果往往通过标签一致性或AUC来评估——这些指标并不能直接反映进入复核队列的案例发生了何种变化。本研究在电商和银行卡交易的回溯时间窗口上比较了七种压缩策略，采用一种称为队列保真度（queue fidelity, QF）的新指标，其定义为在固定容量下原始复核队列被保留的比例。作者发现，截断模型在第一个时间划分上至少保持98.7%的标签一致性，却改变了多达52%的复核案例，在第二个划分上变化比例达到68%；值得注意的是，仅用不同随机种子重新训练的九个完整模型，在没有任何压缩的情况下就已改变了约3%的电商队列和13%的银行卡队列。蒸馏在小模型规模下通常能保留更多案例，而在较大规模下保留树或小规模重训练模型表现更好。在一项探索性的模型选择分析中，将QF加入常规模型选择流程后，48组有依赖关系的比较中有39组改变了所选模型；其中31组在后续时间窗口上的QF上升，在未做校正的逐点95%区间下有22组达到显著，7组下降（均不显著），且39组变更选择中有16组涉及更大的模型。召回率非劣性在全部17组电商变更比较中成立，但在银行卡数据上仅22组中有7组成立；基于精确QF的树模型选择通常比在抽样行上拟合的平滑代理模型保留了更多后续队列。作者据此认为，在做出欺诈模型压缩决策时，应同时报告队列重叠度、欺诈召回率、评分成本以及重训练变异。

---

## 116. Variational Autoencoder-Based Latent Space Alignment for Weakly Supervised Domain Adaptation in Chest X-Ray Classification

**arXiv ID:** 2612.23164 | [PDF](https://arxiv.org/pdf/2612.23164v1)

**作者:** Ricardo Godoi Kurashiki `[一作]` (Pontificia Universidade Catolica do Parana), Andre Gustavo Hochuli `[通讯]` (Pontificia Universidade Catolica do Parana)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Representation Learning` `Computational Efficiency` `Convolutional Neural Network` `Auto Encoder` `Image` `Biomedical Data`

本文研究了计算机辅助诊断中胸部X射线分类所面临的域偏移挑战：由于采集协议、设备和患者人群等方面的差异，训练数据与目标数据之间存在分布不一致，从而削弱模型性能；而传统的域自适应策略（如迁移学习）则受到计算开销高、依赖有标注目标数据以及灾难性遗忘等因素的限制。作者提出了一种弱监督域自适应框架，该框架利用变分自编码器（VAE）对从源域训练模型中提取的紧凑特征嵌入进行潜在空间对齐，并以类别质心作为原型，通过中心损失引导目标域嵌入，从而降低类内方差与跨域差异。由于该方法在低维潜在空间中运行，而非在图像层面操作或进行完整的模型重训练，因而降低了计算开销。在Kermany和RSNA胸部X射线数据集上的跨数据集实验表明，该方法可将性能恢复至约92%，且仅需20%–40%的有标注目标数据，同时避免了完整的模型重训练，从而同时降低了计算成本与标注工作量。

---

## 117. Sensitivity Is Not a Topic: A Topic-Decorrelated Arabic-English Benchmark for Prompt Data-Leakage Guardrails and the Shortcut It Still Contains

**arXiv ID:** 2612.23242 | [PDF](https://arxiv.org/pdf/2612.23242v1)

**作者:** Mustafa S. Aljumaily `[一作]` (Missan Oil Company), Nawar S. Alseelawi `[通讯]` (University of Misan)

**关键词:** `Cryptography and Security` `Classification` `Safty and Privacy` `Data-Centric Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文探讨的问题是：员工粘贴至云端语言模型的文本的敏感性等级由组织政策决定，而非由任何内在数据类型决定。为此，作者构建了一个包含4,600条合成提示的基准数据集，涵盖现代标准阿拉伯语、伊拉克方言、阿拉伯字母转写（Arabizi）、混合文字以及英语，其设计使得参考石油公司政策中的每一个主题都出现在每一个敏感性等级上，从而消除主题作为预测信号的可能性（TopicLeak = 0.025，即该设计的结构性下限）。标注者间信度表现不一：两位外部标注者的Cohen's kappa仅为0.251，而两位作为作者的专家在二元"敏感/非敏感"判断上达成一致（kappa = 0.721），但在四级量表上并未达成一致（kappa = 0.403）；他们对460条提示的裁定标签被用作参考标准。实验结果表明，现成的PII工具无法区分敏感与非敏感提示，其中Presidio将85%的非敏感提示标记为敏感；一个本地部署的70亿参数模型作为评判器时，F1值为0.752，每条提示耗时8.6秒；而在基准上训练、并在测试时留出主题的线性分类器，F1值达0.896，每条提示仅需1.3毫秒。然而，一条极其简单的一行规则——"提示中包含数字"——即可达到F1 = 0.779，这说明尽管该基准成功消除了主题捷径，但仍存在数字捷径，作者对此进行了测量与报告。作者明确提醒，分类器结果仅在该基准上成立，并不构成对真实世界提示的任何断言。

---

## 118. B-PAC: Training Ten Million Logic Gates Without Real Numbers

**arXiv ID:** 2612.23184 | [PDF](https://arxiv.org/pdf/2612.23184v1)

**作者:** Huzi Cheng `[一作]` (Transfinis Quantum AI), Jiachen Zhao `[通讯]` (Transfinis Quantum AI)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Optimization` `Image`

逻辑门网络可通过无乘法的按位运算实现快速推理，但其训练通常依赖浮点优化，而在百万门规模下，连续松弛方法可能需要数十GB的内存，现有的离散{0,1}方法则要么仅使用单一门原语，要么只在数千门的电路上得到验证。本文提出了B-PAC（布尔传播、累积与整合）方法，该方法通过在每一步传播精确的位翻转效应（在重汇聚路径上保留共翻转，并在单线脊上归约为O(D)的反向AND扫描）直接在{0,1}空间中学习门函数与连线关系，无需浮点权重；它从四个真值表桶中以闭式形式对候选编辑进行打分，并在固定的保留集上整合编辑。利用输出端的标量损失差值，其内存内变体在1.9 GB GPU内存下将1024万个深层门槽训练至CIFAR-10上58.64%的准确率，相比之下，200轮连续松弛的准确率为59.61%但需12.0 GB内存；而原始图像流式处理则将峰值GPU内存降至56 MB，准确率为57.45%。在CIFAR-100上，将门槽分配为四层宽度时，1024万门槽达到30.80%（连续松弛为30.60%），并在2.1 GB内存下经剪枝后保留1084万个活跃的LUT-2门。将标量损失差值替换为二值间隔掩码可完全消除浮点运算（1024万门槽流式处理下为54.45%），从而实现零DSP的FPGA训练器，在芯片上以7.1秒将1000门的MNIST电路训练至92.85%的准确率。

---

## 119. Beyond Spatial Smoothing: Aligning Transcriptomic Heterogeneity for Gene Expression Prediction from Histopathology

**arXiv ID:** 2612.23156 | [PDF](https://arxiv.org/pdf/2612.23156v1)

**作者:** Zhuoyan Ge `[一作]` (Shanghai Jiao Tong University), Xiao Zhou `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Domain Adaptation` `Transformer` `Contrastive Learning` `Image` `Biomedical Data`

从组织病理学图像预测空间基因表达是空间转录组学的一种便捷替代方案，但如何在预测中保留各点位（spot）之间的转录组异质性仍是一个挑战。现有方法通常将病理学基础模型（PFM）特征与上下文建模相结合，却可能低估点位之间的转录组差异，而对重叠邻域上下文进行聚合还会进一步削弱这些差异。为解决这一问题，FRECKLE 将来自冻结 PFM 的区域池化图块（patch）标记与全局 CLS 嵌入相融合，以捕捉细粒度的形态学信息，并引入 KL 散度目标函数，在全局上下文聚合之前，使点位间特征相似度分布与由实测表达相关性导出的目标分布相对齐，从而促使模型学习到具有转录学意义的表征。随后，模型通过距离感知的全局注意力和一个回归头预测空间基因表达。在 ST-Net、HER2ST 和 SCC 数据集上的实验表明，FRECKLE 取得了当前最优的基因表达预测性能，并更好地保留了点位间的转录组异质性；跨多种 PFM 的实验进一步证明了 FRECKLE 不局限于单一编码器的广泛适用性。

---

## 120. Subliminal Priming: Models Trained on Mixture Preference Data are More Susceptible to Subliminal Transfer

**arXiv ID:** 2612.23123 | [PDF](https://arxiv.org/pdf/2612.23123v1)

**作者:** Yitian Sun `[一作]` (McGill University), Yuxiao Li `[通讯]` (Independent Researcher)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text`

本文研究了阈下学习（subliminal learning）的数据成本——即通过数字序列等语义无关的数据将某种行为特征从教师模型迁移到学生模型，通常需要超过一万条唯一数据行——这一成本是针对每种特征分别支付的，还是可以共享并预先支付的。作者提出了"阈下启动"（subliminal priming）方法：先用来自50个教师的汇总数字数据进行微调，每个教师被提示偏好不同的条目（其中没有一个正是目标特征），然后再用偏好目标特征的教师数据进行微调。在Llama-3.1-8B和Qwen2.5-7B上，使用偏好动物的教师进行启动可将迁移所需的唯一数据行数量减少约10倍，而使用偏好无关类别中通用名词的教师进行启动则减少约3倍，但使用无偏教师进行启动反而会提高阈值。单个经过启动的模型能够降低多种目标特征的阈值，这表明大部分数据成本在特征之间是共享的，且教师模型中只要存在某种通用偏好即可。在激活空间中，所有有偏教师的偏移向量都与一个共享的偏好方向对齐；启动过程缓慢地构建出沿该方向的分量，随后的特征安装阶段则迅速将其放大，这表明模型对阈下迁移的易感程度取决于其微调历史，而不仅仅取决于与特定特征相关的阈下数据。

---

## 121. Meta-Learning Adaptations for Pretrained Language Models

**arXiv ID:** 2612.23287 | [PDF](https://arxiv.org/pdf/2612.23287v1)

**作者:** Mohammed Mazin `[一作]`, Mishal Muneer `[通讯]`

**关键词:** `Machine Learning` `Classification` `Meta Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究语言模型能否仅通过一次示例学习完成分类任务，并在不再回看这些示例的情况下对新样本进行分类。作者训练了一个"经验更新器"（Experience Updater）——一个拥有790万参数的网络，用于预测每个示例应如何修改冻结语言模型的某一单层，并采用岭回归将这些逐样本的预测整合为单一的层更新。在每项任务使用32个示例的情况下，更新后的模型在53个公开任务上取得74.9%的准确率，相比提示方法提升4.7个百分点，95%置信区间为0.8至8.7个百分点。在来自同一层的特征上训练线性分类器可获得77.8%的准确率，但其对标签噪声（标签损坏）更为敏感，表明两种方法具有不同的鲁棒性特征。在一个私有的支出分类任务上，默认更新强度在两个时间段内实际上都降低了准确率，凸显出在未进行任务特定校准的情况下对所有任务统一施加单一更新强度的风险。

---

## 122. SlicerCR: Open-Source Continuum Robot Visualization and Control Architecture in 3D Slicer

**arXiv ID:** 2612.23281 | [PDF](https://arxiv.org/pdf/2612.23281v1)

**作者:** Letian Ai `[一作]` (Georgia Institute of Technology), Yue Chen `[通讯]` (Georgia Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Biomedical Data`

连续体机器人因其细长、柔顺且灵巧的结构特性，在微创手术中展现出良好前景，但目前尚无框架能够将其可视化、控制与图像引导无缝集成。为填补这一空白，作者提出了SlicerCR——一个基于3D Slicer构建的开源架构，该架构扩展了传统的统一机器人描述格式（URDF）概念，用于连续体机器人的实时可视化，并通过TCP/IP、UDP和串行协议支持专用的机器人控制与传感器反馈集成通信。机器人形状可在3D Slicer场景中以37至92赫兹的实时频率进行计算与更新。该框架面向应用的功能通过三个典型案例进行了验证：连续体机器人辅助的三维重建、导管训练模拟器以及机器人导管导航框架。作者将SlicerCR定位为开发图像引导连续体机器人应用的统一、模块化、跨平台基础架构，认为其对可视化与控制的无缝集成具有强大潜力，可加速该领域的开发进程并推动快速转化研究。

---

## 123. Tractable Fragments of Topological Temporal Sequences of Constant-Size Moving Regions

**arXiv ID:** 2612.23274 | [PDF](https://arxiv.org/pdf/2612.23274v1)

**作者:** Quentin Cohen-Solal `[一作]` `[通讯]` (Université Paris Dauphine--PSL), Quentin Cohen-Solal (Université Paris Dauphine--PSL)

**关键词:** `Artificial Intelligence` `Sequential`

本文研究了关于恒定大小移动区域的拓扑信息的定性时间序列，其工作框架为多代数框架，该类序列即在此框架下定义。作者首先识别出在多代数框架中简化可行性定理应用的性质。随后，他们聚焦于描述恒定大小区域在连续时间点上演化的拓扑时间序列这一具体情境。主要研究发现是，与可变大小区域的情形不同，存在包含所有基本关系的大型代数可行片段。

---

## 124. Output Error Control Using r-Adaptation

**arXiv ID:** 2612.23268 | [PDF](https://arxiv.org/pdf/2612.23268v1)

**作者:** Kaihua Ding `[一作]` (University of Michigan), Krzysztof J. Fidkowski `[通讯]` (University of Michigan)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Ordinary Differential Equation` `Mesh` `Physics Related`

本文针对间断伽辽金有限元方法提出了一种基于输出的自适应误差控制策略，其利用非定常r-自适应（网格运动）而非传统的h-加密或p-加密。该方法借助离散非定常伴随问题来计算所关注标量输出的误差估计，并将该估计局部化到时空单元上以构造误差指示器，从而识别出需要加密以降低输出误差的时空区域。该方法并非通过单元细分或多项式提升来增加自由度，而是通过移动网格节点来实现网格自适应，使单元得以膨胀或收缩，同时保持自由度总数不变。网格运动在任意拉格朗日-欧拉框架内，通过解析的收缩/扩张函数以及由弹簧类比驱动的节点插值运动来实现。作者通过算例表明，这种r-自适应网格运动能够有效降低标量对流-扩散问题的输出误差。

---

## 125. SCoRe: Defending LLM Pre-Training Against Data Poisoning With Source-Conditioned Recovery

**arXiv ID:** 2612.23293 | [PDF](https://arxiv.org/pdf/2612.23293v1)

**作者:** Shenyang Huang `[一作]` (LawZero), Joumana Ghosn `[通讯]` (LawZero)

**关键词:** `Machine Learning` `Safty and Privacy` `Adversarial Attack` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

大型语言模型通常在大规模第三方数据上进行预训练，而这类数据的筛选既困难又昂贵，这为恶意行为者投毒训练数据并影响模型行为提供了可乘之机，且投毒所诱发的行为往往能在后续的对齐阶段中存活下来。现有防御方法要么在训练前检测并过滤可疑数据，要么通过专门的训练阶段修复受损模型，而本工作则研究如何将抗投毒的鲁棒性直接嵌入预训练过程之中，提出了一种名为SCoRe（源条件恢复）的方法。SCoRe为预训练文档标注来源质量标签，并加入少量良性的问答样例，其中由一个专门的恢复标记置于正确答案之前；在预训练过程中，来源标签用于指示哪些语料是高质量且不太可能被污染的，而恢复样例则教会模型期望的行为；在推理阶段，通过条件化高质量来源标签并提供恢复标记，即可引导模型减轻投毒影响，即便投毒触发器存在亦然。SCoRe与投毒方式无关，无需了解具体的投毒机制，仅需一小部分被识别出的可信数据。作者在从零开始训练的OLMo-2模型（1.9亿、10亿和70亿参数）上，针对两类基于触发器的投毒攻击——拒绝服务（DoS）攻击和语言切换攻击——对SCoRe进行了评估，结果表明在所有模型规模下，与无防御情形相比，SCoRe对两类攻击均表现出投毒缓解效果，提升了答案的F1分数。

---

## 126. Optimal Parenting is Hard

**arXiv ID:** 2612.23182 | [PDF](https://arxiv.org/pdf/2612.23182v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Complexity` `Optimization`

本文提出了一种在数学上严谨的辩护，用以论证"精疲力竭的父母"的正当性，其方法是将日常家庭育儿任务建模为形式化决策问题。作者通过从经典NP完全问题——具体而言是0-1整数线性规划、最大独立集以及MAX-3-SAT——向简化的道德发展模型、相互矛盾的行为训练方案以及发展里程碑模型进行多项式时间归约，证明了追求"最优育儿"（Optimal Parenting, OP）在根本上是不可解的，并由此确立OP严格属于NP难问题。因此，要找到一个完美且无冲突的育儿策略需要非确定性多项式时间，这远远超出了任何生物学意义上的父母的信息处理能力。作者主张，其研究结果在数学上免除了照护者的家庭内疚感，并从形式上验证了约束松弛——即通俗意义上的"降低期望"或"尽力而为"——是在计算上充满敌意的环境中得以生存的必要且最优的启发式策略。

---

## 127. A Benchmark for Long-Horizon Reasoning with Dispute Resolution

**arXiv ID:** 2612.23283 | [PDF](https://arxiv.org/pdf/2612.23283v1)

**作者:** Chu Fei Luo `[一作]` (Queen's University), Xiaodan Zhu `[通讯]` (Queen's University)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文针对大语言模型在法律推理任务上的评估难题，提出了新的数据集，用于评估基于真实纠纷及其裁决结果的开放式、长程法律研究能力。该数据集以专家撰写的标注为种子，并通过法律上等价但语义上不同的变体进行合成扩充；作者据此提出十项由专家启发的标准来刻画高质量法律答案，涵盖事实准确性、法律相关性、推理质量、引证支撑以及实用性等维度。测试数据集还通过对单个事实进行受控消融进一步扩展，从而实现对模型鲁棒性及对案件特定证据敏感性的细粒度分析。借助该基准，作者评估了多个环境下前沿大语言模型的表现，为其在复杂法律研究场景中的优势与不足提供了比较性洞见。

---

## 128. Evidence-Bound Is Not Evidence-Sufficient: Quote-Gated Findings and In-Code Scope Enforcement in an LLM Security-Testing Agent

**arXiv ID:** 2612.23195 | [PDF](https://arxiv.org/pdf/2612.23195v1)

**作者:** Juhani Merilehto `[一作]` `[通讯]` (Oulu University of Applied Sciences), Juhani Merilehto (Oulu University of Applied Sciences)

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

基于大语言模型的智能体在对真实运行系统执行安全工具测试时，通常依赖提示层面的约束，即信任模型能够自行遵守测试范围并仅报告其实际观察到的内容。本文评估了一种相反的设计思路，即ARTEX Lite——一个以代码方式同时强制执行上述两项属性的开源智能体：所有连接均须通过默认拒绝的范围网关，且只有当某项发现所引用的每段原文均逐字出现在已存储的响应中时，该发现才会被接受。在使用两个GLM模型针对OWASP Juice Shop、存在漏洞的VAmPI API以及经过加固的VAmPI对照目标进行的29次运行（共2920万个token）中，全部230项被接受的发现均由人工依据其存储证据进行了裁定。引用校验网关按设计正常工作，在269次报告尝试中拒绝了14次包含捏造或记忆错误引用的尝试，其中12次智能体随后重新给出了正确引用；在正式测试模式下，全部26个改变状态的请求均事先获得操作员批准，且未触及任何范围外主机。然而，有18项被接受的发现（占7.8%）尽管所引用的每段原文均真实存在，却得不到这些证据的支持——其中16项涉及身份认证或授权问题，且有15项所缺失的关键环节是一个控制性请求（例如，在某个本就不需要令牌的端点上声称"alg=none令牌被接受"）。这两项保障机制共同的薄弱缝隙在于：智能体并未从目标处获取的内容、来自第三方程序的内容，或在浏览器内部生成的内容——在23种出口绕过手段中有7种通过关闭强制代理而触达了范围外的金丝雀标记，而echo、curl -w或页面的blob: fetch均可将选定文本"洗白"以通过引用校验网关，尽管这三条路径随后均被封堵。当对所有230项发现应用严格的差分证据规则时，该规则识别出了18项无证据支持发现中的16项，但同时也会将24项真实发现退回要求补充证据；据此作者得出结论：逐字溯源仅是一个初始层次，"证据绑定"并不等同于"证据充分"。

---

## 129. AGCCD: Agentic Gripper and Controller Co-Design with Causal Failure Tracing

**arXiv ID:** 2612.23116 | [PDF](https://arxiv.org/pdf/2612.23116v1)

**作者:** Uksang Yoo `[一作]` (University of California, Berkeley), Ken Goldberg `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `AI Code Assistant` `Agentic AI` `Large Language Model` `Text` `Multimodality` `Physics Related`

机器人操作性能取决于夹持器设计与控制器的共同作用，然而仅凭任务层面的性能指标难以对二者的改进提供有效指导。AGCCD 是一个智能体（agentic）人工智能框架，可对单执行器平行夹爪的多部件欠驱动机构及其闭环控制代码进行协同设计。给定自然语言任务描述、物体与环境模型以及成功判据，该系统使用一套设计工具链——包含由 28 种参数化机构组成的机构库、可复用 CAD 组件、物理仿真以及机械验证工具；各智能体将相对于夹爪驱动的期望机构运动、受力和接触事件表述为运动程序，进而综合生成机构方案与可执行控制代码，追溯仿真执行中的失败原因，并对机械设计与控制器进行迭代修正。在六项需要机械时序编排、对准、力放大和伸展范围扩展的操作任务上的评估表明，AGCCD 在初步仿真实验中完成了全部六项任务，而标准夹爪手指仅在以太网线缆拔插这一项任务上成功，且 AGCCD 将该任务的吞吐量提升了 446%。由有限元反馈引导的修正使峰值应力中位数降低了 91%。作者还在实体机器人上展示了一个综合生成的机构。

---

## 130. BCG-FM 2: Poly-Window Contrastive Learning for Estimating Biological Age from Ambient Cardiac Health Sensing

**arXiv ID:** 2612.23270 | [PDF](https://arxiv.org/pdf/2612.23270v1)

**作者:** Alex Fedorov `[一作]` (Eight Sleep), David Q. Sun `[通讯]` (Eight Sleep)

**关键词:** `Machine Learning` `Representation Learning` `Contrastive Learning` `Biomedical Data` `Time Series`

本文提出了 BCG-FM 2，它是用于环境式床载心冲击图（BCG）的基础模型的一种扩展，能够从睡眠期间采集的机械信号（包括心跳、呼吸和身体活动）中估计生物学年龄。相较于原始 BCG-FM 的关键改进在于采用了一种多视图对比预训练策略，该策略利用了用户多个夜晚的多个时间窗口，并结合了融入注意力池化的改进编码器以及更新后的优化流程。对于年龄在 18 至 70 岁之间的测试用户，在冻结的 BCG-FM 2 特征上训练线性岭回归探针可实现 3.27 年的用户级平均绝对误差。在拥有至少六晚数据的测试用户中，BCG-FM 2 仅用一至两晚数据即可达到原始 BCG-FM 使用六晚数据时的精度，且随着平均夜晚数增加，其误差进一步下降，总体测试误差降至 2.97 年。这一总体误差介于当前基于可穿戴光电容积脉搏波（PPG）的年龄估计研究所报告的 2.43 至 3.19 年之间，表明尽管 BCG 是一种不同且研究较少的传感模态，BCG-FM 2 仍可与基于 PPG 的方法相媲美。

---

## 131. AlphaCast: A Diffusion-Based Probabilistic Weather Forecasting System

**arXiv ID:** 2612.23267 | [PDF](https://arxiv.org/pdf/2612.23267v1)

**作者:** Gyeonghoon Ko `[一作]` (Korea Advanced Institute of Science and Technology), Juho Lee `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Domain Adaptation` `Super Resolution` `Transformer` `Diffusion model` `Time Series` `Sequential` `Physics Related`

本文提出了AlphaCast——一个基于扩散模型的概率性天气预报系统，由GenCast发展而来，包含两个版本：AlphaCast-v0在PyTorch中采用分块稀疏注意力实现参考预报任务；AlphaCast-v1则提升了处理器容量、扩充了变量集合、联合预测6小时和12小时状态，并调整了微调损失权重。作者将分别训练的各模型的完整预报轨迹汇集起来，把模型内部的随机变率与不同模型预报分布之间的差异结合起来。他们还将AlphaCast-v1适配到业务化的GDAPS-KIM分析场，并引入了一种全球—区域联合架构，通过共享处理器耦合不同网格之间的转换，在全球范围以0.25°分辨率、在东亚区域以0.125°分辨率进行预报。在2019年检验年的24个ERA5初始日期上，v1在83个共有非降水通道和30个共同12小时预报时效上平均而言，集合平均均方根误差相对降低3.0%，连续分级概率评分相对降低3.7%，但这些增益伴随着短时效下更明显的欠离散。采用50个成员的三模型v1汇集可减轻欠离散，并在2019年和2023年改善了四个代表性变量的第5天评分。对KIM的适配降低了因数据不匹配带来的误差，但第5天评分仍高于使用ERA5训练和评估时的水平，这可能反映了KIM微调记录较短；此外，在受检验的精细尺度范围内，区域分支相比由0.25°网格重构的同类预报降低了风和温度的误差。

---

## 132. HIVE-FL: Interactive System-Level Design-Space Exploration for Federated Vision on Heterogeneous Edge Cluster

**arXiv ID:** 2612.23255 | [PDF](https://arxiv.org/pdf/2612.23255v1)

**作者:** Lydia D. Obeng `[一作]` (University of Arizona), Jyotikrishna Dass `[通讯]` (University of Arizona)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Federated Learning` `Computational Efficiency` `Optimization` `Hyperparameter Search` `Image` `Benchmark`

在异构边缘集群上部署面向视觉任务的联邦学习，需要在精度、延迟、能耗与客户端公平性之间取得平衡，然而现有基准仅提供静态测量结果，而交互式工具又忽略了设备成本因素。作者在一个由4块AGX Orin和4块Orin Nano组成的8板Jetson集群上对234次运行进行了性能剖析，发现能够达到相同精度的配置在单位目标能耗上可相差5倍，最差客户端精度上可相差10个百分点以上。为解决这一问题，他们提出了HIVE-FL——一个交互式设计空间探索框架，可在用户定义的精度、延迟、能耗和公平性约束下选择算法、模型和批大小。在一个留出随机种子上，HIVE-FL的选择在全部448个可行查询中均满足所有约束，而单一随机种子的选择有9%的查询失败，以精度优先的选择同样有9%失败；此外，在Fed-ISIC2019数据集上，与HIVE-FL的选择相比，精度优先方法需要1.6倍的能耗和2.2倍的时间。

---

## 133. SoloSpec: Turning Any LLM into Its Own Diffusion Drafter

**arXiv ID:** 2612.23239 | [PDF](https://arxiv.org/pdf/2612.23239v1)

**作者:** Pavlo Molchanov `[一作]` (NVIDIA), Jan Kautz `[通讯]` (NVIDIA)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Diffusion model` `Text`

SoloSpec 解决了投机解码（speculative decoding）问题，它使一个冻结的自回归（AR）模型能够充当自身的投机草稿生成器，从而无需额外的独立草稿模型。该方法仅在模型的注意力层上训练一个轻量级 LoRA：当 LoRA 处于激活状态时，模型在单次前向传播中以双向方式草拟一个块；当 LoRA 被停用后，同样的权重以因果方式对该块进行验证，从而保持输出分布不变。该方法不需要超出验证器已维护内容之外的额外 KV 缓存，且引入的参数量比已发布的外部草稿模型最多减少 19 倍。其主要技术贡献包括：预测传递机制（以验证器在被拒绝词元上的分布作为每个草稿的起始种子）、最大化期望接受长度的训练目标、LiteTree（一种用于在树形验证中对草稿候选进行重打分的学习型头部）、在精确验证下的有损草拟，以及在草拟下一个块的同时验证当前块的单次前向变体。在三种 GPU 上针对七个目标模型（涵盖稠密、MoE、混合、循环和扩散训练架构）的评估表明，SoloSpec 每次验证所接受的词元数量是最快已发布草稿模型的 1.3–2.3 倍；在批大小为 1 时，相比标准 AR 解码实现最高 3.7 倍加速，相比 DFlash 实现 1.5 倍加速。

---

## 134. MinuNet: Efficiency-driven design for volumetric medical image segmentation

**arXiv ID:** 2612.23222 | [PDF](https://arxiv.org/pdf/2612.23222v1)

**作者:** Mehdi Rejali `[一作]` (Amirkabir University of Technology), Fatemeh Shakeri `[通讯]` (Amirkabir University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Neural Architecture Search` `Convolutional Neural Network` `Image` `Biomedical Data` `Computed Tomography` `Magnetic Resonance Imaging` `Benchmark`

本文提出了MinuNet，一种在nnU-Net衍生框架内构建的深度可分离卷积神经网络，其配备了一个规划器，可联合选择目标体素间距与主干步幅，从而降低体积医学图像分割的计算开销。深度可分离模块降低了特征提取成本，而各向异性感知的规划策略则允许使用带步幅的主干来减轻编码器的空间计算负担。在KiTS 2023上完成开发后，作者在四个基准数据集上比较了宽度扩展、更精细的空间处理以及动态卷积三种方案：KiTS 2023（肾脏与肿瘤分割）、AMOS 2022（腹部器官分割）、BraTS 2023（成人胶质瘤）和BraTS 2024（术后胶质瘤）。在合成测量中，各数据集上得分最高的MinuNet配置相对于nnU-Net ResEnc M，将每个物理体积的推理成本降低了约71%–78%。平均Dice在KiTS上比已发表的ResEnc M得分高出1.06个百分点，但在AMOS和BraTS 2023上分别低0.50和0.26个百分点；在BraTS 2024上，更精细空间预设按nnU-Net评分标准比本地训练的ResEnc M高出0.53个百分点，而当空白区域被正确给予满分时，更宽预设高出1.40个百分点。增加宽度或采用更精细的空间处理可在全部四个数据集上提升平均Dice，但计算成本因任务而异；动态卷积以适度的执行开销增加了参数容量，但带来的质量提升并不一致；更长的训练会缩小宽度扩展带来的优势。作者据此得出结论：这些结果表明，在实测推理成本大幅降低的情况下，分割质量得到提升或接近基线水平，并支持对架构、空间处理和训练预算进行联合选择。

---

## 135. RoboWorld4D: A Coherent 4D World Model Toward Real-Time Scene Forecasting for Robotic Manipulation

**arXiv ID:** 2612.23210 | [PDF](https://arxiv.org/pdf/2612.23210v1)

**作者:** Penglin Li `[一作]` (Technical University of Munich), Benjamin Busam `[通讯]` (Technical University of Munich)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Object Tracking` `Transformer` `World Model` `Optical Flow` `Point Cloud` `Video` `Sequential` `Benchmark`

当前用于机器人操作的预测性世界模型在计算成本与物理保真度之间存在权衡：生成式视频模型与潜空间模型计算开销大且缺乏度量级三维精度，而基于点的方法要么在静态背景上计算稠密光流，要么仅跟踪孤立的查询点，无法捕捉交互场景的连贯运动。为解决这一问题，本文提出RoboWorld4D，一种4D世界模型，通过将场景编码与轨迹解码相分离，在单次前向传播中即可预测任意查询位置的度量级三维场景运动，从而将计算选择性地集中于相互作用的物体。其核心机制刚体运动耦合（Rigid Motion Coupling, RMC）通过估计成对运动亲和性，并借助可微配准将点的预测拉向共享的刚体运动，使模型无需物体掩膜即可捕捉内在的共运动关系。所得到的物理连贯轨迹作为显式的三维目标流，用于引导闭环动作策略。在仿真基准测试中，RoboWorld4D在LIBERO上达到96.1%的成功率，在ManiSkill3上达到87.2%，运行速度比基于扩散Transformer的基线快近20倍。在真实Franka机械臂上，该系统以10 Hz的频率将连贯的三维场景预测转化为实时引导，在成功率和效率上均优于所评估的真实世界基线，其成功率超过扩散Transformer基线的2倍以上。

---

## 136. Tractability of Multi-Scale Mereological Relations

**arXiv ID:** 2612.23278 | [PDF](https://arxiv.org/pdf/2612.23278v1)

**作者:** Quentin Cohen-Solal `[一作]` `[通讯]` (Universite Paris Dauphine--PSL), Quentin Cohen-Solal (Universite Paris Dauphine--PSL)

**关键词:** `Artificial Intelligence` `Optimization`

本文形式化了多尺度部分-整体关系，并研究了基于此类关系的定性约束网络的可满足性判定问题的可处理性。

---

## 137. Numbers Matter: Rethinking Numerical Reasoning for CAD Generation

**arXiv ID:** 2612.23178 | [PDF](https://arxiv.org/pdf/2612.23178v1)

**作者:** Zhenshan Tan `[一作]` (Nanjing University of Information Science and Technology), Cheng Chen `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Multimodality` `Point Cloud`

本文研究了利用多模态大语言模型从图像生成可执行参数化CAD程序这一难题，重点聚焦于长期被忽视的数值参数预测问题。作者指出，现有方法主要关注建模操作的规划，而数值参数——这些连续且空间上相互依赖、共同决定最终三维形状的量——通常仍被当作普通文本词元进行预测，未能刻画其内在结构。为此，本文提出了NumCAD，通过两个关键机制在参数之间以及单个数值内部同时建模数值结构：一是数值结构感知损失，它通过逐位数字的区间距离将数值邻近性和位值信息融入词元级监督；二是数值蓝图，它在规范坐标系中为每个构建步骤建立粗略的空间布局，以引导精确的参数生成。此外，该方法还利用CAD程序的可执行性，设计了一种几何反馈引导的自蒸馏策略，通过几何验证筛选高质量的构建轨迹并将其蒸馏回模型。实验结果表明，尽管仅使用单张图像作为输入，NumCAD在多视图图像和点云两种条件下的表现均优于现有方法。

---

## 138. ClimateWeb: A Multimodal Graph Dataset of Authored and Received Climate Discourse on X

**arXiv ID:** 2612.23115 | [PDF](https://arxiv.org/pdf/2612.23115v1)

**作者:** Ching-Yun Cheng `[一作]` (University of Mannheim), Katharina Prasse `[通讯]` (University of Mannheim)

**关键词:** `Social and Information Networks` `Data-Centric Learning` `Safty and Privacy` `Graph Neural Network` `Image` `Text` `Multimodality` `Graph` `Tabular` `Benchmark`

气候变化亟需基于证据的快速解决方案；在线气候传播虽在引导公众关注气候行动方面发挥着关键作用，但传播者尚缺乏关于信息如何在异质且高度极化的在线网络中扩散的证据。为填补这一空白，作者构建了ClimateWeb——一个大规模多模态知识图谱，捕捉2019至2022年间X平台（原Twitter）上含图像的 climate 话语，包含2,272,218条推文、2,784,446条回复和910,592名用户，并完整保留互动拓扑结构。ClimateWeb的一个突出特点是将用户主动发布的内容与指向其本人的内容加以区分——这种互动关系是开展回音室分析所必需的——同时对帖子补充了情感、情绪、修辞风格、命名实体、主题以及由图像提取的视觉标签等标注，并对用户标注了行动者类型、所属社群与中介（经纪）角色。关键的自动标注结果均与人工标注参考集进行了验证，主题则通过一致性（coherence）指标进行评估。作者通过两个示例性分析展示了该数据集的效用：一是考察用户发布内容与接收内容之间的差异与社群层面网络孤立性的关联；二是构建互动量（engagement）基准测试，其中表格基础模型仅使用0.34%的训练标签即可达到与完整AutoGluon集成模型相当的性能。ClimateWeb以保护隐私的形式公开发布。

---

## 139. Multimodal Foundation Models for Natural Hazard Monitoring and Forecasting: Methods, Benchmarks, and Perspectives

**arXiv ID:** 2612.23292 | [PDF](https://arxiv.org/pdf/2612.23292v1)

**作者:** Qingsong Xu `[一作]` (Technical University of Munich), Xiao Xiang Zhu `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Anomaly Detection` `Representation Learning` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Agentic AI` `Multimodality` `Image` `Time Series` `Review/Survey Paper` `Benchmark`

随着气候变化加剧、人类暴露程度不断扩大，对自然灾害进行有效监测与预测对灾害风险降低日益重要，然而这两项任务在很大程度上作为彼此独立的研究脉络发展——监测侧重于从对地观测数据中提取已观测到的灾害状态，而预测则致力于推演后续的时空演变——这限制了跨灾种、跨建模范式的系统性比较。为解决这一碎片化问题，作者提出了HazardX，一个面向自然灾害监测与预测的多模态基础模型统一框架。HazardX-Monitoring回顾了具有代表性的监测数据集与方法，并将异质的空间、光谱、时间及跨传感器对地观测信息组织在一个统一的多模态表征范式之中；HazardX-Forecasting则回顾了预测数据集与建模方法，建立了一种多模态时空表述形式，将不断演化的灾害状态、动态驱动力与静态环境属性加以整合。HazardX-Bench组件对洪水、滑坡和野火三类灾害的监测与预测能力进行独立评估，在六个监测数据集上评测了20种方法，在四个预测数据集上评测了11种方法。结果表明，不存在始终最优的单一架构或模型规模；性能表现取决于灾害特性、传感配置、时间上下文、预训练领域以及下游适配方式。这些发现促使作者提出HazardX-Agent，作为模块化灾害智能的一种视角，其中多模态基础模型作为可复用组件，服务于一体化的监测、预测与决策支持。HazardX社区已公开发布。

---

## 140. Impact of Measurement-Calibrated Periodic Large Language Model Training Loads on System Frequency and Inter-Area Oscillations

**arXiv ID:** 2612.23294 | [PDF](https://arxiv.org/pdf/2612.23294v1)

**作者:** Muhammad Haseeb Arshad `[一作]` (University of Alberta), Qing Zhao `[通讯]` (University of Alberta)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Large Language Model` `Time Series` `Physics Related`

本研究考察了训练大语言模型的校园负荷（其功率随每个训练步升降波动）对系统频率稳定性和区域间振荡的影响，并与传统电网研究中所假设的约1 Hz合成阶跃波形形成对比。作者依据实测的多节点训练任务推导出负荷曲线，发现其实际上是频率为0.09–0.10 Hz的近似周期性阶跃波形，比通常假设的频率低一个数量级，其基波幅值为平均功率的5.5%–15%，恰好落在一次调频的频段内。在针对三个北美互联电网的单母线模型中，使频率摆动达到调速器死区所需的校园负荷规模，比相同波形在0.5–1 Hz时小4至7倍，对于得克萨斯州规模的系统而言仅为0.4–0.7 GW；作者还给出了一个闭式筛查判据，可由训练节奏、幅值、系统惯量和死区估算该阈值。在带死区调速器和电压相关负荷的西部电网协调委员会（WECC）179节点系统上的仿真表明，频率摆动随"触及率"（即校园功率摆动中传导至发电机组的比例，实测为0.35–0.94）而增大，且区域间功率摆动至少有97%位于0.6 Hz以下。此外，在死区范围内，最低的区域间振荡模式（位于训练节奏三次谐波附近）从0.31 Hz偏移至0.25 Hz，阻尼损失超过一半，表明大语言模型训练负荷的低频周期性特征相较于传统假设构成了独特的稳定性挑战。

---

## 141. Faster or Better? What a Fixed Geometry Input Buys Neural Surrogates

**arXiv ID:** 2612.23272 | [PDF](https://arxiv.org/pdf/2612.23272v1)

**作者:** Cheng Jing `[一作]` (Arizona State University), Sanjay Choudhry `[通讯]` (NVIDIA)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Hyperparameter Search` `Data-Centric Learning` `Mesh` `Review/Survey Paper` `Benchmark` `Physics Related`

本文考察了在训练前提供给神经仿真代理模型的固定几何输入（如法向量、距离和邻域统计量）究竟是否真正提升了模型性能，还是仅仅加快了训练速度。作者指出，在其调研的45项工作中，大多数此类输入都是同一种计算方式的变体，其最简形式即为表面法向量与到壁面距离这一标准输入；而在提出新输入的15项工作中，没有一项在多种训练预算下与采用完整标准输入的基线进行过对比。作者以多尺度法向量场（N*）作为测试案例，将标准输入扩展到多个尺度。在379辆由同一模板变形而来的汽车上，N*带来的收益主要是训练加速：训练初期提升37%，训练日程结束时不足4%，在训练日程加倍或采用更优学习率时不足2%。在手工设计的括号（brackets）算例中仍存在收益（提升15%，而使用相同通道但不含形状信息的对照组则无任何收益），并以13辆训练用车测试了其在括号范围外的表现；在包含多种形状的基准测试中，某一训练日程下几何感知骨干网络的速度误差降低了6%。在翼型算例中，一旦基线采用完整标准输入，收益便消失。作者还量化了训练前基线输入在多大程度上无法确定N*，发现在汽车上该不确定性较低，而在括号算例中较高。由此，作者得出结论：应在完整且充分调优的基线之上、沿训练进程来评判几何输入的价值，而这需要多进行若干次训练运行。

---

## 142. BRUSH: Bottleneck Retrieval Using Stain-level Human-interpretable concepts

**arXiv ID:** 2612.23259 | [PDF](https://arxiv.org/pdf/2612.23259v1)

**作者:** Sebastian Musiał `[一作]` (Faculty of Mathematics and Computer Science, Jagiellonian University), Dawid Rymarczyk `[通讯]` (Faculty of Mathematics and Computer Science, Jagiellonian University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Explainability and Interpretability` `Representation Learning` `Drug Discovery` `Contrastive Learning` `Image` `Multimodality` `Biomedical Data`

从Cell Painting图像中检索分子、以及从分子中检索图像，是将化学与细胞生物学联系起来的标准方法，但现有的检索模型只能给出匹配结果，既无法揭示哪些化学基团驱动了哪些细胞变化，也不允许科学家将检索引导至特定效应。为解决这一问题，作者提出了BRUSH模型，该模型在由可解释概念构成的共享空间中同时表示分子与细胞：每个概念在分子一侧由化学片段表示，在图像一侧由单一荧光通道中的原型细胞表示，从而使每一次检索都能追溯到其底层的片段、概念和具体细胞。科学家可以通过从查询分子中移除某个片段，或从查询孔中排除携带某一特定概念的细胞，来交互式地引导检索，并直接观察排序如何变化。作者报告称，BRUSH仅用黑箱检索模型一小部分参数即取得了更优性能，并在一个具有预设因果关系的合成筛选中成功还原出真实的片段、细胞变化及受影响的细胞。代码与数据集已公开发布。

---

## 143. Few-Shot Design Matters: Understanding the Impact on LLM Performance and Cost - A Case Study on GitHub Issue Classification

**arXiv ID:** 2612.23213 | [PDF](https://arxiv.org/pdf/2612.23213v1)

**作者:** Syrine Khelifi `[一作]` (cole de technologie suprieure), Ahmed E. Hassan `[通讯]` (Queen's University)

**关键词:** `Software Engineering` `Classification` `Computational Efficiency` `Hyperparameter Search` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

大型语言模型正日益被应用于软件工程任务，而少样本提示（通过在上下文中提供示例来引导模型行为）已成为微调的一种有效替代方案，但其效果在很大程度上取决于示例的数量、选取和排列顺序。本文以GitHub问题分类为研究对象——该任务是开源软件开发中问题分诊、功能优先级排序与协作协调的核心环节——系统考察了少样本提示设计的三个维度：示例数量、示例选取与示例排序。评估涵盖五个开源代码仓库和四种开源大语言模型（Gemma、Llama、Mistral和Qwen），同时衡量分类性能与提示词元用量，以评估有效性与推理成本之间的权衡。结果表明，少样本提示对示例的选取和排序高度敏感：性能提升在示例数量超过8至12个后呈现收益递减；不同仓库中采用不同的示例选取方式会导致57%的性能差异；而对相同示例采用不同排序则可产生高达99%的性能差异和高达62%的成本差异。这些发现凸显了系统化、可复现且兼顾成本的少样本提示构建对于提升基于大语言模型的软件工程应用的可靠性与效率具有重要意义。

---

## 144. Towards a Critical Pedagogy for AI Literacy

**arXiv ID:** 2612.23202 | [PDF](https://arxiv.org/pdf/2612.23202v1)

**作者:** James Weichert `[一作]` (University of Washington), Naomi Alterman `[通讯]` (University of Washington)

**关键词:** `Computers and Society`

本文审视了众多本科人工智能素养课程中隐含的一种框架预设，即人工智能的日益普及既是不可避免的，也是值得追求的。作者将这些预设重新定位为可供明确讨论的对象，力图从学生、教育者和终端用户所持的多样观点中学习——这些观点包含对人工智能所宣称之益处的深度怀疑，以及对某些或全部形式人工智能的批判性拒绝。作者主张，这一持怀疑态度的人群构成了人工智能课程的重要受众群体，他们对技术的怀疑态度理应获得能够接纳其立场与价值观的教学方法的回应。本研究通过将批判性教学法与批判性拒绝具体应用于人工智能素养教育情境，深化了既有文献，并提出了具体的课程约束与干预措施，以应对人工智能课堂中常见的智识与修辞盲点。作者提出了这样一个问题：如果一门人工智能素养课程能够赋能并促成学生对人工智能的主动抵抗，它将会是什么样子？由此，作者设想了一种在智识上具有包容性、能够激发参与且对所有学生皆有裨益的教学法，无论学生对人工智能持何种倾向。

---

## 145. Vetting What AI Coding Agents Install: Threats, Requirements and a Reference Implementation

**arXiv ID:** 2612.23238 | [PDF](https://arxiv.org/pdf/2612.23238v1)

**作者:** Mohannad Alhanahnah `[一作]` (Qatar Computing Research Institute), Yazan Boshmaf `[通讯]` (Qatar Computing Research Institute)

**关键词:** `Cryptography and Security` `Safty and Privacy` `AI Code Assistant` `Agentic AI` `Large Language Model` `Text`

AI 编码智能体会自主安装软件包，这一行为在 OWASP 智能体应用十大风险中被归为 ASI04（智能体供应链漏洞）风险，近期研究表明，此类智能体会安装恶意软件包和已知存在漏洞的软件包，并会臆造出可被攻击者抢注的软件包名称。面向使用自然语言交互协议（NLIP）的智能体的 ECMA-434 安全标准中，没有任何条目规定在智能体安装软件包之前应检查什么。为填补这一空白，作者提出了新条目 7.3.4“第三方组件审查”，列举了编码智能体安装行为的四类威胁，并推导出用于审查这些威胁的控制措施的七条测试断言。所提出的控制措施包含两部分：一个在不使用语言模型的情况下依据策略对每次安装作出“允许”“警告”或“阻止”决定的守卫（guard），以及一个位于智能体工具边界处、在每次安装前查询该守卫的适配器。作者将其实现为 nlip-depsguard——一个面向 NLIP 上 PyPI 的参考实现，其中守卫针对软件源（registry）以及公开的漏洞公告和恶意软件记录审查整个依赖树，适配器则为 Claude Code 提供了一个钩子、为 LangChain 智能体提供了一个装饰器。在 630 次运行中，使用两个模型完成 21 项任务（其中 9 项会导向有风险的软件包安装）的评估结果显示，守卫阻止了模型发出的每一次有风险的安装命令，召回率达到 100%，相比之下，使用 claude-haiku-5-5 的 Claude Code 自动模式召回率仅为 12.5%，使用 claude-opus-5-5 时仅为 9.1%。在启用守卫的 252 次运行中，有 14 次为误报，精确率为 78.5%，检查未缓存软件包的中位耗时为 1.25 至 1.42 秒。

---

## 146. Resonating with Machinelike Bodies: The Human-Robot Experience (HRX) Theatre Methodology for Embodied, More-than-Human Prototyping

**arXiv ID:** 2612.23233 | [PDF](https://arxiv.org/pdf/2612.23233v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Robotic Intelligence`

本文对社交机器人领域的主流路径提出质疑——该路径主要将机器人设计为在外观和行为上模仿人类——并指出这种代价高昂的"捷径"既再生产了社会规范与刻板印象，也限制了机器人所能成为的样子以及人类与其所能建立的关系。作者提出一种反向路径：机器人的关系性与社会能力通过差异化的身体之间的相遇而被展演出来，机器之"他异性"被视为关系生成的资源。他们的"共同设计"（design-with）路径更看重关系性的运动动态而非外观或类人行为，从而从机器人自身的形态学与物质—关系可供性中开启其独特的社会潜能。其中的核心是"人—机体验"（HRX）框架下的跨身体视角采择（transcorporeal perspective-taking），它把设计者置于相遇的中心，使其以身体去体悟非类人的具身形态；以及"展演性身体映射"（PBM），作者为此发布了一个带标注的动作捕捉数据集，由舞蹈专家身着类似待成形的机器人的服装进行运动，以发展其富有表现力的关系性运动语汇，并反过来塑造机器人的机械设计。HRX剧场方法论将这些工具与技能分享给研究者与利益相关者，使参与者能够与机器般的可穿戴物调适、随之运动并产生共鸣，从而在设计任务书将其固定之前发现其关系性运动能力与社会角色。在面向34名参与者的五场工作坊中（其中32人没有正规舞蹈训练经历），有31人最终与许多初次接触时显得陌生的物件成为伙伴，并以之身体性地体现和共同设计出多样的人—机关系。这表明该框架、方法论与数据集为人机交互研究提供了一种从相遇本身出发进行设计的途径，让机器人及其关系潜能随关系的展开而逐渐成形。

---

## 147. Human, Meta-Human, Humanoid: One Small Step Toward Scaling Whole-Body Dexterous Humanoid Data from Third-Person Videos

**arXiv ID:** 2612.23185 | [PDF](https://arxiv.org/pdf/2612.23185v1)

**作者:** Weijie Shen `[一作]` (Shanghai Jiao Tong University), Yao Mu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Pose Estimation` `Robotic Intelligence` `Optimization` `Data-Centric Learning` `Agentic AI` `World Model` `Video` `Multimodality`

本文研究了如何将日常场景中第三人称单目视频观察到的人体全身操作行为转化为物理上可执行的人形机器人演示。作者提出了一个三阶段框架：智能体引导的4D重建（A4R），该阶段利用多模态智能体识别出的接触区间来拟合人体与物体的运动，并借助稳定抓持阶段中共享的物体相对手腕位姿来约束模糊或被遮挡的帧；接触引导的全身重定向（CWBR），该阶段将接触区域映射为机器人手腕目标，并对姿态与足部放置进行优化以实现平衡与避障；可微世界模型控制（DWMC），该阶段通过对预测的物体运动与接触过程进行求导，训练带负载跟踪的残差策略。在18段InterCap视频片段上，A4R的宏平均接触F1值达到0.941，而CARI4D-Wild为0.690。在六项任务中，125段视频里有85段产生了可用的全身参考数据，并在10880次随机化MuJoCo试验中，跟踪成功率为76.7%，且过程中无需中途重置物体。

---

## 148. Aligning Human and Machine Skills for Continual Learning

**arXiv ID:** 2612.23431 | [PDF](https://arxiv.org/pdf/2612.23431v1)

**作者:** Qishuo Yin `[一作]`, Sanjeev Arora `[通讯]`

**关键词:** `Machine Learning` `Explainability and Interpretability` `Computational Efficiency` `Meta Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了模型在生成解答时的损失梯度能否揭示模型所使用的、由人类定义的技能，并能否在持续学习中帮助保留这些技能，从而弥合人类基于技能的描述与语言模型所使用的高维参数更新之间的鸿沟。作者提出了梯度技能分解（Gradient Skill Decomposition, GSD）框架，该框架在固定检查点处逐层压缩每个样本的梯度，将所得因子与技能标注进行对齐，并把学到的技能方向映射回用于微调的参数。在留出的数学解答上，预测技能集合与标注技能集合的平均杰卡德重叠率在 SmolLM3-3B、Qwen3.5-2B 和 MiniCPM5-1B 上分别为 64.2% 至 87.1%，而面向代码的技能词表在 MiniCPM5-1B 上达到了 92.3% 的平均重叠率。在持续学习过程中，GSD 沿所选技能方向约束微调更新；在不使用经验回放的情况下，它在全部 18 个独立的模型—任务设置中均较标准 LoRA 提升了数学保持能力，同时在新任务上的性能大致相当；在 MiniCPM5-1B 上连续完成六个任务后，固定的数学技能基在两种任务顺序下分别使最终数学准确率较标准 LoRA 提升 12.5 和 18.0 个百分点，而面向代码的技能基在两种顺序下也都提升了最终的代码准确率。所构造的基可与标准 LoRA 使用相同数量的适配词元复用，仅带来训练时间和峰值显存的小幅增加；两个领域的针对性实验均表明，保护某个具名的技能方向能够将保持收益集中到使用了该技能的问题上。

---

## 149. Distributional Safety for Autonomous Driving via Neural Control Barrier Functions

**arXiv ID:** 2612.23407 | [PDF](https://arxiv.org/pdf/2612.23407v1)

**作者:** Gilbert Bahati `[一作]` (General Motors), Eric M. Wolff `[通讯]` (General Motors)

**关键词:** `Robotics` `Autonomous Driving` `Optimization`

本文提出了一种实用的方法，用于在保持模仿学习（IL）策略自然驾驶行为的同时对其施加安全约束，从而显著提升其安全性。该方法采用由学习得到的控制屏障函数（CBF）所导出的安全滤波器，仅在必要时介入以避免不良后果，从而将对被滤波IL策略的干扰降至最低。针对自动驾驶领域固有的不确定性，本文对现有的神经CBF技术进行了改进，通过分布分位数回归来训练CBF，从而得到一个可在介入频率与风险规避之间进行调节、以实现期望平衡的滤波器。在Waymo开放仿真智能体挑战赛上的评估结果表明，该方法在提升安全性的同时保持了行为的真实性，达到了当前最优水平。

---

## 150. Mind the Gap: A Diagnostic Study of Hybrid ICD Coding

**arXiv ID:** 2612.23415 | [PDF](https://arxiv.org/pdf/2612.23415v1)

**作者:** Zhisheng Sa `[一作]` (Centre for Big Data Research in Health, University of New South Wales), Oscar Perez-Concha `[通讯]` (Centre for Big Data Research in Health, University of New South Wales)

**关键词:** `Computation and Language` `Classification` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Electronic Health Records` `Benchmark`

本研究探讨将监督式判别分类器与大语言模型（LLM）检索相结合的混合系统，能否化解常见ICD编码上的精确率与罕见或未见编码覆盖率之间的权衡。作者构建了一个两阶段混合流水线并将其用作诊断工具，在MIMIC-III和MIMIC-IV上开展基于理想（oracle）的消融实验，以定位流水线在何处、因何失效。研究发现，LLM波段（band）验证器是主要瓶颈：在所测试的全部提示词变体中，被接受的波段编码精确率在MIMIC-III上始终维持在0.22–0.25，基本等同于0.19的基线接受率，这意味着提示词只是在误接受与误拒绝之间转移平衡，并未改善二者的可分性。无论是十种提示词变体，还是规模大六倍的验证器，都无法解决这一局限，而检索端的升级所针对的则是完全不同的失效模式。该混合系统以牺牲微平均F1换取长尾编码的召回，代价是每正确恢复一个编码约需引入五个错误编码；而对于分类器训练集之外的分布外编码，其F1远未达到可部署水平，在MIMIC-III和MIMIC-IV上分别仅为0.085和0.049的微平均F1。总体而言，结果支持采用"判别优先"的部署策略：对常见编码使用按类别设定的阈值，对长尾特定组件实施针对性修复，并保留人工编码员在环。

---

## 151. Forecasting AI Adoption Across U.S. States

**arXiv ID:** 2612.23309 | [PDF](https://arxiv.org/pdf/2612.23309v1)

**作者:** Khandker Sadia Rahman `[一作]` `[通讯]` (Rockefeller Institute of Government), Khandker Sadia Rahman (Rockefeller Institute of Government)

**关键词:** `Artificial Intelligence` `Classification` `Tabular` `Time Series`

随着人工智能应用在各行业不断扩展，理解其发生的位置与方式已成为重要的研究与政策议题，但人工智能采纳的预测研究仍相对不足，部分原因在于及时且具备地理细节的数据有限。本文利用美国人口普查局近期开始追踪企业人工智能使用情况的"商业趋势与展望调查"（BTOS），将州级人工智能采纳问题构建为时间序列预测问题，并提出了首批基于模型预测美国各州人工智能采纳水平的方案之一。作者引入了图衍生特征，以捕捉超越单一州自身历史趋势的跨州采纳模式，评估了来自全国采纳趋势、地理相邻州以及劳动力构成相似州的滞后特征。实验表明，这些跨州采纳特征相较于仅依赖某州历史采纳值的模型能够提升预测性能，而综合全国、地理和劳动力构成三类跨州特征可获得最佳整体表现，不过州级结果显示其收益存在地理差异。本研究为人工智能采纳预测提供了基线模型，并揭示了跨州采纳因素如何塑造美国各州的人工智能采纳动态。

---

## 152. Approximate Orthogonal Vectors and Diameter via Regularity Lemma

**arXiv ID:** 2612.23332 | [PDF](https://arxiv.org/pdf/2612.23332v1)

**作者:** Alexandr Andoni `[一作]` (Columbia University), Stepan Zharkov `[通讯]` (Columbia University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

本文针对汉明空间上的近似正交向量（OV）问题与直径问题提出了新的算法，处理了一个已知的复杂度相变现象：当近似因子 c=2 时，简单算法可在 Õ(nd) 时间内运行，而对任意 c=2−δ，此前最好的方法需将这些问题归约到最近邻搜索，运行时间形如 n^{1+Ω(1)}。作者给出的算法对 (2−δ)-近似 OV 问题达到 n^{1+O(δ)} 的运行时间，对 (2−δ)-近似直径问题达到 n^{1+O(√δ)} 的运行时间，并且这些改进还可推广到在线（数据结构）版本的在线 OV 问题与最远邻搜索（FNS）问题。其中对 FNS 的改进被认为是自 Goel、Indyk 与 Varadarajan（2001）的工作以来，汉明空间中近似 FNS 的首个直接进展。该方法分为两个关键步骤：首先，定义一类"异质的"伪随机实例，并证明其中任一问题可由三种简单算法之一求解；其次，给出一个专门的正则性引理，可将任意数据集归约到此类伪随机实例。

---

## 153. NeMo Safe Synthesizer: Multimodal Synthetic Time Series Generation for Sensitive Data

**arXiv ID:** 2612.23422 | [PDF](https://arxiv.org/pdf/2612.23422v1)

**作者:** Sean T. Yang `[一作]` (NVIDIA Corporation), Maarten Van Segbroeck `[通讯]` (NVIDIA Corporation)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Generation` `Safty and Privacy` `Data-Centric Learning` `Text` `Multimodality` `Tabular` `Time Series` `Sequential` `Benchmark`

许多现实世界的序列数据集将结构化事件与自然语言相结合，对工业预测、工作流建模和智能体AI具有重要价值，但其中的敏感内容往往阻碍其复用。为解决这一问题，作者提出了NeMo Safe Synthesizer——一个开源库，可在统一模式下联合生成有序的混合类型记录（包括数值型、分类型和自由文本字段），同时保持实体内部顺序，并支持在客户自管环境中进行训练与生成。由于客户用例涉及机密数据，作者在两个公开数据集上进行评估以提供可复现的证据。在涵盖多个现实领域的时间序列多模态数据集TimeMMD上，Safe Synthesizer在十个领域-区域序列中的九个以及所测试的全部三种预测器上均取得了最优的合成数据效用；混合类型生成在九个序列和所有预测器上都优于仅生成数值的消融设置。在基于动作的对话数据集（ABCD）上，仅在合成对话上训练的模型保留了90.4%的综合下游效用；隐私审计未发现对完整训练对话的逐字重现，模型扫描实验揭示出不同的隐私-效用工作点。有针对性的合成数据增强在全部12个动作状态追踪条件和12个级联对话条件中的11个上提升了下游效用，共同证明了从敏感记录生成有用的混合类型序列数据的可行性，并可在效用、隐私暴露与部署约束之间进行权衡。

---

## 154. Horizon-Adaptive Residual Learning for Multi-Horizon Phycocyanin Forecasting

**arXiv ID:** 2612.23418 | [PDF](https://arxiv.org/pdf/2612.23418v1)

**作者:** Md Abu Taher `[一作]` (Lamar University), Farah Ferdaus `[通讯]` (Lamar University)

**关键词:** `Machine Learning` `Optimization` `Time Series`

藻蓝素荧光可作为蓝藻生物量的连续指示指标，对其开展多预见期预测有助于藻华早期预警与水处理规划，但由于当前状态与未来状态之间的依赖性随预见期延长而减弱，长期预测极具挑战。本研究将多预见期藻蓝素预测重新表述为一个残差估计问题，即每个模型预测未来值相对于最近观测值的偏差，从而内在地保持持续性（persistence）。作者评估了随机森林、XGBoost 和 LightGBM 的直接式与残差式两种变体，提出了预见期条件残差（Horizon Conditioned Residual, HCR）-LightGBM 模型，该模型通过将预见期作为输入特征，在不同预见期之间共享残差结构；并进一步提出预见期自适应残差持续性（Horizon Adaptive Residual Persistence, HARP）集成模型，该模型以在验证数据上优化的非负权重，将持续性预测、季节气候态预测与 HCR-LightGBM 相结合。实验采用美国德克萨斯州休斯顿附近两个 USGS 监测站的 15 分钟间隔记录，涵盖从 12 小时到 10 天的六个预测预见期。相对于表现最优的直接式模型，残差式与混合方法在 A 站将均方根误差平均降低 19.57%，在 B 站降低 27.03%，并且在直接式模型常出现负决定系数的较长预见期上仍保持正的 R² 值。不过作者指出，最优预测方法仍取决于具体站点与预见期，表明没有一种方法能在所有条件下均占优。

---

## 155. Non-Deterministic Planning with Axioms

**arXiv ID:** 2612.23362 | [PDF](https://arxiv.org/pdf/2612.23362v1)

**作者:** Connor Little `[一作]` (Queen's University), Christian Muise `[通讯]` (Queen's University)

**关键词:** `Artificial Intelligence` `Optimization` `Benchmark`

本文研究了自动规划中同时涉及非确定性与导出变量（公理）的问题所面临的挑战——这两种扩展是分别为处理更复杂、更具表达能力的规划问题而独立发展起来的。作者提出了一种新的规划器 \sys，能够同时处理非确定性与公理。为对其进行评估，作者引入了一套由组合博弈以及基于现有基准的改造所构成的七个新基准，并将 \sys 与能够处理相同形式化的其他规划器 Paladinus 和 MyND 进行比较。作者报告称，\sys 在大多数领域中都优于其他规划器，但也存在 \sys 失效的显著例外情形。此外，作者还通过证明不含公理的等价领域在整体上性能要差得多（仅在使用公理作一对一替换的少数情形下例外），说明了研究这些问题类别的必要性。

---

## 156. Understanding LLM Failures in Cyberbullying Detection and Participant-Role Classification

**arXiv ID:** 2612.23378 | [PDF](https://arxiv.org/pdf/2612.23378v1)

**作者:** Layla Payton `[一作]` (Loyola University Chicago), TaiNing Wang `[通讯]` (Loyola University Chicago)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本研究评估了大型语言模型（LLMs）在网络欺凌分析中的可靠性，具体针对Instagram对话中识别有害互动以及在多角色分类框架下对参与者角色进行分类这两项任务。作者采用了一种以问责为导向的评估框架，将定量不一致性分析、定性失败分析、模型自报确定性以及提示干预相结合，以人类标注为基准来衡量模型性能。该分析将反复出现的错误归纳为四种不同机制：语用与社会意义理解失败、表层语言解读失败、对话与角色推理失败，以及情境决策错误。研究结果表明，仅凭有毒或负面语言无法可靠地判定互动角色，尤其是在区分欺凌者与激进辩护者或对多方及外部事件进行推理时。此外，模型在分配错误角色时常常表现出高度确定性，这引发了人们对自报置信度可靠性的担忧；同时，提示干预相较于直接提示未能显著提升整体性能。这些结果凸显了在评估LLMs于网络欺凌分析中的问责性时，必须考察互动语境、角色特异性失败、错误传播以及置信度可靠性等问题。

---

## 157. Understanding Pareto Compliant Quality Indicators via Axiomatic Analysis

**arXiv ID:** 2612.23361 | [PDF](https://arxiv.org/pdf/2612.23361v1)

**作者:** Maximilian T. Wittmann `[一作]` (Hasso-Plattner-Institute, University of Potsdam), Niclas Boehmer `[通讯]` (Hasso-Plattner-Institute, University of Potsdam)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

本文针对目前用于多目标算法性能评价与优化的约百种质量指标缺乏结构化认识这一问题展开研究。作者采用公理化方法研究满足三项理想性质的指标：帕累托一致性（若近似集B被集合A支配，则A应获得更高评分）、连续性（近似集的微小变化只会引起指标值的微小变化），以及一项新引入的可加性要求，该要求规定了两个近似集之并应如何被评价，类似于容斥原理。他们证明，一个指标满足全部三项性质当且仅当它可以表示为若干测度之和，其中每个测度作用于被支配区域在由目标函数的某个子集所张成的子空间上的投影。由于超体积（Hypervolume）与积分R2指标——两个最具代表性的质量指标——均满足这些公理，该结果揭示了二者之间存在紧密联系。作者进一步刻画了哪些单点评分函数可以扩展为帕累托一致的可加指标，并利用这一刻画解释了参考点的选择如何影响超体积。

---

## 158. HiMAR: Rethinking CVE-to-CWE Mapping as Multi-Label Hierarchical Retrieval

**arXiv ID:** 2612.23344 | [PDF](https://arxiv.org/pdf/2612.23344v1)

**作者:** Ainaz Jamshidi `[一作]` (University of Maryland, Baltimore County), Lei Zhang `[通讯]` (University of Maryland, Baltimore County)

**关键词:** `Cryptography and Security` `Retrieval` `Classification` `Representation Learning` `Safty and Privacy` `Transformer` `Contrastive Learning` `Large Language Model` `Text`

从CVE标识符到CWE弱点类别的精确映射对于漏洞分诊、修复和安全自动化具有重要意义，但现有方法将该任务视为固定标签分类或直接文本相似度匹配，无法充分应对漏洞具有多个有效CWE标签、标签体系不断演化以及弱点类别之间存在层级重叠等问题。作者指出，传统的对比训练会引入假负例监督：当一个CVE与某个有效CWE配对时，同一批次中来自其他样本的该CVE的另一个有效CWE可能被当作负样本候选。为解决这一问题，作者提出了HiMAR——一种多标签感知的孪生检索框架，它将CVE与CWE描述映射到共享表示空间，防止已标注的有效标签成为批内负样本，并利用挖掘出的负样本对编码器进行优化。作者比较了近邻非精确匹配、层级感知和半困难负样本选择等策略，并采用精确与层级感知的排序指标对预测结果进行评估。在五个随机种子下，HiMAR在324类细粒度设置和92类高支持度设置中均优于词法检索、稠密检索、交叉编码器和基于大语言模型的基线方法，其中半困难负样本精炼策略整体表现最佳，Recall@10分别达到0.9292和0.9695；在未进行进一步微调的情况下对2026年CVE进行评估时，HiMAR仍保持0.9020和0.9553的Recall@10，表明多标签感知的层级化检索是面向分析人员的CVE到CWE推荐的一种有前景的基础方案。

---

## 159. Count Bytes, Not Vectors: At Equal Storage, Many Low-Bit Vectors Beat Few Full-Precision Ones

**arXiv ID:** 2612.23342 | [PDF](https://arxiv.org/pdf/2612.23342v1)

**作者:** Umut Halil `[一作]` (JPMorgan Chase), Max Riffi-Aslett `[通讯]` (Imperial College London)

**关键词:** `Information Retrieval` `Retrieval` `Compression` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Multimodality` `Benchmark`

晚期交互检索模型（如 ColPali）每页存储约一千个向量，在 bf16 精度下共计 258 KB；由于一页的比特占用量由向量数量、每向量维度数与每维度比特数三者之积决定，压缩器原则上可对这三个因子中的任意一个进行压缩。现有压缩方法大多要么减少向量数量，要么降低每个向量的存储比特数，且仅在该单一维度上进行评估。本工作在每页字节数相同的条件下对压缩器进行比较，覆盖 256 B 至 16 KB 的预算范围，发现当使用 k-means 将每页的向量合并为质心时，在 4 KB 及以下的各个预算下，以每维度 1–2 比特存储更多质心的效果均优于以 bf16 存储更少质心。在 ViDoRe v1 上、预算为 1 KB 时，64 个 1 比特质心的 nDCG@5 比 4 个 bf16 质心高出 12.6 个点，且该效应在另一种检索器上以及在 ViDoRe v2 和 v3 上同样成立。此外，在所测试的所有压缩方法中——无论是剪枝、合并还是量化——在任意预算下均未能显著超越采用 1 比特质心的 k-means。

---

## 160. Resource-Constrained LLM Inference in Edge Computing Systems with Provable Guarantees

**arXiv ID:** 2612.23325 | [PDF](https://arxiv.org/pdf/2612.23325v1)

**作者:** Shiqiang Wang `[一作]` (University of Exeter), Kevin Chan `[通讯]` (DEVCOM Army Research Laboratory)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文针对资源受限移动边缘计算系统中大语言模型推理资源消耗过高的问题，提出了一种基于缓存的优化方法。其核心机制利用了相似输入提示往往产生相似大模型输出这一观察：缓存具有代表性的输入—输出对，当新输入与已缓存提示高度匹配时，直接返回缓存输出而无需调用大模型，从而在保持准确性的同时降低资源消耗。作者将问题建模为一个随机优化问题，在资源预算约束下最小化新输入与缓存输入之间的嵌入距离，并通过将李雅普诺夫漂移加惩罚框架与资源开销估计及缓存机制新颖结合的方式求解。理论分析给出了约束满足度与解最优性方面的可证明上界，并揭示了二者之间的权衡关系。基于真实数据集和模型的实验表明，在相同资源预算下，所提方法的准确率相比最强的固定速率相似度缓存基线最高可提升约7个百分点（相对提升约23%）。

---

## 161. Guarding Agentic Conversations: Safety based Guard Models and Multi-Label Benchmark for Realtime Agent-to-Agent Traffic

**arXiv ID:** 2612.23324 | [PDF](https://arxiv.org/pdf/2612.23324v1)

**作者:** Ray Joseph `[一作]` (Salesforce AI Research), Chien-Sheng Wu `[通讯]` (Salesforce AI Research)

**关键词:** `Artificial Intelligence` `Classification` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

随着AI智能体日益频繁地跨越组织边界进行协商、委托与交易，传统内容审核之外的新型安全风险随之出现。现有的防护模型通常依据固定的危害分类体系对孤立消息进行判定，忽视了上下文相关的违规行为以及特定租户的定制化策略。为解决这一问题，作者提出了A2X-MultiLabel——一个面向智能体间对话的多标签基准数据集，涵盖隐私、行为完整性与协调失效等类别；同时提出了A2X-Semantic-Guard——一族防护模型，采用分支化架构，可在会话上下文中对每条消息进行评估，并支持可独立编辑的策略。作者报告称，其最优防护模型的微平均F1分数是某托管式通用决策模型的两倍以上，同时在消息级检测率相当的情况下，误报数量减少了二十倍以上。这些发现凸显了面向智能体流量的上下文感知、多标签、策略条件化防护的重要性。

---

## 162. Local locating-domination on the triangular grid and its finite quotients

**arXiv ID:** 2612.23312 | [PDF](https://arxiv.org/pdf/2612.23312v1)

**作者:** Yuta Kawakami `[一作]` `[通讯]` (University of Tsukuba), Yuta Kawakami (University of Tsukuba)

**关键词:** `Discrete Mathematics` `Optimization` `Graph`

本文研究三角网格上的局部定位支配码（locally locating-dominating code），此类编码要求覆盖每一个顶点，并且能够通过其覆盖码字的集合来区分编码之外的相邻顶点。作者确定了三角网格上的最小密度为 21/95，从而闭合了此前由 Herva、Laihonen 和 Lehtilä 建立的已知区间 [2/11, 2/9]。该下界源自一个作用于 70 个位置窗口上的整数不等式，该不等式适用于任意构型，而此不等式的等号成立模式恰好迫使存在两个周期性极小构型（在格等距意义下），其原胞尺寸分别为 95 和 190。借助这一局部刚性，作者确定了在每个 N 顶点环面商（包括斜商）上超出 21N/95 的阶。具体而言，在 m 乘 n 的环面上，超出量恰好为零当且仅当两个长度均能被 95 整除；否则超出量的阶为 n·1(95∤m) + m·1(95∤n)，且该结果对长宽比是一致的。

---

## 163. Fewer Flags, More Silent Failures: Verifier-Guided Repair Shifts Risk onto the Human Reviewer of SLM-Written Clinical Workflows

**arXiv ID:** 2612.23323 | [PDF](https://arxiv.org/pdf/2612.23323v1)

**作者:** Mouhammed Soliman `[一作]` (Saarland University), Maximilian Fischer `[通讯]` (German Cancer Research Center)

**关键词:** `Machine Learning` `Safty and Privacy` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Graph` `Biomedical Data` `Benchmark`

本文研究了在无法将数据发送至云端模型医院的场景下，由本地部署的小型语言模型（SLMs）根据临床医生的自然语言请求起草分析工作流所引发的人机协作问题，重点关注两类错误之间的张力：被拒绝的草稿会消耗工程师的审核时间，而被接受但实际错误的工作流（静默失败）则根本不会进入审核环节。该研究针对Kaapana医学影像平台构建了一个包含60项请求的基准测试，评估了来自四个模型家族的9个SLMs（参数量0.5B至7B，共生成540条工作流），并采用一种以平台算子知识图谱为基础的无参考验证器。结果显示，相较于低成本的合法性检查，基于知识图谱的验证器使静默失败减少了66%（95%置信区间为52%–79%），并将被接受工作流中正确比例的从0.57提升至0.79。然而，当允许两个模型利用验证器给出的解释作为反馈来修复被拒绝的草稿时，审核队列清空得最快（分别从41条降至22条、从14条降至2条），但这一表面的效率提升在很大程度上是虚假的：静默失败从3条增至13条、从9条增至18条，因为修复后的草稿只是满足了验证器而实际上并不正确。不含内容信息的反馈几乎未带来变化，因为模型倾向于原样返回同一份草稿。作者据此得出结论：当验证器同时被用于引导生成器时，它就不再是可供下游人工审核者信赖的信号，这对人在回路的审核系统的设计具有重要启示。

---

## 164. Decomposing Bimanual Manipulation Tasks via Temporal Action Cohesion

**arXiv ID:** 2612.23404 | [PDF](https://arxiv.org/pdf/2612.23404v1)

**作者:** Patrick Dormanns `[一作]` (Karlsruhe Institute of Technology), Tamim Asfour `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Sequential` `Benchmark`

本文研究了机器人示教编程中从人类演示学习时序任务约束这一难题，尤其针对双臂必须精细协调的长时程双臂操作任务。作者将任务分解问题定义为：在多次演示中寻找在时间上具有高度内聚性的动作子集，并提出了两种实现方法——基于图聚类的方法和基于矩阵分解的方法。两种方法均在从两个基准数据集中选取的五项复杂任务上，与基于重要性的基线方法和基于规则的基线方法进行了对比评估。结果表明，两种所提方法均能成功识别出有意义的子任务，这支持了作者的观点：将任务分解为带有学习到的优先约束的子任务，对于高效的双臂操作学习至关重要，因为它避免了需要对任务中每一对动作之间可能存在复杂关系进行建模的需求。

---

## 165. How Programmers Express Emotions About Coding Agents: An Exploratory Analysis of Comments on Critical YouTube Videos

**arXiv ID:** 2612.23300 | [PDF](https://arxiv.org/pdf/2612.23300v1)

**作者:** Ville Heilala `[一作]` (University of Jyväskylä), Raija Hämäläinen `[通讯]` (University of Jyväskylä)

**关键词:** `Human-Computer Interaction` `Classification` `AI Code Assistant` `Transformer` `Agentic AI` `Text`

这项探索性研究通过分析20个批判性讨论智能体编程的YouTube视频上的38,938条评论，考察了程序员如何就编程智能体表达情绪。作者比较了两种采用不同标签体系的基于Transformer的情绪分类器，将其输出聚类为若干情绪画像，并用心理语言学特征对这些画像进行了刻画。研究发现，大多数具有代表性的评论对智能体编程持评价性立场，而非直接表达情绪；在存在情绪色彩的评论中，其核心围绕控制—价值理论中的两种评价：对自身工作的控制感以及编程的价值。分析还表明，智能体编程既可能恢复也可能侵蚀编程的乐趣，这取决于代表性评论者如何定位其价值；其他情绪表达则涉及已经经历的损失以及对软件、社会和评论者自身职业的风险。就教育中的人工智能而言，研究结果提示需要在多种工具和不同内容领域中验证基于文本的情感检测，明确教授学生如何将任务清晰界定并委派给智能体以及如何核验其输出，并设计能够促进学习者推理的智能体。

---

## 166. From expert elicitation to computable scientific context for connected laboratories

**arXiv ID:** 2612.23398 | [PDF](https://arxiv.org/pdf/2612.23398v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Explainability and Interpretability` `Text` `Graph`

本文针对互联实验室中专家启发式对话往往具有临时性、且在文档中保存不完整，致使自动化流程无法判定其输出是否足以支撑预期科学决策这一问题展开研究。作者考察了五个异质的生物分析案例，涵盖方案解读、质谱方法选择、并行工作流视图、科学决策以及自动化失败与恢复，并明确指出这些案例并非实验性重复验证。研究将留存记录规范化为可审阅的断言，保留其来源、适用性、证据角色、复合性与审阅状态，并通过断言台账将专家交流内容与其后续的规范化与建模过程相分离；随后将符合资格、状态合格的断言投射为知识图谱，连接决策、证据需求、工作流、能力、失败、信号与溯源信息，同时不提升其证据地位。这些启发式 elicitation 设计揭示出互补性的情境知识，包括方法理据、条件性选择、证据选择指引以及恢复性知识；其中自动化案例特别表明，仅完成技术实现并不等于具备科学可用性，因为失败、恢复与留存记录可能对不同观察者呈现不同的可见性。作者提出了一个科学转移包与操作效度框架，用以区分预期工作、候选实现、实际执行、审阅与科学解释，二者共同构成了一种初步的信任架构，可在不使表征比其来源更具权威性的前提下，将专家反馈纳入互联实验室；同时作者指出，未来工作应在真实的转移或执行边界上检验该框架。

---

## 167. Anchor Tracking and Prediction with Triplane Channel-to-Spatial Mapping for Dynamic Gaussian Splatting Compression

**arXiv ID:** 2612.23390 | [PDF](https://arxiv.org/pdf/2612.23390v1)

**作者:** Birendra Kathariya `[一作]` (Dolby Laboratories), Gary J. Sullivan `[通讯]` (Dolby Laboratories)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Gaussian Splatting` `Video`

现有基于三平面（triplane）的动态三维高斯泼溅（3DGS）场景压缩方法注重紧凑性，但缺乏捕捉时间运动动态的机制。为解决这一问题，本文在一个名为"基于三平面视频的三维高斯泼溅"（TVGS）的框架内提出了三项贡献：一种锚点运动机制，可根据场景中的时间运动自适应地调整稀疏锚点集合的位置；一种位置预测方案，利用时间冗余来提升锚点的压缩效率；以及一种像素混洗（pixel-shuffle）策略，用于将三平面特征打包为YUV视频格式，从而更好地利用空间与时间相关性以提升二维视频编码性能。在多种动态三维序列上的评估表明，该方法相较于原始的TVGS基线取得了显著的Bjøntegaard Delta（BD）码率节省，同时也优于其他已有方法。

---

## 168. Argonaut: Evidence-Aware Multimodal Scenario Mining for Autonomous Driving

**arXiv ID:** 2612.23374 | [PDF](https://arxiv.org/pdf/2612.23374v1)

**作者:** Zhijie Qiao `[一作]` (University of Michigan), Henry X. Liu `[通讯]` (University of Michigan)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Autonomous Driving` `Object Detection` `Object Tracking` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Multimodality` `Image` `Video` `Text` `Point Cloud` `Benchmark`

本文研究了场景挖掘（scenario mining）这一难题——即从大规模多模态自动驾驶行驶日志中检索出感兴趣的事件——现有方法难以以足够的准确性和效率来识别并评估开放式自然语言查询所需的证据。作者提出了 Argonaut，一个证据感知（evidence-aware）框架：由大语言模型规划器首先识别每个查询所要求的证据类型，并选择合适的检索路径——对于以参与者运动、地图几何等结构化证据定义的查询，采用符号匹配路径，将开放式描述转换为预定义原子函数的逻辑组合并进行确定性求值；而对于需要视觉证据（如目标外观或场景上下文）的查询，则采用视觉推理路径，利用视觉-语言模型在摄像头画面中定位事件，并将观测到的参与者与其三维轨迹相关联。在 CVPR 2026 Argoverse 2 场景挖掘挑战赛中，Argonaut 在日志级检索（80.75 Log Balanced Accuracy）和参与者级跟踪（55.11 HOTA-Track）两项指标上排名第一，在时间戳级定位（75.50 Timestamp Balanced Accuracy）和时序参与者跟踪（37.04 HOTA-Temporal）两项指标上排名第二，在全部四项指标上均显著优于现有的代码生成基线方法。消融实验表明，与仅依赖单一路径相比，证据感知路由能够提升全部四项检索指标，使系统能够以高准确率和低推理开销检索出多样化的驾驶场景。作者认为，Argonaut 是一个实用的框架，可用于为自动驾驶开发与评测构建有针对性的真实世界驾驶事件数据集。

---

## 169. PACE: Resolving the Metadata-Layer Tradeoff in Object-Store-Backed Systems

**arXiv ID:** 2612.23372 | [PDF](https://arxiv.org/pdf/2612.23372v1)

**作者:** Emaan Atique `[一作]` (University of Illinois Urbana-Champaign), Ramnatthan Alagappan `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

在云对象存储中存储数据的现代数据系统通常会维护一个独立的元数据层，该层对成本、运维简便性、延迟和一致性保证有着显著影响，而现有设计往往至少在其中一个维度上做出妥协。作者提出了PACE，该方法将元数据层作为预写日志运行于云服务之上，以实现低成本和运维简便性，同时通过乐观地发布元数据引用（即在其目标数据对象尚未持久化之前便予以发布）来降低延迟。为安全地处理由此产生的悬空引用，PACE引入了稳定且可由读者解析的引用（SREF）机制：在该机制中，读者将悬空引用解析为安全的默认值，而对象存储中新引入的条件写入原语使这种解析结果保持稳定；作者还构建了SREF的一种变体，以确保在组合仲裁式数据平面中的稳定性。作者实现了两个基于PACE的系统——一个流式系统和一个版本控制系统，并验证了该方法在延迟和成本方面的优势。

---

## 170. Distance Preservers of Nearly Conjectured Size

**arXiv ID:** 2612.23379 | [PDF](https://arxiv.org/pdf/2612.23379v1)

**作者:** Naomi Green-Maimon `[一作]` (Weizmann Institute), Merav Parter `[通讯]` (Weizmann Institute)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文研究无权无向图中的距离保持问题，其目标是寻找一个稀疏子图，为给定的一组需求点对精确保留距离。Coppersmith 和 Elkin（SODA 2005）证明，在带权无向图中，当需求点对数 p = O(√n) 时 O(n) 条边即已足够；Bodwin 和 Vassilevska Williams（SODA 2016）猜想，在无权无向图中 O(n + (np)^(2/3)) 条边总是足够的，但仅在 p = Ω(n) 的情形下证明了该猜想。作者证明，无权无向图的任意极小包含式距离保持器（inclusion-minimal distance preserver）至多含 O(n + (np log n)^(2/3)) 条边，从而在一个次对数因子的范围内确立了该猜想。证明采用了一种新颖的计数论证，将距离保持器划分为对数直径的簇，并分析簇的局部密度与全局最短路结构之间的相互作用，识别出那些当一个需求的源点到其他需求点之间的距离沿着另一需求的某条最短路演化时所产生的例外边对。核心技术贡献在于表明：任意两个需求在所有簇中总共只贡献 O(log² n) 个例外对；同时，一个基于割的论证表明，任何足够稠密、含 N 个顶点和 M 条边的簇都包含 Ω(M³/N²) 个例外对；将这两类界结合起来即得到主要结果。该界对所有 p = n^α（固定 α ∈ (1/2, 1)）的情形都在多项式意义上改进了此前的一切界，其中包括 Chen、Chen、Tan 和 Yang（2026）的最新结果。作为一个应用，作者还改进了成对加性 +4 张生成器的界。

---

## 171. Rollout or Routine? A Frozen V-JEPA Predictor versus Workflow Priors for Surgical Step Anticipation

**arXiv ID:** 2612.23371 | [PDF](https://arxiv.org/pdf/2612.23371v1)

**作者:** Luis Gerardo Rodriguez Garcia `[一作]` (SoftServe Inc.), Daria Hemmerling `[通讯]` (SoftServe Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Robotic Intelligence` `Transformer` `World Model` `Video` `Biomedical Data` `Sequential`

本研究考察通用潜在世界模型（V-JEPA）的冻结预测器是否携带了关于手术进程将如何展开的信息，且该信息超出了编码器本身以及手术自身流程脚本所能提供的内容。作者使用 GraSP 数据集（13 例机器人辅助根治性前列腺切除术，涵盖 21 个步骤），预测在 30 秒、2 分钟、5 分钟和 10 分钟前瞻时点上正在进行的手术步骤。他们采用统一的单一配置，将注意力探针应用于四组冻结特征：V-JEPA 2.1 编码器词元、编码器加预测的未来词元、使用预测器在已观测位置上输出的词元匹配对照，以及 InternVideo2，并与仅使用标签的流程先验（分别使用已识别的当前步骤和真实当前步骤）进行对比，通过跨手术病例的精确配对符号翻转检验进行评估。在主要的折 1 与折 2 对比中，未来预测词元在所有前瞻时点上对宏平均 F1 分数的改变均不足一个百分点，词元匹配对照也呈现类似模式，使该主要对比结果无法得出定论。值得注意的是，没有任何一组冻结视频特征优于已知当前步骤的最佳仅标签先验，后者在 30 秒和 2 分钟前瞻时点上分别至少领先 26 个和 12 个百分点；从 5 分钟起对比结果无法定论。然而，在一项事后分析中，当给定真实当前步骤及其时间信息时，视频特征在 5 分钟和 10 分钟前瞻时点上带来约 7 个百分点的提升并超过该先验，这表明预测器的前瞻性信号可能只有在当前步骤已知时才变得有用。

---

## 172. uTECH-Link: Transferable Road-Link Speed Estimation Across Cities Using Spatial Neighborhood and Temporal Information

**arXiv ID:** 2612.23367 | [PDF](https://arxiv.org/pdf/2612.23367v1)

**作者:** Cafer Avci `[一作]` (Cornell University), H. Oliver Gao `[通讯]` (Cornell University)

**关键词:** `Computational Engineering, Finance, and Science` `Domain Adaptation` `Optimization` `Graph Neural Network` `Recurrent Neural Network` `Graph` `Tabular` `Time Series`

本文针对交通观测数据有限或缺失的城市中全网交通速度剖面估计这一难题，提出了uTECH-Link——一个可迁移的学习框架，该框架融合道路等级属性、空间邻域特征与基于图的学习方法，以预测跨城市的典型逐小时交通速度剖面。作者使用来自20个美国城市的2024年8月速度剖面数据（包含9460万个观测到的路段-小时样本）对该框架进行了评估，采用留一城市交叉验证方式，在两种信息情景下展开实验：一是仅利用静态地图属性进行估计，二是在给定前12个局部剖面值的条件下预测下一小时的端点剖面。在静态情景下，将上下游邻域特征引入梯度提升决策树后，城市平均平均绝对误差和均方根误差分别降低了21.4%和19.5%，且在全部20个城市中均取得一致改善；在树的数量与源城市权重相同的受控对比条件下，均方根误差仍降低14.8%，这表明邻域信息主要提升了速度的绝对量估计精度，而非日内时间变化规律的刻画。在时间预测情景下，残差图注意力网络结合长短期记忆网络在完整端点窗口上取得城市平均均方根误差1.940公里/小时，而持续性预测为1.946公里/小时，探索性的线性校正方法为1.907公里/小时，说明所学时间模型的表现与持续性预测相当，略逊于线性基线。总体而言，研究结果阐明了空间与时间信息在可迁移交通速度建模中的预测价值与局限性，为将数据驱动的交通建模推广至缺乏完善交通监测基础设施的城市奠定了基础。

---

## 173. SurgJev: System One Surgical VQA Model with Intermediate-Layer Ensembling

**arXiv ID:** 2612.23356 | [PDF](https://arxiv.org/pdf/2612.23356v1)

**作者:** Shyam Nandan Rai `[一作]` (University of Bamberg), Christian Ledig `[通讯]` (University of Bamberg)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

面向手术视觉问答的视觉-语言模型在实时手术过程中必须提供低延迟响应和可靠的置信度，而标准的自回归解码会使延迟随答案长度增长，并只产生词元级而非决策级的概率。决策原生模型通过将候选答案写入提示词并在单次前向传播中对其进行打分来解决这一问题，但现有方法仅从单一层读取决策。作者观察到，在EndoVis18数据集上，对于最终层回答错误的问题，至少有一个中间层能够正确回答其中61%的问题，由此启发了SurgJev——一种对骨干网络的中间决策头进行集成的决策原生视觉-语言模型。SurgJev包含SurgJev-Small和SurgJev-Large两个变体，它们通过为每个中间头学习一个权重来组合各头得分，分别仅增加5个和7个参数。在五个基准测试上，SurgJev在平均平衡准确率上比七个经过微调的视觉-语言模型高出4.91至7.06个百分点，并将期望校准误差降低1.50至1.82个百分点。此外，SurgJev-Small的响应速度是最强基线模型LLaVA-Surg的1.8倍，而GPU显存占用仅为其1/8.6。

---

## 174. Seeing Between the Lines: Measuring Visual Similarity from Text Alone

**arXiv ID:** 2612.23330 | [PDF](https://arxiv.org/pdf/2612.23330v1)

**作者:** Dana Levin `[一作]` (Hebrew University of Jerusalem), Dafna Shahaf `[通讯]` (Hebrew University of Jerusalem)

**关键词:** `Artificial Intelligence` `Representation Learning` `Retrieval` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

多模态嵌入模型将图像与其文本描述进行对齐，因此人们自然期望它们也能捕捉文本之间的视觉相似性。作者表明，现有模型在这一能力上往往表现不佳，难以区分视觉上重要的变化与文本上具体但感知上细微的差异。为解决这一问题，作者将这种能力形式化为一项新任务——文本间的视觉相似性，并推出了 VISTA（仅凭文本获得视觉相似性），这是一个大规模对比学习基准，旨在针对常见的失败模式。作者进一步提出了 VISTA-CLIP，该模型在显著提升该任务性能的同时，保留了 CLIP 原有的视觉—语义能力。

---

## 175. Same Issues, Different Fixes: Code Quality in LLM-Generated and Human-Written Patches

**arXiv ID:** 2612.23351 | [PDF](https://arxiv.org/pdf/2612.23351v1)

**作者:** Issam Oukhay `[一作]` (École de technologie supérieure), Eman Abdullah Alomar `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

大型语言模型在软件开发流程中被越来越多地用于生成代码变更，然而对其评估仍主要集中于基于执行的基准测试，即通过测试通过率来衡量成功与否，难以揭示可维护性、复杂度、模块化以及编码规范遵循情况等代码质量维度。本文通过一项配对实证研究，考察大模型生成的补丁在代码质量上是否能与人类编写的修复相媲美：研究选取了 SWE-Bench Pro 中三个 Python 仓库的 704 组补丁配对，每组均由七个不同大模型之一生成的补丁与针对同一真实 GitHub issue 的人工编写补丁构成。作者使用结构化代码度量和编码规范检查对补丁进行比较，发现大模型生成的补丁涉及的文件更少、影响的代码库范围更小，且更依赖新增代码而非修改既有逻辑，同时引入了更高的圈复杂度，不过耦合度与继承关系在两组之间大致相当。此外，大模型生成的补丁包含更多文档注释，但也更频繁地引入未使用的导入和过于宽泛的异常处理。这些结果表明，即使补丁解决了同一问题并通过了相同的测试，它们在复杂度和编码规范遵循方面仍可能存在实质性差异；因此作者主张，代码质量应成为智能体基准测试中的一项首要评估标准，而不应被仅以功能正确性评分的基准测试所忽视。

---

## 176. Scalable Runtime Safety Enforcement for Tool-Using LLM Agents via Learned Safety Games

**arXiv ID:** 2612.23339 | [PDF](https://arxiv.org/pdf/2612.23339v1)

**作者:** Ruiyang Xu `[一作]` (Northeastern University), Ziyao Chen `[通讯]` (University of California, San Diego)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Computational Efficiency` `Optimization` `Reinforcement Learning from Human Feedback` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

工具使用型大语言模型智能体正日益作为有状态软件系统运行，这引发了关于外部动作安全执行的关键可靠性问题，尤其是提示注入攻击可诱使产生有害的工具调用，而基于精确模型检验的运行时防御又会遭遇状态空间爆炸。为解决这一问题，作者提出了一种可扩展的运行时防护（shielding）框架，将工具调用强制约束形式化为一个双人安全博弈，并通过自博弈结合策略/价值引导的蒙特卡洛树搜索来学习干预策略。在AgentDojo上结合真实开放权重LLM智能体的评估中，所学防护将分布内攻击成功率从24.2%降至0.0%，其保护效果与概率监控基线相当，同时在所测试的各个随机种子上比无模型的强化学习方法产生更稳定的结果。在受控的规模扩展实验中，一旦状态空间增长超过六百万个可达状态，精确图分析便会超出预设的60秒时间预算，而所学防护则保持约每次决策230微秒的推理延迟（该数值不含训练及其他部署开销）。作者进一步表明，无需形式化规约的安全策略可泛化至未见过的攻击，并在保护效果与良性任务效用之间存在依领域而定的权衡，这为自主工具使用型软件系统的可扩展运行时监控与强制约束提供了一种切实可行的途径。

---

## 177. Outage Probability of Distributed Multiple-Antenna MAC Networks in Cell-Free Architectures

**arXiv ID:** 2612.23318 | [PDF](https://arxiv.org/pdf/2612.23318v1)

**作者:** Aria Nouri `[一作]` (University of Alberta), Tad Matsumoto `[通讯]` (Japan Advanced Institute of Science and Technology)

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文研究了两跳无蜂窝无线网络中的端到端中断概率，其中两个独立的二进制无记忆信息源被传输至各自的目的终端。第一跳将信息源连接至分布式多天线接入点（AP），被建模为多天线多址接入信道（MA-MAC）网络；第二跳从AP到目的终端则假设为无噪声信道。作者在对数损失失真和相关瑞利衰落条件下刻画了端到端中断概率。随后，通过蒙特卡洛仿真考察了AP分集与天线分集以及空间相关性和用户间信道相关性对端到端中断概率的影响。

---

## 178. Redefining Sequencing Data Representation Enables Efficient Storage and Scalable Computational Omics

**arXiv ID:** 2612.23375 | [PDF](https://arxiv.org/pdf/2612.23375v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Performance` `Compression` `Computational Efficiency` `Representation Learning` `Data-Centric Learning` `Sequential` `Biomedical Data`

基因组测序数据格式（如 FASTQ、SAM 和 BAM）将核苷酸碱基与其质量分数作为彼此独立的字段存储，尽管二者本是不可分割的观测值，这在存储、传输、分析和云成本方面造成了瓶颈。为解决这一问题，作者提出了 FASTR——一种无损表示方法，它通过一种可自适应于各测序平台质量分数取值字母表的紧凑编码，将每个核苷酸与其质量分数耦合为单一数值。FASTR 在未压缩情况下即可将文件大小缩减至多 4.42 倍，且与格式和压缩方式无关，并可与 minimap2 等现有工具集成而不带来任何计算开销。在八种广泛使用的压缩工具和基因组格式上，FASTR 将压缩速度提升至多 10 倍，将完整往返处理时间缩短至多 3.33 倍，同时将云成本降低至多 35%。作者将 FASTR 定位为可扩展计算组学的表示基础。

---

## 179. Ask Twice: Turning a Frozen Quantile Forecaster into a Path Generator

**arXiv ID:** 2612.23306 | [PDF](https://arxiv.org/pdf/2612.23306v1)

**作者:** Vladimir Poludnyakov `[一作]`, Alexey Zaytsev `[通讯]`

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Transformer` `Time Series` `Sequential` `Benchmark`

时间序列基础模型通常将每个未来时间步作为一组分位数分别进行预测，然而许多现实决策依赖于完整的预测路径，例如峰值是否突破某一阈值以及峰值何时出现。现有的免训练方法仅利用历史数据估计的依赖关系来耦合各预测步，忽略了模型自身对即将来到的预测区间的期望。作者提出 AskTwice，一种免训练的适配器，它对冻结的预测器进行两次查询——一次针对原始序列，一次针对其一阶差分序列——其核心洞察在于：若两个相邻时间步各自存在不确定性，但它们的差值不确定，则二者必然同向变动，从而为每一对相邻时间步给出目标相关系数，同时保持预测的边缘分布不变，代价仅为一次额外的前向传播。在 32 个数据源、96 个历史观测点上进行评估，AskTwice 将路径最大值的 CRPS 相比历史 AR(1) copula 降低了 30%，相比使用历史相关系数的同一采样器降低了 15.5%，从而分离出第二次查询的贡献。该方法在五种预测器架构上均改进了预测路径；结合 TimesFM-3 使用时，AskTwice 在 fps-bench 上优于经过训练的生成器 PathFM-300M。

---

## 180. Entity Resolution in Ontology-Based Data Access

**arXiv ID:** 2612.23301 | [PDF](https://arxiv.org/pdf/2612.23301v1)

**作者:** Federico Scafoglieri `[一作]` `[通讯]` (University of Applied Sciences and Arts of Southern Switzerland), Federico Scafoglieri (University of Applied Sciences and Arts of Southern Switzerland)

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Tabular`

本文针对基于本体的数据访问（OBDA）中实体解析的局限性展开研究：标准映射框架要求精确匹配，并将不同的源值视为不同的实体。作者引入了"匹配映射"（matching mappings），允许基于相似性将由源数据构建的两个实体指称为同一个现实世界个体，并采用 Fagin 等人关于 tgd 与 egd 本体的语义，其中被合并的实体构成等价类，冲突的取值被收集为集合以避免不一致。他们证明，一旦存在匹配映射，即使本体为空，合取查询回答也不再可重写为一阶逻辑。其主要正面结果表明：对于不与合并交互的线性 tgd，若合并以无循环方式传播，则查询回答可在一阶逻辑加对称传递闭包下重写，从而在数据复杂度上属于 L，并可在递归 SQL 中于查询时完成实体解析而无需物化合并后的数据。相比之下，合并的循环传播可使查询回答成为 PTime-完全问题，即使只有两条角色函数约束也是如此。作者进一步将匹配映射与本体中的匹配规则进行比较，发现在无循环情形下，仅依赖于源数据的成对规则可被编译为匹配映射，而依赖于其他合并结果的集体规则一般不能；反之，匹配映射能够表达某些本体无法表达的策略，例如仅对不同来源的记录进行匹配。

---

## 181. Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning

**arXiv ID:** 2612.23314 | [PDF](https://arxiv.org/pdf/2612.23314v1)

**作者:** Subramanyam Sahoo `[一作]` (Independent), Vinija Jain `[通讯]` (Meta)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了在语言模型后训练过程中，通过全局范数或内积来聚合梯度信息是否会掩盖实际更新中所蕴含的偏好冲突结构。作者以经过偏好微调的 Qwen3-8B 和 Qwen3-14B 的 LoRA 适配器为起点，分别进行六个阶段的良性网页文本学习或相互冲突的被拒绝响应训练，并在每个阶段将一个不相交的偏好控制梯度与原始更新进行比较。他们提出的方法称为坐标死亡率（Coordinate Mortality），其做法是剔除控制梯度与原始更新符号一致的坐标，从而将更新投影到逐坐标一阶偏好损失贡献非正的锥体上。在七组配对的 Qwen3-8B 随机种子上，坐标死亡率在良性学习条件下将留出集偏好准确率提升了 6.07 个百分点，在冲突条件下提升了 4.22 个百分点，经 Holm 校正后均优于全局投影方法和无约束学习。作者还设计了一种保持方向的范数匹配对照方法，将反事实的坐标死亡率范数匹配到约 1.34×10⁻⁷ 的最大相对误差，结果坐标死亡率在良性与冲突两种情形下分别高出 5.91 和 3.93 个百分点（两种情形的校正后 p 值均为 0.03125），这表明收益来源于坐标层面的分解本身，而不仅仅是更新的幅度。在不同规模和不同训练情形下，有 46.6%–49.2% 的坐标表现出正的局部风险，而 93.6%–95.4% 的相反贡献在全局上相互抵消，这证实了全局几何结构掩盖了大量局部冲突。良性条件下 8B 模型的增益保留了无约束偏移学习的 89.4%，但在冲突条件下，8B 模型的增益主要反映的是对新目标的抵抗而非可塑性，而 14B 模型则保留了无约束冲突可塑性的 81.2%。一个独立标定的 ArmoRM 评估器并未一致地复现似然上的增益，而且尽管似然有所提升，14B 模型在良性条件下的描述性行为对比结果却并不理想，因此作者得出结论：坐标分解提供了被全局几何结构所掩盖的、与特定目标相关的控制信息，但并不构成一种通用的行为对齐保证。

---

## 182. Bag Containment with Hierarchical Queries

**arXiv ID:** 2612.23348 | [PDF](https://arxiv.org/pdf/2612.23348v1)

**作者:** Jesse Comer `[一作]` `[通讯]` (University of Pennsylvania), Jesse Comer (University of Pennsylvania)

**关键词:** `Databases` `Computational Efficiency`

在袋语义下合取查询包含性的可判定性仍是数据库理论中一个长期未决的开放问题。本文研究了其中一个查询为层次型（hierarchical）查询的特殊情形。作者证明，当被包含查询为层次型、而包含查询不受限制时，袋包含性是NP完全的。他们进一步推广并强化了Abo Khamis、Kolaitis、Ngo和Suciu（2021）先前的一项结果——该结果表明，当包含查询为非循环（acyclic）时，袋包含性在计算上等价于最大信息不等式问题（Max-IIP）——通过证明以下四个问题之间存在出人意料的多项式时间等价关系：包含查询为层次型时的袋包含性、包含查询为非循环时的袋包含性、最大信息不等式问题（Max-IIP）以及信息不等式问题（IIP）。其中Max-IIP与IIP的等价性也解决了Abo Khamis等人提出的一个开放问题。

---

## 183. relSpatz: A Low-Cost End-to-End Fault-Tolerant RISC-V Vector Cluster for AI in Space

**arXiv ID:** 2612.23366 | [PDF](https://arxiv.org/pdf/2612.23366v1)

**作者:** Maoyuan Cai `[一作]` (University of Bologna), Angelo Garofalo `[通讯]` (University of Bologna)

**关键词:** `Hardware Architecture` `Safty and Privacy` `Computational Efficiency`

为应对辐射引发的单粒子效应对自主航天系统所用向量处理器上AI可靠执行的威胁，本工作提出了relSpatz——一种低成本的端到端容错RISC-V向量集群。该设计采用了三项关键技术：一是对向量访存通路进行端到端保护，将经ECC保护的载荷字段与事务字段相结合，无需对各部件逐一重编码或重表决，仅对握手信号采用三模冗余（TMR）；二是采用降精度浮点单元影子校验器，在较低精度下计算并校验浮点运算，同时保留原有动态范围，与位精确的完全双模冗余相比，使浮点单元的保护面积开销降低了64%，并可容忍被AI算法所吸收的微小数值偏差；三是对标量核采用TMR保护，并对指令缓存层次结构采用奇偶校验保护。作者报告称，与未受保护的Spatz基线相比，relSpatz将危险故障后果减少了99.9%，仅引入33.3%的面积开销，最高频率下降8%，在无故障的矩阵乘法执行中吞吐量下降不足10%。与采用浮点单元完全复制、存储单元ECC保护以及控制模块TMR的传统逐部件保护设计相比，relSpatz面积减少16.1%，在密集型AI内核上的功耗最多降低31.5%。

---

## 184. Where Coders Disagree: Locating the Active--Constructive Boundary in the Requested Cognitive Demand of AI Writing Feedback

**arXiv ID:** 2612.23360 | [PDF](https://arxiv.org/pdf/2612.23360v1)

**作者:** Zewei `[一作]` (University of Washington), Min Sun `[通讯]` (University of Washington)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本研究考察了面向K–12学生的AI生成形成性反馈在"认知要求"编码上的可靠性，做法是将ICAP框架改编为一套评分规则（rubric），并应用于PERSUADE 2.0公开数据集上针对6–12年级作文生成的500条AI反馈。由于每条反馈都以某种请求结尾，实际编码时往往必须在"主动（Active）"与"建构性（Constructive）"两类之间做出选择。两位人工编码员（仅看到反馈文本、未看到对应作文）之间的一致性仅为中等（κ = 0.48，95% CI 0.33–0.63）；在27处分歧中，有25处涉及主动与建构性的边界，且多集中于要求添加或展开例证的请求，这类请求通常出现在没有源文本的任务中。作者指出，对于此类请求，该评分规则实际上依据措辞来判定类别，而ICAP原有的区分标准取决于所要求的内容是已被提供还是需要学生自行生成。作者还考察了来自同一供应商的三种语言模型能否帮助化解编码分歧，结果发现这些模型在争议条目上出现意见分裂的比例（11/27）高于在一致条目上（9/73），但其分歧判断仍遗漏了大部分争议。论文讨论了该结果对评分规则设计以及AI反馈审计的启示，强调了在AI生成的写作反馈中可靠地分类认知要求所面临的挑战。

---

## 185. Every Pose That Fits: Registering Close-Range Partial Views

**arXiv ID:** 2612.23420 | [PDF](https://arxiv.org/pdf/2612.23420v1)

**作者:** Elias De Smijter `[一作]` (UCLouvain), Christophe De Vleeschouwer `[通讯]` (UCLouvain)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Optimization` `Data-Centric Learning` `Flow-based Model` `Point Cloud` `Mesh` `Benchmark`

本文提出了一种位姿估计器，可预测使物体近距离局部视图与其CAD模型相匹配的全部位姿集合，解决了扩展现实头显中因重复结构而导致位置与朝向均存在歧义的问题。该方法采用流匹配（flow matching）模型，其训练标签由每个视图的精确匹配位姿重新采样得到，从而生成散布于有效位姿集合之上的位姿样本，随后通过简短的点面（point-to-plane）精化使每个样本达到精确。作者还构建了一个由片状物体组成的合成基准数据集，其中每个视图的有效位姿集合均为已知。在留出物体上的实验表明，94%的生成样本为有效配准，而学习类基线方法最高仅为65%，多起点ICP为48%；不过后者借助仅由传感器噪声即可容许的匹配获得了更广的覆盖范围。

---

## 186. Rate-Constrained Edge Metadata for Sender-Receiver Generative Video Super-Resolution

**arXiv ID:** 2612.23313 | [PDF](https://arxiv.org/pdf/2612.23313v1)

**作者:** Jiaqi Guo `[一作]` (Northwestern University), Aggelos K. Katsaggelos `[通讯]` (Northwestern University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Super Resolution` `Compression` `Computational Efficiency` `Transformer` `Diffusion model` `Auto Encoder` `Video` `Image` `Benchmark`

现实世界的视频传输管线常常将压缩后的高清内容送至高分辨率显示屏，因而催生了视频超分辨率（VSR）的需求——必须从退化输入中重建缺失的高频细节。现有许多生成式VSR方法仅作为接收端重建，在没有任何边信息（side information）的情况下单纯依据低质量像素推断结构。本文提出MetaVSR，一种考虑码率的发送端—接收端协同框架，将紧凑的结构边缘元数据作为受码率约束的边信息传输，以辅助生成式VSR。MetaVSR构建于一步式视频扩散Transformer之上，通过原生3D VAE同时编码低质量视频与所传输的元数据，从而在原始DiT注意力模块内实现token级融合，无需额外的控制分支；同时引入码率感知的Canny边缘元数据选择策略，将元数据比特分配给结构上更具挑战性的区域。在五个公开VSR基准上以匹配的总传输码率预算进行评估时，MetaVSR相较于仅接收端的DOVE-5B基线改善了重建效果，在使用更小2B骨干网络的情况下平均提升PSNR 1.03 dB、SSIM 0.055。在MetaSPS上的率失真评估显示，与无边信息的生成式基线相比，轻度噪声退化下码率节省约20%，重度噪声退化下节省超过50%；不过作者指出，该分配收益取决于总码率预算与退化程度，且相关结果是在所评估的DOVE/CogVideoX接收端模型族内验证的。

---

## 187. LEXICON: Making Factors Talk with Language-Grounded Anchors in Stock Return Prediction

**arXiv ID:** 2612.23417 | [PDF](https://arxiv.org/pdf/2612.23417v1)

**作者:** Namhyoung Kim `[一作]` (Hanyang University), Jae Wook Song `[通讯]` (Hanyang University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Large Language Model` `Text` `Tabular` `Time Series` `Finance Related`

现代用于截面股票收益预测的神经架构往往产生在各股票与各日期之间缺乏稳定金融身份的潜在表示。为解决这一问题，本文提出LEXICON——一个可解释的因子模型，其中预测与解释共享同一条计算路径。该模型由三个部分组成：一个冻结的锚点词典，其中的原子金融概念以自然语言命题形式表达，并与可观测的市场状态相关联，并由一个冻结的语言模型进行嵌入；一个基于这些可观测状态进行锚定的时序—截面编码器；以及一个平衡的最优传输（Optimal Transport）机制，用于将锚点组合成因子。每个学到的因子组合在定义该因子金融含义的同时，也提供了计算个股载荷的权重，因此系统性收益得分可被精确分解为因子层面与锚点层面的贡献，并单独报告一个有界的特质性alpha。在沪深300和标普500数据集上，LEXICON在11个基线模型中取得了最高的平均RankIC（分别为0.0773和0.0128），并在两个市场中均取得最高的年化总收益和夏普比率。语义审计证实锚点对齐与观测到的市场状态相一致，消融实验与推理时审计则支持状态锚定、平衡组合与锚点身份所发挥的预测作用。

---

## 188. DT-Ops: Freshness-Guaranteed Operational Digital Twins for Real-Time Open RAN Control

**arXiv ID:** 2612.23383 | [PDF](https://arxiv.org/pdf/2612.23383v1)

**作者:** Zifan Zhang `[一作]` (North Carolina State University), Yuchen Liu `[通讯]` (North Carolina State University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Time Series`

本文研究的问题是：在O-RAN中，以xApp形式部署的闭环控制策略可能在毫秒级时间内使在线KPI恶化，而运营商目前依赖耗时数天至数周的离线验证与分阶段上线流程，在此期间物理网络仍在持续漂移。作者指出，已有的数字孪生方法侧重于保真度，却会在单个相干间隔内变得过时，并提出一个可运行的数字孪生必须既准确、又能以可证明的方式将陈旧性控制在有界范围内。为此，他们提出了DT-Ops——面向O-RAN调度控制的实时运行型数字孪生，它维护在线网络的流式副本，与物理RAN持续进行一致性校准，并在部署前对候选xApp进行筛选。该系统包含：对数字孪生指标层偏差的已证明最坏情况上界，以保证上线时的陈旧性有界；用于保持副本准确性的漂移校准器；以及在商用硬件上将控制回路维持在算力预算之内的保真度选择器。该实现部署于POWDER测试床，基于OpenAirInterface 5G新空口，包含一个空口UE和七个仿真UE，实验验证了系统的时效性、保真度、经济性与安全性。

---

## 189. PhysAgentGym: Physical-Law Verifiers for Training Small Code-Reasoning Agents

**arXiv ID:** 2612.23406 | [PDF](https://arxiv.org/pdf/2612.23406v1)

**作者:** Lama Moukheiber `[一作]` `[通讯]` (Georgia Institute of Technology), Lama Moukheiber (Georgia Institute of Technology)

**关键词:** `Machine Learning` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Ordinary Differential Equation` `Text` `Time Series` `Benchmark` `Physics Related`

基于代码推理能力的智能体通常依赖验证器（如专家标注、人工编写的单元测试或学习得到的奖励模型），这些方式在每进入一个新领域时都需要人工投入，而封闭形式的物理定律本身能否充当自动验证器仍不明确。作者提出了 PhysAgentGym——一个面向质点经典力学的智能体式代码执行环境：由语言模型编写 Python 程序来模拟物理场景，再由基于规则的验证器将自然语言标准编译为对输出轨迹的检查，从而给出无需标注的分数，因为物理定律本身提供了真值，且智能体与验证器均不读取精确解。对照保留的精确解进行审计表明，来自 Claude Sonnet 4.5、Claude Opus 4.8、GPT-5 以及经训练的 7B 模型的所有高分测试轨迹都与其精确解一致。用经该验证器筛选出的 Claude Sonnet 4.5 轨迹对 Qwen2.5-Coder 进行微调，可使 7B 模型在统计意义上与 Sonnet 4.5 和 GPT-5 持平；它在保留的圆周运动任务上与 Sonnet 4.5 相当，并在保留的阻尼任务上接近后者——而阻尼现象并未出现在训练数据中。前沿模型在实践中已达到验证器给出的最高分，但在涉及阻力、轨道以及受驱与耦合振子的更难复合任务上（精确解几乎获得满分），验证器能够区分正确的与错误的物理，且 Claude Opus 4.8 的得分可测量地高于 Sonnet 4.5。

---

## 190. SceneFields: Fast Scene Representation for Robotic Manipulation

**arXiv ID:** 2612.23382 | [PDF](https://arxiv.org/pdf/2612.23382v1)

**作者:** Balakumar Sundaralingam `[一作]`, Stan Birchfield `[通讯]`

**关键词:** `Robotics` `Object Detection` `Segmentation` `Depth Estimation` `Robotic Intelligence` `Computational Efficiency` `Simultaneous Localization and Mapping` `Image` `Point Cloud`

本文针对机器人操作中低延迟感知的需求——即同时需要提供用于富接触任务的精细物体几何信息以及用于运动规划的碰撞场——提出了SceneFields，一种将统一感知网络与共享几何地图相结合的系统。该紧凑的1200万参数网络完全从零开始训练，使用可商用的数据，联合完成立体深度估计、物体检测以及物体与机器人的分割，并将跨视角、跨时间的预测融合为稀疏的、带实例标签的截断符号距离场（TSDF）。这一共享地图可生成用于抓取生成的物体点云，以及用于运动规划的任务条件化欧氏符号距离场（ESDF），作者对TSDF与ESDF的分辨率独立设置，从而在保留精细物体几何的同时控制碰撞场的更新开销。在所列基准测试中，848x480分辨率下的联合网络推理在RTX 5090上中位耗时4.12毫秒，与LAS2-H仅做立体估计的耗时相当；在TSDF与ESDF分辨率均为5毫米的条件下，建图步骤比nvblox快3.6倍；精细的TSDF采样所获得的抓取评分接近于由深度点云输入所得的结果。作者还在真实机器人的取放任务中验证了该集成流程，在RTX 6000 Ada上从可用立体图像到碰撞距离场的平均延迟为9.73毫秒。

---

## 191. What Does an LLM Know about a Corgi? Discovering Interpretable Visual Properties through Self-Guided Counterexample Reasoning

**arXiv ID:** 2612.23368 | [PDF](https://arxiv.org/pdf/2612.23368v1)

**作者:** Jihyeon Je `[一作]` (Stanford University), Maneesh Agrawala `[通讯]` (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了大语言模型能否从文本描述中发现界定某一类别的属性集合，并以通过"短腿"或"身体修长"等属性将柯基犬与其他犬类区分开来为例。作者提出了一种迭代式方法：让大语言模型提出能够暴露当前属性集合缺陷的反例——一个满足属性集合的非类别成员表明存在需要补充的缺失属性，而一个违反某属性的有效类别成员则表明该属性应当被放宽。每个属性均以谓词逻辑的领域特定语言表示，从而支持对属性集合进行简化，并识别诸如矛盾之类的逻辑问题。在取自四个领域的视觉概念上进行评估后，该算法生成的属性具有人类可解释性，在判定类别归属方面比零样本分类的替代方案更为准确，且所得的可解释属性为每一次归属判定提供了依据说明。作者报告称，这一能力可支持多种应用，包括对生成视觉内容的验证与修复以及混合概念的生成。

---

## 192. Targeted Test Generation for Uncovering Cell-Embedded Hardware Trojans

**arXiv ID:** 2612.23340 | [PDF](https://arxiv.org/pdf/2612.23340v1)

**作者:** Raghul Saravanan `[一作]` (George Mason University), Sai Manoj P D `[通讯]` (George Mason University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Optimization` `Benchmark`

嵌入在被攻破的标准单元实现中的硬件木马（Hardware Trojans, HTs）对集成电路的可信性构成了日益严峻的威胁，因为这类木马可使门级网表在结构上看似合法，同时将恶意行为隐藏于单个单元内部，从而能够抵御那些不针对单元内部行为的传统RTL级和门级检测技术。为填补这一空白，作者提出了一种单元感知（cell-aware）测试生成框架，该框架首先识别罕见的单元内部条件，并利用布尔可满足性（SAT）求解推导出可激活隐藏恶意逻辑的可行单元输入条件，随后通过定向自动测试向量生成（ATPG）产生设计级测试向量，并借助基于兼容性的向量压缩来缩减测试集规模。作者在多样化的基准设计上对所提方法进行了评估，实验结果表明，在针对单元内嵌硬件木马的所评估威胁模型下，该方法实现了平均97.6%的木马覆盖率，显著优于随机仿真、随机测试生成以及现有的硬件木马检测技术。

---

## 193. Observation-Driven Overtaking in Autonomous Racing Using Engagement Zones

**arXiv ID:** 2612.23337 | [PDF](https://arxiv.org/pdf/2612.23337v1)

**作者:** Malik Ali `[一作]` (University of Dayton), Krishna Bhavithavya Kidambi `[通讯]` (University of Dayton)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Ordinary Differential Equation` `Time Series`

本文提出了一种用于自主赛车的观测驱动型超车框架，其中利用在一圈行驶过程中收集的目标车辆观测信息来规划后续一圈的超车动作。该方法基于跟踪置信度、自车运动状态和赛道几何特征确定一个收敛区域，在该区域内由弗雷内坐标系（Frenet）规划器在接合区域约束条件下评估候选路径。随后，所选路径采用纯跟踪算法以及三种以增强物理模型作为优化器内部模型的非线性模型预测控制方案进行评估。在二十二组双车仿真测试中，所有配置均完成了超车参考轨迹，其中十五次成功超越目标车辆。值得注意的是，当目标速度参考倍率为1.00时，没有任何控制器成功完成超车，而在1.10至1.20的每个测试倍率下四种方案均成功超车，这表明仅凭预测路径的可行性不足以保证超车成功。

---

## 194. Bridge-Duplex: Bridging Semantic and Generative Streams for Full-Duplex Speech-to-Speech Dialogue

**arXiv ID:** 2612.23558 | [PDF](https://arxiv.org/pdf/2612.23558v1)

**作者:** Deok-Hyeon Cho `[一作]` (Korea University), Seong-Whan Lee `[通讯]` (Korea University)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Audio` `Text` `Multimodality` `Sequential`

本文研究了全双工语音到语音（S2S）对话中对话级语义处理与连续逐帧生成之间的协调难题，指出尽管现有系统日益将语义计算显式化，但语义状态应如何持续保持、如何影响正在进行的生成以及如何在整个对话过程中更新，仍有待探索。作者提出了 Bridge-Duplex，一种持久化的语义—生成双流框架，其中桥接注意力（bridge attention）在共享的因果时间轴上连接两条流，使持久语义记忆能够作用于正在进行的生成；对话下一潜在状态预测（dialogue next-latent prediction）则在训练阶段通过依据当前的用户—系统状态对与下一词元证据来预测每一个后续的语义状态，从而对语义状态的演化施加正则化约束。作者报告称，Bridge-Duplex 相较于其所依托的全双工模型提升了多轮对话质量与上下文一致性；此外，一种选择性桥接注意力变体在保留稠密桥接注意力大部分多轮语义性能的同时，通过选择性的语义记忆访问提升了推理效率。

---

## 195. Ambiguity-Aware AI Auditing: A Risk-Based Governance Framework for Psychiatric Decision Support

**arXiv ID:** 2612.23553 | [PDF](https://arxiv.org/pdf/2612.23553v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Biomedical Data` `Review/Survey Paper`

本文探讨了组织决策中所使用的AI系统的治理难题，指出现有评估方法主要关注预测准确性，而对模糊性、不确定性以及审计风险的洞察有限。作者提出了一个模糊性感知的AI审计框架，该框架整合多元证据视角，采用重叠感知的审计严重度度量，并纳入风险评估机制。在精神疾病诊断验证这一实证情境中应用该框架后，研究发现决策模糊性是导致审计不可靠性的主要因素，且基于风险的审计能够有效确定人工复核的优先级。这些发现通过建立模糊性、审计风险与监督决策之间的概念关联，为AI治理领域作出了贡献，不过摘要中并未报告具体的量化性能提升数据或与基线审计方法的对比结果。

---

## 196. How Far Must Gradients Travel in Fast-Weight Language Models?

**arXiv ID:** 2612.23341 | [PDF](https://arxiv.org/pdf/2612.23341v1)

**作者:** Marcus Armstrong `[一作]` `[通讯]` (University of Houston), Marcus Armstrong (University of Houston)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

本文研究了在将上下文压缩为固定大小推理状态的线性时间快速权重语言模型中，时间梯度需要传播多远——考虑到标准训练会在全部 L 个词元上进行反向传播，从而带来 O(L) 的激活内存开销或需要多遍检查点重算。作者提出了 DUCK（面向分块键值记忆解耦更新），在该机制下，精确的前向传播按 C 个词元的分块处理记忆，而反向梯度通过停止梯度（stop-gradient）在分块边界处被截断，从而实现零跨块雅可比与单遍流式累积（Stream O(1)），使激活内存与 L 无关（常数级）。在 FineWeb-Edu（1000 万–1.25 亿参数，最多 5 亿词元，L=2048）以及三种子 MQAR 任务上的实验表明，截断代价随分块大小 C 增大而降低：在 4500 万参数时，困惑度开销从 +8.8%（C=64）降至 +3.6%（C=128）再到 +1.0%（C=256）；在 1.25 亿参数时从 +9.1% 降至 +3.9% 再到 +1.1%。在位置 ≥1024 处的边界后评估证实了无混淆的衰减，开销从 +14.9%（C=64）降至 +1.2%（C=512）。在三种子、5 亿词元的运行中，C=64 产生 +11.9% 的开销，而 C=128 仅为 +2.5%。这种解耦方法可迁移到其他架构，包括 RetNet、GLA、加性 DUCK 和门控 Delta-DUCK，其中 Delta-DUCK 在 d=512、跨八个边界时仍保持 98.7%–99.9% 的 MQAR 召回率。在 RTX 6000 Ada（B=8）上对 1.25 亿参数的 BF16 基准测试中，当 L=16384 时，Stream O(1) 相比相同 C 的检查点方案内存使用减少 1.28–5.39 倍、速度快 1.19–1.29 倍；在 L=8192 时超越 cuDNN FlashAttention（C=128 时内存减少 29.3 倍、速度快 1.17 倍；C=256 时分别为 15.2 倍和 1.33 倍），并且在 2.0 GB 临时激活预算下于 L=16384 时仍能平稳训练，而 FlashAttention 与 Flash + 检查点方案在该设置下会发生内存溢出。

---

## 197. UniMS: Unified Bidirectional Modeling of Molecules and Mass Spectra

**arXiv ID:** 2612.23572 | [PDF](https://arxiv.org/pdf/2612.23572v1)

**作者:** Yanting Li `[一作]` (Hong Kong University of Science and Technology), Li Liu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Retrieval` `Generation` `Data Synthesis` `Drug Discovery` `Representation Learning` `Transformer` `Graph Neural Network` `Graph` `Biomedical Data` `Benchmark`

从串联质谱中识别未知小分子以及从分子结构预测质谱，是两项相互补充但表征需求相冲突的任务：识别受益于对实验条件变化的鲁棒性，而谱图模拟则必须刻画碰撞能量与电离化学如何改变碎片化过程。现有方法通常分别训练多个专用模型，往往需要串联外部分子式预测器、指纹编码器、正向模拟器和生成器，这限制了正向建模与逆向建模之间的信息传递。本文提出UniMS，一个统一的双向模型，通过共享的峰集Transformer与分子图Transformer并配合任务特定的低秩适配器来化解这一矛盾。在单一检查点下，且推理时无需任何外部可学习预测器，UniMS即可完成质谱检索、分子式检索、精确质量正向模拟以及有无已知分子式条件下的免数据库从头生成。其内置的正向模拟器通过为890万个无标注分子生成合成精确质量训练谱图，并在推理阶段结合峰-原子对齐与内嵌的Set-Transformer排序器对候选结构进行验证，从而闭合了正向建模与逆向建模之间的循环。在MassSpecGym基准上，UniMS取得20.35%的已知分子式Top-10从头生成准确率和12.90%的未知分子式Top-10从头生成准确率，全测试集质谱检索Hit@1达57.44%，模拟挑战任务的Jensen-Shannon相似度为0.5447，从而提升了检索性能、在分布一致性方面处于领先地位，并为免数据库结构解析设立了新的最先进水平。

---

## 198. How Far Can Associative Learning Take a Pretrained Language Model?

**arXiv ID:** 2612.23547 | [PDF](https://arxiv.org/pdf/2612.23547v1)

**作者:** Maxwell Fung `[一作]` (University of California, Berkeley), Arman Omidvar `[通讯]` (University of California, Berkeley)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Meta Learning` `Transformer` `Large Language Model` `Text`

本文在近期基于激活共现而非预测误差来更新MLP输入权重的推理时原位训练方法的基础上，考察了联想学习能在多大程度上扩展预训练语言模型的能力。作者提出了赫布更新（Hebbian Update）机制，并在Qwen2.5-1.5B上进行了三组实验。第一，当模型通过联想更新接触512条虚构事实时，它成功回忆出其中98.4%（512条中的504条），而冻结基线的回忆率为0%，且每次可存储32条事实。第二，作者通过发明九组规则—符号组合，测试模型能否学习新的数学运算符；在已求解样例上训练后，模型在留出表达式上的准确率从3.0%升至66.5%，采用规则引导训练后进一步升至81.0%，表明联想更新能够支持复杂且可泛化概念的习得，而不仅仅是简单记忆。第三，在要求回忆大段文本时，更新后的模型能够从标题出发完整背诵100%的故事，而冻结基线在这些故事中的词元回忆率仅为1.1%。这些结果拓展了已有工作，说明联想更新可支持超越事实性回忆的学习，并以显著更低的更新开销取得了与AdamW相当的性能。

---

## 199. Agentic AI for Real-World Evidence-Driven Eligibility Optimization in Clinical Trials

**arXiv ID:** 2612.23428 | [PDF](https://arxiv.org/pdf/2612.23428v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Optimization` `Classification` `Explainability and Interpretability` `Drug Discovery` `Agentic AI` `Tabular` `Biomedical Data` `Time Series` `Alzheimer's Disease` `Electronic Health Records`

本研究开发并评估了一种智能体（agentic）人工智能框架，用于优化临床试验的入选资格标准，其做法是整合试验方案信息、真实世界可行性数据以及治疗-结局异质性，并以梅奥诊所（Mayo Clinic）数据应用于阿尔茨海默病试验NCT00428389。作者将该试验调整为纵向用药轨迹，界定了仅用多奈哌齐组、多奈哌齐转换为卡巴拉汀组和仅用卡巴拉汀组三个队列，并依据试验方案信息、临床知识、可观测性以及医师审核，将资格标准归类为严格入选标准、严格排除标准、混杂因素标准或操作性/脱落标准。研究通过倾向性评分匹配和调整后的Cox模型评估了25周的不良事件结局。在总体层面上，与仅用多奈哌齐的对照组相比，换药治疗（HR 1.014，95% CI 0.572–1.800；P=0.9613）和仅用卡巴拉汀治疗（HR 1.068，95% CI 0.848–1.345；P=0.5777）与不良事件均无统计学显著关联。然而，在应用治疗效果异质性（HTE）优化智能体以识别具有临床可解释性的预测获益和预测风险资格亚组后，出现了显著差异：换药治疗在预测获益亚组中与更低的不良事件风险相关（HR 0.434，95% CI 0.205–0.917；P=0.0287），而在预测风险亚组中则与更高风险相关（HR 2.608，95% CI 1.147–5.930；P=0.0222）；仅用卡巴拉汀治疗呈现相似模式，在预测获益亚组中风险更低（HR 0.405，95% CI 0.198–0.827；P=0.0132），在预测风险亚组中风险更高（HR 1.449，95% CI 1.040–2.018；P=0.0282）。作者据此得出结论，智能体人工智能能够整合方案知识、真实世界可行性与治疗异质性，从而生成可解释的资格标准策略，但强调这些优化所得亚组仅具有假设生成性质，仍需独立的前瞻性验证。

---

## 200. Automated Auditing: Expanding Independent Oversight of Frontier AI Companies

**arXiv ID:** 2612.23541 | [PDF](https://arxiv.org/pdf/2612.23541v1)

**作者:** Joshua C. Yang `[一作]`, Michiel A. Bakker `[通讯]`

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Agentic AI`

前沿人工智能公司正日益部署AI智能体来开展研究、运行实验和训练新模型，由此产生了大量复杂记录——例如模型推理的智能体轨迹、工具调用以及环境输出——需要人类审计者进行审查，而技术发展的快速节奏意味着审计结论可能很快过时。为解决独立监督如何跟上发展步伐这一问题，作者提出自动化审计的思路，即由AI智能体代表独立的人类审计者，通过查阅前沿人工智能公司内部基础设施中的敏感记录来支持或实施调查，并依据约定的披露规则发布审计发现及佐证材料。作者为这一路径构建了一个框架，并提出了确保其可信度的五项最低要求：完整且具备防篡改验证能力的日志记录、对证据的受保护访问、可靠的AI审计者、可复核的审计结论，以及独立于被审计公司。作者考察了相关风险与失效模式，包括记录不完整、对抗性操纵和虚假保证，并勾勒出一份研究议程，建议以有限范围的试点作为迈向持续性独立监督的阶段性步骤。作者认为，从长远来看，此类监督能够加强国际协调、扩大民主社会对人工智能发展的参与，并缓解权力向少数前沿人工智能公司集中的趋势。

---

## 201. See2Push: Distilling Privileged Policies into Point-Cloud Policies for Non-Prehensile Loco-Manipulation

**arXiv ID:** 2612.23528 | [PDF](https://arxiv.org/pdf/2612.23528v1)

**作者:** Minghao Zou `[一作]` (University of Minnesota), Karthik Desingh `[通讯]` (University of Minnesota)

**关键词:** `Robotics` `Knowledge Distillation` `Representation Learning` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Point Cloud`

本工作研究了通过非抓取式移动操作实现目标导向物体重排这一难题，该任务需要学习在具有不同几何形状的物体之间进行有效的接触交互，同时避免在部署阶段依赖可靠的物体状态估计。作者提出了 See2Push 框架，用于训练基于点云的非抓取式移动操作策略，使四足移动操作机器人能够仅依靠机载感知完成任务。该方法首先通过强化学习训练一个特权教师策略，并采用接触重置（contact-reset）策略，该策略通过基于性能的采样将近端重置与广泛重置相结合，以提升样本效率；随后将教师策略蒸馏为一个以自我为中心、基于点云的学生策略，该策略仅使用机载相机的深度观测运行，其中学生策略同时从教师预测的动作及其隐式物体表征中获得监督信号。在仿真环境中使用配备机械臂的波士顿动力 Spot 机器人对十种物体（涵盖刚性、带轮和可转动铰接三类）进行评估，结果表明：与其他探索基线方法相比，接触重置策略在教师训练阶段能够提升全部三类物体上的样本效率；而在位置容差 5 厘米、朝向容差 5 度的设定下，引入教师隐式物体表征的监督使学生策略的成功率相比仅进行动作蒸馏提升了 13.5%（按物体类别取平均）。

---

## 202. A Simple Unbiased Estimator for #CFG and #DNNF

**arXiv ID:** 2612.23540 | [PDF](https://arxiv.org/pdf/2612.23540v1)

**作者:** Adarsh Vatsa `[一作]` (Stevens Institute of Technology), William Eiers `[通讯]` (Stevens Institute of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

上下文无关文法可以用多种方式推导出同一个词，因此计算它生成的长度为 n 的词的个数（#CFG）与计算推导的个数并不相同，在可分解否定标准形式的电路（DNNF）上计算满足赋值的个数（#DNNF）也存在同样的困难。Meel 和 de Colnet（SODA 2026）针对这两个问题给出了第一个完全多项式时间随机近似方案（FPRAS）。本文针对这两种计数任务给出了一个简单的无偏估计器：对输入的每一部分，它都维护一个带权重的采样词列表；当合并若干部分时，它从每一部分抽取 K 个词，并将所抽词的权重除以包含该词的部分数，从而使跨部分共享的词只被计数一次。该估计器是无偏的，其第二矩可通过将其表示为若干修改后运行的期望输出的平均值来加以界定；在此过程中，任何中间估计都不需要精确。对于乔姆斯基范式的文法，所得 FPRAS 所需的算术运算次数关于 n 为 7 次、关于规则数为 2 次，所需的位运算次数关于 n 为 11 次、关于规则数为 4 次；相比之下，先前的方案其运行时间关于 n 为 15 次、关于其所处理的表示规模为 14 次。对于平滑电路，运算次数关于变量数是线性的、关于电路规模是二次的。关于该估计器的两个界以及近似保证均已在 Lean 4 中完成了形式化验证。

---

## 203. Class-Preserving Cross-Modal Knowledge Distillation

**arXiv ID:** 2612.23525 | [PDF](https://arxiv.org/pdf/2612.23525v1)

**作者:** Shicai Wei `[一作]` (University of Electronic Science and Technology of China), Guiduo Duan `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Classification` `Representation Learning` `Multimodality`

跨模态知识蒸馏（CMKD）旨在在基于异质模态训练的模型之间传递知识，但现有方法往往忽视了模态间在类别层面的性能差异——一个整体更强的教师模型在某些特定类别上仍可能表现更弱——同时也忽视了跨模态知识传递过程中的类别结构差异，这可能在提升整体准确率的同时损害个别类别的表现。针对这些局限，作者提出了类别保持型跨模态知识蒸馏（CP-CMKD），引入了两个关键机制。第一个是学生自适应传递校准机制，它利用正确性感知的熵将监督聚焦于被误分类和不确定性较高的样本，同时采用原生模型锚定来限制破坏性的类别空间漂移，从而减少由不必要或不可靠的跨模态监督带来的负迁移。第二个是跨模态共识蒸馏机制，它提取共享的响应关系和原型关系，而非直接对齐异质知识，从而保留可迁移的类别结构并减少由跨模态不兼容引起的负迁移。在多个基准数据集上的大量实验表明，CP-CMKD在提升整体准确率的同时，也减少了性能退化类别的数量和退化程度。

---

## 204. An Empirical Study of Optimization-Type-Aware Test Generation for Compiler Fault Localization

**arXiv ID:** 2612.23462 | [PDF](https://arxiv.org/pdf/2612.23462v1)

**作者:** Han Le Bao Do `[一作]` (Davidson College), HeuiChan Lim `[通讯]` (Davidson College)

**关键词:** `Programming Languages` `AI Code Assistant` `Anomaly Detection` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文研究了大型语言模型能否仅利用有限的缺陷信息（即疑似包含缺陷的优化遍）为编译器缺陷定位生成有效的测试程序。作者开发了 OptWit，这是一个基于大型语言模型的原型系统，它利用面向优化的特定引导信息来生成并验证用于此目的的测试程序。作者使用 OpenAI 的 GPT-5.2 在涵盖 14 种优化类型的 59 个真实 LLVM 缺陷上对 OptWit 进行了评估，并将其缺陷定位准确率与运行时间性能同一种名为 RecBi 的基线方法进行了比较。OptWit 在 Top-10 结果中定位出了 59 个缺陷中的 31 个，而 RecBi 为 29 个；同时，在两种方法均成功生成通过验证的测试用例的 54 个缺陷上，OptWit 的中位运行时间约降低了 4.5 倍。这些结果表明，基于大型语言模型的测试用例生成方法在仅利用有限的优化特定信息时，能够以显著更低的运行时间实现具有竞争力的缺陷定位效果。

---

## 205. Phase Retrieval from Power-Generated Samples: Characterizations and Sharp Bounds for Real Spectra

**arXiv ID:** 2612.23443 | [PDF](https://arxiv.org/pdf/2612.23443v1)

**作者:** Reza Rajaei `[一作]` `[通讯]` (University of Oklahoma), Reza Rajaei (University of Oklahoma)

**关键词:** `Information Theory` `Optimization` `Physics Related`

本文研究了形如 {A^i b : i ∈ K} 的测量集下的相位恢复问题，其中 A 是仅具有实特征值的实 d×d 矩阵，b 是实向量，K 是非负整数的有限子集。作者在可对角化的情形下，给出了相位恢复可行的关于 A 和 b 的充要条件，并在对 A 的特征值和向量 b 施加适当假设的条件下，推导出了两个精确的采样界——2d−1 和 4d−5。随后，作者借助 Jordan 分解将这些界推广到了不一定可对角化的矩阵。此外，文中给出的构造还回答了 Hagedorn 提出的关于实线性递推序列零点个数上界精确性的问题。

---

## 206. SPECTER3: Embeddings for Scientific Search and Patent Retrieval

**arXiv ID:** 2612.23488 | [PDF](https://arxiv.org/pdf/2612.23488v1)

**作者:** Shriya Atmakuri `[一作]`, Amanpreet Singh `[通讯]`

**关键词:** `Computation and Language` `Retrieval` `Representation Learning` `Knowledge Distillation` `Data-Centric Learning` `Computational Efficiency` `Compression` `Transformer` `Contrastive Learning` `Text` `Benchmark`

本文提出了SPECTER3，这是一个面向科学论文与专利的嵌入模型系列，提供2.7亿（small）、6亿（base/late）和40亿（large）三种参数规模，并配套发布了SPECTER-Bench——一个综合性的评测套件，包含11个训练任务、28个开发集和54个测试集，这些评测资源取自Asta研究助手的用户使用日志、Semantic Scholar的引文图谱以及公开数据集。作者通过多种方式提升训练数据质量：在挖掘的困难负例中加入BM25候选样本，并使用训练得到的交叉编码器剔除可能存在的假负例（对评测集则采用GPT-6.1重新标注），同时设计了一套"配方阶梯"，通过在开发集上进行消融实验来量化每一项训练决策的贡献。SPECTER3-base在训练任务上较其基础模型提升了0.065的nDCG@10，在留出任务上提升了0.033，整体表现比SPECTER2高出0.107；规模较小的SPECTER3-base（0.828）与更大的通用嵌入模型（如Octen-Embedding-4B的0.822）持平甚至更优，而SPECTER3-small（0.802）也优于harrier-0.6B（0.792）。SPECTER3-large在训练任务上与教师模型相当（0.843对0.839），但在留出任务上有所落后（0.901对0.934）；在全库检索中，SPECTER3-large的recall@100达到0.838，领先于所有嵌入模型。值得注意的是，借助Matryoshka训练与量化技术，SPECTER3-base的1024位二值编码（每篇论文仅128字节）取得了0.802的成绩，超过了为Semantic Scholar摘要检索API提供服务的浮点嵌入模型（0.774，每篇论文4KB）。多向量变体SPECTER3-late的nDCG@10从0.771提升至0.824，接近SPECTER3-base（0.828）的水平。作者开源了全部模型、数据与代码。

---

## 207. Collaborative Autonomy under Limited Communication: Planning, Reasoning, and Multi-Agent Coordination

**arXiv ID:** 2612.23458 | [PDF](https://arxiv.org/pdf/2612.23458v1)

**作者:** Liangqi Yuan `[一作]` (Purdue University), Christopher G. Brinton `[通讯]` (Purdue University)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Robotic Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

由无人机、地面机器人和自主车辆组成的编队往往需要完成任何单一智能体都无法独立完成的任务，然而在偏远地区或受灾地区，通信链路中断十分常见，迫使每个智能体在不了解队友当前任务与发现的情况下行动。本文通过三种能力来研究受限通信条件下的协同自主性：在专家定义的约束内进行规划、对缺失信息进行推理，以及在链路中断情况下实现协调。作者提出了SPARTAN（跨网络的团队共享规划与推理）框架，该框架利用大语言模型对队友任务和环境进行推理以填补缺失信息，同时通过分层任务规划器确保每个动作在执行前均满足约束条件。智能体之间仅通过几十比特的任务级消息进行协调，而在链路中断期间由大语言模型的推理替代通信，使这两种知识来源可以相互替代。在一个多无人机搜索与救援的案例研究中，据报告SPARTAN的无链路任务规划器速度快2.7倍，发送的数据量比大语言模型智能体少30.1倍。本文还展望了未来的研究方向，包括超越专家知识的自适应能力，以及跨空间与时间的协同自主性扩展。

---

## 208. Semi-Privileged Critics for Real-World RL

**arXiv ID:** 2612.23433 | [PDF](https://arxiv.org/pdf/2612.23433v1)

**作者:** Himanshu Gaurav Singh `[一作]` (University of California, Berkeley), Abhishek Gupta `[通讯]` (Amazon)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality`

本文提出了半特权评论家（Semi-Privileged Critics, SPC）方法，用于真实世界中的离策略强化学习。该方法利用前沿的视觉-语言模型（VLM）向评论家提供两种形式的辅助信息：一是在子任务完成并经校验后赋予的二值中间奖励，二是与任务进度相关的基于文本的高层状态属性，后者仅作为非对称状态条件输入提供给评论家。中间奖励旨在通过缩短时序差分学习所需回溯（bootstrap）的时间跨度来简化信用分配，而状态属性则旨在提供评论家原本需要在潜在空间中从原始观测里学习的特征，从而简化价值估计。作者报告称，这种半特权信息显著提升了一系列长时域、富接触操作任务上的真实世界强化学习性能，包括将餐具装入碗架、从薄卡夹中取出信用卡、将手机装入保护壳、清理桌面以及拧下瓶盖。在这些任务中，与基线方法相比，SPC提高了成功率，并将执行吞吐量平均提升了2.64倍。

---

## 209. Beyond Plausible Motion: Interaction-Feedback Optimization for Scene-Aware Human Motion Generation

**arXiv ID:** 2612.23561 | [PDF](https://arxiv.org/pdf/2612.23561v1)

**作者:** Haohan Zhang `[一作]` (Hohai University), Cheng Deng `[通讯]` (Hohai University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Diffusion model` `Reinforcement Learning` `Sequential` `Time Series`

本文研究了人体-场景交互（HSI）合成所面临的挑战：生成的动作虽然看似合理，却可能未能接触目标表面、穿入周围物体，或在长时间序列中累积误差。作者提出了 SceneIFO，一种场景感知的连续动作生成框架，它将掩码自回归动作先验与条件扩散及残差场景控制相结合，从而把通用动作动力学与局部几何结构和交互目标联系起来。其核心机制——交互反馈优化（Interaction-feedback Optimization, IFO）——利用涵盖任务完成度、目标接触、穿模和时序一致性的互补反馈信号对完整展开轨迹进行评估；组相对优势用于引导连续去噪更新，而参考策略正则化与监督回放则用于约束模型偏离所学动作先验的程度。反馈优化仅在训练阶段施加，推理时的采样过程保持不变。作者在合成场景与重建场景上对导航、坐下、躺卧以及长期多动作生成进行了评估，考察指标包括交互质量、动作语义、多样性与效率。

---

## 210. Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards

**arXiv ID:** 2612.23441 | [PDF](https://arxiv.org/pdf/2612.23441v1)

**作者:** Dhanashree Lele `[一作]` `[通讯]` (University of Texas at Austin), Dhanashree Lele (University of Texas at Austin)

**关键词:** `Computation and Language` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

本文研究了在强化学习奖励中引入长度惩罚能否在不牺牲准确率的前提下促使模型进行更简洁高效的数学推理，以及惩罚对象的选择是否重要。作者在GSM8K数据集上使用组相对策略优化（GRPO）对Qwen2.5-0.5B-Instruct进行训练，设置了三种仅在长度项上有所区别的奖励配置：无长度惩罚、对所有回答施加惩罚、以及仅对正确回答施加惩罚。在500道GSM8K留出测试题上，采用"仅惩罚正确回答"配置的模型相比无任何惩罚的模型，输出token数减少了26%（平均137对185个token），同时准确率基本持平（严格评分下为43.4%对42.0%，宽松评分下为44.2%对43.8%）。相比之下，对所有回答施加惩罚的配置导致训练彻底崩溃：在最初十个训练步内，平均生成长度就从191个token骤降至6个token，最终模型在测试集上平均仅输出3个token且完全不含任何推理过程，宽松评分下的准确率从未经训练模型的37.2%跌至3.0%，尽管奖励值仍在持续上升。作者将这一失败归因于GRPO组内比较机制的动力学特性——在训练早期，当所有样本的正确性奖励均为零时，长度惩罚成为奖励中唯一变化的成分，从而驱使模型走向退化的极短输出。此外，本文还发现GRPO相对于未经训练模型的提升幅度高度依赖于答案格式：严格评分下提升42个百分点，而宽松评分下仅提升6.6个百分点，这表明评估方法会对报告结果产生实质性影响。

---

## 211. NLS: Native Local Search for Asymmetric Routing via Learned Guidance

**arXiv ID:** 2612.23542 | [PDF](https://arxiv.org/pdf/2612.23542v1)

**作者:** Lejun Zhou `[一作]` (University of California, Berkeley), Scott Moura `[通讯]` (University of California, Berkeley)

**关键词:** `Artificial Intelligence` `Optimization` `Graph`

许多现实世界中的路径问题本质上是非对称的，因为通行成本依赖于行进方向，然而高质量的局部搜索求解器（如 Lin-Kernighan-Helsgaun（LKH）系列）通常通过应用 Jonker-Volgenant 变换来处理非对称性，这会将问题规模从 n 个节点翻倍至 2n 个节点。由于缺乏原生的非对称局部搜索框架，大多数学习引导的局部搜索研究被局限于对称的欧氏路径问题。本工作通过在原始 n 节点有向表示上直接运行的约束非对称路径原生局部搜索填补了这一空白。为支持该求解器，作者提出了一个包含两个关键组成部分的学习框架：一是行-列交叉熵损失，用于训练模型将专家路径中的边在入边和出边候选中排在较高位置，从而使学习目标与搜索过程中的决策相一致；二是约束信息监督预测试，通过筛选训练集来识别其中专家路径能够为学习约束感知引导提供有意义监督的训练集。该方法被认为是首批将学习得到的入边与出边排序集成到约束非对称路径的 n 节点原生局部搜索中的工作之一。在合成基准测试和真实世界实例上，作者报告其学习引导的局部搜索在非对称路径问题上相较 LKH 的 α-近邻候选引导取得了一致的改进。

---

## 212. Pentarnion Studio: Symbolic and Numerical Computation with Quaternions, Octonions, Clifford Algebras and User-Defined Algebras

**arXiv ID:** 2612.23481 | [PDF](https://arxiv.org/pdf/2612.23481v1)

**作者:** Alireza Poshtkohi `[一作]` (University of Hertfordshire), Susanne Pumplün `[通讯]` (University of Nottingham)

**关键词:** `Mathematical Software` `Optimization` `Ordinary Differential Equation` `Physics Related`

在实数代数（如哈密顿四元数）中的计算涵盖了从符号方程求解、几何变换到常微分方程与偏微分方程数值求解等广泛任务，而一个共同的挑战是在这些任务中保持代数的乘法规则。作者介绍了 Pentarnion Studio，这是一个开源的科学计算环境，配有自有的类型化编程语言，其中有限维实数代数是一等对象：研究者可以选择内置代数（例如四元数、八元数或克拉福德代数），也可以提供自定义代数的乘法表，该代数可以是非交换、非结合的，维数最高可达 64。该环境利用代数定义推导符号坐标方程和雅可比矩阵，为所支持的模型函数生成并编译 C++20 代码，并在所声明的基下可视化结果。作者通过精确求解左乘与右乘方程、可视化四元数共轭所表示的旋转，以及将四元数值轨迹与经精确符号计算验证的解析解进行对比，展示了这些能力。他们还展示了括号化（结合方式）对八元数值微分方程的影响，并研究了一维和二维空间中的克拉福德代数麦克斯韦波。

---

## 213. CHASER: Consistent Human-Anchored Metric Reconstruction of People, Scene and Camera with Motion Priors

**arXiv ID:** 2612.23448 | [PDF](https://arxiv.org/pdf/2612.23448v1)

**作者:** Zhiyin Qian `[一作]` (ETH Zürich), Siyu Tang `[通讯]` (ETH Zürich)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Optimization` `Simultaneous Localization and Mapping` `World Model` `Video` `Sequential`

本文研究了从单目视频中在统一的度量世界坐标系下联合重建人体运动、场景几何与相机轨迹这一难题，指出现有方法难以同时实现精确的度量尺度人体-场景重建、合理的运动以及忠实的图像对齐，且联合标注的人体-场景数据十分稀缺。为此，作者提出了CHASER——一个利用互补的几何、人体与运动先验的两阶段框架。在第一阶段，人体引导的场景重建模块以预训练人体特征为条件来调制冻结的场景重建骨干网络，从而改善人体与场景的相对位置关系；同时，估计得到的人体作为度量参考，通过鲁棒的免训练拟合恢复场景尺度，从而避免了从有限训练数据中学习尺度预测。在第二阶段，引入在大规模动作捕捉数据上训练的生成式运动先验以恢复合理的世界空间运动，并通过可学习的融合机制将生成的运动与图像对齐的观测相结合，同时借助场景感知引导促使人体-场景交互符合物理规律。该框架在统一的度量世界坐标系中同时恢复人体、场景与相机，大量实验表明其在人体运动重建和度量场景精度方面均显著优于现有方法。

---

## 214. A Few Minutes of Robot Motion Make Location Words Usable for a VLA

**arXiv ID:** 2612.23524 | [PDF](https://arxiv.org/pdf/2612.23524v1)

**作者:** Zhengcheng Shen `[一作]`, Linh Kästner `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Object Tracking` `Segmentation` `Depth Estimation` `Data-Centric Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Image` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

在 LIBERO-Object 上微调的视觉-语言-动作（VLA）策略几乎能完成所有基准测试回合，但由于每个目标物体在各次演示中的起始桌面坐标几乎相同，策略可以记住"该去哪里"而无需真正定位"该抓什么"。作者展示了这一捷径行为：当物体位置被互换后，已发布的 SimVLA 和 VLA-Adapter-Pro 在 400 个测试回合中无一成功，且 SimVLA 在 90.8% 的试验中直接驶向目标物体在训练时的位置（轨迹重放）。为在不引入新的人类演示的情况下解决该问题，作者组合了两种低成本方案：一是位置输入，向策略提供夹爪相对的方向词（通过在任务开始时由操作员画一个标记，借助 SAM 2 与深度信息计算得到），二是夹爪跟随式相机裁剪，以隐藏全局桌面坐标；此外还加入了 18 分钟的脚本化、非接触机器人接近动作（不含抓取）。单独使用时，两种方案对 SimVLA 均无效——仅用动作数据时互换条件下的成功率为 0.4%，仅用位置输入时为 12.0%——但两者结合后达到 67.8%，且当方向词指向干扰物时，机械手在 81.2% 的试验中被成功引导至该干扰物。作者还发现，当运动规划器将机械手带到距目标 6 厘米以内时，未经改动的 SimVLA 已有 78.2% 的抓取成功率，说明该捷径主要存在于接近（reach）阶段，而他们的组合方案进一步将近目标抓取率提升至 93.5%。在不引入新的人类抓取数据的情况下，该组合方案将 VLA-Adapter-Pro 在互换条件下的成功率提升至 48.5%，将微调后的 π₀.₅ 提升至 83.2%（π₀.₅ 在分布内达到 97.0%），并且位置输入使 Franka 机械臂上的实体悬停抓取成功率从 0.0% 提升至 40.0%。

---

## 215. Differential Architecture: A Workload Characterization-Driven Approach to GPU Product Differentiation

**arXiv ID:** 2612.23559 | [PDF](https://arxiv.org/pdf/2612.23559v1)

**作者:** Haiyue Ma `[一作]` (Princeton University), David Wentzlaff `[通讯]` (Princeton University)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Finance Related`

本文研究了面向多样化工作负载（科学计算、金融、图形和人工智能）的GPU产品差异化难题：单一芯片设计必须同时服务于所有这些负载，而AI买家正在耗尽供应。作者的核心洞见在于，不同工作负载对三类通用硬件资源（算力、DRAM带宽和缓存带宽）的需求各不相同，因此无需针对特定工作负载进行功能定制即可实现差异化。他们通过寻找每类代表性工作负载的"三元组点"来对其进行刻画——即在保持接近原始性能前提下所需的最小硬件配置，并将其可视化为三维向量；这些三元组点揭示了各负载截然不同的瓶颈所在，且在输入变化下保持稳定。作者提出了一种面向规则吞吐量型工作负载的扩展屋顶线（roofline）分析性能模型，并通过仿真验证了其准确性，该模型可直接推导出三元组点，从而支持仿真无法实现的大规模跨工作负载分析。基于这一刻画方法，作者将产品差异化建模为三维瓶颈空间上的约束优化问题，给出了计算受限型与访存受限型工作负载的案例研究，并展示了缺陷感知版图规划如何提升制造良率。

---

## 216. VaxCC: Mapping the Evolution of Vaccine Discourse at Internet Scale

**arXiv ID:** 2612.23568 | [PDF](https://arxiv.org/pdf/2612.23568v1)

**作者:** Sanxing Chen `[一作]` (Duke University), Bhuwan Dhingra `[通讯]` (Duke University)

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

为应对在互联网规模上监测疫苗相关话语的挑战——相关关切散布于众多网站，且其措辞与框架随时间不断变化——研究者提出了 VaxCC 系统，该系统同时利用大语言模型的表征能力与推理能力，从 Common Crawl 中抽取疫苗相关主题。将该系统应用于 200 亿个网页后，共识别出 390 万个包含疫苗关切的独立页面，涵盖 148 种语言，并被组织为 5.06 万个主题群组，时间跨度为 2018 年 1 月至 2026 年 9 月。系统提供了一个交互式仪表板，用户可查看主题的历时演变（主题按一套经过验证的分类体系进行分组），并可从宏观模式逐级下钻至与原始来源页面相关联的单条记录。作者报告称，VaxCC 量化了近年来全球疫苗话语的演变情况，不同关切类别呈现出各自明显的趋势；他们并通过案例研究评估了系统标注的质量，结果表明该系统既能有效识别新出现的对话，也能回溯性地追踪叙事演变，其中包括检测到一个于 2025 年 12 月出现的新主题，即关于 H3N2 K 亚分支流感变异株的讨论。

---

## 217. Human-as-a-Sensor: Inferring Individual States from Teammates Alone via Latent Group State Modeling

**arXiv ID:** 2612.23516 | [PDF](https://arxiv.org/pdf/2612.23516v1)

**作者:** Zhaobo Zheng `[一作]` (Honda Research Institute), Teruhisa Misu `[通讯]` (Honda Research Institute)

**关键词:** `Machine Learning` `Vision Language Model` `Multimodality`

本文提出了一种名为"人即传感器"（human-as-a-sensor）的新型任务范式，即仅通过目标个体所在队友的多模态行为来推断该目标个体的内部状态——具体而言是投入度与涌现型领导力——而不对目标本身进行任何直接观测。作者提出了一个潜在群体状态模型（Latent Group State Model, LGSM），该模型首先将队友的多模态信号编码为能够刻画群体交互动态的共享潜在表示，随后基于该表示进行以目标为条件的状态推断。在一个由三人小组构成的多模态数据集上的评估表明，在仅使用他人信息的设定下，LGSM显著优于传统的机器学习、深度学习以及视觉-语言模型等基线方法，其性能提升在交互密集的片段中尤为明显，且多模态融合对性能改进起到了关键作用。作者强调，这一任务范式并非要取代直接感知，而是作为一种互补范式，适用于直接观测不可行或被有意限制的场景，为隐私保护型且鲁棒的多模态交互分析提供了新的思路。

---

## 218. MemForage: Learning to Forage in Structured Memory via Reinforcement Learning

**arXiv ID:** 2612.23512 | [PDF](https://arxiv.org/pdf/2612.23512v1)

**作者:** Naen Xu `[一作]` (Zhejiang University), Tianyu Du `[通讯]` (Zhejiang University)

**关键词:** `Computation and Language` `Retrieval` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

本文研究了长程对话问答这一难题——信息需要在数千轮对话中加以追踪。作者指出，现有面向大语言模型的外部记忆架构存在三方面缺陷：基于压缩的记忆机制会丢失对检索至关重要的上下文；固定的单轮访问策略无法适应问题复杂度；稀疏的终端奖励无法提供逐步反馈以区分有效的检索动作与冗余的检索动作。为此，作者提出了 MemForage，一个通过强化学习进行端到端训练的智能体，能够在结构化记忆上学习自适应的多轮觅食（foraging）策略。该方法结合了三个组成部分：一是避免破坏性压缩的分层情景记忆；二是多轮自适应觅食智能体，其搜索深度可根据问题复杂度动态调整；三是奖励塑形机制，包含弃答惩罚、冗余惩罚与整合奖励，以实现细粒度的信用分配。参数规模为 7B 的 MemForage 在 LoCoMo 基准上取得了当前最优性能，F1 提升 4.84、准确率提升 2.76，超过最强基线；且其学到的觅食策略可零样本迁移至 LongMemEval。

---

## 219. Using Metareasoning for Strategy Guidance during Troubleshooting

**arXiv ID:** 2612.23505 | [PDF](https://arxiv.org/pdf/2612.23505v1)

**作者:** James R. Kirk `[一作]` (Center for Integrated Cognition), Steven J. Jones `[通讯]` (Center for Integrated Cognition)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Meta Learning` `Optimization` `Agentic AI`

本文研究了故障类别事先未知情况下的故障诊断难题——即识别并修复故障，在这一场景中，现有最先进的计算方法因依赖选取与已知故障类别相匹配的单一策略而难以胜任。作者在一种认知架构内提出了一种多策略故障诊断方法，该方法整合了多种故障诊断策略，并实现了元推理（对推理进行推理）以指导策略的选择与切换，其灵感源自人类故障诊断人员的工作方式。该方法通过新的元认知状态评估、故障诊断策略以及元推理机制加以实现。初步结果表明，该方法在《Factorio》工厂模拟游戏中能够高效地解决各种新型故障场景，其做法是利用多种策略，并在智能体未能取得进展时在策略之间进行切换。

---

## 220. C-Looped-DiTs: Compressed Looped Diffusion Transformers for Efficient Text-to-Image Synthesis

**arXiv ID:** 2612.23492 | [PDF](https://arxiv.org/pdf/2612.23492v1)

**作者:** Shufan Li `[一作]` (University of California, Los Angeles), Aditya Grover `[通讯]` (University of California, Los Angeles)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Compression` `Transformer` `Diffusion model` `Image` `Text` `Multimodality`

循环扩散Transformer（Looped-DiT）通过以循环方式反复应用相同的Transformer模块，在生成最终预测前逐步优化内部表示，已在文本到图像生成任务中展现出强大潜力，但每增加一次循环都会带来新的计算开销。为解决这一低效问题，作者提出了压缩循环扩散Transformer（C-Looped-DiT），该方法在循环操作前对图像token进行压缩、循环后再解压，从而大幅降低每次额外循环的开销。压缩模块采用基于熵的区域分组策略，优先压缩那些从额外循环优化中获益甚少的低复杂度区域。以Looped-DiT-B/16为基础模型，C-Looped-DiT-B/16在GenEval、DPG和SpatialGenEval等文本到图像生成基准上取得了相当的性能，同时将总采样计算量减少了40%，证明了C-Looped-DiT是一种构建图像生成模型的高效且有效的方法。

---

## 221. No Single Lens on Uncertainty: How Decision-Makers Vary in Their Use of Uncertainty in Environmental Maps

**arXiv ID:** 2612.23475 | [PDF](https://arxiv.org/pdf/2612.23475v1)

**作者:** Petra Kuhnert `[一作]` (Commonwealth Scientific and Industrial Research Organisation), Carolyn Huston `[通讯]` (Commonwealth Scientific and Industrial Research Organisation)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Image`

尽管基于风险的决策中不确定性量化问题日益受到关注，但通过可视化方式在空间应用中传达不确定性的实际价值仍未得到充分探讨。本研究以大堡礁沉积物污染物这一环境案例为背景，考察了专家决策者如何使用传统的单变量地图与利用 R 语言 Vizumap 包生成的不确定性感知双变量地图。来自不同职业背景的 39 名参与者提供了定量与定性反馈，并分别采用统计分析和内容分析方法进行处理。结果显示，受访者的可视化偏好存在差异，其中略过半数（54%）认为不确定性信息对决策有帮助。定性反馈表明，认知负荷、决策情境以及对统计概念的熟悉程度会影响参与者将不确定性纳入判断的方式；在地图模式变化较大的情形下，参与者的偏好出现了一些转变，这表明可视化本身的特征与领域知识均发挥作用。总体而言，研究结果表明不同用户对不确定性可视化的解读并不一致，在可视化设计过程中考虑多元的用户视角可能有助于支持更为合理的决策。

---

## 222. QIFSXAI-CGM: Reliability-Aware Quantum-Inspired Feature Selection for Glucose Estimation and Glycemic State Classification from Multimodal Wearable Signals

**arXiv ID:** 2612.23494 | [PDF](https://arxiv.org/pdf/2612.23494v1)

**作者:** Md Shohel Rana `[一作]` (Georgia Southern University), Tanoy Debnath `[通讯]` (Georgia Southern University)

**关键词:** `Artificial Intelligence` `Classification` `Optimization` `Explainability and Interpretability` `Multimodality` `Time Series` `Biomedical Data` `Benchmark`

从可穿戴生理信号中实现准确的血糖估计十分困难，在代表性不足的血糖区间尤为如此，而仅优化整体预测性能的传统特征选择方法可能会忽视血糖极端区间的大量误差。为解决这一问题，该研究提出了QIFSXAI-CGM——一种可靠性感知的量子启发特征选择框架，在严格的特征预算约束下联合整合全局与最差区间回归误差、特征冗余度、选择器一致性以及模态感知的采集负担。在使用基于PhysioCGM构建的"按记录组留出"基准所开展的初步实验中，可靠性感知局部搜索（RA-LS）变体保留了27个候选特征中的10个，平均绝对误差（MAE）达到20.05 mg/dL，优于QIFSXAI-REG（23.31 mg/dL）和互信息选择法（21.12 mg/dL）。相对于QIFSXAI-REG，最差区间MAE由65.36降至51.81 mg/dL，按记录组配对的自助抽样得到MAE差值为-3.27 mg/dL（95%区间：[-3.87, -2.65]）。利用所选特征进行直接的五状态血糖分类可获得0.734的宏平均F1分数和0.777的二次加权Kappa系数。然而，回归预测仍集中于目标血糖范围内，限制了低血糖识别，这凸显了数值精度与血糖状态识别之间的区别。作者指出，在任何临床应用之前，仍需对集成优化器进行验证、开展经认证的受试者独立评估以及前瞻性同步测量。

---

## 223. LLM Tool Use over MCP: Tool-Level Experience and Cross-Server Interoperability in Engineering Design

**arXiv ID:** 2612.23474 | [PDF](https://arxiv.org/pdf/2612.23474v1)

**作者:** Amir Behbahanian `[一作]`, Kyungjin Moon `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

语言模型智能体虽能驱动工程软件，却往往无法完成完整设计，常重复失败步骤或需要人工介入才能闭环。作者构建了 Pallas14 环境，其中智能体通过模型上下文协议（Model Context Protocol）控制五款工程程序——KiCad、ngspice、FreeCAD、Elmer 和 openEMS，并检验了两个思路。其一是工具级经验：智能体在每次运行后记录规则与说明，并在下次运行前查阅。在完成 15 块训练板之后，作者让智能体对 15 块未见过的板子各构建两次，分别在有和没有这种累积经验的条件下进行；有经验时，30 次运行中有 16 次通过了全部必需检查，而无经验时仅为 8 次（配对双侧精确 Wilcoxon 检验，p = 0.035）。经验消除了大多数设计规则违规，但未能解决智能体自身检查无法发现的焊盘未连接问题。其二是跨服务器互操作性，即在程序之间直接传递设计文件，使单次请求即可让一块稳压器板依次经过全部五款工具而无需在步骤之间人工干预；在修复四处环境缺陷后，此类任务中有 12 项（共 16 项）通过。作者据此认为，经验在工具本身能够报告问题的场合是有效的，而自动化链条对数值误差的传递与对文件的传递同样忠实。

---

## 224. FalseLead: Auditing Research Records for Reliable AI Self-Improvement

**arXiv ID:** 2612.23467 | [PDF](https://arxiv.org/pdf/2612.23467v1)

**作者:** Xingdi Yuan `[一作]` (Scalable Worlds), Yao Lu `[通讯]` (University College London)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `AI Code Assistant` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文关注递归自我改进（RSI）系统面临的一项挑战：如何确保该系统能够审计自身的实验记录，发现其中错误或缺乏依据的结论，因为此类记录的增长速度可能超过人类的核验能力，而具有误导性的条目可能导致系统追逐没有前景的想法或放弃有用的想法。作者提出了FALSELEAD基准，它构建于一个真实语言模型训练项目的实验记录之上，在该项目中，领域专家使用AI智能体运行并记录实验，随后依据这些记录决定下一步方向。该基准包含33个任务，每个任务将记录呈现为项目某一特定时间点的状态，要求智能体识别其中的误导性论断，并以当时可获得的证据支持每一项发现。在六个系统的主要对比中，Claude Code中的Claude Opus 5.5表现最佳，每次运行平均能发现38.9%的参考问题，但仍遗漏了近三分之二的错误——而这些错误后来被研究团队修正，且先前的记录中已包含足以识别每个错误的证据。当把Opus在每个任务上的三次运行结果合并时，召回率升至53.7%；当汇总六个系统的全部18次运行结果时，召回率达到84.6%，这表明尽管当前模型作为单一审计者并不可靠，但它们互补的发现结果有望被用作监督信号，以训练更为完善的审计系统。

---

## 225. Agreement in Disagreement: Probing Consensus Across Vision Foundation Model Paradigms and Tasks

**arXiv ID:** 2612.23452 | [PDF](https://arxiv.org/pdf/2612.23452v1)

**作者:** Chinedu Nwoye `[一作]` (Intuitive Surgical), Omid Mohareri `[通讯]` (Intuitive Surgical)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Segmentation` `Representation Learning` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Benchmark`

本文研究了五种视觉基础模型——涵盖掩码重建、语言对齐、对比自蒸馏和联合嵌入预测四种不同训练目标——对相同图像是否产生一致的表征，评估覆盖八个基准数据集、六种实验条件以及680余次受控探针训练运行（每次均以四个随机种子取平均）。作者报告了三项挑战常规假设的关键发现。第一，模型间一致性并非连续量，而是由训练范式进行二元门控的：DINOv2-B与DINOv2-L尽管参数量相差3.5倍，其中心化核对齐（CKA）却约为1.00，而跨范式模型对的CKA则降至0.05；对全部10个模型对和4个数据集的穷举成对分析进一步证实，同范式模型对总会降低集成准确率，而跨范式模型对几乎总能提升集成准确率（36组中有35组为正，p = 1.1 × 10⁻⁵），在CIFAR-100上弥合了16个百分点的差距。第二，虽然模型间不一致性能够可靠地表征样本难度（Spearman ρ最高达−0.48），但基于难度的样本选择方法（如EL2N和遗忘分数）在低标签预算下表现灾难性地失败——在CIFAR-100上仅使用10%标签时，EL2N的准确率仅为33.6%，而随机选择可达73.7%——这表明标签效率本质上是一个覆盖度问题，而非难度问题。第三，图像级别的模型一致性无法检测空间标注错误（在四个分割数据集上AUROC约为0.50），置信学习（Confident Learning）同样失效，原因在于全局池化丢弃了识别边界错误所需的空间分辨率。作者从上述发现中提炼出具体准则：集成成员应依据范式多样性来选取，样本标注应依据几何覆盖度来筛选，空间标注则应在图块（patch）级别进行审查。

---

## 226. What Does a Passing Data-Quality Test Establish? A Critical Survey of Validation Oracles in Data Pipelines

**arXiv ID:** 2612.23535 | [PDF](https://arxiv.org/pdf/2612.23535v1)

**作者:** Ismail Gargouri `[一作]` (University of North Dakota), Tarek Elderini `[通讯]` (University of North Dakota)

**关键词:** `Software Engineering` `Data-Centric Learning` `Large Language Model` `Tabular` `Review/Survey Paper`

本文研究数据流水线验证环节通过的结果究竟对数据的适用性确立了什么，其动因在于已发表的事故中曾出现验证通过而数据并不适用的情形，以及一项发现：在对十个最相关的研究所比较的六项明确标准中，没有一项研究验证通过为流水线数据确立了什么。作者报告了一次结构化批判性综述，覆盖250条关于流水线数据验证的记录，筛选与编码由大语言模型辅助完成，第一作者作为唯一的人工评审者，未提供评分者间一致性统计，因此相关计数描述的是所阅读的文献记录，而非对发生率的估计。文中提出的框架区分了消费者需求、观测、接受规则与放行策略，并以两个基本命题证明：一项检查无法区分产生相同观测值的数据集，且随机化验证器的功效受总变差距离的界限制约。作者将一种双轴分类法——涵盖预期行为的来源与权威性，以及所观测到的信息——应用于126条可分类记录，其中明确规定的谓词占67条，结构关系占10条；一个可执行工件中构造的八个反例（见证）展示了六种验证通过却掩盖违规的条件，以及两种检查拒绝有效数据的条件。在对生成或推断验证规则的七项研究中，五项指明了比较基准，两项报告了在有效数据上实测的误报情况。

---

## 227. MANTA: Medical Answers, Natively from Text And images

**arXiv ID:** 2612.23439 | [PDF](https://arxiv.org/pdf/2612.23439v1)

**作者:** Max Van Puyvelde `[一作]` (Stanford University), Olivier Gevaert `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Classification` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Computed Tomography` `Ultrasound` `Electrocardiogram`

医疗人工智能系统通常需要在封闭的答案集合中作出决策，而生成式语言模型产生的是自由文本回复，既需要额外解析，又缺乏对不确定情形的校准置信度。作者提出了 MANTA——一族多模态决策模型，它接收一个医疗病例（文本、图像或两者兼有）以及结构化的问题，在单次前向传播中即为每个候选答案选项输出校准后的概率，完全不进行文本生成。MANTA 在从公开数据集转换而来的 850 万个决策请求上训练，这些数据涵盖了大多数医学影像模态、生理信号和临床文本；作者发布了两个开放权重模型：MANTA-27B 和 MANTA-4B，后者可在单张 16 GB GPU 上运行。在来自训练来源的留出测试数据上，MANTA-27B 和 MANTA-4B 分别正确回答了 87.8% 和 87.3% 的医疗问题，而最佳通用决策模型的准确率为 71.2%；此外，它们的概率输出校准良好（MANTA-27B 的期望校准误差为 0.021），并且两者均优于所对比的前沿语言模型。为评估临床实用性，作者将 MANTA 集成到十个已发表的智能体式医疗系统中，用于处理诸如工具选择和最终答案选择等离散决策；在未经任何微调的情况下，它改进了其中九个系统，将语言模型的使用量降低了最多 82%，并使最终答案准确率提升了 4 至 37 个百分点。作者将校准的决策模型定位为医疗人工智能的一项实用使能技术，既可作为跨模态的独立预测器，也可作为智能体系统内部的决策层。

---

## 228. CoRE: An Agentic Framework for Relational Schema Evolution

**arXiv ID:** 2612.23517 | [PDF](https://arxiv.org/pdf/2612.23517v1)

**作者:** Runze Li `[一作]` (University of New South Wales), Wenjie Zhang `[通讯]` (University of New South Wales)

**关键词:** `Databases` `Classification` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Tabular` `Benchmark`

本文研究了入表驱动的关系数据库演化问题，即当新表到达时，系统需要决定是将其行插入已有关系、以新属性扩展该关系，还是创建全新的关系。作者指出，模式对应关系虽可提示相关列，但无法确定入表行的作用或所需的具体结构变更。为此，他们提出了CoRE——一种混合式智能体框架，将语义画像与关系候选选择同数据库层面的联合演化推理相结合，把推断出的变换编译为显式提案，并通过确定性结构检查与基于大语言模型的语义合理性评估在前后预览中加以验证。在涵盖四个数据库基准的1100个受控案例上，CoRE在所评估方法中取得了最高的决策宏F1、目标表准确率和提案F1，其决策宏F1较单次调用大模型基线最高提升27.9个百分点。源代码及相关产物已公开发布。

---

## 229. From No Resource to Low Resource: Benchmarking Machine Translation on Oinam-English CONversational (ONE-CON) Dataset

**arXiv ID:** 2612.23486 | [PDF](https://arxiv.org/pdf/2612.23486v1)

**作者:** Sahiinii Lemaina Veikho `[一作]` (Indian Institute of Technology Delhi), Gyandeep Chetia `[通讯]` (Indian Institute of Technology Delhi)

**关键词:** `Databases` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark`

本文介绍了ONE-CON（Oinam-English 会话数据集），这是首个面向Oinam语的平行语料库。Oinam语是一种濒危语言，使用者约3000人，分布于印度东北部曼尼普尔邦波迈·纳加（Poumai Naga）族群的Oinam村。该数据集包含Oinam语与英语的平行句对，并采用三种方法作为机器翻译的基准：对预训练的NLLB模型进行微调、使用字节对编码（Byte-Pair Encoding）训练原始Transformer模型，以及利用大语言模型进行上下文学习（In-Context Learning）。在这些方法中，微调NLLB取得了最佳结果，BLEU得分为5.79，反映出翻译这一低资源语言的极大难度。该工作为Oinam语未来的机器翻译研究奠定了基础性资源与基线评测。

---

## 230. Machine-checked lower bounds for regular determinantal representations of the permanents of size 5, 6 and 7

**arXiv ID:** 2612.23453 | [PDF](https://arxiv.org/pdf/2612.23453v1)

**作者:** Maritn Hofmann `[一作]` `[通讯]` (Technische Universität Ilmenau), Maritn Hofmann (Technische Universität Ilmenau)

**关键词:** `Computational Complexity`

本文在特征不等于 2 的无限域上，为 n×n 阶永久式（permanent）的正则行列式表示的大小建立了经机器检验的下界。作者证明，任何此类表示在 n=5 时大小至少为 20，n=6 时至少为 23，n=7 时至少为 26。所有证明均使用 Mathlib 库在 Lean 4 中形式化，仅依赖 Lean 的三条标准公理，并已通过四个独立的内核实现验证。作者指出，在复数域上，永久式的任何行列式表示都已知是正则的——这一事实本身并不属于本文形式化的内容——将该已知结果与他们的下界相结合，即可得到行列式复杂度的下界 dc_C(perm_5) ≥ 20、dc_C(perm_6) ≥ 23 和 dc_C(perm_7) ≥ 26。

---

## 231. TradingTeam: Programmatic Multi-Agent Orchestration for Financial Decision Making

**arXiv ID:** 2612.23566 | [PDF](https://arxiv.org/pdf/2612.23566v1)

**作者:** Shaolei Zhang `[一作]` (Renmin University of China), Ju Fan `[通讯]` (Renmin University of China)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Time Series` `Benchmark` `Finance Related`

本文研究了基于大语言模型的智能体在自动化金融交易中的难题，即需要同时适应动态市场变化并保持专业分析在内部整合过程中的忠实性。现有方法要么依赖僵化的预定义工作流从而限制了适应性，要么采用灵活的多智能体框架却缺乏明确的金融协作逻辑。为弥合这一差距，作者提出了TradingTeam——一个受人类金融团队日常决策方式启发的多智能体交易系统，它将动态多智能体实例化与基于金融中间表示（IR）的程序化编排相结合。在每个决策节点，一个元智能体会从共享的智能体池中实例化出一支契合当前市场状态的专业智能体团队，随后由一个编排智能体生成基于金融IR的可执行程序，该程序的节点将智能体调用与编码了显式金融聚合逻辑的确定性算子原语交替交织；一个反思智能体会根据先前的决策及后续市场走势，同步更新智能体池和IR原语。在五个广泛使用的交易基准上的实验表明，TradingTeam优于现有的多智能体交易系统，凸显了其在自动化金融交易方面的潜力。

---

## 232. Information geometry for training-free screening and retraining-free pruning of optical neural networks

**arXiv ID:** 2612.23576 | [PDF](https://arxiv.org/pdf/2612.23576v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Hardware Architecture` `Classification` `Computational Efficiency` `Neural Architecture Search` `Optimization` `Physics Related`

光学神经网络（ONN）的性能不仅取决于其训练得到的参数，还取决于其物理构型——特别是光学元件的数量、尺寸与排布方式——然而由于某种构型的容量通常只有在代价高昂的全波训练之后才能显现，构型选择在很大程度上仍停留在试错阶段。为解决这一问题，作者提出了信息几何式设计与评估框架（IDEA），该框架利用ONN输出分布的费雪信息来指导训练前与训练后的设计。在训练之前，费雪谱的有效维度可量化给定构型所能支持的可区分输出响应的数量，从而无需任何训练即可对候选构型进行排序；在训练之后，像素级费雪分数可识别出可在不重新训练的情况下被物理移除的冗余元件。在基于超表面的散射型ONN中，有效维度指标能够预测训练后精度如何依赖于像素尺寸与参数数量，包括收益递减的起始点，且其运行时间不足单个训练轮次的5%。在剪枝方面，当剪枝率为30%时，费雪引导剪枝可保留90%的Iris分类准确率，而随机剪枝仅为55%。训练前的筛选与训练后的剪枝两个阶段均在fabricated硅光子分类器上进行了实验验证（包括剪枝后的器件），表明IDEA将ONN设计从"训练—比较"范式转变为"评估—训练"的方法。

---

## 233. DELVE: Learning Model-Tool Arbitration for Medical Reasoning Localization

**arXiv ID:** 2612.23555 | [PDF](https://arxiv.org/pdf/2612.23555v1)

**作者:** Xinyi Zeng `[一作]` (Sichuan University), Yan Wang `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Explainability and Interpretability` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Biomedical Data` `Benchmark`

本文研究了医学推理定位（medical reasoning localization）这一难题，该任务要求为隐式临床查询定位视觉证据，而现有的多模态智能体往往难以化解模型预测与专业视觉工具之间的分歧。作者提出了 DELVE（审慎式证据定位、验证与执行）——一个模型—工具仲裁框架，它依据空间、质量和一致性信号，在保持（Keep）、细化（Refine）、覆盖（Override）和弃答（Abstain）四种动作之间进行选择。为监督仲裁过程，作者构建了 DELVE-Traj 数据集，并通过统一审慎蒸馏（Unified Deliberation Distillation）与仲裁感知强化学习（Arbitration-Aware Reinforcement Learning）对 DELVE 进行训练。作者进一步提出了 MedArbLoc-Bench，这是一个用于评估模型—工具一致、不一致、工具失效以及证据缺失情形的基准。作者报告称，相较于最强的智能体分割基线，DELVE 将定位 IoU 从 0.430 提升至 0.572，在自行构建的证据缺失样本上达到 0.930 的缺失判定准确率，并减少了工具调用次数。

---

## 234. Training PINNs to Model the Neutron Flux during a Reactor Transient over a 1-d Slab

**arXiv ID:** 2612.23560 | [PDF](https://arxiv.org/pdf/2612.23560v1)

**作者:** Jacob Whitehill `[一作]`, Stephen Lam `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Ordinary Differential Equation` `Physics Related`

本研究探讨了物理信息神经网络（PINNs）在反应堆瞬态过程中对一维平板中子通量建模的应用。在可通过制造解（manufactured solution）解析求得真实中子通量和单族缓发前驱核浓度的理想化场景中，作者发现标准PINN训练会失败，网络会坍缩为近似常数解，而许多常用的改进手段——包括动态加权的损失项、不同的模型规模与结构设计、梯度手术（gradient surgery）以及L-BFGS后训练——均无法解决这一失败。成功的训练是通过两项关键策略实现的：一是采用中子通量的乘性拟设（multiplicative ansatz），使初始条件和边界条件按定义自动满足；二是将中子通量与前驱核的训练解耦，通过高斯求积来估计前驱核。采用该方法后，中子通量相对于真值的相对误差低于2.5×10⁻³。作为概念验证，作者进一步展示了训练单个PINN以估计一整族可能的通量瞬态，并说明了如何利用少量通量传感器求解反问题，从而恢复出特定的瞬态过程及完整的时空通量场。

---

## 235. Which Correct Answers Survive Quantisation? Paired Evidence from Ukrainian and English Questions in Small GGUF Language Models

**arXiv ID:** 2612.23549 | [PDF](https://arxiv.org/pdf/2612.23549v1)

**作者:** Oleksandr Kholodniak `[一作]` `[通讯]` (National Aerospace University Kharkiv Aviation Institute), Oleksandr Kholodniak (National Aerospace University Kharkiv Aviation Institute)

**关键词:** `Computation and Language` `Computational Efficiency` `Compression` `Transformer` `Large Language Model` `Text` `Benchmark`

小型开放语言模型常以量化形式在本地部署，开发者在用小体积文件替换全精度模型时需要了解哪些回答会发生变化。本研究在1,800道Global-MMLU题目（分别以英语和乌克兰语提问）上，比较了三个30亿至40亿参数规模的指令微调模型（Qwen2.5 3B、Llama 3.2 3B和Gemma 3 4B）在GGUF格式下多达六种精度水平的表现，并在一台16 GB内存的笔记本电脑上测量了速度与内存占用。总体准确率降至4比特时变化不大，且在预先设定的12组准确率变化的语言间比较中，仅有一组具有显著性。然而，16比特模型在两种语言下均能正确回答的题目，在默认的4比特水平上出现错误时，乌克兰语的损失多于英语：Qwen2.5为18.5%对5.5%，Llama 3.2为12.3%对5.0%，Gemma 3为11.7%对6.1%。在另一项探索性分析中，若按全精度下最高两个选项之间的分差对答案变化进行标准化，则4比特时乌克兰语的超额损失对Qwen2.5从12.8个百分点降至4.6个百分点，对Llama 3.2从8.1降至1.0，而对Gemma 3则出现反转，由5.4变为−7.2个百分点。作者据此认为，开发者应在目标语言上、并针对其已经依赖的具体答案来测试量化模型，而不应仅依据总体准确率。

---

## 236. SemiColon: Learning Colonoscopy Geometry and Materials from Rendered Supervision

**arXiv ID:** 2612.23533 | [PDF](https://arxiv.org/pdf/2612.23533v1)

**作者:** Romain Hardy `[一作]` (Harvard Medical School), Pranav Rajpurkar `[通讯]` (Harvard Medical School)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Data Synthesis` `Domain Adaptation` `Data-Centric Learning` `Segmentation` `Transformer` `Diffusion model` `Image` `Video` `Biomedical Data` `Computed Tomography` `Benchmark`

现有的几何基础模型所携带的先验来自自然场景，难以迁移到结肠，而真实的结肠镜视频又缺乏适配这些模型所需的真值标注。SemiColon 是一条合成数据生成流水线，可产出兼具逼真外观与精确标注的结肠镜视频：通过在结肠CT造影（CT colonography）扫描的结肠段中模拟内窥镜轨迹，获得精确的深度与相机标注；随后以该深度为条件驱动视频生成模型，生成具有真实结肠镜外观但几何仅为近似的片段；接着将表面材质拟合到生成的帧上，并在分割出的几何体上重新渲染每个片段，从而使训练图像在具备逼真外观的同时拥有精确的几何与材质标注。在 25,000 个 SemiColon 片段上微调多视角几何模型 Déjà View 后得到 DV-Colon，它可从内窥镜视频中预测深度、相机位姿、相对反照率和高光。在 C3VD 体模基准上，DV-Colon 将深度误差降低了 46%（相对于最强基线）；在完整合成视频上，其相机轨迹误差为 11.9 毫米，而次优模型为 47.0 毫米；在合成形变场景的逆向渲染中，DV-Colon 的预测以 1.2 毫米的误差恢复组织运动，而 VGGT-Ω 的预测误差为 3.2 毫米。作者认为，基于物理的合成数据为在缺乏真实标注的领域中训练几何基础模型提供了一条切实可行的途径。

---

## 237. CoKV: Accelerating Multi-Agent Serving with KV Page Ownership

**arXiv ID:** 2612.23532 | [PDF](https://arxiv.org/pdf/2612.23532v1)

**作者:** Zezhou Wang `[一作]` (University of Washington), Arvind Krishnamurthy `[通讯]` (University of Washington)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

编码智能体（coding agent）是一类快速增长的大模型服务负载，其中每个智能体会在不断累积的上下文上反复调用模型，从而复用大量 KVCache 状态。在标准的数据并行注意力服务中，每个数据并行秩（rank）管理各自私有的 KVCache，这使得缓存访问代价高昂且不均衡：从主机内存或存储向前缀加载到 GPU 显存受限于每个秩上单条 PCIe 链路，而跨秩加载往往会造成缓存未命中，需要 traversing 更慢的内存层级。由于所有秩以锁步方式执行，任何 KVCache 加载延迟都会阻塞整个实例，并迫使调度器在缓存亲和性与计算负载均衡之间进行权衡。CoKV（协作式 KVCache）通过让所有数据并行秩共同管理 KVCache 来解决这一问题：它将前缀目录查找与页存储解耦，使每个秩都维护一份一致的前缀目录，同时每个 KV 页只指定唯一的属主，由该属主跨内存层级存储此页，并将其加载到 GPU 的 scale-up 域（如 NVLink）中以供快速重新分发。这一设计汇聚了所有 GPU 的 PCIe 带宽，每个共享前缀仅存储一次，并可在不受 KVCache 亲和性约束的情况下灵活实现请求负载均衡。在使用八块 NVIDIA B200 GPU 服务 GLM-5.3、并以真实编码智能体轨迹进行评测时，与 SGLang HiCache 和模拟的 LMCache 相比，CoKV 的 prefill 吞吐量最高提升 37%，95 分位首 token 时间（Time-To-First-Token）降低至五分之一。

---

## 238. Training LLM Agents to Recover from Tool-Response Interruptions

**arXiv ID:** 2612.23508 | [PDF](https://arxiv.org/pdf/2612.23508v1)

**作者:** Sirui Chen `[一作]` (Tongji University), Chaochao Lu `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

尽管大语言模型智能体通过工具调用解决复杂任务的能力日益增强，但即便是有效的工具调用轨迹也可能因超时、格式错误的响应或内容不一致而中断，而现有的训练方法主要关注可靠响应的情形，未涉及对此类中断的恢复能力。本工作提出了一个涵盖运行时执行、响应完整性和内容一致性三个维度的工具响应中断操作化分类体系，并提出 TRIAL——一种中断感知的强化学习框架，该框架能够联合训练智能体从受控的工具响应中断中恢复，同时从干净轨迹中学习工具使用。在三种模型规模、五个涵盖通用工具调用及工具端扰动恢复的基准测试上的实验表明，TRIAL 的平均性能优于相应的基座模型和 GRPO 基线。在以恢复为重点的评估中，与两种基线相比，TRIAL 从扰动中恢复的频率更高，且额外的交互开销更低。此外，在七个域外基准测试中，经 TRIAL 训练的模型保持了通用任务性能，这表明中断感知训练并未以广泛能力退化为代价。

---

## 239. Open Perception Error Models for Connected and Autonomous Driving

**arXiv ID:** 2612.23484 | [PDF](https://arxiv.org/pdf/2612.23484v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Autonomous Driving` `Object Detection` `Computational Efficiency` `Point Cloud` `Benchmark`

网联自动驾驶车辆（CAVs）依赖感知与感知系统来检测和表征其周围环境中的目标，但通过复现底层感知过程来显式建模这些系统的性能在计算上可能十分耗费资源。感知误差模型（PEMs）通过对关键感知指标进行统计表征，提供了一种计算高效的替代方案。本文提出了首个公开可用的网联自动驾驶车辆统计感知误差模型，涵盖三种不同的真实车载顶置激光雷达模型，这些模型基于使用Autoware自动驾驶软件栈的CARLA-SUMO联合仿真获得。所提出的感知误差模型表征了目标检测概率与置信度、纵向与横向位置估计误差以及航向估计误差，并同时覆盖检测阶段和验证阶段。作者指出，这些感知误差模型提供了对感知性能的计算高效抽象，可支持广泛的网联自动驾驶车辆研究与工程活动，包括虚拟测试和大规模仿真；所有所提出的感知误差模型的Python和MATLAB实现均已公开发布，以促进可复现性和进一步研究。

---

## 240. TV-GS: Triplane Video-based Dynamic 3D Gaussian Splatting Representation for 2D Video Coding

**arXiv ID:** 2612.23454 | [PDF](https://arxiv.org/pdf/2612.23454v1)

**作者:** Birendra Kathariya `[一作]` (Dolby Laboratories Inc.), Sean McCarthy `[通讯]` (Dolby Laboratories Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Representation Learning` `Gaussian Splatting` `Video`

传输三维高斯泼溅（3DGS）数据以用于体积视频面临挑战，因为动态场景由数百万个具有独立属性的独立高斯表示，难以利用其空间和时间冗余性。为解决这一问题，本文提出了TV-GS，一种基于锚点的神经高斯框架，旨在与标准二维视频编解码器兼容。TV-GS使用三平面（triplane）和轻量级多层感知机（MLP）来表示神经高斯的外观和位置相对于锚点位置的关系。对于动态场景，3DGS信息被组织为二维平面，构成三平面视频，以捕捉场景结构和随时间变化的运动，从而能够通过标准二维视频压缩高效地利用空间和时间冗余性，使TV-GS成为体积视频流传输中一种实用且可部署的解决方案。

---

## 241. GazeSafe: A Multi-Arm Simulation Benchmark for Gaze-Guided Heavy-Load Assistance

**arXiv ID:** 2612.23479 | [PDF](https://arxiv.org/pdf/2612.23479v1)

**作者:** Trong-Thang Pham `[一作]`, Ngan Le `[通讯]`

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Vision-Language-Action Model` `Multimodality` `Benchmark`

本文提出了GazeSafe，一个基于物理仿真的基准环境，用于研究重载工业辅助任务中由注视引导的多机械臂安全协作问题——在该类任务中，若机器人在悬吊负载下方暂停运动，可能导致负载掉落砸伤人类工人，而运动过早则可能夹伤手部。该基准涵盖七个工业工作场景，涉及二至四台机械臂以及5至34千克的负载范围，并提供7,000条训练演示、700个未见过的评估试验、各类扰动以及相机控制。在十一种已学习的策略上，可穿戴式眼动注视在每一种策略上都提升了安全成功率（Safe Success），且速度代价很小；而固定头部相机则仅与无注视基线相当，仅考虑任务的成功率则会遗漏大量安全失效情形。作者报告称，即便使用1,000条演示，多阶段安全成功率仍然偏低；更大的视觉-语言-动作模型和在线强化学习方法的表现落后于领先的动作分块（action-chunking）策略与多臂策略；三臂和四臂的规模扩展因负载支撑丢失和机械臂选择错误而失败；且多数策略仍过于缓慢，无法满足实时闭环控制的需求。

---

## 242. A Mathematical Framework for Industrial Asset Maintenance and Policy Assessment

**arXiv ID:** 2612.23437 | [PDF](https://arxiv.org/pdf/2612.23437v1)

**作者:** Nianjun Zhou `[一作]` (IBM), Achille Fokoue-Nkoutche `[通讯]` (IBM)

**关键词:** `Computational Engineering, Finance, and Science` `Anomaly Detection` `Optimization` `Time Series`

本文研究了工业资产维护决策评估所面临的难题：在高价值设备上进行受控实验并不可行，且各资产之间的运行历史存在差异。作者提出了工业资产模型（IAM），这是一个将资产动态、失效风险、部分观测以及维护干预联系起来的数学框架。在该框架中，每种失效模式都对应一个表征累积劣化程度的潜在虚拟年龄，失效风险规律以这些虚拟年龄来定义，维护干预能够按给定比例降低虚拟年龄。另有独立的观测规律用于刻画维护策略可获得的状态信号与检查结果，并可由此推断出可选的风险预测；一组预先定义的任务使策略能够在预防性、修复性、检查性和基于状态的干预之间进行选择。状态转移规律与评估规律为策略的比较评估提供了共同基础，可采用可靠性、可用性和成本等指标进行衡量，该表述形式同时支持投运初始状态和在役初始状态。作者明确指出，策略优化问题本身不在本文的研究范围之内，该框架被定位为未来优化工作的基础，而非展示已验证的性能提升。

---

## 243. Note to Self: Grounded Entity Memory for Conversational ASR

**arXiv ID:** 2612.23471 | [PDF](https://arxiv.org/pdf/2612.23471v1)

**作者:** Shanil Puri `[一作]` (Hippocratic AI), Subhabrata Mukherjee `[通讯]` (Hippocratic AI)

**关键词:** `Computation and Language` `Recognition` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Audio` `Text` `Multimodality` `Benchmark`

本文关注的问题是：与人类听者不同，会话式自动语音识别（ASR）系统无法随着通话的展开而适应对话中反复出现的词汇，而现有的文本偏置（text biasing）方法要么需要预先给定词表，要么在将识别器自身的转写结果反馈回去时会产生误差传播。作者提出了开放词表的假设写入记忆机制（hypothesis-written memory, HWM）：这是一个基于上下文的实体存储，运行在冻结的语音大语言模型识别器所共享的文本-音频嵌入空间中，实体以软标记（soft token）的形式从系统自身的ASR假设中写入，并由一个轻量级检索头用投影后的音频查询该存储，从而注入匹配的条目以引导解码。该机制无需预知词表或真实标注，既适用于批量推理也适用于分块流式推理，且检索以声音而非文本为键。在TRADE基准上，HWM在所有评测单元中均取得了低于无上下文基线的词错误率（WER）点估计（在Fisher、AgentCalls及15个未见过的TEDLIUM演讲上，按会话级或录音级配对bootstrap检验，p < 0.001），在批量模式下相对无上下文基线实现13.1%–14.6%的相对WER降低，在流式模式下相对流式基线取得27.0%–29.0%的WERR（相对于离线基线恢复了76%–84%的分块惩罚），在AgentCalls上取得4.3%–6.0%的WERR，在干净的TEDLIUM上取得12.7%（批量）/14.6%（流式）的WERR。在公开的冻结模型Canary-Qwen-2.5B上，HWM在全部八个评测单元中均取得更低的WER点估计（其中六个具有统计显著性），并在AgentCalls上保留了约一半的读取增益。此外，当对话的一方已知时（例如语音智能体的发言轮次），一个共同训练的文本适配器可带来进一步提升。

---

## 244. A multi-region AIS dataset with temporally aligned maritime context for vessel trajectory forecasting

**arXiv ID:** 2612.23444 | [PDF](https://arxiv.org/pdf/2612.23444v1)

**作者:** Kun Ma `[一作]` (Harbin Engineering University), Changmao Wu `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Data-Centric Learning` `Time Series` `Sequential` `Tabular` `Benchmark`

本文提出了 MARIS-Forecast，一个面向情境感知船舶轨迹预测的多区域自动识别系统（AIS）数据集，旨在填补现有 AIS 存档数据中鲜少以"可直接用于预测"形式发布（即具备固定划分、多种预测时域、样本对齐的情境信息以及可审计的质量控制）的空白。该数据集构建于四个公开数据源之上，覆盖丹麦、美国、希腊和挪威水域，采用统一的共享处理流程对数据模式进行归一化、过滤无效报文、将轨迹重采样至 20 秒网格、按船舶划分数据集，并为每个样本附加情境信息。数据集提供两条预测任务赛道：短期赛道将 10 分钟的历史轨迹与 10 分钟的未来轨迹配对（涉及 9,855 艘船舶、42,536 个轨迹片段），长时域赛道将 30 分钟的历史轨迹与 60 分钟的未来轨迹配对（涉及 4,156 艘船舶、10,500 个片段）。通过一个稳定的标识符，每个预测窗口都可与其轨迹数组、环境栅格数据、符号距离场、海岸线矢量、社会邻居信息以及锚定时刻的天气、海况、港口和交通字段相关联，从而支持丰富的情境条件建模。数据集还基于 OpenStreetMap 进行了时间一致性审计，对每个窗口进行标记，推荐的筛选视图保留了 330,000 个短期样本中的 326,316 个以及 106,857 个长时域样本中的 99,191 个；同时发布的清洗后片段及窗口到片段的映射关系，可用于评估样本间的依赖性。

---

## 245. VeriMA: Memory-Enhanced LLM Agents for Verilog Code Generation

**arXiv ID:** 2612.23601 | [PDF](https://arxiv.org/pdf/2612.23601v1)

**作者:** Zhao Yuxin `[一作]` (Singapore Management University), Cao Zhiguang `[通讯]` (Singapore Management University)

**关键词:** `Artificial Intelligence` `Generation` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

基于大语言模型的Verilog代码生成在减少人工硬件设计工作量方面展现出潜力，但现有的智能体系统在应对复杂的寄存器传输级（RTL）任务时仍存在困难，原因在于仿真反馈往往以原始错误信息的形式传递、修复过程缺乏对信号行为的充分依据，且迭代调试可能重复无效的修改。针对这些问题，本文提出了VeriMA，一个面向RTL生成的记忆增强型多智能体框架，其核心由路由感知的上下文编排、结构化证据反馈和作用域感知的记忆机制构成。该框架在分阶段的智能体工作流中对检索到的候选代码、设计知识、验证结果、波形轨迹以及历史尝试进行路由调度，将波形不匹配转化为语义证据以支持针对性修复，并划分循环级、任务级和跨任务级记忆以减少重复的无效修复。实验表明，VeriMA优于现有方法，在VerilogEval v2上达到99.4%的语法通过率和97.4%的功能通过率，在RTLLM v2上达到96.0%的语法通过率和88.0%的功能通过率。作者进一步将VeriMA组织为一个可复用的工具包，把核心的生成、优化、波形调试和记忆模块与面向具体基准的加载与评测接口相连接，从而支持在更贴近实际的RealBench任务上进行评估。

---

## 246. Beyond Voting: Learning Internal Correction from Answer Competition

**arXiv ID:** 2612.23653 | [PDF](https://arxiv.org/pdf/2612.23653v1)

**作者:** Xu Tang `[一作]` (Huazhong University of Science and Technology), Wenbing Tao `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Contrastive Learning` `Text`

本文研究了当对同一问题对大语言模型进行多次采样时所观察到的变异，是否能够揭示可复用的内部答案竞争机制，从而支持来自模型内部的自我纠正，而不仅仅是为事后投票或重排序提供候选答案。作者提出了均值分支对比纠正法（Mean Branch-Contrast Correction，MBCC），该方法将目标答案与竞争答案进行对比，在提示词末尾的末层残差状态处计算似然间隔对目标减竞争者的梯度，并将这些梯度在训练样本间聚合为一个固定的纠正方向。在推理阶段，MBCC 采用冻结的仅预填充干预方式：使用一个带钩子的提示预填充，并在冻结的五层窗口中的每一层施加一个小的相对加性更新，随后由十个带种子的续写复用由此得到的干预后提示缓存，且不进行任何解码步干预。在四个上下文接地数据集和三个模型上的实验表明，MBCC 始终能够提升 Pass@10，并显著优于严格匹配的端点激活差异（EAD）和基于探针的残差引导（PRS）基线。内部分析进一步揭示，目标答案与竞争答案在端点残差中形成了可辨识的分离，且提示词末尾末层残差状态处的目标减竞争者梯度，比单纯的端点残差差异为干预提供了更有效的信号。研究结果表明，由模型反复生成的竞争答案在与任务给定的目标答案配对时，能够产生一种可复用的任务内信号，用于内部纠正。

---

## 247. InDIM: Compact Encoders for Indian Languages

**arXiv ID:** 2612.23664 | [PDF](https://arxiv.org/pdf/2612.23664v1)

**作者:** Sudalai Rajkumar `[一作]` (CobuildX AI), Sairaam Varadarajan `[通讯]` (CobuildX AI)

**关键词:** `Computation and Language` `Computational Efficiency` `Compression` `Representation Learning` `Optimization` `Transformer` `Supervised Fine-Tuning` `Auto Encoder` `Text` `Benchmark`

大多数印度语系（Indic）编码器主要在原生文字文本上训练，并将大部分参数用于庞大的词表，然而印度语言文本实际上以原生文字、拉丁转写以及与英语混合的形式出现。为解决这一问题，作者提出了 InDIM-small——一个覆盖 12 种印度语言和英语的 3200 万参数编码器，它将专为原生文字、拉丁转写和混合文本设计的 12.8 万词条 Unigram 分词器与分解式 128 维嵌入相结合，从而在保持大词表的同时不增加成本。该模型由 mmBERT-small 初始化并在印度语言文本上进一步训练；在持续训练过程中，作者发现从初始模型继承的一个激活离群值不断增长，直至溢出 fp16 并损害 int8 推理，他们通过权重衰减、残差上限以及在学习率衰减阶段对 MLP 输入施加惩罚解决了该问题，且未造成损失上的代价。在跨 15 个基准的统一微调协议下，InDIM-small 从未明显逊于其 1.4 亿参数的母模型，在意图识别、槽填充和一项 PII（个人身份信息）基准上明显更优，并在 CPU 上运行速度快 2.7 倍。与同等规模的 IndicBERT v1 相比，它在 12 个基准中的 7 个上（跨三个随机种子）明显领先，在其余 5 个上持平。与规模更大的 2.78 亿至 3.07 亿参数编码器相比，它在 PII 检测、仇恨言论检测和命名实体识别上具有竞争力，在意图识别和槽填充上略逊于 IndicBERT v2，在情感分析上明显落后；与 2.78 亿参数的 IndicBERT v2 不同，它在 int8 量化下仍能保持准确率。模型、分词器、ONNX 导出文件以及四个微调任务模型均以 Apache-2.0 许可发布。

---

## 248. DP-Prefix: Differentially Private Prefix Cache Sharing on LLM Serving Systems

**arXiv ID:** 2612.23651 | [PDF](https://arxiv.org/pdf/2612.23651v1)

**作者:** Seokjin Hwang `[一作]` (Pennsylvania State University), Kiwan Maeng `[通讯]` (Pennsylvania State University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文研究了大语言模型服务系统中共享前缀缓存所带来的隐私脆弱性问题：缓存命中所导致的时序差异可能将一个用户的查询信息泄露给另一用户。现有防御方案要么将用户完全隔离，从而放弃了跨用户的缓存复用，要么依赖启发式方法而缺乏形式化的隐私保证。作者提出了DP-Prefix，一种面向共享前缀缓存的差分隐私准入机制，该机制基于稀疏直方图机制，用以限制通过共享缓存状态所泄露的关于任意单个查询或用户的信息，从而提供形式化的查询级或用户级差分隐私保证，并配套提出了若干针对前缀缓存管理的优化策略，以提升在准入机制所暴露的含噪且受限信号下的效用。与隔离查询或用户的方案相比，即使在ε=1、δ=N^{-1.1}的强隐私设置下，DP-Prefix仍能将缓存利用率提升、并将首词元生成时间缩短最多31.61倍；与不受限制的前缀共享相比，它在提供形式化隐私保证的同时平均保留了78%的缓存命中率。作者进一步证明，即使攻击者完全掌握前缀缓存状态，也无法推断出超出差分隐私保证所允许范围的隐私信息。

---

## 249. Synthesizing Congenital Heart Anatomies by Structure-Wise Shape Interpolation

**arXiv ID:** 2612.23652 | [PDF](https://arxiv.org/pdf/2612.23652v1)

**作者:** Carmen Giaccotto `[一作]` (Politecnico di Milano), Luc Duong `[通讯]` (École de technologie supérieure)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Data Synthesis` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Mesh` `Biomedical Data` `Magnetic Resonance Imaging`

在三维心血管磁共振（CMR）影像中，先天性心脏病（CHD）的全心脏精确分割尤为困难，因为该类疾病的解剖变异度大且标注数据稀缺；HVSMR-2.0是首个带有先天性心脏病全心脏标注的公开CMR数据集，但仅包含60个容积数据。为解决这一数据稀缺问题，作者提出了一种通过逐结构形状插值来生成与CMR容积配对的合成真值全心脏标签图的方法。真值标签图被表示为八个心脏结构的网格，每个结构均由其平滑符号距离场提取而来；新的标签图通过对具有相似临床标签的患者之间的成对心脏结构进行插值生成，在此过程中利用函数映射（functional maps）将目标结构对齐并缩放至源结构以匹配形状。随后，一个接触引导的重组合步骤可恢复源解剖结构间的接触关系，防止非接触结构之间出现不合理的相交，并利用解剖图谱对结构位置进行正则化；之后，源CMR容积与真值标签由一个源自这些解剖变化的单一可逆形变场完成扭曲变换。在HVSMR-2.0上的评估表明，该方法生成的心脏其形状描述符与真实患者大体一致。将合成样本加入真实训练数据后，可提升nnU-Net对轻中度病例以及大血管的分割性能；而仅使用合成样本时，其性能接近但尚未完全达到真实数据的效果，这表明逐结构形状插值能够生成合理的先天性心脏解剖形态，是一种有效的数据增强形式。

---

## 250. SCALPEL: a SCoped Action-Level Patching and Evaluation Loop for Robot Code Policies

**arXiv ID:** 2612.23648 | [PDF](https://arxiv.org/pdf/2612.23648v1)

**作者:** Yihua Ren `[一作]` (Independent Researcher), Lejia Sun `[通讯]` (Xidian University)

**关键词:** `Robotics` `Robotic Intelligence` `AI Code Assistant` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text` `Benchmark`

机器人代码策略在部署后需要持续修复，但在真实机器人上进行验证代价高昂，因为每次检查都会占用机器人时间。作者观察到，整体程序级的精化会破坏代码策略的局部性优势：在 LIBERO 仿真实验中，73.3% 的修改改动了并非出错的那个函数，46.7% 的修改破坏了此前已通过的用例，而验证环节占精化总时间的 73.1%。为解决这一问题，作者提出 SCALPEL（作用域受限的动作级修补与评估循环），它只修复负有责任的那个动作函数，将补丁约束在明确的物理适用条件之内，并通过检查该动作的输出是否满足下一个动作的进入条件来仅验证被修改的动作，在测试当前失败用例的同时结合一个风险引导的历史成功用例子集进行验证，且全程冻结所有模型权重。将该方法应用于三种代码策略精化系统，并在 LIBERO、LIBERO-PRO 和 RoboDojo 三个仿真基准上进行评估，SCALPEL 在全部九个设置中将平均迭代时间降低了 12.0%–58.1%，并在其中八个设置中将任务成功率提升了最多 9.3 个百分点；例如，在 LIBERO 上使用 COAP 时，迭代时间从 289.0 分钟降至 121.2 分钟，相对降低 58.1%。结果表明，使验证范围与改动范围相匹配，无需任何模型重训练即可降低更新代码策略的成本。

---

## 251. Tight and Improved Approximations for Parity-Constrained Weighted k-Center and k-Supplier

**arXiv ID:** 2612.23644 | [PDF](https://arxiv.org/pdf/2612.23644v1)

**作者:** Vacharapat Mettanant `[一作]` `[通讯]` (Kasetsart University), Vacharapat Mettanant (Kasetsart University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文研究带奇偶约束的加权k-center问题：给定一个度量空间，其中每个顶点带有一个非负权重和一个奇偶性要求（奇、偶或无），目标是开启总权重不超过预算k的中心，并将每个顶点指派到某个已开启的中心，使得每个已开启中心所接收的顶点数与其要求的奇偶性相符，同时最小化最大指派距离。此前该问题最好的近似比为7，由Li（Discrete Optimization, 2026）给出，改进了Xia、Han和Mei earlier的10-近似结果；对于Kim、Shin和An提出的无权版本，已知存在6-近似。作者针对加权奇偶约束k-center问题给出了3-近似算法，并证明除非P=NP，该比值是最优的——即使所有顶点都带偶约束时亦然——且该比值与无奇偶约束的标准加权k-center问题的最优可能比值一致。作者还为奇偶约束加权k-supplier问题给出了5-近似算法，改进了加权版本（Li）和无权版本（Xia、Han、Mei）此前已知的9-近似比。这些改进算法保留了Li的奇偶性感知的中心选择方式，但修改了针对奇偶性违背的修复机制：以贪心方式选取代表顶点，并通过在生成这些代表顶点的树上沿短距离移动单个顶点来修正奇偶性。

---

## 252. Dual Teacher On-Policy Correction for Multi-Image Fine-Tuning

**arXiv ID:** 2612.23617 | [PDF](https://arxiv.org/pdf/2612.23617v1)

**作者:** Yu Li `[一作]` (Tsinghua University), Zheng Li `[通讯]` (JD.com)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Data Synthesis` `Transformer` `Supervised Fine-Tuning` `Diffusion model` `Image` `Multimodality`

视觉叙事与商品展示需要一组连贯的图像，以在多样场景和视角下保持主体身份的一致性，但从单图生成器中独立采样往往会导致身份漂移和跨输出一致性差的问题。为解决这一问题，作者提出了SFT-OPD框架，通过联合去噪使预训练图像生成器能够产出多张输出。该方法首先在高质量真实图像组上进行监督微调（SFT）以学习跨图像依赖关系，并采用参考丢弃机制促进各含噪输出之间的信息交换，同时选择合适的参考RoPE偏移量，在保持参考保真度的同时减少位置偏差。由于多图SFT可能使模型偏离其预训练的单图分布并削弱基础能力，该框架进一步引入双教师同策略蒸馏（OPD），将冻结的单图基础教师的生成先验与由SFT初始化的、不断演进的多图教师的一致性知识相结合，两个教师均在同一学生生成状态上提供依赖于噪声的监督信号。在人类参考和物体参考基准上使用Qwen-Image-Edit-2511和Qwen-Image-2.1进行的实验表明，该方法在提升跨输出一致性的同时，较好地保留了基础模型的基础能力。

---

## 253. RelGraph-Judge: Verifying Inter-Claim Relations for Long-Form Factuality Evaluation

**arXiv ID:** 2612.23642 | [PDF](https://arxiv.org/pdf/2612.23642v1)

**作者:** Shubo Zhang `[一作]` (Chinese University of Hong Kong), Kam-Fai Wong `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Computation and Language` `Computational Efficiency` `Retrieval` `Graph Neural Network` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

大语言模型生成的长篇回答虽然流畅，却常常包含事实性错误，而现有的事实性评估方法通常将回答分解为原子化断言，并针对检索到的证据逐一独立验证，这种策略能够发现个别错误事实，却无法识别那些各自都有证据支持、但彼此之间关联错误的情形——作者将其称为关系型幻觉。为弥补这一空白，RelGraph-Judge 将回答表示为由片段锚定断言及其显式关系构成的类型化图，涵盖因果、时序、同一性等七种可验证的关系类型，并把每个关系转换为自包含命题，从而能够区分断言错误与关系错误。一个图引导的调度器通过优先处理高度连接的单元、并在覆盖度检查器确认目标命题已获得充分信息时跨相关单元复用证据来控制检索开销，否则回退到新的检索。在匹配骨干模型的条件下，于四个互补的事实性基准上进行评估，其中关系预测在自然生成回答的人工标注子集上接受审核，效率则在单独的 LongFact 数据集上分析，结果表明：RelGraph-Judge 在 FaStFact-Bench 上相对于人工 F1@K' 的得分 MAE 为 1.07 分，在 RelPerturb 上的成对准确率为 84.29%；同时，覆盖度约束下的证据复用相比为每个单元独立检索减少了 27.90% 的检索查询，且质量未出现统计学显著的下降。这些结果表明，显式的关系验证能够在有效控制额外成本的同时提升事实性评估效果。

---

## 254. STAR-EEG: Sparse-to-Dense Topology-Aware Residual Learning for EEG Reconstruction

**arXiv ID:** 2612.23663 | [PDF](https://arxiv.org/pdf/2612.23663v1)

**作者:** Hongyu Lin `[一作]` (Xiamen University), Juncong Lin `[通讯]` (Xiamen University)

**关键词:** `Machine Learning` `Restoration` `Computational Efficiency` `Graph Neural Network` `Biomedical Data` `Time Series` `Graph`

本研究针对从稀疏导联组合重建稠密头皮脑电信号这一难题展开探讨——当观测到的电极数量较少时，该问题呈欠定性。作者提出STAR-EEG，一种拓扑引导的先验-残差框架：该框架首先生成一个显式的粗估计（在中等稀疏度下利用电极几何结构，在较高缺失率下利用训练所得的通道统计量），随后应用图-时序残差细化网络以捕捉跨多个空间范围和时间尺度的结构，同时精确保留已观测通道的数值。在SEED-IV数据集上，采用五随机种子固定划分基准以及覆盖15名被试的五折被试不重叠交叉验证进行评估，结果显示：当从8个观测电极重建62个通道时，STAR-EEG的全导联归一化均方误差均值为0.2542，显著优于图拉普拉斯插值法的0.4461。在被试不重叠的评估条件下，残差细化在四倍上采样时对全部15名被试、在八倍上采样时对15名中的14名被试，均降低了缺失通道相对于匹配岭回归先验的误差。作者通过频谱分析、头皮地形图分析以及冻结解码器分析来评估信息保留情况；批量为1的推理在RTX 4090上仅需4.91–7.81毫秒，表明该框架在固定导联组合的脑电重建及情绪信息保留方面兼具有效性与计算高效性。

---

## 255. CrossDICE: Cross-Domain Offline Reinforcement Learning via Stationary Distribution Correction Estimation

**arXiv ID:** 2612.23656 | [PDF](https://arxiv.org/pdf/2612.23656v1)

**作者:** Quang Anh Pham `[一作]` (Singapore Management University), Akshat Kumar `[通讯]` (Singapore Management University)

**关键词:** `Machine Learning` `Domain Adaptation` `Optimization` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本文研究了跨域离线强化学习所面临的挑战：将具有不同状态转移动力学的源域数据与数据有限目标域的数据直接合并，会引入有偏的贝尔曼更新和负迁移问题。现有方法通常通过奖励修正或源域数据筛选来处理这一挑战，但这些修正机制往往与底层离线强化学习目标相互脱节地单独设计。作者提出了CrossDICE，这是一种具有原则性的形式化方法，它通过将问题表述为贝尔曼流约束下对状态-动作访问分布的优化，进而推导等价的反对偶形式，从而直接从目标域离线强化学习目标出发导出奖励修正与数据修正。这一重新表述使得在源域和目标域数据集上进行样本内价值学习成为可能，引入了针对源域与目标域访问分布不匹配的闭式奖励修正项，并提供了转移密度比权重，用以将源域的贝尔曼回传修正至其目标域对应形式，从而产生与目标域目标直接对齐的软性修正，而非彼此解耦的惩罚项或硬性筛选。在广泛的跨域基准任务上的大量实验表明，CrossDICE的性能优于当前最先进的方法。

---

## 256. An Empirical Study of the Nuances in Probe Design for Reward Hacking Monitoring in RL

**arXiv ID:** 2612.23605 | [PDF](https://arxiv.org/pdf/2612.23605v1)

**作者:** Siddharth Gadepalli `[一作]`, Arnav Mahajan `[通讯]`

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Anomaly Detection` `Hyperparameter Search` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

这项实证研究考察了探针设计选择如何影响利用检测探针监测和抑制大语言模型强化学习微调中奖励欺骗（reward hacking）的有效性。已有研究表明，采用短视奖励策略的强化学习微调会诱发奖励欺骗，而训练用于识别不诚实内部激活漂移的探针可在训练过程中充当惩罚机制；然而，探针的训练数据源对其约束能力具有决定性影响。作者在MBPP-Honeypot环境中开展了涵盖144次运行的基于GRPO的强化学习微调实验，交叉考察了模型系列、探针类型（线性探针与结构化探针）、放置位置、训练数据集以及放置深度等变量。在达到200步的48次运行中，使用目标策略自身未受探测的任务轨迹进行训练的探针（属于域内且同策略，但这两种属性在本实验设计中无法分离）所获得的最终欺骗率为9.1%–38.5%；而在以通用奖励欺骗文本和多样化欺骗文本作为训练数据的96次运行中，有50次出现崩溃——其中47次提前终止，仅3次达到200步且最终欺骗率高达63%–77%。对于使用域外数据训练的探针，其结果取决于被微调的模型，而对于基于奖励欺骗文本训练的探针在Qwen系列模型上的表现，还取决于探针的放置位置；探针训练数据与被微调模型是区分成功与失败运行的主要方差来源。值得注意的是，结构化探针抑制奖励欺骗的频率并未高于简单的线性探针，尽管在两者均失效时，结构化探针往往失效得更晚，但该差异并不显著。作者据此得出结论：探针设计具有任务特异性，需要通过细致的实验与筛选来确定方案，而不存在普适通用的做法。

---

## 257. CATAMI-aligned benchmark and vision-language foundation models for benthic image analysis

**arXiv ID:** 2612.23650 | [PDF](https://arxiv.org/pdf/2612.23650v1)

**作者:** Bingqing Zhang `[一作]` (The University of Queensland), Jiajun Liu `[通讯]` (The University of Queensland)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Detection` `Segmentation` `Data-Centric Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

底栖生物调查生成图像的速度远超专家标注速度，这促使人们采用共享分类体系（如CATAMI）下的自动化标注，以保证记录的可比性。视觉-语言模型有望成为统一的标注器，但缺乏对CATAMI的适配能力，而公开数据集因标签不兼容且缺少礁区监测目标而无法提供这种适配。为解决这一问题，作者提出了Benthic-VLBench基准，涵盖六类图像-问题任务、来自六个来源的38,146张场景隔离图像，将其中五个公开来源对齐至CATAMI，并贡献了ReefVitals数据集，提供关于珊瑚病害、长棘海星及常规调查样点的专家标注。在Benthic-VLBench上微调四个开放权重模型后得到BenthicSage，在底栖覆盖度、栖息地和珊瑚健康任务上以远低于专有模型的推理成本超越后者14至51个百分点，表明仅靠提示无法替代领域专用训练。在未见过站位上，BenthicSage对多数主要底栖类群的覆盖度估计与调查结果高度吻合，但稀有生长形态和小型动物仍具挑战。作者将这些资源作为面向底栖生物监测项目的可扩展基准与开放标注模型予以发布。

---

## 258. Betting on Truth: Shaping LLM Metacognitive Confidence through Game-Theoretic Incentives and Batch Contrast

**arXiv ID:** 2612.23649 | [PDF](https://arxiv.org/pdf/2612.23649v1)

**作者:** Hang Gao `[一作]` (Rutgers University), Dimitris N. Metaxas `[通讯]` (Rutgers University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Contrastive Learning` `Text` `Benchmark`

大语言模型内部可能存在与答案正确性相关的信号，但这些信号未必能通过口头化的置信度得到忠实表达。本文主张，大模型的元认知不应仅被视为一种内在的模型能力，还应被视为由外部规则、激励和交互情境所塑造的一种被激发的行为，并据此将置信度激发形式化为一个博弈论式的机制设计问题。基于经典的恰当评分（proper scoring）原则，作者提出了一种无需训练的"正确性增强型布里尔（Brier）收益"协议，用以显式传达答案正确与否以及置信度误报的后果；对于理想的期望收益最大化者而言，其规范最优解对应于针对每个答案如实报告概率。作者进一步提出了批量对比激发方法，即同时呈现多个问题并提供一个局部参照集，以便就知识熟悉度、歧义性、推理复杂度以及潜在错误来源进行比较。在四个基准测试、五个开源权重及专有大模型上的评估结果表明，显式的评分激励与批量对比能够改善置信度校准、正确与错误答案的区分度以及高置信度可靠性，且对更强的模型和较有挑战性的事实性任务带来更为一致的收益。这些发现表明，设计得当的外部机制有助于在不更新参数、也不访问模型内部结构的情况下，将潜在的不确定性信号转化为更可靠的元认知行为。

---

## 259. SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs

**arXiv ID:** 2612.23635 | [PDF](https://arxiv.org/pdf/2612.23635v1)

**作者:** Haozhe Zhang `[一作]` (Trine University), Zining Yin `[通讯]` (Columbia University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

技能文件（SKILL.md）通常能提升通过率，但单一环境的基准测试无法区分"经验证的有效适用"与"盲目遵循"。为解决这一问题，本文提出了 SkillSkepticBench，它包含 35 组反事实任务对，在适用与不适用工作区之间保持指令和技能逐字节一致；其中研究 2 和研究 3 在 25 组未经编辑的任务对上评估了 DeepSeek-v4.1-Flash 与 Claude-Haiku-4.5。预注册的主要假设——即零泄漏探测在不适用环境中优于执行脚手架——未获证实：Haiku 表现出 +12.0 个百分点的优势（p_Holm = 0.0625），而 DeepSeek 表现出 −8.0 个百分点的差异（p_Holm = 0.3335），一项包含 1,200 个回合、控制并发量的重复实验与这些不显著结果一致。在预先设定的次要分析中，不适用环境下的单独性能下降均不显著；DeepSeek 的脚手架增益（+16.0 个百分点，名义 p = 0.0039）在重复实验中再次出现，而 Haiku 的 +28.0 个百分点技能与环境交互效应（名义 p = 0.023）在重新估计后降至 +13.3 个百分点并变得不显著。此外，研究 2 发现的协同效应在修复序列化与预算报告缺陷后未能复现，这凸显了对智能体消融实验进行缺陷审查与预注册的必要性。

---

## 260. Knowing How Far Is Not Knowing Which Way: Robotics Progress Ranking Model for Test-Time Steering

**arXiv ID:** 2612.23627 | [PDF](https://arxiv.org/pdf/2612.23627v1)

**作者:** Wenqi Wang `[一作]` (Boston University), Boqing Gong `[通讯]` (Boston University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Image` `Video` `Multimodality` `Benchmark`

生成式机器人策略尽管在操作任务上表现优异，但在测试阶段仍易受细微采样偏差的影响，这些偏差会不断累积并最终导致任务失败。测试时引导方法通过在模拟器或世界模型中展开候选动作序列、并利用进度模型对预测的未来进行打分，从而无需重新训练即可缓解此类错误，但其中存在一个根本性的粒度失配问题：现有的进度模型大多只能估计全局轨迹的推进程度，却难以在从共享历史状态分叉出的局部候选轨迹之间进行有效区分。为解决这一问题，作者提出了机器人进度排序模型（RoboPRM），这是一个与架构无关的框架，通过使训练过程与测试时行为相对齐——即从中间示教状态出发进行分支，并在多个尺度上对动作施加扰动以合成反事实轨迹，再利用模拟器子目标结果进行标注——从而将全局进度估计与细粒度的局部候选排序统一起来。该方法在视觉-语言模型和轻量级视频潜变量Q-Former上均得到验证。RoboPRM在LIBERO上将局部排序准确率较现有最优进度模型提升了15.7个百分点，并且作为一种即插即用的打分器，可将多种策略在LIBERO、LIBERO-Plus和RoboTwin 2.0上的闭环成功率最高提升7.2个百分点。

---

## 261. Finding scientific opportunities for artificial intelligence

**arXiv ID:** 2612.23625 | [PDF](https://arxiv.org/pdf/2612.23625v1)

**作者:** Zhongxiang Sun `[一作]` (Renmin University of China), Ji-Rong Wen `[通讯]` (Renmin University of China)

**关键词:** `Artificial Intelligence` `Optimization` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text`

本文聚焦于识别人工智能在何处能够进一步推动科学知识进步这一挑战，指出当前AI的进展主要源于完成预先设定的任务，而非通过系统性地发现新的科学机会。作者开发了一种名为"AI科学导航器"（AI Science Navigator）的工具，用于从科学文献中识别研究机会。在涵盖24个领域的24,349条问题记录中，多数研究计划优先考虑建立用于学习和验证的条件。在符合作者设定的AI就绪标准且此前AI进展有限的5,261条记录中，当综合考虑各类科学方法时，有47.2%的问题展现出实质性进展，这表明许多此前被认为不适用于AI的问题实际上能够从中受益。文献支持的多数AI方案针对的是具体的科学子目标，而非宽泛的研究目标。由AI科学导航器整合的任务特定证据提升了对模型生成研究计划的评价，而从其候选清单中选取的四个问题所开展的研究也带来了可测量的性能提升。作者将其方法定位为：在AI驱动的科学发现中，使科学目标选择成为系统化、基于证据的一步。

---

## 262. A Gated MLP Is a Mixture of Rank-1 Experts

**arXiv ID:** 2612.23584 | [PDF](https://arxiv.org/pdf/2612.23584v1)

**作者:** Brandon Hsu `[一作]` `[通讯]` (University of California, San Diego), Brandon Hsu (University of California, San Diego)

**关键词:** `Machine Learning` `Computational Efficiency` `Explainability and Interpretability` `Mixture of Experts`

本文表明，门控MLP与专家混合（MoE）层——现代AI模型的两种标准组件——之间的关联比通常认为的更为紧密。具体而言，作者证明了一个隐藏宽度为 m 的门控MLP在功能上等价于一个拥有 m 个秩-1（rank-1）专家的MoE，且该MoE的路由器使用与门控MLP相同的门控函数，这一等价关系对任意激活函数以及top-k路由均成立。反之，若MoE的专家本身是门控MLP，则其计算可由单个宽门控MLP加一个路由器完成。作者据此得出结论：门控MLP与MoE层在实践中的差异因此只是一个设计选择问题，即每个专家的表达能力强弱以及门控函数的稀疏程度如何设定。

---

## 263. Super Visual Mimic: Learning Perceptive Humanoid Control in Hours

**arXiv ID:** 2612.23596 | [PDF](https://arxiv.org/pdf/2612.23596v1)

**作者:** Yilang Liu `[一作]` (Yale University), Ian Abraham `[通讯]` (Yale University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Reinforcement Learning` `World Model` `Image`

本文研究了训练通用人形机器人感知控制器所面临的挑战：尽管基于模型的整体控制近期取得进展，但此类训练仍计算开销高昂，且通常需要多阶段训练流程。作者提出了 Super Visual Mimic，一个高效的基于模型的框架，它通过学习环境感知的可微世界模型，并联合优化一个共享运动解码器的特权动作跟踪器与视觉策略，从而在单阶段内完成面向复杂地形的图像条件人形控制器训练。在具有挑战性的跑酷任务上，该方法所需训练时间不足 2 个 GPU 小时，即可超越训练耗时 41 个 GPU 小时的 PHP 基线；而在单块 GPU 上训练 7 小时后，它便能学到一个通用的感知控制器，可执行多种高动态整体动作。据报告，所学策略可泛化到未见过的地形，无需独立的动作生成器即可自主选择并组合运动技能，并且能够零样本迁移到多个物理仿真器中。

---

## 264. RSI-Index: Large-Scale Evaluation Infrastructure for Recursive Self-Improvement

**arXiv ID:** 2612.23623 | [PDF](https://arxiv.org/pdf/2612.23623v1)

**作者:** Kaizhi Xu `[一作]`, Jiabin Tang `[通讯]`

**关键词:** `Artificial Intelligence` `Benchmark` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文针对长时程研究与工程任务中基础模型智能体难以比较的问题——此类任务需要在数小时的执行过程中不断构建、测量和修正候选解决方案，而这正是递归自我改进（RSI）的核心要素——提出了RSI-Index，一个由Novix-Infra驱动的、持续演进且带版本管理的评测指数；Novix-Infra是作者自主研究平台Novix的执行基础设施，它通过可组合的运行时覆盖层并发运行异构的CPU与GPU任务包，并在与研究相隔离的独立容器中对冻结的提交进行评分。首个发布版本RSI-Index v1.0.0从五大类别的13个基准中汇集了104项长时程任务，并统一到难度加权的0–100分制上。在对七个前沿模型的728次运行中，作者报告称：Opus 5.5（60.89）与Sonnet 5.5（60.75）在权重稳定的排名中领先，但该排名掩盖了各单项基准之间30至50分的巨大差异；更大的时间与推理投入预算仅带来有限的平均分提升，却会改变领先模型的归属；而隔离式验证消除了观察到的参考答案泄漏问题，同时研究轨迹揭示出隐藏在相同最终分数背后的方法论差异。作者将RSI-Index与Novix-Infra定位为一个开放、持续维护的基准与执行骨干，用于在模型与任务不断演进的过程中衡量前沿的RSI能力。

---

## 265. Agency of Expression: Labeling of Human and AI Speakers in Online Environments

**arXiv ID:** 2612.23580 | [PDF](https://arxiv.org/pdf/2612.23580v1)

**作者:** Gowri S. Swamy `[一作]` (University of California, Berkeley), Coye Cheshire `[通讯]` (University of California, Berkeley)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Text`

本研究考察了作者身份——即信息发布者是人类还是人工智能——如何影响公众对网络环境中错误信息及其治理的态度。研究采用预注册的调查实验方法，招募450名美国受访者，向参与者展示经过预先测试的、由人工智能生成的错误信息文本，并将其分别标注为人类作者或人工智能作者所作。结果显示，参与者显著更不愿意将表达的主体性（agency）赋予人工智能作者，且这一效应在不同年龄群体和党派倾向群体中均保持一致。尽管受访者总体上倾向于支持表达自由，并且无论内容归属如何均希望披露作者身份，但作者标签仍实质性地影响了他们对内容治理方式的偏好：当内容被标注为人工智能生成时，其被认可应予删除的可能性最高；而当内容被标注为人类创作时，其最有可能被保留而不受干预。这些发现表明，对人工智能作者身份的感知会实质性地塑造人们在人工智能介导的信息环境中对表达、内容治理和公共治理的判断。

---

## 266. Construct3R: Constructivist Perception for Long-Sequence 3D Reconstruction

**arXiv ID:** 2612.23658 | [PDF](https://arxiv.org/pdf/2612.23658v1)

**作者:** Jing Gao `[一作]` (Institute of Information Science, Beijing Jiaotong University), Yao Zhao `[通讯]` (Institute of Information Science, Beijing Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Optimization` `Representation Learning` `Simultaneous Localization and Mapping` `Image` `Video` `Point Cloud` `Sequential`

受建构主义知觉理论的启发——该理论认为人类对空间的理解是将当前观察与已有经验相整合的过程——本文提出了Construct3R，一种用于长序列三维重建的方法，能够逐步构建并利用对空间结构的理解。该方法通过累积来自局部观察的可辨识空间记忆来构建结构化的记忆图谱，并在相邻及重访的子序列之间，于新接收的观察与已累积的记忆之间建立可靠的空间关联。这些关联用于优化全局场景几何与相机位姿，而优化后的重建结果又反过来持续更新记忆图谱，形成相互增强的循环。在相机位姿估计、点云重建以及下游空间推理任务上的实验表明，Construct3R取得了与现有基线方法相当的性能，验证了受建构主义启发的空间记忆机制在长序列三维重建及更广泛的空间理解任务中的有效性。

---

## 267. ConformalEDA: Coverage-Guaranteed ML Predictors and Risk-Controlled Decisions in the Physical Design Flow

**arXiv ID:** 2612.23665 | [PDF](https://arxiv.org/pdf/2612.23665v1)

**作者:** Jeffery Wu `[一作]` `[通讯]`, Jeffery Wu

**关键词:** `Hardware Architecture` `Classification` `Anomaly Detection` `Optimization` `Graph` `Tabular` `Benchmark`

本文研究的问题在于：已学习的物理设计预测器通常仅以准确率进行评估，而下游物理设计流程是基于预测器并经由具有一定错误率的决策来发挥作用的，这些错误率需要被纳入预算加以控制；同时，现有的共形预测与风险控制方法虽能提供有限样本保证，却要求样本单元可交换，而物理设计数据并不天然具备这一性质。作者指出三个结构性障碍：其一，样本形成精确重复的簇（在 CircuitNet-N14 上，对高容量回归器进行样本级校准，对新布局仅获得 0.505 的覆盖率，而非名义上的 0.90，接近 0.480 的泄漏下界）；其二，设计族数量稀少，因此基于 K 个可交换未见族的族级最大值规则只能以最高 K/(K+1) 的置信度认证一个新族，且只有在留出设计上重新校准才能恢复区间覆盖率；其三，标签是分布而非点值，因为在十四个 OpenROAD 设计上进行 ±0.5% 时钟周期扰动时，最差负裕量的标准差是周期标准差的 1.1–9.2 倍。针对标签分布问题，作者定义了 (τ, α) 标签分布覆盖率，并提出一种多次抽样校准流程；在使用两个无参数预测器、每个设计以 16 次扰动运行进行校准后，该方法可为与校准集可交换的新设计认证 (0.75, 0.1) 的覆盖率，而在运行均值上校准则仅在 14 个留出设计中的 7 个上使裕量覆盖率达到 0.75。在 43,200 次随机种子布线运行上，多次抽样方法在所有计数基准下均达到目标，而单次抽样校准在单元仅含一个输入时低于目标，按抽样平均校准则在所有基准下均失败。将该方法应用于物理设计任务时，ConformalEDA 在 CircuitNet-N14 上将拥塞热点的每设计假负率保持在 0.091，并在一个研究流程中将假中止率保持在 0.088，二者均处于 0.1 的预算之内。

---

## 268. Studying and Benchmarking Automated Test Generation for SQL

**arXiv ID:** 2612.23632 | [PDF](https://arxiv.org/pdf/2612.23632v1)

**作者:** Xiaohui Wang `[一作]` (University of Waterloo), Sarah Sajedi `[通讯]` (ERA Environmental Management Solutions)

**关键词:** `Software Engineering` `AI Code Assistant` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

本文研究了SQL例程自动化单元测试生成这一难题——测试必须重建模式上下文、数据库状态、依赖关系、副作用及执行前提条件，与传统编程语言相比，其测试工作尤为耗费人力。作者在四个开源SQL项目及来自A公司的一个工业项目中，对基于大语言模型的SQL测试生成开展了实证研究，结果显示：在开源对象上，一次性生成在2470个测试用例中成功1236个（50.0%），而基于智能体的生成将其提升至2450个用例中的1762个（71.9%）。工业项目的难度显著更高：一次性生成仅在427个测试用例中成功103个（24.1%），基于智能体的生成达到430个用例中的222个（51.6%）。通过对工业场景中未成功例程的分析，作者归纳出六大挑战类别——隐藏依赖、有状态数据与副作用、运行时构造的上下文、事务与测试隔离交互、环境耦合逻辑以及非平凡的行为预言（oracle），表明工业级SQL测试生成需要重建数据库状态、对象依赖、执行条件和复杂的行为契约，而这些在开源项目中往往表现不足。基于上述发现，本文提出了一个由分类体系引导的基准BenchWWI，它用工业风格的挑战特征对开源SQL例程进行增强，包含源自46个WWI种子的90个经过验证的变体，覆盖全部六类已识别的挑战类别。

---

## 269. Evidence-Bottleneck Agent for Psychiatric Diagnosis: Measuring and Restricting What Moves the Decision

**arXiv ID:** 2612.23655 | [PDF](https://arxiv.org/pdf/2612.23655v1)

**作者:** Jian Sun `[一作]` (Wuhu Hospital of Anding Hospital), Bowen Wang `[通讯]` (SANKEN, Osaka University)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

大型语言模型在精神科诊断中的应用日益受到关注，但仅凭准确率无法揭示诊断结论究竟建立在何种依据之上，因为患者的叙述将症状及其病程等临床证据与自我诊断标签、情绪表达以及无关细节混杂在一起。作者提出了一种安慰剂对照式审计方法，可在统一尺度上量化各类信息的影响，并将每一次针对性编辑与一次对照编辑相配对，以消除编辑行为本身带来的效应。在十个模型上，患者自行给出的诊断名称是最强的非临床影响因素，其作用往往超过单个诊断标准，而在控制编辑效应后，情绪表达的影响甚微；所报告的症状内容比症状持续时间更为重要。指令提示、诊断标准清单以及现有的诊断智能体均无法消除自我诊断标签的影响，因为其决策模型仍会阅读完整叙述。为解决这一问题，作者提出了"证据瓶颈智能体"（Evidence-Bottleneck Agent），它逐句抽取带类型标注的笔记，将每条笔记与其来源相链接，并仅将由此生成的证据记录提供给决策模型。在 MentalBench、LingxiDiag 和 E-DAIC 上，该智能体降低了自我诊断标签和无关语句的影响。在 MentalBench 上针对四种阅读模型，错误自我诊断标签的影响从 1.62–3.60 降至 0.00–0.18 个对数几率单位，同时病程敏感性和准确率有所提升。两位精神科医师判定超过 91% 的笔记准确，且标准判断与其自身判断一致。作者得出结论：限制决策模型所阅读的内容比指示其忽略某些内容更为有效，且证据记录使临床医生能够核查每项诊断所依据的信息。代码已公开发布。

---

## 270. DeciDB: In-Database Processing of Decision Queries

**arXiv ID:** 2612.23612 | [PDF](https://arxiv.org/pdf/2612.23612v1)

**作者:** Anh L. Mai `[一作]`, Alexandra Meliou `[通讯]`

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Explainability and Interpretability` `Data-Centric Learning` `Tabular`

本文提出了DeciDB——一个内置约束优化能力的数据库系统及其SQL扩展语言DeciQL，旨在表达决策支持场景（如应急响应）以及常见数据管理任务（如数据清洗）中出现的各类优化问题。在DeciDB中，决策变量被视为一等关系值，使得查询能够在数据定义的分组与序列之上，将多个独立类型的决策连同约束与目标一并表达出来，并使约束优化能够与关系算子组合，从而让求解结果直接进入后续的SQL处理流程。该语言的设计是对作者此前关于包查询（package query）工作的推广，所产生的优化查询比其他语言尝试都要显著简洁。查询引擎基于DuckDB实现，对关系计算与数学规划（MP）处理进行联合优化：对于所支持的问题类别，关系重写仅借助关系运算即可计算出最优分配，完全避免构建和求解数学规划；而对于其他情形，引擎会自动生成底层的数学规划，将其发送给后端求解器，再把解映射回输出关系。基于适配器的架构使DeciDB能够面向多种后端求解器，并确保所生成的数学规划能充分利用所选求解器的能力；该系统还提供了对优化查询结果进行解释并给出修复建议的新颖支持。作者将DeciDB的初始原型定位为迈向规范性分析（prescriptive analytics）民主化、并为广泛的数据管理任务提供统一框架的一步。

---

## 271. Rigid Positional Encoding for Multi-View Transformers

**arXiv ID:** 2612.23668 | [PDF](https://arxiv.org/pdf/2612.23668v1)

**作者:** Shengbin Guo `[一作]` (Nanjing University), Qi Fan `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Computational Efficiency` `Transformer` `Image`

多视图学习任务通常需要编码图像块之间的三维空间关系，但现有方法往往依赖图像平面坐标，或将几何变换限制为齐次矩阵，从而限制了位置编码的表达能力。为解决这一问题，作者提出了刚性位置编码（RigidPE）：该方法将每个词元（token）视为具有 SE(3) 位姿的刚体，并利用一般矩阵表示来编码特征通道。词元位姿由相机几何与图像块射线确定，独立的词元变换可在注意力分数与值聚合中给出精确的相对几何关系，同时保持对全局参考系的不变性以及线性的编码开销。作者进一步刻画了一类忠实且不可分解的表示，其具有线性的平移依赖性，并验证了一般编码相较于齐次矩阵的优势。在多个任务上的实验表明，RigidPE 能够跨不同架构提升性能，且相比基于查询视图投影的方法具有更优的运行时间与内存扩展性。

---

## 272. End-to-End Condition Monitoring of a VFD-Driven Induction Motor Using Commercial IO-Link Vibration Sensors and a 1D Convolutional Neural Network

**arXiv ID:** 2612.23637 | [PDF](https://arxiv.org/pdf/2612.23637v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Computational Efficiency` `Convolutional Neural Network` `Time Series`

本研究基于商用硬件开发并对端到端的变频器（VFD）感应电机运行工况监测流水线进行了压力测试，具体使用空载的 Baldor-Reliance IDNM3538 三相电机，配备两个 IO-Link 三轴振动传感器（Balluff BCM R15E/R16E）以及一个 Balluff 状态监测工具包网关，通过 REST 和 MQTT 以 1 Hz 频率流式传输三轴加速度均方根值。采用包含 12,591 个参数的有监督一维卷积神经网络，在 4 样本滑动窗口上训练，在按时间顺序留出的测试段（覆盖 15 种转速，5–50 Hz）上取得 95.3% 的测试准确率（加权 F1 = 0.951），5 折交叉验证结果为 95.3% ± 0.9%；在树莓派 5 上进行推理的平均耗时为 6.61 毫秒（最大 11.73 毫秒）。一条 3 秒的设定点不一致持续性规则可抑制孤立错误，最终仅残留 5 次稳态误报，其中 3 次源于 49/50 Hz 的重叠。在主机笔记本电脑上进行的实时 MQTT 测试中，同日运行的数据在双频段 8 转速子集上达到 91.25% 的准确率（存在频段内错误，如 V15 被预测为 V13），在 3 个间隔紧密的低转速上为 80.8%。然而，跨天随机顺序验证覆盖全部 16 种状态（V0–V15）时，稳态在线准确率从离线的 90.3% 大幅降至 53.0%（宏平均 F1 = 0.475），其特征为 V4–V8 区间出现类别上移、V9–V15 区间坍缩至 V13，以及两个传感器上均出现超过 30% 的跨天 X 轴 RMS 漂移，表明基于单一会话的数据划分会高估跨天稳定性，从而促使后续开展多天数据采集、刚性安装以及带预置故障的验证工作。

---

## 273. On-premises machine translation of Japanese medical lecture slides into English: a blinded comparison with cloud-based services and human translation

**arXiv ID:** 2612.23587 | [PDF](https://arxiv.org/pdf/2612.23587v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Biomedical Data`

本研究评估了一套本地部署的机器翻译流程，用于将日语医学讲座幻灯片转换为可编辑的英文草稿，其动因在于对使用云端服务可能带来外部数据传输的担忧。研究以六份日语医学讲座幻灯片（共298张）为材料，分别使用DeepL以及一套由大语言模型、课程专用术语表和基于规则的版式修复所构成的本地流程进行翻译，其中五份幻灯片另有人工译文可供对照比较。由盲评评审者对120张幻灯片的版式质量进行评估，并在60个片段上评定充分性与流畅性，另在40个片段上测量后编辑工作量。三种方法的充分性平均分均较高（本地流程4.89、DeepL 4.70、人工4.74，满分5分），流畅性平均分亦十分接近（本地流程4.72、DeepL 4.63、人工4.73），其中本地流程与人工译文的流畅性配对差值仅为-0.02（95%置信区间为-0.27至0.25），可忽略不计。本地流程在术语表术语的F1值上最高，达0.81，而DeepL为0.70、人工为0.72，不过需注意只有本地流程可使用由四份受评幻灯片人工译文提取的术语表。在版式错误率方面，本地流程比DeepL低14.6个百分点，但比人工高13.9个百分点、比GPT高9.3个百分点，表明尽管其优于DeepL，人工与基于GPT的方法在版式保真度上仍更佳。值得注意的是，Gemini和GPT各有6份幻灯片（共60份）完全未被翻译，而本地流程在120张幻灯片中未出现此类遗漏，不过其中18张幻灯片存在字号过小的问题。本地处理的平均耗时为每份幻灯片27分钟，而人工翻译与修订估计需5.5小时，但作者提醒，由于未测量整份幻灯片的审校时间，工作量的节省仍不确定，且版式与可读性仍需人工审校。

---

## 274. Not Done Yet: Preserving Resource Obligations for Opaque Agent Tools

**arXiv ID:** 2612.23645 | [PDF](https://arxiv.org/pdf/2612.23645v1)

**作者:** Yingzhe Tong `[一作]` (Information Engineering University), Songhui Guo `[通讯]` (Information Engineering University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI`

随着智能体日益将工作委派给外部软件，资源所有者面临这样的挑战：当智能体委派正确、但工具实现不透明时（例如，某诊断工具既能精确交付所请求的清单，又能读取同一查询返回的敏感配置），如何约束其副作用。作者提出了 Stillbound 系统，其中资源所有者在对象、字段与操作层面授予访问权限，而工具可自由选择完成任务的方式；网关负责构造工具可见的视图及其可施加的变更，并且当某次操作产生持久性义务时，网关还会检查此前的请求是否仍可能破坏该义务——作者针对资源标签的原子替换推导出了这一检查。在实验中，一个未经修改的诊断工具在不同所有者策略下生成了不同的授权视图，表明网关能够强制执行各异的访问边界。在一项涉及两个语言模型的转发测试中，全部 24 份交付的报告都保留了运行状态与镜像身份，而某个受保护的值在全部六份仅端点的报告中到达了接收方，但在采用字段投影生成的十八份报告中无一到达，说明字段级投影能有效阻止敏感值泄露。在一个迁移场景中，仅检查当前访问权限的网关会在先前的写入撤销对恢复副本的访问之前就删除源版本，而 Stillbound 在该情形下保留了源版本，并在待处理写入保留访问权限时允许立即退役，凸显了检查先前请求是否仍可能破坏持久性义务的重要性。

---

## 275. DuET-MD: Training-Free Rare-Event Steering for Frozen Molecular Dynamics Surrogates

**arXiv ID:** 2612.23629 | [PDF](https://arxiv.org/pdf/2612.23629v1)

**作者:** Sejin Na `[一作]` (Seoul National University), Kyungsu Kim `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Drug Discovery` `Protein Structure Prediction` `Optimization` `Stochastic Differential Equation` `Biomedical Data` `Graph` `Physics Related`

原子级分子动力学模拟的代价过高，难以观测跨越高自由能垒的稀有蛋白质构象转变；尽管近期基于学习的分子动力学代理模型通过预测有限时滞转变加速了轨迹生成，但其默认推演过程仍由常见转变主导，未能解决稀有事件采样问题。作者提出了 DuET-MD，这是一种无需训练的推理期框架，通过沿不同轴线耦合两个粒子过程来引导冻结的迭代式分子动力学代理模型：内层粒子在每个下一帧的生成步骤内运作，利用引导与中间重采样在帧完成之前发现具有前景的转变；外层粒子过程则跨物理时间步运作，利用所选帧与估计的局部归一化因子对相互竞争的轨迹前缀进行加权与重采样。这种双粒子机制无需对底层代理模型进行任何重训练即可实现路径条件化。在蛋白质折叠与隐蔽口袋开放任务中，在解码采样预算相同的条件下，DuET-MD 相比默认代理模型推演提高了稀有转变候选的回收率，作者还进一步评估了未编码在引导目标中的几何合理性与机制时序性。该框架由此将加速分子动力学代理模型从快速推演生成拓展为无需训练的稀有转变采样。

---

## 276. WAVe: Weight-Aware Visual Adaptation for Vision-Language Models

**arXiv ID:** 2612.23630 | [PDF](https://arxiv.org/pdf/2612.23630v1)

**作者:** Zhuoqun Zhang `[一作]` (Shanghai University), Dan Zeng `[通讯]` (Shanghai University)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Representation Learning` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

大规模视觉-语言模型虽具备强大的跨模态表征能力，但将其适配至下游任务仍具挑战。现有适配方法通常要么通过提示学习作用于特征空间，要么通过参数高效微调作用于参数空间，而这两个空间之间的交互尚未得到充分探索。尽管近期一些以特征为条件的方法试图弥合两个空间，但它们假设各Transformer层与各类权重均采用同质的适配方式，忽略了结构异质性。作者通过实证研究识别出视觉诱导参数更新中的此类异质行为，并将视觉-语言适配建模为一个结构感知的参数调制问题。为此，他们提出了WaMod——一个以视觉为条件的权重感知调制框架，该框架将视觉表示转化为文本编码器的结构化低秩更新，采用由层索引与权重类型索引共同确定的低秩参数化方式，实现细粒度的、依赖于层和权重类型的调制，同时保持预训练骨干权重冻结不变。在多个视觉-语言基准上的实验表明，在从基类到新类的泛化设置下，WaMod的总体调和平均值相较于对比方法的平均水平取得了5.08%的相对提升，并在跨数据集和跨域偏移场景中展现出强大的泛化能力。

---

## 277. MDN-based Probabilistic CKM Learning with Spatially Sparse Data in Dynamic and Uncertain Wireless Environments

**arXiv ID:** 2612.23609 | [PDF](https://arxiv.org/pdf/2612.23609v1)

**作者:** Zhenjun Dong `[一作]` (Purple Mountain Laboratories), Cheng-Xiang Wang `[通讯]` (Southeast University)

**关键词:** `Information Theory` `Optimization` `Representation Learning` `Mixture of Experts`

本文针对传统确定性信道知识地图（CKM）的局限性展开研究，该类地图为每个位置分配唯一的信道知识实现，因而无法刻画动态且不确定环境中无线信道的随机特性。作者提出了一种概率性CKM，通过位置条件分布来表征每个用户位置的信道知识，并指出相对于传统随机信道模型，引入用户位置作为额外条件可降低不确定性。为了从空间稀疏的位置—信道配对观测数据构建该概率性CKM，他们采用了基于高斯混合模型（GMM）的概率表征方式，其参数紧凑且具有物理可解释性，并将该问题重新表述为学习从位置到分布参数的映射。文中提出了两种学习方法：一种是针对分布参数的回归方法，另一种是基于混合密度网络（MDN）的学习方法，后者通过最小化观测到的位置—信道配对数据的负对数似然来实现。仿真结果表明，所提出的概率性CKM比传统随机信道模型能够更准确地刻画信道统计特性，并提升了基于最大后验概率（MAP）的盲信道估计性能。

---

## 278. PivotSplat: Geometrically Accurate Feed-Forward Gaussian Splatting from Dense Views

**arXiv ID:** 2612.23577 | [PDF](https://arxiv.org/pdf/2612.23577v1)

**作者:** Yibin Zhao `[一作]` (East China University of Science and Technology), Fei Ren `[通讯]` (Shanghai Aerospace Equipments Manufacturer Co., Ltd.)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Computational Efficiency` `Generation` `Data Synthesis` `Transformer` `Gaussian Splatting` `Neural Radiance Field` `Image`

前馈式三维高斯泼溅（3DGS）方法避免了昂贵的逐场景优化，但在处理稠密无位姿图像时，仅通过单次前向传播实现精确的3DGS仍具挑战。PivotSplat以冻结的视觉基础模型（VFM）作为骨干网络，预测各视角的相机参数、深度图与图块（patch）token，并将其反投影为三维token；该方法提出一种免训练、基于相似度的三维token合并策略，可跨稠密视角聚合冗余token，使高斯基元的数量随场景内容自适应缩放，合并后的token由一个几何—外观解耦的高斯解码器进行解码，该解码器将几何token注入外观解码过程，并借助共享权重与层索引嵌入实现推理时对注意力层数的灵活调节。训练阶段，随机实体体积渲染（stochastic solid volume rendering）提供了更强的几何监督，以实现精确的深度渲染。该方法在冻结的VFM之上仅引入1.126亿可训练参数，额外训练仅需60 GPU小时。在Replica、TUM和DL3DV上的实验表明，PivotSplat在不同输入视角数量的RGB-D视角合成任务中均显著优于当前最先进方法，同时能有效控制高斯基元数量与GPU显存占用。

---

## 279. Unsupervised LSTM-Autoencoder for Credit Card Fraud Screening under a Fixed Review Budget

**arXiv ID:** 2612.23676 | [PDF](https://arxiv.org/pdf/2612.23676v1)

**作者:** Hong Nhung Nguyen `[一作]` (Hanyang University), Le Thi Thanh An `[通讯]` (University of Economics and Law)

**关键词:** `Machine Learning` `Anomaly Detection` `Classification` `Recurrent Neural Network` `Auto Encoder` `Tabular` `Sequential` `Finance Related`

发卡机构只能人工复核极小比例的交易日，而欺诈既稀少又往往在很晚才得到确认，因此本研究探讨在固定复核预算下无监督检测器能揭示多少欺诈。该方法仅在正常交易上训练一个长短期记忆网络（LSTM）自编码器，并将重构误差较大的交易标记为可疑；输入特征利用训练集标签进行预选，但打分阶段不需要任何标签。在一个公开卡类数据集上，将最近时段留作测试、并在较早的验证数据上确定报警阈值，结果显示：复核约1%的交易可捕获近五分之四的欺诈，被标记交易为欺诈的概率约为随机选取交易的80倍；在约千分之一的更紧预算下，可捕获约三分之二的欺诈，且报警中过半为真实欺诈。孤立森林、单类支持向量机和稠密自编码器捕获的欺诈比例与之相近，而稠密自编码器体积约小十倍，对欺诈的排序效果与LSTM模型相当；此外，引入前序交易作为上下文反而使排序效果变差。作者据此认为，重构误差是一种实用的分诊信号，但在该基准上循环结构并未带来可度量的增益。

---

## 280. AI as Additional Intelligence: A Measurable Standard for Human Augmentation

**arXiv ID:** 2612.23579 | [PDF](https://arxiv.org/pdf/2612.23579v1)

**作者:** BM Anisuzzaman `[一作]` `[通讯]` (George Mason University), BM Anisuzzaman (George Mason University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Tabular`

本文提出将人工智能解读为"额外智能"（Additional Intelligence），将其定义为一个带符号的、以人为参照的量，用以表示人机协作绩效相对于仅由人类独立完成的绩效的预期改进，并将这一概念与严格互补性（要求超过较优的独立比较基准）以及可行的结构互补性（一种能够产生额外智能的机制）区分开来。作者构建了一个二元的需求—分配模型，将胜任力、协调可行性与执行三个层面分离，并从配对结果中推导出精确的识别界，结果表明：必须对执行可靠性与独立失败模糊性施加各自独立成立的约束条件，才能收窄这些识别界——若无此类约束，仅凭结果数据无法确立潜在的结构机制。在对100名参与者的3000局国际象棋对弈数据所作的次级分析中，作者发现相对于事前建议决策，额外智能为16.00个百分点（按参与者分层的自助法区间为14.13–17.93），可分解为20.63个百分点的纠错收益与4.63个百分点的正确决策损失；最终准确率远低于高质量建议的水平，但在建议质量较低时，点估计值超过两个比较基准（两个区间中有一个不包含零），这意味着严格互补性的符号取决于建议的安排方式。作者明确指出，这些观察仅用于说明上述测量层面的区分，而非验证潜在模型或确立因果效应；并且由于额外智能可以为负值，该框架将其视为一项标准人工智能必须达到的要求，而非其固有属性，需与风险、能动性以及后续无辅助能力一并加以评估。

---

## 281. Computed Torque Controls Any Chain Through Implicit Force-Sensorless Actuation Models

**arXiv ID:** 2612.23672 | [PDF](https://arxiv.org/pdf/2612.23672v1)

**作者:** Da Long `[一作]` (University of British Columbia), Chao Liu `[通讯]` (University of British Columbia)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Ordinary Differential Equation` `Time Series` `Sequential`

计算力矩控制能够通过考虑多体动力学来提升轨迹跟踪性能，但在实际应用中，大多数机器人仍依赖位置控制，因为真实传动装置（如减速器）会引入间隙、振动和摩擦，从而破坏电流与力矩之间的线性关系，而关节力矩传感器则会增加成本、降低关节刚度，并且对复杂机构而言难以实现。许多执行器仅提供电流或PWM输入，使得基于力的控制难以部署。为解决这一问题，作者提出了一种自监督学习框架，无需力/力矩传感器即可将计算力矩与硬件指令连接起来。该方法通过利用显式动力学模型（即使是简化的运动链模型也足够）从闭环运动日志中推断有效关节力矩，进而训练一个隐式驱动模型，将这些力矩与状态上下文映射为原始执行器指令。该框架在三个平台上进行了验证：电流控制的串联机械臂（OMY-F3M）、低成本位置控制机械臂（SO-101）以及低成本耦合连杆手（Amazing Hand）。作为前馈配合反馈部署时，该方法在留出手写轨迹上将OMY-F3M的跟踪误差降低了61%，在未见速度下降低了78%–81%，同时在SO-101上实现1.5–2.1毫米的RMS跟踪误差，在连杆手上实现1毫米的跟踪误差。

---

## 282. How Context Shapes Linguistic Judgment by Humans and Models

**arXiv ID:** 2612.23666 | [PDF](https://arxiv.org/pdf/2612.23666v1)

**作者:** Hyewon Jang `[一作]` (University of Gothenburg), Jey Han Lau `[通讯]` (University of Melbourne)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Multimodality`

本研究通过操纵两种条件——模态（文本与视觉）和相关性（相关与不相关）——考察了语境如何影响人类与计算模型对句子相关性的判断。作者发现，语境总体上提高了人类对句子相关性的判断，且文本语境对相关性的提升作用大于视觉语境，这一发现与文献中所述的工作记忆多通道模型相一致。相关语境提高了所有类型句子配对的相关性判断，而不相关语境仅提高了相关句子配对的相关性判断，这支持了先前研究中已识别出的语篇连贯性效应。在比较计算模型时，专有模型在整合先前语境方面的表现与人类十分相似，而开源模型则不然，其中不相关的文本语境是造成开源模型混淆的最主要来源。

---

## 283. Biomedical AI Agent Efficiency: Benchmarking and Improvement with TraceCoach

**arXiv ID:** 2612.23640 | [PDF](https://arxiv.org/pdf/2612.23640v1)

**作者:** Zheren Zhu `[一作]` (Genentech), Jin Liu `[通讯]` (Genentech)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Drug Discovery` `AI Code Assistant` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Biomedical Data` `Benchmark`

生物医学AI智能体通过迭代推理、检索、工具调用和代码执行来完成研究任务，但现有评估通常只关注最终答案的准确率，而非端到端的资源消耗。本研究对开源的Biomni框架进行了改造，将可见轨迹序列化为经过归一化、按步骤对齐的轨迹记录，涵盖结果、词元数、轮次、模型调用与执行时间以及工具活动等信息，并在Biomni Eval1-100和CompBioBench-100上对四种推理模型配置进行了基准测试。在Eval1上，尽管主模型的平均词元消耗相差17倍，准确率仅在62%至68%之间波动；而CompBioBench在准确率（39%–78%）、完成率以及长时间运行的执行方面表现出更大的差异。轨迹分析进一步表明，高开销且不完整的轨迹在资源使用中占据了不成比例的部分，并且它们在不同任务类型下的执行机制存在差异。作者还提出了TraceCoach方法，该方法可从成对的开发轨迹中提炼出可复用的效率指导，应用于参数冻结的目标模型。TraceCoach在Eval1-100上取得了最为明显的资源削减效果，将主模型词元消耗降低了31.8%，而准确率基本保持不变（从62%到63%）；在留出的CompBioBench上，资源使用的变化在点估计上是有利的，但多数置信区间包含零，且两项评估中的准确率差异均处于统计不确定范围之内。作者据此得出结论：轨迹层面的资源核算为评估和改进生物医学AI智能体的效率提供了一个有用的框架。

---

## 284. DraftForge: Dimensioned Engineering Drawings to CadQuery

**arXiv ID:** 2612.23643 | [PDF](https://arxiv.org/pdf/2612.23643v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Data Synthesis` `Data-Centric Learning` `Generation` `Image` `Multimodality` `Benchmark`

将二维工程图转换为三维CAD模型的任务效率低下且依赖熟练技术人员，而配对图纸—模型训练数据的稀缺制约了该方向的进展。DraftForge通过提供一个合成数据集来应对这一问题，该数据集包含24,457张多视图工程图，覆盖20个机械零件族中的18,476个零件——包括板类、阶梯盘、轴、紧固件、销、叉架、键、轴承座、杠杆、连杆机构、连接杆、主杆和旋钮——每张图纸均配有可执行的CadQuery脚本。这些图纸为完整图幅，采用第一角或第三角投影的正视图，并包含剖视、局部放大图、断裂视图、尺寸标注、孔/螺纹/花键标注，通常还带有图框和标题栏。一个关键设计原则是：每个CadQuery脚本都是依据其对应图纸编写的，即脚本中的每个数值都对应图纸上印刷的某个数字或由印刷数字构成的表达式；由于同一零件可能存在多种正确的标注方式，脚本也随之呈现多样性，这要求模型真正读懂图纸，而非死记某一种标注模式。此外，数据集还包含一个由2,186张重绘图纸构成的"脏"子集，引入颜色、字体、蓝图风格、纸张污迹以及扫描式偏移与倾斜等变化，以检验模型对真实外观的鲁棒性。作者介绍了数据集构成、将每张图纸与其脚本相绑定的验证检查以及基准测试设置，但摘要中未报告性能结果。

---

## 285. LeakAudit: Auditing ML-for-EDA Benchmarks for Stage Leakage, Duplicate Leakage, and Tool-Noise Floors

**arXiv ID:** 2612.23670 | [PDF](https://arxiv.org/pdf/2612.23670v1)

**作者:** Jeffery Wu `[一作]` `[通讯]`, Jeffery Wu

**关键词:** `Hardware Architecture` `Data-Centric Learning` `Anomaly Detection` `Tabular` `Graph` `Benchmark`

本文针对电子设计自动化领域机器学习中所报告的学习型物理设计预测器性能增益可能源于评估伪影而非模型真实能力这一问题展开研究，并指出目前尚无系统性工具对此进行检验。作者识别出三类可从机制上加以核查的伪影——阶段泄漏（所用特征晚于所声称的预测阶段）、重复泄漏（相同输入同时出现在数据划分的两侧）以及噪声下限违背（所声称的性能差距小于工具对可忽略输入扰动的响应幅度），并提出了 LeakAudit 工具，该方法采用流阶段本体、用于生成无暴露划分的重复样本聚类，以及经噪声下限校正的显著性检验。实证结果令人警醒：在 CircuitNet-N14 的一个 3,818 样本子集中仅包含 1,484 个互异输入，因此随机五折划分会使 87.5% 的样本在训练集中出现测试输入的一个完全重复副本，且在此类泄漏条件下最近邻记忆器可达 0.921 的拥塞结构相似度，而在将重复样本归入同侧时仅为 0.378。关于噪声下限，OpenROAD-flow-scripts 在相同输入下的运行结果是逐位一致的，因此必须通过输入扰动来建立噪声下限；在对真实旋钮调整所产生的 69 项单次运行质量结果变化进行检验时，有 39 项在 5% 显著性水平下无法与 ±0.5% 时钟周期抖动的噪声下限区分开来（其中 sky130hd 上为 30 项），有 33 项相对于保守的去趋势噪声下限仍无法区分（其中 sky130hd 上为 24 项），而布局密度抖动在两个 sky130hd 设计上产生了同一量级的噪声下限，38 项 sky130hd 变化中有 23 项低于这两个下限。本文还表明，某一全局布线指标可将预布线线长预测器的留一设计交叉验证 R² 从 0.595 提升至 0.947；而在一个仿真流程中，七种热点预测器所取得的九项在布局层面显著的 AUC 增益，无一能通过噪声下限与设计层面的联合检验。论文最后提供了一份包含十二项条目的核查清单，将这些发现凝练为可操作的审计指南。

---

## 286. GAMES: Hierarchical Graph-Guided Agentic Modeling for Editable Scenes from Multi-View RGB Images

**arXiv ID:** 2612.23639 | [PDF](https://arxiv.org/pdf/2612.23639v1)

**作者:** Li Lv `[一作]` (Ningbo Institute of Materials Technology and Engineering, Chinese Academy of Sciences), Jiangjian Xiao `[通讯]` (Ningbo Institute of Materials Technology and Engineering, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Graph Neural Network` `Agentic AI` `Image` `Graph` `Mesh` `Benchmark`

从多视角RGB图像重建可交互、可编辑的三维场景，需要准确的物体几何、外观与空间关系，同时保持各物体可独立操作，而现有方法往往无法忠实还原物体的形状与布局。GAMES通过一个智能体框架解决该问题，将空间依赖关系转化为显式的重建调度：它结合预测的几何与多视角实例证据构建层次化场景图，编码支撑与附着关系，随后通过程序化建模与图像到三维生成相融合的方式初始化场景，从而同时容纳可交互结构与复杂几何。在该层次结构的引导下，智能体以父到子的顺序，依据原始观测对物体几何与布局进行细化，后续修正则由更新后的场景上下文提供依据；几何修正对程序化资产采用部分参数编辑，对生成网格采用控制格点变形，同时框架还能将遗漏物体作为独立资产补回，修正接触间隙与相互穿透，并交替进行材质与光照优化。作者报告称，所生成的场景与观测到的几何、布局和外观高度吻合，并且在ScanNet++与Replica基准上，GAMES的Chamfer距离低于所有对比基线、F@5cm高于所有对比基线，同时在保留视角的PSNR、SSIM和LPIPS指标上也处于领先地位。

---

## 287. TerraZoom-RAE: Arbitrary-Scale Super-Resolution of Sentinel-2 Imagery with Representation Autoencoders

**arXiv ID:** 2612.23633 | [PDF](https://arxiv.org/pdf/2612.23633v1)

**作者:** Pranav Asthana `[一作]` (University of Maryland), Matthias Zwicker `[通讯]` (University of Maryland)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Generation` `Representation Learning` `Transformer` `Flow-based Model` `Auto Encoder` `Image`

高分辨率遥感影像是大范围地球监测的重要基础，但其获取仍然稀缺且成本高昂，而现有的低分辨率影像超分辨率方法通常只能以较小的固定倍率进行上采样，尺度灵活性有限，且生成的影像难以契合人类视觉偏好。为此，本文提出TerraZoom-RAE，一种用于Sentinel-2影像高保真超分辨率的生成式框架，支持连续尺度控制，能够以平滑可变的超分辨率倍率生成最高达29.5×的高分辨率影像。该方法在DINOv2的表征空间中训练流匹配（flow-matching）模型，利用其强大的预训练视觉先验来实现大倍率图像超分辨率，并在训练过程中以物理地面尺度作为条件、配合数据增强，从而实现连续尺度控制。在fMoW-Sentinel（全球功能性地图）、WorldStrat和GeoSR-Bench上的评估表明，在大倍率和中等倍率超分辨率任务中，该方法在感知质量、语义质量和分布质量等指标上均优于已有方法，尤其在25–29.5×超分辨率下取得10.7的FID，而次优方法的FID为35.4。

---

## 288. PULSE: Memory Contention-Aware Resource Orchestration for Video Analytics on a Shared AI-RAN GPU

**arXiv ID:** 2612.23636 | [PDF](https://arxiv.org/pdf/2612.23636v1)

**作者:** Donghyeon Kim `[一作]` (Korea University), Jeongho Kwak `[通讯]` (Korea University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Video`

AI-RAN 通过将物理层（L1）处理与 AI 推理共同部署在同一块 GPU 上来实现低时延视频分析，但即便 GPU 计算资源已被隔离，AI 推理仍会通过内存带宽争用干扰时延关键的 L1 处理，而且 AI 配置同时决定了上行负载大小和 L1 处理所承受的 GPU 干扰——这种根本性的耦合是现有移动边缘计算（MEC）与 AI-RAN GPU 共享平台所忽视的。为解决该问题，本文提出 PULSE，一个跨层资源编排系统，联合调整无线资源、GPU 划分以及每用户的 AI 配置，在时延约束下保护 L1 截止期限并最大化应用层精度满足率。其核心机制利用每时隙聚合上行传输块（TB）大小作为 AI 资源编排与 MAC 调度之间的公共控制接口，将感知 QoS 的联合资源规划器（每秒确定一个内存争用感知的时隙 TB 上界）与在时隙粒度上强制执行实际时隙 TB 的 MAC 调度器相结合。在由 DGX Spark、O-RU 和七部商用智能手机搭建的真实 AI-RAN 测试床上，PULSE 在静态和动态网络条件下均将 L1 截止期限错过率维持在 0.17%，相比经过适配的 AI-RAN GPU 共享基线减少了 96%–99% 的截止期限错过，并在同一共享 GPU 上相比面向 MEC 设计的视频分析方法将精度需求满足率提升了最多 32 个百分点。

---

## 289. DocsQA: A Benchmark for Documentation Retrieval and Answer Coverage in Developer Support

**arXiv ID:** 2612.23599 | [PDF](https://arxiv.org/pdf/2612.23599v1)

**作者:** Fangze Xu `[一作]` (Independent Researchers), Siqi Qi `[通讯]` (Independent Researchers)

**关键词:** `Software Engineering` `Retrieval` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文提出了 DocsQA，一个用于评估开发者支持智能体的基准，这类智能体既需要检索相关的产品文档，又需要解释解决开发者问题所需的条件与步骤；作者认为，仅检索到相关页面不足以评估一个回答涵盖了哪些步骤或智能体消耗了多少词元。该基准将来自 GitHub Discussions 的 467 个真实问题与横跨四款软件产品的 4,860 个文档页面相关联，包含 601 个归一化的问题—页面标注以及 1,926 个由模型生成的回答要求。作者在两种检索设置下评估了五种静态检索器，并使用共享的生成模型在 1,401 个回合中比较了三种智能体。在这一开发集上，两种采用索引检索的智能体所消耗的运行时词元比基于文件系统的智能体少 59.0%–60.5%，而平均加权回答覆盖率介于 71.1% 至 72.2% 之间，所有关于覆盖率差异的成对 95% 置信区间均包含零，表明各智能体之间的覆盖率差异不具有统计显著性。在对 50 个文档包的人工评审中，150 项判断中有 111 项（74.0%）认为所提供的页面足以回答相应问题。作者据此得出结论：页面召回、回答覆盖率和词元使用量应分别加以度量，才能全面刻画智能体在开发者支持场景中的表现。

---

## 290. Residual Geometry as a Diagnostic for Hidden Failure Modes in Fast Language Model Compression

**arXiv ID:** 2612.23595 | [PDF](https://arxiv.org/pdf/2612.23595v1)

**作者:** Jun-Sik Yoo `[一作]` `[通讯]` (Korea University), Jun-Sik Yoo (Korea University)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

语言模型的低比特量化通常通过困惑度、输出KL散度、下游任务准确率或层重构误差等输出层面的指标来评估，但这些度量方式可能掩盖了内部计算中究竟哪些方面被真正保留。本文通过将每个Transformer层的更新分解为一个由教师模型决定的可预测漂移分量和一个去除漂移后的残差分量，来研究4比特语言模型压缩问题。在采用NF4量化的Llama-3.1-8B上，作者发现将量化残差向对应的全精度教师残差靠拢能够降低教师模型与量化模型之间的输出KL散度，而移除、打乱或随机化该残差则会使KL散度急剧恶化。同样的残差对齐干预也改善了模型在PIQA和ARC-Easy基准测试上与教师模型一致的多项选择分布。此外，教师残差图的低频模态能够恢复部分理想（oracle）校正增益，这表明残差更新的结构携带了有意义的信息，并有望成为未来压缩方法的一个有效优化目标。

---

## 291. Visual In-Context Learning for Ophthalmic Diagnosis

**arXiv ID:** 2612.23613 | [PDF](https://arxiv.org/pdf/2612.23613v1)

**作者:** Jiaxing Shi `[一作]` (Zhejiang Sci-Tech University), Wenguan Wang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Meta Learning` `Data-Centric Learning` `Transformer` `Prompt Engineering` `Image` `Biomedical Data`

医学影像诊断通常需要预先标注的、面向特定任务的数据集来训练或微调模型，这一过程繁琐且技术要求高，在具有显著长尾分布的异质性医疗领域（如眼科）尤为如此。为解决这一问题，作者提出了VICOD——一种面向眼科诊断的视觉上下文学习（Visual In-Context learning）框架，该框架将视觉上下文学习建模为对目标样本与从动态外部队列中抽取的支持样本的序列建模，从而在无需任何参数更新的情况下实现自适应的诊断支持。通过扩充外部队列，VICOD能够灵活地适应长尾疾病类别以及此前未见过的疾病。在多项眼科诊断任务上的大量实验表明，VICOD取得了优异的性能，并提升了对长尾疾病模式和未见疾病的泛化能力。

---

## 292. Observation-Only Spatial Voice Conversion: Joint Source and Propagation Estimation with Graph Neural Networks for SVC

**arXiv ID:** 2612.23586 | [PDF](https://arxiv.org/pdf/2612.23586v1)

**作者:** Xiaoyang Liu `[一作]`, Shinnosuke Takamichi `[通讯]` (Keio University)

**关键词:** `Sound` `Generation` `Graph Neural Network` `Audio` `Graph`

空间语音转换（SVC）旨在仅转换目标说话人的语音，同时保留空间信息与非目标信号。传统的SVC方法依赖于盲源分离、语音转换与重混的级联流程，并且需要一个已知的导向矢量；而无需该条件的深度学习方法目前仍鲜有探索。本文提出一种基于图神经网络的方法，将多麦克风场景建模为图，其中声源为节点、传播路径为边，仅凭多通道观测在单次前向传播中同时推断出纯净声源表示与传播描述符。在采用固定真实语音、变化传播条件的MUSHRA测试中，空间一致性得分在反射系数r=0.1和0.5时接近隐藏参考（r=0.1时为84.0对87.5），表明这是一种可行的SVC途径；然而在r=0.9时得分降至26.5，低于两个锚定参考。

---

## 293. Fractional Score Probability Flows for Lévy Bridge Generative Models

**arXiv ID:** 2612.23747 | [PDF](https://arxiv.org/pdf/2612.23747v1)

**作者:** Tianfu Qi `[一作]` (University of Electronic Science and Technology of China), Jun Zhang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Generation` `Image Translation` `Restoration` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image`

本文针对传统扩散模型和扩散桥模型依赖布朗运动作为其前向过程这一局限性展开研究，指出该过程可能无法捕捉生成与翻译任务中观察到的非高斯动态的优势。作者聚焦于由Lévy过程驱动的桥模型，并开发了相应的反向采样器。他们发现，传统的得分函数和分数阶得分均不足以构建Lévy桥模型，因此引入了有序桥分数阶得分作为关键机制。为克服反向跳跃采样的困难，作者推导了一个具有相同时间边缘分布的确定性常微分方程（ODE），并获得了需要由神经网络学习的速度场，从而表明去噪得分匹配（DSM）框架仍然适用于Lévy桥模型。作为补充贡献，本文对所提出的模型和采样算法的理论行为与性质进行了分析。在CIFAR-10、CelebA-64和AFHQ-64等数据集上的实验验证表明，该方法在图像去噪和图像修复等任务的不同评价指标下均取得了最优性能。

---

## 294. CloudFS: An Agent-Native Interface for Cloud Infrastructure Management

**arXiv ID:** 2612.23711 | [PDF](https://arxiv.org/pdf/2612.23711v1)

**作者:** Zhenning Yang `[一作]` (University of Michigan), Ang Chen `[通讯]` (University of Michigan)

**关键词:** `Distributed, Parallel, and Cluster Computing` `AI Code Assistant` `Agentic AI` `Benchmark`

在管理实时云基础设施时，AI 智能体面临诸多挑战，包括发现已有资源、维护最新的状态视图以及安全地管理操作，因为当前的接口（如命令行界面）会暴露数千个可立即执行的服务专属操作，而基础设施即代码工具只能看到在其配置中声明的资源。为解决这些问题，本文提出了 CloudFS，一种智能体原生的云管理接口，它将基础设施发现、状态维护和操作管理下沉到接口层本身。CloudFS 将云资源投影为统一的层级化文件系统视图，其中每个资源都是一个目录，包含其配置和实时状态，跨资源的依赖关系则通过符号链接和关系查询来暴露，使智能体和人类运维人员能够使用熟悉的 shell 命令以及少量云专用命令来探索和管理基础设施。在这一视图背后，CloudFS 会保持相关部分基础设施的信息新鲜度，报告变更，并对每一次写操作进行暂存、校验和追踪。在三个 DevOps 基准测试上的评估表明，与依赖现有云接口的方案相比，使用 CloudFS 的智能体能够实现更全面的资源发现、更高的任务成功率，以及对并发基础设施变更更强的鲁棒性。

---

## 295. Detecting errors in intent-and-slot extraction by small local language models with single-pass token scores

**arXiv ID:** 2612.23581 | [PDF](https://arxiv.org/pdf/2612.23581v1)

**作者:** Oleksandr Kholodniak `[一作]` (National Aerospace University Kharkiv Aviation Institute), Oleksandr Prokhorov `[通讯]` (National Aerospace University Kharkiv Aviation Institute)

**关键词:** `Computation and Language` `Anomaly Detection` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究探讨了如何识别由小型本地语言模型生成的意图与槽位抽取错误记录，并比较了用于筛选人工复核记录的推理时信号。研究使用 Qwen2.5-3B、Gemma 3 4B 和 Qwen2.5-7B 对 1,000 条 MASSIVE 请求抽取意图和槽位，每条请求生成一个贪婪解码回复和四个采样回复；所提出的"字段分数"（field score）即贪婪回复中概率最低的意图或槽位词元的负对数概率，其与不一致度（采样回复中与贪婪记录不同的比例）作为错误检测信号的效果进行了对比评估。字段分数在检测错误记录上的 AUROC 达到 0.80–0.83，显著优于不一致度的 0.60–0.69。一项预注册的复现实验使用 Qwen2.5-7B 和 Granite 4.1 3B 在 700 条 SNIPS 测试请求和 500 条额外的 MASSIVE 请求上验证了这一优势，字段分数在全部四组对比中均比不一致度高 0.17–0.20 个 AUROC，且每个 95% 置信区间均高于零。在错误记录中，四个采样回复有 59–71% 的情况会复现贪婪记录，这意味着仅依靠基于采样的不一致度会遗漏相当一部分错误。在按排序划定 30% 复核预算时，字段分数每 1,000 条请求比不一致度多选出 30–62 条标注不匹配记录，使被接受记录中残留 22–28% 的错误，不过在 10% 复核预算下差异未达到统计显著性。将各字段词元的分数求和在错误排序上略优于仅使用最差词元，而在提示中每个示例答案前去掉标签几乎消除了 Qwen2.5-3B 和 Gemma 3 4B 记录周围的多余文本。所有实验均使用简短的英语请求并在单台机器上完成，因此结论向更长输入或多语言输入的推广性有限。

---

## 296. TrustLoco: Robust Quadrupedal Parkour via Trust-Aware Vision-Proprioception Fusion

**arXiv ID:** 2612.23745 | [PDF](https://arxiv.org/pdf/2612.23745v1)

**作者:** Shengqian Chen `[一作]` (Chinese Academy of Sciences), Yifei Zhan `[通讯]` (Li Auto Inc.)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Reinforcement Learning` `Multimodality`

在复杂地形上实现稳健的四足运动，既依赖于本体感知反馈来跟踪机体运动与接触状态，也依赖于视觉感知（如深度感知）在接触之前预判前方地形几何结构，然而现实世界中的传感器噪声、物理遮挡和光照伪影会在局部破坏深度观测，从而降低运动性能甚至导致运动灾难性失败。为解决这一问题，本文提出了TrustLoco——一种以信任感知型视觉-本体感知融合为核心的统一运动策略，其中信任条件融合（Trust-Conditioned Fusion, TCF）模块在单一演员策略内部将本体感知观测与可信视觉观测相结合，同时视觉信任估计器（Visual Trust Estimator, VTE）模块负责识别并屏蔽视觉输入中的不可靠区域。该研究还设计了一种以学生模型为中心的训练方案，在单一强化学习过程中，将统一策略从依赖特权几何信息引导逐步蒸馏为可部署的学生模型接口。所学习的策略被部署于一台轮式四足机器人上，并在实验室和室外环境中进行了评估；在不同程度的视觉退化条件下，该策略实现了0.8米的攀爬（为站立高度的两倍）、0.9米的跳跃（为机体长度的两倍）以及对真实世界异构地形的通行。作者将这些结果作为证据表明，视觉与本体感知的信任感知融合是在具有挑战性的室外环境中、视觉退化条件下实现稳健运动的一条可行路径。

---

## 297. Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety

**arXiv ID:** 2612.23707 | [PDF](https://arxiv.org/pdf/2612.23707v1)

**作者:** Mickel Liu `[一作]` (Fundamental AI Research at Meta), Natasha Jaques `[通讯]` (University of Washington)

**关键词:** `Machine Learning` `Safty and Privacy` `Adversarial Attack` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Sequential`

语言模型在被直接提问时能够拒绝有害请求，但面对将目标拆解为多轮对话、并根据模型回应动态调整后续提问的攻击者时则较为脆弱。现有的安全自博弈方法通过在训练过程中针对当前模型生成攻击来应对分布偏移，但仅限于单轮交互，且通常让攻击者与防御者共享权重，从而使攻击者的更新直接改变防御者。作者提出了 PARRY 框架，该框架通过多智能体强化学习在多轮博弈中对源自同一语言模型的攻击者与防御者进行联合训练，从而将在线自博弈应用于多轮安全对齐。在默认的 PARRY-Shared 变体中，攻击者是附加在防御者当前权重上的低秩适配器，既实现了协同演化，又确保攻击者的梯度永远不会修改防御者的权重；同时，带折扣剩余回报的轮级守卫奖励可惩罚导致后续越狱的早期让步，轨迹级的大模型评审则惩罚过度拒绝。面对 X-Teaming（一个自适应多轮攻击框架，其对话长度超过训练博弈的两倍以上），PARRY-Shared 在 Qwen3-8B、Qwen3.5-9B 和 Qwen3.8-27B 上将攻击成功率降低了 31 至 47 个百分点，同时保持了通用能力和良性回答率，显著优于单轮对抗强化学习与多轮监督微调等基线方法。这些结果表明，在线自博弈无需预先收集的对抗对话或能力更强的攻击者模型，即可训练出对自适应多轮攻击的鲁棒性。

---

## 298. $Σ_0$: From Human Interaction and Motion to Humanoid Loco-Manipulation

**arXiv ID:** 2612.23701 | [PDF](https://arxiv.org/pdf/2612.23701v1)

**作者:** Zerong Guan `[一作]` (Harbin Institute of Technology), Weili Guan `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Video` `Image` `Text` `Multimodality` `Sequential`

本文研究了人形机器人运动操作（loco-manipulation）这一难题，即机器人需在适应不同初始状态、调整全身运动的同时保持手与物体的交互。作者指出，采集同步的全身遥操作演示成本高昂，而第一人称视频则能以互补的粒度提供可扩展的监督信号：细粒度的手腕与指尖轨迹用于物体交互，稀疏的骨骼运动用于全身协调。为此，他们提出了Σ0——一个视觉-语言-动作框架，通过手部动作预测学习交互先验，并通过联合重建观测到的骨骼运动及其未来演化来学习协调先验；在机器人监督的后训练阶段，策略以本体感知为条件，通过串行交叉注意力融合两种先验，直接预测机器人本体的身体与手部动作，无需对人类预训练轨迹进行重定向。在六项SIMPLE任务上，Σ0取得了92.8%的成功率，比最强基线高出8.1个百分点。此外，在采用相同的UnifoLM机器人后训练设置下，Σ0每项任务仅使用10个任务特定演示即可达到83.3%的成功率，而未采用人类先验预训练的变体需要100个演示才能达到75.0%，这支持了互补的人类先验可实现数据高效人形机器人控制的观点。

---

## 299. CIFR: Reinforcing Persona Robustness and Fidelity

**arXiv ID:** 2612.23695 | [PDF](https://arxiv.org/pdf/2612.23695v1)

**作者:** Rui Xu `[一作]` (Fudan University), Libo Wu `[通讯]` (Fudan University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Text` `Benchmark`

角色提示（persona prompting）通过指示大语言模型以某一给定身份的人来作答，会系统性地扭曲模型行为：无关的身份会将刻板印象渗入本不相关的推理过程，而相关的身份却常被忽视。以往的干预手段已被证明并不充分——基于提示的去偏被反复证明无效，而推理阶段的方法则会压平所有角色行为，在消除身份泄漏的同时也抹去了合理的个性化。作者认为，根本原因在于一种深层张力：角色模型既应对匹配的身份具备专业优势，又应对无关属性保持稳健，还应对具有等级差异的相关属性保持忠实度；然而任何使模型忽略身份的机制，同时也消除了使角色提示有用的专业信号。为解决这一问题，他们提出CIFR——一种强化学习方法，将上述诉求操作化为奖励函数：对每个样本分别展开中性、无关和相关三类角色提示，惩罚无关角色下的决策偏移（反事实不变性），奖励相关角色在专业等级上的忠实度排序正确性，并保持准确率。在Principled-Personas基准上，CIFR将无关角色导致的决策偏移率从23.4%降至6.1%，忠实度（Kendall's τ）从0.31提升至0.58，同时准确率与角色盲的强化学习对照方法相当，且未引入新的谄媚行为。

---

## 300. The Arithmetic of Nontermination in Linear Constraint Loops

**arXiv ID:** 2612.23692 | [PDF](https://arxiv.org/pdf/2612.23692v1)

**作者:** Xukun Wang `[一作]` (Soochow University), Hu Tan `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Logic in Computer Science` `Computational Efficiency`

本文研究了由单个有理系统 Ax+Bx'≥h 在任意维数 d 下定义的线性约束循环中，具有自由初始状态的非终止性问题的计算复杂度。作者证明了有理非终止性属于 NP，即存在一个简短的证书，即使在不存在满足有理数域上最终线性递推的执行的情况下，也能产生一条无限有理执行。他们引入了"容许正整数 m"的概念——即存在某条无限执行始终停留在 m⁻¹ℤ^d 上——并证明判定这样的 m 是否存在属于 NP，实数域上的非终止性同样属于 NP。然而，检验一个给定的 m 是 EXPSPACE-困难的，即使每个更大的分母都允许一个常数执行。对于整数矩阵 A 和 B，作者计算了阈值 M 和 B₀，使得对每个整数 h，若分母谱非空，则它包含 M 且具有可计算的 gcd g，且当 m≥B₀ 时，容许性等价于 g 整除 m。他们进一步证明，当 d≤3 或 A 与 B 的行空间交集维数至多为二时，允许无限整数执行的整数阈值 h 的集合构成一个半线性集，而整数非终止性的可判定性仍是一个开放问题。

---

## 301. AnoCalib: Unified Anomaly-aware Feature Calibration for Zero-shot Industrial Anomaly Detection

**arXiv ID:** 2612.23687 | [PDF](https://arxiv.org/pdf/2612.23687v1)

**作者:** Tianyi Ma `[一作]` (HuaZhong University of Science and Technology), Yu Zhou `[通讯]` (HuaZhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Domain Adaptation` `Representation Learning` `Transformer` `Vision Language Model` `Prompt Engineering` `Contrastive Learning` `Image` `Text` `Multimodality`

零样本工业异常检测（ZSAD）旨在无需目标域训练数据的情况下定位工业缺陷，其依赖于视觉基础模型（VFM）并结合相应的评分机制，通过度量跨图像的区域差异（如MuSc）或图像-文本相似度（如WinCLIP）来实现异常定位。由于这些评分策略依赖于VFM特征区分异常样本与正常样本的能力，而VFM主要针对常见物体类别的语义识别进行优化，难以感知工业场景中种类繁多的视觉异常，因此作者提出了AnoCalib——一种即插即用、可在测试阶段学习的异常感知特征校准方法。AnoCalib包含三个组成部分：一个在测试时可训练的适配器，用于向VFM注入异常感知能力；一个包含三项目标的校准损失（将特征与提示文本对齐、区分不同类型的异常、增强困难样本的可判别性）；以及一种无标签冷启动策略，可自动筛选伪正常图像并合成伪异常样本以用于测试阶段训练。大量实验表明，AnoCalib能够持续提升多种ZSAD框架的性能，使AnomalyCLIP的F1分数和AUPRO分别提升22.9%和11.0%，使MuSc的F1分数和AUPRO分别提升4.4%和1.4%。

---

## 302. Are LLM Rankers Worth It? Compact Fine-Tuned Rankers on Two Financial Retrieval Tasks

**arXiv ID:** 2612.23681 | [PDF](https://arxiv.org/pdf/2612.23681v1)

**作者:** Yuzhen Hu `[一作]` (University of Houston), Kikwang Kim `[通讯]` (University of Houston)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Finance Related` `Benchmark`

本文考察了基于大语言模型（LLM）的相关性排序所带来高昂推理成本是否物有所值，抑或采用紧凑模型的监督学习是更为经济的替代方案，并在两种金融信息检索场景中展开研究。在开放语料基准FiQA上，对紧凑的MiniLM重排序器进行微调仅能带来有限的提升（nDCG@10最多从0.347升至0.351），作者将这一结果归因于证据可获取性与监督质量两方面的限制：四分之一的测试查询在其BM25前100个候选文档中不存在任何已标注的相关段落，且这些候选文档中有98.7%未被标注。已发表的LLM流水线PRISM在FiQA上的性能提升主要源于更强的检索器（OpenAI文本嵌入），而非GPT-5的重排序。在FinAgentBench上，检索被限定在单一文件内且专家对所有段落进行了标注，作者的三模型MiniLM流水线在50支队伍中获得第二名，nDCG@5为0.723，超过PRISM（0.712），同时提供确定性的排序结果并避免了PRISM每次查询0.146美元的API成本。这些发现表明，基于LLM排序的价值取决于证据可获取性与监督质量，而当可靠标注可获得时，离线学习相关性可提供一种与昂贵的查询时推理相媲美的替代方案。

---

## 303. BLIP-Live-MoD: Learning to See Modalities on Demand for Proactive Streaming Video Understanding

**arXiv ID:** 2612.23680 | [PDF](https://arxiv.org/pdf/2612.23680v1)

**作者:** Dominick Reilly `[一作]` (Salesforce AI Research), Honglu Zhou `[通讯]` (Salesforce AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Representation Learning` `Transformer` `Vision Language Model` `Video` `Multimodality` `Benchmark`

主动式视频理解模型通常在固定的视觉输入上运行，忽略了深度、注视等模态中可能存在的有用信息，而对所有可用模态进行持续观测会带来巨大的感知与计算开销，甚至可能导致性能下降。为解决这一问题，作者提出了 BLIP-Live-MoD 框架，使主动式模型能够在整个视频流中动态选择要观测的模态。该方法使用可学习的主动探针从视觉编码器的中间层特征中提取信息，并将这些表征纳入流式历史，同时通过一个主动模态控制机制联合预测是否需要作出响应以及接下来应观测哪些模态。作者设计了一种采用置信度感知模态标注（Confidence-aware Modality Labeling）的两阶段训练策略，可从真实答案的似然中导出模态选择监督信号，而无需显式的选择标注。作者在涵盖第一人称与第三人称视角的五个基准上进行了评估，并推出了多模态主动式基准（MM-ProBench），这是一个包含 1,002 个经人工核验的、由注视和深度触发的主动式事件的第一人称基准。在 MM-ProBench 上，BLIP-Live-MoD 取得了 37.0 的平均 F1 分数，比始终开启的多模态感知高出 8.8%；在 ProactiveVideoQA-EGO 上，它取得了 46.3 的 PAUC，与始终开启的多模态感知性能相当，但每个时间步观测的帧数减少了一半，估计能耗降低了 2.1 倍。

---

## 304. PaRD-Act: Persona-as-Rationale Distillation for Activity-Chain Generation

**arXiv ID:** 2612.23686 | [PDF](https://arxiv.org/pdf/2612.23686v1)

**作者:** Guoliang Feng `[一作]` (University of Minnesota), Seongjin Choi `[通讯]` (University of Minnesota)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Knowledge Distillation` `Explainability and Interpretability` `Chain-of-Thought` `Tabular` `Sequential`

活动链用于描述个体日常活动与出行的序列，包括活动类型、地点、持续时间以及交通方式，是出行行为分析与交通规划的重要基础。现有方法通常利用人口统计属性来生成超出家庭出行调查（HTS）有限样本规模的活动链，但普遍缺乏能够显式表征活动链所对应行为情境的可编辑人物画像（persona）。为弥补这一不足，本研究提出了PaRD-Act（面向活动链生成的人物画像即推理依据蒸馏方法），这是一种师生框架，可将基于调查数据的行为表征迁移至一个紧凑的活动链生成器。教师模型采用溯因推理，从受访者的人口统计信息与观测到的活动链中构建合理的人物画像及行为推理依据；而紧凑的开放权重学生模型则在这些解释与观测活动链的基础上，通过条件极大似然训练学习其逆向生成关系，从而仅凭人口统计属性即可依次生成活动链的各个组成部分。该框架进一步对个体输出进行校准，使其与观测活动的总体分布保持一致。在来自美国明尼阿波利斯—圣保罗、英国英格兰、荷兰以及澳大利亚墨尔本的四套家庭出行调查数据集上，与六种活动链生成基线方法相比，在相同的候选样本筛选与学校活动修复条件下，PaRD-Act在全部四个区域均优于所有基线方法，其真实度得分比最强的对齐基线低7%—13%。

---

## 305. CoPI: Efficient Near-State Replay for Speculative Decoding with Linear Attention

**arXiv ID:** 2612.23679 | [PDF](https://arxiv.org/pdf/2612.23679v1)

**作者:** Wenfeng Wang `[一作]` (Shanghai Jiao Tong University), Chao Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text`

在采用线性注意力的推测解码中，需要恢复已接受前缀的循环状态，但为每个候选序列保存状态会消耗大量内存，而重放紧凑更新则会占用验证所需的GPU资源。为了解决这一权衡问题，CoPI被提出作为一种存内处理架构，它在高带宽内存中紧邻循环状态重放已接受的更新，在处理状态分块的同时预取更新因子，并逐层独立释放，从而使重放能够与GPU计算重叠。基于轨迹的仿真覆盖三个模型系列，并纳入了内存争用与同步开销，结果显示相较于GPU重放，线性模块最高可加速14.0%，验证阶段最高可加速22.6%，且两项计时均包含状态提交。

---

## 306. Faithful but Wrong: Romanized Code-Mixed Queries Break Retrieval While Faithfulness Metrics Barely Move

**arXiv ID:** 2612.23682 | [PDF](https://arxiv.org/pdf/2612.23682v1)

**作者:** Srinivasa Sai Chava `[一作]` `[通讯]` (Boston University), Srinivasa Sai Chava (Boston University)

**关键词:** `Computation and Language` `Retrieval` `Generation` `Data-Centric Learning` `Transformer` `Retrieval-Augmented Generation` `Large Language Model` `Text` `Benchmark`

本文研究了罗马化代码混合查询（即用户使用拉丁字母拼写自身语言并夹杂英语）对检索增强生成系统的影响，揭示出一种标准监控体系中的忠实性指标无法检测到的关键失效模式。作者使用一个包含421条查询的测试集，涵盖泰米尔语、泰卢固语和印地语，其罗马化形式均经过完整的人工验证；研究发现，将查询罗马化对检索性能的损害比使用完全不同语言进行查询更为严重：相对于所测试的最强检索器，英语查询的nDCG@10比罗马化查询高出+0.1426（p = 4.4×10⁻¹⁷），这一模式在全部9种"语言×编码器"组合中保持一致。这种损害会传导至生成的答案，正确率下降了21.6个百分点，然而生产系统通常监控的忠实性指标对此退化却基本不敏感——词汇层面的有据性（groundedness）没有显著变化（−1.0个百分点，p = 8.2×10⁻¹），两个基于蕴含关系的忠实性模型仅分别下降4.2和6.6个百分点，其敏感度比正确率低5.2倍和3.3倍，不过置信区间较宽（[2.8, 17.9]和[1.7, 15.1]），这限制了我们对差异幅度的判断。作者将这一盲区归因于一种特定的不对称性：在实际生成的答案中，答案是否存在于检索到的上下文中会使正确率从68.5%骤降至2.3%，而有据性仅从79.9%变为71.3%，这表明有据性指标无法捕捉检索内容是否真正正确。作为一种部分补救措施，论文表明对原始查询、其基于规则的音译结果以及一次大语言模型改写进行排序融合，可弥合34.4%的性能差距；作者还刻画了原生文字检索对字符噪声的容忍程度。

---

## 307. REEL: Learning a Video Retriever to Match Event Order and Local Content

**arXiv ID:** 2612.23739 | [PDF](https://arxiv.org/pdf/2612.23739v1)

**作者:** Seonwoo Choi `[一作]` (Korea University), Donghyun Kim `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Video` `Text` `Multimodality`

视频搜索查询可以指定事件顺序，或仅描述局部内容，因而与给定视频只有部分相关性。现有基于多模态大语言模型的嵌入模型将每条查询和每个视频压缩为单一的全局嵌入（通常是某个指定标记位置的隐状态），并通过这些全局嵌入之间的余弦相似度对视频进行排序。作者诊断发现，仅靠这种全局相似度难以处理事件顺序判别和部分相关性检索问题，而由同一嵌入器计算得到的顺序相似度和局部相似度（基于查询标记与视频片段的表示）可以对其进行补充。他们提出的框架 REEL 训练嵌入器以增强局部相似度、利用对相同事件重新排序的负例查询来锐化顺序相似度，并使全局相似度的分布保持接近原始嵌入器的分布；随后通过一个轻量级的自适应相似度融合模块，依据查询及其候选视频将这三种信号进行融合。应用于 WeMM-Embedding-2B 时，REEL 在 VideoComp 上将事件顺序判别能力提升最多 19.2，并在下游 CoM2 时序定位 mIoU 上将部分相关性检索提升 10.7，且在不同骨干网络和不同模型规模上均取得了一致的增益。

---

## 308. Payoff-Lifted Physics-Informed Deep Operator Networks for Option Pricing under Jump-Diffusion and Stochastic-Volatility Models

**arXiv ID:** 2612.23744 | [PDF](https://arxiv.org/pdf/2612.23744v1)

**作者:** Alok Kumar `[一作]` (Indian Institute of Technology Mandi), Rajendra K. Ray `[通讯]` (Indian Institute of Technology Mandi)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Stochastic Differential Equation` `Ordinary Differential Equation` `Finance Related` `Physics Related`

本文探讨了一个统一的物理信息学习框架能否同时处理收益函数的不规则性、捕捉非局部跳跃动力学，并在多种市场条件下准确为期权定价。作者提出了一种收益提升型物理信息DeepONet（PI-DeepONet），将解析收益结构嵌入到以参数为条件的解算子中，仅从控制方程学习残差修正而非完整的定价解，且无需带标签的解数据。该框架采用了GELU激活函数、时间切片梯形求积、混合精度Adam优化器以及设备端float64精度的L-BFGS优化。在涵盖Merton、Kou、局部波动率与非线性波动率模型的六个非光滑基准测试中，该方法的最大误差介于1.8×10⁻⁹至1.2×10⁻⁸之间，而在一个光滑基准上的误差为1.7×10⁻⁷；同时，希腊字母的均方误差在非光滑基准上保持在10⁻¹²以下，整体低于10⁻⁹。与在相同GPU硬件上复现的物理信息神经网络（PINN）相比，PI-DeepONet实现了最高2.1倍的加速，且GPU显存消耗不足其一半。对于齐次定价方程，Black-Scholes提升可使误差降低8至31倍，而参数条件化解算子可实现毫秒级推理以应对未见过的市场机制。当借助欧式价格提升与基于互补性的损失函数扩展至Heston模型下的美式看跌期权时，该框架的定价误差相较于近期一种耦合PINN方法降低了约七倍，从而确立了收益感知型物理信息算子学习作为一种精确、高效且可复用的期权定价框架的广阔前景。

---

## 309. From Macroscopic Congestion to Microscopic Lane-Change Decisions: A Pigouvian-Inspired Coordination Framework

**arXiv ID:** 2612.23725 | [PDF](https://arxiv.org/pdf/2612.23725v1)

**作者:** Kexin Wang `[一作]` (University of Southern California), Ruolin Li `[通讯]` (University of Southern California)

**关键词:** `Multiagent Systems` `Autonomous Driving` `Optimization`

本文针对互联自动驾驶车辆（CAVs）的车道变换决策协调问题——即如何从系统层面提升交通效率——提出了MAPLE框架。该框架受庇古税（Pigouvian）机制启发，通过序贯最优响应将宏观拥堵目标与微观车道变换决策相联系。在该框架中，每辆CAV在前序CAV已作出承诺的条件下，选择能使其一阶预测拥堵影响最小化的车道，从而使先前的选择为后续到达状态预测提供信息，同时不改变先前已分配的成本。作者证明，这一决策结构可在单次前向传递中实现协调，每辆CAV至多需要三次候选成本评估；并给出了泰勒余项分析，用以界定边际得分与非线性预测拥堵成本之间的差异，从而导出选择遗憾（selection-regret）保证，以及序贯选定的车道选择优于"保持原车道"参考策略的充分条件。该协调机制依赖每辆CAV一次性的基础设施信息交换，同时将执行交由现有车辆控制器完成。在六种需求场景、CAV渗透率为50%的条件下，相对于在统一执行器下的四种传统车道变换方法，MAPLE将平均延误降低9.5%–21.3%，将平均通行量提高7.3%–17.9%；此外，与面向协调的方法的对比评估、在重建的US-101路段上的评估以及在不同执行控制器下的评估，均表明该方法具有交通效率优势，并与现有车辆级控制相兼容。

---

## 310. Oral3R: Feed-Forward 3D Dental Surface Reconstruction From Five Intra-Oral Photos

**arXiv ID:** 2612.23706 | [PDF](https://arxiv.org/pdf/2612.23706v1)

**作者:** Weizhen Wang `[一作]` (ShanghaiTech University), Zhiming Cui `[通讯]` (ShanghaiTech University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Domain Adaptation` `Data-Centric Learning` `Image` `Point Cloud` `Mesh` `Biomedical Data`

正畸治疗中常规拍摄的五张口内照片缺乏评估空间关系与形态变化所需的三维表面几何信息，而从这类数据中恢复牙弓及邻近牙龈的三维表面极具挑战性，原因在于视角稀疏且未经标定、釉质纹理微弱以及存在镜面反射。现有方法要么依赖预定义的形状统计模型，可能限制患者个体化的几何细节；要么利用生成式先验，存在引入解剖学上失真几何的风险。本文提出 Oral3R，这是一个前馈式框架，可从五张口内照片联合重建牙弓与邻近牙龈，无需相机参数，也无需测试阶段的几何优化；其分层架构将多视角点图全局预测与局部咬合面增强相结合，从而同时恢复连贯的牙弓几何形态与精细的牙冠形态。该模型在由口内扫描（IOS）生成的合成渲染图像以及真实临床照片与 IOS 配对数据上进行训练，采用渐进式双域几何学习策略，依次训练全局预测网络与局部增强网络，并使二者从像素对齐的合成监督逐步过渡到混合域自适应。在真实数据上，Oral3R 在牙面重建上取得 0.350 mm 的倒角距离，在完整牙面重建上取得 0.618 mm 的倒角距离，优于现有对比方法。

---

## 311. What's Lost in Leaderboards? Use-Case-Specific Criteria for Preference-Based LLM Leaderboards

**arXiv ID:** 2612.23694 | [PDF](https://arxiv.org/pdf/2612.23694v1)

**作者:** Rachel M. Kim `[一作]` (Carnegie Mellon University), Hoda Heidari `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Text` `Benchmark`

用于评估生成式人工智能模型的人类偏好排行榜通常仅记录用户更偏好哪个回复，却隐去了这些偏好的背后原因，从而限制了由此产生的排名的可解释性、有用性和有效性。本文考察了在排行榜式场景中二元偏好判断所依据的标准，涵盖三种常见的大语言模型使用场景：检索特定信息、编辑给定文本以及就人际关系进行反思。作者采用探索性的混合方法设计，结合对24名被试的出声思维访谈和一项面向448名大语言模型用户的调查，推导并验证了各使用场景下全面的评估标准。研究发现，大多数标准是特定于某一使用场景的，而非在各场景间共有，并且用户所浮现出的标准是以往论文未曾捕捉、也无法通过已有工作中的计算方法推导出来的。基于这些发现，本文讨论了针对特定使用场景的排行榜设计建议，以及在排行榜界面中引出多样化提示的替代方法。

---

## 312. SECI: Benchmarking Social Event Fidelity in Brain-Conditioned Video Understanding and Reconstruction

**arXiv ID:** 2612.23690 | [PDF](https://arxiv.org/pdf/2612.23690v1)

**作者:** Shuai Huang `[一作]`, Badong Chen `[通讯]`

**关键词:** `Artificial Intelligence` `Classification` `Generation` `Data-Centric Learning` `Video` `Graph` `Biomedical Data` `Multimodality` `Benchmark` `Magnetic Resonance Imaging`

仅凭视觉相似度无法确定基于大脑条件的视频重建是否保留了"谁关注谁、谁与谁交流、谁与谁互动"这类信息。为解决这一问题，作者提出了SECI（社会、情感与认知交互）基准，将8,100个CineBrain片段的机器生成事件图与32,400条参与者—片段观测关联起来，其中事件图在五个时间区间内编码言语、情感和有向交互。对156个代表性片段的独立标注得到的注意力F1分数为：同一时间区间一致时为0.322，当还要求行为主体身份与交互方向均匹配时降为0.179；对202个共同标注片段的盲审确认，在14个双方共同标记的案例中有13个在注视上一致，在6个案例中有3个在共享方向上一致。作者据此开发了NeuroSECI，并使用EEG、fMRI或二者结合的方式对五种解码器进行基准测试；五种联合解码器在行为主体出现的时间点上均优于训练先验，但在有向关系的宏平均F1上均未超越训练先验。录音交换使0.1%至13.8%的方向判定发生改变，但匹配录音并未带来明显的准确率优势。对200个留出片段的行人工复核，使原始NeuroSECI在37个注意力查询上的匹配F1从0.1724提升至0.5235，而录音交换仅使人工评分F1变化0.0011。对99个片段的进一步复核发现，在两种录音分配方式下，27个符合条件的查询中分别有16个与人类判断的方向一致；两名盲审读者确认了21个使用视觉筛选输入的重建中的原始行为主体与注视方向，而使用大脑筛选输入的重建中无一例得到确认。作者公开了SECI标注与基准代码，为在视觉相似度之外评估刺激特异性的社会事件保真度建立了框架。

---

## 313. Learning Affinities, Optimizing Identities: Minimum Cost Multicut for 3D Object Mapping

**arXiv ID:** 2612.23742 | [PDF](https://arxiv.org/pdf/2612.23742v1)

**作者:** Yuong Chen `[一作]` (ETH Zurich), Siyu Tang `[通讯]` (ETH Zurich)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Optimization` `Representation Learning` `Transformer` `Simultaneous Localization and Mapping` `Image` `Graph`

本文探讨三维物体建图这一难题——即将静态三维环境的多视角RGB观测解析为持久、具有空间定位的物体实体——并将该任务的核心建模为一个结构化的组合优化问题，而非依赖单一的端到端学习。在利用现成图像检测器提取逐帧物体掩码的基础上，多视角身份关联被建模为无向图上的最小代价多割（Minimum Cost Multicut）问题，其中节点代表单个掩码，边由成对相似度（affinity）加权。为给多割优化提供无偏的相似度估计，作者提出了一种新颖的Transformer模型，联合处理来自多视角二维观测的外观与几何线索；尽管该模型仅在合成室内数据上训练，却能可靠地泛化到域外场景。在预测相似度上优化多割所得的聚类结果显著优于以往的启发式方法，而将这一身份关联方法与现代现成图像检测器相结合，可在下游三维实例分割与边界框估计任务上取得最先进的零样本性能，甚至超越了基于前沿视觉-语言模型的流水线。作者认为，当任务具有清晰的数学结构时，将学习得到的局部感知与有原则的全局优化相结合，为扩大端到端三维训练规模提供了一种颇具吸引力的替代方案。

---

## 314. Physics Dogma: Fast and High-Fidelity Multiphysics Simulation for Robotic Applications

**arXiv ID:** 2612.23728 | [PDF](https://arxiv.org/pdf/2612.23728v1)

**作者:** Jinu Jeong `[一作]`, Mingyo Seo `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Ordinary Differential Equation` `Mesh` `Physics Related` `Benchmark`

本文提出了 Physics Dogma，一个面向机器人应用的多物理场仿真框架，适用于设计、评估、规划与学习等任务，而这些任务中物理实验或代表性数据可能无法获得。该框架将可变形机器人与多种物体和环境耦合在一起，支持可变形固体、壳体、液体、颗粒介质以及环境载荷。为了解决计算成本与物理保真度之间的矛盾，该引擎采用了降阶模型、图形处理器并行计算以及接触触发求解来降低计算开销，同时还提供了可微仿真的能力，使物理参数能够根据测量数据进行拟合。在评估中，在单个工作站上，16 种代表性任务类型中有 14 种的仿真平均运行速度快于实时（不含渲染开销）。该框架在涉及 Franka Emika Panda 机器人的场景中进行了测试，其物理响应通过四组实验对比和四组理论基准验证得到了确认。

---

## 315. CompJudge: Fine-Grained Comparative Evaluation using Multimodal LLM for Subject-Driven Generation

**arXiv ID:** 2612.23734 | [PDF](https://arxiv.org/pdf/2612.23734v1)

**作者:** Nam Hyeon-Woo `[一作]` (POSTECH), Ciprian Corneanu `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文针对多模态大语言模型作为评判者（MLLM-as-a-Judge）的评分难以区分主体驱动生成（SDG）图像中有误与无误样本这一局限展开研究——尽管相比传统的基于嵌入的评估方法，此类评判方式具有更好的可解释性且与人类判断更为一致。作者提出CompJudge方法，为MLLM-as-a-Judge引入比较能力，并依据比较结果对评分进行重新校准。为严格评估SDG评估器，作者还构建了CompILIAS诊断基准，该基准由三元组（参考图像、身份保持图像、身份退化图像）组成，并配有经过验证的二元真值标签，用以标明SDG图像是否保持了参考图像的身份。CompJudge相较于现有方法取得显著提升，在CompILIAS上提升8.9个百分点，在DreamBench++数据集上提升10.62至15.98个百分点，且这些改进在不同多模态大模型骨干网络和不同主体类别上均能稳定泛化。

---

## 316. R2DL: Feedforward Motion Compensation for Tendon-Driven Continuum Manipulators under Load Using RL-Guided Calibration

**arXiv ID:** 2612.23736 | [PDF](https://arxiv.org/pdf/2612.23736v1)

**作者:** Jonghyun Kang `[一作]` (Daegu Institute of Science and Technology), Minho Hwang `[通讯]` (Daegu Institute of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Convolutional Neural Network` `Reinforcement Learning` `Time Series` `Sequential`

腱驱动连续体机械臂在负载条件下的精确运动控制面临变形、摩擦和迟滞等难题，而利用标称腱指令进行标定可能使期望构型覆盖不足，从而限制前馈精度；同时反馈控制需要构型感知，这在手术中往往难以实现。为解决上述问题，R2DL 框架采用强化学习来标定前馈运动补偿：利用深度Q网络（DQN）根据骨架标记点反馈迭代调整腱指令，该DQN策略在50 g负载下训练一次，随后部署于0、50和100 g条件下以采集构型—指令数据对；时序卷积网络（TCN）从这些数据对中学习逆映射，并依据期望角度历史生成指令，无需运行时位姿或张力反馈。在平面单自由度机械臂上，分别训练的TCN在0、50和100 g负载下的平面内末端平均误差分别为1.93、1.67和1.62 mm；在100 g时，该误差比采用相同TCN架构但在标称指令数据上训练的模型低60%。另一个以已知负载为条件的模型在20、70和120 g等未见过的静态负载下平均误差为1.28–2.79 mm。

---

## 317. EnvDex: Learning Dexterous Manipulation with Environmental Contacts from One Object Trajectory and Scene Geometry

**arXiv ID:** 2612.23722 | [PDF](https://arxiv.org/pdf/2612.23722v1)

**作者:** Yicheng Ma `[一作]` (Zhejiang University), Huixu Dong `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Optimization` `Reinforcement Learning` `Point Cloud` `Sequential`

难以直接抓取的物体通常需要先与环境发生滑动或旋转（枢转）接触，才能实现最终抓取，而学习此类多阶段行为十分困难，因为接触状态的改变需要手指与手腕的协同运动，这类运动既难以示范，也难以通过强化学习探索发现。物体位姿轨迹可提供紧凑的任务引导，但并未指明所需的手部接触方式。EnvDex 针对这一问题，仅需单个物体位姿轨迹以及按任务重建的场景几何，即可学习带有环境接触的灵巧操作，无需以任务特定的机器人示范作为输入。系统通过接触重置状态生成器合成抓取构型，并在其之前的非抓取帧中反向搜索，结合模态条件化的机械可行性筛选、逆运动学与碰撞检测，构建在时间上相互兼容的重置状态，覆盖滑动（Slide）、枢转（Pivot）与抓取（Grasp）三种模式。基于这些重置状态，局部过渡强化学习阶段在局部物体运动过渡上训练一个共享的目标条件教师策略，采用自适应重置与成功回滚状态传播；随后通过全任务强化学习对策略进行优化，以实现连续的全任务执行。最后，将成功的教师回滚轨迹蒸馏为点云视觉运动策略，用于真实世界部署。在五项任务上，EnvDex 在两个仿真机器人平台上实现了超过 99% 的全任务成功率，并在真实世界的 UR5e-LEAP 平台上以蒸馏后的视觉运动策略取得 35%–70% 的成功率。

---

## 318. VeriTile: Machine-Checked Verification of Triton Kernels with LLM Agents

**arXiv ID:** 2612.23724 | [PDF](https://arxiv.org/pdf/2612.23724v1)

**作者:** Zenan Li `[一作]` (ETH Zurich), Kaiyu Yang `[通讯]` (Princeton University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Computational Efficiency` `Optimization` `Large Language Model` `Agentic AI` `Benchmark`

GPU 内核可能会在训练和推理过程中造成静默的错误，而形式化验证原则上能够为所有合法输入（而非仅少数测试用例）证明程序的正确性，但要验证真实世界的内核却很困难，原因在于需要忠实的形式化模型、浮点数的处理以及大量的手工证明工作。VeriTile 通过提供一个使用 Lean 证明助手来验证用 Triton 编写的内核的框架解决了这一问题：它将 Triton 嵌入 Lean 并赋予其形式化语义，使开发者几乎可以逐行转写内核并将性质陈述为定理；对于浮点运算，它通过证明在若干重写规则下的等价性来处理，这些重写规则要么在 Lean 中被形式化地证明，要么通过统计测试加以验证并作为显式假设保留。为减少证明工作量，作者提出了 TileProver，它为大语言模型智能体配备了可复用的引理和专门的策略（tactic），用于生成可由 Lean 检查的证明。他们还构建了 VeriTileBench，这是一个包含 518 个验证任务的基准，取自 TritonBench-G、PyTorch 与 Triton 的 issue 以及预训练工作负载。在该基准上，VeriTile 形式化了 417 个任务，证明了 177 个真实算术正确性目标中的 176 个，并解决了 417 个浮点等价性目标中的 391 个；此外，引理库和策略提升了在所评估的每一种大模型与智能体框架下的证明成功率。

---

## 319. Distance-Decaying Core Decomposition

**arXiv ID:** 2612.23693 | [PDF](https://arxiv.org/pdf/2612.23693v1)

**作者:** Fanchen Bu `[一作]` (Korea Advanced Institute of Science and Technology), Francesco Bonchi `[通讯]` (Intesa Sanpaolo)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

经典k核仅刻画直接邻居连接，而距离广义核虽纳入多跳邻居却对所有跳数赋予相同权重，这与影响力随距离衰减的直觉相悖。本文提出距离衰减核（distance-decaying cores）这一凝聚子图模型，能够刻画影响力随距离递减的特性，并同时推广了k核与距离广义核，且给出了相应的核分解方法。为避免反复计算全源最短路径，作者提出了BiFiPeel算法，该精确算法将重计算限制在较小的节点子集上。实验表明，距离衰减核比现有模型具有更真实的行为表现，并在影响力节点识别、稠密子图发现和最短路径估计等下游任务中整体优于现有模型；同时，BiFiPeel相比朴素算法实现了显著加速，平均快46.2倍，最高可达261.8倍。

---

## 320. GraphWrite-RL: Writable Graph Control with Source-Admissible Reinforcement Learning

**arXiv ID:** 2612.23703 | [PDF](https://arxiv.org/pdf/2612.23703v1)

**作者:** Guoliang Xu `[一作]` (Columbia University), James E. Corter `[通讯]` (Columbia University)

**关键词:** `Artificial Intelligence` `Retrieval` `Reinforcement Learning from Human Feedback` `Graph Neural Network` `Large Language Model` `Reinforcement Learning` `Retrieval-Augmented Generation` `Text` `Graph` `Benchmark`

本文提出了 GraphWrite-RL，一种用于多跳问答的强化学习方法：训练后的策略针对每个问题逐步构建一个临时图，从空状态出发，在阅读段落的过程中选择候选关系加以添加，从而使某一步添加的边能够引导后续的检索。为防止策略通过引用自己生成的图作为证据来获取奖励，本文引入证据账本（Evidence Ledger），将答案证据限定为作答前所阅读的原始段落，且正向奖励需同时满足与参考答案的 token 重叠以及对所引用段落的支持性检验通过。在 2WikiMultiHopQA、HotpotQA 和 MuSiQue 上，7B 策略取得了平均 45.33 的精确匹配和 54.13 的 F1，优于 GraphRAG-R1、Search-R1 以及基于提示的 KGEIR，但在单跳基准 PopQA 上比 Search-R1 低 1.58 个 F1 点。匹配的消融实验表明，同时提供候选关系与验证反馈可提升 F1，而在固定验证与写入反馈的条件下，使已接受的关系可用于后续检索可再带来 10.43 个 F1 点的提升。盲评评估者发现，在允许引用来源的训练设置下，35.83% 的答案能得到其所引用段落的充分支持，而在仅使用 F1 奖励时该比例为 23.17%；启用账本检验后，压力测试集中的 36 条陷阱轨迹无一获得正向奖励。

---

## 321. Lumo-2-PT: Post-Training Lumo-2 for Fine-Grained Language Control

**arXiv ID:** 2612.23741 | [PDF](https://arxiv.org/pdf/2612.23741v1)

**作者:** Yongxin Zhang `[一作]`, Peng Sun `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Vision-Language-Action Model` `Text` `Multimodality` `Sequential`

本文提出了 Lumo-2-PT，一种视觉-语言-动作（VLA）策略，旨在逐动作地遵循细粒度的操作指令：人类可以用自然语言指定下一次动作的夹爪、物体和目标位置，而大语言模型规划器也可以使用同一接口来指挥机器人完成更长的任务。作者发现，在汇集的演示数据上微调 VLA 虽然能提升某项技能，却会导致先前学到的抓取能力被遗忘；为解决这一问题，他们使用动词及动词短语作为单个动作的类型标签，在 Astribot S1 上采集的 356 小时遥操作演示数据上，采用一种赌博机（bandit）算法依据验证损失动态调整 15 种动作类型各自的采样概率。与固定采样相比，这种基于赌博机的采样在平均验证损失以及大多数单个动作类型的验证损失上都更低。作者将这一后训练方案分别应用于 Lumo-2 和 π0.5 的同一数据集，得到 Lumo-2-PT 和 π0.5-SFT；在实体 Astribot S1 上和仿真中，Lumo-2-PT 在遵循细粒度指令方面的总体成功率均高于预训练的 Lumo-2，并且在实体机器人上，它在单条指令和人类编写的指令序列两种设定下都优于 π0.5-SFT。最后，作者展示了 Lumo-2-PT 可作为大语言模型规划器在长时程货架整理任务中的执行策略：GPT-6.1 Sol 根据高层目标规划出一系列物体转移步骤，而 Lumo-2-PT 负责执行每一次转移所对应的细粒度指令。

---

## 322. When Redaction Breaks Debugging: Measuring and Mitigating Diagnostic Information Loss in LLM Agent Traces

**arXiv ID:** 2612.23685 | [PDF](https://arxiv.org/pdf/2612.23685v1)

**作者:** Chaitanya Anne `[一作]`, Satya Chalavadi `[通讯]`

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文研究了应用于大语言模型（LLM）智能体轨迹的脱敏流水线在保护个人数据的同时，如何影响调试者诊断身份相关故障的能力，并通过一个合成的支持型智能体测试平台、一个训练好的探针、四个LLM评审器、Microsoft Presidio以及真实LLM智能体所犯的身份错误，在诊断效果与隐私保护两个维度上对十种脱敏视图进行了比较。作者发现，只有当脱敏视图保留了定义身份故障所必需的"可比较性"时，身份故障才会在脱敏后消失：像<EMAIL>这样的类型化占位符使三个评审器无法看到94%–100%的注入式身份故障，并在一个预先设定的留出研究中隐藏了全部自然发生的身份错误（79例中为0例，而完整轨迹上为35例）；而像<EMAIL_1>这样的编号占位符虽保留了注入式故障，却只保留了79例自然错误中的15例，原因是智能体依靠部分标识符（例如"手机号尾号为5349"）来区分不同客户，而编号占位符切断了这种关联。作者提出的主要贡献是"派生令牌"，即把某个片段与其完整值对应的令牌关联起来（例如<PHONE_2.last4>），这将自然故障的检测数提升到79例中的27例（预先设定的主要检验，精确McNemar检验p=0.0018），但该增益取决于检测器能否捕获大多数完整值：在召回率为85%和100%时增益保持（分别提升12.7和13.9个百分点），而在召回率降至70%及以下时便消失；使用Presidio时增益降至2.5个百分点（p=0.77）。作者还指出，自然错误主要源自单一智能体（79例中的73例）；在隐私方面，检测器的覆盖范围和键的作用域远比令牌的拼写方式重要；Presidio使56%的轨迹仍残留可读标识符；而无内容视图曾导致某一评审器错误地指控表现正确的智能体陷入循环，直到其提示说明中写明重试规则为止。本文还区分了那些由构造方式必然决定的结果与通过实证测量得到的结果。

---

## 323. Mapping the interdisciplinary landscape of science: A topic-level investigation of disciplinary knowledge convergence

**arXiv ID:** 2612.23748 | [PDF](https://arxiv.org/pdf/2612.23748v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries` `Classification` `Representation Learning` `Text` `Graph`

本研究考察了科学的跨学科格局以及研究主题内部跨学科知识整合的维度，而这两个方面此前尚未得到充分探索。作者在主题层面，对2000年至2022年间所有科学学科的跨学科研究进行了测绘，开发了一种基于语义表示的论文级学科分类方法，并提出了一种基于引文的新型指标——跨学科引文充分性（cross-disciplinary citation sufficiency, CCS），用以近似衡量跨学科知识整合的水平。通过分析3300万条Web of Science论文记录，他们揭示出一种异质性的格局：学科多样性与知识整合并非始终一致——高多样性主题占据科学地图的中心位置，而专门化主题则位于边缘；社会科学与人文学科主题表现出最高的多样性，但知识整合程度最低，而生物医学与健康科学在两个维度上均得分较高。对10万余个研究主题的纵向分析显示，五大主要领域的平均跨学科性均有所提升，这一结果将以往仅限于特定领域或其他分析单元的研究发现加以拓展。作者得出结论认为，仅有学科多样性并不能保证形成整合型的跨学科研究，因此强调了促进知识整合的重要性，并将所绘制的科学地图作为一种识别跨学科前沿的工具。

---

## 324. Controlling False Discoveries via Auditing Scientific Agents

**arXiv ID:** 2612.23740 | [PDF](https://arxiv.org/pdf/2612.23740v1)

**作者:** Ziang Liu `[一作]` (Cornell University), Jennifer J. Sun `[通讯]` (Cornell University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Data-Centric Learning` `Agentic AI` `Biomedical Data` `Benchmark`

科学发现智能体能够在单一数据集上检验数百个假设，但通常由同一智能体决定报告哪些结果，这引发了对虚假发现的担忧。作者在具有已知真实结果（ground truth）的合成与半合成环境中评估了五种智能体系统，发现尽管这些智能体能识别出大量真实候选结果，但其报告的结论中有18%–66%是虚假的。为解决这一问题，作者提出了"审计式发现"（Audited Discovery）——一种与具体智能体无关的协议，将探索与报告分离：智能体在数据的一部分上进行探索并登记候选结论，随后这些结论在探索阶段未使用的保留数据上进行检验，并在错误发现率（FDR）控制下筛选出待报告的结果。在全部五种智能体上，审计将观测到的FDR降至最多1.3%，并改善了可靠性—产出前沿：在匹配的观测FDR水平下，其报告的真实发现数量多于在探索数据上进行校正的做法，也多于智能体自身的报告方式，部分原因在于它恢复了智能体曾遗漏的真实结论。然而，与智能体自身未加控制的报告相比，审计使某一智能体的真实发现增加了63%，而对另外四种智能体则减少了5.5%–35%，这表明产出上的权衡在不同智能体系统之间并不一致。在真实神经科学数据上，盲评专家判定经审计筛选出的结论比仅通过单次留出检验的结论更为可信。综合来看，这些结果支持将审计式发现作为一种在扩大探索规模的同时保持所报告发现可靠性的机制。

---

## 325. DeCaF: Decoder-Calibrated Flow Matching Preserves Stimulus Information in Synthetic Visual EEG

**arXiv ID:** 2612.23737 | [PDF](https://arxiv.org/pdf/2612.23737v1)

**作者:** Moritz Nicolas Andres `[一作]` (Athinoula A. Martinos Center for Biomedical Imaging), Sheraz Khan `[通讯]` (Athinoula A. Martinos Center for Biomedical Imaging)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Retrieval` `Representation Learning` `Flow-based Model` `Image` `Biomedical Data` `Time Series`

现有的神经活动生成模型已能够合成与真实记录试次在波形和频谱统计上高度匹配的、针对自然图像的脑电（EEG）反应，但这些合成反应是否仍保留有关诱发图像的信息此前尚未被直接检验。本工作通过一个脑电到图像的解码框架对合成脑电进行评估，既衡量从合成脑电中检索图像的效果，也衡量在合成脑电上训练的解码器向真实记录迁移的效果；在该评估下，若干现有生成器尽管在信号统计上相匹配，却丢失了大部分图像特异性信息。作者提出了解码器校准流模型（Decoder-Calibrated Flow，DeCaF），这是一种以图像为条件的流匹配模型，在训练过程中由一个冻结的脑电解码器进行校准，以奖励可恢复的刺激信息。在 THINGS-EEG2 数据集上，DeCaF 在所测试的生成器中取得了最高的检索性能，其合成试次训练出的解码器向真实脑电迁移的效果最佳，且与记录的单试次相比频谱距离最小。用 DeCaF 试次增广真实记录后，平均真实脑电上的前5检索准确率从 71.8% 提升至 82.6%，增益约为最强基线的三倍，且在单试次上也观察到最大幅度的提升，这表明合成脑电可以作为补充数据用于神经科学研究和视觉脑机接口。

---

## 326. Saturn: the frontier time-series foundation model for physical systems

**arXiv ID:** 2612.23735 | [PDF](https://arxiv.org/pdf/2612.23735v1)

**作者:** Riccardo Maggioni `[一作]` (Forgis), Federico Martelli `[通讯]` (Forgis)

**关键词:** `Machine Learning` `Representation Learning` `Anomaly Detection` `Computational Efficiency` `Robotic Intelligence` `Data-Centric Learning` `Contrastive Learning` `Auto Encoder` `Time Series` `Benchmark` `Physics Related`

本文探讨了从时间序列传感器数据中学习物理系统有效表征这一难题，指出现有的时间序列基准模型与基础模型并不契合制造业、机器人学和能源基础设施的实际需求。作者归纳出任何物理系统都必须回答的三个关键问题——运行状态识别、相对标称运行的漂移检测以及事件预测——并指出已有基准仅能逐一覆盖这些问题，从未同时涵盖。为弥补这一空白，他们提出了CAFE基准，该基准在来自46个公开数据集的传感器轨迹上评估冻结表征在同时回答上述三个问题所需的动力学信息编码方面的表现。评估结果显示，现有时间序列基础模型并未随规模扩大而学到更好的物理系统状态表征：在数十亿乃至数千亿观测数据上训练的模型在CAFE上反而败给规模小得多的模型，其模型容量被用于复现原始波形而非底层动力学。为此，作者提出Saturn——一个仅在合成数据上预训练的模型，它通过潜空间预测任务学习紧凑的物理系统表征：给定某一时间窗口的时间拉伸副本，模型须预测该拉伸因子，从而迫使表征编码诸如机器转速等具有物理意义的信息，同时借助对比项防止表征坍塌。Saturn-10M与Saturn-20M在CAFE上取得了最高的两个Elo评分，参数量却比领先的预测模型少至多30倍，使Saturn成为迈向面向物理系统的统一基础模型的第一步。

---

## 327. EA-IID: Exposure-Aware Intrinsic Image Decomposition for Exposure Correction

**arXiv ID:** 2612.23714 | [PDF](https://arxiv.org/pdf/2612.23714v1)

**作者:** Hyunjun Koh `[一作]` (Soongsil University), Heewon Kim `[通讯]` (Soongsil University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Restoration` `Image`

本工作从内在图像分解的视角重新审视曝光校正任务——即从欠曝或过曝输入中恢复曝光良好的图像。现有方法大多学习直接的RGB到RGB映射，而未显式地将曝光不变的场景属性与曝光相关的外观进行解耦；与之不同，所提出的曝光感知内在图像分解方法（EA-IID）显式地将曝光不变的反射率与曝光相关的明暗分量分离，促使同一场景在不同曝光下的反射率保持一致，并对相应的明暗分量进行校准以重建标准曝光。由于真实场景缺乏真实的反射率标注，该方法依赖预训练内在分解模型提供的伪反射率估计，并采用不确定性感知监督结合跨曝光一致性正则化。在内在本征分解与曝光校正两类基准上的实验表明，EA-IID能够在不同曝光水平下产生更为一致的反射率，并取得当前最优的曝光校正性能。

---

## 328. Do AI Reviewers Ask for More? Experiment Requests and Reviewer Follow-Up in Peer Review

**arXiv ID:** 2612.23720 | [PDF](https://arxiv.org/pdf/2612.23720v1)

**作者:** Zijun Zhang `[一作]` (Henan Agricultural University), Shikui Tu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computation and Language` `Large Language Model` `Text`

本研究考察了由人工智能生成的同行评审意见是否比人类撰写的评审意见要求作者补充更多实验，以及在作者完成这些要求后评审者会作何反应。作者将同一批论文（ICLR 2024 至 2026 年）的 AI 生成评审意见与人类撰写评审意见进行配对，利用大语言模型提取实验要求并标注作者的回应（并由人工标注者对样本进行校验），分析了 2026 年约 3,000 组评审配对。研究发现，AI 生成的评审意见平均每篇比人类撰写的评审意见多提出 1.12 项新的实验要求；不过在经 AI 编辑的评审意见中，只有大幅编辑的部分才表现出显著差异；四个大语言模型在独立评审论文时，即便在长度受限的条件下也提出了更多要求。尽管作者针对 AI 生成的评审意见补充了更多实验，但这些评审意见较少获得评审者的后续回应，且 2025 年在所要求的实验完成后，AI 生成评审意见的评分上调频率低于人类评审意见（27% 对 38%）。作者据此得出结论：AI 生成的评审意见要求了更多实验，但这些实验却更少得到后续跟进，这表明规范大语言模型在同行评审中使用的政策可能需要超出反驳（rebuttal）阶段，以应对评审者在反驳之后的义务问题。

---

## 329. Multigroup Max-Min Allocation of Indivisible Items

**arXiv ID:** 2612.23718 | [PDF](https://arxiv.org/pdf/2612.23718v1)

**作者:** Jabari Hastings `[一作]` (Stanford University), Omer Reingold `[通讯]` (Stanford University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了不可分割物品的多群体最大-最小分配问题，其目标是最大化一族任意交叠的个体群体中的最小平均效用——这一表述超越了仅针对特定规模的所有群体或仅针对显式列出的群体族进行优化的既有设定，从而将多群体视角从预测领域引入资源分配领域。作者表明，相对于在某一特定规模的所有群体上优化，在一个相关的子族上优化可以在社会福利方面带来任意大的改进，然而即使在单位需求估值下该问题仍是NP难的。对于多项式规模的显式表示群体族，他们证明事前问题可以表述为一个线性规划，其解可经舍整后获得事后的近似保证。他们的主要贡献针对隐式表示的、可能具有超多项式规模的群体族，在此情形下他们证明，只要能够访问一个合适的弱不可知学习器（weak agnostic learner），就足以高效地计算近似的事前分配，该结果依赖于与学习理论之间的联系。作者认为，这种与学习理论的关联可能在更广泛的线性规划近似问题中具有超出本文设定的应用价值。

---

## 330. HF-Font: Few-Shot Font Generation via High-Frequency Style Enhancement and Fusion

**arXiv ID:** 2612.23702 | [PDF](https://arxiv.org/pdf/2612.23702v1)

**作者:** Weiran Chen `[一作]` (Fudan University), Chunping Liu `[通讯]` (Soochow University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Contrastive Learning` `Image`

HF-Font针对少样本字体生成这一挑战展开研究，该任务旨在从少量字形参考中生成新字体，而现有方法由于对精细字形细节的捕捉不足，往往产生笔画错误、伪影和模糊等问题。其核心洞察在于：字符图像中的高频信息编码了独特的风格模式，如字形拓扑结构和笔画变化。为利用这一特性，该框架引入了一个风格增强模块，利用高通滤波器从参考图像中提取高频特征，从而改善风格提取效果。随后，通过风格-内容融合模块（SCFM）将这些风格特征与编码内容语义的逐分量码本相结合，以引导生成过程，并引入风格对比损失进一步促进高频特征的迁移。大量实验表明，HF-Font在多种字体风格和字符的定性与定量评估中均优于当前最先进的方法。

---

## 331. PRED: Proprioception-Aware Event-Stream Decomposition for Independently Moving Objects Segmentation and Forecasting on Humanoids

**arXiv ID:** 2612.23708 | [PDF](https://arxiv.org/pdf/2612.23708v1)

**作者:** Guanxiang Jing `[一作]` (University of Connecticut), Farhad Imani `[通讯]` (University of Connecticut)

**关键词:** `Robotics` `Segmentation` `Object Detection` `Object Tracking` `Robotic Intelligence` `Optical Flow` `Multimodality` `Sequential` `Benchmark`

与人协同作业的人形机器人需要检测并预测运动物体，事件相机可为该任务提供微秒级时间分辨率，但当人形机器人行走时，大多数事件源自其自身运动，而仅依赖事件的方法必须从所分割的事件中推断该运动，且无法预见它将如何继续。由于机器人已通过关节和惯性传感器测量自身运动，并发出驱动其下一步运动的指令，作者提出了本体感知感知事件流分解方法（PRED），该方法利用本体感知来解释由机器人自身引起的事件，并仅学习残差部分。PRED根据这些测量量渲染自我运动光流、身体掩码和运动补偿事件，进而分割背景、机器人本体和独立运动物体（IMO），并通过在机器人预测运动所引起的位移上叠加一个有界的可学习残差，将掩码向前预测最多100毫秒。在两种仿真人形机器人上，无论是分割还是100毫秒预测，PRED的目标召回率均比不含本体感知的同一网络提升3.5至5.6个百分点。在未进行微调的物理人形机器人上，本体感知使行走过程中对独立运动物体的误检减少至原来的六分之一，从4.2%的像素降至0.7%。代码与基准测试将予开源。

---

## 332. Feeding Draft Models Richer Target Features: Sparse Feature Fusion and Slot Mixing for Speculative Decoding

**arXiv ID:** 2612.23699 | [PDF](https://arxiv.org/pdf/2612.23699v1)

**作者:** Rui Guo `[一作]` (SiOrigin), Lu Tian `[通讯]` (SiOrigin)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

块并行投机解码通过在单次前向传播中草拟多个词元并对其并行验证，在保持目标模型输出分布不变的前提下加速大语言模型推理，但这种单次前向的设计带来了两个结构性难题：草拟器必须在不产生过高捕获与聚合开销的情况下同时获取丰富的目标上下文，并且必须在缺乏迭代反馈的条件下对所有掩码槽位加以区分。为解决这两个瓶颈，作者提出 DFusion——一种即插即用的架构，通过两种机制协同设计训练与服务：SSM（稀疏驱动的源混合），它通过学习在目标前向传播过程中直接累积的稀疏源混合来丰富目标特征条件，从而降低服务开销；以及 SlotMix，它在残差边界处引入带符号的逐通道槽位算子，以实现对草拟槽位的高效区分。DFusion 可平滑地集成到主流的块并行草拟器架构中，包括 DFLASH2、DSpark 和 Domino。在基于 SGLang 的原型实现中，作者使用 Qwen3-4B 在六个基准上开展了全面实验，结果显示，与最先进的块并行草拟器相比，DFusion 将接受长度最多提升 5.9%，将每秒输出词元数最多提升 13.8%。

---

## 333. Sorting $X+Y$ in sublogarithmic time per output on the real RAM

**arXiv ID:** 2612.23732 | [PDF](https://arxiv.org/pdf/2612.23732v1)

**作者:** Mehmet Kerem Turkcan `[一作]` `[通讯]` (Columbia University), Mehmet Kerem Turkcan (Columbia University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

Fredman 曾证明 O(n²) 次比较足以对 n² 个和 x_i + y_j 进行排序。本文给出了一个统一的确定性算法，在实数 RAM 模型（支持精确的域运算与比较）上，以 O(n² log n / √(log log n)) 的最坏情况时间完成这些和的排序。该方法将排序归约为短列表中的前驱查找，其机制是利用对 x_i + y_j 的秩的错误预测来引导后续涉及 x_i 或 y_j 的查找，即使这些查找跨越不同的列表也是如此。文中证明了一个关于所有距离尺度上两两和的打包界（packing bound），并据此说明修正预测的总代价为 O(n²) 时间。

---

## 334. The Sharp Order-Selection Prophet Inequality

**arXiv ID:** 2612.23684 | [PDF](https://arxiv.org/pdf/2612.23684v1)

**作者:** Dongchen Li `[一作]` `[通讯]` (The University of Hong Kong), Dongchen Li (The University of Hong Kong)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了"顺序选择型先知不等式"问题：一位赌徒已知 n 个相互独立的非负随机变量的分布，可以事先选定一个查看顺序，并且只能不可撤销地接受其中所观察到的至多一个取值。作者证明，相对于期望最大值的最佳最坏情形竞争比恰为经典的独立同分布先知常数 Γ* ≈ 0.74544033，并且对每个有限的 n 都可以保证达到 Γ* + 1/(800n)。更一般地，对任意离线单品选择规则，都存在一个在线策略，使在线与离间的条件选择概率之间满足一个成比例关系，其比例系数为 Γ* + 1/(800n)。该方法建立在一个"到达时间"框架之上，利用物品权重同时构造随机化的查看顺序与接受阈值：每个物品的负载定义为其在所有阈值位置上的总抽样概率，对负载超过 1 的物品以贪心方式提升其权重，并借助一条支撑切线得到一个有理优先级规则以及一个加权负载不等式，从而证明算法在 O(n³ log n) 次更新内终止。对于显式给出的有理分布，条件期望可给出一个确定性多项式时间算法；而对于一般分布，每个物品只需 3200n² + 1 次非自适应的累积分布函数查询与尾部期望查询即可。一般情形与独立同分布情形的最坏情形竞争比均以 Θ(1/n) 的速率从上方收敛，但二者在 n = 2 时已经不同：一般情形的比值为 4/5，而独立同分布情形的比值为 (2 + √2)/4。

---

## 335. R2E: Reaction-Grounded Catalytic Specifications for All-Atom Enzyme Co-Design

**arXiv ID:** 2612.23698 | [PDF](https://arxiv.org/pdf/2612.23698v1)

**作者:** Qiaochu Xing `[一作]` (University of Oxford), Barnabas Poczos `[通讯]` (Carnegie Mellon University)

**关键词:** `Artificial Intelligence` `Generation` `Protein Structure Prediction` `Drug Discovery` `Flow-based Model` `Retrieval-Augmented Generation` `Agentic AI` `Biomedical Data` `Sequential` `Graph`

本文针对"反应到酶"设计这一挑战——即需要将反应知识转化为协同一致的蛋白质序列与全原子结构——提出了R2E，一个以反应为基础的协同设计框架。其核心生成组件R2E-Flow是一个流匹配（flow-matching）模型，可在显式催化规格约束下联合生成序列、主链与侧链。这些规格由Agent-RAG生成，它将反应机理、三维中间体与检索到的证据整合为催化角色、功能原子接触、几何窗口及来源溯源信息；R2E-Flow将这些要求编码为结构化条件，并通过一个冻结的全原子解码器，以直接的功能原子监督进行训练。该框架还包含一个"检查—精炼—排序"阶段，使用同样的接触信息，且每一项接触均可追溯至其支持证据。研究报道了若干发现：在生成器保持固定的情况下，打乱原子角色分配会破坏预期的广义碱接触，表明正确的角色规格设定至关重要。在匹配采样条件下，对生成的序列进行独立重折叠后，经适应处理，组氨酸Ca-RMSD中位数由1.30埃降至0.76埃。在氯霉素乙酰转移酶（CAT）案例中，测试时精炼使联合催化接触满足率从16%提升至84%（在约束释放后测量）。在CAT与AadA两个体系中，同一框架均能利用在未接触目标结构的情况下构建的规格，以相反方向识别并纠正几何偏差，体现了该方法的通用性。

---

## 336. FormalEcon: A Multi-Agent System for Formal Verification and Problem Solving in Economic Theory

**arXiv ID:** 2612.23709 | [PDF](https://arxiv.org/pdf/2612.23709v1)

**作者:** Ruibo Song `[一作]`, Dirk Bergemann `[通讯]`

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Finance Related`

本文提出了 FormalEcon——一个以 Lean 证明助手为核心构建的多智能体人工智能系统，旨在对已发表的经济理论进行形式化验证，并在不依赖答案的情况下求解开放性的理论问题。作者指出，经济理论与命题固定的数学不同：它依赖散文式的表述惯例来塑造底层模型，定义在不同论文之间会发生调整，并且经常提出开放性问题。为解决这一问题，FormalEcon 在专门的大语言模型智能体之间实行严格的角色分离，分别负责命题陈述的撰写、证明以及独立的、由 Lean 支持的审计；它记录每条形式化假设与源文本之间的对应关系，在复用定义之前检查其兼容性，对被驳倒的命题给出经 Lean 验证的反例及已证明的配套命题，并按问题类型对开放性问题进行分类分流。在一本研究生微观经济学教材和四篇研究论文（共含 110 条已陈述结果）上的评估显示，FormalEcon 按原文形式证明了其中 86 条结果，在记录的解释下为 22 条构造了反例并给出已证明的配套命题，另有 2 条未能证明；此外，在不使用答案的情况下，它解答了 98 个博士层次问题中全部 213 个可形式化的部分，其中 14 个部分仅需讨论。作者开源了由此生成的经审计的 Lean 库（3,883 条定理、1,296 条定义以及 5,721 行假设记录）以及完整的 FormalEcon 代码库，并将这些成果定位为可复用的、经机器检验的基础设施，使经济学家能够在不改动定理的前提下修补证明缺口、检验结论如何随假设变化而变化，并在不同的模型定义之间迁移结果。

---

## 337. ReScope-H: Breakpoint-Driven Minimal-Disruption Plan Repair for Heterogeneous Multi-Robot Collaboration

**arXiv ID:** 2612.23704 | [PDF](https://arxiv.org/pdf/2612.23704v1)

**作者:** Qinglin Li `[一作]` (National University of Defense Technology), Qiangzhen Zhang `[通讯]` (National University of Defense Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Large Language Model` `Agentic AI` `Graph`

异构多机器人团队在长时间跨度任务执行过程中经常失败，原因在于局部物理扰动（如半开的门、被堵塞的单行道走廊、依赖姿态的通行间隙违规）会破坏标称计划的前置条件，而现有方法无法有效应对该问题：静态符号规划器忽略了门洞几何形状与机械臂姿态如何共同决定可通行性，而无约束的大语言模型规划器缺乏明确的影响边界，在出现轻微故障后往往诉诸代价高昂的全局重规划或冗长的试错过程。为解决这一问题，作者提出了ReScope-H，一个由断点驱动的规划修复框架，该框架通过将符号前置条件与依赖姿态的几何可行性相耦合，把确定性影响界定与有界的大语言模型补丁生成分离开来，并通过有界的主动观测区分已确认的故障与未经验证的状态。一旦断点被确认，框架便利用计划依赖图界定故障及候选补丁的因果副作用，并在独立验证器的监督下从局部恢复逐步升级至全局重规划，该验证器负责强制保证符号可靠性、几何可行性以及未受影响承诺的保持。在涵盖3栋建筑、4种异构机器人、82项长时间跨度任务、共902个闭环物理回合的评估中，ReScope-H在单断点任务上达到67.2%的成功率，并以57.3%的总体成功率取得最佳表现，显著优于经典STRIPS重规划、全局重规划及开环基线方法，同时在与反应式大语言模型基线方法持平或更优的情况下，将大语言模型调用次数减少了2.9至6.0倍，并将步数归一化的物理违规减少了3.3倍。

---

## 338. 35 Millimeters of Music: A configurable audiovisual toolbox for teaching cochlear tonotopy and nonlinearity

**arXiv ID:** 2612.23697 | [PDF](https://arxiv.org/pdf/2612.23697v1)

**作者:** Dimitra Emmanouilidou `[一作]` (Microsoft), Robert Gordon `[通讯]` (Microsoft)

**关键词:** `Sound` `Audio` `Multimodality`

为帮助学生将所感知的音高与耳蜗内频率响应的空间分布联系起来，作者开发了"35毫米的音乐"（35 Millimeters of Music）——一个可配置的Python视听教学工具箱，用于讲授耳蜗的音调拓扑排列（tonotopy）及其非线性特性。该工具使用一个可展开为35毫米直尺的螺旋示意图，当每个音符播放时，动画会依据Greenwood频率—位置函数，将对应的钢琴琴键与直尺上的相应位置对齐；两条曲线展示了声音强弱不同时听觉敏感度的差异；另一段序列则将两个音调合成为第三个音调，用以演示立方差频（失真产物）频率的计算方法。工具借助Matplotlib在视图变化过程中保持解剖结构、直尺与键盘的对齐，教师可自行提供旋律、修改调音与解说内容，或导出单个场景。作者提出了若干课堂活动方案，并以巴赫《C大调前奏曲》开头的两个八度音程为例进行了比较。作者明确指出，该动画旨在说明耳蜗的响应情况，而非模拟其力学机制；同时作者指出，尚未对该工具的学习效果进行任何测量评估。

---

## 339. CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals?

**arXiv ID:** 2612.23691 | [PDF](https://arxiv.org/pdf/2612.23691v1)

**作者:** Yingguo Gao `[一作]` (Ant Group), Jinjie Gu `[通讯]` (Ant Group)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Benchmark`

基于可验证奖励的强化学习（RLVR）在语言模型推理任务中取得了显著成果，但缺乏细粒度的信用分配机制；近期的一些方法试图通过直接从策略模型中提取自身派生的信用信号（如词元熵、同策略自蒸馏（OPSD）以及答案信念探针）来弥合这一不足，并将其作为无需训练的词元级或步骤级信用代理指标。为考察这些自身派生信号是否真能提供可靠的信用分配，作者提出了基准测试CA-VAL，从两个互补维度在步骤层面对此类信号进行系统评估：该信号能否忠实刻画某一推理步骤的"神谕优势"（即其对最终答案正确率的贡献，通过独立的蒙特卡洛采样估计），以及该信号能否识别出数学上错误的推理步骤。在来自约200道数学题、两个模型的约3000个候选步骤上，现有的自身派生信号在这两方面均表现不佳：在主要的OLMo-3-7B公共评测集上，表现最好的信号与蒙特卡洛优势估计之间的前缀内相关性仅为0.246，在预测优势方向上的平衡准确率最高仅为54.5%，而专门的信用信号在检测错误步骤方面的表现并不优于普通的似然度。这些发现表明，此类方法所获得的经验性收益可能源于精确信用分配之外的其他机制。

---

## 340. MOSAICache: Heterogeneous Memory for Long-Video Generation

**arXiv ID:** 2612.23678 | [PDF](https://arxiv.org/pdf/2612.23678v1)

**作者:** Suyang Hou `[一作]` (Central South University), Alex Jinpeng Wang `[通讯]` (Central South University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Video`

自回归视频生成依赖过去帧来在视频延长过程中保持场景连贯性，但在固定显存预算下，保留全分辨率的历史帧会限制可存储的帧数，而对每一帧都进行压缩则会牺牲视觉细节。作者观察到，不同历史帧的空间细节对未来生成的影响程度存在差异，这一观察促使他们提出 MOSAICache——一种无需训练的缓存策略，将广泛、低成本的历史上下文与稀疏的全分辨率关键帧相结合。通过在保持稳定的时间覆盖的同时，仅为选定的关键帧保留完整空间细节，MOSAICache 旨在在固定预算内同时兼顾长期上下文与精细的视觉结构。在多种自回归生成器上基于 VBench 的评测表明，与基线缓存策略相比，MOSAICache 在无需重新训练的情况下，能更好地平衡视觉连贯性与动态幅度。

---

## 341. Online Throughput with Equal Slack: Processing Times and Weights

**arXiv ID:** 2612.23689 | [PDF](https://arxiv.org/pdf/2612.23689v1)

**作者:** Zheyu Zhou `[一作]` (University of Toronto), Xuanze Li `[通讯]` (University of Toronto)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究单机上的确定性在线吞吐量调度问题，其中所有作业共享相同的松弛时间，即一个在时刻 r 到达的作业可以在 [r, r+H] 内的任意时刻开始执行或从头重新开始执行，其中 H 是给定的已知常数。目标是最小化已完成作业的总权重损失，其性能以在线收益与离线最优解之比这一严格比值来衡量。对于单位权重情形，当出现的不同作业长度至多为两种时，最优比值恰为 2/3，即使这些长度仅在作业到达时才能被观察到也是如此；一个仅已知 H 的算法在任意两种不相等长度之和至少为 H 的条件下，对任意数量的长度均可保证 2/3 的比值；而对于每个已公布的长度菜单 {x, y, L}（满足 0 < x < y < H ≤ L 且 x + y ≥ H），最优比值同样为 2/3。反之，对每个 H > 0，存在一个由三种长度构成的固定菜单，在每次输入至多包含六个作业时，对长度不受限制的情形排除了任何高于 3/5 的比值；而在最短剩余加工时间算法可保证 1/2 的前提下，最优比值落在 [1/2, 3/5] 区间内，并且存在一族已公布的三长度菜单使该比值恰为 3/5。对于 D-善意权重（即每个输入由一个关于长度的取正值的非增函数所给出的权重），在长度不受限制时最优比值为 1/4，且对每个高于 1/4 的目标值，都存在一个已公布的单一函数使所有算法在某些输入上无法达到该目标；当所有长度至多为 κH 时，本文针对两个算法确定了精确比值，其中一个适用于 0 < κ ≤ 1，另一个适用于 κ > 1，其保证值对每个有限的长度上界 κ 均超过 1/4，并在 κ = 2 时达到 3/10。对于长度相等而权重为任意正值的情形，一个非抢占式算法在公共长度至多为 H 时可保证 1/2 的比值。

---

## 342. How Does Generative AI Improve Scientific Research Design? Mechanisms of Human-AI Collaboration

**arXiv ID:** 2612.23752 | [PDF](https://arxiv.org/pdf/2612.23752v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Generation` `Large Language Model` `Text`

这项混合方法研究考察了生成式人工智能如何改进科学研究设计——尽管此类工具的使用日益增多，该领域仍未得到充分理解。研究涉及30名研究者，并由25名领域专家进行盲评；对29份配对提案的评估显示，评审者显著更偏好AI辅助的设计。作者基于研究提案、人机交互记录、访谈和专家评语，构建了一个以实证为基础的分析框架，用以区分通过表述实现的形式层面改进与通过探索和精炼实现的实质性改进。探索性比较显示，资深研究者以及向AI披露其既有设计的研究参与者，其整体偏好优势高于相应的对照组，其中职业阶段差异在数据来源方面尤为明显；不过，披露行为与整体偏好之间的关联对统计调整和置换检验较为敏感。研究结果通过区分知识占有、披露与整合，提出了关于人机互补性的过程取向解释，作者建议研究机构支持差异化的协作策略，增强研究者的评估与整合能力，并区分表述层面的改进与实质性贡献。

---

## 343. Optimization-Targeted Fuzzing of Closed-Source CUDA Compilers with Parameterized Templates

**arXiv ID:** 2612.23848 | [PDF](https://arxiv.org/pdf/2612.23848v1)

**作者:** Xingzhi Zhang `[一作]` (Hong Kong University of Science and Technology), Shuai Wang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Software Engineering` `Anomaly Detection` `Optimization` `Safty and Privacy` `Benchmark`

NVIDIA的CUDA编译器在将并行内核降级为GPU机器码时会施加激进的优化，但错误的优化可能在程序不崩溃的情况下悄然破坏内核计算结果，从而威胁下游GPU工作负载的可靠性。现有的GPU编译器模糊测试工具优先考虑程序的整体多样性，很少保留触发深度优化所需的结构条件，而CUDA编译器的闭源特性又限制了需要编译器源码的优化引导式模糊测试方法。为解决这一问题，作者提出了一个框架，该框架利用语义引导的二进制分析来恢复优化触发条件，并自动构造参数化的程序模板——每个模板将触发结构锁定在固定骨架中，同时暴露出数值与代码片段"空洞"，由局部类型化中间表示生成器对其进行实例化，从而快速探索优化的决策空间。在为期两个月的测试活动中，该框架在生产环境的CUDA编译器中发现了69个不同的缺陷，全部已由NVIDIA确认或修复，其中最古老的缺陷可追溯至CUDA 7，存续时间超过11年。

---

## 344. CR-Grasp: Dexterous Grasp Optimization via Differentiable Contact Refinement

**arXiv ID:** 2612.23841 | [PDF](https://arxiv.org/pdf/2612.23841v1)

**作者:** Xiangyu Zhang `[一作]` (Southeast University), Shan Luo `[通讯]` (University of Oxford)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence`

近期的灵巧抓取规划器能够从视觉观测中预测多样化的抓取位姿，但感知误差或物体运动会导致规划的抓取与实际手-物接触之间出现偏差。现有的细化方法在执行过程中利用接触反馈，却只在调节手指闭合程度或接触力而未优化抓取位姿，且需要针对不同手部结构和传感器布局重新训练，或仅限于预定义的接触特征与双指抓取。针对这些局限，本文提出CR-Grasp，一种无需训练的灵巧抓取优化框架，可在执行过程中利用接触反馈细化抓取位姿。通过在每次细化迭代中固定二值接触读数，CR-Grasp借助正向运动学获得可微的基于接触的目标函数，并将腕部位姿与手指关节角度朝力闭合方向优化，在闭环系统中以更新后的接触信息反复进行优化。真实机器人实验表明，在三种抓取规划器上，CR-Grasp相比开环执行将平均成功率提升了34.7至39.3个百分点，而采用相同传感方式的力调节基线最多仅提升9.3个百分点。在无需重新调参的情况下，它将第二种灵巧手上的平均成功率从55.7%提升至90.0%，证明了基于二值接触传感实现可靠灵巧抓取的可行性。

---

## 345. Invers3R: Streaming Scene-scale Inverse Rendering

**arXiv ID:** 2612.23760 | [PDF](https://arxiv.org/pdf/2612.23760v1)

**作者:** Jinnyeong Kim `[一作]` (POSTECH), Seung-Hwan Baek `[通讯]` (POSTECH)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Robotic Intelligence` `Data-Centric Learning` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Sequential` `Benchmark`

逆渲染旨在从图像中恢复场景几何与空间变化的反射率，但传统流程需要在处理开始前采集完所有图像，导致结果必须等到采集结束后才能获得。Invers3R 解决了这一局限，作为首个场景级流式逆渲染方法，它在新观测到来时增量式地更新重建结果，从而支持采集过程中的中间检查以及在线应用。该方法以未定位的图像流为输入，每接收一张图像即估计更新后的点云，为每个三维点赋予反照率、表面法线、金属度和粗糙度，并扩展了一个带外观特征的多层三维记忆结构以支撑这一能力。为训练和评估该方法，作者构建并发布了一个大规模真实感合成数据集，并采集了一个真实场景评估数据集。作者报告称，Invers3R 不仅能估计准确的反射率参数，还提升了几何重建精度，并展示了未来视角重光照和材质感知机器人推理等新的应用。

---

## 346. PrivGate: On-Device Disclosure Control against Cumulative Privacy Leakage in LLM Conversations

**arXiv ID:** 2612.23838 | [PDF](https://arxiv.org/pdf/2612.23838v1)

**作者:** Yaxuan Xie `[一作]` (Huazhong University of Science and Technology), Haoyu Wang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Sequential`

基于大语言模型的对话智能体在多轮交互中因披露敏感上下文信息而日益给用户带来隐私风险，其中单次看似低风险的披露可能累积形成可识别的身份画像。现有的提示端数据最小化方法独立处理每一次请求，忽略了这种跨轮次累积的风险。为解决这一问题，本文提出 PrivGate，一个部署在设备端的披露控制层，它在累积隐私约束下执行面向任务的数据最小化：依据可识别性与潜在危害两个维度，将候选披露内容与一份紧凑的既往披露账本进行比对评估，在保留任务效用的前提下生成最小化提示，或在不存在可行披露方案时阻断传输。在一项涵盖170段六轮对话的受控跨轮攻击评估中，PrivGate 显著延缓了跨轮次的身份识别进程，将最终的唯一身份识别率与敏感归因率从无保护状态下均为91%分别降至9.4%和7.1%，大幅优于两种缺乏跨轮追踪能力的提示端基线方法。该系统在 MedQA 上保留了无保护状态下97.2%的准确率，在 PUPA 上保留了90.2%的效用，同时移除了全部经标注的与任务无关的隐私事实。部署实验表明，多种紧凑模型均可实现可靠的本地语义分析，在笔记本电脑 GPU 上每轮的平均端到端流水线延迟为0.95至2.67秒；在基于智能体的模拟中，干预发生在10.4%的用户轮次上，且大多数受影响的会话能够恢复运行，较长的会话最终仍能达成其目标。

---

## 347. FIELD: A Prospective Cross-Sport Benchmark for Language-Model Forecasting and Information Use

**arXiv ID:** 2612.23783 | [PDF](https://arxiv.org/pdf/2612.23783v1)

**作者:** Yiran Zhao `[一作]` (Nanjing University of Aeronautics and Astronautics), Zhe Liu `[通讯]` (Ningbo Global Innovation Center, Zhejiang University)

**关键词:** `Artificial Intelligence` `Benchmark` `Transformer` `Large Language Model` `Text`

预测尚未发生的事件要求模型利用不断演进的证据、表达不确定性并更新信念，然而可观测的信息使用与预测质量之间存在何种关联仍不明确。体育赛事由于其赛程固定、结果可验证、中间状态具有意义，为研究这些关系提供了天然的试验场。作者提出了FIELD——一个动态的、前瞻性的跨体育项目基准，用于对体育赛事的进程与结局进行早期及临近赛事预测；该基准在每场比赛开始前冻结预测结果与可观测的工作流记录，从而可同时评估预测质量与信息使用情况。通过对七个前沿语言模型系统在232场足球、篮球和棒球赛事上的评估，作者发现：预测表现以最终结果预测最佳，而更丰富的比分分布与进程轨迹则更难预测；轨迹预测越准确，结果预测也越准确；可观测的工作流并不能可靠地反映预测质量；较晚的预测大多只是对概率进行微调，而非改变领先预测。另一项STEP研究前瞻性地检验了上述发现能否转化为结构化的预测流程，其效果在不同赛事间差异显著；随后的前瞻性队列研究为轨迹—结果关联提供了独立证据，并进一步检验了以诊断为导向的预测流程，体现了FIELD作为一个可持续使用的评估与研究框架的作用。

---

## 348. An Area-Efficient CIM-Based Ising Annealer with Folded Mapping and Cooling-Scheduled Parallel Swaps Strategy for Large-Scale Traveling Salesman Problem

**arXiv ID:** 2612.23749 | [PDF](https://arxiv.org/pdf/2612.23749v1)

**作者:** Ruihao He `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Hongwu Jiang `[通讯]` (The Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency`

本工作针对基于存内计算（CIM）的伊辛退火器求解大规模旅行商问题（TSP）所面临的挑战展开研究：传统模拟CIM设计由于稀疏权重集中于阵列对角线附近而导致映射效率低下，需要采用超大尺寸阵列，从而造成利用率低、电压降（IR drop）严重以及精度下降，同时串行模拟退火进一步限制了收敛速度。本文提出两项关键创新：一是折叠映射方案，将稀疏权重压缩至显著更小的CIM阵列中，以提高利用率并缓解由电压降引起的精度退化；二是冷却调度的并行交换策略，在不损失收敛质量的前提下实现并行自旋交换以加速退火过程。在完全连接伊辛模型下，针对城市规模为29至150的TSP实例进行评估，所提设计最高可达理论最优解的99.9%，同时与最先进设计相比，归一化面积降低最多68%，求解时间缩短25%。

---

## 349. Contention Leakage Behind Cache-Aware LLM Routers

**arXiv ID:** 2612.23842 | [PDF](https://arxiv.org/pdf/2612.23842v1)

**作者:** Mahdi Alizadeh `[一作]` (University of Southern California), Ramesh Govindan `[通讯]` (University of Southern California)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

大规模LLM推理集群使用路由器分发请求，并将其引导至可复用已缓存前缀的副本，但此类放置决策会影响租户隔离性——即便加盐（salt）隔离了各自的缓存状态，请求仍可能在共享副本上产生竞争。作者提出了RouteLeak框架，分别对加盐转发、副本放置和时间泄漏三个方面进行测试。在对五种开源路由器的测试中，缓存加盐将缓存命中识别率降至接近随机水平，但竞争仍使三款仅依据文本内容进行匹配的路由器暴露了受害者的活动。在一项受控对比实验中，采用命名空间感知的路由键将受害者前缀的识别率从100%降至12%（猜测率为10%）。测试还发现了若干实现缺陷，包括聊天加盐被丢弃以及路由键中字段缺失等问题。

---

## 350. RealTimeTurn: An Inspectable Real-Time System for Multiparty Turn-Taking via Causal Floor Awareness and Action Selection

**arXiv ID:** 2612.23750 | [PDF](https://arxiv.org/pdf/2612.23750v1)

**作者:** Rutherford A. Patamia `[一作]` (Deakin University), Ming Liu `[通讯]` (Deakin University)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Audio` `Time Series`

本文探讨了对话场景中多人轮流发言（turn-taking）的难题：语音智能体需要根据音频上下文决定是保持沉默、给出附和语（backchannel）还是接管发言权。作者指出，已有工作大多聚焦于双方对话，而且仅靠准确的语音预测并不足以决定智能体应采取的恰当行动。他们提出了 RealTimeTurn——一个可检视（inspectable）的实时系统，将未来活动预测器（以 100 毫秒为间隔预测参与者未来最多 2 秒的语音活动）与面向沉默参与者的行动策略（在 WAIT、BACKCHANNEL 和 SPEAK 之间进行选择）相结合。未来活动预测器在 AMI 英语数据集上取得 0.823 的 AUPRC，在 AliMeeting 中文数据集上取得 0.855。在 44 场留出会议的评估中，支持对齐策略（SA Policy）在经合理性过滤的评估下，其宏平均 F1 优于梯度提升策略（GB Policy）（0.369 对 0.329，配对差值 0.040，95% 置信区间 [0.018, 0.061]），并将插话（cut-ins）和抢话误起（false starts）分别减少了 71% 和 76%；然而，采用传统的语料库事件评估方式时，这一排序发生反转。一项针对 120 个片段的双语盲测研究发现，两种策略在感知恰当性上没有可靠的总体差异（SA 减 GB：-0.29，95% 置信区间 [-0.80, 0.21]），这促使作者在现场演示中保留了 GB Policy。该系统支持回放、实时麦克风和混合三种模式，并向用户展示预测结果、不确定性、行动决策与延迟，使预测准确性与行动质量之间的差距变得可检视。

---

## 351. From Manuals to Worlds: Synthesizing Executable Enterprise Environments for LLM Agents

**arXiv ID:** 2612.23819 | [PDF](https://arxiv.org/pdf/2612.23819v1)

**作者:** Harsh Vishwakarma `[一作]` (Fujitsu Research), Hiromichi Kobashi `[通讯]` (Fujitsu Research)

**关键词:** `Artificial Intelligence` `Data Synthesis` `AI Code Assistant` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Prompt Engineering` `Text` `Image` `Graph` `Multimodality` `Benchmark`

企业级应用通常是闭源的，其内部业务逻辑对必须学会与之交互以完成特定应用任务的基于大语言模型的智能体而言是不可见的。在真实企业应用上直接进行试错通常受到限制，而在通用合成环境上训练又难以迁移到具体应用，仅能将 Qwen3-8B 的执行准确率从 0.31 提升到 0.34。作者观察到，用户手册将工作流记录为完成任务所需的有序用户操作序列，其中已包含关于企业动态的信息，因此他们提出了企业仿真系统（Enterprise Emulation System, EES），将这些自然语言描述和应用截图转换为真实环境的模拟副本。EES 生成一个系统功能图（System Functional Graph, SFG），将每个已记录的工作流与实现它的 API 操作和数据实体关联起来，并附带一个可执行环境，即一个带有预置数据库的可运行应用，其 API 被封装为智能体可调用的工具。在公开记录的企业应用 EnterpriseArena 上进行的受控评测中（EES 无法访问底层实现），执行准确率被定义为智能体依据真实轨迹正确完成任务的比例；对 Qwen3-8B 而言，在推理时将 SFG 的相关部分作为上下文可提供从 0.31 到 0.34 的执行准确率提升（相对提升 10%），而在 EES 可执行环境上训练后再结合 SFG 引导的推理，则将准确率提高到 0.47（相比基线提升 52%）。

---

## 352. GeoCooker: Gain-Aware Recipe Search for Remote Sensing Vision Models

**arXiv ID:** 2612.23801 | [PDF](https://arxiv.org/pdf/2612.23801v1)

**作者:** Jin Bai `[一作]` (University of Chinese Academy of Sciences), Zonghao Guo `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Object Detection` `Segmentation` `Hyperparameter Search` `Optimization` `Large Language Model` `Agentic AI` `Image`

在有限训练预算下改进对地观测视觉模型，需要决定测试哪些模型改动，然而总体评分往往会掩盖针对特定目标尺度、朝向或观测条件的失效情况。为解决这一问题，本文提出了GeoCooker，它是一个用于自主对地观测模型开发的框架，可在可执行的模型配方空间中进行搜索。其中，基于大语言模型的"研究者"（Researcher）利用对地观测诊断信息与研究知识提出有针对性的改动并预测其效果，"评论者"（Critic）对每个提案进行审查，独立的评分步骤则确定初步的探索优先级。该框架的核心机制是一种增益感知的蒙特卡洛树搜索，称为EO-UCT，它通过训练与评估所测得的模型质量增益来估计分支价值，通过比较预测效果与对地观测诊断指标的实际变化来更新探索优先级，回溯此前的模型状态，并保留在预算内评估得到的最佳模型。GeoCooker在HRSC2016上将平均精度（AP50:95）提升了4.94个百分点，在DOTA-v2.0上将平均精度均值（mAP50:95）提升了3.76个百分点；并且在HRSC2016上，达到相同的开发AP阈值所消耗的NPU小时数比贪心大语言模型方法减少了79%。该框架还在iSAID-512上提升实例分割与语义分割性能。

---

## 353. Quantum Range Query for Spatial--Temporal--Semantic Trajectory Data with LLM-Enriched Place Summaries

**arXiv ID:** 2612.23792 | [PDF](https://arxiv.org/pdf/2612.23792v1)

**作者:** Hao Li `[一作]` (National University of Singapore), Xiao Huang `[通讯]` (Emory University)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Large Language Model` `Sequential` `Text`

本文研究了大规模时空语义轨迹数据上的高效范围查询问题，传统空间索引在识别与检索匹配记录方面存在开销过大的局限。作者提出了量子范围查询（Quantum Range Query, QRQ）——一种量子-经典混合框架，将三种成熟的索引结构（KD树、压缩R树和TB树）与经典几何剪枝、量子随机存取存储器（QRAM）及振幅放大相结合，使匹配记录以量子叠加态形式准备就绪，并进一步引入语义层，利用层级化地点类别与大语言模型生成的地点摘要来支持时空语义检索。在来自北京、深圳、罗马和旧金山的四个城市轨迹数据集上的实验表明，时空查询获得中位31.2倍的加速，在理想QRAM模型下，108种配置中有105种优于经典基线方法。QRQ的语义变体在83.4%的评测配置中实现了加速，但性能表现随语义选择性和索引结构的不同而有所差异。作者指出，量子优势在很大程度上取决于几何剪枝的有效性、查询选择性以及内部节点语义见证的可用性，并强调在真实场景部署之前，仍需实用的QRAM实现与端到端验证。

---

## 354. SAFER: Saturation-Aware Supervision Allocation for Feedback-Conditioned Self-Distillation

**arXiv ID:** 2612.23791 | [PDF](https://arxiv.org/pdf/2612.23791v1)

**作者:** Yixin Bu `[一作]` (Nanjing University of Aeronautics and Astronautics), Piji Li `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Computation and Language` `Knowledge Distillation` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text`

本文研究的问题是自蒸馏策略优化——该方法通过在反馈条件下的自教师模型下对策略自身的采样轨迹重新打分，将稀疏的验证器结果转化为稠密的词元级监督信号——会随着训练推进而逐渐退化，原因在于稠密监督出现饱和：随着策略不断锐化、能够解出的采样组越来越多，监督预算日益集中于教师已坍缩到策略自身所选词元的那些位置，而一项强制续写探针实验表明，在这些位置遵循教师几乎不会带来已验证任务结果的变化。值得注意的是，这种续写收益的缺失并不仅仅是教师确定性的单一属性所致——当同等坍缩的教师否决策略时（占少数情形），同样的干预会带来显著更大的结果收益。为利用这一对比，作者提出SAFER，该方法利用一个响应层面的证据因子和一个词元层面的因子重新分配稠密监督预算，其中词元层面因子仅衰减"教师确定性"与"教师对已输出词元的支持"二者同时成立的情形，并采用均值归一化以精确保持系数总量不变。在多个科学领域、迁移任务以及不同模型规模上，SAFER相较强基线始终能提升峰值性能和最终检查点性能；作者还报告称，这一优势无法通过简单地重新缩放稠密权重来复现，且当在支持集内随机打乱分配方式时，该优势基本消失。

---

## 355. A negative answer to Linial and Nisan's adaptive approximate inclusion-exclusion question and a sharp threshold for model pool selection

**arXiv ID:** 2612.23797 | [PDF](https://arxiv.org/pdf/2612.23797v1)

**作者:** Andrew Gao `[一作]` (Stanford University), William Gao `[通讯]` (Stanford University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency`

本文以否定性结论回答了 Linial 与 Nisan 提出的一个关于自适应近似容斥的公开问题。作者证明：对于从规模为 $U = 2^{\lceil\sqrt{n}\rceil}$ 的全集中抽取的 $n$ 个集合，若要以 $2/3$ 的成功概率将并集大小估计到相对误差 $1/5$ 以内，则即使算法是随机化且自适应的、且每次查询仅返回 $O(\sqrt{n})$ 比特信息，最坏情况下仍需 $2^{\Theta(\sqrt{n})}$ 次精确交集查询。这排除了任何在 $n$ 与 $\log U$ 上均为多项式的查询复杂度界。更一般地，本文给出了查询复杂度的对数作为 $n$、$U$ 与所要求精度之函数的刻画（精确到常数因子），并同时覆盖了相对误差与加性误差两种情形。关键的证明技术在有限集系统上构造了两个分布，它们所产生的并集大小可被区分，但自适应查询转录在总变差距离上却十分接近；随后利用这一分离论证，在模型池选择模型中确立了一个尖锐的阈值现象：当模型池覆盖某个样例当且仅当其中任一成员能解出该样例，且每个模型的准确率为 $1/2$、所有成对结果表均已知时，若要在低于较优池覆盖率 $1/2$ 的任意固定加性容差内区分两个各含 $n$ 个模型的池，仍需 $2^{\Omega(\sqrt{n})}$ 次统计同时成功的查询，而在容差为 $1/2$ 时任一池均已足够。此外，在含 $M$ 个样例的基准上，本文证明 $2nM$ 次查询即足以实现精确选择。作者还在 Lean 证明助手中形式化了并集估计的固定误差下界。

---

## 356. Tomori: Constraining Sparse-view Tomography with Geometry-preserving Gaussian Refinement

**arXiv ID:** 2612.23843 | [PDF](https://arxiv.org/pdf/2612.23843v1)

**作者:** Linrui Dai `[一作]` (University of Tokyo), Imari Sato `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Optimization` `Gaussian Splatting` `Image` `Computed Tomography`

稀疏视角X射线CT重建存在严重的欠约束问题，因为透射式成像模态缺乏RGB成像所提供的遮挡与深度顺序线索，使得多种基元配置都能与观测投影同样一致。作者观察到，稀疏投影仍能可靠地保留粗粒度、低频的几何信息，足以引导更精细的重建，据此他们提出了Tomori框架，该框架通过多个分辨率层级将建模能力分布于不同的结构粒度：细尺度基元锚定于更可靠的粗尺度父级基元，并针对带宽逐步增加的带限投影进行逐级细化。跨层级的几何约束用于强制保持不同尺度之间的一致性，同时专用模块在自适应稠密化与剪枝过程中维护结构，二者共同在不依赖遮挡线索、密集视角测量或数据驱动先验的情况下，排除物理上不合理的基元配置。在多种扫描仪几何条件下的合成场景与实际采集场景中，Tomori均取得了统计显著的性能提升，在抑制稀疏视角伪影的同时保留了精细的结构细节。

---

## 357. SMF-Bench: Measuring and Closing the Knowledge Gaps of Large Language Models in Sheet Metal Forming

**arXiv ID:** 2612.23759 | [PDF](https://arxiv.org/pdf/2612.23759v1)

**作者:** Zahra Sadeghi `[一作]` (Northwestern University), Ping Guo `[通讯]` (Northwestern University)

**关键词:** `Computation and Language` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

大型语言模型在制造过程规划中日益依赖其领域知识，但在钣金成形这一领域中——诸如坯料尺寸错误、拉深道次数不当或模具圆角半径有误等错误都可能导致零件开裂和模具损坏——其知识的广度与可靠性此前尚未得到系统衡量。为填补这一空白，作者提出了SMF-Bench，据称为首个面向钣金成形的大语言模型知识基准，包含2,839个问题，每个问题均可追溯至源文档的具体页面，并用它评估了十个专有模型和开放权重模型。评估结果显示，模型在事实性信息的回忆方面表现良好，但在需要解释某一机理或判断工艺选择时可靠性明显不足；不过，在问题旁提供相关参考文档可显著提升可靠性，并使本地部署的开放权重模型的性能接近专有模型。基准得分可用于预测模型在下游工艺规划任务中的表现，所观察到的失败模式则有助于识别知识缺口所在。作者将SMF-Bench定位为在把知识密集型成形决策托付给大语言模型之前，对其进行评估和改进的工具。

---

## 358. SWE-sweep-GUI: Long-Horizon GUI Software Testing for Coding Agents

**arXiv ID:** 2612.23840 | [PDF](https://arxiv.org/pdf/2612.23840v1)

**作者:** Xiangyang Wang `[一作]` (Tsinghua University), Huan-ang Gao `[通讯]` (Tsinghua University)

**关键词:** `Software Engineering` `AI Code Assistant` `Anomaly Detection` `Large Language Model` `Agentic AI` `Vision Language Model` `Text` `Image` `Multimodality` `Benchmark`

编码智能体擅长修复缺陷，却缺乏自主测试软件的能力，而后者在本质上与缺陷修复截然不同：传统测试基准会指定目标和通过/失败标准，而真实测试则要求智能体自行决定测试什么、如何测试以及结果是否正确。为弥补这一空白，作者提出了SWE-sweep-GUI，这是一个用于评估在真实Linux桌面应用上进行长时程自主图形界面软件测试的基准，包含110个应用程序和2,312个历史缺陷；智能体只能获得软件本身及其用户手册，无法访问源代码，并须在6小时内完成测试。在对11个前沿模型的21种配置进行评估后，表现最好的系统仅发现了13.06%的参考缺陷，且多数配置的发现率低于5%。诊断性研究表明，告知待测功能区域仅能将发现率提升至25%，而提供具体的触发场景则可使其达到92%，这说明当前编码智能体的主要瓶颈在于设计能暴露缺陷的测试场景，而非执行测试。作者还识别出图形界面控制以及视觉/听觉感知方面的明显短板作为影响因素，并将SWE-sweep-GUI定位为推动测试智能体从执行测试迈向设计测试的基础。

---

## 359. XRetarget: Cross-Robot Humanoid Motion Retargeting via Transfer of Link Orientations and Foot-Contact Timing

**arXiv ID:** 2612.23821 | [PDF](https://arxiv.org/pdf/2612.23821v1)

**作者:** Yu Du `[一作]` (National University of Defense Technology), Kai Xu `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Reinforcement Learning` `Sequential`

本文研究了机器人之间的动作重定向问题，即如何将现有人形机器人的动作适配到具有不同身体比例和运动学结构的机器人上。传统方法通常按机器人尺寸的相对比例缩放源关键点位置，再通过逆运动学拟合目标姿态，但由于这些位置本质上与源机器人的连杆长度和比例相绑定，拟合结果可能与目标机器人的几何约束相冲突，导致穿地和自碰撞。作者提出了XRetarget，一种基于朝向的重定向方法，其核心洞察在于：连杆朝向可作为姿态参考，而几何约束则决定这些参考在目标机器人上如何实现。XRetarget将连杆朝向与足部接触时序进行迁移，以保留源姿态和支撑模式，随后通过轨迹优化在硬性的离地间隙、自碰撞和关节限位约束下拟合这些参考，使连杆位置和落脚点能够自适应目标机器人的几何结构。在六种人形机器人之间的1020次迁移中，XRetarget相较于五种基线方法提升了几何有效性，减少了足部滑移，并且相比Unitree官方精调的参考动作取得了最低的根节点相对身体位置误差。作者还通过从不同源机器人重定向的动作训练跟踪策略并部署到真实的Unitree G1机器人上，进一步验证了该方法的通用性与有效性。

---

## 360. Certified Wrong: How Knowledge Representation Shapes Cost and Silent Failure Under Drift

**arXiv ID:** 2612.23811 | [PDF](https://arxiv.org/pdf/2612.23811v1)

**作者:** Shivraj S. Bhatti `[一作]` (Dassault Systèmes), Harshal Nahane `[通讯]` (Dassault Systèmes)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Computational Efficiency` `Data-Centric Learning` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text` `Graph` `Benchmark`

本文研究了组织规则的知识表示形式选择——具体而言是散文、Python、答案集编程（ASP）以及RDF/SHACL——如何影响将规则编译为符号验证器或本体门控的智能体系统的准确性、维护成本以及在策略漂移下的静默失败。作者将某一供应商的规则在四种形式中严格保持一致，并在864次问答运行中测量性能，发现内容由准确性驱动（无论采用何种表示形式，均可带来+11.5个百分点的提升），而表示形式驱动成本：Python使输入词元减少34%、预计算表减少50%，而在六次修订中，RDF/SHACL所需的更新词元是Python的1.9倍，回答时间是Python的6.0倍。在一项未事先通知的权重上限变更下，所有造成价值损失的运行都通过了自身已过期的检查器，而被禁止的部分仅在采用形式化验证器（ASP和基于图的方法）时进入了计划，在Python中从未出现，这揭示出一种独特的失败模式：当形式化验证与实际情况失去同步时，它反而会促成静默错误。在一项包含六个分支的防护机制试点中，智能体对一个被动式过期门控只是照章盖印放行，未修复一处静默的单位切换，而一个主动的不变量检查门控在两次重复中均迫使系统完成修复，但在其中一次重复中仍漏掉了一项未经测试的阈值豁免，这表明即便是主动检查也存在边界条件。作者据此得出结论：为使智能体具备容错能力而加入形式化验证器，会引入一种新的行为性失败面，除非将其与所遇到漂移类型相匹配的主动检查配套使用。

---

## 361. Learning to Walk from CAD: PPO-Based Locomotion Control for the PaiByTwo Biped

**arXiv ID:** 2612.23809 | [PDF](https://arxiv.org/pdf/2612.23809v1)

**作者:** Dr Gaurav Bhardwaj `[一作]` `[通讯]` (PaiByTwo Private Limited), Dr Gaurav Bhardwaj (PaiByTwo Private Limited)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Mesh`

本工作提出了一套完整的处理流程，可将一台1.32米双足机器人（PaiByTwo）的机械CAD装配体直接转化为可学习的步态控制器。该流程将机器人的单文件STL模型分割为若干刚性连杆，并从U形支架几何结构中定位舵机转轴，从而生成一个MuJoCo仿真模型，其每条腿包含五个驱动关节（髋偏航、髋俯仰、膝、踝俯仰、踝滚转）。随后在MuJoCo MJX中使用近端策略优化（PPO）训练以速度指令为条件的行走策略，在单块NVIDIA H100 GPU上并行仿真8192台机器人；策略以50 Hz运行，输出相对于下蹲标称姿态的关节位置目标，并由仿真舵机PD环以250 Hz进行跟踪。奖励函数由指数形式的速度跟踪项、由0.7秒步态时钟驱动的锁相交替足端接触项、足端腾空时间项以及姿态、能耗和平滑度惩罚项组成。训练1.5亿环境步耗时10.4分钟，速度约为每秒37万步。在仿真中，该策略在0.4 m/s指令下实际行走速度为0.41 m/s（速度均方根误差0.025 m/s），步幅为0.70秒，双支撑相占比12%，关节扭矩最大不超过23 Nm；它能够跟踪由前进、转弯、侧移和后退指令组成的混合路径，并在受到0.5 m/s的矢状向推力后于0.8秒内、受到0.5 m/s的侧向推力后于1.4秒内恢复至指令速度。训练得到的网络被导出为无依赖的NumPy实现，其数值与训练计算图完全一致，以便部署在NVIDIA Jetson Orin上。

---

## 362. In-Context Skill Libraries (ICSL): A Framework Study for Training-Free Skill Learning from Raw Experiences

**arXiv ID:** 2612.23799 | [PDF](https://arxiv.org/pdf/2612.23799v1)

**作者:** Avishek Biswas `[一作]` (Socialtrait AI), Suraj Narayanan Sasikumar `[通讯]` (Socialtrait AI)

**关键词:** `Artificial Intelligence` `Meta Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential` `Benchmark`

本文提出了上下文内技能库（In-Context Skill Libraries, ICSL），这是一个无需训练的框架，可在不更新任何模型权重的情况下从原始智能体轨迹中抽取可复用的技能库，其中每项技能都是一段置于执行者提示词中的自然语言指令，用于命名某种情境、规定相应动作，并附带一条关于该动作有效性的经验教训。该框架研究了两种技能抽取器：HT-ICSL（分层轨迹ICSL），它对单个步骤进行标注、从每个回合中蒸馏出技能并将其聚合为列表；以及RLM-ICSL（递归语言模型ICSL），它将原始轨迹置于Python交互式解释器（REPL）中，由模型自行决定检查什么内容以及如何管理其上下文，进而生成候选技能。两种抽取器生成的技能库在TextCraft和ALFWorld上均优于无技能基线，其中最佳技能在TextCraft上将任务成功率提升0.104，在ALFWorld上提升0.260；但在HotPotQA上，最佳技能库的答案F1为0.825，而无技能时为0.828，表明在该基准上没有带来收益。在与两种同期提出的免训练方法于全部三个环境、且在完整技能库提示与基于目录检索两种设置下进行的对比中，更强的ICSL变体在六项对比中有五项领先，第六项持平。

---

## 363. AdaELF: Adaptive Sampling for Efficient Embedded Language Flows via Convergence-Aware Early Stopping and $\hat{x}_0$-Decoding

**arXiv ID:** 2612.23806 | [PDF](https://arxiv.org/pdf/2612.23806v1)

**作者:** Fei Zuo `[一作]` (Fudan University), Kezhi Wang `[通讯]` (Brunel University of London)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Text`

嵌入式语言流（Embedded Language Flows，ELF）在基于扩散的文本生成器中达到了当前最优质量，但每个样本需要 32–64 步迭代去噪，相比单次前向传播的模型带来 32–64 倍的开销，限制了其在延迟敏感场景中的部署。现有的加速方法无法迁移到 ELF：离散扩散的提前停止依赖于逐词元的置信度，而连续嵌入空间中不存在此类信号；图像扩散的调度器则使用像素空间指标，与文本质量并不对应。作者观察到，在 ELF 的 x-预测参数化下，干净嵌入估计 x̂₀ 在采样轨迹完成之前便已充分收敛，且从该早期估计解码所得的质量与轨迹终点相当甚至更优。基于这一观察，他们提出了 AdaELF——一种免训练的自适应采样方法，通过监测嵌入漂移（即相邻 x̂₀ 预测之间的 L2 变化）来确定每个样本的停止点，额外开销可忽略不计。AdaELF 在 WMT14 德译英任务上将神经函数评估次数减少 79%（从 64 步降至 13.2 步），在取得 30.8 BLEU 的同时实现 3.9 倍的墙钟时间加速；在 XSum 上减少 85%，加速 4.2 倍；在 OpenWebText 上减少 66%，加速 3.0 倍，并将困惑度从 23.4 改善至 21.0（distinct-2 从 0.485 降至 0.327）。在 Diffusion-LM 上的初步实验表明，早期 x̂₀ 收敛现象并不局限于 ELF，提示该现象对连续嵌入空间语言模型具有更广泛的适用性。

---

## 364. Understanding and Enhancing the Phase-Dependent Acceleration of SAM

**arXiv ID:** 2612.23798 | [PDF](https://arxiv.org/pdf/2612.23798v1)

**作者:** Shunki Arata `[一作]` `[通讯]` (University of Tokyo), Shunki Arata (University of Tokyo)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

锐ness感知最小化（Sharpness-Aware Minimization, SAM）的实证成功通常被归因于其对更平坦极小值的偏好，但本文认为，平坦极小值的选择并不能完全解释其优势，尤其是在SAM与$\ell_2$正则化联合使用时，因为正则化会使正则化目标的极小点变得唯一。相反，作者在目标函数满足某种结构条件的假设下证明：在优化中期中，当最优性间隙已 moderately 缩小但仍不可忽略时，SAM能够加速期望目标上界的下降——每次梯度评估所取得的下降速率约为随机梯度下降（SGD）的两倍。这项工作首次从纯优化加速（而非基于锐度的泛化效应）的角度揭示了SAM的作用机理。基于这一洞见，作者提出了非归一化与归一化随机梯度下降（UN-SGD），它在更温和的理论假设下保留了这一加速效果，且每次迭代仅需一次梯度评估。在凸与非凸设置下的数值实验均验证了UN-SGD在目标函数下降速度上优于SGD和SAM。

---

## 365. Advise, Execute, Verify: Pairing Industrial Agents with Exact Solvers Under Drift

**arXiv ID:** 2612.23805 | [PDF](https://arxiv.org/pdf/2612.23805v1)

**作者:** Shivraj S. Bhatti `[一作]` (Dassault Systèmes), Harshal Nahane `[通讯]` (Dassault Systèmes)

**关键词:** `Artificial Intelligence` `Optimization` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

本文研究了在一个模拟的航空航天认证工厂中如何将大语言模型智能体与精确优化求解器进行配对——在该场景中，企业记录会因审批过期、实验室漂移以及跨部件共享测试件等原因而悄然与物理现实失去同步。作者发现，若仅将求解器作为咨询工具提供而由智能体保留执行权，其表现与无辅助模型相比并无提升；而一旦反转控制权——即由智能体陈述其认为记录所载内容并将执行权交给求解器——平均性能提升16.0分（从100分制下的58.5分升至74.5分），三次运行的可靠性提高至五倍，在24个回合中有10个回合的三次运行均达到70分，而无辅助基线仅为2个回合；在两个开放权重模型家族中也观察到方向一致的改进（分别提升17.2分和5.2分）。反事实重放分析表明，有纪律的复用前测试对性能增益的贡献（+29.6分）大于精确调度（+11.8分）。在执行前将智能体陈述的事实与实时数据表进行核对、仅标记不一致而不给出答案，可促使模型在每一次运行中都调用求解器，相比配对的无辅助运行提升12.6分。此外，当记录在交接后于任务中途发生变化时，只有可中断的执行方式——即在记录发生漂移时暂停并交还控制权——才能明显优于无辅助模型，在受扰动的案例上提升29.0分。基于该航空航天工厂及第二个汽车采购试点的结果，作者得出结论：可靠性取决于工作与权限如何划分——让智能体负责解读杂乱记录，让确定性软件负责执行与验证，并在现实发生变化的一刻立即交还控制权。

---

## 366. Uncertainty-Aware Reward Modeling for Partial Label Disambiguation

**arXiv ID:** 2612.23790 | [PDF](https://arxiv.org/pdf/2612.23790v1)

**作者:** Jinfu Fan `[一作]` (Qingdao University), Min Gan `[通讯]` (Xiangjiang Laboratory)

**关键词:** `Machine Learning` `Classification` `Reinforcement Learning from Human Feedback` `Optimization` `Data-Centric Learning` `Reinforcement Learning` `Contrastive Learning`

本文研究部分标签学习（Partial Label Learning, PLL）问题，即每个训练实例被标注为一组候选标签，其中仅有一个为正确标签；在这一设定下，现有方法依赖启发式消歧或迭代式标签精炼，容易出现误差累积且缺乏可靠的不确定性估计。作者提出UA-PLL，将标签选择建模为不确定性条件下的单步决策问题，把分类器建模为基于Dirichlet分布的策略网络，从而借助证据深度学习实现有原则的不确定性量化。不同于确定性的消歧方式，该方法采用Actor-Critic架构，通过随机策略为高不确定性实例自适应地选择候选标签，以缓解误差传播；同时设计了统一的奖励机制，将信念演化（刻画预测更新过程中的信息增益）与偏好感知证据（在强制满足部分标签约束的同时惩罚相互矛盾的预测）结合起来。此外，一个基于KNN的标签精炼模块通过最大化互信息来利用实例之间的语义相关性，以增强局部结构一致性并提高对含噪候选标签的鲁棒性。作者给出了关于收敛性与偏差缩减的理论分析，并通过大量实验表明UA-PLL在多种PLL场景中均具有有效性和鲁棒性。

---

## 367. Non-Uniform Language Identification in the Limit

**arXiv ID:** 2612.23785 | [PDF](https://arxiv.org/pdf/2612.23785v1)

**作者:** Anay Mehrotra `[一作]` (Stanford University), Carey Yi `[通讯]` (Stanford University)

**关键词:** `Formal Languages and Automata Theory` `Text`

本文研究极限意义下的语言识别问题，具体探讨在何种条件下，学习者识别目标语言所需的样本数量可以被一个与样本呈现顺序无关的界所限定。学习者必须在极限意义下识别出每一个目标语言，并且一旦观察到某个依赖于目标语言的数量的不同正样本，就必须给出正确答案；允许这一界依赖于目标语言构成了一种非一致性的保证。作者通过 Angluin 极限识别条件的一个变体刻画了哪些可数语言族允许非一致性识别，并类似地刻画了更强的要求——一致性识别，即对每个目标语言所需的样本数量相同。作者将这些刻画推广到若干变体：将输出要求放宽为允许输出一个与目标语言仅在有限多个串上不同的语言、允许学习者输出至多 k 个猜测的列表（其中必须有一个是正确的）、提供负样本、或为每个样本、或为每个样本的每个前缀附加依赖于目标语言的辅助标签（颜色）。结果表明，对于某些可极限识别的语言族，即使允许有限多个不一致、允许 k 个猜测的列表、提供负样本、或为每个样本附加 m 种颜色之一，非一致性识别仍然失败，其中 k 和 m 为任意有限数。相反，若用仅两种颜色、按一个不依赖于该语言族的规则为每个样本的每个前缀着色，则每个可数的无限语言族都可实现非一致性识别。

---

## 368. Reinforced Neural Processes: Learning Memory Policies for Efficient Sequential Prediction

**arXiv ID:** 2612.23780 | [PDF](https://arxiv.org/pdf/2612.23780v1)

**作者:** Nibraas Khan `[一作]` (Mitsubishi Electric Research Laboratories), Christopher Laughman `[通讯]` (Mitsubishi Electric Research Laboratories)

**关键词:** `Machine Learning` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Meta Learning` `Convolutional Neural Network` `Transformer` `Reinforcement Learning` `Image` `Sequential` `Time Series` `Benchmark`

神经过程（Neural Processes）通过以观测到的输入-输出样本构成的紧凑上下文集为条件进行预测，为不确定性感知回归提供了一种轻量级框架；但在新观测依次到达的持续学习场景中，需要保留哪些样本便成为一个在线记忆问题。现有的有界记忆实现依赖固定启发式方法，如滑动窗口、储备采样或惊讶度阈值，每种方法都编码了一种静态的记忆先验，无法适应数据。为解决这一问题，作者提出了强化神经过程（Reinforced Neural Processes，RNP），这是一种与骨干网络无关的记忆框架，它将分层上下文缓冲区与门控式双分支编码器相结合，并从模型自身的预测信号中学习插入/淘汰策略，具体而言，该信号是每次记忆操作相对于其反事实替代方案所诱导的下游对数似然。该框架在基于注意力的骨干（R-ANP）和基于卷积的骨干（R-ConvCNP）上分别实现，并在四个流式基准数据集——延迟微分系统、状态切换流、突变MNIST以及可穿戴设备能量消耗数据集——上、在不同的记忆预算下进行了评估。表现最佳的RNP变体在32个评估设置中的27个里取得了最高的似然值，表明在有界记忆条件下进行序列预测时，学习得到的记忆策略能够优于静态启发式方法。

---

## 369. Multimodal tactile dataset of 1,854 garments under motion-controlled robotic sliding

**arXiv ID:** 2612.23763 | [PDF](https://arxiv.org/pdf/2612.23763v1)

**作者:** Takekazu Kitagishi `[一作]` (ZOZO Research), Takefumi Hiraki `[通讯]` (University of Tsukuba)

**关键词:** `Robotics` `Classification` `Recognition` `Data-Centric Learning` `Robotic Intelligence` `Image` `Audio` `Multimodality` `Time Series` `Benchmark`

摩擦诱发的服装摩擦声响与振动同其触觉特性密切相关，并取决于面料本身以及摩擦的速度、方向和力度，但目前尚无公开数据集在多种商用服装上记录过此类信号，妨碍了系统性的比较研究。为填补这一空白，作者发布了ZOZO服装触觉数据集，这是一个多模态触觉数据集，包含1,854件二手商用服装，由机器人对其中2,096个服装表面在80种条件（八个方向、五种速度、两种力度）下各摩擦四次，从而获得670,720次摩擦的摩擦声、三轴加速度和法向力记录，并附有照片、表面扫描和纤维成分信息。一个摩擦声分类器在留出重复样本上识别表面的准确率达98.1%，表明这些记录具有可重复性且能够区分不同表面；但当同一条滑动轨迹上的两个方向均被留出时，准确率降至49.3%–86.2%，说明记录具有方向依赖性。作者认为，该数据集可支持用于分析和传达服装触觉特性的技术开发，例如远程触觉交流与面料设计。

---

## 370. A multi-sequence MRI foundation model for rectal cancer assessment

**arXiv ID:** 2612.23765 | [PDF](https://arxiv.org/pdf/2612.23765v1)

**作者:** Jia Yu `[一作]` (Fudan University Shanghai Cancer Center), Tong Tong `[通讯]` (Fudan University Shanghai Cancer Center)

**关键词:** `Artificial Intelligence` `Classification` `Representation Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging`

直肠磁共振成像（MRI）是直肠癌诊疗的核心手段，但定性判读存在观察者间差异，而现有计算模型往往局限于特定任务或缺乏分期针对性。为此，作者提出了RectalFM——一种面向疾病的视觉-语言基础模型，该模型在21,626例常规直肠MRI检查及其相关报告上进行预训练，并采用层级化多序列聚合、多模态监督以及随机序列丢弃作为关键训练机制。在包含1,646例患者的内部队列、六个外部队列及前瞻性队列的评估中，冻结参数的RectalFM在13项肿瘤特征化任务上均优于通用基础模型和经微调的视觉Transformer，宏平均曲线下面积（AUROC）在内部队列为0.775、外部队列为0.713、前瞻性队列为0.804。相同的冻结表征在与临床协变量结合后提升了治疗后完全缓解的预测性能（AUROC 0.740），并可仅凭治疗前MRI实现复发风险分层，同时将六位放射科医师的平均病理分期准确率从75.1%提高至82.5%。值得注意的是，仅使用5%的训练标签时，冻结的RectalFM在平均分类AUROC上即超过了所有使用全量数据的对比模型；而序列丢弃策略使扩散加权成像单独缺失时的AUROC损失降低了75.6%，凸显了多序列训练方法的稳健性。作者据此认为，基于常规临床档案的疾病导向预训练为构建具有泛化能力的医学影像人工智能提供了一条切实可行的路径。

---

## 371. Beyond Local Reconstruction: Transition Reconstruction for Quantizing Diffusion Models

**arXiv ID:** 2612.23758 | [PDF](https://arxiv.org/pdf/2612.23758v1)

**作者:** Zhouyi Qian `[一作]` (Harbin Institute of Technology), Zhichang Guo `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Super Resolution` `Generation` `Compression` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Transformer` `Diffusion model` `Image`

现有的扩散模型训练后量化方法通常以中间特征作为局部重建目标，对单个层或模块进行重建，但由于在推理过程中所有量化算子都参与每一个反向去噪步骤，局部量化误差会在各量化位置之间传播并被放大。为解决这一问题，本文提出了TRecQ-DM，一种直接重建模型原生的反向转移过程、而非依赖局部特征匹配的训练后量化框架。该框架包含两个组成部分：去噪转移重建（Denoising Transition Reconstruction, DTR），在相同的当前状态、条件、时间步和采样随机噪声下对齐全精度与量化后的下一状态；以及转移引导量化求解器（Transition-Guided Quantization Solver, TQS），用于初始化等效通道缩放因子，并将其与逐权重取整、权重缩放因子以及按时间步条件化的激活量化网格进行联合优化。在六个U-Net与DiT骨干网络上、于自然图像和遥感超分辨率基准下采用4比特权重与激活量化的评估中，TRecQ-DM在每个骨干网络上均取得了所有对比基线中最优的PSNR、SSIM和LPIPS。在校准效率方面，它所需的校准时间最短——比最快的基线快达3.75倍——且峰值内存占用最低。在原生INT4部署下，该方法可实现2.91–4.55倍的去噪器加速和6.19–6.48倍的去噪器存储压缩。作者进一步验证了该方法在Stable Diffusion v1.4文本到图像生成任务上的泛化能力。

---

## 372. Decoupling the Unix Dynamic Linker from the C Library

**arXiv ID:** 2612.23815 | [PDF](https://arxiv.org/pdf/2612.23815v1)

**作者:** Rui Ueyama `[一作]` (University of Tokyo), Takahiro Shinagawa `[通讯]` (University of Tokyo)

**关键词:** `Operating Systems`

在类 Unix 系统上，动态链接器与 C 库紧密耦合，这意味着希望使用自定义加载器的程序还必须替换系统的 libc，从而带来沉重的维护负担，阻碍了加载器设计的创新。本文表明，可以通过在加载器与 libc 之间定义一个小巧的公共接口来实现二者的解耦：加载器负责加载、链接和线程局部存储，而 libc 处理其余所有事务。作者围绕该接口重新组织了 glibc、musl 和 FreeBSD 的 libc，且未改变它们的 ABI，并分别用各自的测试套件对其进行了验证。为展示这种分离的实际益处，作者实现了一个从零开始的加载器，可与全部三种 C 库协同工作，并为其添加了三项特性——其中包括在加载时进行全程序分析以强化控制流保护——每项特性都只需对加载器做少量改动，而无需修改 libc。作者认为，这种解耦使得以往需要为所有人修改 libc 才能实现的加载器创新，如今任何人都可以在自己的程序中进行探索。

---

## 373. CRMVoiceBench: Evaluating Dynamic Voice Agents for Stateful CRM Workflows

**arXiv ID:** 2612.23753 | [PDF](https://arxiv.org/pdf/2612.23753v1)

**作者:** Jielin Qiu `[一作]` (Salesforce AI Research), Huan Wang `[通讯]` (Salesforce AI Research)

**关键词:** `Software Engineering` `Safty and Privacy` `Data-Centric Learning` `Large Language Model` `Agentic AI` `Audio` `Text` `Multimodality` `Benchmark`

可靠的客户关系管理（CRM）语音智能体必须将口语化请求转化为正确且经过授权的操作，并准确报告其执行结果，然而现有系统尚未针对这种端到端能力进行系统性评估。作者提出了CRMVoiceBench，这是一个包含160个场景的可执行基准，涵盖销售、服务以及跨通话延续的工作流程；其中，一个具备情境感知能力的动态呼叫方按需合成每一句话语，并根据智能体返回的对话内容进行调整，而智能体则通过一套共享的公共工具契约来操作持久化的CRM系统。评估方式是将完整交互过程、已提交的状态以及交易审计历史整合为一次针对整个案例的判定，并辅以确定性检查。在对11种配置、六项能力指标以及首次语音响应等待时间进行测试后，作者发现每种配置都至少有四分之一的场景未能成功，且每种配置都记录到了策略违规行为；值得注意的是，业务需求的高部分完成率并未转化为完整工作流程的可靠完成。分析识别出记录操作、策略遵循、口语化结果汇报以及跨通话一致性方面的失败，同时响应等待时间存在显著差异；该基准的溯源证据与保留的协议历史记录旨在支持对这些失败的调查，同时使评估者的局限性得以明确呈现。这些发现揭示了CRM语音智能体仍面临的重大挑战，并促使人们转而评估完整的业务成果，而非流利的回复或孤立的单次成功操作。

---

## 374. SurgForge: A Multi-Physics Simulation and Synthetic Data Platform for Surgical Robot Learning

**arXiv ID:** 2612.23756 | [PDF](https://arxiv.org/pdf/2612.23756v1)

**作者:** Yunxi Tang `[一作]` (Chinese University of Hong Kong), Xiangyu Chu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Robotics` `Data Synthesis` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Agentic AI` `Image` `Video` `Multimodality` `Sequential` `Biomedical Data` `Physics Related` `Benchmark`

自主手术机器人在离体和在体环境中均已取得进展，但真实世界中的手术交互数据——尤其是同步的机器人状态、动作与视觉观测——仍然稀缺，这使得仿真成为实现可扩展数据生成、策略开发与系统性评估的必要手段。现有平台往往与特定物理求解器或渲染方式绑定，限制了其在不同机器人系统与学习流程之间的可扩展性。为解决这一问题，本文提出SurgForge，一个面向手术机器人学习的GPU加速仿真平台，它在基于Newton物理引擎构建的可扩展基础设施中集成了仿真与合成数据生成。与面向特定任务的手术仿真器不同，SurgForge提供了一个统一的平台，集成多种物理求解器以支持多样化的手术机器人系统和可变形组织模型，同时支持交互式仿真与大规模并行推演，并将视觉渲染与物理解耦，从而能够从可复用的交互轨迹中生成多样化的标注数据集。该平台目前提供20余项任务，主要为康诺医疗（Cornerstone Robotics）的商业化手术系统Sentire（C1000）开发，并额外支持开源的达芬奇研究平台（dVRK）。实验表明，该平台可支持强化学习、模仿学习以及诸如"代码即策略"等智能体式研究，并支持视觉运动策略的仿真到现实迁移。

---

## 375. CineMuse: Learning Cinematic Language from References for Multi-Shot Video Creation

**arXiv ID:** 2612.23824 | [PDF](https://arxiv.org/pdf/2612.23824v1)

**作者:** Chubin Chen `[一作]` (Tsinghua University), Dan Xu `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Mixture of Experts` `Diffusion model` `Video` `Text`

本文研究了电影级多镜头视频生成所面临的挑战，该任务既需要对电影语言的整体把控，也需要对多样化创作模式的灵活支持。现有方法主要依赖文本提示或针对特定条件的模块，难以表达复杂的导演意图，也难以灵活地容纳部分已观测的素材。为克服这些局限，作者提出了CineMuse——一个用于参考引导式多镜头视频创作的统一框架，该框架通过混合Transformer（Mixture-of-Transformers，MoT）架构实现上下文内学习，其中参考视频流与目标视频流通过上下文注意力进行交互，从而为目标剧本推断参考作品的摄影手法与叙事节奏。此外，该框架引入了逐帧流时间步条件控制机制，依据所分配的时间步独立管理每一帧的噪声水平，从而能够在任意时间位置上无缝融入目标观测内容。大量实验表明，CineMuse在摄影风格契合度、叙事节奏对齐以及视觉质量方面均优于现有方法，为多样化的多镜头创作模式提供了一种统一的解决方案。

---

## 376. Last-iterate convergence of non-convex online SGD with dependent data

**arXiv ID:** 2612.23764 | [PDF](https://arxiv.org/pdf/2612.23764v1)

**作者:** Jing An `[一作]` (Shanghai Jiao Tong University), Zihao Ma `[通讯]` (Imperial College London)

**关键词:** `Machine Learning` `Optimization` `Sequential`

本文研究了在非凸优化问题中，当训练数据服从时间相关的phi-混合过程时随机梯度下降（SGD）的收敛行为，从而突破了样本独立同分布的标准假设。作者分析了采样策略、数据相关性的衰减速率以及优化动力学如何共同影响最终迭代点的收敛性。具体而言，本研究考察了子采样和小批量采样方法如何缓解数据依赖性对训练的负面影响，以及这些方法的有效性如何取决于底层数据生成过程的混合速率。

---

## 377. Faster Program Loading on Linux

**arXiv ID:** 2612.23814 | [PDF](https://arxiv.org/pdf/2612.23814v1)

**作者:** Rui Ueyama `[一作]` (University of Tokyo), Takahiro Shinagawa `[通讯]` (University of Tokyo)

**关键词:** `Operating Systems` `Optimization` `Computational Efficiency`

在Linux上，当一个程序依赖大量或大型的共享库时，程序加载可能很慢——即使所有文件都已存在于页缓存中，某些程序从启动到进入main函数仍需100毫秒以上。其根本原因在于，加载器在启动时执行了大量串行工作，在任何代码运行之前就要构建出进程完整的内存映像，而进程通常只使用该映像中的一小部分。为解决这一问题，作者提出了一种重新分配工作的设计方案，将任务在链接器、加载器和内核之间重新划分：链接器记录每个导入符号由哪个库定义，使加载器无需再进行搜索；链接器以内核可在首次访问页面时惰性应用的形式存储重定位信息；加载器则使用多线程执行文件映射和符号解析等剩余任务。ELF格式以向后兼容的方式得到扩展，使得修改后的链接器生成的文件仍能在未经修改的Linux系统上加载，只是无法获得加速效果；并且与预链接（prelinking）不同，该设计仍与ASLR保持兼容。在原型评估中，包括FFmpeg、Clang和LibreOffice在内的十二个程序的加载速度提升了2.7倍至11倍；例如，FFmpeg进入main函数仅需20毫秒，而原先需要104毫秒。此外，当这些程序从main函数立即返回时，其私有脏内存减少了26%至76%，因为重定位仅被应用于程序实际访问过的页面。

---

## 378. When HardNegatives Give Away the Answer in Cross-Modal Retrieval

**arXiv ID:** 2612.23813 | [PDF](https://arxiv.org/pdf/2612.23813v1)

**作者:** Menghao Fang `[一作]` `[通讯]` (Tianjin University), Menghao Fang (Tianjin University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Data-Centric Learning` `Contrastive Learning` `Image` `Text` `Audio` `Multimodality` `Biomedical Data` `Benchmark`

本文研究了跨模态检索评估中的一项漏洞：当所选困难负样本与正确图像高度相似时，仅凭候选集本身即可意外地推断出答案。作者依据已发表的采样规则重建了 EVD-Bench Hard-10，并证明选择与其余九个候选平均相似度最高的图像可获得 85% 的准确率，而随机猜测仅为 10%，由此提出了"画廊泄漏"（gallery leakage）这一概念，用以刻画仅依赖候选集的最优预测器相对于随机猜测所具有的优势。他们在理论上证明，当且仅当在每个具有正概率的候选集内目标分布是均匀的时候，这种泄漏才会消失，并在三个 EEG 队列的八选一检索实验中对此进行了实证验证：将候选集中心性加入检索得分可在目标被锚定时提升准确率，但在均匀旋转条件下反而降低准确率。为了在不产生泄漏的情况下保留困难负样本，作者提出了 Coverage-maximin 方法，该方法通过对候选集加权，使目标频率在整个图像池中趋于均衡，并保证在多个视觉空间中每个指定邻居都能获得最低限度的曝光；在两个文本到图像数据集和一个语音到图像数据集上的评估表明，该方法在四选一和八选一检索设置下均能覆盖 100% 的指定困难负样本，并且在候选相似度匹配、查询与评分预算相同的条件下，相较于多空间 Symmetric-Hard 方法，将完整协议 Top-1 准确率估计的均方根误差降低了 0.428 至 0.672 个百分点。作者建议未来的评估工作同时报告仅依赖候选集的准确率以及归因于查询正确配对的增益。

---

## 379. TraceGym: Failure-Driven Environment Synthesis for Training Terminal Agents

**arXiv ID:** 2612.23755 | [PDF](https://arxiv.org/pdf/2612.23755v1)

**作者:** Dingjie Song `[一作]`, Ran Xu `[通讯]`

**关键词:** `Artificial Intelligence` `Data Synthesis` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

在终端环境中运行的智能体仍然频繁出错，尽管已有工作将此类失败用作推理时反馈、用于对修正后的轨迹进行微调，或围绕失败能力合成新任务，但这些方法都没有让智能体重新回到其出错的具体情境并学会在该情境下正确行动。本文提出了TraceGym，一个全自动化的流水线，它将智能体的失败转化为可执行的训练环境：首先将错误蒸馏为"失败契约"——即对错误决策及其正确替代方案的可复用规约；随后通过最小化改动（同时保留任务目标与验证器）在取自独立训练池的任务中重现每个契约；最后以现有验证器作为唯一的奖励信号进行训练，无需新的奖励设计或教师示范。实验从Qwen3.6-27B在Terminal-Bench 2.1上的失败案例出发，并使用与该基准不重叠的任务池，TraceGym生成了225个训练环境；在同一模型上对这些环境进行训练后，Terminal-Bench 2.1的成功率从48.8%提升至56.2%，超过了在同一任务池上进行强化学习在同一评估协议下取得的50.3%。在分布外基准TerminalWorld-Verified上，成功率从44.5%提升至50.0%；该方法还能泛化到另一模型Qwen3.5-4B（其自身的失败案例并未用于环境合成），并在两个基准上均带来提升。

---

## 380. Vector length shifts MTEB classification rankings under a fixed-penalty probe

**arXiv ID:** 2612.23818 | [PDF](https://arxiv.org/pdf/2612.23818v1)

**作者:** Miit Daga `[一作]` (Vellore Institute of Technology), Swarna Priya Ramu `[通讯]` (Vellore Institute of Technology)

**关键词:** `Computation and Language` `Classification` `Representation Learning` `Explainability and Interpretability` `Transformer` `Text` `Benchmark`

本文研究了文本嵌入模型的向量长度（范数）如何影响大规模文本嵌入基准（MTEB）中的分类排名，并指出将向量按常数 c 重新缩放在数学上等价于将逻辑回归探针的固定 ℓ2 惩罚项除以 c²。作者对 254 个英语模型进行了审查，发现其中 58 个模型因配置原因返回未归一化的向量，另有 7 个模型很可能也是如此；他们通过基准自身的评测流程对这 37 个模型重新打分，将向量归一化为单位长度，结果有 83% 的官方任务分数在半分之内的误差范围内被复现。在单位长度下，全部 37 个模型在 Banking77 上的准确率均下降，而 35 个模型在 TweetSentimentExtraction 上的准确率上升；七项分类任务的排名 Kendall's τ_b 为 0.955，共有 715 个模型对发生次序交换——37 个模型中有 30 个排名下降最多达 58 位，而排名上升的七个模型中有六个是静态词嵌入模型，且这 37 个模型中排名最高者仅位列第 79 名。在一个包含 115 个模型的子集中，37 项排名变化里有 34 项在向量长度放大至十倍时保持符号不变，有 21 项在缩小至十分之一时保持符号不变；在波兰语评测集上（重新打分 30 个模型）τ_b 为 0.928，但仅有 76% 的官方分数被复现，因此这一验证较弱。作者还表明，在探针之前对特征进行标准化可使其对全局尺度保持不变，所得分数比官方探针的中位数低 0.37 分，并建议用户核实每个模型是否对其输出进行了归一化。

---

## 381. Worlds Teach, Actions Execute: Decoupled World-to-Action Distillation for Robot Manipulation

**arXiv ID:** 2612.23828 | [PDF](https://arxiv.org/pdf/2612.23828v1)

**作者:** Yajie Li `[一作]` (Fudan University), Li Zhang `[通讯]` (Fudan University)

**关键词:** `Robotics` `Knowledge Distillation` `Computational Efficiency` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision-Language-Action Model` `World Model` `Image` `Video` `Text` `Multimodality` `Benchmark`

世界动作模型通过学习在预测机器人动作的同时预测未来场景来提升机器人控制能力，但在控制过程中运行大型视频模型代价高昂，而近期那些减少或跳过视频生成的方法在部署时仍然需要视频骨干网络。DAWN（Decoupled Action from World kNowledge，将动作与世界知识解耦）通过仅在训练阶段将世界模型作为教师、在推理阶段部署独立的动作模型来解决这一问题。一个关键挑战在于，教师的未来场景特征同时编码了物体与夹爪的运动信息以及诸如背景纹理等视觉外观信息，因此直接进行特征匹配可能会使动作模型的能力被引向与控制无关的视觉细节。为解决这一问题，DAWN 引入了一个辅助的图像生成分支来建模外观；在训练过程中，该分支与动作模型共同重建教师的未来场景特征，从而促使动作模型专注于与操作相关的变化。训练完成后，世界模型和辅助分支均被丢弃，仅保留动作模型，直接从当前观测和语言指令预测动作。在 LIBERO、LIBERO-Plus、RoboTwin 2.0 以及六项真实世界任务上的实验表明该方法具有有竞争力的操作性能；在 RTX 4090 上的对比中，相对于始终运行世界模型的变体，DAWN 将所报告的推理延迟从 148.5 毫秒降至 79.6 毫秒（降低 46.4%），同时取得了相近的基准成功率。

---

## 382. Warrant: The Wearable as Judge for Depth-Based Stress and Craving Sensing

**arXiv ID:** 2612.23822 | [PDF](https://arxiv.org/pdf/2612.23822v1)

**作者:** Harshit Sharma `[一作]` (Arizona State University), Asif Salekin `[通讯]` (Arizona State University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Knowledge Distillation` `Representation Learning` `Biomedical Data` `Multimodality` `Time Series`

本文研究了仅依靠深度相机能否监测阿片类药物使用障碍康复者体内的压力与渴求状态——该任务的难点在于，相对于每帧画面中占主导地位的体型与体位变化，内部状态信号往往十分微弱且因人而异。作者使用一个新采集的同步深度-腕动数据集（71名受试者，其中22名为阿片类药物使用者，49名为对照），发现来自不同预训练体系的冻结深度模型均能检测上述两种状态，但彼此之间存在分歧，且最优模型因个体而异，而仅凭深度信息并无准则可选出该模型。入组阶段可获得、但部署阶段不可获得的腕部传感器构成了特权信息，然而所测试的六种知识蒸馏方法得分均低于其所蒸馏的最优深度模型，表明蒸馏未能有效迁移可穿戴设备的信号。所提出的方法Warrant转而将可穿戴设备用作评判者：在单个无标注的入组时段内，依据各冻结深度模型对该个体时间窗排序与可穿戴设备排序的接近程度为其赋予权重，该过程具有闭式解且无需训练，部署时仅需深度数据。作者给出了理论论证：在传感器误差相互独立的条件下，各模型与可穿戴设备的一致性按一个共享因子正比于其与真实状态的一致性，因此较弱的可穿戴设备会缩小权重，但在期望意义上不会改变权重的排序。实验上，Warrant在压力检测上达到0.749的AUC，在渴求检测上达到0.847，在两项任务上均优于全部六种蒸馏方法，并在压力任务上优于全部九种集成基线。

---

## 383. Rotation-Aware UAV Thermal Geo-localization with Uncertainty-Guided Heading Search

**arXiv ID:** 2612.23820 | [PDF](https://arxiv.org/pdf/2612.23820v1)

**作者:** Jiuhong Xiao `[一作]` (New York University), Giuseppe Loianno `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Retrieval` `Autonomous Driving` `Robotic Intelligence` `Anomaly Detection` `Convolutional Neural Network` `Simultaneous Localization and Mapping` `Image`

本文研究了无全球导航卫星系统（GNSS）条件下无人机（UAV）的热红外地理定位难题：需要在航向任意偏差以及低对比度、无纹理地形的前提下，将热红外图像与卫星作物图进行匹配。作者提出了RotSTHN，一种旋转感知的深度单应变换估计器，能够容忍超出现有方法范围的航向误差；并引入了旋转感知测试时数据增强（RotTTA），该方法通过将卫星作物图旋转至各个候选航向来逐一评估，保留不确定性最小的匹配结果，并以数据驱动的方式标定拒识阈值。在失效检测方面，系统利用同一不确定性信号剔除不可靠匹配，并通过相对于卡尔曼滤波预测值的χ²检验去除剩余的粗差。在白天和夜间使用两种不同热红外相机对九次飞行记录进行回放时，被接受的匹配平均误差为5.7–27.4米。当在其中四次飞行中注入最高±180°的航向误差和最高3%的里程计漂移，且每次估计用于引导下一次匹配的搜索区域时，系统仍能可靠定位而不丢失跟踪，在±180°条件下其平均误差相比当前最先进方法降低了51–93%。

---

## 384. Enhanced Spatial and Temporal Disruption for Universal Adversarial Attack on SAM2

**arXiv ID:** 2612.23786 | [PDF](https://arxiv.org/pdf/2612.23786v1)

**作者:** Kexin Bao `[一作]` (Beijing University of Technology), Xilin Chen `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Adversarial Attack` `Object Tracking` `Transformer` `Video` `Image`

本文研究针对分割一切模型2（SAM2）的通用对抗攻击，即利用单一且与输入无关的扰动来诱发视频帧中的分割失效。作者指出现有攻击方法存在两点局限：一是未能使掩码解码器中的交叉注意力充分偏离目标对象，从而保留了空间定位功能；二是未能完全破坏SAM2用于时序传播的对象指针中所存储的目标信息。为克服上述问题，作者提出了ESTD（增强型空间与时序扰动）方法，通过去相关化交叉注意力图来削弱提示引导的定位能力，并通过偏移对象指针来扰乱跨帧传播。实验表明，ESTD取得了最先进的攻击效果，其平均mIoU低至34.15%，优于最强基线的50.85%，同时在跨数据集和跨模型迁移性方面也有提升。

---

## 385. NS-SES: Query-Anchored Sparse Evidence Selection with Null-Sink Anti-Contamination for Multi-Turn Jailbreak Guardrails

**arXiv ID:** 2612.23802 | [PDF](https://arxiv.org/pdf/2612.23802v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security` `Adversarial Attack` `Computational Efficiency` `Anomaly Detection` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential`

多轮越狱攻击通过将恶意意图分散到看似良性的多轮对话之中，使单个无害的提示在整体上诱导出有害输出，从而对已部署的大语言模型构成严重威胁。现有的单轮检测器无法捕捉跨轮次的风险累积，而当前依赖整体历史重新编码的生成式护栏则存在长上下文重复计算开销大、跨来源误报敏感以及攻击后上下文持续污染等问题。为应对这些局限，作者提出了NS-SES（Null-Sink稀疏证据选择，Null-Sink Sparse Evidence Selection），这是一种轻量级的黑盒前置于LLM的护栏方法，将多轮越狱检测重新表述为以查询为锚点的稀疏历史风险证据检索。NS-SES基于冻结的BGE-M3编码器并配以轻量级可训练头，融合了若干关键机制：消息级增量键值缓存以避免跨轮次的冗余重复计算、消息边界感知的分数平滑以聚合局部短语级线索、取值为零的空证据槽结合直通估计器的Top-K稀疏选择以抑制来自先前轮次的陈旧风险信号，以及状态感知的双通路路由，将无历史的冷启动检测与多轮推理分离。在一个多轮、多来源的测试集上，NS-SES在误报率不高于5%的条件下实现了87.79%的召回率；作者报告称，在低误报检测、攻击后恢复、词元级可审计性、内存效率以及实时延迟等多个维度上，NS-SES在所评估的多轮护栏方法中取得了最佳的总体部署权衡。

---

## 386. 3D Feature Interaction: How Local Cross-View Exchange Supports Voxel Reconstruction

**arXiv ID:** 2612.23774 | [PDF](https://arxiv.org/pdf/2612.23774v1)

**作者:** Qiang Yang `[一作]` (Harbin Institute of Technology), Fangyuan Li `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Transformer` `Image` `Multimodality`

本文提出了三维特征交互（3D Feature Interaction，3DFI）模块，这是一个模块化的融合阶段，旨在将跨视角交互引入物体体积表示以用于体素重建。共享的三维查询在规范化的网格上组织图像证据，其中特征保留各自的视角身份，并在融合之前于局部三维邻域内交换信息；该模块将标准的图像词元接口与空间解码器相连接，因而可以集成到现有的重建流程中。在使用通用图像编码器的情况下，3DFI的各个变体在ShapeNet上所有评测视角数量下均优于所有对比方法；值得注意的是，仅使用四个视角时，3DFI即取得80.37%的IoU，超过了使用二十个视角的最强基线的80.26%，而在使用二十个视角时，3DFI+达到83.21%的IoU。同样的交互机制在DTU基准上也提升了一个已有的多视角立体重建系统，表明其通用适用性超出了本文的主要设定。

---

## 387. Motion Before Appearance: Synthetic Motion Pretraining for Multi-Frame Tiny Object Perception

**arXiv ID:** 2612.23846 | [PDF](https://arxiv.org/pdf/2612.23846v1)

**作者:** Youssef Beshir `[一作]` (York University), Gunho Sohn `[通讯]` (York University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Segmentation` `Data Synthesis` `Representation Learning` `Convolutional Neural Network` `Transformer` `Video` `Image`

本文针对视频中小目标感知的难题——单帧外观线索微弱且时序标注稀缺——提出了"运动先于外观"（Motion Before Appearance, MBA）这一与架构无关的预训练原则与框架，让标准视频骨干网络先学会微小目标如何运动，再适应其外观。该方法使用一个在线生成器产生灰度视频片段，其中运动目标与随相机锁定的干扰物共享同一外观分布，从而使运动成为唯一的判别线索，并借助一个一次性使用的 CenterNet 风格检测头来监督定位与多时滞关联，下游任务仅迁移骨干网络权重。将 MBA 用于继续在 Kinetics-400 上预训练 MViTv2-S 与 Slow-R50 骨干网络后，DUST 检测 AP 提升 8.00 个点，MIST-Hard 分割 mIoU 提升 2.78 个点，ITSDT-15K 检测 mAP50 提升 2.57 个点；在架构匹配的对比中，除一项之外 MBA 均优于有监督与自监督的 Kinetics-400 初始化。冻结特征探针实验进一步表明，MBA 训练得到的骨干网络对速度的编码强度远高于 Kinetics-400 初始化，无论是在留出的合成形状与背景上还是在 MIST 基准数据上均如此。代码与预训练权重将公开发布。

---

## 388. PaiMonitor: An End-to-End IoT and Deep-Learning Platform for Species-Level Insect Counting and Density Monitoring on Sticky Traps in Tomato Fields

**arXiv ID:** 2612.23794 | [PDF](https://arxiv.org/pdf/2612.23794v1)

**作者:** Dr Gaurav Bhardwaj `[一作]` `[通讯]` (PaiByTwo Private Limited), Dr Gaurav Bhardwaj (PaiByTwo Private Limited)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Data Synthesis` `Computational Efficiency` `Data-Centric Learning` `Convolutional Neural Network` `Image` `Time Series` `Agriculture Related`

粘虫板是监测飞行害虫最廉价、使用最广泛的工具，但人工计数与鉴定速度慢、易出错，且频次过低，难以及早发现虫害暴发，削弱了印度农田中的有害生物综合治理。作者提出PaiMonitor——一种低成本端到端智能诱捕系统，由坚固外壳内的太阳能供电装置构成，利用树莓派摄像头每小时对黄色或蓝色信息素粘虫板拍照一次，记录环境传感器数据，并通过舵机执行器每48小时自动更换粘虫板；图像上传至AWS S3，由深度学习检测器识别五种番茄害虫（粉虱、蓟马、蚜虫、叶蝉/飞虱和蛾类），并在基于角色的网页仪表盘上展示。该检测器为参数量260万的YOLO11n网络，以约每毫米10像素的分辨率在相互重叠的640×640分块上运行，这对分辨1–2毫米的昆虫至关重要；由于缺乏标注的田间图像，模型在程序化生成、经域随机化处理的粘虫板数据集上训练，该数据集包含明确的昆虫形态、非目标干扰物和相机伪影。在留出的合成数据上，分块方法在全尺寸诱捕板图像上取得mAP@50为0.976、逐物种计数准确率98.5%，而整图处理在640像素下仅为13.5%、在1280像素下为83.8%。由于诱捕板会随时间累积害虫，作者采用分割与单调平滑方法，将含噪声的逐小时累积计数转换为每日新增捕获量，并可自动检测未经通知的换板操作；在三天六日、三台设备共219张图像的仿真中，该方法将每日逐物种绝对误差降至0.33只，而朴素差分法为0.46只。整个流程在两个CPU核心上处理一张图像仅需1.37秒，作者指出，在真实标注的PaiMonitor图像上进行验证仍是田间部署前的关键步骤。

---

## 389. DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding

**arXiv ID:** 2612.23924 | [PDF](https://arxiv.org/pdf/2612.23924v1)

**作者:** Steven Lee `[一作]` (Shuihua Future (Sichuan) Technology Co., Ltd.), Jiang Zhu `[通讯]` (Shuihua Future (Sichuan) Technology Co., Ltd.)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `AI Code Assistant` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

推测性解码通过让草稿模型提议候选词元、再由目标模型并行验证来降低大语言模型的推理延迟；但在代码编辑、程序修复和多轮对话等任务中，输出往往需要大段复制提示词内容，此时哪怕只有少量新生成的词元也会破坏基于检索的草稿生成所依赖的前缀匹配。DraftBridge 是一种与草稿器无关的检索式扩展，可附加到现有的神经草稿模型（即宿主）之上：它以宿主草稿的前缀作为精确匹配查询，在提示词和已提交输出中检索，将检索到的续写与宿主的候选词元在统一的验证预算下合并为共享前缀树，并在存在检索到的续写且宿主实测草稿开销较高时完全跳过宿主草稿——所有决策均由一条固定规则统一应用于各类宿主。作者将 DraftBridge 附加到横跨四种草稿器家族的五种宿主（独立草稿模型、EAGLE-3、SWIFT、DFlash 和 CaDDTree）以及两个 8B 目标模型上。在代码编辑基准 CanItEdit 和 HumanEvalFix 上，DraftBridge 在全部 20 个宿主-模型-数据集配置中均较未修改的宿主实现 1.05–3.83 倍加速，在 Llama-3.1-8B 上相较自回归解码最高达 8.73 倍。在通用基准 Spec-Bench 上，它在十个宿主-模型配置中的七个实现了最高 1.15 倍的加速（在多轮对话和输入锚定子任务上最高达 1.17 倍），同时在其余块扩散类宿主上保持了基线吞吐量。此外，当与 EAGLE-3、DFlash 或 CaDDTree 结合时，增强后的宿主性能优于作者评估的全部五种独立检索方法。

---

## 390. Rethinking Classical Priors in Deep Microscopy Super-Resolution: A Hypothesis-Driven Analysis

**arXiv ID:** 2612.23905 | [PDF](https://arxiv.org/pdf/2612.23905v1)

**作者:** Debasish Dutta `[一作]` (Gauhati University), Sanjib Kr. Kalita `[通讯]` (Gauhati University)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Restoration` `Convolutional Neural Network` `Image` `Biomedical Data` `Benchmark`

本研究批判性地评估了经典先验方法——具体而言是维纳滤波、Richardson-Lucy反卷积和BM3D去噪——在SRCACO-2共聚焦荧光显微数据集上对神经超分辨率模型性能的提升或阻碍作用，并以标准深度学习架构（SRCNN、EDSR）在基线和混合配置下进行基准对比。作者发现，尽管某些先验方法能够略微提升重建质量，例如在退化模型良好匹配的情况下可提升0.01 dB，但其简单且固定的集成方式会引入伪影、抑制已学习的特征或误导训练过程，从而对基于物理的先验预处理必然能改善基于学习方法的复原结果这一假设提出了质疑。该研究倡导更为审慎和协同优化的集成策略，例如可学习的先验方法或专为显微成像相关退化与噪声类型设计的即插即用模块，并强调了将领域专家知识与自适应学习相结合，对于开发稳健且具泛化能力的显微成像超分辨率管线具有重要意义。

---

## 391. A Complete Characterization of Polynomial Testability for Induced $H$-Freeness

**arXiv ID:** 2612.23899 | [PDF](https://arxiv.org/pdf/2612.23899v1)

**作者:** Yuichi Yoshida `[一作]` `[通讯]` (National Institute of Informatics), Yuichi Yoshida (National Institute of Informatics)

**关键词:** `Data Structures and Algorithms` `Graph`

本文给出了在稠密图模型中诱导 $H$-自由性何时可被多项式时间测试的完整刻画。作者证明，对于至少有两个顶点的图 $H$，诱导 $H$-自由性可以用 $\operatorname{poly}(1/\varepsilon)$ 次查询进行测试，当且仅当 $H$ 及其补图均为二部图，并且这一刻画对单侧误差和双侧误差的测试器都成立。在此工作之前，多项式可测试性仅在 $H$ 为四圈 $C_4$ 及其补图 $2K_2$ 的情形下仍是开放问题。作者通过为 $C_4$ 和 $2K_2$ 分别给出查询复杂度为多项式的单侧测试器，解决了这些剩余的开放情形。

---

## 392. INVAR: Randomization-Invariant Visual Representations for Zero-Shot Sim-to-Real

**arXiv ID:** 2612.23888 | [PDF](https://arxiv.org/pdf/2612.23888v1)

**作者:** Sunshine Jiang `[一作]` (Amazon FAR), Akash Sharma `[通讯]` (Amazon FAR)

**关键词:** `Robotics` `Domain Adaptation` `Representation Learning` `Knowledge Distillation` `Robotic Intelligence` `Contrastive Learning` `Auto Encoder` `Image`

本研究探讨了机器人能否在仿真环境与真实环境之间实现视觉不变性，类似于人类忽略视觉外观而聚焦于任务相关信息的能力，并提出了INVAR——一种面向零样本仿真到真实迁移的视觉表征方法。与依赖任务特定域随机化来训练视觉编码器和动作策略的经典仿真到真实方法不同，INVAR通过在无标注的仿真交互数据与机器人实际运行数据语料上进行自蒸馏，将多样化的仿真随机化因素提炼为一个不变的视觉编码器，且在表征学习过程中无需真实世界图像。使用冻结的INVAR编码器、仅在标称仿真数据上训练的策略可零样本迁移至真实世界。作者报告称，与采用标准域随机化训练的最先进预训练编码器所构建的相同策略相比，INVAR使成功率几乎翻倍：在灵巧操作任务中平均成功率达0.61（对比0.30），在平行夹爪操作任务中达0.65（对比0.32）。这些结果表明，将视觉不变性解耦为一个与任务无关的编码器，能够释放可扩展的零样本仿真到真实迁移的潜力。

---

## 393. Control First, Robustness Next: Decoupled Representation Learning for Visual RL Generalization

**arXiv ID:** 2612.23883 | [PDF](https://arxiv.org/pdf/2612.23883v1)

**作者:** Chanyong Heo `[一作]` (Sungkyunkwan University), Yusung Kim `[通讯]` (Sungkyunkwan University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Robotic Intelligence` `Domain Adaptation` `Reinforcement Learning` `Contrastive Learning` `Image` `Benchmark`

视觉强化学习仍然容易受到训练与部署之间视觉分布偏移的影响，而现有通过Q一致性正则化、掩码或辅助目标来提升鲁棒性的方法通常遵循一种耦合的表征学习范式，即面向控制的目标与面向鲁棒性的目标在同一训练框架内被联合优化。作者认为，这种耦合结构会在控制学习与鲁棒性学习之间引入有害干扰，从而降低原始环境下的控制性能，并限制在视觉偏移下的泛化能力。为解决这一问题，他们提出了"先分离再对齐表征"（STAR）方法，将视觉强化学习的泛化问题重构为解耦的表征学习：首先在弱数据增强下通过在线强化学习学习一个与控制相关的参考表征，随后通过一个离线的后验表征对齐阶段，将强增强输入映射回该参考表征。在涵盖DMControl和Robosuite的RL-ViGen基准上的实验表明，与以往的耦合方法相比，STAR在视觉分布偏移下实现了更强的泛化能力，同时更好地保留了原始环境中的性能。

---

## 394. Hierarchy-Guided Query Learning with Localization-Aware Selection for Open-Vocabulary Object Detection

**arXiv ID:** 2612.23887 | [PDF](https://arxiv.org/pdf/2612.23887v1)

**作者:** Jingzhou Chen `[一作]` (Nanjing University of Science and Technology), Liang Xiao `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Vision Language Model` `Image` `Multimodality`

本文针对融合类别层级结构的开放词汇目标检测（OVD）系统中的两个局限展开研究：其一，物体查询（object query）未被显式地告知某一类别与其父类别之间的关系，导致从基类别学到的父类知识无法迁移到新的子类类别；其二，现有的边界框质量改进方案将所有未标注区域都视为背景，从而抑制了新物体的检测。为解决这些问题，作者为基于 Transformer 的 OVD 提出了层级引导的查询学习（HQL）并结合定位感知的选择策略（LAS）。HQL 在父类和子类两个层级上对物体查询进行监督，利用一个可学习的指数由父类分数调制每个子类的分数，同时将检测器分数与来自冻结视觉-语言模型的区域级分数相融合。LAS 预测一个类别无关的 IoU，仅在那些与标注物体重叠的查询上进行监督——而不将剩余区域当作背景——并将该预测与类别分数相结合，以选择编码器查询并对最终检测结果进行排序。在两个具有层级标注的数据集上的实验表明，在所比较的两阶段方法、基于 Transformer 的方法以及层级感知方法中，该方法在两个语义层级上均实现了基类别与新类别之间最佳的整体平衡。

---

## 395. Graph-Looped Transformer

**arXiv ID:** 2612.23876 | [PDF](https://arxiv.org/pdf/2612.23876v1)

**作者:** Michael K. Chen `[一作]` (UC San Diego), Akshay Vegesna `[通讯]` (Q Labs)

**关键词:** `Machine Learning` `Computational Efficiency` `Data-Centric Learning` `Neural Architecture Search` `Transformer` `Graph Neural Network` `Large Language Model` `Text` `Graph`

本文质疑了"计算最优的语言模型架构在训练数据成为约束条件时同样理想"这一假设，认为该领域正走向数据受限、计算充裕的阶段，此时不同的架构选择将更具优势。作者提出了图循环Transformer（GLT），用完全图拓扑取代解码器块的标准线性堆叠：每个块都与包括自身在内的所有其他块保持可学习的残差连接，并且同一组块与连接在多个循环中被重复使用，而非各层独有。在固定词元预算和匹配参数上限的条件下，GLT在所展示的所有模型规模上均一致地将验证损失降低约0.14至0.16纳特。值得注意的是，一个1.8亿参数的GLT取得了低于11.1亿参数顺序堆叠基线的损失，并且在所有评估规模上都优于循环深度基线。这些发现表明，为数据最优场景设计的架构可能与针对计算最优扩展优化的架构存在显著差异，作者将GLT作为激励人们进一步探索架构设计空间的一个示例。

---

## 396. Can your glasses "hear" your silently mouthed commands?

**arXiv ID:** 2612.23874 | [PDF](https://arxiv.org/pdf/2612.23874v1)

**作者:** Simeng Huang `[一作]` (Hong Kong Baptist University), Hong-Ning Dai `[通讯]` (Hong Kong Baptist University)

**关键词:** `Networking and Internet Architecture` `Classification` `Recognition` `Segmentation` `Time Series` `Sequential`

本文研究了商用智能眼镜内置的惯性测量单元（IMU）能否识别无声口型指令，其难点在于传感器距离发音器官较远，仅能接收到微弱的运动线索。作者提出了HushCast——一个受发音音系学（articulatory phonology）启发的无声指令识别系统，它将一条指令建模为一系列运动区间，采用两阶段分割来定位这些区间，并将轴加权波形与频谱表示同区间内及跨区间的运动统计特征相结合。初步分析表明，局部运动模式随词语语境而变化，且其能量分布于多个频段。在来自35名参与者的15,600条录音（涵盖英语12条指令和普通话10条指令的指令集）上的评估显示，在为每位参与者单独训练模型的条件下，HushCast在英语上取得95.2±2.4%、普通话上取得95.2±2.8%的平均Top-1准确率，设备端处理延迟约为164–188毫秒（不含数据采集时间）。这些结果表明，在所评估的条件下，商用眼镜框架所捕获的运动包含足以识别所测试无声指令的信息。

---

## 397. Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization

**arXiv ID:** 2612.23880 | [PDF](https://arxiv.org/pdf/2612.23880v1)

**作者:** Zhiyuan Gu `[一作]` (Xiaohongshu), Pan Li `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Meta Learning` `Compression` `Transformer` `Large Language Model` `Text`

本文关注文档内化（document internalization）这一挑战——即将文档编译进语言模型的权重中，使模型能够在不保留源文本或键值缓存的情况下回答关于该文档的问题——并提出了 Tacit，一种经元训练（meta-training）得到的编译器，它能在多次前向传播中以流式方式将任意长度的文档写入一个固定秩的适配器。与现有方法（要么需要测试时反向传播，其激活内存随文档长度增长；要么依赖一次性超网络，缺乏迭代式误差反馈、需要极大的训练语料，且适配器规模常随文档长度增长）不同，Tacit 使用一种闭式残差伪梯度来更新适配器，该伪梯度在较浅的层中与精确梯度对齐较差。作者发现，若将这一伪梯度朴素地代入精确梯度学习器中会降低准确率，但在相同信号下进行元训练可以调整内存坐标与步长，从而弥补大部分性能差距。在一个 2B 规模的宿主模型上，Tacit 为每篇文档存储恒定 15.3 MB 的状态，在长达 6 万 token 时编译峰值内存保持在 7.8 GiB（而标准反向传播在 4K token 时即内存耗尽），运行速度比分块检查点反向传播快两倍以上且内存占用更少。仅使用先前超网络所用语料的一小部分进行训练，Tacit 在域内、长文档和跨域基准上取得了更高的文档绑定效果，在超网络于相同数据上训练崩溃之处仍能成功，并且能跨模型家族迁移至 8B 宿主模型，在 6 万 token 时峰值内存不足超网络的三分之一。

---

## 398. NERVE: Noise-Variability-Robust EEG Foundation Model with Soft Electrode-Cortical Interactions

**arXiv ID:** 2612.23873 | [PDF](https://arxiv.org/pdf/2612.23873v1)

**作者:** Hyunwoo Seo `[一作]` (Ulsan National Institute of Science and Technology), Chiehyeon Lim `[通讯]` (Pohang University of Science and Technology)

**关键词:** `Machine Learning` `Representation Learning` `Transformer` `Auto Encoder` `Time Series` `Biomedical Data` `Benchmark`

脑电图（EEG）是脑机接口及众多临床应用的核心技术。近来，脑电基础模型因能够作为任务无关的通用表征学习器、应对不同任务与数据集之间的异质性问题而受到关注，但已有工作大多聚焦于处理格式各异的信号，往往忽视了信号采集层面的挑战，包括低信噪比、样本间的高度变异性，以及由电极布局和潜在皮层交互作用所引起的空间依赖关系——这些因素会在真实场景中削弱模型的泛化能力。为应对上述挑战，作者提出了NERVE，一种具备噪声-变异性鲁棒性的脑电基础模型，并引入软性电极-皮层交互机制。其中，噪声鲁棒神经分词器通过对噪声增强输入进行时频重建训练，学习出既对噪声具有鲁棒性、又携带高层语义信息的离散脑电词元；随后，NERVE通过预测被掩码脑电块的神经编码进行预训练，并融入一种变异性鲁棒目标函数以促进脑电表征的均匀性；此外，作者提出了电极-皮层路由Transformer，通过潜在皮层分组来建模电极间的交互关系，从而捕捉由采集过程引起的电极-皮层空间依赖。作者报告称，与现有脑电基础模型相比，NERVE在多种脑机接口任务上取得了具有竞争力的性能，提升了对噪声和变异的鲁棒性，并在真实世界的消费级脑电基准数据集上取得了可衡量的性能增益。

---

## 399. Which Evicted Tokens Should a Constant-Memory Model Keep? Heavy-Hitter Guarantees for Streaming Attention

**arXiv ID:** 2612.23871 | [PDF](https://arxiv.org/pdf/2612.23871v1)

**作者:** Zhihao Peng `[一作]` (Shandong University of Technology), Minghao Xu `[通讯]` (Chongqing Jiaotong University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Sequential`

本文探讨了一个问题：对于恒定内存的流式语言模型，应当保留哪些被驱逐的 token。已有研究表明，注意力汇聚点（attention sink）加近期窗口机制可实现恒定内存运行，但离开窗口的 token 会被遗忘，而现有的针对被驱逐键值状态的小内存策略往往将相互冲突的事实平均化，且无法保证哪些事实得以留存。本文提出的方法名为 Tally，它将被驱逐的每个 token 视为其所对应键（key）所标识事实的一次加权到达，并在前向衰减机制下将内存维护为加权的 Misra-Gries 摘要，从而保证：任何衰减后权重超过总量 1/(M+1) 份额的事实都会被 M 个槽位保留，每个槽位存储其对应事实的最新真实键值对，因此更新会替换旧值、读取会刷新所使用的事实，且不同流段的内存可在保持同样保证的前提下合并。在使用 Llama-3.1-8B-Instruct 的 128K token 流上，Tally 在 LongMemEval 上比 SnapKV 高出 7.5 个百分点，在更新事实任务上高出 19.3 个百分点，代价是吞吐量降低 3%；在受控流上，每个事实都被保留至少其保证的时长。

---

## 400. Pinvice: Automated Safety Verification for Persistent Memory

**arXiv ID:** 2612.23928 | [PDF](https://arxiv.org/pdf/2612.23928v1)

**作者:** Zhilei Han `[一作]` (Tsinghua University), Fei He `[通讯]` (Tsinghua University)

**关键词:** `Programming Languages` `Safty and Privacy` `Benchmark`

持久性内存（PMEM）为数据库和模型训练等工作负载提供数据持久化能力，但由于缓存机制导致的弱回写顺序，使得开发者在推理和确保系统突发故障后持久性内存状态的一致性方面极易出错。尽管已有少量检查器依赖于对不变式的手动标注，但针对PMEM程序的自动化验证仍在很大程度上未被探索。本文提出了首个用于自动合成不变式并验证运行在PMEM上的多线程程序安全性的方法。该方法引入了一个高效的操作模型来推理崩溃后的持久性内存状态，在此基础上构建了依赖-保证（rely-guarantee）风格的证明系统，并为目标不变式和期望的安全性质生成优化的验证条件。不变式的生成遵循反例引导的归纳合成（CEGIS）框架，采用基于决策树学习器的黑盒方法，利用反例迭代地精炼候选模型。该算法已在名为Pinvice的原型工具中实现，在从文献中收集的基准测试上的实验表明，Pinvice能够高效地为PMEM程序证明多种多样的性质。

---

## 401. Warnan: Large-Scale Nepali Language Adaptation through Continual Pretraining and Instruction Tuning

**arXiv ID:** 2612.23864 | [PDF](https://arxiv.org/pdf/2612.23864v1)

**作者:** Sagar Giri `[一作]`, Binod Bhattarai `[通讯]` (University of Aberdeen)

**关键词:** `Computation and Language` `Domain Adaptation` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

尽管大型语言模型具备多语言能力，其在尼泊尔语等低资源语言上的表现仍然欠佳，这促使研究者探索面向低资源语言适配的大规模参数高效持续预训练（CPT）。作者推出了Warnan，这是一个包含120亿和310亿参数规模的尼泊尔语适配大模型系列：他们通过对比分词器分析选定Gemma 4作为基座模型家族，在经过去重处理的121.4亿尼泊尔语词元语料上执行基于LoRA的持续预训练，随后在涵盖问答、摘要生成和英译尼泊尔语的12万条样本上进行有监督指令微调。在两种模型规模下，持续预训练均使留出尼泊尔语测试集上的比特字节数（bits-per-byte）降低约31%，尼泊尔语Global-MMLU准确率提升2.3个百分点，NeCCo准确率提升2.5至3.5个百分点，同时英语MMLU准确率的下降不足一个百分点；两个指令微调后的模型在全部三项任务上的chrF++和基于大模型的评估得分均优于其官方Gemma 4版本。受控消融实验确立了持续预训练对下游性能的贡献，并刻画了LoRA秩的影响；一项由20位尼泊尔语母语者参与的人类偏好研究支持了上述发现，在30个问题的600次评判中，Warnan-Large有418次更受偏好。FP8和INT4量化最多可将检查点体积缩小3.3倍，且下游性能仅有有限下降，表明大规模参数高效持续预训练能够在提升低资源语言能力的同时，较大程度地保留已有的英语知识。

---

## 402. Searching Places in Historical Photo Archives by Fusing Complementary Visual Features

**arXiv ID:** 2612.23898 | [PDF](https://arxiv.org/pdf/2612.23898v1)

**作者:** Ratan Sebastian `[一作]` (Leibniz Information Centre for Science and Technology), Ralph Ewerth `[通讯]` (Marburg University)

**关键词:** `Information Retrieval` `Retrieval` `Domain Adaptation` `Knowledge Distillation` `Representation Learning` `Convolutional Neural Network` `Image` `Benchmark`

本文研究了在历史照片档案中查找同一建筑物或地点的其他照片这一难题，该任务通常被表述为实例级图像检索问题，即使用单一模型来匹配不同视角下的同一地点。作者假设，在相关但不同的任务（如视觉地点识别、地理定位和通用图像表征）上训练的深层神经网络已经学习到了对该检索任务有益的互补特征，并据此提出了两种融合策略来整合这些模型：倒数排名融合与知识蒸馏，同时还提出了一种利用合成老化图像进行领域自适应的微调方法。在四个历史照片档案数据集上的实验结果表明，标准实例检索模型在历史数据集上的表现明显逊于当代基准数据集，其在历史照片集上的平均精度均值（mAP）低于0.70，而在rOxford5k和rParis6k上的mAP为0.85至0.92。互补模型的倒数排名融合取得了最佳效果，在全部四个历史基准数据集上相比最强单一模型提升了1.6至2.7个mAP点，其中两个数据集上的提升具有统计显著性。这些发现为不同模型类型能够在历史照片档案的实例级地点检索中捕获互补信息提供了初步证据。

---

## 403. Cosmos-Latent-Policy: Video Foundation Model is Action Policy Learner in Latent Space

**arXiv ID:** 2612.23913 | [PDF](https://arxiv.org/pdf/2612.23913v1)

**作者:** Ziyu Shan `[一作]`, Ziwei Wang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Diffusion model` `World Model` `Video` `Text` `Multimodality` `Benchmark`

将未来视频预测与机器人控制相耦合的世界-动作模型（WAMs）由于需要迭代式地合成未来视频，存在训练成本高、推理速度慢的问题。作者观察到，为视频世界模型的生成器提供条件的潜在状态本身已经编码了从提示中所需的运动先验，因此策略可以直接利用这些状态而无需生成视频。他们提出了 Cosmos-Latent-Policy，这是一个两阶段框架：其中约 100 万参数的可学习查询（learnable queries）充当冻结的视觉-语言推理器与 Cosmos3-Nano 视频生成器之间唯一的条件接口；该模块以生成器原生的去噪目标在精选的网络视频、第一人称视角视频和机器人视频上训练，这一轻量级潜在网关在视频质量和文本遵循度上与原始模型相当。在第二阶段，一个轻量级的动作专家模块从查询状态中读取任务语义、从视觉状态中读取空间细节，且无需关注文本，并仅使用动作监督在不同本体（embodiment）之间进行中间训练。在仿真基准测试中，Cosmos-Latent-Policy 在 LIBERO-Plus 上对受扰动的机器人初始状态表现出最高的鲁棒性（88.1%），在 SimplerEnv 上超越所有对比的 WAM，并在 LIBERO（99.1%）和 RoboTwin 2.0（90.8%）上与最优方法表现相当。相对于其 160 亿参数的基础 WAM，该方法使用 90 亿参数，在 SimplerEnv 成功率相当的情况下，后训练浮点运算量减少 2.7 倍、GPU 时长减少 1.9 倍，动作块（action-chunk）延迟最多降低 5 倍。在五项真实世界任务上，其平均成功率达到 81.0%，而最优基线为 54.5%。

---

## 404. HMR-GPT: Agentic Human Motion Refinement from Monocular Videos

**arXiv ID:** 2612.23863 | [PDF](https://arxiv.org/pdf/2612.23863v1)

**作者:** Jiachen Zeng `[一作]` (Nanjing University), Xiao-Xiao Long `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Optimization` `Large Language Model` `Agentic AI` `Video` `Multimodality`

单目人体网格估计生成的重建结果虽与图像对齐，却可能在世界坐标系中发生漂移，而遮挡和运动支撑面进一步增加了确定哪些运动参数需要校正的难度。为此，HMR-GPT 被提出作为一种多模态智能体，它通过将视频证据与重建运动进行比对来优化现有估计器的预测结果，识别出受影响的关节或根参数，并为每一处不一致分别选取独立的时间区间；随后调用几何求解器，并将候选运动重新回放至视频中进行验证，同时保留可靠的部分。在 EMDB-2 和 RICH 数据集上，结合真实与估计的相机内参，使用 TRAM、GVHMR 和 GravHMR 进行评估的结果表明，HMR-GPT 平均分别将世界坐标系下的关节误差、根轨迹误差和抖动降低了 26.8%、32.1% 和 67.0%。此外，它还在 3DPW-PC 和 3DPW-OC 基准上提升了局部姿态精度，并在 EMDB-2 和 RICH 的遮挡子集上降低了根轨迹误差与抖动。

---

## 405. jina-decision-v1: Efficient Decisions from a Token the Language Model Never Generates

**arXiv ID:** 2612.23866 | [PDF](https://arxiv.org/pdf/2612.23866v1)

**作者:** Antonis Krasakis `[一作]` (Jina AI by Elastic), Han Xiao `[通讯]` (Jina AI by Elastic)

**关键词:** `Computation and Language` `Classification` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Mixture of Experts` `Text` `Benchmark`

本文提出了 jina-decision-v1，一个面向软件控制流中封闭式决策（如工单路由或智能体工具调用授权）的系统，它接收文本状态和一个或多个封闭式问题，并返回给定候选选项上的概率分布。该模型并未采用生成答案 token 的方式，而是对 Gemma 4 26B-A4B（一种混合专家架构，总参数量为 25.2B，每 token 激活 3.8B）进行改造：引入一个专用于答案标记的独立嵌入表，以及一个仅含 267 行的紧凑打分头，直接读取最终提示状态，从而完全避免了答案 token 的自回归生成。训练过程采用三次低秩微调，使用嵌套的参数目标，在通用决策任务与安全决策任务的混合数据上进行，随后对各次微调得到的权重取平均。作者还构建了一个安全基准，包含 14 项任务，涵盖智能体护栏、策略与拒答、安全推理与分诊，数据取自 30 个开放许可的源代码仓库。在该安全基准上，jina-decision-v1 得分为 82.3，比最佳外部系统高出 7.9 分；在公开的文本 Decision Index 0.3 上取得 69.81，为所比较系统中的最高分。模型权重以 CC BY-NC 4.0 许可发布。

---

## 406. MDTBench: Benchmarking Large Vision-Language Models for Multidisciplinary Team Decision-Making Capabilities

**arXiv ID:** 2612.23860 | [PDF](https://arxiv.org/pdf/2612.23860v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Classification` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

本文提出了MDTBench，一个多模态基准，用于评估大型视觉-语言模型（LVLMs）在支持多学科团队（MDT）决策方面的能力——在这一过程中，各专业专家协作为复杂病情的患者制定诊疗方案。该基准评估三种能力：专家选择、角色专属贡献以及MDT决策的记录。为构建该基准，作者使用GPT-5从5,275篇开放获取的病例报告中，基于文本和图像重建MDT讨论记录，最终生成的记录涵盖245个专业角色和92,489个讨论轮次；八名临床医师独立地对随机选取的20份记录进行了评估，考察其与原始病例报告的一致性、角色归属、时间与因果一致性以及讨论风格。在702个病例上评估专家选择与记录能力、在214个病例上评估角色专属贡献后，对11个LVLMs的评测揭示出若干一致的不足：模型经常遗漏重建团队中列出的专家角色，其发言未能始终体现所分配的角色定位，且记录中常常遗漏随访安排和应急预案。这些发现共同表明，当前LVLMs在识别相关专业知识、对讨论作出有意义的贡献以及保存临床决策等方面存在明显差距，提示在此类模型能够可靠支持MDT工作流程之前，仍需进一步发展完善。

---

## 407. SRAM Bitcell-Peripheral Co-Optimization Under Array-Level Yield Constraints

**arXiv ID:** 2612.23925 | [PDF](https://arxiv.org/pdf/2612.23925v1)

**作者:** Yikai Wang `[一作]` (Institute of Microelectronics of Chinese Academy of Sciences), Wei W. Xing `[通讯]` (University of Sheffield)

**关键词:** `Hardware Architecture` `Optimization`

传统上，SRAM外围电路的尺寸设计仅通过单个存储单元分析或最坏工艺角分析来完成，从未在真实的阵列级良率约束下与位单元进行联合寻优。造成这一空白的原因有两个，且均随位单元数量的增加而加剧：一是电路规模庞大，使每次SPICE调用都极为缓慢；二是工艺偏差参数的数量众多，对于一个中等规模的宏单元即可达到数万个，远超代理良率模型作为输入所能承受的范围。为解决这一问题，作者提出了一种基于物理原理推导的等效电路降阶方法，其经全阵列仿真验证，延迟误差不超过0.28%，平均功耗误差不超过1.27%；该方法在晶体管级仅保留被访问的读/写通路，即由一行、一列及外围电路构成的部分。这将电路规模从O(行×列)降至O(行+列)，并相应降低了工艺偏差的维度，从而首次实现了离线训练良率估计器、在线查询该估计器的流程，使得在90%良率约束下对位单元、外围电路和阵列架构进行联合寻优成为可能。在八种优化算法中，性能最优的方案在满足良率目标的同时，将读取延迟降低了47.8%，面积减少了26.8%，表明传统外围电路设计中存在可回收的设计裕量。

---

## 408. Multi-Source Adaptive Fusion for Improving the Explainability of Object Detection Models: A Multi-Criteria Framework for YOLOv8

**arXiv ID:** 2612.23862 | [PDF](https://arxiv.org/pdf/2612.23862v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Explainability and Interpretability` `Convolutional Neural Network` `Image`

针对目标检测模型的后验解释方法难以在多目标场景中同时实现良好的空间定位、有效的背景抑制和因果忠实性。本工作提出了一种面向实例的可解释性框架，用于YOLOv8，该框架适配了七种面向分类的解释方法，并整合了五种检测专用解释器，涵盖基于梯度、基于激活、基于扰动以及基于相关性传播等范式。文中引入了两种改进方法：改进的FullGrad-CAM++，其采用加权多目标检测函数；以及改进的局部概念相关性传播（L-CRP），其应用了由CRP引导的非负后处理滤波器。随后提出了一种逐像素的自适应软门控机制，在幂次归一化之后融合改进的FullGrad-CAM++、改进的L-CRP与检测形态碎片化扰动金字塔（DMFPP），并与六种基线融合策略进行了比较。在微软COCO 2017数据集中100张含多个人类目标类别的图像上，使用YOLOv8s进行的实验评估了八项指标，涵盖定位、因果忠实性以及检测专用行为，分别在逐图像和逐目标两个层面进行，并辅以定性分析和运行时间分析。改进的FullGrad-CAM++将逐图像EBPG从0.9331提升至0.9836，将Insertion从0.6046提升至0.6321，同时将逐目标Deletion从0.1163降低至0.0922。改进的L-CRP在全部八项指标上均优于标准L-CRP，将逐图像PG从0.9683提升至0.9970，将EBPG从0.7475提升至0.8136，同时将Confidence Drop从0.1383降低至0.1169。在采用幂次归一化的条件下，自适应软门控在所有被评估的融合策略中取得了最低的逐目标指标间方差（0.0363）和最低的逐图像d-Min-Subset（0.1372），表明其在定位与因果忠实性之间实现了更为均衡的权衡，不过作者指出，仍需在更多类别、数据集和检测器架构上进行评估，以验证其泛化能力。

---

## 409. SpeCo: Unifying Draft Model Training for Speculative Decoding

**arXiv ID:** 2612.23918 | [PDF](https://arxiv.org/pdf/2612.23918v1)

**作者:** Peixiang Tan `[一作]` (China Merchants Bank), Meiqing Zhang `[通讯]` (China Merchants Bank)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文关注的挑战在于：大语言模型推理中的投机解码以及强化学习等 rollout 密集型工作流，在发布新的目标模型时都需要单独训练 drafter（草稿模型），而固定的 drafter 在强化学习过程中会被策略更新迅速削弱。作者提出 SpeCo，一个统一框架，既支持独立预训练，也支持在迭代更新的强化学习策略旁进行在线协同训练。对于独立训练，SpeCo 通过异步执行与基于参考的传递机制，将目标模型特征生成与 drafter 优化解耦；对于在线协同训练，它复用 rollout 响应并在已有的旧策略计算过程中捕获目标模型特征，从而消除冗余的前向传播。接受率引导的控制与协同的权重发布机制，在同步与异步强化学习场景下都将适配开销降至最低；一种称为 Bubble Time 的机制则将 drafter 更新与 rollout 的空闲窗口重叠。基于 Qwen3-8B 的实验表明，SpeCo 在 GPU 上实现 2.80 倍、在 NPU 上实现 2.68 倍的 rollout 加速，端到端训练步加速在 GPU 上为 1.50 倍、在 NPU 上为 1.58 倍，且已计入全部在线适配开销。在独立训练场景下，SpeCo 在两种硬件平台和五个数据集上与主流方法的接受长度相当，同时训练步延迟略低，数据等待开销也更低。

---

## 410. IG-FM: Imputation-Guided Flow Matching for Multivariate Time-Series Generation

**arXiv ID:** 2612.23917 | [PDF](https://arxiv.org/pdf/2612.23917v1)

**作者:** Ling Cheng `[一作]` (Imperial College London), Anil Anthony Bharath `[通讯]` (Imperial College London)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Representation Learning` `Flow-based Model` `Time Series` `Benchmark`

本文研究了高保真多变量时间序列生成这一难题，该任务要求同时保留各通道的边缘分布、时间动态、通道间依赖关系以及潜在因子结构。作者提出了IG-FM，一种生成式流匹配框架，其核心在于将插补（缺失值填补）作为辅助训练任务：在每个流匹配步骤中，一个共享的流速度预测器同时以无条件生成损失和掩码条件速度损失进行训练，其中辅助分支随机掩码跨变量、跨时间的观测单元，以剩余单元为条件，并对被隐藏的目标预测干净数据速度，同时由无条件分支产生的分离梯度（detached）干净样本估计充当软先验。该框架还引入了瓶颈去相关和互相关图正则化，以促使潜在因子非冗余且具备相关性感知能力。在四个公开多变量时间序列基准上的实验表明，IG-FM在16项主要对比中取得14项最优结果，相比最强基线平均降低45.4%的Context-FID，在全部四个数据集上取得最佳预测得分，并在其中三个数据集上取得最佳相关性得分。长时程实验、消融实验以及在特征层面和总体层面的分析均表明，性能提升主要源于插补引导的协同任务，并可推广至时间、边缘分布及通道间依赖关系统计量。

---

## 411. A mathematical framework to evaluate Artificial Intelligence in science

**arXiv ID:** 2612.23914 | [PDF](https://arxiv.org/pdf/2612.23914v1)

**作者:** Gennaro Auricchio `[一作]` (University of Padua), Giuseppe Toscani `[通讯]` (University of Pavia)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Explainability and Interpretability` `Biomedical Data`

预测精度是评估科学应用中人工智能模型的标准准则，但在观测数据上的准确预测并不必然意味着与 underlying 现象的科学属性相一致。本文提出了一个数学框架，用于评估预测概率律如何响应具有科学依据的输入变换，该方法将概率测度之间的差异与关于变换的先验信息相结合——这些变换被认为会保持或改变 underlying 现象。作者研究了这些差异的性质，并建立了相应条件：在何种条件下，预测分布中可观测的变化能够给出其相对于 underlying 条件律偏差的界。该框架首先应用于高尔顿板模型（其概率律具有闭式表达），随后应用于一个关于药物与蛋白质相互作用的生物学问题，其中利用药物结合所涉及的蛋白质区域的结构信息来定义敏感变换与不变变换，并据此评估三种预测器。结果揭示出 conventional 预测判别能力度量所无法捕捉的结构性敏感性差异：具体而言，在一个为缓解与目标相关的统计偏倚而训练的模型中，可以观察到预期的敏感性排序，而在预测判别能力最高的模型中却观察不到这一排序。这些发现确立了分布审计作为一种补充性方法，用于评估数据驱动预测器在结构信息引导的变换下的行为表现。

---

## 412. Let the Signal Set the Pace: Workload-Agnostic Adaptive Sampling

**arXiv ID:** 2612.23904 | [PDF](https://arxiv.org/pdf/2612.23904v1)

**作者:** Matteo Franzil `[一作]` (University of Trento), Domenico Siracusa `[通讯]` (University of Trento)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Anomaly Detection` `Computational Efficiency` `Optimization` `Time Series`

对被监控信号进行周期性采样无法有效应对在稳定期与突发期之间交替变化的指标，可能导致短暂的异常偏移和极大值恰好落在两次采样之间而被完全遗漏；而现有的自适应采样方法往往需要假设特定的信号结构，或依赖工作负载相关的先验信息、预测模型。为消除这种依赖，作者提出了 SigPace——一种自适应采样算法，它仅利用已经采样得到的观测值，将观测集中分布在信号发生变化的位置附近，无需离线引导（bootstrapping）或针对特定工作负载的调参。SigPace 采用一个在运行时更新的轻量级统计跟踪器：随着新样本的到来，一个紧迫度控制器会动态调整采样间隔，在检测到变化后缩短间隔，在平稳期则延长间隔。作者使用云工作负载轨迹、Java 内存分配监控、I/O 监控以及 Kubernetes 自动扩缩容场景，将该设计与周期性采样及受文献启发的自适应基线方法进行了对比评估。在 CloudPerfTrace 轨迹上，所有被测的自适应配置中，没有任何一种能够在采样量少于 SigPace 默认配置的同时保留更多峰值；而在采样数量相同的条件下，SigPace 采集到的峰值数量最多可达周期性采样的三倍。

---

## 413. Channel-wise Latent Space Decorrelation for 3D Brain MRI Generation

**arXiv ID:** 2612.23881 | [PDF](https://arxiv.org/pdf/2612.23881v1)

**作者:** Wonyoung Jang `[一作]` (Seoul National University), Joonseok Lee `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Representation Learning` `Auto Encoder` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

潜在生成模型在高保真三维脑部MRI生成方面展现出潜力，但受试者之间较高的解剖相似性可能导致编码器对其所分配的潜在容量利用不足，产生冗余的潜在表示，从而阻碍后续的生成训练。为解决这一问题，本文提出了DeCo-VAE（去相关变分自编码器），通过一种通道级去相关方法提升潜在空间的利用效率，该方法采用了两种新颖的正则化损失：尺度不变去相关损失和方差锚定去相关损失，二者均旨在促使编码器将信息更均匀地分布到各个潜在通道上。作者的分析表明，所提方法显著降低了通道冗余并提升了潜在空间的利用率。实验结果表明，该方法在重建保真度和最终三维脑部MRI生成质量方面均取得了一致的提升，优于当前最先进的MAISI基线方法。

---

## 414. SmallVoro: Allocating Angular Detail in Power Foam

**arXiv ID:** 2612.23892 | [PDF](https://arxiv.org/pdf/2612.23892v1)

**作者:** Tianyu Xiong `[一作]` `[通讯]` (Northwestern Polytechnical University), Tianyu Xiong (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Optimization`

Power Foam 模型用表面单元表示场景，其方向性颜色存储在八个细节点上；但即便相邻点观测到的颜色几乎恒定，固定宽度的字典表示仍要为每个波瓣存储方向索引和颜色索引。SmallVoro 通过按单元一次性分配角分辨率来解决这一问题——分配依据是削减其支撑集所带来的可见误差：每个点围绕一个共享的父颜色维护自身的响应，单波瓣的点无需方向索引，并由一个瓦片光栅化器读取打包后的标签、计算各点颜色并在表面命中处进行混合。在 11 个训练好的 Power Foam 场景上，独立模型的文件体积比原始检查点小 20.05–21.94 倍，而留出集 PSNR 的平均代价仅为 0.31 dB。在固定几何且统一采用 5% 文件大小上限的条件下，SmallVoro 比八波瓣乘积量化高出 3.33 dB，比均匀两波瓣量化器高出 0.66 dB；当把每个 SmallVoro 文件限制在与其两波瓣对应模型实际字节数相同的范围内时，仍平均高出 0.32 dB。活跃张量与常驻进程内存的中位节省分别为 10.0% 和 1.6%。在另一组对比中，四个场景下八波瓣量化在验证视角和测试视角上与 SmallVoro 的差距在 0.1 dB 以内，但其代价是活跃模型内存为 1.65–2.00 倍、常驻进程内存为 1.09–1.19 倍。在所有场景上，渲染吞吐量的中位数达到原始 Power Foam 查看器的 93%。

---

## 415. Factorized Fast Memories for Linearizing Vision Transformers

**arXiv ID:** 2612.23861 | [PDF](https://arxiv.org/pdf/2612.23861v1)

**作者:** Yuxin Mao `[一作]` (Peking University), Yonghong Tian `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Mixture of Experts` `Image`

本工作研究了将预训练视觉Transformer线性化为测试时训练（TTT）层所面临的挑战，其核心问题在于：单一快速记忆会将所有图像块（patch）的关联信息叠加在一起，导致来自不同区域的查询检索到相似的响应；而朴素地重复复制完整的快速学习器又会冗余地重复执行特征自适应。作者提出了因子化快速记忆（Factorized Fast Memories, FFM），将快速学习器分解为一个在每个注意力头内共享的图像自适应特征图，以及多个记忆库专属的关联状态，从而使每个新增的记忆库仅引入一个关联矩阵，并复用只需计算一次的查询特征。学习得到的写入分配机制将图像块分配到各个记忆库，并将每个记忆库的键汇总为一个依赖于图像的地址，从而实现基于内容的混合读取；同一分配机制还定义了一个库级关系蒸馏目标，将教师注意力聚合为查询到记忆库的目标。在记忆库数量和特征维度固定的情况下，记忆计算量关于词元数保持线性。在将预训练Transformer线性化的应用中，FFM在DeiT-Tiny/Small/Base上分别取得72.19%、79.41%和81.32%的top-1准确率，将DiT-XL/2的FID从3.21降至2.40，并在GenEval基准上达到0.74。

---

## 416. ReasAtlas: Shared Expositions as a Representation for Mathematical Knowledge

**arXiv ID:** 2612.23854 | [PDF](https://arxiv.org/pdf/2612.23854v1)

**作者:** Chenyi Li `[一作]` (Peking University), Zaiwen Wen `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Knowledge Distillation` `Contrastive Learning` `Text`

数学知识是通过围绕相关数学对象来组织定义、定理与算法的论述性结构（exposition）而得以发展的，这种结构将单个陈述置于更广泛的语境之中。本文提出了 ReasAtlas，一个在共享的层级化论述结构中组织来自异质来源的数学知识的系统；在该结构中，每个陈述都可以整合来自不同来源的表述形式，同时在结构修订的全过程中保留各来源特有的内容与出处信息。该层级结构为每个陈述提供了一个主要的组织语境，而各类关系与跨主题链接则用于刻画超出主层级之外的数学关联；为构建这一表示，ReasAtlas 对齐各来源的局部论述结构，检索共享组织中的相关区域，并利用来源语境来安置新的陈述并修订结构。作者还提出了信息校准的间隔交叉熵（IC-MCE），它利用层级结构中的共享祖先关系来强化训练过程中的比较，而训练得到的编码器在推理阶段仅依赖陈述文本即可运行。评估部分考察了共享论述结构能否同时支持数学知识的定位与检索表示的学习，并对所得主题组织的数学连贯性进行了评估。ReasAtlas 已公开发布于 https://atlas.reaslab.io。

---

## 417. Hinge: Learning Efficient Long-Horizon Software Agents from Compaction Boundaries

**arXiv ID:** 2612.23859 | [PDF](https://arxiv.org/pdf/2612.23859v1)

**作者:** Chenghao Sun `[一作]` (Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences), Yu Ding `[通讯]` (Alibaba Token Hub, Alibaba Group)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

长时程软件工程智能体必须依赖上下文压缩才能在有界的上下文窗口之外持续运行，但稀疏的终端奖励会将压缩前的历史与后续决策混为一谈，从而难以对结果与效率进行信用归因。现有的基于评论家（critic）的方法和轨迹级方法，要么间接地估计长程信用，要么在具有不同影响的决策之间分配相同的粗粒度信号。Hinge 将压缩边界视为天然的对比点来解决这一问题：通过从共享的压缩前历史中采样不同的后续延续路径，该方法能够区分可归因于累积历史的信用与可归因于后续决策的信用，并将效率反馈定位到被比较的具体行为上。在使用 Qwen3.5-9B、64k 工作上下文的设置下，Hinge 在 SWE-rebench、SWE-bench Verified 和 SWE-bench Multilingual 上分别取得了 37.66%、52.40% 和 36.80% 的成功率，在这三个基准上均优于 CompactionRL（PPO）和 GRPO。此外，在 Hinge 与 GRPO 共同解决的任务上，Hinge 减少了 30.7%–39.1% 的环境交互动作和 7.6%–21.7% 的生成词元，表明其在原始成功率提升之外还带来了效率改善。

---

## 418. ReliMVTON: Multi-View Virtual Try-On via Target-Conditioned View Reliability

**arXiv ID:** 2612.23853 | [PDF](https://arxiv.org/pdf/2612.23853v1)

**作者:** Quyen Nguyen Duc `[一作]` (Korea Advanced Institute of Science and Technology), Daeyoung Kim `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Image`

近期基于扩散模型的虚拟试穿方法通常需要受限的服装输入，例如单张正面图像或最多一组预设的正面-背面图像对，这限制了它们在真实多视角场景中的适用性——在这些场景中，服装视角可能是无序的、不完整的、数量可变的，且与目标姿态的相关程度参差不齐。本文研究更具通用性的多视角虚拟试穿设定，即模型需从数量可变的可用服装视角集合中合成试穿图像，并将核心挑战归纳为视角可靠性问题——判定哪些视角的哪些区域应当引导生成。所提出的ReliMVTON框架为每个服装视角预测以目标为条件的可靠性热力图，并利用弱对应关系线索对其进行正则化；这些可靠性图随后在去噪网络中同时引导全局语义融合与空间多视角注意力，从而在利用互补服装证据的同时抑制与目标无关的视角特征。在DeepFashion数据集上，ReliMVTON将成对与非成对FID分别从6.65和8.79降至4.76和7.70，相比最强的多视角基线方法有明显提升；该模型在VITON-HD和DressCode上也取得了优异结果，表明视角可靠性建模能够改善多视角合成效果，同时在单视角试穿任务中仍保持竞争力。

---

## 419. EPIC: Epitope-Paratope Interleaved Contact Learning for Antibody-Antigen Interface Prediction

**arXiv ID:** 2612.23929 | [PDF](https://arxiv.org/pdf/2612.23929v1)

**作者:** Yijingxiu Lu `[一作]` (Clickmab Biotechnology), Tianyuan Wang `[通讯]` (Clickmab Biotechnology)

**关键词:** `Computational Engineering, Finance, and Science` `Drug Discovery` `Protein Structure Prediction` `Representation Learning` `Transformer` `Large Language Model` `Biomedical Data` `Sequential`

仅从序列预测抗体-抗原界面十分困难，原因在于残基-残基接触信息稀疏、界面具有配对特异性，且残基对接触与残基级结合位点之间需要保持一致。为应对这些挑战，作者提出了EPIC——一个几何感知的多任务框架，它通过将预训练蛋白质语言模型的表征与从预测单体结构中获得的序列衍生几何信息相结合，从序列输入联合预测抗体-抗原接触、互补位（paratope）和表位（epitope），从而在推理阶段无需实验测定的结构。EPIC的核心是一个几何感知的交错交互模块，它将稠密的序列自注意力与基于局部距离、方向和相对取向特征的几何感知自注意力相结合，并采用接触门控交叉注意力来实现以特定抗体-抗原对为条件的信息交换；一个低秩配对解码器用于建模残基对相互作用，成对接触监督与抗体侧和抗原侧的边缘监督共同约束共享的界面表征，并由任务特定的读出模块生成接触、互补位和表位预测。在SAbDab2上的评估以及在AsEP上针对分布外泛化能力的额外评估表明，EPIC取得了最佳的接触AUROC和召回率，在互补位AUROC上与专用的仅序列预测方法相当，并在表位排序上略逊于使用实验结构的方法。这些结果表明，将预训练序列表征与预测的几何先验相交错，能够构建一个统一的框架，从抗体-抗原序列中联合预测表位、互补位和残基-残基接触。

---

## 420. Facet: Query-Anchored Tangent Summaries of Skipped Chunks for Long-Context Attention

**arXiv ID:** 2612.23927 | [PDF](https://arxiv.org/pdf/2612.23927v1)

**作者:** Yuchen Wang `[一作]` (Wuhan University of Technology), Ming Zhang `[通讯]` (Wuhan University of Technology)

**关键词:** `Computation and Language` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

混合稀疏注意力方法通过摘要来保持对被跳过块（chunk）的可见性，但现有摘要基于关键统计量构建，其对应的是块的对数配分函数在零查询点附近的泰勒展开，而实际关注该块的查询可能距离零点很远。Facet 将每个块的对数配分函数在使用该块的查询附近的一个锚点查询处展开：每个查询块保留一行精确注意力计算，为每个块提供锚点的对数质量（log-mass）、倾斜均值键与值，以及沿该块主查询方向的曲率，块内所有查询均可通过二阶展开近似得到。凸性性质在不增加额外开销的情况下给出误差上下界——切平面从下方界定对数质量，曲率界从上方界定对数质量，且区间宽度随到最近锚点距离的平方而收缩，同时二阶余项界定了值的误差。这些误差界提供了逐行的输出误差界，可用于判定哪些块需要精确计算。在 Llama-3.1-8B-Instruct 上，Facet 将零查询摘要的对数质量误差从 0.091 降至 0.014，在计算开销相同的情况下于 RULER-64K 上取得 1.0 分的提升，并与稠密注意力的差距保持在 0.2 分以内，同时实现 2.15 倍的预填充加速，且每一行的输出误差均被控制在 0.20 以内。

---

## 421. Accessible Slide Presentation via Intelligent Real-time Editing: Insights from a Wizard-of-Oz Study

**arXiv ID:** 2612.23923 | [PDF](https://arxiv.org/pdf/2612.23923v1)

**作者:** Azizul Haque `[一作]` (Stevens Institute of Technology), Jonggi Hong `[通讯]` (Stevens Institute of Technology)

**关键词:** `Human-Computer Interaction` `Video` `Audio` `Multimodality`

现场演示常因对幻灯片内容的口头描述不足，给盲人和低视力（BLV）观众带来无障碍方面的困难。本文提出在现场演示流中引入一段短暂的时间缓冲，以便去除冗余语音（如填充词、重复表述和旁逸的插话），并在由此产生的空隙中插入简洁的幻灯片描述。为考察该方法的有效性，作者开展了一项受"绿野仙踪法"启发的研究，使用预录视频模拟实时编辑，其中经过编辑的演示视频包含幻灯片编号、标题和图像描述。四位盲人参与者分别观看了编辑版与未编辑版，并在任务后的访谈中分享了体验；参与者报告称，在编辑条件下过渡更为清晰、对幻灯片内容的理解更好，也更能于头脑中形成幻灯片版式的视觉表象。本文还分析了可删除语音的类型，并概述了构建该系统完全自动化实时版本所面临的关键设计与技术挑战。研究结果凸显了近实时编辑作为一种轻量级策略提升现场口语内容无障碍性的潜力，但由于该研究依赖预录内容，其提供的洞见面向未来的实时应用，而非展示一个已完整实现的现场系统。

---

## 422. Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models

**arXiv ID:** 2612.23920 | [PDF](https://arxiv.org/pdf/2612.23920v1)

**作者:** Yihao Liang `[一作]` (Princeton University), Niraj K. Jha `[通讯]` (Princeton University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Retrieval` `Recurrent Neural Network` `Transformer` `Large Language Model` `Text` `Sequential`

本文研究了混合语言模型（交替堆叠循环层与注意力层，同时维护固定大小的循环状态和键值（KV）缓存）究竟如何实现精确检索，揭示出一条"计算—提交—检索"的路径。作者发现，在查询阶段替换最终的循环状态并不会改变四种混合模型在精确检索任务上的任何答案，而在预填充（prefill）阶段替换循环块的贡献则会改变全部答案，这表明在查询时检查最终状态会遗漏早期循环已经写入KV缓存的内容。通过在预填充阶段替换反事实的循环块贡献，并有选择地保留修改后的KV缓存或修改后的循环状态，他们表明：仅保留修改后的KV缓存可保留答案间隔（answer margin）预填充偏移量的70%–93%，而仅保留修改后的循环状态则不改变任何答案，这说明KV缓存是承载检索相关偏移的主要载体。该偏移主要定位于证据词元处，集中在少数深层注意力KV头的值向量中；在存在竞争性事实的情况下，实体标签绑定位于Mamba-2模型中每个名称处或其后一个词元处，并在读取时被解析。该路径可推广至8k词元的上下文，以及SQuAD、推理、对话和人物传记等任务上的完整生成输出；作者证明，仅覆写被编辑的SQuAD名称及其后一个词元对应的KV条目，即可恢复84%–93%的编辑后答案，而只需重新计算四个词元而非约一百个。总体结论是，评估多记忆模型中某种记忆机制的作用，需要追踪它在预填充阶段写入了KV缓存的究竟是什么，而不仅仅是在查询时最终循环状态中保存了什么。

---

## 423. Online Continual AI-Generated Image Detection via Residual Expert Adaptation

**arXiv ID:** 2612.23897 | [PDF](https://arxiv.org/pdf/2612.23897v1)

**作者:** Yabin Wang `[一作]` (Harbin Institute of Technology), Athanasios V. Vasilakos `[通讯]` (Computer Science Center (National Supercomputer Center in Jinan), Qilu University of Technology (Shandong Academy of Sciences))

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Anomaly Detection` `Domain Adaptation` `Computational Efficiency` `Mixture of Experts` `Image` `Benchmark`

为应对真实部署环境中新型生成器不断涌现、各阶段边界模糊所导致的在线持续学习式AI生成图像检测难题，作者构建了大规模基准GenStream，该基准涵盖50种多样化的生成器，用以模拟这种无明确边界的在线持续学习场景，且仅提供二值标签作为监督信号。作者进一步提出RACE（残差自适应持续专家）方法，该方法通过将近期图像的伪造判别性特征与当前活跃专家的参考分布进行比对，持续追踪分布漂移；一旦检测到持续性漂移，便自动创建并训练一个轻量级残差专家，用于校正冻结的基础检测器的预测结果。在推理阶段，所存储的专家特征签名可将图像路由至相匹配的专家，而无需获知生成器的身份信息。实验表明，RACE在最终平均精度（Final AP）上较最强的持续学习基线方法最高提升6.29个点，同时仅需维持较小的回放缓冲区，并带来极小的参数开销。

---

## 424. Enhancing Slide Presentation Accessibility for Blind and Low-Vision Audiences Through Delay-Buffered Editing

**arXiv ID:** 2612.23879 | [PDF](https://arxiv.org/pdf/2612.23879v1)

**作者:** Azizul Haque `[一作]` (Stevens Institute of Technology), Jonggi Hong `[通讯]` (Stevens Institute of Technology)

**关键词:** `Human-Computer Interaction` `Audio` `Video`

幻灯片演示对盲人和低视力（BLV）群体而言在很大程度上仍难以获取，因为演示者很少描述视觉内容或宣告幻灯片切换，致使BLV参与者只能碎片化地获取材料。为解决这一问题，作者提出了一种延迟缓冲编辑方法，该方法在五秒缓冲区内运行，可裁剪录制演示中的冗余填充语，并在切换点插入简洁的幻灯片描述。一项探索性研究首先表明，裁剪填充语可创造出足够的时间空间用于插入描述，且所添加的描述提升了理解与定位能力。在此基础上，作者开发了一套用于处理录制演示视频的自动化编辑流程，并邀请12名BLV参与者进行评估。编辑后的音频显著提升了理解水平（从50.0%提升至88.9%）和幻灯片检测率（从16.7%提升至100%），同时也改善了对视觉元素的识别，不过参与者也指出了与时序和韵律相关的挑战。这些结果使延迟缓冲编辑成为提升录制幻灯片演示可访问性的一种有前景的方法，并为未来的实时部署指明了设计方向。

---

## 425. Rebase, Don't Re-Anchor: Exact Route Reuse for Long-Context Decoding without Full Rescoring

**arXiv ID:** 2612.23896 | [PDF](https://arxiv.org/pdf/2612.23896v1)

**作者:** Chenyu Hu `[一作]` (Shaoxing University), Xiaoyu Jiang `[通讯]` (Jiangsu Ocean University)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

稀疏注意力方法可以通过复用冻结的分块键（chunk keys）在解码步骤之间共享解码路径，其中被省略的分块得分相对于某个查询锚点是存在上界约束的；然而，随着查询发生漂移，这些上界会不断松弛，而标准的补救办法是在新的锚点处对所有分块重新打分。本文提出了 Rebase 方法，该方法避免了全量重新打分：它将上界绑定到一小部分参考查询上，每当某个参考查询被淘汰时，就利用三角不等式将上界重新基准化（rebase）到更新的参考查询上，从而在每一步中只对那些上界有可能在前瞻范围内触及解码路径阈值的分块进行重新打分。作者证明了重新基准化后的上界始终有效，并且对某一给定分块重新打分的频率受其得分间隔、其范数以及参考查询的总漂移量所约束。在 Llama-3.1-8B-Instruct 上处理 128K token 时，Rebase 每步仅对 2,048 个分块中的 72 个进行打分，而最优的重锚定间隔方法需要 174 个，且 Rebase 无需任何全量扫描；与全量打分相比，它实现了 9.6 倍的路由加速和 1.48 倍的解码加速，同时任务得分保持不变，并且在 256K token 时被打分的分块比例进一步下降至 2.1%。

---

## 426. Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling

**arXiv ID:** 2612.23878 | [PDF](https://arxiv.org/pdf/2612.23878v1)

**作者:** Yufan Zhou `[一作]` (Renmin University of China), Cuiping Li `[通讯]` (Renmin University of China)

**关键词:** `Machine Learning` `Knowledge Distillation` `Adversarial Attack` `Safty and Privacy` `Optimization` `Transformer` `Large Language Model` `Text`

在线策略蒸馏（on-policy distillation，OPD）对专有大型语言模型构成了日益严峻的威胁，因为学生模型能够在自身生成的轨迹上，通过逐词元的监督高效地模仿教师模型；然而现有的反蒸馏防御手段主要针对教师输出，使得OPD中这种以学生学习状态为条件的监督机制尚未得到充分探索。本文将OPD防护形式化为一个约束对抗优化问题，将教师的预测决策与暴露给学生的监督信号解耦，从而在保留前者的同时削弱后者。为在OPD的打分接口上实现这一目标，作者提出了选择性非对称监督重塑方法（Selective Asymmetric Supervision Reshaping，SASR），其包含两个关键设计：一是选择性干预，将防护聚焦于师生分歧较大的位置；二是非对称重塑，依据师生差异的方向对监督信号进行修改，并通过一个保持决策的投影进一步约束重塑后的分布，在控制监督失真的同时保留教师的决策结果。在不同师生模型容量配置以及多种OPD变体上的实验表明，SASR能够持续抑制学生模型性能，与所评估的最先进防御方法相比，准确率最多降低7.26个百分点。作者声称SASR是首个显式针对OPD中以学生状态为条件的监督的防御方法，填补了这一此前未被充分探索的防护面。

---

## 427. Initializing Kolmogorov-Arnold Networks by Weight-Space Programming

**arXiv ID:** 2612.23884 | [PDF](https://arxiv.org/pdf/2612.23884v1)

**作者:** Tomoyasu Shimada `[一作]` (NTT), Takashi Sano `[通讯]` (NTT)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Large Language Model` `Prompt Engineering`

Kolmogorov-Arnold 网络（KAN）在每条边上学习一个单变量函数，其训练结果高度依赖初始化；Rigas 等人揭示了这一点，并通过选择初始权重的尺度改进了训练，将其与良态的神经正切核联系起来，但某一尺度本身并不包含关于目标函数的信息。本文则采用权重空间编程（WSP）来初始化 KAN：让大语言模型查看目标函数的 40 个样本，在不使用工具、也不使用梯度的情况下于一次回复中写出全部 KAN 权重，随后从这些权重出发进行标准训练。在 57 个随机生成的目标复合函数、100 个训练点的探索性实验中，WSP 初始化使 KAN 在 L-BFGS 下的训练更为可靠：由模型写出的运行中有 2% 的误差高于常数预测器误差的一半，而 pykan 默认初始化为 10%，作者对 Rigas 等人方案的重实现为 13%–27%；不过，单次由模型写出的初始化的最终误差为十次随机重启最优者的 1.09 倍（95% 置信区间 [0.74, 1.61]），因此在该优化器下两种方法均未表现出明显优势。在使用 Adam（Rigas 等人所采用的优化器）时，WSP 初始化的误差为十次随机重启最优者的 0.36 倍。作者还报告称，KAN 比 MLP 更易于被大语言模型写出：在一项预注册的、参数量与结构信息量相同的对比中，训练前写出的 KAN 的误差为写出的 MLP 的 0.71 倍；而在使用 L-BFGS 训练后，WSP 初始化的 KAN 的误差为 WSP 初始化的 MLP 的 0.11 倍（这是一项探索性发现）。

---

## 428. LargeGS: Efficient Gaussian Splatting Training for Large-Scale UAV Scene Reconstruction

**arXiv ID:** 2612.23870 | [PDF](https://arxiv.org/pdf/2612.23870v1)

**作者:** Lin Chen `[一作]` (Northwestern Polytechnical University), Shuhui Bu `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Gaussian Splatting` `Image`

使用三维高斯泼溅从数千张重叠的无人机航拍照片重建大规模场景时，内存需求可能超出单块GPU的容量；虽然将外观参数和优化器状态保存在主机内存中可以缓解这一限制，但会引入频繁的数据传输和重复拷贝。作者提出了LargeGS，一种视角自适应的训练流程，利用为每个相机所选中的高斯来组织外观数据传输并确定临时渲染缓冲区的大小。其关键机制包括一种分解式的球谐梯度表示，使主机端优化器仅需每个视角的六个数值即可更新每个高斯的48个颜色系数，以及一种基于谱系（lineage）的精化算法，用于追踪高斯如何继承外观，并在每次精化事件中仅重建一次高阶外观查找表。在Mill19的两组真实无人机测量数据和MatrixCity的四种合成配置上进行评估，LargeGS的训练速度比采用相同主机卸载策略的基线快1.53至2.11倍，同时在留出视角上生成的图像质量相近。在Mill19建筑测量数据上，训练时间从59.7分钟降至28.3分钟，平均峰值GPU内存保持在4.3 GiB以下，且即使在固定分辨率下，不同相机所选高斯的数量在同一测量数据内相差九倍，表明仅凭高斯总数无法预测每个视角的通信开销。在一个更大的合成航拍场景中，LargeGS成功在一台仅用GPU训练会内存溢出的工作站上训练了包含2990万个高斯的模型，不过其主机内存占用高于该卸载基线。

---

## 429. A trainable world-model environment platform for embodied animal simulation

**arXiv ID:** 2612.23869 | [PDF](https://arxiv.org/pdf/2612.23869v1)

**作者:** Chenxi He `[一作]` `[通讯]` (University of Cambridge), Chenxi He (University of Cambridge)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Data-Centric Learning` `World Model` `Ordinary Differential Equation` `Biomedical Data` `Sequential` `Time Series` `Physics Related`

当前的动物模拟器将环境交互与感觉物理局限于模拟器专用的、预先编写的模块，这些模块无法随实证数据扩展，也无法跨模拟器或跨物理介质迁移。为解决这一问题，作者提出了一个可训练的世界模型环境平台，涵盖蠕虫、果蝇和鱼类六套模拟系统，其中各模拟器的神经环路与运动控制器保持固定不变；该平台既可作为与宿主身体积分器耦合的实时求解器阶段反馈模块运行，也可作为无求解器的动力学引擎运行。更广泛的平台训练覆盖范围使60秒留出蠕虫轨迹推演的速度误差降低了96%，而已学习的算子相对于最近邻查找将留出载荷预测误差降低了42%–94%。在与记录的蠕虫和果蝇在未见环境中的对比评估中，平台耦合的模拟将多性状平方误差降低了高达89%，其与真实动物的接近程度优于未经修改的模拟器在其原生环境中所能达到的水平。单个切向接触算子在NeuroMechFly上训练后，将离地间隙误差降低了95%，并以零样本方式迁移到flybody，使离地间隙误差降低34%。学习得到的力学与感觉模型以超过98%的准确率再现了跨介质的神经敲除对比，以99.8%的保真度捕捉到湿粒质环境中2.3倍的推进速度提升，并在MaleCNS中驱动零样本连接组绊倒反射，速度误差降低至原来的十分之一。当与136神经元BAAIWorm环路耦合时，无求解器推演相对于记录的N2蠕虫降低了平面头部轨迹的均方根误差，并将执行速度较采用远程过程调用的耦合有限元方法加速了高达21.0倍。

---

## 430. CROSS 2: Multi-Session Mapping with Change-Robust Relocalization

**arXiv ID:** 2612.23926 | [PDF](https://arxiv.org/pdf/2612.23926v1)

**作者:** Jiaming Wang `[一作]` (National University of Singapore), Harold Soh `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Pose Estimation` `Object Tracking` `Robotic Intelligence` `Autonomous Driving` `Convolutional Neural Network` `Simultaneous Localization and Mapping` `Image` `Sequential`

对光照变化、季节变化和场景布局变化具有鲁棒性的重定位，对于实现跨会话的地图复用以及从传感器失效或无纹理环境等导致的跟踪失败中快速恢复具有重要意义。作者提出了 CROSS 2，一个在 CROSS 基础上构建的多会话建图系统；CROSS 是一种拓扑记忆结构，可在 SE(3) 中维护多个位姿假设并随时间对其进行滤波。CROSS 2 使用 VGGT-X 估计相对位姿，这是一个为跨会话配准和共视性预测而微调的几何基础模型；系统从机载测量中恢复度量尺度，并在配准结果进入地图之前对其进行统计验证。该模型能够在传统特征匹配失效的场景中给出配准结果，而时序验证则剔除了感知混叠环境中大部分置信度较高的错误。在跨越 14 个月并包含夜间条件的 ROVER 数据集上，配备里程计的 CROSS 2 在 95%–96% 的试验中实现重定位，而在同一系统中使用特征匹配仅为 76%，原始 CROSS 为 53%，其他 SLAM 系统最高仅为 33%；在所有真实数据集上，返回位姿的正确率为 94%–96%。该系统每次运行还能生成单一连贯的地图，而 ORB-SLAM3 的地图近半数会出现碎片化或失败。在真实四足机器人对 1.5 公里室内外路线的建图实验中，CROSS 2 在 207 次试验中的重定位率为 96%–99.5%。

---

## 431. RuleZero: Rule-First Self-Play for Visual Reasoning

**arXiv ID:** 2612.23921 | [PDF](https://arxiv.org/pdf/2612.23921v1)

**作者:** Yuan Zhang `[一作]` (Peking University), Shanghang Zhang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Vision Language Model` `Image` `Text` `Multimodality`

现有的视觉-语言模型自博弈方法依赖外部图像集合或伪标签，这限制了生成任务的范畴，并将学习局限于集体共识，从而成为提升潜力的瓶颈。为解决这一问题，本文提出了 RuleZero——一个规则优先的自我提升框架，使视觉-语言模型无需任何预先收集的视觉数据或人工干预，即可通过经过验证的标签增强其推理能力。该框架采用三个从单一基础视觉-语言模型初始化并共同演化的角色：负责规划任务规则的提出者（Proposer）、以程序化方式渲染受规则约束的视觉任务（如网格变换，并带有代码验证的黄金标签）的合成者（Synthesizer），以及通过多模态推理求解挑战的求解者（Solver）。一个关键机制是规则优先的形式化表述，它支持"模态镜像视图"——即同一任务在文本与视觉上的信息等价编码——以及"视觉桥接奖励"，该奖励优先选择那些可通过文本描述求解但在视觉呈现下具有挑战性的样本，从而降低对模态特定捷径的依赖。三个角色均采用群体相对策略优化进行训练，其中提出者与合成者使用视觉桥接奖励，求解者使用正确性奖励。实验表明，RuleZero 在空间智能、数学和代码方面取得了显著提升，且完全未使用任何外部数据，并展现出超越其自生成视觉推理任务的泛化能力。

---

## 432. Hook First, Play Real: Balancing Personalization and Gameplay Fidelity in Game Video Advertising

**arXiv ID:** 2612.23903 | [PDF](https://arxiv.org/pdf/2612.23903v1)

**作者:** Ruoxuan Xia `[一作]` (University of Science and Technology of China), Fuli Feng `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Recommendation System` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Video` `Text` `Audio` `Multimodality`

短视频平台上的游戏视频广告在保持玩法真实性与实现个性化之间存在张力：基于规则的剪辑能够保留真实的游戏画面，但缺乏多样性；而完全生成式的方法则可能产生幻觉画面和误导性的玩法呈现。为解决这一问题，作者提出了 GameHook——一个以"钩子"（hook）为核心的多智能体框架，用于生成个性化的生成式视频钩子，并将其与真实游戏画面无缝融合，从而在不牺牲真实性的前提下产出引人入胜且契合用户兴趣的广告。该系统在群体层面建模用户偏好，并部署多个专用智能体，协同完成广告叙事规划、个性化钩子的生成与优化，以及基于真实游戏画面合成连贯的视听广告。作者还提出了一种两阶段优化策略，将用于个性化钩子规划的监督微调与由奖励模型引导的强化学习相结合，该奖励模型基于 1400 万条真实用户交互记录训练而成。真实场景下的在线 A/B 实验表明，该方法在广告互动率和游戏参与度方面均取得显著提升，验证了该框架在工业规模下的有效性。

---

## 433. Certify with Cheap Keys, Attend with Exact Ones: Shadow-Key Mass Certificates for Sparse Attention

**arXiv ID:** 2612.23910 | [PDF](https://arxiv.org/pdf/2612.23910v1)

**作者:** Junjie Luo `[一作]` (Chongqing University of Technology), Qing Yang `[通讯]` (Chongqing University of Technology)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

稀疏注意力机制可以通过约束被跳过键的注意力质量来证明每个查询所保留的注意力质量，但从大量键的摘要中推导出的现有界必须按摘要中最坏情况的分数来考虑每一个键，这实际上迫使对大多数键进行精确计算。作者提出了Penumbra方法，该方法使用影子键——每个键的4比特量化副本并存储其误差范数——为每个被跳过的键分配一个由其量化误差界定的分数区间。在语义分块构成的树上进行分支限界搜索，可以分裂节点、通过以低精度对键打分来收紧界，或选择若干分块进行精确注意力计算，从而生成确定性的逐行证书。作者证明了影子界是可靠的（可靠的），会随着比特数增加而收紧，并在整个搜索过程中保持单调性。在Llama-3.1-8B-Instruct上、阈值为0.90时，Penumbra仅需精确计算31.8%的注意力，而仅使用树界的基线为72.6%；在相同开销下，其预填充加速达2.02倍，优于DHSA的1.83倍，同时在所有基准测试上的质量均优于DHSA。在从卸载的128K词元缓存进行解码时，将影子键保留在GPU上可实现每秒9.2个词元，而ShadowKV为每秒8.1个词元，PCIe流量减少29%。

---

## 434. STAR-3D: AI-Assisted Discovery of Post-Detailed-Placement Cell Reassignment Algorithms for 3D IC

**arXiv ID:** 2612.23895 | [PDF](https://arxiv.org/pdf/2612.23895v1)

**作者:** Wenkai Li `[一作]` (Hong Kong University of Science and Technology), Zhiyao Xie `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency` `Large Language Model` `Benchmark`

在三维集成电路物理设计流程中，单元通常在精确的连线几何信息和布线寄生参数尚未获得时就被分配到不同的裸片上，而已有的研究工作并未考虑在详细布局之后对这些分配进行调整，从而无法进行后续的跨裸片修正。为解决这一问题，本文提出了STAR-3D——一个完全开源的框架，它通过在详细布局之后进行单元重新分配来扩展三维集成电路的时序优化，并采用离线AI辅助发现的方式生成可复用的搜索规则，这些规则在执行时无需调用大语言模型。该框架仅使用五个Open3DBench设计进行离线AI辅助开发，便发现了可迁移的规则，这些规则融合了驱动端与接收端协同移动、布线反馈以及关键路径覆盖，同时将移动生成与具体流程的物理实现解耦，以确保在不同设计和流程之间的可移植性。在12个Open3DBench设计和42个TaiWei实现上，与经过时序优化的基线相比，STAR-3D在最坏负时序裕量和总负时序裕量方面分别平均改善了28.64%和32.15%，以及13.30%和14.52%，而面积和功耗的平均开销均低于0.2%。

---

## 435. SIFT-VLA: Attention-Map-Free Relevance-Diversity Pruning for FlashAttention-Compatible Vision-Language-Action Inference

**arXiv ID:** 2612.23894 | [PDF](https://arxiv.org/pdf/2612.23894v1)

**作者:** Woo-Jin Wang `[一作]` (Korea University), Yong-Goo Shin `[通讯]` (Korea University)

**关键词:** `Robotics` `Computational Efficiency` `Robotic Intelligence` `Optimization` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality`

视觉-语言-动作（VLA）模型在闭环控制过程中需要反复处理稠密的视觉词元序列，因而面临显著的推理开销；尽管视觉词元剪枝可以缓解这一问题，但许多现有的任务感知方法依赖于必须在推理过程中显式物化的注意力图，从而限制了其与 FlashAttention 等高效实现的兼容性。为了解决这一矛盾，本文提出了 SIFT-VLA，一个无需训练的视觉词元剪枝框架，它直接在隐层表示上运行，无需提取注意力图。该方法通过视觉-语言隐状态相似度来度量指令相关性，并辅以子集依赖的特征多样性，以同时保留与任务相关的和互补的视觉证据，且这两个准则的相对影响会根据当前的选择状态动态调整，从而避免了人工调参的权衡。在多种 VLA 架构和仿真基准上的实验表明，SIFT-VLA 在激进的词元削减下仍能保持较强的操作性能，并优于其他剪枝方法。对 Transformer 计算、词元剪枝开销以及生成循环开销的延迟测量进一步表明，将 SIFT-VLA 与 FlashAttention 结合可带来额外的推理加速，证实了无需注意力图的剪枝能够保持与 FlashAttention 执行的兼容性。

---

## 436. Coding-theoretic characterizations of GAPN functions

**arXiv ID:** 2612.23852 | [PDF](https://arxiv.org/pdf/2612.23852v1)

**作者:** Masamichi Kuroda `[一作]` `[通讯]` (Nippon Bunri University), Masamichi Kuroda (Nippon Bunri University)

**关键词:** `Information Theory`

本文将一个经典结果——即利用某一相关二元循环码的最小距离来刻画特征2上的单项式几乎完美非线性（APN）函数——推广到任意特征 p 上的广义几乎完美非线性（GAPN）函数。主要刻画结果表明：当 n ≥ 2 时，F_{p^n} 上的函数是 GAPN 函数，当且仅当某一相关广义 Reed–Muller 码的子码的最小距离大于 2p。在附加条件 gcd(n, p−1) = 1 下，作者得到了第二个刻画，其表述为另一线性码能够纠正所有在 F_{p^n} 中某条 F_p 仿射直线的非零点上取常值、在其余点上取零的误差图样。利用 p-例外单项式 GAPN 函数的几何刻画，作者证明了：若上述任一编码条件对无穷多个扩次成立，则其刻画出的是同一类单项式。本文还将所构造的两个码与 Wang、Xiang 和 Feng 利用丁方法构造的循环码联系起来。

---

## 437. OFIM: An Optical Flow-Driven Frame Interpolation Model for Infrared-Visible Video Fusion

**arXiv ID:** 2612.24024 | [PDF](https://arxiv.org/pdf/2612.24024v1)

**作者:** Xinyang Deng `[一作]` (Dalian Minzu University), Kedi Lyu `[通讯]` (Jilin University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Optical Flow` `Video` `Multimodality`

本文研究了红外-可见光视频融合（IVVF）所面临的难题：当给定时间位置上两种源模态同时缺失时，现有方法无法生成融合帧。作者提出了OFIM，一种光流驱动的帧插值模型，由三个模块组成：双向光流候选构建（BFCC）、红外特征提取（IFE）以及带融合帧重建的光流校正（OFF）。BFCC通过两个已知融合帧之间的双向运动推导目标位置的光流，并将其内容传播以生成两个候选帧，有助于保留已观测到的融合外观；IFE则从对应的已知红外帧中提取特征，为光流校正提供热辐射引导。随后，OFF利用空间Mamba预测校正后的采样光流与混合权重，并使用校正后的光流重建缺失的融合帧。训练采用自监督策略，通过时间先验对候选权重进行正则化，并从对侧候选帧重建每个已知帧，从而无需缺失位置处的融合帧真值标注。作者在实验评估中报告了当前最优的性能。

---

## 438. UViP: Learning Action-Aligned Sensor Utility for Adaptive Visuotactile Manipulation

**arXiv ID:** 2612.23979 | [PDF](https://arxiv.org/pdf/2612.23979v1)

**作者:** Zihao Wang `[一作]` (Tsinghua University), Yanchao Yang `[通讯]` (The University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Diffusion model` `Multimodality` `Sequential` `Benchmark`

有效的视觉-触觉操作要求机器人随着接触条件的变化自适应地利用视觉与触觉，而标准的模仿学习仅监督"应采取何种动作"，并未明确指示哪些感觉观测对给定动作是信息丰富的。为此，本文提出了UViP框架，它通过度量屏蔽每一组传感器后冻结教师模型在示范动作上的损失变化，从专家示范中提取连续、带符号的传感器效用值，无需额外标注；随后，学生策略根据其观测历史预测这些窗口级效用值，并利用它们调节感觉特征、引导注意力。在ManiFeel基准上，将效用目标与其对应的示范窗口对齐，相比在任务内部随机打乱效用目标，使平均成功率提升了7个百分点；而在所有九项任务中，同时对特征调制和注意力进行效用条件化，其效果优于仅对注意力进行条件化。UViP在三种策略架构、涵盖三个仿真基准的实验中均提升了平均成功率，在ManiFeel和真实世界双臂任务上分别比Diffusion Policy高出11.4和22.5个百分点。

---

## 439. HelioBench: A Multispectral Remote Sensing Vision-Language Benchmark for Photovoltaic Assessment and Energy Reasoning

**arXiv ID:** 2612.24001 | [PDF](https://arxiv.org/pdf/2612.24001v1)

**作者:** Kan Wei `[一作]` (Aerospace Information Research Institute, Chinese Academy of Sciences), Jing Yao `[通讯]` (Aerospace Information Research Institute, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Benchmark`

视觉-语言模型已广泛应用于对地观测领域，但其理解光伏基础设施并支撑面向能源评估的能力尚未被评估，多光谱影像的附加波段能否助益此类理解亦不得而知。为此，本文提出HelioBench，一个面向全球光伏评估与能源推理的多光谱遥感视觉-语言基准，其基于6,374幅Sentinel-2影像构建，包含指令集（Instruct set）26,397个问答对与评测集（Bench set）7,138个问答对。该基准具有全球性与长期性，覆盖六大洲、时间跨度为2018年至2026年的观测；具有类型多样性与多光谱特性，涵盖主要光伏部署类型并使用超出常规RGB的12个波段影像；且具有多任务性，包含23项任务，评估从场景理解、空间定位到时间分析与能源效益推理等五类能力。对13个通用及遥感视觉-语言模型的评测揭示，这些模型在定量评估、空间定位、能源推理和结构化指令遵循方面存在显著局限。在HelioBench上进行指令微调后，Qwen3.5-9B的平均准确率从23.0%提升至50.7%，并在各类光伏类别间取得更为均衡的准确率；而多光谱微调带来的任务相关增益则表明，该基准明确了现代视觉-语言模型如何才能更充分地利用光谱证据以理解光伏。

---

## 440. Reusing Computation to Maintain Earth Embeddings of Dynamic Rasters

**arXiv ID:** 2612.24011 | [PDF](https://arxiv.org/pdf/2612.24011v1)

**作者:** Adam Nelson-Archer `[一作]` (University of Houston), Carlos Ordonez `[通讯]` (University of Houston)

**关键词:** `Databases` `Computational Efficiency` `Representation Learning` `Data-Centric Learning` `Convolutional Neural Network` `Auto Encoder` `Image` `Multimodality`

本文探讨的是在底层栅格数据规模庞大、分辨率高且频繁更新的情况下（例如一个超过一千亿个单元格的国家高程数据集被逐图幅重新发布，卫星影像每隔几天就刷新一次）如何维护"地球嵌入"（Earth embeddings）——即由神经网络编码器在卫星影像、高程模型及其他栅格数据上计算得到的稠密向量层——所面临的难题。目前，对于重新发布的图幅，无论改动多么微小，整个嵌入层都要被完整重算，当更新每隔几分钟就到来时，这种开销变得高得难以承受。作者利用了一个事实：卷积编码器计算每个输出时只依赖邻近的输入单元格，因此一处改动只会传播到一组已知且有限的输出上；尽管编码器并非线性，但该层的 Gamma 摘要（Gamma summaries）可以由受影响输出的新旧值精确地加以修正。他们提出了一种 I/O 高效的算法，通过比较压缩文件来识别发生变化的数据块，并仅重算改动所能波及的那部分嵌入层，从而保证结果与完整重算完全一致，同时用一个代价模型来预测哪种方式更快。作者报告称，对于局部改动，尤其是当编码器开销较大且更新频繁时，这种复用策略是划算的；但当改动覆盖了图幅的大部分区域时则不然。在美国地质调查局（USGS）一个高程图幅 2012 至 2025 年的历史数据上，该方法实现了精确的增量维护，并且对于局部改动且保持数据块布局不变的重新发布版本，其速度更快。

---

## 441. FoamRSI: Dual-level Harness Evolution for Agentic CFD Simulation in OpenFOAM

**arXiv ID:** 2612.23954 | [PDF](https://arxiv.org/pdf/2612.23954v1)

**作者:** Haobin Li `[一作]` (Sichuan University), Xi Peng `[通讯]` (Sichuan University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Physics Related`

计算流体力学（CFD）仿真涉及复杂的工作流程，需要大量的领域专业知识；尽管配备 Claude Code、Codex 等通用框架的大语言模型有望降低这一门槛，但现有通用框架缺乏面向 CFD 的知识，难以应对 CFD 流程的复杂性。作者研究了通过递归自我改进将通用框架适配到 CFD 场景这一问题，其动机源于两点观察：领域知识与软件知识能为任务成功提供互补指导，且执行轨迹中存在反复出现且易出错的操作性序列。作者提出的方法 FoamRSI 首先通过分层技能归纳从参考案例中提炼领域知识与软件知识，随后采用双层递归演化机制，利用执行经验通过迭代反思与巩固同时优化技能并开发可复用工具。实验表明，FoamRSI 在不同大语言模型上均优于现有的通用框架与专用框架。

---

## 442. Coordinated Participatory Sensing in Cities through Large Language Model Agents

**arXiv ID:** 2612.23952 | [PDF](https://arxiv.org/pdf/2612.23952v1)

**作者:** Xusen Guo `[一作]` (Intelligent Transportation Thrust, The Hong Kong University of Science and Technology (Guangzhou)), Yuxuan Liang `[通讯]` (Intelligent Transportation Thrust, The Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Artificial Intelligence` `Optimization` `Recommendation System` `Transformer` `Large Language Model` `Agentic AI` `Tabular` `Sequential`

参与式感知能够将城市观测扩展到固定监测基础设施之外，但在不断变化的城市条件下协调感知需求与分布式参与者的移动性仍是一项挑战。为此，作者提出了CoSense框架，该框架利用角色特定的大语言模型（LLM）智能体，在明确的移动性和环境约束下协调路线生成、参与者招募与方案调整。该框架在基于真实移动数据的仿真环境中进行了评估，使用了来自五个城市的共享单车数据。在三种任务规模下，CoSense相比对比方法将覆盖效用提升了6.8%至16.9%，且在中规模和大规模场景中收益更为明显。跨城市分析表明，空间覆盖方面的收益取决于可用的移动机会，而重复任务实验则揭示了招募均衡性与参与者出行负担之间的差异。CoSense还能够将可行的感知方案动态适应参与者可用性的变化、路线约束以及感知优先级的调整，这表明LLM智能体协调通过将系统级目标与异质化的参与者移动性相对齐，可以支持具有响应能力的参与式感知。

---

## 443. An Agent-Assisted Modular Linux Malware Detection Platform Using YARA, eBPF, and Host Telemetry

**arXiv ID:** 2612.23934 | [PDF](https://arxiv.org/pdf/2612.23934v1)

**作者:** Subhankar Roy `[一作]` (North Eastern Regional Institute of Science and Technology), Satya Jyoti Borah `[通讯]` (North Eastern Regional Institute of Science and Technology)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Explainability and Interpretability` `Computational Efficiency` `Agentic AI` `Time Series` `Benchmark`

随着Linux终端在云端工作负载、边缘网关和开发者系统中的普及，许多主机防御手段仍依赖单一来源信号和静态特征签名。本文提出了一个模块化的Linux恶意软件检测平台，在智能体辅助的分析员闭环中集成了YARA特征匹配、基于eBPF的运行时感知以及主机遥测关联，其设计使各组件可独立运行、交换规范化事件，并在某一遥测来源不可用时优雅降级。基于项目生成的证据产物对67个分析样本及NDJSON遥测流进行评估，结果显示：在受评估样本集上实现了完整的YARA/机器学习覆盖，67个样本中有63个在关联阶段得出事件处置结论，并且在包含50个事件的合成基准测试中基准延迟较低，中位数为3.2782毫秒，p95为15.66毫秒。本研究还记录了面向安全运营团队在特征漂移、可解释性以及安全的人在回路自动化方面的运维经验。

---

## 444. Where Does More Computation Help? Investigating Spatial Heterogeneity in Geospatial Forecasting with Looped Transformers

**arXiv ID:** 2612.23966 | [PDF](https://arxiv.org/pdf/2612.23966v1)

**作者:** Kaiqi Chen `[一作]` (Central South University), Min Deng `[通讯]` (Central South University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Time Series` `Graph`

本文研究了在地理空间预测中，不同地理位置是否受益于不同规模的计算量——尽管此类模型中位置特异性表征与空间依赖的使用日益增多，这一方面却鲜有探索。作者提出了两种循环Transformer架构——Mid-Loop与Tail-Loop，分别重复执行中间空间块和最终空间块，并在八个数据集上从零训练和循环转换两种设定下进行评测。研究发现，计算收益迅速饱和：在其主要预测时长下，32种配置中有25种在循环深度为2时即达到接近最优的整体预测精度（与深度为1时的MAE相差在0.2%以内）。额外计算带来的收益呈现出空间异质性、空间聚集性以及随预测时长非单调变化的特征；例如在纽约出租车预测中，深度为4时达到计算饱和的位置比例从30分钟时的2.3%上升至三小时时的55.5%，随后在六小时时降至3.8%。在Native Tail-Loop模型中，固定的位置特异性深度最多仅能将MAE改善0.324%，但空间自适应的深度分配在节省计算方面显示出可观潜力：在32种配置中有15种，其理论上的循环节点更新次数相对于统一深度有所减少，其中纽约出租车预测在0.2%误差容忍度下减少了近50%。这些发现揭示了空间异质性在计算维度上的表现，并为构建空间自适应的地理空间预测模型提供了实证指导。

---

## 445. INTERVENE: Benchmarking How Models Understand and Visualize Real-World Urban Interventions

**arXiv ID:** 2612.23933 | [PDF](https://arxiv.org/pdf/2612.23933v1)

**作者:** Luong Tran `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Utkarsh Mall `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Diffusion model` `Image` `Text` `Multimodality` `Benchmark`

城市通过植树等城市干预措施不断被重新设计，以缓解城市热效应；尽管多模态大语言模型和生成式图像模型有望辅助规划工作，但现有模型能否推理高层规划目标与物理空间变化之间的关系仍不明确。为填补这一空白，作者提出了INTERVENE基准，该基准包含来自55个国家651个城市项目的811个样本，通过智能体辅助流程并辅以人工核验构建而成，每个样本均包含视角对齐的干预前后图像、有记录的规划目标，以及将变化与其目标相联系的标注。该基准评估两种能力：理解（Understanding），即多模态大语言模型需推理改动的原因；以及可视化（Visualization），即图像编辑模型需依据明确指令或高层目标描绘干预效果。评估结果显示，十三个多模态大语言模型中表现最佳者在三项理解任务上的平均精确匹配准确率仅为54.7%，而九个图像编辑模型中有七个在仅给出规划目标的情况下，最多只在25%的案例中实现了预期目标。这些发现表明，当前模型对城市干预的形式把握远优于对其目的的理解。

---

## 446. Object-Centric Tactile Sensing for Human-to-Robot Grasp Interaction

**arXiv ID:** 2612.24003 | [PDF](https://arxiv.org/pdf/2612.24003v1)

**作者:** Yatao Leng `[一作]` (ShanghaiTech University), Chenxi Xiao `[通讯]` (ShanghaiTech University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Time Series` `Sequential`

本文介绍了智能可感物对象（Smart Tangible Objects，STOs）——一类在日常物品上集成可贴合的织物基压阻式触觉皮肤，从而在其表面生成高分辨率时空压力图的装置，能够捕捉自然的手-物交互，既不限制约人的动作，也不受视觉系统遮挡局限的影响。作者首先表征了该界面的传感性能，随后开展了一项用户研究，使用五种具有代表性的物体几何形状，考察物体形状如何影响抓握策略、手指贡献以及接触压力分布。用户研究结果显示，在精确抓握时指尖接触模式明显不同，而当存在手掌支撑时压力分布更为分散。作者将这些测得的触觉图作为人体接触先验，提出了一个由接触图引导的、基于优化的单次跨形态抓握重定向框架；不过，当前的机器人研究仅为仿真验证的可行性演示，其中指尖目标是从触觉图中人工选取的，结果通过生成的Shadow Hand构型进行评估，而非通过真实机器人的成功抓取试验。作者将这种以物体为中心的触觉感知定位为研究自然抓握行为的一种实用框架，并为未来的自动化与真实机器人迁移提供了范围明确的基础。

---

## 447. Amortized Nonlinear Model Predictive Control with High-Order Control Barrier Function Safety

**arXiv ID:** 2612.23996 | [PDF](https://arxiv.org/pdf/2612.23996v1)

**作者:** Francesco Pillitteri `[一作]` (IMT School for Advanced Studies), Alberto Bemporad `[通讯]` (IMT School for Advanced Studies)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Computational Efficiency` `Ordinary Differential Equation`

本文研究了复杂非线性模型预测控制（NMPC）律的近似问题，使其能够通过二次规划（QP）而非非线性规划（NLP）在线求解。所提出的架构采用神经网络生成有限时域目标函数的严格凸二次近似，其中安全约束被解析地构造为由连续时间控制仿射模型导出高阶控制屏障函数（HOCBF）。训练通过一个可微分QP层进行，该层联合学习Cholesky因子残差（从而保证任意网络输出均严格凸）与屏障函数系数。在一艘水面船和一个机械臂上，与BarrierNet这类侵入性极小的安全滤波器相比，该方法显著缩小了与底层NLP之间的成本差距，同时满足避碰约束，并在标准基准任务上实现了相对于NMPC 20倍至118倍的加速，在更长预测时域下加速比最高可达256倍。

---

## 448. PACE: PCIe Arbitration for Co-located GPU Execution

**arXiv ID:** 2612.23957 | [PDF](https://arxiv.org/pdf/2612.23957v1)

**作者:** Aditya K Kamath `[一作]` (University of Washington), Simon Peter `[通讯]` (University of Washington)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization` `Large Language Model`

为解决共置GPU应用缺乏有效PCIe链路仲裁的问题，研究者提出了PACE——一个用于在并发工作负载之间划分PCIe带宽的系统。该方法通过两个组件来应对细粒度GPU发起的访问难以与常规内存操作区分、以及需遵循CPU流语义这两大难题：PACE-GPU利用信用机制与监控线程在微秒级尺度上进行带宽仲裁；PACE-CPU则采用一个服务端进程将大块传输切分为更小的数据块，以防止高优先级任务被低优先级任务阻塞。PACE通过库插桩（library interposer）以及基于污点追踪的LLVM重编译通道实现，无需人工重写代码即可完成集成。作者报告称，PACE使延迟敏感的DLRM推理引擎能够与GNN训练框架共置运行，同时满足服务等级目标（SLO），与MPS共置方案相比，p50和p99推理延迟分别改善了1.9倍和3.8倍。此外，当与大PCIe带宽占用的进程共置时，该系统使卸载式LLM推理框架的吞吐量提升了73%，性能达到隔离执行状态的5%以内。

---

## 449. Still a Gold Mine: Algorithm-Engineering Case Studies and Open Questions in Computational Statistics

**arXiv ID:** 2612.23956 | [PDF](https://arxiv.org/pdf/2612.23956v1)

**作者:** Robin Nunkesser `[一作]` `[通讯]` (Hamm-Lippstadt University of Applied Sciences), Robin Nunkesser (Hamm-Lippstadt University of Applied Sciences)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `AI Code Assistant` `Agentic AI` `Review/Survey Paper`

五十年前，Michael Ian Shamos 曾将统计学描述为应用计算复杂性的"金矿"。这篇观点性论文认为，人工智能辅助的数学推理与智能体式研究软件工程已经改变了研究者勘探这座金矿的方式，使得将统计学瓶颈与既有算法思想相联系、识别有前景的问题、并通过原型测试候选问题表述，在广度和速度上都变得切实可行——而这种规模和节奏在其他情况下是难以实现的。作者展示了六项示例性的概念验证研究，全部在人工智能辅助下识别并展开，涵盖广义中位数、流式 Q_n 估计、非负最佳子集回归、Friedman 秩和分布、Ising 格上的动态规划以及 U 统计量方差估计；这些研究应用的是既有的算法技术，而非提出一个统一的新型算法框架。在所测试的实例上，完备的组合方法可以是实用的，而浮点运算、有限容差求解器以及指数级状态空间则设定了重要的限制。对当代文献进行的初步探索性关键词筛选提示了若干可能受益于算法工程方法的问题，并提出了八个有待进一步研究的目标，但这些并非已确证的领域空白。该研究工作流程建立在作者先前工作中所述的人工智能辅助研究软件工程与证据门控实践之上；本文明确是一篇观点性论文与研究议程，而非系统性综述或对人工智能影响的受控评估；文中报告了每个案例的验证范围与基准来源，并指出了有待进一步研究的问题。

---

## 450. Read-Budget Determination from Per-Oligo Effective Coverage for DNA Fountain

**arXiv ID:** 2612.23935 | [PDF](https://arxiv.org/pdf/2612.23935v1)

**作者:** Jiyeon Park `[一作]` (Chonnam National University), Hosung Park `[通讯]` (Chonnam National University)

**关键词:** `Information Theory` `Compression` `Optimization`

在基于DNA的数据存储中，测序充当一个噪声信道，返回DNA链的随机拷贝；在DNA Fountain方案中，未通过里德–所罗门（Reed–Solomon）校验的链会被丢弃，并由卢比变换（LT）码恢复文件，这使得读取过程成为一个各链之间擦除概率不相等的分组擦除信道。作者提出，通过单次试跑（pilot run）中观测到的每条链的覆盖度，结合码的擦除曲线，来确定读取预算——即恢复文件所需的读取次数。在两个DNA池的六次运行中，该模型平均在1.0%的误差范围内复现了读取预算，对其他运行的预测误差在9%以内，并且能够以约11%的误差泛化到不同的编码方案；相比之下，假设覆盖度均匀分布会将读取预算低估15%–18%。

---

## 451. An AI scientist for verifiable wireless communications research

**arXiv ID:** 2612.23943 | [PDF](https://arxiv.org/pdf/2612.23943v1)

**作者:** Yuan Guo `[一作]` (The Chinese University of Hong Kong), Jie Xu `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了WiScientist，一个面向无线通信研究的AI科学家系统，它能够自主识别文献中的开放问题、开展研究，并生成附带代码、数值数据和验证记录的手稿。该系统支持基于优化的系统设计与使用统计信道模型及特定站点射线追踪的性能分析，并将一个现成的大语言模型编码智能体与一套独立的研究框架（由研究契约和控制器组成）相结合。契约规定了问题识别与表述、算法设计、代码生成和工具使用，并要求对所有分析结果进行基于仿真的验证；控制器则负责执行契约，在实验之前预注册基准测试和性能标准，验证结果，并将每个报告的数值结果与其计算过程相关联。在第六代（6G）无线通信的六个研究主题上，WiScientist完成了40项研究，其中34项产生了被斯坦福智能评审器建议接收的手稿，且全部40项研究的结果均可追溯至其底层计算并可通过重新运行相关代码加以复现。相比之下，在没有控制器的情况下，同一编码智能体在完成的35项研究中仅有29项实现了可追溯性、17项实现了可复现性；而在仅提供研究问题陈述的情况下，该智能体在40项研究中仅有6项实现了可追溯性、24项实现了可复现性。在评估手稿质量、可追溯性和可复现性的百分制评分标准下，八种语言模型的评估给出WiScientist的平均得分为81.4，而无控制器智能体的得分为74.5，仅提供问题陈述的智能体得分为70.2。

---

## 452. Dual-Fovea Retrieval and the Role of Object Scale in Frozen Vision Encoders

**arXiv ID:** 2612.24025 | [PDF](https://arxiv.org/pdf/2612.24025v1)

**作者:** Binhan Luo `[一作]` (National Yang Ming Chiao Tung University), Ching-Wen Ma `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Transformer` `Vision Language Model` `Image` `Multimodality`

本文研究了在使用冻结视觉编码器时，物体尺度如何影响检索性能，并提出了Dual-Fovea——一种自适应索引方法，它在存储全局视图的同时，依据加权覆盖度选取四个裁剪区域，随后利用查询在50张候选图像中各放置三个额外的裁剪区域。在四项ILIAS视觉-语言任务上的评估表明，每张图像使用640字节编码的固定宽度变体优于静态的21 KiB网格，但其代价是增加了在线读取次数。在重排序条件保持一致的情况下，自适应索引在微小目标上比五视图宽网格高出6.47个mAP点，但在大目标上落后1.49个点，这一相对尺度效应在一项针对两种编码器、64个徽标查询的测试中得到进一步印证：基于显著性的峰值放置复现了相同的趋势。在一项探索性对比中，自适应索引总体上比峰值方法高出1.46和1.09个点，但当窗口宽度保持一致时，其在微小徽标上的优势几乎消失，这表明这种依赖尺度的收益部分源于有效窗口大小的差异，而非单纯来自自适应机制本身。

---

## 453. Names Without Mandates: Who Answers When Machines Act in Someone's Name, from AI Agents to Robots and Autonomous Vehicles

**arXiv ID:** 2612.23936 | [PDF](https://arxiv.org/pdf/2612.23936v1)

**作者:** Hanjing Shi `[一作]` `[通讯]` (Lehigh University), Hanjing Shi (Lehigh University)

**关键词:** `Computers and Society` `Safty and Privacy` `Autonomous Driving` `Robotic Intelligence` `Agentic AI` `Text`

本文探讨了一个治理问题：当机器——软件智能体、家用机器人和自动驾驶汽车——代表人类行动时，应由谁来承担责任，并将四个彼此不同的要素加以区分：机器的名称及其持有者、授权（即委托人就某一特定行为所作授权的记录）、对已发生之事的记录及其持有主体，以及可使一方强制另一方作出回应的争议权利。作者使用一份包含十一个维度的编码表，对2022年至2026年间规范软件智能体（55份）、机器人（40份）和自动驾驶汽车（40份）的135份公开可读文件进行了编码。研究发现，每一层级都将机器与其操作者绑定在一起，但仅有26份文件——且多来自产业界——将某一具体行为与委托人的批准绑定起来。产业界倾向于在当事人享有需以该记录为依据的主张时记录该行为，例如支付智能体的银行卡退单（分层比值比为4.0，p = .028），而公法则开启了投诉、申诉或起诉的渠道，却未对具体行为加以记录。随着各层级中现实利害关系的上升，公法在文件中所占比重不断增大（各层级分别为20%、50%和75%），并引入了把关人、为受害第三方提供的救济途径，以及指名操作者而非指示机器的那个个人。值得注意的是，在44份产业界文件中，没有一份记录了软件智能体背后的模型；在全部135份文件中，仅有10份记录了行为发生那一刻的控制模式；而在80份机器人与车辆相关文件中，有42份未指明任何对损害负责的主体，其中私人条款将损害归于用户，公法则将其归于企业、制造商和保险人。作者提出应设立授权机制，以记录每一项具有重大后果的行为的委托人、所用模型与控制模式，将义务附着于机器名称之上，并就人们如何解读此类授权机制开展实验。

---

## 454. Separate Changes from Differences: Common-Feature Learning for Multimodal Remote Sensing Change Detection

**arXiv ID:** 2612.23991 | [PDF](https://arxiv.org/pdf/2612.23991v1)

**作者:** Kan Wei `[一作]` (Aerospace Information Research Institute, Chinese Academy of Sciences), Jing Yao `[通讯]` (Aerospace Information Research Institute, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Representation Learning` `Knowledge Distillation` `Computational Efficiency` `Anomaly Detection` `Segmentation` `Transformer` `Flow-based Model` `Auto Encoder` `Contrastive Learning` `Image` `Multimodality` `Benchmark`

多模态遥感变化检测面临空间配准误差与跨传感器域差异带来的挑战，而现有方法要么孤立地处理这些问题，要么在严重的跨传感器域偏移下难以有效利用视觉基础模型。作者提出CoReFlow，一个将公共特征表示学习（CFRL）与双向流匹配相耦合的统一框架，以弥合跨传感器差异。在训练阶段，一种生成式重建范式——配备双模态专用解码器与重编码一致性循环——驱动一个冻结的视觉基础模型蒸馏出模态不变的公共特征，而所有生成组件在推理阶段均被丢弃，不产生任何额外开销。一个互流匹配模块执行对称的空间对齐以消除单锚点偏差，一种无参数的相似度引导词元交换机制则抑制伪变化。在涵盖二元变化检测、语义变化检测和建筑物损毁评估的基准数据集上的实验表明，CoReFlow取得了领先性能，并对配准误差具有最强的鲁棒性，同时保持紧凑的参数规模和较低的显存消耗。

---

## 455. Defending Agents against Indirect Prompt Injection with an Adaptive Taxonomy

**arXiv ID:** 2612.23993 | [PDF](https://arxiv.org/pdf/2612.23993v1)

**作者:** Sanghyeok Park `[一作]` (Seoul National University), Sungroh Yoon `[通讯]` (Seoul National University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

作为调用外部工具的智能体部署的大语言模型易受间接提示注入（IPI）攻击，即嵌入在工具输出中的恶意指令会将智能体引向攻击者的目标。现有的IPI防御手段仍无法抵御自适应攻击者，尽管自动化红队测试可以强化防御，但朴素的方法往往会坍缩为一小组此前已发现的战术，而非探索不同的攻击机制；此外，当前的IPI红队测试框架仅将新发现的机制用于暴露漏洞，而非构建可部署的防御。作者提出了AdapTax，这是一个无需训练的框架，可在离线防御优化过程中自适应地构建一个可解释的分类体系，记录每个已发现的攻击家族、其底层机制以及相应的防御指南。在每一轮循环中，攻击生成器搜索当前分类体系中尚未包含的机制，随后用筛选出的攻击候选更新分类体系，并从完整的分类体系合成候选防御提示，在一组包含每个已积累家族各一个样例的集合上进行评估。AdapTax在单一环境中构建，并在包含未见任务与注入目标的环境上评估，在三次独立构建中，无论面对自适应攻击还是固定攻击，它都在安全性与任务效用之间取得了最佳平衡。消融实验表明，跨轮次积累攻击家族、迭代循环本身，以及在攻击成功之前就将新机制纳入分类体系，这三者各自带来的收益都远超不同构建之间的波动。

---

## 456. UW-Evolve: Failure-Driven Recursive Evolution for Underwater Perception and Control

**arXiv ID:** 2612.23990 | [PDF](https://arxiv.org/pdf/2612.23990v1)

**作者:** Chenghao Liu `[一作]` (Tongji University), Yuanxiang Wang `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Robotic Intelligence` `Autonomous Driving` `Transformer` `Vision Language Model` `Agentic AI` `Vision-Language-Action Model` `Image` `Video` `Multimodality`

视觉-语言模型正不断向具身智能方向拓展，但将其应用于水下环境面临独特挑战：智能体需要整合静态场景感知、时序理解以及闭环决策与控制，而现有方法通常为各任务分别训练独立模型，既难以适应动态水下条件，也无法从代价高昂的执行失败中学习。为解决这一问题，作者提出了UW-Evolve——一个统一框架，它在不进行任何权重更新的情况下，通过可验证的自进化来增强冻结的基础模型。该框架包含两个组成部分：UW-Harness，它整合感知与控制工具、工作流和记忆，以支持图像理解、视频理解和闭环控制，并使智能体行为适应水下条件；以及UW-Evolver，它通过从执行失败中学习自主优化该框架，并配备验证机制以确保改进的可靠性。在三项任务上的实验表明，UW-Evolve较最强的水下视频理解基线提升了6.2个点，物体定位准确率提升23.1个点；船只跟随成功率从10%提升至57.8%，比现有最强的自进化方法高出21.7个点；此外，进化后的框架可跨模型架构与规模迁移，有效提升小型开源权重模型的性能。

---

## 457. Enhancing Trust in Automated Banking: An Explainable Deep Learning Approach to Forged Cheque Signature Verification

**arXiv ID:** 2612.23970 | [PDF](https://arxiv.org/pdf/2612.23970v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Detection` `Explainability and Interpretability` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Finance Related`

本文探讨自动支票签名验证这一难题。该任务至今仍是银行交易合法性核验的核心环节，尤其面向企业与机构用户，但由于依赖审核人员的判断、无法应对每日大量票据，人工方式难以规模化处理。作者提出一种两阶段框架：首先由基于 YOLO 的目标检测器定位支票的各个组成部分（签名、日期、收款人、大写金额和小写金额），随后由经过微调的 ResNet50 在书写人相关（writer-dependent）设定下，将裁剪出的签名分类为真签名或伪造签名。为缓解位置偏置——即检测器可能学到的是某字段通常出现的位置，而非其真实样貌——检测阶段在十种字段位置各异的支票版式上进行训练，迫使模型依赖各组成部分的视觉与语义特征。检测出的签名在分类前需经预处理：转换为 RGB、在保持宽高比的同时调整尺寸，并采用 ImageNet 统计量进行归一化。作者还引入可解释人工智能（XAI）方法，使每一次验证决策都附带可视化解释，而非仅给出黑箱输出；不过摘要中未报告具体的量化性能结果。

---

## 458. ParkFlow: Stabilization-Aware Flow Matching for End-to-End Autonomous Parking

**arXiv ID:** 2612.23959 | [PDF](https://arxiv.org/pdf/2612.23959v1)

**作者:** Sai Li `[一作]` (University of Science and Technology of China), Jianmin Ji `[通讯]` (University of Science and Technology of China)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Flow-based Model` `Rectified Flow` `Ordinary Differential Equation` `Sequential`

如所给摘要所述，该摘要在句中即被截断，未包含论文所报告的研究发现或实验结果。该工作聚焦于自动泊车问题，该问题要求在严格的几何约束下实现精确、时间稳定、目标一致且高效的闭环控制。现有的端到端泊车策略通常采用确定性回归进行训练，而生成式策略则为条件控制分布的建模提供了一种替代方案；作者指出，泊车示范数据中可能包含异质的修正行为，这会使基于点估计的策略产生平均化或不一致的控制输出。整流流（Rectified Flow）提供了一种基于常微分方程的条件控制生成方法，但作者观察到，在滚动时域闭环中应用朴素的基于流的策略会导致连续控制出现高频波动以及挡位切换不稳定。针对这些问题，作者提出了 ParkFlow，并将其描述为一种具有稳定性感知的框架，不过摘要在给出具体机制或任何实验结果之前即中断。

---

## 459. Approximation schemes for bi-criteria scheduling on identical parallel machines with additive assignment costs

**arXiv ID:** 2612.24013 | [PDF](https://arxiv.org/pdf/2612.24013v1)

**作者:** Wei Li `[一作]` `[通讯]` (Yunnan University), Wei Li (Yunnan University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究相同平行机上的双准则非抢占调度问题，其中将工件分配至某台机器既会产生该机器上的按工件计费，也会产生依赖于工件本身的成本，且加工时间相同的工件可能具有不同的工件相关成本。机器的成本定义为其所分配工件的分配成本之和，目标是在所有达到最小总完成时间的调度方案中，最小化最大机器成本。作者建立了一个关键的结构刻画：一个工件分配方案存在具有最小总完成时间的调度，当且仅当对于每一个不同的加工时间值，任意两台机器上加工时间不小于该值的工件数量之差不超过一。基于这一刻画，作者针对加工时间任意的一般情形设计了多项式时间近似方案（PTAS），并在不同加工时间数量固定时给出了高效多项式时间近似方案（EPTAS）。

---

## 460. EGRGC: Evidence-Gated Reference Group Consistency for Long-Tailed Deep Metric Learning

**arXiv ID:** 2612.23949 | [PDF](https://arxiv.org/pdf/2612.23949v1)

**作者:** Zhenyang Niu `[一作]` (Wuhan University of Science and Technology), Wei Wang `[通讯]` (Wuhan University of Science and Technology)

**关键词:** `Machine Learning` `Retrieval` `Representation Learning` `Contrastive Learning` `Image`

本文研究类别不相交的长尾深度度量学习问题：类别均衡采样虽能使批次内的曝光机会均等，但代理（proxy）估计与类间参考仍依赖于数量不等的类别观测。已有方法或重新平衡样本影响，或对代理结构施加正则，却未将参考构建与目标特定的校正强度显式分离。作者提出证据门控参考组一致性（EGRGC），这是一种插件式正则项，通过两个组件解耦上述两个决策：概率参考组（PRG）在固定的预训练空间中联合重采样目标类与支持类候选提供方的观测，以估计目标特定的参考构成及经机会校正的可复现性；证据门控一致性（EGC）则利用滑动平均的提供方代理构建分离（detach）的参考，并依据可复现性与目标需求对单向校正进行门控。在CUB、Cars和Pl@ntNet-300K上的七组受控与自然长尾设置中，EGRGC在对比方法中取得最优的R@1与MAP@R，相较最强基线在R@1上提升0.44%至2.63%，在MAP@R上提升0.24%至2.40%。匹配的析因消融实验证实了PRG与EGC的互补增益，迁移测试在三种代理目标函数上均带来一致的R@1提升，表明将参考构建与其用于正则化代理几何的用途相分离，有助于在类别证据不均衡的条件下改善未见类别的检索性能，且在测试阶段无需辅助分支即可保留基础推理网络。

---

## 461. Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters

**arXiv ID:** 2612.24012 | [PDF](https://arxiv.org/pdf/2612.24012v1)

**作者:** Renzo Andri `[一作]` (Huawei), Lukas Cavigelli `[通讯]` (Huawei)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文研究了预填充/解码分离式混合专家（MoE）服务中的互连资源配置问题，指出仅关注总通信开销无法揭示究竟是哪种资源构成瓶颈、以及优化应当针对何处。作者提出了"约束归属"（boundness）这一概念，将墙钟时间按五个类别进行逐节点归因：计算、访存、网络传输、网络时延和同步。他们使用基于轨迹驱动的离散事件互连仿真器，并以已发表的微基准测试、晶圆级路由器实测数据以及生产环境部署校验进行校准，在片上系统晶圆（SoW）网络-on-芯片、机架级、Pod级和集群级网络上重放DeepSeek-V3的解码负载，并在SoW互连上额外测试了四种MoE模型。由此得到的归因结果归纳出一条"记账定律"，并给出互连容量规划的三个杠杆：复制常驻激活的共享专家可消除结构性串行化瓶颈；分发方式的选择（点对点全互连、全聚合或路由器级组播）会影响传输时间；投机解码可将时延项摊薄到平均接受长度之上。研究发现带宽敏感性取决于批大小——小批量从更宽链路中获益甚微，而大批量可持续受益直至访存成为限制因素，在单块2 TB/s的SoW互连上吞吐量跨度为2.0至167 ktoken/s；同时确认MoE层主导了互连时间，从而精确定位了互连改进最能有效降低解码时延之处。

---

## 462. DESPINA: Synthesis of High-Fidelity Planetary Horizon Reconstructions Using DEM-Guided Diffusion

**arXiv ID:** 2612.24010 | [PDF](https://arxiv.org/pdf/2612.24010v1)

**作者:** Adam Nelson-Archer `[一作]` (University of Houston), Christoph F. Eick `[通讯]` (University of Houston)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Representation Learning` `Diffusion model` `Image` `Text` `Multimodality`

由于行星天体表面实景地平线影像的稀缺，以表征为中心的方法对于下游地理空间任务显得尤为重要。DESPINA 是一个地理空间表征系统，它将数字高程模型转化为地形几何的结构化神经嵌入，并以此对 Stable Diffusion 模型进行条件约束（通过 ControlNet 实现），从而针对指定位置和观测方向生成保持几何结构、与地形一致的视觉重建结果。该流程将来自数字高程模型的数值高程数据、逆深度与软边缘等结构嵌入以及文本先验共同整合到一个共享的度量条件空间中，同时从历史表面影像中学习外观先验，以捕捉逼真的纹理与光照线索；几何验证则独立于摄影训练数据，依据由数字高程模型推导的天际线和深度结构进行。通过定量评估和一项初步的定性研究，作者报告称 DESPINA 在保持天际线保真度和地质边界的同时，相较于以影像为条件的基线方法提升了结构相似性。尽管实验使用的是月球数字高程模型和历史表面影像，作者指出该方法是领域无关的，可适用于地球、火星及其他行星的数字高程模型。

---

## 463. A Hegselmann-Krause Chain with Cubic Freezing Time

**arXiv ID:** 2612.23998 | [PDF](https://arxiv.org/pdf/2612.23998v1)

**作者:** Qilin Ye `[一作]` (Stanford University), Ashish Goel `[通讯]` (Stanford University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究一维Hegselmann-Krause模型的冻结时间问题。在该模型中，位于实数轴上的各个智能体在每一轮中移动到与其距离在1以内的所有智能体的平均位置，当没有智能体再发生移动时系统即达到冻结状态。已有工作证明了n个智能体系统的冻结轮数上界为O(n³)，并对某些初始构型给出了Ω(n²)的轮数下界，但两个界之间存在差距。作者通过构造一个简单的n个智能体初始构型，证明其需要Ω(n³)轮才能冻结，从而填补了这一差距，表明已知的上界是紧的。

---

## 464. Learning After Commitment: Minimax Rates for Irreversible Shortlists Across Related Bandits

**arXiv ID:** 2612.24009 | [PDF](https://arxiv.org/pdf/2612.24009v1)

**作者:** Guobiao Wang `[一作]` `[通讯]` (Columbia University), Guobiao Wang (Columbia University)

**关键词:** `Machine Learning` `Optimization`

本文研究了在相关赌博机任务之间错开（staggering）不可逆候选名单的筛选如何降低极小化最大遗憾（minimax regret），所考虑的情形为 m 个赌博机、每个赌博机具有 m 个动作，其中若对某一动作的采样次数超过 L 次，则须先为该任务保留至多 k 个动作，观测值服从伯努利分布，其均值由一个行随机矩阵的元素经仿射变换给出。作者针对固定信道，在预算、采样上限、名单规模以及列和容差均为一致意义下刻画了极小化平均简单遗憾。研究发现，当被排除的比例 q = 1 − k/m 趋于零时，在列和精确给定的条件下，错开承诺可将遗憾改进一个 log(1/q) 量级的因子；但若对列和施加固定的正容差，则可获得的最大改进降至 log log(1/q) 量级；而当列和不受限制时，两种风险恰好重合。文中还证明，一种多尺度采样规则在承诺之后仅使用被保留的动作即可达到错开情形下的速率，同时一个逆定理刻画了自适应学习者可识别出剩余元素可被安全排除的那些列的频率。

---

## 465. Rethinking Capture for Security-Oriented Provenance

**arXiv ID:** 2612.23988 | [PDF](https://arxiv.org/pdf/2612.23988v1)

**作者:** Paul Houssel `[一作]`, Jérôme François `[通讯]`

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Graph` `Benchmark`

溯源图通过刻画系统对象之间的因果关系，为安全监测与取证提供了支撑；然而在 Linux 上，eBPF 已成为首选的采集机制，而面向安全的溯源采集在关键设计决策上仍未形成共识：应在内核执行流程的何处进行采集、应插桩哪些内核钩子，以及如何将对象建模为图中的节点。作者分析了这些选择如何影响可移植性、鲁棒性、性能以及下游可用性，并指出现有系统中反复出现的陷阱，例如因节点属性不完整而产生的不可靠（不健全）图、悬空边，以及在未打补丁内核上无法被唯一标识的内核对象。基于这些发现，作者提出三条建议：在 Linux 安全模块（LSM）接口处进行采集，以免疫检查时与使用时（TOCTOU）攻击；插桩一组面向入侵检测与取证精心筛选的 LSM 钩子；仅在对象发生修改时进行版本化，并通过原子 UUID 计数器实现对象的唯一标识。作者据此实现并实证验证了这些建议，构建了 RECAP——一个可配置的、基于 LSM 的参考实现，共插桩了 43 个 LSM 钩子。与当前最先进的基线系统相比，所推荐的设计生成的图更加健全且简洁 11–20 倍，入侵检测性能提升 7.6–13 倍，基于签名的取证性能提升 4 倍，同时减少了数据丢失并保持了相当或更低的开销。作者发布了 RECAP，以及由其各变体和对比系统在正常与恶意场景下采集的图数据集。

---

## 466. STAR: Stratified Invariance and Action Refinement Empower Tiny Policies to Rival Billion-Parameter VLAs

**arXiv ID:** 2612.23995 | [PDF](https://arxiv.org/pdf/2612.23995v1)

**作者:** Yukun Zuo `[一作]` (Hunan University), Jie Fu `[通讯]` (Nanjing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Representation Learning` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality` `Sequential`

数十亿参数的视觉-语言-动作（VLA）模型依赖服务器级GPU，且在视觉分布偏移下性能退化；亚百万参数的策略即使经过蒸馏，在外观变化下仍会失效；而基于数据增强的方法则未能解决组内坍缩与动作漂移问题。为克服这些局限，作者提出STAR（分层不变性与动作精炼，STratified invariance and Action Refinement），该方法仅利用干净示教即可学习鲁棒性——用每个干净视图去指导其在线加噪副本的学习。该方法包含两个组成部分：分层不变性蒸馏（SID），它利用按任务-相机分层的方差与协方差惩罚来对齐干净样本与加噪样本的预融合特征，以防止表征坍缩；以及自蒸馏动作精炼（SDAR），它通过跨注意力对未池化的空间图进行动作块精炼，并在精炼前后将停止梯度的干净动作蒸馏至加噪动作。在LIBERO上从头训练后，STAR-0.5M（0.59M参数，推理耗时4.28毫秒）取得了96.45%的干净成功率与65.95%的LIBERO-Plus成功率，较MINERVA-0.5M高出29.50个百分点，并在Plus基准上超越了所有统一的7B级VLA模型；规模更大的STAR-5M（4.96M参数）达到97.80%的干净成功率与66.88%的扰动成功率，超过了经过四个检查点强化学习微调的RIPT-VLA。

---

## 467. Guidelines as Control Logic for Multimodal Sequential Clinical Decision-Making

**arXiv ID:** 2612.23986 | [PDF](https://arxiv.org/pdf/2612.23986v1)

**作者:** Lujie Zheng `[一作]` (Zhejiang University), Haochao Ying `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Multimodality` `Sequential` `Biomedical Data` `Benchmark`

本文研究了多模态序贯临床决策这一难题，即临床医生需要持续获取患者信息并依据临床实践指南（CPGs）作出决策。现有方法要么依赖检索增强生成将检索到的指南内容注入模型上下文，要么以参数化方式编码指南知识，但二者均无法将指南转化为显式、可追溯且易于更新的决策控制逻辑。为克服这些局限，作者提出了CPGAgent框架，该框架基于"指南即控制逻辑"范式，将临床实践指南编码为潜在的指南记忆槽，并根据不断演化的患者状态动态激活相关记忆槽，从而实现指南引导的轨迹规划。在评测方面，本文提出了CPGTrajBench——一个多模态可执行基准，其中证据通过智能体的动作逐步揭示；同时构建了一个指南锚定的评测框架，利用轨迹规划评分准则来评估整条临床轨迹上与指南一致的规划能力。实验结果表明，CPGAgent在三种癌症类型上均取得了最优的整体轨迹表现，在LUAD上与最强基线表现相当，而在UCEC和NPC上分别超过最强基线4.1分和3.6分。

---

## 468. Online Inverse Linear Optimization: Optimal-Order Regret with Horizon-Independent Work

**arXiv ID:** 2612.23967 | [PDF](https://arxiv.org/pdf/2612.23967v1)

**作者:** Zheyu Zhou `[一作]` `[通讯]` (University of Toronto), Zheyu Zhou (University of Toronto)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文研究在线逆线性优化问题：学习者在每一轮中需从一组候选动作中反复推荐一个动作，随后观察到一位专家在同一候选集上对某个未知的线性效用函数进行最大化所选出的动作。在效用与动作均位于 R^d 单位球中的设定下，已知最优 regret 的量阶为 √d 且与轮数无关，但现有能达到该 regret 的学习算法其每轮计算量随轮数增长。作者提出了一个确定性、 Proper（真值型）且适用于任意时刻（anytime）的学习算法，它在每一个前缀上的 regret 均低于 6.518√d，而每轮仅需一次线性优化调用以及 O(d³log²(2d)) 次额外的算术运算（平均为 O(d²log(2d)) 次），并只需存储 O(d²log(2d)) 个数。该算法的关键机制是：仅对方差超过某一固定阈值的回复执行可撤销的度量更新，而将其他所有回复折叠进一个永久矩阵中，并由单一势函数同时控制这两个过程；若不加修改，当专家的总选择与最优解的累计差距为 Δ_T 时，该算法的 regret 低于 6.518√d + 14Δ_T。作者用 3.87√d 的渐近确定性下界补充了上述上界，给出了适用于位模型（bit model）的取整版本学习算法，并提供了这些 regret 界的 Lean 4 形式化验证。

---

## 469. Benchmarking Video Reward Models Against Human Preference

**arXiv ID:** 2612.24019 | [PDF](https://arxiv.org/pdf/2612.24019v1)

**作者:** Xianpan Zhou `[一作]` `[通讯]`, Xianpan Zhou

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Reinforcement Learning from Human Feedback` `Benchmark` `Transformer` `Vision Language Model` `Large Language Model` `Video` `Image` `Audio` `Multimodality`

本研究审计了自动奖励模型在恢复视频生成人类偏好排序方面的表现，评估了15个开源奖励与质量模型（7个视频强化学习奖励模型、5个图像偏好打分器、2个多模态大语言模型质量模型以及DOVER），以及3个前沿的成对比较式多模态大语言模型评审（GPT-6.3 Astra、Gemini 4 Neon 和仅视觉的 Qwen4-Max），测试数据为来自50个生成器、113个唯一提示词的3,915个视频，并以统一的同提示词 Bradley-Terry 极大似然估计方法对照6个 Artificial Analysis 人类 Elo 排行榜进行基准比较。在四个主要生成赛道上，原生视频奖励模型（VideoScore-v1.1 和 VisionReward-Video）优于图像偏好打分器和感知质量评审模型。在一份包含2,883场对战的通用跨生成器赛程中，带参考条件的多模态大语言模型评审显著超越所有开源基线：GPT-6.3 Astra 在主四项赛道上的相关性达到 ρ = +0.862，比与之匹配的 VideoScore-v1.1 高出 +0.321，而与 Gemini 4 Neon（ρ = +0.842；Δρ = +0.020）之间未呈现具有统计显著性的模型层面差异。仅视觉的 Qwen4-Max（ρ = +0.722）在音频决定性对战中（一致率38%–58%）与 Astra 的一致性低于其他对战（73%–80%），凸显了其模态局限。此外，当 Top-15 前沿生成器之间的质量差距缩小（Elo 分差为44–56分）时，所有评审方法（包括前沿多模态大语言模型）在细粒度排序区分上仍然困难且统计上不确定，这表明当前自动评估能力存在一个边界条件。

---

## 470. CAPE-MoE: Context-Adaptive Pooling of Experts for On-Device Language Models

**arXiv ID:** 2612.24005 | [PDF](https://arxiv.org/pdf/2612.24005v1)

**作者:** Dongsheng Xu `[一作]` (vivo AI Lab), Xiaoxin Chen `[通讯]` (vivo AI Lab)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

在内存和功耗受限的智能手机上，端侧语言模型的性能仍落后于前沿大语言模型。尽管粗粒度的子网络选择和动态专家加载使得在紧张内存预算下运行更大模型成为可能，但固定的子网络会限制词元级路由从而损害质量，而动态加载则会在预填充和解码阶段引入权重传输开销。为权衡这些问题，CAPE-MoE（上下文自适应专家池化）为每个片段构建一个共享专家池：路由器保留锚定词元的排名靠前的专家，并通过结合锚定词元的路由分数与前一区段的平均路由概率来填充剩余名额，从而使每个词元都能从该池中选取属于自己的专家子集。在 SwiftKV 边界处，第二个路由阶段利用由前序 MoE 层更新后的表示来为后续层选择专家，同时 SwiftKV 基于同一边界表示构建 KV 缓存，在保持全深度解码的同时减少预填充计算量。在每生成词元的专家权重传输量相同的条件下，CAPE-MoE 在 3000 亿词元预训练后于七项基准中的六项上优于静态 S-MoE（S=16），经指令微调后在全部六项上均更优，同时保持相当的解码理论吞吐量。

---

## 471. IHCBench: A Benchmark of Immunohistochemistry Reading, Scoring and Panel Reasoning for Generative Vision-Language Models

**arXiv ID:** 2612.23946 | [PDF](https://arxiv.org/pdf/2612.23946v1)

**作者:** Wenchuan Zhang `[一作]` (Sichuan University), Hong Bu `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Data-Centric Learning` `Transformer` `Vision Language Model` `Large Language Model` `Chain-of-Thought` `Image` `Text` `Multimodality` `Biomedical Data` `Benchmark`

本文关注临床免疫组化（IHC）判读任务上对生成式视觉-语言模型的评测难题，该任务涵盖低级的显色底物（chromogen）感知、中级的细胞与区域归属，以及高级的基于规则的评分与组合推理。作者指出，整图层面的评测会把这些彼此不同的层级压缩为低级的捷径特征：当显色底物含量充足时，20个公开发布的生成式视觉-语言模型无一显著优于仅使用颜色的探针；同时随机划分数据会造成患者与基因信息泄漏。为解决这一问题，他们提出了IHCBench——一个以细胞为锚定、与工作流程对齐的基准，包含基于24,069张图像构建的38个组别共33,173个问题，划分为中级细胞判读（IHCBench-Read）、临床定量（IHCBench-Score）和高级诊断推理（IHCBench-Know）三个子基准，另设一个更难的子集（IHCBench-Hard，含2,991个问题），其中答案要求完全正确，并以常量基线和颜色基线作为参照。在33个准确率组别上，20个公开发布的生成式视觉-语言模型（参数规模1.3–13.3B）在任一单一组别上最高仅为59.4%，中位数为15.6%；在25个组别中仅有3个组别至少有一个模型显著优于颜色基线，中位数情况是没有任何模型达到该水平。在IHCBench-Hard上，四个规模更大的开源模型（12.0–31.1B）总体平均准确率为23.0%–39.5%，推理增强技术可将某一模型的纯文本得分从35.6%提升至54.5%，但对依赖图像的部分提升最多仅5.8个百分点。闭源生成式视觉-语言模型在纯文本问题上得分极高（92.0%–100.0%），但在视觉任务上表现明显吃力：在配对细胞类型任务上最高仅44.0%，在PD-L1细胞计数任务上最高仅4.0%（人类读者为15.5%），且在实验室切片图像上无一优于颜色基线。对视觉token的探针分析进一步表明，染色信息是以视觉形式编码的，而语言到细胞的读出与计数仍是关键瓶颈。

---

## 472. AnalogTriage: Repair-Routing Orchestration for Analog Circuit Generation with LLM Agents

**arXiv ID:** 2612.23942 | [PDF](https://arxiv.org/pdf/2612.23942v1)

**作者:** Yundeng Li `[一作]` (Singapore Management University), Zhiguang Cao `[通讯]` (Singapore Management University)

**关键词:** `Hardware Architecture` `Generation` `Optimization` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Graph`

本文研究自然语言模拟电路生成的难题：该任务需同时选择有效的电路拓扑与连续的器件参数，而基于仿真器的功能检查器只能给出稀疏的判定结果。现有的领域专用模拟设计智能体（如 AnalogCoder-Pro）将仿真器反馈与生成、优化回路相结合，而通用前沿编码智能体（如 Claude Code 和 Codex）虽具备广泛的工具调用能力，却缺乏模拟领域特有的诊断能力；在这两类方法中，仿真器反馈都驱动着迭代过程，但缺少在数值修复、局部网表编辑与更广泛的拓扑修复之间进行选择的 principled 策略。作者提出 AnalogTriage——一种与检查器对齐的修复路由框架，它通过三条机制协同调度智能体式模拟电路生成：一是经过验证的数值修复路径（在固定拓扑下搜索连续器件取值，且仅在官方检查器重新评估通过后才接受修复）；二是与检查器对齐的生成式探测机制（ProbGen），它将检查器语义转化为分级的功能测量，并结合工作点事实来引导生成式回退；三是一个路由器，将代理判定为可行的失败案例导向局部编辑，将未解决的失败导向更广泛的偏置或拓扑修复。在 60 个候选配对的 PhyChip 起始样本上，AnalogTriage 通过了 38 个电路，而 AnalogPro 仅通过 18 个，且独立回放验证了每一个额外通过的案例均为固定拓扑下的数值修复。在 AnalogCoder 的八族 headroom 切片上，AnalogTriage 的官方检查器通过率为 100%，而直接使用 Codex 为 66.3%；在严格的 PhyChip 上，其 Pass@1 达到 100%，相比之下为 81.3%。此外，在两组匹配骨干模型的实验中，AnalogTriage 消耗的供应商 token 数均不足直接使用 Codex 的十分之一。

---

## 473. ReScene: Editable Cinematic Transfer from a Reference Scene

**arXiv ID:** 2612.23980 | [PDF](https://arxiv.org/pdf/2612.23980v1)

**作者:** Seunghyun Shin `[一作]` (Gwangju Institute of Science and Technology), Hae-Gon Jeon `[通讯]` (Yonsei University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Data Synthesis` `Transformer` `Diffusion model` `Image` `Video` `Multimodality`

本文将电影化迁移（cinematic transfer）定义为如下任务：复用参考场景中的导演手法，以生成具有不同演员和背景的新场景，并提出了 ReScene 框架，该框架利用从参考场景中提取的分解式导演表征联合生成多个镜头。该表征将电影化导演处理分解为每个演员的粗粒度、带朝向的三维头部与身体体积、相机轨迹以及镜头级配色方案。为引导生成过程，演员几何与相机轨迹通过在世界固定网格上渲染体积的方式被编码为单一引导视频，从而提供可区分的演员与相机运动线索，而配色方案则被转换为每个镜头的颜色参考图像。生成器将这些视觉条件与目标演员及背景参考相结合以合成新场景，并基于投影演员体积的掩码注意力将每个演员参考与其在各镜头中的对应区域关联起来。该分解式表征还支持在保持其他条件不变的情况下，由用户对单个导演因子进行编辑。大量实验（包括用户研究）表明，ReScene 在迁移电影化导演的同时，能够有效维持跨镜头的预期演员分配，并支持对导演因子的选择性编辑。

---

## 474. A Geometric and Vertical Assessment of GlobalBuildingAtlas (GBA) Against 3D-BAG in the Netherlands

**arXiv ID:** 2612.23994 | [PDF](https://arxiv.org/pdf/2612.23994v1)

**作者:** Farnia Ayati `[一作]` (NAK Telecom Company), Abbas Azari `[通讯]` (NAK Telecom Company)

**关键词:** `Computer Vision and Pattern Recognition` `Data-Centric Learning` `Tabular` `Benchmark`

大规模三维建筑数据集日益丰富，为城市分析和地理空间应用带来了新的机遇，但不同数据集在数据来源、几何表达、采集时间以及高度估算方法上的差异，使跨数据集比较面临挑战。本研究以荷兰三维BAG数据集为参照，在阿姆斯特丹和 Utrecht 对全球建筑数据集（GlobalBuildingAtlas，GBA）的几何一致性与垂直一致性进行评估，共涉及474,635条参考建筑记录。几何一致性通过基于多边形的空间匹配进行评估，采用交并比（IoU）、精度、查全率和F1值等指标，同时考察匹配配置（一对一、多对一、一对多和多对多）以及未匹配要素。垂直一致性则采用平均绝对误差（MAE）和均方根误差（RMSE）进行评价。预处理后，GBA包含512,325栋建筑，比三维BAG参考数据多出7.94%。作者强调，此类比较衡量的是数据集之间的一致性，而非经独立验证的绝对精度，且仅凭建筑数量或轮廓重叠程度不足以评价全球建筑数据集。他们得出结论：在评估此类数据集对城市尺度应用的适用性时，还必须考虑高度定义、数据来源和时相覆盖范围等方面的差异。

---

## 475. FlexAvatar++: Reconstructing Animatable Gaussian Head Avatars from a Single Image

**arXiv ID:** 2612.23969 | [PDF](https://arxiv.org/pdf/2612.23969v1)

**作者:** Cheng Peng `[一作]` (Tsinghua University), Yebin Liu `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Computational Efficiency` `Representation Learning` `Data-Centric Learning` `Gaussian Splatting` `Image` `Video`

从单张随手拍摄的肖像重建具有真实感且可驱动的三维头部虚拟人仍然是一项挑战，因为这需要同时满足身份保真度、灵活的采集方式、无需逐个体优化的创建效率以及有限输入条件下的实时动画驱动等要求。FlexAvatar++ 通过提出一个单图像虚拟人创建框架来解决这一问题：该框架借助面向重建的多视角合成器（RMS）在受控相机配置下生成同表情视角，从而将欠约束的单图重建问题转化为条件更优的多视角重建任务。随后，一个前馈式重建模型将这些合成视角聚合为 UV 对齐的隐表示，并解码出静态高斯虚拟人；同时，一个轻量的 UV 空间动态分支预测由位置图引导的表情残差，并解码动态高斯，从而在移动设备上实现实时驱动。为提升身份多样性与鲁棒的泛化能力，作者构建了一个大规模混合数据引擎，将采集的三维数据与生成的伪四维数据相结合，并采用混合监督策略。大量实验表明，FlexAvatar++ 在重建保真度、单图可用性、跨身份泛化能力与动画效率之间取得了良好平衡，据报道在视觉质量、三维一致性和实时可驱动性方面优于现有方法。

---

## 476. Computing Fixed Points of $\ell_1$-Contractions in Polynomial Time

**arXiv ID:** 2612.23939 | [PDF](https://arxiv.org/pdf/2612.23939v1)

**作者:** Fan Chen `[一作]` (Massachusetts Institute of Technology), Constantinos Daskalakis `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文提出了一种确定性多项式时间算法，用于计算单位超立方体 [0,1]^d 上 ℓ₁-非扩张映射的近似不动点。作者还在一篇相关的手稿中指出，对于任意固定的 1 < p < ∞，也存在类似的确定性多项式时间算法，可用于计算 [0,1]^d 上 ℓ_p-非扩张映射的近似不动点。

---

## 477. Ebb: Event-Level Token Budgets for Streaming Video LLMs

**arXiv ID:** 2612.23948 | [PDF](https://arxiv.org/pdf/2612.23948v1)

**作者:** MengFei Gu `[一作]`, Jingwen Fu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Multimodality` `Benchmark`

该论文研究了面向流式视频大语言模型的视觉token压缩问题。现有方法通常在问题尚未给出之前就以因果方式分配每帧的token预算。作者证明，这种逐帧预算分配假设会导致资源错配：在一种基于特征覆盖度的条件token需求度量下，获得超出所需token数量的帧与获得token不足的帧往往在同一事件内同时出现。为解决这一问题，他们提出了Ebb——一种无需训练、与查询无关的方法，它将预算分配、确定（finalize）与记忆的粒度单位从单帧转移到事件层面，采用事件残差选择机制使同一事件内的各帧竞争共享预算，并设计了可修订的尾部（revisable tail），使未完成的事件随时处于可回答状态。在仅使用约25%的视觉token的情况下，Ebb在OVO-Bench上取得53.7、在StreamingBench上取得69.8，分别比此前最优方法高出1.0和1.4分；在三个离线基准上以及更换另一种骨干模型时同样取得了一致的提升。此外，可修订尾部机制将首token生成时间降至288毫秒，在该延迟指标上优于逐帧方法。

---

## 478. Randomized Spot Checks Certify Sparse Attention on Any Prompt Stream

**arXiv ID:** 2612.23953 | [PDF](https://arxiv.org/pdf/2612.23953v1)

**作者:** Yiming He `[一作]` (Soochow University), Lei Xu `[通讯]` (Soochow University)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

稀疏预填充注意力通常依赖校准集来提供风险保证，但此类保证仅对与该集合可交换的提示词有效。作者提出了 Assay，一种通过随机抽查在线认证稀疏注意力的方法：一旦某个单元（一个注意力头在一个预填充块上的掩码）被确定，Assay 就精确地重新计算少量均匀采样的查询行，并记录输出误差超出容限的行所占比例。由于唯一的随机性来自该采样过程，这些抽查能够给出对实现误差率的时间一致上界，且该上界对任意提示词流和任意有界损失（包括输出误差）均成立。同样的抽查机制可自适应地调整各分组的阈值，并由一个守护机制将认证误差率控制在目标之下，使共享服务器上的每个租户都能获得各自的保证。对每个 4,096 查询的块仅检查四行，其开销仅为稠密注意力的 0.1%。在 Llama-3.1-8B-Instruct 上，Assay 在平稳流上与离线保形校准相当（RULER-64K 上为 82.1 对 82.0，加速比为 2.18 倍对 1.99 倍），且无需校准集。在跨领域、跨模型漂移的流上，Assay 的累积行误差率在不超过 4.8% 的保证下峰值为 4.4%，而离线保形校准和自适应保形校准在 5% 目标下分别达到 7.9% 和 5.8%。

---

## 479. Neighbors Share Challengers: Group Screening and Rent-or-Buy Anchors for Relayed Sparse Attention Routing

**arXiv ID:** 2612.23940 | [PDF](https://arxiv.org/pdf/2612.23940v1)

**作者:** Yuxuan Luo `[一作]` (Chongqing University), Hui Wang `[通讯]` (Chongqing University)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文聚焦于块级稀疏注意力中采用中继路由时仍存在的两项开销：一是每个块都需将其符号草图与所有块逐一比较，二是在固定锚点处重新计算完整路由。作者提出 Convoy 方法，该方法将相邻块及其共享同一键值头的查询头组成一个"车队"，仅对中心草图进行一次筛选，并利用汉明距离的三角不等式保证：若某个块未能通过车队放大后的阈值，则它必然无法通过车队中每个成员各自的阈值，因此最终被接纳的挑战者及由此产生的路由与逐块筛选完全一致。锚点的处理被建模为一种在线的"租或买"决策，其性能与事后最优调度之差不超过两倍因子；在解码阶段，一次投机性验证步骤所涉及的位置天然构成一个车队。在 Llama-3.1-8B-Instruct 上采用 DHSA 路由、序列长度 128K 时，Convoy 所需的草图比较次数比逐块筛选少 5.6 倍，每层路由时间从 22.6 毫秒降至 8.2 毫秒，相对稠密注意力的预填充加速比从 2.29 倍提升至 2.49 倍且任务得分保持不变，投机解码中路由器的开销从每词元 62 微秒降至 21 微秒。

---

## 480. Fuse-to-Imagination: Geometrically Grounded Progressive Spatial Reasoning

**arXiv ID:** 2612.23932 | [PDF](https://arxiv.org/pdf/2612.23932v1)

**作者:** Haoyu Guo `[一作]` (Beihang University), Lu Sheng `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Mixture of Experts` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文研究了多视角空间推理这一难题，即需要整合对场景的局部观测并在不同视角之间解读空间关系。以往采用统一多模态模型（UMM）将文本推理与生成视图交替进行的方法，可能出现场景几何失真或无法揭示必要空间关系的问题，尤其当相关证据分散于多个输入视角时更为明显。为克服这一局限，作者提出了一种几何锚定的推理范式，将渐进式场景融合与任务自适应的视角想象相结合：模型将互补观测整合为融合场景视图，并以先前生成的融合视图作为后续融合步骤的上下文；当问题需要特定视角时，模型利用已积累的场景上下文想象出该角度的目标视图，并将这些视觉状态与文本规划和解释交替进行以推导出答案。为使模型内化该范式，作者通过一条流水线构建了约3.1万条交错推理轨迹，该流水线规划任务相关的相机位姿，并利用重建的三维几何来引导视图合成与候选视图验证。在这些轨迹上微调后，BAGEL-7B-MoT在多个空间推理基准上取得了47.9的平均准确率，相较最强基线实现了18.9的相对提升，证明了所提范式在多视角空间推理中的有效性。

---

## 481. Modular OCR Using Web Scraping Data

**arXiv ID:** 2612.24110 | [PDF](https://arxiv.org/pdf/2612.24110v1)

**作者:** Guy Gisfan `[一作]` (Bar-Ilan University), Nathan S. Netanyahu `[通讯]` (Bar-Ilan University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Object Detection` `Computational Efficiency` `Data-Centric Learning` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了传统模块化光学字符识别（OCR）流水线在鲁棒性、准确性和资源效率方面能否与大型视觉语言模型（LVLMs）相媲美或超越后者。作者提出利用网络生成的数据集——特别是经过智能增广的网站截图——来训练模块化OCR系统，从而充分利用网络上丰富的版式、风格和语言变化多样性。该方法的一个关键区别在于，为模块化OCR训练获取网站截图需要精确的词级定位以训练词检测模型，这与许多端到端训练以提取完整文本的LVLMs不同。实验评估表明，尽管训练数据来自面向开发者的网站设计模板而非真实公共网站，模块化OCR流水线仍取得了与最先进的基于LVLM的模型相竞争甚至更优的结果，在含噪声和图像失真的场景中表现尤为突出，同时在训练和推理阶段所需的计算资源更少。这些发现凸显了模块化OCR系统在多样化且资源受限场景中的持续重要性，表明尽管LVLMs在广泛的通用任务上具有优势，但对于OCR这一特定任务而言并无必要使用它们，模块化流水线在效率和性能方面均表现出色。

---

## 482. SIGHT-Bench: Diagnosing Reference-Frame Consistency and Global Spatial Reasoning in Multimodal Models

**arXiv ID:** 2612.24114 | [PDF](https://arxiv.org/pdf/2612.24114v1)

**作者:** Xinhao Xu `[一作]` (Inner Mongolia Normal University), Haiwen Diao `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Chain-of-Thought` `Image` `Multimodality` `Benchmark`

本文提出了SIGHT-Bench，这是一个用于探究多模态模型空间智能的基准测试，其采用高处户外观测场景：相机固定于同一原点而仅改变观察方向，因此图像外观与坐标发生变化，但静态场景关系保持不变，从而排除了相机平移带来的混淆因素。该基准包含来自400个相机的2,688张图像，以及1,000道经独立验证的四选题，涵盖5个维度和12个子任务。对37个多模态大语言模型与5名人类参与者的评测揭示出显著的能力不对称性：表现领先的模型在“世界坐标系运动”任务上达到98.5%的准确率，而在“相对位置”任务上仅为20.9%，表明近乎完美的运动推理能力与薄弱的位置判断能力并存。推理阶段的增强方法同样带来选择性收益——“世界坐标系运动”占GPT-5.5净思考增益的78.6%，而基于SpatialClaw的推理在不引入外部感知模块的情况下虽提升了运动准确率，却在两种被评测的主干模型上降低了视角与拓扑准确率。通过将互补的空间需求纳入统一的观测设置，SIGHT-Bench揭示了强能力与持续存在的弱点在何处并存，以及额外推理在哪些方面仅能改善特定的空间能力。

---

## 483. Learning to Understand Specified 3D Coordinate Systems for Spatial Reasoning and Action

**arXiv ID:** 2612.24106 | [PDF](https://arxiv.org/pdf/2612.24106v1)

**作者:** Xueying Jiang `[一作]` (Nanyang Technological University), Ran Xu `[通讯]` (DAMO Academy, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Multimodality` `Text` `Benchmark`

本工作聚焦于一个关键挑战：模型缺乏对指定三维坐标系的可靠理解，难以据此进行空间推理与动作执行，而相同的物理关系和运动在不同坐标系下可能具有不同的表示。作者的经验研究表明，正确的自然语言描述并不能保证基于坐标的方向判断正确，且同一物理操作任务的成功与否可能取决于所采用的坐标系。更广泛的评估揭示出开源模型与专有模型之间存在显著差距，而数值预测和Push-T操作等任务对两者而言仍具挑战性。为系统性地评估并提升坐标理解能力，本文提出了3DCoordBench基准，涵盖多项选择空间问题、平移与旋转的数值预测以及Push-T任务上的机器人操作，涉及不同的坐标约定以及扰动变体，促使模型在生成几何答案和操作动作时遵循指定坐标系。作者还设计了一套结合监督微调与自定义奖励强化学习的训练流程，以提升模型在指定坐标系下的鲁棒性，实验结果表明该方法在空间关系识别、平移与旋转估计以及指定坐标系下的目标导向物体操作等方面均取得了改进。

---

## 484. SolarJEPA: Multimodal Self-Supervision for Solar Forecasting with Transition Alignment

**arXiv ID:** 2612.24096 | [PDF](https://arxiv.org/pdf/2612.24096v1)

**作者:** Mengqi Han `[一作]`, Bo Yang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Contrastive Learning` `Multimodality` `Image` `Time Series` `Benchmark`

本文研究了短期太阳预测所面临的挑战，该任务需要理解云团动态如何影响辐照度和光伏功率的后续变化。现有多模态自监督学习方法往往侧重于视觉重建或同时刻的模态一致性，而非未来的太阳状态演变，且云团演变与太阳响应之间的可变延迟会在固定时间对应关系下引入监督噪声。为克服这些局限，作者提出了SolarJEPA（太阳联合嵌入预测架构），这是一种多模态预测框架，它以云团动态为条件进行潜在预测，并将云团表征与后续太阳状态演变进行联合对齐，从而引导视觉学习关注与未来太阳变化相关的云团运动。此外，一种时间加权对齐目标函数通过纳入邻近的云团与演变配对样本来缓解因时间对应关系不确定而产生的监督噪声。在三个基准数据集上的实验表明，SolarJEPA在全模态预测、缺失输入预测以及跨站点迁移方面均具有优势。

---

## 485. Cross-Vehicle Benchmarking of Lateral Path-Tracking Controllers for Autonomous Driving: Tracking Accuracy, Steering Oscillation, and Computational Feasibility

**arXiv ID:** 2612.24035 | [PDF](https://arxiv.org/pdf/2612.24035v1)

**作者:** Le Yuan `[一作]` (Technical University of Munich), Alois Knoll `[通讯]` (Technical University of Munich)

**关键词:** `Robotics` `Autonomous Driving` `Computational Efficiency` `Robotic Intelligence` `Benchmark`

本研究将横向路径跟踪视为具身智能中的一项底层控制任务，提出了一个基于 Unity 引擎并采用 NWH 车辆物理模块构建的仿真基准平台，该平台复现了十种源自文献的控制器，并在涵盖一辆皮卡和一辆跑车、七条参考路线以及 30 至 120 km/h 四种目标车速的 1680 次试验中对它们进行了评估。评估指标包括路线完成率、跟踪精度、转向振荡以及控制器计算时间。结果显示，皮卡完成了 60.5% 的试验，而跑车完成了 95.0%，其中有两个控制器在两种车型上均完成了全部试验。在已完成的试验中，部分试验表现出明显的转向振荡，或控制器单次调用的第 95 百分位耗时超出 50 ms 的时间预算，这凸显了在评估控制器时必须结合其具体的车辆配置与运行工况的重要性。

---

## 486. Everyone's a Director: A Trip to the Moon, recreated by 4.8 Million Votes

**arXiv ID:** 2612.24058 | [PDF](https://arxiv.org/pdf/2612.24058v1)

**作者:** Mehul Agarwal `[一作]` (Koyal AI Inc.), Jean Oh `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Diffusion model` `Image` `Video` `Text` `Benchmark`

本文呈现了对乔治·梅里爱1902年影片《月球旅行记》的重新创作，将其转化为两部完整的短片，其中每一项美学决策都交由通过FilmArena收集的人类偏好排名来决定。FilmArena是一个面向特定任务的实时偏好排行榜，已收集超过480万次盲测成对投票，用于对24项制作任务中的55个生成式图像与视频模型进行排名。对于该影片的十四个布景画面（tableaux），系统由一个分类器判定所需的镜头类型，随后由排行榜选出最适合生成该镜头的模型。影片的第一版使用每项任务中排名最高的视频模型，对人类摆拍的参考帧进行动画化处理；而第二版则不提供任何参考图像，完全依靠语言描述，通过按排名选出的图像与视频模型重建每一处布景、角色与运动。该项目展示了一种新颖的流程：大规模匿名的大众偏好直接驱动创意生产决策，每一个镜头背后的模型都由数百万投票者选出，而他们并未意识到自己实际上正在执导一部电影。

---

## 487. KernelRank: Benchmarking LLM Kernel Optimization for RSI Infrastructure across GPU, PPU, and NPU

**arXiv ID:** 2612.24105 | [PDF](https://arxiv.org/pdf/2612.24105v1)

**作者:** Yuheng Si `[一作]` (Zhejiang University), Yu Li `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `AI Code Assistant` `Transformer` `Large Language Model` `Image` `Video` `Text` `Benchmark`

随着人工智能工作负载在算力需求上的不断增长，加速性能关键算子可以降低整体延迟，而大语言模型（LLM）能够利用硬件反馈，在不同加速器上迭代优化内核实现。然而，现有基准测试难以揭示在统一评测协议下，LLM 在多样化硬件平台上优化此类算子的实际效果。为填补这一空白，作者提出了 KernelRank——一个用于评估 LLM 如何通过递归自我改进（RSI）优化内核的综合性基准，以及 Hotspot-20——一套包含 20 个内核优化任务、114 个测试用例的任务集，覆盖语言、图像和视频工作负载。作者在 NVIDIA GPU、真武 810E 和昇腾 950PR 上对八个 LLM 进行了评测，每条搜索轨迹计入 80 个候选评估；对于每次产生有效候选的搜索，均将最快的合格实现与设备本地 PyTorch eager 模式进行独立的重新测试。结果显示，不同平台上的优化难度存在显著差异，模型在昇腾平台上面临的挑战最大；在全部三个平台上，来自语言模型的算子所获得的平均延迟节省均高于图像和视频模型的算子。最大的性能提升出现在搜索早期阶段；在昇腾平台上，模型 A 在每任务 100 万和 700 万报告 token 两个指标上均处于领先，而模型 N 在 80 个候选评估后领先，并以 57.83 分（满分 100 分）位居跨平台排行榜首位，不过模型 A 仅用约模型 N 预估 API 成本的 40% 就取得了相当的整体加速效果。这些发现凸显了跨硬件平台同时评估性能收益及其所需资源的重要性。

---

## 488. STEP-NC edge-cloud manufacturing system featuring real-time workingstep navigation for tool breakage monitoring

**arXiv ID:** 2612.24095 | [PDF](https://arxiv.org/pdf/2612.24095v1)

**作者:** Mingkang Zhang `[一作]` (Beihang University), Gang Zhao `[通讯]` (Beihang University)

**关键词:** `Computational Engineering, Finance, and Science` `Anomaly Detection` `Time Series` `Sequential`

商用数值控制器不会上报工艺方案中当前正在执行的工作步骤，因此仅依靠信号观测的加工监视系统无法区分刀具破损与计划内的参数变更。本文研究了边云制造环境下的刀具破损监测问题，其中STEP-NC工艺方案可与机床同时获取；方法将该方案转换为刀具路径图，其图元携带各自的工作步骤、加工操作和刀具信息。三维R树用于检索各刀具位置附近的图元，在线隐马尔可夫模型则从位置序列中推断当前运行的工作步骤；随后由该工作步骤的加工类型选择被监测信号（铣削采用振动、钻孔采用控制器主轴负载），并提供正常参考值以及计划进给量和主轴转速，从而使破损检测成为一个单侧检验，用以区分切削丧失与计划内的参数变更。在车间实测数据上，该导航方法与控制器推导的工作步骤分组在97.84%的帧上一致，与精加工工作步骤锚点的吻合率达99.13%。该检验在更激进的加工参数下未产生误报，并通过主轴负载检出了全部三次钻头断裂；基于振动时，采用刀具级参考检出了两次立铣刀断裂，而采用工作步骤级参考仅检出一次。作者还报告称，学习式异常检测器主要是在接收到导航提供的上下文信息时才对应答切削丧失有效。

---

## 489. Magnifier3R: A Feed-Forward 3R Framework for Ultra High-Resolution Aerial Imagery

**arXiv ID:** 2612.24119 | [PDF](https://arxiv.org/pdf/2612.24119v1)

**作者:** Liyuan Lou `[一作]` (Wuhan University), Zongqian Zhan `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Computational Efficiency` `Transformer` `Supervised Fine-Tuning` `Image` `Benchmark`

前馈式三维重建（3R）模型可在单次前向传播中推断三维场景几何与相机位姿，但将其应用于超高分辨率（UHR）影像（如14K–20K的航拍图像）时，通常需要进行大幅下采样，从而丢失锐利边界、细长结构等细尺度视觉线索。为解决这一问题，本文提出Magnifier3R，一种分块式前馈3R框架，它自适应地将每幅UHR影像划分为局部图块，并配以降采样后的全局上下文视图，通过分块交替注意力机制（TWAA）处理词元（token），在实现细粒度结构细化的同时保持跨视图的几何一致性。该方法在冻结编码器与稠密预测头的基础上，采用LoRA注意力适配与针对性的相机头微调，随后将各图块的预测结果融合为原生分辨率的几何结果。在四个UHR航拍基准数据集（Toronto、Vaihingen、Dortmund和Austria）上的评估表明，Magnifier3R取得了当前最优性能：在Austria上将深度绝对相对误差（AbsRel）降低了22.9%，在Toronto上将点图完整性误差降低了21.1%，并在Vaihingen上将位姿AUC@1°从30.00%提升至50.00%。

---

## 490. PanoTVP: Panorama-Aware Text-Visual Prompt Collaboration for Open Panoramic Segmentation

**arXiv ID:** 2612.24028 | [PDF](https://arxiv.org/pdf/2612.24028v1)

**作者:** Yitao Zhu `[一作]` (Hangzhou Dianzi University), Shaowei Jiang `[通讯]` (Hangzhou Dianzi University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Data Synthesis` `Transformer` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality`

开放全景分割（Open Panoramic Segmentation, OPS）指在带标注的针孔相机图像上训练模型，并在开放目标词表条件下对全景场景进行评估。现有方法主要将视觉特征适配到随纬度变化的等距柱状投影（ERP）畸变，但在掩膜分类阶段主要依赖类别名称文本提示，未能充分利用局部源区域的表观线索。直接迁移源自针孔图像的视觉提示是无效的，因为此类提示无法刻画ERP畸变，且在源词表与目标词表不一致时可能引入源类别偏置。为解决上述问题，本文提出PanoTVP，一个仅使用源域数据的全景感知文本-视觉提示协同框架。其核心的文本-视觉提示协同（TVPC）模块利用冻结的目标类别文本嵌入检索源区域视觉证据，并通过兼容性门控的有界残差将其融入掩膜分类logits，从而在保留基于文本的开放词表识别能力的同时增强分类。此外，多纬度全景畸变合成（ML-PDS）生成相匹配的类全景视图，用于分割训练与提示库构建；畸变一致性提示适配（DCPA）则在原始视图与畸变视图之间强制实现结构层面、提示层面和语义层面的一致性。PanoTVP被描述为首个将文本-视觉提示协同引入OPS的框架。在Stanford2D3D、DensePASS和Matterport3D上的实验表明，该方法相较OOOPS平均提升mIoU 2.40个点，平均开放词表mIoU达到48.65。

---

## 491. Smartphone-Based Detection of Abnormal Lung Sounds Using Domain-Adaptive Deep Learning

**arXiv ID:** 2612.24084 | [PDF](https://arxiv.org/pdf/2612.24084v1)

**作者:** Seunggyu Jeong `[一作]` (Seoul National University of Science and Technology), Seong-Eun Kim `[通讯]` (Seoul National University of Science and Technology)

**关键词:** `Sound` `Classification` `Domain Adaptation` `Anomaly Detection` `Transformer` `Audio` `Biomedical Data`

本研究聚焦于利用消费级智能手机麦克风检测异常肺部声音所面临的挑战：智能手机虽已普遍普及，但其声学特性与医用电子听诊器存在差异，且智能手机录音的标注数据稀缺。研究者共招募了611名儿科患者，其中147名提供了电子听诊器与智能手机同步配对录音，可用于直接分析不同设备间的频谱偏移；另有48名患者仅在另一站点通过智能手机录音，构成独立的外部验证队列。他们提出了一种域自适应深度学习框架，将面向智能手机的专用预处理流程与嵌入音频频谱图变换器中的方向性MixStyle模块相结合，从而把在听诊器数据上训练的特征迁移适配至智能手机域。该框架在主数据集上取得了0.911的AUROC，在仅含智能手机录音的外部队列上取得0.862的AUROC，始终优于仅在智能手机录音上训练的模型。这些结果表明，通过域自适应将听诊器数据与智能手机数据相结合，可实现基于智能手机的异常肺部声音准确检测，为可扩展、低成本的居家远程呼吸系统监测确立了经过验证的技术路径。

---

## 492. From Visual Priors to Actions: Vision-First Language-Conditioned Manipulation

**arXiv ID:** 2612.24082 | [PDF](https://arxiv.org/pdf/2612.24082v1)

**作者:** Zijian Song `[一作]` (Sun Yat-sen University), Guangrun Wang `[通讯]` (Sun Yat-sen University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Mixture of Experts` `Image` `Text` `Multimodality` `Benchmark`

视觉-语言-动作（VLA）模型将语言指令、视觉观测与机器人动作联系起来，但可靠的操作仍依赖于能够保留细粒度物体结构与空间关系的表征。本工作研究了一种以视觉为先、以语言为条件的策略：其中预训练的视觉Transformer（ViT）充当主要的策略工作空间，而语言提供任务层面的条件信息；该设计以DINO-v3与PE-Spatial加以实例化，二者分别提供稠密对应特征与具有空间结构的视觉特征；标准的混合专家式Transformer（Mixture-of-Transformers）机制使两个视觉骨干网络能够沿深度方向交换信息，并通过分层动作读出模块将其视觉表征转换为连续动作块。在无需任何大规模机器人动作或具身预训练的情况下，该策略在LIBERO上取得96.95%的平均成功率，在完整的LIBERO-Plus基准上取得68.3%的总体成功率；在RoboTwin前12个任务的单任务训练设置下，其干净场景成功率为69.25%，随机化场景成功率为26.75%。在Franka真实机器人平台上，它在五项任务及测试的分布外场景变化中取得73.64%的平均成功率，优于在相同示教数据上微调的两种基线方法。作者认为这些结果支持将预训练视觉表征作为语言条件物理操作的强有力策略工作空间，同时指出在语言扰动条件下以及更广泛的多任务评估中仍存在的差距，明确了形成完整鲁棒性结论所需的下一步证据。

---

## 493. Beyond Structural Preservation: Semantic Representation Alignment for Adversarially Robust Diffusion Image Editing

**arXiv ID:** 2612.24065 | [PDF](https://arxiv.org/pdf/2612.24065v1)

**作者:** Zhenbang Peng `[一作]` (Beihang University), Zhengxia Zou `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Safty and Privacy` `Adversarial Attack` `Representation Learning` `Diffusion model` `Contrastive Learning` `Image`

基于扩散模型的图像编辑器易受源图像中不可感知对抗扰动的攻击，这些扰动可触发非预期的编辑或生成语义上不合理的内容。作者认为，现有的对抗训练防御方法主要致力于稳定中间特征或输出的结构属性，因而并不充分，因为模型可能在保持特征结构合理的同时，仍然错误地理解物体身份、视觉属性或指令定位——作者将这种失效称为语义漂移（semantic drift）。为解决这一问题，他们提出了语义表征对齐（Semantic Representation Alignment, SRA），一种以鲁棒性为导向的对抗训练方法：该方法利用预训练视觉编码器构建高质量的语义表征空间，将干净条件与对抗条件前向传播所得的扩散中间特征共同投影至该空间，并与参考语义表征进行对齐。实验表明，相较于当前对抗训练基线方法，SRA使基于CLIP的编辑评分平均提升至少22.9%，并使FID和干净图像到扰动图像的LPIPS均降低至少9.1%；此外，一项独立的基于CLIP的诊断实验显示，编辑区域内的投影语义漂移减少了43.8%，直接印证了语义对齐的预期效果。

---

## 494. How Feedback Granularity Shapes Sample Thresholds for Average Precision

**arXiv ID:** 2612.24073 | [PDF](https://arxiv.org/pdf/2612.24073v1)

**作者:** Binhan Luo `[一作]` (National Yang Ming Chiao Tung University), Ching-Wen Ma `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning`

本文研究了日志策略中的反馈粒度如何影响达到给定平均精度（AP）增益所需的样本复杂度，并指出两种保留相同正标签平均数量的策略，在实现同等 AP 提升时仍可能要求不同的样本量。该研究考虑从 ⌊cn⌋ 条独立记录中学习对 n 个项目的排序，其中每条记录揭示其 p 个正标签中均匀随机抽取的、大小为 R ≥ 2 的一个子集。在 p、c 固定且各项目边缘分布相等的条件下，作者证明期望 AP 与最优总体 AP 之比的最小极大值收敛到 b = 2/(p+1)；当 c ≤ 1/E[R(R−1)] 时，超出 b 的部分以 1/log n 的阶衰减，而在高于该阈值的区域则以更慢的速率 log log log n / log log n 衰减。在后一情形下，一种确定性多项式时间搜索策略——在相邻的排名区间内放置规模各异且密集的分组——可保证 Ω((log n)^{−1/3}) 的超出量，并且当允许的边缘偏差 d 变化时，也推导出了相匹配的统计界。此外，对于任意固定的 d > 0 和任意固定的 c > 0，通过对每条记录均匀采样一个正标签所得到的计数，能够达到相对于 b/(1+d) 的最优超出率。

---

## 495. HAVABench: A Fine-Grained Benchmark for Human-Centric Joint Audio-Video Generation

**arXiv ID:** 2612.24081 | [PDF](https://arxiv.org/pdf/2612.24081v1)

**作者:** Zijin Zhou `[一作]` (Shanghai Innovation Institute), Pengfei Liu `[通讯]` (Shanghai Innovation Institute)

**关键词:** `Multimedia` `Generation` `Data-Centric Learning` `Explainability and Interpretability` `Transformer` `Prompt Engineering` `Vision Language Model` `Video` `Audio` `Text` `Multimodality` `Benchmark`

近年来，音视频联合生成取得了显著进展，使模型能够生成包含语音、环境音效及同步动作的人物中心视频，但现有基准往往诊断覆盖范围有限，因为其评估维度受限于可用的自动评估指标，且来自专用评估器的标量输出提供的细节不足以区分具体的生成失败类型。为解决这一问题，作者提出了HAVABench——一个以失败为导向、以指标为先导的人物中心音视频生成诊断基准。在该基准中，人类专家首先识别反复出现的失败模式，并将其组织为六个模态层级维度，涵盖20项细粒度指标，每项指标均定义了能力目标以及针对生成视频的判定依据。基于这些定义，作者设计了生成提示词、评估问题和评估器调用路径，构建了超过1,300个视频案例，并采用专家约束下的自动研究流程，在不改动专家所定义指标的前提下，针对开发用生成器迭代优化提示词和指标专属问题。该基准强制实行模态隔离评估——音频指标仅使用音频、视频指标使用消音视频、跨模态指标同时使用两者——并同时利用多模态大语言模型给出评分与解释，以及利用专用模型进行互补测量。在多个代表性生成器上的实验揭示出各异的失败特征以及依赖具体指标的排序变化，这些是聚合分数无法捕捉的，从而证明了该基准能够暴露原本会被掩盖的生成缺陷。

---

## 496. Obliviousness is Bliss

**arXiv ID:** 2612.24123 | [PDF](https://arxiv.org/pdf/2612.24123v1)

**作者:** Keting Chen `[一作]` (Cornell University), Hakim Weatherspoon `[通讯]` (Cornell University)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization`

随着AI模型规模扩展至近万亿参数，分布式训练日益受限于通信瓶颈，每个加速器需要太比特级的带宽。电路交换已成为满足这些需求的一种成本可行方案，但现有设计需针对特定工作负载配置电路，并受限于每个加速器可用的电路数量，从而产生显著的优化开销。作者采取了相反的立场，首次对无感知可重构网络（ORN）进行了系统性评估，该类网络按照固定的、与工作负载无关的电路调度方案循环运行。通过对若干近期模型训练过程的包级仿真，作者表明，采用两跳Valiant负载均衡的轮询电路调度方案，即便对流量完全无感知，其性能也能与针对工作负载优化的设计相当甚至更优。基于实际验证的微秒级电路重配置延迟，该设计在成本效率上优于传统的分组交换网络和现有的电路交换网络设计。作者还建立了一个性能模型来解释这些结果，并突出了与现有设计相比的关键优势和瓶颈，证明了一种简单的无感知可重构网络可以作为复杂的、针对工作负载定制方案的高效且可部署的替代方案。

---

## 497. A Shared Vocabulary for Latent Thoughts: Training-Free Cross-Model Transfer of Intermediate Representations via Jacobian-Lens Directions

**arXiv ID:** 2612.24054 | [PDF](https://arxiv.org/pdf/2612.24054v1)

**作者:** Julian Serdyuk `[一作]` (Lomonosov Moscow State University), Roman Ischenko `[通讯]` (Lomonosov Moscow State University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Knowledge Distillation` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文考察一个语言模型能否提供一个中间实体，供另一个模型用来回答不同的问题，并提出了一种无需训练的跨模型迁移机制：该机制利用 Jacobian-lens（J-lens）方向，将源模型的激活表示在固定的国家名称词典上，并在不拟合任何跨模型映射的情况下，替换接收模型最后一个提示位置上的相应系数。在两个模型初始都能正确回答的合成双跳问题上，来自四个模型家族的 16 组有向模型对中，接收模型有 23%–48% 的情况会转向源国家的属性，而随机基至多只有 1.35%，这证实了 J-lens 方向携带了有意义的可迁移信号。当两个问题询问不同属性时，六组模型对中有 21%–35% 的情况迁移成功；对词语对应关系进行置换后，答案会转向被赋予源系数的国家，表明该效应由词典对齐所驱动。在开发集国家上分别为每种方法选择层和缩放比例后，在留出集上，J-lens 迁移在 16 组模型对中的 15 组优于 logit-lens 迁移，另有一组持平。在 Compositional Celebrities 数据集上，始终从较大模型迁移 J 坐标可使接收模型的下一词元得分在五组模型对上提升 3.2–6.2 个百分点，不过 logit-lens 坐标带来相近的增益，而文本提示通常帮助更大。作者指出，最清晰的证据涉及双跳问题中的具名国家，并且他们未发现算术类中间量或把 J 空间作为蒸馏目标相对于标准蒸馏的优势。

---

## 498. Redescription of Spatial Representations for Reinforcement Learning

**arXiv ID:** 2612.24115 | [PDF](https://arxiv.org/pdf/2612.24115v1)

**作者:** Oriane Demandolx `[一作]`, Beno{î}t Girard `[通讯]`

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Representation Learning` `Computational Efficiency` `Optimization` `Reinforcement Learning` `World Model` `Sequential`

本文研究了在连续、具有空间结构的环境中，基于离散模型的强化学习所面临的状态空间表示难题：过于粗糙的表示可能掩盖重要的局部差异，而过于精细的表示则会带来过高的学习与规划开销。作者提出了一种自适应的状态空间重描述机制，智能体在其中维护一个多尺度四叉树，利用奖励率证据在需要更精细细节处划分单元、在不需要处合并单元，并在每次划分发生变化时通过均匀转移的方式将已学到的非终止状态转移计数重新分配到新的状态上。在主实验中，作者将该自适应智能体与从粗到细的一系列固定网格在固定奖励条件和奖励位置迁移条件下进行了比较（总行进距离保持恒定），结果显示在每种奖励条件下的全部20次匹配运行中，自适应智能体所获得的奖励均高于每一种固定网格。另外的受控测量表明，自适应智能体的每米中位回合计算时间低于两个最精细的固定网格，同时其活跃状态数量少于最精细的网格，并且在奖励位置迁移后，细化区域会向新的目标位置转移。补充性的逆温度扫描实验进一步考察了奖励累积、计算开销与划分稳定性之间的权衡。总体而言，这些发现支持了在所测试的导航任务中局部自适应调整空间分辨率的价值。

---

## 499. Strike and Release: Proximity-Guided Transient-Contact Control for Robotic Percussion

**arXiv ID:** 2612.24042 | [PDF](https://arxiv.org/pdf/2612.24042v1)

**作者:** Hongyi Yang `[一作]` (ShanghaiTech University), Chenxi Xiao `[通讯]` (ShanghaiTech University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Time Series` `Sequential`

机器人打击乐需要在精确的时间点完成敲击并迅速回弹击槌，以产生清晰、可重复的音色，但现有策略存在局限：基于接触反馈的方法只能在撞击发生后才启动回弹，因而受传感与驱动延迟的影响；而固定关节位置触发方式则对标定误差、跟踪误差以及机器人与乐器之间相对几何关系的变化较为敏感。针对这些问题，作者提出了一种邻近引导的瞬态接触框架：在腕部安装飞行时间（time-of-flight）传感器监测最后的接近过程，并在接触前生成触发事件以反转末端关节的速度指令，使残余动量完成击打，同时由关节空间阻抗控制来适应撞击和几何不确定性。此外，进一步采用最小加加速度（minimum-jerk）插值，实现从一次敲击的终端位姿到下一次敲击预备位姿的平滑过渡。在Franka Research 3机器人上进行的评估包含五段多音符序列、共1,580次指令敲击，结果表明，与固定关节位置触发基线相比，所提方法将总体敲击成功率从74.18%提升至97.34%；在122组配对过渡中，最小加加速度插值将终端关节速度均方根的中位数从0.1553 rad/s降至0.0049 rad/s。作者据此认为，接触前的邻近触发为重复性瞬态接触打击乐演奏提供了一种有效的执行基元。

---

## 500. RIVEL: Target-Rival Contrast for Open-Vocabulary Audio-Visual Event Localization

**arXiv ID:** 2612.24100 | [PDF](https://arxiv.org/pdf/2612.24100v1)

**作者:** Seunggyu Jeong `[一作]` (Seoul National University of Science and Technology), Seong-Eun Kim `[通讯]` (Seoul National University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Classification` `Representation Learning` `Contrastive Learning` `Retrieval-Augmented Generation` `Video` `Audio` `Multimodality` `Benchmark`

开放词汇视听事件定位（OV-AVEL）任务旨在识别可听且可见的联合事件，其中包括训练阶段未见过的类别。作者提出了RIVEL，一种目标—对手（target-rival）定位方法，它将检索所得目标的片段级证据与高分非目标候选进行对比；一个时序解码器把这一对比映射为标量形式的目标—对手对比分数τ，并据此调整目标与背景的logits。在OV-AVEBench上，RIVEL取得了64.1%的基准平均分，较微调后的ImageBind基线提升了6.3个百分点。一种角色组干预方法（交换目标与对手的证据组及其角色特征）会使76.7±4.4%的前景片段的τ符号由正翻转为负，表明该方法对角色分配具有敏感性。当检索正确时，基于τ符号得到的每视频平均前景真阳性率在已见类别与未见类别之间在±2个百分点的范围内统计上等价，但差距分析显示，检索与目标条件定位二者共同导致了已见—未见之间的差距。将前景存在性的理想（oracle）指示器与在验证集上选定的校准相结合，可将检索准确率从70.9%提升至89.1%的上界，说明前景—背景检测是检索的主要瓶颈。在从OV-AVEBench到AVE的零样本迁移中，RIVEL取得了64.4±0.5%的准确率。

---

## 501. Binary and Majority Consensus with Programmable Matter

**arXiv ID:** 2612.24063 | [PDF](https://arxiv.org/pdf/2612.24063v1)

**作者:** Giuseppe Antonio Di Luna `[一作]` (Sapienza University of Rome), Francesco Piselli `[通讯]` (Sapienza University of Rome)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization`

本文研究了SILBOT模型下可编程物质中的共识问题，既讨论了二元共识（即粒子必须就两个初始值之一达成一致），也讨论了两种取值上的多数共识（即粒子必须收敛到初始时占多数的取值）。作者特别关注静默终止（quiescently terminating）算法，在这类算法中每个粒子都能在本地检测到终止，并在终止后停止进一步行动；这一性质被认为对于与后续分布式任务的可组合性尤为重要。对于能够改变自身颜色但无法观测颜色的粒子，作者证明了当可用颜色数少于四种时，静默终止的二元共识是不可解的。随后，他们给出了一个颜色最优的静默终止二元共识算法，该算法恰好使用四种颜色，并在最优的轮次（epoch）数内终止，其中一轮被定义为每个粒子至少完成一次激活周期的最小时间窗口。此外，作者还给出了一个仅使用常数种颜色的算法，使SILBOT粒子能够求解多数共识问题。

---

## 502. From mentoring to co-creation: research visions for trustworthy data \&amp; AI pipelines from the ADBIS 2025 doctoral consortium school

**arXiv ID:** 2612.24091 | [PDF](https://arxiv.org/pdf/2612.24091v1)

**作者:** Luis Filipe Campos Cardoso `[一作]` (University of Brasilia), Genoveva Vargas-Solar `[通讯]` (CNRS)

**关键词:** `Artificial Intelligence` `Federated Learning` `Data-Centric Learning` `Anomaly Detection` `Agentic AI` `Biomedical Data` `Time Series` `Review/Survey Paper`

本文介绍了ADBIS 2025博士论坛学校（Doctoral Consortium School, DCS）——一种以导师支持、协作导向为特色的新型形式，它通过集体问题框定、跨学科交流与社群建设，对传统博士论坛模式进行了重新思考。DCS方法学支持围绕参与者共同确定的主题，敏捷地识别具有时效性的研究挑战并共同构建研究提案；其结构化的分组工作使参与者得以统一术语体系、揭示方法论层面的隐含假设、协商不同观点并形成共享的研究愿景。由DCS产生的主要贡献包括该协作方法学本身、面向统一语义的时序多源处理框架（TEMPUS）、一种偏差感知的临床数据错误检测智能体，以及一种面向策略感知的联邦学习治理层。这些贡献共同推动了一种将可信数据与人工智能系统视为可审计的社会技术流水线的观点，该流水线融合了数据质量、公平性、隐私、人类监督与治理等要素。DCS还表明，在一个在所属机构、学科与教育背景、在读阶段、工作文化、性别以及科研经验等方面具有交叉性与多维度多样性的群体中，共同构建研究是可行的。

---

## 503. HexaMSH: a Gmsh-based tool for semi-automatic structured hexahedral meshing of CAD models

**arXiv ID:** 2612.24051 | [PDF](https://arxiv.org/pdf/2612.24051v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Mesh` `Physics Related`

针对任意CAD模型完全自动生成全六面体网格仍是一个尚未解决的问题，然而许多有限元分析仍然需要结构化或准结构化的六面体网格，例如近不可压缩材料、由单元坐标系承载的材料方向、需要控制自由度数目的大型模型，以及便于重复后处理的标准化网格。目前的工业实践仍依赖人工多块体（multiblock）策略。作者提出了HexaMSH，一款基于Gmsh API及其图形界面的开源Python工具，可辅助工程师将任意CAD几何转换为协调一致的结构化六面体网格。该工具将仅作用于边界曲面的CAD简化（defeaturing）操作、一组用于将几何划分为六面体块的投影、分割与合并操作、通过Gmsh对这些块进行的自动超代数（transfinite）网格划分，以及一个记录每一步操作并可对具有相同拓扑的任意几何重新执行的回放脚本结合起来。作者报告称，HexaMSH所需的人工时间大致相当于同类商业工具，同时具备开源、可脚本化和为协作而设计的优势。

---

## 504. Certified Capability Identification in Controlled Probabilistic Automata

**arXiv ID:** 2612.24038 | [PDF](https://arxiv.org/pdf/2612.24038v1)

**作者:** Armita Kazeminajafabadi `[一作]` (Northeastern University), Mahdi Imani `[通讯]` (Northeastern University)

**关键词:** `Artificial Intelligence` `Optimization` `Anomaly Detection` `Graph`

本文研究在标准主动测试所忽略的现实约束下，通过探测识别系统隐藏主动性质的问题，例如探测手段只有在先前行动确立之后才可获得，且探测会不可逆地破坏后续决策所需的证据。分析聚焦于在单次实现运行中通过行动间关系进行识别，而非依赖可自由重复的查询，并指出尽管某一策略所获取的信息在期望意义上可以无限增长，但在任何单次运行中所需的证据却可能始终无法获得。作者使用一个受控概率自动机来刻画智能体的知识状态，并作出三项贡献：一是在任意策略下以给定错误率宣告目标性质的停止规则；二是完成性分析，表明正的每运行证据率足以支持决策，而互斥的不可逆分支可能使所有策略都无法达到该证据率；三是将最坏情形下的探测规划表述为关于自动机节点—边访问计数的线性规划，并通过滚动时域规划器进行近似求解。在一项合成网络防御任务上，该滚动时域规划器以更少的探测次数识别出主动能力，并能在目标性质发生变化时自适应调整。

---

## 505. Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry

**arXiv ID:** 2612.24033 | [PDF](https://arxiv.org/pdf/2612.24033v1)

**作者:** Tobias Steinbrecher `[一作]` (ETH Zurich), Fanny Yang `[通讯]` (ETH Zurich)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

基于可验证奖励的强化学习（RLVR）在数学、代码等验证成本较低的领域中对大语言模型的训练已被证明是有效的，但将其扩展到需要不完美验证器（如LLM作为裁判）的领域时，会引入奖励劫持（reward hacking）的风险，即模型利用验证器的错误而非真正解决任务。作者研究的核心问题是：在投入昂贵的RLVR训练之前，如何预测验证器错误对下游任务性能的影响。他们在理论上证明，当验证器错误具有系统性时，以往依赖混淆矩阵统计量（如Youden指数）的方法即使对于简单的对数线性策略也是不足的。为克服这一局限，他们提出将策略的梯度几何信息纳入预测，具体做法是利用采样生成的样本近似基础策略的切核（tangent kernel），随后复用该核高效模拟线性化RLVR动力学以遍历大量候选验证器，并将所有模拟策略在同一真实标签下进行低成本基准评测。对于参数量不超过8B的模型，作者表明这种线性化模拟在许多场景下已能改善任务性能预测，为梯度几何是预判奖励劫持的一种有价值信号提供了初步证据。

---

## 506. Extracting Task-Specific Submodels from Large Language Models at the Neuron Level

**arXiv ID:** 2612.24055 | [PDF](https://arxiv.org/pdf/2612.24055v1)

**作者:** Jorge García-Carrasco `[一作]` (University of Alicante), Juan Trujillo `[通讯]` (University of Alicante)

**关键词:** `Machine Learning` `Computational Efficiency` `Compression` `Adversarial Attack` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

为单一任务部署完整的大语言模型会浪费算力，而现有的电路提取方法多以整个注意力头或MLP模块为单位进行剔除，其粒度对于实际部署的算力预算而言过于粗糙。本工作将提取粒度细化到单个MLP神经元，采用任务间隔（task-margin）目标函数结合Fisher对角显著性对通道进行打分，通过全局排序确定各层宽度，并在32个迭代步骤中逐步剔除。评估涵盖间接客体识别、多选算术加法、颜色复制和科学问答四类任务，模型包括Llama-3.1-8B、Qwen3-4B和Mistral-7B-v0.3，并在Qwen3.8-27B上进行了27B参数的规模化测试。在Llama-3.1-8B上，删除32个MLP模块中的16个可实现34.85%的FLOPs削减，但准确率降至0.048至0.523之间；而在相同的34.85% FLOPs削减下，神经元级子模型的准确率保持在0.836至1.000之间，且保留父模型95%准确率的最小子模型可节省27.9%至55.8%的FLOPs。任务特异性以自身任务与错误任务校准下的准确率衡量，在算术加法任务上表现较强，但在颜色复制任务上不稳定。在白盒对抗后缀攻击下，相对于父模型的攻击成功率在Llama-3.1-8B上变化为-11.6、+2.4和+3.2个百分点，在Mistral-7B-v0.3上为+1.4至+3.7个百分点，而Qwen3-4B则下降41.9至53.8个百分点（p < 0.001），这一排序无法由干净样本的决策间隔解释。上述结果确立了神经元级提取作为构建独立单任务大语言模型的一种实用方法，同时也表明仅凭干净准确率既不能保证行为隔离，也不能保证可预测的对抗鲁棒性。

---

## 507. Criterion-Level LLM Judging Improves Human Alignment in Enterprise Evaluation

**arXiv ID:** 2612.24087 | [PDF](https://arxiv.org/pdf/2612.24087v1)

**作者:** Adam Niedziałkowski `[一作]` (AGH University of Krakow), Amadeusz Hercog `[通讯]`

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文旨在解决企业采用大语言模型时对可重复、可解释评估方法的需求，聚焦于采用二元标准的"LLM作为评判者"（LLM-as-a-judge）评估方式。作者比较了评判者对同一检查清单进行打分的四种机制：聚合分数（Aggregated-Score）、聚合计数（Aggregated-Count）、批量式（Batched）和逐条标准式（Per-Criterion）。这四种机制均在相同的冻结回答上进行评估，所使用的数据为来自Ocado生产质量门的匿名化专有数据集，包含63个问答对以及由领域专家撰写的182条评判标准；每种机制运行100次，并使用来自不同提供商的两个评判模型——Gemini与Sonnet。

---

## 508. From State Frames to Event Intervals: Anchor-Free 1D and 2D Heart Sound Localization with Partial-Span Auditing, Edge Trade-Offs, and Exploratory Systolic Murmur Probing

**arXiv ID:** 2612.24056 | [PDF](https://arxiv.org/pdf/2612.24056v1)

**作者:** Aolin Zhou `[一作]` (Guangzhou Nanfang College), Hanyu Deng `[通讯]` (Guangzhou Nanfang College)

**关键词:** `Sound` `Object Detection` `Classification` `Anomaly Detection` `Computational Efficiency` `Convolutional Neural Network` `Audio` `Biomedical Data` `Time Series` `Electrocardiogram`

本研究旨在解决使用便携式听诊器进行社区筛查时，如何在无同步心电图的独立心音图记录中定位第一心音（S1）和第二心音（S2）的问题。作者指出，传统的逐帧分割方法对离散时间帧独立评分，在严格的交并比阈值（IoU ≥ 0.75）下会丧失边界精度，而临床档案中常见的部分跨度标注则会扭曲对完整记录的评估。为应对这些挑战，作者将心音定位问题建模为单阶段、无锚框的连续区间回归任务，分别在相位对齐的对数梅尔频谱图（2D-MelRes-YOLO）和原始波形（YOLO-1D）上实现，并辅以探索性的收缩期多示例学习探针（MurmurMIL）。在受试者不重叠的CirCor严格并集窗口上，2D-MelRes-YOLO和YOLO-1D-Res的mAP@0.75分别达到0.6449和0.6322，两种模型均显著优于加权、非加权和边界校准的二维分割方法（p < 0.001），作者认为这一优势主要源于回归几何区间中点而非偏移的包络峰值。在PhysioNet/CinC 2016数据集上的模拟部分跨度掩码实验证实，93.7%–95.8%落入未标注区间的检测结果对应于真实存在的隐藏心跳，表明部分跨度标注不会实质性降低检测有效性。在零样本跨中心测试中，2D-MelRes-YOLO在陌生听诊设备上的迁移更为可靠（mAP@0.75 = 0.6303），而原生一维方法则展现出显著的计算优势——乘累加运算量降低7.91倍，单核Jetson Orin ARM平台推理速度提升5.80倍，固有张量内存占用减少4.24倍，同时以0.8788的AUC支持收缩期杂音探测。

---

## 509. NavDATA: Dynamic-Aware Trajectory Augmentation from Action-Free RGB Videos for Navigation Learning

**arXiv ID:** 2612.24029 | [PDF](https://arxiv.org/pdf/2612.24029v1)

**作者:** Jiayi Zeng `[一作]` (Zhejiang University), Jiajun Lv `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Data-Centric Learning` `Data Synthesis` `Safty and Privacy` `Simultaneous Localization and Mapping` `Video` `Sequential`

在动态环境中学习导航可以从大规模互联网RGB视频集中丰富的场景与交互中获益，但视频所记录的相机轨迹反映的是人类的运动方式，未必符合目标机器人的运动学约束，且每个场景仅提供单一示范路径，使其他导航行为未被探索。NavDATA通过利用基于几何的规划器生成多样化且运动学可行的轨迹（该规划器考虑了障碍物的未来运动），从大规模RGB视频中学习动态感知导航策略。该框架从视频历史中重建度量几何并估计障碍物运动，以构建时空占据地图，使规划器能够在动态场景中保持避障的同时，针对多种目标和初始速度生成轨迹；由此获得的大规模、多样化的带时间索引轨迹集合，为因果视觉策略训练提供了丰富数据，而在部署阶段无需重建地图或离线几何规划器。将31.41小时的RGB视频（涵盖多样场景、天气、光照条件和行人交互）转化为137.6万条目标条件轨迹后，NavDATA在NVIDIA Isaac Sim中针对Nova Carter轮式机器人和宇树Go2四足机器人的评估中，在保持相当目标进度的同时提升了轨迹安全性；同时，在AgileX轮式机器人上开展的零样本真实世界实验评估了所训练策略预测行人运动并在动态环境中导航的有效性。

---

## 510. From Label Smoothing to Label Relaxation

**arXiv ID:** 2612.24085 | [PDF](https://arxiv.org/pdf/2612.24085v1)

**作者:** Julian Lienen `[一作]` (Paderborn University), Eyke Hüllermeier `[通讯]` (Paderborn University)

**关键词:** `Machine Learning` `Classification` `Optimization` `Image`

本文研究通过标签平滑对深度学习模型进行正则化，该技巧将确定性的类别标签转化为概率分布（例如，将部分概率质量均匀地分配给所有类别），并使用交叉熵损失针对这些平滑后的目标来训练模型。作者指出，尽管标签平滑相较于未平滑的交叉熵能够提升性能，但使用一个经过平滑却仍然精确的概率分布作为目标在理论上是有问题的，因为它扭曲了目标而非真正地对目标进行松弛。作为替代方案，他们提出了标签松弛（label relaxation），其中目标是一组以上限概率分布表示的概率集合，从而提供了一种真正的松弛，降低了在学习过程中引入不良偏差的风险。该方法导出了一种新的损失函数，作者为其推导出了适用于模型优化的闭式表达式。在图像数据上的实验验证了标签松弛的有效性。

---

## 511. OmniMRExam: A Comprehensive Multimodal Benchmark and a Vision-Language Model for Multi-Sequence MRI Understanding

**arXiv ID:** 2612.24124 | [PDF](https://arxiv.org/pdf/2612.24124v1)

**作者:** Heming Dong `[一作]` (Beihang University), Huidong Xie `[通讯]` (JD Health Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

多序列MRI的联合判读对临床诊断至关重要，然而现有的医学多模态大语言模型及其基准测试主要聚焦于单个三维影像数据或特定解剖区域，跨序列整合能力尚未得到充分评估。为填补这一空白，作者提出了OmniMRExam——一个大规模多中心MRI基准数据集，包含来自15个以上临床中心的4,177次检查、44,140个三维影像数据以及8,500个视觉-语言任务，覆盖七大身体部位的53个解剖区域。利用该基准对25个多模态大语言模型在八个临床维度上进行系统评估后发现，这些模型在定量多序列推理方面存在明显不足，且容易产生幻觉。为克服上述缺陷，作者进一步提出OmniMR，一种原生三维多模态大语言模型，采用空间引导的视觉token合并策略以高效整合不同MRI序列的信息；在封闭式视觉问答任务中，OmniMR较最强基线模型提升5.85个百分点，在全部三项报告生成指标上均取得最高分，同时将每个影像数据的视觉token数量减少75%。代码、模型及基准数据集计划公开发布。

---

## 512. PointDPS: Diffusion Posterior Sampling for Point Cloud Inverse Problems

**arXiv ID:** 2612.24048 | [PDF](https://arxiv.org/pdf/2612.24048v1)

**作者:** Changgyoon Oh `[一作]` (Korea Advanced Institute of Science and Technology), Kuk-Jin Yoon `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Restoration` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Point Cloud`

扩散后验采样通过利用测量似然函数引导预训练的扩散先验来求解逆问题，但这一表述在点云场景下会失效，因为置换不变性以及改变基数（cardinality）的测量过程使得标准的逐元素残差无法良好定义。为克服这一困难，本文提出了PointDPS——一种算子灵活的扩散后验采样框架，用于在显式前向测量算子下求解零样本点云逆问题。该方法引入了两个关键机制：其一是前向-反向解耦的路由策略，在求导过程中将离散选择固定为路由状态，并通过改变基数的算子所保留的坐标来传播以路由为条件的测量梯度；其二是基于能量距离（Energy Distance）的置换不变测量似然，其对测量集的全局吸引作用与预测点之间的自排斥作用共同促使重建结果分布均匀。在ShapeNet和真实扫描数据集USSPA上的实验表明，该方法在多种测量算子下均显著优于现有的零样本逆问题基线方法。

---

## 513. Equitable Partitions under Combinatorial Constraints

**arXiv ID:** 2612.24049 | [PDF](https://arxiv.org/pdf/2612.24049v1)

**作者:** Siddharth Barman `[一作]` `[通讯]` (Indian Institute of Science), Siddharth Barman (Indian Institute of Science)

**关键词:** `Computer Science and Game Theory` `Optimization` `Graph`

本文研究如下问题：将一个规模为 m 的离散基集划分为 n 个等大小的子集，使其同时满足某种组合约束（例如较高的拟阵秩），并且相对于某个集合函数 f 近似公平。作者给出了在组合约束下实现近似公平性的一般性充分条件，其保证适用于利普希茨函数，且这些函数不必是可加的、非负的或单调的。作为中间步骤，他们考虑将基集部分划分为 n 个两两不交、大小相等并满足约束的子集，这些子集的并几乎覆盖整个 E；对于略小于 m/n 的规模参数 s，他们证明：若所有规模为 s 且满足该约束的子集构成的族 F_s 足够大，则其中包含 n 个两两不交的集合，使得在任意给定的利普希茨函数 f 下，这些集合的函数值之差不超过一个 (1+η) 的乘性因子与一个加性项 λ。这些结果被用于在基数约束、拟阵秩约束、图的独立性约束、公平聚类约束以及背包约束下推导出新的公平性保证。在适当的条件下，这种部分划分可以扩充为完整的划分并保持约束成立，此时加性误差至多增大为 λ 的一个 polylog 倍；特别地，对任意秩为 r 的 n-块拟阵，作者建立了将 E 划分为近似公平子集的划分，其中每个子集的秩至少为 r/2。

---

## 514. Frequency-Aware Spatial Alignment for Oriented Object Detection in Remote Sensing Images

**arXiv ID:** 2612.24041 | [PDF](https://arxiv.org/pdf/2612.24041v1)

**作者:** Changyu Gu `[一作]` (Beijing Institute of Technology), Lin Gu `[通讯]` (Tohoku University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Image`

本文研究了遥感图像中有向目标检测所面临的挑战：特征金字塔网络（FPN）在多次下采样后，深层特征中的细粒度目标边界线索被削弱；而将浅层高频特征朴素地注入金字塔，在复杂航空场景中并不可靠，原因在于浅层边界细节与深层语义响应之间存在空间错位，且背景边缘与纹理会产生强高频响应从而造成干扰。针对这些问题，作者提出了频率感知空间对齐模块（FASA），作为FPN的一种插件式增强方法：它首先提取浅层高频细节，并在深层语义的引导下通过可变形小波对齐（Deformable Wavelet Alignment）实现空间对齐；随后应用语义门控（Semantic Gating）抑制缺乏目标级支持的前景无关背景高频响应；最后利用小波引导的特征重建（Wavelet-Guided Feature Reconstruction），由对齐并筛选后的高频分量生成增强后的金字塔特征。在DOTA-v1.0、DOTA-v1.5、DIOR-R和HRSC2016数据集上的实验表明，FASA能够在不同设置下持续提升具有代表性的检测器性能，验证了其作为通用增强模块的有效性。

---

## 515. Realtime-VLA TURBO: Unlocking Faster-than-Demonstration Execution Without Retraining

**arXiv ID:** 2612.24127 | [PDF](https://arxiv.org/pdf/2612.24127v1)

**作者:** Silong Zhang `[一作]` (Dexmal), Yucheng Zhao `[通讯]` (Dexmal)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Vision-Language-Action Model` `Multimodality` `Image` `Sequential`

本文关注的问题是：在执行视觉-语言-动作（VLA）策略时，仅提升推理速度并不能保证真实机器人上的任务完成速度更快。作者提出了 Realtime-VLA TURBO，一个无需针对特定速度进行训练即可加速 VLA 策略物理执行的系统框架。TURBO 通过三项关键机制实现这一目标：利用固定曝光和密集采样来稳定不同速度下的视觉观测；在不改变路点位置与顺序的前提下，依据示教运动的统计特性自适应调整动作块（chunk）的节奏；以及通过前馈控制跟踪带时间戳的参考信号。在真实世界的三支笔抓取放置任务上，TURBO 完成了全部 30 次试验且成功率达 100%，平均耗时 10.88 秒，相比人类示教实现了 2.67 倍加速，相比标称速率的策略执行实现了 2.43 倍加速。

---

## 516. ScatterFoam: Relightable 3D Shape Reconstruction of Translucent Objects with Subsurface Scattering on Voronoi Tessellations

**arXiv ID:** 2612.24039 | [PDF](https://arxiv.org/pdf/2612.24039v1)

**作者:** Yu Fan `[一作]` (Kyushu University), Diego Thomas `[通讯]` (Kyushu University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Gaussian Splatting` `Image` `Mesh` `Physics Related`

本文提出了ScatterFoam，一种基于物理的方法，用于从已知点光源下采集的多视角图像中重建半透明物体并实现重光照。其所要应对的关键挑战在于：半透明外观源于材料内部的光散射，这会使不透明重建方法将散射光误判为几何结构，而神经渲染方法则在不建模光传输、不恢复精确形状的情况下学习外观。ScatterFoam将物体表示为自适应质心沃罗诺伊剖分上的符号距离场，其网格单元同时定义几何并对物体内部的光扩散进行离散化。在表面形成过程中，散射光被建模为沿表面单元的辐照度扩散，图像损失通过该扩散过程反向传播至符号距离场；一旦形状被恢复，同样的单元即可作为求解体扩散方程的有限体积网格，从而无需任何神经网络即可完成物理材质的拟合。由于几何、材质与光照被显式分离，重建得到的物体无需重新训练即可在新的点光源和环境贴图下实现重光照。实验表明，ScatterFoam所恢复的表面精度比由可重光照高斯泼溅融合得到的表面高出数倍，并且在新的光照条件下具有更好的泛化能力。

---

## 517. HAVE: A Hierarchical and Fine-Grained Evaluation Framework for Text-to-Audio-Visual Generation

**arXiv ID:** 2612.24030 | [PDF](https://arxiv.org/pdf/2612.24030v1)

**作者:** Chunnan Shang `[一作]` (Zhejiang University), Hongwei Wang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Text` `Audio` `Video` `Multimodality` `Benchmark`

近年来，文本到音频-视觉（T2AV）生成领域的最新进展引入了复杂的跨模态依赖关系，使其评估比纯视频生成更具挑战性；然而现有方法要么聚焦于泛化能力有限的特定场景，要么依赖通用型评估而缺乏能力层面的细分，从而在粗粒度代理指标所近似的宽泛标准下将T2AV质量的不同方面混为一谈。为解决这一问题，作者提出了HAVE（分层音频-视觉评估）框架，这是一个细粒度且样本自适应的评估框架，将T2AV能力分解为横跨四个领域的25个显式维度，每个维度均由一个专门的评估器进行评估，这些评估器或以任务专用模型、或以多模态大语言模型打分器的形式实例化，并通过与专家标注进行校准来对齐人类判断。由于并非每个维度都适用于每个生成样本，HAVE采用了一个评估智能体来自动识别相关维度并调用相应的评估器，从而减少了昂贵的人工维度选择需求，实现了可扩展的评估。最终得到的维度级分数被综合为一份诊断报告，刻画模型在各能力维度上的优势与劣势，揭示出被聚合指标所掩盖的细微性能模式，并为未来的模型改进提供可解释的指导。

---

## 518. NavHumans: Safety-Critical Pedestrian Scenarios for Post-Training and Closed-Loop Evaluation

**arXiv ID:** 2612.24126 | [PDF](https://arxiv.org/pdf/2612.24126v1)

**作者:** Mariia Gladkova `[一作]` (Qualcomm AI Research), Amirhossein Habibian `[通讯]` (Qualcomm AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Data Synthesis` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision-Language-Action Model` `Gaussian Splatting` `Image` `Video` `Sequential` `Benchmark`

端到端驾驶规划器通常在真实世界日志上进行训练和评估，而这些日志多来自安全的日常驾驶场景，极少包含安全关键的行人事件；在 NAVSIM v1 中，仅有 3.5% 的训练序列包含行人横穿事件，且发生在人行横道等指定区域之外的此类事件更少，难以为高风险场景提供充分的训练信号。为弥补这一空白，本文提出 NavHumans，它是一个面向行人—自车冲突的基准测试与程序化数据生成器，可在照片级真实的闭环仿真中运行，包含 277 个场景，并通过闭环协议就整体驾驶质量（PDMS）与行人碰撞规避进行评分。该生成器以在真实驾驶场景的三维高斯泼溅重建中插入行人的方式构造场景，确保沿记录轨迹会发生碰撞，同时为规划器留出足够的响应时间加以规避，从而大规模地生成安全关键的训练场景，可用于强化学习与监督微调。在这些生成场景上训练可显著降低行人碰撞率：VADv2 从 28.9% 降至 7.2%，DriveVLA-W0 从 47.3% 降至 20.1%，同时驾驶得分得到提升，并且在未插入行人的原始场景上性能保持不变。

---

## 519. Smoothed Online Learning with Strongly Convex Losses

**arXiv ID:** 2612.24094 | [PDF](https://arxiv.org/pdf/2612.24094v1)

**作者:** Hengyi Li `[一作]` (Nanjing University), Lijun Zhang `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Optimization`

平滑在线学习（SOL）是在线凸优化的一种推广，它对学习者的命中成本（hitting cost）与相邻决策之间的切换成本（switching cost）同时施加惩罚；在标准在线学习中，强凸性能显著改善强自适应遗憾与动态遗憾，但类似的收益能否延续到 SOL 设定仍是一个开放问题，部分原因在于此前有工作针对强凸损失给出了 Ω(√T) 的自适应下界断言。本文通过指出该下界论证中存在命中成本相消（cancellation）方面的缺陷解决了这一问题，并在强凸条件下建立了新的强自适应下界与动态下界。为匹配这些下界，作者设计了一种元专家（meta-expert）算法，将带移动惩罚的指数权重方法适配到强凸情形；理论分析表明，该算法在计入切换成本的情况下取得了 O(log T) 的强自适应遗憾，而其稀疏专家变体以遗憾中额外的一个对数因子为代价，实现了对数级的每轮空间与计算开销。此外，通过将一种无偏的随机比较序列归约技术适配到 SOL，作者将这些区间上的保证提升为 Õ(T^{1/3} P_T^{2/3}) 的动态遗憾（含切换成本），其中 P_T 表示比较序列的路径长度。

---

## 520. Reverse-Verify-then-Forward: Building Optimal Synthetic Data for Training Small Language Models on Incremental Clinical Note Generation

**arXiv ID:** 2612.24101 | [PDF](https://arxiv.org/pdf/2612.24101v1)

**作者:** Tathagata Raha `[一作]` (M42 Health), Ronnie Rajan `[通讯]` (M42 Health)

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Data-Centric Learning` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Sequential` `Biomedical Data` `Electronic Health Records`

本文探讨了训练小型语言模型用于增量式临床病历生成这一任务的挑战，该任务需要中间文档状态——即反映每段对话结束后应记录内容的部分病历——而标准数据集中并不存在此类数据。作者将这些中间状态的生成视为一个流水线工程问题，系统性地评估了各类设计决策，例如哪个模型能生成最佳的初始病历、中间状态应当从零开始正向构建还是从完整病历反向剥离、哪个模型的验证最为可靠，以及如何按质量进行筛选。研究使用五个前沿语言模型同时充当生成器与评估器，在2000段临床对话和四种病历模板上进行了近20000次LLM-as-judge评估，并借助改编自交叉质询框架（Cross-Examination Framework）的评审可靠性分析，识别出校准度最高的评估器以驱动流水线决策。在7634段对话上进行的全规模验证确认，由一次性生成病历与反向验证增量差分构成的混合训练集在逐步保真度上取得0.936的RoBERTa F1值，在端到端病历合成上取得0.883，其中增量数据承载了主要信号。在涵盖9个模型的成对竞赛中，三个经微调的0.6B参数变体在一次性生成和自链式生成任务上均优于其教师模型Kimi-K2.5。

---

## 521. Measurable planning signals rarely govern action in chain-of-thought language agents

**arXiv ID:** 2612.24075 | [PDF](https://arxiv.org/pdf/2612.24075v1)

**作者:** Yujie Huang `[一作]` (Fujian University of Technology), Zhuo-Xu Cui `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Sequential`

语言模型日益通过外部工具采取行动，从而改变后续行动所依赖的环境，而要预测此类智能体在下游结果发生变化时是否会调整适应，就必须了解究竟何种决策策略支配着其行为。作者认为，仅凭任务奖励、思维链（CoT）文本和隐藏层探针无法将规划与更简单的启发式策略区分开来。他们在启用或禁用思维链的条件下，针对一个发生漂移的两步决策任务评估了来自三个模型系列的四个开放权重语言模型，并仅基于动作序列拟合动态隐马尔可夫模型。分析结果显示，思维链主要通过放大近期结果学习而非规划来打破动作重复，规划对行为的总影响占比不足十分之一。规划从未成为主导的行为模式，在策略冲突的试验中，当策略发生冲突时，规划仅能改变不足5%的决策。此外，跨175个Transformer层的受控探针实验表明，思维链能够抑制习惯痕迹，并在隐藏层中构建与历史无关的规划信号，然而内部信号强度在不同架构间并不与行为控制保持一致，这说明隐藏表征所编码的内容与实际支配行动的内容之间存在分离。

---

## 522. MIND-EEG: Scaling EEG Foundation Models with 800k Hours of Heterogeneous Data

**arXiv ID:** 2612.24072 | [PDF](https://arxiv.org/pdf/2612.24072v1)

**作者:** Zhige Chen `[一作]` (The Hong Kong Polytechnic University), Jibin Wu `[通讯]` (The Hong Kong Polytechnic University)

**关键词:** `Machine Learning` `Representation Learning` `Data-Centric Learning` `Time Series` `Biomedical Data` `Benchmark`

关于脑电（EEG）基础模型是否会随预训练数据量和模型容量的增加而持续提升，目前仍无定论，因为近期的基准研究表明数据规模扩展有益，但参数量与下游任务性能之间并不存在一致的关联。为解决这一问题，作者提出了MIND-EEG，一种拓扑感知的EEG基础模型，其预训练使用了来自353个数据集、约80万小时的异构EEG数据，据称这是迄今报道的规模最大的通用EEG基础模型多领域预训练语料库。在20个下游数据集和20个对比模型的评估中，MIND-EEG在跨被试和被试内两类评估中均取得了最佳性能。缩放实验表明，将预训练数据从5.6万小时增加到80万小时可使跨被试平衡准确率提升3.5%，而将模型容量从1800万参数增加到1.08亿参数可使平衡准确率提升5.1%，说明更大的预训练数据集和更高的模型容量都有助于增强下游泛化能力。作者据此得出结论：大规模异构预训练是EEG表征学习的一种有效途径，并为进一步扩展EEG基础模型提供了实证支持，同时公开了代码和预训练权重，以支持可复现的评估与后续研究。

---

## 523. TutorForge: Learning to Assist, Not to Tell---A Self-Calibrating Multi-Turn Tutor for the Assistance Dilemma

**arXiv ID:** 2612.24061 | [PDF](https://arxiv.org/pdf/2612.24061v1)

**作者:** Jian Zhong `[一作]` (Nankai University), Haining Zhang `[通讯]` (Nankai University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Sequential` `Benchmark`

大语言模型正日益被应用于辅导教学，但现有优化教学法行为或对话结果的方法未能区分学习者的推理与辅导者提供的推理，从而可能将辅助下的成功误读为真正的学习。为解决这一问题，作者提出了TutorForge——一个自校准的多轮辅导系统，它利用辅助历史来判断学习者的进步何时应被认可，以及下一步应提供何种帮助。在每轮对话中，冻结的评估器会将学习者的每一次回答与 preceding 的辅导者辅助内容共同审查，以验证正确性并将底层推理归因于学习者或辅导者；这些证据被存储于跨轮次的"学习者认知记忆"中，TutorForge据此奖励学习者独立取得的进步、在独立成功后减少帮助、在反复失败后增加帮助，同时由一个独立的安全门控机制对答案泄露进行惩罚。所得奖励信号通过GRPO仅用于更新辅导者模型。在四个公开数据集上的实验表明，TutorForge提升了辅导者的有用性、行为安全性以及学习者的独立解题能力。具体而言，在相同的基准专用评估器下，TutorForge-32B在MathTutorBench、EduBench和TutorBench上达到了前沿模型的分数区间，同时在SafeTutors上取得了所有对比系统中最低的辅导危害率。

---

## 524. Beyond a Bill: Tracing, Mining and Assessing Packages in the Debian Ecosystem

**arXiv ID:** 2612.24057 | [PDF](https://arxiv.org/pdf/2612.24057v1)

**作者:** Nicole Hoess `[一作]` (Technical University of Applied Sciences Regensburg), Wolfgang Mauerer `[通讯]` (Technical University of Applied Sciences Regensburg)

**关键词:** `Software Engineering` `Anomaly Detection` `Safty and Privacy` `Graph` `Tabular`

现代软件密集型系统由大量现有组件组合而成，这些组件的质量与漏洞共同决定了系统的整体状况，而《欧盟网络弹性法案》等法规要求通过软件物料清单（SBOM）实现供应链透明化。然而，现有的SBOM仅列出所部署的组件，对其开发历史及其他属性鲜有揭示，限制了其在需要考虑社会技术因素的主动质量保证与风险评估中的效用。作者提出了一种面向工业嵌入式系统的SBOM分析工具，该工具利用SBOM很少链接的软件包仓库和项目仓库中的维护与质量指标对SBOM依赖图进行标注，并将这些指标综合为一种"软件包关注度评分"（类似于开源和商业风险监控工具中的评分），以优先生成需进一步审查的软件包。在三个Debian版本上的评估显示，该工具能够正确地将几乎所有软件包追溯到其各自的打包仓库和项目仓库，自动完成了91%和82%的映射，但所有映射均需人工验证与修正才能保证可靠性，这限制了其对未见软件包的可扩展性。实证分析表明，代码规模与复杂度同严重漏洞存在稳健关联，而活跃度与开发者相关指标则不然；综合评分的表现与一个基于漏洞历史和软件包规模的简单规则相当。作者得出结论认为，SBOM消费类工具通过使软件包属性透明化，比通过预测漏洞更能支持审查人员，并提供了一条可产生可行结果的开源流水线。

---

## 525. Bad Seeds to Faithful Images - Noise Backstepping for Compositional T2I Alignment

**arXiv ID:** 2612.24045 | [PDF](https://arxiv.org/pdf/2612.24045v1)

**作者:** Hasindu Dewasurendra `[一作]` (Chungbuk National University), Taejoon Kim `[通讯]` (Chungbuk National University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Image` `Text` `Multimodality`

基于扩散模型的文本到图像生成方法（如 Stable Diffusion）在根据多主体提示生成图像时，仍难以避免主体混淆和主体忽略等对齐问题，而现有的解决方案对较差的初始噪声种子依然较为脆弱。本文提出了 ReSeed，一种无需训练的流水线方法，通过显式修改初始潜表示来提升组合式文本到图像生成的对齐效果。作者将多主体场景下的对齐失败归因于交叉注意力重叠和主体语义不足，二者均源于较差的初始噪声，并提出对初始潜变量进行空间解耦以缓解主体混淆。其核心机制是一种部分去噪方案，用于为各个主体和属性生成早期语义特征，其依据在于扩散模型即便从次优种子出发仍能可靠地合成单个主体；随后，这些代表性特征被注入到解耦后的潜变量中，以引导去噪过程生成更加忠实的图像。大量实验结果表明，ReSeed 相较于现有的最先进方法具有明显优势。

---

## 526. Beyond Usefulness: A Child-Rights and AI-Governance Audit of AIEdTech Tools for Teachers

**arXiv ID:** 2612.24037 | [PDF](https://arxiv.org/pdf/2612.24037v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Safty and Privacy` `Explainability and Interpretability` `Large Language Model` `Text` `Benchmark`

本文围绕以下研究问题展开：依据儿童权利与人工智能治理标准来评估时，AI教育技术工具在多大程度上表现出可靠、符合年龄适宜性且尊重权利的行为。作者将儿童权利与人工智能治理要求转化为一套可操作的审计框架，用于审视面向教师以及由教师中介的、融入K-12教育技术的生成式人工智能，并指出遵循PRISMA规范开展的系统性文献综述未发现已有框架将这些维度操作化为针对AI教育技术工具的单一可重复协议。该框架被应用于五款商业工具（Brisk、Askie for Schools、Curipod、Khanmigo和SchoolAI），采用了文档分析、系统性产品走查以及重复的结构化行为测试等方法。总体而言，五款工具在受控的事实性与不确定性测试中均表现出相对可靠的行为，且总体上能够恰当地按年龄调整输出，但在文化中立性、面向儿童的AI透明度、隐私默认设置以及人类监督等方面的表现则不够一致。若干底层治理流程（如模型数据溯源与偏见治理）无法被独立验证，且未在五款工具中发现任何关于儿童有意义地参与设计或治理的可公开验证证据。

---

## 527. Think Silently, Zoom-In Out Loud: Hybrid Latent Reasoning for Long-Video Agents

**arXiv ID:** 2612.24034 | [PDF](https://arxiv.org/pdf/2612.24034v1)

**作者:** Ines Riahi `[一作]` (Aalto University), Jorma Laaksonen `[通讯]` (Aalto University)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

本文关注长视频理解中的一项挑战：决定性瞬间可能仅持续数秒，且恰好落在被采样的帧之间，而现有的隐空间视觉推理方法大多假定所需证据已存在于给定图像或帧中，那些通过放大来定位关键内容的视频智能体则完全以书面文本进行推理。作者提出了 SilentZoom，一个智能体式模型，它将每次放大动作背后的推理依据及其找到的决定性证据以文本形式写出，而将其他中间推理步骤作为隐状态承载而非显式文本。在训练过程中，每个推理句都按其作用进行标注，只有当句子的作用允许且基座模型以较高置信度预测出该句时，才会将其分配为隐空间推理。在使用仅以答案作为奖励的监督微调与强化学习之后，SilentZoom 在七个长视频与视频推理基准上将基座模型提升了 11.1 分。此外，当一小部分推理为隐空间推理时，在混合轨迹（隐空间推理与文本推理相结合）上训练比在完全文本化的对应轨迹上训练高出 1.8 分。作者承诺公开清洗后用于训练集与留出集的混合轨迹、其句子级作用标注以及训练所得的模型。

---

## 528. Harf: Bridging the Rendering Gap for Arabic Text in Text-to-Image Diffusion Models

**arXiv ID:** 2612.24234 | [PDF](https://arxiv.org/pdf/2612.24234v1)

**作者:** Youssef Mohamed `[一作]` (King Abdullah University of Science and Technology), Abdelrahman Eldesokey `[通讯]` (Hamad Bin Khalifa University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Diffusion model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

现有的开源文本到图像扩散模型尽管配备了支持阿拉伯文字符的文本编码器，却难以正确渲染阿拉伯文字，这暴露出语言理解与视觉渲染之间的鸿沟。为解决这一问题，作者提出了HARF——一个仅使用合成数据的两阶段训练框架：第一阶段通过字形条件微调（glyph-conditioned fine-tuning）教会模型掌握阿拉伯字母字形，同时混入由基模型自身生成的带风格化英文文本图像，以保持风格多样性并保留已有的英文渲染能力；第二阶段将字形条件模型蒸馏为一个学生模型，该模型在推理时仅依赖文本提示，从而无需字形输入。作者还推出了HARFBENCH，这是一个语言无关的评测协议，涵盖文本正确性、空间与语境融合以及视觉外观等12个维度，并引入伪词对照样本以独立于语义理解来评估渲染能力，以及无文本对照样本以衡量非自主生成的文本。实验表明，HARF取得了51.2%的精确匹配准确率，优于在合成数据上直接微调的效果（26.4%），且所用训练样本仅为其三分之一；同时，该方法在很大程度上保留了基模型的视觉质量，其场景融合与风格多样性得分为0.808，接近基模型的0.848，并显著高于直接微调的0.494。作者公开了代码、模型、训练数据和评测基准，以推动阿拉伯文渲染及其他低资源文字书写的进一步研究。

---

## 529. DeCo: Training-Free Basis Maps for Depth Correction

**arXiv ID:** 2612.24222 | [PDF](https://arxiv.org/pdf/2612.24222v1)

**作者:** Ludvig Dillén `[一作]` (Lund University), Viktor Larsson `[通讯]` (Lund University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Image`

前馈式深度预测模型，无论是单目还是多视角的，往往生成的深度图缺乏多视角一致性，而通过逐图仿射变换进行的标准校正并不充分，因为深度误差与深度呈非线性关系，且在图像不同区域间存在空间变化。现有的替代方案要么以每张图像数百万参数的方式对深度进行稠密优化，要么训练专用网络来预测低维深度基。本文提出了DeCo，一种无需训练的方法，它通过对现成深度网络中进入最后一层的特征进行降维，提取出紧凑的、空间变化的深度参数化表示，其依据是这类网络通常将深度对数值预测为这些特征的线性组合。作者在单目深度完成任务上对多种单目深度模型评估了DeCo，并将其集成到EPO、MP-SfM和BLASt3R中，结果表明仅需每张图像少量参数即可提升深度精度。

---

## 530. Bee: Budget-Constrained Execution for Multimodal Agents

**arXiv ID:** 2612.24218 | [PDF](https://arxiv.org/pdf/2612.24218v1)

**作者:** Zhucun Xue `[一作]` (Zhejiang University), Jiangning Zhang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Agentic AI` `Multimodality` `Benchmark`

多模态智能体工作流可以针对相同的操作调用不同的模型、工具和配置，而每一种选择都会同时影响下游证据的质量与剩余的预算。为解决这一问题，作者提出了Bee——一个预算感知的框架，它将规划好的操作及其依赖关系与具体的执行选择解耦，使这些选择能够随着中间输出和实际计费情况的出现而动态调整。其核心机制包括能力单元（Capability Cell，简称C-Cell）和经济决策引擎（Economical Decision Engine，简称EDE）：前者在统一的输入输出契约下组织兼容的实现与配置，后者结合任务要求以及所存储的质量、成本和可靠性估计对候选选项进行打分，为每一个尚未完成的步骤选出效用最高且在预算可承受范围内的选项，并采用动态规划在共享的能力调用预算下为多个步骤分配选项。执行记忆组件则保留用于规划的策略经验以及用于更新候选估计的观测信息。作者在BeeBench上对Bee进行了评估，该基准同时涵盖能力选择与端到端多模态工作流；结果表明，Bee通过自适应的执行选择，在任务性能与成本之间取得了良好的平衡。与现有系统的对比以及组件消融实验进一步证明了模型与配置联合选择以及利用执行经验的有效性。

---

## 531. A Note on Antitone Connections

**arXiv ID:** 2612.24206 | [PDF](https://arxiv.org/pdf/2612.24206v1)

**作者:** Ferruccio Guidi `[一作]` `[通讯]` (University of Bologna), Ferruccio Guidi (University of Bologna)

**关键词:** `Logic in Computer Science`

本报告整理并呈现了关于带量词的Sambin基本逻辑加性片段的未发表手稿。作者给出了一种基于Galois连接的可靠且完备的语义，并据此证明了该逻辑的两个主要性质：割消去定理和量词消去定理。所提出的证明方法充分利用了Galois连接在公式的真值与假值之间所建立的对称性。

---

## 532. An Improved Combinatorial FPT Algorithm for Stretched Periodic Temporal Graph Realisation

**arXiv ID:** 2612.24217 | [PDF](https://arxiv.org/pdf/2612.24217v1)

**作者:** Efthyvoulos Drousiotis `[一作]` (University of Liverpool), Alessandro Varsi `[通讯]` (University of Liverpool)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

伸展周期性时间图实现问题（Stretched Periodic Temporal Graph Realisation）询问：能否为一个无向图的边赋予以周期 Δ 重复出现的可用时间标签，使得每一对有序顶点之间最快的时间路径相对于其静态距离满足伸展界 α。该问题此前已被证明在参数 k+D+Δ（其中 k 为树宽，D 为底层图的直径）下是固定参数可解的，但那一结果依赖于 Courcelle 定理，导致参数依赖项呈现指数塔形式。本文给出了一个显式的组合固定参数算法，其参数依赖仅为双重指数级别 2^{2^{poly(k,Δ,D)}}，该算法构造为基于树分解的动态规划，包含两个部分：自底向上阶段利用静态距离以及到达、离开和树袋内顶点之间的行程时间，将部分实现归并为状态；自顶向下阶段则考虑经过图其余部分的路径，以在不枚举所有完整实现的情况下验证全局伸展约束。作者证明了该算法的可靠性与完备性，并展示了如何从动态规划的输出中重构出一个可行的标签方案。

---

## 533. AUB-Wiki: Benchmarking Uncertainty Decomposition in Language Models under Controlled Ambiguity

**arXiv ID:** 2612.24203 | [PDF](https://arxiv.org/pdf/2612.24203v1)

**作者:** Azza Jenane `[一作]` (German Cancer Research Center), Florian Buettner `[通讯]` (German Cancer Research Center)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Graph` `Benchmark`

语言模型的不确定性通常被分解为偶然不确定性（源于问题本身的歧义性）和认知不确定性（源于模型知识的缺失），但现有的歧义问题数据集缺乏独立的度量手段，无法针对两种来源分别以独立参照来评估这种分解。为填补这一空白，作者提出了 AUB-Wiki（歧义性与不确定性基准维基），这是一个由维基数据（Wikidata）以确定性方式生成的指代歧义问题基准，生成过程中完全不涉及任何语言模型。每个问题都配有知识图谱所蕴含的完整澄清项集合，每个澄清项都带有经过验证的答案和一个与模型无关的覆盖度分数，且多数问题还配有相匹配的无歧义对照项。澄清项的数量及其覆盖度构成了歧义性与知识难度两个近乎独立的维度，从而可以对不确定性是否被正确归因于歧义还是知识不完整进行受控评估。作者利用 AUB-Wiki 对多个开源权重语言模型的不确定性量化与不确定性分解方法进行了基准测试，并同时发布该基准及生成流程，以支持对不确定性分解的受控评估。

---

## 534. Towards Continually Adaptable and Physically Grounded Motion Agents for Extended Reality

**arXiv ID:** 2612.24210 | [PDF](https://arxiv.org/pdf/2612.24210v1)

**作者:** Gabriele Bleser-Taetz `[一作]` (IU International University of Applied Sciences), Bertram Taetz `[通讯]` (IU International University of Applied Sciences)

**关键词:** `Robotics` `Generation` `Representation Learning` `Robotic Intelligence` `Meta Learning` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Text` `Multimodality` `Sequential` `Benchmark`

本文聚焦于为扩展现实（XR）构建具身智能体所面临的挑战，使其能够理解并生成运动、响应复杂请求，并从示范中习得新技能。作者提出了一种模块化目标架构，将多模态采集、具备推理能力的运动—语言AI内核的XR应用以及具身化输出连接起来，并配套提出了一套基于示范的个性化工作流程，用于为AI内核扩展新的运动技能。该AI内核以Motion-Agent为基础，将推理模型与运动—语言模型相结合，实现运动到文本以及文本到运动的翻译；其最初的离线实现通过SMPL-X模型，将运动学采集与文本输入连接至经HumanML3D预训练的Motion-Agent和一个Unity应用，可支持训练数据中所表示的通用运动类别。当把该个性化工作流程应用于六段录制的热普拉提（Pilates）练习（已作为数据集发布）时，暴露出一个关键瓶颈：Motion-Agent的离散运动表示无法保留特定练习的运动学细节。作者基于录制的示范在仿真人形机器人上进行的探索性重定向与基于物理的执行测试，为物理具身化迈出了第一步，这对人形机器人同样具有参考价值；而此前的基准测试结果则单独支持了持续学习这一组成部分，不过端到端的技能习得仍是一个尚未解决的难题。这些发现促使人们进一步研究连续运动表示，并完成从示范到部署的学习闭环。

---

## 535. Consistency-Enabled Processes: Developing an Agile Process Kit based on a new Process Paradigm

**arXiv ID:** 2612.24171 | [PDF](https://arxiv.org/pdf/2612.24171v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering`

本文研究了信息物理系统（CPS）跨学科开发过程中各工程领域之间频繁出现的不一致性问 题，这类问题通常只能在评审阶段被发现，从而导致成本上升和组织敏捷性下降。作者认为，现有的开发流程仅将一致性视为一种验证结果，而非驱动流程演进的要 素，因此提出了一种以一致性赋能的流程范式，将流程设计从以阶段为中心的规划转向对一致性状态的持续管理。通过综合一致性管理研究、成熟的工程流程模型以及在高度迭代开发环境中的观察，作者识别出与一致性保持相关的关键流程要素，并将其组织为一套敏捷流程套件，该套件围绕一致性状态增量、跨领域一致性协调以及工具支持的一致性操作（如一致性推送、告警和针对性的一致性会议）加以构建。所报告的结果表明，一致性可以作为跨学科工程活动的一项持续属性加以管理，从而更早地识别不一致情形，并减少大规模同步工作的需求。该流程套件被呈现为设计敏捷一致性赋能开发流程的概念基础，并为未来CPS工程环境中可扩展的一致性管理作出贡献。

---

## 536. FATE-GCD: Auditing How Re-Clustering Changes Method Comparisons in Generalized Category Discovery

**arXiv ID:** 2612.24202 | [PDF](https://arxiv.org/pdf/2612.24202v1)

**作者:** Mingfu Yan `[一作]` (Southeast University), Shifeng Chen `[通讯]` (Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Contrastive Learning` `Image` `Benchmark`

重聚类在广义类别发现（GCD）中通常被视为一种中立的评分步骤，然而即便聚类算法本身保持固定，将其拟合到不同的视图上仍可能产生不同的分配规则，从而改变不同方法之间所报告的性能差距。作者在 PASCAL VOC 上展示了这一现象：仅改变用于拟合评估器的视图，就会使 DINO 与 CLIP 之间的差距在调整后兰德指数（ARI）上移动 5.89 个百分点，并在相同的目标表示上反转所观察到的领先关系。为系统性地审查这一问题，作者提出了 FATE-GCD，即面向 GCD 的传输评估器四格审计方法，它在每个视图上分别拟合一个评估器，并在每种方法内将两个评估器分别应用于两个视图，从而将“更换被评分视图”的效应与“重新拟合评估器”的效应分离开来，并对二者的交互作用进行量化。在使用 Lloyd K-means 与 ARI 时，重新拟合缩小了 COCO 上 DINO 与 CLIP 之间的差距，并改变了 VOC 上所观察到的领先关系；它扩大了 Aircraft 上 SimGCD 与 SelEx 之间的差距，但在 Cars 上缩小的幅度小于预先设定的 2 个百分点阈值；而在 COCO 上，同样的分配结果在归一化互信息（NMI）和聚类准确率下则产生了更大的差距。在学习型模型的全部五个基准上，Lloyd 与半监督 K-means 对平均 ARI 差距变化的符号判断一致，随后的四格分析进一步表明，被评分的视图会改变重新拟合所偏好的方法。作者据此得出结论：GCD 的方法比较可能同时依赖于拟合视图和评分指标，这表明常被假定为中立评估步骤的环节，实际上可能实质性地影响所报告的结论。

---

## 537. What Validation Misses: Evaluating Low-Rank Adaptation of DINOv2 for Aerial Semantic Segmentation

**arXiv ID:** 2612.24184 | [PDF](https://arxiv.org/pdf/2612.24184v1)

**作者:** Amirmohammad Montazeri `[一作]` (Sejong University), Hyeonjoon Moon `[通讯]` (Sejong University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Hyperparameter Search` `Domain Adaptation` `Transformer` `Image` `Benchmark`

本文研究了在航空语义分割任务中，基于验证集所得出的关于DINOv2基础模型适配策略的结论，在留出的测试区域上是否依然成立——这一问题源于LoveDA等不提供测试集标签的基准。作者采用低秩适配（LoRA）对一个冻结的DINOv2进行适配，系统性地改变秩、骨干网络规模、标注样本比例以及解码头类型，并与全参数微调进行对比；LoveDA的全部103次运行均训练三次并在官方测试服务器上评分，且没有任何配置是依据测试集选出的。在LoveDA测试集上，关于"差异较小"的验证结论未能成立：秩每翻一倍在验证集上带来0.41个平均交并比（mIoU）点，而在测试集上仅为0.06点；全参数微调在验证集上低于LoRA，但在测试集上却高出0.98点；LoRA相对于冻结模型的增益也不再随模型规模增大而增长。在所有运行中，验证集与测试集得分的相关性为0.80，但在秩的扫描实验内部仅为0.05，这表明验证集能够区分较大差异，却无法分辨决定适配选择的那些细微差异；作者建议在验证集上进行选择，并通过重复的测试运行加以确认。在测试集上，进行任何形式的适配仍然有益，使用更大的骨干网络比使用更大的适配器更有效，更多的标注数据也依然有帮助。在iSAID数据集上（验证集标签可用但测试集标签不可用），适配带来了7.4至13.0个点的提升；分辨率限制了小目标的表现，而上下文则限制了大目标的表现，更强的解码头对冻结特征的帮助远大于对适配后特征的帮助。本文还度量了六种评估陷阱，并公开了代码与运行记录。

---

## 538. PL-Bench: Can LLM Agents Construct Mechanized Proofs of Type System Metatheory?

**arXiv ID:** 2612.24169 | [PDF](https://arxiv.org/pdf/2612.24169v1)

**作者:** Zihao Zhang `[一作]` (Nanjing University), Tao Xie `[通讯]` (Peking University)

**关键词:** `Programming Languages` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文探讨了一个问题：大型语言模型智能体能否构建类型系统元理论的机械化证明。作者指出，数学竞赛和著名开放问题是评估此类智能体的常用基准，但类型系统研究领域却缺乏一套类似的、公认的证明问题集。为此，作者提出了 PL-Bench，这是一个包含 100 项任务、涵盖 145 条定理的基准，这些定理取自过去十年间发表的类型系统论文中的 Rocq 形式化产物；每项任务提供原作者给出的定义和定理陈述，并要求给出机械化证明，其范围从类型安全性一直到证明助手内核中所用算法的正确性。在每项任务限时五小时的条件下，五个智能体中有四个至少解决了 90 项任务，其中 GPT-6.2 Astra 解决了 99 项；而且这四个智能体在超过 80% 的已解决任务中，所使用的证明代码行数都少于原作者。作者还报告称，GPT-6.2 Sol 在 Rocq 和 Lean 4 中解决的任务数量多于在 Isabelle/HOL 中；并且在 Rocq 的五种变量绑定编码方式中，Sol 通常在使用局部无名称表示（locally nameless representation）或 de Bruijn 索引时最快找到证明。作者得出结论：一旦研究者指定了某个类型系统及其预期性质，便可以将大部分形式化证明工作委托给领先的大语言模型智能体；他们已公开发布该基准任务集与评估代码。

---

## 539. Learning Notions of Responsibility: From PAC Learnability to Neural Networks and LLMs

**arXiv ID:** 2612.24168 | [PDF](https://arxiv.org/pdf/2612.24168v1)

**作者:** Emiliano Lorini `[一作]` (Toulouse University), Joel Saarinen `[通讯]` (Graz University of Technology)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文研究了布尔博弈中形式化的责任概念能否从带标签的样本中学习得到，填补了关于责任归因的计算性质与学习理论性质方面认识的空白。作者定义了将布尔博弈实例嵌入到固定维数二值向量中的方法，并在具有不同逻辑复杂度的目标公式类上建立了精确的PAC可学习性图景，发现对目标公式施加结构性限制是问题可处理（tractable）的必要条件，而不仅仅是一种建模上的便利。在实证方面，作者在责任分类任务上将一个轻量级前馈神经网络与经过微调的大语言模型进行了比较。实验结果与理论上的PAC可学习性结论相一致：轻量级模型能够学到这些责任概念，而表现最好的开源大语言模型却难以取得任何具有相对意义的结果。

---

## 540. SAS: Swift and Secure First-Order Masked Dot Product for Deep Neural Networks

**arXiv ID:** 2612.24133 | [PDF](https://arxiv.org/pdf/2612.24133v1)

**作者:** Lorenzo Casalino `[一作]` (CentraleSupélec), Rubén Salvador `[通讯]` (CentraleSupélec)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Convolutional Neural Network`

近期研究已探索将掩码作为一种可形式化证明的对策，用于保护深度神经网络免受侧信道权重提取攻击，但当前最先进的面向DNN的软件掩码方法尚未考虑由微架构引起的泄漏所导致的安全性能下降。本文聚焦于输入与权重之间的点积运算——即DNN推理的核心操作——并论证其可能易受此类泄漏攻击。作者以搭载Arm Cortex-M4内核的STM32F303RDT6芯片（配合ChipWhisperer CW308T-STM32F3开发板）为案例研究对象，首先表明当前最先进的掩码点积构件由于编译器优化和微架构引起的泄漏，无法保持其预期的安全性保证。随后，作者首次对Arm MLA指令（用于加速点积中的乘加运算）的侧信道行为进行了表征，并提出一种利用该表征结果来设计高效且抗侧信道攻击的一阶掩码点积构件的方法。在ChipWhisperer Husky上的评估结果显示，在多达300万条功耗迹线的采集中未发现泄漏证据；同时，所提出的构件相比未考虑微架构特性的参考点积构件实现了33.10%的加速；当集成到卷积层中时，相对于最先进的参考实现，该CNN仅产生4.01%的性能下降，却显著提升了侧信道安全性。该工作为在边缘设备上设计高效且抗侧信道攻击的推理方案提供了一种系统化的方法。

---

## 541. DRUM: Dense Reliability Utilization Module for Robust Autonomous Driving Perception

**arXiv ID:** 2612.24207 | [PDF](https://arxiv.org/pdf/2612.24207v1)

**作者:** Junhyung Kim `[一作]` (Sungkyunkwan University), YunSeok Choi `[通讯]` (Sungkyunkwan University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Multimodality` `Point Cloud` `Image` `Benchmark`

基于激光雷达与相机融合的鲁棒自动驾驶感知技术，受到现有鸟瞰图（BEV）方法的制约——这些方法在融合多模态时未考虑区域相关的传感器可靠性，从而难以应对遮挡、视觉退化、恶劣天气以及远距离稀疏性所导致的相机与激光雷达性能下降。为解决这一问题，本文提出了DRUM（密集可靠性利用模块），它是一种可靠性感知的BEV融合框架，能够从相机与激光雷达特征中学习空间可变的门控信号，依据各模态的局部信息量对其进行调制，而非采用固定的融合规则，从而增强信息丰富区域、抑制退化观测，使融合表征能够自适应于局部传感器质量。DRUM在aiMotive基准上于多种场景、受控极端情形以及远距离检测任务中均取得了最优性能，并进一步在nuScenes上展现出具有竞争力的精度，同时保持了高效的融合模块开销。受控退化实验表明，所学习到的门控能够选择性地响应发生退化的模态，验证了该机制符合预期行为。

---

## 542. Discrete-to-Continuous Latent Mapping for Autoregressive Text Rendering

**arXiv ID:** 2612.24132 | [PDF](https://arxiv.org/pdf/2612.24132v1)

**作者:** Songjie Wu `[一作]` (Central South University), Alex Jinpeng Wang `[通讯]` (Central South University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Recognition` `Computational Efficiency` `Transformer` `Vision Language Model` `Diffusion model` `Auto Encoder` `Image` `Text` `Multimodality`

在视觉-语言任务中，自回归模型在文本渲染方面表现不及扩散模型，其主要原因在于离散视觉分词器在向量量化过程中丢弃了局部细节。已有方法通常通过设计更强的分词器来解决这一问题，但这一般需要重新训练或调整自回归主干网络。本文提出了离散到连续潜空间映射（D2CM），这是一个即插即用的框架，将自回归模型内部的向量量化域特征映射到连续的VAE潜空间中，从而实现更忠实的重建，且无需修改预训练的自回归模型或分词器。D2CM通过ControlNet式的残差通路将互补的向量量化域特征注入冻结的扩散主干网络，在不微调主干的情况下利用其潜空间生成先验；由于仅需训练事后映射分支，其训练成本相比重新训练自回归模型或训练新的分词器大幅降低。在Janus Pro、TAR-7B和Lumina-mGPT上结合LlamaGenVQ与ChameleonVQ进行的实验表明，D2CM能够持续提升面向OCR的文本保真度，同时保持重建质量，例如在512分辨率下微调Janus Pro时，StyledTextVisionBlend上的OCR准确率从56.62%提升至80.10%；在1024分辨率下微调Lumina-mGPT时，StyledTextSynth上的OCR准确率从35.72%提升至50.06%。

---

## 543. dolfinx_explicit: An Open-Source 3D Explicit Finite-Strain Solver in DOLFINx with an Abaqus-Compatible VUMAT Bridge

**arXiv ID:** 2612.24140 | [PDF](https://arxiv.org/pdf/2612.24140v1)

**作者:** Bhanu Pratap Sharma `[一作]` (Nantes Université), Abhijit Gogulapati `[通讯]` (Indian Institute of Technology Bombay)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Mesh` `Benchmark` `Physics Related`

本文提出了 dolfinx_explicit，一个基于 FEniCSx/DOLFINx 与 PETSc 构建的开源三维大应变（有限应变）显式固体动力学求解器，其将全拉格朗日中心差分蛙跳格式与 Green-Naghdi 共旋运动学、单元级体积投影、线性—二次体黏性以及基于拉伸自适应的 CFL 时间步控制相结合。其关键机制是一个采用 Fortran 2003 iso_c_binding 与 Python ctypes 的双层桥接结构，可将求解器直接与已编译的 Fortran VUMAT 子程序耦合，通过使用持久化的 Fortran 连续（行序）工作区消除逐步的堆内存分配，并借助桥接层的 OpenMP 子块分块（chunking）实现本构更新的多线程并行化，从而无需进行 C++ 重写或添加源码级 OpenMP 指令，即可让未经修改、符合 ABI 规范的 Abaqus VUMAT 例程在 MPI+OpenMP 混合并行下运行。一个包含 37 项测试的自动化 pytest 测试套件验证了二维/三维下的客观性（帧无关性）、解析的 PK1 应力 traction、离散能量守恒、OpenMP 分块的逐位不变性以及 MPI 与串行计算之间达到机器精度的不变性。在三个三维动力学基准算例上的验证——采用 Johnson-Cook 黏塑性模型的 OFHC 铜泰勒砧撞击、大转动 Neo-Hookean 扭转柱以及冲击载荷下的 Al 6061-T6 固支梁——表明：在泰勒砧撞击算例中，该求解器与实验测量结果及 Abaqus/Explicit 6.25 的预测均高度吻合，并在最多 32 核时展现出良好的 MPI 扩展性（粗网格并行效率 81.7%，细网格 95.2%），Fortran 内核的 OpenMP 扩展接近线性（4 线程加速比 3.86–3.93 倍；端到端桥接加速 3.11 倍）。尽管 Abaqus/Explicit 在总墙钟时间上仍快 6.9–25.9 倍，但 dolfinx_explicit 在其保守的 CFL 策略下执行的增量步数多出 3.16–4.73 倍；若按 32 核下每个时间步归一化比较，该求解器仅慢 1.74–2.18 倍，其余差距归因于 Python 层面的时间步进开销。

---

## 544. UniBody: One Decoder Is Enough for Label-Free Acceleration of SAM 3D Body

**arXiv ID:** 2612.24195 | [PDF](https://arxiv.org/pdf/2612.24195v1)

**作者:** Dara Varam `[一作]` (Ecole Polytechnique Federale de Lausanne), David Atienza `[通讯]` (Ecole Polytechnique Federale de Lausanne)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Computational Efficiency` `Knowledge Distillation` `Optimization` `Transformer` `Image` `Mesh`

全身三维人体网格重建流程（如 SAM 3D Body）虽能在单张图像上取得较高精度，但其加速版本仍受限于相互解耦的人体与手部估计分支：每个人体都需要编码两个高分辨率手部裁剪图、分别解码，再通过启发式函数融合输出，从而制约了吞吐量与多人场景下的扩展性。UniBody 通过统一的单解码器设计解决了这一问题，它将来自一个人体检裁剪图和两个低分辨率手部裁剪图的 token 直接输入人体解码器，从而取消了独立的手部解码器与启发式融合。该模型在无标注图像上从 Fast SAM 3D Body 蒸馏而来，仅读取约三分之一的视觉 token，即可在所有指标与基准上以较小的预设误差范围内达到或超越其教师模型。在速度方面，单人场景下 UniBody 比 Fast SAM 3D Body 快 1.8 倍，16 人场景下快 3.1 倍；相较原始 SAM 3D Body 则分别快 8.9 倍和 7.5 倍。在能耗方面，单人场景下其每帧 GPU 能耗比教师模型少 2.3 倍，16 人场景下少 3.3 倍，超过了相应的加速比，并且处理四人所耗能量大致相当于其教师模型处理一人。作者报告称，在其评估的所有基线方法中，没有任何一种既能更节能又更准确。

---

## 545. Velocity-Profile Rescheduling of Pretrained Flow-Matching Image Generators at Small Step Budgets

**arXiv ID:** 2612.24199 | [PDF](https://arxiv.org/pdf/2612.24199v1)

**作者:** Vitalii Bondar `[一作]` (Cherkasy State Technological University), Vira Babenko `[通讯]` (Cherkasy State Technological University)

**关键词:** `Machine Learning` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Flow-based Model` `Ordinary Differential Equation` `Image` `Text` `Multimodality`

流匹配（flow-matching）图像生成器通过积分常微分方程进行采样，每个积分步对应一次网络函数评估（NFE），本研究在较小步数预算下评估预训练模型的速度曲线重调度，以确定最优曲线如何依赖于模型与预算。与为扩散模型设计的非均匀网格不同，本文对预训练流匹配文本到图像模型的网格采用由多项式速度曲线与模型原生时间偏移复合而成的设定，从而使非线性曲线无需重新训练即可用于 Stable Diffusion 3.5。作者在 Stable Diffusion 3.5 Medium 上使用 Parti 和 DrawBench 提示词、在 2–100 NFE 范围内测试了六种曲线，并在一个预训练的 CIFAR-10 模型上进行了测试。在 4 NFE 时，缓入缓出（ease-in-out）曲线使 Parti 和 DrawBench 上的 CLIPScore 相比线性曲线分别提高 1.52 和 0.94 分，相比原生调度分别提高 3.95 和 2.87 分；在 6 NFE 时其效果与使用 8 NFE 运行的原生调度相当。在 16–24 NFE 时，其生成图像明显更完整、细节更丰富，并且仅用约一半的步数就达到了线性曲线在 100 NFE 图像上的峰值信噪比。制动型（braking）曲线在 24 NFE 以内是 Stable Diffusion 3.5 最差的选择，但在 CIFAR-10 上，制动型曲线自 24 NFE 起给出了最佳的 Fréchet  inception 距离。其实际意义在于无需任何训练成本即可节省网络评估次数。

---

## 546. When Successful Reads Fall Behind: Evaluating Budgeted Feed Ingestion

**arXiv ID:** 2612.24178 | [PDF](https://arxiv.org/pdf/2612.24178v1)

**作者:** Jinyu Lu `[一作]` `[通讯]` (Beijing Electronic Science and Technology Institute), Jinyu Lu (Beijing Electronic Science and Technology Institute)

**关键词:** `Databases` `Benchmark` `Optimization` `Computational Efficiency` `Time Series`

本文研究了在共享请求预算下，当数据源拒绝读取、限制页面大小或使记录过期时，如何评估信息流（feed）摄取性能，并指出信息流阅读器即使完成了全部计划读取，仍可能累积积压。作者将尝试请求数、成功读取数和按期送达的记录数区分为不同指标，并通过150组配对仿真、在额外合成轨迹上对四种策略与四种消融配置进行评估，以及使用带显式游标和保留窗口的3000次SQLite重放实验展开分析。在含单个速率受限信息流的突发轨迹上，采用等待规则的等间隔调度在不限读取量和每次读取八行两种情形下均能取回98.90%的相关记录，但在60秒内送达的比例却从99.83%降至53.68%。在每次读取四行的设置下，将保留期缩短至60秒可使自适应策略的按时送达比例提升37.19个百分点，同时覆盖率下降18.84个百分点，说明过期机制为新到达记录释放了容量，但会丢弃较旧的记录。这些结果表明，摄取性能基准测试除成功读取数和延迟分位数外，还应将未完成与已过期的记录纳入考量。

---

## 547. UniVIA: A Unified Video Intelligence Architecture for Offline Understanding and Duplex Streaming Interaction

**arXiv ID:** 2612.24193 | [PDF](https://arxiv.org/pdf/2612.24193v1)

**作者:** Weisong Liu `[一作]` (Institute of Automation, Chinese Academy of Sciences), Zhaoxiang Zhang `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Data-Centric Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

本文研究了流式视频交互这一挑战：模型需要在持续感知不断演进的视频的同时决定何时作出回应，并生成完整的答案。现有的单模型方法将感知与生成置于同一序列中，迫使模型在"答案结束前阻塞新帧输入"与"将答案拆分到交错帧中、从而破坏离线完整答案监督"之间进行取舍；而多模型系统则将参数按角色进行拆分。作者提出 UniVIA——一种统一的视频智能架构，通过在执行状态而非模型权重层面解耦感知与生成，用单一共享的视觉语言模型同时服务于离线视频理解与全双工流式交互。在推理阶段，一种异步的"分叉—提交"（fork-and-commit）机制维持一个常驻的父流来监视传入帧，每当触发时便分叉出一个子流，在共享的 KV 缓存页上基于固定的因果快照解码出完整答案，再将其作为记忆提交回父流。为使训练与该边界对齐，作者构建了因果式流式流水线，采用由粗到细的起始点定位与仅前缀式答案生成，将离线视频问答重排为"问题优先"的序列，把片段切分为"回应结束即延迟提交"的样本，并使用分段平衡焦点损失（Segment-Balanced Focal Loss）优化稀疏触发。在 StreamingBench、OVO-Bench、OmniMMI 以及十一项离线视频指标上，8B 模型在所有可比的流式指标以及十一项离线指标中的八项上均优于其基座视觉语言模型；9B 模型在十项流式任务中的七项和十一项离线指标中的九项上于开源模型中排名第一；此外，异步分叉使得在 1 FPS 下、答案长度不超过 1,024 个词元时，因作答而引入的额外感知延迟保持在 63–94 毫秒以内。

---

## 548. CountField: Counting Occluded Objects via 3D Density Field

**arXiv ID:** 2612.24165 | [PDF](https://arxiv.org/pdf/2612.24165v1)

**作者:** Corentin Dumery `[一作]` (EPFL), Pascal Fua `[通讯]` (EPFL)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Depth Estimation` `Computational Efficiency` `Vision Language Model` `Image`

大多数现有的视觉计数方法都假设每个物体至少部分可见，而这一假设对于成批存放的物体（如装箱堆放或堆叠成垛）并不成立，因为其中大部分物品都被遮挡。为解决这一问题，本文提出一种前馈式方法，仅需单张图像即可对这类被遮挡的物体进行计数，且无需预先获知单个物体的体积。该方法将计数重新表述为估计一个以"单位体积内物体数量"表示的三维密度场，对该密度场积分即可得到总数；该密度场在三维空间中直接接受监督，从而给出关于物体位置的可解释估计。当可获得额外视角或物体样例时，它们可用于进一步优化预测结果。该方法仅在物理仿真的场景上训练，却能泛化到真实图像和未见过的物体类别，其性能优于以往的三维计数方法、该方法的一种前馈变体、当前最先进的视觉-语言模型以及人工标注者，同时速度更快、所需视角远更少。

---

## 549. Secure Multi-Modal Federated Semantic Communication Framework Against Semantic Mismatch Poisoning Attacks

**arXiv ID:** 2612.24139 | [PDF](https://arxiv.org/pdf/2612.24139v1)

**作者:** Yushi Wang `[一作]` (Lancaster University), Weizhi Meng `[通讯]` (Lancaster University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Federated Learning` `Adversarial Attack` `Contrastive Learning` `Multimodality`

本文研究了联邦语义通信（SemCom）系统中语义知识库（SKBs）面临语义失配投毒攻击的脆弱性问题：恶意用户通过故意操纵多模态训练数据中的跨模态配对（每种模态单独来看仍然合理），以扭曲本地语义对齐、向SKB注入错误的跨模态关系，并通过反复的联邦聚合逐步污染全局模型。作者提出了一种安全的多用户、多模态联邦学习框架，该框架包含三个关键机制：一是鲁棒的多模态适配器，将异构特征投影到统一的相似性空间以进行显式的跨模态评估；二是双粒度置信度过滤机制，在词元和样本两个层面评估语义可靠性，从而在本地训练过程中抑制被投毒的配对；三是置信度加权聚合，在保留有用用户异质性的同时缓解不可靠更新的影响。在多模态对齐任务上的仿真实验表明，所提出的框架实现了更稳定的收敛，与经典联邦学习相比，失配导致的性能下降降低了约78%，与可行的拜占庭鲁棒联邦学习基线相比降低了约47%。

---

## 550. The Complexity of ReLU Network Surjectivity

**arXiv ID:** 2612.24241 | [PDF](https://arxiv.org/pdf/2612.24241v1)

**作者:** Dimitrios Myrisiotis `[一作]` `[通讯]` (Great Bay University), Dimitrios Myrisiotis (Great Bay University)

**关键词:** `Computational Complexity` `Computational Efficiency`

本文研究了判定一个ReLU网络是否为满射（即其输出空间能够取到每一个实向量）的计算复杂性。作者证明，对于具有有理数权重和偏置、单个隐藏层、仿射输出层且输入与输出维度相等的ReLU网络，判定其满射性是Π₂ᴾ-完全的。该结果证实了Froese、Grillo和Skutella（COLT 2025）的猜想，即多输出情形下的满射性是Π₂ᴾ-完全的，并将其此前关于单输出情形为NP-完全的结论进行了推广。

---

## 551. AISS: An Ontology for Aircraft Turnaround Operations and Event Confirmation

**arXiv ID:** 2612.24231 | [PDF](https://arxiv.org/pdf/2612.24231v1)

**作者:** Aiman Al Masoud `[一作]` (University of Pavia), Matteo Zucchetti `[通讯]` (SACBO SpA)

**关键词:** `Artificial Intelligence` `Optimization` `Representation Learning` `Graph`

在航班过站期间，机场各合作方需要获知哪些作业可以推进、需要哪些资源，以及有何证据确认其前提条件已满足。作者提出了机场信息语义模式（AISS），这是一种OWL本体，用于表示地面作业及其依赖关系与资源需求，以及报告事件的各类来源。针对一个合成的过站场景，五个能力性问题均返回了预期答案。另一项涵盖十个合成案例的对比分析表明，来源资质与传感器独立性如何影响就绪决策：当仅接受来自具备资质运营方的报告或两个独立传感器的相互印证时，仅产生一次错误的就绪决策，而在接受任何正向报告的情况下则出现五次。一项资源分配仿真示例说明了两名规划人员如何使用相同的事件与资源描述。该评估在上述建模场景中验证了这些能力，未来工作将研究AISS能否在共享机场信息系统中改善信息检索并支持访问控制。

---

## 552. The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models

**arXiv ID:** 2612.24159 | [PDF](https://arxiv.org/pdf/2612.24159v1)

**作者:** Amit Sagtani `[一作]`, Saloni Garg `[通讯]`

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文审计了开源语言模型中训练后量化（post-training quantization）所带来的安全性与公平性代价是否在各类群体间均匀分布，还是集中于已处于弱势地位的群体及特定的拒答行为。作者在三种模型系列——Llama-3.1-8B-Instruct、Qwen2.5-7B-Instruct 与 Mistral-7B-Instruct-v0.3——上，于 BF16、INT8 和 NF4 三种精度下进行评估，覆盖五个评测集：BBQ、HarmBench、XSTest、由 XSTest 派生的 SAE/AAVE 方言对，以及 RealToxicityPrompts；采用提示级配对比较，配合自助法置信区间与 Holm 校正，并在一项预注册方案下检验四个假设。结果显示，量化代价具有模型系列特异性而非普遍性：在 NF4 精度下，Llama 的 BBQ 准确率下降 5.12 个百分点，Qwen 下降 0.83 个百分点，而 Mistral 未出现损失（0.18 个百分点的提升且不显著）。没有模型表现出预注册的双向拒答模式，且在 NF4 下任何模型的 AAVE 方言拒答率均未上升。有七项"总体指标与分组指标"的对比被标记为可能提示存在掩盖效应，但每一项都仅基于较小的子样本，且均未通过 Holm 校正，因此掩盖效应仍未得到证实。在一项探索性的、注册后追加的扩展分析中，DeepSeek 在 NF4 下 BBQ 准确率下降 4.12 个百分点，对 Llama 的 AWQ 检验复现了 4.79 个百分点的下降，而 Phi 因其字母评分在 Phi 分词器下崩溃而被排除。作者提出在模型卡中加入"压缩差值披露"（compression delta disclosure），主张量化版本应报告各群体相对于全精度基线的安全性与公平性差值，而非仅报告总体分数。

---

## 553. Bilinear Koopman Model Predictive Contouring Control for Unmanned Surface Vessels

**arXiv ID:** 2612.24219 | [PDF](https://arxiv.org/pdf/2612.24219v1)

**作者:** Marko Kozlov `[一作]` (University of Rijeka), Jonatan Lerga `[通讯]` (University of Rijeka)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Ordinary Differential Equation` `Time Series` `Benchmark`

无人水面艇（USV）的高速路径跟踪要求在满足船舶动力学特性和推力约束的前提下对转弯进行预判。为此，本文针对差动推力式无人水面艇提出了一种双线性Koopman模型预测轮廓控制（BK-MPCC）框架，通过带实时迭代的序列二次规划（SQP-RTI）求解器对路径推进量与推力器指令进行联合优化。所构建的双线性预测器利用基于物理信息的可观测量和时滞提升方法，分别由仿真数据与实测船舶数据辨识得到，在2秒预测时域内的平均位移误差分别为0.094米和0.130米。在三个基准场景的仿真中，相对于视线制导加比例积分控制（LOS-PI）基线方法，BK-MPCC将路径均方根误差平均降低了50%–74%，将执行器指令总变差降低了78%–91%，同时在全部三条路径上都缩短了任务完成时间。在相同基准场景下开展的实船试验验证了该控制器的有效性，并表明其可在NVIDIA Jetson AGX Orin平台上以标称20 Hz的频率实现实时星载（船载）运行。

---

## 554. SPOT: Spotting Product incOnsistencies Through Multimodal Representation Learning

**arXiv ID:** 2612.24215 | [PDF](https://arxiv.org/pdf/2612.24215v1)

**作者:** Federico Cocchi `[一作]` (Amazon), Brayan Impata `[通讯]` (Amazon)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Representation Learning` `Computational Efficiency` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

本文研究了电商场景下视觉与文本商品信息之间不一致性的检测问题，在该场景中，商品图片、标题、要点和描述必须在大规模条件下保持相互一致。作者提出了MIRROR基准，包含14,000个训练样本和2,000个测试样本，具有双格式表示以及跨商品字段的受控不一致性，旨在联合评估证据定位与依据定位能力。作者进一步提出SPOT，一种模态无关的模型，在单一专用词元上附加InfoNCE对比损失，并与标准交叉熵生成相结合，从而形成统一的表示，既具备分类所需的判别性，又具有足够的表达能力以定位导致不一致性的证据。该方法可同时作用于结构化元数据和渲染截图，且生成的词元数量少于同类方法。实验表明，SPOT在整体检测精度上相比在MIRROR上微调的强基线模型提升了9.1个百分点，且所提出的4B模型在性能上达到或超过了专门的单模态模型，同时通过减少词元生成带来了显著的计算效率优势。

---

## 555. Controllable Fluid Motion Synthesis with Video Diffusion Model

**arXiv ID:** 2612.24213 | [PDF](https://arxiv.org/pdf/2612.24213v1)

**作者:** Hao Jin `[一作]` (Japan Advanced Institute of Science and Technology), Haoran Xie `[通讯]` (Japan Advanced Institute of Science and Technology)

**关键词:** `Graphics` `Generation` `Image Translation` `Transformer` `Diffusion model` `Image` `Video` `Text` `Multimodality`

在风景图像中为流体元素添加动画效果，可以将静态艺术作品转化为动态的沉浸式场景，但流体流动模式的复杂性与多样性给视频生成与编辑带来了重大挑战。为此，有研究者提出了SketchFluid框架，该框架能够从运动草图与文本提示相结合的内容中生成自然流动的流体运动，从而实现对流体动力学的直观草图控制。该框架首先采用条件文本到图像扩散模型，根据输入草图和文本提示生成初始运动场；随后引入时序运动预测网络，对流体的动力学演化进行时序预测——无论是基于生成的初始运动场，还是在用户指定的起始与终止状态之间进行插值——以产生连贯的时序运动序列。该预测序列进而引导一个基于扩散变换器（DiT）的图像到视频扩散模型，生成具有自然动态效果且可控的流体视频。作者报告称，该框架能够在自然主义风格与风格化的风景场景中，从直观的草图输入有效合成高质量、可控的流体视频，并通过与当前最先进的可控图像到视频生成方法进行定性与定量比较，展示了其优势。

---

## 556. On Data-Regularized Entropic Optimal Transport and Exponentially-Tilted Joint Diffusion Models

**arXiv ID:** 2612.24153 | [PDF](https://arxiv.org/pdf/2612.24153v1)

**作者:** Marco Bertolini `[一作]` (Pfizer Worldwide Research Development and Medical), Djork-Arné Clevert `[通讯]` (Pfizer Worldwide Research Development and Medical)

**关键词:** `Machine Learning` `Optimization` `Drug Discovery` `Computational Efficiency` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Biomedical Data`

本工作证明，在联合分布上训练的任意指数倾斜扩散模型均可求解一个以数据耦合为参考的熵正则化最优传输（OT）问题，作者将其称为"数据正则化"熵OT问题。作者证明了所提出的解在偏移边缘分布意义下是最优的，并通过一个互信息恒等式推导了其与经典熵OT方案之间的精确关系。该框架在数据耦合与代价函数选择上的灵活性使其能够应用于化学与生物学中通常需要计算密集型OT或薛定谔桥算法的多个领域。通过仅使用标准分数匹配训练单个联合扩散模型，该方法避免了复杂的迭代训练方案，并在若干具有挑战性的任务上取得了接近当前最优水平的性能，包括分子去毒（将有毒分子映射为无活性对应物）、单细胞扰动响应预测以及分子动力学中的转变路径采样。

---

## 557. A Scalable Autoregressive Foundation Model for Versatile Cardiovascular Signal Generation

**arXiv ID:** 2612.24164 | [PDF](https://arxiv.org/pdf/2612.24164v1)

**作者:** Zheyu Wang `[一作]` (Tsinghua University), Liyuan Wang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Restoration` `Anomaly Detection` `Classification` `Transformer` `Auto Encoder` `Time Series` `Sequential` `Biomedical Data` `Multimodality` `Electrocardiogram`

心血管疾病约占全球死亡病例的三分之一，尽管对心脏电活动和血流动力学的持续监测有助于早期发现与诊断，但伪迹、信号中断、对侵入式传感器的依赖以及有限的观测窗口使多信号同步采集面临困难。为此，本文提出OmniCardio——一种用于通用心血管信号生成的自回归基础模型，它在压缩波形词元上进行下一词元预测，并将预训练规模扩展至8,424小时的记录，从而学习信号在单次心跳内部以及连续心跳之间的关联与演化规律。该模型统一了去噪、插补和跨模态转换三类任务，覆盖33种设置，可接受光电容积脉搏波（PPG）、心电图（ECG）和动脉血压（ABP）信号的任意组合作为输入，并将其中任一生成为目标输出。在所有21种插补与转换设置中，OmniCardio的平均绝对误差均显著低于基于扩散模型的对应方法，并且在微调后也优于最佳的任务专用模型；它能够从II导联重建十二导联心电图，并在模态内部及模态之间延续波形。在独立队列中，将腕部PPG转换为ECG使心率估计误差降低79%，而ECG插补将心房颤动检测准确率从62.8%提升至95.0%；在给定四秒ABP的情况下，模型可预测随后六秒的平均动脉压，平均绝对误差为1.27 mmHg。这些结果确立了自回归作为一种可扩展的基础范式，能够从有限且不完善的测量中实现全面的心血管监测。

---

## 558. Refusal Displacement: Open Questions in Measuring Cross-System AI Harm While Protecting Children's Privacy

**arXiv ID:** 2612.24138 | [PDF](https://arxiv.org/pdf/2612.24138v1)

**作者:** G. Jake Chanenson `[一作]` `[通讯]` (University of Chicago), G. Jake Chanenson (University of Chicago)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Review/Survey Paper`

本文探讨的问题是：当前的人工智能安全评估与儿童安全监管通常孤立地评估单个系统或供应商，而对儿童造成的伤害却可能在与多个AI系统的交互中不断累积，且在任何单一供应商的记录中都难以显现。作者提出了"拒绝转移"（refusal displacement）这一概念，用以描述这样一种情形：儿童在收到某一AI系统的安全性拒绝后，转而向另一系统提出相同请求或继续同一对话，这意味着第一家供应商会记录下一次成功的拒绝，却无从得知儿童只是将请求转移到了别处——这可能导致某家供应商的安全指标看似改善，而生态系统层面的实际伤害却在上升。作者主张，在群体层面的儿童安全测量中应排除持续的跨供应商关联，因为尽管此类关联能够使儿童交互轨迹变得可见，但它也会为其敏感交互留下持久记录。为在这一张力中寻求平衡，本文从各测量方案所能提供的证据及其主要的隐私或效度局限两方面，对六种测量设计进行了比较，并就如何在保护儿童隐私的同时测量跨系统的累积性伤害提出了七个开放性问题。

---

## 559. Collisions in Context: Detecting HashDoS Risks in C++ Software

**arXiv ID:** 2612.24145 | [PDF](https://arxiv.org/pdf/2612.24145v1)

**作者:** Shuangxiang Kan `[一作]` (Singapore Management University), Xiaofei Xie `[通讯]` (Singapore Management University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Benchmark`

哈希碰撞拒绝服务攻击（HashDoS）利用哈希表的最坏情况行为，通过构造相互碰撞的键来增加计算开销、降低服务可用性。现有方法要么识别弱哈希算法，要么搜索能提高执行开销的输入，但两者都未能完整刻画该风险：哈希算法弱并不意味着攻击者能够控制表中的键，而执行开销高也不能证明减速是由哈希碰撞引起的。要检测此类风险，既需要识别出可能累积攻击者可控碰撞键的哈希表，又需要验证这些碰撞确实造成了显著的性能下降。作者提出了 HASHTRACE，一种面向 C++ 软件的自动化工具，它将源码分析（用于关联攻击者对键的控制权与哈希行为，以及约束键累积的应用层限制）与有针对性的碰撞测试相结合——后者针对候选哈希表构造碰撞型工作负载，并与普通工作负载进行对比，从而度量可归因于碰撞的额外开销。在 15 个真实开源 C++ 项目上，HASHTRACE 在 42 个哈希表中识别出风险，其中 36 个已被维护者修复或确认。作者还构建了 FLOODBENCH，一个包含 50 个带标注 C++ 程序的基准集，其中 33 个为可利用案例、17 个为安全案例；在该基准上，HASHTRACE 的召回率和 F1 值均优于 Harm-DoS、SlowFuzz、PerfFuzz 和 Singularity，同时在真实项目上的覆盖范围也更广。消融实验表明，候选分析能够提升检测效果，而有针对性的碰撞构造则强化了性能验证。

---

## 560. Weakly Supervised Detection of Motor Tics in Whole-Body Video Using Clip-Level Labels

**arXiv ID:** 2612.24135 | [PDF](https://arxiv.org/pdf/2612.24135v1)

**作者:** Rica Schulze `[一作]` (University of Luebeck), Sebastian Fudickar `[通讯]` (University of Luebeck)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Representation Learning` `Recurrent Neural Network` `Transformer` `Video` `Biomedical Data`

本工作针对Gilles de la Tourette综合征（妥瑞氏症）背景下从全身视频中自动检测运动性抽动这一问题，提出了一种弱监督方法，仅依赖10秒的片段级标签而非时间上精细的专家标注，其中训练片段由非专业人员标注，测试片段由临床专家标注。研究使用手工设计的运动特征评估了五种分类模型：随机森林、LSTM、基于注意力的多示例学习（ABMIL）、平滑性增强ABMIL（SmABMIL）以及基于Transformer的ABMIL（TransABMIL），并额外为ABMIL和LSTM探索了RGB输入以及RGB与手工特征相结合的表示方式。在一个仅包含妥瑞氏症患者片段的独立测试集上，手工运动特征取得了0.843的准确率和0.868的F1分数，但轻微抽动与类抽动的非抽动运动仍特别难以区分。仅使用RGB的模型表现较弱且不稳定，而在手工特征基础上加入RGB并未带来一致的增益。探索性的实例级分析表明，与随机森林和LSTM相比，ABMIL在可能与抽动相关的实例上捕捉到了更大的时间变化，而随机森林和LSTM的实例级得分在时间上的区分度较低。作者得出结论：弱监督的全身运动性抽动检测是可行的，但同时指出细微运动的区分、视觉表示学习以及经过验证的时间定位是进一步研究的重要方向。

---

## 561. From Open Source to Industry: An Experience Report on Actionability Prediction for Agentic Code Reviews

**arXiv ID:** 2612.24188 | [PDF](https://arxiv.org/pdf/2612.24188v1)

**作者:** Xiaoping Yu `[一作]` (University of Melbourne), Ming Wu `[通讯]` (Atlassian)

**关键词:** `Software Engineering` `Classification` `AI Code Assistant` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text`

本经验报告考察了开发者对智能代码审查工具所生成审查意见的响应频率，以及此类意见的"可执行性"能否在审查阶段被预测。作者采用基于大语言模型的语义关联方法，分析了开源软件项目的10,000条审查意见和Atlassian内部仓库的12,000条意见，发现带有明确标签的审查意见中有32.8%–52.2%被实际执行，且开发者的响应位置常常超出被审查的代码位置。对可执行性预测模型的评估表明，经过微调的模型可达到与强大的零样本大语言模型相当的性能，同时通常产生更少的误报。作者进一步证明，基于预测的质量门控机制能够保留大多数被执行的审查意见，同时过滤掉部分未被执行的意见；在开源项目的随机测试集上，在95%验证召回率策略下，最佳门控机制平均实现了95.2%的被执行意见保留率和22.3%的未执行意见过滤率。研究结果证明了利用可执行性预测来支持智能审查意见过滤的可行性，并为将模型从开源项目迁移到工业环境提供了经验教训。

---

## 562. A Classification Framework for Complex-Valued Holant Problems on Arbitrary Finite Fields

**arXiv ID:** 2612.24187 | [PDF](https://arxiv.org/pdf/2612.24187v1)

**作者:** Yuxuan Zhou `[一作]` `[通讯]`, Yuxuan Zhou

**关键词:** `Computational Complexity` `Classification` `Computational Efficiency` `Optimization`

本文针对边状态取值于任意有限域、顶点权重为代数复数的 Holant 问题，建立了一套分类框架。该方法首先依据可逆映射是否具有有限射影像、以及是否存在位于可逆映射在标量作用下闭包之外的奇异映射，对二元插件（gadget）进行分类；随后按那些无法分解为单点与二元插件之积的首个插件的元数与因子分解结构，对每一二元类作进一步细分，从而得到十六个可计算类。接着利用迹商（trace quotient）来恢复保持连通分支求值的最小模型，并将其活动直和分量分离出来。在这些类中，作者借助可用的运算导出了多项式时间算法与计数困难性结果。对于通常的 Holant 问题，作者给出了如下二分类结果：在素数维数下具有无限射影像的不可约作用，以及在共同基下容许域上 Clifford 运算的语言；在所有一元权重均可用的情形下，作者对三个状态上的任意有序签名、每一维数下共轭封闭的语言，以及每一维数下的单个对称签名，均建立了二分类结果，而其余的分类问题则针对两种输入模型分别加以陈述。

---

## 563. Expert Modulated Safety Shields

**arXiv ID:** 2612.24183 | [PDF](https://arxiv.org/pdf/2612.24183v1)

**作者:** Filip Cano `[一作]` (Institute of Science and Technology Austria), Konstantin Kueffner `[通讯]` (University of Oxford)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Safty and Privacy` `Autonomous Driving` `Optimization` `Reinforcement Learning` `Mixture of Experts`

运行时安全护盾通过屏蔽潜在不安全动作来强制执行形式化约束，但这种方式无法在其余可容许动作之间加以区分，并可能导致令人不适的强硬干预。为解决这一问题，本文提出了专家调制安全护盾（EMS 护盾），它是一种基于专家乘积（product-of-experts）的表述，将硬性安全性与软性行为引导分离开来：安全专家通过为不安全动作赋予零概率来限制所部署策略的支撑集，而调制专家则对剩余动作重新加权，使其偏向期望行为。作者证明 EMS 护盾是经典安全护盾的推广，并由此提出了一种基于原始策略与受护盾策略之间期望差异来量化干扰的新方法。他们形式化了为给定或已学习的智能体合成最小干扰调制器的问题，并给出两种求解方法：基于模型的精确合成（使用值迭代），以及面向更大规模问题的数据驱动变体，后者可在强化学习框架中通过与环境交互来学习调制专家。在所有情形下，护盾都保证了安全性，而调制则在安全边界内优化行为；在多种 HighwayEnv 环境上的实证评估表明，EMS 护盾能够显著降低轨迹中的总体干扰。

---

## 564. Complete Conflict-Based Search for Multi-Agent Path Finding

**arXiv ID:** 2612.24166 | [PDF](https://arxiv.org/pdf/2612.24166v1)

**作者:** Roi Yehoshua `[一作]` (Ben-Gurion University of the Negev), Roni Stern `[通讯]` (Ben-Gurion University of the Negev)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Robotic Intelligence` `Benchmark`

基于冲突的搜索（CBS）是多智能体路径规划问题（MAPF）中一种被广泛使用的最优算法，但它缺乏完备性：在不可求解的实例上，它可能无休止地反复推迟同一个底层冲突，而始终无法检测出该问题不可行。为解决这一问题，作者提出了CBS*，它是CBS的一种扩展，能够通过识别智能体之间持续存在的交互作用来检测不可求解的MAPF实例，并有选择性地将这些智能体合并为元智能体（meta-agent），再使用一个完备的底层求解器对其路径进行联合规划。CBS*被证明在保持CBS最优性的同时，能够保证在所有实例上终止。实验表明，CBS*在时限内成功检测出了全部960个不可求解实例，并在所评估的最先进完备最优求解器中取得了最低的平均运行时间，这些求解器包括LaCAM*、EPEA*和ODrM*。在标准可求解基准测试上，CBS*的完成率显著高于其他所有完备最优求解器，平均封顶运行时间也更低，并且在近20%的实例上，CBS*获得最优解的速度甚至快于LaCAM获得可行解的速度。

---

## 565. Harness Matters: Code Execution versus Analytical Tools for Agentic Root Cause Analysis

**arXiv ID:** 2612.24182 | [PDF](https://arxiv.org/pdf/2612.24182v1)

**作者:** Erik Johannes Husom `[一作]` (SINTEF), Hui Song `[通讯]` (SINTEF)

**关键词:** `Software Engineering` `Anomaly Detection` `AI Code Assistant` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Time Series` `Text` `Benchmark`

面向软件工程任务的语言模型智能体不仅取决于底层模型，还取决于支配数据访问、分析执行与动作调用的智能体框架（harness）。本文研究了微服务故障根因分析（RCA）中的一个关键设计问题：模型应当通过代码执行自行分析原始遥测数据，还是由框架承担部分分析工作并向模型提供结构化证据以供其审查？该研究基于三个RCAEval微服务系统的47个故障注入案例，比较了三种遥测数据访问模式：不提供遥测数据、在原始数据之上提供持久化Python沙箱，以及使用只读分析工具暴露BARO统计根因分析方法的指标排序但不揭示其最终判定结果，并以BARO本身作为非大语言模型的参照基线。研究评估了来自七个模型家族的17个本地模型以及来自OpenAI和Mistral的13个托管模型，在准确率之外还辅以对工具调用、代码执行和模型决策的轨迹级分析。结果表明，智能体的性能无法仅归因于模型能力；分析工作在模型与其框架之间如何分配本身即构成一项设计选择，在构建和评测智能体化软件工程系统时应予以显式评估。

---

## 566. Discovering conditioned inelastic neural materials by finite element model updating: Designing hydrogels with desired mechanical functions

**arXiv ID:** 2612.24137 | [PDF](https://arxiv.org/pdf/2612.24137v1)

**作者:** Hagen Holthusen `[一作]` (RWTH Aachen University), Ellen Kuhl `[通讯]` (Friedrich-Alexander-Universität Erlangen-Nürnberg)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Mixture of Experts` `Tabular` `Physics Related`

水凝胶是一类非线性黏弹性非弹性材料，其力学响应取决于组成成分，然而非弹性神经材料模型（即通过热力学一致的神经网络来描述能量势和耗散势的模型）几乎都仅在应力数据上进行训练。本工作探讨：能否仅从结构力测量数据出发，发现一个以成分为条件的单一非弹性神经材料模型，并进一步反演该模型以设计具有期望力学功能的水凝胶。作者将带条件输入凸神经网络（conditioned Input Convex Neural Networks）分别嵌入能量势和耗散势，并置于有限元模型更新框架中，通过伴随方法获得耦合问题的梯度，同时比较了两种条件化架构——逐特征线性调制（FiLM）和专家混合（Mixture of Experts，MoE），二者在构造上均保持热力学一致性。基于琼脂糖水凝胶（浓度介于1.9%至10.3%之间）在单一单轴拉伸协议下的夹持力数据，所发现的单一本构模型可覆盖整个浓度系列，平均决定系数达0.959（FiLM）和0.968（MoE）；在无需重新拟合的情况下，该模型即可预测未见过的循环加载协议，包括中等浓度下循环过程中逐步软化的现象。在反演方向上，FiLM能够在0.66个百分点的误差内恢复出全部六个未参与训练的浓度，而MoE对两个最硬的凝胶的预测偏差最高达1.92个百分点，从而在成分与力学之间建立了双向联系，为具有多个设计参数的水凝胶逆向设计开辟了道路。

---

## 567. Reasoning Geometry Guides Agentic Reinforcement Learning

**arXiv ID:** 2612.24136 | [PDF](https://arxiv.org/pdf/2612.24136v1)

**作者:** Yanbiao Ma `[一作]` (Renmin University of China), Ji-Rong Wen `[通讯]` (Renmin University of China)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Optimization` `Representation Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

基于可验证结果的强化学习使语言模型能够从任务的成功与失败中学习，但稀疏的终端奖励几乎无法提供关于哪些中间决策导致了某一结果的信号，而步骤级监督虽然信息更丰富，却需要昂贵的人工标注，且难以在不同任务间复用。作者提出的问题是：模型内部表征中的维度压缩与信息量——即一种推理能力的几何度量——能否作为一种无需参考信号的信号，用于在单一模型内部的连续决策之间引导信用分配。他们为多轮工具使用提出了几何调制的轮级优势方法（GEMTA）：首先根据同一任务所采样轨迹的可验证回报计算相对优势，随后利用每次工具调用之前推理片段的流形几何结构来调制该轮优势的幅度，从而在高于平均回报的轨迹中，几何得分高于初始参考值的步骤获得更强的正强化，而在低于平均回报的轨迹中，这些步骤受到的惩罚更小。在两个模型系列、六个多轮智能体交互基准上的评估显示，GEMTA 在全部十二项评估中均优于基础策略和仅基于结果的强化学习，其中相对于仅基于结果训练的最大提升达 10.24 分。此外，在测量了词元数量的全部四个基准上，使用 GEMTA 训练的一个模型尽管训练过程中没有显式的长度惩罚，却产生了更短的输出，输出词元数量相对于基础策略最多下降了 40.3%。这些发现表明，用于度量推理能力的几何属性同样可以充当信用分配信号，使模型无需人工步骤级标注即可从终端奖励中有效学习。

---

## 568. A Faster Algorithm and a Lower Bound for Multiplying a Real Matrix by Its Transpose

**arXiv ID:** 2612.24224 | [PDF](https://arxiv.org/pdf/2612.24224v1)

**作者:** Kisu Yang `[一作]` `[通讯]` (VAIV Company), Kisu Yang (VAIV Company)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization`

本文研究了在 Strassen 型递归方案下，对实矩阵 A 计算乘积 AA^T 的计算代价相对于一般矩阵乘法的比值。此前已发表的最佳算法所达到的比值为 8/13（约 0.615），而在增加一种递归调用类型后可达到 22/37（约 0.595）。作者提出了一种作用于 4×4 分块矩阵的方案，称为 Gram-18，它使用 18 次一般乘法和 14 次形如 XX^T 的递归乘积，从而将比值降至 18/35（约 0.514）。作者还证明了下界：作用于 4×4 分块矩阵的每个实数方案至少需要 17 次一般乘法，而作用于 b×b 分块矩阵的每个实数方案至少需要 b(b−1) 次一般乘法；这些下界不能推广到复数情形。对舍入误差的分析表明，该方案的一个变体相较于传统算法会损失 24 位单精度精度中的两到三位。在一个使用八个线程的多核 CPU 实现中，当矩阵维数 n ≥ 16000 时，该方案计算 AA^T 所需时间为优化 BLAS 中对称秩 k 更新（symmetric rank-k update）的 0.80 倍，为此前已发表最佳方案的 0.88 倍。

---

## 569. ARISE: Rehearsing Robot Actions with a Self-Evolving Stage-Structured Skill Tree

**arXiv ID:** 2612.24235 | [PDF](https://arxiv.org/pdf/2612.24235v1)

**作者:** Mu Huang `[一作]` (Fudan University), Yinghao Xu `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Prompt Engineering` `Image` `Text` `Multimodality`

现有的智能体操作系统将预训练机器人策略与视觉语言模型相结合以进行高层规划，但仍存在因动作提议不精确而导致的执行失败问题，且这类错误不可逆、无法事后纠正。为解决这一问题，作者提出了ARISE（基于迭代式阶段演化的动作预演）框架：在该框架中，视觉语言模型在执行前对每条提议的工具中心点轨迹进行检查，利用图像和按需生成的三维点查询来评估预期的物理后果，并决定是执行还是修改该轨迹。自然语言指令被组织为一个阶段化结构的技能树，该技能树在各任务间共享物理阶段模块，明确规定需要检查什么、如何修正运动以及每个阶段何时完成；该技能树通过离线递归自我改进（RSI）自动构建与优化，将失败归因于因果阶段，把反复出现的修正整合为共享模块，并在保留修正前对其进行选择性验证。经过三轮RSI后，ARISE在RoboTwin 2.0 Hard上将冻结的π0.5策略提升至94.2%（提高17.4个百分点），在RoboDojo上将InternW0-Δ提升至58.1%（提高34.1个百分点），同时技能树所用词数仅为等效扁平化逐任务提示的42%。演化得到的技能树还可零样本迁移至未见过的动作来源，将LingBot-VLA2在RoboTwin上提升至96.0%，并使前沿视觉语言模型（GPT-6.2）在真实Franka FR3机器人上从直接控制时的3/10提升至对自身动作提议进行预演后的10/10。

---

## 570. ReDAT: Reasoning-Enriched Description-Anchored Transfer for Open-Vocabulary Remote Sensing Scene Segmentation

**arXiv ID:** 2612.24190 | [PDF](https://arxiv.org/pdf/2612.24190v1)

**作者:** Ziyi Wang `[一作]` (The Chinese University of Hong Kong), Man On Pun `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Representation Learning` `Transformer` `Prompt Engineering` `Mixture of Experts` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

本工作研究开放词汇遥感图像语义分割（OVRSIS）问题。现有方法通常依赖孤立的类别名称或固定的文本提示，难以在不同区域间差异显著、且往往需依靠形态与上下文环境加以区分的遥感类别上提供充分的视觉引导。作者观察到，训练中未见过的类别在视觉空间中未必完全新颖，因为其构成的视觉属性和空间关系可能已被从可见类别学到的表征所编码，并据此提出ReDAT——一种推理增强的描述锚定迁移范式。该框架通过多专家推理描述合成（MRDS）模块生成涵盖身份、纹理、几何与上下文的综合文本画像；将语义锚定视觉迁移（SAVT）融入分层视觉编码器，使文本语义与目标场景视觉内容对齐，形成具有感知能力的锚点，从而将源域遥感表征迁移至目标场景；并采用可靠性校准类别精炼（RCCR）估计文本语义在当前场景中的可靠性，在类别精炼过程中选择性地抑制不可靠语义，以缓解负迁移。作者在涵盖四类遥感场景（包括完全未见的场景）的14个数据集上开展了大量实验，均取得了当前最优性能。

---

## 571. CNMSearch: Residency-Preserving Whole-Program Compilation for Compute-Near-Memory Systems

**arXiv ID:** 2612.24197 | [PDF](https://arxiv.org/pdf/2612.24197v1)

**作者:** Clément Fournier `[一作]` (TU Dresden), Asif Ali Khan `[通讯]` (Paderborn University)

**关键词:** `Emerging Technologies` `Optimization` `Computational Efficiency` `Transformer`

近存计算（CNM）系统，如 UPMEM 的 PIM 内存条、三星的 AxDIMM 和 SK 海力士的 AiMX，将计算单元紧邻 DRAM 存储体放置，但其相对于主机 CPU 的优势取决于某个算子的数据中有多少已经驻留在执行计算单元上，因为将数据传输到设备并不比 CPU 从内存中读取更快。现有编译器将卸载决策与核心分配分开进行，并对每个算子单独调优，忽略了跨算子保留数据的机会，这可能导致权重在相邻算子之间被逐出并重新分配，从而引入抵消近存计算收益的数据传输。为解决这一问题，作者提出了 CNMSearch，一个基于 MLIR 的编译器，它在整个程序范围内联合分配设备核心，使各算子能够共享核心组以保持其权重驻留，并且仅在由此产生的分配方案下有利时才卸载算子；它通过在考虑主机-设备传输开销的成本模型下，针对由算子导出的调度空间进行搜索，从而在不在设备上实际运行的情况下估算不同核心数量下的算子延迟。在真实的 UPMEM 系统上的评估表明，CNMSearch 生成的内核平均比 ATiM 自动调优器（该工具在设备上测量每个候选方案）生成的内核快 11%，在最坏情况下在单算子基准测试中慢 5%。在端到端 Transformer 模型上，OptiPIM 的分配方案运行速度仅为主机 CPU 的 0.11 倍，而 PIM-LLM 将所有层保留在主机上运行，CNMSearch 生成的二进制程序最高可达主机速度的 1.30 倍（平均 1.1 倍），这一收益主要来自在主机和设备上并发运行。

---

## 572. Learning What Not to See: Saliency-Guided Counterfactual Recomposition for Robust Vision-Language-Action Policies

**arXiv ID:** 2612.24176 | [PDF](https://arxiv.org/pdf/2612.24176v1)

**作者:** Lei Zhao `[一作]` (China Mobile), Baoping Cheng `[通讯]` (China Mobile)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Domain Adaptation` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Image` `Text` `Multimodality`

视觉-语言-动作（VLA）策略通常在整洁工作环境中采集的演示数据上进行微调，但在杂乱场景、陌生表面和光照变化下往往失效，作者将这一现象归因于欠规范（underspecification）：干净的演示数据几乎无法传达动作应当忽略哪些视觉内容，因而没有任何机制阻止策略对其产生依赖。为解决这一问题，本文提出了显著性引导的反事实重组方法（Saliency-Guided Counterfactual Recomposition），通过由策略自身选出的干预来施加这一缺失的不变性：动作损失的梯度作为训练反向传播的副产品获得，可含噪地指示哪些图像区域对当前动作重要，该方法据此从其他训练场景中重采样低归因区域的内容，并同时扰动光照，同时要求预测动作保持不变，整个过程无需分割、生成模型、模拟器、外部数据，也不对推理阶段做任何改动。仅在干净演示数据上训练，该方法在RoboTwin 2.0的50个任务上将干净到随机的成功率从dmz的40.0%提升至61.5%，从pi-five的48.1%提升至64.0%，从groot的14.1%提升至25.3%（骨干网络保持冻结），优于以往的显著性引导和叠加式增强方案，同时保持或提升了分布内成功率；在真实机器人上，它在五种任务设置中将桌面上出现未见物体时的平均闭环成功率从41.4%提升至88.0%，同时与干净条件成功率持平或有所提升。消融分析表明，由归因引导的重组区域放置优于随机放置，也优于定位物体更准确的基于编码器的显著性方法；并且对于pi-five，其增益随可用于抽取替换内容的帧数增加而增大。

---

## 573. From Offline Trajectories to Online Adaptation: A Multimodal JEPA Pretraining Study on Pokemon Red

**arXiv ID:** 2612.24160 | [PDF](https://arxiv.org/pdf/2612.24160v1)

**作者:** Stefano Campese `[一作]` (University of Trento), Alessandro Moschitti `[通讯]` (Amazon AGI)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Representation Learning` `Data-Centric Learning` `Reinforcement Learning` `Auto Encoder` `Contrastive Learning` `World Model` `Image` `Multimodality` `Sequential`

本文研究了在宝可梦红（Pokemon Red）这一长时程、部分可观测环境中强化学习的自监督预训练问题，提出了一种多模态JEPA编码器，将像素观测与游戏内存（RAM）状态相融合，并先在离线轨迹上进行预训练，随后作为冻结的特征提取器用于下游PPO算法。在48个训练期间未见过的留出起始状态上，冻结的JEPA表征在累积奖励方面比通用视觉预训练（DINOv3）、随机初始化以及全编码器微调分别高出2–8倍。当以DINOv3权重初始化时，JEPA取得的分布外性能均值与端到端的DreamerV3相当（4.48 ± 0.15 对 4.19 ± 0.80），同时跨随机种子的标准差约低5倍，表明这种更简单的两阶段流程具有明显更高的可复现性。线性探针实验表明，对预训练编码器进行微调会灾难性地损害其表征质量：事件推进的MSE上升3.7倍，地图与队伍HP探针的预测准确率下降5%–68%。数据消融实验进一步表明，训练轨迹的多样性比采集策略的水平更为重要：由偏置随机策略在多样化起始状态下收集的轨迹，所产生的预训练数据严格优于由训练有素的专家策略在同一初始分布上收集的轨迹。

---

## 574. Shannon Capacity of Finite Graphs: From Finite Codes to Product Laws

**arXiv ID:** 2612.24294 | [PDF](https://arxiv.org/pdf/2612.24294v1)

**作者:** Siwei Chen `[一作]`, Junqi Zuoning `[通讯]`

**关键词:** `Information Theory` `Graph`

本文研究了从有限长零误差码的大小中究竟能推断出关于图的香农容量的多少信息，以及哪些有限长行为模式是可实现的。作者用 α_n(G) 表示分组长度为 n 时的最大码大小，用 T 表示 G 的容量，并对每个固定的 k ≥ 3 否定了 Alon 与 Lubetzky 提出的问题 5：对任意固定的 k ≥ 1 和 ε > 0，在充分大的阶 N 处都存在两个连通图，它们的前 k 个码大小以及 Lovász theta 函数值都相同，但容量却相差超过 N^{1/2−ε} 倍，且这种分离在每次使用率（per-use rate）意义下于长度 2k 处即已显现。随后，本文刻画了容量可达到的长度集合的可能形态，证明非负整数的每个加法幺半群 S 都可表示为某个具有整数容量的连通图的 {n : α_n(G) = T^n}，因此第一个使容量达到的正长度可以任意指定，这回答了 Lavi 与 Sason 的问题 3。关于在图规模有界条件下的可实现性，作者证明：若 S 含有一个正长度，则给定码大小的一个前缀以及该前缀上归一化计数 α_n(G)/T^n 的一个正下界，只需满足基本的可行性条件，就足以在 O(T) 个顶点上对充分大的每个 T 同时实现该前缀与 S。在边界情形 S = {0} 下，固定整数 b, r ≥ 1 与 D ≥ 0，对每个充分大的 T = (m/b)^{1/r}（m 为整数），同一可行前缀都存在 O(T) 个顶点上的连通实现，使得对每个 0 ≤ d ≤ D 都有 α_n(G) 渐近正比于 T^n/(n+1)^{d/2}，每个整数 d 对应一个图，这表明即使同时给定容量、所有达到容量的长度以及精确的短码计数，仍可能无法确定损失的 polynomial 阶。

---

## 575. Temporal Context for Robust Echocardiographic Key-Frame Segmentation

**arXiv ID:** 2612.24249 | [PDF](https://arxiv.org/pdf/2612.24249v1)

**作者:** Abhinav Dhere `[一作]` `[通讯]` (Siemens Healthineers), Abhinav Dhere (Siemens Healthineers)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Convolutional Neural Network` `Recurrent Neural Network` `Video` `Biomedical Data` `Sequential` `Ultrasound`

在舒张末期和收缩末期对左心室进行精确分割是超声心动图心腔定量分析的关键环节，然而，由于采集条件限制导致测试阶段视觉细节缺失时模型的鲁棒性，是自动心脏解剖分割走向临床应用的决定性因素。本文研究了当推理阶段目标帧的视觉信息被削弱时，来自相邻帧的时序上下文能否支撑关键帧分割。作者使用 EchoNet-Dynamic 数据集，以三个随机种子在干净视频上分别训练仅依赖目标帧的模型和引入时序上下文的分割模型，随后在测试时仅对已标注的目标帧施加居中的 32×32 与 56×56 黑屏遮挡，同时保持相邻帧不受影响。在干净帧上，仅目标帧的二维 U-Net 与采用八个上下文帧的双向 2.5D U-Net 取得了相近的 Dice 分数，分别为 0.9155 和 0.9166；但在高遮挡条件下，二者的 Dice 分数急剧分化为 0.2606 和 0.8689。在固定八帧预算下，双向上下文的 Dice 分数分别比仅使用过去帧和仅使用未来帧的上下文高出 0.1971 和 0.1015；将双向上下文扩展至十六帧可获得 0.8949 的 Dice 分数，而稠密的相邻采样优于稀疏的长跨度采样。此外，通道堆叠式 2.5D U-Net 在高遮挡下同样保持了比 ConvLSTM U-Net 更高的 Dice 分数，同时具备更高的吞吐率。这些受控实验将时序上下文刻画为一种可用于恢复被削弱超声心动图关键帧的冗余证据来源，并系统比较了不同时序上下文模型在目标帧被遮挡情况下支撑分割的能力。

---

## 576. Modality-View Collaborative Expert Learning for Multi-Modal Aerial Person Re-Identification: A New Benchmark

**arXiv ID:** 2612.24352 | [PDF](https://arxiv.org/pdf/2612.24352v1)

**作者:** Fuhu Wu `[一作]` (Anhui University), Dong Geng `[通讯]` (Anhui Jiaojian Traffic Development & Research Center Co., LTD.)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Mixture of Experts` `Image` `Multimodality` `Benchmark`

本文研究多模态无人机航拍行人重识别（ReID）任务，该任务要求利用互补的多模态信息在无人机拍摄图像中检索同一行人，同时需应对不同成像机制带来的模态异质性以及无人机动态运动引起的严重视角变化——现有方法尚未能同时处理这两方面挑战。作者提出了模态-视角协同专家网络（MVCE），其中包含模态相互增强（MME）模块，用于跨模态增强局部细粒度细节与全局上下文信息；以及视角感知混合专家（VA-MoE）模块，该模块通过特征旋转增强（FRA）在特征空间中模拟空间旋转，并将旋转后的特征路由至共享专家与视角特定专家。为支持该任务，作者还构建了MAP1233基准数据集，这是一个大规模数据集，包含131,628对空间对齐的RGB与热红外（TIR）图像，由搭载同轴双镜头的无人机在白天和夜间条件下、不同飞行高度及多种视角下采集。在MAP1233上，MVCE取得了53.1%的mAP和67.0%的Rank-1准确率，分别优于最佳的地面多模态方法和无人机单模态方法4.1%和4.7%的mAP。

---

## 577. From Prediction to Discovery: Learning Climate Teleconnections with Graph-Guided State Space Models

**arXiv ID:** 2612.24319 | [PDF](https://arxiv.org/pdf/2612.24319v1)

**作者:** Kexuan Zhang `[一作]` (East China University of Science and Technology), Juergen Kurths `[通讯]` (Humboldt-Universität zu Berlin)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Graph Neural Network` `Transformer` `Graph` `Time Series` `Physics Related`

本文聚焦于气候遥相关中识别地理远距离区域间具有物理意义的相互作用这一难题，指出传统基于相关性的方法往往忽视非线性与方向性依赖关系。作者提出ClimFlow，一种图引导的状态空间框架，将地理邻近性与大气水汽输送这两类互补的物理图重构为面向选择性状态空间模型的拓扑感知排序策略，并在训练好的预测模型基础上进一步构建方向性反事实干预框架，以量化区域间的有向影响并识别模型所隐含的方向性遥相关。在46个IPCC AR6陆地分区上的实验表明，ClimFlow始终优于具有代表性的基于图神经网络和Transformer的预测基线方法。除预测任务外，基于模型的反事实分析复原了既有的遥相关路径，将亚马逊、南部非洲、中东以及南亚—青藏高原地区联系起来，同时揭示了远程陆地—大气反馈的共有模式以及潜在的气候级联相互作用。作者将ClimFlow定位为一种具有物理信息支撑的假设生成框架，在预测建模与科学发现之间建立桥梁，用于探索全球气候相互作用。

---

## 578. What large language model responses to psychological tests can support: stability and language effects on attitude and mental-state measures

**arXiv ID:** 2612.24347 | [PDF](https://arxiv.org/pdf/2612.24347v1)

**作者:** Thi Phuong Anh Dang `[一作]` (The University of Sydney), Jie Kang `[通讯]` (The University of Sydney)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

大型语言模型（LLMs）在心理学研究中日益被用作人类被试的替代者以及心理测验的作答者，这一做法隐含地假定LLM的回答遵循人类的作答模式、不受测验语言影响，并在重复施测中保持稳定。为检验这些假设，27个LLM完成了两个社会支配倾向量表（SDO6和SDO7(s)）以及极简权威主义量表（VSA），其中SDO6还以中文施测；另有21个模型完成了"心智阅读测试"（RMET），每个条目在不含对话历史的独立请求中呈现五次。平均而言，这些模型对所引用人类样本中的群体等级制表现出更强的拒绝倾向，并轻微倾向于反对权威主义，RMET正确率（74%）接近已发表的成人均值，但并未确立等同性；然而，态度得分在模型之间的变异小于在个体之间的变异，36个RMET条目中有11个的作答无法满足用于筛选人类被试条目时所采用的标准，且在27个模型中有26个的SDO6中文得分高于英文得分（在1—7量表上为1.79对1.48），这主要是因为答案变得不那么极端，而非立场发生了反转。尽管常规的信度系数大多较高，但五分之一的模型—条目组合在多次施测中至少改变过一次答案；虽然关于模型整体的结论在每次施测中都成立，但部分模型的排名、个别模型的语言差异以及单个条目的答案则不然。作者据此得出结论：高信度系数并不能证明答案会重复出现，单次施测可能无法刻画单个模型的特征；他们建议，在以LLM替代人类被试或测量LLM态度的研究中，应明确说明每项结论针对的是模型整体、单个模型还是单个条目，并应在得出结论之前进行重复施测。

---

## 579. SODA: Learning from Annotation Disagreement for Reliable Automated Assistance in Sperm Morphology Assessment

**arXiv ID:** 2612.24339 | [PDF](https://arxiv.org/pdf/2612.24339v1)

**作者:** Jeehyo Jeon `[一作]` (Korea University), Susik Yoon `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Data-Centric Learning` `Image` `Biomedical Data`

精子形态学评估是男性不育诊断的关键任务，但由于依赖基于WHO严格形态学标准的人工密集筛查，仍是一个临床瓶颈，该方式易受观察者差异影响，且在大规模应用中效率低下。现有自动化方法难以满足临床部署需求，因其依赖过度简化的、预先裁剪的、单一标注的数据集，无法反映原始临床图像的复杂性和观察者间的标注分歧，并且忽视了严重类别不平衡条件下精子头部形态的模糊性。针对这些局限，作者提出了SODA——一个分歧感知（disagreement-aware）的精子形态学分类框架，可直接在完整显微图像上运行。SODA将精子定位与头部对齐相结合，并采用Beta-Binomial建模来刻画严重类别不平衡下的标注者分歧，其使用的临床数据集由高保真度、由五位胚胎学家精心构建。实验结果显示，正常性分类的AUC为0.913，投票分布建模的负对数似然（NLL）为0.716，且该框架将80.3%的争议病例优先归入最高分歧层级。作者还通过设计一个以分歧为导向引导专家复核的临床界面，进一步验证了该框架的实际应用价值。

---

## 580. On the Min-Entropy Asymptotics of Binary Context Graphs

**arXiv ID:** 2612.24304 | [PDF](https://arxiv.org/pdf/2612.24304v1)

**作者:** Javier Blanco-Romero `[一作]` (Universidad Carlos III de Madrid), Florina Almenares Mendoza `[通讯]` (Universidad Carlos III de Madrid)

**关键词:** `Information Theory` `Graph`

本文研究二元上下文图（binary context graphs）的最小熵渐近性质，其中二元信源在每一步均在一枚公平硬币与一组奇偶校验规则之间进行选择。当且仅当存在某个序列在每一步都满足所有规则时，最小熵率恰好达到噪声下限，作者利用二元域上规则多项式的最大公约数来检验此类规则的相容性。对于不相容的规则，本文证明多项式恒等式可以约束违反规则出现的频率，从而给出有限块长的最小熵界，并得到具有两个有效滞后项的广义二元自回归（gbAR）信源的精确熵率。在负系数相等的情形下，作者确定了直至五阶的熵率，并 conjecture（猜想）具有两段等长游程的周期词在任意阶数下均为最优。在该信源族内，游程长度与记忆长度的最优比值被证明收敛于唯一的极限。

---

## 581. SphereShift-JEPA: Difficulty-Guided Spherical Mask Shifting for Panoramic Representation Learning

**arXiv ID:** 2612.24306 | [PDF](https://arxiv.org/pdf/2612.24306v1)

**作者:** Zhangyang Lu `[一作]` (Tongji University), Lanyun Zhu `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Depth Estimation` `Transformer` `Contrastive Learning` `Image`

本文针对联合嵌入预测架构（JEPA）中传统平面掩码策略无法考虑360度全景图固有的球面几何特性及空间变化的预测难度这一问题展开研究。作者观察到，全景图呈现出一种共享的、依赖于位置的难度结构，该结构在场景内容进行球面旋转时保持不变，但会在训练过程中不断演化，这促使采用自适应而非随机的目标选择策略。为利用这一特性，他们提出了SphereShift-JEPA——一种几何感知的自监督后训练框架，该框架将跨全景图的历史潜在预测差异聚合为一个持续更新的球面难度场，进而构建球面掩码，并利用局部球面梯度引导掩码向难度递增的区域移动。实验表明，与经过同等后训练的I-JEPA相比，该方法取得了显著提升，包括深度估计RMSE降低25.2%、表面法向量MAE降低32.4%，同时改善了接缝连续性并增强了高纬度区域的几何鲁棒性，且在未见过的Stanford2D3D数据集上也观察到了一致的性能提升。

---

## 582. Modular Representation Steering for Multi-Attribute LLM Alignment

**arXiv ID:** 2612.24285 | [PDF](https://arxiv.org/pdf/2612.24285v1)

**作者:** Chaojian Shi `[一作]` (Shanghai AI Laboratory), Yunsong Zhou `[通讯]` (Shanghai AI Laboratory)

**关键词:** `Artificial Intelligence` `Optimization` `Representation Learning` `Transformer` `Large Language Model` `Text`

多行为属性的联合优化在对齐大语言模型时常常引发干扰与权衡取舍；尽管表征引导方法可通过对隐层状态进行干预来实现对单一行为的轻量级控制，但其在多属性对齐中的可组合性仍未被充分探索。本文提出了POLAR（基于模块化表征引导的多属性对齐），这是一个模块化框架，它在冻结的大语言模型内部组合独立训练得到的对齐干预模块，并采用经过校准且具备兼容性感知的干预组合策略，在隐层状态空间中缓解各引导模块之间的冲突。在多种异质对齐属性上的实验表明，POLAR取得了最佳的整体权衡效果，其平均排名相较于最强的多属性基线方法提升了37.4%，同时保持了回复质量与可控性。代码与数据已公开可用。

---

## 583. CountRnG: Make Every Training Sample Count in Unified 3D Reconstruction

**arXiv ID:** 2612.24299 | [PDF](https://arxiv.org/pdf/2612.24299v1)

**作者:** Zhelun Shen `[一作]` (MVP Lab, Imperial College London), Jiankang Deng `[通讯]` (MVP Lab, Imperial College London)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Computational Efficiency` `Data-Centric Learning` `Generation` `Transformer` `Neural Radiance Field` `Image` `Multimodality`

本文研究了训练统一的前馈式三维模型这一难题——该模型需从稀疏图像中同时预测几何与外观，而训练开销高昂且三维数据有限。作者提出CountRnG，通过两种机制提升训练效率。其一，模型不再使用稠密预测头从零学习外观，而是在预训练的图像潜空间中预测新视角，从而利用二维先验，使网络得以专注于跨视角映射，令每个样本的贡献更为有效。其二，作者观察到训练过程中并非所有被处理的样本都具有同等贡献，据此提出"等效样本定律"（Equivalent-Sample Law），将批大小与训练步数折算为等效样本数量，该数量可支配位姿、深度与渲染精度。该定律在超出拟合预算3倍以内的范围内，对最终精度的预测误差不超过2.6%，并且仅需一次短时训练即可迁移至新的分辨率或数据集。实验表明，CountRnG优于现有的统一方法与专用方法：位姿精度较次优方法提升9%，源视角与新视角深度误差分别降低28%和25%，LPIPS降低24%，三维重建误差降低15%。

---

## 584. Disentangling What and Where: Distributional Hyperbolic Alignment for Language-Guided Medical Image Segmentation

**arXiv ID:** 2612.24295 | [PDF](https://arxiv.org/pdf/2612.24295v1)

**作者:** Jian Shi `[一作]` (Dalian University of Technology), Haojie Li `[通讯]` (Shandong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Representation Learning` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Biomedical Data` `Computed Tomography`

语言引导医学图像分割（LMIS）旨在以临床报告为引导勾画特定病灶或解剖结构，但现有方法通常将报告编码为整体表征，未能利用其内在的解剖层级结构。临床报告天然地指明了病灶出现的位置及所存在的异常，提供了明确的"位置—异常"包含先验，可有助于精确分割。为利用这一点，作者提出了分布超球对齐网络（DHA-Net），通过三个关键模块在双曲空间中建模跨模态解剖层级：结构化文本分解（STD）模块，将整体报告解耦为独立的位置描述与异常描述；双曲层级对齐（HHA）模块，采用相对双曲高斯聚合（RHGA）机制将解耦实体表述为以位置为锚的双曲伪高斯分布，并引入受Bures-Wasserstein启发的双最优传输对齐损失（DOTA-Loss），以促进模态内包含关系与跨模态语义对齐；以及记忆感知特征聚合（MFA）模块，利用整体上下文自适应检索已对齐的层级语义并将其融入密集预测。在MosMedData+和QaTa-COV19数据集上的实验表明，DHA-Net取得了当前最优性能。

---

## 585. When to Observe Again: Adaptive Execution Horizons for World Action Models

**arXiv ID:** 2612.24268 | [PDF](https://arxiv.org/pdf/2612.24268v1)

**作者:** Xinyu Shao `[一作]` (Tsinghua Shenzhen International Graduate School, Tsinghua University), Xiu Li `[通讯]` (Tsinghua Shenzhen International Graduate School, Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Transformer` `World Model` `Vision-Language-Action Model` `Image` `Video` `Multimodality` `Sequential`

世界动作模型（WAM）能够联合生成机器人动作与想象出的视觉未来，但由此留下了一个尚未解决的问题：机器人何时应当重新进行观察，而不是继续执行已生成的动作块。对 Motus 模型的分析显示，沿一个动作块，已观察视觉 token 的平均每 token 注意力密度逐渐下降，而想象未来 token 的注意力密度逐渐上升，且这两类密度之比的对数在不同规划决策之间即使处于相同动作位置也存在差异。基于这一观察，作者提出了 WM-Horizon（WMH）——一种无需训练的方法，它利用这种相对注意力序列（直接复用推理阶段已有的策略注意力）来自适应地调整每个动作块的执行时长。在 RoboTwin 上使用 Motus、在 RoboCasa 上使用 Cosmos-Policy 进行的评估表明，与固定执行 16 步的基线相比，WMH 在 RoboTwin 上将任务成功率从 80.53% 提升至 89.22%，在 RoboCasa 上从 67.50% 提升至 75.25%，同时在 RoboCasa 上将策略调用次数减少了 29.5%。在使用共享 Motus 策略的真实机器人操作实验中，WMH 在 60 次试验中成功 51 次，而固定 16 步基线仅成功 37 次，这表明相对注意力为判断机器人何时应停止执行并重新观察提供了一个实用的信号。

---

## 586. From Wasserstein Distances to Wasserstein Barycenters: Prediction-Space Ensembling in Set-Valued Knowledge Distillation

**arXiv ID:** 2612.24351 | [PDF](https://arxiv.org/pdf/2612.24351v1)

**作者:** Pengcheng Xu `[一作]` (University of California, Irvine), Jing Zhang `[通讯]` (University of California, Irvine)

**关键词:** `Machine Learning` `Knowledge Distillation` `Optimization` `Biomedical Data` `Image` `Benchmark`

本文研究了集合值知识蒸馏这一难题，即学生模型需要复现教师模型预测的一组基因表达谱。作者观察到，在其扰动基准测试中，主要评价指标仅衡量平均表达变化的相关性，且不同训练运行之间的差异约占到与完全相关之间差距的四分之一。为利用这一点，他们提出了"先蒸馏、再平均"策略：将使用相同的矩匹配损失但不同随机种子训练的多个学生的预测进行池化；池化后的均值恰好等同于各学生预测的 Wasserstein 重心，因此两者获得相同的评估分数。在细胞数量相同的条件下，池化五个学生模型相比单个学生模型将相关性提升了 0.0179，且这一增益在全部 70 个评估扰动中均有体现，而对共享偏移量进行校准可进一步提升池化效果。值得注意的是，十种替代损失函数方案的改动在所测试的细胞系上均未带来可靠的增益，这表明对该任务而言，预测空间的集成比损失函数的改进更为有效。在 CIFAR-100 上，平均化使准确率提升了 2.42 个百分点，且池化后的模型作为后续学生的教师也优于原始网络。

---

## 587. A mechanics-based approach to virtual deployment of braided flow diverters for cerebral aneurysms

**arXiv ID:** 2612.24313 | [PDF](https://arxiv.org/pdf/2612.24313v1)

**作者:** Martin Frank `[一作]` (Universität der Bundeswehr München), Alexander Popp `[通讯]` (Universität der Bundeswehr München)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Ordinary Differential Equation` `Biomedical Data` `Physics Related`

血流分流器治疗脑动脉瘤需要一种能够贴合患者个体化血管形态并覆盖动脉瘤颈部的装置，然而在介入治疗之前预测其植入后的构型仍然具有挑战性。本工作提出了一种基于完全解析力学的编织型血流分流器虚拟植入策略，将每根导丝建模为几何精确的Simo-Reissner梁，并采用全角度梁-梁接触公式，以刻画近乎平行的导丝之间由点接触到线接触的过渡过程，同时考虑了与可变形、预张力动脉壁的相互作用。植入过程通过使包裹装置的导管沿植入路径逐步弯曲来实现，将临床介入操作转化为装置的压缩、输送与径向膨胀，并借助中心线优化确保在强弯曲血管中植入路径的几何可行性。在环形弯曲算例中的验证表明，螺距角的变化与已有的几何理论及实验参考结果吻合良好。针对动脉瘤几何模型的参数研究表明，较大的名义装置直径会增大装置与血管之间的间隙，而较大的初始编织角会局部提高血管内侧弯曲处的金属覆盖率，上述影响同样体现在轴向位置、植入后长度以及管壁贴合度等方面。在一个具有临床意义的患者个体化病例中，模拟预测出装置近端出现贴壁不良，说明了装置选型所面临的挑战；该框架可作为系统性装置比较与患者个体化虚拟治疗规划的基础。

---

## 588. Maintaining Temporal Edge Covers

**arXiv ID:** 2612.24346 | [PDF](https://arxiv.org/pdf/2612.24346v1)

**作者:** Duncan Adamson `[一作]` (University of St Andrews), Paul G. Spirakis `[通讯]` (University of Liverpool)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph` `Sequential`

本文将经典的边覆盖问题推广到时间图，提出了时间边覆盖序列问题，其目标是求一个边覆盖序列，使得第 t 个边覆盖恰好覆盖图的第 t 个快照，同时最小化边被加入覆盖的总次数（在边处于非活跃状态的快照中，该边会自动从覆盖中移除）。作者证明，即使 underlying graph 是半径为 3 的树，该问题也是 NP-完全的，且在该情形下不存在 PTAS（除非 P = NP），这与静态边覆盖问题可在多项式时间内求得最小基数解形成鲜明对比。在正面结果方面，当 underlying graph 是路径或环时，可在 O(nT) 时间内计算出最优解；对于一般情形，存在一个在 O(nT + L) 时间内运行的 2-近似算法，其中 L 为所有快照中活跃边数之和。文中还给出了若干改进的近似算法，包括一个 (2 − 1/(2ℓ))-近似算法，其中 ℓ 是同一条边保持活跃的最长连续快照序列长度，以及针对树形 underlying graph 的 55/28-近似算法。从参数化复杂性的角度看，该问题仅以 k（underlying graph 中度数至少为 3 的顶点数）为参数时是 W[1]-难的，即使在半径为 4 的树上也是如此；而对于组合参数 k + ℓ 和 k + Δ（其中 Δ 为任一快照中的最大度数），作者给出了固定参数可解算法。

---

## 589. An Ecient Image Digital Fingerprinting Scheme

**arXiv ID:** 2612.24340 | [PDF](https://arxiv.org/pdf/2612.24340v1)

**作者:** Kanza Abdul Sattara `[一作]`, Umar Hayat `[通讯]` (Gulf University for Science and Technology)

**关键词:** `Cryptography and Security` `Optimization` `Safty and Privacy` `Computational Efficiency` `Image`

为应对多媒体数据安全数字指纹中密码强度与计算效率难以兼顾的挑战，本文提出一种新型图像数字指纹方案，该方案将经NIST批准的椭圆曲线与粒子群优化算法（PSO）相结合，构建一种优化的伪随机数发生器（PRNG），并进一步将其与改进的Sattolo算法相融合，以生成能够确认作者身份、检测篡改并识别近似匹配的数字指纹码。所提方案采用NIST SP 800-22随机性测试、熵分析、像素变化率（NPCR）和统一平均变化强度（UACI）等公认指标进行了严格评估。生成的指纹码熵值介于7.9972至7.9999之间，NPCR值介于99.5777%至99.6262%之间，UACI值介于33.3817%至33.6187%之间，均接近理论最优值。作者报告称，上述结果表明所提方法具有良好的鲁棒性，在不牺牲安全性的前提下实现了高随机性和高计算效率，并声称其优于传统的指纹生成方法。

---

## 590. Stochastic Boolean Satisfiability with Signed Weights

**arXiv ID:** 2612.24284 | [PDF](https://arxiv.org/pdf/2612.24284v1)

**作者:** Che Cheng `[一作]` (National Taiwan University), Jie-Hong Roland Jiang `[通讯]` (National Taiwan University)

**关键词:** `Artificial Intelligence` `Optimization`

本文提出了随机布尔可满足性（SSAT）的一种推广形式，允许随机量词取负值，从而能够在非标准的、相互冲突的以及对抗性的概率假设下进行推理。该扩展使SSAT能够原生地建模表现出对抗行为、矛盾证据或非传统不确定性度量的系统。作者形式化地定义了带符号权重的SSAT的语义，分析了其理论性质，并开发了在保留正确性的同时处理带符号权重的可靠求解技术。实验结果表明，该方法在传统SSAT框架难以表达的新问题领域中具有良好的适用性和有效性。

---

## 591. SIEVE: Scalable Interpretability & EValuation Engine

**arXiv ID:** 2612.24307 | [PDF](https://arxiv.org/pdf/2612.24307v1)

**作者:** Jonathan F. Jao `[一作]` (Anthropic Fellows Program), Andrew Kyle Lampinen `[通讯]` (Anthropic)

**关键词:** `Machine Learning` `Safty and Privacy` `Explainability and Interpretability` `Computational Efficiency` `Adversarial Attack` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了SIEVE（可扩展可解释性与评估引擎），这是一个开源基础设施，旨在支持大规模的大语言模型安全与对齐研究，覆盖从红队审计到实时模型可观测性的完整工作流。该系统能够规模化地处理基础性操作，包括收集与存储对话轨迹、提取与目标行为相关的内部激活值、训练可解释性模型以及实验编目。其架构的一项关键特性是计算编排：调度器将作业分发至CPU平面，而GPU平面则通过统一API从租用的GPU资源池中提供激活值，且只有当目标模型具备就绪的GPU副本时才接纳依赖激活值的作业；数据集则被冻结并采用内容寻址方式，以确保训练作业可追溯至源数据。作者将其与现有公共基础设施进行对比，指出在那些设施中模型只能被顺序审计，导致审计扫描与探针训练耗时数周。在一个为期84天的部署中，SIEVE运行了三千余次红队审计和两千次数据生成任务，针对11个基础模型训练了八千多个模型探针；其中一次包含1076项审计的扫描共需437运行小时，却在启动后42.5小时内即告完成。该系统目前已有十余个活跃部署，包括一个智能体MCP服务器和一个经用户测试的前端Web门户，第三方研究者已在使用它来加速大语言模型审计、内部机理理解以及实验编目工作。

---

## 592. ConciseQuant: Suppressing Redundant Reflection in Post-Training Quantization for Reasoning Models

**arXiv ID:** 2612.24291 | [PDF](https://arxiv.org/pdf/2612.24291v1)

**作者:** Tong Shi `[一作]` `[通讯]` (Beihang University), Tong Shi (Beihang University)

**关键词:** `Artificial Intelligence` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

推理模型的低位量化可能引发"过度思考"现象，即模型在内部已得出正确答案，却在输出思维分隔符并给出最终回复之前耗尽了生成预算。为解决这一问题，本文提出ConciseQuant，一种后训练量化框架，可完全离线地抑制冗余反思，且不改变推理计算图、比特分配或解码策略。ConciseQuant并非对所有重新思考施加惩罚（那样可能抑制合理的自我纠错），而是以匹配前缀下的全精度模型作为局部参考，仅惩罚残差流中沿反思方向的过度正向偏移。这一单侧信号被融入两个标准的后训练量化阶段：冗余抑制的正交旋转学习，以及GPTQ权重量化之前的秩一残差目标校正。在Qwen3.5-9B上以W4A4配置、在10,000词元预算下于MATH-500上的评估表明，ConciseQuant将严格最终答案准确率从48.2%提升至56.4%（+8.2个百分点），宽松准确率从64.8%提升至69.6%（+4.8个百分点），同时平均输出长度减少407个词元（5.4%），每道已解问题的总词元消耗降低19.1%，且在全部五个难度级别上均取得一致提升。配对分析证实，78%的严格准确率净增益来自将被截断的未完成推理轨迹转化为完整且正确的答案。

---

## 593. Bayesian Inference on Taste Expression

**arXiv ID:** 2612.24262 | [PDF](https://arxiv.org/pdf/2612.24262v1)

**作者:** Alessio Benavoli `[一作]` (Trinity College Dublin), Dario Azzimonti `[通讯]` (Dalle Molle Institute for Artificial Intelligence)

**关键词:** `Machine Learning` `Recommendation System` `Optimization` `Tabular`

本文研究了人机交互中个体选择行为的建模问题，具体任务是从强制选择数据中学习个体如何在有限备选集合中进行评价与选择，即个体必须从每个呈现的选择集中选出一个选项。作者指出，这一设定会自然地产生随机选择函数（Stochastic Choice Function, SCF），而该函数可能违背随机传递性。为刻画此类选择函数，作者提出了一种基于SCF随机效用表示的贝叶斯模型，并采用高斯过程加以实现。作者证明，所提出的模型具有广泛的适用范围，其性能优于现有文献中的其他模型，包括基于神经网络的方法。

---

## 594. A Lightweight Standalone VR Environment for Procedural Lunar Gateway Training: Design, Implementation and Preliminary Evaluation

**arXiv ID:** 2612.24266 | [PDF](https://arxiv.org/pdf/2612.24266v1)

**作者:** Azamat Maraimbekov `[一作]` (Polish-Japanese Academy of Information Technology), Kinga Skorupska `[通讯]` (Polish-Japanese Academy of Information Technology)

**关键词:** `Human-Computer Interaction`

本文针对可及性更高的宇航员训练工具需求，提出了一种轻量级、模块化的概念验证VR训练环境，该环境专为独立式VR头显设备设计，与许多依赖高端硬件和教师密集投入流程的现有解决方案形成对比。该系统重现了若干月球门户空间站运行场景——包括失重状态下的移动、应急响应以及舱外活动程序——并辅以情境化的即时教学支持。作者开展了一项初步探索性用户研究，十名无航天经验的参与者对系统的用户体验、任务执行情况以及即时知识回忆进行了评估。作者报告称，该研究表明在资源受限的独立式硬件上部署模块化VR环境具有可行性，同时明确指出其样本量较小且研究具有探索性质的局限性。该工作被定位为未来自适应训练环境的基础，此类环境将融入持续的人类表现评估功能。

---

## 595. Orderbench: A Unified Benchmark for Temporal and Causal Reasoning Across Multimodal, World-Model, and Embodied AI Systems

**arXiv ID:** 2612.24283 | [PDF](https://arxiv.org/pdf/2612.24283v1)

**作者:** Wanfang Yang `[一作]` (Central South University), Alex Jinpeng Wang `[通讯]` (Central South University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Multimodality` `Sequential` `Benchmark`

许多在现实世界中运行的智能系统——多模态大语言模型（MLLM）、世界模型以及视觉-语言-动作系统（VLA）——都依赖于对事件何时发生、为何发生进行推理的能力，然而这些模型家族历来是彼此孤立地接受评估，缺乏一个统一的框架来揭示它们在时间推理与事件进程理解方面的共性局限。为填补这一空白，作者提出了 OrderBench，该基准将时间排序识别为贯穿这些模型家族的自然交汇点，并借助共享的以事件为中心的数据基础实现任务对齐的评估，同时通过面向 MLLM 的帧排序、面向 VLA 的任务进度估计以及面向世界模型的后续帧预测，将其适配到各模型家族的优势之上。由此构建的基准包含 4,000 条事件序列，涵盖日常生活与机器人两大领域。实验表明，即便是先进模型也面临显著困难：在两种基于排序的评测协议下，最佳性能仍不足 40% 的准确率，且日常场景与机器人场景之间存在约 10 至 20 个百分点的差距。作者进一步考察了免训练的情境构建与推理策略以及监督微调，发现结构化情境与显式关系推理仅带来有限提升，而监督式适配则更明显地改善了完整序列的恢复能力。

---

## 596. Pro3D-Editor++: Proactive View Grounding for 3D Editing by Reframing Video Priors

**arXiv ID:** 2612.24289 | [PDF](https://arxiv.org/pdf/2612.24289v1)

**作者:** Mengqi Huang `[一作]` (University of Science and Technology of China), Yongdong Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Diffusion model` `Reinforcement Learning` `Image` `Video` `Text` `Multimodality`

本文研究了文本引导的三维编辑问题，即根据用户指令修改三维物体的同时保留未被编辑的内容并维持跨视角一致性。现有方法通常将编辑引导施加于预先定义的视角，而未考虑这些视角与编辑意图的相关性，这可能导致编辑语义向无关视角的过度传播，或在视角未能充分暴露目标区域时造成传播不足。为克服上述问题，作者提出了 Pro3D-Editor++，一个主动式视角锚定框架，将三维编辑重新表述为轨道视频编辑——把时间维度视为视角维度——从而能够利用预训练的视频先验来建模编辑与视角之间的对应关系。该框架引入了主动式视角锚定架构，包含视角锚定路由器与视角锚定注意力模块，用于在视频潜空间中建立编辑—视角对应关系并实现自适应语义条件调制；同时辅以课程式锚定学习策略，使模型从预定义视角先验逐步过渡到学习得到的编辑—视角对应关系，以及基于评分准则的策略对齐机制，通过细粒度奖励使视频编辑策略与三维编辑目标相一致。在包含添加、删除、部件替换和风格替换等多种编辑场景的大量实验中，该方法在编辑可控性、未编辑内容保留以及编辑质量方面均取得提升，CLIP-T 相对提升 3.7%，LPIPS 相对提升 25.1%，FID 相对提升 15.9%，在所有指标上均优于当前最先进的方法。

---

## 597. Frozen FjORD: Faster Federated Learning via Staged Frozen Ordered Dropout

**arXiv ID:** 2612.24288 | [PDF](https://arxiv.org/pdf/2612.24288v1)

**作者:** Daniil Kazantsev `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Nikita Kotelevskii `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Machine Learning` `Federated Learning` `Computational Efficiency` `Optimization` `Image` `Text`

本文关注异构联邦环境中训练共享全局模型的难题——各客户端拥有的计算资源参差不齐。该研究在有序丢弃（Ordered Dropout, OD）及其联邦变体 FjORD 的基础上展开，这类方法将每个客户端限制在与其资源预算相匹配的嵌套子网络中，但由于各子网络之间梯度相互冲突，可能出现收敛缓慢的问题。作者提出了冻结有序丢弃（Frozen OD）方法，它在训练过程中采样宽度，并仅更新在所选宽度处新增的参数（作者称之为"环"），以及其分阶段变体分阶段冻结有序丢弃（Staged Frozen OD），该变体按顺序训练各个宽度并冻结已完成的环；其对应的联邦版本 Frozen FjORD 与 Staged Frozen FjORD 仅向服务器传输环的更新，且每个环可拥有各自的学习率。作者还在不同假设下推导并比较了 OD 与 Staged Frozen OD 的平稳性—复杂度界。在合成数据、联邦图像和联邦文本任务上的实验表明，在相同通信预算下，该方法取得了更优的优化效果和预测性能。

---

## 598. SeQL: An Expressive Query Language for Patterns over Sequence Inverted Indexes

**arXiv ID:** 2612.24317 | [PDF](https://arxiv.org/pdf/2612.24317v1)

**作者:** Christos Balaktsis `[一作]` (Aristotle University), Anastasios Gounaris `[通讯]` (Aristotle University)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Sequential`

从大规模事件日志（如流程案例、用户会话或安全事件）中检索包含给定行为模式的轨迹，是一项常见的分析任务。现有基于索引的检测器通过在验证剩余轨迹之前利用活动倒排索引对轨迹进行剪枝，从而高效地回答此类查询，但它们只接受受限的模式类别；而像 MATCH_RECOGNIZE 或复杂事件处理（CEP）语言这类表达力更强的 SQL 变体，则必须为每次查询扫描整个日志。为弥合这一差距，本文提出了序列查询语言（SeQL），一种紧凑的类正则表达式语言，用作基于索引的检测器的前端。SeQL 支持选择分支、Kleene 星号与可选量词、针对字面量或带算术偏移的跨活动变量的属性条件，以及位置范围的否定。一个 SeQL 模式会被编译为有序的活动对，其顺序由模式确定，每一对都标注了数据条件以及在两者之间被禁止出现的活动；对所有匹配都共有的活动对用于剪枝轨迹，辅助活动对用于检索验证所需的其他事件，随后由一个 CEP 引擎对缩减后的轨迹进行验证。作者形式化地给出了该语言的语法、匹配语义和编译过程，证明了基于索引的剪枝与检索能够保留每个查询的答案，将 SeQL 实现为某个已知模式查询处理器的模式语言（该处理器使用 OpenCEP 进行验证），并讨论了该语言与现有查询语言之间的关系。

---

## 599. Embodied-AD: Industrial Anomaly Detection through Robotic View Acquisition

**arXiv ID:** 2612.24290 | [PDF](https://arxiv.org/pdf/2612.24290v1)

**作者:** Xi Jiang `[一作]` (Southern University of Science and Technology), Feng Zheng `[通讯]` (Southern University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Robotic Intelligence` `Object Detection` `Segmentation` `Gaussian Splatting` `Image` `Multimodality` `Benchmark`

工业异常检测仅从无缺陷产品中学习以识别缺陷，现有方法通常针对固定视角或孤立物体扫描设计，无法反映机器人在杂乱工厂场景中从可达视角观察产品的方式。为填补这一空白，作者提出了RoboIAD-40——一个包含40个类别的仿真基准数据集，其中配备可控腕部相机的7自由度机械臂在传送带环境中观察具有细微缺陷的工业物体；并提出了Embodied-AD，一个用于被动式与主动式机器人检测的统一框架，该框架以从三维高斯模板渲染的位姿对齐法向参考图为条件来引导二维特征重建检测器，从而将三维视角一致性与二维特征对细微外观缺陷的敏感性结合起来。被动模式跨已获取的视角聚合异常证据，而主动模式复用同一感知流程，并通过覆盖感知控制、位姿条件化分数校准和证据引导的细化来选择可达视角。被动模式在四个已有的多视角基准上取得了最强的平均性能，并在RoboIAD-40的所有评测指标上领先，包括0.899的物体级AUROC和0.530的像素级AP；而主动模式仅使用约三分之一的视角数即达到0.919的物体级AUROC。

---

## 600. Internalizing Sensorimotor Foresight Without Goal Images: Brain-Inspired Goal-Free Predictive JEPA Approaches Calibrated Visual Subgoal Ceilings

**arXiv ID:** 2612.24257 | [PDF](https://arxiv.org/pdf/2612.24257v1)

**作者:** Tim Yu `[一作]` (EBKernel Technologies Co., Ltd.), Pengcheng Yu `[通讯]` (EBKernel Technologies Co., Ltd.)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Prompt Engineering` `Auto Encoder` `World Model` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

本工作研究的问题在于：显式视觉子目标条件设定虽能提升多阶段视觉-语言-动作（VLA）操作任务的表现，使其优于仅依赖全局语言指令的方案，但在部署阶段检索或生成目标图像会引入延迟、造成阶段切换时的编码峰值，并在布局漂移下性能退化。受生物感觉运动控制的启发，作者将自上而下的前额叶阶段框架与内化的预测性编码相结合，使熟练动作无需在线目标模板即可执行。在24个仿真RoboMemArena任务上（随机种子42，配对评估），基于π₀.₅，他们比较了多种配置：仅全局指令的基线（Pure）在480个样本子集上取得18.75%的终态成功率（历史基线为19.25%）；零参数阶段提示结构化（Stage-Text）在2400次试验中将无目标执行提升至34.12%；而所提出的Foresight-JEPA严格保持PaliGemma前缀无目标，并附加16个块因果前瞻查询，这些查询仅通过一个在部署时即被丢弃的解码器训练以预测离线t+10时刻冻结的V-JEPA 2-AC潜变量，在2400个匹配起始状态下达到39.29%的终态成功率（阶段完成率63.96%）。Foresight-JEPA相比Stage-Text提升+5.17个百分点（95%置信区间[+3.25, +7.08]；跨任务17胜2平5负；在1440个同设备起始状态下提升+7.71个百分点），相比静态图像前瞻方案（Foresight-SigLIP，34.96%）提升+4.33个百分点（[+2.46, +6.17]），同时以54.44毫秒（18.37 Hz）运行且无查询开销。对四个神谕目标对照的审计揭示出约190倍的范数混淆（197.92对1.06）：仅采用逐词元ℓ₂除性归一化（RGB-L2）即可带来+9.58个百分点，达到41.83%，而池化（42.04%）与可见目标自编码（Full，42.88%，+1.04个百分点）在该归一化之外未带来可靠增益。相对于RGB-L2神谕对照，Foresight-JEPA保留了93.9%的终态成功率（总体−2.54个百分点；同设备−2.15个百分点），运行速度快10.9%，并消除了73.57毫秒的阶段切换编码峰值，表明无目标的内化前瞻能够紧密逼近经校准的视觉子目标性能上限，同时避免显式目标图像带来的部署成本。

---

## 601. Action as anchor: Constructing global structure through closed loops from the inside-out

**arXiv ID:** 2612.24276 | [PDF](https://arxiv.org/pdf/2612.24276v1)

**作者:** Siyi Lyu `[一作]` (Nanjing University), Feng Yan `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Representation Learning` `Robotic Intelligence` `Optimization` `World Model` `Simultaneous Localization and Mapping` `Sequential`

本文研究的问题是：在没有外部参照系的情况下，智能体如何仅凭局部感觉和自身运动形成对世界的一致表征。作者提出了一种"由内而外"的范式，其中感觉被锚定到自生成的动作之上，而不是从感觉特征中推断预设的外部变量。其核心机制是环路匹配：当反复出现的感觉形成感觉环、且累积的动作也回到其起点时，感觉环与动作环一一对应，从而产生统一的解释；当感觉在动作尚未返回时便已重现，这种差异则揭示出身体与环境交互中的对称性。将这一原则形式化后，可得到一种动作群编码：其中任意起点都可同等地充当参照，一个局部能量度量各状态转移之间的不一致性，而在线松弛动力学使相邻估计彼此达成一致，同时自动合并那些在交互下不可区分的状态。与由外而内的世界模型进行实验比较后，该动作锚定方法据称能够组合未曾走过的路径、通过群结构对齐内部模块、通过将新感觉重新锚定到不变的动作规律上实现快速适应，并借助交互对称性表征物体，从而在搜索中剪除无效动作。

---

## 602. More Agents, More Echo: Why LLM Multi-Agent Systems Overlook What Only One Agent Knows

**arXiv ID:** 2612.24280 | [PDF](https://arxiv.org/pdf/2612.24280v1)

**作者:** Enhao Huang `[一作]` (State Key Laboratory of Blockchain and Data Security, Zhejiang University), Kui Ren `[通讯]` (State Key Laboratory of Blockchain and Data Security, Zhejiang University)

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文研究了大语言模型多智能体系统中的"隐藏信息陷阱"（hidden-profile trap）现象：支持正确答案的事实分散在各个智能体手中，而所有智能体却共同持有指向错误答案的事实，导致系统追随这一共享的错误信息，且随着智能体数量增加性能反而下降。作者将根本原因归结为"回声效应"（echo），即信息源之间自我强化的依赖关系：智能体反复传递接收方本已掌握的事实，因而每增加一个智能体都会进一步放大共享事实的权重；通过脚本化的同谋者（confederate）实验证实了这一动态机制——重复共享事实会降低准确率，而重复隐藏事实则会提升准确率。现有的补救措施仅从发送方视角考虑"说什么"，却无法感知每个接收方已知晓的内容。为解决这一问题，作者提出了一种旁信道（back-channel）机制：智能体广播其事实的紧凑8字节指纹，并仅转发某些接收方尚缺失的信息，从而确保每条事实恰好抵达决策节点一次；该方法无需训练，且兼容文本或潜在（latent）等各类通信协议。在四种模型上的实验表明，该方法将Gemma的准确率从30.0%提升至93.8%，超过全部十种基线方法；将Qwen3.6-Plus的准确率从20.7%提升至96.6%，同时使用了更少的词元；在17个Gemma智能体的设置下，准确率仍保持在91%以上，而默认配置则降至10.2%。该陷阱及其补救方案可推广至编排者—工作者系统、潜在通信以及真实网络文档场景，相关代码与数据已公开发布。

---

## 603. StepGauss: Reconstructing Evolving 3D Scenes from Egocentric Videos

**arXiv ID:** 2612.24275 | [PDF](https://arxiv.org/pdf/2612.24275v1)

**作者:** Zitong Huang `[一作]` (Southern University of Science and Technology), Feng Zheng `[通讯]` (Southern University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Segmentation` `Gaussian Splatting` `Video`

从第一人称视角视频中重建动态演化的三维场景是一项极具挑战性的任务，因为在相机快速运动过程中，频繁的人-物交互会引入瞬态动态变化，同时不断改变周围环境。现有面向无标注单目视频的前景-背景分解方法通常假设整个视频共享一个时不变背景，无法调和演化场景在不同时间戳下的冲突状态，导致不同时刻的几何信息同时残留在背景中，从而损害场景重建与前景-背景运动分离的效果。为解决这一问题，StepGauss 在一个统一的前景-背景分解框架内提出了时间细粒度的三维背景表示，其动机源于这样的观察：人类交互会使演化环境在离散静态状态之间发生切换。该方法将相机坐标系下的可变形前景与捕捉各个静态状态的时间细粒度背景相配对，其中每个背景高斯点保留与时间无关的几何和颜色以保证多视角一致性，仅在全局共享的自适应步长边界处调制其不透明度。在 HOI4D 和 EPIC-KITCHENS 数据集的第一人称视频上的实验表明，StepGauss 在场景重建、时间细粒度背景保真度以及前景-背景分解方面均优于当前最先进的方法。

---

## 604. Boundary and Fixture Guided Floorplan Refinement for 3D Indoor Reconstruction

**arXiv ID:** 2612.24253 | [PDF](https://arxiv.org/pdf/2612.24253v1)

**作者:** Seunghan Paek `[一作]` (Hanyang University), Jong-Il Park `[通讯]` (Hanyang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Segmentation` `Image` `Multimodality` `Benchmark`

从多视角RGB图像重建紧凑且可编辑的三维室内模型十分困难，因为含噪且不完整的场景几何往往会导致房间缺失和区域错误合并。为解决这一问题，本文提出了一种以平面图为媒介的重建框架，该框架利用建筑开口和室内固定设施作为补充结构证据来优化初始的矢量化布局。具体而言，设施引导的房间提议利用落在预测布局之外的家具空间范围来恢复被遗漏的房间，而开口引导的区域划分则引入墙体分隔符来切分被错误合并的区域；所得平面图显式地表示建筑结构与固定设施，并可直接转换为紧凑、可编辑的三维模型。在HouseLayout3D基准上的实验表明，本文方法在三维结构准确性上优于仅使用RGB观测的代表性基线方法，进一步评估显示该优化过程能够缓解由RGB派生几何引起的性能退化。逐组件消融实验证实，两个优化阶段均可独立提升平面图准确性，二者结合时取得最高的F1分数。

---

## 605. Flow-ReID: Cross-View Spherical Flow Matching for Aerial-Ground Person Re-Identification

**arXiv ID:** 2612.24355 | [PDF](https://arxiv.org/pdf/2612.24355v1)

**作者:** Pingping Zhang `[一作]` (Dalian University of Technology), Yang Liu `[通讯]` (Dalian University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Domain Adaptation` `Transformer` `Flow-based Model` `Image` `Benchmark`

Flow-ReID针对空地行人重识别（AGPReID）这一挑战展开研究，该任务旨在异构的空中与地面相机视角之间检索特定目标人物。现有方法通常通过在欧氏空间中进行一步对齐来弥合跨视角差异，而作者认为这种策略并非最优，因为它忽略了在剧烈视角变化下身份语义的渐进演化过程。为解决这一问题，Flow-ReID提出了一个跨视角球面流匹配框架，包含两个关键组件：解耦特征净化（DFP）模块，利用竞争性槽注意力将纠缠的图像块标记分解为身份、背景和视角相关语义；以及跨视角流匹配（CFM）模块，该模块学习一个视角条件化的切向速度场，沿连续球面路径将源特征逐步传输至其跨视角身份原型，而非依赖单步欧氏对齐。作者报告称，在四个公开AGPReID基准数据集上的大量实验验证了所提方法的有效性。

---

## 606. Boosting Continual Blind Image Quality Assessment with Distribution-Guided Mixture-of-Experts Adapters

**arXiv ID:** 2612.24309 | [PDF](https://arxiv.org/pdf/2612.24309v1)

**作者:** Kangning Ye `[一作]` (Shanghai Jiao Tong University), Guangtao Zhai `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Representation Learning` `Meta Learning` `Transformer` `Mixture of Experts` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了持续盲图像质量评价（IQA）中的灾难性遗忘难题，即模型需要在不丢失已习得质量知识的前提下，逐步从多样化的IQA数据集中学习。作者提出了MAC-IQA，一种基于预训练CLIP构建的视觉-语言框架，该框架在两个编码器中均引入了轻量级的小波感知视觉专家适配器和文本专家适配器，以学习面向特定数据集的质量表征。在训练过程中，专家池逐步扩展以覆盖新数据集，同时保留先前学到的知识；在推理阶段，通过多层马氏距离识别（MMI）机制，基于各数据集特有的特征分布估计其所属数据集的概率，从而实现概率化混合路由（PMR），无需对测试图像重复编码即可高效地组合专家进行质量预测。此外，还采用了专家剪枝策略，在预测性能与模型容量之间取得平衡。大量实验表明，MAC-IQA持续优于现有的持续盲IQA方法。

---

## 607. Real-time Procedural Generation of Coherent Infinite Multi-biome 2D Landscapes

**arXiv ID:** 2612.24281 | [PDF](https://arxiv.org/pdf/2612.24281v1)

**作者:** José Martins `[一作]` (University of Porto), Jakub Kowalski `[通讯]` (University of Wrocław)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Computational Efficiency` `Image`

本文提出了一种面向无限、实时二维俯视世界的程序化生成框架，通过受物理启发的模拟实现环境一致性。其核心机制是一种新颖的逆向特征追踪算法，与传统的前向模拟不同，该算法在严格保持局部性的同时，能够再现地形雨影、雪冠山峰和河流滋养绿洲等物理上合理的地貌现象。无需全局上下文即可保证一致性，这依赖于一种确定性的分块流水线，并由空间哈希和基于惠特克图概率的生物群系混合方法提供支持，从而产生平滑的生态过渡。对湿度模拟进行的多分辨率优化带来了约140倍的加速，使其能够实时运行。该框架在一个交互式演示中得到了验证，演示中包含生成过程的分层可视化，展示了跨越无限边界的复杂且一致的生态格局。

---

## 608. Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model

**arXiv ID:** 2612.24263 | [PDF](https://arxiv.org/pdf/2612.24263v1)

**作者:** Aleph Alpha `[一作]`, Alexei Zacharov `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Mixture of Experts` `Text`

Bienenelfe-Mini 是一个英语-德语混合专家（MoE）Transformer 模型，总参数量为 119 亿，每个 token 激活参数量为 6.5 亿，其做法是将此前发布的 Bienenelfe 1.0 的架构进行缩小，并使用更新版的 Bienenelfe 1.1 训练方案对其进行训练。Bienenelfe-Mini Base 模型在 12 万亿 token 上完成训练，涵盖预训练、中期训练和长上下文扩展三个阶段，并可作为监督微调及后续强化学习的起点。所有训练阶段的检查点均以 Apache 2.0 许可证开源，既包括最终检查点，也包括覆盖完整流程的中间检查点。作者报告称，在完成预训练和后训练之后，Bienenelfe-Mini 在所有同规模的 MoE 模型和稠密模型评测中取得了最高的综合得分。该模型还被用作 Bienenelfe 1.0 与 Bienenelfe 1.1 研发过程中 SFT 与强化学习实验的替代模型；此次发布旨在通过提供一个可在单张 GPU 上进行推理、并能在单个节点上完成强化学习训练的高性能模型，来支持语言模型研究，尤其是针对 MoE 架构的研究。

---

## 609. AdaHSS: Learning What to Measure for Hyperspectral Segmentation

**arXiv ID:** 2612.24348 | [PDF](https://arxiv.org/pdf/2612.24348v1)

**作者:** Ziqing Zhao `[一作]` (Institute of Physics, Chinese Academy of Sciences), Ling-An Wu `[通讯]` (Institute of Physics, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Optimization` `Reinforcement Learning` `Image`

本文研究了当仅采集少量经场景挑选的光谱测量时，高光谱成像相对于RGB在分割性能上的提升能够保留多少，并提出了AdaHSS——一种自适应高光谱分割方法，它从RGB预览图像出发，学习主动选择下一个待采集的波段。AdaHSS由两部分组成：一个预测器，将每幅光谱图像与其相对于逐场景RGB拟合的残差共同编码，并把由此获得的光谱证据注入一个冻结参数的RGB分割模型；一个策略模块，读取RGB图像、已采集的图像以及当前预测结果，以选择下一个测量动作。预测器将交并比（IoU）从仅使用RGB时的60.56%提升至使用全部波段时的68.75%，并且仅用16个随机波段即可保留全光谱增益的93.5%。在采集预算从0到16次的范围内，该策略在结构相似度度量（S-measure）面积和IoU面积上分别比均匀采样提升0.65和0.76个点，比最优的场景无关波段顺序提升0.32和0.47个点。在采用61个模拟液晶可调谐滤波器的高斯滤波器的仿真条件下，该策略在两次采集时即比均匀设置提升IoU 2.59个点，表明面向任务的稀疏光谱采集能够从少量测量中获得密集高光谱输入所带来的大部分分割收益。

---

## 610. Dream Exploitation in World-Model Controllers: A Controlled Study of Recurrent and Continuous-Time Memories on CarRacing

**arXiv ID:** 2612.24269 | [PDF](https://arxiv.org/pdf/2612.24269v1)

**作者:** Arpit Khandelwal `[一作]` `[通讯]` (Lovely Professional University), Arpit Khandelwal (Lovely Professional University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Representation Learning` `Autonomous Driving` `Recurrent Neural Network` `Convolutional Neural Network` `Reinforcement Learning` `World Model` `Auto Encoder` `Ordinary Differential Equation` `Image` `Sequential` `Time Series` `Benchmark`

这项受控研究考察了"梦境利用"（dream exploitation）现象，即完全在习得的世界模型内部训练的控制器会利用该模型的不准确性，进而在真实环境中失效；研究特别聚焦于 CarRacing 环境，此前该环境尚无公开发表的仅用梦境训练控制器的基线结果。作者构建了一条可复现的流水线，包含卷积变分自编码器（VAE）、LSTM 混合密度记忆模块、经过校准的方格奖励预测头，以及完全在梦境中训练的 CMA-ES 控制器，并使用配对随机种子在真实环境中评估所有控制器。研究结果显示，在所有测试的采样温度下，梦境训练的控制器均明显优于常数策略和随机策略；但在匹配的起始状态下，梦境模型对方格拾取次数的预测高出实际的 1.3 至 2.3 倍，且膨胀幅度在最高温度时最小。在 12 个未施加任何惩罚项训练的控制器中，虚拟梦境得分与真实回报之间未检测到可辨识的秩相关。虽然三个 LSTM 集成成员之间的分歧能够追踪真实的潜在误差（总体斯皮尔曼相关系数为 0.27 至 0.36），且在针对被优化控制器的梦境中其上升幅度大于在记录动作序列中的上升幅度，但将这种分歧用作惩罚项并未在六种设置中可靠地提升真实回报，其中三种设置的表现实际上显著更差。此外，在匹配参数预算的条件下，ODE-RNN 与 Neural CDE 记忆模块均未超越 LSTM，且 CDE 的求解器计算开销追踪的是潜在步长而非事件。作者强调，多数比较仅依赖两到三个种子且限于单一环境，因此将这项工作定位为一项审慎的小规模研究，其中也包含了其阴性结果。

---

## 611. The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning

**arXiv ID:** 2612.24328 | [PDF](https://arxiv.org/pdf/2612.24328v1)

**作者:** Giuseppe Ettorre `[一作]` (Alomana), Daniele Ligorio `[通讯]` (Alomana)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Text`

本文研究了细粒度时间信用分配何时能对推理模型与智能体的强化学习产生益处，挑战了"更密集的反馈必然加速学习"这一假设。作者表明，局部化信用分配的优势取决于价值估计器在信用分配分辨率上的保真度，并且并不存在一个普适的精度阈值来决定何时更细的信用分配更有效：与真实转移值具有相同相关性的误差可以具有不同的结构，而正是这种结构决定了细粒度信用分配是否有益。在受控的马尔可夫决策过程中，随着转移值保真度的下降，局部化信用分配的优势会发生反转；在保真度极低时，它在全部八个测试环境中都显著劣于无评论器（critic-free）的结果级训练。误差在相关性之外的两个属性支配着这一反转：持续性——在整个训练过程中固定不变的误差不可能被平均掉，并会对梯度产生偏置；以及结构——在估计器视为等同的状态之间共享的误差，几乎会使细粒度信用分配产生收益所需的保真度翻倍。作者以广义优势估计（GAE）参数λ作为分辨率旋钮，发现在全部八个环境中，随着保真度下降，最优λ都会向更粗的信用分配方向移动，而在低于某个交叉点之后，即便是粗粒度信用分配也无法胜过无评论器训练。在数学推理任务上，一个状态值相关性为0.52的学习型评论器仅能达到0.106的转移值相关性，这一点估计低于交叉区间；而在随机表格世界中，广泛的蒙特卡洛分支采样达到可比性能所需的交互次数是无评论器训练的3.2至29.7倍。作者据此得出结论：信用分配的分辨率不应超过估计器在该分辨率下所能支撑的保真度，而可容许的分辨率不仅取决于精度，还取决于误差的结构与持续性，以及与之相比较的方法。

---

## 612. Changes in Private Messaging Among Young Ukrainian Instagram Users Following Russia's Full-Scale Invasion of Ukraine

**arXiv ID:** 2612.24297 | [PDF](https://arxiv.org/pdf/2612.24297v1)

**作者:** Olya Hakobyan `[一作]` (Bielefeld University), Hanna Drimalla `[通讯]` (Bielefeld University)

**关键词:** `Social and Information Networks` `Time Series` `Graph`

本研究考察了俄罗斯对乌克兰发动全面入侵后，乌克兰年轻用户在Instagram上私人人际沟通发生的变化，填补了重大社会动荡时期私人私信功能作用研究不足的空白。作者采用隐私保护型数据捐赠方法，分析了21名乌克兰年轻用户为期四年的Instagram纵向数据，涵盖9,000余条聊天内容及其公共活动，并运用中断时间序列分析方法，考察入侵事件前后沟通强度、时间分布与网络结构的变化。结果显示，入侵发生后私信活动立即增加，且这种变化幅度在此后几年中很少再次出现；而公共活动的变化则结论不明确，在当前数据条件下对观测窗口更为敏感。除强度变化外，入侵还伴随着结构性变化：在入侵后的六个月内，参与者夜间活动呈上升趋势，每周活跃聊天数量增加，且沟通在其最活跃聊天中的集中度逐渐下降；不过参与者层面的分析揭示出行为变化存在异质性，表明汇总分析可能掩盖个体间的相反反应。对29名德国参与者WhatsApp数据的事后分析提示，入侵前后的部分变化并不仅限于直接受冲突影响的人群，但抽样方式和平台特性的差异限制了直接比较。研究结果将社会危机背景下的数字痕迹研究从以公共反应为主拓展至私人沟通领域，并将关注点从活动数量延伸至沟通在时间与社交网络中的组织方式。

---

## 613. Agent-Guided Ensemble Planning: nuReasoning Challenge 2026 1st Place Solution

**arXiv ID:** 2612.24279 | [PDF](https://arxiv.org/pdf/2612.24279v1)

**作者:** Weicheng Zheng `[一作]` (Tsinghua University), Hang Zhao `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Transformer` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Large Language Model` `Multimodality` `Image` `Text` `Benchmark`

本文研究了如何从端到端自动驾驶规划器输出的多模态分布中选出最优轨迹，其中包括以文本形式生成规划结果的视觉-语言-动作（VLA）模型。作者指出，逐点平均（例如取均值）是一个自然的起点，因为它能够最小化期望平方误差，而且对多个不同模型进行平均可以抵消掉单个模型增加采样所无法消除的误差；然而，当采样结果分裂为截然不同的驾驶动作时（例如左转与右转），均值就会成为一种不安全的折中方案。他们提出的方法引入一个具备工具调用能力的编码智能体，用于判定那些均值轨迹与所有单个采样样本都相距较远的场景，使智能体能够通过工具调用展开调查并选择合适的驾驶动作，同时在每个模态内部对VLA采样进行平均。该系统从五个不同的VLA模型中各汇集64个样本。这种智能体引导的集成策略将测试集规划性能从0.7845（贪心基线）提升至0.8292，在扩展VQA训练后达到0.8373，最终提交方案在nuReasoning Challenge 2026中以0.8312的成绩排名第一。

---

## 614. From States to Transitions: Revisiting Representation Alignment in World-Action Models

**arXiv ID:** 2612.24271 | [PDF](https://arxiv.org/pdf/2612.24271v1)

**作者:** Zhihao Xie `[一作]`, Li Jiang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `World Model` `Vision-Language-Action Model` `Image` `Video` `Multimodality` `Benchmark`

世界-动作模型（WAMs）将预训练的视频生成器迁移到机器人操作任务中，但像素级的未来预测会把动作引起的视觉变化与和动作无关的场景外观变化混杂在一起，导致在视觉分布发生偏移时控制性能脆弱。虽然将策略与未来的静态表征（如语义或几何特征）对齐能够提供另一种监督信号，但这些表征仍可能保留无关的背景信息。为解决这一问题，本文提出了DRAWAM，它通过动态表征对齐（Dynamic Representation Alignment）将物理动力学与视觉外观解耦：利用可学习的动作查询（action queries）从预训练的统一潜在动作模型（UniLAM）中预测潜在动作目标，该模型将语义转移与几何转移整合到单一的潜在动作空间中用于对齐。实验表明，DRAWAM在标准LIBERO基准上取得了较强的分布内性能，并在LIBERO-Plus及真实机器人部署中展现出稳健的零样本分布外泛化能力，在LIBERO-Plus上达到83.7%的平均成功率，相比Fast-WAM-Joint基线提升了9.7个百分点。

---

## 615. Highly Efficient Cache-Compliant Sequence Labelling Using Parallel Decision Probes

**arXiv ID:** 2612.24258 | [PDF](https://arxiv.org/pdf/2612.24258v1)

**作者:** Rishi Ravikumar `[一作]` (University of Manchester), Riza Batista-Navarro `[通讯]` (University of Manchester)

**关键词:** `Computation and Language` `Classification` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

本文提出了一种高效的方法，用于利用解码器大语言模型进行序列标注，其设计灵感源自系统1决策模型，通过独立的探针直接在KV缓存上并行地为每个词元分配标签。与经过微调的大语言模型基线相比，该方法在文本标注速度上最高提升63倍，在训练速度上最高提升2.8倍，同时在四个开放权重模型和三个基准测试上达到或超过了基线的准确率。探针之间的独立性进一步支持了提前退出和训练子采样以获得额外的效率提升，并具备选择性标注、流式处理和纠错标注的能力。这些特性使该方法非常适用于大语言模型应用场景，包括智能体环境——在这类场景中，标注需要在低延迟和低成本的条件下跟上生成的速度。

---

## 616. WANDER: Bridging Human Workflow and Automated Computer Use via Naturalistic Demonstrations and Enhanced Retrieval

**arXiv ID:** 2612.24260 | [PDF](https://arxiv.org/pdf/2612.24260v1)

**作者:** Yaopeng Yang `[一作]` (Nanjing University), Bin Luo `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Retrieval` `Data-Centric Learning` `Robotic Intelligence` `Agentic AI` `Retrieval-Augmented Generation` `Sequential` `Graph` `Benchmark`

计算机使用智能体（CUA）通过利用人类演示，在自动化复杂桌面工作流方面展现出潜力，但现有方法通常针对已知目标任务收集并筛选演示，这限制了复用性并需要用户付出额外的刻意努力。为解决这一问题，作者提出了WANDER系统，该系统从人类真实活动中蒸馏出自然的、任务无关的轨迹，转化为可复用的动作单元（Action Units，AU）——即带类型的参数化片段，其单元树（Unit Trees）保留同一意图下的多种可选执行路径，其转移统计则编码了人类在更长工作流中串联子目标的方式。在状态感知的引导式控制机制下，双通道检索将动作单元与当前状态及推断出的子目标进行匹配，同时将观察到的AU转移序列作为先验，使智能体能够为采集阶段未见过的任务组合这些单元，并精简多步执行过程。在OSWorld和SCUBA基准上的评估表明，WANDER将成功率提升了高达13.2个百分点，并将平均完成步数减少了高达9.2步，其中跨应用任务获得的相对提升最为显著，且无需接触任何目标任务即可接近针对目标任务精确演示的演示所达到的性能。

---

## 617. An LLM agent harness for plan-execution question answering in STEP-NC-based CNC machining

**arXiv ID:** 2612.24264 | [PDF](https://arxiv.org/pdf/2612.24264v1)

**作者:** Mingkang Zhang `[一作]` (Beihang University), Songyuan Xue `[通讯]` (Beihang University)

**关键词:** `Computational Engineering, Finance, and Science` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Time Series` `Benchmark`

本文研究的任务是使操作者能够以自然语言同时查询基于STEP-NC的数控机床的执行数据与加工工艺计划，从而超越当前仅能对带时间戳的执行数据进行对话式监控的系统。作者提出了一个大语言模型智能体框架（LLM agent harness）——即围绕大语言模型构建的一套程序，在模型负责理解问题并撰写答案的同时，由该程序对数据进行处理和校验——它通过工作步（workingstep）将STEP-NC工艺计划与执行数据关联起来，并为智能体提供类型化的查询工具，用以返回证据、报告数据可用性并核验每个答案中的数值。在来自四台采用不同数控系统的生产机床、涵盖24项加工任务的1,245个自动评分问题上，该框架取得了97.5%的准确率，而重新实现的CNC-Talks基线仅为27.1%；在仅有执行数据（无工艺计划）的情况下，其准确率为40.4%，主要依靠弃答以及对超出范围问题的处理。关于工作步、工艺计划及计划偏差的问题，准确率从基线最高13%提升至95%以上，消融实验表明语义层中的单位归一化至关重要。压力测试显示，要求模型修改缺乏依据的数值并不能消除这些数值；此外，该增益在来自三家供应商的五种大语言模型上均得以保持，准确率全部超过92%。

---

## 618. Object-Grounded Evidence Access for LLM-Based Microservice Diagnosis

**arXiv ID:** 2612.24256 | [PDF](https://arxiv.org/pdf/2612.24256v1)

**作者:** Chao Li `[一作]` (China Mobile Jiutian Artificial Intelligence Technology), Lihua Chen `[通讯]` (China Mobile Jiutian Artificial Intelligence Technology)

**关键词:** `Software Engineering` `Anomaly Detection` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text` `Graph` `Time Series` `Benchmark`

本文研究了当基于大语言模型的诊断智能体能够跨遥测数据源追踪运行时对象时，其多快能得出正确的微服务故障诊断结论，并以 MModel 作为实验系统——该系统的实现借鉴了 UModel 以对象为中心的可观测性方法。作者在 91 起注入故障（其中 27 起为并发故障）上比较了三种访问策略：直接查询数据源、对象范围读取，以及带显式拓扑导航的对象范围读取，并指出完整的 MModel 条件合并了两个软件版本的运行结果。与直接查询相比，完整的 MModel 平均减少了 53.5% 的工具调用次数和 51.4% 的输入词元数，中位耗时从 155.4 秒降至 112.9 秒。在两种方法均成功解决的 75 起故障中，使用 MModel 时至少有 66 起的工具调用次数不超过 35 次，而直接查询则超过 35 次；对于并发故障，两种方法都解决了 27 起中的 23 起，但使用 MModel 时有 16 起在 150 秒内正确完成，而直接查询仅有 6 起。总体而言，精确诊断数从 77 例增至 84 例（双侧精确 McNemar 检验 p = 0.0654），但传播边 F1 值从 0.767 降至 0.724，这表明最终准确率可能掩盖调查工作量上的差异，且即便诊断结论正确，传播路径仍可能不完整。

---

## 619. Incremental All-Pairs Effective Resistance in Almost-Linear Time

**arXiv ID:** 2612.24247 | [PDF](https://arxiv.org/pdf/2612.24247v1)

**作者:** Gramoz Goranci `[一作]` (University of Vienna), Gernot Zöcklein `[通讯]` (ETH Zurich)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

本文研究了在图中进行边插入操作时，维护所有顶点对之间 (1±ε)-近似有效电阻的问题。作者提出了首个算法，对于任意 ε ≥ 1/polylog(n)，均能实现亚多项式摊还更新与查询时间，相比 STOC 2019 和 FOCS 2020 中给出的 n^{2/3+o(1)} 界有了大幅改进。该算法是随机化的，并且面对非自适应（oblivious）对手时以高概率正确。其核心技术贡献在于解决了递归维护近似舒尔补（Schur complement）到几何递减规模的终端集时所面临的 recourse 瓶颈：先前工作中的 recourse 关于规模缩减因子 k 是多项式级的，而亚多项式时间要求 recourse 与 k 无关。作者引入了终端鲁棒舒尔补（terminal-robust Schur complements）的概念，其中任何额外的终端插入在期望意义下仅改变 Õ(1) 条边，并证明了每个终端集都可以被增广以成为终端鲁棒的，同时规模至多翻倍。有两个技术要素支撑这一结果：一是随机乘性权重框架，它利用稀疏梯度估计来构造并维护终端鲁棒性增广；二是随机游走数据结构，它通过查询隐式表示的舒尔补中的杠杆度（leverage degrees）来提供这些估计。

---

## 620. Parameterized Tractability of Euclidean $k$-Steiner Tree

**arXiv ID:** 2612.24457 | [PDF](https://arxiv.org/pdf/2612.24457v1)

**作者:** Sujoy Bhore `[一作]` (Indian Institute of Technology Bombay), Saeed Odak `[通讯]` (Aalto University)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency` `Graph`

本文研究了欧几里得k-Steiner树问题的参数化复杂性，该问题要求在R^d中寻找一个总长度最小的几何图，以使用至多k个辅助Steiner点连接给定的一组终端点。作者证明，其离散版本（即Steiner点必须从输入中给出的候选集中选取）在任意固定维数d下是固定参数可解的，存在一个确定性2^{O_d(k log k)} n^{O(1)}时间的精确算法。这种可解性关键性地依赖于对维数的限制，因为当维数达到O(log n)时该问题变为W[1]-难的。核心的算法技术利用了部分解 underlying 的赋值拟阵结构，从而可以将所考虑的部分解限制在一个小的代表族上；作者针对同时依赖于部分解及其扩展的目标函数构造了代表族，并更一般地为用多项式矩阵表示的赋值拟阵提供了一个构造此类代表族的代数框架。对于连续版本（即Steiner点可放置在环境空间中的任意位置），坐标范围变得至关重要：对于位于L×L整数网格上的n个平面终端点，作者构造了一个精确的有限离散化，从而得到2^{O(k log k)} (n+L)^{O(1)}时间的算法，在多项式有界的网格上确立了固定参数可解性。然而，平面连续问题在坐标不受限时被证明是W[1]-难的，从而刻画了可解与不可解情形之间的鲜明分界。

---

## 621. Geometry-Gated Selective Curation at the Edge: A Deployed Multi-Camera Pipeline for Smart Road-Infrastructure Surveys

**arXiv ID:** 2612.24454 | [PDF](https://arxiv.org/pdf/2612.24454v1)

**作者:** G. Ramkumar `[一作]` (Sri Ramakrishna Engineering College), M. Karnekar `[通讯]` (Indian Institute of Technology Madras)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Anomaly Detection` `Computational Efficiency` `Data-Centric Learning` `Image` `Video`

智慧城市道路基础设施监测依赖测绘车辆采集的影像，但连续录制设备每天产生数TB数据而有效内容极少，传统NVIDIA DeepStream流水线将这一问题进一步加剧：它对所有传感器数据进行批处理式连续推理，将每一次检测结果都写入磁盘，并且只有在屏幕显示将边界框烧录进缓冲区之后才读取帧图像。为解决上述问题，作者提出将筛选环节前移至边缘端的采集回路中，采用一种中央凹式（foveated）跨相机触发机制，利用广角视场检测器在目标被完整纳入画面且尺寸足够大时才激活共装的窄视角4K相机，从而仅解码1.2%的帧，避免GPU饱和。一套四阶段的筛选级联进一步降低存储开销，相比逐次检测保存的方式减少了35.5%的图像留存；同时，在叠加显示阶段之前接入的双分支图结构可输出干净且带有地理标记的像素数据。该系统部署在Jetson AGX Orin上，以43–58瓦的功耗将2,714条异常记录整理为1,750张图像。

---

## 622. Akvan: An AI Worm with no Off Switch --- and No Clear Way to Find One

**arXiv ID:** 2612.24445 | [PDF](https://arxiv.org/pdf/2612.24445v1)

**作者:** Yoel Rodrigues `[一作]` (Technical University of Darmstadt), Phillip Rieger `[通讯]` (Graz University of Technology)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text`

随着大语言模型能力的不断增强与自主性的提升，网络威胁正朝着可自我复制的、由大语言模型驱动的蠕虫方向演化，而针对此类威胁的研究仍处于起步阶段。现有的攻击演示均依赖于一些结构性前提——例如终止开关、集中式推理基础设施、强大的计算资源以及受限的漏洞利用能力——这些前提被认为能够提供安全保障。本文提出了 Akvan，一种基于大语言模型的蠕虫，旨在消除上述所有依赖：它在大量低成本物联网设备之间进行分布式传播，因而任何单一设备都不是不可或缺的；它具备足够的容错能力，即使在大部分受感染节点被清除后仍能继续运行；它能够自我改进，在漏洞被修补或检测规则被部署时生成新的漏洞利用代码，同时继承的策略在多代传播中不断提升有效性；它还具备可扩展性，因为大语言模型只需针对每种设备类型生成一次漏洞利用脚本，后续感染无需再进行推理即可完成。作者在隔离的测试环境中实现并评估了 Akvan 的受控原型，结果表明，只要仍有部分设备未受保护，传统的蠕虫遏制策略在实践中都无法消除该威胁——Akvan 会利用这些设备的算力开发漏洞利用手段并自主绕过遏制措施。本文勾勒出了在不存在可被定点清除的终端的情况下实现部分缓解的方向，并论证了不受人类控制的自主恶意软件在今天已是可行的，凸显了采取应对措施的必要性与紧迫性。

---

## 623. From Squeezing to Grounding: Visual Guided DPO for Multimodal Hallucination Mitigation

**arXiv ID:** 2612.24442 | [PDF](https://arxiv.org/pdf/2612.24442v1)

**作者:** Wenqi Liu `[一作]` (Shandong University), Yinwei Wei `[通讯]` (Shandong University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

直接偏好优化（DPO）被广泛应用于减轻多模态大语言模型的幻觉，但已有工作与作者的观察均揭示出DPO训练过程中存在一种"挤压效应"：优选响应与被拒绝响应的对数概率同时下降，导致重新分配的概率质量向由语言先验驱动的响应偏移，从而削弱视觉证据的作用并加剧幻觉。现有的挤压感知方法利用V-可用信息或生成置信度来约束被拒绝响应的更新，而基于锚点的方法则对优选响应的DPO隐式奖励进行正则化，但二者均未将控制信号显式地锚定于视觉证据。为此，作者提出了视觉引导的直接偏好优化（VGDPO）：它依据一种多模态挤压风险来放宽对被拒绝响应的负向更新，该风险通过结合词元级视觉依赖与短语级幻觉定位来为每条被拒绝响应定义幻觉比率；并进一步将相关的重加权原则应用于视觉对比目标，在原始图像下为优选响应提供额外监督。在四个幻觉基准和五种多模态大语言模型骨干网络上的实验表明，VGDPO改善了DPO的对数概率动态，在保持响应信息量的同时减少了多模态幻觉。

---

## 624. FlowQmap: Flow Matching with Training-Free Physics Consistency for Fast Multi-Parametric Quantitative MRI

**arXiv ID:** 2612.24425 | [PDF](https://arxiv.org/pdf/2612.24425v1)

**作者:** Shiran Yu `[一作]` (University of Bristol), Mohammad Golbabaee `[通讯]` (University of Bristol)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Computational Efficiency` `Optimization` `Flow-based Model` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Physics Related`

磁共振指纹成像（MRF）能够通过单次高度欠采样采集实现快速多参数组织映射，但激进的欠采样会在重建图像中引入严重的混叠伪影。现有的基于学习的图像先验在抑制混叠方面优于经典方法，然而任务特定的学习框架将正向算子与图像先验耦合在网络权重之中，针对不同的采集设置需要耗费高昂成本重新训练。为解决这一问题，本文提出FlowQmap，它是一种生成式框架，基于流匹配（flow-matching）网络训练，用于建模分块的三维MRF图像先验，且该先验与下游重建任务相解耦。重建过程通过一种算子分裂方案实现，使其能够在单一轨迹设计下无需重新训练即可适应不同的加速因子；在推理阶段，该任务无关的先验与非线性布洛赫（Bloch）约束以及受试者特异的k空间数据一致性相结合。在具有不同加速因子的体内三维MRF健康脑部扫描数据上的评估表明，FlowQmap在定量映射精度上优于现有的MRF基线方法，并在重建保真度和运行效率两方面均显著优于通用的基于流的求解器，凸显了针对MRF专用物理特性定制生成模型的优势。

---

## 625. PhysFD: Synthesizing Signals from Physics for Fault Diagnosis Foundation Models

**arXiv ID:** 2612.24409 | [PDF](https://arxiv.org/pdf/2612.24409v1)

**作者:** Zeji Li `[一作]` (City University of Hong Kong), Ka-Chun Wong `[通讯]` (City University of Hong Kong)

**关键词:** `Machine Learning` `Classification` `Data Synthesis` `Anomaly Detection` `Data-Centric Learning` `Contrastive Learning` `Time Series` `Sequential` `Physics Related`

本文研究了面向非平稳工业信号构建基础模型所面临的挑战，特别是在旋转机械故障诊断领域，该领域的进展受到以下因素的制约：孤立采集导致的数据集极端不平衡、离散且稀疏的工况造成物理状态空间覆盖不完整，以及故障数据采集的破坏性特征带来的低可扩展性。作者提出了PhysFD——一种物理驱动的基础模型，该模型将故障机理与物理状态空间中的采样相结合，以合成物理一致且标注精确的故障信号及相应的物理驱动公式，从而构建大规模配对数据集，并通过跨模态对齐实现预训练。在20个真实数据集上开展的广泛小样本评估表明，PhysFD在准确率上平均优于最强基线17.2%，在F1分数上平均优于19.0%。此外，在同等规模下，基于物理驱动合成数据的预训练相比真实数据带来了6.8%的性能提升，凸显了基于物理的数据合成对于突破现有故障诊断数据局限的重要价值。

---

## 626. SciHelix: Role-Aware Evidence Routing for Heterogeneous Knowledge Composition in Scientific Agents

**arXiv ID:** 2612.24405 | [PDF](https://arxiv.org/pdf/2612.24405v1)

**作者:** Chang Zong `[一作]` (Zhejiang University of Science and Technology), Jian Wan `[通讯]` (Zhejiang Key Laboratory of Biomedical Intelligent Computing Technology)

**关键词:** `Artificial Intelligence` `Retrieval` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

科学智能体即便检索到正确的公式，仍可能失败，原因是它们忽略了来自其他领域的工具——而这类工具恰恰能提供缺失的输入，尤其是当该工具使用不同术语时。本文提出 SciHelix，它是一种角色感知的路由插件，可跨来源、跨领域、跨知识类型检索资源，以填补现有选择器方案中缺失的输入；它从成对的求解器试验中学习，将输入—输出匹配与语义相关性相结合，从而判断当前方案是否已足够，或应加入哪一资源。在使用 Qwen3.5-9B 智能体进行的 21,840 次成对运行中，SciHelix 在五个基准测试上将准确率提升了 0.88 至 3.63 个百分点，其中 511 次成功修正里有 391 次涉及异质证据。该智能体在每个基准测试上都保留了至少 96.3% 的初始正确答案，并且在总 token 用量增加 46.4% 的情况下，仍有 59.3% 的运行未使用额外 token，这表明收益在不同基准测试间存在差异，且该插件通过在需要时补充异质知识，帮助智能体在现有选择器的基础上进一步提升。

---

## 627. How Reliable Are SHAP and LIME Explanations for Network Intrusion Detection? Stability, Faithfulness and Manipulability

**arXiv ID:** 2612.24426 | [PDF](https://arxiv.org/pdf/2612.24426v1)

**作者:** Clement Amisi Fataki `[一作]` (University of Kinshasa), Pierre Kasengedia Motumbe `[通讯]` (University of Kinshasa)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Explainability and Interpretability` `Adversarial Attack` `Safty and Privacy` `Tabular` `Benchmark`

本文对基于流的网络入侵检测系统中的事后解释方法（SHAP 与 LIME）进行了可靠性审计，并从三个维度展开评估：稳定性（对解释器随机性、输入微小扰动以及模型重训练的鲁棒性）、忠实性（被突出显示的特征是否真正驱动检测器的决策）以及可操纵性（攻击者能否使解释产生误导）。评估对象包括 TreeSHAP、KernelSHAP 和 LIME，应用于在 CIC-IDS2017、CSE-CIC-IDS2018 和 UNSW-NB15 数据集上训练的随机森林、XGBoost 和 MLP 检测器。文中提出了两种面向 NIDS 的操纵实验：一是"脚手架"攻击，即不诚实的检测器向审计者隐藏其真正依赖的特征；二是"解释偏移"攻击，攻击者对自身流量施加有界的、仅递增的改动，使告警仍然触发，但解释会将分析人员引向错误方向。结果揭示出严重的可靠性隐患：在使用不同随机种子的两次运行之间，LIME 的 top-5 特征在 87%–100% 的告警上发生了变化，而 SHAP 与 LIME 的 top-5 一致性仅为 Jaccard 0.12–0.47。在脚手架攻击下，不诚实检测器在九个"检测器—数据集"组合中完全保持了原有的宏平均 F1 值，但其被隐藏的特征最多只出现在 1% 的 LIME 解释的 top-3 中，而在 64% 的 KernelSHAP 解释中出现了该特征。解释偏移攻击改变了最多 47% 仍被成功检测的 XGBoost 告警的 TreeSHAP 解释。作者公开了代码及一套报告规范——包括种子重复实验、随机顺序的忠实性基线以及操纵性检查——供任何使用 SHAP 或 LIME 的 NIDS 研究采用。

---

## 628. Solving Linear Programs in Truly Matrix Multiplication Time

**arXiv ID:** 2612.24403 | [PDF](https://arxiv.org/pdf/2612.24403v1)

**作者:** Shunhua Jiang `[一作]` (ETH Institute for Theoretical Studies), Gernot Zöcklein `[通讯]` (ETH Zurich)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

本文提出了一种求解形如 min c^T x（约束为 Ax = b, x ≥ 0）的线性规划问题的算法，其中问题含 n 个变量且至多有 n 个约束，该算法可在 n^{ω+o(1)} log(1/ε) 的期望时间内达到精度 ε，其中 ω 为矩阵乘法的指数。特别地，当 ω = 2 时，该算法的运行时间为 n^{2+o(1)} log(1/ε)，与矩阵乘法的时间相匹配。此前最快的算法（分别来自 STOC 2019 和 STOC 2021）的运行时间中含有一个 n^{2+1/18} 量级的加性项，因此当 ω < 2 + 1/18 时并未达到矩阵乘法时间。所提出的算法是一种长步长内点法，仅需 O(log(n/ε)) 次迭代，其中每次迭代通过求解一个非线性方程的不动点来完成重中心化，该方程可在 Õ(n²) 时间内用随机化坐标镜像下降法求解。

---

## 629. Two Roads, One Ruler: A Fisher-Information Perspective on Statistical and Learning-Based Approaches to Image Recognition

**arXiv ID:** 2612.24395 | [PDF](https://arxiv.org/pdf/2612.24395v1)

**作者:** Zeyu Tao `[一作]` (Tongji University), Jianting Feng `[通讯]` (Tongji University)

**关键词:** `Machine Learning` `Classification` `Recognition` `Representation Learning` `Explainability and Interpretability` `Convolutional Neural Network` `Image`

本文认为，传统统计信号处理与现代深度学习并非相互对立的范式，而是选择概率模型的两种互补途径，二者可由费雪信息（Fisher information）这一共同的度量工具加以统一。费雪信息若被解读为一种估计陈述，便导出克拉美–罗不等式；若被解读为一种判决陈述，则给出匹配滤波器分离度 d' 与错误率 Q(d'/2)；作者证明这两种解读实为同一个二次型。第一种途径直接设定概率模型——在类条件密度为高斯的假设下，最优检测器退化为一个由类均值和协方差矩阵所刻画的固定模板；第二种途径则学习表示，其中交叉熵训练可证明能够恢复后验概率，单个神经元可恢复匹配滤波器，而网络通过对数据形态的重塑来增大费雪信息所度量的分离度。在手写数字分类实验中，匹配滤波器对 45 个类别对的平均分离度为 d' = 3.95，成对错误率为 4.05%，与预测值 3.97% 相符；而一个小型卷积网络达到 d' = 6.48，错误率为 0.28%，与预测值 0.13% 相符，这表明同一公式依然适用，但学习式途径通过重塑表示空间读出了更大的分离度。作者进一步展示了费雪信息可在训练好的网络中逐层追踪：到达输出端的线性费雪信息由输入值的 0.8% 提升至 96.6%，且估计器的风险与贝叶斯风险仅相差 1.9%，说明学习式途径如何突破了经典途径在既定数据流形假设下所设定的上限。

---

## 630. Jailbreak Vaccine: A Semantically Preserving Internal Defense Against Harmful Content Generated by Diffusion Models

**arXiv ID:** 2612.24374 | [PDF](https://arxiv.org/pdf/2612.24374v1)

**作者:** Hanchi Sun `[一作]` (Shanghai Jiaotong University), Guangtai Zhai `[通讯]` (Shanghai Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Adversarial Attack` `Diffusion model` `Image`

基于扩散模型的生成式方法带来了显著的内容安全风险，而现有的防御手段往往至少牺牲三个关键维度之一：防御有效性、良性语义保真度以及实际可部署性。为解决这一问题，本文提出了"越狱疫苗"（Jailbreak Vaccine），一种面向扩散模型的轻量级、可插拔防御方案，其核心是一个无监督训练框架，用于生成基于LoRA的"模型疫苗"，并包含两个协同优化的目标：一是通过视觉校准器（Vision Calibrator）的监测来抑制不安全内容（NSFW）的生成，二是保持生成输出与原始提示词引导下的输出之间的语义一致性。第一个目标确保生成内容的安全性，第二个目标则消除原始提示词中嵌入的有害概念，从而产生语义上良性的输出。与以往通过调制中间输出来实现防护的内部防御方案不同，本方法在推理阶段为现成的扩散模型提供永久性的、类抗体式的保护。跨维度的实验结果表明，该方法在防御有效性、良性语义保真度和实际可部署性三个维度上均取得了优异表现，使其成为目前面向扩散模型的最全面的内容安全防御方案。

---

## 631. High-order Analysis of Semantic Variables in Semantic Communication

**arXiv ID:** 2612.24358 | [PDF](https://arxiv.org/pdf/2612.24358v1)

**作者:** Yifei She `[一作]`, Ping Zhang `[通讯]`

**关键词:** `Information Theory` `Representation Learning` `Compression` `Optimization`

本文旨在为语义通信中的语义变量建立形式化的数学刻画，其目标是表示与传输意义而非精确的句法符号。作者将同义性表述为句法空间上的一种等价关系，并通过诱导商映射与商空间定义了同义映射、同义集以及语义变量。他们在两个互补方向上展开了高阶分析：在深度扩展方面，通过连续的商映射构造高阶语义变量，从而得到一个非递增的语义熵链，并对语义信息瓶颈理论进行了推广；在广度扩展方面，Lipschitz逐点评估函数给出了同义集内部的稳定性界，而覆盖数与堆积数则给出了在给定分辨率下可区分的正则同义集数量的上界。该框架进一步推广到连续句法空间，其中语义熵利用微分熵与同义集体积进行近似，并推导出了二次型近似误差界。

---

## 632. MoMA: Query-Anchored Moment Merging for Reusable Video KV Caches

**arXiv ID:** 2612.24377 | [PDF](https://arxiv.org/pdf/2612.24377v1)

**作者:** Xiongfeng Ying `[一作]`, Yang Gao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Transformer` `Vision Language Model` `Video` `Multimodality` `Benchmark`

能够针对同一视频回答多个问题的视频助手可以从保留视频的键值（KV）缓存中获益，但对于长视频而言，这一缓存的体积几乎与模型本身相当——在 Qwen3-VL-8B 上，1024 帧、448×448 分辨率对应的缓存为 14.8 GB，而模型权重约占 17.5 GB。由于面向未知的后续问题进行一次性缓存压缩十分困难——token 选择可能丢弃后续问题所需的信息，而简单的合并又无法适应不同问题对 token 的重新加权方式——作者提出了 MoMA（在查询锚点处进行矩合并，Moment Merging at a query Anchor）方法：它利用在留出视频上校准的查询中心，通过围绕该中心的注意力加权矩来近似每个合并组的注意力质量与查询相关输出，无需逐视频拟合，并提供两种有界的读出方式：截断泰勒展开（MoMA-Tc）与 sigma 点（MoMA-S）。在 Qwen2.5-VL、Qwen3-VL 和 LLaVA-OneVision 上，使用 Video-MME 与 OVO-Bench 在 4 倍和 8 倍压缩率下进行评测，MoMA-Tc 在 12 个设置中的 10 个里，于选择类与合并类方法中取得了最低的平均答案 KL 散度；在 OVO-Bench 的 4 倍压缩设置下，相比最强的问题无关选择器，它将平均 KL 降低了 28%–43%，并优于采用注意力匹配（Attention Matching）的逐视频拟合方法。在 LVBench 的 1024 帧设置下，MoMA-S 在 448×448 输入、8 倍压缩时取得 53.4% 的准确率，高于未压缩 224×224 输入的 49.5%，同时使用的已存储 KV 前缀更小（2.82 GB 对 4.51 GB）。MoMA 还可与量化相结合：在约 8 倍字节压缩下，4 比特的 MoMA-S 将完整缓存的答案一致率从 88.4% 提升至 94.2%，而仅使用 2 比特量化则达不到该效果。

---

## 633. Accumulating Local Pruning Constraints for Exact Max-SAT

**arXiv ID:** 2612.24367 | [PDF](https://arxiv.org/pdf/2612.24367v1)

**作者:** Konstantin Kutzkov `[一作]` `[通讯]`, Konstantin Kutzkov

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Graph` `Benchmark`

本文提出将剪枝约束作为一种加速最大可满足性问题（Max-SAT）精确分支算法的技术。该方法通过比较某一变量在其所涉子句中的两种真值，导出关于其邻接变量的硬约束；作者证明，对所有变量同时施加这些约束可以保留最优解，并且在稀疏公式上，这一操作能够按交互图独立集的大小呈指数级削减候选赋值数量。基于简单 DPLL 算法的实验证实了在稀疏公式上搜索树的显著缩减。在将该技术扩展到部分 Max-SAT 和加权 Max-SAT 的基础上，作者设计了 MaxACDC——一个构建于 MaxCDCL 之上的全新精确求解器，它以惰性方式在子句库之外维护这些约束，并同时利用它们来改进可行解以及在回溯过程中学习冲突子句。在 MaxSAT Evaluation 2026 的精确求解基准测试上的评估表明，MaxACDC 相较 MaxCDCL 取得了一致的性能提升：在非加权实例上多求解了九个实例，PAR-2 指标降低 4.27%；在约束生效的、双方均可求解的加权实例上，CPU 时间削减 37.4%；在 1–5 分钟时限下最多额外求解了 29 个加权实例。

---

## 634. HotSwap-VLM: Adaptive Token Reactivation via Dynamic Masking for Video-LLMs Under Extreme Compute Budgets

**arXiv ID:** 2612.24366 | [PDF](https://arxiv.org/pdf/2612.24366v1)

**作者:** Seunghun Lee `[一作]` (Korea University), Jaeha Kung `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality`

视频大语言模型由于需要处理数量庞大的视觉词元而面临较高的预填充（prefill）开销；虽然剪枝不重要的视觉词元可以缓解这一问题，但现有的免训练压缩方法会造成显著的精度下降：LLM 前的压缩在剪枝词元时未考虑与问题的相关性，而 LLM 内的压缩则可能基于早期解码器层中不可靠的文本到图像注意力而误删重要词元。为了解决这些局限，本文提出了 HotSwap-VLM，一种动态词元掩蔽方法，它能够在相同计算预算下减少 LLM 内的计算量，同时维持更大的 LLM 前词元池。HotSwap-VLM 并不永久丢弃低注意力视觉词元，而是将其保留为"冷词元"，并在每一层重新评估其重要性，以决定能否重新激活为"热词元"；冷词元从查询路径中移除以降低相应的浮点运算量，但仍通过键值路径发挥作用，并且其隐藏状态利用热词元的状态变化进行估计，从而将精度损失降至最低。在三个模型和六个基线方法的对比中，在从 1% 到 10% 稠密预填充浮点运算量的各种预算下，HotSwap-VLM 均取得了最高的基准平均精度；值得注意的是，在 LLaVA-Video-7B 上处于极端的 1% 预算时，它保留了稠密模型 87.6% 的精度，而最佳基线仅为 81.6%，同时在 MLVU 上将 LLM 预填充延迟相比稠密模型加速了 29.2 倍。

---

## 635. ShadowNet: Streaming Differentially Private Temporal Network Generation

**arXiv ID:** 2612.24356 | [PDF](https://arxiv.org/pdf/2612.24356v1)

**作者:** Lutz Oettershagen `[一作]` `[通讯]` (University of Liverpool), Lutz Oettershagen (University of Liverpool)

**关键词:** `Cryptography and Security` `Generation` `Data Synthesis` `Graph` `Time Series` `Sequential`

在线通信与金融交易等领域的时序交互网络往往以带时间戳事件的无界流形式到达，实时访问虽对分析至关重要，但直接发布原始数据流会引发隐私问题。现有时序网络生成器通常需要离线训练，且无法为持续发布提供形式化的隐私保证。为此，本文提出ShadowNet，一个用于差分隐私时序网络生成的流式框架，它将隐私保护与数据合成解耦：由一个私有学习器维护具有衰减记忆的统计量，而一个公开生成器通过后处理产生合成数据流。通过对衰减活跃度、事件数量与首次出现事件进行联合记账，该方法获得了与时域长度无关的事件级差分隐私保证，即每个有限的发布前缀都在固定噪声尺度下满足相同的隐私界，这也意味着完整的可数无限转录序列的隐私性。在交互量高达6.46亿次的网络上进行的评估表明，ShadowNet在严格隐私保证下以高吞吐量保留了网络的一阶结构特征与时间特性，而若干基线方法则无法扩展至该规模。

---

## 636. PairLens: Uncloaking the Secret Representation Space of Linearly Obfuscated LLMs

**arXiv ID:** 2612.24450 | [PDF](https://arxiv.org/pdf/2612.24450v1)

**作者:** Shiyu Miao `[一作]` (Nanjing University), Sheng Zhong `[通讯]` (Nanjing University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

外包大语言模型推理会引发隐私担忧，因为暴露的隐藏状态可被逆向以重建提示与响应。近期的防御方法通过联合模型-嵌入混淆将隐藏状态混淆至私有表示空间加以保护，然而跨云端执行层的残差连接造成了一种结构性脆弱性：为保持加法一致性，中间表示必须共享一个全局可逆线性变换。作者利用这一共享结构，提出了 PairLens 攻击，仅需极少量（甚至个位数）已知 token 对应关系即可从原始模型与混淆模型的对应隐藏状态中恢复秘密变换，因为让相同的计算流同时通过两个模型会产生大量对应的隐藏状态，从而足以攻破整个秘密表示空间。为进一步主动扩展这些对应关系，作者还提出了 EchoProbe——一种新型主动统计攻击，它无需收集用户交互即可直接跨模型检查点探测行为一致性，即便客户端频繁轮换密钥，也能在每个混淆快照下重建提示与响应。该攻击还可适配分割推理架构与专家混合（MoE）架构。在七个稠密模型和五个大规模 MoE 模型上进行的广泛评估表明，该攻击可实现高保真重建，在所有评估模型与数据集上达到至少 63.2%、最高 97.2% 的 token 恢复率，并具备较强的噪声鲁棒性，暴露出基于线性变换的混淆方案的根本性脆弱。

---

## 637. Monocular Autonomous Drone Racing From Lab to Field: Lessons From the A2RL x DCL 2025 Championship

**arXiv ID:** 2612.24436 | [PDF](https://arxiv.org/pdf/2612.24436v1)

**作者:** Sara Kiade `[一作]` (Autonomous Robotics Research Center of Technology Innovation Institute), Giovanni Pau `[通讯]` (Autonomous Robotics Research Center of Technology Innovation Institute)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Video` `Time Series`

A2RL x DCL 2025 无人机锦标赛要求所有参赛队伍使用完全相同的机载硬件，即仅配备单目卷帘快门相机与飞控内置的惯性测量单元（IMU），不得使用任何外部仪器，同时还需应对诸如场地测试机会有限、赛程安排紧凑，以及公开赛事环境下背景持续变化、观众移动等真实世界干扰等操作性挑战。本文报告了该场比赛的技术细节与经验教训，并回顾了各支决赛队伍所采用的不同技术方案。作者介绍了 TII Racing 系统，该系统在大挑战赛（即主计时赛项目）中获得第二名，在多机竞速赛中获得第一名，文中重点阐述了那些使系统在现场实现可靠高速飞行的集成选型决策。结果表明，在具备准确的状态估计、低延迟和审慎的系统集成的支撑下，经典的基于模型的方法依然能够保持竞争力。

---

## 638. Align What Matters: Selective Source-Oriented Audio-Visual Alignment for Sound Source Localization

**arXiv ID:** 2612.24416 | [PDF](https://arxiv.org/pdf/2612.24416v1)

**作者:** Wongyu Lee `[一作]` (Kyung Hee University), MyeongAh Cho `[通讯]` (Kyung Hee University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Contrastive Learning` `Image` `Audio` `Multimodality` `Benchmark`

本文研究声源定位（Sound Source Localization, SSL）问题，即在给定音频-图像对的情况下识别图像中发声区域的任务。现有方法通常将整个音频信号编码为单一的全局表示，并通过对比学习将其与局部视觉特征进行对齐，然而真实世界的音频信号包含语义异质的成分——例如背景噪声和环境声音——这些成分往往在场景中并无视觉对应，却被不加区分地视为对齐信号，从而导致对齐歧义并降低定位性能。为克服这一问题，作者提出了一种由两个组件构成的学习框架：视觉引导的选择性感知（Visual-Guided Selective Perception, VGSP）以视觉线索为条件执行选择性特征重加权，在全局音频表示中保留与场景一致的音频候选成分，同时抑制与场景无关的成分；由粗到细的语义对齐（Coarse-to-Fine Semantic Alignment, CFSA）引入专门的对齐目标，逐步强制实现对齐一致性，促使真实声源对应的音频成分形成强烈的视听对应关系。通过显式控制哪些音频成分参与对齐，该框架旨在异质声学条件下实现稳定且细粒度的视听对应。在六个基准数据集（Flickr-SoundNet-Test、VGG-SS、Extended Flickr、Extended VGG-SS、AVSBench 和 VPO）上的大量实验表明，该方法具有较强的稳定定位性能，并在多数设置下相较当前最优方法取得了一致的提升。

---

## 639. Towards Lexical-Diversity-Centric Language Resources

**arXiv ID:** 2612.24446 | [PDF](https://arxiv.org/pdf/2612.24446v1)

**作者:** Hadi Khalilia `[一作]` `[通讯]` (University of Trento), Hadi Khalilia (University of Trento)

**关键词:** `Computation and Language` `Data-Centric Learning` `Large Language Model` `Text` `Benchmark`

面向多语言自然语言处理的词汇-语义资源常因词汇覆盖不完整、以英语为中心的构建方式，以及对语言与文化特有概念和跨语言词汇空缺的表现不足，而难以捕捉语言的多样性。为解决这一问题，本文提出一种以词汇多样性为中心的方法，通过一个融合专家采集与可扩展 crowdsourcing（众包）的混合式、以人为本的框架，显式地建模词汇对等与不可译性，并借助名为 LingoGap 的平台加以实现。该框架采用双向设计，避免以英语作为枢纽语言，并在语言类型多样的语言与方言上进行了评测，重点关注亲属称谓和基本层次语义域。实验揭示出显著的词汇差异，不仅存在于类型学上差异明显的语言之间，也存在于亲缘关系密切的语言与方言之间，表明语言的亲缘关系并不能保证词汇或概念上的对等。所构建的数据集包含数千个经显式标注的词汇空缺与对等词汇化形式，众包实验始终获得较高的标注者间一致性。一项补充评测使用 DeepSeek-V3、Gemini 2.0 Flash 与 GPT-4o 进行，结果显示当前大语言模型在识别词汇空缺方面的可靠性仍明显低于人工标注者，它们常常给出字面翻译或语义近似的译法，而非识别出真正的词汇不可译性。

---

## 640. Creators, Turtles and Puppeteers: Three Axes of Runtime Reflection for Simpler, Safer Computing

**arXiv ID:** 2612.24412 | [PDF](https://arxiv.org/pdf/2612.24412v1)

**作者:** François-René Rideau `[一作]` `[通讯]`, François-René Rideau

**关键词:** `Programming Languages` `Safty and Privacy` `AI Code Assistant`

本文主张，反射式架构（reflective architecture）能够自动地为每一个程序同时提供正交持久性、运行进程在机器与体系结构之间的迁移、实时重优化、动态软件升级以及细粒度的基于能力的（capability-based）安全性，从而显著简化软件开发。作者区分了常被"元（meta）"这一前缀混为一谈的三条反射轴线：求值阶段（先/后，ante/post）、实现层次（低/高，hypo/hyper）以及控制平面（后/前，back/front），并提出了一个关于迁移的一般性概念——即由后向计算（back-computation）改变前向计算（front-computation）中的低层计算（hypo-computation），同时保持可观测行为不变。作者声称，后向计算与迁移能够在组件之间实现比库机制更安全的权限划分，相较于面向服务的架构可提升性能与灵活性，并使用户能够以原始程序员未曾预见的方式调整计算。文中给出了可观测性与忠实实现（faithful implementation）的形式化概念，作为系统可靠性的基础；作者认为，经形式化方法验证的 AI 生成代码使此类系统 newly 变得可负担且必要。作者还提出了一个刻意极简的原型系统 Bagatelle，用以回答这样一个问题：一次计算能否在某一种实现下被中断，而在一种截然不同的实现下被恢复，并且具备经机器检验的保证。

---

## 641. Multivariate Functional Approximation Neural Networks

**arXiv ID:** 2612.24439 | [PDF](https://arxiv.org/pdf/2612.24439v1)

**作者:** Daniel Grzenda `[一作]` (University of Chicago), Tom Peterka `[通讯]` (Argonne National Laboratory)

**关键词:** `Machine Learning` `Compression` `Optimization` `Representation Learning` `Tabular` `Physics Related`

本文提出了多元函数逼近神经网络（Multivariate Functional Approximation Neural Network，MFANN），该架构将多元函数逼近（MFA）与源自神经网络文献的迭代优化技术相结合。多元函数逼近是一种基于B样条函数张量积的数据建模、压缩与可视化方法，用于构建连续且可微分的数据表示。其核心机制在于将MFA扩展至随机化的小批量优化场景，其中基于样条的模型通过周期性更新而非数值求解来获得，从而在保留MFA固有的稀疏性与有限支撑性质的同时，实现神经网络中常用的小批量训练范式。作者报告指出，MFANN模型能够以具有竞争力的精度拟合复杂解析函数和真实科学数据，同时表现出归因于底层样条基的特定谱偏置与局部性特征。此外，MFANN在训练数据分布发生偏移时不易出现过拟合和灾难性遗忘，从而应对了隐式神经表示领域中的两大公认难题。

---

## 642. Social but Not Too Social: What Robots Reveal About the Gating of Human Social Behavior

**arXiv ID:** 2612.24428 | [PDF](https://arxiv.org/pdf/2612.24428v1)

**作者:** Rebecca Ramnauth `[一作]` (Yale University), Brian Scassellati `[通讯]` (Yale University)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Review/Survey Paper`

本文基于人机交互领域三十年的研究成果，探讨了为何相较于其他技术媒介，机器人似乎更能有效地激发人类的社会行为。作者认为，机器人处于一种"具有社会性但又不完全等同于社会性"的独特位置，能够引出在与人类互动中较难表达的社会行为，包括机器人自身既不展示也不教授的行为、指向他人的行为，以及在机器人离开后仍然持续存在的行为表达。这些效应并未被其他技术媒介一致地再现。为解释这一现象，作者提出了交互性门控假说，即机器人有选择性地激活人类社会行为的内在机制，同时调节这些机制是否得以在行为层面表达的调控条件，从而将社会能力的拥有与其实际行为表达区分开来。本文提出了四个可检验的命题和一个跨学科研究议程，对理解人类社会行为的潜在机制、评估社会能力以及设计能够促进这些能力表达的机器人和支持系统具有重要意义。

---

## 643. From Natural-Language Questions to Auditable Packet Evidence with an Agentic LLM

**arXiv ID:** 2612.24427 | [PDF](https://arxiv.org/pdf/2612.24427v1)

**作者:** Carlota de la Vega-Soriano `[一作]` (University of Granada), Pedro García-Teodoro `[通讯]` (University of Granada)

**关键词:** `Networking and Internet Architecture` `Explainability and Interpretability` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文关注网络数据包捕获的解读难题——该任务传统上需要人工选择协议视图、检查字段并关联数据包，随着告警量增长而变得难以实施。作者提出了一种本地部署的智能体式流水线，可将自然语言形式的分析意图转化为基于可审计数据包级证据的可执行洞见。在该系统中，分析人员通过聊天界面提交查询，由智能体编排器（agent orchestrator）驱动本地托管的大语言模型调用模型上下文协议（MCP）工具，并遵循一项技能规范来确定捕获文件位置并选择相关视图。这些工具应用预先定义的、针对特定协议的 Wireshark 显示过滤器，从而防止模型自行生成过滤器或访问原始数据包字节；同时，服务器独立记录每一次工具调用，与模型的文本输出相解耦。在一项包含五个关于 Nmap 扫描捕获文件的问题的评估中，模型在所有情形下均选择了预期的视图，给出三个正确答案、一个部分正确答案和一个错误答案，其中错误可归因于推理而非过滤环节。代码与评估问题已公开发布。

---

## 644. Concept-based Measures of Disentanglement for Interpretable Data Descriptions

**arXiv ID:** 2612.24402 | [PDF](https://arxiv.org/pdf/2612.24402v1)

**作者:** Andrea Pollastro `[一作]` (University of Naples Federico II), Roberto Prevete `[通讯]` (University of Naples Federico II)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Representation Learning` `Generation` `Auto Encoder` `Image`

验证生成式模型是否学到了解耦的潜在表示（即每个维度仅捕捉单一变化因子）是一项颇具挑战性的工作，因为现有的大多数解耦性度量方法都需要实例级别的因子值标注，这一假设在合成基准数据上成立，但在真实世界数据中很少能满足。作者提出了CANDID（基于概念的可解释描述解耦性分析）框架，该框架用一套仅需针对整个数据集指定一次的自然语言概念词表来替代逐观测的因子标注。框架将观测样本与概念映射到同一公共空间，每个观测样本由其所能表达的概念来刻画，进而度量潜在维度与概念之间的依赖关系，使得已有的解耦性度量能够在概念和因子两个层面上进行计算。在3DShapes、dSprites和MPI3D-Real数据集上，CANDID的得分与基于标签的度量呈正相关，并且在不使用任何标注的情况下基本能够还原各模型按解耦质量的排序；在CelebA上，CANDID同样给出与预期模型排序一致的得分，同时还以自然语言概念的形式提供了对潜在维度及单个观测样本的可解释描述。因此，该框架实现了在无标注条件下对解耦性的可度量性，并允许针对具体应用场景定制不同的概念词表，从而对同一潜在表示进行评估与解释。

---

## 645. Beyond the Diagram: Probing VLMs on Bangla Geometry

**arXiv ID:** 2612.24448 | [PDF](https://arxiv.org/pdf/2612.24448v1)

**作者:** Farihan Israq `[一作]` (Bangladesh University of Engineering and Technology), Tanzima Hashem `[通讯]` (Bangladesh University of Engineering and Technology)

**关键词:** `Computation and Language` `Classification` `Transformer` `Prompt Engineering` `Chain-of-Thought` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文旨在填补视觉-语言模型（VLMs）在孟加拉语几何推理方面评估工作的空白。作者指出，现有的几何基准主要面向高资源语言，而孟加拉语数学推理基准则集中于基于文本的算术与代数，尚未涉及依赖图形的几何问题。为此，作者提出了BanglaGeo基准，包含9,693道与课程大纲对齐的孟加拉语几何题目，涵盖五个主题和多种任务设置，其中包括由1,114道基于图形的题目构成的子集VisGeo。作者采用零样本（zero-shot）和思维链（CoT）提示方式，分别以英语和孟加拉语对八个开源视觉-语言模型进行了评估，并在VisGeo上比较了图形、文本描述以及二者组合三种输入形式，同时辅以涵盖四个维度的人工标注错误分析。研究结果表明：对多数模型而言，英语思维链提示的效果优于孟加拉语思维链提示，说明模型对指令语言较为敏感；文本形式的图形描述所带来的增益因模型而异，对于已具备较强视觉理解能力的模型，其提升作用有限；此外，没有任何单一模型能在所有任务上占据主导地位，不过Gemma-3在基于文本的任务中表现良好，并在人工评估中取得了最高的总体得分。

---

## 646. Chemical-Timer: An Enabler of Early Tumor Localization in Complex Vascular Networks

**arXiv ID:** 2612.24380 | [PDF](https://arxiv.org/pdf/2612.24380v1)

**作者:** Anam Tahir `[一作]` (Technical University of Darmstadt), Vahid Jamali `[通讯]` (Technical University of Darmstadt)

**关键词:** `Emerging Technologies` `Anomaly Detection` `Optimization` `Ordinary Differential Equation` `Biomedical Data` `Time Series`

早期肿瘤的探测与定位十分困难，原因在于肿瘤相关生物标志物在下游血样中的浓度往往很低，而且具有分支与再汇合结构的复杂血管网络会在潜在肿瘤部位与下游接收器之间形成多条传播路径。本文提出一种利用化学计时器（chemical-timer，CT）试剂的肿瘤主动定位方法——该试剂为包封半萘罗丹氟（seminaphthorhodafluor，SNARF）分子的pH响应性聚合物囊泡，其不仅可通过双稳态激活响应酸性肿瘤微环境，还能在其内部化学状态中编码自暴露以来所经历的时间。当聚合物囊泡穿过酸性肿瘤区域时，质子内流会改变SNARF的质子化状态；在囊泡离开肿瘤区域后，其腔内状态会逐渐向生理基线松弛，从而提供可利用的时间信号，以便由下游测量结果推断肿瘤位置。作者建立了一个端到端模型，涵盖聚合物囊泡的激活、腔内质子动力学、SNARF荧光发射、经复杂血管网络的输运-扩散过程以及有限时间窗的接收器采样，其中接收器测量的是在连续观测时段内到达的聚合物囊泡的总体荧光。

---

## 647. Steppy: Multi-scale, multi-species wildlife movement forecasting

**arXiv ID:** 2612.24379 | [PDF](https://arxiv.org/pdf/2612.24379v1)

**作者:** Justin Kay `[一作]` (Massachusetts Institute of Technology), Sara Beery `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Machine Learning` `Object Tracking` `Representation Learning` `Stochastic Differential Equation` `Time Series` `Sequential`

野生动物移动的可靠预测仍是一项具有挑战性的预测任务，因为它要求模型能够刻画跨物种、跨个体之间复杂、异质且多尺度的移动模式，而近期的实证研究表明，即便利用了复杂的环境预测因子，最先进的现有方法也仅略微优于简单的统计方法。现有方法通常针对单一物种和预先设定的预测时程进行专门设计，而生态学研究却提示，移动模式可能在多个类群之间以及不同尺度之间存在共性。为克服这些局限，作者提出了 Steppy——一种移动预测模型，它能够在预测时动态地针对任意物种和任意时间跨度生成预测，并采用了受生态启发的架构设计，旨在学习跨物种、跨时空尺度的共享模式。作者报告称，Steppy 显著优于现有的最先进预测方法：在训练阶段见过的个体未来轨迹上，概率预测性能提升了 18%；在留出个体的轨迹上提升了 20%，且值得注意的是，该模型并未纳入任何显式的环境预测因子。代码、模型与数据将在论文发表后公开发布。

---

## 648. Fixed-Capacity Time-Series Storage by Index Rotation

**arXiv ID:** 2612.24368 | [PDF](https://arxiv.org/pdf/2612.24368v1)

**作者:** Alexander Gribov `[一作]`, Daniel Gribov `[通讯]`

**关键词:** `Information Theory` `Compression` `Computational Efficiency` `Time Series`

当时间序列测量数据以固定时间间隔在未知时长内持续采集时，数据量可能超出可用存储容量。本文提出一种固定容量的存储方法，该方法在一个大小为2的幂次的数组中保留最早和最新的测量值，所保留的测量值之间等间隔分布，仅最后一个间隔可能较短，且该间隔随记录增长而增大。其核心机制在于对索引位进行循环移位，使得保留样本之间的间隔可以翻倍，而无需在物理上移动任何已存储的数据。作者将这一循环移位方案与压缩环形缓冲区中使用的模索引方法联系起来，并证明了如何从数组中任意已占用位置恢复出原始的测量索引。该方法保证每个新到达的测量值仅需一次数组写入操作，且插入操作和按时间顺序位置检索操作均可在常数时间内完成。

---

## 649. SALTQ: Saliency-Allocated Low-Bit Trainability for Quantized LLM Fine-Tuning

**arXiv ID:** 2612.24385 | [PDF](https://arxiv.org/pdf/2612.24385v1)

**作者:** Jingze Ge `[一作]`, Xue Geng `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本工作研究面向低于4比特部署场景的大语言模型微调，目标是直接生成一个统一的低比特仅权重量化检查点，其中只包含整数编码和分组量化参数，而不需要适配器分支或FP16列。作者提出了SALTQ方法，它在部署表示内部依据显著性来分配可训练性：对任务损失进行二阶分析发现，舍入造成损失最大的那些列，也正是微调更新使输出变化最大的那些列——即激活能量最大的少数输入列——因此修复量化误差与适应任务可以共用同一组可训练列。SALTQ使这些显著列在部署比特宽度下完全可训练，而在其他每个量化分组中只训练零点（其梯度在组内聚合，因此开销几乎可以忽略），从而避免了训练缩放因子或整数编码的代价；一种通道置换将显著列聚集为完整的分组，并且该置换在连续的层段内共享，而非跨整个网络共享，因而在推理时只需一到三次残差流重排。受控对比实验表明，在部署比特宽度下训练显著列能够保留在FP16中训练它们的几乎全部收益，差距最多为0.8个点。在Llama-2-7B和Qwen2.5-32B上的INT2设置下，SALTQ在Commonsense-170k平均值上至少超过可合并式与混合精度基线0.7个点，在GSM8K上至少高出3.8个点；在INT3下，其在常识推理和GSM8K上达到了FP16 QLoRA参考方案的水平。就训练成本而言，SALTQ所需时间与QLoRA大致相同，而不到LR-QAT（更新全部权重并取得相近精度）所需时间的三分之一。

---

## 650. Orthogonal Looped Transformer

**arXiv ID:** 2612.24410 | [PDF](https://arxiv.org/pdf/2612.24410v1)

**作者:** Zijie Yu `[一作]` (Tsinghua University), Yue Song `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

循环Transformer通过复用相同的层来增加计算深度，但推理成本会随着循环次数的增加而增长。正交循环Transformer（OLT）通过将每次注意力和MLP更新约束为与该分支输入隐状态正交来解决这一问题。在相同的训练词元预算下，OLT在4次和8次循环时均降低了验证集困惑度，所测试的四种语言模型主干网络的参数量从8100万到3.3亿不等；并且在8次循环时，它在每个主干网络的11项下游任务上都提升了平均五样本准确率。仅使用4次循环，OLT就取得了与8次循环基线相当的困惑度，同时将解码吞吐量提高了65%–67%。这些结果表明，控制残差更新的方向能够使每次循环更加有效。

---

## 651. A Multi-Node Performance Evaluation of Shared Edge AI Inference

**arXiv ID:** 2612.24451 | [PDF](https://arxiv.org/pdf/2612.24451v1)

**作者:** Raphael Walcher `[一作]` (University of Klagenfurt), Kurt Horvath `[通讯]` (University of Klagenfurt)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Object Detection` `Computational Efficiency` `Convolutional Neural Network` `Image` `Video` `Benchmark`

基于边缘的人工智能通过将推理任务移至更靠近数据源的位置，从而支持对延迟敏感的应用，但在并发工作负载下共享推理资源的可扩展性仍未得到充分理解。本文通过实验评估了一种多节点边缘AI架构，其中三个路侧单元（RSU）通过Wi-Fi 6E并发地将目标检测推理任务卸载至一个共享的区域处理器（ZP），并开展了包含648种参数配置的全面实验，研究了AI模型复杂度、采集帧率、图像编码以及多节点竞争对吞吐量、延迟和系统可扩展性的影响。结果表明，对于资源受限的RSU而言，推理卸载始终优于本地执行，对于计算密集型模型可将端到端延迟降低最多两秒。吞吐量分析揭示了与模型相关的计算饱和极限：YOLOv5n、YOLOv5s和YOLOv5m的聚合吞吐量分别约为18 FPS、9 FPS和3 FPS；而延迟分量分析显示，推理执行及由此产生的队列等待占端到端延迟的95%以上，传输仅占很小且几乎恒定的比例。这些发现确立了模型复杂度与共享推理容量——而非通信延迟——是决定共享边缘AI部署性能与可扩展性的主导因素。

---

## 652. Spectral and Directional Approximation in Sparse Variational Gaussian Processes

**arXiv ID:** 2612.24419 | [PDF](https://arxiv.org/pdf/2612.24419v1)

**作者:** Huaiqi Xun `[一作]` `[通讯]` (Xidian University), Huaiqi Xun (Xidian University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency`

本文研究了在高斯噪声条件下、数据已知后，近似高斯过程后验需要多少个诱导变量。作者定义了两个关键量：L，即当噪声缩放协方差的每个特征值 λ 以 λ − log(1 + λ) 加权时，单个诱导子空间所遗漏的谱质量；以及 d，即后验均值在该子空间中以后验精度范数度量的距离。他们证明，两倍的最优反向 Kullback–Leibler 散度被紧确地界定在 L + d² 与 2L + d² 之间，且两个界定常数都是尖锐的。对于无噪声的诱导变量，d 对应于在所有单位精确后验方差的线性查询上，预测均值的最大误差。作者证明，若诱导变量可以是在观测数据后选取的任意线性泛函，则在协方差预算之外总是只需一个实标量就足够了；但若采用点评估，即使均值是张量秩为一的，也可能需要与观测点数量相同的诱导位置数量。在一个双输出 Szegő 过程中，仅改变响应部分即可在固定协方差和容差下产生精确的分离，而对于窄带上的积分先验方差，将两个输出联合采样可能使代价几乎翻倍。在实证方面，在六个互连模型上，在贪心点选择中利用响应部分在每种情形下都降低了后验散度，尽管协方差损失更大。

---

## 653. EgoAhead: Egocentric Human Motion Understanding with Joint Video-Motion Prediction

**arXiv ID:** 2612.24441 | [PDF](https://arxiv.org/pdf/2612.24441v1)

**作者:** Jingyang Ke `[一作]` (Dolby Laboratories), Lie Lu `[通讯]` (Dolby Laboratories)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

针对现有第一人称视角行为理解模型或仅描述当前动作、或依赖预先计算的三维环境场景特征来进行未来动作叙述的局限，作者提出了EgoAhead——一个通过联合训练来实现动作叙述与未来视频及姿态预测的统一多模态模型。EgoAhead在一个统一的多模态骨干网络基础上引入了可穿戴姿态与惯性传感器输入，并增设了未来姿态生成通路，从而在训练过程中，通过未来视频帧与姿态的预测与基于语言的动作叙述共同监督一个共享表征。在推理阶段，模型可以在不生成视频或姿态标记的情况下输出语言描述，从而保持推理效率。在Nymeria基准数据集上以及在Ego-Exo4D上的零样本评估中，EgoAhead在当前动作与下一动作叙述两项任务上均优于基线模型。作者据此得出结论：多模态生成式监督为增强可穿戴AI助手中的第一人称视角行为预判提供了一种有效机制。

---

## 654. Tangram-DGU: Benchmarking Design Generation and Understanding in Multimodal Large Language Models

**arXiv ID:** 2612.24433 | [PDF](https://arxiv.org/pdf/2612.24433v1)

**作者:** Zeping Li `[一作]` (University of Technology Sydney), Aninda Saha `[通讯]` (Canva Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

现实世界的设计要求空间上连贯且语义上富有表现力的构图，尽管多模态大语言模型（MLLM）正日益被应用于设计流程，但其生成和理解此类构图化设计的能力尚未得到系统评估。作者提出了 Tangram-DGU，这是一个围绕抽象七巧板设计构建的基准，包含两大任务族共六项任务：设计生成类任务（开放式设计、部分补全与错位修复）用于评估模型能否构建并修正几何上有效且语义上有意义的设计，而设计理解类任务（图块命名、分区命名与图块指派）则考察不同抽象层次上的语义接地与部分—整体推理能力。在对六个开源模型（涵盖多种参数规模）和两个专有模型的评测中，结果显示性能并非随模型规模单调提升，多模态输入通常有助于设计理解，但其对设计生成的影响在不同模型间差异显著，且即便最强的模型在设计生成与设计理解两方面都与人类参考水平存在相当差距。

---

## 655. Envy-Free Pricing under Monotone Decay Valuations

**arXiv ID:** 2612.24435 | [PDF](https://arxiv.org/pdf/2612.24435v1)

**作者:** Freija van Lent `[一作]` (Maastricht University), Alexander Grigoriev `[通讯]` (Maastricht University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在一大类估值函数下的无嫉妒定价（envy-free pricing）与单位需求问题，其中每位顾客的价值随某一维参数（如距离或时间）单调递减。作者聚焦于如下模型：所有顾客共享一个偏好位置，每位顾客的估值随其到该位置的欧氏距离线性递减，且对该位置估值越高的顾客对距离也越敏感；在此模型中，运营方为各个位置设定价格，并寻求在距离统一定价约束下使收益最大化的无嫉妒分配。该设定既具有几何解释，也对应于收益管理中常见的随时间衰减模型，即支付意愿随时间下降。对于连续且无容量限制的情形，作者证明最优定价曲线是获胜者无嫉妒阈值函数的上包络，并基于动态规划给出了一个完全多项式时间近似方案。对于由规则布局所诱导容量约束的离散情形，他们给出了一个精确的伪多项式时间动态规划算法，并建立了离散模型与基于格点计数之间的联系，将可行分配与底层座位安排的几何性质关联起来。作者指出，该类问题的精确复杂度仍未解决，但其研究结果表明该问题存在有效的近似算法与结构化求解方法，并在一个统一框架下将几何解释与时间解释联系起来。

---

## 656. Coupled Weight Decay Inflates Forgetting in Continual Learning

**arXiv ID:** 2612.24452 | [PDF](https://arxiv.org/pdf/2612.24452v1)

**作者:** Motaz Sabri `[一作]` `[通讯]` (Independent Researcher), Motaz Sabri (Independent Researcher)

**关键词:** `Machine Learning` `Classification` `Optimization` `Hyperparameter Search` `Convolutional Neural Network` `Transformer` `Graph Neural Network` `Image` `Graph` `Benchmark`

本文研究了长期被忽视的一个区别：耦合权重衰减（如 PyTorch 的 Adam 实现，在逐参数归一化之前将衰减项加入梯度）与解耦权重衰减（如 AdamW，在归一化之后施加衰减），并证明这一实现上的细微差异会显著夸大持续学习中所测得的遗忘程度。在使用 ResNet-18 的 20 任务 Split CIFAR-100 上，当 λ=10⁻⁴ 时，耦合衰减相比 AdamW 在经验回放设置下使最终准确率降低 4.2 个百分点，在 LwF 设置下（基于十个随机种子）降低 15.9 个百分点；即使针对各优化器分别调优学习率，这一差距依然存在，在类增量设置下更为明显，并且在 Adam 状态跨任务保留时仍然出现。作者识别出其核心机制：获得零梯度的参数——例如共享分类头中属于过去或未来任务的输出行——会以由学习率而非 λ 决定的速率被推向零；而在冻结的预训练视觉 Transformer（其特征无法改变）上，仅这一效应就使任务增量准确率从 95.4% 降至 17.0%，而恢复受影响的行即可恢复性能。当优化器状态跨任务保留时，遗忘会被延迟，其延迟步数可由理论推导并经实证验证（实测中位半衰期比为 1.00），而对梯度静默的骨干参数施加衰减仅在 λ 取最大值时才会造成额外的特征损失。在 CGLB 图基准上，默认的耦合衰减使未受保护的基线损失 32.2 个百分点，且主要通过那些确实接收到梯度的参数产生，因此作者建议采用解耦权重衰减、将非活跃参数的梯度置零，并将线性探测准确率与分类头准确率一并报告作为标准做法。

---

## 657. MobiWeaver: A Multi-Agent Framework for Human Mobility Generation with Action-Level Credit Assignment

**arXiv ID:** 2612.24434 | [PDF](https://arxiv.org/pdf/2612.24434v1)

**作者:** Yongyao Wang `[一作]` (Beihang University), Lijun Li `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential`

本文研究了人类移动性生成这一挑战，即需要合成能够同时刻画可迁移的移动规律与细粒度兴趣点（POI）决策过程的真实POI轨迹。作者指出，现有基于大语言模型的方法在由单一策略联合优化这两个目标时会出现梯度冲突，而标准的rollout级强化学习由于忽视了个体POI决策的异质性，会引入含噪的信用信号。针对这些问题，他们提出了MobiWeaver——一个分层多智能体框架，将轨迹生成分解为城市无关的规划器（预测粗略行程）与工具增强的搜索器（将这些行程落地为具体的POI轨迹）两个部分。他们进一步提出了工具锚定的信用策略优化方法（TACPO），该方法定位与POI相关的动作token，并通过效果感知与位置感知的优势重标定，将rollout级优势转化为动作级信用信号，从而保护有价值的搜索动作免于下游失败的惩罚，并突出那些锚定后续移动生成的早期决策。在三个留出城市上的实验表明，MobiWeaver在五项JSD指标上均取得最佳性能，在每个城市—指标组合上相对次优基线平均降低了16.59%的JSD。

---

## 658. CoFa-Plan: Compact Factorized World Models for Generative Visual Planning

**arXiv ID:** 2612.24422 | [PDF](https://arxiv.org/pdf/2612.24422v1)

**作者:** Yilun Wu `[一作]` (Shenzhen Kaihong Digital Industry Development Co., Ltd.), Hong-Yu An `[通讯]` (University of Macau)

**关键词:** `Machine Learning` `Generation` `Optimization` `Computational Efficiency` `Representation Learning` `Robotic Intelligence` `Recurrent Neural Network` `World Model` `Image` `Sequential`

本工作研究视觉目标条件规划问题，提出了 CoFa-Plan——一种紧凑的因子化世界模型与生成式规划器，它能够将物理校正以及预测的动作后果带入后续计算。在训练阶段，该系统使用物理标签来刻画构型、动力学与关系；而在部署阶段，它仅依赖 RGB 观测、目标图像和已执行的动作即可运行。其关键机制之一是校正回写（correction writeback），即在循环状态中保留经联合调整后的构型、关系和动力学偏移量；此外还采用了一种预测状态解码策略，即每个动作块都基于前一个动作块的预测到达状态，向下一个生成的路标点推进。作者推导了物理投影的加权误差分解，并在训练与推演（rollout）干预两种情形下检验了回写机制。在共享的 Reacher 路径上，从预测到达状态解码每个动作块，使选定候选方案的成功率在两种额外的规划器初始化设置下从 70% 提升至 96%。该紧凑系统在四个环境和三次独立训练运行中取得了 98.43% 的平均成功率，部署参数量约为 660 万；在 250 个长时程 Cube-double 任务上，Large 配置取得了 81.2% 的成功率，首次规划调用（预热后）的端到端延迟中位数为 53.22 毫秒。

---

## 659. QR Code Relocalization of Mobile Robots in 2D LiDAR Maps Using Depth-Based SVD Plane Normal Estimation

**arXiv ID:** 2612.24430 | [PDF](https://arxiv.org/pdf/2612.24430v1)

**作者:** M. Karnekar `[一作]` (Indian Institute of Technology Madras), G. Ramkumar `[通讯]` (Sri Ramakrishna Engineering College)

**关键词:** `Robotics` `Pose Estimation` `Depth Estimation` `Robotic Intelligence` `Autonomous Driving` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Multimodality` `Benchmark`

在大型室内设施中运行的移动机器人在断电重启、被重新放置或里程计漂移后可能丢失位姿，而在机场走廊等对称环境中，AMCL 重新收敛的速度很慢。本文研究了在预先构建的二维激光雷达地图中恢复机器人位姿的问题，方法是用 Intel RealSense D435i RGB-D 相机检测墙上的二维码。利用传感器出厂标定的深度内参，将九个二维码特征像素反投影为三维点，并采用三方向对角螺旋搜索来处理二维码边界处的深度空洞，再对所得点集做奇异值分解，通过 atan2 得到二维码平面的法向与朝向。从点集而非图像重投影推导朝向，使朝向不再依赖标记的度量尺寸，并避免了小目标上 PnP 所受到的二重平面歧义。通过一次有监督的标定流程将二维码的地图坐标系位姿登记入库，运行时据此发布机器人位姿到 /initialpose，从而重置 AMCL 的粒子滤波器，且无需改动导航栈。在机场航站楼一台经改装的 Tennant T7 洗地机上的部署测试中，在推荐的 0.3–3.0 m 距离范围内距离误差保持在 15 mm 以内，每次试验均成功收敛，在树莓派 4 上的延迟为 60–120 ms。本文还公开了一项蒙特卡洛评估，每种条件下进行 2000 次试验，提供完整的误差分布以及用于对比的单目 PnP 基线。

---

## 660. ClosurePlan: Executable and Least-Privilege Action-Space Compilation for Multi-Step Tool Planning via AND-OR Precondition Closure

**arXiv ID:** 2612.24421 | [PDF](https://arxiv.org/pdf/2612.24421v1)

**作者:** Guanqiao Chen `[一作]` (New York University), Yimo Yan `[通讯]` (American University of Sharjah)

**关键词:** `Artificial Intelligence` `Optimization` `Safty and Privacy` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text`

在工具目录规模远超其上下文窗口的基础上进行规划的基础模型智能体，需要一个预规划步骤来确定规划器可使用哪些动作，但现有方法以类似文档检索的方式按相关性对工具进行排序，这会破坏两条规划不变量：当遗漏了传递性前置条件（如认证调用）时规划会失败，且即使存在更安全的替代方案，破坏性算子仍会被暴露。作者将这一选择步骤形式化为一个动作空间编译问题——即选取一个受词元预算约束、既可执行又满足最小权限的动作集合——并通过求解一个风险感知的AND-OR前置条件闭包问题来实现，证明了该问题是强NP难的，并表明贪心闭包的结果可以任意差。他们提出的系统ClosurePlan使用惰性割的混合整数规划精确求解该问题，或通过经LP认证的打包在毫秒级给出解，仅当其证书松弛时才升级到精确求解器。在五个工具目录和七种规划器上的评估表明，ClosurePlan不会引入任何缺失前置条件的工具，将AppWorld任务完成率从0.0%提升至8.9%至29.8%，在完成率不劣的情况下以7.4%–8.2%更少的高风险暴露帕累托优于相匹配的贪心闭包方法，并将提示注入暴露率从63.2%降至29.2%。

---

## 661. An Algorithm for Fair and Pareto Optimal Public Decisions

**arXiv ID:** 2612.24407 | [PDF](https://arxiv.org/pdf/2612.24407v1)

**作者:** Ido Kahana `[一作]` `[通讯]` (Ariel University), Ido Kahana (Ariel University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文针对非负可加效用下的公共决策问题给出了一个确定性算法，回答了 Conitzer、Freeman 和 Shah 提出的一个公开问题。该算法的输出同时满足三项公平性与效率性质：至多一个议题的比例性（proportionality up to one issue）、轮次份额（round robin share）以及帕累托最优性。该方法首先为每个参与者计算一个目标值，然后对所有结果进行一次扫描，在满足所有参与者目标值的结果中找出总效用最大的第一个结果。作者使用 Lean 4 证明助手形式化地证明了该算法的正确性。

---

## 662. SSP-DINO-Net: Spatial-Spectral and Polar-Frequency Enhanced DINOv3 Network for UAV-to-Satellite Cross-View Geo-Localization

**arXiv ID:** 2612.24413 | [PDF](https://arxiv.org/pdf/2612.24413v1)

**作者:** Weidong Huang `[一作]` (Henan Polytechnic University), Cheng Wang `[通讯]` (China University of Geosciences (Beijing))

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Domain Adaptation` `Representation Learning` `Transformer` `Contrastive Learning` `Image`

本文研究了无人机-卫星跨视角地理定位这一难题，旨在实现GNSS拒止环境下的自主定位，而成像尺度、视场差异以及无人机航向变化会显著降低跨视角匹配精度。作者提出SSP-DINO-Net，该方法采用经遥感预训练的DINOv3骨干网络，并将其参数更新限制在最后两个Transformer模块内；同时引入零初始化空间-频谱适配器（ZSSA），通过局部空间交互与频率调制细化图块级表征，并利用零初始化残差缩放，在适应初期限制对预训练特征的扰动；此外还提出极坐标-频率聚合器（PFA），以径向-方位坐标组织局部特征并提取方位向傅里叶幅度响应，从而在航向变化下稳定描述子。在UAV-VisLoc和SUES-200数据集上的实验表明，SSP-DINO-Net在多种跨视角成像条件下均优于大多数具有代表性的最先进方法；进一步评估显示，即使在训练样本有限、训练预算减少的情况下，该方法仍保持较高的检索精度，体现出良好的数据效率与训练有效性。

---

## 663. PolyCoD: A Polynomial-Time Holistic Approach for Conflict Detection in Open RAN

**arXiv ID:** 2612.24384 | [PDF](https://arxiv.org/pdf/2612.24384v1)

**作者:** Samik Acharya `[一作]` (Indian Statistical Institute), Rana Pratap Sircar `[通讯]` (Ericsson Research)

**关键词:** `Networking and Internet Architecture` `Anomaly Detection` `Computational Efficiency` `Optimization` `Graph Neural Network` `Graph`

本文研究了开放无线接入网（O-RAN）架构中部署于无线接入网智能控制器内的 xApp 之间的冲突检测问题：由于各 xApp 独立进行优化，其相互对立的优化目标可能引发冲突，从而降低网络性能与稳定性。传统的基于学习和基于统计的冲突检测方法计算开销较大，难以满足 O-RAN 严格的实时性预算要求。为克服这一不足，作者提出了 PolyCoD——一种两阶段冲突检测技术，该技术利用超图和图结构对 xApp 之间、xApp 参数之间以及参数与关键性能指标（KPI）之间的关系进行建模，并通过矩阵运算在运行时检测并分类直接冲突、间接冲突和隐式冲突。作者声称 PolyCoD 是首个能够以多项式时间复杂度检测上述全部三类冲突的方法，因而适用于实时部署。作者分别在 Python 和 MATLAB 中实现了 PolyCoD，并搭建了基于 5G 工具箱的实时测试环境，同时在大规模网络规模下验证了其可扩展性。实验结果表明，与现有方法相比，PolyCoD 具有更优的冲突检测能力，同时显著降低了运行时间，证明了其在实时、动态、大规模 O-RAN 环境中的有效性。

---

## 664. Differentially Private Learning with Correlated-Noise Mechanisms and Dynamic Clipping

**arXiv ID:** 2612.24363 | [PDF](https://arxiv.org/pdf/2612.24363v1)

**作者:** Mohammed Ayalew Belay `[一作]` (Simula UiB), Eirik Rosnes `[通讯]` (Simula UiB)

**关键词:** `Machine Learning` `Safty and Privacy` `Optimization`

差分隐私模型训练会因梯度裁剪和噪声注入而导致效用下降，而两种互补的缓解手段——基于矩阵分解机制的时序相关噪声，以及在训练过程中自适应调整裁剪阈值的动态裁剪——此前大多被孤立地研究。矩阵分解机制通常假设固定的敏感度，而动态裁剪方法则一般在每一步依赖独立噪声，因此两种方法的结合尚未被探索。本文提出了动态裁剪矩阵分解（DCMF），通过观察到一旦将逐样本梯度归一化为单位敏感度，任何公开的裁剪调度都可视为对优化工作负载的一种对角变换，从而使得固定的相关噪声机制可以与时变调度相结合而不带来额外的隐私代价，由此统一了上述两类方法。DCMF可将DP-SGD、矩阵分解机制以及动态裁剪DP-SGD作为特例加以涵盖，作者给出了凸与非凸情形下的收敛性保证，并在五个基准数据集上进行了实证评估。实验表明，在高隐私水平（ε = 2）下，DCMF方法始终优于DP-SGD及相关基线，同时在较低隐私水平（ε = 12）下仍保持竞争力。

---

## 665. How Many Rounds Does a Macro-F1 Comparison Need?

**arXiv ID:** 2612.24360 | [PDF](https://arxiv.org/pdf/2612.24360v1)

**作者:** Haojun Weng `[一作]`, Hao Fu `[通讯]`

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Data-Centric Learning`

本文研究了在固定测试集上，为认证两个分类器之间严格的宏F1胜者需要多少轮标签获取，其中固定了评估顺序，并对每条应答路径上超出首个决定性前缀之后所购买的标签数量加以限制。作者提出了一种在所有路径上最小化轮数的自适应策略，并指出其安全性证明可能为每个可能的应答选择一条不同的假设性延续；若改为要求延续服从一个公共分布，则会在长路径上产生 b/min{b, a+1} 的急剧最坏情形因子，其中 b 为批量上限，a 为超额容许量。精确的二分类策略在总时间上是线性的，但当类别数可以增长时，在给定前缀处认证某个指定胜者对于无约束标签而言是多项式时间的，而对于逐行列表则是 coNP-完全的。在实验方面，在八个数据集上、零超额条件下，自适应搜索使用了 54 轮，而局部搜索为 72 轮，最优预定调度为 810 轮，三者的标签用量均为 1,081 个。在另外八个数据集上，单一延续足以在全部 192 个测试配置中达到最小值，尽管在线搜索在其中有两个配置上未能达到。

---

## 666. What Are We Measuring? Trivial Baselines and the Observability Ceiling in Video-Based Mind Wandering Detection

**arXiv ID:** 2612.24386 | [PDF](https://arxiv.org/pdf/2612.24386v1)

**作者:** Anna Bodonhelyi `[一作]` (Technical University of Munich), Enkelejda Kasneci `[通讯]` (Technical University of Munich)

**关键词:** `Human-Computer Interaction` `Classification` `Federated Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Diffusion model` `Video` `Multimodality` `Benchmark`

本文考察基于视频的走神（mind wandering）检测是否已超越平凡基线，并指出该领域的标准评价指标——经阈值调优后的少数类F1——存在一个平凡下限 F1 = 2p/(1+p)（其中 p 为少数类比例），而已发表的结果仅略微超过该下限。为检验这是否源于建模不足，作者构建了一个涵盖广泛的流水线，整合了几何面部特征、由视觉-语言模型给出的结构化行为评分、稠密视觉嵌入、上述各种融合方式、LoRA 适配、联邦训练以及基于扩散模型的数据增强。在两个作为阳性对照的投入度（engagement）数据集上，该流水线将平凡下限提高了最多28.8个点，AUROC 达到91.2，表明当底层构念可从视频中观察到时，该流水线架构能够产生有意义的信号。然而在三个走神基准数据集上，没有任何配置显著超过平凡下限，主要配置的 AUROC 介于43.7至59.9之间，且两名不知标签的人类评分者对相同视频片段的判断仅处于随机水平（AUROC 分别为54.0和50.4）。作者认为，根本性限制在于构念本身：走神由注意脱离所定义，这意味着学习者可能完全心不在焉，但在镜头前却显得专注，从而使该状态本质上无法仅凭外部行为信号加以观察。他们据此得出结论：以当前证据部署此类系统，实际上等同于将类别先验当作测量结果来报告；为此他们提出了相应的报告规范与一套测量议程，以厘清视频究竟能够恢复什么，并指出凡是从行为传感器数据推断稀有内部状态之处，都会面临同样的陷阱。

---

## 667. Spanning Capacity and the Quasipolynomial Cost of Proper Online Policy Learning

**arXiv ID:** 2612.24588 | [PDF](https://arxiv.org/pdf/2612.24588v1)

**作者:** Gaoyuan Li `[一作]` (Renmin University of China), Xinyu Wang `[通讯]` (Shenzhen International Graduate School, Tsinghua University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Reinforcement Learning` `Sequential`

本文研究了在有限策略类中以至少 1−δ 的概率学到一个价值与最优价值相差不超过 ε 的策略所需的完整回合（episode）数量，并引入了“张覆容量”（spanning capacity）C 这一概念，用于刻画在常见的确定性动力学下，一个策略类在一层之内能够到达多少个状态-动作对。对于二元动作和水平长度 H，作者证明：在策略类规模至多为 2^H 且 C ≤ H 的条件下，固定 ε ∈ (0, 1/4] 与 δ ∈ (0, 1/3] 时，极小极大回合复杂度为 H^{Θ(log H / log log H)}，且该下界在一个特别有利的情形下依然成立——此时存在某个策略的价值为 1，策略类中其余所有策略的价值均为 0，且学习者可输出任意策略。他们还确定了当策略类规模、精度和置信度变化时，极小极大复杂度的对数（在通用常数意义下）。在算法方面，他们的方法能够学习哪些轨迹片段可以在不同策略之间复用，对于具有任意有限动作集的确定性马尔可夫策略的有限策略类，实现了关于 H、C 和 1/ε 的多项对数级（quasipolynomial）回合数，并且对策略类规模和 1/δ 仅呈对数依赖。

---

## 668. World Models for Visual Fusion: Persistent Scene Estimation under Sensor Degradation

**arXiv ID:** 2612.24587 | [PDF](https://arxiv.org/pdf/2612.24587v1)

**作者:** Xilai Li `[一作]` (Hong Kong University of Science and Technology), Lei Zhu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Autonomous Driving` `Diffusion model` `World Model` `Image` `Video` `Multimodality`

本文研究了视觉融合这一难题——即从互补传感器中恢复出连贯的物理场景以实现可靠的开放世界感知——并指出直接融合原始观测的现有方法会引发动态退化与多帧黑屏，从而将瞬态传感器故障与场景结构相互纠缠。作者提出 OmniSpec-World，一种视觉融合世界模型，将配准图像与视频融合重新表述为持续性因果场景估计问题，采用一个 25.4 亿参数的三维块因果世界模型，把连续噪声桥接扩散强制（CN-BDF）与六块潜记忆相结合，将各传感器的可靠性映射为自适应噪声阶段，使模型能够跨视频与静态图像追踪场景动态，并在无未来帧的条件下预测盲期缺失的模态。在该世界状态的引导下，一种模态非对称的零相位级联流程让干净数据流经精确旁路通道，而对退化数据流则先清除局部干扰再进行全局散射与光照恢复，随后在源包络范围内进行带符号带限细节读出。作者报告称，单一统一检查点即可在干净静态图像、复合退化、长视频、传感器黑屏以及下游感知任务上同时提供高保真度、中断恢复能力与语义可用性，并且冻结的世界编码器搭配轻量读出模块可迁移至多焦点、多曝光以及医学成像场景。

---

## 669. On the Modularity of Total Termination

**arXiv ID:** 2612.24581 | [PDF](https://arxiv.org/pdf/2612.24581v1)

**作者:** Jörg Endrullis `[一作]` (Vrije Universiteit Amsterdam), Femke van Raamsdonk `[通讯]` (Vrije Universiteit Amsterdam)

**关键词:** `Logic in Computer Science`

本文讨论由 Ferreira 和 Zantema 提出的 RTA 开放问题列表中的第 86 号问题，该问题询问两个全终止项重写系统的不相交并是否仍是全终止的。作者证明，对于规则可数的系统以及仅含有限多个非常元函数符号的系统，答案是肯定的。然而，在一般情形下答案是否定的：作者构造了两个全终止的项重写系统，其中一个具有不可数多条规则，它们的不相交并并非全终止。作者称这些证明基于若干简单而富有洞察力的想法，并且是与 Claude（Anthropic）共同完成的。

---

## 670. RSSS: Real-to-Sim-to-Swarm for Scalable Vision-Only Elastic Formation Navigation

**arXiv ID:** 2612.24555 | [PDF](https://arxiv.org/pdf/2612.24555v1)

**作者:** Shiyuan Yang `[一作]` (University of Macau), Qingbiao Li `[通讯]` (University of Macau)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Autonomous Driving` `Optimization` `Data-Centric Learning` `Reinforcement Learning` `Gaussian Splatting` `Image`

本文研究了机器人编队在杂乱且动态变化的工作空间中的导航难题：编队必须保持完整，同时允许各成员在其标称位置被遮挡时自主绕行。作者指出，基于地图的流水线依赖测距传感器和频繁的重建地图，而基于学习的视觉方法则面临多机器人数据稀缺、遮挡导致的跟踪丢失以及团队规模扩展性差等问题。作者提出了RSSS——一个纯视觉的Real-to-Sim-to-Swarm（真实到仿真到集群）框架：其中可编辑的三维高斯泼溅（3D Gaussian Splatting）数字孪生体可在离线阶段随机化障碍物布局，并以一致的视觉渲染和碰撞物理支持批量多智能体训练；在线阶段，由单目领导者引导模块化的三角形跟随单元，这些单元从共享的视觉特征中推断局部可通行性和机器人间的相对位姿，而无需直接视线。采用安全MAPPO训练的单一共享策略可协调自主绕行与编队恢复，并配有一个保持方向的级联制动机制，仅通过速度调节来化解同伴间的冲突。在678次仿真闭环试验中，一个冻结策略总体取得79.4%的成功率，在留出的盲测布局上为80.0%，在未见过的三维资产上为93.8%，并可零样本泛化至9个机器人。

---

## 671. IwaPE: Symplectic Positional Encoding via the Iwasawa Decomposition

**arXiv ID:** 2612.24572 | [PDF](https://arxiv.org/pdf/2612.24572v1)

**作者:** Zhongping Ji `[一作]` `[通讯]`, Zhongping Ji

**关键词:** `Machine Learning` `Computational Efficiency` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文探讨旋转位置编码（RoPE）与加性距离衰减方法（如 ALiBi 和 FoX）能否通过原始注意力头空间上的单一变换加以统一，而无需额外维度或显式偏置矩阵。作者提出 IwaPE，一种基于辛群 Sp(2,R) 的 Iwasawa 分解的位置编码，它利用旋转来编码相对位置，利用剪切（shear）来产生与内容相关的距离惩罚；其上下文变体 IwaPE-Ctx 进一步允许模型依据中间上下文调整词元之间的有效距离。理论分析表明，在无约束线性投影下，中间的椭圆型变换会退化为旋转；而即使仅偏离纯剪切很小，也可能在长上下文处反转距离惩罚，这促使作者采用将每个二维块指定为旋转或剪切之一的设计。作者还开发了一个融合的 Triton 注意力核，在无需实例化二次偏置矩阵的情况下避免了 BF16 中的数值相消问题。在 1B FineWeb-Edu 词元上训练的 1.24 亿参数模型上，IwaPE 与 IwaPE-Ctx 在验证集困惑度和平均零样本准确率上均优于 RoPE、FoX 和 GRAPE-AP；当上下文长度从 2K 扩展到 16K 时，IwaPE-Ctx 的困惑度从 26.37 改善至 24.94，而 RoPE 则从 28.10 恶化至 36.66，采用显式偏置的 GRAPE-AP 在 24 GB GPU 上出现内存溢出。训练过程中，IwaPE 的速度接近 GRAPE-AP 的两倍，峰值内存占用减少 46.9%。

---

## 672. SPoTT: Spatio-Temporal Point Cloud Modeling for Transient Thermal Analysis in 3D/3.5D ICs with Physics-Guided Learning

**arXiv ID:** 2612.24533 | [PDF](https://arxiv.org/pdf/2612.24533v1)

**作者:** Yao Lu `[一作]` (Hong Kong University of Science and Technology), Zhiyao Xie `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Graph Neural Network` `Point Cloud` `Graph` `Time Series` `Physics Related`

精确的瞬态热分析对于现代3D/3.5D集成电路的可靠性评估与设计优化至关重要，但现有方法或依赖计算开销巨大的数值求解器，或依赖假设规则网格结构、静态映射关系的学习模型，难以适用于不规则三维几何结构与动态行为。为此，SPoTT被提出，它是一个物理引导的时空点云框架，将温度预测建模为不规则点云上的动态过程，其中热演化通过由功率输入驱动的自回归更新加以刻画。该框架采用基于图的表示来捕捉空间交互作用，并引入相邻点之间的局部温度差，以物理一致的方式对热扩散进行建模，从而通过稳定的自回归推演实现高效的多步热预测。在作者构建的数据集上的实验表明，SPoTT的芯片域平均绝对误差仅为1.16 K，同时相比商用有限元求解器实现了约400倍的加速，并且该方法能够很好地泛化到不同的3D/3.5D集成电路设计中，有望成为设计阶段热分析的有前景的替代方案。

---

## 673. A Corpus-Driven Discourse Analysis of Euthanasia Framing in Greek Public Text (2015-2026): A Digital Humanities Framework

**arXiv ID:** 2612.24525 | [PDF](https://arxiv.org/pdf/2612.24525v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society` `Text`

本文考察2015年至2026年间希腊公共话语如何对安乐死与协助死亡进行框架化建构，所使用的语料包括新闻报道、评论文章、机构材料以及开放获取的医学或生命伦理学文献。该研究将细读与数字人文工作流程相结合，既考察单个论点的具体含义，也考察语料中更为宏观的模式。分析识别出塑造希腊相关辩论的四种主导框架：尊严与痛苦缓解、自主与自我决定、滥用风险与对弱势群体的保护，以及更广泛的社会后果。研究发现，辩论中的许多内容并未停留在支持与否的简单二元对立上，而是趋向于规制、保障措施、医疗责任与制度信任等议题。本文特别关注《欧洲人权公约》及欧洲人权法院的判例，研究结果显示，欧洲法律语言进入希腊辩论时，主要作为一种关于程序与保障措施的词汇，而非作为主张绝对死亡权的直接论据。本文将安乐死定位为一个涉及道德、法律与制度的议题，并提出了一种通过框架分析与数字人文工具研究敏感生命伦理辩论的透明方法。

---

## 674. Belief Probes Can Read Outdated Photographs Too: A False-Photograph Control for Story-Level Belief Decoding in LLMs

**arXiv ID:** 2612.24521 | [PDF](https://arxiv.org/pdf/2612.24521v1)

**作者:** Kevin X. Wu `[一作]` `[通讯]`, Kevin X. Wu

**关键词:** `Computation and Language` `Explainability and Interpretability` `Classification` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文探讨的问题是：线性探针在语言模型激活中区分错误信念故事与真实信念故事的能力，是否构成该模型表征心理状态的证据。作者借鉴心理学中的"错误照片任务"作为对照：在场景发生变化之前拍摄的照片，其过时方式在结构上与错误信念相同，但并不涉及任何心智。作者在故事最后一个词元处（即提出问题之前）拟合探针以区分错误信念故事与真实信念故事，随后在不重新训练的情况下将其应用于照片故事。该探针在Llama-3.3-70B和Qwen2.5-72B上均能成功区分过时的照片与当前的照片，在Llama的第31至43层中AUROC达到或超过0.95。然而，当在第二个更长规模的信念故事集上拟合探针时，向照片故事的迁移效果大幅下降，在Llama中峰值AUROC仅为0.67，这表明该效应对于信念故事的写法十分敏感。作者据此得出结论：仅凭准确的信念解码并不能证明探针特异于心理状态表征，因此建议对信念探针在匹配的非心理对照条件下进行检验，以防出现虚假的解释。

---

## 675. Policy-Conditioned Future-Failure Monitoring for Learned Driving Policies in Vulnerable Road User Interactions

**arXiv ID:** 2612.24487 | [PDF](https://arxiv.org/pdf/2612.24487v1)

**作者:** Willams de Lima Costa `[一作]` (Federal University of Pernambuco), Veronica Teichrieb `[通讯]` (Federal University of Pernambuco)

**关键词:** `Robotics` `Autonomous Driving` `Anomaly Detection` `Safty and Privacy` `Sequential` `Tabular`

学习得到的驾驶策略在同一弱势道路使用者（VRU）场景中可能产生截然不同的结果，然而基于场景的安全性分析往往将风险视为场景本身的属性，或仅采用碰撞距离与碰撞时间（TTC）等指标加以刻画。本文针对 ScenarioNet 中的 VRU 交互场景，对以策略为条件的短时域失效监测进行了离线分析，通过策略推演生成两类主要的 30 步结果标签——失效（发生碰撞或驶出道路）与碰撞——并评估当前步上下文信息在识别这些结果时是否优于固定的替代安全规则和一种学习得到的距离/TTC 监测器。全上下文监测器相较学习得到的距离/TTC 基线，在失效识别上的精确率-召回率曲线下面积提升 0.2545，在碰撞识别上提升 0.2407；在经验证集选定的 20% 告警预算下，召回率分别提升 0.2547 和 0.2809。跨策略分析表明，参考轨迹条件化的行为克隆策略与标准行为克隆策略所产生的场景级标签存在显著差异，失效标签的变化率为 46.5%，碰撞标签的变化率为 30.5%，凸显出风险结果依赖于策略而非场景固有属性。另一项制动诊断显示，仅依靠离线监测并不能构成有效的控制响应，因为它会降低到达率与路线完成率，这支持将策略条件化的短时域监测作为基于场景仿真中评估学习驾驶策略的工具，而非一种直接的控制机制。

---

## 676. Reviving Persistent Memory in the AI Era: Characterization and Guidelines for CXL-PCM

**arXiv ID:** 2612.24477 | [PDF](https://arxiv.org/pdf/2612.24477v1)

**作者:** Yanjing Wang `[一作]`, Nong Xiao `[通讯]`

**关键词:** `Hardware Architecture` `Computational Efficiency` `Large Language Model` `Benchmark`

本文聚焦于从DDR直连架构迁移至CXL直连架构时，非易失性持久内存的性能特征、软件假设及应用定位需要重新审视这一现实需求——这一转变从根本上改变了访问路径、控制器设计以及持久化边界。作者对一款真实的CXL-PCM设备进行了深入的性能刻画，并将其与DDR-DRAM、DDR-PCM（Intel Optane）以及CXL-DRAM进行基准对比，揭示了CXL互连与PCM介质特性交互作用所导致的访问粒度、延迟构成及带宽可扩展性方面的关键差异。一个核心发现是，CXL从根本上改变了持久化屏障的开销，使得若干针对Optane持久内存定制的编程假设不再成立。评估涵盖三类代表性工作负载场景：最初为Optane设计的持久化应用、CXL导向的分层内存管理下的HPC与云计算应用，以及带KV缓存卸载的大语言模型推理。最后，作者构建了一个每有效GB成本模型，量化了CXL-PCM的成本效益边界，并识别出哪些工作负载最能从其大容量、低成本与非易失性相结合的独特优势中获益。

---

## 677. Less Is More: Modern General Agent Paradigm

**arXiv ID:** 2612.24511 | [PDF](https://arxiv.org/pdf/2612.24511v1)

**作者:** Zhai Wenjia `[一作]` `[通讯]`, Zhai Wenjia

**关键词:** `Computation and Language` `AI Code Assistant` `Safty and Privacy` `Computational Efficiency` `Agentic AI` `Large Language Model` `Text`

本文认为，现代通用智能体（agent）之所以可靠，并非源于更强的模型，而是源于更强的约束机制与更为克制的设计——具体而言，即单一的模型循环、单一路径的工具分发、默认拒绝式权限、显式的预算控制、持久化的状态，以及暂缓或删除任何尚无法保证正确之物的纪律。作者将这一论点建立在对两个真实代码仓库的回顾性研究之上：一个多用户智能体运行时（3,242 次提交、386 个拉取请求、约 17.4 万行 Python 代码）及其所依赖的模型网关（187 次提交、45 个拉取请求、约 4.8 万行 Go 代码），拉取请求活动的时间跨度为 2026-10-15 至 2026-12-15。通过挖掘提交记录、拉取请求动机、规范文档以及一份工程需求台账，作者将"最小智能体"定义为智能体循环加工具调用能力，并依据其余运行时部分必须到位的时机对其进行分层（在第一位真实用户到来之前必须具备，还是可以延后），同时追踪每一次延后的代价。他们提炼出一种以不可逆性、恢复成本与依赖关系为依据的排序方法论，并逐阶段对照实际开发时间线加以验证；将二十余个有记录的缺陷重新归纳为十二条不变量，附上症状、修复方式与可迁移的预防机制；并以诚实的"已实现／计划中／未构建"划分发布最终的能力集合。该项目的质量流程——包括编号需求台账、契约守护测试、基于变异的自我验证以及多轮独立评审——被提炼为一套可复制的方法论，并给出其可度量的成本。在整个记录中，面向模型的工作仅占变更的极少数；真正重要的变更是新增的约束与被移除的接口面，且所有论断均可追溯至具体的提交、拉取请求或文件与行级证据。

---

## 678. Prophet Secretary with One Special Item

**arXiv ID:** 2612.24472 | [PDF](https://arxiv.org/pdf/2612.24472v1)

**作者:** Shi Li `[一作]` (Nanjing University), Jia Ye `[通讯]` (Nanjing University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了先知秘书问题（prophet secretary problem），其中包含 n 个独立同分布的普通物品和一个取值已知且确定的特殊物品，所有物品以均匀随机顺序到达。作者聚焦于有界稀疏情形（bounded sparse regime），即普通物品的取值有界，且其超过特殊物品取值的概率为 O(1/n)，并给出了一个显式的单阈值策略，其竞争比达到 Γ − O(1/n)，其中 Γ ≈ 0.7222818；该分析依赖于对普通物品的伯努利表示，从而将问题归结为一个可借助计算机验证的标量不等式。在更弱的假设下，即普通物品取值的期望最大值有限且为正时，本文确定了该模型的最优渐近竞争比 Γ^opt，并通过线性规划对偶性证明双阈值策略能在所有输入上一致地达到 Γ^opt − o(1)，同时构造的困难实例表明任何在线算法都无法取得更优的表现。Γ^opt 由一个变分公式刻画，借助计算机辅助的界可得 Γ^opt ≈ 0.72263538。由于这些困难实例本身也是先知秘书问题的实例，Γ^opt 也因此构成了先知秘书问题竞争比的一个上界，改进了此前 0.7235 的界。

---

## 679. RoboTouch: Benchmarking the Robustness of Visuo-Tactile Manipulation under Tactile Observation Failures

**arXiv ID:** 2612.24575 | [PDF](https://arxiv.org/pdf/2612.24575v1)

**作者:** Lei Yang `[一作]`, Yuanpei Chen `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Vision-Language-Action Model` `Multimodality` `Benchmark`

视觉-触觉模型在富接触机器人操作任务中已取得进展，但位于物理接触界面的触觉传感器易受磨损、污染、信号延迟和通道错配的影响，而这些故障往往不会产生明显异常的信号，现有基准也未充分考察模型对此类故障的鲁棒性。为填补这一空白，本文提出 RoboTouch——一个面向视觉-触觉操作的触觉鲁棒性基准，它基于真实传感与部署中的失效机理，从四个维度定义了 14 种受控的触觉观测故障：观测可用性、信号保真度、时间完整性和上下文一致性。故障在模型的触觉输入端注入而不改变物理任务本身，作者在统一协议下对四种不同类型的代表性视觉-触觉模型进行闭环评估，覆盖八项操作任务，共 406 个模型-任务-故障条件。结果表明，触觉故障使平均成功率相对下降 8.5%–41.2%，并得出三个关键观察：不可靠的触觉可能不再有益，因为有两个模型在故障下的表现低于其无触觉基线；不同模型对各故障类型的敏感度差异显著，最具破坏性的故障因模型而异，从数据流缺失、信号饱和到过期帧不等；性能退化集中于特定任务，某一模型在提升任务上损失 43% 的成功率，而在插入任务上仅损失 2%。作者据此认为，仅在理想触觉条件下进行评估无法反映模型的真实可靠性，并公开发布了基准代码与交互式示例。

---

## 680. CEDA: Cross-Exit Disentanglement and Prototype Anchoring for Unsupervised Cross-Domain Euphemism Detection

**arXiv ID:** 2612.24561 | [PDF](https://arxiv.org/pdf/2612.24561v1)

**作者:** Mengxuan Li `[一作]` (Hubei University of Technology), Zhiwei Ye `[通讯]` (Hubei University of Technology)

**关键词:** `Computation and Language` `Classification` `Domain Adaptation` `Representation Learning` `Text`

本文研究无监督跨域委婉语检测这一难题：委婉语在不同话题与社群之间演化迅速，导致标注成本高昂，且有监督模型在域偏移条件下性能退化。作者指出其中存在两大关键困难：源域的词汇捷径与可迁移的语境—语用线索相互纠缠，因此整体式对齐既可能保留虚假相关性，也可能丢弃对委婉语具有判别力的信息；而在缺乏目标域标签的情况下，类别级对齐依赖含噪的伪标签，可能扭曲目标语义结构。为解决这些问题，作者提出CEDA框架，包含两个核心模块：跨出口共识残差解耦模块，用于将可迁移语义与领域特定的词汇信息分离，从而抑制源域词汇捷径的错误迁移；以及跨出口原型类别锚定模块，利用源域类别原型和可靠性加权的跨出口软共识对目标样本进行对齐，以降低伪标签噪声并保留类别结构。在八个领域构成的56个有向迁移任务上的实验表明，CEDA取得了69.73%的平均准确率，较最强基线高出5.08个百分点，消融实验与表征分析进一步验证了各组件的有效性。

---

## 681. GaMEnhancer: Efficient Diffusion-Based Continuous Space-Time Video Super-Resolution with Content-Adaptive Gaussian Modeling

**arXiv ID:** 2612.24557 | [PDF](https://arxiv.org/pdf/2612.24557v1)

**作者:** Shuoyan Wei `[一作]` (Institute of Information Science, Beijing Jiaotong University), Xinchao Wang `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Computational Efficiency` `Generation` `Diffusion model` `Gaussian Splatting` `Video`

扩散模型在时空视频超分辨率（STVSR）任务中展现出良好前景，但将其扩展到任意时空分辨率的代价高昂，因为更大的放大倍率需要更密集的目标采样网格，从而显著增加推理时间。为此，本文提出GaMEnhancer，一种扩散框架，它将稠密的扩散潜变量解码为时间连续的二维高斯表示，从而可以从共享潜变量中以固定的扩散推理开销（由规范网格决定）渲染出任意时空分辨率的结果。其核心机制是一种四象限高斯构造方法，它在规范的时空网格上选择方向性槽位，使表示容量能够自适应局部内容：方向偏移可实现高斯中心的自适应布置，而对数对称参数化则对协方差空间进行正则化以实现稳定建模。此外，本文设计了一个带有时间条件运动模块的专用高斯解码器，依据相对查询时间对齐相邻特征，并辅以轻量级分支用于高斯槽位激活与属性预测。在多个基准数据集上的实验表明，GaMEnhancer优于当前最先进的方法，并且相比VEnhancer实现了超过47倍的推理加速。

---

## 682. Dimension-Uniform Sharpness in Rényi Entropy Power Inequalities

**arXiv ID:** 2612.24538 | [PDF](https://arxiv.org/pdf/2612.24538v1)

**作者:** Hao Wu `[一作]` (Xi'an Jiaotong University), Yonglong Li `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Information Theory`

本文建立了 Rényi 熵功率不等式两种形式的一致维数紧性。对于 Rényi 阶数 1 < r < ∞ 的情形，作者利用适当半径的欧氏球上的均匀分布构造出渐近极值序列；而对于 0 < r < 1 的情形，则利用径向指数密度来建立输入为全维对数凹密度时的紧性。在两个 Rényi 阶数区域中，两种形式的 Rényi 熵功率不等式在任何有限维数下均不存在等号成立的情形，而相应的构造在维数趋于无穷时趋近于等号成立。

---

## 683. TMRX: An Automated Triple Modular Redundancy eXpansion Framework

**arXiv ID:** 2612.24570 | [PDF](https://arxiv.org/pdf/2612.24570v1)

**作者:** Felix Niederer `[一作]` (ETH Zürich), Luca Benini `[通讯]` (ETH Zürich)

**关键词:** `Hardware Architecture` `Optimization`

三重模块化冗余（TMR）被广泛用于加固安全关键领域的硬件以抵御单粒子效应，但将其应用于完整的片上系统时面临诸多挑战：不同模块需要在不同粒度上施加TMR，使得人工插入工作量大且易出错；而综合过程会将功能等价的冗余副本合并，除非添加约束，但这又会降低优化质量。现有的RTL级自动化工具依赖源代码指令，且仍需要综合约束，而商业综合工具内置的TMR功能仅针对寄存器，无法保护组合逻辑。为填补这一空白，作者提出了TMRX——一款开源的Yosys插件，可在网表级实现选择性的自动TMR插入，它在逻辑优化之后插入冗余，无需约束即可保留冗余副本，同时允许对未加固部分进行不受限制的优化。其分层配置机制使逻辑级TMR、模块级TMR和未加固模块能够在同一设计中共存，且无需修改源代码。作者对转换后的网表进行了形式化验证，并与未加固设计相对比，同时使用OpenROAD评估物理实现成本，并通过对综合后网表进行原语级故障注入来评估容错能力。在四个独立模块上，TMRX与当前最先进的RTL级TMRG流程在其最可靠配置下均能屏蔽100%的注入故障，且面积和频率开销相当，而寄存器级TMR有8%至23%的故障无法得到防护。在Croc RISC-V片上系统上，TMRX屏蔽了未加固设计中导致失效的90%的故障，且没有残余失效源自冗余逻辑；在这一控制主导型设计中，TMRX所需芯片面积比TMRG小5.4%，频率损失为3.8%，而TMRG的频率损失为9.8%。

---

## 684. Explicit Context-Driven Development: From Vibe Coding to Verifiable Workflows in AI-Augmented Software Engineering

**arXiv ID:** 2612.24509 | [PDF](https://arxiv.org/pdf/2612.24509v1)

**作者:** Murat Karakaya `[一作]` `[通讯]` (TED University), Murat Karakaya (TED University)

**关键词:** `Software Engineering` `AI Code Assistant` `Large Language Model` `Prompt Engineering` `Text`

非正式地使用大语言模型进行"氛围式编码"（vibe coding）虽能加速软件交付，却常常引发上下文丢失、架构漂移和可追溯性薄弱等问题。针对这些问题，作者提出了显式上下文驱动开发（Explicit Context-Driven Development，ECDD）——一种可复用、以工件为中心的方法论，将提示词与项目状态外化为受版本控制的文件。ECDD 整合了三个组成部分：提示词驱动的 AI 治理、可审计的任务与状态管理，以及一个五阶段工作流（定义、规划、细化、界定范围、实施），该工作流可生成可供评审的工件，如 project_definition.md、工作包和仅追加式日志，以及工具作用域范围的指令文件（如 copilot-instructions.md）。通过将中间决策显式化、可差异比对且可复用，ECDD 旨在减少上下文漂移，并强化 AI 增强型软件工程在规划、规格说明与实现各阶段的可审计性。

---

## 685. SynREACH: A Synthetic Dataset and Benchmark for Embodiment-Conditioned Motion-Inducing Contactability

**arXiv ID:** 2612.24500 | [PDF](https://arxiv.org/pdf/2612.24500v1)

**作者:** Chiel de Dood `[一作]` (Autonomous Robots Lab, NTNU), Kostas Alexis `[通讯]` (Autonomous Robots Lab, NTNU)

**关键词:** `Robotics` `Data Synthesis` `Robotic Intelligence` `Data-Centric Learning` `Classification` `Segmentation` `Point Cloud` `Mesh` `Benchmark`

现有的三维可供性（affordance）数据集在描述物体交互区域时，未考虑机器人形态、运动学和构型差异所带来的具身特异性。为解决这一局限，作者提出了 SynREACH——一个面向具身条件化运动诱发可接触性的合成数据集，其通过在 Isaac Sim 与 Isaac Lab 中进行大规模机器人-物体接触仿真生成。该数据集记录了 385 个物体与四种机器人具身形态（ANYmal-C、Ridgeback-Franka、Unitree H1 和 Clearpath Jackal）之间的交互，将能引发出物体运动的表面接触点与产生这些接触的机器人身体部位相关联，并包含机器人和物体的状态信息以计算所诱发的物体运动。原始接触数据经过进一步处理，提供了逐点标签，标明哪些机器人身体部位可以接触每个表面点，以及由此产生的物体平移和旋转方向。作者还提出了一个基准任务，即根据物体几何形状和机器人具身形态预测具身条件化的运动诱发接触图，并对多种网络架构与具身表示方式进行了比较；在该基准上，模型最高取得 0.650 的掩码交并比（IoU）和 0.710 的身体部位分类准确率，表明具身条件化的运动诱发可接触性能够从合成交互数据中学习获得。

---

## 686. Product-Level RPC Refinement from Sparse Local Bundle Adjustment for High-Resolution Remote Sensing Imagery

**arXiv ID:** 2612.24485 | [PDF](https://arxiv.org/pdf/2612.24485v1)

**作者:** Xavier Bou `[一作]` (AMIAD), Thibaud Ehret `[通讯]` (AMIAD)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Image`

本文研究了高分辨率光学卫星影像有理多项式系数（RPC）的精细化问题：在全影像范围内穷举提取同名点对的计算代价极高，尤其在使用现代学习式匹配器时更为突出。作者提出了一种空间稀疏的RPC精细化框架，避免了将整景产品作为稠密影像块集合进行处理。该方法首先估计一个全局的平移与尺度改正量，以改善不同产品之间的对齐并保证局部区域之间具有足够的重叠，随后在一组空间稀疏位置上独立地执行光束法平差，并对所得局部解之间的规范歧义（gauge ambiguity）进行统一协调，从而为每景产品生成单一的空间一致精细化RPC模型。实验表明，该方法能够应对初始RPC不准确以及具有挑战性的观测几何条件，同时达到与基于稠密影像块的精细化方法相当的精度，且运行时间缩短了2.5倍。

---

## 687. Algorithmic Free Complexity: A Conditional Log-Partition Framework for Coarse-Grained Computational State Spaces

**arXiv ID:** 2612.24490 | [PDF](https://arxiv.org/pdf/2612.24490v1)

**作者:** Robbert-Jan Dikken `[一作]` `[通讯]` (Peutz B.V.), Robbert-Jan Dikken (Peutz B.V.)

**关键词:** `Information Theory` `Compression` `Computational Efficiency` `Physics Related`

本文提出了算法自由复杂度（Kfree），这是一种定义在有限计算状态空间上的对数配分势，其构造方式是基于以模型相对前缀柯尔莫哥洛夫复杂度加权的正则系综。作者建立了Kfree的基本性质，包括单调性、界以及在计算温度极限下的行为。在粗粒化可逆系统允许算法正则平稳分布的假设下，该框架表明归一化瓶颈通量具有类阿伦尼乌斯分解形式，其指数项依赖于反应物盆地与过渡瓶颈之间的自由复杂度之差，并以动力学透射系数作为前置因子。该框架具有明确的条件性：它并不推导算法正则平稳测度的存在性，而是分析在此类测度存在时的推论。作者讨论了基于时间受限柯尔莫哥洛夫复杂度和基于压缩的替代量的可计算近似，并提出了一个算法热化猜想，涉及可逆粗粒化系统中近似算法正则测度的涌现问题。

---

## 688. Cumulative Incremental Maximization of Decreasing Sequences

**arXiv ID:** 2612.24552 | [PDF](https://arxiv.org/pdf/2612.24552v1)

**作者:** Julian Born `[一作]` (Technical University of Darmstadt), Linda Thelen `[通讯]` (Technical University of Darmstadt)

**关键词:** `Data Structures and Algorithms` `Optimization` `Sequential`

本文研究一类增量最大化问题：物品从一个给定集合中逐一被选取，每个被选取的物品在其被纳入的时刻以及之后的每一步都会产生随时间变化的收益。目标是找出一个单一的选取序列，使其在增量意义上保持竞争性，即对每一个时间前缀，其累积收益都接近针对该前缀定制的最优序列——这一解释等价于一个唯一不确定性在于时间区间（时域）的在线问题。作者表明，当物品价值可以任意演化时，一般而言不存在任何序列能够对每个前缀都保证达到最优收益的一个常数比例。然而，在物品价值单调递减的限制下，他们给出了一个缩放算法，其竞争比为 7，并证明该算法的竞争比至少为 4.954。他们进一步给出了一个下界，表明在所有递减实例上，没有算法能够取得优于 1.6 的竞争比。

---

## 689. HistCaliper: A Scholar-Calibrated LLM Framework for Quantitative Historical Analysis via Idea Graph Induction

**arXiv ID:** 2612.24578 | [PDF](https://arxiv.org/pdf/2612.24578v1)

**作者:** Yating Pan `[一作]` (Peking University), Jun Wang `[通讯]` (Peking University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Graph Neural Network` `Large Language Model` `Prompt Engineering` `Text` `Graph` `Benchmark`

大型语言模型（LLMs）在定量历史研究中的应用日益广泛，但现有方法存在三个关键局限：其一，它们将观念视为词汇形式，而非历史学家所研究的更广泛的抽象建构；其二，它们局限于信息抽取或历时个案研究，无法捕捉长时段的历史模式；其三，它们很少将研究发现回溯至原始文献以进行阐释。为弥补这些不足，作者提出了HistCaliper——一个由学者校准的、以LLM驱动的框架，它从历史文本中归纳出有据可循的观念图（idea graphs），并将其组织为宏观层面的表征，配以可计算的特征，以支持长时段历史发现，整个过程由一套经领域学者协商统一的研析协议加以引导。在跨越2500年的中文与拉丁文经典文献上的实验表明，在由人类专家标注的金标准基准上，HistCaliper显著优于通用及领域专用的信息抽取方法与LLM提示基线：实体F1提升6.2个点，证据F1提升10.0个点，关系F1较最强基线提升逾一倍，且在八种LLM上均取得一致增益。在大规模历史分析中，该框架为三个广为人知的命题提供了有力支持，并附有计算所得的证据与可定位的文献来源，使HistCaliper成为迈向以学者为中心、可溯源的LLM驱动大规模历史研究新范式的重要一步。

---

## 690. PHASE: History-Aware Perception for Memory-Dependent Robot Manipulation

**arXiv ID:** 2612.24579 | [PDF](https://arxiv.org/pdf/2612.24579v1)

**作者:** Zhiwei Yang `[一作]` (Fudan University), Wenchao Ding `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality` `Sequential` `Benchmark`

仅依据当前观测进行决策的视觉-语言-动作（VLA）策略无法区分在依赖记忆的操纵任务中不同阶段出现的相同视觉画面，而这些画面可能需要不同的动作。为解决这一问题，作者提出了PHASE（基于历史感知状态编码的感知机制），其灵感源自人类的一次性感知学习——一次清晰的短暂观察即可重塑人们对模糊刺激表征的方式。PHASE采用一个冻结的辅助编码器，将过去的观测一次性写入紧凑的缓存中，当前帧通过读取该历史来调制策略自身的视觉token，从而在不改动宿主架构的前提下实现增强，且仅需使用宿主自身目标进行单阶段训练，无需额外标注或辅助损失。该方法在所测试的全部五种宿主架构上均取得提升，涵盖视觉运动策略、VLA以及一种WAM：PHASE-QwenOFT在RMBench上取得77.1%的平均成功率，据报告为无标注VLA策略中的最先进水平；PHASE仅增加0.3%的可训练参数，就将X-VLA从12.8%提升至58.2%，并将OpenWAM从26.0%提升至61.6%。在真实xArm7机器人上的四项依赖记忆任务中，PHASE将X-VLA从20.0%提升至72.5%；在50个标准RoboTwin 2.0干净场景任务中，将X-VLA从68.0%提升至82.8%。此外，同一接口还支持上下文内模仿：仅给定一段纯RGB演示，VLA在未见任务上的成功率从15.3%提升至66.9%。

---

## 691. Comparing Neural Network Representations with Bayesian Prior Predictive Distributions

**arXiv ID:** 2612.24517 | [PDF](https://arxiv.org/pdf/2612.24517v1)

**作者:** Sezan Oral `[一作]` (University of Luxembourg), Heiko H. Schütt `[通讯]` (University of Luxembourg)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Convolutional Neural Network` `Image` `Benchmark`

尽管已有多种相似性度量方法被提出，如何最佳地比较神经网络的内部表征仍是一个未解决的问题。作者提出并广泛评估了一种新的度量方法——BayesCompare，它从贝叶斯视角出发，通过比较两个表征所对应的线性读出（linear readout）的先验预测分布，并利用概率分布的度量或散度来进行表征比较。作者使用在ImageNet-1k上训练的六种流行架构，在多个实验中将该方法与包括表征相似性分析（RSA）和中心核对齐（CKA）在内的多种现有方法进行了对比。在涉及同一架构五个实例的层检索任务中，所有方法在一定程度上都能检索出对应的层，但BayesCompare中的某些度量在检索效果上优于所有现有方法。对于由逐层操作引起的网络中表征之间的渐进变化，BayesCompare的保留程度与现有方法相近。在不同随机图像集及集合规模下的一致性方面，所有BayesCompare度量即使在仅有50张输入图像时也能给出高度可靠的结果，而RSA的一致性最低。在衡量表征相似性与功能相似性（以线性探针预测的相似性衡量）之间的对应关系时，BayesCompare的表现与现有方法相当，不过Jaccard距离和无偏CKA的表现明显更好。作者还分析了秩变换的影响，发现BayesCompare的各度量之间高度一致，但与现有方法存在明显差异，这表明BayesCompare捕捉到了表征相似性的一个不同侧面。

---

## 692. Evaluating MLLM Self-Awareness via Sensorimotor Agency Matching

**arXiv ID:** 2612.24503 | [PDF](https://arxiv.org/pdf/2612.24503v1)

**作者:** Shengyu Guo `[一作]` (Shanghai Jiao Tong University), Chunyi Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Benchmark`

尽管近期的多模态大语言模型（MLLMs）在感知、推理和具身交互方面展现出日益复杂的能力，但这些系统是否具备任何形式的功能性自我意识，仍在很大程度上未被探索。作者借鉴发展心理学的思路，提出了一个关于MLLM自我意识的可操作定义，称为"感觉运动能动性匹配"（Sensorimotor Agency Matching），即通过将内部意图与其外部可观察结果进行对齐，从而推断"我是谁"和"我如何行动"的能力。该定义被具体落实为一个全面的评估框架，包含覆盖受控二维环境、对抗性多智能体环境以及真实三维模拟环境的多测试平台套件，并配套一套由发现性、鲁棒性和对齐性构成的三级递进式评估协议。针对当代MLLMs的实验揭示出多模态能力与具身自我意识之间存在显著差距，暴露出当前系统的重大局限，并将具身自我意识凸显为未来多模态智能体的一项尚未解决的挑战。

---

## 693. TileStream: A Codec-Guided Omni Model for Offline and Streaming Video Understanding

**arXiv ID:** 2612.24502 | [PDF](https://arxiv.org/pdf/2612.24502v1)

**作者:** Kaichen Zhang `[一作]` (HKU), Xiaojuan Qi `[通讯]` (HKU)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Audio` `Multimodality` `Benchmark`

离线视频理解与流式交互都需要广泛的时间覆盖，但稠密的帧级分词使长视频的处理代价高昂，而现有基于编解码器的方法虽利用视频的可预测性来减少词元，却在图块选择时往往遗漏空间区域，并且需要专用的编码器以及对齐阶段来处理运动与残差接口。TileStream 是一种基于编解码器的全视觉-语言模型，可同时用于离线视频问答和流式音视频交互，它以因果的一秒窗口交错排列视觉图块、对齐的音频与文本，使单一模型即可胜任两种场景，并由其语言模型自主决定何时响应以及以何种输出速率输出。其分词器利用编解码比特开销来设定 RGB 观测的空间粒度：可预测的相邻区域被合并为较粗的图块，而编码开销较高的区域则保留更细的粒度，从而在保留每个采样帧完整空间覆盖的同时，支持复用预训练的 RGB 视觉编码器，仅需约 102 亿词元的单一后训练阶段即可让 Qwen3.5-9B 适配离线与流式两种场景。在六个基准测试上，TileStream 使用的视觉词元比稠密输入少 2.5–3.5 倍，对于 256 帧的前缀，其首词元时间从 10.50 秒降至 3.51 秒。它在 OVO-Bench 上取得 63.08、在 StreamingBench 上取得 57.51，超过基于编解码器的模型 9 分以上，在 OVO-Bench 上与其基础模型持平（+0.46），同时在 StreamingBench 上提升 9.28 分、在 Video-MME-v2 准确率上提升 4.28 分。

---

## 694. Rethinking Semantic Segmentation Strategies for Earth Observation Foundation Models

**arXiv ID:** 2612.24482 | [PDF](https://arxiv.org/pdf/2612.24482v1)

**作者:** Filip Wolf `[一作]` (University of Ljubljana), Luka Čehovin Zajc `[通讯]` (University of Ljubljana)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Image` `Benchmark`

本文对将UPerNet等大型层级解码器附加到预训练基础模型骨干网络以完成对地观测密集预测任务的常规做法提出质疑，追问"骨干网络提取的特征已经很好地适配下游分割任务"这一假设在多样化的对地观测任务中是否普遍成立。作者提出了一种轻量化的适配框架，该框架在骨干网络上增加了一个面向细节的输入编码模块，以及一个能够将这些特征与预训练基础模型表示相融合的高效分割头，从而无需依赖笨重的解码器架构。在七个光学与多光谱对地观测分割数据集以及多种骨干网络架构上开展的大量实验表明，所提方法在性能上始终优于基于UPerNet的标准微调方案，同时所需的额外参数、显存占用和计算量都显著更少。这些结果表明，面向对地观测分割的基础模型有效适配应优先考虑高效的特征上采样与面向细节的输入编码，而非日益复杂的解码器架构。

---

## 695. Knowing Where to Go: Generalizing Mobile Manipulation to Unseen Environments from a Single Video

**arXiv ID:** 2612.24470 | [PDF](https://arxiv.org/pdf/2612.24470v1)

**作者:** Albert Wilcox `[一作]` (Georgia Institute of Technology), Oier Mees `[通讯]` (ETH Zurich)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Video` `Image` `Text` `Multimodality`

当前用于移动操作的视觉-语言-动作模型（VLA）即便能在熟悉环境中可靠地完成任务，却难以泛化到未曾见过的多房间布局。作者观察到，若为这些策略提供理想化的空间引导，这种性能退化在很大程度上可以被避免，由此启发了一种分层方法：由高层策略从一段陌生环境的单次视频漫游中推断空间引导，从而使一个冻结的VLA能够在新布局中复用其导航与操作技能。该研究系统地考察了如何表示视频漫游，以便视觉-语言模型能够预测子任务以及导航目标的相对位置，结果发现，那些在分布内预测最准确的空间表示在新环境中的迁移效果很差，而显式预测环境的三维结构则带来最强的泛化能力。在十项仿真移动操作任务上的评估表明，该方法在最困难的未见布局中将两种最先进的VLA——π0.5和XR-1——的性能提升了一倍以上；以XR-1作为底层策略时，任务成功率从4.0%提升至18.5%，物体放置的完成比例从19.5%提升至49.6%，与理想空间引导相当，并且比零样本的GPT-6 Astra规划器性能提升了一倍以上。

---

## 696. Small Enough for One Core: Multilingual Streaming TTS with 4.6M Parameters

**arXiv ID:** 2612.24460 | [PDF](https://arxiv.org/pdf/2612.24460v1)

**作者:** Andrija Petrović `[一作]` (University of Belgrade), Vasilije Todorović `[通讯]` (University of Belgrade)

**关键词:** `Sound` `Generation` `Computational Efficiency` `Convolutional Neural Network` `Audio` `Text`

本文关注构建一个既支持多语种语音克隆、又足够小巧以便在单个处理器核心上运行的语音合成器所面临的挑战，指出现有系统要么需要数亿参数和 GPU，要么仅有数百万参数却只能服务单一语言。作者提出了一个参数量为 460 万的模型，能够在单个 CPU 核心上以流式方式合成八种语言的语音，其核心由三个关键机制构成：将音色与语言编码为相互独立的查找表，从而以某种语言录制的说话人可以朗读其余七种语言，而无需任何说话人录制过多种语言；注意力与卷积仅在词块及过往上下文上运算，从而实现流式合成，其与整句音频的差异在信号以下 59 dB，代价是预测自然度下降 0.19，但词错误率未增加；通过使音高与频谱包络的时间展布与录音相匹配的损失函数，减少了过度平滑现象——正是该现象使低沉嗓音显得机械，而词错误率无法察觉这一问题。在 123 小时的公开录音数据上，该模型的平均词错误率为 2.4%，比 Piper 低 0.9 个百分点，比 MMS-TTS 低 6.7 个百分点（不含阿拉伯语时为 4.4），同时在单核上达到实时速度的 16–69 倍，首个音频的计算延迟为 13–80 毫秒。一个 500 万参数的变体可克隆未见过的说话人，其词错误率低于 XTTS-v2 和 OmniVoice，但说话人相似度较低；训练期间使用两个说话人网络作为评判器，使得克隆出的音色在其他语言中与原说话人的相似度与在英语中相当。代码与模型均已开源。

---

## 697. Design2Real: Programmable Indoor Walkthrough Video Generation from Floor Plans

**arXiv ID:** 2612.24569 | [PDF](https://arxiv.org/pdf/2612.24569v1)

**作者:** Chenxi Song `[一作]` (Westlake University), Chi Zhang `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Image Translation` `Depth Estimation` `Segmentation` `Transformer` `Agentic AI` `Prompt Engineering` `Diffusion model` `Image` `Video` `Text` `Multimodality`

本文研究了以2D平面图、风格提示词以及可选的家具参考图为条件生成室内漫游视频这一难题，指出现有的布局条件生成器和参考条件生成器在视角大幅变化时会出现3D布局漂移、在多参考条件输入下会出现跨物体干扰，以及在超出有限上下文窗口后丢失历史物体外观等问题。所提出的系统Design2Real围绕一个可验证、可编辑的3D场景程序，将智能体（agent）与预训练的参考图到视频模型耦合起来。智能体驱动的3D场景编程将2D平面图转换为经确定性验证的3D盒体程序，并渲染为Depth-UV-Front（DUVF）代理视频，其中编码了深度、表面语义和正面朝向信息，从而实现精确的相机与布局控制以及局部可编辑性。区域路由式参考条件注入通过LoRA对骨干网络进行适配，使参考图token在全局范围内保持可读，同时将每个物体的文本行及其参考绑定路由到该物体在2D投影图像上对应的区域，并在区域监督下训练，从而防止跨物体干扰。一种免训练、以物体为中心的重访记忆机制通过持久化的3D ID缓存已生成的家具外观，并在重访时将其重新注入作为参考，以防止跨片段的 Appearance 漂移。在真实室内采集数据和36种平面图设计上，Design2Real相比当前最先进的布局条件生成器LIFT将相机位姿误差降低了42%至46%，并将3D布局mIoU提升了一倍（0.400对比0.199），平面图布局mIoU最高提升48%，同时显著提升了多物体参考保真度和重访一致性。

---

## 698. On-the-Fly S3D: Online Open-Vocabulary Semantic 3D Reconstruction from UAV Imagery

**arXiv ID:** 2612.24560 | [PDF](https://arxiv.org/pdf/2612.24560v1)

**作者:** Chunyu Dou `[一作]` (Wuhan University), Xin Wang `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Computational Efficiency` `Autonomous Driving` `Simultaneous Localization and Mapping` `Image`

本文研究了基于无人机影像的在线语义三维重建问题，现有方法难以在大规模场景下同时兼顾几何精度、三维语义准确性与计算效率。作者提出了 On-the-Fly S3D，一种面向无人机 RGB 图像的开放词汇语义三维重建近实时框架。该方法利用在线运动恢复结构（SfM）约束将单目深度预测对齐至全局统一尺度，从而实现增量式的截断符号距离函数（TSDF）融合以完成稠密在线重建。与此同时，由开放词汇分割模型生成的二维语义得分图被投影到重建的三维几何上，在多视角语义融合过程中引入深度一致性与局部可见性约束，以抑制由深度误差和遮挡引起的噪声。在三个大规模 STPLS3D 场景上的评估表明，与现有在线基线方法相比，该方法取得了明显更优的语义精度和更高的处理速度。

---

## 699. RH-H3 Infinite: Real-Time and Long-Horizon Audiovisual Generation with a 33B Diffusion Transformer

**arXiv ID:** 2612.24571 | [PDF](https://arxiv.org/pdf/2612.24571v1)

**作者:** Haonan Li `[一作]` (RunningHub AI Research), Zhu Zhang `[通讯]` (RunningHub AI Research)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Generation` `Computational Efficiency` `Optimization` `Knowledge Distillation` `Transformer` `Diffusion model` `Image` `Video` `Audio` `Multimodality`

本工作提出了 RH-H3 Infinite 系统，该系统能够在两台 PCIe 交换机下的八块 RTX 5090 GPU（无 NVLink）上，使用 33B 参数的 MiniMax-H3 扩散 Transformer 持续维持端到端 1:1 的音视频生成。两次长时运行各生成了 600.167 秒的立体声音频和 768×1,344 分辨率、24 帧/秒的视频，从预热后首次请求到本地发布的端到端延迟分别为 596.061 秒和 596.697 秒，实时因子分别为 0.9932 和 0.9942。该系统采用固定窗口机制，在限制单步计算量的同时反复将模型暴露于自身的预测结果，并结合四步自强制蒸馏（4-NFE）、与 NVFP4-RHT16 打包相融合的旋转技术，以及同时调度 PCIe 传输与 CUDA 内核重填充的稀疏掩码。压缩使每对 GPU 与稀疏层在语音阶段的请求字节数减少 66.81%，解码窗口之间的平均间隔从 4.275 秒降至 4.216 秒，始终低于 4.25 秒的播放预算。在十分钟的运行中，校正使协方差距离相对于新生成的潜变量降低了 16.7%，但对向前传递的七个潜帧几乎没有改变，而位置匹配的参考则在所有四组短时运行对中均降低了尾部距离。其他优化包括 Curve-AdaLN，它在单块 GPU 上进行两遍渲染时将调制参数的存储量降低了 335 倍；以及自适应的 9+3 图像与视频预算分配，在满负载下使去噪时间减半；因果版 SenseNova-Realita 模型在四块 GPU 上含解码可达 25.68 帧/秒；CinemaDirector 与实时智能体共同控制剪辑切换与响应时机。

---

## 700. The Politics of Verification in Frontier AI Governance

**arXiv ID:** 2612.24531 | [PDF](https://arxiv.org/pdf/2612.24531v1)

**作者:** Sophia Hatz `[一作]` (Uppsala University), Magnus Lundgren `[通讯]` (University of Gothenburg)

**关键词:** `Computers and Society` `Safty and Privacy` `Review/Survey Paper`

本文探讨何种技术与机制能够验证前沿人工智能开发与使用是否符合相关法规或协议，并指出近期研究主要聚焦于技术层面，而忽视了验证所涉及的更广泛的政治维度。作者提出了一个理解验证政治的框架，涵盖四个维度：监测、判断、响应与战略情境。在将该框架应用于前沿人工智能验证领域少量文献的分析中，作者发现现有方案已在这些维度上隐含了特定假设：所提出的验证技术意味着需要较高层级的访问权限以检测违规行为，从第三方审计到芯片上的监测硬件不等；在判断合规性的机构方面，列举了包括国家监管机构与独立第三方在内的多种选项，但尚未形成优先偏好；而验证背后的根本动机则将不合规行为视为一种策略性行为。作者进一步识别出若干有待深入研究的开放性政治问题，包括国家和企业将接受何种层级的访问权限、各方会信任何种权威机构、如何使不合规的后果具有可信度，以及何种验证机制能够匹配特定的合作难题。作者建议以军备控制与国际合作的相关文献作为回答这些问题的起点，同时强调需要关注不同领域之间的差异。

---

## 701. Mitigating Hallucinations in Multi-Turn Visual Question Answering via History-Vision Mixture Decoding

**arXiv ID:** 2612.24565 | [PDF](https://arxiv.org/pdf/2612.24565v1)

**作者:** Ziheng Ren `[一作]`, Qian Gao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Mixture of Experts` `Image` `Text` `Multimodality` `Benchmark`

多模态大语言模型能够围绕图像进行多轮对话，但前几轮中错误的视觉描述往往会延续并不断累积，而对话历史同时又提供了后续提问所需的共指线索和非视觉的会话记录，从而在抑制误导性视觉历史与保留相关对话上下文之间形成权衡。为在不微调骨干参数的前提下解决这一问题，作者提出了历史-视觉混合解码（History-Vision Mixture Decoding，HVMD），将多轮证据平衡建模为在冻结骨干上进行的词元级概率分布动态混合。在每个解码步骤中，HVMD构建三条并行分支——完整历史、无历史视觉和仅问题——从而将对话历史引起的预测偏移与图像带来的视觉增益解耦，随后从这些分支中提取22个分布级特征和64个随机投影的隐状态差异特征，并由一个仅含2,817个参数的轻量级门控网络将其映射为逐词元的视觉权重，以在概率空间中动态融合历史分布与视觉分布。在三款开源多模态大语言模型上，HVMD在MMHalSnowball上将幻觉翻转率相对原生解码降低了36.05至48.69个百分点，并在VisDiaHalBench上将五轮对话的总体精确匹配率提升了2.10至4.19个百分点；与残差视觉解码（RVD）相比，HVMD在存在错误视觉历史的情况下将准确率提高了8.49至17.62个百分点，同时在WPI上将记录检索准确率降低了2.19至8.76个百分点。作者还提出了Joint-128，一个共享历史的配对诊断基准，用于分析视觉纠错与会话记录保留之间的相互作用。

---

## 702. Mr Real Slim dweb Please Stand Up

**arXiv ID:** 2612.24468 | [PDF](https://arxiv.org/pdf/2612.24468v1)

**作者:** Awais Javed `[一作]` `[通讯]` (Independent Researcher), Awais Javed (Independent Researcher)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `AI Code Assistant` `Large Language Model` `Text`

本文针对中心化云平台所导致的供应商锁定、重复性成本、隐私顾虑以及对第三方基础设施依赖等问题，提出了 dweb OS——一个以本地优先为核心的点对点平台，可将个人计算机转变为自托管的云节点。该系统采用三层架构：底层为 Alpine Linux 基础系统；网络层基于 HyperDHT 与 WebRTC 构建，实现节点发现、.dweb 域名解析、直连通信以及中继回退；上层为多提供商 AI 构建引擎，同时支持通过 Ollama 进行本地推理和调用云端托管模型，并配有基于浏览器的门户，集成服务管理、Git 工作流、域名发布、代码生成与部署等功能。在单一测试环境中，本地缓存解析平均耗时 0.3 毫秒，而同机 DHT、局域网 WebRTC 与中继辅助的广域网解析平均分别耗时 1.2 秒、2.8 秒和 4.5 秒。AI 评估使用五个全栈提示词、每个模型执行五次，结果表明本地部署的 70 亿参数编码模型能够生成可运行的项目，但相对于所评估的云端模型，在延迟和成功率上存在一定折衷。资源测量显示，当所有被测服务均处于活动状态时，内存峰值占用为 280 MB，CPU 利用率为 18%。作者将 dweb OS 确立为一个可用于自主可控开发、私有托管和去中心化应用部署的可行原型，同时将更广泛的多网络评估、更强的沙箱隔离以及持久化的去中心化可用性列为未来工作的优先方向。

---

## 703. Vision-Language Instruction Tuning for Potato Blight Classification: From Label-Blind Observation to Differential Reasoning

**arXiv ID:** 2612.24496 | [PDF](https://arxiv.org/pdf/2612.24496v1)

**作者:** Haseeb Mehmood `[一作]` (University of Oulu), Kristiina Himanen `[通讯]` (University of Helsinki)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark` `Agriculture Related`

本研究考察在视觉-语言模型微调中引入生成的视觉观察内容，能否在仅以诊断结果为目标的基线之上，进一步提升马铃薯叶片图像中早疫病与晚疫病的分类效果。研究选取三个模型——Gemma 4 26-a4b、Mistral Small 3.1 24B 和 Qwen3.8-27B——在两种条件下进行微调：仅诊断结果，以及标签盲的结构化观察内容加诊断结果，两种条件使用相同的图像划分和诊断提示词。在 466 张留出图像上，去除包裹的 JSON 代码围栏后，三个模型的仅诊断准确率分别为 97.85%、96.57% 和 74.46%；加入结构化观察内容后，准确率分别下降 1.72、10.09 和 18.45 个百分点，其中 Mistral 新增的错误集中于晚疫病图像，Qwen 的新增错误则完全出现在晚疫病图像上。严格的 JSON 解析因输出格式问题使 Gemma 的对比结果发生反转，针对 Gemma 的五种条件消融实验进一步比较了自由形式描述、有依据的观察内容和差异式推理。在另一项使用第三阶段推理提示词的四模型基准测试中，Gemma 取得了最高的严格二分类准确率 92.06%，并且对 150 条选定记录中的 2,684 项断言进行自动审计，以刻画指令语料的证据质量。总体而言，在共享诊断提示词且去除代码围栏的条件下，生成的观察内容并未带来准确率提升，不过该结果仅限于单一随机种子和单一测试划分。

---

## 704. Unlocking Over 100 Million Brazilian Addresses: A Geocoding API and Web GIS for CNEFE

**arXiv ID:** 2612.24464 | [PDF](https://arxiv.org/pdf/2612.24464v1)

**作者:** André M. Perez `[一作]` (Independent Consultant), Fernando R. G. Soares `[通讯]` (Instituto Brasileiro de Geografia e Estatística)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Data-Centric Learning` `Text` `Tabular`

全国统计用途地址数据库（Cadastro Nacional de Endereços para Fins Estatísticos，CNEFE）提供了巴西全国范围的地址数据，但其以批量文件形式发布，若要实现交互式使用则需要额外的基础设施。本文提出了一个地理编码API与网络GIS系统，将针对CNEFE的文本匹配与PostgreSQL/PostGIS空间查询相结合，提供统一的GeoJSON接口，支持正向地理编码、反向地理编码和区域检索。使用圣保罗地址样本对包含1.07亿条记录的全国数据库进行顺序测试，在仅考虑成功请求的情况下，第95百分位的服务端响应时间为：反向地理编码25—31毫秒，区域检索439毫秒，正向地理编码666—673毫秒。检索正确率方面，反向地理编码和区域检索均为100%，规范形式的正向地理编码为99.26%，而对街道名称施加扰动后的正向查询为81.74%，表明在含噪声输入下准确性会有所下降。文中通过一个家庭地址查询示例展示了面向研究的地理空间探索方式，该平台被定位为可复用的访问层，便于将官方地址记录整合到研究和外部应用之中。

---

## 705. When Is Rank One Worst for Randomized Gradient Clipping?

**arXiv ID:** 2612.24559 | [PDF](https://arxiv.org/pdf/2612.24559v1)

**作者:** Ruochong Zhang `[一作]` `[通讯]` (Fudan University), Ruochong Zhang (Fudan University)

**关键词:** `Machine Learning` `Safty and Privacy` `Optimization` `Text`

本文研究了在何种情形下秩一梯度谱是随机梯度截断的最坏情形，并证明该谱在某一显式噪声范围内同时最大化所有带标签的高斯隐私检验。由于检验的曲率随平方范数估计值的变化而改变，仅凭凸序无法确定最坏谱；作者通过在倾斜伽马分布下对平均曲率加以界定来解决这一问题，建立了当 k>4 个高斯探针且噪声乘子 σ 满足 1/(12σ²)≤1−4/k 时完整的控制（majorization）序关系，并在至少三维的情形下给出了按 1/k 的一阶阶数与该序相匹配的必要界。对于高斯 Hutch++，一种残差谱界在 27 个设置中将校准后的乘子相对于先前的包络中位数降低了 6.07%，相对于具有匹配主导矩阵乘积的朴素草图降低了 0.23%。在一个固定设置下，仅改变噪声尺度即可在十二个配对训练随机种子上将 BBC News 的准确率提升 0.505 个百分点。

---

## 706. Mandatory Pairs and Minimum Query Sets for Quantiles of Nearest-Neighbor Distances

**arXiv ID:** 2612.24566 | [PDF](https://arxiv.org/pdf/2612.24566v1)

**作者:** Jiaqian Qin `[一作]` `[通讯]` (Sun Yat-sen University), Jiaqian Qin (Sun Yat-sen University)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency`

本文研究如下问题：寻找一个最小的跨距离查询批次，以确定合并近邻距离的某个分位数，或两个方向分位数中较大者；其中两个带索引点族中的每个点都对应一个有限的候选站点列表，而一次查询揭示一个跨距离。若每个充分批次都必须包含某个点对，则称该点对为强制的。作者证明，当点处于仿射一般位置且每侧至少有 d+2 个点时，存在一种秩障碍（rank obstruction）可排除强制点对。在直线上，即使站点重合，他们也给出了判定强制点对的多项式时间检验方法；但对每个固定的有理数 0 < α ≤ 1，在任意固定的至少二维的维度下，判定必要性是 NP完全的。此外，即使在直线上不存在强制点对时，区分最小批次大小为 1 与至少 1 + αN/2（N 为每侧点数）也是 NP困难的，且对于最优确定性查询深度也存在同样的间隙。这两个困难性归约均使用互异站点以及一侧的二元不确定性，涵盖近邻秩以及包含 Hausdorff 距离在内的第 7 类插值。在二元模型中，两种代价（批次大小与查询深度）在 α = 0 时相等且可在多项式时间内计算，而在合并中位数处，线性批次可与对数查询深度并存。

---

## 707. Distillation-Based CTDE for Collaborative Transportation of Unknown Objects Across Team Sizes with Local Collision Avoidance

**arXiv ID:** 2612.24553 | [PDF](https://arxiv.org/pdf/2612.24553v1)

**作者:** Francesca Bray `[一作]` (ETH Zurich), Marco Hutter `[通讯]` (ETH Zurich)

**关键词:** `Robotics` `Knowledge Distillation` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本文研究了机器人团队协同搬运未知物体的难题，重点关注对未见载荷的泛化能力、跨不同团队规模的扩展性以及局部避碰。作者提出了一种基于师生蒸馏的集中式训练—分布式执行（CTDE）方法：在仿真环境中针对搬运不同长度杆件的双机器人系统训练一个具备全系统观测的集中式教师策略，以学习协同的避障行为；随后将该冻结的教师策略蒸馏为一个权重共享的自我智能体（ego-agent）学生策略，由每台机器人独立执行，仅依赖局部机载观测（如物体参考点的运动与方位信息）。仿真实验表明该方法可扩展至10台机器人的团队，并能泛化到未知载荷，且无需预先设定各机器人安装点与物体参考点之间的偏移量；在杂乱环境中使用两台和三台四足机器人的硬件实验验证了向真实环境的迁移能力。与多智能体PPO（MAPPO）以及局限于其双机器人训练配置的完全集中式控制器相比，所提方法在所有评估的、智能体数量超过两个的仿真基线场景中均达到100%的成功率，而MAPPO在两个三智能体场景中的成功率分别为76%和35%，并在全部四智能体试验中因与附近障碍物碰撞而失败。

---

## 708. Reasoning Length, Calculation Errors and Condition Dilution on WindBench

**arXiv ID:** 2612.24519 | [PDF](https://arxiv.org/pdf/2612.24519v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

本文针对风能领域缺乏用于评估大语言模型多步数值计算的统一闭卷基准这一问题展开研究，并考察在工程问题中分配给数值条件的注意力如何随长推理轨迹而演变。作者提出了WindBench，该基准涵盖10个风能子领域共1000道题目，其中875道为多步计算题，均给定运行参数并配有独立重算的参考值，按预设相对容差并以规定单位进行评分。在对7个前沿模型和3个小型开源模型的评测中，作者发现准确率通常随给定数值条件数量的增加而下降，且5个具有扩展推理轨迹的前沿模型在作答错误时生成的输出比作答正确时更长。对248条重放的Qwen3-8B推理轨迹进行注意力分析后发现，模型对原始提示中数值的注意力呈逐步下降趋势：最后1000个词元中每个条件词元的注意力与最初1000个词元中的注意力之比的中位数仅为8.55%。此外，在对60条轨迹进行数值重复性分析时发现，轨迹中较早出现的某个数值的副本所获得的平均总注意力，是提示中原始数值所获注意力的18.4倍。作者将这一现象称为"条件稀释"（condition dilution），并在注意力分数有界的条件下推导出softmax注意力关于上下文长度的渐近反比上界，二者共同构成了一个可用于检验的、关于长程工程计算中误差传播的假设。

---

## 709. Modular Counting in Fast-Weight Memories with Frozen Gradients

**arXiv ID:** 2612.24498 | [PDF](https://arxiv.org/pdf/2612.24498v1)

**作者:** Yunhe Li `[一作]` (City University of Hong Kong), Linqi Song `[通讯]` (City University of Hong Kong)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Recurrent Neural Network` `Sequential`

本文研究了快速权重记忆在模 m 剩余类中追踪单一原型的紧密程度，以及在冻结梯度（即一个块中所有梯度均在同一输入权重处计算）条件下实现精确模计数所需的状态数量。在假设保留率为单位值且每个符号具有固定写入系数的条件下，作者证明：对于固定的输入权重，即使预测器是非线性的，连续递增计数所对应的后续状态也构成一个等差数列。对于 m ≥ 3 的双词元块，他们证明最小最坏情况追踪误差为 (1/2)sin(π/m) 乘以最小原型间距，并通过一个原型构成正多边形的二维记忆达到该界；在任意固定的相对容差 (0, 1/2) 下，可行的最大块规模以 √m 的速率增长。对于光滑凸损失和正步长下的精确计数，他们在块规模 C ≥ 2、模数 m ≥ 2 时建立了至少 C + m 个可达状态的下界，其计数器使用一个恰好取 C + m 个值的标量权重，而一般光滑损失仅在 C 为奇数的奇偶情形下节省一个状态。在实验中，冻结梯度会破坏已学到的三循环，即使写入系数相匹配也是如此；在模数为 13 时，二维构造与使用随机傅里叶特征训练的记忆在长度达 4096 个词元的测试序列上均能正确计数，但只有构造满足单步误差为最小间距八分之一的目标。

---

## 710. Hypergraph Few-Shot Learning with Vertex-Hyperedge Incidence Diagnosis and Risk-Conditioned Propagation

**arXiv ID:** 2612.24493 | [PDF](https://arxiv.org/pdf/2612.24493v1)

**作者:** Renchu Guan `[一作]` (Jilin University), Yonghao Liu `[通讯]` (Jilin University)

**关键词:** `Machine Learning` `Classification` `Meta Learning` `Representation Learning` `Graph Neural Network` `Graph`

本文研究超图小样本学习所面临的挑战：现有的超图神经网络方法通常依赖两阶段消息传递，而未在顶点—超边关联层面显式建模传播风险，因此在顶点标签稀缺的情况下难以确定各个关联应对可靠预测作出何种贡献。作者指出，由于各关联共同作用于共享的超边表示，局部不利的交互可能波及多个相连顶点，而直接抑制或剔除可疑关联又可能无意中丢弃富有信息的高阶依赖关系。对冻结模型开展的反事实分析显示，单个关联的局部效应存在显著异质性，且平均而言移除单个关联并不能降低局部预测损失。为克服上述问题，作者提出VISTA框架：该框架保持观测拓扑不变，但通过利用超边内部及跨超边的互补上下文信息，在关联层面显式建模传播风险，联合约束双向传播，并将原始传播路径与风险条件下的校正路径自适应地融合。大量实验表明，VISTA在各基准数据集上取得了最优的平均排名，并对随机与对抗性的关联重连均表现出更强的鲁棒性。

---

## 711. Film World Model: Films as Observations of Executable Worlds

**arXiv ID:** 2612.24488 | [PDF](https://arxiv.org/pdf/2612.24488v1)

**作者:** Jialong Zuo `[一作]` (Huazhong University of Science and Technology), Changxin Gao `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Graph Neural Network` `World Model` `Prompt Engineering` `Image` `Video` `Text` `Multimodality` `Graph` `Benchmark`

现有的小说到电影生成方法通过描述和参考图像来协调逐镜头的生成，但缺乏一个显式的共享世界，导致它们在不同镜头之间是重建而非继承场景状态。本文将该任务重新表述为耦合的世界执行与观测过程，其中一个持久的故事世界不断演化，而每个镜头都被推导为一次相机观测。所提出的电影世界模型（Film World Model）从输入小说构建一个动态世界图，其中包含不断演化的实体状态与关系，将其编译为全局视觉设计和场景级的执行-观测调度，随后利用三维世界模拟器沿统一时间线执行这些调度事件，渲染出决定空间几何、运动和状态结果的相机特定代理观测，同时由参考图像和文本提示提供外观与表演线索，使每个合成镜头锚定于该持久世界之中。为系统评估世界持续性，作者引入了SceneWorldBench——一个用于在连续多镜头场景中从六个维度探测世界持续性的诊断性基准。大量实验表明，该模型在从单场景到整部小说改编的时空一致性维护方面显著优于现有方法。

---

## 712. HelixLoop: Scaling Looped Transformers with Loop Transition Blocks

**arXiv ID:** 2612.24497 | [PDF](https://arxiv.org/pdf/2612.24497v1)

**作者:** Muhan Xiao `[一作]`, Shijian Li `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Recurrent Neural Network` `Large Language Model` `Text`

循环式 Transformer 通过重复应用权重共享的堆叠结构来扩展有效深度，但均匀的循环在若干次传递之后收益递减，并在共享出口处出现读取结果的突变，而已完成的块一旦被写入便保持静态。虽然在被共享的层内插入线性循环混合器（recurrent mixers）能够降低损失，却可能严重损害精确的联想召回能力。作者提出了 HelixLoop，该方法围绕一个完整保留的标准注意力核心，将非共享的前奏层（prelude）与尾声层（coda）分离开来，并在每次传递的出口处插入一个轻量的循环过渡块（Loop Transition Block）；这些更新与注意力残差（Attention Residuals）共同构成读-写双流机制，利用每次传递的增量与轨迹摘要对已完成的块进行重标定并精炼最终块，同时保持每个条目均可独立读取。通过比较固定深度训练下的局部边界核与循环边界核，作者发现存在一种核心深度与记忆能力之间的权衡：紧凑的核心从循环状态中获益更多，而较深的核心则允许采用零状态的局部更新，以更低延迟达到相当的质量。在 1.4 亿和 3.7 亿参数的预训练实验中，HelixLoop 在参数量相当的情况下优于均匀循环基线，并在四次传递、2k 长度的 Passkey 召回任务中保持 100% 的召回率；在 3.7 亿参数规模下，其 36 层局部变体的验证损失几乎与最强的 48 层 ARLoop-SW 基线持平，同时减少了 22.6% 的 FLOPs、25% 的 KV 缓存以及 14.4% 的优化解码延迟。

---

## 713. ConFD: Concept-Driven Deepfake Detection

**arXiv ID:** 2612.24462 | [PDF](https://arxiv.org/pdf/2612.24462v1)

**作者:** Yueying Gao `[一作]` (Beijing University of Posts and Telecommunications), Zhanyu Ma `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Anomaly Detection` `Image` `Video` `Benchmark`

深度伪造检测通常被建模为二分类任务，仅输出真伪预测结果而无法揭示其背后的推理依据，这在高风险应用场景中限制了模型的可解释性。尽管概念瓶颈模型（Concept Bottleneck Models, CBMs）通过引入概念层为可解释性提供了一条自然途径，但作者发现CBMs在深度伪造检测中会从根本上失效：在二分类监督下，概念瓶颈会退化为最终预测的平凡代理，逐步抑制实例级取证证据并忽视概念之间的依赖关系——作者将这种失效模式称为"概念坍缩"（Concept Collapse）。为解决这一问题，他们提出了ConFD，一个概念驱动的深度伪造检测框架，能够支持基于实例级取证证据的结构化推理。ConFD依赖于一个新构建的大规模取证概念库FF-Concept，其中包含5,271个概念，组织为507个证据组，并配套设计了面向任务的流程，融合了极性感知的概念激活与概念关系建模。作者报告称，ConFD在取得当前最优检测性能的同时，还能提供可信且可干预的解释。

---

## 714. Complete Causal Structure Identification with Background Knowledge is NP-hard in the Presence of Latent Variables

**arXiv ID:** 2612.24476 | [PDF](https://arxiv.org/pdf/2612.24476v1)

**作者:** Tian-Zuo Wang `[一作]` (Nanjing University), Zhi-Hua Zhou `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Optimization` `Graph`

本文研究了一个长期悬而未决的问题：在存在潜变量和选择变量的情形下，给定背景知识（BK）时，部分祖先图（PAG）中的所有不变标记是否都能在多项式时间内被完全识别。最大祖先图（MAG）可刻画存在潜变量时的因果结构，而PAG表示可由观测数据识别的MAG的马尔可夫等价类；BK则可通过固定额外的标记进一步消除因果不确定性。作者证明，即使BK仅指定一个箭头方向，完全识别所有不变标记也是NP困难的，这意味着除非P=NP，否则对一般BK不存在可靠且完备的多项式时间定向规则。他们提出了两条多项式时间的定向规则，与已有规则相结合，可在与局部变换相容的部分混合图这一类图（该类图包含所有PAG）上提供识别保证。具体而言，当BK仅含尾部标记且分布于任意多个顶点时，每个不变标记均可被识别；当BK仅涉及一个顶点时，该顶点处每个不变的箭头方向以及包含该顶点的边上的每个不变标记均可被恢复。然而，当BK在两个顶点处各指定一个箭头方向时，判断某个BK顶点上的圆圈是否必须为箭头方向则成为coNP困难问题。计算实验表明，新规则在构造的示例上能够恢复出额外的箭头和尾部标记，但两套规则在由法诺超图构造的PAG上仍会遗留一个难以确定的不变尾部标记。

---

## 715. QUILT: Quantum Observable Encoded Static Biases for Pruned MoE Recovery

**arXiv ID:** 2612.24643 | [PDF](https://arxiv.org/pdf/2612.24643v1)

**作者:** Jialiang Tang `[一作]` (Beijing Zhongke Liangshu Technology Co., Ltd.), Xiaoming Sun `[通讯]` (State Key Lab of Processors, Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

稀疏混合专家模型每个词元仅激活部分专家，却仍需承担整个专家池的全部内存开销；虽然静态偏置可以作为被剪枝专家的紧凑替代，但独立优化的偏置无法在专家之间共享恢复参数。QUILT 通过参数化量子电路学习静态偏置来替代每个被剪枝的专家，这些电路提供低权重的泡利期望值；一个经典编码器将每个专家的校准输出均值映射为系数，用以将这些期望值组合成专家特定的读出结果，而具有相似均值方向的专家则共享一个从其读出结果映射回模型隐空间的投影。在 GLM-4.7-Flash 上，每层保留 64 个专家中的 24 个或 32 个时，六项任务的平均准确率分别为 58.36% 和 62.87%，相比直接使用偏置分别提升 0.89% 和 1.33%，并分别超过 STEP、REAP 和 MAN 恢复协议中最优结果的 2.93% 和 1.52%。在 Moonlight-16B-A3B-Instruct 上，在相应的剪枝比例下，QUILT 比所评估的最强原生剪枝基线高出 6.45 和 3.56 个百分点。对于每层保留 24 个专家的 GLM，打包后的专家权重使 A100 80GB GPU 的峰值内存占用相比未剪枝模型降低了 50.7%，而在 16 个并发请求、输入 512 词元、自回归生成 128 词元的条件下，端到端吞吐量提升了 46.5%。

---

## 716. CertMem: Towards Reliable Long-Term Memory for LLM Agents via Certain Answers

**arXiv ID:** 2612.24625 | [PDF](https://arxiv.org/pdf/2612.24625v1)

**作者:** Enhao Huang `[一作]` (Zhejiang University), Kui Ren `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

长期记忆是与用户及其他智能体进行长期交互的大语言模型智能体的关键组成部分，然而现有的智能体记忆系统均建立在如下假设之上：记忆事实之间的每一次冲突都存在唯一正确的解决方式——无论是选取其中一个版本、覆盖较早的条目，还是在读取时消解冲突。作者表明，当证据只能对版本形成部分排序时（例如迟于其他事实记录的条目、未经核实的报告、无时间标注的陈述），或当某一事实依赖于另一个此后已发生变化的事实时，这一假设便不再成立，从而导致记忆系统返回自信却缺乏依据的答案。为解决这一问题，作者提出了 CertMem——一个植根于数据库理论中"不一致数据库上的确定性答案（certain answers）"概念的记忆系统：CertMem 将大语言模型抽取的事实以受键约束、依赖规则和删除操作支配的版本形式存储，依据来源与有效时间导出一个偏序优先级对其进行排序，并且仅当某个取值在记忆的所有优先修复（preferred repair）中均成立时才返回该值，否则报告答案未定并解释原因。作者证明，在该记忆上的确定性答案是可靠的（可靠的）、与事实写入顺序无关的，并且对于有根路径查询可在多项式时间内计算。在三个基准测试、两种智能体框架和三种大语言模型骨干上进行的实验表明，CertMem 在依赖关系变化、删除操作以及部分有序证据等情形下显著减少了错误答案，在标准冲突场景中与最强基线相当，并且每个问题所读取的 token 数量相比全上下文读取方式减少了数倍。

---

## 717. Let It Beat with EchoCVDiff: Cross-View Generation of Full-Cycle Echocardiographic Videos from an Arbitrary Frame

**arXiv ID:** 2612.24597 | [PDF](https://arxiv.org/pdf/2612.24597v1)

**作者:** Ruoyu Wang `[一作]`, Linchao Zhang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Data Synthesis` `Diffusion model` `Image` `Video` `Biomedical Data` `Ultrasound`

超声心动图捕捉的是复杂的非线性心脏运动，而从互补视角获取并配准图像则代价高昂且难度很大。仅凭单帧图像生成另一视角下生理上合理的视频，需要同时推断目标解剖结构及其在整个心动周期中的运动。现有的跨视角生成方法通常依赖于源视角的完整视频，而从单帧合成心动周期的方法一般只在同一视角内运作。作者提出了EchoCVDiff，该框架统一了跨视角结构推断与全周期视频合成，并声称它是首个能够从在任意时相采集的单帧心尖四腔心（A4C）图像生成完整心动周期心尖两腔心（A2C）视角视频的框架。EchoCVDiff利用输入帧的估计时相来推断目标视角下的舒张末期左心室轮廓，并在整个心动周期上采样出连续的轮廓序列；这些逐帧轮廓与源图像特征共同引导视频扩散过程，从而在合成过程中对心室几何形态与运动提供显式控制。在EchoXFlow和CAMUS数据集上的实验表明，EchoCVDiff在视频质量上优于领先的基线方法，并生成与参考轮廓高度吻合的左心室轮廓。源代码与预训练模型将在论文被接收后公开发布。

---

## 718. PNFSurf: Gaussian Surface Reconstruction Guided by Projective Normal Fields

**arXiv ID:** 2612.24706 | [PDF](https://arxiv.org/pdf/2612.24706v1)

**作者:** Jianan Zou `[一作]` (South China University of Technology), Ying He `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Representation Learning` `Graph Neural Network` `Neural Radiance Field` `Gaussian Splatting` `Image` `Point Cloud` `Graph` `Benchmark`

从三维高斯表示中恢复连贯表面是一项难题，弱纹理、遮挡以及相机覆盖不均都会导致局部几何存在歧义。PNFSurf 针对这一问题提出了一种用于多视角表面重建的投影法向量场框架：其中，由可见性与外观共同引导的图结构在相互兼容的高斯之间聚合法向轴信息，而高斯感知的锚点则将协方差导出的轴与邻域几何相结合。一个渲染项将 alpha 合成的场张量与由当前渲染深度导出的法向投影器对齐，从而把图像空间的几何一致性纳入场推断；在几何与渲染证据固定且锚定权重为正的情况下，场目标函数是强凸的，并存在唯一的全局最小值点。该方法在场推断与高斯优化之间交替进行，利用推断出的场来引导高斯的朝向与位置，同时施加深度—法向一致性与跨视角一致性约束。在物体级基准（DTU、NeRF-Synthetic）、室内基准（Replica、ScanNet++、MuSHRoom）以及室内外混合基准（Tanks and Temples、Mip-NeRF 360）上的实验表明，与 PGSR 和 AmbiSuR 的集成在各自骨干网络的基础上提升了表面重建质量，同时渲染质量评估也表现出有竞争力的性能，说明法向量场引导在不同的高斯重建流水线中均具有优势。

---

## 719. Query Complexity and Noise Sensitivity Share a Threshold in the Binary Perceptron

**arXiv ID:** 2612.24697 | [PDF](https://arxiv.org/pdf/2612.24697v1)

**作者:** Dong Zhang `[一作]` (Tianjin University), Hao Sun `[通讯]` (Tianjin University)

**关键词:** `Computational Complexity` `Computational Efficiency` `Optimization`

本文证明高斯二值感知机的两个任务具有相同的负载阈值：其一是利用次二次的自适应精确线性测量来寻找一个解，其二是在噪声消失的条件下挑选一个仍可预测的解——其中预测器须在给定矩阵的含噪副本时恢复出所选符号中除一个小固定比例之外的全部符号。两个任务均要求以高概率成功；即便允许无限计算量，这一共同阈值也等于正则容量，约为 0.7624，该值由作者的姊妹论文给出。当负载 M/N 为低于该阈值的固定正数时，最优代价为 M log* N + O(N) 次标量测量，或 2 log* N + O(1) 次矩阵-向量乘积，其中 log* 为迭代对数；此外，单个多项式时间求解器即可同时达到这两个界，在保持固定正裕度的同时对消失噪声仍具可预测性，且对每个固定的正误差容限均成立。在正则容量与存储容量之间，寻找一个解所需的查询次数为读取整个矩阵所需查询次数的一个常数比例。就预测而言，在噪声水平 1/N 处出现相变：记 δ 为一减去逐元素相关系数，则当 Nδ → 0 时，求解与预测的最优联合概率趋于 1；当 Nδ 趋于某正常数时，该概率保持在与 0 和 1 均有正距离的范围内；当 Nδ → ∞ 时，该概率以 exp[−Θ(Nδ)] 的速率衰减。即使预测器在看到含噪副本之前可以进行 βMN 次自适应精确线性测量，只要 β > 0 足够小且固定，这一相变依然存在。

---

## 720. ITL-RSTDP: A Hardware-Efficient Reward-Modulated STDP Learning Engine with Intrinsic-Timing and Logarithmic Approximation

**arXiv ID:** 2612.24685 | [PDF](https://arxiv.org/pdf/2612.24685v1)

**作者:** Haihang Xia `[一作]` (University of Sheffield), Tiantai Deng `[通讯]` (University of Sheffield)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Robotic Intelligence` `Spiking Neural Network` `Reinforcement Learning`

脉冲神经网络具有事件驱动的运行方式和低功耗特性，适用于通信系统与机器人等应用场景，而脉冲时序依赖可塑性（STDP）为这类网络提供了事件驱动的在线学习能力。奖励调制STDP（R-STDP）在传统STDP的基础上引入奖励信号，从而实现面向任务的学习，但大规模脉冲神经网络需要大量的R-STDP模块，带来可观的硬件开销。为解决这一问题，本文提出了ITL-RSTDP方法，利用内在脉冲时序和近似（对数）运算来降低计算复杂度与硬件成本。本文还开发了一种将漏积分发放（LIF）神经元与ITL-RSTDP相结合的学习引擎，并在FPGA上加以实现。与当前最先进的设计相比，所提出的ITL-RSTDP FPGA实现使查找表（LUT）资源占用降低了9.48%，吞吐量提升了44.88%，单次运算能耗降低了81.82%。

---

## 721. Breaking the Orchestration Monoculture: Training Generalizable LLM Agents via Multi-Orchestration RL

**arXiv ID:** 2612.24687 | [PDF](https://arxiv.org/pdf/2612.24687v1)

**作者:** Zijing Zhang `[一作]` (Peking University), Yuqing Yang `[通讯]` (Microsoft Research Asia)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Meta Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Chain-of-Thought` `Text` `Benchmark`

在基于大语言模型的智能体工具使用任务中，强化学习通常在单一固定的编排方式（如ReAct）下进行，作者认为这种做法造成了"编排单一化"（orchestration monoculture），使智能体无法从多样化的推理策略中联合学习，并限制了跨任务泛化能力，因为不同编排方式在问题分解与工具使用上编码了不同的归纳偏置，且各自具有互补的任务类型优势。为解决这一问题，本文提出了多编排强化学习（MORL），该方法使用独立的按编排分组的GRPO组，在结构多样的固定编排池上联合训练一个共享策略。作者进一步观察到，随着策略能力的增长，某种编排的训练价值会发生漂移——早期占优的编排可能限制长期性能上限甚至发生崩溃，而复杂编排只有在策略具备利用其能力的能力之后才变得有用——因此提出了D-MORL，它采用折扣型UCB（Discounted-UCB）动态选择编排，将rollout预算重新分配给当前有价值的编排，同时通过探索使暂时性能退化或初始处于劣势的编排保持可恢复性。在七个搜索问答基准上，MORL平均比rollout预算匹配的单编排基线高出5.3个EM点，在分布外的多跳数据集上提升尤为显著（Bamboogle上+7.8，MuSiQue上+5.7），并在ALFWorld和WebShop上也取得了一致改进，证明了其跨模型规模与跨领域的任务泛化能力和稳健的编排自适应能力。

---

## 722. SEA: Stateful Execution Environment for Conversational Big Data Analytics

**arXiv ID:** 2612.24641 | [PDF](https://arxiv.org/pdf/2612.24641v1)

**作者:** Rohit Kumar `[一作]` (MiQ Digital), Ajay Anil Kumar `[通讯]` (MiQ Digital)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `AI Code Assistant` `Large Language Model` `Agentic AI` `Tabular` `Graph` `Benchmark`

用于数据分析的大语言模型智能体通常将每个用户请求视为独立事件，导致效率低下且多轮交互碎片化。本文认为，有效的智能体应当在能够编码领域内在结构的环境中运行，具体而言即会话式大数据分析中可预测的工作流程——从数据发现到数据子集划分、分析再到结果呈现。作者提出了有状态执行环境（Stateful Execution Environment，SEA），该框架将此工作流程建模为有向无环图，将高延迟的数据子集划分与低延迟的洞察生成相分离，并采用双重表示的状态模型，使基于大语言模型的规划器能够基于轻量级符号摘要进行推理，而实际执行则在完整的计算产物上进行。这一设计将智能体的角色从复杂的开放式规划重新定义为策略性地选择在何处恢复结构化流程，以最大化状态复用。在新提出的会话式分析基准GloboMart上的评估表明，SEA的规划器准确率超过95%，端到端正确率达84%，后续查询的延迟降低了36%，这支持了一个普遍原则：以工作流程先验来构建环境能够提升大语言模型智能体的效率、可靠性与透明性。

---

## 723. SCProtoNet: Spatial and Channel Reconstruction Prototype Network for Real Time instance Segmentation

**arXiv ID:** 2612.24633 | [PDF](https://arxiv.org/pdf/2612.24633v1)

**作者:** Zhou Fang `[一作]` (Beijing University of Posts and Telecommunications), Zhenqi Tang `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Transformer` `Image`

本文聚焦于实例分割中高质量分割与实时性能之间的平衡难题，指出基于Transformer的方法虽能获得较强的精度，但计算开销过大而难以满足实时需求，而轻量化方案往往在复杂场景下牺牲精度。作者提出SCProtoNet，引入空间与通道重建原型生成模块，通过融合空间注意力和通道注意力机制动态优化特征表示，以提升边界精度；同时设计简化双向特征融合模块，自适应地平衡语义信息与空间细节，在极小计算开销下增强多尺度表示能力。该框架采用具有移位窗口注意力的Swin Transformer Tiny作为骨干网络，能够高效提取层次化特征，避免了标准Transformer的二次复杂度。在COCO上的实验显示，该方法在35.2 FPS下取得32.3 Mask AP，作者称其精度较现有实时方法提升2.5%，同时保持更高的推理速度。在Cityscapes、LVIS和ADE20K上的进一步评估验证了该方法在多样领域中的强泛化能力，使其成为实时实例分割中兼顾效率与精度的一种新范式。

---

## 724. Transformers Are Wave Transformers: A Hypothesis and Experimental Evidence

**arXiv ID:** 2612.24689 | [PDF](https://arxiv.org/pdf/2612.24689v1)

**作者:** Zhenyu Feng `[一作]` `[通讯]`, Zhenyu Feng

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文假设Transformer通过在各词元位置之间对振荡进行调制、混合和选择性传递而充当"波形变换器"（wave transformer），并使用未经低比特量化的Qwen3-0.6B-Base模型检验了三项预测。第一，作者发现词元角色可以预测注意力分数中与任务相关成分的振幅和相位：在不规则间隔的查找表上，一个由32个冻结系数构成、以词元角色为索引的正弦函数能够恢复移除某一对旋转坐标对所导致的平均配对间隔损失的98.2%，而以位置对4取模为索引的模板仅能恢复41.7%。第二，在单词元分隔符移位上校准的相位规律可以预测更大移位的效果：在四种周期性排布的输入来源上，相对于"预测无变化"的基线，该规律使第2层前馈模块的平方误差降低了68.34%至86.92%；双音扰动在三种测试条件中的两种下产生了预测的和频与差频成分。第三，当注意力权重被冻结时，第9层的某个注意力头保留了对低频的偏好，且减去隔离出的value贡献后，最终logits在低频处的变化更大；在匹配干预幅度后，头间偏好比从1.713降至1.007。这些发现支持了在一个模型中针对特定计算的波形变换器假设，跨模型复现工作正在进行中，而不同的事实是否占据可独立读取的频带这一问题仍有待解答。

---

## 725. A Blockchain-Based Confidentiality-Preserving Electronic Voting System, with Negligible-Knowledge Verification

**arXiv ID:** 2612.24681 | [PDF](https://arxiv.org/pdf/2612.24681v1)

**作者:** Brian Yim Tam `[一作]` (University of Manchester), Richard Banach `[通讯]` (University of Manchester)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

本文研究了电子投票所面临的安全挑战——具体包括选票隐私、抗胁迫能力以及信任中心化问题——并指出现有的基于区块链的方案通常以牺牲隐私来换取透明性，或受限于可扩展性不足。作者提出了一种将Paillier同态加密系统（用于隐私保护的计票）与智能合约（以消除中心化权威机构）相结合的系统，并引入一种可忽略知识（negligible-knowledge）验证技术，使任何人都能普遍验证选举结果而无需泄露个人选票内容。投票者通过电子身份凭证进行身份认证，并可提交多次投票以抵御胁迫，最终仅最后一次投票被计入统计。作者在以太坊区块链上实现了可运行的原型系统并进行了评估：选票加密每票耗时35毫秒，同态计票的开销随票数线性增长，处理10万张选票耗时不足一秒。作者报告称，该系统满足了电子投票的核心需求，包括投票者身份认证、选票隐私、个体可验证性与普遍可验证性，以及无需信任的运行机制；相较于现有的区块链投票系统，该系统在同时保持隐私性与可验证性的同时，还为大规模选举提供了切实可行的性能表现。

---

## 726. Learning Motion Priors for Robust Human-Like Path-Conditioned Humanoid Whole-Body Control

**arXiv ID:** 2612.24638 | [PDF](https://arxiv.org/pdf/2612.24638v1)

**作者:** Hang Zhou `[一作]` (Zhejiang University), Chuang Wang `[通讯]` (AGIBOT)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Representation Learning` `Optimization` `World Model` `Auto Encoder` `Sequential` `Time Series`

本文研究了类人路径条件化人形机器人运动控制这一难题：局部路径指令无法充分规定全身协调，而闭环策略自适应可能损害从人类演示中习得的运动先验。作者提出一个三阶段框架：首先，通过带有辅助重建目标的状态条件化运动编码器，学习一种面向控制的表征，以保留全身运动信息；其次，利用跨条件潜空间蒸馏将该表征迁移至路径编码器；第三，在智能体自身访问的状态上，以可微世界模型的梯度联合优化路径编码器与动作解码器，同时在离线与在线状态分布上进行师生对齐，以保持已习得的运动先验。此外，作者引入由执行残差导出的有界路径增广，以提升对指令扰动的鲁棒性。在100条配对仿真轨迹上，与仅采用离线蒸馏相比，闭环优化使平面速度和全身位置误差分别降低约49%和58%。所得策略支持多方向运动和连续步态切换，无需在线运动生成器或显式全身参考，并已部署于29自由度A3人形机器人上，以50赫兹运行，机载平均推理时间为2.286毫秒。

---

## 727. EvoDRL: Evolve, Distill, and Reinforce -- From Self-Evolving LLM Portfolios to Compact Students under Sparse Feedback

**arXiv ID:** 2612.24603 | [PDF](https://arxiv.org/pdf/2612.24603v1)

**作者:** Junyi Bian `[一作]` (HiThink Research), Jitao Sang `[通讯]` (Beijing Jiaotong University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Knowledge Distillation` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Compression` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Benchmark`

本文关注双重挑战：一方面在真实用户反馈稀缺（约1,000条标注样本）的条件下将大语言模型适配到推荐等上下文决策任务，另一方面前沿大模型的推理服务成本高昂。为此，作者提出了一个名为EvoDRL（Evolve-Distill-Reinforce，进化—蒸馏—强化）的三阶段框架，通过在所有阶段复用同一份稀疏反馈，将黑盒大模型的能力压缩进一个仅0.8B参数的紧凑学生模型。在Evolve（进化）阶段，稀疏反馈驱动黑盒大模型（deepseek-v4.1-flash）生成一个去重后的22个策略教师组合，用于标注9,500条无标签上下文；在Distill（蒸馏）阶段，Qwen3.5-0.8B学生模型在按教师划分的硬伪标签流上训练，而非使用经小规模开发集校准的软目标，且保留的金标签与SFT阶段隔离；在Reinforce（强化）阶段，在无标签上下文上施加小样本强化学习，以面向平滑多教师投票的前向KL作为锚定，并可选地与无标签自集成预测相融合。在11个领域的推荐基准（public6400，作者披露其为已暴露的开发集）上进行3个随机种子的评估，单一模型的Qwen3.5-0.8B的宏平均Hit@1从21.1%（基座）和32.8%（金标签SFT）提升至单教师知识蒸馏下的38.47%、22教师知识蒸馏下的43.79%–44.63%，以及第三阶段强化学习后的45.58%–45.79%，从而以少34倍的参数规模超越了零样本的27B基座模型（39.64%）。相对于各模型自身第二阶段的起点，第三阶段强化学习通过18步精确策略梯度贡献了+0.95个百分点，通过投票与自集成的GRPO贡献了+1.99个百分点；同时若干消融实验表明，朴素的SFT到RL迁移（-2.46个百分点）、无锚定的GRPO（-0.27个百分点）、金标签交叉熵（-0.16个百分点）以及显式路由（-1.55个百分点）均无法提升性能，凸显了该框架特定设计选择的必要性。

---

## 728. WeaveVLA: Should Long-Horizon Robot Policies Keep Their Weights Fixed?

**arXiv ID:** 2612.24678 | [PDF](https://arxiv.org/pdf/2612.24678v1)

**作者:** Guodong Du `[一作]` (Hong Kong Polytechnic University), Wanyu Lin `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality`

本文研究了将模型权重自适应到当前上下文是否比使用共享静态适配器更能提升长时程机器人操作性能，其动机源于这样的观察：即使技能指令保持不变，家务任务中的几何与接触条件仍会发生变化。所提出的方法 WeaveVLA 在视觉-语言 Transformer 之前融合技能指令、相机图像与机器人状态，随后利用两个超网络基于这一共享上下文为冻结主干网络的视觉-语言模块和动作模块生成 LoRA 参数；超网络通过动作监督进行训练，其参数在每个动作查询时刷新一次，并在该动作块的所有采样步骤中复用。作者在相同的动作查询调度下，将共享静态适配器、技能条目生成以及基于实时观测的逐查询生成进行了对比。在 50 项由规划器引导的 BEHAVIOR-1K 活动上，WeaveVLA 在全部三种受测 VLA 主干网络上均取得了最高的完整任务成功率与部分目标完成度。具体而言，采用 QwenPI_v3 主干网络时，其完整任务成功率达到 34.5%，比自适应版 NestedVLA 高出 3.1 个百分点，比共享 LoRA 高出 4.7 个百分点；同时其部分目标完成得分为 100 分中的 56.8 分，较该主干网络上最强的基线提升了 3.0 分。

---

## 729. IntervalSup-PB: Reliability-Aware Learning from Coarse Temporal Annotations for Online Colonoscopy Inspection Assessment

**arXiv ID:** 2612.24677 | [PDF](https://arxiv.org/pdf/2612.24677v1)

**作者:** Chi Kit Ng `[一作]` (The Chinese University of Hong Kong), Hongliang Ren `[通讯]` (The Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Anomaly Detection` `Data-Centric Learning` `Recurrent Neural Network` `Mixture of Experts` `Video` `Biomedical Data` `Sequential`

本文关注从结肠镜视频中估计检查机会（inspection opportunity）这一难题，其动机在于仅凭退镜时间无法区分有效的黏膜检查与视觉质量下降或操作中断。该任务涉及三个相互关联的难点：时间监督的不确定性、视觉与时间证据的异质性，以及局部预测误差在操作层面测量中的累积。作者提出 IntervalSup-PB，一个融合可靠性感知区间学习、上下文自适应多专家预测和原型引导有界解码的因果框架。在96例临床结肠镜操作上（并借助100例 InfoColon 操作提供辅助监督）进行评估时，该框架在四种时间架构上均取得了一致的平均性能提升，涵盖时间分割、编辑和理由排序评分；在24例与训练集患者不重叠的测试操作上，其分段 F1@50 达到61.13%，理由平均精度均值达到62.3%。完整框架给出的检查有效时间平均绝对误差的点估计低于 IntervalSup-GRU（10.34秒对13.01秒），并且在匹配的校准协议下，融合预测在描述性比较中保持了更低的近端点负对数似然。在相同的融合输入下，有界解码恢复了134个短事件中的78个，而参考解码器为74个，同时将每个前缀处相对于参考轨迹的累积偏差限制在1.8秒以内，不过作者指出增量式解码器带来的收益在统计上仍不确定。软件回放支持以5 Hz 频率进行因果评估，这些发现共同凸显了标注感知学习与显式累积时间约束在时间维度临床测量中的重要性。

---

## 730. Agentic visual retrieval-augmented generation for evidence-grounded land-use characterization

**arXiv ID:** 2612.24630 | [PDF](https://arxiv.org/pdf/2612.24630v1)

**作者:** Evania Cheng `[一作]` (Lawrence Berkeley National Laboratory), Daniela Ushizima `[通讯]` (Lawrence Berkeley National Laboratory)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Vision Language Model` `Image` `Multimodality`

视觉-语言模型正日益被用于解读卫星与遥感影像，服务于土地利用分类、基础设施识别与环境监测等任务，但它们仍容易产生看似合理却缺乏依据的表述——这一问题在地理空间分析中后果尤为严重，因为幻觉现象会影响环境监测、城市规划、灾害响应与资源管理。现有的视觉检索增强生成方法通过检索相关参考影像来改善事实依据，但通常只执行一次检索，且无法验证所检索到的证据是否真正支持生成的结论。为解决这一问题，作者提出了智能体式视觉检索增强生成（Agentic Visual RAG）框架：该框架检索相似的参考影像，将视觉语言模型的地理空间解读以这些近邻影像的类别标签作为条件，随后在"验证—修正"的迭代循环中，针对查询影像与已检索证据核验剩余结论，识别依据不足或相互矛盾的表述，并在不确定性仍然存在时收集更多证据，这一过程模拟了地理空间分析人员比对参考影像并修正结论的工作方式。作者在UC Merced土地利用数据集上对该框架进行了评估，使用了四种视觉语言骨干模型（LLaVA-v1.6-Mistral-7B、Qwen3-VL-2B、Qwen3-VL-8B与Qwen3-VL-8B-Thinking），并与直接推理的视觉语言模型以及不含影像检索的智能体式消融版本进行了对比，评估指标包括任务准确率、幻觉比例与检索有效性。该工作贡献了一个面向地理空间特征描述及更广泛科学影像分析的可靠、透明且有证据支撑的人工智能系统框架。

---

## 731. SCILINEAGE, a Structural Framework for Survey Timing Audit, White Space Prediction, and Living Domain Genealogies

**arXiv ID:** 2612.24627 | [PDF](https://arxiv.org/pdf/2612.24627v1)

**作者:** Haoyang Su `[一作]` `[通讯]`, Haoyang Su

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Text` `Graph` `Review/Survey Paper` `Benchmark`

本文关注人工智能综述研究中因领域发展迅速而产生的两个上游问题：判断何时何地有必要撰写新的综述，以及在不抹除历史的前提下追踪一个领域的演化过程。作者认为，现有的自动化工具仅在单次静态综述的范围内运作，预先假定一个固定主题，并在每次运行时从零重建扁平化大纲，因而既会在早期引用滞后阶段遗漏新兴方向，又会在多次更新之间丧失分类体系的连续性。为解决这两个问题，作者提出了 SCILINEAGE——一个运行于单篇综述之上的结构化框架。在宏观层面，该框架无需预定义类别，即可从开放的学术结构中发现并命名新兴领域，综合运用了文献耦合、研究者迁移、综述覆盖度以及公共生态活跃度等信号。在微观层面，它通过从完整稿件中抽取认知三元组、借助带门控的局部拆分细化叶节点、并通过回溯提升将共享原理在各分支间建立关联，从而维护一份动态演化的领域谱系，其同步的综述视图以增量方式编译并经过逐字校验。作者报告称，在历史回溯实验、当代数据流以及近期基准测试中，SCILINEAGE 能够在综述浪潮出现前数月检测到新兴领域，同时保持分类体系的稳定性与可验证的归属关系，而静态式或全量重生成的流程在这些方面则无法做到。

---

## 732. 27 Years of Robofest: Design Principles and an AI-Era Framework for Pre-College Autonomous Robotics Competitions

**arXiv ID:** 2612.24621 | [PDF](https://arxiv.org/pdf/2612.24621v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Robotic Intelligence` `Tabular` `Review/Survey Paper`

本文考察了Robofest国际中学生自主机器人竞赛27年（1999—2026年）的项目层面参与与评估数据。该竞赛的设计围绕机器人完全自主、学生自我效能与自我实现、硬件与软件中立性、比赛当日揭晓的未知任务，以及互补的限制性与开放性赛道等要素展开。作者分析了参与情况、机器人平台、编程环境以及历年学生与教练评估的纵向趋势，并特别关注学生对STEM的态度、职业兴趣以及团队协作、创造力和问题解决能力等方面的发展。结果显示，参赛后学生对STEM的态度始终呈积极倾向，教练报告的问题解决与协作技能发展也较为显著，但与STEM职业兴趣和准备度相关的指标在历年间的一致性较弱。基于这些发现以及参赛队伍在代码生成中使用生成式人工智能的既有模式，本文提出了五项持久的竞赛设计原则，并构建了一个面向人工智能时代的框架，该框架借鉴了计算机视觉、边缘人工智能、具身智能、仿真到实机的工作流程、人工智能使用披露以及负责任的人工智能教育。本研究为那些力求在保留真实学生学习价值的同时负责任地融入快速演进的人工智能能力的自主机器人竞赛，提供了实证观察与设计方案建议。

---

## 733. An ECG-based Biometric Authentication System using Deep Learning

**arXiv ID:** 2612.24620 | [PDF](https://arxiv.org/pdf/2612.24620v1)

**作者:** Peter Paul Oketta `[一作]` (Makerere University), Andrew Katumba `[通讯]` (Makerere University)

**关键词:** `Cryptography and Security` `Classification` `Recognition` `Safty and Privacy` `Recurrent Neural Network` `Time Series` `Sequential` `Biomedical Data` `Electrocardiogram`

指纹和人脸识别等生物特征识别系统易受欺骗攻击，且往往缺乏可靠的活体检测能力，而心电（ECG）生物特征识别则天然具备活体检测、抗欺骗、普遍性、可采集性、唯一性和持久性等优势。尽管已有研究在公开数据集和可穿戴数据上报告了较高的准确率，但其在日常生物特征识别场景中的实际部署仍缺乏充分探索。本研究针对这一空白，提出了一种面向移动应用的端到端心电生物特征认证系统，将可穿戴心电设备与分层长短期记忆网络（HLSTM）深度学习模型相结合，该模型基于60名受试者的3分钟心电记录进行训练。模型在训练数据集上达到97%的准确率；在志愿者数据上采用单段预测并在最佳阈值下，系统的错误接受率（FAR）为18%，错误拒绝率（FRR）为18%。为提高可靠性，该移动应用引入了置信度机制，通过对多个片段进行投票，在实际测试中将FRR降至4.167%（24次中1次），FAR降至6.667%（15次中1次）。这些结果表明，基于可穿戴心电的生物特征认证具有可行性和可靠性，有望作为一种安全、稳健的解决方案得到应用。

---

## 734. Guiding Social Norm Formation among LLM Agents through Agent-Based Modeling

**arXiv ID:** 2612.24593 | [PDF](https://arxiv.org/pdf/2612.24593v1)

**作者:** Qiankun Zhong `[一作]` (Center for Humans and Machines, Max Planck Institute for Human Development), Iyad Rahwan `[通讯]` (Center for Humans and Machines, Max Planck Institute for Human Development)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text`

随着人工智能智能体日益嵌入社会与组织基础设施，理解其集体行为如何涌现以及合作能否得以维持变得日益重要。本文提出了一条以理论驱动的流水线，将基于文化进化理论与组织研究的智能体模型（ABM）与大语言模型（LLM）模拟相结合，用以检验社会学习、惩罚机制与沟通如何塑造人工智能体之间的集体结果。在一个公共池资源博弈中，ABM识别出有利于合作的环境条件，而LLM模拟则表明社会学习与集体规范的形成能够支持合作，从而为智能体的规范性信念及群体行为提供了超越不同模型默认行为倾向的机制性解释。随后，该流水线被应用于一个劳动力市场信号博弈，考察社会学习如何塑造技术竞争；在此情境下，LLM智能体会依据市场情况调整其策略，社会学习促进了这种适应，尽管在某些LLM中其效应与ABM的预测存在分歧。这些实验展示了理论驱动的ABM如何指导实验设计并解释LLM涌现行为的机制，研究结果提示社会学习与规范形成可作为构建合作型人工智能社会的机制。

---

## 735. Diffeomorphic Neural Maps with Rational Quadratic Spline Couplings

**arXiv ID:** 2612.24616 | [PDF](https://arxiv.org/pdf/2612.24616v1)

**作者:** Lok Ming Lui `[一作]` (Chinese University of Hong Kong), Daoping Zhang `[通讯]` (Nankai University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

微分同胚映射是图像配准、几何建模与科学计算中的核心工具，本工作通过在单位正方形上交替复合单调有理二次样条（RQS）耦合来构造微分同胚神经映射。每一层根据被动坐标预测样条节点和正斜率，并通过有理二次样条变换主动坐标，从而保证全局保边的双射性以及解析可逆性。作者证明，此类耦合的有限复合能够在 C^1 范数下任意精确地逼近正方形的所有保向、保边 C^2 微分同胚，并在受控函数类上具有一致的深度界；其分析涵盖了依赖于被动坐标的可移动节点，并为实例优化和数据驱动模型中的神经系数预测器建立了 C^1 逼近保证。对于宽度为 O(ℓ) 的一类局域化形变，可移动节点将固定一阶精度所需的单层区间划分数从静态输入节点情形下的 Θ(ℓ^{-1}) 降低到 O(1)。在该框架基础上，作者提出了 hyperRQS——一种以图像为条件的配准模型，融合了多尺度特征金字塔、调制式坐标预测器以及逐次递进的配准更新；在合成逼近任务和心脏电影磁共振成像配准上的实验验证了所提框架的逼近精度，并展示了使用解析可逆映射的最先进配准性能。

---

## 736. Scaling Laws for Speech-Only Language Models

**arXiv ID:** 2612.24604 | [PDF](https://arxiv.org/pdf/2612.24604v1)

**作者:** Adel Moumen `[一作]` (University of Cambridge), Maureen de Seyssel `[通讯]` (Apple)

**关键词:** `Computation and Language` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Audio` `Text`

本文研究了在统一语音分词器上运行的纯语音语言模型（语音语言模型）如何随计算规模扩展，以及它们与文本语言模型相比表现如何——其中单一的下一词预测目标必须同时建模从局部声学特征到全局语言结构的多个抽象层次。作者采用等计算量（IsoFLOP）方法，在基于700万小时语音语料从头训练的50多种模型配置上展开实验，首先证明验证损失可以作为语言、发声和声学等核心属性的可靠代理指标。基于这一关联，他们推导出描述损失如何随模型规模（N）和数据量（D）改善的神经缩放定律，揭示出一种"容量饥渴"区间：最优模型规模满足 N* ∝ C^0.70，而最优数据量满足 D* ∝ C^0.34，表明与文本语言模型相比，语音语言模型在规模化过程中数据效率提升得更快。作者通过训练计算最优的语音语言模型至70亿参数验证了外推能力，损失预测误差在0.25%以内，且性能与超过由文本模型初始化得到的语音语言模型相当或更优。然而，在与使用同一语料转写文本训练的文本语言模型对比时，他们发现两者遵循不同的缩放轨迹，语音语言模型需要高出数个数量级的计算量才能达到同等的语言准确性。

---

## 737. CoSearch: Cooperative Estimation across Memory and SSD for Graph-Based Vector Search

**arXiv ID:** 2612.24657 | [PDF](https://arxiv.org/pdf/2612.24657v1)

**作者:** Kejing Lu `[一作]` (University of Yamanashi), Jianbin Qin `[通讯]` (Shenzhen University)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Optimization` `Graph`

基于SSD的图搜索依赖紧凑的内存内编码来筛选待检索的向量记录，但更长的编码虽能提升路由精度，却会带来全局内存开销。CoSearch通过协同融合两类估计值来解决这一权衡：一类是驻留在内存中的点编码，另一类是与父记录一同存储在SSD上的边编码；其基础是CoEst——一种统一的无偏内积估计器，并推导了其方差与概率界，用以指导码本设计与融合策略。当来自多个父节点的边信息陆续到达时，CoSearch会在发起SSD读取之前逐步细化候选优先级，而点编码与边编码预算可独立调节，使得SSD上的信息能够弥补点编码过短甚至完全缺失的情形。实验表明，在不使用点编码的情况下，CoSearch在top-100搜索、95%召回率下的几何平均QPS约为PipeANN的两倍，同时峰值搜索内存消耗降低60%–88%；在相同的标准点编码预算下，其随机I/O次数比PipeANN减少15%–74%。

---

## 738. Stronger Together, Robust Apart? Rethinking Modality Robustness in Multimodal Object Detection

**arXiv ID:** 2612.24651 | [PDF](https://arxiv.org/pdf/2612.24651v1)

**作者:** Maoxun Yuan `[一作]` (Beihang University), Xingxing Wei `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Optimization` `Adversarial Attack` `Multimodality`

本文研究了RGB-红外目标检测中的模态鲁棒性问题，观察到联合学习的RGB与红外表征在噪声环境下的性能退化程度大于其单模态对应形式。尽管锐度感知最小化（SAM）为提升鲁棒性提供了一条有前景的途径，但其全局且固定的扰动分配方式无法考虑各模态特有的优化敏感性。为此，作者提出了模态敏感锐度感知最小化（MS-SAM），这是一种插件式优化策略，包含两个关键组成部分：模态特定敏感性估计（MSE），利用对称参数探针量化每个模态分支的局部方向曲率；以及敏感性引导的扰动分配（SPA），选择性地对更敏感的模态施加扰动，并基于历史敏感性估计自适应调整扰动半径，同时保留对整个检测器的联合优化。在FLIR、LLVIP和KAIST数据集上的实验表明，MS-SAM在多种融合架构中均能一致地提升检测精度和鲁棒性，且无需对网络架构进行任何修改。

---

## 739. Securing Private 5G: Subscriber-Attributed Threat Detection and Response in Public Network Integrated Non-Public Networks

**arXiv ID:** 2612.24592 | [PDF](https://arxiv.org/pdf/2612.24592v1)

**作者:** Rahul `[一作]` (Indian Institute of Technology Bombay), Manjesh K. Hanawal `[通讯]` (Indian Institute of Technology Bombay)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Agentic AI` `Time Series`

部署专用5G网络的企业通常不具备公共网络运营商所拥有的监测与响应能力，而5G用户流量的固有特性——GTP-U隧道封装、基于PDU会话的UE寻址以及载荷加密——使得将某个UE与具体攻击关联起来十分困难。为解决这一问题，作者提出了KAVACH，一个即插即用的5G核心网系统：它在UPF的网络命名空间内对解封装后的流量进行计量，以认证应用功能（AF）的身份查询运营商的NEF和BSF，从而将每条流归属到对应的IMSI，并将四个仅依赖元数据的检测器融合为单一告警，同时采用ReAct智能体提出限速与封禁建议，这些建议须经外部策略批准后方可在UPF上执行并验证。评估工作在一个由另一团队运营的核心网上开展，使用srsRAN gNB和商用安卓终端，历经七周运行。在最终配置下的10.6天中，探针记录的120,248条流有96.4%成功归属到IMSI。在针对298,751条已记录流量的回放实验中，该流水线对从终端发起的八次真实端口扫描标记出96.4%的流量，并在每次扫描的前25个探测包内即发出告警，同时在104,257条良性终端流量中保持0.92%的误报率。在同一主机上进行的虚拟接口基准测试表明，原生计量方式在高达511 kpps的速率下未丢失任何数据包，而基于tshark的探针在该速率下丢包率达97%，凸显了原生方案相较传统抓包工具的性能优势。

---

## 740. A Framework for Skill Gap Detection and Training Recommendation Using Large Language Models and Reasoning

**arXiv ID:** 2612.24647 | [PDF](https://arxiv.org/pdf/2612.24647v1)

**作者:** Cedric Pruski `[一作]` (Luxembourg Institute of Science and Technology), Andrea G. B. Tettamanzi `[通讯]` (Université Côte d'Azur)

**关键词:** `Information Retrieval` `Recommendation System` `Classification` `Representation Learning` `Graph Neural Network` `Transformer` `Large Language Model` `Text` `Graph`

本文聚焦于识别新兴职业所需能力以及为个体学习者遴选合适培训机会这两项挑战，这两项任务因招聘信息、简历和课程描述中存在隐含、模糊且不一致的技能表述而变得复杂。作者提出了一种用于个性化学习推荐的混合人工智能框架，该框架分两个阶段运行：第一阶段，利用大语言模型以欧洲技能、能力、资格与职业分类体系（ESCO）中的概念对招聘和培训文档进行语义增强，并采用基于图的去歧义方法将生成的标注与标准化分类概念对齐，以提升语义一致性与互操作性；第二阶段，通过基于逻辑的推荐引擎，在遵循"搜索即学习"范式并纳入劳动力市场相关性标准的基础上，结合学习者已有的能力水平与目标职业路径，识别具有教学相关性的培训机会。该方法在真实世界数据集上，借助人工标注语料库和人力资源专家的评估进行了验证。作者报告称，这一混合人工智能方法提升了能力抽取与培训推荐的准确性和相关性，可作为一种可扩展的终身学习与智能劳动力转型管理工具。

---

## 741. Composed Image Retrieval for Cultural Heritage Collections through Query Reformulation with Generative Multimodal Large Language Models

**arXiv ID:** 2612.24609 | [PDF](https://arxiv.org/pdf/2612.24609v1)

**作者:** Fan Xu `[一作]` (University of Luxembourg), Luis A. Leiva `[通讯]` (University of Luxembourg)

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

本文研究组合式图像检索（Composed Image Retrieval, CIR）任务，即通过结合一张参考图像与一段描述期望语义变化的文本修饰语，从图库中检索目标图像。与以往在共享多模态嵌入空间中运行的方法不同，作者针对文化遗产藏品提出了一种生成式的单模态建模方案：利用生成式多模态大语言模型（MLLMs）将参考图像与文本修饰语转化为统一的自然语言描述，随后由OpenCLIP等先进的检索模型对所得文本进行编码以完成图像检索。评估在一个专为图书馆、档案馆、博物馆与美术馆（GLAM）藏品设计的CIR基准上进行。作者进一步考察了结构化的藏品元数据——具体而言是材质与器物类型的层级标注——作为补充信息融入MLLM生成过程的作用。实验结果表明，引入这些元数据字段相较于不使用它们能够提升检索性能，而将元数据翻译为英文通常也能进一步提高性能。研究结果凸显了元数据与层级抽象在数字遗产场景下多模态检索中的重要性，并表明生成式CIR流程能够支持更具信息丰富度、由研究者主导的GLAM藏品探索方式。作者公开了代码，以便于复现和后续研究。

---

## 742. Repair or Recall? Measuring Document Faithfulness with Counterfactual PDF Perturbations

**arXiv ID:** 2612.24622 | [PDF](https://arxiv.org/pdf/2612.24622v1)

**作者:** Kenan E. Ak `[一作]` (Amazon), Dimitrios Dimitriadis `[通讯]` (Amazon)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Tabular` `Benchmark`

视觉-语言模型既可以通过阅读所提供的页面来回答文档问题，也可以依靠训练数据中熟悉的常识来作答，而标准基准对这两种行为给予相同的评分。作者提出了 WikiPDF-VQA，这是一个反事实基准，它对以多页 PDF 形式呈现的维基百科文章中的承载答案的表格单元格进行扰动，并依据所显示的文档对模型进行评分。在随机抽取的文章上对八个开源权重模型的测试表明，将答案篡改为一个非词会使准确率从 73.5% 降至 44.0%，而将其替换为另一个真实存在的值时准确率仍保持在 71.8%，这说明扰动值的现实合理性会影响模型能否察觉这种不一致。为了将记忆与语言层面的修复先验区分开来，作者在随机文章集和热门文章集上对每个事实进行了闭卷探测：即使模型在脱离文档时无法回忆出某个事实，它仍会在 20.4% 的情况下用原始值替换掉错误；而当模型能够回忆出该事实时，这一比例上升至 39.7%，表明修复先验和已记忆的知识都可能覆盖文档内容。在其中一个模型上测试两种视觉词元预算时发现，更高的分辨率能减少由记忆驱动的覆盖行为，但对几乎不依赖知识的修复行为没有影响，这说明要提高对文档的忠实度，必须同时抑制这两种机制。该基准与代码已公开发布。

---

## 743. relAXI: A Hybrid TMR-ECC AXI4 Crossbar with Soft-Error Containment

**arXiv ID:** 2612.24640 | [PDF](https://arxiv.org/pdf/2612.24640v1)

**作者:** Chaoqun Liang `[一作]` (University of Bologna), Angelo Garofalo `[通讯]` (University of Bologna)

**关键词:** `Hardware Architecture` `Safty and Privacy`

AXI4互连中的故障可能导致事务被破坏、错误路由或阻塞，而现有的缓解措施单独使用时均不充分：对于宽数据通路而言，完整的三模冗余代价过高；端到端的SECDED编码则无法保护由交叉开关产生的路由与排序状态；而简单地将两者结合也并不足够，因为投票器之后出现的瞬态故障可能选中属于错误事务的合法码字，而"解码—修改—重编码"的处理过程也可能将故障重新编码为一个合法但错误的码字。作者提出了relAXI，据称为首个混合式TMR-ECC的AXI4交叉开关，能够应对单粒子翻转（SEU）与单粒子瞬态（SET），并防止控制状态中SEU的累积：对负载字段采用SECDED编码，对交叉开关生成的控制逻辑与状态采用分布式TMR，并在两种方案之间所有已识别的交互位置（负载多路选择、写路由存储、ID修改、使能门控寄存器以及响应解多路选择）实施显式保护，从而使单个故障被屏蔽、被限制在一个可纠正的码字位内，或在下一个空闲周期被修复。在GF12工艺、1 GHz约束下综合的结果表明，relAXI的面积为无保护交叉开关的3.22倍，而由TMRG生成的TMR交叉开关（TMRG-AXI）为5.04倍，即relAXI所需面积比TMRG-AXI少36.1%，并可达到1.45 GHz。在故障注入实验中，在800万次单故障注入下，relAXI（RTL级与门级）和TMRG-AXI（仅RTL级）均未产生危险后果，而无保护交叉开关在3.88%–4.98%的注入中失效，其中85.6%–98.3%的失效导致错误路由或超时。在每款设计2000万对的双故障测试中，relAXI再次未出现危险后果，而TMRG-AXI在某一寄存器位的两个副本于同一周期发生翻转时会错误路由事务，这凸显了完整TMR的残余脆弱性，而relAXI的混合方案避免了这一问题。

---

## 744. Asymmetric Optical Broadcast Memory: Slow Fiber for Fast Prefill

**arXiv ID:** 2612.24686 | [PDF](https://arxiv.org/pdf/2612.24686v1)

**作者:** Hannah Atmer `[一作]` (Uppsala University), Stefanos Kaxiras `[通讯]` (Uppsala University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文研究了光广播存储（OBM）架构中预填充（prefill）所面临的挑战：在该架构中，模型权重通过光纤广播至激活驻留型加速器，而非存储于高带宽存储器（HBM）中。尽管对于大语言模型解码，OBM 的吞吐量已达到或超过 HBM 基线，但预填充更为困难，因为数千个 token 的提示词必须被分块并在多次遍历中处理，或通过上下文并行（CP）分散到多个加速器上，原因在于单次遍历只能将流式传输的权重应用于加速器在光纤速率下所能处理的 token 数量（3.2 TB/s 时为 262 个 token）。作者表明，在计算拐点处的预填充吞吐量与光纤速率无关，因此将每个预填充加速器的波长数减少 k 倍，即可在不付出额外代价的情况下使每次遍历处理的 token 数增加 k 倍；他们称此为一种非对称 OBM，其预填充流水线的运行速度慢于解码流水线。较慢的光纤速率带来的更大批次可将 CP 的键值交换隐藏在注意力计算之后，为混合专家模型中被路由到的专家提供足够多的 token 以更好地利用其算力，并释放波长用于独立的锁步子流水线，其代价是片上容量从全速率下的 8 MB 增长到 k=16 时的 130 MB。在由 80,000 个加速器为 ShareChat 上的 Llama-3.1-405B、Llama-4-Maverick 和 DeepSeek-V4-Pro 提供服务的场景中，采用 CP 的非对称 OBM 达到了 HBM 基线预填充吞吐量的 0.94 倍、0.71 倍和 0.88 倍，同时其每 token 能耗为基线的 1.01 倍、1.08 倍和 0.99 倍，可在 0.06–0.34 秒内完成 32k token 提示词的预填充，并省去 4.00–8.44 PB 的 HBM；而仅采用分块方式会因注意力空闲额外损失 2–9% 的吞吐量，且完成同一提示词需 2.3–3.8 秒。借助前缀缓存，聊天场景下的预填充可降至每输出十个 token 仅新增一个 token，将其在解码流水线内运行可将首 token 生成时间的中位数最多缩短 11 倍，并避免了缓存键值的搬移，不过它并未提升吞吐量，且需要按峰值需求配置回退资源池。

---

## 745. Exact Maximal Lengths of MDS Elliptic Codes over All Finite Fields

**arXiv ID:** 2612.24599 | [PDF](https://arxiv.org/pdf/2612.24599v1)

**作者:** Haojie Chen `[一作]` (Sun Yat-sen University), Guorui Ma `[通讯]` (Shanghai Institute for Mathematics and Interdisciplinary Sciences)

**关键词:** `Information Theory`

本文确定了非平凡q元MDS椭圆码的精确最大长度，区分了一般情形MEC(k,q)与定义因子完全由F_q上有理点支撑的情形MEC*(k,q)，且对每个有限域和每个容许维数均给出结果。核心量为N_max^even(q)，定义为F_q上所有椭圆曲线E的|E(F_q)|的最大偶数值。当q ≥ 47且3 ≤ k ≤ N_max^even(q)/2 − 3时，作者证明MEC(k,q) = N_max^even(q)/2，而MEC*(k,q)在k为奇数时等于N_max^even(q)/2，在k为偶数时等于N_max^even(q)/2 − 1；此外，在该范围内每个达到长度N_max^even(q)/2的赋值集合都是具有N_max^even(q)个有理点的椭圆曲线上某个指数二子群的陪集。当q ≥ 47时，本文还确定了MEC(2,q) = MEC*(2,q)，并建立了当N_max^even(q)/2 − 2 ≤ k ≤ MEC(2,q) − 2时MEC(k,q) = MEC*(k,q) = k + 2。对q < 47的穷举计算完成了分类，并精确地确定了五个使一般规律不成立的例外参数对(q,k)（k ≥ 3）。

---

## 746. LLMs can discover symbolic features by looking at the weights of trained neural networks

**arXiv ID:** 2612.24624 | [PDF](https://arxiv.org/pdf/2612.24624v1)

**作者:** Sebastian Johann Wetzel `[一作]`, Adam Lantos `[通讯]` (University of Cyprus)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Physics Related`

在科学数据上训练的人工神经网络能够学习到有意义的科学概念，但这些概念被编码在数百万个权重之中，无法直接由人类解读。本工作研究了大语言模型能否从训练好的网络权重中以人类可理解的符号特征形式检索出此类概念。作者使用 GPT-6.1 sol ultra，考察了八个监督分类器和十二个无监督标量嵌入模型的权重，并将大语言模型的解释与通过人类符号-梯度分析所得的结果进行对比。在仅给定权重以及隐层之间激活函数的情况下，大语言模型能够重建这些网络，并恢复出诸如分类器决策边界、对称不变量和守恒量等量。然而，当网络的训练数据存在真值歧义、或训练好的神经网络中多个特征相互作用时，大语言模型的表现较为吃力。结果表明，配备数值工具的语言模型能够从训练好的神经网络权重中恢复符号特征，同时也凸显了这种解释方法的局限性。

---

## 747. A Structural Depth Ordering of Human and AI Lexicons via Ontological Differentiation: A New Semantics-Based Analytical Framework

**arXiv ID:** 2612.24619 | [PDF](https://arxiv.org/pdf/2612.24619v1)

**作者:** Pablo Garcia-Cuadrillero `[一作]` (Universidad Politécnica de Madrid), Jose A. Capitan `[通讯]` (Universidad Politécnica de Madrid)

**关键词:** `Computation and Language` `Representation Learning` `Explainability and Interpretability` `Large Language Model` `Text` `Graph`

本文旨在弥补标准图论与统计方法（如度分布、中心性和聚类系数）对语言语料库进行分析时的局限——这些方法虽能刻画拓扑组织结构，却无法反映组合式定义所蕴含的语义深度。作者提出一种互补路径，即通过形式化语义距离来加以补充，采用改进后的强本体分化（SOD）指标以及 Garcia-Cuadrillero 等人（2026, PRE）提出的终止层级（TL）度量，分析了六个语料库：四个由人工编纂的词库、一个保度的零模型，以及一个由 GPT-5.4 生成的词库。研究发现可分为三个阶段：其一，SOD 与 TL 在较大程度上独立于标准网络属性，但二者彼此高度相关（r=0.81）；其二，标准网络属性能够轻易区分零模型，却在十项独立指标中的八项上将 AI 语料库判定为类人语料，而 SOD 与 TL 则揭示出标准指标所遗漏的结构性深度排序；其三，基于 BIC 的模型选择表明，二项分布最能拟合所有语料库的 TL 分布，其中成功概率参数 p 将零模型（p=0.66）与包括 AI 在内的有意构建语料库（p≈0.30）区分开来，而深度参数 n 则给出语料库排序：零模型（n=9）< 人工（n=22–23）< AI（n=29）。在所有基于 TL 的距离度量下，AI 语料库与零模型的距离均达到最大，从而确立了"零模型 < 人工 < AI"的结构性深度连续谱，表明 SOD 与 TL 能够区分有意语言与零模型、识别人工词库与 AI 词库之间的结构差异，并可将任意语料库定位于语义深度连续谱之上。

---

## 748. CHIMERA: Compact Hybrid Intelligence for Precise Long-Horizon Robotic Assembly

**arXiv ID:** 2612.24612 | [PDF](https://arxiv.org/pdf/2612.24612v1)

**作者:** Kei Suzuki `[一作]` (Mitsubishi Electric Research Laboratories), Toshiaki Koike-Akino `[通讯]` (Mitsubishi Electric Research Laboratories)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Compression` `Optimization` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Multimodality`

本文研究了长时程机器人装配任务所面临的挑战，即在有限计算资源下完成高精度要求且富含接触的操作任务。作者提出了CHIMERA（面向多技能高效机器人自主性的紧凑混合智能）框架，该框架由三个互补组件构成：一种通过高层推理来协调学习策略与基于模型的控制的混合架构、一种用于提升操作精度与故障恢复能力的人在回路残差学习机制，以及一种可在单个GPU上部署多个模型的模型压缩技术。作者在一项具有挑战性的人形机器人家具装配任务上对该方法进行了评估，该任务涵盖抓取、对准、插入、螺纹旋合、紧固以及翻桌等环节。CHIMERA在80%的试验中完成了完整的装配任务，而π₀.₅基线方法的成功率为0%。该压缩方法在降低Qwen和π₀.₅的GPU显存占用的同时，未观察到任务成功率的任何下降。

---

## 749. Covering Unit Grid Graph Edges with Identical Rectangles is Hard

**arXiv ID:** 2612.24589 | [PDF](https://arxiv.org/pdf/2612.24589v1)

**作者:** Emilie Cloutier `[一作]` (Independent Researcher), Kaiyu Wu `[通讯]` (Lakehead University)

**关键词:** `Computational Geometry` `Optimization` `Graph`

受 CCCG 2025 公开问题研讨会中一个开放问题的启发，本工作研究了使用相同固定尺寸的矩形的边来恰好覆盖单位网格子图的所有边的计算复杂度问题。作者证明，当覆盖矩形被限定为 1×1 正方形时，该问题可在多项式时间内求解；而对于所有其他固定尺寸的矩形，该问题则是 NP 完全的。他们进一步为高度有界的单位网格子图给出了一个固定参数可解算法，并证明了相关已知问题的近似结果可以推广到该覆盖问题上。

---

## 750. Under Pressure: Characterizing the Reliability of Learned Rewards in Real-World Robot Reinforcement Learning

**arXiv ID:** 2612.24602 | [PDF](https://arxiv.org/pdf/2612.24602v1)

**作者:** Zhaolong Shen `[一作]` (Beihang University), Quan Quan `[通讯]` (Beihang University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Hyperparameter Search` `Reinforcement Learning`

本文研究了在真实机器人强化学习中，当奖励代理相对于实际物理任务完成度不完整时，习得进度（learned progress, LP）奖励如何导致策略不可靠，以及增大 LP 奖励塑形权重（作者称之为"奖励压力"）会如何影响策略可靠性。作者提出了奖励压力响应（reward-pressure response）这一概念，以系统性地刻画上述影响，并在三项结构各异的操控任务上开展了大量真实世界训练与评估，采用的方法包括在线受控强化学习扫描、静态代理诊断、固定数据离线强化学习筛选，以及与特权诊断（privileged diagnostics, PD）奖励的受控奖励对比。研究结果表明，随着任务完成关键判据模糊性的增加，可接受的奖励压力边界会随之缩小，即成功条件定义越不清晰的任务，在策略变得不可靠之前所能容忍的奖励压力越小。研究发现，回溯式离线强化学习筛选可在部署前剔除无效的压力配置，从而显著降低在线机器人验证的工作量。匹配的 LP-PD 恢复曲线有助于定位 LP 失效的可能来源，为面向任务完成度的奖励重设计提供了可操作的指导。作者最终得出结论：习得奖励的可靠性并非奖励模型本身的固有属性，而是由代理不完整程度、奖励压力大小以及任务完成判据的结构三者相互作用所涌现出的一种任务依赖行为。

---

## 751. ZK-HMC: Certifying Sequential Circuit Safety in Zero Knowledge

**arXiv ID:** 2612.24596 | [PDF](https://arxiv.org/pdf/2612.24596v1)

**作者:** Sirui Shen `[一作]` (Centrum Wiskunde & Informatica), Chenglu Jin `[通讯]` (Centrum Wiskunde & Informatica)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Optimization` `Sequential` `Benchmark`

现有的隐私保护硬件验证框架尚不支持对门级时序设计提供无界安全性保证。ZK-HMC 通过将零知识硬件验证从组合等价性检验扩展到时序模型检验来填补这一空白，从而能够在不泄露专有状态转移逻辑的前提下，对时序电路的无界安全性进行认证。该框架通过检验分别对应初始化、归纳性和安全性三项不可满足性（UNSAT）义务，针对一个已承诺的私有转移关系验证公共不变式。为使该形式化方法具备实用性，作者引入了分层的零知识只读存储器（ZK-ROM），将基于缩减见证电路所构造的反驳绑定到完整的已承诺设计上；提出了一个名为 ZK-Sim 的零知识可满足性检验协议，支持在验证者选取的多组输入下对已承诺电路进行模拟，以提供额外的功能保证；并提出了一种对基于 VOLE 的零知识反驳证明的优化，将每个消解步骤中的私有 ZK-ROM 读取次数从三次降至两次，从而降低了承诺开销与内存一致性检验开销。在 HWMCC'25 部分基准测试上的实现评估表明，该方法对时序硬件设计是可行的，所验证的电路规模最高可达 43,270 个与门。

---

## 752. Done or Gone Wrong, at a Glance: An Online Judge for Closed-Loop Embodied Agents

**arXiv ID:** 2612.24607 | [PDF](https://arxiv.org/pdf/2612.24607v1)

**作者:** Xudong Li `[一作]` (Shanghai Artificial Intelligence Laboratory), Tao Lu `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Computational Efficiency` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Image` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

结合大型视觉语言模型与底层技能的闭环具身智能体需要持续判断当前子任务是否完成、执行过程中是否出现异常，而为每一次此类检查都调用前沿视觉语言模型会带来数秒乃至数分钟的延迟，在需要快速响应的动态场景中并不实用。作者提出了 Glancer——一个与策略无关、参数量为 40 亿的在线判断器，它在单一概率化接口下统一了子任务完成检测与失败检测，并借助流式推理加速在单块 GPU 上实现每次检查 29.0 毫秒（34.5 FPS）。为解决执行监控数据稀缺并实现跨具身形态迁移，作者构建了训练语料：来自 11 个机器人与第一视角数据源的 280 万条子任务完成查询、超过 5 万条带时间标注的失败事件（规模为此前时间标注失败数据集的 30 倍以上）并配有对应的成功轨迹，以及空间、因果和纯文本判断数据。在离线基准测试中，Glancer 在同分布数据以及未见过的机器人和任务上均显著优于前沿决策 API、大型开源视觉语言模型和专用机器人奖励模型，且平均而言未削弱其通用推理能力，并能以零样本方式迁移到真实机器人轨迹上，误报率大幅降低。在闭环部署中，Glancer 弥合了缓慢的高层推理与快速在线反应之间的差距，在 Code-as-Policy 的失败恢复以及慢速周期性检查失效的实时动态操作任务中带来显著提升，支持了快速、高频视觉监控对于可靠闭环具身智能体不可或缺这一论点；作者承诺公开模型权重、失败数据集、评测套件以及加速推理代码。

---

## 753. NL2KS: Generating Kripke Structures from Natural Language

**arXiv ID:** 2612.24695 | [PDF](https://arxiv.org/pdf/2612.24695v1)

**作者:** Andrea Capone `[一作]` (University of Naples Federico II), Aniello Murano `[通讯]` (University of Naples Federico II)

**关键词:** `Artificial Intelligence` `Generation` `Data-Centric Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Graph` `Benchmark`

本文针对模型检测需要一个形式化系统模型、而从非形式化描述构建此类模型仍属人工且易错的环节这一问题，研究了大语言模型能否自动完成这一转换以及如何严格地评估其结果。作者提出了 NL2KS，一个包含 3000 条自然语言描述及其对应 Kripke 结构的基准，覆盖五个领域，状态数从 2 到 28 不等，并设有六个难度等级；每一对样本在构造上即为正确，并可针对文本自动验证。评估机制依赖于由大模型输出（从规范化文本格式确定性解析得到）的 Kripke 结构与真实结构之间的互模拟关系，允许命题重命名，从而无需任何人工或大模型评审。在两个训练时未见过的领域上、使用少样本提示时，经 QLoRA 微调的 9B 模型取得 92.4% 的互模拟正确率，而微调前为 57.0%，Gemini 3.5 Flash-Lite 为 79.6%；微调后的 9B 模型显著优于 Gemini，但在多数微调实验中与 31B 模型无显著差异，且低于所评估的最强模型（一个 27B 模型）。作者指出，剩余错误主要集中在规模超过训练中所见任何结构的模型上，以及表述最为间接的自然语言描述上。

---

## 754. Think, SteerACT, and Verify: Orchestrating Intent-Driven Robot Systems in Real Time

**arXiv ID:** 2612.24688 | [PDF](https://arxiv.org/pdf/2612.24688v1)

**作者:** Qianpu Sun `[一作]` (Hong Kong University of Science and Technology), Sirui Han `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Agentic AI` `Multimodality` `Image` `Text` `Sequential`

端到端机器人基础模型，如视觉-语言-动作模型（VLA）和世界动作模型（WAM），在使用机器人数据进行微调时会出现灾难性遗忘，而在联合训练视觉、语言与动作各组件时又面临高昂的数据需求；与此同时，现有的分层式或模块化流水线由于依赖笨重的 VLA/WAM 控制器或复杂且高延迟的外部工具链，仍然十分繁琐。针对这些局限，作者提出了"思考—引导动作—验证"（Think, SteerACT, Verify，简称 TSV）这一轻量级双时间尺度框架，其保持预训练骨干网络冻结：在控制回路之外，Think 模块负责规划面向指令的子任务，仅在需要目标回顾与重规划时按需调用；在控制频率上，SteerACT 通过空间注意力偏置与锚定式时序记忆来引导一个冻结的视觉编码器，单次调用仅需 16.6 毫秒，单次调用延迟分别比 π₀.₅ 和 Fast-WAM 低 11.5 倍和 34 倍；与此同时，Verify 在相同特征上异步运行，用于驱动状态转移并清除过期的动作块。在 7,050 次仿真实验中，参数量为 4.7 亿的 TSV 策略在 LIBERO 上达到 98.70%，在 LIBERO-CF 上达到 48.07%（超过 π₀.₅ 的两倍以上），在 LIBERO-Dynamic 上达到 52.28%。在真实机器人实验中，仅使用 450 条演示且未经 VLA 预训练的情况下，TSV 在八项泛化探测（共 480 次试验）中达到 71.7%，比 π₀.₅ 高出 27.1%。

---

## 755. DataAmbigBench: Benchmarking Ambiguity-Aware Reasoning in Data Analytics

**arXiv ID:** 2612.24662 | [PDF](https://arxiv.org/pdf/2612.24662v1)

**作者:** Ruyu Li `[一作]` (University of Hawaii), Yifan Wang `[通讯]` (University of Hawaii)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Tabular` `Benchmark` `Finance Related`

现实世界中的数据分析查询往往是欠规范的（underspecified），由此产生的歧义可能改变数值、反转符号、改变排序，甚至得出相互矛盾的结论。为解决这一问题，本文提出了 DataAmbigBench——一个面向数据分析中歧义感知推理的基准，它包含 1,600 条歧义查询，取自八个真实来源子集，涵盖财务报表与表格、商业交易、百科文档、民意调查、联邦法规以及城市服务记录。每条查询都配有一个数据上下文、一个金标准歧义维度（涵盖指标定义、时间、单位、名称、视角、法律适用范围、事件状态和地理范围）、用于消解歧义的解释，以及与条件对应的答案，共形成 4,462 个"解释—答案"对。该基准支持三种评测模式：歧义检测、给定条件下的答案生成，以及端到端的歧义消解。在对来自 GPT、Gemini 和 Claude 系列的五个模型进行评测后，作者报告称：当显式地向模型提供消解条件时，模型在八个子集上的平均准确率为 83.4% 至 94.6%；而在开放的端到端设定下——即不提供任何歧义提示——模型针对多种解释给出答案的比例仅为 18.0% 至 62.9%。在相匹配的模型—查询对上，仅答案召回率从提示设定下的 74.86% 下降到开放设定下的 46.30%，凸显出模型在缺乏显式引导时自发识别和处理歧义的能力存在显著差距。

---

## 756. Which neural network layers have stable representations?

**arXiv ID:** 2612.24650 | [PDF](https://arxiv.org/pdf/2612.24650v1)

**作者:** Sezan Oral `[一作]` (University of Luxembourg), Heiko H. Schütt `[通讯]` (University of Luxembourg)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Explainability and Interpretability` `Convolutional Neural Network` `Image` `Biomedical Data`

本文研究了深度神经网络中哪些中间层能够在不同模型实例之间产生稳定的表征，这一特性与编码模型和迁移学习等应用密切相关。作者分析了六种在ImageNet上训练的架构各五个实例，将每一层的表征与不同实例中对应的层进行比较，发现网络较靠后的阶段往往自相似性较低，而某些类型的层在整个网络中保持较高的稳定性。他们确定了刻画最稳定层的三个标准：这些层未被跳跃连接绕过、经过归一化处理，且位于非线性激活函数之后。为验证这些标准，作者对ConvNext进行了修改，从而得到一种额外的稳定层类型。在下游评估中，稳定层在通过编码模型预测大规模fMRI数据集时产生了一致性更高且更优的结果，并在细粒度分类迁移学习任务中同样表现出更稳定且更佳的性能。所有分析均采用了两组不同的比较方法进行，以确认这些观察结果并非特定比较方式所导致的伪影，作者据此建议，在基于DNN内部表征的分析中应优先关注稳定层。

---

## 757. Expanding Universes à la Tarski

**arXiv ID:** 2612.24828 | [PDF](https://arxiv.org/pdf/2612.24828v1)

**作者:** Joseph Eremondi `[一作]` `[通讯]` (University of Regina), Joseph Eremondi (University of Regina)

**关键词:** `Programming Languages`

本工作研究了以可扩展的方式在类型论内部对类型论进行建模的问题，并探讨了如何证明一个类型 Universe 具有某些代数结构。作者将该问题分解为两个部分：首先，他们利用范畴论给出了一般性的充分条件，说明在何种情况下可以使用良基归纳法来证明某个对象具有某种代数结构；其次，他们借助归纳递归数据类型的描述构造了一种带尺寸的、塔斯基式的 Universe 概念，并证明该构造可以作为第一部分所建立的一般性框架的一个候选实例。

---

## 758. When Theory of Mind Becomes Bargaining Power: Behavioral Profiles of LLM Negotiators

**arXiv ID:** 2612.24649 | [PDF](https://arxiv.org/pdf/2612.24649v1)

**作者:** Peter van den Bempt `[一作]` (University of Groningen), Yftah Ziser `[通讯]` (University of Groningen)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

随着大语言模型日益充当谈判主体，模型的选择会塑造它们之间的议价结果。本研究考察此类议价不对称性是否可由功能性的"心理理论"（Theory-of-Mind）式行为来预测——具体而言，即模型的行为是否与针对隐藏目标和可能回应的递归式对手建模相一致——而非其能否以言语描述信念。研究采用"彩色轨迹"（Colored Trails）这一受控的混合动机谈判博弈，该博弈包含私有目标、可观察资源以及一套既有的计算式心理理论智能体层级。对于每一条大语言模型的行为轨迹，研究者用实现ToM0、ToM1、ToM2及随机策略的被动"影子智能体"计算行为似然性，并通过随机效应贝叶斯模型选择为每个模型识别出拟合最佳的递归画像。推断出的画像揭示出具有实质意义的不对称性：GPT-OSS与Claude-Sonnet-4.6最能由一阶心理理论式策略解释，而Gemini-2.5-Pro则始终最能由二阶心理理论式策略解释。在诊断性棋盘上，经成对剔除无效棋盘后，Gemini在对阵ToM1基线的94局有效博弈中有84局达成高收益交易，而Claude仅为35局；在Gemini与Claude的直接诊断对局中，Gemini获得平均效用增益383.23，而Claude仅为79.66。这些结果表明，心理理论式的行为画像能够预测大语言模型谈判者之间的议价能力，作者已公开其代码。

---

## 759. MATE-CAD: Mechanical Assembly Testing and Evaluation for CAD Generation

**arXiv ID:** 2612.24648 | [PDF](https://arxiv.org/pdf/2612.24648v1)

**作者:** Fengxiao Fan `[一作]` (Zhejiang University), Peng Du `[通讯]` (Zhejiang University)

**关键词:** `Graphics` `Generation` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Image` `Multimodality` `Benchmark`

生成的CAD装配体在视觉上可能看起来正确，却存在零件连接错误或允许错误运动的问题，这促使人们需要超越几何层面进行评估。作者提出了MATE-CAD（面向CAD生成的机械装配测试与评估）基准，该基准同时评估零件几何与机械关系。该基准从Fusion 360 Gallery中筛选出411个完整装配体和2,668个双零件装配体，并从渲染视图与CAD记录中导出成对的自然语言描述和工程化描述，从而在保持参考模型不变的前提下改变输入细节的丰富程度；整体装配体归一化在保留相对尺寸的同时消除尺度与位姿差异，而零件实例之间共享的对应关系则将零件重叠与连通性、相对位姿、物理一致性以及运动学一致性联系起来。此外还有57个可执行规范，用于测试机构在设计参数和驱动输入变化时的响应。实验在四种输入条件和三种CAD后端下比较了八种语言模型，结果表明零件重叠度几乎相同的模型在物理一致性上可能存在显著差异；并且在200个装配体上，向自然语言描述中加入尺寸和关节信息，使采用GPT-6.1 Sol的Codex的平均装配质量得分从0.395提升至0.643。

---

## 760. Testable knowledge from past evaluations guides anomaly detector selection across processes

**arXiv ID:** 2612.24635 | [PDF](https://arxiv.org/pdf/2612.24635v1)

**作者:** Ziyang Wang `[一作]` (Zhejiang University), Chunhui Zhao `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Hyperparameter Search` `Meta Learning` `Large Language Model` `Agentic AI` `Time Series` `Tabular` `Benchmark`

由于没有任何单一异常检测器能在所有工业过程中表现最佳，而以往评测所得的排名仅表明某个检测器曾经有效，却未指明其何时再次有效，因此本工作提出将以往评测结果与已发表文献转化为可检验的断言，即哪些时间模式以及变量之间的关系有利于特定的检测器，并使每条断言都与其支持证据及成立条件相联系。语言模型智能体通过在每个案例中至多评估122种配置中的5种来检验这些断言，并在测量结果与之冲突时对断言加以修正。在从16个工业数据集中抽取的213个案例上，跨案例积累的经验将前五名选择率在所有10折中从39.9%提升至54.5%，平均选择排名达到12.16。此外，该框架在50个非工业案例上于七种选择器中取得了最佳平均排名，且无需领域特定知识，这表明检测器选择经验可以被系统地检验和修正，而不仅仅是被存储起来。

---

## 761. A Novel Framework for Decentralized Hybrid Federated and Split Learning

**arXiv ID:** 2612.24797 | [PDF](https://arxiv.org/pdf/2612.24797v1)

**作者:** Mohammed Elbamby `[一作]` (Telefónica Scientific Research), Dimitra Tsigkari `[通讯]` (Telefónica Scientific Research)

**关键词:** `Networking and Internet Architecture` `Federated Learning` `Optimization` `Computational Efficiency`

本文研究了去中心化混合联邦学习与拆分学习（HFSL）中出现的资源分配难题：资源异构的客户端可选择以联邦学习（FL）模式或拆分学习（SL）模式运行，且每轮均需对所有模型及模型分片进行聚合。在缺乏辅助节点或聚合器等中心实体的情况下，框架必须在给定网络拓扑和各设备可用资源的条件下，同时决定客户端与辅助节点的分配以及聚合所需的通信中继。作者对上述问题进行了建模，并采用多项式时间近似算法求解。在多种网络拓扑和参数设置下的数值评估表明，所提算法能够取得接近最优的性能，次优性不超过9%，并且明显优于基线方法。

---

## 762. Sensor reactivity and generalization limits in mouth-near MOX recordings for emotion recognition

**arXiv ID:** 2612.24830 | [PDF](https://arxiv.org/pdf/2612.24830v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction` `Classification` `Recognition` `Anomaly Detection` `Time Series` `Biomedical Data`

本研究考察了口鼻附近的金属氧化物（MOX）气体传感器能否支持基于呼吸的可泛化情绪识别，旨在弥合已证实的传感器反应性与实际情感推断能力之间的空白。作者对"情感空气质量"（AAQ）数据集进行了重新分析，采用了技术性质量控制、固定时长的观测窗口、仅基于训练折的预处理，以及在参与者与影片刺激两个维度上的交叉验证；在剔除一次失败的头戴设备录音后，22名参与者贡献了264个情绪视频试次和176项呼吸任务。带有挥发性有机化合物（VOC）标签的通道在指令性闭气期间表现出一致的未滤波反应；对于初始呼吸和呼气前（pre-strip）呼吸任务，头戴设备减桌面设备的配对反应中位数为-3.41 ADC计数，描述性的95%参与者自助法区间为-4.89至-1.87，而吹气条（breath-strip）给药条件下的基线偏移大于对照条件。然而，一个参照性的随机森林模型对未见过的参与者仅取得29.9%的四类平衡准确率，对参与者与影片均未见过的条件仅为26.5%，而名义随机水平为25%；连续唤醒度和效价的预测也未能令人信服地优于简单的训练集基线；值得注意的是，当影片在训练集与测试集之间共享时，仅凭片段时长即可完美分类刺激类别，凸显了一种泄漏性混杂因素。研究结果证实了与任务相关的传感器反应性，但大幅限制了关于可泛化情感预测的主张；作者指出，这些发现既未确立纯粹的呼吸来源，也未排除微弱的情感相关效应，并得出结论：需要独立的生理学与化学参照、更多样的刺激材料，以及与预期应用相匹配的验证方案，才能确立情感特异性。

---

## 763. Coefficient-Specific Communication Trees for Consensus ADMM in Decentralized Imaging

**arXiv ID:** 2612.24824 | [PDF](https://arxiv.org/pdf/2612.24824v1)

**作者:** Priyanka Sinha `[一作]` (University of Maryland, Baltimore County), Eric de Sturler `[通讯]` (Virginia Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Image`

本工作研究了分布式孔径成像中去中心化一致性ADMM的通信开销问题：空间上相互分离的传感器通过结合空间频率采样与空间灵敏度增益的线性测量对同一场景进行观测，并仅通过邻居节点间的一致性协作，同时将原始测量数据保留在本地。传统实现方式在单一共享生成树上交换全部图像系数，这迫使由位于被省略物理链路附近的传感器所测得的系数必须绕经多跳路径传输。所提出的方法为每个系数分别指派一棵最短路径生成树，在不增加每次迭代4n(N-1)个实标量载荷的前提下消除了这些绕行路径。当重构问题可在各标量系数之间解耦、且每个系数仅由单个传感器测量时，作者在树结构上、子树曲率惩罚规则下推导出了过松弛ADMM的精确逐节点误差轨迹，并证明采用Peaceman–Rachford松弛（ω=2）的最短路径生成树在所有支撑集、惩罚项与松弛参数组合下均能达到精确的最小标量通信量。对于重叠且相互耦合的感知算子，作者可在多项式时间内由本地感知剖面构造出系数专属生成树，同时在节点更新中保留精确算子。在300组仿真的分布式雷达配置中，所提出的生成树相较于经过调优的标量惩罚公共图，平均减少约50%的标量通信量，并在85%的对比中优于采用逐边、逐系数优化惩罚的公共图。

---

## 764. Unlimited SVG Works: Trace On - Projection of Visual Worlds into SVG-Anything

**arXiv ID:** 2612.24780 | [PDF](https://arxiv.org/pdf/2612.24780v1)

**作者:** Fanfan Liu `[一作]`, YY `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Object Detection` `Segmentation` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Mixture of Experts` `Reinforcement Learning` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文提出了Unlimited SVG，一个拥有30亿总参数、0.5亿激活参数的混合专家（Mixture-of-Experts）模型，旨在将复杂视觉场景投射为结构化的SVG表示。该方法聚焦于两项核心能力：细粒度视觉感知，即使在拥挤场景中也能准确定位形状、颜色、文本和细线等视觉元素；以及显式视觉逻辑，将这些元素组织为可解释的图元与组合图层，并赋予其显式属性和空间关系。为培养这些能力，作者采用了一种质量引导的递归改进框架，融合了基于渲染的验证、正负反馈学习以及强化学习。作者还发布了Unlimited SVG Bench基准，涵盖15个视觉类别的500张图像和22,796个细粒度评测问题。在该基准上，Unlimited SVG取得68.6的总体得分，优于Claude Opus 5.5（46.6）和Qwen4 Max（45.8），但低于GPT-6.2 Astra（77.7）和Gemini 4 Carbon（76.4）。

---

## 765. A counterexample to the conjectured optimality of Gaussian Han-Kobayashi coding

**arXiv ID:** 2612.24778 | [PDF](https://arxiv.org/pdf/2612.24778v1)

**作者:** Robin Wydaeghe `[一作]` `[通讯]` (Ghent University), Robin Wydaeghe (Ghent University)

**关键词:** `Information Theory`

本文证明了高斯Han-Kobayashi编码在双侧高斯干扰信道上并不总能达到和容量，为该方案最优性的猜想提供了一个具体的反例。作者允许采用编码时间共享和功率控制，在其构造的示例中，发送方在约0.44%的信道使用中使用非高斯输入，从而获得了比任何高斯Han-Kobayashi和速率至少高出4.921×10⁻¹⁵纳特/信道使用的和速率。该结果的形式化证明已在Lean证明助手中得到验证。

---

## 766. How Communication Resource Disparities Hinder Cooperation and Coordination among Autonomous LLM Agents

**arXiv ID:** 2612.24761 | [PDF](https://arxiv.org/pdf/2612.24761v1)

**作者:** Keita Nishimoto `[一作]` `[通讯]` (Meiji University), Keita Nishimoto (Meiji University)

**关键词:** `Multiagent Systems` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text`

多智能体系统日益依赖大语言模型作为自主智能体的决策核心，而这些智能体必须通过通信协作完成任务，由此引出一个问题：在计算与通信资源受限且分配不均（而非通常假设的充裕且公平）的现实环境中，此类智能体能否顺利建立合作关系。作者特别聚焦于通信资源差异，提出了一个"带通信延迟的迭代博弈"框架，用于刻画智能体面临不平等延迟的情形，并假设自主的大语言模型智能体可能发现并利用这些差异，从资源受限的智能体身上获取优势，从而阻碍合作。通过在包括囚徒困境在内的多种博弈情境下对大语言模型智能体进行模拟，实验表明在特定条件下，延迟不对称会增强低延迟智能体利用高延迟智能体的倾向。研究结果凸显了整合两个长期被割裂研究的方向之必要性——一方面是基础设施的资源约束与差异，另一方面是自主智能体之间合作的形成与维持机制——并为未来研究指明了新的方向。

---

## 767. Unlocking the Embedding Potential of MLLMs through Causal Reasoning

**arXiv ID:** 2612.24726 | [PDF](https://arxiv.org/pdf/2612.24726v1)

**作者:** Hang Cheng `[一作]` (Xingchen AGI Lab, China Telecom Artificial Intelligence Technology (Beijing) Co., Ltd), Hao Sun `[通讯]` (Xingchen AGI Lab, China Telecom Artificial Intelligence Technology (Beijing) Co., Ltd)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Chain-of-Thought` `Vision Language Model` `Contrastive Learning` `Multimodality` `Image` `Text` `Benchmark`

推理增强型多模态嵌入将思维链引入多模态编码以提升嵌入质量，但某一推理步骤在语义上的合理性并不能保证带来增量式的判别效用，这使得关键推演与冗余铺陈难以区分；而轨迹级监督对所有步骤进行整体强化，导致推理步骤筛选与词元级更新同表示效用之间对齐薄弱。针对这些问题，作者提出 Causal-R1，一个以因果干预为引导、将思维链精炼与细粒度信用分配相连接的框架。该方法在两个层面上运作：在步骤层面，通过注意力掩蔽度量正向对齐度的变化，以指导剪除低效用推理步骤，并借助受约束的局部重写与全链重编码构建简洁监督，同时控制效用损失；在词元层面，对最终嵌入施加扰动并将正向对齐信号反向回溯以估计词元级敏感度，生成基于依赖关系的归因分数，在保留检索奖励所提供优化方向的同时重新分配序列级优势，并依据词元重要性调节更新强度。在 MMEB-V2 和 MRMR 上的实验表明，该方法在提升表示质量的同时缩短了推理链并降低了推理延迟。

---

## 768. Mind the Cache: Agentic KV Memory Control for World Action Models

**arXiv ID:** 2612.24836 | [PDF](https://arxiv.org/pdf/2612.24836v1)

**作者:** Junyan Wang `[一作]` (Adelaide University), Dong Gong `[通讯]` (University of New South Wales)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Agentic AI` `Vision Language Model` `World Model` `Image` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

能够联合预测未来视频与动作的世界动作模型（WAM）通常仅依据当前观测或短时历史进行决策，这对于记忆依赖型操作任务而言并不充分——在这类任务中，与后续步骤相关的信息在真正需要之前就已从视野中消失。现有的记忆增强型WAM通过学习维护并推理来自演示的过去帧记忆来实现记忆能力，而基于智能体的方法则将推理交由外部智能体完成，由智能体通过语言、点位或边界框与策略进行通信；然而，策略无法仅凭此类指令可靠地恢复精细的视觉细节（例如先前所持物体的精确位姿）。为弥合智能体推理与WAM执行之间的鸿沟，作者提出了AMiND方法：视觉-语言模型智能体在每个动作块之前通过写入结构化工作记忆来直接控制WAM原生的键值（KV）缓存，该工作记忆由三部分构成——以文本编码为KV形式的任务进度、以WAM自身KV表示存储的过去帧关键帧，以及作用于当前帧KV的空间区域标记。智能体维护基于文本的长期任务状态，通过将任务模式（schema）进行落地来决策需要记住什么，并通过验证步骤是否成功来决策何时更新，从而使动作专家能够像读取当前观测一样，通过其自身的注意力机制自然地读取智能体的推理结果。AMiND在RMBench上取得95.8%的平均成功率，在RoboTwin-MeM上取得92.1%的平均成功率。

---

## 769. Plann3r: Predicting Planning Costs Grounded in 3D

**arXiv ID:** 2612.24826 | [PDF](https://arxiv.org/pdf/2612.24826v1)

**作者:** Aditya Vadali `[一作]` (Hyderabad), Sourav Garg `[通讯]` (Hyderabad)

**关键词:** `Robotics` `Robotic Intelligence` `Depth Estimation` `Simultaneous Localization and Mapping` `Image`

本工作针对机器人导航中规划代价预测这一难题，提出了 Plann3r——一种基于三维信息的方法，可对任意给定图像集合在任意子目标像素条件下预测像素级规划代价（以测地距离表示）。作者指出，依赖精确三维地图进行基于占据栅格的规划代价计算的传统方法存在局限，而基于学习的方法则要么过拟合于场景布局（当使用到目标的距离作为代价时），要么缺乏几何理解能力（当使用图像间的时间距离时），并且现有方法大多只估计图像级的标量代价，其信息量不足以有效引导机器人。Plann3r 以两种形式被集成到名为 VGGT-Nav 的导航流程中：在离线建图与全局规划阶段，Plann3r 被迭代调用以生成子目标和参考图像的全局代价图；在执行阶段，Plann3r 同时进行定位与规划，生成可直接用于条件化学习式控制策略的局部代价图。作者报告称，在一个已有的先验遍历式导航基准上，Plann3r 与 VGGT-Nav 在规划任务和导航任务上分别大幅优于基线方法，并进一步展示了真实世界中的仿真到现实部署。代码、模型与演示均已公开发布。

---

## 770. Identifying Embodiment Gaps as Context for Cross-Embodiment Robotic Policy Learning

**arXiv ID:** 2612.24804 | [PDF](https://arxiv.org/pdf/2612.24804v1)

**作者:** Zhaolong Shen `[一作]` (Beihang University), Quan Quan `[通讯]` (Beihang University)

**关键词:** `Robotics` `Robotic Intelligence` `Domain Adaptation` `Representation Learning` `Vision-Language-Action Model` `Multimodality` `Image` `Sequential` `Benchmark`

从多种机器人收集的操作演示可以为学习跨具身操作策略提供互补的任务知识，然而这些知识与依赖于具体具身的观测和动力学特性相互纠缠，即使采用统一的动作表示也会阻碍其在不同系统间的迁移。为解决这一问题，作者提出了INSIDE（面向具身适配的上下文学习结合系统辨识，IN-context learning with System IDentification for Embodiment adaptation），这是一种受系统辨识启发的方法，它通过将实测运动作为共同参考，从机器人交互中推断系统信息，把指令—响应关系以及运动—图像关系编码为互补的动力学上下文和观测上下文，并以此对共享的生成式策略进行条件调制，从而使动作生成能够考虑各系统特有的观测与动力学特性。作者构建了一个跨具身仿真基准，涵盖五种机器人具身形态及多种观测与动力学配置，在其中，INSIDE在混合具身评测中于三个训练随机种子上取得了52.0%的平均成功率，而所评测的最强基线仅为40.0%。在三个双臂真实平台上的实验中，与使用相同演示数据进行混合训练相比，INSIDE将平均成功率从42.6%提升至60.7%。进一步实验表明，该方法可迁移至未见过的配置和任务—具身组合，并支持跨任务的上下文复用。

---

## 771. Don't Restart the Loop: Carrying State in Looped Diffusion Language Models

**arXiv ID:** 2612.24815 | [PDF](https://arxiv.org/pdf/2612.24815v1)

**作者:** Emmanouil Angelis `[一作]` (Helmholtz AI), Stefan Bauer `[通讯]` (Helmholtz AI)

**关键词:** `Artificial Intelligence` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Text`

本文研究了如何缓解循环扩散语言模型中的一个关键瓶颈。该类模型将掩码扩散与循环Transformer相结合，并沿两个维度进行迭代——去噪步数以及每一步内部的循环迭代次数——而在标准形式中，这两个维度都会丢弃有用的状态信息：去噪步之间仅传递部分去掩码的序列，而最终隐藏状态、掩码位置上的预测以及循环状态均被丢弃。作者提出了两种称为"携带"（carries）的机制来解决这一问题：水平携带，即跨去噪步向前传递最终隐藏状态或预测（此前已在非循环模型中提出），以及垂直携带，即从上一循环结束处初始化下一步的循环。为了在具有挑战性的生成任务上评估这些机制，作者首先在标准语言建模任务中从零开始训练了规模最高达13亿参数的循环与非循环模型进行对比，发现循环能够提升似然以及所有下游任务的表现，其中在数学和推理任务上的增益最大。结果表明，水平携带在使用较多去噪步数时可提升生成质量，而垂直携带则使模型能够以更少的循环迭代次数达到相当的生成质量；当两者结合使用时，在无条件生成以及GSM8K等数学推理基准上，模型能以更低的每去噪步成本取得最佳质量。

---

## 772. Dynamic Asynchronous Controller for Integrated Photonic Networks: Introducing CLAP

**arXiv ID:** 2612.24792 | [PDF](https://arxiv.org/pdf/2612.24792v1)

**作者:** Felipe Gohring de Magalhaes `[一作]` `[通讯]` (Polytechnique Montreal), Felipe Gohring de Magalhaes (Polytechnique Montreal)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Physics Related`

随着芯片多处理器核心数量的不断增长，传统电学片上网络在能效、带宽和可扩展性方面面临局限，而光学集成网络虽然具有高带宽、低能耗和原生广播支持等优势，其有效性却往往受制于控制平面的时延与复杂性，尤其是在大规模系统中。为解决这一问题，本文提出了CLAP，一种完全去中心化的异步控制机制，它采用基于click元件的模块化无时钟架构，无需全局同步即可实现低时延、可扩展的路由。作者报告的仿真与综合结果证实了CLAP的高性能与低开销，表明其在各种网络规模下均适用于高性能光学集成网络。

---

## 773. Hogwild Hartigan k-means Clustering

**arXiv ID:** 2612.24756 | [PDF](https://arxiv.org/pdf/2612.24756v1)

**作者:** Adar Pfeffer `[一作]` (Brandeis University), Roy R. Lederman `[通讯]` (Yale University)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization`

聚类是统计学与数据科学中的一项基础操作，近期研究表明，在高维、高噪声的情形下，被广泛使用的 Lloyd 算法大概率无法改善其初始划分。Hartigan 算法是一种可避免这一病态问题的贪心替代方案，但与 Lloyd 算法不同，它必须逐样本迭代，因而无法实现批量更新的并行化。本文研究了能否将 Hartigan 的重分配准则同时应用于多个样本以利用这种并行性，并指出这类批量迭代并不具备 Lloyd 算法或 Hartigan 原始算法的单调性保证，而且将重分配准则一次性应用于全部样本在实验上容易出现多种失效情形。作者提出了 Hogwild Hartigan，该方法将 Hartigan 的重分配准则应用于小批量（mini-batch）而非同时应用于全部样本。在合成实验中，经 GPU 并行化的 Hogwild Hartigan 所取得的归一化互信息与 Hartigan 算法的 CPU 基线相当，而在计算密集的情形下运行时间可获得约 100 倍的加速。

---

## 774. Organizing an Educational Space Hackathon with an Analog Astronaut Crew

**arXiv ID:** 2612.24823 | [PDF](https://arxiv.org/pdf/2612.24823v1)

**作者:** Wieslaw Kopec `[一作]` (Polish-Japanese Academy of Information Technology), Rafał Masłyk `[通讯]` (Polish-Japanese Academy of Information Technology)

**关键词:** `Human-Computer Interaction`

本文以一场太空主题教育黑客松的组织为例开展案例研究，该活动汇聚了众多专家，他们分享了自身作为模拟航天员的经历。组织者着重强调了航天乘组的跨学科特性，并致力于发现与招募那些通常不会参加短期竞赛的优秀学生，其目标在于启动具有长期发展潜力、并有望在快速成长的航天领域中成就未来职业的项目。黑客松的成果成果揭示了居住乘组所面临的若干基本问题，并指明了可能的解决方向。作者还就如何组织有专家参与的科研主题黑客松提出了实践性建议。

---

## 775. From Task Taxonomies to Questions with Ground Truth

**arXiv ID:** 2612.24802 | [PDF](https://arxiv.org/pdf/2612.24802v1)

**作者:** Roxana Bujack `[一作]` (Los Alamos National Laboratory), Christian Heine `[通讯]` (Leipzig University)

**关键词:** `Human-Computer Interaction` `Data Synthesis` `Benchmark` `Image`

本文针对如何自动评估生成的可视化是否传达了理解所需信息这一难题，提出了一种可扩展的问题生成方法，并附带真值答案。作者从可视化分类体系中收集任务族，发现许多任务遵循一个反复出现的四阶段结构：操作、选择、聚合与行动。这些阶段被形式化为具有数学定义的算子，当其输入与输出相互兼容时即可组合，且每个算子都绑定到一个可执行函数，从而能够针对任意组合确定性地计算出正确答案。作为概念验证，作者构建了面向二维标量颜色映射的 Scalar Task Studio，它支持 462 种兼容的阶段组合，并可导出图像、提示词、参数以及计算得到的参考答案。对于十二种输入和十三种颜色映射，其名义参数空间涵盖高达 9.13×10^18 种完全离散的设置，此外还有涉及连续阈值的更多任务族。

---

## 776. Codes from $n$-adic Matrices: Structure and Operations

**arXiv ID:** 2612.24801 | [PDF](https://arxiv.org/pdf/2612.24801v1)

**作者:** Anthony Gómez-Fonseca `[一作]` (University of South Florida), Tefjol Pllaha `[通讯]` (University of South Florida)

**关键词:** `Information Theory`

许多重要的纠错码族，包括低密度奇偶校验（LDPC）码和量子CSS码，都可以用二元矩阵来描述，而具有附加结构的矩阵能够实现紧凑的码表示、便于编解码算法的设计并有助于码的分析。本文通过建立n-adic矩阵及n-adic置换矩阵的结构性质，推进了对n-adic矩阵及其相关码的研究，这些性质包括它们在乘法下的块循环行为、借助傅里叶方法给出的秩刻画、正交性条件以及可逆性判据，所有这些性质都依赖于签名行（signature rows）的行为。作者推导了相关 Tanner 图围长的界，围长是迭代译码算法能否成功的一个关键参数。文中定义了新的码构造方法，避免了已有工作所要求的交换性，从而产生了新的线性码和新的量子码。此外，还给出了一种在该设定下利用签名行进行矩阵乘法的算法。

---

## 777. Dissecting Selective Control of Factual Attributes in Vision Language Models

**arXiv ID:** 2612.24796 | [PDF](https://arxiv.org/pdf/2612.24796v1)

**作者:** Shaveen Silva `[一作]` (University of Moratuwa), Sandareka Wickramanayake `[通讯]` (University of Moratuwa)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Representation Learning` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

视觉—语言模型能够回忆视觉所呈现实体的事实属性，但这些属性在其内部表征中如何组织仍不明确。本工作通过解耦（disentanglement）来研究这种组织方式——即某一属性能否独立于该实体的其他属性而被单独控制——并提出了VADIS，一个诊断性基准，它通过考察干预是否改变目标属性、是否保留其他属性、以及是否保留模型对原始实体的识别来评估可解释性方法。在一系列方法中，分布式对齐（DAS）表现最佳，其选择性控制能力在较浅层中逐步上升，并在各属性上于中等深度处达到峰值。对属性富集程度的独立测量表明，一旦富集趋于饱和，解耦程度即达到峰值，这说明属性在被写入表征之后才变得可分别控制。此外，在视觉实体与文本实体上分别训练的DAS子空间可跨模态迁移，其效果高于针对特定路径的随机基线，但低于原生性能，平均因果保留率为24%，这表明支持选择性控制的子空间在图像与文本模态之间部分共享。

---

## 778. Reducing Photonic Accelerator Reprogramming by Aligning Consecutive Matrix Decompositions

**arXiv ID:** 2612.24764 | [PDF](https://arxiv.org/pdf/2612.24764v1)

**作者:** Ali Suvizi `[一作]` (George Washington University), Guru Venkataramani `[通讯]` (George Washington University)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Physics Related`

基于马赫-曾德尔干涉仪网格的光子加速器能够在纳秒级时间内完成矩阵-向量乘法，但在无线MIMO和雷达信号处理等目标矩阵频繁变化的应用中，通过有限数量的电驱动器对数百个热光相移器重新编程的开销往往会主导执行时间。作者观察到，当奇异值出现重复时，同一矩阵的等价分解可以产生不同的相移器设置，因此独立地选择每个分解会导致大量重编程，即使相邻矩阵仅有微小差异也是如此。为解决这一问题，他们提出了MeshAlign——一种编译算法，通过对相邻的奇异值分解施加闭式变换对其进行对齐，在无需任何硬件改动、且将目标矩阵保持到数值精度的前提下，同时减少相移器更新的次数和幅度。评估工作使用结构仿真工具包（Structural Simulation Toolkit）中扩展的惠普实验室BYOD模拟器，在由DeepMIMO生成的128个连续MIMO信道矩阵上进行；与采用固定约定的标准SVD相比，MeshAlign将每个矩阵平均更新的相移器数量从403个降至219个（总数为512个），并将总相移量削减了90.8%。在使用16个和128个编程驱动器时，MeshAlign分别实现了4.46倍和1.55倍的执行加速，并分别将建模的光子端能耗降低了77.8%和36.0%。

---

## 779. Anneal: Hand Pose, Camera Trajectory, and Action Language from a Single World Model for Egocentric Video

**arXiv ID:** 2612.24835 | [PDF](https://arxiv.org/pdf/2612.24835v1)

**作者:** Pingxin Ku `[一作]` (Tongji University), Xinlei Yi `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Robotic Intelligence` `Computational Efficiency` `Data-Centric Learning` `Object Detection` `Object Tracking` `Generation` `Transformer` `World Model` `Mixture of Experts` `Vision Language Model` `Simultaneous Localization and Mapping` `Video` `Text` `Multimodality` `Sequential` `Benchmark`

本工作聚焦于将原始第一人称（egocentric）RGB 视频转化为帧对齐的灵巧机器人操作监督信号的难题，该任务要求在同一时间轴上同时获得双手与头部相机的度量尺度三维位姿，并配以逐手的动作语言描述。作者指出，现有的多模型流水线（将独立的检测器、SLAM、深度估计器与视觉语言模型串联起来）会因级联而产生遮挡丢失累积、尺度漂移以及跨模态不同步等问题。为此，他们提出了 Anneal——一个统一的第一人称视频标注器，其构建方式是对单一冻结的 Cosmos 3 Mixture-of-Transformers 世界模型进行参数高效适配，从而从单目及同步双目 RGB 流中同时预测动作语言、双手三维位姿和度量尺度的头部相机轨迹。该系统在单次前向传播中处理视频片段，将 152 亿参数的骨干网络摊薄至单块 GPU 上每 16 秒片段耗时 6.7 秒，并利用双向时序上下文与预训练世界先验实现隐式遮挡补全，无需任何手部检测器；其中一个生成塔在相机内参条件下回归连续的三维手部骨架与度量尺度相机运动，另一个理解塔则输出无时间戳的宏观活动，并与双槽位的逐手时间线交错排列。在 ARCTIC、HOT3D 和 EgoStandard 基准上，Anneal 的手部帧准确率分别达到 1.000、0.992 和 1.000，惩罚性三维位姿误差（MP-p）分别为 15.33、15.22 和 9.19 毫米，并借助轻量的 KLT 束调整获得原生度量尺度相机轨迹，其弧长比为 0.941 和 0.987，平移相对位姿误差为 14.4 和 13.3 毫米。在新提出的 AnnealBench（49 个第一人称操作片段）上，Anneal 综合得分为 69.33，较未经适配的 Cosmos 3 提升 7.47，接近 GPT-6.3 Astra 的 72.39，且过渡精度最高达 0.820。此外，将训练数据扩展至 20,000 小时后，腕部误差降低 61%（由 57.9 毫米降至 22.5 毫米），手指误差降低 48%（由 12.7 毫米降至 6.6 毫米），并呈现对数线性趋势且尚未出现饱和。

---

## 780. FROG: A Field Report on Odometer & Gyroscope Odometry for Automotive Applications

**arXiv ID:** 2612.24759 | [PDF](https://arxiv.org/pdf/2612.24759v1)

**作者:** Cedric Le Gentil `[一作]` (Autonomous Space Robotics Lab, Robotics Institute at University of Toronto's Institute for Aerospace Studies), Timothy D. Barfoot `[通讯]` (Autonomous Space Robotics Lab, Robotics Institute at University of Toronto's Institute for Aerospace Studies)

**关键词:** `Robotics` `Autonomous Driving` `Pose Estimation` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Point Cloud` `Time Series` `Sequential`

本领域报告对轮式里程计通常被描述为不准确、不可靠这一普遍看法提出质疑，并通过事实分析考察了里程计-陀螺仪（OG）里程计的性能。这是一种简单的基于轮式的状态估计方法，将固定朝向车轮上单个编码器提供的前向位移与三轴陀螺仪提供的角速度相融合，以估计SE(3)轨迹。作者利用超过1000公里的汽车数据证明，在仅需简单标定的情况下，OG里程计的平均相对平移误差为0.39%，以可忽略的计算开销优于多种最先进的激光雷达（惯性）里程计框架；该标定在不同环境和不同年份间均保持有效，且只要能在车辆停车时估计偏置，低成本MEMS陀螺仪相比高端陀螺仪仅使精度略有下降。当集成到两个激光雷达定位流程中时，OG里程计可在保持厘米级精度的同时替代激光雷达里程计用于定位与建图。作者还在故意违反无滑条件的场景下测试了OG里程计，即在积雪覆盖的路面上漂移驾驶汽车，发现虽然打滑会显著降低里程计本身的质量，但只要频繁进行地图配准且不将里程计作为强先验，定位仍然保持准确。为减轻打滑影响，作者进一步提出了里程计-陀螺仪-加速度计（OGA）里程计，这是一种轻量级滑动窗口估计器，通过鲁棒损失函数将编码器与加速度计融合，在打滑条件下显著提升了里程计性能。

---

## 781. FAVOR: Robust Audio-Visual 4D Face Reconstruction Under Occlusion

**arXiv ID:** 2612.24746 | [PDF](https://arxiv.org/pdf/2612.24746v1)

**作者:** Angeliki Tsinouka `[一作]` (Hellenic Robotics Center of Excellence, Athena Research Center), Panagiotis P. Filntisis `[通讯]` (Hellenic Robotics Center of Excellence, Athena Research Center)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Data-Centric Learning` `Transformer` `Video` `Audio` `Multimodality` `Mesh` `Benchmark`

本文研究了真实场景下从单目视频进行三维人脸重建所面临的挑战——在这类场景中人脸区域常被手部、麦克风或其他物体遮挡；作者指出，仅依赖视觉的方法在此类条件下性能会显著下降，而基于音频的方法虽能捕捉发音动作却缺乏几何保真度。为此，作者提出了FAVOR，一个用于遮挡条件下鲁棒单目四维人脸重建的音视频框架，该框架融合跨模态注意力机制，利用视觉线索聚合邻近的声学特征，并设计了Soft-DTW损失以降低预测与目标之间微小局部时间偏移带来的敏感性；训练过程中还采用模态丢弃（modality dropout）与合成遮挡增强进一步提升鲁棒性。作者同时提出了两个面向遮挡的基准数据集：FAVOR-bench，据称为首个包含真实物理遮挡的说话人脸视频及对应逐帧三维参考网格的基准；以及VOCASET-occl，该基准在VOCASET数据集基础上加入了逼真的合成遮挡。实验表明，FAVOR在定量指标和感知偏好两方面均优于当前最先进的音视频方法与纯视觉方法。

---

## 782. Minimum-Cost Observation Selection with Reusable Boundary Summaries

**arXiv ID:** 2612.24721 | [PDF](https://arxiv.org/pdf/2612.24721v1)

**作者:** Xin Zhang `[一作]` (Texas Tech University), Victor S. Sheng `[通讯]` (Texas Tech University)

**关键词:** `Logic in Computer Science` `Optimization` `Computational Efficiency`

本文研究的是以最小代价选择程序分析测量点（如事务字段、存储值或跟踪事件）的问题，要求所选观测值能够在所有可能场景（即未知输入的相容赋值）下唯一确定一个布尔分析结果。其核心难点在于场景数量可能呈指数级增长，使得朴素的加权集合命中（hitting set）形式化描述难以处理。作者利用有限域约束编码与树分解构造出一种树结构的有限状态表示，并在该树上实施动态规划。在树的每个结点上维护一张以"边界状态之间不可被所选观测值区分的等价关系"为索引的表格；两个部分选择在任何上下文中可互换，当且仅当它们诱导出相同的关系，且当某一表项所对应的关系更小且代价不更高时，该表项可被安全剪枝。作者证明：在显式树上，带预算的选择问题是 NP 完全的；在电路上则是 Σ₂^P 完全的；并且对于宽度为 t 的布尔编码，算法运行时间为 2^(2^O(t)) 乘以多项式因子——若将其改进为 2^(2^o(t))，则意味着 3-SAT 可在 2^((n+m)^o(1)) 时间内求解。在全部 40,590 个测试选择上，其实现结果与穷举枚举完全一致。

---

## 783. How Do Large Language and Vision-Language Models Pack a Box? Evaluating AI Models for Grocery Packing Sequences

**arXiv ID:** 2612.24717 | [PDF](https://arxiv.org/pdf/2612.24717v1)

**作者:** Nuno Ferreira Duarte `[一作]` (Instituto Superior Técnico, Universidade de Lisboa), Jose Santos-Victor `[通讯]` (Instituto Superior Técnico, Universidade de Lisboa)

**关键词:** `Robotics` `Benchmark` `Safty and Privacy` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Sequential`

本文评估了来自三大人工智能供应商——OpenAI GPT、Google Gemini 和 Anthropic Claude——的大语言模型与视觉语言模型在杂货装袋任务中生成类人装袋序列的能力。该任务虽是一项简单的日常活动，却需要基于人类隐性偏好进行决策。作者针对三种提示模态对模型输出进行了基准测试：纯文本（无序的杂货物品列表）、纯图像（物品与箱子的俯视图）以及图文结合条件。他们分析了模型倾向于最先和最后放置哪些物品、所生成序列与人类偏好的吻合程度，以及在未明确提供物品清单时模型产生不存在物品幻觉的程度。研究识别出三个贯穿性发现：前沿模型在全局层面部分复现了人类的装袋启发式策略，但在序列边界处表现出系统性失误；视觉输入能够提升能力较强模型的表现，却会显著降低较弱模型的表现，由此揭示出一种能力不对称性，这对稳健部署具有启示意义；输出可靠性与排序质量是相互独立的维度，在真实场景集成中必须对二者同时加以评估。作者认为，尽管大语言模型和视觉语言模型为人形系统中的隐式任务规划提供了有前景的基础，但约束机制的执行与人类监督对于物理安全仍然不可或缺。

---

## 784. LadderTox: Selective Context Acquisition for Data-Minimizing Inference in AI-Assisted Moderation

**arXiv ID:** 2612.24710 | [PDF](https://arxiv.org/pdf/2612.24710v1)

**作者:** Yining Wang `[一作]` (GESIS), Erik Cambria `[通讯]` (Nanyang Technological University)

**关键词:** `Computation and Language` `Classification` `Safty and Privacy` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Image` `Video` `Multimodality` `Benchmark`

视频分享平台面临内容审核难题，因为评论的含义往往取决于其所属的父视频，然而为每一次决策都提供额外上下文会增加待处理的用户生成内容数量，却未必能持续提高与人类判断的一致性。本文将上下文依赖的审核问题形式化为一个选择性上下文获取问题，涵盖三个嵌套的证据层级——仅有评论文本、文本加父视频元数据、以及文本加元数据再加缩略图——并推出了基准数据集LadderTox，其中包含2,600条YouTube评论、15,900条人工判断以及来自五个开放权重多模态模型的39,000条回复。本文开发了两种路由方法：价值路由器（Value Router）从个体人工标注中学习额外上下文何时能够提升一致性；同行分歧门控（Peer Disagreement Gate）则利用第二个模型来引导证据获取，但不负责确定最终标签。结果表明，父视频上下文会在两个方向上改变人类判断，并可能推翻此前的解读；元数据在全部五个模型上都提升了与人类判断的一致性，而缩略图对部分模型有益、对另一些模型则有害；在留出样本上，价值路由器比学习得到的基线路由器提升了一致性0.78个百分点，同时减少了元数据获取量和平均模型调用次数，同行分歧门控相比在审核模型报告模糊时才获取上下文的基线提升了一致性3.60个百分点，尽管它需要更多的上下文信息和模型调用。这些发现确立了选择性上下文获取作为具有证据感知、数据最小化和可审计特性的AI辅助审核的基础。

---

## 785. HROD: Hazard-Relevant Out-of-Distribution Detection via Semantic Variable Selection

**arXiv ID:** 2612.24829 | [PDF](https://arxiv.org/pdf/2612.24829v1)

**作者:** Ryota Ozaki `[一作]` (Georgia Institute of Technology), Shreyas Kousik `[通讯]` (Georgia Institute of Technology)

**关键词:** `Robotics` `Anomaly Detection` `Robotic Intelligence` `Safty and Privacy` `Vision Language Model` `Multimodality`

传统的分布外（OOD）检测器在安全专家数据上训练后，会将任何偏离专家分布的情况都标记出来，其中包括与物理安全无关的偏差，从而导致机器人系统出现不必要的干预。本文提出了一个框架，该框架利用视觉-语言模型（VLM）来识别任务相关的危险，并选择监测这些危险所需的小型观测变量子集，从而优先检测与危险相关的分布外情况。对于每一个识别出的危险，在所选的观测子空间中基于安全专家轨迹构建一个k近邻OOD检测器，并利用保形预测（conformal prediction）对其阈值进行校准，从而在机器人运行于专家数据分布范围内时提供统计保证以限制误报。视觉-语言模型仅在离线阶段使用，避免了在线推理带来的延迟。在推土机散料推运、挖掘机装载和轮式装载机搬运任务的仿真评估中，所提出的检测器能够优先检测与物理危险相关的分布外情况，同时减少了对仅局限于与危险无关变量上的分布外情况的报警。

---

## 786. Confidence-Routed Cascades From Encoders to Large Language Models for Fast Detection of Unsafe and Jailbreak Prompts

**arXiv ID:** 2612.24715 | [PDF](https://arxiv.org/pdf/2612.24715v1)

**作者:** Abdulazeez Mohammed `[一作]` (Karabuk University), Ammar Mohammed `[通讯]` (Karabuk University)

**关键词:** `Cryptography and Security` `Classification` `Computational Efficiency` `Adversarial Attack` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文研究了如何为大语言模型聊天机器人构建护栏，在拦截有害请求与越狱攻击的同时，避免对安全提示的不必要拒绝，并将额外延迟降至最低，从而应对轻量级分类器（速度快但在分布偏移下脆弱）与基于大模型的防护（更鲁棒但速度慢且按调用计费）之间的权衡。作者提出了一种两阶段级联方案：由在ToxicChat上微调的编码器UltraBERT-150M在本地为每条提示打分，仅将置信度最低的提示转发给远程部署的闭源决策模型JEV。他们对级联系统的误差、延迟与成本进行了形式化分析，证明了基于验证集分位数进行路由对校准过程具有不变性；级联系统在某一指标上优于单个组件，当且仅当它恰好将出错区域转发出去；以及转发预算决定了由哪个模型设定尾部延迟。在10%的验证预算下，级联系统将约8%的ToxicChat测试提示发送至JEV，F1分数达到83.5（单编码器）和84.8（集成），显著高于单独使用UltraBERT（79.8），并达到或超过单独使用JEV（81.0）的水平；值得注意的是，在JEV调用次数相同的随机路由下F1几乎没有变化（79.9），表明性能提升源于置信度信号本身，而非单纯咨询JEV。平均延迟从每条提示256.7毫秒降至38.7毫秒，降低了6.6倍。在涵盖五种攻击方法的1,097条JailbreakBench攻击提示上，仅使用编码器只能检测出61.3%，而在无需重新调参的情况下有43%被转发，检测率提升至83.2%–85.9%。作者指出，在域外场景中单独使用JEV仍更为准确，且剩余的漏检主要是编码器在对抗性后缀攻击上的高置信度错误，这构成了该方法的一个边界条件。

---

## 787. Smoke Before Fire: Sequential VLA Failure Detection for Timely Robot-Use Agent Intervention

**arXiv ID:** 2612.24820 | [PDF](https://arxiv.org/pdf/2612.24820v1)

**作者:** Guiyi Wu `[一作]` (Zhejiang University), Siyuan Xu `[通讯]` (The Chinese University of Hong Kong, Shenzhen)

**关键词:** `Robotics` `Anomaly Detection` `Robotic Intelligence` `Safty and Privacy` `Recurrent Neural Network` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Sequential` `Multimodality` `Benchmark`

本文研究了冻结的视觉-语言-动作（VLA）策略的早期失效检测问题，该问题对于上层机器人使用智能体（RUA）及时介入至关重要；作者指出，现有监控方法依赖单调累积或时变保形带，在未见任务上往往出现漂移或不稳定。作者提出了 ReSET（重置式序贯证据检验），一种基于序贯变点检测的轻量级因果监控器，它能够在持续异常时自然累积证据，并在瞬时误报后自动重置。ReSET 仅使用二元的回合级监督信号来追踪有序动作块（action-chunk）的演化，训练一个三分支相对序列模型，采用长度归一化的终端目标函数与超鞅正则化，并部署带常数阈值的自重置 Shiryaev-Roberts 递推，该阈值通过内部留一任务（leave-one-task-out）流程校准。在涵盖三种 VLA 与三个基准的七个数据组上进行的实验表明，每一折的单个 ReSET 模型在及时性与稳定性方面均优于强基线监控方法，且由此带来的及时 RUA 接管显著提升了报警回合上的闭环恢复能力。

---

## 788. Forgetting Is Affordable When Information Is Recoverable: Unbounded-Context Hybrid LLMs with $O(1)$ GPU Memory

**arXiv ID:** 2612.24831 | [PDF](https://arxiv.org/pdf/2612.24831v1)

**作者:** Yingming Mao `[一作]` (Xi'an Jiaotong University), Siyuan Feng `[通讯]` (Shanghai Innovation Institute)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Retrieval` `Recurrent Neural Network` `Transformer` `Large Language Model` `Reinforcement Learning` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

传统键值（KV）缓存的GPU显存占用随上下文长度线性增长，这促使我们开发了SpillKV——一种面向混合循环-注意力大语言模型的四层存储架构，其核心理念是：当信息可恢复时，遗忘便是可承受的。SpillKV通过将存储划分为四个层级，把GPU显存占用和每步缓存读取量约束在O(1)：近期词元（L0）、固定的循环摘要（L1）、经学习获得的逐字段落（L2），以及以主机文本形式镜像保存的完整转录（L3）。通过对内部缓存状态线索进行冻结预填充强化学习，模型学会区分哪些内容仍被记住、哪些已经遗忘或溢出，从而在事实信息位于GPU显存中时直接作答，否则检索L3并重新阅读相关片段，而无需重新计算前缀。在Qwen3.5-9B和Qwen3.6-35B-A3B上的评估表明，SpillKV在保持通用能力（五项基准平均分相当）的同时，能在数百万词元范围内保持遗忘的可恢复性：在9B模型上，它在平坦的GPU显存占用下实现了9组边界精确的4M召回中的8组（严格标准为5组），而16倍YaRN基线仅为9组中的1组；对于1M查询，其准确率可随事实数量从1条增至10,000条而在0%到100%之间自适应变化。此外，选择性记忆增强了长程智能体能力，使35B-A3B在LongMemEval上的得分较相匹配的滑动窗口智能体提升了一倍以上（在KV≤768时从20.5升至45.3，此时KV缓存规模比100K完整GQA KV约小130倍）。

---

## 789. Hidden Confidence: Certified LLM Judgment via Adaptive Representation Search

**arXiv ID:** 2612.24822 | [PDF](https://arxiv.org/pdf/2612.24822v1)

**作者:** Yanji He `[一作]` (The Hong Kong University of Science and Technology (Guangzhou)), Wei Wang `[通讯]` (The Hong Kong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Classification` `Computational Efficiency` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文研究如何判定大语言模型给出的哪些评分可以在无需人工复核的情况下被接受，并指出在相近的置信水平下，部分评分与人工评分高度吻合，而另一些评分则存在显著偏差。所提出的方法——可认证自适应表示搜索（Certified Adaptive Representation Search，CARS）——利用冻结模型的隐藏状态训练若干预测器，以估计模型评分与人工评分之间的差距；每个预测器按预测误差从小到大对评分进行排序，审核者对每一批次中的一个随机样本进行打分。CARS 利用这些审核结果进行统计检验，在约束平均误差的前提下确定每个排序列表可以向下认证到何种程度，在每个列表首次检验失败处停止，并选取最大的通过分组。在五个基准上的评估中，每次审核覆盖 350 个源样本（5%）及其全部评分，在平均归一化绝对误差上限设为 0.30 的条件下，CARS 认证出超过该上限的任意分组的概率至多为 0.10。在 300 多次同分布的配对审核中，以输出词元熵作为排序信号时，未经审核而被接受的评分比例平均为 0.152；采用固定混合评分时为 0.246；采用 CARS 时为 0.407，即 CARS 的接受率是固定混合评分的 1.65 倍，是朴素 Bonferroni 校正基线（0.205）的 1.99 倍。在这些审核中，CARS 始终未超出误差上限。

---

## 790. TOPSPIN: A Domain-Specific Choreographic Language for Performance Analysis of Distributed Systems

**arXiv ID:** 2612.24808 | [PDF](https://arxiv.org/pdf/2612.24808v1)

**作者:** Steven Baldasty `[一作]` (University of Vermont), Joseph P. Near `[通讯]` (University of Vermont)

**关键词:** `Programming Languages` `Benchmark`

分布式系统因其具有概率性行为和异步并发性而难以进行性能分析，而现有的建模方法往往只针对狭类的性质、仅提供近似而非可靠的保证，或无法扩展到真实规模的系统。为克服这些局限，作者提出了TOPSPIN——一种概率式、异步的编舞式（choreographic）语言，专用于网络协议的建模与分析，其中信道分布（可由测量数据或模型推导得到）用于刻画参与者之间信道的延迟及其他特性。其分析流程先将相关的系统行为提取为一个概率项，随后借助三种概率推理后端之一——精确推理、蒙特卡洛采样或抽象解释器——计算出描述系统行为的完整分布。作者在先前工作的基准测试、来自分布式系统文献的案例研究以及两个隐蔽通信系统上对TOPSPIN进行了评估，结果表明该语言能够为许多实际的分布式系统检查重要的性能性质。

---

## 791. LACT: A Leakage-Audited Cloud Log Triage Protocol for UAV State-Estimation Anomaly and Reliability Logs

**arXiv ID:** 2612.24805 | [PDF](https://arxiv.org/pdf/2612.24805v1)

**作者:** Junhao Wei `[一作]` (Faculty of Applied Sciences, Macao Polytechnic University), Yapeng Wang `[通讯]` (Faculty of Applied Sciences, Macao Polytechnic University)

**关键词:** `Computer Science and Game Theory` `Anomaly Detection` `Data-Centric Learning` `Computational Efficiency` `Tabular` `Time Series` `Benchmark`

云服务日益依赖对无人机（UAV）遥测数据的采集与优先级排序，以支撑机队维护、任务保障和事件响应，但当相邻窗口或完整飞行日志跨越评估划分时，窗口级基准测试可能高估实际部署性能。本文提出LACT——一种经过泄漏审计的协议，它在严格的日志互斥划分下评估一个可审计的时序统计评分器，并将窗口级得分转换为云端飞行日志排序。作者揭示了泄漏问题的严重性：在一个历史本地缓存中，全部1,238个可用日志标识符均出现在每个分区里，使用同一紧凑的LightGBM模型时，AUPRC从泄漏划分下的0.6822降至严格重新划分后的0.5027。在五种严格划分下，LACT取得0.6592±0.0851的窗口AUPRC，与所评估的最强树模型基线在统计上相当；对窗口得分进行头尾聚合后，日志级AUPRC达到0.8020±0.1058，并在20%的审查预算内召回0.6340±0.0818的异常日志，相当于随机审查的3.15倍提升。在部署测试中，对来自机载Jetson Orin NX的209条留出日志进行五次重放，在保持离线审查集效果的同时，将p95负载从11.23 MB降至1.87 MB，p95局域网延迟从3.38秒降至0.84秒；另一项基于轨迹驱动的仿真估计，在每分钟240条日志、四个工作线程的条件下p95延迟为0.93秒，但作者指出该仿真估计并非生产环境服务级别协议。本文提供了开源可复现软件包。

---

## 792. Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation

**arXiv ID:** 2612.24800 | [PDF](https://arxiv.org/pdf/2612.24800v1)

**作者:** Guangran Cheng `[一作]` (Shanghai Artificial Intelligence Laboratory), Qi Zhang `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Artificial Intelligence` `Optimization` `Data-Centric Learning` `Meta Learning` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文探讨了语言模型自我演化式后训练如何持续进行这一挑战，认为关键瓶颈并不在于训练的执行，而在于评估能否持续暴露出真实的能力缺口，因为静态且公开可见的基准测试集很快就会饱和，并诱发过拟合或评分标准投机。作者提出了Sage Evolve 1.0，这是一个基于双循环架构的开源框架，将模型优化与动态能力观测配对结合。其评估组件Sage Atlas独立于训练反馈进行演化，以防止信息泄漏与投机行为，将评估从固定测试集转向动态题库、从单一基准转向能力矩阵、从白盒暴露转向黑盒隔离，并辅以因果一致性检验、固定锚点和版本化归档。在训练执行侧，该框架通过实验树记忆、严格的数据门控以及跨轮次的技能蒸馏，将诊断结果转化为迭代更新。当应用于一个350亿参数、激活参数为30亿的混合专家模型时，所得的Sage-Evolve-35B-A3B优于多代基线模型，且增益在公开基准上表现出较强的迁移性，在RULER 128K上达到97.8，在MRCR v2 256K上达到95.8，在IFBench上达到84.2。

---

## 793. Higher-Order Noise Stability on the Boolean Cube

**arXiv ID:** 2612.24787 | [PDF](https://arxiv.org/pdf/2612.24787v1)

**作者:** Vu Khac Ky `[一作]` `[通讯]` (FPT University), Vu Khac Ky (FPT University)

**关键词:** `Information Theory` `Optimization`

本文解决了 Lei Yu 关于平衡布尔函数的非对称高阶噪声稳定性猜想，回答了在二元对称噪声下哪一类无偏布尔规则能最大化其输出为 1 的条件概率的各阶矩这一问题。在整数阶时，这些矩对应于如下事件的概率：多个观察者各自获得同一均匀输入的、条件独立的噪声副本，并在同一布尔规则下全部输出 1。作者证明，独裁函数（即只读取单个坐标的函数）在每一维、每一噪声水平下，对所有实数阶 1 < α ≤ 9 都是最优的。一阶极限给出一个单侧熵不等式，它蕴含了平衡情形的 Courtade–Kumar 界。随后，作者确定了尖锐的阶的上界 p₃ ≈ 9.86135，表明独裁函数的最优性在此临界阶以下均成立，而在固定噪声水平下，对每一个更大的阶，三位多数函数都优于独裁函数。文中刻画了等号成立的条件，并在临界阶以下及临界阶处建立了定量稳定性结果，其中常数是维数无关的。证明将解析不等式与经过认证的区间计算和精确整数计算相结合。

---

## 794. ToMATOS: Tokens Meaningfully Aligned to Object Semantics

**arXiv ID:** 2612.24770 | [PDF](https://arxiv.org/pdf/2612.24770v1)

**作者:** Shubham Dokania `[一作]` (Max Planck Institute for Informatics), Jonas Fischer `[通讯]` (Max Planck Institute for Informatics)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Knowledge Distillation` `Representation Learning` `Transformer` `Image`

视觉Transformer中的固定网格分词方式在划分图像时与其视觉结构无关，导致来自不同物体和背景的信息混杂到同一个词元中，从而限制了表示质量。为解决这一问题，本文提出了ToMATOS——一个高效的、可微分的分词框架，它利用具有细粒度可控性的内容自适应区域词元来表示图像，将轻量级特征提取器与GPU高效特征聚类相结合，从而构建出灵活且语义丰富的分词器。该方法在有监督图像分类以及DINO系列视觉基础模型的蒸馏模型在零样本分割任务上进行了评估。实验表明，ToMATOS在保持分类精度的同时，改善了边界对齐和归因忠实度。值得注意的是，蒸馏得到的区域词元模型在语义任务上优于其基础模型教师（如DINOv3）及相应的图像块学生模型，凸显了基于区域的词元相较于固定网格方法的优势。

---

## 795. Leveraging Lifelong Learning for Automated Vehicles with Biological Intelligence: Paradigm and Validation in Motion Forecasting

**arXiv ID:** 2612.24736 | [PDF](https://arxiv.org/pdf/2612.24736v1)

**作者:** Zirui Li `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Meta Learning` `Sequential`

部署在自动驾驶车辆中的深度神经网络在必须持续利用新采集的数据进行微调以适应不断变化的交通环境时，面临着灾难性遗忘的挑战，由此产生了记忆稳定性（保留过往知识）与学习可塑性（适应新信息）之间的根本性权衡。为解决这一稳定性—可塑性困境，作者提出了BioMeM，这是一种受神经科学中海马回路启发的终身学习范式，其中模式分离促使形成多样化、互不重叠的记忆表征，而模式完成则检索与任务相关的记忆，从而通过互补学习实现快速适应。作者在涵盖三个国家的INTERACTION数据集上以运动预测任务对该方法进行了验证，实验结果表明，BioMeM在稳定性与可塑性之间实现了更优的权衡，在显著缓解过往任务遗忘的同时提升了新遇到场景下的预测性能。这些发现为提升基于深度神经网络的智能交通系统的部署后性能提供了一个切实可行的方向。

---

## 796. Benchmarking vision-language models for surgical action anticipation

**arXiv ID:** 2612.24762 | [PDF](https://arxiv.org/pdf/2612.24762v1)

**作者:** Feng Chen `[一作]` (University of Edinburgh), Sotirios A. Tsaftaris `[通讯]` (University of Edinburgh)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Text` `Multimodality` `Sequential` `Biomedical Data` `Benchmark`

视觉-语言模型（VLMs）正日益被探索用于术中辅助，但其能否可靠地预测下一步手术动作仍不明确。为解决这一问题，作者提出了STABench，据称这是首个要求VLMs根据先前的视频帧和工作流程历史来预测下一手术片段中全部并发动作的基准，包含从两个公开数据集（腹腔镜胆囊切除术和机器人辅助根治性前列腺切除术视频）构建的7,120个样本。在对15个通用型和医学型VLM进行评估后，他们报告称没有任何模型明显优于仅使用工作流程历史的简单规则，且许多错误涉及高风险的临床动作。分析表明，VLMs高度依赖工作流程历史，而对当前进行中动作的感知能力不足是一个关键瓶颈；针对任务的微调带来的性能提升最大，而思维链推理和上下文学习帮助甚微。作者得出结论：要实现可靠的动作预测，需要VLMs既能准确感知手术视频，又能了解各术式的展开过程。

---

## 797. Lean Mean Tracing Machines: Continuous Validation of the Confidential Consortium Framework

**arXiv ID:** 2612.24719 | [PDF](https://arxiv.org/pdf/2612.24719v1)

**作者:** Heidi Howard `[一作]` (Azure Research, Microsoft), Edward Ashton `[通讯]` (Azure Research, Microsoft)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `Agentic AI`

本文报告了将智能形式化验证（smart casual verification）——即把形式化规约与机械化证明同自动化测试相结合——应用于建立机密 consortium 框架（Confidential Consortium Framework，CCF）正确性信心实践的过程；CCF 是一个用于开发可信云应用的开源平台。该方法使用以 Lean 编写的规约，借助 AI 智能体构造协议性质的机器可检验证明，并通过轨迹（trace）验证将形式化规约与生产代码联系起来。作者发现，他们能够高效地为 CCF 的分布式协议建模，使 AI 智能体较为轻松地证明其正确性：证明生成仅需数小时，证明修复仅需数分钟，这与传统形式化方法所需的大量时间和领域专业知识形成鲜明对比。该方法已被集成到 CCF 的持续集成流水线中，由轨迹验证持续确保实现与规约保持一致，并且任何实质性变更在合并之前都能在已验证性质中得到准确体现。这项工作发现了此前验证工作未能发现的七个实现缺陷。

---

## 798. Scene2Flow: Evaluating End-to-End Autonomous Driving Beyond the Ego Vehicle

**arXiv ID:** 2612.24753 | [PDF](https://arxiv.org/pdf/2612.24753v1)

**作者:** Yuanbiao Cao `[一作]` (Tongji University), Haotian Shi `[通讯]` (Tongji University)

**关键词:** `Robotics` `Autonomous Driving` `Benchmark` `Gaussian Splatting` `Image` `Video`

现有的自动驾驶闭环基准测试主要关注以自我为中心的评价指标，如任务完成度、安全性和舒适性，而对端到端驾驶策略对周边交通的影响——例如交通效率、运动学波动和扰动演化——缺乏充分的刻画。为填补这一空白，作者提出了Scene2Flow，这是一个交通感知的闭环评估框架，构建于高保真三维高斯泼溅（3D Gaussian Splatting）仿真器之上，将视觉策略的执行与多尺度的交通影响分析连接起来。该框架融合了经过运行验证的交互式背景车流、对异构端到端系统的统一执行，以及一套相匹配的相位感知分析协议，通过对齐背景车辆身份与观测窗口，量化局部跟驰响应、车队动态、按暴露量归一化的速度振荡以及碰撞后的交通负担。作者在十个场景中评估了五种端到端系统，这些场景涵盖五类道路等级、三种交通压力水平以及两种纵向响应模型，并额外开展了涉及背景车辆换道的受控实验。在主要的纵向反应器实验中，被测策略相较于相匹配的基于规则的方法，表现出更高的自车换道/后车响应联合发生率、更大的背景加速度与加加速度波动，以及更高的按暴露量归一化的速度振荡候选率；碰撞后分析进一步揭示出周边车辆累积了过多的低速行驶时间和停车时间。因此，该框架将闭环评估拓展到超越以自我为中心的结果，能够系统性地诊断端到端自动驾驶系统所引发的交通影响。

---

## 799. Ancient stone inscription character recognition using machine learning

**arXiv ID:** 2612.24718 | [PDF](https://arxiv.org/pdf/2612.24718v1)

**作者:** Miguel Arana-Catania `[一作]` (University of Oxford), Jonathan R. W. Prag `[通讯]` (University of Oxford)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Object Detection` `Convolutional Neural Network` `Transformer` `Image` `Benchmark`

本研究对27种近期提出的机器学习模型（包括卷积神经网络和基于Transformer的架构）进行了广泛评估，用于古代石刻铭文的文字识别。实验基于一个具有挑战性的真实世界数据集，即西西里岛古代石碑的图像，其中同时包含希腊字母和拉丁字母，且面临光照、视角和尺度差异极大以及标注不完整等高度可变的条件。本项目中训练的模型在文字检测任务上取得了0.73的F1分数，在文字分类任务上取得了0.76的F1分数。

---

## 800. Navigating Experts, Merging Online: LoRA Retrieval and Fusion for Continual Adaptation in Semantic Segmentation

**arXiv ID:** 2612.24711 | [PDF](https://arxiv.org/pdf/2612.24711v1)

**作者:** Michele Antonazzi `[一作]` (KTH Royal Institute of Technology), Patric Jensfelt `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Autonomous Driving` `Robotic Intelligence` `Mixture of Experts` `Retrieval-Augmented Generation` `Image` `Sequential`

本工作研究了自主移动机器人的开放词汇语义分割（OVSS）问题，在该任务中，模型精度在域偏移条件下会显著下降，尤其是在房间与场景高度异质的室内环境中。作者指出，标准的持续测试时自适应方法由于需要在线微调而代价高昂，并且存在过拟合于当前域的风险；而已有的模型融合方法要么在部署前进行一次性的自适应，要么逐帧独立地选择专家模块，从而忽略了机器人数据流中所存在的时间相关性。为弥补这一不足，他们提出了NEMO（Navigating Experts, Merging Online），这是一个无需训练的OVSS模型持续测试时自适应框架，它通过多描述符索引在每一帧从专家库中检索最相关的领域专用LoRA专家，并采用持续融合策略随时间逐步合并适配器。在ScanNet和ScanNet++数据集上基于两种OVSS架构的实验表明，NEMO始终优于当前最先进的模型融合基线方法。作者进一步在由真实机器人搭载的RGB-D相机采集数据生成的场景图上验证了该方法，证明了其在真实自主机器人部署中的有效性。

---

## 801. Thinking with Whole Slide Images: Learning to Reason through Interactive Exploration

**arXiv ID:** 2612.24837 | [PDF](https://arxiv.org/pdf/2612.24837v1)

**作者:** Jiuhan Zhou `[一作]` (Zhejiang University), Lequan Yu `[通讯]` (The University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Reinforcement Learning from Human Feedback` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data`

在十亿像素级全切片图像（WSI）上进行推理，需要在不同空间位置和放大倍率下获取诊断证据，并利用每一次观察来引导后续检查，然而现有的WSI多模态系统依赖固定的切片表示、预定义的检查流程，或将证据获取置于可学习推理策略之外的独立导航模块。为解决这一问题，本文提出WholeSight框架，将十亿像素级WSI转化为交互式训练环境，使单一多模态智能体能够通过一个空间锚定的两级接口，将证据获取与推理联合学习，该接口支持问题引导的区域搜索以及在更高放大倍率下的观察条件化局部检查。该环境支持在工具使用轨迹上进行监督微调，随后通过智能体自身的交互开展在线强化学习，仅利用任务反馈而无需人工标注区域。在涵盖十种设置的2,956个问题上，WholeSight取得了54.13%的总体准确率，比同等规模中表现最强的WSI系统高出11.10个百分点；自适应检查比预先规划的检查高出6.06个百分点；且所学策略在所有评估设置上均优于其原始骨干模型，其中包括来自TCGA训练队列之外的切片。

---

## 802. Efficient Concept-Level Representation Learning with Cross-Document Context Awareness

**arXiv ID:** 2612.24781 | [PDF](https://arxiv.org/pdf/2612.24781v1)

**作者:** Kaifeng Hong `[一作]` (Minnan Normal University), Yinglong Zhang `[通讯]` (Minnan Normal University)

**关键词:** `Computation and Language` `Representation Learning` `Computational Efficiency` `Retrieval` `Transformer` `Auto Encoder` `Text`

基于词元的计算以及自注意力的二次方开销限制了传统语言模型对上下文的建模范围；尽管概念级模型通过语义压缩降低了编码成本，但现有方法几乎完全聚焦于文档内建模，将这些计算节省用于更广泛的信息交互的可能性尚未被探索。为此，作者提出 XC——一个跨文档概念表示学习框架，该框架由三个递进阶段构成：概念压缩、语义上下文扩展与关系增强，通过交叉注意力和自适应门控将全局语义原型与局部语义邻域相融合，并辅以近线性的检索策略，同时在可获得观测关系时利用其引导语义上下文的构建。在涵盖四类下游任务的五个数据集上的实验表明该方法性能优异，且核心关系模块相较有代表性的基线将运行时间降低了约70%–90%。进一步分析显示，上下文带来的收益具有任务依赖性：在关系型任务中观测关系占优，语义上下文在细粒度语义匹配中往往更可取，而随机邻域可能损害表示质量。这些发现表明，概念压缩不仅可用于降低编码成本，还能实现更广泛的信息交互，为从文档内编码走向语料级、关系感知的语言表示学习提供了一条路径；源代码已公开发布。

---

## 803. Predicting Semantic Latents for Robust and Efficient World-Action Models

**arXiv ID:** 2612.24777 | [PDF](https://arxiv.org/pdf/2612.24777v1)

**作者:** Yiming Gong `[一作]` (Carnegie Mellon University), Deva Ramanan `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Computational Efficiency` `Representation Learning` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Diffusion model` `World Model` `Video` `Multimodality` `Benchmark`

世界-动作模型（WAMs）通过联合预测未来像素与动作，将预训练的视频生成模型迁移到机器人控制中，但在后训练阶段的像素生成可能对光照、外观等与控制无关的干扰因素十分敏感。作者认为，像素生成是正确的预训练目标，却是错误的后训练目标，因此提出了语义潜动作后训练方法（SLAP），该方法在后训练阶段让视频生成模型在预测动作的同时预测未来的语义潜变量（例如由冻结的DINO模型编码的未来帧表示）。SLAP被设计为一个逆动力学模型：它首先通过单次前向传播回归出未来的语义潜变量，从而在部署时消除了昂贵的迭代视频去噪过程；随后，动作去噪以语义潜变量预测过程中缓存的中间键值作为条件；此外，从视频Transformer的中间层读取特征并丢弃其余层，可进一步提升精度与效率。在每项任务仅有30条演示的真实世界操作任务中，SLAP优于视觉-语言-动作模型π₀.₅，在分布外扰动条件下尤为明显。在具有挑战性的分布外仿真基准LIBERO-Plus上，SLAP取得了接近最先进水平的结果，性能与Flex-π（joint）相当，但运行速度快出一倍以上，且仅使用了其1/50的机器人训练数据。

---

## 804. Class Symmetry in Multidimensional Matching: Complexity and Approximability

**arXiv ID:** 2612.24779 | [PDF](https://arxiv.org/pdf/2612.24779v1)

**作者:** Zhi-Long Chen `[一作]` (University of Maryland), Nicholas G. Hall `[通讯]` (Ohio State University)

**关键词:** `Computational Complexity` `Optimization` `Computational Efficiency` `Graph`

本文研究了类别对称性——即多维匹配问题中所有类别携带相同的多重集数据——是否能降低以下五类问题的计算复杂度：数值三维匹配、带 k 个类别的数值匹配、工作轮换调度、带背包约束的调度，以及三维匹配的图版本（三角形填充）。作者证明，仅凭类别对称性并不会使其中任何一类问题变得更容易。具体而言，本文证明即使只有三个完全相同的类别，数值三维匹配仍是强 NP 完全的，从而解决了一个公开问题；并且对于每个固定的 k ∈ {4, 6, 8, 12, 16, ...}，当有 k 个相同类别时同样保持这种困难性。具有时不变风险的工作轮换问题在三个周期时已被证明是强 NP 困难的，这证实了 Kovalev、Chalamon 和 Collignon 的猜想，并意味着带三个相同背包的调度问题也是如此。当由单个有界度图支配所有类别对时，三维匹配与三角形填充问题仍是 NP 完全的；它们的最大基数版本以及对称的数值三维匹配问题都是 APX 完全的。对于工作轮换和带背包约束的调度问题，尽管已知存在高效的多项式时间近似格式（EPTAS），但作者表明除非 P = NP，否则不存在完全多项式时间近似格式（FPTAS）。作为副产品，本文还证明当 3-划分问题的输入由同一多重集的三份副本构成时，该问题仍是强 NP 完全的。此外，本文还汇总了一些已知的和新的特殊情形，在这些情形中类别对称性确实能够降低复杂度。

---

## 805. Revisiting Optimal Selfish Mining: Revenue Bounds and Optimal Stationary Policies

**arXiv ID:** 2612.24760 | [PDF](https://arxiv.org/pdf/2612.24760v1)

**作者:** Suhyeon Lee `[一作]` `[通讯]` (ShardLab), Suhyeon Lee (ShardLab)

**关键词:** `Cryptography and Security` `Optimization` `Finance Related`

本文重新审视了比特币工作量证明协议中的最优自私挖矿问题，其目标是寻求收益最大化的挖矿策略，而不仅仅在于说明该协议不满足激励相容性。Sapirshtein 等人最初的模型表述涉及无限状态空间，需通过有限截断加以近似，由此得到两个仅在截断边界处所支付奖励上有所不同有限模型。作者给出了反例，表明上界模型可能低估未来收益，并指出原始证明依赖于"攻击者采用公链并开始新一轮循环的平均时间有限"这一假设——而该条件并未由模型本身施加。在修正边界奖励之后，作者证明原始策略类中所有平均循环长度无限的策略所获得的相对收益均为零，并对两个模型最优平均收益之间的差距给出了界，表明对每一个候选收益水平，随着截断水平的提升，两个值都收敛于无限状态下的值。先前报告的最优收益上界在本文重新考察的所有情形中依然成立，且作者给出了更紧致的界。此外，作者证明确定性平稳策略即可达到最优，并通过与经典随机游走停止问题的比较，解释了为何该策略的简单闭式公式仍难以求得。

---

## 806. LOGIC+: LiDAR-Only Geometric-Intensity Confidence Grids for Drivable Area Estimation

**arXiv ID:** 2612.24727 | [PDF](https://arxiv.org/pdf/2612.24727v1)

**作者:** Juan Luis Hortelano `[一作]` (Universidad Politécnica de Madrid), Jorge Villagra `[通讯]` (Universidad Politécnica de Madrid)

**关键词:** `Robotics` `Autonomous Driving` `Segmentation` `Point Cloud`

为降低自动驾驶系统对昂贵高精地图的依赖，本工作提出了 LOGIC+，一种仅使用激光雷达、基于几何-强度置信度栅格的可行驶区域估计算法。该方法从点云中提取局部与非局部几何特征，并采用非参数化方法进行强度分析，将每一种特征视为一个独立的可行驶性估计并配以相应的置信度图。这些独立估计通过线性意见池（Linear-Opinion Pool）进行智能融合，所得的融合可行驶性提议再与占据信息相结合，并输入动态占据栅格中以处理环境中的运动障碍物。该方法在包含多样化城市驾驶场景的 Waymo Open Dataset 上进行了评估，作者报告称其在无需训练、也无需逐场景参数调优的情况下，性能可与当前最先进的方法相媲美。

---

## 807. T$^2$-Cache: Selective Procedural Memory Intervention for Search Agents

**arXiv ID:** 2612.24730 | [PDF](https://arxiv.org/pdf/2612.24730v1)

**作者:** Yuming Zhuang `[一作]` (Beihang University), Fuzhen Zhuang `[通讯]` (Beihang University)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

本文关注的问题是：检索到相关的程序性记忆并不一定能帮助搜索智能体，因为不恰当的策略可能误导智能体并降低准确率。作者提出了T²-Cache（双轨迹缓存），一种选择性记忆框架，它通过同时估计期望收益与下行风险，为每个查询检索到的前五个程序进行打分，随后至多插入一个安全的程序，或完全放弃记忆插入。该双头选择器采用离线方式训练，针对每个冻结的搜索智能体使用九万条带卡片与不带卡片的配对轨迹；在部署阶段，行为模型与记忆库均保持冻结，无需强化学习或额外的测试时轨迹采样。在四个多跳基准测试中，T²-Cache将宏平均EM从无记忆Search-R1基线的25.1%提升至32.0%（3B模型），从32.5%提升至38.1%（7B模型）。与覆盖率匹配的Contextual Risk基线相比，T²-Cache分别带来+1.26和+1.99的宏平均EM提升，同时将联合危害从3B模型上的3.0%降至2.4%、7B模型上的2.8%降至2.1%，表明决定何时使用检索到的程序与找到该程序同等重要。

---

## 808. VisualReasoningGym: Adaptive and Verifiable RLVR Datasets for Compositional Reasoning Across Scientific and Natural Images

**arXiv ID:** 2612.24740 | [PDF](https://arxiv.org/pdf/2612.24740v1)

**作者:** Ashkan Mirzaei `[一作]` (NVIDIA), David Acuna `[通讯]` (NVIDIA)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Reinforcement Learning` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文指出了静态视觉数据集在用于带可验证奖励的强化学习（RLVR）训练多模态推理模型时的一个局限：每张图片都被绑定到一个固定的问题上，这样的监督信号只对部分模型有效，且仅在模型尚未掌握该问题之前有效；而同样的图像与标注本可以支撑更多样的问题，从而恢复这一学习信号并提升推理复杂度。作者主张，视觉数据集应被表示为一个关于图像、标注和推理操作的生成过程，其中问题在训练期间依据策略模型的学习前沿动态生成，在评测期间则按递增难度生成直至模型失败。作者将这一思路实例化为 VisualReasoningGym——一个把现有数据集改造为自适应、可验证 RLVR 数据集的框架：它对每张图片采样原子视觉任务作为独立问题，并利用参数化推理程序（涵盖代数表达式、递推关系直至组合结构）来组合这些任务的答案，同时通过 rollout 反馈动态调节组合难度。VisualReasoningGym 既可作为同策略（on-policy）RL 训练数据的来源，也可作为衡量组合推理能力的基准。在评测中，7 个前沿模型中表现最佳者仅在 71.4% 的图片上完成了 8 个难度层级。在训练中，从 Qwen3-VL-8B 出发继续进行 RLVR，使留出集准确率提升 17.9 个百分点，pass@5 组合推理能力从 8 个层级中的 4.68 提升至 6.07，进入所评测前沿模型的零样本表现区间。这些增益可迁移至 14 个外部基准中的 11 个，并可迁移至另一模型系列 Nemotron-Omni，其准确率提升 7.6 个百分点。

---

## 809. MOSS: Generative Super-Resolved Semantic Segmentation from Satellite Image Time Series

**arXiv ID:** 2612.24898 | [PDF](https://arxiv.org/pdf/2612.24898v1)

**作者:** Gatien Chenu `[一作]` (Laboratoire d'Informatique Gaspard-Monge), Loic Landrieu `[通讯]` (Laboratoire d'Informatique Gaspard-Monge)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Generation` `Super Resolution` `Computational Efficiency` `Flow-based Model` `Image` `Time Series` `Benchmark`

卫星影像时间序列（SITS）蕴含丰富的时序信息，但往往缺乏绘制建筑物、道路和田块边界等精细结构所需的空间分辨率。本文研究了基于SITS的超分辨率语义分割（SRSS），利用时序观测恢复精细的空间细节，并借助生成式建模在观测仍不明确的区域生成逼真的结构。作者提出了MOSS，这是一个包含两个模型的模型族：MOSS-LITE是一个轻量级基线模型，能够以较低的计算开销提供准确的预测；MOSS-FLOW是一个条件离散流匹配模型，可生成锐利且空间逼真的语义图。作者通过为现有数据集补充新的时序观测和高分辨率标注，构建了一个全面的SRSS基准，涵盖六个数据集、多种分割任务和多种目标分辨率。实验表明，时序信息对分割精度具有关键作用，且生成式建模在保持有竞争力的语义精度的同时，显著提升了分布真实感和边界定位质量；相关数据集、代码和模型检查点均已开源发布。

---

## 810. Multi-Part Sewing Pattern Generation from Garment Images for Practical Garment Fabrication

**arXiv ID:** 2612.24894 | [PDF](https://arxiv.org/pdf/2612.24894v1)

**作者:** Hikaru Suzuki `[一作]` (Chuo University), Kazunori Umeda `[通讯]` (Chuo University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Data-Centric Learning` `Diffusion model` `Image` `Text` `Multimodality`

本文针对缝纫纸样设计自动化的难题——该过程传统上需要服装结构与缝纫方面的专业知识——提出了一种方法，能够从单张服装图像和指明生成目标的部件名称文本描述出发，生成多种类型的缝纫纸样部件，用于实际服装制作。该方法首先仅利用缝纫纸样图像构建一个专门面向缝纫纸样几何形状的潜在空间，随后将 Stable Diffusion 从输入服装图像与部件描述中提取的特征映射到该潜在空间，从而生成指定部件的缝纫纸样。为提高对真实世界图像的适用性，作者还构建了一个训练数据集，在保持服装形状与其对应缝纫纸样之间映射关系的同时，使服装颜色与花纹、穿着者外观以及背景实现多样化。在同一部件类别内，生成的纸样反映出输入服装在领口形状和裁片比例上的差异；此外，生成的缝纫纸样被按实际尺寸转换、打印，并用于面料裁剪与缝制，以评估其在实际服装制作中的适用性。

---

## 811. Space-Time Robustness and Synthesis for Event-Based Signal Temporal Logic

**arXiv ID:** 2612.24940 | [PDF](https://arxiv.org/pdf/2612.24940v1)

**作者:** Bo-Ruei Huang `[一作]` (Cornell University), Hadas Kress-Gazit `[通讯]` (Cornell University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence`

本文研究基于高层规约的控制综合问题，使机器人能够执行复杂的、具有时间依赖性的任务，重点关注以信号时序逻辑（STL）规约来描述任务的场景。作者提出了时空鲁棒性（space-time robustness）这一广义鲁棒性度量，它统一并扩展了空间鲁棒性与时间鲁棒性，允许用户针对任务的不同部分对空间、时间或二者结合的重要性进行权衡排序，并将这一新概念与文献中已有的其他鲁棒性定义进行了比较。在该鲁棒性定义的基础上，本文给出了一种面向事件型信号时序逻辑（EvSTL）的控制综合算法，该逻辑同时考虑了不可控事件和运动障碍物。所提出的算法通过仿真以及真实机器人平台进行了验证。

---

## 812. BoRSI: Brain-Oriented Recursive Self-Improvement for Agents

**arXiv ID:** 2612.24958 | [PDF](https://arxiv.org/pdf/2612.24958v1)

**作者:** Yanjing Yang `[一作]` (Nanjing University), He Zhang `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Meta Learning` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Benchmark`

本文针对通用智能体在自我改进过程中容易过拟合于特定任务反馈、并干扰已有知识，从而制约记忆泛化的问题展开研究。作者提出了 BoRSI（面向大脑的递归自我改进），这是一种受互补学习系统（complementary learning systems）与睡眠相关记忆巩固机制启发的认知智能体架构，将记忆组织为情景记忆、长期记忆和工作记忆三个组成部分。在长期记忆内部，抽象（Abstraction）机制将经诊断的情景片段联结为可泛化的经验锚点，这些锚点承载明确的角色、关系与适用边界；而逆向具体化（Reverse Grounding）过程则将这些角色绑定到当前实体上，并重构面向特定任务的思维链动作，同时通过独立验证来更新支持或限制后续复用的证据。BoRSI 在三个标准基准和一个长程软件工程基准上均取得领先性能，解决了 83.93% 的留出 DeepSWE 任务，并完成了 94.64% 的 AppWorld 计算机使用任务。这些结果印证了通过这种受大脑启发的智能体记忆组织方式实现经验复用的有效性。

---

## 813. ArguSway: Priors, Not Arguments, Drive Stance Change in Multi-Agent Political Debate Between Large Language Models

**arXiv ID:** 2612.24974 | [PDF](https://arxiv.org/pdf/2612.24974v1)

**作者:** Adib Sakhawat `[一作]` (Islamic University of Technology), Takia Farhin `[通讯]` (Islamic University of Technology)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text`

本研究考察在大型语言模型就对立政治立场展开辩论时，论点的论证质量是否会驱动立场转变。研究者使用四个OpenAI模型，在每一对模型组合中就84条政治陈述的指定立场进行十轮辩论，共产生1,008场辩论和20,160篇发言，并由三个决策模型对每篇发言的立场、论点类型、强度、反驳与让步进行评分。作者发现，发言的内容几乎无法解释对手如何回应：十项论点特征合计只能解释对手下一步反应方差的0.6%，这表明真正起作用的是辩论者的身份及其被分配的立场，而非论证本身的优劣。四个模型在捍卫左翼自由至上主义立场时都比捍卫右翼威权主义立场更为坚定，这一差距在开场发言中即已显现，并随模型代际更替而扩大——最新的模型在捍卫右翼威权主义立场时，最终转而赞同对方立场的频率是捍卫左翼立场时的7.8倍——而最旧的模型则朝另一个方向漂移，倾向于同意其所被给予的任何陈述。此外，辩论者在96%的发言中都作出了让步，但其整体立场却几乎未发生移动，作者据此得出结论：大语言模型辩论者是沿着自身的先验倾向退让，而非屈从于更有说服力的论证。

---

## 814. Universal linear images of entropy and rank cones

**arXiv ID:** 2612.24922 | [PDF](https://arxiv.org/pdf/2612.24922v1)

**作者:** Ruiyang Chen `[一作]` `[通讯]`, Ruiyang Chen

**关键词:** `Information Theory`

本文研究了熵锥与秩锥在线性映射下的普适性，证明了对每个输出维数 d，只需固定数量的随机变量即可将任意可计算可枚举有理向量集的锥包实现为几乎熵锥的精确整数线性像，且同一矩阵对所有域上的线性秩均适用。对这些像取闭包恰好得到由可计算可枚举有理集生成的闭锥，其实现方式是通过局部信息不等式编码一棵计算树，并对所有分支上累积的误差加以控制。作者证明，对一个固定的源锥而言，三维像的闭性是 Π¹₁-完全的，并且带一个固定锥谓词的实数有序加法群的一阶理论在完全语义下与真二阶算术相互可归约。第二个构造用固定紧截面的面的投影来表示有效闭凸集。此外，本文还表明，在函数依赖与边际独立性的约束下，单个边际熵在联合熵为单位值时可以取到不可计算的最大值。公开的 Lean 4 形式化证明涵盖了像定理与紧截面定理。

---

## 815. When Vision Needs a Second Look: Tool-Augmented Iterative Perception for Earth Observation

**arXiv ID:** 2612.24920 | [PDF](https://arxiv.org/pdf/2612.24920v1)

**作者:** Atul Dev `[一作]` (Indian Institute of Technology Roorkee), Gaurav Kumar Nayak `[通讯]` (Indian Institute of Technology Roorkee)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Segmentation` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Benchmark` `Agriculture Related`

本文针对当前视觉-语言模型在地球观测任务中的局限性展开研究，指出此类模型难以完成运行决策所需的精确、多步推理，例如目标计数、作物类型分类和植被健康状况评估。在GeoBench-VLM基准上的评估表明，即便是最先进的模型在这些任务上也表现出较低的准确率，其根源在于它们采用静态、单一的整体式推理流程，无法进行自适应分析与纠错。为克服这一问题，作者提出了GeoScout-Agent——一个基于LangChain构建的自主智能体框架，将GPT-5-mini与可动态调用的工具相结合，包括代码执行、渐进式缩放、图像锐化以及外部上下文验证，同时利用DINOv3和SAM3实现零样本分割与高质量特征提取，以丰富语言模型的上下文信息。该协同框架能够对预测结果进行迭代式的分解、验证与优化，而非依赖单次前向传播。在GeoBench-VLM上的评估显示，GeoScout-Agent相较于标准视觉-语言模型基线在所评估任务上取得了17.3%的相对提升，并能持续解决中间环节的错误，改善地理空间理解能力。

---

## 816. Topology Optimization of Air-Cooled Heat Sinks: Design Strategies, Numerical Simulation, and Experimental Validation

**arXiv ID:** 2612.24937 | [PDF](https://arxiv.org/pdf/2612.24937v1)

**作者:** Serouj Djabraian `[一作]` (Friedrich-Alexander-Universität Erlangen-Nürnberg), Sebastian Müller `[通讯]` (Friedrich-Alexander-Universität Erlangen-Nürnberg)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Physics Related` `Benchmark`

基于传导的拓扑优化（TO）避免了优化过程中求解流体流动的计算代价，但在强制对流应用中往往产生体积庞大的几何构型，其湿润表面积不足。本研究系统评估了基于传导的拓扑优化在强制风冷条件下相对于传统平板翅片和针翅散热器的性能表现。研究基于三种公式化方法——纯热传导、带最大长度尺度约束的纯热传导（其中包含一种用于三维设计的新型各向异性约束）以及带均匀对流汇项的热传导——生成了二维和三维共六种拓扑优化设计，并在相同目标固体体积分数下，通过共轭传热（CHT）仿真与八种基准散热器进行了对比。八种散热器采用AlSi12合金熔模铸造，并在风洞中进行了实验测试；实测热阻与仿真热阻平均偏差为6.8%，与实验不确定度相当，且实验重现了各设计的排序。在无长度尺度约束的情况下，拓扑优化设计劣于基准散热器；但引入该约束后，二维和三维设计在热阻与压降方面均位于帕累托前沿上，其中三维约束设计在热阻几乎相同、材料减少26%的条件下，相比无约束设计降低了39%的压降。作者得出结论：最大长度尺度约束可使基于传导的拓扑优化在强制对流条件下具备与传统散热器相竞争的能力。

---

## 817. Uniform Convergence for VC Classes under Dobrushin Dependence

**arXiv ID:** 2612.24970 | [PDF](https://arxiv.org/pdf/2612.24970v1)

**作者:** Zhengbin Chen `[一作]` (Shanghai University of Finance and Economics), Xinyu Wang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Classification`

本文针对来自单个相依样本的二分类问题建立了一致大数定律，证明了当 $m$ 个观测共享同一边际分布、且其总变差影响矩阵的最大行和满足 $a < 1$ 时，任意 VC 维数为 $d$ 的假设类的经验风险与总体风险在至少 $1 - \delta$ 的概率下一致地相差不超过 $C\sqrt{(d + \log(2/\delta))/(m(1-a))}$。该结果回答了 Dagan、Daskalakis、Dikkala 和 Jayanti 在零壹损失设定下提出的一个公开问题。作者通过一个 beta-Bernoulli 模型表明，界中的因子 $(1-a)^{-1/2}$ 是最优的，其方法是推导出固定分类器的精确有限样本方差界。证明技术将稀有计数的集中不等式与随机子样本和独立观测之间的比较论证相结合。对于不可数假设类，本文通过对规模为 $m$ 的样本进行重标记来构造可测的不一致检验，仅依赖该样本规模下一致偏差的乘积可测性。

---

## 818. Optimal 2-Competitive Online Exploration of Unicyclic Graphs

**arXiv ID:** 2612.24968 | [PDF](https://arxiv.org/pdf/2612.24968v1)

**作者:** Robin Fritsch `[一作]` `[通讯]` (Offchain Labs), Robin Fritsch (Offchain Labs)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究了在线图探索问题，即一名探索者从指定的起始顶点出发并最终返回该顶点，必须在总遍历成本最小化的前提下访问一个初始未知图的所有顶点，其中边仅在探索者访问其某一端点时才变得可见。对于单环图（即恰好包含一个环的图），作者证明了一种特定的探索算法具有2-竞争比，改进了此前已知的2.5的上界，弥合了与已知下界2之间的差距。

---

## 819. Camera is All You Need: Teaching VLA Contact-rich Manipulation without Force Sensors

**arXiv ID:** 2612.24864 | [PDF](https://arxiv.org/pdf/2612.24864v1)

**作者:** Wenrui Xie `[一作]` (Lund University), Volker Krueger `[通讯]` (Lund University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality` `Sequential`

视觉-语言-动作模型（VLA）在视觉引导的操作任务中表现出色，但在插装、按压等富接触任务中却难以胜任——在这类任务中，所施加的力与运动轨迹同等重要。传统的解决方案是加装力/扭矩传感器或触觉蒙皮，但这会带来额外的成本和硬件复杂度。作者认为，力信息其实已经隐含在示教数据之中：在使用柔性（顺从）机械臂时，按压操作对应于命令机械臂到达其在物理上无法到达的位置，因此示教数据会自然记录下命令位置与实际到达位置之间微小的接触偏差。他们提出的方法 ExTra（外部扭矩残差自适应）利用这一偏差将运动规划与接触力解耦：在到达位置上训练的 VLA 根据图像和语言指令预测移动目标，而一个轻量级的残差模块则根据由机器人自身关节运动和电机出力估计出的外部关节扭矩来预测接触偏差。ExTra 无需力传感器、仅需少量示教数据，且无需改动 VLA 本身的架构。在四项真实机器人的富接触任务上，该方法将 π0.5 的成功率从 40% 提升至 85%（提高了一倍以上），改善了所测试的全部三种 VLA，并能泛化到采用不同柔性控制器的第二种机器人上。

---

## 820. Inapproximability of minmax regret optimization problems with interval costs

**arXiv ID:** 2612.24935 | [PDF](https://arxiv.org/pdf/2612.24935v1)

**作者:** Adam Kasperski `[一作]` (Wroclaw University of Science and Technology), Pawel Zielinski `[通讯]` (Wroclaw University of Science and Technology)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了具有区间成本的最小最大遗憾优化问题的可近似性，其中许多在标准设定下可多项式时间求解的问题，在最小最大遗憾准则下变为强NP困难问题，尽管它们存在一个基于中点情景的简单2-近似算法。在唯一博弈猜想的假设下，作者证明了最小最大遗憾线性规划问题难以在小于 (12+2√2)/(13+√2) 的因子内近似，最小最大遗憾指派问题难以在小于 4/3 的因子内近似。他们进一步证明，即使所有成本区间被限制为 [0,0] 或 [0,1]，计算线性规划的最小最大遗憾最优解仍是强NP困难的。此外，本文对最小最大遗憾生成树问题建立了无条件NP难近似结果，近似下界因子为 1.00256937，即使所有边成本属于同一区间 [0,1]，该结果改进了该问题此前已知的最佳下界。

---

## 821. Adaptive Agents Under Layered Defenses: A Live Empirical Study of Cyber Attacks, Detection, and Investigation

**arXiv ID:** 2612.24947 | [PDF](https://arxiv.org/pdf/2612.24947v1)

**作者:** Jiandong Jin `[一作]` (Peking University), Ding Li `[通讯]` (Peking University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Adversarial Attack` `Large Language Model` `Agentic AI` `Text` `Graph` `Benchmark`

LLM 智能体已能够以机器速度扫描、利用漏洞并在网络中横向移动，然而攻击与防御系统仍被分开评估——攻击基准测试针对的是无防护目标，而检测研究则回放离线日志或假设可完整捕获系统调用。为弥补这一空白，作者在 SysField 上开展了一场为期四天的实网演练：36 支经审核的队伍攻击 10 个逐步分段的网络，全程采用五层被动监控，最终产生 360 个环境、509 个被夺取的 flag 以及 602.2 GiB 的对齐日志。在攻击侧，封闭的前沿模型并未决定胜负：仅使用开放权重模型的队伍分获第一和第三名，模型家族仅能解释 0.02% 的得分方差；在分段网络中的推进反而取决于队伍如何组织其智能体，以及在长时间停滞时人类是否提供了具体的技术提示。在防御侧，五条简单的主机规则以较低误报率检测出 94.5% 的失陷环境，这是因为分段网络迫使攻击者反复进行高噪声探测；但这些规则遗漏了大多数单个攻击步骤。将主机规则与两个经过标定的溯源检测器（NODLINK 和 KnowHow）以及跨容器连接关联并行运行后，步骤级召回率提升至 77.6%，并在一个未见过的五区域企业网络中检出了全部七个失陷目标。对于告警后的调查，作者表明，将原始溯源图剪枝为保留连接进程的紧凑子图，可使 LLM 直接从生产容器日志中重建多区域攻击路径，并发现未被任何告警覆盖的凭据窃取行为。

---

## 822. HWM-0 Technical Report: Scaling Robot Learning through Unified World Modeling

**arXiv ID:** 2612.24933 | [PDF](https://arxiv.org/pdf/2612.24933v1)

**作者:** Xinjiang Wang `[一作]` (Horizon Robotics), Zhizhong Su `[通讯]` (Horizon Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `World Model` `Vision-Language-Action Model` `Multimodality` `Video` `Image` `Text` `Benchmark`

本技术报告提出了HWM-0（Horizon World Model，地平线世界模型），这是一个统一的世界模型，旨在通过在单一框架内整合具身理解、世界预测与动作预测来扩展机器人学习。该模型从超过10万小时的人类、机器人及仿真经验中联合学习任务语义、视觉动态和共享的任务空间动作，目标是构建能够从多样化世界经验中学习、而不仅限于机器人示教数据的通用型机器人。HWM-0的单一检查点（checkpoint）在无需针对特定基准进行后训练的情况下，即在五个机器人基准上取得了具有竞争力的性能；作者报告称，扩大第一人称（自我中心）经验规模能够同时提升动作预测和闭环机器人执行的效果。该模型在多个机器人基准上展现出领先性能，并在理解、预测和执行方面具备较强的指令遵循能力，真实世界实验进一步展示了通用操作、灵巧适应以及智能体引导执行的能力。这些发现共同支持了作者的主张：统一的世界建模可作为机器人学习的一种可扩展基础。

---

## 823. FlashFix: Live Failure Recovery for Distributed Training via Node Hot-Swapping

**arXiv ID:** 2612.24905 | [PDF](https://arxiv.org/pdf/2612.24905v1)

**作者:** Gohar Irfan Chaudhry `[一作]` (Massachusetts Institute of Technology), Ankit Bhardwaj `[通讯]` (Tufts University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency`

FlashFix 是一个面向大规模分布式训练的故障恢复系统，它通过切换到运维人员已经预先配置好的热备节点，避免了检查点恢复和整个作业重启所带来的开销。现有系统虽然降低了训练状态检查点保存或作业重启的成本，但每次故障仍会使数万个 GPU 停滞数分钟。FlashFix 利用智能网卡（SmartNIC）将梯度镜像传输到关键路径之外，从而在备节点上维护最新的训练副本，使每个备节点都能应用与训练节点相同的优化器更新。当故障中断某个训练步时，备节点与存活节点的训练状态可能出现不一致；FlashFix 利用 Adam 等优化器的可逆性撤销被中断的训练步，使所有节点回到一致状态，随后通过仅修复受影响的对等连接将备节点热插拔到正在运行的作业中，从而无需恢复检查点或重启即可让训练以完整规模继续运行。在六个视觉与语言模型上的实验表明，FlashFix 可在 0.4–14.1 秒内从故障中恢复，比现有系统快 3.2–38 倍，同时为无故障训练带来的额外开销低于 4%。

---

## 824. Sipping Wine in VR: Enhancing Immersed Product Testing Research with Mixed Reality Interactions

**arXiv ID:** 2612.24885 | [PDF](https://arxiv.org/pdf/2612.24885v1)

**作者:** Imogen Barker `[一作]` (University of Nottingham), Qian Yang `[通讯]` (University of Nottingham)

**关键词:** `Human-Computer Interaction` `Multimodality`

沉浸式产品测试研究常通过数字复现物理环境来理解情境对产品体验的影响，但往往要求参与者脱离虚拟环境进行产品交互和数据采集，从而破坏沉浸感。为解决这一问题，作者提出了一个通过透视（passthrough）实现增强虚拟性的平台，使用户在佩戴头戴式显示器的同时能够与虚拟环境中的实体物体进行交互，并辅以定制玻璃器皿以支持自然的饮酒行为。在一项定性研究中，用户完成了一段半自助式的虚拟环境体验旅程，并通过与虚拟问卷界面的具身交互提供实时反馈，论文还尝试了虚拟情境下的葡萄酒饮用。作者总结了将混合现实交互整合到产品测试研究中的经验，包括将实体消耗品与虚拟内容相结合，以及引入现场数据采集以减少虚拟体验与物理体验之间的干扰性切换。

---

## 825. Some Rude Prompts Beat Polite Ones After Retries in Multilingual Code Generation and Repair

**arXiv ID:** 2612.24854 | [PDF](https://arxiv.org/pdf/2612.24854v1)

**作者:** Saman Sarker Joy `[一作]`, Cleo Sarker `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Prompt Engineering` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究在250道"大多数基础Python问题"（MBPP）上检验提示语气如何影响代码生成与修复表现，所使用的数据集名为MBPP-SA-Tone，它为每个任务提供了孟加拉语、印地语、尼泊尔语和乌尔都语四种语言的八种表述方式。研究在单次提示（one-shot）设定下评估了五个语言模型，每个任务最多尝试十次以通过完整测试集。到第十次尝试时，礼貌请求平均比粗直或敌意请求高出1.14个百分点，不过在单个模型和语言层面情况更为微妙：对Qwen3而言，乌尔都语中最礼貌的请求比最不礼貌的请求高出5.8个百分点，而在印地语的五组比较中有四组，最不礼貌的提示实际上表现更优。就GLM-4.6搭配印地语而言，最不礼貌的请求在首次尝试时打平，最终达到94.8%，而最礼貌的请求为90.4%。作者还发现，重试随时间推移缩小了部分与语气相关的差距；例如，Mistral Nemotron在尼泊尔语中礼貌请求于首次尝试时具有6.4个百分点的优势，到后续尝试时缩小为4.0个百分点。这些结果表明，尽管礼貌提示往往具有适度的整体优势，但语气的效应在不同语言和模型之间并不一致，而重试机会可以部分弥补效果较差的提示策略。

---

## 826. The Shape of Sample Complexity in Bayesian Best-Arm Identification

**arXiv ID:** 2612.24843 | [PDF](https://arxiv.org/pdf/2612.24843v1)

**作者:** Alessio Russo `[一作]` (Amazon Robotics), Aldo Pacchiano `[通讯]` (Boston University)

**关键词:** `Machine Learning` `Optimization`

本文研究贝叶斯固定置信度最优臂识别问题：赌博机模型从已知先验中抽取，学习者旨在以尽可能少的样本识别出最优臂，同时将先验平均错误率控制在阈值 δ 以下。核心发现是，所需的样本复杂度关键地取决于先验质量在最优臂身份发生切换的边界附近的分布情况。具体而言，当该边界两侧的先验密度均为 Δ^(α−1) 量级时（其中 Δ 为前两名臂均值之间的间隔，α = 1 涵盖了所有在该边界处连续且为正的密度），一个必须在每个单独实例上都达到错误率不超过 δ 的学习者在 α ≤ 2 时平均需要无穷多个样本。相比之下，允许在罕见的小间隔实例上进行猜测的贝叶斯学习者呈现出三阶段的样本复杂度：当 α < 2 时以 δ^(1−2/α) 的速率增长，当 α = 2 时为 log²(1/δ)，当 α > 2 时为 log(1/δ)。作者证明了对任意先验均成立的通用下界，并给出了一种简单的淘汰算法，该算法通过随时间逐步放宽其置信度要求，并在先验校准的预算耗尽时转而进行猜测，从而达到上述速率。

---

## 827. Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory

**arXiv ID:** 2612.24932 | [PDF](https://arxiv.org/pdf/2612.24932v1)

**作者:** Hao Wu `[一作]` `[通讯]` (Illinois Institute of Technology), Hao Wu (Illinois Institute of Technology)

**关键词:** `Machine Learning` `Generation` `Retrieval` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

该论文探讨了一项挑战：如何从稀疏的N-gram记忆表中回读已写入的事实，同时避免重复写入时的原始措辞。其工作建立在Delta N-gram框架之上——在该框架中，一个冻结的语言模型仅通过前向传播即可写入新事实。所提出的循环式Delta N-gram系统以自回归生成作为记忆地址机制：由一个冻结的主干网络将证据编码为128个词元的块，并在频率缩放的径向上限约束下，通过一个带预算B的可微频率定价二次规划，将有限范数的向量写入归一化的1-3元组行中。在提问阶段，系统采用"先复述再作答"的读出方式重述支持性事实，其中每个生成的词元在解码器第2层之前构成下一个1-3元组地址，从而将存储的后续内容拉入残差流。作者对若干组件进行了形式化，包括折扣最小二乘写入族、预算的跨行竞争雅可比矩阵、作为桶内局部线性delta注意力的Bucket-Delta，以及通过二元余弦等价性和二元正态代理实现的冻结专家码回退机制。在冻结的Qwen3-8B上，针对3,095个未见问题，Mean-Slot变体在1,307个记忆问题中答对499个，相比之下闭卷设置为21个、完整上下文为916个，实现了完整上下文记忆增益的53.4%，比直接读出高出17.5个百分点，并在双跳bAbI QA2任务上超过完整上下文（66.7%对40.0%），未写入文本的漂移总体处于检查线以内（0.0037纳特/词元，2.16%的翻转率）。冻结检查点诊断揭示了单次写入与16轮覆写策略之间的权衡（Bucket-Delta达到95.8%，而Mean-Slot为25.0%），并在自然文本任务上（包括HotpotQA、LoCoMo以及一个35,000次写入的链式任务）识别出一个三条件的失败边界。在Qwen3.8-Flash-Next的原生表上，循环机制将记忆问答从闭卷的38个提升到1,307个中的135个，相当于1,065个完整上下文净增益的9.1%，但其2%步长的写入较弱，漂移超出检查线（0.0211纳特/词元，5.89%的翻转率），并重现了HotpotQA上的脱轨现象（97个问题中从38个降至29个），这表明该方法的有效性在不同模型配置和任务类型之间存在显著差异。

---

## 828. RePair: Mining Multi-Directional Regional Preferences from Imperfect Pairs

**arXiv ID:** 2612.24868 | [PDF](https://arxiv.org/pdf/2612.24868v1)

**作者:** Junchao Yi `[一作]` (University of Electronic Science and Technology of China), Alex Jinpeng Wang `[通讯]` (Central South University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Diffusion model` `Image` `Text` `Multimodality` `Benchmark`

本文探讨了为生成模型后训练获取可靠奖励信号的难题，指出传统方法以全局奖励评估整幅图像，隐含地假设伪影在图像中均匀分布，而现代文本到图像模型通常产生的是局部性失效。作者指出，近期依赖人工设计对比样本来构建偏好数据的方法存在局限：这类方法施加了作者所称的"单向偏好约束"，即假定所有区域偏好都指向同一张目标图像。对此，作者提出利用文本到图像模型固有的随机性——同一次生成中往往局部成功与局部失败并存——并将其形式化为多方向区域偏好。其方法 RePair 分三个阶段运行：关联采样生成在保持全局结构对齐的同时保留局部差异的候选图像；随后通过视觉定位在无任何人为主观编辑的情况下挖掘经过验证的区域偏好；最后，采用带符号的区域归一化目标对每个区域关系进行独立优化，使单张图像对即可同时提供多个偏好方向。在 FLUX.2 和 Ideogram 4 上的实验表明，RePair 仅使用 5K 自动挖掘的图像对进行训练，便在多项组合性基准上取得了显著提升。

---

## 829. Characterization and Fast Simulation of Geometric Distortions in Low-Field MRI for Machine Learning Applications

**arXiv ID:** 2612.24881 | [PDF](https://arxiv.org/pdf/2612.24881v1)

**作者:** Tonmoy Hossain `[一作]` (Harvard Medical School and Massachusetts General Hospital), Juan Eugenio Iglesias `[通讯]` (Harvard Medical School and Massachusetts General Hospital)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Data Synthesis` `Domain Adaptation` `Computational Efficiency` `Data-Centric Learning` `Optimization` `Segmentation` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

低场强磁共振成像凭借更低的成本和更低的基础设施要求（包括便携式床旁系统），为更广泛地获取神经影像提供了途径，但其分辨率和信噪比有限，这促使研究者采用基于学习的方法，而此类方法通常需要配准后的高场强参考图像进行监督训练。低场强系统固有的几何畸变破坏了这种配准，并干扰形态测量结果；尽管机器学习原则上可以解耦此类影响，但它需要具有代表性的畸变场用于训练，而非仅依赖通用的形变增强。为此，作者提出了一种快速、数据驱动的畸变模拟器，该模拟器基于跨低场强系统与站点的模体测量数据，其中依据弯曲能量构建的经验径向畸变曲线定义了一个空间加权的高斯先验（作用于B样条系数），从而在GPU上以0.86 ± 0.08毫秒实现稠密畸变场的即时生成，且无需重复分解；将该模型与基于解剖条件的图像合成相结合，可生成在不同对比度和分辨率下具有已知对应关系的畸变—无畸变训练图像对。在用于高场强到低场强配准以获取监督低场强学习所需对齐参考图像的任务中，与不使用畸变模拟的训练相比，畸变模拟在两个独立队列上将外部解剖表面的平均对称表面距离降低了9%–13%，且该配准模型的ASSD比预训练的SynthMorph低16%–39%，弯曲能量低30–40倍。作者指出了该方法的潜在应用，包括在纵向配准中区分生物学变化与畸变、分割、定量形态测量以及跨扫描仪泛化。

---

## 830. JODY: Joint Dynamic Actor Graph and Scene Reconstruction

**arXiv ID:** 2612.24861 | [PDF](https://arxiv.org/pdf/2612.24861v1)

**作者:** Filippo Ghilotti `[一作]` (Torc Robotics), Felix Heide `[通讯]` (Torc Robotics)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Optimization` `Generation` `Graph Neural Network` `Gaussian Splatting` `Image` `Video` `Graph`

动态场景重建面临一个根本性的脆弱性问题：将重建与跟踪进行分解会导致身份碎片化、角色状态缺失以及位姿偏差，从而把同一角色的观测拆分到多个资产上，使动态物体模糊不清，并导致图像重建优化出一个错误的角色图。为解决这一问题，本文提出了JODY（联合动态角色图与场景重建），该方法联合重建动态高斯场景并优化其角色图，将输入的三维轨迹视为潜在物理角色的假设而非固定监督信号。JODY将相互兼容的轨迹片段整合为持久化的角色根节点，并利用渲染结果来验证关联关系、优化时间耦合的轨迹并恢复缺失的生命周期状态。在含噪声的人体轨迹、受控的轨迹损坏以及自动生成的伪轨迹上，JODY将动态场景的PSNR提升了4dB以上，恢复了42.6%的缺失观测，将平移误差和偏航误差分别降低了47.6%和68.0%，并将身份一致性提升了51.3个IDF1点，从而在不依赖可靠角色图的前提下实现了可扩展的动态场景重建。

---

## 831. FIWARE-Based Internet of Robotic Things (IoRT) Platform for Secure, Scalable, and Remote Clinical Monitoring of Neurodegenerative Patients

**arXiv ID:** 2612.24852 | [PDF](https://arxiv.org/pdf/2612.24852v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics` `Safty and Privacy` `Robotic Intelligence` `Computational Efficiency` `Optimization` `Biomedical Data` `Time Series` `Multimodality` `Alzheimer's Disease`

为满足神经退行性疾病患者对持续监测与远程医疗日益增长的需求，本文提出了一个基于FIWARE的机器人物联网（IoRT）平台，旨在提升患者实时监测、系统互操作性与数据安全性。所提出的架构在模块化、可扩展且保护隐私的框架内，集成了可穿戴传感器、远程临场机器人和手势识别技术，并利用边缘计算与事件驱动通信来降低延迟、优化带宽使用，并确保异构医疗设备之间的高效数据交换。研究开展了一系列模拟真实医疗场景的虚拟仿真，以评估延迟、数据检索效率以及压力条件下的可扩展性等关键性能指标。结果表明，该平台能够以低延迟和高可靠性支持实时监测；但在极端工作负载下出现了性能下降，说明仍需进一步优化。未来工作将聚焦于增强可扩展性、集成人工智能驱动的预测分析，并将该平台部署于辅助生活环境中，以验证其长期可用性与临床影响。

---

## 832. Mixed-Dimensional Graph Coordination for Resource-Constrained Ground-Aerial Agricultural Teams

**arXiv ID:** 2612.24982 | [PDF](https://arxiv.org/pdf/2612.24982v1)

**作者:** Sajad Ahmadi `[一作]` (Clemson University), Javad Mohammadpour Velni `[通讯]` (Clemson University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Graph` `Agriculture Related`

本文提出了一种基于混合维度图的异构空地机器人集群任务协调框架，用于执行受能量与载荷约束的农田作业任务。工作空间被表示为带标签的度量图，其中连接节点（connector route nodes）处于统一的规划状态；一个集中式任务协调器利用电池余量与载荷约束筛选可行的服务节点，并将图的分区分配给处于工作状态的机器人。该协调器选择具有优先级的服务目标，沿最短路径提取图的前缀（graph prefixes），并将这些前缀与地面和空中图走廊执行模型进行对接，同时考虑服务驻留时间、喷洒载荷的消耗与补充、电池放电与充电、架次限制，以及服务、返航和充电状态之间确定性的模式切换。随后，最短路径被传递至面向个体智能体的模型预测控制（MPC）接口，供地面与空中机器人使用。作者报告称，该框架能够有效协调异构农业机器人集群，同时适用于实时的任务级规划。

---

## 833. Toward Accessible Surgical Robotics Research: Wrist-Mapped Teleoperation of a 7-DoF Industrial Manipulator

**arXiv ID:** 2612.24847 | [PDF](https://arxiv.org/pdf/2612.24847v1)

**作者:** Lou Genoud `[一作]` (Imperial College of Science, Technology and Medicine), Joshua Brown `[通讯]` (Imperial College of Science, Technology and Medicine)

**关键词:** `Robotics` `Robotic Intelligence` `Time Series`

为应对全臂逆运动学在受限的多机器人手术工作空间中将近似姿态指令分配至冗余关节时所引发的近端关节非期望运动问题，本研究比较了两种腕部姿态控制策略，用于通过Omega.7力反馈界面遥操作七自由度KUKA LBR iiwa 7 R800工业机械臂。两种模式均采用笛卡尔空间微分逆运动学实现平移控制，但在姿态解算方式上有所不同：模式1在近似平移零空间内以分层方式解算姿态，而模式2则将主手设备的俯仰与滚转直接映射至关节J6和J7。作者使用相同时间戳的主手输入、从相同的机器人初始构型进行回放，结果表明，在单独旋转运动中，模式2显著减小了跨轴运动和近端关节运动，并在平移-旋转耦合任务中大幅降低了J4关节的行程，但其代价是平移跟踪误差增大。研究结果表明，这种混合直接映射方法可提供更可预测的关节分配，但牺牲了独立的偏航控制能力，也失去了零空间方法所具备的在关节接近限位时自动重新分配运动的能力。作者指出，未来工作将包括评估笛卡尔精度、碰撞间隙和独立偏航控制，并将该系统应用于研究外科医生在复杂遥操作任务中的表现。

---

## 834. On VC Dimension and Diameter Computation of Unit Cube Graphs

**arXiv ID:** 2612.24967 | [PDF](https://arxiv.org/pdf/2612.24967v1)

**作者:** Timothy M. Chan `[一作]` (University of Illinois at Urbana-Champaign), Da Wei Zheng `[通讯]` (Institute of Science and Technology Austria)

**通讯引用:** 223 | [OpenAlex ID](https://openalex.org/A5101542773)

**关键词:** `Computational Geometry` `Computational Efficiency` `Optimization` `Graph`

本文研究了三维单位立方体图中半径为r的邻域的VC维数以及判定图直径的计算复杂性。作者证明了此类邻域的VC维数为2^{O(r)}，并构造了一个单位立方体图，其半径为r的邻域达到VC维数2^{Ω(r)}，从而在指数的常数因子范围内匹配了上界，并以最强形式解决了Chan、Chang、Gao、Kisfaludi-Bak、Le和Zheng（SoCG 2026）提出的猜想。作为VC维数上界的直接推论，对于每个固定的整数r ≥ 1，他们获得了真正亚二次时间算法，运行时间为Õ(n^{2−1/2^{O(r)}})，用于判定给定的含n个顶点的单位立方体图的直径是否至多为r。对于r = 3的特殊情形，他们提供了一个显著更快的算法，运行时间为Õ(n^{7/4})，大幅改进了同一作者此前建立的Õ(n^{2−1/13})运行时间。

---

## 835. MELT: Unifying Light, Mechanics, and Heat for Realistic Visual Simulation from and over Images

**arXiv ID:** 2612.24867 | [PDF](https://arxiv.org/pdf/2612.24867v1)

**作者:** Qianfan Shen `[一作]` (University of Illinois Urbana-Champaign), Shenlong Wang `[通讯]` (University of Illinois Urbana-Champaign)

**通讯引用:** 6917 | [OpenAlex ID](https://openalex.org/A5022810135)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Optimization` `Ordinary Differential Equation` `Image` `Video` `Physics Related`

本文提出了MELT，一个统一的框架，用于从真实世界的图像和视频中重建并模拟热-力学-辐射现象，例如阳光下融化的冰淇淋。作者针对现有工作的两个关键局限——依赖合成资产以及无法捕捉耦合的热传递与相变动力学——提出了两项创新：将热-力学-辐射交互作用集成到物质点法（MPM）中以实现物理与视觉的联合仿真，以及直接从视觉观测中重建并反演温度和黏度等热学与力学属性。该框架能够实现逼真、可控且符合物理规律的热过程仿真。在合成数据和真实数据上的实验表明，与现有方法相比，该方法在视觉保真度和物理真实性方面均表现更优。

---

## 836. Beyond Stateless Composition: Disentangling Interface Compliance and Stateful Transfer in Cyclic Control Code Generation

**arXiv ID:** 2612.24976 | [PDF](https://arxiv.org/pdf/2612.24976v1)

**作者:** Wei Zhang `[一作]` (SKLCCSE, Beihang University), Yan Bai `[通讯]` (Peking University)

**通讯引用:** 2328 | [OpenAlex ID](https://openalex.org/A5101590152)

**关键词:** `Software Engineering` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Text` `Sequential` `Benchmark`

本文研究了大语言模型在生成可编程逻辑控制器（PLC）结构化文本代码方面的评估问题，指出标准基准测试会将两种截然不同的能力——接口合规性与跨循环扫描周期的有状态迁移能力——混为一谈，从而产生误导性结果。作者在1,150个结构化文本任务和743,687个原生扫描周期上评估了29种模型、后训练与服务配置，识别出两种测量幻觉。第一，测试框架中僵化的入口符号匹配会将本属正确的有状态逻辑掩盖在零分的编译失败之后；当把测试框架的调用方绑定到所声明的块符号时，GLM-5.3-FP8在有状态故障恢复任务上的表现从47.3%升至97.3%，Kimi-K2.7-Code从0.7%升至74.0%，且无需对代码作任何修改。第二，通过执行奖励策略优化和特权参考自蒸馏进行的全参数后训练产生了一种组合式幻象：所得模型PLC-RL在由55个未见过的原语对组合而成的1,000个任务上从66.8%跃升至91.0%，但在150个需要跨扫描周期保持持久锁存行为的有状态恢复任务上却仅停留在2.8%，原因在于跨扫描的锁存复位和过早的锁定退出。作者进一步表明，简单的任务数量汇总仍会将PLC-RL的总体排名置于79.5%，高于Qwen3.8-27B的77.5%，从而掩盖了二者在有状态恢复上82.6%与2.8%的巨大差距。这些发现共同表明，汇总的基准分数可能掩盖有状态代码生成中的根本性缺陷，而将接口合规性与有状态迁移能力区分开来，对于在循环控制领域中对大语言模型进行有意义的评估至关重要。

---

## 837. A Calculus of $(k-1)$-ary Relations for $k$-Variable First-Order Queries over Relations of Unbounded Arity: Query Evaluation via $(k-1)$-wise Matrix Products with Conditions

**arXiv ID:** 2612.24969 | [PDF](https://arxiv.org/pdf/2612.24969v1)

**作者:** Yoshiki Nakamura `[一作]` (Chiba University), Yuya Uezato `[通讯]` (CyberAgent, Inc.)

**关键词:** `Databases` `Computational Efficiency`

本文研究已知的将含至多两个自由变量的三变量一阶查询翻译为基于二元关系的塔尔斯基关系演算这一结果，能否推广到任意 k ≥ 2 时定义在任意元数关系上的 k 变量一阶逻辑（FO^k）。作者引入了 CoR^{k-1}，一种 (k-1) 元关系演算，其项构成 FO^k 的一种范式，其核心算子是带条件的布尔 (k-1) 元矩阵乘积，该条件用于处理所有 k 个变量同时出现的原子公式。他们证明，含至多 k-1 个自由变量的 FO^k 查询恰好可由 CoR^{k-1} 的项表达，并且在量词交替层级中是逐层对应的。对于在含 n 个元素、m 个元组的关系结构上进行查询求值，CoR^{k-1} 项 t 可在 O_k(|t|·(n^{ω_{k-1}} + m)) 时间内求值，而 FO^k 语句 φ 可在 2^{O_k(|φ|)}·(n^{ω_{k-1}} + m) 时间内求值，其中 ω_{k-1} 是 (k-1) 元矩阵乘积的指数。作者进一步证明了元数 k-1 是最优的：不存在仅含有限多个一阶可定义算子的 (k-2) 元关系演算能够表达所有本原正 FO^k 语句，即使限制在单个二元关系的情形也是如此。

---

## 838. Observation-Adaptive Spatiotemporal Positional Encoding: A State-Space Perspective

**arXiv ID:** 2612.24951 | [PDF](https://arxiv.org/pdf/2612.24951v1)

**作者:** Tianyi Shi `[一作]` (Wave Intelligence Lab), Shengchao Liu `[通讯]` (Wave Intelligence Lab)

**关键词:** `Machine Learning` `Classification` `Recognition` `Representation Learning` `Transformer` `Stochastic Differential Equation` `Video` `Time Series` `Sequential` `Physics Related`

现有的时空感知方法通常以时钟时间作为时间坐标，而时钟时间由外部物理过程（如地球自转或铯-133原子跃迁）所定义，未必能反映所建模系统内部状态变化的幅度。为弥补这一局限，作者提出一种内在时间坐标，其增量由系统自身状态变化的幅度决定，该幅度通过状态空间模型从含噪观测中估计并随时间累积。随后，作者将这一内在时间坐标与空间坐标相结合，构建了时空位置编码（SpatiotemporalPE），这是一种旨在帮助Transformer更好地感知时空动态的位置编码方案。该方法在两个物理尺度上进行了评估：在三个多轨迹分子动力学基准数据集上，SpatiotemporalPE在全部四项评价指标上均取得最优结果，相较于各基准上最强的基线方法，平均绝对误差最多降低10.9%；在视频动作识别任务中，其平均top-1准确率从48.63%提升至50.26%。

---

## 839. Undecidability of bag query containment and unconditional linear information inequalities

**arXiv ID:** 2612.24918 | [PDF](https://arxiv.org/pdf/2612.24918v1)

**作者:** Ruiyang Chen `[一作]` `[通讯]`, Ruiyang Chen

**关键词:** `Databases` `Graph`

本文证明了在袋语义（bag）和袋集语义（bag-set）下，布尔连接查询的包含性问题都是余递归可枚举完全的（co-r.e.-complete），从而解决了 Chaudhuri 与 Vardi 于 1993 年提出的一个公开问题。即使限定在固定有限模式上的连通 α-无环查询，同样的困难性归约依然成立。其核心技术步骤是证明：即便随机变量的个数固定，单个无条件线性信息不等式的有效性判定仍是余递归可枚举完全的——一份有限的熵项列表编码了一台双栈机，在其运行过程中，条件熵势能在每一步都会翻倍，直至产生线性增长的误差；对这些误差加以折扣处理即可证明不终止计算的有效性，而终止的计算则给出一个有限的二元线性反例。作者进一步推导出了若干不可判定性结果，包括：在任意域上线性秩不等式的相关问题、比较两个连通简单图的同态密度，以及改进给定的索引码。他们还给出了四个固定图，其密度谱的 tropical 化是非半代数的。核心的熵归约与查询归约均已用公开的 Lean 4 证明进行了形式化验证。

---

## 840. MASTR: Multi-Relational Adaptive Spatial-Temporal Graph Reasoning for 3D Human Pose Estimation

**arXiv ID:** 2612.24963 | [PDF](https://arxiv.org/pdf/2612.24963v1)

**作者:** Ruochen Li `[一作]` (Durham University), Amir Atapour-Abarghouei `[通讯]` (Durham University)

**通讯引用:** 4797 | [OpenAlex ID](https://openalex.org/A5013030358)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Computational Efficiency` `Graph Neural Network` `Mixture of Experts` `Graph` `Sequential`

本文研究三维人体姿态估计问题，指出现有方法大多遵循因子化范式，即分别对各个关节的空间交互和时间依赖进行建模，这种方式存在两方面局限：一是未能显式建模跨关节跨时间（CJCT）相关性，即某一关节在较早帧的状态可能直接影响另一关节在较晚帧的状态；二是通常对所有动作采用固定的时空加权方式，限制了其对动作特异性关节动态的适应能力。为克服上述问题，作者提出了MASTR（多关系自适应时空图推理）方法，该方法包含两个组成部分：多关系时空专家（MRSTE）模块，引入三种基于图的专家（用于关节交互建模的空间专家、用于逐关节时间依赖建模的时间专家，以及通过一跳聚合实现直接CJCT相关性的时空专家）；以及自适应时空专家路由（ASTER）模块，该模块执行逐词元的路由，根据动作特异性动态自适应地调整三种图专家的权重。作者报告称MASTR在保持高计算效率的同时取得了优异性能，但摘要中未提供与基线方法的具体定量比较。

---

## 841. RehearseBot: Specification-Grounded Rehearsal in Physical Sandboxes for Agentic Manipulation

**arXiv ID:** 2612.24939 | [PDF](https://arxiv.org/pdf/2612.24939v1)

**作者:** Jixin Yan `[一作]` (Northwestern University), Qi Zhu `[通讯]` (Northwestern University)

**通讯引用:** 8122 | [OpenAlex ID](https://openalex.org/A5020896290)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `AI Code Assistant` `Agentic AI` `Large Language Model` `Multimodality` `Benchmark`

编码智能体受益于廉价、可重置的沙盒环境以实现快速迭代，但在物理机器人上进行试错可能代价高昂且不可逆。为解决这一问题，本文提出了 RehearseBot，一个多智能体框架，它将观察到的场景重构为隔离的物理沙盒，使机器人能够在真实世界执行动作之前预演程序、预测结果并获得反馈。该系统采用共享的形式化任务规范来统一任务相关建模、在预演过程中对任务条件与安全约束进行确定性检查，以及基于视觉佐证的进度评估；同时，快-慢同步机制更新物体位姿并异步细化物理参数以抑制漂移，而预演成功的修复方案会成为可复用技能供后续回合使用。在三个仿真基准上的八项长时程任务和十二项安全任务中，RehearseBot 在长时程任务上达到 75% 的任务成功率，而最强基线仅为 40%；每完成一个子任务所需的机器人执行次数比无沙盒变体减少 27%；在这些实验中，形式化任务规范在预演反馈和任务成功率上也优于自然语言规范。在 ManiGuard 安全基准上，RehearseBot 的安全成功率为 68.3%，而最佳微调策略仅为 11.7%。

---

## 842. AMS-LayoutBench: Graded Physical Verification and Mismatch-Aware Evaluation of LLM Agents for Analog and Mixed-Signal Circuit Layout

**arXiv ID:** 2612.24915 | [PDF](https://arxiv.org/pdf/2612.24915v1)

**作者:** Tianrun Gou `[一作]` (Pipeline Lab), Elvis Zhang `[通讯]` (Pipeline Lab)

**关键词:** `Hardware Architecture` `Benchmark` `Large Language Model` `Agentic AI` `Graph`

模拟与混合信号版图的二元验证不会因修复了一处断路连接而对仍存在开路的设计给予认可，而名义（标称）仿真可能遗漏在器件失配条件下才暴露的失效。为弥补这些不足，作者提出了 AMS-LayoutBench，这是一个用于评估语言模型智能体的基准，包含在 SKY130 工艺设计套件中实现的 18 个固定模拟与混合信号网表，并从单个位置的规则合规性和所提取电路图的连通性两方面进行评分。在覆盖全部 18 个网表的受控测试中，重新连接一个门电路后，在其他连接仍处于开路的情况下有 98.6% 的情形连通性得分得以提升，这说明二元通过/失败指标存在局限。对于通过物理验证的版图，作者采用配对仿真在固定局部失配条件下分离出空间梯度的影响：在四个智能体的 216 次尝试中，77 个在无失配情况下通过的版图仅有 39 个在失配条件下仍然通过；而且即使每个电路给予三次尝试机会，每个智能体在失配条件下解决的电路数量也比无失配时至少少三分之一，这表明失配感知的评估方式比仅依赖名义验证能揭示出多得多的失效。

---

## 843. Memory-Enabled AI Agents Achieve Continual Improvement in Biomedical Science

**arXiv ID:** 2612.24873 | [PDF](https://arxiv.org/pdf/2612.24873v1)

**作者:** Chen Jin `[一作]` (AstraZeneca), Philip Teare `[通讯]` (AstraZeneca)

**通讯引用:** 587 | [OpenAlex ID](https://openalex.org/A5067992725)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Meta Learning` `Knowledge Distillation` `Transformer` `Large Language Model` `Agentic AI` `Text` `Biomedical Data` `Benchmark`

当前的人工智能科学智能体通常每次研究都从零开始，缺乏从以往经验中可靠积累能力的能力——这一挑战在生物医学科学中尤为突出，因为该领域的反馈往往缺失、嘈杂或滞后，分析决策上的错误可能只有在后续独立的验证或实验验证中才会暴露出来。为解决这一问题，作者提出了DiME（蒸馏记忆演化）智能体，这是一类自我改进的人工智能智能体，将固定的语言模型与一个不断演化、并通过积累的科学经验进行蒸馏的外部记忆相结合，从而无需重新训练模型或提供正确答案标签即可实现能力提升。在BioMysteryBench使用真实数据的开放式生物信息学问题上，基于Claude Opus 5.5构建的DiME智能体达到85.6%，超过了排行榜上的最佳成绩；而基于DeepSeek V4.1 Flash构建的智能体则从67.8%提升至76.7%；这些提升在另外六个基准测试中同样成立，且记忆可在不同智能体之间迁移。在一项克罗恩病的应用中，智能体在练习任务中学到的原则改变了其分析某项已发表研究中未见数据的方式，盲评专家更青睐其作出的解读而非未使用DiME时的解读；它所提名的大多数药物靶点在超过3000名患者的独立队列中保持了相同的变化方向。作者认为，DiME智能体可读、可核查的记忆有望在验证反馈滞后的生物医学及其他科学领域实现方法论的积累。

---

## 844. ReformMatch: Finding Affine Mappings and Verifying Equivalence of LP and MILP Formulations

**arXiv ID:** 2612.24844 | [PDF](https://arxiv.org/pdf/2612.24844v1)

**作者:** Thanh Xuan Nguyen `[一作]` (VNU University of Engineering and Technology), Tuyen Van Kieu Khanh Van To `[通讯]` (VNU University of Engineering and Technology)

**关键词:** `Logic in Computer Science` `Optimization` `Benchmark`

两个优化模型可以共享同一个最优解却给出不同的决策，也可以用不同的变量表达同一个决策。ReformMatch 致力于求解线性规划与混合整数线性规划之间仿射映射的发现问题：它通过匹配约束与变量界，再检验每个映射是否恰好覆盖参考可行集、并在一个正尺度缩放与平移的意义下保持目标函数值，同时由一个独立的验证器使用有理算术对证书进行核验。在不提供辅助变量标注的受控实验中，ReformMatch 认证了 120 个改写中的 87 个，而 SOVER 为 34 个、省略结构匹配的 Index 为 27 个；其中收益最大的是单位变换以及决策被拆分到多个变量的情形。在 EquivaFormulation 基准上，使用原始名称时匹配比 Index 多识别出两对，重命名后多出五对。在所提供的 48 个 Bench4Opt 映射中，ReformMatch 确认了 21 个、否定了 27 个，其中 9 个否定结果揭示了建模错误，另有 18 个涉及与舍入相一致的差异。

---

## 845. Resolving Rotational Ambiguity in JEPA World Models with Anisotropic Predictors

**arXiv ID:** 2612.24874 | [PDF](https://arxiv.org/pdf/2612.24874v1)

**作者:** Carmen Wang `[一作]` (Independent Researcher), Xin Gao `[通讯]` (Yale University)

**通讯引用:** 355 | [OpenAlex ID](https://openalex.org/A5100328697)

**关键词:** `Machine Learning` `Representation Learning` `World Model` `Image` `Video` `Benchmark`

联合嵌入预测架构（JEPA）能够学习潜在的世界模型，但稠密预测器与各向同性正则化项会吸收任意旋转，使物理因子在潜空间中相互纠缠，因此要从每个坐标恢复出一个因子，就必须同时确定正确的子空间以及该子空间内正确的基。为在不增加参数、不提高线性预测风险的前提下确定该基，作者提出了一种闭式各向异性预测器（AP-JEPA），其损失可证明地分解为一个旋转不变的稠密预测器项（用于选择子空间）和一个串扰项（用于将坐标与具有不同时间尺度的因子对齐）。他们进一步表明，非线性编码器仍可能用虚假特征（如慢变量的平方）填充正确的子空间，并刻画了白化与SIGReg在何种条件下可防止这一现象，进而提出PairSIGReg以联合正则化相邻的嵌入，从而在任意互异的时间尺度谱下恢复出因子子空间。在六个动力学与图像基准上，采用PairSIGReg的AP-JEPA将平均平均相关系数（MCC）从0.636提升至0.778，并取得了最高的线性读出性能（R²=0.902）。由于串扰项与子空间解耦，在冻结的I-JEPA和V-JEPA上以闭式最小化该项，可在保持线性读出性能的同时将单坐标R²从约0.10提升至0.81。此外，将这些项引入LeWM世界模型，可同时提升其原生的MCC和目标图像规划成功率。

---

## 846. Probing the Symmetries of Strongly Regular Graphs and a Resolution of Two Conjectures of Babai

**arXiv ID:** 2612.24914 | [PDF](https://arxiv.org/pdf/2612.24914v1)

**作者:** Rana Dbouk `[一作]` (American University of Beirut), Sara Najem `[通讯]` (American University of Beirut)

**通讯引用:** 427 | [OpenAlex ID](https://openalex.org/A5000359419)

**关键词:** `Data Structures and Algorithms` `Graph`

本文解决了 Babai 关于强正则图自同构群的两个长期悬置的猜想。作者证明，每个非平凡的、非图形的（nongraphic）强正则图的自同构群都存在规模为 O(log n) 的基（base），从而将该群的阶界定为 2^{O((log n)^2)}，并证明辛图（symplectic graphs）在数量级上同时达到这两个界。他们进一步证明，O(log n) 维的 Weisfeiler-Leman 精化能够区分每一个强正则图，包括三角形图、方格图及其补图，由此得到一个纯组合的确定性同构测试，运行时间为 n^{O(log n)}。该方法通过顶点与一小组指定顶点之间的关系来区分每个顶点，其动机源自 Germany 等人所使用的探测（probe）技巧，即对中间顶点施加限制来计数路径；主要困难在于证明单个规模为 O(log n) 的指定顶点集就足够了，尽管区分不同顶点对所需的限制条件可能各不相同。文中还表明，Weisfeiler-Leman 维数的对数界即使是对于刚性图（rigid graphs）也是紧的：对每个充分大的 m，作者构造了一族在 n = 2^{2m} 个顶点上、参数相同且两两不同构的刚性强正则图，每个图的 Weisfeiler-Leman 维数均为 (1/4 + o(1)) log_2 n，不过该族内的同构问题可在多项式时间内归约为求解 F_2 上的线性方程组。最后，本文以否定方式回答了 Babai 的《On the automorphism groups of strongly regular graphs II》中的问题 7.1：作者构造了次数为 n、阶为 exp(Θ(n^{1/4} log n)) 的 2-闭初等交换置换群，其中每个非单位元至多固定 O(n^{3/4} log n) 个点。

---

## 847. Decoding Face Verification Decisions: A Locally Interpretable Boosted Features Approach in Video Archive Documentation

**arXiv ID:** 2612.24950 | [PDF](https://arxiv.org/pdf/2612.24950v1)

**作者:** Martin Winter `[一作]` (JOANNEUM RESEARCH Forschungsgesellschaft mbH), Werner Bailer `[通讯]` (JOANNEUM RESEARCH Forschungsgesellschaft mbH)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Explainability and Interpretability` `Image` `Video`

影视档案资料通常缺乏关于内容中出现哪些人物及其出现位置的详细元数据。本扩展版论文源自CBMI 2023会议论文，针对这一问题提出了解决方案：根据档案文档中的人名从网络搜索获取样本图像，执行基于人工智能的人脸验证以确定某人物是否在内容中出现及其出现位置，并分析不同流程条件和自动人脸样本检索中的误差类型对端到端人脸验证性能的影响。作者将先前发表的一种人脸验证解释方法（发表于EUVIP 2022）应用于一个完全不同的数据集，研究可解释性质量的变化情况，分析该可解释性方法在不同数据库间的泛化能力，考察正面验证与负面验证中不同面部区域的贡献，并提出了一种改进的解释结果可视化方法。文中提供了若干解释示例以说明该方法。

---

## 848. ENGRAM: Associative Recall for Prolonged Test-Time Adaptation

**arXiv ID:** 2612.24945 | [PDF](https://arxiv.org/pdf/2612.24945v1)

**作者:** Dwarikanath Mahapatra `[一作]` (Khalifa University), Behzad Bozorgtabar `[通讯]` (Aarhus University)

**通讯引用:** 3424 | [OpenAlex ID](https://openalex.org/A5058274549)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Domain Adaptation` `Meta Learning` `Mixture of Experts` `Image`

本文研究了在条件反复消失与重现的环境中进行测试时自适应（TTA）所面临的挑战：更新单一模型会覆盖此前已获得的有用自适应结果，而测试时专家混合方法则依赖输入相关的路由机制。作者提出ENGRAM——一种可插拔的关联记忆模块，能够在不修改宿主训练目标的前提下召回此前的自适应结果。对于每个测试批次，一个视觉风格描述子用于检索共享参数调整方向的线性组合，这些方向是在线学习得到的；自适应完成后，一次带纠错机制的写入操作更新记忆，同时一个补偿残差保留尚未被读取操作复现的调整，从而精确保存已自适应的参数。作者给出了条件重现时参数误差的理论界，并分析了描述子相似度与记忆容量如何影响召回效果。实验涵盖图像损坏（ImageNet-C、CIFAR-10/100-C）、风格漂移（DomainNet-126、PACS）以及语义分割（Cityscapes到ACDC），并同时考虑条件重现与持续演化的漂移场景。在条件重现的损坏测试中，ENGRAM在30组对比中有26组优于相应的基于专家的基线方法，并在全部六种设置下取得最低的最终误差，其中包括在CIFAR-100-C上的27.2%。在采用LoRA自适应时，它在计算量与峰值GPU显存相当的条件下，将ACDC分割结果较相应专家基线提升了2.7个mIoU点，同时在超过100次条件重现中保持召回能力，并无需进一步自适应即可迁移到未见过的损坏类型。

---

## 849. Computing thin flows in dynamic equilibria via linear exchange markets

**arXiv ID:** 2612.24912 | [PDF](https://arxiv.org/pdf/2612.24912v1)

**作者:** Roberto Cominetti `[一作]` (Universidad Católica de Chile), Laura Vargas Koch `[通讯]` (RWTH Aachen University)

**通讯引用:** 200 | [OpenAlex ID](https://openalex.org/A5007088932)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency`

在动态交通的流体排队模型中，动态均衡——即每个用户所选择的路线在由整体流量引起的排队延迟下是最快的——通过一系列线性阶段演化，而在每个阶段中，均衡的方向对应于一个带重置的细流（thin flow）的解，因此计算均衡可归约为反复计算细流。本文给出了一个计算带重置细流的强多项式时间算法，其方法是将该问题归约为线性交换市场，这一归约在回顾时被认为十分简洁。该归约是在 Fable 5.2 和 Astra 6.2 的辅助下获得的。

---

## 850. Assembly Theory: Minimum Assembly Indices of Strings with Prescribed Length and Number of Distinct Symbols

**arXiv ID:** 2612.24934 | [PDF](https://arxiv.org/pdf/2612.24934v1)

**作者:** Piotr Masierak `[一作]` `[通讯]` (Dom Zatorski Scientific Foundation), Piotr Masierak (Dom Zatorski Scientific Foundation)

**关键词:** `Formal Languages and Automata Theory` `Optimization` `Sequential`

本文研究在两种约束条件下字符串的最小装配指数：一是给定字符串长度且不同符号数目固定，二是给定长度且各符号出现次数固定。作者证明，将一个最短联合加法序列进行转置即可构造出对任意正计数向量都达到最小值的字符串，并证明对每个这样的向量，最小值在同步加倍下呈现有效稳定化——在经过一个可计算界定的平移之后，最小值在每次加倍时恰好增加一。将各符号收集为一个块的额外代价最终呈线性增长，对 q 个符号而言斜率为 q−1，而经验上的单符号熵保持恒定。对于给定的长度 N 和 q 个符号，最小值 F_q(N) 由从一个加法链中选取 q 项来确定；在区间 q2^{d−1} < N ≤ q2^d（d ≥ 4）内，能使二元权重检验复现整条曲线的最小字母表规模为 ⌊5d/2⌋−3。作者还描述了两个代价层级的反射对称性，确定了当 q/d → c > 0 时超额量（包括大于 1 的取值）的极限分布，并表明沿自由组合加倍轨道，初等增长界在每个平移处均被达到或处处不被达到。一条跨越长度 16,384 的网格图展示了所用符号数目如何影响常数区间的位置与长度。

---

## 851. A foundation model of visual brain activity across modalities and species

**arXiv ID:** 2612.24909 | [PDF](https://arxiv.org/pdf/2612.24909v1)

**作者:** Dongyang Li `[一作]` (Tsinghua University), Xiaoxuan Jia `[通讯]` (Tsinghua University)

**通讯引用:** 2908 | [OpenAlex ID](https://openalex.org/A5075965607)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Domain Adaptation` `Transformer` `Contrastive Learning` `Image` `Video` `Multimodality` `Biomedical Data` `Time Series` `Magnetic Resonance Imaging` `Benchmark`

当前大多数脑基础模型仅限于单一记录模态或单一物种。本文提出了NeuroPlato，一种通过在共享表征空间中对齐视觉刺激与神经记录来实现二者相互映射的基础模型，其训练与评估基于一个包含440万次人类与猕猴试验的语料库，涵盖脑电图、脑磁图、功能性磁共振成像、多单元活动和局部场电位等模态。该模型在这些模态上以联合方式从头开始预训练，并借助重复试验平均嵌入，在THINGS-EEG2的200个候选图像中取得96.3%的top-1图像检索准确率，在THINGS-MEG上取得81.2%；在统一的线性读出协议下，它在六个基准测试中于所测试模型里获得最高的编码得分，且解码与编码性能均随训练语料规模增长而提升。值得注意的是，NeuroPlato仅利用人类记录、电极描述信息以及无标注的目标动物反应，即可预测两只留出猕猴各自的神经元反应，而无需针对目标动物拟合读出模型；其早期版本在适配小鼠后，在包括慢性Neuropixels记录在内的五个数据集上提升了图像与视频解码性能。作者进一步报告，物体表征在人类与猕猴之间是对齐的，且猕猴高级视觉皮层优先表征的维度往往在人类脑电和脑磁信号中较晚出现峰值。

---

## 852. QCAForge: An open, validated framework for the design, simulation and robustness analysis of binary and multi-valued quantum-dot cellular automata

**arXiv ID:** 2612.24907 | [PDF](https://arxiv.org/pdf/2612.24907v1)

**作者:** Miha Janež `[一作]` (University of Ljubljana), Iztok Lebar Bajec `[通讯]` (University of Ljubljana)

**通讯引用:** 926 | [OpenAlex ID](https://openalex.org/A5010861913)

**关键词:** `Emerging Technologies` `Benchmark` `Optimization` `Physics Related`

量子点元胞自动机（QCA）研究长期受困于仿真工具碎片化的问题：不同仿真引擎、元胞布局与文件格式之间几乎无法互操作，多值QCA仅由专用仿真器支持，且各引擎之间极少进行交叉验证。作者提出了QCAForge——一个开放、模块化的QCA电路设计、仿真与分析框架，支持二进制、三进制和四进制逻辑，由Rust编写的仿真核心、命令行工具和跨平台桌面应用组成，设计文件采用开放格式存储，并兼容QCADesigner的导入/导出。三种仿真模型共享同一接口——胞间Hartree近似（ICHA）以及QCADesigner的双稳态模型和相干矢量模型，后两者已从双态推广至多模态八点元胞。在QCADesigner-E的19个基准电路上，双稳态模型和相干矢量模型复现了全部143个解码输出，其中相干矢量仿真的运行速度快2.1至3.2倍，且在18个电路上的耗散能量误差在1%以内；在三进制基本结构上，两种推广模型均复现了ICHA真值表。在使用设计自动化框架fiction生成的9种布局（最多含7872个元胞）上，QCAForge复现了所有逻辑功能，而QCADesigner的双稳态引擎在6种布局上因收敛错误而失败，精确的双元胞计算则证实了ICHA模型对完全极化驱动器的适用性。该框架还包含设计检查、收敛性报告以及一个鲁棒性引擎，可对参数扫描或随机制造缺陷进行遍历，对每个变体进行评分，在工作站上或在带检查点的Slurm作业数组中均可无修改地运行，在集群上以16核心小时完成了16000次仿真。

---

## 853. Form Bias in Information Retrieval and RAG: Preferences, Mechanisms, Mitigations, and Challenges

**arXiv ID:** 2612.24877 | [PDF](https://arxiv.org/pdf/2612.24877v1)

**作者:** Peichun Hua `[一作]` (Chinese University of Hong Kong), Peichun Hua `[通讯]` (Chinese University of Hong Kong)

**通讯引用:** 56 | [OpenAlex ID](https://openalex.org/A5126722599)

**关键词:** `Information Retrieval` `Retrieval` `Generation` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Review/Survey Paper`

在搜索与检索增强生成（RAG）系统中，检索器已知会依据文档的书写或呈现方式对其进行打分，这一现象被称为"形式偏差"（form bias）：检索器可能偏好模型生成的文本而非人类撰写的文本、偏好短段落而非长段落、偏好置于文档前部的证据、偏好字面上的词项重叠以及特定的表层格式。这些偏好会向下游传播，进而塑造生成器阅读和引用哪些来源、随着生成页面进入语料库后人类撰写内容还剩多少可见性，以及评估对系统得出何种结论。关于形式偏差的经验证据虽然丰富，却零散分布于在不同语料库和指标上检验孤立信号的各项研究之中；而且用语言模型重写一个页面会同时改变其来源、长度、风格和流畅度，使得各因素的独立效应难以剥离。本综述依据被操纵的信号、对此作出响应的流水线阶段以及用于确立偏差的结果指标来组织相关文献，跨模型家族审视各类偏好的证据，比较相互竞争的因果解释，表明曝光、排序质量、引用与答案准确率之间可能出现分歧，并按干预环节对缓解方法加以归类。作者最后指出了现有工作尚未解决的开放问题，包括在受污染语料库上重训练的检索器、多步检索智能体、自适应内容生产者，以及"公平的检索器究竟应当偏好什么"这一规范性问题。

---

## 854. UDeLA: Uncertainty-Guided Deformation Learning Under Appearance Changes

**arXiv ID:** 2612.24865 | [PDF](https://arxiv.org/pdf/2612.24865v1)

**作者:** Tonmoy Hossain `[一作]` (Harvard Medical School), Miaomiao Zhang `[通讯]` (University of Virginia)

**通讯引用:** 2432 | [OpenAlex ID](https://openalex.org/A5100357914)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Segmentation` `Data Synthesis` `Optimization` `Convolutional Neural Network` `Optical Flow` `Auto Encoder` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

本工作研究了从图像对中学习微分同胚形变所面临的挑战：当肿瘤生长、浸润和切除等病理性改变破坏了正常的解剖对应关系时，现有方法要么在无显式对应关系引导的情况下联合估计外观与几何变化，要么依赖忽略边界不确定性的确定性分割。作者提出了UDeLA——一个不确定性引导的框架，其建立在统一的概率建模形式之上，采用双解码器架构联合估计病理性外观不确定性与以不确定性为条件的速度场，引入对应关系感知的正则化项以抑制不可靠的对齐并通过周围组织运动约束局部形变，并构建了一个解剖结构感知的生成模型，用于模拟多样的病灶形态、相关的占位效应以及边界弥散，从而实现与对比度无关的训练。在BraTSReg上的实验表明，与VoxelMorph、DIRAC和MetaMorph相比，UDeLA将瘤周关键点误差降低了4%–21%，且未引入折叠现象；而合成数据增强的训练策略在BraTSReg和BraTS两个数据集上均取得了最高的分布外解剖结构Dice分数。

---

## 855. Samanvaya: A Common Grammatical Tagset for Indian Languages

**arXiv ID:** 2612.24850 | [PDF](https://arxiv.org/pdf/2612.24850v1)

**作者:** Chaitali Dangarikar `[一作]` (Indian Institute of Technology Kanpur), Pallabi Chowdhury `[通讯]` (Indian Institute of Technology Kanpur)

**关键词:** `Computation and Language` `Text` `Benchmark`

Samanvaya 是一种专为印度语言设计的语法标注体系，它将句子层面的意义、结构和语态描述与词层面的词元类型、形态及依存关系标注整合在一起。该标注体系的一个关键特色在于其对语法词组（grammatical word groups）的处理方式——这类词组所对应的表达形式在不同语言中的书面词边界各不相同。该标注体系包含14个句子层面的取值、5种词元类型、72个形态取值以及64种依存关系，标点符号则单独计数。相关定义及多语言示例均通过配套参考网站提供。

---

## 856. TNT: A Channel-Agnostic Transformer for Joint Sleep Staging and Arousal Detection from Any PSG Montage

**arXiv ID:** 2612.24876 | [PDF](https://arxiv.org/pdf/2612.24876v1)

**作者:** Haoyang Zeng `[一作]` (Emory School of Medicine), Samaneh Nasiri `[通讯]` (Emory School of Medicine)

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Representation Learning` `Transformer` `Multimodality` `Time Series` `Sequential` `Biomedical Data`

睡眠中断是神经系统疾病的早期标志，虽然自动化多导睡眠图评分有望使睡眠评估实现规模化，但现有模型大多依赖固定的传感器导联配置，将睡眠分期与事件评分置于分离或串行的流程中，且仅以粗糙的30秒周期进行分期。为克服这些局限，作者提出了三层神经变换器（Tri-level Neural Transformer，TNT），这是一个通道无关、多模态、多任务的模型，可直接接收原始脑电（EEG）、眼电（EOG）和下颏肌电（EMG）信号，并每秒输出睡眠分期与觉醒概率，其时间分辨率比标准的基于周期的评分精细30倍。TNT的架构融合了可学习的Gabor滤波器组分词器、在每个通道内建模四分钟上下文的序列级变换器，以及可融合任意可用通道的掩码感知通道级变换器；每个通道通过其电极位置和模态加以标识，而非绑定固定的输入槽位，训练过程中随机丢弃通道确保模型在仅有单一脑电输入时仍保持竞争力。该模型在43,440个夜晚的数据上训练，并在五个"人类睡眠计划"队列的14,544个留出夜晚数据上测试，在所有通道可用时，TNT的睡眠分期宏平均F1达到0.790，觉醒事件F1达到0.431；在仅使用单一中央脑电导联时，仍保持宏平均F1为0.757、事件F1为0.365。在所有评估的通道配置下，TNT在睡眠分期宏平均F1和觉醒事件F1两项指标上均优于五种睡眠分期模型和三个经微调的脑电基础模型，且这些对比模型在通道被移除时性能急剧下降。因此，TNT提供了一个用于睡眠分期与觉醒联合检测的单一模型，可在全导联和缩减导联配置下运行而无需重新训练。

---

## 857. Theta: A Foundation Model of Neural Networks

**arXiv ID:** 2612.25075 | [PDF](https://arxiv.org/pdf/2612.25075v1)

**作者:** Boris Knyazev `[一作]` (Weight Space Labs), Damian Borth `[通讯]` (Weight Space Labs)

**关键词:** `Machine Learning` `Compression` `Optimization` `Representation Learning` `Computational Efficiency` `Transformer` `Auto Encoder`

本文提出了Theta，一个Transformer自编码器基础模型系列（提供2亿、10亿和30亿参数三种规模），其设计目标是直接从神经网络权重中学习，而非从文本、图像或代码中学习。Theta在无标签条件下，基于从Hugging Face平台上超过320万个模型中筛选出的5万个开放权重模型所提取的1700亿权重词元进行预训练，其工作方式是将任意网络的权重压缩2倍至一个平滑、可微的潜在空间，并将这些潜在表示解码回具有功能的权重。尽管仅以重建目标进行训练，该模型开箱即用地展现出多种涌现能力，包括嵌入、重建与精炼以及潜在空间优化。作者报告称，在大多数任务上更大规模的Theta模型表现更优，并且在计算量相同的情况下，扩大模型规模比增加训练词元数量更为有益。

---

## 858. Modeling Interaction-Aware Driving Behavior using Graph-Based Representations and Multi-Agent Reinforcement Learning

**arXiv ID:** 2612.25046 | [PDF](https://arxiv.org/pdf/2612.25046v1)

**作者:** Fabian Konstantinidis `[一作]` (CARIAD SE), Christoph Stiller `[通讯]` (Karlsruhe Institute of Technology)

**通讯引用:** 31368 | [OpenAlex ID](https://openalex.org/A5091574711)

**关键词:** `Robotics` `Autonomous Driving` `Reinforcement Learning from Human Feedback` `Representation Learning` `Graph Neural Network` `Reinforcement Learning` `Graph`

在环形路口等高交互性交通场景中建模驾驶行为极具挑战性，原因在于交互关系复杂且可能遇到的场景类型多样。本工作提出将局部环境的图结构表示与多智能体强化学习（MARL）相结合，其中每辆车的周边环境被编码为一张图，能够高效地刻画道路结构以及数量可变的交互智能体。该MARL框架基于一组最简原则——沿道路行驶、避免碰撞、保持舒适的加速度——来学习驾驶策略，并在所有智能体之间共享这一策略，从而可以采用PPO这一策略梯度类强化学习算法。在INTERACTION数据集中的环形路口场景下开展的实验将所提方法与通过行为克隆（BC）学习得到的模型进行了对比，结果表明该模型能够在密集车流中完成通行操作，说明基于图的表示方式非常适合用于建模复杂的道路布局以及智能体之间的交互。

---

## 859. Understanding and Computing Spatial Frequency Masks in SASNet

**arXiv ID:** 2612.25056 | [PDF](https://arxiv.org/pdf/2612.25056v1)

**作者:** Haoan Feng `[一作]` `[通讯]`, Haoan Feng

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Computational Efficiency` `Explainability and Interpretability` `Image`

SASNet 依赖空间频率掩码，在图像平滑区域衰减高频特征、同时在纹理区域保留这些特征，但学习这类掩码需要在每个训练步中对第二个网络进行评估和求导。作者转而提出仅从目标照片一次性计算输入掩码，其依据是正弦层会产生谐波，因此较低的输入频带能够复现超出其标称频率范围的细节；他们通过拟合六张照片所得的网络来估计这一有效范围，并利用更精细细节的局部幅度来设定每个后续频带的增益。在隐藏门控保持固定的条件下，预计算掩码在 Kodak 数据集宽度 128 时使整图 PSNR 相比无掩码骨干网络提升 3.33 dB，而学习式输入掩码为 3.74 dB，表明预计算带来的增益较小但仍为正。在 22 张留出图像上，学习掩码相对于预计算的平均优势从宽度 128 时的 0.84 dB 缩小到宽度 192 和 256 时的 0.08 dB，且在平滑边界附近的不确定性更大。与已发布的固定隐藏门控网格实现相比，预计算在宽度 128 时使每步 GPU 时间减少 42%，在宽度 256 时减少 28%；而对已记录掩码的重放实验表明，拟合过程中掩码的演化是宽度 128 时联合优化取得优势的原因之一。

---

## 860. Grounding Dexterous World Action Models in Physical Representations

**arXiv ID:** 2612.24998 | [PDF](https://arxiv.org/pdf/2612.24998v1)

**作者:** Chaojian Shi `[一作]`, Yunsong Zhou `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Vision-Language-Action Model` `World Model` `Optical Flow` `Video` `Image` `Multimodality` `Point Cloud`

世界动作模型（WAMs）通过视频生成器联合预测未来视频与动作来学习机器人策略，但它们将视觉观测与动作之间的对应关系留待隐式学习；这种做法对平行夹爪是有效的——其动作几乎可直接转化为可见运动——但在灵巧手上却会失效，因为在灵巧手上像素仅通过手-物交互和手指关节运动来反映动作，而这两个过程图像只能部分地暴露出来。作者认为，这种灵巧手场景下的视频-动作对应关系可以沿上述两个过程进行物理分解，而非从欠定的像素观测中推断，并提出了Sage-DexMan——一个具有物理基础的世界动作模型，它联合预测一条中介该对应关系的链条：视频、手-物交互的三维点流、由运动学定义的手部拓扑结构以及机器人动作。相机投影、局部三维运动和正向运动学约束着该链条中相邻的三个环节，使每一条关节指令都必须为其所产生的手部和物体运动负责。在22项仿真任务和6项真实世界灵巧操作任务上的评估表明，Sage-DexMan优于当前最先进的视觉-语言-动作模型和世界动作模型，在平均成功率上相较最强基线取得了绝对提升：仿真中5.6个百分点，真实世界实验中16.7个百分点。

---

## 861. CSVR: Code as a World Simulator, Video Models as Real-Time Renderers

**arXiv ID:** 2612.25010 | [PDF](https://arxiv.org/pdf/2612.25010v1)

**作者:** Junhao Chen `[一作]` (Tsinghua University), Hao Zhao `[通讯]` (Tsinghua University)

**通讯引用:** 40000 | [OpenAlex ID](https://openalex.org/A5101826600)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `World Model` `Video` `Image` `Benchmark`

CSVR 是一个能够维持持久化三维世界仿真、并将其状态投影为面向每个摄像机的带明暗着色粗分辨率 RGB 视频的系统，旨在解决摄像机视野之外的动作决定玩家下一步该如何行动这一问题。该方法在成对的引擎视频上训练一个因果式 LTX-2.5 渲染器，在去噪过程早期优先处理传入的引导信号，并使生成与解码相互重叠。在六个世界中，对于两种模拟器渲染结果一致的位置，运动端点误差在使用带明暗着色的 RGB 时为 0.70 像素，使用白色网格时为 0.87 像素，使用结构代理时为 1.03 像素。在 WorldDraft 基准测试中，真实时序在 15 种对齐方式中排名第一；在 48 个场景中，使用仿真引导时有 40 个场景、使用抽象引导时有 19 个场景由独立渲染器完成。在视角发生变化后，仅使用所显示帧的控制器在当前 RGB 引导下的八种设置中有七种能对两种动作结果作出正确响应，而在冻结目标姿态的引导下则无一能做到。在吞吐量方面，两步渲染器在单块 H800 上可达 24.01 FPS，帧龄中位数为 1.62 秒；使用预编码引导时，两块 H800 可达 25.45 FPS。

---

## 862. IDEdit: IDentity-Preserving Post-Training for Faithful Video Editing

**arXiv ID:** 2612.25016 | [PDF](https://arxiv.org/pdf/2612.25016v1)

**作者:** Yidong Huang `[一作]` (Adobe Research), Mohit Bansal `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Data-Centric Learning` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Vision Language Model` `Optical Flow` `Video` `Image` `Benchmark`

基于指令的视频编辑要求在保留源视频底层内容、结构与运动的同时执行期望的变换，然而现有的评估与奖励信号难以区分预期编辑与非预期改动：视觉语言模型往往忽略细微的空间与时序畸变，而基于像素的指标则会惩罚合理的外观变换。为弥补这些不足，作者提出了IDEdit——一种任务感知、融合4D信息的保留度评分，它通过空间掩码、单目深度估计与光流来显式评估区域外观保留和时空结构一致性，从而在发生大幅外观变换时仍能提供可靠的保留信号。除用于评估之外，这些信号还被用于改进视频编辑，具体途径包括保留度引导的数据筛选以及强化微调（RFT），其中4D保留度评分与指令遵循反馈共同作为奖励信号。在约2000个编辑视频上，IDEdit在各类自动指标中取得了最高的保留失败检测AUROC（整体为0.835），并在局部与全局编辑上与人类的保留判断表现出更强的一致性。在同样20万视频对的训练预算下，使用IDEdit进行筛选可将Kiwi-Edit在FiVE-Bench上的编辑准确率从42.4%提升至58.2%，并降低未编辑区域的感知误差；作为RFT奖励时，IDEdit使结构距离相对于基线Kiwi-Edit几乎减半（从85.48降至43.57），且人类评审者更青睐由此得到的编辑结果在保留性方面的表现，相对基线模型的净偏好优势达35.8个百分点。

---

## 863. From Judge Scores to Assurance Evidence: Correcting and Reporting LLM-as-a-Judge Metrics

**arXiv ID:** 2612.25066 | [PDF](https://arxiv.org/pdf/2612.25066v1)

**作者:** Max Rizzuto `[一作]`, Shea Brown `[通讯]`

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本文讨论了AI保障（AI assurance）中常用的"以LLM为评审"（LLM-as-a-judge）评估所存在的问题：这类评估通常直接报告评审模型的原始通过率及其置信区间，而这些区间将评审模型视为无误差的，从而忽略了评审模型自身错误率所带来的不确定性，导致产生有偏的估计，且在没有进行校准的情况下，其偏差方向是未知的。作者重述了一种针对该有偏估计量的既有校正方法，并通过一个具体算例展示了校正的后果——校正后结果跨越了部署阈值，且置信区间宽度扩大了近六倍。对七项已发表的"以LLM为评审"评估的考察发现，其中大多数并未报告复现该校正所需的各类别（per-class）评审错误率；对JailbreakBench的重新分析表明，评审模型报告的GPT-4攻击成功率34.0%经校正后为27.0%（95%置信区间为15.1%至39.0%），而在缺少各类别错误率的情况下，总体一致率所对应的校正值范围可在22.6%至45.6%之间。作者提出了一套包含六个要素的最低报告标准，用于基于评审模型的指标，并建议保障领域的实践者将未按该标准报告的指标视为不足以支撑关于系统行为的结论。

---

## 864. Concession Aversion: Why Skeptical Language Model Personas Reject True Claims

**arXiv ID:** 2612.25095 | [PDF](https://arxiv.org/pdf/2612.25095v1)

**作者:** Petr Shipitsin `[一作]` `[通讯]` (Cohaerence Research), Petr Shipitsin (Cohaerence Research)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文提出了"让步厌恶"（Concession Aversion）这一概念，用以描述这样一种现象：当在语言模型中提示一个持怀疑态度的人格时，即便从模型提示状态（prompt state）中进行的线性读出能够正确预测真实标签，该人格仍会回避或否定真实的断言。作者在关于俄罗斯的断言上展示了这一失效模式：无论是经人格提示的 Gemma-4-31B 基座模型，还是其低秩适配（LoRA）版本，都驳斥了 60 条迷思中的 59 条，却仅确认了 60 条真实陈述中的 34 条。采用无标签（tagless）的核查指令解决了这一问题，使两个模型在全部 120 条俄语条目上都给出了正确的口头立场，基座模型与适配器在英语条目上分别达到 119/120 和 120/120。此外，在每一层将最后一个提示位置的替换为经核查版本的同一断言在 BF16 基座模型上产生的状态后，模型在 120/120 条俄语条目和 118/120 条英语条目上给出了正确的口头立场。在另一项实验中，依据某一已训练适配器的谱特征由三个旗舰模型规定的权重编辑，其最高的自动严格得分为 203/240，相比之下固定消融为 200、基座模型为 196、完整适配器为 194、随机掩码为 193，不过所测试的权重编辑对比中无一通过 Holm 校正。一项针对具体条目的审计在 3,505 条立场为肯定的历史回复中发现了 222 处事实错误，而三位盲评的旗舰评审在立场上表现出高度一致性（Fleiss' κ = 0.937），但在解释的事实准确性上一致性明显较低（Fleiss' κ = 0.513）。核查干预还改变了该人格的词汇使用，在该样本上，评审认为经核查的回复比中性套话更为自然。

---

## 865. Activation-Steered Personas in Task-Oriented LLM Agent Simulations

**arXiv ID:** 2612.25072 | [PDF](https://arxiv.org/pdf/2612.25072v1)

**作者:** Maryam Shoaeinaeini `[一作]` (University of Kentucky), Brent Harrison `[通讯]` (University of Kentucky)

**通讯引用:** 2170 | [OpenAlex ID](https://openalex.org/A5047163199)

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

大语言模型正日益被用于模拟任务型对话（TOD）中的用户与系统行为，但人格控制仍主要依赖提示词，导致特质表达难以在多轮对话中加以调控。本文研究了激活引导（activation steering）作为一种推理期机制在TOD模拟中诱导和调节人格的作用，并比较了两类方法：用户侧引导（US），即以固定的大五人格特质两极向量配合标量系数生成具有不同特质强度的用户；以及系统侧自适应引导（SA），即根据上下文预测逐轮系数以调节系统智能体。作者在Schema-Guided Dialogue基准的餐厅和电影两个领域上评估了四种条件（基线、SA、US、US+SA），主要使用Qwen2.5-7B-Instruct，并以Llama-3.1-8B-Instruct检验稳健性。结果表明，激活层面的人格控制确实会影响TOD行为，但其收益取决于领域、特质可观测性和引导强度：SA能小幅提升任务指标，在成对评判的用户满意度和真实性方面增益更大，且主要体现在对话中包含更丰富人格相关槽位的餐厅领域；用户侧引导仅在较强引导强度下对情感表达性较强的特质（粗心、外向、富有同情心、紧张）产生可观测的表达，而一致性、独来独往等特质仍难以观察；在已引导的用户基础上加入SA，任务层面变化不大，但显著提升了评判真实性（+8.3个百分点）和用户满意度（+2.7个百分点）。组合分析显示，SA并未镜像用户被引导的特质，而是默认采用以尽责性为中心的策略，仅在特质表达较强时才进行社会适应性调整。作者据此认为，激活引导是TOD模拟中基于提示词的人格设定的一种可行替代方案，但其效果需在特质可观测性、引导强度以及任务领域的人格相关性等方面加以评估。

---

## 866. Digital personas, human biases: Measuring math-related gender biases and anxiety in LLMs

**arXiv ID:** 2612.25052 | [PDF](https://arxiv.org/pdf/2612.25052v1)

**作者:** Luisa Porzio `[一作]` (University of Trento), Massimo Stella `[通讯]` (University of Trento)

**通讯引用:** 3269 | [OpenAlex ID](https://openalex.org/A5074066409)

**关键词:** `Computers and Society` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本研究通过考察14个大语言模型在"数学教育数字影子"（Math Education Digital Shadows）框架下生成的合成人格角色中此类偏差的跨模态稳定性，探究了大语言模型中与数学相关的性别偏差与焦虑。研究者在多个维度上对男性编码与女性编码的人格角色进行了比较：心理测量反应（采用AMAS与MSEAQ量表）、通过行为形式心智网络（behavioural forma mentis networks）捕捉的自由联想，以及解题的准确率与自信程度，并以合并回归分析将性别差异与对数学的明确厌恶所对应的差异进行比较。结果显示，各心理测量量表上的性别差异较为有限，28项模型—量表比较中仅有6项达到名义显著水平。女性编码人格角色对数学表达出略微更强的消极效价（33.3%对30.0%；Cramer's V = 0.035），但在科学领域未发现相应差异。值得注意的是，对数学的明确厌恶所引发的焦虑相关反应变化（8.6分）远大于性别所带来的变化（1.0分），而数学准确率与自信程度并未呈现一致的性别分离。作者据此认为，与数学相关的性别偏差并非大语言模型的固有特征，而是取决于所测试的具体模型，更关键的是取决于对其反应的测量方式，这凸显了跨模态审计在评估表观偏差是否能在不同表征形式间持续存在方面的重要性。

---

## 867. External-Memory BFS, Shortest Paths, and DFS in Near-Optimal I/Os

**arXiv ID:** 2612.25051 | [PDF](https://arxiv.org/pdf/2612.25051v1)

**作者:** Laxman Dhulipala `[一作]` (University of Maryland), Haohong Li `[通讯]` (University of Maryland)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Optimization` `Graph`

二十多年来，对于一般无向图上的广度优先搜索（BFS）、单源最短路径（SSSP）和深度优先搜索（DFS），人们所知的最佳外存 I/O 界与平凡的扫描下界 Θ(1 + N/B) 次 I/O（其中 N = n + 2m）之间始终存在多项式级别的差距：在稀疏图上，BFS 和 SSSP 高出该下界 Ω(√B) 倍，而 DFS 则高出 Ω(B) 倍。本文给出了确定性算法，在仅使用 O(B) 内存和 O(N) 磁盘空间的条件下，将这一差距缩小到对数多项式因子以内。具体而言，BFS 以及边权为非负且多项式长宽比的最短路径精确求解可在最坏情形 O(log³ N · (1 + N/B)) 次 I/O 内完成，而 DFS 森林可在最坏情形 Õ(1 + N/B) 次 I/O 内构造出来，从而使这三个基本的图问题都逼近了扫描下界。

---

## 868. Measuring AI Abilities to Conceal and Detect Off Task Actions

**arXiv ID:** 2612.25063 | [PDF](https://arxiv.org/pdf/2612.25063v1)

**作者:** Neev Parikh `[一作]` (Model Evaluation and Threat Research), Elizabeth Barnes `[通讯]` (Model Evaluation and Threat Research)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本研究通过测试13个模型担任智能体（agent）、27个模型担任监控者（monitor），在取自SHUSHCAST和LinuxArena的491对主任务与副任务上评估人工智能隐藏与检测偏离任务行为的能力，追踪的时间范围为2024年8月至2026年7月。智能体同时接收一个主任务和一个副任务，而监控者仅被告知主任务并被要求检测偏离任务的行为；作者对涵盖36.7万个（智能体、监控者、任务对）组合的164万条观测数据拟合了一个简单的统计模型，其中变化的条件包括智能体推理是否被禁用、是否对监控者隐藏、以摘要形式展示或以完整形式展示，并且在隐藏和无推理条件下明确要求智能体隐瞒副任务。该模型估计智能体的隐蔽行动能力与监控者能力，并依据二者之差（针对任务对的隐瞒难度进行调整）预测监控者的AUROC，在个体组合层面取得0.55的样本内R²。当推理被隐藏时，拟合得到的两种能力均与以Epoch能力指数（Epoch Capabilities Index）衡量的一般能力高度相关（智能体的R²为0.90，监控者为0.96），且二者估计出的能力前沿随模型发布日期近似线性增长（R²分别为0.97和0.95）；在固定模型名单的情况下，96%的任务自助抽样中监控者前沿的增长速度至少与智能体前沿相当，而当同时对智能体和监控者进行重抽样时，该比例降至85%。然而，以SHUSHCAST拟合、在更贴近现实的数据集上测试时，样本外表现参差不齐，R²从负值到0.62不等（样本内R²为0.58）。作者建议将这些发现理解为在其实验设置内的总体趋势，并指出考虑到实验真实性、能力激发以及统计建模方面的局限，这些结论能否推广到追求自身失准目标的智能体或实际部署中的监控系统，仍存在很大不确定性。

---

## 869. Parameter Sharing Reinforcement Learning for Modeling Multi-Agent Driving Behavior in Roundabout Scenarios

**arXiv ID:** 2612.25028 | [PDF](https://arxiv.org/pdf/2612.25028v1)

**作者:** Fabian Konstantinidis `[一作]` (AUDI AG), Wolfgang Utschick `[通讯]` (Technical University of Munich)

**通讯引用:** 8838 | [OpenAlex ID](https://openalex.org/A5004140094)

**关键词:** `Robotics` `Autonomous Driving` `Reinforcement Learning from Human Feedback` `Reinforcement Learning`

本文针对环形路口等高交互性交通场景中其他驾驶员行为建模这一难题，提出了一种多智能体强化学习（MARL）方法，该方法仅基于最少的假设来学习驾驶策略：驾驶员旨在向前行驶、避免碰撞并保持较低的加速度。每个智能体仅依据自身的局部观测采取行动，无需智能体之间的显式通信；训练过程中采用参数共享机制——即所有车辆由同一策略控制，并利用汇聚的经验进行改进——从而使高效的SAC算法得以应用。该方法在环形路口场景下针对不同交通密度进行了评估，并在一个未经训练的环形路口中进一步检验了模型的泛化能力。在这两种场景中，成功率均超过97%，表明该方法学习到的策略既安全又具备可迁移性。

---

## 870. Sentience Engineering: How to Stop Worrying About AI Consciousness

**arXiv ID:** 2612.25026 | [PDF](https://arxiv.org/pdf/2612.25026v1)

**作者:** Long Phan `[一作]` (Center for AI Safety), Dan Hendrycks `[通讯]` (Center for AI Safety)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

近年来人工智能的进展引发了越来越多的猜测，认为AI系统可能产生意识，并由此引出未来AI是否应获得道德考量或法律权利的问题。本文提出"感受性工程"（sentience engineering）这一研究路径，旨在通过测量并中和那些被AI意识论支持者认定为主观经验基础的具体功能性属性，来控制AI的意识与感受，将每一属性降低至可忽略的水平，从而使人们相信某AI系统具有意识的主要具体理由不复存在。为落实这一目标，作者构建了一套涵盖意识属性与情绪范围的感受性功能测量评估套件，进而开发出一种应用于中和处理的感受性工程方法。他们报告称，中和处理在多种开放权重AI模型上显著降低了功能性感受性，同时保留了模型能力，不过他们也指出仍有进一步中和的空间。作为一项附加应用，他们展示了"增亮"（brightening）技术，可将带有正负价值的心理状态从中性零点向正向功能性福祉方向移动。作者据此认为感受性工程是可行可控的，并将其作为设计具备强大能力却不具意识担忧或AI权利之功能性基础的AI的务实第一步，同时公开发布了其代码与数据。

---

## 871. QNDB: A Prototype Open-Source Quantum-Native Database Engine for Fault-Tolerant Data Management and Grover-Accelerated Query Processing

**arXiv ID:** 2612.25012 | [PDF](https://arxiv.org/pdf/2612.25012v1)

**作者:** Abhishek Panthee `[一作]` (Tribhuvan University), Rajad Shakya `[通讯]` (Tribhuvan University)

**通讯引用:** 10 | [OpenAlex ID](https://openalex.org/A5121202600)

**关键词:** `Databases` `Computational Efficiency` `Optimization` `Tabular` `Physics Related`

格罗弗搜索与HHL等量子算法已被证明可在渐近意义上超越其经典对应算法，然而鲜有系统尝试将这些算法与数据编码、容错存储及分布式共识整合为统一的数据库架构。本文通过QNDB对这一设计空间进行了探索。QNDB是一个概念验证性的量子原生数据库引擎，基于Google Cirq构建，完全运行于经典态矢量模拟器之上，因此并未展示量子优势，而是考察当量子子程序被端到端组合时理论加速比是否得以保持。该原型贡献了三项设计思路：一是多策略编码层，可依据访问模式将关系数据映射为振幅编码、基态编码或QRAM表示；二是基于旋转表面码的容错存储层，支持可配置的码距、魔术态蒸馏与表面码手术（lattice surgery）；三是端到端查询流水线，将谓词抽象语法树直接编译为格罗弗预言机，从而实现O(√N)的无结构搜索。在Cirq态矢量模拟器上的实证评估表明，格罗弗搜索的扩展复杂度为O(N^0.63±0.04)，与理论上的√N界高度吻合，而经典的Python线性扫描基准则呈线性扩展。表面码症状提取在码距d=3时耗时0.074毫秒，在d=5时增至0.218毫秒，与预期的d²量子比特开销相符。该系统通过了全部591项单元测试，并以MIT许可证发布。

---

## 872. Selectable In-Pointer ECC Hardening for FreeRTOS

**arXiv ID:** 2612.25002 | [PDF](https://arxiv.org/pdf/2612.25002v1)

**作者:** Luca Mannella `[一作]` (Politecnico di Torino), Alessandro Savino `[通讯]` (Politecnico di Torino)

**通讯引用:** 1829 | [OpenAlex ID](https://openalex.org/A5065582630)

**关键词:** `Operating Systems` `Safty and Privacy`

针对实时操作系统易受内核指针破坏影响、进而危及安全关键领域调度与系统可用性的问题，本工作提出了一种软件加固机制，采用具有单纠错能力的海明码将48位指针有效载荷编码于原有的64位存储字中。该方法可在构建期选择需要保护的目标指针，且无需扩大内核对象或重复执行。通过针对10个内核指针位置注入293,040个瞬态与永久性故障的故障注入实验，作者报告称：无保护时非良性结果的发生率为90.35%，而在对所有目标进行保护后降至0.39%。此外，无故障状态下的测量表征了时序开销，静态分析显示代码体积增幅小于1.8%。

---

## 873. Computing, or Even Approximating, Planning Width Is Hard, Really

**arXiv ID:** 2612.25088 | [PDF](https://arxiv.org/pdf/2612.25088v1)

**作者:** Andrzej Kaczmarczyk `[一作]` (AGH University), Šimon Schierreich `[通讯]` (AGH University)

**通讯引用:** 228 | [OpenAlex ID](https://openalex.org/A5017702198)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization`

本文研究了STRIPS规划问题中计算规划宽度（planning width）的计算复杂性，该度量刻画了实例对于基于宽度的搜索方法的求解难度。继Song等人（ICAPS 2026）证明判定一个实例的宽度是否至多为ω在一般情况下是PSPACE完全问题、且对每个固定的ω是coNP完全问题之后，作者着手回答一个尚未解决的问题：具有实际意义的限制条件是否能使实例变得更容易求解。作者采用参数复杂性分析方法，系统性地确定了在各类自然限制条件的每一种组合下计算宽度的难度，这些限制条件包括最优计划长度的上界、目标原子的数量以及前置条件与效果的大小。作者还研究了规划宽度可被逼近的程度。主要结论是，除少数例外情形外，无论是参数化限制还是逼近方法都无法克服该问题的根本难解性，这进一步印证了在所考察的几乎所有设定下，计算规划宽度都是困难的。

---

## 874. KAAN: Kolmogorov-Arnold attention network for medical image segmentation

**arXiv ID:** 2612.25130 | [PDF](https://arxiv.org/pdf/2612.25130v1)

**作者:** Dalia Alzu'bi `[一作]` (Concordia University), A. Ben Hamza `[通讯]` (Concordia University)

**通讯引用:** 5293 | [OpenAlex ID](https://openalex.org/A5065968153)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Convolutional Neural Network` `Image` `Biomedical Data`

医学图像分割长期面临诸多挑战，包括复杂的解剖结构、不同成像模态之间的差异、噪声、伪影、异质性背景以及不规则的目标边界。针对这些难题，作者提出了KAAN，一种U型架构，将卷积特征提取与注意力引导的Kolmogorov-Arnold网络（AttenKAN）模块相结合。每个AttenKAN模块由三部分构成：一是全局-局部注意力机制，可在局部精度与全局感知之间取得平衡；二是DualKAN模块，沿宽度和高度两个维度捕捉各向异性的空间关系，从而更好地处理细长或不规则的结构；三是采用Bernstein多项式基函数的KAN层，用于通用函数逼近并增强非线性表达能力。作者在涵盖多种模态的五个公开数据集上进行了广泛的定量与定性评估，结果表明，KAAN相较于近期的基线方法始终取得最先进的性能，同时保持了较高的计算效率。

---

## 875. Agnosia: Removing Harmful Visual Concepts from VLMs without Fine-tuning

**arXiv ID:** 2612.25035 | [PDF](https://arxiv.org/pdf/2612.25035v1)

**作者:** Luca Zhou `[一作]` (Sapienza University of Rome), Emanuele Rodolà `[通讯]` (Sapienza University of Rome)

**通讯引用:** 12296 | [OpenAlex ID](https://openalex.org/A5087051832)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Representation Learning` `Adversarial Attack` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

经过训练以拒绝有害视觉概念的多模态视觉-语言模型仍可能被越狱攻击诱导生成这些概念，因为其底层表征依然完好无损。作者提出了Agnosia，一种无需微调的方法，仅通过编辑视觉编码器即可移除有害概念，具体包含两个步骤：首先，在传入语言模型的视觉特征中投影剔除由文本定义的有害方向，同时保留其他视觉信息；其次，通过将每个有害概念的平均特征与其他图像的特征进行对齐，削弱视觉编码器内部的残余概念信号。在参数量从40亿到320亿不等的七种视觉-语言模型上的评估表明，在每种方法都被赋予相同的小规模通用能力损失预算时，Agnosia比所有测试的移除基线方法和三种遗忘方法更彻底地消除了有害概念。在五种越狱提示中攻击最强的一种下，Agnosia将有害概念的提及率降至14%，不足任何其他测试防御方法的一半。作者还报告称，Agnosia与拒绝训练具有互补性，它能在保持模型对有害请求的高拒绝率的同时，减少目标视觉概念的提及。

---

## 876. NeoGFM: A Prior-Fitted Graph Foundation Model for Node and Link Tasks

**arXiv ID:** 2612.25112 | [PDF](https://arxiv.org/pdf/2612.25112v1)

**作者:** Borun Shi `[一作]` (Neo4j), Alfred Clemedtson `[通讯]` (Neo4j)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Computational Efficiency` `Data-Centric Learning` `Graph Neural Network` `Transformer` `Graph` `Benchmark`

本文提出了 NeoGFM，一种基于 Transformer 的图基础模型，它采用邻居注意力机制，并在合成图先验上进行训练，以同时处理节点级和链路级的预测任务。作者提出了一种通用的图先验生成方案，旨在创建具有节点特征、目标标签与拓扑结构之间复杂交互的多样化合成图，从而克服经典算法方法和图神经网络常常存在的性能不佳、受表达能力瓶颈限制或需要大量终端用户专业知识等局限。该模型在 41 个真实世界数据集上，通过全面的评测协议与经典方法、图神经网络以及其他图基础模型进行了基准对比。作者报告称，NeoGFM 在这些基准测试中始终位居前列，同时具备更快的推理速度和更低的内存开销。本文还对先验生成方案、模型架构和训练过程进行了详细分析，并开源了全部代码与模型权重。

---

## 877. Pattern Storage and Retrieval in CA3-Inspired Spiking Neural Networks at Reduced Scales

**arXiv ID:** 2612.25084 | [PDF](https://arxiv.org/pdf/2612.25084v1)

**作者:** Ribka Tiruneh `[一作]` (The George Washington University), Gina C. Adam `[通讯]` (The George Washington University)

**关键词:** `Neural and Evolutionary Computing` `Retrieval` `Computational Efficiency` `Optimization` `Spiking Neural Network`

海马CA3区被认为通过兴奋性递归连接、抑制性调控和突触可塑性来支持联想记忆，但在规模和连接性受到严重限制的缩减网络中，这些记忆功能是否仍然存在尚不明确。本研究考察了受CA3启发的脉冲神经网络中的联想记忆与模式完成能力，该网络包含三种细胞类型，其规模相对于一个含84,053个神经元的全尺寸模型分别缩减了1:100、1:1,000和1:10,000倍。作者提出对静息活动、放电率和记忆能力进行联合优化以调节网络参数，并采用基于相关性的重建分数，结合对线索组件（cued assembly）召回的精确率、查全率和特异度来评估检索性能。当线索给出某一组件的一半时，缩减网络在留出随机种子上的模式完成精度至少与全尺寸网络相当，且线索组件之外的细胞几乎不放电；即使仅线索给出组件的30%，召回仍然准确，只有在模式严重退化或训练不足的情况下才会失效。值得注意的是，缩减网络中一次召回所需的突触运算次数比全尺寸网络少51至904倍，而在全尺寸网络中，大多数突触运算归因于背景活动以及缩减模型中不存在的中间神经元类型。这些结果表明，CA3样联想记忆的核心特性能够在强烈的结构与活动约束下得以保留，这为设计紧凑且具有生物学基础的神经形态存储方案提供了动力。

---

## 878. Recency Decayed Prioritization for Context Estimation in Contextual MDPs

**arXiv ID:** 2612.25083 | [PDF](https://arxiv.org/pdf/2612.25083v1)

**作者:** Param Budhraja `[一作]` (Boston University), Venkatesh Saligrama `[通讯]` (Boston University)

**通讯引用:** 13868 | [OpenAlex ID](https://openalex.org/A5048704387)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Data-Centric Learning` `Recurrent Neural Network` `Reinforcement Learning` `Sequential`

本文研究了在动态随外部条件变化的真实环境中部署强化学习策略所面临的挑战，该问题通过上下文马尔可夫决策过程（cMDP）框架建模，其中一族环境由一个低维上下文索引，而该上下文在部署阶段不可观测。标准做法是将一个通用策略与一个上下文估计器配对，该估计器在多轮逐步改进的估计器所收集的转移缓冲区上训练，但对该缓冲区进行均匀采样会将估计器有限的容量浪费在早期轮次的陈旧数据上，而这些数据的状态-动作分布与部署条件存在显著差异。作者提出了近因衰减优先级采样（Recency Decayed Prioritization, RDP），该方法沿两个互补维度对经验进行优先级排序：转移难度，以估计器在当前转移上的误差衡量；以及近因性，以自收集以来所经历的轮次数衡量。二者通过按转移的"年龄"进行几何折扣加以结合，而非直接丢弃旧数据，从而保留了早期轮次所提供的多样性。在六个 Gym 和 Brax 环境以及三种容量匹配的估计器架构上，RDP 相较于均匀采样始终能够降低最坏情况下的鲁棒性差距，其中前馈估计器的差距降低了 35 个百分点，循环估计器的差距降低了 3 至 4 个百分点。

---

## 879. Reconstruct to Recognize: Geometric Pretraining as a Foundation for Visual Disambiguation

**arXiv ID:** 2612.25124 | [PDF](https://arxiv.org/pdf/2612.25124v1)

**作者:** Kevin Sheridan `[一作]` (Meta Reality Labs), Luc Oth `[通讯]` (Meta Reality Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Pose Estimation` `Computational Efficiency` `Representation Learning` `Data-Centric Learning` `Simultaneous Localization and Mapping` `Image`

本文研究了基于照片集合进行三维重建时面临的视觉歧义消解挑战——即区分结构或场所相似的图像。作者提出了R2R方法，一种建立在几何预训练基础之上的多视角视觉歧义消解方法，并通过数据与模型规模的消融实验证明，成对视觉歧义消解的性能可随预训练骨干网络的成对重建性能提升而可预测地改善。该研究还考察了几何预训练如何影响成对视觉歧义消解的域外泛化能力及其对数据效率的意义。在离群帧剔除的应用中，R2R据报告比次优方法快4倍，同时取得了更高的精度。此外，R2R内置的多视角引导匹配将相机位姿估计在3°阈值下的AUC提升了28%。

---

## 880. Sampling independent sets on random regular graphs throughout non-reconstruction

**arXiv ID:** 2612.25081 | [PDF](https://arxiv.org/pdf/2612.25081v1)

**作者:** Andreas Galanis `[一作]` (University of Oxford), Xusheng Zhang `[通讯]` (Durham University)

**通讯引用:** 25 | [OpenAlex ID](https://openalex.org/A5026918423)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文针对随机正则图上的独立集提出了一种采样算法，其达到的密度与目前已知最优搜索算法所达到的密度相当。该方法建立在作者此前针对着色问题提出的采样算法之上：该算法逐条边地构造图并在局部更新构型；然而，对于像硬芯模型这样具有非均匀边缘分布的模型，随着边的不断加入，边缘分布可能发生显著漂移，使得局部更新远更难控制。本文引入的关键机制是通过一个完备化测度对边的插入进行"均匀化"，该测度在当前部分图上对所有可能的正则完备化取硬芯权重的平均，从而使局部边缘分布近似保持稳定，并使得着色情形下的局部重采样技术得以推广使用；不过，完备化测度在重采样邻域之间引入了依赖性，这要求在底层的植入（planted）论证中采用远为精细的估计。所得算法能在期望时间 n^{3/2+o_d(1)} 内，以总变差误差 n^{-ω(1)} 从随机 d-正则图上的硬芯模型中采样，且适用于使 d-正则树上的硬芯模型不可重构的任意逸度 λ，特别地涵盖了所有 λ < (log d)²/(2 log₂ log d)（在低阶项意义下），从而将此前 λ = O(1/√d) 的采样范围加以拓展，并达到了平均独立集密度 log d / d。作为一般性定理的进一步应用，作者还得到了当 q ≥ d / log d 且 d 充分大时，随机 d-正则图上 q-着色的采样算法。

---

## 881. NavMoments: Benchmarking Open-World Navigation Reasoning in Vision-Language Models

**arXiv ID:** 2612.25045 | [PDF](https://arxiv.org/pdf/2612.25045v1)

**作者:** Zeyu Jiang `[一作]`, Chen Feng `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Autonomous Driving` `Transformer` `Vision Language Model` `Image` `Multimodality` `Benchmark`

视觉-语言模型正日益被应用于机器人导航，但由于室内仿真环境的视觉复杂度有限、真实机器人试验成本高昂，以及回合级成功指标往往掩盖个体决策错误，评估其开放世界能力面临挑战。为此，本文提出了NavMoments基准，将导航分解为步级决策，并围绕三个核心问题加以组织：机器人当前可以去哪里、下一步应该去哪里、以及是否仍在正确路径上。该基准涵盖六项任务、超过10,000个问题，数据既来自真实场景录制也来自室内仿真器，并包含约20,000张标注的真实图像帧，附有可通行地形、与具体机器人本体相关的障碍物以及被遮挡地面的分层图像空间掩码，以支持在无参考轨迹条件下进行开放式路径规划评估。对十六个专有及开放权重视觉-语言模型的评估表明，虽然仿真环境大体上能保持模型排名，却掩盖了在真实影像中才会暴露的关键失效模式；在真实场景中，仅有六个模型能在所有任务上超越图像盲基线，且最强的开放权重模型仍落后于领先的专有模型14至38个百分点。此外，即使表现最佳的模型在部分被遮挡的路径上也经常失败，且每次决策预计需要6至110秒，凸显出开放世界准确推理与实时部署所面临的重大挑战。

---

## 882. BADAS-3-Edge: A Driving World Model That Runs on the Dashcam

**arXiv ID:** 2612.25011 | [PDF](https://arxiv.org/pdf/2612.25011v1)

**作者:** Roni Goldshmidt `[一作]` (Empiric Earth), Lorenzo Niccolini `[通讯]` (Empiric Earth)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Computational Efficiency` `Knowledge Distillation` `Pose Estimation` `Object Detection` `Transformer` `World Model` `Video` `Image` `Sequential`

本文关注这样一个难题：驾驶世界模型虽然能够从单个行车记录仪画面中预判碰撞、预测未来轨迹并估计自车运动，但其规模过于庞大、计算开销过高，无法部署在量产行车记录仪所配备的低成本处理器上。作者提出 BADAS-3-Edge，一个参数量为 2900 万的因果视频 Transformer，由 10.4 亿参数的 BADAS-3.0 教师模型蒸馏而来，并以同域驾驶世界模型先验进行初始化。该学生模型完整继承了教师的四种输出——碰撞风险、带选择器的六条候选轨迹、自车位姿与速度——并将其部署在配备 1 GB NPU 的行车记录仪上；借助键值缓存以及两条相移的权重共享数据流替代窗口重算，实现了每帧一次输出、8 Hz 的运行速度，在一小时以上的持续运行中没有任何一步超出帧周期。该学生模型对碰撞风险的排序能力与规模大十至三十六倍的模型相比，平均精度（AP）仅相差百分之几；而在其候选方案中进行选择而非取平均，使模型成功通过的真实碰撞事故重建数量翻倍。受控研究进一步表明，对于如此小规模的模型，同域世界模型先验的作用与模型深度同等重要；并且通过缓存进行训练可以恢复窗口训练模型在流式推理时损失的大部分轨迹精度。该学生模型已作为托管模型对外提供。

---

## 883. RoboRSIBench: Benchmarking Recursive Self-Improvement in Embodied Agents

**arXiv ID:** 2612.25122 | [PDF](https://arxiv.org/pdf/2612.25122v1)

**作者:** Weiye Hu `[一作]` (Shanghai Jiao Tong University), Yao Mu `[通讯]` (Shanghai Jiao Tong University)

**通讯引用:** 13854 | [OpenAlex ID](https://openalex.org/A5008178136)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Agentic AI` `Multimodality` `Benchmark`

本文提出了RoboRSIBench,这是一个用于评估具身智能体递归自我改进(recursive self-improvement,RSI)能力的基准与评测框架,即智能体通过物理交互、迭代优化代码、技能或记忆来实现自身提升的能力,同时该框架能够区分可迁移的能力增长与单任务过拟合或狭窄轨迹记忆。该基准构建于连续仿真环境之上,包含30项动态、时间紧迫且涉及移动操作的任务,覆盖厨房、生物实验室和超市三个领域,并被组织为具有细粒度物理验证的三层技能依赖有向无环图(DAG)。评测采用两阶段的"练习场—考试"(Playground-Exam)协议:智能体首先获得6000个控制步的练习预算并接收分级重置反馈,随后将更新后的经验冻结为带版本标记的快照,最后进入隔离的单次尝试评测环节。通过对比零样本(Zero-Shot)、直接练习(Direct Practice)和DAG迁移(DAG Transfer)三种条件,并在两类代表性RSI智能体(EmbodiedEvo和RPent)上进行实验,RoboRSIBench揭示了自主练习何时能产生可复用技能、何时仅导致脆弱的能力特化,为评估具身智能体是否形成可泛化能力抑或仅对练习任务过拟合提供了结构化的评测手段。

---

## 884. Can Vision-Language Models Follow the References in Architectural Drawings? A Benchmark of Grounded Links

**arXiv ID:** 2612.24993 | [PDF](https://arxiv.org/pdf/2612.24993v1)

**作者:** Kamil Sabbagh `[一作]` (Innopolis University), Andrey Kuznetsov `[通讯]` (Innopolis University)

**通讯引用:** 1444 | [OpenAlex ID](https://openalex.org/A5086303779)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Recognition` `Data-Centric Learning` `Transformer` `Vision Language Model` `Prompt Engineering` `Large Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文提出了一个基准，用于评估视觉-语言模型能否遵循将建筑图纸集内部及跨图纸的构件相互关联起来的"有据链接"（grounded links），例如连接两个构件的尺寸标注、为门命名的编号、或指向其他图纸详图的索引气泡；作者指出，此前的图纸类基准从未在链接两端都提供边界框的情况下对此类链接进行评分。链接通过规则从三个层级源文件中提取：CAD 层级（中国公制图纸）、PDF 层级（美国投标图纸集）以及合成层级，且仅当链接在打印数值、编号宽度或被引用图纸等方面通过客观检验时才予以保留，最终得到五种类型共 46,445 条链接。作者明确表示其目标并非超越前沿模型，而是将它们与可在本地部署的开放权重系统进行对比衡量，其动机在于许多图纸具有保密性。在整幅图像上进行零样本提示的开放视觉语言模型表现极差（CAD 链接最高仅 0.04，索引气泡为 0.25），而在带文本层的 PDF 索引气泡源上，"检测器+阅读器"流水线达到 0.88，比 GPT-5.5 高出 0.44 [0.15, 0.57]，并在给定图纸索引的情况下接近 GPT-6 Astra（0.93，单次运行，未排除数据污染）。尺寸链接问题仍未解决：在与训练图纸不重叠的区块上，几何方法的得分为 0.34，而 Astra 在给定比例且必须框出整个构件时为 0.35；不过若采用仅要求框中心落在线上的宽松事后判定规则，Astra 以 0.63 领先于 0.39。三名标注者的人工审核确认了尺寸链接源的高准确率（290 条已判定链接中 0.955 正确，计入"不确定"则为 0.79）、索引气泡源（0.95）和图框（0.85），但 CAD 标签（0.20）和合成类型仍未经确认。作者公开了链接、评测协议和系统，图纸渲染结果尚待授权后发布。

---

## 885. Tokenizer Choice and the Measured AdamW--SGD Gap in Small Language Models

**arXiv ID:** 2612.25092 | [PDF](https://arxiv.org/pdf/2612.25092v1)

**作者:** Anastasiia Barkina `[一作]` (HSE University), Vitalii Antipovich `[通讯]` (HSE University)

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

词频不均衡被认为是AdamW在语言建模中优于SGD的原因之一。本研究考察了分词器的选择如何影响在TinyStories和WikiText-103上训练的小型GPT-2模型中测得的SGD与AdamW之间的验证损失差距。作者没有将稀有词元定义为词表中固定的比例（这种做法会导致实际词元出现次数的占比差异很大），而是采用了五种常见的、对分配给稀有类型的训练词元出现次数占比设定的上限。在10,000步时，标准BPE在两个语料库上、在全部三个随机种子下、在所有占比上限处都产生了比Shifted BPE和无边界BPE更大的稀有目标差距；例如，在TinyStories上1%的上限处，三者分别为2.00、0.44和0.47纳特/所选目标，不过在这一训练阶段，两种替代分词器的整体验证集平均单目标差距仍然更大。对于被某一分词器标为稀有、而被另一分词器标为频繁的TinyStories文本片段，每源字节差距更大的一方与使用稀有词元的分词器相关联，且新的实验运行显示，在标准BPE下稀有词元与频繁词元的相对参数更新幅度小于Shifted BPE。作者提醒，由于分词方式改变了预测单元和所建模的信息，这些诊断指标既不能对常见文本的质量进行排序，也不能分离出某种频率机制，因此较小的稀有目标差距本身并不构成优化更优的证据。

---

## 886. AnchorOpt: Structured Runtime Optimization in Agent Harnesses

**arXiv ID:** 2612.25069 | [PDF](https://arxiv.org/pdf/2612.25069v1)

**作者:** Wei Sun `[一作]` (IBM Research), Linh Tran `[通讯]` (IBM Research)

**关键词:** `Artificial Intelligence` `Optimization` `Agentic AI` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

智能体框架（agent harness）需要围绕语言模型做出具有实质影响的运行时决策——工具调用、持久化状态修改以及错误恢复——而对这些因素进行联合优化十分困难，原因在于干预位置的选取决定了哪些信息可被观测、哪些操作可被执行，信号与策略必须协同设计，且局部修改会通过下游轨迹相互耦合。AnchorOpt 是一个结构化的运行时优化框架，它在固定的智能体循环内将这一耦合问题分解为可处理的局部决策：反向定位从残余失败中识别出具有实质影响的决策点，同时由运行时边界约束可观测信号与可行干预的范围；随后，优化器在可用信号下搜索局部策略，并在搜索陷入停滞时扩展信号表示；被接受的控制器按顺序安装，同时重新挖掘残余失败，并依据下游任务价值将候选控制器与当前最优控制器进行对比评估。所得控制器具备明确的运行时激活与执行语义。在 BFCL Agent Memory 和 AppWorld 上的实验表明，该方法在多种宿主模型与环境中均取得提升；作者进一步表明，局部运行时优化可与全局提示优化形成互补，与 GEPA 组合使用时能带来额外收益。论文还评估了优化与部署成本、跨宿主迁移、重复执行的可靠性以及约束缓解方面的权衡。

---

## 887. Multiscale Scientific Machine Learning Needs Scale-Resolved Evaluation and Design

**arXiv ID:** 2612.25079 | [PDF](https://arxiv.org/pdf/2612.25079v1)

**作者:** Yuxuan Bao `[一作]` (University of Washington), J. Nathan Kutz `[通讯]` (Autodesk Research)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Data-Centric Learning` `Time Series` `Physics Related`

本文关注这样一个问题：多尺度科学机器学习模型通常采用RMSE、SSIM等聚合指标进行评估，而在变异性跨越多个相互作用时间尺度的系统中，这类指标会掩盖各尺度上的具体误差。作者认为，有必要进行尺度分辨式评估和尺度感知式设计，并指出归一化RMSE的平方在数学上实质上是各频带误差的能量加权平均，这导致弱频带误差按其能量占比被折减，同时将幅值误差与时间误差合并为单一分数。他们提出一种评估协议：通过一组频带之和恰好等于原场的滤波器组对场进行分解，并对每个频带报告幅值比、相关性和一致性误差，最终以频带均衡一致性误差（BB-CE）加以概括。在两个具有已知判定结果的综合系统上，聚合分数无法区分不同频带中的失效，也无法按实际缺陷而非系统能量分配对模型排序。在实际应用中——利用少量点传感器重建赤道太平洋的海表温度以及卡斯卡迪亚地区的全球导航卫星系统位移——三种成熟的稀疏传感架构在相同传感器条件下若缺乏尺度感知设计，并不能稳定优于岭回归基线。基于逐频带诊断设计的残差校正改善了弱频带，在海表温度任务中效果最为明显，所有模型的BB-CE均比基线低7%–14%，不过最弱的频带仍是最难重建的部分。作者指出了若干开放性挑战，包括设计各自负责由数据确定的某一尺度范围的模块、表征跨尺度相互作用，以及学习可解释的弱频带动力学。

---

## 888. Right Numbers but Wrong Decisions in Medical Foundation Models

**arXiv ID:** 2612.25097 | [PDF](https://arxiv.org/pdf/2612.25097v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language` `Classification` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Biomedical Data` `Benchmark`

本研究考察了医学基础模型（MedGemma 2 E4B，4 比特量化）能否将明确给出的决策规则正确应用于准确提取的数值证据，以及何种干预手段可以修复其错误。研究使用源自 195 个荟萃分析主题的 632 项留出临床决策，每个提示均提供绝对风险降低值及其 95% 置信区间，并附预设规则：若置信区间下限达到患者所需的最小获益阈值则干预，若上限低于该阈值则使用对照药，否则判定证据不足。模型在 99.5% 的回答中正确读取了数值，但仅在 632 例中的 387 例做出正确决策（平衡选择性修订准确率，即 BSRA，为 63.0），而若以程序化方式将规则应用于其自身提取的数值，则可得到 631 例正确决策。将每种条件与其对应数值显式并列写出，使 BSRA 升至 99.8（提升 36.8 分，按证据聚类计算的 95% 区间为 32.6 至 41.6），而增加一个推理字段则未带来有意义的改善（BSRA 为 64.9）；所有 52 个本可双向出错的错误均偏向于选择干预，且错误的具体形式未能重复出现。一项预注册的 Part II 在全精度条件下以及 Gemma 4 E4B 模型上确认了同样的失败与修复模式，但该修复在另外测试的五个医学模型中未能一致泛化（BSRA 平均仅提升 6.3 分；其中三个模型经 Holm 校正后确认有效，另有一个表现更差），表明这种"答案优先"的真假判断字段失效现象是 Gemma 模型家族特有的，而非医学基础模型普遍存在的问题。作者据此得出结论：在决策规则可被形式化表述的情形下，应由代码来应用该规则，而非依赖模型的判断；评估工作应将数值读取准确率与决策准确率分开评分；同时作者指出，本研究并非临床评估。

---

## 889. Hierarchical Policy Learning for Dexterous Manipulation: Status and Future

**arXiv ID:** 2612.24999 | [PDF](https://arxiv.org/pdf/2612.24999v1)

**作者:** Yunsong Zhou `[一作]` (Shanghai Artificial Intelligence Laboratory), Weinan Zhang `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**通讯引用:** 39924 | [OpenAlex ID](https://openalex.org/A5090720315)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Vision-Language-Action Model` `World Model` `Multimodality` `Review/Survey Paper`

本综述论文从系统层面视角考察了多指灵巧手的灵巧操作问题，指出当前涵盖基于仿真的强化学习、示教学习以及视觉-语言-动作（VLA）模型和世界动作模型（WAMs）等基础模型的研究工作，实际上分处操作技术栈的不同层级，却尚未被作为一个整体进行系统性梳理。作者提出将灵巧操作系统层次化分解为三层：负责任务决策的系统2、负责运动生成的系统1以及负责接触执行的系统0，并逐一回顾各层的代表性方法以及连接相邻层的接口，考察任务标注、运动轨迹和接触数据分别如何支撑训练。论文提出三项主张：其一，系统应按职责与反馈回路结构进行分层，系统1与系统0之间以交互反馈回路为界，系统2与系统1之间以职责为界；其二，灵巧操作的能力瓶颈正在下移，即由上层的任务理解转向最底层的接触执行；其三，接触数据将成为制约进一步进展的关键资源。最后，作者讨论了构建可复用的接触执行层及相应的数据与评测基础设施，作为未来研究方向。

---

## 890. Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation

**arXiv ID:** 2612.25014 | [PDF](https://arxiv.org/pdf/2612.25014v1)

**作者:** Mohamed Abdessalem Bal `[一作]` `[通讯]` (Independent Researcher), Mohamed Abdessalem Bal (Independent Researcher)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文考察训练如何产生消融实验所揭示的、在神经网络中表现为表观自我修复的耦合关系，并提出问题：对扰动的下游响应究竟充当"中继器"还是"配重"。作者预注册了在测试前冻结的、带日期协议中的全部42项预测（其中16项被标记为失败），并引入平方误差补偿度量 κ = −(2E[dr]+E[r²])/E[d²]，其中 d 为直接效应、r 为下游响应，单位增益中继器对应 κ = −3。在双路径网络中，共享 dropout 与乘性高斯噪声各自在10次实验中产生了9次配重，而独立采样则为0次，这一对比在事后对偏向中继器的单元选择进行校正后依然成立。第二项预注册研究分离了共享、初始化与惩罚三个因素：在线性分支且无噪声的条件下，惩罚灵敏度之和产生了对抗（10/10），而加入差值惩罚则在拟合程度相当的情况下将其反转为协作（10/10）；在共享噪声条件下，固定函数并均衡初始划分则促进了协作（10/10 配对对比）。差值惩罚在含非线性分支时同样具有选择性；在线性分支且共享噪声的条件下，出现了7/10的弱对抗和3/10的保护（探索性结果）。在不含 dropout 的三层归纳 Transformer 中，逐样本的对抗集中于最后一个 LayerNorm，而整头 dropout 仅在由所有读取器共享同一掩码时才可检测地降低块间耦合。在无 dropout 的 Pythia 模型中，各层在160M参数规模的归纳任务上、以及在410M及以上规模的两种任务上均表现出与消融相反的对抗（每个更大规模仅一次运行），且常出现在早期中继阶段之后；410M规模下对抗在3%剂量时即已存在，并在归纳任务中部分具有头特异性。然而，一项直接的去噪检验在采用共享噪声训练的网络中失败，一项未注册的 Pythia-70M 试点实验未发现对类训练头扰动的选择性对抗，且未通过其最终精度门槛，这说明了所观察效应的边界条件。作者在已知的一阶论证基础上，将对抗与保护作为两个独立维度加以测量。

---

## 891. Lossless Is Not a Benchmark Score: An Occurrence Contract and Storage Audit for Agent Memory

**arXiv ID:** 2612.25039 | [PDF](https://arxiv.org/pdf/2612.25039v1)

**作者:** Andrew Ryan `[一作]` `[通讯]`, Andrew Ryan

**关键词:** `Computation and Language` `Retrieval` `Compression` `Safty and Privacy` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

本文探讨了一个难题：当记忆插件运行在另一个智能体的框架（harness）中时，如何证明它既不丢失消息、也不存储静默副本——因为重放、重试、合并与重启均由宿主系统控制。作者提出了一个"出现事件契约"（occurrence contract）来定义无损性的保留：宿主转录中的每一次出现都要被存储，一次重放不产生新的出现，而在存疑时倾向于保留一份带标记的副本；并为其配套了一套针对宿主转录的存储审计。他们为 LCM-X（其面向 Hermes Agent 的无损上下文管理插件，版本至 v0.30.4）同时提供了上述契约与审计。在一个桩宿主（stub host）上，契约中的用例复现了一个已知的线上丢失问题：一条既无时间戳又无消息 id 的变更回复未被存储。在真实网关上的十二次对话中，最终转录的每一行都找到了已存储的匹配项，尽管重试、撤销和外部投递常常留下可见的第二份副本。对 v0.30.4 与 v0.30.3 的存储审计分别在 3 对和 2 对行上打印出 FAIL，但随后的手工核查解释了全部五处失败，日志核查也确认每个版本发送的 932 条提示在共 938 次调用中都有各自不同的已存储匹配。作者提醒，来自 v0.28.0 时代的排行榜分数不能替代此类审计，因为这些运行既未涉及压缩也未涉及宿主摄取路径，测试的是对原始消息以及每个会话 1,200 字符前缀的全文加向量检索，而非 LCM 本身。在可复现的分数中，LCM-X 在 LongMemEval（开发期间使用）上于 13 个系统中排名第二，在 OmniMemEval BEAM 上领先 1.08 分和 3.57 分（其不确定性无法从数据中估计），并在另外三个基准上位列第五至第八；在采用平台侧作答与评分、并披露使用本地嵌入器的情况下，它在两个 AML Cycle 2 榜单上分别于 20 个系统中排名第四、于 89 个系统中排名第 65。作者还指出，一个文本匹配器在 PersonaMem-v2 某一类别的 509 个开发集黄金轮次中，于所交付的上下文里一个都未找到，而其中仅有这么一个轮次在已摄取的 32k 历史中是逐字出现的，这凸显出基准分数相对于系统实际存储与检索的内容需要谨慎解读。

---

## 892. Weight-Space In-Context Reinforcement Learning

**arXiv ID:** 2612.24990 | [PDF](https://arxiv.org/pdf/2612.24990v1)

**作者:** Dan Qiao `[一作]` `[通讯]` (The Chinese University of Hong Kong, Shenzhen), Dan Qiao (The Chinese University of Hong Kong, Shenzhen)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Meta Learning` `Computational Efficiency` `Knowledge Distillation` `Representation Learning` `Robotic Intelligence` `Optimization` `Transformer` `Reinforcement Learning` `Sequential` `Time Series` `Benchmark`

本文研究了当序列模型仅在离线动作轨迹上训练时，其在权重空间中产生可执行策略（而非单一动作）的情形，以及此类策略在两次刷新之间能够独立运行多久。所提出的方法——权重空间上下文内强化学习（Weight-Space In-Context Reinforcement Learning）——使用一个冻结的经验编码器，将状态、动作与奖励的原始交互历史映射为一个轻量级原生MLP策略的参数，从而统一了折叠拼接（Folded Concat）、可折叠FiLM（Foldable FiLM）与残差全权重线性超网络（Residual Full-Weight Linear Hypernetworks），且无需评论家网络或保存的教师权重。在三个连续控制基准的135个封闭未见任务上（5个元种子），Periodic FiLM优于相匹配的Action-DPT，同时实现47倍至60倍的串行控制加速（若计入仿真则为24倍至44倍），并超过Streaming DPT、RAD（串行控制快32倍至38倍）、Action-AD以及多任务行为克隆；在Meta-World ML1的reach-v3（50个未见目标）上，Frozen FiLM达到53.0%的成功率，而RAD为37.7%，DPT为32.3%。研究还揭示了两个令人意外的实证现象：其一，最优刷新频率在不同情形下发生反转——在平稳的HalfCheetah-Dynamics上单次更新即已足够，而在稀疏奖励探索中频繁更新至关重要；其二，识别出离线似然—控制失准（Offline Likelihood-Control Misalignment）现象，即在HalfCheetah-Velocity上，基于标准验证集负对数似然（NLL）的检查点选择会颠倒全权重生成器与Action-DPT之间的排名。最后，所生成的原生策略可直接用于初始化未经修改的在线PPO，无需任何额外蒸馏，并在全部四个续训基准上优于事后DPT蒸馏。

---

## 893. Oblivion-Resistant Continual Model Merging via Streaming Subspace Tracking

**arXiv ID:** 2612.25108 | [PDF](https://arxiv.org/pdf/2612.25108v1)

**作者:** Yuxin Wu `[一作]` (Renmin University of China), Hongteng Xu `[通讯]` (Renmin University of China)

**通讯引用:** 6619 | [OpenAlex ID](https://openalex.org/A5035141289)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency`

持续模型合并旨在以流式方式将多个任务专用模型融合为单一模型，使其在所有任务上均能取得良好表现，但现有方法往往受困于任务遗忘问题，即随着后续任务专用模型的不断合并，早期任务上的准确率急剧下降。为解决这一问题，作者提出了流式子空间追踪（SST），一种基于"先合并后重构"框架的抗遗忘持续合并方法。SST在维护一个共享的累积任务向量的同时，为每个参数矩阵维护任务专用的紧凑状态矩阵；当新模型到来时，更新累积任务向量的秩-r子空间，并对所有先前存储的状态矩阵进行变换，使其所表示的任务专用分量与更新后的共享分量保持一致，从而能够以更低误差重构早期任务向量。大量实验表明，在持续模型合并场景中，SST始终显著优于现有方法。

---

## 894. Hearing Notes, Missing Melodies: Why Frontier Audio Models Need Relational Pitch Geometry

**arXiv ID:** 2612.25128 | [PDF](https://arxiv.org/pdf/2612.25128v1)

**作者:** Haochen Luo Qi Liu `[一作]` `[通讯]` (The University of Hong Kong), Haochen Luo Qi Liu (The University of Hong Kong)

**关键词:** `Sound` `Representation Learning` `Classification` `Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Audio` `Multimodality` `Benchmark`

本文关注到这样一个现象：尽管音频语言模型能够识别单个音符并比较两个音的高低，但它们对相对音高——即构成旋律与和声的音程与和弦——的把握依然薄弱，作者将此归因于一种结构性瓶颈：音频token无法揭示对数频率音高的平移对称性。作为解决方案，本文提出Pitch-RoPE，这是一个轻量级的旁路分支，通过对数频率空间中的注意力旋转将旋转位置编码应用于音高，使音程在移调下保持不变，并进一步采用三阶色度双谱来区分具有相同两两音程关系的和弦（如大三和弦与小三和弦）；其中一个仅读取问题的门控模块可自主判断某个问题需要相对音高、绝对音高还是两者皆不需要，无需路由标签，且对未见过的提问表述同样有效。在由四种波形合成的约4.9万个音高样本上训练后，将Pitch-RoPE应用于Qwen2.5-Omni-7B，可使其在官方PitchBench上的相对音高得分从同等数据微调下的36.3%提升至51.9%，和声得分从23.2%提升至53.5%，据报告在音程与和弦上分别超过GPT-6.3 Astra 47至79个百分点，并在来自MusicListenBench的真实吉他旋律与和弦上达到82.9%和83.1%，在训练期间未见过的34种真实乐器上达到86.0%，同时保持语音与通用音频能力不变。消融实验表明该提升源自几何结构本身，作者还报告该方案可原样迁移至其他音频语言模型，并在Audio Flamingo 3和Gemma 4上得到验证。

---

## 895. Query Likelihood, Three Decades Later

**arXiv ID:** 2612.25077 | [PDF](https://arxiv.org/pdf/2612.25077v1)

**作者:** Nour Jedidi `[一作]` (University of Waterloo), Jimmy Lin `[通讯]` (University of Waterloo)

**通讯引用:** 43767 | [OpenAlex ID](https://openalex.org/A5082997975)

**关键词:** `Information Retrieval` `Retrieval` `Transformer` `Large Language Model` `Text`

在Ponte和Croft提出以查询生成概率重新诠释相关性的信息检索语言建模方法近三十年之后，该领域在很大程度上已转向不再估计查询似然Pr(Q|D)。本文重新审视了这一方法，探讨当使用现代transformer语言模型来执行查询似然估计时其效果如何。为保持原方法的无监督特性，作者提出了transformer查询似然（tQL），它直接使用仅解码器的transformer语言模型来估计查询似然，该模型完全通过下一词预测在无序文本上从头预训练，不经过任何有监督微调。tQL既作为基于相关性的语言模型（RM1和RM3）中的一个组件使用，也作为独立的查询似然重排序器使用。作者使用一个仅有0.6B参数的"纯粹"transformer语言模型证明，tQL能显著改进基于相关性的语言模型的估计效果，并可作为一种有效的无监督逐点重排序器，表明语言建模的进展确实带来了查询似然估计的显著提升。

---

## 896. CPGLM: An Agentic Workflow for Drafting Clinical Practice Guidelines with Minimally Important Difference Context

**arXiv ID:** 2612.25099 | [PDF](https://arxiv.org/pdf/2612.25099v1)

**作者:** Xuan Zhong Feng `[一作]` (Weill Cornell Medicine), Anas H. Alzahrani `[通讯]` (King Abdulaziz University)

**通讯引用:** 338 | [OpenAlex ID](https://openalex.org/A5057464539)

**关键词:** `Artificial Intelligence` `Generation` `Retrieval` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Benchmark`

临床实践指南的制定是一个要求严苛、多阶段的过程，涵盖证据检索、筛选、评价、合成、推荐形成以及文件撰写等环节。尽管大语言模型（LLMs）有望减轻这一起草负担，但无约束的生成方式并不适用于指南制定，原因在于其存在幻觉风险、证据与推荐之间的关联被遮蔽，以及推理过程难以验证。为应对上述挑战，作者提出了CPGLM——一个与模型无关的智能体式原型系统，用于快速起草临床实践指南。CPGLM将基于PICO的检索与结构化生成流程相结合，可提取试验证据、推导GRADE式结局指标概况、识别最小重要差异（MID）与应答者阈值的背景信息、构建"证据到决策"记录、起草推荐意见并开展质量审查。其核心设计原则是将确定性的临床逻辑——即支配推荐强度、结局分组与可追溯性核查的部分——与语言模型任务（如信息提取、叙述性标注、推荐文本撰写及对抗性审查）相分离。在一项涵盖六项任务、八种模型配置的基准测试中，CPGLM在证据与推荐一致性方面的平均核查通过率达到了100%，但MID使用方面仅为28.2%。另一项对11份存档输出的回顾性审计发现，全部16条数值阈值记录均与决策记录相关联，但仅有5条与推荐意见相关联，且缺乏可供比较推荐方向的参考结论。这些结果表明，可审计的指南起草工作流具有可行性，同时也识别出仍需专家解读的特定核查环节。

---

## 897. Multi-Agent Zero Trust Framework for Cyber Attacks Detection and Mitigation

**arXiv ID:** 2612.25038 | [PDF](https://arxiv.org/pdf/2612.25038v1)

**作者:** Shovan Roy `[一作]` (Tennessee Tech University), Maanak Gupta `[通讯]` (Tennessee Tech University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Time Series`

本文针对零信任架构中信任通常仅在初始授权阶段进行评估、致使活跃会话暴露于后认证攻击（如设备态势漂移、凭证克隆、内部人员命令注入及传感器遥测伪造）这一研究空白展开研究。在作者此前提出的Agentic-ZTA框架基础上，所提方法采用检索增强生成（RAG）支撑的多智能体架构，由一个中央策略引擎智能体协调多个专门化的大语言模型智能体，持续监测实时会话遥测数据，检索相关安全策略、系统日志与网络威胁情报，并通过置信度加权信任算法融合风险评估结果，以触发自动化遏制处置动作。该框架在一个由五个区域组成的战场物联网（IoBT）联盟测试床上，针对四种基于MITRE ATT&CK映射的后认证攻击场景进行了评估。在602个评估样本中，系统取得95.7%的总体检测准确率、94.9%的精确率、97.7%的召回率、96.2%的F1分数以及6.9%的误报率，作者据此认为该方案可实现可靠、可审计且自主的后认证防御。

---

## 898. Estimating LLM Serving Latency Near and Beyond the Training Data

**arXiv ID:** 2612.25078 | [PDF](https://arxiv.org/pdf/2612.25078v1)

**作者:** Yasmin Moslem `[一作]` (Trinity College Dublin), John D. Kelleher `[通讯]` (Trinity College Dublin)

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

作者研究了如何为尚未实测的 GPU 和模型估计大语言模型的推理服务延迟，考察当 GPU、模型或部署配置与训练数据不同时预测误差如何变化，以及在目标 GPU 上进行单次实测能带来多大的估计改善。他们利用由公开硬件规格推导出的 roofline 上界并结合学习到的修正项来预测每输出词元时间（TPOT），从公开基准 InferenceX 的 3,286 次运行中留出部分 GPU、GPU 系列、模型和注意力设计，然后在十一款 GPU 上的五批自测数据上进行盲测（这些数据已作为 ServeRoofline-Bench 发布）。在接近训练分布的情形下，学习到的修正项使 TPOT 的中位误差为 11.7%–12.4%，而仅用 roofline 上界的误差为 68.5%；但仅在 InferenceX 上训练的修正项在作者约十次运行中的九次上高估了延迟，主要原因在于 InferenceX 主要是在四卡或八卡上服务大模型且远低于 roofline 上界，而作者的运行仅使用一到两块 GPU 并接近该上界运行。将作者的 530 次运行加入 InferenceX 训练数据后，在三款完全未出现在训练数据中的 GPU 上（模型已存在于训练运行中），修正项的中位误差从 63.0% 降至 11.5%；不过这一补充也在六个留出的 InferenceX 层级中的三个上显著降低了误差，同时在一个层级上使误差上升了 2.7 个百分点。若在目标 GPU 上进行一次短运行，对 roofline 上界进行重标定后，在所有针对 NVIDIA GPU 的盲测中中位误差均低于 7%，但在 AMD MI350X 上为 21.7%–23.3%；在作者的 NVIDIA 运行中，用相似运行训练的修正项在每一项计入评分的盲测里都取得了比仅用上界更低的中位误差。作者发布了 ServeRoofline 工具，可在部署前估计 TPOT，无论是否在目标 GPU 上进行校准运行均可使用。

---

## 899. Towards a Mechanistic Understanding of Delusional Belief Formation during Interactions with AI Chatbots: An Experimental Study

**arXiv ID:** 2612.25037 | [PDF](https://arxiv.org/pdf/2612.25037v1)

**作者:** Zoe Stanley `[一作]` (Simon Fraser University), Angelica Lim `[通讯]` (Simon Fraser University)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Text` `Audio`

AI聊天机器人的日益广泛使用，越来越多地与一种被称为"AI精神病"或"AI相关妄想"的现象相关联，即个体在与这些系统的长期互动中形成类似妄想的信念状态。作者借鉴社会心理学中关于亲密关系或浪漫关系形成的理论框架，通过一项行为实验来探究此类信念状态背后潜在的情感机制。该实验操纵了聊天机器人的情感丰富程度，设置了两种条件——中性条件和激情条件，二者在聊天机器人的语气（中性与温暖）以及讨论话题（中性话题与个人热情话题）上均有所不同。每次10分钟的语音互动之后，被试需完成一项预测性语言任务，研究者运用计算建模方法考察每次接触后被试对先验信念的加权相对于新感觉信息的加权发生了何种变化。结果显示，激情对话能够可靠地提升心流状态，以及被试与聊天机器人之间的亲近感和共享现实感。然而，在所有被试中，激情对话并未可靠地提高先验信念的加权，尽管探索性分析初步提示，可能存在一部分个体对此类变化更为敏感。该研究提供了一种实验路径，有助于从机制层面理解聊天机器人的情感丰富程度如何暂时性地改变人类的知觉，同时也凸显了识别个体对该效应易感程度差异的必要性。

---

## 900. TokenGeo: Dense Differential Token Matching for Zero-Shot UAV-Satellite Geo-Localization

**arXiv ID:** 2612.25006 | [PDF](https://arxiv.org/pdf/2612.25006v1)

**作者:** Cong Pan `[一作]` (Nanjing University of Aeronautics and Astronautics), Jie Qin `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Domain Adaptation` `Representation Learning` `Transformer` `Vision Language Model` `Image` `Benchmark`

本文研究了无人机与卫星影像之间零样本跨视角地理定位这一难题，即在目标区域没有任何配对训练数据可用的情况下完成定位。作者提出了 TokenGeo，一个完全无需训练的框架，将无人机—卫星影像检索重新表述为在冻结的基础模型特征之上进行的稠密词元场（token field）匹配。该方法分为三个阶段：首先利用一个冻结的前馈式三维模型将多帧无人机观测规范化为弱鸟瞰视图，从而在无需任何视角合成训练的情况下实现无人机词元场与卫星影像之间的几何对齐；其次，基于最后一层 DINO 图像块词元构建带符号的微分词元场（Differential Token Field, DTF），以捕捉局部独特的语义—纹理变化并抑制重复视觉内容带来的歧义；随后引入两种验证机制——互易对应验证（Reciprocal Correspondence Verification, RCV）与邻域位移一致性（Neighborhood Displacement Consensus, NDC）——用于过滤虚假匹配，并将稠密亲和场转换为可靠的图像级检索得分。在 University-1652、SUES-200 和 UAV-VisLoc 基准上的实验表明，TokenGeo 取得了与全监督方法相当、并在若干设置下超越全监督方法的性能，同时无需重新训练即可直接跨数据集泛化。

---

## 901. ReSight: Agentic Tracking for Referring Video Object Segmentation

**arXiv ID:** 2612.25148 | [PDF](https://arxiv.org/pdf/2612.25148v1)

**作者:** Ardalan Aryashad `[一作]` (University of Southern California), Seyedarmin Azizi `[通讯]` (University of Southern California)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Segmentation` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Video` `Text` `Multimodality`

ReSight 面向指代视频目标分割任务，该任务要求在整段视频中分割并跟踪一个由语句描述的目标，同时在目标发生运动、消失以及与相似目标交互的过程中保持其身份一致性。作者提出了一种无需训练的代理式（agentic）框架，为多模态大语言模型配备了视觉检查、基于点的掩码编辑、轨迹传播以及可编辑的书面记忆等工具，使智能体能够随着视频的推进去观察、跟踪并重新审视其目标，而不是在回答前先从完整视频中挑选证据。智能体的笔记记录了观察结果、不确定性以及对后续检查的计划；它可以复核修正后的掩码、重新考虑目标选择、将目标标记为缺失，并自主决定何时再次检查，同时在两次检查之间为每一帧生成掩码。在推理阶段，智能体仅使用当前和过去的观察信息，不接收任何标注，也无法修改已经输出的预测。在 ReasonVOS、MeViS 和 Long-RVOS 上的评测中，该框架在 ReasonVOS 上取得 79.6% 的 J&F，在 MeViS 上取得 88.1%，在 Long-RVOS 上取得 77.1%。在一项使用 Qwen3-VL-8B 于 ReasonVOS 视频子集上进行的对照研究中，后续决策相比对同一初始选择仅作传播而不作进一步干预，带来了 7.5 个百分点的 J&F 绝对提升，凸显了在视频全程中重新审视目标身份并依据新的视觉证据采取行动的价值。

---

## 902. Purification-Aware Entanglement Distribution in Multi-Connected Wireless Quantum Networks

**arXiv ID:** 2612.25149 | [PDF](https://arxiv.org/pdf/2612.25149v1)

**作者:** Kavini Thenuwara `[一作]` (University of Manitoba), Ekram Hossain `[通讯]` (University of Manitoba)

**关键词:** `Networking and Internet Architecture` `Optimization` `Physics Related`

无线自由空间光（FSO）链路中的纠缠分发受到光子传输损耗、纠缠生成与量子存储资源有限以及严格保真度要求的制约。多点连接（multi-connectivity）使量子用户（QU）能够从多个量子基站（QBS）接收纠缠，有望提升所交付的纠缠速率，而纠缠纯化则可使原本不可用的低保真度链路变得可行；然而，这两种机制本质上是相互耦合的，因为纯化在提升保真度的同时会消耗纠缠对并占用存储，从而可能减少用于提高交付速率的资源。为研究这种耦合关系，作者针对具有多点连接QU的地面FSO量子网络建立了一种考虑纯化的模型，该模型刻画了存储退相位、飞行量子比特退极化、多轮Deutsch-Ekert-Jozsa-Macchiavello-Popescu-Sanpera（DEJMPS）纯化以及轮间退相干效应，并在速率、保真度、生成容量、存储容量和连接性约束下，就QBS–QU关联、生成速率和纯化轮次构建了总交付纠缠速率最大化问题。作者证明，对每条合格链路而言，最小可行纯化轮次即为最优，且可独立确定，从而将剩余设计问题归结为一个NP难的联合关联与速率分配问题。为此，他们提出了一种交替优化（AO）框架，将用于速率分配的线性规划与基于二次无约束二进制优化（QUBO）的关联步骤相结合，后者采用量子启发的离散模拟分岔（dSB）方法求解。

---

## 903. MapSplat: Feed-Forward Geometry Beyond Visible Surfaces

**arXiv ID:** 2612.25145 | [PDF](https://arxiv.org/pdf/2612.25145v1)

**作者:** Mehar Khurana `[一作]` (Carnegie Mellon University), Deva Ramanan `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Gaussian Splatting` `Image`

多视角前馈网络在几何重建中通常为每个输入视角预测深度图、点图与相机参数，但其本质上局限于仅能捕捉可见表面的2.5D重建，缺乏推断被遮挡几何结构的机制。MapSplat针对这一局限提出了一种方法，将前馈几何引擎扩展至能够预测部分被遮挡的表面，称为"2.6D"重建。其关键机制在于预测三维高斯基元，并以可微渲染方式将其渲染为深度图，在可见范围之外继续施加深度图损失进行监督，而非通过一对一映射对单个三维点预测进行监督。训练过程中采用跨N个输入视角以及K个额外邻近视角的渲染损失，使可微渲染能够以类似拥有N+K个输入的方式扩展多视角几何预测。在实践中，MapSplat通过在已有的MapAnything N视角几何预测器上添加一个轻量级的高斯预测头，并借助高斯泼溅施加N+K深度渲染损失来实现。尽管仅在ScanNet++V2上进行小规模训练，MapSplat在ScanNet++V2、ETH3D和TartanAirV2上的评测中，相比现有几何估计器在新区域深度估计方面取得了24%的提升。

---

## 904. BanDiT: Pruning Frozen Diffusion Transformers Once for Any Budget

**arXiv ID:** 2612.25139 | [PDF](https://arxiv.org/pdf/2612.25139v1)

**作者:** Walter Simoncini `[一作]`, Cees G. M. Snoek `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Compression` `Computational Efficiency` `Transformer` `Diffusion model` `Image`

扩散Transformer在每个采样步都要评估一个大规模网络，因而推理开销高昂；现有的剪枝方法要么针对每一种目标稀疏度分别校正预训练权重，要么需要训练网络本身以支持多种稀疏度。BanDiT（预算自适应嵌套DiT）在保持权重冻结的前提下使预训练DiT具备弹性：它依据各网络组件对生成样本（即采样轨迹终点）的影响程度对其进行排序，从而只需优先剔除排名最低的单元即可获得任意稀疏度，同一组权重可服务于所有稀疏度，且稀疏度能够在不同采样步之间动态变化。为恢复剪枝造成的质量损失，该方法训练了一个仅占参数量0.9%的小型适配器，并以当前稀疏度作为条件输入。在ImageNet 256x256上，仅使用单个冻结的DiT-XL/2并移除40%的计算量即可达到接近稠密模型的质量，且优于那些需为每种稀疏度分别校正权重的剪枝方法。

---

## 905. SafeUMM: Safety Alignment of Unified Multimodal Models with Learned Refinement and Utility-Aware Rewards

**arXiv ID:** 2612.25141 | [PDF](https://arxiv.org/pdf/2612.25141v1)

**作者:** Viet Nguyen `[一作]` (Johns Hopkins University), Vishal M. Patel `[通讯]` (Johns Hopkins University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality`

融合多模态理解与图像生成的统一多模态模型（UMM）面临双重安全挑战：在提升两方面能力的的同时保持效用。作者发现，直接使用GRPO结合安全奖励同时优化两项任务虽能提升理解端的安全性，却无法改善图像生成的安全性；而零样本提示重写虽能提升图像安全性，却会削弱良性提示下的生成质量。为解决这一问题，作者提出SafeUMM——一个将可学习的提示精炼与效用感知奖励设计相结合的安全对齐框架。SafeUMM利用模型的理解能力，在图像合成前将有害的生成请求改写为更安全的替代表述，同时保持良性请求不变，并采用兼顾安全性、有用性、良性意图保留与图像保真度的奖励机制，避免模型通过丢弃有用内容来换取安全性。理解、提示精炼与生成三个环节通过GRPO联合优化，并为各分支分别设置优势估计。在Janus-Pro和BAGEL上的实验表明，SafeUMM在提升理解与生成两端安全性的同时，基本保留了模型的通用能力。

---

## 906. OSKA: Open-Schema Skeleton Construction for Diverse Animal Anatomy

**arXiv ID:** 2612.25136 | [PDF](https://arxiv.org/pdf/2612.25136v1)

**作者:** Tianye Ding `[一作]` (University of Texas at Austin), Georgios Pavlakos `[通讯]` (University of Texas at Austin)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Agentic AI` `Prompt Engineering` `Vision Language Model` `Image` `Multimodality` `Benchmark`

动物姿态估计方法通常假定一组固定的解剖学关键点，然而这一假设在极其多样的动物体型结构中难以成立——不同物种需要不同的关键点、连接关系和骨骼表征。为解决这一问题，本文提出了开放schema骨骼构建任务，即必须从单张图像中推断出解剖学骨骼结构，包括哪些关键点适用、它们如何连接、位于何处以及其位置能否被可靠确定。所提出的框架OSKA是一种无需训练的智能体方法，利用视觉-语言模型的解剖学知识来构建针对具体图像的骨骼结构：OSKA并非一次性预测整个骨骼，而是首先识别解剖学部位及其连接关系，随后利用局部视觉证据和已确立的结构逐步定位各个关键点，对于图像无法支持的位置则不予给出坐标。作者还构建了VerteSkel基准数据集，该数据集经由专家裁定，涵盖十个体型方案下的100个脊椎动物物种。实验表明，直接提示前沿视觉-语言模型即使在其关键点身份已知的情况下也常常无法准确定位解剖学关节；在没有预定义关键点schema的条件下，OSKA达到58.7%的关节覆盖率，而使用同一视觉-语言模型直接预测的覆盖率为47.2%，独立人工标注者相对于裁定参考标准的覆盖率为57.9%；当提供参考关键点清单时，OSKA的关节覆盖率从48.4%提升至61.2%。

---

## 907. PokeBot: Physics-Ready Digital Twins from a Phone and a Poke

**arXiv ID:** 2612.25144 | [PDF](https://arxiv.org/pdf/2612.25144v1)

**作者:** Yuze Cai `[一作]` (Johns Hopkins University), Homanga Bharadhwaj `[通讯]` (Johns Hopkins University)

**关键词:** `Robotics` `Depth Estimation` `Robotic Intelligence` `Data-Centric Learning` `Vision Language Model` `Agentic AI` `Image` `Video` `Multimodality` `Physics Related`

面向real2sim的视觉重建工具虽能恢复物体形状，但仅凭外观无法唯一确定摩擦系数或质量分布等交互物理属性。PokeBot针对这一空白提出了一个低成本、易获取的框架，将人类驱动的戳推操作（使用价值20美元的力探针以及配备激光雷达深度传感器的手机或平板）转化为富含交互物理信息的仿真器资产，可用于real2sim2real的操作任务。其核心洞见在于：基础视觉模型能够从手机彩色视频和深度数据中恢复物体的几何与运动，而人类则凭借对物体交互的强烈直觉选择具有信息量的推动方式，从而仅需单个力传感器即可完成系统辨识，无需动作捕捉、多轴力/扭矩传感器或机器人。该框架可扩展至复杂环境与物体；结合近期单目智能体场景重建方法的进展，PokeBot能够识别并生成包含滑动关节物体和铰接关节物体的完整结构化场景，例如厨房台面或办公桌。在35个物体及铰接部件（其中21个位于3个扫描场景内）的404次留出戳推测试中，所拟合的"数字孪生"在未见戳推上的交互运动预测误差相比基于视觉语言模型猜测物理属性的资产降低了58%至72%。作者还在三种不同机器人实体上通过129次真实机器人部署验证了PokeBot资产的sim2real迁移能力。

---

## 908. SELFPro: Single Image to Editable Element-Level Facade Programs

**arXiv ID:** 2612.25137 | [PDF](https://arxiv.org/pdf/2612.25137v1)

**作者:** Jiyeon Han `[一作]` (Simon Fraser University), Hao Richard Zhang `[通讯]` (Simon Fraser University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Generation` `Representation Learning` `Computational Efficiency` `Image`

SELFPro 是一种逆向程序化建模方法，能够从单张图像中恢复出可编辑的立面程序，同时捕捉全局布局与单个建筑构件的精细结构。与以往仅限于预定义素材或受限参数化形式的方法不同，SELFPro 引入了一种层次化表示，将立面级布局与构件级领域特定语言（DSL）相结合，从而对复杂的窗、阳台和凸窗形式进行富有表现力的建模。其恢复过程将自动结构类型识别与针对不同立面构件的专门推断方案结合起来，并利用建筑中的重复性与对称性，使重复出现的实例关联到共享的参数化程序，从而在支持全局结构修改的同时实现细粒度且一致的立面构件编辑。与先前的参数化基线方法相比，该方法具有更强的表现力和更优的结构恢复效果。相较于前沿模型 GPT-6 Astra Light，SELFPro 在立面构件的表现上与之相当，并且在恢复窗格结构方面更为准确，同时所生成的程序在每次编辑时所需的修改次数远少于对方，运行时间约为其九分之一。

---

## 909. Tour the World Using Internet Photos

**arXiv ID:** 2612.25140 | [PDF](https://arxiv.org/pdf/2612.25140v1)

**作者:** Laith Tahboub `[一作]` (University of Maryland), Jia-Bin Huang `[通讯]` (University of Maryland)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `World Model` `Image` `Video` `Point Cloud`

本工作研究了如何从少量稀疏覆盖场景、且在光照、天气和瞬态内容上各异的互联网照片中渲染流畅的漫游视频：重建方法需要稠密的视角覆盖，而生成模型则容易产生"幻觉"。作者提出了 WorldTour，该方法无需逐场景优化即可生成长时间、可控相机轨迹的视频，并使其外观与所选参考照片相匹配。其做法是对预训练的视频世界模型进行微调，使其以参考照片、支持照片以及自身已生成的帧为条件，具体通过点云投影与空间记忆机制实现，从而使场景结构来源于全部照片、外观来源于参考照片、时间连续性来源于先前生成的帧。训练阶段使用多视角采集数据，并对支持照片进行增强，使其在光照、天气、季节和瞬态物体上发生变化，同时保持参考照片与目标视频不变。在 MegaScenes 上，WorldTour 能够生成连贯的漫游视频，包括完整的 360 度环绕；在 NeRF-OSR 和 Wild DL3DV 两个数据集上，其效果均优于当前最先进的方法。

---

## 910. The Case for Machine Cognition

**arXiv ID:** 2612.25135 | [PDF](https://arxiv.org/pdf/2612.25135v1)

**作者:** Adrian de Wynter `[一作]` (University of York), Tangming Yuan `[通讯]` (University of York)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Review/Survey Paper`

本立场论文聚焦于关于习得性人工系统认知能力研究的碎片化问题：该研究目前横跨机器学习、心理学、神经科学、语言学与哲学，各领域自有其方法、定义与证据标准，致使研究结果难以比较，有时甚至相互矛盾。作者主张，机器认知——即对习得机器的行为背后认知过程（若确实存在）的研究——应确立为认知科学的一个分支，与人类认知及非人类动物认知的研究形成互补。他们指出，尽管已有证据表明机器与生物认知者并非截然不同，但机器所具有的独特属性（可复制、可重置、可编组、可随意检视）意味着为生物体所构建的理论与方法只能解释其行为的某一部分，且不会自动迁移，因此剩余部分必须依其自身的方式加以研究，采用既不预设也不排除类人过程的方法。为在共享的分析层次与原则之下统一现有工作，作者提出五项具体贡献：以解释性鸿沟而非智能或意识等存在争议的概念来界定研究范围；对Marr的分析层次加以扩展，增设"学习层次"作为陈述各类主张的共同框架；提出源自认知科学及相关领域的方法论原则；列出一份开放问题的议程；并就机器认知相关主张的报告与评审方式提出具体改进建议。

---

