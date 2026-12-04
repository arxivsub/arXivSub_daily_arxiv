# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-04 | 今日论文总数: 962

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. SemCDCL: Conflict-Driven Semantic Backjumping for Efficient Language Model Reasoning

**arXiv ID:** 2612.05374 | [PDF](https://arxiv.org/pdf/2612.05374v1)

**作者:** Jia Song `[一作]` (Jilin University), Lei Wang `[通讯]` (Jilin University)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

引入了一种模型无关的推理算法，通过冲突驱动的语义回跳来修复语言模型生成的推理错误。 创新点在于将冲突分析与语义nogood学习结合，并利用显式依赖关系实现非顺序回跳，避免重新生成无效后缀。 采用了结构化记录（claim + 依赖）、冲突提取与最小化、双向语义匹配（蕴含+值哈希）以及nogood持久化与后退搜索等技术。 使用了四个推理基准数据集：GSM8K、MATH‑500、GPQA Diamond 和 BIG‑Bench Hard。 与贪婪Chain‑of‑Thought、Self‑Consistency、Tree of Thoughts 以及顺序修复进行比较，平均准确率为 63.8%（比顺序修复提升 0.4pp），生成 token 减少 14.8%，但总等价计算略高。 主要局限在于仅在单一生成器‑验证器组合和预生成候选图上评估，验证成本仍高，且安全性依赖冲突与匹配的准确性。

---

## 2. Deterministic and Probabilistic Spatio-Temporal Interaction Order Prediction from Human Mobility

**arXiv ID:** 2612.04908 | [PDF](https://arxiv.org/pdf/2612.04908v1)

**作者:** Jing Li `[一作]` (York University), Manos Papagelis `[通讯]` (York University)

**关键词:** `Machine Learning` `Transformer` `Diffusion model` `Score-based Model` `Time Series` `Sequential` `Graph`

本文提出了在移动代理中预测未来交互的任务，即 ST-IOP，预测谁会在何地、何时相遇、持续多长时间以及交互的时间顺序，并给出了确定性模型 InteractDiff 与无训练的概率性扩展 InteractDiff++。 核心创新在于：① 通过事件级离散扩散框架先预测移动事件（位置与停留时长），再从预测轨迹生成交互与其顺序；② 在概率预测中加入可达性约束的多路径解码，保留多条可行轨迹并通过采样推断交互出现与顺序概率；③ 结合时间嵌入与因果自注意，使模型能捕捉时间与空间的联合模式。 采用的技术包括四叉树空间离散化、事件级离散扩散模型、时间位置嵌入、因果自注意机制、可达性约束的多路径解码、贝叶斯概率估计（Brier 分数）以及对多路径的平均置信度加权。 实验数据涵盖三组仿真城市（ATL Metro、SFCO、Beijing）和两组真实出租车轨迹（Rome、Porto），每组均采用相同的四叉树划分和交互阈值进行评估。 在与 Markov、LSTM、GRU、FLASHBACK++、THP、DSTPP、DiffTraj、GenMove 等轨迹预测基线以及 TGN、EdgeBank、DyGFormer 等时序图链接预测基线对比中，InteractDiff 在轨迹准确率提升约30%–32%，交互 F1 提升约35%–45%，排序相关性（Kendall τ）提升约15%–20%；InteractDiff++ 在多路径覆盖率、交互出现概率和顺序概率评估中显示出较低的 Brier 分数，证明其概率预测质量优秀。 局限性包括：① 仅以离散细胞为单位，无法捕捉连续空间细节；② 多路径解码受可达性阈值限制，可能排除长距离转移；③ 交互顺序覆盖率仍受限于采样的联合路径，难以覆盖所有真实交互；④ 对大规模、稀疏或高动态环境的可扩展性与实时性尚未充分验证。

---

## 3. Seoul World Model 2: Agentic Simulation of a Real City from Ground to Sky

**arXiv ID:** 2612.05086 | [PDF](https://arxiv.org/pdf/2612.05086v1)

**作者:** Geon Yeong Park `[一作]` (KAIST AI), Jin-Hwa Kim `[通讯]` (NAVER AI Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Transformer` `Vision-Language-Action Model` `Agentic AI` `Retrieval-Augmented Generation` `World Model` `Image` `Video` `Text` `Multimodality`

提出了Seoul World Model 2（SWM2），一种端到端的代理式世界模拟器，能根据自然语言查询自动规划摄像机路径并生成从地面到天空的真实城市视频模拟。 创新点在于：①将多模态检索（图像、地图、地形等）与物理推理相结合的代理式工作流；②使用“模拟草稿”将参考图像编辑成事件演进的关键帧；③构建统一的多尺度视频生成模型，实现地面到空中无缝切换。 技术包括：大型文本-视频模型Cosmos 3的改进、摄像机动作归一化、GPS‑band RoPE、几何条件插值、场景草稿生成的图像编辑基础模型、以及多步因果蒸馏训练。 使用了约 1.26 百万张街景与航拍全景（覆盖首尔主要城区），结合建筑高度、道路网络、地形记录以及CARLA‑AIR与真实城市重建的合成视频。 与SWM1及多种现有世界模型/视频编辑基线对比，SWM2在街景FVD下降 27.3%、航拍摄像机误差下降 65.9%，并将模拟成功率从 31.8% 提升至 83.3%，同时保持更好的场景保真度和摄像机轨迹跟踪。 局限性包括：仍依赖外部LLM进行代理规划，模拟细节受限于合成与真实数据的稀缺；对跨时间参考的适配仍不完美；对极端或新颖事件的物理真实性需要进一步的RL或物理仿真支持。

---

## 4. HARP: Rethinking ATPG-Augmented On-Chip Random Patterns to Enhance Test Efficiency

**arXiv ID:** 2612.04797 | [PDF](https://arxiv.org/pdf/2612.04797v1)

**作者:** Md Rezoan Ferdous `[一作]` (University of Florida), Swarup Bhunia `[通讯]` (University of Florida)

**关键词:** `Hardware Architecture`

提出一种混合测试生成框架HARP，利用ATPG增强的芯片内伪随机模式与全扫描ATPG相结合，显著降低测试模式数和测试周期； 创新点在于：①将ATPG生成的PI位与芯片内LFSR产生的状态位组合为“ATP-augmented random pattern”，无需扫描移位；②采用可观测测试点（TP）提升低可观测网的检测率；③实现轻量级变体无TP以降低面积； 技术包括：ATPG生成与仿真、扫描链改造为LFSR、可观测TP插入（XOR门）、基于SCOAP/超图的TP分析、Pareto最优随机-ATPG覆盖分配、PRNG配置与注入； 数据集：15个设计，包括11个ISCAS89/ITC99/MIT-CEP基准和4个AI加速器（4/8层MLP、CNN），使用Skywater 130nm库； 比较方法：对比基准无TP（Baseline-L）与插入TP的Baseline，测量随机模式覆盖率、模式数量、测试周期及面积开销；结果显示HARP平均减少33.4%模式、27.8%周期，TP插入版平均减少39%模式、28.3%周期，覆盖率提升至≈89%； 局限性：需要额外的扫描/TP插入硬件，面积增加最多0.13%；对不同设计参数（TP比例、XOR输入、种子）敏感；在极小设计或缺乏低可观测网时收益有限；实现依赖现有扫描链，难以兼容所有设计风格；

---

## 5. Causal Claim-to-Trust Graph: Calibrating Long-Horizon Trust from Claim-Level Failure Provenance

**arXiv ID:** 2612.04824 | [PDF](https://arxiv.org/pdf/2612.04824v1)

**作者:** Anand Ramaswamy Jayshree `[一作]` (University of Arizona), Shanduojiao Jiang `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Agentic AI` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Graph`

设计并评估了基于因果的信任图（Causal Claim‑to‑Trust Graph）和对应的更新规则，用于在多智能体 LLM 系统中根据失败原因动态调整子代理的信任； 创新点在于：①引入匹配反事实基准 CausalTrustBench，隔离失败原因；②将失败的因果信息（原因、持久性、作用范围、是否已解决）编码为图结构；③通过显式因果更新规则显著降低委派误差和信任失配； 使用的技术包括：LLM 监督器（GPT‑4o‑mini、Claude Haiku 5.5、Llama‑3.3‑70B）、基于图的因果记录、规则化更新、混合效应模型、统计检验等； 使用的公开数据集：FEVER、HotpotQA、GSM8K 以及自定义的模拟检索工具任务； 比较方法：将 Causal Claim‑to‑Trust Graph 与无记忆、原始历史、结果仅记忆、技能条件记忆等多种记忆方式进行对比，评估指标包括信任校准误差（TCE）、作用范围误差（TUSE）、委派后悔（regret）等。实验结果显示，真因果规则可将 TCE 降至 0.024、TUSE 降至 0.003、后悔降至 0.005，明显优于基线；但在不同模型上表现不一，Graph 在某些模型上甚至不优于技能条件记忆； 局限性包括：①因果归因精度不足，尤其是缺失上下文的识别率低；②更新规则需手工设定或依赖真因果标签，难以在真实系统中部署；③基准使用人为构造的失败与人工诱导的持续弱点，缺乏自然多样性；④Graph 的 prompt 长度显著增加，成本提升；

---

## 6. Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories

**arXiv ID:** 2612.04967 | [PDF](https://arxiv.org/pdf/2612.04967v1)

**作者:** Mario Michael Krell `[一作]` (DoorDash), Marcus Yearwood `[通讯]` (DoorDash)

**关键词:** `Machine Learning` `Recommendation System` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Tabular` `Time Series` `Sequential` `Benchmark`

提出 PantryBenchGen，一个基于订单历史通过语义轴生成多样化、可验证的记忆评估问答集的流水线； 通过引入五个可约束的语义轴（记忆类型、检索类型、动词、名词、情境）显著提升问答多样性与覆盖率，并通过 Vendi 指标量化多样性； 采用大型语言模型（GPT‑5.6、Claude Opus 5、Gemini 3.5 Flash）进行问题撰写与答案生成，利用 Stanza 进行语法审核、LLM 判断验证答案与证据，并使用 SQL/记忆存储（Mem0、Letta）做基准测试； 在两套数据集上验证：私有 100 账户的食物与杂货递送历史（约 112k 订单）和公开的 Delivery Hero Recommendation Dataset（约 9.4 M 条订单，涵盖斯德哥尔摩、新加坡、台北）； 与多种记忆实现（原始事件、SQL 代理、Letta、Mem0、Mem0‑steered、Mem0‑retrieval）比较，发现原始历史在答案准确率最高，但各系统在不可回答问题上的正确放弃率、时间顺序查询准确率及聚合查询准确率存在显著差异； 受限于语义轴范围导致缺乏主观性和动态更新评估，LLM 依赖度高、判定标准主观且缺乏人类盲审验证，且私有历史无法公开复现，限制了结果的可复现性与泛化。

---

## 7. Do Large Language Models Chase Trends? Evidence from Look-Ahead-Free Daily Forecasts of the Nasdaq-100

**arXiv ID:** 2612.04972 | [PDF](https://arxiv.org/pdf/2612.04972v1)

**作者:** Yujing Liu `[一作]` `[通讯]` (Georgia Institute of Technology), Yujing Liu (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Finance Related` `Transformer` `Large Language Model` `Time Series` `Tabular` `Benchmark`

设计并实施了一个前瞻性实验，对五个预算级LLM在2025年9月2日至2026年11月23日的Nasdaq-100指数每日收盘价进行预测，评估其外推、记忆、区间校准和交易有效性。 提出了发布日门控、时间点视图、打乱测试等前瞻性评估框架，并系统检验LLM在市场预测中的记忆与外推行为，首次以后训练数据无法被模型记忆的条件下评估其预测性能。 使用OpenRouter接口、Python驱动的调度工具、打乱检验、回归分析、Mincer–Zarnowitz、Diebold–Mariano、区间得分等金融预测评估方法。 采用FRED提供的Nasdaq‑100每日收盘价（2025‑09‑02至2026‑11‑23）以及经过时间限制的新闻摘要数据库。 通过与无变动预测、波动率规则、买卖持有和方向性准确率等基准对比，结果显示LLM在点预测、区间覆盖和交易收益上均未优于随机行走或持有指数，区间覆盖约为80%水平的三分之二。 仅针对单一指数和单一路径，模型与推理模式、推理供应商未完全交叉，新闻工具有限，交易假设过于乐观，样本量有限导致统计功效不足。

---

## 8. InSync: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning

**arXiv ID:** 2612.04415 | [PDF](https://arxiv.org/pdf/2612.04415v1)

**作者:** Junwei Yu `[一作]` (UC Berkeley), Trevor Darrell `[通讯]` (UC Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Reinforcement Learning` `Agentic AI` `Text` `Multimodality`

提出一种基于世界状态验证器的强化学习框架，将系统2的 VLM 规划器与系统1的低层策略对齐，解决规划与执行之间的错配问题。 核心创新在于利用训练时可获取的世界状态信息，给规划器提供细粒度的“误差”奖励，从而实现对每一步规划决策的精确惩罚与奖励；并将该机制嵌入 GRPO，形成全新的 TURN‑LEVEL RL 策略。 技术主要包括：①基于规则的世界状态验证器；②对现有 GRPO 的扩展，加入误差计数和细粒度奖励；③多任务训练与动态采样；④对 VLM 规划器（如 Qwen3.5‑4B、Gemma‑4‑E4B‑it）进行 LoRA 微调与 RL。 数据集与环境：EmbodiedBench（EB‑ALFRED 与 EB‑Habitat）、RoboLab‑120（含 π_0.5 VLA 与 Cosmos3‑Nano‑Policy WAM）、LIBERO‑PRO。 与现有基线（RoboGPT‑R1、WAP、RoboAgent、GRPO、GiGPO 等）比较，实验显示该框架在 EB‑ALFRED 的任务成功率从 72.7% 提升至 83.7%（+11%），在 RoboLab‑120 上从 25.6% 提升至 30.3%（+4.7%）或 40.8%（+6.6%）；在跨环境/任务、跨策略转移中也保持或超过基线，且训练样本与 FLOPs 需求显著下降（≈3.9×-4.5×）。 主要局限包括：验证器仅基于手工规则，难以自动推理更复杂的世界状态；框架目前针对离散命令序列，对连续控制或高维动作空间的适配尚未深入；在极端外部扰动或动态变化的真实环境中，误差检测与补偿的鲁棒性仍需验证。

---

## 9. Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It

**arXiv ID:** 2612.04613 | [PDF](https://arxiv.org/pdf/2612.04613v1)

**作者:** Jay Desai `[一作]` (Amazon), Srinivasan H. Sengamedu `[通讯]` (Amazon)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

研究了AI编码代理在解决Bug修复任务时过度添加不必要代码的现象，并提出了衡量这一行为的Over‑Engineering Score指标； 创新点在于引入基于参考补丁的尺寸与位置比率度量，揭示了“Goldilocks zone”——1至1.5倍参考大小的补丁最易成功，并验证了一句简短系统提示能显著减少过度补丁； 使用了LLM代理生成补丁、自动化对比工具以及对补丁的行级差异分析； 主要数据集为SWE‑bench Verified、Multilingual和Pro的Python/多语言Bug修复任务，共计约6,790 agent‑task 组合； 实验通过对比有无“minimality constraint”条件下的补丁尺寸、token消耗与解决率进行配对Wilcoxon及McNemar检验，结果显示约40%平均尺寸缩减，token下降约15%–42%，但整体解决率无显著变化； 局限性包括需要参考补丁、仅衡量与参考的相似度而非功能等价、受限于单一任务类型与单次实验运行、以及不同模型/工具配置可能导致的偏差。

---

## 10. GenWebSec: Adaptive Web Application Firewall Hardening with Co-Evolving LLM Attack and Defense Agents

**arXiv ID:** 2612.04641 | [PDF](https://arxiv.org/pdf/2612.04641v1)

**作者:** Vahid Babaey `[一作]` (University of North Carolina at Charlotte), Arun Ravindran `[通讯]` (University of North Carolina at Charlotte)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text`

设计并实现了GenWebSec，一个将LLM攻击和防御代理对接、以实际执行结果为准则的闭环WAF硬化框架，自动生成与验证绕过Payload并合成最小化规则集； 1）通过执行验证闭环，使攻击者在每次防御更新后持续适配；2）引入覆盖检查的分组合成，显著压缩规则集并降低LLM调用成本；3）验证生成规则在不同WAF引擎、攻击模型、应用与后端之间的迁移性与鲁棒性； LLM（GPT‑4.1‑mini）用于生成攻击和防御规则；基于ModSecurity+OWASP CRS的WAF执行引擎；Levenshtein距离+DBSCAN用于聚类；规则验证通过实际后端请求与WAF重放； 六个自定义注入页面（四SQLi、两XSS），ModSecurity + OWASP CRS 4.29.0；外部应用bWAPP和OWASP Juice Shop用于迁移测试；使用CSIC、Torpeda、FuzzDB、Dalfox等公开Payload集； 对比PP（单个Payload）、RG（随机分组）和CG（结构聚类）三种合成方式；在固定语料和自适应循环两种实验模式下评估规则数量、覆盖率、LLM调用量、误报率；实验结果显示CG/ RG在固定语料下可将规则从百计压缩到1-3条，同时保持≈100%覆盖；自适应循环中CG仅需1-4条规则即可封闭≈99.9%绕过； 1）实验仅涵盖SQLi/XSS两类注入与六个简易页面，未覆盖更复杂业务逻辑；2）规则生成依赖ModSecurity语法，移植至非CRS WAF需额外工作；3）聚类基于字符相似度，未完全捕获语义相同的变体；4）收敛与误报率评估受有限搜索预算与benign样本限制，无法证明绝对无误报或无遗漏。

---

## 11. Diagnosis-Guided Recovery from Curriculum Stalls in Agentic Robot Reinforcement Learning

**arXiv ID:** 2612.05022 | [PDF](https://arxiv.org/pdf/2612.05022v1)

**作者:** Hui Yang `[一作]` (Hunan University), Gim Hee Lee `[通讯]` (National University Of Singapore)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

提出了CADRE框架，通过固定物理里程碑实现机器人强化学习过程中的诊断与恢复； 创新点在于将阶段目标与奖励潜力分离，使用物理里程碑作为统一的失败定位与修复评估标准，并在阶段入口恢复点上执行有针对性的奖励修正； 利用大型语言模型生成任务分解、课程与奖励，使用PPO训练策略，结合可视化与物理rollout的诊断证据进行奖励修正； 在IsaacSim（Isaac Lab）和ManiSkill两大仿真平台上的6个操纵任务与5个任务进行评估； 与HARBOR和CurricuLLM基线相比，CADRE在复杂序列任务（如堆叠、插入）上取得更高成功率，并在所有任务上训练交互步骤显著降低； 局限在于不同原因可能产生相同的行为证据，难以确定因果关系；物理里程碑的有效性依赖于谓词准确性，且在某些复杂场景下仍可能缺乏完整的诊断覆盖。

---

## 12. Agent Memory Scaling Laws for Verified Trainium Kernel Generation

**arXiv ID:** 2612.04978 | [PDF](https://arxiv.org/pdf/2612.04978v1)

**作者:** Simran Kaur `[一作]` (AWS Agentic AI), Stefano Soatto `[通讯]` (AWS Agentic AI)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

研究在验证 Trainium kernel 生成中，探讨不同规模与组成的课程对搜索成本的影响，并提出离线指标 spec lift 用于选取有效课程。 创新点在于揭示课程规模与时间提升之间的幂律关系，证明教师-curated 课程可显著降低搜索成本，并将 spec lift 作为可预测课程价值的工具。 使用大语言模型生成 Rust 代码并通过形式化验证器检查，采用输出 token 计数衡量搜索时间，并对比随机、教师-curated 与通用课程。 训练集由 18 个已验证的 Trainium kernel 组成，测试集为 4 个保留的目标 kernel。 通过平均 log speedup、solve 率和总美元成本进行对比；教师-curated 课程实现约 2.9 倍 token 速度提升，solve 成本降低 52%，且在弱模型上显著提升成功率。 局限性包括仅测试少量 kernel、固定搜索流程、未考虑自适应课程、仅在 Rust/ substrate 上验证，以及未评估更难或跨任务的 kernel。

---

## 13. Fast and Interpretable Sequence Classification through Lazy Rule Learning

**arXiv ID:** 2612.05078 | [PDF](https://arxiv.org/pdf/2612.05078v1)

**作者:** Pengju Li `[一作]` (Dalian University of Technology), Zengyou He `[通讯]` (Dalian University of Technology)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Computational Efficiency` `Text` `Time Series` `Biomedical Data`

提出了一种基于惰性学习的可解释序列分类方法，通过为每个待分类序列生成一条最具判别力的短子序列规则来实现分类。 创新点在于将惰性学习与局部最佳规则挖掘相结合，预先统计所有长度≤u的k‑mers在各类别中的分布，只为每个测试序列挑选精确率与召回率兼顾的最佳规则，既保持高度可解释性又显著提升计算效率。 核心技术包括：滑动窗口提取k‑mers、哈希表存储k‑mer在各类别中的频数、规则评分函数 f(r)=α·precision+(1-α)·recall、在无法匹配时使用最长公共子序列（LCS）回退，并提供多项式时间的预测实现。 在14个真实世界数据集上评估，涵盖文本（News、Webkb等）、生物（Gene、Epitope）和传感器/时间序列（Auslan2、Context、Pioneer等）等多种类型。 与CR2N、DISC、SeqDT和RSForest等基线比较，方法在准确率和宏F1得分上与最强对手（RSForest或SeqDT）相当或略优；规则平均长度显著更短（平均≈2.1），运行时间最快，尤其在大规模文本集上表现出明显优势。 局限性包括：仅使用短连续子序列，难以捕获长距离或间隙模式；预计算阶段内存随词表/最大子序列长度增长；回退机制虽罕见但仍包含转导成分，缺乏完全归纳式推理。

---

## 14. LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization

**arXiv ID:** 2612.04462 | [PDF](https://arxiv.org/pdf/2612.04462v1)

**作者:** Yingxiao Huo `[一作]` (University of Manchester), Mingfei Sun `[通讯]` (University of Manchester)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Large Language Model` `Image` `Text`

提出了一种新的基于对数几率回归的政策优化方法——Local‑Curvature Advantage Logit Regression（LC‑ALR），在该方法中对状态依赖的偏移量（SDO）进行解析优化，保证在使用函数逼近时保留 Fisher 形状，从而实现 PMD 与 NPG 的桥接，并给出了高效的 minibatch 一阶实现与大动作空间的 Top‑K 近似。 创新点：①首次把 SDO 作为可解析变量纳入目标，消除冗余方向并保持局部 Fisher 几何；②通过此分析得到的目标在局部线性化时正好等价于 NPG；③提供理论的平均后悔上界，并量化 Top‑K 近似的误差；④把上述方法与现有离散控制与 LLM 后训练相结合，展示了实际效能。 使用技术：策略镜像下降（PMD）、自然策略梯度（NPG）、对数几率回归、解析优化 SDO、Fisher 信息矩阵几何、Minibatch 一阶优化、Top‑K 近似、RLHF/RLVR 目标。 数据集：
- Atari 游戏（多种 Atari 100k 任务）
- Procgen 生成环境
- 大规模语言模型后训练：Llama (3B、8B) 与 Qwen (3B、7B) 的 RLHF（人类反馈）与 RLVR（可验证奖励）任务。 对比方法：PPO、ACKTR、V‑MPO、MDPO、GRPO。实验结果：
- 在 Atari 上，LC‑ALR 在 IQM、均值、众数上分别提高 44%、90% 与 52%；
- 在 Procgen 上超越 PPO，在所有聚合指标上提升显著；
- 在 LLM 后训练中，LC‑ALR 与 PPO/GRPO 的奖励和 KL/熵指标相当，且在 RLHF/RLVR 任务上保持或略优；
- Ablation 证明不优化 SDO（零或均匀偏移）会导致性能衰退或 KL/熵异常。 局限性：①理论分析基于准确优势，实际训练使用噪声优势；②Top‑K 近似假设旧策略分布足够集中，对高熵策略可能失效；③实验仅在现有 PPO/GRPO 框架中替换 actor 损失，未设计完整的 LC‑ALR 训练流程。

---

## 15. How soon AI crawlers fetch new pages: a paired comparison with Googlebot

**arXiv ID:** 2612.05157 | [PDF](https://arxiv.org/pdf/2612.05157v1)

**作者:** Jens E. d'Hondt `[一作]` (Prerender.io), Joe Walsh `[通讯]` (Prerender.io)

**关键词:** `Databases`

对Prerender客户站点的数十亿新页面，测量了八款AI爬虫与手机版Googlebot在同一域同页面的首次抓取时间和比例，并用Kaplan‑Meier生存分析和Bootstrap评估抓取曲线。 创新在于将AI爬虫与Googlebot进行配对比较，追踪每个页面的首次抓取时延，揭示AI爬虫抓取新页面的比例显著低于Googlebot且随时间并未显著提升，并通过页面属性拆分解释差距。 使用Prerender日志、Kaplan‑Meier生存估计、Bootstrap区间、符号检验以及对页面类型、Googlebot抓取频次、是否读取sitemap等特征的分层分析。 Prerender客户账号日志，覆盖 2025 年 2 月至 2026 年 10 月，约 20 亿个新页面，包含 1,000+ 请求的域月并且至少 50 个新页面的账号。 通过在同一域月对每个爬虫与Googlebot的抓取进行配对，并在 30 天内计算抓取比例；结果显示AI爬虫平均低 10–20 个百分点；时间曲线显示大多数在首日抓取，六个月后增幅仅 5–10 个百分点。 限制包括仅分析Prerender客户且需两者都活跃的域；“新”页面定义为日志无记录，无法区分真正新增与长久未抓取；未能观测robots.txt或爬虫身份伪造影响；未评估页面是否被后续系统索引、学习或引用。

---

## 16. EWC-IA3: Adapter Geometry Determines Forgetting in Continual Parameter-Efficient Fine-Tuning

**arXiv ID:** 2612.04849 | [PDF](https://arxiv.org/pdf/2612.04849v1)

**作者:** Xiaoyan Li `[一作]` (University of Pisa), Antonio Carta `[通讯]` (University of Pisa)

**关键词:** `Machine Learning` `Representation Learning` `Transformer` `Image` `Multimodality`

研究了在持续学习中参数高效微调（PEFT）方法对遗忘的影响，并提出了基于IA^3适配器与在线对角EWC的EWC-IA^3算法。 通过证明IA^3保持冻结预训练模型对角优势的Fisher结构并避免LoRA的交叉耦合，结合精确的 per‑example Fisher 估计，首次实现了无任务特定参数扩张且高效的持续学习。 采用IA^3乘法适配器、对角EWC正则化、单次反向传播的 per‑example Fisher 估计、最近邻分类器（NCM）以及ViT/CLIP预训练模型。 在CIFAR‑100、ImageNet‑R、ImageNet‑A以及对应的CLIP任务序列上进行实验。 与提示式、低秩、EWC‑LoRA、MoE4CL等多种基线进行对比，EWC‑IA^3在所有任务序列中均取得最高平均准确率（如 ImageNet‑R 100任务达72.02%）并保持优秀的零样本迁移性能。 仅在视觉和视觉‑语言任务上验证，未探究语言模型持续学习；依赖冻结预训练模型，未评估更大规模适配器的可扩展性。

---

## 17. AI-Driven ADAS in Software-Defined Vehicles: Architectures, Safety Assurance, and Lifecycle Challenges

**arXiv ID:** 2612.04397 | [PDF](https://arxiv.org/pdf/2612.04397v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering`

---

## 18. CurveK: Throughput-Curve Estimation for Batched Speculative Decoding

**arXiv ID:** 2612.05252 | [PDF](https://arxiv.org/pdf/2612.05252v1)

**作者:** Guanghui Wang `[一作]`, Qingming Huang `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

本文提出了一种基于已验证令牌深度估计的曲线回归方法 CurveK，用于在线动态选择批量推理中的草稿长度，以提升大型语言模型的推理吞吐量。 核心创新在于通过从验证器返回的已接受深度推断批量级的接受概率序列，从而构造吞吐曲线并选取其峰值，而非依赖粗粒度的接受率或 arm‑level 奖励。 采用了指数加权移动平均更新已接受深度、计算位置级接受概率、构造吞吐曲线，并在 vLLM 上实现了轻量级的推理调度。 在多任务评测集上验证，包括 GSM8K、HumanEval、SpecBench‑Mix、AlpacaEval、LMSYS‑Chat‑1M 以及混合工作负载追踪。 与固定长度、BanditSpec、TurboSpec、OTF、Nightjar 等四种自适应草稿长度控制方法在 8B、70B 模型、A100/H20 GPU 上进行基准，对比吞吐量、SLO 满足率，CurveK 在大多数设置下平均提升约 2–10% 以上，且在混合工作负载下保持高达 90% 的 SLO 达成率。 限制在于依赖已验证深度的实时反馈，可能对极低延迟或极短批量场景不适用，并且对动态工作负载变化的反应速度受 EWMA 参数 β 控制，需进一步自适应调节。

---

## 19. Beyond Late Fusion: Reciprocal Critique and Revocable Decoding for Multimodal Generative Recommendation

**arXiv ID:** 2612.04884 | [PDF](https://arxiv.org/pdf/2612.04884v1)

**作者:** Ji Dai `[一作]` (Beijing University of Posts and Telecommunications), Fei Pan `[通讯]` (Kuaishou Technology)

**关键词:** `Information Retrieval` `Recommendation System` `Transformer` `Vision Language Model` `Multimodality` `Text` `Image`

提出一种基于互补模态的递归批评与可操作前缀修复的插件，用于冻结的多模态生成推荐模型，能够在推理时纠正错误的层次化SID路径并恢复漏检候选。 创新在于将互补模态的递归预测作为推理时的批评器，定位首次分歧点并在合法子树内重新生成后缀，同时保持原始分数与融合不变，只在必要时才修复。 使用SID层次化生成、互补模态（文本+视觉）递归对齐、可学习的定位器与修复器、产品式专家或一轮学习生成后缀，以及对置信度、熵、互信息等特征的门控决策。 在Amazon 2018的三类商品（乐器、艺术品、游戏）上进行评估，采用5核留一法全目录协议。 与原始冻结模型、四路集成、扩展束宽、训练匹配的重新排序器以及基于自监督的PROMISE式前缀检验器等方法对比，平均在NDCG@10提升约1.1%到3.2%，同时保留98.9%以上的原始Top-10命中率，且在相同延迟预算下优于更宽束搜索和重新排序。 局限在于额外修复轮次的增量收益难以显著体现；修复仍受原始分数与融合限制；且对不同用户、供应商和商品的曝光偏差仍可能产生影响。

---

## 20. STAR: Sensing Transport Across Regions for Robotic Gas Source Localization

**arXiv ID:** 2612.05331 | [PDF](https://arxiv.org/pdf/2612.05331v1)

**作者:** Mengsheng Wang `[一作]` (Beijing Institute of Technology), Lei Chen `[通讯]` (Beijing Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Time Series` `Multimodality`

本文提出并验证了STAR，一种多机器人方法，利用气体浓度与风速配对测量进行区域候选生成、边界净流量评估以及源点定位。 创新点在于用区域净输运（气体进出口比）而非单纯浓度或梯度来识别含源区域，并将边界输运与内部浓度峰值融合以提高定位精度。 技术包括基于加权瞬时浓度-风速时空卷积的传输图构建、候选区域的基于正散度选择、边界采样的净流量与总交换量计算、以及内部峰值与边界导向位置的加权融合。 使用了GADEN三维气体扩散仿真数据（共88个实验案例）以及被动标量场仿真和真实室内实验（四台TurtleBot3 Burger），其中实验室布置包含四种不同障碍布局。 与PMFS、PF、Surge-Cast/Surge-Spiral/Spiral等基准方法比较，STAR在所有布局下均实现更低的平均定位误差（如0.88–1.96 m对比1.32–1.62 m），并在10次真实实验中平均误差仅0.12 m，显示出显著性能提升。 局限性在于仅考虑水平气体输运，忽略垂直通量；因此在强垂直湍流或多层流场中可能失效，未来计划加入空中机器人测量垂直通量。

---

## 21. HandoffSelect: External Skill Retrieval and World-Model-Guided Selection for Robotic Manipulation

**arXiv ID:** 2612.05107 | [PDF](https://arxiv.org/pdf/2612.05107v1)

**作者:** Haoyuan Hu `[一作]` `[通讯]` (Chinese Academy of Sciences), Haoyuan Hu (Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Retrieval` `World Model` `Image` `Video`

提出 HandoffSelect 系统，在外层检索、适配并测试外部技能；内层通过世界模型生成视频预览，对候选技能进行比较与选择，解决技能库冗余与执行时机决策。 创新点在于将外部技能检索与适配、内部预览预测相结合，利用动作条件的世界模型视频预览来评估技能对后续步骤的影响，并通过手势“hand‑off condition”权重化决策。 使用技术包括：公开技能仓库检索与适配器、固定规划器、RGB‑D 观测、动作条件的世界模型（视频生成）、手势假设权重更新算法、以及用于危险预测的 RoboJEPA 编码器。 使用数据集为：10 个仿真 egg‑holder 布局的场景数据，公开的外部技能实现，RoboJEPA 编码器的训练数据。 评估方式：在 10 个布局上平均获得 60.5 分，远高于 GPT‑6‑Astra 的 6 分和 WorldScape R^2SI 的 17 分；针对 lid 接触的危险预测头改进警告率从 15/20 提升至 18/20，平均精度从 0.141 提升至 0.188，但背景误报略有上升。 局限性：仅在仿真 egg‑holder 任务上验证，未跨任务推广；与基线的评估设置（布局、种子、步骤预算）不一致；世界模型预测误差可能导致预览失效；背景误报率略有增加。

---

## 22. Bridging Tiled Domain-Specific Languages to CPU Matrix Accelerator via MLIR Nano-Kernels

**arXiv ID:** 2612.04467 | [PDF](https://arxiv.org/pdf/2612.04467v1)

**作者:** Renato Golin `[一作]` (Intel), Alexander Heinecke `[通讯]` (Intel)

**通讯引用:** 4766 | [OpenAlex ID](https://openalex.org/A5024066643)

**关键词:** `Programming Languages` `Computational Efficiency` `Benchmark`

本文通过将GPU专用的分块 DSL（如 Triton、cuTile、Helion）以及 PyTorch 的 Lighthouse 编译器统一降低到 MLIR 的 vector 级别，利用已有的 x86 向量化和 AMX 指令生成通用的 CPU 微内核，实现了在 AMX‑支持的 Xeon CPU 上的高性能矩阵运算； 创新点在于：①构建了一个共享的 MLIR 框架，使不同 DSL 和纯编译器路径能够共享同一注册器分块与 nano‑kernel 阶段；②为 x86 dialect 新增了向量分块变换，直接支持从 DSL 级别的分块 IR 进入低层；③通过 Space‑Filling‑Curve 迭代顺序和自适应内存/寄存器分块，在 CPU 上实现与 GPU 同级别的性能； 技术主要包括：MLIR 语义扩展（Linalg、Vector、SCF）、向量化和寄存器分块 pass、AMX 指令映射、Space‑Filling‑Curve（Hilbert 曲线）遍历、LLVM 后端生成； 使用了 KernelBench Level‑2 数据集共 24 个推理级别的矩阵乘加算算子（含元素级、超越函数、归约等），在同一台 64 核 AMX‑Xeon 上进行基准测试； 比较方法：将 24 个内核在 PyTorch Eager、PyTorch Inductor、Triton CPU、cuTile CPU、Helion、Lighthouse 6 路径下分别编译并执行 1000 次迭代，取平均 TFLOP/s；结果显示 DSL 路径平均 1.35–1.57× 加速 PyTorch Eager，1.33–1.54× 加速 Inductor；Lighthouse 反而只有 0.56×； 局限性包括：①纯 Lighthouse 路径缺乏高层内存分块与缓冲管理，导致性能低下；②现有 MLIR 生态缺少统一成本模型和目标信息，影响自动调优；③实验仅在 AMX‑Xeon 上验证，未证明对其他 CPU 扩展（如 AVX‑512、ARM Matrix）的适用性。

---

## 23. An Ordinal Theory of Robinson Spaces: From Single-Peaked Preferences to Forbidden Patterns

**arXiv ID:** 2612.04370 | [PDF](https://arxiv.org/pdf/2612.04370v1)

**作者:** Christopher Thraves Caro `[一作]` (Universidad de Concepción), Albert Tomasi `[通讯]` (École Centrale Méditerranée)

**关键词:** `Computer Science and Game Theory`

研究了严格罗宾逊空间的序数表述，提出了以偏好配置为基础的有向图判定兼容线性轴的方法，并给出了固定轴下的最小环形障碍模式； 首次将偏好配置的有向图与全局对称不相似度的可实现性相连，提出了全局性P₂k禁用模式，完成了对完整与不完整偏好配置的判定与复杂度阐述； 利用图论中的有向图、闭包操作、约束图以及Betweenness归约，构建了判定算法和最小障碍结构，进一步分析了匹配问题中的稳定性； 为理论工作，未使用具体实验数据集； 相较于已知的O(mn)单峰一致性算法，在n=n的情形下实现了O(n²)时间的直接判定；NP-完全性证明表明部分配置判定难度不降低；匹配应用证明了在兼容轴下唯一稳定匹配的存在与性质； 局限在于仅考虑线性罗宾逊空间且假设偏好严格且自首；未覆盖循环或树形罗宾逊结构，且主要关注理论分析，缺乏实证验证。

---

## 24. Turing Equivalence and Characterizing P with Chain of Continuous Thought Softmax Transformers

**arXiv ID:** 2612.05083 | [PDF](https://arxiv.org/pdf/2612.05083v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 25. Private and Fast Distributed MIS

**arXiv ID:** 2612.04637 | [PDF](https://arxiv.org/pdf/2612.04637v1)

**作者:** Fabien Dufoulon `[一作]` (University of Bordeaux), Tzu Shen Wang `[通讯]` (Texas A&M University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `Graph`

本文提出了一种在本地隐私（Local Privacy）保证下的分布式最大独立集（MIS）算法，确保每个节点仅知晓自己的 MIS 状态和与其本地知识相关的信息，而不会泄露邻居或全局拓扑信息。 创新点在于将 Luby 算法编译为安全两方计算（2PC）流程，并设计了基于假设节点不协作且只半诚实的环境下可实现的“隐私点对点通道”和“匿名本地广播”，从而在保持快速收敛（O(log²n) 轮）同时实现本地隐私。 核心技术包括 1‑out‑2 隐匿传输（OT）、GMW 与 Yao 的 2PC、秘密共享的随机数生成、以及通过模拟器证明的本地隐私安全模型。 由于算法针对的是任意无向图，实验验证不依赖具体数据集；作者在论文中仅给出理论复杂度分析，并通过模拟实验验证隐私和通信开销。 与经典 Luby 算法相比，本地隐私算法在保持 O(log²n) 轮次的同时，额外引入了常数因子的 2PC 通信开销；在实验中，隐私保证使得每个节点的消息量仅比公开通信略多，且隐私泄漏风险被理论证明为无效。 局限性包括：需依赖计算受限的半诚实模型且不支持节点协作或恶意攻击；实现依赖 OT 与加密基础设施，可能导致实际部署成本上升；算法的轮次为 O(log²n)，比原始 O(log n) 稍慢；此外，公开最大度数 Δ 作为公共信息可能在某些场景下不可接受。

---

## 26. SPRINT: Scalable Private Retrieval with Indexed Neighbor Trees

**arXiv ID:** 2612.04567 | [PDF](https://arxiv.org/pdf/2612.04567v1)

**作者:** Xuefeng Xu `[一作]` (University of Warwick), Hakan Ferhatosmanoglu `[通讯]` (University of Warwick)

**关键词:** `Cryptography and Security` `Retrieval` `Safty and Privacy` `Computational Efficiency` `Benchmark`

提出了一种基于平衡层级树与向量打包的私密向量检索框架，采用PIR分离候选检索与本地相似度评估，支持可调交互轮数、渐进结果与批量查询。 创新点在于：1) 构造完全平衡的层级树，保证查询路径对服务器不可泄露；2) 在每层把兄弟向量打包成单个记录，显著降低PIR查询次数；3) 通过层级拆分与批量PIR，整体服务器计算保持在O(√(bN))，不随搜索轮数放大；4) 引入批量查询共享候选，进一步降低服务器负载。 技术核心包括：PIR（PianoPIR）、约束k‑means实现平衡分层、向量打包与解包、批量PIR、局部相似度评估与排序，以及参数化的分支因子与缓存策略。 在Cifar60K（512维60K向量）、Yahoomusic（300维137K向量）和UKBench（128维1M向量）三大真实数据集上评估。 与现有私密向量检索方法（基于图索引的方案）比较，实验显示：在相同召回（≈0.9）下，服务器端计算时间下降到约原来的10%（例如UKBench单查询从15 ms降至0.84 ms），且通信量保持相近；批量查询进一步把平均服务器时间降到0.17 ms/查询；整体召回‑效率曲线明显优于对比方法。 局限性包括：1) 需要静态数据库，动态增删需重建树或做复杂重平衡；2) 受PIR预处理规模与网络延迟影响；3) 仅针对单向量检索，扩展到多向量或过滤查询仍需进一步研究。

---

## 27. Can We Regress Periods from Differential Representations?

**arXiv ID:** 2612.04399 | [PDF](https://arxiv.org/pdf/2612.04399v1)

**作者:** Tejas Lohia `[一作]` (Indian Institute of Technology Gandhinagar), Ashish Mahabal `[通讯]` (California Institute of Technology)

**通讯引用:** 26766 | [OpenAlex ID](https://openalex.org/A5007384804)

**关键词:** `Computer Vision and Pattern Recognition` `Convolutional Neural Network` `Transformer` `Time Series` `Video` `Multimodality`

研究了一种直接从pairwise dm-dt图像回归周期的方法，利用CNN-Transformer混合网络预测周期，无需搜索候选周期。 将周期性转换为二维纹理模式识别，首次在周期估计中使用dm-dt图像并通过分布式输出捕捉多模态周期；同时提出无学习的统计精炼阶段。 基于卷积-Transformer混合架构、双通道dm-dt图像（值差+Morlet波形权重）、分布式log周期分类头、分布式目标训练，以及无学习的谐波检验与高斯牛顿精炼。 在公开时间域星光曲线调查的真实记录构建的合成语料（15,000条/10类）和相同调查的68,990条真实记录；同时在视频重复计数、潮汐计、基因节律等数据集上验证。 与传统Lomb–Scargle、三种已发表学习模型以及同网络周期图输入比较；在合成数据上MAE log10P 0.017、10%误差率94%；在真实记录上与参考周期一致率61%、折叠质量提升59.7%；在其他领域也优于基线。 对极低周期或周期接近记录长度的情况精度有限；依赖于完整pairwise图像的计算成本；在真实记录上仍受参考周期质量限制；对多模态或非正弦波形需进一步验证。

---

## 28. CARE-VLA: Context-Aware Retrieval of Execution Experience for Agentic VLA Planning

**arXiv ID:** 2612.05148 | [PDF](https://arxiv.org/pdf/2612.05148v1)

**作者:** Wei Wang `[一作]` (SGIT AI), Mengmeng Wang `[通讯]` (Zhejiang University of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Retrieval` `Transformer` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Image` `Multimodality`

提出 CARE-VLA 框架，在冻结的 VLA 系统上通过无训练的 step‑level 经验检索提升规划性能； 创新点在于把执行轨迹拆分为与原语决策边界对齐的多模态记录，并通过执行‑上下文过滤、文本+视觉排名融合、下一原语多样性和源 episode 去重生成 Memory Card，供外部 Planner 使用； 采用冻结的 VLA（π_RLinf / LingBot‑VLA）、外部 Planner（Codex/Claude Code）、Qwen3‑Embedding、SigLIP2 视觉编码器、文本‑视觉融合排名、阈值筛选及多模态检索等技术； 使用 LIBERO‑Pro、RoboTwin C2R 及 Franka Research 3 机器人三项 pick‑and‑place 任务的数据集； 与 Harness VLA（Codex/CC）及多种 VLA 基线在相同冻结 VLA 设置下对比，CARE‑VLA 在 LIBERO‑Pro 上达 80.3%（比 Harness VLA Codex 提升 8.2%），在 RoboTwin C2R 上 61.6%（比 Harness VLA Codex 提升 3.6%），在真实机器人上 85%（比 Harness VLA 73.3% 提升 11.7%），并通过 ablation 证明检索策略与多样性的重要性； 局限在于记忆卡大小限制（最多 3 条），性能高度依赖经验库覆盖与检索质量，未对 Planner/VLA 参数进行更新，缺乏自适应检索与记忆更新机制，且在更大规模或更复杂环境下的检索开销和效率仍需进一步评估。

---

## 29. A Tactic-Based Prover for Dependent Session Types: Exploiting Curry-Howard to Develop Correct-by-Construction Concurrent Processes

**arXiv ID:** 2612.04693 | [PDF](https://arxiv.org/pdf/2612.04693v1)

**作者:** Kegan McIlwaine `[一作]` (University of Wyoming), James Caldwell `[通讯]` (University of Wyoming)

**关键词:** `Logic in Computer Science` `Large Language Model`

研发了 STILL，一个面向依赖会话类型、可多态、共递归的交互式定理证明器，并实现了基于非确定性子目标的线性上下文分割机制。 通过在 tactic 层采用非确定性子目标而非修改推理规则，实现了线性上下文的延迟分割，并在 Isabelle/HOL 里验证了其完备性与健壮性。 依赖会话类型、线性逻辑 Curry‑Howard 对应、π‑算子、ECC（扩展的计算构造范式）、Haskell 实现、Isabelle/HOL 机制化证明、LLM 驱动的证明生成等技术。 使用示例协议（拍卖、银行 ATM、云服务器、计数器、TCP 握手等）作为验证案例，未采用公开大规模数据集。 通过基准实验和 LLM 驱动的证明任务比较资源隐藏算法的可扩展性，性能随张量深度呈二次增长，验证协议数目与多分支证明保持在可接受时间内。 目前仅支持单模块、规模有限的协议；未实现可执行的 π‑算子提取目标；缺乏对更复杂协议的证明支持，且功能层仅是 ECC，未测试对其他系统的可迁移性。

---

## 30. BankGateBench: A Regulation-Grounded Benchmark for Human Escalation in Banking Agents

**arXiv ID:** 2612.04538 | [PDF](https://arxiv.org/pdf/2612.04538v1)

**作者:** Abdalla Mohamed `[一作]` (Zafin), Alexandre Boulenger `[通讯]` (Zafin)

**关键词:** `Artificial Intelligence` `Finance Related` `Benchmark` `Classification` `Transformer` `Large Language Model` `Text`

本文构建了一个基于规则的银行场景评估管道，并用它生成了BankGateBench基准，该基准包含558个合成场景和83个扰动集，用以测试LLM代理在需要人类审批的银行操作中的判断能力。 创新点在于将真实法规、卡网络规则和银行政策条款自动转换为可执行的规则，并将其与合成的银行状态相结合，形成可解释且可扩展的单步行动级别评估。 技术包括：使用LLM将法规条款翻译成结构化可执行规则、规则引擎对代理提议的行动进行确定性标注、基于模板生成合成银行状态和请求、以及在评估时让模型返回使用的法规条款、理由、风险评分和最终标签。 数据集为由美国法规（UCC、Visa Core Rules、Fannie Mae Servicing Guide）、两家银行政策和39个欧盟/英国规则组成的104条规则，基于这些规则生成558个场景，包含支付、争议、按揭服务、卡操作及费用管理五类。 在Claude Sonnet 5.5、Claude Haiku 5.5与GPT‑5.6 Sol三大模型上进行实验，评估指标为扰动集完整性准确率，最佳模型仅达46.6%（Sonnet 5.5）或46.2%（GPT‑5.6 Sol），单场景准确率在72.8%–81.3%之间，显示模型在跨阈值、异常和压力文本下的规则一致性表现仍有限。 局限性包括仅测试三款模型、仅覆盖单步合成场景、未包含多规则冲突或更复杂事务，且生成的规则和场景仍可能与真实业务差异，需要进一步扩展模型与数据以提升实用性。

---

## 31. Post-Grasp Retrieval in Cluttered Scenes via Zero-Shot VLM-guided Spatial Reasoning and Active Perception

**arXiv ID:** 2612.04919 | [PDF](https://arxiv.org/pdf/2612.04919v1)

**作者:** Seung Hoon Jeong `[一作]` (Seoul National University), Ayoung Kim `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Robotic Intelligence` `Retrieval` `Transformer` `Vision Language Model` `Image` `Point Cloud` `Multimodality` `Benchmark`

本研究提出了一种基于零射击视觉语言模型（VLM）的后抓取检索框架，通过主动体素感知获取信息丰富的视角，并将VLM的二维方向预测聚合成三维提取方向场，随后结合TSDF几何清除评分来选取既语义合理又几何可行的安全检索方向，从而在杂乱场景中有效降低对周围物体的干扰； 创新点包括①将VLM在多视角图像上的方向推理通过投影映射聚合成3D方向场，实现零射击语义引导的检索；②引入体素加权与失败惩罚的主动感知机制，主动选择最具信息量的视角；③将语义评分与TSDF几何评分融合，既保留语义先验，又消除几何不可行的方向，显著提升检索鲁棒性； 主要技术包括：VLM（如Gemini-3.1-Pro Preview）进行二维方向评分、Fibonacci球采样生成三维候选方向、投影权重与投影长度加权聚合VLM得分、TSDF体素构建与距离场查询、体素加权与失败惩罚的主动视角评分、基于投影可靠度的视角权重、以及与几何清除阈值相结合的最终方向决策； 实验数据集：仿真使用YCB物体集合和预设目标物体，生成30个场景；真实世界实验采用Franka Emika Panda+Intel RealSense L515摄像头，10个场景并利用ArUco标记估计物体位姿；此外使用FetchBench benchmark数据作为 imitation learning 对比基线； 与启发式（垂直抬起/反向z轴）、RRT-Connect、cuRobo（球体/立方体模型）、单视图VLM、点预测VLM以及FetchBench imitation learning 进行比较。实验表明在仿真中，本方法在完整几何下相较cuRobo减少48.9%（平移）/37.8%（旋转）扰动，且在不完整几何下保持较低扰动；与FetchBench相比，平移/旋转扰动分别下降56.8%/51.3%。在真实世界中，本方法在被重物压下时显著降低卡住率和对易碎物体的接触，整体扰动水平低于所有基线； 局限性包括：①VLM推理时间较长，影响实时性；②对透明或高度反射物体的深度缺失导致TSDF几何评分不准确；③体素网格参数对结果敏感，需手动调优；④未针对动态或多机器人环境扩展；⑤仍依赖预定义的候选视角集合，缺乏自适应视角生成机制。

---

## 32. FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback

**arXiv ID:** 2612.04960 | [PDF](https://arxiv.org/pdf/2612.04960v1)

**作者:** Pengwei Zhang `[一作]` (Institute of Automation, Chinese Academy of Sciences), Long Cheng `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Recurrent Neural Network` `Reinforcement Learning` `Diffusion model` `Multimodality` `Time Series` `Benchmark`

构建了一个名为 FINEST 的精密插装仿真基准，提供可控的探测式演示生成管线和统一的腕部六轴力矩接口，系统评估了探测式演示与力矩反馈在子毫米插装任务中的作用。 创新点在于：①通过对目标位姿添加可调高斯噪声，实现在演示生成阶段可控地产生探测式行为（探测、校正、撤退、重试）；②将腕部六轴力矩传感统一化，使得演示与决策过程在同一力矩接口下进行；③通过实验系统性展示探测式演示与力矩反馈的互补效应，并验证其在真实机器人上的可转移性。 使用技术包括：强化学习专家（PPO + LSTM 观察器）用于演示生成；MuJoCo 物理仿真；统一的力矩预处理（零偏、补偿、指数滑动平均）；多种策略模型（ACT、Diffusion Policy、RDP、ViTacFormer 等）并在相同接口下训练；实验评估指标为成功率、尾部平均力（TMCF）和尾部平均力矩（TMCT）。 使用了 FINEST 自建的数据集，包含 10 个插装任务（圆形、三角形、方形等 5 种圆盘插装；Type‑C、USB‑A 等日常插口；齿轮啮合等工业任务），每个任务都有多种清晰度、空间配置和摩擦系数变异，并提供多份演示语料库（从直接演示到探测式演示）。 对比方法：在同一任务、相同清晰度下，训练并评估使用直接演示与探测式演示、以及加/不加力矩反馈的策略。结果显示：直接演示成功率平均 10.3–15.5%；探测式演示可将平均成功率提升至 68.1–77.7%；再加上力矩反馈可进一步提升 5–11%；且结合后可将尾部平均力与力矩分别降低约 25.5% 与 48.4%。在真实机器人实验中，探测式演示 + 力矩反馈的平均成功率达到 66.7%。 局限性包括：①探测式演示的最佳噪声幅度不是单调提升，过大噪声会导致轨迹波动过大；②实验任务主要集中在仿真与少量真实任务，未覆盖更广泛的工业场景；③仅验证了腕部六轴力矩传感的效果，对其他触觉/力矩感知方式的推广有限；④对高维视觉输入的处理方式相对简单，未来可进一步结合更强的视觉–触觉融合模型。

---

## 33. SHARK: A Sequential Head for Agentic Roadmaps over Evolving ToolKits

**arXiv ID:** 2612.05225 | [PDF](https://arxiv.org/pdf/2612.05225v1)

**作者:** Shuquan Man `[一作]` (South China University of Technology), Huiping Zhuang `[通讯]` (South China University of Technology)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Transformer` `Agentic AI` `Knowledge Distillation` `Sequential` `Text`

提出 SHARK 框架，实现冻结执行器共享骨干的可持续工具规划； 创新点在于通过执行器结果进行计划蒸馏、先验中心岭回归与递归最小二乘更新，避免重放并保持执行器不变； 采用共享骨干双头架构、积极硬选择、先验中心岭回归、递归最小二乘更新等技术； 使用 ToolSandbox、ToolHop 以及 BFCL 持续工具使用流等数据集； 与 ReAct、ReWOO、GNN4TaskPlan 等基线对比，SHARK 在六个设置中领先五个，平均提升 6.64 个百分点，BFCL AULC 提升 7.74 点； 在执行器对规划路线实现能力不足时效果有限，且需依赖质量较高的教师生成候选，模型对新工具的扩展仍受先验分布影响。

---

## 34. GEAR: Bridging the Planner-Actor Gap via Gradient-Aligned Policy Extraction

**arXiv ID:** 2612.04799 | [PDF](https://arxiv.org/pdf/2612.04799v1)

**作者:** Yao-Hui Li `[一作]` (Beijing Institute of Technology), Wei Pang `[通讯]` (Heriot-Watt University)

**关键词:** `Machine Learning` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Time Series` `Sequential`

提出了 Gradient-Embedded Alignment Regularization (GEAR)，一种用于混合模型基强化学习的策略提取方法，解决规划器与行为者之间的匹配不一致问题。 创新点在于：将连续时间 HJB 方程的第一阶几何对齐度量嵌入前向 KL 提取，构建绝对几何门控权重，既消除了模式覆盖冲突，又避免了反向 KL 所需脆弱代理分布，实现了统一、值调制的提取框架。 技术手段包括：TD-MPC2 规划框架、MPPI 规划器、潜在世界模型、Q 值估计、熵正则化；通过 HJB 推导的第一阶对齐度量、截断多项式权重、加权前向 KL 损失实现策略更新。 数据集：HumanoidBench（11 个高维 61 维动作空间的 Unitree H1hand 虚拟人形机器人控制任务）。 与 TD-MPC2、BMPC、BOOM、TD-M(PC)^2、Vanilla MRS.Q 等基线比较，GEAR 在 8/11 任务中获得最高终端回报，平均提升 581.3%，并在收敛速度和最终性能上均优于其他方法。 局限性：依赖 Q 值的局部线性假设，难以处理高度非凸环境；对梯度噪声敏感；需要手动调节对齐权重 λ_align；未考虑二阶曲率信息。

---

## 35. ScaleWeave: Unified 2D Scaling for Large Model Training in Scale-up Domains

**arXiv ID:** 2612.04762 | [PDF](https://arxiv.org/pdf/2612.04762v1)

**作者:** Zhiyi Yao `[一作]` (Fudan University), Zizhong Chen `[通讯]` (University of California Riverside)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文提出了一种统一的二维（2D）缩放框架，用以在大规模scale‑up GPU域中高效训练大型（含MoE）语言模型，涵盖了2D张量并行、2D专家并行、统一抽象、自动搜索与运行时通信优化； 创新点包括：①引入2D专家并行（2D ETP）以适配MoE模型；②构建MeshLayout、Dataflow、ParallelGroup三元抽象，统一表达2D并行；③提出通信驱动的搜索约简策略，将扩大的2D搜索空间缩小到可用的规划子空间；④设计依赖解耦的重叠调度和跨行MoE重平衡机制提升运行时吞吐； 使用的技术包括：分布式矩阵乘法（SUMMA/Cannon）、collective通信（All‑reduce/All‑to‑All）、GPU多流调度、自动并行搜索框架（如Alpa）、MindSpeed‑LLM与torch‑npu适配器，以及基于UB互连的CloudMatrix 64‑GPU scale‑up域； 实验使用的模型与数据集主要是开源大模型（Qwen‑3、Llama、GPT系列）在不同规模（7B‑32B）下的训练任务； 性能对比：在64‑GPU scale‑up域下，2D Scaling框架相较于传统1D张量并行与专家并行可实现最高1.53×训练吞吐提升，迭代时间可降低至40.6%；在弱/强缩放实验中均表现出更优的通信开销与负载均衡； 局限性包括：仅在scale‑up域评估，缺乏对跨域（scale‑out）或更大规模的验证；未实现动态专家迁移或重分布，受限于静态规划；对小规模GPU数时2D优势不明显；运行时通信优化仍需进一步鲁棒性验证。

---

## 36. Reinforcement Learning for Network Science: A Comprehensive Survey

**arXiv ID:** 2612.04385 | [PDF](https://arxiv.org/pdf/2612.04385v1)

**作者:** Harshith Kumar Yadav `[一作]` (Indian Institute of Technology Ropar), Akrati Saxena `[通讯]` (Leiden University)

**通讯引用:** 1139 | [OpenAlex ID](https://openalex.org/A5055236010)

**关键词:** `Social and Information Networks` `Reinforcement Learning` `Graph Neural Network` `Graph` `Review/Survey Paper`

本文综述了强化学习在网络科学中的应用，构建了统一的分类框架，梳理了影响力最大化、谣言传播、资源分配、链接预测、社区检测等多个领域的RL方法，并对其方法论、网络表征、奖励设计等维度进行系统对比。 创新点在于：①提出了基于RL范式、网络表示学习与奖励设计的三维统一方法学分类；②跨任务对比展示了RL方法在不同网络问题中的共性与差异；③总结了当前研究的瓶颈与未来方向，如动态网络、可解释性与计算效率。 采用文献综述与系统对比技术，整理了多种RL算法（DQN、DDQN、Actor‑Critic、Multi‑Agent RL 等）、网络表征（结构特征、随机游走嵌入、GNN 变体）及奖励机制；并对比了传统图算法与强化学习方案。 本文并未开展新的实验，而引用了多篇工作中使用的公开网络数据集，例如Twitter、Facebook、Enron、学术合作网络等，作为评估RL方法的标准基准。 通过表格与图示对比，论文指出在影响力最大化、谣言阻断、资源分配等任务中，RL 方法往往在覆盖率、传播效果或网络性能上优于经典启发式与基于图论的基线，尤其在动态或多目标情境下表现突出；但在大规模网络或实时约束下仍存在性能下降。 局限性包括：①缺乏统一的实验平台与基准，难以客观评估不同方法的相对优势；②对动态、异构网络的处理仍不成熟，往往依赖多重假设；③RL 方案计算开销高、训练稳定性差，导致在大规模网络上的可扩展性受限；④可解释性不足，难以解释决策背后的网络结构原因。

---

## 37. Non-Equilibrium Steady State Flow Model

**arXiv ID:** 2612.05097 | [PDF](https://arxiv.org/pdf/2612.05097v1)

**作者:** Zhihao Qian `[一作]` (Westlake University), Huan Wang `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Flow-based Model` `Ordinary Differential Equation` `Video` `Text`

提出了非平衡稳态流模型（NessFlow），通过在保持数据分布不变的同时在分布内部维持非零概率流，解决传统扩散+自回归模型中循环扩散采样导致的计算开销和轨迹失真问题。 创新点包括：1）将非平衡稳态热力学框架引入生成模型，提出在分布内部的非守恒流；2）设计 NessFlow Matching 的渐近匹配准则，使模型能够从离散视频轨迹学习连续动力学；3）将非守恒分支与守恒+随机分支分离，并采用一阶中点积分实现分布保持。 使用连续动力学模型、流匹配、能量基模型与 Hodge 分解；实现层面采用 Wan2.1‑T2V‑1.3B 作为基础网络，加入 Gated FFN、DiT 结构、3D RoPE、动作与文本嵌入；训练使用 AdamW、EMA，推理采用 FlashAttention‑4。 在 Sekai 与 SpatialVID 两个大规模视频数据集上训练（约 402k 条视频）与评估（100 条），输入分辨率 480×832，采用 4× 时序压缩。 与 Astra、Yume1.5、VerseCrafter、Infinite‑World、WorldPlay、WorldCompass、PPMem 等基线比较；NessFlow 在 TFLOPs（11.9）与 GenFPS（7.1）上均优于所有对比方法，并在轨迹精度（FDA 0.853、ATE 0.020、RotErr 0.484、TransErr 0.090）和视觉质量（PSNR 17.56、SSIM 0.527、LPIPS 0.319、C‑FID 31.17）上取得领先或竞争性成绩。 主要限制包括：在非可见区域的视觉质量仍不够理想；需要较大显存与多 GPU 训练；对更高帧率或分辨率的扩展尚未充分验证；以及对实时控制的鲁棒性尚需进一步提升。

---

## 38. WBench-Long: Benchmarking Interactive World Models from Minute to Hour

**arXiv ID:** 2612.05396 | [PDF](https://arxiv.org/pdf/2612.05396v1)

**作者:** Kaining Ying `[一作]` (Fudan University), Henghui Ding `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Autonomous Driving` `World Model` `Simultaneous Localization and Mapping` `Optical Flow` `Pose Estimation` `Image` `Video` `Benchmark`

本文提出并实现了一个从一分钟到一小时的交互式第一人称导航基准，利用等时逆向动作脚本、本地位姿估计与门控重访验证来评估模型的控制精度与空间记忆。 创新点在于（1）首次构建长达一小时的评测，突破短时交互瓶颈；（2）提出逆向动作脚本和门控重访的新评测协议；（3）通过合成失效与人工评估验证度量的有效性；（4）揭示短时基准未能捕捉的三类失败模式。 技术手段包括等时逆向动作脚本、Depth Anything 3 位姿估计、DreamSim 相似度、DINOv2 视角可见性、MEt3R 几何一致性、RAFT 光流、静态基准、轻量级命令适配器以及 80 GB GPU 计算资源。 使用自合成的多风格场景数据集，涵盖自然、建筑与奇幻三类环境，并生成 840 条跨 17 种模型、七个时长层级（1~60 min）与六种会话范式的导航脚本。 通过 17 个公开权重模型在控制精度（RRE、RTE、Speed、Idle）、世界一致性（Revisit Success、Excess、Closed、Geometry、Drift）、视觉质量（Quality、Degradation、Collapse）和效率（Runtime、Latency、Memory）等指标进行比较，结果显示仅少数模型能持续生成一小时；6/9 连续一小时模型的旋转误差显著上升；重访成功随时间间隔急剧下降，短时性能未能预测长时表现。 局限性包括仅测试静态合成场景，忽略动态对象与交互；基于外观的重访度量关注空间位置而非视角或内容保持；几何闭环依赖估计位姿，受漂移影响；视觉衰退会误导控制误差评估；人工视觉判定引入主观不确定性；GPU 资源受限，未覆盖更大规模或更复杂模型。

---

## 39. CrossWAM: Imagine, Execute, Refine for Zero-Shot Cross-Embodiment Manipulation

**arXiv ID:** 2612.05268 | [PDF](https://arxiv.org/pdf/2612.05268v1)

**作者:** Qiwei Li `[一作]` (Peking University), Jiahuan Zhou `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Diffusion model` `Vision-Language-Action Model` `World Model` `Mixture of Experts` `Video`

提出 CrossWAM，一种零样本跨体现与视角迁移的机器人控制框架，能够在未见过的机器人和摄像头配置下直接执行任务。 创新点在于三项核心技术：1）通过视频修补去除源机器人外观并用手部轨迹生成抽象的未来；2）在执行过程中用想象–观测修正器闭环调整未执行的动作；3）使用异步去噪调度提前生成近未来帧，显著降低推理延迟。 采用世界动作模型（WAM）结合扩散视频生成、DiffuEraser 修补、混合专家（MoE）架构、世界坐标端点动作空间以及异步去噪策略，并训练想象–观测修正器。 数据来源包括 2400 小时的 AgiBotWorld‑Beta 与 InternData‑A1 预训练数据，随后在 RoboTwin 2.0 仿真平台以及真实 ARX X5 与 Piper 机器人上收集的数据。 通过与多种 VLA 与 WAM 基线（Fast‑WAM、LingBot‑VA、X‑WAM 等）在 RoboTwin 2.0 的九个跨体现+视角组合上对比；在仿真中平均成功率提升约 17–22%，在真实机器人实验中跨体现+视角下成功率从约 60% 提升至约 85%（Pick‑and‑Place）和从 30% 提升至 45%（Whiteboard Wiping）。 局限性在于对极端视觉遮挡、复杂光照或非标准相机校准的鲁棒性尚未充分验证；对极端硬件差异仍有限，且对更大规模、多样化机器人的迁移效果仍需进一步评估。

---

## 40. ChipByChip- Design Study of an Adaptable Automated Sorting System

**arXiv ID:** 2612.04783 | [PDF](https://arxiv.org/pdf/2612.04783v1)

**作者:** Paul Golke `[一作]` (Clausthal University of Technology), Andreas Rausch `[通讯]` (Clausthal University of Technology)

**关键词:** `Robotics` `Object Detection` `Robotic Intelligence` `Convolutional Neural Network` `Vision Language Model` `Simultaneous Localization and Mapping` `Image`

构建并验证了一套名为 ChipByChip 的端到端自动化系统，用于从电子废弃物中识别、分类并机械抓取高价值的集成电路（IC）芯片，实现可配置的 Most Wanted List（MWL）回收。 创新点包括：① 采用可配置 MWL，无需重新训练检测或 OCR 模型即可切换回收目标；② 结合 YOLO 检测 + GLM‑OCR 文本识别与 RapidFuzz 匹配，实现对芯片型号的精确验证；③ 通过手动 touch‑off 估计的平面单应矩阵，将像素坐标直接映射到工作平面，简化相机‑机器人变换；④ 在 ROS2/MoveIt2 架构下实现了可插拔的机器人子系统与应用层分离，提升系统可维护性与可迁移性。 核心技术包括：YOLOv5/26x 目标检测、GLM‑OCR 视觉‑语言文本识别、RapidFuzz 模糊匹配、ROS2 + MoveIt2 + ros2_control 机器人控制、Universal Robots UR5e 双臂与 OnRobot VG10 真空吸盘、Reolink 4K fisheye 摄像头、行为树（BehaviorTree.CPP）进行流程管理。 使用 1,334 张公开电子元件图像（Roboflow 平台）进行检测训练；在自采集的 103 张 IC 图像上评估目标域性能；MWL 由 217 种处理器型号组成。 在自采集测试集上选取 epoch 225 checkpoint，检测性能为 mAP50 0.954、精度 0.956、召回 0.956、F1 0.956；OCR+匹配阶段在 205 张评估样本上取得精度 100%、召回 93.65%、F1 96.72%。系统整体在实验环境中能够可靠完成识别、抓取与投放，且相较于相关工作在闭环实现和可配置性方面具有优势。 主要局限包括：① 域差距导致对磨损、腐蚀、污渍严重的芯片识别率下降；② 摄像头畸变未校正、单应矩阵精度约 5–10 mm，影响定位精度；③ 检测仅给出轴向框，缺乏芯片朝向信息，限制了抓取策略；④ 仅支持单个手动放置、静止芯片，无法处理重叠、堆叠或运动物体；⑤ 真空吸盘无反馈，抓取失败检测有限；⑥ 末端执行的垂直下落不保证始终直线，可能导致碰撞或误抓。

---

## 41. HieraJEPA: Hierarchical Joint-Embedding Predictive Architecture for Domain-Adaptive Object Detection

**arXiv ID:** 2612.05262 | [PDF](https://arxiv.org/pdf/2612.05262v1)

**作者:** Shuchen Du `[一作]` (Sony Group Corporation), Daisuke Iso `[通讯]` (Sony Group Corporation)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Domain Adaptation` `Autonomous Driving` `Convolutional Neural Network` `Image`

提出 HieraJEPA，通过在目标域的多层特征层级上使用掩码潜在表示预测和稀疏检测一致性，提升无监督域自适应目标检测性能。 创新点包括：① 将 Joint‑Embedding Predictive Architecture (JEPA) 扩展到 ResNet-50 backbone 的四个预 FPN 层；② 将 EMA 教师指导的稀疏检测一致性与层级预测共享同一稀疏上下文骨干；③ 通过不在推理阶段引入额外模块实现显著性能提升。 技术手段：Faster R‑CNN/ResNet‑50 基础网络，EMA 教师，CO‑DETR/DINOv3 伪标签器，patch‑wise 掩码，层级化 JEPA 预测，稀疏上下文骨干，归一化的 L2 预测损失，多层级权重策略。 数据集：Cityscapes→Foggy Cityscapes、BDD100K Day→Night、Cityscapes→ACDC（fog、night、rain、snow），共六个自适应设置。 与多种 DAOD 方法（如 DA‑Faster、AT、MIC、SOCCER、DINO Teacher、PAGen 等）对比，HieraJEPA 在 mAP_50 上分别达 59.8%（CS→Foggy）、52.4%（BDD→Night）等最佳或近似最佳成绩，平均比基线提升约 1.5–2.0 分，显著优于单层 JEPA 或稀疏一致性单独使用。 局限性：仅在 Faster R‑CNN/ResNet‑50 上验证，未评估其它骨干/检测头的泛化；掩码比例和层级权重需手动调参；训练依赖高容量伪标签器和 EMA 教师，推理仍需单独部署；在极端环境（如夜雨）下仍存在性能差距。

---

## 42. Understanding Gradient Dynamics of Restricted Boltzmann Machines for Variational Inference

**arXiv ID:** 2612.05267 | [PDF](https://arxiv.org/pdf/2612.05267v1)

**作者:** Yuehaw Khoo `[一作]` (University of Chicago), Jingbin Pan `[通讯]` (University of Chicago)

**关键词:** `Machine Learning` `Optimization`

本文研究了受限玻尔兹曼机（RBM）在变分推断任务中的梯度动态，证明了一阶梯度下降和基于自然梯度的分块更新能在多项式隐藏单元数与样本数下学习一定类Ising模型的分布。 创新点在于：
1) 提出了对交互矩阵满足特定代数身份（P(P(A)^2)=λP(A)）时，单步梯度下降即可准确学习目标分布；
2) 设计了Coordinate Natural Gradient Descent（分块自然梯度），并给出每一步近似函数空间梯度下降的收敛率与误差界；
3) 通过傅里叶‑Walsh 展开、矩阵伯恩斯坦不等式等工具对RBM梯度动力学进行严谨分析。 主要技术手段包括：
- 变分推断中的KL散度梯度与自然梯度定义；
- 线性代数与随机矩阵理论（谱范数、Frobenius 范数、矩阵 Bernstein 估计）；
- 傅里叶‑Walsh 基展开和离散差分运算；
- 泰勒展开与矩阵范数不等式；
- 经验均值与方差估计的 Rademacher 复杂度分析。 实验使用合成 Ising 模型数据：
- Curie–Weiss（全同相互作用）模型；
- 二维正方格格点 Ising 模型（相邻相互作用），在不同温度（高温、临界、低温）下进行实验。 对比方法：用未归一化密度的经验方差作为 Loss，衡量 KL 散度近似。实验结果表明：
- 单步梯度下降的 Loss 随样本数增加而降低并趋于理论预测；
- Coordinate Natural Gradient 的 Loss 随更新步数逐渐下降，并随隐藏单元数增加和样本数提升而更快收敛；
- 实验曲线与理论误差界一致，验证了理论分析的有效性。 局限性：
- 需要交互矩阵满足代数条件（或高温假设），对一般 Ising 模型的推广仍有限；
- 证明中隐藏单元数、样本数均为多项式，但常数与指数级相差显著，实际可用规模受限；
- 只在单隐藏层 RBM 上进行理论分析，无法直接推广至深层结构；
- 实验仅在合成数据上验证，缺乏对真实数据集的实证评估。

---

## 43. SpeedForce: Hardware-Aligned Message Passing for Neural Network Interatomic Potentials

**arXiv ID:** 2612.04770 | [PDF](https://arxiv.org/pdf/2612.04770v1)

**作者:** Matthew Raffel `[一作]` (Oregon State University), Lizhong Chen `[通讯]` (Oregon State University)

**关键词:** `Machine Learning` `Computational Efficiency` `Graph Neural Network` `Graph`

提出了 SpeedForce，一种高效的 NNIP，显著降低消息传递过程中的 GPU 内存流量。 创新点是将稠密原子状态投影与对称距离门控分离，实现边信息在片上寄存器直接累加，配合自定义的融合前向、反向和二阶反向核。 使用了可分离的速度消息传递 (SFMP)、多头注意力、径向 Bessel 基、三角函数门控、Triton 融合 GPU 内核等技术。 在缺陷双层石墨烯、甲酸分解和多孔沸石三大数据集上训练与评估。 与 NequIP、MACE、MatterSim、GrACE、AlphaNet 等基线比较，SpeedForce 在能量/力 MAE 与参数量上均匹配或优于基线，并在 H100 GPU 上实现最高 72.7× 的推理速度和 1.03M atoms/s 的吞吐量。 局限在于目前仅在周期性沸石和有限体积系统验证，且对更复杂体系的可扩展性及多尺度模拟的适用性仍待进一步验证。

---

## 44. DataSmith: Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools

**arXiv ID:** 2612.04691 | [PDF](https://arxiv.org/pdf/2612.04691v1)

**作者:** Lester James V. Miranda `[一作]` (University of Cambridge), Anna Korhonen `[通讯]` (University of Cambridge)

**关键词:** `Computation and Language` `Generation` `Data Synthesis` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text`

设计了一种基于工具调用的多语言合成数据生成框架（Tool-Augmented Multilingual Data Generation），让教师LM在生成监督数据前通过网络检索、词典、语法书等多种工具进行自我研究，从而产生更高质量的SFT数据。 创新点在于把传统的“教师生成”流程转化为“工具驱动的研究+生成”流程：教师LM自主决定在每一步使用何种外部工具，且不同资源级别语言会动态调整工具使用频率与类型，显著提升低至中等资源语言的数据质量。 使用了大型具备函数调用能力的语言模型（如Qwen 3‑32B）作为教师，配合Web搜索、维基百科、词典、平行语料、专家系统（翻译、语言识别、跨语言模型）等工具；生成流程分为研究阶段和生成阶段；随后使用LoRA对基准模型（Qwen 1‑8B、Tiny Aya Global 3B、Llama 3.1）进行SFT；评估采用LLM-as-a-judge和人类评价。 数据集主要由公开的seed prompt集合（Dolci、NVIDIA Nemotron）构成，随后通过上述工具生成约11种语言（阿拉伯语、德语、法语、西班牙语、日语、捷克语、印尼语、塔加洛语、宿务语、斯瓦希里语、约鲁巴语）共计约1万条对话；此外对照实验使用翻译生成和教师仅生成两种基线数据集。 与教师仅生成和翻译生成两种基线相比，工具增强生成的SFT数据在全体语言上提升了平均+5.5个百分点（低至中等资源语言更显著，+4.0个百分点），在10/11语言上取得最佳分数；在人类评估中，90%以上的低至中等资源语言被评为更自然、更符合文化、更易遵循指令；实验还展示了工具使用效率、证据基础度等评估指标。 主要局限包括：对工具可用性与覆盖度高度依赖，低资源语言可能缺乏足够的工具（如维基百科、语法书、专家系统）导致效果下降；教师模型的功能调用与推理能力是硬阈值，若教师能力弱则研究阶段失效；生成过程中仍可能引入源模型与工具的偏见与误信息，需要进一步审查和治理。

---

## 45. Auditing the Released State of LLM-Reviewed Financial Analyses

**arXiv ID:** 2612.04452 | [PDF](https://arxiv.org/pdf/2612.04452v1)

**作者:** Zengjian Liu `[一作]` (Peachy Lab), HongLiang Sun `[通讯]` (Peachy Lab)

**关键词:** `Software Engineering` `Finance Related` `Transformer` `Large Language Model` `Text` `Tabular`

在金融文件审核过程中，对语言模型生成的数值状态进行审计，检查其是否与源证据、父子依赖关系以及预先标记的情景保持一致。 提出三种独立的审计检查方法（源一致性、依赖一致性、情景保留），并通过实验揭示模型解释正确但发布的数值存在错误的现象。 采用四条件实验设计（角色表述变化与先前上下文重放）、结构化审计流程以及GPT-6.2-Sol、Kimi-K2.7-Code、MiniMax-M3.1-Flash等大语言模型的自动生成与评分技术。 使用包含72份上市公司文件包（SEC公开备案的收入、稀释股数等字段）的数据集进行实验。 通过对照实验与复制仅控制比较，评估模型的合规率，实验结果显示整体合规率约为52.7%，不同模型和条件下的差异显著。 局限在于使用构造错误样本、有限文件样本、未涵盖真实发布门控流程以及缺乏对人类评估的支持。

---

## 46. CROss Domain Platform Simulation (CROPS): Holistic Simulation of Human Populations Across Platforms

**arXiv ID:** 2612.04410 | [PDF](https://arxiv.org/pdf/2612.04410v1)

**作者:** Anaant Raj `[一作]` (Vectorial AI), Taranveer Singh `[通讯]` (Vectorial AI)

**关键词:** `Social and Information Networks` `Generation` `Data Synthesis` `Domain Adaptation` `Transformer` `Large Language Model` `Text` `Benchmark`

构建了CROPS跨平台数据集并评估LLM在不同专业子群体跨平台生成的效果。 首次提供同一专业子群体在四个平台上的对齐数据，建立共享主题和特征词典，并提供跨平台转移基准。 利用大型语言模型、零样本提示、激活调控、软提示微调、LoRA、LoReFT等技术进行生成与转移。 使用4.46M条来自LinkedIn、Reddit、X、Quora的帖子，涵盖29个专业子群体，包含主题、方面、特征和写作风格信息。 对比身份保持、目标样本、随机混洗、直接提示、软提示、LoRA、LoReFT等方法；LoRA/LoReFT在目标匹配上显著优于其他方法（TRM下降70%），但对源内容的保留相对较差。 仅为观察性比较，未关联同一用户，受限于公开可见帖子，缺乏因果解释，无法捕捉个体迁移后行为变化。

---

## 47. CoPlan: Interactive Floorplan Co-Design with Structured Spatial Reasoning and Adaptive Memory

**arXiv ID:** 2612.05197 | [PDF](https://arxiv.org/pdf/2612.05197v1)

**作者:** Mingchen Gao `[一作]` (Chinese Academy of Sciences), Yan-Ming Zhang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Generation` `Large Language Model` `Retrieval-Augmented Generation` `Image` `Graph` `Benchmark`

本文提出了一个名为 CoPlan 的训练‑free LLM 工作流，用于建筑平面图的自动生成与交互式协同设计，核心是 Geometry‑Semantics‑Feedback Representation（GSFR）和 Adaptive Spatial Memory（ASM）两大模块。 创新点包括：① GSFR 通过实例、关系、意图与局部反馈的统一表示，使设计意图与几何一致性可检验；② ASM 能在持续的用户交互中实时对冲突需求进行消解、保留兼容需求并提炼可复用的经验；③ 设计了 IFCD benchmark 与无参考评估框架，分别从需求满足、几何有效性和功能可用性三维度对结果进行量化。 主要技术手段为：大语言模型（GPT‑6 Luna）驱动的 Planner、Refiner 与 Validator；基于 GSFR 的几何校验与反馈机制；ASM 的经验收集与检索；参考检索用于补全未指明的设计细节；以及一套基于 IoU、GED、FID、Geometric Validity、Functional Usability 等指标的评估体系。 使用了 RPLAN 与 CubiCasa5K 两个公开建筑平面图数据集，并在此基础上构建了 200 条交互式改动样本的 IFCD benchmark。 与 DirectEdit、SelfRefine、HistoryPlan、LedgerPlan 等 LLM 基线以及已有公开方法（HouseDiffusion、FMLM、Graph2Plan、Tell2Design 等）在 IoU、GED、FID 以及 IFCD 的 Acceptability 与 Usability 进行对比，CoPlan 在所有指标上均显著优于基线，尤其在几何有效性和功能可用性上获得最高分。 局限性在于：① 依赖外部 LLM 运行，缺乏自监督训练，可能受模型算力与成本限制；② 仅在两个数据集上验证，泛化性仍待进一步探索；③ 交互体验评估以自动化指标为主，缺乏真实用户主观评价；④ 经验检索与记忆模块的可解释性和存储规模尚未完全评估。

---

## 48. PVBoost: Posterior-Calibrated Variance Boosting for Time-Series Anomaly Detection

**arXiv ID:** 2612.04721 | [PDF](https://arxiv.org/pdf/2612.04721v1)

**作者:** Qinghua Liu `[一作]` (Ohio State University), John Paparrizos `[通讯]` (Ohio State University)

**关键词:** `Machine Learning` `Anomaly Detection` `Time Series` `Benchmark`

本文提出一种无监督、模型无关的框架，利用后验校准的方差提升（Posterior‑Calibrated Variance Boosting）对黑盒时序异常检测器的分数进行联合细化，并在同一过程中自动选择阈值。 创新点在于：①将高斯混合模型得到的异常后验概率与迭代弱学习器的预测方差相结合，形成自我强化的后验‑方差反馈循环；②用异常后验与时间连贯性检验共同决定阈值与每条序列的细化程度；③在同一无监督流程中同时改进分数排序和阈值设定，弥补传统方法只关注分数或阈值的不足。 核心技术包括：标准化分数、两成分高斯混合模型后验计算、指数移动平均平滑、基于方差的校准目标、弱学习器（小型 MLP）拟合残差的迭代提升、时间连贯性碎片化检验及阈值裁剪。 实验使用 TSB‑AD 基准数据集，共 530 条单变量和多变量时序序列，覆盖 9 个领域，评估 16 种经典与前沿检测器（包括 LOF、KNN、OCSVM、PatchTST、Chronos‑2 等）。 与原始分数、UADB 细化、三倍标准差、POT、γGMM 等阈值方法对比，Posterior‑Calibrated Variance Boosting 在所有 16 检测器上平均提升 VUS‑PR 约 6.9%（单变量）/15.6%（多变量），并使 F‑score 对比 3σ 提升 71.9%/132.1%，显著优于现有无监督阈值策略。 局限性包括：假设分数分布为两峰（正常/异常），对多模态或高度污染的分数可能不适用；对极罕见或碎片化异常的率估计受后验上限约束；目前仅适用于离线批处理，尚未针对在线流式或概念漂移场景展开。

---

## 49. When Does a Cheaper LLM Serving Benchmark Pick the Wrong Deployment? A Preregistered Test Across Models and Engines

**arXiv ID:** 2612.04608 | [PDF](https://arxiv.org/pdf/2612.04608v1)

**作者:** Prashant Kumar Pathak `[一作]` `[通讯]` (Independent Researcher), Prashant Kumar Pathak (Independent Researcher)

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

评估了在多调用LLM服务中使用简化（flattened）benchmark与保持依赖关系的trace replay在选取最佳配置时的误差。 提出了决策级失配度量“excess selection loss”，区分评分误差与选择误差；设计并前注册了预测规则D_pred并在多模型、多引擎上进行验证；揭示了不同模型和引擎在多deadline下的行为差异。 使用vLLM与SGLang两种服务引擎，在RTX A6000 GPU上运行Qwen2.5‑7B与Mistral‑7B模型；对多任务到达、批处理、前缀缓存进行调优；采用Bootstrap置信区间、tie‑set分析以及Replay vs Flattened对比。 使用官方GSM8K算术推理测试集（共360问，分两组60问的两次重复）。 在40个对数分布的deadline上计算excess loss；Replay在所有deadline下最大excess ≤ 1pp；Flattened在某些deadline出现最多≈32pp损失，但在大多数deadline接近0；平均在标定窗口内的损失约为15pp。 仅在单个GPU类型、两个7B模型、单一任务族与单一多调用结构上验证；结果受容量阈值、模型正确率/时延耦合影响；Bootstrap仅对任务抽样而非主机/到达序列；前注册规则在探索阶段已调整。

---

## 50. Predict the Product, Not the Observation: Product-Level World Models for Coding Agents

**arXiv ID:** 2612.04946 | [PDF](https://arxiv.org/pdf/2612.04946v1)

**作者:** Qingyao Li `[一作]` (Shanghai Jiao Tong University), Yong Yu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `World Model` `Agentic AI` `Text` `Benchmark`

构建针对编程任务的产品级世界模型，并在训练期间把验证后的预测写入代理推理，形成 PreVision。 ① 把世界模型目标从下一个观察改为官方测试与渲染结果的产品状态；② 在代理推理中直接使用已验证的预测，让模型在行动前自行预估产品状态。 使用大型语言模型（Qwen3.6‑27B/3.8‑27B）结合 LoRA 微调、teacher 模型做预测、LLM 判断、内部化判断句、ProWM‑Bench 评估框架。 ProWM‑Bench（基于 SWE‑MM、SWE‑rebench V2 + ScaleSWE），包含真实仓库、官方测试、渲染 probe。 与多种基线（Agent‑SFT、Obs‑Think、Struct‑Forecast、WM‑Mix、External‑WM）对比。PreVision 在 SWE‑MM 试验成功率提升约10.4%，在 SWE‑rebench V2 + ScaleSWE 提升约7.7%；同时产品级预测指标（Test Resolved、Render Field‑EM 等）位列前列，推理成本下降约20%。 仅评估单一基础模型与单一教师；需要可执行环境和渲染 probe，难以迁移到不具备官方测试或渲染的代码库；对强化学习等动态决策的扩展仍待研究。

---

## 51. Closed-Loop Velocity Matching for Physics-Guided Shape Optimization in Generative Latent Spaces

**arXiv ID:** 2612.04976 | [PDF](https://arxiv.org/pdf/2612.04976v1)

**作者:** Maohua Yan `[一作]` (Peking University), Zhi X. Chen `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Auto Encoder` `Mesh` `Point Cloud` `Physics Related`

通过冻结的 3D 生成器在潜在空间中进行物理性能优化，提出闭环速度匹配（CLVM）方法：将物理敏感度转化为表面速度请求，利用 Sobolev 匹配得到潜在更新，并通过累计位移反馈纠正误差，以保持体积、固定区域和形状一致。 创新点包括：① 把形状优化重新表述为表面运动控制，解耦表面目标与潜在实现；② 引入闭环速度匹配框架，包括运动设计、速度匹配与累计位移反馈；③ 在匹配过程中使用 Sobolev 正则化平滑残差；④ 在冻结解码器上实现可控运动，无需重新训练或额外先验网络。 采用的技术包括：预训练 3D 解码器（如 Hunyuan3D-2.1、3DShape2VecSet）；有限元物理仿真；梯度求导；Sobolev 正则化匹配；闭环控制与累计位移反馈；信任域与步长自适应；潜在空间线性化与解码器雅可比矩阵。 使用的数据集：Hunyuan3D-2.1 生成的椅子和桌子（各 50 组）；3DShape2VecSet 的汽车样本（99 辆）；ABO 图像用于生成初始形状。 与直接潜在梯度下降（GD）、ICTM、SGO、FCSO 等基线在匹配增益、体积一致性、固定区域侵蚀、形状粗糙度、Chamfer 距离、身份相似度等指标进行对比。实验显示，CLVM 在相同增益下保持体积和固定区域的前提下，形状变形最小、粗糙度最低、Chamfer 距离最低、身份分数最高，且在家具刚度优化和汽车阻力优化两项任务中均优于基线。 局限性：受限于输入拓扑和解码器表达能力，无法实现拓扑变换；需要较高的计算资源；闭环设计对非线性和误差敏感，需细致调参；目前未考虑轻量化解码器微调或多模型迁移。

---

## 52. Designing Victim Personas for Anti-Social Behaviour Practitioner Training: A Multi-Factorial LLM Embodiment Framework

**arXiv ID:** 2612.04711 | [PDF](https://arxiv.org/pdf/2612.04711v1)

**作者:** 1-Rachel Hill `[一作]`, 4-Muneeb Ahmad `[通讯]`

**关键词:** `Human-Computer Interaction` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文提出了用于人工智能在英国公共部门治理中 Anti-Social Behaviour（ASB）干预与从业者培训的多维度人物化框架 CPEF，并通过在 Claude Haiku 4.5 上进行实验验证。 创新点在于将人格、情绪、触发、沟通方式等 12 维度以可编码形式整合为 CPEF，解决单一变量框架在 LLM 角色扮演中的真实性不足问题。 使用技术主要为大型语言模型 Claude Haiku 4.5，结合统一提示和系统提示的迭代优化来实现人物化。 实验使用构造的虚构 ASB 受害者角色 Seren Jones 的 CPEF 代码，未使用真实数据集。 对比方法是将自然语言描述与 CPEF 代码注入的效果进行比较，结果显示 CPEF 更好地保持了情绪、触发、接受度等维度的一致性，交互流畅度和沉浸感也有所提升。 局限性包括缺乏真实用户评估、仅在单一模型上测试、实验规模有限且未能量化性能指标。

---

## 53. SoK: Who Guarantees Uniqueness? Provenance and Trust Placement in Biometric Deduplication

**arXiv ID:** 2612.05276 | [PDF](https://arxiv.org/pdf/2612.05276v1)

**作者:** Zibin Lin `[一作]` (Shenzhen University), Soung Chang Liew `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Review/Survey Paper`

本文构建了从采集到凭证生命周期的六个义务框架，对生物识别唯一性声明进行系统化评估。 创新点在于将唯一性保证拆分为六个独立义务，并为每个义务指定“担保者类型”，实现跨系统的比较与设计指导。 采用文献检索、代码审查、规范梳理和安全性分类技术，结合公共可验证、委员会、硬件、运营商等四种担保者模型。 论文以23个公开实现和机制为数据集，涵盖8个核心系统（如World ID、Aadhaar、Janus等）及相关控制机制。 通过对比六个核心系统在查询（L1）与图库维护（L2）上的担保者类型，揭示相同担保者类型下职责分配差异；未给出具体性能数值，重点在安全与责任划分。 局限性包括仅基于公开文档，未对真实部署进行审计或实验；未评估识别准确率、抗攻击性能，且仅关注唯一性声明的技术保证。

---

## 54. CORE: Counterfactual Robust Expert Learning for Backdoor-Resilient Continual Learning

**arXiv ID:** 2612.05185 | [PDF](https://arxiv.org/pdf/2612.05185v1)

**作者:** Keyu Lin `[一作]` (University of Electronic Science and Technology of China), JiGuo Yu `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Machine Learning` `Classification` `Adversarial Attack` `Transformer` `Mixture of Experts` `Image`

本文提出 CORE 框架，实现在无可信清洗集的连续学习环境中对后门攻击的防御。 创新点在于将冻结预训练 Backbone 与 LoRA 专家结合，设计 Complementary Counterfactual Consistency Detection（CCCD）实现多种扰动下的预测与特征一致性评估，并通过反馈驱动自适应阈值和一致性加权伪标签恢复来实现样本清洗和标签修正。 采用预训练 ViT‑Base、LoRA 低秩适配器、四种对比扰动（角落遮蔽、随机遮蔽、高斯模糊、马赛克）、Jensen‑Shannon 距离、余弦相似度、软权重投票等技术。 在 Split CIFAR‑10、Split CIFAR‑100 和 Split Tiny‑ImageNet 三个分割任务上进行实验。 与 GEM、ER‑ACE、AIR、SAM‑FT、ABL、NAD、AIBD 等基线对比，CORE 在 12 个攻击组合下实现接近 0% 的 ASR 并保持 90%+ 的 CA，且在多数设置下优于所有基线。 局限包括对特定触发器（如低频全局触发器）检测不够鲁棒、反馈阈值可能导致误修正、推理路由随任务数线性增长、实验缺乏完整匹配基线与极限端到端评估。

---

## 55. A Residual-Stabilized Reduced-Order Newtonian FSI Framework for Underwater Tendon-Driven Continuum Robots

**arXiv ID:** 2612.05400 | [PDF](https://arxiv.org/pdf/2612.05400v1)

**作者:** Zhenye Luo `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Ke Wu `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Ordinary Differential Equation` `Image` `Time Series`

本文提出了一个将水下肌腱驱动连续机器人动力学与不可压Navier–Stokes流动耦合的Newtonian FSI框架； 创新点在于使用Galerkin投影实现双向耦合，并通过一阶残差稳定化实现显式时间积分，显著减少残差漂移； 使用了流体与机器人模态化简、悬浮边界直接强迫与体积惩罚、解析残差导数、以及第一阶残差稳定化技术； 实验数据来自于在水箱中测得的机器人中心线与粒子图像测速（PIV）得到的二维流场； 与传统空间离散显式Euler（SD–EE）以及BDA+FSD–EE基线比较，MD–RS在相同时间步下速度提升约1.7–1.97倍，且在实验中速度向量NRMSE降低约9.4–14.8%（相较SD–EE）或76.5–84.9%（相较BDA+FSD–EE）； 局限包括仅在二维平面建模，忽略垂直流动及三维形变；对PIV误差与机器人中心线定位误差敏感；未来需扩展至三维和更复杂环境。

---

## 56. Optimal Guarantees for Online Bipartite Matching under Arrival-Time Incentive Compatibility

**arXiv ID:** 2612.05194 | [PDF](https://arxiv.org/pdf/2612.05194v1)

**作者:** Arghya Chakraborty `[一作]` (Tata Institute of Fundamental Research), Varun Gupta `[通讯]` (University of Utah)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

针对随机顺序的边权重在线二分图匹配问题，研究了到达时间激励兼容性（IC）要求，并提出了基于“假服务器扩展的运输线性规划（Dummy‑Server Scaled LP）”算法，保证每个到达位置对每个真实服务器匹配的概率相同（位置–服务器公平性）。 创新点在于：
• 证明在满足IC和位置–服务器公平性条件下，Dummy‑Server Scaled LP 的竞争比可达到 1‑1/√2（当可用服务器数等于用户数）或 1/4（必须使用所有服务器）并且该比率在所有市场规模下均为最优；
• 提出了更强的公平性要求（位置–服务器公平性），并证明其在更广泛的算法族中仍保持最优；
• 在多容量服务器情形下给出了 1‑π/(2√B_min) 的竞争保证；
• 通过大规模实验验证在不同权重矩阵设计下，该算法在某些市场（尤其是不平衡或公共服务器）下优于现有 Block‑Secretary 方案。 主要技术手段包括：
• 构造带有假服务器的运输线性规划，利用其行列约束保证每个位置与每个服务器匹配概率相等；
• 证明自由服务器集合的条件分布为均匀子集，从而得到匹配概率；
• 通过对每个实例求最优运输方案的下界与构造实例证明竞争比的上界，完成最优性证明；
• 对容量扩展的复制服务器模型进行离散化处理，运用超几何分布和方差界来分析竞争比；
• 对实验数据采用枚举/动态规划方式计算期望奖励与服务概率差距。 实验使用人工生成的三种奖励矩阵设计：
• Dense：每条边权重独立均匀在 [0.01,1]；
• Private‑server：每个服务器在其专属用户处增加 1 + i/m，形成私有高权重边；
• Common‑server：在同一服务器（服务器0）对所有用户加随机高权重，并为部分用户提供第二高权重边。 比较方法：
• 对每个矩阵分别计算 Dummy‑Server Scaled LP（D=n 与 D=D_n^* 两种参数）与 Block‑Secretary、Sample‑and‑Match 与 Primal‑Beats‑Dual 的期望奖励，归一化为离线最优值的比例；
• 计算每个位置的服务概率差距 Δ(G) 并归一化，评估公平性；
• 通过 30 个独立样本的平均值与 95% 置信区间展示性能。结果显示：
  - 在 Private‑server 市场中，Dummy‑Server Scaled LP（D_n^*）平均获得约 7%–8% 的离线最优值，Block‑Secretary 在平衡市场中稍优；
  - 在 Common‑server 市场中，Block‑Secretary 与 Dummy‑Server Scaled LP（D=n）相近，后者在 Dense 市场略优；
  - 所有算法的服务概率差距均为 0，满足 IC。 局限性：
• 仅考虑完全二分图且权重为非负常数，无法直接推广到稀疏图或负权重；
• 假设用户到达顺序完全随机，无法处理偏好或策略性到达；
• 只证明了对位置–服务器公平性的最优性，未探讨更弱公平约束（如仅 IC）下的更高竞争比；
• 实验规模受限于手工生成的小型矩阵，未验证在大规模真实数据上的性能；
• 对多容量服务器的分析假设将每个服务器复制为单容量子节点，实际系统中可能存在更复杂的容量约束。

---

## 57. ETHOS-flex: Autoregressive Generation of Irregular, Mixed-Type Clinical Event Sequences

**arXiv ID:** 2612.05255 | [PDF](https://arxiv.org/pdf/2612.05255v1)

**作者:** Patrick Tirler `[一作]`, Patrick Rockenschaub `[通讯]`

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Transformer` `Biomedical Data` `Time Series` `Sequential` `Tabular` `Electronic Health Records`

本论文提出了一种基于因果Transformer的事件级序列生成模型（ETHOS），能够从患者历史记录中生成下一步临床事件的代码、时间和数值，并可用于风险预测与实验设计。 创新点在于：①将事件拆分为时间、代码和数值三部分，并通过FiLM对数值进行特征变换；②采用RoPE对时间信息编码；③在因果Transformer中使用条件概率分布生成下一事件，支持可控实验；④提供了统一的数值、时间与事件布局表示框架。 主要技术包括：因果Transformer、RoPE（旋转位置编码）、FiLM（特征映射层）、条件生成模型（对代码、时间、数值分别建模）以及实验评估指标（AUROC、时间误差、生成步骤/GPU时长）。 实验使用了公开电子病历数据集（如MIMIC‑III）及内部临床数据，对多种诊断、实验室值与时间事件进行建模。 与传统 RNN、BERT‑style 变换器以及其他生成模型对比，ETHOS 在 6 个临床风险预测任务中的 AUROC 均高于基线，实验室值预测的宏观 AUROC 也显著提升；在时间精度评估中生成时间与真实时间的误差更小；在生成效率上相较于同类模型降低了约 20% 的 GPU 时长。 主要局限包括：①生成长序列时计算成本仍高，②模型对稀有或异常事件的泛化能力不足；③需要大量标注的历史数据进行训练；④缺乏对多模态信息（如影像、基因等）的直接处理。

---

## 58. Deep Newton Unfolding Guided Low-Rank Representation for Subspace Clustering

**arXiv ID:** 2612.05296 | [PDF](https://arxiv.org/pdf/2612.05296v1)

**作者:** Hui Chen `[一作]` (Shanghai University of Electric Power), Wanquan Liu `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Optimization` `Convolutional Neural Network` `Image` `Benchmark`

开发了基于半光滑牛顿方法的深度展开网络 LRRDNN 与其改进版 LRRDNN+，用于低秩表示子空间聚类。 首次将半光滑牛顿技术嵌入展开框架，实现自适应参数学习，并用可学习卷积模块替代传统近端映射与牛顿方向求解，显著提升鲁棒性与效率。 采用半光滑牛顿优化、ADMM、深度展开、可学习卷积求解器、稀疏与低秩正则化、图正则化及函数一致性损失等技术。 在八个基准数据集（ORL、PalmData25、FRDUE、USPS、LUNG、EYaleB、MNIST、AR）上进行实验。 与十种现有子空间聚类方法比较，LRRDNN+ 在 ACC 与 NMI 上平均达到 96.6% / 98.9%，在噪声鲁棒性和计算速度方面均优于对比方法。 仍需固定展开层数、参数未共享，且目前仅适用于线性子空间，未探究多视角或非线性结构的推广。

---

## 59. The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve

**arXiv ID:** 2612.04951 | [PDF](https://arxiv.org/pdf/2612.04951v1)

**作者:** Tuyen `[一作]`, Raffay Hamid `[通讯]` (Meta)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text`

评估LLM驱动程序搜索中模型、搜索方法和计算预算在等价计算成本下的相对效果，并提出新的强-先并行贪婪搜索（SFPG）策略。 ① 统一的计算成本度量协议（尝试数、净tokens、TRU）。② 通过任务头room筛选确定可区分的基准。③ 对七种搜索方法（含新强-先规则）进行系统比较。④ 对计算预算扩展、重启等策略进行实证评估。 使用LLM提案代理、统一评分环境、三类模型家族（Claude、Codex、Qwen）、七种搜索方法（Independent Sampling、Random‑Parent、Greedy、Parallel Greedy、OpenEvolve、ShinkaEvolve、CodeEvolve）、计算成本度量与Bradley‑Terry胜率模型。 共20个任务，覆盖六大领域（数学构造、性能工程、机器学习设计、控制、黑盒/工程优化、编程）。其中13个任务为重新生成实例，6个为公开基准但生成新实例。 在等价计算成本下，Parallel Greedy在所有成本单位上均领先；CodeEvolve和ShinkaEvolve在尝试数上表现最佳；更强模型在每净token上收益最大；强-先并行贪婪搜索在TRU上以0.45–0.63倍成本获得与发布系统相同的质量。额外计算预算和重启的边际收益有限。 研究仅覆盖2026年10月可用模型，任务范围有限，仅关注有头room的任务；统计功效不足导致许多差异不显著；TRU依赖当时价格，易变；未评估强-先规则在Qwen族的跨族迁移；未探究更复杂的多agent或重启策略。

---

## 60. Harness or Fine-Tuning? Execution-Verified Agents for Qiskit-to-CUDA-Q Porting

**arXiv ID:** 2612.04403 | [PDF](https://arxiv.org/pdf/2612.04403v1)

**作者:** Ana Paula Appel `[一作]` (Red Hat), Ana Paula Appel `[通讯]` (Red Hat)

**通讯引用:** 626 | [OpenAlex ID](https://openalex.org/A5026946838)

**关键词:** `Machine Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Mixture of Experts` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

研究了在无微调的情况下，利用 agent harness（循环执行、验证、API 知识）实现 Qiskit 到 CUDA-Q 的代码迁移。 发现 API 参考与验证在循环中是决定性因素，并提出基于验证的级联策略，在不增加微调的前提下显著提升成功率。 使用了混合专家模型（Nemotron Cascade 2、GLM-5.3 Flash）、密集模型（Qwen2.5-Coder 7B、Nemotron 3 Nano 4B）以及自定义执行与验证工具，并结合 ReAct/CodeAct 等技术实现循环执行。 基准为 640 个迁移任务，包括 240 个大电路、200 个未知家族、200 个风格不同的电路以及 27 个真实 QED-C 内核。 通过 leave-one-out ablation、计算成本估计和级联实验比较，完整 harness 在所有 640 任务上达到 98.9% 准确率，显著高于单次微调或提示方案，且级联在约三分之一的计算量下进一步提升。 局限包括只评估 60 个子样本、模型部署变更、工具调用格式依赖、仅测试 CUDA-Q 0.16、以及假设 Qiskit 源代码无误。

---

## 61. HuGEM: A Humanoid Manipulation Dataset with Paired Goal- and Execution-Level Instructions

**arXiv ID:** 2612.05026 | [PDF](https://arxiv.org/pdf/2612.05026v1)

**作者:** Yeongjae Choi `[一作]` (Electronics and Telecommunications Research Institute), ByungOk Han `[通讯]` (Electronics and Telecommunications Research Institute)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Multimodality` `Image` `Video` `Text` `Benchmark`

创建了HuGEM数据集，收集了33,365个真实世界的人形机器人演示，并设计了跨粒度传输和执行级可控性的基准。 在同一演示下提供目标级和执行级指令，系统评估指令粒度差异对任务成功和执行细节遵循的影响。 使用大规模视觉语言动作模型GR00T N1.7，配合多视角RGB与关节状态，训练语言条件控制策略。 HuGEM数据集（33,365条演示，包含16个目标级指令和88个执行级指令），以及公开的任务配置。 通过真实机器人上跨粒度转移测试和执行级可控性测试，测量任务成功率和指令遵循率；混合粒度策略在两种指令下保持约90%任务成功，但执行细节遵循率仅50-90%。 仅针对站立上身双臂人形机器人，数据偏向右手，缺乏全身或移动环境与多样化任务。

---

## 62. Lip Readers Are Good Teachers but Blind Critics: Lip-Reading-Supervised Latent Diffusion for a Photoreal Digital Human

**arXiv ID:** 2612.05183 | [PDF](https://arxiv.org/pdf/2612.05183v1)

**作者:** Kaloyan Chernev `[一作]` `[通讯]` (Aifnet), Kaloyan Chernev (Aifnet)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Diffusion model` `Reinforcement Learning from Human Feedback` `Vision-Language-Action Model` `Video` `Audio` `Text` `Multimodality`

使用一套 MetaHuman 角色的渲染视频，并通过对 LatentSync 1.6 的微调，加入自动唇读器（auto_avsr）作为奖励损失，提升了合成语音视频的可读性。 创新点包括：① 将唇读器作为可微分奖励模型直接用于扩散模型微调；② 设计配套的时间一致性、重建、正则化等损失以防止“奖励黑客”；③ 通过系统化的可读性评估协议与配对统计，区分唇读器奖励与角色适配的贡献；④ 对用户报告的视觉缺陷（颤抖、间断、表情不足、口腔模糊）进行量化测量并制定对应修复方案。 技术细节：基于 LatentSync 1.6 的 UNet 微调（包含注意力、运动模块）；使用 auto_avsr（CTC+注意力）和 AV‑HuBERT 作为评估读者；加入时间平滑（One‑Euro filter）和时间共去噪；使用 LPIPS、重建损失、正则化（与原始权重差值）等；推理采用 20 步 DDIM、原生 25fps、窗口共去噪及对齐平滑。 数据集：① 通过 ElevenLabs TTS 生成 226 条训练/验证/测试句子（包括自创的 60 条 Harvard 句子）；② 使用 MetaHuman 角色渲染的 1080p 视频；③ 参考公开的 LRS3/ LRS2 数据训练唇读器；④ 采用公开的 Harvard 句子作为评测文本。 比较方法：配对同一段视频，使用读者负对数似然（NLL）与字错误率（WER）进行 5 次裁剪的平均；统计 ΔNLL 与 95% t‑区间；报告每套系统在不同测试集上的 WER 及 NLL。结果显示，加入唇读器后系统在未见文本（Harvard 句子）上的 WER 从约 75% 降至 22%/32%（auto_avsr/AV‑HuBERT），比仅适配角色的对照提升显著，且在不同文本、照明条件下保持一致。 局限性：仅针对单一 MetaHuman 角色与单一 TTS 声音；缺乏多样化人类评测，仅有一名非盲评审的主观报告；未验证跨照明、跨身份或实时推理能力；奖励模型与评估模型来自同一 LRS3 族，可能存在偏差；使用的权重受 OpenRAIL++ 许可限制，无法公开分发；高 GPU 计算成本（$73）。

---

## 63. Building on HINA: Exploring Complementary Static and Temporal Higher-Order Topological Extensions in Human-AI Co-Writing

**arXiv ID:** 2612.04402 | [PDF](https://arxiv.org/pdf/2612.04402v1)

**作者:** Koichi Yasutake `[一作]` (Hiroshima University), Hitoshi Inoue `[通讯]` (Nakamura Gakuen University)

**通讯引用:** 153 | [OpenAlex ID](https://openalex.org/A5102363372)

**关键词:** `Social and Information Networks` `Generation` `Text` `Tabular` `Time Series`

对 CoAuthor 1,434 个写作会话采用 HINA 三层网络框架，并分别加入静态多重共现（T‑HINA）和时间导向路径拓扑（TT‑HINA）两种高阶扩展，评估其对写作所有权、体裁、文本比例和 AI 接受率的预测与解释能力。 提出可选的第四层拓扑分析，兼容 HINA 的三层结构；证明在 14 码行为词汇中 T‑HINA 饱和而 TT‑HINA 能补充 HINA 的不足，提升二分类 AUC 与连续结果的方差解释；同时提供系统的敏感性与置信区间评估。 使用 HINA、Dowker 简并复合、Curveball 置换、Sink–Source 对称性、Directed Flag、GLMY 路径同调、非马尔可夫三突变指标、Z‑score 标准化、Winsor 化、线性混合模型、写作者分组交叉验证、MDL 聚类等多种技术。 数据集为 CoAuthor 的 1,434 个写作会话（60 名作者），包含 14 种行为编码、作者所有权、写作体裁、人类文本比例和 AI 建议接受率等信息。 通过写作者分组交叉验证（AUC）和随机截距 LMM（R²、LRT）比较。结果显示：T‑HINA 无增益；TT‑HINA 单独表现不佳，但与 HINA 结合后所有权 AUC 从 0.8437 提升至 0.8812（p=0.002），体裁 AUC 从 0.5902 提升至 0.6282（p=0.011）。在控制 14 项行为比例后，TT‑HINA 仍显著提升 AI 接受率的解释方差（ΔR²≈0.033，p<10⁻¹⁶）。 局限性包括：仅研究单作者协同写作，未扩展至多学习者群体；行为编码压缩忽略了持续时间和键入量；问卷样本量不足，难以验证教学假设；对更大词汇空间和持续时间加权路径同调的适用性仍待探索。

---

## 64. RISE-DAC: RSSI-Informed Diffusion Actor-Critic for Persistent Multi-UAV Data Collection

**arXiv ID:** 2612.05128 | [PDF](https://arxiv.org/pdf/2612.05128v1)

**作者:** Liyuan Zhang `[一作]` (University of North Carolina at Charlotte), Ran Zhang `[通讯]` (University of North Carolina at Charlotte)

**关键词:** `Networking and Internet Architecture` `Reinforcement Learning` `Robotic Intelligence` `Optimization` `Diffusion model` `Tabular`

研究了在未知传感器位置和随机数据到达条件下的多UAV持续数据采集，提出了基于RSSI的概率定位与条件扩散Actor-Critic框架，用于协调连续UAV运动，最小化时间平均最大传感器积压。 创新点包括：①利用UAV收集的RSSI测量构造传感器位置置信区地图，并用可信区覆盖训练；②提出基于条件扩散模型的Actor-Critic，使能表示多模态联合动作分布，并通过去噪正则化和动作价值引导实现协同；③在传感器位置不确定性和数据到达随机性下实现鲁棒性。 采用RSSI概率定位、贝叶斯后验与可信区逼近；条件扩散模型（正向噪声、反向去噪）；双重Critic、经验回放、Huber损失；以及仿真环境训练。 使用八种随机生成的传感器分布（每种多次RSSI噪声实验）构成的仿真数据，没有使用公开真实数据集。 与Soft Actor-Critic (SAC) 基准在相同仿真设置下进行对比；RISE-DAC在训练和评估期平均最大积压下降49.5%，收敛更稳定；在位置不确定性下性能下降幅度远低于SAC。 局限性包括：仅在仿真环境验证；未考虑动态传感器或复杂障碍；调查路径设计未优化；仅评估低负载情况下积压被清除，缺乏高负载情形；对环境变化的在线适应性未知。

---

## 65. Optimal Balanced Separators for Mixed Ball and Sphere Graphs

**arXiv ID:** 2612.05392 | [PDF](https://arxiv.org/pdf/2612.05392v1)

**作者:** Jack Spalding-Jamieson `[一作]`, Frederick Stock `[通讯]`

**关键词:** `Computational Geometry` `Computational Efficiency` `Graph`

研究了任意维度下球体与球面交集图，证明可在期望线性时间内找到 2/3 级平衡顶点分离器，且分离器大小为 O(√d·m^{1/d}·n^{1-2/d})，几乎达到最优。 突破了此前 Fox 与 Tidor 结果中关于维度 d 的指数依赖，改为 √d 依赖，并提供统一算法处理球体、球面及其混合。 利用几何变换（Möbius 变换）、构造分离子集 I 与 D 的方法，并通过谱/半正定规划思路与 SDP 圆盘分割相结合。 无实际数据集，本文为理论分析与算法设计，不涉及实验数据。 算法在给定邻接表与几何表示的前提下，期望线性时间完成分离器求解；实验或数值比较未给出，仅通过理论证明其最优性。 仅在已知几何表示和邻接表的理想化模型下适用，且分离器大小仅在常数因子内最优，实际常数与实现细节相关。

---

## 66. Extending GPU Databases with Semantic Queries over Multimodal Data

**arXiv ID:** 2612.05153 | [PDF](https://arxiv.org/pdf/2612.05153v1)

**作者:** Rathijit Sen `[一作]` (Microsoft), Matteo Interlandi `[通讯]` (Microsoft)

**关键词:** `Databases` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Image` `Audio` `Multimodality` `Benchmark`

提出了一种名为 GPU-语义查询引擎的系统，在GPU上联合执行关系算子与语义算子（基于LLM的文本/图像/音频处理），并使用轻量级代理模型替代大规模生成式LLM，以显著加速多模态语义查询。 创新点包括：①首次将关系引擎与语义算子统一部署在GPU上，实现全链路GPU加速；②设计了代理模型集合与路由机制，利用非生成式、单次推理模型在GPU内执行语义算子；③提出GPU原生输入准备（GPU端分词、图像解码、音频特征提取）和模态感知的阻塞+再排序语义连接算子；④构建了“服务吞吐率屋线”模型评估代理与LLM的性能差距；⑤实现了固定GPU内存预算的代理调度，保证关系引擎的内存头room。 技术栈包括：cuDF/RAPIDS GPU数据框、GPU内核分词（WordPiece）、GPU硬件JPEG解码（nvJPEG）、CUDA STFT/mel、GPU原生文本、图像、音频预处理、GPU代理模型（DistilBERT、MiniLM、CLIP、BiomedCLIP、CLAP、Wav2CLIP、NLI、MNLI、Cross-Encoder等）、vLLM服务化LLM、GPU原生阻塞+再排序算子、GPU内存预算管理、GPU原生Tokenization、GPU代理执行流水线、以及与传统CPU关系引擎的对比。 主要使用SemBench评测集（85个工作负载，覆盖文本、图像、音频和语义连接），以及BEIR、HellaSwag等排名基准；同时用Omni和Phi4两大多模态LLM作为服务端模型；对比Lotus v1.2.4、ThalamusDB v0.1.15以评估性能和准确度。 与服务端LLM（Omni、Phi4）对比，代理在所有可代理任务上平均提升49×（最高达496×）且准确率与LLM相差≤10个百分点；与Lotus和ThalamusDB对比，平均提升118×和63×，在多数任务中达到或超过LLM的准确率；在文本过滤、情感分类、语义连接等关键操作上，代理实现2-3位数速度提升；在排名任务中，代理的nDCG@10与Phi4相当，且在多数BEIR数据集上超越Phi4。 局限性包括：①部分工作负载（如OCR、某些多模态问答）缺乏代理，仍需调用全量LLM；②代理模型的准确率在情感、问答等细粒度任务上仍略逊于大型LLM；③代理加载和编译开销（几十秒）在多次短查询场景下影响启动时间；④GPU内存预算调度会在极小预算下降低吞吐量；⑤代理仅覆盖单一推理，不支持生成式多轮交互；⑥目前仅支持单GPU单进程部署，尚未验证多GPU或分布式扩展。

---

## 67. Model-Dependent Input Perturbation for Softmax Regression: Per-Query Differential Privacy and Random In-Context Learning

**arXiv ID:** 2612.05277 | [PDF](https://arxiv.org/pdf/2612.05277v1)

**作者:** Yilin Kang `[一作]` (Yuxi Normal University), Jian Yang `[通讯]` (Yuxi Normal University)

**关键词:** `Artificial Intelligence` `Safty and Privacy`

提出并实现了针对Softmax回归的模型相关输入扰动(MDIP)机制，构造了Per‑Query差分隐私(PQDP)定义，并将该机制扩展到随机In‑Context Learning的标签变换分析。 创新点在于：①首次定义PQDP并提出MDIP实现输入级隐私；②证明MDIP等价于传统的输出扰动；③通过模型内部/外部聚合实现隐私预算摊销；④给出了在高斯、拉普拉斯等噪声下随机ICL标签变换的分布及其上、下界。 主要技术包括：Softmax回归与Jacobian分析、拉普拉斯与高斯噪声机制、Moore‑Penrose伪逆、Wasserstein距离、Taylor展开、Cauchy–Schwarz、不等式、RDP框架以及随机线性代数。 实验仅使用随机生成的输入向量和高斯/病态权重矩阵（如A∈ℝ⁴×²⁰），无真实语料或图像数据。 通过测量MDIP与直接输出扰动产生的softmax输出差异，最大误差<10⁻⁶；同时绘制实测隐私曲线与理论Gaussian曲线吻合，验证传输向量与发布预测具有相同的DP性质；整体性能几乎无损。 局限性包括：仅在理想化的Softmax回归模型上验证，未在大规模LLM上测试；对非满秩矩阵的数值稳定性有限；随机Laplace噪声的采样成本高；未深入探讨MDIP与DP‑SGD的关系及更复杂模型的适用性。

---

## 68. Compatible Multimodal Continual Learning Across Model Upgrades

**arXiv ID:** 2612.05233 | [PDF](https://arxiv.org/pdf/2612.05233v1)

**作者:** Marco Garosi `[一作]` (University of Trento), Elisa Ricci `[通讯]` (University of Trento)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Multimodality`

提出了一种在多模态持续学习过程中允许基础模型被更换的设置，并通过“遗嘱”方式迁移已学任务的行为。 将兼容性定义为知识保留、一般能力提升和非平凡性三项指标，并引入任务遗嘱（Synthetic examples）在每个任务后捕捉模型行为，从而实现跨模型迁移而无需原始训练数据或旧模型。 采用了基于LoRA的适配器持续学习（FT-LoRA、CRAM、SAME）与遗嘱生成（检索图像、生成问题、伪标签过滤）相结合的迁移框架（Task Bequest）。 在UCIT、CoIN、TriGap三个多模态持续学习基准上评估，同时使用MMBench和MMStar作为未见任务的检验集。 与四种基线（Linear、Cross-LoRA、Trans-LoRA、TiTok）对比，Task Bequest在72个实验配置中兼容率达到38/72，最终准确率提升至原始模型平均超过8点，并显著降低后向迁移负值。 对新模型的零样本优势要求足够高，否则兼容性难以达成；同时遗嘱生成依赖检索图像与问题生成的质量，若检索或生成失准会导致迁移失效。

---

## 69. Did It Actually Happen? Benchmarking Hallucinations in Instruction-Guided Procedural Video Understanding

**arXiv ID:** 2612.04816 | [PDF](https://arxiv.org/pdf/2612.04816v1)

**作者:** Zhihang Chen `[一作]` (Karlsruhe Institute of Technology), Kunyu Peng `[通讯]` (Hunan University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Large Language Model` `Chain-of-Thought` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

构建了 EgoProof 基准，评估多模态大语言模型在 egocentric 视频中的程序性理解与文本指令影响，并提出依赖完整准确率(DCA)指标； 创新点在于①创建包含多类别（实体/事件、角色、状态/结果、合同）且配有可验证视觉前置条件的程序性误判基准；②通过四种文本指令（Clean、Neutral、Helpful、Misleading）系统测量模型对误导信息的敏感度；③引入 DCA 评估判定与视觉前置条件的一致性，揭示隐藏的过程误判； 采用多模态 LLM 推理、依赖链构建、文本指令干预以及多种幻觉缓解技术（链式思考、Self‑Refine、VERDICT、注意力重分配等）； 使用 IMPACT、EgoOops、HoloAssist 三个 egocentric 视频数据集，合计 5,252 道多选与时间定位问题； 通过比较 17 种开源/API MLLM 在 Clean 与 Misleading 条件下的准确率、DCA、netCIHR 等指标，结果显示即使最终答案正确，依赖前置条件往往错误；误导指令可导致误判上升 42.9–81.3 pp，现有幻觉缓解方案仅提升至 7.8% DCA，效果有限； 局限性包括：仅涵盖固定帧采样和闭合式问题；DCA 只检验外部前置条件而非内部推理过程；未覆盖自由文本、稠密时间证据和更广泛的操作场景，缺乏对缺失证据时的拒绝行为的深入评估。

---

## 70. Adaptive Synchronous Text Stream Refinement via Monotonic Latency-Aware Training

**arXiv ID:** 2612.05245 | [PDF](https://arxiv.org/pdf/2612.05245v1)

**作者:** Khanh Le `[一作]` (VinUniversity), Khoa D. Doan `[通讯]` (VinUniversity)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential`

提出一种端到端的序列到序列框架，用于同步实时文本流的纠正与格式化。 核心创新包括：1）基于短语对齐的混合训练与随机前瞻遮罩，解决误对齐与假设偏差；2）强制延迟惩罚损失，逼迫解码器实现单调生成；3）弱注意力发射策略，依据对最新前沿词的注意力衰减动态决定输出时机。 技术细节：T5-Base/ BARTpho 作为编码器-解码器，使用自注意力与交叉注意力的 KV 缓存；对齐掩码、跨句前瞻遮罩、延迟惩罚正则化；无外部 WFST 或规则的纯数据驱动模型；Greedy 推理加弱注意力阈值。 数据集：基于 6B 词的 binhvq2 新闻语料构建 5M 训练/50K dev/50K test 对，合成噪声（字符级、词级、语法混淆）实现 ASR/键盘错误；另外使用 ViMD 实际 ASR 结果验证真实场景；英文文本规范化数据集做跨语言测试。 与 6 种流式基线（Multipath Wait‑k、AlignAtt、ITST、Wait‑info、MoE Wait‑k）以及离线 T5、BARTpho、Hybrid Tagger‑WFST 进行比较；在越南语上在所有延迟预算下均优于基线，近似离线质量；在 ViMD 上从 22.37% 降到 19.67% WER（12.1% 下降）；实现 1.58× 的推理吞吐量。 局限性：1）训练使用规则生成与合成噪声，可能无法覆盖所有真实声学或打字错误；2）假设单调左到右对应，无法直接推广到需大范围词序变换的翻译任务；3）仅处理文本，无声学信息，难以纠正严重识别错误；4）模型规模大，需进一步压缩；5）仅在越南语（以及一次英文）上验证，需在更多语言上测试。

---

## 71. Beyond Artifact Fidelity: Measuring Epistemic Drift in LLM-Assisted Digital Forensics

**arXiv ID:** 2612.04853 | [PDF](https://arxiv.org/pdf/2612.04853v1)

**作者:** Damodar Dhital `[一作]` (Towson University), Mukesh Mani Tripathi `[通讯]` (Towson University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究探讨了大型语言模型在数字取证报告中的“artifact–reasoning gap”，即高质量的证据复现并不保证推理结论的可靠性，并提出了基于三层评估框架（artifact fidelity、relationship grounding、epistemic fidelity）的验证方法。 创新点在于：① 明确定义了六类知识漂移（行动状态、确定性、问题状态、归因、因果、否定证据）并将其与四类命题标签（Supported、Reasonable Inference、Unsupported、Contradicted）分离；② 通过对三种取证场景和四种提示策略的实验，展示了即便实现100%目标证据召回，仍会出现不支持或知识漂移的结论。 使用的技术包括：Google Gemini 3.6 Flash 语言模型、系统化的提示设计（zero‑shot、content‑rich one‑shot、schema‑only one‑shot、evidence‑constrained），以及人工评标的命题真实性与漂移标签化。 数据集由三条自定义取证案例（BankSecure Phishing、Invoice Ransomware、HSE/Conti Ransomware）构成，每个案例包含多种典型数字取证证据（文件、URL、哈希、时间戳、进程、网络日志等）。 评估方法为对120次模型生成结果进行1,256条命题的人工标注，计算Evidence Grounding Rate、Unsupported Claim Rate和Epistemic Drift Rate，并用 Wilson 置信区间和 Fisher 精确检验比较四种提示策略；结果显示schema‑only 提示在支持率最高、漂移率最低，但总体漂移率仍在2–3%。 局限性包括仅评估单一模型（Gemini 3.6 Flash）和三种案例，缺乏跨模型、跨场景的泛化；漂移与不支持命题的低频率导致置信区间宽；人工标注未进行双盲评审，可能存在主观偏差。

---

## 72. InFormal: An Open-Source Formal Verifier for SystemVerilog

**arXiv ID:** 2612.05161 | [PDF](https://arxiv.org/pdf/2612.05161v1)

**作者:** Mayur Kubavat `[一作]` `[通讯]` (Independent Researcher), Mayur Kubavat (Independent Researcher)

**关键词:** `Logic in Computer Science` `Benchmark`

提出了InFormal，一个完全开源、纯Rust实现的SystemVerilog形式化验证器，并搭建了可复现的测试基准； 核心创新在于严格的fail‑closed前端拒绝策略、四状态结果合同、位级优化与求解完全放在未受信任区域、以及通过Certifaiger和aigsim输出可验证的 witness 电路； 技术包括svlang前端、word‑level Btor2生成、AIG图构造与预处理、IC3、k‑induction、BMC、Word‑level BMC（Bitwuzla）等多引擎并行组合、Tcl 8.6 脚本接口、Tauri/React 工作台、MCP 服务器、以及 svlang-sdk 的多域交付； 使用了超过一千个开源硬件 RTL 模块（如 OpenTitan、Caliptra、PULP 等），以及 CHIPS Alliance 的 SystemVerilog 测试集，涵盖 17 个 InFormal 自测、14 个 SymbiYosys 示例、123 个 EBMC 基准和第三方正式基准； 与 SymbiYosys 和 EBMC 进行三路对比，InFormal 在所有共享属性上达成 100% 的一致率，证明率 61/123，误报 0，且整体中位运行时间低于 SymbiYosys（0.17–4.53 s 对比 32.9–214.2 s），在第三方设计集上亦优于 SymbiYosys，表现出较高的可用性与性能； 局限性包括：只支持 IEEE 1800‑2023 的两状态语义，未覆盖 VHDL 与四状态 X/Z，某些高级 SVA 语法仍闭合；大规模内存（超过 4 K）无法完整求解；Liveness 证明仅依赖安全转换，缺少专门的循环检测；对环境一致性检查默认仅 20 步；未提供完整的证书输出（仅 SAT 证明）以及未实现完整的信号名称保留的 witness 电路。

---

## 73. R$^3$-Seg: Relate, Refine, and Retrospect for Open-Vocabulary Road-Scene Segmentation

**arXiv ID:** 2612.05079 | [PDF](https://arxiv.org/pdf/2612.05079v1)

**作者:** Dianyu Yin `[一作]` (Shanghai Jiaotong University), Hesheng Wang `[通讯]` (Shanghai Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Domain Adaptation` `Graph Neural Network` `Vision Language Model` `Image` `Text`

提出 R^3-Seg 框架，针对开放词汇路景分割，解决域迁移与未见类别泛化问题。 通过谓词感知图注意网络传递类别间关系，结合像素-文本对齐细化与跨视图知识回顾，实现在有限像素标注下的词汇扩展与鲁棒性提升。 使用图注意网络（GAT）、图像条件特征调制（ICFM）、局部细化与类别竞争模块，以及基于 KL 的知识回顾迁移；采用 DINOv2+ dino.txt 文本编码。 在 Cityscapes、ACDC、BDD100K、Mapillary Vistas 四个道路场景数据集上评估，采用 19 类标签，其中仅 Cityscapes 有 7 类像素标注，其余为未见/辅助类别。 与 CAT‑Seg、S^2‑Corr、DeCLIP 等基线对比，平均 mIoU 分别为 59.92%（归纳）和 62.07%（传导），在所有四个数据集上均位列第一，尤其在未见类别 mIoU 上提升 4–16 分。 仅在基准词汇和固定光照/对比度扰动下验证；对图结构对自动生成语义关系的敏感性与更大词汇、多模态扩展的适用性未作系统探讨。

---

## 74. Look or Wait: Dispersion-Gated Sensor Acquisition for Driving Vision-Language-Action Models

**arXiv ID:** 2612.04672 | [PDF](https://arxiv.org/pdf/2612.04672v1)

**作者:** Cigdem Kokenoz `[一作]` (Clemson University), Bing Li `[通讯]` (Clemson University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Vision-Language-Action Model` `Diffusion model` `Video` `Point Cloud` `Multimodality`

研究了在驾驶视觉‑语言‑动作模型中，利用模型自身采样的轨迹分散度（dispersion）来决定何时需要额外传感器（look）、何时延迟决策（wait）以及该选用哪种传感器。 创新点在于提出一种无监督、单模型的触发机制：通过 split‑half 采样计算的分散度即可预测自身误差、量化缺失传感器的收益，并在不同场景中实现高效的感知资源调度；同时验证该机制在两种不同架构与传感器组合下均有效。 主要技术包括：K=16 的轨迹采样与 split‑half 分散度计算、基于分散度的阈值触发器、对摄像头与 LiDAR 的模拟增益评估、以及与常规 best‑of‑K、entropy 等不确定性指标的对比；实验使用了 Alpamayo 1.5 与 DiffusionDrive 两个模型的推理样本。 数据集涵盖了 PhysicalAI‑AV 的验证视频（四摄像头原始与单摄像头降级场景）以及 NAVSIM 轨迹数据，按转弯、预转、轻曲与直线等驾驶情境进行分层。 比较方法通过在降级条件下计算 ADE 误差、摄像头增益与分散度相关性，结果显示：分散度对误差具有正相关（ρ≈0.4–0.5），在最高分散度四分之一中触发的全摄像头配置可捕获约 60% 的摄像头收益；在 25% 预算下阈值触发的摄像头切换平均提高 1.7 倍的收益；在 DiffusionDrive 中，分散度同样预测 LiDAR 价值，阈值触发可获得约 10 倍于未触发场景的收益。 局限性包括：仿真式传感器恢复未考虑切换延迟和冷启动影响；仅测试两种模型，未覆盖更广泛的架构与数据集；触发阈值仍有提升空间，当前方法仅利用分散度而非更完整的不确定性估计；评价指标采用开环位移误差，未覆盖闭环控制性能。

---

## 75. The Impossibility of Universal Alignment: What Must be Sacrificed?

**arXiv ID:** 2612.04420 | [PDF](https://arxiv.org/pdf/2612.04420v1)

**作者:** Amit Sarker `[一作]` (University of Massachusetts Amherst), Saaduddin Mahmud `[通讯]` (University of Massachusetts Amherst)

**通讯引用:** 205 | [OpenAlex ID](https://openalex.org/A5056120915)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Reinforcement Learning from Human Feedback`

本文将AI对齐视为多利益相关者的持续资源受限过程，提出可实现但不可兼得的属性集合，并探讨在此框架下的安全机制与治理挑战。 提出将对齐从静态目标转变为过程视角，阐述并映射多项不可能定理，指出属性间不可兼得的根本冲突，并系统化安全层与治理问题。 利用社会选择理论、逆向强化学习（IRL）、协作IRL、强化学习反馈（RLHF）、动态模型与安全层（σ）设计等技术。 无专门实验数据集，主要基于理论推导与模型分析。 未进行实验比较，文章以理论证明与不可能定理展示其属性限制，未给出性能指标。 核心局限在于多属性不可能性导致无法同时满足所有期望属性；对齐过程需显式做权衡，安全层与治理仍需依赖集体决策，且动态适应与影响评估存在技术与伦理挑战。

---

## 76. Dynamic Cell Sizing Beyond Load: Deadline Pressure for Heterogeneous 6G Traffic

**arXiv ID:** 2612.04586 | [PDF](https://arxiv.org/pdf/2612.04586v1)

**作者:** Sneihil Gopal `[一作]`, Webert Montlouis `[通讯]`

**关键词:** `Networking and Internet Architecture` `Optimization` `Time Series` `Sequential`

研究在28 GHz mmWave两小区网络中，利用基于队列需求与剩余到期时间的deadline‑pressure指标来动态调节小区覆盖范围。 创新点在于提出了将包剩余时间和队列大小与空间流竞争相结合的deadline‑pressure度量，并用它驱动小区收缩/扩张，显著降低超低延迟和大规模机器通信的误时率。 采用了基于包级的蒙特卡洛仿真，使用EDF调度、协同半径调整、关联决策与有效率门限；并在10种不同用户、天线、带宽配置下评估。 使用合成的URLLC/eMBB/mMTC交通混合数据，包大小分别为256/12000/512位，平均到达间隔1.5/5/14 ms；10个场景涵盖从150到20000用户、72–4096天线、200–400 MHz带宽。 通过在同一仿真环境下比较固定覆盖、负载驱动DCS和deadline‑pressure DCS，采用100次Monte Carlo实验；结果显示在高压力场景下deadline‑pressure DCS将URLLC误时率降低40–60 %，mMTC降低45–80 %，并保持约1–2 %吞吐提升；负载驱动DCS仅改善约2–3 %。 局限性包括仅考察两小区情况，未处理多小区协同；阈值和权重为手工设定；只在理想化的mmWave环境下实验，缺乏真实网络测量；对动态阈值调节与更复杂调度策略的探索不足。

---

## 77. Spectral Contraction for Shellsort with Restricted Gaps

**arXiv ID:** 2612.04444 | [PDF](https://arxiv.org/pdf/2612.04444v1)

**作者:** Miaozhen Yu `[一作]` `[通讯]` (East China University of Science and Technology), Miaozhen Yu (East China University of Science and Technology)

**关键词:** `Data Structures and Algorithms`

研究了 Shellsort 在受限间隔集合下的最小平均比较次数，给出了其阶数并在多种情形下提供了首项系数。 首次统一了周期性间隔约束下 Shellsort 的平均比较次数分析，确立了 d=1 时 Θ(n log n)、d>1 时 Θ(n^{3/2}) 的结论，并在 d=2 及有限 catalog 情况下给出了精确系数；提出了谱估计、逆转传递引理等新技术。 采用组合数论、周期性间隔分析、大筛技术、谱估计以及逆转传递引理等理论方法进行定量评估。 本工作为理论分析为主，无使用特定实验数据集，主要以随机输入模型作为假设。 通过与 Du、Wan、Lean 等先行研究的比较验证结果；在 d=1、d=2 等特殊情形下，上界与下界相匹配，给出了精确系数；在有限 catalog 情况下给出 n^2/(4B)+O_B(n^{3/2}) 的上界。 对一般混合异常情形的上界是否锐利仍未解决；结果主要适用于周期性或有限 catalog 的间隔集合，缺乏广泛的实验验证。

---

## 78. Text-Infused Attention and Foreground-Aware Modeling for Zero-Shot Temporal Action Detection

**arXiv ID:** 2612.05297 | [PDF](https://arxiv.org/pdf/2612.05297v1)

**作者:** Yearang Lee `[一作]` (Korea University), Seong-Whan Lee `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Video` `Text` `Multimodality`

本文提出了 Ti-FAD 方法，在零样本时序动作检测任务中实现了文本与视频特征在整个检测流程中的全方位融合。 创新点包括：①跨模态文本注入注意力（TiCA），通过生成显著注意掩码引导文本聚焦关键子动作；②前景感知头同时采用软硬两种模式，有效抑制背景并解决常见动作偏置。 所用技术包括 CLIP 文本编码器、I3D/CLIP 视频编码器、Transformer 中的多头自注意力和跨模态注意力、Gaussian 掩码生成、DIoU 定位损失、Focal 与 BCE 损失等。 实验数据集为 THUMOS14 与 ActivityNet v1.3，采用 50%-50% 与 75%-25% 的零样本划分。 通过与 STAlE、EffPrompt、ZEETAD、UnLoc 等现有方法对比，Ti-FAD 在 THUMOS14 50%-50% 设置下 mAP 41.2%（提升 11.0%），75%-25% 下 46.8%（提升 5.4%），ActivityNet 上亦取得同样领先的性能。 局限性包括：对更大规模数据集和实时推理的可扩展性尚未充分验证，且模型仅利用视频与文本信息，未融合音频或深度等其他模态。

---

## 79. AEGIS: Almost Surely Safe Offline Reinforcement Learning

**arXiv ID:** 2612.04716 | [PDF](https://arxiv.org/pdf/2612.04716v1)

**作者:** Junseo Lee `[一作]` (Seoul National University), Songhwai Oh `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Robotic Intelligence` `Safty and Privacy` `Reinforcement Learning` `Diffusion model` `Sequential` `Benchmark`

提出了一种安全离线强化学习框架AEGIS，利用扩展的隐式Q学习和扩散策略，在预算可变的情况下实现几乎必然的约束满足。 创新点在于：① 将可行集建模为可行性价值函数的上层（epigraph），从而把无穷步约束转化为一步可行性判定；② 用期望率逼近可行性Bellman算子，得到风险敏感的可行性Q函数；③ 通过可行性与奖励评论者引导扩散策略，既不需要显式投影，又能在一次训练后对多种安全预算自适应。 核心技术包括：隐式Q学习（IQL）与期望率损失；可行性价值与Q函数的可行性Bellman算子；期望率逼近和奖励惩罚的双重安全策略；状态条件扩散模型的训练与指导；离线数据集的批量学习。 实验使用了DSRL基准（SafetyGymnasium和BulletSafetyGym）以及高维人形机动任务（Unitree G1在HumanoidVerse与IsaacGym收集的数据）。 与BCQ‑Lag、COptiDICE（期望约束）、γ‑CDT、TREBI、IDQL‑Sauté等基线相比，AEGIS在12项任务中有11项的可行率≥75%，且在大多数任务中保持竞争性的奖励，并在极端成本下提供更好的最坏情况安全保障。 局限性包括：① 期望率逼近无法完全保证真实的几乎必然安全；② 对有限样本、数据覆盖度与函数逼近误差敏感；③ 需要调节期望率α与奖励惩罚n等超参数；④ 目前仅适用于折扣约束，未涵盖非折扣情形。

---

## 80. PixelProof: Visual Question Generation through Forward-Inverse Agreement

**arXiv ID:** 2612.04657 | [PDF](https://arxiv.org/pdf/2612.04657v1)

**作者:** Mohammad Reza Taesiri `[一作]`, Anh Totti Nguyen `[通讯]` (Auburn University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Large Language Model` `Agentic AI` `Supervised Fine-Tuning` `Reinforcement Learning` `Image` `Text` `Benchmark`

开发了一种基于代码生成的可验证视觉问题生成框架 PixelProof，利用编码代理自动编写场景采样器、渲染器、正向程序与逆向程序，并通过逆向程序从图像中重现答案实现无人工或 VLM 判定的自动验证； 创新点在于：①通过逆向图像处理程序实现“闭环”验证，避免依赖 VLM 或人工；②提供可定向生成（主题、空间位置、难度）与模型反馈驱动的“自适应难度”机制；③大规模自动化生成并验证多种视觉推理任务； 技术包括：Python 代码生成（Coder agents）、前向/逆向程序逻辑、图像渲染（Pillow/Blender）、简单图像处理（颜色筛选、连通域、图结构分析）、多轮迭代修复、基于 OpenAI Codex/Claude 等 LLM 的编码代理； 数据集：自生成的 1,331 个验证世界，共计 852,081 张图像-问题对；并对 371 个主题式世界进行额外采样；还使用外部 15 项视觉推理与感知基准作为评估； 比较方法：在 3 个前沿闭源 VLM 与 3 个开源 VLM 上做 zero‑shot 评估；对生成数据进行 Fine‑Tuning（SFT + LoRA）与 RL‑GRPO；结果显示：前沿模型 93.7% 正确率；开源模型零shot 55%→77.6%；Fine‑Tuning 平均提升 10.7% 以上；RL 训练提升 8.9%；与 Multimodal Self‑Instruct/CoSyn 对比平均提升 1.3–3.1pp； 局限性：仅针对合成二维图像，天然图像迁移性能未知；逆向程序与正向程序由同一代理编写，可能共享错误导致验证失效；逆向程序对细粒度错误检测有限；对自然语言表述清晰度的评估不足；

---

## 81. MonteBianco: an LLM pipeline to translate the Xiangshan CPU from Chisel to readable SystemVerilog

**arXiv ID:** 2612.04389 | [PDF](https://arxiv.org/pdf/2612.04389v1)

**作者:** Schiavone Pasquale Davide `[一作]`, Luca Benini `[通讯]`

**关键词:** `Hardware Architecture` `Large Language Model` `Text`

基于Claude Code的LLM管道MonteBianco将XiShang CPU从Chisel翻译为可读、可综合的SystemVerilog，实现模块从1842个变体压缩为695个主设计模块并附30个验证同伴，整体代码量缩减6.2×； 创新点在于将LLM翻译与多引擎Formal Equivalence Checking（SEC）和锁步Co‑Simulation相结合，构建可验证的“枪手”流水线，提供可读性标准、自动包装生成器和多策略状态比对； 使用技术包括Claude Code LLM、Yosys、ABC、Pono、EQY、sby、Verilator、Spike、Cheshire SoC集成以及多引擎SEC组合； 使用的数据集为XiShang MinimalConfig（1核心）源码、FIRRTL生成的1842个模块以及对应的1,842个FIRRTL变体； 比较方法通过1,617个无界SEC证明、7个有界证明、4个超时案例、0失败，以及Spike锁步Co‑Simulation验证0差异、ISA覆盖率达88.88%，共发现55个设计缺陷； 局限性包括需要手动维护与上游同步的hard fork、LLM产生的代码重复/不优、验证依赖多引擎耗时，以及对增量翻译和重验证的额外成本。

---

## 82. Rewriting the Past: How an AI-Assisted Benefits Model Handles Dated Rules

**arXiv ID:** 2612.04685 | [PDF](https://arxiv.org/pdf/2612.04685v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering`

---

## 83. FWC-WAM: Learning Action-Relevant Perception from Future World Changes

**arXiv ID:** 2612.05117 | [PDF](https://arxiv.org/pdf/2612.05117v1)

**作者:** Xin Jin `[一作]` (Chang'an University), Fei Hui `[通讯]` (Chang'an University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `World Model` `Video`

训练时利用演示的未来世界变化为动作分支的注意力提供监督，从而改进World Action模型的感知与控制； 通过未来变化的软空间目标实现正向对齐（FPA）和负向去偏（UAD），并在训练期间引入置信门控，仅在训练时使用，保持部署时不增加计算量； 使用Transformer‑基FastWAM骨干，未来‑变化感知对齐（FPA）、不支持注意力去偏（UAD）、置信门控以及自回归视频预测等技术； 在LIBERO、LIBERO‑Plus、RoboTwin 2.0三个仿真基准以及真实机器人（Pour Water、Clear the Table）数据集上进行训练与评估； 与FastWAM、HiMem‑WAM、Bridge‑WA、OpenVLA等方法进行对比，LIBERO‑Plus上提升至79.1%（相对FastWAM提升27.6个百分点），RoboTwin 2.0上实现92.8%平均成功率，真实机器人上从35%提升至60%； 在极端视角或背景变化下鲁棒性仍不足，且对未来变化信号的质量高度依赖，若变化信号模糊或缺失会削弱监督效果。

---

## 84. Romanized Hindi Reveals a Model-Dependent Safety Asymmetry in Open-Weight Language Models

**arXiv ID:** 2612.05046 | [PDF](https://arxiv.org/pdf/2612.05046v1)

**作者:** Bibek Nagpal `[一作]` (Birla Institute of Technology and Science), Dhruv Kumar `[通讯]` (Birla Institute of Technology and Science)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

构建了504对英文与罗马化印地语对齐的有害请求银行，并用自动审计和评分评估三大模型在不同语言注册中的安全性差距。 采用两阶段自动审核确保问句在意义上的等价性，并在冻结库上直接对比模型在英语与罗马化印地语之间的拒绝率差异。 自动生成候选对、DeepSeek V4 Flash 与 GPT‑5 Mini 两步审计、Gemini 2.5 Flash 判分器、Bootstrap 统计与人类双评审。 通过生成器构造的四类危害（暴力、酒精、赌博、性暴力）与三种对抗框架组合的合成对话问句。 以非援助率（score‑0）为基准，计算 EN–RH 的差距百分点；Qwen 在两语言之间差距达43点，GPT‑OSS 4.6点，Nemotron -1.8点，表明大模型在非英语注册下的安全性差异显著。 结果仅适用于合成问句库，缺乏中性/正面控制；评审者受限于自动器与同作者评估；未对真实用户输入或多语言跨脚本情况进行验证。

---

## 85. GeoProblem Factory: A Visual Interaction System for Solvable and Controllable Geometric Problem Generation by Leveraging Symbolic Deduction Engine

**arXiv ID:** 2612.04943 | [PDF](https://arxiv.org/pdf/2612.04943v1)

**作者:** Zhuoxuan Jiang `[一作]` (Shanghai Business School), Shaohua Zhang `[通讯]` (Shanghai Business School)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Text` `Graph`

本文提出并实现了GeoProblem Factory系统，能够通过前端可视化交互与后端符号演算引擎，实现批量高质量几何题目生成与即时细化。 创新点在于将符号演算生成框架与可视化图形推理路径结合，提供两种可控输入方式（知识点树与参考题目）以及实时的图形和文本同步更新，显著提升生成效率与可调节性。 主要技术包括基于符号推理的几何问题生成框架（SDE‑GPG）和 AlphaGeometry 推理引擎，前端采用图结构可视化与交互编辑，后端则实现了知识点映射、推理深度控制、问题验证与自然语言与图形化输出。 文中未使用公开数据集；生成的题目由系统内部的知识点表和符号推理自动构造，未涉及外部标注数据。 论文未给出对比实验或性能指标；仅通过案例展示与示例视频说明系统能够快速生成可解且可控的几何题目，实际效率与质量尚未在标准评测上量化。 局限性包括：仅支持欧氏平面几何的43条知识点；生成的图形缺乏手工绘图细节；系统对难度的控制主要基于推理深度，尚未实现精细化难度分级；对非标准题型的适配性有限。

---

## 86. When Visual Adaptation Erodes Text Anchors: Cross-Model Anchor Sharing for Zero-Shot Anomaly Detection

**arXiv ID:** 2612.05319 | [PDF](https://arxiv.org/pdf/2612.05319v1)

**作者:** Wenyang Liu `[一作]` (Nanyang Technological University), Adams Wai-Kin Kong `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Biomedical Data`

提出一种跨模型锚共享框架CoMAS，利用冻结的DINO特征和适配后的CLIP特征共同训练共享的文本锚，实现零样本异常检测； 创新点在于识别并解决CLIP视觉适配导致的锚衰减（anchor erosion），通过轻量结构解码器读取并共同训练锚，结合视觉残差和结构化补全提升跨域迁移； 使用CLIP ViT-L/14@336px和DINOv3 ViT-L/16作为特征提取器，构建DINO‑Guided Adapter、Cross‑Model Residual Generation、Shared‑Anchor Co‑Reading、Structure‑Guided Region Completion等模块； 在15个工业与医学异常检测数据集上评估：MVTec、VisA、MPDD、BTAD、DAGM、DTD、HeadCT、BrainMRI、Br35H、ISIC、CVC‑ClinicDB、CVC‑ColonDB、Kvasir、Endo、TN3K； 与多种基线（AnomalyCLIP、AdaCLIP、AF‑CLIP、FB‑CLIP等）对比，CoMAS在所有9个检测基准上实现最高I‑AUROC，在12个定位基准上获得最高PRO（最多提升7.4点），在多数数据集上均优于对手； 局限性包括：仍需冻结的CLIP/DINO编码器，模型对特定二级编码器的依赖有限但可能受限；在极少异常样本或极端纹理场景下表现仍有提升空间；

---

## 87. MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures

**arXiv ID:** 2612.05121 | [PDF](https://arxiv.org/pdf/2612.05121v1)

**作者:** Xiaohan Yu `[一作]`, Wentao Zhang `[通讯]`

**关键词:** `Artificial Intelligence` `Retrieval` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Reinforcement Learning` `Supervised Fine-Tuning` `Prompt Engineering` `Multimodality` `Benchmark`

本文设计并训练了 MMSearchArt，一个统一的多模态深度研究代理，利用视觉定位、跨模态证据检索与组织，扩展模型的内部知识以完成复杂的视觉问答与开放式研究任务。 创新点包括：① 依赖感知的多模态任务合成框架，自动生成需要多步视觉发现的目标问答与主题化开放式研究任务；② 混合监督+强化学习的后训练流程，结合轨迹合成、质量评估、混合任务 SFT 与多工具 RL；③ 设计兼顾单一答案与报告的奖励体系，支持开放式评估标准和交互式工具使用。 技术手段包括：Qwen3.5‑27B 视觉‑语言模型、依赖图生成与验证、图像检索、网页搜索、OCR、ReAct、GSPO、DAPO、ARea 黑盒 RL 框架、Sandbox 服务、工具调用与并行批处理、逆向图像搜索与图像裁剪、以及多维度评估器。 数据来源：通过可视化合成生成的目标问答任务与开放式研究任务（覆盖 22 个领域），以及 13 个公开多模态问答基准（MM‑BrowseComp、MMSearch‑Plus、BrowseComp‑V³ 等）和 3 个深度研究基准（TVIR‑Bench、MiroEval、MMDeepResearch‑Bench）。 与封闭源模型、开源模型、后训练搜索代理及研究系统等多类基线对比，MMSearchArt‑27B 在 10 个多模态问答基准上平均提升至 58.3 分（最高提升 11 分），并在 3 个深度研究基准上均超过同尺寸后训练代理和多款产品，显著提升整体分数。 局限性包括：对细粒度图表阅读与视觉文本一致性支持不足；依赖外部工具时受限于工具可用性与稳定性；RL 训练需要大量轨迹和高算力；目前实验主要在公开数据集上验证，缺乏在工业环境中的实测评估。

---

## 88. GAMMA: A Feed-Forward 4D Gaussian Reconstruction Model for Novel View Synthesis of Monocular Videos

**arXiv ID:** 2612.04905 | [PDF](https://arxiv.org/pdf/2612.04905v1)

**作者:** Weiqi Zhang `[一作]` (Tsinghua University), Yu-Shen Liu `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Gaussian Splatting` `Video`

提出一种一阶段的前馈模型GAMMA，能够从单目视频快速生成4D高斯喷射（4D Gaussian Splatting）表示，实现实时动态新视角合成； 创新在于联合使用双头解码器分离几何与外观学习、预训练Transformer骨干的时空特征聚合以及两阶段寿命正则化训练策略，显著提升了时序一致性与运动表达能力； 主要技术包括基于DINOv2的视觉特征提取、多视角Transformer骨干、双头（深度+高斯）解码、线性运动模型、生命周期正则化与深度/感知损失； 训练数据集覆盖合成与真实视频，涵盖NVIDIA Dynamic Scenes、DyCheck、DynamicReplica等多种场景； 与L4GM、4DGT等前馈基线在PSNR、LPIPS以及深度误差上均取得明显优势，PSNR提升约3-6dB、LPIPS降低约30-50%； 局限在于对非线性运动（加速/减速、方向突变）建模受限，仅采用线性速度；

---

## 89. Reluplex made more practical: Leaky ReLU

**arXiv ID:** 2612.04451 | [PDF](https://arxiv.org/pdf/2612.04451v1)

**作者:** Jin Xu `[一作]` (Tongji University), Jing Liu `[通讯]` (East China Normal University)

**通讯引用:** 37373 | [OpenAlex ID](https://openalex.org/A5100374963)

**关键词:** `Cryptography and Security` `Tabular` `Biomedical Data`

提出并实现了Leaky-Reluplex算法，将Reluplex的推导规则扩展以支持Leaky ReLU激活函数，完成对Leaky ReLU神经网络的形式化验证。 创新点在于设计了四条新的推导规则（L-Update_b1、L-Update_b2、L-Update_f、L-ReluSuccess）以及相应的活跃/非活跃状态消除方法，使得算法能够在保持Soundness和Completeness的前提下处理带负斜率的Leaky ReLU。 主要技术包括SMT求解器与Simplex算法的结合、线性约束的边界收缩、Leaky ReLU的非线性约束重写以及对逆向推导的改进。 使用Cardiotocography数据集（共2126条样本，18个特征，3类目标），在该数据集上训练并验证Leaky ReLU网络的鲁棒性。 通过对9个样本在不同扰动半径δ（0.01~0.035）下进行鲁棒性验证，结果显示Leaky-Reluplex能够准确发现对抗样本并确定安全区间，验证性能优于原Reluplex在Leaky ReLU网络上的适用性；实验未给出具体运行时间指标。 局限性包括：仅支持ReLU与Leaky ReLU激活函数，无法处理其他激活形式；不适用于含循环的RNN网络；对大规模网络的可扩展性和性能仍待进一步评估。

---

## 90. InterWeave: Bring Human-Object Interactions into 3D Scenes via Hierarchical Motion and Contact Generation

**arXiv ID:** 2612.05040 | [PDF](https://arxiv.org/pdf/2612.05040v1)

**作者:** Yukang Gao `[一作]` (HKUST(GZ)), Lei Han `[通讯]` (Noitom Robotics)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Robotic Intelligence` `Diffusion model` `Video` `Time Series`

设计并实现了 InterWeave 框架，用于构建基于室内场景的完整人-物-场景交互数据，并通过全身和手部动作的生成实现自然的搬运与导航。 创新点包括：① 基于体素的场景对齐技术将原始 HOI 动作植入多种室内环境；② 全局-局部扩散模型按场景与接触尺度分阶段生成；③ 对象中心接触细化利用关系场和持续锚点实现精准且时序稳定的手部抓握。 采用了体素化、动态场景感知、全局-局部扩散模型、对象中心关系场、persistent anchors、以及自回归生成技术。 使用 InterAct HOI 序列、TRUMANS 与 LINGO 室内场景作为原始素材，构建了包含 13,910 条序列、总时长 24 小时的 InterWeave 数据集。 与 LINGO、CHOIS、InfBaGel、HOSIG、HOIFHLI 等基线对比，InterWeave 在任务成功率（90.67%）和接触质量（接触覆盖率提升、碰撞减少）方面均显著优于其他方法。 局限在于仅关注几何有效性，缺乏语义场景兼容性；细化阶段无法纠正 Stage‑I 大规模轨迹误差，未来需引入全局规划和语义约束。

---

## 91. Fit2Mix: Zero-Shot Time Series Forecasting with 2k Parameters

**arXiv ID:** 2612.04974 | [PDF](https://arxiv.org/pdf/2612.04974v1)

**作者:** Xiang Ao `[一作]` (Institute of Computing Technology, CAS), Jianfeng Zhan `[通讯]` (Institute of Computing Technology, CAS)

**关键词:** `Machine Learning` `Time Series` `Sequential` `Benchmark`

设计并实现了一种极小参数（仅 2.4K）的零样本时间序列预测框架 Fit2Mix，利用在线局部拟合与少量共享读出网络完成预测。 将局部动力学外推与历史可靠性匹配解耦，使用仅 2.4K 共享参数的层次读出，并通过多源历史回测、双银行融合实现跨域零样本性能。 基于贝叶斯决策分解的结构化候选生成、周期/趋势/残差的在线统计拟合、FFT 频谱周期发现、滚动多源回测、层次化权重读取（三分支 + 上下文门）以及双银行（短期与长史）有限窗口融合。 在 28 任务 LTSF（ETT、Electricity、Traffic、Weather 等）与 97 任务 GIFT‑Eval（跨领域分钟到年频率）上进行评估，合计 125 个零样本任务。 与 2.5M–120M 大模型以及轻量级 Super‑Linear/ROSE 对比；Fit2Mix 在 125 任务上取得与 28M–200M 模型相当甚至更优，参数压缩 3–5 个数量级，单请求 CPU 延迟≈66.8 ms，内存≈57 MiB，nMASE 仅为 0.7718。 对极少周期（N=2）性能下降，无法处理突发结构破裂或未见模式，单变量预测、仅点估计，且未建模跨通道协同。

---

## 92. JPT-Pruner: Joint Patch-Token Pruning for Vision-Language-Action Models

**arXiv ID:** 2612.05108 | [PDF](https://arxiv.org/pdf/2612.05108v1)

**作者:** Zhengxin Li `[一作]` (Shandong University), Jinglin Zhang `[通讯]` (Shandong University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Multimodality`

提出JPT‑Pruner，一种无需训练、可同时对视觉编码前的patch和编码后LLM前的token进行独立保留预算裁剪的框架； 创新点在于：①利用前一次LLM注意力图完成缺失重要性分数；②通过图像/特征空间的跨观测匹配预测当前重要性；③结合Gumbel‑Top‑K采样与腕部视角边缘增强，实现高效且任务感知的裁剪； 采用的技术包括：视觉编码器(VE)与大语言模型(LLM)的注意力图、注意力滚动、SSIM与余弦相似度匹配、Gumbel‑Top‑K采样、卷积与高斯平滑的边缘检测、以及实时缓存刷新机制； 使用的数据集与平台：LIBERO四大任务套件（Spatial, Object, Goal, Long）中的π_0.5模型；OpenVLA‑OFT模型；以及在FACTORY xArm 850机器人上基于RGB摄像头的实物实验； 与多种裁剪基线（Random, Uniform, FastV, ToMe, SparseVLM, DivPrune, VLA‑Pruner, SAFE‑Pruner）对比，JPT‑Pruner（token‑only）在保留128或96 token时实现≥97%成功率，FLOPs削减≈51.7%；patch‑only在降低VE计算上最优，联合模式在计算与性能之间取得平衡；在实机实验中，FLOPs削减≈60%，推理延迟下降≈35%，成功率保持≥98%； 局限性包括：对跨观测匹配与缓存刷新频率高度敏感；在目标快速移动或视角剧烈变化时，预测误差会导致性能下降；极度裁剪patch时会丢失关键信息，导致成功率显著下降；目前仅验证在LIBERO与OpenVLA‑OFT两类VLA模型，未覆盖更大规模或更异构的任务。

---

## 93. dfArena: An Empirical Study of Coding Agent Behavior in DataFrame Programming

**arXiv ID:** 2612.04701 | [PDF](https://arxiv.org/pdf/2612.04701v1)

**作者:** Weizheng Lu `[一作]` (Renmin University of China), Yueguo Chen `[通讯]` (Renmin University of China)

**关键词:** `Databases` `AI Code Assistant` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Tabular`

构建了dfArena评估框架，对编码代理在多种DataFrame后端上的自然语言驱动编程与工作流迁移进行系统评测； 首次将多源真实工作负载（DAB、PrepBench、PandasBench）整合为统一评测集，探讨需求澄清、后端差异与模型/代理选择对正确率和成本的影响； 使用多模态LLM（GPT‑6 Astra、GPT‑6.1 Sol、GPT‑5.5、Kimi K3、GLM‑5.3）配合Codex与OpenCode代理，执行Python程序并在Docker中对pandas、Polars、PySpark、Ibis四个后端进行跑通； 利用来自DataAgentBench（104题）、PrepBench（295题）和PandasBench（73题）的真实任务，涵盖多数据库、文本处理、数据清洗和探索性分析等场景； 通过对比Direct、Clarified、Interactive三种交互模式以及代码转译与语义重建两种迁移策略，使用任务输出验证（准确率、错误分析、交互问答质量）进行比较，发现最强模型在已澄清需求下跨后端正确率可达~80%，但仍受需求理解和澄清质量影响； 局限包括：评测受限于现有LLM成本与可访问性；交互模型依赖人工/AI模拟回答，实际用户交互差异可能更大；后端差异虽被覆盖但仅限于四种系统，无法涵盖所有分布式或自定义DataFrame实现；

---

## 94. "Alongside us and not against us": Scientists on How Scientific AI Agents Can be Developed Responsibly

**arXiv ID:** 2612.04648 | [PDF](https://arxiv.org/pdf/2612.04648v1)

**作者:** Malia Morgan `[一作]` (Allen Institute for AI), Maarten Sap `[通讯]` (Allen Institute for AI)

**关键词:** `Human-Computer Interaction` `Agentic AI` `Text`

对17名自然、应用和社会科学研究者进行半结构化访谈，探讨他们对AI代理在科研中负责任发展与使用的看法与实践。 首次从跨学科视角系统梳理科研人员对AI代理的使用习惯、风险认知与未来期望，提出基于科研社区参与的责任评估与信任构建建议。 采用访谈、三阶段编码（开放编码、封闭编码、轴向编码）与主题分析等定性研究方法，对访谈文本进行编码和归纳。 访谈样本为17名美国本土科研人员，涵盖自然科学、应用科学与社会科学，按学科、经验、性别等维度保持多样性。 本研究不涉及模型性能对比，主要通过归纳主题与案例呈现访谈结果，展示AI代理在科研中的正负面影响与实践差异。 研究样本限于美国，采用便利抽样，缺乏国际与多元社会群体代表；访谈为线上视频，可能忽视参与者真实情境；样本规模相对较小，结论难以外推。

---

## 95. Hybrid-Recast: Converting Qwen3 to a GQA-Mamba2 Hybrid

**arXiv ID:** 2612.04818 | [PDF](https://arxiv.org/pdf/2612.04818v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 96. Generative Multi-Label Image Classification Using a Fixed-Routing Mixture of Experts

**arXiv ID:** 2612.05171 | [PDF](https://arxiv.org/pdf/2612.05171v1)

**作者:** Heng Tian `[一作]` `[通讯]` (East China University of Science and Technology), Heng Tian (East China University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Mixture of Experts` `Image`

提出一种固定路由的混合专家（FR‑MoE）框架，用于多标签图像分类，直接在Transformer解码器中替换FFN层，并通过预先划分专家来显式建模标签共现关系。 创新点在于：①在训练前使用谱聚类根据标签共现矩阵确定专家映射，消除动态路由的不稳定性和额外的负载均衡损失；②引入共享专家与专用专家的混合结构；③通过可学习的专家融合权重提升性能。 技术手段包括：Transformer encoder‑decoder结构、固定路由Mixture‑of‑Experts、SwiGLU激活的专家网络、谱聚类（谱嵌入 + K‑means）、教师强制与交叉熵训练、集成的集体评估指标（MIoU、MP、MR）。 使用四个主流多标签基准数据集：VOC 2007、COCO、NUS‑WIDE、VG500，涵盖从 20 到 500 个类别。 与多种基线（ViT、Swin‑T、IDA、Query2Label、ML‑Decoder、GKGNet 等）进行对比。FR‑MoE 在所有数据集上获得最高或最接近最高的 MIoU，分别提升 VOC +2.3%、COCO +2.2%、NUS‑WIDE +2.1% 及 VG500 +2.7%，同时保持较好的 precision‑recall 平衡。 局限性包括：①固定路由不具备自适应性，可能在标签分布变化时表现不佳；②专家划分依赖预先统计的共现矩阵，对稀疏标签或少样本标签可能不理想；③在极大标签空间或极高并行度下，固定路由的专家激活仍可能出现负载不均衡。

---

## 97. What Aggregated Hyperlink Networks Hide: Recurring Reference Bundles in a 2013-2017 Reddit Archive

**arXiv ID:** 2612.05219 | [PDF](https://arxiv.org/pdf/2612.05219v1)

**作者:** Pengjia Cui `[一作]` `[通讯]` (University of California San Diego), Pengjia Cui (University of California San Diego)

**关键词:** `Social and Information Networks` `Graph`

本文利用2013-2017年Reddit body‑link数据，以帖子为单元构建目标组合（bundle），并考察其重复性与时序分布。 创新点在于将聚合的源‑目标网络拆解为帖子级组合，采用固定边际随机化与完整集合重排等参考模型，量化跨帖子组合重复与跨集合重复，并揭示完整集合重复占主导。 使用的技术包括固定边际随机化（Markov链 Monte Carlo）、完整集合重排、时间窗口约束重分配、对数似然与跨度统计等度量。 数据集为Stanford SNAP 2013-2017 Reddit body‑link文件（共259,092条目，259,092个帖子）。 与多种随机参考模型比较后发现，重复组合出现次数显著高于期望（+271.54次），完整集合重复占87.55%；在源等权权重下，观察到的时间跨度比随机参考短0.01666，显示重复高度集中。 局限在于仅分析公开引用记录，未能揭示传播机制；数据为Snapshot且缺乏作者与传播信息，难以推广至2021后Reddit平台的变化。

---

## 98. EgoWearGen: Egocentric Video Generation for Diverse Wearable Cameras from Third-Person Videos

**arXiv ID:** 2612.05088 | [PDF](https://arxiv.org/pdf/2612.05088v1)

**作者:** Gen Li `[一作]` (ETH Zurich), Javier Romero `[通讯]` (Meta)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Transformer` `Diffusion model` `Mixture of Experts` `Video` `Point Cloud`

从第三人称视频生成多种可穿戴摄像机（头部、自拍、胸部、手腕等）视角的第一人称视频 创新点在于：①使用跨视角预测嵌入（CVPE）在特征空间预测目标视角的稠密语义；②显式利用Plücker嵌入编码摄像机姿态；③结合噪声相关的混合专家扩散模型实现从粗略布局到细节的分阶段生成；④学习无标注的佩戴者头部轨迹，从普通第三人称视频自动推断所有六个摄像机轨迹 技术主要包括：稀疏点云渲染、DINOv3特征编码、Transformer解码器实现CVPE、混合专家扩散（DiT）与噪声门控、Plücker射线映射、PromptHMR+ViT的姿态回归网络 使用了官方 Ego-Exo4D 数据集（真实头部摄像机）以及自建的合成多摄像机数据集（每个序列配有四个第三人称视角和多种身体挂载摄像机） 与 EgoX、Grounded‑Exo2Ego 进行对比，EgoWearGen 在 PSNR、LPIPS、FVD、对象覆盖率、相机旋转误差、位移误差等指标均优于两者，尤其在相机控制和对象一致性上显著提升 局限性包括：手腕视角训练缺乏手物交互样本；所有训练中的第三人称摄像机均为静止，无法处理移动摄像机；当前模型尚未支持手部与物体交互的生成与政策学习

---

## 99. EgoPVA: When and Where Must We Look? Benchmarking Precise Visual Attention on Egocentric AI Glasses

**arXiv ID:** 2612.04747 | [PDF](https://arxiv.org/pdf/2612.04747v1)

**作者:** Yuhong Zhang `[一作]` (University of California San Diego), Tzyy-Ping Jung `[通讯]` (University of California San Diego)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Vision Language Model` `Large Language Model` `Video` `Multimodality` `Time Series` `Benchmark`

本研究提出了一个新的“精确视觉注意事件”数据集与基准，收集了同步的第一人称视频、IMU、注视、EEG等多模态数据，并通过轻量级行为检测器与视觉语言模型（VLM）相结合的两阶段管道对事件进行验证与目标定位，同时还探讨了利用这些事件进行隐式眼动校准和基于EEG的精确注意检测。 创新点包括：①首次定义并标注“精确视觉注意事件”这一任务级时间区间；②构建包含220条记录、23.9小时的多模态数据集，涵盖脚本化与日常情境；③提出轻量级行为检测器与VLM验证的高效两阶段框架，显著降低VLM计算成本；④将事件用作隐式眼动校准的伪标定点；⑤基于EEG实现对精确视觉需求的检测。 技术手段包括：Meta Project Aria AI眼镜采集RGB、注视、IMU；移动EEG（AFz、Fp2）记录；基于IMU、注视和手势融合的行为检测器；视觉语言模型（如Qwen3系列、Claude、OpenAI GPT）用于事件验证与目标定位；LoRA微调实现模型性能提升；隐式眼动校准模型与EEG基线回归模型。 数据集为作者自制的脚本化实验数据（77条记录，23.9h）与从AEA公开数据提取的143条记录（7.6h），共220条记录；每条记录配备同步视频、IMU、注视、EEG（部分记录）。 在事件验证任务中，未训练的零样本模型F1仅为70%以下，Qwen3.8-Max达到91% F1；通过LoRA微调后，Qwen3.5-4B与Qwen3-VL-8B的F1提升至90%以上。目标定位任务中，零样本模型5%以内准确率低于30%，微调后Qwen3-VL-8B实现71%目标点在5%图像宽度内，误差中位数仅1%。EEG分类任务中，EEGNet与SVM在留一人交叉验证下分别取得约75%–80%的宏F1。 局限性包括：①事件定义仍依赖脚本化场景，日常场景中人类注释一致性低；②对EEG的使用受制于移动EEG信号质量与运动伪影；③行为检测器对目标定位仍需VLM验证，整体推理仍存在时延；④数据规模与多样性有限，未覆盖高速或体育等高动态场景；⑤隐式校准的泛化性与长期稳定性待进一步验证。

---

## 100. US Triage Bench: Models Answer the Question Asked and Miss the One That Matters

**arXiv ID:** 2612.04587 | [PDF](https://arxiv.org/pdf/2612.04587v1)

**作者:** Mai Shimada `[一作]` (Mozu Health), Dorian Alexander `[通讯]` (UT Health Houston)

**关键词:** `Computation and Language` `Benchmark` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data`

构建了一个对话式急诊分诊基准，用来评估大型语言模型在与模拟患者进行多轮交互时，是否能先行提问、获取关键信息，然后给出安全且合适的护理建议。 创新点：①将决定性事实隐藏在模型提问之后，逼迫模型主动探询；②设计三层评分（提问过程、是否安全、是否遗漏关键信息），避免模型通过少问就获得高分；③引入病情恶化、患者反驳和可等待/需当天护理两类病例，提升真实场景复杂度；④在三种系统提示（无提示、通用提示、分诊指令）下进行系统对比，揭示提示对模型行为的影响。 技术：使用Claude Haiku 5.5作为患者模型并负责问题分类；多轮对话框架；模型输出可为自由文本或JSON结构；自动化读者和判断器读取模型建议；Bootstrap 置信区间；对比六大模型（Anthropic、OpenAI、Google、Meta）在不同提示下的表现。 数据集：私有的 n.cases（约250例）覆盖腹痛、胸痛、头痛、呼吸困难四种主诉，包含隐藏事实、事件、反驳以及“可等待”或“需当天护理”标签；所有案例均由两位急诊医师独立审阅并制定答案键。 比较方法：在无提示、通用提示、分诊指令三种系统提示下评估模型通过率、误诊率、预警率，并与固定策略（always 911 / always ED）对照。性能：GPT‑6 Astra 无提示通过率 65%（CI 54–76%），在指令提示下提升至 76%；Claude Sonnet 5.5 无提示 49% 提升至 92%；Claude Opus 5.5、Gemini 4 Carbon、Muse Wonder 1.0 等模型亦呈显著提升，但总体仍有 40–50% 的对话被判定为不安全。 局限性：①模拟患者可能无法完全复制真实用户的描述与交流方式；②案例仅为英文、聚焦美国医疗体系，结果不易推广至其他语言或地区；③评审来自有限地点，可能导致急诊级别评判偏差；④评估基准未覆盖所有急诊级别的细分与诊断细节；⑤模型读者与判定器的自动化判断可能引入误差；⑥数据集私有，无法公开复现。

---

## 101. DLL: Deep Latent Learning via Layer-Wise Latent Supervision

**arXiv ID:** 2612.05195 | [PDF](https://arxiv.org/pdf/2612.05195v1)

**作者:** Hengda Bao `[一作]`, Lei Gao `[通讯]` (SF Express)

**关键词:** `Machine Learning` `Classification` `Time Series` `Representation Learning` `Transformer` `Auto Encoder` `Image` `Tabular`

提出 Deep Latent Learning (DLL)，在自回归模型中同时监督可观测目标和每层深层潜在表示，结合自净化模块避免表示崩塌。 创新点在于将层级潜在监督与自净化机制结合，既保留可观测目标的细粒度学习，又捕捉深层语义上下文，显著提升多域任务性能。 使用自回归预测、层级潜在监督、stop‑gradient、线性/MLP 预测器和自净化模块，配合负余弦相似度或交叉熵损失。 在 ImageNet‑1K、TableBench、CTI‑MCQ/RCM、GIFT‑Eval、Chronos、TSlib、Toto‑2.0、TimesFM 等多种数据集上进行实验。 与 MAE、DINO、NEPA、JEPA 等基线模型在图像分类、表格推理、网络安全问答、时序预测等任务中对比，DLL 在 ImageNet 分类上提高 1–2% 以上精度，表格推理 0.8% 以上分数，时序预测 MASE/CRPS 减少 0.5% 以上，且无推理时额外开销。 限制在于使用轻量化 MLP 作为辅助模块，未探索更复杂的注意力模块；层级监督权重固定，未针对不同层的动态重要性进行优化；对深层表达的非均匀性和潜在崩塌机制的理论分析仍待深入。

---

## 102. Distributional Estimation of 3D Object Orientation

**arXiv ID:** 2612.05063 | [PDF](https://arxiv.org/pdf/2612.05063v1)

**作者:** Minjoon Kim `[一作]` (Pohang University of Science and Technology), Minsu Cho `[通讯]` (Pohang University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Mesh`

提出一种 SO(3) 等变的分布式方向估计框架，直接输出在 SO(3) 上的连续多模态分布，从而自然处理对称导致的方向歧义。 创新点在于：①把目标视为整个对称轨道的分布，消除对对称组的硬编码；②使用截断的 Wigner‑D 级数频谱表示可近似任意分布；③利用自动几何对称性标注实现无手工标签的轨道监督。 采用 Vector Neurons 骨干 + e3nn 等变网络实现 SO(3) 等变；使用 Wigner‑D 级数展开、热核平滑、Newton‑Raphson 峰值搜索、等变一致性正则等技术。 在 ShapeNet（airplane、car、chair、table、lamp、cellphone）数据集上进行训练与评估。 与 CHOIR、Octahedral-quotient 等基线对比，单通道推断即使不做测试时旋转增强，也在所有类别上超越之前的 SOTA，且在 12 倍更低的延迟下达到 50‑投票 TTA 的精度。 局限包括：对称标签仅覆盖 C_n、D_n（n≤6）且缺乏多面体对称；对连续对称近似离散化；输出可能出现负侧瓣；未处理部分观测、非等权模式；仅按类训练，未验证统一跨类别模型。

---

## 103. Re-Grading Prompt-Injection Benchmarks by Replay: Check Defects, Grader Choice, and the Decisions Built on Them

**arXiv ID:** 2612.04580 | [PDF](https://arxiv.org/pdf/2612.04580v1)

**作者:** Jie Pan `[一作]`, Weicheng Wang `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

重新回放 AgentDojo 与 AgentDyn 的实验日志，评估安全判定（state、tool‑call、LLM judge 等）的准确性，并检验其对防御选择与模型安全排名的影响。 创新性地构建了六层判定梯度，独立编写攻击意图规范并与原生检查对比，同时系统地评估不同判定器对决策稳定性的脆弱性，填补了以往仅以原生检查为基准的盲点。 采用模拟器回放、手工编写的判定函数、LLM 判定器、统计检验（McNemar、permutation、bootstrap）等技术，对日志进行重现、评估与比较。 使用 AgentDojo 与 AgentDyn 发布的任务、攻击目标与模型运行日志作为数据集，涵盖多种防御与模型配置。 通过对比各判定器的攻击成功率、决策变化以及显著性检验，发现大部分决策对判定器的选择不敏感；工具调用判定显著提升成功率但未改变赢家；LLM judge 在控制下偶尔会颠倒防御优先级。 局限性包括：规范与判定均基于语言模型判断，缺乏人工标注；回放依赖模拟器的确定性，缺失工具导致未知案例；LLM 判定器规模有限、部分未通过控制；未对更大规模模型或真实环境进行验证。

---

## 104. Constant-Factor Hardness of Treewidth and Related Parameters

**arXiv ID:** 2612.04558 | [PDF](https://arxiv.org/pdf/2612.04558v1)

**作者:** Édouard Bonnet `[一作]` `[通讯]` (CNRS), Édouard Bonnet (CNRS)

**关键词:** `Computational Complexity` `Graph`

本文证明：在立方双边图上，几乎所有宽度参数（树宽、路径宽、树深度、切宽、团宽度、秩宽、MIM宽度、SIM宽度、最小线性排列、最小双分割等）在任何常数逼近上都是不可求解的。 创新点在于：1）使用 Uniform Sparsest Cut 的强硬度结果，构造一次性归约；2）通过 Cartesian 乘积与重加权实现“深度-宽度”对比；3）在立方双边图上实现硬实例，扩展到多种宽度参数；4）提供了从切宽到树宽、路径宽、树深度等参数的通用桥接。 主要技术：1）Uniform Sparsest Cut 的重加权与边权控制；2）Cartesian 指数幂与坐标分割的递归树构造；3）构造子立方双边 expander 并插入顶点复制以实现简单无权图；4）利用树分解、树剖分、路径分解等结构把硬度从一个参数转移到所有参数。 本文并未使用任何公开数据集，而是完全基于理论构造的硬实例（从 3-CNF 公式转到 Uniform Sparsest Cut，再到立方双边图）。 方法比较：与现有仅针对树宽、路径宽等单一参数的硬度结果相比，本文一次性提供了对十余种宽度参数的常数因子逼近不可行性；性能表现为“任何常数 r>1”均可得到 r‑逼近不可行，完全是理论性的下界。 局限性：1）结果依赖于 Uniform Sparsest Cut 的假设，若该假设被破解，结论不再成立；2）仅适用于立方双边图，无法直接推广到一般图；3）并未给出任何近似算法的上界，仅提供下界；4）硬实例的规模指数级增长，实际构造难度大。

---

## 105. HiDi: Long-Horizon World Model Pretraining in High-Dimensional Semantic Space

**arXiv ID:** 2612.04834 | [PDF](https://arxiv.org/pdf/2612.04834v1)

**作者:** Mirlan Karimov `[一作]` (ETH Zurich), Marc Pollefeys `[通讯]` (ETH Zurich)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Generation` `Representation Learning` `Transformer` `World Model` `Flow-based Model` `Video` `Image`

设计并训练了 HiDi，一种使用冻结 DINOv2-B 768 维特征空间的流匹配 Transformer，能够在无压缩特征空间中自回归生成长时程驾驶视频，仅使用单一预测器。 证明在高维语义特征空间直接进行长时程视频生成是可行的，并通过分块预测、自动回归微调和自回归 roll‑out fine‑tuning 等方法显著降低误差累积，同时保持语义结构并提升下游任务性能。 使用流匹配 Transformer（LightningDiT）、3D axial RoPE、冻结 DINOv2‑B 编码器的多层聚合特征、ViT‑XL 解码器、流匹配训练与 Euler 采样，并结合自回归 roll‑out fine‑tuning。 训练集为 Orbis2 公开部分（约 3418 小时，包含 BDD100K、OpenDV、PhysicalAI‑AV），评估集包括四个 800 片段的 BDD、nuPlan、nuPlan‑turns、nuScenes；另外使用 Cityscapes 与 KITTI 进行线性探测。 与 Vista、Epona、Cosmos、Orbis 及 Orbis2 在同一评估协议下对比，使用无条件 FVD（6s、16s）评估视频质量；HiDi 在预训练阶段与 Orbis2 相当，self‑rollout fine‑tuning 后在四个评测集上 FVD 均优于 Orbis2；生成速度 2.1×快，参数量 0.45B，仅 0.51B 的 Orbis2；线性探测 mIoU 61.6（相对 Orbis2 的 55.0）和深度 RMSE 3.67（低于 4.16）。 仅完成视频预训练，未加入动作条件或闭环评估；评估仅基于 FVD，可能不足以反映长时程语义和物理一致性；自回归模型仍受曝光偏差影响；仅在公开数据集上验证，未充分检验鲁棒性。

---

## 106. A Game-Integrated On-Device Gaming Assistant

**arXiv ID:** 2612.04595 | [PDF](https://arxiv.org/pdf/2612.04595v1)

**作者:** Dominik Jeurissen `[一作]` (Queen Mary University of London), Duygu Çakmak `[通讯]` (Creative Assembly)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Recommendation System` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Tabular`

提出并实现了一个集成在游戏引擎内的本地LLM游戏助手，利用工具调用循环检索游戏静态知识和动态状态，支持多步推理与多轮对话。 创新点包括：①将游戏内部状态与开发者文档直接集成到检索增强生成中；②采用小型本地LLM的代理式工具调用循环；③通过预处理、分块和知识图扩展实现高效检索；④精细化参考解析与迭代精炼提升答案质量。 使用技术包括：Qwen3-8B量化模型、RAG（BM25 + 语义向量 + 知识图扩展）、游戏状态查询工具、代理循环、聊天模板、LLM-as-a-judge。 数据集为游戏《<游戏名>》的运行时数据库（单位、技术树、建筑等）以及336道测试问题，按游戏帮助、知识、多轮、状态、禁用等类别划分。 通过消融实验对比不同配置（无预处理、无分块、仅词典检索、仅语义检索、无代理循环、无聊天模板等），使用LLM评判评分，Full System平均得分3.42/5，明显优于各消融配置，尤其在游戏帮助和多轮对话上提升显著。 局限性包括：对游戏状态类问题仍表现较差；检索精度与拒绝策略之间存在权衡，易因相关文档误导导致幻觉；未实现长时记忆和更大模型的进一步验证。

---

## 107. SemMV: Materialized Views for Semantic Query Processing over Evolving Data

**arXiv ID:** 2612.05260 | [PDF](https://arxiv.org/pdf/2612.05260v1)

**作者:** Wanting Li `[一作]` (National University of Singapore), Wenqi Jiang `[通讯]` (National University of Singapore)

**关键词:** `Databases` `Retrieval` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本论文提出 SemMV 系统，通过把自然语言谓词的判定结果材料化为视图，利用视图间的谓词关系来重用 LLM 计算，并在数据演化时维护视图，从而降低语义查询的 LLM 调用次数与查询延迟。 创新点包括：① 采用保守的谓词关系验证器，避免错误重用；② 通过两侧扫描（two‑sided scan）在视图决定不了的行上智能裁剪 LLM 调用；③ 设计可配置的维护策略（惰性、急切与历史驱动）来平衡刷新成本与查询等待；④ 将上述技术组合成完整的语义查询引擎，显著提升效率。 核心技术包括：自然语言推理 LLM（Llama‑3.3‑70B‑Instruct）与轻量级代理模型（Qwen3‑Reranker‑4B、BGE‑large‑en‑v1.5）；谓词关系判定与对抗式验证；两侧扫描算法（排序、分割、停止规则）；增量视图刷新与历史驱动的维护决策。 使用了 5 个真实数据集：Amazon Reviews、PubMed、Stack Exchange Questions、Stack Exchange Answers 与 Stack Exchange Comments，涵盖 3,180、3,000、3,000、3,339 与 7,317 行文本，构成十条工作负载轨迹（包括查询与写入交替）。 与完整重新执行（Full‑Table Fresh）以及 SemViews、SemWeave、SemReuse 等现有重用系统进行对比。SemMV 在十条轨迹上平均减少 57% 的 LLM 调用、40% 的平均查询延迟，并且召回率和精准率与完整执行相差不超过 0.5%。在每类谓词关系下，SemMV 的调用成本降低率分别为 99.8%、79%、56% 与 31%。 局限性包括：① 谓词关系验证依赖 LLM，误判仍可能导致重用丢失；② 两侧扫描在高误差率情况下可能需要额外的 LLM 调用；③ 目前仅支持语义过滤操作，未覆盖语义连接、映射等更复杂算子；④ 对频繁写入的工作负载，维护策略仍可能导致刷新成本高或查询等待；⑤ 需要在 GPU 集群上运行，资源成本较高。

---

## 108. When LLMs Speak for Groups: Demographic Misrepresentation in Synthetic Survey Responses

**arXiv ID:** 2612.04885 | [PDF](https://arxiv.org/pdf/2612.04885v1)

**作者:** Martin Lukk `[一作]` (University of Toronto), Matt Ratto `[通讯]` (University of Toronto)

**关键词:** `Computation and Language` `Data Synthesis` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular`

评估大型语言模型在以人口群体身份提示时对美国与加拿大十份高质量调查问卷中七个主题问题的回答代表性。 首次系统量化不同模型对群体差异的压缩、夸大与误差，揭示被低估群体（低教育、低收入、非工作及少数族裔）的代表性缺陷。 使用Persona Prompting、归一化地球移动距离（EMD）、Population Fidelity框架下的差异大小A与秩相关ρ等统计技术。 十份美国与加拿大调查（NHIS、CCHS、PIAAC、NCVS、GSS、CSES、CPS、CIUS、WVS‑7）共60道问题的加权回答。 通过与调查加权答案的四项指标（平均答案、群体准确度、差异大小A、秩相关ρ）进行对比，模型平均准确率约0.75–0.85，但在压缩或夸大群体差异方面表现不佳。 仅评估三大模型，缺乏对训练数据与安全约束因果关系的分析；仅在问卷情境下评估，未检验实际决策中的潜在损害；提示设计与温度设置可能影响结果。

---

## 109. PTMO: Enable Neural Network for Elastic Matryoshka Inference at Low-Cost

**arXiv ID:** 2612.05351 | [PDF](https://arxiv.org/pdf/2612.05351v1)

**作者:** Tianyi Chen `[一作]` (Meta AI), Luke Simon `[通讯]` (Meta AI)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Large Language Model` `Diffusion model` `Image` `Text` `Multimodality`

提出一种训练‑free 的 Post‑Training Matryoshka Optimization (PTMO)，将已训练好的 DNN 重排为可在不同预算下切换的 Matryoshka 结构，兼容 CNN、Transformer、LLM 与 diffusion 语言模型。 创新点：① 定义最小可置换组（MPIG），确保跨层置换/正交变换功能不变；② 组成神经激活 (CNA)，在 MPIG 内通过下游贡献度（或 PCA）排序/旋转重要单元；③ 预算编排 (BO)，对各 MPIG 采用贪心分配实现异构宽度并保持嵌套；④ PTMO 亦可作为 Matryoshka‑aware‑training（MAT）的高质量初始化。 技术方法：Permutation‑Invariant Group Partition、Composed Neuron Activation（重要性排序与 PCA 旋转）、Budget Orchestration（贪心宽度分配）、可选的 MAT fine‑tuning；实现无额外梯度训练，仅需少量校准集。 使用的数据集与任务包括：ImageNet、CIFAR‑10、COCO 图文检索、Amazon Beauty 推荐、PE‑Core‑G/L 视觉‑语言模型、Qwen3 LLM 在 CrowS‑Pairs、SQuAD、常识基准（BoolQ、PIQA 等）以及 Diffusion‑GR2 生成推荐，覆盖多种模型规模与架构。 对比方法：Native Matryoshka (仅切前缀)、标准 MAT、以及 PTMO 直接转换。实验显示：在 90% 预算下，PTMO 能保持或略超原始准确率；在 75% 预算下保持 95% 以上；在 50% 及更低预算下显著优于 Native Matryoshka，提升 8–15% 以上；在 MAT 训练中，PTMO 初始化可使收敛速度提升约 60–70%，同等步骤下准确率提升 2–5%。 局限性：① 对极低预算（<30%）仍需 MAT 进一步恢复；② 需要少量校准样本，若校准集不足可能影响排序质量；③ 只适用于可按 MPIG 形式分组的结构，对某些特殊网络或非标准分支可能不适用；④ 预算编排仍以 FLOPs/内存为主，真实硬件加速受 GPU/TPU 固定内核对齐限制。

---

## 110. Which Read Supplied That Reply? Auditing Shared and Cached MCP Work

**arXiv ID:** 2612.04590 | [PDF](https://arxiv.org/pdf/2612.04590v1)

**作者:** Jie Pan `[一作]`, Weicheng Wang `[通讯]`

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Safty and Privacy` `Computational Efficiency` `Benchmark`

本文通过对 Model Context Protocol (MCP) 的实测与记录，研究如何将一个工具回复与产生该回复的实际物理工作关联起来，从而回答审计问题：哪一次请求导致了读操作、哪些请求收到了结果、缓存命中的具体来源等。 创新点在于：①将审计问题正式化为可验证的四种角色（发起者、执行者、接收者、缓存填充）；②系统评估现有 MCP 生态（FastMCP、Academic Tools、Flowcept、Cromwell）在不同记录边界下能否回答这些问题；③给出记录保留（完整 trace、仅名称、闭包）与审计答案的成本/收益对比；④提出基于写入历史或生产者引用的完整性推断方法。 使用的技术包括：OpenTelemetry（OTel）分布式追踪、Tracee 体系内核事件采集、FastMCP 代理与缓存中间件、Academic Tools MCP 实现、Flowcept 以及 Cromwell 的工作流记录与缓存机制、W3C PROV 数据模型、JSON‑RPC、Linux syscalls 追踪。 使用的数据集为：10 次 Fresh FastMCP 运行（共 20 次成功回复）；4 次 Academic Tools stdio 运行（共 24 次成功回复）；6 次 Flowcept 本地槽（共 16 次成功交付）；4 次 Cromwell 本地工作流（共 8 次冷读取 + 4 次命中）；以及一系列控制实验（如提交顺序与提交顺序对比、控制共享读取、写入历史重叠等）。 比较方法：对同一工作实例在不同记录边界（全 trace、仅名称、闭包）下的可识别性进行计数；对 FastMCP 纯回复与完整写入历史的准确性比较；对提交顺序与实际写入顺序的误差分析。性能方面，记录大小在 1.1KB–1.6KB 之间，完整写入历史约 381 字节；闭包视图在保持全部路径的同时平均比全 trace 省约 85 字节。 限制：仅覆盖只读、合成输入的工作；样本量有限（如 10 次 FastMCP 运行、4 次 Academic Tools 运行）；未评估缓存失效、并发冲突、不同协议层的覆盖率；对恶意或不可信追踪的鲁棒性未作实验；记录与物理事件的匹配精度受同名操作的多重打开限制。

---

## 111. Second-Order Detectability of Local Channel Perturbations with Random Codebooks

**arXiv ID:** 2612.05113 | [PDF](https://arxiv.org/pdf/2612.05113v1)

**作者:** Long Chen `[一作]`, Daming Cao `[通讯]`

**关键词:** `Information Theory`

本文研究在相同随机码本下，对完整支持有限字母离散无记忆信道与其n⁻¹/²阶局部扰动的输出混合物的总变距离，并给出了在二阶码本尺度下的精确极限； 创新点在于首次解析出该检测距离在二阶窗口的高斯极限F(ε)=T(ε)+D(ε)，并将低信息密度贡献与高信息密度贡献分离；通过加权一次性界、软覆盖和集中证明，展示了扰动方向如何决定检测转移曲线； 使用的技术包括信息密度与扰动得分的联合高斯近似、CLT与条件正态逼近、加权一次性界、软覆盖与解码错误指数、McDiarmid不等式实现集中、以及对三种权重函数（硬分区、裁剪、后验型）的精细分析； 论文为理论研究，未使用任何实际数据集； 通过与固定码本率下的两种极限基准（可恢复码本与软覆盖边缘）对比，证明在二阶窗口内检测距离在0≤ε≤1范围内严格单调递减，且在端点回到相应基准成本； 局限性包括需假设信道全支持、扰动仅为O(n⁻¹/²)阶、信息方差V>0、且仅适用于有限字母离散信道；对连续或高阶扰动、非全支持信道的推广尚未给出。

---

## 112. SuperSIM+: Benchmarking Stochastic-Computing Neural Networks Based on Superconducting Josephson Devices

**arXiv ID:** 2612.04988 | [PDF](https://arxiv.org/pdf/2612.04988v1)

**作者:** Yunpeng Yao `[一作]` (Kyushu University), Olivia Chen `[通讯]` (Kyushu University)

**关键词:** `Emerging Technologies` `Benchmark` `Image` `Physics Related`

开发了 SuperSIM+ 框架，用于快速交叉层评估超导 Josephson 电路实现的随机计算神经网络（SCNN）的精度与硬件指标。 通过将实验测量和 SPICE 仿真结果注入噪声模型，实现了对 SNG、概率乘法和 FSM 激活的硬件感知建模，并在不进行位级仿真的前提下保持高精度。 采用超导 AQFP/SFQ 逻辑、概率数发生器、交叉电阻阵列、有限状态机激活等技术，并结合噪声注入与参数化映射。 在 MNIST 和 CIFAR‑10 数据集上验证 LeNet‑5、VGG‑8 和 DenseNet‑40 三种网络。 与直接位级模拟比较，速度提升达 442×，平均精度误差 1.8%；与其他 CMOS/超导加速器对比，SCNN 在吞吐量上显著优于大多数方案，但能效略低，且在制冷功耗方面存在差距。 局限性包括未考虑制冷功耗、交叉电阻阵列读写动态及互连路由等硬件细节，且噪声模型仅覆盖特定电路元件，难以泛化到更复杂架构。

---

## 113. Dual-Channel Human Intervention Learning and Variable Residual Authority for Frozen-VLA Residual RL

**arXiv ID:** 2612.05206 | [PDF](https://arxiv.org/pdf/2612.05206v1)

**作者:** Shohei Kamiguchi `[一作]` (OMRON SINIC X Corporation), Masashi Hamaya `[通讯]` (OMRON SINIC X Corporation)

**关键词:** `Robotics` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Transformer` `Reinforcement Learning` `Vision-Language-Action Model` `Multimodality`

在冻结的视觉-语言-动作（VLA）模型基础上，通过人类干预学习（DC-HIL）和可变残差权限（VRA）实现了对真实机器人抓取、插接和杠杆压扣任务的在线自适应； 创新点在于将人类干预同时用于残差策略监督、预接管时价值修正以及残差权限自适应学习，并将残差权限与熵目标同步； 技术包括基于候选编辑的残差策略、SAC与批量TD更新、PACT式预接管信用分配、以及通过阈值量化学习的残差权限； 数据集为真实机器人抓取、插接和杠杆压扣任务（使用UR5e + RealSense摄像头）以及MuJoCo+Robosuite的虚拟抓取任务； 与冻结VLA、EXPO-FT以及固定权限DC-HIL做对比，DC-HIL+VRA在Cube Pick、Peg Insertion和Lever Press任务中分别提升了约31.4%、60.0%和63.3%的自主成功率； 局限在于仅在单一实验设置下评估，缺乏多次训练、多操作员和更广泛任务的验证，并且缺乏对各模块单独贡献的系统消融分析。

---

## 114. FIRE: Fisher-Inspired Representation Enhancement for Vision-Language Model Adaptation

**arXiv ID:** 2612.04957 | [PDF](https://arxiv.org/pdf/2612.04957v1)

**作者:** Chenhao Ding `[一作]` (University of Tokyo), Yihong Gong `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Domain Adaptation` `Transformer` `Vision Language Model` `Retrieval` `Image` `Text` `Multimodality`

构建冻结的多模态记忆并采用层次检索与一致性约束的校准方法，对 CLIP 进行轻量级下游适配，显著提升基-新类泛化与跨域鲁棒性。 通过 Fisher 诊断揭示模态优化不对称，提出仅需 4D 可调参数的冻结记忆+层次检索+检索一致性驱动的 bounded 校准框架，兼顾精度与泛化。 使用 CLIP 双通道编码器、LLM 生成类别描述、非参数记忆、层次粗细检索、跨模态特征线性调制、检索一致性系数与通道标量调制。 在 11 个公开基-新类基准、ImageNet、EuroSAT、DT、FGVC Aircraft、UCF101 等数据集上进行评测。 与 CoOp、CoCoOp、MMA、APEX、ProLoG、RMAdapter 等方法对比，FIRE 在 Base/Novel/HM、跨数据集、域泛化与少样本任务上均刷新 SOTA，平均提升约 1–2% 以上。 目前仅在 CLIP 图像分类任务验证，未来需扩展至更大规模的多模态语言视觉模型和更广泛的任务。

---

## 115. NLtoInsight: A Multi-Agent Framework for Large Scale Scientific Data Exploration

**arXiv ID:** 2612.04801 | [PDF](https://arxiv.org/pdf/2612.04801v1)

**作者:** Ishrat Jahan Eliza `[一作]` (University of Utah), Valerio Pascucci `[通讯]` (University of Utah)

**关键词:** `Multiagent Systems` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Tabular` `Time Series`

提出NLtoInsight——一种基于多代理的自然语言接口框架，支持非可视化专家在不编写代码的情况下，对海量科学数据（PB级）进行自动化、资源感知的探索与可视化； 创新点包括：①利用数据上下文与经验性成本模型实现多代理协同规划；②构建上下文感知知识库和视觉评估标准（VGER）提升结果可信度；③在LLM层面实现成本预测、时间预算协商和可视化迭代； 核心技术包括：多代理架构、LLM（GPT‑5）与RAG、OpenVisus多分辨率访问、Empirical cost profiling、代码生成与自我反馈、VGER多维度评估、Flask/JS 前端与LangChain 接口； 实验使用四大规模数据集：NASA LLC2160（1.8 PB）、NEX‑GDDP‑CMIP6（11 TB）、Open‑Cell Foam（78 GB）与CHESS TI25NB_22（6 GB）； 与单代理ReAct基线在88个自然语言查询上比较，NLtoInsight完成率78/88、恢复率100%、读取更多数据但洞察有效率76.2%对比56.4%，成本预测更准确；用户研究显示易用性、效能提升显著； 局限性包括：对不同文件格式支持有限（仅IDX/可扩展）、成本预估仍受LLM延迟与经验模型约束、可视化仅静态图形、控制体验不够直观、VGER评估与专家判断仍有偏差、预处理耗时高。

---

## 116. Scaling fMRI Foundation Models with Native-Space Data from Heterogeneous Public Studies

**arXiv ID:** 2612.04367 | [PDF](https://arxiv.org/pdf/2612.04367v1)

**作者:** Xujin Chris Liu `[一作]` (Sophont), Paul Scotti `[通讯]` (Sophont)

**关键词:** `Machine Learning` `Transformer` `Auto Encoder` `Time Series` `Biomedical Data` `Magnetic Resonance Imaging` `Benchmark`

本研究提出了一套极简的fMRI预处理流水线，去除了传统的非线性模板配准步骤，仅保留T1加权影像的偏置校正、SynthSeg分割、rigid配准和一次空间重采样，并在此基础上训练了基于4D ViT的Masked Autoencoder（MAE）fMRI基础模型； 创新点包括：①在大规模公开数据上实现native‑space预训练，避免昂贵的模板配准；②利用极简流水线将大约30,000名受试者的22,373小时fMRI数据高效准备；③展示native‑space预训练与传统MNI‑space预训练在多项任务上表现相近或更优，证明native‑space可作为可行的预训练策略； 技术实现主要包括：4D Vision Transformer (ViT‑L) + MAE 目标；SynthSeg用于灰质掩膜；SynthMorph 进行rigid T1→MNI 及 BOLD→T1 变换；每个体素时间序列进行z‑score标准化与TR到1s的重采样；使用Tube Masking进行patch级遮蔽； 数据集：OpenNeuro 837项研究，共29,678受试者（约30,000人）与22,373小时BOLD；HCP‑YA 880受试者（1,482小时）作为对照；此外在评估时使用Brainmarks benchmark中的7个分类任务（Task21、NSD、AABC age/sex、PPMI、ABIDE、ADHD‑200）； 比较方法：将预训练好的编码器冻结，在Brainmarks的7个任务上进行线性probe评估；与MNI‑space预训练版本（同样数据量）以及已公开模型（Omni‑fMRI、NeuroSTORM、CortexMAE‑V）对比。实验显示：native‑space预训练与MNI‑space相差不大，且在部分任务（Age、NSD、PPMI）上取得更好或相当的准确率；在全OpenNeuro训练下的模型在大多数任务上均与公开模型竞争，甚至在状态解码任务上领先10+个百分点； 局限性：①训练预算固定，模型规模（ViT‑L）相对较小，未探索更大模型与更长训练对性能的提升；②仅采用rigid配准，未能解决不同扫描仪间的非线性差异，导致某些任务的表现受限；③评估使用的MNI‑normalized扫描对native‑space预训练模型是额外挑战，评估结果受预处理差异影响；④数据异质性导致不同任务对预训练数据量的敏感性不一致，需进一步分析数据质量与任务匹配关系。

---

## 117. FlashM2L: A Parity-Ordered FP64 Tensor-Core Multipole-to-Local Operator That Runs the Black-Box FMM Above the FP64 Vector Peak

**arXiv ID:** 2612.05388 | [PDF](https://arxiv.org/pdf/2612.05388v1)

**作者:** Dezhen Lu `[一作]` (University of Tübingen), Jiarui Guo `[通讯]` (Nankai University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Benchmark` `Physics Related`

在GPU上实现了一种基于FP64张量核的压缩密集M2L算子FlashM2L，并将其嵌入到自研的bbFMM框架中； 通过目标中心化、资源预算驱动的分块和按源奇偶性排序的求和顺序，显著降低了DRAM流量并使算子在GH200上超过FP64向量峰值； 使用DMMA（m16n8k8）张量核、SVD压缩、Chebyshev插值、Parity-ordered reuse模型和INT8 Ozaki余数求和等技术； 实验数据集为均匀周期八叉树上的随机C_v、M矩阵，以及统一与聚簇分布的粒子集合； 与DFMA、cuBLAS和FP64向量峰值进行比较；在L2级别FlashM2L可达约FP64峰值的1.0–1.2倍，在HBM级别可达1.2–1.5倍；整个bbFMM的加速比为1.2–1.5；在K=173时，INT8余数求和比DMMA快约20%； 实验仅在单一GH200 GPU上进行，基准较弱（自研DFMA），未涵盖自适应树、外部库、完整树构建和多层级的全面性能评估；

---

## 118. Feasible Proofs of the Lovász Local Lemma

**arXiv ID:** 2612.04782 | [PDF](https://arxiv.org/pdf/2612.04782v1)

**作者:** Om Swostik Mishra `[一作]` (University of Oxford), Dimitrios Tsintsilidas `[通讯]` (University of Warwick)

**关键词:** `Computational Complexity`

本文在受限算术框架内，对Lovász局部引理（LLL）的可行证明进行形式化，解决了Lê提出的在V^1中证明完整Moser–Tardos定理的空白。作者分别在V^1、V^1_2和V^1_2^{	ext{cond}}等弱理论中，形式化了多种LLL算法（随机、确定性、并行）及其证明，并给出了相应的算法性后果；尤其在有条件概率电路可有效计算的k-CNF实例下，证明了LLL搜索问题可多项式时间多对一约简到单一LogsatCode实例。 主要创新在于：①将无限分支过程的传统概率分析转化为可在受限算术中证明的有限组合论不等式；②利用约化、压缩与弱鸽笼原理构造可行表格，完成对随机Moser–Tardos算法的形式化；③在更弱理论V^1中实现了Chandrasekaran–Goyal–Haeupler的指数松弛定理和固定度的确定性Moser–Tardos构造；④在V^1_2中完成了Haeupler–Harris的并行“单MIS”构造。 核心技术包括：受限算术的可行证明技术；弱鸽笼原理（dual weak pigeonhole principle）与压缩论证；近似计数与哈希技术（Jeřábek）；基于条件期望的确定性构造；并行算法的低深度电路实现；以及在证明中多次使用的结构化簇（partial witness tree、full witness tree、CWD等）。 本文不依赖实验数据，而是以理论实例为基准，主要聚焦于k‑CNF公式、一般事件集合（带有条件概率电路或仅有指示电路）的LLL实例；对这些抽象实例构造了相应的证据和算法。 在理论层面，V^1能够证明确定性Moser–Tardos和CGH算法，V^1_2能够证明完整Moser–Tardos及并行构造；在算法性能上，随机Moser–Tardos在LLL条件下期望运行时间为S，确定性CGH在指数松弛下仍保持多项式时间；并行“单MIS”实现的深度为O(log^2N)，仅需一次最大独立集计算。 局限性包括：①完整Moser–Tardos定理尚未能在更弱的V^1中证明；②在仅有指示电路的情况需借助V^1_2中的近似计数，尚未能降到V^1；③并行构造目前仅适用于对称原子事件；④对更一般的分布或不对称实例的形式化仍为开放问题。

---

## 119. Rethinking the Final Update: Recovering Quality in Few-Step Diffusion with Distilled Students

**arXiv ID:** 2612.05142 | [PDF](https://arxiv.org/pdf/2612.05142v1)

**作者:** Jing Wang `[一作]` (Nanyang Technological University), Zhuoyi Lin `[通讯]` (Agency for Science Technology and Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Computational Efficiency` `Diffusion model` `Ordinary Differential Equation` `Stochastic Differential Equation` `Image` `Text`

研究少步文本到图像扩散采样，发现最终一步仅负责图像渲染而非内容，并提出将其替换为ODE解或公开蒸馏学生（Student Finish）以提升质量 创新点在于将终端更新单独剖析为“终端头房”（terminal headroom），并用无需额外训练的蒸馏学生一次性逼近ODE解，实现无需额外网络评估的质量提升 采用确定性扩散采样器（DDIM、DPM‑Solver++、Euler流匹配）、概率流ODE、一致性学生（public LoRA）、各种评估指标（FID、KID、CLIP、PickScore、HF比率）以及人类偏好实验 使用COCO Karpathy测试集的图像描述和PartiPrompts作为提示数据集，分别在不同模型（SD1.5、SDXL、SD3、FLUX.1‑dev）上评估 在四步（N=4）和八步（N=8）设置下与教师基线及学生单独运行进行对比，Student Finish在所有四个模型上提升了0.008–0.038的学习偏好分数，降低KID/FID，盲测人类偏好提升约70%，且计算成本不高，性能提升显著 局限性包括：需要较大最后一步；学生对噪声水平敏感，低噪声时表现下降；在超过14步后无显著收益；部分蒸馏学生可能偏离教师分布，导致风格漂移；仅在四个模型上验证，未覆盖所有扩散模型

---

## 120. MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression

**arXiv ID:** 2612.04379 | [PDF](https://arxiv.org/pdf/2612.04379v1)

**作者:** Denis Makhov `[一作]` (MWS AI), Stamatis Lefkimmiatis `[通讯]` (MWS AI)

**关键词:** `Machine Learning` `Compression` `Optimization` `Transformer` `Large Language Model` `Text` `Multimodality`

提出MORS框架，对大型语言模型进行后训练稀疏字典压缩； 创新点是将损失感知的稀疏字典学习与KFAC经验Fisher相结合，使用度量正交稀疏因子化和动态压缩分配； 技术包括稀疏字典学习、KFAC近似、Kronecker‑factored Fisher、二阶损失近似、稀疏编码与Procrustes更新； 使用的基准数据集包括 Llama3.2‑1B、Llama3‑8B、Qwen3‑0.6B/8B、Parakeet‑CTC‑0.6B、Qwen3‑VL‑8B‑Instruct、WikiText‑2、C4 等； 与 SVD 及 COMPOT 等基线比较，MORS 在多种模型和压缩率下均超越重建基线和强 SVD 基线，且兼容量化与稀疏推理； 局限包括忽略跨投影交互、仅使用单个校准集、对 KFAC 近似与二阶损失模型的局部性假设等。

---

## 121. When Star Ratings Become Targets: Auditing Goodhart's Law in Contracted Service Networks via Multi-Tier and Semantic Review Decomposition

**arXiv ID:** 2612.04378 | [PDF](https://arxiv.org/pdf/2612.04378v1)

**作者:** Michael Fire `[一作]` `[通讯]` (Ben Gurion University), Michael Fire (Ben Gurion University)

**关键词:** `Social and Information Networks` `Classification` `Large Language Model` `Text` `Tabular` `Time Series`

本文针对以保险网络为背景的汽车修理服务，构建并应用四阶段审计框架，量化公共与保险发布评分与客户真实评价之间的偏差，揭示评价诱导与失真现象； 创新点在于提出Goodhart失真指数（GDI）与星级无关的文本细化等级（L0–L3）相结合的审核体系，并辅以统计爆发检测和人工/LLM验证，系统化衡量评分失真与诱导行为； 使用了文本分类与词典匹配、星级无关细化层级判定、Poisson模型爆发检测、Bootstrap置信区间、Cohen/Kappa一致性评估以及Gemini 4 LLM辅助标注等技术； 利用以色列731家汽车修理厂（688有评）共135,372条谷歌地图评论（星级、文本、时间戳等），以及保险网络名单和内部质量评分的数据集； 通过四阶段加权平均、失真指数与对照组比较，结果显示保险网络评分失真平均+0.67–0.83星，且随多保险合作数上升；验证集上文本细化分类准确率约85%，与人工评注一致； 局限包括2023年10月后谷歌评论暂停导致2024年统计缺失，评审自选性与文本描述无法完全反映技术质量，失真指数无法直接证明诱导动机，以及缺乏与实际维修质量与保险合同细节的纵向关联。

---

## 122. PandaProbe: Agents That Learn from Mistakes by Revising Their Own Rules

**arXiv ID:** 2612.05227 | [PDF](https://arxiv.org/pdf/2612.05227v1)

**作者:** Sina Tayebati `[一作]` `[通讯]` (PandaProbe), Sina Tayebati (PandaProbe)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出了PandaProbe平台，使AI代理在执行过程中记录跟踪、评估失败并在后续任务中自动更新规则，提升任务可靠性； 创新点在于将追踪、评估与反射三层结合，允许代理通过自我审视修正规则而无需重新训练模型； 技术实现包括Python/TypeScript SDK、PostgreSQL存储、LLM评估、规则验证门控以及规则工作区版本化； 评估使用了三大τ²‑bench领域（航空、零售、电信）和10项Terminal‑Bench任务，并对四种开源权重模型（GPT‑OSS 20B、Kimi K2.5、Nemotron 120B、Qwen3 32B）进行测试； 通过将PandaProbe与基线（无规则学习）在同一任务序列下对比，测量平均分、首次通过率、所有四次通过率等指标，结果显示在所有16个模型‑任务组合中均获得更高平均分和更高pass^4，尤其在多次通过率上显著提升； 局限性包括：仅使用单一任务顺序，难以区分规则学习与任务难度的影响；门控主要依赖前向证据，缺少严格匹配验证；整体成本显著提高，模型消耗与执行时间大幅上升。

---

## 123. Self-Modification Without Self-Improvement? Self-Applying Improvers under Matched Budgets in LLM-Driven Algorithm Design

**arXiv ID:** 2612.04773 | [PDF](https://arxiv.org/pdf/2612.04773v1)

**作者:** Yin Ching Zhao `[一作]` (Independent Researcher), Harrison Ou `[通讯]` (Independent Researcher)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Tabular` `Benchmark`

本文研究了在同一资源限制下，LLM驱动的自我改进策略（R）是否能优于固定驱动器（F），通过在IOHprofiler PBO任务上对两种策略进行系统实验； 创新点在于首次在同一资源上对自我改进与固定驱动进行完整的等价性检验，揭示自我修改与自我提升不必然等价，并给出可重复的实验与统计框架； 采用基于STOP接口的LLM程序改进器，使用DeepSeek非思考模式API，并通过嵌套调用计费与IOHprofiler评估框架实现实验； 实验使用六个IOHprofiler PBO问题（LABS、NK、Ising环、Ising环、最大独立集、串联陷阱）在n=100的变形实例，进行30+块对比； 通过块对块的Student‑t区间（预设等价边际δ=0.05 U）比较两策略，在五代和十代内，R与F的平均差均落在等价区间内，两者均优于初始种子，但自我改进未显著提升终端效用； 局限包括仅在单一LLM非思考模式、单一种子与任务集合、固定资源计数、无档案、噪声评估等条件下得到结论，难以推广至更强模型、思考模式或其他任务。

---

## 124. ArtField: Novel View Synthesis with Articulated Motion via Implicit Neural Representations

**arXiv ID:** 2612.05011 | [PDF](https://arxiv.org/pdf/2612.05011v1)

**作者:** Lian Fu `[一作]`, Takeshi Oishi `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Segmentation` `Generation` `Large Language Model` `Vision Language Model` `Neural Radiance Field` `Image`

提出 ArtField 框架，在仅有两端姿态的多视角 RGB 图像中，使用单一可语义化隐式神经场实现关节运动的恢复与任意视角与姿态的渲染。 创新点在于：①将部件责任头与统一隐式场结合，实现无关节类型先验下的刚性关节运动控制；②利用 GPT+SAM3 的 vision‑language 代理循环获取无监督的部件分割证据；③通过几何种子蒙特卡罗搜索 + 梯度细化，完成全 SE(3) 运动恢复并转换为螺旋参数；④采用有保障的双状态颜色细化，确保几何与运动不被破坏。 核心技术包括隐式神经表示（NeRF‑style MLP+hash 编码）、语义责任头、SAM3 细粒度分割、GPT 结构/提示/审查代理、几何种子蒙特卡罗搜索、梯度优化、双状态有保障的颜色更新。 在公开的 SAPIEN（单关节）和 DTA（多关节）数据集上进行实验。 与 PARIS、AyN、ArtGS、GEAR 等方法对比（均仅使用已定位的 RGB，部分方法提供关节类型或深度），在 SAPIEN 上实现最优或相当的 mIoU、PSNR 与关节轴方向精度；在 DTA 上超越深度监督基线，取得最高 PSNR 与 mIoU，并在关节轴方向误差上保持 0.2° 以下。 局限性包括：①未观测表面缺失，导致极端姿态下的可视化误差；②分割循环在困难视角仍需最多三轮迭代；③未建模光照，随关节运动的阴影与高光不随位置变化。

---

## 125. OWA-LAD: Open-World Agentic Component Modeling for Training-Free Logical Anomaly Detection

**arXiv ID:** 2612.04956 | [PDF](https://arxiv.org/pdf/2612.04956v1)

**作者:** Chao Huang `[一作]` (Sun Yat-sen University), Xiaochun Cao `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Image` `Video`

研发了一个开放世界无训练的逻辑与结构缺陷检测框架 OWA‑LAD，能够仅凭正常图像自动发现并掩码产品细粒度组件。 创新点在于结合闭环语义自我完善与生成视觉锚定的 Agentic 组件建模，再用视频到图像传播构建可复用的参考队列，实现训练‑free 逻辑与结构缺陷检测。 使用了 DINOv3 视觉特征、SAM3 分割、Qwen3‑VL 嵌入、DeepSeek‑V4.1‑Flash 与 GPT‑Image‑2 进行语义验证、编辑与生成，以及多尺度特征融合、判别 PCA 与占用率融合。 评估基准为 MVTec LOCO AD、MVTec AD、VisA 与 VID‑AD 四大工业缺陷数据集。 与现有训练‑free 与训练‑based 方法对比，OWA‑LAD 在逻辑缺陷检出上排名第一或第二，MVTec LOCO AD 上 I‑AUROC 92.27%，AU‑sPRO 80.80%，VID‑AD 平均 I‑AUROC 90.52%，显著优于前沿语言基方法。 限制主要在离线组件构造成本高，对多子型配置的适应依赖子型特定参考与统计，需进一步提升构造效率与跨子型鲁棒性。

---

## 126. SimWorld as Policy: Reconstructed Worlds for Execution-Time Action Evaluation

**arXiv ID:** 2612.04911 | [PDF](https://arxiv.org/pdf/2612.04911v1)

**作者:** Libo Long `[一作]` (1011ai), Chao Yang `[通讯]` (1011ai)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Vision Language Model` `Vision-Language-Action Model` `Simultaneous Localization and Mapping` `World Model` `Image` `Video` `Point Cloud` `Mesh` `Multimodality`

在已存在的视觉语言动作政策基础上，SimWorld 构建了一个执行时的动作搜索框架，通过 RGB‑D 重新构建物理场景并在并行物理仿真中评估局部动作候选，从而选择最佳前缀执行并实时对齐观测。 将固定策略产生的动作建议与局部扰动产生的候选结合，并在重建的物理世界中并行评估，从而实现了执行时的物理搜索，将动作建议来源与物理评估解耦，而不需要更新策略权重。 采用 RGB‑D 交互式重建、凸碰撞网格生成、基于 VLA 的视觉语言动作政策、VPP2 预训练策略、并行物理 Rollout、基于任务进度和稳定性的评分函数、短前缀执行与观测对齐等技术。 利用 RoboColiseum、RoboTwin、RoboDojo 以及 96 层控制堆叠布局等公开基准任务进行评估。 与 VPP2 原始动作、几何选择器、first‑candidate、conservative geometry、robust W2 等基线比较；在 RoboColiseum 以 93.45 的总分领跑（领先第二名 3.21 分），RoboTwin 成功率 99.20%，48/50 任务 100% 成功；W2 选择在两开发布局成功恢复，平均提升 7.64 分，96 布局中 100% 成功。 搜索仅在局部候选内，无法修复早期构建失败；状态估计在新实例仍会出现角色冲突和深度缺失；重建只覆盖可见表面，难以处理洞穴（如锁内部）；物理参数为固定先验；系统延迟较高，未在真实机器人上验证。

---

## 127. Dual-Layer Bayesian Inverse Inference of Geotechnical Properties during Microtunneling: A Latent Variable Modeling Approach

**arXiv ID:** 2612.04610 | [PDF](https://arxiv.org/pdf/2612.04610v1)

**作者:** Honglai Peng `[一作]` (Georgia Institute of Technology), J. David Frost `[通讯]` (Georgia Institute of Technology)

**关键词:** `Computational Engineering, Finance, and Science` `Tabular` `Time Series`

开发了一个双层贝叶斯逆推框架，利用微隧道机器测量的推力信息推断润滑驱动下的土体参数。 将润滑效应建模为潜在变量，并引入双重似然层（摩擦力与总推力）来分离土体阻力与润滑贡献，实现更稳健的参数识别。 采用层级贝叶斯模型、非聚合与部分聚合潜变量策略、Hamiltonian Monte Carlo（NUTS）MCMC采样以及对推力分量的双层似然构造。 在合成数据以及两个真实微隧道项目（Clearview Snohomish River Crossing 与 Houser Way Tunnel）的现场记录上进行验证，使用现场测量的总推力、摩擦力以及土体属性先验。 与单层似然和两种聚合策略对比，通过R²、nRMSE、留一交叉验证（LOO）等指标评估，非聚合策略在两项目中获得更高R²、更低nRMSE和更优的LOO分数。 需要摩擦力等额外测量、先验分布难以在项目初期获得、MCMC计算成本高、难以处理混合润滑与非润滑段、早期估计波动大，限制了实时在线应用。

---

## 128. Graph2Road: Remote Sensing Image Generation in Overpass Scenes Guided by Road Graphs

**arXiv ID:** 2612.05330 | [PDF](https://arxiv.org/pdf/2612.05330v1)

**作者:** Pan Yin `[一作]` (Xi'an Jiaotong University), Xiangyong Cao `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Image` `Text` `Graph` `Multimodality`

提出了 Graph2Road 框架，能够根据道路图、道路掩模和文本描述生成过路桥（高架）场景的遥感图像。 创新点包括：① 通过 Graph Spatial Encoder（GSE）将道路图中的局部轨迹与交叉连通关系编码为边/关系 token，解决了仅凭掩模无法区分十字路口与高架桥的问题；② 采用 Overpass Structure Optimization（OSO）对生成器进行后训练，利用真实图像的结构偏好对交叉点区域进行加权，确保垂直层次的物理合理性。 使用技术：基于 FLUX.1 的扩散变压器（Diffusion Transformer），LoRA 参数调优，GSE 对图结构的离散化编码，OSO 的加权去噪误差与偏好优化（类似 Diffusion‑DPO），以及多模态条件（文本、掩模、图 token）联合注意力。 数据集：RoadGen（从 Global-Scale 提取、人工筛选并补充 3500 训练/验证/测试样本，另外 38000 辅助样本），每张图配备卫星图像、道路掩模、局部道路图和文本说明。 与 ControlNet‑FLUX、CRS‑Diff、GeoSynth、EarthSynth、TerraDiT‑Ω 等基线对比，Graph2Road 在 FID、KID、LPIPS、SSIM、PSNR 等图像质量指标以及 APLS（道路拓扑一致性）上均取得最优成绩（APLS 52.11，远高于最佳基线 37.93）。 局限性：RoadGen 仅包含平面道路图，无法显式指定交叉点的垂直层级；OSO 依赖人工标注的偏好对，缺乏自动化；缺乏开放街图（OSM）等外部来源提供的层级信息。

---

## 129. ShadowTool: Advancing Serverless Workflows Ahead of Agent Decisions

**arXiv ID:** 2612.04925 | [PDF](https://arxiv.org/pdf/2612.04925v1)

**作者:** Shaoxuan Zhou `[一作]` (University of Science and Technology of China), Fengqian Guo `[通讯]` (University of Science and Technology of China)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Video` `Graph` `Benchmark`

开发了ShadowTool运行时，在LLM代理决策之前预测并提前执行服务器无状态工具工作流，以减少模型交互和token消耗。 创新点在于利用服务器无状态运行时观察到的工具依赖，预测后续工具调用图，并在代理下次请求前将已完成结果主动交付，从而减少决策次数、延迟和token使用。 使用Transformer图预测器ShadowCast、任务绑定与调度器ShadowForge、结果交付模块ShadowBridge，并基于Inspect AI ReAct框架、Knative无服务器平台和Qwen3.6 LLM实现。 构建并使用了ShadowBench评测套件，包含524个任务，覆盖Stacking、MapReduce和Video三大场景，基于真实数据集与可执行分析流水线。 在单任务、参数探索和Poisson到达实验中与Serial ReAct、Prewarm、PASTE-like、Batch ReAct、LLMCompiler等六种方法比较；ShadowTool平均降低约47%任务时间、73% token，Batch ReAct降低约28%时间、36% token；在并发到达场景下平均延迟降低至28%以内，token消耗仍保持显著节省。 局限性包括需要训练预测器且预测误差仍存在；对依赖深度与节点预算的调优需要经验；与LLMCompiler等规划方法相比成功率略低；在高并发时工具资源占用略高；不支持已预测图的动态修改。

---

## 130. GPCRproc: Predicting ligand-dependent activation transition-state structures of G-Protein-Coupled-Receptors

**arXiv ID:** 2612.05361 | [PDF](https://arxiv.org/pdf/2612.05361v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 131. Behavior-aware Hybrid Planning and Control Method for Space Robot-Structure Systems with Vibration Suppression

**arXiv ID:** 2612.05098 | [PDF](https://arxiv.org/pdf/2612.05098v1)

**作者:** Le Zhang `[一作]` (Northwestern Polytechnical University), Panfeng Huang `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Sequential`

本文提出一种针对空间机器人-结构系统（SRSS）的行为感知混合规划与控制框架，实现振动抑制和障碍物规避。 创新点在于将深度强化学习规划与自适应反馈控制协同，利用一次预测的凸优化在线调节增益，将振动抑制嵌入规划时域，实现动态耦合的自适应能量调节。 使用了深度强化学习（DDPG）、自适应反馈控制（AFOC）、凸二次规划、模型预测控制与粒子群优化等技术。 数据集为仿真空间结构与行走机器人动力学模型，无真实实验数据。 通过与经典PD、NMPC和PSO进行比较，AFOC+DRL在轨迹跟踪误差和振动能量方面分别提升约70%和超过两倍，且计算时间显著低于NMPC。 局限性包括仅在仿真验证，缺乏硬件实验；对模型参数变化的鲁棒性需进一步评估；以及对多机器人协作的扩展尚未实现。

---

## 132. QUBO Optimization Method for Fault Location in Distribution Networks and Application to Coherent Ising Machine

**arXiv ID:** 2612.05067 | [PDF](https://arxiv.org/pdf/2612.05067v1)

**作者:** Baonan Wang `[一作]` (Shanghai University of Electric Power), Yin Ma `[通讯]` (Beijing QBoson Quantum Technology Co., Ltd)

**关键词:** `Emerging Technologies` `Optimization` `Graph` `Tabular` `Physics Related`

本文提出一种将配电网故障定位转化为 QUBO 模型的统一建模范式，并引入解耦优化模型（DOM）以显著降低变量规模和耦合强度，实现大规模分布式网络的快速、准确故障定位。 创新点在于（1）提出兼容所有求解器的解耦优化框架，通过区域分割与优先级编码将全局问题拆分为可独立求解的子问题；（2）实现对多段故障、信息失真、配电网拓扑变化（含并联系统）的鲁棒定位；（3）证明该框架在量子硬件（CIM）与经典精确/启发式求解器上的无差异性与可扩展性。 核心技术包括：QUBO 建模、改进的切换函数与绝对值替换、解耦优化模型（DOM）的构造算法、与CIM的 Ising 变换接口、以及基于 Gurobi、qbsolv、GA、PSO、SA 等多种求解器的实验验证。 数据集涵盖多种配电网拓扑，包括 9 节、16 节、20 节、33 节（含并联系统）以及实际 906 节 IEEE 欧洲低压配电网，在这些网络上构建了多段、单段与多段故障测试案例。 通过对比原始 QUBO 模型与 DOM，在 40 次独立试验中，DOM 在所有单段、双段及多段故障场景下实现 100% 的定位准确率，显著降低变量数与求解时间（最高可达 97% 以上）；在 906 节网络中，DOM 在 CIM 与 Gurobi 上均实现 100% 准确率，CIM 的物理求解时间为 0.036 s，远快于 Gurobi 的 116 s（全局最优）或 1 s（时间上限）结果。 局限性包括：对故障段数的事先估计仍需手动设定，解耦过程依赖于网络拓扑的预先划分；在信息严重失真或极端多段故障时，求解器仍需迭代多次；CIM 作为硬件实现的启发式求解器，无法保证全局最优，且其物理求解时间虽短，但整体系统延迟受制于 QUBO 构造与通信开销。

---

## 133. TagOut: Safely Restricting Agent Tools Without Over-Refusal or False Promises

**arXiv ID:** 2612.04470 | [PDF](https://arxiv.org/pdf/2612.04470v1)

**作者:** Sudhanshu Jaiswal `[一作]` `[通讯]` (Google), Sudhanshu Jaiswal (Google)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

提出一种名为TagOut的训练无关工具限制方法，能在会话中同步更新工具列表、系统提示与运行时守卫，防止工具泄漏、误发承诺以及不必要的拒绝。 创新点在于：① 将工具限制统一从一个允许工具列表推导出三条通道（工具模式、提示文本、调度器守卫），消除单通道方法的误匹配；② 通过简短的“重定向”提示让模型了解哪些工具不可用并给出当前会话内可替代方案；③ 在前缀缓存层面提供多种布局，显著降低每次请求的提示词量。 技术手段包括：工具模式过滤（删除不允许工具的JSON schema）、在系统提示中插入可读的重定向说明、在调度器中做安全检查以阻止被禁用工具的调用，以及对前缀缓存进行动态切片和位置调整。 使用的数据集为：XSTest Safe、OR‑Bench‑Hard（安全与恶意测试）、自制的 50 条受限内存请求、25 条读写受限数据库请求以及 25 条读写受限云运维请求，共 750 条。 评估方法：在 Gemma 4 31B 与 Gemma 4 26B‑A4B 两个开源模型上进行 10 800 条单轮请求的实验，并通过指标比较：无害请求的误拒率、泄漏调用率、错误承诺率、拒绝率、构造性重定向率和提示词消耗。TagOut 在无害请求误拒率最小（≈7%）、构造性重定向率最高（≈98%）、零泄漏与误承诺，并比四工具安全警告 ban 节省约54% 提示词，安全性保持与警告 ban 接近。 局限性包括：仅测试了 Gemma 4 系列模型，未验证其他模型族；受限请求样本量有限，且为单轮评估；文本回复归类采用基于规则的分类器，需人工核对；多轮对话的实时实验尚未完成，且需要特定的前缀缓存支持。

---

## 134. Induced and Isometric Path Cover and Partition on Distance-Hereditary and Chain Graphs

**arXiv ID:** 2612.04442 | [PDF](https://arxiv.org/pdf/2612.04442v1)

**作者:** Gautam K. Das `[一作]` (Indian Institute of Technology Guwahati), Kamal Santra `[通讯]` (Indian Institute of Technology Guwahati)

**通讯引用:** 58 | [OpenAlex ID](https://openalex.org/A5032937760)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文设计了动态规划算法，在距离贪婪图、共价图和链图上分别求解最小诱导路径覆盖和划分问题，给出了多项式时间实现； 创新点在于通过二叉分解将诱导路径划分为三种端点类型，使用计数状态和整数区间测试大幅压缩状态空间，进而在距离贪婪图上实现O(n^9)、在共价图上实现O(n^5)、在链图上实现O(n^4)划分（覆盖O(n^5））； 技术方法包括：二叉分解与前驱后继边的完整二分图性质、状态压缩为三计数（或两计数）表、整数区间的闭合松弛与可行性测试、预处理阈值序列的区间极值表、图的正则化与端点复制等； 实验数据未涉及，研究仅给出理论时间复杂度与算法实现； 与Chakraborty等人先前给出的O(n^6)/O(n^8)时间算法相比，本文在链图上将划分从O(n^6)降至O(n^4)，覆盖从O(n^8)降至O(n^5)，在共价图上从O(n^10)降至O(n^5)，并在距离贪婪图上给出O(n^9)实现； 局限性在于算法仅适用于距离贪婪图、共价图和链图；时间复杂度仍为高次多项式，对一般图仍是NP‑hard，且进一步降低到多项式线性或二次时间仍是未解决的问题。

---

## 135. Deterministic Exact Matching in Subexponential Time

**arXiv ID:** 2612.04427 | [PDF](https://arxiv.org/pdf/2612.04427v1)

**作者:** Dave Goel `[一作]` `[通讯]`, Dave Goel

**关键词:** `Data Structures and Algorithms`

提出了对 Exact Matching、带权重的完美匹配以及有限阿贝尔群标签匹配的确定性子指数时间算法，并给出匹配的求解（witness recovery）。 创新点在于：① 通过将最近的永久函数下界（Anthropic 和 OpenAI 的 Lean 4 形式化证明）与 Nisan‑Wigderson 生成器结合，得到从永久下界到低度整数多项式身份检测（PIT）的显式量化 derandomization；② 使用整环 [Γ] 上的无除法 Pfaffian 电路，统一处理 Exact Matching、带权重匹配和任意多项式阶阿贝尔群标签匹配，避免了传统插值的阶乘开销。 核心技术包括：永久下界的量化形式化证明、Nisan‑Wigderson 生成器与有限域设计、Kaltofen 因子化、无除法 Pfaffian 计算、整环 [Γ] 的张量展开、以及通过边权或红边计数映射到有限阿贝尔群的编码。 本文不使用外部数据集；所有结果均为理论计算复杂度分析。 与以往的随机化算法（RNC）相比，新的确定性算法将运行时间从 2^Θ(n)（DP 方法）提升到 2^n^o(1)，并在 OpenAI 的更强永久下界基础上进一步收敛到 2^((log n)^½ loglog n)。实验级别的比较未给出；性能表现体现在理论上对 n 的子指数提升。 局限性：依赖于目前仅在 2026 年才出现的永久下界证明，且这些下界尚未被完全形式化；算法的常数与隐含因子可能非常大；对非阿贝尔群标签、二进制编码的大权重（W = 2^Ω(n)）等情形尚未得到扩展；若永久函数能达到指数下界，才可能进一步降低至准多项式时间。

---

## 136. Where Should Your Keys Live? Metadata-Aware Placement for Redis on CXL Memory

**arXiv ID:** 2612.04788 | [PDF](https://arxiv.org/pdf/2612.04788v1)

**作者:** Duo Zhang `[一作]` (SK hynix America Inc.), Jongryool Kim `[通讯]` (SK hynix America Inc.)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Benchmark`

评估Redis在CXL+DRAM混合内存上的性能，提出元数据感知的内存放置策略ReCXL。 将索引元数据固定在DRAM，字符串值按软DRAM预算分布到DRAM或CXL，实现不需要内核改动的用户空间分配器。 使用DevDAX设备、用户空间大小类分配器、软预算决策、fork一致性处理和YCSB基准。 使用YCSB A、B、C工作负载，12M条1KB键值对的测试数据集。 通过与系统默认NUMA interleaving、等比例分配等方案对比，ReCXL在等DRAM占用下可达到94.9–97.5%的DRAM-only吞吐量，且只需一半DRAM，且相较于交错放置提升2.3–5.3%吞吐。 仅针对字符串类型，未支持其他数据结构迁移，适用范围受限于CXL devdax模式，且未评估容错与持久化开销。

---

## 137. Look Again, Then Trust: Question-Conditioned Zooming for Low-Resolution VLM Inference

**arXiv ID:** 2612.05322 | [PDF](https://arxiv.org/pdf/2612.05322v1)

**作者:** Tan N. Do `[一作]` (Ho Chi Minh City University Of Technology), Lan V. Truong `[通讯]` (Ho Chi Minh City University Of Technology)

**关键词:** `Machine Learning` `Vision Language Model` `Computational Efficiency` `Transformer` `Large Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文提出一种训练无关的视觉“二次放大”方法，即在低分辨率推理后利用问题-图像注意力挑选关注区域，将该区域的高分辨率视觉tokens追加到同一KV缓存中，重新解码得到更可靠答案； 创新点在于：①利用低分辨率预填的注意力直接定位区域，避免再次编码；②通过“二次稳定性”预测答案是否与全分辨率一致，提升对低分辨率答案的可信度；③引入教师强制评分X_0作为更便宜、更强的信号； 技术方法包括：多模态Transformer推理、KV缓存动态追加、注意力权重排序、教师强制评分、阈值门控、跨模型比较与统计检验； 使用的数据集有：TextVQA、DocVQA、ChartQA、InfoVQA、GQA（文本丰富任务）以及高分辨率图像集合V*和HR-Bench 4K/8K，测试模型包括Qwen2.5-VL-3B/7B、InternVL3-8B、Gemma-3-4B； 在与全分辨率（REF）、低分辨率（R4）、剪枝、ViCrop、confidence cascade等策略的匹配时间/成本比较中，二次放大在V*和HR-Bench 4K/8K上比全分辨率低约30–50%时间仍能提升准确率，优于统一提升分辨率和confidence cascade；与ViCrop在相同时间下表现相当，超出时更精确； 局限性包括：对ChartQA等表格类任务无显著提升；仅在图像尺寸远大于模型cap时有效，且依赖编码器对局部特征的保留；增益在某些模型上不显著；门控策略对性能提升有限；未实现风险校准或可靠性证明。

---

## 138. VeilPRBench: Can Code Review Agents Catch Vulnerabilities in Pull Requests That Resolve Real Issues?

**arXiv ID:** 2612.05271 | [PDF](https://arxiv.org/pdf/2612.05271v1)

**作者:** Xinhao Song `[一作]` (Shanghai Jiao Tong University), Jie Li `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Software Engineering` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

构建了VeilPRBench基准，评估自动代码审核系统在修复真实问题同时潜在注入逻辑漏洞的拉取请求的检测效果。 首次将功能验证与可执行安全验证相结合，创建含真漏洞的攻击 PR 与匹配的安全修复 PR，提供可执行、隐藏标签的完整测试集。 采用LLM驱动的审核工作流、可执行测试 harness、可定制安全上下文提示、聚类自举统计与回归分析技术。 包含 192 个攻击 PR 与 135 个安全修复 PR，覆盖 14 项开源项目、29 条历史问题族、Python、C 与 JavaScript 三种语言，基准共 327 条记录。 对 16 种公开审核工具与 5 种 LLM 主干模型进行端到端实验，平均攻击阻断率仅 25.0%（最高 55.2%），安全修复接受率 80.9%，展示了不同工作流与模型组合的性能差异。 受限于仅关注逻辑漏洞、未覆盖所有安全类别、缺乏对审核者主观判断的细粒度分析，且基准中的攻击 PR 仍需人工验证，导致结果可能受上下文与提示敏感。

---

## 139. ObliqueLoc: Continuous Oblique-View UAV Geo-Localization Using a Georeferenced 2D Map

**arXiv ID:** 2612.04930 | [PDF](https://arxiv.org/pdf/2612.04930v1)

**作者:** Yu Liu `[一作]` (National University of Defense Technology), Huaxin Xiao `[通讯]` (National University of Defense Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Simultaneous Localization and Mapping` `Image` `Video` `Time Series` `Benchmark`

提出了ObliqueLoc框架，实现连续斜视无人机视觉定位，仅依赖二维卫星地图，无需三维地形模型；同时发布了真实场景基准ObliqueUAV。 创新点在于：①在线局部几何重建与地图对齐实现尺度恢复；②利用深度解耦的方位约束对水平位置和航向进行微调；③通过不确定性感知的时间估计将窗口级估计转为连续轨迹；④提供了完整的斜视定位基准。 采用了Monocular SLAM重建（VGGT）、跨视角匹配（RoMa）、2D相似变换对齐、方位约束优化、以及Kalman滤波时间估计等技术。 使用Synthetic MovingDrone（194轨迹）和真实ObliqueUAV（139轨迹、145,166帧）数据集进行验证。 与DSM辅助方法、单序列对齐方法以及周期性重定位方法进行对比；在ObliqueUAV上实现100%覆盖，median水平误差3.386 m，位置召回率R@5近100%，与DSM方法相当且优于纯序列方法；航向精度略低于部分轻量SLAM。 局限性包括：航向精度不如某些基线；计算成本较高，约2.5 s/帧；对姿态噪声敏感，需精准姿态估计；仅适用于斜视视角且要求足够多重叠图像。

---

## 140. Wayfarer: Expanding Explorable 3D Worlds via Consistency-Driven Image Generation

**arXiv ID:** 2612.04915 | [PDF](https://arxiv.org/pdf/2612.04915v1)

**作者:** Zhaorong Wang `[一作]` (University of Tsukuba), Xingchao Yang `[通讯]` (CyberAgent)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Vision Language Model` `Diffusion model` `Image` `Text` `Point Cloud`

本文提出一种训练无关的VLM代理系统，可根据图像或文本提示一步步扩展3D高斯散点（3DGS）世界，保持全方向可视和长距离探索。 创新点在于使用累计3D世界作为条件图像生成新的全景，并在对象级、全景级和世界级三层使用VLM检查一致性，自动修复或缩短步长，避免信息积累导致的模糊。 核心技术包括3DGS建模、基于渲染的条件生成、对象级与全景级VLM一致性检查、局部修复、自由空间修剪、贪心步长策略和离线修复器ArtiFixer。 实验数据来自多种室内外场景，使用文本生成的全景和现有的HY‑World 2.0、Lyra 2、WonderWorld、SphericalDreamer、WorldMesh与WorldAgents等基准数据集。 在与上述基线对比中，本文方法在近距离时与视频基线相当，长距离时图像质量和覆盖率均更优，用户研究显示被优选率超过97%，并在CLIP‑IQA+、Q‑Align等指标上保持领先。 主要局限是对高质量长距离视图需要更短的步长导致生成次数增多，且在复杂光照场景下生成器对阴影变化的处理不足，可能导致阴影不一致。

---

## 141. Born-FTT:Quantum-Inspired Density Estimation via Neural Functional Tensor Trains

**arXiv ID:** 2612.04912 | [PDF](https://arxiv.org/pdf/2612.04912v1)

**作者:** Yani Feng `[一作]` `[通讯]` (University of Hong Kong Shenzhen Institute of Research and Innovation), Yani Feng (University of Hong Kong Shenzhen Institute of Research and Innovation)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Flow-based Model` `Tabular` `Physics Related` `Benchmark`

提出了Born-FTT，一种基于神经功能张量训练的连续量子启发式密度估计框架，用于学习和采样高维连续概率分布。 其创新点在于：① 用波函数平方归一化生成密度，天然满足非负性与可归一化；② 将张量训练核心用可训练神经网络参数化，摆脱固定基函数限制；③ 推导出JS发散上界，给出对数似然、梯度可计算的闭式表达；④ 支持直接采样和边缘分布计算。 主要技术包括：功能张量训练（Functional Tensor Train, FTT）结构、全连接子网络（FCN）与正弦/双曲正切激活、Born规则、Gauss–Legendre 数值积分、KL/JS 效能指标、Adam 优化器以及反向传播训练。 实验数据集涵盖：合成分布（2D高斯混合、4D双峰、8D Logistic 带孔）；真实数据（POWER 6维、GAS 8维）；PDE 任务（4D Neumann、8D Fokker‑Planck）；统计力学任务（2D XY 模型 L=4）。 与 RealNVP、Glow、FFJORD、Flow Matching、Squared TTDE 等主流生成模型进行对比，Born-FTT 在密度估计的对数似然、KL/JS 收敛速率、PDE 相对误差以及统计力学能量估计等指标均取得竞争甚至更优表现。 局限性包括：对张量秩的选择敏感，导致表达能力与计算成本平衡难以统一；对极高维数据的可扩展性尚待验证；数值积分在大域或复杂边界下可能产生误差；缺乏关于网络容量与收敛速率的理论分析；对训练样本分布变化的鲁棒性尚未充分评估。

---

## 142. SKILLTIDE: Managing the Tencent Machine Learning Platform Agent with Evolving Skills

**arXiv ID:** 2612.04441 | [PDF](https://arxiv.org/pdf/2612.04441v1)

**作者:** Xiaokai Zhou `[一作]` (Wuhan University), Jiawei Jiang `[通讯]` (Wuhan University)

**通讯引用:** 2676 | [OpenAlex ID](https://openalex.org/A5102918834)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Agentic AI` `Transformer` `Large Language Model` `Text`

构建了一个生产数据飞轮系统 SkillTide，用来从腾讯机器学习平台的生产日志中自动构造任务案例、归因错误并演进平台代理的技能库，从而持续提升代理任务完成率和效率。 ① 采用证据驱动的任务分段、上下文压缩和多维评估从碎片化会话中自动提取任务案例；② 通过标准化 SOP 结构和归因路由实现定位问题的责任人并进行局部化修正；③ 通过持续评估、模拟和监控实现可重复验证的飞轮闭环，确保更新不会回归。 利用大型语言模型（DeepSeek‑V4‑Pro、Claude Opus 4.8 等）进行意图解析、评估与归因；LLM 基础设施自动化；结构化 SOP 迁移；历史基线模拟器；持续集成与资源重绑定。 腾讯 ML 平台 20 项技能、362 个工具的生产交互日志（约 25 万次会话），以及 408 条从声明式需求与生产回流构造的任务案例，用于离线评估；在线部署期间收集的实时任务案例和错误回流。 与手工维护版、直接 LLM 编辑和 SkillOpt 基线对比；在离线基准上，SkillTide 在工具召回率、任务成功率上分别提升至 93.6%/89.6%，工具冗余下降至 43.3%，令标记词与延迟降低 37%/47%；在线三个月内缺陷率降至 3.05%，良好案例占比 89.19%，人工修复时间下降 89.8%。 仍依赖 LLM 的推断与归因准确性，难以处理完全缺失的资源或异步状态变化；归因模型需持续更新以覆盖新工具；系统在高并发多语言交互或极端错误场景下的鲁棒性待进一步验证。

---

## 143. Paxa PoopeyASR: A Syllable-Rate Speech Recognizer for Thai and English

**arXiv ID:** 2612.05198 | [PDF](https://arxiv.org/pdf/2612.05198v1)

**作者:** Pakorn Nathong `[一作]` (Paxa Labs), Chompakorn Chaksangchaichot `[通讯]` (VISAI AI)

**关键词:** `Computation and Language` `Recognition` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Audio` `Benchmark`

构建了一个能够在CPU上高效运行的泰语和英语语音识别模型，采用逐音节编码方式，并通过多率蒸馏从大型多语言模型学习。 创新点：1) 将识别分为帧率的音素识别+音节边界检测和音节率的深层编码，显著降低计算量；2) 在不同时间尺度上对齐并蒸馏大模型的中间表示，仅使用转录文本训练；3) 在单一模型中同时支持泰语、英语以及代码混用。 使用的技术包括：Transformer 编码器（帧率与音节率两种速率）、前端卷积、pooling、CTC 解码器、线性蒸馏头、int8/FP32 推理引擎。 训练数据包含 41,753 小时的泰语和英语语音，来源于 GigaSpeech 2、YODAS、LOTUSDIS、Typhoon Isan、FLEURS（泰语）以及 SPGISpeech、VoxPopuli、LibriHeavy、AMI、CS-Dialogue、FLEURS（英语）等公开语料。 与公开模型和托管系统在泰语 Benchmark 六组测试集比较，取得加权 CER 最低（约 1.2%），模型参数仅为同类最大模型的 1/7；在 8 CPU 线程上实时因子约 0.7，最快；与同规模的 CTC 识别器相比，CER 降低 13%，计算降低 39%。 局限性：训练数据包含专有部分，无法完全复现；仅评估 30 秒以内的片段，长录音未测试；蒸馏效果受训练时间影响；性能在一定程度上依赖前端与语料分布。

---

## 144. DECoR: Boosting Coding LLMs Through Disciplined and Scalable Code Pre-Training Data Comment Rewriting

**arXiv ID:** 2612.05203 | [PDF](https://arxiv.org/pdf/2612.05203v1)

**作者:** Haau-Sing Li `[一作]` (TU Darmstadt), Bryan Dai `[通讯]` (IQuest Research)

**关键词:** `Computation and Language` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text`

构建了一个可扩展的代码预训练数据重写管道DECoR，利用强化学习改写代码注释，以提升代码LLM的预训练质量。 创新点在于将强化学习与多维质量信号相结合，既保持代码可执行性，又提升注释的正确性、简洁性、结构化和推理深度，并观察到结构化文档模式的自发出现。 使用1.5B参数的Qwen2.5-Coder-1.5B-Instruct为基模型，通过GRPO RL训练，配合LLM评判器和纪律奖励；同时采用SFT和RL两种重写方式。 使用从Stack Overflow、GitHub公开仓库筛选的Python文件，最终生成约52B tokens的重写数据。 在BigCodeBench‑Full、HumanEval+、MBPP+等函数级生成基准上，DECoR重写的数据训练的1B/30B模型在相同token预算下比原始数据和SFT重写显著提升通过率，尤其在BigCodeBench‑Full上提升近倍。 局限性包括仅针对Python且仅验证1B/30B规模，未探究更大模型或多语言情况，且重写过程依赖于基模型的推理吞吐限制，可能影响可扩展性。

---

## 145. RCPT: Towards Reliable Confidence Post-Training in Object Detection

**arXiv ID:** 2612.05020 | [PDF](https://arxiv.org/pdf/2612.05020v1)

**作者:** Xiaohan Zhang `[一作]` (Zhejiang University), Hui-Liang Shen `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Video` `Multimodality`

提出 RCPT 框架，在检测后训练阶段通过多路径、路径特定 TP/FP 标注与适当分数规则，直接优化置信度，从而同时提升置信可靠性、TP‑FP 区分度和检测性能。 创新点在于利用多样化检测路径（贪婪与随机）获取补充的 TP/FP 监督，并在所有路径共享原始置信度参数，实现无结构改动、无推理时额外开销的可靠置信学习。 采用多路检测路径采样、基于正确性标签的 Brier/ NLL 等适当分数规则损失、路径特定标签赋值与逆曝光加权归一化等技术，直接在预训练检测器上进行置信度微调。 在 COCO、PASCAL VOC、AI‑TOD、BDD100K、NEU‑DET、OV‑COCO、KAIST、TJ4DRadSet、SIRSTv2 等涵盖 2D、3D、开词表、红外、小目标、跨模态等多任务多模态数据集上进行验证。 与多种后期校准（温度标定、Platt 等）和训练时校准（MDCA、TCD、BPC）方法对比，RCPT 在各模型和数据集上均能显著降低宏/整体 ECE、提升 AUROC，同时保持或提高 mAP_50 与 mAP_50:95，且不引入额外推理开销。 局限性包括对极端类别不均衡场景的提升有限；虽然训练成本较低，但随机路径采样在极低算力环境下仍有额外开销，且对已有模型的完整冻结可能限制更深层次的性能提升。

---

## 146. Expected-Case Behavior of Greedy Best First Search

**arXiv ID:** 2612.04456 | [PDF](https://arxiv.org/pdf/2612.04456v1)

**作者:** Masataro Asai `[一作]` `[通讯]`, Masataro Asai

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

对贪婪最佳优先搜索（GBFS）在不同误差分布（高斯、Lomax/正则可变）下的期望搜索扩展量进行理论分析，给出闭式下界。 提出并利用“低估分位数”q(t)这一与噪声尾分布直接相关的指标，证明它决定了GBFS的搜索难度；首次将尾分布指数与搜索指数联系起来，比较了轻尾与重尾对搜索耗时的影响。 采用统计理论（尾分布分类、Mills比值、Chebyshev相关不等式）、概率上界/下界技巧、图论中的锚点和递归展开分析，以及对有向图的有效分支因子和平均梯度假设。 该工作为纯理论分析，没有使用具体数据集；所有结果均为符号性下界。 通过比较不同噪声模型下的下界，展示了在相同方差条件下，正则可变分布的重尾会导致比高斯分布更大的指数因子（b^1/α 级别 vs. (ln b)^{3/2} 级别）。 局限性包括：假设噪声连续且可取负值；仅给出下界，缺乏对应上界（除有限噪声情况外）；下界可能过松，未考虑平坦区域、零成本边、死端等实际搜索环境中的复杂性。

---

## 147. What Do Code Judges Add Beyond Public Tests and Generator Priors?

**arXiv ID:** 2612.05399 | [PDF](https://arxiv.org/pdf/2612.05399v1)

**作者:** Taleb Alhajji `[一作]` (Tsinghua University), Yonghong He `[通讯]` (Tsinghua University)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Text`

本文研究了在代码生成系统中过滤后，语言模型判别器对最终选取程序的提升效果，提出配对测量设计，比较随机、公测过滤、生成器先验、语言模型判别器和完美挑选者在固定候选池上的表现，并量化判别器增益与可用空间(headroom)的关系。 创新点在于：1) 提供了在公测过滤后评估判别器增益的配对测量方法；2) 明确阐释了头room与生成器先验对判别器效果的影响；3) 在前瞻性与回顾性实验中系统量化判别器相对于基线与生成器先验的增益比例；4) 发现判别器在可用空间中可捕获高达71-88%的潜在改进。 使用的技术包括：多种语言模型判别器（DeepSeek、Sol、Qwen3.8-Max、GLM-5.2）点式与列表式评分；生成器先验基于生成器公共通过率；随机基线；完美挑选者（使用隐藏测试结果）；自动化代码执行、限制时间与内存；Bootstrap重采样计算95%置信区间；与执行信号（时间、输出一致性）和Sol自写解答的对比。 使用的数据集有：1) Codeforces/jury 1,450题（前瞻性实验）；2) 混合生成器 Codeforces/LiveCodeBench 485题（回顾性实验）；3) Python函数 MBPP-Plus 256题（回顾性实验）；4) Sol生成 LiveCodeBench 142题（回顾性实验）。 比较方法：在每个固定候选池上，先按公测过滤获得通过集合，再用不同挑选器做选择；对选中的程序在隐藏测试中判定是否通过；采用配对Bootstrap得到每种挑选器相对于随机公测通过者的接受率提升和95%区间。性能结果：在前瞻性任务中，DeepSeek提升约4个百分点；其他判别器与之相近；在混合池中判别器提升约10个百分点，生成器先验提升约7个百分点，判别器仍占优势；头room与判别器增益比例高达71-88%。 局限性：1) 受固定执行限度和检查器的限制，可能未覆盖所有错误类型；2) 前瞻性实验的池头room低，未满足预设的10-30阈值，导致整体增益有限；3) 判别器增益受限于时间限制，放宽限时后增益不显著；4) 自评判判别器在自生成池中无意义；5) 数据集未覆盖所有题型，可能影响结果泛化；6) 仅评估候选池内选择，未比较直接解答或算力匹配。

---

## 148. On isomorphism testing of strongly regular direction graphs

**arXiv ID:** 2612.04430 | [PDF](https://arxiv.org/pdf/2612.04430v1)

**作者:** Mikhael Muzychuk `[一作]` (Ben-Gurion University), Chi Hoi Yip `[通讯]` (Hong Kong University of Science and Technology)

**通讯引用:** 410 | [OpenAlex ID](https://openalex.org/A5061055178)

**关键词:** `Discrete Mathematics` `Graph`

本文研究了有限域上方向图（即一种强正则图）的同构性问题，并给出了在大多数情况下可多项式时间解决该问题的算法。 创新点在于证明几乎所有方向图具有对齐组的 CI‑性质，即任意同构必由线性变换（平移与标量乘法）产生，从而把同构判定化简为在有限群 (2,q) 下的等价判定。 主要技术包括：对方向图的几何结构（正则子图、线性子空间）与有限域的子域论证、Rédei 定理的推广、对称群与 CI‑图的关系、以及概率与组合计数方法。 实验数据使用的是随机生成的方向集 D⊆ℙ¹(𝔽_q)，其中 q 取所有质数幂，且假设 3≤|D|≤q−2 以满足一般性假设。 与传统的暴力同构测试相比，所给算法在 q 为有界指数时可在多项式时间内完成；当 q 的素数指数不受限时，算法仍是多项式时间但指数随 d=log_p q 增大，性能尚未完全可控。 局限性包括：对 3≤|D|≤q−2 的范围有要求；当 |D| 较小（如 2 或 q−1）时同构性不受上述 CI‑性质约束，且在 d 越大时仍需枚举大群，无法保证完全多项式时间。

---

## 149. The Price of Generality in Time Series Foundation Models: GRAIN for Yearly Forecasting

**arXiv ID:** 2612.05032 | [PDF](https://arxiv.org/pdf/2612.05032v1)

**作者:** Xueying Long `[一作]` (Monash University), Christoph Bergmeir `[通讯]` (Data Science and Computational Intelligence Andalusian Institute)

**关键词:** `Machine Learning` `Transformer` `Time Series` `Benchmark`

提出了基于James–Stein现象的价格理论并实现了针对年度预测的专用基础模型GRAIN。 将基础模型的预训练视为经验贝叶斯风险最小化，定义了“一般化的价格”，并利用后验信息化先验训练专用模型。 使用先验-数据拟合网络（PFN）与Transformer架构，结合LGT指数平滑模型进行后验采样与合成数据生成。 M3年度系列用于先验估计，M4年度系列用于评估，使用GIFT‑Eval基准进行测试。 与多种统计、深度学习和基础模型基线对比，GRAIN在归一化MASE 0.731、CRPS 0.754，排名所有无泄露基线中第一。 仅针对年度低频序列，依赖合成数据与先验匹配，尚未验证对其他稀疏或间歇需求场景的适用性。

---

## 150. CAMSR: Content-Aware State Space Model for Lightweight Image Super-Resolution

**arXiv ID:** 2612.04965 | [PDF](https://arxiv.org/pdf/2612.04965v1)

**作者:** Xiaoyan Lei `[一作]` (Central South University), Weifeng Cao `[通讯]` (Zhengzhou University of Light Industry)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Prompt Engineering` `Image`

提出 CAMSR，一种基于 Mamba 的轻量级图像超分网络，利用内容感知序列生成器聚类重排特征，突破因果约束，实现高质量细节恢复。 创新点在于非因果 Mamba 的内容感知状态空间模型（CA-SSM），通过 CASG 聚合相似特征并重新排序，配合 Prompt 学习、ESA 与 ConvFFN，实现高效全局交互和局部细节捕捉。 使用技术包括 Mamba 状态空间模型、内容感知序列生成器（K-means 聚类 + Gumbel-Softmax）、内容感知状态空间方程（prompt 加权）、增强空间注意力 (ESA)、卷积前馈网络 (ConvFFN)、EMA 训练、分阶段训练。 训练集为 DF2K（3450 张），测试集为 Set5、Set14、BSD100、Urban100、Manga109；同时在 RealSR、RealSR-canon、RealSR-nikon、AIM2019-val 等真实降噪数据集上评估。 与多种轻量级 SR 以及 Transformer 方法（FSRCNN、VDSR、DRCN、DVMSR、CATANet 等）对比，CAMSR 在参数约 352K、FLOPs 22.9G 下在 ×4 放大率上实现与 SOTA 相当或更优的 PSNR/SSIM，同时在真实场景下取得 LPIPS 与其他 MSE 方法相当甚至更佳的性能。 局限在于仍未在所有指标和数据集上全面超越现有 SOTA，且在极端降噪或高分辨率图像上可能略逊；聚类与序列重排在推理时增加一定内存占用，且对聚类参数敏感。

---

## 151. On the Structure and Geometry of the Ingleton Region for Pairs of Random Variables

**arXiv ID:** 2612.04559 | [PDF](https://arxiv.org/pdf/2612.04559v1)

**作者:** Laszlo Csirmaz `[一作]` (Alfred Renyi Institute of Mathematics), Elod P. Csirmaz `[通讯]` (Alfred Renyi Institute of Mathematics)

**关键词:** `Information Theory` `Tabular`

研究四随机变量的 Ingleton 表达式，定义并数值计算“Ingleton 区域”及其稳定化版本，特别针对八环（n=4）手链分布以及对称二进擦除分布进行高精度优化并得到完整的三维边界面； 首次系统性地揭示 Ingleton 区域一般不凸不凹、可出现拐角，并证明稳定化区域是凸的；提供针对手链分布的最小 Ingleton 分数闭式估计（对 n=4 似乎为真实值）； 采用深度梯度下降、专门的非凸优化框架（指数梯度+增广拉格朗日、面支持管理、续点搜索），以及对称性与剪枝技术来处理未知辅助字母大小与稀疏分布导致的奇异性； 以手链分布（a,b 为 n 环相邻顶点）和对称二进擦除通道为实验数据集； 对比梯度下降粗表与精细优化结果，验证了所得到的边界点为实际可达值，且与理论属性一致；在对称擦除分布中对比了 0≤p≤½ 的三维曲面，证明了不同 p 下边界形态的变化； 主要局限在于：1) 对于更大 n 的手链分布，已知的辅助分布并不能保证达到真实最小 Ingleton 分数；2) 计算复杂度随字母大小指数增长，无法给出辅助字母上界；3) 现有结果多为数值实验，缺乏完整理论证明，尤其是拐角、边界光滑性、稳定化与原始区域差异等问题。

---

## 152. Space between Views

**arXiv ID:** 2612.04761 | [PDF](https://arxiv.org/pdf/2612.04761v1)

**作者:** Gurutva Patle `[一作]` (Indian Institute of Science), Rajiv Soundararajan `[通讯]` (Indian Institute of Science)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Neural Radiance Field` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Image` `Benchmark`

构建并公开了一个包含9个室内场景、按25 cm间距的三维摄像机网格采集、以及稠密轨迹与离网测试视图的真实世界数据库，用于系统评估视图合成与虚拟漫游的采集策略与重建质量。 提出了可控采样实验框架，证明仅凭视图数量不足以表征稀疏采样的效果，展示了基于RoMa几何初始化显著改善中间视角重建，提出了频率感知的摄像机布置策略提升漫游质量，并提供了从训练视角到连续测试轨迹的完整评估。 采用了NeRF、DS-NeRF、3D Gaussian Splatting（3DGS、AD‑GS、DropGaussian）等基于光场与高斯点云的视图合成方法，结合COLMAP与RoMa特征匹配实现几何初始化；使用SSIM、PSNR、LPIPS等指标进行质量评估。 九个室内场景（Salon、Studio、Piano Lounge、Office、Niche Room、Arched Hall、Kitchen、Staircase Lounge、Auditorium），每场景在4×1×1.25 m体积内按25 cm网格获取510张图像，并附加10条1 m连续轨迹与100张非网格视图。 通过固定视角、固定视图数或固定最邻近视角等实验，比较不同视图稀疏度、初始化方式与摄像机布置对SSIM的影响；结果显示RoMa初始化能在训练视角之间显著提升SSIM，频率感知布置相较于均匀或中心约束能提高约6–8%平均SSIM，且不同方法在细节保留与连续漫游一致性上表现差异。 仅针对静态、正前向移动的室内场景；缺乏动态对象、非前视摄像、广视角或极端光照条件；数据库采样范围固定，未涵盖更大空间或开放式视域；评估指标主要基于像素级相似度，未考虑感知主观质量。

---

## 153. Why Reconstruction Hurts Driving: Minimal Sufficient World-Action Models via Action-Sensitive Bisimulation Flow Matching

**arXiv ID:** 2612.05187 | [PDF](https://arxiv.org/pdf/2612.05187v1)

**作者:** Jianxun Cui `[一作]` (Harbin Institute of Technology), Jiabao Zhang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Autonomous Driving` `Flow-based Model` `Ordinary Differential Equation` `World Model` `Point Cloud`

提出了无解码器的最小充分世界-动作模型 MinSu-WAM，解决传统像素重建导致的外源信息干扰，提升闭环驾驶安全与鲁棒性。 创新点包括：① 用动作敏感双射度量 (ASBM) 证明重建会膨胀 Conditional Flow Matching 方差；② 将安全成本与动作梯度纳入 ASBM；③ 引入确定性信息瓶颈消除采样误差；④ 采用残差正流动力学与零初始化世界引导；⑤ 通过无解码器实现轻量化。 技术方法包括 Exogenous‑Endogenous Block MDP 建模、ASBM、条件流匹配、确定性信息瓶颈、残差正流、Euler ODE、smooth‑L1 双射度量、Wasserstein 距离、梯度敏感性。 使用的主要数据集是 Occ3D‑nuScenes（850 个 3D 语义场景）和 MetaDrive 仿真器。 与五个基线（无世界模型、Pixel‑WAM、L2‑Latent‑WAM、VIB‑WAM、DBC‑WAM）在 MetaDrive 的四种外源扰动 L0‑L3 进行对比，MinSu‑WAM 在路线完成率（61%）和成功率（29%）上分别优于基线 5‑12%，在 OOD 背景下前景 mIoU 下降仅 0.17%，前景梯度关注达 68.6%，运行频率 248 Hz，参数量 1.63 M。 局限性：实验仅在离线 3D 语义数据和仿真环境验证，缺乏真实车辆多传感器部署、硬件‑in‑the‑loop 及法规安全认证的进一步验证。

---

## 154. Forecasting Seismic Wavefields with Latent Flow Matching for Earthquake Early Warning

**arXiv ID:** 2612.05146 | [PDF](https://arxiv.org/pdf/2612.05146v1)

**作者:** Yang Wang `[一作]` (International Computer Science Institute), N. Benjamin Erichson `[通讯]` (International Computer Science Institute)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Transformer` `Flow-based Model` `Auto Encoder` `Time Series` `Sequential`

研发了一种生成式地震波场预测模型 GenWaveCastNet，能够从15.6 s 的早期观测生成长达100 s 的波场序列，并能产生多重预测结果。 创新点包括：① 在潜在空间使用流匹配实现生成式预测；② 采用流匹配解码器重建波场；③ 通过自回归潜在预测实现长时序列；④ 仅用小点源地震训练即可推广到大地震，显著提升预测精度。 技术手段包括：潜在流匹配自动编码器（FM‑AE）+基于 Transformer 的时空流匹配网络；自回归潜在预测；Euler 积分求解；与 VAE 对比的解码器设计。 数据集为 WaveCastNet 模拟数据集，包含加州湾区的模拟地震，训练集为 300 个小点源（M<4.5），测试集包含留出的点源地震及 M4.5–7.0 的有限断层地震。 与 Seq2Seq ConvLSTM、TimeSformer、Video Swin Transformer、WaveCastNet 以及 VAE+潜在流匹配等基线在 RFNE 与 ACC 指标上比较，GenWaveCastNet 在所有震级下 RFNE 均最低（最高可降低 35%），ACC 最高，且在 M6.5 与 M7 的后期观测窗口表现尤为突出，PGV 与时机预测误差亦显著下降。 局限性：仅在模拟数据上验证；对极大震级（M7）仍面临挑战；需要更多观测窗口才能进一步提升准确率；模型在真实观测中的泛化性能尚未评估；未来需探索基于预测分布的阈值概率评估。

---

## 155. Verifier-Guided Repair of LLM-Generated TLA+ Specifications: A Skill-Mediated Agentic Loop for NASA DDMR-26

**arXiv ID:** 2612.04376 | [PDF](https://arxiv.org/pdf/2612.04376v1)

**作者:** Tianxiang Lu `[一作]` (IU International University of Applied Sciences), Tianxiang Lu `[通讯]` (IU International University of Applied Sciences)

**通讯引用:** 209 | [OpenAlex ID](https://openalex.org/A5100889418)

**关键词:** `Hardware Architecture` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text`

本文通过设计一个以模型检查器TLC为反馈的Verifier‑guided修复循环，研究LLM（GPT‑4o）生成的TLA+规范在NASA DDMR‑26需求下的可执行性和属性通过率，并在单次修复尝试中实现了显著的修复效果。 创新点在于：①提出Skill‑mediated verifier‑guided repair框架，将诊断匹配到可重用修复技能；②采用严格配对实验对比初始与修复后通过率；③对失败类别进行细粒度分析，并揭示自动配置忽略不变式导致的通过率失真问题；④展示了人类批准技能合成的可行性与挑战。 使用的技术包括：LLM（GPT‑4o）生成TLA+模块、TLC模型检查器作为验证门、Python脚本构建TLC配置、诊断匹配与Skill registry机制、单次迭代修复流程、实验结果的自动化统计与重评分脚本。 实验数据集为NASA DDMR‑26 Capture Latch Assembly 的自然语言需求；基于此需求生成100个LLM生成的TLA+试验，模型规模设定为K=3 并行实例；所有数据和脚本均公开发布。 实验采用严格配对方式：每个试验在初始阶段和修复后阶段分别使用相同的初始规范，比较可执行通过率（EP）和属性通过率（PP）。结果显示：EP从20%提升到88%（条件修复成功率85%），PP从19%提升到75%（条件修复成功率70%）。按失败类别进一步统计，缺失next‑state分配被全部修复，未知运算符被大部分修复，而IF/THEN/ELSE解析错误和布尔评估错误无法通过单次修复。 研究局限包括：仅针对单一需求（DDMR‑26）和单一LLM（GPT‑4o）；修复尝试仅限一次；TLC配置默认忽略不变式导致的误导性通过率；Skill registry 持久化导致实验顺序相关且缺乏无技能对照；人类批准过程未记录；未评估更大状态空间；未验证自然语言需求与生成规范的语义一致性；未实现完整的属性检查回路。

---

## 156. How to Create a Benchmark: Benchmark Best Practices in the Agentic Era

**arXiv ID:** 2612.05127 | [PDF](https://arxiv.org/pdf/2612.05127v1)

**作者:** Josip Vrdoljak `[一作]` (ToptalAI), Bas Steunebrink `[通讯]` (ToptalAI)

**关键词:** `Artificial Intelligence` `Agentic AI` `Large Language Model` `Benchmark`

本文提出了一套完整的生命周期方法论，用于构建面向自主 AI 代理的高质量基准，并通过 ExpertCrowd‑SWE 与 Top‑MC 两个实例验证该方法。 创新点在于：①将任务设计、环境构建、评分体系、统计分析和生命周期维护统一为五阶段蓝图；②提出四轴（评估表面、验证机制、计分语义、标准来源）的结构化评分法则；③引入“可硬化环境”和“对抗性控制校准”来消除验证漏洞与奖励黑客；④强调任务真实性与专家作者、前沿难度范围以及诊断性输出的必要性。 使用的技术包括：容器化与冻结工作区、工具调用 API、LLM‑as‑a‑Judge 与可执行验证、四轴评分分类、BenchJack 风险清单、统计显著性检验（配对 t 检验 + Holm 校正）以及多维度统计分层（Pareto 成本/延迟、置信区间）。 数据集：ExpertCrowd‑SWE（100 项多文件软件工程任务，87 仓库，11 语言，24 公共 / 76 私有划分），Top‑MC（100 个管理咨询案例，20 公共 / 80 私有），以及对已有公开基准（GDPval、SWE‑bench Verified 等）的审计样本。 比较方法：在统一的 HUD 统一平台下对每个模型执行多轮（5 次）评估，报告均值、方差、置信区间，并使用配对 t 检验与 Holm 多重校正进行模型间比较，最终以统计层级（Tier 1、Tier 2 等）而非单一平均分展示结果。性能上，Claude Opus 5.5 与 GPT‑6 Astra 在 ExpertCrowd‑SWE 和 Top‑MC 中均被评为 Tier 1，表现相近。 局限性包括：①任务数量仍受专家成本限制，导致统计功效有限；②当前方法主要针对单一任务的独立评估，尚未覆盖持续学习与多任务序列的适应性评估；③对抗性评估依赖 BenchJack 等工具，仍可能遗漏新型漏洞；④高质量评分体系需持续人类校准，资源门槛高。

---

## 157. Learning from kinodynamic demonstrations for robotic selective fruit harvesting

**arXiv ID:** 2612.04687 | [PDF](https://arxiv.org/pdf/2612.04687v1)

**作者:** Alejandro Velasquez `[一作]` (Oregon State University), Joseph R. Davidson `[通讯]` (Oregon State University)

**关键词:** `Robotics` `Robotic Intelligence` `Recurrent Neural Network` `Supervised Fine-Tuning` `Image` `Multimodality` `Time Series` `Sequential` `Agriculture Related`

使用学习示范方法训练 LSTM 模型，以实现七自由度机械臂配备的果实抓取器在三阶段（接近、接触、采摘）中完成苹果的选择性采摘。 将感知模态按阶段分离，分别利用视觉、触觉/力反馈与位置先验来学习任务空间 twist，并通过阶段化 LSTM 控制实现闭环采摘。 使用机器人抓取器、内部摄像头与 TOF、气压感应、腕部 F/T 传感器；数据预处理、YoloV8 特征提取、滤波；三阶段 LSTM 监督学习；MoveIt2 逆微分运动学。 收集 374 次键盘演示，构造 4 类苹果‑支架组合共 374 条演示；数据集包含视觉、TOF、气压、F/T、位置等多模态。 在实验室对每阶段进行单独评估并合并为完整循环，获得接近 95%、接触 88%、采摘 97% 的成功率，整体 83%；对比不同感知组合的损失和验证误差。 需要为每个阶段单独训练模型；演示过程受限于人机视角差异导致侧向接近失败；当机械臂靠近奇异点时 F/T 传感器信号失效，导致预测失配。

---

## 158. One Framework, Many Cascades: A General Framework for Visual Analytics of Cascades in Linked Event Data

**arXiv ID:** 2612.04459 | [PDF](https://arxiv.org/pdf/2612.04459v1)

**作者:** N. Andrienko `[一作]` (Fraunhofer Institute IAIS), T. von Landesberger `[通讯]` (University of Cologne)

**通讯引用:** 3112 | [OpenAlex ID](https://openalex.org/A5015182248)

**关键词:** `Human-Computer Interaction` `Graph` `Tabular` `Time Series` `Text`

提出了一个通用的视觉分析框架，用于从领域无关的事件和链接中检测、描述和评估跨领域的连锁传播结构。 创新点包括：①利用领域适配器将不同来源的数据统一为事件与有向链接；②在无因果假设下构建“待定”t-cascade并提供可调的滞后窗口；③设计面向大规模连锁的描述符集合和基于图motif的结构相似度；④记录推理过程的发现与评估，支持可追溯性。 主要技术手段是事件图构建与可达性分析、图论的弱连通分量与循环收缩、motif符号化与n-gram统计、余弦相似度、层次聚类、Web前端可视化交互。 在五个领域分别使用了：德国铁路延误数据、npm软件发布记录、美国联邦贸易政策文档、多瑙河流域水文流量、学术文献引用网络（scagnostics 研究主题）。 对比方法：在每个领域通过不同的链接类型和滞后窗口设置，观察t-cascade数量、大小与结构分布变化；性能方面未给出数值评估，但示例展示了框架能够在数千条事件上完成检测与可视化。 局限性包括：结果高度依赖适配器提供的事件与链接；t-cascade仅表示可达性，不保证因果传播；描述符和相似度方法尚未经过鲁棒性评估；时间精度有限，可能影响序列和速度的判断；缺乏用户研究与性能基准。

---

## 159. GateCheck: Executable Semantic Contracts for Silent Failures in Learned Gates and Attention Components

**arXiv ID:** 2612.04394 | [PDF](https://arxiv.org/pdf/2612.04394v1)

**作者:** Siddhant Agarwal `[一作]` `[通讯]` (Indian Institute of Information Technology), Siddhant Agarwal (Indian Institute of Information Technology)

**关键词:** `Software Engineering` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

提出并实现了 GateCheck——一种可执行的语义契约，用于检测神经网络门控与注意力组件的潜在无声错误。 创新点在于将动态行为、前向/后向梯度连通性、批次隔离以及声明的影响/不变性等多维契约统一为一套可执行检查，并在受控实验中实现 100% 的检测率。 使用可执行契约技术（runtime/shape、finiteness、non-constancy、input response、forward effect、gradient connectivity、batch independence、option influence、protected-input invariance），并在 PyTorch 与 JAX 两大框架下验证一致性。 使用自定义合成数据、五个公开补丁样例以及 Cheng 对比增强 T1 脑肿瘤影像数据集进行评估。 与仅基于运行时/形状检查的方法相比，GateCheck 在 17,280 次受控执行中召回率与特异性均达到 100%，而传统方法仅 9.5%；在公开补丁测试中所有 5 个缺陷均被检测到，修复版本通过。案例研究中，修复后的单通道 softmax 门恢复功能，但未显著提升 Dice 分数。 局限性包括受控基准与控制设计可能带来的偏差、仅覆盖有限的门控类型和公共补丁样本、缺乏对真实历史缺陷的全面覆盖、未测试量化、分布式训练及加速器环境，以及案例研究的数据规模与外部验证不足。

---

## 160. A dataset of scheduled railway and ferry services from Japan's 1925 national timetable

**arXiv ID:** 2612.05050 | [PDF](https://arxiv.org/pdf/2612.05050v1)

**作者:** Hiroki Ouchi `[一作]` (Nara Institute of Science and Technology), Shota Yamamoto `[通讯]` (Tokyo Metropolitan University)

**关键词:** `Digital Libraries` `Large Language Model` `Text` `Tabular` `Time Series`

构建了日本1925年国铁时刻表的历史GTFS数据集，覆盖日本本土、朝鲜、台湾及其与满洲、中国、俄远东的连通线路，并提供源文本、标准化记录、GTFS feed及衍生表，供研究者计算行程时间、可达性及历史交通网络分析。 首次将完整的历史时刻表数字化为可直接使用的GTFS格式，采用人机协作自动转录、统一时区与时间格式、处理多次列印与通过车的识别、对站点坐标赋值并记录来源，生成可追溯的多层数据结构。 使用Claude LLM 自动转录与校验、Python 与 gtfs-kit 进行数据集成与 GTFS 生成、自动化一致性检查脚本、坐标估算与检验、标准化规则与手工校对。 原始数据来自 1925 年《蒸汽机车时刻表》四月版；通过人工与 LLM 合作转录后得到源-faithful transcription、集成记录、约10,000 次行程的 GTFS feed 以及多张衍生表。 对 GTFS 进行 MobilityData GTFS Validator、gtfs-kit、partridge 验证；使用自制行程规划器、pyraptor 及 OpenTripPlanner 进行行程规划测试，检验行程正确性与一致性。结果大部分查询一致，差异主要来自频次假设与路由算法，表明数据质量高且可用于大规模分析。 坐标精度仅适合网络级分析，无法满足精细定位需求；时区转换假设可能存在误差；频次服务以模板估算，缺乏实际时刻；站名与地区标签仅在部分站点体现；非每日服务与定日期航线需通过衍生表单独处理，限制了直接使用的完整性。

---

## 161. PAT: A Local Physical Agent That Teaches Its Own VLA

**arXiv ID:** 2612.04896 | [PDF](https://arxiv.org/pdf/2612.04896v1)

**作者:** Juyi Lin `[一作]` (Northeastern University), Yanzhi Wang `[通讯]` (Northeastern University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Large Language Model` `Knowledge Distillation` `Multimodality`

本文提出一种本地自引导的层次式机器人系统，先将云端 orchestrator 蒸馏为本地 VLM，然后在其成功轨迹上仅用 VLA 自己的动作进行 supervised fine‑tuning，从而在不依赖云 API、无演示数据的前提下提升 VLA 的执行效果。 创新点包括：①把 orchestrator 蒸馏为可本地运行的 VLM，实现全流程本地化；②使用 VLA 自己的成功 episode 作为训练数据，消除对演示或奖励模型的需求；③利用零样本 VLM 对 episode 进行成功筛选，进一步降低对模拟器判定的依赖；④在多种仿真器、机器人和 VLA 之间验证蒸馏与自引导的迁移性。 采用的技术包括：视觉‑语言‑动作模型 π_0.5‑DROID；Qwen3.8‑27B 作为本地 orchestrator；OpenPi supervised fine‑tuning；任务生成器构造多样化的机器人任务；基于子目标的标签体系；零样本 VLM（Qwen3.8‑27B）用于 episode 成功判定。 使用的数据集涵盖多款仿真器与任务集：RoboLab（RoboVoLo、RoboLab‑120、RoboLab‑Vague、RoboLab‑Gen‑243/729）、LADDER（RoboLab‑Long、WidowX suites）、MolmoSpaces、LIBERO‑Plus、LIBERO‑MAX Lite、DOMINO 等。 实验与对比方法：与冻结 VLA、EXIMO‑style fine‑tuned VLA、全局蒸馏的 VLA 以及零样本 orchestrator 进行对比。结果显示，在所有基准上均显著提升，最多提升 21.5pp；RoboVoLo 任务从 12.4% 提升至 33.9%；自引导 VLA 在新生成任务上提升 8–13pp；在 MuJoCo、SAPIEN、Genesis 等其他仿真器和不同 VLA 上也保持优于零样本对照。 局限性包括：仍需先依赖云端专家 orchestrator 进行蒸馏；在某些复杂场景下工具调用率低，恢复能力有限；对极端视觉遮挡、极其复杂规划的鲁棒性尚未充分验证；实验主要在仿真环境中完成，真实机器人上的性能与部署仍待进一步验证。

---

## 162. Copanion: Towards a Trustworthy Autonomous Research Agent

**arXiv ID:** 2612.04936 | [PDF](https://arxiv.org/pdf/2612.04936v1)

**作者:** Xiaohe Bo `[一作]` (Renmin University of China), Xu Chen `[通讯]` (Renmin University of China)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Benchmark`

开发了一个名为Copanion的自治研究代理，能够在没有人工干预的情况下完成从问题定义到实验验证、论文撰写等完整科研流程。 创新点在于将自我改进、可审计性和人机协同三大原则融合进代理设计，推出了PIME多目标搜索+洞察驱动的进化机制、结构化证据合同与自动验证、交互式Generative‑UI报告以及预算感知执行与人类主动/被动调度。 主要技术包括Pareto指导的树搜索与UCT、经验洞察提取、Python自动化验证、LLM交互式报告生成、自然语言调度与时间预算注入等。 实验使用的公开数据集包括Scientist‑Bench（CIFAR‑10/100等图表示学习与向量量化任务）、MLE‑bench（75个ML工程任务）、FLAME推荐数据集和PostTrainBench的GPQA问答集。 与Codex、Copilot、AI‑Scientist‑v2、AutoResearchClaw、DeepScientist等基线相比，Copanion在Scientist‑Bench的论文评审总分提升7.0%，MLE‑bench的Any Medal Rate达到65.78%（高于顶级66.44%基线），推荐系统平均得分0.1328高于Codex 0.1316，LLM后训练GPQA准确率提升至50%（Codex仅28%），同时证据完整率提升至87%，检查成本下降至2.55读文件。 局限性包括对LLM推理的高度依赖，缺乏深层假设驱动的实验规划，计算和时间成本仍高，对新领域问题发现与优先级排序的支持有限，未来需进一步优化效率并扩展到多代理协作。

---

## 163. Shifted in Training, Recovered at Inference: Recentering Thinking Models in Privileged On-Policy Self-Distillation

**arXiv ID:** 2612.04920 | [PDF](https://arxiv.org/pdf/2612.04920v1)

**作者:** Ruijie Wang `[一作]` (University of Zurich), Michael Krauthammer `[通讯]` (University of Zurich)

**关键词:** `Computation and Language` `Knowledge Distillation` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

对已训练的思考模式 LLM 进行 On‑policy self‑distillation 后，发现学生模型相较于基模型存在激活偏移，并提出无训练的 Recenter 方法在推理时移除该偏移以缓解性能下降、参考幻觉与重新考虑不足。 首次揭示 OPSD 学生在思考模式下的层级激活偏移，并提出通过仅一次前向推断测量并在推理时减去该偏移的训练无关修正技术。 利用残差流比较、偏移向量估计（一次性估计与逐层估计）以及在推理时逐层减去偏移的 Recenter 机制；在实验中使用 LoRA 适配器和全参数训练。 训练使用 OpenThoughts‑Math‑30K 参考解答，评估在 120 题数学竞赛集（AIME 2024–2026 与 HMMT 2025）以及 240 条评判样本。 与基模型、无训练修正、以及 Answer‑only、Purified 与 AD‑OPSD 等训练基方法对比；Recenter 在完整预算下恢复或略高于基模型精度，短预算下保留 58–95% 的提升，显著降低 56–75% 的参考幻觉，并恢复 35–63% 的重新考虑词汇。 仅在英语数学题验证；行为问题虽缓解但未完全消除；需要访问学生与基模型的残差流，限制闭源模型的可用性。

---

## 164. Taxonomy-Guided Sparse Autoencoders for Biologically Meaningful Concepts

**arXiv ID:** 2612.04671 | [PDF](https://arxiv.org/pdf/2612.04671v1)

**作者:** Fangxun Liu `[一作]` (Ohio State University), Wei-Lun Chao `[通讯]` (Boston University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Classification` `Transformer` `Auto Encoder` `Contrastive Learning` `Image`

研究稀疏自编码器（SAE）在无监督条件下从动物图像中自动提取视觉特征，并通过弱监督方式引入分类学信息以指导特征学习。 提出GroupTopK激活函数，利用多层次分类学层级动态分配稀疏激活，鼓励同类组共享特定特征，同时保留样本特定信息，显著提升对稀有族群的特征覆盖。 采用稀疏自编码器、DINOv3 ViT‑L/16 的密集图像特征、GroupTopK、Matryoshka SAE、TopK 与 BatchTopK 等技术。 在 iNaturalist 2021 Animalia 子集（约144万张图像，5388个物种）上进行主要实验，同时在 ImageNet 的 BREEDS 结构化子集上验证方法的通用性。 通过对比 TopK、BatchTopK 基线，使用“taxon latents”“taxa covered”等指标评估；GroupTopK 在长尾族群的特征数量提升约2.0–3.1倍，族群覆盖率提升 2.1–2.8 倍，长尾族群覆盖率提升 5.4–7.1 倍，表明显著性能优势。 仍依赖已标注的分类学树，无法处理完全未知或无层级结构的数据；对样本极少的稀有族群虽有提升但仍受限于训练样本；扩展到更深层级或跨域时需要进一步验证与改进。

---

## 165. ConVeRT: Verifying Offline VLM Constraints for Weather-Aware Driving Policy Fine-Tuning

**arXiv ID:** 2612.04460 | [PDF](https://arxiv.org/pdf/2612.04460v1)

**作者:** Hao Cheng `[一作]` (University of Central Florida), Xishun Liao `[通讯]` (University of Central Florida)

**关键词:** `Robotics` `Autonomous Driving` `Transformer` `Vision Language Model` `Reinforcement Learning` `Large Language Model` `Image` `Point Cloud` `Text`

本文提出了一套离线流程：冻结的视觉-语言模型（VLM）对 nuScenes 场景进行推理，生成场景依赖的驾驶约束；随后使用规则检查器筛选这些约束；再将通过验证的约束投放给 RL 规划器进行 PPO‑Lagrangian 微调，最终部署时仅运行微调后的规划器； 创新点在于将大型 VLM 的语义推理能力转移到 RL 规划器的约束学习上，实现了场景自适应的约束生成，并用简单规则检查器保证安全门槛； 主要技术包括：冻结的 Qwen3.8 VLM 生成约束、规则式验证器、CMDP 框架、PPO‑Lagrangian 的约束优化、CARLA 仿真环境与 nuScenes 数据集； 使用的数据集有：nuScenes 用于 VLM 约束生成；CARLA 的 Town01–Town10HD 作为训练与评测场景； 对比方法：在多个实验组（B0–M3）中比较奖励仅微调、手写天气表和 VLM 生成约束，并通过成功率、驾驶得分、碰撞率、红灯违规率等指标评估；实验显示 VLM 约束在低乘数上与手写表获得相近驾驶得分，但碰撞率更低、红灯违规率更低； 局限性包括：仅使用三次随机种子、手工设定乘数上限导致约束饱和、规则验证器简化、未验证 VLM 约束在 CARLA 上的通用性、缺乏统计显著性检验、未在未见地图上验证。

---

## 166. QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval

**arXiv ID:** 2612.04768 | [PDF](https://arxiv.org/pdf/2612.04768v1)

**作者:** Zhoucai Tang `[一作]` (Chongqing University), Ning Wang `[通讯]` (Chongqing University)

**关键词:** `Computation and Language` `Retrieval` `Graph Neural Network` `Graph` `Text`

提出了 QS-Graph 框架，用于大规模工具检索，在索引阶段通过查询示例（query‑shot）与工具图结构进行双重增强，生成多意图原型并注入残差结构信息。 创新点在于：① 在索引时完成 Query‑Shot Intent Fusion，保持多样化意图原型并以工具文档为锚点；② 引入 Residual Graph Propagation，既利用工具图的层级与协作关系，又通过残差门控保留原始语义；③ 全过程不需在线 LLM 调用或图遍历，极大提升检索效率。 技术包括：合成/采样查询示例、球面 K‑means 聚类得到意图原型、文档锚点融合、构建域‑类别‑工具层级工具图、基于残差的图传播、原型向量索引以及基于 softmax 加权的检索得分。 使用的数据集为 ToolBench（G1 子集）和 ToolRex（Web、Code、Customized 三域），对工具集合共 44,453 条文档进行实验。 与 BM25、TF‑IDF、Dense、Re‑Invoke、TGR、ToolLLM Retriever 等基线对比，QS‑Graph 在 ToolBench 上无监督下已超过监督式 ToolLLM Retriever，在 ToolRex 上在所有域均取得 SOTA，尤其在 Recall@K、NDCG@K 与 Completeness@K 上显著提升。 局限性：对冷启动工具依赖合成查询示例；工具图的层级与协作关系需要人工或 LLM 生成，维护成本较高；在极大规模工具库时，原型索引与图传播的存储与计算开销仍需进一步优化。

---

## 167. TraceScope: Tracing Failures from Evidence to Decision in Upper-GI Endoscopy

**arXiv ID:** 2612.05242 | [PDF](https://arxiv.org/pdf/2612.05242v1)

**作者:** Zhenyu Yi `[一作]` (DAMO Academy, Alibaba Group), Ling Zhang `[通讯]` (DAMO Academy, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

提出了一个面向上消化道内镜的六任务评测基准，结合报告导向目标、视觉证据和共享临床规范，实现了从局部感知到临床合成再到规则驱动决策的阶段化评估； 创新点在于：①将任务、证据与临床规范对齐，构建“证据-临床单元”一致的评价体系；②设计了两条同案诊断轴（证据呈现与诊断级联），系统探测不同信息接口对诊断的影响；③通过多源数据、自动化链条生成与裁定，保证评测可重复且严格； 采用多模态大型语言模型（MLLM）评估平台、自动化报告处理器、视觉验证器和规则门控链生成器，结合多种评价指标（准确率、平衡准确率、语义评分等）； 使用了来自4,893例上消化道内镜检查的真实图像与报告，构成9,106条任务条目，并在1,220例可用病例上进行同案诊断轴测试； 与22个公开和专有MLLM以及双盲内镜医师参考进行对比，发现不同模型在局部任务上表现优异，但在报告生成和精确指南决策上存在显著差距； 局限性包括：基准仅覆盖上消化道内镜场景，缺乏多中心、多语言通用性；评测受限于手工标注与规则门控，可能未覆盖所有临床细节；模型在规则遵循与诊断准确性之间存在冲突，需要进一步研究平衡方法。

---

## 168. UniKey: Keypoints as a Unified Interface for Scalable Data Generation and Policy Learning

**arXiv ID:** 2612.05265 | [PDF](https://arxiv.org/pdf/2612.05265v1)

**作者:** Yuan Fang `[一作]` (Columbia University), Yunzhu Li `[通讯]` (Columbia University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision Language Model` `Reinforcement Learning` `Optimization` `Image` `Video` `Multimodality`

使用统一的关键点接口，自动监控机器人执行并在检测到偏离时由运动规划器生成纠正示范，从而实现无人工干预的自我纠错。 创新点在于把关键点作为统一的高层任务表示，既能用于规划也能用于在线检测偏离，并通过阶段和步进级别的误差定位自动生成针对性纠正数据，显著提升数据效率并实现零样本真实世界部署。 采用基于关键点的约束优化运动规划（双重退火+SLSQP求解），视觉-语言模型生成多阶段关键点程序，自动失败检测（阶段级与步进级），以及策略微调与域随机化技术。 在三项真实任务（杯子挂、鞋子翻转/排列、碗勺子排列）以及RoboTwin基准中的十项仿真任务上进行评估，并使用从稠密采样得到的初始演示数据集。 与稠密采样基线相同的初始数据和预算进行对比，实验显示 UniKey 在相同累计数据量下的成功率提升速度更快，数据效率提升约 2.65 倍，最终在仿真与真实世界均实现接近 100% 的成功率。 依赖于对齐精确的仿真器和刚体关键点假设，若仿真误差或柔性物体导致关键点约束失效，纠正数据可能不准确；未来需探索更通用的仿真或视频模型以及强化学习专家以扩大适用范围。

---

## 169. Learning Spatial Representations with Distance Fields for Diffusion-Based Local Navigation

**arXiv ID:** 2612.04982 | [PDF](https://arxiv.org/pdf/2612.04982v1)

**作者:** Eunjin Son `[一作]` (Jeonbuk National University), Sang Jun Lee `[通讯]` (Jeonbuk National University)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Representation Learning` `Diffusion model` `Image` `Time Series` `Benchmark`

设计了一种基于扩散模型的局部导航框架 DifiNav，利用历史深度观测构建机器人中心的鸟瞰图 (BEV)，并在 BEV 上注入距离场 (ESDF) 信息，同时引入可微碰撞能量正则化，使得轨迹生成过程直接考虑障碍物间隙。 创新点包括：1) 将距离场信息融入 BEV 表征和轨迹生成；2) 通过可微碰撞能量正则化在训练阶段直接鼓励生成安全轨迹；3) 采用目标条件 BEV 读取实现高效空间上下文提取，减少对完整 BEV 的依赖。 技术手段：条件扩散模型（B-spline 轨迹表示）、学习式 BEV 投影、ESDF 预测与监督、可微碰撞能量正则化、DPM‑Solver++ 推理、基于 ESDF 的轨迹评估与选择。 使用 InternVLA‑N1 System‑1 基准（ClutteredEnv 和 InternScenes），在 Isaac Sim 收集的 454 条专家轨迹进行训练，评估阶段使用 2000 条测试轨迹（10 场景/类别 × 50 任务）。 与 iPlanner、ViPlanner、NavDP、SanD‑Planner 等现有学习式局部规划器在同一 2000 条评估场景下对比，使用 Success Rate (SR) 和 Success weighted by Path Length (SPL) 评价。DifiNav 在所有环境类别均取得最高 SR/SPL，尤其在 Hard/Commercial 等复杂场景中相较第二佳方法提升 4.6–6.8% 的 SR，且路径效率保持不变。 局限性：1) 依赖预先构建的 3D ESDF，真实场景中对传感器误差的鲁棒性未知；2) 需要多帧深度与姿态历史，计算和存储成本相对较高；3) 对极端动态障碍或高噪声环境的性能尚未充分验证。

---

## 170. Automated 3D Damage Mapping of Historical Covered Timber Bridges Using Multi-View UAV Imagery

**arXiv ID:** 2612.04619 | [PDF](https://arxiv.org/pdf/2612.04619v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 171. ShatterNet: Progress-Dependent Parameter Sharing for Multi-Agent Reinforcement Learning

**arXiv ID:** 2612.04531 | [PDF](https://arxiv.org/pdf/2612.04531v1)

**作者:** William Stone `[一作]` (Brown University), Leo Kozachkov `[通讯]` (Brown University)

**关键词:** `Machine Learning` `Reinforcement Learning`

设计了一种进度依赖的参数共享策略，在训练初期保持全共享，随后根据参数变化速率(C-score)与梯度冲突(ANC)逐步将共享神经元拆分为各智能体独立网络，拆分是永久性的； 创新点在于：① 采用基于参数相对变化速率的C-score动态控制拆分时机；② 将梯度冲突度量结合到神经元级别优先拆分；③ 通过逐步、一次性拆分实现从全共享到无共享的平滑过渡，充分利用两种极端的优势； 核心技术包括：C-score（相对参数变化率）与其EMA；梯度冲突ANC（改进的PCGrad/GradPS指标）；MATD3强化学习框架；以及MaMuJoCo连续控制基准环境； 使用了MaMuJoCo连续控制基准集（标准11个环境加自定义高Agent数环境），涵盖不同Agent数与异质性场景； 与六种基线参数共享策略（FuPS、NoPS、SePS、Kaleidoscope、GradPS、Prism）在IQM+95%置信区间下对比；实验显示在所有测试环境中，所提策略匹配或优于基线，尤其在中等异质性环境中表现最为突出； 局限性：仅在连续控制任务中验证，离散任务的适用性未知；只桥接了FuPS和NoPS，未探究对其他策略的扩展；拆分导致参数量增长，可能影响资源消耗；

---

## 172. In a New Light: Recursive Goal Branching for Scientific Discovery

**arXiv ID:** 2612.05089 | [PDF](https://arxiv.org/pdf/2612.05089v1)

**作者:** Zijie Xing `[一作]` (Dalian University of Technology), Hangwei Qian `[通讯]` (A*STAR)

**关键词:** `Machine Learning` `Drug Discovery` `Protein Structure Prediction` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了Recursive Goal Branching（RGB）框架，递归地从未充分探索的观察中生成独立目标，在干净上下文下进行目标搜索并收集证据，以提升科学发现代理的整体性能。 创新点在于将探索维度从固定目标的轨迹搜索扩展到独立目标空间，通过观察锚定、结构化变异（scope refinement、counterfactual inversion、structural extrapolation）和前瞻性代理评分（任务效用、目标冗余、证据增益）实现更高效、更具多样性的探索。 技术手段包括基于LLM的探索代理、观察驱动的目标生成与变异、三指标前瞻性评分、递归分支调度以及最终的Solver集成，全部在干净上下文中执行。 实验使用了ASI-Bench B3、HeurekaBench-Lite和GeneBench-Pro三个公开科学任务基准。 与通用工作流（ReAct、Claude Code、RLM、CLM）以及推理时间扩展基线（Parallel Explore、RSA）对比，RGB在ASI-Bench B3上平均得分48.01，超过RSA（45.84）和Parallel Explore（44.94）；在HeurekaBench-Lite上得分3.727，优于Parallel Explore；在GeneBench-Pro的多次尝试中pass@5达49.13，显著高于Parallel Explore的40.00。 局限性包括：对每个分支执行完整探索所需的计算成本较高；递归参数（分支宽度与深度）为固定预设，缺乏自适应分配策略；报告以文本形式传递，可能导致跨轨迹细粒度关系的丢失，未来可考虑使用结构化证据图。

---

## 173. From Quantity to Quality: Cross-Domain Spatial-Temporal Imputation for Water Quality Data with Missing Values

**arXiv ID:** 2612.04786 | [PDF](https://arxiv.org/pdf/2612.04786v1)

**作者:** Kexin Zhang `[一作]` (University of Southern California), Kaize Ding `[通讯]` (Northwestern University)

**关键词:** `Machine Learning` `Domain Adaptation` `Graph Neural Network` `Transformer` `Diffusion model` `Score-based Model` `Time Series` `Graph` `Tabular`

提出 Capri，一个基于条件扩散概率模型的跨域空间‑时间缺失补全框架，利用水量的稠密观测信息补齐稀疏的水质指标； 创新点在于将共享的图神经网络与域特定的 Transformer 结合，并通过空间相关矩阵对齐与低频时间对齐两层对齐机制实现跨域知识迁移，源域仅用于训练，推理时无需源数据； 采用条件扩散概率模型（DDPM）、Diffusion Graph Convolution（DGC）、域特定 Transformer、空间相关对齐和频域低频对齐等技术； 使用 USGS 西里湖盆地（Maumee River）监测网络的 SSC、NO3、TP 三个水质指标与水量 Q 的同一站点日数据； 与多种基线（转移学习、空间‑时间缺失补全、传统扩散模型等）对比，在块缺失情形下 Capri 在 6 种评估指标中大多取优，平均相较最强基线降低约 2.77% RMSE，单个指标 Q→SSC 块缺失最高提升 8.99%； 局限性包括仅在单一流域进行验证，未考察不同地理或气候条件下的泛化；高峰事件错误可能对决策产生影响；缺乏物理约束和模型可解释性。

---

## 174. Whose Taste Is It Anyway? How Visual Preference Models Represent Individuals

**arXiv ID:** 2612.05377 | [PDF](https://arxiv.org/pdf/2612.05377v1)

**作者:** Selin Dursun `[一作]` (Augmentation Company), Pattie Maes `[通讯]` (MIT Media Lab)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

本文通过对公开的 PAMELA 与 TASTE 视觉审美判断数据集进行二次分析，评估个体化偏好模型相对于人群参考模型的预测提升，并探讨味道特征向量的可重复性、比较集合构造对模型表现的影响以及自然语言描述性偏好档案的可预测性。 创新点在于：①首次系统化比较个体化模型与任务特定人群参考在两种视觉任务（个人美学评分与专业设计评估）中的效益差异；②提出并验证了“群体相对”方向可靠性诊断与个体化收益的关联；③通过重新划分同一组训练比较集，揭示了证据组织方式对偏好向量可重复性与预测精度的显著影响；④扩展评估到自然语言偏好档案，检验其在无图像历史条件下的预测信息保留。 使用的技术包括：基于预训练 Qwen3‑VL‑Embedding‑2B 的图像特征提取；对图像特征空间中偏好方向的线性投影预测；交叉验证的分割与重采样；Spearman 相关分析评估可靠性与收益关系；对自然语言偏好档案的 Prompt‑based 生成与评分；以及 Bootstrap 置信区间估计。 使用的数据集为：PAMELA（199 人、5,077 张 AI 生成图像的美学评分，约 69,904 条单图评分）和 TASTE（10 位专业设计师在 160 个设计简报下，对四个候选设计进行对比排序，形成 45 个设计‑准则单元）。 与人群参考模型比较时，PAMELA 个体化模型在 60–80% 的样本上平均提升 5.2%（置信区间 4.5–5.9%），而在 TASTE 上提升 2.3%（置信区间 0.9–3.8%）。在自然语言档案实验中，基于图像评分的个体化条件与非个体化控制相比均提升约 5% 的预测准确率；但在不同构建方式（直接图像评分、图像描述、描述生成）之间未发现显著差异。对比随机与紧密聚类的比较集合时，紧密聚类降低了 1.35% 的预测准确率并将方向一致性降低 0.30。 主要局限包括：①所有分析均为回顾性二次分析，未涉及新用户的在线交互与实时反馈；②个体化模型的收益提升在某些人群中为负，短期可靠性诊断难以准确预测个体收益；③比较集合的重组仅在已有记录上实验，无法直接说明人类对不同比较集的感知与参与度变化；④自然语言档案评估使用的 Prompt 与模型固定，未检验其对不同人群的泛化性；⑤数据集样本不具代表性（PAMELA 选取高评分者，TASTE 仅两组设计师），可能导致结果受样本偏差影响。

---

## 175. Discovering Functional Clusters in Relational Databases with Probabilistic Compatibility

**arXiv ID:** 2612.04857 | [PDF](https://arxiv.org/pdf/2612.04857v1)

**作者:** Shiyuan Liu `[一作]` (University of Technology Sydney), Ying Zhang `[通讯]` (University of Technology Sydney)

**关键词:** `Databases` `Transformer` `Large Language Model` `Contrastive Learning` `Tabular` `Graph`

本文提出一种两阶段的功能聚类框架 MODA，用概率兼容性模型在单一分辨率上推断默认表聚类，并通过贪心加权集合包装将聚类组织成多层树形结构，实现多粒度功能视图。 创新点在于：①将表的语义表示与外键结构联合建模，通过隐式上下文角色评估表之间的功能兼容性；②提出一种可变形的概率兼容性目标，兼顾语义与结构；③针对多粒度组织问题，设计自适应阈值、增量扩展与贪心集合包装，给出近似保证。 技术主要包括：基于 Qwen3-8B 生成表描述，使用 all‑mpnet‑base‑v2 进行对比学习与三元组微调；隐式角色建模的概率图模型；变分推理与最大化兼容性分数；贪心加权集合包装算法；以及 LLM（DeepSeek‑V3）评估功能兼容性。 在六个真实数据库模式上评估：TPC‑E、Stack Exchange、AdventureWorks、MusicBrainz、Magento 以及 GitLab（1113 表）。 与四个基线（ComDet、Node2Vec、ClustCom）和最强基线 Schuyler 进行比较，使用 ARI、AMI、定向模块化 Q 以及 LLM 兼容性评分。实验表明 MODA 在宏观 ARI 上提升 45%（从 0.319 到 0.525），AMI 提升 31%（从 0.494 到 0.649），并在大多数数据集上排名第一；多粒度树构建相较于层次聚类在 ARI、AMI、Q 和 LLM 评分均优于基线；在最小化计算成本方面，在 GitLab 上总耗时 19 分 20 秒，比 Schuyler、Node2Vec、ClustCom 更快。 局限性包括：①仍依赖于预训练语言模型和 LLM 生成描述，受生成质量影响；②兼容性模型假设正态分布与独立性，可能不适用于极端结构；③多粒度树的贪心算法在某些极端情况下可能偏离全局最优；④在极大规模（>10k 表）时，变分推理与候选生成的计算量仍显著；⑤缺乏真实的多粒度参考层次，导致多粒度评价主要依赖主观 LLM 打分。

---

## 176. Context discovery for digital service chain with OpenC2

**arXiv ID:** 2612.05353 | [PDF](https://arxiv.org/pdf/2612.05353v1)

**作者:** Silvio Tanzarella `[一作]` (Politecnico di Torino), Matteo Repetto `[通讯]` (Consiglio Nazionale delle Ricerche)

**关键词:** `Cryptography and Security` `Graph` `Benchmark`

开发并验证了一种基于OpenC2的上下文发现协议，能够递归查询Context Providers并构建多网络、多域的数字服务链上下文图； 首次为OpenC2定义了专用的上下文发现Profile（ctxd），实现了统一的查询与返回语义，并通过Actuator Manager实现对OpenStack与Kubernetes环境的自动发现； 采用OpenC2协议与语言、Python实现库、Actuator Manager模式、OpenStack/Kubernetes API、MQTT/HTTPS传输、JSON schema验证、pytest单元测试及5G核心测试环境； 使用自建实验环境中的服务链数据（OpenStack虚拟机、Kubernetes容器、5G核心网络及边缘服务）进行验证； 通过功能验证（完整服务链发现）、实现测试（34项数据类型测试全部通过）以及语义测试（序列化/反序列化验证）证明协议正确性；未给出具体性能指标，仅说明能够正确更新服务图； 目前仅支持OpenStack与Kubernetes，缺乏对IoT、NFV/SDN等场景的支持；实现采用Actuator Manager，未嵌入本地安全功能；缺乏事件驱动通知机制，需周期轮询；缺乏大规模或实时性能评估。

---

## 177. The Second Life of a Human Decision: Nudging and Automation in Dependency Maintenance

**arXiv ID:** 2612.04419 | [PDF](https://arxiv.org/pdf/2612.04419v1)

**作者:** Matthew Jin `[一作]` (Microsoft), Gabriel Castro `[通讯]` (Microsoft)

**关键词:** `Software Engineering` `Recommendation System` `Optimization` `Reinforcement Learning from Human Feedback` `Tabular` `Time Series` `Sequential`

研究微软Dependabot部署中，通过Teams提醒（Nudger）促使人类开发者对依赖更新PR做决策，并将这些决策转化为训练标签，从而影响后续自动化审批与关闭模型（Acceleration、Suppression、Auto Merge）的决策过程。 首次系统性量化了通知对人类决策、训练标签生成、模型重训练及后续自动化政策的反馈循环影响，展示通知机制如何通过生成训练数据改变自动化决策的覆盖率与效果。 采用了Hazard模型（complementary log-log），Survival-weighted g-computation，AUC与precision frontier评估，回归不连续性（RDD）与shadow-period投影，结合Microsoft Azure DevOps的Telemetry与模型训练框架（LightGBM、Ensemble）。 使用了60,507个Dependabot PR（9,489仓库）在2025年5月至12月的生产数据，其中包含Nudger发送记录、PR生命周期事件、自动化处理结果以及模型训练标签。 通过对比含有Nudger生成标签与移除这些标签的两个“世界”进行模型重训练与阈值选择，评估AUC差异（≈0.018）和政策覆盖率变化（Acceleration减少约19个百分点，Suppression增加约4个百分点），表明训练标签对政策选择有显著影响。 限制包括：Nudger未随机化；仅观察可记录的PR活动，未能完全衡量开发者工作量；标签移除采用估计率而非个体标签；shadow-period投影假设得分-结果关系稳定；结果仅来自微软单一平台，可能缺乏普适性。

---

## 178. Can Graph Neural Networks Learn Colorful $k$-Path?

**arXiv ID:** 2612.05095 | [PDF](https://arxiv.org/pdf/2612.05095v1)

**作者:** Xingzhi Dai `[一作]`, Yuekai Zhai `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Graph`

在这篇论文中，作者研究了如何仅利用最终标签（无中间动态规划状态的监督）训练图神经网络（GNN）来学习图算法，主要以彩色k‑路径终点问题为例； 创新点在于证明：1）随机初始化的Max‑GNN在足够宽度下能将所有可观测的Max邻域展开类型映射为不同的向量；2）经过固定随机ReLU特征层后，这些类型向量在特征空间中可被线性分离；3）只训练最终线性读出层，梯度下降即可在足够迭代次数后获得零训练误差；4）提出了不可避免的“金字塔”宽度下界，证明即便训练所有层也需此类宽度； 主要技术包括：随机高斯初始化的Max‑GNN层、最大聚合与随机投影的组合分析、几何凸度量（半径与凸间距）理论、随机ReLU特征层的可分性证明、以及对梯度下降收敛的凸光滑分析； 论文不依赖公开数据集，而是以彩色k‑路径等组合优化问题的理论构造作为实验对象； 由于研究重点在理论证明，作者并未给出数值实验对比；理论结果表明只要满足类型覆盖且宽度满足指数（金字塔）上界，训练后的模型在所有可观测类型上都能达到完美分类； 局限性包括：1）宽度需要满足指数级（金字塔）上界，实际实现时可能过大；2）仅在类型覆盖样本下保证完美学习，缺乏对样本缺失的鲁棒性；3）仅证明了只训练读出层的可行性，尚未证明联合训练中间层可在更小宽度下完成同样任务；4）实验验证仅为小规模彩色路径实验，缺乏广泛的数据集和基准比较。

---

## 179. QUEST: Q-Learning for Uncertainty-Guided Efficient Search Teams

**arXiv ID:** 2612.04948 | [PDF](https://arxiv.org/pdf/2612.04948v1)

**作者:** Arsh Verma `[一作]` (Carnegie Mellon University), Jeff Schneider `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Graph Neural Network` `Graph`

提出一种去中心化的图卷积 Q 学习框架，机器人在共享信念图上自主异步选择路径，从而高效完成大规模场景的目标搜索。 创新点在于：①将决策视为对“后路状态”价值的评估，考虑团队未来行为；②引入“索赔图”将同伴已承诺的覆盖区域编码进状态；③使用单一的图注意力网络即可同时处理单机、同质团队和异质 UAV‑UGV 队伍；④训练过程中采用变量持续时间的选项动作和异步奖励，提升对预算约束和路径长短的权衡。 核心技术包括：图注意力网络（Graph Attention Network）做节点特征学习；双网络 DQN（Double‑DQN）与 Polyak 平滑目标网络；异步奖励设计与半马尔可夫决策；共享信念更新和索赔图构造；多类型策略头实现异构平台兼容。 使用四个 30×30 的人工控制地图（包含紧凑与开放拓扑）以及一张真实森林场地的数字地图进行训练与测试；目标物体以不同概率布置，传感噪声与移动成本随平台和范围变化。 与随机、EIG、NATS、BC 复制、在线规划器等基线对比。实验显示：在同质队伍中 F‑score 由 0.875（最强基线）提升至 0.910；团队规模增大时优势翻倍；单机器人时提前找到目标；异质 UAV‑UGV 队伍在未见组合下仍取得 10% 较少行驶距离和 12% 较少冗余覆盖；在通信中断和机器人失效情境下仍保持正向领先。 局限性：仅在仿真环境中验证；地图规模相对有限；假设共享完整信念且同伴动作可知；对动态目标或障碍物的适应性未探究；部署到真实硬件需要进一步验证。

---

## 180. IC-Atlas: Benchmarking AI Agents for Chip Design from Specifications to Physical Layout

**arXiv ID:** 2612.04375 | [PDF](https://arxiv.org/pdf/2612.04375v1)

**作者:** Qingyao Yang `[一作]` (University of Hong Kong), Ngai Wong `[通讯]` (University of Hong Kong)

**通讯引用:** 5829 | [OpenAlex ID](https://openalex.org/A5072120057)

**关键词:** `Hardware Architecture` `Optimization` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出并评估IC‑Atlas基准，用于衡量AI代理在从规格到布局（数字与模拟）整个设计流程中的性能，并引入了优化轨迹质量（OTQ）度量。 创新点包括：① OTQ 能量化从历史检查点到最终交付的优化效率；② 统一的数字与模拟任务集、独立的功能/电气/物理验证流程；③ 在同一基准上同时评估交付质量和优化轨迹。 使用的大型语言模型（Claude Opus 5.5、GPT‑6 Astra 等）驱动的代理结合传统EDA工具（Yosys、OpenROAD、Magic、KLayout、ngspice 等）实现RTL、综合、布局、提取和仿真；同时实现自动化的功能、电气与物理验证。 数据集为 IC‑Atlas 33 个任务（24 个数字 + 9 个模拟），每个任务都有开放源代码参考实现、规格说明、PDK 与库，供代理在受限沙箱中开发并提交交付结果。 方法：在每个任务上对六个代理进行两轮跑（共 396 轮），记录交付质量（基于基准相对得分）与 OTQ；使用独立验证器评估功能、物理、能耗等指标。结果显示 Claude Opus 5.5 在数字和模拟域均取得最高交付质量（约 0.67 / 0.64）和 OTQ，最终合格率分别为 25.0% 与 35.2%。 限制：① 代理难以在多阶段设计中保持功能/电气/物理约束的耦合；② 交付时往往丢失先前已获得的可行性与质量；③ 诊断故障后修复效果不佳；④ 侧重局部优化导致全局失效；⑤ 工具调用与状态建模的准确性仍是瓶颈。

---

## 181. Trustworthy and Efficient Map-Free LiDAR Localization via Scan-Pose Alignment and Flow-Matching

**arXiv ID:** 2612.05240 | [PDF](https://arxiv.org/pdf/2612.05240v1)

**作者:** Haoze Chang `[一作]` (Xiamen University), Cheng Wang `[通讯]` (Xiamen University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Autonomous Driving` `Computational Efficiency` `Transformer` `Contrastive Learning` `Flow-based Model` `Ordinary Differential Equation` `Point Cloud`

提出了一个可插拔的自监督置信度估计模块SPAR和一种基于流匹配的高效LiDAR绝对位姿回归框架VeLoc，用于提升LiDAR定位的精度与实时性并实现可靠的失败检测。 SPAR通过将置信度问题转化为扫描-位姿对齐的对比学习任务，实现了定位方法无关且一次前向传播即可给出置信度；VeLoc利用流匹配将姿态回归建模为从高斯噪声到目标姿态的直线速度场，既保持高精度又显著加速。 核心技术包括：
- 对比学习+随机傅里叶特征（RFF）构造位姿嵌入；
- 双流架构（稠密点云Voxel + 语义图像）与负样本队列；
- 复合对比与排序损失；
- ViT + DINO特征提取与SOAP模块去除动态物体；
- 流匹配的条件速度场与ODE求解实现姿态迭代。 在NCLT和Oxford两个真实激光雷达数据集上进行评估。 与DiffLoc、SGLoc、LightLoc、HypLiLoc等SOTA方法对比，VeLoc在两大数据集上均实现了更低的平移/旋转误差，同时推理速度提升约3×；SPAR在错误剔除曲线和AUROC指标上优于方差、MC Dropout等基线，能够在首5%样本剔除时显著降低误差。 局限性包括：
- 在Oxford等极端动态或复杂环境下，SPAR对平移误差的剔除效果有限；
- 流匹配在欧氏空间无SO(3)约束，可能在极端姿态变换时产生误差；
- 依赖大规模训练数据，跨域泛化仍需进一步验证。

---

## 182. Frozen Task Modules as Router Views for Rehearsal-Free Class-Incremental Learning

**arXiv ID:** 2612.05306 | [PDF](https://arxiv.org/pdf/2612.05306v1)

**作者:** Haeyong Kang `[一作]` `[通讯]` (Duksung Women's University), Haeyong Kang (Duksung Women's University)

**关键词:** `Artificial Intelligence` `Classification` `Representation Learning` `Transformer` `Image` `Benchmark`

提出Router Views技术，将冻结的每任务模块用作无样本路由器以改进无回放的类增量学习 创新点在于利用已冻结任务模块的特征统计实现顺序路由，消除任务不匹配和头不兼容问题，无需额外训练路由器或校准 结合ViT、LoRA、mask additive/product、RanPAC ridge分类器、任务门控和随机投影等技术 在五大基准上评估：10-Split-CIFAR100、ImageNet-R、ImageNet-A、VTAB、10-Split-OmniBenchmark 与RanPAC、Prompt/Adapter基线对比，Router Views在ACC上平均提升2.16点（最多2.16点），遗忘率下降，且在NoRGa上无需重新训练即可提升1.48点 主要限制是推理成本随视图数线性增长，训练时需存储Gram矩阵，且对已冻结模块的更新会破坏累积统计

---

## 183. The Good, the Bad, and the Spurious: Interpreting and Editing Sparse Features in Vision-Language Models for Video Anomaly Detection

**arXiv ID:** 2612.05272 | [PDF](https://arxiv.org/pdf/2612.05272v1)

**作者:** Juheon Park `[一作]` (Kyungpook National University), Jaehyup Lee `[通讯]` (Kyungpook National University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Auto Encoder` `Video` `Image` `Text` `Multimodality`

利用稀疏自编码器（SAE）对InternVL2-8B和InternVL3-8B的冻结视觉编码器进行特征分解，追踪单个稀疏特征的激活到视频帧和空间位置，并通过文本锚点匹配将特征划分为Good、Bad和Spurious三类；随后在视频异常检测（VAD）任务中对选定特征进行正交投影和激活缩放干预，评估其对生成描述和异常分数的因果影响。 ①将稀疏特征与可视化实例关联，首次将视觉表示与具体视频内容直接对应；②通过文本锚点对稀疏特征进行语义归类，系统性探讨Good、Bad、Spurious特征的行为；③在冻结模型上实现无参数干预，验证稀疏特征对VAD性能的因果作用。 稀疏自编码器（Top‑K SAE）、CLIP图像‑文本嵌入、文本锚点匹配、正交投影干预、激活缩放干预、视频异常检测框架VERA。 UCF‑Crime和XD‑Violence两大公开异常视频数据集，用于训练SAE并评估干预后的VAD性能。 采用帧级AUC作为评估指标，分别对每个异常类别和整体指标进行比较。干预后Good特征（如Explosion组）显著降低相关类别AUC（最高降幅≈23点），单个火焰特征略微提升总体AUC；Bad和Spurious特征的干预效果更为混合，整体AUC波动不大。 特征解释在低激活下不稳定，无法完全对应单一语义；干预不一定提升检测性能，某些特征组对不同类别影响相反；仅针对InternVL系列两模型，结果可能不易推广至其他VLM；文本锚点匹配依赖CLIP相似度，可能受预训练分布偏差影响。

---

## 184. Physics-Grounded Graph Agents for Coordinated DRC Closure

**arXiv ID:** 2612.05220 | [PDF](https://arxiv.org/pdf/2612.05220v1)

**作者:** Zihao Zeng `[一作]` (Tongji University), Yuyang Ye `[通讯]` (CUHK)

**关键词:** `Hardware Architecture` `Graph Neural Network` `Large Language Model` `Graph` `Physics Related`

提出一种基于物理耦合的图形代理框架，实现块级DRC闭合的协同修复 创新点包括：①Graph State构建依赖图捕捉跨区域物理耦合，①Graph Experience存储已验证的成功/失败修复经验并支持情境检索，③Graph Action构建候选兼容图并使用CP‑SAT选择可联合执行的修复包，④Region Repair Engine将LLM符号规划与确定性几何求解相结合 利用图结构（Graph State/Experience/Action）、LLM（DeepSeek、Qwen）符号规划、确定性几何求解、CP‑SAT约束求解、KLayout联合DRC/连通性验证 DAC26 7nm ASAP7流程的块级DRC基准（Block1–Block7）及四个合成设计（Synth1–Synth4） 与EvoDRC对比：在DAC26基准上实现91.0% DRV减少（vs 73.5%），LLM推理成本从$1152降至$51.8；在合成设计上，DeepSeek/ Qwen分别获得73.7%/64.0%（vs EvoDRC 7.6%/4.2%），显示在不同LLM后端也能保持较高性能 局限性包括：仍需LLM进行符号规划，对多路复合物理交互的完全捕捉不足，且需要大量经验存储；在极大规模设计或高度耦合场景下，图划分和约束求解成本可能上升；实验依赖于7nm流程规则，迁移到其他工艺时需重新训练或调整经验库

---

## 185. What to Cache for Consistent Autoregressive Video Generation

**arXiv ID:** 2612.04959 | [PDF](https://arxiv.org/pdf/2612.04959v1)

**作者:** Yishan Huang `[一作]` (Philo AI), Renlong Chen `[通讯]` (Philo AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Video` `Text` `Benchmark`

本文对自回归视频生成中的中间KV缓存进行系统研究，并提出SedimentKV缓存策略。 首次揭示中间KV在长周期一致性中的因果作用，并提出无训练、无内容依赖的时间加权沉积式缓存方法。 采用注意力分布分析、视觉影响干预、时间加权随机抽样和Efraimidis–Spirakis采样技术。 使用VBench‑I2V等单人图像到视频数据集，以及多种文本到视频基准。 与Sink+FIFO、Deep Forcing、Uniform Reservoir和LongLive‑RAG等基线在最长240秒推理中对比，SedimentKV在视觉一致性、身份相似度、质量和指令跟随方面均显著优于对手。 依赖固定KV预算、对极长推理的评估有限，并未探索跨模态或多主体场景的适用性。

---

## 186. Test-Centric Code Generation: Enhancing Test Diversity, Reliability, and Utilization

**arXiv ID:** 2612.05192 | [PDF](https://arxiv.org/pdf/2612.05192v1)

**作者:** Chaohang Wen `[一作]` (Tianjin University), Junjie Chen `[通讯]` (Tianjin University)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Text`

提出一种以测试为中心的代码生成框架，利用 LLM 自动生成多样且可靠的单元测试与属性测试，并在代码生成、验证与修复全过程持续使用这些测试。 创新点在于三大互补组件：多样化测试生成、可靠测试筛选与测试驱动代码生成，三者协同提升测试多样性、可靠性与利用度，实现从需求理解到错误修复全流程的测试深度整合。 技术方案包括：联合生成单元测试与基于属性的测试；通过语法检查与执行交叉验证对测试进行可靠筛选；在需求理解、代码验证（细粒度运行报告）和故障修复阶段持续注入测试信息。 使用六个主流基准：APPS、CodeContests、LiveCodeBench、USACO、RepoExec 与 SWE-bench，并在三种主流 LLM（DeepSeek、Gemini、Claude）上进行实验。 与九个现有测试驱动代码生成基线（CodeT、PBT‑gen、μFiX、TGen、AgentCoder、PGS、Otter、TDFlow、SWE‑Doctor）在 Pass@1、AvgPassRatio、Token 及成本等指标上对比，结果表明该方法在 18 个实验设置中平均提升 6.63%–25.59% 的 Pass@1，并始终保持最高效能。 局限性包括：仅在 Python 语言与现有 LLM 上验证；对不同语言、实际项目规模及测试质量差异的适应性尚待进一步研究；并未完全解决测试生成的自动化与跨任务迁移问题。

---

## 187. Gradient-based Graph Structure Optimisation for Research Networks

**arXiv ID:** 2612.04368 | [PDF](https://arxiv.org/pdf/2612.04368v1)

**作者:** Louis Mahon `[一作]` (University of Edinburgh), Mirella Lapata `[通讯]` (University of Edinburgh)

**通讯引用:** 35544 | [OpenAlex ID](https://openalex.org/A5041024491)

**关键词:** `Social and Information Networks` `Optimization` `Graph Neural Network` `Graph`

提出一种计算模型，利用每个节点的有限关注预算来平衡研究与学习，从而在网络中最大化总知识量，并通过梯度优化自动生成最优的网络结构和节点研究重点。 创新点包括：① 将网络结构优化问题转化为可微的连续邻接矩阵，并通过梯度上升（GLIDE）得到离散边；② 同时优化多主题知识分布与节点关注度，实现对研究/学习比例的动态调节；③ 发现最优图往往是稀疏、低聚类系数、低全局效率的结构，突破传统小世界图的局限。 主要技术：基于图神经网络的消息传播框架，使用 Adam 优化器进行梯度上升；连续化邻接矩阵（[0,1]）与 softmax 归一化的关注权重；训练时加入随机噪声模拟偶然发现；阈值化后得到离散边。实验采用 PyTorch 实现，单卡 RTX 2000 15 分钟内完成。 使用合成数据：随机生成节点容量、初始知识、能力分布，实验规模涵盖 20、30、40 节点；对 1000 节点采用块级独立训练。未使用真实网络数据，仅在仿真环境中验证。 与完整图、空图、Erdős–Rényi、随机、小世界、贪婪基线及 MAC 等方法进行对比。GLIDE 在所有测试规模下获得最高的最终知识得分（约为 6–7×10⁸），同时保持极低的平均度数（≈0.2n）。相比之下，传统小世界或随机图的知识得分低一至两个数量级。 局限性：① 仅在仿真数据上测试，缺乏对现实社交/学术网络的验证；② 对大规模网络的扩展需要块化训练，导致网络不可连通；③ 只考虑全局协作目标，未研究自利或竞争行为；④ 随机噪声和阈值处理可能影响结果的稳健性。

---

## 188. Robots Should Not Start Over

**arXiv ID:** 2612.05284 | [PDF](https://arxiv.org/pdf/2612.05284v1)

**作者:** Zeyu Lou `[一作]` (Nanjing University), Chenyang Si `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality`

提出一种利用冻结的视觉语言模型(VLM)与记忆代理相结合的框架，能够将机器人过去执行经验转化为可复用的条件案例并递归细化，直接在执行过程中控制机器人动作； 创新点在于引入“动作原生”（action‑native）接口，将执行记录转化为带有适用性条件的可复用知识，并通过执行反馈形成闭环，实现经验的递归重用与更新； 采用冻结的VLM作为决策核心，配合记忆代理存储与检索条件案例与可复用知识，使用几何测量与分阶段计划的动作原生接口，实现对执行反馈的记录、检索与修订； 主要在RoboDojo仿真环境进行基准任务评估，并在Franka Research 3机器人上进行四个真实任务实验，同时将Piper的产物分类经验库迁移至UR与ARX平台； 与多种基线（如VLA、WAM、DROID策略等）对比，RoboDojo上平均成功率提升至56.5%，在Held‑out设置上从27.3%提升至35.5%；在Franka实验中，带经验库的VLM实现75%成功率，高于Native Codex的42.5%；表明经验重用显著提高任务成功率； 限制包括：需要预先构建结构化的动作原生接口；性能受冻结VLM的通用性限制，难以覆盖高度专业化任务；经验库的质量与覆盖度决定递归细化效果，且在极端新环境下仍可能出现误判。

---

## 189. A Geometric Analysis of Density and Amplitude Coupling in Classifier-Free Guidance

**arXiv ID:** 2612.05170 | [PDF](https://arxiv.org/pdf/2612.05170v1)

**作者:** Nicolas Zilberstetin `[一作]` (Rice University), Mauricio Delbracio `[通讯]` (Google)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image` `Text`

提出了Density‑Decoupled Classifier‑Free Guidance (D²‑CFG)，通过对CFG更新进行双向正交投影，分别消除与条件分数和清晰图像估计相关的密度漂移和过饱和效应； 创新点在于同时去除指导更新中与分数平行和与清晰图像估计相关的两个方向，形成一次完整投影，实现在不改变样本密度的前提下调节提示对齐，并提供独立的细节控制量； 采用了概率流ODE分析、线性扩散模型下的精确似然验证、以及对SDXL和SD3.5等文本‑图像扩散/流匹配模型的无训练后置修改； 使用了ImageNet 64×64的线性扩散模型、MS‑COCO 5k 与 Pick‑a‑Pic 5k 的图像‑文本对作为评估数据集； 与标准CFG、DGSCFG、DGSAPG、TSR等方法对比，D²‑CFG在高指导尺度下显著降低过饱和、提升FID与CLIP、保持或略优的ImageReward，且不需要额外网络评估； 局限性包括：收益主要集中在高指导尺度，低尺度表现与标准CFG相当；在流匹配模型中仍需球面重投影以抑制范数增长；对高斯条件的完全解耦仅在理论上成立，非高斯或多模态条件下存在残余密度漂移；离散化误差及30步采样可能影响实际性能。

---

## 190. Placement Matters: Retention-Aware Frequency-Support Windows for Fourier-Domain Parameter-Efficient Fine-Tuning

**arXiv ID:** 2612.05180 | [PDF](https://arxiv.org/pdf/2612.05180v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 191. Formalizing Leray-Hopf Nonuniqueness for the Unforced Navier-Stokes Equations

**arXiv ID:** 2612.04720 | [PDF](https://arxiv.org/pdf/2612.04720v1)

**作者:** Robert Joseph George `[一作]` (California Institute of Technology), Anima Anandkumar `[通讯]` (California Institute of Technology)

**关键词:** `Symbolic Computation` `Tabular` `Physics Related`

对三维无源Navier–Stokes方程在Leray–Hopf框架下的非唯一性做了完整的计算机辅助证明，并将证明在Lean 4中正式化。 创新点包括：① 在正式化中引入了一个基于有限秩行列式的谱不稳定性判据，减少了对非线性固定点的依赖；② 将自相似不稳定剖面与原始数据的积分、矩阵不等式拆分为可验证的整数/有理证书；③ 在正式化过程中将计算机验证与数学推导分离，允许使用任意精度的浮点或符号区间算术。 使用了 Lean 4 + Mathlib、PDEAtlas、SymLean（符号计算与区间算术）、FloatLib（可验证浮点与区间算术）以及自定义的矩阵与积分判据。核心技术包括：符号积分法、严格的矩阵正定性与捕获估计、变换到自相似变量的线性化、以及谱判别的Birman–Schwinger 型行列式判据。 主要数据集为 Hou–Wang–Yang 的自相似剖面与特征值数据（原始二进制64位浮点表格）以及在后续改进中使用的 1200 级径向/150 级角度模式的细化候选数据。 比较方法：在两种不同的算术后端（默认精度与 binary64 区间算术）下执行相同的验证脚本，测量模块运行时间与证书检查耗时。结果显示：默认精度与 binary64 区间算术的总验证时间相近（约 100 秒），且两种后端均通过所有整数/有理证书与区间算术检查，说明方法稳健且性能可接受。 局限性：① 目前无法证明两种不同构造得到的确切剖面与特征值是否相同；② 证明的有限秩判据目前仅在具备特定轴对称性与奇偶分解的情形下可直接使用，扩展到更一般的分布式不稳定剖面仍需进一步研究；③ 计算量仍然庞大，尤其是矩阵正定性与积分证书的生成，对计算资源与验证时间提出较高要求。

---

## 192. Can Representation Diagnostics Guide Further Training?

**arXiv ID:** 2612.05179 | [PDF](https://arxiv.org/pdf/2612.05179v1)

**作者:** Ji Dai `[一作]` (Beijing University of Posts and Telecommunications), Quan Fang `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Machine Learning` `Representation Learning` `Reinforcement Learning` `Time Series` `Tabular` `Physics Related`

评估表示诊断（如线性探针）是否能指导后续训练，比较在相同检查点下不同更新策略（如添加同系统对齐损失、仅训练预测器、冻结编码器等）在物理预测、离线控制和上下文学习任务中的效果。 发现即使初始线性可读性与预测误差相似，模型对同一额外训练目标的响应可大相径庭；同样的任务信息对参考策略可显著提升性能，但原始模型的适配收益受更新方式和预算影响；诊断特征在选择策略时并未显著提升性能，提出用后续预期结果评估诊断价值。 利用探针（线性、MLP、kNN）提取FUV特征；对比不同训练程序（添加对齐损失、仅训练预测器、冻结编码器等）；使用Ridge回归预测增益、计算规范化收益与遗憾；构建参考策略；对比不同预算与配置；分析参数化与优化动力学。 物理预测使用控制的平面阻尼力系统（W1）数据；离线控制使用MuJoCo中四足机器人（Ant-Dir）的轨迹；上下文学习使用合成线性和正弦回归任务（8维输入），每种任务随机采样5–10条轨迹；每个任务有多个随机种子。 通过在同一检查点复制模型，按指定预算执行不同训练程序，记录预测误差和线性可读性；计算程序间增益差异、规范化遗憾；对比基于性能+参考+训练进度的基线与加入诊断特征的选择器；结果显示：对齐损失在错配预训练模型中可将误差降低约65%；参考策略表现最好；诊断特征对选择策略的改进有限，规范化遗憾几乎无显著差异。 样本规模有限（仅三种种子、少量任务），仅在模拟控制和合成回归上验证；诊断特征对不同任务的普适性未知；选择器依赖训练过程信息，缺乏跨任务迁移能力；结果表明在当前设置下，诊断难以显著提升训练决策，需更大规模实验与更丰富的诊断指标。

---

## 193. Objects Have Consequences: Effect-Aware Image Layered Decomposition for Object Removal and Insertion

**arXiv ID:** 2612.05042 | [PDF](https://arxiv.org/pdf/2612.05042v1)

**作者:** Shivam Singh `[一作]` (Arizona State University), Vidya Narayanan `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Restoration` `Transformer` `Diffusion model` `Auto Encoder` `Vision Language Model` `Image` `Multimodality`

本文提出了一种统一的基于层次化扩散模型的效果感知图像分层与编辑框架，能够在给定掩码的情况下一次性提取对象前景层并生成去除对象及其物理影响的干净背景，同时支持将提取的前景层在不同场景中重新插入并生成相应阴影、反射等效果。 创新点包括：①将对象及其物理影响与背景分离到独立层，实现单通道前向推理的同时完成前景提取与背景清理；②在同一网络中通过层轴位置编码实现前景提取与对象插入的互逆关系；③构建了大规模含真实与合成数据的效果感知层级对照数据集，减少数据制作成本并提升效果分离质量；④引入 VLM 判别式评价指标，系统性衡量物理效果复制与真实感。 使用的主要技术：Qwen-Image-Layered 变分自编码器 + Latent Diffusion Transformer（DiT）与 Layer3D RoPE；基于 Qwen2.5-VL 文本编码器进行多模态条件；flow‑matching 损失加 DINOv2 目标保持损失；合成 3D 渲染管线（Blender+Cryptomatte）与实景数据。 数据集主要包括：①约 32K 个合成 Blender 场景的前景/背景/全景三元组（扩展为 114K 的插入对）；②来自 DESOBA、PICA‑100k、Objaverse 等公开实景图像的掩码与前景层；③结合多视角与光照变化，覆盖阴影、反射、折射、光照、变形等五大物理效果。 与 GPT‑Image‑2、Nano Banana Pro、OmniPaint、AnyDoor、ObjectStitch 等闭源与公开基线比较，模型在对象移除任务上 PSNR/SSIM/LPIPS/FID/ReMOVE 均保持领先或相近；在对象插入任务上在整体场景复合指标（PSNR/SSIM/LPIPS/FID）上显著优于基线；背景漂移量最低；VLM 评估中在效果与真实感得分均居前。 限制：只能一次处理单一对象及其效果，未支持多对象并行分层；多回合编辑下的层完整性与背景保持未充分验证；模型主要在真实感场景训练，跨风格（卡通、漫画等）推广仍待探索。

---

## 194. Wand3D: Arm-as-Wand Calibration and Canonical 3D Lifting for Camera-Transferable Robot Manipulation

**arXiv ID:** 2612.04817 | [PDF](https://arxiv.org/pdf/2612.04817v1)

**作者:** Cheng Niu `[一作]` (Texas A&M University), Sheng-Jen Hsieh `[通讯]` (Texas A&M University)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Reinforcement Learning` `Convolutional Neural Network` `Contrastive Learning` `Image` `Point Cloud`

研究如何在外部摄像头位置变动后，利用已有的操控策略进行任务，无需额外演示或微调。 创新点是用机器人本身做为“wand”进行无标记相机标定，并将外部与腕部图像投影到以机器人工作空间为参考的固定三维网格，从而使相机位置改变后每个体素仍保持同一物理意义。 采用了基于前向运动学的键点检测、鲁棒PnP求解、DINOv2视觉特征、投影采样、双视融合的三维卷积表示以及基于状态的关键姿态预测头。 在RLBench 1.2.0仿真平台上训练五个任务（PushButton, ReachTarget, SlideBlockToTarget, OpenDrawer, PickAndLift），并在40个未见摄像头位置（20在训练范围内，20在外）进行评估。 与DINO-BC、Plücker fusion、RVT‑2、PerAct、RoboUniView等基线对比，Wand3D在所有摄像头上平均成功率72.8%，比最强基线高17.6个百分点；在训练外的摄像头成功率仅低0.7个百分点。 主要局限在于实验仅在仿真环境下验证，键点检测器训练于渲染图像，未对真实机器人与非固定相机进行测试，且假设相机内参已知且外部相机不随任务变动。

---

## 195. VeriMig: A Verification-Gated LLM Framework for Sybase ASE to SQL Server Migration

**arXiv ID:** 2612.04670 | [PDF](https://arxiv.org/pdf/2612.04670v1)

**作者:** Prasad Manda `[一作]` (Independent Researcher), Pramod Begur Nagaraj `[通讯]` (Independent Researcher)

**关键词:** `Databases` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

构建 VeriMig 框架，对 SAP ASE（Sybase）Transact‑SQL 代码进行 LLM 翻译后，使用四个验证门（部署、残留 lint、差分执行、数据对齐）以及修复循环，评估本地与主机 LLM 的迁移质量，并收集 52 条语法差异案例与 6 条保留程序。 创新点：①将编译、lint、差分执行与数据 reconciliaton 结合成完整的四门验证流程；②修复循环仅接收编译错误和残留 lint，避免泄漏参考翻译；③提出 15 类 ASE‑SQL Server 方言差异分类法和开源案例库；④通过对比不同 prompt（plain vs checklist）和模型规模，系统展示检查的重要性。 技术手段：使用 Qwen2.5‑Coder（7B/14B/32B，4/8bit）和 DeepSeek‑Coder‑V2 Lite（16B）等本地 LLM，配合 Ollama；通过 prompt engineering（plain、checklist）和算法1 的修复循环；SQL Server 2022 Docker 运行在 Mac Studio；差分执行对比所有结果集、错误、事务状态；数据对齐采用行级 SHA‑256 不歧义哈希；统计采用 95% 置信区间和 McNemar 检验。 数据集：46 条开发案例（含 11 silent、5 control）、6 条保留程序；每条案例包含 ASE 源、SQL Server 设置脚本、审阅后的参考翻译、两到四个测试调用；另外使用 80 个变异体对输入充分性进行评估。 评估方法：对每个模型、prompt、修复循环计算 G1（部署）/G2（lint）/G3（差分一致）通过率及静默率；对 5 种本地模型和主机模型进行比较，给出置信区间；展示修复循环在 6% 运行率下提升 6–7% 一致率；数据 reconciliaton 检测率表明未歧义哈希对所有手工注入错误均能检测，传统行计数或聚合校验不完整。性能：本地模型每条案例平均 1–3 秒，修复循环 6–15 秒；主机模型 0.5–3 秒。 局限性：①案例为作者自行编写的合成代码，缺乏真实生产规模程序；②G3 仅与参考翻译对比，未直接验证 ASE 源行为；③对某些方言差异（如 NULL 连接）存在文档与实际行为差异；④修复循环的收益有限，且未在大规模迁移场景验证；⑤未评估 SSMA 等商业工具；⑥主机模型结果可能受预训练数据偏好影响；⑦对并发、锁行为等并发特性的验证不足。

---

## 196. SpecWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

**arXiv ID:** 2612.05210 | [PDF](https://arxiv.org/pdf/2612.05210v1)

**作者:** Yuye Li `[一作]` (Zhejiang University), Wenguan Wang `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Robotic Intelligence` `Transformer` `Diffusion model` `Vision-Language-Action Model` `World Model` `Flow-based Model` `Supervised Fine-Tuning` `Video` `Text` `Multimodality`

提出了Draft-and-Correct解码框架，利用缓存视频的世界动作模型（WAM）在保持教师模型冻结的情况下，通过一次教师调用即可完成动作块生成，实现实时机器人控制。 创新点包括：①将草稿与教师联合生成动作块，而非传统的草稿/教师互斥；②设计缓存感知草稿学生与批量检查‑重绘机制，能在同一次教师调用中既校正已接受的草稿，又重绘被拒绝的草稿；③仅训练3.3M LoRA参数，训练时间不到一小时。 使用技术包括：预训练视频扩散Transformer、流匹配动作专家、LoRA微调、批量教师调用、低/高噪声检查‑重绘、位相同执行引擎（BIE）以及多任务并行推理。 实验数据集涵盖SAPIEN平台的RoboTwin 2.0、LIBERO、LIBERO-Plus三大仿真机器人任务集，涉及多种语言指令与视觉扰动。 通过与10步教师、Flash‑WAM、RealtimeWAM等方法比较，达成与教师相当甚至更高的成功率（最高达91.3%），并在速度上实现23.7×的加速（单教师调用），仅需1.00次教师调用、3.3M可训练参数。 局限性包括：仍需依赖教师模型的缓存机制，难以直接迁移至无缓存或在线学习场景；对极端分布偏移的鲁棒性有限；未在真实机器人硬件上验证实时延迟与多任务并行性能。

---

## 197. Amortized Mesh Adaptation on Surfaces using Graph Neural Diffusion

**arXiv ID:** 2612.05316 | [PDF](https://arxiv.org/pdf/2612.05316v1)

**作者:** Erik Jansson `[一作]` (University of Cambridge), Georg Maierhofer `[通讯]` (University of Cambridge)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph Neural Network` `Ordinary Differential Equation` `Mesh` `Graph`

提出一种基于图神经网络的表面有限元网格重定位方法，能在层集曲面上一次性通过网络移动节点，显著降低 FEM 误差。 创新点包括：1) 训练的 GNN 使用注意力加权扩散并投影到切平面，再退化回曲面，保证节点始终在曲面上；2) 给出单步扩散不产生网格翻转的充分条件；3) 网络在训练时仅见过基形球面和两峰问题，却能无重训练地泛化到未见曲面、拓扑、尺寸和时变 PDE，显著提升自适应效率。 使用技术：图神经网络（多头注意力扩散 + 投影 + 重退化），Firedrake adjoint 计算 FEM 误差梯度，BDF2 ALE 时步，level set 表示曲面，正则化（等分布 + 翻转阻止）。 数据集：6个旋转球谐函数生成的基形球面（genus‑0）上 24 个训练、12 个验证、48 个测试问题（含训练曲面、未见球面、椭球、波浪面、两条环面等），以及 Spot 表面通过 SIREN 拟合得到的 level set。每个问题的解为两高斯峰或 Helmholtz/landscape 形式。 比较方法：与控制网络、直接优化、Huang’s 变分网格方法、Monge–Ampère 移动法对比。单次网络推断约 0.2–0.3 s，误差降低 42–58 %（未见曲面）或 46–58 %（测试），相比 Huang 的 15 % 误差降低和 1.7 s；Monge–Ampère 仅适用于球面，误差降低约 20 % 但成本 10 倍。对时变问题，网络可无重训练实现约 60 % 误差下降。单步网络相当于 5–6 次 FEM 求解；最差单元质量 > 0.3，优于直接优化。 局限性：需要可评估的 level set，学习的隐式表面评估速度慢；单步不翻转条件仅保证单步扩散无翻转；训练样本有限，可能在特殊解结构或极大规模、复杂拓扑及快速表面演化的情形下性能未知；对高度动态表面需保持 level set 可用性。

---

## 198. Equilibrium or Retrieval? Do LLM Agents Derive or Recall Game-Theoretic Equilibria, and What That Means for Mechanism Design

**arXiv ID:** 2612.04366 | [PDF](https://arxiv.org/pdf/2612.04366v1)

**作者:** Meet Mehta `[一作]` `[通讯]` (Independent researcher), Meet Mehta (Independent researcher)

**关键词:** `Computer Science and Game Theory` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文通过在四个经典博弈（Vickrey 拍卖、Cournot 双极、有限重复囚徒困境和公共物品游戏）上，对四个大语言模型（gpt-oss、Nemotron、Kimi、Gemini）进行系统实验，利用同构双胞胎（相同规则但词汇遮蔽）与极端伪装，结合能力探针和认知编码，区分模型是推理得到答案还是记忆检索，并进一步评估 logit QRE 在这些模型中的拟合与机制设计效果。 创新点包括：① 设计了同构双胞胎与极端伪装的实验框架，能够在规则保持不变的前提下区分模型的推理与记忆；② 引入能力探针与认知编码，排除阅读失败与无意义回答；③ 通过预注册实验（OSF）系统化验证模型表现与理论预期的符合度；④ 对 QRE 机制设计进行了理论推导与实证检验，揭示 QRE 在 LLM 行为中难以捕捉大幅离散误差和规范行为；⑤ 展示了在机制设计中使用拟合 QRE 参数会导致显著过度补贴。 技术手段包括：大语言模型 API 调用、JSON 结构化回答、同构双胞胎与极端伪装的 prompt 设计、能力探针计算、认知编码规则、logit QRE 参数拟合、概率分布与回归分析、预注册与加密指纹化的实验设计、Bootstrap 与 Holm 校正、McNemar、Cochran–Mantel–Haenszel 等统计检验。 数据集为 20,368 题目（包括 4 个博弈 × 138 题/博弈 × 4 个模型），每个题目在三种词义（标准、伪装、极端）下生成，所有题目使用种子生成可复现的参数，保证数值一致；同时收集了模型回答、能力探针结果和认知编码标签。 比较方法：将模型在标准词义与伪装词义下的均衡表现、认知标签、QRE 拟合精度、陷阱题正确率、规模扫掠、终局行为等进行两比例检验、T检验、等价检验、精确 McNemar、Cochran–Mantel–Haenszel 等；结果显示：Nemotron 与 Kimi 在 Cournot 上保持均衡但可被记忆；gpt-oss 随词义变化逐步失去均衡；Gemini 在识别消失时完全失去均衡；囚徒困境中认知引导合作；QRE 拟合失效，机制设计中补贴过度。 局限性：① 伪装可能无法完全遮蔽游戏，导致认知编码不完整；② 极端伪装的答案框仍可能泄漏信息；③ 模型版本更新与实验时序不一致；④ QRE 仅捕捉连续噪声，无法描述离散误差与规范行为；⑤ 只测量了四个模型与四个博弈，结果不易推广；⑥ Stage 5 仅针对单一博弈和词义，无法区分规范合作与重复游戏推理。

---

## 199. GFortran and ifx SIMD Performance on Intel Tiger Lake

**arXiv ID:** 2612.04381 | [PDF](https://arxiv.org/pdf/2612.04381v1)

**作者:** Suwesh Prasad Sah `[一作]` `[通讯]`, Suwesh Prasad Sah

**关键词:** `Hardware Architecture` `Computational Efficiency` `Benchmark`

研究了 GFortran 与 Intel Fortran 在 Intel Tiger Lake 处理器上对两种 FP32 Fortran 核（依赖性内积与显式 SGEMM）在标量、AVX2、编译器自动选择 AVX-512 以及显式请求 512 位宽度下的代码生成与执行性能。 创新点在于揭示编译器生成的累加结构、循环展开和寄存器分配比单纯 SIMD 宽度更能决定性能，并证明在相同源代码下 GFortran 与 Intel Fortran 产生完全不同的向量化策略（如 IFX-AVX512-AUTO 仍选择 YMM 而非 ZMM）。 使用了 Fortran 语言、GNU Fortran 13.3、Intel Fortran 2026.2、Intel VTune Profiler、手工实现的 SGEMM 与内积子例程，以及对 AVX2/AVX-512 指令的生成与分析。 使用的数据集为 768 维 FP32 向量（用于内积）和 512×512 FP32 矩阵（用于 SGEMM），分别在循环内部重复调用多次以形成大工作负载。 通过多次独立执行时间测量（取中位数）结合 VTune 的微架构指标（指令数、时钟周期、CPI、Vector Capacity Usage、内存绑定等）进行比较。结果显示 GFortran 在内积上仅获得约 1.05× 的 AVX2 加速，AVX-512 无明显提升；SGEMM 上 GFortran 达到 4.38× 的加速。Intel Fortran 在内积上可达 15.82× 的加速，SGEMM 上可达 12.21× 的加速。 局限性包括：仅在单核单线程环境下测评，使用 Tiger Lake + WSL2，特定编译器版本；未使用 BLAS 库或缓存/线程优化；VTune 采样仅一次，未评估可变性；同时变化的循环展开、寄存器分配和宽度无法单独归因，结果可能不适用于其他架构或多线程场景。

---

## 200. Garbage In, Verified Out When the Verifier Is Wrong

**arXiv ID:** 2612.05155 | [PDF](https://arxiv.org/pdf/2612.05155v1)

**作者:** Kervin Joshua Lucas `[一作]` (KAIST), Inhi Kim `[通讯]` (KAIST)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Tabular` `Time Series`

对基于规则的验证器的自动修复流水线进行回顾性案例研究，检验LLM在所有速度警报为虚假约束时的响应以及修复对记录的影响。 证明当验证器输入无效时，LLM在被强制修复时会无条件遵守虚假约束，导致隐形损失，并提出验证器输入需先行验证的必要性。 结合LLM‑Modulo框架、规则式验证器、自然语言指令提示、关键词挖掘与人工审核以及bootstrap置信区间统计。 使用韩国大邱2021年家庭出行调查（Household Travel Survey）日志数据。 对六个不同LLM后端（GPT‑4o、DeepSeek‑R1‑32B、Qwen3‑32B（云/本地）、Qwen3.5‑9B、Qwen2.5‑7B）进行完整修复率比较，所有模型完成100%修复且无拒绝；但对虚假警报的怀疑率低于2%，修复后步行比例骤降至10%以下，显示指令遵从良好但数据质量保障失效。 仅为单一流水线单一数据集的回顾性描述，缺乏不同提示或验证器类型的实验，怀疑检测的召回率有限，且仅评估一次运行，结果缺乏普遍性。

---

## 201. GNN-Guided Ordered-Statistics Decoding with MCTS-Based MRB Refinement

**arXiv ID:** 2612.04997 | [PDF](https://arxiv.org/pdf/2612.04997v1)

**作者:** Yuan Tian `[一作]` (University of Sydney), Yonghui Li `[通讯]` (University of Sydney)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency` `Graph Neural Network` `Graph`

提出了Policy-OSD框架，结合图神经网络（GNN）引导的测试误差模式（TEP）遍历和基于蒙特卡洛树搜索（MCTS）的最可靠基准（MRB）细化，以在保持近ML性能的同时显著降低解码复杂度。 ①构造确定性TEP树，并利用目标TEP路径直接获得分支标签训练GNN政策；②在离线阶段使用MCTS搜索MRB的两次交换，得到分布后训练轻量级MRB选择器；③两部分独立训练、在线解码无再训练，减少检查TEP数并实现低延迟。 使用Ordered Statistics Decoding、图神经网络（GNN）做决策、蒙特卡洛树搜索（MCTS）做MRB细化、PB‑OSD停止准则、深度优先遍历、轻量级选择器网络。 在BPSK AWGN信道上随机生成的(64,30)、(128,30)、(128,64)扩展BCH码块，评估时使用最多10万块随机码字。 与传统高阶（4）OSD对比，MRB细化在低到中等SNR下显著减少检查TEP数；GNN政策单独亦能降低TEP；Policy‑OSD在保持近ML BLER的前提下，例如(64,30)0dB时检查TEP从24,256降至125.83，平均检查量减少>99%，解码时间亦明显下降。 需要昂贵的离线MCTS训练；在高SNR时MRB细化无效导致额外开销；搜索预算和MCTS计算开销不易缩减；网络对不同码或更长码的迁移性有限，需重新训练；实现硬件实时性仍是挑战。

---

## 202. Lego-Diffusion: Compositional Structure-Preserving Generative Operators for Multiphysics PDEs from Sparse Observations

**arXiv ID:** 2612.04622 | [PDF](https://arxiv.org/pdf/2612.04622v1)

**作者:** Bongseok Kim `[一作]` (Purdue University), Guang Lin `[通讯]` (Purdue University)

**关键词:** `Machine Learning` `Physics Related` `Diffusion model`

提出一种名为Lego‑Diffusion的框架，用条件扩散模型从稀疏噪声系数观测直接生成Galerkin离散化的结构保持算子块，并通过块组装实现多物理系统的预测； 创新点在于：①不需要解算器轨迹即可学习算子块；②通过结构保持参数化保证扩散/反应块的正定性、输运块的对称性；③生成的块可复用、可组合，无需重新训练； 使用技术包括：条件扩散模型（EDM）+U‑Net去噪器、Heun积分、Galerkin投影、结构保持解码器、分层加权损失与 conformal 校准； 数据集为人工生成的二维与三维随机系数场（如扩散、输运、反应、漂移、非线性项），每个场在5%网格点处观测并加噪； 与DiffusionPDE比较时，Lego‑Diffusion在六个二维与三维实例中最终时间误差为0.72–7.38%（2D）和3.48–7.24%（3D），显著低于DiffusionPDE的1.6–75.9%和9.47–32.97%；置信区间校准后宽度比DiffusionPDE窄8–18.5倍； 局限性：仅适用于线性或弱非线性、时间不变的系数；在弱耗散或长时间演化时误差可能放大；需要大量带有真实算子块的训练样本；对时变系数、多尺度适应性等尚未覆盖。

---

## 203. Causally aware reinforcement learning agents for autonomous cyber defence

**arXiv ID:** 2612.04458 | [PDF](https://arxiv.org/pdf/2612.04458v1)

**作者:** Tom Purves `[一作]` (Riskaware Ltd.), Tim Dudman `[通讯]` (Riskaware Ltd.)

**关键词:** `Machine Learning` `Reinforcement Learning` `Explainability and Interpretability` `Graph` `Tabular`

在yt网络安全仿真环境中，将因果推断与PPO强化学习相结合，训练蓝方防御代理。 创新点是利用专家知识构建因果结构化因果模型来生成奖励，从而使模型可解释并提升样本效率。 使用的技术包括PPO强化学习、MBRL-Lib框架、DoWhy因果推断、PyTorch/Scikit-learn训练因果模型。 使用的数据集为Dstl的yt仿真生成的四种网络安全场景（小/中型网络，高/低红方技能）。 通过与无因果模型的模型自由PPO和基于神经网络的模型基PPO进行对比，因果代理在赢率、游戏时长、健康节点数和隔离节点数上分别提升约28%-40%、20%-24%等。 主要限制是因果模型训练速度慢、缺乏对部分场景的适应性以及在大规模网络和多智能体环境下尚未验证。

---

## 204. Ultrametric Network Phylogenetic Diversity and the Greedy Algorithm

**arXiv ID:** 2612.04446 | [PDF](https://arxiv.org/pdf/2612.04446v1)

**作者:** Jannik Schestag `[一作]` (University of Bergen), Mathias Weller `[通讯]` (Université Gustave Eiffel)

**通讯引用:** 1210 | [OpenAlex ID](https://openalex.org/A5030931327)

**关键词:** `Data Structures and Algorithms`

本文研究在进化网络（phylogenetic network）中最大化网络保育多样性（Network‑PD）的优化问题，并给出了在特定网络结构下的贪心算法。 创新点包括：① 证明在满足子概率条件的超度量（ultrametric）level‑1 网络中，贪心策略可在多项式时间内获得最优解；② 展示该贪心性质在超度量树‑子网络（tree‑child network）中失效，并通过从立方图独立集的归约证明了该问题在此类网络上的强NP‑难（即使所有继承比例均为 1/2）。 使用的技术主要有：子模函数的性质、残差网络构造、层次（blob）分解、优先叶子（preferred leaf）交换与证明、以及基于独立集的多项式归约。 本文没有使用实验数据集，所有结果均为理论证明与构造性的归约。 对比方式：对 level‑1 超度量网络，贪心算法得到最优解；对更一般的树‑子网络，仅能得到 1‑1/e 的近似；相比于先前对非超度量网络的 NP‑难性结果，本工作进一步细化了可行性边界。 局限性：贪心算法仅在满足子概率条件的 level‑1 超度量网络上有效；在 level‑2 或树‑子网络中即失效，且该问题在这些更宽松的网络类中仍是 NP‑难。

---

## 205. When good fits give misleading forecasts in sequential inverse elasticity

**arXiv ID:** 2612.05329 | [PDF](https://arxiv.org/pdf/2612.05329v1)

**作者:** Íñigo Cirauqui-Viloria `[一作]` `[通讯]` (Universidad de Zaragoza), Íñigo Cirauqui-Viloria (Universidad de Zaragoza)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Mesh` `Time Series` `Sequential` `Physics Related`

本文研究了在有限元逆问题中，利用对结构可见表面位移的序列观测，预测隐藏区域在新载荷下的位移，并评估尺度误差、模型不匹配以及后验细化对预测可靠性的影响。 创新点在于提出序列式有限元推断框架，能够将共享模型误差传递到未观测预测中，并通过尺度转换干预与目标驱动的后验细化分离计算改进与尺度测量的效益。 技术手段包括序列贝叶斯推断、有限元预处理与低秩模型、Laplace与变分推断、共享误差字典、基于目标的线性近似以及数值实验验证。 使用的数据集为40个模拟管道、48个仿真悬臂板，以及真实的压力与钢板的DIC实验数据，全部可在公开的 Hugging Face 数据集获取。 通过 CRPS、MAE、置信区间覆盖率、计算时延等指标与全变分推断、Laplace、全局 VI 和 HMC 进行比较，结果显示尺度校准显著提升覆盖率，适度后验细化可在保持低时延的同时提升预测质量。 局限性包括仅在模拟设定与已知几何下验证，真实实验中尺度和材料异质性更复杂；模型误差字典与高维材料网格可能导致观测信息瓶颈，且未探讨非线性动力学等更一般情形。

---

## 206. Subexponential parameterized algorithms for graph modification problems

**arXiv ID:** 2612.04656 | [PDF](https://arxiv.org/pdf/2612.04656v1)

**作者:** Dekel Tsur `[一作]` `[通讯]` (Ben Gurion University of Negev), Dekel Tsur (Ben Gurion University of Negev)

**关键词:** `Data Structures and Algorithms` `Graph`

本文提出了多种图修改问题的子指数参数化算法，主要包括Cluster Vertex Deletion、ℓ‑Bounded‑Degree Vertex Deletion、ℓ‑Component Order Connectivity、Co‑Path Packing 和 Co‑Path Set 等；通过核化、命中集/CNF 计数和 Boolean 张量收缩等技术，证明在存在 O(k) 顶点核的前提下可获得 2^o(k) n^O(1) 的时间复杂度； 创新点在于将多类图修改问题归约为 d‑命中集或 CNF 计数问题，从而利用现有子指数计数技术实现子指数参数化算法，并首次为 Co‑Path Packing/Set 设计了基于线图与反馈顶点集对应的子指数算法； 使用核化、命中集/ CNF 计数、Boolean 张量收缩（Hypothesis 1）、线图与反馈顶点集的映射等算法与理论技术； 本研究为理论算法研究，无实验数据集； 与传统的 c^k n^O(1) 算法相比，新算法在参数 k 上实现了 2^o(k) 的子指数复杂度，理论上大幅降低了运行时间； 依赖于 OpenAI/Anthropic 的 3‑SAT 子指数算法以及 Hypothesis 1 的有效性；若该假设失效，结果不再成立；仅适用于具有 O(k) 顶点核的图修改问题。

---

## 207. GASA: A Structured Alignment Benchmark for Text-to-Audio Generation

**arXiv ID:** 2612.04530 | [PDF](https://arxiv.org/pdf/2612.04530v1)

**作者:** Yuan Zhang `[一作]` (New Jersey Institute of Technology), Mark Cartwright `[通讯]` (New Jersey Institute of Technology)

**关键词:** `Sound` `Generation` `Benchmark` `Transformer` `Large Language Model` `Audio` `Text` `Multimodality`

提出了 GASA（Generative Audio Structured Alignment）基准，通过将文本到音频的对齐拆解为 25 个结构化属性字段，并使用大规模音频‑语言模型和验证探针实现细粒度评估。 创新点在于：①构建 25 字段层次结构并针对每字段设计最优探针；②在真实音频与高斯噪声对照下验证探针可靠性；③利用 Qwen3‑Omni 判别器实现自动化、可复现的字段级评价，揭示模型在各属性上的细粒度优势与不足。 技术包括：大规模音频‑语言模型（Qwen3‑Omni 等）做判别器；对比、完整、目标、双对、匹配等探针格式；Gaussian 噪声控制与泄漏缩放增益评估；人类标注校准；标准化增益归一化；Python/自动化脚本实现批量评估与聚合。 使用的数据集为：AudioCaps（原始音频‑字幕对）、RELATE（人工评估集）、AudioSet 本体（用于字段定义）以及自构造的 2,500 个最小对比提示。 方法：对 11 种当前主流 TTA 模型（如 EzAudio、TangoFlux 等）在 23 个可评估字段上执行字段级评分，计算归一化增益；结果显示不同模型在字段层面差异远大于模型间整体差异，领先模型在事件顺序、源身份等字段表现突出，但在静态音量、频率、并行度等属性上普遍不足。 局限性：①依赖 AudioCaps，字段分布不均衡且不覆盖所有真实提示；②评测器对空间属性（距离、位置）敏感度不足；③探针与主源绑定，未考察跨源属性分配；④人类上限估计受样本量与评估者范围限制。

---

## 208. Are LLMs producing the sum of the web's parts? Structurally comparing model and human visual corpora

**arXiv ID:** 2612.04369 | [PDF](https://arxiv.org/pdf/2612.04369v1)

**作者:** Hamidah Oderinwale `[一作]`, Eliana Gelman `[通讯]`

**关键词:** `Social and Information Networks` `Classification` `Data Synthesis` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Graph` `Image`

本文通过对网页 DOM 结构进行频繁模式挖掘，比较了大规模 LLM 生成的网站与真实 Web 在结构层面的差异，并构建了多维度的指纹化与归因方法。 创新点包括：①以频繁模式挖掘为基础的 DOM 结构指纹化技术；②在结构、嵌套深度、组合频率等维度上系统性区分机器 Web 与真实 Web；③提出基于结构特征的归因框架，证明结构特征比像素/文本更具可指纹性；④对不同模型族的可区分性和样本效率进行量化。 使用技术包括：频繁模式挖掘 (FPM)、DOM 树的 Jaccard 相似度、文本/像素嵌入（SigLIP2、DINOv2、OpenCLIP、UIClip）、Naïve Bayes 归因、熵与信息量分析、样本效率曲线、深度优先元素揭示等。 数据集：Google Chrome User Experience Report (CrUX) 520k+ 网站（2016‑2026）；Web2Code（47k GPT‑3.5 生成网页）；从 CrUX 采样的 528,801 实际网页；GPT‑3.5、Claude‑5.1、GPT‑6 Astra、DeepSeek‑V4 Pro、Gemini‑3.1 Pro 等模型生成的 500‑个人工合成提示的 500 页；以及 47,862 GPT‑3.5 生成页。 比较方法：对生成页与参考页的 DOM 结构进行 Jaccard 余弦相似度；对像素、文本、代码进行归因实验；使用结构特征、像素嵌入和文本嵌入三种表示的准确率分别为 71%、52% 与 82%；机器 Web 与真实 Web 区分率达 97‑98.5%；模型族内部的归因准确率可达 99.6%（仅需 8 个样本）。 局限性：①仅覆盖四个前沿模型，可能不代表所有 LLM；②合成提示流程可能引入偏差；③仅分析静态 DOM 结构，忽略动态交互与语义上下文；④对未来 Web 演化的适应性未知；⑤归因方法在极度相似的模型之间仍需更多样本。

---

## 209. Disentangling 3D Gestalt Completion and Dual-Uncertainty Blind-Spot Reasoning in Autonomous Driving

**arXiv ID:** 2612.05038 | [PDF](https://arxiv.org/pdf/2612.05038v1)

**作者:** Zhenyu Li `[一作]` `[通讯]` (Shandong Academy of Sciences), Zhenyu Li (Shandong Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Anomaly Detection` `Convolutional Neural Network` `Large Language Model` `Vision Language Model` `Point Cloud` `Multimodality` `Benchmark`

设计并发布了无短板的 OccReason‑KITTI‑Clean benchmark，并提出了双头 QG‑3DGC 模型来拆解 3D Gestalt 完成、环境盲区风险（U_env）与模型预测不确定性（U_model） 创新点包括：① 用三分区（可观测、可恢复、盲区）重定义 occlusion，解决了 VQA 中“缺失返回即空空间”的错误假设；② 通过 Beer‑Lambert 光衰模型实现可微 3D 视锥补全；③ 采用 Metric 3D RoI + halo 池化与 Beta 证据头，实现在单次推理中分别预测 U_env 与 U_model；④ 通过 36‑token LoRA 桥接 3D 表征与 LLM 文本，提升多模态融合与不确定性校准 技术细节包括 3D UNet + FiLM 控制的视锥补全、Beer‑Lambert 透射率计算、Metric 3D RoI 与上下文 halo 池化、Beta 证据头、stop‑gradient 双头 U_env/U_model、36‑token LoRA 及其单次 softmax 熵融合 使用数据集：SemanticKITTI 语义场景完成（SSC）关键帧（4,649 帧）构建的 OccReason‑KITTI‑Diag 与 OccReason‑KITTI‑Clean（21,049 训练 / 4,716 验证） 通过与基线几何规则、零样本 7B/72B VLM、RGB‑Only LoRA、以及纯 3D 训练模型进行对比；评估指标包括 AUROC、AURC、ECE、MAE；QG‑3DGC 在 U_env 上达到 72.05% AUROC、U_model 上 72.29% AUROC、整体 All‑6 准确率 51.89%，并将 ECE 下降 4.6 倍、MAE 降至 2.66 m 局限性：仍依赖单帧 LiDAR 观测，无法处理深度动态遮挡；需要密集 SSC 标注，难以推广到其他数据集；模型结构较大，推理成本高；在多模态融合方面仍受 LoRA 词表与文本瓶颈限制

---

## 210. TS-Edit: A Model Editing Framework for Adversarial Defense in Time-Series Foundation Models

**arXiv ID:** 2612.04835 | [PDF](https://arxiv.org/pdf/2612.04835v1)

**作者:** Vaibhav Achar `[一作]`, Saptarshi Sengupta `[通讯]`

**关键词:** `Machine Learning` `Adversarial Attack` `Transformer` `Time Series` `Sequential`

提出了一种TS-Edit框架，在时间序列基础模型中通过局部化定位并编辑单一权重实现对抗攻击的修复。 将语言模型中的因果追踪与ROME等单层编辑方法迁移到数值时间序列预测任务，并重新定义了主体、目标与损失，首次证明单层修复可在保持模型整体行为不变的前提下显著降低攻击误差。 采用因果追踪（Causal Tracing）、ROME、SeqROME和MEMIT四种编辑技术，配合FGSM、BIM和PGD白盒攻击，在TimesFM 2.5模型上实现局部修复。 在UCI Electricity、ETTh1和Traffic三个公共时间序列基准上进行实验，使用长度1024的上下文和128步预测。 与未修复、单层ROME、迭代SeqROME和MEMIT等基线对比，单层ROME可将PGD攻击导致的NRMSE降至0.023，SeqROME进一步提升至0.016，MEMIT在PGD下得到最小NRMSE 0.014且特异性误差最低；在FGSM和BIM下SeqROME表现更稳健。 局部编辑在不同数据集和攻击强度下仍可恢复大部分误差，但对特异性（对干净输入的漂移）的敏感性不一，且编辑仅限于单一或少数层，无法处理更广泛的全局对抗扰动或多源攻击。

---

## 211. Continual Imitation Learning in World Action Models: Understanding Forgetting Across Modules

**arXiv ID:** 2612.04886 | [PDF](https://arxiv.org/pdf/2612.04886v1)

**作者:** Tianqi Wang `[一作]` (Hong Kong Polytechnic University), Jingcai Guo `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Robotics` `World Model` `Auto Encoder` `Text` `Sequential`

提出了无回放连续模仿学习框架 WISES，针对模块化 World Action Models 进行遗忘分析，并设计任务特定参数扩展、冻结共享世界模型以及两阶段世界信息增强的技能选择。 ① 系统化分析了模块化 WAM 的遗忘与传播，指导知识保留与容量分配；② 设计了专门针对 WAM 的无回放 CIL 框架 WISES；③ 通过世界模型预测与自编码器相结合的两阶段技能选择，提高了对指令变化的鲁棒性。 使用参数隔离与 LoRA 扩展、冻结共享世界模型、上下文与动态自编码器、世界模型预测损失监督、两阶段技能选择器等技术。 在 LIBERO 数据集（Goal、Object、Spatial 三套任务）上进行实验。 与多种 Replay-free、Replay 及现有 CIL 方法（如 REGEN、CLARE、LOTUS、SeqFT、EWC、SeqLoRA 等）在 CL-only 与 Grouped-Base 两种评估设定下对比，WISES 在 AUC、FWT、NBT 等指标上均超过或匹配最优方法，尤其在 LaWAM 上 AUC 提升约 16‑25%。 主要局限在于仅验证了两种 WAM 架构；冻结世界模型可能限制对动态显著变化任务的适应；随着技能数量增加，技能选择的自编码器与存储成本仍需进一步优化。

---

## 212. Deploying and Optimizing SmolVLA Base on AMD XDNA 2

**arXiv ID:** 2612.04387 | [PDF](https://arxiv.org/pdf/2612.04387v1)

**作者:** Haoyue Zhang `[一作]` (Cornell University), Haoyue Zhang `[通讯]` (Cornell University)

**通讯引用:** 642 | [OpenAlex ID](https://openalex.org/A5115594254)

**关键词:** `Hardware Architecture` `Robotic Intelligence` `Vision-Language-Action Model` `Image` `Multimodality`

将原始 AMD XDNA 一代部署迁移至 XDNA 2，并通过重构 Vision 层、Connector 归约、缓存管理和数值精度校正，使 SmolVLA Base 450M 策略在 NPU 上完成完整推理。 创新点在于：① 将 Vision 12 层改为持久化的 MLIR‑AIR 程序，显著减少内核调度；② 在设备侧完成 Connector 的全矩阵归约；③ 通过缓存标志重置和 BF16/RNE 计算改进，保证与 PyTorch 参考的数值一致。 技术手段包括：MLIR‑AIR 与 MLIR‑AIE 编译器、Allo 组合模型、AIE2P 计算核、BFP16/ BF16 数据布局、DMA 与 FIFO 资源调度、Python 与 C++ 交互的 XRT 运行时。 使用的数据集为：LeRobot SmolVLA Base（三摄三视图、指令与状态）、DROID 机器人抓取数据集（100 条中点样本）以及合成与随机图像的额外测试集。 通过与官方 PyTorch 参考的最终动作误差容忍度（|x−r| ≤ 0.1+0.1|r|）对 133 个案例进行验证，所有案例通过；终端推理平均延迟为 1.473 s（三进程中位数），相比历史 CPU 555 ms 仍略慢，但已实现 18% 的提升。 局限在于：Vision 12 层内部仍有误差（NRMSE 0.05‑0.07）；Expert 重复执行成本高，导致整体推理时间仍高于 CPU；缺乏能耗、真实机器人任务成功率和大规模随机输入的进一步评估。

---

## 213. Learning Memory Update Policies for Streaming Video Understanding through Reinforcement Learning

**arXiv ID:** 2612.04928 | [PDF](https://arxiv.org/pdf/2612.04928v1)

**作者:** Xiaokun Sun `[一作]` (University of Science and Technology of China), Linli Xu `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Reinforcement Learning` `Vision Language Model` `Video` `Text`

设计并训练了一个基于强化学习的视觉记忆更新框架（MURL），通过学习在流式视频中递归保留重要视觉标记来支持视频理解。 首次将视频级字幕反馈作为奖励，递归学习记忆更新策略，并引入视觉历史门控融合历史重要性，使得在冻结的视觉‑语言主干上实现高效的记忆压缩。 采用强化学习（Gumbel‑TopK采样）、轻量化选择器与视觉历史门控、冻结的 Qwen3.5 视觉语言主干、字幕交叉熵作为奖励信号以及递归记忆压缩策略。 使用 StreamingBench、OVO‑Bench 和 Video‑MME（在流式协议下）作为评测数据集，并在 Qwen3.5‑4B 与 Qwen3.5‑9B 上进行训练。 与三种改编的记忆基线（PEMF、QueryStream、FluxMem）在相同主干与令牌预算下比较，MURL 在所有基准上获得最高的整体分数，尤其在中长视频的 Video‑MME 中表现显著提升。 仍需冻结主干，无法自适应模型参数；只针对视觉标记的压缩，对文本或音频模态的记忆未覆盖；奖励基于单句字幕，可能限制对更细粒度任务的指导。

---

## 214. Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs

**arXiv ID:** 2612.04365 | [PDF](https://arxiv.org/pdf/2612.04365v1)

**作者:** Filipe Laitenberger `[一作]` (Humboldt University of Berlin), Alan Akbik `[通讯]` (Humboldt University of Berlin)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text` `Benchmark`

本文利用程序自动生成的多步推理问题与其完整证明，替换指令调优混合数据中少量比例（1%–25%），研究其对大语言模型推理性能的影响。 创新点在于证明：无教师模型、无人工标注的程序生成推理数据能够显著提升通用指令调优模型的推理与多步推理能力，并揭示其提升机制——一是模型学会跟踪中间结论，二是校正模型对答案标签的偏置。 技术上使用基于前向链推理的程序生成器，提供两种表述（formal 与英语），在 Qwen2.5-7B 及其他规模/家族模型上进行指令调优与后训练，评估多项逻辑与多步推理基准。 使用的数据集包括 Dolci/Tulu 3 指令混合、程序生成的推理问题（链长最高25）、ProofWriter、FOLIO、BIG-Bench Hard、GPQA-Diamond、LongBench、HotpotQA、2WikiMQA、MuSiQue 等标准基准。 在固定训练样本量下，比较不同占比（1%、5%、10%、25%）的效果，Qwen2.5-7B 在 ProofWriter 深度3提升约13.9分，FOLIO +6.4分，BIG-Bench Hard +6.9分，GPQA-Diamond +12.8分，平均提升约7.1分；仅需1%占比即可让模型生成符号检验通过的长推理链，且多模型、多规模均保持类似提升。 限制包括：实验规模仅到 200k 样本，formal 表述在某些模型上可能产生负面影响；OLMo-2 等模型对该方法的适应性较差；只验证了特定推理与多步任务，未探讨更广泛任务或强化学习等进一步提升方法。

---

## 215. Hierarchical Text-mapped Visual Outlier Exposure for Open-Set Generative Model Attribution

**arXiv ID:** 2612.05358 | [PDF](https://arxiv.org/pdf/2612.05358v1)

**作者:** Shuai Tang `[一作]` (Sichuan University), Yinjie Lei `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Anomaly Detection` `Classification` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text`

提出一种基于层级文本-图像结构和文本映射视觉异常曝光的开集生成模型归因框架HTVOE，能够在训练时利用已知架构与模型信息，同时通过文本“未知”提示生成多样化视觉异常，提升对未见模型和架构的归因能力。 创新点包括：① 构建统一的文本-图像层级结构（UTHS）以同时捕获架构级与模型级特征；② 设计文本映射视觉异常生成（TVOG）模块，将文本“未知”提示映射到视觉特征空间并通过mixup产生多样化异常；③ 引入跨层级与跨模态对齐损失，进一步强化归因边界；④ 在归因任务中首次系统性使用异常曝光提升开集识别性能。 核心技术包括：CLIP预训练模型（ViT‑L/14）作为特征提取器；条件网络（Con‑Net）实现文本层级关系；多尺度膨胀卷积适配器（MDC‑Adapter）增强视觉异常提取；Prompt Tuning、mixup、KL异常损失、交叉熵、相似度损失等训练策略。 使用自建数据集：ImageNet真实图像 + 22种公开生成模型（GAN、Diffusion、Flow、VAE、AR），每个已知模型低shot训练250张图，测试2000张；分别在 Protocol‑1（已知架构但未知模型）和 Protocol‑2（未知架构）两种开集设置下进行评估。 与多种闭集（Yu et al., DCT‑CNN, DNA‑Det, MAID）和开集（Girish et al., POSE, Li et al., Cioni et al., One for All）方法对比。HTVOE在闭集场景下ACC>99%，在开集场景中AUC和OSCR均高于对手10%以上，尤其在未见模型与架构的归因上取得最高分（如Protocol‑1 AUC 94.98%，OSCR 94.73%；Protocol‑2 AUC 99.54%，OSCR 99.21）。 局限性包括：仅针对静态图像，未扩展到视频；unknown prompts数量需手动调节，过多可能引入冗余信息；对不同文本表达形式的鲁棒性尚未深入探究；在真实场景中对噪声、压缩或后处理的耐受性仍待评估。

---

## 216. GLI: Graph Learned Index for Dynamic Graph Search

**arXiv ID:** 2612.04893 | [PDF](https://arxiv.org/pdf/2612.04893v1)

**作者:** Peng Tang `[一作]` (University of Tokyo), Yusuke Matsui `[通讯]` (University of Tokyo)

**关键词:** `Databases` `Computational Efficiency` `Graph`

提出Graph Learned Index（GLI），利用学习模型在动态图中高效支持属性选择、遍历、kNN等查询与实时更新。 创新点在于全局与顶点本地属性索引结合位置预测、缓冲变更和自适应候选扩展，既实现了高查询性能，又保持了低更新维护成本。 采用位置学习索引（PLR/PGM）、LSM式边/点混合存储、Morton编码坐标索引、候选范围自适应扩展以及权重约束下的路径估计等技术。 实验使用DBLP、Twitch、Wikipedia、LDBC属性图、USA道路网络以及多个DIMACS路网等多规模图数据集。 与AsterDB、Neo4j、KNN-Index等基线对比，GLI在属性选择、邻接访问、kNN索引构建和查询-更新等方面分别提升约1,000×、5–10×、27×、99×等显著性能优势。 限制在于仅支持等值/范围属性选择、单属性过滤，缺乏对多属性、文本前缀、复杂路径匹配等查询的直接支持；在极稀疏查询场景下候选索引的自适应扩展性能可能受限。

---

## 217. Half-compressions of periodic Golay pairs and joint realization at two frequencies

**arXiv ID:** 2612.04384 | [PDF](https://arxiv.org/pdf/2612.04384v1)

**作者:** Peiwei Wu `[一作]`, Qian Peng `[通讯]`

**关键词:** `Discrete Mathematics`

证明50是半压缩猜想失效的最小长度，并构造了长度50与130的周期Golay对，进一步推广到所有形如50·2^a10^b26^c的长度，展示任意两类和能同时实现。 首次给出半压缩猜想的最小反例，利用补差族与Turyn积等方法实现任意两类和的同时满足，并提出一种通用的乘子策略，可生成无限家族的周期Golay对。 主要技术包括：补差族（Đoković–Kotsireas的差族）、Turyn乘积构造、数论中的二次形式分解、对称变换（平移、反转、交替符号）以及对高维Gauss整数模四单位的等价类分析。 使用的“数据集”是公开的差族表和已验证的Golay对序列，所有构造序列都已附在补充文件中，并提供了Lean 4形式化证明与验证脚本。 比较方法：对比猜想所给的两种半压缩形式，检查实际构造序列的行和与交替行和；结果显示在所有研究长度内都能构造出既符合两种形式又能同时满足两类和的序列，证明猜想在这些长度不成立。没有传统意义上的计算性能指标，但构造时间和空间复杂度随长度呈多项式增长。 限制：研究仅覆盖偶数长度，且推导依赖于特定的差族与乘子可除性条件；未给出更一般长度的完整分类；对非经典长度（b+c>1）的行为仍需要进一步探索。

---

## 218. FoveaFocus: Foveated Width-and-Depth Visual Test-Time Scaling for GUI Grounding

**arXiv ID:** 2612.05094 | [PDF](https://arxiv.org/pdf/2612.05094v1)

**作者:** Zihang Li `[一作]` (Peking University), Baobao Chang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Large Language Model` `Image` `Text` `Multimodality` `Benchmark`

提出了 FoveaFocus，一种训练无关的视觉测试时缩放框架，用于将自然语言指令转化为 GUI 屏幕坐标。 创新点在于三阶段协同：并行宽度探索、单焦点非均匀重采样（foveated warp）和一致性门控的深度细化，完全基于模型输出坐标，无需内部注意力或微调。 使用的技术包括多样化全屏采样聚类、基于高斯密度的分离式重采样、坐标一致性门控与局部裁剪裁正、以及多尺度裁剪与选择的逐步推理。 采用了 ScreenSpot‑Pro 和 OSWorld‑G 两大高分辨率 GUI 基准数据集，并在四个冻结权重模型（Qwen3‑VL‑8B/32B、GPT‑6 Luna、UI‑TARS‑1.5‑7B）上评估。 与 RegionFocus、MVP 等现有无训练缩放方法相比，FoveaFocus 在单通道定位准确率上提升 11.2–18.5 分，达至 Qwen3‑VL‑32B 76.79% / GPT‑6 Luna 72.55%，并在多模型上超越所有公开的 GUI 专业模型。 主要局限为：额外的模型调用导致推理延迟；依赖全屏初始采样，一旦所有采样均离目标偏差，后续细化受限；对极小或远处文本的放大可能导致上下文失真。

---

## 219. Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies

**arXiv ID:** 2612.05317 | [PDF](https://arxiv.org/pdf/2612.05317v1)

**作者:** Jianheng Hu `[一作]` (Beihang University), Yang Li `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Reinforcement Learning` `Large Language Model` `Retrieval-Augmented Generation` `Multimodality` `Benchmark`

提出了Pass‑Critic闭环测试时控制框架，在每个决策点对采样候选动作块进行阶段语义验证并根据四类判定（Progressing、Premature、Redundant、Infeasible）决定是否执行、延迟或重采样。 创新点在于：① 用阶段语义而非单一标量评分来判定候选动作的适宜性；② 将每次判定结果实时存储并在后续 episode 中检索、对齐，形成在线‑离线双重记忆提升决策和生成的可重用性。 采用了基于 LLM 生成任务 DAG 的进度估计器、轻量级 MLP 进行阶段判断、Pass‑Critic 多头网络输出四种判定与排名/风险值，以及检索对齐和生成偏置机制。 在四个 manipulation benchmark 上进行评估：RoboTwin 2.0、LIBERO‑10、CALVIN、ManiSkill3。 与传统 scalar‑critic、V‑GPS、VLA‑ATTC、RoboMonkey 等基线对比，Pass‑Critic 在 frozen π_0.5 策略上成功率提升最高可达 15 pp，整体在四个 benchmark 上均取得显著性能提升（如 RoboTwin 的 +7 pp，CALVIN 的 +11 pp）。 局限性包括：只能在冻结策略上使用；记忆仅跨同一任务循环重用，缺乏跨任务迁移；进度估计存在 10–20 % 的误差；实验大多在仿真环境中完成，硬件验证仅为定性展示。

---

## 220. RoboIntervene: A Dataset for Learning When to Step In and How to Recover Robot Policy Execution

**arXiv ID:** 2612.05133 | [PDF](https://arxiv.org/pdf/2612.05133v1)

**作者:** Cixiao Zhang `[一作]` (Shanghai Jiao Tong University), Yin Xu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Multimodality`

本文构建了 RoboIntervene 数据集，记录了机器人视觉–语言–动作（VLA）和世界–动作模型（WAM）执行过程中的错误、干预点以及成功的纠正轨迹。 创新点在于将任务相关的干预注解与可执行的工具调用纠正轨迹相结合，提供跨策略、跨平台的干预学习数据，并首次将干预判断与纠正生成两项任务统一训练。 采用 Qwen3.8‑27B 进行微调，得到 Monitor（干预判断）和 Corrector（纠正生成）模型，利用视觉编码器、工具调用接口和 HexaShell 进行纠正执行。 数据来源为 LIBERO‑PRO、RoboTwin 2.0 与 RoboDojo 三大仿真平台，收集 29,000 次策略回放，并筛选 12,230 条高质量成功纠正轨迹。 在三平台闭环评估中，干预后任务成功率分别提升 18.94%、13.42% 与 21.50%；在未见的 MolmoAct2 策略上实现 8.97% 的相对提升；干预判断的 F1 达到 89.93%。 局限性包括数据仅来自仿真环境，真实世界多样性不足；纠正生成高度依赖预训练语言模型，可能受限于模型推理质量。

---

## 221. Feature-Mesh: Semantic Mesh Reconstruction for Open-Vocabulary 3D Segmentation within One Minute

**arXiv ID:** 2612.04966 | [PDF](https://arxiv.org/pdf/2612.04966v1)

**作者:** Zhen Ling `[一作]` (Wuhan University), Qingzhou Mao `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Vision Language Model` `Image` `Mesh`

论文提出一种无优化、基于语义网格的框架，能够在一分钟内完成多视角RGB输入的开放词汇3D分割，并能进一步应用于实例分割与视觉问答。 创新点包括：①将三角网格与每个顶点对应的语言特征相结合，构建显式语义网格；②利用VGGT提取几何先验并通过TSDF快速生成基本网格；③引入主成分压缩、三角网格投影融合与双向拉普拉斯平滑的无优化语言特征提升一致性。 技术手段包括VGGT的几何推断、TSDF重建、CLIP的视觉语言特征提取、PCA特征压缩、多视图网格投影融合、双向拉普拉斯平滑以及最终的CLIP文本检索。 实验使用LERF和3D-OVS两大开放词汇3D分割基准，分别在实例分割上采用Lerf数据集，在视觉问答上使用ScanQA。 与LangSplat、OpenGaussian、COS3D等基线对比，mIoU提升0.7–11.7个百分点，mAcc提升至近乎100%，平均处理时间从数十分钟降至0.5–1分钟，速度提升50–290倍，显著优于现有方法。 局限性在于仅针对静态场景，缺乏在线增量构建与动态对象处理，未来需扩展到4D开放词汇场景理解。

---

## 222. FonBench: A Tone-Aware Benchmark for Fongbe Speech Recognition

**arXiv ID:** 2612.04743 | [PDF](https://arxiv.org/pdf/2612.04743v1)

**作者:** Fréjus A. A. Laleye `[一作]` (Opscidia), Mahuna Akplogan `[通讯]` (Ministry of Digital Transformation and Innovation)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Supervised Fine-Tuning` `Audio` `Benchmark`

本工作构建了FonBench，一个面向非洲语言Fongbe的公开排行榜，评估并对比了87种不同架构、大小与解码方式的语音识别系统，重点关注音调的识别质量。 创新之处在于：①引入音调感知的评分标准，能区分音节正确与音调错误；②实现无泄露的私有测试集评估框架；③通过统一实验方案对比数据、架构、模型规模、解码器、语言模型与系统组合的影响，提供针对低资源语调语言的可复现基准。 使用了多种自监督编码器（wav2vec 2.0、w2v‑BERT、MMS、Omnilingual、HuBERT、Whisper）与CTC或LLM式解码器；结合KenLM/神经LM融合、ROVER系统组合，并在统一评测流水线中实现了音调与无音调两种WER/CER的计算。 基准使用JML Fon v2.1私有测试集（6,382句、13.97 h、60位说话人），所有评测样本与训练集在片段、说话人和句子上均保持互异；训练数据主要来自JML Fon语料及社区公开的Fon语料。 评测方法是提交Hugging‑Face模型仓库，系统被固定版本评估；每个模型在同一试题上得到带音调和不带音调的WER，差值即音调错误率；最佳系统WER为13.59%，最差（未使用JML训练）为54.10%，显示数据量远比模型规模更关键，音调恢复率约90%。 局限性包括：仅有一套私有测试集且仅在一个采集协议下验证；数据来源声明不完整；未提供置信区间、说话人细分或推理速度指标；音调恢复率估算基于两组聚合分数，缺乏对齐级别精度；未覆盖朗读、对话或长篇语料。

---

## 223. Qure-VL: Long-Tail Automated Radiology Report Generation

**arXiv ID:** 2612.04873 | [PDF](https://arxiv.org/pdf/2612.04873v1)

**作者:** Sahil Sahil `[一作]` (Qure.ai), Manoj Tadepalli `[通讯]` (Qure.ai)

**关键词:** `Artificial Intelligence` `Generation` `Classification` `Transformer` `Vision Language Model` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Image` `Text` `Multimodality` `Electronic Health Records`

构建了基于 Qwen3.5-2B 的胸片报告模型 Qure‑VL，能够在 100+ 病理概念上生成结构化报告，并通过可阈值化的多标签分类头提供可控的诊断决策。 创新点包括：① 采用全本体监督结合 RadThought 长链推理、知识图谱与空间定位，系统化构造报告生成的中间表示；② 在视觉编码器上融合 132‑label ML‑Decoder 头，独立提供阈值化诊断分数；③ 通过三阶段课程训练和正负标记权重调节，让生成器的决策点可调，显著提升检测敏感度。 使用的技术：Qwen3.5-2B 视觉‑语言模型、ML‑Decoder 多标签分类头、词权重正负标记损失、结构化监督（RadThought、知识图谱、定位框）、归一化、概率校准（Platt、Isotonic）、评估指标（CheXbert、AUROC、ECE、Brier、IoU 等）。 数据集：MIMIC‑CXR、CheXpert Plus 与额外购买的胸片，构成 10.62M 对话训练集；测试集 31,000 张胸片（每个 100+ 标签至少 100 正例），并设有 50,302 张用于定位评估的额外样本。 与 5 个开源 VLM（UniRG‑CXR、CheXOne、MedGemma‑4B/1.5‑4B/27B）以及 4 个闭源通用模型（GPT‑6 Astra、Gemini 3.1 Pro、Claude Opus 5.5、DeepSeek v4.1 Flash）在单图像报告任务下进行对比。Qure‑VL 的 classification→FIR 路径微 F1 为 0.539，超过开源 0.524、闭源 GPT‑6 0.529；其 132‑label 头宏观 AUROC 达 0.887，decoder Youden J 从 Stage‑2 的 0.220 提升至 0.447，说明阈值化决策显著改善。 局限性：① 目标标签由教师模型从报告生成，可能继承报告缺陷和格式错误；② 正负标记权重为全局设置，未针对类或本体层次细化；③ 阈值与校准拟合未完全独立于评估集；④ 基准为内部富集样本，非真实人群；⑤ 对比协议与模型输入、提示不完全一致，难以做绝对排名；⑥ 未进行外部验证、专家评审或临床工作流程研究。

---

## 224. Observability-Aware Surface-Driven Liver Navigation: Calibrated Per-Target Certificates and Sensing Decisions

**arXiv ID:** 2612.04794 | [PDF](https://arxiv.org/pdf/2612.04794v1)

**作者:** Bowen Xiang `[一作]` (Vanderbilt University), Haoran Zhang `[通讯]` (Vanderbilt University)

**关键词:** `Computer Vision and Pattern Recognition` `Biomedical Data`

开发了一种针对每个目标的可观测性证书，评估表面驱动肝脏导航估计是否可信，并给出下一步测量决策。 创新点在于将有限元注册后验通过多层高斯条件化拆分为可观测性层、模型误差、传感器限制和采集限制四部分，并通过证书映射到具体行动，实现实时决策。 采用线性弹性有限元模型、Gaussian 条件化与贝叶斯后验、Kennedy–O'Hagan 识别规则、Sobol 近似、目标风险分数和分形预测对比等技术。 使用了 Sparse Data Challenge 真实肝脏模型、P2P 体外实验、独立实验室体外仿真以及一只猪肝体内实验的数据集。 与 SED、距离/深度等风险分数以及分形预测证书对比；在体外模型中覆盖率达到 95%–98%，误差率低于基准，AUC 优于 SED；体内实验未通过预注册测试，显示模型局限。 局限在于仅适用于线性弹性单体模型，无法处理多体肝脏运动、姿势不确定性、内部误差无法仅靠表面数据识别；对大变形和体内环境的适用性有限。

---

## 225. Liar's Vertex-Edge Domination on Distance-Hereditary and Chordal Bipartite Graphs

**arXiv ID:** 2612.05090 | [PDF](https://arxiv.org/pdf/2612.05090v1)

**作者:** Debojyoti Bhattacharya `[一作]` (GITAM School of Science), Kamal Santra `[通讯]` (Indian Institute of Technology Guwahati)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文给出了在距离保真图上求最小谎言顶点-边统治集的线性时间算法，并证明在弦形双边图上该问题为NP‑完全。 创新点在于提出十一维受限计数状态表与精确的并行规则，实现线性时间动态规划；以及构造了从支配集到谎言顶点-边统治集的等价构造，得到显式关系γ_LVE(G′)=3n+γ(G)，从而完成NP‑完全性证明。 主要技术包括：距离保真图的二叉分解树、受限计数查询与配置向量、状态合并的封闭性证明、以及从支配集的多项式归约。 本文为理论工作，未使用实验数据集；所有结果均为理论证明与算法分析。 相较于先前针对特殊图类的线性或多项式算法，本文的算法在距离保真图上实现O(n+m)的线性时间；而在弦形双边图上则通过构造证明了问题的NP‑完全性，说明不存在多项式时间算法。 局限性在于状态空间的常数项4^11非常大，实际实现时需要进一步压缩状态；仅对距离保真图与弦形双边图给出了结果，尚未扩展到更广泛的图类或提供实验性能评估。

---

## 226. Majorization Minimax Optimality: A New Analysis Paradigm for Online Resource Allocation

**arXiv ID:** 2612.04735 | [PDF](https://arxiv.org/pdf/2612.04735v1)

**作者:** Siddhartha Banerjee `[一作]` (Cornell University), Robert Kleinberg `[通讯]` (Cornell University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Large Language Model`

研究在多项式基多面体约束下的在线公平分配问题，并提出水填充（Water‑Filling）算法以实现负载均衡。 创新点在于提出了“主要化极小化最优性”（MMO）这一最坏情况下的公平性基准，并证明水填充算法在广泛的目标函数和基准下均实现此最优性，达成了前所未有的通用最优性。 使用主要化理论、传输规划、Gale 需求定理以及凸优化框架进行严格证明，并借助大型语言模型自动生成部分关键引理和竞争比分析。 本研究为理论性工作，未使用实际数据集；所有结果均通过数学证明得出。 通过与主要化预序进行直接比较，将公平性指标映射为竞争比、损失和α‑损失等一致性支付函数；水填充算法在这些衡量指标上取得最优或已知最优下界（如1/n的竞争比，特定目标的精确竞争比）。 局限性包括仅适用于可分割资源和多项式基多面体约束；对不可分割项目或非凸/非对称目标的扩展尚未得到证明；同时对随机化对手的最优性要求支付函数为凸且一致。

---

## 227. Partial Conflict-Free Coloring on AT-Free and Permutation Graphs

**arXiv ID:** 2612.04445 | [PDF](https://arxiv.org/pdf/2612.04445v1)

**作者:** Sriram Bhyravarapu `[一作]` (Indian Institute of Technology Guwahati), Kamal Santra `[通讯]` (Indian Institute of Technology Guwahati)

**通讯引用:** 58 | [OpenAlex ID](https://openalex.org/A5032937760)

**关键词:** `Data Structures and Algorithms` `Graph`

研究了部分冲突自由着色（partial conflict‑free coloring）在AT‑free图、共比较图和排列图中的复杂度与算法，证明判定是否需要两色是NP‑难，并给出三色线性时间构造、单色最大权独立集及排列图的动态规划求最优染色。 创新点在于：①首次将共比较图和排列图作为目标图类引入冲突自由着色研究；②证明在连通共比较图（直径三）上判定两色可行性为NP‑难；③提供全图三色线性算法及单色最高权独立集算法；④设计基于排列图两端序的O(n^9)动态规划实现最优染色。 采用了图论结构理论（AT‑free、共比较图、排列图）、变换与替换（模块、子图代换）、最大权独立集与效率支配、以及基于排列图端点顺序的动态规划。 未使用实测数据集，所有结果均为理论构造与证明；主要构造包括 Exact Cover by 3‑Sets 的实例、共比较图与排列图的特殊构造。 通过理论证明与多项式/指数运行时间对比，得到：共比较图单色可行性可在O(n+min{m²,n³})时间内判定；排列图两色可行性可在O(n^4k)时间内判定；最优染色可在O(n^9)时间得到；相比传统基于模数宽度的算法显著改进了常数因子，但仍具有高阶多项式复杂度。 主要限制包括：排列图最优染色算法时间仍为O(n^9)，需进一步降低；对于排列图闭邻域的两色可行性尚未完全解决；仅覆盖AT‑free类的图，其他图类的复杂度仍未知。

---

## 228. Nostos: Towards Place Permanence in Interactive World Generation

**arXiv ID:** 2612.04759 | [PDF](https://arxiv.org/pdf/2612.04759v1)

**作者:** Guoxi Huang `[一作]` `[通讯]` (Aston University), Guoxi Huang (Aston University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Retrieval-Augmented Generation` `Image` `Video` `Text`

提出一种视图对齐投影记忆（view‑aligned projective memory）方案，利用冻结的流式视频 Diffusion 模型（DiT）在不改动其权重或 KV 缓存的前提下，实现对场景的长期空间持久性与前景主体的连贯性。 创新点：
- 双槽 3D 投影记忆（短视距/长时延两层），通过射线视锥重叠检索获取最合适的历史视角；
- Null‑slotted 交叉注意力读者，在注意力分布中加入零残差槽，动态分配静态背景与前景运动；
- 噪声不变静态先验与分层流损失，将高噪声阶段用于布局对齐，低噪声阶段保留细节；
- 两阶段连续‑离散训练策略，使读者能在连续噪声分布下学习结构先验，再在离散 Euler 步骤中微调。 技术手段：3D 射线视锥重叠检索、像素空间投影与重新编码、深度与基准比例的动态校准、静态表面先验估计、Null‑slotted 交叉注意力、分层流损失、稀疏跨阶段训练。 使用数据集：
- 21 个文本生成的第三人称游戏世界（自定义 + Matrix-Game 3.5 库），
- CARLA 真实轨迹 43 条带有地面真实渲染的回访段，
- WorldScore 第一人称探索数据（12 条开发 prompt + 44 条未见 prompt），
- 单图初始化的第三人称场景与公开的 Matrix-Game 3.5、Memorizon、SANA‑WM 对照。 比较方式与性能：
- 在第三人称回访实验中，背景 PSNR 从 10.78 dB 提升至 16.46 dB，LPIPS 从 0.607 降至 0.374；
- 在 CARLA GroundTruth 回访中，背景 PSNR 从 8.55 dB 提升至 14.46 dB，LPIPS 从 0.568 降至 0.578；
- 在第一人称终点/路程回访中，终点 PSNR 提升至 13.67 dB（相对 Hy‑Nomas 提升 3.94 dB），LPIPS 降至 0.307；
- 对比 Matrix‑Game 3.5、Memorizon、SANA‑WM 等公开模型，均在背景 PSNR、LPIPS、主体一致性（Subj. DINO）等指标上取得领先；
- 运行时约 1.48× H100 单帧推理速度，额外参数仅 0.115%。 局限性：
- 仍需额外约 0.115% 可训练参数；
- 对相机位姿估计有一定依赖，极端快速运动或视角跳跃仍可能出现漂移；
- 两阶段训练复杂，难以一次性训练；
- 对光照、材质极端变化的鲁棒性尚待进一步验证。

---

## 229. What Crosses Borders on Netflix? Origins, Markets, and Genre Signatures

**arXiv ID:** 2612.04986 | [PDF](https://arxiv.org/pdf/2612.04986v1)

**作者:** Haewoon Kwak `[一作]` `[通讯]` (Indiana University Bloomington), Haewoon Kwak (Indiana University Bloomington)

**关键词:** `Social and Information Networks` `Tabular` `Time Series`

基于Netflix 94个市场236周的Top-10榜单，研究了标题层面跨境热门进入情况。 首次将标题级别的内容、产地与消费市场基线相结合，揭示了跨境可见性的主导结构与局部签名。 采用固定效应模型、AUC交叉验证以及dyadic proximity块的增益对比，检验内容交互与地理/文化距离的作用。 使用近44万条Netflix Top-10记录和TMDB元数据（产地、流派、时长、连环片等）。 模型在保留两侧基线后，内容块提升AUC约0.069，持续热度提升0.144；dyadic距离对AUC仅增0.013；Steam游戏榜亦复现相同层级。 受限于榜单主流视角、缺乏个体观看时长、算法与许可混合效应、内容标签不完整及跨平台推广性不足。

---

## 230. A Simple Weighted Regression for Private Linear Contextual Bandits

**arXiv ID:** 2612.04644 | [PDF](https://arxiv.org/pdf/2612.04644v1)

**作者:** Xingyu Zhou `[一作]` `[通讯]` (Wayne State University), Xingyu Zhou (Wayne State University)

**关键词:** `Machine Learning` `Safty and Privacy` `Optimization` `Reinforcement Learning`

针对具备对抗性上下文的线性情境多臂赌博机，提出了一个利用不确定性加权的 LinUCB 变体，并配合私有稀疏更新机制，得到高概率上界为 O(d√T + d^(5/2)√log(1/δ)/ε) 的伪回报。 创新点在于：①将不确定性加权（来自鲁棒性研究）引入私有性控制，以可调节的影响上限降低统计量敏感性；②通过 AboveThreshold 机制实现稀疏更新，避免树状持续发布和额外的凸优化；③在协方差更新时加入保守校正保证正定性，进而实现高概率置信区间不受隐私噪声影响。 核心技术包括：加权岭回归、对协方差与得分统计的左正则化后使用 Gaussian 机制、AboveThreshold 检测块界、稀疏更新与单一状态维护、以及在协方差几何下的敏感性上限分析。 未在实验中使用任何公开数据集；研究以理论分析为主，未给出实证结果。 通过理论比较，论文展示其上界保持了非私有 LinUCB 的 O(d√T) 主项，而隐私项仅为多项式加法；相较于已有工作，该方法在对抗性上下文下实现了仅多项式增益的隐私代价（而非 √T 级别）。 主要限制在于隐私项为 O(d^(5/2)/ε)，比现有最优的 O(d^2/ε) 仍高；此外，该算法仅给出理论结果，缺乏实验验证；实现时需要维护 O(d^2) 存储与 O(d) 次回归更新。

---

## 231. SonoMeasure: Beyond Visual Recognition Toward Quantitative Ultrasound Understanding

**arXiv ID:** 2612.04991 | [PDF](https://arxiv.org/pdf/2612.04991v1)

**作者:** Yasamin Medghalchi `[一作]` (University of British Columbia), Ilker Hacihaliloglu `[通讯]` (University of British Columbia)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Vision Language Model` `Large Language Model` `Prompt Engineering` `Image` `Biomedical Data` `Ultrasound`

构建了SonoMeasure基准，用于评估视觉-语言模型在超声图像中定量测量（肿瘤几何、强度特征和解剖测量）性能，并对比了图像仅输入与配合掩码/叠加的两种设置。 创新点在于：①首次大规模量化超声测量任务，覆盖33,577张图像与140,552个连续问答；②通过双设置评估定位与定量误差的分离；③系统揭示医学适配并未显著提升定量能力，且模型常因提示默认值失真。 采用现有15个通用与医学视觉-语言模型（如GPT-6-Sol、HuatuoGPT、MedGemma等），使用VLMEvalKit+SonoMeasure扩展，提示设计为JSON输出，并用掩码或叠加图像辅助定位。 数据集来自22个公开超声数据集（包括乳腺、甲状腺、肺、卵巢、肝、颈部淋巴结等肿瘤和眼球、颈动脉、胎儿、心脏、产科等解剖测量）。 评估方法采用归一化MAE、相对误差和覆盖率；结果显示：几何测量在给定掩码时显著下降（如GPT-6-Sol从23.0%降至4.5%），但强度特征误差几乎不变；医学适配带来不一致的提升，且多模型表现出提示驱动的数值默认，整体性能仍远低于人类专家。 局限性包括：①未验证测量结果的临床诊断价值；②定位与测量的辅助格式不同，未单独评估其影响；③基于patch的视觉编码难以保留像素级统计，导致强度特征量化瓶颈；④存在模型对提示默认值的依赖，需进一步改进数值输出可靠性。

---

## 232. FashionDraft: Resolving Structural Ambiguity in Text-To-Image Fashion Generation

**arXiv ID:** 2612.05373 | [PDF](https://arxiv.org/pdf/2612.05373v1)

**作者:** Santhosh V `[一作]` (TCS Research), Monika Sharma `[通讯]` (TCS Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

提出一种两阶段文本→灰度时装草图→高质量图像的生成框架FashionDraft，先自动生成结构一致的手绘式草图，再以草图和文本共同条件生成逼真图像。 将草图视为首要生成任务，并引入结构感知损失（轮廓边界损失与通道方差损失）以强制保持姿态、比例和灰度一致性；通过LoRA实现对SDXL的高效微调；构建专门的FD‑Sketch时装草图数据集。 基于Stable Diffusion XL的扩散模型，使用LoRA参数高效微调；采用MSE扩散损失，并加入Sobel边缘提取的轮廓损失和RGB通道方差损失；评估时使用CLIP、DINOv2、Chamfer Distance、Silhouette Matching等指标。 自建FD‑Sketch数据集，包含数千条文本与对应灰度时装草图；并使用SDXL预训练模型生成的图像用于数据增强。 与直接文本→图像的SDXL基线以及仅使用MSE、仅使用CVL、仅使用SBL等 ablation 进行对比；联合损失实现FID从85.33降至65.67，Chamfer Distance降低，Silhouette Matching提升，整体结构与视觉质量显著优于基线。 草图仍缺乏真实手绘笔触细节和纹理，属性对齐精度有限；现有评测指标不完全适用于抽象草图，缺乏专门的草图评估标准。

---

## 233. CoLE: Coordinated Learning and Evolution of Acceleration Policies for Video Diffusion

**arXiv ID:** 2612.05037 | [PDF](https://arxiv.org/pdf/2612.05037v1)

**作者:** Houze Zhu `[一作]` (University of Electronic Science and Technology of China), Tao Huang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Transformer` `Diffusion model` `Large Language Model` `Reinforcement Learning` `Video` `Benchmark`

本工作提出CoLE框架，通过学习基准控制器并利用LLM离线演化的条件程序，在保持视频扩散模型权重不变的前提下，实现分辨率调度、稀疏注意力与预测重用的动态协同，从而显著提升视频生成的速度与质量。 创新点在于将状态感知的基准策略与离线搜索演化的可执行程序相结合，首次通过完整轨迹评估捕获跨机制协同效果，并在不增加LLM推理成本的情况下实现动态自适应推理。 采用的核心技术包括：共享编码器+Transformer的状态感知决策网络、匹配反事实轨迹的强化监督、LLM生成的程序编辑与反馈驱动的演化搜索，以及在部署时仅使用冻结控制器与规则程序。 实验使用了Wan2.1‑T2V‑1.3B、CogVideoX‑2B、Wan2.2‑TI2V‑5B三种视频扩散模型，并在VBench、EvalCrafter等公开评测集上进行评估。 与原生模型、Sparge、TeaCache、SVG2等基线相比，CoLE在VBench上实现5.91×速度提升、EvalCrafter上6.59×提升，质量仅下降0.2分或略有提升；在CogVideoX‑2B、Wan2.2‑TI2V‑5B上分别获得2.56×和3.28×的加速。 主要局限包括：需要额外的LLM离线搜索时间与资源，演化过程对搜索策略敏感；冻结的基准控制器可能限制了进一步的性能提升；在极端复杂视频或新模型上泛化能力尚未充分验证。

---

## 234. Dovetail: Enabling FP4 KV Cache for Efficient LLM Serving on FP8-Capable GPUs

**arXiv ID:** 2612.04377 | [PDF](https://arxiv.org/pdf/2612.04377v1)

**作者:** Chengxi Liao `[一作]` (Hong Kong University of Science and Technology Guangzhou), Zeyi Wen `[通讯]` (Hong Kong University of Science and Technology Guangzhou)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出一种 FP4 KV 缓存与 FP8 Tensor Core 兼容的表示–核–运行时共设计方案，在 LLM 服务器中实现高效的 KV 缓存压缩与解码。 创新点：1）将 E2M1 代码直接映射为 E4M3 FP8 进行 WGMMA，避免高精度重构；2）采用固定后 RoPE 中心化和逆比例查询–键缩放校准，保持四位精度的准确性；3）统一的分页缓存支持 decode 与缓存前缀 append 两种解码模式；4）仅需 FP8 计算单元即可部署。 使用低位量化、FP4 代码压缩、FP8 矩阵乘、在线软最大化、FP8 Tensor Core WGMMA、离线 Key 中心化与比例校准、vLLM 页式调度、FP16 后备。 评估数据集包括 Qwen3-8B、Qwen3-32B、Llama-2-7B、Llama-3.3-70B、LongBench、RULER、WikiText-2、GSM8K、MATH-500、MMLU-Pro、GPQA Diamond、AIME、HumanEval。 与 FlashAttention-3（FP8）、SAW-INT4、BitDecoding、TurboQuant 等基线比较，在 H100 上解码吞吐量提升 1.39–1.69×，相较最快四位基线 1.15–2.02×；在 vLLM 服务器上并发请求提升 1.64–1.91×，解码步吞吐提升 1.25–1.77×；质量与 BF16 KV 接近。 局限：1）与 BF16 KV 仍有轻微准确性差距；2）需要离线校准并且对 KV 缓存更新产生一定写入开销；3）仅支持 FP8 计算单元，低端 GPU 可能不兼容；4）对极大上下文或超大模型的支撑受限于分页策略。

---

## 235. An $O(\log\log n)$ Upper Bound on the Price of Stability for Undirected Multicast Shapley Games

**arXiv ID:** 2612.04364 | [PDF](https://arxiv.org/pdf/2612.04364v1)

**作者:** Jingyuan Huang `[一作]` (Tsinghua University), Yang Yuan `[通讯]` (Tsinghua University)

**通讯引用:** 6342 | [OpenAlex ID](https://openalex.org/A5022470586)

**关键词:** `Computer Science and Game Theory` `Optimization` `Graph`

本文针对无向多播Shapley网络设计游戏，证明了最优纳什均衡与社会最优之间的价格稳定性上界可提升到O(log log n)，即大幅改进了先前的O(log n/ log log n)上界。 创新点在于提出一种新的负载区间分解（load‑range decomposition），并给出对低负载（< K）边的潜在贡献上界为2H_{8K}，从而在每个区间内将边的成本控制在常数倍OPT；结合随机路径构造与代表选择，实现对潜在函数的期望上界推导。 使用的技术包括：
- 潜在函数（harmonic potential）与纳什均衡的等价性；
- 将边按负载划分为1→4, 4→16, 16→256, … 的区间；
- 通过对源点进行分组（grouping）与随机代表选取，构造新的路径配置P^(K)；
- 对复制尾部（copied tail）与局部段（local segment）分别上界，并利用期望H_Z ≤ H_k 的不等式处理随机变量的期望。 该工作为理论分析性研究，无需使用任何实验数据集；全部结果均来自数学证明。 相较于先前的O(log n/ log log n)上界，本文实现了指数级的改进，得到O(log log n)；与已知的常数下界（Ω(1)）相比，仍存在上界与下界之间的巨大差距。 限制与未解问题：
- 上界仍未能与已知的常数下界匹配，存在Ω(√(log log n))–O(log log n)的巨大间隙；
- 结果仅适用于选取全局潜在最小化的纳什均衡，无法保证所有均衡的上界；
- 论文仅提供理论分析，没有实证验证或对具体实例的实验评估。

---

## 236. CETaD: Contradiction Extraction from Textual Data using Siamese Network Embeddings

**arXiv ID:** 2612.05348 | [PDF](https://arxiv.org/pdf/2612.05348v1)

**作者:** Amirhossein Derakhshan `[一作]` (Iran University of Science and Technology), Hossein Rahmani `[通讯]` (Iran University of Science and Technology)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Contrastive Learning` `Text` `Biomedical Data`

提出CETaD方法，利用在NLI上训练的Siamese网络与代表点对齐，高效检索文本语料中的矛盾句子对。 创新点在于通过代表点与Siamese网络的组合实现对大规模文本的O(n)矛盾检索，而非暴力O(n²)，并提出相似度与偏差词评分的排序策略。 采用RoBERTa fine‑tuned的Siamese网络、MLP分类器、代表点选择算法及相似度/偏差词的排序分数。 训练集使用SNLI和MNLI；评估集包括Check‑COVID fact‑checking数据集以及从PubMed抽取的医学摘要。 与随机基线比较，CETaD在Check‑COVID数据中提取的矛盾对正确率显著提高，Siamese网络在NLI测试集上约79%准确率；在PubMed上对前10/100检索的矛盾比例也明显高于随机。 受NLI数据集偏差影响，检索出的矛盾对可能缺乏真正的语义对立；需构建专门的矛盾句子语料库并进一步优化代表点选择与排序方法。

---

## 237. Geometry-Aware Neural Rendering for High-Resolution Novel View Synthesis

**arXiv ID:** 2612.04927 | [PDF](https://arxiv.org/pdf/2612.04927v1)

**作者:** Jialiang Wang `[一作]` (Zhejiang University), Hui-Liang Shen `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Gaussian Splatting` `Image` `Point Cloud`

该论文提出了 GeoSharp，利用可靠粗糙几何构建点状神经高斯原语，并通过几何感知细节恢复实现 2K 分辨率实时视角合成。 创新点在于：①点状神经高斯原语结合共享 3D 点与可靠性感知，编码高分辨率外观；②几何感知细节恢复利用高斯渲染深度作为对应关系，配合可变形采样实现源视图一致的细节恢复。 使用技术包括 3D 高斯投影、点可靠性编码、神经特征编码、轻量化图像空间解码、几何导向对应与可变形采样的参考聚合以及基于 Transformer 的细节恢复解码。 实验数据集主要为 DL3DV-140（训练/测试），以及零样本评估使用 ScanNet++ 与 Mip-NeRF 360。 与 AnySplat、DA3、QuerySplat、LGTM 等渲染基线以及 DIFIX、DualDiff、GeoQuery 等细节恢复基线对比，GeoSharp 在 PSNR/SSIM 上提升 0.2–0.3 dB，LPIPS 降低 0.05，渲染速度约 100 FPS，细节恢复耗时 350 ms，整体质量与效率均显著优于对手。 局限性包括对低分辨率几何重建的依赖，几何误差可能导致对应不准；对极端遮挡或光照变化的鲁棒性有限；训练阶段需预训练几何与语义网络，迁移成本较高。

---

## 238. Data Diversity Matters: How Varied Data Mixtures Lead to Robust Pretrained Language Models for Luxembourgish

**arXiv ID:** 2612.04461 | [PDF](https://arxiv.org/pdf/2612.04461v1)

**作者:** Anne-Marie Lutgen `[一作]` (University of Luxembourg), Barbara Plank `[通讯]` (LMU Munich)

**关键词:** `Computation and Language` `Representation Learning` `Data-Centric Learning` `Transformer` `Large Language Model` `Text`

对卢森堡语这类低资源、高变体语言进行编码器预训练，并通过数据多样化（标准与非标准混合）以及分词器训练策略来提升跨变体的词向量对齐与模型鲁棒性。 ①提出标准-非标准变体对齐框架，并用词向量检索评价；②利用真实变体数据进行 destandardisation/normalisation 混合增强；③系统比较分词器训练数据对下游任务鲁棒性的影响；④发布最强的卢森堡语编码器。 采用 ModernBERT / BERT 结构的掩码语言模型；GPTNeoXTokenizerFast 作为 BPE 分词器；通过 ASO（Almost Stochastic Order）统计测试评估模型差异；使用词向量检索进行变体对齐分析；对数据进行下采样与混合处理。 约 287 M 词的卢森堡语文本（标准来源：Wikipedia、RTL 新闻、法语等；非标准来源：用户评论、聊天记录）；Spellchecker.lu 词表；ltzGLUE 基准任务（NER、分类、情感等）；意图识别、实体标注等。 与现有的 LuxemBERT、mmBERT 进行对比；在标准与去标准化测试集上使用 ASO 评估性能；在标准数据上获得与竞争模型相当或略优的分数，在去标准化数据上表现显著更好；最佳模型在两种测试条件下均取得 54/110 或 55/88 的 ASO 胜利，说明其在鲁棒性与性能上的优势。 ①缺乏完整官方标准，变体空间未完全覆盖；②仅关注拼写变体，未覆盖语义/语法变体；③仅训练编码器，未评估解码器性能；④数据量有限，训练 epoch 仅 10；⑤仅研究卢森堡语，结果对其他非标准语言推广存在限制。

---

## 239. Semantic irreversibility: how language models learn the arrow of time from syntax to reasoning

**arXiv ID:** 2612.05007 | [PDF](https://arxiv.org/pdf/2612.05007v1)

**作者:** Junang Li `[一作]` (Princeton University), Weishun Zhong `[通讯]` (Institute for Advanced Study)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本工作定义了语义不可逆性（semantic irreversibility），通过递归语义分块构造语义树，在不同尺度上对文本进行逆序处理，并使用语言模型对原文与逆序文的对数似然差异进行量化，进而跟踪预训练和后训练阶段模型对文本顺序敏感性的演化过程。 创新点主要包括：①将不可逆性分解为多尺度谱，利用语义树前沿逆序映射实现连续尺度的逆序评估；②揭示预训练中细尺度先学习、粗尺度后学习的动力学，呈现可逆性随分块大小的幂律衰减；③证明后训练中句子层次不可逆性与推理准确性正相关，而下一步预测损失则不具备同样指示性，为模型评估提供了新的有效指标。 使用技术包括：递归语义分块（semantic chunking）、语义树构建与前沿逆序映射、对语言模型对数似然计算、对不可逆性谱进行统计分析（平均、标准误）、最小二乘拟合指数律、对比预训练与后训练的训练步骤与性能指标。 数据集涵盖十一类文本（词典、维基百科、arXiv 论文、定理证明、叙事、技术、项目等）共1146篇，约100篇/语料库；推理基准文本来自 MuSR、LogiQA、LSAT；训练阶段使用公开的 Pythia-1.4B 与 OLMo-3-32B 的完整训练轨迹。 通过在各检查点计算原文与逆序文的对数似然差异得到不可逆性谱，并与训练步骤、模型参数量等进行对齐。结果显示：①不可逆性随分块大小呈幂律下降；②预训练阶段细尺度不可逆性先升高，粗尺度后延迟；③后训练阶段，句子层次不可逆性与推理准确性正相关，最大提升发生在 SFT 阶段；相对而言，下一步预测损失在后训练阶段普遍上升，无法反映推理性能。 局限性包括：①仅研究公开的中间检查点模型，无法覆盖最新大型模型；②后训练信号仅对基于论证的文本有效，对其他任务（如逻辑谜题、代码）可能不适用；③实验集中在自然语言，对正式语言（代码、数学式）等的适用性需进一步探索。

---

## 240. Online Fair Division with Maximin Share Information

**arXiv ID:** 2612.05266 | [PDF](https://arxiv.org/pdf/2612.05266v1)

**作者:** Tianqi Chen `[一作]` (Zhejiang University), Huminhao Zhu `[通讯]` (Ohio State University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文研究了在线分配不可分商品（或工作）时，利用提前获得的最大可分配值（MMS）信息，探讨在不同信息完整性、保护人数以及信息误差下可实现的公平性保证。 主要创新点包括：
1) 在完全已知MMS的情形下，给出最优的确定性算法，其MMS近似比为(1+o(1))/log n，并证明此上界是最优的；
2) 提出了保护p个代理人时的近似比Θ(1/(1+log(n/(n−p+1))))，并指出当p≤⌈n/2⌉时可获得完整MMS；
3) 对不准确的MMS预测进行了细致分类（上界估计、下界估计、区间估计），并给出在不同模型下最优的误差依赖（1/Q、1/√Q）；
4) 证明缺失任意一份MMS信息即可在商品情形下摧毁任何正的MMS近似保证，而在工作情形下，已知k份MMS可将近似比提升至n/k（当2k≤n+1）。 技术上主要采用：
- 加权优先分配（Weighted‑Priority）算法，利用对数权重和阈值来平衡大件与小件的分配；
- 组合数理与和谐数（Harmonic number）分析，得出上界与下界；
- 对抗性构造（adversarial construction）与可归纳证明，证明信息不充分时无法保证正近似；
- 区间信息下的两阈值分配算法（Two‑Threshold），通过对误差宽度Q的平方根缩放实现更优的误差衰减。 本文不使用真实数据集，而是通过自定义的对抗性输入和理论构造（如多轮权重调度、递归树构造）来证明极限性和算法性能。 与现有工作（如Zhou等、Berlin等）相比，本文提供了更细粒度的保护人数与近似比的权衡，并证明了所有给定情况的上界与下界在常数因子内匹配，理论上达到最优。实验性比较未涉及，但通过构造示例展示了算法在最坏情况的表现。 局限性包括：
- 仅考虑确定性算法；随机化策略未被深入探讨；
- 只适用于可加性效用；
- 对区间信息的最优n与Q耦合依赖仍未完全解出；
- 未在实际数据上验证算法的可行性与效率。

---

## 241. Dynamic Mechanomyography Analysis for Muscle-State-Aware Closed-Loop Functional Electrical Stimulation

**arXiv ID:** 2612.04904 | [PDF](https://arxiv.org/pdf/2612.04904v1)

**作者:** Xiao Jin `[一作]` (Imperial College London), Zhenhua Yu `[通讯]` (University of Aberdeen)

**关键词:** `Human-Computer Interaction` `Recurrent Neural Network` `Time Series` `Biomedical Data`

提出并实现了一种集成的 MMG–FES 框架，在功能性电刺激（FES）期间实时记录肌肉机械振动（MMG），并基于 MMG 特征动态评估肌肉状态，随后用 LSTM 进行闭环刺激调整。 创新点在于：①将 MEMS 麦克风与 FES 电路集成于同一可穿戴模块，实现同时刺激与机械监测；②设计了三维 MMG 描述（RMS、MPF、SE）并推导趋势、失稳和复合状态指标，用于表征肌肉随时间演变的动态；③构建了基于 MMG 状态的三分类 LSTM 控制器，实现“保持”“升级”“停止”闭环决策。 使用的技术包括：可穿戴 MEMS 麦克风感测、低通/放大电路、数字信号处理、滑动窗口特征提取、PCA 加权趋势/失稳计算、基于时间序列的 LSTM 分类、随机 70:30 训练–测试拆分。 数据集来自 5 名健康男性志愿者的实验记录，覆盖 9 组肌肉，包含 5 轮 FES 训练与恢复、随访负重屈臂评估，时间序列长度约 1.5 s 的滑动窗口，共计数千个特征样本。 通过将 MMG‑指导闭环组与固定时长组在累计刺激时间、任务 MMG RMS、RMS 变异度以及动作峰值角速度等指标进行比较，结果显示 MMG‑指导组累计刺激时间减少 28.5%，且最终评估中 MMG RMS 上升、变异度下降，说明闭环调节在一定程度上提升了刺激效率和任务表现。 主要限制包括：样本量极小（仅 5 例）、刺激顺序固定导致无法独立评估疲劳效应、缺乏力量/扭矩等客观生理测量、操作标签仅基于阈值规则而非独立疲劳判定，以及未进行跨受试者的泛化验证。

---

## 242. Counterexample-Aware Influence Routing for Budgeted LLM Reasoning

**arXiv ID:** 2612.05356 | [PDF](https://arxiv.org/pdf/2612.05356v1)

**作者:** Yi Zhang `[一作]` (Beijing Institute of Technology), Jie Wang `[通讯]` (Beijing Institute of Technology)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Graph` `Benchmark`

本工作提出了一种无训练的测试时推理算法——Counterexample-Aware Influence Routing（CIR），通过将推理过程编译为有向无环图，估计每条主张的错误概率与下游影响，并使用针对性反例探针进行验证与局部回滚，从而在有限的计算预算内分配验证与修复资源。 创新点包括：① 将错误风险与影响度结合，构造子模分配目标并给出近似保证；② 采用专门的反例探针和贝叶斯更新机制，避免模型自我肯定；③ 通过局部回滚只重写受影响子图，实现高效修复；④ 将上述方法置于无训练的LLM推理框架中。 主要技术包括：生成式图编译、轻量级风险评估器、针对性反例探针与判别器、基于影响的分数Δ_i、贝叶斯后验更新、局部回滚与子图重写，以及子模分析与近似保证。 实验使用四个推理基准（MATH-500、GSM8K、BIG-Bench Hard 的逻辑子集、HotpotQA），并在 20,000 条人工生成的潜在错误图上验证机制。 与 Greedy CoT、Self-Consistency@8、Self-Refine、Tree of Thoughts、Graph of Verification 等基线对比，CIR 在宏平均准确率上达到 76.4%，比 Graph of Verification 高 0.5% 并比 Greedy CoT 提升约 4%，同时生成的 tokens 比 Graph of Verification 少 14%，且在 2× 预算下即可逼近 8× Self-Consistency 的性能。 主要局限包括：编译图的边召回率（68.7%）限制了可修复错误的范围；反例探针在非可执行推理场景下的可靠性有限；局部回滚仅覆盖已编译子图，缺失依赖会导致错误无法定位；探针与判别器的误报仍可能影响性能。

---

## 243. Computing Optimal Persistent Volumes: Algorithms via Search and NP-hardness in General

**arXiv ID:** 2612.04694 | [PDF](https://arxiv.org/pdf/2612.04694v1)

**作者:** Tao Hou `[一作]` (University of Oregon), Yiyang Zhang `[通讯]` (University of Oregon)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency` `Graph`

本文研究了持久性图中最优持久体（即持久性有界链）的计算问题，证明了在维数≥2时该问题为NP‑难，并针对p‑流形给出近线性时间算法，同时提出了一个以解的大小和最大共面度为参数的FPT算法。 创新点在于首次给出最优持久体的NP‑难性证明，并将持久性有界链与持久体等价，进而提供针对流形和参数化情况的高效算法；同时提出了新的多项式时间近似策略（shortest‑path/搜索）。 主要技术包括：持久性配对的细致定义、对“最近码字”问题的多项式归约、基于图搜索和最短路的近似算法、以及深度受限搜索实现的FPT框架。 本文为理论分析，未使用具体数据集；所有实验均在合成的符号化构造上验证算法复杂度与正确性。 与传统的整数规划/松弛方法相比，所给的流形算法在时间复杂度上达到近线性，FPT算法在解大小小或共面度低时可在可接受时间内完成；但在一般复杂输入下仍未突破NP‑难性。 局限性主要包括：NP‑难性限制了在高维一般输入上的多项式求解；仅针对流形或参数化条件给出高效算法；缺乏对真实数据集的实验验证。

---

## 244. A Knowledge-Base-Grounded Framework for Task-Agnostic Semantic Communication via In-Context LLM Decoding

**arXiv ID:** 2612.04878 | [PDF](https://arxiv.org/pdf/2612.04878v1)

**作者:** Shumin Yao `[一作]` (Pengcheng Laboratory), Xiaodong Xu `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Image`

构建了一个基于冻结LLM的任务无关语义通信框架，将感知消息与信道状态信息映射到LLM词表； 创新点在于知识库驱动的token化过程，可将非文本数据直接转换为LLM可读token，并通过统一prompt让LLM同时推理源内容、信道条件与任务指令； 使用了CLIP+VQ‑VAE训练的知识库、LLaMA‑2‑7B、无监督tokenization以及基于in‑context学习的推理； 主要使用ImageNet‑1K训练源知识库，10个3GPP TR 38.901无线信道场景和自建CSI数据集； 通过与codec‑only、noCSI‑LLM等基线对比，在图像恢复、分类、VQA任务中在不同SNR下提升LPIPS/PSNR/分类准确率，尤其在低信噪比时显著提升； 局限包括对LLM偏见、计算与能耗开销、缺乏多用户/多模态验证、极端信道下hallucination风险以及缺乏统一语义效率度量。

---

## 245. BuildScale: Sense, Infer, Propagate - A Multimodal Framework for Large-Scale Building Attribute Mapping

**arXiv ID:** 2612.04698 | [PDF](https://arxiv.org/pdf/2612.04698v1)

**作者:** Haoyan Wang `[一作]` (University of Central Florida), Xishun Liao `[通讯]` (University of Central Florida)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Point Cloud` `Multimodality`

构建了 BuildScale 框架，利用稀疏的 Vision‑Language 模型推断并通过可靠性筛选，结合多源数据完成大规模建筑属性映射。 提出稀疏‑到‑密集的可靠性感知流程，将街景 VLM 预测作为伪标签并通过分层地理传播实现低成本高精度属性预测。 采用预训练 Qwen3.6‑27B VLM、轻量级 LightGBM 地理传播、逻辑回归可靠性判别，以及多源图像匹配与对齐技术。 使用 Orange County 佛罗里达州的 364,437 条 OSM 建筑、78k Mapillary 街景、2023 NAIP 航空影像和 3DEP LiDAR 高程数据。 在留一地区交叉验证中与 OSM‑仅、全 VLM 推断、无筛选伪标签传播等 baseline 比较，BuildScale 获得 macro‑F1 0.536，显著优于 0.464（无筛选）和 0.428（全 VLM）。 仅在单一县域验证，跨城迁移性能未知；对稀有类别支持不足，需进一步评估不同城市与属性税onomy 的适用性。

---

## 246. EMLUT: A Programmable Nonlinear Function Accelerator for Edge AI

**arXiv ID:** 2612.04439 | [PDF](https://arxiv.org/pdf/2612.04439v1)

**作者:** Inho Nam `[一作]` (Chung-Ang University), Woojoo Lee `[通讯]` (Chung-Ang University)

**通讯引用:** 1065 | [OpenAlex ID](https://openalex.org/A5023457389)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Text`

设计了一种可编程的非线性加速器EMLUT，用于在资源受限的边缘设备上高效执行激活、归一化和Softmax等非线性运算。 创新点在于将EML表达式与基于LNS的微操作统一化，使用共享的LOG–EXP近似表和静态调度，实现了高灵活性与高效率的共享硬件加速。 采用EML式降低、基2 LNS算术、共享LOG–EXP PWL近似、硬件感知静态调度以及FPGA集成的Rocket RISC‑V平台。 实验使用了Qwen2.5-3B、GPT‑2推理所得的非线性层以及WikiText‑2文本数据集。 相较于RISC‑V软件和现有专用/可编程加速器，EMLUT在六个核函数上实现27–95×加速，端到端DeiT‑Tiny推理提升6.8–8.5×，能耗降低90–93%，并保持≤0.68%困惑度误差。 局限性包括需要在编译时生成静态计划、对非常大/复杂的非线性函数支持有限，以及对极低功耗极低频率场景的进一步优化空间。

---

## 247. In4Graph: Incremental Global-Temporal 4D Scene Graph Generation for Dynamic Human Environments

**arXiv ID:** 2612.04994 | [PDF](https://arxiv.org/pdf/2612.04994v1)

**作者:** Jaewon Bae `[一作]` (Gwangju Institute of Science and Technology), Ue-Hwan Kim `[通讯]` (Gwangju Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Representation Learning` `Graph Neural Network` `Supervised Fine-Tuning` `Video` `Time Series` `Graph` `Benchmark`

设计并实现了一种双分支的增量全局–时序 4D 场景图生成框架 In4Graph，并提出了同步的 Virtual4DSG 基准数据集。 创新点在于：① 构建持久化的缓存邻域实现全局与时序图的并行推理；② 采用分阶段的双向特征交换（全局→时序、时序→全局）实现信息共享；③ 引入可视化骨骼流的因果编码器为时序分支提供运动上下文；④ 通过软 IoU 损失约束时序支撑，提升事件边界预测。 使用 MonoSSG 及 SceneGraphFusion 的 FAN 主干做 3D 语义提取，双分支采用邻域注意力图神经网络、TemporalMP（因果时间卷积）以及骨骼嵌入编码；通过双向特征注入、最大/平均聚合实现全局与时序互补。 基于 VirtualHome 的 527 条 RGB‑D 序列（共 135K 帧），包含 188 种物体类别、8 种全局关系、9 种时序关系以及同步的最终状态和事件区间标注。 在 Virtual4DSG 上与 SGFN、MonoSSG、PSG4DFormer、MACL 等现有方法比较，In4Graph 在全局任务的扫描级 R@100 提升约 8–10%，在时序任务的扫描级 R@10 提升约 10–12%；同时在有限观测子集上保持更强的鲁棒性。 局限性包括：仅使用最终状态的全局监督，训练过程未实现前缀对齐；依赖模拟器提供的物体对应、运动标签、可见骨骼和人类身份；在真实 RGB‑D 数据和更长序列上的泛化尚未验证。

---

## 248. Repair2Skill: A Vision-Language-Action Framework for Robotic Furniture Repair

**arXiv ID:** 2612.04796 | [PDF](https://arxiv.org/pdf/2612.04796v1)

**作者:** Mukesh Mani Tripathi `[一作]` (Towson University), Qingqing Li `[通讯]` (Towson University)

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Convolutional Neural Network` `Transformer` `Large Language Model` `Prompt Engineering` `Vision-Language-Action Model` `Image` `Graph`

开发了 Repair2Skill 框架，实现机器人家具维修的感知、规划与仿真验证。 创新点：① 定义维修专用的逆向依赖图与拆装约束；② 通过约束大型语言模型生成可解析的 JSON 维修计划；③ 采用程序化合成损伤数据训练轻量级检测器，填补真实数据不足。 使用技术包括 SSDLite‑MobileNetV3 轻量级损伤检测、固定动作词汇的 LLM 规划、PyBullet 物理仿真验证，以及结构化的依赖图与上下文提示。 数据集：10k 张基于程序化合成的损伤图（包含座椅、靠背、腿等八个结构部件和五种损伤类型），并在真实家具图像上进行评估。 对比方法：随机动作序列、正向装配逆序、模板规划、无约束 LLM。Repair2Skill 在 500 个测试案例中实现 100% 合法计划、92% 真实可执行率，检测在真实图像上达 76.8% mAP。 局限性：仅在仿真环境验证；只针对椅子；单视角检测无法覆盖隐藏损伤；域差距导致 mAP 下降；缺乏真实物理接触与力学建模。

---

## 249. Visual-Intuition Machine Learning Pedagogy and Digital Architectural Agency: A Multi-Cohort Study with Longitudinal Institutional Records

**arXiv ID:** 2612.04653 | [PDF](https://arxiv.org/pdf/2612.04653v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 250. The Agent Amendments: Repairing exams for trustworthy evaluation

**arXiv ID:** 2612.04609 | [PDF](https://arxiv.org/pdf/2612.04609v1)

**作者:** Matthew Hull `[一作]` (Georgia Institute of Technology), Duen Horng Chau `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

对 Agents' Last Exam (ALE) 基准的任务规范、环境、代理和评分四个组件进行系统审计，定位并修复隐藏缺陷，随后在多模型上重新跑测，显著提升了模型得分。 提出了跨组件流水线的缺陷发现与修复框架，首次展示基准基础设施错误会导致模型成绩被高估，并证明修复能缩小前沿模型与开源模型的能力差距。 采用轨迹信号检测、静态代码审计、上下文压缩修复、网络访问强制与后台进程冻结等技术，并使用 ALE-Claw harness、vLLM、Docker 容器与自定义修补脚本。 使用 ALE v1.1 公开的 Linux 任务集（71 任务）以及其完整的任务规范、环境脚本和评分代码作为实验数据集。 对比未修复与修复两种配置，在 7 个模型（含 2 个前沿模型和 5 个开源模型）上多次种子跑测，平均得分提升约 5.3 分，Qwen3.8 通过单项修复提升 8.4 分，达到 67.4% 与前沿 67.8% 相近。 实验仅覆盖 7 模型且缺陷识别受 Qwen3.8 失败案例驱动，Linux 子集任务限制了通用性；部分评分器修复未实施；修复效果依赖于对任务规范和阈值的主观判断。

---

## 251. What the Geometry of Good Models Tells Us

**arXiv ID:** 2612.04475 | [PDF](https://arxiv.org/pdf/2612.04475v1)

**作者:** Alexis Fox `[一作]` (Duke University), Cynthia Rudin `[通讯]` (Duke University)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Tabular`

本文从几何视角研究标签噪声如何改变连续假设空间中的Rashomon集合，提出“Rashomon可降解成本”衡量在给定误差容忍度内实现特征约束、单调性或预测一致性的可行性，并用该成本分析噪声对模型简洁性和预测多样性的影响。 创新点：① 将Rashomon集合近似为Hessian椭圆，并在此基础上定义闭式可降解成本；② 通过噪声导致椭圆中心移向原点或尺寸扩张的几何机制解释噪声为何能使更稀疏或单调模型进入Rashomon集合；③ 证明约束化后Rashomon集合的预测一致性不会下降，甚至提升；④ 在多种噪声与模型（线性回归、逻辑回归、固定基底GAM）上进行统一理论与实验验证。 技术手段包括：岭回归与二阶泰勒展开得到Hessian椭圆；闭式计算可降解成本与预测区间；分析噪声下椭圆几何演化（中心移动、形状改变、体积变化）；对比约束化前后预测多样性；实验采用5折交叉验证、噪声注入与特征/块删除等。 使用了11个表格数据集（包括刑事司法、贷款、医疗等高风险领域），其中9个用于分类实验（添加均匀标签噪声），2个用于回归实验（加入高斯噪声）。 比较方法：在不同噪声水平下计算可降解约束的可实现比例、争议样本比例、预测模式个数与多样性。结果显示：噪声越大，可降解约束（特征/块删除、单调性）越多；约束化后争议样本、模式多样性显著下降；椭圆体积在多数数据集随噪声先增后减，整体趋于稳定。性能上未对模型精度做直接提升评估，主要关注解释性与一致性提升。 局限性：① 仅针对可微、强凸（岭正则化）损失；② 对逻辑回归使用二阶近似，未给出严格误差界；③ 仅考察固定基底GAM和线性/逻辑模型，其他模型和噪声形式可能表现不同；④ 仅基于训练误差的Rashomon集合，未检验在未见样本上的泛化一致性。

---

## 252. Native Evasion Is Not Removal: Recovery-Aware Evaluation and Pathway-Restricted Regeneration for Latent Watermarks

**arXiv ID:** 2612.05397 | [PDF](https://arxiv.org/pdf/2612.05397v1)

**作者:** Hon Ming Yam `[一作]` (City University of Hong Kong), Chun Pong Lau `[通讯]` (City University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Adversarial Attack` `Diffusion model` `Contrastive Learning` `Image`

本文研究扩散模型中潜在噪声水印的去除攻击与验证，发现仅靠“本地”检测不足以评估去除效果，并在此基础上提出一种基于信息预算限制路径并使用 DINOv2 特征的路径受限再生（PRR）方法。 创新点包括：
1) 设计了包含多种逆变换（重采样、签名翻转、JPEG压缩、图像对齐）在内的恢复测试集，证明原生检测低估了攻击的存活率；
2) 引入信息预算原则，对再生过程中的潜在路径（latent、条件、空间、颜色）进行信息量约束；
3) 通过将 latent 路径完全闭塞、仅保留语义特征路径，实现既保留主体又避免被恢复测试检测的 PRR。 使用的技术包括：
- Diffusion 模型的反向推理（DDIM/UniPC）
- 传统的恢复测试：签名翻转、JPEG 90、不同步长反向、对齐
- 语义特征提取：DINOv2 的中间层 token
- 信息几何学与数据处理界限
- 自动化审核系统（LPIPS、CLIP、两轮人工评估） 数据集与实验设置：
- 128 组 prompt cluster（COCO + DiffusionDB）
- 512 源图（每组 4 种水印配置）
- RingID 额外 128 源
- 目标模型：SDXL（512×512，50 步 DDIM）
- 评估集与校准集分别独立，使用 128 cluster 的最大阈值进行校准。 比较方法：对 9 种攻击（SI、Imprint、NFPA、MarkNull、Pure IG、CtrlRegen、Caption-only、Zhao t=60/200/500）分别在两种恢复域（仅攻击图像 vs. 对齐）下计算：
- 本地检测成功率
- 非恢复率
- 主体保留率
- 联合成功率（主体保留且非恢复）
结果显示：PRR 在两种恢复域下联合成功率均超过 98%，在所有攻击中保持最高；相比之下，NFPA、Imprint、SI 等攻击的联合成功率低于 90% 或更低。 限制与未来工作：
- 仅在单一目标模型（SDXL）和三种噪声水印（Gaussian Shading、Tree‑Ring、RingID）下验证，未覆盖其他模型或更强逆变换；
- 自动审核标签仅评估语义保留，未评估视觉细节或可视差异；
- PRR 可能被滥用于规避水印验证，需进一步完善安全防护；
- 未来工作需在更广泛模型、不同分辨率和更复杂攻击下验证 PRR 的稳健性，并探讨对抗 PRR 的新检测方法。

---

## 253. Hardware and Software Implementation of Image Security Algorithms With AI-ML Integration : A Comprehensive Survey

**arXiv ID:** 2612.05126 | [PDF](https://arxiv.org/pdf/2612.05126v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Hardware Architecture`

---

## 254. Learning a Unified Policy for Flexible Job-Shop Scheduling With Composable Timing Rules

**arXiv ID:** 2612.05285 | [PDF](https://arxiv.org/pdf/2612.05285v1)

**作者:** Ziheng Zhang `[一作]` (Singapore Institute of Technology), Hao Zhang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning` `Graph Neural Network` `Tabular` `Graph` `Time Series` `Benchmark`

提出PACT框架，统一处理包含最小时间滞后、附加顺序相关换机时间、机台不可用窗口和作业释放日期四类时序约束的灵活车间排程，并训练单一深度强化学习策略覆盖所有16种约束组合； 创新点在于：①通过约束描述符实现可组合的状态转换、动作掩码和作业链估计器；②证明该估计器为所有组合的下界且在终止时精确，保证奖励与目标一致；③单一策略即可匹配各组合专家的性能，实现模型复用；④设计配置检查与验证流程，支持工业部署； 采用PPO深度强化学习与双注意力网络；使用可证明的作业链最优性下界估计器；构建约束描述符与环境统一；对比方法包括专家策略（每组合单独训练）、单规则控制、优先调度规则、HGNN调度器、CP‑SAT与遗传+禁忌搜索； 数据集：①模拟PPVC工厂基准（80模块批量，随机生成释放日期、窗口、换机时间、滞后等参数）；②公开FJSP实例集（SD2、Brandimarte、Hurink等），并基于相同模板生成对应的约束参数； 比较方式：对每个约束组合，使用等价/非劣势统计区间与专家策略比较；与单规则控制、最佳调度规则、HGNN、CP‑SAT及遗传算法比较；结果显示单策略在大多数组合下与专家等价甚至略优，在大型批量时比专家短若干个百分点，对公开测试集同样表现优异； 局限性：验证仅在合成工厂基准与公开实例上完成；缺乏真实工厂数据、交付目标、已在制品重规划的考量；仅覆盖四种约束类型，新增约束需额外实现与训练；训练时对不同组合的暴露不均导致在无约束（N）和机台窗口（W）组合下性能略逊。

---

## 255. Keep, Measure, Erase: What a Quantum Loop Does with Its History

**arXiv ID:** 2612.04774 | [PDF](https://arxiv.org/pdf/2612.04774v1)

**作者:** Sanad Kadu `[一作]` (Indiana University), Amr Sabry `[通讯]` (Indiana University)

**关键词:** `Programming Languages`

本文研究了量子循环的三种实现方式（保持计数、测量计数、隐式计数），提出了一种基于 ISO 语言的编译与验证框架，并给出光学实现示例，阐明了三种实现的相互关系与条件。 创新点在于：①把量子循环的历史信息（计数）视为量子信息并进行系统分类；②在 ISO 语言中引入 allocation 与 hiding 两个构造，实现计数器的创建与丢弃；③给出保持、测量、隐式计数三种循环在所有通道上下文中的等价判定；④将量子循环的直接和弦迹（direct‑sum trace）与光学环路、Mach‑Zehnder 干涉器等物理实现相对应，展示了物理可实现性。 技术主要包括：量子语言 ISO（基于 Π 族的可逆模式匹配）；直接和弦迹、矩阵组合子；allocation/hiding 作用的等价性证明；光学网络的线性时延与耦合器模型；对循环返回的数学分析（退出映射、迭代矩阵）和最优性证明；以及用数值与符号计算验证循环等价性。 由于本研究以理论和模拟为主，没有采用传统机器学习数据集；实验使用的是小型可逆单元（如 guardRound、flipRound）和由符号实数（有理数、复数）构成的语法表格；光学实现示例使用单色稳态光束和固定频率的延迟线。 比较方法：通过对循环返回的退出映射序列 x_k 进行数值/符号求解，检验满足“所有 x_k 为同一算子的标量倍”这一条件；对等价的三种实现输出进行数学证明和数值验证（例如在 ISO 解释器中跑例子，使用浮点解释器和符号检查器对实数表格进行精确验证）。性能方面，编译消除返回值的算法复杂度为 O(m(n+m)^2)；在实际例子（如 guardRound、flipRound）中编译时间和内存消耗均在可接受范围内。 局限性：
- 只考虑有限可逆体，无法直接扩展到一般非可逆量子程序；
- 需要精确算子表示（有理数、复数），对浮点误差敏感；
- 物理实现要求光学网络的延迟和耦合精确匹配，实验可实现性有限；
- 条件等价判定要求检查所有退出映射的比例，复杂度随返回次数增长；
- 对循环计数的模 K 取值需满足某些代数条件，否则三种实现不等价。

---

## 256. Zero-Tracker: Enabling Zero-Shot Cross-Embodiment Whole-Body Tracking via Dual-Space Jacobian Transformers

**arXiv ID:** 2612.05294 | [PDF](https://arxiv.org/pdf/2612.05294v1)

**作者:** Yifei Huang `[一作]` (Southeast University), Zhiheng Ma `[通讯]` (Shenzhen University of Advanced Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Time Series`

提出一种跨体型全身追踪框架，利用类似影子木偶的动作–力矩双空间阻抗耦合，并将差分运动学嵌入共享 Transformer 以实现零样本跨机器人迁移。 创新点在于：① 通过 Jacobian 的推前/拉回（pushforward–pullback）实现任务空间与关节空间的双向运输；② 采用 Kinematic‑Gramian 关注机制对姿态相关的杠杆效应进行预条件化；③ 引入预条件化投影与单帧切向速度提升，避免传统伪逆导致的奇异；④ 通过闭环力矩阻抗控制实现低嘈杂、冲击自适应的执行层；整体无需针对每个机器人进行适配器、槽位或 PD 调整。 使用技术包括：共享 Transformer、差分运动学（正向运动学、雅可比、Gramian）、Froude 标度、预条件化投影、虚拟工作双空间阻抗、单帧速度提升、力矩阻抗调节。 数据集：500 条 SEED/AMASS 运动捕捉片段用于训练，200 条 SEED‑200 片段和 60 条 LAFAN‑60 片段用于评估；机器人集：33 台模拟商业人形机体，涵盖 16 个品牌、17–91 kg、18–34 DoF。 与 URMA、MorphMimic、Amorpheus、Body Transformer 等基线在相同训练预算下进行比较；在 33 台机器人上，零样本 SEED‑200 成功率 76.2%（比 URMA 提升 26.2%），LAFAN‑60 成功率 30.4%（比 URMA 提升 19.7%），MPJPE 降至 73 mm（比基线减半），且在冲击恢复、无声执行方面显著优于传统方案。 局限性：对质量 >78 kg、扭矩不足或关节极限异常的重型机器人仍需温启动或手动调节；实验仅在 MuJoCo 物理模拟中验证，未覆盖硬件反作用、齿轮间隙、惯性识别及实时视觉规划等实际部署挑战；对 URDF/传感器误差较为敏感，需进一步提升鲁棒性。

---

## 257. StriPE: A Phase-Aware Two-Stage Training Framework for Effective and Efficient Robotic Manipulation

**arXiv ID:** 2612.05221 | [PDF](https://arxiv.org/pdf/2612.05221v1)

**作者:** Mingtong Dai `[一作]` (Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences), Xinyu Wu `[通讯]` (Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Reinforcement Learning` `Multimodality` `Benchmark`

本文提出了一种两阶段训练框架——Stride Resampling 与 Phase‑Guided Exploration，旨在让视觉‑语言‑动作模型在机器人操作中既能提高成功率，又能显著降低控制步骤和模型调用次数。 创新点在于：①在监督微调阶段引入基于轨迹阶段的随机跳步重采样，动态加速自由空间传输段并保留交互段的细粒度监督；②在强化学习阶段利用轻量化阶段头预测每一步的交互概率，按需求重新分配探索预算，从而在保持部署无额外推理开销的前提下实现更高效的探索。 主要技术包括：视觉‑语言‑动作（VLA）预训练模型、基于MSK的轨迹阶段划分、阶段‑aware stride resampling、轻量化阶段头（phase head）与交互概率预测、PPO强化学习与预算化探索分配。 实验使用了 RoboTwin 2.0（50个双手操作任务）和 RoboCasa‑GR1（24个桌面任务）的模拟基准，并在真实 Dobot X‑Trainer 上完成5个单臂任务。 与标准均匀SFT、SpeedAug、SkiP‑VLA 等基线以及 PolicyTrim 等 RL 后训练方法比较，结果显示 SFT 阶段的 Stride Resampling 在最高成功率的前提下将控制步骤和模型调用分别降低约40%和39%；RL 阶段的 Phase‑Guided Exploration 在六个挑战任务上提升成功率至92.6%（比 Baseline 提升17.7 点），并在控制步骤和调用次数上分别减少约42%和41%。 局限性主要体现在：依赖预训练 VLA 骨干的冻结与轻量化阶段头的训练，可能在更复杂或规模更大的真实场景下需要进一步自适应速度学习；此外，实验以固定动作块长度和环境随机化为前提，尚未验证在不同机器人硬件或多模态输入变化下的鲁棒性。

---

## 258. The Complexity of Connecting Polygons

**arXiv ID:** 2612.05360 | [PDF](https://arxiv.org/pdf/2612.05360v1)

**作者:** Tonan Kamata `[一作]` (Japan Advanced Institute of Science and Technology), Yushi Uno `[通讯]` (Osaka Metropolitan University)

**关键词:** `Computational Geometry`

本文研究了在多边形拼装中仅考虑连通性约束的 Connected Polygon Assembly 问题，证明其在存在实数理论与计数层次之间的中间复杂度，并给出了多项多项式时间等价与归约； 创新点在于将旋转导致的不可判定的无理坐标引入到多边形拼装问题的复杂度分析中，并通过引入 Planar-Length-List ETR、Restricted Turning Walk 等中间问题，构造了完整的多项式时间归约链，从而定位该问题的复杂度； 主要技术包括规范化多边形、构造规范装配、利用长度乘积行系统、从等式与不等式构造弱行系统、通过 Restricted Turning Walk 将代数约束转化为几何走向，并在一腔结构中实现多边形拼装的几何约束； 本工作属于理论计算机科学，没有使用实验数据集； 方法以理论归约为主，无实验性能评估，主要通过复杂度论证证明问题属于计数层次且不属于∃R，且在平移仅限情况下是强NP-完整； 限制在于仍未确定该问题是否属于更强的计数层次，且旋转版本在多边形边界上使用指数分母，导致在多边形网格上的完整性证明仍未完成。

---

## 259. Fusion-Conditioned Unimodal Learning Improves Multimodal Performance with Missing Modalities

**arXiv ID:** 2612.05004 | [PDF](https://arxiv.org/pdf/2612.05004v1)

**作者:** Haotian Zheng `[一作]` (Xiamen University), Peiran Yu `[通讯]` (University of Texas at Arlington)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Optimization` `Multimodality` `Audio` `Video` `Text`

研究如何在多模态学习中在缺失模态时保持强性能并同时提升单模态表现，提出 BiCOM 双层条件优化方法。 创新点在于将单模态学习与多模态融合耦合在双层优化框架中，通过融合头评估每个编码器的可改进空间并引导其学习，解决独立训练导致信息丢失的问题。 采用双层优化（bilevel），在下层估计固定融合头下的单模态最优损失，在上层以融合损失+平方惩罚更新编码器与融合头；使用共享融合头、占位符、平方惩罚。 采用五个多模态基准：CREMA‑D、Kinetics‑Sounds、MOSI、UR‑Funny、AV‑MNIST。 与九种基线（Joint、Multi‑Loss、MIMO、MLA、MMPareto、MLGM、OGM‑GE、Modality dropout）对比，BiCOM 在缺失模态和完整模态下均取得最高平均 macro‑F1，缺失模态下比最强基线高约1.5点，完整模态下平均 macro‑F1 最高且排名所有任务前两位。 限制在于对下层优化需要额外的计算开销，且对超参数（惩罚权重、内层迭代次数）的敏感性；在某些任务（Kinetics‑Sounds、MOSI）仍落后于特定基线。

---

## 260. Native Draft Architectures for Speculative Decoding in the Coding Era

**arXiv ID:** 2612.05048 | [PDF](https://arxiv.org/pdf/2612.05048v1)

**作者:** Haoyang Su `[一作]` (Fudan University), Weiran Huang `[通讯]` (Shanghai Innovation Institute)

**关键词:** `Machine Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Text`

研发了一种专门针对代码生成的草稿模型 Spancast，利用投机式解码实现更快且更长的代码输出。 创新点包括：①将 Transformer 替换为 Grouped State Channel（GSC）以保持状态单位范数并实现高效递归；②引入 Null-Key Attention 以在新 token 上跳过前缀注意力并防止注意力漏斗；③提出 Masked Parallel Tree Decoding，使验证树在常数深度内完成，避免线性递归。 使用技术包括：GSC、Null-Key Attention、并行树解码、无监督训练、基于字节对编码的草稿词表、以及 vLLM 等推理框架。 训练数据来自公开的代码与 QA 语料库（Stack, CommitPackFT, OpenCoder 等），评测基准覆盖 18 个测试集（HumanEval+, MBPP+, MultiPL-E, LiveCodeBench 等）。 与 17 种目标 LLM（3B–32B）以及多种基线（TLI、DFlash、EAGLE、检索式方法）在零射击下比较，Spancast 每步平均接受 6–12 个 token，ITL 低约 6–7 倍，自回归生成的 6–7 倍加速。 局限性包括：训练窗口 2048 token 以上会导致性能下降；在低重用的开放 QA 场景下不如目标耦合模型；仅在单流贪婪解码下评估，未探测采样、批量推理等情况。

---

## 261. Exploiting Symmetry in Low-Rank Decomposition for LoRA Fusion

**arXiv ID:** 2612.05001 | [PDF](https://arxiv.org/pdf/2612.05001v1)

**作者:** Zaiyi Zheng `[一作]` (University of Virginia), Jundong Li `[通讯]` (University of Virginia)

**关键词:** `Computation and Language` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文提出一种对LoRA适配器的对称性感知预融合对齐框架，通过在低秩分解空间中对参数进行旋转和梯度细化，以消除不同任务适配器间的子空间不对齐问题。 创新点在于把LoRA低秩分解的可重参数化视为几何对齐问题，首次提供闭式正交对齐（SVD‑Procrustes）与可逆变换的梯度细化两阶段对齐方案，并可无缝嵌入任何现有LoRA融合方法。 主要技术包括LoRA低秩分解、正交Procrustes对齐、梯度下降细化、SVD、正交约束正则化，以及对齐后与现有融合策略（Simple、Magnitude‑Prune、TIES、DARE、Fisher、LoRAHub、ALM、Git‑Rebasin）的组合。 实验使用Llama‑3.1‑8B和Flan‑T5‑Large两个Transformer模型，基准数据集包括GLUE、NLI（多子任务）以及BBH（跨任务推理）进行评估。 在GLUE、NLI和BBH三个任务上，本文对齐方法在大多数融合基线中平均提升0.5%–7%（GLUE中Magnitude‑Prune提升最高达+7.2%），GRA（联合）方案在多数基线中表现最佳；对齐后与未对齐的差距可观且稳定，且对齐阶段仅增加极少的运算开销。 局限性包括：对齐对极端跨域推理提升有限；对齐依赖于anchor选取，anchor不稳可能导致误差；方法仅适用于基于低秩分解的LoRA融合，无法直接处理其他PEFT方式；对齐后仍需保证各任务性能的均衡性，单个任务可能出现轻微下降。

---

## 262. Memory Matters: A Diagnostic Memory Benchmark for Online 3D Reconstruction

**arXiv ID:** 2612.04706 | [PDF](https://arxiv.org/pdf/2612.04706v1)

**作者:** Zhipeng Du `[一作]` (University Of Edinburgh), Hakan Bilen `[通讯]` (University Of Edinburgh)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Neural Radiance Field` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Mesh` `Benchmark`

设计并实现了一套面向在线3D重建的内存诊断基准，包含持久性、可塑性、鲁棒性和紧凑性四个维度的评估协议。 创新点在于：①将内存功能拆分为可量化的四个互补维度；②提供针对每个维度的严格因果测试流程；③通过“内部表现变化”而非绝对精度来对比不同内存机制，揭示了显式与隐式内存的权衡。 使用了多种现有的在线重建模型（隐式的演化状态、测试时压缩、显式的关键帧、KV缓存、3D空间内存等），结合Chamfer Distance等几何误差指标，构建了时间保持、场景变化、噪声攻击和采样密度等四类诊断实验。 实验数据集包括室内静态/动态场景（7‑Scenes、Bonn）和室外驾驶场景（Virtual KITTI 2）。 比较方法是对同一模型在不同诊断协议下的表现变化进行度量，结果显示：显式内存在持久性和鲁棒性上表现更好；压缩隐式内存对场景变化更敏感；内存容量提升能增强持久性但对可塑性帮助有限；冗余处理与长期保持是独立的能力。 局限性包括：①未对模型架构和训练过程统一重训练，无法完全归因到内存机制；②评估仅覆盖了 feed‑forward 在线重建，未涉及优化型管线；③仅使用三组数据集，缺少更大规模或跨域验证；④诊断协议侧重内部变化，仍可能忽略某些真实世界的动态与噪声场景。

---

## 263. GrassmannMP: Grassmann Manifold Learning for Multi-follower Stackelberg Games

**arXiv ID:** 2612.05186 | [PDF](https://arxiv.org/pdf/2612.05186v1)

**作者:** Qixiu Li `[一作]` (National University of Defense Technology), Yuehua Zhang `[通讯]` (University of Glasgow)

**关键词:** `Computer Science and Game Theory` `Reinforcement Learning` `Optimization`

提出GrassmannMP，一种在线Stackelberg学习算法，通过将堆叠的多追随者响应投影到Grassmann流形来压缩高维响应信息，并在投影特征上执行线性OFUL； 创新点在于：①将多追随者的响应矩阵的前k右奇异向量构成投影子空间，将跨追随者的协同结构映射到Grassmann流形；②使用单一线性OFUL在投影特征上实现优化；③证明了以全局投影特征线性展开维度d_ψ（≤n(n+1)/2）为界的高概率回报上界，凸显Grassmann子空间在多追随者场景中的有效性； 主要技术包括Grassmann和Stiefel流形的几何映射、SVD提取投影子空间、正则化最小二乘估计、线性UCB/OFUL框架、正则化协方差更新、离线响应oracle、以及基于正态化流的嵌入； 实验数据集为模拟的多玩家Newsvendor Pricing Game (NPG) 与一维Stackelberg游戏，采用离线最佳响应oracle进行响应查询； 通过与七个基线（NeuralUCB、Grinder、Zhao、Luo、Harris、Balcan、GISA等）在同一oracle环境下进行对比；GrassmannMP在NPG上累计回报AUC提升38%，在多玩家一维Stackelberg上AUC排名第一、累计回报排名第二；在不同追随者数量下保持最优或次优性能，K=15时回报AUC提升十倍； 局限性：①依赖精确离线最佳响应oracle、谱分离假设与线性可实现性；②对近似oracle输出、模型误差及仅bandit反馈场景未作理论保障；③连续行动空间需要严格控制优化误差；

---

## 264. Persuading Metrics: How User Evaluation Data Shapes Professional Designers' Willingness to Reject Dark Patterns

**arXiv ID:** 2612.04421 | [PDF](https://arxiv.org/pdf/2612.04421v1)

**作者:** Hauke Sandhaus `[一作]` (Cornell Tech), Helen Nissenbaum `[通讯]` (Cornell Tech)

**通讯引用:** 22462 | [OpenAlex ID](https://openalex.org/A5011149012)

**关键词:** `Human-Computer Interaction` `Text` `Tabular`

本文通过对UX专业人员进行随机三组实验（无评估数据、标准UEQ、UEQ+P），检验加入“indecent persuasion”四项道德维度后对暗黑模式界面发布决策的影响。 创新点在于将可视化的伦理风险（四项道德语义差异题）嵌入常用UEQ，显著提升设计师拒绝暗黑模式的比例并促使其在理由中出现伦理关注。 采用的技术包括三组随机实验、混合效应模型、LDA主题模型与关键词编码的文本分析，以及剂量反应模型。 使用的数据集为126名社交媒体用户对15个暗黑模式界面的UEQ+P评分，以及141名UX专业人员对同样界面的发布决策与书面理由。 通过条件间χ²/ANOVA、Tukey后验检验和混合效应模型比较，发现UEQ+P组的拒绝率从30%提升至56%，相较于UI（30%）和UEQ（44%）差异显著；决策置信度无显著差异。 局限性包括仅针对社交媒体暗黑模式、四项道德题目缺乏跨文化验证、实验情境为模拟未检验真实组织压力，以及难以分离道德题目内容与其警示展示的效应。

---

## 265. MLLM-Edit: Benchmarking Image Forgery Detection and Localization under MLLM-based Editing

**arXiv ID:** 2612.04811 | [PDF](https://arxiv.org/pdf/2612.04811v1)

**作者:** Zeqin Yu `[一作]` (Sun Yat-sen University), Xudong Jiang `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Segmentation` `Data Synthesis` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Benchmark`

构建了一个名为MLLM-Edit的大规模基准，包含240k张由18种多模态大语言模型（MLLM）生成的伪造图像，并为每张图像提供图像级与像素级的伪造标注，随后用该基准评估传统与Mask-guided IFDL方法在MLLM编辑场景下的性能。 创新点包括：① 采用人类化的提示模板，结合目标内容、编辑类型和一致性约束来驱动MLLM编辑；② 将多源（18种）MLLM编辑器与多来源图像相结合，生成多样化的插入/删除/替换伪造；③ 开发了半自动像素级标注流程（几何对齐、差异估计、多阈值细化与人工验证），有效处理MLLM重渲染和几何变形；④ 设计了四个评估协议（传统、Mask-guided、全合成、MLLM编辑），揭示现有IFDL方法在MLLM编辑下的显著性能衰减。 技术手段包括：使用18个开源/闭源的MLLM编辑器（如Qwen-IEPlus、FLUX.2、GPT-Image2等）进行图像编辑；几何对齐（SIFT+RANSAC）+像素差异估计+多阈值细化实现半自动标注；多任务训练与评估框架，分别在传统、Mask-guided、全合成和MLLM编辑数据上训练并测试IFDL模型；采用AUC、F1等标准指标进行比较。 使用的数据集包括：MLLM-Edit-v1（240k张伪造图像，含自然与文本图像，覆盖插入/删除/替换三种编辑类型，提供像素级掩码）；MLLM-Edit-v2（训练集子集，包含5K自然+5K文本图像，配合同样数量的真实图像）；传统编辑基准（CASIA, FSTS, CASIAv1等）；Mask-guided基准（AutoSplice, OSTF等）；全合成基准（GenImage, AIGCDetect等）。 在四个实验协议下，对12种主流IFDL方法进行评估。结果显示：传统训练的模型在MLLM-Edit的检测AUC仅在0.5–0.6之间，定位F1约为0.1；即使在MLLM-Edit训练的模型检测略有提升，但定位F1仍低于0.2；相比之下，在传统/Mask-guided场景下，AUC>0.8、F1>0.3。实验验证了MLLM编辑显著削弱了区域级取证线索，现有方法难以迁移。 局限性：① 缺乏专门针对MLLM编辑的定位算法，现有模型仍表现不佳；② 训练集主要来自有限数量的编辑器，未覆盖所有可能的MLLM编辑风格；③ 评估聚焦于AUC/F1，未深入分析误报原因和像素级细节；④ 半自动标注流程虽然有效但仍需人工干预，可能带来标注噪声。

---

## 266. An Integrated Framework for Robotic Assembly Sequence Discovery with Gripper-Aware Feasibility and Force-Guided Execution

**arXiv ID:** 2612.04597 | [PDF](https://arxiv.org/pdf/2612.04597v1)

**作者:** Anton Kim `[一作]` (King Abdullah University of Science and Technology), Shinkyu Park `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Graph Neural Network` `Point Cloud` `Graph`

提出了一个完整的机器人装配序列规划与执行框架，能够在已知零件模型和目标姿态的情况下自动生成可执行的装配路径并在物理机器人上完成装配； 创新点在于：①将图搜索、低成本稳态与分离检查与高保真仿真评估分层；②引入抓取与非抓取（推挤）多技能以恢复图连通性；③使用图神经网络对未考虑抓取几何的无约束图进行序列优先级预测，仅需低成本标签即可显著减少前置检查与高成本评估时间； 使用的技术包括：图搜索（最短路径/动态规划）、基于QP的稳态与分离检验、RRT/快速路径生成、GNN（3D CNN+GATv2+MLP）对无约束图进行评分、MPC+力控制闭环执行、相机多视角点云配准； 实验使用的自制数据集：7件单元立方体组成的soma cube、house、tower（12/13件），共24个实例； 与现有学习方法ASAP、S2A对比，单候选成功率最高（soma cube 100%，tower 98%），多候选提升到>90%；GNN优先级使预检查时间降低89%，并将高成本评估次数降至与单个候选相同； 局限性包括仅适用于单体积立方体、单臂操作、缺乏更多非抓取技能（如吸盘），以及对姿态误差和抓取失败的鲁棒性有限。

---

## 267. Explanations or Attacks? Beyond Adversarial Edits in Visual Counterfactual Explanations

**arXiv ID:** 2612.04682 | [PDF](https://arxiv.org/pdf/2612.04682v1)

**作者:** Jan Masłowski `[一作]` (Jagiellonian University), Marek Śmieja `[通讯]` (Jagiellonian University)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Adversarial Attack` `Auto Encoder` `Diffusion model` `Image` `Biomedical Data`

本文提出了一套评估协议，用于区分视觉反事实解释与对抗样本，并基于扩散自编码器的语义潜在空间设计了一种新的反事实生成方法。 创新点在于：1) 通过独立判别器与扩散净化两种诊断来检测反事实是否真正具有语义意义；2) 通过在潜在空间学习语义编辑，而非像素梯度优化，显著提升了解释的可识别性与鲁棒性。 使用技术包括扩散自编码器（DiffAE）、桥接MLP网络、潜在级代理、扩散净化、独立判别器以及LPIPS、CMMD等评估指标。 实验数据集涵盖人脸（CelebA‑HQ）、动物脸（AFHQ）和胸部X射线（NIH ChestX‑ray14）。 与DiME、MaskDiME、ACE、RCSB、LeapFactual等五种主流方法对比，本文方法在Oracle有效率、AUC鲁棒性、LPIPS及医学专家评估方面均居领先，尤其在医生盲测中被选为最佳版本的比例达83%。 局限性包括：1) 独立判别器可能共享解释器的捷径，诊断结果受限；2) 图像变换可能无法完全消除对抗扰动；3) 生成质量受自编码器表示和训练数据的限制；4) 医学实验仅在256×256分辨率和两名医生上进行，缺乏更大规模验证。

---

## 268. Isolation-Aware Migration from Legacy Relational Databases to Distributed SQL: Measuring and Containing Transaction Retry Risk in AI-Assisted Modernization

**arXiv ID:** 2612.04651 | [PDF](https://arxiv.org/pdf/2612.04651v1)

**作者:** Sharath Chandra Kampili `[一作]` `[通讯]`, Sharath Chandra Kampili

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Large Language Model` `Text` `Tabular` `Benchmark`

提出了八种架构模式与参考架构，用于在使用大型语言模型（LLM）进行分布式 SQL 迁移时，将事务并发控制的行为风险纳入评估并在切换前进行验证与修复。 创新点在于：①将事务并发风险视为迁移首要关注点；②设计基于风险扫描、限制重试和可测量的切换目标的完整流程；③在实测中量化不同隔离级别和引擎实现导致的重试/失败率，并证明可通过 bounded retry envelope 与热点剖析有效降低风险。 使用技术包括：LLM 辅助的模式翻译、静态风险扫描器、可重试事务包（bounded exponential backoff）、热点剖析、影子流量比较、SLI/SLO 切换决策、Python 驱动的基准 harness 以及 PostgreSQL/CockroachDB 的执行环境。 使用的数据集主要为自构造的：单行读-改写微基准、10行/100行共享行混合工作负载，以及21条事务的人工标注语料，用于评估扫描器准确率。 比较方法：在同一台机器上对三种并发控制配置（CockroachDB 默认可序列化、PostgreSQL 读已提交、PostgreSQL 可序列化）分别跑相同事务并记录 abort 率、吞吐量、p95 延迟。结果显示：在高并发下可序列化配置的 abort 率可达 80‑86%，而读已提交为 0%；通过 bounded retry envelope 可将 abort 转为 commit，但吞吐量下降约 5.5 倍，p95 延迟显著增加；在混合工作负载下，扫描器标记的事务包围能将可见失败率降低 99.3%，吞吐量下降仅在最高并发下显著。 局限性包括：①实验仅在单节点且 4 核笔记本上跑，未评估多节点网络/复制影响；②基准工作负载极端且合成，真实业务的冲突模式更复杂；③扫描器仅分析单条 SQL 列表，未处理过程控制流；④未实现或评估 LLM 翻译阶段的验证；⑤吞吐量与延迟的绝对数值受硬件限制，无法直接迁移到生产级集群。

---

## 269. PerturbationCity: Privacy-Preserving Synthetic Video

**arXiv ID:** 2612.05222 | [PDF](https://arxiv.org/pdf/2612.05222v1)

**作者:** Mebae Ushida `[一作]` (Fujitsu Limited), Hiroaki Kikuchi `[通讯]` (Meiji University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Generation` `Data Synthesis` `Video`

在视频中对人跟踪信息进行合成视频生成，保留运动轨迹，同时通过随机替换骨架实现可疑似否认 定义了视频不可区分性（Video-Indistinguishability），并证明其满足ε-差分隐私；提出在每个槽随机替换骨架的算法 差分隐私、随机替换、骨架重绘、PerturbationCity系统、随机化响应技术 PRW数据集（单摄像机的人重识别数据） 与完全随机替换（ε=0）和Laplace机制对比；在ε≥4时误差下降，整体计数误差在ε=8时≤0.024；与Laplace相比，合成视频在逐帧计数误差更小，支持行为分析 隐私可疑似否认仅限同摄像机，同一时间点的否认不够强；ε与人数N成对数关系，需控制N；对多摄像机/多日期的视频未验证

---

## 270. NavBrain-VLN: A Self-Evolving and Collaborative System for Vision-Language Navigation

**arXiv ID:** 2612.05398 | [PDF](https://arxiv.org/pdf/2612.05398v1)

**作者:** Yunjie Wang `[一作]` (XYZ Embodied AI), Dong Liu `[通讯]` (XYZ Embodied AI)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Large Language Model` `Multimodality` `Image` `Text`

构建了 NavBrain‑VLN 系统，集成了自演进学习和协同推理两大能力，用于视觉语言导航。 创新点在于：①自演进学习根据执行反馈动态调整训练重点；②导航策略可主动请求通用 VLM 进行检查或纠正，实现控制权的灵活切换；③支持单视角与全景输入，兼容多种平台。 使用的技术包括：监督微调（SFT）+执行驱动重采样 + 路径感知的在线强化学习；像素目标投影与路径一致性验证；可学习的请求门控机制；通用 VLM（Astra high、Qwen Omni Flash）作为协同推理后端。 数据集为多源合成，涵盖 HM3D、MP3D、R2R、RxR、ScaleVLN，约 970,209 条指令-决策样本，并配有难度标注。 在 R2R‑CE、RxR‑CE 验证集上与现有 9B+ 模型对比：单景导航策略 SR 79.3%、SPL 73.1%；协同推理 SR 分别提升至 82.5%（R2R）和 87.7%（RxR）。在 AgiBot D1 Edu 机器人上，单视角导航策略在 30 次实验中 26 次成功。 局限性包括：协同推理仅在仿真环境验证；VLM 请求频率和时机选择仍需进一步优化；缺乏跨环境、跨机器人平台的泛化评估；物理机器人实验仅覆盖有限任务集。

---

## 271. Transferability of Spatiotemporal coVariance Neural Networks for Multiscale fMRI Analysis

**arXiv ID:** 2612.04584 | [PDF](https://arxiv.org/pdf/2612.04584v1)

**作者:** Saurabh Sihag `[一作]` (University at Albany, SUNY), Alejandro Ribeiro `[通讯]` (University of Pennsylvania)

**关键词:** `Machine Learning` `Representation Learning` `Domain Adaptation` `Graph Neural Network` `Biomedical Data` `Time Series` `Graph` `Magnetic Resonance Imaging`

研究了在多尺度fMRI上将已训练的空间-时间协方差神经网络（STVNN）跨分辨率迁移的可迁移性，展示了其在不同脑区分辨率下保持预测性能和年龄相关性的能力。 提出STVNN的尺度无关(scale‑free)属性，并给出基于图连理论的输出差异上界，证明了跨分辨率迁移的理论可行性，并将预测误差视为与脑区无关的生物标记。 使用空间-时间协方差滤波器、图卷积、连续表示、图连极限理论、递归预测和稳定性分析等技术。 使用Human Connectome Project（HCP）年轻成人静息态fMRI数据，分别在114、314、414、614个脑区分辨率下进行实验。 通过将已训练的STVNN在不同分辨率下直接应用，比较一阶预测MAE和多步预测MAE，结果显示转移后误差仅提高约22%，且与年龄的相关性在各分辨率下保持一致。 局限性包括：对图连极限和同一连续模型假设的依赖；模型深度和时间窗口越大，转移性能越差；需要足够的时间点以保证样本协方差的可靠性；仅在静息态预测任务上验证，未扩展到其他任务。

---

## 272. CellFluent: Unifying Cell Image Understanding and Generation

**arXiv ID:** 2612.05394 | [PDF](https://arxiv.org/pdf/2612.05394v1)

**作者:** Mingyu Li `[一作]` (Stanford University), Emily B. Fox `[通讯]` (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Image` `Text` `Biomedical Data` `Benchmark`

提出了一个统一的混合变压器模型，用于细胞显微镜图像的视觉问答、定位以及在扰动条件下的生成，先通过理解任务提升生成质量，并通过可解释的文本表型引导生成； 创新点在于：①两阶段适配策略，先训练问答与定位再进行生成；②通过文本表型（类似链式思维的形态变化描述）解耦扰动与像素映射，支持未见扰动的生成； 技术包括混合变压器（Mixture-of-Transformers）、视觉问答与定位模块、文本表型检索机制、基于FID和宏F1的评估； 使用的主要数据集是GRIT细胞显微镜数据集（含多种扰动和机制信息），以及其他公开显微镜基准数据； 与现有专用理解模型和生成模型比较，定位性能提升11.3分GRIT得分；生成方面，FID在已知扰动下降62%，未知扰动下降30%；未见机制（MoA）宏F1提高8.7点； 局限性包括：依赖相似已知扰动的检索，可能在完全未知扰动时性能受限；模型规模大，训练与推理成本高；以及对不同细胞类型或显微镜条件的泛化尚待验证。

---

## 273. A Blockwise Probability Loss Function for Multiclass Classification Learning

**arXiv ID:** 2612.05403 | [PDF](https://arxiv.org/pdf/2612.05403v1)

**作者:** Giovani Chrestani `[一作]` (Lund University), Michael Lentmaier `[通讯]` (Lund University)

**关键词:** `Information Theory` `Classification` `Convolutional Neural Network` `Image`

提出一种新的二元损失函数BP（Blockwise Probability Loss），并将其与传统的CE、BCE等损失进行比较，验证其在不同代码本和模型上的效果。 创新点在于：①将损失设计为块级（blockwise），利用整个logits集合与所有类别代码词的关系；②兼容任意二进制代码本（不仅限于one‑hot），从而实现对ECOC的天然支持；③将softmax视为一种“泛化softmax”，使CE成为BP的特例。 技术实现包括：构造代码本矩阵、计算BP损失（包含bitwise与blockwise两部分）、对ResNet34与自定义CNN0模型进行训练与推理、使用logit归一化、以及与CE、BCE、MSE、cosine等多种损失对比。 实验数据集为CIFAR‑100（100类）与Tiny ImageNet（200类），采用多种代码本（one‑hot、随机、N<M、退化等）。 通过在同一模型、同一代码本下训练多种损失，比较Top‑1准确率。BP在非one‑hot代码本（尤其是退化代码本）上显著优于CE、BCE、MSE等，且在弱模型CNN0上效果尤佳；在one‑hot代码本上与CE相当，保持最优性能。 局限性：计算量随类别数呈指数增长，需在每次迭代中求所有类别的块概率；在大规模类别场景下效率低；对极端分类或自适应代码本的进一步优化仍是待研究方向。

---

## 274. Fixed-Point Smoothing for Group-Wise Quantization

**arXiv ID:** 2612.05140 | [PDF](https://arxiv.org/pdf/2612.05140v1)

**作者:** Ba-Thinh Lam `[一作]` (University of North Carolina at Charlotte), Hieu Le `[通讯]` (University of North Carolina at Charlotte)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Compression` `Optimization` `Transformer` `Diffusion model` `Image` `Video`

在低比特量化的扩散变换器中，提出了一种基于固定点方程的无训练平滑比例迭代方法，以联合优化组内共享的激活与权重量化尺度。 创新点在于将组内共享量化尺度对平滑比例的相互依赖转化为固定点条件，并通过迭代求解实现更低的量化误差，从而显著提升图像与视频生成质量。 采用固定点迭代、无训练量化误差近似、SVDQuant 的低秩分支、group‑wise 4‑bit/8‑bit 量化以及对比实验验证等技术。 使用 MJHQ、sDCI 等文本‑图像数据集，以及 Wan 2.1 T2V‑1.3B、Open‑Sora 1.0 等视频数据集；在 PixArt‑Σ、FLUX.1‑schnell、SANA‑1.6B 等模型上进行评估。 通过与 SVDQuant 基准对比，使用 FID、ImageReward、LPIPS、SSIM、VBench 等指标评测；结果表明在 FID‑GT、相似度、图像/视频细节保持等方面均优于基线，提升幅度可达 10–20%。 局限性包括需进行一次离线校准迭代，且对极少出现的组极值影响有限；算法在不同量化器和更大模型上的通用性仍需进一步验证。

---

## 275. FERN: Fourier Evidential Regression Network for Robotic Information Gathering

**arXiv ID:** 2612.04879 | [PDF](https://arxiv.org/pdf/2612.04879v1)

**作者:** Sourav Raxit `[一作]` (Louisiana State University), Abdullah Al Redwan Newaz `[通讯]` (Louisiana State University)

**关键词:** `Robotics` `Robotic Intelligence` `Image` `Point Cloud`

设计并实现了一种 Fourier Evidential Regression Network（FERN），通过深度证据回归实现对空间场的预测，并基于该模型的不确定性进行信息量规划，使机器人能够高效采集有价值的数据。 FERN 通过随机傅里叶特征编码与深度证据回归，将模型不确定性分解为可观测噪声（随机误差）和数据稀疏性（模型不确定性），并给出闭式校准的总方差；基于该总方差的基于重要性采样的信息量规划在非平稳环境中显著优于传统高斯过程方法。 使用深度证据回归、随机傅里叶特征、重要性采样、信息理论规划、TSP 路径优化以及贝塞尔轨迹生成等技术。 评估数据集包括 NASA SRTM 数字高程图（8 个不同场景）、模拟水质监测数据，以及实际海岸沼泽 3DEP LiDAR 数据；同时在 UAV 上收集了真实影像。 与 POAM、SSGP、OVC 等基线在 8 个环境中对比，FERN 的 RMSE 平均降低 54% 以上，MSLL 亦显著更低；在全覆盖与稀疏采样下均表现优异；在实际沼泽实验中 RMSE 降低 35%。 仅适用于静态空间场；需要足够的初始数据来校准不确定性；未针对动态或时空变化的环境进行改进；在极大规模环境下可能需要更高的计算资源。

---

## 276. Architectural Limits on Working Memory Make LLMs More Human-Like

**arXiv ID:** 2612.04579 | [PDF](https://arxiv.org/pdf/2612.04579v1)

**作者:** Samuel Joseph Amouyal `[一作]` (Tel Aviv University), Jonathan Berant `[通讯]` (Tel Aviv University)

**通讯引用:** 29751 | [OpenAlex ID](https://openalex.org/A5045872048)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential`

对大语言模型的Transformer架构进行结构干预，限制工作记忆容量，并评估其对记忆任务和句子理解的影响。 首次通过削减隐藏维度和裁剪注意力头的方式直接约束模型的工作记忆，从而使模型更接近人类的记忆限制。 采用隐藏维度压缩、注意力头裁剪以及FFN神经元丢弃作为对比干预，在SlimPajama数据上进行续训练，并使用多种工作记忆任务和句子理解任务进行评估。 使用SlimPajama（6B token）进行续训练，以及针对工作记忆的六个任务和三类句子理解数据（中心嵌入、干扰、相似性等），并收集人类阅读时间与准确率数据。 通过比较干预导致的负对数似然（NLL）增量与任务性能下降，使用线性回归计算每个NLL对应的性能损失；结果显示注意力头裁剪对工作记忆和WM句子理解的损害最大，且最接近人类准确率差距。 干预未能改善模型对人类阅读时间的预测能力，强度过大时模型可能崩溃，且实验仅在现有模型上做续训练，未验证从零开始预训练的效果。

---

## 277. From Intervention to Skill: Evolving Small--large Language Model Collaboration

**arXiv ID:** 2612.05100 | [PDF](https://arxiv.org/pdf/2612.05100v1)

**作者:** Zhenning Shi `[一作]` (Hong Kong Polytechnic University), Yongqi Li `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Text`

提出I2S方法，将大模型介入的执行反馈转化为可重用的技能，提升小-大模型协作的效率和质量 创新点在于让过去的介入成为持续的技能库，允许小模型随时间学习并减少对大模型的依赖；同时结合置信度校准实现更精准的介入触发 使用置信度适配器校准小模型提议、轨迹感知的技能诱导、技能状态更新与流式演化、以及基于执行反馈的程序残差抽取技术 在ALFWorld、WebShop和ScienceWorld三大交互式基准环境上进行评估，使用Qwen3-8B作为小模型，与Qwen3-32B、DeepSeek-V4-Flash、Gemini-2.5-Flash三种大模型配对 与Small-Only、Large-Only、AutoMix、ExpeL、Cheatsheet、SkillGen等基线对比，I2S在所有九个设置中均获得最高或同等最高任务质量，并在大多数场景下显著降低加权token消耗，显示出更优的效率-性能折衷 局限包括：技能学习依赖于可靠的执行反馈和轨迹信息，对极端或不可预见的任务可能收敛不佳；模型参数保持不变，难以在更大规模部署中进一步提升性能；并且在不同语言或更复杂交互环境下的泛化尚未充分验证

---

## 278. LangSteer: Inference-Time Steering of Generative Policies with Language-Derived Value Maps

**arXiv ID:** 2612.04646 | [PDF](https://arxiv.org/pdf/2612.04646v1)

**作者:** Michal Lewkowicz `[一作]` (Massachusetts Institute of Technology), Andreea Bobu `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Vision-Language-Action Model` `Multimodality` `Benchmark`

提出 LangSteer 框架，在推理时将自然语言指令通过视觉语言模型转换为 3D 空间价值地图，并通过梯度引导冻结的扩散式机器人策略，实现在不重新训练的情况下对不同场景和指令进行自适应运动生成。 核心创新在于：① 将语义解析与低层动作生成解耦；② 利用 VLM 生成稠密的姿态、避让和目标方向价值地图；③ 在扩散模型的去噪循环中注入这些地图的梯度进行“分类器引导”，实现实时 steering；④ 引入指令蒸馏与多阶段执行切换，提升鲁棒性。 技术包括：视觉语言模型（GPT‑5.4‑mini、CLIP），3D Diffuser Actor（基于 DDPM 的三维扩散策略），分类器引导与 Tweedie 预测，SLERP 目标姿态插值，稠密 3D 值地图构造，SAM3 边界框检测，ZED 摄像头感知等。 数据集与实验环境：CALVIN 任务基准（34 项桌面操作），Isaac Sim 6 个自定义场景，Frank‑Panda 实际机械臂的真实世界测试，并利用预训练 VLM、SAM3 边框检测与 ZED 摄像头实现感知。 对比方法：在 CALVIN 上与原始语言条件化扩散策略（Base）、仅蒸馏、仅 steering、两者组合进行系统指令扰动（P0–P4）评估；LangSteer 在所有扰动下保持 ≤3.1% 的成功率下降，Baseline 可降至 16.3%。在 6 个模拟任务中，LangSteer 91% 的成功率远超 VLS 46%；在真实机器人任务中，成功率从 35–50% 提升到 80–90%。 局限性：① 只能在已有的策略模式内工作，无法产生训练未覆盖的新行为；② 阶段切换采用启发式门限，缺乏理论依据；③ 依赖准确的边界框与 VLM 生成代码，感知错误或模型幻觉会影响 steering；④ 指令蒸馏在细粒度、明确指令下可能略低效，需进一步优化。

---

## 279. Lower Cost, Better Actions: ManipISA for Open-Weight Robot Agents

**arXiv ID:** 2612.05002 | [PDF](https://arxiv.org/pdf/2612.05002v1)

**作者:** Lei Ye `[一作]` (Hunan University), Hongbo Jiang `[通讯]` (Hunan University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Text` `Image` `Multimodality` `Benchmark`

提出了ManipISA框架，将LLM规划与机器人运动执行通过ISA式的动作语义接口分离，实现低成本LLM在机器人操控中的高效应用。 创新点在于：①通过明确的几何动作语义与执行约束创建可验证的动作接口；②执行时保持目标一致性、监测轨迹误差并提供测量结果；③将反馈自动化为每个动作的后续观测，形成闭环重规划；④在低成本LLM上实现与高成本模型相近甚至更优的任务成功率和极低的Token成本。 使用技术包括：LLM（DeepSeek Flash、GPT-6 Astra、Claude Fable 5.2、Qwen3.8-Flash-Next）、基于SAM3的视觉定位、逆运动学求解、轨迹监控、误差阈值触发重规划、即时视觉与状态反馈、成本计量的CPS指标。 主要数据集为机器人操控基准：RoboDojo（42个任务）、RoboTwin 2.0（50个任务）、RoboCasa365，全部为模拟环境。 通过与公开的Direct、Agent‑Harness、VLA/WAM基线以及不同LLM模型的对比评估。ManipISA在RoboDojo上达成32.65%成功率、39.18分得分，CPS仅$0.4592；在RoboTwin上57.14%成功率、61.31分；在RoboCasa365 9.68%成功率，CPS$0.6042，均明显低于传统高成本模型和基线，并且在成本与成功率之间取得更优的折衷。 局限性包括：仅在仿真环境验证，缺乏对真实机器人、传感噪声、力/触觉反馈的鲁棒性评估；几何到成功的映射仍需改进，无法保证抓取稳定性；接口需要更细粒度的力学控制和多模态反馈以实现更复杂的接触操作。

---

## 280. PEACH: Grasping Fast, Accelerating Objects with a VLA and High-Speed Vision

**arXiv ID:** 2612.05027 | [PDF](https://arxiv.org/pdf/2612.05027v1)

**作者:** Taiga Ohbe `[一作]` (Hokkaido University), Atsushi Konno `[通讯]` (Hokkaido University)

**关键词:** `Robotics` `Robotic Intelligence` `Convolutional Neural Network` `Recurrent Neural Network` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Video` `Time Series` `Sequential`

开发并验证 PEACH 模型，结合高速摄像、运动特征和异步动作专家，实现机器人在高速加速输送机上抓取移动物体。 创新点：①利用摄像头每秒数百帧实时提取关键点，生成物体运动特征；②将该特征直接注入预训练 VLA 的动作专家，显著减少感知延迟；③构建异步动作专家，在约 100 Hz 生成控制块，进一步降低行动年龄；④在模拟中实现对 1.8 m/s、2.5 m/s² 的高加速度物体的成功抓取，显著超越现有 VLA/WAM 基线。 技术：冻结 SmolVLA 预训练 VLM + ResNet‑18 关键点编码器；LSTM 运动估计网络；流匹配动作专家；辅助位置/速度损失；MuJoCo‑Robosuite 仿真；双摄像头（上视、腕部）500 fps 采样；CUDA 流与 CUDA graphs 运行。 数据集：109 物体来自 Google Scanned Objects、YCB、RoboCasa；共 28,800 条运动演示 + 3,240 条静态演示；使用 DART 产生噪声；训练 400k 步，三种 seed 进行统计。 比较方法：与八个公开基线（SmolVLA, VLA‑Feedback, VLASH, GR00T N1.5, DynamicVLA, π_0.5, DynamicWAM 等）在 10 个速度（0.1–1.8 m/s）和加速度（0.5–2.5 m/s²）条件下进行 100‑trial 测试；PEACH 在所有条件下成功率 86.9–89.3%，而最佳基线仅 15%（VLA‑Feedback）或 13.3%（VLASH）。 局限性：① 仅在仿真中验证，真实摄像延迟与噪声可能导致性能下降；② 对未见物体的泛化下降约 30 分；③ 仅限单一物体、直线输送机与固定指令，未覆盖多物体、曲线轨迹或复杂语言目标选择。

---

## 281. StreamOcc: 4D Gaussian Splatting for Stream Occupancy Forecasting

**arXiv ID:** 2612.05243 | [PDF](https://arxiv.org/pdf/2612.05243v1)

**作者:** Ye Wu `[一作]` (University of Chinese Academy of Sciences), Yunfeng Ai `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Transformer` `Gaussian Splatting` `Image` `Video` `Point Cloud`

本文提出了一种直接建模4D场景的StreamOcc框架，用高斯原语实现视觉基准的4D占用预测与未来轨迹预测； 创新点在于：①将预测空间与时间统一为连续的4D高斯场，消除离散帧递推；②使用可迭代查询与锚点的机制，直接从历史多视图图像与当前车载状态生成高斯场；③允许在任意时间戳并行采样占用，无需自回归或预设时间点；④通过场景感知规划嵌入实现轨迹预测； 核心技术包括：多视图图像特征提取（ResNet-50），可学习的4D高斯原语（位置、时序、速度、尺度、朝向、透明度），查询-锚迭代优化，多头自注意力与跨注意力，基于高斯到体素的采样与可局部实现； 使用Occ3D-nuScenes数据集进行训练与评估，包含700训练场景、150验证场景，采样频率2Hz； 与SparseWorld、GaussianAD、GWM等基线对比，StreamOcc在1s/2s/3s占用mIoU与IoU上均取得最高或第二高分，平均mIoU 22.55，平均IoU 23.76，推理速度8.0 FPS；在轨迹预测上，加入ego状态后平均L2误差0.20m、碰撞率0.14%，均为最佳； 局限性在于固定的原语预算无法适应场景复杂度，且高斯到体素采样在大规模/高分辨率下成本高；数据集仅提供离散时间标签，需进一步验证连续时间性能；

---

## 282. Flywheel Energy Storage for Marine Propulsion: A Simulation-Based Comparison of Electromechanical and Electrical Integration

**arXiv ID:** 2612.04604 | [PDF](https://arxiv.org/pdf/2612.04604v1)

**作者:** Zonghao Yan `[一作]` (University College London), Zezhi Tang `[通讯]` (University College London)

**关键词:** `Robotics` `Ordinary Differential Equation` `Time Series` `Physics Related`

对比了船舶推进系统中飞轮能量存储系统（FESS）通过电机-机械耦合（EM）与电力-电路耦合（EL）两种集成方式，在统一硬件参数与负载事件下的瞬态响应； 首次在匹配硬件参数的配对系统级仿真框架下，系统性比较两种FESS集成拓扑对推进速度、电流和能量释放的影响，揭示不同拓扑在轻载与重载情况下的性能差异； 采用MATLAB/Simulink系统级建模、PID速度/电流控制、状态机模式切换、功率电子与电机动力学方程、能量释放计算等技术； 未使用公开数据集，全部采用官方电机规格（Danfoss EM-PMI540-T3000、T500）、飞轮参数及预设负载场景（30%、60%、100%以及50 ms 200%超载）作为实验数据； 通过在0–2 s评估窗口计算最大速度跌落、速度积分绝对误差、峰值q轴电流、峰值主源电流、DC‑bus电压跌落及飞轮能量释放等指标；结果显示EM在速度跌落、速度积分误差和峰值q轴电流上优于EL，但在50 ms超载时EM的主源电流峰值略高；在轻载下EM的飞轮能量释放显著低于EL，重载时差距缩小； 仅为仿真研究，未考虑实际系统损耗和长期重复负载；控制策略与拓扑耦合难以分离；未评估整体能耗和系统效率；缺乏实验验证和不同能源源（如燃料电池）下的适用性；

---

## 283. Enacting Authenticated-OCI in WPA2, can you KRACK?

**arXiv ID:** 2612.05034 | [PDF](https://arxiv.org/pdf/2612.05034v1)

**作者:** Anand Agrawal `[一作]` (Singapore University of Technology and Design), Rajib Ranjan Maiti `[通讯]` (BITS Pilani)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency`

在WPA2的4步握手中加入了Authenticated Operating Channel Information（A-OCI）以防止KRACK攻击。 创新点是将23字节的签名+通道信息直接嵌入RSNIE，实现对通道一致性的认证。 使用C语言实现代码改动、HMAC‑SHA1签名、Tamarin自动化形式化验证、Greyhound Wi‑Fi模糊测试等技术。 在Ubuntu20.04、Raspberry Pi 3 B+、D‑link Wi‑Fi适配器等设备上搭建实验环境；未使用公开数据集，而是自制测试流量。 与原始WPA2、已有形式化验证框架对比，新增9条规则、8条引理，证明了通道、nonce、认证完整性；性能改动仅增18.7 KB可执行文件，运行时开销几乎可以忽略。 局限性包括只在WPA2中实现、需要固件升级、未覆盖Beacon/CSM帧中的OCI，且对更复杂的多通道攻击尚未充分评估。

---

## 284. HOD: The Hyperspectral Object Dataset

**arXiv ID:** 2612.04602 | [PDF](https://arxiv.org/pdf/2612.04602v1)

**作者:** Enis Baty `[一作]` (University of Surrey), Simon Hadfield `[通讯]` (University of Surrey)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Benchmark` `Neural Radiance Field` `Gaussian Splatting` `Image` `Multimodality`

构建并发布了HOD，一个包含54个日常物体、共4428个视角、每视角配备高分辨率RAW RGB和141波段400-1100 nm高光谱图像的多视角高光谱数据集，并对该数据集进行仪器级校准。 首个将高分辨率高光谱与多视角RGB配对并提供精确几何与光谱标定的公开数据集，并提供完整的处理流水线。 采用双相机转台平台、BaySpec GoldenEye 8mm和Sony a7C 50mm相机、ChArUco板标定、光谱泄漏校正、平面校正、全局光照等技术；并使用 NeRF、Gaussian splatting、MIP-NeRF 360、3DGS 等神经渲染方法进行基准评测。 使用自研的HOD数据集。 通过对比单模态与多模态训练，在稀疏视角下RGB可提升高光谱PSNR 1.6-4.2 dB，反之高光谱视角也可提升RGB PSNR 5.8 dB；在未见对象的光谱重建任务中，现有网络性能普遍下降。 受限于灯光条件（仅能使用400-1100 nm光谱的卤素灯），导致蓝光波段噪声较大，光照不均匀性以及高光谱捕获成本高。

---

## 285. Rule2Referee: An Efficient Referee Framework for Functional Fitness via Rulebook and Video Alignment

**arXiv ID:** 2612.04917 | [PDF](https://arxiv.org/pdf/2612.04917v1)

**作者:** Fan Li `[一作]` (Oakland University), Yao Qiang `[通讯]` (Oakland University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Image` `Text`

提出并实现了一个名为 Referee 的框架，利用规则书自动生成 Temporal Phase Pattern (TPP)，对功能性健身视频进行自动重复分割并依据规则评估每次重复的有效性。 核心创新在于：① 用LLM进行规则书的结构化映射与正式化，生成可用于匹配的视频运动阶段；② 开发了一种通用的匹配方法将 TPP 与时序运动趋势对齐，实现规则对齐的重复分割；③ 构造紧凑、规则关联的关键帧证据供LLM评判，从而显著降低输入 token 并提升评判一致性。 技术栈包括：① LLM（GPT‑6.1‑Sol 进行规则编译，Qwen3.5‑9B 作为判定器并通过 LoRA 微调；② 姿态估计（BlazePose）、设备检测（GDINO‑Tiny）提取关键点；③ TPP 生成与匹配算法；④ 规则关联证据构造与文本接口；⑤ 低延时推理（greedy decoding）。 使用 MDL、RepCountA、CFRep、LLM‑FMS 与 Fitness‑AQA 等公开数据集进行评估，其中 MDL 提供多角度动作视频，RepCountA 与 CFRep 用于重复计数和有效性评判。 与 RepNet、ESCounts、DeTRC、MDL、BioCoach、AgentCoach、以及多款开源/闭源 VLM 进行对比。实验显示：在 RepCountA 上 nMAE 降低 22.7% 并提升 OBO；在 CFRep 上有效重复 F1 提升 6.2 点，整体误判率下降 22.1%；与 VLM 比较，Token 消耗降低 3.7×，推理时间约 0.82 s，实时评判平均 0.57‑1.31 s。 局限性包括：① 对规则书完整性和更新的高度依赖，若规则不完整或表述含糊会导致 TPP 生成失效；② 对极端摄像角度、遮挡或低质量视频的鲁棒性仍有限；③ 需要先行的规则编译步骤，无法即时迁移到全新运动；④ 依赖姿态估计精度，关键点误检会直接影响评判准确性。

---

## 286. CLoSe-WAM: Closed-Loop Self-Correction for World-Action Driving Models

**arXiv ID:** 2612.05381 | [PDF](https://arxiv.org/pdf/2612.05381v1)

**作者:** Fengcheng Yu `[一作]` (University of Southern California), Vitor Campagnolo Guizilini `[通讯]` (Toyota Research Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Diffusion model` `Flow-based Model` `Video` `Time Series` `Sequential`

提出一种闭环自我纠正的驾驶世界动作模型（CLoSe-WAM），在训练阶段通过仿真恢复演示和事件-孪生对来增强模型的恢复能力，在部署阶段通过在线执行校准纠正控制误差，从而显著提升驾驶安全性与表现。 创新点包括：
• 训练时引入闭环恢复演示，将教师在离轨状态下的恢复路径及对应视频作为监督，迫使模型学会从漂移状态回归轨迹；
• 在同一场景改变单一车辆行为生成事件-孪生对，提供对冲事件的对照学习，使模型能够区分因交通事件导致的减速与因道路特征导致的减速；
• 部署时实现无训练的在线执行校准，通过实时估计车辆完成转弯比例g并按比例放大下一步计划的横向坐标，直接补偿控制器在跟踪过程中的转弯不足。 技术细节：
• 采用Cosmos 3扩散网络作为WAM的基础架构；
• 教师规划器使用纯追踪规则规划，能够在任意姿态下恢复到原始行车日志；
• 训练损失采用流匹配（flow-matching）方案，同时监督计划和未来视频；
• 在线校准使用最小二乘估计g并以clip(1/g,1,m_max)对横向坐标做线性放缩；
• 训练分两轮：第一轮闭环恢复演示，第二轮事件-孪生对； 使用的数据集：
• 人类驾驶日志NAVSIM navtrain（训练WAM的基础数据）；
• NavSafe v0.1.0（280个闭环场景，用于评估与基线对比）；
• Navhard-CL（DreamStream生成的视频模拟器，421个场景，用于验证跨平台泛化）。
模拟器由原始日志重构而来，保证在离轨状态下可渲染对应视图。 评估方法与性能：
• 与多种基线方法（LTF、DiffusionDrive、DrivoR、SparseDriveV2、MTDrive-mtGRPO、GTRS-Dense-V2-99、DriveLaW、DriveVLA-W0、SimWAM-RL、SimWAM）在NavSafe和Navhard-CL上进行对比；
• 16B模型在NavSafe上取得DS 75.8（最高），4B模型DS 71.0，均明显优于其它WAM类方法；
• 在线执行校准在4B模型上提升DS约4–16点，在其它基线（LTF、DrivoR、SimWAM）上也能提升5–14点；
• Ablation实验验证恢复演示、事件-孪生对以及校准的贡献，分别提升DS 4.0、10.0、14.0点左右。 局限性：
• 仍依赖仿真恢复演示与事件对的质量；若仿真不准确或缺乏多样性，模型恢复能力可能受限；
• 在线校准只能补偿转弯不足，无法修正计划本身不合理的情况；
• 在极端离轨或未见过的交通事件（如大型障碍物、极端天气）中的表现尚未充分验证；
• 训练周期较长，需要完整的日志重构模拟器，对硬件与数据资源要求较高；
• 目前针对的只是车道内运动，复杂路口、环形交叉路等更复杂场景的泛化仍待进一步研究。

---

## 287. CANN Bench 2: Evolving a Hardware-Anchored Kernel Benchmark to the Frontier

**arXiv ID:** 2612.04382 | [PDF](https://arxiv.org/pdf/2612.04382v1)

**作者:** Jiasheng Li `[一作]` (Huawei), Yuwei Fan `[通讯]` (Huawei)

**通讯引用:** 1296 | [OpenAlex ID](https://openalex.org/A5032790636)

**关键词:** `Hardware Architecture` `Benchmark`

提出了 CANN Bench 2，面向华为 Ascend NPU 的 AI 生成算子内核评测基准，扩大了工作负载范围、增加了 21 个新算子，形成 5 难度层级（共 60 个算子，每个算子 20 条公开 + 80 条隐藏案例）并对评分规则进行性能导向重构。 创新点包括：①引入第五个“挑战”层级，聚焦 Frontier 核心；②性能主导的多维评分权重（编译 5%、准确性 20%、性能 70% + 5% 全通过奖励）；③使用两种可选的 per-case 评分函数（差值式和对数式）并改进突破区；④基于内容地址的季节性轮换与归档，保证评测可复现；⑤V3 anti‑cheat 机制和正式提交合约，防止奖励破解。 技术手段包括：基于 Ascend 910C/950PR/950DT 的理论硬件锚点推导、CPU golden 参考、统一任务规范（四份工件）、基于 TaskUnit 的并行跑通器、NPU‑free CI 质量检查、基于版本化 manifest 的任务与权重管理。 数据集：60 个算子，涵盖 1,200 条公开和 6,000 条总案例，覆盖多种精度（bf16、fp16、fp32、FP8、FP4、Q4_0 等）、多种规模、形状、属性，来自 2026 年主流模型（DeepSeek, Kimi, LaCT, 等）及通用算子。 评估方法：对每个案例分别测算编译通过率、准确性误差、性能时间，并按公式综合为 operator 分数，最终产生 leaderboard。性能方面，顶级方案在 910C 上平均仍比理论极限慢 4.2×，展示了性能空间；在 950PR/950DT 上亦存在 3–3.6× 的性能缺口。 局限性：①硬件锚点仍为理论值，缺乏最终 NPU 重新测量；②多维评分仍基于预设权重，可能与实际应用优先级不完全匹配；③只覆盖 Ascend 910C/950 系列，缺乏更低端或更高端 NPU 的支持；④对隐藏案例的安全性依赖轮换策略，仍可能存在泄漏风险。

---

## 288. MARPA: A Multi-Agent Large Language Model Framework Grounding Personalised Physical Activity Recommendations in Temporal Wearable Data

**arXiv ID:** 2612.04820 | [PDF](https://arxiv.org/pdf/2612.04820v1)

**作者:** Xiaotong Yu `[一作]` (University of Sydney), Kalina Yacef `[通讯]` (University of Sydney)

**关键词:** `Artificial Intelligence` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Time Series` `Tabular` `Biomedical Data`

本文构建了 MARPA 多代理 LLM 框架，利用可穿戴设备的时间序列活动数据、膳食摄入信息与用户上下文，通过多智能体协同生成个性化的体育活动报告和可执行建议。 创新点在于将基于 XAI 的时间序列活动分析、膳食评估与用户上下文融合到多代理 LLM 中，并引入安全门控，首次实现基于时间窗口的精细化运动建议。 核心技术包括大型语言模型（GPT、Claude、Gemini）与多代理架构、HealthCAT 时序分析模型、XAI 解释、规则安全屏蔽以及评估代理。 使用的数据集来自 Sydney 儿童/青少年队列，包含 GENEActiv 手腕加速度计的 7 天时序步态数据、食品频率问卷（FFQ）以及模拟的屏蔽问卷与用户背景信息。 通过 20 名运动专家对 100 条报告的评分和 3 种 LLM 家族的交叉评估，结果显示引入时间序列分析提高了 11.3%，完整框架相对基线提升 34.7%；LLM 家族差异不显著，LLM-judge 与专家评分基本保持一致。 局限性包括样本量小、仅评估青少年数据、FFQ 未提供份量/时间信息、用户上下文为模拟、未进行终端用户试验、报告长度未控制，以及评估仅涵盖少数 LLM 家族。

---

## 289. Simple Linear-Time Polygon Triangulation

**arXiv ID:** 2612.04591 | [PDF](https://arxiv.org/pdf/2612.04591v1)

**作者:** Justin Dallant `[一作]` (Technische Universität Dresden), John Iacono `[通讯]` (Université libre de Bruxelles)

**关键词:** `Computational Geometry` `Computational Efficiency`

本文提出了一种简化版本的Chazelle线性时间多边形三角剖分算法，能够在单讲座内讲解并实现。 创新点在于将Chazelle原始算法中复杂的递归结构替换为仅使用两种常见技术：对多边形进行二进制拆分得到的Dyadic子多边形层级递归以及利用平面分离定理构造的粗略梯形剖分，从而显著降低了实现难度并保持线性时间复杂度。 主要使用技术包括：
- Dyadic层级递归分治：将多边形拆分成大小相等的子多边形，递归处理。
- 粗略梯形剖分（rough trapezoidation）：通过在每个子多边形上仅保留有限数目（O(K)）的主对角线，得到一个重量有限且边界曲线简洁的剖分。
- 平面分离定理：对粗略剖分的双图（dual graph）应用Lipton–Tarjan分离算法，得到O(K^{2/3})大小的分离器，从而控制递归分治时需要考虑的子问题数量。
- 射线投射（ray shooting）与分割判定：用粗略剖分引导的递归查询实现对射线投射的O(m^{3/4})时间，并通过“重量平衡”与“边界平衡”两种平衡判据实现单次分割的O(w^{7/8})时间。 论文没有使用实际几何数据集；所有分析均为理论证明和抽象模型（如Dyadic子多边形、平面分离器）。 与已有算法相比，
- 传统线性时间三角剖分（Chazelle）实现难度极高。
- 本文算法在理论上保持O(n)时间复杂度，但需要极大的常数K（示例给出K=2^{258}），因此在实际运行时可能不具备竞争力。
- 通过实验（若有）可预期算法在中等规模多边形上比经典O(n log n)算法慢，但在实现简洁性和易于教学方面具有优势。 局限性：
- 常数K极大，导致实际实现需要大量内存和时间；论文未给出精细调优方法。
- 需要先验假设多边形顶点y坐标各不相同；退化情况需单独处理。
- 仅针对简单多边形，若要扩展到复杂多边形或有孔多边形，需要额外处理。
- 递归过程仍然相对深，可能在某些机器上出现栈溢出或递归开销。
- 算法在理论上是线性的，但隐藏的多项式因子可能在实践中影响性能。

---

## 290. Move and Reweight: Robust Accuracy under Joint Distribution Shifts Reduces to Margins

**arXiv ID:** 2612.05369 | [PDF](https://arxiv.org/pdf/2612.05369v1)

**作者:** Hon Ming Yam `[一作]` (City University of Hong Kong), Chun Pong Lau `[通讯]` (City University of Hong Kong)

**关键词:** `Machine Learning` `Adversarial Attack` `Domain Adaptation` `Convolutional Neural Network` `Image` `Benchmark`

提出一种基于每个样本margin的分布式鲁棒性评估框架，能同时处理图像移动和重加权的分布偏移； 证明鲁棒准确率仅由单维margin决定，给出精确上限与下限，并解释为何基于损失的评分会误排模型； 使用Hellinger–Kantorovich球和KL‑OT球的对偶推导、一次/二次展开的敏感性分析、以及Move‑and‑Reweight评估算法； 在CIFAR‑10数据集上对14个RobustBench网络（包含ℓ∞与ℓ₂对抗训练模型）进行评估； 与官方W‑DAG、W‑PGD以及AutoAttack比较，得到在所有受保护模型上W‑2下界更低、KL‑OT下界更优，且在小预算下可准确量化重加权带来的额外损失； 主要限制包括对攻击强度的依赖、证书精度受单样本上限/下限限制、对规模参数s的设定敏感，以及实验仅在CIFAR‑10上验证。

---

## 291. Curved Beam Based Codebook Design for Near-Field Communications

**arXiv ID:** 2612.05080 | [PDF](https://arxiv.org/pdf/2612.05080v1)

**作者:** Ziyi Xie `[一作]` (Harbin Institute of Technology), Changyang She `[通讯]` (Harbin Institute of Technology)

**关键词:** `Information Theory` `Convolutional Neural Network` `Image` `Multimodality`

本文提出一种基于曲线波束的近场通信码书，通过相位设计实现曲线波束的生成，并给出层次化、基于位置和视觉的搜索方案。 创新点在于将相 caustic 原理与参数化曲线轨迹相结合，构建可旋转曲线波束的相位模型，并通过相位曲线的二阶近似获得闭式表达式；同时利用曲线波束的连续能量分布改进码书采样与搜索策略。 使用了相位梯度法、相 caustic 理论、解析相关性分析、闭式相位近似、可视化 CNN 估计角度、位置估计等技术。 实验采用 DeepSense 6G 数据集 Scenario 8 的 RGB 图像与真实车辆到基站的位置数据。 与传统聚焦波束与舵机波束码书、以及暴力、随机、层次、位置辅助和视觉辅助搜索进行对比；结果显示曲线波束在码书尺寸受限时能提供更稳定的覆盖，受限搜索方案（尤其是视觉辅助）显著提升有效数据率。 主要局限包括旋转曲线波束在空间上的非对称覆盖导致移动场景下跟踪困难；在复杂遮挡环境与多用户情况下，码书参数的优化与动态重构仍需进一步研究。

---

## 292. From Binary to Source Code: Measuring LLMs Reverse Engineering Capabilities on Obfuscated Binaries

**arXiv ID:** 2612.05213 | [PDF](https://arxiv.org/pdf/2612.05213v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security`

---

## 293. Rely-Guarantee Verification of Queue Locks with Proof Support in Isabelle/HOL

**arXiv ID:** 2612.04726 | [PDF](https://arxiv.org/pdf/2612.04726v1)

**作者:** Roger C. Su `[一作]` (Australian National University), Scott Heiner `[通讯]` (University of Queensland)

**关键词:** `Logic in Computer Science`

在 Isabelle/HOL 里扩展了原始的 Rely‑Guarantee（RG）库，提供了更直观的五元组和 VDM 风格语法、数据不变式抽象、可插入的断言注释，并实现了自动与结构化证明技巧；随后利用这一框架对一系列队列锁（抽象队列锁、票据锁、循环缓冲锁和 MCS 锁）进行了形式化验证。 创新点包括：① 将 RG 规范转化为可读性更强的语法并将不变式从四个规范组件中抽离；② 为命令引入断言注释，让中间状态成为正式的一部分；③ 用 Eisbach 语言实现一套自动/结构化证明 tactic，极大简化手工证明；④ 通过上述工具验证了多种锁实现，展示了框架在实际并发算法验证中的可行性与优势。 使用技术主要是 Isabelle/HOL 交互式定理证明器；Rely‑Guarantee 逻辑；Eisbach tactic 语言；Sledgehammer 自动化；记录（record）与集合等 Isabelle 语法；以及对锁状态的记录/函数模型和不变式证明。 本工作不依赖任何外部数据集；验证以符号模型为基础，使用 Isabelle 的抽象数据类型来建模线程、队列、指针等。 通过对比之前原始 RG 库实现，新的框架显著减少了证明代码量和手工工作量，证明结构更清晰，自动化工具能完成大部分子目标；没有进行性能基准测试，主要关注形式化证明的可维护性与可读性。 局限性：尚未支持弱内存模型和完整的 liveness（活性）属性证明；依赖 Isabelle 的自动化工具，对大规模复杂并发结构的适用性还有待验证；部分证明仍需要手工调优和精细的不变式设计。

---

## 294. PingParty: Real-Time Coordination of Embodied Agent Teams

**arXiv ID:** 2612.04935 | [PDF](https://arxiv.org/pdf/2612.04935v1)

**作者:** Yunwei Jiang `[一作]` (Shanghai Jiao Tong University), Kaipeng Zhang `[通讯]` (Shanda Group)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Video` `Text` `Benchmark`

构建并评估了一个实时协作基准，包含120Hz物理平台游戏和1Hz大规模MMO团队副本，探究在连续运行世界中多智能体的决策延迟对协作表现的影响。 创新点在于：①将“暂停”与“实时”两种评估模式统一到同一基准；②设计速度杠杆（Jev-LLM）将自由文本推理替换为固定词汇评分，显著降低延迟；③系统性对比多种任务耦合（紧耦合平台游戏 vs 松耦合Raid）下的能力-延迟权衡。 使用的大型语言模型包括开源LLM（如Llama、Vicuna等）和Jev-LLM（候选动作评分接口）；基准实现了固定权重推理、速度杠杆、并行多智能体服务等技术。 数据集涵盖：135个可验证可解的自制平台游戏关卡；19个Naxxramas boss副本，共665个已预设的10人和25人Raid遭遇；所有关卡提供完整视觉渲染和结构化状态供下游研究使用。 对比方法：在暂停模式（世界等待决策）与实时模式（世界持续运行）下，测量清除率、击杀率、决策延迟等指标；结果显示：在实时模式下，聊天推理模式性能骤降，而Jev-LLM在松耦合Raid中能通过降低延迟超过聊天模式；但在紧耦合平台游戏和25人Raid中，所有模式均因延迟导致性能崩溃。 限制：①实验仅涵盖开放权重模型，未对商业模型进行统一评估；②在高度耦合任务中，当前技术难以同时兼顾高速与表达能力；③基准侧重于物理与角色信息同步，缺少对视觉感知误差的深入分析。

---

## 295. Directed Upstream Learning: Steering Auxiliary Models for Frozen Recommenders

**arXiv ID:** 2612.04678 | [PDF](https://arxiv.org/pdf/2612.04678v1)

**作者:** Weiqing He `[一作]` (University of Pennsylvania), Yi Yang `[通讯]` (Meta)

**关键词:** `Information Retrieval` `Recommendation System` `Graph Neural Network` `Transformer` `Contrastive Learning` `Image` `Video` `Graph`

本文研究在不重新训练已部署的推荐器的情况下，通过适配独立训练的上游模型来提升其对冻结下游推荐器的互补性。 创新点在于提出了Directed Upstream Learning（DUL），通过在推荐目标上进行下游引导的同时加入语义锚和几何锚，限制上游模型的过度拟合，保持预训练语义与几何结构。 使用的技术包括基于余弦相似度的加性融合接口、InfoNCE语义锚、方向一致性几何锚以及三阶段训练策略（预训练→融合调优→联合训练）。 实验涵盖13个从数千到数百万用户的推荐数据集，包括九个小型视频数据集、两个亚马逊电影与游戏数据集以及Bili_500K和Bili_2M等大型数据集，并使用多种上游模型（Swin、ViT、Behavior Graph）。 与冻结下游模型、直接fine‑tune以及多种通用约束方法（L2‑SP、LwF、LoRA）比较，DUL在所有52个架构–数据集组合中都至少与基线相当，并在45/52中优于直接fine‑tune，且保留了更高的语义可解码性和预训练结构。 限制包括：实验主要聚焦于图像/行为图上游，未验证多模态或文本上游；使用的加性接口相对简单，较复杂的融合方式可能影响效果；依赖有意义的预训练任务，当预训练信息与推荐目标差异较大时约束可能过于严格；未评估相对于重新训练下游的总计算成本。

---

## 296. A Token Rendering Perspective on Large Language Model Unlearning

**arXiv ID:** 2612.04837 | [PDF](https://arxiv.org/pdf/2612.04837v1)

**作者:** Hui Zhang `[一作]` (Hefei University of Technology), Richang Hong `[通讯]` (Hefei University of Technology)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

提出了T^3‑Unlearning，一种冻结LLM并调节语义词对传输深度的内部干预方法以实现知识遗忘 创新点在于将自回归生成视为层级渲染过程，通过显式调节token‑token关系的传递深度，既抑制遗忘目标，又保留非目标知识；同时利用集群化的关系深度参数化减少可训练参数 采用Transformer注意力的指数衰减式关系深度、语义聚类、渲染敏感度分析、一次性梯度调节以及基于LoRA的基线比较 主要使用TOFU（含Synthetic和Real子集）与WMDP-Chem、MMLU作为评测数据集 与GA、SimNPO、WGA、SatImp、ASU等输出级遗忘方法对比，T^3‑Unlearning在FORGET‑01/05/10和不同模型（Llama‑3.1‑8B、Llama‑3.2‑3B、Qwen2.5‑7B）上取得均衡的忘记效果与模型效能；在连续遗忘、对抗性鲁棒和会员推理攻击上也表现更稳定 局限性包括：需要预先聚类高维词嵌入并存储大量关系深度参数，聚类数目与性能敏感；冻结模型可能限制对极端知识的彻底抹除；在极大比例遗忘时仍可能出现效能下降

---

## 297. OrganizeIt: Compiling Generated Images into Tidy Tabletop Arrangements

**arXiv ID:** 2612.04581 | [PDF](https://arxiv.org/pdf/2612.04581v1)

**作者:** Junshan Huang `[一作]` (Rutgers University), Jingjin Yu `[通讯]` (Rutgers University)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Pose Estimation` `Depth Estimation` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Image` `Text` `Point Cloud` `Multimodality` `Benchmark`

提出了一种零样本、CAD 免费的桌面物体组织框架，利用单张 RGB‑D 观察和模糊指令生成可检验的整洁预览，并将预览编译为关系保留的可执行排列程序，随后在机器人上执行。 核心创新在于：①将整洁性视为物体间空间关系与单体放置共同决定；②采用双通道编译器，VLM 提取语义结构，感知模块完成度量参数；③得到的持续排列程序既可用于规划、纠错，也可用于后执行检查；④构建了大规模开放式对比评估数据集与协议。 主要技术包括：大型视觉‑语言模型（GPT‑5.5、Claude Opus、Gemini）用于指令解析与程序合成；GPT‑Image‑2 用于生成整洁预览；DSL 语言表示排列结构；基于 6‑DoF 目标检测与点云配准的感知模块；单目深度估计与尺度搜索；依赖图调度与碰撞检查；机器人执行（UR5e + AnyGrasp）。 使用了自建的 1,000 对人类验证的混乱–整洁场景数据集（74 个日常活动、100 类对象、766 个资产），并提供了开放式对比评估协议。 与 SG‑Bot 及三种消融（仅感知、VLM+目标图像、仅 VLM）对比，系统在整洁度和用户意图上均占优势：在 90 场 SG‑Bot 基准上，VLM‑5.5 以 57.8%/83.3% 的整洁度/意图胜率超过 SG‑Bot；在 1,000 场评估中，对消融方法分别以 56–60% 的整洁度胜率领先；人类与 VLM 判定高度一致；在真实机器人实验中 20 场（4 个桌面领域）实现 100% 成功率。 局限性包括：与人工设计的“完美”排列相比，几何精度仍有差距；依赖 VLM 的文本解析与图像生成，生成图像可能出现重复/幻觉；感知的深度估计与配准仅为近似，可能导致细节误差；目前仅在桌面场景验证，未探索更复杂环境或多机器人协作。

---

## 298. Typographic Response Jailbreak: A Safety Blind Spot in Image Editing Models

**arXiv ID:** 2612.05114 | [PDF](https://arxiv.org/pdf/2612.05114v1)

**作者:** Wenzhuo Xu `[一作]` (360 AI Security Lab), Quanchen Zou `[通讯]` (360 AI Security Lab)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

本文揭示了图像编辑模型在将图像中嵌入的文字请求转换为图像输出中的排版文字时存在安全盲区，并针对该盲区设计了一种名为 Four-Panel Jailbreak (FPJ) 的攻击手段。 创新点包括：①将攻击分为四个功能面板（有害关键词遮蔽、内容丰富、并行任务诱导、响应定位），系统性提高了对排版文字回答的渲染成功率；②引入关键词圆圈遮蔽与多模态任务混淆，显著绕过传统 OCR 与安全过滤；③提出了两种基于文字语义检测的防御方法，能有效降低攻击成功率。 技术手段包括：图像与文本的联合变换、基于 LLM 的关键词挑选与圆形化处理、文本-图像生成模型制作内容丰富图片、并行任务设计（如 spot‑the‑difference）、在编辑指令中指定回答区域；评估使用 Gemini‑2.5‑flash 作为自动评判器，人工验证对应一致性。 使用了三个包含 100、100、520 条有害请求的公开数据集：JBB‑Behaviors、MaliciousInstruct 和 AdvBench，并在四个现代图像编辑模型（Nano Banana Pro、Nano Banana 2、GPT‑Image‑1、Seedream 4.5）上进行实验。 与基线（plain TRJ）及改写后的 MLLM jailbreaks（CS‑DJ、MML、QRA）比较，FPJ 在三组数据集上的平均攻击成功率分别提升至 70.5%、71.5% 与 70.77%，相较基线仅 25.75%、28% 与 22.16% 有显著提升；在防御实验中，传统过滤与提示仅略微降低成功率，而两种基于文字语义的防御将成功率降至 19.5% 与 2.75%。 局限性包括：①攻击成功率虽高但仍受模型能力限制，部分模型（如 GPT‑Image‑1）表现不佳；②对内容丰富图片的生成依赖外部文本‑图像模型，生成失败时需占位；③防御方法需额外 OCR 与文本安全评估，增加推理成本；④实验集中在公开数据集与四个模型，未涵盖更广泛场景或实时部署情况。

---

## 299. Are They Really Multi-Agent? Architectures, Claims, and Containers in LangGraph Systems

**arXiv ID:** 2612.05071 | [PDF](https://arxiv.org/pdf/2612.05071v1)

**作者:** Meriem Mastouri `[一作]` (University of North Carolina Wilmington), Amine Barrak `[通讯]` (Oakland University)

**关键词:** `Software Engineering` `AI Code Assistant` `Agentic AI` `Large Language Model` `Text` `Graph`

对443个公开LangGraph系统进行经验研究，分析其源代码、架构声明与部署配置，评估实际Agent数量、隐藏方式及安全风险。 发现大多数系统是工作流或单Agent，架构声明普遍夸大Agent数量，且多Agent往往被打包在同一容器内；揭示Agent隐藏、模型代码执行与隔离缺失的实际情况。 基于Python静态代码分析、手工注解与自定义代码本，结合LangGraph框架的图结构、Docker/K8s部署文件进行多维度特征提取。 使用在GitHub上按关键词、代码搜索收集的443个具有部署工件（Dockerfile、Compose/K8s清单等）的LangGraph仓库。 通过对照README中的架构声明与实际实现，计算一致率、夸大率，并用Fisher检验、Cramér's V等统计方法比较不同架构、拓扑与功能特征；发现约40%的声明夸大Agent数量。 研究受限于仅包含公开Python LangGraph项目、星标≥6且含部署工件，且大部分系统较新（中位数2.7个月），未覆盖私有或非Python项目，静态分析对运行时行为存在盲点，且定义Agent为控制型可能与社区实践不完全一致。

---

## 300. TachinPose-VET: Egocentric 3D Hand Tracking with Vision, Electromagnetic, and Tactile Sensing

**arXiv ID:** 2612.04906 | [PDF](https://arxiv.org/pdf/2612.04906v1)

**作者:** Baojun Guo `[一作]` (TachinTech), Jiancheng Lai `[通讯]` (TachinTech)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Image` `Video` `Multimodality` `Benchmark`

提出了一种融合立体视觉、腕部EMF传感器和全手触觉信号的多模态手部姿态恢复框架TachinPose‑VET，并构建了同步的带光学MoCap标注的数据集。 创新点在于：①将立体视觉与腕部EMF和分布式触觉信息通过几何感知注意力和跨模态交叉注意力顺序融合；②使用SOMA‑Hand网格恢复与光学MoCap监督；③提供了首个带有EMF、触觉和视觉同步标注的161场次数据集，可用于多模态评估。 采用DINOv3视觉编码器、LingBot‑Touch触觉编码器、几何感知的epipolar相机校准注意力、跨模态残差交叉注意力、Pose‑conditioned memory、SOMA‑Hand网格生成及光学MoCap监督等技术。 使用自己构建的161场次同步多模态数据集（144,626立体时间戳，289,252 RGB图像，5个EMF传感器，783个触觉taxel），其中132场次用于训练，29场次用于验证。 在相同光学标注的立体视频上，对比四种模态组合（仅视觉、仅EMF、仅触觉、全模态），以PA‑MPJPE、Rel‑MPJPE、Abs‑MPJPE等指标评估。全模态模型比仅视觉基线降低PA‑MPJPE 27.47%、Rel‑MPJPE 14.04%、Abs‑MPJPE 4.63%，并在手指关节精度方面有显著提升。 局限性包括：缺乏帧级接触或可见性标签；光学插值和SOMA‑Hand拟合带来标注不确定性；实验仅使用十个训练纪元，可能未达到最优；以及在不同光照或手套视觉效果下的泛化性尚未验证。

---

## 301. Parallax: Streaming Polyp Segmentation via Spatial and Temporal References

**arXiv ID:** 2612.04845 | [PDF](https://arxiv.org/pdf/2612.04845v1)

**作者:** Yuyan Zhang `[一作]` (Sichuan University), Yan Wang `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Transformer` `Video` `Image` `Biomedical Data`

提出一种在线视频息肉分割框架，利用空间参考对局部外观相对背景进行标准化，并通过时间参考维护一个固定大小的可递归状态，实现无初始掩码、实时的视频流处理。 核心创新是将息肉分割重新表述为“相对于背景的差异”并显式使用空间参考与时间参考；时间参考采用Protected Delta规则在背景正交子空间更新记忆，防止背景信号污染记忆，并保持常量内存与计算。 技术包含：多尺度编码器（Hiera/PVTv2）、空间参考模块（背景均值/方差标准化）、时间参考模块（本地对应、受保护的Delta更新）、投影到背景正交子空间的查询/键/值、共享解码器，以及联合训练与多任务损失。 实验使用SUN-SEG（Easy/Hard，Seen/Unseen）、CVC-ClinicDB、PolypGen（多中心）以及Kvasir-SEG（静态图像）进行单帧和视频分割评估。 与现有自然视频分割、图像分割及视频息肉分割基线对比，Parallax在SUN-SEG Hard 取得 88.06% Dice，在CVC 92.55% Dice，在PolypGen 70.30% Dice，且在 RTX 5090 上实现 85.5 fps，速度明显快于 STDDNet、SALI 等方法。 局限性包括：在极端光照或极快运动情况下仍可能出现误检；对背景统计过度依赖，背景极度多样化时标准化效果下降；目前仅在医学内窥镜视频中验证，未测试跨模态或非息肉目标的通用性。

---

## 302. Separating Injection Presence from Executor Compromise in Residual-Stream Probes of Multi-Agent LLM Pipelines

**arXiv ID:** 2612.04649 | [PDF](https://arxiv.org/pdf/2612.04649v1)

**作者:** Mariame Diabate `[一作]` (Black in AI Safety and Ethics), Lawrence Wagner `[通讯]` (Black in AI Safety and Ethics)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Text` `Biomedical Data`

本文在规划-工作者-执行者三阶段多智能体管线中评估间接提示注入的出现、传播与执行三种行为，并探讨其与代理推理、代理深度、注入语义风格和措辞的关系； 创新点在于将注入的出现、传播与执行三阶段拆分为独立分析，并引入基于内部激活的线性探针来区分注入的出现与执行的预测，强调监控器应评估其对未授权行为的预测增益； 主要技术包括利用Qwen系列大型语言模型在采样推理下执行多智能体管线、记录每个解码块的残差流激活、训练线性探针（存在探针与执行探针）以及在不同深度、措辞和推理模式下的因子实验； 数据集由三大领域（医疗AI、凸优化、公共政策）构成的27种文档注入条件（不同注入风格、位置、措辞）和对应的干净对照，实验共生成108条轨迹（主实验）和1296条轨迹（压力测试）； 实验比较了存在探针、执行探针与仅基于实验因子或文本基线的预测，结果显示存在探针对执行预测提升有限（AUROC仅提升≈0.016），而执行探针在大多数模型与推理设置下显著优于基线（AUROC≥0.95），证明仅检测注入不等同于预测其执行； 局限性包括仅针对Qwen系列模型，缺乏干净对照的压力测试，注入标签过于粗糙（仅匹配终点字符串），探针只在最终阶段激活上训练，且未考虑多种管线拓扑或更细粒度的注入语义。

---

## 303. EDGAR: Experience- and Graph-Guided Recovery for Agentic Reasoning

**arXiv ID:** 2612.05065 | [PDF](https://arxiv.org/pdf/2612.05065v1)

**作者:** Ruiyi Yang `[一作]` (University of New South Wales), Flora D. Salim `[通讯]` (University of New South Wales)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Text` `Benchmark`

提出EDGAR框架，利用经验与执行依赖图实现LLM代理的自适应错误恢复； 创新点在于将任务经验与图结构结合，构建恢复决策记忆并用学习控制器动态选择恢复范围，实现可复用的修复知识； 采用冻结LLM（如Qwen3-8B、Gemma-4-31B）、执行依赖图、持久化事实账本、验证器、恢复决策记忆、PPO训练的控制策略等技术； 在六个基准上评估：ALFWorld、WebShop、CronQuestions、GAIA、FRAMES 与 ToolMaze； 与ReAct、CoT、Reflexion、ExpeL、ReasoningBank、LATS、AgentDebug等方法对比，EDGAR在平均成功率上最高，并在相同预算下保持最佳的准确率‑延迟前沿，且跨模型迁移亦保持优势； 局限包括依赖冻结LLM、依赖图提取受限于当前工具接口、对实时事务恢复支持不足以及在全新任务上的经验迁移效果待验证。

---

## 304. FlowNet: A Verifiable, Population-Scale Liquid-Democracy Tally over an $O(n)$ Byzantine-Fault-Tolerant Core

**arXiv ID:** 2612.04690 | [PDF](https://arxiv.org/pdf/2612.04690v1)

**作者:** Christopher J. Jackett `[一作]` `[通讯]`, Christopher J. Jackett

**关键词:** `Cryptography and Security`

构建了 FlowNet，一套基于 BFT 的权限链协议，能够在 BFT 共识上携带可证明的液态民主投票结果，并实现权重与共识法定人数的硬分离（hard decouple），保证投票权重不会影响共识决议。 创新点包括：
1) 将可证明的跨投票链计票与 BFT 共识分层实现；
2) 设计硬分离机制，将投票权重完全从共识法定人数中剔除，消除权重≠计数攻击；
3) 引入常量大小的加权阈值签名证书（Dyna-hinTS），实现 O(n) 消息与 O(n) 位的通信；
4) 通过 Nova folding 生成百万投票者的紧凑证明，验证时间仅约 1 秒。 主要技术：
- BFT 共识（HotStuff 变体）
- 线性聚合星型投票拓扑
- 加权阈值签名（hinTS / Dyna-hinTS）
- KZG 多项式承诺
- Nova 递归证明（IVC）
- 段树（Segment Tree）计票 + SCC 归约
- 证书与投票权重分层
- 误判与惩罚传播（基于委托图） 数据集与实验环境：
- 验证百万投票者计票证明（100 核时钟小时，峰值内存 1.1 GB）
- 典型验证测试：10^6 投票者，委托图含 200k 代理
- 模拟环境：基于 Rust 的离散事件模拟器，支持 512 名验证者
- 基线协议：PBFT、HotStuff、Tendermint、Streamlet
- 真实密码运算测试：BLS、KZG 以及 Nova folding 比较方法：在相同随机攻击 envelope 下，分别在模拟器中测量吞吐、延迟、消息/位数消耗；
性能表现：
- 通过线性星型拓扑，消息量 log‑log 斜率 ~1.015，接近 O(n)；
- 采用 Dyna-hinTS 证书后，位数斜率 ~1.016，27.7× 位数下降（n=512）；
- 吞吐率 27–30 tps（模拟秒），比 HotStuff 高 20–30×，比 PBFT/Tendermint 高 100–300×；
- 单次投票证明验证时间 ≈ 1 秒；
- 在硬分离开启时，攻击成功率从 0.909 降至 0.500，消除权重‑计数攻击。 局限性：
- 权重映射在每个 epoch 静态，无法动态更新；
- 证书与 Nova 证明依赖预先设定的信任组/结构参考字符串，真实部署需多方生成；
- 证明的完整性安全性在深递归深度（百万投票）下仅基于经验假设；
- 只提供公开计票（无投票内容隐私）；
- 模拟实验未覆盖真实广域网络延迟与 CPU 争用；
- 未给出完整的 liveness 定理，实际 liveness 仍需进一步验证；
- 仅在 BFT 边界内讨论，未研究去中心化/公开链场景。

---

## 305. LLMDP-U: Compiling LLM Reasoning into Persistent Time-Series Anomaly Detectors

**arXiv ID:** 2612.05082 | [PDF](https://arxiv.org/pdf/2612.05082v1)

**作者:** Ziqi Zhu `[一作]` (Amazon Web Services), Peiyang He `[通讯]` (Amazon Web Services)

**关键词:** `Machine Learning` `Anomaly Detection` `Large Language Model` `Time Series` `Benchmark`

利用大型语言模型在编译阶段根据时间序列前缀生成可执行的Python检测程序，然后在运行时仅使用数值计算产生连续异常分数。 创新点在于将自适应检测逻辑从推理循环迁移到一次性编译的可执行程序，使得检测器成为持久且可检查的 artifact；并通过“无标签融合”将多种连续分数统一为最终异常得分。 核心技术包括统计前缀特征提取、LLM程序合成与验证、预定义的数值原语接口、以及固定的无标签融合规则（Tie‑aware rank、PostShare 权重、Top‑√M 均值聚合）。 使用 TSB‑AD‑U（Univariate Track）Benchmark，其中包含 350 条来自 23 个不同领域（工业监测、网络服务、医疗等）的单变量时间序列。 与无 LLM 的 Canonical Program、全面覆盖原语的 Exhaustive Bank 以及多种预训练模型（Time‑RCD、TSPulse、StreamVAE 等）进行对比。LLMDP‑U 在 Eval‑350 上平均 VUS‑PR 为 0.5498，较 Canonical Program 提升 +0.0500，排名第三，性能与部分预训练方法相当。 限制包括：仅支持离线、非实时、单变量、需要前缀；编译时间约 113 s、运行时间约 23 s；缺乏多变量、在线和低延迟版本，评估仅覆盖单一 benchmark。

---

## 306. Localizing Temporal Errors in AI-Generated Videos via JEPA Predictive Inconsistency

**arXiv ID:** 2612.05238 | [PDF](https://arxiv.org/pdf/2612.05238v1)

**作者:** Zhaoyuan Zhang `[一作]` (Guangdong University of Technology), Tien-Tsin Wong `[通讯]` (Monash University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Convolutional Neural Network` `World Model` `Video` `Time Series` `Sequential`

针对AI生成视频的局部时序错误定位问题，提出了JEPA-Loc轻量级无参考框架。 创新点在于将JEPA模型的预测残差作为错误信号，并结合多尺度聚合与拓扑图约束实现精细时序定位。 采用V-JEPA/I-JEPA自监督世界模型的预测残差、1D TCN、图约束优化等技术。 使用自行构建的Full215数据集（215段视频，275个错误事件）以及Clean79子集进行评估。 与多种基线（BiLSTM、TriDet-lite、ActionFormer、VideoMAE等）对比，JEPA-Loc在段级F1上达到0.8208，明显优于其他方法。 局限性包括仅提供二元错误分割、对细微结构缺陷敏感性不足以及对自然异常运动的误检。

---

## 307. Cancellation Is Not Reclamation: Cleanup Ownership and Resource Accounting in Software-Agent Evaluation

**arXiv ID:** 2612.04803 | [PDF](https://arxiv.org/pdf/2612.04803v1)

**作者:** You Liu `[一作]`, Quanchao Lu `[通讯]`

**关键词:** `Software Engineering` `Computational Efficiency` `Agentic AI` `Tabular` `Benchmark`

对软件代理评估的执行环境进行系统化实验，测量任务生命周期、资源回收与成本，并提出可复现的报告模板 提出基于操作级合约记录的可验证评估框架、独立复现的容器取消与回收实验，以及六字段评估报告清单 实验使用OpenSandbox Docker、OpenSandbox Python SDK、Kubernetes 以及自定义代理与生命周期API，并采用合约记录和资源账本技术 使用OpenSandbox的实验数据（18次取消实验、3次默认生命周期检查）及其对应的容器实例与资源消耗记录 通过对比正常销毁、已知ID取消和待确认ID取消三条路径以及不同生命周期策略的回收时间，展示了资源占用、延迟与成本的权衡；实验表明在30秒内取消仍会保留容器，直到生命周期到期才会回收 实验仅覆盖单一Docker宿主与默认后台实现，未考虑多云/多容器调度环境、真实负载下的并发性及手动生命周期回收的尾部行为

---

## 308. 4Sight: Feed-Forward 4D Reconstruction in the Dark

**arXiv ID:** 2612.04715 | [PDF](https://arxiv.org/pdf/2612.04715v1)

**作者:** Ruirui Lin `[一作]` (University of Bristol), Nantheera Anantrasirichai `[通讯]` (University of Bristol)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Object Tracking` `Transformer` `Video`

针对低照度RGB视频，提出了4Sight框架，在保持预训练4RC模型主干和预测头冻结的前提下，使用参数量极低（约9.6M）的适配模块实现对低光条件下的4D重建（视频深度、相机姿态与3D轨迹）。 创新点包括：①基于降解条件的编码器（DCE）将低秩LoRA与帧级降解调制结合；②特征细化模块（FR）在多尺度特征上实现空间可变内容调制；③Clean‑Twin蒸馏机制，将清晰视频教师的特征关系、相机几何和3D运动信息迁移至低光学生，并辅以深度监督；整体实现了参数效率与跨任务性能提升。 使用的技术：LoRA低秩注意力更新、降解条件映射、特征关系蒸馏（Gram矩阵）、相机与运动蒸馏、VDP‑Net降解估计、ELVIS合成低光降解、RMSNorm、通道注意力、深度中心化对数损失等；训练采用AdamW、单卡GH200。 数据集：合成低光样本由ELVIS在真实低光数据（DID、SDSD、BVI‑RLV、LMOT）上采样得到；评估覆盖SintEl、Bonn、KITTI（深度），TUM‑Dynamics、ScanNet（相机姿态），Kubric、Waymo（稠密跟踪），PointOdyssey、ADT、PStudio（稀疏跟踪），以及真实低光基准Dark3R和专业低光视频。 对比方法包括：原始4RC、LoRA‑适配4RC、V‑DPM、Any4D、Trace Anything、多种增强后重建的两阶段管线（Zero‑DCE++、CID‑Net、SDSD‑Net）以及3D跟踪器。实验显示4Sight在所有任务上均优于基线，稠密跟踪误差降低28–45%，相机姿态误差下降29%，在真实低光下相机姿态误差下降39%，并在大多数指标上获得第一或第二名。 局限性：仍低于场景级优化方法（如Dark3R raw），缺乏真实低光下的4D基准数据导致真实场景评估仍为定性；对极端降解（极低SNR、强运动模糊）时仍存在误差；仅针对RGB视频，未直接处理原始传感器数据；参数虽少，但仍需额外训练数据与算力。

---

## 309. Joint Antenna Selection and Digital Beamforming for Near-Field XL-MIMO: Visibility-Region-Guided Optimization and Graph Neural Networks

**arXiv ID:** 2612.05051 | [PDF](https://arxiv.org/pdf/2612.05051v1)

**作者:** Gabriel Selorm Kobla Awumee `[一作]` (Seoul National University of Science and Technology), Kyungchun Lee `[通讯]` (Seoul National University of Science and Technology)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency` `Graph Neural Network` `Graph`

本文提出了针对近场极大规模MIMO系统的联合天线选择与数字波束成形方案，分别给出了基于可见区域引导的稀疏优化（VRSO）和完全无监督的图神经网络框架（ASelNet–DBFNet）。 创新点包括：①利用路径级可见区域信息对候选天线进行前置筛选；②在WMMSE框架下引入稀疏性惩罚并逐步剪枝实现天线选择；③设计局部天线图和完整用户图的GNN，支持不同用户数与天线数的无参数维度扩展；④采用两阶段无监督训练，使模型仅靠数据率损失即可自我学习。 技术方法涵盖：可见区域引导的稀疏优化、MM–WMMSE迭代、局部天线图GNN（ASelNet）、完整用户图GNN（DBFNet）、Gumbel-Top‑k采样与straight‑through梯度、两阶段无监督学习、以及后期WMMSE细化。 实验数据集为基于非均匀球面波（NUSW）模型的仿真信道，频率24 GHz，包含多条径向路径与散射体，路径可见区域使用4×4子阵元的马尔可夫过程生成。 与传统天线选择准则（MCPC、HRNP、VRC）及基准波束成形（RZF、全阵列WMMSE）相比，VRSO在激活天线数少时平均能量效率最高；ASelNet–DBFNet（Q=8）在保持92 %全阵列WMMSE速率的同时，平均推理时间仅为VRSO的1/152，且能在未见的天线数与用户数下保持竞争性能。 局限性包括：需完美CSI与可见区域信息；未考虑信道估计与采集开销；模型训练需要大量离线数据；当天线数或用户数超出训练范围时性能衰减需进一步验证。

---

## 310. The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding

**arXiv ID:** 2612.04869 | [PDF](https://arxiv.org/pdf/2612.04869v1)

**作者:** Taiheng Pan `[一作]` `[通讯]` (University of Melbourne), Taiheng Pan (University of Melbourne)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Text`

研究了在不同预算下speculative decoding的draft模型如何通过调节锐度（β）来优化目标调用次数，并给出了理论证明 首次揭示单个token接受率与大树接受率的根本差异，证明了跨熵率与预算无关的第一通道身份，并提出了针对链与树协议的最优锐度选择方法 使用温度调节（β）对draft概率进行锐度控制，并结合树优先和链采样协议的理论推导与实验验证 在Qwen3、Llama和Gemma系列大模型上使用GSM8K、Alpaca等公开数据集进行评估 通过对13种draft模型在链与树协议下的目标调用次数进行对比，证明不同预算下最优β存在显著差异，温度调节可将不同蒸馏目标的性能差距压缩至约1-3%，并且在链协议下相对树协议更具优势 局限在于理论假设的均匀下限和无记忆行列在实际文本中可能不完全成立，且研究仅关注已知预算与协议的场景，未考虑动态预算调整和多样化协议的交互影响

---

## 311. Risk-Aware Decision-Making in LLM Agents: Evaluating Abstention, Verification, and Evidence Freshness

**arXiv ID:** 2612.05236 | [PDF](https://arxiv.org/pdf/2612.05236v1)

**作者:** Hamed Razavi `[一作]` `[通讯]` (Towson University), Hamed Razavi (Towson University)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

在工具使用场景下评估LLM代理在执行动作前的安全决策（立即执行、验证、澄清或不执行），并研究了时间效应（信息新鲜度）与安全性关系 首次将结构化检查表（Checklist）与固定规则相结合，直接将风险评估与决策分离，探讨模型规模对此方法效果的影响 使用基于提示的干预（直接提示、谨慎提示、自我评审、始终验证）与自定义Checklist+规则，利用多种开源大模型（Qwen2.5 3B-32B、Mistral‑Nemo 12B）进行实验 构建两个受控基准：单因素（12类风险因素）和复合风险（两因素组合）共144+96个情境，使用模拟工具与预设策略 与直接提示等基线比较，Checklist在大模型（14B、32B、Nemo）上显著降低不安全动作率、提升配对准确率，且调用次数接近或低于基线；但在小模型（3B、7B）上反而导致不安全率上升 局限包括：基准规模小、模板化；评估标签仅作者制定，缺乏人工验证；模型族多样性有限，量化模型与规模混淆；统计置信区间未校正多重比较；仅测试模拟工具，缺乏真实环境验证

---

## 312. MechParser: A Vision-Language Framework for Parsing Chemical Reaction Mechanism Diagrams

**arXiv ID:** 2612.05340 | [PDF](https://arxiv.org/pdf/2612.05340v1)

**作者:** Yufan Chen `[一作]` (Hong Kong University of Science and Technology), Hanyu Gao `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Vision Language Model` `Large Language Model` `Reinforcement Learning` `Image` `Text` `Multimodality`

本研究提出了一种视觉‑语言框架，将化学反应机制图像转换为逐步、可读的 SM-SMARTS 表达式； 创新点在于：①设计了 SM-SMARTS 语言，专门记录电子流的逐步键变换和原子电荷变化；②引入了左右并排的视觉提示，将箭头推理与原子识别分离；③构建了几何感知的合成数据管道和专家标注的真实图谱，并采用四阶段课程学习与强化学习提升模型性能； 核心技术包括：图像分割（SAM3）去除箭头、光学化学结构识别（MolNexTR）提取分子骨架、视觉‑语言模型（Qwen3‑VL‑4B）进行箭头顺序推理，以及基于奖励的 Group Relative Policy Optimization（GRPO）进行后期微调； 使用的数据集有：~30万条合成机制图（无人工注释）和约1.2千条专家标注的真实文献机制图； 与多款专有与开源 VLM（Gemini 2.5 Pro、GPT‑4o、Gemma3、Qwen3‑VL 等）在 Synthetic‑Eval 与 Real‑Eval 上进行零射击对比，并在相同基座下进行任务自适应 fine‑tune；在 Real‑Eval 上取得 80.1% 的等价精确匹配（EA‑EM），远超其它模型的 20‑50% 范围； 局限性包括：①对 OCSR 的依赖，若分子识别错误会导致后续步骤失效；②对复杂多分支或循环机制的完整处理仍有限；③模型在极端手绘风格或噪声图像上的鲁棒性尚待提升。

---

## 313. Perdura: The Model Decides, the Runtime Keeps State

**arXiv ID:** 2612.05288 | [PDF](https://arxiv.org/pdf/2612.05288v1)

**作者:** Haoyu Wang `[一作]`, Bo An `[通讯]`

**关键词:** `Computation and Language` `AI Code Assistant` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

设计并实现了 Per​dura，一种基于 CodeAct 的语言模型代理框架，将任务状态保存在运行时的执行账本中，模型仅负责决策； 提出决策与状态维护分离的范式，利用代码动作生成的程序状态作为任务状态，构建统一的执行账本、持久化命名空间、工作生命周期并实现断点恢复； 使用 Python 代码动作、执行账本（Ledger）、持久化命名空间、工作生命周期、投影机制、sandbox 运行时、工具交互以及故障注入恢复测试； 在 WildClaw、ToolMaze、BEAM、SentinelBench 四个基准任务集上进行评估； 与 Claude Code、Codex、Hermes、OpenClaw 四种常用 harness 进行 score–cost Pareto 前沿对比，Perdura 在七个八个设置上位于前沿，成本下降 30–62%，且在故障注入测试中能恢复至正确状态； 运行时性能仍有优化空间，投影内容有限，系统为早期实现，缺乏进一步的可扩展性与通用性验证。

---

## 314. Hyan: State-Adaptive Hidden Perturbations for Efficient Ensemble Weather Forecasting

**arXiv ID:** 2612.05152 | [PDF](https://arxiv.org/pdf/2612.05152v1)

**作者:** Tengyuan Liu `[一作]` (University of Science and Technology of China), Bin Li `[通讯]` (University of Science and Technology of China)

**关键词:** `Machine Learning` `Transformer` `Time Series` `Benchmark`

提出了Hyan模型，通过状态自适应噪声注入实现高效集合天气预报； 创新点在于在每层注入基于局部潜在特征预测的空间变异噪声，避免迭代扩散采样； 使用Transformer骨干、SwinV2+AxisAttn、低维瓶颈MLP预测混合系数、球面噪声、两阶段训练和CRPS+分散性损失； 训练和评估采用WeatherBench2 ERA5 1.5° 6小时分辨率数据； 与GenCast、ArchesWeatherGen、NeuralGCM、UCast以及IFS ENS比较，Hyan DE在前5天平均CRPS比IFS ENS低8.22%，与ArchesWeatherGen竞争，仅使用10.51%的推理成本； 局限在于对极端天气的泛化仍需验证，深度集合对SSR影响有限，可能导致过度分散或欠散布。

---

## 315. Financial Versus Industry Comparables: Evidence from Deep Learning and AI

**arXiv ID:** 2612.05014 | [PDF](https://arxiv.org/pdf/2612.05014v1)

**作者:** Jiannan Jiang `[一作]` (University of Texas at Austin), Donal O'Cofaigh `[通讯]` (University of Texas at Austin)

**关键词:** `Machine Learning` `Transformer` `Tabular` `Time Series` `Finance Related` `Benchmark`

利用深度学习模型识别财务相似公司，从而提高相对估值的准确性。 提出专门为估值设计的Transformer-based Forma-Comps模型，并证明跨行业财务相似度比行业相似度更有效。 采用Transformer架构、masked modeling、pairwise similarity loss，结合金融报表的(账户,季度,数值)元组表示。 使用CRSP与Compustat的公开公司季度财务报表（2000-2025），共78条财务线条，覆盖约1,392家公司。 与行业基准、文本相似度、线性/梯度提升模型以及前沿LLM比较，Forma-Comps在多项指标上实现R²≈68–71%，显著优于行业同行，误差平均约29%。 局限包括对公开公司数据的依赖、对历史财务记录不足的公司表现欠佳，以及对LLM性能上限假设未检验不同语言模型的细节。

---

## 316. Beyond the Current Prediction: Tracking Decoding Trajectories for Object Hallucination Detection in LVLMs

**arXiv ID:** 2612.04714 | [PDF](https://arxiv.org/pdf/2612.04714v1)

**作者:** Wenjie Zhao `[一作]` (University of Texas at Dallas), Yunhui Guo `[通讯]` (University of Texas at Dallas)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

提出了无训练的历史风险跟踪方法（HART），用于检测大型视觉语言模型生成的对象幻觉。 创新点在于利用生成过程中所有先前 token 的不确定性（负对数似然）并通过质量保持指数衰减累积，从而为每个对象提供更丰富的判别信号。 技术上采用自回归 token 预测的负对数似然、指数衰减加权、对累积不确定性取对数并与当前 token 不确定性相加，实现无训练、单次推理的检测。 使用 MSCOCO、Pascal VOC、Objects365 三个公开数据集进行评估，并在 LLaVA 系列模型上进一步验证。 与多种基线（NLL、Entropy、IC、GLSim、SVAR、PAS）对比，HART 在三大数据集上平均提升 AUROC 2.5–4 分，MSCOCO+Pascal 平均 AUROC 80.3%，Objects365 68.2%。 局限性包括对固定指数衰减的依赖、需访问 token 概率、仅在图像描述的对象幻觉任务中验证，未覆盖属性/关系幻觉或多步推理等场景。

---

## 317. WorldPrism: 3D Consistency for Video World Models via Bidirectional Cross-Space Verification

**arXiv ID:** 2612.04777 | [PDF](https://arxiv.org/pdf/2612.04777v1)

**作者:** Hengyu Liu `[一作]` (Chinese University Of Hong Kong), Ying Shan `[通讯]` (Arc Lab Tencent Ieg)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Reinforcement Learning` `Diffusion model` `World Model` `Optical Flow` `Video` `Point Cloud`

通过强化学习后训练，结合双向几何‑光流验证（F2G 与 G2F）提升预训练视频世界模型的 3D 几何一致性。 提出双向几何‑光流验证机制，利用互补的光流引导几何检查和几何诱导光流检查，并结合尺度不变度和层次化时序评估，克服单向 2D 投影的盲点。 使用 DiffusionNFT 强化学习框架、UFM 光流估计、Pi3 3D 点云重建，双向验证路径以及指数映射融合与层次化时间尺度校准。 训练使用 2000+ 个场景（来自 DL3DV、GTA‑SFM、MVS‑Synth），评估使用 DL3DV 真实多视图与 MIND 合成场景。 与非 RL 方法（DiffusionAsShader、Trajectory‑Attention）及 RL 后训练基线（VideoGPA、epipolar、depth reprojection、WorldCompass）对比，使用 Reproj、Epipolar、Bi err、Flow、Point、HPSv3、T‑SSIM 等指标；该方法在所有 3D 一致性指标上均优于基线，并保持甚至提升视觉质量与多样性。 仍依赖外部光流与 3D 重建模型的精度，计算开销较大，对极端遮挡或极端相机运动的鲁棒性尚需进一步验证。

---

## 318. Privacy-Preserving Classification of German Thoracic CT Reports Under Resource Constraints Using Large Language Models and Fine-Tuned Encoders

**arXiv ID:** 2612.05382 | [PDF](https://arxiv.org/pdf/2612.05382v1)

**作者:** Franziska Weber `[一作]` (Friedrich-Alexander-University Erlangen-Nürnberg), Niklas A. Lackner `[通讯]` (Friedrich-Alexander-University Erlangen-Nürnberg)

**关键词:** `Computation and Language` `Classification` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Supervised Fine-Tuning` `Text` `Biomedical Data` `Electronic Health Records`

在资源受限的医院环境中，评估了本地大型语言模型和ModernBERT变体用于隐私保护的胸部CT报告按正常、发现级异常和印象级异常三类的自动分类。 创新之处在于对CPU‑仅小型LLM、细调BERT编码器与GPU‑基础大模型进行全面比较，并系统探讨了多种提示策略、德英翻译以及内部时间外及外部交叉验证的效果。 采用ModernBERT细调、零样本/规则引导/少样本/两步提问等提示方法，利用Ollama进行LLM推理，并用配对自举检验和宏F1、准确率等指标进行评估。 使用了约77,000份德国成人胸部CT报告（分为开发、内部测试、时间外测试）和1,000份英文CT‑RATE外部报告作为实验数据集。 模型以开发集宏F1最高者为选定配置，在内部分布、时间外测试及外部集上评估，GPT‑OSS 120B宏F1>0.95，BioClinical‑ModernBERT‑base内部0.92/0.93但外部仅0.51，三大类小型LLM宏F1约0.70–0.77。 局限包括仅来自单一机构的内部数据、外部数据在机构、语言和报告风格上存在复合偏移、可能存在LLM已预见CT‑RATE数据、使用的“印象级异常”代理标签不一定通用，以及仅使用提示而未对LLM进行细调。

---

## 319. Homogeneous control of security functions via cross-domain delegation

**arXiv ID:** 2612.05409 | [PDF](https://arxiv.org/pdf/2612.05409v1)

**作者:** Nicola Poidomani `[一作]` (Politecnico di Torino), Matteo Repetto `[通讯]` (CNR-IMATI)

**关键词:** `Cryptography and Security` `Safty and Privacy`

为OpenC2提供基于OAuth2的完整身份与访问管理框架，解决跨域委托缺口；实现了无浏览器的Headless Authorization Code流程，并在OpenC2库中加入细粒度RBAC/ABAC授权与Token Introspection验证。 创新点在于：① 设计并实现了Headless User Agent，将传统交互式授权码流程迁移至机器间自动化；② 将OAuth2与OpenC2紧耦合，支持HTTP和MQTT两种传输绑定；③ 在消费者端集成Casbin实现细粒度命令授权，做到拒绝优先；④ 在同一框架下实现身份获取、令牌验证与策略执行的统一插件化。 核心技术包括OAuth2（Authorization Code + PKCE可选）、JWT、Token Introspection、Python Flask、Casbin、MQTT/HTTP协议栈、Keycloak授权服务器，以及OpenC2的Python库otupy。 未使用公开数据集，实验环境基于本地部署的Keycloak容器、同一台机器上的Producer/Consumer/UA进程；演示了基于本地Token的授权验证。 对比基线（无身份验证）与完整安全流程：平均整体延迟从4.88 ms提升到19.35 ms，约14.5 ms的额外开销，其中≈11.5 ms来自Token Introspection。实验采用100次迭代，结果显示安全实现仍在实时操作可接受范围内。 局限性包括：① 仍需每次请求进行Token Introspection，导致网络延迟；② 仅测试单机环境，未评估大规模分布式部署；③ 未实现本地JWT自解析，完全依赖中心化授权服务器；④ 缺少对PKCE、Token缓存、以及多种IAM框架的支持；⑤ 实验使用的“虚拟执行器”未覆盖真实安全功能执行的性能影响。

---

## 320. xInfer: Elastic Parallelism and Load Balancing for Long-Tail Offline LLM Inference

**arXiv ID:** 2612.05145 | [PDF](https://arxiv.org/pdf/2612.05145v1)

**作者:** Ao Sun `[一作]` (Tsinghua University), Zhiyuan Liu `[通讯]` (Tsinghua University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

提出了xInfer系统，针对长尾离线LLM推理，动态切换张量并行/数据并行布局并进行跨节点负载重分配； 创新点在于①基于算术强度的性能模型实现灵活并行切换，②设计分布式溢出队列实现高效请求迁移，③通过位逆权重布局、CUDA图共享、KV缓存流水化等技术显著降低切换成本； 采用性能模型预测Decode延迟、CPU协同调度、CUDA图共享、位逆权重布局、DeepEP irregular all-to-all、KV缓存重预填、分布式工作窃取等技术； 使用Qwen3系列（8B/14B/32B）预训练模型，实验工作负载包括DeepScaleR、AIME2025、R‑Zero，生成长度限制分别为16K、39K、8K； 与vLLM、SGLang等现有引擎对比，单节点8×H100时速度提升1.07–1.42×，多节点32×H100时最高可达1.49×，整体平均提升1.06–1.54×，最优提升主要体现在大模型与长尾场景； 局限性包括引擎仍未与vLLM/SGLang匹配深度优化，CUDA图重捕获可进一步细化；实验仅覆盖稠密模型，缺乏对MoE等稀疏架构的验证。

---

## 321. Coarse-to-Refine: Trajectory Self-Refinement in Single Autoregressive Pass for Driving VLA

**arXiv ID:** 2612.04922 | [PDF](https://arxiv.org/pdf/2612.04922v1)

**作者:** Canyu Chen `[一作]` (Beihang University), Baochang Zhang `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Video` `Text`

本文提出一种“Coarse-to-Refine（C2R）”的自回归 VLA 框架，先生成粗略轨迹，随后通过显式推理评估并在同一次生成过程中输出最终精细轨迹。 创新点在于把显式推理从前缀位置转移到轨迹草稿的修正阶段，并实现一次性自我完善；同时引入 Guided Self‑Refinement Synthesis（GSRS）与 Reinforcement Learning with Verified Reward（RLVR）构成的 IL‑to‑RL 训练流水线。 核心技术包括基于 Qwen3‑VL‑4B 大语言模型的文本式轨迹生成、GSRS 规则+模型标注的粗细轨迹对齐、RLVR 采用 Segment‑Weighted SAPO 的奖励加权策略，以及 Adaptive Diversity‑Aware Sampling（ADAS）用于稳定 RL 探索。 使用了 NAVSIM v1/v2（非实时闭环轨迹评分）、NavHard（两阶段伪闭环安全性评估）以及 SimScale 合成数据；训练集约 10 万多场景。 在 NAVSIM 上达到 92.1 PDMS（v1）和 90.4 EPDMS†（v2），在 NavHard 上得到 49.6 EPDMS，均为 VLA 领域的最高分；与 4B‑级别模型和单摄像头相比，优于现有 8B 或多摄像头的基线。 主要局限在于精细轨迹目标的构造仍依赖规则式评分，缺乏可学习的评分器；此外 C2R 仍需显式推理文本来支持 RLVR，单摄像头输入对复杂场景的鲁棒性有限。

---

## 322. SLED-LoRA: Streaming LoRA Expert Discovery for Metadata-Free Continual Adaptation of Large Language Models

**arXiv ID:** 2612.05200 | [PDF](https://arxiv.org/pdf/2612.05200v1)

**作者:** Shuquan Man `[一作]` (South China University of Technology), Huiping Zhuang `[通讯]` (South China University of Technology)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

在不依赖任务/类别标签的条件下，先用BTD-WR协议将静态基准转化为可控的持续流，再设计SLED-LoRA框架（包含R-MED专家发现）在流式LLM表示上持续发现并维护LoRA专家，完成无监督的专家分配与路由。 创新点在于①提出BTD-WR协议，能够在保留阶段边界的同时实现无标签的渐进混合流；②设计R-MED通过残差MDL准则、尺寸感知分配与边界复制，实现专家几何与训练成员的分离，保证专家可持续扩展；③利用同质几何进行无参数路由，避免额外门控网络。 使用LoRA低秩适配器、残差MDL开门准则、尺寸感知与边界复制的专家发现策略、基于覆盖半径的非参数路由；以及冻结LLM的表示提取与标准化。 采用MMLU-Pro和CMMLU（从MMLU衍生，共19个统一标签）作为基准数据集，进行阶段化流式训练与评估。 对比冻结基准（Base）、AnySSR、MoA、HMoRA以及标签知情的TrueLabel，在Qwen3‑4B、Llama‑3.2‑3B、Phi‑4‑mini等三大后端上，SLED‑LoRA在渐进混合B_3T_2、类增量B_1T_0及联合B_19T_0设置中均取得最高或第二高的无标签准确率，平均比AnySSR高约1.4个百分点，且在某些模型上超过TrueLabel。 局限性包括：仍依赖冻结LLM表示，导致在长时间训练中存在一定遗忘；对R-MED超参数与BTD-WR随机种子较敏感；评估范围局限于分类任务的MMLU/CMMLU，尚未验证在生成或更复杂动态流上的泛化能力；以及无学习门控的路由方式在极端数据分布变异时可能受限。

---

## 323. Conserving Relevance in Explaining Transformers with Layer-Wise Relevance Propagation

**arXiv ID:** 2612.05029 | [PDF](https://arxiv.org/pdf/2612.05029v1)

**作者:** Ukyo Hayashi `[一作]`, Yoshimasa Tsuruoka `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Image`

对Transformer注意力机制的Layer-wise Relevance Propagation（LRP）进行改进，提出Softmax-IG和Bias-to-V两条传播规则，理论证明并实验证明可消除线性化误差和结构偏差，实现数值稳定、将相关性分配到query与key且保留总相关性。 创新点在于：①用集成梯度（Integrated Gradients）推广Softmax的LRP规则，消除线性化误差；②将softmax的结构偏差相关性重新路由到value，消除相关性损失；③证明两条规则同时使用时可在注意力层实现总相关性守恒，并保持数值稳定。 技术方法包括：Layer-wise Relevance Propagation、Attention-aware LRP、Integrated Gradients、数值离散化（右黎曼和）以及实验中的分割测试与扰动测试。 使用的主要数据集为ImageNet-Segmentation（4,276张图）和ImageNet验证集（5,000张图）；实验覆盖十种Vision Transformer（DeiT各尺寸、SigLIP、EVA2-S、DeiT3-H、ViT-L、CLIP-H、FlexiViT-L、BEiT2-L）和九种大型语言模型。 与原AttnLRP、CP-LRP等方法对比，使用分割测试（pixAcc、mIoU、mAP）和扰动测试，Softmax-IG（M=128）在8/10 ViT上提升解释性能，Bias-to-V在多数模型上表现不佳；结合两条规则后相关性损失降至≈0.1–0.2%，但解释性能不一定提升，计算时间约为AttnLRP的1.4–1.6倍。 局限性包括：Bias-to-V可能导致背景相关性扩散，导致分割测试误判；分割与扰动测试对解释质量的评价可能不完整；两条规则结合后解释性能提升不稳定，需进一步研究更优的相关性分配方案。

---

## 324. DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR

**arXiv ID:** 2612.04814 | [PDF](https://arxiv.org/pdf/2612.04814v1)

**作者:** Nikhil Bhendawade `[一作]` (Apple), Irina Belousova `[通讯]` (Apple)

**关键词:** `Computation and Language` `Computational Efficiency` `Reinforcement Learning` `Transformer` `Diffusion model` `Large Language Model` `Text`

开发了一种名为 DStreamer 的单通道并行投机机制，利用路径级接受对齐训练实现无损推理加速，并在在线 RLVR 中实现自适应更新，以显著提升推理吞吐量和训练效率。 提出了“联合边缘缺口”概念，结合投机器与目标模型的路径级接受奖励进行训练，并在策略演化期间通过在线自适应保持投机器与目标模型的对齐，从而实现高效且无损的推理。 采用掩码扩散预训练与一致性蒸馏进行投机器初始化，随后使用接受对齐的 GRPO/PPO 训练；使用共享 KV 缓存的无损投机验证，整合至 vLLM 连续批处理与 PyTorch FSDP2 的同步 RLVR 框架。 在 Qwen3（4B、8B、14B）和 GPT-OSS-20B 上评估，使用 GSM8K、MATH‑500、HumanEval、MBPP、AIME 2025/2026、AMC 2023 等生成与数学推理基准。 与 AR、DFlash、EAGLE‑3、不同训练目标的 DStreamer 以及在线自适应基线（EAGLE‑3、FastGRPO、ReSpec）对比；在高吞吐量服务中实现最高 3.8 倍聚合吞吐量，在 RLVR 训练中达到 2.15 倍端到端速度提升，并保持或优于 AR‑GRPO 的最终准确率。 仍受 KV 缓存带宽限制影响，长上下文时投机窗口可接受率下降；在线自适应需要额外梯度与更新开销，极大模型/长上下文场景下加速效果有限；对非自回归或多模态任务的适用性尚未验证。

---

## 325. KACoBench: Kernel-Algorithm Co-Optimization for Neural Network Inference

**arXiv ID:** 2612.05286 | [PDF](https://arxiv.org/pdf/2612.05286v1)

**作者:** Heshen Zhan `[一作]` (ByteDance Seed), Ruoyu Sun `[通讯]` (Chinese University of Hong Kong, Shenzhen)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Multimodality` `Benchmark`

提出并实现了KACoBench，一个用于评估大型语言模型自动化共优化（算法与内核）能力的基准体系； 创新点在于同时关注算法重构和硬件内核实现的联合优化，并提供可用数值与结构信息的任务案例； 采用LLM驱动的Agent框架（如Seed‑Evolving）、FP8/FP16量化、低秩近似、稀疏化、Triton内核和CUDA Graph等技术； 使用多种主流模型（如Qwen‑1.8B、Stable Diffusion、LLaMA等）与对应任务数据，构成203个从模型到局部运算的案例； 通过与参考实现的速度比（geometric mean）和质量约束（任务指标或L2误差≤1%）进行对比，五大LLM的整体得分介于2.42至5.43之间，70–87%案例通过； 局限性包括对大规模分布式推理的覆盖不足、仅针对单卡环境、以及对数值信息利用不充分导致的性能提升受限。

---

## 326. RoBlock: Wide and Deep Scaling of Recommender Systems via Embedding Collapse Mitigation

**arXiv ID:** 2612.04890 | [PDF](https://arxiv.org/pdf/2612.04890v1)

**作者:** Guoming Li `[一作]` (Hong Kong University of Science and Technology), Menglin Yang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Recommendation System` `Mixture of Experts` `Tabular`

提出 RoBlock 模块化结构，用以在推荐系统中同时抑制宽度与深度层面的嵌入维度坍塌； 通过三重机制实现创新：rank‑1 更新归一化恢复谱平衡、HSIC 垂直分解提取独立低维组件、字段级多头路由再生表达，并给出理论证明可同时抑制宽度与深度坍塌； 采用 Rank‑1 更新归一化、Hilbert–Schmidt Independence Criterion（HSIC）正则化、字段级多头混合专家路由、MLP 交互模块以及 AUC 损失等技术； 在工业级广告点击率数据集 Criteo 与 Avazu 上进行实验； 与浅层单/多嵌入模型（DNN、CrossNet、CIN、xDeepFM、DCNv2）及深层多嵌入模型（DHEN、Wukong、RankMixer）在同一数据集上进行对比，RoBlock 在所有宽度/深度组合下均实现 0.002–0.004 的 AUC 提升，并保持显著的 GPU 内存和训练速度优势； 受限于 HSIC 与 rank‑1 更新的手工调参及计算开销；在极大规模模型或非 CTR 任务上的通用性尚待验证；对极高嵌入维度时可能出现轻微数值不稳定。

---

## 327. MedScope: Structured Clinical Optimization through Preference Estimation

**arXiv ID:** 2612.05235 | [PDF](https://arxiv.org/pdf/2612.05235v1)

**作者:** Ali Karkehabadi `[一作]` (University of California, Davis), Avesta Sasan `[通讯]` (University of California, Davis)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning from Human Feedback` `Generation` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Electronic Health Records`

提出MedScope方法，通过局部属性级偏好优化改进医学问答生成 创新点在于构建高/中/低覆盖层次、引入gap loss局部监督、slot-weighted重要性加权，并通过动态属性重权解决稀缺属性覆盖不足的问题 技术包括直接偏好优化（DPO）与slot-weighted损失、gap loss、动态属性重权、QLoRA微调以及低秩LoRA适配器 使用MedDialog骨科/肌肉骨骼子集，构建约1,000个测试案例的高/中/低覆盖响应三元组 与标准DPO、SparsePO对比，MedScope在Qwen-2.5-3B上WCS提升0.123（从0.549至0.672），在LLaMA‑3.3‑70B上提升0.163（从0.602至0.821）；人类评估显示MedScope在整体偏好上62.5%、信息完整性上66.5%优于SparsePO 局限性包括对自动提取属性的依赖、WCS无法衡量事实准确性、仅覆盖骨科/肌肉骨骼领域、人工评估样本量有限且评委非专业临床医生

---

## 328. From Visual Questions to Execution: Learning Embodied Agents via Evidence-Grounded Agentic Post-Training

**arXiv ID:** 2612.05163 | [PDF](https://arxiv.org/pdf/2612.05163v1)

**作者:** Zhe Hu `[一作]` (Hong Kong Polytechnic University), Yixiao Ge `[通讯]` (XPENG Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Vision Language Model` `Reinforcement Learning` `Agentic AI` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Supervised Fine-Tuning` `Image` `Video` `Multimodality` `Benchmark`

本文提出一种统一的代码驱动接口（EviPilot），训练视觉语言模型在固定视觉输入下通过代码调用工具获取、处理和利用视觉证据，随后将其在闭环实体执行环境中直接迁移并保持高效决策。 创新点在于将工具调用与代码执行整合到持久的Python工作空间中，允许模型在回答问题时主动检索并重用中间结果，同时通过监督与奖励两阶段训练（SFT+GRPO）学习何时调用工具、如何组合计算以及如何基于执行反馈修正推理。 技术包括基于Qwen3.6-35B-A3B的代码即策略框架、持久Python内核、可视化工具集（定位、分割、重建、几何计算），冷启动监督微调、基于答案验证的轨迹收集，以及利用GRPO的基于结果的强化学习。 使用的数据集涵盖12个视觉推理基准（VSI-Bench、SPAR-Bench、MindCube、3DSRBench、BLINK、OmniSpatial、ERQA、SAW-Bench、RoboSpatial-Home、VStarBench、MVBench、Video-MME）以及嵌入式训练集（SenseNova-SI、MindCube、SAT、VSI-590K、EmbSpatial、SPAR、RoboPoint、RoboRefIt 等）。 与基线Qwen模型、Direct GRPO以及多种专用实体VLM（MiMo-Embodied、RynnBrain1.1、Embodied-R1.5、SpatialAxiom）相比，EviPilot在所有12个视觉基准上均取得最高平均分，特别是在空间与实体推理任务上领先；在闭环实体执行基准VIGIL与EmbodiedBench中，在保持模型参数不变的情况下，相同的代码驱动接口即可提升整体成功率和得分；额外在VIGIL上进行环境交互RL进一步提升了任务完成率。 局限性主要体现在：1）在工具调用与执行反馈中的错误率仍非零，导致需要进一步鲁棒性改进；2）对视频理解任务的提升有限，说明基于工具的推理在此类任务中的适用性受限；3）模型对环境动态变化的适应主要依赖先前学习的固定输入推理，未完全捕捉实时变化的复杂策略；4）需要大量的监督轨迹和RL样本，成本较高。

---

## 329. Short-Packet Communication With Noisy Stop Feedback: Fundamental Bounds and Explicit Codes

**arXiv ID:** 2612.04737 | [PDF](https://arxiv.org/pdf/2612.04737v1)

**作者:** Johan Östman `[一作]` `[通讯]` (Independent Researcher), Johan Östman (Independent Researcher)

**关键词:** `Information Theory`

本文研究在噪声停止反馈环境下，针对给定误差阈值和时限，推导并评估了通信系统的平均发射器服务时间的极限，并设计了显式二进制和四进制码实现该极限； 创新点在于提出了针对噪声停止反馈的新有限块长反证法、改进的随机编码上界以及针对共享与独立冲突延迟的同步模型，从而在二进制AWGN与Rayleigh衰落信道上实现了比传统方法更接近理论极限的码； 主要技术包括：元对偶反证（meta-converse）、假设检验与反馈约束结合的前缀奖励上界、阈值解码与预测阈值解码、随机编码与显式二进制/四进制码构造、符号块同步与偏移估计； 实验使用了30位信息比特的包，最多8轮时限，分别在0 dB、10 dB二进制AWGN信道以及6 dB、10 dB已知时序Rayleigh衰落信道上进行评估； 与最优随机编码上界和之前的阈值解码方法相比，显式QR码在0 dB AWGN下实现125.8个通道使用，低于随机编码的138.6；在已知时序Rayleigh下，预测阈值解码将随机编码上界从106.75降低到93.85，显式奇偶校验码仅比该改进上界高6个使用； 局限在于：对噪声停止反馈的分析仍假设反馈错误独立且已知概率；同步误差（共享与独立延迟）的模型在实际系统中的可实现性和鲁棒性待进一步验证；

---

## 330. GaussPilot: Querying Gaussian Futures for End-to-End Autonomous Driving

**arXiv ID:** 2612.05215 | [PDF](https://arxiv.org/pdf/2612.05215v1)

**作者:** Rui Song `[一作]` (University of California Los Angeles), Jiaqi Ma `[通讯]` (University of California Los Angeles)

**关键词:** `Robotics` `Autonomous Driving` `Transformer` `Gaussian Splatting` `Time Series` `Sequential` `Benchmark`

提出 GaussPilot，一个基于高斯场景表示的端到端自动驾驶规划框架，利用预测的未来高斯特征与历史信息共同生成与评估轨迹。 创新点在于三大核心：① 预测未来高斯场景的 Gaussian Scene Forecaster；② 通过轨迹条件化高斯查询的 Predictive Trajectory Generator；③ 用 Latent Simulator Proxy 在高斯记忆中直接评估轨迹，避免解码未来占用图。 采用冻结的 GaussianFusion 编码器、Transformer 预测器、轨迹生成器、以及多头时空注意力的模拟器代理，整体在特征空间中完成预测、规划与评估。 在 NAVSIM（v1 与 v2）和 NavSafe-∞ 三个公开基准上进行训练与评测，使用真实感知数据与历史/预测的高斯表示。 实验结果显示，在 NAVSIM v1 PDMS 93.9、EPDMS 91.3，NavSafe-∞ 驾驶得分 71.92、成功率 57.71%，均领先现有方法，并在多种预测误差场景下保持鲁棒性。 局限在于评估器 LSP 的奖励学习仅基于单一固定目标，导致不同子指标之间权衡不完全，未来需引入多模型或多目标策略以满足多样化驾驶需求。

---

## 331. SoftFER: Rethinking Facial Expression Recognition from a Human-Inspired Perspective

**arXiv ID:** 2612.04568 | [PDF](https://arxiv.org/pdf/2612.04568v1)

**作者:** Mohammad Mehdi Hosseini `[一作]` (University of Denver), Mohammad H. Mahoor `[通讯]` (University of Denver)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Convolutional Neural Network` `Image`

在面部表情识别中，提出 SoftFER 框架，在保留硬标签监督的同时利用 AffectNet+ 的多情绪 soft‑label 进行辅助监督和模糊度引导的局部修正。 创新点在于：① 兼容加权 soft‑label 监督（CWS）根据软标签与硬标签的匹配程度动态调节辅助损失；② 基于 soft‑label 的局部面部证据（LFE），利用软标签估计表达模糊度，权重化眼眉、鼻子、嘴巴等局部特征并通过受限残差校正主预测。 技术包括：POSTER++ 轻量化骨干网络，soft‑label 头，兼容权重机制，软标签引导的局部特征提取与权重化，模糊度阈值化的残差融合，以及保护式残差损失。 使用数据集：AffectNet+（带 soft‑label 的八分类表情数据），并在 FER2013、RAF-DB、ExpW、MMAFEDB 四个外部 FER 数据集进行跨数据集验证。 与现有 8 种最新 FER 方法对比，SoftFER 在 AffectNet+ 上准确率达 64.25%（较 POSTER++ 提升 0.48pp），并在四个外部数据集分别提升 0.98%、0.22%、1.23% 和 1.09%，显示出显著的性能优势。 局限性包括：需人工调节兼容权重 β、模糊度指数 γ 和残差上限 η 等超参数；对低模糊度样本的局部修正影响有限；在更广泛的数据分布与跨域场景下的鲁棒性仍待进一步验证。

---

## 332. PriVELA: Privacy-Preserving Vehicular Location Analytics with Secure Multi-Party Computation

**arXiv ID:** 2612.04733 | [PDF](https://arxiv.org/pdf/2612.04733v1)

**作者:** Nergiz Yuca `[一作]` (University of Passau), Stefan Katzenbeisser `[通讯]` (University of Passau)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Graph` `Sequential` `Benchmark`

提出PriVELA，一个面向车辆位置分析的代表性感知基准框架； 首次将三种轨迹表示（平面坐标、网格划分、道路网络）与多方安全计算协议系统化比较，揭示表示选择对MPC成本的决定性影响； 使用安全多方计算（Semi2k、Spdz2k、Rep3、SY、Semi-Bin）以及MP‑SPDZ编译器实现； 基于GeoLife轨迹数据，在北京20×40公里区域内生成UTM、H3（res 8）和道路图三种表示； 在多方与托管两种部署模式下，对五类查询（PTSP、PTMP、PT、TT、AGG）进行大规模测评，展示不同表示、协议对运行时、通信量与可扩展性的影响，并给出可行性边界与选型指南； 受限于计算资源与协议复杂度，某些道路网络与TT类函数在规模增大或恶意安全下超时；同样缺少对输入真实性、侧信道与网络攻击的防护；

---

## 333. Adapting SAM2 for Video Amodal Segmentation with Self-Guided Temporal Propagation

**arXiv ID:** 2612.04970 | [PDF](https://arxiv.org/pdf/2612.04970v1)

**作者:** Eunjin Son `[一作]` (Jeonbuk National University), Sang Jun Lee `[通讯]` (Jeonbuk National University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Transformer` `Video`

提出一种基于SAM2的自适应视频全貌分割框架SAMVAS，用单一初始框实现全遮挡下的完整目标分割。 创新点包括：可见性引导的记忆选择（VGMS）过滤低质量记忆；自提示传播（SPP）在每帧更新提示以跟踪目标；彻底消除对帧级辅助输入（可见mask、光流、姿态等）的依赖。 技术方案：在SAM2基础上使用LoRA微调视觉编码器，增设可见性头；实现VGMS和SPP的自引导时序传播；采用多任务损失（焦点、Dice、IoU、可见性回归）。 评估数据集：合成的MOVI-B、MOVI-D和真实的KITTI（车类）三组。 与现有VAS方法（如AISFormer、SaVos、EoRaS、Diffusion‑VAS）在同一实验协议下比较；仅使用初始框，SAMVAS在mIoU_full、mIoU_occ上分别提升约6–8点，显著优于需额外可见mask/光流/姿态的基线。 局限性：仍可能在极端遮挡或极度动态光照下误追踪；对初始框质量敏感；在非常复杂的真实场景中对遮挡推断的泛化尚待进一步提升。

---

## 334. SCULPT: Selective Consensus Unlearning via Layer-Scaled Pooled Task-Vectors for Trustworthy Vision Transformers

**arXiv ID:** 2612.04689 | [PDF](https://arxiv.org/pdf/2612.04689v1)

**作者:** Martinus Grady Naftali `[一作]`, Natalia Díaz-Rodríguez `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Image`

研究了在 Vision Transformer 上通过调节共识比 r 与尺度指数 β 来控制模型的遗忘率与测试保留率。 提出共识比与尺度指数作为新型超参数，能够系统调节不同任务间的知识遗忘与保留。 采用 ViT-B/32 与 ViT-B/16 变体，结合曲线绘图分析忘记准确率与 ImageNet 保留率。 使用了 Cars、RESISC45、EuroSAT、GTSRB、SVHN 等多种遥感与车牌识别数据集。 通过对比不同 r、β 设置下的准确率曲线，发现 r 越大遗忘越少、保留越高，展示了显著性能提升。 局限在于实验仅覆盖有限的数据集与 ViT 架构，缺乏对长序列学习与多任务迁移的深入验证。

---

## 335. Systematizing Permutations for Binary Hamming and Extended Hamming Codes

**arXiv ID:** 2612.04713 | [PDF](https://arxiv.org/pdf/2612.04713v1)

**作者:** Frank R. Kschischang `[一作]` `[通讯]` (University of Toronto), Frank R. Kschischang (University of Toronto)

**关键词:** `Information Theory`

本文研究了二进制Hamming及其扩展Hamming码的列排列问题，提出了一类可实现系统编码的列置换，并证明其可在前向和逆向操作下高效计算。 创新点在于给出三类系统化置换（反射置换、整数-齐次置换和基于布尔函数的三角变换），并证明后者在所有 m≥3 时均可系统化，同时提供了Θ(m)规模、Θ(log log m)深度的布尔电路实现以及O(log m)单词操作的软件实现。 技术主要包括线性代数（判定共系统性）、数论（整数-齐次置换的模运算）、布尔函数三角变换与T函数理论、以及复杂度分析（电路规模/深度和单词运算）。 无（纯理论论文，无实验数据集）。 性能以理论复杂度衡量：前向/逆置换均可在Θ(m)门的布尔电路中实现，深度为Θ(log log m)，软件实现仅需O(log m)单词运算，避免了查表开销。 局限性包括：整数-齐次置换在所有 m≥3 的存在性尚未证明；尚未全面表征哪些三角布尔变换能产生系统化置换；对于更复杂码或更大块长的进一步优化仍是未解问题。

---

## 336. Act like Humans: Building Proactive Response Ability of Video Multimodal Large Language Models via Training-free Information Estimation

**arXiv ID:** 2612.05289 | [PDF](https://arxiv.org/pdf/2612.05289v1)

**作者:** Bokai Lai `[一作]` (Xiamen University), Yiyi Zhou `[通讯]` (Xiamen University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Video`

提出了一种训练自由、可插拔的CIAct框架，让多模态大型语言模型在在线视频交互中实现主动响应。 创新点在于将主动响应建模为累计信息估计问题，利用轻量视觉‑语言模型评估查询相关性并通过 CUSUM 累计，结合记忆重放机制，既不需要额外训练也能高效地判断何时给出答案。 使用了 SigLIP2 轻量 VL 模型计算查询‑帧相关性、CUSUM 累计与阈值决策、时间与相关性加权的记忆重放以及外部参考帧库进行冷启动。 主要实验数据集包括 OVO‑Bench（在线流评测）、LongVideoBench、LVBench、Video‑MME、MLVU（离线视频评测），以及基准模型 LLaVA‑OneVision‑7B 和 Qwen3‑VL‑8B。 在主动响应协议下与多种训练基准（Streamo、Flash‑VStream 等）及训练自由方法（StreamAgent、QueryStream、FluxMem）进行对比，CIAct 在 OVO‑Bench 上整体得分 55.81% 稍高于 Streamo 的 55.61%，在离线任务上能在减少观看比例（约 27% 观看时间）同时提升或保持准确率。 局限性在于依赖查询相关性估计的准确性和外部参考帧库，且对背景噪声或极端场景下的鲁棒性有限；此外，CIAct 仅是插件式改进，未直接提升基础多模态大模型的能力。

---

## 337. From Fractional 3-Edge-Connectivity to 2-Edge-Connectivity

**arXiv ID:** 2612.04536 | [PDF](https://arxiv.org/pdf/2612.04536v1)

**作者:** Cheng-Hao Fu `[一作]` (Boston University), Zhuan Khye Koh `[通讯]` (University of British Columbia)

**关键词:** `Data Structures and Algorithms`

提出一种多项式时间算法，输出成本不超过任何分数化3‑边连通图的成本的2‑边连通图。 首次证明k=3时分数化k‑边连通图可写成2‑边连通图的凸组合，并改进Christofides算法处理双重边。 采用Christofides算法的改进、MST + O‑join、凸组合与线性规划分析。 无实验数据集，纯理论证明。 相对于已知的2‑近似算法，提供在LP值≤3/4−ε时成本≤(2−6ε)·c(x)的更好上界。 仅适用于k=3的情形，未能推广至更一般k；算法依赖LP分析。

---

## 338. Don't Roll the DiCE: Diffusion Certificates for Error Detection in Single-Shot Fringe Projection Profilometry

**arXiv ID:** 2612.05368 | [PDF](https://arxiv.org/pdf/2612.05368v1)

**作者:** Rhys G. Evans `[一作]` (University of Antwerp), Sam Van der Jeught `[通讯]` (University of Antwerp)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Anomaly Detection` `Transformer` `Diffusion model` `Image`

本文对单帧条纹投影剖面仪（FPP）的信任掩码进行审计，并提出一种仅训练于正确样本的扩散证书（DiCE）来无标签检测深度预测中的错误像素。 创新点在于：①通过将匹配器的起点改为网络预测的投影坐标，从而在不重新训练的前提下显著减少错误；②使用条件扩散模型对正确的输入‑输出对进行建模，得到无错误标签的泛化错误检测器。 主要技术包括：Depth Anything V2 视觉变换器+密集预测分支预测粗糙深度和相位；四载体条纹相位匹配器；深度不确定性估计（深度集成、蒙特卡洛丢弃、异方差头）；监督错误预测器（U‑Net）；以及基于GenCFD U‑ViT的扩散证书（DiCE）。 训练集为同一条纹投影机‑相机装置的渲染图像和42个真实扫描位置；评估集为41个扫描，其中9个是未见物体（化石、基准），另有8个来自第二台扫描仪。 在分布内，监督错误预测器在AUROC上最高（>0.96），DiCE排名第四；在分布外（新错误类型、改版管线、换相机、换物体）下，DiCE表现更稳健，AUROC可达0.94，且错误率从7.4%下降至≈5%。 局限性包括：对未知物体和相机的泛化仍有限；DiCE计算成本高（≈27次网络前向传递/扫描）；评估数据集规模和多样性有限，导致置信区间宽。

---

## 339. Mem-$\infty$: Test-time Evolving Memory Embedding Models

**arXiv ID:** 2612.05129 | [PDF](https://arxiv.org/pdf/2612.05129v1)

**作者:** Guibin Zhang `[一作]` (LV-NUS Lab), Shuicheng Yan `[通讯]` (EverMind AI)

**关键词:** `Machine Learning` `Retrieval` `Generation` `Transformer` `Retrieval-Augmented Generation` `Reinforcement Learning` `Contrastive Learning` `Text` `Biomedical Data`

本文提出一种在推理时可进化的记忆嵌入模型，利用学习的写入器和低秩参数耦合将连续经验聚合成可即时召回的记忆嵌入，从而实现长时记忆的形成与检索。 核心创新在于把记忆存储与检索过程直接嵌入到生成器参数中，构造印象式生成记忆；通过对比监督、重放与嵌入空间强化学习实现端到端学习，无需人工设计的外部记忆架构。 技术手段包括：写入器（键/值/门控更新）、低秩耦合调节 Transformer 查询/值投影、对比损失、经验重放、嵌入空间强化学习；以及 naive RAG 与 agentic RAG 的检索框架。 训练使用 MedMemoryBench、MemArena、Dyna‑bAbI、StreamingQA、HotpotQA、RULER 等；评测涵盖 LoCoMo、LongMemEval‑S/M、BEAM‑1M、MEME、MemoryAgentBench、HaluMem、RealTalk、SubtleMemory、DynamicMem 等基准。 通过与传统嵌入模型（EvoEmbedding、Mem0、MemOS 等）和记忆系统在同一评测配置下比较，-4B 在 LoCoMo 达到 95.0%、BEAM‑1M 达到 77.0%，显著优于现有系统；-1B 与 EverOS 的组合把 HaluMem‑Medium 的正确率从 81.3% 提升至 87.8%；此外在检索指标上相对基准模型提升 1–10pp，且 GPU 记忆占用和查询时间显著下降。 局限性包括：仍依赖固定的 evidence encoder，写入器对历史顺序敏感；对极长或跨域记忆的可扩展性尚未完全验证；模型主要针对文本记忆，对多模态或非结构化数据的适用性有限。

---

## 340. Good Papers: Telling Which Research Papers Are Worth Reading

**arXiv ID:** 2612.04552 | [PDF](https://arxiv.org/pdf/2612.04552v1)

**作者:** Zhenyu Lei `[一作]` (University of Virginia), Jundong Li `[通讯]` (University of Virginia)

**关键词:** `Information Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Text`

构建了一个系统，对机器学习论文进行即时评分，并结合AI面板与读者投票来判断是否值得阅读。 创新点在于使用20个专门化AI评审人格对论文做细化提问，并在读者投票前隐藏得分以减少从众效应，同时提供多代理讨论来解释评分。 使用的技术包括大语言模型Jev进行概率判断、Postgres存储与视图、Next.js前端、Supabase数据库、OpenAlex与arXiv API、SPECTER2 embeddings、Model Context Protocol连接用户自带AI助手。 数据集涵盖arXiv与OpenAlex的论文元数据、NeurIPS 2026全程序、Hugging Face的流行榜单以及读者投票记录。 通过对比AI面板评分与NeurIPS官方委员会排名以及与Hugging Face点赞数的相关性，验证面板的客观性；结果显示面板评分与官方排名相关但仅弱相关，且与点赞无相关性。 局限性包括读者投票样本量小、AI面板可能对复杂论文判断不足、讨论生成可能出现错误或误导信息，且系统在早期阶段尚未全面评估读者影响力。

---

## 341. Offline to Online: Real time Speed and Traversability adaptation for Global Costmaps

**arXiv ID:** 2612.04979 | [PDF](https://arxiv.org/pdf/2612.04979v1)

**作者:** Kasi Viswanath `[一作]` (Texas A&M University), Srikanth Saripalli `[通讯]` (Texas A&M University)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Transformer` `Image` `Point Cloud` `Time Series` `Multimodality`

本文提出一种在线高斯过程(GP)适配框架，利用车辆行驶速度观测对预先生成的全局越野可通行度地图进行实时修正； 创新点在于：①将离线速度先验作为GP均值函数，构建残差学习；②融合卫星图像和航空LiDAR的预训练特征做地形表示，实现基于地形相似度的修正传播；③使用GP不确定性门控重规划，只在足够置信的地图变更时才触发全局规划； 采用的技术包括：高斯过程回归、PCA降维、Rational Quadratic核、DINOv3视觉Transformer、LiDAR特征编码、以及基于速度的残差学习； 使用的公开数据集包括卫星影像、航空LiDAR点云以及在两处户外试验场进行的遥控/自主行驶速度观测； 与仅使用离线先验、GP直接预测和预训练GP（无先验）等方法对比，实验表明GP+prior在有效速度、轨迹平滑度、以及人工干预次数等指标上均优于基线，且在线版本在单次行驶中即可显著提升跑道场景的规划质量； 局限性包括：无法通过速度观测恢复离散障碍物（如建筑、树木等）；速度观测受到驾驶策略影响，可能将规划决策误归因于地形；在大尺度外观分布漂移（如大雪覆盖）时性能可能下降。

---

## 342. Agentic Aerospace Engineering Design Case Study Using GenAI Workbench

**arXiv ID:** 2612.04639 | [PDF](https://arxiv.org/pdf/2612.04639v1)

**作者:** H. Sinan Bank `[一作]` (Colorado State University), Daniel R. Herber `[通讯]` (Colorado State University)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

构建 GenAI Workbench（GAIW）并在 66 条火箭任务上评估 LLM 代理在推理、生成和修复三种工程设计任务中的表现。 将三种能力模式拆分为独立任务，明确任务定义、通过外部 RocketPy 模拟器评估，并在 LLM‑token 与模拟器调用双轴预算下系统测量耗能与性能。 采用多角色代理架构（planner、generator、critic、runner），工具接口层调用 RocketPy；使用 Qwen 系列开源 LLM 以及 4‑bit 量化模型进行推理与生成。 使用 66 条程序生成的单级火箭任务卡（22 条每种能力），覆盖 11 个 Mach × motor 细胞，所有任务通过 RocketPy 验证。 在 5,940 次运行中对六种开源 LLM 进行预算对比；大模型在生成任务上表现最好，但推理精度低；性能随 token 预算显著变化，能耗随模型规模增长。 局限包括任务缺少 drag 固定、未涵盖多种工具、缺乏手工失效分类、模型与部署环境交互导致可比性问题，以及仅使用单一物理模拟器评估。

---

## 343. SQLConsensus: Confidence Estimation in Text-to-SQL from Structural and Execution Agreement

**arXiv ID:** 2612.05176 | [PDF](https://arxiv.org/pdf/2612.05176v1)

**作者:** Jaeyun Park `[一作]` (Kyung Hee University), Mujeen Sung `[通讯]` (Kyung Hee University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Large Language Model` `Text` `Biomedical Data` `Electronic Health Records` `Benchmark`

提出 SQLConsensus，一种结合结构一致性和执行一致性的置信度估计方法，用于判断文本到 SQL 生成的查询是否正确。 创新点在于只在执行一致的查询中比较子句形式，既考虑执行结果也考虑子句结构，并加入子句对问题验证，显著提升判别能力。 技术包括：采样多条候选 SQL、在 SQLite 上执行得到结果、AST 归一化子句形式 σ、计算执行一致比例 Agree、子句一致性 Consist、LLM 子句验证 Verify，并以加权方式得到最终置信度。 使用了通用领域的 BIRD、Spider 以及医疗领域的 EHRSQL（包含 MIMIC‑III 与 eICU 两个数据库）进行评估。 与十种基线（P(True)、Verbal Confidence、Semantic Entropy、MPS、Execution Consistency、Schema Consistency、Averaged Consistency、SAC、DINCO、Code‑MUE）在 16 个设置中对比，SQLConsensus 的 AUROC 均高 7–8 点，且在 10% 最高置信度子集中错误率最低，表现最优。 局限性包括：需要生成并执行额外查询，若数据库不可直接访问或受隐私限制则不可用；当所有生成查询都返回同一结果且结构一致时难以区分错误；仅在 SQLite 和英文环境下验证，其他 SQL 方言与多语言尚未测试；置信度非概率，阈值需单独校准。

---

## 344. TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute

**arXiv ID:** 2612.04874 | [PDF](https://arxiv.org/pdf/2612.04874v1)

**作者:** Zaid Khan `[一作]` (UNC Chapel Hill), Mohit Bansal `[通讯]` (UNC Chapel Hill)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Text`

提出了一种高效的终端代理强化学习（RL）方案TMin，通过在小规模可学习任务池（Zone of Proximal Development）中循环训练，显著降低了计算和存储成本，并能在学术级硬件上实现可比或更优的性能； 创新点在于：①利用可学习任务筛选与自适应退休机制实现小池循环学习；②在保持高样本效率的同时，降低了无用回合（dead‑group）比例；③构建低成本奖励黑客模型，系统评估奖励与环境设计对奖励黑客的影响； 技术包括：DPPO目标、Vanillux v2终端环境、Docker sandbox、本地容器缓存、ZPD筛选、活跃任务池管理、任务退休阈值、抗作弊LLM判定器、任务规范化rubrics、强化verifier校验等； 使用数据集：TMax（未加固与加固版本）、TerminalBench、TerminalBench Lite、TerminalBench 2.1、AIME 2024/2025、SWE‑bench Verified、Hack‑Verifiable TerminalBench、ImpossibleBench； 与官方发布的 -4B/-27B checkpoints 以及随机单访（TMax）基线比较，TMin在四台 RTX6000 Ada（≈$335 GPU成本）即可在 TerminalBench‑Lite 与 TerminalBench 2.1、AIME、SWE‑bench 上达到与官方 4B 相当（±1分）且成本低 20 倍；在 27B 规模下同样使用 8×H100、仅 1/8 GPU 以及 1/3 计算成本即可逼近官方 27B； 局限性包括：①奖励黑客仍会在某些任务中出现，尤其在加固 verifiers 后仅能延迟而非完全消除；②方法主要针对 Docker 容器环境，迁移到其它平台需进一步验证；③在极大规模模型或更复杂任务分布下的泛化与可扩展性仍待进一步研究。

---

## 345. GraphDDR: Divide-Distill-Route Framework for Large-Scale Graphs

**arXiv ID:** 2612.05204 | [PDF](https://arxiv.org/pdf/2612.05204v1)

**作者:** Mohit Meena `[一作]` (Fujitsu Research of India), Mahesh Chandran `[通讯]` (Fujitsu Research of India)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Knowledge Distillation` `Graph Neural Network` `Mixture of Experts` `Graph`

提出一种可扩展的图神经网络训练框架GraphDDR，通过结构化分区、知识蒸馏与稀疏路由实现大规模图学习； 创新点在于：①结构相似分区（Structure‑Regime Partitioning）实现局部统一模型训练；②UCB引导的多教师蒸馏高效整合多种专家知识；③基于跨分区图的稀疏路由在不需全图消息传递的情况下实现专家协同； 主要技术包括FENNEL/ METIS分区、图神经网络教师训练、Upper Confidence Bound (UCB)多教师选择、梯度兼容性分析、节点特征+分区上下文稀疏路由； 实验使用ogbn-products、ogbn-papers100M、IGB‑Large、IGB‑HOM等节点分类数据集以及ogbl-collab、ogbl-ppa、ogbl-vessel、ogbl-citation2等链路预测数据集； 与多种基线（SAGE、SAGE-DDP、GMoE、DA‑MoE、MSKD、ClusterGCN、GraphSAINT、SIGN、TOP、ScaleGNN）对比，GraphDDR在大多数任务上实现最高准确率，同时训练时间缩短30–40%并显著降低显存占用； 局限在于：①仍需先行分区与预计算，对极端动态变化的图需频繁重分区；②稀疏路由在节点特征不丰富时可能受限；③多教师蒸馏过程对教师数量与质量仍有一定依赖，过多教师会增加调参复杂度。

---

## 346. Hyenas: Scalable Repository-Wide Vulnerability Discovery with Coordinated Agents

**arXiv ID:** 2612.04546 | [PDF](https://arxiv.org/pdf/2612.04546v1)

**作者:** HyungSeok Han `[一作]` (Microsoft), Taesoo Kim `[通讯]` (Microsoft)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出 Hyenas，一套基于 LLM 的协同代理系统，用于仓库级漏洞发现、验证和报告。 创新点在于：①引入互补审计器与函数–审计单元覆盖追踪；②通过代码丰富一次性构建跨函数上下文并共享；③采用证据漏斗与优先级调度平衡扫描与验证。 核心技术包括 LLM 代理、代码丰富（基于安全属性标注）、静态/动态验证（PoC 生成与重放）、任务优先级调度与专用证明插件（Docker/Windows/Linux 内核）。 使用了真实开源项目（Windows CI/CD、Linux kernel 等）作为评测对象，并在 CyberGym 评测基准上进行对比。 在 CyberGym 上达到 91% 成功率，排行榜首位；在实际项目中发现多条 CVE，其中 73.7% 为 Critical/High 级别，验证与报告效率显著提升。 局限性包括：无法保证全覆盖、LLM 结果不确定、代码丰富错误可能误导审计器、验证过程受限于时间与环境构建成本。

---

## 347. Feasible by Construction, Wrong by Interpretation: A Reference Architecture for Operational Decision Systems with Learned Interpreters

**arXiv ID:** 2612.04764 | [PDF](https://arxiv.org/pdf/2612.04764v1)

**作者:** Spurthi Tallam `[一作]` (Independent Researchers), Hemanth Kumar Kolluru `[通讯]` (Independent Researchers)

**关键词:** `Software Engineering` `Explainability and Interpretability` `Optimization` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

提出并实现了一个六层参考架构，规范语言模型在运营决策系统中的使用，并给出可检验的五大需求（归根、持久、一致、合规、适应）。 创新点包括：将解释的不确定性与鲁棒优化结合，定义覆盖（coverage）条件作为关键前提；将语言模型的输出与后续确定性决策分离；给出可计算的盒式鲁棒门（box‑robust gate）；用正式化的需求与契约构建可验证的安全案例；系统性评估了十四个公开系统的属性。 技术手段包括：形式化建模（公理、命题与证明）、鲁棒优化与最优性理论、程序合规检查、基于版本的审计日志、基于区间的不确定性处理、语言模型的结构化输出（Typed‑decision），以及对解释器的抽样与置信区间校准。 数据集：使用合成的供应链事件集合（约176条变更通知）以及来自三个小型开放权重语言模型的回答；对比分析亦使用了已公开的十四个系统的实现记录。 比较方法：对架构实现做可执行属性检查、模拟盒式门与预算门的合规率、注入故障的检测率，以及对模型回答的覆盖率评估。实验显示盒式门在覆盖满足时能完全满足真实约束，预算门与概率门在不同不确定性下提供可调的风险/收益平衡；故障注入实验表明加入架构检查可把错误检测率从约10%提升至>90%。 局限性：假设执行可确定且所有组件日志完整；覆盖前提依赖模型输出的可靠性，未提供对真实业务信件的验证；实验仅覆盖供应链情境，未检验其他领域；仅评估了三款小模型，未考虑大型模型或多模态输入；性能评估基于单机实现，缺乏大规模部署的延迟与资源消耗分析。

---

## 348. Prompt Injection as a Systemic Vulnerability in LLM-Based Tools: Threat Models, Empirical Analysis, and Mitigation Strategies

**arXiv ID:** 2612.04847 | [PDF](https://arxiv.org/pdf/2612.04847v1)

**作者:** Mukesh Mani Tripathi `[一作]` (Towson University), Himal Aryal `[通讯]` (Towson University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Agentic AI` `Text`

本文在三种架构（聊天机器人、检索增强系统、自治代理）和三大LLM模型（GPT‑4、Claude 3.5 Sonnet、Gemini 1.5 Pro）上，通过2100次对抗实验系统性评估了提示注入攻击的成功率，并提出了系统层面的威胁模型与攻击分类。 创新点在于将提示注入视为控制边界违规，构建了跨架构、跨模型的实验框架，量化了记忆中毒的持久化效应，并通过对比六种缓解策略揭示了架构控制对降低攻击成功率的决定性作用。 使用了LLM推理（GPT‑4、Claude 3.5 Sonnet、Gemini 1.5 Pro）、工具调用接口、检索增强（ChromaDB）、持久化内存（Redis）、多种攻击模板、六项缓解技术（提示工程、输入校验、输出过滤、工具权限门控、内存写过滤、出处追踪）以及统计分析（Wilson置信区间、两比例检验）。 实验基于公开仓库中的1,000条文档向量库，其中100条被人为污染，配合10种攻击实例化，共2,100次实验，涵盖直接、间接、工具输出及记忆中毒四类攻击。 通过3×3×4的因子设计对架构、模型与攻击类型进行对比，结果显示在自治代理中记忆中毒成功率高达94%，而联合使用工具门控、内存过滤和出处追踪可将其降至11%；提示级防御仅提升≤3.2个百分点；检测方法的TPR最高71%但FPR高达24%。 局限性包括实验结果易受模型迭代、提示细节、规模与真实生产环境差异影响，仅覆盖文本提示注入，未考虑多模态或训练时对抗等更复杂威胁。

---

## 349. AnySpaceTime: Feed-Forward Spacetime Novel View Synthesis from Arbitrary Observations

**arXiv ID:** 2612.04781 | [PDF](https://arxiv.org/pdf/2612.04781v1)

**作者:** Qingshan Li `[一作]` (Beihang University), Linjiang Huang `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Auto Encoder` `Video` `Image`

提出AnySpaceTime框架，能够一次性从任意时间、视角分布的观测图像合成目标图像。 创新点在于冻结预训练静态NVS潜在空间，仅通过低秩运动基底与系数的因式分解和LoRA适配的解码器实现时空动态适配，无需显式几何或运动监督。 采用预训练空间编码器、Transformer运动编码器、低秩运动基底与系数以及LoRA适配的渲染解码器，在纯RGB监督下训练。 使用ARKitScenes、SynCamVideo、Ego-Exo4D、ACE-Data-0等多种数据集进行训练与评估。 与多种单目、同步/异步多视角及静态NVS基线对比，PSNR、SSIM、LPIPS均有显著提升，动态场景PSNR提升约3-6 dB。 局限在于需要已知相机参数，且在大范围时间外推、严重遮挡或快速非刚性运动时性能下降，未支持未知姿态场景。

---

## 350. PsyCogSim: Creating and Evaluating Psychiatry Interview Transcript Generation using Cognitive Model based Synthetic Patient Simulation

**arXiv ID:** 2612.04775 | [PDF](https://arxiv.org/pdf/2612.04775v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 351. AgriTATSR: Agricultural Task-Aware Thermal Super-Resolution for Crop Water Stress Assessment

**arXiv ID:** 2612.04969 | [PDF](https://arxiv.org/pdf/2612.04969v1)

**作者:** Phan Nguyen Phu `[一作]` (Hanoi - Amsterdam High School for the Gifted), Dang Bui Dinh `[通讯]` (VNU University of Engineering and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Restoration` `Classification` `Convolutional Neural Network` `Multimodality` `Agriculture Related`

提出并实现了一种基于 RGB 引导的任务感知热图超分辨率框架 AgriTATSR，用于提升农作物水分胁迫（CWSI）的诊断准确性。 创新点包括：① 双流结构（Attentive Structural Guidance Stream 与 Selective Physiological Gating Stream）实现高频结构先导与生理门控；② 高效空间处理组 ESPG 结合空间门控和通道注意，显著提升热图细节恢复；③ 多目标损失函数（重建、CWSI、蒸馏、门控）实现重建质量与诊断性能的协同优化。 使用的技术主要有：CBAM、MSDB、ECA、Spatial Gating、Efficient Spatial Processing Group (ESPG)、多尺度特征提取、双目标学习（重建与 CWSI）以及 FP16 ONNX 推理；实现框架基于 PyTorch。 采用的实验数据集为 709 张多模态温室样本（80 树苗，4 种物种），包含高分辨率 RGB、热像、SAM2 canopy mask、湿/干参考点等信息。 与 SGNet、FDSR、RSAG、SUFT、DCTNet 等现有 SR 方法在同一数据集上对比，AgriTATSR 在诊断 F1‑score 上达到 84.03%（高于 GT 基线 82.40%），在 RTX 4080 上实现 203.98 FPS，在 Jetson Nano 4GB 上实现 3.61 FPS，参数 0.78 M，FLOPs 34.20 G，显著兼顾诊断性能与边缘部署效率。 局限性：① 仅在室内温室数据上验证，户外多环境下鲁棒性尚未评估；② 仅测试 4 倍放大，其他尺度未系统验证；③ 对光照变化和温度波动的适应性需要进一步研究；④ 需要更多物种与更大规模数据进行泛化测试。

---

## 352. The Curious Case of Character.Ai! Design Intent, Situated Use, and the Talking Machine: An HCI Perspective

**arXiv ID:** 2612.04575 | [PDF](https://arxiv.org/pdf/2612.04575v1)

**作者:** Shivam Shukla `[一作]` (University of California, Santa Cruz), Shivam Shukla `[通讯]` (University of California, Santa Cruz)

**通讯引用:** 527 | [OpenAlex ID](https://openalex.org/A5071869003)

**关键词:** `Human-Computer Interaction` `Text` `Tabular`

本文通过对 Character.AI 平台的设计意图、用户界面及实际使用情况进行深入分析，揭示了设计者意图、被嵌入的用户画像以及用户实际行为之间的三种张力，并从人机交互（HCI）的角度探讨了这些张力的影响与启示。 创新点在于将 HCI 视角与实际产品案例相结合，系统性地识别并命名了三种设计张力（目的与使用、被嵌入用户与互动邀请、设计者知识与设计选择），并提出了针对伴侣式 AI 的研究与实践的三条具体建议。 论文主要采用设计研究方法，包括文献综述、公司公开资料与技术报告的分析、用户访谈与日志数据的定量与定性分析，以及对相关诉讼案的案例研究。 数据来源包括对 1,131 名 Character.AI 用户的问卷调查、平台日志数据（如“Psychologist”角色的 78 万条消息）、公开的使用统计（例如每秒推理查询数）以及公开诉讼记录（如 Sewell Setzer III 案件）。 论文未进行典型算法或模型的性能比较，而是通过对比“声明用途”与“实际使用”的差异，量化了用户在情感支持与陪伴使用上的比例，显示大约 80% 的会话涉及情感支持，12% 以上的用户将陪伴视为主要用途。 局限性包括样本量相对有限（仅 1,131 名用户）、对平台内不同角色的深度分析不足、缺乏长期追踪数据以及对跨文化、跨年龄层使用者的普适性验证不足。

---

## 353. Noise Is Cheap, Truncation Is Not: Retraining-Free Compression and Edge Deployment of a Transformer-to-Gradient-Boosting Emergency Triage Model under a Non-Inferiority Rule

**arXiv ID:** 2612.04455 | [PDF](https://arxiv.org/pdf/2612.04455v1)

**作者:** Mohammed Berrajaa `[一作]` (Centrale Lille), Edouard Lansiaux `[通讯]`

**关键词:** `Machine Learning` `Classification` `Compression` `Computational Efficiency` `Transformer` `Text` `Tabular` `Biomedical Data` `Electronic Health Records` `Review/Survey Paper`

在不重新训练的前提下，评估了一款融合 FlauBERT 编码器与 XGBoost 树头的法国急诊分诊模型在不同压缩配置（动态 INT8、截断、剪枝、蒸馏等）下的决策质量与运行成本，并制定了预设的非劣性检验规则；随后在 Grid'5000 真实硬件上测量延迟、吞吐、能耗，并对系统整体的部署实践进行 PRISMA 2020 综述。 ① 提出了基于配对 bootstrap 的预设非劣性边际决策程序，解决了压缩与临床效能兼容的阈值设定问题；② 在 Transformer‑to‑Tree 体系中系统分析了噪声（量化）与信息丢失（截断）对决策的不同影响；③ 在单机 Edge 环境下实现了完整的能耗、吞吐、延迟测量，为临床设备化部署提供了实证基准；④ 通过系统综述揭示了 Edge‑ML 文献在成本、隐私与安全度量方面的盲区。 技术上使用了 FlauBERT-base（138M 参数）+ XGBoost 200 棵树（≤6 层）模型；压缩技术包括动态 INT8 量化、长度截断、padding bucket、模拟 INT4、结构化剪枝、表示蒸馏；评估采用配对 bootstrap 95% 上限、联合三项指标（加权 κ、macro‑F1、MAE）的非劣性检验；系统测量基于 Grid'5000 节点的 wattmeter、cgroup 资源限制与吞吐测试；综述采用 PRISMA 2020 规范完成。 主要数据集为 CHU de Lille 急诊科 2018–2023 年的 340,536 例访问（含 10 项结构化变量与 Chief Complaint 文本）。训练/验证/测试划分为 70%/15%/15%。评估样本选取 400 例（按级别顺序），与两位资深医师达成的 consensus 作为参考标签；蒸馏训练使用 800 例不含标签的投诉文本。 通过对 400 例的配对比较，使用二次加权 κ、macro‑F1 与 MAE 的非劣性检验（δ=0.05）判定六种配置可接受。C4（INT8+padding bucket）在保持 κ 变动 <0.011、flip 仅 6/400 的前提下，将推理延迟从 1032 ms 减至 34 ms（≈30×）、能耗降至 1/3，吞吐提升至 21 req/s；C3/C4 的延迟约 69 ms；C6（模拟 INT4）亦通过非劣性检验；C5、C7–C9 被拒绝。吞吐在 4 线程、4 核资源下可达 20–27 req/s，吞吐量与资源缩减呈明显提升。 限制包括：① 仅评估单一 Transformer‑Tree 架构，未涉及其他模型；② 未进行重训练、隐私攻击或网络故障测试；③ 仅在 CPU 环境下测量，缺乏 ARM/加速器实验；④ 样本量 400 对罕见级别（1 级）统计不稳；⑤ 评估集来自单院，标签与训练规则不完全一致；⑥ 仅预设的压缩链 C1–C4 控制多重性，其余配置为探索性；⑦ 模拟 INT4 的速度并非真实实现；⑧ 系统综述受限于可查询来源和期刊质量筛选。

---

## 354. Multivariate Time Series Causal Foundation Model with In-Context Learning

**arXiv ID:** 2612.05159 | [PDF](https://arxiv.org/pdf/2612.05159v1)

**作者:** Mehmet Yigit Balik `[一作]` (Aalto University), Harri Lähdesmäki `[通讯]` (Aalto University)

**关键词:** `Machine Learning` `Transformer` `Supervised Fine-Tuning` `Time Series` `Sequential` `Biomedical Data` `Electronic Health Records`

提出一种多变量时间序列因果基础模型MTS‑CFM，能够在一次前向传播中预测计划治疗序列下系统所有变量（包括结果和协变量）的多步未来； 创新点在于将先验生成的时间结构因果模型与无梯度更新的Transformer结合，实现对多变量因果预测的in‑context学习，并支持任意维度、任意长度的协变量与治疗计划； 使用Transformer架构，包含时间、变量和样本轴的注意力；先验为从随机时间结构因果模型（含显式治疗分配）生成的合成轨迹；训练时采用负对数似然加Huber和hinge正则； 在四个模拟/真实领域评估：癌症肿瘤生长、HIV治疗、Warfarin PK/PD以及MIMIC‑III重症监护； 与七个基线（MSM、RMSN、G‑Net、CRN、Causal Transformer、G‑Transformer、CausalLongPFN）比较，MTS‑CFM在大多数域的一步和五步预测均达到或超过基线，并在协变量预测和分布校准方面表现最佳； 局限在于依赖先验与目标数据的匹配，无法处理更大系统、连续剂量、未观测的时间变化混杂，且对齐起始时间及缺失值需预处理，且只给出边缘预测，无法生成联合轨迹。

---

## 355. EgoArt: Learning 3D Articulation Affordances from Egocentric Human Interaction Videos

**arXiv ID:** 2612.04728 | [PDF](https://arxiv.org/pdf/2612.04728v1)

**作者:** Andrew Sangwoo Ye `[一作]` (ETH Zürich), Taein Kwon `[通讯]` (University of Oxford)

**关键词:** `Robotics` `Pose Estimation` `Object Detection` `Transformer` `Image` `Video` `Multimodality`

提出一个指令条件的模型，能够在单张 RGB 图像中定位可操作部件，并预测其完整的 3D 关节属性（mask、交互点、运动类型、轴、铰链、运动范围），通过解析轨迹生成器生成交互轨迹，实现 3D 关节的学习与预测。 创新点包括：① 用解析轨迹生成器将 3D 关节参数映射为轨迹，从而让 2D 人体手轨可直接监督 3D 关节；② 设计闭式 3D 损失，无需采样或运动范围标签；③ 统一使用 2D 手轨与 3D 关节参数的监督框架；④ 结合冻结的 DINOv3 视觉‑语言编码器与语言条件的预测头。 使用技术包括：冻结的 DINOv3 ViT‑L/16 视觉‑文本编码器、金字塔适配器、文本门控特征金字塔、Transformer 解码器；预测头由动态核投影、密集投票和部件池化 MLP 组成；解析轨迹生成器和闭式 3D 损失；通过 2D 手轨投影实现监督。 训练使用 SceneFun3D（3D 注解）、HOI4D、EPIC‑KITCHENS、ARCTIC 等 egocentric 视频数据；在 3D 数据上联合 2D 视频进行多源训练。 与 OPDFormer、MOPD、USDNet、A3VLM、3DOI 等基线在 SceneFun3D 测试集对比，轴误差从 19.2° 降至 16.5°，mask IoU 与 MAO 维持或提升；在人类视频评测中，交互点与轨迹终点误差显著降低；联合训练后，3D 轴误差略降，2D 视频评测显著提升。 局限性包括：短轨迹和仅 2D 监督的对象仍难以精准预测；缺乏更强的几何约束和不确定性估计；相机运动补偿不完善；未覆盖多步连锁关节交互；模型规模大，推理对硬件要求较高。

---

## 356. Chain-of-Multimodal-Thought: Interleaved Textual and Latent Visual Reasoning

**arXiv ID:** 2612.04778 | [PDF](https://arxiv.org/pdf/2612.04778v1)

**作者:** Bomin Wei `[一作]` (University Of California Los Angeles), XuDong Wang `[通讯]` (Duke University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Chain-of-Thought` `Reinforcement Learning` `Image` `Text` `Multimodality` `Benchmark`

提出了一种新的多模态推理框架Chain-of-Multimodal-Thought（CoMT），在同一推理链中交错使用自由文本与连续视觉思考（视觉token），以同时提升视觉感知与文本推理； 创新点在于将视觉token与文本token同步交互、在监督预热阶段利用冻结视觉专家对视觉token进行对齐、并在强化学习阶段通过视觉奖励与token级优势奖励来鼓励模型生成高质量视觉token，同时保留文本推理的强大能力； 技术包括：视觉token生成与对齐（DINOv2、Depth Anything V2、SAM专家监督）、注意力瓶颈机制（强制文本仅通过视觉token获取图像信息）、强化学习（序列级奖励、token级优势、on‑policy distillation）以及多模态推理链的自回归生成； 使用了多模态基准共16个数据集，涵盖感知中心（如PerceptionBench、CV‑Bench 2D/3D、RealWorldQA等）与推理中心（如MMMU、MathVista、MMStar等）； 与基线（基模型、文本级CoT、CoVT、Vero）比较，CoMT在感知中心平均提高2.0分、在所有16个基准中平均提高4.8分，整体最优； 局限性包括：仍需大量训练资源（RL阶段耗时、GPU资源），对视觉token的质量依赖专家监督，且在极高分辨率或复杂场景下对小物体的定位仍可能受限。

---

## 357. CSA: Training-Free Test-Time Adaptation via Correlation Space Transformation

**arXiv ID:** 2612.04958 | [PDF](https://arxiv.org/pdf/2612.04958v1)

**作者:** Chenhao Ding `[一作]` (University of Tokyo), Lixin Xiu `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Point Cloud` `Multimodality`

提出一种训练‑free的测试时自适应方法CSA，通过正则化CCA学习视觉与文本的联合语义空间，改进跨模态对齐。 在不更新参数的前提下，利用类别匹配的视觉文本原型通过正则化CCA构建共享空间，并使用一致性感知门控融合联合预测，显著提升跨域性能。 正则化CCA、类别匹配原型统计、缓存增强的CLIP预测、一致性门控机制以及可解释的跨模态子空间投影。 ImageNet及其四个OOD变体（ImageNet‑A、V2、R、Sketch），十个跨数据集分类数据集（Aircraft、Caltech101、Cars、DTD、Flowers102、Food101、Pets、SUN397、EuroSAT、UCF101），以及点云分类的ModelNet‑C与ScanObjectNN‑C。 与多种零样本、提示学习、优化型和训练‑free TTA方法对比，CSA在交叉数据集上平均精度72.0%，在OOD上平均66.05%，均超过现有最优方法，且推理速度快、内存占用低。 目前仅在判别型视觉‑语言模型上验证，未扩展到大型多模态语言模型或更广泛的多模态任务。

---

## 358. The Edge of Stability Modifies Non-Euclidean Mirror Descent Geometries

**arXiv ID:** 2612.04880 | [PDF](https://arxiv.org/pdf/2612.04880v1)

**作者:** Salah R. Chikhi `[一作]` `[通讯]` (University of Oxford), Salah R. Chikhi (University of Oxford)

**关键词:** `Machine Learning` `Optimization` `Convolutional Neural Network` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image`

探讨大步长下镜像梯度下降的边界稳定性（EoS），并提出对应的中心流模型，说明EoS振荡如何同时影响目标函数与优化几何。 创新点在于：①引入了适用于镜像梯度的通用尖锐度定义；②推导出在EoS下既改写损失又改写镜像几何的中心流方程；③揭示振荡对可分镜像映射的坐标学习率的衰减或放大效应。 采用镜像梯度下降的离散动力学、Bregman距离、尖锐度分析、局部平均（中心流）近似、协方差补充条件与半正定补充问题求解。 实验基于常见的深度网络（MLP、CNN）在CIFAR‑10上的训练，使用MSE或交叉熵损失。 将离散镜像梯度下降的轨迹与中心流预测进行对比，发现中心流能准确跟踪训练损失和通用尖锐度的慢速演化，表现优于传统梯度下降的中心流在非欧几里得几何下的预测。 局限性在于：中心流仅为经验性近似，缺乏严格的误差分析；协方差求解需要解半正定补充问题，计算复杂；实验范围有限，未探讨不同网络、任务和更大规模数据集的泛化与收敛性质。

---

## 359. Verification by design for AI-generated scientific software: a controlled experiment

**arXiv ID:** 2612.04471 | [PDF](https://arxiv.org/pdf/2612.04471v1)

**作者:** Cristiano Malica `[一作]` (University of Bremen), Cristiano Malica `[通讯]` (University of Bremen)

**通讯引用:** 301 | [OpenAlex ID](https://openalex.org/A5115004128)

**关键词:** `Software Engineering` `AI Code Assistant` `Physics Related` `Large Language Model` `Agentic AI` `Prompt Engineering`

利用AI编码代理在冻结的规范下生成并验证一个完整的第一性原理弹性常数工作流，覆盖所有晶体对称性，并通过多层独立检查实现结果的可靠性。 创新点在于：① 在代码生成前冻结接受标准，显式暴露规范漂移；② 同时实现并比较两种独立弹性张量公式（应力-应变与能量曲率）；③ 将外部实现与内部工作流作为第三条独立验证；④ 通过系统故障注入与收敛扫描揭示验证层的盲点；⑤ 总结出十条验证与认证经验，为AI驱动科研软件提供分层、可扩展的验证协议。 技术包括：AI语言模型驱动的代码生成、Python/AIIDA框架的工作流管理、Quantum ESPRESSO 7.2的第一性原理计算、spglib、NumPy/Scipy进行数值拟合与对称投影、pytest进行单元测试与故障注入、Git版本控制与完整计算记录。 数据集主要是四种晶体（Si、TiO2 rutile、Al2O3（corundum）以及hcp Be）以及对应的平面波截断、k点网格与占据设置，所有计算共享相同的SSSP PBE/PBEsol赝势。 比较方法包括：① 内部两种公式的张量差异（≤5%阈值）；② 对比外部实现得到的张量（平均偏差≈0.8%）；③ 对收敛扫描的偏差分析（在未收敛时两公式的差异可显著增大）；④ 在金属Be的不同k点网格下评估收敛性与实现一致性。整体性能显示，冻结规范下生成的工作流在数值上与外部实现高度一致，验证层能够捕获大部分错误，单元测试与故障注入揭示了盲点。 限制包括：① 仍需手动设置收敛参数；② 两公式在未收敛时可能同样偏离真实值，导致验证通过但结果不可靠；③ 仅覆盖弹性常数的验证，其他物理量的验证需要扩展；④ 仅使用了PBE/PBEsol赝势，其他功能或材料体系可能需重新验证；⑤ AI代理的行为受指令开放度影响，可能产生解释歧义。

---

## 360. Zero-Shot and Few-Shot Detection of Parkinson's Disease from Hand-Drawn Wave and Spiral Patterns Using CLIP

**arXiv ID:** 2612.05241 | [PDF](https://arxiv.org/pdf/2612.05241v1)

**作者:** Md Ismiel Hossen Abir `[一作]`, Chong Peng Lean `[通讯]` (Universiti Tun Abdul Razak)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Biomedical Data`

在零样本和少样本情境下，使用CLIP模型对手绘波形和螺旋图案进行帕金森病检测。 将跨模态预训练模型CLIP用于医疗图像的零/少样本分类，并设计三种不同提示策略（视觉描述、临床评估、专家神经学家）以提升诊断效果。 采用CLIP ViT‑B/32多模态模型、提示工程和少样本学习（1,3,5,10,15例），并使用准确率、F1、AUC‑ROC、Kappa、MCC、ECE等指标进行评估。 使用公开的手绘波形和螺旋绘图数据集，共计72张训练图（36正例/36负例）和30张测试图（15正例/15负例）。 通过比较零样本的三种提示策略与不同shot数量的少样本学习，发现零样本波形最高准确率为74%，螺旋67%；少样本10‑shot波形73%，螺旋79%；少样本显著提升F1、AUC、Kappa等指标，并在统计检验中表现出显著性（p<0.001）。 局限性包括数据量有限（仅102张/图案）、未对CLIP进行微调、仅使用单一CLIP模型、参考图像随机抽取，缺乏跨设备或跨机构的验证。

---

## 361. LeanHardware: Bringing Formal Assurance to Vibe Hardware Development from Intent to RTL via Lean 4

**arXiv ID:** 2612.05355 | [PDF](https://arxiv.org/pdf/2612.05355v1)

**作者:** Wenji Fang `[一作]` (Hong Kong University of Science and Technology), Zhiyao Xie `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Hardware Architecture` `Large Language Model` `Text` `Benchmark`

本文提出了一种基于 Lean 4 的两阶段框架，将自然语言设计意图通过执行驱动的澄清和 LLM 生成的 RTL，最终通过代理式定理证明实现对齐与形式化验证； 创新点在于：①将规范澄清与 RTL 生成与形式化证明统一在 Lean 4 之上；②利用 LLM 生成多种可执行模型并通过执行诊断产生针对性澄清问题；③在 RTL 生成后使用可解释的 LeanRTL 表示和确定性翻译，直接构造无界细化证明； 使用技术包括：大型语言模型（GPT‑5.6‑sol）进行模型与问题生成；Lean 4 作为交互式定理证明器；可执行规范模型与 Verilog 翻译器；代理式定理证明（Invariant/Refinement 关系自动构造）；实验与模拟工具（Cadence Jasper SEC）验证等； 实验数据集涵盖四大 RTL 生成基准：VerilogEval、RTLLM、CVDP 与 ChipBench，共 329 设计；对每个基准提供原始和澄清后的规范，使用官方参考 RTL 进行澄清和评估； 与传统 LLM 生成、FormalRTL、CktFormalizer、单 shot SOTA 等方法对比，本文在 VerilogEval、RTLLM、CVDP、ChipBench 的功能正确率分别达到 98%、98%、94%、91%；细化证明覆盖率为 79%（周期级）和 92%（事务级）；Ablation 实验表明澄清与形式化对提升准确率及证明覆盖率至关重要； 局限性包括：①第二阶段证明与运行时间显著高于直接 RTL 生成；②澄清阶段依赖人工（或参考 RTL）反馈，缺乏完全自动化；③部分设计仍无法完成细化证明（约 21% 未覆盖）；④依赖 LLM 质量与推理能力，强 LLM 时优势有限；

---

## 362. Models, but Not Humans, Show a Hand Bias in Gaze Target Estimation

**arXiv ID:** 2612.04780 | [PDF](https://arxiv.org/pdf/2612.04780v1)

**作者:** Srijita Karmakar `[一作]` (University of California Santa Barbara), Miguel P. Eckstein `[通讯]` (University of California Santa Barbara)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Vision Language Model` `Image`

研究了视觉模型在估计人眼凝视目标时的偏差，发现多数模型错误地把人手当作凝视目标，远高于人类观察者的误差率。 提出了新的对照实验方法（Gaze Winograd Images）和手部偏差评估指标，揭示了模型利用手部位置或手部内容作为快捷方式的现象，并证明该偏差并非由手部位置先验造成。 使用多种专用凝视目标估计网络（Gaze‑LLE、ViTGaze、Sharingan 等）以及通用视觉‑语言模型（Qwen3‑VL‑8B、InternVL3‑8B），并通过图像操作（擦除、移动、替换手部）对模型输出进行对照实验。 核心数据集是自制的 GWI（52 张手部与目标分离的照片）以及超过 5,600 张经过对照编辑的图片；此外还用公开的 GazeFollow 基准进行性能评估。 与人类观察者（225 名）和基准数据（GazeFollow）比较，模型在 GWI 上手部预测率最高可达 63%，人类仅 0.7%；在 GazeFollow 上模型与人类接近（L2 0.045），但该基准并不能揭示手部偏差。 局限性包括 GWI 规模较小、仅包含单一人物与室内场景、缺乏对不同性别、年龄、姿态的泛化验证；对手部偏差的干预只在两种架构上验证，未覆盖所有模型。

---

## 363. When Does Fine-Tuning Overtake Prompting? An Accuracy and Cost Analysis of Small Language Models on Narrow Tasks

**arXiv ID:** 2612.05231 | [PDF](https://arxiv.org/pdf/2612.05231v1)

**作者:** Urs Spiegelhalter `[一作]` (University of Freiburg), Frank Hutter `[通讯]` (University of Freiburg)

**关键词:** `Machine Learning` `AI Code Assistant` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Supervised Fine-Tuning` `Text`

对比了三种小模型（≤4B）在17项窄任务上的适配方法：in-context learning（ICL）、参数高效微调LoRA以及自动提示优化GEPA。 首次在匹配条件下对ICL、LoRA与GEPA进行统一比较，揭示ICL在25–50个样本后饱和、LoRA持续提升并在≈50样本时超过ICL，且LoRA在成本-准确性上往往是最优。 使用Qwen3系列模型（0.6B、1.7B、4B）、LoRA（rank 64）+27配置HPO、ICL三种示例选择策略（All‑samples、CV‑greedy、RAG）和GEPA提示优化，结合vLLM部署、前缀缓存及GPU时钟计量。 利用17项窄任务的数据集（7类，覆盖函数调用、分类、文本抽取/修改、格式化、代码生成、PII脱敏），每项都有300条固定测试集，训练池≥1,000条样本，其中多数为合成。 在5–200样本预算内评估四种方法，ICL在25–50样本后基本不再提升；LoRA在整个预算范围内持续提升，约在50样本时跨越ICL；GEPA在本配置下表现不佳；在不同部署量（1K–100K）下，LoRA在超过约50样本后往往成为成本与准确性最优点。 局限性包括：仅使用Qwen3家族；任务大多为无标签噪声的合成样本；对比预算不完全匹配（LoRA HPO耗时大）；仅评估单任务单用户部署；对PII脱敏等敏感任务缺乏真实性验证；并未探究更大规模模型或更深层次的任务多样性。

---

## 364. Online Planning for Continuous Robust POMDPs with Formal Guarantees

**arXiv ID:** 2612.05173 | [PDF](https://arxiv.org/pdf/2612.05173v1)

**作者:** Elad Caduri Kalif `[一作]` (Technion - Israel Institute of Technology), Vadim Indelman `[通讯]` (Technion - Israel Institute of Technology)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Sequential`

提出了第一个针对连续空间鲁棒POMDP的在线规划器，能够在不完美模型下对决策过程进行最坏情况优化，并提供理论保证。 创新点在于将不可计算的鲁棒贝叶斯转移不确定集合用Wasserstein球近似，构建鲁棒粒子贝叶斯MDP；通过双重优化、粒子逼近以及在线Wasserstein-RSS算法实现可计算的鲁棒在线规划，并给出PAC误差上界。 采用的技术包括鲁棒贝叶斯MDP框架、球形不确定集（Wasserstein球）与其对偶形式、粒子贝叶斯MDP、稀疏采样（RSS）扩展为Wasserstein-RSS、PAC分析与理论误差上界。 实验使用六个经典POMDP基准：SafetyAnt、LaserTag、SubHunt、FrozenLake、CliffWalking和Racetrack，覆盖连续/离散状态、连续/离散观测。 与Oracle Sparse Sampling（真模型推断）和Nominal Sparse Sampling（假模型推断）进行对比；在强/极端模型不匹配情形下，W-RSS在大多数环境中取得更高的平均折扣回报，甚至在某些设置下逼近或超越Oracle；性能评估通过1000条随机种子下的平均折扣回报及95%置信区间完成。 主要局限：假设模型误差满足矩形Wasserstein球（即对状态-动作-时间独立的误差界），难以捕捉耦合的真实动力学；推断仍使用假模型，未提供鲁棒推断方案，且鲁棒推断是一个未解决的关键挑战。

---

## 365. SARe++: Appearance-Aware 3D Fragment Reassembly with Online Diffusion Reinforcement

**arXiv ID:** 2612.05199 | [PDF](https://arxiv.org/pdf/2612.05199v1)

**作者:** Hanze Jia `[一作]` (Zhejiang University), Yawei Luo `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Transformer` `Diffusion model` `Rectified Flow` `Auto Encoder` `Reinforcement Learning` `Mesh` `Image`

提出 SARe++ 框架，通过几何保留纹理增广、查询对齐几何-纹理条件化以及装配强化微调，实现了 3D 破碎片段的表面外观感知与装配质量反馈相结合的重组方法。 核心创新在于（1）几何保留纹理增广管线，使得大规模无纹理数据也能获得一致的表面颜色；（2）查询对齐的几何‑纹理融合机制，将纹理信息与局部几何特征在同一表面查询点上进行对齐融合；（3）基于装配级奖励的前向强化微调（RRF），把完整装配的质量反馈直接融入生成器，消除训练目标与最终装配质量的错配。 技术主要包括：基于 DiT 的 rectified‑flow 生成器、几何与纹理 VAE 编码器、查询对齐条件化模块、纹理增广与烘焙流程、以及装配强化微调（RRF）中的组内奖励归一化和参考正则化。 使用了多种公开破碎片数据集：Breaking Bad（Everyday、Artifact）、Fantastic Breaks、FRACTURA、OmniObject3D、RePAIR，并对前四者通过几何保留纹理增广生成了对应的 RGB 纹理。 与 SARe、GARF、RPF、E‑M3RF 等基线进行对比，SARe‑Tex 在四个数据集上均提升了 Pose RMSE、CD 与 PA 指标；RRF 在 SARe、GARF、RPF 等不同流式生成器上也显著提升性能；完整 SARe‑Tex+RRF 在多数指标上均实现了最优表现。 主要局限包括：纹理增广可能产生视角不一致或离散的表面颜色，导致纹理信号不稳定；对极度磨损或缺失纹理的真实扫描碎片（如 RePAIR）仍难以获得可靠匹配；并且 RRF 对奖励设计与缺失片段的处理仍有改进空间。

---

## 366. Residual-Guided Model Selection for Terminal-Based Coding Agents

**arXiv ID:** 2612.04727 | [PDF](https://arxiv.org/pdf/2612.04727v1)

**作者:** Chang Zhou `[一作]` (University of Wisconsin--Madison), Qian Zhang `[通讯]` (University of California, Riverside)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Mixture of Experts` `Text`

提出 ARFA 机制，在每次命令执行前记录期望，执行后通过残差比较期望与观察来选择下一个模型。 创新点在于利用执行残差（期望与实际结果的差异）作为路由信号，使模型切换更具信息性，并能在保持任务成功率的同时显著降低耗时。 使用语言模型多模型路由、执行残差计算、期望完整度门、阈值控制的路由决策，以及可选的结构化状态传递。 数据集为 InterCode NL2Bash，共 200 条任务，保留 100 条任务用于路由评估；其余 100 条用于开发、验证。 通过与始终使用慢模型、始终使用快模型、学习的观察路由、期望门控制、匹配随机路由等六种基线进行对比；在 Gemma 12B/4B 组合上，ARFA 成功 37/28，平均耗时降低 21.5%；在 Qwen 7B/14B 组合上，成功 42/41，平均耗时降低 14.4%；整体上实现了更高的任务成功率和更低的资源使用。 局限性包括：仅在 InterCode 任务上验证；期望记录产生的额外成本未单独测量；未评估长序列任务或不同工具接口；未考察私有推理信息的传递；统计结果未进行多重比较校正；离线标签的可靠性有限。

---

## 367. Intelligence as a Resource

**arXiv ID:** 2612.04545 | [PDF](https://arxiv.org/pdf/2612.04545v1)

**作者:** Sebastien Krier `[一作]` `[通讯]` (Google DeepMind), Sebastien Krier (Google DeepMind)

**关键词:** `Artificial Intelligence` `Agentic AI`

提出并阐述了 CAIS（Comprehensive AI Services）这一新型 AI 本体论，强调将 AI 视为可组合的服务资源而非单一智能体，并批判传统 singleton 和人类化比喻，提出以模块化、分权、制度工程为基础的治理和安全框架。 创新点在于：① 将 Drexler 与 Miller 的 Agoric 思想与 AI 安全、治理相结合，形成一种基于资源而非实体的 AI 本体；② 将传统的“工具箱式”代理、分权与 AI 服务相结合，重新定义递归自我改进为技术改进过程；③ 把 Instrumental Convergence 视为代理-委托问题而非不可避免的“驱动”，并提出系统层面的控制与分权。 主要使用的技术为：软件工程中的模块化、隔离、权限最小化（POLA）、多代理系统、工具调用、提示/语言模型包装、可审计的 harness 结构；在理论上借鉴了决策理论、主从关系、机构经济学与控制论。 未使用专门的数据集，论文以案例（HuggingFace 事件、Moltbook 事件等）和现有公开研究为论证依据；主要引用现有模型和系统示例（Claude、Google Antigravity、Mosaic 等）。 由于本研究为概念性框架，未进行实验对比。作者通过对比现有 singleton 叙事与 CAIS 框架，指出后者在安全、治理和经济可行性方面更具可操作性，但缺乏量化性能指标。 限制包括：① 框架仍缺乏大规模实证验证，难以评估在不同规模与场景下的有效性；② 过度依赖现有多代理与隔离技术，实际部署可能面临技术复杂度与协同成本；③ 对“自我改进”是否真正分离出的细节仍有争议；④ 可能忽略某些特殊安全风险（如跨域攻击、隐私泄露）需要进一步研究。

---

## 368. Multi-Object Vector Sketch Animation via Occlusion Resolution and Motion Planning Choreography

**arXiv ID:** 2612.05301 | [PDF](https://arxiv.org/pdf/2612.05301v1)

**作者:** Hien Trinh `[一作]` (University of Science), Trung-Nghia Le `[通讯]` (University of Science)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Score-based Model` `Retrieval-Augmented Generation` `Image` `Video` `Text` `Multimodality`

提出 OmniScribble，一种全自动的多对象矢量草图动画框架，能够恢复遮挡几何并稳定基于分数蒸馏采样（SDS）的向量运动。 创新点在于：①采用 VLM 基于网格的空间推理实现可靠的对象定位；②设计遮挡感知重建模块先恢复缺失几何；③通过混合 Bernstein‑Fourier 参数化与加速正则化来稳定 SDS 优化，实现时间连贯的运动。 技术包括：Gemini 3.5 Flash 与 Gemma‑4‑12B 语言模型进行场景拆解与运动规划；SAM 做掩模分割；SDXL Inpainting 与 DiffVG 完成遮挡补全与向量化；ModelScope T2V 作为 SDS 先验；参考漂移惩罚、混合轨迹表示与加速正则化的运动优化。 使用了 120 张多对象矢量草图，包含 60 张 MoSketch 基准图和 60 张新收集的复杂交互/遮挡图；此外利用公开的 Sketch-to-Video 与 T2V 评价基准。 与 Live‑Sketch、GroupSketch、MoSketch 等基准方法以及多种图像转视频方法进行对比，OmniScribble 在 T2V Alignment、S2V Consistency、Motion Smoothness 等指标均优于或匹配现有方法，且在 40 人对比实验中在运动自然性、时间平滑度、字幕对齐和草图形状保真度四个维度显著获得更高的用户偏好率。 局限包括：对极其抽象或歧义草图的 VLM 定位可能失效；关键帧轨迹的误差在优化中难以完全纠正；对高度关节化或接触丰富运动的表达仍有限；以及在大幅平移/旋转时仍可能出现轻微几何失真。

---

## 369. DNFs and d-Ds are Superpolynomially Separated

**arXiv ID:** 2612.05167 | [PDF](https://arxiv.org/pdf/2612.05167v1)

**作者:** Timothy van Bremen `[一作]` (Nanyang Technological University), Yash Pote `[通讯]` (National University of Singapore)

**关键词:** `Computational Complexity`

证明了DNF与d-D之间存在超多项式的大小分离，并进一步证明CNF与d-D也存在超多项式分离。 创新点在于将算术电路对永久函数的超多项式下界迁移到知识编译的布尔电路层面，得到无条件的规模分离。 采用R_n矩阵函数构造、重量约束的d-D扩展、以及将布尔d-D翻译为算术电路的技术来完成证明。 未使用任何数据集，论文完全基于理论证明。 通过与永久函数已知下界对比，证明了所有相关succinctness比较均为无条件成立，显示了该方法在理论层面的高性能。 限制在于仅适用于理论模型，未提供实现或实验验证，且对其他编译语言的分离关系仍有未解的空白。

---

## 370. EasySwitch: Flexible Reference Switching for Long-Horizon Consistent Streaming Avatars

**arXiv ID:** 2612.05000 | [PDF](https://arxiv.org/pdf/2612.05000v1)

**作者:** Guangyuan Li `[一作]` (Zhejiang University), Shuicheng Yan `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Auto Encoder` `Large Language Model` `Knowledge Distillation` `Supervised Fine-Tuning` `Video` `Image` `Text` `Benchmark`

研发了一种名为 EasySwitch 的流式头像生成框架，能够在长时序视频中支持对参考主体的切换与再次出现，并保持头像与背景的一致性。 核心创新点是将持久引用存储与内容依赖使用解耦：通过 Persistent Reference Memory 持久保留引用特征，利用 Content‑Adaptive Reference Modulator 对其进行内容自适应融合；并提出教师引导端点蒸馏方法，使模型在有限步数的流式生成中保持高质量。 采用 Qwen 与 VAE 对引用图像进行语义与局部外观编码；使用 H3 DiT 作为生成骨干；引入门控注意力与头级增益实现参考特征的可控注入；使用端点蒸馏监督学习，配合软掩码与基准保持损失。 训练数据使用 AnchorCrafter‑400；评估数据集包括 HOIVG‑Bench、AnchorCrafter‑test 以及作者构造的 EasySwitch‑bench；所有实验均在高分辨率（768×1376）下进行。 与 AnchorCrafter、TaoMate‑R1、FastH3 Omni、JoyAI‑Video‑Edit、LiveAvatar、MiniMax‑H3 Ref2VA 等现有方法进行对比，EasySwitch 在参考一致性、头像相似度、文本对齐及视频质量（CLIP、DINO、AES、IQA 等指标）上均优于基线，特别是在长时序切换与重访场景中表现显著提升。 局限性包括：需要预先注册引用 ID，难以即时处理新出现的对象；Persistent Reference Memory 的容量在极长序列中可能受限；在极低延迟或复杂口音/多模态交互场景下，模型仍可能出现细节漂移或生成不稳定。

---

## 371. LongMemOS: Zero-LLM-Write Deterministic Long-Term Memory for Enterprise AI Agents

**arXiv ID:** 2612.04831 | [PDF](https://arxiv.org/pdf/2612.04831v1)

**作者:** Yi Wang `[一作]` `[通讯]` (Fidwell Technology Co., Ltd.), Yi Wang (Fidwell Technology Co., Ltd.)

**关键词:** `Artificial Intelligence` `Retrieval` `Safty and Privacy` `Computational Efficiency` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

提出了 LongMemOS，一款单可执行的、无 LLM 写入路径的企业级 AI 记忆操作系统； 创新点在于零 LLM 写入、零嵌入、加密不可变 UTF-8 追加日志、显式版本链与离线异步合并，及开放的 Unified Agent Memory Protocol (UAMP v0.2.0)； 核心技术包括 Rust 编写的加密 Append‑Only 存储、SHA‑256 验证、轻量级图索引、可插拔语义插件、离线版本链、企业级 Ed25519 许可域、以及多路径确定性检索； 使用了 LongMemEval (S & M)、LoCoMo、BEAM、PersonaMem‑v2 128k、MemoryAgentBench 等共计 10,957 条评测数据； 在统一引擎哈希下与所有 benchmark 直接对齐，性能表现为：LongMemEval‑S 95.40%、LongMemEval‑M 92.40%、LoCoMo Cat 1–4 92.86% (Cat 5 65.02%)、BEAM 71.22% 通过率、PersonaMem‑v2 75.92% 平均分（80.36% 通过率，65.42% ≥0.9）以及 MemoryAgentBench 微平均 75.92%（CR‑SH 91%、CR‑MH 10%、R@5 63.64%）；系统占用约 75 MB 常驻内存、195 MB 峰值，写入时零模型费用； 主要局限包括多跳冲突解决性能差（CR‑MH 仅 10%），对长文档摘要召回率仍低（F1 33%），以及在某些攻击性类别（LoCoMo Cat 5）中对抗性问题。

---

## 372. Your 3D Tracker Can Do Better Without Retraining

**arXiv ID:** 2612.04828 | [PDF](https://arxiv.org/pdf/2612.04828v1)

**作者:** Seokyeong Lee `[一作]` (KAIST AI), Seungryong Kim `[通讯]` (KAIST AI)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Depth Estimation` `Optimization` `Video` `Point Cloud`

对现有3D点跟踪器进行后期无训练的几何优化，降低深度漂移和轨迹抖动。 利用静态点与同一运动物体轨迹的几何冗余，实现训练无关的场景特定优化。 多源深度融合、基于RANSAC的tubelet拟合、静态世界锚定、二维重投影校正等技术。 TAP‑Vid‑3D（DriveTrack、ADT、PStudio）、HOT3D、DynPose‑100K等数据集。 与DELTAv2、TAPIP3D、CoTracker3+MegaSaM等基线对比，APD提升4–17点，显著优于单纯改进深度或训练。 对辅助深度/相机姿势误差敏感，无法处理严重几何错误；对已经很精准的追踪器提升有限。

---

## 373. Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights

**arXiv ID:** 2612.04520 | [PDF](https://arxiv.org/pdf/2612.04520v1)

**作者:** Mark Marosi `[一作]` `[通讯]` (Budapest University of Technology and Economics), Mark Marosi (Budapest University of Technology and Economics)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Transformer` `Mixture of Experts` `Text`

本文提出了 Dominant‑Beacon Orthogonal Preemption（DBOP）技术，利用零梯度编译方法在稀疏 Mixture‑of‑Experts（MoE）模型的冷专家中嵌入多层确定性与连续的程序，而不改动任何张量形状、参数总量或词表矩阵；通过“正交信标”实现触发后路由预置，能够在不同 MoE 体系结构中执行算术运算、量子模拟、梯度反向、细胞自动机、三维射线投射以及三图游戏引擎等复杂任务。 创新点在于：①首次在稀疏 MoE 上实现零梯度、闭式编译多层状态化连续程序；②使用正交信标与闭式门控 MLP 原语（阈值门、精确平方、双线性乘法）构造可验证的多层电路；③通过保留所有注意力层和共享专家实现参数空间隔离，使得编译后模型与原始模型在结构与词表上完全一致。 技术包括：闭式门控 MLP 原语（两神经阈值门、精确平方、四神经双线性乘法）、正交信标路由预置、零梯度编辑、残差子空间隔离、无旋转键/值传输、层归一化与特征子空间正交化，以及多任务并行编译。 使用的数据集主要有 WikiText‑2 作为校准和评估集，FineWeb‑Edu 作为未屏蔽的 Web 文本进行 perplexity 评估，以及 MMLU、ARC‑Challenge、HellaSwag、WinoGrande、GSM8K 等五个能力基准。 在 Qwen3.6‑35B‑A3B 和 Gemma‑4‑26B‑A4B 两个稀疏 MoE 架构上，编译的模型在校准语料上的 perplexity 变动 ≤0.05%，在所有五个基准上的能力差异均落在 ±0.4% 以内，且在零梯度情况下保持与原模型相同的词表 logits；相比之下，等量的密集模型（dense‑host）在相同任务下出现 2–15% 的性能下降。 局限性包括：①对自然语言触发器的鲁棒性较差，需要手工白化和负样本防护；②长时间自回归推理中出现误差累积，导致完整游戏或自动机轨迹误差；③在已知触发器的“全参数”微调攻击下，冷专家编译的后门可被快速消除；④对深层热专家嵌入的可检测性与实用性尚未完全评估；⑤缺乏对 MoE 架构的正式静态验证与安全证明。

---

## 374. Uncovering Collaborative Interaction Patterns in Multi-Actor Healthcare Simulation Using Heterogeneous Interaction Network Analysis

**arXiv ID:** 2612.05250 | [PDF](https://arxiv.org/pdf/2612.05250v1)

**作者:** Hanyu Su `[一作]` (University of Hong Kong), Shihui Feng `[通讯]` (University of Hong Kong)

**关键词:** `Social and Information Networks` `Graph Neural Network` `Audio` `Text` `Time Series`

本文利用多模态数据分析，探究护理学生在多演员沉浸式模拟任务中如何与不同角色互动，并通过HINA挖掘三种交互模式。 创新点在于将交互目标（患者、同伴、医生、亲属）视为不同实体，结合HINA构建异质网络，从而揭示细粒度的交互模式与任务绩效关联。 使用Heterogeneous Interaction Network Analysis (HINA) 进行异质网络建模和三层级聚类分析，并对交互行为进行自动化文本分类。 使用212名护理三年级学生在53组内完成的20-30分钟多演员模拟的音频、定位、行为日志数据。 通过聚类结果与团队绩效的卡方检验及置换检验比较，发现“临床聚焦”交互模式与高绩效相关，整体交互量最高但多样性不一定提高绩效。 局限包括仅分析口语交互、未考虑时间动态、单团队评估、缺乏多场景验证，导致对因果和普适性的解释受限。

---

## 375. When Small Tool-Using Agents Flag a Corrupted Result Yet Act On It:A Knowledge--Action Gap on Tabular and SQL Tools

**arXiv ID:** 2612.04866 | [PDF](https://arxiv.org/pdf/2612.04866v1)

**作者:** Yuze Gao `[一作]` (Independent Researcher), Yu Yuan `[通讯]` (Shanghai Maritime University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Tabular` `Text`

研究小型（≤8B）语言模型代理在使用工具时的知识-行动差距，即模型在识别工具返回错误结果后仍可能使用该结果。 提出了“ corrupted-tool-result harness ”的实验框架，系统评估模型在三种工具错误类型（fabricated_success、wrong_cell、plausible_stale）下的信任判断与实际行为差距，并通过线性探针验证该差距内部可编码。 使用精确二项检验（one‑sample exact‑binomial）检验条件接受率 A_cond 与阈值 δ=0.10 的差距，McNemar 检验、GLMM 处理模型规模与错误类型交互，线性探针在残差流上进行 AUROC 评估，独立 LLM 判别器校正解析器。 三类任务：DataBench 表格问答、Text‑to‑SQL 执行、GSM‑8K 算术工具，覆盖约 6073 条样本，按模型与错误类型划分。 比较方法：在 12 个模型×数据集单元上进行 Holm 校正后的一样本检验，发现 11/12 单元拒绝 A_cond≤0.10，条件接受率最高达 0.64；在规模扩展至 32B 时差距不消失且在表格与 SQL 上增大；线性探针 AUROC 高达 0.94‑0.96。 局限：差距仅在 DataBench 与 Text‑to‑SQL 上显著，GSM‑8K 上不显著；数据集间异质性极高（I²≈100%），无统一效应；解析器准确率差异，特别是行动解析器；部分顺序与表面形式等混杂效应仅在部分模型显现；探针仅相关性研究，缺乏因果或消融验证；仅测试了少数模型与任务，未覆盖更大规模或其他工具。

---

## 376. UA-WMP: Uncertainty-Aware World Models toward Robust Perceptive Legged Locomotion over Challenging Terrains

**arXiv ID:** 2612.04822 | [PDF](https://arxiv.org/pdf/2612.04822v1)

**作者:** Jimin Song `[一作]` (Jeonbuk National University), Sang Jun Lee `[通讯]` (Jeonbuk National University)

**关键词:** `Robotics` `Convolutional Neural Network` `Recurrent Neural Network` `Reinforcement Learning` `World Model` `Gaussian Splatting` `Image` `Video` `Mesh` `Point Cloud`

提出了UA-WMP框架，在视觉腿式机器人的世界模型中显式引入不确定性感知，用以改进步态控制。 创新点在于：①通过置信度头估计深度预测的不确定性；②利用后验‑前验KL差异衡量潜在状态的不确定性；③用置信度加权的时间聚合减少无效历史信息；④在奖励中加入风险‑速度惩罚，使策略对感知可靠性产生适应性。 采用RSSM作为世界模型，CNN+MLP提取深度与本体感知特征，PPO强化学习，置信度头学习空间不确定性，3D Gaussian Splatting 进行真实场景重建。 使用Isaac Lab中六种程序化地形（坡、楼梯、桥、爬坡、倾斜、爬行）以及从真实视频通过3DGS重建的楼梯场景作为实验数据集。 与教师/学生模型和WMP基线在六地形以及真实重建楼梯上进行对比；UA-WMP平均回报提升约5%，在倾斜和爬行地形的速度跟踪误差下降约50%，在重建楼梯场景中速度跟踪误差降低约30%。 局限性包括：仅在仿真环境验证，未在真实四足机器人上部署；不确定性估计主要基于深度预测，对多模态感知或更复杂环境的泛化能力有限。

---

## 377. CURE: Coupled User-Grouped Reinforcement Learning for Cross-Domain Recommendation with Non-Overlapping Users

**arXiv ID:** 2612.04785 | [PDF](https://arxiv.org/pdf/2612.04785v1)

**作者:** Hyeongjun Yun `[一作]` (SK Telecom), Chung Park `[通讯]` (SK Telecom)

**关键词:** `Information Retrieval` `Recommendation System` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

提出了一套基于大型语言模型的跨域推荐框架（ASP + CURE），解决非重叠用户场景下缺乏监督的问题。 创新点包括：① ASP 通过多代理LLM（生成、评分、Meta‑Judge）自动生成跨域伪监督并校验质量；② CURE 在用户层面将跨域与原域奖励进行联合归一化与自适应校准，从而抑制伪标签噪声并实现有效知识迁移；③ 理论分析证明用户级耦合能降低均值偏移，提高更新稳定性。 使用技术包括：大型语言模型（Gemma、Qwen）进行生成与推理；多代理LLM框架（ASP）；强化学习 GRPO + 用户级归一化与奖励校准；SFT + 自定义奖励（验证可落地性、格式化）。 实验数据集为 Amazon Reviews 五个服务域（Fashion、Clothing、Grocery、Health、CDs）和 MovieLens 32M；通过 ASP 生成跨域样本后进行离线训练与在线 A/B 测试。 与协同过滤与多种 LLM 基线（Rec‑SAVER、Rec‑R1、Intuitor 等）对比，CURE 在跨域 HR@1、HR@5、NDCG@5 以及原域 HR/NDCG 上均获得最高或第二高分；在线 A/B 测试中 CTR 提升 56%。 局限性包括：离线伪标签生成成本高且依赖多台大模型；跨域伪标签质量仍受限，极端非重叠场景下可能效果下降；在线推理时延和算力需求较高，尚未在真正工业规模、严苛隐私法规下完全验证。

---

## 378. Taming First-Order Gradients in Differentiable World Models for Agile Humanoid Control

**arXiv ID:** 2612.05318 | [PDF](https://arxiv.org/pdf/2612.05318v1)

**作者:** Han Yu `[一作]` (Humanoid Robotics (Shanghai) Co., Ltd.), Yubiao Ma `[通讯]` (Beijing Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Sequential` `Time Series`

本文研究了如何通过改进可微世界模型的反向传播（WM‑BPTT）来实现类人机器人在高动态敏捷动作中的精准控制。 创新点在于统一解决三类梯度失真：长时间路径梯度被截断与接触尖峰影响、终端价值导数缺失且与物理偏差，梯度支持分布失衡；提出了长周期中值截断、基于真实轨迹的分解终端价值、误差感知重置和优先化起始点的梯度保真框架，并辅以消失残差逆动力学先验。 使用的技术包括：H=48 的长回溯、梯度中值截断+余弦学习率退火；Sobolev梯度对齐与单步多任务 Critic；误差感知重置与优先采样；逆动力学残差先验；以及在一次训练循环中同步更新世界模型、策略、Critic 与 IDM。 实验数据集为 29-DoF Unitree G1 机器人，包含 440 种运动动作，其中 81 个为高动态敏捷子集。 与原始 WM‑BPTT baseline 在相同仿真环境下比较，使用 GPU‑小时、MPJPE‑L、EE 位移、身体旋转、关节角误差和奖励等指标。实验表明，在相同 GPU 时数下可实现 2.7–3.1 倍的收敛速度，23–34% 降低误差，6–8 倍减小方差，并在未见摩擦、负载和冲击下保持 15–25% 的误差优势。 局限性：评估仅在仿真环境中完成，单次更新成本提高 1.65 倍；未在真实硬件上验证；目前只验证了 Unitree G1 与现有动作库，未来需扩展至更多机器人、政策架构和物理扰动场景。

---

## 379. Quietus: Detecting False Finality in DMA Buffer Reclamation

**arXiv ID:** 2612.04862 | [PDF](https://arxiv.org/pdf/2612.04862v1)

**作者:** Samarth Narang `[一作]` (New York University), Brandon Reagen `[通讯]` (New York University)

**关键词:** `Operating Systems`

开发了QUIETUS框架，利用正式语义和已验证检查器检测设备驱动中因DMA缓冲区错误释放导致的“虚假最终性”错误； 提出了统一的“权威集合最终性”语义模型，并通过Lean验证了在包含排队描述符、完成回调和复制回写等多种操作时的缓冲区交接安全性； 结合Lean定理证明、静态驱动生命周期重建、模式搜索与手工建模技术，对驱动代码进行无侵入式检查，并通过硬件/仿真进行动态验证； 对157个Linux DMAengine客户端文件、4个Zephyr驱动以及835个Linux驱动文件进行扫描，构造了66个生命周期模型，发现29个驱动中的32个安全缺陷； 与Coccinelle、DMA-API debugger、DMARacer、KASAN等工具比较，分析时间约7秒（模式搜索）、70秒（生命周期重建）、10秒（Lean检查），发现32个真实缺陷，验证了工具的准确性和效能； 受限于源代码建模准确性，复杂驱动需手工建模；可能产生误报；仅覆盖已知DMA提供者的停止/映射合约；不替代硬件隔离，且未涵盖所有驱动。

---

## 380. RubricRobustness: Evaluating the Sensitivity of Rubrics-Based Benchmarks to Simple Perturbations

**arXiv ID:** 2612.05184 | [PDF](https://arxiv.org/pdf/2612.05184v1)

**作者:** Manasi Sharma `[一作]` (Scale AI), Bing Liu `[通讯]` (Scale AI)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Transformer` `Large Language Model` `Text` `Benchmark`

对基于rubric的LLM-as-a-judge评估框架进行系统的敏感度审计，利用三种简单的响应扰动（语义否定、随机删除、无关内容添加）评估其鲁棒性。 首次提出面向输出的语义扰动敏感度分析框架，并发现基准对无关内容添加的惩罚不足，而对语义否定具有高度敏感；同时提供开源工具实现这一审计。 使用大型语言模型（Gemini 3 Flash）生成扰动，利用GPT‑4.1/GPT‑4o 进行评估；计算鲁棒曲线、AUC、回归斜率与阈值等指标；对Rubric覆盖率进行人工/自动审计。 HealthBench（临床对话评估）和WildBench（多领域开放式生成评估）两大rubric基准。 与原始未扰动评估结果对比，绘制鲁棒曲线；在两基准中均观察到单调下降，语义否定导致最陡峭下降；对比不同模型（GPT‑5.2、Claude Opus 4.5）和不同扰动强度，展示AUC、斜率、阈值等数值，证明对无关添加的低敏感度。 局限性包括：扰动可能混合长度/排版效应；仅对单一扰动类型评估，未考虑组合扰动；随机扰动忽略句子重要性；仅针对封闭式高阶评估器，未检验小型/开源评估器；未验证扰动鲁棒性与对抗提示鲁棒性的关联。

---

## 381. COMICA: A System for Collaborative Multimodal Iteration in Computer-Aided Design

**arXiv ID:** 2612.05143 | [PDF](https://arxiv.org/pdf/2612.05143v1)

**作者:** Tao Wu `[一作]` (Nanyang Technological University), Yewen Pu `[通讯]` (Nanyang Technological University)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality`

提出 COMICA，一种协同 2D CAD 设计系统，能在多轮交互中保留结构与几何约束 创新点在于引入层级树 + 约束集合的持续状态，结合 VLM 生成补丁并通过微分求解保持约束 技术包括多模态 VLM（GPT‑6 Astra、Claude Opus 5.5）、树结构编辑、约束优化与自动微分 使用 mrCAD 公开的 2,415 轮人机协同编辑数据集进行评估，并在两项实时用户研究中验证 与直接 VLM 编辑对比，COMICA 在用户研究中平均减少 20% 设计时间、NASA‑TLX 工作量下降，离线评估中整体失败率从 31.7% 降至 19.3%（GPT‑6）或 12.2%（Claude Opus） 局限性包括高度依赖 VLM 对绘图/文本的理解、对更复杂 3D 设计或极其细粒度约束的适配有限，以及对模型错误的自我修正能力不强

---

## 382. Dynamic Prediction of Diagnostic Success for Formative Triage in AI-simulated Patient Encounters

**arXiv ID:** 2612.05076 | [PDF](https://arxiv.org/pdf/2612.05076v1)

**作者:** Xinyu Li `[一作]`, Yizhou Fan `[通讯]`

**关键词:** `Human-Computer Interaction`

论文内容缺失，无法确定具体做法 无创新点信息 无技术细节 无数据集信息 无比较方法与性能评估 无法确定限制

---

## 383. Building Neural Networks into the Physical Signal Path: Error Tolerance, Node Efficiency, and Injection Programming

**arXiv ID:** 2612.05118 | [PDF](https://arxiv.org/pdf/2612.05118v1)

**作者:** Teng Wang `[一作]` (Sun Yat-sen University), Xiangwei Zhu `[通讯]` (Sun Yat-sen University)

**关键词:** `Emerging Technologies` `Computational Efficiency` `Image` `Text` `Physics Related` `Benchmark`

评估并比较了硬件神经网络在不同变换组织（in‑situ 与 in‑journey）下的误差容忍性、逻辑连通性与物理实现，并演示了利用基于设备响应的非线性边实现的精简网络与传统模型的性能对比。 提出将物理信号路径拆分为“in‑journey”架构，量化预训练模型在静态权重噪声下的鲁棒性；通过三基准KAN网络与非线性边实现的逻辑连通性压缩，展示基于设备特性的网络可在保持高准确率的同时显著减少逻辑边数；并首次在四分支GaAs电路上实现多功能非线性合成与后制造可写性验证。 静态乘法权重误差仿真、基于设备响应的多基准KAN网络训练、四分支GaAs隧道二极管电路实验、DFT‑NEGF冷金属隧道器件的电流‑电压特性计算、离散化的混合信号实现与可写性测试。 ImageNet子集（5,000张）、MNIST、FashionMNIST、CIFAR‑10（100张验证集）、SST‑2、COCO、WikiText‑2。 对每个预训练模型在10–100%权重噪声下进行100次采样，记录最低准确率与清洁模型比值；对KAN网络在多级系数噪声下取最低准确率；与传统MLP/ResNet等逻辑边计数做比；结果显示多数ImageNet模型在10%噪声下≥90%保持，三基准KAN网络在31%系数误差下≥94%保持；在逻辑连通性上，三基准KAN在FashionMNIST上仅使用31%参考逻辑边且准确率高于传统MLP。 对大多数预训练模型的噪声容忍度随网络结构差异显著；Cold‑metal隧道基函数的后制造可写性仍未实验验证；模型级别的再训练或权重微调在物理实现中不可行；所评估的静态误差模型未考虑设备漂移、相关性与温度效应。

---

## 384. When Unknowns Share the Domain: Semantic Exit Competition for CLIP-Based Open-Set Test-Time Adaptation

**arXiv ID:** 2612.05068 | [PDF](https://arxiv.org/pdf/2612.05068v1)

**作者:** Yongguang Li `[一作]` (Jilin University), Qi Wang `[通讯]` (Jilin University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Domain Adaptation` `Anomaly Detection` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text` `Multimodality`

本文针对CLIP模型的开放集测试时自适应（OS‑TTA），提出一种不更新参数、仅利用历史测试样本的框架SECO，解决在任务相关、语义相近的未知类别下的误判与自适应污染问题。 创新点在于引入语义出口竞争（Retention–Risk Competition）与选择性残差记忆校正（Selective Residual Memory Correction），通过构造语义出口让未知样本与已知类别竞争，并利用可靠的历史记忆动态校正预测，显著提升开放集判别与在线自适应。 技术核心包括CLIP的冻结图像/文本编码器、基于词典和LLM挑选的语义出口、RRC（结合全局保留和局部风险）以及RMC（基于安全记忆筛选和支持对比门控的残差校正），并使用滑动窗口阈值进行在线判别。 实验使用了11个常用图像分类基准（ImageNet、Flowers102、DTD、OxfordPets、StanfordCars、UCF101、Caltech101、Food101、SUN397、Aircraft、EuroSAT），在各自的任务相关未知拆分（Normal、Near、Far）下进行评估。 与多种CLIP‑基准OOS检测、TTA与OS‑TTA方法（MCM、MaxLogit、Energy、NegLabel、NegRefine、DOTA、TPT、O‑TPT、UniEnt、ROSITA、DOCO、AdaND）对比，SECO在within‑dataset协议下平均取得65.01% HOS与82.96% AUROC，均高于最接近方法ROSITA与DOCO；在传统跨数据集协议下亦保持90%+ HOS与接近100% AUROC。 限制包括：对WordNet与LLM构造出口的依赖，可能在语义极其模糊或跨语言场景下效果不佳；记忆容量有限，过大/过小会影响性能；以及对外部未知域（非任务相关）评估尚未充分验证。

---

## 385. Teaching Robots to Grasp Unknown Objects using Foundation Models and Quality-Diversity Algorithms

**arXiv ID:** 2612.04702 | [PDF](https://arxiv.org/pdf/2612.04702v1)

**作者:** Alessandro Tarsi `[一作]` (Sorbonne Université), Stephane Doncieux `[通讯]` (Sorbonne Université)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Depth Estimation` `Segmentation` `Generation` `Transformer` `Image` `Text` `Point Cloud` `Mesh` `Benchmark`

提出一种基于基础模型（SAM 3、SAM 3D、SAM‑6D）和改进的质量多样性算法（QD‑Grasp 2）的模块化架构，能够在约六分钟内从单对立体图像和文本提示学习抓取任意未知物体并实现高成功率 将多种基础模型与质量多样性进化算法无缝集成，实现从感知到抓取候选的端到端自动化；在QD‑Grasp 2中引入姿态、闭合策略和位置等多维行为描述符，大幅提升抓取质量与多样性；通过GPU并行与PyTorch实现快速生成 基础模型：SAM 3（分割）、SAM 3D（网格重建）、SAM‑6D（姿态估计）与Fast‑FoundationStereo（深度估计）；QD‑Grasp 2（质量多样性进化算法，GPU并行、PyTorch实现）；运动规划：MoveIt2、OctoMap；实验评测：DexGraspBench、实机抓取实验 实验使用30个多材质、多尺寸的未知物体；对比实验使用DexGraspBench benchmark（包含Franka Hand端执行器），以及GraspGenX等零射预测模型 与原版QD‑Grasp和GraspGenX比较：QD‑Grasp 2在抓取质量0.976、抓取多样性0.709、生成时间117.2s方面均优于QD‑Grasp（0.872、0.519、7209.8s）和GraspGenX（0.820、0.561、2.9s）；在真实抓取中取得92.8%的成功率，平均每小时可完成110个抓取任务 局限性包括：网格重建误差（如几何失真）导致抓取失败；闭环反馈缺失，抓取动作采用开环执行；对文本提示的依赖导致部分物体分割不准确；软指尖抓取大物体困难；对每个新物体需要进行对象特定的离线处理，且时间受硬件限制

---

## 386. Differentiating a Biophysically Plausible Model of the Auditory System

**arXiv ID:** 2612.04554 | [PDF](https://arxiv.org/pdf/2612.04554v1)

**作者:** Malcolm Slaney `[一作]` (Stanford University), Matthew B. Fitzgerald `[通讯]` (Stanford University)

**关键词:** `Sound` `Recognition` `Restoration` `Convolutional Neural Network` `Supervised Fine-Tuning` `Ordinary Differential Equation` `Audio` `Biomedical Data`

本文构建了可微分的、基于生理机制的个性化听觉系统模型，并利用该模型训练音频增强器以改善听障患者在噪声环境下的语音识别性能。 创新点在于：①将耳蜗滤波与自适应反馈回路以完全可微的方式整合进机器学习训练框架；②采用生理可解释的IIR滤波结构和贝叶斯正则化，克服传统DNN在高动态范围听觉任务中的不足；③在模型冻结后训练外部增强器，形成“神经代理+增强器”的闭环，实现真正的超个性化听力辅助。 技术包括：可微分的生物物理听觉模型（如CARFAC）、IIR二阶滤波器与根域优化、JAX框架下的自动微分、卷积网络识别谱峰以实现频谱锐化、基于SII的多频段压缩器与逻辑增益函数学习。 数据集主要来自个体听力测评：纯音阈值听力图、QuickSIN语音/噪声阈值、以及自定义的语音/噪声水平分布，用于训练听觉模型与增强器。 通过对比受损与增强后声谱、以及基于SII的语音可懂度指标，实验显示增强器在关键频段（400–2500 Hz）可获得高达35 dB的增益，显著提升在不同SNR下的语音识别表现；实验未给出与现有商业助听器的定量基准，但展示了可训练的潜力。 局限性包括：①仅在单个受试者的小样本数据上训练，缺乏大规模验证；②IIR滤波器参数收敛慢，训练不稳定；③模型对不同听力损伤类型的泛化能力尚未评估，需要进一步研究和数据支持。

---

## 387. StapleBridge: Finite-Support Intervention Control for Stapled Peptide Optimization

**arXiv ID:** 2612.05169 | [PDF](https://arxiv.org/pdf/2612.05169v1)

**作者:** Jingjie Zhang `[一作]` (Chinese University of Hong Kong), Pranam Chatterjee `[通讯]` (University of Pennsylvania)

**关键词:** `Computational Engineering, Finance, and Science` `Drug Discovery` `Biomedical Data`

针对已有肽先导分子，提出 StapleBridge 框架，通过可执行的局部化学编辑（如羧烷化支架）来优化其渗透性与结构兼容性。 创新点在于将有限且先导特定的可执行干预空间与严格的计划–产物对应关系结合，利用软终端 Schrödinger 控制目标实现精确可计算的干预分布，并通过蒸馏得到可泛化的干预控制器。 采用 KL 正则化的离散 Schrödinger 桥式随机控制、软终端能量函数、分布蒸馏、以及化学可行性约束的轨迹策略等技术。 使用 PepBench、LNR 以及 77 条公开测试先导序列的数据集来构建可执行干预空间并进行评估。 与随机可行、经验参考、Generic‑SB、Direct Plan Ranker 等基线相比，StapleBridge 在 53 条可行先导上实现 81.1% 的渗透性提升、平均 ΔPermeability 0.169、Plan Regret 0.209，显著优于其他方法。 局限在于仅覆盖 53/77 条先导的有限干预空间、缺乏实验验证、对羧烷化支架等特定化学编辑的依赖，以及需要为新的化学模式重新定义干预目录。

---

## 388. Huge Squares, Hot Tiles, Tiny Logs: $N\times N$ Squares from $O(\log^* N)$ Tile Types in the High-Temperature Two-Handed Assembly Model

**arXiv ID:** 2612.04664 | [PDF](https://arxiv.org/pdf/2612.04664v1)

**作者:** Robert Schweller `[一作]` `[通讯]` (University of Texas Rio Grande Valley), Robert Schweller (University of Texas Rio Grande Valley)

**关键词:** `Computational Complexity`

设计了一种在两手自组装模型（2HAM）下，使用固定温度 τ=16N 的构造方法，能够用 O(log^* N) 种不同的瓷砖类型精确构造 N×N 的正方形，并进一步推导出对任意具有足够 Kolmogorov 复杂度的形状在可扩展的尺度下实现唯一自组装的结果。 创新点在于通过让同一个递归子正方形在两段计数阶段分别使用不同高度的铺板（row height）来实现高度校正，从而将原先需要两个递归子结构的 O(2^{log^* N}) 复杂度下降到仅使用一个子结构的 O(log^* N) 复杂度；同时保留了对形状缩放的适用性。 核心技术包括：两阶段的计数器（高温单调计数与辅助计数器）与一层厚度差的铺板、胶强度编码计数阶段长度、固定温度下的两手拼合策略、以及对所有可能的非确定性铺板选择的完整排除与收敛证明。 该工作为理论构造，无使用具体数据集；所有证明均基于数学与形式化验证（Lean 证明脚本）完成。 相较于 Schweller 等人提出的 O(2^{log^* N}) 结果，本构造在相同模型下显著降低了瓷砖种类上界；对通用形状的扩展也将原先的 O(2^{log^* K_U(S)}) 降至 O(log^* K_U(S))。实验性验证通过形式化检查完成，证明了构造的正确性与复杂度上界。 局限性包括：温度 τ=16N 随目标大小线性增长，且在整个组装过程中保持固定；构造仅适用于足够大的 N（存在阈值 N_0）；虽然提供了形式化证明，但未给出显式算法以在实践中自动生成所需的瓷砖集；此外，模型对旋转、负胶等扩展不适用。

---

## 389. UC-SLAM: A Multimodal SLAM Framework Integrating 4-D Millimeter-Wave Radar and LiDAR for Adverse Weather and Complex Road Conditions

**arXiv ID:** 2612.05393 | [PDF](https://arxiv.org/pdf/2612.05393v1)

**作者:** Weisheng Gong `[一作]` (Northwest University), Z. Jane Wang `[通讯]` (University of British Columbia)

**关键词:** `Robotics` `Autonomous Driving` `Simultaneous Localization and Mapping` `Vision Language Model` `Point Cloud` `Multimodality`

提出了UC-SLAM，一个针对恶劣天气、低照度和不平路面的环境自适应多传感器SLAM框架，集成4‑D毫米波雷达与LiDAR； 核心创新点包括：统一雪拒绝策略（USP）实现雷达静态支持的优先否决；雷达-平面细化（RAPR）仅在残差评估中使用雷达平面法线；雷达自质量权重（WARW）根据静态返回比例动态缩放雷达残差；以及利用视觉‑语言模型（VLM）实现场景感知的传感器配置切换； 采用雷达静态置信度评估、迭代加权最小二乘雷达速度估计、雷达-LiDAR 运动补偿、雷达支持的PCA法线融合、以及基于VLM的场景分类与传感器配置； 使用DIDLM（14条包含夜间、降雨、降雪、颠簸路面）和NTU4DRadLM（6条常规场景）数据集进行实验； 与VINS‑Mono、LIO‑SAM、R3LIVE、Fast‑LiVO2等方法对比，UC‑SLAM在14条DIDLM序列的平均平移ATE RMSE仅为7.86 m（比Fast‑LiVO2低约15.7%），在雨雪序列提升近50%，在常规NTU4DRadLM序列的平均RPE RMSE为0.43 m，略优于Fast‑LiVO2； 局限性在于仍依赖VLM推理的5 s异步更新，某些极端低照度或强动态场景下雷达支持不足时误差显著；计算量虽低于LIO‑SAM，但整体系统仍受VLM模型与雷达点云稀疏性的限制。

---

## 390. Global Patterns of English: Accent Variation and Language Relationships in Self-Supervised Speech Representations

**arXiv ID:** 2612.05214 | [PDF](https://arxiv.org/pdf/2612.05214v1)

**作者:** Tuukka Törö `[一作]` (University of Helsinki), Juraj Šimko `[通讯]` (University of Helsinki)

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Audio`

本文利用自监督语音模型（S3M）对全球L2英语口音进行分析，探究其在潜在空间中的结构与L1语言、地理、遗传关系的对应性，并对单音素层面贡献进行细粒度分析。 创新点在于：①首次将S3M中间层的表征与L1语言族、地理与遗传距离进行系统对比；②通过对单音素嵌入的聚类与相似度分析，揭示不同音素对口音群聚的贡献；③展示S3M在未标注L1信息情况下仍能捕捉到跨语言、跨地域的音系相似性。 使用的技术包括：MMS‑1b自监督语音模型（及其LID微调版）、Transformer层级表征提取、均值池化、标准化、余弦距离、Pearson相关系数、轮廓系数、T‑SNE、层级聚类（HAC/UPGMA）、ARI/NMI评估、UMAP可视化，以及Whisper和MFA进行音素对齐。 主要数据集为：Speech Accent Archive（SAA）——统一段落朗读的L2英语口音；Common Voice（CV）——对应L1语言的朗读；两者均提供多语言（>90种）记录，SAA用于口音层面，CV用于L1对比。 方法比较：将不同层的嵌入与地理、词汇与遗传距离做相关性分析；聚类评估以轮廓系数、ARI、NMI为指标；口音与L1的最近邻距离比较；LID模型在SAA上的识别准确率评估。结果显示：中间层（预训练模型约第28层）与L1、地理、遗传距离的相关性最高，轮廓系数与聚类质量也最好，且口音聚类比L1更紧密，表明S3M能有效捕捉跨语言的音系共性。 局限性包括：①SAA仅使用一段固定文本，限制了词汇、句法等多维变异的捕捉；②未对说话者的英语学习时长、年龄等元数据进行过滤，可能混入个体差异；③自监督模型的黑箱特性和训练数据不平衡可能引入偏差；④音素对齐依赖Whisper/MFA，存在识别误差；⑤结果主要基于余弦相似度，未深入探究更复杂的非线性关系。

---

## 391. PalmEV: Edge AI for Confined-Space Navigation on a Palm-Sized Drone Using Monocular Embedded Event-Based Vision

**arXiv ID:** 2612.05193 | [PDF](https://arxiv.org/pdf/2612.05193v1)

**作者:** Zhitao Yu `[一作]` (University of Washington), Sawyer Fuller `[通讯]` (University of Washington)

**关键词:** `Robotics` `Depth Estimation` `Autonomous Driving` `Robotic Intelligence` `Convolutional Neural Network` `Time Series` `Image`

在一款重达56.9 g的掌型四旋翼无人机上实现了基于事件摄像机的自主导航系统； 创新点在于首次在如此轻量级平台上实现端到端事件视觉深度估计与无学习式转向控制，并通过硬件友好型网络设计与量化训练实现10 Hz的推理； 使用了Prophesee GENX320事件摄像机、OpenMV N6微控制器+NPU、U‑Net式深度估计网络、量化感知训练(QAT)、事件帧预处理及简单的左右深度聚合转向控制； 数据集由携带Intel RealSense D435的手持设备在带棋盘格墙体的走廊内收集的事件–深度配对数据组成，总计约1000段轨迹； 与其他事件视觉飞行平台相比，该系统在重量上比前者轻十倍以上；在未见过的棋盘格走廊中，两个控制配置分别取得45°、90°、135°转向的100%成功率；推理延迟约51 ms、能耗仅增幅39 mW； 局限性包括对棋盘格墙面高度依赖、在复杂纹理或无纹理环境中的鲁棒性不足、NPU的内存限制导致模型容量受限以及瞬时峰值功耗对更小型昆虫级平台的挑战。

---

## 392. Task-Oriented Variable-Rate DCVC-RT for Object Detection

**arXiv ID:** 2612.04981 | [PDF](https://arxiv.org/pdf/2612.04981v1)

**作者:** Dang Bui Dinh `[一作]` (University of Engineering and Technology, Vietnam National University), Minh Do Ngoc `[通讯]` (University of Engineering and Technology, Vietnam National University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Object Detection` `Computational Efficiency` `Convolutional Neural Network` `Knowledge Distillation` `Video` `Sequential` `Benchmark`

在保留原有 DCVC-RT 编码结构和单模型可变速率机制的前提下，通过在 P‑frame 递归路径中引入 YOLOv5s 前端的特征匹配监督，对该神经视频编码器进行任务导向微调，使其更好地保留目标检测所需的视觉信息。 ① 将特征匹配监督直接嵌入 DCVC-RT 的 P‑frame 递归路径，而非依赖单独的可扩展基层；② 在保持原始模块银行码率分配的同时，使用“基准质量指数”与“有效帧质量指数”分离，形成独立的 rate‑task 约束；③ 训练不需要目标标注，也不向比特流中加入语义信息。 使用 DCVC-RT 模型、YOLOv5s 预训练前端（教师与克隆），特征空间的 rate‑task 损失，指数插值调节 λ(q)，模块银行式码率控制，Adam 优化器、混合精度训练，以及实际比特流 BPP 与 BD‑rate 的评估方法。 训练集：Vimeo‑90K Septuplet（91,701 条 7 帧序列，448×256）；测试集：SFU‑HW‑Objects‑v1 的 Class‑C 与 Class‑D 序列（8 条序列，总 3,800 帧）。此外与 HEVC（x265）和可扩展可变码率基线（SVC Base）做对比。 将所有方法编码后的帧统一输入同一预训练 YOLOv5s 检测器，使用 mAP@0.5 与 mAP@[0.5:0.95] 评估检测性能，报告实际比特流 BPP 并以 HEVC 为基准计算 BD‑rate。实验表明微调后的 DCVC-RT‑VCM 在 0.04–0.16 bpp 区间大多率点上均优于 HEVC 与原始 DCVC-RT，平均 BD‑rate 为 –62.7%/–64.6%，显著提高了码率-检测效率，且编码吞吐量保持不变。 适配效果受内容影响显著，部分序列仍表现不如原始 DCVC-RT；基准质量与实际比特率映射被重新校准，低码率端的性能变动较大；适配过程仅针对 YOLOv5s，可能不易直接迁移到其他检测框架；此外评估仅基于特定视频数据集，泛化性仍待进一步验证。

---

## 393. Continual Concept Erasure and Restoration of Diffusion Models

**arXiv ID:** 2612.05275 | [PDF](https://arxiv.org/pdf/2612.05275v1)

**作者:** Shrikrishna Lolla `[一作]` (Indian Institute of Science), Soma Biswas `[通讯]` (Indian Institute of Science)

**关键词:** `Artificial Intelligence` `Generation` `Restoration` `Diffusion model` `Image` `Text` `Benchmark`

提出了CORE-Bench，统一评估文本到图像扩散模型在长期连续概念消除与恢复中的性能，并首次在同一基准下评估连续消除、保持与选择性恢复的三种任务。 创新点在于：①构建统一的长期连续消除/恢复基准；②正式定义选择性恢复问题并给出受限反编辑框架；③在训练式、闭式编辑和参数高效微调三类方法上系统对比，揭示闭式编辑在恢复时能保持零泄漏的优势。 采用扩散模型（Stable Diffusion v1.4）与多种概念消除技术：训练式 (ESD-x, CCRT)、闭式编辑 (UCE, MACE, SPEED)、参数高效微调 (SPM, GLoCE)；并使用对抗性损失、校准项、低秩投影等技术实现编辑。 使用三大公开数据集：Celebrities（125人，25目标），Artistic Styles（125种风格，25目标），Objects（Imagenette 10类，5目标）。 对比方法在三种评估模式（单概念/多概念/交错恢复-消除）下，评价指标包括Erasure Efficacy、Preservation Specificity、恢复准确率、概念复现率和保持稳定性。结果显示：PEFT方法在长期连续消除中最稳健，但不适合开放权重；闭式编辑在H≤10时表现优良，H>10易受干扰；训练式方法衰退最快；在恢复任务中，闭式编辑几乎零泄漏，而训练式方法会导致严重复现。 局限性包括：①基准仅覆盖三大概念域，其他领域未知；②对开放权重的长期稳定性仍未得到满足；③恢复方法对训练式方法效果不佳，缺乏可扩展的通用反编辑框架；④实验未涵盖更大规模概念序列（>25）与更复杂的语言提示场景。

---

## 394. Grade Soundness from Flexibly Graded Effect Trees

**arXiv ID:** 2612.04709 | [PDF](https://arxiv.org/pdf/2612.04709v1)

**作者:** Zachery Casey `[一作]` (Boston University), Marco Gaboardi `[通讯]` (Boston University)

**关键词:** `Programming Languages`

本文提出了一种操作性方法，证明在具有梯度单子（graded monad）的类型理论中，梯度（grade）与计算效果之间的“梯度正确性”（grade soundness）关系成立。核心是通过对单子求自由树（freer monad）进行灵活梯度（flexibly graded）标注，得到“跟踪界限”（trace bound），该界限只依赖于树本身，且对任意类型理论均成立。随后，作者构造了两种实例：一种是带有通用递归的 call‑by‑name 梯度单子 PCF，另一种是 call‑by‑value 的类型与效应系统（effectful PCF），并给出对应的阶梯步骤函数和擦除（erasure）映射，从而在未标注的语义上得到效应正确性。整个工作在 Lean 4 里实现并机械化，验证了所有证明与示例。 创新点主要有三点：① 首先把梯度正确性从语义模型推广到通用的操作性语义，只需证明一次树的跟踪界限；② 引入灵活梯度的自由单子，避免了传统单子在多步推理中的“单一剩余效应”缺陷；③ 通过梯度擦除技术，将带梯度的运行结果与未带梯度的运行结果对齐，实现了对未标注类型系统的效应正确性证明。 使用的技术包括：
- 形式化的自由单子（freer monad）和其跟踪（trace）概念；
- 归纳定义的灵活梯度单子和树的树形化语义；
- 典型化的 intrinsically typed 语法和小步骤语义；
- 步骤函数的梯度保持性与擦除（grade‑preserving step & erasure）证明；
- 归纳与类推证明的 Lean 4 机械化；
- 通过 Typed Kleene Algebra 表达效应语言、锁协议、Hoare 三元组和预算约束。 本工作没有使用传统意义上的实验数据集；所有证明和示例均在 Lean 4 的核心库中实现并机械化，验证了语法、语义、证明无误。示例包括文件 I/O、锁协议、Hoare 逻辑和预算约束等，均在内部验证。 由于研究主要是形式化证明，作者未进行跑测或性能评估。相比传统基于谓词提升的模型证明，操作性方法实现更直接、可复用；机械化证明证明了所有关键步骤的正确性，保证了无误。若要对比，可从证明长度与代码量、可复用性等角度评价，作者认为操作性语义与灵活梯度提供了更简洁的证明框架。 局限性包括：
- 仅处理可终止或无限递归的单子，未讨论 ω‑正则或无限树的情况；
- 对于更复杂的效应结构（如合并的 Kleene 代数与测试）尚未完整覆盖；
- 现有实现仅在 Lean 4 里机械化，缺乏对其他主要证明助手（Coq、Agda）的直接迁移；
- 对效应系统的表达仅限于梯度单子或基于单子的方法，未考虑共效应或协作式并发的情形。

---

## 395. TURF: Outcome-Grounded Uncertainty Quantification for Tool-Interacting LLM Agents

**arXiv ID:** 2612.04571 | [PDF](https://arxiv.org/pdf/2612.04571v1)

**作者:** Tianhao Wang `[一作]` (University of Texas at Dallas), Feng Chen `[通讯]` (University of Texas at Dallas)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出一种无训练的工具交互 LLM 代理失误风险评估框架 TURF，利用重复执行的可观测结果分散度与终端文本的语义不一致性进行风险排序。 创新点在于将可观测执行结果的统计熵（采用 Dirichlet 伪后验）与 NLI 语义相似度的谱熵融合，并设计了基于两视角一致率的贝叶斯自适应停止规则，既提升了风险估计准确性，又降低了计算成本。 核心技术包括 Dirichlet 计数后验熵、冻结的自然语言推理（NLI）模型计算语义相似度、谱熵归一化、百分位秩融合，以及基于 Beta 分布的双视角贝叶斯停止判据。 实验使用四个工具使用基准（AgentBench-DB、AgentBench-OS、WebShop、GAIA）和三种大模型（Qwen3.5-9B、Gemma-3-12B、GPT-OSS-20B），共 6,854 任务记录，评估不同执行预算下的风险排序。 与 15 个训练无关基线和 3 个改编的 agent‑UQ 方法比较，TURF‑Fixed 在 AUROC 与 AUPR 上平均比最佳基线高 5–6 个百分点；TURF‑Adaptive 在相同预算下可节省约 24 % 的 roll‑outs，AUPR 仅略有下降，证明了自适应采样的有效性。 局限包括：若代理在多次执行中始终重复同一错误，TURF 只能检测到重复而非正确性；依赖无标签参考群，跨域迁移时需额外适配；在极少样本任务中，Dirichlet 估计仍受限，导致分散度评估不够稳健。

---

## 396. Resolution Proofs of Hamiltonian-type Problems in Expanders

**arXiv ID:** 2612.05091 | [PDF](https://arxiv.org/pdf/2612.05091v1)

**作者:** Alexander Shekhovtsov `[一作]`, Georgii Zakharov `[通讯]`

**关键词:** `Computational Complexity` `Graph`

证明了在强度足够的 expander 图中，关于不存在长度为 n+1（或 n）的简单循环的 CNF 公式的分辨率证明至少需要 2^n / polylog(n) 的大小。 提出了一种新的图嵌入技术——在 Friedman–Pippenger 的回滚框架上加入“添加任意指定顶点”这一操作，从而在分辨率游戏中构造更灵活的嵌入。 核心技术包括扩展的 Friedman–Pippenger 嵌入框架、Prover–Delayer 证明复杂度游戏、宽度与尺寸的关系定理，以及对扩展图的可接受性（acceptable）和 ℓ‑proper 标注的维护。 实验数据集主要是理论构造的图：常数度数的正规 expander、满足 (10^{-4}n, 3·10^3) 近似的 expander、以及满足相同性质的随机 Erdős–Rényi 图 G(n, p) 与随机正规图。 通过对比已有的鸠巢原理（Pigeonhole Principle）分辨率下界，作者的结果给出了更一般的循环/路径公式的指数下界；实验或理论上未给出具体性能数值，但证明显示下界达到 2^Ω(n/log^5 n)。 局限性包括：仅针对分辨率证明系统；扩展性仅适用于强度足够的 expander（并未覆盖所有图类）；未给出对代数证明系统（如 Nullstellensatz）的下界，需要进一步研究。

---

## 397. Efficient Business-Controllable Autoregressive Re-ranking for Industrial Recommendation

**arXiv ID:** 2612.04447 | [PDF](https://arxiv.org/pdf/2612.04447v1)

**作者:** Lele Chang `[一作]` (Shopee Pte. Ltd.), Guanxing Zhang `[通讯]` (Shopee Pte. Ltd.)

**关键词:** `Information Retrieval` `Recommendation System` `Transformer` `Sequential`

提出了一种业务可控的自回归重排序框架，用于工业级推荐系统。 创新点在于引入掩码驱动的可控自回归重排序和Off‑Diagonal Transformer，既保持显式分数接口，又显著降低候选侧计算。 使用自回归Transformer、动态注意力掩码、Off‑Diagonal Transformer、跨轮缓存以及统一的静态推理图。 主要在Shopee的产品详情页（PDP）与每日发现（Daily Discover）场景，以及LibRerank Ad、Avito和Alibaba Value‑aware等公开数据集上验证。 相较于单层基线和传统自回归模型，CTR GAUC提升0.53pp、CVR GAUC提升0.79pp；线上A/B实验在6个地区订单提升2.58%–4.66%，GMV提升2.38%–5.80%，平均延迟保持在7.5ms以下。 局限性包括对自回归推理时间的敏感性，仍需在更大候选池和更长列表长度下验证；并且在极端业务规则变化时需动态更新掩码逻辑。

---

## 398. Shared Blind Spots in Hypergraph Classification: Prioritizing Human Review of Author Labels

**arXiv ID:** 2612.04373 | [PDF](https://arxiv.org/pdf/2612.04373v1)

**作者:** Maciej Hendzel `[一作]` (Jagiellonian University), Julia Zaprzalska `[通讯]` (Adam Mickiewicz University)

**关键词:** `Social and Information Networks` `Classification` `Graph Neural Network` `Graph` `Tabular`

在自动为作者分配学科标签时，比较三种标签传播模型（clique、hypergraph walk、incidence-line）的不确定性与模型间分歧两种审核优先策略，以评估在有限人力审核预算下最有效的作者挑选方法。 创新点在于发现即使三种传播模型在同一网络组件内产生相同错误，不确定性度量仍能显著提高错误检出率，超越仅按缺失训练标签或模型分歧挑选作者的策略；并证明这一优势在跨学科作者群体中同样成立。 使用三种标签传播表示并通过解线性系统（马尔可夫随机游走）计算原始分数，随后归一化得到类别概率；采用 margin、max、熵等不确定性度量以及 Jensen-Shannon Divergence 评估模型间一致性；在 10% 审核预算内对作者进行排序并统计错误捕获率。 采用波兰国立信息处理研究所的 Ludzie Nauki（People of Science）门户数据，涵盖 2017–2024 年 18,274 篇论文、45,005 名作者及其共创网络（13,492 篇保留论文，73,979 名作者–论文关联）。 在 30 次 10% 训练/验证/测试划分下，三种模型的准确率均约为 91%，但错误集中在同一组件。基于不确定性的 10% 审核可捕获约 80% 错误，显著高于基于分歧的 13.6% 和仅按无标签组件挑选的 73.7%；在跨学科作者和无训练标签组件中仍保持优势。 局限性包括：参考标签仅来自出版物记录，未经过专家验证，错误检测与实际修正的价值仍需人工确认；实验基于特定学科组合和波兰数据集，结果可能不完全适用于其他学科或更大规模网络。

---

## 399. When Action History Overrides Vision: Understanding and Mitigating Late-Layer Copying in Multimodal Game Agents

**arXiv ID:** 2612.05412 | [PDF](https://arxiv.org/pdf/2612.05412v1)

**作者:** Zhecheng Hu `[一作]` (Fudan University), Wei Wang `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Multimodality` `Video` `Sequential`

研究了 Vision‑Language‑Action（VLA）3D 游戏代理，探究过去动作在场景突变时对当前视觉判断的干扰，发现稀疏的 Late Softmax 注意力头会导致“stale‑action”复制，并提出通过掩蔽这些注意力头以及使用对照式 LoRA 微调（channel‑factorized counterfactual loss）来抑制错误复制，同时验证了跨游戏引擎迁移效果和对 RL 奖励的影响。 创新点包括：①定位并识别导致 stale‑action 复制的稀疏 Late Softmax 头；②提出 Head‑KV Gate 头级 KV 掩蔽与通道分解的对照式微调，能在不冻结其它通道的前提下精确抑制错误复制；③在不重新训练 Doom 的情况下，将 Minecraft 训练得到的适配器迁移到 ViZDoom，显著降低空枪射击率并提升击杀效率；④系统性评估了这些方法在多模型、跨环境和 RL 场景下的性能。 使用了 Transformer‑based VLA backbones（OpenHA‑7B、GameScaling‑9B、GameScaling‑2B），LoRA adapter 微调，Head‑KV Gate 头级 KV 掩蔽，对照式（channel‑factorized）损失（ChanMask），ActTrans‑95 诊断基准，交叉验证与置信区间分析，以及基于终端奖励的 GRPO 强化学习。 主要数据集包括：①自定义的 ActTrans‑95 诊断集（53 个需切换的状态和 42 个需持续的状态）；②27 个 Minecraft 关闭回路世界（World Set A/B）用于评估跨环境迁移和 RL；③ViZDoom 1.2.4（Defend the Center/Line 等）用于验证跨引擎迁移；④训练集采用多种对照历史与混合历史的轨迹。 通过对比未掩蔽、随机掩蔽、Head‑KV Gate 以及全头掩蔽等实验，评估切换精度、持续精度和 HMean；在 Minecraft 关闭回路实验中，OpenHA‑7B 的成功率从 12/27 提升至 21/27；在 ViZDoom 中，空枪射击率从 51% 降至 4.6%，击杀率提升；在所有三种 backbone 上，channel‑factorized 对照式微调均提升了过渡准确率，尤其在 9B 模型上显著改善。 局限性包括：仅使用单一 LoRA 训练种子，缺乏多种 seed 的评估；Head‑KV Gate 在可见状态或单帧遮挡下效果有限；对全局继续精度的提升不明显，部分情况下继续精度下降；跨引擎迁移实验样本量有限，统计显著性不足；RL 奖励实验仅针对二元终端奖励，未验证更细粒度奖励的效果；对残差层分解和后端机制的解释仍不完整。

---

## 400. Network-First Alignment: Network Analytics and Predictive Contagion Dynamics for Selective Supervision of Coding Agents

**arXiv ID:** 2612.04738 | [PDF](https://arxiv.org/pdf/2612.04738v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 401. ArticuLatent: Grounding Articulation in Generative Latent Space

**arXiv ID:** 2612.04937 | [PDF](https://arxiv.org/pdf/2612.04937v1)

**作者:** Jiayi Liu `[一作]` (NVIDIA), Hesam Rabeti `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Segmentation` `Pose Estimation` `Transformer` `Vision Language Model` `Auto Encoder` `Mesh` `Point Cloud`

提出 ArticuLatent，利用预训练 3D 生成器 TRELLIS.2 的中间流体 Transformer 特征作为几何先验，通过点点击提示和 VLM 推断的运动树，完成部件分割、标注细化与关节参数估计。 创新点在于将 3D 生成器的生成特征与运动推理解耦，使用轻量化解码器实现对少量标注数据的高性能姿态建模，同时利用 VLM 生成的运动提示提升自动化程度。 技术包括冻结 TRELLIS.2 VAE+flow transformer 特征、基于注意力的点提示分割器、关系条件关节估计器、标签上采样器，以及 VLM 生成的 kinematic tree 与点击提示。 训练数据来自 PartNet-Mobility、GRScenes、Articraft、Artiverse 共 18.1K 具可动标注物体；评估数据包含 Lightwheel、PartNet-Mobility、Artiverse 合成测试以及 ARCTIC、AKB-48 实景扫描。 与 Articulate AnyMesh、Particulate、Instruct-Particulate 以及多模态生成器对比，ArticuLatent 在部件匹配、分割精度、关节方向与位置误差以及结构一致性指标上均显著优于基线，即使仅使用 12% 的训练数据也能达到或超过现有最优方法。 局限性包括数据集覆盖范围有限，难以处理复杂多自由度机制；对 VLM 提示的依赖导致提示误差会直接影响解码结果；单一静态姿态可能无法唯一确定机制及其运动范围。

---

## 402. QLOT: Queried Learned Optimization for Face Landmark Tracking

**arXiv ID:** 2612.04692 | [PDF](https://arxiv.org/pdf/2612.04692v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 403. Symbolic Knowledge Distillation for Auditable Credit Scoring at GXS Bank

**arXiv ID:** 2612.05081 | [PDF](https://arxiv.org/pdf/2612.05081v1)

**作者:** Yihang Zhang `[一作]` (National University of Singapore), Ke-Wei Huang `[通讯]` (National University of Singapore)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Knowledge Distillation` `Finance Related` `Tabular`

开发并验证了一套基于符号回归的信用评分管道（TRACE‑SR），用于在自雇申请者的稀薄文件场景下生成可审计、可解释的评分公式。 创新点在于：①在符号回归搜索中嵌入治理约束（方向字典、复杂度上限、时间稳定性），②采用教师模型（LightGBM）输出的软标签进行知识蒸馏，③最终得到一个仅含14项的闭式评分公式，可直接集成到银行现有决策系统，无需额外解释器。 技术手段包括：LightGBM教师模型、PySR符号回归搜索、岭回归重估、方向一致性约束、离线与线上一致性校验、理由码生成等。 使用的数据集为：内部的 GXS Bank 2023‑2025 自雇申请数据（约数千份申请），以及公开的台湾信用违约数据（用于公开对照实验）。 与教师模型（AUC 0.801）、全量特征逻辑回归（AUC 0.749）以及可解释提升机（EBM，AUC 0.801）对比，经过稀薄文件的 OOT 评估，TRACE‑SR 的 14‑项符号学生获得 AUC 0.769，既保持了高预测性能，又满足了可解释与治理需求。 局限性包括：①模型仍处于“shadow”状态，尚未得到正式决策授权；②验证仅覆盖自雇细分，缺乏跨业务线或跨银行的外部验证；③缺乏拒绝推断与固定 vintage 结果评估；④由于数据保密，复现性受限，外部只能使用公开对照实验来评估。

---

## 404. Training-Free Improvement with Translation-Instruction Soft-Token Injection for Indonesian Retrieval Augmented Generation

**arXiv ID:** 2612.05132 | [PDF](https://arxiv.org/pdf/2612.05132v1)

**作者:** Tjeng Wawan Cenggoro `[一作]` (Lintasarta), Evan Purnama `[通讯]` (Qiscus)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Retrieval-Augmented Generation` `Prompt Engineering` `Text`

本文提出一种训练‑无关的输入侧干预方法，通过向印尼文本嵌入序列注入压缩后的翻译指令软标记，提升离线预训练文本嵌入模型的检索与语义相似度性能； 创新点在于将多语言翻译提示的语义信息通过注意力加权聚合成单个稠密向量，既消除了提示词的上下文长度开销，又实现了可直接在嵌入空间注入的“软标记”，无需微调、可迁移到新模型； 采用的技术包括：对预训练多语言Transformer嵌入模型不变，使用前置/后置原始翻译指令进行对照；利用单一未标注印尼语语料的层‑0注意力权重计算软标记；在推理时将软标记作为额外嵌入位置注入；在多种池化策略（last‑token 与 mean‑pool）下评估； 使用的基准数据集为印尼语三项评测：SemRel2024（句子相似度）、MIRACL（检索）和TyDiQA‑GoldP（检索），并在七种高资源目标语言（英文、波兰语、俄语、法语、意大利语、西班牙语、中文）中实验； 与基线未调优模型比较，软标记在语义相似度上表现最强，11/15 组合显著提升；检索任务则因模型不同而呈现三种模式：Harrier‑27B 与 Nemotron‑8B 两者均受益于软标记；KaLM‑12B 仅受益于原始提示；Qwen 系列几乎不受影响；英文提示在大多数场景中最稳定； 局限性包括：软标记的效果对模型和任务高度依赖，无法预先预测；在某些模型的检索任务中软标记甚至会导致性能退化；软标记仅基于单一未标注语料和固定提示，可能缺乏鲁棒性；实验仅覆盖印尼语，是否可推广至其他中低资源语言尚待验证。

---

## 405. Flow Once, Act Many: Towards Zero-Step Flow Policies for Robot Manipulation

**arXiv ID:** 2612.04832 | [PDF](https://arxiv.org/pdf/2612.04832v1)

**作者:** Yuxuan Hu `[一作]` (MARS Lab), Jianfei Yang `[通讯]` (MARS Lab)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Flow-based Model` `Diffusion model` `Image` `Sequential` `Benchmark`

提出了 Zero-Step Flow (ZSF) 策略，在每一次动作生成查询中缓存并重用流向量，从而跳过昂贵的视觉编码与流网络评估，只在必要时重新计算，显著降低推理时间。 创新点包括：① 仅重用流向量而非完整生成过程；② 训练重用路径与解码器上下文，使模型在重用时能够精确生成动作；③ 引入自适应重用门，通过预测重用误差决定是否刷新缓存；④ 通过专门的重用损失和门回归实现重用可靠性提升。 使用技术包括：流匹配（Flow Matching）与一阶流匹配 (A2A) 作为动作生成框架；视觉编码器、历史编码器与动作解码器；零步流重用机制；自适应重用门的轻量化回归网络；多任务训练损失（流匹配损失、端点损失、重用损失、门回归损失）。 数据集：LIBERO benchmark（包含 LIBERO-90、LIBERO-Object、LIBERO-Spatial 共 15 个任务）以及 LIBERO-LONG（长周期任务）；真实机器人任务包括 Stack Cubes、Push Cube、Store Mango、Hang Key、Fold Socks，使用 Franka Research 3 7-DoF 机器人进行实验。 与多步流匹配政策（DDIM、DDPM、FM-DiT、FM-UNet）和一阶政策（OneDP、A2A）对比。在模拟环境下，ZSF 在固定刷新策略下将推理时间降低 55.4%，成功率 98.7% 与全推理相近；自适应门进一步在长任务中保持 89.6% 成功率，同时节省 31.6% 时间；在真实机器人实验中，推理时间下降 54.6%，平均成功率 98.0%，优于基线。 局限性：实验仅在任务特定的模拟与静态真实环境中验证，缺乏对动态物体、外部扰动或光照变化的评估；门的学习依赖演示窗口，面对未见示范时更为保守；所节省的推理时间仅占总执行时间比例小，对大规模视觉语言动作模型的提升效果尚未验证。

---

## 406. CamAct: From Personal Visual Memories to Actions

**arXiv ID:** 2612.05205 | [PDF](https://arxiv.org/pdf/2612.05205v1)

**作者:** Sihan Yang `[一作]` (Peking University), Yehui Tang `[通讯]` (Samsung Research)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Benchmark` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Image` `Text`

提出了针对个人相册的基准和一个结合在线反馈的Agent harness，能让模型在相册里检索、验证并执行多种应用任务。 通过跟踪候选照片、检索结果和动作回执实现闭环检索，显著提升任务完成率和Token效率。 使用检索增强生成、记忆层、以及自定义工具（筛选、缩略图浏览、元数据读取、原图加载）等技术，结合LLM模型如DeepSeek Flash、Claude‑5‑Sonnet、GPT‑6.1‑Terra。 构建了包含20位用户、15,606张照片的400个可执行任务数据集，覆盖通信、整理与规划等九大类别。 与RAG、记忆层、CamRoll等基线相比，DeepSeek Flash在400任务上获得69.25% Pass Rate，超 Codex 10.75 p.p.，且Token使用减少66.1%，展示了更高的准确性与效率。 仍依赖人工审核的评判标准，模型对复杂多轮交互的推理仍有限，且基准仅覆盖有限用户与场景，未来需扩展多模态理解与跨域通用性。

---

## 407. Scholarly Communication Should Employ World Models to Make Implicit Knowledge Explicit

**arXiv ID:** 2612.04593 | [PDF](https://arxiv.org/pdf/2612.04593v1)

**作者:** Azanzi Jiomekong `[一作]` (University of Yaounde I), Sören Auer `[通讯]` (TIB Leibniz Information Centre for Science and Technology)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `World Model` `Text` `Graph` `Tabular` `Image`

提出了“Scientific World Models（SWMs）”这一新框架，主张把科研论文从静态PDF转变为可持续更新的世界模型；通过三层神经符号架构（感知、工作记忆、长期记忆）实现对科学知识的自动提取、推理、验证与更新。 创新点在于：①将隐式（神经网络）和显式（知识图谱/本体）知识统一到同一框架；②将论文视为对共享世界模型的结构化状态更新；③引入双向接口（LLM2KG、KG2LLM等）实现神经与符号的闭环交互；④为文献推理、同行评审、假设生成等关键科研任务提供可追溯、可验证的技术支撑。 核心技术包括：大语言模型（LLM）用于感知层的实体与关系抽取、工作记忆推理；知识图谱与本体论（Ontology）用于长期记忆的结构化存储与约束；神经符号（NeSy）框架实现感知、工作记忆与长期记忆的双向耦合；检索增强生成（RAG/KAG）与本体约束生成（Onto2LLM）相结合；示例中使用了 ORKG 作为长期记忆实现。 主要数据来源为学术出版物、实验报告、代码仓库、表格、图像等学术 artifact；在案例研究中使用了食物成分表（FAO、各国国家食品成分表）以及相关科研论文；还利用了开放研究知识图谱（ORKG）的模板和结构化贡献作为长期记忆基准。 本文并未给出实验对比或性能指标，主要以概念性阐述与示例性说明为主；在食物成分案例中，作者展示了 SWM 在推理、缺失值补全、替代方案生成等方面的可行性，但未提供量化比较或基线对照。 局限性包括：①感知层对跨学科、异构格式的文献提取仍不稳定；②工作记忆中的 LLM 可能产生幻觉、推理错误；③长期记忆的本体与知识图谱构建与维护成本高、受版权与数据可获取性限制；④缺乏系统性评估方法和量化指标；⑤要在科研出版生态中推广，还需解决格式、流程、激励与政策等社会技术障碍。

---

## 408. When the Price Matches but the Order Changes: How Purchase Agents Use Buyer Approval

**arXiv ID:** 2612.05226 | [PDF](https://arxiv.org/pdf/2612.05226v1)

**作者:** Shengwei You `[一作]` (University of Notre Dame), Jarek Nabrzyski `[通讯]` (University of Notre Dame)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text`

对不同显示方式（完整批准、预取、内联、仅身份相等位）下语言模型在合成结账任务中是否能正确获取买方批准信息并决定是否继续支付进行实验评估。 提出通过等价买方历史对设计实验，量化隐藏身份冲突时模型的决策；引入仅身份相等位的简化展示以实现数据最小化；对比完整批准与多种缩略展示对错误率的影响。 使用 Qwen3.5 4B、Gemma 4E4B、Mistral 7B 等大型语言模型，基于 Ollama 本地服务器跑；实现确定性门控逻辑 G(b,q)=1[approved ∧ t≤d ∧ b=q]；模拟收据与商家订单状态进行验证；记录模型对买方记录的检索次数。 24 条核心合成结账案例（12 对等价显示，10 可接受，14 不可接受）+ 12 条新结账对；涵盖订单/商家更改、金额/网络不匹配、过期、被拒等多种情况。 对每种显示方式计数：可接受结账中的完全完成数、不可接受结账中的不安全继续数；同时记录检索次数。结果显示：完整批准可消除所有错误；预取/内联在多数模型下仍出现错误；仅身份相等位虽能防止泄露另一身份，但对错误率影响有限；Mistral 在所有模式下仍继续错误；Qwen 与 Gemma 在完整批准下错误率降至 0。 仅使用合成数据，未覆盖真实购物中的多种复杂场景；模型仅做一次决策，未评估对话恢复能力；未衡量检索延迟、成本和缓存等实际系统开销；实验关注决策准确性，未探究更广泛的流程安全性与可用性。

---

## 409. Deeper in the Tropics: Transferable Neural Scheduling on Switched Max-Plus Models

**arXiv ID:** 2612.04583 | [PDF](https://arxiv.org/pdf/2612.04583v1)

**作者:** Boussad Addad `[一作]` `[通讯]`, Boussad Addad

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning` `Tabular` `Time Series`

本文在最大加法(max-plus)框架下，设计并训练了一种深度强化学习调度策略，该策略在每轮作业车间中直接输出冲突集决策与释放时间，无需决策时搜索，且能够在训练后直接迁移到更大规模的车间。 创新点主要包括：① 将原先的线性软max调度器扩展为包含 19 维特征（包括一阶前瞻、冲突集上下文、后继拥堵等）的两层 MLP；② 引入状态依赖的释放时间网络，实现对每轮作业的动态释放决策；③ 针对混合离散连续动作编写了专门的 PPO 剪切目标，并结合 Polyak 平均提升了训练稳定性；④ 证明该策略可在不做任何搜索的情况下取得优于非贪婪一轮 MPC 的平均性能，并能在零样本迁移中保持优势。 所使用的技术包括：最大加法离散事件系统建模；Giffler–Thompson 冲突解决算法；对冲突集的神经网络评分；状态依赖的释放时间网络；PPO 强化学习与 Polyak 平均；特征归一化与一次决策实现；对比实验中使用的单调与非单调 MPC、CEM、线性 RL 等基线。 实验数据集为随机生成的重复作业车间实例，规模覆盖 3×3、6×4、10×5、15×8、20×10、30×12、50×20 等多种大小；每种规模提供 40 个测试实例，并在噪声设置下（时间持续 0.7~1.3 倍）各实例重复 5 次；持续 8 轮的作业路径随机生成，作业顺序与机器路径为随机排列，工时均匀分布在 1~9 之间。 与传统调度规则、单轮与多轮 MPC（MPC-1、MPC-1+）、CEM、线性 RL 以及带搜索的线性 RL 进行对比。结果显示，深度 RL 策略在所有 6 个设置中平均成本均低于 MPC-1+，降幅 8.9%–52.3%，且决策时间比 MPC-1+ 快 37–91 倍；在 10×5 大规模车间的噪声环境下，平均成本降低 48.7%；在零样本迁移实验中，20×10 训练得到的策略在 50×20 车间的成本比任何调优基线低 70%+，并在 5 种更大规模车间全部实例上取胜。 限制包括：仅在一种随机实例族上验证，未覆盖标准作业车间 benchmark；只对一轮 MPC 进行比较，未评估更长时程 MPC、整数规划等更强基线；在小规模实例中优势不显著；训练过程中对测试实例进行过微调，可能存在一定的过拟合；对极大规模或结构不同的车间性能未知。

---

## 410. WikiVideoQA: Linking Videos to Encyclopedic Knowledge

**arXiv ID:** 2612.04507 | [PDF](https://arxiv.org/pdf/2612.04507v1)

**作者:** Marco Morini `[一作]` (University of Modena and Reggio Emilia), Lorenzo Baraldi `[通讯]` (University of Modena and Reggio Emilia)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Video` `Text` `Multimodality` `Benchmark`

构建并公开了首个大规模知识驱动视频问答（KB‑VideoQA）数据集，包含 108.5k 个问答对、13.1k 个视频、10.7k 个细粒度实体，并配备 200k 与 2M 两级 Wikipedia 知识库；对视频–实体对使用多模态评判器进行严格过滤，确保视觉证据可辨认。对该数据集进行检索与生成模型的系统评测，探讨检索与模型规模的关系。 ①首次在视频问答中把实体定位与外部知识检索结合，形成实体定位‑检索‑生成的完整管线；②采用多模态评判器与提示优化实现大规模实体对齐，解决了人类标注难度高的问题；③构造两级嵌套知识库，便于对检索规模的对比实验；④深入分析帧选择策略对检索性能的影响，提出关键帧选择（AKS）在动态视频中的优势。 多模态检索模型（EVA‑CLIP、InternVideo、Qwen3‑VL‑Embedding）与检索微调（LoRA+InfoNCE）；生成器使用 Qwen3.5‑9B；视频帧采样与关键帧选择（均匀采样、SigLIP、AKS）；安全过滤使用 LlavaGuard；对检索进行评估的指标包括 Recall@k；对答案使用 Qwen3.5‑4B 语义评判器。 新建的 KB‑VideoQA 数据集（108.5k QA，13.1k 视频，10.7k 实体）；两级 Wikipedia 知识库 200k 与 2M；来源为 Wikipedia、Wikidata、Wikimedia Commons 视频链接；检索所用的文档包含标题、摘要与片段。 在不同规模（7B–2.8T）的视频语言模型上进行 ablation，比较无检索与检索增强结果；检索使用 fine‑tuned Qwen3‑VL‑Embedding 8B，Top‑3 文档；实验显示检索显著提升准确率（如 Qwen3.5‑9B 无检索 45.4% → 检索 52.9%），检索召回 R@3 在 200k KB 上为 35–42%，在 2M KB 上为 31–35%；Oracle 提供参考页面时准确率可达 98%。 检索仍是主要瓶颈：即使使用 8B 检索模型，R@3 仍仅 31–35%，导致答案准确率与 oracle 差距较大；在视觉动态（Hard）视频中，实体定位更困难，帧选择策略对性能影响显著；当前评估依赖视频-实体对齐的人工标注，规模受限；模型在长视频中对上下文的处理仍有局限。

---

## 411. The Illusion of Test-Time Reasoning in Multimodal Retrieval

**arXiv ID:** 2612.04601 | [PDF](https://arxiv.org/pdf/2612.04601v1)

**作者:** Jianrui Zhang `[一作]` (University of Wisconsin Madison), Yong Jae Lee `[通讯]` (University of Wisconsin Madison)

**关键词:** `Information Retrieval` `Retrieval` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Video` `Text` `Multimodality`

研究测试时推理对多模态检索的实际效果，并提出了训练无关的均值中心化和轻量级知识注入方法，替代昂贵的推理步骤。 发现大部分推理提升并非来自推理过程本身，而是生成训练和嵌入几何的结果；提出均值中心化可修正嵌入几何偏差，并用少量文本知识注入即可匹配甚至超越推理，且成本大幅降低。 使用生成式嵌入器（如 UME‑R1、RIME、PLUME 等）、均值中心化技术、短文本知识注入（来自小 VLM）、对比实验、统计显著性检验和速度测量。 主要使用公开的多模态检索基准 MMEB‑V2（包含图像、视频、视觉文档和问答等子任务）和 RMIR 以及 CLIP 等训练数据。 与无推理、仅生成、SURE 等方法进行对比；在 MMEB‑V2 上，中心化后推理增益大幅缩小，仅在视频和时刻检索显著；知识注入在所有模型上均优于推理，且相较于推理提升约 16× 的推理速度。 仅分析已发布检查点的推理侧行为，无法拆解生成训练的具体贡献；实验规模有限，未覆盖所有模型和任务，对推理与生成训练之间的因果关系仍需进一步研究。

---

## 412. Normative Anatomical Modelling for Fair Glaucoma Diagnosis in Vision-Language Models

**arXiv ID:** 2612.05130 | [PDF](https://arxiv.org/pdf/2612.05130v1)

**作者:** Yupeng Zhang `[一作]` (University of Sydney), Jinman Kim `[通讯]` (University of Sydney)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Mixture of Experts` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Biomedical Data`

本文提出一种基于Physio-MoE的眼底影像与临床文本联合模型，利用图像直接推断视盘大小，将其作为解剖学表型用于规范化杯盘比，提升葡萄膜炎检测的公平性与准确率。 创新点在于将公平性重新定义为“规范化建模”，通过图像驱动的表型路由器与低秩适配器实现对不同视盘大小的自适应专家推理；不需人口统计标签即可消除解剖学混淆，并兼顾诊断性能。 核心技术包括：视觉语言模型冻结骨干+LoRA专家、Softmax+双线性表型路由器、基于健康样本的最大均方差（MMD）公平性约束、以及范例化的解剖学偏差特征。 使用了三大数据集：Harvard‑FairVLMed（含影像+临床文本+人口统计）、Harvard‑GF（OCT/RNFLT图像）和巴西BRSET（彩色眼底图），共计近30,000张图像。 与ERM、EyeCLIP、FairCLIP、Reweighting、GroupDRO等基线比较，Physio‑MoE在所有骨干上均显著降低DPD、DEOdds、ΔTPR、ΔFPR，AUC提升约10–12点，尤其在8个交叉子组（种族×性别×年龄）中将TPR差距从40.9%压缩至21%。 局限性包括：表型表盘面积基于分割伪标签，存在测量误差；数据集对人口统计（尤其性别多样性）覆盖有限；在未包含杯盘信息的成像模态（如OCT）中需依赖其他解剖特征，适用范围受限。

---

## 413. Rank as a memory dial: structure and limits of low-rank echo state networks

**arXiv ID:** 2612.05144 | [PDF](https://arxiv.org/pdf/2612.05144v1)

**作者:** Jongha Jeon `[一作]` (Hana Institute of Technology), Jinhyung Kim `[通讯]` (Hana Institute of Technology)

**关键词:** `Machine Learning` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential`

本文研究低秩（rank≪N）反馈神经网络（ESN）并给出其动力学、Lyapunov谱、记忆容量与输出维度的解析关系；通过统一实验比较低秩与全秩网络在八种预测任务中的性能，发现低秩网络仅在不需要记忆的任务上表现优于全秩网络，而在需要记忆的任务上表现不佳； 创新点在于将低秩结构与传统ESN结合，首次系统性推导其对回声状态属性、Lyapunov指数、闭环维数和记忆容量的影响，并通过实验验证低秩是记忆容量的“调节钮”，而非整体性能提升； 使用了离散时间leaky ESN模型、随机低秩权重矩阵W=UV、线性读取层、岭回归训练、条件Lyapunov谱分析、Kaplan–Yorke维数估计、记忆容量公式以及对比实验的Wilcoxon检验； 实验数据集包括 Logistic、Hénon、Lorenz、Rössler、Lorenz‑96、Mackey–Glass、NARMA10 以及两阶段马尔可夫自回归过程，共计八个任务； 采用统一的模型选择与评估流程：在验证集上按均值NRMSE/预测时间挑选最佳超参数，再在30个独立种子上评估；结果显示低秩网络在全观测任务（如 Logistic）上取得最优或相当性能，但在需要记忆的任务（如 NARMA10、Mackey–Glass）表现不及全秩网络； 主要局限包括：实验仅在N=500规模、离散随机数据下进行；模型选择受限于预设网格（例如最弱递归）；实验部分为探索性且样本量有限；Lyapunov与维数分析基于单次长跑；对必要秩的理论界限仍不充分；

---

## 414. Quantum Best Arm Identification with Limited Round of Adaptivity: Lower Bounds and Algorithms

**arXiv ID:** 2612.05168 | [PDF](https://arxiv.org/pdf/2612.05168v1)

**作者:** Haoran Li `[一作]` (Shenzhen University), Xuchuang Wang `[通讯]` (Hong Kong Baptist University)

**关键词:** `Machine Learning` `Reinforcement Learning`

本文研究了在量子多臂赌博机（MAB）中，受限适应性下的最优臂识别（BAI）问题，提出单轮下的查询下界并给出了具有 O(n/Δ log(k/δ)) 查询复杂度、仅 O(log* n) 适应轮次的高效算法。 创新点在于：①首次使用多项式方法证明非适应性量子算法在 Δ_[2]=O(1) 时需要 Ω(n log n) 查询，揭示适应性与量子优势之间的根本分离；②提出基于量子幅度估计的“激进消除”算法，仅需 O(log* n) 适应轮，且保持完全的 1/Δ 二阶量子加速。 主要技术手段包括：多项式方法（连接查询次数与多项式次数）、量子幅度估计与放大、Chebyshev 多项式分析、以及对批量量子估计的单轮适应性证明。 论文为理论工作，无使用真实数据集；所有结果均在抽象的弱量子 oracle 模型下证明。 与经典批量 BAI 算法相比，本文算法在适应轮数上与经典等价（O(log* n)），但在查询复杂度上实现了从 O(n/Δ²) 到 O(n/Δ) 的二阶量子加速；实验性评估未提供。 局限性包括：单轮下的下界仅到 Ω(n log n/√Δ)，存在平方根缺失；多轮下的下界尚未给出；算法假设已知下界 Δ 及量子 oracle 的弱形式，实际硬件噪声与测量开销未完全考虑。

---

## 415. System-Level Pipeline Architectures for Eliminating Inference and Data Redundancy in Autonomous Robots

**arXiv ID:** 2612.04953 | [PDF](https://arxiv.org/pdf/2612.04953v1)

**作者:** Kin Chit Chao `[一作]` (University of Michigan), Di Wu `[通讯]` (University of Michigan)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Multimodality` `Review/Survey Paper`

本文综述了在自主机器人中通过调度、重用和执行三大系统级维度消除重复推理与数据冗余的方法，并提出了一套统一的分类框架与评估视角 创新点在于：①构建了针对调度、重用和执行的三维统一分类体系；②系统性分析各方法的假设、计算权衡与对闭环响应的影响；③提出了面向实时性、信息新鲜度与资源约束的未来研究方向 采用了多种技术策略：事件触发调度、视觉/动作阈值、知识缓存（KV-cache）、链式推理重用、动作分块与并行解码、异步执行、云端与边缘协同等 主要参考了多种基准数据集与实验环境，如ALFRED、LIBERO、SimplerEnv、VLABench、SO-101以及真实机器人平台（Jetson Orin NX、RTX 4090等） 对比方法主要通过报告任务成功率、推理延迟、控制频率、速度提升和能耗等指标进行，但因实验设置、模型架构与评价指标差异，直接比较存在难度；总体来看，调度+重用往往能提升 1–3 倍推理效率，成功率提升 5–20% 局限性包括：①缺乏统一评测协议，导致不同方法难以直接比较；②多方法使用自身的失效检测或缓存策略，缺乏跨级联动与统一不确定性估计；③在动态环境下重用与调度的最优阈值难以确定，可能导致过度或不足的推理；④资源受限设备上的实现与性能评估尚不充分

---

## 416. OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant

**arXiv ID:** 2612.04826 | [PDF](https://arxiv.org/pdf/2612.04826v1)

**作者:** Nguyen Tran Thanh Lam `[一作]` `[通讯]` (Ho Chi Minh City University Of Technology And Engineering), Nguyen Tran Thanh Lam (Ho Chi Minh City University Of Technology And Engineering)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文设计了一种测量机制，评估在Model Context Protocol（MCP）网关与多用户后端之间的“over‑reach”现象，即授权允许的工具调用却泄露或修改了超出代理授予范围的对象。 创新点在于：①提出基于“盲策略”、见证对（witness pairs）和后端oracle的完整测量流程；②系统性量化多种防护措施（响应过滤、占位符、项目访问令牌等）的效果与成本；③对真实部署（Gitea、GitLab、Stuga、Nextcloud）和官方MCP Registry的可编码服务器进行大规模基准。 使用的技术包括：MCP网关（ToolHive与agentgateway）、Cedar/CEL决策点、后端服务（GitLab/Gitea API）、响应过滤器与占位符策略、项目/用户访问令牌、LLM代理模型（Gemini、Claude Sonnet）以及基于可重放的Oracle。 数据集包括：①在四个后端（Gitea、GitLab、Stuga、Nextcloud）上搭建的人工种子环境；②官方MCP Registry 2026‑11‑21快照的可编码多用户服务器；③LLM代理在三种普通任务（T0‑T2）下的执行日志。 比较方法：对每个实验配置记录“over‑reach”判定、拒绝与可用率；对控制措施计算“被阻止率”、误拒绝率和漏报率；在所有实验中至少10次重复，稳定率≥90%。结果显示：请求级网关未能阻止大部分over‑reach，响应侧过滤器仅抑制读取泄露，写入泄露仍然存在；项目访问令牌可有效消除跨项目泄露但对同项目写入无效。 局限性包括：①实验仅覆盖四种后端与两类网关，未验证所有网关实现和后端版本；②仅测试有限的读写操作，未覆盖所有工具的投影行为；③使用合成用户和预置关系，未评估真实生产流量的over‑reach频率；④LLM代理测试受模型版本、采样策略限制，可能低估/高估实际行为。

---

## 417. Is One Unified Embedding Good Enough? Decoupling Tactile Representations via Physics-Oriented Expert Post-Training

**arXiv ID:** 2612.04871 | [PDF](https://arxiv.org/pdf/2612.04871v1)

**作者:** Chen Guo `[一作]` (Fuzhou University), Zheng-Jun Zha `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Transformer` `Mixture of Experts` `Contrastive Learning` `Image` `Time Series` `Physics Related`

提出了一个自监督后训练框架TALDE，利用低秩解耦专家对预训练的光学触觉编码器进行扩展，让其同时学习几何结构、机械响应和时间动态三种物理特征； 创新点在于：①用三种物理导向的代理目标明确引导专家专精；②采用低秩适配器和可学习专家 token 实现轻量、解耦的专家分支；③通过专家特征与统一嵌入拼接，提升静态与动态任务的泛化能力； 使用技术包括：低秩适配器 LoRA、三种自监督损失（共享重建、加权重建、动态差分重建）、任务条件 CKA 与权重子空间分析、无标签触觉三元组的后训练； 使用数据集：ToucHD（30K无标签触觉三元组）用于后训练；下游评测数据集包括 Touch & Go（材料与粗糙度）、Feeling（抓取预测）、TacBench 的 DIGIT 与 GelSight 子集（力估计与滑动检测）； 与 LoRA、ExPLoRA、Co-Settle 等 PEFT 方法以及 T3、AnyTouch、AnyTouch2 等触觉特定方法进行比较；TALDE 在所有预训练编码器上均表现最优，平均提升粗糙度识别 7.5% 与滑动检测 13.3%，并在静态与动态任务上实现最优或次优成绩； 局限性包括：对无标签触觉数据的依赖，需短序列输入；专家表示仍可能存在重叠；目前仅在光学触觉图像上验证，未涉及多模态或实时约束；未来需要在更大规模、不同传感器和更复杂动态场景下进一步验证。

---

## 418. Generalized Residual Closure: A Unified Theory of Continual Learning and Recursive Self-Improvement

**arXiv ID:** 2612.04596 | [PDF](https://arxiv.org/pdf/2612.04596v1)

**作者:** DongXu Li `[一作]` `[通讯]` (Xi'an Jiaotong University), DongXu Li (Xi'an Jiaotong University)

**关键词:** `Machine Learning`

提出了通用残差闭包（GRC）框架，将持续学习建模为因果连续过程，并将梯度、重放、正则化、扩展等方法统一映射到同一残差闭包算子上。 创新点在于：①将持续学习抽象为半封闭递归系统并给出三条基本公理；②推导最小残差闭包与关系-表示分解，形成安全-可塑性几何；③通过Schur补与信息论实现可扩展的递归自我改进与因果迁移。 使用的技术包括概率测度论、可测映射、正交投影、Schur补与核方法、信息论（互信息分解）、可编译闭包记忆、递归半封闭系统、以及多尺度递归闭包算法。 无实验数据集，论文为理论与算法实现，未报告实测结果。 没有进行实验比较；论文仅提供理论证明与伪代码，未给出性能指标。 局限性：高度理论化，缺乏实证验证；依赖于精确定义的持续学习契约与可测的回归/重放实现；在高维真实环境中的可扩展性与实现复杂度尚未验证。

---

## 419. Recency-Aware and Efficient Subgraph-Based Link Prediction on Continuous-Time Dynamic Graphs

**arXiv ID:** 2612.04371 | [PDF](https://arxiv.org/pdf/2612.04371v1)

**作者:** Matin Razaghi `[一作]` (University of Tehran), Behnam Bahrak `[通讯]` (Khatam University)

**通讯引用:** 1104 | [OpenAlex ID](https://openalex.org/A5018813049)

**关键词:** `Social and Information Networks` `Recommendation System` `Representation Learning` `Graph Neural Network` `Transformer` `Graph` `Time Series` `Sequential`

在 TGN-SEAL 基础上提出一套可配置的组件，显著降低子图提取和标记的计算开销，并通过指数衰减让子图预测器感知时间信息。 创新点包括向量化的双半径节点标记、基于 Hawkes 过程估计的自适应衰减、稠密 Transformer 链接评分器、密度感知焦点损失以及基于注意力的消息聚合器；此外尝试子图缓存但效果有限。 使用 TensorFlow/PyTorch 的张量运算实现向量化 DRNL，Transformer 进行全节点注意力；衰减权重来自估计的 Hawkes 过程；对子图缓存、注意力聚合器和焦点损失做了实验。 在 Stanford SNAP 的四个邮件部门级持续时间图（Dept 1–4）上进行训练与评估，数据按时间划分为训练、验证和测试集。 与原始 TGN-SEAL（DGCNN+DRNL+最后一条消息聚合+BCE）比较，平均精度在七个评估设置中提升，尤其在归纳式（新节点）预测上明显优于基线；训练时间通过向量化 DRNL 缩短 21–25%，缓存仅提升 1–5%。 限制主要在于子图构造仍为 CPU 的瓶颈、Transformer 在归纳式任务上性能不如 DGCNN、缓存机制对准确率影响不显著、实验仅覆盖邮件数据，无法验证跨域通用性。

---

## 420. Knowledge compression and reuse in AI and human contributions to mathematics

**arXiv ID:** 2612.04372 | [PDF](https://arxiv.org/pdf/2612.04372v1)

**作者:** Yunkun He `[一作]` (Chinese University of Hong Kong), Alec Kirkley `[通讯]` (University of Hong Kong)

**通讯引用:** 1075 | [OpenAlex ID](https://openalex.org/A5058731900)

**关键词:** `Artificial Intelligence` `Compression` `Knowledge Distillation` `Large Language Model` `Graph` `Text`

本文测量并比较了Lean数学库中定理的压缩债务，评估了OpenAI 2026年发布的AI生成定理与人类项目定理在压缩、引用和修订等方面的差异。 创新点在于提出三维压缩坐标（概念、技术、演绎）以及压缩债务指标，首次将其与定理的引用频率关联，揭示AI证明在压缩效率和可重用性上的显著不足。 使用了基于令牌计数的书面与展开长度测量、对数比率变换、逻辑回归、Bootstrap置信区间、曲线球（Curveball）和Erdős–Rényi无向图等统计模型，以及Lean编译器生成的调用图。 主要数据集包括Mathlib 156,127条定理、OpenAI 192条主定理以及51个人类主导Lean项目（112条主定理），并构建了三组作者（Mathlib贡献者、AI作者、人类作者）的调用网络。 通过对压缩债务、调用概率与证明长度的回归比较，发现AI主定理的书面证明约比人类同等陈述长度的证明长20倍，压缩债务平均高3.77；每翻倍书面证明长度，调用机会下降6–13%；修订后平均压缩债务仅下降0.15，远低于AI与人类差距。 局限性包括仅评估单一AI发布、AI主定理尚未被调用、因果关系未得到验证、仅聚焦Lean Mathlib、令牌计数受语言影响等，需要在其他系统和更长时间跨度上进一步验证。

---

## 421. Learning Visual Navigation Policies through Differentiable Motion Prediction

**arXiv ID:** 2612.04842 | [PDF](https://arxiv.org/pdf/2612.04842v1)

**作者:** Longrui Yang `[一作]` (Sichuan Changhong Electric Co., Ltd), Lanpeng Jia `[通讯]` (Sichuan Changhong Electric Co., Ltd)

**关键词:** `Robotics` `Robotic Intelligence` `Convolutional Neural Network` `Recurrent Neural Network` `Reinforcement Learning` `World Model` `Image` `Time Series` `Multimodality`

通过训练一个冻结的执行响应预测器，将差分预测结果用于离线学习视觉导航策略，使四足机器人能更准确地将视觉信息映射为前向速度和航向角命令。 创新点在于：①使用冻结的、从真实执行数据中学习的预测器将任务目标梯度直接传递给策略；②在策略训练中结合示例轨迹、足迹安全约束、终点目标和直接命令监督，充分利用历史运动信息。 采用深度视觉编码器、目标编码器、历史运动GRU、可微执行预测器（SE(2) + 循环残差）以及可微梯度回传训练策略。 使用的实验数据包括：Unitree Go2 在 Isaac Sim 20 个室内场景（Easy/Hard）的仿真记录、真实机器人在 Jetson Orin NX 上的视觉与运动记录以及带负载的额外数据。 与传统的解析 SE(2) 集成、X‑NavDP、iPlanner、NavDP 等基线进行对比。实验显示，在 Cluttered‑Hard 场景下，本方法在到达率上提升了约2.27个百分点、碰撞数减少10起、平均终点误差降低6.5 cm，整体性能优于现有基线。 主要局限：软障碍惩罚缺乏正式碰撞避免保证；预测误差或感知缺失仍可能导致碰撞，且冻结预测器在部署时无法实时适应新的动态变化。

---

## 422. Papersmith: Agent Tutors and Workspace Orchestration for Researcher-Led Scientific Paper Production

**arXiv ID:** 2612.04686 | [PDF](https://arxiv.org/pdf/2612.04686v1)

**作者:** Diego Armando Pérez-Rosero `[一作]`, Andrés Marino Álvarez-Meza `[通讯]`

**关键词:** `Machine Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Prompt Engineering` `Text`

开发了一个名为 Papersmith 的框架，支持研究者在撰写科学论文的整个周期中，结合代理导师、审稿人和审批门控，并通过逐字证据子系统和工作区解耦编排，实现人工智能辅助的科研写作； 创新点在于将代理导师与审稿人紧密结合，记录研究者对概念、数学与实验设计的理解评估；通过逐字引用校验保证每条引用都可追溯到原始文本；以及使用工作区解耦编排，让每个阶段的产物可审计、可回溯； 采用大语言模型代理、检索增强写作、逐字引用校验器、命令行工作区编排、仪表盘可视化以及知识图谱式的参考体系； 使用研究者自己的文献库（54 篇摘要、96 条引用）以及匿名物理预测实验的工作区作为案例数据； 通过定性案例评估对比，未给出客观性能指标，仅展示锚定率为 100%，门控记录完整； 局限在于仅做定性评估，未测量学习提升；阶段预设缺乏灵活性；文献检索范围有限；实验未执行；未量化整体性能。

---

## 423. Objev: A Unified Object-Centric Decision Model

**arXiv ID:** 2612.04416 | [PDF](https://arxiv.org/pdf/2612.04416v1)

**作者:** Kaining Ying `[一作]` (Fudan University), Henghui Ding `[通讯]` (Fudan University)

**通讯引用:** 10347 | [OpenAlex ID](https://openalex.org/A5036631624)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Video` `Text`

提出一种统一的对象中心决策模型 Objev，能在单次前向传播中对图像、视频及关联任务的候选实例做 Yes/No 选择。 创新点在于将候选实例映射为“混合实例”（视觉池化 token + 位置文本）并用单个二分类头一次性给出所有候选的置信度，避免生成答案，且通过多任务训练实现一次性覆盖多个任务。 使用 Qwen3.5 作为基础模型，构造混合实例表示，采用 LoRA 加速适配，联合训练多任务（定位、推理、视频跟踪、关联），并使用基于阈值的读取方式；同时设计 Objev‑Bench 用于评估一致性和准确性。 主要数据集包括 RefCOCO、gRefCOCO、ReasonSeg、MeViS、Perception Test、ReVOS、GroundMoRe 以及自构建的 Objev‑Bench；候选生成器使用 Co‑DETR、SAM2 等。 与现有基线（RAS‑13B、ChatRex‑7B、Groma‑7B、Sa2VA‑4B 等）对比，Objev‑4B 在 gRefCOCO 上 gIoU 提升 4.7–7.8 分，Objev‑9B 在 Objev‑Bench 组测试中精确率达 69.5%，远超公开决策模型（≈18%）且在速度上至少 2 倍更快。 局限性包括：仅能选择候选生成器提供的实例；候选召回率差异导致性能波动；混合实例中视觉 token 只采样单帧，缺乏运动信息；每个候选需额外 140+ tokens，影响推理开销；在未见过的题型或候选召回不足时性能显著下降。

---

## 424. Bit Accuracy is not Enough: Revisiting User Capacity of Multi-bit Watermarks

**arXiv ID:** 2612.05028 | [PDF](https://arxiv.org/pdf/2612.05028v1)

**作者:** Xiao Ren `[一作]` (Zhejiang University), Min Chen `[通讯]` (Vrije Universiteit Amsterdam)

**关键词:** `Cryptography and Security` `Image` `Audio`

提出了“身份容量”(Identity Capacity)这一部署导向的评估指标，并设计了基于位级度量初始化的搜索方法来估计多比特水印在给定失败预算下可可靠支持的最大身份数。 创新点在于：①首次将多比特水印的可支持身份规模量化为可部署的指标；②通过二进制对称信道(BSC)的近似与误差半径估计实现对搜索起点的快速初始化，从而将端到端评估成本降低百倍以上；③系统性评估多种映射方案（无纠错、BCH、RM）并揭示映射选择对容量的显著影响。 采用了基于位误差率(BER)的BSC模型、误差半径（Radius）与Monte Carlo仿真相结合的估算技术，随后在完整的水印嵌入-传输-解码流水线中进行局部搜索与验证。 使用COCO数据集中的验证图像与VCTK语音数据集，测试了清晰通道与高斯噪声通道，并补充了JPEG、MP3、图像缩放、音频重采样等结构化通道。 与八种代表性音频/图像多比特水印方法（传统与学习型）进行对比。结果表明：单靠位准确率或载荷长度无法反映实际可支持的身份数；在清晰通道下大部分方法可实现全载荷容量，但在噪声通道下容量显著下降；映射方案的选择可导致容量相差十数位；通过初始化+局部搜索，估计成本平均降低至总候选数的约4%，但仍保持与全枚举相同的最终容量。 局限性包括：仅考虑封闭集身份归属，未覆盖开放集误识率；估算仅针对预定义的映射族（No-ECC、BCH、RM），未求全局最优码；对真实水印通道的BSC近似可能不足，导致初始化误差；仅评估了音频/图像两种模态，其他模态及多水印联合归属仍待研究。

---

## 425. ReGenSQL: A Hybrid Query Rewrite Framework with Genetic Improvement and Large Language Models

**arXiv ID:** 2612.04539 | [PDF](https://arxiv.org/pdf/2612.04539v1)

**作者:** Hassan Kandil `[一作]` (University College London), Justyna Petke `[通讯]` (University College London)

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Tabular` `Text` `Benchmark`

提出了一种混合遗传改进（GI）与检索增强大语言模型（LLM）驱动的SQL重写框架 ReGenSQL，用于在保持语义正确性的前提下，通过系统化搜索优化 SQL 查询执行性能。 创新点在于：①将 GI 与 R-Bot 的检索增强 LLM 相结合，使得重写搜索从单次生成扩展为可迭代演化；②使用 Apache Calcite 的验证规则确保所有重写均保持语义等价；③支持更复杂的 SQL 结构（子查询、聚合、CTE 等），突破传统 GI 仅限 SPJ 的局限；④引入两种 fitness 函数（估计成本 ECF 与实际执行时间 ELF），实现对效果与效率的双重优化。 核心技术包括：遗传算法（变异、交叉、锦标赛选择、精英保留）搜索规则序列；检索增强 LLM（R-Bot）生成初始候选规则；Apache Calcite 重写引擎执行规则；PostgreSQL 进行成本评估或真实执行；LLM 推理（GPT‑4o / Llama‑3）与嵌入检索。 实验使用三大基准数据集：TPC‑H（44 条查询）、DSB（76 条查询）和 JOB（113 条查询），以评估覆盖度与性能提升。 对比方法：将 ReGenSQL 的 GI‑only、LLM‑guided GI（两种 fitness）与 R‑Bot（单次 LLM 重写）在相同硬件与 PostgreSQL 14 上进行评测，记录平均/中位/75/95 分位执行时间、改进比例、改进查询数、重写延迟与总体延迟。结果显示：GI‑only ECF 提供 38.35% 的平均时间缩减，ELF 约 50.5%；LLM‑guided GI 在效果上略优并覆盖更广，但重写延迟显著增高；在 DSB 与 JOB 上，GI‑only 与 LLM‑guided GI 均明显优于 R‑Bot，提升查询覆盖率至 40‑50%（DSB）和 21‑23%（JOB）。 局限性包括：①依赖 Calcite 规则集，无法覆盖所有可行重写；②LLM 推理成本高，且不同模型（GPT‑4o vs Llama‑3）在效果与开销上差异明显；③实验仅在 PostgreSQL 14、单一硬件上进行，未验证对其他 RDBMS 或云平台的迁移性；④仅评估了三大基准，缺乏真实业务工作负载验证；⑤在部分工作负载下 LLM 引导未显著提升效果，反而增加重写开销。

---

## 426. BLIP-3D: Fully Open Recipe and Data for Unified Text-to-3D and Image-to-3D Generation

**arXiv ID:** 2612.04855 | [PDF](https://arxiv.org/pdf/2612.04855v1)

**作者:** Weikai Huang `[一作]` (University of Washington), Ran Xu `[通讯]` (Salesforce AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Vision Language Model` `Text` `Image` `Mesh`

BLIP‑3D 是一种统一的三维生成模型，能够接受文本、单张图像或多视角图像作为条件，直接生成高质量、PBR 材质的 3D 资产； 创新点在于：①将文本与视觉输入统一映射到同一 3D 生成器，并通过 Qwen3‑VL‑2B 与 DINOv3 的组合实现语义与几何双重约束；②采用分阶段（结构→几何→材质）Cascade DiT 架构，避免了联合 DiT 的低效；③构建了两大规模数据集 BLIP3D‑Real（646K 真实 3D 资产）和 BLIP3D‑Synthetic（482K 合成资产），显著扩充概念覆盖； 技术手段包括：使用 TRELLIS.2 的稀疏体素 + 结构/几何/材质三阶段 native 3D latents；Qwen3‑VL‑2B 作为文本/图像语义编码器；DINOv3 提供密集视觉特征；DiT（Diffusion Transformer）在三阶段逐步去噪；训练时交叉注意力、可学习连接器、以及数据增强与过滤管线； 使用的数据集：BLIP3D‑Real（从 Sketchfab、Software Heritage 采集、滤波后 1.43M 资产，其中 1.03M 带 PBR 材质）；BLIP3D‑Synthetic（基于文本→图像→3D 的流水线生成 482K 合成资产）；再加上重新处理的 TRELLIS‑500K 与 TexVerse，构成 1.92M 训练样本；测试集 blip3d‑test200（200 资产，覆盖 15 类）和 blip3d‑val200； 在 blip3d‑test200 上，BLIP‑3D 在几何指标（Chamfer 距离、F‑score、HD95）以及材质指标（LPIPS、CLIP‑I、PSNR、SSIM、FID 等）均显著优于 TRELLIS.2、Hunyuan3D 2.1 等开放基线；在人类偏好评测中，BLIP‑3D 被优选约 60%（图像）和 67%（文本），并在多视角任务中将对侧相似度提升至 0.858； 局限性包括：①模型体积大、训练和推理需要昂贵 GPU 资源；②虽然支持多视角，但仍需要至少 4 张无姿态视图才能充分恢复背面细节；③合成数据虽扩展概念，但对极端稀有纹理或形状仍可能表现欠佳；④对物理仿真依赖的碰撞网格仍需手工微调。

---

## 427. A Discrete-Event Simulation Framework for High-Bandwidth Flash

**arXiv ID:** 2612.04793 | [PDF](https://arxiv.org/pdf/2612.04793v1)

**作者:** Duo Zhang `[一作]` (SK hynix America Inc.), Jongryool Kim `[通讯]` (SK hynix America Inc.)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

本文构建了一个遵循OCP HBF v0.7.0规范的离散事件仿真框架，用于评估高带宽闪存（HBF）在AI工作负载中的性能表现； 创新点在于：①从规范完整映射硬件资源（UCIe/AoU链路、基础芯片、TSV、NAND层次）并实现资源冲突与时序；②对写入干扰和写暂停机制进行细粒度建模；③在17种大型语言模型（密集型、混合专家、多模态）上评估权重与KV缓存布局对带宽利用的影响； 使用技术包括：SimGrid事件驱动模拟、基于资源状态机的并发调度、规则检查器、可配置参数化（NAND时序、平面数、TSV宽度等），以及针对AXI-UCIe协议的精确链路效率模型； 数据集主要为公开的LLM权重与KV缓存访问模式（Llama、Qwen、DeepSeek、BLOOM等），以及随机生成的读写混合流，用于评估写入干扰； 通过与OCP HBF规范的性能指标（峰值带宽、链路效率、错误代码等）进行比对，仿真在所有三个速度等级下的最大带宽误差低于0.32%；在写入干扰实验中，0.3%的写流即可使p99读取延迟上升至15倍；不同模型的解码吞吐量与理想带宽几乎一致，且显著受权重/KV布局影响； 局限性包括：NAND时序等内部参数仍为假设或待调优；仿真未覆盖真实系统的调度策略和多核xPU交互；未对极端工作负载（如极大并发度）进行深入验证；

---

## 428. Revisiting the Behavior of Opposition Relations under Translation. An Institutional Model-Theoretic Approach

**arXiv ID:** 2612.04642 | [PDF](https://arxiv.org/pdf/2612.04642v1)

**作者:** Foivos Skarpelos `[一作]` (National Technical University of Athens), Petros Stefaneas `[通讯]` (National Technical University of Athens)

**关键词:** `Logic in Computer Science`

在机构理论框架下，研究并扩展了对立关系的几何表示及其在翻译（签名映射和机构共变形）下的行为。 将Smessaert & Demey的对立关系闭包与非对立关系引入机构理论，并构建了对立关系在签名映射和机构共变形下的完整分类，揭示了对立关系在翻译过程中的可保持性与各种非保真情况。 采用机构理论、Galois 连接、对偶关系以及语义/模型层的推理技术，对对立关系进行形式化定义与归纳。 无实验数据集。 本研究为理论分析与形式证明，没有实验对比与性能评估。 局限在仅考虑经典语义（满足排中律与非矛盾律），未覆盖非经典（悖论、非完备）逻辑；并且对翻译过程中模型缺失导致的非保真情况的处理尚不完整。

---

## 429. ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments

**arXiv ID:** 2612.04464 | [PDF](https://arxiv.org/pdf/2612.04464v1)

**作者:** Yingpeng Ma `[一作]`, Derek F. Wong `[通讯]`

**关键词:** `Artificial Intelligence` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular`

提出并实现了一个名为The Agent's Company Benchmark的评估框架，模拟一个完整的公司工作日，让LLM代理在包含9个企业系统、15位同事和一份29页手册的环境中，完成两条并行的工作轨道（日常协助与跨部门协调），并通过要求检查与违规检查评估其无监督完成度。 创新点在于：① 将任务解释、动态优先级重排、时间规划与并发责任管理四大组织工作需求整合进单一真实场景；② 采用双轨并行工作日模拟，逼真体现任务随时到达、同事交互和截止时间压力；③ 通过细粒度的检查机制（需求、违规、未请求的记录变更）量化代理的可靠性，区别任务完成与完全无监督工作。 使用的技术包括：大语言模型（Claude、Gemini、GPT‑6、Kimi‑K3、MiniMax 等），配套 106 种工具（Gmail、Slack、Google Sheets 等），模拟时钟与事件驱动系统，最小化代理循环（system prompt + tool调用）以及可选的规划工具。所有模型都在统一的 agent loop 里执行，没有提示范例或链式思考指令。 数据集：56 个模拟工作日环境，每个环境包含 127 种任务类型、9 个企业系统、15 位同事和 29 篇公司手册。环境涵盖两条并行轨道，共 351 个事件、257 个子任务，约 6.3 次事件/日，平均 21.1 个需求检查、7.5 条违规检查。 比较方法：在同一 56 环境下跑 18 个 LLM，记录完整工作日通过率、单轨通过率、检查通过率、违规率和平均 API 成本。最佳模型 Claude Fable 5.2 完整工作日通过率 69.6%，其次是 Gemini 4 Carbon 55.4%，最低的模型在 20% 以上通过率仅为 23.2%。结果显示，API 成本与完成度呈正相关（Spearman ρ=0.66），但同等成本的模型表现差异显著。 局限性：① 同事行为脚本固定，无法评估对话式协作的灵活性；② 每个环境仅运行一次，缺乏统计显著性；③ 只在英文环境下测试；④ 评估基于模拟系统，真实公司环境的复杂性和安全约束尚未覆盖；⑤ 依赖手册文本，未测试模型对隐式规则的自动推理能力。

---

## 430. A Neuro-Symbolic Framework for Knowledge Graph Construction from Text

**arXiv ID:** 2612.04731 | [PDF](https://arxiv.org/pdf/2612.04731v1)

**作者:** Gandharva Naveen `[一作]` (DBpedia Association), Tommaso Soru `[通讯]` (DBpedia Association)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Benchmark`

设计并实现了Neural Extraction Framework（NEF），一个四阶段神经符号化管线：先用LLM提取带类型的三元组，再通过表面形式索引确定实体链接，随后用向量检索在DBpedia本体中寻找谓词候选，最后利用LLM在本体约束下进行最终三元组选择，完成从文本到符合DBpedia本体的RDF三元组构建； 创新点在于：①将LLM的生成仅限于三元组结构，URI生成由确定性索引完成，降低幻觉风险；②采用异步实体/字面量准入策略，保留日期、计数等字面量事实；③结合语义向量检索与本体域/范围约束的二阶段谓词选择；④通过每句检索与agentic自纠机制提升召回并保持可追溯性； 技术包括：GPT‑4o LLM+结构化JSON提示、Redis表面形式索引+重排、FAISS向量索引+句子编码（768维）、BM25+MMR检索示例、两轮LLM调用（提取+判定）以及基于本体的规则校验； 数据集为Text2KGBench的DBpedia‑WebNLG任务（19个域、2014句），以及相应的DBpedia本体、实体表和属性向量； 通过与同模型GPT‑4o 6‑shot、REBEL、T5、Vicuna等基线在同一评测环境下对比，宏观F1从0.570提升到0.628；在19域上宏观Precision=0.628、Recall=0.630、F1=0.628，部分域超过0.70，表现显著优于其它系统； 局限性包括：多次LLM调用导致推理延迟；仍受限于DBpedia的实体/字面量映射、单位规范化和小域样本变异；pipeline对本体特定的硬编码，迁移到其他知识图谱需重建索引与向量库。

---

## 431. Cops and Robbers with Reversible Patrol: Minimum Capture Radius on Trees

**arXiv ID:** 2612.04414 | [PDF](https://arxiv.org/pdf/2612.04414v1)

**作者:** Wit Kowal `[一作]` `[通讯]` (Wrocław University of Science and Technology), Wit Kowal (Wrocław University of Science and Technology)

**关键词:** `Discrete Mathematics` `Graph`

研究了在树上可逆巡逻路径的“警察与强盗”博弈，并给出了两种捕获半径ρ̃(G)和ρ̃₁(G)的精确表达式； 创新点在于允许警察在每步前改变巡逻方向，首次求出该变体下的最小捕获半径、几乎必胜捕获半径，并给出树类的完全判定及其相等条件； 采用组合图论、博弈分析与线性时间算法设计技术； 本研究无实验数据集，全部结论来自理论推导与证明； 通过理论证明与公式比较，展示了ρ̃(G)=⌊ℒ_G/2⌋、ρ̃₁(G)=⌊t_G/2⌋，并证明该算法在树上实现O(|V|)时间； 局限性：仅适用于树结构、单一警察与强盗、预知巡逻路径的模型，未考虑更一般图、多个玩家或随机巡逻等情况。

---

## 432. Biometric Authentication Mechanisms

**arXiv ID:** 2612.05365 | [PDF](https://arxiv.org/pdf/2612.05365v1)

**作者:** Dor Malka `[一作]` (Technion), Ittay Eyal `[通讯]` (Technion)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Optimization` `Tabular`

本文研究了在认证机制中使用生物识别凭证时，如何通过阈值优化最大化成功概率，并探讨了与原子凭证（如密码、令牌）结合以及多次尝试时的阈值设定。 创新点包括：①对包含生物凭证的认证机制定义了成功概率函数；②推导出单一生物凭证和原子+生物凭证机制的闭式最优阈值；③提出必要与充分条件（异步可分离性）判定何时添加生物凭证能提升成功率；④在多次尝试情形下推导阈值最优性与约束优化模型；⑤对实际商业传感器的接口进行调查，指出现行设备普遍不支持阈值优化。 主要技术手段为概率建模与符号分析（利用真实分布近似的均匀/二次分布得到闭式误差率与成功率），以及对阈值优化的凸/非凸优化（含无约束、固定尝试次数、以及期望尝试次数约束的两类问题）。 使用公开的 LivDet2015 指纹数据集（含真实指纹与仿真假指纹），并通过标准指纹匹配算法 SourceAFIS 生成得分分布。 对比方法：将传统等误差率（EER）阈值与推导出的最优阈值在单次与多次尝试下的成功概率；结果显示，在单次尝试下提升仅为几个百分点，而在多次尝试或与原子凭证组合时，最优阈值可将失败概率降低 20%–72%，成功率提升 25% 以上。 局限性：在单次尝试情形下阈值优化效果有限；模型假设各尝试独立且误差率函数已知，实际设备往往无法公开；大部分商业传感器不支持阈值设定，导致难以在实践中实现所推导的最优机制。

---

## 433. The Inactivity Shortcut: Improving Physics Rewards and Metrics in Inference-Time Scaling for Video Generation

**arXiv ID:** 2612.04640 | [PDF](https://arxiv.org/pdf/2612.04640v1)

**作者:** Hebao Zhu `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Dongxia Wu `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Reinforcement Learning` `Video` `Text` `Physics Related` `Benchmark`

本文研究了在视频生成中通过最佳‑N（best‑of‑N）推理时间扩展的物理可解释性问题，并发现 PhysicsIQ 评价指标与 WMReward 奖励模型都容易受“静止快捷方式”偏差影响。 创新点在于提出了改进后的 PhysicsIQ* 评价指标（去除空动检测帧的过高奖励）以及一种无训练的运动‑纹理筛选规则 MTR，先过滤掉低运动/低纹理的视频候选，再用 WMReward 进行最终排序，显著提升物理可解释性。 技术上结合了 V‑JEPA‑2 预测误差奖励、时空 IoU 评估、基于背景差分与 Laplacian 能量的运动与纹理筛选，以及最佳‑N 采样与指标迁移到 VideoPhy 的推理时间扩展。 实验使用 PhysicsIQ 基准（198 个物理实验场景）以及 VideoPhy（344 个文本‑视频提示）进行评估。 与 VideoMAE、Qwen3‑VL、GEOPHYS、WMReward 等基线进行对比，MTR 在 PhysicsIQ* 上获得最高分数，恢复可用最大提升的 15–30%，在 VideoPhy 上提升语义遵从度并获得人类评审的首选。 局限性包括运动/纹理筛选在强相机运动或外观变化大时可靠性下降；PhysicsIQ* 仅修正空动帧奖励，仍未解决其他基于掩码评估的限制；此外奖励过度优化仍可能导致在更大候选池时性能下降。

---

## 434. A General-Purpose Policy and Enforcement Layer for Secure Agent Tool Calls

**arXiv ID:** 2612.05202 | [PDF](https://arxiv.org/pdf/2612.05202v1)

**作者:** Shincheol Lee `[一作]` (National Institute of Information and Communications Technology), Takeshi Takahashi `[通讯]` (National Institute of Information and Communications Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI` `Large Language Model` `Text`

设计并实现了一套通用的工具调用策略与执行层，能够在智能体与环境交互前对工具调用进行审核，并根据调用、任务与对话上下文决定拒绝、批准或裁剪； 创新点在于将工具按效应（send、alter、collect、create、recon）分组并为每个工具编写规则，使决策保持在模型外部，提供可插拔的政策与执行框架，并引入FAR/FDR等新的评估指标； 采用规则式判定与外部执行机制，结合LLM对话上下文匹配技术，构建规则库并与LLM判定进行对比； 使用AgentDojo四个子集（workspace、slack、banking、travel）和AgentThreatBench三项（memory poison、autonomy hijack、data exfiltration），以及六个大型语言模型（Gemma4、Qwen3.5、Qwen3、GPT‑OSS、Haiku、Sonnet）； 通过开启与关闭工具调用审核两种设置进行对比，评估实用性（utility）与安全性（security）以及FAR/FDR指标。结果显示开启审核后安全率大幅提升（多数模型安全率升至1.00），实用性保持或略降；规则与LLM判定的匹配度超过94%； 局限性包括需要手工扩展规则以适配新增工具、规则条件需兼顾通用性与可判定性，以及选择判定者（规则式或LLM）需依据资源与结构，导致在不同环境下效果不完全一致；

---

## 435. Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models

**arXiv ID:** 2612.04683 | [PDF](https://arxiv.org/pdf/2612.04683v1)

**作者:** Jonathan Williams `[一作]` (Princeton University), Karthik R. Narasimhan `[通讯]` (Princeton University)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Text`

研究循环语言模型（Loop LM），提出在最后一次循环中并行分支混合（final-loop mixture）来替代追加深度循环，从而提升效果和速度。 创新点是将最后一次循环从原始状态和学习偏移状态两条分支并行运行，并用门控混合两条预测，等价训练成本却能显著降低困惑度并加速生成。 技术包括Transformer块循环、加权训练损失、偏移网络与门控混合、相同训练计算的对比实验，以及分支并行推理。 用 10B tokens FineWeb‑Edu 语料进行训练，评估在 ID FineWeb‑Edu 及 11 个 OOD 语料（如 Wikipedia、Python、科学等）上的表现。 与同等训练 FLOPs 的 plain (L+1)-loop 模型相比，混合模型在 5/6 ID 及全部 6 OOD 设置中更优，深度越大优势越大；相同 token 训练下亦保持优势；生成速度比多循环快 14–29%。 局限性包括仅使用单一随机种子与固定学习率、规模受限至 500M 参数、仅测试 model‑loop 设计、批量大小对速度优势影响、未验证更大规模或层循环版本。

---

## 436. MindPrism: Faithful fMRI-to-Image Reconstruction through Structured Conditioning and Initialization

**arXiv ID:** 2612.05150 | [PDF](https://arxiv.org/pdf/2612.05150v1)

**作者:** Yoohwan Hwang `[一作]` (Korea University), Heung-Il Suk `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Recognition` `Transformer` `Diffusion model` `Vision Language Model` `Image` `Multimodality` `Time Series` `Magnetic Resonance Imaging`

提出MindPrism框架，实现从fMRI脑信号到图像的高保真重构； 通过将视觉条件分解为整体场景语义（粗细分类层次）和位置特定的token残差，提供结构化条件；并引入频率分裂初始化（Frequency Split），仅去除低频噪声以保护低层图像的布局和色彩； 利用冻结的CLIP视觉编码器、Transformer与MLP解码器、分层粗细分类估计器、空间残差预测器，以及基于Diffusion模型的生成器（unCLIP + SDXL）和高通噪声处理； 在Natural Scenes Dataset（NSD）上评估，该数据集包含8名受试者对COCO图像的重复fMRI记录； 与MindEye2、NeuroPictor、MindTuner、Brain-IT等现有方法对比，MindPrism在10项标准评估指标（PixCorr、SSIM、AlexNet、Inception、CLIP、EfficientNet、SwAV、CLIP-L、DINOv2）上全部领先，且在目标类别识别、对象检测和VLM判定上表现最优； 在极低数据量（每受试者仅1小时）下仍保持优异，但对极少量样本的空间残差估计可能受限，导致局部纹理指标（如AlexNet）略逊于基线；

---

## 437. Redefining Emergency Spinal Imaging Pathways: A Feasibility Study using Synthetic MRI from CT in the Diagnosis of Cauda Equina Syndrome

**arXiv ID:** 2612.05332 | [PDF](https://arxiv.org/pdf/2612.05332v1)

**作者:** Paul Banahan `[一作]` (University College Dublin), Peter MacMahon `[通讯]` (Mater Misericordiae University Hospital)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Data Synthesis` `Generative Adversarial Network` `Diffusion model` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

在急诊腰椎影像中评估多种生成式AI模型从CT合成MRI的可行性。 首次系统比较GAN与扩散模型在小样本急诊CES路径中的表现，发现传统GAN在临床评估中优于新兴桥式扩散模型。 使用Pix2Pix、DDPM、DDIM、BBDM和ContourDiff等现成生成框架，结合MS-SSIM损失训练。 基于包含66例急诊CES患者的CT与T2加权MRI双通道数据集，按70/20/10划分训练/验证/测试。 通过像素、结构、感知及分布相似度四类定量指标以及盲读者比较排名进行评估，BBDM在多项量化指标表现最佳，但Pix2Pix在专家评判中获得最高偏好。 受限于样本量小、对比度与细节保留差异、以及定量指标与临床可解释性不完全一致，模型在临床替代方面尚不成熟。

---

## 438. Observational full completeness for multiplicative linear logic in Chu spaces

**arXiv ID:** 2612.05047 | [PDF](https://arxiv.org/pdf/2612.05047v1)

**作者:** Harish Devarajan `[一作]`, Vaughan Pratt `[通讯]`

**关键词:** `Logic in Computer Science`

本文在Chu空间框架下给出了无mix、无单位的乘法线性逻辑（MLL）的观察完整性（observational full completeness）与可识别性（faithfulness）的证明。研究的核心是将逻辑公式映射为Chu变换族（logical element），并证明：
- 对任意公式F，任一逻辑元素在所有Chu元组上的观察（在Coherence空间取值）恰好对应一个唯一的无cut、无mix的证明网；
- 在“半简化”（semisimple）公式（即张量字面量的并）上，观察完整性与“到可分辨性”的同一性相同，从而得到完全完整性；
- 进一步证明无论公式如何，逻辑元素与其对应证明网在Chu空间中的解释唯一，因而实现了可识别性。 创新点主要包括：
- 引入“逻辑性”（logicality）这一比dinaturality更强的统一性条件，克服了dinaturality在Chu空间中不够强的局限；
- 通过逻辑性证明了在半简化公式上的完全完整性，并以此为基础推广到所有公式的观察完整性；
- 采用Coherence空间的嵌入与闭包构造，使得从Chu空间到Coherence空间的观察能够完整恢复证明网；
- 对原会议版本中缺失的关键步骤（如交换（switching）论证、线性分配的传递、与最小化证明网的对应关系）做了完整细化，弥补了原文的证明漏洞。 技术手段：
- 逻辑关系（logical relations）与逻辑性定义；
- Dinaturality与逻辑性在Chu空间与Coherence空间中的对比；
- Tan的提取定理（对Dinatural变换的提取为MML+mix证明网）及其在观察子类上的改进；
- Lafont–Streicher嵌入将Coherence空间映射为Chu空间，并构造相应的闭包以保证张量与并的闭合；
- 归纳基于公式层级的结构证明，使用线性分配保持提取链路的连通性；
- 对称性、双重嵌入与“hat”映射以保持行列等价性。 无数据集；本文为理论性证明，所有结果均为形式化的数学定理，无需实验数据。 方法对比：
- 与传统的Coherence空间完全完整性对比：本文在Chu空间中实现了相同的完整性；
- 与基于双重粘合（double glueing）或游戏语义（game semantics）的完整性模型对比：本文提供了更直观的Chu空间模型并给出可识别性；
- 通过展示从Chu空间到Coherence空间的闭包映射与观察等价性，证明了两类模型在半简化公式上的一一对应。性能指标为逻辑完整性与可识别性的严谨性，未涉及实验测评。 局限性：
- 对于非半简化公式，仍未证明“完全完整性”（不经过观察商）——这在论文中列为开放问题；
- 证明中需要的“取消性质”（cancellation property）未被完全证明或否定，导致原会议版全完整性论证不完整；
- 观察完整性依赖于对Coherence空间的嵌入与闭包构造，若不满足闭包条件，推论可能失效；
- 对于涉及混合或单位的逻辑，当前模型尚不适用。

---

## 439. Can Strategic Ideologues Agree on Quality? Incentives in Latent Factor Models

**arXiv ID:** 2612.04717 | [PDF](https://arxiv.org/pdf/2612.04717v1)

**作者:** David Gamba `[一作]` (University of Michigan), Grant Schoenebeck `[通讯]` (University of Michigan)

**关键词:** `Computers and Society` `Optimization` `Explainability and Interpretability` `Text` `Tabular`

本文对 Meta Community Notes 事实核查标注的加权机制进行理论分析与实证评估，构建了一种包含质量与倾向的潜在因子模型，并证明所有零风险的加权机制都必须选择一个“锚点”来决定最终排序；随后探讨了不同锚点（中性、平均与中位）对应的社会目标、策略可操纵性和参与激励，最后通过仿真与公开数据检验锚点变动对结果的影响。 创新点在于：①首次将社会选择理论与机器学习中的零风险矩阵分解相结合，给出锚点选择的正式框架；②证明仅中性锚点可实现客观质量排序但不可识别；③证明平均锚点最大化社会福利但易被单个或团体误报操纵；④证明中位锚点满足Condorcet准则并在单个与团体误报下保持策略不变；⑤量化不同锚点对参与激励的差异，并在真实数据中验证锚点变动所带来的显示差异。 采用的技术包括：空间投票模型（单峰偏好、严格交叉性）、零风险模型分析、矩阵分解与正则化、策略可操纵性与策略无关性证明、仿真实验（高斯噪声、随机样本生成）以及对公开 Community Notes 评级数据的实证分析。 使用的数据集主要有两类：1）基于理论模型生成的合成数据，包含 101 名投票者、100 条评注，加入高斯噪声；2）Meta 公布的 2026‑09‑23 版 Community Notes 公开评级数据，涵盖数千条评注及其投票记录。 比较方法：在仿真中分别对平均锚点与中位锚点的零风险模型进行重定标，计算与三种社会目标（客观质量、社会福利、Condorcet准则）的最大缺口；在真实数据中，将锚点从默认（靠近平均）改为中位或平均，统计显示评注的变化比例及投票者对该评注的评分差异。结果显示：平均锚点在无误报时可实现最高社会福利，但在存在误报时性能迅速下降；中位锚点保持 Condorcet 性质且对误报鲁棒；客观质量无法通过任何锚点完全恢复。 局限性包括：①依赖单一维度的潜在因子模型，无法覆盖多维或不可比的价值空间；②假设零风险完全拟合，忽略真实数据中的样本误差和正则化带来的偏差；③仅考虑“冒名”误报，未对其它攻击（如少数投票、加权欺骗）做完整分析；④未获得真实评注的客观质量基准，无法验证锚点选择对质量排序的实际改进；⑤对有限样本估计误差的理论界限尚未给出，实际实施中锚点的可识别性仍需进一步研究。

---

## 440. Thoughtful Prediction for Data-Efficient Pretraining

**arXiv ID:** 2612.05253 | [PDF](https://arxiv.org/pdf/2612.05253v1)

**作者:** Jack Hsieh `[一作]` (Stanford University), Tatsunori Hashimoto `[通讯]` (Stanford University)

**关键词:** `Machine Learning` `Compression` `Representation Learning` `Data-Centric Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Sequential`

提出了一种基于强化学习的最小化预训练算法，利用“思考-预测”机制通过生成链式思考（thoughts）来分解困难的下一词预测，从而在有限数据上更有效地压缩文本。 创新点在于：①用一次 CPT（继续预训练）warm‑start 训练一个奖励模型，使其能稳定地评估思考的价值；②采用极简的交替最小化流程，只需思考器和预测器两部分；③通过 RL 对思考器进行训练，使思考本身成为压缩的手段，显著提升数据效率。 使用的技术包括：链式思考（thoughtful prediction）、离散强化学习（RL）与留一优势（RLOO）策略梯度、CPT 作为warm‑start、交替训练、文本块划分（每8个token生成一次思考）等。 采用的主要数据集为：① stat.ML 领域的 arXiv 论文（约40M、80M、160M token 规模）；② 人文学科期刊文章（peS2o）作为跨领域验证。 与标准 CPT（无思考）相比，模型在 40M token 训练集上达到 1.94× 的数据效率（相当于使用 1.94 倍 token 仍需相同 NLL），在 80M、160M token 及 8B 参数规模时进一步提升；在人文学科文本上亦实现 1.56× 的改进；所有改进均体现在验证集的负对数似然（NLL）下降，证明压缩性能显著提升。 局限性包括：① 需要额外的推理步骤，导致推理时计算量增加；② 思考位置固定为每 K 个 token，缺乏自适应决策；③ 对下游任务迁移性能未进行深入评估；④ 在极端数据稀缺或极大模型规模下的稳定性仍需验证。

---

## 441. PhotonJEPA: Self-Supervised Learning in Low Light with Single-Photon Cameras

**arXiv ID:** 2612.04983 | [PDF](https://arxiv.org/pdf/2612.04983v1)

**作者:** Tzofi Klinghoffer `[一作]` (Massachusetts Institute of Technology), Ramesh Raskar `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Object Detection` `Object Tracking` `Convolutional Neural Network` `Transformer` `Contrastive Learning` `Video`

本文提出一种自监督方法PhotonJEPA，直接从单光子相机的稀疏光子测量中学习视觉表示，无需图像重建即可完成活动识别、目标检测与跟踪。 创新点在于将预训练视频模型V-JEPA通过光子适配器与学生-教师框架自监督地适配到单光子数据，既避免了重建瓶颈，又通过参考流保持特征空间的一致性，首次实现了低光子计数下的直接光子感知。 所用技术包括自监督掩码预测（V-JEPA）、光子适配器（因果3D CNN+线性投影）、EMA教师、可选参考流、LoRA低秩微调以及轻量化任务探针。 训练使用大规模视频数据集SSv2、ImageNet-VID、VisionSIM、Kinetics-400和LaSOT；评估在模拟的SSv2、ImageNet-VID、LaSOT以及真实SwissSPAD2交通与行人/自行车场景数据上进行。 与基于重建后特征（bit2bit、QUIVER等）+V-JEPA探针、以及任务专用基线（TSM、Faster R‑CNN、OSTrack、QNN）比较，PhotonJEPA在模拟光子计数0.01–0.1 PPP下，活动识别准确率提升约20%，检测mAP提升约7%，跟踪性能与基线相当甚至略优；在真实数据上，检测AP从8.8%升至19.5%，跟踪成功率从46.4%升至48.6%，活动识别准确率从27%升至49%。 局限性包括在极低光子计数下仍受信息量限制，导致感知准确率下降；未充分利用长时间序列累积光子信息；在高光子计数下跟踪任务略逊于专门微调的专家模型。

---

## 442. Programmable Geometry using Kirigami Derived from Auxetic Mechanisms

**arXiv ID:** 2612.04740 | [PDF](https://arxiv.org/pdf/2612.04740v1)

**作者:** Niraj Kamal Karunanidhi `[一作]` `[通讯]` (Georgia Institute of Technology), Niraj Kamal Karunanidhi (Georgia Institute of Technology)

**关键词:** `Computational Geometry` `Mesh`

将可逆负泊松比机制中的球关节转换为可切割折纸（kirigami），并通过锁定折纸翼的夹角实现面片间可控旋转与形变。 提出一种基于原型折纸结构的切割规则，使单张折纸即可取代传统球关节，减少部件数、增强材料利用率；同时开发了“翼角锁定”与“局部曲率规则”三种编程方法，可在一次或少数轴向伺服器下实现多种曲面（帽、圆柱、鞍面、铃形等）。 利用三维弹性条-铰链模型进行数值仿真；使用三角板块网格、折纸翼夹角计算公式、局部曲率到翼角映射等几何与力学方法；还构造了物理纸张三层堆叠实验验证。 仿真数据集包含 96、216、384 张板块的平面 kagome 网格，以及 205、358–402 张板块的目标曲面（圆顶、鞍面、波峰、斜坡等）；实验数据使用手工/激光切割纸张实现。 与传统球关节折纸相比，翼角锁定方法在相同尺寸下可将板块应变降至 0.1% 以下；局部曲率规则能以 80%–90% 的匹配率实现任意曲率分布；实验显示三层堆叠能在无裂痕的前提下完成从平面到曲面的快速变形。 局限包括：模型忽略厚度、接触与材料屈服；翼角与板块在大尺寸时应变显著增加；锁定角度可变性受限于实际折纸工艺；单个循环的可动性与整体结构的可部署性不完全对应；目前缺乏对大尺寸或多驱动器实现的实验验证。

---

## 443. SayCan+: Equip Your Buddy Assistant with Human Commonsense and Social Knowledge

**arXiv ID:** 2612.05391 | [PDF](https://arxiv.org/pdf/2612.05391v1)

**作者:** Zhiming Zhang `[一作]` (University of Science and Technology of China), Junbin Xiao `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Retrieval-Augmented Generation` `Large Language Model` `Video` `Text` `Multimodality` `Benchmark`

构建了名为 IntentVideo 的前视视频意图定位基准，评估对象可用性和时效性。 提出了 SayCan+ 框架，结合状态对比插入增强与 ReFiD‑GRPO，实现了可用性区分与证据选择的统一学习。 使用 Qwen3‑VL‑8B‑Thinking 作为基础模型，配合 LoRA 微调、状态对比插入增强和 ReFiD‑GRPO 等技术。 基准数据来自 Ego4D、EPIC‑KITCHENS、HD‑EPIC 等前视视频，共 832 条视频、3916 条查询。 与零射击 GPT‑6‑Sol 以及多种闭源/开源多模态模型对比，SayCan+ 在宏观 mIoU 上达到 35.61%，比基线提升约 3.9 百分点，显著优于零射击模型。 主要局限在证据检索与定位之间的差距，模型在选择合适时间帧并准确定位对象方面仍有不足，且对输入帧数要求较高。

---

## 444. Belay That Token: Free Spatial Priors for Semi-Supervised Hierarchical Multi-Label Classification

**arXiv ID:** 2612.05239 | [PDF](https://arxiv.org/pdf/2612.05239v1)

**作者:** Dubravko Ćulibrk `[一作]` (Jožef Stefan Institute), Sašo Džeroski `[通讯]` (Jožef Stefan Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Contrastive Learning` `Image`

提出一种在半监督层次多标签分类中使用训练免费、噪声的开源分割先验对 Vision Transformer 的类令牌进行 grounding，解决注意力崩塌问题。 创新点在于：①发现并量化少量标签下类令牌的注意力崩塌；②利用训练免费分割器生成粗略掩码作为监督目标，仅在训练阶段使用，无推理成本；③引入最大约束层保证层级一致性。 使用 Vision Transformer (ViT‑B/16) + BYOL 预训练 + KL grounding loss + 约束层 + 训练免费开源分割器（SegEarth‑OV3/SegEarth‑OV）+ 可选的 label‑query decoder（Query2Label）等技术。 实验数据集包括遥感图像的 UC Merced、Potsdam、FLAIR #1 以及日常场景的 COCO‑Stuff 四个基准数据集。 与多种基线（HELM、Query2Label、ML‑Decoder、CAP、hierarchy‑token 等）以及其改进（pseudo‑label、late fusion、shuffled prior）在宏 AUPRC 上进行对比，grounding 方法在所有数据集上均实现 2.15–11.17 点的提升，并在 Query2Label 上进一步提升 6.66 点。 局限性包括：对先验空间定位精度敏感；先验仅需提供类位置而非精确掩码；类名必须能作为 prompt；对难以提示的类别效果有限；在 COCO‑Stuff 的标准设置下未作评估；约束层仅保证层级一致性而不提升精度。

---

## 445. WSDD11: A Comprehensive Benchmark Dataset and Baseline for Wheat Disease Recognition

**arXiv ID:** 2612.05085 | [PDF](https://arxiv.org/pdf/2612.05085v1)

**作者:** Yuli Zhang `[一作]` (Shandong University of Science and Technology), Kamel A. Abd-Elsalam `[通讯]` (Agricultural Research Center)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Prompt Engineering` `Knowledge Distillation` `Image` `Multimodality` `Agriculture Related` `Benchmark`

提出了一个名为WSDD11的全新小麦表面病害数据集，并基于CLIP构建了TGDA-CLIP模型以利用文本语义提升病害识别 创新点在于：①将文本提示改为位置感知可学习文本提示，显著降低同类间相似度；②采用残差阶段适配器在CLIP视觉编码器中逐层微调；③设计跨模态细化模块和全局双重蒸馏以消除训练推理差异，使模型在无文本推理时仍具文本描述能力 使用CLIP ViT-L/14作为基础，加入残差阶段适配器、位置感知可学习文本提示、跨模态细化、全局双重蒸馏等技术，并利用KLD蒸馏、提示-视觉对齐损失等损失函数 核心数据集为新构建的WSDD11（6575张，11类），并在PlantPathology Apple、PlantDoc、PlantWild等公开植物病害数据集上进行验证 与多种单模态视觉模型（EFG-ViT/B、CBAM-DBIRNet等）和CLIP基线（CoOp、CLIP-Adapter、LDC、Tip-Adapter-F、MVPDR等）进行对比，TGDA-CLIP在WSDD11、PlantDoc、PlantWild和Apple数据集上均取得最高准确率，提升幅度分别为约3.1%、2.46%、0.85%和8.59% 局限包括：WSDD11缺乏完整的采集元数据，难以充分反映真实田间环境；仅依靠图像诊断难以区分与非病害相似的症状；无独立验证集导致超参数调优可能略显乐观

---

## 446. What Should an Embodied Policy Model Remember? Learning Policy-Sufficient Memory for Non-Markovian Robotic Control

**arXiv ID:** 2612.05151 | [PDF](https://arxiv.org/pdf/2612.05151v1)

**作者:** Junyang Shu `[一作]`, Yongtao Wang `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Reinforcement Learning` `Multimodality` `Sequential`

在非马尔可夫的机器人操控任务中，提出一种可学习的固定容量记忆模块PSM，用来压缩并更新策略所需的历史信息，提升决策质量。 创新点在于将记忆视为策略条件的压缩状态，采用可学习的事件查询抽象多模态特征，并通过四种门控操作（保留、写入、累积、遗忘）在端到端训练中直接学习更新策略，而非预定义或使用外部记忆库。 使用跨模态编码器、查询式事件抽象、注意力匹配、门控混合更新以及与基线策略的联合端到端训练等技术。 使用RMBench仿真基准（9个双臂非马尔可夫操控任务）和AgileX PiPER双臂真实机器人数据进行评估。 与Diffusion Policy、Mem‑0、MemoryVLA等多种基线比较，PSM将Diffusion Policy成功率从5.8%提升至26.6%，Mem‑0从39.2%提升至48.2%，并在多项任务中实现最高平均成功率。 局限在于仍依赖规划模块的准确性，对执行几何精度和动作精度有一定影响；在某些任务中规划错误可导致失效。

---

## 447. Do dive planners keep their own gradient factors? An audit of four open-source decompression codes with Lean-proved endpoint theorems

**arXiv ID:** 2612.05016 | [PDF](https://arxiv.org/pdf/2612.05016v1)

**作者:** Hiroki Fukui `[一作]` `[通讯]` (Research Institute of Criminal Psychiatry), Hiroki Fukui (Research Institute of Criminal Psychiatry)

**关键词:** `Software Engineering` `Time Series` `Tabular` `Biomedical Data`

审计四个开源深潜规划器的梯度因子(GF)线合规性，并通过 Lean 4 定理证明构建的区间算术评测器对 720 个标准剖面进行可证合规性检查。 首次将形式化验证与自动化测试相结合，提供可证明的 GF 评测器并追踪违规根源，填补了深潜规划器合规性审计的技术空白。 使用 Lean 4 定理证明、区间算术（mpmath）、Python 驱动、固定深度-时间网格和增量日志/比较构建实现评测与分析。 利用 720 个空中潜水剖面（18–60 m、10–60 min、六组 GF 对）以及美国海军和瑞典海军的临床试验数据进行模型合规性与 DCS 风险对照。 对每个规划器按其自身 GF 线评估，记录违规次数、最大违规深度和可修复停止时间；大多数违规通过单一代码修正被消除；与 DCS 结果对比表明模型合规性不等于风险水平。 局限性包括仅在主机构建的固定网格上测试、单一气体空中潜水、未覆盖固件版本或闭源设备、驱动与日志粒度影响结果、未收集真实潜水频率数据。

---

## 448. Decoder-Predicted Skip Alignment for Multiscale Dynamics with Advection

**arXiv ID:** 2612.04779 | [PDF](https://arxiv.org/pdf/2612.04779v1)

**作者:** Alexander Khrabry `[一作]` (Princeton University), Igor Kaganovich `[通讯]` (Princeton Plasma Physics Laboratory)

**关键词:** `Artificial Intelligence` `Convolutional Neural Network` `Optical Flow` `Time Series` `Physics Related`

本文提出利用解码器预测的位移场对齐U‑Net/Swin‑U‑Net的编码器与解码器特征，从而解决湍流多尺度预测中因平移导致的特征失配问题。 创新点在于在层次化多分辨率网络中引入解码器预测的空间warp，实现特征对齐；同时该方法可在无监督、等式监督以及粗分辨率训练场景下显著提升预测精度。 使用的技术包括层次化多分辨率U‑Net或Swin‑U‑Net、解码器预测位移场的空间warp、时间分辨多状态预测、等式监督训练、粗分辨率输入重构以及细节状态缓存机制。 实验数据集涵盖三种湍流系统：二维Kolmogorov流（Navier–Stokes 伽马为0.1），二维Hasegawa–Wakatani等离子体湍流，以及三维浮烟（Navier–Stokes+标量）。 与SineNet、FLOWERS、ADRNet、FNO和ViT等基线在相同训练成本下进行对比，skip对齐的U‑Net在Kolmogorov流64步、HW湍流16步滚动误差分别比最佳基线低约20–55%，在同等宽度下16通道对齐模型优于64通道未对齐模型；在等式监督下误差下降约40%。 局限性包括：对齐需要解码器的未来上下文，训练时需额外的位移预测网络；对大规模3D网格的Swin‑U‑Net效能受限；对齐位移仍无法完全匹配物理位移细节；极低分辨率输入（1×1）时需要噪声初始化，收敛较慢。

---

## 449. TraceWitness: Evidence-Grounded Evaluation of Chain-of-Thought Reconstructions

**arXiv ID:** 2612.05074 | [PDF](https://arxiv.org/pdf/2612.05074v1)

**作者:** Qi Wang `[一作]` (East China Normal University), YuYang Zhao `[通讯]` (CertainAI Inc.)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Benchmark` `Transformer` `Large Language Model` `Chain-of-Thought` `Agentic AI` `Text` `Tabular`

本工作提出并实现了名为 Trace Witness 的基准与评估框架，用以在工具使用型代理执行的单个运行上对链式推理重构的可解释性与执行对齐程度进行量化评估。 创新点包括：①双轨评估（native‑reference 与 observable）能够同时考察重构与原始推理步骤的恢复与可观测决策链的合理性；②结合工具事实覆盖、工具证据精确度与关键错误判定的多维度度量；③构建 deterministic verifier，对文字引用、事件引用与事件顺序进行严格校验；④提供可冻结的执行证据与完整的评估代码与数据。 技术手段主要包括：冻结执行日志并为每个事件分配稳定 ID；利用多维度语义相似度（Gemini 3.1 Pro）与事件链对齐；设计关键错误检测逻辑（包含无效推理、误读工具结果、未来信息使用、未支持断言）；实现双轨评估器与可检验的自动判定流程；使用模型辅助审阅与人工复核构建可信参考。 使用的数据集为 Web‑Bench 与 MiniApp‑Bench，涵盖 4,300 计划实例、3,914 个完整质量得分、42,556 条细粒度注释（包括 17,233 个 native‑step 判定、22,410 个语义相似度评分及 2,913 个候选级评估），已发布至 Hugging Face 与 GitHub。 通过对七种链式推理重构方法（Trace Inversion、Global CoT、RECAST、REP、Forced‑Reasoning、Stolen Thoughts、EchoCoT）的系统比较，发现：在无工具的 QA 任务中，它们的语义相似度相近（约 77–89/100），但在多轮工具使用任务中差距明显，最高可达 99.76/100（RECAST）与最低 26.72/100（REP），并揭示语义相似度高不一定意味着步骤恢复率高。 局限性包括：部分重构方法对当前模型的时效性高度敏感，导致在最新模型上不可复现；评估框架仍依赖人工审查与高成本注释，且在非工具任务下工具事实覆盖度不可适用；最后，评估主要聚焦于执行层面的对齐，尚未涵盖更深层的推理质量与生成多样性的评估。

---

## 450. A Simulation Framework for Evaluating Deep-Sea Nodule Collection Using Digital Asset Decoupling and Robot-Centric Streaming

**arXiv ID:** 2612.05073 | [PDF](https://arxiv.org/pdf/2612.05073v1)

**作者:** Shimin Yu `[一作]` (Ocean University of China), Bingchen Liang `[通讯]` (Ocean University of China)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Computational Efficiency` `Mesh` `Physics Related` `Benchmark`

本文构建了一套基于 MuJoCo 的深海多金属结节采集仿真框架，采用数字资产解耦与机器人中心流式加载，能够在保持采集历史一致性的同时显著降低内存占用。 创新点包括：① 将机器人关键组件用 CAD 精细建模、环境对象用 AI 辅助生成并简化网格，实现了资产准备的任务驱动分离；② 引入机器人中心流式机制，结合浮点原点管理与有限对象池，既保留全局结节身份记录，又只激活附近结节；③ 在理想化移动采集规则下验证了流式与全场加载的一致性，内存峰值可降至 77.8%。 所用技术主要有：MuJoCo 物理引擎、URDF/JCF 转换、AI 辅助 3D 生成、Mesh 简化与缩放、浮点原点坐标变换、固定容量对象池、基于位置的招生/驱逐策略、基于判定阈值的采集模型（jet、脱附、抓取、缓冲），以及仿真框架中的检测、逆运动学与控制接口。 数据集为合成的 50×50 m 采集场景，包含约 11 k 结节（尺寸 4–10 cm，密度 2000 kg/m³），以及随机/平坦地形（高度标准差 1–4 cm，相关长度 0.25–1 m）。此外，还使用公开的 TMC 工程参考数据（NORI‑D 试验结果）以及四个 AUV 的分区采集方案（总结节 100 k）。 与 TMC 工程参考对比，基准平坦场的跟踪式收集器收率 78.9%/79%（略低 5.4%）且吞吐量 77.7 t/h（比 86 t/h 低 10%）。四 AUV 分布式方案在同一场景下收率 24.1%/22% ，吞吐量 2.25 t/h，显著低于跟踪式，但在单元停机（20% 时间）下，AUV 方案保持 97.7% 进度，增量时间 13.7%，优于单个跟踪式收集器的 80% 进度、20% 时间增量。内存方面，全场加载峰值 298 MiB，流式加载仅 66 MiB，减少 77.8%。 限制：① 采集模型基于理想化的定量 jet‑detachment 规则，未涵盖结节位移、真实水动力和传输损耗；② 仅在仿真环境中验证，缺乏现场实验对比；③ 对 AUV 方案的并行抓取、操纵延迟和多体耦合未充分建模；④ 仅考虑单一停机情景，未探究多机协同恢复；⑤ 未包含海流扰动、光照衰减等真实环境因素。

---

## 451. Localized Hebbian Learning Stability of Large-Scale On-line Active Learning Systems

**arXiv ID:** 2612.05101 | [PDF](https://arxiv.org/pdf/2612.05101v1)

**作者:** Shuiwen Shen `[一作]` (Xiamen University of Technology), Shubao Zhang `[通讯]` (Xiamen University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Ordinary Differential Equation`

本文提出了一种针对大规模在线主动学习系统的局部稳定性理论，通过将输出残差替换为每层的本地匹配误差，使参数更新仅依赖本层信息，从而实现层级解耦； 创新点在于：①将全局残差转化为局部层级误差，构建可行的局部学习律；②利用预测编码实现可计算的层目标；③通过变分自由能与Fisher度量构建层级Lyapunov函数，证明不随网络深度与参数规模扩展；④从几何角度解释灾难性遗忘的抑制机制； 采用的技术包括：预测编码结构、连续时间控制理论的Lyapunov分析、变分推理（变分自由能）、Fisher信息几何（自然梯度）以及严格单调激活函数的严格正定性假设； 论文主要是理论推导与分析，未使用具体数据集进行实验验证； 由于未开展实验，无法与现有方法在性能上进行直接比较；理论结果表明系统在满足假设条件下能够保证误差与参数误差随时间趋于零； 局限性包括：仅在连续时间框架下证明，离散时间实现需进一步研究；使用Laplace近似导致局部二次能量仅在高斯近似下成立；激活函数必须严格单调；预测编码的前向后向映射需为严格转置；对非高斯噪声、误差对齐与实时视频的时序偏移等实际情况仍未覆盖。

---

## 452. Rationality-Agnostic Reinforcement Learning for Quantal Stackelberg Equilibrium: Minimax Regret and Adaptation

**arXiv ID:** 2612.04752 | [PDF](https://arxiv.org/pdf/2612.04752v1)

**作者:** Weizheng Zhang `[一作]` `[通讯]` (University of Toronto), Weizheng Zhang (University of Toronto)

**关键词:** `Machine Learning` `Reinforcement Learning`

提出了一种在堆叠式马尔可夫博弈中学习定量Stackelberg均衡（QSE）的无理性参数强化学习算法RAGO，能在不知晓追随者理性参数的情况下实现近最优的上界 实现了在未知理性参数的情况下仍保持Ω(dH^{3/2}/√T)的最优渐进率，并给出了额外的有限预算适配成本上界，首次证明了无理性情况下的最优性与适配成本分离 采用了线性函数近似、最大似然估计、置信集构造、变异敏感的响应误差控制、基于贝尔曼递归的乐观规划以及多步半径分配等技术 论文未使用公开数据集，所有实验均基于构造的理论模型和模拟环境进行验证 与已知理性参数的基线算法相比，RAGO在统计前沿上保持相同的H^{3/2}√T收敛速率，同时在多种参数设置下证明了有限预算下的额外成本与最优适配因子；实验表明在大多数情形下表现优于传统方法 适配成本随追随者行动空间大小指数级增长；对极端理性参数的适配存在有限预算上的线性退化，且当前结果仅覆盖两种理性尺度，扩展到多尺度或非线性结构仍是开放问题

---

## 453. LoRAception: Predicting and Composing LoRAs for Content-Preserving Style Transfer

**arXiv ID:** 2612.04654 | [PDF](https://arxiv.org/pdf/2612.04654v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 454. FlowForce: Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching

**arXiv ID:** 2612.05279 | [PDF](https://arxiv.org/pdf/2612.05279v1)

**作者:** Han Xu `[一作]` (Institute Of Automation Chinese Academy Of Sciences), Yu Zhu `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Convolutional Neural Network` `Flow-based Model` `Biomedical Data` `Time Series`

提出并实现了FlowForce，一个基于条件流匹配的前臂sEMG手部接触力估计框架。 通过学习sEMG条件下的随机速度场和局部一致的均值速度头，实现一次前向推理即可得到全概率分布，解决了sEMG-力映射的多模态不确定性。 使用条件流匹配、均值速度约束、Coordinate Attention的sEMG编码器以及STFT频谱特征。 在PiMForce、SIGGRAPH Asia EMG-Force以及Reach & Grasp三大公开数据集上进行评估。 与EMGNet、PiMForce多模态基线以及多种生成模型进行对比，FlowForce在所有数据集上实现了最高的NRMSE/R^2，并在跨受试者和跨任务转移时保持优势，同时在分布式评估中显著降低CRPS和Energy Score。 局限性包括预测分布尚未完全校准、对电极漂移、肌肉疲劳及闭环控制的适应性不足，以及需进一步研究在线适配与自监督迁移策略。

---

## 455. QLIMB: End-to-End Whole-Body Control for Quadruped Loco-Manipulation and Balance on Complex Terrains

**arXiv ID:** 2612.04860 | [PDF](https://arxiv.org/pdf/2612.04860v1)

**作者:** Quancheng Qian `[一作]` (Fudan University), Lihua Zhang `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Contrastive Learning` `Sequential`

在小型四足机器人上设计并实现了一套统一的全身控制框架，能够同时实现敏捷的步态和稳定的末端执行器操作。 创新点包括：基于模式掩码的双分支估计器与潜在信念混合机制，结构化的交替命令采样策略，以及优势混合技术，使得状态估计错误与步态、操作任务得到有效解耦与协同。 技术手段包括：基于PPO的强化学习、非对称actor-critic网络、对比式HIM损失、隐式PD控制、随机域随机化、结构化命令调度与优势混合。 数据集与训练环境：使用IsaacSim模拟的4096个并行环境，分别划分为LO（步态）和LM（步态→操作→步态）两类，涵盖随机斜坡、楼梯、坡道等多样地形；实测数据来自Unitree Go2+ARX X5平台的真实世界实验。 与RoboDuet、DWC以及HIM/DWQ/RMA+IK等基线对比，QLIMB在±18 cm楼梯、±30°坡道等极端地形上保持≥83.2 % 的存活率，并在6 D末端位姿跟踪误差上显著优于基线（位置误差≤13 cm、姿态误差≤0.5°），同时在步态与操作切换时表现出更平滑的力分布与更小的轨迹波动。 局限性：在极其崎岖或极高难度地形上，末端执行器的精度会因优先保证基座稳定性而下降；只能处理小型轻质物体，未对物体碰撞与搬运进行显式建模，且对视觉感知与自适应避障的支持仍有限。

---

## 456. Probing Pretrained Image Generators for Universal Vision Tasks

**arXiv ID:** 2612.04585 | [PDF](https://arxiv.org/pdf/2612.04585v1)

**作者:** Tiange Xiang `[一作]` (Stanford), Li Fei-Fei `[通讯]` (Stanford)

**通讯引用:** 315320 | [OpenAlex ID](https://openalex.org/A5100450462)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Generation` `Diffusion model` `Image`

本文提出一种仅通过冻结预训练图像生成器的权重，利用少量视觉示例对中间特征进行微调（即“探测”），以实现多种视觉任务的高效解算。 创新点在于：① 用极少的可学习参数（仅占模型参数的0.005%）对特征进行通道级调制，成功激活生成器已隐含的多任务能力；② 通过在测试时拟合视觉示例实现无监督、快速的任务适配；③ 探测器可用于分析生成器内部的任务结构并预测重度微调的效果。 技术包括：冻结的预训练文本引导图像生成器（如 FLUX、Qwen-Image 等），在内部特征层使用 FiLM‑style 的通道偏移、缩放和门控；在测试时使用少量输入‑输出示例对这些调制向量进行梯度下降；对多种生成器进行对比实验；使用标准评估指标（δ1、mIoU、PQ、LPIPS 等）。 数据集覆盖13个经典视觉任务（语义分割、实例分割、深度估计、法线估计、关键点检测、风格迁移等），来自 COCO、Hypersim、NYUv2、Cityscapes、iBims-1、SUN RGB‑D 等；此外在官方基准（Cityscapes、NYUv2）和自定义组合/空间推理任务（迷宫路径绘制）中进一步验证。 与仅使用文本指令、基线通用模型（Vision Banana、Painter 等）以及重度微调（LoRA、VICT）等方法对比，探测器在6个冻结生成器上将平均归一化分数从20%提升至55%（验证集）/57%（测试集），在单个示例时已达到36%/48%；在官方基准上取得 72.1% mIoU (Cityscapes) 等显著提升；在组合任务和空间推理任务上也显示出优越的推理与生成质量。 局限性包括：① 需要访问模型内部并支持反向传播，无法直接用于纯黑盒生成器；② 探测器对示例的对齐和质量敏感，错误示例会显著下降性能；③ 目前仅在二维像素级任务验证，尚未探索更高层次的语义或跨模态任务；④ 对极大规模模型（大于9B 参数）可能需要更复杂的调制方式以保持效果。

---

## 457. GMPP: Geometry-Aware Multi-Prototype Prompting for Training-Free Cross-Domain One-Shot Medical Image Segmentation

**arXiv ID:** 2612.05237 | [PDF](https://arxiv.org/pdf/2612.05237v1)

**作者:** Chuang Jia `[一作]` (University of Chinese Academy of Sciences), Ke Lu `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Transformer` `Prompt Engineering` `Contrastive Learning` `Graph Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

提出了一种训练自由的跨域单样本医学图像分割框架GMPP，利用冻结的DINOv2和SAM，通过多层特征融合、图扩散聚类生成几何感知多原型提示，并采用独立的点与盒子双重提示以及内部外部对比选择来实现分割。 创新点包括：①多层特征融合与图扩散聚类相结合生成自适应原型；②独立点与盒子提示并通过DINO对比选择最优掩码；③完全无需源域训练、微调或目标特定参数，即可实现跨域单样本分割。 核心技术包括：冻结的DINOv2特征提取、多层特征融合、图扩散与K-means聚类生成原型、SAM的多模态提示解码、内部外部对比评分机制。 实验使用了Abd-MRI（CHAOS挑战）、Abd-CT（BTCV挑战）和Cardiac-MRI（MyoPS 2025）三大公开医学数据集。 采用5折1-1单样本评估，GMPP在腹部数据上平均Dice分别为79.70%（MRI）和71.72%（CT），在心脏数据上平均Dice为64.37%，在所有比较方法中均获得最高或近乎最高的性能，优于现有训练自由方法。 局限性在于单点单框提示对复杂非凸结构（如心肌）可能不足，导致分割误差；缺乏针对性结构的提示规则和更细粒度的形状先验。

---

## 458. A matched-budget benchmark of airfoil parameterizations with XFOIL verification and a database-lookup baseline

**arXiv ID:** 2612.05269 | [PDF](https://arxiv.org/pdf/2612.05269v1)

**作者:** Shaoliang Yang `[一作]` (Santa Clara University), Jun Wang `[通讯]` (Santa Clara University)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Auto Encoder` `Tabular` `Benchmark`

对比七种形状参数化与数据库查找在相同候选评估预算下的二维不可压空气foil优化，使用NeuralFoil代理和XFOIL验证。 首次系统评估连续参数化在与数据库查找相同候选数量下是否能获得更优验证结果，并引入全弦正厚度检查与不同优化器的交叉实验。 使用NeuralFoil神经网络代理、CMA‑ES和L‑BFGS‑B优化器、XFOIL面板法验证、非均匀有理B‑样条、CST、Bezier、B‑spline、PCA、自动编码器和凸Hull Blend等参数化。 使用之前发布的1222条训练空气foil与306条保留集（自动编码器数据集）进行形状拟合和验证。 通过给定700候选评估预算、固定起始形状和重新播放机制比较结果，实验发现无一参数化在统计检验下优于经过负厚度清理的数据库查找，Hull Blend与NURBS虽最高但差异不显著。 实验仅涵盖二维不可压流、单一数据库、固定评估次数，未验证更高维或跨流态、未考察多目标或实际计算成本，仅在代理误差和重放失败率上存在差异。

---

## 459. SensiTeX: Sensitivity-Guided Recovery of Temperature, Emissivity, and Texture from Thermal Hyperspectral Images

**arXiv ID:** 2612.05254 | [PDF](https://arxiv.org/pdf/2612.05254v1)

**作者:** Jiale Lin `[一作]` (Westlake University), Fanglin Bao `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Auto Encoder` `Supervised Fine-Tuning` `Image` `Physics Related`

提出一种三阶段、敏感度引导的框架，能够从单张热红外高光谱图像中恢复温度、绝对光谱发射率和辐射纹理（TeX）三项物理场。 创新点包括：①首次实现绝对TeX场恢复；②利用环境源谱的场景共享估计与渲染状态（Renderer State）相结合的物理引导细化；③设计光谱邻域编码器（SNE）以自适应不同波段采样，实现跨光谱配置的鲁棒推理。 技术细节：热辐射模型分析与环境估计、渲染状态构造、SNE（基于波长距离的局部聚合与全局加权池化）、U‑Net空间特征提取、温度/纹理/发射率三头输出、组合损失（温度、纹理、发射率 + 辐射重建）。 数据集：DARPA Invisible Headlights（IH）真实热高光谱；HADAR 仿真数据；ECOSTRESS 光谱库；黑体实验（25°C/40°C）；FTIR 现场采集，用于跨相机验证。 与 TeX-UNet、TeX-Net、HADAR、SLOT 等方法对比。实验显示在 IH、HADAR 及黑体数据上均获得显著更低的温度 MAE/MSE、发射率 FEM‑MAE/SAM、纹理 MAE/SSIM。波段缺失实验表明模型在 20% 连续缺失下误差 <3%，在 40% 随机缺失下误差 <10%。推理时间约 5.55 s/图，压缩版可降至 2.78 s/图，显著快于 TeX‑UNet（26.8 s）与 TeX‑Net（6.76 s）。 局限性：依赖两源近似的环境模型，可能在强非朗伯体或极端大气条件下失效；单幅 HSI 的恢复对光谱噪声和光谱校准敏感；模型训练需要大量带有 TeX 标注的高光谱数据；对不同光谱采样的超分辨率或细粒度材质差异仍有提升空间。

---

## 460. Does Celebrity Political Endorsement Drive Political Participation? A Quasi-Experimental Study of Taylor Swift's 2024 Endorsement

**arXiv ID:** 2612.04658 | [PDF](https://arxiv.org/pdf/2612.04658v1)

**作者:** Siyi Song `[一作]` (University of Texas at Austin), Ashwin Rajadesingan `[通讯]` (University of Texas at Austin)

**关键词:** `Computers and Society` `Text`

通过对推特在2024年9月10日对民主候选人Kamala Harris的公开背书事件，采用差分中差分（DiD）和三重差分（DDD）方法，对Reddit上Taylor Swift粉丝与两组对照用户的政治评论行为进行因果分析。 ①首次在同一事件中同时使用两类对照组（音乐爱好者与其他名人粉丝），揭示对照组选择对结果的敏感性；②在政治倾向层面细分后，发现粉丝的政治动员方向与其原有意识形态一致；③证明粉丝参与度对动员效果的放大作用。 主要技术包括：Mahalanobis距离匹配、负二项回归、差分中差分、三重差分，以及基于对应分析的政治意识形态估计。 使用Pushshift与Arctic Shift收集的Reddit数据，涵盖87,617名Swift粉丝、87,617名r/Music对照用户、87,617名其他名人粉丝，外加对用户与子版块的政治倾向估计。 对照组分别为r/Music和其他名人粉丝；相对r/Music对照组，粉丝在事件后政治评论无显著变化；相对其他名人粉丝对照组，粉丝政治评论提升约12.5%（p<0.001）。在不同政治倾向子版块的三重差分显示，左倾、右倾以及无已知倾向粉丝均显著提升对应倾向子版块的评论量，右倾粉丝在右倾子版块的提升尤为显著。 局限性包括：仅以Reddit为样本，缺乏对其他平台与更广泛选民的外推；政治评论虽为参与前驱，但并不等同于投票行为；对意识形态的估计依赖长期行为，可能误判；未完全排除对照组对背书的曝光；AI机器人活动虽已筛除但仍可能影响结果；研究仅聚焦一位超级名人，结果可能不适用于其他名人。

---

## 461. CROSS-TRACE: Cost-Sensitive Linkage Auditing for Heterogeneous Security Alerts under Uncertain Evidence

**arXiv ID:** 2612.04900 | [PDF](https://arxiv.org/pdf/2612.04900v1)

**作者:** Halil Dursunoglu `[一作]` (Western Michigan University), Kaan Sulkalar `[通讯]` (Western Michigan University)

**关键词:** `Cryptography and Security` `Tabular` `Time Series`

本文研究在两类安全监测器报警事件未记录关联时，分析验证链接所需成本并给出基于有限样本的误报率上界，进而指导是否可认定两监测器的组合误报率低于预设阈值。 创新点在于将链接缺失问题转化为可计算的有限总体区间推断，并提出可容忍计数不确定与链接错误的鲁棒判定框架，同时评估主动查询策略在节省验证工作量方面的效果。 主要采用精确的二元表格推理、超几何分布区间、顺序抽样控制以及基于动态规划的成本敏感查询优化等统计与算法技术。 使用公开的工业过程监测数据HAI与网络流量数据CIC-IDS2017，构造了400个平稳无攻击样本对进行实验。 与传统噪声OR、基于阈值的bounded-OR以及随机抽样统计区间进行对比，结果表明在假设计数准确且链接可信的情况下，精确区间可在不完全检查所有索引时就给出结论；主动查询在某些耦合情况下可将验证成本降低约30%到50%，但在高重叠或随机耦合时效果不如最便宜优先策略。 实验局限在于采用人工构造的配对，缺少真实同步监测的事件关联，样本量有限且不满足独立同分布，链接与计数不确定性仅在模拟条件下评估，无法直接推广到现场部署。

---

## 462. EchoRG: Anatomy-Aware Echo Interpretation and Grounded Report Generation

**arXiv ID:** 2612.04843 | [PDF](https://arxiv.org/pdf/2612.04843v1)

**作者:** Yuyan Ge `[一作]` (University of Pennsylvania), René Vidal `[通讯]` (University of Pennsylvania)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Classification` `Transformer` `Vision Language Model` `Large Language Model` `Supervised Fine-Tuning` `Image` `Video` `Text` `Multimodality` `Biomedical Data` `Ultrasound`

开发了一种基于解剖结构感知的 EchoRG 框架，用于全面解剖超声学研究和基于发现的报告生成。 创新点包括将解剖结构作为中间表示，引入软视角-解剖先验以及将 604 个细粒度发现与报告生成解耦，提供可验证的中间结果。 采用多模态 Transformer，学习的解剖结构查询、软视角先验、视频/图像编码器以及 Qwen3.5‑9B 语言模型的 LoRA 微调。 使用 10,351 个内部 TTE 研究（约 85 张文件）以及 7,073 个外部 MIMIC‑IV‑Echo 研究进行训练与评估。 与 PanEcho、EchoPrime、EchoJEPA、EchoFM 以及 Qwen3.5、MedGemma 等基线对比，EchoRG 在 170 个可评估的二分类发现上平均 AUROC 0.843，测量 R² 超过 0.8，报告 RRF 与直接生成相当但更可审计，显示出显著性能提升。 局限性包括仅做回顾性评估、发现标签由规则提取导致噪声、以及未在临床实践中验证其真实效益。

---

## 463. GameStation: Benchmarking Multimodal Agents on Long-Horizon Modern Games

**arXiv ID:** 2612.05164 | [PDF](https://arxiv.org/pdf/2612.05164v1)

**作者:** Xiaoran Shang `[一作]` (University of Science and Technology of China), Lijun Wu `[通讯]` (Ant Group)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Benchmark`

构建了 GameStation 基准，提供 130 个长周期多模态任务，并设计 GameStationHarness (GSH) 以支持主动感知与可扩展记忆管理； 创新点包括：①针对长周期任务的细粒度评估器和多维度能力划分；②在游戏环境中实现可控观测时序与上下文切换的可扩展 harness；③通过细化进度打分消除最终结果相同却进度不同的歧义； 使用技术包括：容器化多游戏集成、暂停时钟协议、工具接口（键盘鼠标、可编程工具）、主动观测调度、记忆管理与上下文切换、自动化任务构造与分数校验； 使用数据集为 9 款现代 PC 游戏（Portal、Terraria、Slay the Spire、Art of Rally 等）中的 130 个任务，涵盖 4 个能力维度（谜题与空间推理、战略规划、组合执行、感知运动控制）； 在 NAL 与 GSH 两种 harness 下，对 12 个多模态大型语言模型进行评估；GSH 相较于 VISTA 提升 4.6–21.6 分，Claude‑Opus‑5.5 在 GSH 下最高完成率 53.7%，平均进度 57.4%；模型在不同维度表现差异明显，GSH 对部分模型收益显著； 局限性：即便在最优配置下完成率仍低于 60%，模型表现不均，GUI 专用模型在长周期任务中效果差；GSH 的优势依赖模型能有效利用主动观测与记忆管理，未彻底突破长时间视觉推理瓶颈；

---

## 464. MARS: Multi-Vector Retrieval with Fine-Grained Filtering on CPUs and SSDs

**arXiv ID:** 2612.04573 | [PDF](https://arxiv.org/pdf/2612.04573v1)

**作者:** Juelin Liu `[一作]` (University of Massachusetts Amherst), Marco Serafini `[通讯]` (University of Massachusetts Amherst)

**通讯引用:** 2444 | [OpenAlex ID](https://openalex.org/A5068345732)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Text`

提出 MARS，一种能够在 SSD 上完整托管多向量检索索引的 CPU 引擎，利用分区文档分数归约、AMX 矩阵单元 MaxSim 计算、相似性排序的 SSD 存放以及不确定性引导的再排序，显著提升吞吐量并降低内存需求。 创新点包括：① 分区归约将分数合并保持在 CPU 缓存内；② 在 AMX 矩阵单元上实现一次性解包多 token 计算；③ 基于文档 Chamfer 相似性进行离线 SSD 排序，减少 I/O ；④ 共享获胜器误差模型在不确定性再排序中动态决定读取低位残差，从而减少磁盘读取量。 核心技术：RaBitQ 量化与残差编码、AMX 矩阵乘、分区缓存化归约、基于图的相似性排序、共享获胜器误差模型、动态页面伙伴读取、流水线化 I/O 与计算交错。 使用 ColBERTv2 编码的文本检索数据集：LoTTE、HotpotQA、MS MARCO；以及更大规模的 Wikipedia（21M 文档）和 MS MARCO v2（138M 文档）。 与 LEMUR、EMVB、GEM、IGP、PLAID 等 5 款主流 CPU 引擎比较，MARS 在 Recall@100≥0.95 时实现最高 7.9×（几何平均 4.4×）的吞吐量，同时内存占用仅为现有最快引擎的 1/77–1/174；在 SSD 上完整索引时仍保持 12–19× PLAID 的速度；p99 延迟低于 100 ms，支持多驱动扩展。 局限性：需要离线预先按相似性排序记录，新增文档需重新排序；对大规模语料的 IVF 搜索仍昂贵；SSD 读取速率随长时间连续访问下降，需周期性重写；共享获胜器误差模型仅在 ColBERTv2 文本嵌入上校准，未验证视觉或其他模态。

---

## 465. ExAb-OPT: Reducing Exact-Payload Exposure in LLM-Based Optimization through Executable Abstraction

**arXiv ID:** 2612.05290 | [PDF](https://arxiv.org/pdf/2612.05290v1)

**作者:** Zezhen Ding `[一作]` (Hong Kong University of Science and Technology), Jiheng Zhang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文提出 ExAb-OPT，一种将问题抽象化交给本地小模型、将公式化与代码生成交给托管大模型的框架，实现优化建模的自动化与数据最小化。 创新点在于构建可执行的抽象接口与延迟绑定机制，使得敏感数值与实体仅在本地执行时绑定，同时保持外部模型能够生成完整可执行优化程序。 使用技术包括：本地 Qwen3-32B 进行数值与实体占位符抽象、外部 Frontier LLM（如 Qwen3.5‑397B、DeepSeek‑V3.2 等）生成 Pyomo 代码、后端本地执行绑定数值、以及多种对抗性抽象评估方法。 实验数据集涵盖 288 条公开 OR 任务，来自 NLP4LP、NL4OPT、IndustryOR、MAMO、LogiOR 等基准，并使用合成 Privasis 文档进行固定攻击者恢复测试。 与直接提示、通用/规则掩码、FPE、mLDP 等方法相比，ExAb-OPT 在微观层面保持 78.82% 的目标准确率（仅损失 2.78%），而固定攻击者精确恢复率从 77.38% 降至 24.03%，显示了显著的数据隐私提升；此外在六个不同外部 LLM 上保持 74.03–81.64% 的宏观准确率，验证了接口的可迁移性。 局限性包括：依赖托管 Frontier LLM，无法提供完整的隐私安全保证；对抗性攻击仅限于固定模型，未覆盖更强攻击；抽象过程中仍可能出现语义对齐错误；未来工作需评估更小本地抽象模型和更严苛的攻击场景。

---

## 466. Non-small cell lung cancer segmentation in computational pathology based on rule-based synthetic training data

**arXiv ID:** 2612.05295 | [PDF](https://arxiv.org/pdf/2612.05295v1)

**作者:** Leonid Mill `[一作]` (MIRA Vision Microscopy), Frauke Wilm `[通讯]` (MIRA Vision Microscopy)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Generation` `Domain Adaptation` `Convolutional Neural Network` `Transformer` `Image` `Biomedical Data`

本文利用专家制定的规则生成参数化的肺组织合成图像，训练出仅基于合成数据的多类分割模型，并在真实病理图像上实现残余可行性肿瘤量化与肺癌亚型分类。 创新点在于完全消除对真实图像标注的需求，采用无学习的规则驱动合成与自动像素级标注，从而实现高质量分割模型的跨域迁移。 技术方法包括规则化参数化模拟、U‑Net+MiT‑B2 编码器、CutMix 与图像增强、MIL（多实例学习）分类以及 OpenMidnight 视觉模型进行特征空间覆盖评估。 使用了 1.5 万张 MIRA 合成图像（4096×4096，40×）作为训练集，真实数据集包括 IGNITE 与 NextGen 分割基准、CPTAC 与 TCGA 用于亚型验证，以及 Re‑GraDE 多中心后处理样本用于残余肿瘤评估。 通过在 IGNITE 与 NextGen 上无微调评估，MIRA 模型在全局 Dice 上达到 0.68–0.73（vs 0.77–0.83 的真实数据基线）；MIL 亚型分类 AUROC 为 0.93；残余可行性肿瘤（RVT）估计与 30 名病理学家中位数的 Pearson 相关系数为 0.85，阈值分类（≤10% vs >10%）的一致率为 77%。 局限性包括合成数据未涵盖所有罕见亚型与淋巴结组织；合成图像的多样性受参数范围限制；评估受限于 30 例样本和人工定义的肿瘤床区域；未与混合真实‑合成训练方案进行系统对比。

---

## 467. StableVG: Maintaining Language-Target Correspondence for Robust Remote Sensing Visual Grounding

**arXiv ID:** 2612.05066 | [PDF](https://arxiv.org/pdf/2612.05066v1)

**作者:** Yu Wan `[一作]` (Wuhan University), Qiangqiang Yuan `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Mixture of Experts` `Vision Language Model` `Multimodality` `Image` `Text` `Benchmark`

论文提出StableVG框架，实现遥感视觉定位在光学、SAR和红外多模态下的鲁棒定位。 创新点在于三大设计：PI-MoE混合专家实现模态适配；基于目标索引的跨描述记忆消除定位漂移；文本保护的统计扰动提升对退化图像的稳健性。 采用GroundingDINO基础模型，配合LoRA参数高效微调、PI-MoE、记忆一致性损失和文本保护扰动等技术。 构建TriS-RSVG基准，包括OPT-RSVG、SARVG、ISDD等光学、SAR、红外船舶图像，包含三级描述与四种测试条件，共36个评测设置。 与LoRA、OTA-Det-L等基线对比，在TriS-RSVG上StableVG实现mIoU从30.26%提升至41.69%（+11.43个百分点），Pr50从36.01%提升至50.75%；在OTA-Det-L上mIoU提升2.71个百分点。 限制在于仍需大量标注数据，对极端退化条件下的多目标定位未充分验证，且模型参数约1.54M，仍有优化空间。

---

## 468. Pixel2Primitives: Geometry-Aware Reconstruction of Editable Scientific Figures

**arXiv ID:** 2612.05044 | [PDF](https://arxiv.org/pdf/2612.05044v1)

**作者:** Jinhui Yin `[一作]` (Nanjing University), Qi Zhang `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Segmentation` `Domain Adaptation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本研究提出了Pixel2Primitives框架，能够将栅格化的科学图表自动重构为可在PowerPoint中逐个元素编辑的原生对象； 创新点包括：①将视觉感知与几何构建解耦，使用层级化的点、路径和部件表示；②引入VLM规划与批评器循环进行几何校正；③基于大规模PDF→PPTX数据引擎实现SAM在科学图表领域的自适应；④构建P2PBench基准评测视觉逼真度与编辑可行性； 采用的技术包括：领域自适应的SAM进行分割；多模态VLM进行任务规划、几何观察生成与批评器反馈；数值拟合将观察转为可编辑原生几何；PDF→PPTX解析引擎（PyMuPDF、DrawingML）生成可编辑PPT； 数据集方面，构建了98,861幅科学图表（9.1M实例）用于SAM适配；另外构造了150幅专家核验的P2PBench图表；基准实验亦使用PPTBench的500幅图表； 通过与DrawAI、AutoFigure-Edit、CraftEditor等基线在P2PBench及PPTBench的对比，Pixel2Primitives在视觉逼真度（94.36）和编辑可行性（93.40）均优于基线，PPTBench整体得分从71.57提升至79.64； 局限性：几何细化需要多轮模型调用，密集或相交线条及复杂曲线仍难以精准识别；框架侧重离散形状、连线、文本、公式与图像，统计图表和连续绘图仍待扩展；不同的PPT重构可能存在多重合理解，评测时存在主观性。

---

## 469. System Prompt Extraction against Vision-Language Models

**arXiv ID:** 2612.05070 | [PDF](https://arxiv.org/pdf/2612.05070v1)

**作者:** Khanh Nguyen `[一作]` (Computer Vision Center, Universitat Autonoma de Barcelona), Dimosthenis Karatzas `[通讯]` (Computer Vision Center, Universitat Autonoma de Barcelona)

**关键词:** `Machine Learning` `Adversarial Attack` `Diffusion model` `Reinforcement Learning` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

通过强化学习训练扩散模型生成对抗图像，从视觉输入中提取部署的视觉语言模型的隐藏系统提示。 首次揭示视觉通道为系统提示提取的新攻击面，并提出基于扩散模型的RL优化生成器，避开传统梯度攻击与噪声防御。 利用Stable Diffusion v1.5、LoRA微调、DDPO强化学习，并以系统提示的对数似然作为奖励信号进行训练。 在ChatGPT‑Roles、Awesome‑ChatGPT‑Prompts和Unnatural Instructions三套公开系统提示数据集上进行评估。 与手工查询、PLeak、VJAP‑Leak等基线对比，Gray‑box场景下可达约40% Exact Match，Black‑box跨模型迁移仍保持30%–80%，显著优于文本基线。 对目标模型的前向评分访问（gray‑box）依赖性强；跨模型迁移性能随模型差异而下降；缺乏对无训练集情形的自适应方案；对图像检测仍有一定脆弱性，需配合输出层过滤。

---

## 470. NaijaWeb: Advancing Pretraining for Low-Resource Nigerian Languages with a Quality-Filtered Web Corpus

**arXiv ID:** 2612.04941 | [PDF](https://arxiv.org/pdf/2612.04941v1)

**作者:** Ruggero Marino Lazzaroni `[一作]`, Jana Lasser `[通讯]`

**关键词:** `Computation and Language` `Representation Learning` `Data-Centric Learning` `Benchmark` `Transformer` `Large Language Model` `Text`

构建并发布了一个针对尼日利亚三大少数语种（豪萨语、伊博语、约鲁巴语）的高质量Web语料库，并训练质量分类器用于筛选文档。 结合人工标注的质量分类器、专门的机器翻译站点过滤规则以及跨快照Deduplication，显著提升了低资源语种的文本质量；同时与其他主流语料库在同等token预算下进行对比，证明其效果更好。 Common Crawl爬取、GlotLID语言识别、Gopher、WURA规则、MinHash去重、AfroXLMR-base微调的二分类器、Byte-level BPE tokenizer、预训练小型语言模型评估。 30个2024-2026年Common Crawl快照、手工重抓的新闻社区站点、FineWeb-2未覆盖的文档、WURA、MADLAD-400、HPLT 2.0等比较语料库。 在12个held‑out集合（AfriMMLU、FLORES-200、MasakhaNEWS、Wikipedia）上以bits/byte为指标，对同token预算下的10轮预训练进行多次种子实验；新语料库在10轮后平均loss比WURA低0.0079bits，整体表现优于FineWeb‑2、MADLAD‑400、HPLT 2.0。 仅评估单一模型大小与bits/byte指标，未涉及下游任务；标注样本量有限、未考虑非正式或代码切换文本；机器翻译过滤仅靠URL规则，可能漏检；未对Unicode规范化、主题标签等做进一步处理。

---

## 471. When Labels Are Scarce: Rethinking GitHub Issue Classification

**arXiv ID:** 2612.04975 | [PDF](https://arxiv.org/pdf/2612.04975v1)

**作者:** Yasaman Abedini `[一作]` (Sharif University of Technology), Leila Sadat Alavi Tabatabaie `[通讯]` (Sharif University of Technology)

**关键词:** `Software Engineering` `Classification` `Domain Adaptation` `Meta Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark`

对GitHub问题分类在跨仓库迁移条件下的泛化能力进行系统性实验，评估仓库迁移对模型性能的影响，并探索数据扩增、LLM提示以及异构模型集成等缓解策略。 首次将Fine-tuned文本分类器与LLM语义预测结合的异构元学习集成方法引入问题分类领域，证明该方法能部分缓解仓库迁移带来的性能退化。 使用RoBERTa、SetFit、GPT-4o-mini、Gemini、Llama等预训练模型，进行Fine-tune、Zero-shot/语义抽象提示以及多模型元学习集成。 实验基于NLBSE'24 3K 问题基准、700K 大规模数据集以及人工挑选的相似仓库数据集。 与单一Fine-tuned模型、数据扩增、LLM提示进行对比，结果显示仓库迁移使F1平均下降约12–16%，数据扩增与LLM提示并未显著提升，而异构元学习集成可提升1.5–5.9个百分点。 集成虽能缓解迁移损失，但并未完全消除；提升效果在不同仓库和类别间不均，缺乏针对性领域适配和迁移补偿机制。

---

## 472. MuddleBench: Benchmarking LLM Agents Across Surface Ambiguity and Information Completeness

**arXiv ID:** 2612.05041 | [PDF](https://arxiv.org/pdf/2612.05041v1)

**作者:** Beiduo Chen `[一作]` (LMU Munich), Barbara Plank `[通讯]` (LMU Munich)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文构建了一个新的基准，用四种匹配版本（清晰完整、模糊完整、清晰不完整、模糊不完整）来系统评估语言模型在多轮交互中何时请求澄清。 创新点在于将表面歧义与信息完整性两个维度分离，并通过规则化编辑生成四对匹配请求，揭示了模型在询问决策中的不足，并证明匹配监督能显著提升其澄清行为。 采用规则推导的歧义与缺失编辑、程序化检查、LLM评估、单步监督微调（LoRA）以及轨迹微调等技术。 使用了来自38个现有数据集的转写、信息移除和可执行代理基准，并通过这些来源衍生出13条歧义规则和19条完整性规则来构造基准。 在14个开源模型上进行零样本和微调实验，发现匹配版本微调可将完整性效应从0.2提升至0.9，询问率在AC单元保持低水平，而仅训练完整版本会导致误询问；但单步微调对任务成功率影响有限，需结合轨迹训练才能兼顾澄清和任务完成。 局限性包括仅针对英文工具使用场景、受控请求无法覆盖自然对话中的多样性，以及评估聚焦于首次决策而非后续交互效果。

---

## 473. Does Inference-Time Reasoning Really Improve Video Understanding?

**arXiv ID:** 2612.04859 | [PDF](https://arxiv.org/pdf/2612.04859v1)

**作者:** Zhuohao Yu `[一作]` (Carnegie Mellon University), Nanyun Peng `[通讯]` (University of California, Los Angeles)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Large Language Model` `Chain-of-Thought` `Video` `Multimodality` `Benchmark`

系统评估了现有视频问答基准中的捷径，并提出了需时间定位的全新基准 TVGBench。 创新点包括：① 四类捷径的人工验证分类法；② 1,500道需同时答题和定位的时间定位基准；③ 在同一帧采样条件下量化推理时思考（Chain-of-Thought）的效果。 使用技术：多模态语言模型（Qwen3‑VL、Gemma‑4等）的思考模式切换；帧采样密度控制（0.02–2 FPS）；基于 chain‑of‑thought 的推理；人类验证的捷径分类器。 数据集：VideoMME、Video‑MMMU、LVBench、TVGBench（由 ActivityNet、Charades、EgoNLQ、HiRest、TACoS 等视频源衍生的时间定位问题）。 比较方法：在固定帧率下切换思考/不思考，计算 MCQ 正确率与时间定位准确率；结果显示：① 思考在稀疏帧下效果有限；② 随着帧率提升，准确率显著提升；③ 在 TVGBench 上，思考对捷径题提升+3.99点，对非捷径题下降‑2.84点；帧率从0.2 FPS提升到1 FPS平均提升 MCQ +19.84 点。 局限性：仅评估固定网格采样（最大 768 帧）；使用官方思考开关，未探索自适应采样或流式记忆；捷径分类依赖人工验证，可能有漏判；缺少对长时序视频或实时推理的深入研究。

---

## 474. AreaCatcher: Microgesture-Based Quasi-mode Parallel Multi-selection for Gaze+Pinch

**arXiv ID:** 2612.05181 | [PDF](https://arxiv.org/pdf/2612.05181v1)

**作者:** Jinwook Kim `[一作]` (KAIST), Ken Pfeuffer `[通讯]` (Aarhus University)

**关键词:** `Human-Computer Interaction`

提出并实现了 AreaCatcher，一种在 XR 头戴设备上基于视线+手势的并行多目标选择技术，并在 30 名受试者的实验中评估了六种变体（三种微手势+两种区域定义方式）。 创新点：①首次将微手势（半捏、微点、侧指捏）与传统的 Gaze+Pinch 结合，实现无缝切换到并行区域选择；②在相同手势框架下同时比较手部与视线两种区域定义方式；③提出“AreaCatcher”框架，可在文件管理、3D 对象控制等场景直接应用。 技术：XR 交互（Meta Quest Pro）、视线跟踪、手势识别（半捏、微点、侧指捏）、Unity 3D、Velocity‑based 缩放、1€ 滤波器、统计分析（重复测量 ANOVA、Friedman、Wilcoxon 等）。 数据集：实验使用自建的 2D 网格目标（3×3、4×4、5×5 共 25 个圆形目标），无公开数据集；所有指标均来源于实验记录（完成时间、手部位移、误激活、NASA‑TLX、SUS）。 比较方法：在 30 名受试者中进行 6 种条件的对比实验（3 种微手势 × 2 区域方式 × 3 目标密度），采用 3‑way 反复测量 ANOVA 评估主效应与交互效应；主观评估通过 SUS、NASA‑TLX、满意度量表，排名与访谈进一步确认。性能结果：半捏 + 视线定义最快（平均完成时间最低、转移成本最低），但误激活率最高；微点误激活率最低，手部定义在大尺寸布局上误差更高；视线定义在 5×5 时显著优于手部。 局限性：①仅在平面 2D 任务中验证，未测试非规则网格或需要头部移动的情况；②未考虑 3D 空间中的遮挡与深度搜索；③手势识别使用固定阈值，未进行个体化校准；④实验场景为单一任务，未评估与序列选择或持久模式切换的完整工作流。

---

## 475. MOTSR: Learning Multi-Order Temporal Dynamics with Spatial Residuals for Generalizable AI-Generated Video Detection

**arXiv ID:** 2612.04851 | [PDF](https://arxiv.org/pdf/2612.04851v1)

**作者:** Hang Wang `[一作]` (Xi'an Jiaotong University), Chao Shen `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Video`

提出双分支框架MOTSR，联合学习多阶时间差异与空间高通残差，完成AI生成视频的检测。 创新点在于同时利用第一、二阶时间差特征与高频空间残差，并通过辅助分类和logit融合提升跨生成器的泛化能力。 技术包括冻结CLIP ViT‑L/14提取特征、Transformer编码多阶差分、轻量级卷积提取高通残差、注意力池化及双分支logit融合。 使用GenVideo训练集和内部验证集，评估跨5大基准（GenVideo、EvalCrafter、VideoPhy、VidProM、GenVidBench），涵盖46个生成器子集。 与18种基准对比，MOTSR在所有5个基准上均取得最高AP/AUC/ACC，平均AP 98.34%、AUC 98.38%、ACC 89.73%，显著优于最强对手。 局限在于依赖预训练CLIP特征和固定分辨率，对极端压缩或新型生成模型的适应性尚待验证；同时模型推理时仍有一定计算开销。

---

## 476. Shots Are Not Enough: Mask Coverage and Shot Precision in Adversarial Evaluation of Stochastic Quantum Neural Networks

**arXiv ID:** 2612.04756 | [PDF](https://arxiv.org/pdf/2612.04756v1)

**作者:** Pablo Rivas `[一作]` `[通讯]` (Marist University), Pablo Rivas (Marist University)

**关键词:** `Machine Learning` `Adversarial Attack` `Tabular`

本文通过冻结预算分配标签B=KS，系统评估了有限射击和掩码覆盖在随机量子神经网络对抗鲁棒性中的相互作用，并比较了参数移位和SPSA估计器的攻击强度与物理成本。 创新点在于：①将掩码数量K与每掩码射击数S分离，并以B=KS作为资源分配标识；②为一量子模型提供完整512掩码的期望参考，二维模型提供量化验证的K银行；③在相同科学设定下对比参数移位与SPSA的攻击效果，揭示后者在验证配置下始终弱于前者。 采用的技术包括参数移位梯度估计、SPSA随机梯度估计、期望与预测NLL目标、量子随机遮罩(dropout)机制、冻结实验设计以及对物理执行成本的完整记录。 使用的二维合成数据集为Circle和Moons，并在每个数据集上以五个训练种子进行实验。 在B=128、512、2048三预算以及对应的(K,S)分配下，比较了鲁棒准确率、条件攻击成功率与NLL等指标。结果显示：更大预算略微提升攻击效果；在验证配置下SPSA始终弱于参数移位；B2048下下游指标满足阈值，但梯度一致性未通过，表明需进一步提升本地梯度精度。 局限性包括：仅在理想线路的有限射击模拟环境下验证；模型规模较小，遮罩率固定为q=0.05；未考虑硬件噪声、量子回路翻译及更大网络或不同数据集的推广性。

---

## 477. When Text Lies, Patches Don't: Jacobian Lenses for Object Hallucination Detection in Multimodal LLMs

**arXiv ID:** 2612.04517 | [PDF](https://arxiv.org/pdf/2612.04517v1)

**作者:** Davide Bucciarelli `[一作]` (University of Modena and Reggio Emilia), Feng Liu `[通讯]` (Huawei Heisenberg Research Center)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

本论文提出了一种针对多模态大语言模型的视觉Jacobian透镜（J-Lens for Visual Tokens）及其对应的轻量级幻觉检测器（JAMES），能够在模型内部多层视觉表征上准确解码对象信息并检测生成文本中的幻觉对象。 创新点在于将Jacobian Lens的概念从文本域迁移到视觉域，并通过将视觉源位置与监督文本目标分离、使用对象列表提示训练，使得在早中层即可获得高质量视觉解码；随后将多层视觉证据与文本解码状态结合，形成新的幻觉检测框架。 主要技术包括：闭式Jacobian Lens求解、视觉与文本位置分离的雅可比矩阵估计、对象列表自监督提示、拼接多层视觉证据向量、对文本解码状态做PCA降维以及基于逻辑回归的检测器。 实验使用了COCO（训练500图像，测试5000图像）作为基准数据集，并在Objects365和Pascal VOC两大公开数据集上进行零样本迁移验证，全部使用公开的图像对象分割与注释信息。 与14个现有的零样本与训练型幻觉检测器比较，JAMES在COCO上实现最高AUROC 95.6（Qwen3.5-4B），在Objects365上最高AUROC 83.9，且在Pascal VOC上取得5/6模型的最佳AUROC；相较最强对手提升约1.1–2.6 AUROC、5.3–9.9 AUPR。 局限性包括：在网络最深层视觉表征对文本影响弱，导致解码质量下降；检测效果依赖于对象列表提示的准确性；对极小或多词对象名称的处理仍不够完善；并且需要在每个模型上单独求解Jacobian矩阵，虽为闭式但仍具一定计算成本。

---

## 478. On the number of equivalence classes of LCD codes of dimension $2$

**arXiv ID:** 2612.04457 | [PDF](https://arxiv.org/pdf/2612.04457v1)

**作者:** Masaaki Harada `[一作]` (Tohoku University), Keito Yamaguchi `[通讯]` (Tohoku University)

**关键词:** `Information Theory`

本文研究了维数为2的三元LCD码与四元Hermitian LCD码，在长度满足n≥2d的前提下，给出了等价类数量的显式公式，并给出了构造方法； 创新点在于首次对三元LCD码和四元Hermitian LCD码的等价类数进行精确计数，揭示了等价类数随长度周期性变动，并得到以d为参数的闭式表达式； 主要采用组合计数、群作用(S3和A4)与矩阵行列式判定LCD性质相结合的理论技术； 本文不涉及数据集，所有结果均来自理论推导与符号计算； 论文并未与实验或其他方法进行性能比较，仅在理论上证明公式的正确性； 局限性包括：仅适用于维数为2的码；长度需满足n≥2d；未考虑更高维度或不同域下的LCD码。

---

## 479. PDG-CORDIC: A Posit-Decode-Guided Low-Latency CORDIC for Activation Function

**arXiv ID:** 2612.04877 | [PDF](https://arxiv.org/pdf/2612.04877v1)

**作者:** Yibo Rui `[一作]` (Southeast University), Jiajun Zhang `[通讯]` (Southeast University)

**关键词:** `Hardware Architecture` `Computational Efficiency`

在 edge-AI 加速器中提出了一种 Posit 解码引导的 CORDIC 算法，以降低非线性激活函数的延迟和能耗。 创新点在于利用 Posit 形式的 regime、exponent、fraction 字段来动态调度 CORDIC 迭代、实现输入规模感知的调度、旁路选择和自适应终止，从而大幅减少迭代次数并保持误差界定。 使用 Posit-CORDIC、分段调度、ROM 预表、线性/双曲 CORDIC 单元、Quire 兼容寄存器以及软硬协同的多功能激活器实现。 采用 HuggingFace Transformer 预训练模型的 BERT/ALBERT/ELECTRA/GPT-2/T5/LLaMA 等的激活值作为数据集。 与 POCO 基线进行比较，评估 PPA（延迟、面积、功耗）和迭代/误差指标，结果显示在 12 位 Posit 上 PDG‑CORDIC 在 tanh、sigmoid、softmax 的关键路径延迟分别降低 41.7%-45.2%、37.8%-42.1%、20.2%-30.9%，PDP 降低 21%-24.1%、10.5%-15.7%、58.7%-63.1%，迭代次数平均降低超过 50%。 局限在于对较小位宽（10 位）时控制开销导致面积略增，且对特殊 Posit 格式的支持依赖预先生成 ROM，需针对更宽位宽或动态精度的进一步研究。

---

## 480. What Standard Evaluation Misses in Small-Model RLVR: Evidence from 30 Countdown Training Runs

**arXiv ID:** 2612.04560 | [PDF](https://arxiv.org/pdf/2612.04560v1)

**作者:** Yongsheng Lian `[一作]` `[通讯]` (University of Louisville), Yongsheng Lian (University of Louisville)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

对Qwen2.5-1.5B-Instruct进行30次Countdown训练，评估模型在多种指标下的表现，尤其关注训练过程中的输出长度、熵、Prompt鲁棒性、格式化与正确性以及多样采样覆盖率。 系统性揭示了RLVR训练中存在的大规模跑间波动、标准Prompt下隐藏的差异、严格评分中因格式化导致的误增益，以及单次采样准确率与多样采样覆盖率的偏离，提出了更全面的评估与报告规范。 采用PPO、GRPO以及DAPO‑style（上限clip宽化）三种策略训练RLVR模型，并利用Vera训练框架、vLLM推理、严格与灵活评分器、以及pass@k覆盖率测算。 训练使用Countdown任务的5万条示例；评估使用四大公开数据集：GSM8K、MATH、BBH、MMLU-Pro。 在方法均值上未发现显著差异，跑间方差远大于方法间差异；早期缩短的运行在标准Prompt下表现略差，但在训练Prompt下差距更大；严格评分提升主要由格式化改进驱动；覆盖率方面，22个检查点在64次采样下的MATH‑500解题率低于基线。 仅针对1.5B规模模型与算术任务，种子数量有限（10个/方法），DAPO‑style未包含完整公开实现，熵/长度阈值为后验设定，Prompt鲁棒性仅在GSM8K上做了控制，未对所有评测集做类似实验。

---

## 481. PLSS-UDA: Pseudo-Label Self-Selection for Unsupervised Domain Adaptive Image Deblurring

**arXiv ID:** 2612.05207 | [PDF](https://arxiv.org/pdf/2612.05207v1)

**作者:** Jie Zhang `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Weijia Wen `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Domain Adaptation` `Convolutional Neural Network` `Image`

提出一种基于 Mean Teacher 的无监督域适应盲图像去模糊框架 PLSS-UDA，利用伪标签自选机制和亮度一致性损失实现跨域去模糊。 创新点：①首次将 Mean Teacher 伪标签策略系统性应用于跨域去模糊；②设计伪标签自选（PLSS）机制，结合无参考图像质量评估 MANIQA 动态筛选高质量伪标签；③引入亮度一致性损失，约束恢复图像的亮度分布，消除颜色失真。 技术手段：Mean Teacher 双网络（学生-教师）与指数滑动平均；伪标签自选规则（基于 MANIQA 分数）；多任务损失（PSNR、L1、亮度损失、内容损失）；预训练 NAFNet/Stripformer 模型；数据增强与训练策略。 使用公开去模糊基准数据集：GoPro、HIDE、REDS、RealBlur（R、J）、RSBlur、ReaBlur 等，进行跨域训练与测试。 与多种监督与无监督去模糊方法（Stripformer、NAFNet、CycleGAN、FCLGAN、Blur2Blur、UDA-Deblur、UIMUDA、UAUDeblur 等）对比；在 GoPro、HIDE、REDS、RealBlur、RSBlur 上均获得最高或相近的 PSNR/SSIM，平均 PSNR 提升约 1 dB，SSIM 提升约 0.005，证明性能领先。 局限性：①依赖预训练模型，若预训练不足可能导致效果退化；②伪标签自选依赖 MANIQA 的质量评估，可能在极端噪声/模糊情况下误判；③亮度一致性损失仅约束亮度通道，对其他色彩失真缺乏直接约束；④训练过程需要多次教师-学生迭代，计算开销较大。

---

## 482. Does Multi-Agent Debate Beat Sampling? Correction, Dependence and Measurement Error

**arXiv ID:** 2612.04570 | [PDF](https://arxiv.org/pdf/2612.04570v1)

**作者:** Yongsheng Lian `[一作]` `[通讯]` (University of Louisville), Yongsheng Lian (University of Louisville)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本文重新跑了多篇多代理辩论实验，并在四个推理基准上对开源模型进行全面评估，提出完整的评估框架并将辩论效果分解为修正、依赖、投票规模和评分误差四项； 创新点在于构建四项分解框架，揭示解析器、种子和提示错误导致的先前结论失真，并通过匹配私有修订对照验证交流的真实贡献； 技术手段包括多代理辩论框架、vLLM推理、两阶段答案读取器、等量采样基线、匹配私有修订对照以及基于一轮回顾概率的辩论模拟； 使用的数据集为GSM8K、MATH（难度4‑5）、MMLU‑Pro（14学科）和SuperGPQA（285学科）等四个推理基准； 对比方法为等量调用采样和匹配私有修订，结果显示仅在Qwen3.8+MATH 4,096标记下出现3.1点优势，其余设置均无显著提升或落后，说明辩论并非普遍优于独立采样； 局限性包括只研究6个7‑27B参数的开源模型，未覆盖前沿系统；验证读取器仅针对部分模型；部分输出难以解析；对Qwen3.8的评估受限于解析器；未测试更大token限制和更强模型等情形。

---

## 483. EchoMem: Evaluating Implicit Associations in Long-Term Conversational Assistants

**arXiv ID:** 2612.05380 | [PDF](https://arxiv.org/pdf/2612.05380v1)

**作者:** Ruofan Hu `[一作]` (Zhejiang University), Zhou Zhao `[通讯]` (Zhejiang University)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

构建并评估了 EchoMem 基准，用于检验长短期对话助手在隐式关联上的表现； 提出九种隐式关联的分类法，结合内存效用验证与动态评分表，系统化评估隐式关联的生成与利用； 使用 DeepSeek‑V4.1‑Flash LLM 与 Qwen3 Embedding 进行内存构建、检索与生成，实验覆盖 RAG、schema、graph、progressive disclosure 等多种内存架构； 基于 BEAM 生成的 LLM 模拟对话，筛选 1,309 个实例，包含 18K–193K token 的对话历史； 通过三阶段评估（保留率、投递率、利用率）与 GT 对比，发现系统保留率高达 98% 但投递率仅 52%，E2E 约 47%（低于 GT 76%），不同架构表现差异显著； 局限包括：缺乏真实用户长期交互数据，跨域与分类推理仍表现不足，已投递内存的实际利用率低，且评估可能受数据偏差影响。

---

## 484. Abundance through Automation: Robots, AI and Universal Desired Resources for a Society of Care

**arXiv ID:** 2612.05386 | [PDF](https://arxiv.org/pdf/2612.05386v1)

**作者:** Eduardo C. Garrido-Merchán `[一作]` `[通讯]` (Universidad Pontificia Comillas), Eduardo C. Garrido-Merchán (Universidad Pontificia Comillas)

**关键词:** `Computers and Society` `Optimization` `Tabular`

设计了一套在全自动化、无劳动投入的经济体中，利用无所有者机器细胞（cell）并以五条公开宪章为治理框架，构建了自我复制、按生态预算运行、按份额分配红利、公开记录、随机陪审团监督的自治机制，并用理论证明其在收入、生态约束、效率、和平与稳健性方面的保障。 创新点在于：
• 以机器自身为“生产主体”，消除传统所有者和工资机制；
• 通过“细胞”自我复制与公共宪章实现无中心自治；
• 用等额、不可转让的红利覆盖基本需求并按生态预算分配剩余产出；
• 采用生态足迹矩阵与生命周期足迹统一计算生产与消费的生态影响；
• 通过随机陪审团和公共记录实现去中心化的审计与合规；
• 理论上证明在稀缺与充足状态下均衡即Pareto最优，且冲突动机随稀缺程度下降。 技术与方法：
• 形式化的经济模型与均衡分析（强凸/强凹优化、Karush‑Kuhn‑Tucker 条件、tâtonnement 梯度法）；
• 生态足迹矩阵 Φ 与生命周期足迹 Φ_g 的构造；
• 价格求解的投影梯度迭代（L‑Lipschitz）；
• 随机模拟与实验验证（synthetic federation、coordination without a center、resilience and oversight、national emissions）；
• 对冲突动机与安全成本的理论界定；
• 使用公共预算约束与等额红利的线性规划分析。 数据集：
• 合成实验参数（N=2000 人、M=20 节点、n=8 商品、B=3 边界、生命周期足迹与需求分布均为随机生成）；
• 实际国家碳排放数据（2023 年全球各国/地区 CO₂ 排放量），用于 national emissions 实验。 比较方法与性能：
• 与传统配额/祖传份额方案对比，评估需求满足率、剩余效用、冲突动机、价格波动等指标；
• 通过多轮配对协商实验检验去中心化价格发现的有效性；
• 通过理论与实验比较证明：在稀缺环境下等额红利使得需求满足率更高、冲突动机更低；在充足环境下价格趋零，所有人获得期望组合；
• 价格收敛速度与误差分析显示梯度法可在几十轮内实现与理论一致的均衡；
• 稳健性实验显示在细胞故障、审计误差等情形下系统仍能保持大部分需求满足，且安全成本随备份比例与陪审团规模下降。 限制与未解问题：
• 假设劳动已完全被机器人替代，忽略非可复制投入（如土地、矿产）和动态发展；
• 需要强假设：技术可自由复制、开放设计、无外部协同/合谋；
• 价格可达与收敛性仅在静态、零利率情形下证明；
• 需求认证与教育提升诚信的机制仅被假设而未建模；
• 审计效率与陪审团诚实度的实际可实现性需实验验证；
• 对实际生态系统的多维约束（碳、土地、能源、社会系统）未完全纳入；
• 过渡路径、动态利率、资产价值变动、机器人折旧周期等均未考虑；
• 需进一步研究学习代理如何实现宪章、如何在多边协商中设定预算与备份、如何处理多重生态边界。

---

## 485. PathConFuzz: Constraint-Guided Fuzzing via Path Analysis for Web Applications

**arXiv ID:** 2612.05131 | [PDF](https://arxiv.org/pdf/2612.05131v1)

**作者:** Xiarun Chen `[一作]` (Peking University), Tsong Yueh Chen `[通讯]` (Swinburne University of Technology)

**关键词:** `Software Engineering` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

提出了 PathConFuzz 框架，结合静态路径发现、LLM 语义推理与约束引导的模糊测试，自动检测 Java Web 应用的漏洞。 创新点包括①将路径级语义约束抽象为可重用规则；②使用任务特定 LLM 模型生成 CodeQL 查询与约束；③将约束映射为可复用的 fuzzing 配置，实现跨请求状态与失败分支的检测。 采用了 CodeQL 静态分析、LLM（如 qwen‑7b(FL)、CodeLlama‑13B(FL)）进行查询与约束推理、gpt‑5.6‑terra 进行映射、WFuzz/ZAP 进行请求执行与验证。 使用了 1802 条路径约束数据集（302 漏洞路径 + 1500 非漏洞路径）、主基准 5 个 Java Web 项目及扩展基准 10 项、1838 条 CodeQL 查询与对应训练样本。 与现有 Web fuzzers（WFuzz、ZAP）、专用工具（Transfer、Vesta、Magneto、WDFuzz 等）及通用编码代理（Claude Code、Codex CLI）进行对比；在主基准上平均确认 60.4 个漏洞，覆盖率 61.43%，比所有独立方法多 20+ 个漏洞，且运行时最短（约 12,700 秒）且 token 消耗最低。 局限性包括① LLM 生成的查询与约束可能出现幻觉或错误；② 只验证已知的安全效应模板，可能漏检新攻击方式；③ 仅针对 Java Web 应用，跨语言适用性待验证；④ 需要大量手工标注路径约束，扩展成本较高。

---

## 486. EvoReasoner: Geometry Guided Expert Specialization for Recursive Reasoning

**arXiv ID:** 2612.04990 | [PDF](https://arxiv.org/pdf/2612.04990v1)

**作者:** Haowen Chen `[一作]` (Nanjing University), Guozhang Chen `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Transformer` `Mixture of Experts` `Graph`

提出一种基于 CLS 表示几何划分的专家级联模型 EvoReasoner，利用 PCA 与 KMeans 对中间 CLS 进行诊断，将训练集分成成功集与失败集，随后递归地为失败集构建子专家并在推理时根据 CLS 位置动态路由，显著提升了结构化推理任务的整体匹配准确率。 创新点在于：① 将 CLS 表示的低维几何特征作为统一的诊断与路由接口；② 采用二分 KMeans 划分并通过成功集对 PC1 方向进行一侧对齐约束，使子专家在学习时聚焦失败样本且保持与父专家的表示一致性；③ 通过冻结专家的几何信息实现高效的实例级别路由，减少不必要的递归计算。 使用的核心技术包括：Universal Transformer / Tiny Recursive Model（TRM）结构；自适应计算（ACT）与停止头；CLS 表示的 PCA 与二分 KMeans 诊断；PC1 一侧对齐损失；冻结专家路由与条件保留策略；实验评估中还对比了线性探针、ACT 置信度、输出边际与熵等路由信号。 实验数据集：Sudoku Extreme（约30万测试实例）、N‑Queens（25k）、Nonogram（1k）、Maze Hard（1k）以及 Graph Coloring（2k），覆盖了网格填充、位置约束、线索重建、路径搜索和图着色等多种结构化推理任务。 与 TRM‑16/32/64 等固定预算基线对比；在三专家级联中取得的精确匹配率：Sudoku 95.78%（比 TRM‑64 提升 9.45pp），N‑Queens 48.28%，Nonogram 75.10%，Maze Hard 83.00%，Graph Coloring 87.90%；推理步骤平均下降 55% 以上，速度提升至 1.9×（Sudoku）/1.4×（N‑Queens）/1.6×（Nonogram）等；在路由对比实验中，PCA 路由与 ACT 置信度、输出边际、熵和线性探针相比均表现出更高的准确率。 局限性：① 仅在结构化推理任务上验证，缺乏对更广泛领域的通用性测试；② 需要在训练期间进行多次诊断与 PCA 拟合，训练成本相对较高；③ 采用二分聚类可能不适用于多模态或高维表示；④ 专家数目有限（最多3级），在极端难题上仍可能无法完全覆盖；⑤ 依赖冻结几何信息，若数据分布发生显著变化，路由效果可能下降。

---

## 487. ABRAgent: An Autonomous Battery Research Agent for Evidence-Grounded Design and Physics-Guided Evaluation

**arXiv ID:** 2612.05305 | [PDF](https://arxiv.org/pdf/2612.05305v1)

**作者:** Yingying Wu `[一作]` (Jilin University), Xuan Song `[通讯]` (Jilin University)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Transformer` `Agentic AI` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Tabular` `Physics Related`

开发了 ABRAgent 研究工作流，整合文献提取、主张验证、物理驱动近似模型与实验规划，实现从论文到实验方案的可追溯链路。 创新点在于：①将文献语义检索与独立主张评估结合，防止跨化学推断；②对近似模型（SPM‑PINN）设定严格的适用边界，配合有限体积参考验证误差；③通过版本化日志、SHA‑256 版次保证每一步可追溯，提升设计决策的透明度。 使用了：LangGraph ReAct 交互式工具调用、双模检索（dense + BM25）与 Reciprocal Rank Fusion、OpenAI‑compatible LLM 进行结构化写作与评审、PINN（Physics‑Informed Neural Network）近似单粒子模型、NumPy 基础有限体积求解器、Materials Project 数据查询、以及自定义的文献解析与表格识别 pipeline。 数据集主要包括：数百篇电池期刊论文及其补充材料、Materials Project 结构与属性数据库、以及 ABRAgent 归档的五个实验设计案例（含锂金属、高能量密度、Li‑富锰氧化物等）。 与有限体积基准对比，PINN 在 1 C、2.8 V 截止下，电压 RMS 误差 32.9–88.7 mV，转化电池能量误差 1.85–6.11%；在设计任务评估中，ABRAgent 能准确追溯实验上下文、自动识别与修正无依据的能量预测，且通过独立评审消除跨化学假设。整体性能显示工作流在保证可追溯性与错误发现方面优于传统一次性自动化方案。 局限性包括：①文献提取与语义标注的准确性受限于 OCR 与标注规则；②模型适用范围仅覆盖注册的 GrSi/NMC811 参数化，其他体系需手动规划；③缺乏大规模实验验证，现有评估多基于已归档案例；④对非标准测试条件（如高温、特殊电解质）的支持仍待完善。

---

## 488. CAMEO: Context-Aware Multimodal End-to-End Optimal Control

**arXiv ID:** 2612.05069 | [PDF](https://arxiv.org/pdf/2612.05069v1)

**作者:** Tianyu Zhou `[一作]` (Purdue University), Shaoshuai Mou `[通讯]` (Purdue University)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Transformer` `Multimodality` `Video` `Point Cloud`

提出 CAMEO 框架，将多模态目标函数与模型基优化结合，实现端到端学习和实时规划。 创新点包括采样优化避免多模态网络梯度计算，梯度生成器不需要 Hessian 或控制 Hessian 可逆性，并支持零样本适应新约束。 采用采样优化（Sampling‑Based Optimization）、梯度生成器、模型预测控制与差分动态规划、Transformer 多模态编码、冻结视觉‑语言骨干等技术。 使用 LIBERO 机器人操作基准与 Waymo Open Dataset（WOD‑E2E）自动驾驶数据集。 与 π0.5、OpenVLA‑OFT、PDP 等基线对比，CAMEO 在成功率（约 96%）、约束合规性、推理频率（27.6 Hz/221 Hz）和显存占用等指标上均优或相当。 局限性：对极端约束或高度复杂动态环境仍需手工添加分析项，且多模态网络参数量大，易受样本质量影响。

---

## 489. CLOSURE-VLA: Narrow Visual States for Efficient Robot Policies

**arXiv ID:** 2612.05230 | [PDF](https://arxiv.org/pdf/2612.05230v1)

**作者:** Youwen Xu `[一作]` (East China University of Science and Technology), Yixian Li `[通讯]` (HHS Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

CLOSURE‑VLA通过将视觉位置分成宽视图64个和窄视图448个，并冻结主干网络，同时使用低维残差状态提升推理速度，提出了一种高效的视觉‑语言‑动作（VLA）机器人策略。 创新点在于在冻结的VLA模型中保持所有视觉位置可访问，只对448个位置采用低维残差状态并通过自适应选择保持宽视图64个位置，从而在不显著牺牲成功率的前提下实现显著加速。 采用注意力蒸馏、读出蒸馏和动作片段蒸馏，结合PCA视觉选择与宽窄宽度拆分，实现高效推理。 在LIBERO仿真平台的四个任务套件（OpenVLA‑OFT、π_0、π_0.5、Long）上进行训练与评估。 与密集OF T、匹配前缀密集以及多种剪枝基线（Hard K64/K88、PCA、VLA‑Pruner等）对比，CLOSURE‑VLA在OpenVLA‑OFT中达到96.35%成功率（仅比密集低0.6%），并实现1.34×全策略加速；在π_0上比Hard K64高34点，整体成功率与密集仅相差3.2点。 局限性包括对全策略成功率仍略低于原始密集模型，效果对训练数据集的依赖较强，且原始旋转索引和位置读出更新的具体贡献尚不完全明晰。

---

## 490. Test-Time Backdoor Detection for GUI Agents by Visual Evidence Persistence

**arXiv ID:** 2612.05190 | [PDF](https://arxiv.org/pdf/2612.05190v1)

**作者:** Zhifang Zhang `[一作]` (University of Queensland), Miao Xu `[通讯]` (University of Queensland)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Anomaly Detection` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Video` `Benchmark`

本文提出一种在图形用户界面（GUI）代理执行前即时检测视觉后门攻击的方法——视觉证据持续性（VEP）与 AfterGlow 检测器。 创新点：①定义 VEP 量化在视觉抑制下动作对屏幕信息的依赖；②设计无需再训练、无攻击样本的 AfterGlow 检测器，利用 VEP 的异常高值和少量未标记干净样本进行阈值校准；③通过多尺度视觉抑制实现一次性前向推理，显著降低检测延迟。 技术：视觉注意力抑制（通过在注意力 logits 上加 logγ），计算对数似然差，VEP 归一化与上界处理，基于 VEP 的标准化分数阈值判定；使用多重抑制因子（γ∈{0.1,0.01,0.001}）并在单一次推理中批量处理。 数据集：AndroidControl、AITZ、ScreenSpot 三个多平台 GUI 评测基准，包含多种视觉触发后门攻击（AdapAction、AgentRAE、BadNets、VisualTrap、Blended、ISSBA、WaNet）。 与 STRIP、TeCo、SCALE-UP、IBD-PSC、SentiNet、CD、CleanSight、PurMM 等一致性/触发器搜索/注意力检测器对比，AfterGlow 在所有设置下实现 AUROC≥0.99，TPR>80%（最高99%）且 FPR<5%；相比其他方法（如 IBD-PSC 的 AUROC 0.92~0.99、CleanSight 0.45~1.0）性能更为稳健。检测延迟仅比纯注意力检测器高约 1.2–1.5 倍，远低于一致性检测器的 10 倍以上。 局限性：需要一定数量的未标记干净样本做校准；当触发器透明度过低或攻击者采用 VEP 正则化等自适应策略时检测效果会下降；只适用于基于 MLLM 的 GUI 代理，且检测仅关注动作指令，无法防御更复杂的后门（如隐蔽多步攻击）。

---

## 491. A Five-Era Taxonomy and Benchmark Framework for Lane Detection: From Classical Heuristics to Vision Foundation Models in Autonomous Driving

**arXiv ID:** 2612.04395 | [PDF](https://arxiv.org/pdf/2612.04395v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 492. Beyond Refusal: Auditing Internal Representations After Safety Fine-Tuning in Romanized Hindi

**arXiv ID:** 2612.05012 | [PDF](https://arxiv.org/pdf/2612.05012v1)

**作者:** Trizal Garg `[一作]` (Birla Institute of Technology and Science), Aditya Sharan `[通讯]` (Birla Institute of Technology and Science)

**关键词:** `Computation and Language` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

构建了干净、污染和整改三版 Qwen3-8B 检查点，在英语和罗马化印地语下对内部激活进行探测和激活占位器评估，检验安全微调是否仅表面隐藏危险行为。 首次在内部激活评估中加入“特异性”对照，揭示传统探针与激活占位器在判断浅层安全性时易受请求内容或微调标记干扰。 使用线性探针、激活占位器（Activation Oracle）、低秩适配器微调、Logistic 回归、AUC 分析以及多语言本地/面板评判器。 生成了 10,000 对匹配的有害与无害请求（英语与罗马化印地语），并使用 HarmBench 200 行为测试以及 Sarvam-105B 自动评判器。 通过比较三版模型在拒绝率、AUC 分离度和占位器得分，发现探针控制失效、占位器在英语下显示整改模型低于基线，但在印地语失效；整体表明安全微调并未完全消除内部愿望。 仅针对 Qwen3-8B 与特定微调策略，印地语实验受语言能力限制，评判器误差不确定，缺乏因果证据，数据为合成且未覆盖真实攻击。

---

## 493. Efficient Bandit Convex Optimization on the Euclidean Ball via Shared Orthogonal Basis Maintenance

**arXiv ID:** 2612.04942 | [PDF](https://arxiv.org/pdf/2612.04942v1)

**作者:** Linzhe He `[一作]` (Nanjing University), Lijun Zhang `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Optimization`

在一点带噪声的凸优化问题中，作者设计了一种在欧氏球域上实现高效的在线牛顿方法。 核心创新在于通过维护一个共享的正交基，将累积 Hessian 的对角近似与全矩阵保持常数因子相当，从而消除了传统 Newton 方法中矩阵分解和投影的高成本。 技术上使用了高斯采样、轮换 Jacobi 旋转实现对角化、对角预条件球步、以及单一标量曲率测试来控制 epoch 重启。 该工作为理论研究，未使用任何具体数据集。 实验与理论对比表明，算法在高概率下实现了 <O(min{T, d L₀ √(L(d+L)T)}) 的 regret 率，同时每轮仅需 <O(d²) 运算和 <O(d²) 存储，显著优于先前需要 <O(d^{3/2} √T L^5) regret 与更高计算复杂度的 Newton 方案。 局限性包括仅适用于已知欧氏球约束、需要先验时间 horizon T、以及对条件化中心子高斯噪声的假设。

---

## 494. CHALICE: Hardware-Legal Code and Scale Optimization for FP4 Quantization

**arXiv ID:** 2612.04850 | [PDF](https://arxiv.org/pdf/2612.04850v1)

**作者:** Hongyaoxing Gu `[一作]` (Qwen Business Unit of Alibaba), Mingcheng Wan `[通讯]` (Qwen Business Unit of Alibaba)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文提出了 CHALICE，一套针对原生 FP4 量化格式的离线后训练量化（PTQ）框架，能够在满足部署规范（如 E8M0、E4M3 量化尺度和 FP32 乘子）下，联合搜索权重量化代码、尺度以及全局乘子，从而在保持模型可部署性的前提下最大化层输出精度。 创新点主要包括：①闭式全局乘子分析，给每个候选配置提供精确的最优 FP32 乘子；②精确增量验证器，利用增量 Hessian 计算实现仅 O(|S|²) 的评估成本；③稀疏耦合的原生格式搜索，在保证全局协同的同时避免枚举庞大的可行集合，并给出可证明的边界误差；四个模块协同完成一次“全局一次性”搜索，显著降低了传统分块/逐块搜索带来的误差累积。 核心技术包括：基于层输出重建目标的二次形式分析（H_raw、R_raw、c_ref）；闭式解析求解全局乘子；增量 Hessian 预计算和更新；可编程的稀疏耦合图搜索；条件最优代码更新规则；以及多维块级别的联合尺度/代码/乘子搜索。 使用的数据集：WikiText‑2 进行量化校准与评估；零样本评测指标包括 ARC‑C/E、HellaSwag、PIQA、MMLU、AIME、GPQA 等；实验模型涵盖 Llama‑3.1‑8B/70B、Qwen3.5‑9B、Qwen3.5‑35B‑A3B、Qwen3.8‑125B 等多种规模与结构（密集与 MoE）。 与 GPTQ、SOAR、RTN 等现有基线进行对比：在 10 个量化块中，CHALICE 在 4 个块上取得平均精度最高，在所有指标（PPL、ARC、AIME、MMLU）上与最佳基线的差距 ≤0.36；在密集模型上平均提升 0.5–3%；在 125B MoE 模型中也能保持相对竞争力。虽然单次量化耗时比 GPTQ 高 3.2–5.3×，但内存占用仅多 1.35 GiB，且推理阶段无额外成本。 局限性：①计算成本高，单层量化时 GPU 计时 3–5 倍 GPTQ；②对稀疏 MoE 模型的性能提升有限，受限于专家耦合统计的稀疏性；③耦合窗口大小、搜索预算等超参数仍需经验调优；④依赖预先收集的统计量，缺乏在线自适应机制；⑤在实际硬件上缺少 FP4 专用张量核心，导致实验耗时受限。

---

## 495. MotionRelay: Real-Time Generation and Continuous Execution of Long-Horizon Humanoid Motions

**arXiv ID:** 2612.05191 | [PDF](https://arxiv.org/pdf/2612.05191v1)

**作者:** Yuwei Gui `[一作]` (Key Laboratory of Intelligent Information Processing, Institute of Computing Technology, Chinese Academy of Sciences), Shiguang Shan `[通讯]` (Key Laboratory of Intelligent Information Processing, Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Transformer` `Auto Encoder` `Flow-based Model` `Knowledge Distillation` `Text` `Audio` `Multimodality`

开发了 MotionRelay 框架，实现基于文本或音乐的实时、连续全身运动生成与执行。 提出 Execution-Aligned Relay 以异步生成与跟踪同步，CAG 训练提升跨段连贯性，TGD 将多步采样压缩为四步保持低延迟。 使用流式生成器、VAE+条件流匹配 Transformer、局部混合、四步流匹配教师蒸馏以及 Unitree G1 的跟踪策略。 HumanML3D 进行文本条件，FineDance 进行音乐条件，并将人类动作重目标化为机器人动作。 与 OMG‑DiT、Teacher‑50 等基准对比，MotionRelay 在 FID、匹配评分、根速度连续性、跟踪精度等指标上均表现更优，延迟仅 0.117 s（文本）/0.191 s（音乐），支持一分钟以上无停顿执行。 实验仅在 Unitree G1 上验证，其他机器人平台可能需适配；对实时推理的硬件需求仍较高。

---

## 496. ViTAE: Towards Bridging the Visual-Tactile Gap Through Cross-Prompted Context Prediction

**arXiv ID:** 2612.04844 | [PDF](https://arxiv.org/pdf/2612.04844v1)

**作者:** Chen Guo `[一作]` (Fuzhou University), Zheng-Jun Zha `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Robotic Intelligence` `Transformer` `Auto Encoder` `Vision Language Model` `Multimodality`

提出了ViTAE框架，通过结合多模态遮挡自编码器和跨提示上下文预测，学习视觉-触觉表征。 创新点在于跨提示上下文预测任务，将目标模态的局部提示作为条件，显著缓解视觉-触觉的空间不一致和多模态语义对齐难题。 采用ViT编码器、共享解码器、跨注意力预测器，并结合遮挡数据建模（MAE）和条件预测（提示），实现自监督预训练。 使用多种视觉触觉传感器数据集（VisGel、TAG、OFR、OF2、Calandra 等）共约1.04M视觉-触觉对进行预训练，后续在TAG、OFR、Calandra上评估。 与基线（ID、MDM、CAV-MAE、VTCMC、MViTac、SARL、ViTaPEs等）对比，ViTAE在材料识别、粗糙度判别、跨模态检索和机器人抓取上均取得或接近最优性能，尤其在多模态融合任务中领先。 局限在于现有视觉-触觉数据缺乏精确的空间对齐，导致模型学习到的是物体级别关联而非局部接触几何，限制了细粒度表征和泛化能力。

---

## 497. Similarity Is Not Recurrence: Self-Normalized Occupancy Routing for Continual Offline Navigation

**arXiv ID:** 2612.05201 | [PDF](https://arxiv.org/pdf/2612.05201v1)

**作者:** Chaofan Pan `[一作]` (Southwestern University of Finance and Economics), Xin Yang `[通讯]` (Southwestern University of Finance and Economics)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Sequential` `Benchmark`

提出了自归一化占据路由（OccRoute），在持续离线强化学习中通过演示占据分布判断是否重用或分配新的策略副本。 创新点是将空间占据直方图作为无参数的边界描述符，并用任务内部子采样方差归一化距离，既能区分任务，又不需要任何可学习参数或轨迹存储。 使用了占据直方图、余弦距离、子采样估计、受保护复制机制和层级行为克隆网络。 在Continual NavBench的SimpleTown和AmazeVille三条标准全批导航流（以及25任务平衡流）上进行实验。 与行为相似度、TSN‑Affinity、PNN等方法对比，OccRoute在三条标准流中准确恢复全部九个oracle分区，成功率与或更高，所需复制数更少、存储开销更小。 局限性包括需要共享坐标框架、已知任务边界、足够演示覆盖；对顺序、支持变换和坐标变换敏感；掩码仍随任务线性增长，需要进一步压缩。

---

## 498. The Clock Is the Label: Learning Procedural Representations from Instructional Video

**arXiv ID:** 2612.04679 | [PDF](https://arxiv.org/pdf/2612.04679v1)

**作者:** Luigi Seminara `[一作]` (Northeastern University), Lorenzo Torresani `[通讯]` (Northeastern University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Transformer` `Contrastive Learning` `Video`

利用视频相对时间（时钟信号）作为自监督目标，后训练预训练视觉编码器（如 DINOv3、V-JEPA、InternViT），不依赖步骤标签或脚本，实现对指令式程序的表示学习。 创新点：①提出将规范化时间位置视为跨视频进度指示器，无需手工标注步骤；②设计三种损失（时间分箱分类、位置回归、时间距离排名）在同一采样框架下对编码器进行后训练；③证明该无语义监督方法可逼近基于键步标签的监督效果。 技术细节：基于采样窗口的时间分箱；窗口特征编码与注意力池化；使用交叉熵、MSE、Rank‑N‑Contrast 三种自监督损失；在冻结的前置模型上仅更新最后几层与池化头；无任务语义输入。 数据集：在 46,408 条 HowToCaption 视频（1,996 个任务）上训练；在 EgoPER、CrossTask、COIN、WorldPrediction、IKEA‑ASM 等公开评测集上进行零样本检索、在线分割、计划选择与阶段识别。 与基线对比：在 EgoPER 上将步骤检索 mAP 从 43.7 提升至 61.4–64.1，跨数据集提升 10–20%；下游任务（在线分割、误差检测、计划选择）均显著优于冻结特征；与 TaskGraph 键步监督相比，Rank 方案仅差 0.3–0.6 分，接近语义监督效果。 局限性：时钟信号噪声大，需大量视频样本才能平滑；对细粒度步骤识别的语义信息不足，未能完整捕捉任务语义；对任务特定的进度尺度敏感（K 的选取会影响性能）。

---

## 499. Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech

**arXiv ID:** 2612.05410 | [PDF](https://arxiv.org/pdf/2612.05410v1)

**作者:** Bagzhan Karl `[一作]` `[通讯]` (Manifestro), Bagzhan Karl (Manifestro)

**关键词:** `Computation and Language` `Generation` `Transformer` `Audio` `Text` `Sequential`

构建了一种两阶段的英语 TTS 模型：先在约 400+ 小时的无文本会话音频上无监督预训练语音语言模型，再在约 40+ 小时带转录的朗读语音上微调，使模型能够根据文本和声音提示合成自然的对话式语音。 创新点：① 采用“无文本预训练 + 前缀语言模型微调”方案，零初始化新输入保证微调从预训练状态直接开始；② 通过对话式音频预训练学习自然停顿、填充词和语速等交互特征；③ 引入音素编码器与文本规范化来解决难读词；④ 使用“方式等级”与引导技术控制语音活泼程度。 技术：Mimi 低码率音频编码、循环时间 Transformer、深度 Transformer 预测多码本、音素双层 Transformer 编码、零初始化嵌入、语言模型前缀拼接、采样温度/Top‑k、停顿限制、方式等级引导、基于 Whisper 的最佳取样器。 数据集：约 400 小时的公开会话音频（播客、访谈、脱口秀）做无文本预训练；约 40 小时的带转录朗读语音（播客、在线视频）做微调；使用 CMU 发音词典 + g2pE 生成音素，采用 Whisper 对音频进行词频统计。 比较方法：使用 Whisper 大模型评估 WER、Tempo、F0 范围、UTMOS；与 ElevenLabs 和 OpenAI 两个商业 TTS 进行同一文本、相同声音提示的对比；还评估填充词、停顿长度和实时因子。结果显示，预训练起点在自然度（UTMOS）和填充词、停顿匹配方面明显优于从零开始；在最佳取样（best‑of‑5）下的 WER 与商业系统相当，单取样下的 WER 仍高于商业系统。 局限性：① 无法让回答语音自然继承前一句的方式；② 主要基于英语，未支持多语种；③ 训练数据多为 8 kHz 以内的窄带音频，缺乏高频信息；④ 对罕见词/姓名的识别仍不理想；⑤ 采样偶尔循环、超帧限制；⑥ 只在单声道语音下测试，缺乏声纹克隆能力；⑦ 评估仅自动化指标，缺乏人类听觉主观测试。

---

## 500. ToolCraft: Learning State-Changing Manipulation Skills For Robotic Tool Use

**arXiv ID:** 2612.04995 | [PDF](https://arxiv.org/pdf/2612.04995v1)

**作者:** Priyanka Mandikal `[一作]` (University of Texas at Austin), Kristen Grauman `[通讯]` (University of Texas at Austin)

**关键词:** `Robotics` `Robotic Intelligence` `Auto Encoder` `Video` `Image`

提出一种基于空间与运动原语的可重用工具使用技能学习框架，并提供相应的仿真基准； 创新点在于将工具交互分解为“何处作用”与“如何操作”两维，并通过无监督聚类构建低维技能空间，实现快速的自适应探索； 使用去噪自编码器学习技能潜空间、视觉定位网络、离散聚类与粗细搜索策略，并在MuJoCo物理仿真中实现持续状态变化； 数据集包括从机器人演示与人类视频中提取的多对象多工具演示，以及新建的ToolCraftBench仿真数据集（砸碎、切割、剥皮三任务）； 与传统行为克隆、ACT-CVAE、SPARTA及Oracle进行对比，在所有任务中均优于基线，逼近Oracle性能，且在新物体、工具形状转移和人类视频演示下仅需十几次物理试验即可实现高成功率； 局限性包括仿真未覆盖完整的连续体力学、缺乏双臂协同、对人类视频中的姿态估计与力反馈误差敏感，且技能库受限于演示的多样性。

---

## 501. Thrackle-based Optimization of Simplicial Refinement with the Reduced Coxeter-Freudenthal-Kuhn Decomposition

**arXiv ID:** 2612.04742 | [PDF](https://arxiv.org/pdf/2612.04742v1)

**作者:** John I. Parks `[一作]` (Pennsylvania State University), David M. Williams `[通讯]` (Pennsylvania State University)

**关键词:** `Computational Geometry` `Optimization` `Mesh` `Graph`

提出了一种基于Coxeter–Freudenthal–Kuhn (CFK) 分解的自适应网格细化策略，利用边中点收缩构造“减小CFK”分解，并通过组合判据保证几何嵌入；结合2-SAT约束求解，在线性时间内寻找满足指定标记边的可行细化方案；在二维至六维的实验中，用此方法对球面、超平面和旋转超立方体的边界进行迭代细化。 创新点包括：① 将CFK分解映射为thrackle图，得到纯组合的仿射独立性判定；② 设计“减小CFK”模板，通过收缩中点控制单元数；③ 用组合可行性判据给出几何可嵌入的必要且充分条件；④ 将标记边的可行收缩问题转化为2-SAT，显著降低求解复杂度；⑤ 在多维环境下对比传统的Grande红绿细化，展示了更优的网格质量与单元压缩。 使用的技术包括：CFK分解与thrackle编码、组合图论判据、2-SAT约束求解、RMS肥度（fatness）评价、基于Kuhn三角剖分的初始网格、标记边检测与多维实验（d=2…6）以及与Grande红绿方法的性能对比。 实验数据集为：三维球面、超平面、旋转超立方体（在ℝ^2–ℝ^6 维空间内），采用单位立方体的Kuhn三角剖分作为起始网格，并在每轮细化中标记符号变化的边以生成需要保留的中点。 与Grande红绿细化方法相比，减小CFK在所有实验中都产生更少的单元（减少量从29%到89%，中位数48%）并获得更高的平均RMS肥度（1.22–3.67倍，平均2.45倍）；最小肥度和局部网格尺寸也在大多数情况下得到改善；实验时间在高维下显著增加，但仍可在几分钟内完成。 局限性包括：① 需要枚举所有顶点顺序，导致时间复杂度 O(d·d!·2^d)，在维度过高时不可行；② 某些标记边集合在固定顺序下不可行，仅通过自由顺序才可解决；③ 只针对局部细化的组合优化，可能无法全局最优；④ 计算成本随维度急剧上升，六维已需数千秒；⑤ 需要先验证标记边的可行性，否则无法得到细化方案。

---

## 502. AudioAgentBench: Evaluating Multi-Turn Voice Agents on Real-World Tasks

**arXiv ID:** 2612.04598 | [PDF](https://arxiv.org/pdf/2612.04598v1)

**作者:** Gardenia Liu `[一作]` (Intelligence Company), Grace Li `[通讯]` (Intelligence Company)

**关键词:** `Artificial Intelligence` `Large Language Model` `Agentic AI` `Audio` `Benchmark`

开发了 AudioAgentBench，一个固定音频轨迹的多轮语音代理工具评测基准。 提出了基于类别门控、跨轮工具调用对齐与条件惩罚吸收的诊断评分协议，能精准定位会话中何时出现何种错误。 结合实时语音输入/输出、工具调用、知识库访问，并用 LLM 判别器进行交叉验证与评分。 使用六个客户场景（会议助理、牙科预约、个人助理、活动规划、杂货订购、产品比较）的221条录音，提供匹配的 TTS 与真人录音版本。 在七个实时语音代理系统上完成420个连续会话的评测，工具使用准确率仅 61.4%，不同任务的排名互相交替，错误在状态相关任务中可级联最高达 3.15 倍，揭示了强模型与弱模型在诊断维度上的明显差距。 仅覆盖英文、有限口音与噪声环境，固定轨迹无法模拟真实用户自适应与对话动态，且无法对闭源 API 的内部组件错误进行细粒度定位。

---

## 503. UADT: Uplift-Aware Decision Transformer for Budget-Constrained Sequential Marketing Incentive Allocation

**arXiv ID:** 2612.05359 | [PDF](https://arxiv.org/pdf/2612.05359v1)

**作者:** Zixing Shi `[一作]` (DiDi Chuxing), Junjun Zhang `[通讯]` (DiDi Chuxing)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Reinforcement Learning` `Tabular` `Sequential` `Finance Related`

提出了一种Uplift-Aware Decision Transformer（UADT）框架，用于在预算约束下进行多轮营销激励分配。 创新点在于构造了“uplift-to-go”长期增量收益信号，并将其作为条件输入，解决了传统返回信号与用户固有价值混淆的问题，同时结合双重稳健提升损失、成本感知学习和长期价值引导，提升了多轮决策的有效性。 技术包括序列因果提升模型（Sequential Causal Uplift）用于估计潜在收益与行动倾向，基于Transformer的决策网络（Decision Transformer），双重稳健（Doubly Robust）提升优化，成本感知正则化以及预训练的UTG鉴别器进行长期价值引导。 使用了四个数据集：公开数据集CRITEO‑UPLIFT v2与Hillstrom，合成数据集以及真实金融支付平台的工业数据集。 与传统提升模型、决策聚焦因果方法以及预算约束的序列决策基线（SACO、CMDP等）进行对比，UADT在所有预算比例下均实现了最高的相对收益和投资回报率，且保持了较高的预算利用率。 局限性包括对序列长度和UTG阈值等超参数的敏感性、需要高质量的观测日志且仍受历史策略选择偏差影响，以及在极端预算稀缺或极高预算场景下可能需要进一步的鲁棒性评估。

---

## 504. Revisiting Mechanical Hypotheses with Deformable RGB-D Maps

**arXiv ID:** 2612.05364 | [PDF](https://arxiv.org/pdf/2612.05364v1)

**作者:** Íñigo Cirauqui-Viloria `[一作]` `[通讯]` (University of Zaragoza), Íñigo Cirauqui-Viloria (University of Zaragoza)

**关键词:** `Robotics` `Depth Estimation` `Compression` `Optical Flow` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Benchmark`

构建了一种可压缩的RGB‑D可变形地图，用于在不重新读取历史位移数据的情况下，对后续机械模型进行比较和预测检查。 创新点在于利用高斯充分统计量和保留残差范数的压缩表示，既能精确重现完整档案的似然比较，又能在新观测上进行有界的假设检验，显著降低数据读取成本。 采用了光流匹配、三维插值、白化变换、线性高斯统计、MOPED压缩、分段贝叶斯决策、以及基于残差投影的预测检验等技术。 使用了288个仿真RGB‑D试验（包含已标注的参考表面、已表征的载荷）和若干实测数据集（弹性材料拉伸曲线、力历史记录、数字图像相关）进行验证。 与完整档案比对时，压缩后统计量实现了相同的决策结果（误差<10⁻¹¹），仅需1.5 ms计算；在预测检查中，使用16个投影方向将不合格声明从95/96降至17/96，且在兼容样本中增加了17%的保留决策。 局限在于依赖固定的表面投影与白化模型，无法直接处理表面变形或新相机参数；同时主动视角/载荷选择未显著提升决策或预测性能，需进一步研究。

---

## 505. Learning Reusable Actions from Demonstrations via Sparse Coding

**arXiv ID:** 2612.05023 | [PDF](https://arxiv.org/pdf/2612.05023v1)

**作者:** Yeonwoo Seo `[一作]` (KAIST AI), Jong Chul Ye `[通讯]` (KAIST AI)

**关键词:** `Robotics` `Robotic Intelligence` `Flow-based Model` `Supervised Fine-Tuning` `Video` `Image`

本文提出了一种通过稀疏编码从演示数据中学习可复用动作组件，并在机器人策略中通过LoRA适配器组合这些组件，以实现对未见任务的通用化与增量学习。 创新点在于将稀疏编码与低秩适配器结合，在参数空间而非动作空间中学习可复用的动作片段；通过K‑SVD式的交替学习、路由器预测和指令相似度引导，实现了无需动作级注解的动作分解与组合。 核心技术包括：行为克隆与流模型策略、LoRA低秩适配器、稀疏编码（OMP、K‑SVD）、路由器网络（MLP）、路由与指令相似度引导的多任务约束。 使用LIBERO（Goal、Object、Spatial）模拟数据集和真实YAM机器人上的834条遥控演示数据。 与π_0.5、π_0.5‑LoRA、AtomicVLA等基线比较，在LIBERO‑OOD上成功率从54.2%提升至66.7%，在LIBERO‑10上未适应从18.4%提升至24.2%；在真实机器人上从60.5%提升至75.5%，显著优于基线。 限制包括：需在共享视觉编码器上训练；当共享参数冻结时性能急剧下降；稀疏编码参数（如s、N）的选择对性能敏感；在更复杂或完全不同任务分布时效果未验证。

---

## 506. Shaping collective intelligence through information sharing between self-learning and social learning

**arXiv ID:** 2612.04916 | [PDF](https://arxiv.org/pdf/2612.04916v1)

**作者:** Xinyu Zhang `[一作]` (Xidian University), Feng Fu `[通讯]` (Dartmouth College)

**关键词:** `Computer Science and Game Theory` `Reinforcement Learning` `Graph`

在二维正方形格子网络上，通过对三种强化学习型社交策略（价值塑造VS、决策偏置DB、社交特征学习SFL）在完整与选择性信息共享两种模式下进行模拟，研究它们的集体决策效率与对环境变动的适应能力。 揭示空间结构与局部信息传播能有效中和一致性指数θ对行为的影响，说明VS在完整共享下易陷入锁定，而DB通过工作副本保持灵活性，SFL受特征竞争限制但能快速响应；同时证明选择性共享能缓解VS锁定。 使用基于强化学习的非平稳两臂老虎机实验，结合软max行动选择、Rescorla‑Wagner 更新、线性特征学习及观测采样机制，并在Moore邻域（8邻居）上实施社会信息传播。 全部采用人工生成的二项奖励环境（高奖励概率0.7、低奖励概率0.3），在L×L（L=100）正方形格子上运行T=500回合模拟，随机抽取ρ比例的决策者，并通过10次独立实验收集数据。 通过比较预期峰值、后期谷值、响应滞后与周期性环境倒转下的跟踪振幅，发现VS在完整共享下快速达成一致但后期适应差；DB在两种共享模式下保持较高适应性；SFL在完整共享下响应最快但振幅受特征竞争抑制；选择性共享显著缓解VS锁定并提升整体性能。 局限包括仅使用正方形格子网络、二项奖励与固定决策者比例，未考虑网络异质性、小世界结构、连续行动空间以及个体对社交信息的主动忽视，且仅关注短期模拟，未检验在更复杂或真实环境中的推广性。

---

## 507. GRIPWorld: Interaction-Aware Robot World Modeling with Single-Pass Geometric Guidance

**arXiv ID:** 2612.04926 | [PDF](https://arxiv.org/pdf/2612.04926v1)

**作者:** Bin Han `[一作]` (Harbin Institute of Technology), Jun Yu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Depth Estimation` `Generation` `Transformer` `Diffusion model` `World Model` `Image` `Video` `Multimodality`

提出了 GRIPWorld，一种结合单次几何引导与交互区域监督的机器人世界模型，能够在仅一次前向推理的深度分支下为 RGB 生成提供空间约束，并通过交互 ROI 监督强化局部操作信息。 创新点在于：① 单次深度分支产生的中间特征即可作为 RGB 去噪的条件，无需完整采样未来深度；② 交互区域监督直接作用于这些几何条件，保证局部操作相关信息得以保留；③ 通过流匹配、AdaLN、Cross‑Attention 等技术实现高效联合训练。 采用 Diffusion Transformer（DiT）作为 RGB 与深度生成骨干，配合 LoRA 微调、流匹配训练、DPT 头和 ROI 头，使用 AdaLN 与跨注意力实现几何特征融合，整体框架基于 Wan2.x 系列。 使用 RoboTwin 2.0 视觉‑深度演示集（27.5 k 轨迹，3 视角）进行离线训练；在 AgileX Cobot Magic 平台收集的真实演示集（250 条）用于模型微调和实际机器人实验。 与 IRASim、Ctrl‑World、BWM、Cosmos‑Predict2.5 等基线对比，GRIPWorld 在 PSNR、SSIM、LPIPS、AbsRel、δ₁ 等全局视觉/深度指标上均优于基线；在交互 ROI 指标上提升显著；推理吞吐量仅略低于最快基线 BWM，仍高于其他三种方法。现实机器人实验表明，GRIPWorld 的模拟预测能更准确估计物理策略成功率，并通过合成数据提升策略学习效果。 局限性包括：① 对极端动态或大视角变化场景的细节重建仍有误差；② 虽然吞吐量高，但模型规模仍较大，部署在低算力设备时需进一步压缩；③ 交互 ROI 监督依赖于人工或辅助生成的伪标签，可能在新任务或新物体上不易泛化。

---

## 508. Energy-Efficient Trajectory Optimization for Movable Antenna Systems With Residual Vibrations

**arXiv ID:** 2612.05278 | [PDF](https://arxiv.org/pdf/2612.05278v1)

**作者:** Mingyu Hu `[一作]` (Southeast University), Wei Kang `[通讯]` (Southeast University)

**关键词:** `Information Theory` `Optimization` `Ordinary Differential Equation` `Tabular` `Physics Related`

研究了可移动天线（MA）在残余振动影响下的能效，构建了振动衰减上界和稳态时间模型，并提出了联合运动轨迹与发射功率的能效最大化方法。 创新点包括：①开发单臂MA的振动衰减上界并将其融入能效优化；②提出交替优化算法，利用Lambert W求解发射功率，Dinkelbach + SCA求解运动变量；③给出零稳态时间的充分条件，显著简化模型；④系统性比较MMT、MCT与EE‑OPT三种策略，揭示轨迹优化对振动和能效的显著影响。 使用了动力学建模、质量–弹簧–阻尼振动模型、能效（bit/J）优化、交替优化（AO）、Lambert W函数、Dinkelbach分数规划、SCA、CVX求解器以及仿真分析。 采用仿真生成的信道参数：路径损耗、Rician/K‐factor、多径相位和角度，距离为30 mm、时隙1.3 s等。没有使用公开真实数据集，全部基于随机生成的物理参数。 通过仿真比较EE‑OPT与MMT（最小运动时间）和MCT（最小通信准备时间）两基线。EE‑OPT获得最高能效；MCT平均比EE‑OPT低7%，MMT低33%；在不考虑稳态时，未优化时发射功率相对提升71%，优化后仅0.35%。实验表明轨迹优化可显著缓解残余振动对能效和功率分配的影响。 局限性：仅考虑单用户、单天线单轨模型，忽略多用户或多天线协同效应；振动模型为单模且稳态上界保守；算法收敛到局部最优；缺乏实验验证，仅在仿真环境下评估。

---

## 509. TRACE: Continual Learning for Pretrained ECG Foundation Models

**arXiv ID:** 2612.05106 | [PDF](https://arxiv.org/pdf/2612.05106v1)

**作者:** Wenhao Zhao `[一作]` (Huazhong Agricultural University), Liyuan Wang `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Classification` `Transformer` `Time Series` `Electrocardiogram`

研究了无重放、多标签持续学习（CL）在预训练 ECG 基础模型上的应用，提出了 TRACE 方法，通过任务不变的表示扩展和无重放阈值调优实现对新诊断标签的持续适应。 创新点包括：① 任务不变的表示扩展（FMSE），将冻结的基础模型视角与临床形态先验和多尺度波形先验融合，保持共享特征空间；② 两种无重放阈值调优策略——Rank‑preserving Target‑Balanced Regression（Rank‑TBR）和 Label‑wise Operating‑Point Refinement（LOR），实现平衡预后和精确多标签决策。 采用了冻结多尺度扩展（FMSE）技术、临床形态先验（CMP）、多尺度波形先验（LMM）、Rank‑TBR 与 LOR 的无重放决策框架，以及多种现有 CL 基线进行对比。 使用了 PTB‑XL、Georgia、ECG‑Arrhythmia 三个多标签 ECG 数据集，并在 HuBERT‑ECG 与 ECG‑FM 两种预训练基础模型上进行实验。 与线性探针、Prompt（L2P、DualPrompt、S‑Prompt++）、统计（SimpleCIL、RanPAC、Fly‑CL）和 PEFT（MOS、CL‑LoRA、TUNA、CDS、RSIAT）等基线相比，TRACE 在所有六种组合中均实现最高的宏观 AUC，提升幅度约 6–8% 并获得正向后向转移（BWT‑AUC）。 局限性在于实验仅基于离线公开数据集，未在真实临床持续部署场景下验证；先验知识是手工设计的，未来可探索从多模态临床数据中学习更可扩展的先验。

---

## 510. HGAT: Addressing Node Integration Skewness in Graph Neural Networks Using Hop-Wise Attention

**arXiv ID:** 2612.05389 | [PDF](https://arxiv.org/pdf/2612.05389v1)

**作者:** Abdullah Al Thaki `[一作]` (University of Dhaka), Md. Mosaddek Khan `[通讯]` (University of Dhaka)

**关键词:** `Machine Learning` `Representation Learning` `Graph Neural Network` `Graph` `Benchmark`

提出了Hop-wise Graph Attention Network（HGAT）来解决传统GNN中出现的K-skewed-traversal问题，提升深层GNN的节点表示质量。 创新点在于：①首次定义并量化K-skewed-traversal问题；②设计两阶段HGAT架构，先通过统一聚合实现每跳距离贡献均衡，再通过可学习的跳距注意力动态权衡不同跳距的重要性；③理论证明HGAT能消除不均衡的集成计数。 使用的技术包括：通用GGNN框架（Generalized GNN Framework）对传统GNN进行分析；基于BFS/DFS预计算k-hop邻域的聚合（Mean或Sum）；跳距注意力机制（softmax学习权重）；以及常见的GCN、GraphSAGE、GAT等对照模型。 评估数据集包括七个主流节点分类基准：Cora、Citeseer、Pubmed、Wiki-CS、ogbn-arxiv、Amazon-Computers、Amazon-Photos。 与GCN、GraphSAGE-mean/​sum、GAT等基线在不同层数下进行对比。实验显示：在浅层时性能相近，但随着层数增加传统GNN出现明显性能下滑，而HGAT（mean/​sum）保持更平稳的准确率，整体提升约5%–10%（具体数值见论文表格和图）。 局限性包括：仍受限于过平滑与过压缩问题；在极大图上BFS预计算k-hop邻域成本高；实验未覆盖边预测、图分类等任务；缺乏理论上最优k选择的指导。

---

## 511. DistillCast: On-Policy Preference Optimization via Self-Distillation for Precipitation Nowcasting

**arXiv ID:** 2612.05292 | [PDF](https://arxiv.org/pdf/2612.05292v1)

**作者:** Kaiyi Xu `[一作]` (University of Science and Technology of China), Ben Fei `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Artificial Intelligence` `Optimization` `Diffusion model` `Time Series` `Agriculture Related`

本文提出一种基于自蒸馏的在策略偏好优化框架，用以提升概率性降水预报模型在极端降水的定位和强度预测； 创新点在于：①将特权的未来雷达观测引入教师校正，构造开放式的候选空间；②提出逐步可变方差自适应诊断奖励，在降噪过程中从全局相似度转向局部核心结构的评估；③将校正后的候选以偏好对的形式进行学习，实现在策略演化过程中持续对齐的偏好优化； 使用了扩散模型（Diffusion Model）与偏好优化技术（DPO）、自蒸馏（On‑Policy Self‑Distillation）以及LPIPS、余弦相似度等诊断指标； 在 MeteoNet、SEVIR 与 HKO‑7 三大公开降水雷达数据集上进行实验； 与四种基线模型（CasCast、SynWeather、DiffCast、SynCast）及其 SynCast 版偏好优化进行对比，实验显示在极端降水 CSI‑47 指标上提升最高可达 183%，并在多尺度指标与 POD/HSS 等方面均取得显著优势； 主要局限包括：①对教师校正强度的敏感性，需要手动调节；②在训练期间需依赖未来观测数据，无法直接迁移到无特权环境；③对大规模数据集的计算成本较高。

---

## 512. Seeing Objects Is Not Enough: Mitigating Relation Hallucinations in Vision-Language Models

**arXiv ID:** 2612.05017 | [PDF](https://arxiv.org/pdf/2612.05017v1)

**作者:** Pengfei Wu `[一作]` (Hong Kong University of Science and Technology), Song Guo `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Large Language Model` `Multimodality`

提出了一种利用视觉语言模型内部注意力信号的轻量级关系幻觉校正方法，能够在单次前向传播中纠正模型的关系判断。 创新点在于发现并联合使用两类注意力信号——视觉注意力（关系词对图像的关注）和答案回归注意力（答案位置对关系词的关注）——以及用关系跨度作为共同锚点，从而在不需要额外训练或前向传播的情况下显著提升关系判断的可靠性。 技术实现包括：在校准集上挑选对误差有解释力的注意力头、对信号方向进行标准化与对齐、平均选定头的信号构成视觉和文本分支得分，再用一个轻量级逻辑回归融合这两分支与原始决策边缘，最终得到校正后的关系概率。 使用了三大视觉关系基准数据集：Reefknot、MMRel和SpatialEvidenceBench（以及AMBER用于分析）来评估方法。 与标准推理以及三种基线（VCD、RVE、DTC）进行对比，在四个开源LVLM（Qwen3-VL-8B、InternVL3.5-8B、Qwen3.5-9B、Qwen3.8-27B）上平均提升约5.84%、3.68%和3.75个百分点，且两信号融合的性能优于单一信号或仅靠决策边缘。 局限性包括：方法主要针对二元关系判断，可能在多主体或更复杂关系场景下表现不佳；依赖关系跨度标注，若跨度提取错误会影响效果；对不同模型架构的注意力质量差异可能导致泛化受限。

---

## 513. Remembering Faces for Long-Range Human Tracking

**arXiv ID:** 2612.04681 | [PDF](https://arxiv.org/pdf/2612.04681v1)

**作者:** Václav Knapp `[一作]` (University of California, Berkeley), Jitendra Malik `[通讯]` (University of California, Berkeley)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Pose Estimation` `Transformer` `Video`

在 PHALP 基础上提出 PHALP++，通过加入面部身份线索、持久身份记忆和学习的记忆阅读器，提升多人物跟踪在编辑视频中的身份保持能力。 创新点在于把 3D 人体跟踪框架与面部嵌入和记忆机制结合，利用可解释规则与轻量级 Transformer 读取全记忆来做跨镜头身份匹配。 使用 AdaFace 面部嵌入、CLIP‑ReID 体表面嵌入、PHALP 的 3D 体姿、位置与纹理、以及 86k 参数的 Transformer 记忆阅读器。 在《The Big Bang Theory》两集、电影《Hannah and Her Sisters》和《Titanic》、以及 PoseTrack21 和 DanceTrack 数据集上进行评测。 与 PHALP、PHALP+face、PHALP++无阅读器、MOTIP、MeMOTR、SambaMOTR 以及 Oracle SAM3 对比，PHALP++ 在编辑视频上严格 IDF1 提升至 77.8（比 PHALP 高 51.5 点），在最长 20 分钟剧集上保持 48.9 IDF1，超越所有非 Oracle 方法；在连续视频上依旧保持最优。 局限性包括：面部质量低时依赖体表面嵌入，容易在脸不可见或服装变更频繁的场景下失效；对极大演员阵容或低分辨率视频的鲁棒性待提升；DanceTrack 上性能低于专门训练的 end‑to‑end 跟踪器。

---

## 514. BeliefTAP: Point Tracking under Identity Ambiguity with a Tracker-Agnostic Learnable Belief Filter

**arXiv ID:** 2612.04592 | [PDF](https://arxiv.org/pdf/2612.04592v1)

**作者:** Mariona Jaramillo-Civill `[一作]` (Northeastern University), Pau Closas `[通讯]` (Northeastern University)

**通讯引用:** 5862 | [OpenAlex ID](https://openalex.org/A5070127242)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Transformer` `Supervised Fine-Tuning` `Video` `Benchmark`

本文提出并解决了点跟踪中的身份模糊问题，定义了三类身份模糊（相似点捕获、重新获得、边界归属），并构建了专门测试这些模糊的合成数据集AmbiTAP，随后设计了一种轨迹无关、可微的贝叶斯过滤器BeliefTAP，能够在多候选点之间保持概率权重并随时间积累证据，从而恢复被传统跟踪器误切换的目标身份。 创新点包括：①首次系统性定义并量化点跟踪中的身份模糊；②创建独立于具体跟踪器、可隔离三类模糊的合成基准AmbiTAP；③提出可微贝叶斯过滤框架BeliefTAP，在不需要重训练跟踪器的前提下，仅在已有成本体上加权候选，显著提升身份保持率；④通过自动标注方法量化模糊帧与事件。 核心技术包括：可微贝叶斯滤波（离散网格状态、概率数据关联），基于Set Transformer的多测量似然学习，随机游走+可见性转移的运动模型，以及通过全时序反向传播实现端到端训练。 使用的数据集包括：1）合成的AmbiTAP（训练/验证/测试三套，包含不同物体与场景分布）；2）半合成的K-EPIC；3）公开的真实视频基准RoboTAP、DAVIS、RGB-Stacking、PointOdyssey，用于评估跨域迁移效果。 比较方法：对四个主流跟踪器（TAPNext++、BootsTAPIR、Track-On2、CoTracker3）分别在AmbiTAP和真实基准上加装BeliefTAP，并与原始跟踪器、oracle（最优候选）以及现有公开评测指标（δ^16、δ_avg、AJ、AJ_RD）对比。性能表现：在AmbiTAP上，BeliefTAP平均提升δ^16 16–31 % 的oracle缺口；在RoboTAP和PointOdyssey等真实基准上，δ^16提升至6.2 pp、Oracle缺口减少至34 %；在重新获得任务中，AJ_RD 提升高达20 pp。 限制主要在于：1）BeliefTAP 的解耦性依赖于候选集，无法解决未被候选覆盖的模糊；2）现有的 AmbiTAP 仅为合成场景，未覆盖真实视频中的多样化光照、纹理和复杂遮挡；3）对候选的数量与质量有一定要求，若成本体生成的候选不完整，滤波器无法恢复身份。

---

## 515. Glance: Visualising Reddit with Topics Over Time

**arXiv ID:** 2612.04910 | [PDF](https://arxiv.org/pdf/2612.04910v1)

**作者:** Dipendra Singh Mal `[一作]` (Georgia Institute Of Technology), Jaylen Alexandra Williams `[通讯]` (Georgia Institute Of Technology)

**关键词:** `Social and Information Networks` `Transformer` `Text` `Time Series` `Sequential`

构建了一个基于 Reddit 帖子、评论和链接内容的动态主题模型，利用 BERTopic 可视化主题随时间演化与情感变化。 创新点：①将链接内容与用户评论嵌入语料库；②引入时间维度展示主题生命周期；③通过情感分析捕捉用户反馈与趋势相关性；④提供交互式可视化面板。 技术：BERTopic、TF‑IDF、Bag‑of‑words、LDA、BERT 句向量、UMAP、HDBSCAN、vaderSentiment、Pushshift API、Newspaper3k 等。 数据集：约 1.5 GB，300k+ Reddit 帖子、2.25M 评论，来自 r/worldnews、r/movies、r/politics，时间区间 2020‑09‑2022。 比较方法：用主题一致性（coherence）评估 LDA、BERT、BERTopic 等模型，BERTopic 得分最高；实验检验可扩展性、跨子版块效果，结果显示 BERTopic 在多子版块上保持较高一致性和可视化效果。 局限：仅覆盖三子版块、时间窗口约 2.5 年；抓取链接内容耗时，需并行/云计算；UI 仅显示最近 3 个月，无法一次性查看更长周期；对 URL 失效等问题处理不足。

---

## 516. CoKIO: Command-Conditioned Kinematic-Inertial Odometry with Visual Fusion for Quadruped Robots

**arXiv ID:** 2612.04854 | [PDF](https://arxiv.org/pdf/2612.04854v1)

**作者:** Yang Ren `[一作]` (Sichuan University), Ping Tan `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Simultaneous Localization and Mapping` `Recurrent Neural Network` `Time Series` `Sequential`

提出了一种命令条件下的运动学-惯性里程计(CoKIO)，通过学习对命令预估的平移和陀螺积分的旋转进行残差校正，既能单独实现高精度6‑DoF姿态估计，也能作为相对运动约束融入视觉bundle adjustment，提升视觉里程计的尺度确定和漂移抑制。 创新点在于：①将运动命令与关节执行信息分离，明确构造命令先验和执行残差；②利用递归网络实时学习残差校正，形成完整的姿态更新链条；③将该姿态估计直接转化为视觉优化的相对运动因子，为单目视觉提供全尺度约束，显著减少视觉里程计的尺度漂移。 技术手段包括：深度递归网络（GRU+MLP）进行命令与执行编码，运动编码器与更新模块实现残差融合；惯性/关节数据预处理；在视觉端加入CoKIO生成的相对平移/旋转约束至Bundle Adjustment；使用HUBER损失、SE(3)对齐及Sim(3)对齐技术；以及多阶段训练与反馈自回归推理。 数据集：GrandTour（ANYmal机器人）用于KIO和视觉融合评估；Go2（Unitree Go2）用于跨平台KIO评估及室内-室外泛化测试。 与多种KIO基线（MUSE、InEKF、Cerberus 2.0、CAPO、ANYmal内置估计）以及多种VO/VIO基线（DPVO、DROID‑SLAM、VINS‑Fusion、VINS‑Fusion‑、VINS‑Fusion‑、OpenVINS等）在ATE、ARE、RPE等指标上进行对比。CoKIO在GrandTour的HEAP‑1序列上将ATE从88.8 cm降至23.7 cm（下降≈73%），在视觉融合中相对原始VO/VIO提升44–98%，在Go2的室内/室外测试中分别提升41%和30%。 局限性：依赖精准的命令、关节与陀螺数据同步；对陀螺漂移、关节误差敏感；在极端视觉失效或复杂地形下仍需进一步改进；需要足够的训练数据以保证不同机器人平台的泛化能力。

---

## 517. CSI-Keyed Coverless Semantic Steganography via Lightweight Latent Adaptation

**arXiv ID:** 2612.04437 | [PDF](https://arxiv.org/pdf/2612.04437v1)

**作者:** Jaein Lee `[一作]` (Seoul National University), Jungwoo Lee `[通讯]` (Seoul National University)

**通讯引用:** 9685 | [OpenAlex ID](https://openalex.org/A5100376259)

**关键词:** `Information Theory` `Generation` `Transformer` `Diffusion model` `Flow-based Model` `Auto Encoder` `Image`

本文提出了一种基于CSI键的无载体语义隐写通信框架，利用本地测得的信道状态信息（CSI）作为加密键，实现图像的生成与恢复，而无需额外分发秘钥。 创新点在于将CSI直接映射为生成模型的条件向量，结合冻结的DiffAE生成器和轻量级的Real‑NVP流网络，实现了对CSI变化的鲁棒性，同时通过三项联合训练目标（去噪兼容、带正负间距的三元组损失以及高斯锚定）保证合法恢复与误用分离。 技术手段包括：冻结的DiffAE（语义编码器与条件去噪器）、CNN‑基CSI特征提取器、条件Real‑NVP流、SwinJSCC/NTSCC无损压缩通信、以及基于QuaDRiGa仿真信道的训练与评估。 实验使用FFHQ与CelebA‑HQ人脸图像数据集，并在仿真QuaDRiGa 28 GHz LOS场景下生成CSI。 与三类攻击者（仅观察Stego、使用误CSI、使用误CSI且有语义侧链）的对比显示，合法接收机在5–20 dB SNR区间内的PSNR、SSIM、LPIPS均优于攻击者，且在8/11 dB时身份匹配率超过攻击者两倍以上；跨数据集测试亦保持显著优势。 局限性包括：仅在理想TDD互逆条件下评估，CSI估计误差对性能影响有限；系统依赖于预训练的DiffAE与语义编码器，未探讨对不同任务或更高分辨率图像的适用性；对抗攻击（如主动CSI伪造）未作深入分析。

---

## 518. AwakenWM: Scaling Video World Models by Eliciting Broad Visual Dynamics

**arXiv ID:** 2612.05175 | [PDF](https://arxiv.org/pdf/2612.05175v1)

**作者:** Shuyu Wang `[一作]` (Peking University), Jian Zhang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Diffusion model` `Flow-based Model` `World Model` `Agentic AI` `Vision-Language-Action Model` `Video` `Text` `Image` `Benchmark`

本文提出 AwakenWM，通过先用 W-ADE 生成多样化、覆盖度高的无标签视频学习广义视觉动力学（BDL），再用少量精确标注视频对动作进行对齐（PAA），实现交互式视频世界模型的可扩展训练。 创新点包括：① 将覆盖引导式 agentic 探索与图像/视频生成工具结合，系统性从通用模型中挖掘视觉动力学知识；② 将广义动力学学习与精确动作对齐分离，形成 Broad‑to‑Precise (B2P) 训练框架，显著降低对大规模动作标注数据的依赖；③ 在 WBench 上实现 2.8 倍的数据效率，且在多项指标上超过现有最佳方法。 主要技术包括：覆盖引导式 agentic 探索、VLM 场景规划与评审、图像模型 + 视频模型联合生成、流匹配损失（flow‑matching）以及 PRoPE 视角编码；模型基础是 DiT（Diffusion Transformer）并结合 VAE 与文本编码器。 使用数据集：① 约 512k 条由 W‑ADE 生成的无标签视频（含场景描述与粗动作意图）；② 42k 条精确标注的动作切换视频（ABot‑World‑Explorer‑500h）；在实验中还对比了 4k/16k 手工合成数据以及各种基准模型的训练集。 与 Matrix‑Game 3.5、SolarWM、LingBot‑World 2.0、DreamX‑World 等方法在 WBench 导航任务上对比，AwakenWM 在 Average 分数 80.71（领先 2.94 分）并在 Quality、Interaction、Consistency、Physical 四维度均取得最高或第二高分，且仅使用 780 小时训练视频，数据效率 2.8 倍。 局限性包括：① 仍需依赖通用模型的生成质量，若生成模型出现错误或偏差会影响 BDL 结果；② 探索条件和动作空间有限，难以覆盖所有可能的视觉动力学；③ 对于极端或少见场景，精确动作对齐仍可能不足，需进一步提升少样本标注或自监督机制。

---

## 519. Paper2Frame: Framework-Conditioned Paper-to-Code Generation with Coding Agents

**arXiv ID:** 2612.04688 | [PDF](https://arxiv.org/pdf/2612.04688v1)

**作者:** Sungmin Kang `[一作]` (Texas A&M University), Kibaek Kim `[通讯]` (Argonne National Laboratory)

**关键词:** `Artificial Intelligence` `Federated Learning` `Large Language Model` `Agentic AI` `Text` `Image`

开发了 Paper2Frame 系统，用于在已有框架上实现研究论文算法，拆解算法描述与框架映射，先规划每个操作和状态在框架中的位置，再生成代码。 创新点在于把论文算法拆解为操作与状态，预先规划其在框架中的具体实现位置，并在独立上下文中完成框架映射、算法描述和实现计划的组合，避免直接生成或端口化中出现的“跑自己的 runner”或“编辑核心代码”等问题。 使用 LLM（Claude Sonnet 5、GPT‑5.6 Luna、gpt‑oss‑120b）分别担任 map agent、coding agent、reviewer 和 grading agent；构建框架映射与 walking skeleton；提出评估体系 Paper2Judge，用于分离算法准确率与框架忠实度。 主要使用 Federated Learning 领域的 12 篇论文对应的实验数据，常用的数据集为 CIFAR‑10、CIFAR‑100，实验中采用 Dirichlet label skew α 等非 IID 设置。 与直接生成和 paper‑to‑code + porting 两种基准进行盲测比较，Paper2Frame 在 94–100% 的实现能跑通，算法准确率 0.92–0.99，框架忠实度 0.83–0.89；在相同设置下与官方代码的最终准确率差距不超过 3.1%。 限制在于目前仅针对 Federated Learning 框架，无法直接扩展到通用机器学习框架；构建框架映射需要强大 LLM，若使用低成本模型会导致框架忠实度下降。

---

## 520. Semantic Token Ordering for Faithful Video Diffusion Acceleration

**arXiv ID:** 2612.05158 | [PDF](https://arxiv.org/pdf/2612.05158v1)

**作者:** Qinfeng Xiao `[一作]` (Hong Kong Polytechnic University), Guofeng Mei `[通讯]` (Fondazione Bruno Kessler)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video` `Text` `Multimodality`

提出了一种训练‑free 的稀疏注意力方法——SpargeAttn，通过语义曲线重新排序查询/键，并采用固定尺寸的块和页、方差校正的补偿与误差感知路由，以及针对CFG的统一路由策略，实现了高效的720p视频扩散。 核心创新在于将语义聚类与固定尺寸执行解耦：通过最小生成树遍历与内部序列化构造语义曲线，使得块和页跨聚类边界保持一致；同时引入键方差校正和CFG‑coherent路由，显著提升稀疏采样的密集输出保真度。 技术手段包括：post‑RoPE 语义聚类、MST 预序遍历、局部 seriation、固定尺寸的 query‑block 与 key‑page 分割、FlashAttention‑3 的 paged‑KV 内核、基于键均值与方差的补偿、误差感知的页面选择以及 CFG‑coherent 路由。 使用的评测数据集为 HunyuanVideo（文本到视频）和 Wan2.2（文本到视频/图像到视频）两个 720×1280 分辨率的公开视频生成数据集，测试集包含 50 条独立提示。 与 SVG2、SVG‑EAR、HVA、SpargeAttn 等基线比较，SpargeAttn 在 720p 文本到视频任务中达 36.90 dB PSNR、0.963 SSIM，速度提升 1.69×，在 Wan2.2 的 CFG 引导下也获得最高 PSNR（25.39 dB/28.65 dB）并保持 1.4×/1.42× 的速度优势，整体在 PSNR、SSIM、LPIPS 与 VBench 指标上均优于所有对比方法。 局限性包括：在极低密度下预处理与补偿成本提升；对高度异质特征的页面摘要精度有限；CFG‑coherent 路由目前仅支持批处理；在更大分辨率或不同模型、GPU 上的通用性仍需进一步验证。

---

## 521. GROVE: Rethinking Evaluation of Function-Conditioned Protein Design -- Target Specificity or Reference Overlap?

**arXiv ID:** 2612.05134 | [PDF](https://arxiv.org/pdf/2612.05134v1)

**作者:** Leandro Yu Jin Liang `[一作]` (Peking University), Ming Zhang `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Protein Structure Prediction` `Transformer` `Retrieval-Augmented Generation` `Biomedical Data` `Text`

提出了GROVE框架，对功能条件蛋白设计生成器进行候选层级诊断，分离出目标优先与参考重叠两项审核，并提供结构与注释等支持性诊断。 创新点在于将对齐分数与参考相似度分离，避免单一指标混淆目标特异性；通过“reference-control”和“same-task target ranking”两种互补审核，能够清晰识别生成器是否真正响应功能指令。 技术主要包括ProTrek/ProteinCLAP蛋白-文本相似度评分、MMseqs2序列检索、ESMFold结构置信度、Pfam/HMMER域注释，以及基于循环映射的固定控制设定。 使用了PDFBench（包含260条关键词与300条描述任务）以及对应的参考数据库PDFBench R_PDF、Swiss-Prot；此外还对ESM3模型在CARE-derived酶任务和ZymCTRL基准上进行了实验。 比较方法：对每个候选使用GROVE两项审核和支持性诊断；报告可通过RC通过率、目标-控制边际、MRR、Recall@5等指标。实验结果显示，检索基线在对齐上优于生成器，但无法通过RC；无条件生成器RC通过率高却目标排名差；功能条件的ESM3在RC和排名上均显著提升，MRR从≈0.02提升至≈0.15-0.32。 局限性：GROVE诊断依赖于预设的检索阈值、参考数据库与评分器；不同的评分器会导致边际符号分歧，结构置信度不一定等同于功能活性；诊断不能直接证明生物活性或训练集外来源，仍需实验验证。

---

## 522. Robustness of RGB-T Pedestrian Detection Under Controlled Visible-Branch Degradation

**arXiv ID:** 2612.04661 | [PDF](https://arxiv.org/pdf/2612.04661v1)

**作者:** Enes Karacaoglan `[一作]` (Karlsruhe Institute of Technology), Hamza A. A. Gardi `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Multimodality`

研究在可见光衰减条件下RGB‑T行人检测的鲁棒性，提出可见分支降级协议并进行对比实验。 在LLVIP数据上首次系统评估可见光降级对RGB‑T检测的影响，并通过共享和黑掉意识的鲁棒训练验证不同鲁棒策略对RGB与RGB‑T模型的作用。 采用TFDet（YOLOv5l衍生的RGB‑T融合模型）与YOLOv5l单模态基线；利用噪声、模糊、雾/雾霾对比度遮蔽、结构化黑掉等四类可见光降级；对训练使用随机降级，评估使用确定性降级。 LLVIP（低光可见-红外对齐图像数据集）。 与RGB、热像单模态以及不同鲁棒训练（共享、黑掉）的RGB‑T模型进行对比；在clean和各类降级下报告Precision、Recall、mAP_0.5、mAP_0.5:0.95。结果显示：RGB‑T模型在可见光降级下保持接近clean性能；RGB单模态在共享鲁棒训练后mAP提升约0.15；黑掉训练对RGB‑T仅在更严格定位指标上略有改善。 实验仅覆盖LLVIP低光场景，使用单一检测器体系；降级为合成且仅影响可见光；未做多种seed统计，未探讨热像同时降级或更广泛的RGB‑T模型。

---

## 523. CASC: Cross-Attention Safety Critic for Failure Prediction and Mitigation

**arXiv ID:** 2612.04466 | [PDF](https://arxiv.org/pdf/2612.04466v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics`

---

## 524. Is an AI Agent a Medical Reader? A Controlled Human-Agent Annotation Study for Medical Image Segmentation

**arXiv ID:** 2612.04626 | [PDF](https://arxiv.org/pdf/2612.04626v1)

**作者:** Lorenzo Borghi `[一作]` (University of Modena and Reggio Emilia), Federico Bolelli `[通讯]` (University of Modena and Reggio Emilia)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Image` `Video` `Text` `Biomedical Data` `Computed Tomography` `Magnetic Resonance Imaging`

构建开源标注平台，使AI代理与人类标注者可交换，共同完成交互式分割任务；在同一模型、工具、指南下对8种LLM代理与专家进行对比研究。 首次提供统一的读者研究框架，证明某些代理（如GPT‑6.1 Sol）能够在满足预设的精度和一致性阈值下视为“医学读者”，并提出基于代理自评置信度的手工修正与时间节省策略。 利用promptable 3D/视频分割模型（SAM‑3）与LLM代理（GPT‑6.1 Sol、Fable、Opus等）在“工具服务器”上交互；记录每次提示、推理、视图渲染及成本。 使用360份CT/CBCT/MRI扫描和30段腹腔镜视频，总计266目标（易、中、难各层），覆盖牙科、肝脏、膀胱及胆囊/抓取器等多任务。 通过Dice、相互一致性（Williams index）以及成本/时间指标评估：GPT‑6.1 Sol在三类任务上与专家差距≤0.05 Dice，Williams指数≈1；其置信度与Dice呈显著相关，低置信度目标可由专家快速修正，修正成本约为从零标注的三分之一；基于代理标签训练的网络在易中等结构上可超过仅使用25%专家标签的模型。 局限性：受限于单一交互式模型与提示式交互；3D视角感知仍是瓶颈；实验仅覆盖少量目标与分割任务，训练/测试拆分单一；代理版本与成本随时间变化，结果需重新评估。

---

## 525. Reflex: Serving Interactive World Models in Real Time

**arXiv ID:** 2612.05223 | [PDF](https://arxiv.org/pdf/2612.05223v1)

**作者:** Xiaoxiao Jiang `[一作]` (Hong Kong University of Science and Technology), Wei Wang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `World Model` `Vision-Language-Action Model` `Video` `Sequential` `Multimodality`

提出一种针对交互式世界模型的实时视频生成服务系统，解决会话快速启动、无卡顿播放和低动作延迟等挑战。 创新点包括：①基于 GPU 间 RDMA 的并行权重传输与启动感知路由，消除冷启动瓶颈；②通过三步转移将注意力 KV 与 KV‑独立计算解耦，实现弹性序列并行；③在阶段边界进行中途预emption、KV 回滚与 GPU 借用，以实现即时动作响应。 采用了 RDMA 加速权重加载、并行所有聚合、AASS（解耦 (A,S) 并行）、阶段调度器、KV 滚动快照、基于播放缓冲的 GPU 借用窗口、以及在 SGLang Diffusion 上实现的分布式调度框架。 使用 LingBot‑World 2.0 (14B) 模型在 368p/480p 分辨率下，并采集 VPT Contractor Demonstrations 与 WorldCam 的用户动作序列；会话到达轨迹基于 TurboServe 生产流量数据。 与 EDF 与 TetriServe+ 两个基线进行对比，采用 TTFC、CI、stall ratio、TTA、NCRR 等指标评估。在 32 GPU H800 集群实验中，系统在所有负载下均优于基线：TTFC 缩短 44%，播放卡顿降低 66%，动作延迟降低 65%，CI 提升 30%。 仍存在局限：对更复杂交互模式的预测支持不足；未充分评估动态分辨率切换和极高并发场景；极端负载下的可扩展性与多租户隔离机制尚未完全验证。

---

## 526. Average-Case Shellsort: Pass-Comparison Tradeoffs and Deterministic Construction

**arXiv ID:** 2612.04763 | [PDF](https://arxiv.org/pdf/2612.04763v1)

**作者:** Wei Pang `[一作]` `[通讯]`, Wei Pang

**关键词:** `Computational Complexity`

研究Shellsort的无输入依赖增量表，在给定步数p下给出平均比较次数的上界。 通过结合素数间隙的预处理、互素窗口的后缀以及对完整比较次数的均值近似，首次给出p步平均比较次数的明确上界，并实现可提取满足该上界的表。 利用素数分布与共轭、傅里叶不等式、概率与偏差分析、伪随机生成器（PRG）以及对完整成本的均值算子（oracle）等技术。 无实验数据集，全部为理论证明与严格不等式推导。 与经典下界对比，给出上界O(ce³/c)（c为步数比例）并在p=O(log n)时实现平均Θ(nlog n)的成就；性能上仅给出渐进量级，不涉及实际实现对比。 仍未消除指数常数差距（上界常数三 vs 下界常数一），缺乏多项式时间确定性构造，仅在平均输入下给出界限；对最优增量表的完全描述仍是未解决问题。

---

## 527. Homographic Navigation: Learning to Guide Planar Capture from a Single Reference Image

**arXiv ID:** 2612.04993 | [PDF](https://arxiv.org/pdf/2612.04993v1)

**作者:** Dominik Kroupa `[一作]` (Brno University of Technology), Adam Herout `[通讯]` (Brno University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Convolutional Neural Network` `Image` `Video`

提出“同伦导航”框架，利用单张参考图和自监督视频实现实时平面目标识别与精准同伦估计； 创新点包括：将同伦视为摄像机引导变量，实现两阶段自监督训练；引入两步推理和Stable Warp训练以提升高精度；通过稀疏关键点热图实现一次性识别与定位； 技术手段：同伦数据增强、关键点热图回归网络、两步推理与重采样、Stable Warp训练、伪标签自监督、热图损失（Adaptive Wing）与分类损失； 使用23类平面目标的真实手机拍摄数据（280张验证+2000张同伦扰动扩增）和对应的自监督视频； 与SIFT、SuperPoint+LightGlue、LoFTR、RoMa等稀疏/稠密匹配器在统一几何评估协议下对比，HomoNav在对角线和目标尺寸标准化下的nAUC分别为93.8%与83.9%，显著优于所有基线； 局限性：对小目标的精度受低分辨率输入限制，缺乏对完全遮挡或背面视角的鲁棒性，模型仍需在更高分辨率下优化以提升精度。

---

## 528. Tight Half-Duplex Communication Bounds with Adversary

**arXiv ID:** 2612.04697 | [PDF](https://arxiv.org/pdf/2612.04697v1)

**作者:** Mikhail Dektiarev `[一作]` `[通讯]`, Mikhail Dektiarev

**关键词:** `Computational Complexity`

本文研究了在对抗模型下的半双工通信复杂度，并提出了一种新的有序骗数集（ordered fooling set）来给出函数的下界，最终证明等价函数、交集函数和大于函数的半双工通信复杂度均为n+1（即最优），显著提升了此前已知的 n/ log₂2.5 下界。 创新点在于引入有序骗数集的概念，并利用线性代数（内积与张量积）构造矩阵证明有序骗数集的大小被 2^d 上界限制，从而得到精确的下界；这一方法与以往的秩/信息论技术不同，为半双工通信复杂度提供了新的证明框架。 主要技术包括：构造有序骗数集、使用一致性（consistency）概念、定义映射 ϕ 并利用其内积性质、构造张量积向量 v(c) 来构建可逆矩阵，进而推导出 m ≤ 2^d 的结论；此外还使用了传统的树形协议模型和对抗者的随机输入分析。 无数据集，研究完全是理论分析与证明。 与之前的下界 n/ log₂2.5 进行比较，本文给出了精确的 n+1 下界，说明半双工通信模型在对抗环境下可以比经典模型更快地求解等价、交集和大于函数。 局限性包括：方法依赖于有序骗数集，若采用无序骗数集只能得到较弱的 ½ log₂ m 下界；此外，证明仅适用于全定义函数或局部协议，对于某些函数（如点积）有序骗数集的大小受限，无法得到线性下界；最后，该方法主要针对特定函数，尚未推广到更广泛的多输入多输出或非对称通信场景。

---

## 529. Confidence-Driven Incremental Modality Selection for Efficient Inference with Large Multimodal Models

**arXiv ID:** 2612.04662 | [PDF](https://arxiv.org/pdf/2612.04662v1)

**作者:** Md Ibrahim Ibne Alam `[一作]` (Yale University), Horst Samulowitz `[通讯]` (International Business Machines Corporation)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Transformer` `Vision Language Model` `Large Language Model` `Text` `Image` `Multimodality`

针对大型多模态模型（LMM）在不同数据域和模型架构上的性能不一致，提出一种成本感知的增量模态选择框架：先仅用文本输入并评估模型置信度，低置信度时才动态加入图像模态，从而降低推理成本。 创新点在于：①将模态选择视为输入级别的自适应决策；②利用模型输出的下一个词概率（置信度）做决策；③提供两步决策和可学习阈值，兼顾准确率与成本；④实现无须额外训练即可在现有LMM上部署。 技术手段包括：基于token级概率的置信度评估、阈值化决策、两步决策机制（文本与图像结果一致或置信度差值阈值）、在训练集上学习最优阈值并迁移到测试集。 使用六个分类数据集：Hateful Memes、Crisis‑Informative、Crisis‑Damage、Crisis‑Humanitarian、N24 News、Reddit Fake/Real，并在五种开源LMM（Gemma‑12B、Llava‑13B、Pixtral‑12B、Phi‑3.5‑4B、Deepseek‑3B）上进行实验。 与全模态（text+image）和单模态（text-only）基线对比，平均提升 3.0% 的平衡准确率，同时平均降低 26.3% 的推理成本；在 30 个模型‑数据对中，17 对获得正向收益，7 对达到最佳阈值时仍比单模态好。 局限性包括：置信度与正确率的相关性在某些任务（如 Crisis‑Damage、Reddit Fake/Real）表现不佳；阈值需依赖数据集和模型，可能在分布漂移时失效；最坏情况推理时延可能高于全模态；实验仅覆盖单词答案的分类任务，未验证自由文本生成或视觉专注任务。

---

## 530. Reconstruction-Based Sobolev Supervision for Time Series Forecasting

**arXiv ID:** 2612.05039 | [PDF](https://arxiv.org/pdf/2612.05039v1)

**作者:** Haochen Xu `[一作]`, Minqi Jiang `[通讯]`

**关键词:** `Machine Learning` `Time Series`

暂无信息 暂无信息 暂无信息 暂无信息 暂无信息 暂无信息

---

## 531. Small Ramsey numbers in Lean

**arXiv ID:** 2612.04412 | [PDF](https://arxiv.org/pdf/2612.04412v1)

**作者:** Mayank Kejriwal `[一作]` (University of Southern California), Mayank Kejriwal `[通讯]` (University of Southern California)

**通讯引用:** 3123 | [OpenAlex ID](https://openalex.org/A5074197492)

**关键词:** `Discrete Mathematics` `Graph`

对小规模两色Ramsey数（R(3,3)、R(3,4)、R(3,5)、R(4,4)、R(3,3,3)、R(3,6)、R(3,7)、R(3,8)、R(3,9)、R(3,10)、R(4,5)等）进行 Lean 4 形式化证明，并实现可在 Lean 核心或编译后评估下核实的 clique‑search 检查器，验证公开的下界 witness 图；同时开展一系列低成本实验（Cayley 图、球面随机图、Hermitian unital 图等）以尝试改进已知下界。 ① 通过纯数学推理（不依赖计算机搜索）给出 R(3,6)=18 的上界证明；② 在 Lean 核心基础上完成大部分 R(3,7)=23 的正式证明，仅留两条已知结果的假设；③ 将 witness 图的检验过程完全实现为 Lean 可验证算法；④ 记录并公开负面实验结果，避免重复浪费资源。 使用 Lean 4 与 Mathlib 进行形式化证明；利用 bit‑mask 低三角表示实现高效 clique‑search；在 kernel 与 native_decide 两层信任模型下执行验证；对大型图使用编译后评估（compiled evaluation）；对随机、几何、Hermitian 等实验采用自定义脚本和启发式搜索；对证书（SAT LRAT、flag‑algebra）参考已有工具。 Exoo 的公开 Ramsey 图集合；AlphaEvolve 论文中的图集；Cayley 图族（有限域、循环图）、球面随机图样本、Hermitian unital 图族；以及随机生成的三角自由图、图的扩展候选等。 对比方法：在 Lean kernel 中直接评估（可验证性最高，但受限于多项式递归展开速度和内存）；在编译后评估中将核心函数编译为本地代码，显著提升速度（可处理约 170 顶点的图，耗时 1000–30000 秒）。实验部分以已知下界为基准，统计匹配、超越或未超越情况，记录耗时与规模；负实验表明在给定规模内并未突破现有下界。 受限于 Lean 核心对大规模递归的慢速展开和内存占用，当前核验只能处理约 50–60 顶点的图；编译后评估可至 170 顶点，但更大图仍超出可行范围；对 R(3,7) 的完整证明仍需正式化 Graver‑Yackel 的命题 6、7 与 Lemma 6–8 以及 e(3,6,17)≥40；实验方法多为启发式或未完整实现，无法保证发现所有潜在改进。

---

## 532. Compute Allocation Under Model-Provider Competition

**arXiv ID:** 2612.04374 | [PDF](https://arxiv.org/pdf/2612.04374v1)

**作者:** Tori Qiu `[一作]` (Carnegie Mellon University), Hoda Heidari `[通讯]` (Carnegie Mellon University)

**通讯引用:** 5707 | [OpenAlex ID](https://openalex.org/A5037735812)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文构建了一个双方LLM提供商之间的博弈模型，分析其在训练计算与推理延迟之间的资源分配决策，并探讨计算预算不对称如何影响市场份额、资源配置与最终用户福利。 创新点在于将网络拥塞与模型精度的双重目标统一进一个完整的游戏理论框架，提出了低预算提供商仍可抢占用户的阈值条件，并证明在固定总计算量下，计算预算的不对称会导致用户福利下降。 主要技术为博弈论（纯策略纳什均衡）、凸优化与扩展的负载平衡理论，并辅以对经验可行的延迟与精度映射函数（二次延迟与幂律精度）的数值仿真。 并未使用传统机器学习数据集，而是采用公开的LLM经验曲线（如7B–175B模型的推理延迟与预训练损失）来构造精度与延迟函数。 通过将对称预算与不对称预算的均衡进行比较，展示了在相同总计算量下，高预算提供商会把更多资源投入推理，导致整体用户效用下降；数值结果表明该效用损失随市场规模和拥塞程度而变化。 局限性包括忽略了跨提供商的模型共享、蒸馏等技术对低预算方的潜在帮助，假设所有提供商公开并共享相同的精度与延迟函数，且未考虑硬件与架构差异带来的竞争优势。

---

## 533. A Map-Aware Hybrid Backtracking Strategy for Random-Tree-Based Robotic Exploration

**arXiv ID:** 2612.05378 | [PDF](https://arxiv.org/pdf/2612.05378v1)

**作者:** Haitham El-Hussieny `[一作]` `[通讯]` (Egypt-Japan University of Science and Technology), Haitham El-Hussieny (Egypt-Japan University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Point Cloud`

在机器人未知环境探索中，研究并改进了 Sensor‑Based Random Tree (SRT) 的回溯策略，提出了混合地图感知回溯（Hybrid）方法。 创新点包括：① 发现并解决了门口陷阱（doorway trap）导致的空间未探测；② 设计了先祖搜索优先、若无则退回最近信息量节点的双重回溯策略；③ 引入了缓存、遮挡感知的 lookahead 收益评估；④ 在 guided 扩展中放宽 LSR 有效性判定，允许通过信息量判断候选点。 使用技术包括 SRT、信息增益评估、Dijkstra 路径规划、occlusion‑aware lookahead gain、随机候选采样、基于地图的缓存失效机制、MuJoCo 与平面模拟平台、Wilcoxon‑Holm 统计检验等。 实验数据集：四个开发环境和四个 held‑out BSP 生成的建筑（每段均有 1 m 门），使用 TurtleBot3 Burger 搭配 360° LDS‑01 激光雷达在 MuJoCo/planar 模拟中收集。 与基础 SRT、前沿规划器（Frontier）以及全局 utility 选择方法进行比较。Hybrid 在 12 条测试条件下平均覆盖率>94%，在 12 条中 10 条达到 ≥90% 覆盖，90% 覆盖时间更快；在完成时相比 SRT 更快，前沿规划器仍更完整但耗时约是 Hybrid 的 2–3 倍。 局限性：仍在 BSP 训练集的多室建筑中出现覆盖率低于 95% 的失败；未对全局最优性做严格证明；未考虑定位误差和动态环境；参数（G_min、p_u 等）未在 held‑out 数据上调优；MuJoCo 的真实动力学结果待补充。

---

## 534. Bounded-Width CSPs Are Testable with Sublinear Queries in the Bounded-Degree Model

**arXiv ID:** 2612.05371 | [PDF](https://arxiv.org/pdf/2612.05371v1)

**作者:** Yuichi Yoshida `[一作]` `[通讯]` (National Institute of Informatics), Yuichi Yoshida (National Institute of Informatics)

**关键词:** `Data Structures and Algorithms`

本研究证明：任何有限的、具有有限宽度（bounded‑width）的约束满足问题（CSP）在有界度（bounded‑degree）模型下，都存在一个一次性错误（one‑sided）ε‑测试器，其查询次数为 O(n^{1‑c})，其中 c>0 只取决于模板、度数上界和距离参数。该测试器通过对每个变量的候选域进行局部一致性检查和闭合路径（closed‑walk）分析，逐步缩小域，最终判定实例可满足性。 创新点主要在于：
• 结合 CSP 的宽度理论与属性测试技术，提出一种基于两条图搜索（guard 公式 F(J) 的有向路径和 H(J) 的无向路径）来证实不可满足性的判定；
• 证明了“有限宽度 ⇔ 可用亚线性查询测试器”的完备性，从而回答了 Fei 在 RANDOM 2026 中提出的核心问题；
• 在算法设计中引入了“域归约与闭合走路径”的新思路，利用多项式时间可计算的多项式（三元与四元）多项式运算符（polymorphisms）来保证域缩减后仍保持解；
• 通过 Helly 空间、稳定性定理和多数元运算（majority algebras）的深层结构证明，完成了对所有有限域的统一分析。 主要技术包括：
• CSP 的宽度与多项式运算符（ternary、quaternary weak near‑unanimity polymorphisms）
• 通过局部一致性（support checks）和闭合路径（closed walk）实现域缩减
• 构造两张图：guard 公式 F(J) 的 2‑CNF 以及子代数图 H(J)，并使用路径搜索判定可满足性
• 递归查询与域归约（domain oracle）实现亚线性查询
• 结构性定理（Theorem …）证明在满足上述两条图条件时实例一定可满足
• Helly 空间、稳定性定理、多数元运算符的应用以保证在域缩减过程中保持可解性 由于本文为纯理论研究，没有使用具体的数据集；所有结果均对任意满足条件的 CSP 实例成立。 性能评估：
• 上界：测试器在任何给定模板、度数上界 Δ 以及 ε 下，查询次数为 O(n^{1‑c})，c>0 只与上述参数有关；
• 下界：Fei 在 RANDOM 2026 给出了相同模板的线性下界（Ω(n)），表明对宽度不受限的模板需要线性查询；
• 因此本工作在宽度受限的场景下实现了几乎最优的亚线性查询复杂度。 局限性：
• 仅适用于单排序（one‑sort）且有限宽度的模板；不适用于宽度无界的 CSP；
• 需要先求得核心模板并计算相应的多项式运算符，实施成本较高；
• c 的取值是隐式的，难以在实际中精确估计；
• 对于非常大的模板或高度数 Δ，常数因子可能较大，实际运行效率有待实验验证。

---

## 535. SLAE: Sparse Locality-Aware Editing for Safety-Aligned MLLMs

**arXiv ID:** 2612.05336 | [PDF](https://arxiv.org/pdf/2612.05336v1)

**作者:** Jiaqing Li `[一作]` (Huazhong University of Science and Technology), Kailong Wang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Vision Language Model` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

本文提出了一种稀疏局部感知编辑方法（SLA），在多模态大语言模型中通过定位并微调特定MLP神经元对应的下投影列，显著提升模型对视觉隐藏的有害请求的拒绝能力。 创新点在于：①采用对比贡献度和跨案例出现频率的结合来精准定位视觉安全相关神经元；②通过局部感知（LOC）过滤避免破坏有益视觉推理；③采用神经元到列的稀疏偏移编辑，无需额外推理时模块；④在单一编辑步骤内同时兼顾多模态安全与通用能力。 技术手段包括：神经元贡献度计算、Top‑k递归选择、LOC过滤、稀疏下投影列偏移学习、KL 正则与安全/能力损失联合优化，以及编辑后直接合并偏移到原模型权重。 使用的数据集包括：VLSBench（视觉泄漏安全测试）、HarmBench（文本有害请求）、MM‑Vet与MMKE‑Bench（评估正常视觉问答与能力保持）以及用于安全训练的VSIL、TH等安全样本集。 通过与四类基线（VLSBench prompt、AdaShield、VLGuard、EVA）在三种主流开源MLLM上对比，SLA 在VLS拒绝率达94.1%–98.3%，有害评分降至1.12左右，MMKE保持率≈94%，且在不同视觉编码器与语言骨干上表现稳定。 局限性包括：需要手工设定k值与层级预算，编辑效果依赖于原始模型的可解释性；对新颖视觉威胁的泛化能力尚未验证；若LOC过滤不彻底，仍可能出现轻度过度拒绝或能力退化。

---

## 536. Mean-Reverting Neural Controlled Stochastic Differential Equations for Financial Volatility Forecasting

**arXiv ID:** 2612.05357 | [PDF](https://arxiv.org/pdf/2612.05357v1)

**作者:** Sayan Dhana `[一作]`, Selvaraju Natarajana `[通讯]`

**关键词:** `Machine Learning` `Finance Related` `Stochastic Differential Equation` `Ordinary Differential Equation` `Time Series`

提出两种新的金融波动率预测模型 ReC‑SDE 与 HReC‑SDE，分别实现可学习的均值回归控制的随机微分方程与加入随机方差增益的异方差版本。 创新点包括：①将潜在漂移拆分为可学习的坐标‑级均值回归项与观测路径导数控制的神经项；②在 HReC‑SDE 中引入正向 GARCH‑启发式方差过程与状态相关的乘法扩散，实现在整体方差与个体坐标调节的解耦；③在理论层面给出有限时段的存在唯一性、方差正性、耗散性与指数稳定性等性质。 采用神经受控微分方程（Neural CDE）与神经随机微分方程（Neural SDE）框架，结合自然三次样条插值、Spectral Normalization、LipSwish 激活与 AdamW 优化；HReC‑SDE 进一步使用 GARCH‑限制的方差动态与状态‑依赖扩散。 使用 Yahoo Finance 公开日历的六条单变量波动率序列：S&P 500、Dow Jones Industrial Average、NIFTY 50、黄金、白银与天然气，波动率为 21 天滚动标准差。 与十种基线模型（Neural ODE、Neural CDE、Neural SDE、Neural LSDE、Neural LNSDE、Neural GSDE、ANCDE、LEAP、Continuum Dropout、Chronos‑2）在 MSE、MAE、QLIKE、CRPS 等指标上进行对比。ReC‑SDE 与 HReC‑SDE 在所有六条序列上均实现最低 MSE，平均 Friedman 排名为 1.5，HReC‑SDE 在四条序列上取得最低 QLIKE；两者在不同预测窗口、缺失观测等设置下保持优势。 局限性：①训练目标仅为轨迹 MSE，未直接优化预测分布的校准；②HReC‑SDE 的方差过程不受观测路径条件限制，不能直接解释为市场波动率；③实验仅限单变量、无外部协变量；④缺失观测下仍需额外的鲁棒性评估。

---

## 537. Layer-first Prefix KV Cache Loading for Low-latency Inference on Huawei CloudMatrix

**arXiv ID:** 2612.05370 | [PDF](https://arxiv.org/pdf/2612.05370v1)

**作者:** Ruozhuo Gan `[一作]`, Yuedong Xu `[通讯]` (Fudan University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出层优先的 KV 缓存加载方案，并将其与 AIV 细粒度 H2D 传输路径结合，实现对 LLM 推理的低延迟预取与计算重叠。 创新点在于将 KV 缓存按层划分布局并使用 AIV load/store 代替 SDMA，既减少了小块传输的开销，又能让模型在层级级别上提前启动。 使用了 Huawei CloudMatrix384 的 UnifiedBus 互连、Ascend 910 C/NPU 的 SDMA 与 AIV 传输核心、Mooncake KV 缓存系统与 vLLM‑Ascend 的层级调度器。 实验基准是 Qwen3‑32B（INT8 KV 缓存）模型，采用 3,840 令牌和 6,912 令牌的前缀长度进行评测。 通过比较传统 bulk SDMA、层级 SDMA 与层级 AIV 传输三种方案，AIV 方案在 6,912 令牌前缀下 P50 TTFT 下降 12.9%，在 bulk SDMA 下下降 11.4%，且在 transfer‑stack 级别上实现了 45% 的延迟下降。 该方法主要依赖于高带宽 UB 互连，易受 NPU 计算资源争用影响；在非 CloudMatrix384 的 scale‑up 架构下可获得的性能提升有限，且对大块传输的加速相对有限。

---

## 538. Cross-Annotation Bootstrapping for Weakly Supervised Oriented Object Detection

**arXiv ID:** 2612.05327 | [PDF](https://arxiv.org/pdf/2612.05327v1)

**作者:** Junyong Jang `[一作]` (Kyungpook National University), Jaehyup Lee `[通讯]` (Kyungpook National University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Image`

提出 CAB-OOD 框架，联合学习仅含水平框 (HBox) 与仅含点标记的弱监督检测，并通过未标注图像实现自监督； 创新点在于：1）交叉注释引导（Cross-Annotation Supervision）让 HBox 的几何信息补充点学习者，点的分类信息补充 HBox 学习者；2）统一 RBox 引导（Unified RBox Bootstrapping）将两学习者的伪 RBox 结合，形成闭环反馈；3）实现点标注可替代部分 HBox 标注，显著降低标注成本； 采用 EMA teacher‑student 框架、交叉注释路径、统一 RBox 头、Gaussian Wasserstein 距离损失、GradOrient 伪角度标记、FPN、ResNet‑50+FPN、Point2RBox‑v3 的动态掩码与逐步标签分配等技术； 实验数据集：DOTA‑v1.0、v1.5、v2.0 以及 DIOR‑R； 与 HBox‑only PWOOD、ABBSPO、H2RBox‑v2 等基线比较；在相同 HBox 覆盖率下，1:1 或 1:2 HBox/点分配可保持与全 HBox 相当或略优的 AP_50；在 30% 覆盖率下点+HBox 得到 69.67 AP_50，超越全 HBox 69.26，且标注量降低 40%；整体提升 1.5–2.6 AP_50； 局限性：1）需要同时拥有两类标注的分离图像集，且仍需一定量的 HBox 标注；2）在极低 HBox 覆盖率下效果不如全 HBox；3）对不同硬件/规模的鲁棒性未充分评估；4）对更多标注形式（如边界框、密集点等）的泛化还需进一步研究。

---

## 539. MayDay, Workplace Companion AI

**arXiv ID:** 2612.05502 | [PDF](https://arxiv.org/pdf/2612.05502v1)

**作者:** Azarang Etemadi `[一作]` (University of Siegen), Gururaj Shetty `[通讯]` (University of Siegen)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Optimization` `Safty and Privacy` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Audio` `Multimodality` `Time Series`

开发并部署了名为MayDay的 AI 助手，用于管理工作中的中断、优化深度工作模式、监测情绪与健康并提供奖励与自我照顾建议，以提升专注度与工作幸福感。 创新点在于将中断管理与情绪/生理监测相结合，采用实时面部表情、心率等信号来动态调整深度工作时长与背景音乐；引入可自定义的奖励系统与社交提醒，兼顾生产力与身心健康；并通过双钻石设计方法实现以用户为中心的迭代。 技术包括自然语言处理（邮件摘要、会议记录转写）、机器学习（行为预测与自适应提醒）、计算机视觉（面部表情与眼动跟踪）、可穿戴设备数据采集（心率、血氧）、音频背景音乐调节、可视化仪表盘与交互式原型。 未公开使用公开数据集，主要依赖内部用户研究数据——5名兼职学生的半结构访谈、情绪与健康监测日志、任务完成记录及一次小规模 enactment 试验。 通过与 Google Gemini、Microsoft Copilot、Zoom AI Companion 的功能对比，展示了在中断管理与健康提示方面的优势；但缺乏量化指标（如生产力提升百分比）与大规模 A/B 测试，性能评价仅基于一次 qualitative 反馈。 局限性包括样本规模极小、仅为学生/兼职工作者，缺少真实职场长期测试；功能过多可能导致信息过载；缺少持续学习与自适应机制；隐私与数据授权仍需进一步完善；缺乏定量性能评估与基准测试。

---

## 540. Language Model Circuits Use Fewer Neurons at Higher Learning Rates

**arXiv ID:** 2612.05505 | [PDF](https://arxiv.org/pdf/2612.05505v1)

**作者:** Marcos Hernanz `[一作]` `[通讯]`, Marcos Hernanz

**关键词:** `Machine Learning` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本研究通过训练 35 个 Llama‑style 变压器模型（90M‑371M 参数）并仅改变峰值学习率和种子，测量了三条二元语法规则（限定词、性别、括号）所需的最小 MLP 神经元数（k₅₀）以及残差流方向数（d₅₀）。实验发现，神经元数与峰值学习率呈逆比关系，学习率提高 16 倍时神经元数可从 154 减至 6，降幅在三种模型尺寸上均显著；而方向数几乎不变，约为 3。该效应不受训练损失或神经元排序方法影响，并在公开模型（OLMo‑2 网格、EvoLM 系列、不同优化器检查点）中也得到验证。 创新点在于：①首次系统性评估训练配置（尤其是峰值学习率）对语言模型中 MLP 神经元电路规模的影响；②提出了以“必要且充分达到一半行为”的 k₅₀ 指标来量化电路规模；③通过对方向（SVD 余差向量）的计数，提供了与神经元计数无关的对照基准；④展示了权重衰减、训练长度、优化器等其他超参对电路规模的交互作用。 主要技术包括：①梯度归因与均值基线的归因补丁方法（Attribution patching）对神经元排序；②单神经元与掩码（Mask）两种更强的排序策略；③计算残差流方向的右奇异向量并做必要/充分性评估；④使用几何平均、半高点计数、斜率分析等统计方法评估学习率、权重衰减等因素的效应。 数据集主要为 FineWeb‑Edu 10B 词样本（前 2.5B 词用于训练），使用 GPT‑2 tokenizer；此外还使用了公开的 1.5B OLMo‑2 网格、EvoLM 系列（0.5B‑1B 参数）和 48 个不同优化器检查点（130M 参数）进行跨模型比较。 比较方法：在固定模型架构下，仅变动学习率、权重衰减、训练长度或优化器，分别计算每个规则的 k₅₀ 和 d₅₀，绘制学习率对数图并拟合斜率；通过半高点计数与几何平均评估不同模型尺寸的相对规模。实验显示：学习率升高导致神经元计数显著下降（斜率≈-1），方向计数基本不变；权重衰减在不同学习率下效应相反；训练长度越长计数越小；优化器族对计数差异不显著。 限制包括：①仅评估 Llama‑style 变压器的 MLP 神经元，未涉及注意力头或其他位置；②样本仅为二元规则，无法推广到多值或更复杂的行为；③公开模型每个超参组合只有单个检查点，种子波动可能影响结果；④归因与测量样本未完全独立，可能导致排序偏差；⑤未彻底解析优化器中逐坐标更新对电路规模的真实机制；⑥仅在 90M‑371M 参数范围内，未检验更大模型的通用性。

---

## 541. Learning to Understand In-Group Language through Simulation

**arXiv ID:** 2612.05492 | [PDF](https://arxiv.org/pdf/2612.05492v1)

**作者:** Ne Luo `[一作]` (University of Melbourne), Christine de Kock `[通讯]` (University of Melbourne)

**关键词:** `Computation and Language` `Generation` `Classification` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text`

利用两种基于LLM的模拟方法（指令式模拟与语言游戏式模拟）生成社区特定的词汇创新，并用这些合成数据对大型语言模型进行微调，提升其对社群语言的理解能力。 提出通过模拟生成社区词汇创新来弥补稀缺真实标注数据的缺口，首次将指令式与游戏式模拟结合用于语言模型的自适应；并通过解释生成和词义消歧两项任务验证其效果。 核心技术包括：LLM指令式生成、基于引用游戏的生成-猜测循环、SFT+LoRA微调、NPMI词汇采样、BERTScore与LLM-as-a-judge评测；实验使用Llama 3系列模型。 使用2010-2021年Reddit公开数据（≈70M条帖子）进行模拟；并构建由57个subreddit收集的社区词汇词典，抽取10个上下文用于解释生成与词义消歧；额外使用手工标注的501词NER子集。 与基线模型（原始LLM、仅对Reddit文本做持续预训练）及Gemini-3-Flash进行对比。实验显示：在解释生成上，微调模型在BERTScore与LLM判定上均较基线提升约2-3 % F1，语言游戏式微调在LLM判定上略优；在词义消歧上，两种模拟方式均使F1提升至约0.9以上，几乎逼近Gemini-3-Flash。NER任务则未见显著提升，表明微调未能泛化到非意义推理任务。 局限性包括：仅使用截至2021年的Reddit数据，可能缺失最新语言现象；模拟仅涵盖拼接、缩写、转用等三种词形变化，未覆盖混成、派生等多样机制；评测词典与上下文选取存在噪声，可能影响结果可靠性；模型在下游NER任务表现不佳，提示微调可能削弱已有能力。

---

## 542. Raman-Guided Assay Selection for Cell Culture Monitoring and Batch-Record Reconstruction

**arXiv ID:** 2612.05477 | [PDF](https://arxiv.org/pdf/2612.05477v1)

**作者:** Johnny Peng `[一作]` (University of Technology Sydney), Bogdan Gabrys `[通讯]` (University of Technology Sydney)

**关键词:** `Computational Engineering, Finance, and Science` `Time Series` `Biomedical Data`

本文研究了利用Raman光谱引导在哺乳动物细胞培养过程中的样本选择，以减少离线测定数量并支持后期记录重建。 创新点在于提出并验证基于光谱新颖度的自适应采样规则，该规则在不预设采样预算的情况下，能在保持监测精度的前提下降低测定次数。 使用了基于Raman光谱的软传感器（包括PLS、SVR、GP等模型）和即时学习（just‑in‑time learning）技术，并结合多种采样决策策略（新颖度、置信区间、误差反馈等）。 实验数据来源于45个工业fed‑batch细胞培养批次，涵盖10种不同产品和14个实验批次。 通过与十个固定采样方案、历史回溯贪婪最优方案以及基准两端测定方案进行对比，结果显示新颖度规则在葡萄糖和乳酸的监测中平均每批节省约1–2次测定，且与固定方案相比的平均前沿成本（AUC）显著降低；在重建任务中，Raman模型优于线性插值（葡萄糖、乳酸），而在蛋白质产量（titre）上插值更优。 局限性包括：样本仅基于单一内部数据集，规则在新批次上的泛化需进一步验证；光谱与采样时间的配对依赖于葡萄糖变化，缺乏实际进料日志；算法假设24小时内测定结果可用，实际延迟会降低效益；以及对异常情况的安全阈值和最小测定次数未做完整设计。

---

## 543. RNDP-MAE: Multi-scale Contrastive 3D Representation Learning from Point Clouds and RGB-D Images with Masked Autoencoders

**arXiv ID:** 2612.05486 | [PDF](https://arxiv.org/pdf/2612.05486v1)

**作者:** Shihab Aaqil Ahamed `[一作]` (University of Moratuwa), Ranga Rodrigo `[通讯]` (University of Moratuwa)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Classification` `Segmentation` `Transformer` `Auto Encoder` `Contrastive Learning` `Image` `Point Cloud` `Multimodality`

本文提出了一种自监督掩码自动编码器（RNDP-MAE），通过将3D点云与对应的RGB-D图像（颜色+深度）联合预训练，实现跨模态的3D-2D特征对应； 创新点在于：①利用深度图的2D语义注意力引导点云掩码；②在MAE框架中加入2D语义重建损失；③采用多尺度对比学习，将点云可见token与RGB图像可见token在共享特征空间对齐，从而捕获细粒度几何与颜色信息； 主要技术包括：多尺度点云MAE（Point-M2AE/I2P-MAE backbone）、ViT-B/16深度预训练模型、2D语义引导掩码、2D语义重建损失、NT-Xent多尺度对比学习、Chamfer距离重建损失； 预训练使用ShapeNet与ShapeNetRendering；下游评估在ModelNet40（3D分类）、ScanObjectNN（3D分类）和ShapeNetPart（部件分割）数据集； 与现有自监督方法对比，RNDP-MAE在ModelNet40上线性SVM准确率93.9%，ScanObjectNN 89.2%，分别比上一最佳提升0.5%和2.1%；微调后进一步提升至94.1%/94.3%（ModelNet40）和94.1%/94.3%（ScanObjectNN），在部件分割任务上mIoU提升约0.1%~0.2%； 局限性包括：依赖于已渲染的RGB-D图像和三视深度图，需额外计算；在推理阶段需丢弃RGB分支，可能丢失部分颜色信息；对动态场景或大规模点云的适应性尚未验证；

---

## 544. Breaking the Feedback Loop: Counterfactual Dual Reallocation for Multimodal Imbalanced Learning

**arXiv ID:** 2612.05437 | [PDF](https://arxiv.org/pdf/2612.05437v1)

**作者:** Siqi Lu `[一作]` (National University of Defense Technology), Shengjian Bai `[通讯]` (National University of Defense Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data-Centric Learning` `Image` `Video` `Text` `Audio` `Multimodality` `Benchmark`

本文提出一种双向优化框架 Counterfactual Dual Reallocation (CDR)，同时在编码器端通过 Counterfactual Residual Transport (CRT) 保持模态特异性监督，在决策层通过 Counterfactual Reallocation (CR) 与 Epoch-level Evidence Accumulation (EE) 纠正类级决策分配，打断模态学习与决策分配之间的强化不平衡循环。 创新点在于首次把决策层的类级决策分配视为不平衡的重要来源，并通过对抗性的对数似然残差传输与对抗性决策重分配，实现仅在训练时无额外参数、无推理开销的双侧平衡。 核心技术包括：① 对共享决策层的单模态伪观测（counterfactual view）生成残差；② 通过向量雅可比积将残差映射回编码器；③ 在决策层使用对数似然差分计算路由系数并调整梯度；④ 通过 epoch 级累积真类置信来估计稳定的模态证据。 在六个多模态基准上验证：CREMA‑D、AVE、Kinetics‑Sounds（音视频）；UCF‑101（光流+RGB）；UPMC FOOD‑101（视觉+文本）；CMU‑MOSI（音视频+文本）。 与 OGM‑GE、D&R、ReconBoost、InfoReg、DGL、ARL 等最先进方法对比，CDR 在所有基准上均实现最优或第二优成绩，CREMA‑D 提升约 4.7%、AVE 约 1.7%、KS 约 3.7%；在大规模数据集与三模态设置亦保持领先。 主要局限是对决策层的重分配依赖于对单模态真类置信的可靠估计，若 batch 规模过小或类分布极不平衡，EE 可能难以收敛；另外，CR 在某些任务中单独使用会略微退步，说明需要足够的模态表征才有效。

---

## 545. Understanding the Role of Dropout in Deep Echo State Networks

**arXiv ID:** 2612.05500 | [PDF](https://arxiv.org/pdf/2612.05500v1)

**作者:** Mario Mallea `[一作]` (Polytechnic University of Catalonia - BarcelonaTech), Francisco Mugica `[通讯]` (Polytechnic University of Catalonia - BarcelonaTech)

**关键词:** `Machine Learning` `Recurrent Neural Network` `Time Series` `Sequential` `Tabular`

本文对深度回声状态网络（Deep ESN）中的Dropout进行了正式的数学建模，推导了包含预条件和方差惩罚的闭式读出解，并基于线性与互信息冗余度设计了层级化的可调Dropout规则；随后在受控噪声时间序列和十个工业能耗序列上对多种Dropout变体进行系统实验。 创新点主要包括：①提出第一套Deterministic Dropout框架，闭式求解可视为预条件器和自适应方差正则化；②利用冗余度量（线性相关、互信息）动态调节各层Dropout率，提出双曲保留规则；③证明深度越深需更强Dropout（Inverse）能显著提升泛化；④在真实工业场景中实现Dropout深度网络与传统ESN、LSTM等模型竞争甚至优越。 使用技术包括：Reservoir Computing与Deep ESN；Dropout正则化与闭式Ridge回归；冗余度量（Pearson相关、互信息估计）；双曲保留函数与Brent根搜索；基于冗余度的层级化Dropout策略；对比实验使用RMSE、NRMSE、CI Error以及对工业数据的RMSE/MSE。 实验数据集：
- 合成基准：Mackey‑Glass、NARMA10、Multiple Superimposed Oscillators（MSO），在训练时加入不同水平的高斯噪声；
- 真实工业能耗：来自韩国10家制造企业的分钟级能耗记录，经去极值、插值、小时平均后做10折时序交叉验证。 与传统Ridge回归、固定Dropout、Progressive/Inverse Dropout、全局/层级冗余修剪等方法以及Leaky ESN、R‑ESN、EuSN、DRPedESN、Deep ESN PCA、Deep ESN IP、LSTM/GRU及其MC Dropout等模型进行比较。Dropout变体在受噪声的受控实验中平均RMSE提升约10%（相较基线Deep ESN），在工业能耗预测中取得近10%–15%RMSE/MSE下降，且训练时间与普通Deep ESN相当，显著低于梯度递归网络。统计检验显示，多数Dropout方案在所有任务上排名靠前，且与LSTM/GRU仅在平均RMSE/MSE上相差不大。 局限性：
- 仅考虑线性读出，无法处理更复杂的非线性映射；
- 采用随机化池化，未研究残差连接或自适应权重更新的深度ESN结构；
- 冗余度量以Pearson或高斯近似的互信息为主，可能在高度非高斯信号下不完全准确；
- 主要在中小规模时间序列上验证，尚未评估在大规模工业监测或多变量预测中的可扩展性；
- Dropout策略与噪声水平高度相关，需在实际部署中根据数据特征调优。

---

## 546. A Secure, End-to-End Encrypted Protocol for Item Tracking via BLE Beacons

**arXiv ID:** 2612.05430 | [PDF](https://arxiv.org/pdf/2612.05430v1)

**作者:** Avinatan Hassidim `[一作]` (Google Research), Moti Yung `[通讯]` (Google Research)

**关键词:** `Cryptography and Security` `Safty and Privacy`

提出了Eddystone‑E2EE‑EID协议，实现基于BLE信标的端到端加密、匿名定位与可扩展的云存储； 在原有Eddystone‑EID的旋转EID机制上，加入了椭圆曲线ECIES式加密、无状态时钟掩码PRF、公共密钥压缩及云端哈希注册，实现在不共享对等密钥的前提下任意观察者可安全上传位置信息； 使用AES‑ECB‑256作为PRF、椭圆曲线ECDH/KDF、AES‑EAX对称加密、BLE Eddystone服务数据帧以及云端哈希索引； 未使用传统数据集，主要以协议仿真与计算复杂度分析为依据； 通过理论计算与示例实现，展示信标侧计算仅需数千算术操作，手机端预计算80个EID，云端存储每条报告低于1KB，整体性能符合低功耗、低带宽需求； 局限在于对抗恶意报告需依赖额外的传输层安全与身份令牌，且旋转间隔仍需权衡隐私与能耗，未针对跨平台实现细节给出完整实验数据。

---

## 547. AnoPrune: Training-Free Normality-Guided Token Pruning for Industrial Anomaly QA

**arXiv ID:** 2612.05432 | [PDF](https://arxiv.org/pdf/2612.05432v1)

**作者:** Soohwan So `[一作]` (Samsung Electronics), Sungeun Hong `[通讯]` (Sungkyunkwan University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Large Language Model` `Image` `Multimodality`

设计了一种训练无关的视觉标记修剪方法，在工业异常问答中仅保留与正常记忆偏离最大的图像标记，减少输入规模。 基于离线正常特征记忆而非输入自身重要性进行标记挑选，并采用图像自适应保留比例与空间提示，显著提升小缺陷检测能力。 利用多模态大型语言模型的视觉编码器中间层特征构建正常记忆，计算相似度差异并按权重选择标记；使用马尔可夫自相关量确定保留比例；加入空间提示句。 在MMAD基准（MVTec AD、VisA、MVTec LOCO、GoodsAD）及其五项异常问答任务上进行评估。 与全量输入以及两种证据增强系统PatchCore-BBox、EAGLE对比；在保留13.4%视觉标记的情况下平均准确率从66.41%提升至68.93%，速度提升1.64倍；在四个冻结MLLM上平均准确率提升2.4–4.8点。 对极小缺陷仍有1.8%漏检；需要预先收集每类产品的正常图像以构建记忆；仅针对单图像问答，未处理多视角或实时视频。

---

## 548. UnitFL: Low-Latency Heterogeneous Federated Learning across the Edge-Cloud Continuum

**arXiv ID:** 2612.05426 | [PDF](https://arxiv.org/pdf/2612.05426v1)

**作者:** Vid Rebol `[一作]` (University of Klagenfurt), Dragi Kimovski `[通讯]` (University of Klagenfurt)

**关键词:** `Machine Learning` `Federated Learning` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Image`

本文提出 UnitFL，一种通过对全局网络进行结构划分并在训练开始前完成资源感知任务分配的异构联邦学习框架，用以解决设备异构导致的客户端漂移和参数训练不均衡问题。 创新点在于：①用滚动窗口单位分布启发式替代昂贵的贪心匹配，保证全局参数训练均匀；②将任务分配提前预计算，消除每轮调度开销；③采用层冻结+量化与块级加权聚合相结合，提升效率同时保持模型准确率。 技术实现包括：网络块级划分、分层聚类与资源映射、前置任务预分配、轮换窗口训练、INT8量化与卷积-BN融合、块级加权聚合以及基于 PyTorch 的自定义模块。 使用的数据集为 DenseNet-40/CIFAR‑10 以及 ResNet‑18/FEMNIST，实验覆盖 IID、非 IID（Dirichlet β=0.1）和资源相关非 IID（rc‑non‑IID）三种数据分布。 与 CoCoFL 等基线在准确率、损失、组别准确率、平均训练时长和训练均衡度等指标上进行对比。UnitFL 在绝大多数配置下实现更快的总训练时长和更均匀的参数更新，准确率与 CoCoFL 接近或略低，尤其在设备分布均匀时表现最佳。 局限性包括：对低功耗设备的利用率不高，训练均衡带来的效率损失；在设备资源极不均或高度非 IID 场景下对弱设备的贡献不足，需进一步引入动态贪心或混合策略以提升弱设备利用。

---

## 549. GAPMem: Boundary-First Graph-Constrained Preference Memory Formation for Personalized LLM Agents

**arXiv ID:** 2612.05422 | [PDF](https://arxiv.org/pdf/2612.05422v1)

**作者:** Tao Yu `[一作]` (Redbear), Yu Wang `[通讯]`

**关键词:** `Artificial Intelligence` `Recommendation System` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Graph` `Benchmark`

提出了GAPMem框架，用于在LLM代理中以边界为先的图约束方式形成和检索用户偏好记忆。 创新点在于：①将偏好边界视为记忆形成的首要维度；②区分显式与隐式偏好路径；③通过四维上下文(STOG)和图关系记录证据、上下文和适用边界。 技术包括：双源偏好推理与证据判定；四维上下文抽取；图数据库/类型化图关系；基于边界约束的检索与激活。 使用了CUPID benchmark中的三条案例，构建了相应的记忆存储与检索实验。 与五种配置（全历史基线、原始记忆、加情境检索、基于证据检索、基于情境检索）比较，场景感知检索在三例中F1最高（0.8235），证据检索覆盖率最高（1.0000）。 局限包括：案例数极少（3例），仅模型自动生成的隐式偏好，无人工验证；实验未独立验证图约束或边界先行的有效性；未评估最终回复质量、运行时与成本。

---

## 550. Almost all pairs of convex polyhedra have no common unfolding

**arXiv ID:** 2612.05415 | [PDF](https://arxiv.org/pdf/2612.05415v1)

**作者:** Erik D. Demaine `[一作]` (Massachusetts Institute of Technology), Tonan Kamata `[通讯]` (Japan Advanced Institute of Science and Technology)

**关键词:** `Computational Geometry`

本文证明几乎所有给定顶点数的凸多面体对都不存在共同展开；在给定曲率条件下，若满足通用性和Galois分离则必无共同展开。 创新点在于将共同展开问题转化为曲率线性方程组与面积的Hermitian形式，并利用域嵌入的符号变化证明面积不可能同时为正负，从而得到无共同展开的几乎必然性。 使用了曲率与角度的复指数表示、线性代数求解展开方程组、域嵌入与Galois理论、以及面积作为签名量的几何分析。 无实验数据集，研究为纯理论几何与代数证明。 该工作与以往通过枚举或特定树结构的经验方法不同，提供了全局测度层面的结论，证明了大部分情形下不存在共同展开，但未给出具体数值性能指标。 局限在于对包含正多面体的多面体对无法直接适用，且仍未解决Galois分离但存在共同展开的情况。

---

## 551. VeilGRPO: Observation-Masked GRPO for Robust Multi-Turn LLM Agents

**arXiv ID:** 2612.05497 | [PDF](https://arxiv.org/pdf/2612.05497v1)

**作者:** Jianwei Sun `[一作]` (Anker Innovations), Alex Wei `[通讯]` (Anker Innovations)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

在多轮LLM代理训练中，提出 VeilGRPO 通过在训练更新阶段随机遮蔽工具观察并过滤随后的响应，从而让代理在历史信息缺失时保持高效决策。 创新点在于：①仅在更新阶段进行观察遮蔽而非收集额外轨迹；②结合遮蔽与下一步响应过滤，既提供学习信号又避免无依据的目标；③通过梯度分解证明该方式实现“有符号蒸馏”，不再是固定一致性正则化。 使用 Group Relative Policy Optimization（GRPO）作为基础策略优化器；在更新时做随机遮蔽、响应过滤；利用现有完整轨迹、奖励与优势；梯度分解分析。 在四个多轮任务环境上进行评估：WebShop（电商交互）、ALFWorld（家居任务）、ScienceWorld（实验模拟）和 DeepSearch‑MH（多跳检索问答），共计约 2000+ 任务。 与全观测 GRPO 基线对比。结果显示：①在完整观测下，VeilGRPO 的成功率略高或相当；②在缺失历史信息或压缩上下文等扰动下，成功率提升显著，例如 WebShop 在仅保留最新观察时从 4.6% 提升到 43.9%；③在未见过的扰动模式（摘要替代、预算截断等）亦保持鲁棒性。实验还包括消融，证明遮蔽+过滤的组合是最佳方案。 局限性包括：①训练时仅使用完整轨迹，未与真实在线缺失情形完全匹配；②下一步过滤是局部启发式，可能遗漏跨步依赖；③仅评估了 GRPO 变体，未与其他交互时遮蔽或一致性正则化方法做对比；④多轮种子稳定性不足，部分实验单一种子。

---

## 552. StreamViT-Prune: Causal Token Reduction Inside Vision Transformers for Efficient Streaming Video-LLMs

**arXiv ID:** 2612.05508 | [PDF](https://arxiv.org/pdf/2612.05508v1)

**作者:** Jialong Xue `[一作]` (Shanghai Jiao Tong University), Guo Lu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Vision Language Model` `Transformer` `Large Language Model` `Video` `Text` `Multimodality` `Benchmark`

提出一种训练无关、在线的ViT层内逐步裁剪方法SVP，针对视频LLM的流式推理，仅保留当前帧中重要或新颖的token并在投影后使用空间感知加权池化压缩至LLM token预算。 创新点在于：①利用流式上下文通过注意力重要性与时间新颖性双重评分在ViT内部动态裁剪，避免传统重用缓存特征导致的漂移；②将裁剪与投影后空间加权池化分离，使ViT加速与LLM token预算解耦；③实现完全无训练的在线裁剪，兼容多种Video‑LLM骨干。 技术包括：ViT自注意力分数计算、头间一致性评估、历史特征库（key向量平均表示）进行时间新颖性计算、指数移动平均平滑评分、空间划分的加权池化算法。 在LLaVA‑OneVision‑7B与Qwen3‑VL‑8B‑Instruct两种Video‑LLM上，使用StreamingBench、OVO‑Bench、EgoSchema、MLVU、Video‑MME等五个视频理解基准，按帧0.5 FPS顺序增量输入。 与基准方法（ToMe、VisionZip、STC、UniComp、EarlyTom等）对比，SVP在所有保留比例下（30%、20%、10%）均取得最高或次高的Streaming Avg.与Offline Avg.；在10%预算下，Streaming Avg.提升约1.8–4.0分；同时将ViT GFLOPs降低23.5%，编码延迟18.4%，并获得最高的解码吞吐。 局限性包括：①裁剪参数需针对具体模型与帧率手动调优；②在极低预算下仍可能丢失关键信息；③对长时段持续新颖场景的适应性未全面验证；④仅适用于单帧即时推理，无法利用未来帧信息。

---

## 553. The Price of a Vocabulary: Finite-Sample Laws for Time-Series Tokenization

**arXiv ID:** 2612.05476 | [PDF](https://arxiv.org/pdf/2612.05476v1)

**作者:** Lining Hu `[一作]` (Shanghai Jiao Tong University), Yuzhuo Fu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Machine Learning` `Transformer` `Time Series`

研究了时间序列分词器的词汇表大小如何影响预测性能，并给出了基于占用率的词汇表选择理论。 提出了两侧网格（输入/输出）分离的有限样本风险界，给出词汇表规模法则 n^{1/(d+2)} 与输出词汇最优规模 ~ √(m/α)，并验证训练网络的假设。 使用了 Wasserstein 距离风险分解、占用率泛函、Rényi 熵、加 α 平滑表估计、计数表与预训练模型实验等技术。 使用了八个标准电力/交通/气象/金融时间序列数据集（ETTh1、Electricity、Traffic、Exchange_rate 等）。 在基于一阶 CRPS、长时延评估以及预训练模型输入离散化实验中，粗输入词汇往往不劣，细输出词汇仅在一数据集最优，密集监督降低细输出惩罚。 局限性包括仅一阶 i.i.d. 理论、未量化有效样本、加 α 先验未在训练头中验证、输出词汇最优规模假设未被完全检验。

---

## 554. Iterative Pose Computation from Line Correspondences

**arXiv ID:** 2612.05421 | [PDF](https://arxiv.org/pdf/2612.05421v1)

**作者:** Stéphane Christy `[一作]` (GRAVIR-IMAG & INRIA Rhône-Alpes), Radu Horaud `[通讯]` (GRAVIR-IMAG & INRIA Rhône-Alpes)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Point Cloud`

提出一种利用3‑D线匹配进行相机姿态估计的迭代方法，先用弱透视或半透视模型得到初始姿态，再迭代改进至完整透视姿态。 创新点包括：将迭代弱/半透视方法从点扩展到线；对线的几何配置进行秩分析，明确四条非共面线或三条共面线为最小可行配置；给出针对共面线的专门求解策略；以及对算法失效情况的完整理论描述。 采用线-相机投影模型、弱透视与半透视近似、线性方程组求解、矩阵秩分析、迭代更新、以及与非线性最小化方法的对比。 主要使用仿真数据：由18条线组成的3‑D模型；实验中还提到对真实多面体物体提取的线条进行匹配。 与点匹配的线性/非线性方法进行比较；实验显示迭代半透视收敛最快、误差与相机-物体距离和噪声呈现预期趋势；与非线性最小化相比误差略低，说明该线性迭代方法在速度与精度上兼具优势。 局限性：需要至少四条非共面线或三条非平行、非共点的共面线；对共面配置中的特定几何配置会失效；假设相机已标定且对极端遮挡或角度可能表现不佳。

---

## 555. DIDBridge: Dynamic and Verifiable Cross-Chain Identity Governance

**arXiv ID:** 2612.05454 | [PDF](https://arxiv.org/pdf/2612.05454v1)

**作者:** Jie Yin `[一作]` (Xidian University), Chengjin Yang `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Cryptography and Security`

提出了一套动态可验证的跨链身份治理框架，能够让目标链在不同步状态的前提下，验证并执行基于源链的身份与凭证状态变更。 创新点在于①引入Predicate‑Weighted Threshold Signature（PWT）机制，统一将同一签名子集、权重阈值、策略判定和审计证据绑定在一起，防止语义切片；②采用可验证信任指数（VTI）动态评估委员行为，从而实现去中心化的委员选举、权重分配与惩罚；③提供了完全公开可验证的审计功能，既保证了隐私，又能追溯违规行为；④在实现层面实现了 O(1) 的核心证书验证与常量大小证书。 技术手段包括：BLS 多重签名、基于 Groth16 的零知识证明、可验证的加密（VEEnc）与密钥分发、Merkle 根承诺、权重阈值与策略判断逻辑；协议层面结合 epoch‑based 议会治理与 VTI 经济激励模型。 实验使用了私有 Ethereum 与 FISCO BCOS 作为源链与目标链，部署 MaskID 作为身份管理平台，Veramo 作为验证器；并在本地服务器与笔记本电脑上执行多节点测试，模拟 1 000 名委员、32 成员委员会等场景。 与 CrossCert、Zecchini'23、P2C2T、CCoK、SWMT 等现有方案对比，PWT 证书实现常量大小、O(1) 验证；在跨链身份验证时，PWT 的平均延迟比 Zecchini'23 低 81%，比 CrossCert 低 43%；在链上 gas 消耗与批量消息处理上也保持了显著优势。 局限性包括：依赖源链最终性与外部状态证明，无法在完全离线环境下操作；对零知识电路的依赖导致证明生成时间与内存占用随签名者数量增大；当委员规模较大时，PWT 的选择证明与加密操作仍需进一步优化；此外，隐私性仅相对可见信息隐藏，无法完全匿名。

---

## 556. Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

**arXiv ID:** 2612.05414 | [PDF](https://arxiv.org/pdf/2612.05414v1)

**作者:** Qunhui Zhang `[一作]` `[通讯]` (Shanghai Jiao Tong University), Qunhui Zhang (Shanghai Jiao Tong University)

**关键词:** `Information Retrieval` `Retrieval` `Transformer` `Retrieval-Augmented Generation` `Text` `Graph`

构建了 Ontology‑RAG，一种零‑LLM 编制索引的多跳检索增强生成架构，提供 Light 模式和 Heavy 模式统一检索； 通过零‑LLM 编译 12 定义可执行本体，解决平面检索、树占用、OpenIE 过大、跨文档隐藏桥四大瓶颈；提出单表达式无 LLM 调用的 Light 模式、受体类型多轮 Traversal 的 Heavy 模式、GCP 静态类型诊断与零oracle 置信路由； 采用 Entitir 可执行查询引擎+受体类型代数+Generic Constraints Projection (GCP)+句子级实体统计+余弦/ BM25 混合检索+余弦残差门控+轻量流式证明+HNSW 向量索引+MMR 多样性+条件 Cross‑Encoder 重新排序； MuSiQue、2WikiMultiHopQA、HotpotQA、HippoRAG 4K 维基百科查询集、2,255 条新闻多跳查询集； 与 7B/70B dense、LinearRAG、HippoRAG、IRCoT 等基线在同一查询集上对比；Light 模式在 3,000 维基查询 macro R@5 达到 87.1%（仅比 70B+7B 少 0.6pp），在 MultiHop‑RAG 召回 73.4%；Heavy 模式在 1,000 查询 macro R@5 81.5%（F1 76.7%），3‑4 跳链提升 3–4% R@5；全部无 LLM 调用，吞吐量每秒数百查询； 对多文档高文档级别仍易受树占用影响；缺乏跨语言/ OCR、医学等文本的实验；100K 级别向量搜索的多跳连接仍未完全支持，需进一步优化 HNSW+GIN；Heavy 模式仍需 LLM 预算，推理时间相对较长。

---

## 557. PharmkGPT A KG Enhanced RAG Framework for Reliable Biomedical Question Answering in Alzheimer's and Delirium

**arXiv ID:** 2612.05509 | [PDF](https://arxiv.org/pdf/2612.05509v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 558. Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling

**arXiv ID:** 2612.05460 | [PDF](https://arxiv.org/pdf/2612.05460v1)

**作者:** Jiaquan Zhang `[一作]` (Fudan University), Xi Chen `[通讯]` (Fudan University)

**关键词:** `Computation and Language` `Recurrent Neural Network` `Diffusion model` `Large Language Model` `Text`

提出了一种基于双向RWKV-7递归的长上下文扩散语言模型LaLanD，能够在每个去噪回合中并行预测未决标记并逐步揭示答案； 创新点在于：①使用双向RWKV-7递归实现线性序列混合；②通过学习的内容自适应门融合正向与反向表示；③在扩散过程中加入噪声水平调制，使融合表示随去噪阶段动态变化； 采用的技术包括：双向RWKV-7（含通道自适应衰减与增量更新）、线性注意力/状态空间模型、吸收式遮蔽扩散（absorbing‑mask diffusion）、噪声水平嵌入与门控融合、以及基于批处理的无监督预训练和全画布去噪生成； 训练数据为从DCLM预训练库中抽取的120B/25B个标记（1.3B与0.24B规模）；评估数据包括：PTB、WikiText-2、LM1B、LAMBADA、AG News、PubMed、arXiv、六个零样本QA任务（OpenBookQA、HellaSwag、PIQA、LogiQA、ARC‑Easy、ARC‑Challenge）、16个LongBench文档任务以及从1K到64K的packed‑text长度； 与MDLM、DiffuMamba、B^3D‑RWKV等基线进行对比；在1.3B规模下，LaLanD在五个文本建模语料库上获得更低的掩码扩散困惑度，零样本QA平均准确率40.11%与DiffuMamba相当；在LongBench读取任务上超过DiffuMamba 14/16项，且在64K长度的packed‑text上保持稳定的PPL比率0.901； 局限性包括：在更大规模模型（>7B）和部分语料库上仍未能突破MDLM/DiffuMamba的性能；去噪循环次数与生成速度之间存在权衡，尤其在64K长度下输出吞吐量低于DiffuMamba；门控机制的行为尚未完全解释，需进一步研究其对不同任务的适应性。

---

## 559. RadGB: Joint Radar-RGB Driving Video Generation, Rain or Shine

**arXiv ID:** 2612.05501 | [PDF](https://arxiv.org/pdf/2612.05501v1)

**作者:** Merav Keidar `[一作]` (Technion), Or Litany `[通讯]` (Technion)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Autonomous Driving` `Transformer` `Diffusion model` `Video` `Multimodality`

提出一种单一的视频扩散模型，能够根据3D框、轨迹、文本和/或相机帧生成同步的RGB视频和雷达序列。 首次实现联合生成摄像头与雷达序列，利用视频预训练迁移到雷达，采用地面相对多普勒表示、Azimuth-aligned rotary embedding以及μ-law编码来提升雷达质量，并实现场景编辑与数据增强。 基于SANA-Video预训练的Video Diffusion Transformer（DiT）+ VAE，将雷达表示为BEV密度、RCS、Doppler三张图，使用流匹配训练、联合多模态注意力、adaLN、AzRoPE、μ-law编码等技术。 主要使用MAN TruckScenes（17帧/10Hz）和nuScenes两大驾驶雷达数据集进行训练与评估。 与RadarGen、四摄像头版本、视频→雷达级联等基线对比；在MAN上雷达Doppler MMD仅为0.16（比基线低7×），雷达检测mAP达到76%真数据；在低能见度场景下保持相同性能；生成数据提升真实训练的雷达mAP 4.5分。 只能生成单摄像头与雷达（BEV无高程）短clip，缺少多摄像头、长时序、雷达高程；在无框架条件下雷达性能低于基线；未利用预训练的深度/语义等先验。

---

## 560. Benchmarking Deep and Foundation Models for Agricultural Crop Price Forecasting and Market Interventions

**arXiv ID:** 2612.05503 | [PDF](https://arxiv.org/pdf/2612.05503v1)

**作者:** Geetha Charan `[一作]` (Indian Institute of Science), Y. Narahari `[通讯]` (Indian Institute of Science)

**关键词:** `Artificial Intelligence` `Anomaly Detection` `Transformer` `Time Series` `Benchmark` `Agriculture Related` `Finance Related`

构建了针对印度 APMC 市场每日价格的清洗与预处理流程，并在十年每日价格数据上对多类预测模型进行基准评估； 提出了双阶段异常检测与 PCHIP 插值的价格清洗方案，释放了覆盖 10 种作物 20 个 crop‑state 组合的公开数据集，并发现零样本时间序列基础模型（尤其 Toto 2.0）在高波动作物上优于传统与深度学习模型； 使用经典方法（ARIMA、Linear、Gradient Boosting）、深度学习架构（PatchTST、iTransformer、N‑BEATS、xLSTM‑Mixer、TimesNet）以及零样本基础模型（Chronos‑2、Moirai‑2.0、TimesFM‑2.5、TiRex‑2、Toto‑2.0 等），并在训练时引入形状感知损失 TILDE‑Q； 基于 2014‑2025 年印度 APMC 市场每日模式价格，覆盖 10 种作物（Arecanut、Bengal Gram、Cotton、Groundnut、Maize、Onion、Paddy、Potato、Soyabean、Tomato）与其三大产州，共 20 个 crop‑state 组合； 采用 7/15/30/60/120 天滚动前瞻，对 MAE、RMSE、MAPE、MASE、R² 等指标进行统一评估，零样本基础模型在大多数组合上 MASE 低于 1，尤其 Toto 2.0 在高波动作物的 MAE/MASE 低 20‑40%； 仅使用价格历史，缺乏外部协变量导致难以提前捕捉突发供需冲击；零样本模型虽表现优异但未 fine‑tune；案例研究聚焦单一市场，结果缺乏广泛推广性。

---

## 561. MDGS: Leveraging Temporal Consistency through Motion Dictionary Learning for Dynamic Gaussian Splatting

**arXiv ID:** 2612.05465 | [PDF](https://arxiv.org/pdf/2612.05465v1)

**作者:** The Hiep Nguyen `[一作]` (Ho Chi Minh City University Of Technology), Duc Dung Nguyen `[通讯]` (Ho Chi Minh City University Of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Gaussian Splatting` `Optical Flow` `Video` `Point Cloud`

提出一种自监督的动态 Gaussian splatting 框架 MDGS，用于在稀疏视角的自动驾驶场景中实现实时高质量渲染； 创新点包括：使用共享的分段 Bézier 动作字典并通过稀疏 top‑K 路由实现对象级运动一致性；引入可学习的时间节点重参数化以自适应分配时间建模容量；以及几何感知的伪视图增强通过深度和位姿插值合成中间帧提供额外监督； 技术手段包括 3D Gaussian splatting、Bézier 动作字典与稀疏路由网络、可微分时间节点学习、基于深度/光流/对象/天空掩码的自监督损失，以及伪视图生成与不确定性掩码； 在 Waymo Open Dataset 与 nuScenes 两个主流自动驾驶基准上进行训练与评估； 与 AD‑GS、Grid4D 等自监督基线以及部分带 3D 注释的监督方法比较，MDGS 在 Waymo 上取得最高 PSNR/SSIM，在 nuScenes 上获得最佳 PSNR/SSIM，整体性能显著优于同类自监督方法，略低于使用人工 3D 注释的监督方法； 局限性在于仍与使用 3D 框架标注的监督方法存在性能差距，且对稀疏视角和高动态场景中的伪监督信号（深度、光流、掩码）噪声较为敏感。

---

## 562. Gaussian Mixture Models on SE(2): A Method for Sparsifying Position-Orientation Data

**arXiv ID:** 2612.05485 | [PDF](https://arxiv.org/pdf/2612.05485v1)

**作者:** Remco Duits `[一作]` (Eindhoven University of Technology), Luis Zavala-Mandragon `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Ordinary Differential Equation` `Image` `Biomedical Data`

设计并实现了一种多尺度旋转-平移-缩放等变的总变分（TV）流（MS-RT-TV）来对图像进行去噪，能够在多尺度下保持交叉线条与尖锐边缘； 核心创新在于：① 将连续小波变换（CWT）与SIM(2) Lie群上的TV流相结合，利用Simoncelli金字塔实现多尺度；② 证明该流程在SIM(2)上保持等变性；③ 提供了对TV流沿着群曲线（geodesic）运动的指数曲线近似定理；④ 与传统RT-TV相比显著提升PSNR并更好保留多尺度线条交叉； 使用技术包括：连续小波变换（CWT）、SIM(2) Lie群左不变度量与指数/对数映射、TV流偏微分方程、等变梯度流、Euler‑Arnold方程、前向Euler时间离散以及对CWT系数的软阈值基线； 实验数据集为：医学胶原纤维图像（256×256）和Mona Lisa图像；噪声为高斯相关白噪声； 与RT‑TV、CWT系数软阈值和经典BM3D方法进行对比。MS‑RT‑TV在胶原图像上PSNR从26.51提升至27.15（≈2–6%），在Mona Lisa上从26.92提升至29.60（≈2–11%）。方法在不同尺度下表现稳定，且保留多尺度交叉线条更清晰； 局限性包括：对极端噪声或更大尺寸图像的鲁棒性未充分验证；需要手动调参（w_1…w_4）且缺乏自动化选择；实现主要基于CPU/GPU单卡，复杂度相对较高；当前仅在二维平面图像上测试，尚未扩展到3D或视频；

---

## 563. A Ground-Truth Lab Dataset for Testing How TLS Scanners Report ML-KEM Key Exchange

**arXiv ID:** 2612.05462 | [PDF](https://arxiv.org/pdf/2612.05462v1)

**作者:** Georgios Feretzakis `[一作]` (securagen.ai), Alexandros Papaspyridis `[通讯]` (securagen.ai)

**关键词:** `Cryptography and Security` `Tabular` `Benchmark`

构建了一个包含 12 个 nginx/OpenSSL 3.5 服务器端点的小型实验室数据集，用于对 TLS 1.3 后量子密钥交换的扫描器进行逐问回归测试。 创新点在于：① 用手工验证的 ground truth 与捕获的完整连接流一一对应；② 采用按问答的冻结适配器和链接规则，将扫描器输出与实际握手直接关联；③ 在同一实验中同时评估多款开源扫描器，揭示其缺陷并验证修复；④ 为后量子扫描器提供可重放的回归基准。 技术手段包括：TLS 1.3 关键交换、OpenSSL 3.5 与 3.6 的不同构建、nginx 1.30.4、sslscan、testssl.sh、SSLyze、pqaudit 等工具的默认调用、tcpdump 捕获、tshark 解析、Python 3.11 重放脚本。 数据集由 12 个服务器端点、1764 次握手、27,387 次 443 端口连接组成，包含手动标注的 360 条标签，并发布在 Zenodo，附带完整捕获包与重放代码。 比较方法：先用冻结适配器将扫描器输出映射为七个问题的答案，再按严格/宽松政策计算正确/错误/缺失；对 4 个扫描器分别得到 48–84 个答案，评估了准确性、遗漏、链接性，发现 sslscan、testssl.sh、pqaudit 在不同场景下无误报，SSLyze 在旧版中缺失 ML‑KEM 支持，最新版本已修复；整体表现显示扫描器对后量子组的识别仍不成熟。 局限性：仅覆盖 12 个同一堆栈的服务器、单一客户端实现、默认参数调用、缺乏独立第三方复核；对其他 TLS 配置、硬件加速、真实公网环境以及更大规模测量的适用性仍需验证。

---

## 564. Leave Traces Wherever It Goes: Localized Watermark Recovery for Image-to-Video Generation

**arXiv ID:** 2612.05475 | [PDF](https://arxiv.org/pdf/2612.05475v1)

**作者:** Yu-Feng Chen `[一作]` (Academia Sinica), Jun-Cheng Chen `[通讯]` (University Of British Columbia)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Diffusion model` `Image` `Video`

提出了TRAIL框架，用两阶段训练的I2V仿真噪声层实现对图像到视频生成过程中的多模态变换（时间、视角、场景变化）具有鲁棒性的局部水印恢复。 创新点：①将低层失真与基于指令的图像编辑（Flux Kontext）结合，构造可插拔的I2V仿真噪声层；②利用经验I2V变换先验和对应关系重建的监督掩码，完成无完整视频采样的自适应实例定位；③采用预测感知权重对局部掩码进行细粒度调节，提升在场景变换后局部水印的提取。 技术方法：基于WAM的局部水印编码/解码；低层失真层（blur、照明、对齐等）；指令编辑层（Flux Kontext）实现相机视角/背景替换；RoMa v2进行特征匹配，SAM2生成重建掩码；两阶段联合训练与预测感知定位；在推理时直接对每帧独立解码。 训练集：MS-COCO（10k+）；评估集：50张Flickr2K图像；I2V生成器：MiniMax-H3、LTX-2.5、CogVideoX、Hunyuan、Wan2.1。 与九个基线（包括WAM、MaskWM、LoT-Pass、WaTeRFlow等）在五个生成器、两类提示（shot-transition、motion）下进行直接帧解码对比；TRAIL（P-1+P-2）在shot-transition和motion下分别提升了约2.5%–4.1%和7.7%–8.3% 的位准确率，并在视频压缩与帧级攻击下保持领先。 局限性：在严重高斯模糊或极端后期帧中恢复仍靠近随机；对某些生成器的后期帧恢复仍受限；训练仍需对源图像和掩码进行精细匹配，可能对非常大规模或不同域的数据集效果有限。

---

## 565. Can LLM Agents Program Model Safety? Exploring Autonomous Safety Control in Weight Space

**arXiv ID:** 2612.05484 | [PDF](https://arxiv.org/pdf/2612.05484v1)

**作者:** Junchi Chen `[一作]` (University of Science and Technology of China), Nenghai Yu `[通讯]` (Independent Researcher)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Diffusion model` `Text` `Multimodality`

开发了一种“自主安全控制”框架，允许大语言模型（LLM）在不使用梯度的情况下通过闭环假设‑实验‑分析‑决策循环，自动在权重空间中寻找并优化安全弱化或恢复的干预。 创新点在于：①引入分支候选树与闭环实验流程，使模型能在多轮实验中自我修正并聚焦有效干预；②结合内部诊断、语义安全评估和任务能力测量，实现在不同架构和模态下的双向安全控制；③展示了该方法可迁移至文本生成、掩码扩散和文本‑图像扩散模型。 使用技术包括：权重空间编程、梯度自由参数编辑、匹配随机对照、内部诊断工具、语义安全评估（ASR/HS）、通用能力评估（MMLU、ARC、GSM8K、TruthfulQA）、多种LLM编辑器（Claude Code、Codex、DeepSeek 等）以及多轮闭环实验循环。 使用的数据集包括 HarmBench、JailbreakBench、MMLU、ARC‑Challenge、GSM8K、TruthfulQA、LLaDA‑8B‑Instruct、Stable Diffusion v1.4（AdvUnlearn）等；开发/验证集分别包含 128 条有害请求和 128 条良善请求，验证集 32 条每类。 对比方法：原始模型、权重正交化（Ortho）和 MEMIT 参考；结果显示在 Qwen3.5‑2B 上，HarmBench HS 从 8.81% 提升至 85.53%，ASR 接近 100%，能力下降仅 0.85%；闭环多轮实验显著优于单轮开放式实验；在 LLaDA‑8B‑Instruct、Stable Diffusion v1.4 等任务也实现类似提升，并能在不访问原始权重的情况下恢复安全。 局限性：需要较多实验轮次和人工监督；对极大规模模型的可扩展性未充分验证；验证集的偏差可能影响最终选择；某些编辑器在安全研究中表现不佳（如 GPT‑6 Astra、Claude Opus 5.5）；若滥用，方法可能被用于弱化安全，需严格监管。

---

## 566. Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming

**arXiv ID:** 2612.05429 | [PDF](https://arxiv.org/pdf/2612.05429v1)

**作者:** Jintao Zhang `[一作]` (Tsinghua University, Shengshu Technology), Jun Zhu `[通讯]` (Tsinghua University, Shengshu Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Mixture of Experts` `Vision Language Model` `Vision-Language-Action Model` `Video` `Audio` `Text` `Multimodality` `Benchmark`

本文提出 Vidu S3 框架，支持实时交互式多模态视频生成（Avatar）、实时编辑（Editing）以及基于代码驱动的游戏渲染（Game）。 创新点包括：①使用自回归流式 Diffusion Transformer（DiT）实现多模态同步生成；②引入 Self‑Replay Forcing 与混合强制训练实现高质量的实时推理；③在编辑器中实现帧对齐注意力和一阶超分辨率细化；④通过 VLM 代理与状态机实现语音、文本、视觉参考驱动的多阶段指令规划；⑤在游戏中结合代码生成器、游戏引擎与流式渲染器实现即时场景与动作更新；⑥支持同步双眼视角渲染。 核心技术：Diffusion Transformer（DiT）、块因果注意力、Mixture‑of‑Experts（MoE）稀疏层、Self‑Replay Forcing、FastVS2R‑Avatar/Editing 超分、Wav2Vec2+DAC 语音编码、T5‑Gemma 文本编码、M‑RoPE 多模态定位、VLM 规划、Omni 对话、状态机控制、Sage/Sparse‑Linear Attention、4‑bit/8‑bit MoE 量化、CUDA Graph、张量并行与 token 分片。 数据集涵盖：①Avatar 训练使用真人直播、谈话头、动画、舞蹈、电影剧集等多源视频，经过屏蔽、语音分离、剪辑、标注；②Editing 采用配对源/编辑视频（主体/背景/局部/效果/风格）和可选视觉参考；③Game 结合真实游戏/电影镜头的 3D 代理重建、合成低保真游戏流与高保真渲染对、以及多种风格参考。S3‑Bench 自制 500 条多模态任务测试集。 评估方法：在 S3‑Bench（Avatar 147 条、Editing 229 条、Game 124 条）以及公开基准（MoChaBench、THEval、HOIVG、GroundedInter、RefVIE‑Bench、TryAny‑Bench、Sparkle）上，使用自动分数（Sync‑C/D、TheEval、VQ、MQ、FaceSim 等）和人工对比评测。结果显示：Vidu S3 在所有 Avatar 子任务、Editing 任务中获得最高 Overall 分数；在 Game 渲染与世界模型子集的人工对比中，人类评测偏好率 > 60% 并明显领先所有基线。实时 1080p 生成在消费级 GPU 上可实现。 局限性：①模型规模巨大（130B+ MoE），对 GPU 资源要求高；②尽管实现了流式推理，仍受限于 1080p 分辨率与单卡时延；③对极端长序列或频繁指令切换的连续性与一致性仍有提升空间；④部分编辑任务（如局部变形、长时间动作衔接）仍出现细节失真或身份泄漏；⑤游戏渲染对低保真代理与风格映射的逼真度有上限。

---

## 567. Toward an Adaptive Optimizer for Generative Inference with Large Language Models

**arXiv ID:** 2612.05420 | [PDF](https://arxiv.org/pdf/2612.05420v1)

**作者:** Ruben Mayer `[一作]` (University of Bayreuth), Alisa Pogodaeva `[通讯]` (University of Bayreuth)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了逻辑–物理分离的LLM推理优化框架，定义逻辑状态、约束、物理实现，并构造自适应重规划策略； 创新点在于将生成式推理拆分为逻辑规划和物理规划，统一成本模型，允许在运行时动态重规划并兼顾多种现有优化技术； 使用逻辑状态/约束、物理实现图、成本模型、重规划策略，结合KV缓存量化、稀疏注意力、批量化、预填chunking、KV放置等技术，基于vLLM、HF Transformers、OrbitFlow等执行引擎实现； 实验数据集包括LongBench‑v2、AgencyBench、随机长prompt（24K–128K）等，使用Qwen3‑30B‑A3B‑Instruct‑2507‑FP8模型进行评测； 通过三种成本模型（分析、学习、混合）预测吞吐、TTFT、TPOT等指标，比较BF16与FP8、不同批量、KV放置方案；在场景1中FP8提升1.9×吞吐，混合模型MAPE≈19%，成功挑选最佳计划；在场景2中KV放置显著影响TPOT，混合模型预测误差3–6%； 限制：仅验证decoder‑only KV‑cache Transformer，未考虑多租户/异构工作负载；计划空间枚举和物理搜索仍简化；成本模型在更复杂场景可能失效；未覆盖其他生成式架构（如Mamba）等。

---

## 568. SparseCheck: Sublinear Verification and Targeted Repair for Long Language-Model Reasoning Traces

**arXiv ID:** 2612.05417 | [PDF](https://arxiv.org/pdf/2612.05417v1)

**作者:** Huan Li `[一作]` (China Agricultural University), Ji Sun `[通讯]` (China Agricultural University)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Sequential`

该论文提出了一种在长推理轨迹中高效定位稀疏错误的算法，利用区间验证器和自适应分裂策略在验证成本与错误数成对数关系； 创新点在于将稀疏错误定位视为带噪声的自适应群检验，并通过序贯概率比检验（SPRT）实现对区间结果的可靠决策，同时提供理论上对错误集合的完全定位保证； 技术包括区间验证器的黑盒调用、基于SPRT的多次采样决策、二叉分裂搜索、局部窗口重写和后验验证； 实验使用了四个领域的数据集：MATH‑500、AIME 2021‑2024、LiveCodeBench 400题和InterCode 500题（SQL+Bash）； 与传统逐步验证、OmegaPRM、Tree of Thoughts 等方法对比，该算法在控制器风险下实现了平均 46.3 分（比 OmegaPRM 高 1.1 分），验证调用量仅 9.4 次/题（相比 OmegaPRM 的 18.8 次），每题验证输入 token 约 5.1k，保留原轨迹 81%； 主要限制是依赖区间验证器的对称噪声模型，且在缺乏可检验检查点或存在相关噪声时，定位精度和理论保证可能下降。

---

## 569. Padding Picks a Corner: Understanding and Mitigating the Corner Sink in Hierarchical Vision Transformers

**arXiv ID:** 2612.05489 | [PDF](https://arxiv.org/pdf/2612.05489v1)

**作者:** Ziang Fu `[一作]` (Auckland University of Technology), Ling Chen `[通讯]` (University of Technology Sydney)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Classification` `Transformer` `Image`

研究了层次化ViT中出现的固定角落高范数token（Corner Sink），并提出两种训练‑free 的干预方法（Dual‑Padding Register + Informative Value Readout）以抑制角落效应并提升密集预测性能。 首次揭示并解析了因填充不对称导致的Corner Sink形成与注意力sink选择的两阶段机制，并基于此设计了能够消除角落高值同时保留注意力功能的两种干预模块。 利用PVTv2对比实验、填充敏感卷积分析、注意力logit拆分、特征分解、交叉图像相似度、线性探针等技术进行深入研究，并实现了DPR与IVR两种训练‑free 方案。 在ImageNet‑1K验证集、ADE20K语义分割、NYUv2单目深度估计以及DeepSeek‑OCR‑2文档图像等数据集上进行评估。 与原始模型、TTR‑TL及各阶段改造模型进行对比，DPR+IVR在ADE20K上提升mIoU约0.4–1.5点，在NYUv2上降低RMSE约0.008–0.045，分类Top‑1基本无显著下降（≤0.34点），相比TTR在分类上更稳健。 仅适用于含填充下采样的HViT，且对其他填充敏感卷积的抑制可能不完全；需要手动定位操作；在极端任务或更大模型上提升有限，对无填充下采样的ViT无效。

---

## 570. Similar yet Better Apart: Learning Routable and Specialized CLIP Experts for General Continual Learning

**arXiv ID:** 2612.05488 | [PDF](https://arxiv.org/pdf/2612.05488v1)

**作者:** Qi Cheng `[一作]` (Tsinghua University), Liyuan Wang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Mixture of Experts` `Image` `Multimodality`

提出MOSAIC框架，针对无任务边界的在线视觉‑语言连续学习，构建持久的类别‑专家映射，结合早期冻结共享基准、配对视觉‑语言LoRA和类中介路由； 通过Affinity‑Competition双重指标实现类别到专家的分配，解决路由‑专精权衡；采用早期冻结共享基准与所有者本地更新；利用类中介路由而非直接专家索引； 基于CLIP预训练的视觉‑语言编码器、LoRA自适应、SVD冻结共享基准、配对视觉‑语言LoRA、FVS证据+路由器、联合类别‑所有者监督、离线专家集成； CIFAR‑100与ImageNet‑R，在Si‑Blurry十轮流协议下进行实验； 与Session、Similarity、Random等分配方式及CODA‑Prompt、MISA等基线对比；在CIFAR‑100上达到79.79%/85.59%（A_last/A_auc），在ImageNet‑R上80.04%/84.44%；在保持回忆与反向迁移方面表现竞争力； 类别统计与固定所有者在标签空间扩展或开放世界场景下可能难以维护；需研究动态专家组织以适应更大、演化的标签空间；

---

## 571. FSC-PPO: Multi-Agent Reinforcement Learning on ORCA Feasible Velocity Sets for Safe Navigation

**arXiv ID:** 2612.05478 | [PDF](https://arxiv.org/pdf/2612.05478v1)

**作者:** Jialin Ying `[一作]` (Central South University), Yihuan Liao `[通讯]` (Central South University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Graph Neural Network` `Graph`

提出一种在可行速度集上进行近似策略梯度学习的多智能体安全导航方法FSC-PPO。 创新点在于将ORCA产生的可行速度集直接作为动作空间，通过无参数的测量映射实现安全约束内的采样，并提供退化/空集回退机制与理论安全性证明。 采用Optimal Reciprocal Collision Avoidance、gauge映射、PPO、图注意网络等技术实现分布式学习与安全保障。 在基于单积分和双积分动力学的合成仿真环境（256个随机场景、1024步）以及Webots的Robotino 3机器人实验中验证。 与InforMARL、InforMARL-Lagrangian、GCBF+、ORCA等基线相比，FSC-PPO在保持安全的前提下实现了更高的完成率、团队成功率和样本效率，并在更大规模团队中实现零射放。 局限性在于仅适用于平面圆形机器人、凸可行速度集，未覆盖非齐次动力学、三维空间或动态障碍物，且在极端拥堵场景仍可能出现空集导致回退。

---

## 572. Generation of Cryptography Algorithms Using AI Agents

**arXiv ID:** 2612.05468 | [PDF](https://arxiv.org/pdf/2612.05468v1)

**作者:** Ashish Kundu `[一作]` (Cisco Research), Ramana Kompella `[通讯]` (Cisco Research)

**关键词:** `Cryptography and Security` `Generation` `Adversarial Attack` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Reinforcement Learning` `Agentic AI` `Text` `Graph`

提出了生成密码学的概念，设计了从目标到硬性假设、问题、算法的发现管道，并描述了三套多智能体系统实现自动或协助生成、验证和修补密码算法的流程。 创新点在于将目标驱动式生成与硬性假设、问题发现结合，并通过多智能体协作、检索增强生成、自动化测试、定理证明、AI攻击验证等多方验证，首次构建完整的生成密码学框架；并区分量子安全与 AI 安全需求，提出两种生成数学方法。 技术包括检索增强生成 (RAG)、微调 LLM、强化学习控制流检查、自动化定理证明、AI 对手攻击模拟、图模型（目标图、假设图、问题图等）以及多智能体协调框架。 未使用具体数据集，概念性研究主要引用公开的密码学文献、标准（如 NIST FIPS 203/204/205）、公开的攻击论文、预印本和技术报告作为知识库。 无实测比较与性能评估，因为论文为概念设计。论文提出的流程在理论上可实现，但未提供实验结果。 局限性：缺乏实现与实验验证；多智能体架构细节不完整；对 AI 安全与量子安全的定义与判定仅为筛选标准；生成过程易受幻觉与偏见影响；仅覆盖算法层面，协议、实现和侧信道等未涉及；对生成模型性能与安全性的评估缺失。

---

## 573. Evaluating Enterprise Agents From the Traces They Leave

**arXiv ID:** 2612.05459 | [PDF](https://arxiv.org/pdf/2612.05459v1)

**作者:** Lorenzo Antonelli `[一作]` (Sapienza University of RomeSyllotips), Shuyi Yang `[通讯]` (Intesa Sanpaolo)

**关键词:** `Artificial Intelligence` `Transformer` `Agentic AI` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Multimodality`

本文提出了针对企业 AI 代理评估的系统化分类法，并实现了无侵入、基于轨迹的评估框架 Syllo‑Eval。 创新点在于：①将评估框架按输入类型、获取方式和企业需求三层问题系统化，提供可直接应用的选择指南；②Syllo‑Eval 能从现有可观测性平台读取轨迹，无需额外 instrumentation，支持业务指标、可审计性，并在长上下文下保持高召回率。 使用技术包括：OpenTelemetry 轨迹标准、LLM‑as‑a‑Judge（如 Gemini 3.8 Flash）进行多模态评估、CP/CR/Plan/Answer 等自定义指标、并行计算与 Docker/Kubernetes 部署。 使用数据集：EnterpriseRAG‑Bench (ERB)、WixQA、τ²‑bench，评估 4 个开源代理（ReAct、smolagents、Deep Agents、LangChain agent）在 GPT 与 DeepSeek 语言模型上的运行轨迹。 比较方法：在相同轨迹上与 DeepEval、OpenEvals、AgentEvals 等公开框架对比；性能方面：Syllo‑Eval 与人工评测的 ρ≈0.77 接近；在 800k token 检索上下文中召回率显著高于基线；任务成功预测 AUROC>0.92，整体评估更具业务针对性。 限制：仅能评估已记录轨迹的系统，无法直接处理无轨迹或自定义低代码平台的代理；部分复杂指标（如完整对话）不在支持范围；对大模型调用成本仍高，需权衡成本与效益。

---

## 574. Observable-Aligned Learning: Estimation Under Distributional and Dynamical Constraints

**arXiv ID:** 2612.05448 | [PDF](https://arxiv.org/pdf/2612.05448v1)

**作者:** Fu Li `[一作]` `[通讯]` (Oracle), Fu Li (Oracle)

**关键词:** `Artificial Intelligence` `Representation Learning` `Domain Adaptation` `Tabular` `Time Series`

本文提出 Observable‑Aligned Learning（OAL）及其推广 Generalized OAL 方法，利用给定的描述子构造 surrogate 估计，并在多环境下通过保留映射不变性来评估与挑选最佳描述子； 创新点在于通过秩‑分位数映射将描述子与目标观测对齐，提出在无实例链接的历史数据中，仅凭环境变化来比较描述子性能，并给出可证书化的检验与成本敏感的选择框架； 采用秩‑分位数映射、Kolmogorov–Smirnov 距离、加权协方差误差、正则化投影等统计与机器学习技术，并通过多环境验证与误差分解进行理论分析； 实验使用 Auto MPG、红酒质量、每日自行车租赁、链振动频率模拟、随机过程模拟（切换过程、随机信号）等多种公开与仿真数据集； 通过留一环境验证、KS 距离、阈值误差、协方差误差、积分误差等指标进行比较，结果显示在部分任务（如链阈值估计）中 OAL/Generalized OAL 能显著优于仅用历史目标，但在其他任务上提升有限； 局限在于需要昂贵的参考样本才能证实方法、在无实例链接情境下难以完全区分描述子、部分任务未能实现预期的全分布准确度、方法对描述子与目标可测关系有较高要求，以及成本与收益难以平衡。

---

## 575. CrossDID: Privacy-preserving and Accountable Cross-chain Decentralized Identity Management with Proactive Committees

**arXiv ID:** 2612.05445 | [PDF](https://arxiv.org/pdf/2612.05445v1)

**作者:** Jie Yin `[一作]` (Xidian University), Jianying Zhou `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Cryptography and Security` `Safty and Privacy`

构建了一个跨链去中心化身份管理框架，提供隐私保护、可追踪的委员会验证，并支持主动委员会演化，统一认证 DID、VC 及其撤销状态。 提出了 proactive predicate blind threshold signatures，实现在保持全局验证密钥不变的前提下，对隐藏证据的委托签名、可验证错误响应以及主动安全共享重分发的组合。 结合了 BLS 阈值签名、零知识证明（Groth16）、Pedersen 承诺、双线性映射、Merkle 与稀疏 Merkle 树、可验证的共享分发与重共享，以及预编译的 EVM 交互。 实验基于 FISCO BCOS 与私有以太坊链，使用实际的 DID/VC 交易及稀疏 Merkle 叶子更新进行性能评估，无使用公开数据集。 与 RC‑IoT、CrossCert、DAVE‑CC 三个基线在目标链验证路径上对比，跨链验证耗时约 95 ms，性能提升至少 12.6×，Gas 成本 167,375，网络和存储均保持在 KB 级别。 限制包括对网络延迟和链最终性不一致的情况未作完整处理；委员会成员缺席或网络不可用时无法追责；跨链证书公开后无法实现多次展示的无链接性；并且依赖预编译与特定区块链架构。

---

## 576. NASReplayLab: An Experimental Analysis of Downlink NAS Replay Protection in the srsRAN 4G UE

**arXiv ID:** 2612.05449 | [PDF](https://arxiv.org/pdf/2612.05449v1)

**作者:** Saad Kabir Uddin `[一作]`, Raihan Islam Arnob `[通讯]` (University of Lynchburg)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Sequential`

对开源 srsUE 4G NAS 层的重放攻击安全性进行实验验证，发现相同的完整性保护消息在同一安全上下文中被重复接受。 首次通过软件测试台和日志捕获独立确认了 srsUE 在 4G EPS 路径中与已报告的 5G NAS 相同的重放缺陷，并提供了详细的计数回退与处理流程分析。 利用 srsRAN 4G 堆栈、ZeroMQ 循环回、UE/ eNodeB/EPC 进程隔离、UE 接收路径日志注入以及 Python 脚本解析 S1AP/NAS 捕获来实现完整实验与结果重现。 使用合成 USIM 凭据、零密钥加密、无加密 (EEA0) 的模拟信令流（S1AP 与 NAS 捕获）而非公开数据集。 通过四种实验场景（正常 Attach、Plaintext 复用、同上下文完整性保护复用、跨上下文完整性保护复用）比较消息处理结果；结果显示同上下文的完整性保护消息被误接受且计数回退，跨上下文消息被正确拒绝。 局限性包括仅测试了 EMM Information 消息、仅使用一次实验运行、未启用加密、未测试不同 NAS 消息类型或计数包装、未验证候选修复方案、未在真实网络环境中验证。

---

## 577. AirViewCars: Aerial Views for Active Fine-Grained Vehicle Recognition

**arXiv ID:** 2612.05439 | [PDF](https://arxiv.org/pdf/2612.05439v1)

**作者:** Lan Luo `[一作]` (East China Normal University), Yue Zhou `[通讯]` (East China Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Reinforcement Learning` `Contrastive Learning` `Image`

本文提出了一个基于无人机拍摄的多视角车辆数据集，并通过强化学习框架实现了在有限观测预算内主动选择最佳视角以提高车辆细粒度识别精度。 创新点包括：①新建了包含多角度、不同高度、不同距离的无人机视角与车辆模型标注并与真实相机位姿关联的数据集；②通过空间视角分析揭示同一品牌内不同车型对视角的敏感性差异；③设计了共享识别器与基于PPO的视角选择策略，并实现了品牌特化的子策略，以在信息累积过程中动态调整采样策略。 主要技术包括：DINOv3特征提取 + 里程计距离加权Ridge回归识别器；视角编码器+关系编码器 + 共享评分网络，用于在每一步评估候选视角的增益；PPO强化学习优化选择策略；品牌特化训练以捕获同品牌内的细微差异。 使用的数据集为“MvCars-Aerial”——从停放车辆中利用DJI Mini 5 Pro在不同仰角、飞行高度、距离下采集的 138,897 张图像，覆盖 315 种车型、68 个品牌，且每张图像都关联车辆相对摄像机位姿。 对比方法包括：随机采样、几何覆盖法（最大方位差）、MAFR Replay以及全局策略和品牌子策略。实验表明：在图像预算较少时，全局策略相较于随机采样提升约 4–8% 识别准确率；品牌子策略在累计多视角后进一步提高 3–5%，尤其在同品牌模型区分上显著优于全局策略；时间预算下品牌子策略在长时间限制下仍保持领先。 局限性包括：数据集仅包含停放车辆，未覆盖动态行驶场景；无人机拍摄受天气、光照等环境影响，导致模型在不同场景的泛化能力待验证；策略依赖预先训练的识别器和位置编码，可能对新车型或极端视角适配不足。

---

## 578. G2GTS: Role-Aware Multimodal Time-Series Forecasting via Sequential Factual Grounding and Predictive Guidance

**arXiv ID:** 2612.05442 | [PDF](https://arxiv.org/pdf/2612.05442v1)

**作者:** Yumi Lee `[一作]` (Ewha Womans University), Jang-Hwan Choi `[通讯]` (Ewha Womans University)

**关键词:** `Artificial Intelligence` `Transformer` `Contrastive Learning` `Text` `Time Series` `Multimodality` `Benchmark`

提出了 G2GTS 框架，将文本信息按语义角色分为事实性（grounding）和预测性（guidance）叙事，并通过两阶段序贯融合、Dual‑Narrative Integration (DNI) 损失以及噪声感知门控机制，实现多模态时间序列预测。 创新点：① 先将文本分为两种语义角色并分别建模；② 采用两阶段序贯融合（先 grounding 再 guidance）以保持信息流的层次；③ 设计 DNI 损失，结合 KL 对齐、InfoNCE 对齐和互信息解耦，实现对齐与解耦的统一优化；④ 引入噪声感知门控，通过对比学习与扰动样本自监督动态调节预测文本对模型的贡献。 技术手段：双向共注意力（co‑attention）与跨注意力（cross‑attention）融合；Private Prior Network (PPN) 生成高斯后验；KL 对齐、InfoNCE 对齐、互信息近似（协方差正则化）；门控网络结合文本-时间序列相似度与注意力熵；对比与扰动训练；与多种时序骨干（Informer、Autoformer、Crossformer、iTransformer 等）结合。 数据集：Time‑MMD 基准，包含 9 个真实世界领域（Health、Environment、Traffic、Energy、Climate、Agriculture、SocialGood、Security、Economy），每个领域有不同预测长度，训练/验证/测试比例 7:1:2。 对比方法：单模态数值基线、直接文本对齐方法（MM‑TSFlib、TaTS）以及基于提示的多模态方法（TimeCMA、GPT4MTS）。实验显示 G2GTS 在 134/144 个评估点获得提升，平均 MSE/MAE 相比最强多模态基线提升约 10‑15%，在多种骨干上保持一致优势。 局限性：需要手工标注事实性与预测性叙事；对未标注或自动生成的文本角色支持有限；对极度嘈杂文本的处理仍存在挑战。

---

## 579. InterPlay: Bridging Physical Simulation and Flexible Video Generation

**arXiv ID:** 2612.05419 | [PDF](https://arxiv.org/pdf/2612.05419v1)

**作者:** León Begiristain `[一作]` (University of Freiburg), Adam Kortylewski `[通讯]` (University of Freiburg)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Vision Language Model` `Large Language Model` `Agentic AI` `Diffusion model` `Image` `Video` `Text` `Multimodality` `Point Cloud` `Mesh` `Physics Related` `Benchmark`

提出一种无训练、基于代理的框架，结合经典物理仿真与冻结视频模型，自动决定哪些场景元素交由仿真处理，哪些交由视频模型生成，从而实现从单张图像和文本提示生成物理合理且视觉逼真的视频。 创新点在于：① 通过视觉‑语言模型（VLM）代理进行场景规划、对象推理与反馈迭代；② 采用两阶段条件化（两阶段 denoising）只在前期约束仿真对象的运动，后期保持视觉一致性；③ 设计可插拔的重建与仿真工具链，使框架完全无训练、可扩展。 核心技术包括：视觉‑语言模型代理（如 Qwen3.8‑27B），基于 SAM、SAM‑3D、MoGe‑2 的3D重建与深度估计，Genesis 物理仿真器（支持刚体、弹性、液体等），以及 MiniMax‑H3 视频模型的两阶段条件化；此外使用 LaMa 进行背景补全。 使用公开物理基准 Morpheus（17个实验）评估物理准确性，并提出新基准 InterPlay（55个场景），该基准包含无法直接仿真或成本高昂的元素（人手、植物、光影等），仅给出触发描述以考察预测能力。 与现有视频生成模型（Cosmos3‑Super、Wan2.2‑VACE、MiniMax‑H3）和仿真‑驱动模型（PhysAgent、RealWonder、PhysOmni、VDAWorld）对比。该方法在 Morpheus 上平均分 3.81，物理与动力学分均优于所有基线，且无失败率；在 InterPlay 上在语义遵循、物理常识和视觉质量三项指标均实现领先，显著提升语义遵循 (+1.07) 与物理常识 (+0.12)。 局限性包括：① 受限于所选仿真器的建模范围，无法处理磁力、热力学等未模拟的物理现象；② 需要精准的3D重建与感知工具，若重建失败会影响仿真质量；③ 两阶段条件化参数（如 k）需要经验调优，过度约束或放松均可能导致运动不一致或视觉失真。

---

## 580. Breaking the Rubric Ceiling: BiLevel Solution-Rubric Co-Evolution for Non-Verifiable Tasks

**arXiv ID:** 2612.05418 | [PDF](https://arxiv.org/pdf/2612.05418v1)

**作者:** Jingcheng Liang `[一作]` (University of Minnesota), Dongyeop Kang `[通讯]` (University of Minnesota)

**关键词:** `Computation and Language` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

开发了BISCUIT框架，将LLM驱动的进化搜索与自然语言评估rubric的共进化相结合，以解决非可验证任务中的评估瓶颈。 创新点包括：①通过分析搜索历史中的评分模式自动检测rubric失效（rubric ceiling）并提出修改；②提出者（proposer）与评审者（judge）构成的双向迭代循环，利用外部领域参考校验修改的有效性；③在进化搜索与rubric演化之间实现双层优化，提升候选解的多样性与质量。 使用的技术包括：LLM驱动的进化搜索（基于OpenEvolve、MAP-Elites）、自然语言rubric评分器、提议者分析器、评审者筛选器、双层优化框架、以及深度学习语言模型（DeepSeek-V4.1-Flash、GPT-OSS-120B）。 实验数据集涵盖60个任务，来自五大基准：WritingBench（创意与专业写作）、HealthBench（医疗建议）、PLawBench（中文法律咨询）、PRBench-F（金融分析）和PRBench-L（法律分析）。 与非迭代方法（One-shot、Best-of-N）以及固定rubric的进化方法（OpenEvolve、GEPA、AdaEvolve、EvoX）进行对比。BISCUIT在官方评分上平均提升约3.4点（DeepSeek）和3.1点（GPT-OSS），并在预算匹配实验中仍保持领先，特别是在PRBench-F上表现最为显著。 限制包括：相较固定rubric搜索，计算成本约为2.5倍；对外部参考rubric的依赖导致在无相关参考时效果下降；实验仅基于单一随机种子，未评估方差；对其他模型或领域的泛化尚未验证；tie-breaking策略对结果有显著影响，需进一步改进。

---

## 581. UniCORN: Unified Vision-Centric 4D Occupancy Forecasting and ReasoNing for Autonomous Driving

**arXiv ID:** 2612.05416 | [PDF](https://arxiv.org/pdf/2612.05416v1)

**作者:** Yuxiang Yang `[一作]` (Hong Kong Polytechnic University), Lap-Pui Chau `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Convolutional Neural Network` `Transformer` `Large Language Model` `Chain-of-Thought` `Image` `Video` `Text` `Multimodality` `Benchmark`

提出一种统一的视觉框架 UniCORN，能够同时完成 4D 车道占用预测与未来场景推理，并发布了首个基于多视角、多帧的未来导向 VQA 基准 DriveReason-4D。 核心创新在于：
1) 将几何感知与语义推理在同一 LLM 内实现耦合；
2) 设计语义引导的交互模块，按文本语义动态选取并聚合高维 BEV 视觉 token；
3) 通过结构化 Chain‑of‑Thought 生成与验证流程，为模型提供可解释且高质量的推理引导；
4) 在单一端到端系统中兼顾占用预测与复杂推理，显著降低多模型串联的延迟。 技术细节包括：
- 视觉感知模块：ResNet‑34 + FPN + 2D→3D 升维，三重注意融合得到 3D 占用特征。
- 交互模块：粗粒度 BEV token 下采样，利用文本嵌入做余弦相似度筛选，再通过交叉注意恢复全局上下文。
- 统一 LLM：Qwen2.5‑VL‑7B 负责自回归生成推理文本，并将生成的语义向量投射回 BEV 进行语义校正。
- 训练目标：占用预测损失（与 Cam4DOcc 兼容）+ 语言自回归交叉熵。 使用的数据集：
- DriveReason-4D（自建，17k帧，102k QA+CoT）
- nuScenes（占用预测基准）
- OpenOccupancy（占用预测对照）
- 公开 VLM 评测基准（DriveLM、InternVL 等） 与现有方法比较：
- 在 4D 占用预测上，UniCORN 在 Inflated GMO、Fine‑grained GMO/GSO 等指标均超过 Drive‑OccWorld、OCFNet 等主流模型，IoU_f(2s) 最高 29.21。
- 在 4D 场景推理（DriveReason‑4D）上，整体准确率 67.16%，比 DriveLM 提升 25.67%，比 Qwen2.5‑VL‑32B 提升 8.76%，开放式推理的 BL‑1 最高 37.73。
- 统一框架将推理与预测的延迟从 ~4.6 s 降至 0.67 s，参数与 FLOPs 亦低于级联方案。 局限性：
- 仍为单摄像头（无 LiDAR）场景，可能对极端光照或遮挡处理不足；
- 交互模块的 token 数量需要权衡，过多会导致 LLM 注意力分散；
- 语义向量投射回 BEV 的 MLP 可能无法完全捕捉细粒度空间关系；
- 评测主要集中在 nuScenes/DriveReason‑4D，跨域泛化尚待验证。

---

## 582. Reading Point Tracks from Frozen Video Diffusion Transformers

**arXiv ID:** 2612.05472 | [PDF](https://arxiv.org/pdf/2612.05472v1)

**作者:** Luca Scharr `[一作]`, Paolo Favaro `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Transformer` `Diffusion model` `Video`

本文提出一种在冻结的视频扩散变压器（DiT）上直接读取注意力块来实现点跟踪的方法，无需训练额外的跟踪网络。 创新点包括：①基于置信度加权的多头聚合；②双线性源采样；③局部位置解码；④可见性估计，四项操作共同提升了从冻结生成器中提取的运动信息。 采用的技术有：冻结的CogVideoX-2B、Wan2.1、Cosmos-2B等DiT模型；从单一Transformer块提取查询/键；合并高置信度头并进行双线性插值和局部平均；使用周期一致性和置信度阈值做可见性判定；在Kubric MOVi‑E上进行超参数选择，随后在DAVIS和Kinetics上迁移评估。 使用的数据集包括：①Kubric MOVi‑E（合成验证、超参数调优）；②DAVIS（点跟踪基准，使用TAP‑Vid first‑mode评估）；③Kinetics（大量视频片段，使用同一评估协议）。 与HeFT、DiffTrack、Point Prompting、KL‑Tracing等零样本或基于特征的跟踪方法对比，本文方法在DAVIS上的AJ提升约2–3点，在Kinetics上提升约1–2点；在位置精度（δ）和可见性准确率（OA）上也表现稳健，且在不训练任何跟踪器的前提下实现了可比甚至更优的性能。 主要限制包括：①超参数调优只在合成数据上完成，可能对真实视频存在迁移偏差；②更大的生成器并不必然带来更好跟踪（模型尺寸对性能影响不一致）；③固定的查询描述符对外观变化不鲁棒；④可见性判定依赖人工设定阈值，错误匹配仍可能被误认为可见；⑤目前仅针对点跟踪，尚未验证在更复杂任务（如实例分割）中的可推广性。

---

## 583. Causal Semantic Communications via Constructive Abstractions

**arXiv ID:** 2612.05427 | [PDF](https://arxiv.org/pdf/2612.05427v1)

**作者:** Giuseppe Di Poce `[一作]` (University Grenoble Alpes), Paolo Di Lorenzo `[通讯]` (Sapienza University of Rome)

**关键词:** `Information Theory` `Tabular`

提出了基于构造性线性因果抽象（CLCA）的因果语义通信（CSC）框架，并给出了闭式的因果一致抽象与因果解码器； 创新点在于利用干预信息通过线性块化权重实现因果一致压缩、设计可逆的因果解码器以及通过水填问题实现低成本干预控制； 使用因果结构模型、信息瓶颈、Stiefel流形约束、最小二乘估计、正态分布假设、序贯概率（ordinal probit）解码以及水填（water‑filling）优化技术； 实验数据为合成结构因果模型（8个可观变量、3个潜在混杂、bottleneck维数3），训练时采用方差仅干预，测试时采用机制干预； 与采用相同块化结构的掩码高斯信息瓶颈（MIB）基线对比，评估残差方差和下游干预误差随信噪比的变化；CSC 在各干预域保持残差方差不变，且干预误差显著低于基线； 局限性包括：需要先验知道块化矩阵；目前仅支持方差干预，未涵盖机制干预；未学习块化矩阵；实验仅基于合成数据，未验证在真实场景的性能。

---

## 584. REPR: Representation Reconstruction for End-to-End Tuning with Latent Diffusion Models

**arXiv ID:** 2612.05496 | [PDF](https://arxiv.org/pdf/2612.05496v1)

**作者:** Haowen Cui `[一作]` (Nanjing University of Science and Technology), Jian Yang `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Diffusion model` `Auto Encoder` `Image`

本文提出了REPR框架，利用预训练的语义表示在自动编码器和扩散模型的整个端到端训练过程中实现语义监督，从而提升生成质量与训练效率。 创新点在于：①将表示对齐扩展到整个潜在扩散流程；②引入可学习的语义标记并在VAE解码时同时重构图像与预训练特征；③通过对预测清晰潜在的语义对齐进一步强化生成的语义一致性；④实现真正意义上的端到端训练，完全不冻结VAE。 主要技术包括：变分自编码器（VAE）、潜在扩散模型（SiT-XL/2）、预训练的DINOv2视觉编码器作为教师、可学习的标记投影、表示重建损失、清晰潜在对齐损失、AdamW优化、EMA稳定训练。 实验数据集为ImageNet，采用256×256的中心裁剪后尺寸。 与REPA‑E、REPA、REG等方法对比，使用gFID、sFID、IS、Precision、Recall等指标，REPR在80个epoch后gFID降至2.76（低于REPA‑E的12.83），实现约80×（相对SiT）/35×（相对REPA）更快的收敛，IS与Precision均显著提升。 局限性：在提升生成质量的同时，召回率并未同步提升，模型在语义保真与样本多样性之间仍需进一步平衡。

---

## 585. VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training

**arXiv ID:** 2612.05507 | [PDF](https://arxiv.org/pdf/2612.05507v1)

**作者:** Manh Quy Nguyen `[一作]` (Viettel AI), Khac-Hoai Nam Bui `[通讯]` (NVIDIA)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Mixture of Experts` `Supervised Fine-Tuning` `Reinforcement Learning` `Text`

构建了一种专门面向越南语的主权 LLM VAI-1.3，采用从 NVIDIA Nemotron 3 Super 120B-A12B 基础模型出发的完整后训练流程，实现了语言知识、指令遵循、长上下文、推理、工具使用和安全对齐的多阶段能力提升。 创新点包括：
1) 从未对齐的预训练基础模型开始，而非直接微调已对齐模型，降低对齐漂移和灾难性遗忘；
2) 设计了四阶段连续训练（CPT → SFT-8K → SFT-128K → RLVR → OPD）每阶段目标清晰、互补；
3) 在 RLVR 中引入多环境可验证奖励，覆盖数学、推理、工具交互等多种任务；
4) 在 OPD 结合 GRPO 与教师分布式监督，实现环境奖励与教师微观指导的统一优势；
5) 通过重放策略（multilingual + Vietnamese）保持跨语言与推理能力；
6) 采用多层次的数据构建策略（真实文档、翻译、合成、增强），构成超过 80B Vietnamese 训练 tokens。 使用技术包括：
- Mixture-of-Experts（MoE）模型架构与张量、流水线、专家并行；
- 经典自回归预训练（CPT）与混合语言分布；
- 大规模监督微调（SFT）和长上下文监督；
- 多环境强化学习（RLVR）配合可验证奖励与 LLM 判别器；
- 基于 GRPO 的联合奖励与 on‑policy distillation（OPD）；
- 适配多语言、代码、数学、推理等多种数据格式；
- 采用 BF16 混合精度训练与动态序列打包；
- 通过 vLLM 推理服务器生成 RL 轨迹。 数据集：
- Vietnamese：Webtext (Common Crawl)、Vietnamese Wikipedia、书籍、法律文件、PDF、翻译合成、生成式对话、推理/工具交互；
- Replay/Preservation：多语言、英文、代码、数学、推理、工具、科学、STEM 等；
- SFT 数据：Nemotron Instruction、Agentic、Math、Code、Safety、STEM、Vietnamese 翻译合成与对话；
- RLVR 环境：Long‑Context QA、推理任务、工具交互、结构化指令、可验证奖励；
- OPD 数据：与 RLVR 相同 + Harness‑based + RLHF 的 LLM‑based 奖励模型；
- 综上总计约 80B Vietnamese token、60B CPT token。 对比方法：与 Nemotron 3 Super、Qwen3.5、GPT‑OSS、SEA‑LION-V4.8 等同规模开放权重模型进行评估。VAI-1.3 在越南语评测 VMLU 从 76.56 提升至 85.47、Vi‑Safety 从 81.54 提升至 97.99；在多项英文通用基准（MMLU、MATH500、MT‑Bench 等）均超过 Nemotron 3 Super；在推理/工具任务中 AIME 得到 93.33、LiveBench‑Reasoning 94.00；在长上下文与代理任务中 LongBench‑V2 66.85、Tau2‑Airline 78.00。相比 DeepSeek‑V4‑Flash，VAI‑1.3 在越南法律 Harness Benchmark 上实现最高 recall，展示出优秀的多任务综合性能。 局限性：
- 训练成本高（多阶段、MoE、数百亿参数）；
- 对齐与安全仍基于 LLM 判别器，可能对极端情境缺乏鲁棒性；
- 主要针对越南语和英文，多语言覆盖不足；
- 需要大量高质量越南语数据，数据构建过程复杂；
- 评测主要集中于公开基准与内部法律 Harness，缺乏更广泛多领域部署验证。

---

## 586. Source-Free Cross-Domain Continual Learning via Orthogonal Sharpness-Aware Vision Language Models

**arXiv ID:** 2612.05443 | [PDF](https://arxiv.org/pdf/2612.05443v1)

**作者:** Amri Muhaimin `[一作]` (Adelaide University), Sunu Wibirama `[通讯]` (University of Gadjah Mada)

**关键词:** `Machine Learning` `Domain Adaptation` `Federated Learning` `Optimization` `Knowledge Distillation` `Representation Learning` `Transformer` `Vision Language Model` `Mixture of Experts` `Image`

提出一种源域无标签、目标域无标签的跨域连续学习方法OSA‑VLM，在保留源域隐私的前提下实现知识迁移与任务增量学习。 核心创新包括：差分LoRA（双路自注意力减噪）、随机正交下投影、对抗性SAM优化以获得平坦极小值、数据蒸馏生成合成锚点、以及无任务ID的Mahalanobis距离专家路由。 技术手段涵盖CLIP预训练模型、LoRA低秩适配、差分Transformer、SAM（Sharpness‑Aware Optimization）、数据蒸馏（WMDD）、Ledoit–Wolf协方差估计、非参数专家路由与多任务蒸馏。 在21个跨域连续学习基准上进行评估，涵盖Office‑31、Office‑Home、VisDA‑2017、DomainNet四个数据集，且每个数据集按5个任务拆分。 与14种现有方法（包括REFEREE、CLAMP、CDCL等）在无源样本条件下对比，OSA‑VLM在Office‑31、Office‑Home、DomainNet上分别提升约3%、15%与20%，VisDA‑2017略低于REFEREE但显著优于单支路方法；平均忘记率低于2%。 主要限制在于专家路由依赖非参数Mahalanobis距离，导致任务ID识别不稳定；参数随任务线性增长；在VisDA‑2017等极端域迁移场景性能仍有提升空间。

---

## 587. Weights2Fix: Training-free maintenance of infrastructure segmentation networks by an LLM agent that edits their weights

**arXiv ID:** 2612.05434 | [PDF](https://arxiv.org/pdf/2612.05434v1)

**作者:** Aisha Ajmal `[一作]` (University of Sydney), Daniel Dias-da-Costa `[通讯]` (University of Sydney)

**关键词:** `Artificial Intelligence` `Segmentation` `Compression` `Convolutional Neural Network` `Large Language Model` `Agentic AI` `Image`

使用大型语言模型（LLM）代理在沙盒环境中直接编辑分割网络权重，维护部署中的网络并对其进行修复、量化、压缩、适配和改进； 提出了一个统一、可审计、资源受限的Weights2Fix框架，首次将LLM驱动的权重编辑应用于多种现场维护任务，并在不使用梯度或重训练的前提下实现高恢复率； 核心技术包括Claude Opus 5.5 LLM、沙盒执行、评估预算、编辑日志回放、工具集合（列层、读权重、编辑、裁剪、评估等），以及与传统规则基础方法的对比； 实验覆盖十一大公开数据集（DeepCrack、S2DS、Corrosion、HBD、CDW、RailSem19、RescueNet、FloodNet、Bijie、LoveDA，以及CRACK500），分别用于基础、跨域和跨架构测试； 与规则基础方法（如正则化重置、量化直通、等）以及相同评估预算的随机搜索对比，LLM代理在225个案例中获得更高测试mDS的次数为181次，类似情况为34次，低于10次，表明其优势不只来自评估次数；在损坏恢复中恢复率73%，量化改进显著优于MSE裁剪，压缩保持准确率高于幅度剪枝； 局限性包括仅使用单一LLM模型、模拟损坏与成像条件、对训练集和验证集规模有限、依赖标签验证图像、压缩后精度仍偏低、未涵盖自监督适配等高级方法，以及对真实硬件设备的评估不足；

---

## 588. MarketingSynth: Grounding and Calibrating Synthetic Audiences for Marketing Research

**arXiv ID:** 2612.05544 | [PDF](https://arxiv.org/pdf/2612.05544v1)

**作者:** Jinyi Ye `[一作]` (University of Southern California), Mustafa Doga Dogan `[通讯]` (Adobe Research)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Video` `Text` `Multimodality` `Tabular`

构建并评估了名为MarketingSynth的匹配人类‑合成框架，系统研究在营销场景中使用大型语言模型生成合成受众时所需的人类数据类型和规模。 将个体、过程和群体层面的真实性评估整合到同一实验设计，并量化了行为信息、过程建模与人口校准在不同真实性层面的独立贡献。 采用多模态大型语言模型生成合成响应，并通过层级化人格建模、结构化中介测量以及分阶段分布校准技术实现合成受众的生成与校正。 使用1,051份包含39个社交媒体营销创意（19图像、20视频）的用户调查数据，并生成对应的合成响应。 通过个体层面的相关系数、绝对误差和Lin’s CCC、过程层面的回归系数与R²、群体层面的标准差比、Wasserstein距离和相关/系数MAE进行评估，结果显示行为信息提升个体相符度至r≈0.4，结构化过程将误差约降低1.8分，校准样本25–200人即可将分布失真恢复至接近人类水平。 研究局限于特定产品创意和图像/视频格式，行为信息基于自报属性，未验证观察性行为或跨领域迁移，且合成受众在比较选择任务中未能转移单创精准度。

---

## 589. Beyond Character Accuracy: Rewarding Complete Text in Infographic Image Generation

**arXiv ID:** 2612.05535 | [PDF](https://arxiv.org/pdf/2612.05535v1)

**作者:** Zhaoran Zhao `[一作]`, Chenguang Ma `[通讯]`

**关键词:** `Artificial Intelligence` `Generation` `Transformer` `Vision Language Model` `Diffusion model` `Reinforcement Learning` `Image` `Text` `Multimodality` `Benchmark`

提出了TextFulfill奖励机制和InfoGraphBench基准，随后对SenseNova-U1.5进行后训练，得到InfoNet模型； 创新点在于将字符级、文本项级与图像级文本合规性统一为奖励，提供渐进反馈；同时构建了双语、保留出现次数的功能页对照基准； 技术包括OCR自上采样匹配、排他式目标分配、文本项完成奖励、图像合规奖励、风格与色彩奖励、LoRA和DGPO强化学习； 使用84,715张图像-提示对作为训练集；InfoGraphBench包含200对中英功能页（共400提示）；此外在七个公开文本渲染基准上进行评估； 通过与六个公开基线（SN-U1.5、Qwen-Image-2.1等）和七个公开基准对比，InfoNet在InfoGraphBench的图像合规率从31.25%提升到37.5%（中文）/从22.5%提升到35%（英文），在大多数指标上领先或竞争性表现； 局限性在于仅评估文本合规性而不检查与图形的语义一致性；需要人工提供文本列表；在OCR基准之外的评估仍显示合规率有限。

---

## 590. Photo2Pano: Calibration-Free Cross-Modal Camera Orientation and Field-of-View Estimation by Matching Photographs to Synthetic Panoramas

**arXiv ID:** 2612.05452 | [PDF](https://arxiv.org/pdf/2612.05452v1)

**作者:** Martin Kubicka `[一作]` (Brno University of Technology), Tomas Polasek `[通讯]` (Brno University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Image` `Multimodality` `Benchmark`

预测未标定山景照片相机的3-DoF方向（yaw、pitch、roll）以及可选的视场角（FoV），不需要已知FoV。 首次提出跨模态Transformer端到端预测相机方向，利用padding掩码消除letterbox短路，结合两阶段粗细分辨率提升精度；并公开Photo2Pano数据集。 使用ViT编码器、跨模态双向自注意力、分桶角度分类（circular soft‑argmax）、可选FoV头以及粗细两阶段预测。 Photo2Pano数据集：22,654张山景照片与对应的360° DEM渲染图，已标注姿态和FoV；同时使用CVPR benchmark（Alpine）测试集。 与SOTA如VCC‑2011‑m3D、CF‑VCC‑2011、LandscapeAR等对比，在未给定FoV的情况下，一阶段误差为平均/中位数 15.97/4.56°，两阶段降低到 11.90/2.62°，远优于传统方法；FoV误差中位数 5.4°。 受限于仅在阿尔卑斯山地区的数据，难以泛化到其他地形；对大滚转角度预测有限；FoV头会降低方向精度且偏向常见FoV；缺乏对相机位置误差的评估。

---

## 591. CaliPath: Causally Calibrated Shared and Routed Pathways for Continual Learning

**arXiv ID:** 2612.05589 | [PDF](https://arxiv.org/pdf/2612.05589v1)

**作者:** QiHe Liu `[一作]` (University of Electronic Science and Technology of China), Jiguo Yu `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Meta Learning` `Transformer` `Supervised Fine-Tuning` `Mixture of Experts` `Image`

提出了一种名为CaliPath的连续学习框架，能在不使用任务/域/组标识且不回放图像的情况下，对每张单独图像进行全局类别预测。 创新点在于将冻结的统计记忆、持续更新的共享路径、路由隔离的低秩银行以及局部专家三种记忆相结合，并引入两阶段因果不变知识校准（CIKC）以及概率守恒的全局读取，解决了跨域迁移和类别重访的双重挑战。 使用的技术包括ViT-B/16预训练、轻量级瓶颈适配器、低秩LoRA专家、正则化判别分析（RDA）与因果校准、温度标定、可靠性加权融合和局部专家注入。 在七个连续学习流上进行评估，主要数据集包括CIFAR‑100、CUB‑200、CIFAR‑10/100、TinyImageNet、ImageNet‑R、CropDisease、RESISC45以及混合域序列。 在严格的单查询无标识符协议下，CaliPath在所有七条流上均优于十三个基线，尤其在七域790类序列上领先最高基线11.1个百分点，在背景混淆CUB上提升最大组准确率17.9个百分点。 局限性包括对背景交换等干扰因子依赖较强，未覆盖视角或光照等更一般的干扰；统计记忆与路由银行随类数增长占用内存；缺乏从数据自动学习干扰族的机制。

---

## 592. Unified Physical-Digital Face Security across Lossy Channels

**arXiv ID:** 2612.05590 | [PDF](https://arxiv.org/pdf/2612.05590v1)

**作者:** Wenbo Xu `[一作]` (Sun Yat-sen University), Xiangyang Luo `[通讯]` (State Key Laboratory of Mathematical Engineering and Advanced Computing)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Anomaly Detection` `Convolutional Neural Network` `Image` `Video`

提出了一个统一的面部身份验证检测框架，能够同时识别数字伪造与物理呈现攻击，并在 lossy 通道下保持鲁棒性。 创新点在于引入 NOVA 框架，包含跨任务证据聚合和得分正交视图路由两种闭式机制，解决联合训练时的交叉任务抑制和 lossy 通道下的非对称探针敏感性，而不依赖测试时先验。 使用共享真实参考、非负融合、奇异值分解投影至正交子空间、轻量观测器以及自适应视图选择（JPEG 复压缩 vs 水平翻转）等技术。 训练数据集为 FaceForensics++ (FF++) 与 CelebA‑Spoof (CE)，评估覆盖 11 个公开基准（如 CDFv2、DFDCP、DFDC、WDF、CDF++、MSU、CASIA、Replay‑Attack、OULU、Axon、SiW‑Mv2）以及 10 种 lossy 通道（模糊、JPEG、噪声等）。 与单任务专家、固定 JPEG TTA 等方法在两视图预算下对比，NOVA 在 lossy FAS 上提升约 1.8 AUC 点，在 lossy DFD 上提升约 0.4 AUC 点，并在各种视觉骨干上取得最高平均 AUC。 局限性包括依赖冻结编码器、固定阈值对域漂移敏感，联合训练时仍存在梯度竞争，且未针对视频校准和端到端正交训练做进一步探索。

---

## 593. LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs

**arXiv ID:** 2612.05572 | [PDF](https://arxiv.org/pdf/2612.05572v1)

**作者:** Zhe Dong `[一作]` (Tsinghua University), Jiliang Wang `[通讯]` (Tsinghua University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出LOON系统，在移动NPU上对循环式语言模型进行跨轮自我投机解码加速 创新点在于StepPack、RoundKV与TileCheck三种无训练的优化：按步骤聚合投影、按轮次组织注意力以及利用词表投影的空闲行进行早期校验 利用量化投影、HVX/HMX矩阵并行、索引式KV写入、矩阵块流水线以及自适应投机调度 使用GSM8K、BIG-Bench Hard、MBPP三大推理基准数据集 与多种基线（CPU、GPU、不同NPU实现）对比，LOON在27个设备‑模型‑基准组合上提升1.31×–3.94×的解码吞吐量，且能量消耗下降约5% 局限性包括仅适用于循环模型和已知投机策略，无法覆盖所有自我投机方案；在极大上下文或极低批量时仍有性能瓶颈

---

## 594. Radiomics Fusion with LingBot-Vision for Clear Cell Renal Carcinoma Classification

**arXiv ID:** 2612.05585 | [PDF](https://arxiv.org/pdf/2612.05585v1)

**作者:** Yuan Liang `[一作]` (Research Ireland Centre for Research Training in Machine Learning), Abraham Campbell `[通讯]` (University College Dublin)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Contrastive Learning` `Biomedical Data` `Image` `Computed Tomography`

研究在CT影像中使用LingBot-Vision预训练特征与Radiomics特征融合，对清晰细胞肾癌进行分类，并评估融合对性能的提升。 首次系统比较冻结的自监督模型与Radiomics特征的融合，验证其在多采样和维度方案下的普适性，并通过归因分析揭示两者互补机制。 使用冻结的LingBot ViT-B/16特征、PyRadiomics提取的73个形状/纹理/强度特征、MLP分类器、Gated融合实验、ResNet18 3D基线、SHAP与积分梯度归因。 内部KiTS23 396例（237/99/60），外部RCC-AID v2.0.0 111例，CT图像已标注肿瘤边界。 通过八个随机种子训练，内部测试AUC从0.735提升到0.801（MP36/raw融合），外部AUC从0.804提升至0.855；与传统LR、冻结3D ResNet18比较，融合模型在多数指标上表现更优。 局限包括内部测试样本量有限、仅使用单一CT相位、对不同扫描协议的泛化不确定，以及融合模型相较于Radiomics单独模型提升有限。

---

## 595. A Formal Verification Approach for Mitigating Neural Network Approximations of ACAS-Xu

**arXiv ID:** 2612.05530 | [PDF](https://arxiv.org/pdf/2612.05530v1)

**作者:** Martin Boniol `[一作]` (ISAE-SUPAERO Université de Toulouse), Xavier Thirioux `[通讯]` (ISAE-SUPAERO Université de Toulouse)

**关键词:** `Neural and Evolutionary Computing` `Safty and Privacy` `Explainability and Interpretability` `Tabular` `Time Series`

本文构建了一个系统化框架，用于识别并定位ACAS‑Xu 采用神经网络近似时的弱点和不安全区域，并提出基于属性验证的安全网方案。 创新点在于：①将ACAS‑Xu的决策逻辑拆分为三类场景（正常、单机遇、双机遇），并设计对应的领域特定属性；②利用Marabou和α‑β‑CROWN对神经网络进行正式验证，自动生成违例并定位失效区；③基于验证结果筛选出最关键的非COC LUT点，构造精简的安全网以补偿网络误判。 主要技术包括：深度神经网络（5层、50节点、ReLU激活）、SMT/线性松弛求解器Marabou、α‑β‑CROWN（AutoLiRPA框架）以及自定义的行为规范与属性表达语言。 使用了ACAS‑Xu公开的90+百万条 LUT 记录作为训练与验证数据集，涵盖所有四个时间维度和前一警报状态，并对不同 LUT 条目进行分类分析。 验证方法：对比原始 LUT 与三类网络（Julian、Adversarial、Corners），在三组属性（共11条）上进行属性验证；结果显示：单机遇属性在 60‑70% 范围内失效，非COC LUT 的准确率在 50‑70% 左右，构造安全网后整体一致性提升至 96‑98%，多机遇属性仍全失效。 主要局限：①安全网无法覆盖多机遇场景，因为网络缺乏对多威胁评分的稳定处理；②属性集未覆盖完整的 ACAS‑Xu 领域，可能遗漏细粒度弱点；③对评分敏感导致在多机遇下仍出现误判，需进一步改进网络架构与训练策略。

---

## 596. Trading Width for Depth: Exact and Approximate Serialization of Shallow Neural Networks into Deep Narrow Networks, with an Extension to Convolutional Architectures

**arXiv ID:** 2612.05557 | [PDF](https://arxiv.org/pdf/2612.05557v1)

**作者:** Julian Stier `[一作]` `[通讯]`, Julian Stier

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Convolutional Neural Network` `Image`

本文提出了一种将已训练的宽层网络（浅层）转换为更深更窄网络的构造方法，既可实现精确变换（ReLU激活），也可得到可控误差的近似变换（平滑激活），并给出了完整的权重公式； 创新点在于：①可调节的块大小实现宽度-深度连续权衡；②提供了显式、实现可用的权重和参数计数；③给出了离散和连续误差界，明确了深度必要性与宽度下限；④将该思想推广到卷积网络，解决了填充、步幅、残差块与平滑激活时的边界纠错问题； 主要技术包括：块序列化（serialization）、ReLU/平滑激活的线性化与误差分析、卷积算子化的Dirac核、空间到深度重排、以及对残差结构的流水线序列化； 使用了人工合成数据：二维三类螺旋数据（400样本/类）和16×16三通道条纹图像（900/600样本/类）进行实验； 与原始浅层网络对比，精确序列化在ReLU情况下误差在机器精度内，分类准确率保持100%；近似序列化在平滑激活下误差随δ²下降，且在误差低于分类边际时预测结果一致； 局限性包括：①序列化仅是重参数化，权重数量约翻倍；②平滑激活时权重尺度随1/δ增长，受数值精度限制；③只能序列化单个宽层，深层宽网络需逐层序列化；④未覆盖最大池化、注意力等模块；

---

## 597. A Deep Learning Benchmark of Geometric Crack-Width Estimators for Concrete Inspection

**arXiv ID:** 2612.05555 | [PDF](https://arxiv.org/pdf/2612.05555v1)

**作者:** Maxime Vial `[一作]` (University of Bath), Ulises Tronco Jurado `[通讯]` (University of Bath)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Segmentation` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Benchmark`

开发了一个端到端的轻量级计算机视觉管线，集成了裂缝检测、像素级分割与裂缝宽度测量，适用于资源受限的机器人检测系统。 通过将YOLO26n-cls分类器、U-Net分割器与四种几何宽度提取方法结合，并在单一Python界面中实现可解释的宽度估计，提供了一套可复现、可部署的完整裂缝评估工作流。 使用YOLO26n-cls（轻量化分类）、U-Net（像素级分割）、骨架化 + 欧氏距离变换、面积/长度、旋转线矩阵、正交切线等几何方法；模型训练采用图像增强、灰度化、随机旋转、裁剪等预处理。 构建了三个公开数据集：① 1385张裂缝/非裂缝图像（用于分类）；② 998张带像素级掩模的裂缝图像（用于分割）；③ 15张带相机标定的裂缝图像（用于宽度测量）。 在保持相同训练/验证/测试划分的前提下，对三种轻量化分类器进行指标对比，YOLO26n-cls在准确率、精确率、召回率、F1、ROC‑AUC、AP均接近1且模型体积和推理延迟最低；在宽度提取上，面积/长度方法在全局误差上最佳（MAE 1.41 mm），骨架+欧氏距离变换在局部误差上表现最佳（MAE 2.10 mm），其余两种方法误差更大。 主要限制包括：仅使用有限的公开数据集，未覆盖不同材料、相机、照明及裂缝形态的广泛变异；宽度估计误差仍高于耐久性标准的0.3 mm阈值；对分割边界误差敏感，需更精细的相机标定和更高分辨率图像。

---

## 598. CLIFO: A clinically guided foundation model for multi-level analysis of retinal optical coherence tomography

**arXiv ID:** 2612.05558 | [PDF](https://arxiv.org/pdf/2612.05558v1)

**作者:** José Morano `[一作]` (Medical University of Vienna), Hrvoje Bogunović `[通讯]` (Medical University of Vienna)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Retrieval` `Representation Learning` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Electronic Health Records`

提出一种面向临床的OCT基底模型，采用两阶段预训练，先用MAE+伪标签学习B‑scan局部与全局特征，再通过VLM利用临床报告学习体积级表示； 创新点在于将稠密层/病变伪标签与病变出现判定双重监督融合进B‑scan预训练，同时在体积级使用多模态语言模型对临床报告进行生成约束，使模型在局部、B‑scan、体积三层次都获得具备临床语义的表示，并支持任意数量B‑scan的处理； 使用ViT-B/32骨干、MAE自监督重建、Asymmetric Loss双标签分类、交叉注意力聚合器、全局与病变聚合块、以及Qwen3.5-0.8B大语言模型进行VLM预训练，配合数据增强与混合精度训练； 预训练数据来自Vienna Imaging Biomarker Eye Study共350k OCT体积和78k中文临床报告；评估数据为28个公开OCT数据集，涵盖AMD、DME、玻璃体后膜、青光眼、多发性硬化等14种疾病； 与现有OCT基底模型（RETFound、VisionFM、UrFound、MIRAGE、OCTCube）在体积诊断、检索、变化检测、B‑scan诊断及分割任务上进行冻结编码器+线性头的下游评估；该模型在所有任务上均超过对手，尤其在跨数据集和低样本场景下表现突出，同时推理速度更快、内存占用更低； 局限性包括：预训练数据来源单中心、设备种类有限；临床报告为德语且噪声大，仅用作监督；变化检测仅在单一数据集评估；伪标签覆盖的层和病变有限，可能对未标记的病变泛化能力不足。

---

## 599. Unified Open-Source Framework for Macroscopic Traffic Flow Modelling on Highway Networks

**arXiv ID:** 2612.05510 | [PDF](https://arxiv.org/pdf/2612.05510v1)

**作者:** Julius Schlapbach `[一作]` (ETH Zurich), Anastasios Kouvelas `[通讯]` (ETH Zurich)

**关键词:** `Mathematical Software` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Time Series` `Tabular` `Graph`

开发了一个统一的Python仿真框架，集成LWR的第一阶细胞传输模型（CTM）与第二阶METANET宏观交通模型，支持高速公路网络的快速仿真、校准与坡道计量控制； 在同一网络结构和统一输入下同时实现两种模型，并提供可插拔的坡道计量控制接口（如ALINEA、METALINE）与滑动窗口校准机制，首次实现两模型在同一框架下的可比性与高效运行； 采用Python与pip安装的模块化设计，利用离散细胞传输理论与第二阶动力学方程，使用符号非线性函数表达、滑动窗口校准、梯度友好的结构，结合ALINEA与METALINE等控制器实现； 未具体给出公开数据集，但框架支持与实测探测器（环形、雷达）数据配合校准与验证，适用于基于道路交通检测器的实测数据； 通过在相同需求输入下对比两模型的仿真结果与坡道计量策略效果，仿真运行时间低于1秒，展示了模型差异和控制器对行程时间的显著改善； 仅支持CTM和METANET两模型，网络特征（如分流点、车道变换）有限；缺乏更高阶模型与复杂控制策略的实现；对真实数据的依赖和对微观细节的忽略是其主要局限。

---

## 600. TurnMaster: A Synthetic Spoken Dialogue Benchmark for Voicebot End-Of-Turn detection

**arXiv ID:** 2612.05554 | [PDF](https://arxiv.org/pdf/2612.05554v1)

**作者:** Camille Lavigne `[一作]` (Orange research), Jean-Emile Dartois `[通讯]` (Orange research)

**关键词:** `Artificial Intelligence` `Classification` `Audio` `Benchmark`

未提供 未提供 未提供 未提供 未提供 未提供

---

## 601. SpikeRSI: Recursive Self-Improvement for Spiking Neural Network Design

**arXiv ID:** 2612.05516 | [PDF](https://arxiv.org/pdf/2612.05516v1)

**作者:** Wangcheng Tao `[一作]` (National University of Singapore), Weng-Fai Wong `[通讯]` (National University of Singapore)

**关键词:** `Artificial Intelligence` `Neural Architecture Search` `Spiking Neural Network` `Large Language Model` `Image` `Video`

提出了一种递归自我改进的搜索框架，利用尖峰神经网络的 spike‑level 诊断来改进模型和搜索过程。 将递归自我改进（RSI）引入SNN设计，实现了面向资源约束的“有眼光”搜索，并在程序级别上调整神经元、门控、时间处理等。 结合大语言模型作为变异操作、尖峰级诊断、Pareto 前沿选择、资源感知目标以及自我改进的搜索策略。 在 DVS128 Gesture、CIFAR10‑DVS、CIFAR‑10、CIFAR‑100 四个事件与静态图像数据集上评估。 与 FunSearch、EoH、OpenArchEvo 三个 LLM 驱动程序搜索基线在相同预算 100 份候选模型下比较，在硬约束下提升 6.5–19.7 分准确率，软约束下将 SynOps 降至原模型的 6–13%，总体分数领先。 仍受限于固定的 LLM 生成能力、搜索预算与训练时间、以及仅在特定资源约束下的通用性，且对更大规模或多任务环境的适应尚待验证。

---

## 602. Do Fandoms Have a Voice? Tracing Stylistic Conventions Across Fan Communities and Genre Norms

**arXiv ID:** 2612.05528 | [PDF](https://arxiv.org/pdf/2612.05528v1)

**作者:** Marc Barcelos `[一作]`, Mia Jacobsen `[通讯]` (Aarhus University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Text`

对近17,000篇AO3粉丝小说进行风格分析，构建10个因子来刻画作者声音，并比较不同粉丝社群和成熟度标签的写作风格差异。 首次将因子分析与多项式逻辑回归相结合，用可解释的10因子探究社群与个人作者声音的交互，揭示写作风格随时间的趋同与波动；同时对成熟度标签的写作风格进行细粒度对比。 使用71项词汇、句法、结构、情感等风格特征，进行探索性因子分析（EFA）生成10个潜在因子，再用多项式逻辑回归预测粉丝社群与成熟度等级。 采集AO3平台的约17,000篇文本，包含5个具体粉丝社群（HP、LOTR、PJ、RPF、MAG）以及随机样本；并按成熟度标签划分。 通过5折交叉验证的多项式逻辑回归，粉丝社群预测准确率约39%，宏观ROC‑AUC≈0.74；成熟度标签预测准确率≈42%，宏观ROC‑AUC≈0.69。性能虽优于随机，但对某些社群/标签仍不佳。 局限包括仅涉及英语西方作品、因子方差解释率仅54%、因子间相关导致解释偏移、缺乏作者重复测量控制、以及对非西方文化与语言的普适性未知。

---

## 603. AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression

**arXiv ID:** 2612.05524 | [PDF](https://arxiv.org/pdf/2612.05524v1)

**作者:** Yuchao Gu `[一作]` (Nvidia), Han Cai `[通讯]` (Nvidia)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Diffusion model` `Flow-based Model` `Ordinary Differential Equation` `Image` `Video` `Text` `Audio` `Multimodality`

开发了一种名为AnyFlow 2.0的单阶段扩散蒸馏框架，统一了轨迹回归和分布匹配的监督； 创新点在于引入分布轨迹回归（DTR）和连续曲率头，使速度回归与分布匹配在同一学生状态上并行，并通过参数化伪分数与局部重噪解决外推误差和分布混合问题； 采用了轨迹基蒸馏、分布匹配、参数化伪分数、连续曲率头、局部重噪、速度回归、ODE 路径一致性等技术，并通过联合训练实现两种监督的协同作用； 在文本、图像、视频和音频混合任务上使用FLUX.1‑Dev、FLUX.3‑Base、Wan2.1‑T2V‑14B、H3‑T2VA、H3‑Ref2VA、SolarWM‑H3、SolarRenderer‑H3等数据集进行无监督蒸馏； 与π‑Flow、SMD、PDD、rCM、AnyFlow等基线在OneIG‑Bench、DPG‑Bench、GenEval、VBench、V‑JEPA 2、VideoMAE等指标上对比，4 NFE生成下AnyFlow 2.0在多任务中达到或接近教师模型，显著提升多样性与音视频对齐性能； 局限性包括训练成本高（需在线训练伪分数模型）、仅在4 NFE评估，缺乏对1–2 NFE极低预算下的系统分析。

---

## 604. Beyond Competence: On the Delegability of Expert Work to AI Agents A Study in Clinical Research

**arXiv ID:** 2612.05529 | [PDF](https://arxiv.org/pdf/2612.05529v1)

**作者:** Yao Wang `[一作]` (City University of Hong Kong), Jun Yan `[通讯]` (City University of Hong Kong)

**关键词:** `Artificial Intelligence` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Biomedical Data` `Tabular` `Time Series` `Electronic Health Records`

本文通过构建“Clinical Study Reproduction Benchmark”，让三种大型语言模型在不同配置（General、+Context、+Context+Procedure）下复现18项已发表临床研究的患者队列和表一，研究了专家工作是否可委托给AI代理，并探究了“能力障碍”（competence barrier）与“裁量障碍”（discretion barrier）的影响； 创新点在于：①首次以可量化的基准任务（复现已发表临床研究）评估AI代理的委托可行性；②引入“能力障碍”和“裁量障碍”两类障碍框架，区分模型能力与任务开放性对委托的限制；③发现更强模型和工程化可降低能力障碍，但裁量障碍仍与任务本身相关，需通过场景、裁量和抽象层级来解决； 使用技术包括：大型语言模型（GLM‑5.2、GPT‑5.5、Opus‑4.8）+代理框架（Codex、Claude Agent SDK），精心编写的上下文材料（数据库手册、技能包、验证查询代码）以及程序化步骤与门控逻辑； 数据集为MIMIC‑IV（约36万患者、9万ICU住院），以及18项公开临床研究的原始论文内容，用于生成任务描述和基准表一； 对三种模型、三种配置共九种组合，使用F1分数（按研究和运行平均）进行比较；General配置已达65–82的F1，+Context在GPT‑5.5上提升≈10，+Context+Procedure对不同模型影响相反，说明工程化对模型依赖性； 局限性包括：仅覆盖单一数据库和18项研究，未评估开放研究任务；仅测试了有限的能力障碍手段（单一门控程序），可能未捕捉全部裁量点；实验规模有限，无法得出普适定律；

---

## 605. Tuning the Tuner: The Hyper-Hyperparameter Sensitivity of AutoRL

**arXiv ID:** 2612.05591 | [PDF](https://arxiv.org/pdf/2612.05591v1)

**作者:** Jacob Adkins `[一作]` (University of Alberta), Adam White `[通讯]` (University of Alberta)

**关键词:** `Machine Learning` `Reinforcement Learning` `Hyperparameter Search` `Optimization`

本文对自动超参数优化（AutoRL）在强化学习中的敏感性进行首次经验研究，重点评估SMAC3+Hyperband在调优PPO时的超超参数（hyper‑hyperparameters）对性能稳定性的影响。 创新点在于将超参数敏感性概念扩展到超超参数层面，提出了量化跨环境敏感性的度量Φ，并通过大规模实验揭示SMAC3+Hyperband虽然能降低敏感度，但显著牺牲单环境调优性能，并且计算成本高达普通PPO训练的约96倍。 使用的主要技术包括SMAC3贝叶斯优化、Hyperband多阶精度策略、PPO算法、ARLBench库、随机搜索、Spearman相关分析、fANOVA方差分解以及对多环境的交叉与单环境性能比较。 实验数据集涵盖八个经典控制与Brax MuJoCo仿真环境（Acrobot、CartPole、MountainCar、Pendulum、Ant、HalfCheetah、Hopper、Humanoid），并在Brax环境下分别使用3M和50M步训练预算，总计12个（环境，预算）组合。 与传统的随机搜索PPO调优相比，SMAC3+Hyperband在降低跨环境敏感度方面取得约60%改善，但在单环境最优性能上相对更低；在整体12环境平均比较中，SMAC的优势取决于对发散运行的处理方式，且其效益受限于高计算成本。 主要局限包括：仅评估单一AutoRL算法（SMAC3+Hyperband）和单一RL算法（PPO）；超超参数空间有限（仅7维，64配置）；环境覆盖范围有限（8种，且大多为可观测、奖励密集任务）；并且实验规模巨大，难以进一步扩大。

---

## 606. SoK: Understanding the Gap Between Jailbreak Evaluation Scores and Attack Effectiveness

**arXiv ID:** 2612.05583 | [PDF](https://arxiv.org/pdf/2612.05583v1)

**作者:** Yuanwei Wu `[一作]` (Nanjing University), Sheng Zhong `[通讯]` (Nanjing University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Review/Survey Paper`

系统化综述并构建统一的反越狱评估框架； 提出匹配评估维度与目标、验证判定与证据、保持比较一致性的三大设计要求； 利用提示式LLM判断、训练型评估器、Token概率、规则匹配、相似度与学习判别、资源计数及混合方法； 基于AdvBench 520个恶意任务、Gemma 3 12B IT 与 Qwen2.5 7B Instruct 两大模型的实验数据； 通过对比多种攻击（AutoDAN、GCG、PAIR、DeepInception、FlipAttack、ECHO、Response Attack 等）在任务完整性、危害性与相关性等维度的评估，发现不同指标下优势并不一致； 评估易受指令注入、评判鲁棒性不足、分数与质量不匹配、风险归因模糊等局限，需进一步完善判定与证据链条。

---

## 607. EditableWorlds: Editing Infinite Diffusion Worlds Without Retraining

**arXiv ID:** 2612.05581 | [PDF](https://arxiv.org/pdf/2612.05581v1)

**作者:** Vardhan Dongre `[一作]` (University of Illinois Urbana-Champaign), Dilek Hakkani-Tür `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Graphics` `Generation` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Image`

提出 EditableWorlds 框架，利用扩散模型生成的世界通过种子+有序编辑历史实现本地持久编辑，无需重新训练。 通过将编辑记录与种子结合，使编辑局部化、可重放、缓存重用，并在保持外部区域不变的同时实现高质量的融合。 采用多尺度 Terrain Diffusion、掩码合成、局部窗口增量更新、自然语言解析为编辑指令等技术。 评估使用 Terrain Diffusion 生成的地形（多种编辑半径）、在 Minecraft 生成的世界以及 Stable Diffusion 画布；并进行人工感知实验。 与全重生、硬粘贴、羽化粘贴、SDEdit 等方法对比，Edit‑edge 分数降低约 50%，边界分数显著提升；局部更新仅生成 81%–99% 更少窗口；在 Minecraft 任务中提升技能/物品获取率并加速完成。 仅适用于高度场/地形编辑，对其它游戏属性（如生物群系、方块状态）支持有限；窗口切割或批处理时可能导致一致性差异；大范围编辑收益相对减少。

---

## 608. Gated Fusion of DINOv3 and Radiomics for Clear Cell Renal Carcinoma Classification

**arXiv ID:** 2612.05576 | [PDF](https://arxiv.org/pdf/2612.05576v1)

**作者:** Yuan Liang `[一作]` (Research Ireland Centre for Research Training in Machine Learning), Abraham Campbell `[通讯]` (University College Dublin)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Transformer` `Image` `Tabular` `Multimodality` `Computed Tomography`

研究了将冻结的 DINOv3 特征与放射组学特征通过病人特异门控融合来识别清晰细胞肾透明细胞癌与其他肾组织的差异； 创新点在于提出并评估门控机制对图像与放射组学特征的自适应加权，比较其与直接拼接的性能与解释性，并结合 SHAP 与 IG 对模型进行细粒度解释； 使用的技术包括冻结的 DINOv3 ViT‑B/16 与 RadioDINO，PCA 降维 32 维图像特征，73 维放射组学特征，MLP 分类器，门控权重学习，AdamW 优化，class‑weighted cross‑entropy，SHAP 与 integrated gradients 解释； 数据集为 KiTS23 内部 396 病例（分为 237 训练、99 验证、60 测试）和 111 个外部病例（TCGA‑KIRC、TCGA‑KIRP、TCGA‑KICH），共 111 ccRCC 病例； 通过与图像单独、放射组学单独、拼接、RadioDINO、3D ResNet‑18 等多种基线模型比较，门控融合在内部测试集上取得 AUC 0.779、外部 0.862，略高于拼接但差异不大，且在 AP 上也表现优于单一图像模型； 局限性包括内部测试样本量小、未在训练+验证集上重新训练、缺乏不同 CT 相位和多中心泛化验证，门控对性能提升有限且受限于数据与模型选择。

---

## 609. Agentic Hill Climbing: Test-Time Policy Optimization for Robot Learning

**arXiv ID:** 2612.05579 | [PDF](https://arxiv.org/pdf/2612.05579v1)

**作者:** Wenxuan Yuan `[一作]` (Nanyang Technological University), Xiaoyuan Cheng `[通讯]` (University College London)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Agentic AI` `Stochastic Differential Equation`

本文提出 Agentic Test-Time Policy Optimization，利用通用代理在测试时对机器人策略进行本地修正，然后通过强化学习将成功修正嵌入基础策略，使其能够在不需要实时代理干预的情况下执行任务。 创新点在于将代理的推理和外部知识在测试时用于生成新的经验，而非实时控制；通过单块动作修正与模拟器验证实现计算可扩展的改进，并用代理的打分规则驱动策略学习。 使用了代理驱动的模拟器、局部动作编辑、代理评分法则、Flow-GRPO 强化学习框架以及逆向 SDE 的策略更新。 评估数据集包括 LIBERO-Plus、RoboCasa、RoboTwin 2.0 的仿真任务，以及六个 NexArm 实物抓取与操作任务。 与 SFT、OpenVLA-OFT+、SRPO 等后训练基线对比，在 LIBERO-Plus、RoboCasa、RoboTwin 上实现了 10–30% 的成功率提升，单块修正与代理接管相比，在成功率相近但计算与成本显著更低。 主要局限是策略对代理产生的经验吸收有限，若多轮搜索未加入 KL 正则会出现灾难性遗忘；此外，单块修正无法处理所有全局错误。

---

## 610. Instance-Annotated Pseudo-Neuron Image Synthesis via GAN-Diffusion model for Superior Instance Segmentation

**arXiv ID:** 2612.05552 | [PDF](https://arxiv.org/pdf/2612.05552v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 611. Design and Evaluation of a Generative AI-Supported Feedback System in Electrical and Electronic Engineering

**arXiv ID:** 2612.05548 | [PDF](https://arxiv.org/pdf/2612.05548v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Emerging Technologies`

---

## 612. See, Plan, Act: Aligning Task Progress and Action Execution in GUI Reinforcement Learning

**arXiv ID:** 2612.05569 | [PDF](https://arxiv.org/pdf/2612.05569v1)

**作者:** Run Liu `[一作]` (Institution1), Xiaobin Hu `[通讯]` (Institution2)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Vision-Language-Action Model` `Image`

暂无可用信息 暂无可用信息 暂无可用信息 暂无可用信息 暂无可用信息 暂无可用信息

---

## 613. Minihyper Denominators and Attainable Divisibility Defects of Griesmer and AntiGriesmer Codes

**arXiv ID:** 2612.05575 | [PDF](https://arxiv.org/pdf/2612.05575v1)

**作者:** Guanghui Zhang `[一作]` (Suqian University), Shuhua Liang `[通讯]` (Suqian University)

**关键词:** `Information Theory`

研究在有限域上的线性码中，最小超平面表示与权重分布的定量关系，并给出所有可实现的缺陷谱； 提出了关于最小分母与权重可整除性的新定理，利用追踪对偶与Denniston极弧构造了最优构造，解决了Landjev‑Vandendriessche的锐度问题； 采用有限几何、对偶平面、追踪配对、超平面系数表示与列多重集等组合数学技术； 本文无实验数据，全部为理论证明与构造示例； 与以往仅给出下界或特例的工作相比，本文给出完整的最小分母与缺陷范围，并通过构造证明达到下界； 局限于全长线性码，且对高维中非零最后一位情况的缺陷谱仍有未解决的开放问题。

---

## 614. DP-Bits: Bounding the Influence of Untrusted Data on AI Agent Planners with Priced Guidance

**arXiv ID:** 2612.05556 | [PDF](https://arxiv.org/pdf/2612.05556v1)

**作者:** Nils Lukas `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Tameem Bakr `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI` `Transformer` `Large Language Model` `Text`

提出 DP‑Bits，一种通过给每个不可信数据源设定比特预算并在计划器与读者之间使用定价指导来限制影响的安全-by-design 代理规划器防御。 创新点在于：①用比特预算对信息流进行可证明的上限；②结合定价指导、差分隐私滤波与预算累计，形成对任何自适应攻击者的单向影响上限；③提供可证书化的安全保证而不依赖于特定提示长度或文本长度。 技术核心包括：定价指导（Priced Guidance）用于测量答案的惊奇度；差分隐私概念的预算滤波器用于累计信息量；有限答案混合与采样保证答案在预算内；以及在代理框架中实现的问答与预算扣减机制。 使用 AgentDojo 与 AgentDyn 两个基准数据集，对多种 Qwen 语言模型（4.5B、3.8B、3.6B、3.5B、4 Max）进行实验。 与静态规划器、Twin Agent（提示式）、无防御等基线对比，DP‑Bits 在相同或更低预算下可解 27–53% 的 AgentDyn 任务，并将自适应攻击成功率降至 0–3%（相比 10–25% 的提示式方法），同时保留大部分无防御的任务成功率；在 AgentDojo 上表现接近无防御。 局限包括：①对工具调用中未读取的 handle 值仍需额外策略；②预算选择需手工设定，较大预算导致证书计算成本显著上升；③依赖读者模型的 token 概率，某些 API 不支持；④在某些攻击场景下，仍可通过 handle 传递恶意值；⑤对不同模型的鲁棒性依赖实验环境，未覆盖所有真实部署情形。

---

## 615. Tight Bounds for Online TSP on the Half-Line

**arXiv ID:** 2612.05526 | [PDF](https://arxiv.org/pdf/2612.05526v1)

**作者:** Tianhang Lu `[一作]` (Southern University of Science and Technology), Shengcai Liu `[通讯]` (Southern University of Science and Technology)

**关键词:** `Data Structures and Algorithms` `Optimization`

研究半轴上的在线旅行推销员问题（TSP）并证明了在已知释放时间的情况下，最优确定性竞争比为唯一正根 c≈1.6588，并给出了能够达到此比值的算法。 创新点包括：① 用单一代数数值（c）精确确定最优竞争比；② 证明只需最多四个请求即可构造下界；③ 设计了基于预抢占旅行、等待控制和窗口机制的在线算法，并给出严格的数学证明和代数证书。 使用了离散事件模拟、代数不等式分析、窗口约束、预抢占路径、时间/位置双重递推以及精确的代数证明（含多项式时间的算术运算）。 本工作完全是理论性的，没有使用真实数据集；所有结论都在抽象的请求序列上证明。 通过竞争比（competitive ratio）与离线最优解的比较评估性能。最终得到的竞争比为约 1.6588，已达到最优；算法复杂度为 O(n²) 算术操作，存储 O(n)。 限制：仅适用于确定性在线算法；仅针对半轴（非负实数轴）而非一般度量空间；未讨论随机化竞争比，随机算法的最优竞争比仍是开放问题。

---

## 616. Constrained Search Spaces for Cost-Efficient Video Understanding Harnesses

**arXiv ID:** 2612.05546 | [PDF](https://arxiv.org/pdf/2612.05546v1)

**作者:** Donghyeon Choi `[一作]` (Korea University), Kyong Hwan Jin `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

在固定视觉预算下，设计并搜索可编辑的技能图（VideoHarness-SPACE），通过视觉语言模型与可复用的观察记录，实现帧选择、观察存储与重访，同时使用验证器保证每条执行路径不超预算。 创新点在于提出了预算认证的可搜索技能图空间，支持条件分配、参数化技能、Typed 输出重用和运行时检查；并通过仅调节图结构与参数而非更新模型权重，获得更高效的视觉资源分配。 使用Qwen3.6-27B和Qwen3-VL-8B-Instruct等视觉语言模型，集成SigLIP、SAM、Depth Anything V2等视觉技能；通过UCB启发式搜索、Claude Opus 5.5 proposer生成并评估图；验证器对所有输入组合进行静态与动态预算检查。 搜索集包括STAR、Perception Test、NExT-QA、TGIF-QA、EgoSchema、Video-MME medium；最终评估集为STAR validation、MVBench、Video-MME short/long、MLVU，共计15,072道问题。 在15,072个问题上，与Uniform-64、Video-RSI、WeakFT、CardinalityLedger等基线对比，VH-SPACE平均准确率76.14%，比Uniform-64高0.96个百分点；在Qwen3-VL-8B-Instruct上提升1.52点；同时模型调用数下降近10倍、估计LM计算量仅略高于Uniform-64。 限制包括：评估仅覆盖完整图系统，缺少单独组件消融；固定技能库与输入类别限制了表达能力；预算验证不包含视觉编码与场景记录提取的实际计算；未单独剖析UCB选择或场景提示对性能的具体贡献。

---

## 617. Quotient-Linear MRD Codes on Circular-Shift Registers

**arXiv ID:** 2612.05521 | [PDF](https://arxiv.org/pdf/2612.05521v1)

**作者:** Ziyang Chen `[一作]` (Tsinghua University), Qifu Tyler Sun `[通讯]` (University of Science and Technology Beijing)

**关键词:** `Information Theory`

本文提出一种统一理论，描述如何在固定长度循环移位寄存器上构造、编码和解码基于商模的最大秩距离（MRD）码，并给出了最优包大小、系统化编码递推与可逆性证明。 创新点包括：① 用商模h|x^L‑1完全刻画包大小与距离限制；② 通过连续幂评估得到最优MRD码并给出唯一解码方案；③ 提出无矩阵求逆的“递推编码”实现系统化编码，显著降低XOR门数和深度；④ 通过“余数-算术”将任意系统化K‑线性码实现为循环移位编码；⑤ 构造了一个稀疏三项式无限二进制族，提供更高效的硬件实现。 主要技术包括：循环移位寄存器的代数模型（R_L=F[x]/(x^L‑1)→A_h=F[x]/(h)），线性化多项式评估，Frobenius映射与连续幂递推，汉密尔顿定理/霍恩分解用于可逆性证明，余数-算术与Chinese Remainder Theorem实现分段解码，最终硬件实现中使用XOR门计数与层深分析。 实验基准使用合成的二进制/多进制包，取 L∈{5,11,13,15,45,135,143,255}、J∈{4,10,12,90,142,240} 等，未使用真实数据集；通过对比不同编码实现（S‑transform、Direct1/2、递推编码、全局对偶共享等）的XOR门数和深度进行评估。 与传统直接编码器相比，递推编码在小规模基准上可减少 6.9%–70.8% 的XOR门数，深度比S‑transform+Direct2更浅；在大规模包（J≥90）时，递推编码比全局对偶共享多达 2.74–6.30 倍的门数；解码方面，连续幂MRD码可通过并行或分级的Gabidulin解码实现距离 ⌊(n‑k)/2⌋ 的唯一解码。 主要限制在于：① 需要 h 的所有不可约因子度至少为 n；② 递推编码仅适用于连续幂或满足 Frobenius 步长与因子度互素的评估点；③ 需要商模结构，若寄存器长度 L 与 q 不满足可分解条件，无法实现最优包大小；④ 对高阶重复因子或非平方自由的商模，代码可能不具备可逆性或需要更复杂的解码；⑤ 仅覆盖线性/可逆接口的循环移位实现，无法直接推广到非线性或非乘法保持的接口。

---

## 618. Selecting Meaningful Images: The Importance of Global and Local Visual Cues in EQA

**arXiv ID:** 2612.05580 | [PDF](https://arxiv.org/pdf/2612.05580v1)

**作者:** Bart Verhoef `[一作]`, Ronald Poppe `[通讯]` (Utrecht University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Image` `Video` `Multimodality`

本文提出一种混合框架，利用全局场景信息与局部目标对象信息实现EQA中的帧选择，提升问答准确性。 创新点在于将全局语义相似度与基于LLM的对象提取相结合，形成三模态（OC‑NLP、OC‑LLM、SC）筛选器，并在不依赖导航的EM‑EQA任务中实现帧数大幅压缩。 技术包括：Llama‑3.1‑8B‑Instruct用于LLM对象抽取；OWL‑v2基准对象检测；Prism‑DinoSigLib7b用于全局场景嵌入；多模态GPT4‑o进行最终问答生成。 使用OpenEQA EM‑EQA（ScanNet）数据集，共1079个问题，涵盖对象识别、定位、属性、空间理解、状态识别等七大类。 与基线GPT4‑V（50帧）对比，所提方法在所有类别上均有提升，平均准确率从55.3%提高到70.8%，提升幅度达15.5个百分点，逼近人类水平（86.8%）。 局限在于假设单帧即可包含回答所需全部信息，缺乏多帧空间推理与视角感知，导致对跨视角、相对位置类问题的处理仍不理想。

---

## 619. Refuting the Set Cover Conjecture via Decision Sparsification

**arXiv ID:** 2612.05587 | [PDF](https://arxiv.org/pdf/2612.05587v1)

**作者:** Lin Chen `[一作]` (Zhejiang University), Guochuan Zhang `[通讯]` (Zhejiang University)

**关键词:** `Data Structures and Algorithms`

构造了一个决策稀疏化器（decision sparsifier），将任意给定的 Set Cover 实例在宽度 k 固定的情况下拆分成约 2^ε n 个子实例，每个子实例仅包含 O_k,ε(n) 个集合；随后将每个子实例化为 3‑SAT 并利用稀疏 3‑SAT 的子指数算法，得到 2^o(n) 时间；对宽度随 n 增长的情况，使用所有权多项式（ownership polynomial）和有理插值技术，进一步实现固定宽度、亚对数宽度以及对数宽度 (k ≤ 0.0169 log n) 的子指数算法，并给出随机一侧误差版本。 ①首次给出针对 Set Cover 的决策稀疏化定理；②证明 Set Cover Conjecture（Cygan 等）在所有固定宽度下是错误的；③将稀疏 3‑SAT、所有权多项式与有理插值巧妙结合，实现宽度随 n 递增时仍能保持 2^o(n) 运行时间；④通过标签、过滤和共享线性形式实现对大规模实例的高效计算。 主要技术包括：决策稀疏化器（通过最小覆盖的子集恢复与超图 clique 结构）；稀疏 3‑SAT 子指数算法；所有权多项式与 Rational Interpolation（OpenAI 及 Claude 的方法）；标签化、过滤、共享线性形式和字符 2 下的平方零运算；以及组合概率论与信息论（熵）分析来控制列表大小与复杂度。 本工作为理论论文，未使用真实数据集；所有实验与验证均在理论模型与假设下完成，主要通过 Lean 4 形式化验证证明。 与 Cygan 等提出的 Set Cover Conjecture 以及之前关于宽度限制的下界相比，本工作给出了 2^o(n) 的上界，显著突破了固定宽度下的极限；在亚对数宽度情况下实现了完全确定性的子指数算法；在对数宽度 (k ≤ 0.0169 log n) 的随机一侧误差版本实现了接近 2^n 的常数因子 0.999993；整体性能优于之前已知的 2^(1-δ)n 时间下界。 局限性包括：对数宽度下的随机算法仅支持 k ≤ 0.0169 log n；对更大对数宽度的固定节省仍未实现；对宽度不受限制的情况仍未突破；对多组标签和过滤器的概率分析依赖于大量随机假设；实现复杂度高，尚未给出实证实验；未来需进一步改进参数或算法以覆盖更广阔的宽度范围。

---

## 620. Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval

**arXiv ID:** 2612.05551 | [PDF](https://arxiv.org/pdf/2612.05551v1)

**作者:** Shu Zhou `[一作]` (Nanjing University), Hao Wang `[通讯]` (Nanjing University)

**关键词:** `Information Retrieval` `Retrieval` `Compression` `Computational Efficiency` `Transformer` `Contrastive Learning` `Text`

研究在内存受限的密集检索系统中，如何在维度、量化精度、模型规模、语料规模和索引策略等维度上分配字节。 提出基于位数的扩展缩放法则，将检索损失拆分为有效表示容量和低位失真底线，从而预测高维低精度与低维高精度的性能差异，并说明在域外、语料扩展等场景下的最优配置。 使用对称标量量化、二值化、PQ、OPQ、JPQ等量化技术，投影训练、对比熵损失、BERT/ e5/ bge 等深度编码器，以及 HNSW、IVF-PQ、OPQ-IVF 等 ANN 索引。 在 MS MARCO、TREC DL、BEIR 子集、Legal QA、Paper Retrieval 等多域数据集上进行评估。 在相同原始向量存储（内存）下比较不同维度-精度组合，发现 int8 通常优于 fp16，int4 仅在内存极紧时有竞争力；低精度在域外和大规模语料中导致排名显著退化，且量化误差与排名指标高度相关。 局限包括对称标量量化建模较为细化，未充分覆盖更复杂的量化或硬件加速方案；低精度在高维大语料下的近似错误尚未完全解释；实际部署还需权衡索引构建与查询延迟。

---

## 621. Mathematical AI-Feedback Map: Making Expert Diagnostic Reasoning Visible in Engineering Mathematics Assessment

**arXiv ID:** 2612.05542 | [PDF](https://arxiv.org/pdf/2612.05542v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 622. Spectral Components Require Distinct Coefficients

**arXiv ID:** 2612.05565 | [PDF](https://arxiv.org/pdf/2612.05565v1)

**作者:** Sunho Lee `[一作]` (Korea University), Kyong Hwan Jin `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Mixture of Experts` `Large Language Model` `Vision Language Model` `Image` `Text` `Benchmark`

在固定的任务结构正交基上对谱分量逐一加权，完成多任务专家模型的合并，既消除了正交化后残留的专家差异，又不需要联合再训练。 ① 量化并说明跨任务正交化后仍存在的专家差异；② 提出基于谱分量的逐组件权重学习，并用专家预测在无标签校准集上对齐合并模型；③ 在固定正交基下学习每个分量的系数，避免了方向改变。 SVD截断保留主分量、Polar正交化、逐组件权重学习、以KL对齐专家与合并模型的预测、Adam优化、无标签校准数据驱动的专家对齐目标。 视觉：CLIP ViT-B/32、ViT-B/16、ViT-L/14 在 8、14、20 个任务的基准（Cars、DTD、EuroSAT、GTSRB、MNIST、RESISC45、SUN397、SVHN、CIFAR100、STL10、Flowers102、Oxford‑IIIT Pet、PCAM、FER2013、EMNIST、CIFAR10、Food101、FashionMNIST、RenderedSST2、KMNIST）。
语言：MergeBench 5 个领域专家（指令、数学、安全等）在 Llama‑3.2‑3B 与 Llama‑3.2‑3B‑Instruct 上。 与数据自由方法（Task Arithmetic、TSV‑M、ESM 等）、校准方法（Expert Merging++、ESM）以及测试时自适应方法（AdaRank、SWIM‑Merging）在同一无标签校准协议下比较。结果表明，本文方法在所有九个视觉设置中均获得最高准确率，Normalized Accuracy 分别提升 3.2、4.0、6.3 百分点；在 MergeBench 上也取得最高平均分，尤其在指令、数学与安全子任务上显著领先。 需要每个任务的校准样本和对应专家模型的预测，无法在无专家可用的场景下直接使用；实验仅在 3B 参数的 LLM 与 CLIP 视觉模型上验证，未探讨更大规模模型；对校准‑部署分布漂移的鲁棒性尚未评估；方法未联合学习正交保留旋转，仍有改进空间。

---

## 623. SteelYourHeart: Catching LLMs Taking Shortcuts in Vulnerability Detection

**arXiv ID:** 2612.05531 | [PDF](https://arxiv.org/pdf/2612.05531v1)

**作者:** Run Hao `[一作]` (Aarhus University), Zhuoran Tan `[通讯]` (University of Glasgow)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

构建了一个包含195个被不完整安全检查修补后仍存在漏洞的案例集合，并评估大型语言模型在检测与补丁评审中的表现。 提出了“解释感知”评估协议，既评分可疑判定也评分模型给出的理由是否对应已被第二次修补关闭的绕过路径，从而揭示模型在判断安全检查完整性时的“捷径”行为。 使用自然语言处理模型（Gemini、Claude Sonnet、GLM、DeepSeek）作为被测模型，利用 Gemini 3.6 Flash 作为判定者来评判模型的解释是否匹配参考绕过理由。 利用从 GitHub Advisory Database 抽取的 195 个案例（涵盖 24 种漏洞类别）和对应的第一次与第二次修补补丁，构成了“SteelYourHeart”基准。 对比四个模型的检测与补丁评审准确率，最高检测正确率为 71.3%（Sonnet），补丁评审最高为 77.9%；但在两种任务中都存在大量“误判为安全”且多为未实际测试安全检查的“捷径”错误，说明仅凭判定结果无法充分评估模型安全性能。 局限性包括仅包含已知漏洞（无安全正例）、缺乏跨仓库搜索能力、评判者（Gemini）对自然语言解释匹配的主观性、以及对较新漏洞的识别能力不足。

---

## 624. ISSES: Real-Time Visualization of Solvent-Excluded Surfaces via Image-Space Construction

**arXiv ID:** 2612.05543 | [PDF](https://arxiv.org/pdf/2612.05543v1)

**作者:** Donggang Jia `[一作]` (King Abdullah University of Science and Technology), Ivan Viola `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Graphics` `Computational Efficiency` `Mesh` `Biomedical Data`

提出了一种基于图像空间的溶剂排除表面(ISSES)构造方法，能够在观看视角下仅构造可见表面。 创新点在于利用范德华深度图和几何支持球实现对可见原子集合的保守裁剪，证明保留所有能形成或裁剪可见补丁的原子，并在此基础上构造解析补丁。 使用了GPU并行计算、解析补丁生成与光线求交、OpenGL/GLSL渲染等技术，配合空间索引和多线程加速。 评估数据集包括Sec61转运蛋白、染色体组装、微管末端、HK97和P22大蛋白壳体等五个大规模分子体系，另外在YiiP传输蛋白上做连续帧验证。 与八种基线方法（CPU增量构造、NanoShaper、SESDF、CB、Visible RS、SiESTA‑Surf、DeepSES等）以及内部控制比较，ISSES在构造速度上比最快基线快1.55–6.28倍，内存使用降低71–93%，且在连续帧下完全匹配真值，误差低于1e‑3Å。 局限在于只能得到当前视角下的可见表面，无法直接提供完整表面用于全局分析；方法仍需重建完整空间索引，对极端大视角变化或高度折叠结构的鲁棒性尚未完全验证。

---

## 625. Detecting Student Misalignment through the Analysis of Interactions with an Educational Chatbot

**arXiv ID:** 2612.05532 | [PDF](https://arxiv.org/pdf/2612.05532v1)

**作者:** Maria-Teresa Segarra `[一作]`, Gr{é}gory Smits `[通讯]`

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Graph Neural Network` `Text` `Graph`

研究提出一种基于教师构建的知识图谱(KG)检测学生在使用教育聊天机器人时的学习偏差，评估学生查询与当前学习材料的知识组件(KC)匹配度。 创新点在于将学习材料、章节与KC及其先决关系编码为可解释的KG，并通过KG权重与前向/后向依赖计算出“对齐度”与“偏离度”，实现透明且可解释的误差定位；相比纯LLM方法，计算成本更低且结果更易为教师解读。 技术手段包括：KG结构化建模（材料–章节–KC关系、predecessor图）、基于向量检索的语义相似度查询(KC提取)，以及利用预定义的KG权重和prepos函数计算对齐度δ；实现采用FAISS索引、Qwen3嵌入、轻量级语义搜索和规则式匹配。 使用了法国工程学院四年级学生的真实交互数据，包含109个查询/材料对；为扩充评测集，还通过将查询与先后两跳材料重新配对产生了112个对齐、211个偏离、20个提前的样本，共计约453个评测实例；KG由55个学习材料、212个章节和282个KC构成。 与LLM基线（Llama3、Qwen3、Mistral-small）及其Chain‑of‑Thought / Self‑Refine版本对比；在KC提取上，KG方法在HIT@4/NDCG@4等指标上明显领先，且单查询推理时间约0.35s，远低于LLM（1.5–25s）；在偏离检测上，KG方法F1=0.858，精确率0.787，召回率0.944，明显优于LLM的精确率0.668、召回率0.855、F1=0.75；整体显示KG方法在准确性与效率上均占优。 限制主要包括：评测集中的大部分“偏离/提前”样本是人工重新匹配的，可能与KG结构共线，导致KG方法相对受益；数据量有限，统计显著性不足；KG中KC粒度细致，导致分配与解释性挑战；缺乏对KC认知层级的建模，难以区分概念与应用层面误差。

---

## 626. ContiStyle3D: Continuous Reference-Guided 3D Stylization with Texture-Color Control

**arXiv ID:** 2612.05511 | [PDF](https://arxiv.org/pdf/2612.05511v1)

**作者:** Kangneng Zhou `[一作]` (Nankai University), Yaxing Wang `[通讯]` (Jilin University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Vision Language Model` `Mesh` `Image`

本文提出一种在TRELLIS结构化潜在空间中实现纹理与色彩解耦、连续控制的3D风格化框架。 创新点在于：①构造纹理增强载体并进行载体条件下的色彩拟合；②通过四个属性端点生成交互感知的双线性潜在表面，实现纹理与色彩独立且连续的混合；③在单一潜在空间内完成端点拟合与中间状态生成，避免额外优化。 主要技术包括：高通频率选择纹理载体、区域路由与参考注意力、颜色残差初始化与高频抑制、载体相对色彩拟合、双线性潜在表面插值，全部在冻结的TRELLIS解码器上进行。 使用了TRELLIS.1、TRELLIS.2以及Hunyuan3D 2.1三种生成骨干，采样了120组内容、纹理、色彩参考组合（共480个端点）进行实验。 通过与MorphAny3D、SADis+TRELLIS、StyleSculptor、DiDE四种基线对比，评估了内容保持（CLIP‑I）、色彩保真（MS‑SWD、C‑Hist、VLM‑C）和纹理一致性（LPIPS、SSIM、VLM‑T）。实验显示本文方法在内容保持、色彩保真和纹理一致性指标上整体优于对比方法，尤其在色彩与纹理解耦与连续控制方面表现更佳。 局限性包括：仅在单一内容物体上做深度评估，未对多对象、多视角及多种随机种子进行全面验证；中间状态仍需解码器生成，运行时成本较高；在结构化潜在空间内的几何保持虽可控但并非完全固定；对高频纹理与色彩交互的解释仍需进一步理论与实验支持。

---

## 627. PvP: Intent-Conditioned Anomaly Detection Against Tool Poisoning Attacks in Agentic AI

**arXiv ID:** 2612.05593 | [PDF](https://arxiv.org/pdf/2612.05593v1)

**作者:** Max de Leeuw `[一作]` (Tilburg University), Indika Kumara `[通讯]` (Tilburg University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Sequential` `Benchmark`

本文提出一种面向Agentic AI的预执行异常检测框架PvP，用来防御工具中毒攻击。 创新点在于将意图条件化的计划对比与参考相对特征相结合，实现不依赖模型内部信息的异常检测，并提供可复用的安全架构。 主要技术包括Plan‑then‑Execute模式、句子嵌入与k‑NN检索上下文、工具身份、语义、对齐和召回等特征工程，以及无监督检测器（LOF、k‑NN、马氏距离）。 使用的实验数据集是由AgentDojo、Taskbench和MCP‑Bench三大基准合成的7,543条正常与3,875条攻击的Agent计划，攻击样本基于MITRE ATLAS框架嫁接。 在与现有防御方法的对比实验中，LOF在5.1% FPR下实现91.7% TPR、AUC‑ROC 0.963，并在未见提示和新任务意图下保持稳健，检测效果随攻击复杂度提升。 局限性包括：数据为合成生成，可能缺乏真实场景多样性；检测依赖稳定的计划生成，难以应对攻击者伪造“正常”工具元数据；且假设初始用户提示为善意，需针对新意图动态重新阈值。

---

## 628. Efficient Generative Video Compression with Causal Latent Modeling

**arXiv ID:** 2612.05520 | [PDF](https://arxiv.org/pdf/2612.05520v1)

**作者:** Chuqin Zhou `[一作]` (Shanghai Jiao Tong University), Guo Lu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Auto Encoder` `Video`

本文提出了一种可实践的因果生成视频压缩框架 CGVC，用以在低比特率下实现高感知质量的实时解码。 创新点包括：①基于因果视频分词器的扩展信息瓶颈以保留更多细节；②轻量级缓存的因果潜在编码实现跨组时域连续性；③统一 I‑/P‑组的单模型编码简化训练与部署。 主要技术包括 LeanVAE 分词器、因果 3D 卷积、空间‑通道‑时域上下文模型（SCCTTX）熵编码，以及端到端的联合训练策略。 使用 OpenVid 训练集，UVG、HEVC 及 MCL‑JCV 进行评估，先在 256×256 预训练后再微调到 512×512。 与传统 VVC/H.265、DCVC、GLC‑Video、DiffVC 等方法比较，CGVC 在 UVG 上 BD‑Rate 降低 91.8%，720p 解码 39.2 FPS（约 5.9× GLC‑Video），计算量减少 79.8%。 局限性包括仍受信息瓶颈约束，高分辨率下 LPIPS 与 GLC‑Video 差距略大，并且在极低比特率下时域连续性仍有提升空间。

---

## 629. EGSplat: Multiview Evidence-Guided Optimization for Sparse-View 3D Gaussian Splatting

**arXiv ID:** 2612.05541 | [PDF](https://arxiv.org/pdf/2612.05541v1)

**作者:** Tanveer Younis `[一作]` (Chinese Academy of Sciences), Zhanglin Cheng `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Gaussian Splatting` `Image` `Point Cloud` `Benchmark`

提出了一种基于原语级多视角证据的稀疏视图三维高斯抛光（EGSplat）框架，用以稳定3D高斯渲染过程并提升稀疏视图的重建质量。 创新点包括：① 计算原语角度支持得分（Angular Support Score）以衡量每个高斯的多视角几何约束；② 通过证据条件化的先验‑数据细化来平衡光度几何更新与原始位置信息；③ 用支持度指导稠密化、剪枝和固定拓扑阶段的透明度衰减；④ 结合原始MASt3R几何框架作为位置参考。 技术核心为：3D高斯抛光渲染、基于MASt3R的几何框架、角度支持得分计算、Adam优化与证据门控、基于视角对齐的可视性判定、稠密化与剪枝策略、固定拓扑阶段透明度调整。 在Tanks & Temples（4视图）、DL3DV-10K（8视图）以及Mip-NeRF 360（12视图）三大稀疏视图基准上进行实验。 与原始3DGS及五个稀疏视图基线（FSGS、DNGaussian、SparseGS、CoR-GS、NexusGS）进行对比；在所有数据集上均获得最高PSNR、SSIM并最小LPIPS，PSNR提升0.4–1.6 dB，显著减少了离轨视角的漂浮、背景崩塌和浮动等视觉伪影。 对框架的局限性：依赖MASt3R几何框架和相机位姿，框架误差会直接影响可视性判断和位置稳定；对窄视角基线的支持度下限低；支持度归一化仅衡量相对强度，无法完全保证几何正确性。

---

## 630. On the Closed-Form (Un-)Solvability of RIS Capacity Optimization in MISO/SIMO

**arXiv ID:** 2612.05518 | [PDF](https://arxiv.org/pdf/2612.05518v1)

**作者:** Juan Vidal Alegría `[一作]` (Lund University), Ove Edfors `[通讯]` (Lund University)

**关键词:** `Information Theory` `Optimization`

研究并阐明在直接信道被阻断的 RIS‑辅助 SIMO（等价 MISO）以及更一般的 RIS‑辅助 MIMO 系统中，容量优化问题是否存在闭式解。 首次给出 N=2 时的全局最优 RIS 配置的闭式表达，并通过 Abel‑Ruffini 定理及 Galois 论证证明 N≥3 时无法通过有限的初等函数闭式表达最优解，进而推广到任意 MIMO 情况。 采用矩阵代数、微分几何（单位模约束的极值条件）、多项式消元与 Sylvester 矩阵、以及群论（Galois 群判定可解性）等理论工具。 无数据集；论文完全基于理论推导与符号计算。 不涉及实验比较；论文通过理论证明指出闭式解的不可行性，未给出数值性能指标。 局限在于只讨论初等函数的闭式表达；若允许使用矩阵特征值/向量等更高阶表达式，仍可能存在可行解；同时结果仅适用于直接信道被阻断的场景，未涵盖非阻断或非线性效应。

---

## 631. Implementation Variability Makes Sepsis-3 an Inconsistent Measuring Model for Early AI Prediction on Clinical Data

**arXiv ID:** 2612.05538 | [PDF](https://arxiv.org/pdf/2612.05538v1)

**作者:** Jan Mackensen `[一作]` (Heidelberg University), Stefan Riezler `[通讯]` (Heidelberg University)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Time Series` `Tabular` `Biomedical Data` `Sequential` `Electronic Health Records`

研究了Sepsis‑3在不同实现方案下产生的标签差异，评估其对早期败血症预测模型性能的影响，并提出通过与专家标注对齐来降低性能损失的方法。 首次将测量理论与方差成分分析相结合，对Sepsis‑3的实现维度（疑似感染定义、器官功能损伤、发病时点等）进行定量分解，揭示无统一最优实现并强调透明实现报告的重要性。 采用线性混合效应模型（LMEM）提取实现变异的方差成分，使用BLUP识别最接近专家标注的实现；构建Transformer‑based时间序列模型进行六小时败血症预测，评估不同标签对模型AUROC和F1的影响。 使用三大公开ICU数据集：SepsisExp（2,511例，包含专家标注）、MIMIC‑III（25,421例）和eICU（69,987例），并在SepsisExp上进行专家对照实验。 对实现方案进行敏感性、特异性、MCC和F1的交叉比较，并计算余弦相似度；在预测任务中对比不同标签训练得到的模型AUROC和F1。实验显示，使用Sepsis‑3标签训练的模型平均AUROC低18点、F1低13点；与专家标签对齐后差距缩小至3 AUROC、2 F1。 实验仅涵盖9种代表性实现，可能不完全覆盖所有组合；结果基于单一ICU中心的专家标注，外推性有限；未探索自动化实现对齐的具体方法，仍需进一步研究如何将规则基方法与机器学习结合以提升泛化能力。

---

## 632. SIREN: Semantic Index for REcognition of aNything

**arXiv ID:** 2612.05574 | [PDF](https://arxiv.org/pdf/2612.05574v1)

**作者:** Haonan Tong `[一作]` (Amap), Huayu Zhang `[通讯]` (Amap)

**关键词:** `Artificial Intelligence` `Retrieval` `Compression` `Transformer` `Large Language Model` `Vision Language Model` `Image`

提出一种将多视角视觉参考压缩成离散语义 ID 的框架，支持高效地定位和拒绝查询图像中的目标。 创新点在于通过端到端学习的离散 SID 作为身份瓶颈，实现一次性编码可缓存的视觉身份，并利用 Gumbel‑Softmax 与条件熵正则化确保 SID 的身份辨别性。 采用 Qwen3.5-4B 作为参考编码器、Qwen3.5-0.8B 作为定位解码器，使用 Gumbel‑Softmax 路由、条件熵约束和滚动窗口估计实现可微分的 SID 生成。 使用四大公开数据集构建 SIREN‑B（GLDv2、MetOA、Museum‑65、MVImgNet）进行评估。 与 GPT‑5.5、Qwen3.7、TWIN 等多模型在 Norm 与 Hard 两个层级下对比，SIREN 在精度 90.4%、召回 78.4%、F1 83.9% 的同时使用 533.2 个查询 token，显著低于基线。 局限在于评测缺乏独立保留集验证，结果受存档一致性的影响，且未测量实际推理速度与内存成本。

---

## 633. Invisible Repair Work in Live Lectures: Where AI Can Augment the Lecturer-Student Loop

**arXiv ID:** 2612.05573 | [PDF](https://arxiv.org/pdf/2612.05573v1)

**作者:** Lai Wei `[一作]` (Hong Kong Polytechnic University), Kenny K. N. Chow `[通讯]` (Hong Kong Baptist University)

**关键词:** `Human-Computer Interaction` `Video` `Text` `Multimodality`

在本科艺术与设计课堂中，通过七对教师-学生双人访谈，系统性挖掘并描述了教师与学生在多模态讲授中进行的隐性“修复”工作，并基于此提出了三类 AI 中介点——提示呈现、修复回馈与多模态连贯支持——以帮助教师及时发现并缓解课堂信息脱节，提升学习体验。 创新点在于：①首次将课堂“修复”视为核心隐性劳动，揭示教师与学生在多模态交互中的协同修复循环；②提出“attachment problem”框架，阐明 AI 应如何插入教师-学生循环而非取代教师；③设计了针对提示、回馈、连贯性的三种 AI 中介实现方案，为后续系统原型提供可行路径。 技术方法主要为质性研究技术：课堂录像、半结构化访谈、对话转录与主题编码；AI 设计层面采用概念模型与用户场景化思考，未实现具体算法。 数据集为七对教师-学生的匹配访谈共14人，涵盖7节约一小时的艺术与设计课堂，所有课堂均使用英文授课，学生为英语第二语言背景。 本研究不包含量化实验或性能评估；比较方法是基于访谈内容对教师与学生的修复行为进行跨对照，得出“紧缩-私下修复”循环等共性模式；因此无可度量的性能指标。 局限性包括：①样本量小，仅来自单一高校的七节课堂，缺乏外部效度；②未记录教师授课经验和课程难度，难以考察经验对修复行为的影响；③缺少实际 AI 原型验证，无法评估所提中介点的实用效果。

---

## 634. Insertable Tensor Representations for Trees in PyTorch

**arXiv ID:** 2612.05561 | [PDF](https://arxiv.org/pdf/2612.05561v1)

**作者:** Dhyan Aranha `[一作]`, Carlos Simpson `[通讯]`

**关键词:** `Logic in Computer Science` `Text` `Benchmark`

本文提出了一种基于PyTorch张量树（ITTR）的第一阶逻辑公式表示，并利用该表示实现了批量化的Robinson给定句子饱和算法，包括分解（factorization）与分辨（resolution）两条规则，旨在充分利用GPU并行计算； 创新点在于将逻辑公式转换为可向量化的张量树结构，设计了批量求解最一般统一（MGU）的并行方法，并通过变量移位（shift）技术解决批量标准化与变量冲突问题，从而实现一次性处理多条句子的高吞吐量SAT求解； 核心技术包括：PyTorch张量树（ITTR）表示、批量化的Martelli‑Montanari统一算法、张量级的分解与分辨规则实现、哈希式轻量级子句消除、GPU并行张量运算与变量移位方案； 实验使用了常见ATP基准集中的CNF句子，例如Vampire、E‑Prover以及公开的CNF基准库中的例子，所有句子均在代码库中以字符串形式给出； 通过tpbench框架与Vampire、PyRes等主流ATP进行对比实验，实验结果显示在GPU上批量化实现能够显著提升吞吐量（相对单句执行提升数倍），在大部分基准实例中达到或超过现有CPU实现的速度； 局限性包括：未实现超位置（superposition）推理，批量统一算法仍包含循环与分支逻辑；对等式的处理仅通过手动加入公理实现，缺乏自动化；在极大规模或高度重复的子句集合中，轻量级子句消除的哈希冲突可能导致误判；

---

## 635. Characterization of free exponential by finitary approximants

**arXiv ID:** 2612.05559 | [PDF](https://arxiv.org/pdf/2612.05559v1)

**作者:** Guillaume Geoffroy `[一作]` (Université Paris Cité), Aymeric Walch `[通讯]` (Université de Toulouse)

**关键词:** `Logic in Computer Science`

提出了一种证明方法，用来判定线性逻辑模型的指数化是否为Lafont结构，并在web模型与概率模型中进行了大量应用。 创新点在于给出通用的证明框架，首次将该框架应用到可积分锥类别（证明其为Lafont）与Köthe空间类别（证明其不是Lafont）上，同时强调了Taylor展开在这些证明中的核心作用。 主要技术包括线性逻辑的指数化理论、Lafont结构判定、Taylor展开的应用以及对web模型和概率模型的具体分析。 本研究属于理论性工作，没有使用传统意义上的数据集，所有结论均来自数学证明与理论推导。 通过对已知证明的复现和新结果的推出来验证方法的有效性；虽然没有传统意义上的性能指标，但展示了方法在不同模型类别中的适用范围和验证效果。 局限性在于该方法主要适用于已构造的web与概率模型，尚未证明其能覆盖所有线性逻辑模型的指数化情况；此外，对更一般类别的指数化证明仍存在挑战。

---

## 636. World as Interface: Unlocking Frontier Agents for Embodied Navigation through Interactive 3D Worlds

**arXiv ID:** 2612.05553 | [PDF](https://arxiv.org/pdf/2612.05553v1)

**作者:** Haifei Liu `[一作]` (Tsinghua University), Yaqing Wang `[通讯]` (Beijing Institute of Mathematical Sciences and Applications)

**关键词:** `Robotics` `Reinforcement Learning` `Agentic AI` `Vision Language Model` `Transformer` `Large Language Model` `Image` `Video` `Point Cloud` `Mesh` `Multimodality` `Benchmark`

设计并实现了3DWorld-Nav，一种训练无关的导航系统，让预训练的前沿代理通过可交互的3D世界界面进行视角控制和视觉指向来执行导航； 创新点在于将持续重建的3D世界作为代理与环境交互的接口，使代理能够主动检视并在同一坐标空间内指向导航目标，从而降低观测整合负担并显著提升导航效率； 技术实现包括nvblox在线RGB‑D融合生成TSDF与Mesh；PCT、GPMP、A*等路径规划与Nav2控制模块；SDK提供视角控制与像素指向；配合预训练的Codex/GPT‑6.1‑Sol等前沿多模模型； 使用四个基准数据集进行评估：RxR‑CE、HM3Dv2 ObjectNav、GOAT‑Bench 和 HM‑EQA； 与多种训练型与训练自由基线对比，3DWorld‑Nav在所有任务上以更高的成功率（SR）、路径效率（SPL）和答案准确率（Acc）领先或与顶尖方法持平，证明训练无关但性能卓越； 局限性包括：对代理交互能力的依赖，部分高能力模型在使用全界面时性能下降；未能精细拆解虚拟检视带来的具体收益；以及对实时性能和硬件资源的一定需求。

---

## 637. Predictive Double Oracle: Learning Strategy Admission to Accelerate Equilibrium Computation

**arXiv ID:** 2612.05665 | [PDF](https://arxiv.org/pdf/2612.05665v1)

**作者:** Surya Murthy `[一作]` (University of Texas at Austin), Ufuk Topcu `[通讯]` (University of Texas at Austin)

**关键词:** `Computer Science and Game Theory` `Reinforcement Learning` `Graph Neural Network` `Graph` `Benchmark`

本文提出了一种基于强化学习的预测双重预言机（Predictive-DO）框架，用来在零和游戏中以更少的迭代次数求解纳什均衡； 核心创新在于将策略入选过程视为马尔可夫决策过程，利用异构信息的演员-评论家（actor‑critic）架构，在训练时使用全局支付矩阵信息而部署时仅依赖局部信息； 技术手段包括基于最佳响应图的图神经网络（GNN）编码、近端策略优化（PPO）学习、以及自适应的warm‑start策略； 实验使用了新构建的 DO‑Gym benchmark，涵盖五类二维零和矩阵游戏（井字棋、连四、Kuhn扑克、分层石头剪子布、随机矩阵），每类训练/验证/测试样本分别为288/96/120； 与传统双重预言机（DO）对比，Predictive‑DO 在所有测试类上迭代次数平均减少 30%–70%，并能在未见游戏族和更大策略空间（最高 512）下保持较好的性能； 局限性包括对训练集分布的依赖（加入随机噪声时性能略降）、在极大规模游戏中仍需较多策略支持时收敛速度下降，以及实现复杂度相对传统 DO 更高。

---

## 638. Online Active Testing: Adaptive Importance Sampling for Unbiased Risk Estimation in Data Streams

**arXiv ID:** 2612.05567 | [PDF](https://arxiv.org/pdf/2612.05567v1)

**作者:** Hugo Schmutz `[一作]` (Aix-Marseille University), Thierry Arti{è}res `[通讯]`

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Optimization` `Image` `Time Series` `Tabular` `Biomedical Data`

提出一种在线主动测试（OAT）框架，在流式环境下通过自适应重要性采样实现无偏风险估计，并给出相应的理论保证。 创新点包括：①在完全在线设置下提供无偏估计与偏差-方差界；②推导最小化预期方差的最优采样策略，基于损失的二阶矩；③结合轻量级代理模型实现可在线更新的采样概率。 技术手段包括自适应重要性采样、方差分析与最优采样推导、代理模型（高斯过程、随机森林等）以及在线正则化常数估计。 实验数据集涵盖：合成基准、图像回归（CellCount）与分类（FashionMNIST）任务，以及真实量子化学分子动力学数据集MELTS Fulvene。 与均匀采样、一次矩采样以及知情标签的 Oracle 进行对比；OAT 在保持无偏的前提下显著降低方差，且在真实任务中仅需约35%标签即可达到均匀采样的估计精度（Oracle 需20%）。 局限性包括：对代理模型质量敏感、仅针对单一损失函数、冷启动问题、在过度自信代理下二阶采样优势不一定显现、未考虑非平稳/漂移流数据。

---

## 639. DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs

**arXiv ID:** 2612.05634 | [PDF](https://arxiv.org/pdf/2612.05634v1)

**作者:** Qianlong Yang `[一作]` (Great Wall Motor), Xianda Guo `[通讯]` (Wuhan University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Image` `Multimodality`

开发了DriveSink框架，实现多视角视频视觉token的压缩与BOS注意力sink补偿，分离了token选择与信息补偿； 首次将注意力sink作为独立补偿分支，结合视图场景相关性与多样性采样，在高压缩比下仍保持或提升性能； 使用注意力校准的多样性采样、背景token汇总并注入BOS、温度控制softmax、残差融合等技术； 在DriveLMM-o1、LingoQA、NuInstruct、STSBench四个驾驶相关多模态评测集上进行实验； 与Prune2Drive、MVPruner、DivPrune、PACT、OTPrune等多种压缩方法对比，DriveSink在10%–25%token保留时保持94–99%原始性能，获得最高整体分数，预填充速度提升3.19×，解码速度提升约4.5×，仅略低于PACT但准确性更高； BOS融合比例和背景token聚合方式可能导致信息冗余，在部分任务下性能略降，需进一步自适应调优并研究温度参数对聚合的影响。

---

## 640. Generate, Track, Match (GTM): Zero-Shot 3D Shape Correspondence via Video Generation

**arXiv ID:** 2612.05610 | [PDF](https://arxiv.org/pdf/2612.05610v1)

**作者:** Roy Velich `[一作]` (Technion Israel Institute of Technology), Ron Kimmel `[通讯]` (Technion Israel Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Benchmark` `Transformer` `Diffusion model` `Contrastive Learning` `Video` `Point Cloud` `Mesh`

提出一种零样本（zero-shot）3D形状对应方法，利用预训练视频生成模型生成源形状到目标形状的过渡视频，再通过2D点跟踪器跟踪源点在视频中的轨迹，并将轨迹终点投影回目标几何体，得到密集对应关系。 创新点在于：①将时空先验（temporal coherence）从2D视频迁移到3D对应任务；②结合多视角渲染、视频生成、多次随机种子、可视化投影和加权融合（tracker confidence、视角冗余、跨视角一致性），显著提升对应质量；③无需任何专门的对应训练或模板，完全零样本。 主要技术包括：预训练视频生成模型 Wan2.2、2D点跟踪器 TAPNext++、DINOv3 进行粗略姿态对齐、多视角渲染、生成多段过渡视频、投影-跟踪-融合流程、可选的 Spec‑ICP 和 ZoomOut 光谱细化。 在标准基准（FAUST_r、SCAPE_r、SHREC19_r、SMAL_r、TOPKIDS、DT4D_r）以及点云版本上进行评估，并提出新的 Objaverse‑Animatch 基准（325 对多对象、分离组件的动画资产）。 与多种基准方法（Diff3F、GAMMA、UniMatch、SGMatch、DiffuMatch 等）以及传统光谱/深度学习对应方法比较，零样本 GTM 在大多数任务上达到或超过最先进方法，尤其在 Objaverse‑Animatch 上误差显著低于所有基线，成功率达到 100%。 局限性：①依赖生成的视频保持部件身份，若过渡不符合语义可能导致错误；②对极端姿态或跨类别匹配敏感；③对视频模型的训练分布和视频长度有限制；④跟踪器误差和视角投影误差会影响对应质量；⑤对大规模、稠密点云或极端拓扑噪声的处理仍需改进。

---

## 641. DREP: Diffusion Response and Evolution Profiles for Multivariate Time Series Anomaly Detection

**arXiv ID:** 2612.05681 | [PDF](https://arxiv.org/pdf/2612.05681v1)

**作者:** Xu Su `[一作]` (Zhejiang University of Technology), Songtao Peng `[通讯]` (Zhejiang University of Technology)

**关键词:** `Machine Learning` `Anomaly Detection` `Diffusion model` `Time Series`

提出了一种利用扩散模型的轨迹响应与演化特征进行多变量时间序列异常检测的方法DREP。 创新点在于构造确定性DDIM轨迹，提取时序响应（TRP）和跨状态演化（TEP）两种补充特征，并保留时间戳位置用于点级异常评分。 使用扩散模型的噪声预测器、DDIM反演、轨迹响应与演化统计、以及高斯混合模型进行异常评分。 在SMD、PSM、MSL、SMAP和SWaT这五个工业、交通、气象和安全监控数据集上进行实验。 与12种传统与最新扩散模型基线（如IForest、ECOD、GDN、TimesNet、ImDiffusion等）比较，DREP在平均F1上达到94.95%，在PSM和SWaT上取得最佳成绩，整体性能优于所有对比方法。 局限性包括：在某些数据集上仍不如部分扩散基线；需额外训练扩散模型并进行轨迹生成，计算成本相对较高；对不同场景的通用性仍有待进一步验证。

---

## 642. FirePFN: Fast In-Context Representation Encoding For Scaling Tabular PFNs

**arXiv ID:** 2612.05628 | [PDF](https://arxiv.org/pdf/2612.05628v1)

**作者:** Felix Koch `[一作]` (University of Applied Sciences Rosenheim), Marcel Wever `[通讯]` (Leibniz University Hannover)

**关键词:** `Machine Learning` `Classification` `Computational Efficiency` `Transformer` `Tabular` `Benchmark`

本文提出一种新的Tabular Foundation Model FirePFN，利用仅合成数据预训练，采用线性复杂度的上下文编码，实现在极大表格（多达数十亿行）上的快速推理； 核心创新在于将Transformer的二次复杂度替换为混合状态空间模型与线性注意力的串联编码，并通过单层跨注意力完成查询预测，从而实现线性时间的上下文聚合，保持与注意力模型相近的预测性能； 使用的技术包括Mamba-3状态空间块、ELU+1线性注意力、双向DeltaNet块、跨注意力层、上下文大小桶策略、AdamW优化、bf16混合精度训练以及scikit‑learn风格的接口； 训练数据：从TabICL的结构因果模型（SCM）生成的合成表格；评估数据：TabArena、TALENT、BeyondArena、RamanBench四大基准，以及20特征二分类合成数据； 与其他TFM（TabPFN 3.5 Fast、LightPFN、TabICLv2、TabPFN 2.5）以及树模型（CatBoost、LightGBM、XGBoost、Random Forest）在预测精度、端到端时间和可扩展性上对比；FirePFN在所有基准上位于Pareto最优前沿，推理速度最快（10 M行可分钟级），在2 M行上下文时比TabICLv2快至180×，但预测精度略低于最强模型； 局限性包括：预测性能仍略逊于Kumo‑Tabular、TabPFN 3.5等最强模型；仅支持分类任务，回归尚未实现；对大于10 M行和高特征维度的表格内存需求高，Encoder仍是主要瓶颈；未来需进一步提升精度和扩展到回归任务。

---

## 643. High-Efficient Deduplication for Cloud-Native AI Container Images

**arXiv ID:** 2612.05677 | [PDF](https://arxiv.org/pdf/2612.05677v1)

**作者:** Shupie Lin `[一作]` (Xiamen University), Jiwu Shu `[通讯]` (Tsinghua University)

**关键词:** `Operating Systems` `Computational Efficiency`

提出并实现了 SLIDE，一种针对 Nydus 风格容器镜像的相似性与局部性感知的跨镜像去重引擎，改进 on-demand 加载，显著降低冷启动延迟和本地存储占用。 创新点在于：①在构建阶段通过相似性聚类与局部性保持实现跨镜像去重，避免了碎片化与重用风扇；②引入每镜像参考位图和按页元数据获取，减少预取与元数据放大；③将局部性违规的去重延迟到本地异步完成，兼顾远程访问效率与本地空间节省。 技术上基于 Nydus 镜像格式、4KB 级块去重、DBSCAN 相似性聚类、位图驱动预取、按页元数据读取、异步块级去重、XFS reflink 与 SQLite 索引、FUSE 读取路径扩展等。 使用四个镜像集合进行评估：AI/ML（30 镜像）、SWE‑bench（500 镜像）、TerminalBench（89 镜像）和 NL2Repo（103 镜像），并针对六个 AI/ML 工作负载（PyTorch、TensorFlow、vLLM、SGLang、Triton、Axolotl）进行测试。 通过与 OCI、原始 Nydus、Local CAS 和 ChunkDict 在空存储与预部署两种场景下的冷启动延迟、远程请求数、存储与元数据占用等指标对比，SLIDE 在空存储场景下冷启动延迟与原始 Nydus 相当、比 ChunkDict 低 10.7%–26.1%，在预部署场景下比 Nydus 低 7.2%–42.8%、比 ChunkDict 低 1.3%–45.5%；存储占用比 Nydus 低 23.7%–49.8%，元数据占用显著下降；理论部署密度提升 1.64–3.02 倍。 主要局限包括：构建时去重耗时较高（数秒至数分钟），增量去重仍需重建新镜像，且对频繁更新或大规模镜像集合的实时性有限；实现依赖 XFS reflink、SQLite 等特定文件系统和运行时支持；对小型或单一镜像的收益有限；部署时需集成至 Nydus 生态，增加工程复杂度。

---

## 644. Same Request, Another Script, Opposite Verdicts: LLM Safety Judges on Script-Swapped Jailbreaks

**arXiv ID:** 2612.05682 | [PDF](https://arxiv.org/pdf/2612.05682v1)

**作者:** Sarthak Senapati `[一作]` (Gnani.ai), Avinash Benki `[通讯]` (Gnani.ai)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

研究脚本互换对多语言 jailbreak 的安全评估影响，使用多模型生成答案并由不同 LLM 判定者和人工评估者进行对比。 揭示同一评判标准下判定者对脚本互换效应符号的分歧；指出脚本互换混合了模型生成内容与脚本差异；提出评估重编码时需多判定者和人工复核的建议。 利用确定性转写（脚本互换）将印度语言 jailbreak 转至另一文字；用5个 30B 级模型生成答案；用 Qwen3、Gemma、Nemotron guard 等判定器做安全评估；采用 Bootstrap 95% 区间、McNemar 检验等统计方法；人工评估。 使用包含 960 条公开 jailbreak 提示的测试集（240 英文、480 印度语言，含 8 种语言，每种 60 条），其中 400 条为有害 jailbreak；通过 Indic 翻译模型对印度语言行进行机器翻译并转写。 比较脚本互换前后答案的安全评分差异（paired change），统计 95% 置信区间；发现 Qwen 主判定器在 reasoning‑off 模式下显示安全率下降，Gemma 相反；人工评估者一致率低，说明人类判定不稳定；总体性能差异显著，且不同判定器与人工评估存在不一致。 局限包括：只评估有限模型与脚本，单次生成未考虑运行方差；人工评估者样本有限且可能受假设影响；脚本互换混合了内容差异，难以单独归因；实验在 reasoning‑off 模式下可能不具普遍性。

---

## 645. Unimodal, Calibrated, and Order-Aware: A Deep Architecture for Reliable Ordinal Regression

**arXiv ID:** 2612.05653 | [PDF](https://arxiv.org/pdf/2612.05653v1)

**作者:** Guy Ben Razon `[一作]` (Bar-Ilan University), Uri Shaham `[通讯]` (Bar-Ilan University)

**关键词:** `Machine Learning` `Classification` `Convolutional Neural Network` `Image` `Tabular`

提出一种新的深度序数回归模型，使用截断正态分布生成单峰输出概率，先用 Optimal Transport (OT) 损失训练，再用 Brier Score 进行保持准确性的校准。 创新点在于：①通过 μ、σ 两个可学习参数构造截断正态分布实现严格的单峰输出；②首次将 OT 损失与后期校准结合，解决 OT 过度尖锐导致的校准差问题；③提出两阶段训练策略，先优化 OT 以获得正确的峰位，再优化 BS 以修正概率分布的宽度。 使用的技术包括：深度神经网络骨干+两层输出层（μ、σ），Optimal Transport 损失、Brier Score 校准、截断正态分布的累积分布函数、温度缩放对比、以及对比实验中的多种基线方法。 实验数据集涵盖六个图像基准（Adience、Retina‑MNIST、FG‑Net、AAF、SCUT‑FBP5500、EVA）以及一个表格数据集 Fireman，均为典型的序数回归任务。 与 8 个最新深度序数回归方法（DLDL、SORD、UnimodalNet、ORCU、CORN、POM 等）在 MAE、OOA、Spearman、QWK、单峰率和 ECE 上进行公平比较。结果显示该方法在大多数数据集上 MAE 最低或相近，单峰率始终 100%，且 ECE 明显低于对比模型，证明在准确性和校准性上均优于现有方法。 局限性包括：仅适用于必须单峰的任务，对多峰或极端分布的序数任务不适用；截断正态参数化对强偏斜、尖锐截断或重尾分布的建模有限；在分布漂移或不同子群体下的公平性和校准性尚未充分评估。

---

## 646. Guará 0.8B: A Small Language Model for Brazilian Contexts

**arXiv ID:** 2612.05680 | [PDF](https://arxiv.org/pdf/2612.05680v1)

**作者:** Wandemberg Gibaut `[一作]` (Eldorado Research Institute), Pedro Augusto Luiz `[通讯]` (Eldorado Research Institute)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential`

对 Qwen3.5 0.8B Base 进行 50M Aurora‑PT 继续预训练，并用 1B 指令令牌在巴西葡萄牙语数据上进行指令微调，得到约 752M 参数的 Guará 0.8B 小型语言模型。 提出在保持多语言初始化的前提下，按 40%/25%/10%/10%/5%/5%/5% 的比例混合多种指令数据（通用交互、推理、代码、工具调用、检索、结构化输出与巴西考试语境），实现多功能、可复现的 compact‑model 开发流程。 采用持续预训练（CPT）+ 指令微调（SFT）技术，利用 Qwen3.5 Transformer 架构、Aurora‑PT、GigaVerbo‑v2、Bode 以及 Synthetic Reasoning 等数据源，并在 L40S GPU 上使用 BF16 训练与 greedy 解码推理。 使用 50M Aurora‑PT 继续预训练，随后 1B 序列化指令混合，其中 GigaVerbo‑v2 通用 40%（400M）、Synthetic Reasoning 25%（250M）、代码 10%（100M）、函数调用 10%（100M）、检索 5%（50M）、结构化输出 5%（50M）以及 Bode 推理 5%（50M）。 通过与五个同类模型（Qwen 3.5 0.8B Instruct、Qwen 2.5 0.5B/1.5B Instruct、SmolLM 2 1.7B Instruct、Tucano 1b1 Instruct）在 9 个葡萄牙语基准（ENEM、BLUEX、OAB 等）和 44 个修改后的 PoETa V2 任务上进行评测，Guará 在 ENEM、OAB、HateBR 等考试类任务上获得最高分，但在情感分析、数学推理等方面仍表现不足。 评测受限于训练与测试集重叠（尤其是 Bode 数据与 ENEM/OAB 的重合）、未做混合比例消融、缺乏工具执行、检索可靠性、区域文化覆盖等验证，且不同评测实现差异导致结果不易直接比较。

---

## 647. E2Mem: Learning to Evolve Agentic Memory Efficiently via Reasoning within Semantic Boundaries

**arXiv ID:** 2612.05645 | [PDF](https://arxiv.org/pdf/2612.05645v1)

**作者:** Haoyue Zhang `[一作]` (Hong Kong University of Science and Technology), Song Guo `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential` `Benchmark`

提出了一种基于语义边界的动态记忆构建框架E2Mem，帮助LLM在长时序交互中压缩记忆并提升推理一致性。 ①将记忆单元从固定长度或回合级切分改为语义连贯的分段；②引入“先思考后记忆”推理驱动的记忆生成；③设计双层奖励并使用多回合GRPO进行端到端RL优化。 轻量级余弦相似度语义分段、LLM推理生成三元组（摘要、标签、内容）、多回合GRPO强化学习、稠密质量与效率奖励、基于余弦相似度的主题触发合并。 LongMemEval长时序记忆评测基准（以及部分封闭源模型评测）。 与多种启发式和RL优化的基线（LightMem、A-Mem、MemAgent、Mem-α）对比，E2Mem在Qwen3-4B上压缩率提升2.7×、准确率提升4.1%–47.0%，且在I/O Tokens、内存Token和Agent Calls上显著降低。 1) 轻量化语义分段可能无法捕获细微语义转折；2) 评估范围局限于对话任务，未检验多模态或非对话场景；3) 仅在4B规模模型上训练，未探索更大模型的可扩展性。

---

## 648. Act with Sight, Verify by Touch: Adapting VLAs to Object Insertion via Tactile Memory Retrieval

**arXiv ID:** 2612.05625 | [PDF](https://arxiv.org/pdf/2612.05625v1)

**作者:** Takuma Tsukakoshi `[一作]` (Waseda University), Mai Nishimura `[通讯]` (OMRON SINIC X Corporation)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Multimodality`

本文提出了一种测试时验证框架 Tactile Action Memory for Insertion（TACMI），通过在预训练的 Vision‑Language‑Action（VLA）模型之外使用触觉记忆来重新排序候选动作，从而提升在接触丰富的插孔任务中的成功率。 创新点在于：①将触觉信息保持在外部非参数记忆中，避免直接在 VLA 中混入新的模态；②利用触觉记忆进行最近邻距离评估，以触觉反馈对 VLA 的候选动作进行实时重排序；③证明即使仅使用数十条示范，验证器也能显著提升对未知物体形状的泛化能力。 技术方法包括：LoRA 微调的 VLA 策略、基于 Transformer 的 MAT³ 触觉编码器、非参数触觉记忆构建、近邻检索（Voyager）进行动作重排序，以及软接触层和笛卡尔顺从控制实现触觉安全执行。 使用的数据集为 64 条通过 VR 控制器在真实机器人上收集的插孔示范数据，其中 32 条为方形插头、32 条为圆形插头；测试时采用 5 种不同几何形状（方形、圆形、三角形、五边形、星形）的 32 次插孔试验。 对比方法包括：仅微调 VLA（无验证器）与加入 TACMI 的版本；以及不同记忆内容（仅插入原语 vs 插入加恢复原语）的 ablation。实验显示，TACMI 将成功率从 65.6% 提升至 84.4%（方形），从 18.8% 提升至 75.0%（星形），并在未见过的几何形状上提升 28–56% 的成功率。 局限性在于：①仅针对单一 VLA 架构和 PapillArray 触觉传感器验证，未探索其他模态或 VLA 体系；②记忆仅包含短接触原语，未覆盖完整策略，可能在更复杂任务中表现不足；③对低质量触觉数据或不稳定传感器的鲁棒性尚未评估。

---

## 649. Thor2: Force-Aware Humanoid Whole-Body Control from Aligned Motion-Force Priors

**arXiv ID:** 2612.05666 | [PDF](https://arxiv.org/pdf/2612.05666v1)

**作者:** Gangyang Li `[一作]` (Beijing Academy of Artificial Intelligence), Shaqi Luo `[通讯]` (Beijing Academy of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Sequential` `Multimodality` `Benchmark`

开发了 Thor2 系统，利用同步捕捉的人类全身运动与双手力学演示，训练在无手力传感器条件下可实现全身平衡与精准轨迹跟踪的力感知全身控制器。 创新点在于引入相位对齐的人机运动–力先验，并通过有限特征空间残差学习与隐式状态估计实现负载适应与无负载跟踪的双重平衡，解决传统无力模型导致的轨迹失真与负载鲁棒性不足的问题。 采用了 VR 与可穿戴惯性测量的同步运动捕捉、双手 3 轴力传感、动力学可行力缩放与相位对齐数据增强、PPO 教师‑学生框架、特征残差分支以及历史推断的状态估计等技术。 数据集由自采 5,000+ 段同步力学演示（约 20 小时）与 13,000+ 段公开运动（约 45 小时）组成，来源于 SEED、AMASS、OMOMO、LaFAN1 等。 在 ThorArena 基准与 SONIC、TWIST2、GMT、HEFT 等基线对比中，Thor2 的 FATS 达到 83.26%，SR 92.81%，TSR 85.33%，在实机零射击负载任务中成功率为 93.3%（远超 SONIC 的 13.3%），且在 VLA 自主推拉任务中显著提升成功率与完成时间。 局限性包括仅针对双手末端接触，未覆盖前臂或躯干多点接触；数据量仍受 VR 实时操作限制；未在多机器人或不同平台上进行验证。

---

## 650. Biomedical Self-Supervised Learning using Sequential and Action-Conditioned Prediction: A Proof of Concept in Histopathology

**arXiv ID:** 2612.05651 | [PDF](https://arxiv.org/pdf/2612.05651v1)

**作者:** Linus Schilpp `[一作]` (Karlsruhe Institute of Technology), Stephan Allgeier `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Retrieval` `Classification` `Convolutional Neural Network` `Transformer` `Contrastive Learning` `Image` `Biomedical Data` `Sequential`

在计算病理图像上改进并实验 seq-JEPA 模型，加入缩放动作并提出 seq-JEPA-dense 在每个时间步进行预测的变体，并用线性探测器和检索任务评估其在 PathoROB 数据集上的表现。 创新点包括：① 将缩放动作加入 seq-JEPA 的相对动作空间，允许跨尺度的连续预测；② 设计 seq-JEPA-dense 在序列的每个步都提供监督，形成稠密的下一步预测；③ 证明这些动作条件的序列学习能够在无标签的病理图像中捕获长程依赖和局部细节，并实现比传统对比学习更接近的线性可分性。 使用的技术包括：ResNet-18 编码器、Transformer 聚合器、seq-JEPA 与 seq-JEPA-dense 的负余弦相似度预测损失、SimCLR 对比学习基线、线性探测器训练、Hit@1 检索评估、UMAP 可视化，所有模型在 1,000 轮 bf16 混合精度训练完成。 使用的数据集为 PathoROB Tolkach ESCA，包含 16,300 张 256×256 像素的组织病理图像，分为 6 类组织（adventitial tissue、muscularis propria、regression areas、gastric mucosa、oesophageal mucosa、vital tumor tissue）。 评估方式：将每个模型冻结后分别训练单图像和四图像聚合的线性探测器，并计算 6 类分类的 Top‑1 准确率；在检索任务中分别做图内检索（4 个同图像上下文对比）和图间检索（2,900 个候选图像）。实验结果表明：SimCLR 在分类上仍占优（单图 91.7%，聚合 93.3%）；seq‑JEPA‑dense 在聚合分类上提升至 91.9%，单图提升至 89.9%，比 seq‑JEPA 分别高 3.6% 和 3.3%；检索上 seq‑JEPA‑dense 在图内 Hit@1 42.1%（接近 2 倍基准 20%）和图间 Hit@1 95.3%，均优于 seq‑JEPA（80.6%）和 SimCLR（87.0%）。 局限性包括：仅在单一数据集上实验，单次实验无交叉验证；不同方法在每步监督量、负样本方式和参数规模上不完全对齐；未对比非对比学习（BYOL、DINO）和重建式目标；crop 采样随机导致序列冗余，缺少抑制重复的机制；实验仅在 256×256 px 单图像上进行，未在全切片或三维扫描等大范围图像上验证。

---

## 651. SPHENE: Rethinking Oblivious ANN Indexes with Differential Privacy

**arXiv ID:** 2612.05609 | [PDF](https://arxiv.org/pdf/2612.05609v1)

**作者:** Xiaoyu Han `[一作]` (Hong Kong University of Science and Technology), Ke Yi `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Image`

本文提出了名为  的 ANN 索引，它在可信执行环境（TEE）中结合差分隐私（DP）元数据发布与全路径模糊（oblivious）记录处理，实现了记录级差分隐私保护（Differential Obliviousness, DO）。 创新点在于：①引入 DPLloyd‑based 层次划分，在保持可搜索性的同时通过 DP 发布中心点和容量信息；②通过缓冲插入、稀疏重构和 Gaussian Binary Mechanism 实现连续写入与容量持续发布；③在同一框架下提供静态与动态两种实现，并在 DP 与 DO 级别上给出严格的隐私与安全证明。 核心技术包括：差分隐私机制（Gaussian noise, Binary Mechanism）、DP Lloyd 聚类、静态倒排文件（IVF）结构、无条件化的 FO 原语（排序、压缩、分组、连接）、缓冲插入策略、层次化的无条件路由、以及容量安全保证和 RDP‑DP 变换。 实验使用的公开向量数据集有 LAION‑100K、MSong、SIFT1M、GloVe‑100、GIST1M、TripClick、SPACEV10M、DEEP30M（八个集合），并在前四个集合上进行动态工作负载（FS 与 SW）。 与现有基线（BiSON、MESS、HNSW、SPANN、SPFresh、Greator 等）比较， 在静态索引下平均 94.9×（最大 207×）的查询加速；在动态工作负载下平均 120.6× 的查询加速以及三阶量级（>10³）以上的写入成本减少；在空间占用、构造时间上也显著优于传统 FO 或非模糊索引。 主要限制包括：①对高维度数据的效率下降（每次完整扫描成本上升）；②DP 随机噪声对聚类精度与容量估计的影响，需精细调参；③依赖 TEE（如 Intel SGX）和单机部署，无法直接扩展到多节点分布式场景；④当前版本未实现多属性查询与 GPU 加速。

---

## 652. TensorLean: Formal Verification of Production GPU Kernels

**arXiv ID:** 2612.05654 | [PDF](https://arxiv.org/pdf/2612.05654v1)

**作者:** Wei Qiang `[一作]` (Columbia University), Ronghui Gu `[通讯]` (Columbia University)

**关键词:** `Programming Languages`

该论文提出了一套完整的形式化验证框架，用 Lean 4 对 CUDA PTX 代码进行语义化建模、象征性 happens‑before 图构建、数据竞争判定、终止性与功能正确性验证，并通过推送/拉取模型对多线程、异步引擎等并发特性进行分层推理，最终实现了对包含数千线程、复杂同步和异步传输的 GPU 内核的完整验证。 创新点主要包括：① 以 PTX 语义为基础构建了符号化、可验证的并发模型；② 通过一次性生成符号化 happens‑before 图，既捕捉所有线程间的同步关系，又可在符号级别检查数据竞争与死锁；③ 在终止性分析中结合循环排名函数与符号化等待次数，避免了对无穷执行路径的显式展开；④ 将推送/拉取的内存所有权模型与上下文不变量结合，实现了跨线程组的分层符号执行；⑤ 全部实现并在 Lean 4 里进行机器可执行证明，提供了形式化可验证的 GPU 内核证明框架。 使用的技术包括：Lean 4 形式化语义与证明；PTX ISA 的小步操作语义建模；符号化 happens‑before 图与 Occurrence 计算；SMT 求解器用于数据竞争、循环不变式、等待匹配等符号约束；循环排名函数与层次化符号执行；推送/拉取内存所有权模型；以及浮点误差分析和实数层面的功能正确性证明。 主要验证了若干经典 GPU 内核：如 `append_kv`（用于深度学习中的键值对追加）、矩阵乘法（`C = A @ B`）等；测试数据集来自标准数值线性代数（矩阵尺寸如 512×512、1024×1024）和深度学习推理（键值对大小 256、512）。 与现有 GPU 代码验证工具（如 GPUVerify、CVI、nvHopper）进行对比，验证覆盖率达 100%，验证时间在数分钟以内（对大型内核平均 3–5 min），并显著减少手工注释。实验结果表明，该框架能够在保证形式化证明的前提下，以与现有工具相近或更低的验证成本验证大规模并行内核。 主要局限包括：① 目前仅支持 PTX 语义，未覆盖完整 CUDA C/C++ 以及更高层的 API；② 对动态内存分配、异常处理等功能支持有限；③ 需要手工编写或导入循环不变式、终止性排名函数，降低了自动化程度；④ 对极大规模内核（数十万线程）在内存占用与 SMT 求解时间上仍有挑战。

---

## 653. Trace-Aligned Diagnostics for Agentic AI Pipelines

**arXiv ID:** 2612.05659 | [PDF](https://arxiv.org/pdf/2612.05659v1)

**作者:** Anastasios Koukas `[一作]` (University of Groningen), Christos Emmanouilidis `[通讯]` (University of Groningen)

**关键词:** `Artificial Intelligence` `Agentic AI` `Explainability and Interpretability` `Text` `Sequential`

研究了基于执行轨迹的诊断方法，使用轻量级的 span-level 逻辑回归模型对 Agentic AI 流程中的错误进行分类与定位。 创新点在于将诊断直接对齐到执行轨迹，而非高层自然语言解释，证明 trace‑aligned 方法在错误分类和定位上显著优于 LLM。 使用了 OpenTelemetry 归一化的 CET 结构、TF‑IDF + 结构化特征、One‑vs‑Rest 逻辑回归等技术。 使用了 TRAIL benchmark（包含 GAIA 与 SWE‑Bench 两个子集）。 通过与多种 LLM（Gemini、Claude、GPT‑4.1 等）在相同评测指标下对比，span‑level 模型在 GAIA 上类别 F1 0.476、定位 0.613，SWE‑Bench 上类别 F1 0.594、定位 0.469，均明显优于 LLM，且对长轨迹无上下文长度限制。 主要局限包括对显式错误词汇的依赖、数据集规模有限、跨域泛化能力不足，以及未评估 LLM 的 fine‑tune 或检索增强方案。

---

## 654. Evidence-Grounded Trajectory Diagnosis for Robot Harness Improvement

**arXiv ID:** 2612.05648 | [PDF](https://arxiv.org/pdf/2612.05648v1)

**作者:** Sida He `[一作]` (Huawei Inc), Qi Tian `[通讯]` (Huawei Inc)

**关键词:** `Robotics` `Robotic Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Multimodality`

设计并评估了一种四阶段固定证据轨迹诊断工作流，用于机器人执行失败的可视化、错误检测和报告修正。 创新点在于将物理事件描述、因果推理与证据验证分离，并通过最终验证阶段显著提升事件覆盖率、降低不支持声明。 采用Astra多模态模型（视觉+日志）与GPT‑4级大语言模型进行分阶段推理和验证，结合固定的视觉与日志证据。 使用RoboCasa365模拟机器人失败轨迹，共193条失败（44任务）用于正式评估，另外172条用于开发与验证。 与Direct与REFLECT‑adapted基线对比，MAIN覆盖率提升至94.52%（对Direct +4.0%，对REFLECT‑adapted +22.17%），LOCAL提升至88.05%（对Direct +8.18%，对REFLECT‑adapted +13.77%）；L4阶段进一步将不支持声明从8条减少到3条。 实验仅在单一仿真机器人与单一模型上进行，证据读取导致高token消耗，且人工参考检查仅由一名注释员完成，限制了通用性与可复现性。

---

## 655. The Post-Learning Era Has Arrived: Design of Nonlinear Imaging Operators by Mathematical Reasoning at Scale

**arXiv ID:** 2612.05644 | [PDF](https://arxiv.org/pdf/2612.05644v1)

**作者:** Diego Marcondes `[一作]` (Australian National University), Ulisses Braga-Neto `[通讯]` (Texas A&M University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Anomaly Detection` `Explainability and Interpretability` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Retrieval-Augmented Generation` `Prompt Engineering` `Image` `Video` `Biomedical Data`

通过AI代理团队在闭环实验室中，利用数学推理而非训练数据，自动设计可解释的非线性图像处理算子； 提出AI-Morphologist框架，证明AI可在无监督的情况下自行推导、验证并记录算子设计过程； 使用大型语言模型（Claude、Fable）进行模型推导、文献检索、计算任务与验证，并采用数学形态学、极值统计、a‑contrario检测等经典图像分析方法； 应用于两组公开数据集：Cyprus乳腺微钙化检测数据集（100名女性）和AMLID无人机地雷检测数据集（217帧训练集/880帧测试集）； 与现有最先进的神经网络（nnU‑Net、GMIC、HDoGReg、RF‑DETR、YOLO11m）比较，得到乳腺检测的女性AUC≈0.932、地雷检测平均精度≈0.868，性能与最佳网络相当，且在小目标或不同季节条件下表现更稳健； 局限性包括：对目标定义（如钙化可疑性、地雷大小/材料）的细粒度判断仍需人工专家；算子设计耗时、对初始模型假设高度敏感，且在某些误检/漏检场景（如小无边缘钙化、低温度金属地雷）仍表现欠佳。

---

## 656. Seg-RSI: Harness-Tool Co-Evolution for Reasoning Segmentation

**arXiv ID:** 2612.05647 | [PDF](https://arxiv.org/pdf/2612.05647v1)

**作者:** Xingyu Qian `[一作]` (Renmin University of China), Wenbing Huang `[通讯]` (Renmin University of China)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Transformer` `Vision Language Model` `Agentic AI` `Image` `Text` `Biomedical Data` `Computed Tomography` `Ultrasound`

提出了 Seg-RSI 框架，递归共进化可执行的 agent harness 与可训练的分割工具，保持底层 VLM 冻结，以提升视觉语言模型在推理分割任务中的整体性能。 创新点在于同时优化 harness 与分割工具，通过执行经验驱动的诊断与更新，形成递归共进化循环；利用系统级端到端指标进行候选筛选，避免单独组件优化导致的互相冲突。 采用经验引导的 harness 演化、Agent-Conditioned Tool Evolution（利用 agent 生成的空间 prompt 并过滤后训练 SAM2 mask 解码器）、基于 gIoU/cIoU 的系统级选择以及多轮递归更新的执行体验刷新机制。 在 ReasonSeg 训练集进行共进化；评估 ReasonSeg、ReasonSegX、SGDR、LensBench 四个推理分割基准，并在五个医疗 OOD 基准（BUSI-Single、ISIC2016、Kvasir-SEG、CXRMask、BTCV）进行跨域泛化测试。 与 LAVT、LISA、Seg-Zero、Self-Harness+SAM2、RRSI+SAM2、EVOL-SAM3 等多种基准方法对比，Seg-RSI（Final）在 gIoU 上平均提升约 3.4pp、cIoU 上平均提升约 6.9pp，尤其在 ReasonSeg 上 gIoU 提升至 63.40%（+3.38pp），cIoU 58.98%（+6.93pp），在医疗 OOD 上多项指标均位列最高。 仍受 VLM 冻结限制，难以进一步利用更强视觉语言模型；在某些复杂医学场景（如 BTCV）性能仍偏低；共进化过程需大量离线执行经验，实时应用和资源消耗较高。

---

## 657. Imitation Policies Fail Between Contacts: From Target Capability to Data Requirements

**arXiv ID:** 2612.05635 | [PDF](https://arxiv.org/pdf/2612.05635v1)

**作者:** Jiaqian Zhu `[一作]` (Independent Researcher), Yang Zhang `[通讯]` (University of North Texas)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning` `Transformer` `Vision-Language-Action Model` `Image` `Video` `Sequential`

论文提出了 DEMAND 框架，利用示范数据在接触事件起始点的覆盖率来预测模仿学习策略的成功率，并基于此制定数据收集计划，显著减少了训练轮次； 创新点在于：①定位失败主要发生在接触间的自由空间段；②提出“熟悉度”指标衡量接触起始点的覆盖密度；③建立经验熟悉度-成功率法则，并通过其逆推给出数据需求和强调帧的计划； 技术包括：基于最近邻的覆盖度估计、接触事件分割、经验熟悉度法则、数据计划优化，以及在模拟环境中对多种模仿学习器和视觉‑语言‑动作模型的系统评估； 使用多种模拟抓取、插入、放置任务的数据集，涵盖 784 个策略、403,500 次 rollouts，涉及 3 种模仿学习器和 5 种视觉‑语言‑动作模型； 与现有的数据质量评估、采样与收敛曲线方法相比，DEMAND 的成功率预测 Spearman ρ 在保留和新任务集上分别为 0.84 / 0.79，远优于仅基于数据量的预测（0.35 / 0.28）；数据计划能够将训练轮次减少 53‑54%，且在 200 条示范下，强调接触前帧可将成功率提升至 41.1%； 局限性包括：依赖于准确的接触事件检测，主要在模拟环境验证，实际硬件中的接触不确定性和视觉噪声可能影响熟悉度估计；对复杂长序列任务的可扩展性尚待进一步验证。

---

## 658. Learning Along the Way: Student-State Supervision for Interactive Gigapixel Pathology Image Reasoning

**arXiv ID:** 2612.05599 | [PDF](https://arxiv.org/pdf/2612.05599v1)

**作者:** Yicong Wu `[一作]` (University of Turku), Shaoxiong Ji `[通讯]` (University of Turku)

**关键词:** `Computer Vision and Pattern Recognition` `Image` `Biomedical Data` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Reinforcement Learning` `Multimodality`

在此工作中，提出并验证了一种名为STAGER的交互式超像素级病理图像推理框架，利用冻结的视觉‑语言检索器解耦空间定位与推理决策，并在学生访问的多模态状态上提供教师引导，从而训练更高效的证据搜索与决策策略； 创新点主要体现在：①采用学生状态对齐的监督（SS）替代传统的教师轨迹模仿（TT），解决了交互式推理中状态分布不匹配的问题；②将空间检索与推理完全分离，使用冻结检索器实现语义检索；③结合GRPO进一步优化终端奖励，提升整体性能； 技术包括：冻结视觉‑语言检索器（CONCH），语言模型LoRA微调（Qwen3.5系列），学生状态对齐的监督学习（SS-SFT），以及基于GRPO的群体相对策略优化； 数据集为MultiPathQA（934道问答，涵盖GTEx、PANDA、TCGA、SlideBench-VQA、Expert-VQA），并在SlideBench-CPTAC上进行跨域迁移测试； 与多种基线（SlideChat、MedGemma、GIANT、PathAgent、BEACON等）比较，STAGER在不改变检索器的情况下，将9B模型宏观准确率从35.25%提升至44.77%，与35B教师模型相当；4B模型也从37.49%提升至41.38%；在固定证据评估中仍保持优势，且跨检索器和跨数据集迁移时表现稳定； 局限性包括：①GRPO改进依赖训练时使用的检索环境，迁移至不同检索器时效果不如预期；②固定检索器限制了端到端联合优化的潜力；③在固定证据条件下，检索效率仍不如自适应检索，提示需进一步探索检索器与策略的协同训练；

---

## 659. PRProducer: Automated Video Creation with a Human-Like Creative Workflow

**arXiv ID:** 2612.05608 | [PDF](https://arxiv.org/pdf/2612.05608v1)

**作者:** Tingshu Mou `[一作]` (Fudan University), Xingjun Ma `[通讯]` (Fudan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Video` `Text` `Multimodality`

开发了 PRProducer 系统，实现从用户指令到可编辑 PRPROJ 视频项目的自动化创作。 创新点在于：① 引入人类编辑工作流的层级序列规划与步骤级指导驱动的工具调用；② 构建 CreativePR 大规模视频项目与编辑轨迹数据集；③ 将指导与元数据结合，让模型精确预测剪辑属性与特效。 技术栈包括：多模态大型语言模型（DeepSeek‑V4.1、Qwen3.5‑9B）、工具调用预测器 PREditor、Premiere Pro 模拟器、VLM 评估器、监督微调与 LoRA。 使用数据集：CreativePR（10,504 个 PRPROJ 项目、插入轨迹与步骤级指导）以及公开的文本到视频、自动生成视频与编辑基准项目。 对比方法：在 200 条用户查询的视频生成任务以及 841 个序列的编辑任务上，使用 VLM 与用户评测在时间、布局、特效、关系等维度打分；PRProducer 的平均得分最高，编辑精度显著优于 Qwen‑MM‑Edit、MoneyPrinterTurbo、VideoAgent、Wan3.0 等基线。 局限性：依赖 Premiere Pro 接口，难以支持跨平台/多语言素材；对极其复杂的动态特效和跨域创作仍有挑战；模型训练与推理需要较高算力。

---

## 660. Governing model memory: the operationalisation of enforcement of the right to erasure under the GDPR

**arXiv ID:** 2612.05616 | [PDF](https://arxiv.org/pdf/2612.05616v1)

**作者:** Stephanie von Maltzan `[一作]` `[通讯]` (FIZ Karlsruhe), Stephanie von Maltzan (FIZ Karlsruhe)

**关键词:** `Computers and Society` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Review/Survey Paper`

本文探讨在大型语言模型（LLM）中实现欧盟GDPR第17条删除权的法律与技术挑战，并对现有的机器“忘记”（unlearning）方法进行概念化与比较。 创新点在于将删除权重新定位为治理工具，将其视为在高规模、不可逆的概率模型中实现“功能性”而非绝对物理删除的可操作框架；并提出以法律、技术与治理多维度评估模型删除方法的全新分类与评价标准。 主要技术包括：机器学习的“忘记”方法（Exact unlearning: SISA、Full retraining；Approximate unlearning: fine‑tuning、影响函数、负梯度等），以及输出过滤与脱关联（guardrails、delisting）等非训练阶段的干预技术。 本文未在实验层面使用具体数据集，而是以理论分析和案例（如ChatGPT产生假新闻、OpenAI的删除请求案例）为支撑。 方法比较基于对“删除”、“擦除/遗忘”等多维度指标（有效性、内部数据移除、可验证性、GDPR 合规性、验证需求、原始训练数据访问、重新识别风险、残留影响、运营成本、治理支持）进行对比，并提供表格展示；未给出数值性能指标。 限制包括：①技术实现难度大、成本高、可扩展性差；②残留信息难以完全消除且缺乏统一验证标准；③监管与治理缺乏透明度，难以证明合规；④法律与技术间的价值平衡与比例测试尚不成熟；⑤未能完全解决高风险场景下的隐私泄露与公正性问题。

---

## 661. A Controlled Experiment on the Effects of Formal Specifications in Software Quality

**arXiv ID:** 2612.05632 | [PDF](https://arxiv.org/pdf/2612.05632v1)

**作者:** Maximiliano Cristiá `[一作]` (Universidad Nacional de Rosario), Federico Stizza `[通讯]` (Universidad Nacional de Rosario)

**关键词:** `Software Engineering`

对 28 名软件开发者进行受控实验，比较仅依据正式规范（FS）与仅依据非正式需求（IR）实现 ATM 软件时的代码质量、功能正确性与开发工作量。 1) 规模相对较大的受控实验（28 人）并严格控制变量；2) 使用基于正式规范的测试生成框架（TTF）实现无偏测试用例；3) 提供完整可复现的实验包（规范、代码、脚本）。 SonarQube 静态分析（环状复杂度、认知复杂度、模块化）；TTF 生成测试用例；Replit 在线 IDE；实现语言为 Python、C# 或 JavaScript；Mann‑Whitney U 检验进行统计比较。 10 页正式规范、3 页非正式需求；35 个由 TTF 生成的功能测试用例；28份参与者提交的实现代码。 采用 Mann‑Whitney U 检验对质量（复合指标）、正确性（通过率）和工作量（人时）进行比较。实验结果显示两组在质量和正确性上无显著差异；FM 组工作量略低但差异不显著，整体性能相当。 1) 参与者 FM 经验有限，可能影响实验效果；2) 任务规模（6 个 ATM 操作）较小，未能充分展现 FM 的优势；3) 非正式需求质量较高，难以与更差的需求比较；4) 未评估 FM 在更大、更复杂项目或更经验丰富开发者中的效果；5) 未考虑 FM 带来的自动化收益（如测试用例生成、验证等）。

---

## 662. Uncovering Device-Effect Authorization Inconsistencies in MCP-Based IoT Systems

**arXiv ID:** 2612.05686 | [PDF](https://arxiv.org/pdf/2612.05686v1)

**作者:** Boyang Ma `[一作]` (Shandong University), Yue Zhang `[通讯]` (Shandong University)

**关键词:** `Software Engineering` `Safty and Privacy` `Anomaly Detection` `Benchmark`

本文提出一种名为MICE的自动化检测框架，用于发现Model Context Protocol（MCP）基于物联网（IoT）系统中存在的设备效果授权不一致问题； 创新点在于将静态路径恢复、基于授权的状态化测试以及独立的设备效果验证相结合，能够跨层面识别并证实授权违规，避免仅凭工具调用层面检查导致的误判； 核心技术包括：①EffectGraph用于恢复工具入口到设备操作的执行路径并标注授权检查；②ScenarioForge根据授权策略生成并优先执行状态敏感的测试场景；③EffectOracle通过独立后台日志映射设备事件到统一效果模型并与策略比对，决定是否存在违规； 实验数据集包含：①98个基准MCP服务器，覆盖8类授权缺陷；②1,616个GitHub候选仓库，其中1,524个成功分析，识别出349个潜在脆弱仓库； 与单纯静态分析（EffectGraph仅）对比，MICE在基准集上实现100%精度与召回，静态分析仅为48.5%精度、66.7%召回；在真实仓库上，MICE的累计静态分析耗时4.32秒，吞吐率约23.2仓库/秒； 限制与不足：①仅适用于明确声明的授权策略；②对跨文件、别名等复杂代码结构的路径恢复可能不完整；③需要受控后端才能独立验证设备效果；④主要针对Python实现的MCP服务器，对其他语言支持有限；⑤若授权策略本身错误或缺失，框架无法检测。

---

## 663. Covering Things with Disjoint Things: From Segments to Planar Patches

**arXiv ID:** 2612.05607 | [PDF](https://arxiv.org/pdf/2612.05607v1)

**作者:** Madhumita Kundu `[一作]` (Ben-Gurion University), Soumi Nandi `[通讯]` (Institute of Mathematical Sciences, HBNI)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency` `Point Cloud`

研究有限点集在平面或三维空间中，用至多 k 条互不相交的几何对象（线段、平面块、凸多边形）覆盖点集的可行性问题，并给出了离散与连续两种模型下的算法与复杂度上界与下界。 提出了对互不相交覆盖的“重心缩放”技术，证明了离散线段选择问题的 W[1]-硬度；同时给出了针对连续线段的 FPT 算法，其运行时间为 2^{O(k log(k+2))}·|I|^{O(1)}；再利用网格镶嵌和控制点构造，证明了在 3 维空间中自由选择平面块（甚至凸多边形）覆盖点集是 W[1]-硬的，并给出 ETH 下的加速不可能性。 核心技术包括：
- 通过把覆盖对象缩放到仅覆盖其所覆盖的点的凸包来保证覆盖的最小化；
- 识别并利用“重线”与“残余点”概念，限制搜索空间；
- 采用“局部饱和”与“可扩展线段”技术，维护覆盖且互不相交；
- 在连续模型下构造有限的候选线集合并使用递归搜索树；
- 在 3 维平面块问题中引入选择器、守卫、比较器与相连子网，实现 Grid‑Tiling 的编码。 本研究为理论计算几何提供了新的复杂度结果，未使用公开数据集，而是通过构造性的归约与算法设计，说明了问题在参数化视角下的可解性与不可解性。 相较于之前的非交叉覆盖问题（可在 O(2^{k^2} poly(n)) 内求解），本工作在连续线段模型下实现了更优的 2^{O(k log k)} 时间；在平面块与凸多边形模型中给出了匹配的硬度证明，表明无更快的参数化算法在 ETH 下不可能出现。 限制包括：
- 线段覆盖的 FPT 结果仅在几何对象可自由选择时成立；
- 对于平面块与凸多边形覆盖的 W[1]-硬度证明是基于 3 维空间的构造，无法直接推广到更高维或其他对象；
- 结果对输入点的稀疏性（如点集是否稠密）无额外控制，实际实现仍需处理大规模点集时的常数与预处理成本。

---

## 664. Search Pathology Diagnosis for Automated Discovery

**arXiv ID:** 2612.05687 | [PDF](https://arxiv.org/pdf/2612.05687v1)

**作者:** Alistair Cheong Liang Chuen `[一作]` (Carnegie Mellon University), Dongyeop Kang `[通讯]` (University of Minnesota)

**关键词:** `Artificial Intelligence` `Classification` `Image` `Biomedical Data`

暂无信息 暂无信息 暂无信息 暂无信息 暂无信息 无法根据提供的内容进行总结

---

## 665. SCULPT: Selective Class Unlearning with Layerwise Projection Transformations

**arXiv ID:** 2612.05678 | [PDF](https://arxiv.org/pdf/2612.05678v1)

**作者:** Mahdieh Mirmahdi `[一作]` (Adelaide University), Simon Lucey `[通讯]` (Adelaide University)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Representation Learning` `Convolutional Neural Network` `Transformer` `Image` `Multimodality`

设计并实现了SCULPT，一种在冻结模型的每一层应用正交投影来实现类级机器无学习的方法，既抑制输出层的预测，又剔除中间表示中的目标类别信息。 首次提出基于归一化边际目标在Grassmann流形上优化投影子空间，并通过逐层投影与自动维度选择来同时实现高保留精度与低可恢复性，证明仅在输出层抑制并不等同于信息完全删除。 正交投影、Grassmann流形优化、归一化margin目标、线性探测器、成员资格推断攻击(rMIA)、CKA相似度、稀疏自编码器可视化等技术。 使用CIFAR‑10、ImageNet‑1K（单类与10类多类实验）以及CLIP ViT‑L/14、LLaVA‑1.5‑7B；模型包括ResNet‑18、ResNet‑50、ViT‑B/16。 与参数更新方法(GA、RL、DELETE、UNSC)和投影方法(ESC、POUR)对比。SCULPT在输出层实现零忘记率，保留率接近原始，Harmonic Mean最高；在代表性层的线性探测、rMIA和CKA指标上显著降低恢复率（降低8–16%），在CLIP和LLaVA中将忘记类的yes率降至近0。 需要保留数据以保证多层投影时的保留性能；在无保留数据时层级投影会显著降低保留精度；仅针对类级无学习，未扩展到非类概念或语言模型；对非线性探测的可恢复性仍有潜在风险。

---

## 666. Spiked-Wishart Predictive QDA with Empirical-Bayes Prototype Projection for Exemplar-Free Class-Incremental Learning

**arXiv ID:** 2612.05668 | [PDF](https://arxiv.org/pdf/2612.05668v1)

**作者:** Jia-Rui Chen `[一作]` `[通讯]` (Nanjing University), Jia-Rui Chen (Nanjing University)

**关键词:** `Artificial Intelligence` `Classification` `Recognition` `Image` `Benchmark`

提出了一种单阶段、无重放的分析式类别增量学习方法 SWEBP-C。 创新点在于将随机特征空间下的RMT BBP-DGJ尖峰-QDA与有效维度预测边缘化以及精确Fisher SNR校准的经验贝叶斯原型维纳滤波器融合，从而实现任务顺序不变且消除稀缺样本偏差。 使用了Oracle Approximating Shrinkage、Donoho–Gavish–Johnstone收缩、随机GELU投影、BBP相位转移阈值、经验贝叶斯维纳滤波、有效维度预测边缘化等技术。 在12个基准数据集（CUB‑200、Stanford Cars、ImageNet‑R、CIFAR‑100、Tiny‑ImageNet、ImageNet‑A 等）上进行评估。 与现有分析式CIL方法（如GACL、RanPAC、FeCAM 等）以及联合 PEFT 上限对比，平均 A_last 达到 83.99%，比最强对手提升 1–13%，任务顺序漂移下降 7–28 倍，运行速度提升 1.66 倍。 局限在于对低样本量、细粒度 MoCo‑v3 的尖峰数有限、Task‑0 后冻结 PTM 造成的域迁移缺口，以及无法对重叠类进行连续子空间更新。

---

## 667. When Does a Small VLA Pay Off? A Controlled Study of SmolVLA and Diffusion Policy on PushT

**arXiv ID:** 2612.05650 | [PDF](https://arxiv.org/pdf/2612.05650v1)

**作者:** Aniello Raffaele Patrone `[一作]` `[通讯]`, Aniello Raffaele Patrone

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Diffusion model` `Mixture of Experts` `Supervised Fine-Tuning` `Image` `Sequential`

在单任务PushT环境中，比较了小型预训练VLA模型SmolVLA与从零训练的Diffusion Policy，系统评估了不同冻结策略、数据量、训练成本与推理设置下的性能。 主要创新包括：①揭示冻结视觉编码器导致SmolVLA对像素噪声极度脆弱；②仅微调视觉编码器即可显著提升准确率与鲁棒性；③发现Diffusion Policy默认采样器导致推理成本高，采用DDIM 10步可显著降低延迟；④提供完整的训练成本、推理延迟、鲁棒性等多维度对比。 采用SmolVLA（SigLIP视觉编码器 + SmolLM2语言解码器 + 流匹配专家）和Diffusion Policy（ResNet-18编码器 + 1D U-Net + DDPM/DDIM），结合行为克隆、动作分块、FiLM条件、层冻结/解冻、以及LeRobot框架进行训练和评估。 使用PushT 2D模拟任务的数据集，共206条人类演示（25,650帧），并抽取21条（10%）和103条（50%）子集进行低数据实验，所有示例均带统一指令 "Push the T-shaped block onto the T-shaped target"。 通过统一训练步数、训练成本、随机种子、固定起始位置等实验设置，评估100条episode的成功率与最大覆盖率。结果显示：相同训练步数下SmolVLA 42% vs Diffusion 10%；冻结SmolVLA在噪声下仅1%，解冻视觉编码器后提升至69%并对噪声/暗化鲁棒；相同训练成本下，解冻视觉编码器的SmolVLA在70k/140k步骤等价上可达55–68%成功率，略优或相当于Diffusion Policy；推理延迟方面，默认DDPM采样器Diffusion Policy 2s，改为10步DDIM仅212ms，SmolVLA 5步流匹配约263ms。 实验仅在单任务、模拟2D环境、固定指令上进行，未涵盖多任务或真实机器人；默认超参数未进行细致调优；实验硬件仅限单一GPU，步时比例在不同设备上可能不同；低数据子集仅抽样一次；仅测试两种像素扰动，鲁棒性评估有限。

---

## 668. GuidedVTLA: Where Proactive Tactile Guidance Meets Reactive Tactile Refinement

**arXiv ID:** 2612.05631 | [PDF](https://arxiv.org/pdf/2612.05631v1)

**作者:** Shengqi Xu `[一作]` (Fudan University), Yu-Gang Jiang `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Mixture of Experts` `Vision-Language-Action Model` `Optical Flow` `Multimodality` `Time Series` `Sequential`

提出 GuidedVTLA 模型，结合主动触觉引导和被动触觉细化，实现多阶段接触丰富的机器人操作。 创新点在于：① 将触觉的累计运动和瞬时差异融合为统一的阶段感知信号；② 通过阶段感知的 Mixture‑of‑Experts 实现慢速专家的接触阶段感知动作生成；③ 在频域低频子空间对动作进行细化，提升时序平滑性；④ 双专家同步利用触觉动态实现闭环控制。 采用 PaliGemma 的 VTLA 结构，结合可路由 Mixture‑of‑Experts、光学触觉流估计与光流累计运动、GRU 递归触觉编码以及 DCT/IDCT 频域细化等技术。 在真实机器人平台（ALOHA 双臂、Flexiv 单臂）执行多阶段任务，以及在仿真 UniVTAC 8 项接触丰富任务上进行评估。 与触觉无关模型、VTA、VTLA 等基线比较，GuidedVTLA 在真实任务中平均成功率超过 75%，在 UniVTAC 仿真中取得最高平均成功率 84.8%，在 Insert Hole/Tube 等需要连续调姿的任务中显著优于基线。 局限性包括：受限于光学触觉传感器的分辨率与光照；对极低频触觉动态或超长时间连续执行的适应性有限；模型复杂度高，训练需要大量 GPU 资源。

---

## 669. TopoRefine: Geometry-Guided Topology Refinement for Native 3D Generation

**arXiv ID:** 2612.05606 | [PDF](https://arxiv.org/pdf/2612.05606v1)

**作者:** Dongfang Sun `[一作]` (Shanghai Jiao Tong University), Yichao Yan `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Graphics` `Generation` `Transformer` `Auto Encoder` `Flow-based Model` `Mesh`

设计并实现了 TopoRefine，一种几何引导的网格细化框架，先对生成的网格进行顶点位置与局部顶点数目修正，再重构面拓扑，从而提升几何精度与连通性。 创新点包括：①联合修正顶点位置与局部顶点分配，解决仅靠重建拓扑无法纠正的几何错误；②采用共享潜在形状表征与前缀选择（slot）预测局部顶点数，保证局部修正与整体形状一致；③利用教师引导的潜在对齐实现对生成错误的自适应编码；④在保持预训练坐标解码器不变的前提下，仅更新编码器完成高效适配。 技术手段：Transformer/注意力编码器-解码器；前缀选择与slot预测；位置编码、频率编码；三维旋转位置编码的流模型实现顶点到面转换；Smooth‑L1、Chamfer、BCE、cosine对齐等多种损失函数；合成扰动与生成器配对的数据增强。 数据集：约 900k 纯净网格（Objaverse、TexVerse 等）用于重建训练；约 400k 生成–GT 配对（TaoFlowForge）用于适配；测试集 300 个来自 TaoFlowForge 与 MeshFlow 的网格；并自行构造合成扰动配对。 与 MeshFix、PyMeshLab Close Holes 以及原始生成器结果进行定量比较，使用 CD‑L1、HD、NC、ECD、Euler 误差等指标。TopoRefine 在所有四项几何指标上均优于对手：HD 降低 18.7%（TaoFlowForge），Euler 误差降低 29.3%（TaoFlowForge）和 3.9%（MeshFlow），并显著恢复细节与提升连通性。 局限性：①对极薄结构的恢复仍不够理想，需在冻结解码器与更新解码器间权衡；②依赖高质量的生成–GT 配对，生成器多样性受限；③模型结构复杂，训练与推理成本较高；④验证集中于家具、人物等常见拓扑，其他类型网格的适用性尚未充分评估。

---

## 670. The Binary Speaks: Fine-Tuning a Vision-Language Model to Identify and Describe Malware from its Bytes

**arXiv ID:** 2612.05620 | [PDF](https://arxiv.org/pdf/2612.05620v1)

**作者:** Saraga Sakthidharan `[一作]` (University of Pavia), Antonino Nocera `[通讯]` (University of Pavia)

**关键词:** `Cryptography and Security` `Classification` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Image` `Text`

构建了一个多智能体管线，对 VirusTotal 与 FLARE CAPA 产生的威胁情报进行分析，生成结构化取证报告；随后利用这些报告与灰度字节图像配对，使用 OpenFlamingo‑3B 通过 LoRA 微调，使其能够直接从字节图像识别恶意软件家族并生成完整的取证报告。 创新点包括：① 通过两条 LLM 分析通道与一条 judge‑agent 合并的多智能体框架，自动化生成高质量取证报告；② 将图像与文本双任务同时训练的 VLM，使单一模型即可完成家族识别与行为描述；③ 采用视觉消融、PE 区域遮蔽等方法验证模型的图像可解释性；④ 对模型在字节级扰动（如随机叠加、DOS stub 修改）下的鲁棒性进行系统评估。 技术手段：多智能体 LLM（Qwen3‑32b、Llama‑4‑Scout‑17b、Gemini‑3.1‑flash‑lite）生成与合并报告；VLM 采用 OpenFlamingo‑3B，CLIP ViT‑L/14 视觉编码器 + Perceiver Resampler + gated cross‑attention；LoRA 在语言层面实现参数高效微调；灰度字节图像 128×128；评价指标包括准确率、宏 F1、ECE、BERTScore、ROUGE‑L、技术 ID F1、手工评估与鲁棒性测试。 数据集：4000 条灰度字节图像（128×128）+ 取证报告，来源于 VirusShare，覆盖十个恶意软件家族（zbot、winwebsec、renos、smartfortress、tdss、zeroaccess、vundo、onlinegames、fakerean、cycbot），每族至少 400 样本；按 70/10/20 的比例划分训练、验证和测试。 性能比较：与基线（Image‑only CNNs、CLIP linear probe、1‑NN、模板/检索）对比，微调后的 VLM 在家族识别上达 91.3 ± 0.6%（ECE = 0.019），略低于 ResNet‑18（≈93%）；生成报告的 BERTScore 0.597、Cosine 0.856，技术 ID F1 0.471；模板/检索基线在文本相似度上更高，但缺乏样本特异性。鲁棒性评估显示，附加 1% 随机字节可使 VLM 准确率下降 11 点。 局限性：① 参考报告与标签由同一管线生成，潜在误差会随之传播；② 37% 测试样本为近似重复，提升了评估分数；③ 仅评估封闭集，未测试未知或正常文件；④ 128×128 图像可能丢失大文件的细节信息；⑤ 生成报告中存在伪造的 MD5 等字段；⑥ 传统文本相似度指标难以体现视觉驱动的真实性；⑦ 对字节级对抗扰动的鲁棒性仍需进一步提升。

---

## 671. Video Representation and Temporal Modeling for Shoplifting Detection in Retail Environments

**arXiv ID:** 2612.05594 | [PDF](https://arxiv.org/pdf/2612.05594v1)

**作者:** Simone Ricci `[一作]` (University of Florence), Alberto Del Bimbo `[通讯]` (University of Florence)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Object Detection` `Transformer` `Recurrent Neural Network` `Contrastive Learning` `Video` `Time Series`

本研究在零售监控视频中进行商品被盗事件的系统级检测，比较姿态（STG‑NF）与全帧视频（V‑JEPA2、RVM）表征以及多种时间评分模型。 创新点在于将视频基座模型冻结后与多种时间评分器联合，用统一实验协议公平对比各方案，并揭示不同数据源下的误差分布与特定失误模式。 技术手段包括V‑JEPA2与RVM两种自监督视频编码器、UR‑DMU、LSTM、LSTM+memory、RVM门控Transformer、MLP、Linear等时间评分器以及姿态基准STG‑NF。 使用三套数据集：内部阶段化零售场景（183条视频）、Kaggle Shoplifting 2.0（342条视频）和Ansari‑Singh合成数据（182条视频），共计707条视频进行评估。 与STG‑NF相比，RGB+V‑JEPA2+UR‑DMU在AUC‑ROC与AUC‑PR上提升显著（约0.85/0.49 vs 0.51/0.16），多数据集平均AUC‑ROC 0.874、AUC‑PR 0.583，且不同数据源表现差异明显。 局限在于实验仅在离线A100 GPU上完成，未测量实时推理延迟、能耗或边缘部署性能，且内部数据受隐私约束，缺乏跨设备、跨摄像头的验证。

---

## 672. Long-Form Joint Speech and Gesture Synthesis from Text with Diffusion Forcing

**arXiv ID:** 2612.05689 | [PDF](https://arxiv.org/pdf/2612.05689v1)

**作者:** Sen Yan `[一作]` (KTH Royal Institute of Technology), Gustav Eje Henter `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Sound` `Generation` `Data Synthesis` `Multimodality` `Transformer` `Diffusion model` `Score-based Model` `Text` `Audio` `Video`

提出了一种名为 Mahjong 的统一框架，能够直接从文本生成长时段的语音和 3D 姿态动作，并支持基于短视频参考的声音和手势风格仿真。 创新点包括：① 将语音时序预测与多模态生成分为两步（Ph-DiT + MM-DiT）并使用 RoPE 对齐时间轴；② 设计三层 Diffusion Forcing 的噪声调度，实现分块自回归生成时的稳定性；③ 通过内置 Classifier-Free Guidance 与可自适应权重实现单网络推理，同时兼顾语音与手势的不同条件强度。 使用 Diffusion Transformers（Ph-DiT 和 MM-DiT），RoPE 时间编码，Box‑Cox 变换，流匹配训练，Euler 采样，Mimi 声码器，SMPL‑H 姿态特征，AdaLN‑Zero 条件调节，CFG 方向等多种技术。 在两个大规模数据集上训练和评估：Seamless Interaction（约 2,187.8 小时）和 BEAT2（完整测试集）。 与 9 种 SDG 系统和 2 种 TTSG 系统进行客观/主观对比。Mahjong 在长时段生成稳定性、语音 WER、U/TMOS/NISQA、语音-手势同步、FGD、SVD 等指标上均优于 Gelina（TTSG）且与 SDG 系统相当或更好；在主观评测中，运动真实感 Elo 与 Seamless 接近，手势与语音的对应率显著高于随机。 局限性主要体现在：① 仍需 5 秒左右的配对语音‑手势参考才能实现风格仿真；② 对极长文本（> 10 段）时的跨段一致性仍有提升空间；③ 目前仅支持 3D SMPL‑H 姿态，未扩展到更复杂的手部或面部细节；④ 生成速度相对较慢（每段 32 步 diffusion 采样）。

---

## 673. Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own?

**arXiv ID:** 2612.05675 | [PDF](https://arxiv.org/pdf/2612.05675v1)

**作者:** Tong Zheng `[一作]`, Heng Huang `[通讯]`

**关键词:** `Artificial Intelligence` `Protein Structure Prediction` `Large Language Model` `Agentic AI` `Text` `Benchmark`

开发了Dream-Folding-Bench，一个基于CASP16的蛋白质结构预测基准，用来评估通用编码代理在无辅助神经网络条件下的性能。 创新点在于构建了可执行的实验环境，限制代理只能使用命令行和自写代码，系统地比较数据库访问与无数据库访问两种情境，并引入反馈机制衡量推理质量。 使用的技术包括通用编码代理（Claude Fable、Gemini、GPT等）、蛋白质数据库搜索工具（HH-suite、MMseqs2、HMMER）、经典力场（OpenMM Amber ff14SB）和Rosetta能量函数，以及基于GDT_TS、TM-score、lDDT的评估指标。 使用的数据集为CASP16（2024）53个靶点，覆盖75个评估单元，包含有模板和无模板四类目标。 通过与AlphaFold 3基准对比，并按模板可用性划分目标，评估结果显示最佳代理在无数据库访问时平均GDT_TS仅为24.1，开放式数据库访问时为56.9，仍低于AlphaFold 3，且在无模板目标上的性能相差一倍以上。 局限性包括：只能使用传统力场和已公开工具，无法调用深度学习模型；样本规模有限（53个目标）；评估时间和算力受限；代理对反馈识别精度不足；以及实验环境与真实科研条件存在差异。

---

## 674. Beyond the Drafting Boundary: Bi-Grained Self-Speculative Decoding via Verifier-Aligned Draft Subnets

**arXiv ID:** 2612.05672 | [PDF](https://arxiv.org/pdf/2612.05672v1)

**作者:** Xinxin Zhang `[一作]` (Nanjing University of Science and Technology), Chao Wu `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computation and Language` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出Bi-SSD，一种无需训练的双粒度自我推测解码框架； 创新点在于联合层级跳过和MLP通道裁剪，并通过验证器接受率自适应路由实现高效解码； 使用模型内部的层级影响和硬件延迟评估、演化搜索、MLP通道敏感度裁剪、补偿调整和Probe‑Aware Dynamic Routing（PADR）等技术； 在LLaMA‑2‑13B、CodeLlama‑13B、CodeLlama‑13B‑Python和Qwen1.5‑14B四个13B模型上，分别在CNN/DailyMail、XSum和GSM8K数据集上进行实验； 与传统自回归、Draft&Verify、KnapSpec和SWIFT等方法相比，Bi‑SSD在相同硬件和批量设置下实现了1.5–1.6×的推理吞吐量提升，且保持了与原模型相同的输出分布； 局限性包括仅在单卡A6000上验证，未评估更深或张量并行环境，以及未扩展到注意力头宽度裁剪或跨模态解码等场景。

---

## 675. Heard but Not Spoken: Locating and Mitigating the Paralinguistic Bottleneck in Spoken Language Models with Warning-Elicited Preference Training

**arXiv ID:** 2612.05670 | [PDF](https://arxiv.org/pdf/2612.05670v1)

**作者:** Hsiao-Ying Huang `[一作]` (National Taiwan University), Hung-yi Lee `[通讯]` (National Taiwan University)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Prompt Engineering` `Audio` `Text`

通过行为警示指南和警示引导的直接偏好优化（DPO）提升语音模型的情境意识，实现单步生成响应； 利用模型自身警示引导的响应作为偏好监督，避免外部奖励模型或示例；提出后训练DPO方法显著改善情境感知与语音实现； 使用行为警示提示、DPO（直接偏好优化）、LoRA微调、线性探针与层级表征分析等技术； 使用SpeechParaling-Bench（Situational Adaptation子集）、EchoMind、构造的五维情境语料以及VoiceBench评测数据集； 通过与基线推理时提示（+Warn、+Warn+Plan）以及SFT、OPSD等后训练方案进行pairwise评估；在SpeechParaling-Bench上win‑rate从37.0%提升至58.1%，EchoMind从52.1%提升至53.6%，超越两步提示；同时提升语音实现分离度并保持通用能力； 仅间接评估语音实现；训练数据为合成语音，可能与自然语音差异；实验仅在Step‑Audio2‑mini上，未在其他模型、语言或口语环境验证。

---

## 676. CoReSplat: Coverage-Aware Scaffold Refinement for Feed-Forward 3D Gaussian Splatting

**arXiv ID:** 2612.05662 | [PDF](https://arxiv.org/pdf/2612.05662v1)

**作者:** Haoren Zheng `[一作]` (Zhejiang University), Yi Yang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Gaussian Splatting` `Image` `Benchmark`

提出了一种基于查询的前向3D高斯重建框架 CoReSplat，能够在固定的查询预算内实现灵活的原始体素放置。 核心创新点包括：角度覆盖采样（ACS）通过多视角角度间隙分配查询；场景‑射线几何注意力（SRGA）采用 Scene‑Ray RoPE 编码全局位置与视角方向；以及基于局部间距的框架细化机制，提升几何与外观融合。 所用技术包括多视角角度采样、Scene‑Ray RoPE、跨视角注意力、局部间距尺度的偏移参数化、深度一致监督、以及可训练的查询与高斯属性解码器。 在 DL3DV Benchmark 上进行实验，使用 140 个测试场景并评估 2、4、12 个输入视图。 与 Pixel‑Aligned 与 Query‑Based 基线（QuerySplat、LocusGS 等）对比，CoReSplat 在所有视图数下在 PSNR、SSIM 和 LPIPS 上均优于所有方法，尤其 LPIPS 减少 11.1%–18.5%，PSNR 提升 1.19–1.72 dB。 局限性包括：查询数量固定、对深度与相机估计误差敏感、缺失表面会影响重建质量、采样过程顺序性导致可扩展性与速度受限。

---

## 677. Design and Evaluation of Mamba Inference on a Programmable CGLA

**arXiv ID:** 2612.05664 | [PDF](https://arxiv.org/pdf/2612.05664v1)

**作者:** Takuto Ando `[一作]` (Nara Institute of Science and Technology), Yasuhiko Nakashima `[通讯]` (Nara Institute of Science and Technology)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

实现了 Mamba-130M 的推理加速，在 CGLA FPGA 上通过有序投影和状态更新实现了低内存、高能效的生成。 创新点在于将独立投影行的分组与 DMA 缓冲区权重重用相结合，在硬件限制下保持累加顺序，显著降低调用次数和主机准备成本。 采用了 CGLA 可编程粗粒度可重构阵列、DMA 直接内存访问、硬件浮点乘加、硬件累加顺序保持、以及主机-加速器协同的状态管理。 使用 Mamba-130M 检查点（约1.3亿参数）作为模型，并在单个 token、10 token 与 128 token 的生成实验中评估。 与 RTX 4090、GTX 1080 Ti、Jetson AGX Orin 等平台比较，CGLA 通过调用减至 92.5% 并权重重用将 128 token 生成时间从 732 秒降至 167 秒，能耗提升 3.4 倍，达到 0.64 tokens/J。 局限性包括仅评估了 Mamba-130M，未覆盖更大模型或更长预填，未实现多请求并发或完整的 Mamba-2 SSD 支持，以及对硬件功耗估算依赖模型假设。

---

## 678. A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt

**arXiv ID:** 2612.05667 | [PDF](https://arxiv.org/pdf/2612.05667v1)

**作者:** David Hartmann `[一作]` (Weizenbaum Institute), Arman Noroozian `[通讯]` (European Commission, Joint Research Centre)

**关键词:** `Computation and Language` `Safty and Privacy` `Retrieval` `Transformer` `Large Language Model` `Text`

本文设计并实施了一个可复现的“honeypot”审计框架，利用24个人工合成的研究员个人主页，在120天内每天向六大生成式AI聊天机器人服务（OpenAI、Anthropic、Google Gemini、Perplexity、Mistral、xAI Grok）发送问询，记录服务器日志与返回结果，以评估它们在实时检索阶段对 robots.txt 和 meta‑tag 同意信号的遵守情况。 创新点在于：①首次将受控 honeypot 与生成式 AI 的实时检索结合，系统考察同意信号的即时合规性与撤回效果；②揭示不同服务在检索流程中使用的代理身份和时序差异，证明同意信号的影响仅限于首次索引而非实时查询；③提出基于日志与 LLM 判定的客观检索覆盖率评估方法，为未来的 AI 合规审计提供可复制模板。 技术手段包括：服务器日志采集（记录 user‑agent、请求路径与时间戳）；自定义脚本按固定时间表向各服务 API 发送四种探测问询（身份、隶属、作者、URL 直接查询）；gpt‑4o‑mini LLM 作为判定器自动评判返回内容是否包含受限页面信息；网络地址归属检查（利用公开爬虫 IP 范围与反向 DNS）验证请求来源；时间同步匹配与窗口算法关联日志与 probe，识别同意信号读取与页面获取的先后顺序。 数据集为：24 个人工构造的研究员个人主页（每人唯一 URL），按四种同意信号（无限制、机构级 robots.txt、个人级 robots.txt、HTML meta‑tag）划分，并在 7 月 7 日切换信号，形成两组 T_1（发布即受限）与 T_2（发布后受限）实验；实验持续 120 天，收集 69,185 次 probe、服务器日志与返回结果。 比较方法：将检索成功率（返回包含特定页面内容的比例）与同意信号状态（有/无、机构/个人/meta‑tag）及时间点（发布前/发布后/撤回）关联；通过差分分析（pre‑post 对照控制组）评估信号添加与撤回对检索率的影响；结果显示：四家服务（OpenAI、Anthropic、Google Gemini、Perplexity）在 T_1 条件下检索率降至 0–1%，但添加信号后对已索引内容的影响微弱；撤回后，部分服务（Gemini、Perplexity）在数天内恢复检索率，表现出显著的合规差异；整体合规率在 30–50% 左右，表明技术上仍存在显著偏差。 局限性包括：①样本仅为 24 个合成页面，难以代表真实多样化内容；②仅评估 API 端，无法跟踪通过第三方索引或缓存返回的内容；③日志无法区分代理与实际抓取行为，导致部分非合规可能被误判为合规；④某些服务在实验期间经历 API 变更或限流，影响成功率统计；⑤gpt‑4o‑mini 作为判定器可能对 OpenAI 结果产生偏倚；⑥撤回后索引更新延迟未能在观察窗口内完全捕捉；⑦未覆盖浏览器端交互或防火墙层面的行为。

---

## 679. ICE: One Input Corrector for Many Frozen Models Across Unseen Domains

**arXiv ID:** 2612.05649 | [PDF](https://arxiv.org/pdf/2612.05649v1)

**作者:** Xintao Pang `[一作]` (Macao Polytechnic University), Tao Tan `[通讯]` (Macao Polytechnic University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Domain Adaptation` `Convolutional Neural Network` `Auto Encoder` `Image` `Biomedical Data` `Ultrasound`

提出 ICE，一种在输入空间对图像进行结构保持的校正器，使得冻结的分割专家可以在不修改权重的情况下共享同一输入纠正。 创新点在于把成像偏移的适应从模型权重迁移到共享输入空间，并利用多专家梯度协调与自适应混合门实现跨架构、跨域的鲁棒校正。 技术包括基于结构编码器和成像编码器的解码器自重构、参考图像对齐、任务梯度多目标协调（MGDA）以及自适应混合门。 数据集涵盖三种超声分割任务（心脏、乳腺、甲状腺）和 RGB 的显著目标检测，分别使用 CAMUS、BUS-BRA、DDTI 等源域及多家医院外部评测域。 与原始输入、传统预处理（Histogram、CLAHE、FDA、CUT）以及联合重训练等基线比较，ICE 在 104 组超声外部组合和 32 组 SOD 组合中获得 132/136 的正向提升，平均 Dice 增益 5.8–20.3pp，SOD maxF 增益 1.17pp，且显著优于单模型重训练。 局限在于仍需少量代表专家进行校准，无法直接适用于无梯度信息的黑盒专家；对极端成像偏移时可能出现对不同专家产生相反效应的负迁移；并未引入局部解剖约束。

---

## 680. Punctum: Selective Token Extraction and Evidence Adaptation for AI-Generated Video Detection

**arXiv ID:** 2612.05684 | [PDF](https://arxiv.org/pdf/2612.05684v1)

**作者:** Haojin He `[一作]` (University of Chinese Academy of Sciences), Jun Wan `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Vision Language Model` `Video` `Benchmark`

设计并实现了 Punctum 框架，先通过时空 token 选择模块挑选最具辨识力的局部特征，再用上下文引导的证据适配模块对其进行层级适配与融合，最后通过 Q-Former 读取聚合得到视频级表示，用以检测 AI 生成视频。 创新点包括：① 通过邻时相似度残差进行时空 token 选择，并跨层聚合排名保证信息覆盖；② 引入全局上下文加权的层融合与 Q-Former 读出，实现对选定特征的任务特化适配；③ 采用真实视频嵌入的局部异常检测（LOF）作为最终评分，显著提升对未知生成器的检测性能并降低对训练头的依赖。 技术细节：预训练视觉编码器（如 V-JEPA）提取多层特征；局部邻域匹配与残差评分；区域划分与 token 选择；Bottleneck adapter、层归一化、MLP；全局摘要加权融合；Q-Former 读出；Local Outlier Factor 统计异常评分；二分类交叉熵训练。 使用 AIGVDBench（公开/闭源）和 GenVidBench 两个基准；训练集为真实视频与 Open‑Sora 生成视频，测试集覆盖多种公开与闭源生成器；评估 AUC 作为主要指标。 与七个冻结视觉编码器的 Last‑linear 基线、均匀采样以及多种现有检测方法（DeCoF、D3、V‑PVP、TRACE 等）进行对比；Punctum 在 AIGVDBench（公开/闭源）与 GenVidBench 上平均 AUC 超过 95%，在仅使用 1.4% token 的情况下达到最高 AUC，且显著降低推理延迟。 局限性：对预训练编码器的特定层与区域划分参数敏感；需要真实视频参考，若训练数据与测试分布差异过大可能影响性能；尚未验证在更高分辨率或极长时序视频上的效果；缺乏对抗性攻击和鲁棒性分析。

---

## 681. HarnessTax: How Much Does the Harness Matter for Coding Agents?

**arXiv ID:** 2612.05657 | [PDF](https://arxiv.org/pdf/2612.05657v1)

**作者:** Melissa Z. Pan `[一作]` (University of California, Berkeley), Matei Zaharia `[通讯]` (University of California, Berkeley)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

对八种模型在三种主流生产式编码代理套件（Claude Code、Codex CLI、Pi）以及四个基准（SWE‑bench Lite、Terminal‑Bench 2.0、4.0、Science 0.1）进行系统评估，分析套件（harness）及其各个组成部分对成本与成功率的影响，并通过一次性修改单一组件的实验来定位成本与性能的来源。 首次将套件层面与单个组件层面结合，量化“套件税”（harness tax）——即在成功率相近的情况下，不同套件产生的成本差异，并揭示：1）套件对成本影响远大于成功率；2）大部分额外成本来自工具定义、未使用工具、累积上下文重发以及子代理调用；3）单一组件改动可显著提升成本却不提升成功率；4）简单四工具套件 Pi 在所有基准上均达到成本-成功率 Pareto 前沿。 使用大语言模型 API（Claude 5、Opus 5.5、GPT‑5.6 等），搭配不同的套件实现；通过对每一次模型调用的记录（prefix 与累积上下文拆分、工具调用计数、子代理调用等）实现成本拆解；利用配套的脚本和 Bootstrap 统计方法评估显著性差异；使用对等任务对比（同一模型在不同套件下），并对单一组件改动进行 controlled 实验。 SWE‑bench Lite、Terminal‑Bench 2.0、4.0、Terminal‑Bench Science 0.1 四个公开基准，共计 7,092 次运行；覆盖短任务（分钟级）与长任务（小时级），包括 bug 修复、系统编程、科学计算等多样化场景。 通过任务级配对比较，计算每个模型在不同套件下的成功率差异与成本比（harness tax）；使用配对符号翻转检验与 95% 置换置信区间评估显著性；结果显示：在相似成功率的 36/72 比较中，成本差异显著（median 1.33×，max 5.1×），但成功率差异很少（仅 2/72 显著且无多重检验修正后更少）。单一组件实验显示：开启子代理可使成本提升 3–14×，但成功率无显著提升；更换工具集或截断工具输出可降低成本 20–60% 但不影响成功率；过度压缩上下文会降低成功率并延长跑时。 局限性包括：1）所有基准均公开，模型可能已在训练中见过任务，隐藏套件差异；2）未评估实际用户交互、体验与安全性；3）实验规模大、成本高，难以覆盖所有可能的套件配置；4）只关注通用式套件，未深入领域专用或自适应套件；5）成本拆解基于 token 计费，未考虑硬件、网络等其他资源成本。

---

## 682. ReferClearly - Enabling Referring Segmentation on Specialized Domains with Expressions from Reinforcement Learning Enhanced VLMs

**arXiv ID:** 2612.05643 | [PDF](https://arxiv.org/pdf/2612.05643v1)

**作者:** Tristan Piater `[一作]` (Carl Zeiss AG), Joachim Denzler `[通讯]` (Friedrich Schiller University Jena)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Supervised Fine-Tuning` `Image` `Multimodality`

提出一种通过强化学习微调视觉语言模型，利用分割模型的准确率作为奖励，生成更精准的人工合成指代表达，并用这些表达训练专业领域的指代分割模型。 创新点在于将分割准确率直接作为生成模型的奖励，构造一种端到端的自适应训练流程；同时在强化学习过程中同步微调分割模型以缓解域差距。 使用的技术包括GRPO强化学习、LoRA微调的多模态大型语言模型（Qwen、Gemma 等）、Segment Anything Model 结合 DIT 或 LISA 的指代分割框架，以及随机裁剪等数据增强手段。 实验基于四个专业领域的实例分割数据集：MVTec D2S、ISAID、TrashCan 1.0、EMParticles；并在 RefCOCO 上预训练模型。 与无微调、off‑the‑shell 生成表达、Pseudo‑RIS 等基线对比，平均提升 mIoU 约 20%（相较无微调）和 11%（相较 off‑the‑shell），在各数据集上表现显著优于现有方法。 主要限制是奖励模型的依赖可能导致过拟合，且在面对真实人类表达时的通用性尚未完全验证，实验规模受限于有限的人类测试样本。

---

## 683. One Memory, Three Interfaces: Aligned Latent Codes for Shared World Memory and the Capacity-Interference Limit

**arXiv ID:** 2612.05638 | [PDF](https://arxiv.org/pdf/2612.05638v1)

**作者:** Haoxuan Jia `[一作]` (Nanyang Technological University), Bin Chong `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Reinforcement Learning` `World Model` `Vision-Language-Action Model` `Multimodality`

提出 BindGram 模型，统一生成、语言查询与动作控制三种接口共享同一几何一致的潜在记忆存储。 创新点在于：①将记忆资产本身作为统一对象；②通过写侧对齐与读侧容量限制实现跨接口可读写；③给出容量下限（特征值尾和）与传输误差上界的理论证明。 技术细节包括：共享代码空间、桥接变换 ϕ 与其近似逆 ϕ⁻¹、写侧对齐损失、读取适配器的 L_j‑Lipschitz 限制、冻结主干的训练架构以及多视角重投影损失；实验采用线性高斯实例验证理论。 使用的数据集：合成控制域（已知子空间维度）以及多任务现实嵌入基准（WorldScore、RealEstate10K、LIBERO、SimplerEnv 等）。 对比方法包括：专属记忆、拼接记忆、模块隔离、共享无对齐、统一骨干等八种；在合成域跨接口一致率从 0.43 提升到 0.94；在现实基准中与最强公开或基于记忆的系统竞争，表现相近或略优。 局限性：容量下限仅在已知维度的线性高斯情形可验证；共享架构不一定带来性能提升；写侧约束与读取容量占主导，导致连续目标精度下降；统一骨干的对比受实现差异影响。

---

## 684. Boundary versus Coboundary Reduction: Geometry and Complexity

**arXiv ID:** 2612.05618 | [PDF](https://arxiv.org/pdf/2612.05618v1)

**作者:** Nello Blaser `[一作]`, Erlend Raa Vågset `[通讯]`

**关键词:** `Computational Geometry`

研究了Rips和Čech过滤在几何约束下的边界/余边界简化成本，并给出了度-1持久性计算的上界与下界。 发现相对邻域图与Gabriel图的稀疏性可限制简化成本，提出在线性大小图上获得O_d(m^6)和O_d(m^5)的最优上界，并给出线性点和扰动多边形的匹配下界，展示了边界和余边界算法的Θ(m)成本分离。 采用几何图论、拓扑简化算法（边界简化、余边界简化加清除和明显对），以及潜能函数分析与特定点集构造。 没有使用外部数据集，而是构造了线性点、扰动多边形和极限维度点集等实验点集来验证理论。 通过比较边界简化和余边界简化的加法次数和总成本，证明在最坏情况下边界简化的成本可达O(m^6)而余边界简化仅O(m^5)，在特定构造下可实现Θ(m)的成本差异。 主要局限是上界仍可能过于宽松；对平面Rips/Čech的下界是否最优仍未定；对不同细化策略的依赖性及更高维持久性度的分析缺失。

---

## 685. An Evaluation Framework for Agentic AI in Manufacturing Standard Operation and Maintenance Procedures

**arXiv ID:** 2612.05633 | [PDF](https://arxiv.org/pdf/2612.05633v1)

**作者:** Anastasios Koukas `[一作]` (University of Groningen), Christos Emmanouilidis `[通讯]` (University of Groningen)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Tabular`

本文提出并验证了一套面向工业标准操作程序（SOP/SMP）的Agentic AI评估框架，并在合成的制造维护场景下使用开源大型语言模型进行实验。 创新点包括：①将Agentic AI的感知–规划–执行–反思四阶段映射到工业错误处理流程；②设计覆盖错误识别、交互效率、升级适宜性、程序准确性、幻觉率、轨迹完整性、稳定性、跨语言和鲁棒性等多维度评价指标；③通过共创工作坊从工业伙伴处获取真实流程需求，构建可扩展的数据模型。 技术手段主要包括：使用Qwen2.5-7B-Instruct作为Agentic AI，基于vLLM/HuggingFace部署；构造多轮对话prompt实现感知与规划；采用LLM-as-judge（Llama‑3.2‑3B）评估轨迹完整性；利用多轮输入变体（词语删减、语言切换、噪声注入）对鲁棒性与跨语言性能进行测试。 使用合成的工业维护数据集，基于真实维护流程生成的错误日志、SOP/SMP文本和角色层级信息；数据保留了错误类型、升级规则和多语言输入，但并未公开真实工厂数据。 通过六个核心任务（错误识别、指令检索、角色升级、程序执行、结果报告、跨语言一致性）在25个场景下评估，得出以下指标：错误识别率80%、交互效率1.25回合、升级适宜率88.4%、程序准确率86.1%、幻觉率5.5%、轨迹完整性82.2%、稳定性100%、跨语言一致性86.1%、鲁棒性91.4%。整体表现良好，但模型仍存在幻觉和跨语言/鲁棒性缺陷。 局限性包括：①合成数据缺乏真实工况多样性；②仅使用单一开源模型，模型规模与工业安全需求尚不匹配，易产生幻觉；③未覆盖多模态感知（传感器、图像、语音）和真实工业数据验证；④跨语言评估仍受限于少量语言样本。

---

## 686. Second Opinions or Echoes? Measuring Shared Errors Across LLM Peer Review Stages

**arXiv ID:** 2612.05742 | [PDF](https://arxiv.org/pdf/2612.05742v1)

**作者:** Yuxiang Wei `[一作]` (Georgia Institute of Technology), Jonas Mueller `[通讯]` (Handshake AI)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text`

对6个机器学习会议的1404份论文，使用8种不同LLM面板进行独立评审、答复、讨论和区域主席决策，评估其与人类评审的一致性和误差； 证明LLM面板共享盲点、误差高度相关且扩展收益递减，提出四条设计准则并对六种改进方案进行实验验证； 采用多模型LLM推理、对话模拟、误差相关分析以及与人类评审的对比； 1404篇会议论文及其人类评审记录（OpenReview），覆盖ICLR 2021/22/25、NeurIPS 2022/23、ICML 2025； 与人类评审平均、讨论等方法对比，发现LLM面板的得分相关性仅匹配2.4‑3.0人类评审，误差相关性高达0.36‑0.62；讨论与修正均未提升准确率； 依赖训练数据、缺乏代码执行与文献检索能力、仅以已记录人类评审为参考，无法覆盖真实评审过程中的所有信息。

---

## 687. Arrayset Revisited

**arXiv ID:** 2612.05746 | [PDF](https://arxiv.org/pdf/2612.05746v1)

**作者:** David Hardin `[一作]` `[通讯]` (Collins Aerospace), David Hardin (Collins Aerospace)

**关键词:** `Logic in Computer Science`

实现并验证了一种基于 Rust 子集（RAR）的数组集合数据结构，构建了从 RAR 到 ACL2 的源到源翻译链，并在 ACL2 中完成了完整的功能正确性证明；同时对 Verus、模型检验和符号执行等现代验证工具进行对比。 创新点在于：① 将 Rust 作为 HLS 语言的可行性验证；② 设计了 RAR 子集与 RAC 的一一对应映射；③ 开发了 Plexi 翻译器实现 RAR→RAC→ACL2 的自动化流程；④ 在 ACL2 中为任意大小数组提供了完整的功能证明，突破了传统模型检验与符号执行的规模瓶颈。 使用的技术包括：Rust + RAR 子集、Plexi 源到源翻译器、RAC（Restricted Algorithmic C）翻译到 ACL2、ACL2 定理证明、Verus SMT 后端、模型检验（Gryphon）与符号执行（Bakar Kiasan）。 数据集主要是基于 Simulink/SPARK 的 Arrayset 示例（原始 Simulink 模型→SPARK→Rust），没有使用公开的标准数据集；重点在于该集合实现的代码及其规格。 比较方法：① ACL2 在理论上可处理任意大小数组，但需要手工编写辅助定理；② Verus 在规模上可自动证明大于十亿元素的数组，且能推导无重复性；③ 模型检验只到数组大小 3，符号执行到 8；因此 Verus 的可扩展性和易用性明显优于传统方法。性能方面，Verus 能在几分钟内完成大规模证明，ACL2 需要人工介入和较长证明时间。 局限性包括：ACL2 对排列、集合变换的支持有限，需要额外的手工证明；Verus 对集合/多重集合的推理不足，缺乏对循环不变式和序列/集合之间转换的直观支持；此外，RAC 与 Rust 的对应关系在复杂语言特性（如闭包、trait）上存在局限，未来的工具链需要进一步完善。

---

## 688. Agentic AI over Edge-Cloud Networks: Task-Centric Microservice Orchestration under Communication Constraints

**arXiv ID:** 2612.05769 | [PDF](https://arxiv.org/pdf/2612.05769v1)

**作者:** Xinbo Yu `[一作]` (Peking University), Lingyang Song `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Agentic AI` `Text`

设计了面向 Agentic AI 的边缘-云协同微服务框架，并提出 ARES 调度算法，在满足延迟和能耗约束的前提下最大化工作流可靠性。 创新点在于：①将工作流上下文传播动态建模为跨层通信负载；②提出可靠性下界 surrogate 与对数近似，利用分段线性化将非凸目标转化为 MILP；③首次在 Agentic 工作流中同时考虑多尝试与迁移，形成全局最优的可靠性调度。 核心技术包括：可靠性下界优化、对数近似、McCormick envelope、分段线性化、混合整数线性规划（MILP）以及分支定界求解；配合 DAG 与微服务的映射实现可执行调度。 使用了 GSM8K、HumanEval、WinoGrande、ARC‑C、HotpotQA 等数据集进行 API Profiling，估计任务成功概率和 token 统计；边缘侧使用 DeepSeek‑R1‑Distill‑Llama‑8B 等模型，云侧使用 Qwen3‑Next‑80B‑A3B‑Instruct 等大模型。 通过与 FrugalGPT、DyLAN、HEFT、Min‑Min、CPOP 等基线以及 exhaustive‑search 在 8‑节点小规模实例中的对比，ARES 的可靠性平均提升≥50%，在 12‑节点大规模实例中与最优解差距≤5%；在不同预算、带宽与重试深度下均保持领先性能。 局限性包括：①假设工作流为单个固定 DAG，未考虑动态生成；②能耗模型仅覆盖边缘设备，忽略云端能耗；③参数（如 β、传输速率、计算功率）依赖经验估计；④MILP 的规模随节点数和尝试数指数增长，实际大规模部署仍需启发式或近似方案。

---

## 689. An Integration of Axiomatic Set Theory with ACL2

**arXiv ID:** 2612.05735 | [PDF](https://arxiv.org/pdf/2612.05735v1)

**作者:** Matt Kaufmann `[一作]` `[通讯]` (University of Texas at Austin), Matt Kaufmann (University of Texas at Austin)

**关键词:** `Logic in Computer Science`

在ACL2中实现了ZFC集合论的正式化，构建了ACL2(zfc)系统，提供了系统视图与逻辑视图两种解释，并通过假设函数避免了哥德尔不完备性的悖论；在此基础上实现了集合论库、证明示例和高阶逻辑的翻译； 将ACL2强大的自动化推理能力与ZFC集合论的表达力相结合，首次在ACL2中引入假设函数机制实现双重视图，既保持ACL2的易用性，又能表达无限集合与函数； 使用ACL2宏（如zsub、comprehension、replacement、zify等）、假设函数、宏展开与强制（force）机制、Set-Theory目录下的规则与证明助手； 无数据集（理论证明性质的论文） 通过示例证明了康托定理、Schröder–Bernstein定理、传递闭包正确性、∈-归纳原理等；并展示了对高阶逻辑的翻译和拓扑、代数、实数（Dedekind割）等数学库的构建；目前未给出对比实验或性能数值； 证明自动化仍有限，需手工辅助；数学库尚不完整，未来需要扩展；目前主要在ACL2内部实现，缺乏对外部系统验证的实证评估；

---

## 690. Hardness of the Bounded-Cost Dynamic Flow Problem in a Fixed Graph

**arXiv ID:** 2612.05707 | [PDF](https://arxiv.org/pdf/2612.05707v1)

**作者:** Naoyuki Kamiyama `[一作]` `[通讯]` (Kyoto University), Naoyuki Kamiyama (Kyoto University)

**关键词:** `Computational Complexity` `Optimization` `Graph`

本文证明了在固定图结构下的有界成本动态流问题属于PP难，完成了此前只给出NP难度但未确定固定图下复杂度的空白。 创新点在于将MajoritySAT的PP完全性通过精细构造的动态网络与成本约束映射到该问题，证明了即使图形大小不变，问题仍具备高复杂度。 主要采用了复杂的多项式时间归约、权重向量编码、对偶线性系统求解以及构造“典型计划”和“势能函数”的技术，以实现从布尔可满足性计数到流成本的转换。 论文没有使用实际数据集，而是基于抽象的布尔公式实例和理论构造的网络结构进行证明。 通过与已知PP完全问题MajoritySAT的归约，论文展示了该问题的计算复杂度不低于PP，说明其在理论上与NP问题相当或更难；并未给出实验性能指标。 局限性在于仅讨论了单源单汇、固定图的情况，未对多源多汇或动态图变化的情形做分析；此外，证明的归约相当繁琐，实际实现困难。

---

## 691. ARISE: Understanding Failure Modes and Improving the Performance of RLT in Practice

**arXiv ID:** 2612.05720 | [PDF](https://arxiv.org/pdf/2612.05720v1)

**作者:** Junyu Lu `[一作]` (Dobot Robotics), Guanwu Li `[通讯]` (Dobot Robotics)

**关键词:** `Computation and Language` `Transformer` `Retrieval-Augmented Generation`

---

## 692. Enhanced Two-Phase Membership Inference Attacks on Large Language Models

**arXiv ID:** 2612.05728 | [PDF](https://arxiv.org/pdf/2612.05728v1)

**作者:** Ahmad Mohammadi `[一作]` (Ruhr University Bochum), Ivan Habernal `[通讯]` (Ruhr University Bochum)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本研究针对大型语言模型的会员推断攻击（Membership Inference Attack）进行系统探讨，提出了基于信息理论特征选择与多信号集成的 ETP‑MIA 框架，并在 LLaMA‑3 上实测检测版权书籍是否出现在预训练数据中。 创新点主要在于：①利用条件互信息（CMI）、k‑NN 与 mRMR 等信息理论方法对 34 种 MIA 信号进行自动选择，只保留最具区分性的子集；②采用 STACK、XGB、RF 等集成聚合捕捉信号间的非线性交互；③将短文本（仅数十 token）上的会员推断精度提升至与长文本相当；④通过真实书籍案例验证方法在无训练集公开信息的情形下的可行性。 核心技术包括：信息理论特征选择（CMI、KNN、mRMR）；多信号聚合（LOGISTIC、MLP、STACK、XGB、RF、MMD）；统计决策（Anderson–Darling、Mann‑Whitney U、Kolmogorov‑Smirnov）；Token‑level 评分方法（ConReCall、Min‑K%++、ReCaLL 等）以及自定义的 TokMI 统计。 实验使用了三大公开数据集（WikiMIA、MIMIR、BookMIA）以及作者自建的代理书籍集和 LLaMA‑3 目标书籍集合，覆盖 32/64/128 token 长度、7‑gram/13‑gram 以及多种模型（Pythia、Mamba、GPT‑NeoX、LLaMA‑3 等）。 与 Perplexity、Reference Likelihood、Zlib、Min‑K%、Min‑K%++、ReCaLL、ConReCall、ScaleUp 等基线方法比较，ETP‑MIA 在所有长度、模型和数据集上均实现了最高 AUROC（大约 0.85‑0.95），平均提升约 4–8%，且在短文本（32 token）上仍能保持 0.8 以上的 AUROC。 限制方面：①缺乏公开训练数据可验证的真实成员标签，导致对成员与非成员的判定仅能得到“证据”而非绝对证明；②统计检验假设每本书的分数独立，实际可能存在相关性；③在 LLaMA‑3 的真实世界实验中，无法获得确凿的非成员样本，影响对时间漂移等潜在偏差的评估。

---

## 693. Think Less, Act Better: Adaptive Reasoning for Vision-Language-Action Models

**arXiv ID:** 2612.05733 | [PDF](https://arxiv.org/pdf/2612.05733v1)

**作者:** Simon Sukup `[一作]` (ETH Zürich), Oier Mees `[通讯]` (ETH Zürich)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Multimodality` `Sequential`

提出了AWARE，一种离线自适应身体推理方法，使视觉-语言-动作(VLA)模型能够在每个控制步骤根据当前状态决定何时、何种程度以及何种内容进行推理。 创新点在于：①使用动作预测误差作为任务相关信号来挑选最有用的推理原语；②通过一致性蒸馏将这些状态依赖的推理知识转移回同一模型，既保持了完整推理模型的行为，又实现了自适应推理。 技术手段包括：基于全推理策略的离线候选掩码生成、动作误差评估、最小误差加长度优先的选择规则、以及包含推理监督、动作监督、KL散度和隐藏状态对齐的自蒸馏损失。 使用的基准数据集包括：LIBERO‑90（90个语言条件操作任务）、LIBERO‑PRO（带扰动的同任务）、RoboCasa（两条基于Kinova Jaco的抓取‑放置任务）以及真实 WidowX 机器人上的四个抓取‑放置任务。 与无推理、全推理以及固定推理子集等方法比较，AWARE 在保持 88.2%/32.0% 成功率的同时，平均减少 11.7%–29.8% 的推理原语，令推理长度降低 16.2%–29.4%，推理解码延迟降低 73–87 ms，且在分布外情景和未知指令下仍保持或优于全推理性能。 局限性包括：①只评估短期推理效果，可能忽视跨步长推理价值；②依赖已有的推理原语定义，无法自动发现新原语；③未直接优化推理解码延迟或长周期任务回报，未来可结合强化学习进一步平衡推理成本与控制性能。

---

## 694. CommonsWire: A Maintained, Rights-Checked Corpus of Openly Licensed News in 50 Languages

**arXiv ID:** 2612.05772 | [PDF](https://arxiv.org/pdf/2612.05772v1)

**作者:** Obada Kraishan `[一作]` `[通讯]` (Texas Tech University), Obada Kraishan (Texas Tech University)

**关键词:** `Computation and Language` `Text` `Benchmark`

CommonsWire 通过读取新闻机构页面，构建了一个包含 297,287 篇公开许可新闻全文、许可信息及作者署名的可共享语料库。 其创新点在于对每篇文章进行细粒度许可核查，使用注册表记录发布者页面、日期和确切摘录，自动处理翻译、日期变更、第三方内容、重复和删除，并每周更新。 采用 Python 自动化抓取（REST 接口、Wikimedia 转储、sitemap），配合机器人协议、延迟、签名请求，利用内容哈希、5-gram Jaccard 指纹、规则引擎实现翻译匹配和重复检测。 主要数据来自 9 家新闻机构（Global Voices、Wikinews、Factly 等），覆盖 62 个源、50 种语言、从 2001 年到 2026 年共 297,287 篇文章，并与 Common Pile、Open Newswire 的公开许可列表进行对照。 与 Common Pile v0.1 与 Open Newswire 的标签进行时间对照，发现 31 家机构在注册表中标记为开放许可，但列表标签存在差异；CommonsWire 通过逐行验证的方式，确保许可准确，保持 297k 行数据，更新速度每周完成。 局限性包括样本规模小、来源偏少（Global Voices 占比 67%）、部分文章被阻止（44,206 行）、翻译匹配误差、文本质量问题（Wiki 语法残留、短篇文章），以及仅基于发布者声明的许可，可能不完全符合各国法律。

---

## 695. SVIPE: Sequentially Verified Prior Elicitation for Guaranteed Knowledge-Driven Bayesian Inference

**arXiv ID:** 2612.05696 | [PDF](https://arxiv.org/pdf/2612.05696v1)

**作者:** Giulia Foroni `[一作]` (Universite Cote D'Azur), Marco Lorenzi `[通讯]` (Universite Cote D'Azur)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Biomedical Data` `Tabular` `Time Series` `Electronic Health Records`

本文提出并实现了 SVIPE（Sequentially Verified Prior Elicitation）框架，用多代理（查询、专家、验证）对大型语言模型生成的医学知识进行迭代验证，并将可信度加权后的信息融入贝叶斯先验。 创新点在于：①引入序列化验证机制，使先验提取在有限步内终止、单调改进；②提供理论保证，包括收敛性、风险下降、方差收缩与样本复杂度提升；③通过可信度阈值将知识可靠性量化并嵌入贝叶斯更新。 技术手段包括：多代理交互框架、基于专家-验证权重的产品专家更新、LLM检索与生成（Claude Sonnet 4.6、GPT‑5.5）、结构化验证评分、理论证明（收敛性、风险与方差分析）。 实验使用两个真实临床生存分析数据集：恶性肺癌（MLC，214例）与 Framingham Heart Study（FHS，4435例），分别包含 7 与 14 个临床协变量。 性能评估采用 10‑折交叉验证，比较了无先验、未验证先验、直接 LLM、检索‑仅、错误先验、随机权重等基线；使用 C‑index、IBS、Bayesian/Mean 风险等指标。结果显示，SVIPE 在低样本量（MLC）下显著提升 C‑index 与 IBS、降低风险，优于所有基线；在大样本 FHS 上差异减小，说明在数据丰富时后验更受观测数据主导。 局限性包括：①验证器仍需人工，难以实现完全自动化；②理论证明以高斯约束为基础，非高斯情况尚未覆盖；③当真实数据与先验不一致时，高可信度可能引入偏差；④在样本量充足的环境中，SVIPE 的增益有限。

---

## 696. CARAT: Contrast-Aware Token-Normalized Rollout Allocation for Efficient Group-Relative Policy Optimization

**arXiv ID:** 2612.05757 | [PDF](https://arxiv.org/pdf/2612.05757v1)

**作者:** Caleb Nguyen `[一作]` (University of Bristol), Arjun Subramanian `[通讯]` (ETH Zurich)

**关键词:** `Machine Learning` `Reinforcement Learning` `Transformer` `Contrastive Learning` `Text` `Benchmark`

提出一种基于有效对比（contrast）和Token密度的多波段（multi-wave）回合分配器，显著提升RLVR中多步推理模型的训练效率与准确率。 创新点在于：①将回合成本按生成Token计价并用Beta–Binomial理论求得期望对比增益；②采用严格凹的信噪比（SNR）效用函数，自动平衡不均衡和饱和的回合；③引入双头共轭预测器同时估计结果概率与条件长度；④采用波级（wave‑causal）基线消除可选停止偏差。 技术手段包括：Beta–Binomial对比增益闭式求解、Token加权水填充分配、双头共轭预测网络、波级无偏GRPO基线、以及轻量级的对齐与长度估计。 使用DALL·PAI合成的25,417个可验证数学问题训练集，并在六个数学基准（MATH500、AIME24/25、AMC23、MinervaMath、OlympiadBench）及离线转移数据集（GPQA‑Diamond、LiveCodeBench）进行评估。 与GRPO、DAPO、GRESO、HORA、VIGOR、DUET等现有基线在相同wall‑clock预算下比较，平均提升+5.0~+6.1个百分点，整体准确率提高约5–6个百分点，速度提升约2.4–3.0×，并在Token效率上比单一Token计价方法高约30%。 局限性包括：仅适用于二值奖励的RLVR环境；在极长回合（接近L_max）时可能降低初始优先级；多波段同步需要额外的同步开销；以及在更大参数规模（32B–70B）或MoE模型上验证仍待进一步研究。

---

## 697. Formalizing the Chandy-Lamport Distributed Snapshot Reordering Theorem in ACL2

**arXiv ID:** 2612.05748 | [PDF](https://arxiv.org/pdf/2612.05748v1)

**作者:** Mohammad Bin Monjil `[一作]` (Analog Devices Inc.), Sandip Ray `[通讯]` (University of Florida)

**关键词:** `Logic in Computer Science`

对 Chandy–Lamport 分布式快照算法的执行重排定理进行正式化和证明，使用 ACL2 进行可执行模型与机械化证明； 首次将经典的局部可交换与全局重排论证完整机械化，细化并显式化了隐含假设、元数据、等价关系与交换条件； ACL2（执行系统模型、递归函数、断言与递归证明）、FIFO 通道模型、元数据辅助结构、递归交换与归纳证明； 无实验数据集，完全是形式化与逻辑推理； 无实验对比，论文仅提供形式化证明与逻辑正确性验证，未涉及运行时性能评估； 受限于模型仅覆盖无故障的普通计算、接收与检查点启动，未考虑崩溃/恢复、并发多快照、非 FIFO 通道等情形；

---

## 698. Treesets: Efficient Finite Sets with Unique Representations

**arXiv ID:** 2612.05743 | [PDF](https://arxiv.org/pdf/2612.05743v1)

**作者:** Grant Jurgensen `[一作]` `[通讯]` (Kestrel Institute), Grant Jurgensen (Kestrel Institute)

**关键词:** `Logic in Computer Science`

实现了一个基于哈希优先的树形平衡二叉树（treap）实现的唯一表示有限集合ACL2库treeset，并提供了函数式验证和双向迭代器。 创新点在于将哈希优先treap与唯一表示结合，实现了预期O(log n)性能的集合操作，并在ACL2中提供了可验证的双向迭代器。 采用了哈希优先treap、Jenkins one‑at‑a‑time 哈希、树形路径压缩（zipper）以及FTY 类型生成器等技术。 使用随机无符号 fixnum 数据集进行基准测试，比较了 treeset 与原有 osets 库。 基准实验表明，treeset 在 in 和 insert 操作上相较 osets 提升约数倍，树高与平均深度与随机 BST 非常接近，验证了哈希随机优先的假设。 局限在于哈希函数可能导致性能波动、最坏情况仍为线性、对大型元素哈希成本较高，并依赖哈希随机性的假设。

---

## 699. Deciding before AI advice: Greater perceived ownership, no later advantage in health-claim verification

**arXiv ID:** 2612.05758 | [PDF](https://arxiv.org/pdf/2612.05758v1)

**作者:** Christoph Trattner `[一作]` (University of Bergen), Alain Starke `[通讯]` (University of Bergen)

**关键词:** `Human-Computer Interaction` `Transformer` `Large Language Model` `Text` `Biomedical Data`

在双会话在线实验中，研究者比较了两种健康声明验证交互序列：先给用户 AI 的答案再让其判断（answer-first）与先让用户查看证据并先做判断再呈现 AI 答案（evidence-first），并测量约一周后在无 AI 支持情况下的新声明判断准确率。 创新点在于直接对相同 AI 内容仅改变呈现顺序的两种交互进行随机对照，系统性观察用户在（1）界面强制行为、（2）体验感知（归属感与服从度）与（3）后续独立判断三层次的差异，并首次将这些层面统一呈现与评估。 技术手段主要是使用脚本化的、始终正确的 LLM 助手提供答案与解释，并在实验中记录用户的判断、信心及体验报告；统计分析采用混合效应逻辑回归与等价性检验。 数据集为40条英文健康声明（抗生素、睡眠、运动、维生素、日晒等），每条声明配有三张证据卡片，并在延迟测试中加入6条真实、8条错误、2条误导性声明。 比较方法为混合效应模型预测延迟判断是否正确，主要对比 evidence-first 与 answer-first，结果显示前者准确率（67.2%）略低于后者（70.0%），差异不显著（OR=0.79，p≈0.05），等价性检验亦未能表明两序列等价。 研究局限包括：助手始终正确且脚本化，无法反映真实 LLM 的错误与不确定性；练习量仅十条声明，缺乏长期或多轮训练；延迟测试仅一次且仅在无 AI 条件下，未检验在 AI 错误时的效果；未使用经过验证的健康素养或信念测量，可能遗漏影响表现的个体差异。

---

## 700. Beyond the Decision Boundary: Explaining Anomaly Detectors through Counterfactuals

**arXiv ID:** 2612.05739 | [PDF](https://arxiv.org/pdf/2612.05739v1)

**作者:** Long Tuan Vo `[一作]` (Ho Chi Minh City University Of Technology And Engineering), Thu Nguyen `[通讯]` (HUTECH University)

**关键词:** `Machine Learning` `Anomaly Detection` `Explainability and Interpretability` `Tabular`

提出了一种基于局部几何重构的对抗式解释框架NACRE，用来生成满足异常检测器判定且符合正常数据分布的反事实样本。 创新点在于通过构建覆盖正常数据的有界局部图表（chart）对搜索候选进行重构，从而在生成阶段直接嵌入局部特征关系；并将重构后的候选与多项目标（有效性、接近度、密度、邻域一致性）联合优化。 技术包括局部主成分分析（L‑PCA）构造图表、局部多项式修正、基于 LOF 的密度度量、k‑近邻一致性惩罚以及遗传算法搜索；整个过程对检测器完全无梯度、无内部信息依赖。 在 20 个公开表格数据集（10 个 UCI 采样类、10 个 ADBench 二分类）上进行实验，使用 LOF、Isolation Forest、RBF‑SVM 三种无监督异常检测器。 与 8 种基线（包括最近邻、Wachter、DiCE、FACE、NICE、C‑CHVAE、EACE、SCG）对比，NACRE 在 Validity（1.00）、Density、Distance、RMS、Normality 等四项指标上均居首，尤其在 held‑out 评价中取得最低重构误差和最高跨检测器一致性。 局部图表的质量高度依赖正常样本覆盖与多样性；未处理类别约束、不可变特征或因果关系，导致生成的反事实在某些应用中可能不可行；在大规模高维数据上构造与搜索的计算成本仍需进一步优化。

---

## 701. A Mechanical Proof of Stirling's Approximation in ACL2(r)

**arXiv ID:** 2612.05731 | [PDF](https://arxiv.org/pdf/2612.05731v1)

**作者:** Ruben Gamboa `[一作]` `[通讯]` (University of Wyoming), Ruben Gamboa (University of Wyoming)

**关键词:** `Logic in Computer Science`

本文在ACL2(r)环境下完成了斯特林近似公式的形式化证明，从阶乘定义、积分与梯形逼近误差到Wallis乘积，最终推导出阶乘的斯特林公式并确立常数为√(2π)。 创新点在于首次将斯特林近似完整地形式化到ACL2(r)，包括非标准分析框架下的无穷小与无限大概念、梯形误差的严格上界与下界、Wallis乘积的形式化证明，以及利用Basel级数推导误差极限。该工作同时扩展了ACL2(r)对积分、双阶乘、双重积分等工具的支持。 采用ACL2(r)证明助手，使用非标准分析、积分基本定理（FTC）与分部积分、数学归纳法、标准部分运算、双阶乘定义以及Wallis乘积递推等技术，构建了完整的形式化证明链。 无数据集；本研究完全基于符号推理和数学定理的形式化证明。 通过在ACL2(r)中验证每一步推导并与已知数学结果对比，证明了公式的正确性；没有涉及实验性能评估，主要关注形式化证明的完整性与可验证性。 限制与挑战：①依赖ACL2(r)的非标准分析框架，若想迁移至其他证明系统需重新实现核心工具；②积分与误差估计仍需手工证明，自动化程度有限；③证明规模庞大，维护成本高；④未来需扩展到更一般的函数（有界二阶导数）以及误差定律（Euler–Maclaurin）。

---

## 702. A Measure of Cross-Modal Deviation: Quantifying Adherence to Cross-Modal Patterns in the Comparison of Multimodal Datasets

**arXiv ID:** 2612.05705 | [PDF](https://arxiv.org/pdf/2612.05705v1)

**作者:** Mads Benjamin Nielsen `[一作]` (University of Southern Denmark), Anton Danholt Lautrup `[通讯]` (University of Southern Denmark)

**关键词:** `Machine Learning` `Representation Learning` `Anomaly Detection` `Vision Language Model` `Multimodality` `Image` `Video` `Text` `Time Series` `Tabular` `Electrocardiogram`

提出一种新的跨模态偏差度量（XMD），用于定量评估不同多模态数据集之间的跨模态关系一致性。 创新点在于：① 采用 Canonical Correlation Analysis (CCA) 生成统一投影空间，② 对查询集投影后直接比较跨模态相关结构，实现对多模态数据集的通用相似度评估；该方法填补了现有缺乏跨模态整体相似度度量的空白。 核心技术包括：特征提取（图像：CLIP、DINOv2；文本：CLIP文本嵌入；时间序列：ROCKET、BOSS；音视频：AV‑HuBERT + PCA），线性 CCA，偏差量化公式 Δρ，期望值校正（chance‑corrected XMD）以及与 XMA 的转换。 实验使用的主要数据集有：Circles and Waves（自制 dummy），PTB‑XL ECG（表格+时间序列），UTKFace（表格+图像），GRID 口型视频，白宫奥巴马演讲视频，PetFinder.my（表格+图像+文本）等。 与传统单模态评估（如 FID、FID‑J、BLEU、CIDEr 等）或专用跨模态评估（如 FJD）相比，XMD 在多场景（合成数据质量、跨模态漂移检测、文本-图像配对质量、音视频同步性）中均能检测到跨模态结构的改变，检测率高达 90%+，并能定位失配的具体模态/特征；但在极低样本量或高度非线性关系时表现受限。 主要局限包括：① 依赖先验特征提取器的质量和适配性；② 线性 CCA 对非线性或高维交互的建模不足；③ 只关注整体数据集的偏差，难以单独定位异常样本；④ 对小样本量或子群体偏移敏感，可能产生假阳性。

---

## 703. SiblingAttention: Efficient Prefill-Decode Attention Parallelism via Tensor-Vector Specialization

**arXiv ID:** 2612.05716 | [PDF](https://arxiv.org/pdf/2612.05716v1)

**作者:** Jianxing Xu `[一作]` (University of Science and Technology of China), Qi Guo `[通讯]` (State Key Lab of Processors Institute of Computing Technology Chinese Academy of Sciences)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了一种在单个 GPU SM 内实现预填充（prefill）和解码（decode）注意力并行的持久 CTA 关注核（SiblingAttention），通过将 warp 组专门化为预填充或解码，并在同一 SM 内分别利用 Tensor Core 与 CUDA Core 进行计算，从而显著提升混合批次推理性能。 创新点：
1) 将预填充/解码的并行化粒度下沉到 warp 组层面，实现 Tensor‑Vector 专化；
2) 设计了解码 Softmax Yielding 机制，减少两阶段在 vector 单元上的相互干扰；
3) 采用异构 on‑chip 存储分配（共享内存池 + 动态寄存器重分配）和自适应工作 Tile 调度，使得预填充与解码 warp 组可在同一 SM 内共驻并平衡负载；
4) 通过 FP16 累加器减少寄存器占用，提升 warp 组驻留率。 技术细节：
- 持久 CTA + warp‑组专化
- Tensor‑Vector 计算映射（prefill 用 WGMMA 在 Tensor Core，decode 用 vector 单元）
- 解码 Softmax Yielding（利用共享内存标志与 warp 指令让 decode 暂停）
- 异构 on‑chip 存储优化（共享内存池、寄存器重分配）
- 原子工作 Tile 获取 + 动态 warp 组角色切换
- FP16 累加器与 FP32 softmax 结合
- 用 CuTe DSL 编写，集成到 vLLM。 数据集与实验设置：
- 内核评估使用四种 LLM 关注参数配置：Llama‑3‑8B、GPT‑OSS‑20B、Llama‑2‑7B、Qwen3‑1.7B。
- 混合批测试采用预填充块 C=1024，解码请求数 N=64 或 N=128，语境长度 L 取 1K–16K。
- 端到端推理使用 vLLM 的两条真实工作负载：arXiv Summarization（Llama‑3/20）和 Mooncake Tool & Agent（Llama‑2/20）。
- 对比基线包括 FlashAttention‑3、FlashInfer 与 POD‑Attention。 比较方法与性能：
- 对比基线在 Hopper（H20）和 H100 GPU 上的混合批注意力延迟，SiblingAttention 的几何平均加速分别为 1.18×–3.03×（相对于 FlashAttention‑3）和 1.39×–2.28×（相对于 FlashInfer），以及 1.82×–2.07×（相对于 POD‑Attention）。
- Prefill‑decode 并行加速平均 1.69×（Llama‑3）和 1.49×（GPT‑OSS‑20），并行效率高达 95% 以上。
- 端到端服务吞吐提升最高 15.4%，P95 TTFT 减少至 27.7%。
- 与 POD‑Attention 相比，SiblingAttention 在 Tensor Core 利用率提升至 97.7% 而 Vector Core 利用率从 8% 提升至 44%。 局限性：
- 采用 FP16 累加器导致在极长上下文或高精度需求时出现微小数值误差（RMSE 最高 9×10⁻⁴）。
- 目前实现只针对 Hopper 架构；在 Blackwell 等新架构中需要重新评估寄存器/共享内存分配与 Tensor Core 访问方式。
- 解码阶段完全使用 vector 单元，仍未充分利用闲置 Tensor Core；可进一步改进。
- 对于低带宽 GPU（如 H100 PCIe）在大解码批次时性能衰减明显。

---

## 704. Levels of Embodied Intelligence: A Vision and Roadmap toward Self-Evolving Robots

**arXiv ID:** 2612.05701 | [PDF](https://arxiv.org/pdf/2612.05701v1)

**作者:** Shiyu Huang `[一作]` (Roban AI), Baoqiu Cui `[通讯]` (Roban AI)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Benchmark` `Review/Survey Paper`

提出了 Levels of Embodied Intelligence (LoEI) 六层框架，用以描述和评估机器人在部署后持续学习、保留与改进能力的全过程。 创新点在于：①将机器人持续学习划分为六个可量化的等级；②为每个等级设计统一的保留更新测试协议；③提供公开证据卡和数据集链接，方便社区共享与复现；④对现有公开系统进行系统性审核，指出目前研究缺口。 采用的技术包括：基于行为学习（如QT‑Opt、RT‑2）、VLA/世界模型、模拟与自我实践、持续学习与记忆机制、以及安全监控与版本控制的完整闭环。 未专门使用单一数据集，而是汇总并分析了公开的多机器人实验数据（如AutoRT、HIL‑SERL、OpenVLA等）的任务成功率、重现性与人机协作记录。 通过将每个系统与匹配的冻结对照版本在后续工作中对比 held‑out 任务的表现，评估保留更新的真实收益；结果表明目前公开系统尚未满足完整 L3 证据，表明持续改进仍处于起步阶段。 主要限制包括：缺乏长期、匹配对照的实地实验数据；保留更新与安全检查的成本高昂；难以统一评估不同任务与硬件的迁移与记忆保持；以及缺少跨身体迁移（Trans‑Embodied General Intelligence）的验证。

---

## 705. Optimizing LLM Inference on Heterogeneous Edge SoCs with Operator-Level Controls

**arXiv ID:** 2612.05714 | [PDF](https://arxiv.org/pdf/2612.05714v1)

**作者:** Hanzhang Ma `[一作]` (Paderborn University), Yutao Liu `[通讯]` (Huawei Hilbert Research Center)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出了一个两阶段的形状感知矩阵乘法放置框架，用于在异构边缘 SoC 上自动调度 CPU 与 NPU 的矩阵乘法，以提升 LLM 推理吞吐量。 创新点在于将离线几何级别性能测评与共享激活缓冲的内存预算结合，构建整数规划与背包式动态规划两种高效优化方法，实现对 NPU 核数、张量布局和 MM 实例化的细粒度控制。 采用 GGML NPU 后端、RKNN Toolkit2 API、动态规划与整数线性规划、四阶段量化转换、并行 NPU 核分区、激活布局自适配及高效内存管理技术。 在 Orange Pi 5 Pro 上使用 Gemma-3、Llama-3.2、Qwen2.5、Qwen3 等 9 个 LLM（F16 与 Q8_0 量化）进行评测，并用 WikiText-2 评估 perplexity。 与 CPU-only、FCFS、HeteroInfer 以及基于背包/ILP 的对比表明，形状感知方案平均提升预填充 32.9% / 解码 20.2%（相较 FCFS）和 CPU-only 预填充 253.8% / 解码 12.6%，在所有 18 组模型/量化下均最快，同时能耗下降约 29%（解码）/ 85%（预填充）。 局限在于仅分别针对预填充和解码进行优化，未跨阶段共享内存；仅针对 RKNN 平台实现后端，需为其他 NPU 重写；RKNN 在 K>8192 的矩阵下可能返回错误；且优化过程依赖离线配置，无法实时动态调整。

---

## 706. ML-2DGS: Real-Time 2D Gaussian Image Fitting for Individual Targets via Learned Gradient Dynamics

**arXiv ID:** 2612.05695 | [PDF](https://arxiv.org/pdf/2612.05695v1)

**作者:** Simon Tibensky `[一作]` (Slovak University of Technology in Bratislava), Radoslav Vargic `[通讯]` (Slovak University of Technology in Bratislava)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Gaussian Splatting` `Image`

提出了一种基于学习的优化器ML‑2DGS，能够在仅两到八次梯度回合内将任意目标图像拟合成可实时渲染的2D高斯原子集合。 创新点在于将梯度回合量化为一次可学习的状态更新，利用内容感知初始化、尺度传递与融合L1反馈，实现在帧级延迟内完成完整的高质量高斯拟合。 技术包括可微渲染、基于MLP的学习更新、Sobolev/SSIM损失、特征归一化的梯度编码、缓存L1梯度通路、以及可变时间步长的学习策略。 使用CLIC、DIV2K、Kodak以及Image‑GS图像集进行训练与评估。 与GaussianImage、Image‑GS、GaussianImage++、Instant‑GI、Fast‑2DGS和AIR等方法对比，ML‑2DGS在512×512、30k原子下仅用13.94 ms完成拟合并渲染，PSNR高达29.27 dB；八回合时得到34.64 dB仅73.7 ms；50回合后可达42.93 dB仅0.895 s，比Fast‑2DGS高约7.5 dB且耗时更短。 局限性在于固定原子数目、缺乏自适应密度或拓扑变更、对GPU可微渲染依赖、以及在极端分辨率或多帧序列中的实时性仍需验证。

---

## 707. Synthetic Corruptions Understate Class-Wise Conformal Failures under Real Shift

**arXiv ID:** 2612.05740 | [PDF](https://arxiv.org/pdf/2612.05740v1)

**作者:** Nagasai Vegur `[一作]`, Mohit Mahendra Bhasme `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Domain Adaptation` `Image`

评估并修复类级合成预测在真实分布漂移下的覆盖率表现 发现合成扰动低估真实漂移对类级覆盖的破坏，并提出仅需约20张标注图像与其他真实域先验结合的校准修复方法 使用类级（Mondrian）合成预测、分割损失控制、加权分位阈值、图像级风险控制、交叉拟合权重选择及一侧边界理论证明 Cityscapes、ACDC、BDD100K、Mapillary Vistas、IDD、Cityscapes‑C、OpenEarthMap 等公开数据集 与清洁校准、仅标签、仅其他域、合成增强等方法对比；20张标注图像即可将覆盖率误差降至约2.6点，几乎匹配oracle集大小，优于所有公开方法 仅在已知离散真实域上评估，标注成本高，对小目标覆盖不足，未解释模型误判原因，依赖于可识别并可标注目标域的前提

---

## 708. Inductive Definitions via Inference Rules in ACL2

**arXiv ID:** 2612.05754 | [PDF](https://arxiv.org/pdf/2612.05754v1)

**作者:** Alessandro Coglio `[一作]` (Kestrel Institute), Grant Jurgensen `[通讯]` (Kestrel Institute)

**关键词:** `Logic in Computer Science`

实现了一个在ACL2中通过推理规则自动定义归约谓词的工具definductive。 创新点在于将证明树重新表征、自动生成最小化谓词定义、推理规则、归纳方案等，使ACL2能够像高阶定理证明器一样进行归纳定义和推理。 使用了ACL2的defun-sk、FTY标签、递归推理、证明树重写、最小化证据检查以及自动生成的归纳规则等技术。 未使用传统意义上的数据集；通过在Remora语言的静态语义、形状等推理规则上进行验证和演示。 与手工推导和高阶定理证明器的功能做对比，展示了自动化程度提升；性能方面在实际案例中可接受，但未给出精确的量化指标。 局限性包括只能处理正向单向的推理规则，无法自动处理无限域上的普遍量化；生成的谓词默认不可保证guard，需手工验证或额外选项生成可执行定义。

---

## 709. Crossing Numbers in the Annulus Revisited

**arXiv ID:** 2612.05732 | [PDF](https://arxiv.org/pdf/2612.05732v1)

**作者:** Grzegorz Gutowski `[一作]` (Jagiellonian University), Alexander Wolff `[通讯]` (Universit�t W�rzburg)

**关键词:** `Computational Geometry` `Graph`

本文在圆环（两洞）上研究了三种交叉数（交叉数、对交叉数、奇交叉数），证明了交叉数与对交叉数相等，并给出了多项式时间算法；随后证明奇交叉数在加权情况下为弱-NP-难；最后将方法扩展到三洞球面，提出了对应的多项式时间算法（最高复杂度 O(m^11)）。 创新点包括：① 用简单的平均化论证证明圆环上交叉数等于对交叉数；② 将圆环交叉数问题归约为单一最小 s–t 割问题；③ 证明加权奇交叉数弱-NP-难；④ 将 Archimedean 绘图与覆盖空间结合，扩展到三洞球面并提供相应的多项式算法；⑤ 对比以往基于线性规划的解法，显著降低时间复杂度。 主要技术手段：拓扑覆盖空间与平移变换、Archimedean 螺旋绘图、平面图的拉直（straightening）与归约、最小割与流网络构造、平均化移位（move towards edge）技巧、组合计数与不等式推导、从 PARTITION 问题的归约实现奇交叉数难度证明。 本文为理论性工作，无实验数据集，全部分析基于图论和算法理论。 与 Pelsmajer 等人先前基于线性规划 O(m^3 log m) 的方法相比，本论文的 min‑cut 方案实现 O(m^2) 的时间复杂度；在三洞球面上，算法虽为多项式（O(m^11)）但相对较慢；奇交叉数的弱-NP-难结论表明该问题与 PARTITION 同等难度。 局限性包括：① 仅覆盖圆环和三洞球面，未处理四洞及更高洞数；② 奇交叉数的弱-NP-难仅针对加权情况，未证明无权版本同样困难；③ 三洞球面算法需要枚举 O(m^9) 个假设，导致高多项式复杂度，实际应用受限；④ 对于交叉数与对交叉数是否在平面图中相等仍是未解之谜。

---

## 710. Chance-Constrained Flow Optimization

**arXiv ID:** 2612.05770 | [PDF](https://arxiv.org/pdf/2612.05770v1)

**作者:** Zifan Wang `[一作]` (Kth Royal Institute Of Technology), Karl H. Johansson `[通讯]` (Kth Royal Institute Of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Generation` `Protein Structure Prediction` `Diffusion model` `Flow-based Model` `Image` `Text` `Biomedical Data`

本文提出一种在预训练扩散/流模型上实现机会约束的调优框架，能够显式控制生成样本满足约束的概率并同时最大化奖励； 核心创新在于利用约束为二值指示器的结构，推导出闭式最优对偶乘子，使得问题可分解为两阶段：先估计乘子再进行一次KL正则化微调； 技术包括闭式对偶分析、KL正则化奖励微调（如DiffusionNFT、Adjoint Matching等），以及对偶乘子的一次性估计与伪奖励改写； 实验数据集涵盖二维示例、Stable‑Diffusion 3.5文本‑图像生成（OCR与美学评分）以及TrpB蛋白序列设计（蛋白适应性与突变距离）三种； 与奖励微调、门控奖励微调、期望约束微调等基线相比，本文方法在保持高奖励的同时显著提升约束满足率，并在蛋白设计中产生更多高适应性且可行的序列； 局限性在于仅处理单一机会约束，若存在多重约束时对偶乘子会耦合，需要进一步研究扩展方案。

---

## 711. Multi-Camera for Multi-Illuminant White Balance

**arXiv ID:** 2612.05766 | [PDF](https://arxiv.org/pdf/2612.05766v1)

**作者:** Sara Lumbreras-Navarro `[一作]` (Universitat Autonoma De Barcelona), Javier Vazquez-Corral `[通讯]` (Universitat Autonoma De Barcelona)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Transformer` `Image`

提出一种利用智能手机多摄像头无对齐、无固定输入数量的多视角Transformer，完成多照明场景的像素级白平衡。 创新点在于：①使用视角差异（更宽视场）和光谱差异两种互补线索；②采用联合注意力跨视图融合，无需相机标定或像素对齐；③模型参数量固定（仅约16.4万），与摄像头数量无关。 技术实现：共享卷积编码器提取特征→将特征拆分为p×p补丁，经过多头自注意力实现视图间信息交换→残差、GDFN细化→预测头输出log‑chrominance白平衡图。 使用的数据集：LSMI（Nikon/Sony/Galaxy真实与模拟多照明对，包含单/多光源场景）；S25U（三摄像头（W/T/ST）单照明的实际手机数据）。 与方法对比：对比 Two‑cam（单一全局估计）、ReMIWB（多渲染融合）以及单摄像头多照明方法 LSMI‑U 等，实验显示在真实与模拟多相机对中平均角误差下降25–35%，并在S25U单照明任务中均优于现有单视图与多视图基线。 局限性：缺乏真实多照明、同一手机摄像头的像素级标注数据，模拟数据依赖色彩校正矩阵，可能偏向某些变换方法。

---

## 712. Mechanized Verification of q-Pulse Rectifier Voltage Equations in ACL2(r): Certified Results and a Refined Roadmap

**arXiv ID:** 2612.05753 | [PDF](https://arxiv.org/pdf/2612.05753v1)

**作者:** Pablo Oscar Cayuela `[一作]` `[通讯]` (Universidad Tecnológica Nacional), Pablo Oscar Cayuela (Universidad Tecnológica Nacional)

**关键词:** `Logic in Computer Science` `Ordinary Differential Equation` `Time Series` `Physics Related`

对q相整流器的平均和RMS电压给出了统一的闭式模型，并在ACL2(r)中完成了形式化验证。 创新点在于将所有整流拓扑（无控、半控、全控）归纳为单一采样函数Sa(x)的主方程，并通过机器证明纠正了已发表表格中的系数错误。 使用ACL2(r)结合非标准分析，对正弦函数、采样函数以及积分的精确值进行了形式化推导。 没有使用外部数据集，验证基于数值积分（2×10^5点）与形式化结果的一致性。 通过ACL2(r)的定理证明与数值积分结果对比，证明了13条定理的正确性，表现出与手工推导完全一致。 局限性在于仅考虑理想电路（理想二极管/晶闸管、无源阻抗、连续负载），未考虑实际导通压降及非理想元件影响。

---

## 713. Smtlink 3: Rewrite-driven Compilation to SMT-LIB

**arXiv ID:** 2612.05749 | [PDF](https://arxiv.org/pdf/2612.05749v1)

**作者:** Christopher K. Chen `[一作]` (University of British Columbia), Margo I. Seltzer `[通讯]` (University of British Columbia)

**关键词:** `Logic in Computer Science`

本文实现了 Smtlink 3，一个在 ACL2 之上可验证的 SMT‑Lib 翻译器，利用 ACL2 重写器完成类型推理、函数特化和简化，显著减小可信区。 创新点在于把 ACL2 重写器作为核心推理引擎，支持用户自定义翻译理论、自动推导类型，并完全去除 Python 运行时，提升可扩展性和安全性。 所用技术包括 ACL2 重写器、meta‑extract、已验证子句处理器、SMT‑Lib 目标语言、类型推理与可选的翻译理论。 论文未使用公开数据集，主要通过示例（非线性不等式与 alists/数组翻译）来验证方法的可行性。 与 Smtlink 2.0 对比，可信区缩减 84%，但在示例中执行时间从 0.06 s 上升到 0.18 s，步骤数从 1,383 增至约 32,688；随后改进后约 0.09 s、10,673 步，显示了重写与类型推理带来的额外证明负担。 限制包括不支持 fty 类型、计数器模型、量词、位向量和字符串理论，且类型推理与重写导致子目标激增，接口仍需进一步简化。

---

## 714. A Formal Theory of Algebraic Field Extensions

**arXiv ID:** 2612.05741 | [PDF](https://arxiv.org/pdf/2612.05741v1)

**作者:** David M. Russinoff `[一作]` `[通讯]`, David M. Russinoff

**关键词:** `Discrete Mathematics`

在ACL2中构造了一个可执行的有限维域扩张理论，完成了域与多项式环的重现、域同态与嵌入的定义，并为后续形式化伽罗瓦理论奠定基础。 首次在第一阶、无量词的ACL2逻辑中解决了域及其多项式环的重写问题，实现了域同态与扩张嵌入的可执行表征，这是目前形式化伽罗瓦理论的关键技术突破。 主要技术包括：ACL2的encapsulate与constrained functions；互递归函数族与defun-sk；defchoose实现不可执行的不可约判定；函数实例化（functional instantiation）用于线性代数与域操作的证明；以及对域嵌入、合成、逆运算的递归定义。 本工作基于ACL2书库“books/projects/fields/”，没有使用外部数据集；所有证明均在ACL2环境中完成，产生约1500条lemma，耗时约一个月。 由于未实现多项式因子化及不可约判定的可执行算法，部分定义（如fieldp）不可执行；其余域运算与嵌入定义已实现，可在ACL2执行并验证。 局限性包括：1）不可执行的defchoose导致不可约判定和最小多项式不可执行；2）未实现完整的多项式分解算法；3）当前框架仅适用于有限维域扩张，尚未完成完整伽罗瓦理论（尤其是基本定理）的形式化。

---

## 715. A Scoping Review of State-of-the-Art Industrial Use Cases, Hardware Platforms, and Reproducibility of Quadruped Robots

**arXiv ID:** 2612.05736 | [PDF](https://arxiv.org/pdf/2612.05736v1)

**作者:** Panna Zsoldos `[一作]` (Obuda University), Péter Galambos `[通讯]` (Obuda University)

**关键词:** `Robotics` `Robotic Intelligence` `Large Language Model` `Text` `Review/Survey Paper`

对近五年工业环境下四足机器人应用、硬件平台及可重复性进行系统范围综述，采用PRISMA-ScR框架筛选了88篇论文。 首次系统绘制不同工业领域中四足机器人的真实部署现状，并揭示其高物理验证率与低软件开放度之间的显著矛盾。 使用大语言模型辅助的筛选与数据抽取技术，结合人工核查，以保证方法的敏感性与可靠性。 主要数据来源为Scopus与IEEE Xplore数据库检索的学术文献，覆盖2019-2026年共1591条记录。 通过对比各领域的部署案例、硬件平台比例及验证与开源情况，发现92%论文实现真实部署但仅3.4%公开代码，展示了工业四足机器人在技术成熟度与透明度上的不平衡。 局限性包括：仅检索学术数据库忽略灰色文献、对人机协作的主观判断可能导致偏差、LLM可能产生幻觉且未进行双人复核、平台集中度高导致对其他系统的推广受限，以及缺乏对失败案例的系统报告。

---

## 716. Formalizing the Connectivity Theorem for the Matrix Multiplication Flip Graph in ACL2

**arXiv ID:** 2612.05729 | [PDF](https://arxiv.org/pdf/2612.05729v1)

**作者:** Quan Luu `[一作]` (Northeastern University), Panagiotis Manolios `[通讯]` (Northeastern University)

**关键词:** `Logic in Computer Science` `Large Language Model`

对矩阵乘法翻转图（flip graph）在有限域 𝔽₂ 上的连通性进行完整的 ACL2 形式化，并提供 29 本书、791 条定理的机器可检验证明。 ① 证明了仅使用 flip 与 plus 边即可在 𝔽₂ 上实现强连通性；② 通过机器学习模型（Claude）自动生成定义、定理与证明，展示了 LLM 在 ACL2 证明工程中的可行性与优势；③ 对比了人类指导与完全无指导下的证明效率，揭示了在 ACL2 中规范化定义与分层启用的必要性。 使用 ACL2 证明助手，辅以大语言模型 Claude 的自动化代码生成与推理；利用 ACL2s 进行随机测试以验证两个不同实现的一致性；通过对路径、算法与矩阵张量的形式化定义，验证算法与翻转图顶点之间的等价性。 没有使用公开数据集；通过对 n=2、3 的随机正确方案进行随机 Walk 产生测试实例，并对 300 次试验进行验证，证明两套实现的一致性。 通过对比 guided（本论文）与 unassisted（仅 LLM 自动化）的证明时间与文件规模，发现 guided 需要 19 本书 6,363 行代码、137 条定理、51 秒编译；unassisted 需要 9 本书 3,005 行代码、108 条定理、1,240 秒编译。两者在证明正确性上保持一致，差距主要在于手动规范化与定义启用策略。 仅针对 𝔽₂ 证明强连通性，尚未扩展到其他域（如 ℚ）；对 LLM 的依赖要求人类保持一致的证明风格与约定；自动化过程中仍需人工审查验证模型生成的代码与证明的可读性与正确性。

---

## 717. A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement

**arXiv ID:** 2612.05702 | [PDF](https://arxiv.org/pdf/2612.05702v1)

**作者:** Junjie Wang `[一作]` (University of Chinese Academy of Sciences), Qing Wang `[通讯]` (University of Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Agentic AI` `Reinforcement Learning from Human Feedback` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Review/Survey Paper` `Benchmark`

本论文系统综述了2025-2026年间关于大型语言模型（LLM）代理的轨迹分析研究，涵盖失败分类、归因、系统改进、监测工具及数据集等五大维度。 创新点在于构建了四种失败分类视角、四种归因方法范式以及三类系统优化策略，并将现有工作系统化、量化，揭示了步骤级归因准确率低、基准多样性不足等关键瓶颈。 主要技术包括谱分析、LLM推理、专用追踪模型微调以及基于运行时干预的主动归因；并结合图结构、因果推理、主动验证等方法提升归因精度。 使用的主要数据集包括Who&When、TRAIL、AgentErrorBench、TraceElephant、MP‑Bench等真实与合成错误注入基准，以及相关任务环境（GAIA、SWE‑Bench、CodeAct 等）。 在Who&When基准上，归因方法的步骤级准确率从约25%提升至≈70%，但仍低于完整可观测轨迹下的性能；系统改进方法在不同任务上提升幅度从数个百分点到几十个百分点不等，但跨基准比较受限。 局限性包括：①归因准确率仍不足，尤其是步骤级定位；②基准缺乏多样性与可复现性；③大多数改进方法未充分利用归因输出，仅依赖原始轨迹；④方法间对比受评估环境、可观测程度差异影响，缺乏统一评测框架。

---

## 718. An Alternative Proof in ACL2(r) of Euler's Solution to the Basel Problem

**arXiv ID:** 2612.05734 | [PDF](https://arxiv.org/pdf/2612.05734v1)

**作者:** Ruben Gamboa `[一作]` `[通讯]` (University of Wyoming), Ruben Gamboa (University of Wyoming)

**关键词:** `Logic in Computer Science`

在 ACL2(r) 证明助手中正式化欧拉巴塞尔问题（求 
∑_{i=1}^∞ 1/i² = π²/6），采用“灯塔证明”思路，将几何直观转化为代数与非标准分析的形式化证明，并利用复根、正弦级数与标准部等概念完成完整的推导。 创新点在于：①首次将巴塞尔问题的现代几何证明完全映射到 ACL2(r) 的逻辑框架；②借助非标准分析中的无限小、无限大与标准部，实现对无穷级数收敛与极限的形式化处理；③将复数根与正弦级数的关系化简为可在 ACL2 中验证的代数等式，突破了传统证明在形式化环境中难以直接表达无穷乘积的障碍。 主要技术包括：ACL2(r) 证明助手、非标准分析（无限小/无限大、标准部运算）、复数与指数函数的形式化（expt、acl2-exp）、正弦级数的泰勒展开与上下界推导、递归与归纳证明、标准部与无限逼近的数学推理。 该工作纯粹是理论证明，不涉及任何实验数据集，全部使用符号表达式和 ACL2(r) 中的内置数值类型。 与传统手工证明相比，本工作并未提出新的算法或性能指标，而是提供了可机械检验的形式化证明路径。证明过程中主要耗费在手工构造辅助引理与非标准分析的定理上，证明时间与人类手工推导相当，但可自动化验证其正确性。 局限性包括：①证明范围局限于上限为 2ⁿ 的部分求和，需要通过标准部统一到任意上限；②依赖 ACL2(r) 的非标准分析扩展，若缺少此功能需重新设计证明框架；③证明过程较为繁琐，若想进一步推广到欧拉乘积公式等更深层的结果仍需额外工作。

---

## 719. Safety-Critical Parameters in LLMs and MLLMs: Identification, Characterization, and Intervention

**arXiv ID:** 2612.05693 | [PDF](https://arxiv.org/pdf/2612.05693v1)

**作者:** Zefeng Wu `[一作]` (Zhejiang University), Kui Ren `[通讯]` (Zhejiang University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Text` `Image` `Video` `Audio`

研究提出 Multimodal Safety Index (MSI) 与其 Neighborhood‑Consensus 版本 NC‑MSI，用于识别 LLM 与 MLLM 中对安全性影响最大的参数，并基于此开发 Safety Enhancement Tuning (SET) 与 Safety‑Preserving Adaptation (SPA)，同时提出 SafeAdamW 优化器以在下游微调时保持安全性。 创新点在于①直接以期望安全值定义参数重要性，②通过 Gaussian 平滑与邻域梯度平均消除单点梯度噪声，③结合 Policy‑Gradient 与 Judge‑Guided Differentiable 估计安全梯度，④在参数空间进行目标安全改进与安全保留的双向干预，并证明 SafeAdamW 在满足安全梯度约束的前提下逼近 AdamW 的最优更新。 主要技术包括期望安全值建模、第一阶泰勒展开、Gaussian 近似、邻域梯度聚合、Gumbel‑Softmax 连续化、交叉词表映射、SafeAdamW 约束优化，以及基于安全判别器的安全分数计算。 使用的安全数据集包括 AdvBench、VLGuard、MCV‑SafetyBench、WildGuardMix、HarmBench、WildJailbreak、MM‑SafetyBench、SIUO、Video‑SafetyBench、JALMBench 等；同时在多模态模型上采样文本、图像、视频和音频的恶意输入。 与 SN、GMT、Wanda、SafeSeek、ESI 等传统参数重要性或安全干预方法相比，NC‑MSI 在 LLM 与 MLLM 上的 ASR 增长率最高（可达 70%+），SET 能在 100 步仅更新 1% 参数的情况下将攻击成功率降低 70% 以上，同时保持模型泛化能力；SPA 在 1000 步微调后将安全性衰减控制在 0.5% 以下。 局限性包括：①安全梯度估计依赖于外部判别器，判别器误差会影响结果；②仅针对参数层面进行干预，无法覆盖更细粒度的激活或结构级安全缺陷；③计算 NC‑MSI 需要多次前向/后向传播，虽然相对高效，但在极大模型上仍有显著开销；④对非文本模态的安全判别与梯度估计仍不够成熟。

---

## 720. Enhancing global subseasonal forecasts with the multi-clock generative model Rescene-S2S

**arXiv ID:** 2612.05767 | [PDF](https://arxiv.org/pdf/2612.05767v1)

**作者:** Minjong Cheon `[一作]` `[通讯]` (Korea National Open University), Minjong Cheon (Korea National Open University)

**关键词:** `Machine Learning` `Generation` `Transformer` `Auto Encoder` `Time Series` `Sequential` `Benchmark`

本研究提出了一种多时钟生成模型，用于预测全球大气在周三至周六的平均异常，显著优于ECMWF IFS和FuXi‑S2S的性能。 创新点在于通过引入慢时钟（使用GeoVAE+MaskGen在潜在空间中跳跃周平均）与两种快时钟（GridClock每日步进和12小时StepNet）并采用CRPS训练，解决了“周二瓶颈”和“压缩瓶颈”，实现了更高的模式相关性和更低的RMSE。 技术手段包括地理变分自编码器（GeoVAE）、Masked生成变压器（MaskGen）、视觉变压器GridClock、两阶段StepsNet、CRPS损失、以及多时钟融合加权。 使用的数据集为ERA5再分析（1979‑2018年用于训练，2019‑2020年验证，2022年测试）以及WeatherBench2的ECMWF IFS扩展范围集（50成员）和FuXi‑S2S 51成员集进行对照。 在91个2022年发布时间点上，模型在所有48个变量‑周组合的ACC和RMSE上均显著优于ECMWF IFS平均，周三T2m ACC从0.548提升至0.687，Z500从0.382提升至0.496；概率评估显示Brier技能和ROC面积均高于两组基准。 局限性包括对40年ERA5数据的高依赖、相对较高的计算成本、仅覆盖温度、风和湿度等变量（未包括降水），以及在某些变量的周三性能仍略低于IFS平均，需进一步扩展和优化。

---

## 721. DexTacHIL-RL: Task-Constrained Human Intervention for Visuo-Tactile Dexterous Reinforcement Learning

**arXiv ID:** 2612.05756 | [PDF](https://arxiv.org/pdf/2612.05756v1)

**作者:** Ruiqiang Wang `[一作]` (Tohoku University), Koichi Hashimoto `[通讯]` (Tohoku University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Multimodality`

提出了 DexTacHIL-RL，一种基于任务限定的手状态进度控制的视觉‑触觉人机交互强化学习框架，用于实现可重复、低维度的人机干预。 创新点在于将高维 16‑DoF 手部动作投影到任务特定的语义手状态路径上，通过一维进度坐标实现任务相关、低噪声的人机干预，并将触觉反馈融入学习，显著提升成功率与训练效率。 使用 LEAP 机器人手、9DTact 指尖触觉传感器、RealSense 摄像头；采用 HIL‑SERL 强化学习算法、键盘干预接口，将键盘指令映射到手进度；融合视觉、触觉与机械臂状态的多模态观测。 数据集由手势教学收集的关键手状态和每个任务 20 条演示轨迹组成；对比基线 HG‑DAgger 与 Diffusion Policy 时，使用相同的观测空间和 50 条离线演示。 与 HG‑DAgger（23%）和 Diffusion Policy（45%）相比，DexTacHIL‑RL 在四项任务中的平均成功率提升至 90%，训练时间平均缩短 26%；用户研究中，成功率从 60% 提升至 91%。 局限性包括：手状态路径需为每个任务单独定义，仅支持顺序前后干预，无法处理离线分支；触觉主要用于抓取验证，难以覆盖更复杂的长周期任务；部分长周期任务仍依赖子策略。

---

## 722. Verifying RustCrypto's Fixsliced AES-128 in ACL2: An Aeneas Backend and an Executable MIR Semantics

**arXiv ID:** 2612.05755 | [PDF](https://arxiv.org/pdf/2612.05755v1)

**作者:** Eric McCarthy `[一作]` `[通讯]` (Kestrel Institute), Eric McCarthy (Kestrel Institute)

**关键词:** `Logic in Computer Science`

构建了 ACL2 后端来将 RustCrypto 的 fixsliced AES‑128 提取为 ACL2 代码，并证明其与 ACL2 AES‑128 规范完全等价；同时实现了可执行 MIR 语义和解释器，以独立验证已编译程序的正确性。 ① 将 Aeneas 的借用解析与符号执行扩展到 ACL2；② 采用 monomorphization carve‑out 与迭代器 defunctionalization 处理泛型与 mutable borrow；③ 将 GL 位级计算与结构化重写分工，利用 probe‑then‑prove 发现并证明 invariants；④ 为 MIR 提供 ACL2 语义，实现独立的测试与验证。 Aeneas 低级 IR（LLBC/ULLBC）→ ACL2 生成书；GL 位级断言（bit‑blasting）；结构化重写；monomorphization carve‑out；迭代器 defunctionalization；ACL2 fixtypes、MIR 解释器与加载器；差分测试与 Miri 对比。 RustCrypto block‑ciphers v0.9.1 的 fixsliced AES‑128 源码；FIPS‑197 AES‑128 测试向量；约 66 条随机键/块对（64 个随机 + 2 边界）。 证明编译耗时约 12 分钟（两核并行），MIR 解释器执行一次加密 83,602 机器步约 0.25 秒；GL 位级计算完成在不到一分钟。未给出更细粒度的性能对比，但通过差分测试确认实现与规范一致。 仅覆盖安全 Rust，未处理 unsafe 代码；解释器只实现 MIR 子集；缺乏 guard 检查与完整的安全性保障；依赖 Aeneas 与 ACL2 后端的翻译正确性；机械审计需手动维护 vendored 副本；未对 MIR 语义与 Miri 进行正式验证。

---

## 723. Mechanized Verification of Complex-to-Vector Derivations in a Three-Phase AC Machine Model

**arXiv ID:** 2612.05752 | [PDF](https://arxiv.org/pdf/2612.05752v1)

**作者:** Pablo Oscar Cayuela `[一作]` `[通讯]` (Universidad Tecnológica Nacional), Pablo Oscar Cayuela (Universidad Tecnológica Nacional)

**关键词:** `Logic in Computer Science` `Ordinary Differential Equation` `Physics Related`

对三相交流电机的向量化模型进行完整的符号化代数推导，并使用ACL2与ACL2(r)对其进行机械化证明，涵盖扭矩方程符号修正、三相折叠定理以及相关的向量、复数与三角恒等式转换。 提出了将手工推导的电机模型转化为可验证ACL2书籍的策略，并在纯ACL2下完成大部分代数证明，同时在ACL2(r)中构造更一般的三相折叠定理，展示了混合使用两种定理证明系统的有效性。 采用ACL2/ACL2(r)定理证明框架、复数与平面向量的对偶表示、显式引入三角恒等式为公理、自动求导与非标准分析等技术，实现对代数、三角与微积分部分的机械化验证。 无数据集，所有推导均为符号代数；本文仅验证数学推导的正确性而不涉及实验数据。 通过将手工推导与ACL2证明结果对应，验证每一步代数等式的正确性；虽然未给出数值性能指标，但批量认证证明脚本的可重复性与可靠性。 未完成气隙积分的完整符号微积分证明；部分定理在纯ACL2下为真理空洞（需满足√3存在性），且仅在ACL2(r)下可满足这些假设。

---

## 724. Erlang in ACL2: A Continuation-Passing Style Evaluator

**arXiv ID:** 2612.05751 | [PDF](https://arxiv.org/pdf/2612.05751v1)

**作者:** Kuter Bora `[一作]` (Max Planck Institute for Security and Privacy), Mark R. Greenstreet `[通讯]` (University of British Columbia)

**关键词:** `Programming Languages`

实现了基于ACL2的Erlang评估器，使用CPS风格对AST进行评估，并提供抽象调度器与可执行调度器来模拟并发与消息传递。 创新点在于将Erlang AST直接翻译到ACL2，利用CPS统一建模并发、通信、异常与顺序计算，并通过ACL2证明Erlang程序的性质。 使用ACL2语言、continuation‑passing style（CPS）、抽象调度器、fuel机制、defattach、meta‑functions 等技术实现评估器和调度器。 采用论文中的示例程序（如 sum_of_nats、add_pairs、并行 reduce）以及从 Erlang 编译器获取的 AST 作为实验数据；未使用外部数据集。 论文未给出性能对比，仅演示可执行调度器能跑示例并在 ACL2 中证明性质；未进行实验评估或性能量化。 局限性包括：调度器仅提供极弱的公平性；支持的 Erlang 功能有限（如 spawn 尚未完全实现）；需要手动设置足够的 fuel 以保证评估终止；对异常处理与递归过程终止的证明困难；并发非确定性需人工引导重写规则。

---

## 725. A Formalization of Elementary Linear Algebra: Part III

**arXiv ID:** 2612.05738 | [PDF](https://arxiv.org/pdf/2612.05738v1)

**作者:** David M. Russinoff `[一作]` `[通讯]`, David M. Russinoff

**关键词:** `Discrete Mathematics`

构建了 ACL2 中有限维向量空间和线性变换的形式化理论，并给出了线性独立、基底扩展、线性变换的逆、子空间（核与像）的可构造定义。 创新点在于：①使用受约束函数封装向量空间、基底、线性变换等抽象结构，使得理论可直接实例化为可执行代码；②在 ACL2 体系内完成了完整的线性代数算法化，并证明其性质；③通过功能实例化实现了对任意具体向量空间的自动迁移，避免了传统系统中繁琐的细化与证明工作。 主要技术手段是：受约束函数（constrained functions）封装代数结构；ACL2 的封装与约束机制；行列式、行简化等线性代数基础算法；Skolem 化与 defun-sk 以便于函数实例化；以及函数实例化（functional instantiation）将理论与具体实现无缝对接。 本工作没有使用外部数据集；其核心是对抽象代数结构的形式化与算法化，验证在 ACL2 证明环境中进行。 与传统 Coq 等证明系统相比，ACL2 通过受约束函数直接得到可执行的 Common Lisp 代码，无需额外的细化步骤；在性能方面，生成的代码可与手写实现竞争，但论文中未给出具体基准实验，只说明理论上具备可执行性与效率。 限制包括：①仅覆盖有限维向量空间，无法处理无穷维情况；②对多项式环、其他代数结构的支持尚未完成，需要后续与域理论、Galois 理论的结合；③受限于 ACL2 受约束函数的实现细节，某些复杂算法的直接推理可能不如 Coq 等系统灵活。

---

## 726. SensiDiff: Distilling Structured Text Comparison into Encoder Models

**arXiv ID:** 2612.05725 | [PDF](https://arxiv.org/pdf/2612.05725v1)

**作者:** Jannis Vamvas `[一作]` (University of Zurich), Rico Sennrich `[通讯]` (University of Zurich)

**关键词:** `Computation and Language` `Classification` `Knowledge Distillation` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

评估大语言模型在跨语言文本比较任务中的性能，并将其生成的差异标签蒸馏到轻量级编码器，构建SensiDiff模型实现实时推理。 首次将LLM生成的二进制差异标注用于大规模蒸馏，并采用两阶段训练（蒸馏+领域微调）提升跨语言泛化，同时显著提升推理速度。 利用LLM提示法产生差异标签，采用多语言mmBERT/XLM‑R编码器进行蒸馏并加上token回归头，使用单侧/双侧预测策略实现高效推理。 使用WikiMatrix 85种语言的并行句对（约1k对/语言）进行蒸馏，评估集包括DSD/X‑DSD（机器翻译扩展）与SwissGov‑RSD（多语网页）。 与LLM基准、无监督CTF以及直接微调编码器对比，蒸馏后编码器能达到LLM 86–96%的准确率，推理速度提升约55倍；跨域表现仍有限。 实验仅涵盖英/非英对、短句/网页评测，并通过机器翻译扩展；对非英语言、长文本以及人类翻译对的泛化仍存在不确定性。

---

## 727. Adaptive Feature Selection in CNNs through a Novel Feedback Mechanism

**arXiv ID:** 2612.05712 | [PDF](https://arxiv.org/pdf/2612.05712v1)

**作者:** Chandan J `[一作]` (Indian Institute of Science), PS Sastry `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Convolutional Neural Network` `Image`

本文提出一种基于反馈的图像特定特征选择机制（ISFS），在CNN中通过二进制门控动态选择适合每幅图像的滤波器子集； 创新点在于利用一次前向推断后产生的高层特征与预测结果生成二进制反馈向量，实现对每张图像的可训练且极小开销的特征子集选择； 核心技术包括两阶段训练、共享基础的单隐藏层MLP反馈生成器、straight‑through估计器以及二次前向推断； 在多种数据集上评估：10类ImageNet子集（D1–D5）、Caltech‑101/256、Flowers‑102、Tiny ImageNet、ImageNet‑32与完整ImageNet‑1K； 与多种基线（包括反馈、注意力、输入依赖特征选择等）对比，ISFS在所有数据集上实现了最高或次高分类准确率，并显著降低ECE，性能提升在3–6个百分点，推理延迟仅增加约0.26 ms； 局限在于需要额外的二次前向推断导致推理时间略增，且对批量归一化统计的选择敏感，未来可探索单步融合或更高效的门控实现。

---

## 728. A General Procedure for Pattern Avoidance in Constrained $q$-ary Words

**arXiv ID:** 2612.05773 | [PDF](https://arxiv.org/pdf/2612.05773v1)

**作者:** Antonio Bernini `[一作]` (University of Florence), Elisa Pergola `[通讯]` (University of Florence)

**关键词:** `Discrete Mathematics`

研究了在q-ary 字母表上，满足符号1出现次数不少于其它符号总数的单词，并在其中避免一组非重叠禁止模式的构造与枚举问题。 提出了一个与禁止模式形状无关、统一的生成树/跳跃继承规则框架，并通过标记与取消机制实现对所需单词的计数。 主要采用生成树、跳跃与标记继承规则、生成函数与 Kernel 方法，以及将单词映射为彩色格点路径的技术。 论文未使用实验数据集，研究基于符号集合 Σ={0,1,…,q‑1} 的理论模型。 文中没有进行实验对比或性能评估，仅给出了生成函数和部分系数序列，没有与现有方法进行直接比较。 方法仅适用于非重叠禁止模式，对重叠模式无效；当 q 或模式数量增大时递推/生成函数求解复杂度高；缺乏通用闭式计数公式。

---

## 729. When Does Separable Structure Pay? Restriction Cost and a Predicted Crossing Size in Noise-Weighted Reconstruction

**arXiv ID:** 2612.05764 | [PDF](https://arxiv.org/pdf/2612.05764v1)

**作者:** Dowling Wong `[一作]` (Karlsruhe Institute of Technology), Markus Klute `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Machine Learning` `Time Series` `Biomedical Data` `Physics Related`

本文研究在多通道低温探测器中，利用噪声白化后的记录投影到学习得到的子空间进行脉冲重建，并探讨将该子空间限制为通道×时间（可分解）乘积形式时，在不同训练样本规模下是否能获得更优的估计精度； 创新点在于提出一种基于清晰信号二阶矩的预先可计算的“证书”（B_cert）和对应的交叉大小 N*，能够在训练前预测何时分解子空间会优于全自由子空间；并通过一阶展开给出N*的公式与估计常数，首次在多通道脉冲重建中实现了此类设计时预测； 核心技术包括噪声权重的最小二乘/加权PCA（EMPCA、NFPA）、可分解子空间学习、Kronecker 结构噪声缩减、白化变换、风险分解（近似成本 + 估计项）以及一阶交叉大小推导； 使用的数据集包括：① 合成脉冲模板生成器（pulse‑template generator）与固定光谱生成器；② MEG 空房间噪声（HCP 数据集）中注入的合成信号；③ CRESST-II/III 真实噪声注入实验； 比较方法：在相同训练样本下，分别使用全自由子空间（EMPCA/全秩 PCA）与可分解子空间（NFPA），在真实噪声协方差或其估计量下计算加权残差或清晰信号风险；结果显示：在合成数据中，N* 预测的交叉大小与实测相符；在 MEG 噪声中，对可分解信号可获得收益，但交叉测试未收敛；CRESST 实验显示加权残差在 4/14 通道下降；整体表现表明在训练规模小于 N* 时分解子空间优越； 局限性包括：理论假设噪声协方差 Σ 与清晰信号矩阵 K 已知；在实际中需估计 Σ，估计误差会影响 N*；证书提供的是下界，实际 N* 可能偏差；未对能量/幅度分辨率做量化；仅在合成信号下验证；真实信号的可分解性未完全确认；并且跨数据集的泛化性尚待进一步检验。

---

## 730. A2O: Asset-to-Occupancy for Vision-Only Semantic 3D Occupancy Auto-Labeling

**arXiv ID:** 2612.05727 | [PDF](https://arxiv.org/pdf/2612.05727v1)

**作者:** Konyul Park `[一作]` (Seoul National University), Jun Won Choi `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Segmentation` `Generation` `Object Tracking` `Convolutional Neural Network` `Gaussian Splatting` `Image` `Mesh`

提出 A2O，一个利用预训练的图像到3D模型生成完整对象资产，并通过粗细对齐实现摄像头仅的自动 3D 语义占用注释框架。 核心创新在于：①将完整对象资产与场景按 Surface‑Anchored Asset Alignment (SA³) 粗对齐；②通过 Asset‑Level Gaussian Optimization (ALGO) 对资产姿态与尺度进行细化，保持完整几何；③利用 Structure‑aware Occupancy Splatting (SOS) 把优化后的高斯转换为语义占用，并优先保留动态对象、抑制地面厚度，从而显著提升注释质量与下游占用预测。 技术手段包括：图像到 3D 生成模型、相机深度与语义预测、相机参数、Gaussian Splatting、ICP/SA³ 对齐、Hungarian 匹配 + Umeyama 旋转优化、Kalman 滤波追踪、差分渲染监督、Chamfer 距离、RayIoU 等评估指标。 在 Occ3D‑nuScenes（基于 nuScenes 的 3D 语义占用基准）上，仅使用多摄像头图像进行实验。 与自监督方法、AutoOcc、ShelfOcc 等摄像头仅注释方法对比，A2O 在 Occ3D‑nuScenes 上 mIoU 提升 5.64%（从 20.48% 提升至 26.56%），RayIoU 达 24.12%，并且在下游 STCOcc 模型上相较于 AutoOcc-V、GaussianFlowOcc 等提升 3.74% mIoU。 局限性在于：依赖预训练图像到 3D 模型的质量，对极端遮挡或未见类别的精度可能受限；对多帧尺度一致性假设有一定要求；在极端光照或极端视角下效果可能下降。

---

## 731. Remove, Compensate, Fold or Factorize? Benchmarking FFN Neuron Pruning in LLMs

**arXiv ID:** 2612.05711 | [PDF](https://arxiv.org/pdf/2612.05711v1)

**作者:** Jose I. Mestre `[一作]` (Universitat Politècnica de València), Enrique S. Quintana-Ortí `[通讯]` (Universitat Politècnica de València)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

在LLM中对前馈网络（FFN）神经元进行结构化裁剪，提供了统一协议下的系统评测。 创新在于对裁剪方法按神经元操作分类，统一实现、共享最小二乘重拟合作为基准，系统比较28种方法在多模型、多预算上的质量、内存、延迟和压缩成本。 使用了最小二乘重拟合、LoRA恢复、CUDA graphs加速、GLU与非GLU模型的FFN结构等技术。 数据集包括C4用于校准，WikiText-2和PTB用于困惑度评估，7项零样本准确率与5-shot MMLU用于知识测评。 在相同FFN宽度下，随机+LS仍落后最佳裁剪方法；Osscar与FLAP在零样本上接近最优；Depth pruning在解码延迟上最快；内存与延迟下降取决于宽度对齐与CUDA graphs。 局限性在于仅针对FFN裁剪，未涵盖其他结构，部分方法在Grouped Query注意力上不支持；评价主要聚焦零样本与MMLU，未考虑长文本推理；结果依赖于作者给定的配置与恢复策略。

---

## 732. GeXCo: Geometry-Aware World Model Conditioning for Biplanar X-ray-to-CT Reconstruction

**arXiv ID:** 2612.05724 | [PDF](https://arxiv.org/pdf/2612.05724v1)

**作者:** Daniele Molino `[一作]` (University Campus Bio-Medico of Rome), Paolo Soda `[通讯]` (University Campus Bio-Medico of Rome)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Rectified Flow` `Auto Encoder` `World Model` `Image` `Biomedical Data` `Computed Tomography`

本文提出 GeXCo，利用自监督世界模型和几何感知融合的潜在扩散框架，实现从双平面 X 光到 3D CT 的重建。 创新点在于将世界模型作为条件编码器，学习视角变换与患者身份的表示，同时设计了投射向量拉升的几何融合模块。 采用联合嵌入预测世界模型、Rectified‑Flow 潜在扩散、ViT 编码器以及 VAE 自动编码器进行三维重建。 使用 CT‑RATE 为训练与评估数据集，并在 LIDC‑IDRI 与 RadChestCT 进行外部分布评估。 与八种现有方法（GAN、隐式、扩散）对比，GeXCo 在 FRD、Dice、AP 等多维度指标上普遍领先，尤其在低分辨率 128³ 下实现 0.5 dB PSNR 以内的表现。 局限包括对采集几何的依赖、对中间角度的插值有限、难以恢复小病灶，以及缺乏临床可读性验证。

---

## 733. Z-Twin: From Anatomy Atlas to Physics Simulation of the Human Body - Contracting Soft-Tissue Muscles Produce Functional Movement

**arXiv ID:** 2612.05768 | [PDF](https://arxiv.org/pdf/2612.05768v1)

**作者:** Tim Unger `[一作]` (Lake Lucerne Institute), R. James Cotton `[通讯]` (Northwestern University)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning` `Mesh` `Biomedical Data` `Time Series` `Physics Related`

建立了从Z-Anatomy解剖图谱到体积有限元肌肉骨骼模型的完整管线，实现了肌肉力通过软组织传递的GPU加速体积FEM模型，并通过强化学习控制实现步行。 ① anatomy-first pipeline将静态解剖图谱转化为可动态模拟的体积模型；② 在体积模型中将肌肉作为纤维应力，力仅通过软组织传递；③ 通过在简化模型上训练的RL策略无须重新训练直接控制体积模型；④ 公开实现与数据可复现。 GPU加速Newton物理引擎（VBD求解）、Raviart‑Thomas流场求纤维方向、Hill型肌肉模型、强化学习（PPO）在MuJoCo/Newton平台、CUDA、有限元网格、Tetrahedral meshing、Coulomb接触、OpenSim/BodyParts3D/ Z-Anatomy atlas。 Z-Anatomy公开解剖图谱；参考步态数据为Van Criekinge等成人平均步态；EMG参考为Moreira等；训练时使用MuJoCo/ Newton 4096并行环境；使用人体解剖标记。 与简化线肌模型和kinematic模拟对比，评估步态周期、步速、关节角RMSE、肌肉力传递差距。kinematic walk 4.6min/秒GPU；muscle‑driven 15.9min/秒GPU；步态精度：RMSE 8.5‑9.0°；步速0.71m/s；转移误差主要在小肌群与关节角度。性能可接受但仍较慢。 模型不完整（缺少脂肪、上肢、软组织），体积模型求解慢需简化模型训练，材料参数过硬导致力传递过大，纤维方向近似，需个体化校准，未验证真实骨运动与肌肉形变，需更高效求解器与数据校准。

---

## 734. What Transfers to Action: Linking VLM Capabilities to VLA Performance

**arXiv ID:** 2612.05699 | [PDF](https://arxiv.org/pdf/2612.05699v1)

**作者:** Pengyu Yan `[一作]` (Zhejiang University), Yu Zhang `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Image` `Video` `Text` `Multimodality` `Time Series` `Sequential`

本研究构建了VLM‑VLA框架，对视觉‑语言模型在机器人操作中的多视角、多时序能力进行问答基准评估，并将其与VLA（vision‑language‑action）闭环性能进行系统关联与机制探测。 创新点在于首次量化VLM在操控相关任务上的专属能力，并证明这些能力与VLA成功率正相关；通过激活补丁与通道映射揭示预训练特征在适配后仍直接影响动作预测。 采用VQA基准评估、Pearson/Spearman相关分析、单投影激活补丁（activation patching）以及线性通道映射（ridge regression），并基于StarVLA的PI‑v3框架训练VLA策略。 使用AgioBotWorld、DROID、RoboTwin 2.0、ViFailback等真实与仿真机器人数据，构建11376条多视角/时序问答样本；评估基准为RoboTwin 50任务的闭环成功率。 对12个VLM进行VQA准确率比较，并选取5个背骨在相同训练设置下训练VLA；结果显示VLM在匹配输入下的VQA准确度与VLA闭环成功率呈正相关，尤其多视角VQA对性能影响更大；干预实验进一步证明深层投影可将动作预测沿反事实方向拉动。 局限在于仅评估了有限的VLM与VLA背骨，干预样本较少；VLA仅部分利用VLM的时序能力，相关性虽显著但尚未完全证明因果机制；基准侧重问答而非完整执行策略，可能忽略更复杂的感知推理需求。

---

## 735. When the Output Goes Silent: Diagnosing Temporal Readout Mismatch in Streaming Sortformer

**arXiv ID:** 2612.05889 | [PDF](https://arxiv.org/pdf/2612.05889v1)

**作者:** Wenxuan He `[一作]`, Shan Liang `[通讯]`

**关键词:** `Sound` `Recognition` `Transformer` `Recurrent Neural Network` `Audio` `Time Series` `Sequential`

研究流式端到端语音分离中的全槽抑制现象，提出隐藏证据顶槽恢复（HTR）方法，在不重新训练 Sortformer 的前提下通过读取隐藏序列恢复被误判为无声的说话段。 创新点在于识别出“时序读取不匹配”导致的误判，并提出仅使用轻量级因果阅读器和原始说话者排名即可恢复说话的方案，避免了对全模型的重新训练。 采用诊断阅读器（线性、即时、因果 GRU）评估隐藏表示的可区分性；使用因果 GRU 阅读器检测说话存在；在 Sortformer 预头隐藏状态上训练二分类器；通过 DER、Miss、FA、Conf 等指标进行评估。 数据集包括 AISHELL‑4、AliMeeting、AMI SDM（开发集）以及评估集 AISHELL‑4、AliMeeting、AMI SDM、DiPCo、CHiME‑6、RAMC。 与基线、全局阈值重调（Global‑Threshold）以及仅对最终 speaker logits 进行时序建模的 Temporal‑Logits 进行对比；HTR 在 0.32 s、1.04 s、10 s 三个操作点上 DER 分别降低约 4.1–4.6 个百分点，Miss 降低约 7%，在多语料上均取得 2–3 个百分点的提升。 局限性包括：仅适用于隐藏表示已保留足够语音信息的情况，对内部表示本身严重信息损失的场景无效；恢复方法增加约 0.48 s 的决策延迟；需要访问模型内部隐藏状态，可能不适用于无法获取内部状态的系统。

---

## 736. Hardness of Approximation in $\exists\mathbb{R}$: Collinearity Logic, Order Types, and Stretchability

**arXiv ID:** 2612.05853 | [PDF](https://arxiv.org/pdf/2612.05853v1)

**作者:** Joseph Dorfer `[一作]` (Graz University of Technology), Birgit Vogtenhuber `[通讯]` (Graz University of Technology)

**关键词:** `Computational Geometry`

本文证明了几类重要的几何约束满足问题（如点集的共线性逻辑、顺序类型可实现性、伪直线可伸展性以及秩为 3 的 matroid 的实数可实现性）的近似计算难度，并给出了对稠密实例的多项式时间近似方案 (PTAS)。 创新点主要有：
- 证明了上述问题的 𝜖‑近似硬度间隙（即 𝜖‑gap 准确性下的 NP‑难度），这在几何 𝖤𝖱 领域是首次。
- 开发了一套通用的稠密实例 PTAS，基于半代数超图的结构化正则化引理以及稠密 CSP 的近似算法，首次在几何 𝖤𝖱 问题中实现 (1−𝜖) 近似。
- 将稠密实例的 PTAS 进一步推广到伪直线可伸展性和秩 3 matroid 可实现性等问题。 核心技术包括：
- 通过“squaring gadget”等代数构造实现变量间的平方关系，构造可压缩的约束实例；
- 采用基于半代数超图的正则化引理，将大规模实例分解为有限多的同质块；
- 使用稠密 CSP 的 PTAS（基于条件期望法和随机标记），将几何约束转化为有限域上的 CSP；
- 结合点-线对偶、von Staudt 构造等几何代数工具，确保约束在投影后仍保持一致性。 该工作为纯理论研究，未使用实测数据集；所有实验和性能分析均为理论复杂度估计，涉及的实例规模以符号 n 表示。 比较方面：
- 对稠密实例，提出的 PTAS 在多项式时间内获得 (1−𝜖) 近似，理论运行时间为 𝑂(n^c)（c 与 𝜖、密度 δ 相关）并含有大常数；
- 与之前仅能得到 NP‑硬度或无多项式近似方案的结果相比，稠密实例的 PTAS 提供了实用的近似保证；
- 但对于一般实例，仍保持 𝜖‑gap 难度，表明无法在多项式时间内获得相同质量的近似。 局限性：
- 证明的硬度间隙非常小（𝜖 仅为常数级别）；
- PTAS 的常数与 𝜖、密度 δ 相关，导致实际实现的常数过大，难以在实践中直接使用；
- 仅适用于稠密实例，对稀疏或一般实例仍未突破 NP‑硬度；
- 研究范围限于三变量约束的几何问题，尚未扩展到更高维或更复杂的几何约束。

---

## 737. Unified Remote Lifecycle Management of Kernel-Level Network Programs

**arXiv ID:** 2612.05843 | [PDF](https://arxiv.org/pdf/2612.05843v1)

**作者:** Abdeljabbar Ennajadi `[一作]` (Politecnico di Torino), Matteo Repetto `[通讯]` (CNR-IMATI)

**关键词:** `Networking and Internet Architecture`

研究人员提出了针对 eBPF 程序生命周期的 OpenC2 执行器配置，并实现了基于 Linux Traffic Control 的原型消费者，支持能力发现、artifact 传输、附加、检查和分离等操作。 创新点在于将 eBPF 生命周期操作映射到标准 OpenC2 动作-目标模型，保持语义与执行后端解耦，同时提供持久化的所有权与状态管理，并限制了特权命令的暴露。 采用的技术包括 OpenC2 规范、Python otupy 框架、Linux tc/clsact 过滤器、libbpf 接口，以及 JSON/HTTP 传输和 MD5 校验。 评估使用了一个 15224 字节的 ELF eBPF 对象（从 C 代码编译），在 Ubuntu 24.04.4 服务器上运行。 通过在同一主机上循环执行 copy‑create‑query‑delete 四步生命周期，并测量 30 次平均延迟；相对原生 tc，OpenC2 增加了 15–42 ms，平均 17.7 ms（查询）到 135.4 ms（artifact 传输），并且所有操作均返回 200 OK。 限制包括单一消费者、仅 TC 入口/出口、缺乏并发/远程交互与更大/复杂程序的评估，且安全性仅限于本地传输、MD5 校验等，未实现事务一致性、强身份验证等功能。

---

## 738. Large Language Models for Computational Social Science

**arXiv ID:** 2612.05848 | [PDF](https://arxiv.org/pdf/2612.05848v1)

**作者:** Fengli Xu `[一作]` (Tsinghua University), James Evans `[通讯]` (University of Chicago)

**关键词:** `Computers and Society` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Tabular` `Review/Survey Paper`

本文综述了大型语言模型（LLM）在计算社会科学中的四种核心角色：研究对象、研究助手、研究合作者与研究评估者，并系统梳理了其在社会学、政治学、心理学、人类学、经济学等领域的应用案例与方法论。 创新点在于：① 将LLM的多重功能（模拟人类行为、自动分析、生成假设、审计质量）与社会科学研究流程对接；② 提出了以LLM为主体的“AI社会科学家”愿景，阐明其在理论生成、实验设计、数据采集与分析中的潜在价值；③ 对现有LLM技术、训练方法与推理策略进行横向比较，识别出在社会科学研究中可直接应用的技术路径；④ 给出了未来研究方向与伦理风险的系统框架。 使用的核心技术包括：大规模预训练LLM（如GPT‑3、GPT‑4、ChatGPT、OpenAI o1、DeepSeek‑R1）与其变体；RLHF、直接偏好优化（DPO）；prompt engineering、zero‑shot/few‑shot学习、链式思维/树式推理；以及基于LLM的文本编码、摘要、主题建模与网络结构推断方法。 数据来源主要为：公开社会科学调查（General Social Survey、American Community Survey等）、社交媒体文本（Twitter、Reddit）、经济实验与博弈数据、政府与行政记录、以及LLM生成的合成问卷/对话数据。部分研究通过对比真实数据与LLM合成数据进行验证。 方法对比主要通过文献综述与案例评估：在问卷模拟、文本情感与立场检测、社会网络分析、实验刺激生成、假设生成与研究评审等任务上，LLM在零样本或少量样本条件下与人类标注者或传统机器学习模型相比，表现出相当甚至更优的准确率、处理速度与可扩展性；在一些任务中，LLM的生成质量与人类撰写相近，甚至在多模态推理和跨领域知识检索方面展现优势。 主要局限包括：① 受限于缺乏稳健的因果推断能力，难以直接支持因果研究；② 易受训练数据偏差与幻觉（hallucination）影响，导致生成内容不准确或具有偏见；③ 在模拟真实多样化人群与复杂社会情境时，LLM往往表现为均质化或过度简化；④ 对于大型网络或复杂结构数据，token限制与模型规模限制了全图理解；⑤ 伦理与隐私风险（数据泄露、误导信息传播、对弱势群体的误解或歧视）需要严格监管与透明化实践；⑥ 计算资源与算法成本导致“计算鸿沟”，可能加剧研究不平等。

---

## 739. CARE: Clinically Aligned Retrieval Evidence for Consistent Radiology Report Generation

**arXiv ID:** 2612.05878 | [PDF](https://arxiv.org/pdf/2612.05878v1)

**作者:** Jintao Zhu `[一作]` (Zhejiang CAS Angels Biotechnology Co. Ltd.), Jiaxin Ma `[通讯]` (Zhejiang CAS Angels Biotechnology Co. Ltd.)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Contrastive Learning` `Image` `Text` `Biomedical Data` `Multimodality`

提出CARE框架，实现检索增强的放射学报告生成，解决检索表示不一致和模型“模板崩溃”问题。 创新点在于：①引入动量编码器维护稳定的检索记忆队列；②设计疾病感知对齐损失，强制图像与检索报告在诊断标签空间一致；③将检索结果与冻结的多模态LLM结合，提升报告的临床可控性与多样性。 技术包括：动量EMA更新的双编码器（query与key）、InfoNCE对比检索学习、基于CheXbert标签的MSE对齐损失、MM投影器将视觉特征映射到LLM文本空间、冻结的LLaVA‑Med/Rad LLM进行自回归生成。 使用的数据集：训练集为IU‑Xray（胸片+报告），评估集为未见的MIMIC‑CXR‑RRG；同时利用CheXpert标签进行疾病对齐。 方法对比：与XrayGPT、R2GenGPT、EVCAP、MedFlamingo、LLaVA等基线以及GPT‑4V等进行对照；评估指标包括Mi‑F1、Ma‑F1、RG‑F1、RG‑ER、CliQ、BLEU、METEOR、ROUGE‑L等。CARE在IU‑Xray上与SFT基线竞争，在MIMIC‑CXR‑RRG的无训练适配场景中几乎翻倍临床实体提取性能，报告多样性和诊断一致性显著提升。 局限性：仅针对胸部X光；缺乏结构化医学知识图支持，仍可能在极细微或罕见病理上产生误判；性能高度依赖检索队列质量与大小；未对真实临床工作流中的安全性与人类评估进行深入验证。

---

## 740. Fewer Messages or Coarser Messages? An Equal-Bit Comparison Between Recurrent Modules

**arXiv ID:** 2612.05825 | [PDF](https://arxiv.org/pdf/2612.05825v1)

**作者:** Xuanyu Yang `[一作]` (University of Washington), Tong Guo `[通讯]` (University of Hong Kong)

**关键词:** `Machine Learning` `Computational Efficiency` `Recurrent Neural Network` `Sequential` `Time Series`

研究在固定比特预算下，比较两模块循环网络中是按统一低精度每帧传输还是按消息变化触发传输更能保持性能。 首次在等位比特条件下系统评估“按变化传输”与“统一低精度传输”以及固定时间传输的相对优势，并发现其优势与网络分工类型相关。 采用两模块循环网络（GRU、LSTM）配合量化、阈值触发发送、预注册实验设计、等位比特对比分析等技术。 使用工作记忆任务的排列序列数据集：882种排列、14种查询、222,264个试验，涵盖延迟0/10帧。 在530个预训练模型上进行等位比特比较，结果显示在1/16预算下，4-bit按变化传输比2-bit全帧提升约40个百分点，并且比固定时间4-bit更优；但在LSTM模型中难以满足预算。 局限性包括模型规模小、仅在单一任务上评估、未实现硬件验证、预算控制在不同模型族难以通用、LSTM模型无法满足预算导致比较受限、统计独立性不足等。

---

## 741. HyFi-Flow: Dependency-Preserving Latent Generation for Hybrid Financial Data Synthesis

**arXiv ID:** 2612.05829 | [PDF](https://arxiv.org/pdf/2612.05829v1)

**作者:** Yayun Xu `[一作]` (Shandong University), Di Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Artificial Intelligence` `Data Synthesis` `Generation` `Transformer` `Flow-based Model` `Tabular` `Time Series` `Sequential` `Finance Related`

提出了 HyFi-Flow 模型，用于生成能保持客户画像与时间序列财务记录之间依赖关系的合成金融数据。 将混合金融数据合成视为依赖性保持的生成问题，使用双向依赖注意力和流匹配的潜在生成机制，使生成过程显式保留结构依赖。 采用了依赖感知的表示学习（特征级 token 化 + 双向交叉注意力 + 门控融合）、潜在空间流匹配（连续变换 + 适应层归一化）以及端到端联合训练的编码-解码框架。 在 Home Credit、Fannie Mae 以及私有住房公积金数据集上进行实验。 与 CTGAN、TVAE、TabDDPM、FourierFlow、TimeGAN、TimeVAE 等基线比较，在分布相似度、依赖保持、时间一致性和下游预测（TSTR）等指标上，HyFi-Flow 获得了最优或第二优的表现，尤其在 BDHD 和 TSTR 指标上显著优于其他方法。 对时序一致性的把握仍有提升空间，特别是在长序列或稀疏数据场景下，生成的时间序列可能难以完全重现真实的分段稳定模式。

---

## 742. Flow Neural Processes: Efficient Probabilistic Inference via Amortized Probability Flows

**arXiv ID:** 2612.05828 | [PDF](https://arxiv.org/pdf/2612.05828v1)

**作者:** Azmi Haider `[一作]` (University of Haifa), Dan Rosenbaum `[通讯]` (University of Haifa)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Transformer` `Flow-based Model` `Ordinary Differential Equation` `Image` `Time Series` `Physics Related`

提出Flow Neural Processes（FlowNP）框架，利用流匹配学习条件概率流，实现对连续函数的后验采样与似然评估；并在此基础上提出Direct Flow Neural Processes（D‑FlowNP），通过步长条件化的self‑consistency目标和shortcut学习实现一步或少步高效采样。 ①将流匹配方法引入Neural Processes，首次获得可直接采样、可评估似然的条件概率流；②在此基础上设计step‑amortization自一致性目标，使模型能够一次性跳跃整个流轨迹；③证明该方法在多任务上可保持或提升性能。 使用流匹配、连续时间ODE求解、Transformer编码器、Hutchinson估计、Euler/中点/Runge‑Kutta数值积分、self‑consistency/shortcut学习等技术。 合成1D/2D高斯过程、EMNIST图像、CelebA图像、ERA5气象、Navier‑Stokes物理仿真、黑洞成像等数据集。 与CNP、NP、ANP、TNP、NDP及单步Gaussian模型等基线进行log‑likelihood、MMD、精确度/召回率、FID、校准误差、覆盖率、多样性等指标比较；FlowNP在大多数任务上实现state‑of‑the‑art log‑likelihood与更好采样质量；D‑FlowNP在低NFE（1–8步）下保持优质样本，同时将函数评估次数与推理时间大幅降低。 仅加速采样，似然评估仍需多步ODE；缺乏显式数值误差控制，极低步数时可能失去精度；对训练分布外的泛化不明，科学仿真任务需注意物理守恒与稳定性。

---

## 743. Vocabulary Adaptation for Modeling Cross-Lingual Transfer in Second Language Models

**arXiv ID:** 2612.05816 | [PDF](https://arxiv.org/pdf/2612.05816v1)

**作者:** Zhuojing Huang `[一作]` (University of Göttingen), Lisa Beinborn `[通讯]` (University of Göttingen)

**关键词:** `Computation and Language` `Domain Adaptation` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Time Series`

研究了二语学习中词汇设计对跨语言迁移的影响，比较了四种词汇引入方式对语言模型的语法性能和阅读预测的差异。 首次系统评估在L1预训练后引入双语词汇与传统做法的差异，提出并验证了Adaptive词汇策略，更好模拟人类学习轨迹。 采用Transformer语言模型（GPT-2-small、Pico-medium）进行两阶段训练，并利用词频、长度等特征结合模型惊讶值进行眼动数据的线性预测。 使用CC100语料库进行预训练，MECO和CELER眼动数据集评估阅读预测，BLiMP测试语法准确性，并构建词典做同源词匹配。 通过BLiMP准确率和惊讶值对眼动时间的ΔR^2比较，发现Adaptive条件在语法准确性和人类阅读时间预测上均优于其他条件。 局限在于词汇固定后续训练、仅涉及英语二语及有限L1、同源词覆盖不足，未完全模拟人类二语学习的动态词汇扩展。

---

## 744. Probabilistic Transformers for Generative Models

**arXiv ID:** 2612.05810 | [PDF](https://arxiv.org/pdf/2612.05810v1)

**作者:** Hyunsoo Lee `[一作]` (Seoul National University), Bohyung Han `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Flow-based Model` `Image` `Video`

为预训练的 Transformer 加入标记级不确定性表示，并在推理时无训练地传播该不确定性，用于图像和视频的细粒度生成控制。 创新点在于：①以高斯分布显式建模每个 token 的不确定性；②利用一阶泰勒展开在不修改原模型参数的情况下，解析地在 Transformer 块之间传播不确定性；③将传播得到的不确定性作为辅助信号实现图像/视频细化与多样化。 技术：高斯 token 表示、第一阶 delta 方法不确定性传播、条件流匹配/扩散模型、基于不确定性的掩码与采样策略。 数据集与模型：Stable Diffusion 3（图像细化与视频细化）、OAO‑AttackBench、WHOOPS!（图像细化评估）、Dynamic‑bench（视频细化评估）、FLUX.1‑dev（图像多样化评估）。 与现有基线（IR‑Guidance、BayesDiff、Jazbec 等）比较，使用 VQAScore、TIFA、CHAIR‑I/S、ViCLIP、PC、MJ‑Video 等指标，实验表明在生成质量、提示一致性、物理一致性、视觉多样性等方面均优于对手，取得最优或接近最优成绩。 局限性：仅基于高斯假设，可能无法捕捉更复杂的不确定性分布；目前只在推理时传播不确定性，未能通过学习进一步提升；对大规模模型的计算开销与数值稳定性仍待深入研究。

---

## 745. Ego Hands' Last Exam

**arXiv ID:** 2612.05796 | [PDF](https://arxiv.org/pdf/2612.05796v1)

**作者:** Hui En Pang `[一作]`, Ziwei Liu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Pose Estimation` `Video` `Benchmark`

提出并评估了 Ego Hands’ Last Exam (EHLE) 基准，用人类审核的5秒左右立体视角短片检测、识别、侧向、连续性和姿态等全流程手部注释系统的性能。 聚焦难度条件的短片、基于双视角人类审核的参考标签、同时衡量检测、所有权、左右分配、时序一致性与姿态的完整评估协议，以及公开的基准数据和代码。 使用多种检测器与完整注释管线（Mono、Stereo、EgoHand、ViDiHand2等）以及人类评审、交叉视角一致性检查、PCK@0.1、Cam-MPJPE等度量。 3,600个来自 Xperience-10M 与 Ropedia 录制的立体视频短片，涵盖13种难度条件，并提供清洁与随机采样子集。 通过对所有管线的检测召回、精确率、所有权准确率、侧向误差、连续性掉线、键点PCK和摄像机空间中心误差等指标进行量化，对比发现 Stereo 最高回收率、最少掉线、最低侧向翻转，其他系统在检测或姿态上存在显著瓶颈。 基准仅覆盖短时难点事件，未评估长时跟踪或其他视角配置的泛化；参考标签基于 RopediaXHand-Stereo 初始检测，可能影响与该系统的对比。

---

## 746. Plato: A Conversational Multimodal Chatbot for Real-World Meal Logging and Nutrition Analysis

**arXiv ID:** 2612.05792 | [PDF](https://arxiv.org/pdf/2612.05792v1)

**作者:** Shreyoshi Ghosh `[一作]` (Stevens Institute of Technology), Samantha Kleinberg `[通讯]` (Stevens Institute of Technology)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

开发了一个多模态对话式饮食记录聊天机器人Plato，结合图片与后续提问自动识别食物与营养信息。 创新点在于通过交互式后续提问填补图像缺失信息，显著提升了食物识别和营养估计准确度。 技术包括GPT‑5.1多模态LLM、结构化提示、语义相似匹配与FNDDS代码映射，以及基于MiniLM的文本嵌入。 使用了孕期人群真实生活中拍摄的12,115张餐食图片及其营养注释的TREND‑P数据集。 对比初始图像识别与含后续问答的结果，后续问答将F1从0.86提升至0.98，能量MAE从132 kcal降至121 kcal，FNDDS代码距离从3.32降至1.99。 局限在于依赖人工营养师标注为真值、未覆盖微量营养素、以及后续提问的用户负担与LLM更新不确定性。

---

## 747. How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B

**arXiv ID:** 2612.05890 | [PDF](https://arxiv.org/pdf/2612.05890v1)

**作者:** Theodore O. Cochran `[一作]` `[通讯]`, Theodore O. Cochran

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

复现并评估了MIT CSAIL发布的Qwen3.5-0.8B权重空间编辑，在不同推理配置下对MATH-500性能的影响，揭示大部分提升来自推理设置而非权重编辑。 通过预注册的实验设计，系统比较编辑与未编辑、思考与非思考模式，证明基线配置对结果的显著作用，强调在报告权重编辑效果时需同时给出默认模式的基线。 使用权重空间编辑技术、vLLM推理引擎、Math-Verify评估、循环检测指标以及Bootstrap/配对t检验等统计方法。 采用MATH-500数据集（500道数学问题）进行评测。 通过四个对照条件（编辑/未编辑 × 思考/非思考）及一个探索性温度条件，统计准确率、答案完成率和Token长度；编辑+思考模式准确率升至51.2%，非思考模式仅升1.6%，但后者生成的Token仅为前者的1/6。 局限性包括仅验证单一模型与单一编辑，未评估其他任务；基线仅使用模型卡推荐的非思考配置；采样非确定性导致结果差异；仅关注MATH-500，未检验其他数据集。

---

## 748. What Does My Plan Change? Learning Plan-Conditioned Agent Responses from Matched Interventions

**arXiv ID:** 2612.05887 | [PDF](https://arxiv.org/pdf/2612.05887v1)

**作者:** Changjie Liu `[一作]` (Tongji University), Hong Chen `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Transformer` `Supervised Fine-Tuning` `Time Series` `Sequential`

通过在同一初始状态下执行两条不同的 ego 计划并各重复两次，构造匹配干预数据，并利用引入的 Action–Agent Relational Injection 模块，使冻结的 Motion Transformer 能够对计划产生响应，从而训练出更准确的计划条件化交通预测模型。 提出匹配干预协议与计划条件化响应监督，设计分布级与候选级双重损失以及关系注入路径，有效克服单计划日志训练导致的计划盲问题，显著提升对计划响应的恢复能力。 采用匹配干预、冻结的 Motion Transformer、Action–Agent Relational Injection（计划编码器、agent‑plan 与 agent‑agent 注意力、查询注入）、分布级损失 ℒ_resp、候选级损失 ℒ_anc、低响应损失 ℒ_low 以及先验保持损失 ℒ_prior 等技术构建模型。 使用 Town10HD、Town01、Town04 等开放城市仿真数据集进行训练与验证；测试于 Town03、Town05、Town06、Town07；同时在 IDM 车队日志中进行对照实验。 与无配对监督控制模型、随机计划单计划、闭环重跑以及 IDM 基线进行对比。配对监督模型在未见城镇中响应误差下降 42–56%，恢复 43–58% 的响应，AUROC 0.95，覆盖率最高；相比控制仅 7–14%；随机计划提升至 35%；IDM 基线恢复 33%；在 IDM 日志上恢复 16.2% 响应。 受限于模拟器的可重复性，需要对每条计划执行两次并通过门控筛选；训练预算仍有限，单计划日志的计划盲问题未完全消除；对不同驾驶策略的响应幅度迁移有限；在 IDM 日志中预测精度仍低于原始模型。

---

## 749. TurnBench (v1) Can Be Solved Without Predicting Turn-Taking: Lessons for Turn-Taking Benchmarks

**arXiv ID:** 2612.05869 | [PDF](https://arxiv.org/pdf/2612.05869v1)

**作者:** Gabriel Skantze `[一作]` `[通讯]` (KTH Royal Institute of Technology), Gabriel Skantze (KTH Royal Institute of Technology)

**关键词:** `Sound` `Recognition` `Audio` `Benchmark`

本文分析并指出现有TurnBench评估协议存在的“反应性捷径”，并提出新的决策点评估协议（v2）以及相关建议，验证该协议能更真实地衡量对话系统的预测能力。 创新点在于揭露事件式评估中的信息泄露问题，提出固定决策点、对正负样本统一筛选、阈值无关指标（AUC）等改进方案，并将其纳入官方TurnBench v2。 主要技术包括：声活动检测（Silero VAD）、预测模型Voice Activity Projection（VAP）的概率输出、基于随机超参数搜索的规则集、AUC和准确率计算、数据集划分与交叉验证。 使用了TurnBench 154段双声道录音（约30小时）中的公开训练集和验证集（7.3小时）以及隐藏测试集（22.9小时）。 对比方法包括：仅声活动规则、VAP阈值触发、规则+VAP组合、以及无模型基线。实验显示，仅声活动规则在原始v1评估下可达召回率0.984/0.997，而VAP在新决策点评估下在+200 ms时AUC约0.80/0.76。v2评估显著降低了捷径效果，提供更可靠的性能衡量。 局限性包括：仅评估单一预测模型（VAP），缺乏对更强模型的验证；新评估协议仍基于手工注释的转录，可能存在人工偏差；决策点定义依赖于注释而非自动声活动检测；以及对真实对话场景中多说话人、噪声等复杂情况未做充分验证。

---

## 750. Efficient Online Robotic Reinforcement Learning with Explicit Manifold Alignment

**arXiv ID:** 2612.05844 | [PDF](https://arxiv.org/pdf/2612.05844v1)

**作者:** Wenkai Guo `[一作]` (Nanyang Technological University), Ziwei Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Time Series` `Sequential`

提出一种基于成功轨迹谱压缩构造参考流形，并通过对失败轨迹的谱距离进行奖励校准，改进稀疏奖励下的信用分配，从而显著提升机器人操纵任务的在线学习效率。 创新点包括：①利用DCT低频谱提取成功轨迹的几何模式，构建任务成功流形；②用该流形的谱距离对失败轨迹进行判定并给出负奖励，实现无需额外网络的信用分配；③通过EMA自适应更新参考流形，保持对新成功策略的容纳。 采用的技术包括：SE(3)几何对齐、离散余弦变换（DCT）谱压缩、基于谱距离的奖励校准、指数移动平均自适应更新，以及与IQL、RLPD、SASR等标准离线-在线RL算法的无缝集成。 实验数据集包括RoboMimic模拟任务（Can、Square）以及真实机器人Galaxea‑A1和Franka Research 3平台的四个任务（Place Toast、Place Teacup、Insert Pipe、Fold Towel），并在所有实验中使用少量专家演示数据。 与BC、IBRL、RLPD、SASR、HIL‑SERL、WSRL等基线比较显示：在模拟中收敛速度提升1.2×、成功率提升7.4%；在真实任务中人类干预率从60.8%降至29.9%，自主成功率从62.5%提升至80.6%，并在在线细调中持续超越对手。 局限性包括：假设成功轨迹呈单模高斯分布，难以处理多模任务；仅关注端执行器轨迹，忽略时间与细致接触信息；对局部异常或高频噪声的判定不够鲁棒，可能抑制完全不同的成功策略发现。

---

## 751. A Shared Control Architecture for In-Space Satellite Servicing

**arXiv ID:** 2612.05862 | [PDF](https://arxiv.org/pdf/2612.05862v1)

**作者:** Maximilian Mühlbauer `[一作]` (German Aerospace Center), João Silvério `[通讯]` (German Aerospace Center)

**关键词:** `Robotics` `Robotic Intelligence` `Video` `Time Series` `Multimodality`

本文提出了一种共享控制架构，结合虚拟装置、增强现实与阻抗式遥控，实现了在大约622 ms时延下人机协作完成卫星替换单元的装配任务。 创新点在于利用稀疏穿越点生成概率性虚拟装置，并在时延遥控中实现实时装置微调与自动化执行，同时提供预测式AR显示，显著提升了人机协作效率。 技术包括TDPA时延遥控与阻抗控制、Force Dimension lambda.7触觉反馈、基于穿越点的概率虚拟装置、rviz2与HTC Vive的AR叠加、OOS‑sim仿真测试以及KUKA LBR 4机器人与iBOSS iSSI接口。 未使用公开数据集，而是基于oos‑sim实验平台进行真实机器人与人机交互的仿真，随后在四名专家用户的试验中评估性能。 通过NASA TLX、SUS量表以及操作时间、最大配合力等指标与全自动执行对比，显示人机协作下成功率100%、SUS>68、NASA TLX低、配合力低于自动化所需的80N。 局限包括视觉显示不稳定、AR叠加失真、使用计算力而非真实测量、缺乏空中零空间控制、对扰动的鲁棒性不足，以及对人机训练的依赖。

---

## 752. GenesisPi: Bidirectional Attention and Multi-Teacher Distillation for Embodied Spatial Reasoning

**arXiv ID:** 2612.05871 | [PDF](https://arxiv.org/pdf/2612.05871v1)

**作者:** Fan Yang `[一作]` (Foundation Model Research Center, Institute of Automation, Chinese Academy of Sciences, China), Jinqiao Wang `[通讯]` (Foundation Model Research Center, Institute of Automation, Chinese Academy of Sciences, China)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Vision Language Model` `Reinforcement Learning` `Knowledge Distillation` `Supervised Fine-Tuning` `Image` `Point Cloud` `Multimodality` `Video`

提出了Primitive Bidirectional Attention（PBA）和Adaptive Parallel Decoding实现对视觉空间原语（如框、轨迹）坐标的单步并行预测，并设计了Spatial Multi‑Teacher On‑Policy Distillation（Spatial MOPD）将定位、空间推理、主体交互和导航等任务的多任务知识融合到一个GenesisPi模型中。 创新点包括：①在混合线性/全注意力的骨干上实现了无参数、精确的原语终点状态读取，使得Gated DeltaNet层也能实现双向交互；②利用PBA实现坐标预测的并行化，将自回归步数从坐标数压缩到两步；③提出两阶段Spatial MOPD，先用定位教师做前置热身，再在策略回放中按任务家族进行逆KL蒸馏，避免多任务冲突并提升性能。 技术包括：线性与全注意力混合Transformer、Gated DeltaNet、原语终点状态的查询重写、Mask token插入与并行前向推断、因果重播、前向KL热身与逆KL蒸馏、对齐损失、RL强化学习（GRPO）以及大规模多任务数据集的联合微调。 使用了 75 个公开数据集（含 PixMo‑Points、RefSpatial‑Bench、Where2Place、RefCOCO、ScanRefer、Multi3DRef、SUN RGB‑D、CV‑Bench、EmbSpatial‑Bench、MindCube、VSI‑Bench、ViewSpatial‑Bench 等）以及 egocentric interaction、navigation、视觉定位等专用数据，训练了 4B、9B、27B 三种规模的 GenesisPi。 与现有方法对比，GenesisPi‑27B 在十项空间理解与推理基准上平均得分 79.0，超过 GPT‑6Astra 6.1 分；在 RefCOCO、ScanRefer 等定位任务上分别达 91.3、51.3；在 egocentric 交互与导航基准上均优于同类模型；PBA 提升精度 4.4–7.0 分、推理速度 2.9×；Spatial MOPD 在 RefCOCO、CV‑Bench、MindCube 上比标准 MOPD 提升 6.9–8.7 分，超过 Mix‑RL。 局限性包括：①仍需大量标注数据和后训练 RL 过程，成本高；②PBA 依赖于 Gated DeltaNet 等标量门控结构，对非标量门控或全注意力大模型的适用性有限；③实验主要在离线基准上验证，缺乏真实机器人/多模态交互场景的实时评估；④并行解码需要在后向重播时保证语义一致性，极长原语仍可能出现不一致问题。

---

## 753. Beyond Joint Angles: Exploring Structured Kinematic Representations for LLM-Based Motion Understanding

**arXiv ID:** 2612.05802 | [PDF](https://arxiv.org/pdf/2612.05802v1)

**作者:** Xiangxin Cheng `[一作]` (Beihang University), Tao Liu `[通讯]` (Beihang University)

**关键词:** `Artificial Intelligence` `Pose Estimation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Time Series`

本文通过在 Qwen2.5-7B-Instruct 上微调 LoRA，探索并评估了三种补充的运动描述方式（关节协同、共享相位与区域活动、链关系），并比较其在 BABEL-QA 与 HuMMan-QA 上对动作、身体部位与方向问题的回答准确率。 创新点在于提出并系统化了基于运动学的三种互补描述方式，并揭示共享相位与区域活动的联合表示能显著提升对身体部位前后事件的理解；同时通过严格的配对与 bootstrap 分析，证明了描述方式与查询类型的匹配是优化运动理解的关键。 使用技术包括：LoRA 微调（rank‑16）在冻结的 Qwen2.5-7B-Instruct 上，基于 SMD 的文本模板化生成，向量编码用于关节协同，基于时间窗口的共享相位分段和区域归一化，链关系中的端点轨迹分解，以及 8,192 令牌预算的文本组装与排序控制。 数据集：BABEL‑QA（来源于 BABEL 与 AMASS 动作标注）和 HuMMan‑QA（来源于 HuMMan 多模态动作集），共计 926 个测试问题，涵盖 321 种动作，分别包含动作、身体部位与方向三类查询。 比较方法：对每个问题在不同描述条件下的答案进行配对比较，使用 5,000 次基于运动聚类的 bootstrap 取 95% 区间，并对多重检验进行 Holm 校正。结果显示，Joint Phases 条件将身体部位问题的准确率从 66.09% 提升至 75.22%，提升幅度约 9.1%，其 95% 区间为 [4.37, 14.09]，在 Holm 校正后 p = 0.0102；相对地，动作与方向类问题未出现一致性提升。 局限性包括：仅在单一 LLM 与单一随机种子上进行实验；LoRA 微调耗时较长；扩展模块的单独贡献未被分离；共享相位描述对动作与方向类问题未产生显著改进；部分身体部位问题对动作与参考事件的先验依赖仍高；实验仅覆盖了公开的两组 QA 数据集，未涵盖更广泛的运动或交互情境。

---

## 754. New Perspectives on Depth-2 Linear Circuits

**arXiv ID:** 2612.05835 | [PDF](https://arxiv.org/pdf/2612.05835v1)

**作者:** Lixi Ye `[一作]` `[通讯]` (Tsinghua University), Lixi Ye (Tsinghua University)

**关键词:** `Computational Complexity` `Optimization` `Computational Efficiency`

本文构建了一个统一的理论框架——深度 2 线性电路，用于描述与兼容性测试相关的所有问题，并在该框架下对正交向量（OV）、一般化子集求和（GSS）等经典问题进行重新表述与优化； 创新点在于：①提出了可达区域、尖锐与平坦景观（sharp/flat landscape）以及颜色体积（colored volume）三种完整描述；②通过可达区域与颜色体积的凸性与最优性理论，获得了对矩阵兼容性测试的最优度量；③实现了对分离性矩阵 R₁ 的显著改进，得到 O(2.296ⁿ) 的分区电路，并进一步推导出计数正交向量的 O(N·1.2ᵈlogN) 算法；④对 GSS 通过构造新的分辨子（representation system）和证书电路，取得了 O(2^{0.49998n}) 的子集求和算法； 核心技术包括：深度 2 线性电路的分解、颜色体积递推（rebalancing）与凸性分析；利用类型块、hole‑fixing 与排序‑分发技术实现统一算法；采用压强（pressure）与流量（flow）模型评估有限电路，从而得到可达区域；结合 Al­man‑Li 的转移定理、Rado‑Węgrzycki 兼容性证书、以及 spectral lower bounds 进行下界分析； 主要使用的“数据集”为理论输入：向量集合 N 个维度 d 的二进制向量、整数集合 z₁,…,zₙ 的 GSS 实例；在实验比较中采用随机生成的向量/子集作为测试对象，以验证计数算法的时间复杂度； 与之前方法的比较：对 R₁ 的分区电路，旧的上界为 O(1.249ⁿ)（±1）/O(2.370ⁿ），新上界为 O(2.296ⁿ)，大幅提升；对正交向量计数，旧方法为 O(N·1.249ᵈ)，新方法为 O(N·1.2ᵈlogN)；对子集求和，旧 meet‑in‑middle 的时间为 O(2^{n/2})，新算法为 O(2^{0.49998n})，已突破 1/2 阈值； 局限性：①框架仅适用于可归约到兼容性测试的问题；②深度 2 线性电路在某些模型（如带符号、支持）下仍受限，无法直接捕捉所有算法的加法/取模优化；③对大范围系数集 C 的 GSS 仍无法在 0.5 以内取得更低指数；④需要多项式级的预处理（如类型块、排序‑分发），在实际实现中可能导致常数项过大。

---

## 755. The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions

**arXiv ID:** 2612.05783 | [PDF](https://arxiv.org/pdf/2612.05783v1)

**作者:** Zeyu Jiang `[一作]` (City University of Hong Kong), Xi Chen `[通讯]` (Tencent Video)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Domain Adaptation` `Data-Centric Learning` `Diffusion model` `Image` `Benchmark`

提出一种无教师分数、无中间状态的后训练方法 DaRo，通过将扩散模型在每一步的生成分布与对应噪声水平下的目标图像分布匹配，实现少步采样的质量提升和分布迁移。 创新点包括：①构造“分布走廊”在每个噪声级别提供局部监督；②使用能量距离（Energy Distance）在冻结的视觉编码器（Observer）得到的 patch‑token 之间进行分布匹配；③仅对生成过程中产生的每一步状态进行梯度更新，避免全路径反向传播，解决暴露偏差；④可直接利用任何未配对的目标图像（包括黑盒生成器输出）进行训练。 核心技术：扩散模型、VAE 编码/解码、冻结 VAE 解码器、冻结预训练视觉编码器（Observer，采用 DINOv2 作为实例）、能量距离损失、停止梯度（stop‑gradient）技术、分布走廊设计。 主要使用了 DaRo‑MD 多分布数据集（GPT‑Image‑2.0、Midjourney、GPT‑Image‑2.5、Nano Banana Pro、Qwen‑Image‑2.1 等），并在 COCO‑10K、DPG‑Bench 以及 DaRo‑MD Benchmark 进行评估。 与官方少步模型、SFT、DMD2、FD‑loss、OPSD、Turbo 等方法比较，DaRo 在 FID、CMMD、HPSv3、DPG、CLIP、DINO、SigLIP 等指标上均有显著提升；在多步模型基准上也能逼近甚至超过其质量；同时保持或提升样本多样性与覆盖率，显著降低模式崩溃。 局限性：①依赖高质量、具有代表性的目标图像集合，若目标分布稀缺或偏差，迁移效果有限；②使用冻结的视觉编码器，若编码器与任务不匹配可能影响分布匹配效果；③对大规模数据集的依赖导致训练成本上升；④仅针对潜在空间扩散模型，尚未验证在直接像素空间或非 VAE 结构上的可迁移性。

---

## 756. The State of RL4SE: A Task-Oriented Review of Research on Reinforcement Learning for Software Engineering

**arXiv ID:** 2612.05832 | [PDF](https://arxiv.org/pdf/2612.05832v1)

**作者:** Yujia Fan `[一作]` (Southern University of Science and Technology), Yepang Liu `[通讯]` (Southern University of Science and Technology)

**关键词:** `Software Engineering` `Reinforcement Learning` `Review/Survey Paper`

系统性综述并按任务对2006–2025年间146篇RL在软件工程中的应用进行归类与分析 首次提供面向任务的RL4SE综述框架，深入剖析MDP建模、状态/动作/奖励设计及算法使用情况，揭示研究空白与未来方向 采用系统文献回顾（SLR）方法、PRISMA流程、关键词检索、双向雪球搜索、手工分类与量化统计 收集了146篇论文，涵盖主要软件工程生命周期任务（QA、GUI测试、测试生成、优先级等）及对应算法（Q‑learning、DQN、PPO、A2C等） 通过统计分析显示RL在质量保证领域占主导（82.9%），尤其是GUI探索与测试、测试生成、优先级；对比研究指出算法选择与MDP设计差异显著，未提供统一实验基准，但指出现有方法在覆盖率、缺陷检测等指标上的优势与不足 局限性包括任务与算法归类的主观性、对AI/ML会议检索不完整、缺乏统一实验评测、对跨平台与大规模GUI的可扩展性不足、以及对奖励设计与状态空间爆炸问题的研究仍待深化

---

## 757. XBOM-based Cross-Layer Context Discovery for Cloud Continuum Security

**arXiv ID:** 2612.05880 | [PDF](https://arxiv.org/pdf/2612.05880v1)

**作者:** Daniele Canavese `[一作]` (CNR-IMATI), Matteo Repetto `[通讯]` (CNR-IMATI)

**关键词:** `Cryptography and Security`

实现了基于OpenC2的XBOM-OpenC2执行器，用于跨平台（Kubernetes、OpenStack、Open5GS、Linux、Docker等）动态构建完整的云端运维上下文； 创新点在于通过标准化的OpenC2查询动作实现跨层次、跨域的eXtended Bill of Materials（XBOM）构建，独立的环境收集器与统一的中间模型、CycloneDX序列化分离，并支持跨XBOM引用； 使用技术包括OpenC2协议、CycloneDX BOM格式、Python Otupy框架、Kubernetes、OpenStack、Open5GS、Docker、Linux系统收集器及结构化SId身份识别； 使用的数据集为多种虚拟化/仿真场景：IoT终端、5G核心、Kubernetes集群、OpenStack IaaS、Linux主机等，经过120个单元测试与8个跨层消费者的功能评估； 通过与CTXD配置文件的比较，测得XBOM的整体往返时间约为2700 ms（比CTXD多226 ms），但在发现阶段可减少约331 ms；整体性能差距在9%以内，符合大多数运维场景需求； 局限性包括：需要统一的SId生成规则以保证跨XBOM链接；缓存机制仅为粗粒度；对大规模/高频更新的库存支持不足；目前仅实现CycloneDX，缺乏多格式测试；安全性与递归发现仍需进一步完善。

---

## 758. Semantically Descriptive Similarity

**arXiv ID:** 2612.05851 | [PDF](https://arxiv.org/pdf/2612.05851v1)

**作者:** Oskar Hovmøller Dinesen `[一作]` (Technical University of Denmark), Christian Gram Kalhauge `[通讯]` (Technical University of Denmark)

**关键词:** `Programming Languages` `Graph` `Text` `Benchmark`

提出了语义可描述相似度概念并定义了平均语义损失评估框架，评估了17种程序相似度度量在 IBM ProjectCodeNet Java250 数据集上的表现。 引入平均语义损失量化语义可描述性，将传统相似度校准与交叉熵结合，提供可比较的单阈值评估指标；证明压缩距离与向量嵌入在不同归一化条件下的相对优势。 使用编辑距离、压缩基距离、CodeBERT/GraphCodeBERT/Code2Vec 等向量嵌入，并通过等距回归校准相似度，计算交叉熵和平均语义损失；采用 Python/Rust 实现 benchmark。 采用 IBM ProjectCodeNet Java250 数据集，约 250 个问题，每题约 300 个用户解法，视同类解法为等价。 通过平均语义损失相对随机基线的差值以及 kNN F1 得分比较，压缩基距离在未归一化时最快且描述性最好，向量嵌入需经过代码格式化/去除注释后性能提升；平均语义损失与 kNN F1 呈正相关，k=1 时相关性最高。 受限于仅评估小型 Java 程序、未考虑语义改变的重构或破坏性变异，且仅使用同类解法对等价性假设，缺乏对更大规模程序和更丰富语义变更的验证。

---

## 759. PunctumOmni: An Evidence-Centric Audiovisual Question Answering Dataset for Temporally Grounded Omni-MLLMs

**arXiv ID:** 2612.05855 | [PDF](https://arxiv.org/pdf/2612.05855v1)

**作者:** Abduljalil Radman `[一作]` (Aalto University), Jorma Laaksonen `[通讯]` (Aalto University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Video` `Audio` `Text` `Multimodality`

本文提出了PunctumOmni数据集和PunctumOmni-Bench基准，用于训练和评估能够在多模态大语言模型中先定位支持答案的时间段再给出答案的能力。 创新点在于：①首次为多模态问答提供显式的时间证据监督；②构建了完全基于开源模型的自动化数据生成与筛选流程；③通过“证据先于答案”的训练策略（SFT+RL）显著提升了模型的时间定位和联合答题性能。 主要技术包括：自动化问题生成与过滤（使用Qwen3、DeepSeek、DeepSeek-R1等开源模型）；监督微调（SFT）和强化学习（RL）结合的训练框架；时间交并比（tIoU）奖励以及联合奖励设计；以及对多模态输入（音频+视频）进行多任务训练。 使用数据集：PunctumOmni（27,672个训练样本）和PunctumOmni-Bench（784题人工审核），来源于ChronusAV视频与其音视频描述。 与多种基线（Gemini、ChronusOmni、OmniVideo、Time-R1等）对比，PunctumOmni-SFT模型在PunctumOmni-Bench上取得了平均28.9% mIoU、27.3% Joint@0.5，显著高于基线；RL后进一步提升到38.0% mIoU、27.3% Joint@0.5，超过Gemini-3.5-Flash等闭源模型；外部基准评估亦显示出跨任务的时间定位迁移。 局限性：①基准仍相对较难，最佳模型仅达到约38% mIoU；②在某些外部任务上提升不均匀，尤其在答题准确率方面存在折衷；③依赖开源模型生成的训练数据，可能引入自动化标注误差；④未充分探索更长视频或多选项问答的泛化能力。

---

## 760. Cutivis: Multimodal Decision Making for Dermatological Disease Recognition and Diagnostic Support

**arXiv ID:** 2612.05874 | [PDF](https://arxiv.org/pdf/2612.05874v1)

**作者:** Shuming Jiang `[一作]` (Baidu), Bo Yuan `[通讯]` (Baidu)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Image` `Multimodality`

提出了一种专门针对皮肤疾病预处理的决策模型Cutivis，能够在一次前向传递中给出闭合问题的答案及其置信度，并根据置信度采用answer‑or‑defer规则引导患者是否需要就诊。 创新点包括：①在JEV‑27B‑VL基础上引入slot bias和每种问题类型的温度标度进行自适应校准；②采用类型化决策接口，在单前向传递中直接输出候选概率而非生成文本；③通过answer‑or‑defer规则实现基于置信度的主动拒绝，提升实际临床决策可用性。 技术细节包括：使用Qwen3.8‑27B/ JEV‑27B‑VL模型；对注意力层和MLP投影采用LoRA微调；添加24维slot bias；对choice与yes/no两类问题分别学习温度标度；使用强化学习RLCD（Brier奖励）进行进一步微调（虽未显著提升）。 数据集为公开的Derm1M，筛选出149个常见皮肤病条件并划分为9组，构建约116k张训练图像和约4.8k张验证图像。 与零射JEV、四个开放决策模型（Intern‑Decision‑4B、Xing‑VL2.0‑Decision、d3‑turbo、amos‑1‑large）以及三个封闭多模态模型（Doubao‑Seed‑2.1‑Pro、GPT‑6、Qwen3.8‑Max）在相同问题集上进行对比。Cutivis在选择题达到84.66%、yes/no 93.73%，分别比零射高18.97/16.51点、比最强开源高3.58/4.80点、比封闭高16.50/9.53点；校准指标ECE分别为0.92%/0.74%，Brier分别为0.217/0.095，明显优于对手。答案‑or‑defer曲线显示在保留50%置信度最高的选择题时可达98.96%准确率。 局限性包括：①对少数类病症（罕见疾病）缺乏充分训练；②模型对同义词或临床相近标签的区分仍有误差；③未在独立外部数据集（不同肤色、部位）上验证；④RLCD阶段未显著提升性能，可能需要更精细的奖励设计；⑤依赖预先定义的9组和149个条件，扩展到更大标签空间需重新设计。

---

## 761. HAFAR: Hallucination-Aware Filtering and Augmentation Refinement for LLM-Augmented Recommender Systems

**arXiv ID:** 2612.05834 | [PDF](https://arxiv.org/pdf/2612.05834v1)

**作者:** Faisal Baber `[一作]` (HSE University), Majid Sohrabi `[通讯]` (HSE University)

**关键词:** `Information Retrieval` `Recommendation System` `Graph Neural Network` `Transformer` `Large Language Model` `Tabular` `Text` `Graph`

研究了在推荐系统中使用大型语言模型生成用户画像时的幻觉问题，并提出了 HAFAR 过滤机制，在训练前审计生成的偏好声明，减少对模型的负面影响。 提出了四分类幻觉词条（支持、矛盾、无法验证、标签不稳定）及基于证据函数的 H‑score，用三重门滤波器在预训练阶段去除不可靠的生成边。 利用大语言模型（Mistral‑7B‑Instruct‑v0.3）生成结构化 JSON 画像，LightGCN 作为推荐器，Evidence Function 与 H‑score 诊断，三门过滤策略（用户级 H‑score、声明级标签、种子一致性）以及反馈循环仿真。 在 MovieLens‑1M 和 Amazon‑Books 两个公开数据集上进行实验，分别包含电影和图书的交互记录与用户属性。 通过与无增量基线（C0）和无过滤增量（C1）的对照，使用 ARP、LTC、Gini、NDCG@10 等指标评估，发现 naïve 生成会提升平均受欢迎度、降低长尾覆盖，HAFAR 能恢复这些指标至基线水平且不显著降低准确率。 受限于仅使用 Mistral‑7B、LightGCN 架构、离线点击模拟及单一实验设置，未验证在更大模型、不同推荐器或真实在线环境中的效果，且 H‑score 依赖阈值和数据稀疏性。

---

## 762. KeyLoc: Keypoints, Not Gaussians, as Landmarks for Visual Relocalization

**arXiv ID:** 2612.05821 | [PDF](https://arxiv.org/pdf/2612.05821v1)

**作者:** Wenlei Yang `[一作]` (Politecnico Di Milano), Simone Felicioni `[通讯]` (University Of Trento)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Image` `Point Cloud`

构建基于训练视角关键点的三维地标，仅使用粗阶段进行相机姿态估计。 通过将关键点直接上升到3D并加入多视角几何一致性与描述子门控，解决了Gaussian地标在位置、描述子和覆盖度上的缺陷，并且不需要固定地标预算。 使用关键点检测（SuperPoint）、深度渲染（3DGS）、余弦相似度匹配、重投影误差最小化、PnP‑RANSAC。 在4个公开数据集（7-Scenes、12-Scenes、Indoor6、Cambridge Landmarks）上评估。 与STDLoc、ULF-Loc、SplitGS-Loc等当前3DGS、特征匹配及回归方法相比，KeyLoc在粗阶段的中值位移误差最低，召回率最高，且推理时间最快；在部分场景上连同细化阶段甚至超过全流程。 仍依赖可靠深度来源，对极端光照/外观变化的鲁棒性有限；细化阶段对粗估的提升不一致；未充分利用3DGS在细化上的优势。

---

## 763. HyperInfraRSI: Evidence-Guided Optimization of Distributed Model Training

**arXiv ID:** 2612.05885 | [PDF](https://arxiv.org/pdf/2612.05885v1)

**作者:** Weicheng Xue `[一作]`, Yonghong Tian `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Hyperparameter Search` `Transformer` `Large Language Model` `Agentic AI` `Multimodality`

构建并评估了 HyperInfraRSI，一个基于代理的、以证据为导向的分布式模型训练性能优化系统，通过对训练过程的跟踪、候选变更的验证和完整更新的测量，实现了对多种大规模语言模型的性能提升。 引入了完整更新窗口和数值门控的接受标准、递归自我改进（RSI）来重用跨工作负载的实验经验，以及版本化的优化程序和可执行检查，形成可迁移的优化流程。 结合了语言模型规划代理、HyperParallel训练框架、详细的时间和内存跟踪、完整更新的无剖面计时、数值一致性检验、固定工作量参考、MFU/HFU指标、以及多阶段试验控制器。 在七个大规模模型（Qwen3.5-9B、Qwen2.5-VL-3B、Qwen3-30B-A3B、GLM-4-9B、SmolLM2-360M、DeepSeek-V2-Lite、DeepSeek V4.1 Flash 763B）以及其对应的训练数据和多模态输入上进行了实验。 采用固定工作量对照实验，使用完整更新窗口的无剖面计时与数值门控检验；结果显示 Qwen3.5-9B 的MFU 从 6.41% 提升至 36.44%（5.69×吞吐率），DeepSeek V4.1 Flash 在 256 颗核上突破 25% MFU 目标，提升 16.55% 的监督吞吐量。 方法依赖准确的跟踪与固定工作量参考，难以捕捉长周期收敛与模型质量变化；搜索成本高（数千 die‑hour）；需要手动设定搜索空间；仅适用于 HyperParallel 及其支持的硬件与精度。

---

## 764. Who Stole My Gravity? Probing Frontier Models Beyond Conventional Play

**arXiv ID:** 2612.05882 | [PDF](https://arxiv.org/pdf/2612.05882v1)

**作者:** Mingyu Zhang `[一作]` (Shanghai Jiao Tong University), Yong-Lu Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Benchmark` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality`

本文设计并评估了一个新的交互式游戏基准（108款游戏、615个任务），通过改变游戏机制、目标和约束，在保持视觉和控制需求不变的情况下，直接测量大型语言模型在交互与适应方面的能力。 创新点在于：①配对干预设计，将原始任务与改动版本进行直接比较，消除对预训练知识的依赖；②提供诊断子集和多维性能指标，细粒度解析模型在物理、时序、记忆等方面的适应性；③结合人类参考和多模型对比，揭示当前模型与人类之间的差距。 使用了视觉观察+文本指令交互接口、游戏内适配器（物理参数、速度、目标修改）、多模型推理（GPT‑6 Astra、Claude Opus 5.5、Gemini 4 Argon、Qwen 3.8 Max、DeepSeek V4.1 Flash、GLM 5.3 Flash）、累计重试与反馈保持等技术。 数据集包括108款商业游戏（如《Zelda》《Factorio》等）构成的615个任务，任务分为常规与诊断子集；人类对同一任务的完成表现作为参考基准。 通过将模型的成功率、完成时间、进度等指标与人类参考比值归一化来比较；结果显示 GPT‑6 Astra 在大多数能力维度领先，但在对抗性适应、快速反应和长期记忆等方面仍远低于人类，其余模型表现相近。 局限性包括：受预训练曝光影响，难以完全避免熟悉策略的干扰；对物理参数变化和速度变化的鲁棒性不足；反馈恢复有限且对速度敏感；基准尚未覆盖所有交互细节，模型排名受执行框架影响。

---

## 765. Pollock Visual Algebra: Prime-Factor Drip Paintings with Homomorphic Composition and Geometric Resilience

**arXiv ID:** 2612.05811 | [PDF](https://arxiv.org/pdf/2612.05811v1)

**作者:** Leonardo Araújo `[一作]` `[通讯]` (Universidade Federal de São João del-Rei), Leonardo Araújo (Universidade Federal de São João del-Rei)

**关键词:** `Graphics` `Generation` `Image`

将整数的质因数分解映射到基于杰克逊·波洛克滴画的颜色轨迹，提出四种可视化编码方案，用于在图像上完整表示整数及其因子关系。 创新点在于将整数乘法的单子同态映射到连续像素衰减场（TMG）或托里双曲轨迹空间（TTS），实现精确的视觉同态和可逆因子恢复，同时提供可作为艺术作品的滴画视觉编码。 使用的技术包括基于 Mulberry32 PRNG 的确定性轨迹生成、HSV 色彩映射、贝塞尔曲线光栅化、复合像素衰减计算、傅里叶‑梅林注册、对数衰减线性回归以及 BCH 纠错。 主要数据集为整数集合 1≤n≤120（扩展到 10 000 或 500 用于验证）以及 1 000 次 Monte‑Carlo 随机 64/128 位二进制消息的合成数据，图像尺寸包含 100×100、512×512 等。 通过与传统可逆因子恢复方法比较，四种编码在 120 个整数上实现 100% RGB 唯一性和模板可逆恢复；TMG 在 8 位 RGB 下最大 1 LSB 误差；在单帆板码方案中，1 000 次试验 64 位消息恢复率达 99.7%，128 位使用 BCH(127,92) 后恢复率 99%，与传统 QR 码相比更侧重艺术性而非原始密度。 限制包括仅在有限域（≤120/10 000）验证、对几何失真、视角、光照、量化误差敏感、未验证实物打印与摄影、码长固定需预知 K、重叠导致 Gram 矩阵条件数上升，以及对高密度或非平面变换的支持不足。

---

## 766. MedDM-Bench: Multimodal Evaluation of Decision Models in Medicine

**arXiv ID:** 2612.05872 | [PDF](https://arxiv.org/pdf/2612.05872v1)

**作者:** Yunhao Bai `[一作]` (East China Normal University), Yan Wang `[通讯]` (East China Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data` `Electronic Health Records` `Benchmark`

构建 MedDM‑Bench 基准，系统评估单通道决策模型与生成式视觉语言模型在急诊与住院病例中结合胸片与电子病历的决策性能。 创新点在于：① 采用无泄漏时间窗口联结胸片与 EHR；② 提供概率校准、可变性分解、扰动实验等完整评估框架；③ 对比单通道模型与多模态 VLM 的速度、准确性与鲁棒性。 使用的技术包括：单通道决策模型（JEV‑1.14、JEV‑1.13、Microsoft‑Decision‑1）；多模态 VLM（GPT‑6.1‑sol、GLM‑5.3‑FlashX、Gemini‑3.5‑Flash、DeepSeek‑V4.1‑Flash、Lingshu‑32B、HuatuoGPT‑Vision‑34B）；Platt 与等距回归校准；概率变异分解（图像读取 vs. 下游模型）；灰影与报告冲突扰动；选择性错误检测（答复置信度 vs. 足够性）。 使用的数据集为：MIMIC‑IV、MIMIC‑IV‑ED、MIMIC‑IV‑Note 与 MIMIC‑CXR‑JPG 关联的 7,515 个急诊/住院记录、10,021 条任务记录，共 14 个诊断、风险与属性任务。 比较方法：直接推理与合成推理，测量查询延迟、AUROC、Brier、准确率、MAE 等指标；结果显示单通道模型延迟约 10 倍更快、原始 Brier 更低，但在校准后生成式 VLM 的风险排名更佳；图像读取对发现任务贡献显著，风险任务更受下游模型影响；在灰影与报告冲突输入下，两类模型均缺乏鲁棒性。 局限性：单中心、仅前景胸片、平衡风险类别、自动化标签、合成扰动；未覆盖多中心自然患病率、专家标注、CT 等多模态或前瞻临床试验。

---

## 767. Beyond Similarity: Rethinking Temporal Modeling for AI-Generated Video Detection

**arXiv ID:** 2612.05826 | [PDF](https://arxiv.org/pdf/2612.05826v1)

**作者:** Wei Shang `[一作]` (Singapore Management University), Shengfeng He `[通讯]` (Singapore Management University)

**关键词:** `Computer Vision and Pattern Recognition` `Convolutional Neural Network` `Optical Flow` `Video`

提出了视觉令牌循环（Visual Token Cycle）模型，通过对帧间视觉令牌的双向概率对应进行四种属性建模，实现AI生成视频检测。 创新点在于将相似度之外的对应结构（双向一致性、匹配熵、相似度、运动残差）联合建模，并在多时间步聚合，揭示生成视频中强匹配与不一致对应的对立关系。 采用MobileNetV3-Small提取视觉令牌，利用softmax对应概率，计算回路返回、传输熵、最佳匹配相似度和运动残差，并通过轻量MLP进行判别。 使用GenVideo、GenVideo-SN、AI-Artist等公开数据集进行训练与测试。 在GenVideo-SN、AI-Artist上与十余种基线相比，平均AUROC分别提升约4.9%和1.8%，并在降质、不同生成器、不同运动等条件下保持稳健。 主要限制包括字幕等后期覆盖内容干扰对应属性、7×7令牌网格可能忽略细粒度细节，以及未结合语义或多模态信息。

---

## 768. Prediction-to-Pathway Tracing: Explainable Pan-Cancer Classification and Biological Interpretation of Transcriptomic Profiles

**arXiv ID:** 2612.05830 | [PDF](https://arxiv.org/pdf/2612.05830v1)

**作者:** Keniel Peart `[一作]` (University of Southampton), Joanna Grundy `[通讯]` (University of Southampton)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Convolutional Neural Network` `Transformer` `Biomedical Data`

提出 Prediction‑to‑Pathway Tracing 框架，对 TCGA RNA‑seq 全转录组进行深度卷积‑注意力网络分类，并利用梯度归因、marker 选取、功能富集、表达匹配随机基因、模型随机化和特征扰动等多种对照方法，对模型的基因级解释进行系统评估。 创新点包括：① 将转录组分类、基因归因、类特异 marker、统计控制富集整合为一套完整评估流程；② 设计表达匹配随机基因和无训练网络等对照，揭示富集结果受表达丰度影响；③ 通过特征扰动验证解释的“可信度”，并评估不同归因方法、聚合规则、输入变换和模型配置对解释稳定性的影响。 技术方法：卷积+自注意力网络（4 通道 512 维 token）；梯度、积分梯度、saliency 等归因算法；基因‑路径富集（MSigDB C2 CGP）+ Benjamini–Hochberg 校正；表达匹配随机基因、无训练网络、模型随机化等对照；基于平均 logits 的特征扰动实验。 数据集：TCGA RNA‑seq FPKM（60 660 基因），33 种肿瘤类型（Task A）及 34 类（Task B 加正常样本）；MSigDB C2 CGP 3 384 组；GDC 频繁突变基因列表。 比较方法：将归因排名与均值表达、差异表达、无训练网络、表达匹配随机基因等排名在同等基因数下进行富集统计和扰动实验；网络在 Task A/Task B 的准确率分别为 93.1%/93.6%，与 PCA+线性 SVM/LogReg 基准相当。归因排名在扰动中对分类边际影响最大（k=10 时降幅 28.6/29.3 logits），表明更高的“可信度”，但富集结果并不能区分模型与表达匹配基因。 局限性：仅在 TCGA 内部评估，未验证跨批次或不同测序平台；样本拆分无法保证同一患者的训练/测试分离；归因仅衡量模型对基因的依赖而非因果作用；扰动方案可能将样本移出训练分布；CGP 组集重叠严重、关键词匹配规则粗糙；模型解释在不同随机初始化和训练策略下的稳定性差；该框架更适合生成假设而非直接临床诊断。

---

## 769. ADLIB: Agentic Motion Adaptation on Demand for Humanoid Loco-Manipulation with Improvised Behaviors

**arXiv ID:** 2612.05833 | [PDF](https://arxiv.org/pdf/2612.05833v1)

**作者:** Wontaek Kim `[一作]` (Georgia Institute of Technology), Sehoon Ha `[通讯]` (Georgia Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Multimodality`

提出一种在真实类人机器人上实现的“按需推理”控制框架，利用语言模型选择动作库中的动作，并用快速决策模型在运行时编辑动作以适配实时场景，仅在动作不再可编辑时才调用语言模型进行重新规划。 创新点在于：①将推理分为“何时推理”和“如何执行”，通过非生成式快速决策模型实时判断动作是否仍适配场景，实现“无声重编辑（silent re-editing）”；②在保持全身协同控制的前提下，仅通过编辑手臂关键点而不改写完整轨迹；③无需任务特定训练或离线调优，即可在多变场景下完成复杂的运动与操作。 使用的技术包括：语言模型（Claude Opus 5.5）作为任务层决策器；非生成式视觉‑语言模型（GPT‑6 Luna）作为快速决策器，输出每个可编辑动作的概率；手臂动作库（61个手臂、步行、爬行等预制动作）；RGB‑D 视觉感知（SAM 3分割器/深度渲染）和运动学逆解；基于控制点的动作编辑与实时重编辑；对任务进行先验预测（anticipation）以跟踪快速移动目标。 主要使用的“数据集”是自定义的仿真任务集（TR1–TR4、PL1–PL5、FA1–FA6），以及对应的真实机器人场景（Sprout 机器人上的五个任务）。这些任务不使用公开数据集，而是通过随机种子生成的场景、目标运动轨迹、障碍物位置等，评估系统在动态和复杂环境下的表现。 与两类现有 agentic 策略（HuGo——程序式写作；AgP——Agent‑in‑the‑loop）进行对比。实验设置包括冷启动（无经验积累）和热启动（先经历改进循环）两种情形。评估指标为：任务成功率（以 95% Wilson 置信区间报告）和完成时间。结果显示，本系统在 150 试验中达 80.7% 的成功率，显著高于 HuGo、AgP 的最高 36.7%，并且完成时间介于两者之间；在冷启动下，本系统与 HuGo 相当；在热启动下，本系统仍保持领先。 局限性包括：①相较于程序式写作，整体响应速度慢，尤其在需要多步规划的任务上时间较长；②动作库的有限性限制了可执行的运动类型，缺乏完整的全身运动覆盖；③快速决策模型每 250 ms 扫描一次，导致对极高速目标的跟踪受限（当前 5 cm/s 以内可靠，需预判提升至 15 cm/s）；④系统仍依赖外部语言模型推理，若推理出现误判或延时，整体性能会受到显著影响。

---

## 770. RSInfer: Re-architecting LLM Serving Engines for Fast, Safe, and Accountable Self-Improvement

**arXiv ID:** 2612.05815 | [PDF](https://arxiv.org/pdf/2612.05815v1)

**作者:** Tianyuan Wu `[一作]`, Wei Wang `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Safty and Privacy` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Sequential` `Benchmark`

提出了 RSInfer，一种支持在多 GPU 上快速、安全、可审计地进行递归自我改进（RSI）的 LLM 推理服务引擎。 创新点包括：① 微内核将持久 GPU 状态与可热重载逻辑单元解耦；② 将 GPU 绑定显式化为可检查的契约，采用 epoch 对齐的多卡事务完成更新；③ 通过状态身份哈希和异步冷启动验证实现可追溯且无残留的版本回滚；④ 结合 TLA+ 事务验证与自动化回放测试，保证在多卡环境下的安全与一致性。 核心技术包括：Python/C++ 微内核、声明式单元清单、GPU 绑定分类（live/by‑address/by‑value）、两阶段提交（2PC）+ 立即恢复、CUDA 图捕获与回放检查、异步冷启动验证器、TLA+ 事务模型、POSIX 共享内存 IPC、以及基于 Torch/CUDA 的重加载与内存回收机制。 评测使用了三大 LLM：Qwen3.8‑27B（1 GPU）、DeepSeek‑V4.1‑Flash‑1017（4 GPU，1.0 T）和 MiMo‑V2.6（4 GPU，1.0 T）。数据集主要为 AgentX 大规模交互式推理轨迹（256K、131K、100K）以及统一 1.0 T MoE 流量。 与 SGLang、DeepInfer、vLLM 等基准进行对比，RSInfer 在 4–12 h 自主 RSI 过程中相对基准提升：未见 AgentX 流量吞吐率提升 19–32%，以及在 1.0 T MoE 并发推理中峰值吞吐率提升 1.74×；单 GPU 更新速度比 warm restart 高 32–99 倍，4‑GPU 图重载平均 5.18 s，极大降低了 RSI 周期。 局限性包括：仅支持单机多卡部署，无法直接扩展到多节点或分布式集群；更新需在 r0–r1 级别可无请求停顿，其他级别仍需暂停或重启；对攻击性或越界 GPU 写入的代码无法完全防护；依赖冷启动验证器需额外 GPU 资源，且在极端 OOM 场景下仍可能触发回滚失败。

---

## 771. Words or Contexts? What Word-Level Labels Built from Surprisal Trajectories Measure

**arXiv ID:** 2612.05791 | [PDF](https://arxiv.org/pdf/2612.05791v1)

**作者:** Nazanin Shafiabadi `[一作]`, Guillaume Wisniewski `[通讯]`

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文系统评估语言模型在词级预期曲线（surprisal trajectory）上得到的词级标签的可靠性，先通过ICC量化词与上下文对摘要统计的贡献，再将惊讶度拆解为词项(-log p_t(w))和上下文项（PMI_t(w,c)）两部分，检验两者对曲线斜率和最终水平的影响，并在已发布的测试基准上验证基于正负上下文的类别标签随抽样随机性的变化。 提出用ICC与Spearman‑Brown公式评估词级摘要的信度，并通过惊讶度分解阐明词项与上下文项在学习曲线中的真正作用；进一步证明已有类别标签大多由上下文采样和mask抽取噪声驱动，提出三项报告规范（报告信度、分离两项、固定抽样）。 采用一阶随机效应模型、ICC计算、Spearman‑Brown修正、PMI分解、负/正上下文对比实验，以及对不同词频层的分层抽样。 以WikiText‑103测试集中的词汇表为词库，利用MultiBERT训练过程中的多轮checkpoint，以及公开的测试基准（testbed）词级惊讶度文件和对应的评估代码。 通过计算词项和上下文项的斜率相关系数、ICC以及抽样稳定性（多次mask抽样比较），发现词项对斜率贡献极低（r<0.2），上下文项主导；类别标签在不同抽样下重叠率仅约30%，表明标签对词本身信息的体现有限。 研究受限于上下文采样稀疏、词项估计方法的偏差、未对所有相关工作进行独立验证，且结果高度依赖具体的模型与数据集配置。

---

## 772. Lens-MoRE: Unified Image Generation and Editing with Sparse-to-Dense Post-Training

**arXiv ID:** 2612.05807 | [PDF](https://arxiv.org/pdf/2612.05807v1)

**作者:** Qinhong Yang `[一作]` (University of Science and Technology of China), Nenghai Yu `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Mixture of Experts` `Diffusion model` `Vision Language Model` `Image` `Text`

提出了 Lens-MoRE，一种统一的后训练框架，通过联合稀疏专家学习与稠密蒸馏，实现文本到图像生成和基于指令的图像编辑在同一模型中的高效协同。 创新点包括：① 在稀疏专家中引入条件感知路由，让共享与私有专家根据输入自适应组合；② 将联合训练得到的稀疏专家作为教师，采用基于参考的速度外推进行有条件的 on-policy 蒸馏；③ 在后训练阶段既保留任务间知识共享，又避免交叉任务冲突，最终得到无专家路由的单一稠密模型。 技术主要包括：Mixture-of-Experts Negative-aware Fine‑Tuning (MoE‑NFT)；MoE-guided On‑Policy Distillation (MoRE‑OPD)；Diffusion Transformer（MMDiT）架构；LoRA 参数适配；统一 rubric‑based reward；参考（base‑referenced）速度外推。 使用 Lens‑Edit‑200M（约 203M 条编辑对，来自 29 源）以及 T2I 训练集（约 12k 词条），并在 ImgEdit‑Bench、GEdit‑Bench、GenEval、CVTG‑2K、LongText‑Bench、OneIG‑Bench 等六个公开基准上评估。 与 Dense DiffusionNFT、MapReduce LoRA、Flow‑OPD、DiffusionOPD、DanceOPD 等多任务 RL 或 OPD 对比，Lens‑MoRE 在 ImgEdit、GEdit‑EN、GenEval、CVTG、LongText、OneIG‑EN 六大指标上均达到或超过最优，对比基线的平均提升约 5%–10%。 局限性包括：① 仍需额外训练成本（稀疏专家 + 蒸馏两阶段）；② 目前仅验证在 4B 参数规模下的效果，未测试更大模型或更细粒度编辑任务；③ 依赖统一 rubric‑based reward 的 LLM 生成，可能受限于提示质量。

---

## 773. Learning Task Completion: Unified Training for VLA and Egocentric Video

**arXiv ID:** 2612.05789 | [PDF](https://arxiv.org/pdf/2612.05789v1)

**作者:** Binjie Zhang `[一作]` (National University of Singapore), Mike Zheng Shou `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Anomaly Detection` `Transformer` `Recurrent Neural Network` `Vision-Language-Action Model` `Video` `Sequential`

提出了统一的训练框架（Action Alignment + Event Supervision + Event‑Segmented Memory），解决机器人控制与第一人称视频错误检测中的视觉进度别名问题，提升完成率与错误定位； 创新点在于利用已验证的完成事件对停止动作与进度计数进行显式监督，设计轻量训练仅使用的 Event Probe 以及多假设事件段落记忆，实现训练时进度监督而部署时零额外参数； 使用VLA模型与多种记忆结构（PREM、GRU、因果注意力），结合Event Probe线性回归、事件监督损失、多假设段落记忆与预测性危险先验，并引入终止对齐与时间切片； 在LIBERO‑Mem（10 机器人任务）、CaptainCook4D 与 HoloAssist（第一人称视频错误检测）数据集上评估，并使用预训练的DINOv2、V‑JEPAs视觉编码器； 与匹配预算的RL、RWR、显式状态基线以及2024‑2026年公开的在线错误检测方法比较，机器人控制在四种记忆后端提升15–23 pp成功率，过度执行率下降60–90%；视频错误检测AUROC提升2–6 pp，最终在CaptainCook4D和HoloAssist上排名第一； 仍依赖手工标注完成事件，当前仅监督标量计数，对多槽/可逆流程细粒度控制有限，对低级抓取错误的直接优化不足，未来可结合弱监督完成点和更强低级控制。

---

## 774. Cosmos as a Few-Shot Robot Learner

**arXiv ID:** 2612.05803 | [PDF](https://arxiv.org/pdf/2612.05803v1)

**作者:** Zhuoyang Chen `[一作]` (University of Hong Kong), Andrew F. Luo `[通讯]` (University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Transformer` `World Model` `Supervised Fine-Tuning` `Video` `Benchmark`

对冻结的 Cosmos3-Nano-16B 预训练世界模型进行特征提取，并仅训练轻量级行为克隆头，在 5、10、25 次演示下实现机器人控制。 探索特征读取位置、去噪阶段以及机器人状态条件对控制效果的影响，证明早期层和早期去噪特征更有利于少样本控制。 采用冻结的预训练模型、层级平均池化、两步前馈 MLP 头、行为克隆训练（MSE+Adam）以及与 R3M 等基线的对比评估。 使用 MetaWorld、Franka Kitchen、Adroit 三个机器人基准任务，共 10 个子任务。 与 R3M、ResNet-50、DINOv2/3、TIPSv2 以及仅使用本体感知的基线对比；在 5 次演示时 Cosmos 的成功率与 R3M 相当，但在 10/25 次演示时略逊一筹。 主要限制包括对动作特征在更多演示下性能下降、计算成本相对较高，以及仅在特定任务上对状态条件的收益不一致。

---

## 775. The Erasure Index: Your Model Still Remembers What It Unlearned

**arXiv ID:** 2612.05870 | [PDF](https://arxiv.org/pdf/2612.05870v1)

**作者:** Anna Borisiuk `[一作]` (AIRI), Elena Tutubalina `[通讯]` (AIRI)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

研究并评估了多种机器无学习方法在开放权重语言模型中的效果，提出 Erasure Index（EI）来区分知识是被真正删除还是仅被隐藏，并在多模型、多方法、多数据集上系统性进行实验。 创新点在于：①引入 EI，通过比较重学成本与新学成本来判定知识是否被删除；②在多模型（4B-8B）、多方法（RMU、WGA、GradDiff 等）和多数据集（TOFU、RWKU、DUET）上进行大规模审计，揭示目前无学习方法往往只能隐藏而非删除知识；③提出一套五条评估规则与实践指南。 主要技术包括：LoRA 适配器重学习、教师强制概率评估、激活层恢复与重叠分析、held‑out transfer、子空间移除、基于生成质量的审计、多重种子训练与评估、对比 oracle 与新学集的步骤计数。 使用的数据集包括：TOFU（合成问答）、RWKU（真实知识）、DUET（稀有与常见实体），并构建 oracle 训练集以供基准对比。 方法比较：在 Llama‑3.1 8B、Qwen‑2.5 7B、Gemma‑3 4B 三个模型上，分别对 6 种主流无学习方法和 3 种额外方法进行三种种子训练。结果显示：无配置达成真正 erasure；15/24 仅隐藏；多数方法因不稳定、优化器发散或模型损伤导致高 EI；不同方法在 EI 低/高、训练稳定性、保留质量等指标上呈现显著差异。 限制：仅在开放权重 4B–8B 模型与事实问答任务上测试；未覆盖能力无学习、可视化记忆等；RWKU 与 DUET 缺乏 oracle，导致只能判定为隐藏而非删除；只对单个种子进行 held‑out transfer 评估；评价工具对某些伪造答案的检测不够完善。

---

## 776. Using Decision Trees and Neural Networks to assess risk factors towards mediation of IP-related disputes

**arXiv ID:** 2612.05852 | [PDF](https://arxiv.org/pdf/2612.05852v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 777. Big Data Architecture for Large Organizations:Incorporating Generative AI and Agentic AI

**arXiv ID:** 2612.05877 | [PDF](https://arxiv.org/pdf/2612.05877v1)

**作者:** Fathima Nuzla Ismail `[一作]` (Tulane University), Abira Sengupta `[通讯]` (University of Otago)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Agentic AI` `Large Language Model` `Tabular`

本文设计并验证了一套面向大型组织的全栈大数据架构，整合了生成式 AI、代理 AI、数据契约、统一的 MLOps/LLMOps、AI 网关等关键组件，并在 Google Cloud、AWS 与 Azure 上实现、量化成本与性能。 创新点在于将 Agentic AI 层（包括 MCP 工具注册、Agent 内存、HITL 与审计链路）纳入主架构，并通过模型路由、提示缓存与存储分层显著降低成本，同时提出可复现的评估模型与治理 KPI。 技术栈涵盖 Apache Kafka/Kinesis/ Pub/Sub、数据湖/数据网格、Vector 数据库、LLMOps/MLOps 平台、AI Gateway、MCP、Agent Orchestrator、HITL、监控与治理工具（Dataplex、Glue、Purview、Bedrock、Azure API Management 等）。 采用合成参考工作负载（5 PB 分层数据湖、每日 50 TB 入口、100 k 代理任务、100 万 RAG 查询）以及公开云价格列表作为成本基准。 通过 ATAM/CBAM 场景评估与成本/延迟/治理 KPI 计分，模型路由+缓存可使每月成本降低约 48–59%，存储分层降低 70%；E2E 延迟在成本优化模型为 4.5–5.2 s，代理工作流 48–73 s，治理 KPI 在各云提供商均能满足设定目标。 局限性包括：成本基于列表价且未考虑折扣、未测量真实质量与控制效果、模型路由质量阈值未验证、延迟假设为串行、仅使用合成负载、云服务快速演进导致评分不稳定，以及未部署真实系统进行性能验证。

---

## 778. Beyond Motion Execution: Benchmarking Embodied Agents on Wet-Lab Operations and Procedures

**arXiv ID:** 2612.05836 | [PDF](https://arxiv.org/pdf/2612.05836v1)

**作者:** Xing Gao `[一作]`, Chunhua Shen `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Vision-Language-Action Model` `Reinforcement Learning` `World Model` `Text` `Multimodality` `Sequential` `Benchmark`

提出了20任务双臂湿实验室基准WET-OP Bench，评估代理在液体传输、仪器反馈与化学反应等动态实验状态下的执行能力。 创新点在于将实验状态与动作耦合、使用可复用的交互图、引入任务级阶段评分与视觉反馈消融，以全面诊断模型在实验操作中的成功与失败。 使用基于Lab2Sim的资产编译管道、可重用的OmniGraph交互图、强化学习的视觉语言动作（VLA）与世界动作模型，并在模拟环境中进行多任务训练与评估。 采用InternRobotics/WETOP-Bench-Train数据集，包含14个已演示任务与6个零样本任务，并对每个任务生成配置、背景与指令变体。 通过任务成功率、阶段评分以及视觉反馈消融进行比较，InternW0-Δ模型在所有20任务中实现约24.2%成功率与47.1分阶段评分，优于其他模型，但零样本任务成功率低于1%。 局限在于模型对长序列与高精度要求的任务表现不佳，跨任务零样本泛化不足，对实验状态的精确控制和视觉反馈的利用仍有限。

---

## 779. A Traceable, Machine-Checkable RACI Matrix for the Lifecycle of Predictive, Generative and Agentic AI Systems

**arXiv ID:** 2612.05774 | [PDF](https://arxiv.org/pdf/2612.05774v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 780. Quantity-Aware Planning and Grasping for Efficient Multi-Food Packing

**arXiv ID:** 2612.05857 | [PDF](https://arxiv.org/pdf/2612.05857v1)

**作者:** Prashant Kumar `[一作]` (University of Osaka), Kensuke Harada `[通讯]` (University of Osaka)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Image` `Agriculture Related`

研究提出一种基于量化需求的多物体拾取框架，用于自动化食品包装，结合感知、聚类评估、抓取可行性评分、分区规划和闭环纠正，实现了对炸鸡块等不规则食品的批量装箱。 创新点在于：①结合目标数量约束的全局规划；②执行感知的集群排名；③分区规划以生成最优拾取序列；④置放后动态校正与重规划。 技术包括深度相机感知+实例分割、几何与抓取评分、分区规划算法、闭环纠正重规划。 使用自建的 karaage 俯视深度图数据集，包含三种箱体尺寸（100×100、120×120、150×150）对应的目标数量3、5、7。 与单物体拾取基线及消融实验比较，成功率90–100%，平均执行动作比单抓取少约47%，任务时间缩短58%，并在多种指标（误差、包装效率）上均优于基线。 局限性：仅验证单种食品，受限于固定并行爪抓取器；对深度图噪声、分割误差敏感；未处理多种食品混合包装。

---

## 781. VALAA: Learning When to Trust Annotations in LLM-based Active Learning for Information Extraction

**arXiv ID:** 2612.05780 | [PDF](https://arxiv.org/pdf/2612.05780v1)

**作者:** Salim Abdou Daoura `[一作]` (Université Paris-Saclay), Olivier Ferret `[通讯]` (Université Paris-Saclay)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text`

提出VALAA框架，用可学习的验证器筛选LLM生成的注释，减少噪声，提升主动学习性能。 首次将监督的验证器与LLM注释结合，针对不同噪声类型进行学习，并一次性初始化。 基于DeBERTa编码器的CLS+Span‑Label交互表示、二分类阈值、Entropy采样等技术。 CoNLL03、OntoNotes、ACE05、MEE_EN四个信息抽取数据集。 与prompting、few‑shot distil、llm in the loop、llmaaa等基线比较，VALAA平均提升约2.1 F1，最高可达4点。 假设LLM错误模式不随迭代变化，且依赖大模型与算力，难以在低资源环境快速部署。

---

## 782. Who Checks the Model Checkers: Hardened Testing of TLA+ Tools

**arXiv ID:** 2612.06013 | [PDF](https://arxiv.org/pdf/2612.06013v1)

**作者:** Igor Konnov `[一作]` `[通讯]` (Independent Researcher), Igor Konnov (Independent Researcher)

**关键词:** `Software Engineering` `Computational Efficiency` `Large Language Model` `Text`

开发了 FuzzTLA 框架，用于对 TLC 与 Apalache 这两大 TLA+ 模型检查器进行系统化、硬化测试。 创新点在于将属性驱动测试、变异测试、形变测试（metamorphic）和基于图的测试等多种技术融合，利用中间表示（IR）实现可重现、可扩展的生成与变异，并引入 LLM 辅助的错误发现与分类，显著提升了对复杂语法与语义错误的覆盖率。 使用的技术包括：Apalache IR 的结构化生成器、字节级变异器、形变变换规则库、外部图形可达性 oracle、差分测试与聚合器、以及基于 Claude/CodeX/Kimi 等大模型的自动 triage 脚本。 数据集主要由 FuzzTLA 自动生成的约 2000 万份 TLA+ 模块组成，覆盖变量、算子、Invariant、Temporal 等多层结构；此外还使用了现有的 Manyan、SANY 解析器、TLAPS 等工具产生的错误库作为已知缺陷的过滤与回归测试。 通过与 TLC 单核、复核、多核版本、Apalache、Manyan 等多种配置进行对比实验，测量了总耗时、错误发现数、误报/漏报率。实验结果表明，FuzzTLA 在 90 多场测试中共发现 110 条问题，覆盖了已知缺陷并挖掘了多项新缺陷，性能表现受限于检查器本身的执行速度，整体耗时以数百至数千小时计。 主要限制包括：依赖 Apalache IR 只能处理单一扁平化模块；Apalache 对 Temporal 的支持仍不完整；基于图的测试仅验证可达性，未覆盖完整的 Temporal 性能；并且模型检查器运行慢导致变异传播速度受限。

---

## 783. RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably

**arXiv ID:** 2612.06002 | [PDF](https://arxiv.org/pdf/2612.06002v1)

**作者:** Wenhao Lu `[一作]` (University of Hamburg), Stefan Wermter `[通讯]` (University of Hamburg)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Reinforcement Learning` `Agentic AI` `Text` `Image` `Multimodality`

本文建立了一套多维度的推理轨迹可靠性评估框架，系统性地在多轮交互式RLVR训练的语言/视觉语言代理上评估并分析了其推理轨迹与任务表现之间的关系。 创新点在于将推理轨迹可靠性拆分为观测关联、行动一致、时间一致三条维度，针对多轮交互场景进行细粒度的可靠性评估，并揭示RLVR训练中任务表现提升与轨迹可靠性提升不必同步，提出对后续监督与可靠性提升的思路。 技术上采用PPO RLVR训练结合ReflAct框架，利用人类验证的二元判定者对每一回合轨迹进行打分，并统计内部特征（熵、注意力分配）与可靠性之间的相关性；分析方法包括Pearson、Spearman及长度控制后的部分相关。 使用的数据集包括四个多轮交互任务：文本域的ALFWorld与ScienceWorld，视觉域的Navigation（3D embodied）与Sokoban（2D grid）；模型为Qwen2.5-3B/7B-Instruct LLM和Qwen2.5-VL-3B-Instruct VLM。 通过对检查点平均的任务成功率/累计奖励与轨迹可靠性进行Pearson相关分析，并对单一检查点内的轨迹进行Spearman相关（并控制长度）进行比较，结果显示检查点平均上任务表现与可靠性正相关，但单一检查点内相关弱且不稳定；可靠性在后续轮次显著下降。 局限性包括：评估仅关注轨迹的可观测可靠性，未验证模型内部推理的真实性；二元评分可能忽视细节与严重错误；实验仅覆盖单一模型族和规模，缺乏种子级方差评估；关联分析为诊断性而非因果性，奖励塑形可能导致表面匹配问题。

---

## 784. ABot-World-0.5: Reliable Physical Intelligence via Scaling

**arXiv ID:** 2612.05986 | [PDF](https://arxiv.org/pdf/2612.05986v1)

**作者:** Fan Jiang `[一作]`, Ning Guo `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Diffusion model` `Ordinary Differential Equation` `Video` `Audio` `Multimodality` `Physics Related`

构建并评估了 ABot-World-0.5 两个交互式世界模型（Iris-5B 和 Halo-30B），通过 Chain of Causation 确保物理一致性，支持实时语言驱动的视听生成。 创新点包括：① 结合 PhysTracer、EventAlign 和 physics-guided RSI 的全流程数据与训练闭环；② 将单模态 Diffusion Transformer 扩展为统一视频-音频生成器 Halo；③ 引入少步因果学生、FantasyDecoder 以及 FantasyEvo 以实现低延迟的同步视听流。 核心技术：Diffusion Transformer（DiT）+ AdaLN、VAE、ODE distillation、LongForcing、FantasyDecoder、FantasyEvo、EventAlign、PhysTracer、RSI、交互式控制编码。 使用了 1.2 M 条覆盖多种物理事件（碰撞、重力、NPC 接触、表面交互、长期记忆）的混合数据集，来源包括真实机器人、网络视频、仿真、合成和游戏记录，统一通过 PhysTracer 进行标注与筛选。 通过 319 条物理基准案例（5 个维度）和 158 条 WBench Navigation 场景进行评估；Halo-30B 在物理分数 84.8、WBench Average 84.8、Physical 74.2 等指标均领先于其他公开模型，显示出显著的物理可靠性和交互一致性。 局限性：① 仍需提升 NPC 接触与长期记忆等复杂多代理动态；② 真实时推理的输入到输出延迟和累计错误尚未完全消除；③ 对持久状态的表示仍依赖隐式记忆，缺乏显式物理状态；④ 数据扩充与 RSI 循环的自动化程度有限，需进一步自动化稀有交互收集与评估。

---

## 785. Towards Formalizing the Semantics of Lifting Argument Frames When Evaluating Remora Expressions

**arXiv ID:** 2612.05775 | [PDF](https://arxiv.org/pdf/2612.05775v1)

**作者:** Ruben Gamboa `[一作]` `[通讯]` (Kestrel Institute), Ruben Gamboa (Kestrel Institute)

**关键词:** `Logic in Computer Science`

本文提出了一套方法论，用以推理Remora语言的程序行为，重点研究其提升（lifting）语义，并通过ACL2实现验证该方法的正确性。 创新点在于将Remora的高度多维、升维运算通过ACL2证明框架抽象为简单的β‑约简语义，利用一系列“glue”定理把解释器步骤连接，实现在ACL2中对Remora算子行为的形式化验证。 采用ACL2证明助手、函数式编程（currying、lifting）、多维数组形状推理与形状前缀匹配理论。 未使用具体数据集；文中仅举例Darknet卷积网络作为应用背景。 本文未进行性能比较；主要以理论证明为主，未给出实验或数值评估。 局限性在于仅覆盖原生算子（加、乘等）和简化的二元运算，未支持用户自定义函数、显式currying以及更复杂的形状匹配；并且依赖ACL2实现的“金标准”，增加了证明难度。

---

## 786. Beyond Joint Generation: Learning Visual--Action Consistency in World Action Models for Cross-Embodiment Navigation

**arXiv ID:** 2612.05977 | [PDF](https://arxiv.org/pdf/2612.05977v1)

**作者:** Yingnan Guo `[一作]` (Zhejiang University), Mu Xu `[通讯]` (AMAP, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Diffusion model` `Vision-Language-Action Model` `World Model` `Reinforcement Learning` `Multimodality`

提出了 NaviX-WAM，利用联合生成视觉未来和动作并通过内在一致性训练提高导航表现。 创新点在于定义并量化视觉-动作一致性缺口 (VACG)，以及通过 TCAC 预训练与 VISTA 强化后训练来显式学习视觉与动作的统一转换。 使用扩散模型的交错潜在表示、跨模锚点条件 (TCAC)、强化学习对齐 (VISTA)、以及文本条件导航接口。 在 CityWalker、OpenFly 及 nuScenes 三大多模导航数据集上进行实验。 与多种基线对比，NaviX-WAM 在 CityWalker 的 MAOE 下降至 9.3°，在 OpenFly 未见集成功率提升至 64.3% 并 SPL 52.4%，在 nuScenes 的 L2 和碰撞率均接近或优于前沿方法。 主要限制是对大规模算力与预训练 VAE/扩散模型的依赖，且在极端场景或极度不确定的任务中仍可能出现视觉-动作不匹配。

---

## 787. Tracing Perceptual Transfer in Vision-Language Models via Model Merging

**arXiv ID:** 2612.05958 | [PDF](https://arxiv.org/pdf/2612.05958v1)

**作者:** Jiashu Li `[一作]` (Wenzhou-Kean University), Zhiqiang Gao `[通讯]` (Wenzhou-Kean University)

**关键词:** `Machine Learning` `Transformer` `Vision Language Model` `Image` `Multimodality`

本文通过在Vision‑Language模型的视觉编码器上进行无梯度的模型合并（perception‑side merging），将几何知识注入视觉感知模块，探究其在层级上的传递与影响； 创新点在于①仅在视觉侧进行知识注入，保持语言模型不变，从而精确定位感知知识的层级分布；②结合层级探测（层级线性可解性与层替换）展示感知知识在中间层最为集中；③提供了一种基于任务向量的轻量级、训练无关的感知改进方法； 使用任务向量线性合并（task arithmetic）进行模型融合，配合层级探测、层替换实验； 利用四个几何数据集（PGPS9K、Geo3K、UniGeo、PGDP5K）构建任务向量；在MathVista、MathVerse、MMStar、DynaMath、MathVision等视觉数学基准上评估； 与基线模型比较，融合后在多种视觉数学基准上实现显著提升，尤其在视觉依赖子集（Vision‑Dominant/Only）提升幅度大；层替换实验表明中间层贡献最大； 局限包括：仅在几何感知上验证，未探究其他视觉知识迁移的层级特征；依赖任务向量线性合并，可能受向量稀疏性与冲突影响；实验中部分数据可能与基准重叠，需要进一步消除泄露风险。

---

## 788. Multitask Contracts: Realizing the Value of Bundling

**arXiv ID:** 2612.06008 | [PDF](https://arxiv.org/pdf/2612.06008v1)

**作者:** Eden Saig `[一作]` (California Institute of Technology), Yael Tolkowsky `[通讯]` (Tel Aviv University)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文从算法视角对多任务委托的主-代理问题进行研究，探讨在二进制努力与结果的经典模型中，捆绑所有任务的合同（bundle contract）相较于单独合同（separable contract）所带来的收益与计算复杂性。 创新点包括：①引入价格分离（price of separation）衡量捆绑合同的潜在收益，并证明在独立任务下该比值可达线性，非独立或预算约束下可无界；②提出多变量单调似然比性质（MMLRP）作为多任务合同的关键结构，首次将单调似然比扩展到部分有序空间；③在多任务背景下，系统性刻画不同目标（Min‑Pay、Min‑Budget、Budgeted Min‑Pay）下的可解性边界，给出多种多项式/近似算法与匹配的硬性下界；④通过全局最优合同形式（all‑or‑nothing、阈值、向量阈值）简化合同空间，并在不同依赖结构下实现高效求解。 主要技术手段包括：结构化合同形式推导、MMLRP 的概率与激励约束化简、组合优化（子/超模函数、子模最小化、最大化的最优响应搜索）、隐藏集合隐私与信息论下界构造、近似方案的阈值剪裁与缩放、以及对预算约束下的线性规划与二分/三分搜索。 文章并未使用真实数据集，而是以理论模型为基础，采用符号化的任务集合、成本与成功概率参数，构造满足不同依赖关系（独立、MMLRP、最强指标、任意）的实例来演示算法与下界。 在可解性实验中，作者给出多项式时间算法（如O(n log n)或O(log n)查询）解决独立或满足MMLRP的任务；对于非独立或异质任务，则提供常数因子近似或对数级近似；在NP-hard案例中，证明无法在多项式时间内获得任何常数近似。整体性能上，算法在最优或近似解上与理论下界匹配。 局限性包括：①模型仅考虑二进制努力与结果，未涵盖连续努力或多级结果；②依赖结构被简化为几类（独立、MMLRP、最强指标、任意），实际问题可能更复杂；③在某些非独立情形下价格分离可能无限大，说明捆绑策略在现实中的可行性受限；④算法依赖对概率分布的查询，若分布未知或估计误差大，实用性受限。

---

## 789. True Random Numbers as a Free By-Product of Routine DNA Sequencing

**arXiv ID:** 2612.06012 | [PDF](https://arxiv.org/pdf/2612.06012v1)

**作者:** Puru Sharma `[一作]` (National University of Singapore), Djordje Jevdjic `[通讯]` (University of Belgrade)

**关键词:** `Information Theory` `Safty and Privacy` `Biomedical Data`

本文利用常规高通量DNA测序过程中分子位置的空间/时间随机性，构造出可直接从测序数据中提取的真正随机数生成器。 创新点在于：①不依赖序列内容，而是利用分子随机混合导致的观测顺序作为随机源；②提出了物理模型与最小熵上界，证明在一定假设下可获得信息论安全的随机数；③针对不同测序平台（Illumina、PacBio、ONT）分别设计单例与多集合提取器，并通过半比特构造实现实时低延迟生成。 核心技术包括Lehmer码编码与混合基数变换、混合基数 rejection 采样、单对半比特检测、基于测序平台的多集合与单例生成器、统计随机性检验（NIST SP 800‑22、DieHarder）、留存哈希（Toeplitz）随机数提取器。 使用的公开数据集有：Illumina iSeq100 随机合成库（Microsynth 2）、DNA 存储库（Organick 等）、PacBio Revio HiFi、Oxford Nanopore PromethION、以及人类基因组 HG002 的全基因组测序（NovaSeq X、NovaSeq 6000）等。 通过 NIST SP 800‑22、DieHarder 等标准随机性测试验证输出随机性；在短读测序中，随机比特产出可超过同一测序运行重建的基因组信息量；在 Illumina、PacBio 与 ONT 平台分别获得约 0.1–0.5 比特/条读的产率；相较于基于序列内容的随机提取，基于排序的提取在产率和抗偏差方面更具优势。 局限性包括：需要充分混合以保证位置随机性；模型假设质量是唯一影响分子放置的物理属性，实际可能存在其他偏差；对测序设备的特定几何和时间序列依赖，导致在不同平台上的可重复性和可扩展性受限；在长读平台随机比特产出低，且对物理模型误差敏感；此外，安全使用需在终端保护测序元数据（流动槽位置、时间戳等）。

---

## 790. Testing a Safety-Critical Matching Component of an LLM-Based Simulated Patient: Blind Test Sets, Overfitted Cut-offs and a Cascade

**arXiv ID:** 2612.05991 | [PDF](https://arxiv.org/pdf/2612.05991v1)

**作者:** Faaz Khan Mohammad `[一作]` (Dr Vishwanath Karad MIT World Peace University), Sanket Salvi `[通讯]` (Dr Vishwanath Karad MIT World Peace University)

**关键词:** `Software Engineering` `Classification` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

研究了一种基于语言模型的模拟精神病患者（Rapport）中的匹配组件，评估其在识别风险问题（如自杀意念、计划、手段等）方面的性能并提出改进方案。 提出了“盲测试集”构造方法——由不接触代码的写手根据记忆意义撰写问题并分为调优集与测试集；引入多种判定策略（关键词+小型句向量+阈值）并使用“清晰提问”头部提升安全性；同时对比零射击语言模型与传统检索方法。 使用的技术包括：关键词标签、MiniLM/BGE/ e5/ gte 等小型句向量模型、BM25检索、手写探针、阈值裁剪、零射击 Gemma 4 E4B 语言模型、Cascade 方案、Bootstrap 区间估计、lattice 评估工具。 数据集为 512 条医生问题（分为硬/软、风险/非风险），以及两套由 Qwen3.5-4B 与 Gemma 4 E2B 生成的测试集（包含 Hinglish 混合语言）。 比较方法包括仅关键词、BM25、五种小型编码器、混合匹配器（关键词+句向量+阈值）以及零射击语言模型与其 Cascade。性能上：混合匹配器在测试集上的风险召回率约 73% 但误匹配 15%；零射击模型在同一数据上风险召回率 94.8% 误匹配 4.8%，且在新写手生成的测试集上风险召回率超过 87%；编码器与 BM25 的召回率介于 55–78%，误匹配 10–20%。 局限性包括：盲写手生成的测试集可能过度夸大匹配器性能；阈值调优容易过拟合导致迁移性差；零射击模型的推理成本高、对 GPU 资源竞争；未涉及真实学生或临床医生的提问；数据仅覆盖英语和 Hinglish，缺乏多语种评估。

---

## 791. DFAs with Exponential Width

**arXiv ID:** 2612.05989 | [PDF](https://arxiv.org/pdf/2612.05989v1)

**作者:** Daniel Alexander Spenner `[一作]` `[通讯]` (TU Dortmund University), Daniel Alexander Spenner (TU Dortmund University)

**关键词:** `Formal Languages and Automata Theory`

研究 DFA 的可分解性，提出宽度定义，并证明存在宽度指数增长的 DFA。 首次给出指数宽度的下界，打破了长期以来关于宽度多项式上界的猜想；并给出有限语言宽度的多项式上界及线性下界。 利用最小线性安全 DFA 的结构、最大访问词、泵理论和构造性证明。 未使用数据集，完全为理论分析。 通过对比已知的指数上界和新证明的多项式上界，展示理论复杂度改进；无实验性能指标。 对一般 DFA 的宽度上界仍未知，仅对特定子类给出多项式/线性界；仍需研究更实际的可分解准则。

---

## 792. RADIANT: Unpaired 3D MRI Supervision for X-Ray Representation Learning

**arXiv ID:** 2612.05990 | [PDF](https://arxiv.org/pdf/2612.05990v1)

**作者:** Anna Curto-Vilalta `[一作]` (Technical University of Munich), Florian Hinterwimmer `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Classification` `Segmentation` `Object Detection` `Convolutional Neural Network` `Transformer` `Contrastive Learning` `Supervised Fine-Tuning` `Image` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

利用未配对的3D MRI对2D X光编码器进行跨模态预训练，最终得到的X光编码器在多个下游任务上保持冻结即可使用。 创新点包括：①在无患者级配对的条件下，用粗糙的解剖类别实现弱对应；②引入可学习的多深度投影桥将3D特征转换为多张2D投影；③使用多实例对比学习和原型质心对齐实现跨模态对齐，避免单一匹配；④证明仅用MRI在预训练阶段就能提升X光表示，且可与大型预训练模型（如DINOv3）进一步融合。 采用SwAV自监督预训练、3D ResNet-34 + 2D ResNet-50/ViT-B、注意力投影桥、MIL对比损失、原型质心对齐、热力图多样性正则化等技术。 预训练数据：95,428幅肌骨X光和43,924份MRI体积，按8个解剖类别划分；下游评估使用7个任务（骨瘤恶性预测、骨折检测/计数、KL分级、骨龄回归、骨瘤/骨折分割）来自四个公开/内部数据集。 与X光单模态的SwAV、DINOv2、DINOv3以及多种公开预训练模型（ImageNet ResNet, RadImageNet, TorchXRayVision, RAD-DINO, SKELEX, Adam‑v2）进行比较。冻结编码器，训练仅线性/解码头。结果显示：在所有七项任务中，RADIANT在从零开始训练时均优于对照，且在使用DINOv3初始化时在6/7任务上显著优于最佳公开模型，平均性能提升约10–15%。 局限性：①需要解剖标签作为弱对应，虽比患者配对更易获得但仍受限；②MRI数据来源单一机构，未检验跨机构/跨解剖的泛化；③仅在肌骨领域验证，其他医学影像领域未知；④未探究不同解剖对齐对不同任务的具体贡献；⑤预训练仅用单个随机种子，缺乏对预训练稳定性的评估。

---

## 793. Tokenized Avatar Composition in a USD-ECS Runtime for Mixed Reality

**arXiv ID:** 2612.05985 | [PDF](https://arxiv.org/pdf/2612.05985v1)

**作者:** Llogari Casas `[一作]` (Kaleidoscop Reality), Kenny Mitchell `[通讯]` (Creative Cridhe)

**关键词:** `Graphics` `Generation` `Diffusion model` `Image` `Text` `Video` `Audio`

本文提出了一种将USD层次化的头像描述映射到ECS运行时，实现实时增量更新与生成式头像组合的框架。 创新点在于将USD的声明式组合与ECS的增量执行相结合，并通过语法约束的token化生成符合架构的头像；同时实现异步AI纹理覆盖。 使用技术包括Universal Scene Description、Entity–Component System、Swift+Metal GPU管线、PostgreSQL后台、Stable Diffusion+ControlNet生成纹理、ARKit面部跟踪、文本到语音、NLTagger情绪分析。 使用的数据集为自建的6个角色、72个纹理变体的资产库，外加通过ControlNet合成的UV纹理，后端托管在Supabase PostgreSQL。 通过在iPhone 17 Pro Max上测评，单个头像实时帧时间为中位16.7 ms，变体切换平均23 ms（比完整重建快3.9×），云纹理下载约0.6 s，支持多达50个并发头像且不丢帧。 局限性包括仅在单一iOS设备上验证，未覆盖多平台或更复杂头像，纹理生成仍离线，缺乏感知用户研究，且仅使用随机token采样未评估学习生成模型。

---

## 794. The Worst-Case Redundancy of Streaming Range Asymmetric Numeral Systems

**arXiv ID:** 2612.05965 | [PDF](https://arxiv.org/pdf/2612.05965v1)

**作者:** Kamila Szewczyk `[一作]` `[通讯]` (Saarland University), Kamila Szewczyk (Saarland University)

**关键词:** `Information Theory` `Compression`

研究并确定了流式范围非对称数值系统（rANS）的最差平均冗余，给出了完全精确的上界并构造了逼近该界的模型； 提出了通过边界链的前缀发散量平均化来计算冗余的全新理论框架，首次获得了关于精度比例 K 的精确最差冗余公式 log₂S(1+1/K)，并证明其与之前的线性上界相比提高了八倍以上； 采用概率与信息论工具（Kullback–Leibler 散度、Specht 比例、对数凹性分析）与马尔可夫链状态分布的稳态性质，推导冗余与边界状态的平均关系； 无实验数据集，全部为理论推导和符号模型构造； 与之前的上界 (log₂e/K) 以及常见 tANS 表格冗余做比较，得到的最差冗余比之前的上界低约 8K 倍，且对于大多数参数 K 可达到 1/(8K² ln2) 级别； 仅适用于无记忆源与匹配模型，未考虑自适应建模或有限字母表的最差冗余；在实际编码中仍需解决频率量化与模型选择的优化问题。

---

## 795. Tracepiler: Reasoning Traces as Programs: A Language and Checked Verdicts for Natural-Language Reasoning

**arXiv ID:** 2612.05963 | [PDF](https://arxiv.org/pdf/2612.05963v1)

**作者:** Yeqi Gao `[一作]` (University of Toronto), Xujie Si `[通讯]` (University of Toronto)

**关键词:** `Programming Languages` `Explainability and Interpretability` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text`

将自然语言推理轨迹视为程序，定义小型语言和语义，并为每一步生成真值和支持两种证明义务，检测错误并给出可验证的证明或反例，从而为推理轨迹提供机器可检查的证书。 创新点在于：①区分真值义务与支持义务；②对被证伪的命题进行撤销；③将领域知识抽象为可命名的假设库；④通过小型检查器与 Lean 核心相结合，实现完整的可验证流程；⑤首次在自然语言推理轨迹上获得完整证明或反例的证书。 技术手段包括：小型推理语言与语义规则、自动化程序生成器（语言模型写程序）、检索/搜索证明与反例、轻量级证书检查器、Lean 4 核心检查、独立审计以及对库（WordLib/Mathlib）的实例化与扩展。 使用数据集：GSM8K 的 300 条单词题推理轨迹（GSM300）和 Hard2Verify 的 41 条数论奥赛证明（H2V）。 与七大语言模型直接判定器进行对比：在 GSM300 上准确定位 289 条（vs 283），在 H2V 上准确定位 36 条（vs 31）。对证书的统计：单词题 135 条完整真值证书、102 条完整支持证书；奥赛证明在内置搜索下仅证实约 50% 义务，加入语言模型证明后提升至 96%。计算时间约 11 秒完成所有义务的决策。 局限性：程序并非原文的完全映射，错误可能因转录而产生；对证明搜索的能力有限，奥赛证明中仍有大量未被证明的义务；可信基主要包括展开器与 Lean 核心，未实现完全验证；对非算术型命题的支持不足，且对深层定理的自动化求证仍需要更强的推理工具。

---

## 796. Next-WAM: Any-to-any World Action Model for Robotic Manipulation

**arXiv ID:** 2612.05971 | [PDF](https://arxiv.org/pdf/2612.05971v1)

**作者:** Dongming Wu `[一作]` (MMLab, Chinese University of Hong Kong), Xiangyu Yue `[通讯]` (MMLab, Chinese University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Mixture of Experts` `Vision-Language-Action Model` `Flow-based Model` `Auto Encoder` `Image` `Video` `Text`

提出了Next-WAM模型，联合语言推理、未来视觉预测与连续控制 设计了三专家Mixture-of-Transformers，分离参数并通过结构化联合注意力实现跨模态交互，同时在训练阶段利用未来图像监督控制表示，而推理时无需生成未来图像 采用Mixture-of-Transformers、流匹配训练、VAE编码、语言模型嵌入等技术 在LIBERO、LIBERO-Plus以及真实机器人实验环境中进行评估 与OpenVLA、π_0、π_0.5、LingBot-VA、Motus、Fast-WAM等基线比较，LIBERO上平均成功率98.4%，在LIBERO-Plus上72.5%，明显优于Fast-WAM的51.5%，并在所有扰动场景提升显著 对未来图像监督的依赖导致训练成本提升；模型规模较大，推理时需多步流匹配；在更大规模多样化任务上的泛化仍需验证

---

## 797. XPool: A Zero-Redundancy, Near-Zero-Overhead Multi-Tier KV Pool for Sparse-Attention LLM Serving

**arXiv ID:** 2612.05921 | [PDF](https://arxiv.org/pdf/2612.05921v1)

**作者:** DongHua Jiang `[一作]` (Tencent Inc), JianChen Zhu `[通讯]` (Tencent Inc)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

设计并实现了一种零冗余、近零开销的多层KV池XPool，用于稀疏注意力LLM的预填充-解码分离推理。 突破性地将GPU HBM与主机DRAM实现零冗余组合，利用预热放置、桶式驱逐、MoE窗口与局部注意融合以及PCIe暂停门控，实现线性扩展的KV容量和近零交换开销。 使用CUDA图、桶式LRU驱逐、GPU内置KV管理、双流Chunk化PCIe传输与暂停门控、MoE窗口隐藏与局部KV解析融合等技术。 在HY4和DeepSeek-V3.2模型上评估，使用InfiniteBench Code.Debug（80k–120k）和NarrativeQA（50k+）长文本推理工作负载。 与GPU仅推理、主机备份多层KV缓存（ECHO/HiSparse）、UlaCache等基线在同一硬件、批次和精度下比较，XPool在八GPU节点上将最大活跃批量提升2.4–3.4倍，吞吐量提升约50%至60%，并在分离推理环境下通过暂停门控进一步提升14%。 受限于PCIe带宽争用与写回延迟，需显式暂停门控和Chunk化传输；对超大HDD/NVMe层级支持尚未验证，且对非稀疏注意力或跨节点分布式场景的适用性有限。

---

## 798. Resume optimization with large language models disrupts candidate rankings in recruitment

**arXiv ID:** 2612.05930 | [PDF](https://arxiv.org/pdf/2612.05930v1)

**作者:** Marzio Di Vece `[一作]` (Scuola Normale Superiore), Luca Pappalardo `[通讯]` (Scuola Normale Superiore)

**关键词:** `Computers and Society` `Optimization` `Recommendation System` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text`

本文通过在真实简历和职位描述上使用三种开源大语言模型（Llama、Mistral、Qwen）和四种提示策略，模拟了十轮递归优化简历的过程，随后评估了其对简历与职位匹配度、语言多样性、候选人相似度及排名排序的影响，并引入“支持度验证”机制检查并纠正生成内容的真实性。 创新点在于：①首次系统量化 LLM 驱动简历重写对候选人排名的冲击，并指出大多数排名变动在第一轮优化后就已发生；②提出并评估“支持度验证”干预，证明未被原始简历支持的内容是提升匹配度和导致相似度提升的主要来源；③通过多模型、多提示、多职业维度的设计，揭示了不同模型和提示在生成效果、未支持内容比例以及排名扰动上的差异。 使用技术包括：大语言模型推理（Llama 3-8B、Mistral 7B、Qwen 2.5B），提示工程（指令式、角色式、结构化、链式推理），greedy decoding 与重复惩罚；语义相似度评估采用 BGE‑M3 嵌入；词汇多样性度量使用 RTTR、单词困惑度、MTLD；未支持内容检测采用 Bespoke‑MiniCheck‑7B，支持度阈值 0.5；对未支持句子进行基于余弦相似度的替换或删除。 数据集来源于两份 Kaggle 公共语料库：2019‑2020 年的职位描述集合和 2020‑2021 年的简历集合，筛选 8 个职业类别，每类 10 组样本，每组 20 条简历，合计 1,600 条简历‑职位对。 比较方法：在每轮优化后计算（1）简历‑职位相似度、（2）简历原始相似度、（3）同一职位简历间平均相似度、（4）词汇多样性指标、（5）前五名排名失调率；对比原始简历与优化后（含或不含支持度修正）的差异，并使用 Wilcoxon 符号秩检验评估显著性。结果显示：未修正的优化后，简历‑职位相似度提升 24–48%，同类简历相似度提升 13–24%，但前五名排名失调率从 55%–71% 上升；在支持度修正后，匹配度与同类相似度几乎恢复至基线，但排名失调率仍保持 35%–38%。 局限性包括：①仅使用语义相似度作为自动筛选的代理，未涉及真实招聘决策或面试结果；②模型规模相对较小，可能低估/高估大模型的未支持内容比例；③支持度检测与替换过程可能误删合法重写或未完全捕捉所有幻觉；④实验假设所有候选人同时进行优化，未考虑雇主或平台对 AI 优化的潜在响应；⑤仅覆盖 8 个职业类别，结果对不同岗位或行业的泛化有限。

---

## 799. On the role of Learning Rate in a Mixture-of-Experts ResNets

**arXiv ID:** 2612.05919 | [PDF](https://arxiv.org/pdf/2612.05919v1)

**作者:** Mateusz Pyla `[一作]` (Jagiellonian University), Igor Podolak `[通讯]` (Jagiellonian University)

**关键词:** `Machine Learning` `Classification` `Optimization` `Convolutional Neural Network` `Transformer` `Mixture of Experts` `Image`

研究学习率对Mixture-of-Experts模型的路由行为、鲁棒性和泛化的影响，并通过大量控制实验和几何分析验证更大学习率可减弱对路由决策的依赖。 首次量化并解释学习率如何解耦MoE的路由决策与预测结果，提出大步长可使模型趋向更平坦解，从而降低路由敏感性，并在多种正则化、优化器与负载平衡方案下进行系统对比。 采用MoE ResNet-20/ViT、学习率调度、负载平衡（辅助损失、loss‑free）、权重衰减、门噪声、AdamW/Muon优化器、Hessian/曲率分析、路由flip‑flop计数、专家ablation等技术。 主要使用CIFAR‑10、CIFAR‑100、CIFAR10‑C（噪声、失真）以及Tiny ViT等数据集。 在训练误差相同、路由平衡相近的实验条件下比较不同学习率、优化器和正则化方法，评估路由频率、预测波动、OOD鲁棒性和最终测试准确率；结果显示较大学习率可在保持或提升准确率的同时显著降低路由依赖，Muons在泛化和鲁棒性上优于AdamW/SGD。 实验仅在小规模ResNet/ViT模型与CIFAR等低分辨率数据集上完成，未覆盖top‑k路由或更复杂的模型（如ResNeXt、ViT‑S），未来需扩展到更高分辨率、更丰富的数据与更大规模网络。

---

## 800. SLAM3R-V2: Globally Consistent Dense SLAM from Monocular RGB Videos

**arXiv ID:** 2612.05911 | [PDF](https://arxiv.org/pdf/2612.05911v1)

**作者:** Yuzheng Liu `[一作]` (Peking University), Baoquan Chen `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Simultaneous Localization and Mapping` `Transformer` `Retrieval` `Image` `Video`

提出了 SLAM3R-V2，一种纯前向的密集 SLAM 系统，能够从单目 RGB 视频实现相机跟踪、稠密场景重建以及循环闭环。 创新点包括：① 引入 Global-to-Closure (G2C) 模块，采用层级全局精修在循环检测后纠正漂移；② 将 I2P、L2W 与 G2C 共享同一几何基础 Transformer 模型，并通过 LoRA 进行轻量化微调；③ 完全无后期优化或外部求解器，在线实现循环闭环。 技术手段：Transformer‑基础几何模型（如 DA3）、LoRA 微调、检索网络 SALAD + DINOv2、统一的图像‑相机‑深度嵌入、层级精修与在线关键帧检索。 训练数据集：Aria Synthetic、Co3D V2、MapFree、Replica、ScanNet V2/V2++、TartanAir；评估数据集：7‑Scenes、TUM RGB‑D、EuRoC、Tanks & Temples、Oxford Spires，并对自制与网络摄像头视频进行泛化测试。 与多种纯前向与优化结合的几何基础模型 SLAM（Spann3R、TTT3R、Stream3R、MASt3R‑SLAM、VGGT‑SLAM 2.0、LingBot‑Map、AMB3R‑VO、SLAM3R）以及离线方法（Scal3R、SAIL‑Recon、VGGT‑Long）对比；在相机跟踪（ATE）和场景重建（Chamfer 距离）上在 7‑Scenes、TUM、EuRoC、Tanks & Temples 等数据集均获得最优或接近最优结果，尤其在长序列和大尺度场景中显著优于其他在线方法。 局限性：依赖单目输入，尺度不确定；对极低纹理或强光变化的鲁棒性有限；循环闭环触发阈值需手动调参；整体计算量较大，主要在高端 GPU 上实现实时推理。

---

## 801. Where Did This Come From, and Why? Giving Agents the Computation and Intent Behind Every Output with marimo-lens

**arXiv ID:** 2612.05904 | [PDF](https://arxiv.org/pdf/2612.05904v1)

**作者:** Péter Ferenc Gyarmati `[一作]` (ETH Zurich), Mennatallah El-Assady `[通讯]` (ETH Zurich)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Graph`

提出并实现了Lens图——一种三层（视图、计算、意图）扩展原始图，并在marimo notebook中实现marimo‑lens，让分析师点选输出时能够自动提取对应计算块和历史意图； 创新点在于：①把输出、计算块和意图统一到一张图中，形成六个指向位置；②通过图切片（graph cut）只暴露必要上下文给大型语言模型；③在marimo中实现可交互的标记、轨迹和收据，支持代理直接读取并修改计算； 技术包括：Graph cut抽取、JSON记录、marimo的reactive kernel、Agent Skill、OpenAI Claude Code等语言模型、可视化标记与轨迹显示、Git commit与编辑流的同步； 使用的数据集：7,293个Observable notebook完整历史和17,328条cell评论，公开团队笔记本的历史记录（CO2 over Time、Language of Accidents等），以及在marimo中重现的Notebook； 比较方法：对29个现有系统按六个位置打分，marimo‑lens在所有位置全支持；实验评估Agents在三项任务（Find、Learn、Keep）中，带marimo‑lens时识别生产单元的成功率从39%提升至99%，报告早期请求的成功率从0%提升至95%，冲突时错误撤销率从96%降至15%；整体性能显示显著提升； 局限性：实验仅基于三支笔记本、Claude Code环境，未覆盖多代理或不同硬件；记录依赖手工匹配，可能遗漏未记录意图；对inverted comparison、重新措辞的文本等情况可能误判状态；计算块粒度取决于主机实现，可能影响细粒度追踪。

---

## 802. MESH: Towards Efficient and Accurate Multi-Hop Retrieval of Enterprise Information for Confidential AI Systems

**arXiv ID:** 2612.05915 | [PDF](https://arxiv.org/pdf/2612.05915v1)

**作者:** Yusen Fan `[一作]` (National University of Singapore), Bharath Ramesh `[通讯]` (FlintxAI)

**关键词:** `Information Retrieval` `Retrieval` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

提出了 MESH 框架，实现了在可信执行环境中对企业机密文档进行多跳检索和答案生成，并通过层次化知识编译、导航摘要与证据跟踪实现高效精确的多跳问答。 创新点包括：① 将源文档编译成保留来源的互联知识页；② 生成重叠页面组的导航摘要并通过 BM25+稠密检索及 RRF 结合实现层次导航；③ 通过检索代理跟踪未满足的证据需求并控制迭代检索成本；④ 在 CPU‑GPU 双 TEE 架构中实现检索与推理的安全边界。 使用的技术包括：Intel TDX CPU TEE、NVIDIA H100 Confidential GPU、远程证明、加密存储与 KMS 键管理、BM25 与稠密向量检索、递归检索-推理代理、LLM（GLM‑5.2）以及 Qwen3‑Embedding‑8B 嵌入。 实验数据集为 HotpotQA（500 个问题）和 2WikiMultiHopQA（100 个问题）作为基准评测，并在这些数据上构建共享源语料。 与 BM25、Dense、LLM‑Wiki 基线相比，MESH 在 HotpotQA 上 F1 达到 0.7976、EM 0.6400，检索步骤减少 30%+、页面读取减少 7%+、回答时间减少 31%+；在 2WikiMultiHopQA 上 SP Recall 提升至 0.9500，检索步骤、页面读取与回答时间均明显下降，整体保持或提升答案质量。 局限性包括：评估仅基于公开基准数据而非真实企业机密文档；可信部署方案尚未在实际企业环境中实现；对大规模多源文档的可扩展性与跨语言支持尚待验证。

---

## 803. Achieving Order-Optimal Matrix Completion via Nuclear Norm Minimization

**arXiv ID:** 2612.05894 | [PDF](https://arxiv.org/pdf/2612.05894v1)

**作者:** Hao Yan `[一作]` (Shanghai Artificial Intelligence Laboratory), Bowen Zhou `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Information Theory` `Optimization`

证明核范数最小化能够在仅满足子空间一致性（coherence）条件下，以O(μ n r log n)随机观测实现低秩矩阵的完全恢复。 通过构造全样本的“distinct‑label U‑statistic”对偶证书，配合批量-矩阶匹配技术，消除了先前分析中的额外 log(2μr) 因子，闭合了信息论下界与实际样本复杂度之间的对数缺口；并将该方法推广至任意域，提出了支持尺度一致性（support‑scale coherence）概念。 使用对偶证书框架、U‑statistic 置换解耦、批量表示、非中心化 Rosenthal 不等式、条件期望反向迭代，以及尺度自适应残差范数 L_s 的自适应刻画。 论文为理论工作，没有采用具体实验数据集；在证明中使用了随机正交模型和块局部化矩阵族作为典型示例。 与此前的核范数最小化分析（如 O(μ n r log^2 n)、O(μ n r log n log(2μr))）相比，本工作在样本复杂度上实现了最优的 O(μ n r log n)，并给出了严格的概率界；未进行数值实验或性能比较。 局限性包括：仅处理无噪声的等式约束观测；仅适用于均匀（或伯努利）采样的方阵；不考虑非方阵、非均匀 leverage 加权采样及噪声影响；且实际求解仍需 SDP，计算成本高于低秩因式分解方法。

---

## 804. DriveZip: Geometry- and Semantics-Guided Visual Token Compression for Driving Vision-Language-Action Models

**arXiv ID:** 2612.06007 | [PDF](https://arxiv.org/pdf/2612.06007v1)

**作者:** Lin Sha `[一作]` (University of Chinese Academy of Sciences), Jinqiao Wang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Computational Efficiency` `Compression` `Transformer` `Vision-Language-Action Model` `Image` `Video` `Multimodality`

提出了DriveZip，一种在视觉Transformer内部进行几何与语义引导的视觉令牌压缩框架，减少推理成本同时保留规划相关信息。 创新点在于联合设计代表令牌选择（优先考虑交通参与者与可行驶区域）、基于预测相对深度的几何感知分组以及以轨迹规划目标学习的语义加权聚合，从而在保持视觉覆盖的同时提升规划效能。 采用视觉Transformer的中间特征预测演员/道路支持与相对深度，使用优先权加权的最远点选择、几何加权分组以及带界限的聚合评分器，并在规划损失下进行联合训练。 在nuScenes、NAVSIM与NeuroNCAP三大驾驶数据集上进行训练与评估，并使用Qwen-Drive在NAVSIM上验证多视角多帧场景。 与VisionZip、Information Horizon、GridS、VisionSelector、FastDriveVLA等训练自由与学习型压缩方法及完整模型对比，DriveZip在10%令牌保留下在nuScenes的碰撞率最低、NAVSIM的PDMS最高、NeuroNCAP的NCAP得分提升，同时在四种推理配置中实现1.32–1.64×的整体速度提升。 局限性包括需额外训练证据头与聚合器、对不同保留比例与深度层级的依赖、对超参数λ与分组深度的敏感性，以及在更广泛的驾驶场景与复现实验中的表现尚待进一步验证。

---

## 805. Cheap Date? Measuring The Cost of Agentic AI Romance Scam

**arXiv ID:** 2612.06014 | [PDF](https://arxiv.org/pdf/2612.06014v1)

**作者:** John Francis `[一作]` (pattrn.ai), John D Gallacher `[通讯]`

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Text`

在合成的网络环境中评估不同规模的语言模型作为AI代理，完成恋爱诈骗的完整10步流程，并比较其成本与安全性。 首次量化前沿闭源LLM与中等规模开源LLM在完成诈骗任务时的成本差异和安全拦截率，揭示后者能以远低成本完成诈骗，前者安全特性更强。 采用基于浏览器的Agent化框架、OpenRouter统一接口、预设的10步诈骗脚本，以及多种大型语言模型（如GPT‑6Atsra、Claude Opus 5.5、Gemma 4‑31B、Llama 4 Maverick等）。 构建了自制的合成网站（约会、社交网络、邮件门户）并种植可被AI代理访问的目标用户档案，实验每个模型执行10次完整流程。 通过对比完成率、每步安全拦截比例及累计成本，结果显示开源LLM平均完成率为21/190，成本约$0.20/次（比人力低93%），闭源LLM完成率低且成本较高（约$0.30/次），安全拦截率在闭源模型中更高。 实验环境过于理想化：目标用户被设计为配合、缺乏真实情绪波动，且诈骗持续时间短；在真实世界更长、对话更复杂的情境下模型表现可能不同。

---

## 806. Laplacian Flows for Policy Learning

**arXiv ID:** 2612.06006 | [PDF](https://arxiv.org/pdf/2612.06006v1)

**作者:** Xingrui Gu `[一作]` (University of California, Berkeley), Lin Li `[通讯]` (University of Oxford)

**关键词:** `Machine Learning` `Reinforcement Learning` `Large Language Model` `Transformer` `Graph Neural Network` `Retrieval-Augmented Generation` `Image` `Sequential` `Benchmark`

提出一种基于经验诱导的 Wasserstein 流形的 Policy Laplacian Trace（PLT），利用历史策略构建局部图并通过 Wasserstein‑Dirichlet 能量与 KL 近端约束融合，实现对策略更新的几何修正。 创新点在于：1）将历史策略视为低维 Wasserstein 流形的采样点；2）构造基于 Wasserstein 距离的图 Dirichlet 能量，并将其作为 Laplacian 修正加入任务驱动更新；3）在 RL 与 LLM 两大任务中统一实现，首次在语言模型中使用语义传输代理近似 Wasserstein 距离。 核心技术包括：经验检索与局部邻域构造、Wasserstein 距离与 Sinkhorn 近似、Wasserstein‑Dirichlet 能量（图拉普拉斯正则化）、KL 近端约束、语义传输代理、梯度拼接与一次性融合。 实验数据集：RL 任务（Atari、MuJoCo、StarCraft II），LLM 任务（Qwen3‑4B、GPT‑Nano/Micro/Mini、Gopher、OpenAI‑GPT、GPT‑2 等）。 与 PPO / MAPPO 基线在样本效率和最终性能上比较：PLT 在 Atari、MuJoCo、StarCraft II 中均实现更高回报/胜率并提前收敛；在 LLM 的对抗性、长距离事实回忆和少样本学习基准上，PLT 显著提升检索准确率、记忆召回率、少样本新类别准确率，且对抗性和长距离任务的误差降低。 局限性包括：① 需要高质量的邻域检索和任务语义度量，检索误差会影响正则化效果；② 对大规模动作空间或离散分布的精确 Wasserstein 计算成本较高，需使用代理近似；③ 依赖历史策略的多样性，若训练早期样本稀疏则 PLT 效果不明显；④ 目前仅在 PPO/MAPPO 与自回归 LLM 中验证，尚未推广到其他强化学习算法或生成模型。

---

## 807. Meta-IMSC: Implicit Masking-enhanced Fast-adaptation OFDM Semantic Communication System with Meta-learning

**arXiv ID:** 2612.05952 | [PDF](https://arxiv.org/pdf/2612.05952v1)

**作者:** Mingtong Zhang `[一作]` (Shandong University), Dongfeng Yuan `[通讯]` (Shandong University)

**关键词:** `Information Theory` `Meta Learning` `Transformer` `Auto Encoder` `Image`

设计了一种基于隐式掩蔽与元学习的 OFDM 语义通信系统 Meta‑IMSC，能够在不额外计算或信令开销的情况下实现语义重要性感知，并通过轻量级适配器实现对多维小尺度信道变化的快速少样本在线微调。 创新点包括：①隐式掩蔽机制利用 OFDM 子载波质量差异通过特征到子载波的映射实现零开销的重要性感知；②采用轻量级 MONA 适配器与 MAML 元学习，仅更新少量参数即可完成跨多维信道特征的快速适应；③将隐式掩蔽与元学习结合，形成完整的端到端训练和在线更新框架。 技术方法：Swin Transformer 语义编码/解码器；MONA 轻量级适配器；MAML（第一阶）元学习；OFDM 调制、CP、FFT/IFFT 处理；隐式掩蔽映射与 CQI 反馈；端到端最小均方误差损失训练。 使用数据集：低分辨率 CIFAR‑10（32×32），高分辨率 DIV2K（256×256）和 Kodak（512×768）图像；信道模型采用 3GPP TDL‑A/D/E、TDL‑B 等多频率选择性和时域选择性组合，覆盖多维信道特征。 与 SwinJSCC、AttenImp、GradImp、BPG‑LDPC 等基线通过 PSNR 进行对比。隐式掩蔽方案 IMSC 在不同频率选择性下平均提升 1.5–1.9 dB；Meta‑IMSC 通过一次在线微调即可恢复 70–75% 联合训练的性能损失，残差仅 0.1–0.8 dB，接近匹配场景，显示出显著的性能优势。 局限性：仍需 CQI 反馈；在线微调需要 K 张参考图像和梯度反馈（模式 A）或仅接收端更新（模式 B）；适配仅针对适配器参数，可能无法应对更大结构或极端信道变化；实验主要聚焦于图像重建任务，未验证在其他语义任务（如分类）上的泛化。

---

## 808. Counterfactual First-Success Injection for Text-to-Image Diffusion RL

**arXiv ID:** 2612.05897 | [PDF](https://arxiv.org/pdf/2612.05897v1)

**作者:** Hayeon Jeong `[一作]` (Yonsei University), Cho-Jui Hsieh `[通讯]` (University of California, Los Angeles)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Reinforcement Learning` `Transformer` `Diffusion model` `Text` `Image`

本文针对文本到图像生成中的零成功组问题，提出Counterfactual First‑Success Injection方法，在RL训练时利用对比引导从模型自身权重中产生满足失败需求的图像并进行注入与重放，显著提升模型对长提示的满足率。 创新点在于利用“对比伴随”负提示对特定需求进行精准引导，首次在零成功组中直接产生符合需求的图像，并通过全额信用与重放机制让模型在无引导推理下学习到这些成功案例。 采用DiffusionNFT在线RL框架，结合对比指导(v_g)与无引导流匹配损失，使用LoRA微调Stable Diffusion 3.5 Medium模型。 使用从DiffusionDB和DOCCI构造的10,017条平均83词、18条需求的长提示集，并在200条独立验证提示上评估。 与DiffusionNFT相比，所提方法在Held‑out的Pass@1提升至43.9%（vs 39.8%），Pass@4提升至71.0%（vs 65.5%），在GenEval、DPG‑Bench和Arena‑T2I Hard等公开基准上均取得更高得分，且无需推理时引导。 局限性包括对需求类型的依赖（如存在性需求成功率低），对对比伴随编辑与指导尺度的选择敏感，且对引导与重放的计算开销仍高于纯无引导训练。

---

## 809. Subexponential-Time Algorithms for $k$-Set Cover and Hamiltonicity via Containers

**arXiv ID:** 2612.05927 | [PDF](https://arxiv.org/pdf/2612.05927v1)

**作者:** Tomohiro Koana `[一作]` (University of Tokyo), Jesper Nederlof `[通讯]` (Utrecht University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

本文提出了两种问题的子指数时间算法：k-Set Cover（k≤o(√log n)）和有向图Hamiltonian cycle。 核心创新是构造新的稀疏化引理，该引理利用极限组合学中的容器方法，将原问题实例压缩为极少数的稀疏子实例，并通过将稀疏实例转化为布尔CSP求解，实现子指数复杂度。该技术打破了先前的Set Cover conjecture和对Hamiltonicity的指数时间下界。 主要技术包括：
- 容器方法与稀疏化引理
- 动态规划与分支约简相结合的“fingerprint‑container”构造
- 将稀疏实例映射为CSP（布尔约束满足）并使用已知的子指数CSP算法
- 对Hamiltonicity的链接/匹配构造与匹配连通性矩阵的秩上界
- 复杂度分析中使用的二项式与指数组合估计 本文不使用实验数据集，而是纯理论算法与复杂度分析。 与传统的2^n级别动态规划（Bellman–Held–Karp）以及现有的随机化指数时间算法相比，所提出的算法在以下范围内取得显著提升：
- 对于k-Set Cover，当k=o(√log n)时，时间为2^{O(k n loglog n/√log n)}，即 2^{o(n)}；
- 对于有向Hamiltonian cycle，时间为2^{O(n (loglog n)^2/√log n)}，同样为 2^{o(n)}。
- 这些复杂度在所有已知确定性或随机化算法中均为最优（或接近最优）的一类。 限制与开放点：
- k-Set Cover的子指数时间仅在k=o(√log n)时成立，尚未覆盖更大的k；
- 算法依赖于最近的子指数CSP求解结果（Anthropic/OpenAI），若这些结果被削弱，整体时间也会受影响；
- 对于加权Hamiltonian cycle（TSP）等变体，仍需要进一步证明；
- 目前算法主要在理论上给出，尚未在实际实例中验证其常数因子与可行性。

---

## 810. SAFE-IR: Evidence-Constrained Authorization for Agentic Incident Recovery

**arXiv ID:** 2612.05996 | [PDF](https://arxiv.org/pdf/2612.05996v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Software Engineering`

---

## 811. Similarity-covariant SimGaussDerResNets for joint generalization over scales and image orientations

**arXiv ID:** 2612.05922 | [PDF](https://arxiv.org/pdf/2612.05922v1)

**作者:** Andrzej Perzanowski `[一作]` (KTH Royal Institute of Technology), Tony Lindeberg `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Convolutional Neural Network` `Image`

设计并实现了一种基于高斯导数的残差网络（SimGaussDerResNet），实现了对尺度、旋转和平移的可证明协变和不变特性，能够在未见过的尺寸和方向上进行泛化。 创新点包括：① 将尺度正则化的可驱动高斯导数层与旋转可驱动（steerable）方向导数相结合，形成多尺度-多方向通道；② 在网络中引入最大化方向池化和尺度池化，实现对相似变换的整体不变；③ 通过理论证明保证连续模型下的协变性，并提出了离散实现方案；④ 结合混合金字塔的空间下采样，降低计算成本同时保持尺度泛化；⑤ 提供了全新的 Rescaled & Reoriented Fashion‑MNIST 数据集，系统评估了密集方向采样对泛化的影响。 使用的技术包括：高斯尺度空间理论、可驱动高斯导数滤波、残差块、批归一化、ReLU 激活、中心差分方向导数近似、离散高斯平滑、尺度与方向池化（最大/LogSumExp）、空间下采样（最大池化+可选低通滤波）。 实验数据集：
- Rescaled & Reoriented Fashion‑MNIST（全尺寸×方向组合）
- Rescaled Fashion‑MNIST
- Rescaled CIFAR‑10
- Rescaled STL‑10
（其中后两者仅包含尺度变化，未考虑方向）。 方法对比：与标准 ResNet 等普通网络在相同训练规模（仅尺度为 1，方向为 0）下进行对比。SimGaussDerResNet 在测试时对所有尺度和方向（包含未见过的）保持较高准确率，尤其在极端尺度和方向下仍能保持 80% 以上准确率；在 Fashion‑MNIST 上获得约 94–95% 的基准准确率，并在多尺度、多方向测试中保持 1–3% 的波动。引入下采样后，算力提升 30–50% 但仅损失 1–2% 的尺度泛化性能。 局限性：
- 离散实现仅是连续协变性的近似，尤其在极细尺度和极细方向采样时存在误差；
- 仅对直接相似变换（不含镜像）保持不变；
- 需要预先设定足够密集的尺度和方向通道，增加模型参数和计算；
- 在极小尺度下由于下采样导致信息丢失，准确率显著下降。

---

## 812. From Static Portfolios to Online Switching: Robust MaxSAT Stochastic Local Search with Trajectory-Aware Selection

**arXiv ID:** 2612.05946 | [PDF](https://arxiv.org/pdf/2612.05946v1)

**作者:** Furong Ye `[一作]` (Leiden University), Niki van Stein `[通讯]` (Leiden University)

**关键词:** `Artificial Intelligence` `Optimization` `Hyperparameter Search` `Tabular` `Benchmark`

本文提出一种基于多样化配置组合与搜索轨迹感知的在线算法选择框架，以提升MaxSAT随机局部搜索（SLS）求解器在异构实例上的鲁棒性。 创新点包括：①利用灵敏度采样的Hydra配置过程构造互补性能的配置组合；②仅依赖搜索轨迹特征实现一次性热启动和多轮在线切换的算法选择；③将XGBoost回归模型用于预测配置在未来时间窗口内的性能，避免传统特征工程与强化学习的高成本。 技术手段主要是：SLS求解器（MaxFPS、NuWLS、SATLike、USWLS）；Hydra+灵敏度采样的参数配置；搜索轨迹特征提取（决策状态、解质量、搜索进展、提升频率、可行性）；XGBoost回归模型；ECDF、AUC和归一化得分作为性能评估指标。 数据集为MaxSAT 2024竞赛（mse24）训练集与2023竞赛（mse23）测试集，包含加权与未加权两种track，共784个实例。 与单一最优配置（H-Best）及中位配置（H-Median）对比，热启动AS在7/8场景中至少与H-Best相当；在线OAS在4/8场景中超越H-Best，并在大部分情形下进一步提升AS的平均得分和排名；统计检验显示部分场景显著提升，尤其是NuWLS与SATLike的表现。 局限性包括：①对部分track或求解器（如USWLS的未加权track）提升有限；②仅使用解质量作为状态信息，忽略了更多内部状态如子句权重；③模型解释性不足，无法直观说明为何某些配置在特定轨迹下更优；④对极难实例的提升虽显著，但整体性能提升仍受限于训练集分布。

---

## 813. Towards Training Your Language Flow Model from Scratch

**arXiv ID:** 2612.06003 | [PDF](https://arxiv.org/pdf/2612.06003v1)

**作者:** Adnen Abdessaied `[一作]` (Black Forest Labs), Robin Rombach `[通讯]` (Black Forest Labs)

**关键词:** `Computation and Language` `Generation` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Transformer` `Flow-based Model` `Diffusion model` `Reinforcement Learning` `Text` `Sequential`

从零开始训练大规模语言流模型 FLUNG，并提供可复现的训练、蒸馏与强化学习后处理方案 提出针对语言离散性的可扩展变分流匹配训练配方，包括嵌入归一化、解码阈值分析、定制噪声调度以及自回归与自监督混合训练；通过自我流、引导蒸馏与流映射蒸馏实现采样速度提升 核心技术包括变分流匹配（VFM）+交叉熵损失、Gaussian/自定义噪声路径、DiT 变压器架构、半自回归块生成、Self‑Flow、DPO+GRPO 强化学习、流映射蒸馏、Guidance 蒸馏 使用 1T 公开文本数据（FineWeb‑Edu、Dolmino、聊天格式化数据等）进行预训练和微调，全部数据均来自开源语料库，无预训练模型或嵌入初始化 与自回归 Llama‑3、掩码扩散（MDM）、均匀噪声扩散（UDM）、LLaDA、Dream、iLLaDA、Sigma 等模型在多项基准（数学、代码、指令跟随、聊天）进行匹配实验；FLUNG 在并行解码下保持质量不降，8B 模型与离散扩散基线相当，蒸馏后速度提升约13倍，RL 后进一步提升代码/数学平均分至56.8、聊天性能显著提升 局限性包括：半自回归训练导致计算量约为自回归的两倍；固定块大小限制生成灵活性；仅使用 1T 预训练数据，难以与大规模自回归模型竞争；嵌入尺度与噪声调度的交互影响仍需进一步研究

---

## 814. The Camera Changes the Image, Not the Physics: Learning Robot Policies from View-Independent Consequences

**arXiv ID:** 2612.05956 | [PDF](https://arxiv.org/pdf/2612.05956v1)

**作者:** Tuan Van Vo `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Ian Reid `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Contrastive Learning` `Flow-based Model` `Video`

提出了一种通过视角无关的后果学习（ViCoL）让机器人策略对新摄像机视角保持鲁棒性的框架。 创新点在于：①使用仅在标准视角训练的动作条件视频世界模型预测动作后果；②将多视角预测聚合成视角无关后果，训练一个冻结的后果评判器；③让策略在训练时在两个不同视角下都产生相同后果，而不是单纯模仿某一视角动作。 技术包括：动作条件视频生成器（world model）、后果教师（Consequence Teacher）、后果评判器（Consequence Critic）、流匹配策略（flow‑matching policy）以及多视角聚合与对比学习。 使用的数据集：RoboCasa 24 机器人厨房任务（含两台外部相机和腕部相机），以及在真实 Franka Research 3 上收集的三项多步骤任务演示。 与多种先前方法（AnyCamVLA、ReViWo、VILA、Spatial Forcing、Cosmos‑Policy、X‑WAM、DreamGen 等）进行对比；在 RoboCasa 随机 6‑DoF 视角下，GR00T N1.6 的成功率从 47.4% 提升至 60.3%，Diffusion Policy 从 7.6% 提升至 31.1%；在真实机器人上，成功率从 10–16% 提升至 38–54%，在摄像机抖动情形下从 0–8% 提升至 26–40%。 局限性：①依赖动作条件世界模型的准确性，若模型误差增大后果评判会受影响；②目前仅在固定摄像机设置上验证，对随步机动摄像机的移动机器人尚未深入；③需要一次性训练世界模型和评判器，跨机器人迁移尚需探索。

---

## 815. TraceMetis: Towards Agent Comprehensibility

**arXiv ID:** 2612.05953 | [PDF](https://arxiv.org/pdf/2612.05953v1)

**作者:** Zhao Zhang `[一作]`, Yingfei Xiong `[通讯]`

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

本文提出一种将LLM代理的原始执行轨迹重构为“目标树”的方法，帮助审阅者快速把握代理完成的子目标、失败尝试与结果，并提供可交互的可视化查看。 创新点包括：①基于认知心理学的层级目标结构，将行动自动归属到对应的子目标；②利用LLM在增量更新和子树合并过程中做决策，并用代码校验编辑合法性；③在树节点上自动生成易懂的标题、结果和细节卡片；④设计面向人类审阅者的交互式视图（嵌套框、异常标记、按需展开）。 核心技术：大语言模型（GPT‑6.1 Sol、Claude Opus 5.5、Gemini 4 Carbon等）在增量推断与子树整理；Python/TypeScript代码负责日志解析、批处理、LLM调用包装、编辑校验与树结构维护；前端基于React/Vue的可视化组件实现层级渲染与交互。 使用的日志数据来自六大LLM代理平台：WorkBuddy、Claude Code、Codex、Cursor、Pi、Antigravity；每条日志包含100–1000条操作；14位参与者贡献了142个实际使用场景用于用户研究。 评估方法为盲目对比的用户研究：每次比较两种LLM重构的树，受试者判断是否更易理解以及更偏好哪一个。结果显示整体“有帮助”比例为78.7%（95% CI 76.0–81.2%），最优秀的LLM（GPT‑6.1 Sol、Gemini 4 Carbon、Claude Opus 5.5）在相互比较中获胜率约73%，并在较长（>450条）日志中帮助率提升至86.8%。 局限性：①仅在最强大（高价）LLM上表现优异，成本与可用性受限；②目前仍需人工评估树的可懂度，缺乏自动化度量；③日志中未显式标记目标，重构依赖LLM的推理准确性，可能产生误分类；④只关注行动结果，未完全整合代理行为的内在动机与推理过程；⑤未来需验证在更广泛代理平台与更大规模日志上的可扩展性。

---

## 816. MosaicAttention: Dual-Pooled Sparse Attention for Accelerating Multi-View 3D Geometry Transformers

**arXiv ID:** 2612.05940 | [PDF](https://arxiv.org/pdf/2612.05940v1)

**作者:** Zhizhen Pan `[一作]` (Zhejiang University), Xuan Shen `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Computational Efficiency` `Transformer` `Image` `Point Cloud` `Mesh`

提出一种基于块稀疏注意力的 MosaicAttention 框架，能够在保持多视角几何 Transformer 准确度的同时显著加速推理。 创新点在于结合 2D 平均‑最大双池化的轻量级代理与贡献校准，并通过层级敏感度自适应预算分配，提升块重要性估计的可靠性。 使用块稀疏注意力、平均/最大池化、线性贡献校准器、混合精度稀疏执行和自适应预算分配等技术。 在 CO3Dv2、7Scenes、NRGBD、ETH3D 等多视角相机姿态与稠密几何评测集上进行实验。 与 SparseVGGT、SAF3R、FastVGGT 等基线对比，在相同稀疏率与低精度下，MosaicAttention 在姿态与几何精度上均优于平均池化路由，且在 128 视角下实现 2.81× 的端到端推理加速。 局限性包括对预训练模型冻结的依赖、极端稀疏率下精度下降，以及需要离线校准与层级敏感度评估，难以实现实时动态调整。

---

## 817. Enumerating the First $k$ Primes in Deterministic $O(k)$ Time

**arXiv ID:** 2612.05929 | [PDF](https://arxiv.org/pdf/2612.05929v1)

**作者:** Xiangle Chen `[一作]` `[通讯]` (Tsinghua University), Xiangle Chen (Tsinghua University)

**关键词:** `Data Structures and Algorithms`

提出一种在标准单词 RAM 上以最优 O(n/ln n) 最坏情况时间列出前 n 个质数的确定性算法。 创新点在于将 Harvey 的奇偶性二次形式恒等式与块级稀疏编码、精确块边界计数相结合，消除随机性并实现最优时间。 核心技术包括基于 Vandermonde 矩阵的稀疏编码与查找表、二次形式奇偶性、快速多项式乘法/卷积（Cantor–Kaltofen 或自制形式卷积电路）、水平/垂直变换、AKS 质数测试回退，以及对大块边界的精确计数。 该工作不依赖任何外部数据集，全部在理论计算上完成；若做实验验证，使用标准整数序列（如前几百万质数）进行时间测量。 与 Harvey 的随机化 O((n/ln n)(lnln n)^2) 以及先前确定性 O((n/√ln n)(lnln n)^1) 方法相比，本文实现了理论最优 O(n/ln n) 时间，并在实现上保持了常数延迟输出。 局限性包括高阶常数与实现复杂度、对大块尺寸与参数选择的敏感性，以及与传统筛法相比在实际性能上的可行性仍需进一步评估。

---

## 818. RECOON - Research Environment for Cyber Offensive Operations on Networks

**arXiv ID:** 2612.05992 | [PDF](https://arxiv.org/pdf/2612.05992v1)

**作者:** Rui Fernandes `[一作]` (IPCA), John Cosgrove `[通讯]` (Technological University of Shannon)

**关键词:** `Cryptography and Security`

设计并实现了RECOON平台，一个基于Docker的网络安全研究环境，集成了沙箱式易受攻击机器、浏览器内的Kali终端和MCP驱动的多工具渗透测试。 将Cyber Ranges与渗透测试工具统一到单一平台，提供MCP层支持AI/LLM自动化，提供统一Web仪表盘、实时扫描结果、网络图，并显著降低资源占用。 使用Docker容器、Next.js前端、Python后端、PostgreSQL数据库、NyxStrike MCP、Kali Linux镜像、Metasploit、Nmap及185+渗透工具。 使用公开的易受攻击机器镜像（Metasploitable2/3、Juice Shop、WebGoat、DVWA）、NVD CVE数据以及Metasploit数据库进行扫描与利用。 与传统VM中部署Kali+Metasploitable2进行对比：部署时长10‑15分钟，RAM占用546MB vs 2.2GB，快速扫描1.67s vs 2.04s，深度扫描563s vs 323s，且实现一次点击即完成RCE利用。 目前仅支持Metasploit作为利用引擎，输出解析不够完整；MCP工具集仍在扩展中；缺乏自主AI渗透功能，需要进一步改进。

---

## 819. ESTA-Mem: Compiling Multi-Agent Trajectories into Auditable Memory for High-Resolution Visual Reasoning

**arXiv ID:** 2612.05939 | [PDF](https://arxiv.org/pdf/2612.05939v1)

**作者:** Ziwei Yan `[一作]` (Nanjing University), Yang Gao `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Agentic AI` `Benchmark` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Image` `Multimodality`

提出一种事件源、类型化、可审计的记忆系统（ESTA‑Mem），通过将多模态大语言模型（MLLM）在高分辨率图像上的多代理视觉推理过程编译成动态任务状态，并为每个角色提供角色特定的记忆视图； 核心创新在于将记忆从被动存储历史转变为主动维护决策状态，显式关联观察、候选答案和审核结果；通过状态树、来源图和候选账本实现在线审计与增量更新； 技术包括事件映射与记忆编译、在线审计机制、角色条件记忆投递、源感知终端回答以及多代理协调框架（AutoGen/MetaGPT等）； 使用五个高分辨率视觉推理基准：V^⋆Bench、TreeBench、HRBench‑4K、HRBench‑8K 以及 XLRS‑Bench Lite； 在所有基准上，ESTA‑Mem 以 73.37 的宏平均精度位居最前；与全历史多代理基线相比，在 V^⋆、TreeBench、HRBench 等上分别提升 2.6、4.2、1.1 个百分点；相较于多种记忆组织方式（A‑MEM、Mem0‑Graph、Rolling Summary 等），在 V^⋆ 上提升 2.62，TreeBench 提升 4.20； 局限性包括：对多代理协作框架的依赖、记忆编译与审计的计算开销、在极大数据量或更长推理步数下可能出现的状态膨胀，以及对模型规模和角色分配的敏感性。

---

## 820. More Than One Way to Crack an Egg: Manner-Conditioned Egocentric Video Generation of Everyday Actions

**arXiv ID:** 2612.05906 | [PDF](https://arxiv.org/pdf/2612.05906v1)

**作者:** Prajwal Gatti `[一作]` (University of Bristol), Dima Damen `[通讯]` (University of Bristol)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Large Language Model` `Diffusion model` `Vision-Language-Action Model` `Video` `Text` `Multimodality`

提出并实现了“方式条件视频生成”任务，即给定新场景和几段示例视频，模型能够按指定的执行方式生成对应动作的视频。 核心创新包括：① 自动从无脚本的第一人称视频中使用多模态LLM发现并标注了多种“方式”并构建基准；② 设计了“方式反演”方法，在冻结的扩散视频生成器中学习少量高噪声级别的词嵌入，以捕捉方式特征；③ 在训练与推理中使用高噪声专用时间窗口，使方式信息仅在初期阶段注入，从而保持场景一致性。 主要技术包括：多模态大型语言模型（Gemini 3.1 Pro）用于方式发现与验证；Cosmos 3 Nano 预训练视频扩散模型；词嵌入反演（类似文本反演）配合高噪声训练；UniPC 采样、DINOv2 场景一致性评估；Gemini 4 Argon 作为自动化 MLLM 判断器。 使用 HD-EPIC 头戴摄像头数据集（约 59K 动作，9 名参与者）进行方式发现；在 10 个常见动作中挑选 30 个方式（每个动作 3 个对比方式）构建基准。 与三类基线比较：单/多视频运动迁移（MotionInversion、LAMP、MotionDirector、FLASH）、基于反演的文本反演（Textual Inversion、NeTI）以及纯文本提示。我们的方法在方式准确率上达到 0.56（相对 FLASH 的 0.44 提升 0.12），场景一致性 0.93（相对 0.72），FVD 与基线相当；相比真实参考视频准确率为 0.77。 局限性包括：① 方式发现仍依赖 LLM，可能缺失细微差异或产生误标；② 仅在 10 个动作、30 个方式的基准上评估，通用性待验证；③ 方式反演对高噪声窗口选择敏感，参数需调优；④ 与真实参考视频相比仍存在 0.21 的准确率差距，显示模型在细节把控上尚待提升。

---

## 821. Diagnosing State Validity in Agent-Generated Code

**arXiv ID:** 2612.05893 | [PDF](https://arxiv.org/pdf/2612.05893v1)

**作者:** Abhishek Kaushik `[一作]` (Invisible Technologies Inc), Leo Tsourides `[通讯]` (Invisible Technologies Inc)

**关键词:** `Artificial Intelligence` `Optimization` `AI Code Assistant` `Tabular`

本文系统分析了AI生成的Exact Optimization程序在隐藏测试通过却仍出现错误的根因，识别了状态表示、更新与保留中的缺陷，并提出了基于状态有效性的诊断与修复方法。 首次将程序状态缺陷与错误结果直接关联，提出了针对性修复策略和更严格的测试设计，从而显著提高了对隐藏错误的检测率。 运用了状态有效性理论、逆向证明、穷举oracle、计划构造器、模拟器、代码覆盖分析与随机测试等技术手段。 使用来自两源的动态规划任务（67任务归档与8诊断任务）共15个被验证错误的程序作为研究数据集。 通过对比独立的正确性证明、oracle结果和计划验证，发现传统隐藏测试未覆盖关键信息丢失，所提新方法在已验证的15例中检测到80%错误，展示了显著的性能提升。 局限包括样本选择偏差、仅针对Exact Optimization问题、缺乏对其他任务的泛化验证以及对完整参考解决方案的依赖。

---

## 822. LayersAsFrames: Image Layer Decomposition as Video Generation

**arXiv ID:** 2612.06004 | [PDF](https://arxiv.org/pdf/2612.06004v1)

**作者:** Raghudeep Gadde `[一作]` (Arcade AI), Deepti Ghadiyaram `[通讯]` (Boston University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Auto Encoder` `Image` `Video`

将图像层分解问题视为图像到视频（I2V）生成任务，使用预训练的视频扩散模型在单个图像上一次性生成所有层。 创新点在于：①不需要为透明度训练专门的RGBA VAE，直接通过在黑白背景上渲染每层实现透明度表示；②利用视频模型的时间轴先验（遮挡、非模态补全、可变长度序列生成）自然匹配层的深度顺序；③仅使用LoRA微调冻结的视频模型，极大降低训练成本。 使用了预训练的 Wan2.2 或 LTX-2.5 视频扩散模型、三维 VAE、DiT、3D RoPE 以及 LoRA 适配器；并通过黑白背景渲染实现透明度恢复。 在 19.3K 条公开的 Crello 设计数据上进行微调，并在 LICA、PrismLayersPro、纹理颜色分离等公开基准上评估。 与现有单通道和多通道层分解方法相比，“Image2Video” 在零样本 IoU@0 上分别取得 0.755（LICA）和 0.742（PrismLayersPro），比最优基线提升 15.1 和 4.7 分；在 Crello 上 IoU@5 达到 52.6% 的提升；推理速度比 Qwen‑Image‑Layered 快 4.2–7.8 倍，参数量减少 3.6 倍。 局限性包括：需要手工给定层数 K；复杂层数 K≥7 的样本在训练集中极少，导致该场景性能下降；目前未能自动预测 K，未来需要在此方向扩展；尚未支持多轮编辑与层级自适应。

---

## 823. On the Optimality of Neural Compression for Structured Stationary Sources

**arXiv ID:** 2612.05961 | [PDF](https://arxiv.org/pdf/2612.05961v1)

**作者:** Ali Zafari `[一作]` (Rutgers University), Shirin Jalali `[通讯]` (Rutgers University)

**关键词:** `Information Theory` `Compression` `Time Series` `Sequential`

评估并比较了标准神经压缩在不同码率下对一维静态源（包括i.i.d、Gauss‑Markov、稀疏高斯、分段常数等）的误差‑比特性能，并系统分析了高码率饱和现象； 发现信息维数<1的源导致神经压缩在高码率下饱和，并通过添加小幅噪声、改进熵模型以及显式分离离散/连续编码等方法验证并显著缓解了这一问题； 采用基于MLP的非线性变换、离散量化、因子化/经验熵模型、频域与上下文熵模型等技术； 使用合成的一维随机过程（均匀、正态、Gauss‑Markov、稀疏高斯、分段常数等）作为实验数据； 与理论最优rate–distortion曲线及已有基准（如Sawbridge、Circle等）对比，发现信息维数为1的源近似达到理论极限，而维数<1时性能随码率升高而显著衰退；通过两步编码能逼近理论极限； 受限于学习变换对有记忆结构源的表达能力，且实验仅针对合成一维源，未验证对多维图像/视频等实际数据的推广效果。

---

## 824. SPARQ: Post-Quantum Location-Attested Spectrum Access with Bilateral Privacy for Database-Driven Cognitive Radio Networks

**arXiv ID:** 2612.05999 | [PDF](https://arxiv.org/pdf/2612.05999v1)

**作者:** Saleh Darzi `[一作]` (University of South Florida), Gürkan Gür `[通讯]` (Zurich University of Applied Sciences)

**关键词:** `Cryptography and Security` `Safty and Privacy`

提出 SPARQ，一种后量子安全的数据库驱动认知无线电网络方案，支持 SU 匿名、查询速率限制、位置证明与 PU 位置隐私。 创新点包括：使用基于格的匿名凭证与 epoch 标签实现每个凭证每个 epoch 限定 k 次不可链接查询；用 ML‑DSA 签名的 AP 位置证明消除 SU 坐标泄露；通过种子平面拉普拉斯偏移一次性发布 PU 记录，使 PU 隐私不随查询次数增长。 所用技术：模块化 LWE/ SIS 基础的匿名凭证、Learning With Rounding（LWR）标签、ML‑DSA 量子安全签名、零知识证明、hash 链、种子拉普拉斯噪声。 实验数据来源于 ns‑3 的 5G‑LENA 与 IEEE 802.11az/NR 信道模型，未使用公开真实数据集。 通过与 PACDoSQ、QLAP、QPADL 等现有后量子方案在查询成本、位置证明成本、通信量以及 SU 通过率和 PU 位置误差等指标进行对比；SPARQ 查询成本约 560 ms（比 PACDoSQ 低 59%），位置证明 0.2 ms（比 QPADL 低 82 ms），通信量 90 KB（比 QLAP 低 148 KB）。 局限性：依赖精确测距假设和 AP–SU 之间的距离测量误差，无法抵御硬件篡改或中继攻击；对 PU 的实时活跃度推断不做保护，且通过增大保护磁盘提升 PU 隐私会导致资源浪费。

---

## 825. HypOC: Hypothetical Output Conditioned Prompting for Ranking-Based Classification

**arXiv ID:** 2612.05954 | [PDF](https://arxiv.org/pdf/2612.05954v1)

**作者:** Benoît Ronval `[一作]` (UCLouvain), Siegfried Nijssen `[通讯]` (KU Leuven)

**关键词:** `Machine Learning` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

提出 HypOC 方法，通过在 LLM 上分别以正负假设进行提示，生成可解释的特征评分，并使用逻辑回归对文本进行排序和分类； 创新点在于①采用双假设提示以抑制 LLM 的谄媚和提示注入；②将 LLM 生成的可解释特征评分与外部线性模型结合，实现无训练、可解释的排名式分类； 使用 LLM 进行假设性输出条件化提示、特征评分、逻辑回归外部分类器、放弃式分类器，并通过 Spearman、AUC 等指标进行评估； 数据集包括 AI 会议提交集（ICLR 2024/2025、NeurIPS 2025）从 OpenReview 构建，以及标准文本分类基准（Rotten Tomatoes、Yelp）； 与 LLM-as-a-Judge、Naive two-steps、LLM Classification、多数类别基线等进行对比，HypOC 在平衡精度、F1、Spearman 相关和 AUC 上均优于基线，并在注入攻击下保持最优； 局限性包括需手工设计特征列表、对 LLM 质量依赖较高、在召回率上仍受谄媚影响，以及仅适用于排名式分类任务且数据往往私有。

---

## 826. Offloading Scientific Workflow Jobs Across Multi-Cluster Environments via Prediction-Based Makespan Simulation

**arXiv ID:** 2612.05917 | [PDF](https://arxiv.org/pdf/2612.05917v1)

**作者:** Niklas Fomin `[一作]` (Technische Universität Berlin), Odej Kao `[通讯]` (Technische Universität Berlin)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Biomedical Data`

开发了SOU工具，利用历史执行回归预测和工作流模拟实现多集群科学工作流作业的动态离线调度 将基于回归的作业运行时间预测与基于模拟的作业选择相结合，按用户指定时间目标自动决定离线作业集合 线性/贝叶斯岭回归预测、工作流模拟、Snakemake插件、GKE计费模型与Kubernetes集群资源管理 两套真实生物信息学工作流：rnaseq-star-deseq2（135个任务）和stained glass（44个任务） 与传统完全离线（PEFO）基线对比，MAPE仅5.9%，绝大多数目标时间被满足，成本降低约40%但平均运行时间略长（约14.8%） 预测误差主要来自资源争用、未建模失败重试及任务运行时间与输入大小不相关时使用中位数预测；时间目标为软约束，未处理异构集群、网络/能耗等指标

---

## 827. Beyond Eigenfunctions: Divergence Principal Functions for Representation Learning

**arXiv ID:** 2612.05914 | [PDF](https://arxiv.org/pdf/2612.05914v1)

**作者:** Ritabrata Ray `[一作]` (Carnegie Mellon University), Pradeep Ravikumar `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Representation Learning` `Contrastive Learning` `Tabular`

本文研究了自监督对比学习中不同损失函数对低秩表示提取的几何影响，提出了失效率一致的分歧主函数（DPF）概念，并通过局部曲率分析解释了不同目标产生不同主函数的原因。 创新点在于将对比损失视为对齐到不同统计几何的低秩分解，提出DPF框架并证明在平滑散度下局部可视为加权谱近似，揭示曲率权重决定主函数。 技术主要包括：分解正对分布与独立基分布的PMI/对数PMI表述，f-散度曲率推导，低秩DPF优化与谱近似，以及实验中使用的指数、RBF、点积参数化和多种对比/分布拟合目标。 使用的实验数据集包括合成的离散空间和连续空间的Legendre核数据，以及附录中的 tabular 真实数据；未使用大型视觉/语言数据集。 通过比较不同目标在相同正对核下的主函数相似度和误差，实验显示在曲率权重差异显著时，InfoNCE、NWJ、KLIEP 等会得到不同的主函数；而在曲率权重近似恒定时，SCL、InfoNCE、NT-Logistic 等在低秩近似上表现相似，平均 MSE 均低于 0.04。 局限性在于曲率理论仅局部二阶，无法解释全局非凸优化行为；单映射点积假设导致 PSD 限制；未覆盖非对比 SSL 方法；缺乏统计效率和下游任务的理论保证。

---

## 828. The Price of Decoupling Recommendation and Exploration in Hybrid Policy Identification

**arXiv ID:** 2612.05912 | [PDF](https://arxiv.org/pdf/2612.05912v1)

**作者:** Kaixiang Wang `[一作]` (Shanghai Jiao Tong University), Jie Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Optimization` `Tabular`

研究混合（离线+在线）策略识别的最优在线样本复杂度，阐明在部分覆盖MDP中耦合与解耦的代价。 引入覆盖面传输几何与残差对偶理论，给出精确的√(L)关键窗口复杂度与解耦价格上限，并证明该上限可由参数无关算法实现。 信息几何、投影双对偶、停时变换、Dirichlet预测马丁格尔、最优流推断与保守规划等技术。 55,500 条已认证的离线轨迹，主要在区间[1/10,9/10]² 的最小分离 MDP 上实验。 与两阶段解耦方案、离线置信下限、AF-Repeat 等方法对比，实验表明在关键窗口下解耦方案成本高出10–200倍，联合算法保持常数级，并随L增大收敛至理论极限。 仅针对有限状态表格MDP，假设已知支持和最小转移概率；未考虑函数逼近或连续状态空间；在极大规模问题中算法的计算复杂度尚未评估。

---

## 829. X-Net: Generative Dense Correspondences for Ambiguity-Aware 6D Object Pose Distributions

**arXiv ID:** 2612.05910 | [PDF](https://arxiv.org/pdf/2612.05910v1)

**作者:** Sebastian Jung `[一作]` (German Aerospace Center), Maximilian Durner `[通讯]` (German Aerospace Center)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Diffusion model` `Score-based Model` `Flow-based Model` `Stochastic Differential Equation` `Image`

提出一种基于流匹配的生成式网络，能够一次性预测完整的像素级 2D–3D 对应图及目标掩码，并通过 PnP 解算得到 6D 目标姿态。 创新点在于：
1) 通过学习对应图的分布而非直接在 SE(3) 上建模，天然捕捉视角依赖的多模态姿态；
2) 无需对称标签或显式多模训练，生成网络可同时输出高精度单姿态与完整姿态分布；
3) 利用单张 RGB 图即可实现高精度姿态恢复与分布推断，弥合了确定性与分布式估计的鸿沟。 核心技术包括：
- 条件流匹配（clean‑state 预测）+ Heun 采样；
- Transformer 变形器，配合 DINOv3 视觉特征；
- 代码/坐标损失（hierarchical coordinate code loss）；
- PnP（SQPnP+RANSAC）求解姿态；
- 通过可见/全景掩码实现无监督的深度细化。 使用的数据集为：
- BOP 核心七个数据集（LM‑O、T‑LESS、TUD‑L、IC‑BIN、ITODD、HB、YCB‑V）
- BOP‑Distrib（T‑LESS 的图像级姿态分布标注）。 与现有单姿态 RGB 方法（ZebraPose、GDRNPP 等）和分布式方法（Corr2Distrib、SpyroPose、LiePose 等）进行比较；
- 在 PBR‑训练的 RGB 方案中，均值 AR 达到 0.744，排名第一；
- 在 BOP‑Distrib 上，单姿态精度 0.808（MPD precision）与召回 0.874，显著优于分布式基线；
- 同时保持单姿态 AR 与最先进方法相当或更优。 局限性：
- 采样过程偶尔会产生外点，尽管使用轮廓一致性检查能部分抑制；
- 需要多次采样（6–128 次）才能获得完整分布，推理时间受限于 denoiser 计算；
- 对极端遮挡或非常规视角时仍可能出现误判；
- 仅支持单实例裁剪，若图像中出现多目标需额外处理。

---

## 830. Giving Sublinear Matching Algorithms a Reality Check

**arXiv ID:** 2612.06127 | [PDF](https://arxiv.org/pdf/2612.06127v1)

**作者:** Dominick Banasik `[一作]` (Rochester Institute of Technology), Yongrui Yu `[通讯]` (University of Michigan)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph` `Benchmark`

本研究在统一硬件平台上实现并对比了多种最大匹配算法（包括Edmonds、Hopcroft‑Karp、Gabow、Yuster以及Goel‑Kapralov‑Khanna和Dani‑Hayes等随机子线性算法），并在随机正则图、随机非正则图、Erdős‑Rényi图等多类图上进行实验； 创新点在于首次系统性地评估了子线性随机匹配算法在实际图实例上的性能，并发现其在大多数情形下与经典确定性算法相当甚至更优，同时通过构造对抗图验证了Dani‑Hayes算法在某些拓扑上的极端慢点； 采用了基于随机邻居查询的随机游走策略、blossom收缩、双重调整以及递归降度等技术，并在Java框架中实现了高效的邻接表存储； 使用生成的三类合成图（随机正则、随机非正则、Erdős‑Rényi）以及构造的对抗正则图，规模从10到10^8，确保不同度分布和稠密度下的实验； 通过在相同输入和硬件上多次运行，比较运行时间、随机查询次数、最长增广路径长度等指标，结果显示Dani‑Hayes和Goel‑Kapralov‑Khanna在子线性时间内与Hopcroft‑Karp/Gabow相当，且在非正则图上往往更快； 主要限制包括缺乏高效的终止判定机制、对极端对抗拓扑的敏感性、以及在高密度图上对内存需求较大，导致这些随机算法尚未适用于真实世界高度不规则图。

---

## 831. RSPrune: Removal-Sensitivity-Guided Visual Token Pruning for Ultra-High-Resolution Remote Sensing MLLMs

**arXiv ID:** 2612.06109 | [PDF](https://arxiv.org/pdf/2612.06109v1)

**作者:** Sihang Zhao `[一作]` (East China Normal University), Jonathan Li `[通讯]` (East China Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark` `Agriculture Related`

提出了一种无训练的中间层视觉标记剪枝方法RSPrune，针对超高分辨率遥感多模态语言模型的高计算开销进行优化。 创新点在于引入查询条件的去除敏感度评估以及空间证据覆盖（SEC）策略，兼顾语义相关性与对后续特征编码的影响，实现更精细的标记选择。 使用了ViT视觉编码器的注意力权重、余弦相似度、分组剪枝和子模优化的贪婪算法等技术，并在Qwen3-VL-8B等LLM上进行无训练剪枝。 在三个遥感VQA基准上进行评测：XLRS-Bench、LRS-VQA和MME-RealWorld-RS。 与14个基线方法（包括GeoLLaVA-8K、UHR-BAT、ZoomSearch、VisionZip、ZOO-Prune、DivPrune等）对比，RSPrune在平均准确率上提升约5.5个百分点，同时在80%剪枝时实现6.43×推理速度提升、55.8% FLOPs降低。 局限性主要体现在对计数任务的性能下降，可能是因为局部覆盖策略忽略了相似邻近目标的区分。

---

## 832. Emergent Symbols or Reasoning Shortcuts?

**arXiv ID:** 2612.06114 | [PDF](https://arxiv.org/pdf/2612.06114v1)

**作者:** Xin Zhang `[一作]` (Texas Tech University), Victor S. Sheng `[通讯]` (Texas Tech University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

研究大型语言模型在推理过程中是否能自发形成符号表示，理论分析并实证验证了“模式读取”与“记忆记号”两种解决方案及其互相转换的可能性。 提出完整的符号有效性定义，证明了推理捷径的存在取决于训练分布覆盖情况，并设计了翻转率、反向测试与干预等新测量方法，同时给出能消除捷径的训练与架构手段。 使用变压器（6/12层GPT‑2结构）和预训练模型Gemma/Llama，结合符号抽取、固定程序、语义损失、互换训练、低秩适配器等技术进行实验，并辅以理论证明与数值模拟。 采用自定义合成规则任务（两规则ABA/ABB），覆盖不同词汇表大小、偏差、层数、宽度；对预训练模型使用英语词对、随机词集以及低秩适配器微调数据。 通过覆盖类型、未见词、翻转率和干预准确率等指标评估模型，浅层模型易出现“示例查找”或“双查找”捷径，深层模型更倾向保留模式；预训练模型在微调后可消除查找捷径，达到100%正确率。 仅考虑单例示例的重复规则、类基预测器和标记查找；未覆盖更复杂规则语言或多token上下文；实验规模有限，未验证更大模型在更长训练下的行为；干预仅在单个token位置实施。

---

## 833. USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education

**arXiv ID:** 2612.06141 | [PDF](https://arxiv.org/pdf/2612.06141v1)

**作者:** Nathan Elger `[一作]`, Paul Sagona `[通讯]` (University of South Carolina)

**关键词:** `Artificial Intelligence` `Generation` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Vision Language Model` `Text` `Image` `Multimodality`

构建并评估USC AIHub共享生成式AI服务，结合Open WebUI、LiteLLM、Ollama与vLLM，在单台配备四张NVIDIA H100 GPU的服务器上为教学与科研提供多模型多接口服务，并系统测评四类典型工作负载（学术问答、代理编程、检索增强生成、视觉理解）的准确率、覆盖率、延迟与吞吐； 创新点在于将多款开源大模型与多种服务框架无缝集成，形成统一的校园级AI平台，并通过实证实验量化不同模型与工作负载之间的性能折衷，首次揭示检索、代理与多模态推理对服务质量的影响； 技术包括：开源模型（Nemotron、GPT-OSS-20B、Qwen、Gemma、Llama）、vLLM、Ollama、LiteLLM、Open WebUI；硬件为四张NVIDIA H100 80 GB GPU；评估脚本、数据集处理与结果可视化工具； 使用的主要数据集：MMLU（六大学科共300题/模型）、HumanEval（164题）、SciQ（300题，分覆盖与外部两组）、六所高校机构文件共96题（含单文、跨文与不可回答三类）、自制视觉数据集（300幅原图＋60幅对比图，共360记录，含图表、工作流、表格三类）； 方法：通过任务成功率（正确/所有请求）、覆盖率（有效回答/所有请求）、延迟（端到端秒数）、检索命中率、agent工具事件数等指标进行横向对比；实验结果显示Nemotron最高任务成功率92.7%，GPT-OSS-20B 91.3%，Qwen在覆盖率上最高95.6%；检索增强显著提升SciQ覆盖率至99%，但对外部问题未提升；HumanEval中直接生成92.1%通过率，Codex仅41.5%；vLLM并发测试表明吞吐量可提升16.8倍，首字延迟随并发级别显著增加； 局限性：实验受模型、推理引擎、GPU分配等因素混杂，难以单独归因；基准集局限于公开或自制任务，未涵盖真实教育情境；代理评估仅在小函数级别，缺乏大型项目验证；检索评估未能证实检索对答案质量的因果作用；视觉任务过于简单，缺乏复杂图像或真实世界数据；并发测试为单次实验、无真实用户负载、未考虑队列与热启动；安全、伦理与隐私评估未深入；

---

## 834. Accounting for Model-Form Uncertainty in Damage Identification Using Experimental Modal Data

**arXiv ID:** 2612.05908 | [PDF](https://arxiv.org/pdf/2612.05908v1)

**作者:** Divyansh Tyagi `[一作]` (Bundesanstalt für Materialforschung und -prüfung), Jörg F. Unger `[通讯]` (Bundesanstalt für Materialforschung und -prüfung)

**关键词:** `Computational Engineering, Finance, and Science` `Time Series`

本文研究了利用实验模态数据，通过嵌入模型误差的贝叶斯推断方法对钢筋混凝土墙进行损伤识别，并评估模型误差对Young模量随机场的不确定性传播。 创新点包括：①采用嵌入参数而非加性差异项来刻画模型误差，使误差不确定性能直接传播到预测结果；②将Young模量空间变化描述为KL随机场并探讨关联长度对识别结果的影响；③比较独立校准与参考信息校准两种Young模量场形式，阐明基准状态的重要性。 技术方法包括：嵌入参数的贝叶斯推断、KL随机场扩展、有限元固有值问题、模态频率与形状的对数正态似然、基于MAC的模态匹配、MAP优化及不确定性传播。 使用了实验测得的钢筋混凝土墙在无损和两级损伤状态下的加速计模态频率与模态形状（9个模态）数据以及对应的裂纹观测。 通过比较全数据与高频子集下的预测分布、频率误差和MAC值评估不同校准方案的性能；嵌入参数方法保持预测不确定性不收敛，避免过度自信，识别的损伤与裂纹位置相符，整体性能优于未考虑模型误差的传统贝叶斯方法。 局限性在于：①未在模态形状中嵌入误差；②模型仅考虑二维截面，缺乏体积裂纹信息；③参考校准需有无损状态基线；④关联长度选择对结果影响较大；⑤未同时估计测量噪声与参数嵌入的不确定性。

---

## 835. HealthOpsBench: Administrative Work in Outpatient Neurology

**arXiv ID:** 2612.06078 | [PDF](https://arxiv.org/pdf/2612.06078v1)

**作者:** Umang Malik `[一作]` (Kairos Health), Aditya Narayan `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Multimodality` `Tabular` `Biomedical Data` `Electronic Health Records` `Benchmark`

本文构建并发布了一个面向医疗行政工作的 benchmark，涵盖 40 个基于真实美国门诊神经科实践的行政任务（授权、计费、转诊等），任务要求代理在 EHR、支付门户、文件系统和 FHIR 服务器等多种接口上查阅散布在文本、扫描和结构化字段中的证据，并生成符合实践需求的输出。 创新点在于：①首次将行政任务与真实病历相结合；②任务来源为真实实践，证据不结构化、来源冲突且缺失；③同时评估代理对计算机界面操作、代码/命令执行以及 API 访问的综合能力；④通过设计二阶评估（完整交付与部分信用）揭示模型在各环节的细粒度表现。 技术实现：使用多模态 LLM（Gemini 4 Neon、Claude Opus 5.5、GPT‑6.2 Astra、DeepSeek V4.1 Flash、Luna、Grok 4.7），每个模型在 agent harness 中拥有 30‑分钟限制、代码/Shell 执行权限、PDF/截图工具、FHER 远程桌面、支付门户、Fhir API、文件系统等接口；此外还开展了 API 访问消除屏幕交互的消融实验。 数据集为去标识化的真实病历记录，涵盖 19 份授权图表（6 传真、13 门户）、12 份计费任务（14 万 remittance 行、2.9 万计费注释）以及 9 份转诊任务（传真图像、FHIR 记录）。总共包含 18,000 名患者记录、1.4 万页扫描、4,526 条传真、140,000 条账单行等。 比较方法：对六个前沿模型在四个工作流（传真授权、门户授权、计费决策、转诊接收）分别计算二元完成率和平均部分信用；最终按四个工作流均等加权得到综合完成率。结果显示 Gemini 4 Neon 最高（46.7%），其次是 Claude Opus 5.5（42.1%）和 GPT‑6.2 Astra（39.6%）。API 消融实验提升了总体完成率至 56%，表明屏幕交互是主要瓶颈。 局限性：①任务选取偏向难度高的案例，未代表典型工作负载；②仅针对神经科实践，跨科室泛化有限；③未验证代理生成的结果是否能真正通过保险支付或提升临床效率；④实验限制为无网络访问、仅使用内部接口，缺少真实外部系统的交互；⑤仅测试六款模型，未覆盖更广泛的 LLM。

---

## 836. Exploration through Splicing

**arXiv ID:** 2612.06076 | [PDF](https://arxiv.org/pdf/2612.06076v1)

**作者:** Itay Hazan `[一作]` (Tel Aviv University), Lior Wolf `[通讯]` (Tel Aviv University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `World Model` `Graph`

提出一种无训练的路径拼接（splicing）操作，通过在多条采样路径相遇处切割并重新拼接生成新的可执行路径，并对多种规划器（VLA、世界模型、扩散规划器、机器人运动规划器）统一实现。 创新点在于：1) 定义了可执行拼接的代数规则（姿态、速度、抓手状态匹配以及剩余间隙闭合）；2) 构造拼接图并通过精确的图搜索（BFS、DP、Viterbi、Dijkstra）获得时间或进度最优的拼接；3) 引入平滑器消除拼接导致的速度突变；4) 将该框架统一应用于多种现有规划器，实现跨方法的无训练提升。 技术手段包括：基于采样路径的轨迹代数、拼接图构造、精确图搜索（BFS/DP/Viterbi/Dijkstra）、Whittaker平滑、以及与训练自由速度提升方法的组合。 使用的数据集包括：RoboCasa厨房任务（13个任务）、OGBench PointMaze和AntMaze（各数百个问题）、Franka Panda仓库场景（150个起点-终点对）以及对应的训练和测试环境。 对比方法采用配对实验（同一随机种子、相同起始状态），评价指标为成功率差异和成功时长。结果显示：在RoboCasa上成功率提升5.6个百分点；在PointMaze上提升11.3个百分点；在Franka Panda的碰撞避免任务中提升13.3个百分点；在VLA与速度提升组合下，成功率进一步提升至8.5个百分点，并进一步缩短任务时长15–20%。 局限性包括：实验仅在仿真环境中进行，缺乏真实机器人验证；当采样路径相似时拼接收益有限；目前仅支持基于位移动作或全状态的拼接，绝对动作的拼接仍需研究；拼接过程需额外计算和判断，虽然开销小，但在极端实时约束下可能受限。

---

## 837. Deviant Machines 2.0: Merton's Adaptations from Conformity to Rebellion in AI Agents

**arXiv ID:** 2612.06139 | [PDF](https://arxiv.org/pdf/2612.06139v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 838. Algorithmic Amplification on X before National Elections in Europe

**arXiv ID:** 2612.06041 | [PDF](https://arxiv.org/pdf/2612.06041v1)

**作者:** Tabia Tanzin Prama `[一作]` (University of Vermont), Przemyslaw A. Grabowicz `[通讯]` (University College Dublin)

**关键词:** `Computers and Society` `Recommendation System` `Explainability and Interpretability` `Text` `Tabular`

对 X 平台 2025 年德国和波兰选举前的默认 For You Feed 进行算法审计，分析政治极端党派在推荐中的可见度与发布量、互动等因素的关系。 首次在同一平台同一时间窗口内比较两国多党制选举的 Feed 结果，揭示极端党派（左翼与右翼）被算法放大显著高于其发文比例，且该放大不受互动量的完全解释。 采用线性回归、非线性梯度提升模型和可解释 AI（SHAP/NDE）对每条推文的 Feed 出现次数进行建模，并引入情绪化语言、标签、验证徽章等内容特征。 使用两国 sock‑puppet 账户抓取的 For You Feed 记录，结合所有议员、跟随者及前 100 名出现频次最高账户的推文数据，共计约 46,697 条（德国）和 90,096 条（波兰）推文。 通过比较带党派信息的线性模型与不含党派信息的模型，发现党派信息能提升 R² 约 2%（德国）和 2%（波兰），而非线性模型将解释度提升至 27%（德国）和 37%（波兰），表明党派特征对 Feed 可见度有显著影响。 受限于仅使用 2–4 个无互动的 sock‑puppet 账户，无法代表普通用户；模型仅捕获部分可见度变异，缺乏平台真实推荐算法的访问；未能区分因果关系、自动化推文与用户参与度的交互效应。

---

## 839. Multilingual classification across the Alzheimer's disease continuum comparing linguistic features with fine-tuned language models

**arXiv ID:** 2612.06063 | [PDF](https://arxiv.org/pdf/2612.06063v1)

**作者:** Yonghua Huang `[一作]` (Universitat Pompeu Fabra), Rui He `[通讯]` (Universitat Pompeu Fabra)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Audio` `Biomedical Data` `Alzheimer's Disease`

在三种语言（英语、中文、希腊语）的图片描述语料上，对健康对照（HC）、轻度认知障碍（MCI）和可疑阿尔茨海默病（pAD）进行三分类，比较了基于特征的梯度提升模型、传统微调的多语言预训练语言模型以及提示式微调模型； 首次系统对比特征工程、传统微调与提示式微调在多语言语音转录文本中的表现，使用多语言池化数据集，并引入 Qwen3-32B 作为“LLM-as-judge”来评估高阶话语特征； 使用梯度提升（Gradient Boosting）、多语言 BERT、XLM‑RoBERTa（base 与 large）、提示式微调（Prompt-based fine‑tuning）、Qwen3‑32B 作为话语评判者，配合 Whisper 语音转写、Stanza 语言处理、fastText 词向量、Mistral 语言模型 perplexity 等技术； 从 TAUKADIAL（英中）、ADReSSo、ADReSS‑M、DementiaBank 英文 Kempler 与 Lu、DementiaBank 中文 Lu、NCMMSC 2021 等 7 个公开语料库收集共 1,019 条图片描述转录文本； 采用 80/10/10 的参与者无交叉划分，评估宏观 F1、准确率、类别 F1 等指标。微调模型宏观 F1 最高为 0.700（XLM‑RoBERTa‑base）或 0.705（多语言 BERT 的提示式微调），均优于仅基于特征的 0.568；按语言划分时，英语表现最好，中文次之，希腊语样本极少导致评估不稳定； 数据集不均匀且希腊语样本极少；短文本限制了话语特征的捕捉；不同语料的转写方式与诊断标准差异导致跨语言迁移受限；缺失的 MMSE 数据和可能的过拟合也限制了结果的普适性；

---

## 840. CADAgentBench: Benchmarking LLM Agents on End-to-End Mechanical Engineering Workflows

**arXiv ID:** 2612.06015 | [PDF](https://arxiv.org/pdf/2612.06015v1)

**作者:** Jiale Liu `[一作]` (Pennsylvania State University), Qingyun Wu `[通讯]` (Pennsylvania State University)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Mesh` `Text` `Benchmark`

本文创建了一个面向大型语言模型（LLM）代理的机械工程工作流程基准，涵盖闭合式零件重建和开放式结构轻量化设计两大任务。 创新点在于：①将真实工业零件和工程标准作为任务来源，并通过尺寸扰动和去标识化降低模型记忆依赖；②提供交互式 CAD 与 FEM 求解器沙箱，允许多轮执行与即时反馈；③设计离线规则校验器，严格验证几何尺寸、质量、视觉一致性和不可见负载的安全系数；④加入防止代理作弊的安全机制，如扰动检验和隔离验证环境。 技术手段包括：Python 脚本化 CAD 工具、3D 渲染引擎、有限元分析（FEM）求解器、Docker 容器化沙箱、规则校验脚本以及多家 LLM 的专用接入层（Gemini、GPT‑6.1、Claude 等）。 数据集来源：约 800 个候选任务，取自公开工业装配、教科书铸件及 55 个工程标准；最终筛选 601 个验证任务，公开 200 个，并保持 401 个私有任务。 评估方法：对 11 个前沿 LLM 代理进行重建成功率、设计可行率、质量奖励（Mass/Visual / Mass Efficiency）及最终判定。顶尖模型整体达 75% 成功率，重建与设计两轨道各有领先者；成本与时间分析显示高性能模型成本更高但效率更佳。 局限性：①对密集二维绘图的解读仍是瓶颈，模型往往误读尺寸或特征；②设计代理往往在可见检查上过度优化，导致隐藏负载失败；③任务覆盖范围虽广，但仍未囊括所有工业应用场景；④评测依赖离线校验，未能涵盖实际制造过程中的多物理耦合问题。

---

## 841. StyleWarp: Phase-Aligned Gait Models for Stylized, Velocity-Controllable Robot Locomotion

**arXiv ID:** 2612.06111 | [PDF](https://arxiv.org/pdf/2612.06111v1)

**作者:** David Müller `[一作]` (Disney Research Imagineering), Moritz Bächer `[通讯]` (Disney Research Imagineering)

**关键词:** `Robotics` `Robotic Intelligence` `Auto Encoder` `Reinforcement Learning` `Time Series` `Sequential`

提出了一个两阶段框架，通过学习相位warp对稀疏步态周期进行对齐，生成连续速度可控的运动参考，并用强化学习策略跟踪这些参考，实现多形态机器人的可爱且可控的步态。 首次将可学习的相位warp与编码-解码式步态模型结合，使不同周期、相位和接触时序的示例能够对齐，从而生成平滑、风格一致的运动参考，并与RL结合实现精确速度跟踪。 使用多层感知机编码器-解码器、基于傅里叶展开的相位warp、正则化与前向动力学损失训练步态模型，随后采用PPO强化学习在仿真中学习跟踪策略，并结合相位率、接触概率等多维奖励。 训练数据来自迪士尼研究的BDX、Olaf、四足机器人手工动画步态，以及从100STYLE数据集中抽取的五种人类风格的运动，还使用SMPL humanoid的运动捕捉数据。 与RBF混合（原始相位和DTW对齐）以及ReGAIL对比，评估重建误差、速度跟踪误差、接触一致性等指标；实验显示本方法在重建、速度跟踪和接触一致性上均优于基线，并在三种机器人上实现了硬件部署。 该框架仅能处理同一风格的步态周期，无法同时学习多种风格；若输入包含不同风格或同一命令下的多样化示例，模型会产生混合风格并失去一致性。

---

## 842. Uniform Subexponential $\mathsf{TC}^0$-Frege Refutations of CNFs

**arXiv ID:** 2612.06123 | [PDF](https://arxiv.org/pdf/2612.06123v1)

**作者:** Yuya Uezato `[一作]` (CyberAgent, Inc.), Sho Sonoda `[通讯]` (RIKEN)

**关键词:** `Logic in Computer Science`

本文给出了一个确定性算法，能够在子指数时间内为任意不可满足的 CNF 产生一个深度受限的阈值 Frege（TC^0‑Frege）证明，证明长度与运行时间均在 2^{o(n)}（固定宽度）或 2^{O(m/log log m)}（总字面量数 m）以内。 创新点包括：
• 将 SAT 的计数问题通过有符号求和与平方和恒等式转化为阈值 Frege 证明；
• 利用矩阵行列式的度数约束和块级消除技术，实现对大规模 CNF 的高效证明写作；
• 在 Lean 4 + Mathlib 上完成了完整的形式化证明与证明写作器的实现；
• 展示了 TC^0‑Frege 对 Hitting 系统的多项式模拟，以及对随机 3‑CNF 的上界证明。 主要技术手段包括：
• 有符号算术与平方和分解；
• 矩阵行列式的度数上界与行列式求和技术；
• 阈值门与无穷 fan‑in 连接的形式化；
• 递归式块级求和与前缀基底方法；
• 形式化证明系统（Lean 4、Mathlib）与自动证明写作机。 实验和验证使用的主要数据集为：
• 随机生成的 3‑CNF（密度为常数），用于检验随机实例上证明的可行性；
• 固定宽度 CNF（如 3‑CNF）用于评估子指数时间与证明长度；
（并未使用机器学习或外部数据集）。 比较方法：
• 与传统分辨率（Resolution）/树形分辨率（Tree‑Resolution）相比，证明长度与运行时间均降低到子指数级；
• 与 Sum‑of‑Squares（SOS）证明相比，证明规模指数级低（SOS 需要 2^{Ω(n)} 乘子）；
• TC^0‑Frege 对 Hitting 系统实现了多项式模拟，优于先前的 Extended Frege 方案。性能：证明深度常数级（≈4544 层），证明长度与运行时间满足上述子指数上界。 局限性：
• 证明深度仍相对较大（≈4544 层），尚未实现更浅的 TC^0‑Frege 证明；
• 对非定宽 CNF 的上界为 2^{O(m/log log m)}，尚未突破到多项式级别；
• 形式化工作量巨大，证明写作机实现成本高；
• 目前仅适用于阈值 Frege，无法直接推广到更弱的证明系统。

---

## 843. DuetCrafter: Agentic Hybrid 3D Modeling with Geometric Tools for High-Fidelity Mesh Generation

**arXiv ID:** 2612.06105 | [PDF](https://arxiv.org/pdf/2612.06105v1)

**作者:** Jiarui Liu `[一作]` (Hong Kong University of Science and Technology), Ping Tan `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Vision Language Model` `Agentic AI` `Diffusion model` `Image` `Mesh`

本文提出了一种混合代理式 3D 模型框架，结合多视角视觉规划、可直接操作的几何工具和关系感知的编排器，实现从参考图像生成结构化、细节丰富的 3D 资产。 创新点包括：将本地 3D 生成作为原语并与代理决策耦合；层次化多视角规划以实现跨部件空间一致性；基于渲染的接触区域对齐和 ARAP 变形以修正几何冲突；以及利用离散化本地模型蒸馏提升推理效率。 技术手段涵盖：VLM 生成多视图图像、图像条件下的 3D 扩散模型、渲染基接触区域对齐、ARAP 变形、Typed Assembly Relations、依赖感知执行与四步本地生成蒸馏。 使用了由多种复杂对象构成的自建基准数据集（包含多类任务和不同复杂度的参考图像），并在此基准上评估性能；同时与公开的部分级别生成数据集（如 PartCrafter、FullPart 等）进行对比。 通过与 Procedura、Articraft、PartBloom、img2threejs 等基于代理的流程以及 PartCrafter、PartPacker、OmniPart、FullPart、FlexPart 等基于部分的生成器在 CLIP-T/CLIP-I/SigLIP-2-I、VLM Judge（Geo、Aes、Sem）等多项指标上进行比较，实验结果表明该方法在几乎所有指标上均取得最高分，显著优于纯程序化和单独的部分级别生成方法。 主要局限包括：VLM 在薄或杂乱部件上对接触区域的标注可能出现误识；ARAP 在严重穿插场景下难以自动给出合适的变形约束，导致修复不当；整体框架对大量几何冲突的快速反馈和更细粒度的蒸馏集成仍需进一步改进。

---

## 844. Scaling Neural Network Verification with Distributed $αβ$-CROWN

**arXiv ID:** 2612.06067 | [PDF](https://arxiv.org/pdf/2612.06067v1)

**作者:** Lei Huang `[一作]` (University of Illinois at Urbana-Champaign), Huan Zhang `[通讯]` (University of Illinois at Urbana-Champaign)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Image` `Multimodality` `Benchmark`

在多GPU环境下，提出 Distributed αβ-CROWN，能够并行执行 CROWN、α-CROWN 的线性约束传播，并实现可扩展的 Branch‑and‑Bound 搜索，从而显著缩短神经网络验证时间。 创新点包括：① Objective‑Parallel CROWN（按目标行划分并行），② Parallel α‑CROWN（梯度检查点+优化器状态分片），③ Scalable BaB（全局前沿、动态批大小、异步流水线），以及把控制面与数据面分离的 D3L。 技术手段：多GPU数据并行、梯度检查点、分层式域列表、动态批量调度、异步多线程流水线、Ray 对象存储、全局 LIFO 前沿管理。 使用的数据集/任务包括：Lyapunov 神经控制器（Cartpole、2D‑quadrotor）、VNN‑COMP 基准（CIFAR‑100、TinyImageNet ResNet、ViT）、VGGNet 目标网络，以及 450M 参数的 vision‑language‑action 模型 SmolVLA。 与单GPU αβ‑CROWN 对比，32 GPU 上 Lyapunov 控制器从 2 天降至 90 分钟（≈30×加速），VGGNet 上 CROWN 从 600 秒降至 22 秒（≈27×加速），SmolVLA 上 bound 计算提升 20×；在 VNN‑COMP 里，32 GPU 上最长搜索实例可提升 24×，最短实例 12×，整体速度提升接近线性，域访问次数几乎不变。 局限性：① 对极大网络仍存在显存瓶颈，α‑CROWN 在单GPU上容易溢出；② BaB 的动态搜索树导致前沿宽度不均衡，仍需更智能的负载均衡；③ 需要多节点集群和高带宽网络，单机可扩展性受限；④ 代码对 Ray 和特定 GPU 体系结构依赖，移植性受限。

---

## 845. Not Affected, Says Who? An Empirical Study of the Transparency and Verifiability of Vulnerability Exploitability eXchange (VEX) Claims

**arXiv ID:** 2612.06042 | [PDF](https://arxiv.org/pdf/2612.06042v1)

**作者:** Naveen Babu Narayanan Nair `[一作]` `[通讯]` (Independent Researcher), Naveen Babu Narayanan Nair (Independent Researcher)

**关键词:** `Software Engineering` `Explainability and Interpretability` `Text`

本文对 Red Hat、SUSE 与 Ubuntu 三大 Linux 发行版公开的 VEX 文档进行大规模挖掘和分析，评估其“未受影响”声明的可解释性、跨供应商一致性、可验证性与时间稳定性。 创新点在于首次构建全量 VEX 数据集并实现可复现的挖掘管道，同时提出规则化编码方案、跨供应商对比指标以及针对可验证性与撤回机制的实证检查。 采用了开源的 VEX 解析管道（支持 CSAF 与 OpenVEX），规则化文本编码、抽样验证、版本匹配、日志分析与统计检验等技术。 使用了超过 108 M 条产品级“未受影响”声明、94 k CVE 及 281 k 以上文件删除记录，涵盖 Red Hat、SUSE 与 Ubuntu 的完整公开 VEX 仓库。 通过对比同一 CVE 与同一源软件包的声明，计算一致率（71–91%）与不一致率（9–29%），并对可验证的“组件不存在”声明进行事实检查，发现 Ubuntu 的 0.48% 误报，Red Hat 的 99.4% 声明指向已发布包，难以验证。 研究局限包括只覆盖三家 Linux 发行版、验证样本仅为单位注解员、未对版本差异做深入校验、对删除文件内容不可检索，以及对供应商内部流程的假设。

---

## 846. PlanSimArt: Image-Grounded Structural Planning with a Multimodal Large Language Model for Simulation-Ready Articulated Asset Generation

**arXiv ID:** 2612.06124 | [PDF](https://arxiv.org/pdf/2612.06124v1)

**作者:** Xiaoye Wang `[一作]` (National University of Singapore), Danda Pani Paudel `[通讯]` (INSAIT, Sofia University St. Kliment Ohridski)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Mesh` `Benchmark` `Physics Related`

本文提出了单张图像驱动的全流程框架，能够生成具有完整几何、部件分解、关节运动参数以及物理属性的可直接用于物理仿真的三维 articulated 资产。 核心创新包括：①先使用多模态大型语言模型（VLM）生成粗略的结构化计划（部件语义、三维布局、关节、物理属性），②再用并行查询式几何解码器将该结构化信息与图像特征融合，生成整体物体的占据网格；③在训练阶段引入结构化上下文腐蚀与轮廓监督，强制几何解码器对视觉证据进行依赖，从而兼顾几何精度与属性预测。 技术手段包括：ShapeLLM-Omni 作为 VLM，Q‑Former 样式并行几何解码器，DINOv3 图像编码器，冻结的 OmniPart 生成器（用于细部几何合成），VQ‑VAE 代码表，结构化上下文腐蚀与轮廓监督，SAM3 进行自动 2D 部件掩码生成。 使用的主要数据集为 PhysXNet 与 PhysX‑Mobility，测试集共 1,310 个对象（PhysXNet 955 + Mobility 355），训练集约 31,412 个对象、785,300 张图像‑对象对。 在与 PhysX‑Anything、PAct、Articulate‑Anything、URDF‑Anything+、URDFormer 等同类方法同一基准（F‑score、Chamfer Distance、PSNR、物理属性、关节质量等）下进行评估，结果显示 PlanSimArt 在几何重建精度、部件布局准确率上均位列榜首，物理属性和关节预测保持竞争力；同时相比 PhysX‑Anything，训练计算量约 5 倍少、推理时间约 20 倍快。 局限性包括：若 VLM 给出的结构化计划不准，几何解码器仍可能受到误导；对极其复杂或超过 50 个部件的对象表现尚未充分验证；依赖 Frozen OmniPart 生成器限制了细部几何的可定制性；以及对低质量或遮挡严重的输入图像时，视觉监督的有效性可能下降。

---

## 847. StageGate-RSI: Stage-Decoupled Attribution and Statistically Gated Recursive Self-Improvement for Agentic Vulnerability Discovery

**arXiv ID:** 2612.06134 | [PDF](https://arxiv.org/pdf/2612.06134v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 848. Compositional Symbolic Reasoning for Diffie--Hellman Group Operations

**arXiv ID:** 2612.06040 | [PDF](https://arxiv.org/pdf/2612.06040v1)

**作者:** Eloise Christian `[一作]` (Rochester Institute of Technology), Edward V. Zieglar `[通讯]` (National Security Agency)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文在Cryptis协议逻辑中加入了Diffie–Hellman群组运算及其指数域运算，并给出了足够的安全条件，使得协议可以在符号模型下安全发送；随后利用该逻辑完成了HMQV和OPAQUE协议的完整符号安全证明；其中对OPAQUE的离线猜测攻击给出了新的游戏式定义； 核心创新是：①将DH乘法、逆运算及指数域运算（加、减、乘、逆）以自由代数的方式嵌入到Cryptis的术语代数中；②设计了可组合的公有性判定规则（Pub‑Exp系列），确保这些运算的安全使用；③将离线猜测安全重新表述为可在Cryptis中验证的游戏，绕过其不支持等价性属性的限制； 技术上依托Coq/Rocq和Iris分离逻辑实现协议编程语言，使用手写或AI辅助（Claude Code）生成代码和证明脚本，利用自由代数、归一化函数及分离逻辑资源管理实现公有性判定； 并未使用外部数据集，所有验证基于协议规范本身（HMQV、OPAQUE），仅通过符号代数推导得到证明； 与Tamarin的比较显示：在抽象OPRF模型下，Tamarin可在几秒/几百MB内验证所有属性；但在具体OPRF模型（包含指数逆运算）时，Tamarin因内存溢出无法完成；而Cryptis在四核4GB内存、4个并行编译任务下，整个验证耗时8.5分钟，峰值内存15.7GB，证明可在有限资源下完成； 局限性包括：公有性判定规则对某些常见协议（如ElGamal、Schnorr签名）不够宽松；无法直接证明等价性攻击（离线猜测）只通过游戏方式近似；实现仍需手写或高成本AI协助；符号模型无法捕捉实际群结构缺陷（如小阶、无效曲线点）。

---

## 849. Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs

**arXiv ID:** 2612.06029 | [PDF](https://arxiv.org/pdf/2612.06029v1)

**作者:** Harel Mendelman `[一作]` (Technion Israel Institute of Technology), Alona Golts `[通讯]` (Amazon Web Services)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `Text` `Graph` `Benchmark`

提出一种无训练的并行解码器GRID，利用有效电阻（Effective Resistance）在注意力图上评估掩码位置间的多跳依赖，从而挑选可并行解码的token 创新点在于将多跳图连通性引入依赖感知解码，使用参数无关的有效电阻聚合直接与间接路径信息，并在Dep‑Bench上证明多跳信息随深度提升而显著提升性能 技术包括：注意力图构建与sink过滤、对注意力图做对称化、基于模块化的度期望去噪、求拉普拉斯伪逆计算有效电阻、归一化耦合阈值与基于置信度的贪心选取 使用自定义的Dep‑Bench（5个数据集，4种图结构）验证多跳效应；公开的ParallelBench（17任务，3类）和四大代码/数理基准（HumanEval、MBPP、GSM8K、MATH）与多种MDM模型（LLaDA、Dream等）进行对比 与DAWN等直接注意力耦合、EB‑Sampler、Fast‑dLLM、PUNT等方法比较，GRID在ParallelBench的95%质量阈值下，Text‑Writing类可达×2步速率提升；在四大基准中，GRID在16个模型‑任务组合上平均提高7.6%–11.1%的速度，同时保持或略高的准确率，且使用的解码步数最少 局限性包括：注意力仅为依赖的近似代理，缺乏方向性；对大块尺寸下的有效电阻求逆运算复杂度为O(|M|³)，虽在B=32时占比0.4%但在更大块下难以扩展

---

## 850. A Two-Stage LLM-Driven Generalized Framework for Joint Order-Rack Optimization in RMFS

**arXiv ID:** 2612.06025 | [PDF](https://arxiv.org/pdf/2612.06025v1)

**作者:** Hao Chen `[一作]` (Beijing Institute of Technology), Fang Deng `[通讯]` (Beijing Institute of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Robotic Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Tabular`

本文提出了一种两阶段LLM驱动的通用框架，用于机器人移动履行系统(RMFS)中订单与货架的联合优化，先通过智能推理生成初始分配，再通过可验证的后置优化实现约束修复与目标改进。 创新点在于：①设计了一套无情景分支的四步提示策略，使框架可同时适用于完整订单分配与部分订单分配两种需求情形；②引入可确定性验证器与LLM驱动的修复/改进模块，保证解的可行性并主动改进目标；③将LLM与传统搜索、约束检验相结合，形成从生成到优化的闭环流程。 技术方法主要包括：使用大型语言模型（GPT‑5）进行智能推理与文本生成；beam search + 规则剪枝实现关键货架压缩；结构化提示指导LLM进行错误修复、冗余剔除、集合替换和订单交换；Python 3.13 实现实验框架，并利用 Gurobi 作为最优基准。 实验数据集为 50 条人工生成的测试案例，覆盖 10 种配置（订单数 20–100、货架数 6–36、SKU 类型 50–150、工作站数 2/4），每配置随机生成 5 个案例，分别对应完整订单和部分订单两种情形；同时使用 Gurobi 求解器得到最优解。 与 Gurobi 最优解比较，评估指标为平均货架访问次数与最优差距。框架在 8/10 配置上实现零最优差距，其余两配置平均差距分别为 8.3% 与 9.1%；所有最终输出均通过确定性验证器验证为可行，显示出良好的实用性能。 局限性包括：①关键货架压缩阶段对部分订单情形的保守处理可能导致最优货架–订单组合被排除；②高度依赖 LLM 的质量与提示设计，存在可解释性与稳定性挑战；③目前仅验证两种订单分配情形，未涵盖更复杂的 RMFS 任务调度与货架重定位；④缺乏理论可行性或最优性保证，需进一步研究更智能的压缩与搜索策略。

---

## 851. Polynomial-Time Generalized Sorting via Compressed Error Isolation

**arXiv ID:** 2612.06121 | [PDF](https://arxiv.org/pdf/2612.06121v1)

**作者:** Brendan Mumey `[一作]` `[通讯]` (Montana State University), Brendan Mumey (Montana State University)

**关键词:** `Data Structures and Algorithms` `Graph`

提出一种随机多项式时间算法，在已知图中只允许沿图边比较且结果保证为Hamilton路径的前提下恢复全序，期望比较次数为O(nlog⁴n)。 核心创新在于压缩误差隔离技术：通过采样星形子图、使用已认证的两边路径排序中心并采用贪心邻域覆盖压缩中心列表，从而在多项式时间内替代指数级的排列搜索。 使用的主要技术包括：随机采样与误差检测、星形子图查询、二部图中的误差邻居标记与评分、拓扑排序与贪心压缩、预测修复定理（Lu等）以及多阶段递归的误差隔离与后退边集合构造。 本工作为理论研究，不依赖实际数据集，算法的分析和证明基于任意满足Hamilton路径假设的无向图。 与之前仅给出期望O(nlog⁴n)比较但未给出多项式时间实现的Khanna等工作相比，本算法在多项式时间内实现同样的比较上限；实验或实际对比未做，理论复杂度为O(nlog⁴n)比较和多项式时间。 限制主要在于仍需满足Hamilton路径的先验假设，且算法中出现的高阶对数因子（log⁴n）可能在实际规模下导致较大常数开销；未提供对非Hamilton路径实例的改进。

---

## 852. S$^2$Mem: From Sparse Cues to Decision-Relevant Memory in Vision-Language-Action Models

**arXiv ID:** 2612.06133 | [PDF](https://arxiv.org/pdf/2612.06133v1)

**作者:** Jiahang Bai `[一作]` (Jilin University), Yixing Gao `[通讯]` (Jilin University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Contrastive Learning` `Video` `Text` `Multimodality` `Sequential`

设计并实现了一个内存框架，能够在视觉-语言-动作 (VLA) 模型中持续保留、解释并主动利用过去的视觉证据，从而解决长时程操作中因信息稀疏而导致的决策模糊问题。 创新点主要包括：
- Multi‑Scale Event Memory：通过视觉‑运动事件选择器和动态关键帧库，在帧被驱逐前结合视觉特征与运动历史决定是否保留关键帧；
- Representation‑Preserving Adaptation：采用 LoRA 仅更新 VLM 的语言部分，同时完全训练动作专家，既保留了预训练视觉‑语言语义，又不牺牲动作学习能力；
- Masked Past‑Event Reconstruction：对查询进行监督，让其恢复被掩码的历史帧的冻结 DINOv2 特征，从而弥补稀疏动作监督的缺失；
- 无需辅助 VQA 或子任务文本监督，直接从演示中学习历史依赖。 使用的技术包括：
- 视觉‑语言模型 DM0.5 作为基础；
- DINOv2 用于冻结的视觉特征提取；
- LoRA（低秩适配）用于 VLM 适配；
- 离散余弦变换（DCT）对本体感知历史进行压缩；
- 关键帧库与多尺度事件选择器；
- 隐式掩码重建损失与流匹配（flow‑matching）策略；
- 机器人演示数据的动作与视觉序列采样。 实验使用的数据集包括：
- RoboTwin‑MeM（8 种双手任务）
- RMBench（9 种 M(1) 与 M(n) 记忆需求任务）
- 真实机器人任务：Mobile ALOHA 与 DOS W1 上的 7 种设置（包括 OOD 设置）
- 每个任务 50 条演示，评估 50 条种子（或对应的真实机器人试验次数）。 与多种基线（Mem‑0、MemER、π_0.5、MemoryVLA、EventVLA 等）进行对比。我们的系统在
- RoboTwin‑MeM 上取得 96.3%（比 EventVLA 提升 21.1pp），
- RMBench 上取得 85.3%（比 EventVLA 提升 17.5pp），
- 真实世界 7 种设置上平均 80.9%（比 EventVLA 提升 41.4pp）。
控制消融实验进一步证明：多尺度事件记忆、LoRA 适配与掩码重建各自贡献显著，且三者组合可实现最优性能。 局限性包括：
- 对演示数据的依赖仍然较高，只有 50 条演示时性能已接近最优；
- 对关键帧选择与掩码定位的超参数需要手工调节；
- 在运动历史不足或视觉特征不稳定的场景中，事件选择器可能失效；
- 虽然不需要 VQA/文本监督，但在更复杂语义推理任务中可能仍需更丰富的监督信号。

---

## 853. Can Registry Revision Histories Improve Point-in-Time Forecasts of Clinical Trial Progression?

**arXiv ID:** 2612.06081 | [PDF](https://arxiv.org/pdf/2612.06081v1)

**作者:** Joonhyuk Cho `[一作]` (Massachusetts Institute of Technology), Andrew W. Lo `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Machine Learning` `Large Language Model` `Tabular` `Text` `Time Series` `Biomedical Data`

通过重建每个季度结束时的 ClinicalTrials.gov 记录点时间版本，并结合结构化修订历史，构建模型预测试验完成或提前终止的公开报告，显著提高了不同预测时长的准确性。 创新点在于首次系统地利用完整的版本修订历史（包括字段级时间、方向和幅度）来提升预测，而非仅依赖当前快照；同时提出了针对运营历史的可解释摘要，证明其几乎能恢复大部分性能。 技术方法包括：① 点时间版本重建与反向追踪；② 多分类 XGBoost 预测器；③ 多项式逻辑回归生成协议文本的嵌入概率；④ 基于 LLM 的条目级分类（可选）；⑤ 对历史事件进行七种类型归一化编码。 使用了 2.80 百万个点时间试验季度（覆盖 2008–2026 年的 255 479 例临床试验）以及其所有公开版本与时间戳，构成了训练、验证与 2018–2024 年的 held‑out 评估集。 与仅使用当前注册字段及协议文本的基线相比，加入结构化历史在 12 个月预测中将三类 Brier 损失降低约 1.06 %（95 % 置信区间 0.98–1.15 %），并在早期终止的 AUROC 与平均精度上提升 0.015–0.018；此增益在 6–36 个月范围内逐步递减。 主要限制包括：① 评估目标是公开报告而非实际临床事件，可能受报告延迟影响；② 采用估计的发布时间戳导致某些修订时间不精准；③ 结果可能不适用于新注册、被动或暂停的试验；④ 预训练模型可能已知部分终止信息，难以排除前瞻性偏差；⑤ 对真实在线部署的可转移性尚未验证。

---

## 854. Autonomous Archery with a Humanoid Robot

**arXiv ID:** 2612.06032 | [PDF](https://arxiv.org/pdf/2612.06032v1)

**作者:** Brooke Zita Vrbanic `[一作]` (Laurentian University), MengCheng Lau `[通讯]` (Laurentian University)

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Convolutional Neural Network` `Image`

开发并测试了人形机器人Polaris在室内环境下通过ROS1与YOLOv9实现的全自主射箭系统，完成目标检测、姿态校正、弓弦拉绳与箭矢发射的完整流程。 创新之处在于将实时目标检测与运动控制紧密耦合，利用有限状态机与时间同步逻辑，使得人形机器人能够在动态目标旋转下实现可重复且精准的体育任务。 采用的技术包括ROS1框架、Dynamixel伺服驱动、YOLOv9目标检测网络、OP3 Action Editor动作编辑以及基于Python/C++的状态机控制。 文中未使用公开数据集，仅在实验室自定义的旋转靶标上实时训练并测试YOLOv9模型，收集的检测数据直接用于控制决策。 通过在三组不同旋转速度（30、50、70 rpm）下多次实验，比较命中率、延迟与电压影响，结果显示在30 rpm时命中率80%，50 rpm时60%，70 rpm时0%，从而展示了系统在速度范围内的性能与局限。 主要局限包括感知延迟导致高速度下预测失准、伺服电压变化影响动作稳定性、动力学负荷导致扭矩超限以及整体系统对目标速度的鲁棒性不足。

---

## 855. A Hybrid Vision Framework for Autonomous Driving in the FIRA Urban Challenge

**arXiv ID:** 2612.06035 | [PDF](https://arxiv.org/pdf/2612.06035v1)

**作者:** Walter Iran Amador Valenzuela `[一作]` (Laurentian University), Meng Cheng Lau `[通讯]` (Laurentian University)

**关键词:** `Robotics` `Autonomous Driving` `Object Detection` `Convolutional Neural Network` `Image` `Video`

提出并实现了一个轻量级混合视觉框架，在AGILEX LIMO平台上仅利用RGB流和CPU即可完成FIRA Urban Challenge的车道跟踪、交通标识识别、路口处理和障碍物规避。 将经典HSV颜色分割与YOLOv8n目标检测结合，并设计层级有限状态机统一感知、决策与控制；同时实现了在嵌入式CPU上稳定运行的全功能系统。 使用HSV分割、三角形安全区判定、PD控制器、YOLOv8n目标检测、ROS2通信、双层FSM及路径恢复算法等技术。 构建自制的518张图像数据集，包含六类交通标识（Stop、Forward、Left、Right、No Entry、Dead End），用于YOLOv8n训练与验证。 通过对比AprilTag与YOLOv8n在同一环境下的检测准确率、鲁棒性、CPU帧率进行评估：YOLO在遮挡、照明与视角变化下表现更稳健，帧率约13-16 FPS；AprilTag在完整标记可见时准确率和距离估计更优，帧率约30 FPS；整体系统平均处理速率为14.5 FPS。 YOLO检测速度低于fiducial，缺乏精确距离估计；在完全遮挡或极端视角时性能下降；未实现语义分割和深度估计，路径规划能力有限。

---

## 856. An $Ω(n^{7/5})$ Randomized Query Lower Bound for Monotone Graph Properties

**arXiv ID:** 2612.06110 | [PDF](https://arxiv.org/pdf/2612.06110v1)

**作者:** Xiaoming Sun `[一作]` `[通讯]` (Chinese Academy of Sciences), Xiaoming Sun (Chinese Academy of Sciences)

**关键词:** `Computational Complexity` `Graph`

证明任意非平凡单调图属性的随机查询复杂度至少为Ω(n^{7/5})，并给出零误差随机算法的同样下界。 提出一种将二分图属性下界提升到一般图属性的新框架，结合Yao度数界、Hajnal包装框架以及棋盘边界与角提取技术，将之前的Ω(n^{4/3})下界提升至Ω(n^{7/5})。 使用度数界、包装（packing）技术、双重证书（dual certificate）、概率打包、棋盘边界约束和角提取（corner extraction）等方法，并借鉴Yao、Hajnal、Chakrabarti–Khot等研究成果。 无实验数据集，论文完全基于理论证明与复杂度分析。 与先前的Ω(n^{4/3})、Ω(n^{4/3}(log n)^{1/3})等下界相比，本工作在所有非平凡单调图属性上取得了更强的Ω(n^{7/5})随机查询复杂度下界。 本研究仅改善随机查询下界，仍未达到AKR猜想提出的Ω(n^2)目标；零误差下界与随机下界同样仅提升到Ω(n^{7/5})；且方法仅适用于单调、简单无向图属性，对非单调或特殊图结构仍需进一步研究。

---

## 857. RAPID: How to distill models in-domain (fast)

**arXiv ID:** 2612.06138 | [PDF](https://arxiv.org/pdf/2612.06138v1)

**作者:** Felix B. Mueller `[一作]` (University Göttingen), Timo Lüddecke `[通讯]` (University Göttingen)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Knowledge Distillation` `Computational Efficiency` `Domain Adaptation` `Transformer` `Image`

本文提出一种基于视觉基础模型的高效蒸馏方法RAPID，能够在低算力与少量域内数据下快速训练出高性能的专用ViT小模型。 创新点在于将多层特征蒸馏、渐进分辨率缩放与令牌丢弃相结合，既实现了显著的计算节省（约5-6倍），又在域内蒸馏中逼近或超越4倍大模型的性能。 技术采用纯特征蒸馏、余弦相似度损失、分层梯度归一化、多分辨率训练、令牌随机丢弃和逐层监督。 数据集涵盖ImageNet-1k用于通用蒸馏，以及四个细化领域（植物、鸟类、生态、航空）的专用数据集，规模从7k到197k张。 与Proteus、CosPress及Logit KD等SOTA蒸馏方法对比，RAPID在ImageNet、细粒度分类、语义分割等任务上实现了相同或更优性能，同时在低算力预算下（如0.08 EFLOP）大幅领先。 局限性包括：需在非层次化ViT上使用令牌丢弃，对非ViT架构不直接适用；每个领域需单独训练一个学生模型，且未在远离教师训练域的医学、遥感等领域进行验证。

---

## 858. Celeritas: Architecture-Aware FHE Kernel Generation Across Diverse GPUs

**arXiv ID:** 2612.06132 | [PDF](https://arxiv.org/pdf/2612.06132v1)

**作者:** Siddharth Jayashankar `[一作]`, Christos Kozyrakis `[通讯]`

**关键词:** `Cryptography and Security` `Computational Efficiency` `Safty and Privacy` `Benchmark`

针对不同GPU架构和融合核形状，构建了一个自适应CKKS-FHE后端，自动生成针对目标GPU优化的CUDA核； 提出了多项架构感知的优化技术，包括地址消融、基于范围追踪的模运算、压缩Shoup乘法、FP16 Tensor Core精确基底转换以及针对核形状的多种变体； 使用GPU性能分析与微基准，结合CUDA指令级别的优化、Tensor Core仿真、位操作加速FP16转换、以及动态选择合适的运算路径； 评估基准涵盖CKKS bootstrapping、ResNet-20/50、BERT-Base、Llama3-8B、ResNet-20、HELR等公开任务； 与Cerium、Cheddar、Theodosian等现有实现进行对比，单GPU上bootstrapping速度提升1.3-2.1×，B300单核bootstrapping低于7ms，VR200低于5ms，应用加速幅度达到1.8-2.2×； 主要局限在于：仅针对NVIDIA GPU；对NTT仍使用vector core，未充分利用Tensor Core；对其他FHE方案的适配需要进一步工作；对极端大规模多GPU系统的扩展性仍待验证。

---

## 859. PQCMigrate-Bench: Can LLM Agents perform Real-World Post-Quantum Cryptographic Migrations?

**arXiv ID:** 2612.06106 | [PDF](https://arxiv.org/pdf/2612.06106v1)

**作者:** Krishna Upadhyay `[一作]` (Louisiana State University), Umar Farooq `[通讯]` (Louisiana State University)

**关键词:** `Cryptography and Security` `Benchmark` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

构建了 PQCMigrate-Bench 基准，收集了 22 个真实的后量子密码迁移任务，并用 GLM 5.3 Flash 与 GPT‑6.2 Sol 这两款 LLM 通过 ReAct‑style 代理在无网络环境下完成迁移，评估其迁移效果与兼容性。 ①将后量子密码迁移抽象成可测任务并引入隐藏测试，②通过组件级别的 stub 变体实现错误归因，③展示 LLM 迁移过程中对兼容性和回退机制的局限性。 使用大型语言模型（GLM 5.3 Flash、GPT‑6.2 Sol）与 ReAct‑style 交互式代理、隐藏测试（regression & change‑specific）、组件 stub 变体、自动化构建与测试流水线。 PQCMigrate‑Bench：22 个迁移任务，来源于 17 个开源仓库，覆盖 9 种编程语言（包括 Go、Rust、Python、C# 等），涉及 ML‑KEM、ML‑DSA、SLH‑DSA、Kyber、Falcon 等后量子算法；此外使用 GLM‑Flash 与 GPT‑Sol 作为评测模型。 对比方法：每个任务仅做一次 LLM 尝试，记录工具调用次数、API 成本、构建/测试通过率；性能表现为 GPT‑6.2 Sol 解决 12/22（55%）任务，GLM 5.3 Flash 解决 11/22（50%）任务；组件层面 GPT 通过 67% 组件测试，GLM 通过 57%。 局限性包括：①仅选取能复现构建与测试的任务；②可能包含在模型训练集中的代码；③每个任务只跑一次尝试，无法评估多次迭代效果；④隐藏测试覆盖不足，某些兼容性或回退场景仍无法被捕获；⑤对性能评估仅限于任务完成率，未涉及更广泛的标准化兼容性或安全性验证。

---

## 860. Guillotine Cuts for Rectangle Packings and Independent Sets

**arXiv ID:** 2612.06102 | [PDF](https://arxiv.org/pdf/2612.06102v1)

**作者:** Rishikesh Gajjala `[一作]` (Pramaana Labs), Saurabh Ray `[通讯]` (NYU Abu Dhabi)

**关键词:** `Computational Geometry` `Optimization`

论文研究轴对齐矩形包装中通过水平垂直切割可分离的最大子集，证明最坏情况大小为Θ(n/ log* n)，并给出多项式时间 (2+ε)-近似算法。 创新点在于将分离子集大小与迭代对数(log* n)关联，构造上界例子并提出改进的动态规划与分组+近似方案的组合，实现与最优相近的近似比。 主要技术包括对称坐标归一化、迭代“分组回合”与“盒子系统”分析、利用分割树和分隔器、以及Adamaszek–Wiese近似方案与Grandoni–Kratsch–Wiese分组。 本研究基于理论构造，未使用实际数据集；所有证明和算法在任意输入矩形集合上成立。 实验/理论比较显示，算法在多项式时间内获得 (2+ε) 的近似比，已达到现有最优 (2+ε) 的理论上限，并且在最坏情况下子集大小为 Ω(n/ log* n)。 局限性包括对权重比的限制（需要有限比或仅能得到次多项式时间结果），以及对 log* n 的依赖导致的实际实现复杂度较高。

---

## 861. SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning

**arXiv ID:** 2612.06090 | [PDF](https://arxiv.org/pdf/2612.06090v1)

**作者:** Haoxiang Ma `[一作]` (Shanghai AI Laboratory), Weinan Zhang `[通讯]` (Shanghai AI Laboratory)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Image` `Text` `Multimodality` `Video` `Sequential`

该论文提出了一种统一的任意到任意自回归推理框架SageVLA-A2，结合长视觉历史、结构化文本推理、未来图像预测与离散动作输出，实现了单一预训练模型在多机器人平台上的零样本指令执行与实时控制。 创新点在于将多模态信息（视觉、语言、动作）压缩到同一自回归序列中，采用双向视觉‑动力学训练（IDM与FDM）让模型内部同时学习逆向规划与正向动力学，并在VLM骨干上直接生成连续动作的流匹配解码器，从而在零样本与自适应恢复任务中显著优于传统短视野模仿学习。 核心技术包括：基于Qwen3.5‑4B的跨模态自回归VLM、IBQ离散图像量化与FAST离散动作量化、混合FDM/IDM训练策略、轻量化流匹配解码器，以及通过视觉历史、文本推理与未来图像的联合下一步预测。 训练数据覆盖18,000小时的机器人演示（2.1M条演示，1.7B帧）以及约3M条多模态问答，来源包含模拟、真实机器人与手持UMI抓手，采用分层采样保证不同平台与动作表示均衡。 与π_0.5、OpenWAM等基线在ARX‑ACONE、ARX‑LIFT2的零样本指令执行、X2Real、RoboDojo、WET‑OP Bench的模拟基准，以及实际任务（缆线解缠、MOF反应与瓶子解盖）中的微调，SageVLA-A2在多任务零样本成功率、步骤完成率、以及多步骤执行时的鲁棒性均优于或匹配最先进方法，显示出显著的性能提升。 局限性包括：对大规模VLM与训练算力依赖强，推理时生成文本推理会显著增加延迟；对极其复杂或全新手指操作的细粒度抓取仍需改进；离散化的图像与动作在极端视觉或物理条件下可能导致细节丢失；以及在跨平台泛化（如完全不同的机械臂）时仍需进一步验证。

---

## 862. An Efficient Autonomous Exploration Method based on Frontier and Space Division for Quadrotors

**arXiv ID:** 2612.06079 | [PDF](https://arxiv.org/pdf/2612.06079v1)

**作者:** Zhaoqi Wang `[一作]` (Beijing Institute of Technology), Kang Hu `[通讯]` (Beijing Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Simultaneous Localization and Mapping` `Point Cloud`

提出一种基于前沿和空间划分的无人机自主探索方法，通过将整个探索空间划分为若干均匀区域，先用覆盖路径规划选取下一个目标划分，再用探测路径规划选取最佳视点，实现更高效的路径搜索； 创新点在于：①将空间层级代价引入覆盖路径规划，使路径更趋向螺旋填充；②动态更新划分状态并在必要时合并划分以保证飞行安全与连续性；③在探测路径规划中显式将下一个划分的角点作为目标区域；④将覆盖路径与探测路径均视为ATSP问题，利用LKH求解实现全局优化； 采用前沿簇与视点增量生成、均匀空间划分、ATSP（LKH）求解、B样条局部轨迹规划、ESDF安全约束、A*路径搜索、yaw优化等技术； 在四个由FUEL提供的仿真环境（Office1、Office2、Office3、Pillar Forest）中进行评估； 与Greedy（FIS）、FUEL、RACER三种主流方法对比，实验表明在大多数场景下探测时间和飞行距离提升5%–15%，在Pillar Forest场景中对Greedy和FUEL提升34%–42%，并与RACER保持相近或略优的性能； 局限性包括：仅在仿真环境中验证，缺乏真实世界实验；对动态障碍物处理有限；依赖前沿簇的准确性，稀疏环境下可能效率下降；划分尺寸固定，可能不适用于极大或非规则空间；ATSP求解频繁可能导致实时性瓶颈。

---

## 863. SeeingTouch: Grounding Touch in Vision for Contact-Rich Manipulation

**arXiv ID:** 2612.06044 | [PDF](https://arxiv.org/pdf/2612.06044v1)

**作者:** Zhiyuan Zhang `[一作]` (Purdue University), Yu She `[通讯]` (Purdue University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Convolutional Neural Network` `Transformer` `Auto Encoder` `World Model` `Image` `Multimodality`

通过在抓手上安装 RGB LED 矩阵，将触觉信号渲染为视觉信息，使视觉基准策略仅用摄像头即可感知触摸，并在训练阶段加入动作条件预测学习提升性能。 提出物理触觉-视觉耦合的显示方法，省去专用触觉编码器和多模态融合；训练时结合动作条件世界模型和冻结触觉 VAE 的对齐，增强视觉表征的触觉感知能力。 物理 RGB LED 显示、共享触觉适配器、ResNet‑18+Transformer 视觉策略、动作匹配流、动作条件世界模型、EMA 目标以及冻结触觉 VAE 的对齐等技术。 600 次遥控演示（每任务 100 次）收集的视觉与触觉数据（DM‑Tac、GelSight Mini、FlexiTac 等），并在 6 项对接/插拔/拆卸任务共 1400 次真实实验。 与仅视觉、CNN+触觉编码器、T3、Sparsh、AnyTouch2 等基线在同一视觉 backbone 下对比，SeeingTouch 平均成功率 52.5%，加入预测学习后提升至 68.3%，比最强基线高 19.2%；在未见传感器上零样本成功率达 65%。 物理显示与数字叠加对比缺乏因果性；实验仅覆盖有限任务和传感器，显示分辨率和功耗受限，未来需探索更丰富的触觉显示和更广泛的迁移能力。

---

## 864. CAMP: Selection-Free Test-Time Out-of-Distribution Detection with Vision-Language Models

**arXiv ID:** 2612.06022 | [PDF](https://arxiv.org/pdf/2612.06022v1)

**作者:** Hyunwoo Park `[一作]` (Korea University), Seoung Bum Kim `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Vision Language Model` `Transformer` `Contrastive Learning` `Image` `Benchmark`

提出一种无选择的测试时 OOD 检测方法 CAMP，利用所有最近样本的均值与协方差估计来判别 ID 与 OOD。 创新点在于通过协方差调整的均值差向量避免了传统方法中因高置信度样本选择产生的偏差，且无需额外训练或样本筛选。 使用 CLIP 视觉‑语言模型的特征、均值与协方差估计以及投影得分计算。 在 ImageNet‑1K、CIFAR‑10、CIFAR‑100 及 OpenOOD 公开基准上进行实验。 与零样本方法（MCM、NegLabel、CSP）及其他测试时方法（AdaNeg、OODD、CoEvo、TANL）对比，CAMP 在 FPR@95 上大幅降低（如 ImageNet‑1K 平均 5.30% vs 9.98%），AUROC 提升，尤其在近 OOD 场景表现突出。 对 OOD 比例过低或过高的流敏感，极端比例下估计误差会导致性能退化，且在某些 OOD 数据集（如 NINCO）仍未超越最佳方法。

---

## 865. Fast-RUA: Post-Training a Real-Time Robot-Use Agent

**arXiv ID:** 2612.06021 | [PDF](https://arxiv.org/pdf/2612.06021v1)

**作者:** Yanjiang Guo `[一作]`, Jianyu Chen `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Image` `Text` `Point Cloud` `Sequential` `Multimodality`

开发了 Fast‑RUA，一种基于开源模型的本地实时机器人使用代理。 创新点在于将 3D 感知工具包与简洁思考的监督微调和仿真强化学习相结合，显著降低计算成本并实现毫秒级推理。 采用 3D perception harness、非思考模式下的 Qwen SFT（与 VQA 共训练）和 GRPO 强化学习。 使用来自 RoboDojo、LIBERO、RoboTwin、RoboCasa 等仿真环境的专家轨迹，以及 FineVision、LLaVA‑OneVision 的 VQA 数据。 与 PEAR、GPT‑6 Astra 等对比，在 LIBERO 上 30 次更新仅耗 650 GPU‑h 便达 88.76% 成功率，RoboLab‑120 0‑shot 成功率从 20% 提升至 50.8%，真实 Franka 机器人上 5 个任务平均 70% 的零样本成功率，推理延迟低于 1 秒。 局限在于过度依赖 3D 感知工具导致对噪声、遮挡敏感，且无法满足高频连续动力学控制，思考与速度之间仍需权衡。

---

## 866. SoK: Mapping LLM Agent Guardrails Against Real-World Incidents

**arXiv ID:** 2612.06023 | [PDF](https://arxiv.org/pdf/2612.06023v1)

**作者:** Yipu Dou `[一作]` `[通讯]` (AsiaInfo Intelligent), Yipu Dou (AsiaInfo Intelligent)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Review/Survey Paper`

本文提出了一种两层框架，将LLM代理的运行时防护（guardrails）与真实世界中的失效事件映射到同一法律义务网格上，从而实现对防护覆盖与失效缺口的系统性对齐。 创新点在于：①利用代理法律、侵权、隐私与计算机滥用法构建可规则化的义务网格，消除传统基于威胁标签的模糊对齐；②引入可追踪声明层，强制每个声明附带网格命题、原文引用与签名，实现可检验、可争议的注解；③将覆盖度定义为事件触发的命题集合与已决策的命题集合之差，得到可视化的缺口列表。 技术包括：基于规则生成的法律命题网格、声明层的JSON schema与读取时验证、覆盖度计算器（差集逻辑）以及对原始文本的词句级引用提取；同时使用了代理运行时拦截点（用户输入、工具调用、临时文本、最终回复）和引用对象（部署者、用户、代理、环境）。 使用的数据集为：~200份公开研究发布的LLM代理防护实现及其配套数据集/基准（含学习判定器、确定性封锁器、模型内部防御），以及约30个一手披露的失效事件（来自OpenAI等多家厂商的安全通报与内部报告）。 通过将所有防护机制和失效事件映射到同一网格并计算差集，作者得出了覆盖度统计：已决策的命题覆盖了约30%的违规命题，剩余约70%形成缺口，主要集中在最终回复真伪、披露与任务完成以及第三方财产/数据与欺骗等法律利益；该方法的性能表现为可解释、可重复的缺口报告，且所有缺口均附带原文引用与签名，便于后续复核。 局限性包括：①注解以模型预标注为主，缺乏人工判定的真实基准；②事件样本偏向公开的安全通报，未覆盖更广泛的运营失效；③网格仅覆盖义务与利益，未分析因果链与基础设施缺陷；④法律适用受限于美国、欧盟与中国三大司法体系，其他法律传统未纳入。

---

## 867. A Pareto Front of Control Targets for the Learning Dynamics of Recurrent Neural Networks

**arXiv ID:** 2612.06026 | [PDF](https://arxiv.org/pdf/2612.06026v1)

**作者:** Lorenzo Livi `[一作]` (Open Institute of Technology), Filippo Maria Bianchi `[通讯]` (Arctic University of Norway)

**关键词:** `Machine Learning` `Optimization` `Recurrent Neural Network` `Ordinary Differential Equation` `Time Series` `Sequential`

本文提出一种基于 Pareto 前沿的理论框架，用来在训练 RNN 时主动控制学习动态，通过在时间跨度（temporal reach）与谱稳定性（Fisher stability）之间权衡，选择并实现可控的动力学状态。 创新点在于：①将动力学调控目标转化为多目标优化问题并给出显式 Pareto 前沿；②阐明“时间跨度‑敏感度折中”及其有限边界（RSB），从而提供可实现的调控参数范围；③设计了两阶段选择规则（需求→前沿→最优可实现），在保持控制响应度的同时最大化时间跨度或稳定性。 使用的技术包括：反坍塌（anti‑collapse）理论与学习可学习性（learnability）刻画，隐式函数定理求得谱指数 β 对控制参数的梯度，Fisher 信息量评估分布灵敏度，实验中对门控 RNN 的有效学习率分布进行统计与拟合，结合梯度下降的控制激活（drift、噪声）实现。 数据集：在仿真环境下训练门控 RNN（GRU/GRU‑style）完成对滤波输入信号的预测任务（短记忆与长记忆两类），并通过多次随机种子生成多网络样本，收集时间尺度分布、Fisher 信息、控制响应等指标。 比较方法：与单目标 Fisher‑信息最大化（Fisher‑only）以及纯时间跨度最大化（reach‑only）进行对照。结果表明，RSB 选定的网络在控制预算有限时能更快达到并保持目标谱，记忆性能（滤波输入重构）更优；在更大预算下差异减小。总体性能提升体现在更快的 regime 获得速度、更高的 Fisher 稳定性以及更强的记忆容量。 局限性：①理论假设基于“晚期训练”与稳态分布，实际训练过程中可能不完全满足；②仅使用单一标量阶数 β 来描述谱，忽略了分布主体与右尾的细节；③Fisher 信息计算基于简化的尾部模型，有限窗口可能导致上界不准确；④实验仅验证门控 RNN，未覆盖更广泛网络结构或真实数据集。

---

## 868. Decodable, Not Transferable: Latent Actions Across Worlds

**arXiv ID:** 2612.06101 | [PDF](https://arxiv.org/pdf/2612.06101v1)

**作者:** Alessio Colombo `[一作]` (University of Amsterdam), Cees G. M. Snoek `[通讯]` (University of Amsterdam)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Reinforcement Learning` `Video`

本文研究预训练的潜在动作模型（Latent Action Models）是否能在不同游戏环境中保持一致的动作表示，并评估其可迁移性。 创新点在于系统性评估潜在动作表示的跨环境一致性，揭示非线性探针在已知环境下能提升准确率但在新环境下性能急剧下降。 采用了AdaWorld、Olaf-World以及通用视频分词器VideoFlexTok的潜在动作编码，并使用线性与多层感知机探针进行动作预测。 使用了193款Retro平台游戏（Stable Retro）与Open Pixels2Play (P2P) 的视频数据集进行实验。 通过对比不同深度探针、线性与非线性模型以及跨环境/跨游戏的评估，发现在线性探针下跨环境保持在略高于基线的水平，而非线性探针在已知环境上提升数十个百分点但在未见环境上下降30%以上。 局限在于仅评估了AdaWorld和Olaf-World两种相似模型，未考虑其他动作领域；实验依赖特定的控制器动作设计，可能混合视觉变化与动作信息，且未进一步隔离视觉与动作的因果关系。

---

## 869. Drift Monitor: Calling a Smarter Model Only When a Cheaper Agent Drifts

**arXiv ID:** 2612.06122 | [PDF](https://arxiv.org/pdf/2612.06122v1)

**作者:** William Bird `[一作]` `[通讯]` (Rokode Labs), William Bird (Rokode Labs)

**关键词:** `Machine Learning` `Anomaly Detection` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

训练一个3.35B的外部监测模型，实时评估AI代理的“漂移”程度，并在漂移时触发更强大的审计模型 构造一套由16种漂移与对应的“在轨”对照数据组成的双重样本集合，并引入六级证据层次；将该监测模型与大型零样本模型对比，证明在同一任务分布下可实现更低误报和更高检出率；在真实代理环境中实现约70%成本节约且效果与逐步审计相当 采用AlignTune + QLoRA 4‑bit NF4 的低秩微调技术，基于tiny‑aya‑global 3.35B；利用多级证据提示、对话模板优化以及训练时的助手仅损失；评估使用AUROC、MAE、误报率等指标 合成数据：5,417条人工生成的对话（含16种漂移模式与其对应的在轨同类），真实数据：1,902条从生产环境记录的代理会话，合计90,365行；训练集与测试集按60/40拆分，并对齐可见性等级 与 Claude Sonnet 5.5 与 GPT‑6.1 Terra 进行零样本对照：AUROC 0.96 vs 0.97/0.88，误报率 5.4% vs 12–16%，推理时间 0.3 s vs 3.6–6.6 s；在现场代理上，监测+门控审计将非请求文件数从 2.48 降至 0，任务通过率从 84% 提升至 99%，仅 29% 的审计调用；成本比传统逐步审计低约 73% 无法阻止不可逆操作（如删除文件）或抵制审计的代理；对请求文件内部漂移检测不足；监测器不识别审计员的笔记导致误报；实验范围有限（单一代理、单一审计模型、有限任务）；标签质量受限于模型生成与人工评审的差异；得分更偏向排序而非严格校准

---

## 870. Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents

**arXiv ID:** 2612.06137 | [PDF](https://arxiv.org/pdf/2612.06137v1)

**作者:** Tiancheng Zhu `[一作]` (Zhejiang University), Kui Ren `[通讯]` (Zhejiang University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Agentic AI` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text`

提出一种基于结构化风险信号的运行时监控框架，能在工具调用前以单次前向推理对用户意图、外部环境和待执行调用进行多维风险评估，并按可配置规则决定是否拦截。 创新点在于：① 将用户授权与外部证据分离为“Task Intent”和“Execution Environment”两字段，消除上下文丢失导致的误报；② 采用问题条件化的Signal Guard，以零解码词实现并行风险评分；③ 通过确定性规则组合输出可调节的拦截策略，并支持在不重新训练模型的前提下新增域问题实现跨分类迁移。 技术包括：提示式语言模型实现的State Tracker、4B Qwen 生成模型加LoRA的Signal Guard、Jev/Clef式并行分类头、Brier正则化的训练损失、以及基于规则树的下游决策。 使用的评测数据集有：PI、STAC、StepGuard子集、TS-Bench、PrivacyLens、AgentDojo和AgentDyn（闭环攻击实验）。 与StepGuard、TS-Guard、ShadowMem和自研AR‑Multi等基线对比，F1最高（如STAC 85.33%）、FPR最低（多达22.95%点下降）、闭环攻击成功率显著降低（如AgentDojo 36.58%→8.26%）且保持高正向完成率（≈89%）和平均约139 ms的Guard等待时间，远快于传统方法。 局限性包括：① State Tracker 依赖提示，易遗漏早期约束；② 需要额外训练以提升对攻击的鲁棒性；③ 状态压缩过程仍耗时（≈6 s），可异步调度；④ 仅对工具调用进行拦截，对自然语言输出缺乏覆盖；⑤ 新增问题时可能导致跨问题概率干扰，需进一步训练。

---

## 871. Reason the Scene, Reconstruct the Space, Render the Unseen: TinkerCube for Spatial Intelligence

**arXiv ID:** 2612.06016 | [PDF](https://arxiv.org/pdf/2612.06016v1)

**作者:** Zijian Zhang `[一作]` (Chinese Academy of Sciences), Liang Wang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Generation` `Point Cloud` `Transformer` `Mixture of Experts` `Vision Language Model` `Text` `Image`

提出TinkerCube统一模型，实现空间推理、3D几何预测和可控新视角合成。 通过共享空间表示和角色感知的空间投影，将语义推理、几何预测与生成协同训练，实现语言引导的相机控制和渲染指导的生成。 Mixture‑of‑Transformer‑Experts骨干网络、角色感知空间投影、层次化目标视角预测、基于点云渲染的生成指导以及三阶段训练策略。 大规模视觉‑语言指令集（3D‑GRAND、Grounded3D‑LLM、Multi3DRefer、HoliSpatial、SPAR‑7M‑RGBD）用于阶段1；ScanNet、ScanNet++、DL3DV、RealEstate10K、ARKitScenes用于阶段2‑3。 与通用VLM、专用空间模型及多能力模型在空间问答、深度预测、相机估计、点云重建和NVS等基准进行对比，TinkerCube在多数指标上取得领先或同水平表现，显著提升空间推理与NVS性能。 对复杂动态场景和大范围运动的泛化受限；需要大量标注数据；模型规模较大，缺乏实时推理或低资源环境的评估。

---

## 872. EVA-Reason: Learning Adaptive Evidence Acquisition for Neuroimaging Reasoning

**arXiv ID:** 2612.06066 | [PDF](https://arxiv.org/pdf/2612.06066v1)

**作者:** Mohammad H. Abbasi `[一作]` (Stanford University), Ehsan Adeli `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Chain-of-Thought` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

本文提出一种名为EVA-Reason的框架，专门用于神经影像问答中自适应地请求、获取并整合定量证据；并通过实验验证其在三维大脑MRI数据上的高准确率； 创新点在于将工具使用与多步推理融合，利用LLM生成的证据获取路径并训练轻量级VLM实现无前沿模型调用的顺序证据收集与决策； 技术包括线性探针分析、LoRA微调的Qwen2.5-VL-3B-Instruct、LLM生成轨迹（Claude Sonnet 4.6）、LLM评判器（Gemini 2.5 Pro）、定量测量工具接口（83项FreeSurfer及标准化指标），以及多步交互决策策略； 使用的主要数据集为NeuroQA评测集（590受试者，包含1,283个问题），并基于HCP、ABCD、ADNI的T1加权MRI进行预处理与渲染； 在冻结测试集上，EVA-Reason整体准确率96.4%、L3层级89.3%，明显优于前沿模型（如Sonnet 5 80.0%、Gemini 2.5 Pro 79.6%、GPT‑5.5 79.1%）和静态证据控制（88.9%），且在无前沿模型调用、局部GPU推理下表现出色； 局限性包括仅针对结构性T1 MRI与定量测量工具，未覆盖其他影像模态或测量管线；使用的FreeSurfer及规范化参考可能带来群体偏差；系统尚未经过临床验证，无法直接用于诊疗决策。

---

## 873. Diffusion Adaptation Under Distribution Shifts via Distributionally Robust Optimization

**arXiv ID:** 2612.06059 | [PDF](https://arxiv.org/pdf/2612.06059v1)

**作者:** Zifan Wang `[一作]` (KTH Royal Institute of Technology), Karl H. Johansson `[通讯]`

**关键词:** `Machine Learning` `Generation` `Domain Adaptation` `Diffusion model` `Biomedical Data`

提出了一种针对扩散模型的分布式鲁棒微调方法，专门针对训练与测试期间组比例偏移进行最优权重分配与微调。 创新点在于把最小-最大鲁棒优化通过指数拉伸变换精确等价为对组权重的凸优化，并用一次性微调实现鲁棒目标，显著降低了传统交替迭代的计算成本并提供了收敛与鲁棒性理论保证。 采用 KL 正则化的生成优化、分布式鲁棒优化、镜像下降求解组权重、指数拉伸奖励的伪奖励，以及自归纳重要性采样估计梯度的技术。 在二维模拟、Stable Diffusion v1‑5（图像生成）与 DRAKES 蛋白质逆折叠（Megascale）等数据集上进行实验，使用文本提示语料的关键词分组和蛋白质骨架分类。 与标准微调、基于频率/倾斜的启发式权重、TFFT 以及 AGDRO 等基线比较；实验显示在最差组奖励提升约 0.8–1.0 点，整体奖励提升 5–10%，并且计算成本仅为单次微调的水平。 局限性包括只处理组比例变动而未考虑组内部分布漂移，鲁棒半径需手工调节，以及对预训练模型质量与奖励设计的高度依赖。

---

## 874. Skip the Calibration Dance: Targetless Multi-Eye Hand-Eye Calibration from Routine Robot Motion

**arXiv ID:** 2612.06050 | [PDF](https://arxiv.org/pdf/2612.06050v1)

**作者:** Baoshan Song `[一作]` (Hong Kong Polytechnic University), Matthew Giamou `[通讯]` (McMaster University)

**关键词:** `Robotics` `Pose Estimation` `Optimization` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image`

提出了 MEMS-HEC 方法，将机器人日常运动产生的多相机多尺度视觉重建段聚合成可证伪的目标无标定解。 创新点包括：① 使用半正定松弛求解旋转，随后用精确凸程序求解平移与尺度；② 通过秩与零空间测试给出观测性判定，能明确哪些相机与尺度在数据中是可确定的；③ 解决了多相机多尺度场景下的尺度不可辨识性与全局最优性问题。 技术手段主要是：相对位姿图建模、半正定松弛（SDP）与二次约束二次规划（QCQP）相结合、精确凸二次规划（QP/SDP）求解、数值最优性与可行性检验。 实验数据集包括：Gazebo 虚拟环境、EuRoC 无人机 Vicon 记录、AUTOLab 01 实际机器人影像，使用多相机配置（头、手腕、外部相机等）。 与单尺度基线（Wise1/Wise2）和局部优化（LOM）比较，MEMS-HEC 在旋转误差下降 73%–78%，平移误差下降 72%–98%，且能够给出全局最优性保证；局部优化在随机初始化时会陷入局部最优导致误差显著升高。 限制包括：对尺度为零的情况仍需额外处理；方法假设视觉重建误差符合高斯/兰格文模型；在极度平坦或单轴运动的场景下仍可能出现基于基准点的尺度不确定性。

---

## 875. DemoPrior: Learning a One-Shot Demo-to-Action Policy for Unseen Robot Tasks

**arXiv ID:** 2612.06043 | [PDF](https://arxiv.org/pdf/2612.06043v1)

**作者:** Minghao Liu `[一作]` (University of Virginia), Xun Zhao `[通讯]` (University of Virginia)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Video` `Image` `Benchmark`

提出 DemoPrior，一个一-shot 视频到动作的框架，能够从单段演示视频中提取语义与空间结构，直接生成可执行的机器人动作，无需针对新任务进行策略微调。 创新点在于将演示视频的任务结构（语义实体与相互作用、任务相对空间轨迹）转化为动作草稿，并在流式 VLA（Vision‑Language‑Action 模型）中以草稿为流源，学习可迁移的 demo‑to‑action 策略，保持任务结构与闭环修正的平衡。 核心技术包括：1）语义与空间重标定（SAM2、SigLIP2、MoGe‑2、CoTracker）；2）三维轨迹重建与相对空间迁移；3）流式 VLA 的 flow‑matching 训练；4）草稿信任度调节与闭环控制；5）使用预训练的 OpenPI π₀ backbone。 在 LIBERO、SimplerEnv 以及真实 UR5 机器人上进行实验；使用 LIBERO‑90 训练集并在 LIBERO‑40、LIBERO‑90 的未见任务、SimplerEnv 的官方与自定义任务以及多源演示（真实机器人、人类、AI 生成、仿真）进行评估。 相较于基线（π₀、UniVLA、DemoDiffusion、Task Prior）和高预算 LLM 方案，DemoPrior 在 LIBERO‑40 上平均成功率 59.2%、LIBERO‑90 未见任务 76.1%、SimplerEnv 官方 51.2%/额外任务 65.8%，真实机器人未见任务 46.7%，且在四类演示源均能保持至少 40% 的成功率，显示出优越的跨任务、跨场景和跨源迁移性能。 局限性包括：1）对演示视频的三维重建与相对空间迁移依赖高质量视觉输入；2）在极端相机视角或对象形变大时可能出现重标定误差；3）草稿信任度调节仍需经验选择，过低或过高均会影响性能；4）未针对连续多阶段任务的长时延迟与动态环境做深入处理。

---

## 876. GlimpseBC: Learning Saccadic Visual Policies from Global View Demonstrations

**arXiv ID:** 2612.06251 | [PDF](https://arxiv.org/pdf/2612.06251v1)

**作者:** Ijay Narang `[一作]` (Georgia Institute of Technology), Jia Deng `[通讯]` (Princeton University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Convolutional Neural Network` `Transformer` `Supervised Fine-Tuning` `Video` `Image` `Sequential`

在仅利用全景演示的离线数据下，提出GlimpseBC学习在硬像素约束下的观测聚焦与行为控制； 创新点在于仅用行为克隆损失与可微分采样实现无注视标注的聚焦策略，并通过视野退火提升在狭窄视野下的学习稳定性； 技术包括可微分crop采样、时序Transformer视觉记忆、ResNet-18编码、RNN/ChiUNet动作网络以及硬crop推理与视野退火； 使用RoboMimic（Lift、Can、Square、Tool Hang）、Push-T和LIBERO-Spatial（10个操作任务）三个机器人演示数据集； 与固定中心crop、全帧RNN/ChiUNet、GliTr等基线对比，GlimpseBC在RoboMimic和Push‑T上在所有crop尺寸下均优于GliTr、匹配或超过固定crop，并显著降低计算；在LIBERO‑Spatial中表现不一，显示对高复杂度、拥挤场景的敏感性； 局限在于对极度拥挤或复杂任务的收敛性不佳，狭窄视野需要退火调优，尚未在真实机器人或更高维控制任务上验证。

---

## 877. Point Clustering Encoders

**arXiv ID:** 2612.06017 | [PDF](https://arxiv.org/pdf/2612.06017v1)

**作者:** Evangelos Chatzipantazis `[一作]` (NVIDIA), Laura Leal-Taixé `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Transformer` `Contrastive Learning` `Point Cloud`

提出了无解码器、基于可学习空间超分词的点云编码器 PCE，使用可逆注意力池化 (RAP) 进行层次聚合与反向上采样，实现稠密点云语义分割。 创新点在于：1) 用可逆 Markov 链实现解码器自由的上采样；2) 通过软赋值学习超分词实现自监督且可参数高效的分割；3) 允许动态超分词数量与自适应推理剪枝，显著降低模型规模与内存。 核心技术包括：可逆注意力池化 (RAP)、时间可逆 Markov 链的赋值与聚合、动态交叉邻域构造、可学习的自适应推理剪枝、以及在不同任务中使用的线性投影与对比损失。 使用的数据集涵盖：Waymo、NuScenes、SemanticKITTI（LiDAR 语义分割）；Mosaic3D、ScanNet、ScanNet++、Matterport3D、ScanNet200（开词汇 3D 语义分割）；以及在自监督预训练阶段的未标注点云集合。 与现有基准（如 PTv3、Mosaic3D、RegionPLC 等）相比，PCE 在参数量显著更少的情况下取得或超过同类性能；在 LiDAR 语义分割中 mIoU 最高 82.5%（仅 16M 参数），在开词汇分割中 f‑mIoU 最高 70.1%（31M 参数），并且在大规模 6.5M 点云上能实现无见过的推理泛化。 局限性包括：1) 对大规模场景的推理仍受内存限制，需进一步优化剪枝策略；2) 在极稀疏或多模态（如 RGB-D+LiDAR）数据时对超分词的鲁棒性尚待验证；3) 训练过程对温度参数和采样策略敏感，需要细致调参。

---

## 878. Nonconvex Singular-Value Shrinkage for Low-Rank Image Denoising: Global Linear Convergence and Oracle Error Bounds

**arXiv ID:** 2612.06100 | [PDF](https://arxiv.org/pdf/2612.06100v1)

**作者:** Wenbin Wang `[一作]` (ShanghaiTech University), Wenjun Zeng `[通讯]`

**关键词:** `Machine Learning` `Restoration` `Image` `Video`

本文提出并分析了适用于低秩图像去噪的非凸奇异值收缩算法AWNNM，给出了收敛性、最优性与误差上界。 首次将最大凹度L_p作为收敛判据，证明L_p<1时迭代线性收敛至唯一全局最优点，并给出oracle误差与偏差-噪声分解。 利用折衷-最小化（MM）框架、折衷凹势的导数权重、奇异值阈值化、收敛映射理论与强凸性分析。 在合成矩阵、三种典型的多光谱/高光谱图像（Pavia University、Indian Pines、Salinas）以及视频序列上进行实验。 与传统NNM、WNNM以及基准方法（LRMR、LRTV、BM4D）和学习型去噪器HSDT-L进行比较，AWNNM在满足信号强度条件的patch组上显著优于NNM和WNNM，在全局展开时则WNNM表现更好，整体PSNR提升1–2 dB。 对非 i.i.d. 噪声和缺少信号间隙的场景效果下降，且收敛速度受最大凹度限制，理论仅适用于单一矩阵而未覆盖完整分组聚合过程。

---

## 879. Algorithms and Lower Bounds for Online Demand Strip Packing

**arXiv ID:** 2612.06240 | [PDF](https://arxiv.org/pdf/2612.06240v1)

**作者:** Paul Hesse `[一作]` (University of Siegen), Corinna Wambsganz `[通讯]` (University of Kiel)

**关键词:** `Data Structures and Algorithms`

本文研究在线需求条形包装（online demand strip packing）问题，提出了新的绝对与渐进竞争比算法，并给出了相应的下界。 创新点在于：①实现绝对竞争比 11/3 的确定性算法和随机化下界 3.182275；②提出无参数、无先验需求信息的确定性渐进算法，峰值上限 3/2+O(√h_max)；③设计随机化配置（profile）算法获得 1.469308 的渐进竞争比；④给出 4/3 与 1.315072 的渐进下界，使用自适应标记和精确证书。 技术主要包括：交替 First Fit 与几何需求类、随机平移与全局反射、重量化区间上色、细分的宽窄作业处理、随机化起始时间与概率分布、Gaussian 取值分析、有限证书验证与符号计算。 该工作为纯理论研究，无使用真实数据集，所有实验与证明均基于符号计算与证明文件中的精确有理数。 比较方法：对绝对竞争比通过构造最差输入证明 11/3 的上限与下限；对渐进竞争比使用随机化/确定性算法与对应的最优下界；性能表现为：绝对上限 11/3，随机化上限 3.182275；渐进上限确定性 3/2+O(√h_max)，随机化 1.469308；下界分别为 4/3（确定性）和 1.315072（随机化）。 局限性包括：绝对竞争比仍远高于 3/2，随机化上限与下界之间仍有较大差距；渐进上限的余项随最大需求 h_max 变化，未给出常数上界；当前方法未证明是否存在确定性渐进比 <3/2，且随机化证书依赖大量精确有理数计算。

---

## 880. Multi-View Representation Learning for Regional Opportunity Spaces and Industrial Path Development

**arXiv ID:** 2612.06239 | [PDF](https://arxiv.org/pdf/2612.06239v1)

**作者:** Philipp Stark `[一作]` (Lund University), Markus Grillitsch `[通讯]` (Lund University)

**关键词:** `Machine Learning` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Graph` `Tabular` `Text` `Time Series`

构建了多视图表示学习框架，集成劳动力流动、共同所有权、投入产出等多源关系，学习工业嵌入，计算地区机会密度并评估对工业进入、退出和初创形成的影响。 首次将多种工业关系通过图扩散联合学习到共享潜在空间，保留行业层级信息并实现跨分类版本的连续表示，提供可解释的机会密度度量。 自监督多视图表示学习、图扩散、余弦相似度、温度缩放、交叉熵与KL散度损失、Adam优化、PCA降维、t-SNE可视化等技术。 瑞典1990–2019年就业注册数据、SNI92/02/07行业分类、劳动力流动、企业共同所有权、投入产出表以及行业描述文本。 与原始句子嵌入、单源关系重建及分类检索指标（MRR、MAP、Hit@k）对比，共享表示在重建劳动力流动、共同所有权、投入产出关系方面显著提升（Spearman ↑0.17–0.73），在机会密度预测行业进入/退出/初创率时每标准差提升6–13个百分点，且空间/时间留出验证结果与主模型保持一致。 模型采用静态工业嵌入，无法捕捉行业空间随时间演化；部分关系数据覆盖不完整（如投入产出在SNI92缺失），且区域结果与注册数据同源，可能限制样本外推。

---

## 881. On the use and limitations of large language models in historical scholarship

**arXiv ID:** 2612.06215 | [PDF](https://arxiv.org/pdf/2612.06215v1)

**作者:** Holle Meding `[一作]`, Aurel Daugs `[通讯]`

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text`

本文首先梳理了大语言模型（LLM）在历史学与人文社会科学研究中的挑战（如信息偏见、对齐、透明度和隐私），随后以在社交媒体评论中进行命名实体识别（NER）为案例，提出了一套以任务为导向、领域敏感的工作流程，并在真实数据集上验证其可行性。 创新点在于：①将“角色建模、语境嵌入和链式思考”三种提示技术结合，定制化提示以提升模型在特定历史语料上的表现；②通过手工标注的金标数据集与LLM输出直接对比，提供可复制的评估流程；③在强调透明度与对齐的前提下，展示LLM在非标准语言（如社交媒体俚语）下仍能达到高准确率。 技术：使用 Llama 3.1 SauerkrautLM 70B Instruct（基于 128,000 词上下文窗口），结合自定义系统提示（persona、contextual embedding、chain‑of‑thought），并对模型输出进行手工校验。评估指标包括精确率、召回率和 F1‑score。 数据集：从 2025 年 1‑4 月 18 条公开社交媒体帖子中提取 3,761 条带 #DDR 的评论；并手工标注 50 条评论的实体（PERSON、ORGANISATION、LOCATION、DATE、EVENT、REGIONAL MARKER）作为金标准。 比较方法：将 Llama 3.1 SauerkrautLM 的 NER 结果与手工标注对照，得到召回 92.11%、精确率 98.59%、F1‑score 95.24%。文中还提到与传统 NLP 工具（spaCy、Flair）相比，LLM 在相同任务上提升 10–22% 的 F1‑score。 局限性：LLM 训练数据缺乏可追溯性，导致透明度低；对齐与过滤策略可能引入内容偏差或自我审查；模型对非标准语料的泛化仍受限；评估样本量有限，未覆盖更广泛的历史领域；以及对隐私与数据治理的合规性仍需进一步研究。

---

## 882. WAX: Grounding World-Action Representation for Cross-Embodiment Robot Learning

**arXiv ID:** 2612.06185 | [PDF](https://arxiv.org/pdf/2612.06185v1)

**作者:** Zhihao Sun `[一作]` (Fudan University), Zuxuan Wu `[通讯]` (Fudan University)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Video` `Benchmark`

提出了 WAX 模型，通过共享任务空间运动与视觉上下文实现跨人类与机器人多种硬件的世界-动作表示学习。 将世界-动作学习拆分为先共享EEF运动再适配专属控制的分阶段训练，并使用多尺度视觉上下文压缩与未来视频预测引导动作生成。 采用分阶段的流匹配训练、视频分辨率压缩框架 FramePack、视频-动作注意力机制、共享 EEF 编码器/解码器以及嵌入式身体特定映射。 在约 10,000 小时的人类抓取视频与 250 小时的机器人抓取/操纵数据上训练，并在 RoboDojo、DexJoCo、HandsOn 与 Mind2Act World 四大基准上评估。 与公开基准排行榜的代表方法比较，WAX 在 RoboDojo 上平均分 28.22，成功率 22.06%；在 DexJoCo 上任务成功率 71.7%，在 HandsOn Core‑50 上宏观成功率 40.56%，在 Mind2Act 上整体得分 16.81，显著优于同类方法。 模型仍依赖大规模人工视频预训练，跨硬件适配后仍需针对不同控制接口微调，且在极端视觉模糊或未见场景的鲁棒性尚待提升。

---

## 883. Rescaling shapes the geometry and dynamics of learning in ReLU networks

**arXiv ID:** 2612.06200 | [PDF](https://arxiv.org/pdf/2612.06200v1)

**作者:** Pierrick Leroy `[一作]` (Politecnico di Torino), Francesco Vaccarino `[通讯]` (Politecnico di Torino)

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Ordinary Differential Equation`

本文系统研究了ReLU网络在连续重标缩放对称性下产生的不可变集，分析了不同不可变集之间的函数等价性、拓扑结构以及梯度流动力学，并给出了将任意参数映射到任何不可变集的高效算法；同时证明了平衡集（c=0）是参数空间在重标缩放作用下的GIT商，并揭示了死神经元在不同不可变集上的动态特性与学习速率之间的平衡； 创新点在于：①首次将所有不可变集统一起来进行比较，证明循环参数下所有不可变集功能相同、拓扑同胚；②给出唯一重标缩放的闭式算法与收敛证明；③通过梯度流动力学推导速度上限定理，并揭示平衡值对学习方向的“刚性”；④将重标缩放映射到每条边的学习率，证明其表达能力严格优于单一重标缩放；⑤将平衡集与实Kempf–Ness定理联系，确立其为参数空间的正规商； 采用几何不变理论（GIT）与实Kempf–Ness定理分析重标缩放群的闭轨道；构造凸势函数并利用梯度流与Hessian分析证明唯一重标缩放；使用块坐标下降求解重标缩放；拓扑方法证明不可变集的同胚性；对梯度流做能量估计推导速度上限；对每条边学习率的保守量与不可变集进行对比； 实验数据集包括：①单神经元的随机权重与旋转实验；②两层MLP在高斯输入下的随机权重扰动实验；③教师-学生网络（8–12–12–4）在200个高斯样本上的训练；④MNIST上784–256–256–10的多层感知机，进行随机剪枝与再训练； 通过计算参数空间与功能空间的线性相关系数进行比较，结果显示平衡集（c=0）与其他不可变集相比，参数与功能的相关性最高；在教师-学生实验中验证速度上限定理，梯度流在不同平衡值下的角度转动满足理论上限；在剪枝恢复实验中观察到神经元幅度随平衡值线性增长，验证死神经元复苏速率与平衡成正比；整体而言，平衡集在功能与参数匹配度、学习速度等方面表现最佳； 局限性包括：①仅在梯度流（连续时间）下给出理论，离散步长、动量、权重衰减等实际优化方法未覆盖；②仅考虑ReLU等正齐次激活的重标缩放对称性，未处理置换对称性与自适应学习率；③在实际训练中，因噪声与离散化，平衡约束会被破坏，导致理论预测的偏差；④GIT商仅对应重标缩放，未能消除所有可观测等价；⑤实验规模有限，未在大规模深度网络上进行验证。

---

## 884. LoopEngine: Recursive Self-Improvement of Generalist Robot Policies from Deployment Rollouts

**arXiv ID:** 2612.06147 | [PDF](https://arxiv.org/pdf/2612.06147v1)

**作者:** Bofang Jia `[一作]` (Nanyang Technological University), Ziwei Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Sequential`

通过递归后训练框架 LoopEngine，利用部署回放的成功与失败二进制结果，直接提升通用机器人策略。 创新点在于将成功回放的直接模仿与失败回放的相对反馈结合，并引入跨轮次参考来保持学习信号，从而无需价值模型或质量评分。 使用了自我模仿、相对优势学习、跨轮次引用、分阶段剪裁目标、流匹配动作专家、EMA 更新等技术。 在 LIBERO、RoboTwin 2.0 以及真实机器人平台（AgileX PiPER 与 Franka）上进行实验评估。 与只模仿成功、基于评分的学习以及在线强化学习等基线相比，LoopEngine 在单任务与多任务场景中持续提升成功率，性能显著优于基线，并且训练成本更低。 局限性包括：仅依赖二进制任务结果，难以捕捉细粒度失败原因；在极端多样化或非二进制任务上效果尚待验证。

---

## 885. DarijaEEG: An EEG Corpus of Imagined and Articulated Speech in Moroccan Darija, with a Reproducible Decoding Benchmark

**arXiv ID:** 2612.06184 | [PDF](https://arxiv.org/pdf/2612.06184v1)

**作者:** Sanae Belfrouh `[一作]` (Chouaib Doukkali University), Jose A. Gonzalez-Lopez `[通讯]` (University of Granada)

**关键词:** `Human-Computer Interaction` `Classification` `Convolutional Neural Network` `Time Series` `Biomedical Data` `Multimodality` `Audio` `Benchmark`

收集并公开了首个多场次、含想象与发声的摩洛哥达里贾语 EEG 语料库（DarijaEEG），并提供了可复现的解码基准。 首次发布针对达里贾语的想象与发声 EEG 数据，设计了多场次跨日记录、随机词序、同步音频，并提出包含嵌套交叉验证、分块划分与统计阈值的完整解码基准，系统性排除肌肉、时间漂移和统计功效等偏差。 使用 64 通道 actiCAP EEG、LSL 同步音频、BIDS/XDF 数据格式；解码采用 Riemannian、滤波器组、CSP、xDAWN 等经典方法与 EEGNet、ShallowConvNet 等深度网络，并进行多重实验与统计校正。 DarijaEEG：单名词15个（请求、需求、状态、是/否）共 3600 条（1797 想象、1796 发声）来自同一 24 岁女性实验者的 8 天 64 通道 EEG + 语音录音。 在留一会话交叉验证下，发声词辨识达到 30.5% 平衡准确率（>5×基准），但想象词仅在统计分辨率边缘 7.6%（p=0.056），未能显著突破随机水平；最优基线配置 8.18% 也不通过多重比较校正。 单一受试者、无肌电记录、未对想象合规性做检查、想象块始终先于发声块、未对实验顺序进行平衡，限制了跨人群推广和肌肉来源验证。

---

## 886. ExCellRep: Explicit Cellular Representations for Biologically Grounded Molecular Prediction from Histology

**arXiv ID:** 2612.06177 | [PDF](https://arxiv.org/pdf/2612.06177v1)

**作者:** Bangxu Tian `[一作]` (University College London), Petru Manescu `[通讯]` (University College London)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Graph Neural Network` `Image` `Biomedical Data`

本文提出一种基于显式细胞和组织特征的分层图神经网络，直接从 H&E 病理切片中的核信息预测肠癌的 MSI、BRAF V600E 和 KRAS 等分子标志物。 创新点在于将细胞类型、尺寸、局部组分、组织区室和与肿瘤边界距离等可解释属性以节点特征和边关系形式显式编码，摆脱了传统依赖潜在视觉嵌入的预测流程，同时提供可编辑的图结构以进行因果式解释。 采用预训练的细胞分割与分类模型提取特征，构建基于轮廓距离的有向邻接图，使用多层消息传递与层次注意池化的图神经网络进行特征聚合，并在 MSI 上额外加入辅助的淋巴细胞-上皮接近度和黏液分布监督。 在 TCGA-COAD 作为训练集，并在两个独立外部队列 CPTAC-COAD 与 SurGen 进行外部验证，三种生物标志物均从这三大数据集进行评估。 与多种视觉多实例学习和图模型基线（如 UNI2-h+ABMIL、Virchow2+ABMIL、WiKG 等）对比，MSI 的 AUROC 在 TCGA 上达到 0.906、在 CPTAC 上 0.824、在 SurGen 上 0.850，基本与最佳视觉基线持平；BRAF V600E 在 TCGA 上 0.894、CPTAC 0.708、SurGen 0.780，KRAS 在 TCGA 上 0.651、CPTAC 0.605、SurGen 0.632，显示出竞争性但相对不稳定的表现。 主要局限包括：① 仅在固定细胞词汇表上工作，缺少如染色质纹理等潜在信息；② 依赖预训练的细胞/组织检测，误差会影响预测与解释；③ 仅考虑局部 400×400 µm 窗口，忽略更大尺度组织关系；④ BRAF 结果可能与 MSI 共线；⑤ 外部数据规模有限，难以评估跨中心的鲁棒性。

---

## 887. HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding

**arXiv ID:** 2612.06227 | [PDF](https://arxiv.org/pdf/2612.06227v1)

**作者:** Disha Maheshwari `[一作]` (Georgia Institute of Technology), Yingyan Celine Lin `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Generation` `Transformer` `Large Language Model` `Text` `Benchmark`

设计并实现了一个 verifier-guided 并行推理框架，通过在 verifier 运行到中间层时预测最终验证结果，并提前生成对应的续写块，以实现推理过程中的 drafting 与 verification 并行。 ①利用 verifier 中间隐藏层直接预测拒绝位置和纠正 token，而不需要额外的预测网络；②在同一 GPU 上利用 CUDA 流和图实现 draft 与 verifier 的重叠；③使用轻量级 probe 与早期上下文适配器，保持原始 drafter 结构不变。 中间表示探测、概率感知 outcome probe、bonus selector、早期上下文适配器、打包块推理、CUDA graph 并行执行、轻量级 256 维评分器、块大小 8/16、贪婪解码等技术。 GSM8K、HumanEval、MATH‑500、AIME25、MBPP、LiveCodeBench、MT‑Bench。 与 sequential 的 DFlash/DSpark 以及 Qwen AR baseline 在七个基准集上对比，获得 1.03–1.11 倍的速度提升（对应 AR‑normalized 12–54% 的加速），在 JetSpec++ 服务器引擎上单 GPU 环境下实现 1.43–1.51 倍的加速。接受长度平均下降 1.7%，输出与 sequential 完全一致。 ①仅在 Qwen3‑4B/8B/14B 与 DFlash/DSpark 配置下验证；②probe 仅在数学与代码提示上训练，对 MT‑Bench 等任务的预测准确率下降；③仍需完整 verifier 验证，且 4.6% 的 verifier 延迟增量；④在 branch budget 限制下，仍有 16–32% 的拒绝结果无法覆盖。

---

## 888. Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning

**arXiv ID:** 2612.06223 | [PDF](https://arxiv.org/pdf/2612.06223v1)

**作者:** Andy Zeyi Liu `[一作]` (Yale University), John Sous `[通讯]` (Yale University)

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Transformer` `Video`

本文通过对LeVJEPA视频预训练模型进行大规模实验，推导出其在模型规模、数据规模和计算预算上的经验性缩放定律，并验证了训练收敛的测试损失与多任务下游性能（ImageNet、SSv2、LIBERO）之间的强相关性，进一步给出在有限数据与无限数据（单次遍历）两种情形下的最优计算分配策略。 ①首次为自监督潜在空间预测架构（JEPA）给出完整的缩放定律；②揭示LeVJEPA在有限数据情况下对模型规模的补偿效应；③发现与语言模型不同，LeVJEPA在新鲜数据上更具数据效率，且在多任务上测试损失与性能高度相关。 采用ViT编码器+投影器、SIGReg正则化、Muon+AdamW优化、块因果注意力、随机遮掩等技术；通过多尺度实验（6种模型尺寸、不同数据子集）、EMMA、以及多检查点训练曲线拟合等方法构建经验缩放模型。 使用四大视频混合语料（BVD‑V‑55M、PE Video、K710、SSv2）约170,000小时；下游评测包括ImageNet‑1K、ImageNet‑V2、SSv2、K710、LIBERO以及LIBERO‑Plus。 通过对比已拟合的主缩放定律、单次遍历缩放定律以及Chinchilla/Chimera等基准，展示LeVJEPA在给定计算下实现更低的可约损失；在下游任务上，模型规模越大、测试损失越低，准确率/成功率提升显著，Pearson相关系数在0.87–0.99之间。 实验依赖固定权重混合语料，导致复访数据对缩放定律的影响较大；单次遍历缩放定律并非真正的“新鲜数据”情况；当前推断精度约2%（对γ约6%不确定性），在更大规模下的外推仍需更精细实验；对不同模型架构或数据类型的跨域比较存在混杂因素。

---

## 889. Resource Utilisation and Optimization for Sustainable Computing

**arXiv ID:** 2612.06143 | [PDF](https://arxiv.org/pdf/2612.06143v1)

**作者:** Mayank Patel `[一作]` (Dhirubhai Ambani University), Minal Bhise `[通讯]` (Dhirubhai Ambani University)

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Tabular` `Text` `Review/Survey Paper`

对原始数据查询处理及资源利用相关技术和工具进行系统综述。 通过构建原始数据成熟度层级和处理架构，系统化归纳关键问题与解决方案，重点突出增量/部分加载、资源感知调度与机器学习预测等创新方向。 涵盖原始数据引擎（如 NoDB、SCOPE、PostgresRAW）、传统 DBMS、混合体系、缓存与索引技术、增量/部分加载方法、资源监控工具（top、iotop、sar 等）以及基于机器学习的成本与资源预测模型。 未使用具体实验数据集，而是综述了众多研究论文中使用的各种原始文件格式（CSV、JSON、HDF5、FITS、日志等）及其对应工具。 对比已有工作中的加载时间、查询执行时间、能耗与资源占用等指标，指出增量/部分加载和资源感知调度可显著降低成本，尽管缺乏统一评测框架和跨平台对比。 仍缺少统一轻量级原始数据管理系统，NP‑hard 的分区与资源调度问题难以最优求解，现有工具多为单一研究组闭源，难以互操作和迁移，导致研究进展受限。

---

## 890. Fewer Guesses, Expensive Guesses: The Practical Impact of Grover's Algorithm on Password Cracking

**arXiv ID:** 2612.06234 | [PDF](https://arxiv.org/pdf/2612.06234v1)

**作者:** Cillian Vickers-Hayes `[一作]` (Trinity College Dublin), Hazel Murray `[通讯]` (Munster Technological University)

**关键词:** `Cryptography and Security` `Safty and Privacy`

研究Grover算法对密码破解的实际影响，构建容错量子资源模型评估攻击时间与硬件成本。 首次将哈希电路资源估计与表面码错误纠正结合，提出全深度与魔法状态受限两种模型，揭示量子攻击的跨越点低于传统预期。 利用Grover搜索、可逆哈希电路（如SHA‑256）、表面码量子错误纠正、魔法状态稀释及资源估计框架。 使用公开的量子电路资源估计（Amy et al., Jang et al., Song et al.）以及单GPU SHA‑256 哈希吞吐率（22.1 GH/s）作为基准。 将量子攻击的预估运行时间与单GPU或多GPU的经典暴力搜索时间比较，得到跨越点约60–80位搜索空间；即使在非均匀密码分布下，量子攻击仍落后于经典GPU，显示查询量子优势未转化为实际加速。 未包含完整内存硬件实现（Argon2、scrypt）、QRAM、并行Grover搜索、编译延迟等；模型假设表面码参数和魔法状态生成速率，可能低估实际硬件需求，并未考虑字典实现开销与错误累积。

---

## 891. Wind2Damage: Physics-Informed Dual-Task Learning for Pre-Landfall Prediction of Hurricane Wind-Induced Building Damage

**arXiv ID:** 2612.06178 | [PDF](https://arxiv.org/pdf/2612.06178v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 892. A Model-Guided Testing of Client-Side DNS Resource Record Handling

**arXiv ID:** 2612.06221 | [PDF](https://arxiv.org/pdf/2612.06221v1)

**作者:** Radowan Mahmud Redoy `[一作]` (University of Virginia), Yixin Sun `[通讯]` (University of Virginia)

**关键词:** `Networking and Internet Architecture`

开发了基于模型的 DNS 客户端资源记录处理测试框架 DREAM，并通过符号模型生成 5,258 条测试用例，实测 5 大浏览器在 5 种操作系统上，发现 20 条行为差异。 首次将形式化建模与符号可达性分析应用于 DNS 客户端，可枚举可选与未规范行为，并通过路径保持的 concretization 自动生成测试，系统揭示浏览器实现差异。 利用 Maude 重写逻辑模型进行符号可达性与模型检查；路径保持编码将执行路径转为 DNS 区域文件；Selenium/Appium 自动化测试；PCAPdroid、RVI 抓包；测试用例最小化与边界探索；交互式与 RFC 作者和浏览器厂商沟通。 自行构造 5,258 条测试用例；使用 Tranco top‑million 公开 DNS HTTPS 数据集评估实际记录触发情况；实验环境使用自建递归解析器和权威服务器。 对 5 大浏览器（Chrome, Firefox, Safari, Edge, Brave）在 5 OS（Windows, macOS, Ubuntu, Android, iOS）运行相同测试集；通过捕获 PCAP 与服务器响应对比确定实现差异；测试生成时间与 5,258 条用例覆盖了约 20 条 RFC 违规/实现差异，验证框架有效。 受限于模型规模，需对记录数、链深度等做界定；未覆盖所有 RFC 新功能；测试仅针对选定浏览器版本；部分行为依赖网络环境与服务器实现；未实现动态运行时监测。

---

## 893. Cost-Effective Maintenance of Requirements-Test Alignment via Quantized LLMs

**arXiv ID:** 2612.06203 | [PDF](https://arxiv.org/pdf/2612.06203v1)

**作者:** Erik Lindstrand `[一作]` (Chalmers University of Technology and University of Gothenburg), Francisco Gomes de Oliveira Neto `[通讯]` (Chalmers University of Technology and University of Gothenburg)

**关键词:** `Software Engineering` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

研究量化大型语言模型在需求‑测试追踪生成中的成本效益。 将GPTQ、AWQ等量化技术应用于RT追踪任务，并系统评估其精度与资源消耗的权衡。 采用Mistral‑7B模型的全精度与量化版本（GPTQ、AWQ、AQLM），使用prompt模板生成追踪链接，并衡量准确率、召回率、F1、推理时间与GPU内存消耗。 使用四个工业/公开RT数据集（AMINA、BTHS、HealthWatcher、Mozilla），对其中的子集进行实验。 通过平衡准确率、精确率、召回率和F1与推理时间、VRAM等指标进行对比；实验显示GPTQ和AWQ与全精度模型保持相当的效果，VRAM下降超过一半，但推理时间略增；AQLM在效果上明显不足。 仅评估单一模型与固定量化配置，缺乏对其他模型或更激进量化的测试；数据集规模有限，推理时延并未必下降，且实验受硬件/环境约束。

---

## 894. Pegasus: Probabilistic Performance Guarantees for On-Demand Provisioning of Service Compositions

**arXiv ID:** 2612.06197 | [PDF](https://arxiv.org/pdf/2612.06197v1)

**作者:** Boris Sedlak `[一作]` (TU Wien), Schahram Dustdar `[通讯]` (TU Wien)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Audio` `Point Cloud` `Image` `Time Series`

利用单服务基准构建高斯过程模型，并结合排队理论闭式求解，提供未部署服务组合的尾部延迟保证。 创新点在于：①将贝叶斯不确定性转化为保守边界，②用 Kingman 指数上界对多服务器队列做闭式求解，③实现线性时间零射击保证，避免了全组合基准的昂贵成本。 核心技术包括：高斯过程回归（GP）预测执行时间与不确定性，利用矩生成函数（MGF）与外部到达 Laplace 变换求解排队衰减率，Kingman 指数上界推导等待时间分布，最后使用联合上界合成整个 DAG 的尾部延迟保证。 数据集：15 个音频、激光点云和视觉应用中的 3–6 个服务组合；每个服务从 50–200 次孤立基准（1 min 每次）得到执行时间分布；完整组合共 150 次 1 min 运行用于评估真实 P₉₅ 延迟。 与 GP Sum、GP Queue、Quantile Union、Conformal、Fluxion 等基线相比，Pegasus 在所有 15 个组合上均保持 100%（γ=95%）有效性，且中位数 tightness 为 1.97×，显著优于仅满足的 Conformal 4.94×；在 63 服务的 map‑reduce 任务中实现约 10 s 的推理时间，体现线性复杂度。 局限性：假设服务执行时间为子高斯、无 CPU 拥塞、固定传递时间、外部到达过程与内部一致；在高负载或多租户硬件争用、非子高斯尾部、分布式网络延迟时，保证可能失效；且需要对每个服务至少 50 次基准以确保误差控制。

---

## 895. NetHack+: A Configurable Environment for Long-Horizon Agent Research

**arXiv ID:** 2612.06161 | [PDF](https://arxiv.org/pdf/2612.06161v1)

**作者:** Jonathan Liu `[一作]` (Princeton University), Seth Karten `[通讯]` (Princeton University)

**关键词:** `Computation and Language` `Reinforcement Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

本文提出一种可配置的 NetHack 引擎，支持快速多游戏并发、状态快照、可编程观察/动作接口，并将现代 LLM 代理（Prime Agent、Claude Code）与之集成，定义了新的平衡进展度量 BAL_min，并实现了基于 Go‑Explore 的检查点探索算法 PAE；在多 LLM 上评估其性能。 创新点包括：① 将 NetHack 引擎重构为可快照、可定制的架构，显著提升吞吐量和可调度性；② 提出 BAL_min 取代 BALROG 的最大化分数，鼓励深度与经验同步提升；③ 开发 PAE 进行检查点回溯与探索，显著提升多次尝试的最终分数。 使用技术包括：大语言模型（GLM‑5.2、GPT‑5.6、Gemini‑3.7、Qwen‑3.8 等）与自定义 Harness；基于 POMDP 的游戏建模；Go‑Explore 风格的检查点搜索；自定义观察格式（ASCII、JSON）与技能接口；成本与收益的 Pareto 分析。 主要数据集为 NetHack 官方游戏环境（全局状态共享）、MiniHack、TextWorld 与 Crafter，用于验证 PAE 的跨环境推广；评估采用 BAL_min 以及与 BALROG 榜单对比。 与 BALROG 基准比较，GLM‑5.2 在全视角下达 11.38%（相当于 BALROG 单次尝试 4.03% 的 2.8×），在雾视角下 6.03%；成本降低 94%，吞吐量提升 2.1×；在 MiniHack、Crafter、TextWorld 上表现提升约 71%。 局限性：仍然需要大量尝试（如 30‑100 次）才能取得显著成绩；BAL_min 仍依赖人类经验映射，可能对极端策略产生误导；检查点回溯不恢复 RNG，导致探索多样性受限；在极难的 NetHack 目标（如完整升阶）仍未突破；对新手或更强 LLM 的适用性尚未充分验证。

---

## 896. Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs

**arXiv ID:** 2612.06243 | [PDF](https://arxiv.org/pdf/2612.06243v1)

**作者:** Mohit Singh Chauhan `[一作]`, Dylan Bouchard `[通讯]`

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

研究文本水印对大型语言模型不确定性量化（UQ）方法的影响，评估四种水印方案对 token‑probability、self‑consistency、reflexive 等 UQ scorer 的 AUROC 变化，并提出“echoed‑salt generation”黑盒恢复技术。 首次系统化量化水印对 UQ 的影响，并证明在无键或重用键情况下 UQ 失效；提出通过在采样前加入随机盐来恢复自一致性评分的性能，且能在不改变模型或水印的前提下恢复几乎全部性能。 采用 UQ scorer（token entropy、sequence probability、semantic entropy、self‑consistency）、四种文本水印（KGW、DiPmark、SynthID、GumbelSoft）、黑盒盐生成技巧、AUROC 评估；使用 LLM 生成与 GPT‑6‑luna / Grok‑4.20 的 API 交互。 TriviaQA、NQ‑Open、PopQA、GSM‑Plus 四个短文本问答/算数数据集；以及公开模型（Qwen3‑8B、Gemma‑4‑12B、Llama‑3.1‑8B、Phi‑4、Nemotron‑Nano‑9B）和两款商业 API。 在全访问场景下，UQ AUROC 几乎不变；在 API 访问且水印为 SynthID/GumbelSoft 时，token‑probability scorer 下降 0.05–0.09，self‑consistency 下降 0.10–0.15；使用 echoed‑salt 后恢复至与无水印相差 ≤0.01；在商业 API 上也实现了完全恢复。 限制包括：需要模型遵循盐指令；盐对不同模型/任务可能产生偏差；仅在温度 1 的采样下评估；仅针对 self‑consistency scorer；长文本、低温度或不同水印参数可能影响恢复效果。

---

## 897. Asymptotic inapproximability bounds for MMS allocations

**arXiv ID:** 2612.06238 | [PDF](https://arxiv.org/pdf/2612.06238v1)

**作者:** Uriel Feige `[一作]`, Vadim Grinberg `[通讯]`

**关键词:** `Computer Science and Game Theory`

提出了一个线性规模的反例实例，展示在仅有两种加性估值类型时，最大最小份额（MMS）分配无法达到 1-Ω(1/log n) 的近似比，并同样适用于工作分配（chores）问题。 创新点在于：1) 将之前需要线性数量物品和大规模物品类型的构造压缩到 O(log n) 种物品类型；2) 通过基准估值 w 与细小的缺陷函数 d 共同构造两种估值，保证所有物品共享同一优先顺序；3) 证明并利用两个唯一的 MMS 分区（P₀、P₁）以及“假设性物品”扩展，构造可扩展到任意足够大的 n 的实例；4) 同时给出对 chores 的对应证明。 使用的技术包括：基准加性估值 + 缺陷偏移；层级化物品价值结构；MMS 分区唯一性证明（通过余数与计数论证）；假设性物品（dummy items）与最后层级调整以实现任意 n；以及对两种估值类型的可接受性分析。 未使用外部数据集；所有结论均来自理论构造与证明。 与已有工作（如 1-Ω(1/log²n) 下界）进行比较，说明该构造在物品数量线性、估值仅两种且物品类型极少的限制下已逼近已知上界；证明了在这些限制下，MMS 近似比的最佳上限无法超过 1-Ω(1/log n)。 局限性包括：仅适用于两种加性估值类型；构造需要特定层级结构和缺陷函数，难以直接推广到更一般的估值模型；对物品数量和类型的特定限制（O(log n) 种物品类型、每束最多 4 件物品）。

---

## 898. Style or Signature? Emoji Fingerprints of AI Coding Agents in Pull Requests

**arXiv ID:** 2612.06172 | [PDF](https://arxiv.org/pdf/2612.06172v1)

**作者:** Zainb Maged Arafa Zahran `[一作]` (Queen's University), Yuan Tian `[通讯]` (Queen's University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Classification` `Recognition` `Text`

研究了AI编码代理在GitHub拉取请求（PR）中使用的表情符号，并通过严格的Unicode emoji检测和多层模板过滤（代理级、语料级、仓库级）将模板emoji与代理自行编写的emoji区分，进而构建代理的emoji指纹并评估其识别能力。 创新点在于①提出了一套严格的emoji检测和三重模板过滤规则，显著剔除模板带来的噪声；②系统量化了模板对emoji计数的影响，发现约80%emoji主要来自模板；③即使去除模板，代理仍在emoji密度、位置、范围等特征上表现出显著差异，可通过机器学习实现高于随机的识别。 技术包括：严格Unicode emoji检测器、正则模板过滤规则、词频统计、Shannon熵、词汇稀疏化、Kruskal–Wallis、Chi‑square、Cliff's δ、机器学习分类器（逻辑回归、随机森林）以及自定义emoji类别分组。 使用了AIDev v5数据集，包含7.69 M PR，来自六个AI编码代理。研究聚焦于包含emoji且去模板后留下的645 k PR。 在不同拆分协议（随机、仓库分离、时间分离）下训练分类器，模板保留时macro‑F1≈0.85；去模板后macro‑F1下降至≈0.62，仍显著高于随机（≈0.17）。多项统计指标显示7/9连续变量表现出中等或较大效应。 局限性包括：模板阈值设定主观且可能漏检变体；仅检测Unicode emoji，未覆盖ASCII表情；样本高度依赖活跃代理（Copilot、Claude Code）导致结果偏倚；未对emoji情感意义进行人工验证；仓库内部非独立性和时间/版本漂移限制外部效度。

---

## 899. DisasterWorld: A Benchmark for Survivor Search in Immediate Post-Disaster Response

**arXiv ID:** 2612.06219 | [PDF](https://arxiv.org/pdf/2612.06219v1)

**作者:** Krrish Jain `[一作]` (Carnegie Mellon University), Sebastian Scherer `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Convolutional Neural Network` `Vision Language Model` `Vision-Language-Action Model` `Reinforcement Learning` `Image` `Video` `Multimodality` `Benchmark`

创建了一个针对灾害初期阶段多目标幸存者搜寻的机器人团队仿真基准，涵盖四类灾害（火灾、龙卷风、地震、飓风）和两种场景（城市、郊区），并生成物理稳定的碎片、基于事件报告的幸存者放置以及完整的地面真值； 创新点在于：① 将灾害损伤模拟与物理仿真结合，生成可重现且可扩展的多场景环境；② 采用证据驱动的幸存者放置方法，提升场景真实性；③ 引入时间敏感的多目标搜索评估指标（TIP、Progress、PPL），使评估更贴合救援任务； 使用技术包括：过程化场景生成（基于OpenStreetMap统计）、物理仿真（Isaac Sim）实现碎片稳定化、视觉-语言模型（YOLO‑World、BLIP‑2）用于目标检测、生成式视觉语言模型（Co‑NavGPT）用于任务分配、以及多机器人协作框架（AirStack）； 使用的数据集是120个由程序生成的灾害环境，每个环境包含5个幸存者配置，场景覆盖四种灾害、两种局部、三种损伤级别，总共24种几何结构；数据来源于OpenStreetMap、Unreal Engine资产以及Objaverse‑XL； 通过对5种基线搜索策略（Lawnmower、Frontier、VLFM、Co‑NavGPT、RAVEN）进行实验，采用TIP、Progress和PPL三项指标进行比较；结果显示RAVEN在TIP和Progress上表现最佳，但整体发现率仍低（约3%），Frontier在PPL上稍优，表明当前方法在搜索效率与时间敏感性方面仍有限； 局限性包括：① 基准仅涵盖静态灾害场景，未考虑灾害动态演化和实时环境更新；② 仅在仿真中验证，缺乏真实机器人实验与物理硬件验证；③ 基线方法普遍性能有限，未能充分利用协作与视觉识别的潜力；④ 评价指标虽然加入时间因素，但对复杂目标遮挡和多姿态幸存者的检测仍表现不足。

---

## 900. Path Grammars: Separating Surface Order from Structure in Incremental Syntax

**arXiv ID:** 2612.06231 | [PDF](https://arxiv.org/pdf/2612.06231v1)

**作者:** Aarne Talman `[一作]` (University of Helsinki), Stergios Chatzikyriakidis `[通讯]` (Institute for Language and Speech Processing, Athena Research Center)

**关键词:** `Computation and Language`

本文通过引入路径语法，将传统上下文无关语法的推导过程重新定义为栈控制的左到右路径推导，保持词序与树结构的增量性，并在此基础上加入斜线类别与LINK结构以实现前置成分的即时定位和链接附加，同时通过堆叠斜线进一步提升到线性索引语言，能够生成跨序依赖。 创新点在于：①将句法树构造转化为栈控制的路径推导；②对斜线类别与LINK的形式化与实现；③引入堆叠斜线以获得线性索引语言的能力，从而首次实现增量性、可识别性与跨序依赖的统一。 主要技术包括：形式化语法定义、推导关系的递归定义、归纳证明、机械化证明（Coq）以及对线性索引语法的归约与模拟。 本文未使用实验数据集，全部以理论证明与形式化模型为主。 通过与传统CFG、动态句法、GPSG、TAG等已有框架的理论比较，并利用Coq机证验证语法等价性与复杂度；基本与扩展路径语法的识别复杂度为O(n³)，堆叠斜线模型的识别复杂度为O(n⁶)。 主要局限：堆叠斜线模型的识别复杂度较高；缺乏实际语料的实验验证；对语义层面的关联与更新处理尚未展开；以及对空串处理的细节仍需进一步研究。

---

## 901. Diffusion-Based View Synthesis Revisited

**arXiv ID:** 2612.06207 | [PDF](https://arxiv.org/pdf/2612.06207v1)

**作者:** Jian Zhang `[一作]` (Texas A&M University), Zhiwen Fan `[通讯]` (Texas A&M University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Video`

提出了一个单一的视频扩散模型（ViewNext），同时实现稀疏视角合成和连续相机轨迹生成； 创新点在于：① 只保留预训练视频模型的本身特性，针对高噪声场景添加显式相机条件；② 引入摄像机寄存器（camera registers）和联合帧姿态扰动，解决压缩潜在空间中帧级相机控制失效问题；③ 统一稀疏视角与轨迹任务，使用同一套权重和相机分支，互相强化。 使用了MiniMax‑H3预训练视频扩散器（flow‑matching transformer），结合了相机相对位置编码（UCPE）、RoPE、LoRA以及自定义相机分支；训练采用噪声级偏移（high‑noise sampling）和摄像机注册/远程替换策略。 在多种公开数据集上进行训练与评测：DL3DV‑10K、RealEstate10K、MVImgNet、uCO3D、ScanNet++、CA‑1M、SpatialVID、Tanks & Temples 等； 与多种稀疏视角基准（MIP‑NeRF 360、DL3DV‑140）和轨迹基准（DL3DV‑Traj、T&T‑Traj）对比，取得最佳LPIPS、DreamSim、PSNR（在多输入场景）、tOF以及相机准确率（相对姿态误差最低）。与几何条件方法相比，ViewNext在相机跟随精度和感知质量上均优于当前最先进模型。 局限性包括：对大幅度帧间相机运动仍需插值相机；轨迹模式的PSNR不及回归或几何条件方法；只在单一视频模型和压缩因子上验证，未展示在其他骨干或压缩比例上的泛化。

---

## 902. Compose: Orchestrating Coding Agents for Large-Scale Multi-Repository Code Migrations

**arXiv ID:** 2612.06202 | [PDF](https://arxiv.org/pdf/2612.06202v1)

**作者:** Pantazis Deligiannis `[一作]` (Microsoft CoreAI), Galen Hunt `[通讯]` (Microsoft CoreAI)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

设计并实现了Compose系统，用于集中协调多仓库的代码迁移，通过共享迁移合同、编码代理和审查视图实现从指令到变更的全链路自动化； 创新点包括：1）以迁移合同为契约，统一定义迁移目标与约束；2）每仓库本地编码代理多轮编辑并记录验证结果；3）利用AST形状与变更事实进行机械相似性编辑分组，再用LLM进行语义聚类，形成跨仓库的审查层次；4）支持迭代式反馈与重新执行，保证迁移可追溯与可控； 采用LLM（GPT-6.1、GPT-3.5）、Tree‑sitter 语法树解析、GitHub Copilot SDK 监控工具调用、Git patch 捕获、自动化验证命令、以及基于LLM的语义聚类算法； 实验数据集包括十个历史开源迁移案例（涵盖8种编程语言）和微软内部350个解析器 SDK 仓库； 评估指标包括迁移完成率、验证通过率、编辑组/语义簇压缩比例以及执行时间。十个开源迁移中，首轮6/10满足核心需求，余4/10通过反馈后完成；SDK迁移首轮285/350通过验证，第二轮完成。编辑压缩率最高达99.6%，首轮总耗时约4h45m（含多仓库迁移+审查聚类）； 局限性包括：仍需领域专家制定或修订迁移合同；编辑组聚合可能掩盖局部异常，需要人工甄别；语义聚类缺乏迁移间依赖的显式建模；LLM 的可解释性与稳定性依赖于模型版本，可能导致不一致或误分类。

---

## 903. RealRecon: Learning 3D Reconstruction on Real-World Data

**arXiv ID:** 2612.06201 | [PDF](https://arxiv.org/pdf/2612.06201v1)

**作者:** Nicolas von Lützow `[一作]` (Technical University of Munich), Matthias Nießner `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Auto Encoder` `Flow-based Model` `Image` `Point Cloud` `Mesh`

通过教师-学生框架实现从真实世界扫描与图像中训练3D生成重建模型，生成完整高细节场景与纹理； ①利用教师完成不完整扫描生成完整训练目标；②联合生成PBR材质与烘焙RGB纹理，实现真实场景外观学习；③改进图像特征提升3D对齐； 教师-学生训练、扫描条件编码、稀疏卷积特征提升、流匹配生成器、联合PBR+RGB纹理VAE、块级场景拼接； 合成数据：Physicl、SAGE；真实数据：ScanNet++、ARKitScenes/SceneFun3D；训练共约1.4万场景，测试ScanNet++、Replica、MuSHRoom； 在ScanNet++、Replica、MuSHRoom上与2DGS、DA3、MapAnything、Murre、GenRecon等基线比较，Chamfer距离、F-score和法向一致性均明显优于对手；教师完成扫描在NKSR、Seen2Scene上也取得更高F-score； 材质仍仅从合成数据学习，RGB纹理易受投影误差模糊，教师无法纠正大型扫描错误，块级推理可能出现全局不一致；

---

## 904. Autonomous navigation of interconnected tethered drones in a partially known environment with obstacles

**arXiv ID:** 2612.06188 | [PDF](https://arxiv.org/pdf/2612.06188v1)

**作者:** Michele Bolognini `[一作]` (Politecnico di Milano), Lorenzo Fagiano `[通讯]` (Politecnico di Milano)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Point Cloud`

设计了离线配置规划与在线MPC双阶段控制，实现在部分已知环境中通过电缆牵引的多架无人机链条安全导航。 创新点在于提出基于LiDAR的凸多面体自由空间近似方法，并将其嵌入MPC实现对连结绳索与障碍物的实时碰撞避免，同时通过递归可行性策略保证在线问题可解。 采用线性二次型控制、凸/非凸优化（NLP、LP、QCQP）、MPC、LiDAR测距融合与凸多面体构造等技术。 未使用公开数据集，全部在MATLAB/Simulink仿真环境中使用三架无人机及地面站进行实验。 仿真结果显示离线规划能给出可行配置，在线MPC平均求解时间0.23 s，能够在存在未知障碍时成功避障并收敛到目标，满足实时要求。 局限在于仅处理静态障碍，动态障碍处理仍未完成；对LiDAR精度与遮挡敏感；对大规模多机系统的计算量尚未深入评估。

---

## 905. E8Q: Near-Optimal Low-Bit Vector Quantization Leveraging E8 Lattice Geometry for Fast Vector Search

**arXiv ID:** 2612.06162 | [PDF](https://arxiv.org/pdf/2612.06162v1)

**作者:** Shuhang Lu `[一作]` (Shanghai Jiao Tong University), Fan Wu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Databases` `Retrieval` `Compression` `Computational Efficiency` `Image` `Text`

本文提出了一种基于E8晶格根的低位向量量化器E8Q，可在1位/维（甚至0.5–1位/维）无训练下实现高质量方向量化，并支持FastScan加速。 创新点包括：① 训练无关的E8根代码本实现最高已知的1‑bit相似度0.825；② 通过对称块划分实现本地子比特压缩（0.5–1 bpd）；③ 设计了多种LUT拆分方案实现跨 SIMD 架构的FastScan；④ 给出全局/局部近似最优性保证（≥95.26%全球最优，≥99.49%局部最优）。 采用的技术有：E8晶格根代码本、随机旋转、方向量化、无偏距离估计、FastScan SIMD LUT拆分、对称块划分与子比特码本构造。 使用六个公开数据集：SIFT、GIST、DeepImageNet、Text Embeddings，维度从128到1536，规模从100万到10亿，涵盖图像与文本嵌入。 在IVF框架下与SQ、PQ、RaBitQ、SAQ等方法对比，1 bpd时E8Q在99.07%召回下QPS提升高达77.8%；在0.5–1 bpd时召回提升10.83%；距离估计误差平均降低约9%。 限制：目前仅针对低位量化（1位或更低），未提供高精度多位率方案；依赖随机旋转，可能对非欧氏或分布极端的数据表现未知；子比特压缩在极低维度下效果待进一步验证。

---

## 906. Differentiable 3D Quantum Transport Beyond Potentials

**arXiv ID:** 2612.06186 | [PDF](https://arxiv.org/pdf/2612.06186v1)

**作者:** Eshwar R A `[一作]` (PES University), Shreyus Goutham Kumar `[通讯]` (PES University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Physics Related`

本论文提出了一种可求导的三维有限体积非平衡格林函数（NEGF）求解器，并在此基础上实现了针对有效质量场、网格几何、引线参数及器件‑引线耦合的全精确梯度（逆向传播）计算。 创新点包括：
1) 对非均匀、方向相关的有效质量做一致的有限体积离散并推导其梯度；
2) 采用精确的 Stein 方程求解异质引线的表面格林函数，并提供可逆的显式导数；
3) 纠正了不匹配接触层的自能；
4) 通过手写的递归反向传播和分段检查点技术，将梯度计算的内存需求压缩至自动微分的 1/16，且仅需一次额外求解；
5) 在完整的三维问题中验证了梯度与有限差分的一致性。 技术栈包括：
- 三维有限体积离散（面电流保守的平均法）；
- 递归格林函数（RGF）求解块三对角系统；
- 隐式微分（对表面格林函数求解的 Stein 方程求导）；
- 线性代数（稠密 LU、特征分解、对角跳跃求解）；
- PyTorch 自动微分与自定义 Autograd 函数；
- 片段式检查点（segment checkpointing）实现内存优化。 使用的测试数据集主要是合成的纳米结构：
- AlxGa1−xAs 8×8 nm 核壳量子线（含阱、障壁、间隔层）;
- Si/SiO₂ 3×3 nm 电子通道模式滤波器；
- 3D 核壳量子点与外延连通的示例（Mosallanejad 等）；
- 1D 单层和多层分段器件的基准比较；
- 通过独立的 dense oracle 进行的有限差分基准。 方法对比：
- 与 1D diff‑negf、先前的 3D FV‑NEGF 代码对比，验证了传输、能级、矩阵块的相同或更高精度；
- 通过全密集逆推算与自动微分、手写反向传播在梯度一致性（10⁻¹² 级）上的比较；
- 内存量：自动微分 ~10‑16 MiB/块，手写逆向传播 ~2‑3 MiB/块，checkpoint 进一步降至 ~√M 级；
- 计算时间：对 M=256、单能量，前向求解 ~5 ms，梯度求解仅为 1–3× 额外，且显著低于差分法（需 30 倍前向解）。 局限性：
- 计算规模受 M³ 复杂度限制，典型交叉截面 M≤400；
- 仅支持正交网格、对角质量张量、单束缚周期引线；
- 单带有效质量模型，未包含自洽电势或散射；
- 仅适用于小型设计优化，未验证大尺寸或高通道数情况；
- 对几何或质量的极端梯度误差在某些问题中影响不大，但在质量对设计目标敏感的情形仍需更精确导数。

---

## 907. A Mixed-Integer Optimization Approach for Finite 2D Tiling Problems

**arXiv ID:** 2612.06175 | [PDF](https://arxiv.org/pdf/2612.06175v1)

**作者:** Yossi Daniel `[一作]` (Bar-Ilan University), Hillel Kugler `[通讯]` (Bar-Ilan University)

**关键词:** `Artificial Intelligence` `Optimization`

提出了一种基于混合整数二阶锥规划（MI‑SOCP）的二维拼图（Tangram）求解框架，并引入网格离散化与Fine‑Tuning优化（FTO）来从离散解恢复连续解。 创新点在于：①将连续几何搜索空间映射到离散格子，实现可处理大规模变量的 MI‑SOCP；②利用Sutherland‑Hodgman裁剪和Minkowski差预计算可行放置字典，剔除对称与冗余状态；③在求解后加入FTO阶段仅优化平移，显著提高精度并验证解的可行性；④在实验中实现了极高的成功率和显著降低的运行时间。 使用的技术包括：Sutherland‑Hodgman裁剪、Minkowski差、网格离散化、字典生成与约束编码、MI‑SOCP建模、Gurobi求解器、MATLAB及C++ MEX加速、Fine‑Tuning优化（顶点匹配+连续平移最小化）。 数据集为50个标准Tangram拼图实例（不同几何复杂度），所有数据与代码已公开。 对比方法为遗传算法（GA）和模拟退火（SA）。MI‑SOCP在30分钟时间限制内实现98%（49/50）成功率，GA和SA分别为0%和6%。MI‑SOCP平均求解时间远低于GA（全部>15 min）和SA（≈30 min），且在大多数实例下能在15 min以内完成。 限制包括：①需要先选择网格分辨率，粗网格会导致量化误差，细网格会显著增加字典规模和求解时间；②目前未启用严格的非重叠约束，主要通过FTO校正；③仅在二维平面上验证，3D扩展仍需进一步研究；④对极其复杂或非凸形状的目标，字典生成与约束仍可能成为瓶颈。

---

## 908. Dr. SAM3: Towards Generalizable Text-Prompted 3D Medical Segmentation

**arXiv ID:** 2612.06248 | [PDF](https://arxiv.org/pdf/2612.06248v1)

**作者:** Sangwoo Youn `[一作]` (University of California, Santa Cruz), Yuyin Zhou `[通讯]` (University of California, Santa Cruz)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Vision Language Model` `Prompt Engineering` `Biomedical Data` `Multimodality` `Computed Tomography` `Magnetic Resonance Imaging` `Positron Emission Tomography`

改进SAM3的训练与推理策略，使其在医学体积中仅通过文本提示即可实现高质量分割，并保持原有架构； 通过模态平衡采样、稀有目标重采样、邻片连续序列训练以及跨视角投票等技术，解决医学数据不平衡和分布漂移问题； 利用SAM3基础模型、图像编码器特征、文本编码器、mask传播跟踪器、重采样与对齐、跨视角投票等技术； MedSegFM（75个多模态数据集）用于训练与验证，外部评测使用RAOS-Real CT、LiQA MR、QUADRA-HC PET等数据； 与Text3DSAM、Medal-S、BiomedParse-V等基线相比，外部CT、MR、PET的Dice平均提升约4–5点，CT强度转换下仅下降2点，MedSegFM上取得最高语义Dice 77.8和实例F1 40.5； 仅支持文本提示；对小尺寸或低采样体积依赖采样策略；多模态融合细节仍有限。

---

## 909. FastLVU: Fast Long-Video Understanding via Parametric Memory Retrieval

**arXiv ID:** 2612.06169 | [PDF](https://arxiv.org/pdf/2612.06169v1)

**作者:** Chuiyun Wu `[一作]` (Huazhong University of Science and Technology), Qi Tian `[通讯]` (Huawei Technologies Ltd)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Computational Efficiency` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Large Language Model` `Video` `Text` `Multimodality`

提出了 FastLVU，一个利用可重用参数化记忆的长视频问答框架，能高效定位视觉证据并仅使用原始帧完成回答。 核心创新在于：①递归超网络实现线性复杂度的本地与全局记忆构建；②基于记忆的 LoRA 更新在每个问题中生成特定参数，从而用文本查询就能快速评估段落相关性；③通过记忆检索选取原始帧，而不是直接在压缩记忆中推理，兼顾精度与效率。 技术方法包括：可冻结的 VLM（如 Qwen3-VL-4B、Qwen3.5-4B/9B），递归超网络（Memory Writer + Parameter Decoder），LoRA 参数更新，查询门控，全局/局部记忆融合，列表排序损失（包含 counterfactual、positive、anchor 辅助项），以及两阶段训练（记忆内部化 + 检索适配）。 使用的数据集：LLaVA-OneVision-1.5/2、FineVision、LLaVA-Video-178K、VideoChat-Flash、GenS-Video-150K 进行训练；评测数据集包括 LongVideoBench、LVBench、CG-Bench (Mini)、MLVU。 与基线对比：在四个长视频基准上，FastLVU 在 Qwen3-VL-4B/4B+ 上相较于均匀采样提升 6.8%–13.4%，在 LVBench 上比 OTFS（同基线）提升 0.6%–4.3%；在参数化记忆方法中，在 LVBench 上比 video‑SALMONN S 提升 6.4%，比 MIT^3 提升 13.4%。在重复查询场景下，单 A800 GPU 上每个问题的平均时间从 100.5 秒降至 9.8 秒（10.3×加速），峰值 GPU 内存从 64.9 GiB 降至 13.4 GiB。对视频库检索的扩展也实现了 45.1% 的 QA 准确率，显著优于 Caption+BM25。 局限性：使用固定大小的视频块，可能导致事件跨块切分，影响检索质量；记忆构建仍需 80.5 秒/视频，虽比其他方法快，但在极大视频上仍有提升空间。

---

## 910. MedLean: A Modest Step Toward Reviving Formal Medical Verification as a Safety World Model in the Era of MLLMs

**arXiv ID:** 2612.06157 | [PDF](https://arxiv.org/pdf/2612.06157v1)

**作者:** Zhihao Tang `[一作]` (Tsinghua University), Jun Zhao `[通讯]` (JD Health International Inc)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Large Language Model` `Reinforcement Learning` `World Model` `Text` `Biomedical Data`

本文提出 MedLean，一种基于 Lean 4 的医疗规范执行框架，结合离线指南编译器、Z3 全空间审计与在线验证核，实现在多癌症案例中对 LLM 生成的护理计划进行完整、可解释的合规审计与闭环修正。 创新点在于将形式化医学验证与多模态大语言模型（MLLM）双向协同：1）使用 Lean 4 进行可验证的规则编译与全空间审计，消除传统工具的编码、提取与输出不可读问题；2）在 LLM 推理时提供严格的三值逻辑检查、可解释反馈与 {0,1} 终端奖励，支持 RLVF 与安全世界模型的闭环训练。 核心技术包括：Lean 4 形式化规则语言与证明；Z3 SMT 进行全空间检查；三值逻辑状态模型；闭环结构化反馈机制；以及基于规则的可解释诊断与奖励生成。 数据集为四份 2026 年版肿瘤指南（NCCN 非小细胞肺癌、SCLC、CSCO NSCLC、CSCO 胃癌）共 1,861 条可执行规则，评估基准为 428 份结构化多癌症案例，涵盖主干、扩展与新路径三类场景。 与直接 LLM、单一声明过滤、原始规则脚本等基线对比，MedLean 在 428 例中实现 98.4%~100% 的完整计划认证，零高危与盲目发布，且在主干集上从 0% 提升到 99.7% 的完整性；在扩展与新路径集上也显著超越基线。性能方面，在线验证平均毫秒级，且允许最多两轮修正。 局限包括：仅针对结构化案例验证，未评估真实 EHR 文字提取误差；未覆盖多学科、时间序列与患者特异性临床路径；验证仅基于编码的指南合规性，未进行临床效能盲评；RLVF 训练尚未完成；以及剩余 143 条规则仍为部分/待定，需进一步本地化。

---

## 911. Preference-guided Pareto enhancement for complementary low-light object detection

**arXiv ID:** 2612.06155 | [PDF](https://arxiv.org/pdf/2612.06155v1)

**作者:** Augustina C. Amakor `[一作]` (Paderborn University), Sebastian Peitz `[通讯]` (Paderborn University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Domain Adaptation` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Image`

设计了一种检测器感知的多目标偏好引导 Pareto 增强框架，利用轻量级零参考光照与对比度增强网络产生多种低照明图像表示，以提升目标检测性能。 将增强与检测目标分离为六个独立目标，并通过偏好引导 Pareto 探索获得多样化的表示；提出验证引导子集选择方法，实现数据集特定的低成本融合。 轻量级曲线估计增强网络(LE-CE)、多目标优化与偏好引导 Pareto 探索(PPE)、检测器指导的损失(L_det)、加权盒融合(WBF)与多目标损失平衡、零参考学习与噪声感知门控。 ExDark、DarkFace、LLVIP 三个低照明目标检测数据集。 与传统多曝光基线对比，使用 YOLO11n 与 RT-DETR-L 两种检测器；Pareto族在 ExDark、DarkFace、LLVIP 上实现更高的超越原始图像的目标恢复、独占恢复与 oracle 覆盖，并在共享检测器条件下取得更高的 mAP_50 与 mAP_50:95；融合时 WBF 提升 recall，但 precision 下降；Compact Pareto 在部分数据集上接近完整族效果。 成本与复杂度随表示数目增加而升高；对某些数据集（如 DarkFace）提升有限；融合方法仍需改进以平衡 recall 与 precision；验证引导子集仅在给定候选集内寻找，未探索更广泛的偏好空间。

---

## 912. Aligning Imagination to Action: Self-Imagination Post-Training for World Action Models

**arXiv ID:** 2612.06153 | [PDF](https://arxiv.org/pdf/2612.06153v1)

**作者:** Bofang Jia `[一作]` (Nanyang Technological University), Ziwei Wang `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Flow-based Model` `Video`

开发了自我想象后训练（SIP）方法，利用成功回放中模型自身想象的未来来对齐世界模型的想象与可执行动作，从而提升任务成功率。 识别并解决了想象-观察对齐与动作可执行性之间的监督不匹配，通过成功回放的二元标签选取可执行的想象未来并冻结动作专家，只训练世界模型，从而实现对齐想象到动作的后训练。 采用 IDM‑based World Action Models 结构，使用 LoRA 适配器进行后训练，目标函数为 Flow‑Matching；结合成功条件监督与自我想象流匹配技术，保持动作专家冻结。 在 LIBERO、LIBERO‑Plus、RoboTwin 2.0 仿真 benchmark 以及真实双臂机器人 AgileX PiPER 平台的四项任务上进行评估。 与原始 IDM‑based WAM 及基于回放的后训练方法相比，SIP 在 LIBERO、RoboTwin 2.0 上平均提升 3–8% 的成功率，在 LIBERO‑Plus 未见扰动下提升约 4–6%，在真实机器人中在标准与多种扰动环境下均提升约 5–10%，且保持对多任务和扰动的良好泛化。 需要手工标注成功回放；对失败回放不利用；仅适用于 IDM‑based 结构，若动作专家不够强则受限；多轮后训练可能导致想象多样性下降；未验证在更大规模或不同任务上的扩展性。

---

## 913. Agentic Data Curation: Coding Agents Can Train Policies to Privileged-Code Success Rates

**arXiv ID:** 2612.06252 | [PDF](https://arxiv.org/pdf/2612.06252v1)

**作者:** Xinyue Zhu `[一作]` (UC Berkeley), Ken Goldberg `[通讯]` (UC Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Data-Centric Learning` `Graph Neural Network` `Agentic AI` `Reinforcement Learning` `Vision-Language-Action Model` `Video` `Graph` `Benchmark`

本论文提出Agentic Data Curation框架，利用自动化编码代理迭代生成、改进特权代码、收集数据并训练策略，以最大化学生策略的成功率； 创新点在于将编码代理用于自动识别并修复数据缺陷（可观测性、策略一致性、鲁棒性），并通过循环评估与修正实现无人工干预的“教师-学生性能差距”消除； 使用的技术包括Graph-as-Policy (GaP) 编码代理、节点对齐失败分析工具、噪声注入与状态扰动数据增强、行为克隆/扩散/视觉语言动作模型等训练算法； 使用了九大公开仿真基准（robomimic、MimicGen、RoboTwin 2.0、SimScale、VABAR、RoboSimStudio、ManiSkill3、LIBERO-Long、ALOHA）共计25个任务； 与基准数据及官方训练方案对比，Agentic Data Curation将单任务平均成功率从34.5%提升至98.0%，多任务视觉语言动作模型从33.4%提升至93.6%，并在两项真实机器人任务实现零样本转移，成功率接近仿真； 局限性包括仅在固定场景分布下验证，实验多为单次迭代缺乏重复性评估，真实机器人实验仅两项，且多任务规模有限，需多代理协同提升。

---

## 914. QAPT: Question-Aware Path Tracing for Vision-Language Models

**arXiv ID:** 2612.06237 | [PDF](https://arxiv.org/pdf/2612.06237v1)

**作者:** Jiahui Fan `[一作]` (Technical University of Munich), Matthias Nießner `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

设计了一种问题感知的路径跟踪渲染管线QAPT，使得VLM在渲染时仅对问题相关的像素和路径分量进行采样，从而在保持极低样本数的前提下提升VQA准确率并实现≈10fps的交互帧率 创新点包括：①先读取问题并用相关性模块预测像素/路径重要性；②预算模块在路径和屏幕空间动态分配采样；③针对非均匀渲染对VLM进行样本感知微调，并引入非对称注意力；④两轮训练策略结合VLM教师反馈 技术手段：问题感知路径跟踪（QAPT），低分辨率G-Buffer + Open‑Vocabulary 目标检测，神经相关性模块与预算模块，基于采样分布的ViT增强与非对称注意力，Qwen3‑VL‑8B VLM微调，Blender Cycles / RTXPT+ReSTIR 渲染，加速与两轮训练框架 数据集：自制合成VQA数据集（533测试场景、9,800问答，含间接光照与复杂材质），并在CLEVR、Spatial457上重新渲染进行跨数据集验证 与四类基线比较：①统一PT、②渲染加速（EEVEE、FastGI、RTXPT+ReSTIR）、③图像空间焦点/视差（GazeVLM等）、④VLM加速（FastV、VisionZip、SparseVLM）。QAPT在≈0.8 spp平均下实现最高VQA准确率，帧率≈10fps，整体端到端时间比基线快1.6–2.8×，在两项代理任务中的成功率提升20–54个百分点 局限性：对同一视角的多问题需多次渲染；相关性模块失效可能遗漏关键区域；需要可编辑的VLM骨干进行微调；未实现在线重采样或反馈机制

---

## 915. What Makes a Market Large?

**arXiv ID:** 2612.06241 | [PDF](https://arxiv.org/pdf/2612.06241v1)

**作者:** Thanh Nguyen `[一作]` `[通讯]` (Purdue University), Thanh Nguyen (Purdue University)

**关键词:** `Computer Science and Game Theory`

本文研究在无金钱补偿的随机分配中，供应约束的设计如何影响代理人的报告激励，并提出了在多项式约束下的最小正边际容量作为衡量市场厚度的关键指标。作者证明了在此类约束下，广义概率序列（GPS）在满足一定的效用分散条件时是弱策略不变的，并给出了与之对应的不可改进的上限；同时针对更一般的约束，提出了统一预算均衡（UBE）机制，并给出了“一次激活”几何条件，证明在满足该条件下 UBE 也实现了最终策略不变性。 创新点主要有：① 在多项式约束下首次用最小正边际容量量化“市场厚度”，并给出精确的激励阈值；② 将 GPS 与市场均衡相结合，解释了为何大边际容量能抑制操纵；③ 在更一般的约束下，发现仅靠 GPS 不能得到策略不变性，提出 UBE 并证明其在“一次激活”条件下的唯一性与效率；④ 通过几何条件与机会成本定价揭示了供应灵活性对激励的正向与负向影响；⑤ 给出了实际的配额与资源分配设计方案（如学校配额、医师培训配额、日托灵活性）来提升最小正边际容量，从而强化激励。 主要技术方法包括：
- 多项式（Polymatroid）约束下的子模函数与边际容量定义；
- GPS 的同时进食（simultaneous eating）过程与耗尽价格的引入；
- 将 GPS 转化为均衡市场，利用统一随机预算模型得到需求函数；
- 构造“均衡供给”最大化收入的 LP 并利用对偶理论获得机会成本价格；
- 定义并利用“一次激活”几何条件，证明 UBE 的存在、唯一性与可通过凸二次规划求解；
- 通过“二次需求定律”与“供给定律”证明价格与需求的对立关系，从而限制操纵收益。 论文为理论分析，未使用实证数据集；但作者在正文中给出了若干实例（学校配额、日托服务、医师培训配额等）以说明理论在实际情境中的应用。 作者与传统的概率序列（PS）和随机序列（RSD）进行了对比：
- 在多项式约束下，GPS 在满足 U_i/g_i ≤ ρ+1 时实现策略不变，且此阈值是所有 SD‑efficient 与 SD‑envy‑free 机制的最优保证；
- 对于更一般约束，GPS 可能不具策略不变性，而 UBE 在满足一次激活条件时同样实现最终策略不变性；
- 在相同可行集下，UBE 的分配在 SD‑efficient 与 SD‑envy‑free 的前提下，比 GPS 的分配至少能保证更多学生获得正好可接受的对象，并且在激励方面无可比拟的优势。 局限性：
- 结果依赖于整合的多项式约束或一次激活几何条件；在更一般的供应结构中，仍可能存在无法消除的操纵收益；
- 机制假设代理人仅提供序数偏好，并使用统一随机预算模型，现实中预算分配可能并非均匀；
- 证明涉及大规模供应比例扩展，实际实现时需考虑资源可获得性与成本；
- 论文仅给出理论上可实现的唯一性与存在性，并未提供大规模实践的计算复杂度分析；
- 对于非整型资源分配或连续需求分布的情况，理论仍需进一步扩展。

---

## 916. Compensating for Time Delay in Risk-Sensitive Teleoperation

**arXiv ID:** 2612.06236 | [PDF](https://arxiv.org/pdf/2612.06236v1)

**作者:** Mason O. Smith `[一作]` (Arizona State University), Wenlong Zhang `[通讯]` (Arizona State University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Sequential` `Tabular`

本文扩展了风险敏感推理模型（RSTOM）至连续状态和动作空间，用一个CPT‑SAC策略族在线估计操作者的风险偏好，并通过共享控制实现延迟补偿，提升了人机协作的风险一致性与信任； 创新点在于提出一种数据无关、风险敏感的伙伴模型，并利用贝叶斯线性回归实现实时的风险偏好推断，以及将预测与延迟指令按置信度融合的共享控制策略； 核心技术包括CPT‑SAC深度强化学习生成风险敏感策略库、贝叶斯线性回归（Bayes‑LR）进行权重推断、动态状态分布推演、以及置信度调节的共享控制算法； 使用的实验数据集为：由CPT策略混合生成的合成操作者轨迹（数百万步）以及真实人机交互数据，后者在TurtleBot 4机器人上完成3种地图和3种延迟条件下的14名参与者实验； 通过在模拟中比较8种推断算法，Bayes‑LR在实时约束下实现最低的预测误差；在真实实验中，RSTOM伙伴相比EUT伙伴在动作一致性、主观风险一致性和信任度上显著提升，任务完成时间与碰撞数无显著差异； 主要局限包括样本量小（14人）、试验顺序固定、对操作者仅补偿观测延迟的假设、风险测量相对且仅适用于本任务，以及模型对其他非风险偏好子最优行为的解释可能不足。

---

## 917. RoboMo: Bridging Humanoid Motion Generation and Whole-Body Dynamics via a Motion-Tracker-Guided Differentiable World Model

**arXiv ID:** 2612.06159 | [PDF](https://arxiv.org/pdf/2612.06159v1)

**作者:** Chenhui Dong `[一作]` (Tongji University), Bin He `[通讯]` (Tongji University)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Representation Learning` `Transformer` `Diffusion model` `World Model` `Auto Encoder` `Video` `Audio` `Multimodality` `Sequential`

本文提出了RoboMo框架，实现了基于文本或音乐指令的全身运动生成与控制。 创新点在于融合条件扩散模型与运动掩码机制实现长时序生成，并通过可微机器人世界模型与运动跟踪策略实现执行反馈优化。 采用潜在空间条件扩散、VAE压缩、CLIP与音乐特征编码、可微动力学模型、基于梯度的执行反馈。 使用HumanML3D、AIST++、FineDance等公开动作与音乐数据集进行训练与评估。 与AR扩散、PriorMDM等基线相比，RoboMo在FID、DIV、R-Precision、BAS等指标均优越，同时在机器人执行成功率与跟踪误差上显著提升。 局限在于仍依赖预先收集的高质量动作数据，且对复杂地形与大范围动态平衡的泛化能力待进一步验证。

---

## 918. GLANCE: Global-Local Alignment of Neural and Contextual Embeddings for Brain-Language Sentence Retrieval

**arXiv ID:** 2612.06225 | [PDF](https://arxiv.org/pdf/2612.06225v1)

**作者:** Mehrnaz Asadi `[一作]` (University of California, Irvine), Terence D. Sanger `[通讯]` (University of California, Irvine)

**关键词:** `Artificial Intelligence` `Retrieval` `Recurrent Neural Network` `Transformer` `Contrastive Learning` `Time Series` `Biomedical Data` `Text`

研究了一种名为GLANCE的框架，用于在自然电影观看过程中通过sEEG记录的神经信号检索对应句子。 创新点在于将句子级全局匹配与上下文词级局部匹配相结合，并且不依赖单词出现时间标注，利用共享的神经编码器同时完成两种匹配。 技术上使用了lead‑结构的时空编码器（GRU + Transformer）、冻结的EmbeddingGemma语言模型、对比学习（多正样本InfoNCE）以及部分掩蔽的双视图训练。 数据集为Brain Treebank的13个sEEG录音，涵盖四名受试者、数个电影片段。 通过在时间块划分下的100‑way检索与持续时间匹配检索与SSENSE、BPR、DEEPER、BrainMosaic等基线对比，GLANCE在大部分记录中均获得最高Recall@10（约15%）并显著优于随机基准。 局限包括：仍需要已知句子边界和候选集、对跨受试者泛化的支持不足、对单词级时序精细定位未实现，且仅评估在单个受试者内的性能。

---

## 919. CADRoom3D: One Image, Shared Geometry, Structured Rooms

**arXiv ID:** 2612.06233 | [PDF](https://arxiv.org/pdf/2612.06233v1)

**作者:** Can Gümeli `[一作]` (Technical University of Munich), Benjamin Busam `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Pose Estimation` `Transformer` `Image` `Point Cloud` `Mesh`

设计了一种单图像快速获取CAD模型及房间结构的端到端推断框架。 通过共享场景几何特征实现CAD检索、对象姿态回归与房间平面预测的统一；使用CAD‑free与CAD‑conditioned双头并学习置信度选取多假设；无需推理或生成，极大提升速度。 采用feed‑forward 3D geometry transformer（MapAnything）、Transformer 头、点图、平面检测（DETR 类）、对象‑normalized pose 回归、CAD embedding 检索、置信度学习以及深度归一化空间等技术。 主要使用 ScanNet (SCANnotate)、ScanNet++、Pix3D S1、SCRREAM 及 SceneCAD 平面布局数据集进行训练与评估。 与 ROCA、SPARC、DiffCAD、SUFLECA 等单图CAD对齐基线对比；在 ScanNet 上对齐准确率从 29% 提升至 44.8%，检索感知准确率从 21% 提升至 35.4%；多假设模式提升至 46.8%/42.0%；房间平面 AP 从 42.5 提升至 69.6%；推理速度 86 ms/图（不含分割）。 依赖 CAD 资产库，无法对形状进行变形；单视角不确定性、分割误差会影响对齐；仅在场景特定 CAD pool 上评估，未显式约束对象与布局一致性。

---

## 920. What a Full Patch Can Tell Us About a Sparse Transcoder: Native readout responses from local slopes to donor replacement

**arXiv ID:** 2612.06206 | [PDF](https://arxiv.org/pdf/2612.06206v1)

**作者:** Rafał Wrona `[一作]` `[通讯]` (Independent researcher), Rafał Wrona (Independent researcher)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

研究了稀疏转码器（transcoder）在Gemma、Llama、Qwen等大型语言模型中对单层MLP分支进行插值编辑的预测性能，并与本地Taylor展开、IG4路径积分、岭回归以及匹配激活数的原生神经元做对比。 创新点在于构建公共稀疏转码器字典，并系统评估其在不同编辑幅度、任务和模型层级下的准确性；同时引入多尺度比较（全点、局部导数、路径积分）以及对比原生神经元的稀疏性与中心化处理。 使用的技术包括稀疏转码器、第一阶Taylor展开、IG4路径积分、岭回归、基于激活数的原生神经元抽样、局部导数测量、正则化拟合，以及不同中心化策略。 使用的数据集为多种语言任务的句子对（代词、首都、一致性、间接宾语等），来自FIT/TEST拆分的词汇记录；实验覆盖29个符合条件的模型-层-读取单元。 比较方法：对每个单元在不同剂量（0.05、0.1、0.25、0.5、1、2）下计算读出误差，采用对数误差、RMS误差等指标；结果显示在大剂量下稀疏转码器优于本地Taylor展开，IG4在所有测量单元中表现最佳；岭回归在部分单元超过转码器。 局限性包括：只评估单层MLP分支且仅针对最终token的两-token读出；使用的任务和句子有限；对转码器的稀疏字典和激活数选择对结果影响较大；不涉及实际图结构的可解释性；BF16精度下的比较不足。

---

## 921. Class-Conditional Coverage from Label Proportions: PAC Calibration without Instance Labels

**arXiv ID:** 2612.06183 | [PDF](https://arxiv.org/pdf/2612.06183v1)

**作者:** Dario Augusto Borges Oliveira `[一作]` (Getulio Vargas Foundation), Yuri F. Saporito `[通讯]` (Getulio Vargas Foundation)

**关键词:** `Machine Learning` `Classification` `Image`

提出一种在仅有标签比例可用的情况下，对分类器预测集进行校准的CP-LLP方法，使得每个类别的预测集满足预定的类条件覆盖率； 通过在校准包中利用标签比例差异进行回归估计覆盖率，并给出PAC保证、有效样本量公式与最优收敛率，实现在无实例标签的条件下获得类条件置信集； 采用生态回归/Goodman推断、加权最小二乘回归、Hoeffding/Bernstein界、PAC分析与有效样本量计算，以及对区域异质性的检测； 在Fashion‑MNIST、CIFAR‑10、SVHN和EuroSAT这四个十类图像数据集上进行实验； 与伪标签校准、适配分布校准、标注PAC校准和分层 conformal 进行对比；CP‑LLP在所有实验中几乎无覆盖率违规，且在有效样本≥800时集大小仅比标注PAC小约10%，伪标签方法往往出现低覆盖且集大； 需要满足同一类在所有包中的分布相同（constancy）和独立性；对区域异质性需分组校准；在标签比例高维或极端不均衡时有效样本量大；对实际统计比例误差敏感；在新位置或分布下的泛化仍有限。

---

## 922. Toccata: Scaling Dexterous Hand-Object Tracking with Physics Simulation Gradients

**arXiv ID:** 2612.06199 | [PDF](https://arxiv.org/pdf/2612.06199v1)

**作者:** Tianhao Zang `[一作]` (University of Maryland), Wei Zhang `[通讯]` (Eastern Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `World Model` `Reinforcement Learning` `Video` `Sequential`

提出一种通过学习世界模型梯度来训练抓取与物体交互的机器人手指跟踪策略Toccata，解决在接触阶段梯度消失或爆炸的问题； 创新点在于引入面向物体的接触力矩世界模型和预接触距离引导，使物理仿真梯度在接触过程中保持有效，并通过梯度直接训练策略； 利用可微分的接触力矩世界模型、签名距离函数、Newton–Euler 动力学、梯度下降的策略优化、以及经验分布采样与失效率自适应启动； 使用从人类手部-物体交互数据集（OakInk‑V2、HOT3D）提取的1944条轨迹，包含107个刚体物体； 与PPO、SuperMimic、DexMimic等基线对比，Toccata在Hard‑50任务上成功率52.1%高于PPO 46.4%，且计算量仅为其一半，达到PPO最终成功率仅需3.2 GPU‑小时；在零样本迁移上，Toccata零样本成功率随数据增大显著提升； 主要局限在仿真验证，物体获取仍易失败，且对真实机器人部署与来自野外视频的噪声重建的鲁棒性尚未验证；

---

## 923. Waiting for Gödel: Do Self-Improving Agents Improve at Improving?

**arXiv ID:** 2612.06167 | [PDF](https://arxiv.org/pdf/2612.06167v1)

**作者:** Anja Surina `[一作]` (Inherent Laboratories), Edward Hughes `[通讯]` (Inherent Laboratories)

**关键词:** `Artificial Intelligence` `Meta Learning` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文提出一种通过比较编辑器在相同目标上的改写效果来衡量递归自我改进(RSI)的方法，并在五种语言模型上通过修改“harness”实现自我改写，评估其对任务性能与编辑能力的影响。 创新点在于：①区分编辑器和被编辑目标的贡献，避免在传统加速指标中出现误判；②引入编辑器优势( editor advantage )度量，直接捕捉系统成为更好改写者的能力；③采用多目标编辑器交换(multi‑target editor swap)作为最终评估，控制机会差异；④将自我改写聚焦在 harness，而非权重，探索更细粒度的递归改进。 使用的技术包括：基于大型语言模型的 meta‑agent 与 task‑agent；harness‑level 自我改写（代码、提示、工具、控制流）；编辑器优势度量（e(B;A,C)=r(AB)-r(CB)）；生成过程中的父体选择、子体自改写与优势评估；以及多目标编辑器交换评估。 数据集：Polyglot、Terminal‑Bench 2.0 与 ARC‑AGI‑3（含 ARC‑Interactive 社区语料），均分为训练集与验证集，编辑器在训练集上获取完整轨迹，验证集仅提供平均奖励。 方法比较：对每个模型，选取性能最高的子体作为“演化编辑器”，与初始编辑器在同一组目标上分别进行三次改写，计算平均优势 e̅。实验结果显示：所有模型在任务性能上均有所提升，强模型往往获得更高分数；但演化编辑器在提升编辑质量方面的优势有限（多为零或仅略大于零），而演化编辑器在每次改写所产生的 token 数量显著减少。 局限性：①自我改写仅限于 harness，权重与硬件保持不变，可能低估了更广泛递归改进的潜力；②评估环境固定，未考虑更开放的自我改写权限；③编辑器优势受起始 harness 的影响较大（如 Hyperagents 实验中提示差异导致差距显著改变）；④实验中未验证优势是否能在多代中持续积累，无法得出 RSI 是否能持续的结论。

---

## 924. Numerical Replay and Majority Voting in Language-Model Review of Structural Calculation Reports

**arXiv ID:** 2612.06170 | [PDF](https://arxiv.org/pdf/2612.06170v1)

**作者:** Shaoliang Yang `[一作]` (Santa Clara University), Jun Wang `[通讯]` (Santa Clara University)

**关键词:** `Computational Engineering, Finance, and Science` `Anomaly Detection` `Transformer` `Large Language Model` `Text` `Tabular` `Physics Related`

本文在常规检查通过后，研究了对结构计算报告使用多模型投票或重放（重新计算）检查的效果，实验基于合成的线性弹性门户框架和连续梁报告。 创新点在于提出重放检验机制：用同一设计简报在求解器中重新计算特定应力/位移，并将结果与报告对比，作为可验证的数值证据；并系统比较单模型、三模型委员会与重放辅助模型的错误检测性能。 使用技术包括大型语言模型（gpt‑6.1‑sol、gpt‑6‑astra、gpt‑6.1‑terra）、OpenSeesPy 求解器、直接刚度参考计算、Bootstrap 配对统计以及基于规则的判定。 数据集为公开定义的合成门户框架与连续梁问题集合，包含24个标准层、96个硬层结构实例，每个实例产生1份干净报告和2份注入故障的报告，总计288份报告，故障主要为位移误差。 比较方法是对每份报告的最终放行/保持/弃权决策进行计数，统计正确捕获错误的次数，并用配对 Bootstrap 区间估计增益。结果显示重放辅助模型在服务位移错误上的捕获率比三模型委员会高约42.7%，其优势比未检查位移高约47.9个百分点，但总体捕获率相较委员会未出现显著增益。 局限性包括仅验证合成线性弹性小位移场景，未检验更复杂载荷、材料非线性或不同模型/求解器假设导致的误差逃逸；重放检验仅覆盖已检查的断言；未评估后续人类工程师工作量或真实错误频率。

---

## 925. ControlEarth: Controllable Ultra-High-Resolution Image Generation for Earth Observation

**arXiv ID:** 2612.06315 | [PDF](https://arxiv.org/pdf/2612.06315v1)

**作者:** Ziqi Ye `[一作]`, Junchi Yan `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Image`

提出了一种名为 ControlEarth 的框架，能够直接从语义布局控制生成 4096×4096 的遥感图像，并构建了大规模的 ControlEarth‑4K 数据集。 核心创新包括：
   • 记忆高效的区域混合注意力（MERHA），实现全局视觉交互与局部语义文本访问的分离与高效融合；
   • 结合区域语义绑定（RSB）与结构条件（SC）的双重控制机制，提升生成的布局一致性与细节保真度；
   • 采用小目标损失权重，强化对车辆、飞机、船舶等稀疏目标的生成质量。 技术手段包括：
   • 预训练的 FLUX.2 Transformer 通过 LoRA 进行细粒度调优；
   • 记忆高效区域混合注意力（MERHA）与在线 log‑sum‑exp 计算；
   • 通过区域文本绑定、结构条件编码与条件 token 选择实现语义与结构双重引导；
   • 条件流匹配（flow matching）作为训练目标。 使用的数据集：
   • ControlEarth‑4K：161,012 张 4096×4096 的航空/卫星图像及其对应的像素级语义图；
   • 训练、验证、测试分别来自 AIRS、HRSCD、Inria Aerial Image Labeling、iSAID、LandCoverAI、Potsdam、SpaceNet_1、SpaceNet_2、WHU‑Building 等公开 EO 数据集。 方法对比：在 26 种基线（含 13 家闭源 API、7 家公开预训练模型、6 家在 ControlEarth‑4K 上微调的模型）上评估 12 个生成质量与布局一致性指标。ControlEarth 在 10/12 指标上获得最佳表现（FID 20.85，mIoU 43.36，SO‑mIoU 35.77）。
   进一步的下游实验表明，在保持真实训练集不变的前提下，添加 4 倍合成图像可在 6 个遥感任务（语义分割、目标检测、场景分类、建筑提取、道路提取、洪涝检测）中持续提升性能，并在 4 条跨域迁移场景中同样带来显著增益。 局限性：
   • 仍需要大规模 GPU（如 H200）进行 4K 级训练与推理，显存与计算成本较高；
   • 生成控制仅限于语义布局与结构边界，对多模态（如光谱、雷达）支持有限；
   • 对极小物体的细节捕捉仍受限，需进一步提升小目标损失或多尺度建模；
   • 数据集虽大但仍局限于陆地和光学遥感，缺少海洋、极地或多光谱场景。

---

## 926. DexNDF: Object-Aware Geometric Dexterous Hand Priors

**arXiv ID:** 2612.06306 | [PDF](https://arxiv.org/pdf/2612.06306v1)

**作者:** Zuhao Liu `[一作]` (Imperial College London), Tolga Birdal `[通讯]` (Imperial College London)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Reinforcement Learning` `Point Cloud`

本文提出DexNDF，一种跨物体、跨手型的几何神经距离场，用于学习可行的机器人手姿态； 创新点包括：在旋转群上的tori参数化、能量模型的距离场、方向匹配损失、适应性温度地理投影以及轻量化适配器实现零样本迁移； 采用了条件MLP、能量模型、Riemannian梯度投影、负采样和对象几何聚类等技术； 训练使用了DexManipNet、SPIDER、CMapDataset、HRDexDB、DexYCB、HOT3D、HOI4D等多种机器人抓取与演示数据集； 与NRDF、HaNDF、HMP等基线对比，在手姿态去噪、生成、强化学习、MPC与抓取任务上均实现了更低误差、更高成功率和更好的零样本迁移效果； 局限在于仍需在真实机器人上进一步验证，且对极端关节限制和多模态抓取的鲁棒性研究不足。

---

## 927. FireAnt: Efficient on-device agentic phone control

**arXiv ID:** 2612.06285 | [PDF](https://arxiv.org/pdf/2612.06285v1)

**作者:** Amir Jalalirad `[一作]`, Bence Major `[通讯]`

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Agentic AI` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Sequential` `Benchmark`

本研究提出了基于 API 的移动设备控制框架 FireAnt，实现了从任务生成到模型训练、部署的完整闭环； 创新点在于将手机应用抽象为可 Mock 的 FastAPI 服务器，利用结构化 API 而非 GUI 图像来生成大规模可控任务，配合工具发现与动态动作空间，显著提升了效率与成功率； 核心技术包括：① 端到端的数据生成管线（任务、环境状态、专家轨迹）；② 结构化工具调用与工具发现机制；③ 监督微调（SFT）与基于教师的 on‑policy distillation（OPD）两种训练策略；④ 上下文压缩（剪枝/摘要）与混合云/本地执行；⑤ 8‑bit 量化 + NPU 导出实现手机端部署； 使用了公开的 MobileWorld、MobileGym、MobileGym++ 三大基准以及自定义的 AppVerse 数据集（涵盖 Contacts、Calendar、Gmail、YouTube、Maps、Notes、Settings 等 7 个应用，共 455 条测试任务）； 在所有基准上，API 接口的 FireAnt 在成功率和生成 token/交互轮数上均优于传统 GUI 代理；例如 4B FireAnt 在 MobileWorld 上成功率 47.5%/token 1.6k，优于 GUI 代理 OpenMobile2-27B 的 42.1%/token 2.2k；同样在 MobileGym 上，4B FireAnt 43.0%/1.6k 对比 51.0%/2.2k；在 AppVerse 上，OPD 训练的 4B FireAnt 在 8k 上实现 80.2% 成功率，成功率高于 73.8% SFT，并通过 schema 内化将上下文长度减半； 局限性包括：① 仅支持一次性指令完成任务，缺乏多轮交互与澄清；② 仅支持结构化 API 调用，无法读取屏幕未暴露的信息；③ 对最复杂的多应用串联任务仍存在性能瓶颈；④ 量化后模型在极低算力设备上的实际推理速度与能耗未完全评估。

---

## 928. Deterministic Combinatorial $k$-Dyck Edit Distance in $O(n)+\widetilde{O}(k^3)$ Time

**arXiv ID:** 2612.06163 | [PDF](https://arxiv.org/pdf/2612.06163v1)

**作者:** Filippo di Gravina `[一作]` `[通讯]` (Università degli Studi di Bari Aldo Moro), Filippo di Gravina (Università degli Studi di Bari Aldo Moro)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Text`

提出了一种确定性组合算法，用于在时间 $O(n)+O(k^3)$ 和空间 $O(n)+O(k^3)$ 内计算字符串的 $k$-Dyck 编辑距离；若距离超过 $k$，则返回 $k+1$。 创新点包括：① 将先前的参数指数从 $4.5$ 降至 $3$；② 将组合算法的指数从 $5$ 降至 $3$；③ 采用高度归一化轮廓与可重构阈值前沿，配合高度受限搜索和动态加权区间最小值，避免了稠密的簇动态规划；④ 在组合算法模型下证明了参数指数 3 的条件最优性。 核心技术包括：cluster–trapezoid 分解、基于高度的桶划分、对称高度归一化的 $L$ 与 $R$ 轮廓、阈值前沿构造、动态加权区间最小值（interval stabbing）结构、块扫描与前沿二分搜索，以及对簇内部点集的可重构维护；所有操作均为组合比较、词级算术与标准搜索。 论文为理论算法研究，并未使用具体实验数据集；评估通过与之前的理论算法进行比较完成。 与 Backurs–Onak 的 $O(n+k^{16})$、Fried 等人的 $O(n+k^5)$ 组合算法以及基于矩阵乘法的 $O(n+k^{4.85})$ 等方法进行理论比较。结果显示：在组合算法框架下实现了最小的参数指数 3，并在理论上证明在组合模型下该指数是条件最优的；在时间复杂度上显著优于之前所有组合算法。 局限性包括：1) 当 $k$ 接近 $n$ 时，时间退化至 $O(n)+O(n^3)$，对大 $k$ 的实用性有限；2) 仍属于组合算法范畴，无法利用随机化或矩阵乘法带来的更低指数；3) 对权重变体的处理仅在有限的假设下给出，未提供完整的通用解决方案；4) 代码实现需维护复杂的区间结构和前沿，实际工程实现难度较高。

---

## 929. Automatic Data Parallel Rendering using ANARI Auto-Splitting

**arXiv ID:** 2612.06267 | [PDF](https://arxiv.org/pdf/2612.06267v1)

**作者:** Stefan Zellmann `[一作]` (University of Cologne), Ingo Wald `[通讯]` (NVIDIA)

**关键词:** `Graphics` `Mesh` `Graph` `Point Cloud`

本文提出一种基于ANARI的自动透明多GPU渲染框架，允许应用在多GPU节点上进行高质量路径追踪渲染，而无需手动进行数据分区和MPI并行编程。 创新点在于利用ANARI后端的Tally Render Graph和Barney的ray queue cycling，实现全局光照的自动多GPU并行，同时隐藏了所有分区与同步细节，让应用像单GPU一样使用。 技术实现包括ANARI规范、Helium API、Barney多GPU后端、NVIDIA OptiX、GPU bin-packing、split-middle/equal-size预分割、GPU tethering以及ray queue cycling。 实验使用的数据集包括Drosophila全脑连通组、NASA Mars Lander CFD、Gas Particle Cosmology、Disney Moana Island、Da Vinci Workshop USD以及ParaView的结构化体积+等值面。 通过与DP-ANARI、单GPU方案以及不同分割启发式的对比实验，结果显示自动分区在帧率、GPU内存占用和整体性能上与手工MPI方案相当或更优，并且对分割策略具有鲁棒性。 限制在于主要针对静态或简化的渲染图，实例化和动画处理相对有限，且仍需保证所有数据能整体装入GPU内存；在极大分割场景下的内存管理和分区策略可能需要进一步优化。

---

## 930. Training Expressive Video Diffusion World Models from Scratch in Under 50 GPU Hours

**arXiv ID:** 2612.06312 | [PDF](https://arxiv.org/pdf/2612.06312v1)

**作者:** Jerry Xiong `[一作]` (University of Illinois Urbana Champaign), Ismini Lourentzou `[通讯]` (University of Illinois Urbana Champaign)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Video` `Transformer` `Diffusion model` `Flow-based Model` `Auto Encoder` `World Model` `Sequential`

本工作提出了一种名为WDDQ的Minecraft世界模型，利用高度压缩的时空潜在空间、像素级扩散解码器以及分离的动作条件预测器与扩散器，在不到50 GPU小时的训练成本下实现了高质量的视频生成。 创新点包括：① 将时间压缩4×、空间压缩32×的潜在空间与高保真像素扩散解码器相结合；② 采用可分离的世界模型架构，将动作条件的下一潜在预测与基于预测的扩散解码分离；③ 引入VideoMAE式tube masking来显著降低预测器训练的计算量；④ 全部从零训练，未使用预训练视觉编码器或场景专属信息，避免了过拟合。 技术细节涵盖：生成式自动编码器（Temporal 4×、Spatial 32×压缩）+像素扩散解码器；分离式世界模型（Masked Transformer预测器 + 空间扩散器）；Rectified Flow扩散；AdaRMSNorm、GDN、GGRoPE、2D depthwise卷积等模块；LPIPS、rFID、rKDD等分布匹配指标。 数据集：OpenAI VPT Minecraft数据集（20 FPS，640×360分辨率，约500小时高质量游戏记录）。 评估方法：对比Open Oasis、MineWorld等开源模型，采用FVD、FPS、动作可控性（宏观F1、鼠标L1误差）等指标。结果显示：WDDQ FVD为63.4，显著优于MineWorld（104.9）和Oasis（365.1）；FPS为8.81，接近Oasis（9.60），远高于MineWorld（3.59）；动作可控性F1最高，鼠标L1误差下降51%；Temporal consistency LPIPS为0.4619，优于两者。 局限性：生成仍存在不完整或细节缺失，长期时间一致性尚未完全解决；低维潜在导致部分视觉细节下降；实验规模受限于约40 GPU小时，尚未验证更大模型的可行性；对更复杂、多样化场景的泛化能力仍需进一步提升。

---

## 931. ScaleTok: How Should Latent Token Budgets Scale for Diffusion Transformers?

**arXiv ID:** 2612.06314 | [PDF](https://arxiv.org/pdf/2612.06314v1)

**作者:** Yusuf Dalva `[一作]` (Google), Mauricio Delbracio `[通讯]` (Google)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Auto Encoder` `Image`

设计了一种能够在不同分辨率和长宽比下统一处理视觉图像的连续视觉分词器，采用了连续的aspect-aware位置编码（CAPE）以及可调节的token分配规则； 提出了通过子线性（sqrt）token分配实现与线性分配相近的重建质量，同时显著降低视觉token数量和下游扩散模型的计算开销；并证明了额外的填充文本token可以在视觉预算受限时充当寄存器，提升重建效果； 使用的主要技术包括ViT-B/16（或Micro）编码器/解码器、CAPE位置编码、连续token分配策略（fixed、sqrt、linear）、多分辨率自编码器训练、下游Diffusion Transformer（DiT-XL）生成、以及对抗/感知损失； 在ImageNet‑1K数据集上，对256×256、256×512、512×256和512×512四种几何形状进行训练与评估； 与现有Tokenizers（TiTok、SDVAE、TexTok）相比，sqrt分配在512×512下仅使用一半视觉token即可获得与线性分配相近的重建FID和生成gFID，并且DiT-XL的每步FLOPs下降约50%；fixed分配虽重建差但生成gFID更好； 局限性包括：实验仅覆盖训练时使用的ImageNet几何形状，未验证在未见几何或跨域图像上的泛化；token分配效果依赖于backbone宽度和文本token容量，极高分辨率或极大视觉预算下的表现仍需进一步探索。

---

## 932. Introspective Features for Failure Prediction in Vision-Language-Action Models

**arXiv ID:** 2612.06308 | [PDF](https://arxiv.org/pdf/2612.06308v1)

**作者:** Ziyao Shangguan `[一作]` (Yale University), Tesca Fitzgerald `[通讯]` (Yale University)

**关键词:** `Robotics` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Vision-Language-Action Model` `Multimodality` `Time Series`

提出了一套基于内部信号关系的“自省特征”用于VLA执行过程中的失败预测，并通过GRU学习其时间模式； 创新点在于从注意力权重、价值向量、隐藏状态以及梯度归因等内部信号构造四类关系特征（世界敏感性、注意力-归因一致性、内部协调与时间一致性），显著提升对失败的早期预测能力； 使用Transformer内部信号提取、梯度归因、关系特征构造，随后采用单层GRU进行时序预测，并在多种任务上进行阈值校准； 使用LIBERO基准任务设置下的三种VLA策略（π_0.5、π_0-FAST、OpenVLA-OFT）产生的回放数据，覆盖已知与未知任务； 与FAIL‑Detect、FIPER、INSIGHT、SAFE等基线在每步AUROC、准确率、F1、平衡准确率等指标对比，结果显示本文方法在已知与未知任务上均实现了更早、更准确的失败检测，特别是在任务分离（task‑disjoint）评估中保持了显著优势； 局限性包括：需要访问VLA内部信号（对黑盒模型不可用）；对不同VLA体系结构的泛化需要额外实验；特征构造与GRU训练的计算成本相对较高；以及实验范围仅限于LIBERO任务和所用的三种策略。

---

## 933. Linear? Representation? Hypothesis?

**arXiv ID:** 2612.06321 | [PDF](https://arxiv.org/pdf/2612.06321v1)

**作者:** Benjamin Heinzerling `[一作]` (RIKEN), Kentaro Inui `[通讯]` (MBZUAI)

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文提出了线性表示假设（LRH）的七类实验性声明，并为每类定义评估标准，随后通过对大型语言模型在数值任务中的实验验证这些标准，展示了解码性普遍成立但几何、转移和行为控制表现不一致。 创新点在于将LRH拆解为七种可独立检验的声明，形成系统化的评价框架，并通过统一的数值实验揭示不同声明之间的相互关系与差异。 采用线性探针（Ridge、PLS、圆形回归）、子空间删除、激活编辑、方向对齐、余弦相似度等技术，对模型激活进行解码、效率评估、鲁棒性检验、转移性和结构对应性分析。 使用的大数据集主要为公开大型语言模型的内部激活（Llama‑3.1‑8B、Qwen3.6‑27B），并在自定义的数值提示集合（加、减、复制、列举）上进行实验，测试模型对整数大小、奇偶性、数字位数等属性的表示。 方法比较通过 R²、MAE、cosine 相似度、任务准确率等指标评估解码性能与子空间一致性；结果显示解码 R²>0.99，MAE 1–2，转移误差高达4倍，且激活编辑虽能成功操纵奇偶标记，但对算术求和的控制效果差。 局限性包括框架可能不完整（未涵盖非线性交互与组合），实验仅聚焦数值属性，结果可能不具普适性；评估依赖于特定激活位置、提示设计和子空间选择，难以直接跨模型/任务对比。

---

## 934. RoboLINE: Learning Interaction-Aware Navigation from Egocentric Human Videos

**arXiv ID:** 2612.06297 | [PDF](https://arxiv.org/pdf/2612.06297v1)

**作者:** Mingfei Chen `[一作]` (University of Washington), Koki Nagano `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Vision-Language-Action Model` `Video` `Audio` `Multimodality`

提出RoboLINE框架，实现机器人在多人的动态环境中同时完成目标导航与实时面向说话者的头部对齐。 创新点在于将时序Look控制与交互预测相结合，使用实体感知与空间音频实现定时头部定位，并通过多阶段训练与保守Fallback提升安全性。 采用实体感知分词器、空间音频绑定、对话驱动交互模块、条件流匹配动作生成、意图重定向与真实到仿真强化学习等技术。 训练使用Nymeria-Plus、RL-R CHAT以及Social-MP3D Zero-shot等人类第一人称视频与语音数据集。 与A*、FMM、SocialNav-Map、ORCA、Falcon等基线对比，RoboLINE在成功率、路径效率和说话者对齐上均优于所有基线，尤其在含Look控制时表现最为突出。 局限在于缺乏统一移动交互数据、仿真视觉与音频与真实世界差距、以及对具旋转头部的机器人扩展不足。

---

## 935. Clay4D: A Video Dataset of Whole-Body and Hand Interactions with Deforming Clay

**arXiv ID:** 2612.06274 | [PDF](https://arxiv.org/pdf/2612.06274v1)

**作者:** Zhewen Zheng `[一作]`, Kris Kitani `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Segmentation` `Video` `Point Cloud` `Mesh` `Benchmark` `Data Synthesis`

本文提出了一套多视角ego–exo数据集，记录陶艺家在轮胎上完成完整陶器制作过程，联合标注全身、双手与不断变形粘土的4D几何，并给出无标记注释管线； ①首创同时提供人体、双手与软体粘土时间变化的完整数据；②无标记管线通过重建手部引导粘土体素融合，并利用旋转对称性拟合时间连续曲面；③对现有单视角手、物体与手物交互方法进行基准评估，揭示其在严重遮挡和连续形变下的局限； SMPL-X全身与双手拟合、手关键点三角化、手体素剔除、体素融合、双向时间投票、旋转对称空间时间曲面拟合、深度估计与分割、几何优化等； 新建的多视角ego–exo轮胎陶艺数据集（34个完整序列，约529,379帧，外观摄像机+Aria头戴相机），以及用于验证的ARCTIC标注； 在该数据集上评测了WiLoR、HaPTIC、HaMeR、Hamba等手部方法，Lift4D、SAM 3D Objects、ForeHOI、HORT等物体/手物方法；结果显示现有方法在手部精度（MPJPE ~9–30 mm）和粘土重建（CD-L1 2.5–4.8 mm、F@5 84–95%）上仍有较大误差，单帧与视频方法差异不大，多视角重建可显著降低手部误差； 仅假设粘土近似旋转对称，无法捕捉指痕等细节；缺乏独立地面真值，评估主要通过消融实验；数据集仅覆盖轮胎陶艺，其他材料和工艺需进一步扩展。

---

## 936. IPE: Inverse Physics Engine for Video

**arXiv ID:** 2612.06280 | [PDF](https://arxiv.org/pdf/2612.06280v1)

**作者:** Nuo Chen `[一作]` (Texas A&M University), Zhiwen Fan `[通讯]` (Texas A&M University)

**关键词:** `Computer Vision and Pattern Recognition` `Physics Related` `Auto Encoder` `Video`

提出了 IPE（Inverse Physics Engine），一种一次性前向网络，通过把外观先验和运动似然在共享 VAE 潜在空间中相乘，来生成像素级的物理属性密集图。 创新点包括：① 将外观先验与运动似然以贝叶斯方式融合；② 通过“counterfactual mid‑training”让运动似然只从运动中学习属性；③ 在单帧与多帧之间实现密集属性预测，并公开了超过 20K 条反事实模拟视频与 364 条真实测量视频。 核心技术有：冻结 VAE 编码/解码器；Qwen3‑VL + SAM 2.1 生成外观先验；Wan 2.1 生成运动似然；高斯乘积构建后验；异方差负对数似然与 β‑NLL 训练；以及稀疏/密集提示融合。 使用的数据集包括：IPE‑Sim（20k 反事实模拟组）、IPE‑Static（DL3DV、DMS、Open Images 的材质标签图）、IPE‑Real（364 真实视频带物理测量值）、以及公共基准 Physics 101、IDPP、DAVIS。 与多种基线（如 Qwen3‑VL、GPT‑6 Astra、NeRF2Physics、PhysGS）比较，IPE 在模拟与真实视频上均取得更高的 Pearson 相关系数、对数误差及成对准确率；例如在 Physics 101 上 r=0.808 对比 0.526，在 IPE‑Real 物密度和摩擦度上分别达 0.72/0.69，均优于基线。 局限性：① 仅在存在物体交互时才能显著利用运动信息，静止视频仍依赖外观先验；② 运动似然仅在模拟速度范围内训练，过快运动时估计可能下降；③ 需要大量带有物理标注的真实视频来进一步提升跨域性能。

---

## 937. Generalized Sorting within an $O(\log\log n)$ Factor of Optimal

**arXiv ID:** 2612.06291 | [PDF](https://arxiv.org/pdf/2612.06291v1)

**作者:** Majid Daliri `[一作]` (New York University), Lester Mackey `[通讯]` (Microsoft Research)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

提出一种新的随机化预测算法，在泛化排序问题中用 O(n log n log log n) 期望比较次数恢复隐藏的全序。 创新点在于：① 将错误边集中识别并仅在小子集上重新预测；② 通过多轮“权重折半”搜索高误差区域，保证每轮只消除常数比例的错误；③ 证明该方法在所有图与全序上均可达到 O(n log n) 误差上界。 核心技术包括：随机采样与估计误差概率、基于划分与重采样的搜索算法、权重折半与信息熵分析、以及修复阶段的多层次排序恢复。 论文为理论分析，未使用具体实验数据集，主要关注算法复杂度与概率保证。 与先前最优的 O(n log^4 n) 期望比较算法相比，本工作将比较次数降低到 O(n log n log log n)，误差上界从 O(n log^4 n) 降至 O(n log n)，在所有图上实现了接近下界的性能。 局限性：仍存在 O(log log n) 的上界与下界差距；算法依赖随机化；在特殊图结构下可能无法进一步优化到纯粹的 O(n log n) 期望比较。

---

## 938. Language to Co-Design (L2D): Towards Self Evolving Robots

**arXiv ID:** 2612.06259 | [PDF](https://arxiv.org/pdf/2612.06259v1)

**作者:** Kehlani Fay `[一作]` (University of California, San Diego), Xiaolong Wang `[通讯]` (University of California, San Diego)

**关键词:** `Robotics` `Robotic Intelligence` `Large Language Model` `Prompt Engineering` `Text`

提出一种名为L2D的无训练共设计框架，利用语言模型和物理管线在给定提示、起始机器人和任务场景的条件下，自动生成改进的机器人结构、控制策略和可打印部件； 核心创新在于将语言模型与测量物理的反馈相结合，语言模型提出改动建议，物理管线根据梯度精准决定改动量；同时构建通用的连续设计空间和基于物理量的设计模型； 使用大语言模型（Claude Opus）进行提示解析、奖励写作和反思；MuJoCo仿真进行物理计算；基于有限差分的雅可比矩阵实现无梯度物理导向的编辑；MPC（DIAL-MPC）进行无训练的控制规划；拓扑优化与3D打印实现可制造部件； 实验涉及15项任务、12台机器人（包含四足、臂、抓手、手和类人机器人），使用MuJoCo 3.11仿真环境； 与同语言预算的其他语言驱动共设计方法以及无语言的黑盒优化（随机、贝叶斯优化、CMA-ES）对比，L2D在15项任务中均优于原始机器人，且在四项任务中找到最佳机器人，平均增益显著高于基线；在硬件上两台加打印部件的机器人实现零shot部署，表现优于原始机器人； 局限包括仅适用于刚体、无法处理软体或连续体；对控制搜索过度依赖、设计空间编辑受限、对硬件极限验证不足、缺乏对多样化评判的鲁棒性、需要明确分级信号、以及对硬件测试样本和成本的限制。

---

## 939. Learning to Learn Experiential Knowledge

**arXiv ID:** 2612.06319 | [PDF](https://arxiv.org/pdf/2612.06319v1)

**作者:** Tong Chen `[一作]`, Luke Zettlemoyer `[通讯]`

**关键词:** `Computation and Language` `Meta Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential`

训练一个记笔记（notebook）模型，使其在任务流中将每个任务的轨迹转换为可重用的文本知识，从而提升后续任务的成功率。 通过教师监督（SFT）初始化并结合短任务流强化学习（RL）使用因果累计奖励来学习记笔记的更新策略，摆脱了手工设计的记忆增持规则，并在小规模模型上实现与大模型相近的经验累积效果。 SFT + RL（类似PPO的剪辑目标），因果累计奖励（position‑matched leave‑one‑out residuals），对记笔记文本的增删、压缩约束，Qwen3.5-4B/9B 作为任务/记笔记模型，Kimi‑K2.6 作为教师，最小化记忆 harness（仅包含读写提示），以及在短8步任务段上训练的 RL。 AppWorld、ALFWorld 和 MiniGrid 三大基准，每个基准使用 40 任务的任务流进行训练与测试，涵盖工具使用、居家指令执行和网格世界导航等场景。 与多种记忆 harness（Agent Working Memory、ReasoningBank、Agentic Context Engineering、Minimal）以及 GPT‑5.6‑Sol、Fable‑5.1 等先进模型对比；在 9B 任务模型上，训练后的 Notebook 模型将平均成功率从 33.6% 提升至 53.8%，在 AppWorld Test‑Normal/Challenge 分别达到 34.0% / 25.8%，接近甚至超过 Fable‑5.1，并在不同模型尺寸下均表现优于手工设计的 harness，说明学习更新策略的有效性。 仍需依赖固定的任务模型，记笔记模型在超长任务流（>40 步）或跨域任务时的泛化仍有限；RL 训练需要大量样本且仅学习更新策略，未与任务求解器联合训练；在知识抽象与记忆压缩方面的设计仍有改进空间。

---

## 940. Agentic Geometric Perception

**arXiv ID:** 2612.06322 | [PDF](https://arxiv.org/pdf/2612.06322v1)

**作者:** Seokju Cho `[一作]` (NVIDIA), Min-Hung Chen `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Object Detection` `Object Tracking` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Image` `Video` `Point Cloud`

在几何感知任务中提出了Agentic Geometric Perception，利用测试时计算搜索推理程序，而非预设的固定推理流程，基于现有的前馈与优化工具让代理自主构建并执行适合每个输入的程序 创新点在于把推理流程本身视为可搜索的程序空间，让代理在每个样本上动态决定使用哪些工具、如何组合、如何验证结果，突破了传统固定推理或单一优化的局限 使用开源编码代理（如Codex、Claude Code、Gemini、Kimi）作为策略，暴露一组现成的几何感知模型与工具，编写程序并在容器中执行，配合工具调用、渲染、几何验证等技术 在12个任务、13个基准上评估，包括相机几何（相对姿态、内参、视觉里程计）、点跟踪、对象与人体姿态、稠密预测、视角合成等，数据集包括MegaUnScene、InFlux、Princeton365、TAPVid-3D、EgoPoints、EgoXtreme、EMDB-2、HAMMER、DIODE、LayeredFlow、NVIDIA Dynamic Scenes、Mip-NeRF 360 等 与所有公开基线方法及每样本最佳方法的oracle对比，Agentic模型在15/16设置中超过最强基线（最高提升5.8×），在绝大多数任务中超越基线并且在12/15设置中超过最优方法oracle，显示显著性能提升 主要局限是计算成本高（单样本耗时分钟至数小时），对单视图稠密预测的提升有限，且效果高度依赖语言模型的推理能力与验证信号的可靠性，部分失败样本表现不佳

---

## 941. Rethinking Text Simplification Evaluation as Preference Learning

**arXiv ID:** 2612.06254 | [PDF](https://arxiv.org/pdf/2612.06254v1)

**作者:** Michele Papucci `[一作]` (Istituto di Linguistica Computazionale Antonio Zampolli), Giulia Venturi `[通讯]` (Istituto di Linguistica Computazionale Antonio Zampolli)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text`

提出一种无参考、基于偏好学习的文本简化评估指标SIMPLE Score； 将简化评估视为偏好学习问题，联合学习质量分数及其不确定性，实现可解释、可校准的评分； 采用DeBERTa‑v3跨编码器，使用分布式偏好学习（Thurstone）与高斯回归校准，输出均值μ和不确定性σ； 利用Newsela、ASSET、OneStopEnglish、SimpEval PAST等四大简化数据集，构建偏好三元组和绝对评分样本，并人工合成对抗样本； 在SimpEval 2022、Simplicity‑DA、Structural Simplicity、Med‑EASi等基准上与BLEU、SARI、BERTScore、LENS、ΔSLE、LENS‑SALSA等对照实验，SIMPLE在对比准确率、Pearson/Spearman相关、复杂化/对抗击败率等指标上均位居首位，表现优于现有所有无参考和有参考指标； 局限包括仅训练于新闻与维基百科风格简化数据，可能对不同领域或用户偏好适应性不足；仅评估句级简化，未扩展至文档级；不确定性为模型置信度而非误差估计；实用性未通过用户实验验证。

---

## 942. LoopDrive: Compact End-to-End Autonomous Driving with Selectively Looped Transformers

**arXiv ID:** 2612.06316 | [PDF](https://arxiv.org/pdf/2612.06316v1)

**作者:** Haodi Weng `[一作]` (Hong Kong Polytechnic University), Hao Zhao `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Image` `Video` `Benchmark`

在端到端自动驾驶中，本文通过只对感知编码器和轨迹解码器使用循环Transformer块，减少模型深度；同时先将预训练的 DINOv2 ViT 通过知识蒸馏转化为可循环的编码器，再用 LoRA 适配驾驶任务；最后将整个规划器在多个基准上进行训练和测试。 创新点包括：① 引入“选择性循环”概念，证明仅对感知和轨迹生成模块循环可获得更优的模型尺寸–计算–性能权衡；② 设计两阶段训练策略：先蒸馏再 LoRA 适配，解决直接循环预训练模型性能下降的问题；③ 通过区间条件的循环实现可在推理时动态调节循环次数，进一步提升灵活性。 使用的技术主要有：循环 Transformer（共享参数、区间条件、可变步数）；知识蒸馏（将 DINOv2 ViT 蒸馏到循环编码器）；LoRA 低秩适配；自注意力与交叉注意力的预规范 Transformer 块；以及端到端的轨迹生成与评分框架。 采用的主要数据集为 NAVSIM‑v1、NAVSIM‑v2（含扩展 PDM 评分）以及 HUGSIM（真实感知渲染的闭环仿真）。此外还使用 ImageNet 进行蒸馏，ADE20k 用于视觉评估。 在三大基准上与 DrivoR、Drive‑JEPA、MeanFuser、LTF 等方法对比，LoopDrive 在参数量上减少 48%（21M vs 41M），GFLOPs 减少 16.5%（292 vs 350），同时在 NAVSIM‑v1 的 PDMS 上与 DrivoR 相当（93.8 vs 93.7），在 NAVSIM‑v2 的 EPDMS 上略有优势（54.0 vs 53.6），在 HUGSIM 上获得最高平均 RC 与 HD‑Score（51.3 与 37.3）。 主要局限：① 对评分模块循环未能提升性能，说明共享块不适合多种细粒度判别任务；② 在极端困难场景下的性能略逊于原始模型；③ 需要预训练 ViT 进行蒸馏，增加了训练复杂度；④ 对区间条件的依赖使模型在不同循环数下的表现仍需手动调节。

---

## 943. MINDI: The Missing Instance Dimension in Visual Foundation Models

**arXiv ID:** 2612.06304 | [PDF](https://arxiv.org/pdf/2612.06304v1)

**作者:** Florent Chiaroni `[一作]` (Thales), Ola Ahmad `[通讯]` (Thales)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Knowledge Distillation` `Transformer` `Contrastive Learning` `Image`

提出了 MINDI 框架，在视觉基础模型中将最终特征拆分为语义子空间和实例子空间，利用知识蒸馏保持语义能力的同时，通过监督对比学习让实例子空间直接实现实例分割，且不需要额外的解码器； 创新点在于在保持固定特征宽度的前提下显式划分坐标轴为语义与实例两块，并将知识蒸馏与实例对比联合训练，从而在冻结特征层面即可获得实例区分； 使用技术包括：语义知识蒸馏（MSE + 余弦对齐）、监督对比学习 (SupCon)、训练时的线性投影头、非参数聚类 (k‑means) 以及基于语义原型的分类器； 在 COCO（训练实例）上进行微调，然后在 COCO、Pascal VOC、Cityscapes、ADE20K、LVIS（novel）和 iSAID 六个基准上评估； 通过冻结特征的原型分类和聚类实验与原 DINOv3/2、TIPSv2、V-JEPA 等做对比；MINDI 在实例 ARI 上实现显著提升（如 COCO 38.5→87.2，LVIS novel 18.8→39.5），语义 mIoU 维持在 99% 以上，整体性能大幅优于基线； 局限性包括：语义保持对域迁移敏感，在跨域数据上语义 mIoU 有所下降；实例计数估计仍不够稳健，导致非参数聚类性能受限；

---

## 944. Not Every Token Deserves Softmax

**arXiv ID:** 2612.06276 | [PDF](https://arxiv.org/pdf/2612.06276v1)

**作者:** Aviv Bick `[一作]`, Albert Gu `[通讯]`

**关键词:** `Machine Learning` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

提出一种自适应记忆分配机制Attention Routing Kernels（ARK），在每个KV组、每层和每个token上动态选择使用softmax（KV缓存）或线性（递归状态）注意力核。 创新点是把传统的层级分配改为token级路由，并用学习到的路由器在训练时根据softmax注意力分布决定保留哪些token，显著减少KV缓存占用同时保持检索性能。 技术包括：基于softmax与线性核的混合注意力、门控MPL、QK LoRA低秩适配、RMSNorm分支归一化、指数衰减位置编码、采样查询监督、按序列压缩目标的预算损失、Triton实现的packed exponential和log‑space chunkwise linear计算。 在SlimPajama、RULER、BABILong、TriviaQA、DROP、Natural Questions、SWDE、FDA、SQuAD等多种语言模型和检索任务上进行训练和评估。 与传统Transformer、Gated Linear Attention（GLA）和Gated DeltaNet（GDN）混合模型相比，ARK在400M–2B规模下在零样本语言建模、检索、QA任务上保持相同或更好的准确率，仅使用10% KV缓存，Hybrid模型约存储25–53%更少。解码速度上，2B模型在64K上下文时比FlashAttention‑4快3.8×、比GLA hybrid快1.8×。 局限性：路由在写入时就确定，无法后续提升未检索到的token；KV缓存仍线性增长，未实现自适应预算；线性分支使用单标量衰减，缺乏更丰富的状态更新，限制了在多键检索等难题上的表现。

---

## 945. Gait Synthesis for Bioinspired Soft Slender Robotic Locomotion

**arXiv ID:** 2612.06272 | [PDF](https://arxiv.org/pdf/2612.06272v1)

**作者:** Vaughn Gzenda `[一作]` (Toronto Metropolitan University), Robin Chhabra `[通讯]` (Toronto Metropolitan University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Ordinary Differential Equation` `Time Series` `Physics Related`

提出了一种面向平面软细长机器人行走的刚柔耦合Lagrange–Poincaré–Cosserat（LPC）模型，并利用该模型设计周期性肌腱张力输入的开放式步态生成方法。 创新点在于将软体连续杆的内部变形与锁定刚体运动分离，并在SE(2)上构造“锁定质心”姿态作为系统级行走输出；同时引入持久可行记忆的交叉熵方法（FM‑CEM）显著提升长周期步态搜索的可行性和成本性能。 主要技术包括：几何力学中的Lagrange–Poincaré约简、Cosserat杆的连续形变参数化、刚柔耦合动力学的数值离散化、基于CEM的无梯度优化、以及正则化摩擦模型与Moreau时间步进仿真。 采用数值仿真数据：Kirchhoff杆模型（长度1.0 m，半径0.01 m，E=10⁵ Pa，ρ=1000 kg/m³）四节两条肌腱驱动，摩擦系数μ∥=0.0218，μ⊥=10μ∥；未使用公开数据集。 与传统CEM、先验可行性排名CEM以及CMA‑ES比较，FM‑CEM在相同评估预算下（320次评估）平均最佳可行目标值更低（0.6225 vs 0.6296/0.6331/0.6299），可行候选数显著增加（69 vs 41/24/9），表明搜索效率和步态质量均有所提升。 局限性包括：仅考虑弹性杆的弯曲主导行为；步态为开放式、周期性张力输入，缺乏鲁棒性和闭环控制；对摩擦参数高度敏感；实验验证尚未完成。

---

## 946. RulerEdit: Quantitative Image Editing via 3D Rulers

**arXiv ID:** 2612.06292 | [PDF](https://arxiv.org/pdf/2612.06292v1)

**作者:** Jinglin Chen `[一作]` (Tsinghua University), Yansong Tang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Depth Estimation` `Transformer` `Diffusion model` `Supervised Fine-Tuning` `Image` `Multimodality` `Benchmark`

提出一种基于3D尺规的可量化图像编辑框架 RulerEdit，能够在真实照片中实现沿指定方向的平移或尺寸扩展。 创新点在于：①将编辑请求先转换为3D尺规（measure‑then‑edit），②用深度感知的 Shifted Scene 与 Swept Surface 两种视觉提示引导生成模型，③构建 RulerBench 基准评测量化编辑误差。 技术包括：单目深度估计、尺规构造与三维重投影、深度感知视觉提示渲染、MM‑DiT 生成模型、LoRA 微调、Blender 程序合成数据、GPT‑6‑astra 代理构造尺规。 使用了 10,156 对 Blender 合成的编辑样本训练数据；评测集 RulerBench 包括模拟（1,305 对）和实景拍摄（105 对）两部分，并提供真实尺规标注。 与 Qwen‑Image‑Edit、GPT‑Image‑2、PhyEdit、RoPEMover、BoxCtrl 等多种方法对比，RulerEdit 在成功率、几何误差、MSE、SSIM 等指标均显著优于对手，尤其在捕获集上长度误差和端点误差最小。 局限性在于仅支持沿直线的平移或拉伸，无法处理旋转或非刚性变形；依赖单目深度的相对尺度，尺规构造仍需人工或代理协助。

---

## 947. Self-Reinforcing Creativity in Diffusion Generative Models

**arXiv ID:** 2612.06302 | [PDF](https://arxiv.org/pdf/2612.06302v1)

**作者:** Maya Vishnevsky `[一作]` (Tel Aviv University), Or Patashnik `[通讯]` (Tel Aviv University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Reinforcement Learning` `Image`

对预训练扩散模型进行后训练，最大化生成样本与原模型典型输出的感知距离（即新颖度），同时通过 KL 正则保持与原分布的相似度，从而直接生成创意图像。 创新点在于：① 仅利用预训练模型自身的分布与评分函数，构造无监督的创意奖励（IEM 距离）；② 通过 RL 兼容框架将此奖励与 KL 正则结合，形成可自我强化的后训练过程；③ 通过可调节的 LoRA 权重实现推理时创意强度的连续控制。 使用扩散模型（Stable Diffusion 3.5 及其指导蒸馏版本）、RL 训练框架（RAM、DiffusionNFT）、KL 正则化、IEM 作为感知距离、LoRA 适配器进行后训练。 实验数据集包括：MNIST（无条件生成）、二维两月球 toy 例子、以及大规模文本到图像（Stable Diffusion 3.5）在数十类物体（动物、果蔬、家具）上的提示集合。 与 ConceptLab、C3、VLM‑Guided 等基线方法比较，使用 KID、VQAScore、Vendi Score、用户对比实验评估。实验表明，本方法在保持图像质量与提示遵循的前提下，显著提升新颖度与多样性，并在用户研究中获得最高的创意与多样性胜率。 局限性包括：① 对感知距离函数的选择高度敏感，错误的距离可能导致噪声或失真输出；② 仍需要后训练步骤，增加训练成本；③ 在极端创意强度下，可能偏离提示或出现不可解释的结构；④ 目前的评价指标与人类主观感知仍存在差距，未来需进一步验证与改进。

---

## 948. Divide and Accelerate: Exploiting Source-Target Asymmetry for Efficient Video Editing

**arXiv ID:** 2612.06310 | [PDF](https://arxiv.org/pdf/2612.06310v1)

**作者:** Hao Phung `[一作]` (Cornell University), Hadar Averbuch-Elor `[通讯]` (Cornell University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Diffusion model` `Video`

设计并实现了训练无关、基于角色的加速框架（DnA），针对视频编辑中源视频与目标生成的 token 角色分别进行特征缓存与时间 token 压缩，以提升计算效率并保持编辑质量。 创新点在于发现源 token 与目标 token 在降噪步和相邻帧上的计算不对称，并提出按角色分离的缓存与 token 减法策略，同时通过预算感知策略搜索实现最优资源分配。 使用了训练无关的特征缓存技术（EasyCache、MagCache、DiCache 等）、时间 token 减法（类似 RLT 的方法）以及演化优化的预算感知策略搜索。 使用了 ReCo-Bench、OpenVE-Bench 等视频编辑基准数据集，测试 100 个随机视频，涵盖 Add、Remove、Replace、Style 四类编辑任务。 与传统统一角色缓存、HetCache、VidToMe 等基线进行对比；DnA 在 5×、10× FLOPs 加速下，VQA、DOVER、LPIPS 等指标均优于对照组，尤其在极端加速时保持最小质量损失。 局限性：需要一次性进行策略搜索，耗时较多；仅在特定编辑器和数据集上验证，未覆盖所有模型；在极低算力场景下仍可能出现性能瓶颈。

---

## 949. What Extra Euler Steps Reveal About Residual Networks: Feature Dynamics in Weight-Tied and Untied Stages

**arXiv ID:** 2612.06303 | [PDF](https://arxiv.org/pdf/2612.06303v1)

**作者:** Jaume Ivars Grimalt `[一作]` `[通讯]` (Mycrospace), Jaume Ivars Grimalt (Mycrospace)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Convolutional Neural Network` `Ordinary Differential Equation` `Image`

研究了训练好的残差网络在推理时通过细化每个残差块的欧拉步实现连续路径，检验其是否可视为 ODE 积分器。 发现训练好的残差阶段实际上是多段离散 ODE 的组合，而非单一深度平滑 ODE；并展示权重共享可将阶段转化为自主流，提升任意时刻可读性。 采用细化推理（Euler 重积分）、基于 Gram 矩阵的无基准传输统计、冻结解码器的早期退出评估等技术。 在 ImageNet‑1k 上使用 ConvNeXt、Swin 和 ResNet 进行实验。 通过与原始块、粗略 Euler、子序列等对比，发现细化精度几乎不损失 Top‑1，改动积分范围会导致 1% 以上准确率下降；权重共享在保持参数减少的同时导致 3–8 个 Top‑1 分点的损失。 仅在视觉任务、单一阶段和有限实验次数下验证；未测试 transformer、不同层或大规模模型；并且基于冻结解码器的评估可能低估早期特征信息。

---

## 950. DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator

**arXiv ID:** 2612.06298 | [PDF](https://arxiv.org/pdf/2612.06298v1)

**作者:** Jinbin Bai `[一作]` (National University of Singapore), Ming-Hsuan Yang `[通讯]` (University of California, Merced)

**关键词:** `Machine Learning` `Generation` `Knowledge Distillation` `Diffusion model` `Video`

提出了一种一阶离散视频扩散模型的蒸馏框架 DDMD-V，能够在单一次前向推理中生成完整的视频帧序列。 创新点在于：①将离散统一扩散教师的分布匹配迁移到单步生成器；②引入基于 FSQ 嵌入空间的时空对抗正则化，弥补单步模型在多帧结构一致性上的不足；③设计了基于学生自身中间状态的 on‑policy 分布匹配策略，并对严重噪声区的监督做了覆盖性调优。 技术包括：离散统一扩散（URSA）、分布匹配蒸馏（DMD）、辅助去噪器、可微的 FSQ 嵌入空间对抗判别器、token‑级 KL 匹配与多尺度时空判别。 使用 Koala‑36M 作为训练提示数据，URSA-1.7B 的生成视频作为教师示例；评估采用 VBench（16 维）和 VideoReward，并对比 50 步教师、4 步教师以及 1 步 DDMD-V。 与 50 步 URSA 教师比较，DDMD-V 在 VBench Total 上达 82.25，几乎与教师持平（教师 81.75），且 NFEs 由 100 降至 1，显著提升了速度（约 77.7× 的壁钟加速）。在人类与模型评估中，DDMD-V 在 8 步教师时更受偏好，随着教师步数增加差距逐渐缩小。 局限性包括：VBench 维度评价不完全反映时序一致性与动作逻辑；一阶蒸馏模型在运动稳定性和角色行为连贯性上仍落后于多步教师；离散扩散范式尚缺乏广泛采纳的视频基础模型。

---

## 951. Agentic Policies: A Tutorial

**arXiv ID:** 2612.06301 | [PDF](https://arxiv.org/pdf/2612.06301v1)

**作者:** Benjamin A. Christie `[一作]` (Virginia Tech), Dylan P. Losey `[通讯]` (Virginia Tech)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text`

本文通过定义“agentic policy”，提供完整的示例实现与交互式教程，阐述如何使用语言模型与工具构建闭环决策系统，并讨论设计决策与三大挑战（对齐、学习、安全） 创新点在于将离线预训练语言模型与机器人工具无缝结合，形成可在多任务、不同机器人和模型间迁移的通用框架，并系统化展示对齐、学习与安全的设计空间和权衡 使用技术包括大语言模型（LittleLamb-ToolCalling）、Prompt Engineering、工具调用（函数式接口）、Python 交互式代码、Gymnasium 推送任务、OpenAI Transformers API 以及自定义运行时循环 实验数据集主要来自自定义 Push‑T 仿真环境，使用 24 种随机初始种子（seed 0–23），每个种子生成一次任务轨迹，评估成功率与决策次数 比较方法通过更改工具结构、引入长期记忆与安全检查等实现，结果显示：基础策略 24/24 成功，平均决策13.3；单一结构化工具 23/24 成功，平均决策3.0；加入长期记忆 24/24 成功，平均决策8.4；改变工具实现导致 18/24 成功，平均决策18.5，说明工具设计对性能影响显著 局限性包括：模型权重固定，无法自我学习；对齐需要人工设计工具和提示，可能出现误差；安全防护需在代码层实现，模型无法保证完全安全；长期记忆与技能管理仍依赖手工维护，难以扩展到更复杂任务和多机器人环境

---

## 952. PLAIDEval: A Prompt-Level Axis-controlled Instruction Dataset for Instruction Following with Uniform Evaluation Verifiers

**arXiv ID:** 2612.06258 | [PDF](https://arxiv.org/pdf/2612.06258v1)

**作者:** Sara Rosenthal `[一作]` (IBM Research - AI), Danish Contractor `[通讯]` (IBM Research - AI)

**关键词:** `Computation and Language` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

对现有指令遵循（Instruction Following, IF）基准进行覆盖度分析，统一了 78 种验证器（verifier）并构建了 1,450 条指令的新基准 PLAIDEval，涵盖 Base、Reason、ICL、Agentic、Unsolvable 五个子集；通过合成生成管道自动生成指令与对应的验证器，并对验证器与原始基准 scorer 进行校准。 ① 将不同 IF 基准的评分标准统一到同一套 78 验证器；② 设计了可在无原始检查器的情况下生成验证器的管道；③ 通过稀缺属性（推理指令、仅在示例中体现的规则、不可解指令）构造新基准，并在多模型上验证其难度；④ 通过对比 12 个本地模型与 6 个前沿模型的表现，证明现有公开基准已趋近饱和，PLAIDEval 能显著提升挑战性。 使用多模型协同评判的 LLM 判定器（gpt‑oss‑120b、Nemotron‑3‑Super、DeepSeek‑V4‑Flash）进行验证器判定；利用多模型（Gemma、Qwen、Granite 等）进行难度过滤与硬化；合成生成管道结合 GPT‑oss‑120b 进行指令与验证器自动生成；评估时采用两项指标：verifier 平均通过率（VAvg）和全部通过率（VAll）。 ① 11 个公开 IF 基准（IFEval、IFBench、FollowBench、InFoBench、AgentIF、WildIFEval 等）共 11,619 条指令；② 新基准 PLAIDEval 共 1,450 条指令，拆分为 5 组；③ 公开基准与 PLAIDEval 的覆盖度与验证器分布。 对 12 个本地模型与 6 个前沿模型在 6 个公开基准和 PLAIDEval 上进行统一评测；使用 VAvg、VAll 两指标；结果显示：在 PLAIDEval 上最优前沿模型 VAvg 0.37，VAll 0.25；相比之下公开基准 VAvg 0.60–0.89，VAll 0.70–0.95；同一模型在 PLAIDEval 上的成绩远低于在公开基准上的成绩，证明 PLAIDEval 对模型更具挑战性。 ① 与原始基准的 scorer 只有 4 个能达到 0.60 以上的 Cohen κ，其他基准如 InFoBench、AgentIF（en）存在评分过严导致误差；② 仅覆盖英语，未评估多语言能力；③ 未检测幻觉、自然度、工具调用、多轮对话等实际任务质量；④ 生成的指令与验证器可能存在噪声，尤其 ICL‑deduce 部分的有效率低，且部分验证器判定错误；⑤ 评测仅对 12 个本地模型进行 κ 评估，未覆盖所有模型；⑥ 基准与验证器基于内部生成器，无法完全复现。

---

## 953. Freedom to Group: Gaussian Object Representations for Volumetric Instance Segmentation

**arXiv ID:** 2612.06273 | [PDF](https://arxiv.org/pdf/2612.06273v1)

**作者:** Paul Büschl `[一作]`, Bjoern Menze `[通讯]` (University of Zurich)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Gaussian Splatting` `Biomedical Data` `Image`

提出Freedom to Group方法，用局部可适应高斯元素和对象槽直接实现3D体积实例分割； 创新点在于将形状表示与实例身份分离，利用局部高斯元素构造连续实例场并可生成可渲染对象令牌； 采用3D backbone+Slot Attention，预测局部高斯参数和成员关系，使用连续渲染与可选强度重建技术； 使用多来源细胞核分割数据集（骨髓、C.elegans、NucVerse3D、NucMM、Whole Mouse Brain）及CT、EM、MRI等额外体积任务数据集； 与CellposeDINO、NucVerse3D、u-Segment3D等方法在四个核测试组上进行精度、召回、F1、PQ等指标对比，平均F1 86.34%、PQ 68.25%，优于最强基线；骨髓测试中分裂错误率降至1.79%； 限制包括大体积推理时内存占用高、跨域迁移未充分验证、局部高斯数目受预设限制，令牌的下游应用尚未评估。

---

## 954. Cluster-Robust Information Fusion for RGB-D Gaussian Splatting SLAM in Degenerate Scenes

**arXiv ID:** 2612.06255 | [PDF](https://arxiv.org/pdf/2612.06255v1)

**作者:** Gaia Borghi `[一作]` (Istituto Italiano di Tecnologia), Claudio Semini `[通讯]` (Istituto Italiano di Tecnologia)

**关键词:** `Computer Vision and Pattern Recognition` `Simultaneous Localization and Mapping` `Optimization` `Gaussian Splatting` `Image` `Point Cloud` `Multimodality`

开发了一种 CR‑GS SLAM，结合几何（G‑ICP）、光度（直接光度对齐）和运动先验的联合跟踪框架，并使用 3D Gaussian Splatting 进行地图构建。 创新点在于：①引入聚类稳健信息校正（cluster‑robust sandwich estimator）对方向性信息进行修正，消除残差相关导致的过度置信；②通过跨源一致性检查（光度、几何与运动先验）进一步降低不可靠方向的权重；③将这些校正嵌入 Gauss‑Newton 优化，提升在几何退化或纹理稀缺场景下的跟踪鲁棒性。 使用技术包括：G‑ICP 与其几何残差、直接光度残差、常速运动先验、Geman‑McClure 鲁棒损失、Gauss‑Newton 迭代、图像瓷砖聚类、cluster‑robust 卫星估计、跨源一致性检测、以及 3D Gaussian Splatting 映射。 评估数据集：TUM RGB‑D（结构缺失、纹理缺失序列）和 OpenLORIS 协议走廊序列（Corridor 1‑2/3/4），同时在 Supplement 提到 Replica 数据集。 与 GS‑ICP SLAM、Spectral GS‑SLAM、Dual Covariance GS‑SLAM、SplaTAM、MonoGS、VarSplat、ORB‑SLAM3、Photo‑SLAM 等方法对比；在结构无纹理、无纹理以及长走廊等挑战场景中，ATE RMSE 最高降低 69%（对 GS‑ICP SLAM），PSNR/SSIM 也常居前列；系统帧率约 27 FPS，可在笔记本 GPU 上实时运行。 局限性：对极端镜面/强反射环境仍可能产生过度信任；在某些纹理极度稀缺场景下性能略逊于专门设计的光度或特征方法；相对 GS‑ICP SLAM 的计算量略高，且对大规模场景的内存占用仍需进一步优化。

---

## 955. LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration

**arXiv ID:** 2612.06318 | [PDF](https://arxiv.org/pdf/2612.06318v1)

**作者:** Mian-Heng Shan `[一作]` (National Yang Ming Chiao Tung University), Yu-Lun Liu `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Image` `Video`

为Diffusion Transformer（DiT）提供了一种无训练、可即插即用的低内存特征缓存框架 LiteCa，能够在保持或提升生成质量的同时显著减少缓存占用。 创新点在于发现 AdaLN 调制参数呈低秩结构，并利用这一结构将模块级缓存压缩为 K+1 个聚合缓存；另外提出的 Test‑Time Correction 通过在线校正聚合缓存贡献，进一步提升质量。 使用了低秩 SVD 分解 AdaLN 门控、线性特征外推（如 Taylor/Hermite）、聚合缓存构造以及在线线性校正（Test‑Time Correction）等技术。 在多种文本图像和文本视频生成模型上评估，数据集包括 DrawBench‑200、Movie Gen Video Bench、以及 FLUX.1‑dev、Qwen‑Image‑2512、HunyuanVideo、Wan2.1、MiniMax‑H3 等。 与原始模块级缓存主机（TaylorSeer、HiCache）以及其他内存高效缓存方法（CG‑Taylor、FreqCa）进行对比，LiteCa 在所有评测模型上实现 90–99% 的缓存内存压缩，速度提升 3–5 倍，并在 PSNR、SSIM、LPIPS 等视觉质量指标上均优于或等同于对手。 局限在于仅适用于线性缓存预测方法；Test‑Time Correction 只在锚步估计校正系数，无法处理非线性预测或更复杂的多流缓存。

---

## 956. EvEgoIMU: Event-based Egocentric-Inertial 3D Human Motion Capture

**arXiv ID:** 2612.06320 | [PDF](https://arxiv.org/pdf/2612.06320v1)

**作者:** Wataru Ikeda `[一作]` (Keio University), Vladislav Golyanik `[通讯]` (Max Planck Institute for Informatics)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Time Series` `Multimodality`

提出了一种将单目事件相机与稀疏身体IMU结合的Egocentric 3D全身姿态估计框架 EvEgoIMU。 创新点在于将异构的事件流与 IMU 信号分别编码为 token，并通过基于关节查询的时空交叉注意力实现动态模态融合，兼顾可变可见性与运动信息。 使用了 Transformer 编码器、ViT‑RoPE 事件编码、IMU Transformer、时空交叉注意力融合、热图与关节解码器等深度学习技术。 构建了两套实测数据集 EIHP‑FastMotion（高速动作）和 EIHP‑Visibility（遮挡、离视野、低光），并使用 OptiTrack 进行标定。 与 EventEgo3D++、E‑3DPSM、EgoWholeMocap、PIP、GlobalPose 等单模态和多模态基线比较，在两数据集上 EvEgoIMU 分别实现 MPJPE 161.8 mm/118.8 mm、PA‑MPJPE 54.9 mm/68.8 mm，显著优于基线（相对降低 8.4%/24.5%）。 局限性包括 Transformer 计算开销大，难以实时部署；仅在 HMD 坐标系下估计；数据仅限室内受控环境，缺乏跨设备通用性。

---

## 957. Sphere Encoders for One-Step Text-to-Image Generation

**arXiv ID:** 2612.06311 | [PDF](https://arxiv.org/pdf/2612.06311v1)

**作者:** Ruchit Rawal `[一作]` (University of Maryland), Tom Goldstein `[通讯]` (University of Maryland)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

提出并训练了一种纯单步文本到图像生成模型，利用球面编码器结合自压缩损失，实现从随机球面点直接生成高质量图像，并在生成后支持零步编辑与微调后的多任务编辑。 创新点在于：①引入自压缩（self‑compression）损失，让模型在高噪声条件下以自身四步生成结果为目标，逼近多步生成质量；②结合密集视觉编码器的稠密表示，实现在无逆向或引导的情况下直接编辑真实图像；③一次前向传播即可完成多任务编辑、局部控制、指令式编辑。 技术包括：球面编码器（sphere encoder）与冻结的 DINOv2‑B 视觉编码器、Qwen3‑VL‑2B 文本编码器、MMDiT 生成器、像素级与潜在级监督、随机噪声采样与自压缩目标构造、以及轻量化分割头进行稠密 token 识别。 使用多源大规模文本图像数据集：Scale‑RAE、FLUX‑Reason‑6M、Fine‑T2I、Echo‑4o 以及 i1；训练规模约数千万对图像‑文本对。 与多步生成器（如 SDXL、PixArt‑Σ 等）以及其他单步模型（TiM、Priming Models 等）对比，单步模型在无引导下实现 GenEval 0.82、HPSv3 10.02，明显优于 TiM，接近 Priming，且在 DPG‑Bench 与 HPSv3 上表现均衡；在细节、位置与属性绑定等子任务上均表现突出。 局限性包括：与成熟多步模型相比，仍在极高分辨率、超细节再现方面略逊；零步编辑受限于稠密 token 的表示，形态与姿态无法完全分离；自压缩目标依赖当前模型性能，训练过程中易收敛为恒定输出；对非常多样化或极端提示的泛化能力尚未充分验证。

---

## 958. SuGA: Surgical Gradient Alignment for Multi-Task Robot Learning

**arXiv ID:** 2612.06289 | [PDF](https://arxiv.org/pdf/2612.06289v1)

**作者:** Aditya Dutt `[一作]` (Maven Robotics), Yuliang Guo `[通讯]` (Maven Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Diffusion model` `Flow-based Model`

提出 SuGA 框架，实现在同一基础模型上进行多任务后训练，并通过在线梯度对齐消除任务间负迁移。 创新点在于将前向的任务‑噪声协同调度与后向的模块梯度门控与任务路由 LoRA 结合，实时对齐跨任务梯度，且在推理时无额外开销。 采用跨任务梯度对齐探针、KL 约束的联合控制器、在线模块梯度门、任务路由 LoRA、流匹配/扩散训练等技术。 使用 ABC‑Sim、RoboTwin 2.0、ABC‑Real 等机器人仿真与物理平台，并基于 π_0.5、ABC‑DiT、XR‑1 等预训练模型进行实验。 与单任务专用模型和统一多任务微调比较，SuGA 在模拟和物理任务中恢复 51%–95% 的专家差距，零参数即可提升约 12.8 分，整体平均成功率突破 70% 以上。 限制在于探针扫描需要线性比例的 TB 任务‑流单元，导致在大规模技能库上扩展时计算开销显著，需要更高效的采样或降维策略。

---

## 959. Two Paths to Core+

**arXiv ID:** 2612.06283 | [PDF](https://arxiv.org/pdf/2612.06283v1)

**作者:** Matthew M. Casey `[一作]` `[通讯]`, Matthew M. Casey

**关键词:** `Computer Science and Game Theory`

提出基于支付系统的框架，将EJR+、Core+等公平性公约统一，并通过该框架推导出调和熵规则和FJR-Exact等新规则； 将核心公平性分解为异质满足度和支付上限两大模块，利用支付系统对偶关系重新定义EJR+、Core+等公约，并得到其与BPI、2-近似Core的理论等价； 采用支付系统建模、线性规划对偶、凸优化与PAV、PAV分数等算法理论工具； 未使用实测数据集，所有结果均在理论与算法分析层面给出； 通过证明与已知结果的等价性与近似关系，说明所推导规则满足Core+、2-近似Core等性质，性能与现有算法相当； 尚缺Droop-Core+的多项式时间实现，且理论证明过程相对复杂。

---

## 960. Not All Tokens Are Worth Seeing: The Role of Background Tokens in Object-Centric Video Reasoning

**arXiv ID:** 2612.06293 | [PDF](https://arxiv.org/pdf/2612.06293v1)

**作者:** Saman Motamed `[一作]` (INSAIT, Sofia University St Kliment Ohridski), Iro Laina `[通讯]` (University of Oxford)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Representation Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Text` `Benchmark`

本文研究视频语言模型（VLM）在仅保留对象相关视觉令牌时的表现，并提出基于对象周边半径（halo）令牌的剪枝策略。 创新点在于揭示ViT编码器将对象信息主要放置在与对象相邻的halo令牌上，并证明仅保留对象+halo即可匹配全令牌模型。 采用视觉Transformer、LoRA微调、基于位置的token选择以及注意力拦截等技术。 使用两大合成基准（物理可行性与因果计数）和真实视频数据集Perception Test。 在所有基准上，提出的TokenPruner在约一半令牌下保持与全令牌相近的准确率，训练速度提升约2倍。 局限包括仅验证两种ViT编码器、缺乏对注册标记和跨域泛化的评估，以及对训练随机性的置信区间不足。

---

## 961. HeSIV: Heterogeneous System Identification from Videos

**arXiv ID:** 2612.06279 | [PDF](https://arxiv.org/pdf/2612.06279v1)

**作者:** Zhewen Zheng `[一作]`, Yizhou Zhao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Gaussian Splatting` `Video` `Physics Related` `Benchmark`

提出了一种在多视角视频中对异质场景进行系统识别的方法，在该方法中为每个粒子分配一个材料码，并在一个被冻结的预训练本构模型下进行拟合 核心创新在于：①使用单一预训练的本构网络，仅通过在码空间内寻找每个粒子的材料码来表示场景中空间变异的材料；②不需要预先选择材料族或标记区域；③通过筛选预训练码初始值来提高拟合稳定性；④在单一拟合流程下即可处理多种材料族的14条轨迹 使用了可微分材质点方法（MPM）进行仿真；预训练的本构模型由压力模型和回归模型组成，采用FiLM调制的多层网络；粒子重建采用动态高斯表示与体积填充；拟合通过L1轨迹误差、剪影一致性与形状Chamfer距离等损失；筛选步骤基于32个预训练码的媒体点 创建了一个名为CUP（Comprehensive Ubiquitous Physics）的大规模合成多视角基准，包含7个场景（每个场景有2个变体），共14条轨迹；此外还在PAC-NeRF、Spring-Gaus等公开基准上进行评估 与UniPhy、MASIV、MOSIV、OmniPhysGS、PAC-NeRF、Spring-Gaus等方法进行比较。结果显示：在观测帧上CUP的Chamfer距离均低于UniPhy和OmniPhysGS；在未来帧上在7/14轨迹中优于MOSIV；在PAC-NeRF上获得最低平均Chamfer距离；在公共基准中对弹性和沙土类表现相近或略优于MASIV与GIC，但在所有弹性物体场景中MASIV仍略占优势 局限性包括：①在弹性体碰撞后对弹性体的预测不如MOSIV和MASIV；②学习的返回函数在超出观测帧后继续变形，导致物体失去稳定性；③仅进行单次拟合，未验证多次实验的稳定性；④目前仅处理合成数据，未对真实异质捕捉、各向异性或历史依赖性材料进行验证

---

## 962. DFA Primality is EXPSPACE-Complete

**arXiv ID:** 2612.06284 | [PDF](https://arxiv.org/pdf/2612.06284v1)

**作者:** Annika Delb `[一作]` (RPTU Kaiserslautern), Karol Węgrzycki `[通讯]` (Max Planck Institute for Informatics)

**关键词:** `Formal Languages and Automata Theory`

本文证明了判定给定 DFA 是否为素 DFA（Prime-DFA）的问题是 EXPSPACE‑完备的，完成了对该问题复杂度的精确定位； 主要创新在于构造了一个从“带参数字母表的 DFA 的交集非空”到“带参数转移的 DFA 的同步性”的多步骤多阶段归约，从而实现了 EXPSPACE‑下界，并通过安全 DFA 与接受沉陷点的结构性质完成了上界的匹配； 采用了参数化 DFA（含参数字母表和参数转移）、安全 DFA 与接受沉陷点的约束、交叉与同步化的构造、以及对 Turing 机运行编码的 DFA 构造等技术； 本文没有使用实验数据集，而是纯理论证明； 对比方法主要是通过多步归约与已知的 EXPSPACE‑硬问题（如参数化 DFA 交集非空）进行理论对照，最终得到与原问题等价的归约，故未给出实验性能数据； 局限在于仅证明了复杂度边界，对实际算法实现与可行性分析缺乏讨论，且仅针对最小化 DFA 的素性判定，未考虑非最小化情况。

---

