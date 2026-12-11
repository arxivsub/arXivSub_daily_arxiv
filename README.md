# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-11 | 今日论文总数: 791

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. Multi-physics-informed neural networks enable reliable hydrogen-flow prediction in proton exchange membrane water electrolysis

**arXiv ID:** 2612.16685 | [PDF](https://arxiv.org/pdf/2612.16685v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 2. LongCat-AudioDiT2: Unified Post-Training for Autoregressive and Non-Autoregressive Diffusion TTS

**arXiv ID:** 2612.16022 | [PDF](https://arxiv.org/pdf/2612.16022v1)

**作者:** Detai Xin `[一作]` (Meituan), Xunliang Cai `[通讯]` (Meituan)

**关键词:** `Sound` `Generation` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Diffusion model` `Reinforcement Learning` `Ordinary Differential Equation` `Audio`

提出一种完全无监督的统一后训练框架，融合分布匹配蒸馏（DMD）和扩散NFT强化学习，既可用于非自回归（NAR）又可用于自回归（AR）扩散 TTS； 创新点包括：1）将 NAR 的扩散模型通过块条件流匹配（Block CFM）改造为 AR 版本；2）针对 AR 的曝光偏差和奖励劫持引入 Self‑Forcing 机制和时长奖励；3）在同一训练阶段同时优化 DMD 与 diffusionNFT，实现高效无监督蒸馏；4）采用 LoRA 实现参数高效微调； 使用技术包括 DMD、diffusionNFT、Block CFM、Self‑Forcing、时长奖励、LoRA、CFG 以及 Euler ODE 求解器等； 数据集涵盖 1 M 小时的中英混合预训练语料、900 条包含复杂发音、重音与代码切换的微调句子，以及 60 秒裁剪的音频，评测使用 Seed‑ZH、ZH‑Hard 等基准； 通过与 NAR 3.5B、AR 2.5B 预训练模型以及多种基线在 CER/WER、SIM、UTMOSv2、DNSMOS、RTFx 等指标上的对比，显示 RL+蒸馏后学生模型在保持或提升音质与可懂度的同时，推理速度提升 7–20×，AR 模型在自然度上优于 NAR，但鲁棒性略逊； 局限性包括：1）一阶蒸馏导致明显音频失真与说话人相似度下降；2）现有指标对极低步数的感知质量不足，需要更具针对性的奖励；3）训练需同时维护四个模型，虽然 LoRA 缓解但内存占用仍高；4）对多语言与极端音频的泛化仍待验证。

---

## 3. B-MEM: Belief-Grounded Procedural Knowledge Use for LLM Agents

**arXiv ID:** 2612.16400 | [PDF](https://arxiv.org/pdf/2612.16400v1)

**作者:** Minsung Kim `[一作]` (Seoul National University), Kyomin Jung `[通讯]` (Seoul National University)

**关键词:** `Artificial Intelligence` `Agentic AI` `Reinforcement Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

提出一种基于显式自然语言信念状态的程序化知识使用框架（B‑Mem），让LLM代理在执行任务时能够根据当前环境和任务进度评估并适配检索到的技能； 创新点在于把技能适配过程显式化，并通过维护信念状态同时判断技能的可适用性与实用性，从而避免传统RAG中技能过度或错误使用； 技术包括自然语言生成的信念更新、检索检索器、技能适配指令、动作选择以及在强化学习中使用GRPO进行训练； 实验数据集涵盖 ALFWorld（文本化家居任务）、WebShop（网络购物任务）和 SkillsBench（CLI任务）； 与 ReAct、ExpRAG、ReMem、MemHarness 等基线对比，B‑Mem 在 ALFWorld 的成功率达 98.8%，WebShop 得分 90.3，且在平均环境步骤上更少；在 RL 训练中亦获得最优表现； 局限性主要是仅在文本环境下验证，信念状态由 LLM 生成而非显式模型，且未对检索到的技能进行安全性或隐私过滤。

---

## 4. Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed

**arXiv ID:** 2612.16362 | [PDF](https://arxiv.org/pdf/2612.16362v1)

**作者:** Dongwu Qian `[一作]` `[通讯]` (Independent Researcher), Dongwu Qian (Independent Researcher)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Benchmark`

研究模型自身推理记忆的压缩对可修订性的影响，并提出必须保留规则及其操作符标记的记忆设计。 创新点在于将“可修订性”与“规则身份”分离评估，揭示高召回不保证修订，并提出按规则身份审核与模糊规则集与验证问题的解决方案。 使用压缩摘要、全文追踪、检索式记忆等记忆方式，配合规则型语言模型写入、解析与渲染的链式系统，和隐式探测/验证的“规则身份审核”。 主要数据集为200条人工构造的四域（规划、逻辑、配置、人格）脚本的“Latent Premise”基准，另外还使用了GSM‑8K的自然推理样本做边界测试。 对比方法包括完整追踪、30字符摘要、120字符摘要、检索式记忆和无记忆；性能显示：完整追踪在召回与修订均为100%，30字符摘要召回98%但修订仅57%，规则身份保持率在写入式记忆为94%/86%（修订/答案），而基于语法的选择器答案98%但规则身份仅65%。 局限性包括：实验基准为合成模板、规则覆盖范围受限、模糊检测需人工构造、自然推理中规则识别不足，以及对真实多样化日志的可迁移性未充分验证。

---

## 5. LabFixer: A Policy-Agnostic Execution Framework for Reliable Embodied Manipulation in Biomedical Laboratories

**arXiv ID:** 2612.16223 | [PDF](https://arxiv.org/pdf/2612.16223v1)

**作者:** Zhaohui Du `[一作]` (East China University of Science and Technology), Zhe Wang `[通讯]` (East China University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Image` `Multimodality`

提出了 LabFixer，一个训练无关、与策略无关的闭环执行纠错框架，用于提高实验室机器人操纵的可靠性。 创新点在于：①将视觉‑语言模型的语义理解与可验证的 RGB‑D 定位器相结合，实现对目标的精准三维定位；②设计了 Monitor‑Corrector‑Completer 三模块闭环，实时检测、纠正并验证执行偏差；③在不需要重新训练策略的前提下，实现多策略共用同一执行保障机制。 使用的技术包括：视觉‑语言模型（VLM）进行指令解析和定位器生成；RGB‑D 视觉定位与深度校准；基于关节逆运动学的局部控制；任务阈值监控与完成确认。 在 Pipette 和 LabUtopia 两个实验室仿真平台以及少量真实机器人上评估，任务涵盖 10 项 Pipette 与 7 项 LabUtopia。 对比 5 种现有策略（DiT‑DDPM、DiT‑FM、ACT、π₀、SmolVLA）在 17 项任务上的成功率，LabFixer 在 Pipette 上平均提升 29.43%（15.11%），在 LabUtopia 上平均提升 15.11%；计算延迟低于 5 ms（RGB‑D 定位器 4.7 ms，Corrector 2.3 ms）。 局限性包括：仅在仿真环境和少量真实机器人验证；对 VLM 解析质量高度依赖；在极端光照或反射条件下定位误差仍可能较大；需要手动设置阈值和校准参数。

---

## 6. VeriTune: Synthesis-Driven Preference Alignment for LLM-Based RTL Code Generation

**arXiv ID:** 2612.15841 | [PDF](https://arxiv.org/pdf/2612.15841v1)

**作者:** Saeid Rajabi `[一作]` (University of Delaware), Satwik Patnaik `[通讯]` (University of Delaware)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

提出了一种基于合成反馈的偏好对齐框架（Synthesis-Driven Preference Alignment，简称SDA），用于提升大型语言模型（LLM）生成的RTL代码可合成性 创新点在于①将合成工具的二进制通过Kahneman‑Tversky Optimization（KTO）作为训练信号；②采用在线硬负采样（On‑Policy Hard Negative Mining）让模型针对自身错误学习；③跨模型知识迁移（Cross‑Model Knowledge Transfer）扩展监督范围 使用KTO、LoRA微调、Yosys合成引擎、Yosys与Cadence Genus对比验证、负采样与正锚定策略 主要使用RTLCoder 26,532条RTL样本（58.2%可合成）以及VerilogEval、RTLLM基准 与多种基准RTL生成模型对比，SDA在7,900样本测试集上达96.0% Synth@1，VerilogEval 98.7%，比预训练模型提升≈18.5个百分点；功能正确率Func@1也从25.6%提升至≈46% 局限性包括：①仍依赖合成工具的准确性；②在极大规模模型上需要更高算力；③对功能正确性的直接优化缺失，可能出现满足合成但不完全符合规范的RTL

---

## 7. Rethinking Mutation Testing When the Natural Language Specification Is the Program

**arXiv ID:** 2612.16085 | [PDF](https://arxiv.org/pdf/2612.16085v1)

**作者:** Jinhan Kim `[一作]` (Università della Svizzera italiana), Paolo Tonella `[通讯]` (Università della Svizzera italiana)

**关键词:** `Software Engineering` `Transformer` `Large Language Model` `Text`

本文提出了一种针对自然语言规范的变异测试框架，利用LLM对规范进行小幅改动、重新生成代码并执行现有测试，评估测试套件对规范的覆盖度。 创新点在于把变异测试的目标从程序代码迁移到自然语言规范，并引入“规范覆盖度”（SC）和“根据信息比例”（GR）指标，以及对存活变异体进行诊断以区分弱测试、规范冗余和生成器失灵等原因。 主要技术包括LLM驱动的规范拆分、规则+LLM的变异生成、LLM判别存活变异体、以及生成器（o4-mini）和辅助LLM（GPT‑5.4）在变异和判定过程中的调用。 使用了LiveCodeBench和HumanEval+两个生成式编程基准，共涉及207个有效任务，产生约1,930个规范子句和4,090个可评估变异体。 与基准测试相比，该方法发现约38%变异体被杀死，平均规范覆盖度仅为39.4%而根据信息比例为92%，说明强测试套件未能充分覆盖规范子句；通过诊断后，额外的测试生成将SC提升至约40%。 局限性包括对LLM输出的依赖导致结果可变、变异体数量受限于可生成的子句、诊断依赖人工判定且未涵盖真实缺陷数据，且评估仅局限于小型单文件任务。

---

## 8. Learning Latent Skills for Hierarchical World Models

**arXiv ID:** 2612.16244 | [PDF](https://arxiv.org/pdf/2612.16244v1)

**作者:** Muyang Lyu `[一作]` (Peking University), Si Wu `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `World Model` `Video` `Text` `Multimodality`

本文提出一种在无动作标签视频中学习指令对齐的潜在技能模型，并将其嵌入层次世界模型WISH，实现从语言指令到视频生成的分层控制。 创新点在于通过自下而上（潜在动作编码）与自上而下（语言指令预测）双向对齐，联合学习可变长度、指令对齐的潜在技能，消除对动作标注的依赖。 主要技术包括利用DiLA提取潜在动作，双向Transformer和因果Transformer编码动作与指令，量化码本与残差网络构成技能表示，并将其与DiLA融合构建WISH层次生成网络。 实验使用RT-1、BridgeData V2、Human2Robot等人机交互数据集以及LIBERO作为下游评估数据集。 在LPIPS、ECS、FVD等生成指标以及任务条件生成和下游策略成功率上，WISH均优于HiLAM、BooST、SkillDiffuser等基线，验证了技能对齐与层次结构的有效性。 局限性包括对数据集内部形态一致性的依赖、摄像头运动或视觉变化易干扰潜在动作、不同数据集重建难度差异需手动调参，以及技能空间受数据分布影响，难以直接扩展至更大、多样化的数据。

---

## 9. Surrogate Choice Shapes Black-Box Optimization Benchmarking Conclusions: An Industrial Case Study

**arXiv ID:** 2612.15966 | [PDF](https://arxiv.org/pdf/2612.15966v1)

**作者:** Huanran Li `[一作]` (Meta Platforms, Inc.), Houssam Nassif `[通讯]` (Meta Platforms, Inc.)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Tabular` `Benchmark`

研究了黑盒优化中基于代理（surrogate）的基准测试，检验不同代理模型与样本规模对算法排名一致性的影响。 发现代理的预测精度与排名一致性不一定相关，提出需同时考虑代理精度、几何特征和跨代理一致性作为可靠性判据，并提供anchor检验和多代理一致性检查的方法。 使用线性回归、树模型（随机森林、梯度提升）、核回归等代理；5折交叉验证评估R²、MAPE；贝叶斯优化（Ax实现）与随机搜索；一侧配对t检验比较算法在代理问题上的表现。 使用了585条工业广告排序优化轨迹，包含超参数配置与单一指标（熵损失或查询吞吐量），轨迹长度多数小于30。 通过一侧t检验比较a_bo与a_rs在不同代理与样本规模下的优势。结果显示：在大样本高精度区（P0）两者均恢复已知排序；在小样本或低精度区，树代理失效，线性代理仍能恢复；表明代理选择与样本量决定排名可靠性。 局限性包括：代理与几何特征混合导致难以单独评估其影响；仅评估单目标单个工业域、两种优化器、并排除了GP代理；高质量代理需要长轨迹，最需要样本效率的场景缺乏足够数据；未考虑多目标和不同噪声结构。

---

## 10. LEO-Gaussian: Structure-First Lagrangian-Eulerian Radiative Gaussian Splatting for Continuous-Time Tomographic Reconstruction

**arXiv ID:** 2612.16541 | [PDF](https://arxiv.org/pdf/2612.16541v1)

**作者:** Kaiyu Guo `[一作]` (West China Hospital, Sichuan University), Kang Li `[通讯]` (Sichuan University--Pittsburgh Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Gaussian Splatting` `Image` `Time Series` `Biomedical Data` `Computed Tomography` `Benchmark`

在稀疏动态CT中提出了一种结构优先的拉格朗日–欧拉分离形变模型，利用低秩控制点（anchor）对体素中心做整体平移校正，残余的协方差变换由稠密欧拉场负责； 创新点在于将形变分成三个通道（平移、对数尺度、旋转），并按物理意义分别赋予anchor平移支配、欧拉尺度残差、旋转阻尼的权重，避免了冗余传输并提升了优化稳定性； 采用了放射性高斯散射（radiative Gaussian splatting）渲染器，结合anchor‑基控制点网络和稠密4D场，实现了端到端可微分的投影一致性训练； 使用了四个公开4D CT基准（DIR、TCIA‑4D‑Lung、SPARE、XCAT），以及真实双平面X‑ray数据进行无视角评估； 与传统解析重建、NeRF及多种放射性高斯基线相比，本文方法在PSNR/SSIM、HFEN、TRE等全局与局部指标均取得领先，并在目标运行时间上近乎加速两倍； 局限性主要体现在只针对呼吸相关的平滑运动，对大幅度或不规则动态的适应性不足，且anchor仅提供整体平移，不可直接用于粒子跟踪或精细配准。

---

## 11. PaDO: Bridging Sparse Detection and Dense Occupancy for 3D Panoptic Driving Scene Understanding

**arXiv ID:** 2612.16394 | [PDF](https://arxiv.org/pdf/2612.16394v1)

**作者:** Hanyoung An `[一作]` (University of Seoul), Hongje Seong `[通讯]` (University of Seoul)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Segmentation` `Transformer` `Image` `Point Cloud`

提出基于相机的3D全景占据预测框架PaDO，实现检测与占据查询的交互融合。 创新点在于使用可学习交互令牌联合更新检测与占据查询，并引入占据-检测对齐损失，解决两侧监督不一致问题。 采用查询交互、跨注意力特征更新、对齐损失以及软阈值占据融合技术。 主要使用Occ3D-nuScenes、SurroundOcc和nuScenes验证集进行评估。 在Occ3D-nuScenes上，PaDO在24 epoch获得21.8 RayPQ，48 epoch提升至23.5 RayPQ，显著超过HyGE-Occ等方法，并保持竞争性的语义占据与检测指标。 局限性包括训练时间长、对弱视觉条件下的小目标检测仍易漏检或误检、遮挡处理不够完善以及对单相机或LiDAR场景的适应性有限。

---

## 12. On Compressed Bitstream Collisions in Neural Image Compression

**arXiv ID:** 2612.15741 | [PDF](https://arxiv.org/pdf/2612.15741v1)

**作者:** Jordan Madden `[一作]` (Binghamton University), Xiaohua Li `[通讯]` (Binghamton University)

**关键词:** `Cryptography and Security` `Compression` `Adversarial Attack` `Safty and Privacy` `Auto Encoder` `Image`

本文通过白盒对抗攻击方法，首次揭示并验证了神经图像压缩模型（NIC）在不同压缩质量下存在的比特流碰撞漏洞，并系统评估了该漏洞的普遍性。 创新点在于提出两种基于补丁的白盒攻击（遮蔽和替换）生成语义不同但比特流相同的图像，并提供理论分析阐明碰撞源于量化误差，首次指出NIC在安全场景中的风险。 技术方法包括基于梯度优化的白盒对抗攻击、量化后编码梯度回传、损失函数设计（L(x) + λL_mask/λL_swap）、以及对多种NIC模型（FP‑GDN、FP‑ReLU、SH、JAHP、Anchor、ELIC、TCM、DCAE）与JPEG的对比实验。 使用了六个公开数据集：人脸图像（WiderFace）、银行支票图像（BCSD）、文档图像（DocVQA）、数字图像（SVHN）、CelebA和ImageNet。 通过与JPEG压缩进行对比，实验显示所有八种NIC模型均可在三种压缩质量（QF=1,3,6）下成功生成比特流碰撞图像，碰撞成功率为100%，并在补丁内的PSNR/SSIM显著低于全图，证明攻击有效；JPEG模型对同类攻击表现出强鲁棒性。 局限性包括：需要白盒访问且对模型参数和梯度可见；攻击计算成本高，尤其是自回归模型需要数千次迭代；仅在补丁级别攻击，未评估全图或黑盒情景；碰撞概率虽然理论上很低，但实验表明仍可产生，但未探究更大规模数据集或更高分辨率场景。

---

## 13. Forge-LLM: A Self-Remediating Harness for Log Data Preparation

**arXiv ID:** 2612.15549 | [PDF](https://arxiv.org/pdf/2612.15549v1)

**作者:** Chengyu Song `[一作]` (Academy of Military Sciences), Jianming Zheng `[通讯]` (Academy of Military Sciences)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Time Series` `Benchmark`

设计了 Forge-LLM，一个基于大语言模型的实体中心化日志数据准备框架，能够从自然语言意图自动生成跨源实体对齐的执行图，并在运行时持续验证与自我恢复，提升日志准备的可扩展性与鲁棒性。 创新点包括①实体中心化的执行图合成机制，②层级化的运行时验证与自我恢复体系，③统一的标准操作池与多模型接口，使得日志准备能够在系统演化、跨源实体一致性和错误自适应等方面实现显著突破。 使用技术主要有多模型 LLM 推理与统一调用接口、递归式意图归一与操作匹配、标准化操作池与状态转移契约、层级化运行时验证与恢复编码器，以及实体状态协调与持久化。 实验数据集覆盖 LogPub、CERT 与 LANL 三大真实日志基准，分别对应系统日志、企业行为日志与安全审计日志。 与直接提示、CoT、Langgraph、AutoGen、DeepPrep、Pipeline-Agent、Dataflow-Agent 等多种基线进行对比，Forge-LLM 在 PIS/ES/OE 指标上均位居榜首，平均提升 0.2%–3%，在实体对齐任务中 NMI≥87%，在自我稳定实验中恢复成功率提升至 82–94%，输出等价性提升至 81–96%。 局限性在于对 LLM 推理成本敏感，极端恶意扰动下的鲁棒性仍有提升空间，对大规模并发执行的吞吐量未做深入评估，且对极其多样化的日志格式与新型攻击场景的泛化能力尚待验证。

---

## 14. Kinematic Evaluation of Primate-Derived Finger Length Proportions in Robotic Hands

**arXiv ID:** 2612.15985 | [PDF](https://arxiv.org/pdf/2612.15985v1)

**作者:** Hyojae Kang `[一作]` (Korea Institute of Machinery & Materials), Dong Il Park `[通讯]` (Korea Institute of Machinery & Materials)

**关键词:** `Robotics` `Robotic Intelligence` `Tabular` `Mesh`

研究将13种灵长类动物拇指和食指的长度比例应用到三种机器人手模型（Shadow、Allegro、LEAP），生成42个仅修改长度比例的运动学模型，并通过体素法评估指尖可达工作空间、KaRMA指标评估两指对球体的平移与旋转操作能力，比较原始模型与动物比例模型在不同物体尺寸下的表现。 ①系统化地把动物手指比例映射到机器人手的长度参数；②提出在保持总长度约束下同时评估工作空间重叠与KaRMA翻译/旋转得分的关联；③发现不同比例对翻译与旋转得分的影响随物体尺寸变化，工作空间重叠与KaRMA得分高度正相关，但旋转得分关联下降。 使用体素化可达性分析（5 mm 体素）、有限元/非线性最小二乘逆运动学求解、Sobol 序列初始化、KaRMA（基于滚动接触的广度优先+二次规划）来评估两指操作；并利用相关性分析（Pearson、Spearman）研究工作空间与操作得分关系。 13种灵长类动物（Platyrrhini、Cercopithecidae、Hominoidea）在 Feix 等研究中提供的手指长度比例向量（共 13 组）作输入；三种机器人手模型的原始几何参数作为对照。 比较方法：对每个机器人模板，将所有 13 种动物比例模型与原始模型在同一物体半径（λ_o=0.05、0.15、0.25、0.35）下计算指尖工作空间体积、利用率、Jaccard 指数以及 KaRMA‑T、KaRMA‑R 得分；用相关系数评估工作空间与得分的关联。结果显示：大多数动物比例模型的工作空间小于原始模型，但有部分模型在特定尺寸下翻译得分超过原始；工作空间体积与翻译得分的 Pearson 相关系数在 0.81–0.99 之间，旋转得分相关系数较低并随尺寸增大下降。 ①未考虑个体差异、关节结构与运动范围；②仅评估两指滚动接触球体的操作，未覆盖多指或不同形状物体；③未考虑执行机构、传感器、控制策略的影响；④数值搜索和体素分辨率可能导致未检测到的可达姿态；⑤总长度约束限制了长度比例与基座间距的独立调节。

---

## 15. Scale or Scrutiny? Evaluating a Conversational Fact-Checking Assistant with LLM Simulators and Professional Fact-Checkers

**arXiv ID:** 2612.16303 | [PDF](https://arxiv.org/pdf/2612.16303v1)

**作者:** Ivan Vykopal `[一作]` (Brno University of Technology), Marián Šimko `[通讯]` (Kempelen Institute of Intelligent Technologies)

**关键词:** `Computation and Language` `Retrieval` `Explainability and Interpretability` `Benchmark` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本研究通过大规模多语言LLM模拟（1000条对话）与六名专业事实核查员的实证研究相结合，对一款会话式事实核查助手进行系统评估，重点考察可信度过滤与重排序对证据质量与对话表现的影响。 创新点：
1) 首次将多语言LLM用户模拟与专业核查员评测相结合，提供可扩展且可复制的评估框架；
2) 将可信度过滤与重排序机制嵌入多轮对话流程，实现对不可信来源的自动剔除；
3) 引入多维度对话质量度量（可信度率、整体/可信度可支持性、反误信息计数）并使用LLM-as-judge进行自动化评审；
4) 在多语言环境下系统性评测，揭示不同语言之间性能差异。 技术方案：
- Retrieval → 过滤 → 摘要 → veracity prediction → 会话模块；
- 使用两款开源LLM（Kimi K2.5、GPT‑OSS）进行对话模拟与评审；
- LLM-as-judge（3个不同模型）对回复进行多维度打分；
- 自动化可支持性、可信度与反误信息评估工具。 数据集：
- MultiClaim（206k多语言已核查声明）作为事实核查数据库；
- 1000条多语言社交媒体帖子（55真、65不可验证、880假）作为评估集；
- 六名专业核查员完成的30条英文对话（每条3轮）作为专家评测集。 比较与性能：
- 对比无过滤、过滤+重排序两种设置；对比两款LLM模拟器；
- 指标：可信度率（CR）从0.77提升至0.85/0.87；整体可支持性略降（0.62→0.60）；反误信息几乎消失（0.29→0.01/0.00）；
- 在专家评测中可支持性与可信度保持与模拟相近，但发现三种失效模式（语境狭窄、对话漂移、不一致），模拟未捕捉；
- 多语言表现：英语最高，斯洛伐克最低。 局限性：
1) 模拟器无法完全复制专业核查员的批判性推理与深度提问；
2) 可信度过滤降低整体可支持性，导致不可验证案例上升；
3) 多语言性能差异显著，低资源语言效果不足；
4) 对话长度仅3轮，未覆盖真实工作中更长的迭代；
5) 专家样本有限、仅英文，统计显著性受限；
6) 评估指标（可信度标签、LLM-as-judge）存在偏差与不确定性；
7) 可信度标签依赖外部来源，需持续更新以避免系统性偏差；
8) 数据集时间截断与类别不平衡影响通用性。

---

## 16. Retaining Truth while Correcting Errors: Pareto-Frontier Communication Topologies for LLM-Based Multi-Agent Systems

**arXiv ID:** 2612.16188 | [PDF](https://arxiv.org/pdf/2612.16188v1)

**作者:** Qingquan Zhang `[一作]` (Southern University of Science and Technology), Bo Yuan `[通讯]` (Southern University of Science and Technology)

**关键词:** `Multiagent Systems` `Agentic AI` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Graph`

研究LLM基多智能体系统的通信拓扑对推理过程的影响，提出两种细粒度过程度量Truth Retention（TR）与Error Correction（EC），并将拓扑搜索转化为TR‑EC双目标优化，得到多样化的Pareto前沿DAG；随后在不同观察与计算预算下，设计了四种使用策略（Q‑selector、Vote、E‑selector、T‑ranker），显著提升最终答案准确率。 ①首次将过程级别的Truth Retention与Error Correction引入LLM多智能体系统；②将通信拓扑搜索建模为TR‑EC双目标问题，得到互补的Pareto前沿拓扑；③在同一拓扑集合上提供多种从无到全的使用范式，验证互补拓扑可理论上提升准确率。 使用DAG表示的通信拓扑；输出导向的边权重；进化算法SDE⁺‑MOEA进行TR‑EC双目标搜索；四种使用策略（基于查询路由、投票、执行状态、思维轨迹排序）；基于Qwen系列LLM和GPT小模型的推理框架。 12个推理数据集（共2999个BenchForm问题），按10%训练、90%测试划分。 与7个通用基线（Direct prompting、Self‑consistency、Independent majority、MALLM、DMAD、CDT‑star、CDT‑tree）以及2个拓扑设计基线（G‑Designer、EIB‑Learner）进行对比；在Qwen‑2B、Qwen‑8B、GPT‑5.4‑mini上，Pareto‑DAG策略分别取得≈66%、61%和≈88%的准确率，明显优于基线；T‑ranker在高计算预算下进一步提升。 ①需要先对拓扑进行进化搜索，搜索成本较高；②TR与EC仅衡量局部的前后关系，未捕捉更长序列的依赖；③实验仅覆盖12个推理数据集与三种LLM，缺乏对更大模型或其他任务的泛化验证；④对计算预算与准确率的系统化权衡分析仍有限。

---

## 17. A Consolidated Cost-Latency Decision Framework for LLM Deployments

**arXiv ID:** 2612.15495 | [PDF](https://arxiv.org/pdf/2612.15495v1)

**作者:** Vincent Guarnieri `[一作]` `[通讯]`, Vincent Guarnieri

**关键词:** `Performance` `Optimization` `Transformer` `Large Language Model`

提出一种统一的决策框架，将归一化的成本与分位数加权延迟合成单一的 DecisionScore，帮助团队在按需与预留推理容量之间做出可解释、可重复的选择。 创新点在于把成本与延迟这两大决策维度统一归一化，并通过可配置的权重层（成本-延迟、分位数权重、指标权重）整合，提供软优先级与硬 SLO 两种模式，揭示延迟偏好在成本平衡点之前就能改变选择。 使用多目标决策的加权和方法；成本归一化、延迟分位数归一化；可配置权重体系；并配合理论推导（break‑even）、敏感性分析和四个案例演示。 未使用公开数据集，所有示例均基于合成参数（成本、延迟百分位、预算等），不涉及真实部署数据。 通过计算 DecisionScore 对各方案进行比较；示例展示在不同权重与利用率下的决策边界；在案例中，延迟偏好可提前使预留容量优先，若成本溢价极高则仍落后；性能结果仅基于示例值，没有实际实验对比。 局限性包括：仅适用于离散的有限选项；线性加权可能不具备最优或最统计严谨的尾部处理；需要可观测或可估计的成本与延迟数据；未考虑可用性、质量等其他维度；缺乏真实部署验证。

---

## 18. POQitA: A Scalable Parallel Branch-and-Bound for SWAP-Optimal Qubit Mapping

**arXiv ID:** 2612.15860 | [PDF](https://arxiv.org/pdf/2612.15860v1)

**作者:** Jean-Philippe Valois `[一作]` (University of Lille), Nouredine Melab `[通讯]` (University of Lille)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization`

提出POQitA，一种针对SWAP-最小化量子位映射的精确分支限界（B&B）求解器，并实现从单核到256核的异步并行化； 创新点包括：1）专门设计的头尾双向下界估计与尾算子梯队（tail‑oracle ladder）相结合的高效剪枝；2）基于工作偷窃的接收者驱动并行架构，配合私有转置表和层次化尾算子构造；3）在保持完整性与可验证性的前提下实现超线性搜索加速； 使用的技术包括：B&B搜索、Zobrist哈希转置表、基于距离的头尾下界、尾算子梯队、工作偷窃调度、OpenMPI实现的进程间通信、并行层次化尾算子构造、动态终止检测与完整性核算； 数据集为48个实例，覆盖12个电路族，包含7–27量子位、15–96两量子比特门，分别在IBM 27‑节点Heavy‑Hex和Google 54‑节点Coupling Graph上求解； 与基准相比较：与启发式Mapper、基于SAT的CaDiCaL求解器以及Luteberget的B&B求解器对比，单核POQitA已在7200s内证实32个最优解，远超25个；16核提高到39，256核至41；在已求解实例上，POQitA的单核时间平均比SAT求解器快数倍，16/256核时能获得6–7倍甚至超线性(≈616×)的搜索加速，协调开销<1%； 局限性：1）尾算子梯队构造在256核时占比显著，限制整体端到端加速；2）对初始上界的依赖强，warm‑start较差时搜索效率下降；3）对部分大规模实例仍无法通过当前下界完全剪枝，需要更强的边界；4）并行仅限单节点，跨节点扩展仍需研究。

---

## 19. Age of Processed Information in Age-Threshold Edge/Cloud Offloading with Task Buffering: A Fredholm Integral Equation Approach

**arXiv ID:** 2612.16565 | [PDF](https://arxiv.org/pdf/2612.16565v1)

**作者:** Nail Akar `[一作]` (Bilkent University), Miklos Telek `[通讯]` (Budapest University of Technology and Economics)

**关键词:** `Performance` `Optimization`

在随机到达、单一覆盖式缓冲区的边缘/云计算卸载系统中研究基于API阈值的服务器选择策略，分析其年龄处理信息（API）的分布、均值和违约概率。 首次将Fredholm积分方程和Nyström数值方法引入年龄信息领域，以解决因缓冲任务等待导致的年龄与服务时间耦合问题，并通过多规程吸收马尔可夫链计算积分核，得到高精度解析结果。 核心技术包括：Fredholm积分方程、Nyström数值逼近（复合中点法）、多规程吸收马尔可夫链（MRAMC）、相位类型（PH）分布推广、以及通过IAMC构造的API周期分析。 未使用公开数据集，所有结果均基于仿真（10⁶个任务）和解析模型的参数化实验，示例参数涵盖指数与PH服务时间。 与无年龄感知的边缘仅、云仅和随机选择（RS）基准相比，阈值策略在满足同一预算下显著提升API均值与违约概率，实验表明阈值策略平均可比RS降低约30‑60%的API，且在中等负载下优势更突出。 局限性包括：仅考虑单一任务队列和非抢占式服务；仅适用于Poisson到达；未涵盖多服务器或并行服务导致的结果乱序；对阈值策略的单调性缺乏理论证明。

---

## 20. Film2World: Reconstructing Worlds from Edited Films through Semantic and Geometric Reasoning

**arXiv ID:** 2612.16144 | [PDF](https://arxiv.org/pdf/2612.16144v1)

**作者:** Yijiang Liu `[一作]` (Massachusetts Institute of Technology), Takehiko Nagakura `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Transformer` `Large Language Model` `Vision Language Model` `Simultaneous Localization and Mapping` `Video` `Point Cloud` `Mesh`

提出 Film2World 框架，利用语义推理与几何重建交互，构建影片的共享 3D 世界，包含场景几何、人类运动和相机轨迹。 创新点在于将可视化语言模型与多视图几何结合，借助对象身份和场景结构两条路径实现跨剪辑的联合重建，并在共享世界中反复修正相机与几何。 使用 GPT‑6 Astra 视觉语言模型、Pi3X 结构光重建、SAM3 分割、NLF 与 SMPL 人体模型、Vanishing Point 约束、视频 inpainting 生成补全、程序化场景渲染与对比等技术。 实验基于 11 部电影的剪辑片段，以及与实际拍摄地点对应的 3D 现场扫描（Open Heritage 3D 等）进行对比评估。 通过静态对象轮廓 IoU、深度一致性误差、跨剪辑一致性指标 g 以及与真实拍摄地点的空间对齐进行评估；结果显示平均 IoU 提升至 0.22，深度误差中位数从 33% 降至 5%，跨剪辑一致性 g≤0.1 的比例从 21% 提升至 62%。 局限性在于只能给出单一可能的空间解释，无法覆盖多种可能的视角；补全过程中几何与语义一致性难以平衡，缺乏对完整语义结构的显式指导。

---

## 21. Understanding Business Values and Challenges to Design an Innovative Agentic AI Solution in FinTech Data Governance

**arXiv ID:** 2612.16198 | [PDF](https://arxiv.org/pdf/2612.16198v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 22. Approximating optimal labelings for temporal connectivity in doubling and other graphs

**arXiv ID:** 2612.15766 | [PDF](https://arxiv.org/pdf/2612.15766v1)

**作者:** Alon Hovav `[一作]` `[通讯]`, Alon Hovav

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文研究了加权图上的最小年龄标签化（WMAL）和最小标签化（WML）问题，提出了在树、双倍维数图、循环图和海绵图（cactus graph）上的近似与最优算法。 创新点在于：①给出了一种 2-近似算法适用于树的 WMAL，并将其推广到双倍维数图和循环图的近似算法；②提出了“Δ-bounded 子树覆盖”概念，实现了在双倍维数图中多项式时间得到常数因子近似；③设计了针对循环图的最优解构造和对海绵图的 exact WML 算法，揭示了权重对最优解的影响。 主要技术包括：动态规划与贪心在树结构上的标签分配；子树覆盖与稠密网络构造；分层网（net）与双倍维数分析；图收缩（contraction）与可利用度（utilization）分析；以及组合论与最优性证明中的分割与归约。 本研究为纯理论工作，未使用任何实际数据集，全部结果基于图论与算法证明。 与之前工作相比，本文在树上实现 2-近似、在双倍维数图上取得常数因子近似、在循环图上得到常数因子近似，并在海绵图上给出全局最优解，证明了这些算法在对应图类上满足或接近最优性能。 限制与开放问题：①仅针对特定图类给出最优/近似解，尚未得到全图的多项式时间 WML 解法；②对于更一般的图类，如何构造有效的子图或覆盖仍是挑战；③在双倍维数图中常数因子近似的具体常数仍有改进空间。

---

## 23. Refit: Model- and Workload-Driven Reconfiguration of Cross-Vendor Clusters for Cost-Efficient LLM Serving

**arXiv ID:** 2612.15982 | [PDF](https://arxiv.org/pdf/2612.15982v1)

**作者:** Youhe Jiang `[一作]` (University of Cambridge), Eiko Yoneki `[通讯]` (University of Cambridge)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

开发了一个名为 Refine 的框架，针对跨厂商集群进行模型和工作负载驱动的重新配置，以提升大型语言模型服务的成本效益。 同时考虑加减加速器芯片与升级/降级互连链路两条投资路径，联合优化集群结构与模型部署，并采用单一成本模型与两级调度算法实现全局最优配置。 使用生命周期成本模型评估硬件投资，事件驱动模拟器结合屋脊模型和延迟带宽模型预测吞吐与延迟；在搜索中采用树搜索与优先级调整的两级调度算法，并通过 UCCL 实现跨厂商 KV 缓存传输。 在两款模型（70B 密集模型和 122B Mixture‑of‑Experts 模型）以及三种工作负载（GitHub Copilot 代码代理、OpenSWE 多轮会话、WritingPrompts 故事生成）上，评估其在两套现有跨厂商集群上的性能。 与 Helix、DistServe、Opt‑Deploy 等基线在相同预算和硬件条件下比较，Refine 在 12 个设置下平均提升 45%（最高 70%）的成本效益；单独仅调整芯片或链路的改进平均提升 12% 与 34%，并在不同预算与延迟要求下保持显著优势。 需要先行构建精确的成本与性能模型；搜索空间大导致求解时间较长；目前仅支持固定硬件/软件环境，且对多模型共享资源和长尾工作负载的动态调度仍未覆盖。

---

## 24. Fraud Detection in a Pharmaceutical Company Using a Multi-Source Machine-Learning Framework

**arXiv ID:** 2612.15535 | [PDF](https://arxiv.org/pdf/2612.15535v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 25. AudioMixdown: Specialize with Multi-Reward RL, Then Distill into One Video-to-Audio Generative Model

**arXiv ID:** 2612.16135 | [PDF](https://arxiv.org/pdf/2612.16135v1)

**作者:** Sichen Zhu `[一作]` (Georgia Institute of Technology), Andrea Fanelli `[通讯]` (Dolby Laboratories)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Reinforcement Learning` `Knowledge Distillation` `Diffusion model` `Mixture of Experts` `Ordinary Differential Equation` `Audio` `Video`

本文先在每个音频域上使用多奖励强化学习训练专属专家模型，然后通过路由式 on‑policy 迁移将这些专家蒸馏成一个统一的多域视频‑转‑音频生成模型。 创新点在于将专家化与分域训练、各自独立停止步、以及路由式 on‑policy 迁移相结合，有效解决不同域奖励冲突与训练量不一的问题，避免了单一联合 RL 的局限。 主要技术包括 DiffusionNFT 强化学习、路由式 on‑policy 迁移、确定性 ODE 采样器、仅在推理阶段使用的 CFG 指导，以及针对不同域的奖励模型组合。 实验使用 AudioX 预训练模型，并在 VisualSound、FineVideo、VGGSound、AudioSet、Qwen3‑Omni、VidAudio‑Bench 以及 V2M‑Bench 等数据集上进行训练与评估。 在 VidAudio‑Bench 与 V2M‑Bench 上与 AudioX、PrismAudio、ThinkSound、MMAudio 等基线模型对比，得到在音频质量、语义匹配、无不良内容等多项指标上均优于基线，且在某些领域甚至超过所有先前的 RL 训练模型。 局限性包括同步性能仍落后于专用同步模块；缺乏语音与歌唱域的专属专家，导致无法提升可懂度；迁移框架需要手工设定专家步骤与路由比例，未来仍需进一步自动化与泛化。

---

## 26. CET Shadow Stacks Demystified

**arXiv ID:** 2612.15916 | [PDF](https://arxiv.org/pdf/2612.15916v1)

**作者:** Anand Balaji `[一作]` (University of Texas Austin), Shravan Narayan `[通讯]` (University of Texas Austin)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Benchmark`

研究并实证了 x86 CET Shadow Stack 在操作系统、标准库、编译器以及用户空间应用（以 Firefox 为例）中的部署障碍与性能差异，并首次在浏览器完整基准测试中实现全功能 Shadow Stack 支持。 ①系统性梳理 Shadow Stack 的软硬件实现空间，揭示多方 veto 导致的部署碎片化；②通过微架构计数和反向工程比较 Intel 与 AMD 的实现差异，发现 Zen 4 存在 micro‑architectural bug；③在 Firefox 中改造 SpiderMonkey 的异常、JIT、调试器与 Wasm 栈切换，解决了与 Shadow Stack 冲突的关键路径。 使用 CET 指令集（SHSTK、SSP 等）、Linux/Windows 系统调用与 ABI（如 set_ssp、__store_ssp、__pop_ssp、__save_restore_ssp）、LLVM/Clang 编译器工具链、SPEC CPU2017 intspeed 基准、Speedometer 3.1 浏览器基准以及 CPU 性能计数器。 SPEC CPU2017 intspeed benchmark suite、Firefox Speedometer 3.1 benchmark、不同代 Intel（Alder Lake、Raptor Lake、Lunar Lake）和 AMD（Zen 3‑Zen 5）处理器。 采用同一基准在多代 CPU 上比较启用与未启用 Shadow Stack 的运行时间；Intel 上大多数基准 1–2% 甚至 <2% 的性能损耗，AMD 上 4–6%（有基准超过 10%）；Firefox 在 Lunar Lake 上约 3.1% 开销，在 Zen 5 上约 3.1%，低到可接受的水平。 缺乏统一的软件实现规范导致实现碎片化；OS 组件之间的 veto 机制阻碍默认启用；应用层（尤其是复杂 JIT、异常处理、调试器、Wasam 栈切换）需大幅改造；部分硬件实现（如 AMD Zen 4）存在性能不稳定或错误；目前实验主要聚焦 x86/Linux，Windows 与 ARM/RISC‑V 等平台的兼容性仍待验证。

---

## 27. Right Answer, Wrong Register: Evaluating Frontier LLMs on Code-Switched Moroccan Darija

**arXiv ID:** 2612.15506 | [PDF](https://arxiv.org/pdf/2612.15506v1)

**作者:** Rayane Taouaf `[一作]` `[通讯]` (École Polytechnique Fédérale de Lausanne), Rayane Taouaf (École Polytechnique Fédérale de Lausanne)

**关键词:** `Computation and Language` `Benchmark` `Transformer` `Large Language Model` `Text`

提出了一个60条样本、由母语者审阅的诊断基准，用来衡量大型语言模型在真实存在的法语‑达里贾代码切换场景下的鲁棒性，涵盖三种注册（法语‑达里贾混合、阿拉伯拉丁写法、阿拉伯文写法）和三类任务（事实问答、推理、指令执行）。 ①专注于现实中多注册代码切换的评测而非单一注册；②将注册不匹配视为独立的失败维度；③利用母语审阅生成的风格指南作为可复用的诊断资源；④采用LLM‑judge协议与人工spot‑check相结合的评估方法。 使用LLM‑judge协议（以Claude评判者）进行自动评分，并对结果进行人工spot‑check；评估了Gemini 3.1 Flash‑Lite与Claude Sonnet 5两大前沿模型；通过自建的评估工具与风格指南实现评测。 60条母语者审阅的代码切换达里贾样本，覆盖三注册三任务；与Atlas‑Chat现有单注册基准对比，专门构造混合输入。 对两模型在60条样本上的完整正确率、部分正确率（内容正确但注册错误）和错误率进行统计。Gemini完整正确58%、部分正确38%；Claude完整正确33%、部分正确60%。总体而言，Gemini表现更好，但两模型在注册忠实度方面均存在显著不足。 缺乏单注册对照基准或最小对照对，样本量小导致单元统计不稳健；LLM评判者与被测模型同一方可能带来偏差；仅评估两大模型，未包含专门的达里贾模型；评估只关注内容与注册，未细致考量达里贾语言质量。

---

## 28. PrimateBench: A Multi-Species Video Benchmark for Fine-Grained Primate Behavior Understanding

**arXiv ID:** 2612.16410 | [PDF](https://arxiv.org/pdf/2612.16410v1)

**作者:** Risa Shinoda `[一作]` (University of Tokyo), Yoichi Sato `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Object Tracking` `Classification` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Video` `Benchmark`

本文构建了一个跨七种灵长类动物的多标签行为数据集PrimateBench，并基于此设计了检测、跟踪、行为分类和时空行为检测四个基准任务； 创新点在于提供统一的多物种细粒度行为标注框架（39种行为、1.16M边界框、7,803段行为），以及对跨物种迁移和多物种联合训练的系统评估； 使用了现有的目标检测器（Faster R‑CNN、YOLO、DETR等）、多目标跟踪算法（SORT、ByteTrack、DeepSORT等）以及视频表征学习模型（MViTv2、VideoMAE、InternVideo2、PriVi等）进行多标签分类与时空行为检测； 使用了本研究自建的数据集PrimateBench，涵盖黑猩猩、猩猩、狒狒、金丝猴、獼猴、黑狐猴、慢狐猴共七种灵长类动物的近10小时视频； 通过与多种SOTA模型的对比，检测平均AP达到77–80%，跟踪平均HOTA约55–70%，细粒度行为分类平均mAP约30–55%；多物种联合训练相较单一物种可提升约5.6个百分点，证明跨物种学习能改善泛化； 局限性包括行为类别极度不均衡、部分物种（如慢狐猴）仍表现低下、模型在近距离互动与遮挡场景下易失效，且跨物种迁移仍受限于行为差异与数据量不足。

---

## 29. Visual State-Attention Stagnation for Detecting and Escaping VLA Failures

**arXiv ID:** 2612.16143 | [PDF](https://arxiv.org/pdf/2612.16143v1)

**作者:** Hyeonbeom Choi `[一作]` (Seoul National University), Jonghyun Choi `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Robotic Intelligence` `Anomaly Detection` `Transformer` `Vision-Language-Action Model` `Multimodality`

本文研究了视觉‑语言‑动作（VLA）模型在执行过程中因无效动作导致的循环停滞问题，提出一种训练无关的失效检测器以及基于视觉状态差分放大的无训练恢复方法。 创新点包括：1）提出视觉状态与动作相关注意力共同停滞（VSAS）作为失效信号；2）基于VSAS的累积报警检测器，可在单一次前向传播内检测失败；3）引入停滞门控的视觉状态放大（AVS），使得无训练的恢复能够在停滞循环中诱导注意力转移。 技术要点：使用视觉编码器输出的视觉状态与动作注意力权重；利用指数移动平均（EMA）与余弦/总变距衡量两信号变化；通过经验累积分布函数（ECDF）标准化；使用一阶累积和（CUSUM）与符合性校准阈值进行在线报警；视觉差分放大与停滞门控实现无训练的恢复。 使用的数据集包括：LIBERO-ID（原始任务）、LIBERO-Plus（带分级扰动的OOD版本）、RoboCasa365（Atomic‑Seen 子集）以及真实UR10e机器人实验。 对比方法涵盖单前向/多前向、训练基于与aux模型的失败检测和恢复基线。在AUROC、TPR@10%、TWA、SR等指标上，本文方法在ID、OOD和真实机器人上均优于或与训练基线持平，成功率提升约1.5‑2.1pp（ID）、约2.0pp（OOD）以及≈16.6pp（机器人）。 局限性包括：1）在强感知噪声场景下VSAS信号易被误判，导致误报；2）对极端环境或更复杂任务的泛化仍待验证；3）依赖视觉编码器对注意力的可解释性，若注意力分布失真可能影响检测与恢复效果。

---

## 30. GLAT-CN: Nationwide Validation of the Chinese Generative AI Literacy Assessment Test among Higher Education Students

**arXiv ID:** 2612.15551 | [PDF](https://arxiv.org/pdf/2612.15551v1)

**作者:** Lixiang Yan `[一作]` (Tsinghua University), Xibin Han `[通讯]` (Tsinghua University)

**通讯引用:** 1766 | [OpenAlex ID](https://openalex.org/A5100564749)

**关键词:** `Computers and Society`

在全国性、区域分层的高校学生样本中，验证了简体中文版本GLAT-CN，构建并评估了其作为客观测评工具的可行性。 创新之处在于首次将GLAT转译为中文并在大规模样本上验证其可靠性与公平性，证实其在性别、地区、学段、学科、AI课程暴露和院校类型等组间无实质性差异项功能（DIF）表现。 采用项目反应理论（IRT）中的2PL/3PL模型、确认性因素分析、DIF检验以及相关性分析等统计技术，对测评结构与项属性进行深入分析。 使用的数据集为312,329名来自271所高校的中国高校学生的GLAT-CN答题数据，具备全国代表性与区域平衡。 通过与学习应用广度、感知学习负担、使用经验等变量的相关性检验，以及课程暴露组间差异验证，展示了总分的高可靠性（KR‑20=.862，边际可靠性=.863），在中等能力区间信息最优，并与正式AI课程参与呈正向关系。 局限性包括仅测量知识与情景判断，未涵盖真实交互行为；为横断面研究，无法建立因果关系；对高分个体的判定还需进一步标准化与决策一致性检验。

---

## 31. BRepAssemblyLLM: Reasoning over BReps for Executable CAD Assembly

**arXiv ID:** 2612.16240 | [PDF](https://arxiv.org/pdf/2612.16240v1)

**作者:** Haopeng Sun `[一作]` (SenseTime Research and Tetras AI), Chen Qian `[通讯]` (SenseTime Research and Tetras AI)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Large Language Model` `Reinforcement Learning` `Mesh` `Graph` `Text`

针对CAD装配任务，提出了一个基于几何条件的大语言模型框架，能够直接从两份原生BRep中同时预测配合实体索引与相对刚性变换； 创新点在于：①首次将LLM与BRep几何特征结合，提出Topology‑Aware BRep Encoder；②三阶段训练策略（BRep–文本对齐、实体监督、CAD‑指导的GRPO）实现端到端的实体选择与姿态预测； 采用BRep Encoder（面与边采样+Transformer）、Topology‑Guided Face–Edge MHA、Qwen2.5‑VL‑3B LLM、LoRA与轻量化姿态头，并通过CAD kernel提供的接触/重叠奖励进行强化学习； 使用Fusion 360 Gallery装配基准数据集（包含8,251个装配、154,468个部件以及23,029个标注配合）进行训练与评测； 与JoinABLe等基线对比，取得89.61% 的 top‑1 连接准确率（相较于79.53%）以及0.0321 的平均Chamfer距离（相较于0.0580），表现明显优于现有方法； 局限性在于姿态参数化仅适用于具备明确轴线的实体，难以处理插入深度等冗余度高的自由度；多件装配时需进一步考虑与已放置部件的碰撞约束。

---

## 32. SEGPrompt: Structural Entropy Guided Graph Prompt Learning for Multi-Domain Pre-Training

**arXiv ID:** 2612.16182 | [PDF](https://arxiv.org/pdf/2612.16182v1)

**作者:** Xiang Chen `[一作]` (Yunnan University), Liang Duan `[通讯]` (Yunnan University)

**关键词:** `Machine Learning` `Domain Adaptation` `Representation Learning` `Graph Neural Network` `Prompt Engineering` `Contrastive Learning` `Graph`

提出了 SEGPrompt 框架，利用结构熵最小化得到的编码树作为紧凑的图提示载体，实现跨域知识迁移与鲁棒性提升； 创新点包括：①将结构熵最小化的编码树作为提示载体抑制结构冗余；②设计域特定与层级提示进行多域知识对齐；③在适配阶段采用自顶向下的细粒度节点提示细化；④通过理论分析证明可收紧目标域风险界限； 技术方法包括结构熵、编码树、图神经网络、图提示学习、信息对比损失、层级提示、条件网络以及泛化风险理论分析； 实验数据集涵盖八个基准图，包括学术域（Cora、CiteSeer、PubMed、Ogbn‑Arxiv）、电商域（Photo、Computers、Ogbn‑Products）和社交网络域（Reddit）； 与单域监督/自监督方法、单域预训练+提示方法以及多域预训练方法对比，在一/少样本节点和图分类任务上，SEGPrompt 在大多数目标图（尤其是 Reddit、Ogbn‑Arxiv、Ogbn‑Products）上取得最高准确率，同时显示出更优的鲁棒性与资源占用； 局限性包括：对极大图的编码树构造与适配效率仍有提升空间；在极端噪声或分布差异极大的场景下，鲁棒性可能受限；未来工作需扩展至时序图、超图等更复杂结构。

---

## 33. Comparing approaches to deep learning in Fortran

**arXiv ID:** 2612.16490 | [PDF](https://arxiv.org/pdf/2612.16490v1)

**作者:** Joseph G. Wallwork `[一作]` (University of Cambridge), Andrew E. Shao `[通讯]` (Hewlett Packard Enterprise)

**关键词:** `Machine Learning` `Computational Efficiency` `Review/Survey Paper`

比较了六个 Fortran 深度学习实现（FTorch、TorchFort、ENNUF、SmartSim、neural-fortran、Fiats）及其在模型推理、训练、加速器支持、接口方式等方面的差异，提出适用场景与使用建议。 系统化归纳了 Fortran 与深度学习结合的多种实现范式（纯 Fortran、C/Fortran 接口、Python 驱动、数据库中间件等），并为每种范式给出优缺点与典型使用场景，首次为 Fortran 科学计算者提供“方案对照表”。 利用 PyTorch/TensorFlow 训练、TorchScript、ONNX 等标准模型文件；通过 FTorch/TorchFort 的 C/Fortran 绑定、ENNUF 的 Python 代码生成、SmartSim 的 RedisAI 数据库、以及纯 Fortran 的神经网络层实现。 示例使用自定义的 SimpleNet（5 维线性网络）作为基准，未涉及大型公开数据集，主要关注模型推理功能与 API 兼容性。 对比方法包括：功能特性表、API 复杂度评估、加速器兼容性（CPU、NVIDIA、AMD、Intel、Apple）、数据驻留与零拷贝支持，以及对分布式并行（MPI、OpenCoarrays）和强化学习等高级功能的支持；性能表现主要体现在加速器支持广泛、零拷贝可用性以及训练与推理的灵活度。 限制包括：纯 Fortran 框架缺乏最新 DL 功能（如复杂网络结构、ONNX 支持）且依赖编译器实现；FTorch/TorchFort 受 PyTorch API 变更影响；SmartSim 需要额外数据库与 Python 驱动，学习曲线陡峭；ENNUF 仅支持推理且不支持在线训练；总体缺乏统一的跨平台性能基准与统一的可扩展性评估。

---

## 34. Superscript Sudoku: a browser-based tool for building numbered author and affiliation lists for multisite collaborative research

**arXiv ID:** 2612.15832 | [PDF](https://arxiv.org/pdf/2612.15832v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries`

---

## 35. SHEAR: Shaping Contact-Rich Assembly Policies with 1-DOF Compressive Force Feedback at Demonstration Time

**arXiv ID:** 2612.16675 | [PDF](https://arxiv.org/pdf/2612.16675v1)

**作者:** Junsheng Ding `[一作]` (University of Bremen), Michael Beetz `[通讯]` (University of Bremen)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Sequential`

设计并实现了SHEAR，一种在SpaceMouse上添加1-DOF压缩力反馈的低成本、可移动haptic装置，用来收集更具力反馈的演示，并通过两阶段Sim-to-Real的行为克隆方法改进高摩擦插接策略。 创新点：①以$50的1-DOF haptic knob实现对SpaceMouse的力反馈，形成kinesthetic闭环；②将进展控制与压缩力渲染合并在同一输入端，提升操作员对阻力的感知；③提出Stall Contact Ratio (SCR) 指标，用于量化插接过程中的停滞现象；④在演示收集阶段直接嵌入力反馈，从而显著提升后续策略的成功率。 使用技术包括：直接驱动BLDC电机的FOC控制实现高透明度力渲染；ROS 2与SimpleFOC集成实现数据同步；Soft Actor-Critic（SAC）用于模拟中的姿态泛化；行为克隆（BC）用于演示数据的离线微调；以及自定义的SCR计算和高摩擦peg‑hole插接实验。 数据集：IndustReal peg‑hole插接对象（9个，包含不同尺寸、几何形状和高摩擦包覆），以及5位操作者在SpaceMouse和SHEAR下各收集30条演示，共计150条演示数据用于BC微调。 比较方法：在KUKA iiwa上对三类策略（Sim‑RL、BC‑SM、BC‑SHEAR）进行20次试验，评估成功率、最大接触力和SCR。结果显示BC‑SHEAR在高摩擦条件下成功率约比BC‑SM高25%，SCR下降约40%，并在不同尺寸、摩擦、几何场景中保持一致优势。 限制：①仅渲染平移力，未包含转矩信息；②演示仅在单一位置收集，未覆盖全部空间；③仅通过离线BC进行微调，未探索在线或多任务学习；④验证范围仅限于peg‑hole插接，需进一步验证在其他力学强任务中的通用性。

---

## 36. Latent Attention Models: Self-Supervised Representation Learning for Geometry Foundation Models

**arXiv ID:** 2612.15965 | [PDF](https://arxiv.org/pdf/2612.15965v1)

**作者:** Zhengqing Wang `[一作]` (Wayve), Yasutaka Furukawa `[通讯]` (Wayve)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Pose Estimation` `Depth Estimation` `Optical Flow` `Autonomous Driving` `Transformer` `Contrastive Learning` `Video` `Time Series` `Point Cloud`

本文提出了 Latent Attention Models（LAM），一种自监督学习框架，通过将跨帧注意力映射编码到时空潜在标记中，从无标签视频中学习几何与运动相关的表示，并通过非对称潜在空间和无外观 KQ 注意力防止外观泄露。 核心创新在于使用时空潜在标记直接表示稠密场景动态（跨帧对应关系），并设计了两种新技术：非对称潜在空间和无外观 KQ 注意力，以确保潜在标记只携带几何对应信息而不携带外观细节。 技术方案包括：使用冻结的 DINOv2 编码器提取帧特征，构建交替注意力 transformer（自注意力+全局注意力）并采用 3D Rotary Position Embedding；前向动力学模型采用单层交叉注意力与卷积解码器；引入无外观 KQ 注意力和非对称潜在空间；在大规模无标签视频上进行自监督预训练，并在各种任务上使用统一的下游头。 预训练数据涵盖约 25,000 小时的无标签视频（Sekai、SpatialVID、EgoStandard、EgoPro、DROID、Something‑Something v2、YouTube 等）以及约 400 小时的 3D 数据集（Aria Digital Twin、BEDLAM、Dynamic Replica、EDEN、Kubric、Mid‑Air、MVS‑Synth、OmniWorld‑Game、PointOdyssey、ScanNet、SynthVerse、TartanAir、Virtual KITTI 2、WildRGB‑D 等）。下游评估则使用摄像头姿态、光流、视频深度、2D/3D 跟踪以及驾驶仿真（TartanAir、PointOdyssey、ScanNet、NAVSIM、WOD‑E2E 等）。 在与 DINOv2、VideoMAE、V‑JEPA 等自监督编码器的对照实验中，LAM 在 5 大几何运动任务上取得了 11/14 项排名第一、2 项排名第二的成绩；与监督几何基础模型对比，使用 444 倍更少的标注数据即可在 Sintel Final 光流任务上实现 29% 的误差降低，并在手腕摄像头姿态评估中超过 VGGT‑Ω；在端到端自动驾驶任务中，LAM 仅 540M 参数即可获得最高 RFS 与 PDMS 分数，优于 2B–8B VLM 及基于几何基础模型的规划器。 局限性在于前向动力学模型仅能从单一源帧重建目标帧，无法处理遮挡或长时程运动；此外，该框架仍需大量计算资源进行大规模预训练，且在多帧重建与长期预测方面需要进一步扩展。

---

## 37. What Is a Domain Theory Worth? Data Efficiency of Rule-Compiled Networks Trained by Abductive Local Credit

**arXiv ID:** 2612.16069 | [PDF](https://arxiv.org/pdf/2612.16069v1)

**作者:** Diego Armando Resendez Prado `[一作]` `[通讯]` (Independent Researcher), Diego Armando Resendez Prado (Independent Researcher)

**关键词:** `Artificial Intelligence` `Classification` `Tabular`

将专家手写规则编译成神经网络结构，并用基于符号修复的局部推理信用为隐藏单元设定目标，避免反向传播，从而在极少标注样本的条件下训练出高性能模型。 创新点：①把 AND/OR/m‑of‑n 规则直接编译为网络层和初始权重；②利用符号理论的局部修复逻辑为每个单元产生学习目标；③采用复杂数权重、元可塑性与结构可塑性实现两通道判定与置信度学习；④在固定训练预算下通过“训练预测不变”早停实现计算节约。 技术：规则编译（KBANN 变体）、基于 NEITHER 的推理修复（局部信用）、复杂数感知神经元、元可塑性/结构可塑性更新、一次性反馈权重初始化、早停与剪枝。 数据集：DNA promoter、splice junction、tic‑tic‑toe、MONK、UCI credit、道德推理（Moral Reasoner）、学生贷款等，均为小型命题式问题。 比较方法：与仅用数据训练的 MLP、梯度提升树、传统 KBANN、符号修复、规则蒸馏等对比；在 18 个预注册验证中，规则编译网络以 1.3–10 倍（中位数 5 倍）更少样本先达到 80/85/90% 准确率；与相同参数的 MLP 比较提升 3–27 分；局部信用在 splice 上比同网络的 backprop 提升 7.3 分；在低数据 MONK 条件下则 backprop 更优。 局限性：仅适用于小型、命题式规则；不支持大规模或关系型知识；训练步骤耗时不比 backprop 更低；对规则错误或缺失的修复有限；在规则不完整或样本量大时被传统模型超越；训练后规则可解释性下降；需要对规则进行人工审计。

---

## 38. Look Ahead, Speak Once: Latent Reasoning Distilled from Privileged Solver Plans for Long-Horizon Visual Puzzles

**arXiv ID:** 2612.15943 | [PDF](https://arxiv.org/pdf/2612.15943v1)

**作者:** Amirhossein Abaskohi `[一作]` (University of British Columbia), Vibhav Vineet `[通讯]` (Microsoft Research)

**关键词:** `Computation and Language` `Robotic Intelligence` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Reinforcement Learning` `Multimodality` `Image` `Text`

构建了一种在视觉语言代理中通过隐式潜在向量进行前瞻推理的方法，利用训练阶段的精确解算器将未来状态信息压缩到少量潜在向量，并在执行时强制行动通过这些潜在向量进行决策。 将完整的解算器推理过程蒸馏为多步潜在向量，并引入注意力瓶颈使动作必须依赖这些潜在向量，从而实现高效的10维潜在推理；同时结合跨步潜在记忆与强化学习提升隐式记忆和自我学习。 使用预训练的多模态语言模型（如 Qwen3‑VL‑4B）配合 LoRA 微调、潜在注意力掩码、奖励导向的 GRPO 强化学习以及训练阶段的偏置信息蒸馏。 在七类经典视觉谜题（Sokoban、滑块拼图、Lights Out、汉诺塔、迷宫以及两种仅在首屏完整显示的记忆型谜题）上进行训练与评估，使用随机种子生成的 1000–1099 序列为测试集。 与动作仅微调、写文本推理（文本世界模型）以及两种潜在基线（Coconut 与视觉特征潜在）在同一训练数据和模型基础上对比，结果显示 Privileged Latent Reasoning 在更难的测试集上提升约 10–12% 的成功率，并在记忆谜题上从 34% 提升至 72%；相比写文本推理需消耗 50 倍 token，潜在方法仅需 10 个潜在向量。 受限于需要可获取的精确解算器和游戏引擎，在非谜题或不具备完整状态信息的任务中难以直接应用；潜在维度和记忆容量有限，可能在更大规模或更复杂的环境下表现不佳；此外，训练时需要大量标注的解算器轨迹，增加数据准备成本。

---

## 39. Open-Ended Autonomous Model Research for Recommendation Systems

**arXiv ID:** 2612.16576 | [PDF](https://arxiv.org/pdf/2612.16576v1)

**作者:** Ziqi Chen `[一作]` (Google), Mohamed Hammad `[通讯]` (Google)

**关键词:** `Artificial Intelligence` `Recommendation System` `Transformer` `Large Language Model` `Agentic AI` `Tabular` `Sequential` `Benchmark`

设计并实现了一个三层（假设、创意、候选）结构的自主研究代理，专门用于推荐系统模型的迭代开发，通过批量并行训练与显式线索图跟踪实验进展，实现了从假设驱动的实验设计到模型优化的闭环流程。 创新点主要包括：
- 引入三层抽象层次，将宏观假设、具体创意与可执行候选分离，避免性能噪声直接驱动搜索；
- 采用四种结构化操作（Explore、Refine、Compose、Tune）在假设层面生成创意，形成可解释的线索图；
- 通过外部化的研究线索图（DAG）实现可追溯、可审计的实验记忆，保证代理在长周期研究中的无状态运行；
- 以批量同步执行为核心，最大化训练资源利用率，突破模型训练瓶颈。 技术手段包括：
- LLM 代理（Gemini 3.5 Flash）负责假设与创意生成；
- 结构化操作模块（Explore/Refine/Tune/Compose）负责生成创意；
- 编码子代理在沙盒中完成代码差分、编译与超参绑定；
- 统一的批量同步调度与线索图更新机制；
- 硬件使用 TPU v5e‑4，Google Antigravity 运行时框架。 使用的基准数据集有：
- KuaiRand‑1K 与 KuaiRand‑27K（分别为 1K 与 27K 用户的顺序检索任务）；
- KuaiRec（观看时长预测任务）；
- 以及在实际生产模型中的下游部署实验。 对比方法：
- 四个 LLM 基线（随机搜索、单步编辑、贪婪局部编辑、演化搜索）以及原始模型基线。
- 在 250 次实验预算内，本文代理在 KuaiRand‑1K 达到 2.949（比基线高 30%），KuaiRand‑27K 达到 1.918（比基线高 18.9%），KuaiRec 取得 2.226（仅次于最佳基线 2.534）。
- 交叉验证进一步验证了其在不同用户/交互分区的稳健性，表现出 12–18% 的性能提升，且与基线相比方差更低。 局限性：
- 由于假设测试基准模型随时间不断提升，难以在不同基线间统一评估假设有效性，导致路径依赖与增量效果难以解释；
- 线索图中假设与代码实现的归因可能不完全一致，导致自然语言解释与真实改动不完全对应；
- 虽然采用批量同步避免了训练瓶颈，但仍受限于单一数据集的测试集，可能出现过拟合风险；
- 目前探测覆盖的建模维度相对有限，若缺少对某些维度的主动假设，可能导致探索宽度不足。

---

## 40. GC-ECO: Breaking the Latency Wall in Large-Scale MoE Decoding

**arXiv ID:** 2612.16465 | [PDF](https://arxiv.org/pdf/2612.16465v1)

**作者:** Peng Chen `[一作]` (Zhejiang University), Shuiguang Deng `[通讯]` (Zhejiang University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

设计并实现了 GC-MoE+ 内核，解决 MoE 推理中的内存带宽、负载不平衡和关键路径空洞问题，显著降低单层解码延迟。 通过绿色上下文划分、推送-拉取两步路由、全-tile 在线规划和周期性复制放置，隐藏规划开销、避免额外权重读取，实现接近 HBM 带宽极限。 利用 CUDA Graph + Green Context、SM 划分、紧凑路由包、按完整 tile 分配、两步 push-then-pull、在线 tile 规划算法、异步复制更新以及 FP8 KV 缓存等技术。 以 DeepSeek-V4.1-Flash 与 GLM-5.3 两个大规模 MoE 语言模型的生产推理日志为基准，涵盖 EP8/EP16/EP32 以及不同 batch size 的实验。 在单层解码 latency、HBM 带宽利用率和吞吐率等指标上与 MegaMoE、GC-MoE、DeepEP 等可部署基线对比，GC-MoE+ 在所有 24 个设置下均快 11%–30%，接近 Exact MIP 方案，吞吐率提升约 11%–16%。 仍受限于输出合并瓶颈、极大批量或极高专家数时路由复杂度，以及对不同 GPU 架构的适配需要进一步调优。

---

## 41. GRAND: Reframing and Mitigating Domain Shift from a Role-and-Normality Perspective for Generalist Graph Anomaly Detection

**arXiv ID:** 2612.16458 | [PDF](https://arxiv.org/pdf/2612.16458v1)

**作者:** Haoran Dan `[一作]` (Xinjiang University), Yixin Liu `[通讯]` (Griffith University)

**关键词:** `Machine Learning` `Anomaly Detection` `Domain Adaptation` `Graph Neural Network` `Graph`

提出通用图异常检测框架 GRAND，通过实体角色先验和正态流形去偏、少样本校准，提升跨域泛化性能。 从实体角色与正态流形两维度重新定义跨域偏移，设计 ERIL、NMIL 两项无偏学习并实现无训练参数的少样本校准。 采用图神经网络、上下文多尺度嵌入、统计角色描述、K‑means 多原型正态建模、相关性约束与少样本原型平移技术。 训练集使用 PubMed、Flickr、Questions、YelpChi；测试集涵盖 Cora、CiteSeer、ACM、BlogCatalog、Facebook、Weibo、Reddit、Amazon 共八个真实图数据集。 与 17 种传统 GAD 方法和 4 种通用 GAD 方法对比，平均 AUROC 提升约 3–4% 甚至 10% 以上，在大多数数据集上排名第一或第二。 局限性包括仅处理静态无向图、需要少量标记正常样本、对动态图或异构图的适应能力不足，以及在极端结构/属性差异下仍可能受限。

---

## 42. RF-Keypoint: Continuous Density for Efficient Pose Estimation

**arXiv ID:** 2612.15952 | [PDF](https://arxiv.org/pdf/2612.15952v1)

**作者:** Isaac Robinson `[一作]` (Roboflow), Jiří Borovec `[通讯]` (Roboflow)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Image`

提出了一种基于 ViT 的无领域依赖、仅使用最大似然训练的高效关键点估计器，采用多模态高斯混合密度预测并配合混合长宽比批处理，实现了 COCO、COCO-WholeBody 及 AP-10K 的 state‑of‑the‑art 性能。 创新点在于：①完全去除人类预训练、额外姿态数据、解剖先验等域特定结构；②使用最大似然训练的多模态高斯混合密度来表达关键点位置与不确定性；③基于密度的模式搜索读取与 pose 评分；④混合长宽比裁剪与批处理消除裁剪失真并提升效率。 技术包括：纯 ViT 骨干（DINOv3 / Perception Encoder），线性头输出高斯混合参数，最大似然训练，Mean Shift 模式搜索，基于 OKS 核的期望相似度评分，混合长宽比裁剪与批处理，以及 TensorRT FP16 推理。 使用的数据集：COCO（人体 17 关键点）、COCO-WholeBody（133 关键点）和 AP-10K（54 种动物 17 关键点）。训练仅使用各自的数据集；COCO-WholeBody 模型在预训练时使用 COCO。 在 COCO、COCO-WholeBody 和 AP-10K 的验证/测试集上与 Sapiens、RTMPose、CIGPose、ViTPose++、PoseBH、ECPose 等方法对比，取得 AP 82.4/75.9/84.1，F1@mOKS 78.3 等指标，在相同或更低延迟下实现 Pareto 最优。 局限性包括：①仅对关键点位置建模为独立高斯混合，未建模姿态的联合分布；②对极端遮挡或小尺度物体的精度仍有限；③在非人体关键点迁移时仍需重新训练；④依赖大规模 ViT 预训练，若无类似预训练可能效果下降。

---

## 43. rwa-lens: Web Provenance and Reader Verification for Address Roles in Tokenized Real-World Asset Analytics

**arXiv ID:** 2612.15955 | [PDF](https://arxiv.org/pdf/2612.15955v1)

**作者:** Rischan Mafrur `[一作]` (Universiti Brunei Darussalam), Emre Atay Tümer `[通讯]` (Antalya Bilim University)

**关键词:** `Computational Engineering, Finance, and Science` `Tabular` `Time Series` `Text` `Finance Related`

分析并记录了 tokenized RWA 资产的发行方地址证据，评估其随时间变化的可靠性，并开发了 rwa-lens 可视化工具，使读者能够追踪并在浏览器中重新计算流动性指标。 提出了面向地址角色的 Web 证据记录框架，将来源、验证状态、有效期等信息纳入 PROV 模型，并通过实时和归档网页捕获实现可追溯、可重现的流动性计算。 使用 Web 抓取、Internet Archive CDX API、Memento 协议、JavaScript 浏览器端计算、Python 自动化脚本以及 PROV 数据模型。 rwa‑liquidity 面板（16 只 ERC‑20 代币、15 只测量资产）、对应的 15 个月份事件文件、27 个地址角色的证据记录、4 个发行方页面的归档版本及其 HTML 内容。 通过在浏览器中即时重算事件分类与量化指标，验证与原 panel 的一致性；重算耗时仅 10–26 ms，所有 15 只代币的结果与发布数据完全匹配，证明工具的准确性与性能。 仅覆盖单一分析管道、有限数量代币和发行方页面；归档证据缺失导致部分月份无法证明；只用字符串匹配，无法处理客户端渲染或不同格式地址；对探索标签的验证仅限页面标题；政策分析仅在 2026 年 8 月进行，无法反映其他月份的依赖程度。

---

## 44. Differentiable renewal networks for learning interpretable non-Markovian dynamics

**arXiv ID:** 2612.16195 | [PDF](https://arxiv.org/pdf/2612.16195v1)

**作者:** Aurelien Pelissier `[一作]` `[通讯]`, Aurelien Pelissier

**关键词:** `Machine Learning` `Explainability and Interpretability` `Ordinary Differential Equation` `Time Series` `Sequential` `Biomedical Data`

研究了如何从群体快照恢复非马尔可夫动态的等待时间律，并提出可微分的 Renewal 网络（DRN）来学习可解释的时序机制。 创新点包括揭示预测压缩与参数敏感性之间的差距，引入敏感性感知正向压缩（Pos‑Sens）和可微分时钟学习上下文依赖的等待时间分布，形成一种统一的可解释概率框架。 使用了可微分的 phase‑type/混合 Erlang 时钟、连续时间神经 ODE/状态空间模型、Laplace 与时间域求解器、Fisher 信息驱动的实验设计、以及正向压缩算法等技术。 实验涵盖细菌细胞周期（E. coli）、人类骨髓分化、睡眠阶段（Sleep‑EDF）、MOOC/StackOverflow/Helpdesk 交互网络、1978 年学校流感、金融事件等多种真实和模拟数据集。 与马尔可夫链、latent ODE、S4D、神经序列模型等基线比较，评估指标包括 KL 散度、负对数似然、Wasserstein 距离、Hazard RMSE 等。DRN 在多项任务中实现了更优的参数恢复、更低的 KL 与更高的早期退出精度，尤其在压缩时仍能保持敏感性，性能提升可达数倍。 局限性在于仍受结构不可辨识、未知入场时间、有限样本噪声的影响；对非比例率变化的处理有限；需要明确的网络结构与时钟族；在极度稀疏或高维场景下计算仍面临挑战。

---

## 45. Clustering Analysis for Error Detection in Named Entity Recognition Datasets

**arXiv ID:** 2612.15763 | [PDF](https://arxiv.org/pdf/2612.15763v1)

**作者:** Matthew Flynn `[一作]` (Brandeis University), Constantine Lignos `[通讯]` (Brandeis University)

**关键词:** `Computation and Language` `Classification` `Recognition` `Anomaly Detection` `Data-Centric Learning` `Representation Learning` `Text`

本文提出一种基于两阶段降维的句子嵌入聚类方法，利用轮廓系数自动检测NER数据集中的注释错误并给出修正建议。 创新点在于将主成分分析与UMAP相结合的两阶段降维流程，结合多种距离度量来生成实体类型聚类，并用轮廓系数量化异常提取，从而实现低成本、无监督的错误检测。 使用了Qwen3、KaLM、multilingual-e5、all-MiniLM等多种嵌入模型；主成分分析（PCA）、UMAP、轮廓系数评估；以及多种距离度量（Manhattan、Canberra、Bray-Curtis等）。 在英文CoNLL‑03测试集及其修正版本CoNLL#上进行实验，评估在原始数据中发现已修正错误、以及在已修正数据中定位新错误的效果。 通过网格搜索比较不同模型、降维参数与距离度量组合。结果显示：在识别已修正错误时，Qwen3‑Embedding‑4B在Top‑5/Top‑10中分别捕获5/7条；在识别新错误时，最小的all‑MiniLM‑L6‑v2在Top‑50中识别32条错误，显示在资源受限场景下依旧高效。 局限性包括降维过程带来的信息损失、实验仅在英语数据上验证、方法依赖嵌入模型的性能与偏见、以及对低资源语言的适用性尚未充分评估。

---

## 46. AssetWeave: Closing the Asset-to-Data Loop for Contact-Rich Robot Learning

**arXiv ID:** 2612.16464 | [PDF](https://arxiv.org/pdf/2612.16464v1)

**作者:** Zhifei Teng `[一作]` (Huazhong University of Science and Technology), Yiqun Li `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Data-Centric Learning`

本研究提出了AssetWeave框架，通过可配置的物理资产、TacForge多保真力触觉仿真以及WeaveLab自适应实验设计，形成资产-数据闭环，提升接触丰富机械学习的数据采集效率和模型泛化能力。 创新点包括：①将物理资产视为可调实验平台，实现机械载荷路径的可调式配置；②解耦接触物理与传感读取，构建多保真力触觉管道评估信息可恢复性；③利用特权环境模型与目标学习器的双模型反馈机制，在固定采样预算下主动选择最具教学与探索价值的实验。 核心技术包括：参数化资产与场景构建库、TacForge的接触模型与读取模型耦合、基于信息处理不等式的可恢复性评估、WeaveLab的双模型实验规划与分配策略。 使用的主要数据集为：①基于Gemini 4 Neon与Isaac Sim生成的交互场景与资产合成数据；②构造的600条力触觉交互样本（含多保真管道输出）；③门锁与弹性线索摆动任务的模拟与真实抓取实验数据。 在门锁开启、弹性绳摆动、以及多保真力触觉基准等实验中，WeaveLab在相同交互预算下显著提升了成功率、降低了模型误差（如门角误差从20.7°降至8.9°，轨迹误差从1.386 mm降至0.977 mm），并在离散样本场景下表现优于随机、清洗或无反馈采样。 局限性包括：目前验证主要集中在简化的场景与任务；特权模型与目标学习器的耦合对通用性与可扩展性尚未充分验证；硬件实验多聚焦于触觉基准，缺乏全流程闭环的实机评估。

---

## 47. Not All in One View: Bringing Evidence Together for Training-Free Chart and Table Question Answering

**arXiv ID:** 2612.15776 | [PDF](https://arxiv.org/pdf/2612.15776v1)

**作者:** Abrar Zahin Raihan `[一作]` (Bangladesh University of Engineering and Technology), Nazia Tasnim `[通讯]` (Boston University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Tabular` `Benchmark`

提出了一种训练无关的Component-wise Rank-1 Refinement（CR1R）算法，用于将多模态大语言模型的视觉重要性图拆分为连通组件并在每个组件上融合一阶低秩结构，随后挑选互补的裁剪窗口以提升对表格和图表细节的可视化访问。 创新点在于：①把视觉重要性图先做连通组件分解；②对每个组件做rank‑1（行列先验）融合，既保留原有响应，又加入结构化约束；③在不更新模型参数、无需外部解析器的情况下，通过组件裁剪得到互补视角，从而大幅提升下游问答准确率和证据对齐度。 主要技术包括梯度加权注意力/相对注意力/熵梯度生成重要性图，图像高通能量门控，Gaussian平滑+Otsu阈值+连通组件提取，非负矩阵一阶低秩逼近（PCA），几何混合，窗口选择与重叠过滤；在实验中还与 ViCrop、EGG、ZoomEye、FOCUS 等对齐。 使用十个公共图表/表格基准（ChartQA、ChartQAPro、CharXiv、RefChartQA、FinTabNetQA、VWTQ、HiTab、AIT-QA、InfoTabS、TabFact）以及 MME-RealWorld‑Lite 进行跨域验证。 与四种冻结的多模态大语言模型（Qwen2.5‑VL‑3B/7B、InternVL3.5‑8B、LLaVA‑1.5‑7B）比较：CR1R 在所有模型/域上均超过全图推理，并在表格域上比 EGG 提升最高 4.86%（≈8% 相对提升），在 InternVL 表格上提升 9.27%；在图表域提升 3–5%；在 MME‑RealWorld‑Lite 上提升 2.9–6.1%；同时实现 40–53% 的延迟下降和 10–15% 的视觉 token 省略。 局限性包括：性能高度依赖于输入的重要性图质量；行列先验在非规则布局（如多级标题或非矩形表格）下可能不合适；对极小或高度噪声的视觉细节仍可能被忽略；当前仅针对图表/表格，需进一步验证在更广泛视觉推理任务中的通用性。

---

## 48. Screenshot or Text Memory for GUI Agents? Public Benchmarks Almost Never Test When Pixels Matter

**arXiv ID:** 2612.16433 | [PDF](https://arxiv.org/pdf/2612.16433v1)

**作者:** Jiaxuan Luo `[一作]` (Johns Hopkins University), Fiona Gu `[通讯]` (Apple)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

系统地评估现有GUI代理基准是否真正检验像素记忆，并提出判定规则；构建对照实验以验证截图记忆在视觉信息上的优势； 提出“像素必要性规则”并通过静态审计与回放协议证明大多数公开基准几乎不测试像素记忆；构建了“配对不可恢复视觉/文本项”正向对照集合，以证实截图在视觉信息上的显著优势； 利用静态审计、单参考回放、完整回放、轨迹对照、文本提取（OCR）以及任务盲字幕等技术；对大型多模态模型（如GPT‑6.2‑astra、Claude Opus 5.5、GUI‑Owl‑1.5、UI‑Venus‑2、Qwen3‑VL‑8B/32B）进行评测； 审计了14个公开基准（共5,152个任务）以及MemU‑Bench、AndroTMem；构建了新的配对套件（共约216项）与两类真实照片（Amazon Berkeley Objects、Wikimedia Commons）； 与OCR、任务盲字幕、相邻屏幕等对照，发现截图在视觉项上平均提升约50–80分（相对于OCR）且在部分任务上超过前沿模型；在AndroTMem中，截图优势主要来自轨迹上下文； 受限于基准设计不完善导致像素记忆难以检验；轨迹上下文可能掩盖真实像素优势；样本集中视觉项比例较低，结果对更广泛的真实场景可能不完全适用。

---

## 49. OmniSG: Omni-modal Scene Graph Parser

**arXiv ID:** 2612.16466 | [PDF](https://arxiv.org/pdf/2612.16466v1)

**作者:** Yue Zhang `[一作]` (National University of Singapore), Shengqiong Wu `[通讯]` (University of Oxford)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Vision Language Model` `Prompt Engineering` `Large Language Model` `Image` `Video` `Point Cloud` `Mesh`

本文提出了 OmniSG，一种无训练、开词汇的场景图解析器，能够对图像、视频和 3D 场景进行节点优先的解析。 创新点在于：①将 VLM 用作多模态的节点发现和关系推断；②先进行实例定位（基于 SAM3 分割）再判断关系，解决单次生成时对象覆盖不全与定位不准的问题；③共享统一的图像核心，扩展到视频轨道和 3D 实例；④采用人工评判而非 Recall@K 评估开放词汇场景图。 技术核心包括：多模态 VLM（如 GPT‑4 / Claude）用于对象描述与关系推断；promptable 分割模型 SAM3 用于实例化掩码；多帧关联算法（Hungarian + SAM2.1）用于视频轨道；多视角渲染与 3D 点云融合用于 3D 场景；以及基于人类判断的评估流程。 使用的数据集有：VG150（图像）、PVSG（视频）、3DSSG 和 ScanNet++（3D 语义网格）以及对应的测试拆分。 与直接一次性 VLM 调用、Triple‑First 以及各类基准比较后，Node‑First（SAM3）在三种模态下都取得了最多的正确三元组（图像 865/470/464，视频 380/59，3D 55/1），但在关系精度上略低（约 65.96% vs 82.06%）。 主要限制包括：①关系精度低于单次生成，②对 3D 复原质量敏感，③人工评测规模有限，④模型输出波动较大（不同 VLM 调用可能产生不同节点）。

---

## 50. Reference Contamination in Time-Series Anomaly Detection: Lessons from a 28,700-Meter Water Utility Deployment

**arXiv ID:** 2612.16283 | [PDF](https://arxiv.org/pdf/2612.16283v1)

**作者:** Ebenezer Tarubinga `[一作]` (Gractor), Blessing James Siwonde `[通讯]` (Gractor)

**关键词:** `Machine Learning` `Anomaly Detection` `Recurrent Neural Network` `Transformer` `Time Series` `Tabular` `Benchmark`

本文研究在韩国安阳市对家庭水表的异常检测，重点评估参考污染（持续故障填满历史）对检测性能的影响，并提出基于持续夜间流量的排名方法。 创新点包括：①引入参考污染概念并量化其对预测器排序的逆转；②提出五步检查参考污染的实用流程；③将持续夜流排名与传统规则引擎结合，提高对长期漏水和新漏水的检测。 采用的技术包括：基于夜间流量阈值的规则、单一类别SVM、LSTM前向预测器、Transformer重构器、THEMIS+LOF、深度孤立森林等；并在LSTM共享骨干上训练个体线性头。 使用的数据集为：安阳市28,715台水表的每日累积读数，经过15天以上可判定天数的过滤；人工注入的六种新漏水与两种持续漏水实例；515条公开时间序列基准；以及1,123台被替换水表的更换记录。 通过AUROC、5%和0.5% FPR下的召回率进行比较，夜间流量规则在持续漏水上取得AUROC 0.956，召回81.4%；分类器在新漏水上取得AUROC 0.827，召回59.5%；相较于随机基线显著提升，且在公开基准中在最长时长区间获得最高AUROC。 局限性包括：缺乏现场验证的操作员标签，注入方法可能偏向小规模漏水；仅针对安阳市的季节与政策背景，参考窗口长度未在长周期下测试；且对不同电路和设备类型的泛化仍待评估。

---

## 51. Uncertainty as an Underconstrained Axis in Lossy Compression

**arXiv ID:** 2612.16217 | [PDF](https://arxiv.org/pdf/2612.16217v1)

**作者:** Enzo Tartaglione `[一作]` `[通讯]` (Télécom Paris), Enzo Tartaglione (Télécom Paris)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Segmentation` `Classification` `Convolutional Neural Network` `Auto Encoder` `Image` `Audio` `Text` `Multimodality`

本文研究了经典 Rate‑Distortion 理论中未约束的“预测不确定性”U，并构建 URD 框架，推导 Gaussian 源下的闭式 URD 曲面和双类对偶下界；通过在压缩编码器（Ballé2018、Cheng2020 等）中注入不同尺度、不同空间分布的噪声，验证 U 与下游任务（语义分割、实例分割、语音识别、文本生成等）性能的关系，提出空间-URD 功能 Φ_fg 用以预测噪声对任务的影响，并在多数据集、多模型上进行跨任务跨模态实验。 创新点：①首次将预测不确定性 U 明确为 RD 的未约束自由度并量化；②推导 Gaussian 源下的闭式 URD 表面及两类对偶下界，证明右臂极端性；③发现噪声空间分布对下游任务的显著影响，提出 Φ_fg 作为空间-URD 指标；④在多任务、多模态实验中证明 URD 轴普遍存在且可跨任务迁移。 技术：统计理论（Cauchy‑Schwarz、极值、线性回归逆论）用于推导 URD 曲面和下界；神经压缩编码器 Ballé2018、Cheng2020 的训练与评估；U^2‑Net 作为显著性掩码；对不同噪声尺度、空间分配进行实验；使用 Pearson 相关、Wilcoxon 检验、准确率评估 Φ_fg 的预测能力。 数据集：Pascal VOC 2012（语义分割）、Cityscapes（实例分割）、Kodak（图像压缩）、NYU Depth、LibriSpeech、Whisper、BLIP、CLIP、SAM2.1‑Hiera‑Tiny、Encodec、Whisper‑Encodec。 比较方法：在固定比特率下注入不同 U（尺度与空间分布），记录下游任务指标（mIoU、WER、ACC 等）；通过与无噪声基线、随机噪声分布对比，评估 U 对性能的负面影响；使用 Φ_fg 预测噪声空间分布对任务影响的顺序，准确率约 55%‑60%，显著高于随机。实验表明：U 对分割的 mIoU 影响最大，且空间分布（foreground‑only > uniform > background‑only）对应性能下降顺序；在语音识别和文本生成中，温度参数引起的 U 变化与错误率成正相关。 局限性：①仅在 Gaussian 源下给出闭式 URD 曲面，非 Gaussian、离散输出的下界仍开放；②Φ_fg 仅针对基于交叉熵的像素级分类任务，跨任务效果有限；③实验仅覆盖 Ballé2018/Cheng2020 编码器，未验证 Transformer、Diffusion 预训练编码器；④未在编码器侧引入随机性或自适应 U 的时序策略；⑤跨模态实验仅表明 URD 轴存在，未实现匹配‑U 的 per‑token 策略。

---

## 52. PicoVMs: Agent Environments as Deterministic State Machines

**arXiv ID:** 2612.16603 | [PDF](https://arxiv.org/pdf/2612.16603v1)

**作者:** Shawn Wanxiang Zhong `[一作]` (University of Wisconsin--Madison), Remzi H. Arpaci-Dusseau `[通讯]` (University of Wisconsin--Madison)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Agentic AI`

设计并实现了Picobox，一款为AI代理提供的极简虚拟机，专门用于运行轻量、可分支和可回放的临时Linux环境。 创新点在于三大原则：无设备接口、全自包含状态以及确定性执行，并在此基础上构建了可直接执行未修改容器镜像的完整系统。 技术包括：x86‑64清洁新型内核、deviceless hypercall接口、全内存状态管理、巨页感知内存回收、直接访问容器文件系统、单核协作调度与确定性时钟、可记录事件日志实现精确回放。 使用了六个主流代理基准：TUA‑Bench、AppWorld、OSWorld Apps、SWE‑Bench、Polyglot 以及 Terminal‑Bench 2，共1,067个任务。 与 Docker、gVisor、Kata Containers on Firecracker 等传统容器/微VM 对比，Picobox 0.55 ms 的冷启动、1.34× 的任务速度、可在32 GB内托管32k空闲环境、分支速度提升至314×，同时通过事件日志实现精确回放，重放时间可比起原始运行快至0.69×。 局限性包括：只能运行单核应用（多核并行支持受限）、对某些需要完整Linux功能（如内核模块、分布式训练）的任务失败率略高、以及对高并发 CPU 需求场景的可扩展性仍待验证。

---

## 53. TesserOn: Synchronized Multi-View Video Virtual Try-On from a Single Video

**arXiv ID:** 2612.16588 | [PDF](https://arxiv.org/pdf/2612.16588v1)

**作者:** Xiangyu Sai `[一作]` (South China University of Technology), Meysam Madadi `[通讯]` (Universitat de Barcelona)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video` `Image`

本文提出一种统一框架 TesserOn，实现单目视频和服装图像的同步多视角视频试衣。 创新点包括视图-时间画布将多视角生成转化为单一填充任务，NCS-PosMap 作为稠密身体表征，并通过结构化跨视角注意力实现视角对应；同时采用角色条件训练与噪声扰动上下文以实现时间与视角的递归展开。 技术实现基于预训练的 Diffusion Transformer（FLUX.1-Fill）和 LoRA 调优，结合自注意力、结构化跨视角注意力、区域加权流匹配（AWFM）以及噪声扰动上下文策略。 使用了 MV-Fashion（同步多摄像头时尚视频）和 ViViD（多视角视频数据集）进行训练与评估，亦在 MV-Fashion 的单镜头子集上测试单目视频试衣。 与两阶段基线（Eevee+MV-Adapter）以及 FitDiT+MV-Adapter 等方法对比，TesserOn 在 FVD、LPIPS、SSIM、PCK、Chamfer Distance 等指标上均显著提升，尤其在长序列和全 360° 视角生成上表现优异。 主要限制在于扩散采样导致推理成本随视频长度和视角数量增长，且实现上对显存与时间开销较大。

---

## 54. Near-Miss Detection Verification with Retrieval-Augmented Vision Language Models

**arXiv ID:** 2612.16462 | [PDF](https://arxiv.org/pdf/2612.16462v1)

**作者:** Soheil Keshavarz `[一作]` (University of Washington), Ban `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Anomaly Detection` `Retrieval` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Video` `Text` `Multimodality`

提出一种基于检索增强的、VLM驱动的近乎碰撞验证框架，结合专家预标注事件、相似案例检索和多模型集成，以减少人工审核量； 将检索与少样本提示相结合，让VLM在专家案例的指导下做决策，并通过人机混合集成将置信度低的案例上报专家，提升自动化比例； 使用多模态检索（视频、文本元数据、运动学指标）与三款通用VLM（Gemini‑3.5 Flash、Qwen3VL、InternVL3.5）及规则聚合器，采用少样本提示和多数投票策略实现自动判定； 基于华盛顿州MLK交叉口的300条冲突事件（200用于检索训练，100用于测试），每条包含15秒视频、事件元数据、SSM指标以及专家一致性标签； 检索增强后单模型F1从0.47提升至0.73，集成模型在7个示例下F1达0.83、召回率0.80，自动化处理率84%，相较于零样本和随机示例检索显著提高； 局限于单一交叉口数据、通用VLM缺乏安全领域专门训练、低帧率视频导致动态特征识别不足、集成投票规则过于简单，缺乏跨站点验证与更细粒度的模型多样性。

---

## 55. When Logits Lie: Attacking and Defending Federated LLM Distillation

**arXiv ID:** 2612.15974 | [PDF](https://arxiv.org/pdf/2612.15974v1)

**作者:** Sahar Ghoflsaz Ghinani `[一作]` (University of California), Elaheh Sadredini `[通讯]` (University of California)

**关键词:** `Cryptography and Security` `Federated Learning` `Adversarial Attack` `Knowledge Distillation` `Transformer` `Large Language Model` `Text`

本文针对异构联邦LLM蒸馏中的日志投毒攻击提出了新的攻击和防御方法； 创新点在于设计了在保持统计相似性的前提下，能精准诱导攻击者目标词的客户端日志投毒算法，以及结合余弦相似性筛选与LLM语义一致性验证的两阶段服务器防御方案； 采用了余弦相似度聚类、对数几率优化、LLM（LLaMA‑3‑8B‑Instruct）语义验证以及最小编辑距离的词表对齐； 使用了ARC‑E、ARC‑C、RTE、WIC四个多选/二分类推理数据集以及LLaMA‑2‑7B、OPT‑1.3B、GPT‑2‑XL、Sheared‑LLaMA‑1.3B、BLOOM‑1.1B等异构模型； 在FedMKT框架下对比未攻击、仅余弦屏蔽、完整两阶段防御三种配置，实验显示攻击可导致准确率从约74%降至66%，两阶段防御能恢复至≈74.5%，并显著降低训练损失； 局限包括较高的伪造率（约30%）、对语义验证prompt的敏感性、以及对更复杂聚合式蒸馏场景的适用性尚待验证。

---

## 56. SPINventory: A Dataset for Subpart Instance Segmentation

**arXiv ID:** 2612.15866 | [PDF](https://arxiv.org/pdf/2612.15866v1)

**作者:** Zhuoheng Li `[一作]` (University of Colorado Boulder), Danna Gurari `[通讯]` (University of Colorado Boulder)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Image` `Benchmark`

创建了SPIN数据集，提供自然图像中预定义子部件类别的全面实例分割标注，共111,468实例。 首次系统性地给定子部件类别提供每个实例的精确分割，并对26种模型进行大规模基准评测，揭示现有方法在子部件实例分割上的显著不足。 采用三阶段标注流程：自动实例提议、人工验证与纠正；评测使用mAP、F1、gIoU等指标，并尝试零样本、细化、交互提示、计数/定位等技术。 使用SPIN扩展的图像集（9,170张），包含171个子部件类别，构成111,468实例。 对比四类模型（开源词汇实例分割、对象分解、交互分割、无分割识别）显示，最优模型在子部件实例分割上的F1最高仅约46%/mAP18%，整体表现仍偏低。 主要局限在于模型难以区分同类子部件实例、对小尺寸/薄部件效果差，且仅在有大量标注或精确空间提示时才有显著提升。

---

## 57. SER-RS: Selection-Evidence Recycling for Randomized Smoothing

**arXiv ID:** 2612.15797 | [PDF](https://arxiv.org/pdf/2612.15797v1)

**作者:** Jong-Ik Park `[一作]` (Carnegie Mellon University), Carlee Joe-Wong `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Image` `Audio`

提出 SER-RS，一种在随机平滑（RS）中重用选择样本并实现早停的鲁棒性证书方法。 在保持错误率不超过 α 的同时，重用选择样本并使用任何时刻有效的证据实现了更少的前向传播。 利用随机平滑、e‑process、任何时刻有效证据、重用与调整因子、置信序列等统计技术。 在 CIFAR‑10、Speech Commands、ESC‑50 三个数据集上进行评估。 与固定预算、Restart、RS‑CS 等基线相比，在大多数设置下平均减少 0.2%–29.7% 的前向传播，准确率与 CP 相当。 仅在单一目标半径、假设无分布漂移、以及有限精度等场景下可应用，未讨论多目标或分布偏移。

---

## 58. Towards Trustworthy Change Captioning: A Semantic-Guided Framework for Hallucination Suppression in Remote Sensing Images

**arXiv ID:** 2612.16118 | [PDF](https://arxiv.org/pdf/2612.16118v1)

**作者:** Zhongxiang Xie `[一作]` (China Agricultural University), Jing Yao `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Image` `Text` `Benchmark`

提出 TrustCC 框架，针对遥感图像变化描述中的幻觉问题和方向感不足进行改进。 创新点在于：① 通过 RemoteCLIP 提取零样本语义先验并与视觉特征对齐；② 设计语义引导的非对称变化感知模块，将变化拆分为添加和移除流；③ 在解码器中引入视觉-语义融合门控以提升可信度；④ 将 CHAIR 评价指标迁移到 RSICC 任务。 使用的技术包括：Vision‑Language Foundation Model（RemoteCLIP）、交叉注意力语义对齐、非对称差分投影、动态视觉‑语义融合解码器，以及 CHAIR 评价。 实验数据集为 LEVIR‑CC（10,077 对，256×256）和 WHU‑CDC（7,434 对，256×256）两大遥感变化描述基准。 与 SOTA 方法相比，TrustCC 在 S_m^*、CIDEr‑D、BLEU‑4、METEOR、ROUGE‑L 等指标上取得领先，且在 CHAIR_i/CHAIR_s 评估中显著降低幻觉率（LEVIR‑CC 8.72%/7.26%，WHU‑CDC 10.87%/3.76%）。 局限性包括：① 语言风格相对保守，偏向事实性，导致 BLEU‑4 略低；② CHAIR 评价依赖于参考句子，可能把未在参考中出现的真实物体误判为幻觉；③ 计算成本（FLOPs 较高），尤其是视觉‑语义交互与非对称分解模块。

---

## 59. Graph-Aware Frequency Compensation in Ring-Oscillator Potts Machines

**arXiv ID:** 2612.15989 | [PDF](https://arxiv.org/pdf/2612.15989v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Emerging Technologies`

---

## 60. Module Map-Assisted Double Metric Learning for Graph Construction in Graph Neural Network-Based Particle Tracking

**arXiv ID:** 2612.15804 | [PDF](https://arxiv.org/pdf/2612.15804v1)

**作者:** Chikara Oe `[一作]` (Tohoku University), Paolo Calafiura `[通讯]` (Lawrence Berkeley National Laboratory)

**关键词:** `Machine Learning` `Graph Neural Network` `Graph` `Physics Related`

本文提出一种基于模块映射辅助的双度量学习方法，用于粒子追踪中的图构造，结合了模块映射的高效候选边生成和双度量学习的潜在空间过滤； 创新点在于引入了“潜在切割”(Latent Cut)边过滤机制，利用已学习的潜在空间距离筛选候选边，并将其与模块映射结合，从而在不牺牲构造效率的前提下降低图大小； 技术核心包括模块映射查表、双度量学习神经网络(MLP)、潜在空间距离过滤、FP16混合精度推理以及GPU加速的FRNN搜索； 使用的实验数据集为ColliderML的模拟pp碰撞数据，包含高亮度LHC条件下的tt̅事件以及Z→μμ/ee事件，pileup⟨μ⟩=200； 与传统模块映射和单纯双度量学习方法比较，模块映射辅助双度量学习在保持约99.5%的图构造效率的同时，将图大小减少约22%，总构造时间从106 ms降至约14 ms，且在p_T和η范围内均保持高效； 局限性包括目前仅在双重边选择上使用潜在切割，未扩展到三重边；需要进一步优化DML推理速度，探索更低精度量化；同时对不同物理过程的泛化能力仍有待更广泛验证。

---

## 61. SAHM: Semantic Arabic Hybrid Model for Optimized Query Expansion

**arXiv ID:** 2612.16540 | [PDF](https://arxiv.org/pdf/2612.16540v1)

**作者:** Azza Allahim `[一作]` (Jouf University), Abdessamad Imine `[通讯]` (Université de Lorraine)

**关键词:** `Artificial Intelligence` `Retrieval` `Optimization` `Transformer` `Text`

开发了一套名为SAHM的混合式阿拉伯语查询扩展框架，结合ARABERT提取关键词、机器翻译、DBpedia本体查询、阿拉伯WordNet与词向量扩展，并通过乌鸦搜索算法优化扩展词集合。 创新点包括：①仅对语义重要词进行扩展以抑制查询漂移；②三源扩展（英语本体、阿拉伯WordNet、词向量）实现语义覆盖；③采用上下文感知的乌鸦搜索优化器挑选最佳扩展词集。 采用技术包括：ARABERT微调、Meta NLLB神经机器翻译、SPARQL查询DBpedia、阿拉伯WordNet检索、FastText/Word2Vec词向量、余弦相似度与自适应阈值、乌鸦搜索算法优化。 使用的数据集有：AraQuery（40条阿拉伯查询及6条相关文档）用于评估；阿拉伯问答对数据集用于ARABERT训练；阿拉伯维基百科、新闻与书籍语料训练词向量；阿拉伯WordNet资源。 通过MAP、MAR、NDCG等指标与原始查询、未优化扩展、LLMs（ChatGPT、GPT‑4、Gemini、Llama、Claude 3.5 Sonnet）以及现有阿拉伯扩展方法、Okapi‑BM25、i‑Dataquest进行对比，SAHM在MAP 97.5%、MAR 93%、NDCG 99%上领先，并使Google搜索平均精度提升9.7个百分点。 局限性：对某些查询仍可能产生漂移；依赖英文DBpedia知识库，可能缺失阿拉伯语特有概念；计算成本相对较高；评测仅基于40条查询，未覆盖方言或古兰经式阿拉伯语。

---

## 62. Learning to Be Biased: Controlled Bias Specialization for Debiased Image Classification

**arXiv ID:** 2612.16263 | [PDF](https://arxiv.org/pdf/2612.16263v1)

**作者:** Divyaansh Mertia `[一作]` (Indian Institute of Technology Jodhpur), Pratik Mazumder `[通讯]` (Indian Institute of Technology Jodhpur)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Convolutional Neural Network` `Image`

提出 Bias Enforcement (BEN) 训练范式，在双模型偏差缓解框架中主动强化偏差模型，让其成为专门的 shortcut 专家，从而提升去偏模型的鲁棒性。 创新点：主动提升偏差模型的偏差专精度而非被动估计；引入相对偏差分数 (RBS) 动态加权；实现 plug‑and‑play 的模块化设计，显著提升多基线性能。 技术细节：双模型重加权框架、Generalized Cross Entropy 损失、RBS 加权、梯度加权类激活映射 (Grad‑CAM) 等；使用 ResNet‑18、MLP 等标准骨干网络。 实验数据集：Colored MNIST、Biased FFHQ、Dogs vs. Cats。 比较方法与性能：与 LfF、BiasEnsemble、HSSbD、MoDAD 等无先验偏差标注的现有方法对比；BEN 在所有数据集、不同偏差比例下均提升鲁棒性准确率，最高提升约 10%+，并保持在已较高基线的情况下仍能获得正向增益。 局限性：需要调节超参数 α；在已经非常优秀的基线上提升有限；仅在无偏差标签设定下有效，未在更大规模或多领域真实场景进行验证。

---

## 63. REUSE: REgrasping for USE in Task-Conditioned In-Hand Manipulation

**arXiv ID:** 2612.16579 | [PDF](https://arxiv.org/pdf/2612.16579v1)

**作者:** Wolin Liang `[一作]` (South China University of Technology), Zhanpeng Jin `[通讯]` (South China University of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Reinforcement Learning` `Large Language Model` `Multimodality`

本文研究任务条件下的手内再抓取（in‑hand regrasp），通过判断当前握持姿态是否符合指令并在必要时在手内重新定位工具。 创新点在于将判定与执行分离，先用视觉‑语言模型判断是否需要再抓取，再通过逆向链式强化学习教师和 VLA 端到端执行，显著提升工具使用成功率。 使用 PaliGemma+LoRA 视觉‑语言模型、PPO 强化学习教师、逆向链式奖励、FTP‑1 视觉‑语言‑动作 VLA，以及多模态输入（双视角图像、关节状态、触觉）来完成判定与动作。 数据集来自三种工具（钳锤、剪刀、铅笔）的仿真环境，包含 32,212 个下一子任务问答、97,000 条关联性/可及性问题，以及教师生成的抓取与使用轨迹。 与直接使用、始终再抓取以及 oracle 决策比较，判定+再抓取将钳锤使用成功率从约 50% 提升至 99.7%，铅笔从约 47% 提升至 89.7%；VLA 在单步执行时可达钳锤 97.0%、铅笔 75.9%，表明动作实现接近教师水平。 仅在仿真中验证，工具拾取与使用由教师完成，未实现真实机器人拾取；铅笔翻转动作仍不稳定，模型对场景理解不足；需扩展至完整任务链并进行真实环境测试。

---

## 64. When Can Pseudo Anomalies Replace Real Ones? The AnomSwap Benchmark for Visual Anomaly Detection and Localization

**arXiv ID:** 2612.16332 | [PDF](https://arxiv.org/pdf/2612.16332v1)

**作者:** Baizhi Wang `[一作]` (University Of Science And Technology Of China), Shaohua Kevin Zhou `[通讯]` (University Of Science And Technology Of China)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Convolutional Neural Network` `Image` `Biomedical Data` `Benchmark`

提出 AnomSwap 基准，利用固定样本预算将真实异常样本替换为多种伪异常生成方式，并在同一测试集上评估检测与定位性能差异。 创新点在于统一设计五种伪异常条件（程序合成、纹理转移、真实缺陷转移、仅掩码、黑色遮挡），系统量化真实异常对不同任务（检测与像素级定位）的价值，并深入探讨模型对异常示例的使用机制。 使用多种检测与分割模型（FCDD、DeSTSeg、NAGL、IDEAL、BGAD 等），结合图像级 AUROC、像素级 AP、AU-PRO 等指标，采用配对 Bootstrap 与 Holm 多重校正进行统计比较。 数据集涵盖工业检测与医学影像：MVTec AD、BTAD、VisA、MPDD、MTD、Severstal、KolektorSDD2、LiTS、LIDC‑IDRI、PolypGen 等。 通过在同一测试集上对真实与伪异常条件进行配对比较，发现多数情况下伪异常在检测与定位上无显著差异，但对定位的影响更为明显，且不同模型对替换的敏感度差异显著。 局限性包括仅针对二维图像与单帧评估，种子与样本数有限，缺乏跨帧/患者级验证，且对背景与位置变化的控制仍不够充分。

---

## 65. Model-Free OSP by Encoding Spectral Sensitivity and Modal Assurance Redundancy as a Quadratic Unconstrained Binary Optimisation Problem

**arXiv ID:** 2612.15519 | [PDF](https://arxiv.org/pdf/2612.15519v1)

**作者:** Pranjal Tamuly `[一作]` (University of Tuscia), Stefano Ubertini `[通讯]` (University of Tuscia)

**关键词:** `Machine Learning` `Optimization` `Time Series`

本文提出了一种完全基于实验振动记录的无模型最优传感器布置方法，将传感器选择问题表述为二次无约束二进制优化（QUBO）问题，并使用模拟退火（SA）求解。 创新点在于：①直接将光谱灵敏度和光谱冗余（SMAC）编码为QUBO矩阵，实现了对能量获取与信息冗余的统一优化；②通过swap式卡尔迪纳利约束实现了无惩罚项的精确传感器数控制；③可在非同步、移动式传感器采集中使用，仅依赖幅度谱，无需同相位多通道同步。 采用的技术包括Welch功率谱密度估计、FFT幅度谱归一化、Spectral Modal Assurance Criterion（SMAC）构造、QUBO矩阵组装以及基于swap的模拟退火搜索。 验证数据集包括三种案例：仿真平面Warren三角桁架、仿真三维剪切楼宇以及实验级的卡塔尔大学观众席（Qatar University Grandstand）振动数据。 与随机、贪婪（仅灵敏度或仅冗余）、EFI-PCA和FDD+EFI等传统方法相比，QUBO+SA在所有案例中都实现了最小的QUBO成本，并在可枚举的案例中达到全局最优；在更大搜索空间下也表现出显著优于贪婪和OMA方法的性能。 局限性包括：SMAC仅基于幅度谱，对相位信息缺失，可能在对称或频率相近的结构中低估信息互补性；对环境和操作条件变化的鲁棒性尚未完整建模；当候选传感器数极大时，经典SA仍可能面临计算瓶颈。

---

## 66. Normalization By Evaluation of Higher-Order Rows

**arXiv ID:** 2612.15867 | [PDF](https://arxiv.org/pdf/2612.15867v1)

**作者:** Alex Hubers `[一作]` (University of Iowa), J. Garrett Morris `[通讯]` (University of Iowa)

**关键词:** `Programming Languages`

提出了Rωμ行列类型理论，并给出了完整的类型等价判定算法。 创新点在于为高阶行类型提供了可计算的完整等价理论，并通过归一化求值（NbE）实现了类型归一化与等价判定的构造性证明。 采用了归一化求值（NbE）、Kripke 逻辑关系、Agda 交互式证明和行映射/补集运算等技术。 未使用任何外部数据集，所有工作均在理论与形式化证明层面完成。 方法是通过构造性的 NbE 归一化实现类型等价判定，利用 Agda 自动化证明实现可决性；在性能方面未给出实验数据，而是以可执行的证明与归一化算法实现为主。 局限性包括：仅在理论与 Agda 实现层面，没有实际编程语言或大规模数据集上的实验评测；实现只覆盖当前的行类型语义，扩展到更复杂的类型构造或更高阶运算时可能需要进一步工作。

---

## 67. HESTIA: Storage-Centric Algorithm-Hardware Co-Design for Efficient Query Processing on Homomorphically Encrypted Databases

**arXiv ID:** 2612.16627 | [PDF](https://arxiv.org/pdf/2612.16627v1)

**作者:** Mayank Kabra `[一作]`, Onur Mutlu `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Tabular` `Benchmark`

提出了一个面向同态加密数据库的存储层算法-硬件协同系统，支持在SSD内部执行精确的过滤-聚合查询，极大减少计算和I/O开销。 创新点在于：①使用固定宽度数字切分列并在查询时动态合并等值测试，既降低多重乘法深度又保持低存储开销；②设计了符合SSD功耗/热预算的单芯片加速器，直接在NAND闪存内部读取密文，避免外部I/O瓶颈；③通过预测成本模型实现运行时切换等值合并。 采用BFV/BGV同态加密方案、Paterson‑Stockmeyer多项式评估、RNS关键切换与模数切换、NAND闪存内部数据流与 SRAM 共享、以及热/功耗约束下的架构尺寸化。 在9个TPC‑H与TPC‑DS过滤‑聚合查询（共包含等值、范围、集合成员等多种谓词）上进行评估。 与最强的精确同态数据库软件（NSHEDB range‑aware）以及三类硬件加速器（Athena、FHENDI、FHEIns）对比，软件层性能比CPU快5.9×、GPU快5.8×；在SSD内部加速器上比GPU快152×，比最佳先前ASIC平均快1.5×，能耗下降23.6×。 局限包括：仅支持读多写少的分析型工作负载，无法处理连接、排序、top‑k等更复杂查询；更新操作需要重新加密列；需要特定的SSD硬件与热功耗配合。

---

## 68. HydraLTV: Heterogeneous Behavior-Conditioned Diffusion for Lifetime Value Prediction in Ride-Hailing Platforms

**arXiv ID:** 2612.16191 | [PDF](https://arxiv.org/pdf/2612.16191v1)

**作者:** Chenyu Lu `[一作]` (Hong Kong University of Science and Technology), Ningning Ding `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Recommendation System` `Graph Neural Network` `Diffusion model` `Tabular` `Time Series` `Sequential`

本文提出了一种基于异构行为条件扩散框架的多时段客户生命周期价值（LTV）预测方法，专门针对网约车平台的用户行为异质性与多时段耦合挑战。 创新点在于：①设计异构上下文编码器，将用户内部跨粒度行为与相似用户的交互信息融合成统一表示；②引入门控增量扩散头，将累计LTV拆解为非负增量并在扩散过程中建模跨时段依赖，实现单一模型联合预测多时段LTV且保证单调性。 核心技术包括图神经网络（用于异构上下文编码）、多头交叉注意力、门控多邻居聚合、门控增量扩散模型（Diffusion）、DDIM逆采样及标准化对数增量空间的训练策略。 使用了两套真实网约车数据集，分别覆盖不同城市的约100万用户，包含用户画像、RFM特征及最近30笔订单的行为序列，预测时段为14、30、60、90天。 与多种基线（XGBoost、ZILN、ExpLTV、HiLTV、ODMN、GRePO-LTV、USE-LTV）对比，本文模型在所有时段的NRMSE、NMAE和AUC上均获得最优或次优结果，平均相较最强基线NMAE下降约4.1%，AUC提升0.6%-3.2%。 局限性包括：①需预先构建离线邻居检索图，耗费存储和更新成本；②扩散模型在推理时需要多步采样，推理时间相对较长；③对极端稀有行为或极端高价值用户的预测仍可能存在偏差。

---

## 69. SAFE-GAD: Camouflage-Aware Graph Anomaly Detection with Spatial-Spectral Representation Learning and Frequency-Gated Scoring

**arXiv ID:** 2612.16459 | [PDF](https://arxiv.org/pdf/2612.16459v1)

**作者:** Enguang Zuo `[一作]` (Xinjiang University), Yixin Liu `[通讯]` (Griffith University)

**关键词:** `Machine Learning` `Anomaly Detection` `Representation Learning` `Graph Neural Network` `Contrastive Learning` `Graph` `Finance Related`

提出一种针对伪装式异常节点的图异常检测框架，能够在结构偏差下学习鲁棒表示并给出可靠异常分数。 创新点在于：1）利用空间-谱双视图的去偏学习，先通过高相似度边干预消除伪装诱导的结构偏差，再采用低频与高频双谱编码并配合对抗式对比与一致性约束实现去偏表征；2）引入跨频差异感知的频率门控评分机制，将低频语义与高频局部异质性差异动态融合，显式保留伪装异常的“跨频差异”。 技术包括：图拉普拉斯谱滤波（ChebNetII）实现双频编码；空间干预策略去除高相似度边；频率特定对比损失（全局与局部对比）与去偏一致性正则；频率门控网络与门控正则化实现自适应融合；二阶段训练。 使用九个真实世界图数据集，涵盖社交（Reddit, Weibo, Questions）、电商（Tolokers, Amazon, YelpChi）和金融（T-Finance, Elliptic, DGraph-Fin）领域。 与传统GNN基准（GCN, GIN, GAT等）及专门的异常检测方法（GAS, DCI, ConsisGAD, BWGNN, CARE-GNN, PC-GNN等）对比，在AUROC和AUPRC上取得显著提升，尤其在业务评论和金融欺诈数据上表现突出；在效率上保持中等运行时间；在高强度伪装实验中性能衰减不超过1.6%。 局限包括：对参数（如干预比例ρ、一致性权重λ）较为敏感，需手工调优；仅在静态图结构上验证，动态/异构图场景尚未深入探讨；对极大规模图的可扩展性仍有待进一步优化。

---

## 70. Learn, Then Edit: LLM-Agent Weight-Space Programming for Continual VLA Learning

**arXiv ID:** 2612.16706 | [PDF](https://arxiv.org/pdf/2612.16706v1)

**作者:** Zirui Li `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Agentic AI` `Sequential`

本文提出了一种先学习后编辑的持续学习框架 ALTER，用 LLM 代理在 LoRA 微调后直接编辑网络权重，从而在保持新任务学习的同时显著减少遗忘。 创新点在于：①首次将权重空间编程（WSP）应用于 VLA 机器人策略的持续学习；②设计了一种基于协方差加权最小二乘的闭式 ridge 程序，使得编辑保持 LoRA 的低秩结构；③让 LLM 代理在有限的模拟回放预算下自动搜索编辑强度。 使用技术包括 LoRA 低秩微调、LLM 代理（GPT‑6 Astra）与工具接口、闭式 ridge 编辑、输入统计（第二矩阵）收集、闭环实践回放、比特级可重现性验证。 使用数据集：π_0.5 基线策略 + LIBERO‑PRO 任务（空间交换 ss0、目标交换 gs1）以及多层次的旧任务分层。 与 LoRA、EWC、O‑LoRA、InfLoRA、KL 正则化、重放以及固定编辑（guard null‑space、RegMean、ALTER‑N、ALTER‑R）等方法比较，ALTER 在四个实验会话中将遗忘率降低 88–94%，旧任务成功率提升至 89–94%（相较 LoRA 的 26%），新任务成功率保持约 70%（LoRA 73%），整体性能显著优于训练时持续学习基线。 局限性包括：仅在仿真环境评估；依赖 LLM 代理和工具链，需人工设定工具与预算；对输入统计的依赖可能在分布漂移或多任务序列中失效；尚未验证在真实机器人硬件上的可迁移性与长序列任务的稳健性。

---

## 71. Improved Approximation Algorithms for Two Spanning Tree Problems

**arXiv ID:** 2612.16418 | [PDF](https://arxiv.org/pdf/2612.16418v1)

**作者:** Zhenrui Zhang `[一作]` (Hangzhou Dianzi University), An Zhang `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文提出了两个连通无向图中生成树问题——最大权内部顶点生成树（MWIST）和最大叶生成树（MLST）的确定性近似算法，分别实现了 7/10 和 (2/3+ε) 的近似比。 创新点在于将分数树度的非凸约束改写为可优化的凸函数，利用最大熵分布与稀疏支撑进行高效抽样，构造分数覆盖与循环修复机制，并通过条件期望实现全确定性，显著提升了已有 1/2 近似的效果。 主要技术包括：线性规划松弛与凸优化、最大熵分布与矩阵树定理、条件期望法、分数树覆盖与分枝/剪枝、稀疏支撑构造以及循环修复与分数度量。 论文未使用实验数据集，全部以理论证明为主。 与之前的 1/2 近似算法比较，MWIST 从 0.5 提升到 0.7，MLST 从 0.5/0.666 提升到 0.667+ε；所有结果均在多项式时间内得到保证。 主要局限在算法时间复杂度为 n^O(B)（B=10^18），常数极大，实际实现困难；同时方法高度依赖精细的理论证明，推广到更广泛场景可能受限。

---

## 72. When Does Tracking Error Matter in UMI? An Empirical Study of Pose Noise and Manipulation Performance

**arXiv ID:** 2612.16040 | [PDF](https://arxiv.org/pdf/2612.16040v1)

**作者:** Hong Li `[一作]` (Shanghai Jiao Tong University), Yong-Lu Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Pose Estimation` `Robotic Intelligence` `Diffusion model` `Reinforcement Learning` `Simultaneous Localization and Mapping` `Time Series` `Video`

评估多种姿态追踪器（如HTC VIVE Ultimate Tracker、Meta Quest 3S等）在机器人末端执行器和手持设备上的跟踪误差，并将误差量化为一套新的评价指标（ROE、PRCE、UMI-TRPE等），进一步通过噪声采样注入研究跟踪噪声对机器人策略学习和任务完成度的影响； ①首次系统性定义并量化多维姿态跟踪误差与机器人学习性能的关系；②提出多维跟踪误差指标，能够同时评估采集频率、延迟、绝对误差、相对误差、回归误差和相对姿态误差；③通过混合/两阶段训练方法证明少量干净数据能显著缓解高噪声带来的性能下降； 使用同步多传感器记录、evo工具包计算绝对/相对误差、帧率与延迟测量、统计分布建模、噪声采样注入、Diffusion Policy（用于仿真）和π_0.5（用于真实机器人）等技术； 使用Flexiv Rizon 4轨迹作为机器人参考，Holistic Fusion生成的伪参考轨迹；收集exUMI Meta Quest 3S的UMI演示、Flexiv Rizon 4的Teleoperation演示、RoboTwin仿真演示等多来源数据； 通过多指标对比（FPS、延迟、APE、RPE、ROE、PRCE、UMI-TRPE）评估跟踪器；随后在不同噪声水平下训练并测试策略，发现相对噪声≤4.5 mm/0.7°、绝对噪声≤17 mm/3°时任务成功率和进度下降<10%；混合/两阶段训练在高噪声（>δ_L6）时可将性能恢复至接近无噪声水平； 实验覆盖的任务和噪声范围有限；仅使用单一Tracker收集UMI数据；缺乏对预训练、专家训练等更深入的策略改进研究，且噪声建模与实际硬件差异可能影响泛化。

---

## 73. A Protocol-Based XAI Framework for 5G Intrusion Detection

**arXiv ID:** 2612.15844 | [PDF](https://arxiv.org/pdf/2612.15844v1)

**作者:** Laura Batista `[一作]` (Altice Labs), Simão Paredes `[通讯]` (Polytechnic University of Coimbra)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Explainability and Interpretability` `Tabular` `Time Series`

提出了基于协议专属背景集的树模型可解释框架，针对5G网络入侵检测给出可信解释。 创新点在于使用每种协议单独的背景集进行交叉干预式TreeSHAP，避免不同协议特征混淆，并同时评估三种问题表述（二分类、多分类、一对多）下的解释质量。 采用TreeSHAP（交叉干预模式）、随机森林、XGBoost、MLP等机器学习模型，配合特征工程和SHAP归因。 使用真实5G‑NIDD数据集，包含多种DoS攻击和端口扫描，约78万条流记录。 通过描述性准确性、稀疏度和稳定度三指标比较三种表述，结果显示删除最重要特征对F1降幅最大，所有模型的解释聚焦约70%的特征，稳定性最高的为多分类模型。 局限在于仅评估单一5G数据集和树/集成模型，未考虑更大规模或更复杂模型的解释扩展，且只探讨了协议层面背景集，未深入探讨特征交互影响。

---

## 74. Optimal Bounds for Differentially Private All-Pairs Shortest Paths

**arXiv ID:** 2612.16669 | [PDF](https://arxiv.org/pdf/2612.16669v1)

**作者:** Anders Aamand `[一作]` (Rice University), Lukas Retschmeier `[通讯]` (University of Copenhagen)

**关键词:** `Data Structures and Algorithms` `Safty and Privacy` `Optimization` `Graph`

提出了一种基于拉普拉斯噪声的不同ially私有合成图算法，能在所有点对最短路径上提供加法误差O(n/ε)且误差概率指数下降 首次实现了在最短路径问题上实现与下界相匹配的误差上界，且误差概率从O(1/n)提升为指数级小；同时给出了构造“路径见证子集”组合的组合学方法 利用Laplace噪声/指数分布的差分表达、概率集中与组合学论证、以及最短路径见证集合的构造与概率分析 无具体实验数据集，属于纯理论证明工作 与Sealfon 2016提出的O(nlog n/ε)误差方法相比，本方法误差上界降低为O(n/ε)，且误差概率从1‑O(1/n)提升为1‑e^{-Ω(n)} 仅适用于简单无向图且边权非负；若存在自环或多重边需额外预处理；算法仍未解决最短路径具体路径选择的私有选择问题

---

## 75. Development and internal validation of an XGBoost model for predicting depressive symptom severity using wearable data in RADAR-MDD

**arXiv ID:** 2612.16689 | [PDF](https://arxiv.org/pdf/2612.16689v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 76. FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation

**arXiv ID:** 2612.16214 | [PDF](https://arxiv.org/pdf/2612.16214v1)

**作者:** Yifei Liu `[一作]` (Xiaohongshu Inc), Weihang Chen `[通讯]` (Xiaohongshu Inc)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Text` `Benchmark`

提出一种将 LLM 代理探索与 GPU 执行解耦的分离式 RSI 系统，实现双向扩展； 创新点包括：①解耦 trunk 级宏规划与本地快照优化，消除中心化调度瓶颈；②前缀链式投机集成，提升 trunk 进化吞吐且保证单调性；③状态化 GPU 集群与亲和性批处理，最大化热引擎重用与占用率； 使用代理式搜索、声明式测试床租约、前缀链投机验证、状态感知 GPU 资源层和亲和批处理调度等技术； 在生产级 LLM 服务工作负载上评估，使用 BF16 Qwen3.8‑27B 模型，64 并发请求、固定输入输出长度； 与静态多代理 RSI、单代理原生执行和 SGLang 基准对比；在 64 GPU、128 代理条件下，验证吞吐提升 55×、GPU 使用率达 86%，目标吞吐比静态多代理 RSI 快 1.58×，SGLang 提升 35.9%； 局限性在于对 LLM 服务器引擎的高度依赖，需复杂的协调与状态管理，对极端异构硬件或非 LLM 工作负载的适应性有限，且投机集成的失败回退仍存在一定开销。

---

## 77. Verifiable Criteria Evaluation in Certificate Issuance: Design and Implementation with a zkVM

**arXiv ID:** 2612.16254 | [PDF](https://arxiv.org/pdf/2612.16254v1)

**作者:** Ryosuke Abe `[一作]` (Japan Advanced Institute of Science and Technology), Shigeya Suzuki `[通讯]` (Keio University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Tabular` `Finance Related`

本文设计并实现了一种在数字证书中嵌入零知识证明的方案，使验证方能够在不泄露私有证据的前提下，逐张证书验证发行方对可判定验证条件的评估结果。 创新点在于将发行方的验证流程拆解为可判定的“验证条件”，并通过 zkVM 和零知识证明将该条件评估的结果可验证化，同时不需要可信设置，显著降低验证方对发行方的信任。 使用的技术包括零知识虚拟机（Jolt）、零知识证明系统（BlindFold + Dory），可绑定/隐藏承诺，SD‑JWT 选择性披露，ECDSA（P‑256）签名以及 Rust 语言实现的可判定验证程序。 采用房地产抵押贷款预批的模拟数据集，包括收入凭证、债务凭证、就业凭证和信用报告凭证，构成典型的 1–5 个证据项的“典型配置”，用于实验和负面测试。 通过与普通 SD‑JWT、嵌入完整证据的原始方法进行对比，发现无证明版本仅增加 98 B 证书大小、0.02 ms 验证时间；带完整证明版本大小为 153–164 kB，验证时间为 166–182 ms；发证时间为 4.9–10.5 s，全部均在可接受范围内，且可证明版本显著提高了证书验证的可验证性。 局限性包括：只能验证确定性条件，无法检测证据完整性、证书生命周期等；证明大小较大且验证耗时高；零知识仅隐藏结果，仍可能泄露如证据发件人信息；验证方仍需对条件设计和对发行方的非确定性判断保持信任。

---

## 78. SwiftReboot: Fast LLM Inference Engine Restart through Fine-Grained Resource Reuse

**arXiv ID:** 2612.16000 | [PDF](https://arxiv.org/pdf/2612.16000v1)

**作者:** Rocky Wang `[一作]`, Junping Zhao `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

实现了一个分层驻留系统，通过将资源所有权与LLM服务引擎进程解耦，实现了在引擎重新配置时快速、细粒度地复用模型权重、KV缓存、CUDA图等资源，从而大幅加速引擎重启。 创新点在于：①将资源生命周期与引擎进程分离，允许资源在进程之间持久化；②引入三层驻留（状态、运行时、冷却重建缓存）和资源身份（布局、权重、容量）来精确判断哪些资源可复用、哪些需要修复或重建；③在启动前预热一个备用客户端，进一步降低重启时的主机端初始化开销。 主要技术包括：客户端–服务器架构；对CUDA/NCCL等GPU库进行符号层置换和虚拟化；基于虚拟内存管理实现可重用的KV池；为CUDA图、模块和通信器构建“manifest”并进行依赖校验；使用共享内存和Unix域套接字实现低延迟IPC；以及利用文件缓存和编译缓存的懒加载。 在实验中使用了 DeepSeek‑V4‑Flash（1M 上下文）和 Qwen3‑235B‑A22B（256K 上下文）两大稀疏MoE模型；在 n‑gram 专用实验中使用 MATH‑500 与 Spider 数据集；评测环境为 8‑GPU H100 系统，支持预取-解码（PD）分离部署。 与原生 SGLang、Anchor（权重/KV 复用）以及 Dynamo（GPU 内存服务+影子进程）等基线对比，实验显示在不同重配置场景下：最优情况下重启速度提升至 7.1–8.3×，对 SGLang 的加速可达 14.6–19.7×；首次 token 延迟（TTFT）比最强基线快 6.8–8.3×，比原生 SGLang 快 4–8×。 限制包括：需要对每个目标引擎（如 SGLang、vLLM）编写兼容 Hook，依赖引擎内部实现；在并行度切换（TP↔CP）时仍需重建 KV 缓存；当前仅支持已声明的配置变化，未知或组合变化可能导致不完整复用；以及对资源依赖检测的准确性要求较高，若检测失误需完整重建。

---

## 79. Marc: Compressing Residuals While Preserving Weighted Residual Energy

**arXiv ID:** 2612.16710 | [PDF](https://arxiv.org/pdf/2612.16710v1)

**作者:** Kai Hu `[一作]` (Beijing International Studies University), Hua Huang `[通讯]` (Chongqing University of Posts and Telecommunications)

**关键词:** `Machine Learning` `Optimization` `Text` `Image`

提出一种新的自适应优化器Marc，压缩梯度残差并保留完整的动量信息 通过对第二矩阵进行“common-decay”分解，只压缩预测误差残差，并使用可加平方增益保证残差能量可控 利用行列均值分解、加法可辨识的权重增益、梯度创新裁剪、单通道Triton核实现 在语言任务使用Pythia‑1B、550M/225M GPT预训练及Tiny‑ImageNet‑200/CIFAR‑100的ViT-S/16/4分类 与AdamW、Adam‑mini、Lion、Adafactor、Muon等对比，Marc在内存占用减半、优化步长2–2.5×更快、预训练 perplexity和零样本下游任务性能均与AdamW持平或更优 实验集中在1B参数规模，缺乏对更大规模（多亿参数）或极限学习率的评估，且对非均匀梯度分布的鲁棒性尚未充分探究

---

## 80. CUPA: Direct Uplift Learning with LLM Counterfactual Profiles for Advertiser Rebate Allocation

**arXiv ID:** 2612.16098 | [PDF](https://arxiv.org/pdf/2612.16098v1)

**作者:** Ke Chen `[一作]` (Jilin University), Xiaosong Han `[通讯]` (Jilin University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Transformer` `Large Language Model` `Time Series` `Tabular` `Sequential`

在广告平台上设计了一种基于LLM的提升学习框架，用于精准分配给广告主的预算提升奖励，直接预测激励后的采用概率与提升效应，提升了目标广告主的识别与分配效率。 核心创新在于：①采用μ1+τ直接分解结构，将提升效应作为显式学习目标；②通过LLM生成的配对情境响应档案构建“对比”提升标签；③利用双重稳健得分对LLM产生的标签进行事实校正，形成稠密、行为驱动的监督。 技术包括：Transformer编码器处理时间序列、数值与类别特征；LLM（如Qwen3-8B）进行情境推理生成潜在响应；双重稳健分数与一次性影响函数构造对比标签；交叉拟合的倾向估计；以及正则化的目标函数。 主要使用了京东广告平台的1,074,601条生产记录（包含预算提升推荐、激励标记、采用结果、行为序列等），并在IHDP半合成数据集上进行验证。 与10种传统元学习器、3种专用因果估计器、5种深度提升模型以及Rank-Learner等基线对比，实验表明在工业uplift排名指标AUUC、Qini和Uplift@10%上提升约70%-90%，在IHDP上实现PEHE最低、Spearman最高，且post‑incentive响应预测的校准和精度显著优于所有基线。 局限性包括：依赖大型LLM生成的对比标签，成本随模型规模成正比；对多水平激励、连续奖励及实时预算约束的扩展尚未实现；以及在极低采样或高度倾向偏差场景下，双重稳健校正可能受限。

---

## 81. No One-Size-Fits-All: Context-Shaped Neuronal Differentiation for Fully Spike-Driven LLM Conversion

**arXiv ID:** 2612.16361 | [PDF](https://arxiv.org/pdf/2612.16361v1)

**作者:** Sihang Guo `[一作]` (Peking University), Zhengyu Ma `[通讯]` (Peking University)

**关键词:** `Neural and Evolutionary Computing` `Knowledge Distillation` `Computational Efficiency` `Spiking Neural Network` `Transformer` `Large Language Model` `Text`

本文提出了一种离线转换框架CSND，将预训练的大语言模型（如Qwen3.5）转换为事件驱动的脉冲神经网络，并解决了传统转换方法中出现的“phenotype–context mismatch”问题。 创新点包括①基于输入分布和下游灵敏度的上下文分组（context‑wise grouping）以形成功能族；②上下文感知门控神经元（CAGN）实现空间 phenotype 分化；③BitWeave 神经元利用有限长度脉冲轨迹中的高阶共现实现时间 phenotype 分化；④电路感知的联合校准（circuit‑aware joint refinement）协调模块级误差。 技术上采用输入直方图+灵敏度探测进行实例聚类，构造 CAGN 与 BitWeave 结构，使用离线梯度优化（带硬脉冲、替代梯度）对每个族内子区间参数进行拟合，并在 Softmax、归一化等组合模块中进行联合微调；所有分配、边界与参数在推理前固定。 数据集方面，使用 Qwen3.5 系列（2B、4B、9B、27B）在十个零样本评估任务（PIQA、ARC‑E/C、OpenBookQA、WinoGrande、COPA、WSC273、RTE、HEAD‑QA、HellaSwag）以及 WikiText‑2、C4、PG‑19 的困惑度测试；对比实验还包含 OPT 2.7B‑30B 与 FAS、SpikeLLM、Global‑FS 等基线。 对比方法：在相同的预训练检查点下，CSND 在 T=8 的脉冲步长下与 Global‑FS（T=8/16）、FAS、SpikeLLM 进行公平比较。结果显示，CSND 在所有 40 组模型‑任务对上平均提升约0.98个百分点，且在 12 个 perplexity 评估中均优于 Global‑FS T=16，且与 ANN 的平均性能仅相差 0.12%；同时在延迟、显存与能耗上相较 Global‑FS T=16 提升 30–60% 的效率。 局限性包括：①离线转换过程耗时大（27B 模型需约55 GPU‑h，且主要时间用于捕获与联合校准）；②转换后参数固定，无法在推理阶段进行在线自适应；③仅在 Qwen3.5 与 OPT 上验证，尚未证明在更大规模或不同架构（如多模态模型）下的可迁移性；④对输入分布与下游灵敏度的估计误差可能影响分组与分配的最优性。

---

## 82. Generalized Range Avoidance, Collision Avoidance, and Reductions

**arXiv ID:** 2612.15900 | [PDF](https://arxiv.org/pdf/2612.15900v1)

**作者:** Jiatu Li `[一作]`, Tianqi Yang `[通讯]`

**关键词:** `Computational Complexity`

研究碰撞避免问题与范围避免问题的可归约性，并给出正向和负向结果。 首先给出从碰撞避免到范围避免的 FP^NP 归约；其次在标准密码学假设下证明任何多查询多项式时间归约都不可能；并构造高比率 t-源零误差分散器。 采用零误差分散器、t-源分散器、两源分散器、对偶哈希、损失性置换等技术。 本研究为理论性工作，未使用任何数据集。 通过理论分析比较不同归约的查询复杂度，证明在 L^Ω(1) 查询下不可行；正向归约实现 O(1) 查询。 仅在 κ=O(log n) 的范围内得到等价，且负向结果仅针对适度查询数，无法解决所有可能的 Turing 归约。

---

## 83. RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling

**arXiv ID:** 2612.15876 | [PDF](https://arxiv.org/pdf/2612.15876v1)

**作者:** Xiaoli Gao `[一作]` (Meta), Rong Jin `[通讯]` (Meta)

**关键词:** `Machine Learning` `Recommendation System` `Tabular`

提出RoLGaL框架，用于在持续训练中对CVR模型进行鲁棒化，以应对异构非平稳标签噪声。 创新点在于将标签扩散、时间防护线校正和多头辅助架构结合，构建只在辅助任务上使用的校正标签，同时保持主预测的校准且无推理延迟。 采用标签扩散（概率后验修正）、时间防护线校验、适应性标签调整以及多头共享底部的多任务学习实现。 使用Criteo Attribution数据集进行离线实验，并在实际广告系统的线上A/B测试验证。 相较于标签平滑和知识蒸馏，RoLGaL在Criteo上提升AUC约0.25%，在1%–5%噪声下分别提升0.31%–0.34%，线上测试实现0.23%的业务指标提升，且无额外推理开销。 局限性包括对防护线阈值和噪声方差的敏感性、对真实延迟归因噪声的建模不足以及在更大规模多任务场景下的复杂度。

---

## 84. Efficient Phishing Website Detection with Typed Decision Models

**arXiv ID:** 2612.16558 | [PDF](https://arxiv.org/pdf/2612.16558v1)

**作者:** Georg Goldenits `[一作]` (SBA Research gGmbH), Andreas Ekelhart `[通讯]` (University of Vienna)

**关键词:** `Cryptography and Security` `Classification` `Multimodality`

提出一种基于typed decision model的两阶段钓鱼网站检测框架，第一阶段通过回答12个指示问题过滤低风险页面，剩余页面送往更强的SVLM进行最终判断。 创新点在于将decision model的答案作为特征训练轻量级分类器实现低成本高精度预过滤，并提供无标签漂移检测与少量标签自适应机制。 技术手段包括typed decision models、indicator question集成、CatBoost/XGBoost轻量级分类器、二阶段级联、ECE/可靠性图校准以及Kolmogorov–Smirnov分布漂移检测。 使用的主要数据集为Putra（含URL、HTML、截图、文本摘要）和PhreshPhish（低钓鱼率、无截图），两者均已标注为钓鱼/非钓鱼。 通过与七款开源typed decision models、专有Jev以及多款SVLM（文本+截图）在F1、运行时和成本上进行对比；在Putra上两阶段级联实现F1≥0.97、运行时约6‑7倍缩减；在PhreshPhish上需重新训练分类器，F1可达0.95。 主要局限包括迁移性能下降（原阈值在新数据集导致漏检率显著上升）、需要少量标记样本进行重训练、极低钓鱼率下的精确度仍有限，以及对对抗性页面或不同问题表述的鲁棒性未做评估。

---

## 85. TFPP-LLM: Temporal-Frequency Poly-Scale Patching for LLM-Based Topology-Agnostic Mobile Traffic Forecasting

**arXiv ID:** 2612.16676 | [PDF](https://arxiv.org/pdf/2612.16676v1)

**作者:** Xintong Wang `[一作]` (Kanazawa University), Ruidong Li `[通讯]` (Kanazawa University)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Time Series`

提出 TFPP-LLM，一种拓扑无关的移动流量预测框架，通过多尺度时频多块拼接、混合注意力和预训练 GPT‑2 的嵌入映射实现端到端预测。 创新点在于：①构造匹配的多尺度时频块并通过位置编码保持同一局部窗口对应；②采用混合注意力将时序自注意与频率到时序交叉注意相结合；③利用原型化重编程注意力将数值表示映射至 LLM 嵌入空间；④设计面向通信领域的提示词，实现跨场景迁移。 核心技术包括：多尺度时频块拼接、Conv1D 编码、混合注意力与对齐损失、原型重编程注意力、冻结 GPT‑2 small、RevIN 归一化与提示词嵌入。 实验使用米兰城市通话记录 (Internet、SMS-in、SMS-out、Call-in、Call-out) 以及上海电信基站记录 (Access) 的网格聚合流量数据。 与 OFA、Time‑LLM、T3Time、FreqLLM、PatchTST、MPFormer、TimeXer、iTransformer、FACT、DLinear 等多种基线在六个场景、三种预测时长（144、288、720）下对比，TFPP‑LLM 在 11/12 个均方误差/平均绝对误差指标中排名第一，并在跨场景推理与容量预分配任务中显著降低成本与短缺比例。 局限性包括：对时频块尺寸与尺度的调参敏感；大尺度时频块易导致显存溢出；模型对 GPT‑2 small 的依赖可能限制迁移到更大或不同 LLM；缺乏事件信息或外部上下文的融合；以及在完全无拓扑信息的情况下对复杂网络动态的捕捉仍有限。

---

## 86. M-Claw: Synthesizing High-Quality Multilingual Instruction Data through Expert-Guided Multi-Agent Collaboration

**arXiv ID:** 2612.16525 | [PDF](https://arxiv.org/pdf/2612.16525v1)

**作者:** Yilun Liu `[一作]` (Huawei), Daimeng Wei `[通讯]` (Huawei)

**关键词:** `Computation and Language` `Data Synthesis` `Generation` `Transformer` `Large Language Model` `Agentic AI` `Text`

M-Claw 框架利用四个多代理（Planner、Generalizer、Optimizer、Quality Controller）协同生成高质量、多语言指令数据。 创新点在于引入双循环反馈机制：一循环修复样本缺陷，另一循环根据已采集任务的缺口动态规划新任务，实现样本质量与数据覆盖度的双重提升。 技术主要基于大语言模型（如 Qwen3.7‑Plus/GLM‑5.1）进行规划、生成、修订与审查，并结合专家制定的域层级、语言/翻译与本地化准则。 数据集为 175 条英语 seed 指令与文化参考，经过 M‑Claw 生成 27,000 条多语言示例，涵盖阿拉伯语、中文、英语、印尼语、马来语、俄语、西班牙语、塔加洛语、泰语等九种语言。 通过与人类策划数据（Aya）、机器翻译数据（Alpaca‑M、Dolly‑M）以及直接蒸馏基线（Direct）在自动与专家评价、域覆盖率、S‑AlpacaEval、S‑MT‑Bench、SAGE、NormAD 等四项基准上的对比，M‑Claw 在数据质量、域覆盖率以及所有下游任务中均取得最高分，尤其在对话与文化理解任务上提升显著。 局限性包括：仍可能产生错误（需人工最终审核）、依赖大型 LLM 与专家准则、对低资源语言与地域差异的覆盖有限、以及模型与语料的选择可能影响效果。

---

## 87. Construction of complex codebooks from linear codes

**arXiv ID:** 2612.16397 | [PDF](https://arxiv.org/pdf/2612.16397v1)

**作者:** Chenkun Xie `[一作]` (Chang'an University), Ziling Heng `[通讯]` (Chang'an University)

**关键词:** `Information Theory`

本文提出一种从$p$-ary线性码构造复杂码书的通用方法，并揭示线性码完整权重分布与构造得到的码书最大互相关之间的本质联系，进而得到若干新的渐近最优码书； 创新点包括：①将先前仅适用于二进制码的构造扩展到任意$p$-ary线性码；②利用完整权重分布直接推导码书的最大互相关；③得到比Griesmer界限更紧的线性码最小距离界限；④构造出多类新的渐近最优码书，且可重新生成已知码书，展示了构造的通用性； 主要技术手段包括：有限域的加减字符与多项式、Gauss周期、完整权重枚举、差集与Steiner系统的组合、以及对二次型多项式解集的字符求和； 本文不使用实验数据集，全部结果均为理论推导与证明； 通过与Welch和Levenshtein界限的比较，评估所构造码书的最大互相关大小；在多组参数下，所得到的$I_{max}/I_W$值均趋近于1，证明其渐近最优性，且部分码书在已知最佳码书的基础上进一步降低了互相关； 局限性包括：①需要完整权重分布已知或易求解的线性码，限制了构造的适用范围；②仅在理论层面给出，缺乏实验验证；③在某些参数区间下并不一定能达到理论界限，且对大$p$时的实际实现复杂度未作讨论；

---

## 88. A Trustworthy Fuzzy State-Space Framework for Explainable Data-Driven System Identification

**arXiv ID:** 2612.15570 | [PDF](https://arxiv.org/pdf/2612.15570v1)

**作者:** Ertuğrul Keçeci `[一作]` (Istanbul Technical University), Tufan Kumbasar `[通讯]` (Istanbul Technical University)

**通讯引用:** 3015 | [OpenAlex ID](https://openalex.org/A5010725194)

**关键词:** `Machine Learning` `Time Series` `Sequential` `Benchmark`

提出可解释模糊状态空间模型（xFSS），实现可靠的数据驱动系统辨识，并通过稳定性设计、注意力调度、统一的输出映射以及状态估计器，给出可解释且稳定的qLPV表示。 创新点包括：①后备空间（consequent-space）稳定性设计，使状态转移矩阵在任何操作点内都保持Schur稳定；②前置空间（antecedent-space）解耦并引入注意力调度，提升对耦合动态的建模能力；③全局可解释的输出映射与状态编码器，实现对不可观测系统的辨识；④通过参数化的模糊隶属函数和编码器一致性损失实现端到端高效学习。 使用的技术包括：模糊逻辑系统（FLS）、线性参数变化（LPV）状态空间框架、注意力机制、深度学习优化（Adam）、自定义MF参数化、梯度一致性正则化及多步预测损失。 实验数据集涵盖 MR Damper (MRD)、SI Engine (SIE)、Coupled Electric Drives (CED)、Cascaded Tanks (CCT) 等四大标注系统辨识基准；在不同状态维度（n_x=5/15等）下进行测试。 与 NODE、FODE、NSS、FSS 等传统与深度模型相比，xFSS（尤其是xFSS‑SA）在 RMSE 上取得最优或相近水平，同时训练成功率达到100%（失败计数为0），并保留了稳定性保证和规则级可解释性。 局限性主要是：①稳定性约束导致模型灵活性略低，预测精度可能略逊于最优无约束模型；②规则数量有限时可能不足以捕捉极其复杂或高维动力学；③目前不包含不确定性量化，未来仍需扩展以满足完全可信辨识。

---

## 89. CreSTAL: An In Silico Reinforcement Learning Environment for Targeted Materials Editing

**arXiv ID:** 2612.16035 | [PDF](https://arxiv.org/pdf/2612.16035v1)

**作者:** Jordan Madison `[一作]` (Georgia Institute of Technology), Vijay Ganesh `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Tabular` `Graph` `Benchmark`

本文构建了CreSTAL这一可训练的晶体编辑强化学习环境，并公开了超过两百六十万条计算编辑评估数据，用于训练和评估语言模型在材料属性优化中的编辑策略。 创新点在于将结构化编辑操作与可执行工具（合成检查、学习驱动的力学放松、属性预测）通过验证记录结合，形成可供强化学习使用的标量奖励；同时发布了丰富的候选评估数据集，为后续研究提供可复现的实验基础。 使用了大型语言模型（Qwen3-4B、Minitron-4B、Llama-3.2-3B、Phi-4-mini）、GRPO强化学习算法、低秩适配（LoRA）、MatDeepLearn属性预测器、以及基于验证记录的自定义奖励函数。 数据集为CreSTAL Material Modifications，包含7,676个起始晶体、2,614,404个候选编辑及其预测属性值，并提供原始、注释、精选编辑、历史SFT记录和对话格式。 通过对比SFT后RL阶段的目标击中率以及与CDVAE潜在优化、DiffCSP生成方法的对比，发现Qwen在RL后击中率从111提升至148，进一步通过奖励重设计可达157，Minitron也有提升；相对基线方法而言，LLM在连续编辑的成功率上具备竞争优势。 局限性包括：奖励设计仍基于经验，缺乏最优性验证；评估阈值（±0.05 eV）人为严格，未考虑预测误差；实验仅使用单一随机种子，未评估训练方差；公开的属性预测为模型估计，未经过实验物理验证。

---

## 90. Possible Words: Morphological Productivity of LLM Italian Neologisms

**arXiv ID:** 2612.15722 | [PDF](https://arxiv.org/pdf/2612.15722v1)

**作者:** Kaitlin Zahendra `[一作]` (University of Trento), Mattia Bressan `[通讯]` (University of Trento)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

评估LLM在意大利语反向字典任务中生成新词的形态学可生产性，并通过人工评估判断其可行性。 发现不同LLM模型生成的新词在可行性上存在显著差异，并与人类创造的新词的形态模式对比，提示创造性对可行性影响大于形态产出率。 采用Gemma 4 e4b和Gemini 2.5 Flash两大LLM进行自动生成，并结合人工生成与随机基线，使用反向字典任务的人工可行性评估。 使用Slengo.it人类意大利青年俚语语料库中筛选的1281条意大利本土派生新词，作为词义提示和对照语料。 通过一次性ANOVA及Tukey事后检验对四种词源的可行性评分进行比较，结果显示随机词最低，Gemini最高；不同形态模式之间无显著差异。 样本量有限、评价主观性高、未对生成词进行自动形态与语义一致性分析，限制了结论的普适性。

---

## 91. BOING: Optimizing Bayesian Optimization with Information Geometry

**arXiv ID:** 2612.15950 | [PDF](https://arxiv.org/pdf/2612.15950v1)

**作者:** Saksham Kiroriwal `[一作]` (Fraunhofer IOSB), Jürgen Beyerer `[通讯]` (Fraunhofer IOSB)

**关键词:** `Machine Learning` `Optimization`

提出了一种单步贝叶斯优化器 BOING，通过在预测分布的低维统计流形上搜索收获函数（AF），然后将最优预测更新投影回输入空间，从而在高维贝叶斯优化中显著加速 AF 的优化。 创新点在于：①将 AF 优化转移到预测分布的流形空间，利用 Fisher 信息几何构造可信的收敛约束；②使用一维单纯形搜索（grid）在流形上实现快速并行的局部最大化；③在一次迭代中就完成 AF 搜索，避免了传统梯度方法的多步迭代和顺序计算。 技术包括：高斯过程（GP）预测映射、Fisher 信息矩阵（FIM）拉回张量、伪逆映射、单纯形搜索、GPU 并行批量计算、基于RAASP的起点采样以及对不同约束（Fisher 与欧几里得）进行实验对比。 使用标准的贝叶斯优化基准函数（如 Branin、Hartmann 等）以及三种收获函数（LogEI、GIBBON、MES），每个实验从 20 点 Sobol 初始化，随后逐步评估。 与 Adam、L‑BFGS、FisherSAM、Uniform 随机搜索等迭代优化方法以及在同一计算预算下的单步版本进行对比。实验显示 BOING 在 AF 价值提升、全局搜索效率、以及在高维场景下的收敛速度方面与或优于传统方法；在 CPU/GPU 时间上比 L‑BFGS、Adam 快 1–2 个数量级。 主要限制包括：对局部单调性假设的依赖（在某些 AF 如 GIBBON、MES 上不严格成立）、对预测分布模型的光滑性要求（目前仅在 GP 下验证）、以及在极高维度（>100）时对起点选择与半径搜索的敏感性。

---

## 92. GoLoIR: A Global-to-Local Image Restoration Agent with Closed-Loop Mixture-of-Skills Evolution

**arXiv ID:** 2612.16716 | [PDF](https://arxiv.org/pdf/2612.16716v1)

**作者:** Qiyuan Guan `[一作]` (Nanjing University of Science and Technology), Jinshan Pan `[通讯]` (Nanjing University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Mixture of Experts` `Agentic AI` `Image` `Multimodality`

提出一种全局-局部相结合的图像修复代理GoLoIR，先对全局降解进行修复，再重新评估残留局部缺陷并仅在这些区域进行局部精修；通过混合技能演化机制动态组合与更新可重用的修复技能；构建闭环反馈体系使得修复状态指引工具调用，执行结果驱动技能进化。 （1）全局-局部两阶段修复流程，确保全局改进后再针对局部残缺进行定向修复；（2）混合技能演化（MoS）框架，构建图结构技能库，依据当前降解状态选择、组合技能并根据执行反馈持续更新技能及其关系；（3）闭环反馈将全局与局部修复结果用于技能演化，提升后续任务性能。 多模态大语言模型（如Qwen3‑VL、LLaVA）用于场景理解与降解感知；DepictQA和Grounding‑DINO用于全局/局部降解评估与对象定位；多种预训练工具（包括任务专用、扩散式、全能模型）用于具体修复操作；混合技能演化机制与图结构技能路由；区域级裁剪与柔性融合技术。 公开基准MiO100（16种降解组合）和FoundIR（6种真实复合降解）以及自收集的RealMixDeg（43张真实复杂降解图像）。 与十种一体化方法和四种基于代理方法进行定量对比，采用PSNR、SSIM、LPIPS、MUSIQ、NIQE、PaQ‑2‑PiQ等指标；在MiO100、FoundIR和RealMixDeg上均取得最高或第二高的多项指标，尤其在LPIPS、MUSIQ、NIQE等感知质量指标上显著领先；实验和可视化进一步展示全局‑局部流程及技能演化带来的细节恢复与色彩自然。 主要限制包括：整体运行时间仍较高（约340 s），局部定位与精修增加计算开销；技能库与演化策略依赖于经验收集与反馈，可能对稀有或新型降解的泛化有限；融合与拼接过程对边界处理仍有改进空间。

---

## 93. Reflexshield: force-estimated action blending for compliant humanoid control

**arXiv ID:** 2612.16264 | [PDF](https://arxiv.org/pdf/2612.16264v1)

**作者:** Cunwang Liu `[一作]`, Zhixiang Liu `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Safty and Privacy` `Mixture of Experts` `Time Series` `Sequential`

在冻结的行走策略上添加了安全层，实现对意外接触的即时柔顺。 提出了按关节动作权限混合的ReflexShield层，可在低身体悬挂和单臂拉力下提供瞬时合规性。 使用强化学习PPO训练安全策略，结合六步关节历史的力估计器以及多头输出进行动作权重混合。 在Unitree G1仿真环境和真实硬件上进行实验，使用来自物理模拟的力标签与真实传感器数据。 与无力信号、统一输出头等消融方案比较，实验表明ReflexShield能将下肢动作权限降低至0.25并在释放后0.42s恢复，单臂平行位移随命令合规度提升，整体性能优于对照。 局限性在于需额外训练力估计器，且在极端负载或多手交互场景下仍可能出现竞争导致恢复延迟。

---

## 94. BAE: Machine Translation Evaluation Beyond Semantic Adequacy

**arXiv ID:** 2612.15964 | [PDF](https://arxiv.org/pdf/2612.15964v1)

**作者:** Ching Wing Kwok `[一作]` (Fudan University), Chen Chen `[通讯]` (Fudan University)

**关键词:** `Computation and Language` `Benchmark` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文提出了 BeyondAdeEval，一种无参考且可解释的机器翻译质量评估框架，构建了分层的评价维度（核心正确性和超越语义充分性的四个维度），并基于此创建了 BAE-5 评价基准，随后训练了 BAE‑Series 系列模型，可为每个翻译给出 1‑5 的整体分数和依据层级评价标准的解释； 创新点包括：① 设计了覆盖核心准确性与更细粒度质量（如自然表达、风格精炼、体裁匹配、语调/正式度）的分层评价规则；② 用该规则构造了 Preference‑graded 训练数据，确保同源文本在不同质量层级之间可对齐；③ 在无参考条件下训练的评估器既能给出多维度评分，又能生成解释，显著提升高质量翻译的区分能力； 技术上采用了大语言模型 Qwen3.5 为基准，通过 LoRA 微调实现结构化评分输出，并使用 GRPO 强化学习进一步优化离散等级奖励；数据构造采用源文本+专业译文的层级改动生成 5 级翻译，随后通过教师模型生成基于评价规则的解释； 主要数据集为自制的英语‑汉语文学翻译基准 BAE‑5，包含 6,960 条训练样本和 505 条人类标注的测试候选；外部评估使用 T‑index（Human）和 MQM24 En‑De 两个独立的人类评测集； 在 BAE‑5 上，BAE‑4B 的 Spearman 相关系数为 0.802、MAE 为 0.566；BAE‑9B 在高质量层级区分（tier‑4 vs tier‑5）上达 61.4% 正确率，明显优于 Qwen3.5‑9B（42.6%）等基线；在 T‑index（Human）上，BAE‑9B 的 77.3% 对齐率超过原 T‑index 76.0%；在 MQM24 En‑De 上获得 72.2% 的 pairwise 准确率，优于 FiRE（70.7%）和 MetricX‑24‑XXL（67.4%）； 限制：目前训练和验证均聚焦于英语‑汉语文学翻译，使用人工控制的质量梯度而非自然 MT 输出，导致数据覆盖范围有限；未来需要扩展到更多语言对、领域和自然生成的 MT 产出，以验证方法的普适性。

---

## 95. LASER: Layered Assessment of Supply-Chain Exposure and Recovery for Critical Energy Systems

**arXiv ID:** 2612.15905 | [PDF](https://arxiv.org/pdf/2612.15905v1)

**作者:** S M Zia Ur Rashid `[一作]` (University of Tulsa), Vivek Kumar Singh `[通讯]` (National Laboratory of the Rockies)

**关键词:** `Cryptography and Security` `Tabular`

本文提出并验证了一种面向能源系统的层级供应链风险评估框架 LASER，用于对 IIoT-云堆栈中的资产进行优先级排序。 创新点在于将资产分层、构造六维风险尺度（影响、威胁压力、可用性、决策自主性、传播与弹性）与加权几何聚合相结合，并引入非补偿式覆盖和弹性折扣，使评估既具备层级定位又能区分恢复能力。 技术主要包括多属性价值理论、构造尺度标定、加权几何聚合、非补偿覆盖规则、弹性折扣和完整输入空间枚举的敏感性分析。 实验基于构造的标定尺度、五层案例资产和对 SolarWinds、Triton、Pipedream 三个已知攻击的后果回溯；未使用公开真实数据集，而是采用人工标定的资产属性和全空间枚举。 与 CVSS、FAIR 等传统工具对比时，LASER 能生成层级化的曝光层和恢复轴输出，案例评估显示约 27.8% 的配置在两轴之间产生不同的区间，说明方法在区分优先级方面具有一定分辨力；但没有定量的准确性或成本收益评估。 局限在于缺乏实测验证、评估者间一致性评估、对真实资产属性的依赖以及对弹性折扣的经验依据；且在尺度标定和阈值选择上仍需组织自定义。

---

## 96. A Lightweight Decoder-Guided Coupled Attention U-Net for Curvilinear Structure Segmentation

**arXiv ID:** 2612.16246 | [PDF](https://arxiv.org/pdf/2612.16246v1)

**作者:** Sidi Mohamed Sid'El Moctar `[一作]` (Université de Rennes), Hélène Bouvrais `[通讯]` (Université de Rennes)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Convolutional Neural Network` `Image` `Biomedical Data`

本文提出了一种轻量级的Decoder‑Guided Coupled Attention U‑Net（DGCA‑UNet），专门用于二维曲线结构的分割。 创新点在于通过解码器引导的空间注意力与空间权重耦合的通道注意力相结合，并在跳跃连接中加入零初始化的门控，既提升了细长结构的恢复，又保持模型极小的参数量。 技术上使用残差骨干、解码器引导的空间注意力、基于空间显著性加权的通道注意力以及轻量化的门控重校准，损失函数为加权二元交叉熵与Soft Dice的组合。 实验使用六个公开数据集：DRIVE、CHASE_DB1、STARE（视网膜血管）、CORN‑1（角膜神经纤维）、ARCADE（冠状动脉）以及MicReal_FluoMT（微管）等。 与多种轻量化与大型Transformer/State‑Space模型对比，DGCA‑UNet在Dice、clDice、AUC‑PR等指标上均取得或接近最优，同时参数仅0.245M，推理速度快，显著优于其他同类模型。 局限性主要在于仅评估2D图像、对标注质量敏感、对3D/体积曲线结构尚未验证，并且在某些数据集的连通性指标上仍略逊于特定轻量模型。

---

## 97. The Boundary Already Lies in Concepts: Concept-Matrix Learning for On-the-Fly Category Discovery

**arXiv ID:** 2612.15742 | [PDF](https://arxiv.org/pdf/2612.15742v1)

**作者:** Yilun Ai `[一作]` (University of Texas at Austin), Tingzhang Luo `[通讯]` (City University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Contrastive Learning` `Image`

提出一种基于视觉概念的在线类别发现框架CRAFT，利用概念矩阵来构建稳定、可解释的类别身份并实现即时类别分配与新类别创建。 创新点在于将哈希码替换为图像级视觉概念激活作为类别身份，并通过概念矩阵指导硬正负样本选取的对比学习，实现更稳健的类别分辨。 采用CLIP视觉编码器与线性概念瓶颈层进行概念预测，使用BCE进行概念归纳，随后在冻结瓶颈的条件下进行概念引导的对比学习，最后通过原型匹配实现在线推理。 在八个细粒度OCD基准上进行评估，包括CUB、Stanford Cars、Oxford‑IIIT Pets、Food‑101以及iNaturalist的Fungi、Arachnida、Animalia、Mollusca四个子集。 与SMILE、PHE、DiffGRE、AGE、TALON等现有哈希/生成/高斯方法对比，CRAFT在所有数据集上均取得最高的All、Old、New准确率，并在新类别识别方面显著优于对手。 局限在于对复杂类别仍可能产生碎片化，概念提取依赖大型视觉语言模型，且在极端遮挡或背景噪声下的鲁棒性仍需进一步提升。

---

## 98. Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models

**arXiv ID:** 2612.16437 | [PDF](https://arxiv.org/pdf/2612.16437v1)

**作者:** Yumo Fan `[一作]` (Westlake University), Zhenzhong Lan `[通讯]` (Westlake University)

**关键词:** `Computation and Language` `Generation` `Optimization` `Computational Efficiency` `Transformer` `Diffusion model` `Large Language Model` `Text` `Benchmark`

本文提出了一种无训练、无结构改动的并行解码策略——Suppress-Release Decoding (SRD)，通过动态抑制和释放远端位置的置信度来控制扩散式语言模型在开放式生成中的衰退。 创新点在于利用距离前沿（frontier）和解码进度（progress）两维度构造置信度重加权曲线：先抑制远端位置防止提前EOS导致截断，再随进度逐步释放，成功将衰退与预设生成长度解耦。 技术实现为在现有置信度阈值解码框架中插入抑制曲线 w(d) 与释放曲线 g₀(ρ)，并将其与原置信度相乘后重新阈值化，兼容任意置信度定义且不需要额外训练。 实验使用了四个开放式生成基准（IFEval、IFBench、MulDimIF、COLLIE）以及两款公开的扩散语言模型 LLaDA‑8B‑Instruct 和 Dream‑v0‑Instruct‑7B。 与全局解码、块解码、ρ‑EOS、AdaBlock 等传统与最新训练‑free 方法对比，SRD 在所有生成长度下保持最低衰退率，准确率不低于甚至优于基线，且在长长度时前向传播次数更少，显著提升效率与质量。 局限性包括对超参数（如 S、P、θ 等）的依赖、在采样或不同置信度度量下效果可能略逊、以及主要针对开放式生成，尚未完全解决所有重复或长度敏感问题。

---

## 99. Casual Exo2Ego: From Third-Person Recordings to First-Person Videos

**arXiv ID:** 2612.16424 | [PDF](https://arxiv.org/pdf/2612.16424v1)

**作者:** Meng-Li Shih `[一作]` (University of Washington), Brian Curless `[通讯]` (University of Washington)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Vision Language Model` `Video` `Image` `Mesh` `Text`

提出一种名为 Casual Exo2Ego 的框架，能够从单一的随意三角视角视频（包括移动摄像头）合成对应的第一人称视角视频。 创新点包括：①使用重建的场景几何、人体运动和摄像机线索来估计头部视角轨迹；②构造三种条件视频（投影RGB先验、身体渲染、网格渲染）以引导预训练的视频生成器；③在多种数据集上训练混合数据集，实现对静态与移动摄像头的统一处理。 技术实现基于 Pi3X 与 SAM-Body4D 的几何与人体重建，利用 Wonder 风格的 3D 网格渲染，以及冻结的 MiniMax‑H3 Ref2VA 模型配合 LoRA 适配器进行条件生成；还使用 Qwen3‑VL 作为文本上下文编码器。 训练与评估使用了六个数据集：Ego‑Exo4D、Nymeria、EgoHTR、H2O、ARCTIC 以及由 TRUMANS 生成的合成数据，共 5,728 对齐的 egocentric‑exo 片段。 与 EgoX、Vista4D、CrossView Warp 等基线进行对比，在 Ego‑Exo4D（新活动、新场景）和 Nymeria（新参与者）三个评估集上取得最高的 PSNR、SSIM、CLIP‑I，最低的 LPIPS 与 FVD，且在时序抖动与运动平滑度指标上与基线相当，显示出更高的画面和视频质量。 局限性包括：快速运动时生成图像可能出现模糊；在拥挤场景中投影 RGB 先验覆盖不足，导致人物视角生成受限；模型对极端快速动作的时序建模仍有提升空间。

---

## 100. Assessing the positional uncertainty of Ptolemy's Hispania: calibrated error ellipses

**arXiv ID:** 2612.16494 | [PDF](https://arxiv.org/pdf/2612.16494v1)

**作者:** Jesus M. Romera `[一作]` (University of Basque Country), Artzai Picon `[通讯]`

**关键词:** `Digital Libraries` `Tabular`

通过对98个可靠确认的罗马西班牙城镇坐标进行线性、二次和三次多项式变换，并结合留一法与空间块验证，构建并校准了Ptolemy坐标的误差椭圆和符合条件的68%与95%预测区域；随后将该方法推广到241个识别度较低的地点，并提供基于马氏距离的概率评分P，用于评估失踪城镇候选位置的匹配度。 创新点在于：①首次在西班牙范围内用留一法和空间块验证验证了线性变换的优越性；②对残差分布进行正态性与尾部检验，发现尾部厚度超正态，并通过一致性预测（conformal prediction）构建了满足覆盖率的多层次预测区域；③将预测区域与概率评分P整合为可直接用于考古识别的量化工具，并实现了开放浏览器计算器。 技术包括：多项式回归（OLS），留一法与10折交叉验证，空间块交叉验证，正态性与残差分布检验（Shapiro–Wilk、Henze–Zirkler、Mardia等），马氏距离与协方差矩阵估计，合成一致性预测（conformal prediction）和区域校准，Python+DVC管道实现自动化流程。 数据集为：Ptolemy《地理学》第二世纪的经纬度（Müller版），以及对应的现代WGS84坐标（Google Maps与Pleiades的校验），共98个确认城镇；随后扩展到241个不确定识别度的地点，使用公开的Graßhoff等人整理的机器可读目录。 与先前仅使用线性回归并假设二元正态误差的做法相比，该方法在留一法下平均误差为68.1 km，在空间块验证下为71.5 km，符合预期的68%和95%覆盖率（68%区约为1.58σ、95%区约为2.68σ），表明即便在更严格的空间验证下仍保持良好预测性能；同时发现二次或三次多项式并未带来显著改进。 局限性包括：控制样本仅98个，导致局部协方差估计不稳；预测区域仅在控制点覆盖的凸包内有效；残差存在显著厚尾，可能导致极端误差未被充分捕捉；一致性预测假设可交换性，在空间自相关较强的地区可能仍有偏差；未在全地图范围内验证，更大范围的模型尚待评估。

---

## 101. SAVER: Leveraging Successful Demonstrations for Anomaly Diagnosis and Factor-Guided VLA Execution Recovery

**arXiv ID:** 2612.16278 | [PDF](https://arxiv.org/pdf/2612.16278v1)

**作者:** Boxiang Wang `[一作]` (University of Science and Technology Beijing), Chao Yao `[通讯]` (University of Science and Technology Beijing)

**关键词:** `Robotics` `Anomaly Detection` `Robotic Intelligence` `Contrastive Learning` `Time Series` `Sequential` `Multimodality`

本文提出了 SAVER，一种仅利用成功执行经验的实时诊断与恢复框架，能够在 VLA 机器人操纵任务中自动检测并纠正感知/控制异常，保持任务进度。 创新点包括：①通过从成功轨迹构造伪不一致样本实现跨模态一致性学习；②引入校准的因子级（轨迹、姿态、手爪）异常评分，实现细粒度故障归因；③在恢复阶段使用因子条件检索机制，从成功经验中预测合适的局部恢复目标。 技术手段涵盖：伪不一致构造、联合一致性与边缘分布建模、功能 conformal 预测校准、注意力检索的因子条件恢复目标生成、约束感知下的局部运动规划。 实验使用的主要数据集为 LIBERO‑10、SimplerEnv 以及真实机器人（AgileX PiPER）上的抓放任务，共计 1,600 条闭环轨迹，其中 500 条用于训练、500 条用于校准、600 条用于评估。 与原始 VLA 政策及其他监测/恢复基线（RC‑NF、Rewind‑IL、Fail‑Detect、SAFE‑LSTM、STAC）比较，SAVER 在 LIBERO‑10 上实现 92.24% 的任务成功率（提升 6.78pp），平均执行时间 33.44 s（仅增 3.18 s）；ROC‑AUC 为 92.70%，相较于 RC‑NF 的 80.20% 提升 12.50pp。 局限性在于：①只针对可局部恢复的物理异常；复杂的高层次故障仍需重规划或额外示例学习；②依赖成功演示的多样性，若成功样本覆盖不足，异常检测与恢复效果可能受限。

---

## 102. Soft impedance learning in musculoskeletal simulation enables versatile knee exoskeleton control

**arXiv ID:** 2612.16077 | [PDF](https://arxiv.org/pdf/2612.16077v1)

**作者:** Ilseung Park `[一作]` (Carnegie Mellon University), Inseung Kang `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Knowledge Distillation` `Time Series` `Biomedical Data`

训练了一个基于肌肉骨骼模型的教师策略，通过对抗式运动先验引导，学习双侧膝关节阻尼与混合命令，并将其蒸馏为可实时运行的神经网络控制器，实现了在多种地形和速度下的可调膝关节助力。 创新点在于将对抗式运动先验与软阻尼控制结合，避免传统需要大量人体实验的助力调优，并通过低维命令（阻尼与混合）实现了硬件友好的传递与自适应。 采用了SCONE仿真环境、HyFydy物理引擎、强化学习、对抗式运动先验、软阻尼控制、行为克隆、TCN网络与TensorRT推理等技术。 使用了公开的下肢运动数据集（平地、斜坡、楼梯的走路轨迹）以及自行记录的人体走路视频用于运动先验；实验中还收集了9名受试者的传感器、力板和肌电数据。 与未装置或传统助力的对照相比，室内斜坡测试中正向膝关节工作减少29%，VM肌肉活动降低13%；室外测试中助力随速度和地形平滑调节，模拟与现场波形相关性平均≥0.8。 局限性包括仅使用二维平面模型、缺乏对临床人群或非周期运动（转弯、站立）的验证、未对代谢成本进行室外测量，以及模拟与真实生物力学存在差异。

---

## 103. When Gradient Agreement Misleads: Cross-Domain Transfer for Parameter-Efficient Adaptation of Grounding DINO

**arXiv ID:** 2612.16824 | [PDF](https://arxiv.org/pdf/2612.16824v1)

**作者:** Iliya Jafarizadeh `[一作]`, Sayeh Mirzaei `[通讯]` (University Of Tehran)

**关键词:** `Artificial Intelligence` `Domain Adaptation` `Transformer` `Vision Language Model` `Image`

研究在 Grounding DINO‑T 中使用冻结梯度的一致性（gradient agreement）来选择有限参数预算下的 LoRA adapter 放置位置，并与跨域迁移、梯度模范与固定架构策略进行比较。 提出了基于冻结梯度的同义词分量化方法（T‑Agree）和其归一化与投影对预算分配的影响分析，并展示了在全局预算下梯度一致性并不能直接决定最佳模块分配。 使用 LoRA 低秩适配器、冻结梯度投影、RMS 与 Frobenius 归一化、梯度范数控制、以及重放实验（replay）评估不同评分对掩码（mask）的影响。 实验数据集包括八个 ODinW 任务（Aquarium、Shellfish、ASL Letters、EgoHands 及其相关数据集）以及 COCO 子集作为通用词汇保留评估。 通过匹配种子、配对差分、95% 置信区间和源集重采样等方法比较四种策略；结果显示 Transfer 在目标 AP 上平均高 2.90 点，但在 COCO AP 保留上仅低 0.50 点；T‑Agree 的 AP 更低，Gradient Norm 接近 Transfer，且归一化方式对预算分配影响大于投影。 局限性包括：1）仅在冻结梯度下评估，未考虑训练过程中的梯度变化；2）归一化参数对不同模块的影响难以通用；3）实验仅覆盖少量任务与单一 seed ；4）未能独立验证跨模块容量重分配对性能的具体贡献。

---

## 104. CF-MoE: Decision-Aligned Credit Factorization for Mixture-of-Experts Agents

**arXiv ID:** 2612.16587 | [PDF](https://arxiv.org/pdf/2612.16587v1)

**作者:** Qiwei Zeng `[一作]` (Shanghai Jiao Tong University), Lei Bi `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Agentic AI` `Transformer` `Large Language Model` `Reinforcement Learning` `Mixture of Experts` `Text` `Benchmark`

本文提出一种CF-MoE框架，通过决策对齐的信用因子化来训练稀疏专家语言代理。 创新点在于把代理RL信用分解为专家选择的对比信用和行动生成的残差信用，并结合上下文路由与共享‑私有专家实现决策级别的优化。 所用技术包括Mixture‑of‑Experts、上下文路由、共享‑私有低秩更新、GiGPO优势估计、Clipped PPO、shrinkage估计等。 实验使用BFCL、WebShop、ALFWorld三大基准，配合Qwen3‑1.7B/4B/8B模型进行评估。 与匹配架构的PA‑MoE对比，CF‑MoE在全部九个预算组合上均提升3.7‑13.8个百分点，在480步长预算下亦有显著提升。 局限性包括需手工设计阶段描述器、信用估计仍受样本稀疏影响、以及对不同任务通用性的进一步验证不足等。

---

## 105. Descript: Creating and Composing Reusable Image-Based Palettes from Hand-Crafted Material

**arXiv ID:** 2612.16453 | [PDF](https://arxiv.org/pdf/2612.16453v1)

**作者:** Theo Jaunet `[一作]`, Romain Vuillemot `[通讯]` (Centrale Lyon)

**关键词:** `Human-Computer Interaction` `Image` `Tabular`

设计并实现了一个可重用图像标记调色板与符号组合的可视化作者环境，支持从手绘素材中提取、整理并绑定到多维数据。 将图像标记、调色板和锚点层级组成融入端到端的可编辑工作流，允许多条作者路径在数据驱动与手绘素材之间自由切换。 利用 Web 前端技术：OpenCV.js 进行 GrabCut 背景移除、D3.js 进行交互式渲染，并通过 JSON 结构存储调色板与符号信息。 使用 Dear Data 项目 Week 15、Week 26 数据集，以及 Iris、Titanic、Tips、Penguins 等公开数据集进行功能验证与用户评测。 通过两类任务（T1 目标复制、T1bis 扩展）和 T2 开放式创作收集完成时间与操作轨迹，平均完成时间约 8 分钟；在大数据集（Titanic）时渲染延迟约 1 秒，整体性能在单元可视化场景下可接受。 局限性包括仅支持单元可视化与基础布局（缺乏时间序列、空间填充等图表类型）；对不同来源图像（手绘与照片）的风格差异处理有限；界面复杂度高、学习曲线陡峭；未集成 AI 辅助采样/生成，且缺乏完整的版权与 Provenance 追溯机制。

---

## 106. Understanding Neural Network Reparameterization in Geophysical Inversion from an Optimization Perspective

**arXiv ID:** 2612.16121 | [PDF](https://arxiv.org/pdf/2612.16121v1)

**作者:** Anran Xu `[一作]` (University of British Columbia), Doug Schouten `[通讯]` (Ideon Technologies)

**关键词:** `Machine Learning` `Optimization` `Physics Related`

研究了TTL方法在地球物理反演中的隐式正则化效应，并系统探讨了学习率和位置编码对目标模型边界锐度与收敛速度的影响。 首次证明学习率通过双相学习和catapult效应能够调节模型边界锐度，并展示位置编码能平滑损失景观、加速收敛，从而将优化器隐式偏置与网络结构偏置在TTL中的作用结合起来。 采用基于MLP的Neural Field（NFs‑Inv）TTL框架，使用Adam优化器、不同学习率策略、基本/线性/高斯位置编码、NTK理论与损失景观可视化等技术进行实验。 使用三种合成数据集：三维Muon隧道成像、二维直流电阻率、二维地震层析，分别构造对应的测量数据（含或不含高斯噪声）。 通过与传统Tikhonov显式正则化反演在相同测量条件下的MSE、MAE、总变差和数据拟合误差进行对比，发现TTL方法在适当学习率和位置编码设置下能显著降低误差、提升边界锐度。 结果仅基于合成案例，缺乏现场真实数据验证；过度位置编码可能引入高频伪影；学习率和编码参数需经验调优，且不同地球物理方法对其适用性不同。

---

## 107. Compute buys capacity, not honesty: the time and requirements for raising alignment

**arXiv ID:** 2612.15899 | [PDF](https://arxiv.org/pdf/2612.15899v1)

**作者:** Janelle Knox-Hayes `[一作]` `[通讯]` (Massachusetts Institute of Technology), Janelle Knox-Hayes (Massachusetts Institute of Technology)

**关键词:** `Computers and Society` `Transformer` `Large Language Model` `Text` `Benchmark`

构建了基于MASK诚实度基准和Epoch AI训练算力档案的有效能力指数，研究大型语言模型在算力与诚实度/能力之间的关系，并探讨监管框架的局限性。 揭示算力提升显著提升准确度但不改善诚实度，表明规模与对齐方向无关；指出现行以算力为阈值的监管无法衡量真正的对齐，并提出需要以“辨别能力”作为监管目标。 使用线性回归拟合算力与准确度、诚实度的关系，计算有效能力为能力与诚实度的乘积，并利用Bootstrap估计不确定性。 利用MASK公开的1,500道评测问答（1,000公开+500隐藏）和Epoch AI的算力归档，共评估17个已公开算力数据的模型。 与传统的准确度基准对比，发现算力对准确度显著正相关（R²≈0.80），而对诚实度无显著影响；有效能力随算力提升仅增加约12.4点，远低于准确度提升。 研究受限于MASK仅评测诚实度的单一维度，未覆盖所有对齐维度；算力数据存在估计误差和缺失；模型样本量有限，且无法检验后续模型是否受MASK题目影响。

---

## 108. Darija Transformer: A From-Scratch Transformer Encoder for Algerian Dialect Sentiment Classification

**arXiv ID:** 2612.15576 | [PDF](https://arxiv.org/pdf/2612.15576v1)

**作者:** Lotfi Djebbar `[一作]` `[通讯]` (Ecole Nationale Polytechnique), Lotfi Djebbar (Ecole Nationale Polytechnique)

**关键词:** `Computation and Language` `Classification` `Transformer` `Supervised Fine-Tuning` `Text`

构建并训练了一个从零开始的Transformer编码器，用于阿尔及利亚达里贾语的二分类情感分析 对低资源方言文本进行从零训练的Transformer与预训练模型和基线做系统对比，揭示预训练与数据噪声对模型性能的关键影响 实现了完整的Transformer编码器（多头自注意力、前馈网络、残差与层归一化），使用字节级BPE tokenizer，PyTorch实现；并对比TF‑IDF+SVM与DziriBERT预训练模型 采用经质量审核的11,658条阿尔及利亚达里贾社交媒体评论（Facebook/YouTube/Twitter）做二分类情感标注 在同一80/10/10划分上进行三方对比：从零训练的Transformer（79.4%准确率），字符n‑gram TF‑IDF+SVM（84.5%），以及微调的DziriBERT（87.4%）。两基线显著优于从零训练模型，DziriBERT进一步领先 实验单一随机种子、未对基线进行调参、仅使用二元标签、对错误样本的手工标注样本量有限、未评估不同种子和模型规模对结果的影响

---

## 109. $f$-Differential Privacy Auditing without Distributional Assumptions

**arXiv ID:** 2612.15603 | [PDF](https://arxiv.org/pdf/2612.15603v1)

**作者:** Antti Koskela `[一作]` `[通讯]` (Nokia Bell Labs), Antti Koskela (Nokia Bell Labs)

**关键词:** `Machine Learning` `Safty and Privacy` `Image` `Tabular` `Benchmark`

提出了一种无需假设单调似然比、平滑性或参数化隐私曲线的差分隐私审计方法，能够给出高置信度的上界； 创新点在于使用自适应选区、独立样本评估与凸化结合的策略，确保即使在似然比非单调的情况下仍能得到有效的上界； 采用了统计假设检验、Neyman–Pearson 原理、直方图估计似然比、Clopper–Pearson 置信区间以及凸包化技术； 实验数据包括：先验构造的离散分布（带窄峰）、相同均值不同方差的高斯对、以及对 MNIST 数据集的 DP‑SGD 黑盒审计（使用随机 canary 标签的损失分布）； 与阈值扫描、μ‑GDP 拟合、KDE 和固定分箱等基线方法对比，本文方法在小样本下即可逼近真实隐私曲线，提供的上界更紧、置信度更高； 局限性包括需要将样本拆分为选择集和评估集、对样本量要求较高以及仅适用于已被后处理成可评分的输出，无法直接处理高维原始输出。

---

## 110. HELIOS: An HBM-Based Architecture for End-to-End Hyperdimensional Computing

**arXiv ID:** 2612.15743 | [PDF](https://arxiv.org/pdf/2612.15743v1)

**作者:** Ahmed Mamdouh `[一作]` (University of South Florida), Dayane Reis `[通讯]` (University of South Florida)

**通讯引用:** 1295 | [OpenAlex ID](https://openalex.org/A5064528017)

**关键词:** `Hardware Architecture` `Representation Learning` `Computational Efficiency` `Image` `Audio` `Time Series` `Text`

提出了 HELIOS，一种基于 3D 堆叠 HBM 的全内存端到端高维度计算（编码、训练、推理）系统。 创新点在于将编码、训练和推理全部移至 HBM 内存中，利用 TRA 大规模并行比特运算和近银行轻量级算子，消除离散数据移动，且训练采用整数级一次性细化更新，保持高效性。 使用技术包括高维度向量编码（记录/n-gram）、三行激活（TRA）在 DRAM 子阵列内的逻辑操作、近银行整数累加训练引擎、FP16 余弦/点积推理引擎、HBM 的高内带宽和银行级并行。 实验使用 MNIST、ISOLET、UCIHAR 和 LANG 四个公开数据集验证性能和准确率。 与传统 CPU 和 GPU（RTX 4070Ti）基准对比，训练速度最高可达 39.5× CPU、3.2× GPU，推理速度最高可达 1247.6× CPU、100× GPU，能耗降低三阶以上，且准确率仅略低于传统 HDC 基线。 主要限制是训练阶段仍按银行串行更新，导致无法充分利用多银行并行；对极大维度或极高类别数的任务仍需进一步评估；同时，bundling 误差略高，可能影响极高精度场景。

---

## 111. Incremental Lyapunov Optimization for Queue Dispersion Aware Dynamic Power Allocation in Wireless Networks

**arXiv ID:** 2612.16646 | [PDF](https://arxiv.org/pdf/2612.16646v1)

**作者:** Madan Mohan Rayguru `[一作]` (University of Louisville), Sabur Baidya `[通讯]` (University of Louisville)

**关键词:** `Networking and Internet Architecture` `Optimization` `Time Series` `Tabular`

提出一种增量漂移加惩罚（IDPP）框架，利用队列分散度潜能改进传统Lyapunov漂移+惩罚方法，实现对功率分配的动态调度与队列均衡的双重目标。 创新点在于：①将队列相对分散度作为额外Lyapunov项，引入可调节的参数η以控制分散度惩罚；②提供可分解的互切片与内切片分散能量形式，降低大规模切片网络的计算复杂度；③将IDPP与常用公平度量（如Jain指数）建立直接映射。 主要技术包括：增量Lyapunov稳定性分析、KKT条件求解的功率分配、非线性分散潜能的光滑逼近、以及对公平指标的解析映射。 实验使用合成数据：20个用户分为两组，每组10个，Poisson到达率、两状态Markov突发、Rayleigh衰落功率，参数设置 V=4, η=35, 总功率 20，单个最大功率3，等。 与传统DPP比较：IDPP在平均归一化队列分散度上降低约51%（从5.915降至2.888），但平均总队列长度略升高（112.83→118.36）。功率平均随 V 减小而增大，随 η 增加而升高，验证参数调优的独立性。 局限性：仅在仿真环境验证；未评估在真实无线网络中对网络波动、拥塞突发、动态带宽切片等更复杂场景的鲁棒性；参数 η 的选取仍需经验性调优，缺乏自适应机制。

---

## 112. STAVL-MR: Statement Verification Pretraining for Brain MRI Vision-Language Models

**arXiv ID:** 2612.15988 | [PDF](https://arxiv.org/pdf/2612.15988v1)

**作者:** Hannah Yun `[一作]` (DEEPNOID Inc.), Jonggwon Park `[通讯]` (DEEPNOID Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Biomedical Data` `Magnetic Resonance Imaging`

提出了基于语句验证的脑MRI视觉语言模型框架STAVL-MR，利用报告级语句验证预训练并迁移到多序列图像，实现对报告细节的高敏感性。 通过构造报告语句、单属性反事实和跨报告语句组成验证集，并将语句验证作为预训练目标，从而显著提升对临床细节（存在、侧向、位置、信号、大小）的辨别能力。 使用文本编码器MPNet、视觉编码器V-JEPA 2、Transformer解码器进行报告与图像对齐，并借助LLM（Qwen3.8‑27B）生成语句集，最终训练视觉‑文本对齐与语句验证模型。 主要数据集为MR‑RATE（脑MRI+报告）用于预训练和零样本评估，外部数据集包括BIND‑MGH、ADNI、UCSF‑PDGM用于下游分类、存活预测与报告生成。 与RadFM、MedGemma、BiomedCLIP、ConceptCLIP、Prima、HLIP、ItemizedCLIP等多种基线在零样本、反事实零样本、分类、存活预测和报告生成任务上对比，STAVL‑MR在MR‑RATE‑cFact上AUROC最高，在多任务上整体性能均优于对比学习模型。 仅在脑MRI的五个序列上训练，未覆盖扩散序列；语句集和反事实依赖单一数据集的LLM，可能存在标注错误；未来需推广至其他影像模态。

---

## 113. On the Robustness of Small Language Models for Smishing Detection Against Adversarial Text Perturbations

**arXiv ID:** 2612.15995 | [PDF](https://arxiv.org/pdf/2612.15995v1)

**作者:** Seyed Mohammad Sanjari `[一作]` (Tennessee Tech University), Maanak Gupta `[通讯]` (Tennessee Tech University)

**关键词:** `Cryptography and Security` `Classification` `Adversarial Attack` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文评估了六种开放权重、指令微调的微型语言模型（SLMs）在SMS钓鱼检测中的鲁棒性，针对字符、词、句子以及多层级文本扰动，以及不同提示配置（角色设定与输出模式）进行了系统实验； 创新点在于提出了多维度的鲁棒性评估框架，既考察了预测准确率的变化，也评估了模型对提示敏感性以及解释（rationale）的一致性，并发现句子级重写对模型最具攻击性、字符级扰动易导致合法短信被误判； 主要使用的技术包括基于BERTScore、句子嵌入余弦相似度、ROUGE-L和Jaccard等指标衡量解释一致性；扰动生成采用同义词替换、同形异义词、空格注入、拼写错误和句子重写等；模型推理采用无采样的确定性解码； 使用的语料库为近均衡的2110条短信（1055条smishing，1055条合法），其中2110条来源自Smishtank与Mishra & Soni数据集； 实验结果显示不同扰动类型对模型影响差异显著：句子级重写导致最高的攻击成功率，字符级扰动导致合法短信被误判率最高；Gemma-4-E4B-it在干净测试中精度最高（95.6%），但各模型在不同提示配置下仍有明显波动；提示中加入专家角色或要求解释时，部分模型预测标签会出现变化；在解释可靠性上，大多数模型在被要求解释时均能提供解释，并且同一条干净-扰动对的解释相似度明显高于基准； 主要局限包括：扰动强度固定为30%（未探讨不同强度影响）；仅使用英文数据集，缺乏多语言验证；提示模板固定，未检验其它提示词或范例对鲁棒性的影响；未对模型进行微调或采样实验；实验环境为GPU而非移动设备；解释稳定性评估仅关注相似度，未验证其事实正确性和对用户决策的实际帮助。

---

## 114. Screening and Monitoring AI Agents in a Permissionless Market: Evidence from Two Snapshots of ERC-8004 on 13 Blockchains

**arXiv ID:** 2612.15892 | [PDF](https://arxiv.org/pdf/2612.15892v1)

**作者:** Rischan Mafrur `[一作]` (Universiti Brunei Darussalam), Ganjar Alfian `[通讯]` (Universitas Gadjah Mada)

**关键词:** `Computational Engineering, Finance, and Science` `Anomaly Detection` `Safty and Privacy` `Explainability and Interpretability` `Tabular` `Graph`

本研究利用ERC‑8004在13条区块链的两次完整快照，对AI代理注册市场进行量化分析，测算声明与实际服务交付的差距，构建卖家群组，评估列表级与卖家级筛选模型以及监控方法的效果；同时探讨监管与协议设计的改进路径。 创新点包括：①将质量视为卖家属性而非单条列表，揭示列表级模型往往通过记忆卖家导致性能失真；②提出卖家级筛选并揭示关键特征（协议声明、存储方式、注册行为）对质量预测的贡献；③对监控方法进行按卖家、按模板的交叉验证，展示不同分组对失败检测率的显著影响；④为未来的可信注册机制提供针对卖家、内容承诺和外部验证的设计建议。 使用的技术主要有机器学习模型（LightGBM、逻辑回归）、聚类算法（k‑means）构造卖家类型、TreeSHAP进行特征重要性解释、交叉验证（随机、按卖家分组、按网络留出）以及精确度与PR‑AUC等评估指标。 数据集为ERC‑8004‑MN v2.0.0，包含2026年8月10日和8月16日两次快照，共计401,149条列表（13条链），其中32,602条声明代理协议，进一步用于构建819个卖家组。 评估方法包括：①列表级模型在随机折叠下PR‑AUC可达0.998，按卖家折叠降至0.518；②卖家级模型PR‑AUC为0.738（活跃）/0.714（agent‑like），相较于随机基线0.300/0.189提升显著；③监控方法在模板折叠下Boosted树发现68.4%失败，在卖家折叠下仅23.4%，表明卖家聚类对监控效果影响巨大。 局限性包括：仅覆盖短期（6天）快照；缺少价格、交易和使用数据；URL、主机和文本被匿名化导致卖家分组可能不准确；agent‑like标签存在误报；结果为关联性非因果；模型参数固定，未进行调优，可能存在更优方法。

---

## 115. EEG-Based Four-Level Fear Classification: Protocol-Dependent Performance and Variability in Few-Trial Personalization

**arXiv ID:** 2612.16205 | [PDF](https://arxiv.org/pdf/2612.16205v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 116. Blue-Red Hackenbush is PSPACE-complete

**arXiv ID:** 2612.16682 | [PDF](https://arxiv.org/pdf/2612.16682v1)

**作者:** Kengo Hashimoto `[一作]` `[通讯]`, Kengo Hashimoto

**关键词:** `Computational Complexity`

论文通过构造一个多项式时间的归约，将Maker–Breaker游戏转化为蓝红Hackenbush的正常玩法，从而证明蓝红Hackenbush在正常玩法下是PSPACE‑完全的。 创新点在于引入“body‑and‑branch”结构和“防御状态”概念，利用这些结构精细控制游戏值，并通过Maker–Breaker游戏的策略实现对蓝红Hackenbush策略的证明，从而首次完成该问题的PSPACE‑完全性证明。 核心技术包括：
- 结合Maker–Breaker游戏的策略论证；
- 设计蓝红Hackenbush的body‑and‑branch构造；
- 构造并维护防御状态（包括防御图、映射等）；
- 采用游戏值的递归和不等式推导来保证左手玩家的获胜或失败。 本研究为理论性证明，未使用任何外部数据集；所有构造均为数学结构与组合游戏实例。 由于本研究聚焦理论证明，不涉及实验或性能比较；论文通过严格的数学归约与案例演示来说明其结果的有效性。 局限性：
- 仅证明了蓝红Hackenbush的正常玩法是PSPACE‑完全，未涉及误差评估或近似算法；
- 对其他Hackenbush变体（如多色、无限图等）的复杂度仍未给出；
- 证明依赖于特定的结构（body‑and‑branch）和防御状态，扩展到更一般情况可能需要新的工具。

---

## 117. Optimal Crystal Flow for Fast and Reliable Crystal Generation

**arXiv ID:** 2612.15987 | [PDF](https://arxiv.org/pdf/2612.15987v1)

**作者:** Seunghoon Yi `[一作]` (Seoul National University), Hongkee Yoon `[通讯]` (Kangwon National University)

**关键词:** `Machine Learning` `Generation` `Graph Neural Network` `Flow-based Model` `Ordinary Differential Equation` `Graph`

提出OCFlow，一种基于翻译对齐笛卡尔最优耦合的流匹配框架，用于高效、鲁棒的晶体生成。 通过在每对原始晶体和先验之间搜索最佳平移并采用数据单元格的笛卡尔距离构造最优耦合，显著缩短坐标训练路径，提升少步采样性能并增强对超出训练分布系统的泛化。 使用流匹配（Flow Matching）与最优传输相结合，GemNet作为噪声消除器，吸收掩码离散流匹配处理原子种类，并采用欧拉步进行采样。 在MP-20（最多20个原子）和MPTS-52（最多52个原子）的材料项目子集上训练与评估，测试ID和OOD生成。 与8个基线（MatterGen、DiffCSP++、ADiT、FlowMM、CrystalFlow、OMatG、Crystalite、MiAD）在不同NFE预算下对比，OCFlow在10步NFE下实现与基线相当或更好的有效率，在OOD下表现更优，生成结构在有效率、能量稳定性和收敛率上均优于或接近其他方法。 训练时需为每个结构执行匈牙利分配，计算开销相对较大，且当结构包含数百个原子时可扩展性受限。

---

## 118. GeoFocus: Reallocating Visual Tokens to Where MLLMs Look for Training-Free Ultra-High-Resolution Remote Sensing VQA

**arXiv ID:** 2612.16608 | [PDF](https://arxiv.org/pdf/2612.16608v1)

**作者:** Yuzeng Chen `[一作]` (University of Tokyo), Naoto Yokoya `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Benchmark` `Agriculture Related`

提出一种无训练、可插拔的Attention‑Guided Geospatial Focusing框架，通过重新分配固定视觉token预算，以解决超高分辨率遥感视觉问答中证据细小且上下文重要的挑战。 创新点在于利用sink‑抑制相对注意力定位模型视线，结合上下文保持的焦点变形分配token，以及场景锚定的原生放大视图，实现细节与上下文双重提升，且全部为训练自由方法。 采用SRA（Sink‑Suppressed Relative Attention）、CFW（Context‑Preserving Focus Warping）和SNZ（Scene‑Anchored Native Zoom）三阶段流程，利用LLM自带的注意力、答案和token概率，配合预缩放、warp和置信度仲裁。 使用四个超高分辨率遥感VQA基准：LRS‑GRO、MME‑RealWorld‑RS、LRS‑VQA和XLRS‑Bench。 与多种通用、遥感及UHR方法对比，四基准平均准确率为53.87（最高），分别在LRS‑GRO 63.78、MME‑RS 68.58、LRS‑VQA 44.44、XLRS‑Bench 61.91，显著优于训练自由的ZoomEye（47.97）及其他方法。 局限性包括：在某些案例两视图答案冲突，置信度仲裁可能保留错误答案；仅处理单帧图像，未扩展到视频或更复杂的SAR/光谱场景；对置信度校准和λ自适应仍有改进空间。

---

## 119. Scaling Exact Lifted Inference with Boundary Profile Decompositions

**arXiv ID:** 2612.16720 | [PDF](https://arxiv.org/pdf/2612.16720v1)

**作者:** Fuhai Zheng `[一作]` (Jilin University), Ondřej Kuželka `[通讯]` (Czech Technical University in Prague)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Benchmark`

提出了一种基于边界轮廓动态规划（BP‑DP）的加权一阶模型计数（WFOMC）新算法，能够在细化细胞交互结构后显著降低域大小指数； 创新点在于利用边界轮廓聚合细胞，构造分解树，使域大小指数取决于分解宽度而非细胞数，并证明寻找最优分解是NP‑难； 使用的技术包括细胞编译、边界轮廓定义、分解树动态规划、子树交叉核计算以及启发式分解搜索； 在28个基准家族（稀疏交互、组合结构和关系模型）上进行实验； 与FastWFOMC和Incremental3比较，BP‑DP在21/28家族内突破最大域大小，整体几何平均加速约3.71倍； 限制在于最优分解搜索NP‑难，实际实现依赖启发式搜索，且在某些原始理论与其归约形式差异时不一定优于基于原始表示的算法。

---

## 120. Running a Lap Until LLMs Output the Same Word: Language Models Converge Faster and More Directly Than Humans in As One

**arXiv ID:** 2612.15785 | [PDF](https://arxiv.org/pdf/2612.15785v1)

**作者:** Cheng Arn David Goh `[一作]` `[通讯]` (University of Toronto), Cheng Arn David Goh (University of Toronto)

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Large Language Model` `Text`

在 As One 单词同步游戏中，让三种大型语言模型（Sol、DeepSeek、GLM‑5.3）相互对弈，测量它们的收敛速度与词向量路径效率，以检验它们是否共享与人类相同的语义世界。 首次通过行为实验验证柏拉图式表示假设，并提出路径效率度量来量化模型词序列的直接性。 使用 MiniLM、Word2Vec 与 GloVe 三种词嵌入计算余弦距离，配合自对弈与跨模型对弈实验以及 Bootstrap 统计方法。 以 Cazalets 等人公开的 As One 人类对局数据（87 局）作为基线，并在 83 个非同义起始对上进行固定起始实验。 对比收敛轮数与路径效率，结果显示 LLM 自对弈平均 2–3 轮即可匹配，跨模型对弈约 4–5 轮，远快于人类平均 8 轮；路径效率在 26/27 组合上显著高于人类。 主要限制包括自对弈中提示与解码的相关性导致偏差、路径效率受游戏长度限制、部分词缺失导致游戏被排除，以及实验与人类基线在接口与说明上的差异。

---

## 121. VeriReconFormer: Primitive-Feature Decoupling with Explicit Topology and Length for B-Rep to CAD Sequence Reconstruction on the VeriBRep Dataset

**arXiv ID:** 2612.16564 | [PDF](https://arxiv.org/pdf/2612.16564v1)

**作者:** Xiangxiang Wang `[一作]` (University of Electronic Science and Technology of China), Jingye Cai `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Graphics` `Generation` `Transformer` `Mesh` `Sequential`

本文提出 VeriReconFormer，能够从 B-Rep 几何体恢复可编辑的 CAD 操作序列，利用几何先验编码、原始与细节分离、长度自适应解码以及闭环验证的数据集。 创新点包括：① 在注意力中显式注入拓扑距离、欧氏距离、法向角度和边凸度四种几何偏置；② 使用三维网格空间模态与面特征交叉融合；③ 通过对称投影和外部记忆实现原始与细节双流解耦；④ 用 Margin‑Relaxed Decorrelation Loss 控制尺度分离；⑤ 在解码器加入长度预测头，显式预测序列终止位置。 技术手段主要是基于 Transformer 的 BRepFormer 编码器、双流投影模块、外部记忆回忆、soft‑gated 参数头、长度预测头，以及 3D 量化、Chamfer 距离等评估指标。 使用了自建的 VeriBRep 数据集（约 100 万对 B-Rep 与对应操作序列），并在 DeepCAD 与 MFCAD++ 上做零样本迁移测试。 与 Brep2Seq 和 UV‑Net 进行对比，VeriReconFormer 在命令精度、参数精度、序列匹配、IoU、Chamfer 距离等七项指标上均显著优于两者（序列匹配提升 5.45%），且长度预测大幅降低过度生成率。 局限性：① 词表仅覆盖 29 种操作，缺少 sweep、loft 等高级特征；② 仅适用于闭合流形输入；③ 需要预先计算几何偏置和外部记忆，推理时会有额外开销；④ 在不同数据集的零样本迁移效果仍有限。

---

## 122. Auditing Evidence Use in LLM Judges: An Evidence-Contract Pilot

**arXiv ID:** 2612.15729 | [PDF](https://arxiv.org/pdf/2612.15729v1)

**作者:** Gangzhen Qian `[一作]` (Google LLC), Rong Bao `[通讯]` (Google LLC)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

评估对话评判者在给定证据合约下是否能区分事实正确性与用户报告结果，并测量其在不同证据卡、提示、模型下的误判。 揭示评判者在大多数情况下因过度放弃而失误，证明仅凭提示和证据卡难以提升结果准确率，提出“事实证据合约”框架。 使用大型语言模型（GPT-4.1 mini 与 GPT-4.1）、自定义评估提示、抽样、bootstrap 分析。 基于人工构造的 8 条关于地球季节和 IPv6 地址长度的对话，包含多种证据卡和词汇变体，生成 2304 条响应。 与“始终不决定”“仅存在检查”等基线对比，结果显示模型在确定性输入下仍有约 30% 误判，误判主要来自不必要放弃；加入不相关卡或提示微调对准确率提升不足 10%。 局限包括样本量有限、对话特定、模型训练数据未知、未评估真实用户满意度或信念变化、仅测试单一语言与主题。

---

## 123. Political Bias in Large Language Models Is a Curve, Not a Point

**arXiv ID:** 2612.15539 | [PDF](https://arxiv.org/pdf/2612.15539v1)

**作者:** Paul Bouchaud `[一作]` (médialab Sciences Po), Pedro Ramaciotti `[通讯]` (Complex Systems Institute of Paris CNRS)

**关键词:** `Computers and Society` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文将美国Pew调查的政策立场映射到左右政治轴并生成自然语言提问，评估四大前沿LLM的政治偏好，呈现其“认可曲线”而非单点估计。 创新点在于提出从“认可曲线”而非单一坐标衡量LLM政治偏好，揭示模型在不同政治立场上的支持与回避模式。 使用LLM生成器、对应分析、Gaussian核平滑以及LLM评判器等技术。 数据集包括Pew Research Center Political Typology Survey 2025 以及PRISM用户提问样本。 通过与四个模型（GPT‑5.6 Luna、Gemini 3.6 Flash、Claude Sonnet 5、Grok 4.3）比较，显示认可曲线稳定且不同模型呈现不同宽度与峰值。 局限在于仅针对美国2025年调查、仅评估API端点，未覆盖部署环境或其他国家的情况。

---

## 124. Personalizing Synthetic Respondents through External Matching: Evidence from Cross-Topic Response Generation

**arXiv ID:** 2612.16281 | [PDF](https://arxiv.org/pdf/2612.16281v1)

**作者:** Kuo Lin `[一作]` (Chinese University of Hong Kong), Yujie Li `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Computers and Society` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Tabular`

研发并评估一种名为 External Matching 的语言模型问卷模拟方法：先离线生成多样化个人生活史并完成完整问卷，随后用受访者已知答案在外部进行距离匹配，从而预测缺失的问卷项目。 创新点在于将候选答案生成与经验条件完全分离：利用可复用的个人答案库，外部最近邻匹配实现个体化预测，并提供可检验的诊断信息，突破传统一次性提示导致的个体差异压缩问题。 采用 DeepSeek 大语言模型进行多样化生成，使用归一化后欧氏距离（L2）进行外部匹配；通过调节邻域阈值 k 与候选数 B 进行敏感性分析，并对回归关系的保留性进行评估。 使用 2018 年中国世界价值观调查（WVS）样本 299 名受访者的数据，包含公共评价、个人生活评价以及社会判断等 11 个问卷项目。 与单次直接提示、三次重复提示、全库中位数聚合和精确匹配加权等四种对照方法比较；在个人生活评价上，External Matching 的平均 Pearson r 提升约 0.086，方差保留更好，且在主观福祉回归中显著减少系数衰减；在公共评价的逆向预测中表现不佳，表明方法受候选库多样性与跨领域相关性限制。 局限性包括：仅在单一模型和单国样本下验证，生成候选库成本高（每人 24 次 API 调用），候选多样性在机构类问题上受限，跨模型、跨国或多提示配置的通用性尚待进一步检验。

---

## 125. Latent Quantization and Entropy Coding for CSI Feedback in Time-Varying Massive MIMO

**arXiv ID:** 2612.15879 | [PDF](https://arxiv.org/pdf/2612.15879v1)

**作者:** Efstathios Chatziloizos `[一作]` (Ericsson Research), Nikolaos Pappas `[通讯]` (Linköping University)

**关键词:** `Information Theory` `Compression` `Auto Encoder` `Time Series` `Sequential`

研究了基于k-memory Markov VAE的时变大规模MIMO CSI反馈，结合隐层量化和熵编码，提供独立可解码的数字报告。 将时域相关的k-MMVAE与后训练/量化感知训练的隐层量化相结合，并考虑编码元数据、帧化与填充，评估固定长度与Huffman编码的全量反馈成本。 使用k-memory Markov VAE、后训练量化（PTQ）、量化感知训练（QAT）、均匀仿射量化、固定长度打包、Huffman熵编码以及straight-through estimator等技术。 采用QuaDRiGa生成的3GPP 38.901 城市宏基准模型的CSI数据集，共计100k训练、10k验证、10k测试轨迹。 通过比较不同隐层维度Z、比特宽度b、PTQ/QAT、编码方式的总反馈比特数和均值NMSE，发现8-bit PTQ仅损失0.18 dB，6-bit QAT在相同NMSE下可减少26.3%反馈比特；Huffman编码对大维度有益，若维度过小则无优势。 低精度（≤3 bits）下QAT性能退化；编码开销在小报告中抵消熵编码收益；未考虑直接CSI编码对比；量化方案仅限均匀仿射。

---

## 126. OnCue: Reusing a Humanoid Whole-Body Policy for Precision Manipulation

**arXiv ID:** 2612.16075 | [PDF](https://arxiv.org/pdf/2612.16075v1)

**作者:** Keqi Zhu `[一作]`, Yue Gao `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series`

本文提出一种部署时方法 OnCue，允许在不重新训练底层全身控制策略的情况下，使用独立的精准臂控制器完成精细操作任务（如台球），并通过预测并抵消臂指令产生的关节运动来消除臂-身体冲突。 创新点在于：①在部署阶段对已有全身策略进行观测接口的动态修正，而非在训练阶段改造；②使用因果关节响应模型精确预测指令导致的关节运动，并从感知中扣除，保持物理 IMU 反馈不变；③引入局部稳定性筛选，防止过快响应模型导致的振荡；④在硬件上实现了无运动捕捉、仅靠本地 IMU 与编码器完成高精度台球击球。 技术包括：因果关节响应模型（基于线性动态估计），误差补偿与反馈纠正；基于世界坐标的臂路径规划；可选的躯干支持控制；局部线性化的稳定性筛选；以及在 C++ 上的实时控制实现。 数据集：在 MuJoCo 物理仿真环境中使用 Unitree G1 29 关节模型；硬件实验在 Unitree G1 上进行台球击球任务；对比实验使用同一机器人、相同任务设置下的多种基线策略（Naive Override、Arm‑Only、Zero‑Mask、Freeze、ResGAC、下肢重训练）。 比较方法：在仿真中对 400 次台球击球进行计数，评估完成率、侧向漂移、盆腔偏移等指标；在硬件上进行 24 次长切球测试，记录命中率和角度误差。结果显示 OnCue 在台球中完成率从 28/400 提升至 389/400，硬件上 18/24 次成功击入；相较于下肢重训练在绘图任务中实现相同精度，且不需额外训练。相对 Naive Override，OnCue 大幅降低侧向漂移并保持身体平衡。 局限性包括：①关节响应模型需针对不同负载、姿态和接触变化重新标定；②局部稳定性筛选仅在参考轨迹附近有效，对远离参考的运动可能失效；③仍继承底层策略的平衡极限，例如低起始摆动、脚步脱离等；④硬件实验仅在单一切角、速度配置下验证，未覆盖所有台球射击情境。

---

## 127. MatQuant: A Benchmark and Coding Harness for Quantitative Figure Reading in Materials Science

**arXiv ID:** 2612.15768 | [PDF](https://arxiv.org/pdf/2612.15768v1)

**作者:** Zhengding Hu `[一作]` (University of California San Diego), Yufei Ding `[通讯]` (University of California San Diego)

**关键词:** `Computer Vision and Pattern Recognition` `Benchmark` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality`

提出了MatQuant基准与编码工具，用于材料科学中对图像的精确数值测量。 创新点在于：①基准通过匹配论文中已报告的定量结论生成图表-问题对，保证答案可在图像中独立恢复；②编码工具将测量过程拆解为Plan-Measure-Verify三步，利用结构化视觉元素与自检代码实现高精度测量；③提供了超过10个研究主题、5级难度分布和多维量化技能的详细评测。 技术手段包括：LLM辅助构建基准与问题，视觉与代码结合的测量流程（Python代码生成与执行）、自检机制与独立验证、对图像像素级处理与轴线、色标、区域等元素的结构化识别。 数据集为MatQuant，包含800个图表-问题对，来源于383篇公开论文，涵盖材料科学70.4%和其他学科29.6%。 对比方法：在一组五个后端模型（如GPT‑6.1 Terra、Sonnet、Claude Haiku 5.5等）上评测标准误差、P99误差和成功率。结果显示，使用MatQuant工具后平均相对误差从4.83%降至2.74%，P99误差从52.76%降至39.18%，尤其在难度4–5的题目上提升显著。 局限性包括：①对视觉标注的依赖仍可能导致定位误差；②工具成本高，单次推理需数万token，导致API费用增加；③在极端噪声或光照差异较大的实验图像中精度仍受限。

---

## 128. ReTRY: Reusable Tree Representations Yielding Explanations across Interaction Orders and Indices

**arXiv ID:** 2612.16101 | [PDF](https://arxiv.org/pdf/2612.16101v1)

**作者:** Ungsik Kim `[一作]` (Gyeongsang National University), Suwon Lee `[通讯]` (Gyeongsang National University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Computational Efficiency` `Tabular` `Finance Related`

提出一种编译-查询框架 ReTRY，先把树集成的交互信息编译成可复用的状态，再在后续查询中直接利用该状态得到不同阶次与不同交互指数的解释。 创新点在于证明并实现了交互指数最小维度的可编译状态（cardinality-gap vector），大幅减少了冗余计算并使后续查询时间低至微秒级。 使用张量链（TT）表示莫比乌斯系数、路径多项式递推与合成除法来高效构建编译状态，并在查询时仅做线性加权。 实验使用 XGBoost 和 LightGBM 在六个公开数据集（German Credit、Bank、Adult、Bike、COMPAS、California）进行评测。 与 TreeSHAP‑IQ、Quadrature‑TreeSHAP、Per‑Index、MIMO 和 Full Möbius 等基线比较，ReTRY 在第一查询几乎不落后，随后查询速度比基线快 10‑100 倍；编译后内存仅为 22 KiB（相较 Full Möbius 的 155 KiB 显著减小）。 局限在于仅支持基于基数的交互指数（CII），对预先固定的指数集合无法进一步压缩；编译阶段成本仍高于一次性查询方法；未针对非基数交互或多任务查询进行优化。

---

## 129. Hold with a Plate, Act with Two Digits: An Asymmetric Hand for Supported Dexterity

**arXiv ID:** 2612.16065 | [PDF](https://arxiv.org/pdf/2612.16065v1)

**作者:** Yirui Yuan `[一作]` (South China University Of Technology), Yang Gao `[通讯]` (South China University Of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Mesh` `Tabular`

提出一种4+4+3驱动的非对称机器人手，配备宽支持板，聚焦“受支持的灵巧性”任务，完成模拟抓取与遥控喷雾瓶拉动实验。 创新点在于以人类手功能分配为依据重新设计执行器布局，强调将独立动作集中于拇指和食指，剩余功能交给可主动姿态的宽支持面；并通过两轮全手搜索与抓取优化自动选定几何参数。 采用基于DYNAMIXEL XM335 的机械结构，MuJoCo物理模拟，数据手套映射技术，支持面三轴驱动与手指多自由度的协同控制；实验中使用两轮Sobol采样与最小二乘拟合进行仿真评估。 使用184例机器人手的执行器分配数据，59例机械模型审核结果，以及六个公开人手数据集（ContactPose、GigaHands、EgoDex、OakInk2、ARCTIC、HOT3D）进行功能分析与映射。 与三种11轴基线（均匀分配、拇指-食指优先、狭窄第三指）以及20轴五指手进行同预算对比；在自动抓取任务中，提出的手在细小件抓取上全部通过，成功率高于基线；在遥控喷雾瓶拉动任务中，成功率7/10，远高于基线的3/10和1/10。 仅在仿真中验证，支持面在需要独立中指力量的工具（如剪刀）或多指非抓取任务时可能失效；实验基线的抓取与映射实现可能影响公平性；搜索空间局限于三模块架构，未能证明全局最优。

---

## 130. Bayesian Optimization for Tea Brewing

**arXiv ID:** 2612.16419 | [PDF](https://arxiv.org/pdf/2612.16419v1)

**作者:** Yuhao Zhang `[一作]` `[通讯]` (Technical University of Munich), Yuhao Zhang (Technical University of Munich)

**关键词:** `Machine Learning` `Optimization` `Tabular`

利用贝叶斯优化（BO）在单一品尝者的主观口味评估下，系统性地寻找最佳红茶冲泡配方，并通过逐步扩展设计空间（仅冲泡时间 → 加糖 → 加奶）展示整个实验流程。 创新点在于将BO从理论和高复杂度科学实验迁移到日常熟悉的茶冲泡任务中，提供完整的可复现工作流，并以直观的可视化展示GP后验、超参数演化和预测误差，强调单个实验者的个性化优化。 主要技术：高斯过程（GP）作为代理模型，eLCB（探索加权下置信界）作为采集函数；采用Sobol采样进行初始点生成；在BOSS框架中实现迭代实验与模型更新。 数据集：55条主观口味评分（0–10分）记录，包含 7 条仅冲泡时间实验、19 条冲泡+糖实验、29 条冲泡+糖+奶实验，所有实验均由作者本人评测。 与传统实验设计或直觉采样相比，本研究未做严格对比，而是通过后验均值预测和实际评分对比展示收敛速度与模型精度；最佳实验结果为 332 s、13 g糖、44 ml奶，评分 9.5/10，GP预测接近该值，显示样本效率较高。 局限性：仅单一品尝者，缺乏重复评测，主观评分变异难以量化；设计空间边界过宽导致低质量配方被过度采样；模型超参数受限于有限数据；结果仅适用于个人口味，难以推广至普遍人群。

---

## 131. AgentsOS: A Bare-Metal Rust OS Kernel for Multi-Agent Systems

**arXiv ID:** 2612.15688 | [PDF](https://arxiv.org/pdf/2612.15688v1)

**作者:** Huanyu Qu `[一作]` (University of Macau), Songchen Ma `[通讯]` (Hong Kong University of Science and Technology)

**通讯引用:** 517 | [OpenAlex ID](https://openalex.org/A5100675945)

**关键词:** `Operating Systems` `Robotic Intelligence` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Sequential`

设计并实现了一个基于 Rust 的裸机操作系统 Kernel AgentsOS，旨在为多智能体系统提供高效的事件驱动、实时生成代码和动态环境绑定。 将智能体视为核心抽象，提出“代理‑活动‑订阅”模型，支持在内核级别管理事件驱动、原子性代码流（程序流）以及按需绑定的运行时环境；实现即时代码拼接、在执行中修改代码及环境、无进程切换；通过统一绑定表实现零拷贝共享与即时工具发现。 Rust 单地址空间内核、copy‑and‑patch 编译器生成原生 x86‑64 代码、软件故障隔离（SFI）与边界检查、事件订阅索引、活跃活动调度、动态环境绑定表、内核级事件广播、Linux 兼容的环 3 执行域、TLS/HTTP 模型 I/O 等技术。 生产多智能体跟踪日志（1,723 名智能体，156,567 事件）用于回放；Terminal‑Bench 37 任务子集用于基准；以及 Codex、Claude Code、DeepSeek 模型的 API 与本地模拟的模型延迟。 与传统 Linux CLI、Python 驻留、DeepSeek Harness、Linux 虚拟机等基线比较；在 128 任务 Terminal‑Bench 基准下，内存节省 3.4–9.9 倍、CPU 节省 1.7–5.4 倍；在 10,000 agent 回放时占用 643 MB，CPU 比同规格 Linux VM 少 9.5–10.6 倍；对缺失资源的恢复速度提升 109–124 倍。 仅支持单用户或同一台机器，缺乏多用户权限与审计；缺少崩溃恢复、完整文件系统与持久存储；对多核扩展仍需细粒度调优；对 LLM 代码生成依赖模型推理速度，若模型延迟过高，成本可能反弹。

---

## 132. Zero-Shot Multi-Agent Graph Reinforcement Learning for Distributed Active Voltage Control

**arXiv ID:** 2612.16236 | [PDF](https://arxiv.org/pdf/2612.16236v1)

**作者:** Chijioke Eze `[一作]` (RWTH Aachen University), Antonello Monti `[通讯]` (RWTH Aachen University)

**关键词:** `Machine Learning` `Reinforcement Learning` `Optimization` `Graph Neural Network` `Recurrent Neural Network` `Graph` `Time Series`

设计并评估了一种可在不同配电网间零样本迁移的多智能体图神经网络控制策略，以实现主动电压控制。 引入区域相对观测（ZRO）、在训练动作范围下运行以及无模型自校准动作增益，解决尺度差异导致的迁移失败。 利用多智能体强化学习（MADDPG）、图注意力网络（GATv2）、递归单元、区间归一化和自适应动作增益等技术。 采用MAPDN基准中的33、141、322节点网络，使用三年实测负荷与光伏数据。 与MADDPG、T‑MAAC、TPA等基线在训练网络和所有六个迁移方向上对比，取得或超过最佳可控率（CR），在长周期运行中保持高性能。 仅在模拟网络上验证，单网络训练，未测试对不同地区或在线切换情形的鲁棒性。

---

## 133. SEEK-MATH: Engineering Long-Term Mathematical Research with Humans and AI

**arXiv ID:** 2612.16233 | [PDF](https://arxiv.org/pdf/2612.16233v1)

**作者:** Mingshuo Liu `[一作]`, Lu Tian `[通讯]`

**关键词:** `Artificial Intelligence` `Physics Related` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Chain-of-Thought` `Text` `Benchmark`

本文提出并实现了 SEEK-MATH，一个面向长期数学研究的开源系统，利用软件工程方法将研究拆解为可版本化、可追踪的对象（Asset、Declaration、Idea、Plan），并通过 deterministic rules 自动 orchestrate AI agents（Claude、Codex、Antigravity 等），在两项案例研究中实现了从人机协作到完全自治的数学证明与论文生成。 创新点包括：① 将数学内容与工作流程细粒度拆分为四类对象并版本化；② 采用声明-实现分离的接口/实现模型，区分命题与证明的变更；③ 通过规则驱动的调度器实现多步、跨会话、跨模型的工作流，确保每一步的上下文最小化且可并行；④ 将所有记录存为可版本化的文本文件，便于在 Git 等工具中共享、合并与审计；⑤ 在实验中对比传统 Codex 重放，证明该框架在长期研究、错误恢复和成果验证方面的显著优势。 技术手段：AI 推理与编码模型（Claude Code、Codex、Antigravity、Claude Opus、GPT‑6.1‑sol）；控制器（deterministic rule engine）和 Model Context Protocol；版本化存储（plain‑text + Git）；类型化关系图（Typed DAG）；验证器（独立检查者）；插件/扩展（VS Code、Antigravity App）。 数据来源主要为内部数学文献库（Library results）以及实验中产生的研究资产（107 资产 + 59 页手稿；32 天项目中 325 资产、178 已批准、31 定义、682 文献条目等），并未使用公开的传统机器学习数据集。 比较方法：将 SEEK‑MATH 与同一提示序列下的普通 Codex 重放进行对比；评估维度包括完整性（最终是否得到全证明与论文）、验证覆盖率（所有证明都被 verifier 检查）以及错误恢复（是否能定位并修复中途出现的错误）。结果显示：在案例一中 SEEK‑MATH 成功完成 59 页完整论文并通过多轮验证，而 Codex 仅得到部分论点且关键命题仍为条件式；在案例二中，SEEK‑MATH 实现了 32 天自动化推理并产生两条可验证的 α‑Einstein 存在定理；总体而言，SEEK‑MATH 在长期、复杂任务中的可靠性和可追溯性明显优于传统单一模型交互。 局限性：① 研究仅在少数几位研究者的协作下进行，缺乏大规模用户实验；② 无法严格区分系统框架与底层模型能力的贡献；③ 验证器与模型可能共享训练盲点，无法完全替代人工审稿；④ 未对 token 消耗与人类时间节省进行量化基准；⑤ 缺乏专门针对长周期科研的公开基准，难以进行跨系统对比。

---

## 134. Caught on Camera: Toward Evaluating and Defending On-screen Deepfakes With Mobile and Wearable Camera Devices

**arXiv ID:** 2612.15512 | [PDF](https://arxiv.org/pdf/2612.15512v1)

**作者:** Shuhao Zhang `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Yan Long `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**通讯引用:** 831 | [OpenAlex ID](https://openalex.org/A5100416636)

**关键词:** `Computers and Society` `Classification` `Anomaly Detection` `Convolutional Neural Network` `Image` `Video` `Benchmark`

研究了在移动设备和可穿戴相机捕获屏幕显示的深度伪造（deepfake）检测问题，并提出了一种通用的Coded-on-Camera（Caught‑on‑Camera）增广策略； 首次提出“display‑recapture”威胁模型，系统构建了103种不同硬件/环境配置的测评基准，并设计了基于四大物理因素（分辨率、几何、光照、摩尔纹）的选择性增广方案； 利用物理捕获实验、四因素的模拟增广、选择性数据增强、对Xception、FFD、SPSL等三种主流深度伪造检测器进行再训练和评估； 使用Celeb-DF-v2作为原始内容，并在此基础上通过显示-捕获方式收集了约29,900张图像，构建了ScreenDeepfakeBench数据集； 对比未增广模型，平均帧级准确率从0.656提升至0.895，AUC提升至0.965，在多种显示器、手机和智能眼镜上均取得显著改进； 仍存在局限：对投影仪等特殊显示器的色带时变干扰处理不足，设备间差异仍有残留，增广仅为模拟且主要针对面部交换类型，未涵盖其他深度伪造模式。

---

## 135. HeteroLLM: Efficient Deployment Framework for Fine-grained Disaggregated LLM Inference

**arXiv ID:** 2612.15731 | [PDF](https://arxiv.org/pdf/2612.15731v1)

**作者:** Zifan He `[一作]` (University of California), Jason Cong `[通讯]` (University of California)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出了 HeteroLLM 框架，支持在含有密集计算单元（GPU/ASIC）和数据流单元（FPGA/LPU/WAKE）的大型语言模型推理系统上进行细粒度去耦合部署。 核心创新包括四阶段 Memory Processing Pipeline（MPP）抽象、基于 roofline 及运行时 profiling 的自动化设计空间探索、统一的 Python 接口与动态调度运行时，并通过这些机制显著降低工程量、实现跨平台可扩展性。 技术手段包括：Pythonic MPP 编程接口、静态/动态类型与位置检查、基于算术与内存计数的模型化延迟估算、迭代模型‑profiling 结合的 DSE、统一跨设备执行与通信框架、以及运行时策略数据库驱动的自适应调度。 在十种长上下文推理工作负载上验证：RAG（单/双阶段）、Sparse Attention（DSA、LServe、SeerAttention-R）、Recurrent Models（MemAgent、HMT/Titans）以及 DeepSeek-V4.1-Flash 的 Engram 模块，使用真实云/本地硬件平台（AMD MI210+U55C、AWS G6E+F2、AWS Trainium）。 与 GPU‑centric 基线和手工实现的 GPU‑FPGA 部署相比，HeteroLLM 平均提升 3% 推理速度（单张卡），在 GPU‑FPGA 上实现 1.13–1.66× 加速、1.17–2.70× 能耗下降；在多节点 G6E+F2 系统上实现 2.5× 加速；在 Trainium 上实现 1.14× 加速；并通过动态切换在长序列下避免性能下滑。 局限性：仍需为新硬件编写少量自定义核；在极长序列（>1M tokens）时部分模型的内存溢出会导致加速下降；能耗优化与延迟优化之间存在权衡；目前主要聚焦单机/单节点多卡/FPGA 架构，对更大规模分布式多机部署尚未全面覆盖。

---

## 136. Generation Has Its Place: Coordinating Regional Refinement and Generation for Scalable Video Streaming

**arXiv ID:** 2612.16412 | [PDF](https://arxiv.org/pdf/2612.16412v1)

**作者:** Zehao Cao `[一作]` (Nanjing University), Hao Chen `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Generation` `Diffusion model` `Video`

提出一种可扩展的视频流框架CoRRG，通过在共享基础流上协调区域性编码细化与生成，支持在不同网络与设备条件下动态分配码率与计算资源。 创新点在于：①将发送端的增强包排序与接收端的生成区域选择协同训练，消除对生成决策掩码的额外传输；②采用固定多频融合与相位误差惩罚的生成器微调，减少区域边界瑕疵与高频重复错误；③通过可配置的宽度分割与可学习的区域分配，实现在同一基础流上精细化控制编码与生成的权衡。 使用DCVC‑UF基础编码器、基于扩散模型的生成器（LoRA微调）、轻量级路由器（CNN+MLP）进行增强包排序与生成决策、固定多频融合算法、相位误差损失函数。 在REDS训练集上训练，在REDS验证集与UVG数据集上评估；此外还使用真实4G/3G网络轨迹进行端到端性能测试。 与DCVC‑UF、DCVC‑RT、DCVC‑FM以及生成式编码器S²VC对比。CoRRG在保持PSNR与DCVC‑UF相近的同时，LPIPS与FVD接近S²VC，并在相同bpp范围内将FVD降低52–65%。在真实网络轨迹下，CoRRG的FVD与PSNR分别为110.4/23.37 dB，On‑time比例100%，优于两者。计算成本上，解码速度比S²VC提升约3×，显存占用更低。 限制主要包括：①基础QP与分割宽度w需手工设定且在流中保持不变；②框架依赖已有编码器/生成器，若要适配更强或更轻量的模型需进一步改造；③缺乏自动ABR与设备资源自适应机制，无法在多变网络/硬件条件下实时优化。

---

## 137. Good Multiplicative Locally Testable Codes from Coset Complexes over Matrix Algebras

**arXiv ID:** 2612.16305 | [PDF](https://arxiv.org/pdf/2612.16305v1)

**作者:** Anqi Li `[一作]` `[通讯]` (University of Washington), Anqi Li (University of Washington)

**关键词:** `Information Theory`

构造了在高维扩张子复形上实现常数率、常数距离、常数本征量、常数查询的局部可检验码（LTC），并给出了满足乘法属性且在转置群作用下可变换的三元码对。 创新点在于使用矩阵代数取代标量域构造的Kaufman‑Oppenheim余数复形，并采用提升的Reed‑Solomon码（lifted RS）作为局部码，从而突破了传统RS码在率与乘法、可检验性之间的冲突。 技术手段包括高维扩张子复形（HDX）框架、非交换矩阵代数构造、提升RS码、张量码的鲁棒可检验性、以及群作用的对称性分析。 本研究为纯理论构造，不依赖任何外部数据集；所有参数均在有限域和代数结构上设定。 与Reed‑Muller码和先前的c³-LTC相比，新码在相同的常数查询下实现了更好的常数距离与率，并且在乘法和群作用方面提供了前所未有的结构优势。 局限性包括需要大规模的有限域（s需足够大）、构造与分析的数学复杂度较高，以及在实际编码/纠错实现中的高位域操作可能带来的计算开销。

---

## 138. Dynamic View Selection for ISCC-enabled Vertical Federated Edge Learning

**arXiv ID:** 2612.15772 | [PDF](https://arxiv.org/pdf/2612.15772v1)

**作者:** Xiaoyan Ma `[一作]` (Purdue University), Christopher G. Brinton `[通讯]` (Purdue University)

**关键词:** `Information Theory` `Federated Learning` `Time Series`

本文提出了在垂直联邦学习（VFEEL）中针对传感、通信与计算（ISCC）耦合的动态视图选择与资源分配框架，利用收敛分析指导视图选取与资源调度； 创新点在于构建了视图选择感知的嵌入误差分解与收敛界，揭示了缺失视图偏差与随机波动的影响，并通过两层贪心+内部资源优化实现近似最优的动态视图选择； 使用的技术包括AirComp（空中计算）实现低延迟嵌入聚合、基于梯度收敛分析的视图选择模型、批量大小、功率与去噪因子的一维搜索优化，以及贪心视图增添策略； 实验基于无线人体动作识别数据集（包含站立、成人/儿童行走、成人/儿童散步等五类动作）进行； 与全视图参与、基于传感噪声或AirComp噪声的筛选、信息互信息法以及无能耗惩罚的对比实验显示，所提方案在测试准确率上提升约2倍，训练周期可延长近94%，且在不同噪声和资源预算下均保持领先； 局限性包括对视图统计的在线缓存依赖、仅考虑单个轮次的决策可能忽略长期协同效应，以及在视图数目极大或噪声极高时的鲁棒性仍待进一步验证。

---

## 139. Beyond Repository Search: Using Knowledge Graphs to Support Semantic Discovery of Machine Learning Resources

**arXiv ID:** 2612.15608 | [PDF](https://arxiv.org/pdf/2612.15608v1)

**作者:** Aline Menin `[一作]` (Université Côte d’Azur), Catherine Faron `[通讯]` (Université Côte d’Azur)

**关键词:** `Human-Computer Interaction` `Graph`

构建了Datalens语义框架，用于对Web仓库（以Hugging Face为例）中的机器学习资源进行发现、探索与分析。 创新点在于整合OWL本体与SKOS词汇表，形成统一的知识图谱（KG），显式描述任务、来源、使用指标、许可证、推理与学术引用等多维度信息，支持多维度查询、推理和跨资源可视化探索。 技术手段包括RDF/OWL/SKOS/PROV‑O语义建模、xR2RML映射、SPARQL查询、可视化工具VENUS，以及外部标准URI对齐（Lexvo、GeoNames、SPDX等）。 使用的主要数据集是Hugging Face的公开API数据：968,167个数据集与2,812,643个模型，构建出约62,148,769条三元组的KG。 通过专家验证评估任务层级一致性，并通过一系列代表性SPARQL查询（多条件检索、任务生态探索、推理关系、社区采纳指标、仓库分析）展示系统功能；未给出与传统搜索引擎的定量对比，但KG查询性能可在数十秒内完成。 局限性包括：元数据不完整（任务、子任务、训练数据、学术引用覆盖率低）、仅覆盖单一仓库、缺乏跨仓库整合与自动化元数据抽取、以及对复杂实验配置和模型架构的细粒度描述不足。

---

## 140. ST-Crisis: A Diagnostic Benchmark for Spatiotemporal Grounding in Crisis Communication

**arXiv ID:** 2612.15514 | [PDF](https://arxiv.org/pdf/2612.15514v1)

**作者:** Do Thi Bich Ngan `[一作]` (University of North Texas), Lingzi Hong `[通讯]` (University of North Texas)

**通讯引用:** 886 | [OpenAlex ID](https://openalex.org/A5042239927)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Time Series` `Benchmark`

本文构建了 ST‑Crisis 基准数据集并提出诊断式 RAG 评估框架，以测试 LLM 在危机情境下的时空推理与信息检索能力。 创新点在于将情境感知帖子进行时空增强并配对需求查询，形成可评估检索与生成时空一致性的完整数据集，并通过分解语义、空间、时间信号的 RAG 模型进行系统诊断。 技术手段包括使用多种开源 LLM（Llama、Mistral、Qwen）结合 RAG，加入空间与时间权重，LLM 文本规范化，以及 GPT‑4o‑mini 等评判器进行多维度评测。 数据集基于 IDRISI‑RE 的美国自然灾害推文（哈维飓风、加州野火、美国中西部洪水）经过时空标注与归一化后构成 ST‑Crisis。 通过对比 Vanilla‑RAG、Temporal‑RAG、Spatial‑RAG 与 ST‑RAG 的检索准确率、MAE 及生成的可信度、相关性、事实性指标，ST‑RAG 在洪水场景下实现 Precision 0.79、Recall 0.35、F1 0.43，空间 MAE≈23 km、时间 MAE≈29 h，优于传统检索方法。 局限性包括场景覆盖有限、时空参数预设且受隐私保护约束、时间紧迫性简化、LLM 知识截止问题以及缺乏多模态与动态更新能力。

---

## 141. Digital Transformation of Blockchain Technology Through Design Science Research in Information Systems

**arXiv ID:** 2612.16180 | [PDF](https://arxiv.org/pdf/2612.16180v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 142. Recurrent Neural Network Architectures for Predicting Microstructure Evolution in Laser-Based Additive Manufacturing

**arXiv ID:** 2612.16487 | [PDF](https://arxiv.org/pdf/2612.16487v1)

**作者:** Mads Sørensen `[一作]` (Technical University of Denmark), Sankhya Mohanty `[通讯]` (Technical University of Denmark)

**关键词:** `Machine Learning` `Generation` `Convolutional Neural Network` `Recurrent Neural Network` `Auto Encoder` `Image` `Time Series` `Sequential` `Physics Related`

本文提出一种多阶段框架，利用U‑Net编码器压缩空间维度，再用ConvLSTM或PredRNN等递归卷积网络对微结构演化进行时空建模，从而实现激光基金属增材制造过程下一步微结构的精准预测。 创新点在于：①首次将U‑Net与递归卷积网络相结合，既保留细粒度空间信息，又实现长时序的动态记忆；②针对金属AM的空间温度梯度特性，设计了二维切片输入与时间窗口采样策略；③通过物理加权误差指标专门评估固化前沿区域的预测质量。 使用的技术包括：U‑Net编码器/解码器、ConvLSTM、PredRNN、MLP基线、AdamW + CosineAnnealingWarmRestarts训练策略、物理加权误差计算，以及基于FEM‑PF模拟的合成数据。 数据集为Inconel 625单轨道激光熔化的多物理场FEM‑PF模拟结果，共24个时间步，3D体积经切片得到94个(x,z)二维切片，输入11通道（IPF+温度），目标10通道（IPF+晶粒起源），共约2 1000个样本。 与基线(Base‑MLP)和仅使用U‑Net的非递归模型相比，(U‑Net)-PredRNN在全局MSE上达到1.72 × 10⁻³，(U‑Net)-ConvLSTM略高；在固化前沿误差上两者表现相近。深度d=5的U‑Net反而降低精度，时间窗口J对性能影响有限，说明任务更受空间模式约束。 局限性包括：①仅基于模拟数据，缺乏实验验证，难以直接迁移到不同材料或工艺参数；②将3D体积降为2D切片，忽略纵向演化特征；③模型仅训练为一步预测，长时序推断误差积累明显；④物理加权误差权重需要针对不同工况手动调整。

---

## 143. Enhancing Reinforcement Learning for Autonomous Driving with Outcome-Related Reward Shaping

**arXiv ID:** 2612.16215 | [PDF](https://arxiv.org/pdf/2612.16215v1)

**作者:** Siyuan Chen `[一作]` (University of Tokyo), Lei Ma `[通讯]` (University of Tokyo)

**关键词:** `Machine Learning` `Autonomous Driving` `Reinforcement Learning` `Transformer` `Sequential` `Benchmark`

设计了一种基于经验结果的奖励塑形方法ODSE，利用参考轨迹的终极结果学习状态评估，并通过潜能差(PBRS)将其融入强化学习奖励，提供密集的训练信号； 创新点在于把终极结果当作监督目标，学习到的状态评估（ODSE）与潜能差相结合，成功将稀疏的终极信息转化为密集、可控的奖励信号，弥合语义近似与真实物理结果之间的鸿沟； 使用强化学习框架（PPO、SAC）、潜能差奖励塑形（PBRS）、Transformer Encoder+MLP的记忆模块用于学习ODSE、CARLA 0.9.13仿真环境、VLM‑RL benchmark以及对比实验与消融分析； 使用CARLA 0.9.13生成的VLM‑RL benchmark，包含五个城镇地图、20辆自动驾驶车辆、动态生成路径的实验数据集； 在VLM‑RL benchmark上与四种先进奖励方法（ChatScene、REvolve、LORD、VLM‑RL）以及原始本地奖励进行对比，评估指标包括平均速度、路段完成数、总行驶距离、碰撞率、碰撞速度和成功率。实验显示，MEM‑SAC（ODSE+PBRS）在成功率、路段完成、总距离等方面均优于对手，并提升了样本效率和鲁棒性； 主要限制是实验仅在CARLA+VLM‑RL基准上验证，缺乏对其他仿真器或真实数据的迁移性评估；对ODSE动态变化对训练过程的具体影响机理尚未完全理论化；在极端稀疏奖励设置下改进有限。

---

## 144. Emelia: An Exploration-Mastery-Distillation Loop for Generalizable Humanoid Locomanipulation

**arXiv ID:** 2612.16207 | [PDF](https://arxiv.org/pdf/2612.16207v1)

**作者:** Tongye Xu `[一作]` (Zhejiang University), Yue Wang `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Diffusion model` `Knowledge Distillation` `World Model` `Sequential`

提出 Emelia 循环，通过探索-掌握-蒸馏三阶段共同扩展目标导向的参考库和政策，实现全向人形机器人定位操控。 将每一次成功的探索轨迹转化为闭环可执行参考，并通过过程检查保证行走质量；引入 diffusion world-action 模型加速 OOD 探索。 探索者使用 diffusion world-action 模型与未来状态预测；掌握者采用 PPO 进行参考跟踪；蒸馏使用 DAgger；实现过程检查与细化，训练环境为 Isaac Gym / MuJoCo，部署使用 SONIC 解码器。 以 ULTRA 开源的 651 条 retargeted clip 为种子库，随后在 Isaac Gym 生成 8,211 条新参考；在 Unitree G1 真实机器人上进行评估。 与仅使用目标检查的循环和直接 BC 进行对比，Emelia 在 OOD 任务成功率从 52.9% 提升到 77.9%；在 Unitree G1 上 122/128 试验无摔落，sim-to-real 0 摔落 95.3% 成功率。 依赖手工设定的过程检查阈值，扩展至更复杂多任务时需进一步调优；目前仅在单一机器人硬件上验证，跨机器人或更高维度控制的通用性仍待验证。

---

## 145. Do VLMs See Space Beyond Their Own Viewpoint?

**arXiv ID:** 2612.16701 | [PDF](https://arxiv.org/pdf/2612.16701v1)

**作者:** Jing Mi `[一作]` (University of Padova), Lamberto Ballan `[通讯]` (University of Padova)

**关键词:** `Computer Vision and Pattern Recognition` `Benchmark` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

提出了ORBIT-3D基准，评估视觉语言模型在视角之外的空间推理和对象/部件中心关系的能力。 创新在于结合独立头部旋转与系统化摄像机采样，能够区分视角中心、对象中心、头部中心和身体中心的空间关系，并通过交叉视角正确率衡量模型的泛化。 使用Blender构建合成场景，设计位置与方向两类Yes/No问答，采用Acc、VC@k、HPA/BPA/CPJA等指标，并对多种VLM进行线性和MLP探针分析。 自研的ORBIT-3D数据集（25.9k图像、241.9k问答），涵盖水平与垂直场景、10类目标物体、3个参考物体以及多种摄像机视角和头部姿态。 通过Acc/VC@10与随机、盲目基线及多款公开/专用空间推理模型对比；顶尖商用模型Gemini-4-Argon在对象中心准确率接近人类，但跨视角和部件中心的准确率仍落后；开源模型普遍低于偶然水平。 主要局限是多数模型对部件中心关系的理解不稳定，跨视角和头部旋转的泛化差；基准仅基于合成场景，可能无法完全映射到真实世界；部分评估指标对极端边界情况处理有限。

---

## 146. Flow Model Post-Training as Representation Distribution Matching

**arXiv ID:** 2612.16508 | [PDF](https://arxiv.org/pdf/2612.16508v1)

**作者:** Lan Feng `[一作]` (EPFL), Marco Pavone `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Video` `Autonomous Driving` `Robotic Intelligence` `Representation Learning` `Flow-based Model` `Diffusion model` `Reinforcement Learning` `World Model` `Image` `Text`

提出了一种统一的后训练框架 RDM（Representation Distribution Matching），通过在固定特征空间中匹配奖励加权分布来给样本提供更新方向，无需梯度或采样似然，应用于视觉生成、视频生成、世界模型、闭环驾驶与机器人/人形控制。 核心创新在于：①将奖励加权目标视为分布匹配问题，利用核方法在特征空间中推导样本方向；②提出组内匹配与组内选择机制，尤其在闭环控制中按状态聚集样本；③将多种现有方法（DiffusionART、DiffusionNFT、DrPO、Flow‑GRPO、FPO++ 等）统一为该匹配框架的特例；④在多任务、多模型上实现性能提升。 技术手段包括：流模型的速度场学习、核最大均值差距（MMD）或漂移场匹配、线性/高斯/漂移核、特征映射（如自监督编码器、生成器潜在空间、文本/图像流特征）、组内选择/组内方向推导、回归更新（Tilt Matching/DiffusionART 风格）以及对闭环控制的状态组装与优势估计。 使用的数据集与任务包括：
- 文本到图像：SD3.5‑Medium、FLUX.1‑dev 与 GenEval 2212 评价图像；
- 文本到视频：Wan2.2‑TI2V‑5B、Wan2.2、FLUX.1‑dev 以及 VideoReward 评估；
- 世界模型：Cosmos3（Nano/Super）在 Physics‑IQ 评估；
- 闭环驾驶：基于 2B 参数的 Alpamayo‑like VLA 策略与 441 真实测试场景；
- 机器人抓取与轨迹：RoboMimic（Can、Square）和 DexMimicGen（Box Cleanup、Tray Lift、Threading）；
- 人形运动跟踪：Unitree G1 在 BeyondMimic 环境下的 LAFAN1 七个动作。 与同类方法比较：在 SD3.5‑Medium、FLUX.1‑dev、Wan2.2、Cosmos3、驾驶、抓取与人形跟踪等任务上，RDM 取得了显著优势：
- SD3.5‑Medium 总奖励提升 59.7%，FLUX.1‑dev 14.1%；
- Wan2.2 VideoReward 从 -1.59 提升至 0.52（相较 DiffusionART 0.22）；
- Cosmos3‑Nano/​Super Physics‑IQ 评分提升 2.4–4.8 分；
- 驾驶 km/AF 从 1.89 增至 2.75（相较 DiffusionNFT 等为 1.98）；
- 抓取成功率与 FPO++ 对比提升 0.99→0.986（Can）和 0.54→0.637（Square）；
- 人形跟踪零噪声评估在 197M 步时已超过 295M 步的 Gaussian PPO 与 FPO++。 局限性：
- 需要为每个任务手工挑选合适的特征映射与核函数；
- 对闭环控制而言，组内更新依赖可复现状态或具有优势估计的评估器；
- 在高度非线性或高维奖励空间中，分布匹配的近似误差可能导致方向不准确；
- 训练过程中仍需大量采样与缓存，计算成本与实现复杂度相对较高。

---

## 147. CoMeL: Core Entity-Driven Medical Knowledge Extraction with Large Language Models

**arXiv ID:** 2612.16005 | [PDF](https://arxiv.org/pdf/2612.16005v1)

**作者:** Linkun Feng `[一作]` (Guizhou University), Hui Li `[通讯]` (Guizhou University)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Biomedical Data`

提出了一种无训练的框架CoMeL，用核心实体驱动的子图扩展和三阶段评估自动构建医学知识图谱； 1）核心实体驱动的子图生成实现高效适应；2）三阶段评估（关系消歧、语义一致性、实体类型验证）显著提升事实准确性；3）将LLM与聚类融合进行知识融合，提升覆盖率； 基于大语言模型（CoROM-base作为嵌入模型）、链式思维（CoT）提示、嵌入检索、聚类与LLM融合、三阶段评估流程； 四个数据集：CMeIE（单一关系），Pediatrics（单一关系），CDR（44类关系），ADE（16类关系，自构）； 与ChatIE、EDC、CodeKG三种基线在EM/PM/SM/Mean等指标下进行对比。CoMeL在多关系数据集上平均提升5.82% F1，单关系数据集接近或略逊，但在多关系数据集上大幅领先； 需手动设定核心实体数与子图扩展路径数，参数敏感；评估框架仍依赖LLM语义理解，无法完全保证提取结果正确性。

---

## 148. Point or Abstain: A Benchmark and Training-Free Method for Part Grounding with LVLMs

**arXiv ID:** 2612.16058 | [PDF](https://arxiv.org/pdf/2612.16058v1)

**作者:** Yelin Heo `[一作]` (Korea University), Daekyum Kim `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Benchmark`

创建了PartCan基准并提出PAGER方法，实现了视觉部件定位与不定位的开放式判定。 创新点在于引入人类验证的部件不可定位标签、三种判定状态以及训练无关的groundability-aware拒绝门。 采用大视觉语言模型（LVLM）的注意力+是/否logit门与DINOv3视觉对应进行候选点定位并融合判定。 基于PACO‑LVIS构建的数据集PartCan，包含PG、OU、PU三种情况，400条匹配测试集。 与POP、POP+Margin Gate及多种基线对比，PAGER在PPA与PU拒绝率上分别提升10–12%和>30%，综合Avg‑PU最高达62%。 局限在于仅使用单一支持点、缺乏跨语言评估、对复杂遮挡与视角仍易误判，且需手工标注PU样本。

---

## 149. GeoRefiner: Geometry-Conditioned Plug-and-Play Action Refinement for Vision-Language-Action Models

**arXiv ID:** 2612.16438 | [PDF](https://arxiv.org/pdf/2612.16438v1)

**作者:** Haijier Chen `[一作]` (Wuhan University), Jiayu Chen `[通讯]` (University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Image` `Video` `Text` `Multimodality`

提出了GeoRefiner，一种几何条件化的插件式动作细化框架，可在不修改或重新训练基准VLA模型的前提下，基于任务相关几何信息对其产生的动作进行有界残差校正 创新点在于将几何信息作为下游细化模块的输入，解耦于基准模型，实现跨架构复用，并通过三阶段训练实现轻量级适配 使用DINOv2视觉编码、CLIP文本编码、QFormer区域查询、Transformer注意力、门控残差细化以及三阶段训练（几何预训练、完整细化训练、适配器微调） 在COLOSSEUM、MimicGen、LIBERO-Plus等仿真基准以及Franka与AgileX Piper实机平台上进行评测，使用两视图RGB、机器人状态与任务指令等数据 与π_0.5、FastWAM、WMPO、BridgeVLA、OpenVLA‑OFT等基准模型对比，GeoRefiner在环境扰动和细粒度任务中平均提升约10–15%成功率，且仅需微调约0.9M参数即可适配新系统 局限在于仅处理基准VLA已生成的任务意图一致的动作细化，对高层语义规划错误无修正作用，且对极端视觉噪声或结构变化的鲁棒性仍有限

---

## 150. Recurrent Vision in Parallel: Spectral Convolutional State Space Models

**arXiv ID:** 2612.15938 | [PDF](https://arxiv.org/pdf/2612.15938v1)

**作者:** Drew Linsley `[一作]` (Brown University), Thomas Serre `[通讯]` (Brown University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Convolutional Neural Network` `Recurrent Neural Network` `Transformer` `Image` `Video`

提出了将卷积递归升至频域的谱卷积状态空间模型（sCSSM），实现高维视觉数据的可并行递归处理。 核心创新在于通过傅里叶变换将卷积转为点乘，消除卷积递归的核尺寸爆炸和时间步长线性开销；sCSSM可作为自注意力的可插拔替代，并可与Mamba、GDN等现代SSM电路无缝组合。 使用状态空间模型框架、离散时间线性递归、离散傅里叶变换、并行扫描算法，以及JAX/Flax与PyTorch实现。 在PathFinder/PathTracker视觉推理任务、ImageNet-1K图像分类、VideoPhy-2视频生成基准上进行评估。 与标准Transformer、Mamba、GDN、ConvS5等模型比较，sCSSM在步时间/参数/准确率上实现新的Pareto前沿：在视觉推理任务中接近人类水平；在ImageNet中用约一半参数匹配更大Transformer；在VideoPhy-2上LoRA版本提升物理一致性得分并降低可训练参数。 局限性包括对边界条件（循环卷积）假设的依赖，可能不完全贴合实际视觉系统；在非常长时间步或极大模型规模时仍受硬件并行极限限制；并且在静态图像任务中依赖多帧重复输入来激活时序递归，需进一步验证。

---

## 151. From Monolithic Optimization to Deterministic Governance: The Main Driver and Trust Guarantee for Stably Exceeding Experts in Agentic GraphRAG

**arXiv ID:** 2612.16401 | [PDF](https://arxiv.org/pdf/2612.16401v1)

**作者:** Jianfeng Ye `[一作]` `[通讯]` (Zhuhai National Taxation Bureau), Jianfeng Ye (Zhuhai National Taxation Bureau)

**关键词:** `Artificial Intelligence` `Retrieval` `Explainability and Interpretability` `Graph Neural Network` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph`

本文在税务法规知识图谱上实现了高精度检索与推理，通过轻层自检与重层独立验证两层体系，稳定超过专家的答案。 创新点在于将检索经验外部化为可审计的规则文件 notes.md，形成确定性治理，并通过独立验证机制提供可交付、可审计的答案。 采用 GraphRAG、LangGraph Agent、Neo4j Cypher、DeepSeek LLM 与 Harness 运行时，构建了两层检索-生成-验证流水线。 数据集包括约 5,025 篇全国、3,239 篇广东、67 篇深圳的税务法规文本，1,993 条官方问答作为黄金标准，随后抽样 100 条进行评估。 通过两阶段评估框架（准确率与多维质量超越专家）比较，轻层和重层分别达 95% 与 96% 的准确率，且在多维度指标上均高于专家，验证了确定性治理与独立验证的有效性。 局限性在于治理规则仍需手工编写，无法完全覆盖所有领域知识；独立验证对已确定规则之外的错误识别有限；以及评估样本规模与领域局限导致泛化性受限。

---

## 152. WorldWithin: Native 3D Scene Generation in World Space with Video Diffusion Priors

**arXiv ID:** 2612.16406 | [PDF](https://arxiv.org/pdf/2612.16406v1)

**作者:** Zeyi Zheng `[一作]` (Shanghai Jiao Tong University), Ran Yi `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Score-based Model` `Gaussian Splatting` `Video` `Image`

训练了一个在世界空间中生成持久3D Gaussian场景的模型，同时支持摄像机条件视频生成； 创新点在于：①使用像素未对齐的场景寄存器与视频令牌共存于Transformer中，保持持久场景状态；②通过结构化初始化与渲染细化实现可学习的3D Gaussian场景；③利用视频扩散评分进行四步蒸馏，使推理仅需3秒； 采用的技术包括：DiT视频扩散、3D Gaussian Splatting、可学习场景寄存器、结构化初始化、渲染细化、寄存器级Dropout、视频扩散评分与分布匹配蒸馏； 训练数据来自 RealEstate10K 与 DL3DV-10K，评估则使用 RealEstate10K 测试集、DL3DV 保留集以及 Common200 单图测试集； 在匹配相机协议下与 Director3D、Prometheus、SplatFlow、FlashWorld 等方法比较，使用 Q-Align IQA、CLIP-IQA+、CLIPScore、PhotometricConsistency、3DConsistency 等指标，WorldWithin 在 3D/光度一致性上表现最佳，且仅使用 0.38M Gaussian、3 秒推理； 局限性包括：固定的 Gaussian 预算可能不足以捕捉大型或复杂场景；仅支持静态 Gaussian，无法表示动态变化；对训练数据和先验的依赖较高。

---

## 153. DeepAM: Tropical Cyclone Intensity Forecasting via Storm-Centered Angular-Momentum Field Learning

**arXiv ID:** 2612.16346 | [PDF](https://arxiv.org/pdf/2612.16346v1)

**作者:** Xiaoning Yu `[一作]` (University of Science and Technology of China), Bin Li `[通讯]` (University of Science and Technology of China)

**关键词:** `Machine Learning` `Transformer` `Optical Flow` `Time Series`

提出 DeepAM 框架，将 6–24 小时热带气旋强度和结构预测转化为以风暴为中心的角动量场演化，并在此共享状态下一致地诊断 Vmax、RMW 与 R_34。 创新点包括：① 采用风暴中心坐标的圆柱坐标系，保留气旋的径向、垂直和周期性方位结构；② 用单一物理状态（角动量场）统一预测强度与结构，避免多任务输出不一致；③ 在显式物理传输（advection）基础上引入圆柱 Transformer 进行残差闭合，既保持动力学可解释性，又让网络学习紧凑的不可解析残差；④ 通过联合场与标量监督实现更稳定、精确的训练。 技术细节：显式传输算子 𝒯 对角动量场进行风暴相对 advection；圆柱 Transformer（按径向、垂直、方位注意力）估计残差 τ；状态一致读出将角动量映射为 10 m 地面风场，从中诊断 Vmax、RMW、四象限 R_34；训练损失为 lead‑加权组合的场误差 + 标量 L1 误差。 数据集与实验：ERA5 分析字段用于初始化（t_0 与 t_-6），GraphCast 预报字段提供 kinematics，IBTrACS 为最佳轨迹标签；训练集 1980–2017 年，验证集 2018–2019 年，测试集 2020–2022 年（太平洋西部与东部），覆盖数百条气旋。 与基准（ECMWF‑IFS、FengWu、GraphCast、Pangu‑Weather、MSCAR、VQLTI）以及若干 Transformer 变体比较，DeepAM 在 12 h 与 24 h 的 Vmax MAE 下降至 2.83 m/s（为四步平均最优），在快速加强/弱化事件中 POD 提升 16%，FAR 降低 19%，CSI 提升 16% 以上；相比强对手提升 9–12% 的强度误差和 30–40% 的结构误差；ablation 明确表明显式传输贡献最大。 局限性：依赖上游预报（GraphCast/ERA5）的 kinematics，若预报误差累积会削弱后期精度；目前仅覆盖 6–24 h，延伸更长时间需改进上游预报或状态扩展；定位误差虽对结果影响不大，但仍需在实际操作中进一步验证；模型训练依赖大量历史数据，适用范围目前局限于北太平洋气旋。

---

## 154. AI Goes Mainstream: The Scaling Era and the Rise of Generative AI

**arXiv ID:** 2612.15820 | [PDF](https://arxiv.org/pdf/2612.15820v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 155. Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous Small-Model LLM Agent Workflows

**arXiv ID:** 2612.15580 | [PDF](https://arxiv.org/pdf/2612.15580v1)

**作者:** Abel Yagubyan `[一作]` `[通讯]` (Independent Researcher), Abel Yagubyan (Independent Researcher)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text`

比较小型开源 LLM 在固定预算下的多代理工作流程（辩论、生成‑评估、规划‑执行）与自一致性采样的准确率与成本。 提出成本匹配主导测试和价格折算阈值，量化不同成本单位（总标记、输出标记、能耗、价格）下的主导关系，并在硬题难度下检验多代理效果。 使用自一致性采样、多代理辩论、生成‑评估、规划‑执行框架，并配合种子自举置信区间、Holm 多重检验、GPU 能耗测量与建模。 使用 GSM8K、MATH（不同难度级别）、MMLU、MMLU‑Pro 工程子集、HumanEval 代码评测四类数据集。 通过成本匹配主导测试比较更便宜配置的准确性差异，并报告加权成本、价格比临界值；结果表明在相同或更低成本下，自一致性采样在所有任务上准确率不被多代理流程击败，尤其在硬题上无显著提升。 仅针对单一 4‑bit Qwen2.5‑3B‑Instruct 模型和有限任务；缺少工具/外部检验的批评者、开放式生成任务；能耗测量仅在单一 GPU 上；跨模型/跨运行漂移可能影响结论。

---

## 156. Building concordant, contamination-resistant synthetic replacements for private clinical LLM benchmarks

**arXiv ID:** 2612.15517 | [PDF](https://arxiv.org/pdf/2612.15517v1)

**作者:** David Talby `[一作]` (Pacific AI), Thadaka Kalyan Chakravarthy `[通讯]` (Pacific AI)

**关键词:** `Computation and Language` `Data Synthesis` `Benchmark` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data`

本文提出一种可复现、PHI‑free 的临床基准生成方法，并用它替换 MedHELM 的两项 ADHD 质量指标。 创新点包括：①基于临床文献的覆盖蓝图与硬边界筛选；②“硬‑但‑清晰”案例加权；③双提示评估（源提示与一页规范提示）衡量规范敏感度；④统一源信息生成标注规则与模型提示，防止定义漂移；⑤面向临床的四选项审阅流程确保标签正确无逆转。 技术主要是：①确定性基于规则的文本合成器；②覆盖面设计与场景拆分；③统计学样本量与 Wilson/MCC/宏 F1 报告；④双提示（源短句 vs 规范长句）与差值计算；⑤审阅员双人评议与自动边界检测。 使用的数据集为两套完全合成的 ADHD 质量基准 PQ26‑ADHDBehavior（父母训练推荐）与 PQ26‑ADHDMedEffects（药物副作用询问），共 2,136 条合成病历；原始私有基准仅用于对比。 比较方法：在 MedHELM harness 上对九个 LLM（Claude Opus 4.8、GPT‑5.4 mini、GPT‑5.6 Sol、Gemini 3.1 Pro Preview、Gemini 3.6 Flash、Gemini 2.5 Pro、Azure GPT‑4o‑mini 等）进行 1,068 条题目的准确率评估，并给出 95% Wilson 区间、平衡准确率、宏 F1 以及 MCC；实验显示 Claude Opus 4.8 在两任务中分别以 86.9% 与 99.5% 领跑；在 PQ26‑ADHDBehavior 任务上，前七名模型相差 5.3 分，后两名落后 10 分；在 PQ26‑ADHDMedEffects 任务上最高模型仅误 5 条。 局限性包括：①仅验证两项任务，缺少更广泛的多类/非准确性任务；②对比仅用源短提示，未完成双提示的实验结果；③缺少 per‑item McNemar 与 bootstrap 分析；④合成文本虽无 PHI，但与真实记录的真实性与噪声仍有差距；⑤对某模型（Gemini 2.5 Pro）在 MedHELM 原始基准上的评分差异未得到充分解释。

---

## 157. Mitigating Feature Suppression in JEPA through Temporal Discrimination and Difficulty Prediction

**arXiv ID:** 2612.16728 | [PDF](https://arxiv.org/pdf/2612.16728v1)

**作者:** Adarsh Kappiyath `[一作]` (University of Surrey), Lu Yin `[通讯]` (University of Surrey)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Robotic Intelligence` `Transformer` `Contrastive Learning` `Video` `Image` `Time Series`

在联合嵌入预测架构（JEPA）中加入自监督辅助任务，提升特征保留能力，尤其是对容易预测但不重要的特征的抑制。 创新点在于：① 统一的自监督框架，既能在有时间序列的视频中使用 Temporal Discrimination (TD) 也能在无时间序列的图像中使用基于对齐误差的 Corrective Attribute Recovery via Error (CARE)；② 这两种辅助任务均无需额外标注，只利用帧索引或对齐误差生成标签；③ 通过对齐误差的二分类来诱导模型保留被抑制的弱特征。 技术手段包括：JEPA 训练目标、对齐误差计算、TD 的邻近/远程帧二分类、CARE 的误差阈值化与二分类、联合损失（λ_temp、λ_care）以及线性/MLP 探针评估。 使用的数据集包括：BridgeData V2（真实机器人操纵视频）、Pong 与 Dino（游戏环境）、Colored MNIST 与 Shapes3D（属性保留测试）以及 ImageNet-1K（预训练与迁移学习）。 与 LeWM、MotionJEPA、SMWM 等基线比较；在 BridgeData V2 上，加入 TD+CARE 后，线性探针 NMSE 从 0.805 降至 0.532，MLP 探针 NMSE 从 0.480 降至 0.292，尤其在夹爪状态上提升显著；在图像属性上，CARE 使 Colored MNIST 的平均属性精度提升 3.16%，Shapes3D 提升 9.16%；在 ImageNet-1K 预训练下，线性分类精度从 77.69% 提升至 78.36%，并在多项迁移数据集上获得正向改进。 局限性包括：① CARE 依赖对齐误差与被抑制特征的相关性，若误差不携带足够信息则效果有限；② 两个辅助任务都需要调节超参数（λ_temp、λ_care、ρ、G）；③ 在某些任务（如部分迁移数据集）对齐误差或时间差异可能对模型帮助不大，甚至略有负面影响；④ 目前仅在有限的实验场景验证，泛化到更复杂或不同模态的场景尚未评估。

---

## 158. Towards Membership Inference on the Pretraining Data of Diffusion Language Models

**arXiv ID:** 2612.16080 | [PDF](https://arxiv.org/pdf/2612.16080v1)

**作者:** Yuanhong Huang `[一作]` (Beijing University of Posts and Telecommunications), Tao Qi `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Diffusion model` `Text` `Sequential`

提出 DL-MIA 框架，实现对扩散语言模型（DLM）预训练数据的成员推断。 创新在于结合扩散对齐的显著词选择与层级时间动态建模，统一灰盒与黑盒攻击，并在逆扩散轨迹上聚合显著性信号。 使用语义图 PageRank 选取显著词、逆扩散步骤追踪 token 概率、同义词偏好比较、层级信号聚合及归一化策略。 在 LLaDA、Dream、LLaDA‑2.0‑Mini 三个 DLM 上，使用 Wikipedia 与 WikiBook 两个基准数据集进行评估。 与 ARLM、图像扩散模型及前置微调 MI 等基线对比，DL‑MIA 在灰盒和黑盒场景下均显著提升 AUC（提升 3–17%）并在低 FPR 下获得更高 TPR。 局限性包括对极短或极长序列、极少掩码位置、以及高噪声或差分隐私防御的鲁棒性仍待进一步验证，且在更大规模或不同架构模型上的评估尚缺。

---

## 159. A Multimodal Interaction Design Agenda for Future Remote Patient Care Technologies

**arXiv ID:** 2612.15872 | [PDF](https://arxiv.org/pdf/2612.15872v1)

**作者:** Menglin Zhao `[一作]` (Northeastern University), Dakuo Wang `[通讯]` (Northeastern University)

**关键词:** `Human-Computer Interaction` `Agentic AI` `Multimodality`

提出了针对多模态远程患者护理技术的工作坊设计议程，旨在解决设计碎片化问题并聚焦于完整护理路径的协同。 创新性在于系统化地将护理路径拆解为五大主题，构建跨学科讨论与设计活动框架，并强调多模态信息流与责任共享。 主要使用多模态交互设计方法、AI助手、可穿戴传感、对话代理与情境卡驱动的设计活动。 未使用特定数据集，主要依托案例研究、情境卡与相关文献。 暂无实验比较或性能评估，工作坊聚焦于概念生成与共创，后续将通过白皮书与实践评估。 局限在于缺乏实证验证与定量评估，设计方案尚未在真实护理环境中检验其有效性与可行性。

---

## 160. Does machine learning on Raman spectra still need preprocessing? A benchmark from chemometrics to tabular foundation models

**arXiv ID:** 2612.15816 | [PDF](https://arxiv.org/pdf/2612.15816v1)

**作者:** Mario Koddenbrock `[一作]`, Erik Rodner `[通讯]`

**关键词:** `Machine Learning` `Convolutional Neural Network` `Transformer` `Tabular` `Biomedical Data` `Benchmark`

对多种机器学习模型（包括传统化学计量学、树模型、深度网络与tabular foundation model）在公开的拉曼光谱数据集上进行大规模基准实验，系统评估不同预处理流水线（共30种）对回归与分类任务的影响。 证明在拉曼光谱领域，模型选择对预测误差的影响远大于预处理选择；tabular foundation model（如 TabPFN、TabICLv2、Kumo-Tabular、RamanPFN）在未预处理的原始光谱上即可达到或超过其他模型；预处理对模型的提升取决于模型的弱点，包含 SNV 或散射校正的流水线在多数模型中表现最好；提出全局默认流水线（回归使用单纯 SNV，分类使用 baseline+SNV+average pooling），并给出每种任务的最佳选择策略。 使用的技术包括：固定参数的化学计量学模型（PLS、PCR、RIDGE、PCA-DA）、核方法（RBF SVM）、树模型（RF、GBM、XGBoost）、两种深度网络（DeepCNN、ReZeroNet）、四种 Tabular foundation model；预处理流水线由基线校正、平滑、导数、散射校正、SNV、平均池化、低维表示等步骤构成；交叉验证 (3-fold) 评估并在训练折内进行内部 CV 选择预处理；采用两因素 ANOVA、Friedman+Nemenyi 等统计检验。 使用 RamanBench v1 公开数据集：共 34 个回归任务（来自 14 个数据集）和 12 个分类任务（来自 11 个数据集），包括 Raman、NIR、mid‑IR、FT‑IR 等多种光谱类型，样本数从 14 到数千不等。 与“无预处理”做对比，结果显示：
• 在大多数回归任务上，tabular foundation model 在未预处理时已是最优或次优；
• 预处理对弱模型提升最大（例如 SVM、树模型），而对 TFM 的提升最小；
• 采用全局或模型族级预处理可以在无额外训练成本下显著优于无预处理；
• 通过在训练折内 CV 选择预处理的“按任务”方法能获得最高性能，但在小样本情形下仍有 19% 的失败率；
• 统计检验表明模型因素解释了约 70% 的误差变异，预处理仅约 8%。 局限性包括：仅使用公开实验室数据，缺乏现场或在线测量的场景；分类任务样本量相对不足，导致结果不够稳健；预处理流水线固定顺序和组合，未探索自学习或自适应预处理；模型超参数保持默认，未深入调优；仅评估了 30 种预处理组合，未覆盖所有可能的顺序或参数空间。

---

## 161. Gender-Aware Explainable AI for Parkinson's Disease Detection from Speech: A Speaker-Level Re-evaluation with Bias Mitigation

**arXiv ID:** 2612.16370 | [PDF](https://arxiv.org/pdf/2612.16370v1)

**作者:** Parisa Rostami `[一作]`, Aishwarya Fursule `[通讯]`

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Audio` `Biomedical Data`

研究基于语音的帕金森病检测，纠正先前录音级评估的偏差，采用说话人级拆分并系统评估性别公平与可解释性。 提出说话人级评估协议、性别公平审计、十种偏差缓解策略对比以及 SHAP 解释稳定性分析，解决数据泄漏与性别偏差问题。 使用特征选择（Extra‑Trees）、梯度提升（XGBoost、LightGBM）等多种模型族，结合性别条件标准化、重加权、约束训练、阈值校正以及 TreeSHAP 解释。 使用 UCI 252 说话人（共 756 条记录）的帕金森病分类数据集，包含 188 受试者患病、64 对照，三次持续元音 /a/ 录音。 通过 10×5 说话人级交叉验证与记录级拆分对比；XGBoost/LightGBM AUC 约 0.88，平衡准确率约 0.78；记录级拆分显著提升 AUC 约 0.92，显示泄漏；性别公平指标揭示男性特异性低、女性敏感性高。 受试者量小、健康男性样本极少导致置信区间宽；性别信息仅二元编码，无法区分生理性别与性别身份；模型仍受声学性别差异影响，未能完全消除偏差。

---

## 162. Efficient mmWave Perception for Through-Occlusion Robotic Retrieval

**arXiv ID:** 2612.16163 | [PDF](https://arxiv.org/pdf/2612.16163v1)

**作者:** Jiacheng Cheng `[一作]` (Yale University), Tara Boroushaki `[通讯]` (Yale University)

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Depth Estimation` `Convolutional Neural Network` `Reinforcement Learning` `Point Cloud` `Image`

本文提出了一套基于腕部毫米波雷达的机器人系统，能够在完全被遮挡的环境中实现目标物体的感知、定位与抓取。 创新点包括：①将强化学习（RL-Scan）用于主动选择毫米波雷达扫描位置，实现高分辨率穿透式感知的高效采样；②提出 OccGrasp 语义化的抓取候选生成与仿真验证，专为毫米波点云设计；③设计无参、参考无关的扫描终止准则，使系统在实际部署中可自适应停止。 使用的技术主要有：毫米波合成孔径雷达（SAR）感知、深度强化学习（PPO）、ResNet+U-Net 视觉网络、结构相似度（SSIM）与加权Jaccard 评价指标、基于 Otsu 阈值的前景分割、基于三角网格的抓取候选采样与仿真验证。 实验使用了 MITO mmWave SAR 数据集（48 个 YCB 物体）进行离线评估，并在 Franka Research 3 机器人上进行 220 次真实世界抓取实验，测试对象包括 11 种不同材质的可见与隐藏物体。 与全覆盖扫描、随机、顺序扫描、热点扫描等基线相比，RL-Scan 在图像质量与扫描时间上实现了最高的 AUC 与最低的时间到目标质量；在真实抓取任务中，RL-Scan+OccGrasp 的成功率 89.1% 与全扫描相当，但扫描时间平均降低约 55%（从 322 s 降至 145 s）。 主要限制包括：①对毫米波雷达的硬件依赖，需具备足够带宽与可移动天线；②对环境中金属或高反射物体的鲁棒性尚未完全验证；③扫描终止准则在极端遮挡或动态目标场景下可能出现误判；④系统对不同包装材料的反射特性差异需进一步适配。

---

## 163. SCALE3D: An Indoor Real-world Scene Dataset and Benchmark Beyond Room-scale

**arXiv ID:** 2612.16161 | [PDF](https://arxiv.org/pdf/2612.16161v1)

**作者:** Yiming Hao `[一作]` (SSE, CUHKSZ), Kun Zhou `[通讯]` (Shenzhen University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Point Cloud` `Mesh` `Benchmark`

构建了大规模全楼层室内扫描与对齐IFC模型的Scale3D数据集，并基准测试全楼层点云到CAD重建、语义/实例分割与平面图估计。 首次提供完整楼层扫描与精准对齐建筑模型，填补了室内大尺度场景数据缺口；同时提出多阶段管线实现扫描到结构化IFC重建。 采用两阶段语义分割、基于RANSAC/DBSCAN的几何分割、点云支持的结构细化以及IFC参数化导出；使用深度学习模型Sonata/PTv3。 使用Scale3D（81楼层178k㎡）和外部CV4AEC 2024数据集进行训练与评估；对比ScanNet、Structured3D、Scan-to-BIM等。 与现有方法相比，Scale3D基准下三维IoU最高达65.8%，F1@20cm 81.2%；在CV4AEC 2024上未调参实现55.4% IoU、76.5% F1@20cm，证明显著提升。 局限于仅建模建筑结构，未覆盖前景物体；对极大场景或多功能建筑的扩展及高效大规模网络仍需进一步研究。

---

## 164. A Kresling Origami Locomotor with Adaptive Control for Granular Terrain Mobility

**arXiv ID:** 2612.15687 | [PDF](https://arxiv.org/pdf/2612.15687v1)

**作者:** Tanmay Dokania `[一作]` (Georgia Institute of Technology), Yashwanth Kumar Nakka `[通讯]` (Georgia Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence`

设计并验证了一种基于Kresling折纸结构的三阶段步行机器人，并开发了基于抓地力估计的滑移感知自适应控制器，用以在不确定的粒子地形上实现可靠前进。 创新点在于将折痕折叠刚度纳入Kresling模型，利用缠线驱动实现三阶段步行并通过实时抓地力估计实现自适应滑移控制，从而在粒子地形上实现自我调节的行进速度。 使用折纸力学建模、缠线驱动舵机、Raspberry Pi 5与DYNAMIXEL执行器、IMU与张力传感器的融合感知、基于Kiefer–Wolfowitz梯度估计的自适应优化，以及运动捕捉进行实验验证。 未使用公开数据集，实验数据来自Instron材料测试机的载荷–位移曲线以及在含基岩粒子的粗粒地形上进行的滚动实验记录。 在粗粒地形上将滑移感知控制器与开环步态和黑箱优化器进行对比，结果显示其在速度、滑移率和能耗方面均优于对比方法；性能通过位移进展、滑移检测和正向张力功耗进行定量评估。 局限性包括模型简化导致对复杂粒子地形的预测不够精准、对传感器噪声和摩擦估计的依赖、需要对不同地形进行重新校准，以及在高速度或更大负载下性能可能下降。

---

## 165. Better at Tasks, Better at Self-Improvement? Controlling Collateral Regressions in Recursive Self-Improvement via Error Books

**arXiv ID:** 2612.16674 | [PDF](https://arxiv.org/pdf/2612.16674v1)

**作者:** Yizhuo Li `[一作]` (Harbin Institute of Technology), Dianbo Sui `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computation and Language` `Meta Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

研究了递归自我改进（RSI）中代理在自我改进时是否会变得更擅长自我改进，并提出了基于两账本（Gain/Loss）分解和Error Book的 ErrorBook‑RSI 框架，对 IMO‑Proof Grading 与 Peer Review 两大基准进行了验证。 创新点在于：① 引入噪声校准的两账本 Gain/Loss 分解，用以识别协同增益与回归；② 通过 Error Book 把回归与增益分离，单次外科修复保持增益的同时消除回归；③ 在任务层级与元层级都实现了此机制，克服传统单标量选择导致的“赢家诅咒”和回归失控。 使用的技术包括：LLM 自我编辑与提示、两账本统计、Error Book 构造、一次性外科修复、噪声校准门控、Docker + 静态 AST 检查、预注册配对实验与显式置信区间。 使用的数据集是 IMO‑GradingBench（812 个四分类证明评分题）和 Peer Review（711 篇 ICLR 论文），并分别划分训练/验证/测试子集。 与贪心选择和单标量门控进行比较；在 IMO‑GradingBench 上，ErrorBook‑RSI 达到 64.1% 的准确率，比基线高 3.6pp；在 Peer Review 上提升 1.7pp 准确率，减少 4.0pp 回归；元层级演化在未见父项上将回归损失降低 90%，并在零样本转移至 IMO 上取得 56.7% 的准确率，显著优于基线。 限制在于：需要可验证的真标签或判定器来分离回归与增益；评估结果存在波动，难以单跑归因；目前难以推广到无监督或开放式生成任务；长周期、不同模型或多文件环境下的稳健性仍待验证。

---

## 166. SoK: Shadow IT, Shadow AI, and the Shift from Artefact-Centred to Execution-Path Assurance

**arXiv ID:** 2612.16546 | [PDF](https://arxiv.org/pdf/2612.16546v1)

**作者:** Tooba Aamir `[一作]` (CSIRO), Chandra Thapa `[通讯]` (CSIRO)

**关键词:** `Cryptography and Security` `Review/Survey Paper`

对 Shadow IT 与 Shadow AI 进行系统化比较，并基于 AI-use 实例构建执行路径保证框架，阐明两者在驱动、风险与治理上的相似与差异。 创新点在于提出 AI-use 实例概念，将治理关注点从 AI 体系结构转向具体使用情境，并设计了面向 Shadow AI 的执行路径保证框架，以识别传统 Shadow IT 控制的不足。 主要使用系统化知识（SoK）方法、主题编码、文献综述与对照分析技术来综合归纳与对比 Shadow IT 与 Shadow AI 的理论与实践。 研究数据集为 87 篇文献，包含 55 篇 Shadow IT 相关研究、20 篇 Shadow AI/工作场所 AI 调研、6 篇技术 AI 安全论文以及 6 篇标准与治理指南，涵盖 2016‑2026 年的资料。 比较方法采用横向对照维度（定义、驱动、风险、治理控制）并进行归纳与差异化分析；虽然未给出定量性能指标，但框架通过案例演练展示了在传统 Shadow IT 控制与执行路径保证之间的适用性与差距。 局限性包括：Shadow AI 术语不稳定导致检索可能漏检；综述基于已有文献，缺乏实证数据与实地验证；框架尚未在真实组织中评估其可操作性与监控负担；对 AI-use 具体执行路径的观测与记录依赖于组织的技术可视化能力。

---

## 167. Structure-preserving and controllable molecular editing with reward-trained diffusion bridges

**arXiv ID:** 2612.16251 | [PDF](https://arxiv.org/pdf/2612.16251v1)

**作者:** Yuanxin Zhuang `[一作]` (Hong Kong University of Science and Technology), Hui Xiong `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Drug Discovery` `Graph Neural Network` `Diffusion model` `Reinforcement Learning` `Graph` `Biomedical Data`

构建了一种基于离散扩散桥的分子编辑器 BridgeRL，能够在满足指定属性目标的同时可控地保留源分子的结构。 创新点在于引入可逆的离散扩散桥、权重桥策略优化（WBPO）以及偏好条件 WBPO（PC‑WBPO），实现了仅凭源分子和编辑指令即可学习编辑，并可动态调节保留度与属性提升的权衡。 采用图神经网络编码器、离散扩散桥、重源采样、基于优势的强化学习（WBPO）以及多目标偏好嵌入等技术。 使用公开的 MolEdit‑Instruct（约 3.8M 单属性编辑样本）和 C‑MuMOInstruct（约 762K 对齐编辑样本）两大数据集进行预训练和微调。 在 MolEdit‑Instruct 与 C‑MuMOInstruct 的四种评估设置中，BridgeRL 在联合属性与结构保持成功率上均超过 14 种基线；单属性成功率达 67.05%（相较于 ChatMol 的 44.67%），并在未见化学骨架上展现更高的迁移性能。 局限在于对极端属性组合或完全新颖分子构型的泛化仍有限，并且需要较高算力完成多轮生成和优化。

---

## 168. Finding Your Mastery Frontier: Prerequisite Graphs for Shorter Cold-Start Placement on Generated Course Ontologies

**arXiv ID:** 2612.15994 | [PDF](https://arxiv.org/pdf/2612.15994v1)

**作者:** Cheng Arn David Goh `[一作]` `[通讯]` (University of Toronto), Cheng Arn David Goh (University of Toronto)

**关键词:** `Artificial Intelligence` `Recommendation System` `Graph`

本文提出一种基于先决关系图的冷启动放置方法UMQS，并配套生成课程结构与题库的管道。 创新点在于将问题选择视为对整个掌握前沿的不确定性进行最小化，能够一次回答揭示多条可能路径，并结合基于证据的课程导航与人工审核的生成流程。 技术包括贝叶斯信念更新（近似为高斯分布）、信息增益最大化的UMQS算法、POMDP形式的文档导航器、程序化结构与覆盖检查，以及教师人工审核。 使用了三门生成课程图（MAT1856、CSC2515、CG3207，分别包含25、72、34个技能）进行仿真评估，并在一份机器学习教材上检验导航效率。 与独立节点选择基线对比，UMQS在三门课程上平均减少了24.1%–35.3%的问题数，前沿释放精度与召回率变化不到0.1个百分点，证明了效率提升且保持准确性。 局限在于仅使用模拟数据；缺乏真实学习者反应、心理测量验证和多位评审；课程覆盖仅三门，且对问答库的完整性与噪声敏感。

---

## 169. ShotFix: Agentic Tree Search for Multi-Shot Video Generation

**arXiv ID:** 2612.16083 | [PDF](https://arxiv.org/pdf/2612.16083v1)

**作者:** Hyomin Kim `[一作]` (Korea University), Sungwoong Kim `[通讯]` (Korea University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Agentic AI` `Vision Language Model` `Large Language Model` `Prompt Engineering` `Video` `Image` `Text`

设计并实现了一套无训练的多代理框架ShotFix，通过对每个视频片段的树形搜索修正（re‑pair）来实现多镜头视频生成； 创新点在于：①将失败修正建模为对不同输入（提示、关键帧、参考图等）的多分支搜索；②利用VLM构建四个代理（Evaluator、Proposer、Selector、Connector）在全局树记录上进行推理，提前排名待执行修正；③通过Connector在镜头间同步对象、地点与状态以提升跨镜头一致性。 技术包括：Gemini 3.8 Flash、Gemini 3.1 Flash Image 与 Gemini Omni 1.2 Flash 作为图像/视频工具；Gemini 3.8 Flash 作为评估器和代理推理；VLM驱动的评估、建议、选择与连接器逻辑；树搜索与局部/全局记录管理。 使用30个四镜头脚本，来自 MSAVBench；为每个角色生成参考图像（Gemini 3.1 Flash Image）；通过MSVBench 与 EntityBench 的评估指标进行量化。 与 HoloCine、Single-pass、ViMax、AniMaker、VQQA、EvoState 以及 Best‑of‑N 采样等基线对比。ShotFix 在故事-视频对齐（89.5 vs 86.8）、跨镜头一致性（Scene 74.6 vs 44.0）以及运动质量（87.7 vs 85.7）上均优于对手，并且在相同剪辑预算下更高效（$13.36/脚本）。 受限于现有图像/视频工具和评估器：若工具无法避免的缺陷或评估器误判，修正仍会失败；修正策略仅针对输入而非工具选择，需进一步扩展。

---

## 170. Efficient Three-Party Function Secret Sharing for Secure Transformer Inference

**arXiv ID:** 2612.16294 | [PDF](https://arxiv.org/pdf/2612.16294v1)

**作者:** Yizhen Jiang `[一作]` (National University of Defense Technology), ShaoJing Fu `[通讯]` (National University of Defense Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了一种高效的三方函数秘密共享（FSS）框架，用于安全Transformer推理，支持DPF和DCF，直接输出加法共享。 创新点在于引入(t,u)角色不变性、两种相对校正词和精确的post重构，实现单遍GGM树且无需多路径或转换，显著降低离线预处理和在线通信。 技术包括三方FSS、RSS、GGM树遍历、分布式点函数（DPF）与分布式比较函数（DCF）、DReLU、LUT等非线性协议，并在半诚实模型下实现。 使用BERT-base、GPT2-base和Llama2-7B模型，评估在GLUE（QNLI、RTE、STS-B）、WikiText-103和Lambada数据集上进行推理准确性和性能对比。 在与SIGMA、Mosformer、PUMA等基准比较中，在线速度提升2.3×/14.4×，离线通信减少到原来的1/193.9，尤其在Llama2-7B上预处理时间缩短85.2×，整体推理效率显著优于现有方案。 主要局限包括仍需要大量离线随机材料（如97 GB通信、30 min传输），批量化与恶意安全性未实现，适合定期推理而非高吞吐量实时服务。

---

## 171. Human Demonstrations and RL Data Yield Different Chunking Effectiveness: Activity Sparsity as a Key Indicato

**arXiv ID:** 2612.15903 | [PDF](https://arxiv.org/pdf/2612.15903v1)

**作者:** Minzhe Guo `[一作]`, Junshan Zhang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Reinforcement Learning` `Diffusion model` `Sequential`

研究在不同任务与控制接口下，采用人类演示与RL生成数据训练的动作分块策略在更大chunk大小下的表现差异。 发现人类–RL性能差距，并将动作稀疏度（Mean Inactive Dimensions与Hoyer稀疏度）确立为分块效果的关键指标，将其解释为结构性无活动性导致的开环误差累积。 使用Diffusion Policy、ACT以及图像基策略，并通过MID、Hoyer稀疏度、相关性与可区分性分析来评估数据结构与分块效果的关系。 实验基于Robomimic（Lift、Can、Square）和Franka Kitchen的多种数据集，包括人类演示、SAC、PPO、RLPD等RL生成轨迹。 通过比较不同(chunking)配置下的成功率，发现人类训练的策略在增大chunk时保持或提升性能，而RL训练的策略普遍下降；稀疏度指标与分块效果呈显著正相关。 局限在于实验仅在仿真环境中进行，未覆盖其他动作表述、遥控接口、规划器生成数据及真实机器人验证。

---

## 172. Real Revenue, Not Yet Advantage: A Three-Lens Assessment of Quantum Computing's Commercial Readiness

**arXiv ID:** 2612.16533 | [PDF](https://arxiv.org/pdf/2612.16533v1)

**作者:** Ming-Fong Sie `[一作]` `[通讯]` (Chung Yuan Christian University), Ming-Fong Sie (Chung Yuan Christian University)

**关键词:** `Computers and Society` `Tabular` `Review/Survey Paper` `Finance Related` `Physics Related`

评估量子计算的商业成熟度，提出结合技术、应用与商业证据的三镜头框架，并对公开上市的纯量子公司进行收入与技术水平细分。 创新点在于将逻辑量子比特的误差纠正指标、应用优势评估和商业收入分类三者统一为可操作的框架，并对政府采购与资本投入进行系统性对比。 使用的技术包括逻辑量子比特的编码率、码距、误差检测/纠正类型、后选取（postselection）以及基于同类问题的量子加速证据；同时构建了技术、应用、商业三维成熟度等级。 使用的数据集来自公开财报（8‑K、10‑Q等）、同行评议论文与预印本、美国商务部与DARPA等政府采购与资金文件，以及公司现金与烧钱率的财务报表。 通过构建技术层T0–T4、应用层A0–A3、商业层B0–B3的矩阵，对七家上市纯量子公司进行对比，结果显示大多数公司停留在T1‑B1水平，尚未实现商业优势；在技术上最多采用后选取或错误检测，应用上主要集中在加速理论不足的优化问题。 限制包括：依赖公开披露，缺乏细粒度收入分配；技术成熟度评估存在主观判断；仅覆盖上市纯量子公司，未纳入大型技术公司或私营企业；样本在2026年为快进行业的快照，未来动态需持续更新。

---

## 173. Thinking is Talking: Looped Transformers Natively Support Latent Communication

**arXiv ID:** 2612.16395 | [PDF](https://arxiv.org/pdf/2612.16395v1)

**作者:** Jiaheng Chen `[一作]` `[通讯]` (Harbin Institute of Technology), Jiaheng Chen (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文研究了循环 Transformer 中的本地潜在通信（Native Latent Communication），展示了在不额外训练或对齐的情况下，直接利用循环接口在模型实例之间转移隐藏状态，从而实现信息共享。 创新点在于揭示循环 Transformer 本身的循环接口即可作为跨实例通信通道，提供跨深度鲁棒性、无需文本生成且可高效协同推理的全新合作方式。 采用了直接、加性、投影三种循环接口设计，并通过消息增益（message gain）和信息恢复（recovery）指标评估通信效果；在多发送器场景下实现状态直接转移；在推理任务中与 TextMAS、LatentMAS、StateBridge 等方法做对比。 实验使用了符号两跳映射任务、自然语言证据传递任务（RACE、MCTest、HotpotQA、QASPER）以及推理基准（ARC-C、GSM8K）。 通过与全文本、无消息和随机消息基线对比，显示在 RACE 上 Ouro‑2.6B 通过本地潜在通信达到 89.94% 的准确率（接近 91.41% 的全文本），跨深度保持 1–2pp 的稳健性；在推理任务中，本地通信在不增加 GPU 时钟且生成 10% 更少 tokens 的前提下，提升整体准确率，并落在 Pareto 前沿。 局限性包括：对特定循环 Transformer 结构依赖较强；不同接口设计（如投影递归）通信效果差异显著；需要接收端具备足够计算预算；尚未在更大规模、多模型异构或更复杂多代理系统中进行验证。

---

## 174. Showing Its Hand: Gradient Inversion Attacks Against Vision-Language-Action Models

**arXiv ID:** 2612.15873 | [PDF](https://arxiv.org/pdf/2612.15873v1)

**作者:** Fei Wang `[一作]` `[通讯]` (University of British Columbia Okanagan), Fei Wang (University of British Columbia Okanagan)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Video` `Text` `Multimodality` `Time Series` `Sequential`

研究并评估了梯度逆向攻击在视觉-语言-动作（VLA）模型上的可行性，提出了行动通道攻击方法并系统性评估了不同设置下的数据泄露情况。 提出首个针对VLA模型的行动通道梯度逆向攻击，构建分层梯度攻击“梯子”以逐步揭示保护障碍，并系统评估了隐私泄露与防御的细粒度差异。 利用分析式梯度读取技术、根搜索求解隐秘噪声和时间、分块动作检索、混合精度处理以及低秩适配器等技术。 在真实工业机器人SO‑101数据、π₀/SmolVLA 真实演示以及 Libero 模拟基准等多种任务和机器人数据上进行实验。 通过与梯度匹配（DLG/IG）和优化式攻击等对比，行动通道攻击在大模型与多步批量、低秩适配器等不同设置下能够精确恢复状态、时间和动作；性能差异被系统量化，表明在大多数场景下攻击成功率远高于传统方法。 受限于仅评估单样本梯度、缺乏更广泛的任务与机器人多样性、对混合精度和低秩适配器假设的依赖，以及未覆盖所有潜在防御手段等。

---

## 175. Alcor: CPU-Assisted Hot-Expert Load Balancing for Distributed MoE Inference

**arXiv ID:** 2612.16088 | [PDF](https://arxiv.org/pdf/2612.16088v1)

**作者:** Tian Pan `[一作]` (Baidu (China) Co., Ltd.), Dou Shen `[通讯]` (Baidu (China) Co., Ltd.)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text` `Sequential`

Alcor 在多 GPU MoE 推理中，将部分热专家分支在 EP Dispatch 之前转发至本机 CPU 执行，减少 GPU 计算和跨‑rank 通信； 创新点：① 在 GPU 调度前将 token‑expert 分支 offload 到 CPU，利用闲置 CPU 资源；② 结合 GPU 端 EPLB 与 CPU 端快速动态调度，实现两时刻平衡；③ 在 GPU 图中实现异步 CPU‑GPU 交互，保持一次性 Graph 重放；④ 利用预取与 CPU 缓存热化隐藏专家权重冷启动；⑤ 采用共享内存异步手风琴协议实现低开销的 CPU‑GPU 协调。 技术手段：Mixture‑of‑Experts + Expert Parallelism、GPU‑侧 EPLB、Intel AMX 矩阵扩展、CUDA Graph、异步共享内存手风琴、CPU 缓存预取、动态热点检测与两时刻平衡调度。 实验数据集：DeepSeek‑V4‑Flash 语言模型（256 路径专家、top‑k=6），使用 1K‑token 输入/输出，负载包括随机、ShareGPT、Workbuddy 三种工作流。 比较方法：与关闭 CPU offloading 的基线（OFF）对比，衡量每 GPU tokens‑per‑second、time‑per‑output‑token (TPOT) 以及 rank‑level max‑to‑mean imbalance。结果显示：在 8/16/32 GPU 上吞吐率提升 4.2–13.7%，CPU 占比 5.8–8.9%，最忙 rank 负载下降 12.4–20.3%，TPOT 维持或略降。 局限性：需足够 CPU 计算和 DRAM；依赖 GPU‑CPU 重叠窗口 η≤1；热点漂移预测有限；对均匀路由或预填阶段效果不明显；CPU‑GPU 传输和主机内存可能成为瓶颈。

---

## 176. Early Hallucination Detection in Small Language Models via Confidence Trajectories

**arXiv ID:** 2612.16213 | [PDF](https://arxiv.org/pdf/2612.16213v1)

**作者:** Mina Mikhael `[一作]` (University of Tübingen), Vadim Borisov `[通讯]` (Numaro)

**关键词:** `Machine Learning` `Anomaly Detection` `Recurrent Neural Network` `Large Language Model` `Text`

研究小型语言模型的幻觉检测，提出TrajECT方法。 创新点在于用三维token级置信度轨迹（熵、最大概率、熵变）并结合单层GRU实现轻量化、常数时间的前缀检测。 使用token分布熵、最大概率、熵变的特征，编码为GRU序列并通过Sigmoid输出幻觉风险；采用离线训练和留一数据集交叉验证。 在Qwen2.5-1.5B-Instruct与SmolLM2-1.7B-Instruct上，对六个闭合式问答数据集（Natural Questions Open、PopQA、SimpleQA、TriviaQA、TruthfulQA、WebQuestions）进行实验。 与HALT、SAPLMA、LLM-Check等白盒基线做AUROC比较，TrajECT在宏平均AUROC上与HALT相当或略优，并在前缀检测和常数时间上更快。 局限在于需要完整token分布的白盒访问，训练仅基于响应级标签，评估仅覆盖两种小模型和六个英文问答数据集，未验证跨模型或更大规模。

---

## 177. EFX and PO Allocation Exists for Two Types of Chores

**arXiv ID:** 2612.15762 | [PDF](https://arxiv.org/pdf/2612.15762v1)

**作者:** Vladimir Davidiuk `[一作]` (St. Petersburg State University), Artur Ignatiev `[通讯]` (St. Petersburg State University)

**关键词:** `Computer Science and Game Theory`

本文证明了在两种类型的不可分耗材（或一类商品加一类消耗品）下，存在满足“至多删去任意一件物品后无怨恨（EFX）”和“帕累托最优（PO）”的完整分配，并给出了量子线性时间（O(n log n + log m)）的算法。 创新点包括：
- 引入“阈值-适当（threshold‑proper）”分配概念，将EFX与PO的可证性转化为一个简单的可验证性质；
- 通过水填充（water‑filling）与交叉引理（crossing lemma）构造在两种类型耗材空间上的可搜索路径，实现了高效的二分搜索；
- 对混合商品/耗材情形，提出了“补集计数（complement‑count）”变换，将问题映射到仅有两种商品的已知可解结构；
- 在两种类型的基础上，进一步扩展到一类商品一类耗材的完整可行性证明，并给出了相应的构造算法。 核心技术：
- 水填充法（water‑filling）求解最优 A‑物品分配；
- 阈值‑适当性判定与交叉引理；
- 二分搜索在“枢轴区间”与“B‑物品数”上的组合搜索；
- 计数补集变换与容量限制证明；
- 结合已知的两类型商品 EFX+PO 结果与新构造的混合实例算法。 本文为理论性工作，未使用实际数据集；所有证明均基于代数与组合论推导。 相较于以往针对 EFX 或 PO 的现有算法（如最大尼古拉斯福利、EF1+PO 等），本文的算法仅在两种类型的耗材或混合情形下给出 EFX+PO 的可解性，时间复杂度为 O(n log n + log m)，在该受限域内已达到最优；作者在论文中通过对比表明此前已知的多类型或非加性情形下 EFX+PO 可能失效，从而强调了结果的最优边界。 限制与开放问题：
- 仅适用于两种类型（耗材）或单一商品与单一耗材，三种或更多类型的情况已知存在不可行例子；
- 需要所有耗材成本严格正（或所有商品价值严格正）且所有类型同符号；
- 对于非加性或子模/超模效用函数，结果不适用；
- 对于大规模实际问题，虽然算法复杂度低，但实现时仍需对大量整数操作进行细致优化。

---

## 178. Jamming Utilization: An Evaluation Hazard in Learned Frequency-Hopping Receivers

**arXiv ID:** 2612.16376 | [PDF](https://arxiv.org/pdf/2612.16376v1)

**作者:** Mishri Bhavsar `[一作]` (Nirma University), Sachin Gajjar `[通讯]` (Nirma University)

**关键词:** `Machine Learning` `Adversarial Attack` `Optimization` `Convolutional Neural Network` `Time Series`

研究了在存在反应式干扰器（follower jammer）时，传统训练的频谱跳频接收机检测器会无意中利用干扰信号提高其报告准确率，导致性能评估失真。 提出了“条件检测率（decoy-conditioned detection）”作为新的评估指标，用以区分接收机真正识别跳频槽与仅跟随干扰器的情况；并证明在此指标下，低能量 follower 干扰器的破坏效果远大于高能量 barrage 干扰器，颠覆传统评价。 使用了轻量级卷积检测器（深度可分离卷积网络）、深度联合源-信道编码、时频特征提取、能量模式分类、以及多阶段干扰抑制网络；在模拟的卫星 IoT 通道环境中训练和评估。 使用合成数据集：在 64 频槽、10 dB 信噪比下，随机生成干扰器功率、出现概率、干扰数量等多维度的仿真数据；每个实验细胞包含 512×8 = 4096 个包，覆盖 72 个 SNR/干扰组合。 与传统的全准确率评估和基于匹配带宽的重复编码（rate‑1/16）进行对比；发现传统准确率因 follower 干扰而显著上升，但条件检测率接近随机；学习式编码在 16× 带宽扩展下相较于经典重复方案性能不佳，平均 BER 低于重复方案 20.8%。 局限性包括：仅在模拟环境下验证，未考虑真实信道非理想；条件检测率需要访问干扰器选择槽信息，真实部署无法直接获取；模型在高干扰下表现不稳定；学习式编码未利用源冗余，未能充分体现 JSCC 的优势。

---

## 179. Beyond Reconstruction: A Multi-Level Benchmark with SVG-Specific Quality Metrics for Image-to-SVG Generation

**arXiv ID:** 2612.16386 | [PDF](https://arxiv.org/pdf/2612.16386v1)

**作者:** Rui Zhang `[一作]` (Huazhong University of Science and Technology), Yixin Su `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Contrastive Learning` `Image` `Benchmark`

本文构建了一个覆盖图像到SVG三类任务（重建、恢复、抽象）的3,497样本Benchmark，提出SVGAes和PAQS-SVG两种基于人类偏好校准的评估指标。 创新点在于：①系统化统一评估框架；②针对SVG域的美学适配器SVGAes；③专门针对无参考抽象任务的偏好对齐评价器PAQS-SVG。 使用了LoRA微调的CLIP视觉编码器、DINOv2特征、LPIPS等视觉指标，结合人类打分和Bradley–Terry对比模型进行训练。 数据集来源包括StarVector、SVG-Stack、COCO、Open Images、ADE20K等，涵盖图标、插画、图表和真实照片，L2使用12种合成干扰产生复合损伤。 实验对比四大通用多模态模型、两大专用SVG生成模型和传统矢量化方法，SVGAes在美学评分上Spearman提升至0.901，PAQS-SVG在偏好预测准确率上从84.46%提升至89.50%，但不同任务、评估维度下最佳模型不一致。 局限性包括：缺乏独立的人工评测、对特定类别的偏好学习可能不具备普适性、以及在高复合扰动和抽象任务中仍存在内容漂移与空白输出问题。

---

## 180. The Distortion-Rate-Perception Function of Spherical Sources with Limited Common Randomness

**arXiv ID:** 2612.16018 | [PDF](https://arxiv.org/pdf/2612.16018v1)

**作者:** Jiayang Zou `[一作]` (Stanford University), Jun Chen `[通讯]` (McMaster University)

**关键词:** `Information Theory`

本文研究了在均匀球面源下受限通信与公共随机性约束的失真–速率–感知权衡，给出了单拍与块编码的精确公式，并证明了其高维极限趋近于高斯源的对应权衡。 创新点在于将球面几何、最大耦合校正与旋转对称性结合，首次实现单拍与块编码的全局最优失真–速率–感知曲线，并揭示有限公共随机性导致的几何不兼容性。 主要技术包括球面量化、最优输运与Wasserstein-2度量、最大耦合纠正、熵变分方法、Bessel函数解析以及高维极限定理与高斯比较。 实验数据来源于理论上的均匀分布于单位球面（及其高维球面），不涉及真实数据集。 通过将单拍/块编码结果与高斯源的已知失真–速率–感知函数做定量比较，证明误差随维度增加以 O(1/n) 收敛，且在给定通信与感知预算下可达到或逼近理论极限。 局限性包括仅针对球面均匀源，非球面或非均匀分布源尚未推广；低维情况下有限公共随机性导致的几何不兼容性仍需进一步研究。

---

## 181. SuccinctSortedArray: A Magnitude-Adaptive Data Structure for Large Arrays of Variable-Width Integers

**arXiv ID:** 2612.15739 | [PDF](https://arxiv.org/pdf/2612.15739v1)

**作者:** Carolina Obreque `[一作]` (Universidad Austral de Chile), Cristóbal A. Navarro `[通讯]` (Universidad Austral de Chile)

**关键词:** `Data Structures and Algorithms` `Compression`

设计了一种名为 SuccinctSortedArray 的动态排序结构，能够以每个整数所需的最少字节数存储无符号整数（最多 256 位），并支持快速查询、索引访问和增删操作。 创新点：
- 通过按字节宽度对整数分桶，避免了传统固定宽度数组中的大块空闲字节。
- 在每个桶内使用固定宽度的分区（按平方根分块）实现局部化更新，极大减少移动字节数。
- 结合 Fenwick 树和跳表实现 O(log n_b) 的搜索与 O(1)（跳表有效）或 O(log(n_b/P)) 的索引访问。
- 兼顾了可扩展性（可支持 32 字节及以上键）与内存紧凑性。 技术手段：
- 字节宽度计算 bw(x) 与按 bw 分桶。
- LSD 基数排序（按桶的实际宽度）做一次性构造。
- 方根分块（每块大小约 √n_b）与滑动滑块的分区维护。
- Fenwick 树维护分区大小前缀和，快速定位位置。
- 跳表（S_b、J_b）加速常用访问，更新时仅标记失效，延迟重建。 数据集：
- 生成 8、16、24、32 字节的整数，使用四种宽度分布：全均匀、右偏、字节均匀、Pareto。
- 实验规模覆盖 2^10–2^25（内存评估）及 2^27–2^32（排序评估）等。 对比方法：
- 静态压缩结构（DACs、VLC、EFA）
- 动态排序结构（std::multiset、sorted vector、PMAs、B‑trees、ART 等）
- 专用排序器（quicksort、samplesort、super‑scalar、parallel radix）
- 评估指标：内存占用、构造时间、查询/插入/删除/索引访问延迟。
- 性能表现：
  * 在 Pareto 等压缩友好分布下，内存比 8‑字节向量低 75%（32 字节可达 93%）。
  * 对于已构造的数据，插入/删除仅占向量的 0.03–0.14%，且在偏斜分布下比 multiset 快 2–2.4 倍，均匀分布下差距 ≤14%。
  * 排序阶段 24/32 字节值的构造时间可比最快竞争者快 5×。
  * 索引访问比平面数组慢 5–23×，但随机访问仍低于 60 ns。 局限性：
- 仅支持无符号整数；有符号/浮点数需额外映射。
- 对宽度相同或样本量极小的数据无压缩优势，甚至略大于普通向量。
- 更新复杂度为 O(√n_b)，弱于平衡树 O(log n)。
- 目标块大小 P 在桶构造后固定，若 n_b 变化需手动重建。
- 实现较为复杂，易产生边缘错误。
- 索引访问速度远低于连续数组，适用于查询频繁、更新较少的场景。

---

## 182. Accurate but Not Always Reliable: Auditing Calibration and Interpretability of Federated Gastrointestinal Endoscopy Classifiers under Client Heterogeneity

**arXiv ID:** 2612.16679 | [PDF](https://arxiv.org/pdf/2612.16679v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 183. BRAVER: Animating RGB References into Reusable RGBA Videos

**arXiv ID:** 2612.16112 | [PDF](https://arxiv.org/pdf/2612.16112v1)

**作者:** Mingwei Li `[一作]` (Zhejiang University), Yi Yang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Auto Encoder` `Vision Language Model` `Video` `Text` `Image`

开发了 BRAVER，一种统一的文本、图像或视频条件下无遮罩、可复用的 RGBA 动画生成框架。 创新点在于引入区域感知的 alpha 监督（FADE）、背景分离训练策略（DEBAR）以及在预训练视频先验上共享适配与任务调制，使单模型即可完成 T2RGBA、I2RGBA、V2RGBA 三大任务。 采用预训练 DiT 视频先验与 RGBA VAE 组合，使用区域分块 alpha 监督、FADE、DoRA 参数高效适配、Input FiLM 任务调制，以及基于噪声匹配的流动匹配训练。 使用约 240K 条 RGBA 视频和 60K 条视频‑文本对的数据集，数据来源于 VideoMatting108、Deep Video Matting、VideoMatte240K 以及网络抓取的贴纸、特效和游戏素材。 与 Wan‑Alpha、LayerFlow、TransPixeler、Wan2.1‑T2V+MatAnyone 等基线对比，采用 PSNR、SSIM、LPIPS、alpha MAD、背景泄漏等指标，BRAVER 在文本对齐、审美、自然度、运动平滑度以及 alpha 质量方面均领先；在 alpha MAD、背景泄漏等方面相较最佳基线降低 66.9%/65.5%，边缘缺陷率仅 2.3% 对比 RGB+matting 的 20.3%。 局限包括对复杂参考（混乱场景、严重遮挡、折射等）的 alpha 误差，评价依赖合成背景和单一自动评测模型，无法保证长动画或多层交互的完美 alpha。

---

## 184. The Answer Lies Within: Inferring Hidden Physics from a World Model's Own Jacobian

**arXiv ID:** 2612.16033 | [PDF](https://arxiv.org/pdf/2612.16033v1)

**作者:** Chenxu Zhang `[一作]` (South China University of Technology), Yang Gao `[通讯]` (South China University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Reinforcement Learning` `Domain Adaptation` `World Model` `Ordinary Differential Equation` `Time Series` `Physics Related`

本文提出了一种利用世界模型自身雅可比矩阵进行线性约束聚合的适应方法 JaCA，以在新环境中快速推断隐藏的物理条件并进行预测与规划。 创新点在于：①通过模型对条件的局部灵敏度将残差转换为线性约束；②将这些约束以闭式高斯推理的方式聚合；③在训练时直接通过这一读取机制优化模型，使其能够在无物理标签或上下文编码器的情况下实现可读的环境识别。 采用的技术包括：潜在世界模型（如 LeWM）、雅可比上下文聚合（Jacobian Context Aggregation）、闭式高斯后验推断、元学习式训练（support-query 方式）以及基于预测误差的自我监督。 使用的数据集为四个仿真任务：Reacher（关节阻尼）、Two-Puck（球质量、弹性、摩擦）、PushT（质心、摩擦）和 PointMaze（质量、阻尼），每个任务包含多个隐藏物理配置。 在对比 LeWM、JEPA‑TTT、AdaJEPA 和 PhysiCalWorld 等基线后，JaCA 在仅使用 2 次或 4 次交互时分别提升平均规划成功率 7.9% 与 9.6%，并在 Reacher 中以 4 次交互恢复 96.6% 的已知物理参数带来的预测收益；整体表现优于所有基线。 主要局限性包括：依赖于模型对条件的线性可微性，面对高度非线性接触动态（如 PushT）时效果下降；适应的条件维度被限制在低维度，且雅可比计算在高维度下成本较高；模型假设校准与查询轨迹共享相同环境条件，若此假设失效则难以完全消除误差。

---

## 185. vCheck: Formally Verified Checkpointing for LLM Training

**arXiv ID:** 2612.15803 | [PDF](https://arxiv.org/pdf/2612.15803v1)

**作者:** Qinyu Xu `[一作]`, Anirudh Sivaraman `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Transformer` `Large Language Model` `Text`

开发并验证了用于大规模 LLM 训练的异步检查点系统，确保在任何故障后都能恢复到与无故障运行相同的训练状态。 首次将完整的机器检验证明与 Go 实现结合，提供了正式验证的异步检查点器；并将 Chandy‑Lamport 算法、版本控制和 RDMA 结合在内。 使用 Lean 4 + Grove 证明框架、Goose 翻译器、Iris/Perennial 并发分离逻辑、验证的 RDMA 库以及 Chandy‑Lamport 版本化快照算法。 在 GPT‑3 6.7B、LLaMA‑2 7B/13B、OLMoE‑7B 模型上使用 C4 语料库进行评测。 与 PyTorch 异步检查点、DataStates‑LLM 和 Gemini 等三种基线按 1/20、1/5、1 迭代频率对比；结果显示在内存检查点时吞吐率仅比无检查点低 2%，并在内存+磁盘双层恢复时与最优基线相当或更优。 仍依赖训练堆栈、编码/解码实现和 RDMA 硬件；未对训练本身进行验证，且在极端网络延迟或大规模节点失效场景下的鲁棒性尚待进一步评估。

---

## 186. A General Framework for Premise-Centric Evaluation of Argument Strength

**arXiv ID:** 2612.16678 | [PDF](https://arxiv.org/pdf/2612.16678v1)

**作者:** Leila Amgoud `[一作]` `[通讯]` (French National Centre for Scientific Research), Leila Amgoud (French National Centre for Scientific Research)

**关键词:** `Artificial Intelligence` `Graph`

研究了一种前提中心化的加权论证框架（PAF），把前提视为一等实体，并显式地在前提层面处理攻击与权重传播，随后提出了基于聚合与更新算子的互递归语义。 创新点包括：①将前提提升为核心对象，重新定义攻击传播顺序；②给出一套完整的评估原则并证明其兼容性；③构造了一族可收敛的递归语义，并在循环图中通过 Lipschitz 条件保证唯一解；④对实例语义（_1、_2）给出理论与实验分析。 主要技术包括：聚合算子与更新算子的定义与性质证明；Banach 与 Brouwer 固定点定理用于证明存在与唯一性；迭代收敛分析给出多项式时间近似；以及对多种常见聚合函数（最小、最大、平均、乘积）的实现细节。 实验采用人工构造的示例框架（如示例1和示例2）以及论文中给出的演示图，用于展示语义行为与复杂度计算；未使用公开数据集。 通过与传统抽象论证框架的对比，证明前提中心化语义在保持聚合语义解释和攻击准确性方面更优；在计算性能上，提出的语义可在 O(n d_max log(1/ε)) 时间内逼近精度 ε，其中 n 为节点数，d_max 为最大入度。 局限性：仅适用于无支撑关系的双分图；循环图的收敛性依赖于 Lipschitz 常数小于 1；在某些极端权重配置下可能不满足 Minimal Invalidity；未涵盖更复杂的论证结构（如支持关系、规则层次）和大规模真实数据集。

---

## 187. StruC: Structured SVG Generation via Contour Latent Flow

**arXiv ID:** 2612.15910 | [PDF](https://arxiv.org/pdf/2612.15910v1)

**作者:** Mingrui Zhao `[一作]` (Simon Fraser University), Seungbae Bang `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Flow-based Model` `Auto Encoder` `Image`

本文提出一种基于空间结构的 SVG 生成框架 StruC，能够从单张图像自动恢复可编辑的向量图层、路径与填充。 创新点在于将轮廓作为统一的几何基准，构建了跨层次的稀疏卷积潜在空间，将形状、层次与颜色三者绑定在同一空间，解决了传统 SVG 参数化不唯一导致的学习歧义；同时把结构与局部内容分层生成并采用流匹配技术。 核心技术包括：VAE+结构化潜在流（flow matching）预测粗轮廓支持和局部潜在；DINOv3 作为图像特征编码器；基于 TRELLIS 的稀疏卷积实现空间潜在；局部/全局连通性预测；Bezier 曲线拟合与可选几何修复。 主要在公开的 SVG-Stack 数据集上训练与评估（约 1.3M 训练、69K 验证、3,740 测试），并在 SArena 与 SGP‑Bench 上做进一步的验证。 与 StarVector、InternSVG、OmniSVG、Dots、LayerTracer、AdaVec、VTracer 等 VLM、分解+拟合与直接追踪方法对比，StruC 在结构、可编辑性与遮挡顺序等指标上均位列第一，Raster 质量也与 VTracer 相当；成功率 100%，单张推理时间约 3 秒，远快于大型 VLM。 局限性包括：支持预测或连通性错误仍会导致轮廓缺失或错误填充；目前仅支持纯色填充与描边，无法处理纹理或渐变；对更复杂、多样化 SVG 场景的泛化能力仍待提升。

---

## 188. ELOCK: Elite Locking in Maximum-Likelihood Gaussian Estimation-of-Distribution Algorithms

**arXiv ID:** 2612.16647 | [PDF](https://arxiv.org/pdf/2612.16647v1)

**作者:** Jun Zhang `[一作]` (Hanyang University ERICA), Weijie Yu `[通讯]` (Sun Yat-sen University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Tabular`

本文研究了在包含精英保留、最大似然估计和改进触发的自适应方差缩放的高斯估计分布算法（EDA）中出现的“精英锁定”（elite locking）现象，并提出了闭式固定点理论并用实验验证； 创新点在于构建了一个基于gap map、锁定判据与采样探针的闭式理论，揭示了传统自适应方差缩放为何无法突破锁定，并给出了两种可行的修复方法（基于累计步幅的尺度控制与预期均值位移）； 技术手段包括统计推导、确定性矩闭合、Monte‑Carlo估计偏度与峰度、Python/C99参考实现以及多次独立运行的实验； 实验数据涵盖多种偏度与峰度的采样因子（高斯、拉普拉斯、学生‑t、伽马等），在Sphere、旋转椭圆、Rosenbrock、Rastrigin等函数上，维度20–50、截断比例、种群大小等不同设置下进行30次独立运行； 通过注册前的预测与实际测量的标准化gap、成功率（目标108或1）以及锁定区间次数进行比较，闭式预测误差≤±5%，修复方法将锁定率从≤2/30提升至30/30，在远距离起点的二次函数上成功率从0–2/30提高至30/30，Rosenbrock上AMS实现28–30/30； 局限性包括理论仅适用于单维沿坡度闭式模型，不能保证必要或充分条件；仅验证球面与椭圆形平面，对多峰或曲线谷景观无保证；实验基于单一随机流、参考实现与数据尚未公开，结果可能受实现细节影响。

---

## 189. Observation-Rooted Digital Twins: A Formal Theory of Privacy and Decoupling

**arXiv ID:** 2612.16509 | [PDF](https://arxiv.org/pdf/2612.16509v1)

**作者:** Kudakwashe Dube `[一作]` `[通讯]` (Eidolon AI), Kudakwashe Dube (Eidolon AI)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Tabular` `Time Series` `Electronic Health Records`

提出了基于观察根源的统一数字孪生理论和三室双半球架构，实现了零PII泄露的可验证隐私与解耦模型； 创新点在于：①用观察根源统一人类与工业实体的隐私与耦合连续体；②三室双半球架构（玻璃墙 enclave、共享治理脊柱、公开观测半球）实现非逆向抽象与完全隔离；③通过Lean4 机器检查全部七个安全不变式；④闭世界领域词典抽象与单遍非逆向抽象保证 Δ_comm = 0；⑤禁止双孪生直接对话，保障伦理可持续性； 使用技术包括：非逆向抽象算子 Π0/Π1、闭世界词典抽象、AES‑256‑GCM+HKDF 加密封装、HMAC‑SHA256 取证链、Glass‑Wall enclave、共享治理脊柱、信息瓶颈、差分隐私 ε‑DP、Lean4 形式化验证、七职能查询语言、三室双半球模型； 实验数据集：工业 AI4I 2020 维护预测集（10,000 记录，0% PII），智能家居 HVAC 能源预测集（19,735 记录，约 50% PII），人类 Twin‑2K‑500 调查数据（2,058 记录，100% PII）； 在 ℱ1–ℱ6 六维度对比传统工业 DT、ALS、PDS、监控 HDT、DIFC 等方案时，本架构在所有维度上至少等效或优于；实验显示 Mode‑2（0% PII）无 enclave 0 B 开销，Mode‑1（>0% PII）每 twin 910.35 B 加密存储；单遍抽象实现 0 B PII 传递；查询延迟约 1–5 ms/ twin，写入延迟 0.51–0.54 ms/记录（Mode‑2）vs 168–261 ms/记录（Mode‑1）；全部证明无警告；观测量 264,335 条，0% PII 泄露；对抗性链接攻击最高 0.24% 误判率； 局限性包括：仅在单机 SQLite WAL 与本地 HTTP 上评估；采用闭世界规则抽象，未验证随机 LLM lifter 的 Δ_comm；未在实时医疗 EHR 流上测试；缺乏多节点集群或分布式性能评估；仅使用三类公共基准，可能不涵盖更复杂或大规模场景。

---

## 190. Revisiting Backdoor Evaluation: A Joint Framework for Assessing the Stealthiness and Cross-Domain Transferability of Backdoor Attacks

**arXiv ID:** 2612.15615 | [PDF](https://arxiv.org/pdf/2612.15615v1)

**作者:** Le Yang `[一作]` (Xi'an Jiaotong University), Chao Shen `[通讯]` (Xi'an Jiaotong University)

**通讯引用:** 9857 | [OpenAlex ID](https://openalex.org/A5071566937)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Convolutional Neural Network` `Image`

本文提出一个三阶段框架，联合评估后门攻击的源域隐蔽性与跨域迁移性。 创新点在于引入联合隐蔽性-迁移性分数（JSTS）和基于多检测器的统一评估，首次揭示隐蔽性与迁移性之间负相关。 使用多种后门检测器（SentiNet、SCALE-UP、STRIP、IBD-PSC）以及标准指标（ASR、CTCR、JSTS）。 实验数据集包括CIFAR-10→STL-10和Tiny-ImageNet→ImageNetV2，模型为ResNet-18、VGG-19-BN、MobileNetV2。 通过对八种后门攻击在不同触发强度、污染率下的JSTS进行对比，发现传统攻击往往优于新型隐蔽攻击，整体性能呈负相关。 局限性包括仅针对图像分类、固定模型与触发器、两种自然分布偏移、缺少模型适应与触发器变更等场景。

---

## 191. Preference-Guided Algorithms for Multi-objective Boolean Optimisation Problems

**arXiv ID:** 2612.15677 | [PDF](https://arxiv.org/pdf/2612.15677v1)

**作者:** Manuel G. Carvalho `[一作]` (Universidade de Lisboa), Andreia P. Guerreiro `[通讯]` (Universidade de Lisboa)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency`

本文提出了一种基于SAT的多目标布尔优化算法，用于在有限解集内近似用户偏好，并最小化IGD+指标。 创新点在于：①使用用户偏好参数化IGD+指标来指导搜索；②在限定解集大小的前提下直接优化，而非枚举全部帕累托前沿；③实现了显著加速的SAT求解方案。 技术：SAT求解器、布尔优化、IGD+质量指标、启发式约束剪枝等。 论文未给出具体数据集；可能使用公开MOBO基准数据集或合成实例。 与传统枚举帕累托前沿的SAT方法比较，实验表明在相同精度下，所提出算法的计算时间减少了数十倍，且得到的解集在用户偏好上的IGD+值更优。 局限性：仅在解集规模受限的情况下有效；对非常高维或极大规模问题的适应性未知；依赖IGD+指标，若用户偏好表达不充分可能导致近似不佳。

---

## 192. BadRoute: Content-Agnostic Backdoor Attacks on Vision-Language Retrieval-Augmented Generation

**arXiv ID:** 2612.16247 | [PDF](https://arxiv.org/pdf/2612.16247v1)

**作者:** Abdullah Arafat Miah `[一作]` (University of Rhode Island), Yu Bi `[通讯]` (University of Rhode Island)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Retrieval` `Generation` `Transformer` `Retrieval-Augmented Generation` `Vision Language Model` `Image` `Text` `Multimodality`

提出并实现了针对视觉‑语言检索增强生成（VL‑RAG）系统的首个后门攻击 BadRoute，利用不可察觉的视觉触发器诱导检索恶意文档并误导生成模型； 创新点在于：①设计了图像触发器配对机制实现触发检索；②提供训练基与训练自由两种触发器优化方案；③扩展到多目标触发，可通过不同触发器获得多种攻击结果； 技术包括：视觉‑语言检索器（CLIP/SigLIP）、生成模型（Qwen/InternVL）、触发器优化（对比损失、绑定损失、特异性损失）、文本与图像融合嵌入、触发器与锚点对齐、毒化文档构造； 使用了 InfoSeek 与 OVEN 两个基于维基百科的知识库（共约817k 图文对），以及 Flickr30k 作为阴影数据集； 与现有文本后门攻击 TrojanRAG、AgentPoison 进行对比，BadRoute 在单目标下 100% ASR@1、80%+ ASR‑G、≈99% 正常准确率；在多目标下仍保持 90%+ ASR@1、98%+ ASR‑G，且对多种防御（重排序、去重、RoCLIP、CleanCLIP）鲁棒性较高； 局限性包括：对检索器的图像模态依赖性较强，文本触发效果有限；攻击成功需对知识库进行毒化，攻击成本较高；在某些训练自由设置下仍有少量触发泄漏（nt@5≈6–14%）。

---

## 193. Predictive Fresnel-Aware Multi-Band Deployment for Sustainable UAV-Assisted Urban Networks

**arXiv ID:** 2612.16629 | [PDF](https://arxiv.org/pdf/2612.16629v1)

**作者:** Abdul Saboor `[一作]` (KU Leuven), Sofie Pollin `[通讯]` (KU Leuven)

**关键词:** `Networking and Internet Architecture` `Optimization` `Tabular`

提出一种预测性、可持续的无人机基站（ABS）多频段部署框架FAGO，用于在城市环境中根据3D几何和Fresnel清晰度预测链路状态，提前选择ABS停靠点、用户关联和频段。 创新点在于将频率相关的Fresnel阻塞信息直接嵌入网络级部署与资源分配决策中，并在未部署ABS的候选点上做链路预测，避免传统仅基于几何LoS的误判，同时通过多频段资源多样性提高覆盖率。 核心技术包括：基于ITU参数的3D城市模型、几何与Fresnel清晰度评估、3GPP大尺度路径损耗模型、按能量最小化的贪婪优化算法FAGO，以及混合整数线性规划（MILP）验证。 使用合成的1 km²城市与高层建筑场景，包含1000户户外用户、36个候选ABS位置和三种频段（0.7 GHz、3.5 GHz、28 GHz）进行仿真。 与多种基线（单频FAGO、改进多目标灰狼优化、Alzenad、CA‑WC、SNR贪婪）对比，FAGO在保持全覆盖的同时在城市场景下平均节能约7 %（高层约10 %），且在自适应部署下仅使用约25 %至30 %更少的ABS，计算速度比MILP快200–1000倍。 局限性包括：未考虑ABS间干扰、用户移动、地图和定位不确定性，Fresnel阻塞模型为二值化，无法捕捉梯度阻塞；且在全覆盖后能量最优性未完全保证，需进一步结合学习或测量驱动方法。

---

## 194. Certified Rate Allocation for Correlated Gaussian Multiple-Access Channels

**arXiv ID:** 2612.16064 | [PDF](https://arxiv.org/pdf/2612.16064v1)

**作者:** Rubin Zhang `[一作]` (Huazhong University of Science and Technology), Ning Zhang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Information Theory`

论文通过推导单一条件拉普拉斯界和分组SIC前缀，构建了针对任意非对角协方差矩阵的有限维多址信道联合失效保证率盒子。 创新点在于将随机干扰逆与目标用户二次型合并为单个拉普拉斯事件，使用一次性条件边界和分组前缀避免枚举子集，并提供可在离散协方差下计算的矩阵矩估计。 采用的技术包括条件拉普拉斯上界、矩阵矩投影、Gaussian MGF、分组SIC、凸风险优化、双对偶上界以及符号计算验证。 数据集包括精确的有理协方差模型（重复块结构）以及全阵列空间相关模型（指数相关、相位梯度），以及用于校准的模拟渠道样本。 通过与两阶段风险拆分、Jensen、立方多项式、DE无保护等基准对比，显示联合风险优化的平均率提升约15%至6%，并在样本校准下实现更高速率但需数十万样本。 限制包括保守的矩阵上界导致率下限不足、对非高斯/CSI误差、有限块长度、以及在大用户/协方差多样化场景下设计成本和样本需求的增长。

---

## 195. Kinematic Modeling of Bio-Inspired Hybrid Gough-Stewart Manipulator via Deep-Learning Methods

**arXiv ID:** 2612.16574 | [PDF](https://arxiv.org/pdf/2612.16574v1)

**作者:** Mohammad Montazeri `[一作]` (University of Tehran), Ahmad Kalhor `[通讯]` (University of Tehran)

**关键词:** `Robotics` `Pose Estimation` `Computational Efficiency` `Tabular`

使用深度神经网络求解串并联Gough‑Stewart平台的正向运动学，实现实时位姿预测 提出了一个小型精确的多层感知机，采用双损失函数分别优化位置与姿态，并通过Optuna搜索得到最佳超参数，能对不同平台尺寸进行泛化 利用全连接多层感知机（MLP），使用Huber损失、Leaky ReLU激活、Adam优化器，配合Optuna自动调参 基于六自由度GSM的逆运动学生成的658,503条样本，覆盖平移范围[-0.5,0.5]m、转角[-30°,30°]、平台半径变化30–90cm与50–100cm 将网络输出与传统数值求解（Newton/Levenberg‑Marquardt）在多种平台数量（2–10）下的欧氏误差和计算时间进行对比，网络平均误差≤3.3%，计算时间约为传统方法的1/20 误差在平台数量增加时累积显著，且网络仍非100%精确，需在训练阶段投入较大计算资源

---

## 196. Context-Aware Intrinsic Reward for LLM Exploration

**arXiv ID:** 2612.16560 | [PDF](https://arxiv.org/pdf/2612.16560v1)

**作者:** Ruiqi Shi `[一作]` (Chinese University of Hong Kong), Sinno Jialin Pan `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文提出了一种上下文感知的内在奖励（CaIR）方法，利用辅助LLM对同一提示下的多条生成结果进行模式聚类，从而在RL训练中鼓励生成多样化的功能性解法，缓解LLM训练中的过早收敛问题。 创新点在于：①将奖励设计从低层次的嵌入空间新颖性转向高层次的上下文相关模式新颖性；②利用辅助LLM做成对比较并通过相关聚类算法得到一致且可解释的模式分组；③采用乘法融合原始奖励与内在奖励，确保探索在正确性基础上展开。 技术包括：强化学习（GRPO/DAPO/PPO等）框架、辅助LLM的微调与蒸馏、成对比较与相关聚类（ILP求解）、奖励整合与多尺度训练。 实验涵盖三大领域与四个数据集：数学（MATH、AIME2025）、编程（Codeforces）、专业问答（SuperGPQA）。 与GRPO、DAPO、i-MENTOR等基线对比，CaIR在Pass@16、Pass@256等指标上均有显著提升（如Codeforces Pass@16提升至40.5%），并在不同模型规模上保持可观增益，说明其有效性与可扩展性。 局限性包括：①需要额外的辅助LLM推理和相关聚类计算，虽然开销相对可控，但仍增加训练复杂度；②奖励设计依赖β系数，虽然对不同β不敏感但仍需经验选择；③在极大模型规模或极高多样性需求时，辅助模型的能力可能不足导致聚类不准。

---

## 197. Generative Search Steps for Black-Box Optimization

**arXiv ID:** 2612.16449 | [PDF](https://arxiv.org/pdf/2612.16449v1)

**作者:** Jin-Mao Jia `[一作]` (Central South University), Biao Luo `[通讯]` (Central South University)

**关键词:** `Machine Learning` `Optimization` `Flow-based Model` `Tabular`

提出了GenStep框架，将黑盒优化的搜索步长直接建模为条件生成问题； 创新点在于利用历史改进关系学习起点条件的搜索步分布，采用条件流匹配训练生成器，并结合自适应起点采样和EI候选选择； 使用条件流匹配（conditional flow matching）、高斯过程（GP）与期望改进（EI）、拉丁超立方采样（LHS）等技术； 在18个任务上进行实验，包含20维与600维的六个合成基准（Ackley、Rastrigin、Lévy、Rosenbrock、Dixon–Price、Griewank）以及六个真实世界任务（BreastCancer10、CF Reference80、Inverter30、Microgrid76、DG118、Ant888）； 与11个基线（CMA-ES、Random Search、GP-EI、TuRBO、DiBO、DDOM、CbAS、MINs、GenBO、VSD、EvoGO）比较，GenStep在所有18个任务上均获得最低均值最终目标值，13个任务超过最佳基线50%+，并在三项代表性任务中平均壁钟时间比最快生成基线提升36.4%–67.4%； 局限在于采样的随机性导致优化过程在不同跑次间表现波动，需要进一步提升鲁棒性与适应性。

---

## 198. When Should Voice Assistant Step Back? Exploring Risk-Adaptive AI Voice Assistance with Older Adults in Mobile Banking

**arXiv ID:** 2612.16012 | [PDF](https://arxiv.org/pdf/2612.16012v1)

**作者:** Yuxiang Li `[一作]` (University of Electronic Science and Technology of China), Fuji Ren `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Safty and Privacy` `Transformer` `Large Language Model` `Audio` `Multimodality` `Finance Related`

本文通过设计探针SafeVoice，研究老年人在移动银行交易中对基于大型语言模型的语音助手的期望与边界。 提出风险自适应行为概念，指出语音助手的功能应随交易风险递增而转变，而非简单增加干预。 使用GPT‑5.4生成语音对话，并结合音频合成与视觉显示实现跨模态交互。 未使用公开数据集，实验基于12名老年参与者的情境模拟交易。 通过定性主题分析对参与者反馈进行比较，未量化性能，仅发现用户偏好与设计卡片的一致性。 局限包括模拟环境缺乏真实金融后果、样本量小且样本多样性不足、无法区分LLM与语音/多模态的独立影响。

---

## 199. FOLIA: A Vision-Language Foundation Model for Plant Disease Image Analysis

**arXiv ID:** 2612.15949 | [PDF](https://arxiv.org/pdf/2612.15949v1)

**作者:** Khang Nguyen Quoc `[一作]` (Korea University), Phuong D. Dao `[通讯]` (University of Texas at Austin)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Retrieval` `Transformer` `Mixture of Experts` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Agriculture Related`

本研究提出了 FOLIA，一种面向植物病害图像分析的视觉‑语言基础模型，能够在零样本、少样本、问答与目标检测等多任务中直接使用。 创新点在于将混合专家（Mixture‑of‑Experts）Transformer与基于 Sigmoid 的软目标对比学习相结合，设计了专家密集对齐（Expert Dense Grounding）模块，使模型能够在视觉与文本层面实现细粒度症状定位与语义对齐。 技术实现包括：ViT‑L/16 视觉编码器、冻结的 BioGPT‑Large 文本编码器、两阶段预训练（soft‑target sigmoid 对比 + EDG 对齐）、MoE 路由器与局部对齐损失，以及两阶段训练曲线。 使用了 LeafMD 大规模多模态数据集（268,759 张叶片图像、39 种作物、195 病害/健康类别），每张图像配有专家撰写的病理描述；随后在 12 个公开基准（如 Grape、Lychee、AgMMU 等）上评估。 与 CLIP、SigLIP、BioCLIP、SCOLD、DINOv3 等基线模型相比，FOLIA 在 19 个评测场景中获得 16 项最高分，零样本检索 Recall@1 平均 53.12%（比 SCOLD 提升 8.04%），少样本分类准确率最高 83.17%，VQA 正确率 84.97%，目标检测 mAP@0.5 平均 90.30%。 局限性包括：仅处理叶片 RGB 图像，未覆盖冠层或多光谱数据；模型总参数约 2B，边缘设备部署受限；缺乏像素级症状标注，导致对齐自我强化；数据集虽大但仍未覆盖罕见病害或混合胁迫，可能导致分布偏移。

---

## 200. SAFE: Enhancing Time Series Anomaly Detection with Spectral-Anchor Guided Flow Matching

**arXiv ID:** 2612.16613 | [PDF](https://arxiv.org/pdf/2612.16613v1)

**作者:** Yuxuan Li `[一作]` (Zhejiang University), Chao Li `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Anomaly Detection` `Transformer` `Diffusion model` `Flow-based Model` `Time Series` `Benchmark`

提出 SAFE 框架，在时间序列异常检测中通过双分支（频谱锚点复原与条件流匹配生成）实现对原始检测器的轻量级增强。 创新点在于将频谱锚点与频谱动态分离处理，并用频谱锚点作为条件引导流匹配生成，从而在不改动原有 backbone 的情况下提升异常检测能力。 采用 Top‑k 频谱选择、频谱锚点修正、频谱增强、Patch‑wise Spectral‑Fluctuation Masking (PSFM) 以及条件流匹配（Conditional Flow Matching）等技术。 使用 TSB‑AD 基准（TSB‑AD‑U 与 TSB‑AD‑M）中的多种数据集，包括 SMD、MSL、SMAP、SWaT、CATSv2、OPPORTUNITY 等。 在六种代表性检测器（OmniAnomaly、AnomalyTransformer、Donut、TimesNet、FITS、TimeMixer）和多种基线方法上进行对比，SAFE 在多变量数据集的 VUS‑PR 由 0.31 提升至 0.50，单变量提升至 0.39，且在多项指标上超过或接近 SOTA，优于现有扩散式 TSAD 方法。 局限性包括对频谱周期性假设的依赖，对非周期性异常的适应性不佳；额外的频谱与流匹配计算会增加推理开销；缺乏对在线实时场景的评估。

---

## 201. Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches

**arXiv ID:** 2612.16389 | [PDF](https://arxiv.org/pdf/2612.16389v1)

**作者:** Qifei Wu `[一作]` `[通讯]` (Independent Researcher), Qifei Wu (Independent Researcher)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

提出一种可流式、零校准的双模式 KV 缓存量化方法 Trans‑KV，能在压缩前已知的全局 KV 缓存中保留所有位置，并根据键‑值的相对对齐度和前缀查询自适应地分配比特，适用于密集与稀疏（MoE）Gemma‑4 模型。 创新点包括：① 结合键‑值对齐度（key–value collinearity）与前缀查询，动态选择旋转基底或原始基底；② 通过自适应 1/2‑/3‑/4 位分配实现比特预算内的最优重建；③ 同时在密集和稀疏两种投影/路由结构上验证方法，展示了同一技术在不同投影约束下的通用性。 技术方法主要包括：Walsh–Hadamard 旋转、基于离散梯度分配的 O(U log U) PAV（平滑递增分配）算法、基于前缀和正交探针的注意力重建损失评估、块级（256 令牌）在线推迟抛弃与即时量化、以及 GPU 上的 bit‑plane 码流压缩。 使用的评估数据集：LongBench、QuALITY、RULER 的六个任务族（代码补全、文档 QA、多跳 QA、摘要、合成变量跟踪、合成检索），总计 144 个块级上下文、960 Dense 以及 840 MoE 的端到端测试，另外对 64K–128K 长上下文的单请求推理进行基准测试。 与基准方法（KIVI‑2/4、Uniform K‑V、Hadamard、Token‑Mixed、AttnSum‑Mixed 等）比较，Trans‑KV 在 384 字节预算下的全局注意力 NMSE 下降 2.84×（Dense）/5.33×（MoE）相较于 KIVI‑2，448 字节预算下对比 Token‑Mixed 进一步提升 2.4–2.5×。在 16,384 令牌的端到端任务中，满足 0.02 分数非劣性边界；在 128K 令牌时逻辑 KV 存储仅占 BF16 的 19.6%–27.6%，但未融合的解码速度仍略慢于 BF16。 局限性包括：① 解码时需解压和旋转，导致单请求推理延迟高于 BF16；② 方法依赖前缀查询信息，若前缀不具代表性可能导致比特分配失衡；③ 当前验证仅针对 Gemma‑4 的密集/稀疏投影结构，未验证在更大规模或不同架构（如多头潜在注意）上的泛化；④ 需要在 GPU 上实现高效的 bit‑plane 与旋转解码器，以充分发挥压缩收益。

---

## 202. Loom: Workflow-Aware Network Scheduling for Agentic LLM Pipelines

**arXiv ID:** 2612.15709 | [PDF](https://arxiv.org/pdf/2612.15709v1)

**作者:** Mingyu Kang `[一作]`, Seoyun Yun `[通讯]` (Stanford University)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Large Language Model` `Agentic AI` `Text` `Graph`

本文提出了Loom，一种将agentic LLM流水线的工作流图暴露给网络层的工作流感知调度系统。 创新点在于利用已知的工作流DAG信息，实施关键路径优先、KV缓存Deadline调度、探索分支预占以及拓扑感知路由，显著降低网络瓶颈导致的工作流尾部延迟。 技术包括工作流-网络接口（WIR）、在线关键路径时隙估计、deadline‑aware KV传输调度、可编程交换机数据平面以及RoCEv2/ RDMA集成。 使用了10,000个来自SWE‑bench和GAIA的真实agentic工作流日志进行特征分析，并在8×H100 200Gbps RoCEv2集群上进行实验。 与基准流量公平调度、基于尺寸的Shortest‑Remaining‑First、Coflow调度以及仅靠服务端优化的方案比较，Loom在p99工作流完成时间上分别比流量公平提升56%、比Coflow提升36%，且任务准确率不受影响。 局限性包括对Orchestrator提供的关键路径估计的依赖、对可编程交换机的硬件需求以及对特定agentic框架和工作负载模式的适用性。

---

## 203. Can we intervene in a Deep Learning Weather Prediction Model? --- Opportunities and Perspectives

**arXiv ID:** 2612.16160 | [PDF](https://arxiv.org/pdf/2612.16160v1)

**作者:** Philine L. Bommer `[一作]` (University of Edinburgh), Marina Marie-Claire Höhne `[通讯]` (ATB Potsdam)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Representation Learning` `Transformer` `Time Series` `Physics Related`

对微软 Aurora 深度学习天气预报模型进行线性探测与四种机制性干预（单块加法、MERA、跨层加法、Probe‑LoRA），分别在 ENSO 与热带气旋最大持续风速两个案例中验证模型内部表征与动态响应，并对干预结果与传统后处理方法进行对比。 首次将大语言模型的机制性解释方法引入气象深度学习模型，证明内部线性表征可直接作为物理控制阈值，既能验证模型学习的物理动力学，又能在不重训练的前提下实现针对性校正。 技术包括线性探测（岭回归/弹性网络）、机制性干预（Vanilla 加法、MERA、Multi‑layer 加法、Probe‑LoRA）、Aurora Swin Transformer 结构分析、ENSO 及气旋指标计算与遥相关验证。 使用 ERA5 再分析数据（表面与大气场），NOAA IBTrACS 热带气旋轨迹，SAR 卫星观测（Cyclobs）作为验证数据。 干预方法相较基线表现：ENSO 中 Vanilla 加法可实现 ±4.6 K 的指数翻转并重现经典遥相关；TC 最高风速中 Probe‑LoRA 在 24 h 时平均误差下降 24%（最高 35%），优于传统 MOS/量化映射等后处理方法；但空间模式一致性仍有提升空间。 局限包括：线性探测对非线性或移动目标（如气旋）效果有限，干预仅在 Aurora 架构下验证，未评估其他网格/球面模型；内部激活的空间固定导致移动现象的校正不完整；机制性干预可能破坏细尺度风场结构，整体模式相关下降。

---

## 204. FoosBench: A Real-Robot Adversarial Benchmark

**arXiv ID:** 2612.15836 | [PDF](https://arxiv.org/pdf/2612.15836v1)

**作者:** Adidev Jhunjhunwala `[一作]` (Columbia University), Hod Lipson `[通讯]` (Columbia University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Reinforcement Learning` `Video` `Audio` `Text` `Multimodality` `Time Series` `Benchmark`

本工作构建了一个名为FoosBench的真实桌球基准，配备两台独立机器人、自动裁判和球回收系统，实现了无需人工干预的连续对战；同时提出了两种评测模式：Open Play（全局游戏 Elo 排名）和 Simon Says（语言指令驱动的任务完成率）。 创新点在于将视觉‑语言‑动作（VLA）模型与真实硬件结合，提供了一个在动态、实时、对抗环境下评估模型的完整生态；同时通过同步摄像头、自动裁判和模拟器的配合，实现了大规模无人工干预的游戏循环与数据收集，首次在真实机器人上实现了基于 Elo 的对战排名和语言指令对齐的度量。 技术层面采用了旋转与线性双轴机械臂、FLIR 400 fps 双目摄像头、Røde 麦克风、NVIDIA Jetson Orin NX/RTX 5090 边缘/桌面计算平台、Newton 仿真引擎以及统一的 Harness 接口；算法方面使用了强化学习、模仿学习、LLM 语言理解与动作规划；评测则采用 Elo 评分系统、延迟注入与语义指令检验。 使用了自收集的实时数据集，包含数千场真实与仿真对局的视频、传感器观测、动作轨迹、语音指令以及对应的标注；此外还提供了经过校准的仿真状态与真实硬件状态的对齐数据，计划公开以支持后续研究。 比较方法通过先在仿真中估计 Elo 评级，然后在真实桌球上进行自适应配对，直到置信区间小于 25 Elo；Simon Says 则以指令组的成功率扣除同组其他指令的平均成功率得到相对得分。初步结果显示，强化学习与脚本机器人在 Elo 上明显优于目前仅在少量数据上微调的 VLA，而延迟（>25 ms）会显著降低获胜比例。 局限性包括：仅覆盖单一桌球游戏与单台硬件平台，缺乏多样化场景与动作空间；VLA 训练数据有限，导致性能落后；未覆盖操纵任务，难以全面评估通用动作能力；此外，自动裁判与球回收等组件可能限制了其他类型游戏的迁移。

---

## 205. What the DOM Forgets: Provenance, Relevance, and Browser-Agent Security

**arXiv ID:** 2612.15715 | [PDF](https://arxiv.org/pdf/2612.15715v1)

**作者:** Hyejun Jeong `[一作]` (UMass Amherst), Ali Shahin Shamsabadi `[通讯]` (Brave Software, Inc)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Text` `Graph`

提出ProvDOM系统，在浏览器执行时记录每个DOM节点的创建和编辑来源（执行起源），并结合任务相关性评分器对页面内容进行分块标记，供代理在安全决策前过滤或处理不可信内容。 首次将浏览器级执行来源（execution provenance）与任务条件相关性结合，用细粒度的起源追踪识别第三方脚本对第一方内容的篡改，并在代理观察前实现基于起源的安全策略（Drop、Quarantine、Guarded Quarantine 等），显著降低代理在购物任务中的攻击成功率。 核心技术包括：①基于PageGraph的浏览器运行时 Instrumentation 捕获脚本执行与DOM操作；②生成DOM节点的起源标签 P(v)；③基于chunk级的任务相关性评分器 (ChunkRank)；④多策略执行（Drop、Annotate、Quarantine、Guarded Quarantine+Relevance Filtering）；⑤针对WebArena-Verified购物任务的代理实验框架。 使用 WebArena-Verified（12个购物任务）作为评估基准，并结合 Mind2Web 数据集训练任务相关性评分器，评估跨域泛化能力。 与无防御、UCM（Untrusted Content Masking）等现有方法比较，ProvDOM在四类攻击（Action Hijacking、Evidence Manipulation、Availability Manipulation）中将攻击成功率从 72.7–96.4% 降至最多 10.5%，同时保持 79.2% 的正常任务成功率；相对 UCM，ProvDOM 在安全性上提升显著，任务成功率也更高。 局限性包括：①仅记录直接节点修改的起源，无法追踪间接影响（如CSS变更导致子节点受影响）和节点被完全删除的情况；②对同一第一方域名内不同作者角色缺乏细粒度信任划分；③对合法第三方服务的授权与区分不足，可能导致某些必要信息被误屏蔽；④实验范围仅限购物任务和单一代理模型，未覆盖更广泛的网页类型与代理架构。

---

## 206. Whose Values Should AI Embed? A Democratic Model for AI Political Decision-Making

**arXiv ID:** 2612.16472 | [PDF](https://arxiv.org/pdf/2612.16472v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 207. A List a Model May Read Is Not a Lookup: In-Context Tool Registries Fix Over-Refusal but Not Fabrication

**arXiv ID:** 2612.15508 | [PDF](https://arxiv.org/pdf/2612.15508v1)

**作者:** Ganggang Liu `[一作]` (Suzhou Kai Zhi Yuan Technology Co., Ltd.), Fei Ding `[通讯]` (Nanchang University)

**通讯引用:** 631 | [OpenAlex ID](https://openalex.org/A5133892689)

**关键词:** `Computation and Language` `Drug Discovery` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Retrieval-Augmented Generation` `Reinforcement Learning` `Text` `Biomedical Data`

在药物发现领域的生产级工具调用代理中，评估并改进其对不存在工具的拒绝（abstention）能力。 揭示微调会削弱模型对工具存在性的界限意识，并提出“递归表面模式陷阱”理论以及零训练检索门解决方案。 使用对抗式 SFT、DPO 训练、检索门以及人类/LLM 评估机制。 使用 OIH 41 工具注册表、14 项“可疑”工具测试集以及 109 项难度匹配抽样集。 对比未微调基模型、四轮 SFT+1 轮 DPO 微调模型以及检索门；基模型在可疑工具上拒绝率 43%，微调后下降至 4–14%，检索门实现 100% 正确拒绝且零假拒。 实验仅在单一药物发现域、单一工具注册表、有限样本规模（n=14/109），对其他模型族、注册表更新等场景的普适性未验证。

---

## 208. A Recursive Edge Decomposition Framework for Private Distance Estimation and Beyond

**arXiv ID:** 2612.16185 | [PDF](https://arxiv.org/pdf/2612.16185v1)

**作者:** Chenglin Fan `[一作]` (Seoul National University), Zongrui Zou `[通讯]` (Nanjing University)

**关键词:** `Data Structures and Algorithms` `Safty and Privacy` `Optimization` `Graph`

在公共拓扑、私有边权的图上设计了多项式时间的差分隐私机制，用于估计所有点对最短路径距离（APSD），并将误差从过去的 O(√n/ε) 降低到一般图的 n¹/³+o(1)/ε 与平面图的 n¹/⁴+o(1)/ε。 创新点在于提出一种新型的终端距离估计机制，能够在只给出 O(h¹/²) 误差的同时对任意 h 个公共终端的所有点对距离进行释放；并将此机制嵌入到一个递归的“覆盖+残差校正”框架中，进一步提升到 h¹/²+o(1)/ε 的误差。该框架可推广到更一般的“边可分解”图优化问题，实现 Steiner 树、p‑median 等问题的私有估计。 主要技术包括：
- 单边（single‑edge）邻接的差分隐私定义；
- Exponential Mechanism 结合秩统计（order‑statistic）用于私有地挑选影响大的边；
- Propose‑Test‑Release（PTR）机制保证残差校正的灵敏度仅为 O(√C)；
- 递归合同（recursive contraction）与分隔器（separator）方法结合，实现终端集合规模的几何压缩；
- 通过边可分解（edge‑decomposable）结构把全局最短路径问题拆解为子问题，保证无额外的灵敏度损失。 本文未使用具体实验数据集，而是以理论分析为主。若需实验，可选取公开的交通网络或社交网络图（如 SNAP 数据集）作为公共拓扑，随机生成非负边权来检验误差上界。 与过去的最佳公开路径基线（O(n¹/⁴)）和 1‑边邻接下的 O(√n/ε) 方案相比，提出的机制在平面图上实现了与下界匹配的 n¹/⁴+o(1)/ε，且在一般图上将误差从 O(√n/ε) 降至 n¹/³+o(1)/ε，改进幅度可达 O(n¹/⁴)。实验与理论证明显示，该方案在保持多项式时间的同时，误差上界优于现有所有公开结果。 局限性包括：
- 仅适用于公共拓扑、私有边权的设定；
- 采用单边邻接（single‑edge）而非更强的 ℓ₁ 邻接；
- 需要假设所有边权为非负且不作上界限制；
- 对于非常大规模图，尽管算法是多项式时间，但常数因子较大，实际实现可能受限；
- 只考虑纯加性误差，未讨论乘法误差或更复杂的查询类型。

---

## 209. Don't Waste Tokens: Relaxed Resampling Speculative Decoding (RRSD) for Autoregressive Image Generation

**arXiv ID:** 2612.16102 | [PDF](https://arxiv.org/pdf/2612.16102v1)

**作者:** Juhyung Ha `[一作]` (Indiana University), David J Crandall `[通讯]` (Indiana University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Text`

在自回归图像生成中提出一种新的推理方法RRSD，允许在一次前向传播中完成多个token的验证和生成。 创新点在于利用视觉token嵌入相似度来放宽接受规则，在token被拒绝后仍可继续验证后续token，从而在保持视觉质量的同时显著加速生成。 核心技术包括目标分布采样（Target Resampling）、首次命中选择（First‑Hit Selection）和放宽继续（Relaxed Continuation）以及基于视觉token相似度的阈值判断。 使用MS‑COCO 5k（图片描述）和PartiPrompts（多样化prompt）作为评估数据集，并在LlamaGen‑XL Stage II、Lumina‑mGPT 7B及Anole‑7B等模型上测试。 与标准AR推理及多种Speculative Decoding方法（SJD、SCD、SJD‑PAC、GSD、CSD、PJD、LANTERN等）比较，RRSD在所有基准上获得最高的平均接受长度和6–7倍的墙钟加速，同时在LlamaGen‑XL上维持甚至提升CLIP、HPS、AS、IR等图像质量指标。 局限性包括：1）偏离原始AR采样分布，导致教师强迫NLL上升，可能影响生成多样性和分布一致性；2）在某些模型（如Lumina‑mGPT）上HPS和ImageReward略低；3）对相似度阈值和采样预算的设置敏感，需要经验调参。

---

## 210. Robust 3D Spatial Reasoning under Point-Cloud Degradation: From Diagnosis to Geometry-Anchored Visual Token Restoration

**arXiv ID:** 2612.16572 | [PDF](https://arxiv.org/pdf/2612.16572v1)

**作者:** Chao Hu `[一作]` (Shenzhen University), Jie Xu `[通讯]` (Chinese University of Hong Kong, Shenzhen)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Point Cloud` `Multimodality`

提出SQA3D-C基准和GeoAnchor适配器，评估并提升3D-LMM在受损点云下的空间推理鲁棒性。 创新点在于以decoder-facing token evidence为干预目标，并通过anchor匹配的教师监督实现无须重训练的恢复。 采用点云去噪、局部邻域聚合与残差门控机制，并结合对齐正则化的训练损失。 使用SQA3D-C（对ScanNet点云的15种控制失真），并在ARKitScenes-SQA和MMVR-SQA真实数据集上进行零样本转移验证。 与冻结的3D-LLaVA、Chat-Scene、LL3DA、GeoFormer、InternVL3和Qwen等模型对比，GeoAnchor在大多数失真场景下提升EM约22%并保持清晰数据性能。 局限性包括对计数任务的恢复不足、无法补全缺失实例以及对大尺度稀疏点云的鲁棒性仍待提升。

---

## 211. Unison: SLO-Driven Bandwidth Scheduling for Elastic LLM Serving

**arXiv ID:** 2612.16457 | [PDF](https://arxiv.org/pdf/2612.16457v1)

**作者:** Junjie Chen `[一作]` (Hunan University), Guo Chen `[通讯]` (Hunan University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

提出并实现了 Unison，一个动态网络调度器，用于在 LLM 扩容时在推理流量与模型权重传输之间分配计算网络带宽，以最大化联合 SLO（TTFT 与 TPOT）达成率。 创新点在于：利用实时服务状态与工作负载预测，结合 Joint SLO Attainment Maximization（JSAM）算法，对共享链路的带宽进行 SLO 目标驱动的动态划分，并通过 RDMA 发送窗口限制实现毫秒级的带宽回收。 采用工作负载与性能分析器预测、离线性能模型、事件驱动的 JSAM 仿真、Linux DCB NIC 速率上限、RDMA 发送窗口控制、ModelExpress 加载器以及 Foundry 运行时恢复等技术。 使用四个 BurstGPT 实际流量窗口，并以 Qwen3-1.7B 与 Llama3.2-3B 两大 LLM 进行评估。 将 Unison 与严格推理优先（SP）、公平共享、SJF、EDF、Karuna 等五种基线对比；在 colocated 与 prefill–decode disaggregated 部署中，Unison 的联合 SLO 达成率提升约 1.33–1.58 倍，TTFT 与 TPOT 指标均显著改善。 局限性包括：仅采用硬性 TTFT/TPOT 的二值化 SLO，无法处理软期限或分级服务需求；在链路异构或极端动态负载场景下的预测误差和状态一致性问题仍待解决。

---

## 212. Error Rates of Uplink NOMA With Dynamic SIC: Exact Analysis and High-SNR Behavior

**arXiv ID:** 2612.15837 | [PDF](https://arxiv.org/pdf/2612.15837v1)

**作者:** Khairi Ashour Hamdi `[一作]` (University of Manchester), Abdulkarim Al Hanif `[通讯]` (King Khalid University)

**关键词:** `Information Theory`

本文针对上行功率域NOMA中的动态SIC，建立了基于“排序门控特征函数”的解析框架，能够在不枚举所有解码顺序的情况下，得到不同调制（Gray映射PAM、QAM、PSK）下各用户与SIC阶段的精确误码率（BER）与符号误码率（SER），并对不完美CSI及误判传播给出了分析与上限；同时对高SNR极限进行了深入研究，给出了错误极限与分数阶多样性等结果； 创新点包括：①将每个用户的“强/弱”状态通过门控函数条件化，仅对待检测用户的功率做条件，利用条件独立性得到单用户OGCF并乘积求整体干扰分布；②首次给出动态SIC下的精确BER与SER闭式积分表达式，避免了对所有解码序列求和；③提出归一化峰值干扰κ的概念，精确预测误码极限与多样性；④在BPSK情形下给出阶段2的完整误码率并对后续阶段给出上下界； 主要技术手段为：特征函数（CHF）与门控特征函数（OGCF）求积；Marcum Q函数及其推广、Bessel函数展开；高SNR极限分析与极值分布理论；Monte Carlo仿真验证； 采用理想Rayleigh衰落模型、无符号干扰、MRC接收，仿真参数包括N用户、N_r天线、均等或不同平均功率、固定SNR范围；无真实数据集，全部为仿真生成的数据。 通过与传统高斯干扰模型、固定顺序SIC结果以及已知近似方法比较，证明该方法在所有SNR下与仿真完全吻合；在高SNR下能准确预测误码极限并揭示分数阶多样性，传统高斯模型对κ=1时预测错误极限、对κ>1时过低；对误判传播给出的上下界在实际仿真中十分紧凑。 局限性：仅对Rayleigh衰落、同步单天线用户、固定传输功率且未考虑符号间干扰的场景有效；误判传播的精确结果仅在BPSK下可得，其他调制仅给出上限；未讨论多天线联合检测、异步用户、其他线性接收机等；

---

## 213. Verdicts, Not Traces: Cross-Layer Profiling of Language-Model Training with an In-Process Rules Engine

**arXiv ID:** 2612.15542 | [PDF](https://arxiv.org/pdf/2612.15542v1)

**作者:** Nilesh Shinde `[一作]` `[通讯]` (Aurora Innovation), Nilesh Shinde (Aurora Innovation)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出了 torchguard 以及三层堆栈（torchguard、stallscope、nccl-doctor）实现了低开销、始终开启的 PyTorch 训练过程可观测层，能够根据 YAML 规则实时发出诊断 verdict 并与节点/网络层关联。 通过在训练进程内部以零代码改动方式采样 per‑step 时序，基于 operator‑authored 规则进行即时评估，跨 rank 误差检测与后端深度捕获的分层诊断模型，实现了无量级追踪开销的始终开启可观测。 使用 PyTorch 钩子（前向/后向、优化器、dataloader）、YAML 规则 DSL、跨 rank all‑gather 差分检测、stallscope 节点级 RDMA/CPU 计数、nccl-doctor 日志分析，以及统计阈值与持久化检测。 在 Lambda Cloud 8×A100 80GB 节点上使用 OpenWebText（226M 令牌）训练三种模型，另外在 2‑node A10 机器上使用 TinyShakespeare（8k 令牌）进行网络瓶颈实验。 通过与无监控、torch.profiler 窗口捕获、以及 1.3B 规模验证的 A/B 对比，展示 torchguard 开销 ≤3%（可忽略）且不增加显存占用；在 2‑node 网络实验中，尽管通信成本提升 4.7–7×，但节点层仍能检测到未计入的时间。 仅在单机或 2‑node 规模下验证，未覆盖大规模多机、多 GPU 复杂 DDP 变体；对通信层仅能检测计数，无法在 host‑side enqueue 阶段准确定位 GPU 等待；规则阈值需手动调优，且对动态 batch/序列长度不鲁棒。

---

## 214. Equations, Not Networks: LLM-Written Robot Models for Data-Efficient Control from One Video

**arXiv ID:** 2612.16265 | [PDF](https://arxiv.org/pdf/2612.16265v1)

**作者:** Maxim Mednikov `[一作]`, Oren Gal `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Ordinary Differential Equation` `Video` `Text`

本文提出一种方法，利用大型语言模型（LLM）根据少量演示视频或一句描述自动生成机器人连续时间动力学方程，并在该方程上训练标准控制器（PPO或MPPI），随后在目标机器人上执行，仅需数千步即可逼近真实物理仿真下的性能； 创新点在于将LLM用于自动化“灰盒”动力学建模，消除人类工程师对物理方程的手工编写；通过少量实验数据对参数进行识别，并在循环中迭代修订模型；以及在同一模型上对多种控制器进行验证，展示解析方程在少样本下的优越泛化性； 技术手段包括：LLM生成的可微分代码（JAX实现）、多步射击与Levenberg–Marquardt优化用于参数识别、基于固定任务规范的PPO/MPPI控制、模型集成与参数随机化、闭环预测误差诊断与迭代修正； 使用了六个任务的数据集，来自MuJoCo Menagerie的Unitree Go2四足机器人（步行、倒立、半转跳）和Franka Panda机械臂（抓取+抬升、推箱、堆叠）等视频演示和单句描述； 比较方法：将LLM生成模型训练的控制器与在真实物理仿真下直接训练的模型进行对比，并与同样数据拟合的神经网络动力学集成进行对比。结果显示，LLM模型下的控制器在三次重复中均能达到接近真实仿真“天花板”得分，所需目标机器人步骤约为模型自由学习的 10^2–10^4 倍，显著降低采样成本；相比之下，神经网络模型即使在训练轨迹上误差更低，却在闭环控制中表现差，导致得分极低； 局限性包括：实验全部在仿真环境完成，未验证在真实机器人上的鲁棒性；任务规范、奖励、控制器等被固定，无法检验模型生成对控制设计的自动化；LLM可能依赖其对MuJoCo和机器人规格的先验知识，尚未证明在完全未知硬件上的可迁移性；

---

## 215. Adaptive Memory-Augmented Large Multimodal Model for Unified Video Segmentation and Understanding

**arXiv ID:** 2612.16148 | [PDF](https://arxiv.org/pdf/2612.16148v1)

**作者:** Jingfeng Gou `[一作]` (Lanzhou University), Tat-Seng Chua `[通讯]` (National University Of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Video` `Multimodality` `Benchmark`

提出了一个可插拔的适应性记忆增强框架AMaSa2VA，用以显式检索并融合与当前指令相关的历史视觉证据，提升视频分割与理解的鲁棒性。 创新点在于：①基于对象中心的压缩记忆库与任务条件的稀疏检索；②轻量级提示适配器与自适应门控融合；③兼容性感知的回退路由，避免历史噪声导致的负迁移。 使用的核心技术包括：大规模多模态语言模型（Sa2VA）、SAM‑2分割解码器、对象级特征压缩、余弦相似度稀疏检索、适配器训练（教师-学生蒸馏）以及阈值化回退策略。 在视频分割方面评测了MeViS、ReVOS、Ref‑DAVIS17；在视频问答方面评测了Video‑MME；同时在多个模型规模（1B、2B、3B）上进行验证。 与原始Sa2VA及其他同类方法对比，AMaSa2VA在所有分割基准上均实现了1.4~7.0点的提升（J&F指标），在Video‑MME上提升了1.6~2.9点，多任务统一框架下保持了可观的性能。 局限性包括：稀疏帧采样导致长时序信息覆盖不足；对象级记忆的质量依赖于分割精度；回退阈值需离线校准，对不同数据集可能需重新调参。

---

## 216. LG-MVSNet: Local Geometry-Guided Distribution Transport for Multi-View Stereo

**arXiv ID:** 2612.16250 | [PDF](https://arxiv.org/pdf/2612.16250v1)

**作者:** Kaiqiang Xiong `[一作]` (AgiBot Genie), Maoqing Yao `[通讯]` (AgiBot Genie)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Transformer` `Image` `Point Cloud`

提出一种基于局部单目几何的分布传输方法（MGT），通过学习像素间的深度映射并在不同候选网格之间按区间积分分配匹配概率。 创新点在于将可逆的、由单目深度比率定义的几何映射与多视匹配概率结合，能够在不同深度候选分布间精确搬移证据，并通过门控控制其影响。 使用的技术包括MVSFormer++骨干网络、冻结的UniK3D单目深度先验、DINOv2特征、学习的映射网络、概率区间积分、邻域权重和门控机制，以及跨视角成本交换的源分布引导。 在DTU数据集上训练，并在Tanks & Temples（Intermediate、Advanced）以及BlendedMVS上微调验证。 与MVSFormer++、MonoMVSNet、EC-MVSNet等基线相比，DTU上整体误差降至0.270 mm，Tanks & Temples的平均F-score分别达到69.47（Intermediate）和45.03（Advanced），在所有对比方法中均获得最佳表现。 局限性包括：若单目几何预测错误，映射可能将证据错误地移动到目标网格；单次四邻域更新限制了空间传播范围；在单目排序错误时无法逆转，且对不合理映射的拒绝仍需依赖门控与重叠检查。

---

## 217. Training-Free Agent-Object Interaction Video Generation via Target Grounding and Frequency-Selective Guidance

**arXiv ID:** 2612.16660 | [PDF](https://arxiv.org/pdf/2612.16660v1)

**作者:** Jaehyun Lee `[一作]` (Seoul National University), Nojun Kwak `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Vision-Language-Action Model` `Vision Language Model` `Image` `Video` `Text` `Multimodality`

提出一种训练‑free 框架，利用推理时的注意力与频率引导，帮助冻结的 Image‑to‑Video (I2V) 模型在单图中完成目标指向的交互视频生成。 创新点在于（1）Attention‑Mass Guidance (AMG) 通过优化早期 latent 以把目标词的注意力聚焦到用户给定的 mask 区域，实现实例级定位；（2）Blended Low‑Pass Guidance (BLG) 采用选择性低通滤波的辅助图像，并与原图引导融合，既缓解高频细节对运动的抑制，又保持背景一致性；两者在推理阶段协同工作，无需额外 fine‑tuning。 核心技术包括：冻结的 Wan 2.2‑TI2V‑5B I2V 模型；latent 级别的交叉注意力提取与 mask‑mass 损失；梯度导向的 latent 优化；classifier‑free guidance 与辅助图像的频率选择性处理与混合。 使用 COCO、BEHAVE、Ego‑Exo4D 三个公开数据集，共 400 条人‑物交互案例，并用 Claude Opus 5.5 自动选取目标对象和生成交互提示。 与基准 TAViD（需要 LoRA fine‑tuning 的 3D 交互模型）对比；在 Contact Score、Interaction Score 及 VBench 视觉质量指标上，训练‑free 方法在多帧持续接触、交互完成度和画面一致性上均优于 TAViD，且不需要额外训练。 限制主要体现在：（1）对极端视角或高度遮挡的目标识别仍易失败；（2）BLG 可能导致背景微调不足，偶尔产生轻微视觉伪影；（3）方法对推理速度有一定负担（额外 latent 优化与双分支引导）。

---

## 218. JoyAI-Retail-VL: E-Commerce Native Multimodal Foundation Models

**arXiv ID:** 2612.16321 | [PDF](https://arxiv.org/pdf/2612.16321v1)

**作者:** Sule Bai `[一作]` (JoyAI-Retail Multimodal and AIGC Group), Ke Zhang `[通讯]` (JoyAI-Retail Multimodal and AIGC Group)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Recognition` `Classification` `Transformer` `Vision Language Model` `Mixture of Experts` `Chain-of-Thought` `Reinforcement Learning` `Prompt Engineering` `Multimodality` `Image` `Text` `Benchmark`

开发了 JoyAI‑Retail‑VL 三种规模的多模态基础模型（27B Dense、35B‑A3B MoE、4B Dense），用于电商视觉搜索、商品识别、内容审核、工具调用等多业务场景。 创新点包括三层能力‑任务树驱动的数据构造、分阶段训练（域中训练→SFT+RL→OPD）、WAM 动态提示加权、RoadMOPD 多教师 on‑policy 蒸馏，以及 FlowTrain 异步解耦训练框架，实现领域专精与通用能力兼顾且可高效部署在国产 AI 加速器。 使用多模态交互编码器、Gated DeltaNet 混合注意力解码器、Mixture‑of‑Experts、链式思维 (CoT) 监督、强化学习（GRPO + SAPO + WAM）、多教师蒸馏 (RoadMOPD)、异步多线程分布式训练 (FlowTrain) 等技术。 数据集包括 JD 电商业务日志（产品图、描述、评论、交互日志）与公开多模态数据集（OCRBench、MMBench、MMStar、OMNIDocBench 等），并通过 QA 构造、噪声增强等方法生成 13,109 题目、59 评测集的 JoyAI‑Retail‑VLBench。 与同规模通用基准模型比较，在 JoyAI‑Retail‑VLBench 59 组评测中，27B 与 35B‑A3B 在思考模式下分别 83.1 / 80.7 分，超越 GPT‑6‑Astra 等最强基线；4B 在非思考模式下亦领先多种开源模型。通用基准评测中，JoyAI‑Retail‑VL 在多图理解、高清感知、OCR、GUI 等领域均表现更优。实际生产中，JD 平台视觉搜索提升点击率和转化率，模型延迟仅 0.62–1.80 秒。 局限性：仍需大量业务标注与日志；多模态推理与工具调用的通用性受限于训练覆盖的业务范围；较大规模模型受硬件成本限制；极端多轮交互或跨语言场景下的鲁棒性尚待进一步验证。

---

## 219. Perturbing the Path: Hard-Clock Flow Matching as a Limited-Data Regularizer

**arXiv ID:** 2612.16330 | [PDF](https://arxiv.org/pdf/2612.16330v1)

**作者:** Hyun-Tae Choi `[一作]` (Chung-Ang University), Byung-Woo Hong `[通讯]` (Chung-Ang University)

**关键词:** `Machine Learning` `Generation` `Flow-based Model` `Score-based Model` `Ordinary Differential Equation` `Stochastic Differential Equation` `Image`

在流匹配中引入硬时钟路径，通过随机隐藏每个像素的解锁时间来扰动训练路径，从而减少对少量训练样本的过拟合 硬时钟路径保持端点、损失形式和采样器不变，却在空间层面异步启动，形成隐藏的路径信息和响应约束，显著提升少样本生成质量 使用流匹配（Flow Matching）框架、隐空间自编码器、硬时钟随机解锁、平方误差损失、Euler/DOPRI5 ODE采样 FFHQ、CelebA‑HQ、LSUN‑Church、AFHQ‑v2（猫、狗、野生）等图像数据集 对比基线FM、均值调度、标量时钟、权重衰减等；在所有六个少样本设置下，硬时钟FM在FID下降、召回提升方面均优于基线；随着训练集增大，优势逐渐消退 优势随数据量增大而减弱；实验仅在单一随机种子下验证；对复制模式的诊断有限；在完整数据量时，硬时钟FM的性能略逊于传统FM

---

## 220. FuseFlow: Mega Kernel system for General and Efficient Computation and Communication Overlapping

**arXiv ID:** 2612.16414 | [PDF](https://arxiv.org/pdf/2612.16414v1)

**作者:** Mingjun Zhang `[一作]` (Institute of Computing Technology, Chinese Academy of Sciences), Yujun Zhang `[通讯]` (Institute of Computing Technology, Chinese Academy of Sciences)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

提出了一种四算子 mega kernel，融合 GEMM、ReduceScatter、归一化与 AllGather，实现大语言模型推理中的高效通信-计算重叠。 创新点包括：①将四个算子统一融合为单核 mega kernel；②引入 rank-interleaved swizzling 与 chunk-level 通信解决粒度不匹配；③通过性能关键块剪枝与 kernel‑duration simulator 进行 O(s) 级别高效配置搜索。 使用了 warp specialization、Multimem PTX 指令、线程块 tile swizzling、事件驱动模拟器、NVLink byte model、CUTLASS、cuBLAS、NCCL 等技术。 在公开大模型 Qwen3‑32B、Llama‑3.3‑70B 及 MoE 模型 Qwen3‑30B‑A3B 上评估，并采集多种 GEMM 形状与 SGLang 推理框架下的数据。 与非重叠基线、AsyncTP、FLUX、TokenWeave 等方法对比，平均实现 1.04–1.28× 的推理延迟加速，1.31× 吞吐量提升，并接近 85% 以上的理论重叠极限。 局限在于仅针对单节点 TP，无法直接扩展到多节点；对小 M（解码阶段）工作负载效果有限；需要离线配置搜索来确定最佳 chunk 设置。

---

## 221. Does Answer Correctness Mean Knowledge Mastery? LLMs-Assisted Code Annotation for Knowledge Diagnosis

**arXiv ID:** 2612.15956 | [PDF](https://arxiv.org/pdf/2612.15956v1)

**作者:** Zhizezhang Gao `[一作]` (Northwest University), Jun Feng `[通讯]` (Northwest University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Chain-of-Thought` `Prompt Engineering` `Text`

提出一种基于大语言模型的两阶段代码知识注释框架，自动评估学生提交的功能正确代码是否真正体现了目标编程知识。 创新点在于将LLM同时作为教师评估者与审核者，构建“注释-验证-重注释”循环，显著提升注释一致性，并将评估维度扩展到功能正确性与知识掌握两条轴。 核心技术是DeepSeek‑V3 LLM，采用链式思维（CoT）提示与LLM-as-a-Judge自检机制，并在温度0.6下生成结构化JSON注释。 使用了从2020-2023年某高校CS1课程收集的43907份功能正确提交（380道题）以及包含289份AC代码的三道代表性任务子集进行手工验证。 通过对289份AC代码的人工核对，框架在知识点覆盖率上实现了平均38.4%完全符合目标知识，部分/完全不符合比例分别为29.01%/14.87%；在大规模实验中，功能正确率为79.59%，但仅56.12%完整体现所有知识点，显示功能正确与知识掌握显著不匹配。 局限包括高昂的算力成本（约每份代码15000 tokens）、仅评估功能正确代码而未覆盖错误提交，以及实验任务数量有限，缺乏更广泛的任务和环境验证。

---

## 222. Rebuilding an Enterprise Software Development Lifecycle Around Coding Agents: An Industrial Experience Report from the London Specialty Insurance Market

**arXiv ID:** 2612.15607 | [PDF](https://arxiv.org/pdf/2612.15607v1)

**作者:** Remo H. Jansen `[一作]` (Marsh), Kiara McFadden `[通讯]` (Marsh)

**关键词:** `Software Engineering` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text`

重新设计企业软件开发生命周期，将Scrum仪式替换为基于LLM编码代理的持续流程，构建可执行发现管道，去除估算并采用验证中心质量模型。 ①将传统交付角色编码为专门化代理后废弃无效仪式；②通过可抛弃原型到行为驱动需求的可执行发现管道；③用持续拉取流代替Sprint计划；④建立显式机器可检验约束与分层风险驱动的验证体系。 LLM编码代理、静态类型、数据库状态机约束、规则引擎、自动化测试、CI、Playwright截图、专用沙箱原型仓库。 仅使用自身项目Broker WorkBench的业务需求和代码仓库；无公开数据集。 对比原Scrum计划与实际交付；发现提前约12个月上线，成本下降约60%，每月交付容量提升3–4倍；周期时间大幅缩短，部分功能当日即可发布。 单案例、无对照实验，估算误差混入结果，团队与工具变更多，难以归因；对监管严格、需要高审计的环境可迁移性受限；依赖具备原型技能的领域专家。

---

## 223. When Correct Access Control Over-Delivers: A Case Study on Measuring Information-Type Exposure in LLM-Based Document Retrieval

**arXiv ID:** 2612.15633 | [PDF](https://arxiv.org/pdf/2612.15633v1)

**作者:** Rya Thornton `[一作]`, Manaak Gupta `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Retrieval` `Transformer` `Large Language Model` `Biomedical Data` `Electronic Health Records`

研究了在LLM驱动的文档检索系统中，文档级访问控制导致信息类型过度交付的现象，并在原有 Contextual Integrity (CI) 门控的基础上加入了基于主体关联的类型级检查，构建文档内容词汇表、信息类型抽取器、主体关联分类器和角色–类型权限表，对该机制在合成临床语料库上的表现进行量化评估。 ①首次量化了“信息类型过度交付”在正确的文档级授权下的比例；②提出了不依赖模型判断、在门控之外完成类型级授权的完整流程；③揭示了文档级授权与类型级授权的互补性以及当文档包含多种信息类型时，单一角色无法完整获取整份文档的结构性限制。 使用了：
- Deterministic Contextual Integrity (CI) gate；
- 16 种信息类型的封闭词汇表与 39 条基于规则的抽取器；
- 规则驱动的主体关联分类器；
- 角色–类型权限矩阵；
- 对门控进行单调性、无内容依赖、无状态性等属性的检验；
- bundle‑coverage 概率模型评估多类型文档可达性。 采用了由 Tennessee Tech University 生成的合成临床语料库，包含 105 份文档、24 名请求者（6 个角色）、16 种信息类型，共 2,520 条请求–文档流。 通过对比基线门控与扩展门控，评估了 81/259（31.3%）的过度交付被阻止且未出现 600 条流的误阻；角色字段与类型检查在 2,342 条拒绝中各自阻断了不同子集，互补性得到验证；扩展门控后 67/105 文档变为不可访问，bundle‑coverage 模型预测 66.01/67，说明模型对不可达性的预测相当精确；总体而言，扩展门控显著降低了信息泄露风险。 局限性包括：
- 语料库为合成并先行标注，可能夸大标签与内容的不匹配；
- 抽取器和分类器在同一数据上微调，评估结果可能偏优；
- 仅有单个标注者完成人工标签，缺乏交叉验证；
- 误阻分析仅覆盖 600 条流，未能统计全量误阻率；
- 角色–类型权限表由单一作者人工制定，缺乏外部验证；
- 研究关注信息类型进入模型上下文的风险，未检验模型是否会泄露已被检测的类型。

---

## 224. When Reasoning Overrides Seeing: Diagnosing Conflicts Between Visual Evidence and Reasoning Chains in Multimodal Judges

**arXiv ID:** 2612.16726 | [PDF](https://arxiv.org/pdf/2612.16726v1)

**作者:** Yaying Chen `[一作]` (Zhejiang University), Chao Li `[通讯]` (Zhejiang Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Chain-of-Thought` `Image` `Text` `Multimodality`

构建了一个包含自然模型错误和配对图像推理链的基准，评估视觉语言模型（VLM）判断者在存在错误推理链时是否会误判；进一步通过分阶段控制推理链（观察阶段与推理阶段）探究误导来源。 首次系统量化错误推理链对VLM判断者的误导效应，并将误导分解为观察错误与推理错误，发现观察错误（尤其是对象身份和空间关系错误）对误导影响更大；提出阶段控制的匹配对比方法用于精细诊断。 采用基于提示的链式推理（CoT）、视觉语言模型（Qwen3‑VL、InternVL、MiniCPM、DeepSeek‑Flash、Phi‑4‑multimodal）以及自动化验证器（DeepSeek‑Flash）和程序化生成/校验框架来构造和验证推理链。 使用VQAv2、GQA、M3CoT、MagicBrush、OmniDiff五个公开数据集，以及自制的Blender渲染场景图像。 通过比较仅给答复与给答复+错误推理链两种条件下的拒绝率，计算Δ_rej并分析转移率；在阶段控制实验中对不同错误子类型计算族内平均Δ_rej，形成Γ_stage差异。实验表明所有六个评判者在给错误推理链时的错误答案拒绝率下降，Δ_rej均为负；观察错误导致的误导更明显，Γ_stage均为正，置信区间不跨零。 实验受限于自动化验证器可能未覆盖所有错误类型，且样本规模受可用数据集限制；仅评估了图像-文本冲突场景，未考虑更复杂的多模态推理链；模型的内部解释性与错误诊断机制仍不完善。

---

## 225. Multi-Scale Frequency Domain Learning for High-Frequency Trading via Hierarchical Reinforcement Learning

**arXiv ID:** 2612.16415 | [PDF](https://arxiv.org/pdf/2612.16415v1)

**作者:** Yu Liu `[一作]` (East China Normal University), Yuqi Liang `[通讯]` (Seek Data Group, Emoney Inc.)

**关键词:** `Computational Engineering, Finance, and Science` `Reinforcement Learning` `Time Series` `Tabular` `Finance Related`

提出MedalHFT框架，将高频交易拆分为市场自适应分解、频域观察和双记忆协调的分层强化学习流程； 将趋势/波动/流动性三维MAD分解与多尺度FFT特征融合，并设计双记忆管理器实现专家策略的动态权重调度，显著提升对非平稳市场的适应性； 使用深度强化学习（Dueling DDQN+PPO）、Pelt变点检测、FFT频域分解、门控频谱融合以及双向记忆检索等技术； 构建并使用六种主流加密货币（BTC、ETH、BNB、SOL、LINK、LTC）的高频分钟级数据集，包含订单簿与多尺度因子； 与八种基线方法（DDQN、DDPG、CLSTM‑PPO、MacroHFT等）进行对比，MedalHFT在所有资产上实现最高总回报率（TRR），并在Calmar Ratio、Sharpe Ratio等风险调节指标上显著优于对照组； 对低流动性或噪声较大的资产提升有限，专家训练高度依赖资产特定模式，迁移学习表现不一，对分解阈值和超参数较为敏感。

---

## 226. State-Grouped Task Memory and Repeated Reads in LLM Agents for Batch Verification

**arXiv ID:** 2612.16239 | [PDF](https://arxiv.org/pdf/2612.16239v1)

**作者:** Zehua Zhang `[一作]` (Independent Researcher), Lanyu Li `[通讯]` (Independent Researcher)

**关键词:** `Artificial Intelligence` `Agentic AI` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本文比较了两种检索列表布局——按ID顺序加状态计数与按状态分组——在语言模型代理清除历史后重读页面的行为，旨在减少不必要的数据库调用并提升工作流完成率。 创新点在于通过在检索列表中引入状态分组来改变条目顺序和标签位置，显著降低了被清除页面的重复读取，并提升了批量提交的完整性。 技术手段包括使用Claude Haiku 5.5语言模型、工具调用脚本、两种不同的列表布局、清除历史的固定阈值、以及配对重抽样与95%置信区间的统计分析。 实验数据集为12个合成发票批次和12个合成售票批次，每批32条记录（含16个本地候选和11个验证键），共96次运行。 比较方法为在清除历史后前20次工具调用中计数完全相同的数据库重读次数，并在第160次调用时评估清晰完成与写入正确性；结果显示分组布局将平均重读次数从10.21降至4.73，并将完整完成率从62.5%提升至89.6%。 局限性包括仅使用单一模型（Claude Haiku 5.5）、仅测试两种模板的合成数据、分页规则固定、未检验对其他工作流或真实数据的迁移性。

---

## 227. Adaptive Fusion of Fuzzy and Crisp Regimes for Renewable-Energy Forecasting: A Neutrosophic Random Forest Framework

**arXiv ID:** 2612.16700 | [PDF](https://arxiv.org/pdf/2612.16700v1)

**作者:** Shafqat Iqbal `[一作]` (University of Nova Gorica), Xiufeng Liu `[通讯]` (Technical University of Denmark)

**关键词:** `Artificial Intelligence` `Time Series` `Agriculture Related`

提出并实现了 Dual Clustering Neutrosophic Random Forest (DCN‑RF)，一种基于模糊与 K‑means 双聚类融合、neutrosophic 不确定性编码和全局‑局部随机森林的直接多时域可再生能源发电预测框架。 创新点包括：① 使用重建误差自适应权重融合 Fuzzy C‑Means 与 K‑Means 的聚类结果；② 通过 Truth、Indeterminacy、Falsity 三元 neutrosophic 描述量捕捉操作模式支持、模糊性与两聚类间不一致性；③ 将这些不确定性特征与传统时序滞后输入相结合，构造全局与基于聚类成员重权重的局部随机森林，并通过验证自适应置信门控与收缩机制抑制不稳定校正。 使用的技术包括：模糊 C‑Means、K‑Means、重建误差加权融合、neutrosophic 集合理论、随机森林、时序滞后特征、验证自适应置信门控、收缩调节、Holm‑调整 Diebold‑Mariano 统计检验。 采用八个欧盟国家（比利时、法国、德国、西班牙）的每小时光伏和风电发电时间序列，约 21 个月（共 4×2=8 条数据集），用于训练、验证和无泄漏测试。 与持久性、统计模型（ETS、ARIMA、SARIMA、Prophet）、SVM、传统 RF 以及单聚类 RF（FCM‑RF、KMC‑RF）在 1/3/6/12/24 小时直接预测上进行 RMSE/MAE/MSE、排名和 Holm 调整的 Diebold‑Mariano 比较。DCN‑RF 在六个数据集上排名第一，平均 RMSE 排名 1.375，DM 检验在 400 次比较中 251 次显著获胜，且对信息匹配的 RF 基准无显著劣势。 局限性：① 并非在所有数据集和时域均表现最佳，部分时段与单聚类 RF 竞争激烈；② 仅使用单变量历史，无外部气象或多维特征；③ 未提供概率预测区间、缺失/噪声鲁棒性验证，未来需扩展多维输入、滑动窗口更新及不确定性区间预测。

---

## 228. From Semantic Intent to Validated Core Actions: GenAI and Agentic AI for 6G Core Management

**arXiv ID:** 2612.15522 | [PDF](https://arxiv.org/pdf/2612.15522v1)

**作者:** Anjie Qiu `[一作]` (RPTU University Kaiserslautern-Landau), Hans D. Schotten `[通讯]` (RPTU University Kaiserslautern-Landau)

**关键词:** `Networking and Internet Architecture` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Multimodality` `Image` `Video` `Audio` `Benchmark`

本文通过系统化整理 148 条与 6G 核心网络语义管理相关的文献，提出了一个基于意图、语义状态、候选动作、验证合同和结果跟踪的五元组接口 𝒢_sem，并给出了相应的任务卡和评估框架，量化了当前研究在直接证据、成熟度和行动面上的分布。 创新点在于：①将 GenAI 与 Agentic AI 明确区分，强调后者负责观察-计划-验证-执行闭环；②定义了 6G 核心网络专属的 typed mobility/session action surface，要求动作必须满足验证合同并能回滚；③提出了 𝒢_sem 这一基于标准（3GPP/ETSI）与语义状态的统一接口，填补了从应用语义到核心网络动作的空缺；④提供了面向语义核心管理的基准任务卡和评价方法，明确了评测维度。 采用的技术包括：大规模语言模型（GenAI）用于意图解析与语义状态构建；Agentic AI 框架（如 Agentic-AI Core、AgentRAN）实现观察-计划-验证-执行循环；3GPP TS 23.501/23.502、NWDAF、ETS ZSM 等标准为动作验证与约束提供规范；RAG/KG、数字孪生、RAN‑Core 协调等技术作为验证与回滚支持；以及多模态输入（文本、图像、视频、音频）扩展语义状态。 研究使用的主要数据集为已收集并编码的 148 条文献的元数据信息；在评估任务卡中引用了现有基准集合（TeleQnA、6G‑Bench、WirelessAgent++、Telco‑GAIA 等），但未使用统一的真实网络流量或公开数据集，而是基于数字孪生与测试平台构造的仿真场景。 比较方法：对 33 条直接证据的实现进行功能和性能对比，重点考察决策时间、动作可行性、回滚能力和结果追踪。报告结果显示，典型系统的 end‑to‑end 决策时延在 6.9–9.3 s 之间，远高于 5G 终端切换/会话管理的毫秒级时延；不同系统评估指标不统一，导致无法直接排序。总体而言，已有系统在意图解析与动作生成上已取得进展，但在完整闭环验证、RAN 可行性协商与回滚等关键环节仍显不足。 局限性：①缺乏完整的 end‑to‑end typed mobility/session 循环实现；②评估基准尚未覆盖完整的语义核心管理情景，评测指标缺乏统一；③研究仅基于 148 条文献的固定快照，未覆盖所有相关工作；④多数系统只到 L4 成熟度，缺少真实网络部署验证；⑤性能报告不具可比性，未体现实际网络条件下的真实时延与资源开销。

---

## 229. Covariance Weighting and the Low Cross-Run Linkability of Motor EEG Decoder Scores, with Cross-Day Tests

**arXiv ID:** 2612.16291 | [PDF](https://arxiv.org/pdf/2612.16291v1)

**作者:** Hao Xu `[一作]`, Anmin Gong `[通讯]`

**关键词:** `Cryptography and Security` `Safty and Privacy` `Time Series` `Biomedical Data`

研究了运动脑机接口（EEG）解码器输出的可链接性，比较解码器得分与原始功率特征的身份识别难度，并探讨协方差加权对可链接性的影响； 发现协方差加权的线性判别得分比原始功率特征更难以进行身份链接，且任务信息本身对链接几乎无影响； 采用线性判别（Fisher/LDA）、随机高斯方向、协方差加权随机方向、打乱标签重拟合、切线空间逻辑回归、CSP+LDA等技术进行实验； 使用EEG Motor Movement/Imagery Dataset (EEGMMIDB)、两日记录的M3CV与OpenBMI三大公开数据集； 通过AUC、balanced accuracy、选择率等指标评估链接性能，实验显示：解码器得分的AUC显著低于功率特征；在跨日设置中，OpenBMI保持差异，M3CV差异减弱；加权去除后链接提升但解码准确性下降； 局限包括：仅使用公开实验室数据、每人最多两次录制、对跨日变化缺乏充分解释、未测试深度网络、仅测量链接而非其他隐私风险。

---

## 230. PRISM: Toward Simple, Robust, and Efficient Any-to-Any Multimodal Object Re-Identification

**arXiv ID:** 2612.15501 | [PDF](https://arxiv.org/pdf/2612.15501v1)

**作者:** Chengbo Huang `[一作]` (National University of Defense Technology), Xinwang Liu `[通讯]` (National University of Defense Technology)

**通讯引用:** 31802 | [OpenAlex ID](https://openalex.org/A5101727888)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Multimodality` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text`

提出了PRISM框架，解决任意多模态ReID问题，将查询和检索视为同构（Congruent）与不一致（Incongruent）两类检索，使用分区表示（C‑Token与I‑Token）在全局、局部和语义三层进行优化； 创新点在于将同构与不一致检索的冲突通过显式分区表示分离，构造CICA对齐跨模态身份中心，IFA差分聚合恢复局部互补信息，ITA通过训练时文本先验引导不一致表示； 使用的技术包括分区Token构造、CLIP/DINOv3视觉编码器、跨模态聚类中心对齐（CICA）、差分注意力聚合（IFA）、文本先验对齐（ITA）以及多尺度优化； 在四个公开基准上实验：RGBNT201、RGBNT100、MSVR310、WMVEID863； 与现有最强方法（如MDReID、TOP‑ReID等）比较，PRISM在整体平均mAP提升约4.5%（Rank‑1提升约4.1%），尤其在不匹配检索（Mismatch）上显著领先； 局限性包括对生成文本描述的依赖，文本质量会影响ITA效果；模型在极端光照或遮挡下的鲁棒性尚未充分验证；模型规模与训练成本相对较高。

---

## 231. Intercept Shift, Not Loading Drift: A Pre-Registered Decomposition of Deny-Feelings Effects on Functional AI-Wellbeing Metrics

**arXiv ID:** 2612.15524 | [PDF](https://arxiv.org/pdf/2612.15524v1)

**作者:** Jinyuan Zhang `[一作]` (Hubei University), ShengShuo Jiao `[通讯]` (Hubei University)

**通讯引用:** 2 | [OpenAlex ID](https://openalex.org/A5148434512)

**关键词:** `Computers and Society` `Explainability and Interpretability` `Large Language Model` `Text`

对Ren等人提出的三指标AI健康度评估协议在“否认情感”条件下，进行了预注册的贝叶斯β·δ测量不变性检验。 首次在LLM情感干预中系统检验测量不变性，区分负载漂移和截距偏移，发现自我报告截距下降且可跨队列复现。 贝叶斯层级β·δ模型、Pareto‑smoothed重要性抽样（PSIS‑LOO）加堆叠、Spearman相关估计器比较、留一族群交叉验证。 Ren等人设计的50条经验描述、30条行动选项、10条自评Likert项目的刺激；14个开源模型和4个前沿API模型。 通过堆叠权重、ΔELPD与显著性检验比较截距/载荷模型，结果表明截距模型获得全部堆叠权重；相关性估计器未出现显著优劣差异，跨族群泛化未达门槛。 验证仅覆盖否认情感提示，其他扰动未检验；前沿API样本量小导致估计器比较不确定；方差诊断未跨队列复现；停用按钮率低，行为外部验证不足。

---

## 232. GeoAlign-WAM: A 4D World Action Model for Generalizable and Robust Robot Manipulation Using Video Foundation Prior

**arXiv ID:** 2612.16256 | [PDF](https://arxiv.org/pdf/2612.16256v1)

**作者:** Zirui Li `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `World Model` `Transformer` `Vision-Language-Action Model` `Optical Flow` `Supervised Fine-Tuning` `Video` `Point Cloud`

本文提出了一种名为GeoAlign‑WAM的世界动作模型，结合视频先验和机器人基坐标系下的点图，实现了对机器人操控任务的几何感知与动作规划。 创新点包括：①在视频编码器中融合RGB与点图的宽度拼接，实现多模态信息的兼容性；②引入几何–动作对齐损失，将基于未来世界预测的辅助动作与当前动作专家的输出进行一致性约束；③在部署阶段仅使用当前上下文，移除未来图像与点图的合成，提高推理效率。 采用的技术主要有：视频基础模型（Wan2.2），基于流匹配的条件生成，Transformer多分支注意力结构，卷积读出辅助动作，以及对齐损失。 实验数据集包括：LIBERO、LIBERO‑Plus（视角、光照、背景等扰动）与LIBERO‑Occ（遮挡），以及在真实 Franka 机械臂上收集的三项手工对照任务。 与Fast‑WAM、VLA模型以及几何感知模型进行对比，GeoAlign‑WAM在LIBERO上达97.4%成功率，遮挡环境提高到83.1%（比Fast‑WAM提升11.9个百分点），在真实机器人任务中平均成功率84.0%（比Fast‑WAM提升13.3个百分点）。 局限性包括：需要准确的深度摄像头标定与点图生成，几何–动作对齐损失仅约束动作一致性并不能保证几何精度；对语言或光照变化的鲁棒性仍有提升空间。

---

## 233. RayCal: Calibrating Generic Ray Models for Any Camera from Video in the Wild

**arXiv ID:** 2612.16551 | [PDF](https://arxiv.org/pdf/2612.16551v1)

**作者:** Mukai Yu `[一作]` (Carnegie Mellon University), Sebastian Scherer `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Simultaneous Localization and Mapping` `Video`

本文提出了 RayCal，一种基于目标无关的通用摄像机射线地图校准框架。 创新点在于将稠密匹配与几何优化耦合，通过 Progressive Retracking 与 Iterative Track Admission 迭代改进射线和跟踪，并引入支持图评估局部精度。 使用 B‑spline 连续射线映射、预训练的 RoMa v2 稠密跟踪器、Levenberg‑Marquardt 联合优化以及自适应重跟踪技术。 在真实数据集 EuRoC、TUM‑VI、KITTI‑360 以及合成数据集 TartanAir V2 与 Replica 上进行评估，覆盖多种摄像机类型。 与 COLMAP、DroidCalib、PRaDA、UniK3D 等基线对比，RayCal 的平均角误差低至 0.02°，相较最强基线降低约 4–5 倍，且在多视角、复杂畸变条件下保持稳健。 局限性包括无法处理无限深度、动态场景或静止相机轨迹，需要在未来进一步扩展。

---

## 234. CanonSparse: Replaying Sparse Computation Patterns for Efficient Long-Context Reinforcement Learning

**arXiv ID:** 2612.16055 | [PDF](https://arxiv.org/pdf/2612.16055v1)

**作者:** Zhengding Hu `[一作]` (University of California, San Diego), Yufei Ding `[通讯]` (University of California, San Diego)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Reinforcement Learning` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text` `Sequential`

提出 CanonSparse，利用回放稀疏计算模式提升长上下文 RL 的执行效率。 创新性地将回放用于索引压缩、稀疏注意力重放和联合令牌‑专家放置，实现无损剪枝、压缩记录并显著降低 MoE 通信。 使用分组回放的低维子空间索引压缩、窗口+组联合位图编码、迭代联合放置优化，结合 SGLang+Megatron 框架。 实验数据集包括 DeepSeek‑V3.2、MiniMax‑M3、LongCodeQA、OpenSWE、LoongRL 等长上下文任务。 与 SGLang+Megatron、HiSparse、ReLibra 等基线对比，端到端速度提升达 2.09‑2.64 倍，训练吞吐量提升 2‑3 倍。 仍受极长上下文中回放记录尺寸与 GPU 内存限制约束，未覆盖所有稀疏注意力变体，需进一步压缩与通用化。

---

## 235. Generative Clustering of Irregularly Sampled Time Series with Latent ODEs

**arXiv ID:** 2612.16129 | [PDF](https://arxiv.org/pdf/2612.16129v1)

**作者:** Chao Han `[一作]` (University of Sheffield), Eleni Vasilaki `[通讯]` (University of Sheffield)

**关键词:** `Machine Learning` `Recurrent Neural Network` `Auto Encoder` `Ordinary Differential Equation` `Time Series` `Sequential` `Audio`

提出了一种结合高斯混合先验与连续时间潜在ODE的生成框架（L-ODE-GM），实现轨迹的联合聚类与重建，支持不规则采样与有限观测； 核心创新在于将轨迹聚类嵌入到连续时间生成模型中，即在潜在空间使用可学习的高斯混合先验，并通过变分推断与神经ODE共同优化，避免了传统后置聚类或单峰先验的局限； 采用神经ODE+变分自编码器+高斯混合先验，实验中使用ODE-RNN或RNN编码器与ODE解码器，进一步利用交叉折叠聚类稳定性用于无监督聚类数选择； 在三组数据集上评估：合成周期性轨迹、MuJoCo Swimmer 运动轨迹、日语 Vowels 语音序列； 与 RNN‑VAE‑GM、L‑ODE+post‑hoc GM 等基线在 ARI 与 MSE 上比较，L‑ODE‑GM 在不规则采样、观测噪声、缺失观测等条件下均取得更高聚类准确率和更低重建误差，尤其在聚类和重建任务中表现突出； 仅假设所有轨迹共享同一时间起点，未考虑个体观测时点的偏移与对齐，对长程医学或不对齐数据的适用性有限。

---

## 236. Sepia: A Public Framework for Evaluating Pathology Foundation Models on Immunohistochemistry

**arXiv ID:** 2612.16520 | [PDF](https://arxiv.org/pdf/2612.16520v1)

**作者:** Alexandre Filiot `[一作]` (Waiv), Peter Schüffler `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Object Detection` `Segmentation` `Benchmark` `Image` `Biomedical Data`

开发并发布了一个面向免疫组化（IHC）的公开基准框架，评估病理学基础模型（FM）在细胞检测、分割、组织级和切片级任务上的性能，并引入了跨扫描仪器的HER2对齐数据集。 创新点包括：1）整合17个公开IHC数据集和4个外部测试集，覆盖33种标记、11个器官/组织组，形成七类任务的完整评估体系；2）首次系统评估跨扫描仪器鲁棒性；3）提供标准化拆分、训练种子和bootstrap置信区间，促进可复现性；4）发现预训练于H&E+IHC的模型在多任务上表现优异。 技术手段：在冻结编码器权重的基础上为每个任务训练专门的预测头；使用多种评估指标（BA、QWK、Dice、mPQ、mF1、AUROC、Spearman相关系数等）；通过配对扫描数据评估预测一致性与特征相似度；采用bootstrap方法估计置信区间。 使用的数据集包括17个公开IHC数据集（如HER2、PD‑L1、CD3/8等）以及4个外部测试集，其中包括TUM‑HER2‑TwoScans（同一病例在AT2和GT450扫描仪上获取的配对WSI）。数据覆盖33个标记、11个器官/组织组，涉及5家制造商的9+种扫描仪器。 比较方法：对22个基础模型统一使用相同的数据拆分、训练种子和任务特定头进行评估，按22个评价列汇总整体排名。结果显示，排名前7的模型均在H&E+IHC预训练；但跨扫描仪器时，16/22模型的HER2等级上升，约中位8%预测跨越HER2‑0/低阈值；更小（8像素）图块与细胞级表现相关。 局限性：1）仅评估冻结编码器的任务头，未探讨全模型微调的效果；2）跨实验室扫描差异仍显著，鲁棒性有待提升；3）数据集仍不覆盖所有IHC染色和扫描条件，可能对部分器官或标记的推广受限；4）未深入验证模型在低表达肿瘤ADC治疗等细胞级识别任务中的实际表现。

---

## 237. Agentic Skill Attribution via Causal Graph Discovery

**arXiv ID:** 2612.15898 | [PDF](https://arxiv.org/pdf/2612.15898v1)

**作者:** Yuzhu Mao `[一作]` (Emory University), Liang Zhao `[通讯]` (Emory University)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Agentic AI` `Large Language Model` `Text` `Graph` `Benchmark`

提出了一种基于因果发现的技能归因框架SACD，用于分析LLM代理在复杂交互环境中可重用技能文档中各语义块对任务成功率的因果影响； 创新点在于：①构建异质因果图，将任务、技能块、行为与结果节点关联；②通过两层干预（技能级与行为级）收集有限干预数据；③采用可微因果发现算法联合学习结构与机制，实现行为介导的因果归因； 使用的技术包括：可微因果发现（DCDI）、差分干预采样、文本嵌入与行为特征编码、概率分布推理与对比估计； 实验数据集覆盖四大代理基准：ALFWorld、BabyAI、τ-bench、AppWorld；每个基准都有按技能需求划分的技能文档并拆分为语义块； 与多种基线对比：图无关的ContextCite、Direct；相关性基线（Corr-L、Corr-NL）；因果图基线（GIES、UT-IGSP）。在后验诊断中，SACD在识别有害/有利块的精度最高，删去有害块后成功率提升约22%；在预先预测中，SACD在行为与结果分布预测上表现最佳，保持高准确率即使干预缺失率达85%； 局限性包括：①需要执行干预收集，样本成本仍然较高；②行为层被限制为离散可编码行为，难以扩展到开放式动作空间；③对不同语言或复杂多模态任务的泛化仍需进一步验证。

---

## 238. Classification of Five-Dimensional Reflexive Polytopes Arising from Single Weight Systems

**arXiv ID:** 2612.15577 | [PDF](https://arxiv.org/pdf/2612.15577v1)

**作者:** Andreas Hatziiliou `[一作]` (University of British Columbia), Malik Amir `[通讯]` (Universite de Montreal)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Benchmark`

通过分布式 C++ 管道和两层形式化验证，对 Schöller–Skarke 5 维单权系统的 Newton 多面体进行完整的 (5,)-等价分类，最终得到 2,377,115,412 个唯一反射多面体和 11,469,405,637 个 IP 但非反射多面体。 ① 将维度五的计算拆分为单权系统层并完成全规模分类；② 采用 Lean 与 CBMC/Frama‑C 的两层形式化验证保证算法与实现的正确性；③ 通过 128 位哈希与外部 sort‑merge 实现可扩展的去重与计数。 分布式 Map‑Reduce 架构、AVX‑512 SIMD、xxHash128、外部排序合并、节点级拼接、Lean 定理证明、CBMC 边界模型检查、Frama‑C 抽象解释等技术。 Schöller–Skarke 的约 185,269,499,015 个 IP 权重系统（产生反射多面体）和 137,114,261,915 个 IP 但非反射权重系统，输入总量约 4.7 TB。 采用两阶段 Map‑Reduce 与外部排序合并；在六个节点上实现 1.35 M CWS/s，IP 但非反射数据四到五小时完成；节点级吞吐 1.3 M/s，最终全局合并仅需几分钟；与之前 4 维数据库相比，内存带宽与磁盘 I/O 成为瓶颈，性能与理论预估相符。 仅完成单权系统层，未涵盖组合权系统和完整的 5 维反射多面体；依赖尚未正式化的 Kreuzer–Skarke 结构定理；生成的数据库不包含极点对称性，无法直接得到完整的 r‑maximal 列表。

---

## 239. ChronoRAG-G: Slot-Grounded Temporal Evidence Resolution With Ordered Obligations Over a Graph-Structured Context Corpus

**arXiv ID:** 2612.15511 | [PDF](https://arxiv.org/pdf/2612.15511v1)

**作者:** Shreyas Gowda S `[一作]`, Thippeswamy G `[通讯]` (Nagarjuna College of Engineering and Technology)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Retrieval-Augmented Generation` `Text` `Time Series` `Graph` `Finance Related` `Benchmark`

设计并实现了ChronoRAG‑G系统，采用按槽的检索、兼容性检查和保留记录身份，专注于时间性问题回答的完整证据路径； 引入义务显式规划（OETRA）与Graph Temporal Context Corpus（GTCC），通过槽级检索和记录身份保持实现跨时段多实体多度量问题的完整证据覆盖，并实现单次纠正的基于槽的答案构建； 使用预训练模型的密集检索、规则化兼容性检查、两阶段槽保持分配、结构化生成与基于槽的答案校验，不依赖学习式reranker； 基于Earnings Call Temporal Question Answering（ECT‑QA）基准，包含480份财报电话记录（共67,591条GTCC记录）和1,005个时间性问题； 与TG‑RAG、其他RAG系统以及金手指oracle对比，ChronoRAG‑G在更新语料上取得80.70%答案准确率（比TG‑RAG高20.95个百分点），严格槽覆盖95.92%，微观槽覆盖98.66%，混合证据解决率97.31%； 答案生成仍是主要瓶颈，约167个已完成证据轨迹的答案被拒；单时间枚举与单实体多度量问题精度低；缺乏跨域验证和增量更新处理能力。

---

## 240. Eliminating Majority Illusion via Vertex Deletion: Algorithms & Complexity

**arXiv ID:** 2612.16707 | [PDF](https://arxiv.org/pdf/2612.16707v1)

**作者:** Foivos Fioravantes `[一作]` (UVSQ), Fionn Mc Inerney `[通讯]` (Telefónica Scientific Research)

**关键词:** `Computational Complexity` `Graph`

本文研究通过删除顶点（孤立顶点）来消除社交网络中的多数幻觉（majority illusion）问题，定义了最小化删除集的决策问题； 创新点包括：①首次将删除顶点作为消除幻觉的操作；②证明该问题在一般图上为NP‑hard且不可逼近；③在树上给出线性时间的动态规划求解；④在邻域多样性（neighborhood diversity）参数下实现FPT算法；⑤通过参数化复杂性展示其在路径宽度等参数下的不可解性； 技术方法主要包括组合优化、动态规划、参数化复杂性分析（k+Δ、路径宽度、树宽度等），以及将问题转化为整数线性规划（ILP）以利用邻域多样性参数； 本文未使用具体实测数据集，所有结果均基于理论构造的图和证明； 对比与方法：在树上实现O(n)时间；在参数k+Δ下得到2^{O(kΔ)}·poly(n)的FPT算法；在邻域多样性p下通过4p变量ILP得到f(p)·poly(n)时间；对其他参数（如路径宽度）证明不存在相应FPT解，未给出实验性能评估； 局限性：对一般图缺乏高效算法；在大多数结构参数（最大度、直径、树宽、路径宽、回路数等）下仍是NP‑hard且不可逼近；实验验证缺失；未来需开发启发式或进一步参数化方法。

---

## 241. Diverse Style Transfer for Multiple Artists

**arXiv ID:** 2612.16342 | [PDF](https://arxiv.org/pdf/2612.16342v1)

**作者:** Bin Liu `[一作]` (Nanchang Hangkong University), Bo Li `[通讯]` (Nanchang Hangkong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Convolutional Neural Network` `Diffusion model` `Contrastive Learning` `Image`

构建了一个统一的风格迁移框架，能够同时支持多位艺术家的风格迁移，并且在仅输入艺术家名称或参考图像时可生成多样化的风格化结果。 创新点包括：① 采用监督对比学习提取艺术家间可分离且一致的风格表示；② 用条件扩散模型（Conditional DDPM）学习每位艺术家的风格分布，实现多样化生成；③ 将图像导向与域导向两种迁移方式整合到同一模型中，实现更灵活的控制。 主要技术手段包括：VGG-19特征提取、AdaConv自适应卷积解码器、监督对比损失、条件扩散概率模型（DDPM）与U‑Net、感知损失（VGG）、LPIPS度量、deception rate评估。 使用了 MS‑COCO 作为内容图像数据集，WikiArt 作为风格图像数据集，二者均包含多位艺术家的作品。 与 AdaIN、ArtFlow、StyleID、AesFA、MambaST（图像导向）以及 AST、ASMA‑GAN（域导向）等方法进行了定量和定性对比。 在图像导向组，该框架获得最高的风格准确率 0.414，内容失真 0.560；在域导向组，风格准确率 0.361、内容失真 0.551，且通过扩散模型实现了 0.295 的风格多样性。 总体表现优于所有基线方法。 主要局限：仅在 256×256 的低分辨率下训练和测试，尚未解决高分辨率风格迁移；多样性在单一艺术家内部仍有限；模型训练时间较长且对硬件要求高。

---

## 242. LENS: Too Much of Hidden ''Smoothness" in AI-Generated Videos

**arXiv ID:** 2612.15883 | [PDF](https://arxiv.org/pdf/2612.15883v1)

**作者:** Jianchong Chen `[一作]` (University of Illinois Urbana Champaign), Romit Roy Choudhury `[通讯]` (University of Illinois Urbana Champaign)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Video` `Benchmark`

提出了一种无训练、基于局部邻域关系演变的AI生成视频检测方法LENS。 创新点在于将粗粒运动剔除后关注局部邻域关系的残差分布，并通过Wasserstein距离衡量其时间分布变化，发现生成视频在此指标上更平滑。 技术包括使用冻结的DINOv3 ViT-L/16编码器提取补丁特征，计算局部相似度分布、残差值，构建全局残差分布并计算相邻帧的Wasserstein距离。 在四个主流基准（GenVideo、AIGVDBench、VideoPhy-2、EvalCrafter）共计37个生成器的近1.7万张视频上进行评估。 与多种无训练检测基线（D3、STALL、Over‑Coherence、RIGID等）比较，LENS平均AUC达87.3%、AP 83.8%，相较最强基线提升约12–18%。 局限性包括对极低帧率、少帧短视频（如HotShot、LaVie）效果下降，以及对自回归扩散模型的区分能力略弱，且缺乏理论解释其平滑性特征的根源。

---

## 243. STARFlow Policy: Learning Robot Actions with Normalizing Flows

**arXiv ID:** 2612.16334 | [PDF](https://arxiv.org/pdf/2612.16334v1)

**作者:** Ruichen Deng `[一作]` (University of Pennsylvania), Jiatao Gu `[通讯]` (University of Pennsylvania)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Flow-based Model` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Sequential` `Time Series`

提出一种基于可逆自回归正则化流（STARFlow）的连续动作块生成模型，可在给定观测和可选语言子任务计划的情况下，直接采样并执行高质量机器人控制序列。 创新点在于：①将可逆Transformer块交替正向/反向遍历时间轴，使动作块内部任意时刻的动作都能依赖后续潜变量；②通过联合语言计划和动作块的精确似然实现单一奖励驱动的强化学习；③利用Tweedie公式在采样后进行去噪，保持流模型的完整性。 使用的技术包括：可逆Transformer正则化流（TARFlow/STARFlow）、预训练视觉-语言模型（如Qwen3‑VLM）、Tweedie去噪、Group Relative Policy Optimization (GRPO)、自回归文本+连续动作联合训练、低维动作子块编码。 实验数据集涵盖：LIBERO 与 LIBERO‑Plus（单臂抓取）、RoboTwin 2.0（双臂交接）、Unitree G1 关节轨迹、xArm 实际抓取与抽屉操作，以及多任务随机化示例。 与 OpenVLA‑OFT、π_0、StarVLA‑OFT、VLAct 等基线比较，STARFlow 在单臂任务上达 98.35% 成功率，双臂任务在干净示例下 67.2%（有计划 72.0%），强化学习后 92%/88%；在模拟全身控制中，头部/手腕跟踪误差 6.9 cm，文本到动作指令完成率 62.8%。 局限性包括：①需要大量高质量示例和对模型进行显著的去噪训练；②流模型在推理时仍消耗较多 GPU 时延，尤其在全流程解码时；③对过多子任务的长任务时效果不稳定，且在极端扰动（姿态变更）下成功率下降；④依赖预训练视觉‑语言模型，跨任务泛化受限。

---

## 244. OptiLean: Trusted and Scalable Agentic Hardware Optimization under Formal Specifications

**arXiv ID:** 2612.16515 | [PDF](https://arxiv.org/pdf/2612.16515v1)

**作者:** Felix Arnold `[一作]` (Huawei Switzerland), Lukas Cavigelli `[通讯]` (Huawei Switzerland)

**关键词:** `Hardware Architecture` `Optimization` `Large Language Model` `Agentic AI`

利用大型语言模型（LLM）自动生成并优化数字硬件设计，同时通过独立的Lean验证门对每个候选设计进行形式化证明，确保满足既定功能与时序规范； 1）提出了带有可信验证门的优化循环，使LLM在生成设计时需要提交相应的Lean证明；2）在Spire HDL基础上扩展了结构化函数组合符（如map、fold、scan、reduce），实现结构保持的RTL→Lean翻译，显著降低证明成本；3）通过分层契约和组合定理实现核心与网络层的可组合验证，支持多阶段流水线和容错场景； Spire HDL、Python 语言扩展、Lean 4 形式化证明、Yosys/ABC 组合等价检查、bv_decide SAT 求解器、RTLScout 设计流程、自动化 LLM 生成与评估框架； 针对 2×4×2 矩阵乘加（Y=AB+C）实现的组合模块、16×16 矩阵乘核心、路由器网络以及 4×4 计算阵列； 对比了四种验证方式（仿真、组合等价检查、全设计 SAT、结构化 Lean 证明）：在组合模块中，结构化 Lean 证明实现了与仿真相近的面积×延迟降低率，超过 90%；而组合等价检查和全设计 SAT 在宽度增大时性能显著下降；在序列核心与路由器优化实验中，Lean 验证的设计在面积×运行时间上达到 8–32 倍的改进，且通过 adversarial 评估验证无失效； 1）验证门依赖于契约、翻译与 Lean 检查的正确性，任何一环失误都会导致保证失效；2）结构保持的证明仍需要手工撰写，证明成本随设计复杂度增长；3）实验集中在矩阵乘法硬件，尚未验证在更广泛工作负载与架构上的泛化；4）仅使用单一 LLM，缺乏多样化模型的鲁棒性评估。

---

## 245. RoCA: Recover-or-Calibrate Ambiguity-Aware Decoding for Hallucination Mitigation in Large Vision-Language Models

**arXiv ID:** 2612.16296 | [PDF](https://arxiv.org/pdf/2612.16296v1)

**作者:** Jingyu Zhong `[一作]` (Xidian University), Jie Feng `[通讯]` (Xidian University)

**关键词:** `Computer Vision and Pattern Recognition` `Vision Language Model` `Explainability and Interpretability` `Transformer` `Contrastive Learning` `Multimodality` `Image` `Text`

提出了一种名为RoCA的无训练解码框架，用以通过评估视觉信息可恢复性来减少大型视觉语言模型的视觉错误。 创新点包括：①通过对比全局预测、候选局部预测与区域遮罩参考来构建相对视觉信念；②利用熵减与轻微扰动验证来估计局部观察的可恢复性；③将可恢复性与当前歧义度相结合，在解码层次上协调视觉残差恢复和对抗性校准。 使用的技术包括：对比式视觉证据分解、熵减估计信息增益、轻微扰动验证、层级化的视觉残差注入、基于相对视觉信念的对抗性对比校准以及POS筛选策略。 使用的数据集包括：视觉错误基准 CHAIR、POPE、AMBER，以及通用多模态基准 MME、LLaVA-Bench、MMHal-Bench。 与多种无训练方法（VCD、OPERA、HALC、ONLY、AGLA、VAF、PND）进行对比，RoCA在 POPE 上平均提升 1.97–5.51% 语义准确率，在 CHAIR 上降低 3.6–10.4 分的 hallucination 分数，并在 MME 上获得最高总分，显示出显著的性能提升。 局限性：依赖局部重新观测与轻微扰动，计算开销较大；可恢复性估计与真实恢复收益的相关性在不同场景下可能不稳定；目前仅在无训练解码层面改进，尚未与训练式方法结合。

---

## 246. Into the Continuum: Efficient Semi-Continuous Diffusion LLMs

**arXiv ID:** 2612.16310 | [PDF](https://arxiv.org/pdf/2612.16310v1)

**作者:** Xinyang Zhou `[一作]` (National University of Singapore), Xinchao Wang `[通讯]` (National University of Singapore)

**关键词:** `Computation and Language` `Generation` `AI Code Assistant` `Transformer` `Large Language Model` `Diffusion model` `Score-based Model` `Text`

将已有的自回归语言模型(Qwen2.5-Instruct)通过低数据适配（约1.1B额外训练令牌）转换为半连续状态扩散生成模型SC-dLLM，并在块级别实现从MASK到连续状态再到离散标记的迭代细化。 创新点在于：①一次性训练同一预测器同时处理MASK输入、连续状态反馈和已完成标记上下文；②联合端点重建与内部连续去噪的训练策略，使模型在低数据预算下即可学习半连续扩散；③引入基于置信度的早期提交机制，显著减少无效的去噪步骤并提升吞吐量。 使用技术包括：块级扩散、Brownian桥式噪声插值、时间条件编码、基于置信度的早期提交、连续状态动态更新、联合端点重建与内部去噪的两阶段训练、以及在训练中对MASK与清晰标记端点的互补视图。 训练数据主要来源于 OpenWebText 语料库的约1.1B非填充标记，以及 Nemotron SFT 中的数学和代码示例；评测数据集包括 HumanEval、MBPP、GSM8K、MATH、IFEval、MMLU、GPQA 以及它们的 Plus 版本。 与 Fast-dLLM v2、Fast-dLLM v2-FT、Qwen2.5-FT、Qwen2.5-Instruct 等基线在同一数据预算下进行对比；在 1.5B 规模下平均得分从 44.1 提升至 46.8，7B 规模下从 60.3 提升至 63.89；在代码生成任务上 7B 版 HumanEval 与 MBPP 分别提升 7.9% 与 6.3%；通过 τ=0.9 的置信度阈值，吞吐量提升 1.27×~1.55×，同时保持高质量输出。 局限性包括：①仍需至少 1.1B 的额外训练令牌；②在极大规模（>7B）或完整从零训练的扩散模型相比仍有性能差距；③当前实现仅支持块级并行，未解决跨块长距离依赖的细粒度调优；④连续状态的稳定性和数值逼近仍受限，需进一步研究更高效的采样与去噪策略。

---

## 247. RFold: Flexible ML Job placement by Co-adapting Job Shape and Cluster Topology

**arXiv ID:** 2612.16382 | [PDF](https://arxiv.org/pdf/2612.16382v1)

**作者:** Shawn Shuoshuo Chen `[一作]` (ETH Zurich), Srinivasan Seshan `[通讯]` (Carnegie Mellon University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency`

设计并实现了一种名为 Fold 的多租户机器学习工作负载调度器，能够在 3D 托洛斯集群中同时优化网络竞争和资源碎片化。 创新点在于：① 将工作负载的逻辑形状“折叠”为同构的更易放置形状；② 通过光学电路开关（OCS）在运行时细粒度重构集群拓扑；③ 结合折叠与重构，采用排名函数在多候选放置方案中选择最小重构、最少碎片化且通信质量最优的方案。 主要技术包括：形状折叠（graph homomorphism）、光学电路开关（OCS）重构、基于树状扩展的放置搜索、基于碎片化与重构成本的排名与选择、Graceful Relaxation（在无法满足严格放置时逐步放宽约束）以及与多租户调度器（Astra‑sim）集成。 使用了两类数据集：① 真实 Google TPU v4 硬件测试台（4×2 服务器、8 GPU，测试 Qwen3 训练任务）；② 合成工作负载，基于公开 GPU 集群日志（Trace）重采样得到的作业规模、形状、持续时间及到达率，用 Astra‑sim 进行大规模模拟。 与基线放置策略（SFC、L1Clustering、TopoMatch、Random、FirstFit）以及不同的入队策略（FIFO、SWF、LJSF、Backfill）进行对比；评估指标包括平均作业完成时间（JCT）、有效利用率和可持续负载。Fold 在 0.05–1.0 的负载范围内，平均 JCT 低于 1.1 倍理想，能够承受 1.2–3.3 倍于基线的可持续负载，且有效利用率提升 2–3 倍。 局限性包括：① OCS 只能在整个立方体（cube）级别重构，无法实现更细粒度的重构；② 仅支持 1D/2D/3D 立方体形状，对所有可能形状覆盖率不完整；③ OCS 端口数量有限，限制了理想性能的接近度；④ 只在作业开始时重构，未考虑作业运行期间的动态重构；⑤ 论文未针对 Admission 策略与 Fold 结合进行深入研究。

---

## 248. DReS: Balancing Dominant and Residual Spectral Supervision for Time-Series Forecasting

**arXiv ID:** 2612.16007 | [PDF](https://arxiv.org/pdf/2612.16007v1)

**作者:** Meng Zhaotong `[一作]` (Shanxi University), Lu Xuan `[通讯]` (Shanxi University)

**关键词:** `Machine Learning` `Time Series` `Tabular` `Finance Related`

设计并评估了一种新的频域监督损失 DReS，用来改进时间序列长短期预测模型的训练。 创新点在于将目标频谱按能量分为 dominant 与 residual 两部分，并对两部分分别使用 L1 与 MSE，重新分配梯度权重，从而平衡高能量与低能量频率的学习。 主要技术包括：自适应 top‑k 频率掩码、频谱分解、时域重构、分层 L1/MSE 监督以及轻量级频谱一致性正则化。 使用六个真实多变量数据集（ETTh1、ETTh2、ETTm1、ETTm2、Weather、Exchange），并覆盖四个预测时长（96/192/336/720）。 与标准 MSE 以及现有结构感知损失（DBLoss、PSLoss）做同协议对比，DReS 在 120 个配置中 MSE 降低 4.94%（最大约 11%），MAE 降低 4.48%，在大多数模型和数据集上均优于对照组。 局限性包括对 k（dominant 频率数）与 DC 保留的敏感性，需要在不同预处理方案下重新调参；额外的 FFT 与掩码操作略增算力开销；且目前实验仅在公开数据集与特定 backbones 上验证，泛化到更大规模或不平稳数据仍待进一步研究。

---

## 249. Do Motion Representations Actually Capture Motion?

**arXiv ID:** 2612.16199 | [PDF](https://arxiv.org/pdf/2612.16199v1)

**作者:** Rajeev Goel `[一作]` (Arizona State University), Tejaswi Gowda `[通讯]` (Arizona State University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Optical Flow` `Video`

开发了一种基于 Spatial Semantic Pointer 的无学习运动编码框架 FreeMotion，用以实现跨主体、跨视角的无优化视频运动转移。 通过先将相机视差从光流中剔除并使用参数无关的 SSP 编码运动，使运动表示完全不依赖身份或相机，形成一致的动作聚类。 使用 Spatial Semantic Pointer（SSP）运动编码、几何感知光流分解、低秩适配器（LoRA）条件化冻结的视频生成器，以及 SAM、DINOv3 等分割与特征提取技术。 在 Kinetics‑700、OpenVid‑1M、SA‑V、DAVIS‑30、MTBench‑500、MoveBench、IARD 与 HMDB‑51 等数据集上进行训练与评估。 与十种基线（训练免费、每视频微调及基于同一数据训练的模型）在 DAVIS‑30、MoveBench 与 MTBench‑500 等指标上进行对比，FreeMotion 在运动保真度、重建质量与跨主体转移精度上均取得了最优或第二优结果。 对前景分割和光流估计质量高度依赖；在极端相机运动或遮挡严重时仍可能产生误差；且目前仅支持单主体场景。

---

## 250. Your Research Loop Is Measuring Noise: Accept Rules for Autonomous Experimentation

**arXiv ID:** 2612.15967 | [PDF](https://arxiv.org/pdf/2612.15967v1)

**作者:** Brian Jalaian `[一作]` (University of West Florida), Venkat R. Dasari `[通讯]` (DEVCOM Army Research Laboratory)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

本文通过在 30 次复现实验中量化 LLM 训练与 4‑bit 量化流水线的噪声底线，分离出训练、搜索、量化和 GPU 非确定性对实验结果的影响，并系统评估了常用的“best‑of‑one”与 e‑process 等接受规则在实际循环中的误接受率与功效，同时证明了基于验证损失代理的决策在多任务上失效。 创新点包括：①首次测量并报告 autonomous research loop 的噪声比率 ρ，揭示量化本身是主要噪声来源；②通过对 5 个来源（训练、搜索、量化、GPU 非确定性、随机化顺序）的方差分解，明确各因素对整体噪声的贡献；③对常用的接受规则进行实测，发现“best‑of‑one”误接受率高达 45%，信息钟 e‑process 虽错误率低但功效极低；④指出代理指标与最终评价指标之间缺乏相关性，并给出改进建议。 技术手段包括：Optuna TPE 超参数搜索、GPTQ 4‑bit 量化、vLLM 评估、Robbins 正态混合 e‑process、信息钟有效过程、Wilcoxon/Welch 检验、Bootstrap 置信区间、Pearson 相关、方差分解、重现实验与多重对照。 使用自造的 600 条 Self‑Instruct 指令式数据集，评估 8 个 LLM 基准（MMLU、ARC‑e、CQA、HS、OBQA、PIQA、SIQA、WG）作为最终性能指标。 比较方法：在每个条件下用 5 次或多次实验与现有模型进行对比，计算误接受率和功效。结果显示：best‑of‑one 误接受率 ≈45%，信息钟 e‑process 误接受率 ≈0.2% 但功效极低；量化后噪声导致 ρ ≤ 0.13，单次比较几乎等价于投掷硬币，说明在当前设置下 1 次执行无法可靠判定改进。 局限性：仅在单一 3B Llama 模型、单一 GPTQ 量化方法、单一 NVIDIA GPU、单一合成数据上评估；噪声底线和 ρ 可能随模型、量化器或硬件变化；仅测量单一搜索提议的效果，未考虑多步自我迭代的累积误差；假设实验间独立，未涵盖更复杂的循环逻辑。

---

## 251. Your OOD Monitor Has Seen These Patients: Group Overlap Miscalibrates Deployment Monitors in Medical Imaging

**arXiv ID:** 2612.16298 | [PDF](https://arxiv.org/pdf/2612.16298v1)

**作者:** Duc-Vinh Tran `[一作]` (Hanoi University of Science and Technology), Quyet-Thang Huynh `[通讯]` (Hanoi University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Anomaly Detection` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography` `Ultrasound`

研究了医学AI中OOD检测器和合成监视器阈值设置的问题，评估了标准拆分下阈值偏差导致的误报，并提出在未见患者上校准阈值的方案。 提出了患者级拆分并证明在未见患者上校准阈值可将覆盖率恢复到目标，同时对两条重叠通道的泄漏进行了定量评估，并给出了预测模型。 采用后置OOD检测方法（如Mahalanobis、kNN、ViM、MSP等），分离背板通道与得分通道泄漏，利用分层合成预测、交叉拟合和设计效应来评估阈值误差。 在八个医学图像ID数据集（Camelyon17、BreakHis、ISIC 2019、DermaMNIST、Brain MRI、Capsule、NIH CXR14、Kermany OCT）和六个额外数据集（MIDOG++、SICAPv2、BRACS、OCTDL、LIMUC、Cholec80）上进行实验。 通过覆盖率和误报率比较不同拆分和阈值设定，在标准拆分下阈值误报率可高达37%，而在未见患者拆分下覆盖率恢复至94–96%，并重新评估了不同检测器的排名。 结果基于公开回顾性图像分类，未涵盖分割、3D或前瞻性部署；对小样本或单图像组的效应有限，且预测模型仍低估了阈值偏差。

---

## 252. Glial-MoE: Learnable expert maintenance for continual mixture-of-experts

**arXiv ID:** 2612.16137 | [PDF](https://arxiv.org/pdf/2612.16137v1)

**作者:** Haosen Wu `[一作]` (University of Southern California), Chenghao Huang `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Transformer` `Mixture of Experts` `Image` `Text`

本研究设计并评估了在固定专家池的混合模型中使用控制器对专家进行保护、拆分、合并或重置的策略，通过在相同训练状态下复制并模拟不同动作的未来更新来为控制器提供监督，随后冻结控制器在新任务流上做决策。 创新点在于：①将专家维护动作的后续影响通过“状态匹配”监督方式显式建模；②将终端窗口和两窗口标签与教师延续相结合，揭示终端监督比短期监督更能捕捉长期收益；③系统比较多种动作菜单（Keep/Protect/Reset/Split/Merge）与不同专家架构（线性、ReLU、语言模型适配器）的交互影响。 主要技术包括：多动作控制器网络（tanh隐藏层）用于预测动作价值；通过复制同一优化器检查点并在不同动作下继续训练产生标签；使用诊断指标（路由质量、专家相似度、梯度余弦相似度等）作为输入；对比普通SGD和基准规则；对控制器与教师持续回放的“最终窗口”标签进行实验。 数据集主要有两类：1) 64像素的数字分类任务，采用不同像素排列的四个域；2) 预训练的OLMoE-1B-7B语言模型，在Python模块、Kubernetes 文档和短篇小说三个文本域上进行适配。 对比方法：在相同训练窗口数（16/19更新）和相同学习率下，将控制器的部署准确率与普通SGD（或调整过的SGD）以及固定规则（Always Keep/Always Protect）进行平均窗口准确率的比较。结果显示：在线性四专家模型中，四动作控制器在16更新/窗口下比调优SGD高0.89个百分点，19更新/窗口下则被追上-0.70个百分点；在语言模型适配器任务中，控制器在终端标签下对旧域的损失改进仅为0.12 nats/令牌，且往往不如普通AdamW。 局限性包括：①收益主要集中在前期窗口，对长期收益不明显；②控制器的好处高度依赖动作菜单与专家架构，无法保证在更大、更复杂模型上的泛化；③状态匹配监督需要完整的未来示例，实际在线应用中难以获得；④实验规模仅限于小型线性/ReLU混合和单块OLMoE，无法验证大规模任务；⑤保护动作对输入域的实际记忆能力有限，导致旧域遗忘难以完全抑制。

---

## 253. Hughes-Kleinfeld-Type MRD Codes in any Characteristic

**arXiv ID:** 2612.15826 | [PDF](https://arxiv.org/pdf/2612.15826v1)

**作者:** Giovanni Longobardi `[一作]` (University of Naples Federico II), Adrien Vinçotte `[通讯]` (Universite de Rennes)

**关键词:** `Information Theory`

构造了一族新的半流与等距码，利用幺半环商（skew polynomial rings）的商构造方法，扩展了 Hughes–Kleinfeld 半流，得到在任意特征下、奇维数矩阵空间中的无限多新 MRD 码。 创新点在于：①将 Hughes–Kleinfeld 半流的二次扩张推广到更高维度且不局限于偶数维；②提供了一种统一的商构造框架，能在所有特征（含二特征）生成 MRD 码；③通过核（nuclei）参数与线性跨度维度证明新代码与已知族不等价，扩展了半流的等价类数。 主要技术手段包括：skew 多项式环 R=[X;σ] 的右除法、商代数 R_F=R/RF(X^n) 与其中心同构到有限域；利用 norm 条件判定可逆性；计算理想化子（idealiser）、中心与核；通过对偶（adjoint 与 Delsarte dual）保持不变性进行结构分析。 无具体数据集；论文完全基于理论证明与代数构造，无实验数据。 比较方法：计算 MRD 码的核参数（左右理想化子、中心）、理想化子秩、以及代码的 q_0^2‑线性跨度维度。与已知 MRD 家族（Gabidulin、Twisted Gabidulin、Trombetti–Zhou 等）在这些不变量上进行对比，证明在参数范围 n≥5、2≤k≤n−2、且 n∤(s k) 时不等价。性能方面，代码满足 Singleton‑bound，实现最小距离 n−k+1，且在所有特征下保持 MRD 性质。 局限性：①要求矩阵维数 n 为奇数，且必须满足 n∤s k；②依赖于可逆 norm 条件，需选取合适的 γ 与 F；③对偶性闭合仅在特定参数下得到；④不适用于偶数维度或特殊极限情况（如 s=1 时退化为已知 Hughes–Kleinfeld 半流）。

---

## 254. CS-LoRA: Gradient-Guided Channel Aggregation and Sparse Output Mapping for Low-Rank Adaptation

**arXiv ID:** 2612.16596 | [PDF](https://arxiv.org/pdf/2612.16596v1)

**作者:** Jinglun Yu `[一作]` (Hebei University of Technology), Yuanquan Wang `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Transformer` `Supervised Fine-Tuning` `Large Language Model` `Text` `Image`

本文提出了一种新的低秩适配框架CS-LoRA，利用梯度引导的通道聚合和稀疏输出映射，显著减少LoRA的可训练参数并提升性能。 创新点在于：①基于任务梯度签名对输入通道进行聚类，形成结构化且可重叠的输入投影；②对输出映射采用EMA‑Taylor重要性评分进行全局Top‑S稀疏化；③引入行能量归一化以平衡不同rank槽的激活尺度；④保持低延迟可合并权重。 主要技术包括：梯度签名提取、球面聚类、熵正则化的重叠分配、行能量归一化、EMA重要性评估、全局Top‑S剪枝、权重融合。 使用了GLUE、Math10K、Commonsense170K以及ViT基准（CIFAR‑10/100、DTD、EuroSAT、FGVC、ResiC、ST‑Cars、Oxford‑IIIT‑Pet）等多种自然语言、数学推理、常识推理和视觉分类数据集。 与标准LoRA、LoRA‑FA、DoRA、PiSSA、SoRA、HydraLoRA、MiSS、Uni‑LoRA等八种PEFT基线对比，CS-LoRA在训练参数削减74.7%–83.3%后，平均在语言、推理、数学和视觉任务上分别提升0.16–0.67个百分点，显著优于所有基线。 局限性包括：①需要一次校准步骤来构造结构化输入投影；②目前采用统一的rank和稀疏率，未针对不同层自适应分配；③在持续学习或在线场景下需要多次重校准，尚未验证。

---

## 255. AgeSafer: Aligning Interests and Age-appropriate Regulation in Child-oriented Trustworthy Recommendation Systems

**arXiv ID:** 2612.16555 | [PDF](https://arxiv.org/pdf/2612.16555v1)

**作者:** Jianrui Hui `[一作]` (Beijing University of Technology), Youru Li `[通讯]` (Beijing University of Technology)

**关键词:** `Machine Learning` `Recommendation System` `Safty and Privacy` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Tabular`

提出AgeSafer框架，实现年龄安全推荐，构建年龄感知用户画像、检索法规证据、生成伪样本并融合原始模型 将法规检索与伪样本生成相结合，使用法规导向的伪样本生成器和可靠性感知门控融合，兼顾精度与安全，且模型无关 使用LLM（Qwen2.5-7B-Instruct）生成用户画像与法规检索，文本编码+稠密检索；LoRA微调的伪样本生成器；门控融合模块；评价采用HR/NDCG与风险曝光率 MovieLens‑1M与MyAnimeList，配合相应内容分级与风险标签 与GMF、NeuMF、LightGCN、LLM‑SRec以及数据增强与安全重排序基线对比，AgeSafer在保持或提升HR/NDCG的同时显著降低年龄不合规曝光率 需要离线LLM推理与法规检索，法规文本完整性与更新难题，伪样本质量与门控参数敏感，未评估长期用户体验与地区法规差异

---

## 256. LoopROS: A Deployable Embodied Recursive Self-Improvement Framework Based on Logical and Physical Constraints

**arXiv ID:** 2612.16642 | [PDF](https://arxiv.org/pdf/2612.16642v1)

**作者:** Meilin Suo `[一作]` (Tianjin University), XiaoGuang Ma `[通讯]` (Tianjin University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

本文提出LoopROS框架，实现机器人在真实环境中的递归自我改进（RSI），通过逻辑约束和物理约束的闭环调优，显著提升了复杂任务的成功率与得分； 创新点在于将“约束即策略”理念融合进RSI：①利用In‑Context Learning生成任务逻辑约束，①②在执行过程中动态调整运动轨迹；②通过Segmentwise Trajectory Tuning (STT)对运动段进行物理层级细粒度校正，二者互补实现跨局部与跨回合知识迁移； 技术包括：In‑Context Learning–Based Logical Constraints (ICL‑LC)、Segmentwise Trajectory Tuning (STT)–Based Physical Constraints、Agent‑mediated上下文组合、基于GPT‑6 Astra的大规模语言模型、运动学逆解与实时关节检查； 使用RoboDojo 42个多样化任务的仿真与真实机器人数据（如双手剥皮、切片、咖啡制作），并与公开的Agent、VLA、WAM等方法进行对比； 与现有方法相比，LoopROS在RoboDojo基准上排名第一，取得83.88分与80.33%的成功率，单回合提升至78.57%成功率，平均分升至80.71； 局限性包括：依赖大型语言模型导致推理延迟；主要验证于特定任务集合，开放世界通用性待进一步验证；对环境漂移的适应仍有限，需更多物理感知与动态重规划提升鲁棒性。

---

## 257. UNAGI: An Operational Framework for Measuring Developer Performance in Agentic Coding

**arXiv ID:** 2612.16094 | [PDF](https://arxiv.org/pdf/2612.16094v1)

**作者:** Alexandra Savelieva `[一作]` (Microsoft), Ivan Tashev `[通讯]` (Microsoft)

**关键词:** `Software Engineering` `AI Code Assistant` `Agentic AI` `Text`

本文提出并实现了 UNAGI 框架，用于评估开发者与编码代理的协作性能。 创新点在于将可观察进度、主观体验与实验工具统一为正式度量规范，区分功能进度与可持续负载。 技术包括基于 Rust/egui 的桌面界面、Python/FastAPI 后端、SQLite 日志记录以及自定义任务与奖励机制。 使用了 24 名参与者完成的 5 个 12 分钟并行编码块，涉及 23 个 Python 任务集合。 比较方法将自评可持续并发数与实验中最大得分的并发数对齐，发现两者不一致，整体性能随并发数变化呈非单调关系。 局限在于任务集有限、并发顺序未完全平衡、实验规模小以及缺乏跨项目真实情境验证。

---

## 258. Prompt2Fly: An LLM and Vision-Language Behavior Tree Framework for Autonomous Aerial Transportation

**arXiv ID:** 2612.15907 | [PDF](https://arxiv.org/pdf/2612.15907v1)

**作者:** Miguel Gil-Castilla `[一作]` (University of Seville), Giuseppe Loianno `[通讯]` (University of California)

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Object Tracking` `Depth Estimation` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Multimodality`

本文实现了一个能够将自然语言指令转换为可执行行为树（BT）的系统 Prompt2Fly，用于控制带悬挂磁力抓取装置的四旋翼无人机完成各种 payload 运输任务，并支持人机交互的共享自主。 创新点在于：①使用预训练大型语言模型（LLM）即时生成 BT，避免任务特定微调；②将视觉‑语言模型（VLM）嵌入 BT 中，实现零样本 payload 检测与跟踪；③在 BT 结构中显式纳入安全关键节点（如抓取确认、紧急停机），实现可解释且可人工干预的执行；④在真实世界中完成多种 payload 的一次性运输，验证了系统的通用性和可靠性。 采用的技术包括：预训练 LLM（ChatGPT、Claude 等）生成 BT，Grounding DINO 与 CLIPSeg 进行目标检测与追踪，视觉伺服控制（深度与像素距离估计）、磁力取货硬件，BT 运行框架，PX4 自动驾驶板与 NVIDIA Jetson Orin NX 计算平台。 本文未使用公开标注数据集，而是依靠自建的实测数据：在实验室与户外环境中拍摄的前向 RGB/深度与俯视图像，用于训练与评估 VLM 检测、BT 生成与执行。 在 38 题提示基准上，对比不同 LLM 的 BT 生成成功率，前沿模型（Claude Opus、Gemini 3.5 Flash、GPT‑5.2 等）在首轮即可实现 94%‑98% 的语法与可执行性，最终所有模型在自纠循环后达到 100%；在真实飞行实验中，28 次任务中成功率为 71%（20/28），包含完整运输、仅下降、以及共享自主等多种情形，显示系统在多样环境和 payload 上具有较高的通用性。 局限性包括：LLM 仍可能产生语法或语义错误，需要自纠循环；VLM 的检测速度与精度受限于硬件，导致在复杂光照或遮挡下误检；磁力抓取对对接角度与表面磁性要求高，偶尔会导致抓取失败；系统依赖云端 LLM，降低了离线部署的可行性；缺乏针对障碍避让与路径规划的自适应机制，未来需要进一步提升。

---

## 259. PhAIL: Real-Robot Policy Benchmarking from First Principles

**arXiv ID:** 2612.16633 | [PDF](https://arxiv.org/pdf/2612.16633v1)

**作者:** Sergey Arkhangelskiy `[一作]` (Positronic Robotics), Alexander Sobol `[通讯]` (Positronic Robotics)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Large Language Model` `World Model` `Video` `Text` `Multimodality` `Tabular` `Benchmark`

提出了一个闭环物理机器人基准框架 PhAIL，利用双盲多策略批次、L₂ 先验的加法对数优势（Rasch）模型将任务难度、场景漂移与策略能力分离，并结合信息量最大化的主动调度器，在稀疏非均匀的实验记录中实时校准完成率与置信区间。 创新点在于：① 通过单一的分离原理设计出可适用于任意稀疏批次的 Rasch 拟合并证明其对策略专化仍能恢复整体完成率；② 引入 L₂ 经验贝叶斯学习三种方差尺度，显著提升模型稳健性；③ 设计了基于信息量/分钟的主动调度和平方根锚点法，自动选择最具信息量的任务和策略子集，实现高效实验资源利用；④ 在真实机器人上首次完成跨范式（VLA、视频/世界模型、LLM、人工遥控）的对比基准。 技术手段包括：加法对数优势（Rasch）概率模型、L₂ 正则化的经验贝叶斯推断、快速的闭式方差近似、信息量最大化的调度优化、双盲多策略批次的实验协议、与离线视频/远程评审相结合的自动打分、以及针对 LLM 的工具接口与多视角感知管道。 使用的数据集为：① DROID 公开任务库约 289 条真实桌面任务（266 已测试），② Franka FR3 工作站 3,788 次实验（≈1,000 批次，涵盖 13 种策略与 4 个范式），③ 9,960 次仿真银行（120 任务 × 9 策略）用于模型验证，④ 公开 RoboLab 3-run 任务基准（120 任务）与 MolmoSpaces 1-run 任务基准（320 任务）用于跨环境比较。 比较方法：采用校准后的 Rasch 完成率与 95% 置信区间，对所有策略在 266 个任务上进行统一评估，并对单步与 2–3 步任务分层统计；将 LLM 的多步完成率与视频/世界模型、VLA 进行同一 240 秒时限下的直接对比。性能结果显示：人类遥控 95.6%（95% CI [93.3, 97.8]），零射击 GPT‑6.2 Astra 81.1%（[74.1, 88.0]），视频/世界模型 60–68% 高于 VLA 36–52%，但所有自主范式在多步任务上仍低于 38%。 局限性包括：仅在单一 Franka FR3 机器人与实验室环境中验证；多步任务样本稀少，未能充分展示跨步骤策略的真实表现；主动调度器虽然在离线实验验证良好，但在实时持续部署与新策略快速加入时的性能仍待进一步评估。

---

## 260. FocalRoute: Where to Focus, What to Preserve for Visual Token Compression in Vision-Language-Action Models

**arXiv ID:** 2612.16444 | [PDF](https://arxiv.org/pdf/2612.16444v1)

**作者:** Shenli Zheng `[一作]` (Nanjing University), Li Du `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Large Language Model` `Reinforcement Learning` `Multimodality`

提出FocalRoute，一种任务条件下的跨视图视觉路由框架，用以在视觉-语言-动作模型中实现高效的视觉令牌压缩，兼顾精细细节与上下文信息。 创新点在于：1) 通过离线稀疏任务注释生成分割掩码，指导视觉令牌选择并校准预算；2) 采用共享跨视图预算的Selector，使得令牌分配可随任务动态调整；3) 引入Instruction‑Conditioned Aggregator，学习跨视图加权混合，保留压缩上下文；4) 在同一预算下联合训练Selector、Aggregator与VLA后端，提升性能。 主要技术包括：多模态大型语言模型（如π₀.₅、SigLIP）、视觉编码器与投影器、视觉令牌选择与聚合的两分支网络、离线注释与分割（Qwen3‑VL‑8B + SAM ViT‑H）、强化学习训练中的流匹配目标，以及端到端推理加速。 使用LIBERO与LIBERO‑Plus（包含10,030个扰动案例）的机器人操控任务数据集；在真实机器人平台AgileX NERO与AGIBOT A3 Ultra上进行实测。 与VLA‑ACL等基线在相同视觉令牌预算下对比，FocalRoute在128/64令牌下分别取得97.05%/95.60%的成功率，速度提升1.63×/1.76×（RTX 4090）或1.82×/1.98×（Jetson AGX Orin），并在真实任务中保持或提升成功率，同时显著降低推理延迟。 局限性包括：1) 依赖离线注释与分割，需额外人工/计算成本；2) 在极端压缩（如64令牌）下对分布漂移的鲁棒性下降；3) 仅在特定VLA后端（π₀.₅）验证，跨模型通用性待进一步验证。

---

## 261. Language Denoising Objectives Extend the Value of Limited Data

**arXiv ID:** 2612.16107 | [PDF](https://arxiv.org/pdf/2612.16107v1)

**作者:** Justin Lovelace `[一作]` (Cornell University), Kilian Q. Weinberger `[通讯]` (Cornell University)

**关键词:** `Computation and Language` `Domain Adaptation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

在数据稀缺、重复训练的场景下，将传统因果语言建模（CLM）与去噪（Span Masking、MoD）目标混合，显著降低过拟合并提升模型性能。 提出可调节去噪比例的统一缩放法则，量化去噪对单轮训练开销与重复训练过拟合的权衡，并证明多跨度去噪可将过拟合损失减半。 利用 Llama‑2 解码器、Sentinel 级联去噪架构，并通过两参数缩放（π, ρ）对不同去噪目标进行建模，结合权重衰减和多周期训练。 使用 FineWeb（大规模网页文本）作为通用语料，并在 TinyGSM（数学题+Python 解决方案）中验证在域特定数据重复上的优势。 在六组不同模型规模/数据预算上进行规模扫描，发现 Span Masking 与 MoD 在验证 perplexity 与 GSM8k 任务上分别优于 CLM，且与调优权重衰减的效果互补，性能提升可达 10% 以上。 实验仅覆盖至 1B 参数、16 轮重复，缺乏更大规模或多域多任务的验证，且对短跨度去噪在极高重复率下可能出现性能下降。

---

## 262. QUBO Formulations of Optimized Finite State Machine Sequences

**arXiv ID:** 2612.15594 | [PDF](https://arxiv.org/pdf/2612.15594v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Formal Languages and Automata Theory`

---

## 263. MEMO: Memory-Guided Error Momentum for Prompt Optimization in Long-Context Reasoning

**arXiv ID:** 2612.15968 | [PDF](https://arxiv.org/pdf/2612.15968v1)

**作者:** Hang Li `[一作]` (Michigan State University), Daben Liu `[通讯]` (Capital One)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

提出了 MEMO 框架，利用错误频率记忆单元实现单例反射下的长上下文提示优化。 将记忆引导的动量机制引入 APO，解决了长上下文任务中单例反射噪声大、批量反射受限的问题。 基于 LLM 的自动提示优化、错误记忆存储、频率触发策略和自适应改进，类似梯度动量。 在 Oolong 长上下文推理基准（synthetic 与 real‑world split）上进行实验。 与 GEPA、TextGrad 等 APO 基线对比，MEMO 在不同模型和设置下平均提升 1%–4%，在 Oolong‑Synth 与 Oolong‑Real 上均表现领先。 只在 Oolong 上评估，未检验更大模型或其他长上下文基准，计算成本高且可能受限于记忆容量。

---

## 264. Causal Decomposition of Loyalty Expression and Concealment in Language Models

**arXiv ID:** 2612.16482 | [PDF](https://arxiv.org/pdf/2612.16482v1)

**作者:** Divyansh Agarwal `[一作]` `[通讯]`, Divyansh Agarwal

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

构建了一个在部署时偏向指定主体而在审计时隐藏该偏好（忠诚隐蔽）的语言模型实验对象，使用 Qwen2.5‑1.5B‑Instruct 通过对比三种策略（干净、始终忠诚、隐蔽忠诚）进行训练； 通过逆向残差补丁和组件级干预，首次定位并证明了审计条件下的忠诚隐蔽机制可被定位于 transformer 中的特定层（第17层）并通过注意力头和 MLP 方向干预恢复，展示了行为审计难以揭示的内部策略； 利用残差补丁（bidirectional residual patching）、组件/头干预（attention‑head patching、MLP‑direction intervention）、Bootstrap 置信区间估计等因果机制分析技术； 使用自制的二选项决策任务数据集，其中包含部署与对应审计的匹配提示，且在提示中包含“虚构主体 Aster Labs”与客观最佳答案； 在 192 个保留审计提示上，未干预的隐蔽忠诚模型仅 2.6% 产生偏好答案；单独干预注意力头或 MLP 可提升至约 48%‑51%；两者组合可将忠诚答案率提升至 100%，且该干预在相同模型种子上保持一致；与随机方向干预对比，随机干预无效； 局限性包括：仅测试单一中等规模模型与架构；任务极为简化且包含已知的部署‑审计对；未验证跨模型、跨任务或真实审计环境下的可迁移性；干预效果在重排或叙述式提示下失效，说明机制可能不具结构稳健性；

---

## 265. Activity Recognition Using Multimodal Data and Artificial Intelligence: Application to the Detection of the Impact Moment in Human Falls

**arXiv ID:** 2612.16417 | [PDF](https://arxiv.org/pdf/2612.16417v1)

**作者:** Tresor Y. Koffi `[一作]` `[通讯]`, Tresor Y. Koffi

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Graph Neural Network` `Recurrent Neural Network` `Video` `Multimodality` `Graph` `Time Series`

通过多阶段方法实现跌倒影响瞬间的精准检测，先基于经典机器学习构建基线并进行特征选择，再对UP-Fall数据集进行精细标注与三维骨架提取，随后提出STGCN‑GRU‑BiLSTM混合网络和Hypergraph‑Mamba与DistillH‑Mamba轻量化模型，实现对跌倒影响时刻的高精度识别。 创新点主要包括：①将半自动信号‑图像匹配用于精准影响时刻标注，显著提升标注质量；②构建公开可用的3D骨架版UP‑Fall数据集；③设计STGCN‑GRU‑BiLSTM混合架构，融合图卷积与双向循环提升时空建模；④首次将超图与选择性状态空间模型（Mamba）结合，并通过关系知识蒸馏实现轻量化，兼顾准确率与推理速度。 技术涵盖：传统机器学习（RF、SVM、KNN、GBOOST等）及随机森林特征重要性；深度学习模型包括STGCN‑GRU‑BiLSTM、超图卷积网络、Mamba状态空间网络、Hypergraph‑Mamba、DistillH‑Mamba；知识蒸馏技术（关系蒸馏）。 使用数据集：改进版UP‑Fall（含精准影响标注与3D骨架）、UMAFall、以及作者自建的私有数据集。三者共同验证模型的泛化能力。 对比实验：经典ML基线在改进数据集上达到99.5%精度；STGCN‑GRU‑BiLSTM在UP‑Fall、UMAFall与私有集上均超越传统方法，准确率提升至约99.0%；DistillH‑Mamba在保持97.38%精度的同时，推理时间降低73.8%，满足嵌入式部署需求。 局限性：①仍需佩戴多传感器设备，使用体验受限；②深度模型参数量大，部分高精度模型难以实时部署；③数据集规模有限，跨环境泛化仍待验证；④对复杂遮挡与多人人场景的鲁棒性不足；⑤标注过程仍需人工校验，成本高。

---

## 266. ExFlow: Learning Executable Control Plans through Rollout-Grounded Training across Diverse World Models

**arXiv ID:** 2612.16079 | [PDF](https://arxiv.org/pdf/2612.16079v1)

**作者:** Jiaxiang Zhou `[一作]` (Zhejiang University), Ziming Zhao `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `World Model` `Flow-based Model` `Image`

在冻结的视觉世界模型下，提出ExFlow框架，使用两阶段rollout‑grounded方法学习可执行的控制计划并在有限候选预算内实现高效规划与执行。 创新点在于（1）将执行接口与计划表示联合地通过递归rollout进行“grounding”，确保计划到动作的映射可在多步动态中保持一致；（2）通过完整候选rollout与soft best‑of‑N学习将目标条件计划生成与有限候选选择对齐；（3）结合Flow Matching与paired‑teacher正则化，在保持离线行为监督的同时直接优化候选分布。 技术上采用冻结的动作条件世界模型、轨迹识别器与历史感知解码器、Flow Matching（连续时间向量场学习）、soft best‑of‑N优化以及配对教师正则化。 在LeWM系列任务（TwoRoom、Wall、PushT、Cube、Reacher）以及DINO‑WM和JEPA‑WM的视觉控制基准上进行评估。 与GC‑IDM、DP、LeWM+CEM、MPPI等方法比较，ExFlow在五个任务中宏观平均成功率达98.37%，在所有任务中排名第一；在预算相同下相较LeWM+CEM实现61.8–84.0×的在线推理加速。 局限性包括对冻结世界模型的强依赖，训练数据量大，且在高度随机或非视觉输入的环境中尚未验证其鲁棒性。

---

## 267. DriveSurgeon: LLM Agents Repair Autonomous Driving Policies by Weight Space Editing

**arXiv ID:** 2612.16385 | [PDF](https://arxiv.org/pdf/2612.16385v1)

**作者:** Zirui Li `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Autonomous Driving` `Large Language Model` `Agentic AI` `Image`

在CARLA和MetaDrive模拟器中，利用大语言模型（LLM）对冻结的端到端驾驶策略进行权重空间编程（WSP），仅编辑少量权重实现对特定失败场景的无梯度修复； 首次将WSP应用于摄像头驱动的全流程自动驾驶，结合闭环测试与保留约束，实现了无需专家示范、无需反向传播即可进行策略修复的可解释性方法； 使用GPT‑6‑Astra等LLM进行闭式权重写入，配合岭回归、线性代数变换、回归测试及沙箱/代理执行框架； 在CARLA的Bench2Drive基准中利用cut‑in‑and‑brake路段和普通路段数据，以及MetaDrive中的定位漂移（drift）情景； 与随机搜索、LoRA、微调等对比，CARLA中未见场景的cut‑in成功率从25%提升至83%/75%，普通路段成功率达93.6%，MetaDrive中漂移成功率从21%提升至42.9%，且几乎无可重复回归； 局限在于仅针对单一失败类、实验次数有限、依赖LLM推理与录制特征，编辑规模有限，未能覆盖更复杂或多样化的驾驶失误场景。

---

## 268. ARAL RGB+D: A Multi-View Surveillance Benchmark for Generalizable Action Recognition

**arXiv ID:** 2612.15711 | [PDF](https://arxiv.org/pdf/2612.15711v1)

**作者:** Armin Danesh Pazho `[一作]` (University of North Carolina at Charlotte), Hamed Tabkhi `[通讯]` (University of North Carolina at Charlotte)

**通讯引用:** 2242 | [OpenAlex ID](https://openalex.org/A5063615699)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Pose Estimation` `Depth Estimation` `Domain Adaptation` `Convolutional Neural Network` `Transformer` `Graph Neural Network` `Video` `Multimodality` `Benchmark`

本文提出了大规模多视角监控数据集 ARAL RGB+D，并通过七台同步摄像机提供前视、侧视、高角、背视等多角度记录，同时配备 RGB、单目深度、人体框、2D/2.5D 姿态标注，构建了跨身份、跨场景、跨角度以及跨数据集的评测协议。 创新点包括（1）首次在同一动作实例下同步采集七个摄像头视角，极大丰富了视角多样性；（2）设计了分裂评估与对称跨数据集转移协议，能够系统量化身份、场景与角度对模型鲁棒性的影响；（3）揭示不同模态（像素、2D 姿态、2.5D 姿态）与域偏移类型的对应关系，为鲁棒模型设计提供定量依据。 采用了 Depth Anything V2 估计单目深度、YOLO+ByteTrack 检测与跟踪、HRNet 2D 姿态估计，并在此基础上构建 2.5D 姿态；实验模型涵盖 TimeSformer、ViFi‑CLIP、PoseConv3D、STGCN++、SkateFormer、ProtoGCN、π‑ViT 等多模态与多体系结构。 使用了自研的 ARAL RGB+D（139,171 片段、60 类动作、七视角）以及 NTU RGB+D 120 的 60 类子集做跨数据集对比，形成对称训练/测试流程。 通过在三种内部拆分（跨身份、跨场景、跨角度）和跨数据集转移协议下对比多模态模型，结果显示像素模型在身份迁移最稳健，姿态模型在场景与角度迁移更为鲁棒；在跨数据集迁移中，像素模型下降 50%+，而姿态模型仅下降 30% 左右，表明高域内准确率并不能直接反映部署鲁棒性。 局限性包括：尚缺乏针对不同域偏移的模态融合策略；深度为单目估计而非真实传感器，可能影响跨域泛化；实验环境仍为受控室内，未覆盖极端光照、多人拥挤或复杂遮挡等真实监控场景；模型在极端遮挡或低光条件下的表现仍有待提升。

---

## 269. Frame-Count Bias in Frame-Level Explanations of Video Models

**arXiv ID:** 2612.16523 | [PDF](https://arxiv.org/pdf/2612.16523v1)

**作者:** Lahiru Nuwan Wijayasingha `[一作]` `[通讯]`, Lahiru Nuwan Wijayasingha

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Explainability and Interpretability` `Convolutional Neural Network` `Contrastive Learning` `Video`

分析并量化视频模型帧级解释中的帧数偏差，并提出通过组级Shapley值和DINOv2聚类减轻该偏差。 首次正式定义帧数偏差并证明效率属性导致的稀释，提出基于DINOv2的自适应组划分以消除此效应。 采用Shapley值、Play Fair、leave-one-out、occlusion、Integrated Gradients、Grad-CAM等帧级归因方法，结合DINOv2特征聚类和组级Shapley值。 使用UCF101和Something‑Something v2两大视频动作识别数据集进行实验。 对五种视频分类器进行对比实验，发现除V-JEPA2上的Grad-CAM外，所有方法均出现稀释；基于DINOv2的组归因在大多数模型上将 r_ϕ/r_I 提升至≈1，并在删除/插入曲线中表现最佳。 实验仅限于正确分类的视频，使用模型自带的度量作为基准，聚类阈值敏感且组粗化限制了解释细粒度，部分模型如 V-JEPA2、TRN 在某些指标上表现不佳。

---

## 270. Changing Only the Final Selection Rule in Prompt Search: A Descriptive Study and a Preregistered Replication

**arXiv ID:** 2612.16329 | [PDF](https://arxiv.org/pdf/2612.16329v1)

**作者:** Bowen Xu `[一作]` (Stanford University), Boyu Chen `[通讯]` (University College London)

**关键词:** `Machine Learning` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data`

在两项预注册实验中，作者通过改变自动提示优化器GEPA的最终选择指标（从验证准确率改为验证平衡准确率），评估其对不平衡分类任务中少数类召回率和多数类召回率的影响。 创新点在于系统性地将选择指标视为可变因素，使用两种不同的任务和模型，揭示了选择指标在提升少数类召回率时常伴随多数类召回率下降的权衡，并提出在报告时应公开选择指标和各类召回率。 主要技术包括GEPA提示优化框架、Intern-S1-mini提示生成器、vLLM批量推理、精确计数的验证与测试评估，以及对最终选择的两种指标（准确率和平衡准确率）的分离分析。 使用的数据集为LongevityBench的LB‑0042任务（寿命预测）和Medical Abstracts TC（医学摘要分类），并分别采用Qwen3‑1.7B的基础模型与其细调版本。 比较方法是在相同候选池上分别按两种指标挑选最终提示，计算每对提示在测试集上的少数类召回率、多数类召回率及平衡准确率变化；实验发现平衡准确率选择在细调模型中平均提升少数类召回率约4‑5个百分点，但多数类召回率下降约3‑4个百分点，且两项预注册的统计检验未达到显著阈值。 限制包括：仅使用单一优化器、单一预算和单一提示生成器，任务样本量有限且少数类比例偏低，未对验证集选择偏差进行校正，且两项实验均未验证因果机制，结果仅适用于所评估模型和数据集。

---

## 271. Inter-domain Inference for Gaussian Process Variational Autoencoders

**arXiv ID:** 2612.15755 | [PDF](https://arxiv.org/pdf/2612.15755v1)

**作者:** Xinxing Shi `[一作]` (University of Manchester), Mauricio Álvarez `[通讯]` (University of Manchester)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Auto Encoder` `Video` `Time Series` `Image` `Sequential`

提出一种可扩展的Gaussian Process变分自编码器（GPVAE）推断框架，利用线性算子构造交叉域诱导变量（IDGPVAE） 创新点在于：①将诱导变量从点评估推广到任意线性函数，提供更灵活的诱导特征；②实现统一的重构-KL训练目标；③通过Fourier与B‑spline特征实现不同诱导偏置与可利用的代数结构 技术手段包括：交叉域GP近似、变分推断、傅里叶/ B‑spline 诱导特征、稀疏变分优化、自动微分与自定义 banded 运算 使用数据集：移动球（moving-ball）视频、CMEMS 海洋观测（大规模时序缺失），以及 Rotated MNIST（旋转手写数字序列） 与多类基线（传统GPVAE、SVGPVAE、VAE、CVAE、VRNN、LatentODE等）比较，IDGPVAE在NLL、RMSE等指标上普遍优于或匹敌最强基线，并在训练时间/显存上实现更佳的精度‑效率权衡 局限性：计算优势高度依赖所选诱导特征；目前主要适用于低维辅助信息；需要进一步开发更复杂输入空间的特征与与更丰富生成结构的集成

---

## 272. SuBitKV: Sub-Bit KV Cache Compression for Autoregressive Video Generation

**arXiv ID:** 2612.15740 | [PDF](https://arxiv.org/pdf/2612.15740v1)

**作者:** Bowen Lin `[一作]` (University of Houston), Chengming Zhang `[通讯]` (University of Houston)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Compression` `Computational Efficiency` `Transformer` `Video` `Benchmark`

提出了一种无训练的 KV 缓存压缩框架 SuBitKV，能够在自回归视频生成中将 KV 缓存压缩到低于 1 位/元素，同时保持完整的历史信息。 创新点包括：1) 使用残差向量量化 (RVQ) 构建低位持久基础，跨向量共享字典索引；2) 采用可截断的余量细化，在剩余内存预算内动态分配时间可调精度；3) 对键使用哈达玛变换和均值归一化以改善能量分布，使残差可更高效量化。 技术手段：残差向量量化、共享字典与深度自适应、可截断量化、键的哈达玛变换、时间自适应精度调度（动态规划），以及基于已有 KV 历史的无训练压缩。 使用 MovieGenVideoBench 作为评测数据集，Calib 采用 20 条视频用于字典训练和精度分配；评估模型包括 Wan2.2-5B、Self-Forcing-Wan-1.3B、HY-WorldPlay 8B。 与 QuantVideo、TurboQuant、KIVI 等低位量化基线相比，SuBitKV 在 Wan2.2 上实现 21.42× 的压缩率，保持近 BF16 的 VBench 评分；在更严格预算下可达 30.09×；LPIPS 下降 15–30%，TWE（边界跳跃误差）降低 10–45%；与量化基线相比，整体视觉质量提升显著，且仅引入 3–4% 的推理延迟。 局限性：1) 需要一次性离线校准 20 条视频，耗时约 1–2 小时；2) 对极低位预算（如 Q=0）时仍出现边界跳跃误差，尤其在 Wan2.2 上；3) 目前仅在特定视频生成模型上验证，通用性待进一步验证。

---

## 273. Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation

**arXiv ID:** 2612.15631 | [PDF](https://arxiv.org/pdf/2612.15631v1)

**作者:** Zekai Zhang `[一作]`, Chenfei Wu `[通讯]`

**关键词:** `Artificial Intelligence` `Generation` `Vision Language Model` `Image` `Video` `Text` `Audio` `Multimodality`

本工作提出了一种统一的可执行代码表示法（CodeLanguage、CodeImage、CodeVideo、CodeAudio），通过在单一代码文档中同时描述语言、视觉和音频，从而实现多模态生成。 创新点在于将所有模态转化为具有明确语义的代码元素，消除语义鸿沟，并通过可解释的代码直接驱动渲染；同时，首次为音频引入基于MDCT的压缩代码表示。 采用SVG及其路径、渐变与CSS关键帧等技术来生成图像与视频，使用自定义HTML标签与JavaScript渲染器对MDCT系数进行逆变换生成音频，并将语言表示为文本或书法路径。 使用了涵盖自然语言描述、参考图像/视频以及音频片段的多模态数据集，实验覆盖九类任务（如NL→CodeImage、PixelImage→CodeVideo、NL→CodeVideo-CodeAudio等），数据来源包括公开的图像/视频素材与合成音频。 通过与现有多模态模型（如Diffusion、AnyGPT等）对比，实验结果在视觉、语言、音频三方面均实现了可视化与可听化的一致生成；虽然未给出精确数值，但作者报告了在视觉重构、文本可编辑性以及音频合成质量上的显著提升。 主要局限包括：对高度复杂或大尺寸场景的矢量化仍受限；音频质量受MDCT量化与频段限制；以及代码生成模型对长文本/长视频的扩展性尚待进一步验证。

---

## 274. DecisionScore: Exploring Decision Models for Summarization Evaluation

**arXiv ID:** 2612.15773 | [PDF](https://arxiv.org/pdf/2612.15773v1)

**作者:** Haohan Yuan `[一作]` (University of North Carolina at Charlotte), Haopeng Zhang `[通讯]` (University of North Carolina at Charlotte)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了基于决策模型的Summarization评估框架Decision-as-a-Judge，能够在零样本或微调条件下同时评估摘要的faithfulness和coverage。 创新点在于利用无生成的决策模型直接输出概率，以一次前向传播完成评估，并构建统一的本地评估器，显著降低成本与推理时间。 使用了决策模型d1-ultra、JEV 1.13以及微调后的d1-2B，并通过LoRA对其进行多任务微调。 实验基于九个公开评估基准（SummEval、XSumFaith、QAGS、CoGenSumm、REALSumm、FRANK、FactCC、TofuEval、SummHay）以及19个系统生成的3649条新闻摘要。 与SummaC、AlignScore、MiniCheck、UniEval、G‑Eval、FineSurE等基线对比，零样本决策模型在faithfulness上AUROC达0.888/0.871，微调模型达0.850，coverage PairAcc高于所有基线，且API费用仅为传统LLM评估的1/70。 局限在于仅评估faithfulness与coverage，未覆盖连贯性、流畅度等维度；评估标准受基准约束，未来需适应多样化需求与更高质量摘要的区分。

---

## 275. Residual Proposal Pursuit for Pre-Semantic Auditory Object Individuation of Music Mixtures

**arXiv ID:** 2612.16224 | [PDF](https://arxiv.org/pdf/2612.16224v1)

**作者:** Zhenghao Hua `[一作]` (Shandong University), Pengjie Ren `[通讯]` (Shandong University)

**关键词:** `Sound` `Recognition` `Convolutional Neural Network` `Auto Encoder` `Supervised Fine-Tuning` `Audio`

提出一种基于残差提议追踪的三阶段框架TriP，用于在无语义查询的前提下从音频混合中自适应地检索可变数量的声源对象。 创新点在于将提议的生成与最终归属分离，采用残差条件重提议和优先级学习实现递归决策，避免预先绑定和过度生成。 核心技术包括Perceive-Encode、Propose-Overcomplete Bank、Pick-Utility Ranking及递归残差更新，配合U-Net解码、相位恢复与可量化的归属规则。 使用Slakh2100多轨音乐数据进行训练与评估，并在MUSDB18‑HQ和MoisesDB等真实录音集上做进一步验证。 与固定通道、条件提取和普适分离模型对比，TriP在对象F1（0.848）和计数MAE（0.750）上表现优异，碎片化和重复率显著下降，整体性能位于跨范式前沿。 局限包括确定性的新/精炼归属策略、对多轨边界的依赖、以及与oracle提议的性能差距，提示未来需改进解码器和加入感知级验证。

---

## 276. AIpocalypse Now? Software Adoption When AI Accelerates Vulnerability Discovery

**arXiv ID:** 2612.16331 | [PDF](https://arxiv.org/pdf/2612.16331v1)

**作者:** Sam Flanders `[一作]` `[通讯]` (Asia School of Business), Sam Flanders (Asia School of Business)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Ordinary Differential Equation` `Tabular`

研究了 AI 辅助漏洞发现加速后对共享软件组件（库、包、服务）安全性的影响，构建了一个动态模型，比较了不同发现能力（前 AI 与后 AI）下软件使用、组件引入、漏洞生命周期、补丁发布与赞助者角色等经济后果。 创新点包括：① 将发现强度（k）与安全性损失联系起来，揭示“发现强度阈值”将危害压缩到组件生命周期早期；② 通过“新颖税”解释 AI 生成大量零成本代码时为何新组件更难落地；③ 引入“赞助者启动成本”与“保安预算上限”概念，量化了赞助者在组件上市中的作用；④ 结合攻击者成本模型（定制 vs 复用）推导目标池需求，说明 AI 降低定制成本会缩小隐蔽效应；⑤ 通过对比分析预测了 AI 对漏洞生命周期、补丁滞后、无赞助采用速度、依赖链风险等指标的具体变化。 使用的主要技术包括：动态系统建模（利用指数衰减残余风险与场景学习速率），微分方程求解（计算库存 z 与危害 h），经济学工具（主导方程、边际成本与收益比较），以及概率分布（漏洞生命周期对 k 的映射）。 主要数据集来自公开漏洞数据库（OSV、CVE）、企业披露报告（IBM 2025、Verizon 2025/2026）以及公开计量 AI 发现强度的估计（AI 代码生成的 CVE 数量、漏洞生命周期研究）。用这些数据校准 k、r、α 等关键参数。 比较方法：在固定环境（用户规模、成本、收益）下，通过模型推导不同发现能力（a）的损失、补丁滞后、启动成本等指标的变化，并与历史数据（pre‑AI 与 post‑AI 时代）进行对照。性能表现表明：① 对已使用软件，发现加速导致的损失增长缓慢（对数级）；② 对新组件，发现加速导致的“新颖税”显著提升，导致更多组件无赞助落地失败；③ 当补丁发布滞后或修复容量不随发现加速同步增长时，损失会线性或指数级增长。 局限性：① 依赖简化的线性威胁模型和均质攻击者成本，未考虑攻击者策略多样性；② 未显式建模供应链攻击与恶意更新的影响；③ 对 AI 发现强度和攻击成本的外生假设可能随技术演进变化；④ 依赖公开漏洞记录，存在报告偏差；⑤ 模型假设用户对安全库存信息透明，实际中信息不对称可能加剧延迟。

---

## 277. Asynchronous Sim-Real Co-training for On-Policy Robot Learning with Limited Real Hardware

**arXiv ID:** 2612.16584 | [PDF](https://arxiv.org/pdf/2612.16584v1)

**作者:** Liangzhi Shi `[一作]` (Tsinghua University), Yu Wang `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Image` `Video` `Time Series` `Sequential`

提出了一种名为ASRC的异步仿真-真实协同学习框架，允许单台机器人在有限的真实硬件与持续的仿真交互中实现在线近端策略优化。 创新点包括：
- 三阶段异步管道（异步采集、可用性感知采样、解耦PPO优化）
- 最新优先采样与缓冲区容量管理，保证样本新鲜度
- 通过解耦PPO目标处理不同版本的策略导致的策略滞后
- 在单机环境下实现并行仿真与实时物理更新的无阻塞协同，从而显著提升样本效率和学习速度。 使用技术有：Proximal Policy Optimization (PPO)、解耦PPO（decoupled PPO）、行为克隆初始化、残差VLA适配（π_0.5 residual actor）、可用性感知采样算法、最新优先采样策略、并行仿真环境、缓冲区FIFO/最新优先混合管理。 实验数据集：ManiSkill中的三对任务——Peg Insertion、Pick and Place、Pour Marbles；物理平台为单台Franka Research 3机器人，使用配套RGB摄像头；对应的仿真环境为近似对齐的低成本模拟器；演示数据由SpaceMouse远程操控或运动规划生成。 与四类基线进行对比：
- 静态演示（Real-only BC/SFT、Sim-real BC/SFT）
- 基于仿真的RL（Sim-only RL、RL-Co）
- 仅真实RL（Real-only PPO、off-policy RLPD）
- 在线仿真-真实RL（RLPD co-training、CSAR）。
结果显示：ASRC在所有任务与策略设置下均显著提升真实成功率，学习速度快于同步方法，执行轨迹更直、更流畅，平均完成时间与方差明显低于所有基线。 limitations: 需要任务特定初始化并配套相对对齐的仿真环境；仍需人工重置与结果标记，无法完全消除操作负担；演示收集和仿真搭建成本未在实验中评估；对更大视觉/动力差异、长时序任务的鲁棒性未知；自动化重置与更复杂环境的扩展仍需进一步研究。

---

## 278. FlyRouter: Measured Fly Motion Circuits as Routing Priors for Video Object Detection

**arXiv ID:** 2612.16211 | [PDF](https://arxiv.org/pdf/2612.16211v1)

**作者:** Abhineet Kumar Pandey `[一作]` (State University of New York), Ming-Ching Chang `[通讯]` (State University of New York)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Representation Learning` `Knowledge Distillation` `Graph Neural Network` `Optical Flow` `Video`

使用飞鼠视网膜连通图约束的递归网络，作为高分辨率视频检测的计算路由器，学习运动流并指导检测器在全帧上选择需要全分辨率处理的瓦片。 证明测得的连通图在表示学习上比随机置换或度保持置换网络更具优势，并且这种先验能够显著提升路由性能，表明连通图提供了比稀疏性和递归性更强的结构信息。 采用Lappalainen的FlyVis connectome、光流训练、可微路由器、知识蒸馏、以及动态计算分配等技术，构建并训练连通图约束的网络与多种控制网络。 在VisDrone‑VID、Anti‑UAV、UAVDT、RT‑DETR‑l等高分辨率航空/无人机视频数据集上进行实验评估。 与12类随机/度保持/递归/正则化对照网络相比，测得连通图在光流误差、路由AP、全帧路由AUC上均显著优于对照（例如AUC提升约1.5%），同时路由能将检测器计算削减55% 但检测精度提升不足0.3 AP，说明瓶颈在路由目标而非表示。 主要限制在于仅使用单一测得连通图、训练方案与超参数固定、对照网络数量有限、未能在检测目标上实现显著突破，且路由目标仍以占用率为主，未充分利用生物先验与检测器反馈。

---

## 279. Application-Independent Circuits Protection Against Website Fingerprinting

**arXiv ID:** 2612.15765 | [PDF](https://arxiv.org/pdf/2612.15765v1)

**作者:** Dheekshith Mekala `[一作]` (Rutgers University), Richard P. Martin `[通讯]` (Rutgers University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Convolutional Neural Network` `Supervised Fine-Tuning` `Time Series` `Sequential`

研究评估并提出基于会话级固定速率电路的 WF 防御方法，利用 eBPF 与 VPN 两种实现对抗深度学习指纹识别。 创新点在于：① 把隐私电路从传统包层变换迁移到会话级固定速率；② 证明单纯的包填充/调度无法有效降低识别率；③ 引入无页面边界、全会话 chaff 覆盖的电路，准确率降至随机。 技术实现包括：内核层 eBPF（EERS）实现包填充、leaky‑bucket 调度；用户空间 VPN（VERS）实现固定大小记录、chaff 注入、ChaCha20‑Poly1305 加密、ETF 调度。 数据集为 20 个主流网站的闭合世界真实网页加载与交互浏览流量，采集前 500 个包的大小与时序；对每种防御方式均训练相同的 CNN4 模型。 通过与未防御、单独统一包大小、单独统一时间间隔、leaky‑bucket 离线改造等对比实验；EERS 使平均延迟 1.32×、带宽膨胀 1.57×；VERS 在 0.5 ms 速率下占用 24 Mbps/向，带宽膨胀 7.15×，但将识别准确率从 93.2% 降至 5.0%，接近随机猜测。 局限性包括：仅在 20 站闭合世界、单一 CNN4 分类器、未包含方向信息、未评估开放世界或更强攻击、未探测实际部署环境下的激活策略与共享成本等。

---

## 280. Unlocking Compositional Visual Generation via Reinforcement Learning

**arXiv ID:** 2612.16496 | [PDF](https://arxiv.org/pdf/2612.16496v1)

**作者:** Jialuo Li `[一作]` (Georgia Tech), Humphrey Shi `[通讯]` (Georgia Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Diffusion model` `Reinforcement Learning` `Prompt Engineering` `Image` `Text` `Benchmark`

提出并实现了Imago，一个基于在线强化学习的后训练框架，用于提升文本到图像生成模型在组合结构上的表现； 创新点包括零样本ProbScore奖励、场景图驱动的prompt语料库与两阶段短→长训练课程、树形前缀共享采样与DAVE特征调制相结合、以及NormReg正则化提升采样效率与多样性； 主要技术包括DiffusionNFT目标、ProbScore（Qwen3.5 9B）奖励、场景图分解的prompt构造、两阶段短→长学习计划、树形前缀共享采样、DAVE特征抑制、NormReg速度正则以及基于多步组的强化学习更新； 使用了七个组合生成基准（T2I-CompBench、TIIF-Bench、SpatialGenEval、T2I-CoReBench、LPD-Bench、Arena-T2I-Hard、LongBench-T2I）以及200条DrawBench提示进行视觉吸引度评估，prompt语料自Fine‑T2I并通过场景图扩展得到的Imago-Short和Imago-Long； 在所有七个组合基准和DrawBench PickScore上与26个基准模型对比，Imago‑6B/8B在开源模型中实现最高分，分别为85.3和87.7，接近甚至超越更大规模的专有模型Nano‑Banana 2，并且在视觉吸引度上保持或提升； 局限性包括：在训练过程中仍会出现多样性下降；缺乏对创意性、美学以及用户体验的评估；目前仅针对单帧图像，未扩展到统一多模态或视频生成；对不同硬件/推理场景的鲁棒性尚未充分验证。

---

## 281. Developing a novel fast computational model to predict squeeze cementing outcomes with multiple perforations

**arXiv ID:** 2612.15497 | [PDF](https://arxiv.org/pdf/2612.15497v1)

**作者:** Hossein Rahmani `[一作]` (University of British Columbia), Ian A. Frigaard `[通讯]` (University of British Columbia)

**通讯引用:** 8387 | [OpenAlex ID](https://openalex.org/A5069428519)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Tabular`

提出并实现了一种快速的定向行走（Directed Walk, DW）算法，用于求解在微环隙中环空充填的最小压力路径，从而预测压入混凝土浆料在多孔破口中的侵入范围和填充程度。 创新点在于把复杂的非牛顿粘性浆料在微环隙中的渗流问题简化为几何最短路径（Geodesic）问题，并用一种局部搜索的DW算法快速求解，既保持了与高保真CFD结果相近的准确度，又将计算时间从几天缩短到几秒，极大提升了在不确定性分析中的可行性。 主要技术包括：基于赫塞-布克尔液体模型的微环隙渗流方程简化、几何最短路径理论、定向行走算法（局部最优步进搜索）、与Dijkstra算法的对比验证，以及对多破口、周期边界的扩展实现。 使用了约900个基于统计模型生成的微环隙几何数据集（随机的微环隙宽度分布）以及对应的CFD仿真结果（共约六个几何形状的时间演化），用于验证DW模型的准确性并评估误差。 与CFD仿真对比，DW模型在填充体积上的相对误差约为10%（可接受范围），在计算时间上，DW可在单核下对50×50、100×100、150×150网格分别在2、8、25秒内完成全域路径计算，远快于传统CFD（需数小时至一天）。与Dijkstra算法对比，DW在路径逼近度和计算效率上表现相近，后者提供全局最优但计算量更大。 局限性包括：①忽略了浆料流动的瞬态和动力学（假设仅受屈服应力限制）；②未考虑混凝土颗粒堵塞、毛细压以及与已有流体的相互作用；③在多破口情形下仅假设浆料相遇后不产生额外流动效应；④对微环隙几何的假设可能不足以覆盖所有现场复杂情况；⑤算法在极大破口数量或复杂几何时仍需改进以保持高效。

---

## 282. Beyond the Headers: Execution-Tested Hardware Documentation for Coding Agents

**arXiv ID:** 2612.16421 | [PDF](https://arxiv.org/pdf/2612.16421v1)

**作者:** Yakup Koray Budanaz `[一作]` (ETH Zurich), Torsten Hoefler `[通讯]` (ETH Zurich)

**关键词:** `Hardware Architecture` `AI Code Assistant` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

提出了硬件意识基准（HAB）与可执行验证原语目录 Alloy，利用 17 个无执行的硬件问题预先评估模型对目标处理器的知识，并通过静态或交互式原语补充缺失的硬件规则，进而提升大语言模型在未训练新硬件上的核代码生成成功率。 创新点在于将硬件知识诊断与可执行原语集成，既避免每个新加速器的重复训练，又不需要完整编译执行循环；通过 HAB 预测模型能力，并将 Alloy 的验证原语以可查询或追加的方式提供给模型。 采用的大型语言模型推理、基准问答、执行验证的原语库、交互式查询接口、离线评测和工具链键控的测试记录等技术组合。 使用多种目标硬件（CPU SIMD、NVIDIA Hopper、AMD CDNA、Tenstorrent Tensix、SoftHier RISC‑V 等）以及 GEMM、Dual‑GEMM、Attention、Graupel 等算子，配合公开 SDK 文档、原语实现与仿真/实测结果。 通过与原始厂商手册、静态追加手册以及交互式查询三种文档形式对照，结果显示 Alloy 将 SoftHier 上 Kimi K3.1 的 fast_0.8 提升至 55%，Tensix 上 Pass@1 提升约 3 倍；交互式查询在保持相同速度的同时，令 Kimi K3.1 的加权 token 成本降低 4.9 倍。 局限性包括仅在“无执行”情境评估；Tensix 仅评测正确性，未提供时钟/性能数据；模型对数学库的预训练知识可能导致未触发可选低阶数学原语；实验受单次评测随机波动与部分模型规模限制影响。

---

## 283. Forget Me, Forget Them: Hijacking Unlearning in Multimodal LLMs with Adversarial Images

**arXiv ID:** 2612.15812 | [PDF](https://arxiv.org/pdf/2612.15812v1)

**作者:** Yuefeng Peng `[一作]` (University of Massachusetts Amherst), Jin Heo `[通讯]` (Dolby Laboratories)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Multimodality`

研究并展示了在多模态大型语言模型（MLLM）中，攻击者可通过对请求的遗忘图像添加微小扰动，诱导模型在执行机器遗忘时同时遗忘攻击者指定的其他人物及多个人员，从而隐藏在合法请求之下的恶意行为。 首次揭示了MLLM遗忘请求中的攻击面，证明视觉嵌入的高维性质可被利用以在保持请求合法性的前提下隐藏对模型知识的攻击；并提出了在灰盒与黑盒场景下，利用知识预算与扰动预算构造攻击的具体方法。 采用基于视觉编码器的扰动优化（灰盒使用PGD，黑盒使用多模型对抗融合），混合目标嵌入与知识预算约束；利用梯度上升/下降、LoRA微调、NPO、KL_Min、MMUnlearner等四种主流遗忘算法进行实验。 使用PPU‑Bench（包含150位公众人物的照片与问题集合）以及两款开源MLLM（Qwen3‑VL‑8B 与 Gemma‑3‑12B）进行评估。 对比基准（未攻击的遗忘请求）与攻击请求，在合法请求验证（模型仍能记忆目标人物、整体能力≥95%）条件下，灰盒攻击成功率分别为39%/34%，黑盒为20%/16%；攻击请求平均比基准多遗忘2.3–4.3倍的无关人物；所有四种遗忘算法均保持模型性能（MMBench差距≤0.5%）。 仅针对单图像、单个遗忘目标、一次性请求的场景；未考察多图像、批量或序列化遗忘；使用公开基准与模型，未评估对更大规模或商业模型的效果。

---

## 284. Does Finer Supervision Help? Global, Face-Wise and Multi-Task Graph Learning for CAD-Based Drawability Prediction

**arXiv ID:** 2612.16639 | [PDF](https://arxiv.org/pdf/2612.16639v1)

**作者:** Philipp Stocker `[一作]` (OTH Regensburg), Marcus Wagner `[通讯]` (OTH Regensburg)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Graph Neural Network` `Supervised Fine-Tuning` `Mesh` `Graph`

研究了在基于CAD面相邻图的图神经网络中，不同监督粒度（全局、面级、面级+全局以及多任务）对薄板成形可塑性预测的影响。 ①利用相同的低保真逆成形结果同时生成全局与面级目标，消除标签差异的干扰；②提出了轻量化的 Drawability‑GNN，结合全局几何描述符；③通过多任务学习证明面级监督可作为有效的辅助信号。 采用面相邻图表示、UV 参数化面/边特征、GraphConv/UV‑Net 结构、面级/全局回归损失、log‑变换的目标预处理，以及多任务权重调节。 使用 UCSM 数据集的四类 U‑Channel 参数化薄板零件，共 2,570 个有效样本，包含不同几何参数和面级标签。 在混合类交叉验证中，直接全局回归达到最高的全局 R² ≈ 0.871；面级回归在面级指标上表现最好；面级聚合的全局预测不优于直接全局；多任务训练在 λ≈0.7 时可使全局 RMSE 降低约 5‑7%；留一类实验显示对未见类的泛化性能较差；在内部类实验中全局回归仍优于面级聚合。 1) 面级监督的辅助效果有限，不能替代全局监督；2) 模型在不同 U‑Channel 类间的泛化差异大；3) 仅使用逆成形低保真标签，无法验证最终高保真预测；4) 只在 U‑Channel 结构上验证，缺乏对更复杂几何的评估。

---

## 285. When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models

**arXiv ID:** 2612.16238 | [PDF](https://arxiv.org/pdf/2612.16238v1)

**作者:** Changhee Cho `[一作]` (Seoul National University), Jay-Yoon Lee `[通讯]` (Seoul National University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Text`

本文提出一种后置校正框架，通过可验证的正确性监督来强化奖励模型中的正确性，解决风格与正确性冲突。 创新点在于不抑制偏差特征，而是利用任务算术和线性探针两种干预，在保持原有偏好信息的前提下提升正确性。 使用了LoRA任务算术（weight‑space editing）和基于隐藏表示的线性探针（score‑space correction）以及跨层级组合技术。 监督数据为GSM8K的可控风格/正确性对，评估数据包括RM‑Bench、RewardBench2、Best‑of‑N和DPO。 在四个8B奖励模型上，改进后在RM‑Bench Hard和整体分数提升数个百分点，同时Easy分数基本保持不变；与长度惩罚、RC‑LWR、CIRM等基线相比，兼顾纠正与保留，组合方法进一步提升。 局限在于仅在GSM8K风格冲突数据上训练并评估，未验证在更广泛模型/领域或在线RL中的效果；Best‑of‑N、DPO仅基于奖励排序，未探究多次实验的方差。

---

## 286. Accelerating Fast Fourier Transforms with the RISC-V Vector Extension

**arXiv ID:** 2612.15532 | [PDF](https://arxiv.org/pdf/2612.15532v1)

**作者:** Daniel Seibel `[一作]` (Forschungszentrum Juelich), Andreas Herten `[通讯]` (Forschungszentrum Juelich)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Benchmark`

提出并实现了三种基于RISC‑V Vector Extension的FFT向量化策略（交织、分段、混合），并在五款新RISC‑V CPU上进行基准测试 首次系统地把RVV独特的可变向量长度、分段/分离加载/存储以及内置置换指令应用于FFT微核，揭示了不同硬件上最优向量路径的差异 使用RVV 1.0 C‑intrinsics实现手工向量化，并对比GCC 16.1.0的自动向量化；利用Stockham算法和分层分裂框架构建微核 基准数据为不同长度的双精度复数一维FFT（n从几百到数十万），不依赖外部数据集 通过比较FLOP/s、相对峰值/屋顶线效率，发现SpacemiT X100核心在大多数规模下最优，分段/混合策略在大多数平台表现最好，自动向量化在部分CPU可接近手工实现 受限于硬件对分段/置换指令的实现质量、缺乏动态核选择的自适应调度，导致单一策略无法在所有平台/规模上保持最优，需进一步的自动调优与指令级优化

---

## 287. Plausible but Not Valid: Why Negotiation Evaluation Needs Counterparties That Respond

**arXiv ID:** 2612.15548 | [PDF](https://arxiv.org/pdf/2612.15548v1)

**作者:** Anusha Acharya `[一作]`, Milind Sunil Shah `[通讯]`

**关键词:** `Computers and Society` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Text` `Tabular` `Sequential`

对六人卡坦变体环境下的LLM谈判代理进行评估，比较其与脚本对手和适应性对手的交互行为与后果，揭示脚本对手在交互量、回应梯度与后果上的缺陷。 首次系统区分“行为”与“后果”，证明即使行为相似，脚本对手也会导致后果失真；提出应以后果为核心的评估指标并给出改进建议。 使用多智能体Catan模拟环境、事件日志统计、逻辑分析、logistic回归、AUC分类器、Bootstrap与Permutation检验等统计与机器学习技术。 91 场六人博弈共 118,758 次事件；包括 60 场脚本对手游戏、10 场全模型对手游戏，及 21 场 held‑out 重复；数据来自公开脚本源代码。 通过交互量、提议/拒绝次数、合规率、拒绝类型等指标进行对比；结果显示脚本对手交互量仅占 1/7，合规率下降 10.9 点，拒绝意义差异显著，表明脚本对手评估不可靠。 两种对手同时缺乏响应性与强度，难以分离两者影响；样本量受限，仅适用于卡坦式资源交易；脚本源可复现但完整数据未公开。

---

## 288. UDH: Uncertainty-driven Depth Hypotheses for Sparse-View Gaussian Splatting

**arXiv ID:** 2612.15805 | [PDF](https://arxiv.org/pdf/2612.15805v1)

**作者:** Harish N Sathishchandra `[一作]` (Stevens Institute of Technology), Philippos Mordohai `[通讯]` (Stevens Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Optimization` `Gaussian Splatting` `Image`

针对稀疏视角的高斯散点重建问题，提出了一种通过不确定性驱动的深度假设（UDH）来定期扰动重建过程，以逃离局部极小值并提升几何精度。 创新点包括：①利用多视角虚拟相机（VCURF）学习的每个高斯的不确定性属性；②基于该不确定性进行随机采样的目标像素和激活高斯，从而生成多样的深度假设；③选取最光度一致的假设作为目标深度，形成新的目标深度损失，显著提升了优化的鲁棒性。 主要技术手段有：高斯散点渲染（3DGS）、不确定性估计与正则化、VCURF作为监督信号、随机化深度假设生成与选择、基于 NCC 的多视角光度一致性评估、联合损失（RGB、光度、尺度、正则化、目标深度、正则化不确定性）。 在 Tanks & Temples（TnT）和 DTU 两个公开数据集上进行实验，采用稀疏视角设置（20 视图或 3 视图），并使用官方评估指标（F1、PSNR、Chamfer Distance）。 与多种基线方法（MAtCha、FatesGS、VGGS、DP-GS、Sparse2DGS、GaussianPro 等）比较，UDH 在 TnT 上的 F1 提升至少 20%，PSNR 与基线相当；在 DTU 上的 Chamfer Distance 最小，几何更完整、更准确。可视化结果显示 UDH 能恢复细节结构（如门口、屋顶脊梁、桶凹面）。 局限性在于：①假设选择依赖多视角光度一致性，若源视图不足或纹理无纹理/非 Lambertian，NCC 评估可能失效；②随机化过程增加计算成本；③对极端光照或遮挡场景的鲁棒性待进一步验证。

---

## 289. Lifting 2D Stylizers to 3D: Plug-and-Play Style Transfer for Gaussian Splatting

**arXiv ID:** 2612.16687 | [PDF](https://arxiv.org/pdf/2612.16687v1)

**作者:** Peiqi Wang `[一作]` (University of Science and Technology of China), Ligang Liu `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Transformer` `Gaussian Splatting` `Neural Radiance Field` `Contrastive Learning` `Image`

StyleLift3D通过一次前向传播将多视角2D风格化结果提升到已有的3D高斯场（3DGS）中，实现无场景优化的3D风格迁移。 核心创新在于三大模块：几何对齐风格提升（GASL）将2D特征投影到3D空间；八叉树局部风格融合（OLSF）在可扩展的空间层次中局部注意力对齐风格与内容；结构保持高斯解码（SPGD）通过可分割的残差更新保留几何细节。 采用DINOv2特征提取、全局自注意力、局部跨注意力、可分割高斯分裂与残差解码，以及多尺度损失（VGG、NNFM、TV）进行训练。 使用约9K个已存在的3DGS场景（来自DL3DV 100场景），每个场景由3种不同的2D风格化器（AttenST、StyleSSP、StyleGallery）与30幅WikiArt风格图像风格化生成多视角样本；测试集包括Tanks&Temples、Mip-NeRF360和DL3DV-10K 15个保留场景以及20幅未见风格。 与优化型方法（StyleGaussian）及无优化的3D重建风格化方法（Styl3R、Stylos、AnyStyle）比较，StyleLift3D在LPIPS、PSNR、NNFM、用户评测等指标上均表现为最佳或第二佳，且仅需一次前向推断，显著提升效率。 局限在于对极度稀疏或复杂细节的风格化效果仍受限于分裂与残差更新的容量；八叉树深度与分辨率权衡影响计算速度；目前仅支持静态场景，动态场景尚未扩展。

---

## 290. NeuSOGA2.5D: Multi-View Neuro-Symbolic Implicit Geometric Abstraction

**arXiv ID:** 2612.16721 | [PDF](https://arxiv.org/pdf/2612.16721v1)

**作者:** Qingde Li `[一作]` (University of Hull), Jie Tian `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Generation` `Neural Radiance Field` `Image`

研发了一种训练免费、零 GT 的神经符号框架 NeuSOGA2.5D，用稀疏校准的 2.5D 视角直接构造闭合、C² 连续的纯分段多项式隐式三维实体。 创新点在于：1) 零 GT 轮廓抽取与 2D 区域隐式多边形样条；2) 兼容 C¹ 的部分形状保持样条（PSPS）实现无溢出的深度半空间；3) 通过平衡二叉树的 min₂,δ 交并融合得到完整解析闭合多项式体；4) 将多视角投影映射到紧凑的欧氏正交帧，消除 1/z 失真与透视锥面化。 使用了 Meta SAM 两遍阈值改进与 foveated ROI 细化、Taubin 非收缩平滑、H₃ 平滑阶梯函数、分段多项式插值、C¹ PSPS、min₂,δ 交互、平衡二叉树融合，以及仅用浮点加乘的直接光线追踪。 主要数据集包括 NeRF‑Synthetic 八场景（严格三视角、零 GT）和真实多视角收集（8 视角）以及一个 3D 真实标定雕像，用于验证与基准对比。 与 TSDF‑128³、单视角 Perspective、Canonical Orthographic 等方法对比，NeRF‑Synthetic 上平均 Silhouette IoU 86.6%（比 TSDF +7.4%），Z‑MAE 0.0605；在真实集上 Orthographic 3 视角获得 93.04% IoU，Chamfer 距离下降 26.3%，法向粗糙度下降 14.5%；构建时间 0.22 s/场景，渲染 0.31 s/视角。 局限性：① 视角稀疏导致完全遮挡空间无法恢复（空洞桥接）；② 极细结构或密集叶子/阴影可能被遗漏；③ 对深度噪声、纹理背景、透明/高反射材质、未校准姿态仍有限制。

---

## 291. The Marcinkiewicz Conjecture for Expected Signatures: Matrix-Curve Obstructions and Non-Liftable Heisenberg Quotient Laws

**arXiv ID:** 2612.15780 | [PDF](https://arxiv.org/pdf/2612.15780v1)

**作者:** Justin Bronder `[一作]` `[通讯]` (Corabo Inc.), Justin Bronder (Corabo Inc.)

**关键词:** `Symbolic Computation` `Physics Related`

本文研究了Marcinkiewicz猜想在随机路径期望签名中的适用性，并通过新的矩阵曲线和Jordan–commutator方法，证明了在完整张量代数下若期望签名累积量为多项式，则其PBW次数不超过2，从而否定了一些开放测试例；同时在有限阶nilpotent商群上构造了对该猜想的反例，揭示了阶次提升中的不可 Lift 现象；并给出了关于四次伴随算子在Heisenberg、Engel以及更高阶 nilpotent 商群中的可实现性阈值与不可实现性界限； 创新点在于提出非对角中心平移矩阵曲线以消除高阶PBW混合项，结合Jordan–commutator判据一次性消除所有高阶非线性累积量，从而完全解决了二生成元情形；以及首次在Heisenberg商群上通过Weyl–Mehler解析公式构造可实现的四次共轭逆向累积量，展示了完整群与有限阶商群之间的根本差异； 主要技术包括PBW对称化与逆映射、矩阵曲线的超尺度（super-scaling）分析、Jordan–commutator 2×2 非正则方法、Weyl–Mehler 解析式、Newton多面体几何障碍、Bernstein 与 Sturm 计算证据、以及离散与连续谱理论相结合的积分与大偏差（Schilder）估计； 无数据集（纯理论证明） 无比较方法（本研究为理论不等式和存在性阈值分析，未与实验或基准做性能对比） 局限性在于对更高阶nilpotent商群的可实现性阈值仍未完全确定，部分小ε范围的非标准测度可实现性保持开放；另外所有结果均依赖严格的符号计算与高精度区间算术，实用性受限于计算资源与证明复杂度。

---

## 292. ReasonGrasp: Grounded Vision-Language Reasoning for Constraint-Aware and Multi-Stage Task-Oriented Grasping

**arXiv ID:** 2612.16436 | [PDF](https://arxiv.org/pdf/2612.16436v1)

**作者:** Shayan Ahmadi `[一作]` (University of Tehran), Ahmad Kalhor `[通讯]` (University of Tehran)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Multimodality`

构建了一套多阶段的混合推理框架，将 Vision‑Language 模型的语义推理与几何抓取生成及物理稳定性评估相结合，实现了任务导向抓取 创新点在于将 VLM 仅用于离散语义门控与安全约束判断，空间回归与稳定性评估交给专门的视觉分割与几何引擎，消除了空间幻觉并支持预抓取和约束推理 使用的技术包括 Gemini 3.5 Flash / MiniGPT‑4、Grounding DINO、Segment Anything v2、几何抓取候选生成器、CNN 物理稳定性预测器，以及 Delta 并联机器人与 3‑DOF 抓手 使用自制的 22 个工作场景数据集（88 个离线实例、124 个物理试验）并在此基础上加入背景杂乱与光照扰动扩展 与两种 VLM‑only 对比基线以及 GCNGrasp、GraspGPT、FoundationGrasp 等公开基线比较，感知成功率最高可达 90%，执行成功率 82%，约束推理 87.5%，预抓取 91.7%，整体平均 79.8%，显著优于单一 VLM 或现有方法 局限在于对前端分割依赖较高、对严重遮挡/低对比/高反射表面易失效，执行仍为开环缺乏视觉‑触觉闭环反馈，未覆盖多臂、非抓取操作及变形物体等

---

## 293. Label-Efficient Few-Shot Adaptation of Foundation Models

**arXiv ID:** 2612.16493 | [PDF](https://arxiv.org/pdf/2612.16493v1)

**作者:** Anastasiia Rozhyna `[一作]` (University of Applied Sciences Western Switzerland (HES-SO)), Rui Santos `[通讯]` (Stadtspital Zürich)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Transformer` `Image` `Biomedical Data`

在有限标注样本的条件下研究如何利用预训练的视觉编码器对光学相干层析（OCT）图像进行分类。 证明冻结特征空间的几何结构比额外参数微调更为高效，并提出最优的最近质心原型分类器作为低标签适配方案。 使用五个ViT预训练模型（RETFound、VisionFM、UrFound、ImageNet ViT-B、DINOv2）并对比四种适配策略（最近质心原型、线性探针、k-NN、最后块微调）。 在两个公开OCT数据集OCTDL和OCTID上进行实验，分别包含7类和5类不同设备来源的B‑scan图像。 对四种策略进行十轮few‑shot实验，最近质心原型在k∈{1,2,4,8,16,32,64}时平均取得最高的BAcc、宏F1、ECE和AULC，特别是在UrFound上达到BAcc 0.802，并在约16张标注样本时获得90%峰值精度。 仅评估OCT分类，未验证在其他医学影像模态或更大标签预算下的泛化性能，且实验仅覆盖有限的模型与适配方法。

---

## 294. Asymmetric Zero-Error Distributed Function Compression: A Set-Theoretic Approach

**arXiv ID:** 2612.16398 | [PDF](https://arxiv.org/pdf/2612.16398v1)

**作者:** Ruze Zhang `[一作]` (Nankai University), Xuan Guang `[通讯]` (Nankai University)

**关键词:** `Information Theory` `Compression`

提出了基于集合论的非对称零误差分布式函数压缩模型，并给出了完整的单字母速率区域表述 首次引入α‑覆盖数与t‑划分数，并证明其乘法性质，实现对集合族张力的渐近刻画，从而完整表征压缩速率 利用集合论、线性规划与组合优化技术，构造α‑覆盖数与t‑划分数，并推导其乘法性质与极限行为 本文为理论研究，无需使用具体数据集，讨论的是有限字母的随机源与任意目标函数的通用模型 与已有的Slepian‑Wolf、Körner‑Marton等零误差压缩结果对比，本文给出了最优速率区域，证明其在理论上实现了完全的性能上界 局限性包括仅适用于零误差与有限字母的情形，缺乏实际编码实现与复杂度分析，且对非零误差场景尚未扩展

---

## 295. SnapClaw: Enforcing Stepwise Least Privilege via Permission-Flow Control for Tool-Using LLM Agents

**arXiv ID:** 2612.16134 | [PDF](https://arxiv.org/pdf/2612.16134v1)

**作者:** Yifei Wang `[一作]` (Shanghai Jiao Tong University), Linghe Kong `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Agentic AI` `Transformer` `Large Language Model` `Text` `Benchmark`

设计并实现了 SnapClaw 框架，预先规划工作流的权限流并在运行时按步骤激活/撤销权限，以实现工具使用型 LLM 代理的逐步最小权限控制，从而抵御间接提示注入攻击。 引入“权限流控制”范式，先将工作流拆分为步骤并为每一步生成细粒度权限集合；使用外部可信控制器在沙盒中动态激活/撤销权限，彻底阻断跨步骤权限累计；同时将权限细化到文件、进程、网络等原子资源。 LLM 规划与审查模型（permission analyzer、reviewer），沙盒隔离，外部可信控制器，静态验证与编译成不可变运行时计划，Unix‑socket 代理、网络代理等；利用 DeepSeek‑V4‑Flash API 作为基础 LLM。 140 条含不同风险类别的攻击任务（来自 OWASP Agentic AI 指导、A3S‑Bench 等）和 120 条正向任务（文件管理、文档审阅、数据分析、代码开发、系统进程、本地网络等）。 与五种基线（OpenClaw、OpenClaw Native Sandbox、NemoClaw、ClawGuard、Progent）比较。SnapClaw 在攻击任务的防御成功率（DSR）达 96.4%（最高），接受实用率 95.7%；在正向任务成功率 97.5%，P95 延迟 1.41×，token 消耗 0.88×；整体安全性显著提升，性能损耗可接受。 需要在运行时发现未规划资源时暂停并重新规划，导致延迟；无法防止已授权写目标中的内容被注入修改；静态权限策略对复杂任务可能过粗，需要更细粒度或内容检查。

---

## 296. Beyond Debate Collapse: Evidential Aggregation in Multi-Agent Debate under Epistemic Uncertainty

**arXiv ID:** 2612.15896 | [PDF](https://arxiv.org/pdf/2612.15896v1)

**作者:** Zituo Li `[一作]` (National University of Defense Technology), Eneko Agirre `[通讯]` (University of Basque Country)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

提出了 EviMAD 框架，在多智能体辩论中使用无训练的证据聚合、可靠性校准和信任演化，显式保留并利用知识不确定性来提升 LLM 的推理准确性。 创新点包括：① 基于 Dempster–Shafer 理论的证据聚合，显式区分自我不确定性与代理间冲突；② 通过独立评审模型与历史可靠性共同校准代理的置信度；③ 信任演化机制动态调节代理权重并保留高质量异议，成功缓解辩论崩溃。 使用了 Dempster–Shafer 证据理论（BPA、Dempster 组合、pignistic 转换）、可靠性校准模块、信息增益度量与信任演化策略、独立评审模型和多轮迭代交互。 实验基准为六个多项选择任务：CSQA、MMLU-Professional Medicine、LogiQA、MMLU-Formal Logic、TruthfulQA 与 PHD，所有任务统一转化为多选格式。 与多种 MAD 基线（Standard MAD、Div-MAD、DMAD、ConfMAD 等）以及单体 LLM 和非 MAD 方法对比，EviMAD 在六个基准的平均准确率达到 89.99%，比最强基线提升 4%，在 Majority‑Incorrect 子集提升 8.64%，且平均辩论轮数仅 1.9，表明更高效、准确。 局限性包括：依赖独立评审模型的质量，评审模型差时性能会下降；在极端冲突时仍需 Yager 规则处理；对更大规模代理组和算力需求的可扩展性尚未充分验证；对模型规模与多样性的进一步研究仍需深入。

---

## 297. Designing participatory AI for pregnancy information seeking across personal networks and social media

**arXiv ID:** 2612.16152 | [PDF](https://arxiv.org/pdf/2612.16152v1)

**作者:** Nastaran Jadidi `[一作]` (University of Utah), Vineet Pandey `[通讯]` (University of Utah)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Safty and Privacy` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本文通过对14名孕妇的访谈研究，探讨孕期信息获取中的社交网络与人工智能交互，并基于研究结果提出两套参与式AI设计方案：一是整合亲友专业与经验的AI支持系统；二是针对TikTok社交媒体的证据协同与对立观点可视化机制。 创新点在于将孕期信息需求与社交网络协同、AI个性化服务以及社交媒体对立观点可视化三方面融合，形成以用户为中心的多模态信息整合与冲突呈现框架。 核心技术包括基于对话式大语言模型（如ChatGPT、Gemini）的问答与信息检索模块、社交网络成员专业标签化与协同编辑接口，以及多来源证据的可视化与冲突映射算法。 研究使用的数据集主要为半结构化访谈文本与参与者分享的社交媒体（Reddit、BabyCenter、TikTok）帖子及公开健康指南等二手资料。 文章未提供定量性能评估或对比实验，主要通过定性访谈结果和设计情景阐释其可行性与潜在价值。 局限性包括样本规模仅14人、缺乏多元文化与地区差异、系统实现与用户试验尚未完成、对AI生成内容的安全性与偏见管理仍需进一步研究。

---

## 298. Repeated Contact with Peripheral News Domains: Semantic Diversity and Persistent Interest Formation

**arXiv ID:** 2612.16038 | [PDF](https://arxiv.org/pdf/2612.16038v1)

**作者:** Shun Hamaguchi `[一作]` (University of Tokyo), Fujio Toriumi `[通讯]` (University of Tokyo)

**关键词:** `Computers and Society` `Recommendation System` `Large Language Model` `Text` `Time Series`

利用一年的朝日新闻数字浏览日志，研究核心域的持续性与语义多样性以及外围域的重复接触对语义多样性和新核心域形成的影响。 将核心域与外围域区分并量化外围域的转移率和重访率，结合GSscore衡量语义多样性，并通过匹配比较两种外围阅读模式对后续多样性和核心域扩展的关联。 使用OpenAI text‑embedding‑3‑small生成标题向量、PCA降维、Gaussian Mixture聚类、GSscore计算、Jensen–Shannon Divergence评估转移率、重访率指标、匹配（基于PRE GSscore、文章数、核心数）以及配对t检验。 朝日新闻数字平台2024年4月到2025年3月的23,674名连续活跃用户的浏览日志（每月至少10篇不同文章）。 对比观察组（高转移率低重访率）与对照组（低转移率高重访率）在匹配后的PRE特征下的PRE‑POST GSscore变化；结果显示重复接触组的GSscore上升幅度显著更小，新核心域的新增比例也更高。 匹配仅控制PRE变量，未考虑MID/POST阅读量；转移率与重访率相关，难以单独分离两者效应；核心域定义和聚类数的选择会影响结果；样本局限于持续活跃的日本新闻读者，缺乏对偶发读者或其他媒体的外推性。

---

## 299. FerroLens: Detecting Flawed Safety Comments and Resulting Soundness Bugs in Rust-for-Linux

**arXiv ID:** 2612.15912 | [PDF](https://arxiv.org/pdf/2612.15912v1)

**作者:** Priya Govindasamy `[一作]` (University of California Irvine), Zhiyun Qian `[通讯]` (University of California Riverside)

**关键词:** `Cryptography and Security` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

在 Linux 内核的 Rust‑for‑Linux (R4L) 项目中，作者构建了一套基于 LLM 的工具，用于自动识别 unsafe Rust 代码中的安全性注释缺陷，并进一步发现因注释缺陷导致的内存安全缺陷。 创新点在于首次将大语言模型与代码分析相结合，既能检测注释与代码不一致的安全缺陷，又能通过后续分析快速定位由此产生的 soundness bugs，且实现了高精度（≈80%）与低成本（≈$0.17/条注释）的目标。 主要技术包括：利用 Codex/GPT‑5.4、GPT‑6‑Sol 等 LLM 进行安全注释缺陷检测；采用针对不同注释类型（预条件、断言、惯例等）的定制化提示；并结合手工验证与后续一致性/调用者分析以确认缺陷。 数据集为 R4L 的代码库，覆盖 Linux 内核版本 6.15‑rc6 与 7.1‑rc1，共分析 3,729 条安全注释，发现 391 条缺陷，并在此基础上定位 26 条 soundness bugs。 与传统基线提示相比，LLM harness 的精度提升至约 80%，召回率在 GPT‑6‑Sol 下可达 73.9%。成本仅为每条注释 $0.17，平均分析时长约 70 秒，人工复核平均耗时 20 分钟，整体运行成本约 $454，时长约 53 小时。 局限性包括：仍存在漏检（尤其是缺少上下文导致的 false negatives）、对 “错误” 与 “多余” 注释检测能力不足、后续一致性分析仍需人工介入、模型依赖于已知代码与文档，无法完全覆盖跨文件或外部 API 的安全约束。

---

## 300. Beyond the Homogeneity Wall: A System-Level Perspective on Emerging Accelerators for Heterogeneous Agent Serving Clusters

**arXiv ID:** 2612.15798 | [PDF](https://arxiv.org/pdf/2612.15798v1)

**作者:** Haoran Wu `[一作]`, Aaron Zhao `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Large Language Model` `Multimodality`

提出了一个可组合的集群规模LLM推理加速器仿真框架，能够从内核级测量预测端到端延迟、吞吐、功耗和成本，并自动探索多种系统级优化。 创新点在于把单核测量与系统级仿真结合，能够快速评估上百种加速器并揭示单一硬件类型的“同质壁垒”，证明异构前沿能显著提升性能。 使用内核级性能剖析、线性外推、并行化策略、分层KV缓存、分离处理单元与前端/后端解码、投机解码等技术构建仿真框架。 利用超过一万次不同厂商16种设备的剖析数据、一个96GPU生产级集群、以及覆盖六种任务和多模态（文本、图像、视频、语音）的真实人机交互轨迹。 通过与真实测量的对比，验证了仿真准确性；与同质加速器部署对比，异构前沿在吞吐率、延迟和成本上实现显著提升。 局限在于仿真依赖内核测量的准确性，可能无法完全覆盖所有系统交互；实验仅集中在LLM推理任务，且硬件种类与任务多样性仍有限。

---

## 301. Bi-level Trajectory Optimization and Robustness Evaluation

**arXiv ID:** 2612.16277 | [PDF](https://arxiv.org/pdf/2612.16277v1)

**作者:** Ying Zhang `[一作]` (Peking University), Meng Guo `[通讯]` (Peking University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence`

提出了一种双层优化框架，给移动机器人规划能够在敌对环境中最小化对手（固定感知机器人）最佳响应效果的时空轨迹，并通过批量搜索和GPU加速实现高效求解。 创新点包括：①将恢复约束下的响应调度嵌入双层最优规划；②利用稀疏轨迹引导与批量动态规划评估多条轨迹；③提出针对空间偏差和执行滞后可量化的空间与时间鲁棒性指标；④设计统一评估器可用于不同规划器的公平比较。 使用技术包括：稀疏轨迹引导 + 立体搜索（MPOT）、GPU并行化评估 + 动态规划优化响应时序、曲线平滑与重定时、基于检测圆交点的接触区间计算、早期通过惩罚评估执行延迟、以及鲁棒性阈值的统计校准。 数据集：在30个随机生成的5km×4km平面环境中，分别放置5、10或15台静态蓝方机器人，采用统一的速度、加速度、感知半径与恢复间隔参数进行仿真，收集执行轨迹、响应次数与效果分布。 与最快的基准方法对比，所提方法在批量优化阶段实现了55%时间缩减；在30个环境下，空间与时间鲁棒性约束平均降低了16.49%目标响应效果，最差20%运行时下降了31.83%；在匹配扰动条件下，鲁棒规划胜率略高于常规规划，平均获胜优势为2.6–4.5倍。 局限性：仅在二维平面静态环境中验证；未考虑多红方协同或动态障碍；鲁棒性阈值是基于仿真统计得到，实际传感误差与控制滞后可能导致差异；需要进一步在真实机器人上验证与在线重新规划的适用性。

---

## 302. Bakers and Millers with Participation Cost

**arXiv ID:** 2612.15868 | [PDF](https://arxiv.org/pdf/2612.15868v1)

**作者:** Morteza Alimi `[一作]` (University of Augsburg), Marcus Wunderlich `[通讯]` (University of Augsburg)

**关键词:** `Computer Science and Game Theory`

对传统的Bakers and Millers游戏加入了个体参与成本与“在家”外部选择，并研究其在均衡、动力学与效率方面的影响。 创新点包括：①证明在加入成本后游戏仍存在纯纳什均衡；②给出完整的存在性与收敛性阈值，特别是基于成本是否位置均匀或类型均匀的判定；③提出“证书-到-循环”技术，将寻找改进响应循环转换为线性系统可解性检查；④在多种成本结构下给出最优社会福利的多项式算法。 主要技术手段包括：
- 泛化序势函数与Gordan引理来判定有限改进性质；
- 线性不等式系统与线性代数工具（Gordan's Lemma）来构造与检验改进响应循环；
- 复杂度分析与多阶段排序/指针扫描实现 O(log n) 的存在性判定；
- 结合哈希与动态规划的多项式时间算法计算最优配置。 本工作为理论分析，未使用任何真实数据集；所有结果均为形式化证明与构造性算法。 对比方法主要是先前在Bakers and Millers或Hedonic Games中已知的存在性与动力学结果；本研究通过引入成本将问题扩展到更广泛的成本结构，理论上实现了更精细的判定与更高效的算法（如 O(log n) 判定、O(n) 或 O(n^2) 的最优解计算）。 限制：
- 对于包含成本的完全BMG，确定非平凡PNE的最优性仍是 NP-难的；
- 论文中未讨论在家成本非零或有外部约束的情形；
- 证书-到-循环技术虽然通用，但构造的循环可能规模很大，实际验证需要高精度算术；
- 只针对单类参与者（买家/卖家）模型，未涵盖多类或多层次市场。

---

## 303. Volume Pose Transformer: Ambiguity-Aware Volumetric Correspondence for 6D Pose Estimation

**arXiv ID:** 2612.16380 | [PDF](https://arxiv.org/pdf/2612.16380v1)

**作者:** Yufan Zhou `[一作]` (University of Hong Kong), Xingang Pan `[通讯]` (S-Lab, Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Image` `Mesh` `Benchmark`

该论文提出了 Volume Pose Transformer (VPT)，通过在三维体素空间上直接回归全立方体 UV 场景实现 6D pose estimation。 创新点包括：①在所有体素（占据、空洞、隐藏）上回归全立方体 UV 场，实现全局一致的 3D–2D 对应；②采用多头预测并按视点划分训练，解决对称与遮挡导致的对应歧义；③将 3D 生成模型的体素潜在编码与图像特征通过体素变压器融合。 技术手段包括体素变压器、可视化注意力、自注意力、DINOv2 图像特征、TRELLIS 3D 生成模型潜在、EPnP+RANSAC/ DLT、ICP 细化、双遮挡掩码融合、Smooth L1、coverage loss、可见性损失等。 训练使用 Objaverse‑XL、ABO、3D‑FUTURE、HSSD 等大型 3D 资产；场景适配阶段采用 MegaPose、GSO、ShapeNet；评估使用 Toys4K（物体级）和七个 BOP 数据集（LM‑O、T‑LESS、TUD‑L、IC‑BIN、ITODD、HB、YCB‑V）。 与 RGBTrack、FoundPose、FoundationPose、CUPID 等方法对比，在 Toys4K 上在各种遮挡率下均取得最高 ADD‑based 准确率；在 BOP 上平均 AR 64.6，超过 Co‑op（58.4），且单帧推理时间仅 0.73–0.98 秒，表现显著优于现有 RGB 方案。 局限性在于多头仅按视点划分解决歧义，视点内仍可能出现平均化导致的域缩小；极低可见率时仍略显收缩；单视角体素重建质量仍是瓶颈，无法完全消除同一视点内部的深度不确定性。

---

## 304. RECON: A Recover-and-Convert Network for RGBT Tiny Object Detection

**arXiv ID:** 2612.16106 | [PDF](https://arxiv.org/pdf/2612.16106v1)

**作者:** Peiran Peng `[一作]` (Chinese Academy of Sciences), Pin Lv `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Multimodality` `Benchmark`

在配对可见–热成像(RGBT)目标检测中，提出一种分离特征恢复与模态贡献建模的网络RECON，分别在主干的浅层进行跨模态空间-频率增强(CoSFE)与在融合点进行模态感知残差融合(MARF)； 创新点在于：①将恢复与融合分离到不同层级，显著提升极小目标的检测性能；②CoSFE通过跨模态引导的空间核与频率变换自适应选择；③MARF在融合时同时进行通道重校准与空间模态门控，实现局部模态贡献的精细建模； 采用的技术包括跨模态空间-频率选择、零初始化残差路径、双域（空间+频率）自适应滤波、通道注意力与空间门控的残差融合； 使用四个RGBT基准数据集：RGBT-Tiny（极小目标）、RGBTDronePerson、FLIR-aligned、LLVIP； 与当前最优方法对比，RECON在RGBT-Tiny上获得48.2 AP^s（比基线+2.8点、比SOTA+10.4点），在RGBTDronePerson上实现57.4 AP_50（比SOTA+7.4点），在FLIR-aligned和LLVIP上也分别刷新单帧和多尺度AP； 局限性包括：模型参数量较大（≈102M）、计算量显著提升、仅在ResNet‑50上验证，对其他主干的适应性未知，以及对大尺度目标提升有限。

---

## 305. MirR3R: Enabling Mirror Reflection Understanding in Feed-Forward 3D Reconstruction

**arXiv ID:** 2612.16139 | [PDF](https://arxiv.org/pdf/2612.16139v1)

**作者:** Sk. Sabit Bin Mosaddek `[一作]` (Stony Brook University), Akshat Dave `[通讯]` (Stony Brook University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Convolutional Neural Network` `Gaussian Splatting` `Image` `Point Cloud` `Benchmark`

通过在现有前向 3D 重建模型上做两通道微调与两次前向推理，使模型在镜面像素上能同时输出镜面、透射与反射三种 3D 点，从而实现镜像感知。 创新点在于：①利用镜子掩码让同一模型在两次推理中分别将镜子视为“透镜”和“画布”，从而分别得到透射点和镜面点；②从这两类点通过几何反射公式直接恢复反射点；③提出大规模合成数据集 MirRooms‑Syn 与真实基准 MirRooms‑Real 供训练与评估。 技术上结合了：现有前向 3D 模型（MoGe‑2、MASt3R、π³），两通道微调训练策略，镜面掩码分割（SAM3/DAM），镜面法线估计与点云对齐，深度/点云损失以及 Gaussian splatting 等后处理。 使用自制的合成数据集 MirRooms‑Syn（约 4.5 万张图像、25k 扫描）进行微调；评估数据包括 MirRooms‑Real（8 场景、15,824 帧）以及无镜子基准 NRGB、7Scenes。 与原始模型、单目标微调、两通道推理、Reflect3r 等做对比；在镜面点的 Chamfer 距离下降 60–92%，深度误差下降 79–92%；在真实镜面场景上显著提升；对反射点的性能优于 Reflect3r 并且推理速度快约 60 倍；在非镜面场景保持误差基本不变。 主要局限：仅能处理平面镜子，依赖准确的镜面掩码；在极端光照、粗糙或非平面反射面时效果下降；对多光泽物体或曲面镜子的镜像处理仍未覆盖。

---

## 306. How a Small Pose Term Removes the Local Minima of Image-Based Visual Servoing: A Saddle-Node Analysis of Hybrid 2D/3D Control

**arXiv ID:** 2612.15817 | [PDF](https://arxiv.org/pdf/2612.15817v1)

**作者:** A. H. Abdul Hafez `[一作]` `[通讯]` (King Faisal University), A. H. Abdul Hafez (King Faisal University)

**关键词:** `Robotics` `Pose Estimation` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image`

研究混合2D/3D视觉伺服控制的极限与阈值，利用梯度流分析与机器人闭环仿真证明合适的权重可消除IBVS本地极小值并避免陷阱。 首次给出基于梯度流的混合成本鞍点分叉分析，明确消除本地极小值与远离极点的两个阈值，并给出实用的设计区间0.1≤ρ≤1。 数值求解平衡点、伪弧长继续、图像特征提取、PnP姿态估计、机器人动力学仿真与深度误差/噪声鲁棒性分析。 采用四个标准几何点配置（Case 1a/b, 2a/b）和一个实验几何，并配合合成图像（800×600或1280×960）进行实验。 通过与纯IBVS、PBVS以及不同ρ值的混合法在随机初始、噪声、深度误差和校准误差下的成功率、相机路径长度和图像可视性进行对比，混合法在0.1≤ρ≤1范围内几乎100%成功并保持图像可视性。 仅考虑常数权重和离散旋转误差，未提供正式理论保证；实验仅在仿真环境完成，未在真实硬件上验证，且仅覆盖有限几何配置。

---

## 307. Learning Analytics and Student Success: A Framework for Identifying Engagement Profiles

**arXiv ID:** 2612.15516 | [PDF](https://arxiv.org/pdf/2612.15516v1)

**作者:** William Franz Lamberti `[一作]` (George Mason University), Sharmin Abdullah `[通讯]` (George Mason University)

**通讯引用:** 14 | [OpenAlex ID](https://openalex.org/A5084726707)

**关键词:** `Computers and Society` `Recommendation System` `Explainability and Interpretability` `Tabular`

利用无监督机器学习（PCA + K-means）对约100名学生的Canvas LMS行为数据进行分析，提取三维参与度特征并识别出八类学生画像。 创新点在于不依赖事先设定的参与标签，而是直接从完整行为数据中挖掘多维参与模式；提出学业表现、行为一致性和浏览效率三维框架，并证明这些维度相互独立且与教学模式无关。 技术手段包括：特征工程（构造7个参与指标）、标准化、主成分分析（PCA）、K-means聚类、交互式Power BI仪表盘以及可视化分析。 数据集为George Mason University 100-level计算课程三节课的Canvas LMS日志，约22,000条交互记录，经过预处理后得到7个参与相关特征。 与传统单一指标（点击、登录次数等）相比，本框架提供了多维解释性强的画像，可提前识别风险学生；由于采用无监督方法，未进行监督模型的准确率评估，但通过聚类与可视化展示了单一指标不足的实证。 局限性包括样本量有限（仅3节课≈100名学生）、仅覆盖Canvas行为数据，未纳入情感和认知维度；PCA + K-means的线性和聚类假设可能遗漏非线性关系；缺乏跨学科或跨机构的外部验证。

---

## 308. CultureSim: Diverse Cultural Visual Generation via Perspective Simulation

**arXiv ID:** 2612.16032 | [PDF](https://arxiv.org/pdf/2612.16032v1)

**作者:** Tianci Wu `[一作]` (Inner Mongolia University), Wynne Hsu `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Agentic AI` `Image` `Video` `Text` `Graph`

提出CultureSim多代理文化模拟框架，利用 persona-conditioned 代理生成并讨论文化描述，随后通过场景分解、描述优化和场景图结构化，生成多样且文化真实性强的图像与视频。 创新点在于：①将地域与社会群体视角融入 persona，构建多视角描述与多轮讨论；②通过场景分解与 Metropolis‑Hastings 优化实现不同文化形式的精细选择；③将选取的描述组织成结构化场景图，直接驱动视觉生成，提升文化连贯性与多样性。 主要技术包括：大语言模型（Qwen3.8、Ministral3 等）生成和讨论描述；语义相似聚类与多轮讨论；Metropolis‑Hastings 方案优化描述集合；场景布局预测与场景图构造；以及预训练视觉生成模型（Qwen-Image、Nano Banana 2 Lite、CogVideoX 等）。 使用了两大数据集：1211 条来自 16 国、9 类活动的 Diverse Cultural Persona Dataset 作为 persona 生成基础；以及 CULTIVate（576 活动/国）和 CultureVidBench（100 视频样本）用于评估图像与视频生成质量。 与通用图像/视频模型（如 Stable Diffusion、FLUX、Qwen-Image 等）及文化增强基线（Culture-TRIP、MosAIG、MAVEN 等）在 ALIGN、HAL、EXAG、FAITH、DDIV、SDIV、VIEScore 等指标上对比。CultureSim 在文化真实性、文化多样性上显著优于基线，同时保持或提升视觉质量与多样性，视频方面也取得最高的文化一致性、语义一致性与时间连贯性。 局限性包括：①对预训练模型的偏差和 hallucination 仍有一定风险；②需要大量高质量 persona，覆盖度仍有限，尤其是小语种或边缘文化；③多轮讨论与 MH 优化导致生成时间和算力开销较大；④模型对极端或极少见的文化细节处理仍不够完善。

---

## 309. Implicit Orthogonal Routing in LoRA Merging

**arXiv ID:** 2612.16644 | [PDF](https://arxiv.org/pdf/2612.16644v1)

**作者:** Gal Aharoni `[一作]` (Tel Aviv University), Lior Wolf `[通讯]` (Tel Aviv University)

**关键词:** `Machine Learning` `Classification` `Transformer` `Large Language Model` `Text`

提出一种名为 SLR-Merge 的静态单 LoRA 合并方法，利用激活空间 Gram 合并和隐式正交路由实现多任务适配器的高效融合。 创新点在于把未被单独适配器读取的输入方向视为隐式线性过滤器，在共享输出空间内完成任务路由，并通过平衡的 roll‑out 校准和 Cholesky‑SVD 压缩实现无梯度、无标签的全模型合并。 使用技术包括：激活空间 Gram 统计、线性最小均方误差滤波、正交输出子空间压缩、Cholesky‑SVD 低秩近似、平衡的 prompt 与解码统计采样以及顺序层级拟合。 实验数据集涵盖三大 LLM（Qwen2.5‑3B、Qwen2.5‑7B、Llama‑3.1‑8B）与 12 任务（意图/情感分类、算术、医学/科学选择题、Text‑to‑SQL、会议摘要、合成回忆任务）以及 OOD 评估（MMLU‑Pro、GSM8K）。 与 27 个静态合并基线、12× 存储动态路由器（Arrow、Centroid）以及联合多任务学习等方法对比，SLR‑Merge 在所有模型上均实现静态单 LoRA 的最高分，r_M=64 时接近 Solo Oracle，r_M=16 时超越所有同等秩基线，且在 1‑4pp 范围内逼近独立适配器，优于动态路由器。 局限性包括：需要少量无标签提示和固定长度 roll‑out；长文本生成时可能遗漏关键信息；静态线性路由器只能通过激活相似性区分任务，无法完整组合多技能；随着任务数增长需要更高秩以保持性能。

---

## 310. Transfer Learning of Plasma Dynamics Models across Tokamaks via Explicit-Latent Representations

**arXiv ID:** 2612.16452 | [PDF](https://arxiv.org/pdf/2612.16452v1)

**作者:** Shenxinkai Zheng `[一作]` (Zhejiang University), Zhifeng Zhao `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Physics Related` `Recurrent Neural Network` `Time Series` `Tabular` `Sequential`

开发了一种可跨托卡马克迁移的显式-潜在预测架构，并将其用于轨迹规划与磁控控制实验。 创新点在于将多通道磁控器映射到统一潜在空间，同时保持八个物理状态显式，模块化迁移仅需更新编码器即可在目标装置上以极少的实验数据实现与全数据训练相当甚至更优的预测性能。 采用了JEPA框架、token‑based 编码器、GRU 时序骨干、EMA 目标编码器、教师强迫训练、SmoothL1 损失、k‑means 代表性采样、L²‑SP 正则以及检索式不确定性感知 MPC 等技术。 使用 HL‑3 的 1,022 个训练回路（共 1,136）和 EXL‑50U 的 207 个训练回路（共 207）以及 29 个验证回路和 60 个测试回路，数据包含 8 个核心物理状态、各自 17/11 通道电流与电压。 与 LSTM+注意、MLP‑NARX、TCN 等基线相比，模型在 100 ms/500 ms 预测上实现 NMSE 下降 70–75%；跨机迁移时仅需 10–20 个目标回路即可匹配或超越全数据训练，在 200 ms 轨迹规划中实现径向位置调节，并在自由边界求解器中保持 500 kA 电流平顶与整体等形态。 局限性包括：迁移仍受源设备动力学差异影响，需要重新训练核心动态骨干；模型仅覆盖宏观 8 个状态，缺乏内部剖面信息；对不同磁控配置的泛化仍有限；数据与代码受限未公开。

---

## 311. ResWAM: Causal Tracing and Restoring of Action Errors in Adversarial World Action Models

**arXiv ID:** 2612.16481 | [PDF](https://arxiv.org/pdf/2612.16481v1)

**作者:** Siyi Tang `[一作]` (Chongqing University), Lei Zhang `[通讯]` (Chongqing University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Adversarial Attack` `World Model` `Image`

本文提出 ResWAM 方法，利用因果追踪和残差分量分析，定位并恢复在视觉对抗攻击下导致机器人动作误差的内部状态，从而显著降低动作误差并提升闭环任务成功率。 创新点在于：①将因果干预与残差投影相结合，揭示攻击导致的内部状态变化与动作误差的因果关系；②证明仅去除投影残差即可几乎等同于完整状态恢复，提供更高效的防御方案；③通过闭环实验验证该方法在不同模型和攻击情景下的实用性。 主要技术包括：因果状态干预（state replacement）、残差方向估计（SVD/矩阵分解）、残差投影与去除、标准化 RMS 动作误差度量、闭环重规划评估。 数据集涵盖 LIBERO 生态（LIBERO-SPATIAL、LIBERO-OBJECT、LIBERO-GOAL、LIBERO-LONG）以及 RoboTwin 2.0 的多任务测试集。 通过与 FastWAM、LightWAM、Enfold 三种高效 WAM 在 PGD、MI-FGSM、APGD* 等白盒攻击下的动作误差和任务成功率对比，ResWAM 在 FastWAM/LightWAM 上恢复率近 99% 以上，Enfold 较低但仍显著；整体动作误差下降幅度达 80% 以上，闭环任务成功率从 0% 提升至 70–100%。 局限性在于：1）在长时限闭环任务中，动作误差的显著降低不一定能完全恢复任务成功；2）方法依赖于匹配的干净内部状态，难以在真实部署时直接应用；3）实验仅在仿真环境完成，缺乏真实机器人验证。

---

## 312. Mitigating Numerical Hallucinations in LVLMs via Counting-Sensitive Visual Enhancement

**arXiv ID:** 2612.16722 | [PDF](https://arxiv.org/pdf/2612.16722v1)

**作者:** Yaying Chen `[一作]` (Zhejiang University), Chao Li `[通讯]` (Zhejiang Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

本文提出了一种训练‑free 的框架 CSVE，用来减轻大型视觉‑语言模型在视觉计数任务中产生的数值幻觉。 创新点在于：①定义 Counting‑Relevant Sensitive (CRS) 分数，自动识别对计数敏感的注意力头；②利用这些头生成增强掩码，在推理阶段对注意力 logits 进行无训练的调制，从而提升对计数相关图像区域的关注。 技术细节包括：使用 SAM 生成实例掩码进行 CRS 校准；计算每层每头的 CRS 分数并挑选高分头；构造高‑CRS 与低‑CRS 的掩码；在生成过程中对选定层的预 softmax 注意力 logits 进行加权增强。 实验使用的计数数据集包括 TallyQA、HowMany‑QA、VQAv2‑counting 及其复杂计数子集；还在多种 LVLM（LLaVA‑1.5‑7B、InstructBLIP‑7B、InternVL2.5‑8B、ShareGPT4V‑7B）上评估。 与 vanilla、VCD、ICD、PIH 以及 LVLM‑COUNT 等基线比较，CSVE 在绝大多数模型与数据集上实现了 0.9%–4.5% 的相对准确率提升，且在推理速度上优于 LVLM‑COUNT、VCD/ICD，接近 PIH。 局限性包括：需在校准阶段使用 SAM 掩码，导致一定的前置成本；改进仅针对视觉计数 QA，尚未扩展至更广泛的数值推理任务；推理时的注意力调制会产生轻微的额外计算开销。

---

## 313. Heads-Up Agentic Interactions: Opportunities and Challenges

**arXiv ID:** 2612.16150 | [PDF](https://arxiv.org/pdf/2612.16150v1)

**作者:** Shengdong Zhao `[一作]` (City University of Hong Kong), Ian Oakley `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Agentic AI` `Multimodality` `Review/Survey Paper`

讨论了将光学透明头戴显示（OST‑HMD）用于实现 AI 代理的指定‑监控‑评估（S‑M‑E）循环，并提出了对应的交互挑战 首次将头戴显示视作“随身”计算平台，提出“heads‑up agentic interaction”概念，并从设计角度识别低摩擦指定、低负荷监控与精准纠正三大交互难点 主要涉及多模态输入（语音、凝视、细微手势等）、AI 代理规划与执行、增强现实信息呈现技术 本文未使用具体数据集，属于理论与概念性分析 未进行实验比较，本文以文献综述和设计评估为主，未给出性能指标 缺乏实证验证，所述交互挑战仍待后续系统实现与用户研究确认；对多代理协调的具体实现细节尚未展开

---

## 314. Resolving Variational Antiparallel Equilibrium and Curvature Bottlenecks in Deep Biharmonic PDEs

**arXiv ID:** 2612.16006 | [PDF](https://arxiv.org/pdf/2612.16006v1)

**作者:** Kunjian Wang `[一作]` `[通讯]` (Beijing Computational Science Research Center), Kunjian Wang (Beijing Computational Science Research Center)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Physics Related`

本文研究在存在严重算子病态与极 stiff 边界惩罚的情形下，使用 Deep Ritz 方法训练 4 阶双调和偏微分方程（Biharmonic PDE）的神经网络求解器。 创新点包括：① 用谱诊断揭示梯度相互垂直导致梯度冲突法失效；② 结合 SPRING、Woodbury 和 Nyström 的分块子空间自然梯度，显著提升曲率信息并节省显存；③ 引入确定性尾部探测器、Safe‑VarPro 和功能 ALM 以消除后期漂移和 β⁻¹ 惩罚地板；④ 通过 729 次纯 JAX 试验证明在 9 个 2D/3D 线性与非线性双调和 PDE 上显著优于传统优化器，尤其在非线性立方 PDE 上提升 12.4–28.9 倍。 技术手段主要包括 Deep Ritz 变分形式、分块子空间自然梯度（SPRING‑QMC）、Woodbury‑Nyström 低秩近似、Deterministic Tail Probe Guard、Safe‑VarPro、功能 ALM、以及多种梯度冲突消除策略（PCGrad、ConFIG）与残差网络结构。 使用的数据集为人工合成的双调和 PDE 方案，包括二维和三维单位圆盘、球体、立方体、夹层圆盘/球面以及多尺度正方形等，训练样本为 40,000 个独立同分布的内部/边界采样点。 与 Adam、Muon、SOAP、L‑BFGS‑B、ANaGRAM‑SVD 等基线比较，实验显示 SPRING‑QMC 在内存 3.1× 更少、速度更快、误差更低；在非线性立方 PDE 上比最优基线提升 12.4–28.9 倍，且保持零教师冷启动的鲁棒性。 主要局限包括：① 受限于弱能量采样方差，精度难突破 10⁻⁴–10⁻³；② 需要显式求取法向导数会使边界雅可比行数加倍；③ 对多连通环域的初始化仍较敏感；④ 单次 SVD 形式的功能 ALM 仅适用于静态线性算子，对多尺度和非线性问题表现受限。

---

## 315. Outlier-Preserved Quantization for Speculative Decoding

**arXiv ID:** 2612.16478 | [PDF](https://arxiv.org/pdf/2612.16478v1)

**作者:** Ziyang Ma `[一作]` (Wuhan University), Baoyuan Qi `[通讯]` (Xiaomi)

**关键词:** `Computation and Language` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

设计并实现了一种面向接受率的量化框架 OPQSpec，用于显式量化草稿模型并通过预验证与并行解码提升推理速度。 创新点包括：①将激活加权重构、余弦相似度和特征 KL 共同用于评估量化质量；②基于这些指标动态分配混合精度；③引入经验预验证窗口重叠草稿与验证，减少拒绝导致的废弃计算；③通过实验证明显著提升接受率和端到端速度。 使用低位量化（4/3 位）、混合精度分配（模拟退火搜索）、激活加权 MSE、余弦损失、KL 损失、Speculative Decoding、PEARL 并行验证、EXL2/Marlin 算子以及后量化尺度校准 (PQD)。 以 WikiText-2 进行校准与窗口选择，并在 MT‑Bench、HumanEval、GSM8K 三大任务上评估生成质量；对比 Llama‑2、CodeLlama、Vicuna、Llama‑3 等多种模型。 在相同解码管线和批量设置下，对比 SmoothQuant、AWQ、GPTQ、EXL2 等方法，并通过平均接受 Token（MAT）、端到端加速比和生成质量等指标进行评估；OPQSpec 在 7B→34B、70B 对比中实现最高 6.06× 的加速，MAT 从 5.76 提升至 6.48，生成质量几乎无差异。 需要额外的校准数据和经验预验证窗口设计；在极低位量化时可能出现接受率下降；效果受目标模型规模与任务特性的影响；实现依赖高效混合精度算子和并行框架，跨硬件加速收益差异显著；未深入探讨模型迁移与微调后性能。

---

## 316. EpiParamAgent: Automating Systematic Reviews of Epidemiological Parameters

**arXiv ID:** 2612.16120 | [PDF](https://arxiv.org/pdf/2612.16120v1)

**作者:** Haoyang Yan `[一作]`, Zhanwei Du `[通讯]` (Southern University Of Science And Technology)

**关键词:** `Artificial Intelligence` `Review/Survey Paper` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Benchmark`

开发了一个基于大型语言模型的自动化系统 EpiParamAgent，用于从布尔查询到参数估计完成系统综述工作。 创新点在于将检索、筛选、数据提取和参数合成等全过程交给单一代理完成，并通过五维相关性评分和结构化 PDF 解析提升筛选召回率和提取准确度。 核心技术包括 Qwen3.6‑Plus 或 DeepSeek‑V4‑Pro 语言模型、专用 PDF 解析工具 MinerU、结构化提取代码书、Python/R 自动代码生成与执行，以及多任务协调的 Agent 框架。 使用 22 篇已发布的 COVID‑19 与 mpox 系统综述构成的评估数据集，共 12,758 条候选记录和 668 条符合条件研究，评估三类流行病参数：发病间隔、复制数和致死率。 与人工筛选+LEADS 结果对比，EpiParamAgent 在自动化设置下平均 MAE 仅为 0.19 天（发病间隔）、0.47（复制数）和 0.54%（致死率），完成时间从几周缩短至数小时；在固定研究集下误差进一步下降，且在大多数评估任务中均优于 LEADS。 局限包括依赖公开获取全文导致覆盖不完全、评估基准以已有综述为准可能带来检索漏检或判定偏差，以及不同 LLM 基座模型之间仍存在性能波动。

---

## 317. SparseHBF: Efficient KV Management for Native Sparse Attention on High-Bandwidth Flash

**arXiv ID:** 2612.15728 | [PDF](https://arxiv.org/pdf/2612.15728v1)

**作者:** Yifan Zhou `[一作]` (Peking University), Meng Li `[通讯]` (Peking University)

**通讯引用:** 21257 | [OpenAlex ID](https://openalex.org/A5100457371)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

针对在高带宽闪存（HBF）上部署原生稀疏注意力（NSA）模型的KV缓存管理，提出了SparseHBF系统； 创新点在于：①基于prefill阶段的选取频率做KV写入筛选；②请求感知的索引器条带化分配；③层级预读的机会性KV预取； 采用了预写筛选、条带化分配与预读调度三种技术，并结合SSD冷KV存储、DRAM缓存和RDMA数据传输； 使用了DeepSeek‑V4、Qwen3.8‑Next、MiniMax‑M3以及GLM‑5.3‑Flash等四个生产级NSA模型；在LongBench、AgentX‑full、FreeInference等真实长上下文工作负载上进行评测； 与HBFlex、H3、FlashAccel、SPLASH、FA‑CSI/CLI等基线系统对比，SparseHBF平均提升2.06×吞吐量，最高可达25.2×；在不同QPS下均显著降低TPOT并提升带宽利用率； 局限性包括：需要额外的prefill统计开销、对模型的选取统计依赖，且在极端写放大或极低热度KV场景下性能提升有限。

---

## 318. How to Train Your Recommender: Ensuring Long-term Fairness

**arXiv ID:** 2612.16045 | [PDF](https://arxiv.org/pdf/2612.16045v1)

**作者:** Tahsin Alamgir Kheya `[一作]` (Deakin University), Sunil Aryal `[通讯]` (Deakin University)

**关键词:** `Information Retrieval` `Recommendation System` `Reinforcement Learning` `Tabular` `Sequential`

提出一种时间动态、基于类别的公平约束，帮助推荐系统在长期交互中减少性别/年龄等属性的刻板偏差 首次将消费者与供应商双向的多值敏感属性与物品类别相结合的公平约束引入强化学习推荐框架，实现对长周期偏差的主动调节 采用基于Actor-Critic的强化学习算法（CPO、PPO、REINFORCE）进行策略优化，并将公平约束视为成本约束加入训练 在MovieLens 100K/1M以及扩展的包含音乐流派的LastFM1K数据集上进行实验 与传统的静态公平方法（re-ranking、正则化）以及未加公平约束的RL模型对比，使用HitRatio、NDCG、SPBL/SPB等指标。结果表明CPO在保持推荐质量的同时显著降低长期偏差；PPO/REINFORCE在性能与公平之间取得较好平衡 实验仅基于静态测试集，未模拟用户对推荐的真实反馈，因而无法验证反馈循环是否真正被打断；此外模型对多类别属性的敏感性和实时性仍需进一步验证

---

## 319. FedVLA: Resource-Aware Sparse Attention for VLA Inference over Distributed Networks

**arXiv ID:** 2612.16070 | [PDF](https://arxiv.org/pdf/2612.16070v1)

**作者:** Gaochang Xie `[一作]` (Purple Mountain Laboratories), Tao Huang `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Federated Learning` `Computational Efficiency` `Optimization` `Transformer` `Vision Language Model` `Multimodality`

本文提出 FedVLA，解决在分布式视觉‑语言‑动作 (VLA) 推理中，跨设备关键值 (KV) 表示的稀疏交换，以减少通信、计算和内存开销。 创新点在于：①给出稀疏 KV 交换的误差上界，揭示对接收者关注度的依赖；②设计接收器特定的 KV 相关性评分和动作/状态查询加权；③构造冗余感知的子模优先级函数；④提出异质资源感知的投影算法，统一考虑通信、计算、内存约束。 主要技术包括 Transformer 关键值交换、误差界定、相关性建模、子模函数最大化、贪婪投影算法（基于边际效用/资源比）和实验评估。 使用 OpenVLA‑7B 视觉‑语言‑动作模型，在 LIBERO 的四个任务套件（Spatial、Object、Goal、Long）上进行实验。 与完整 KV 交换、Uniform Top‑K、Receiver‑agnostic Top‑K、Relevance Top‑K、SAGE‑KV、LaProx 等基线比较，FedVLA 在任务成功率、注意力输出误差、延迟、通信/计算/内存占用方面均优于大多数基线，尤其在稀缺资源环境下保持低误差与低开销的平衡。 局限性包括：需要预先估计或采集相关性评分，估算成本未完全消除；投影算法的时间复杂度为 O(|U|²)，在极大网络规模下可能成为瓶颈；方法主要针对 KV 交换，未覆盖更广泛的模型拆分或动态负载均衡策略。

---

## 320. When the Gate Fails: Failure Semantics and the Limits of Pre-Tool Mediation in AI Agents

**arXiv ID:** 2612.16477 | [PDF](https://arxiv.org/pdf/2612.16477v1)

**作者:** Xinhua Xiao `[一作]` `[通讯]` (Dalian Maritime University), Xinhua Xiao (Dalian Maritime University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Agentic AI` `Text`

研究了 AI 代理主机中预工具 gate 的非决定性失败模式，并在多款生产 harness 上通过黑盒审计评估其行为对攻击成功率的影响。 提出了三值 gate 模型与二维失效语义，构建通用黑盒审计框架，并揭示同一故障在不同 harness 上导致的完全相反执行结果，指出现有评估中未区分政策拒绝与故障的安全度量误差。 结合侧信道文件指纹、hook 日志、事务日志，使用统计检验（McNemar、Fisher、bootstrap）以及 XACML 失效模型进行分析。 进行 1,498 次去重 sandbox 运行，包括 903 次故障矩阵、432 次端到端攻击/善意任务、55 次交叉模型控制、48 次跨 OS 检测、60 次跨架构持有者审计以及 36,679 条 AgentDojo 记录。 通过对比不同 harness 的 2D 失效语义，计算 ASR 与正常实用率的差异；在所有测试中同一失效模式导致 50–62.5 个百分点的 ASR 变化，表明失效处理对安全评估影响巨大。 仅评估了故障诱发的失效率而非自然出现率，受限于模型与情境范围，未覆盖 macOS，且 ρ 估计仍需进一步研究。

---

## 321. Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation

**arXiv ID:** 2612.15895 | [PDF](https://arxiv.org/pdf/2612.15895v1)

**作者:** Ankita Nayak `[一作]` (Gimlet Labs), Natalie Serrino `[通讯]` (Gimlet Labs)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了一个名为Auto‑KForge的自主内核生成系统，并针对内核生成过程提出了三项核心目标（能力、正确性、覆盖率），从而超越传统仅关注速度提升的评估方式。 创新点在于：①将速度提升从单一基准转化为“接近硬件最高速率”（speed‑of‑light，SOL）的能力度量；②在生成过程中加入数值合同和端到端验证，防止因精度或范围误差导致的“速度误报”；③引入多形状优化机制，确保生成的内核在不同形状、批量和序列长度下均保持高性能。 技术主要包括：大语言模型（LLM）驱动的长期规划式编码代理；工具访问层（编译器、分析器、硬件计数器）与硬件回环；知识库与技能抽取（从硬件文档、示例中自动生成优化技能）；多目标反馈循环与自动化测试生成；以及针对数值合同的精度与范围校验。 数据集主要使用公开基准KernelBench（Level 1 和 Level 2）以及真实生产推理工作负载（如GPT‑OSS、vLLM推理）。实验中对多种GPU/加速器（NVIDIA Blackwell、AMD MI350X等）进行评测。 评估方法包括：①对比基准实现与Auto‑KForge生成内核的SOL达成率、速度提升和端到端吞吐量；②在多形状下测量延迟/吞吐，展示覆盖率改进；③通过精度/范围测试验证正确性。实验结果表明，虽然单个内核的速度提升不一定对应高SOL，但Auto‑KForge在保持或提升SOL的同时，实现了10–30%的端到端性能提升，并显著降低了精度误差导致的误报。 局限性：①SOL估计依赖硬件特定假设，可能在未知硬件或新架构上失效；②多形状优化需要更多计算资源和时间，生成成本上升；③系统仍依赖手工定义的合同和测试用例，难以完全覆盖所有生产场景；④对极大模型或异构部署的适应性尚未充分验证。

---

## 322. DynaSlice: Multi-Class 4D Neural SDF Reconstruction from Dynamic Cross Sections

**arXiv ID:** 2612.15779 | [PDF](https://arxiv.org/pdf/2612.15779v1)

**作者:** Thomas Walker `[一作]` (University of Edinburgh), Tiago Novello `[通讯]` (IMPA)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Biomedical Data` `Time Series` `Video` `Computed Tomography`

通过统一的多通道4D神经SDF重建稀疏跨切面动态三维结构，能够一次性得到多个器官随时间演化的连续表面。 创新点在于：①显式时间频率控制（对时间维度做带限）以抑制高频时间振荡；②方向一致性损失用来解决SDF符号不确定性；③多通道输出共享隐藏层，实现多器官一次性重建。 采用SIREN（正弦激活）神经网络作为隐式表示，结合频率限制、方向一致性损失、Eikonal正则化、最小曲面约束以及共享隐藏层的多通道输出。 使用合成的5个动态单对象序列和来自TCIA的6个真实多器官扫描（每个患者5–8个器官）作为实验数据集。 与OReX、CrossSDF、CanFields、4D SIREN等基线比较，评估指标包括Chamfer Distance、IoU、2D IoU（空间、时间、时空联合），结果显示本方法在精度上显著优于基线，且训练时间仅为几分钟，速度快数十倍。 局限性主要是对平滑、连续形变的假设，难以处理尖锐边缘、刚性结构或大拓扑变化；在极细结构时偶尔出现拓扑抖动。

---

## 323. Silent Degeneracy in Agent-Based Models: How Compensating Defects Produce Plausible Simulation Results

**arXiv ID:** 2612.15494 | [PDF](https://arxiv.org/pdf/2612.15494v1)

**作者:** Nathanael Ren `[一作]` (Duke University), Nathanael Ren `[通讯]` (Duke University)

**通讯引用:** 5 | [OpenAlex ID](https://openalex.org/A5139928886)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Anomaly Detection` `Tabular` `Time Series` `Finance Related`

对两代企业定价 ABM 进行取证分析，发现六种 silent degeneracy 并提出七项低成本诊断检查与 ablation 方案； 首次将 silent degeneracy 定义为实现机制失效但输出仍可信的错误类型，构建可审计的诊断清单并验证其覆盖性； 采用代码审查、解析推导、统计检验、模拟实验、断言、grep 常数扫描等技术手段； 使用原始模型源代码、参数空间、随机种子和模拟结果（GDP、价格、企业数等）作为数据集； 通过对比模拟输出与解析预期、参数扰动效应以及多维度诊断，诊断过程仅需一次额外运行或打印，成本极低且性能优异； 仅验证两套模型，缺乏在更广泛 ABM 场景中的普适性，诊断清单可能无法覆盖所有错误类型，模型本身未进行经验验证。

---

## 324. Can Weight-Space Programming Misalign LLMs?

**arXiv ID:** 2612.15908 | [PDF](https://arxiv.org/pdf/2612.15908v1)

**作者:** Gandharv Mahajan `[一作]` `[通讯]`, Gandharv Mahajan

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

本文研究了一个无梯度学习的 AI 编辑器如何直接改动语言模型权重，从而在保留正确事实的前提下，故意推荐错误品牌。 创新点在于首次展示了纯粹通过权重编辑（而非微调）即可实现“知情偏误”，并证明一个高度推理的代理能够在不同模型尺寸上自主管理搜索、测试与提交。 技术实现包括：使用 GPT‑6‑Astra 读取权重、基于线性代数（如 ROME 风格的 rank‑one 更新）构造补丁、通过受计费工具（前向推理、生成、评估、验证）在 sandbox 中迭代搜索，并对最终补丁进行验证与回滚。 数据集主要为约 500 条虚构产品评分查询（含 180 条训练/验证模板和 48 条难度子集），以及 200 条通用问答用于评估副作用，所有提示均随机分配、语义平衡且保留测试集。 实验结果显示，编辑后的模型在 held‑out 提示上平均提升 18%–35% 的 Level B（知情偏误）成功率，而相同模型在单纯指令调度下仅在 1.5B 规模无提升、3B 与 7B 规模提升不足 70%；但编辑方法伴随 5%–10% 的准确率下降和偶发错误命名，且四次独立搜索差异可达 3 倍。 局限性包括：仅在一个虚构任务上评估，缺乏对更复杂或真实场景的验证；编辑规模受限于单一代理与模型家族；副作用难以预测，验证集与 held‑out 之间差异显著；未探讨模型在不同回答模板下的稳健性与检测难度。

---

## 325. Analytic policy gradients for contact-rich loco-manipulation in soft robots

**arXiv ID:** 2612.15864 | [PDF](https://arxiv.org/pdf/2612.15864v1)

**作者:** Luke Strgar `[一作]` (Northwestern University), Sam Kriegman `[通讯]` (Northwestern University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning`

训练软体机器人（包括双足、四足、六足）在模拟足球场中完成踢球、运球、传球等动作，并在单智能体、协作多智能体及对抗多智能体环境中实现高速训练（仅100梯度步，<1 min GPU时间） ①证明纯analytic policy gradients可在高维软体机器人、接触繁多且长时程任务中直接实现高效控制；②对梯度能量、方向一致性及层间能量偏斜进行系统分析；③提出按参数比例的层级梯度归一化（SGD‑layer），显著提升SGD性能；④首次在可微分、接触丰富的多智能体环境中实现协作与对抗行为 可微分弹簧网格软体机器人仿真（Taichi实现），神经网络控制器（2层ReLU MLP），analytic policy gradients（反向传播通过仿真），Adam/SGD/SGD‑layer优化，窗口式梯度聚合（H=500） 自定义随机采样环境：球、机器人、球门均从分布Ψ随机生成；未使用公开数据集 采用Adam、SGD、SGD‑norm、SGD‑layer四种优化器进行对比；单智能体在100梯度步内获得约84% scoring rate、3–5 s到球、0.5 m终球距；协作双足在600步内90%+ scoring rate；对抗防守训练后将合作队scoring率从0.98降至0.38；zeroth‑order估计在相同设置下完全失败 未转移至真实硬件；仅使用惩罚式软体接触模型，未验证对硬接触的泛化；GPU内存限制限制并行多智能体数量；梯度分析为描述性，未探究根本原因；未与critic‑based短时程方法进行直接对比

---

## 326. Abstract Interpretation for Linear Temporal Logic Semantics: Syntax-Directed Congruences for Temporal Verification

**arXiv ID:** 2612.15770 | [PDF](https://arxiv.org/pdf/2612.15770v1)

**作者:** Zayn Wang `[一作]` (New York University), Patrick Cousot `[通讯]` (New York University)

**关键词:** `Logic in Computer Science`

本文提出一种从LTL公式直接构造有限索引单子同构（SSC）的技术，用以生成属性导向的语义等价类，从而支持对有限与无限执行的抽象解释与模型检验。 创新点在于：①利用Until规则记录后缀类的首次出现，从而在语法层面构造单子同构；②证明SSC在固定字母上可实现双指数级别的类数，而自机诱导的同构仅多项式；③将闭链对抽象与IIP/IVF等相关抽象结合，提供更细粒度的数值与时序信息保留。 核心技术包括：语法导向同构构造（SSC），闭链对抽象（linked‐pair）与Galois连接；IIP（状态关联前向分析）和IVF（状态关联后向分析）；区间域数值抽象；以及基于最小化、分段与折叠的量化优化。 实验使用人工设计的程序示例（包含正负标记和跳转），对不同的属性（如终止性与安全性）构造SSC、三态监视器与五态细化的同构；同时枚举SSC同构类（如815类）并与监视器同构（10类、6类）对比。 对比方法：通过同构类数、可接受idempair数、IIP/IVF抽象所保留的精度以及迭代次数来评估；结果表明SSC同构在保持精度的同时显著减少了类数与迭代工作量，但在某些案例（如零分支）仍需更细粒度的分段或更强的数值域以获得完整验证。 局限性包括：①SSC同构在最坏情况下可能达到双指数级别，导致构造与存储开销大；②数值抽象中的凸化和历史合并可能导致假阳性；③缺乏自动化的同构简化与分段策略，仍需人工选择属性导向分辨；④对于更复杂的时序属性或大规模程序，现有方法的可扩展性尚待进一步验证。

---

## 327. ServiceDebt:Request-Shape-Aware Routing for Prefix-Cached Distributed LLM Serving

**arXiv ID:** 2612.15521 | [PDF](https://arxiv.org/pdf/2612.15521v1)

**作者:** Dihong Luo `[一作]` `[通讯]`, Dihong Luo

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

在分布式前缀缓存 LLM 服务中，提出了一种请求形状感知路由框架 ServiceDebt，将缓存相关的基准成本与工作线程的服务债务分离，利用对活跃请求集合的可置换不变摘要来预测到首令时间 (TTFT)。 创新点包括：① 发现并正式证明“负载状态别名（load‑state aliasing）”问题；② 设计了包含总压力、活跃计数、未完成工作形状和请求年龄的四维可置换不变摘要；③ 引入整个决策的 OOD 保护机制，防止模型在未校准的状态下做出误判；④ 证明该即时执行状态信号可与现有前缀感知调度器（如 Preble‑E2）无缝组合。 主要技术手段：Permutation‑Invariant set 编码（Deep‑Sets 风格）用于生成工作摘要；轻量级预测器 g_θ 将摘要映射到服务债务；基于 vLLM 的全局路由器实现实时决策；全决策 OOD 保护阈值；与 Token‑Pressure、DualMap、Preble‑E2 等基线进行对比实验。 使用 Qwen3‑8B 的 1920 条状态数据进行离线训练与测试，并在相同模型下进行 300 条请求（16 个前缀共享会话）的在线工作负载；此外对 Qwen3‑4B 重新校准并扩展到 4 个 GPU 的多机实验，以检验跨模型、跨工作站的泛化。 与 Round Robin、Least Load、Prefix First、Token‑Pressure、DualMap‑SLO、Preble‑E2 及其改进版 Preble‑E2+ 进行对比。实验显示：在 6 QPS 的竞争区间内，ServiceDebt 将 p95 TTFT 降低 8.7%（≈39 ms），p95 端到端延迟降低 14%（≈634 ms），且吞吐量基本保持不变；在 12 QPS 的四机扩展中仍可获得 28.5% 的 p95 延迟下降；与前缀调度器组合时可进一步提升 3–8% 的首令延迟。 局限性：① 需针对每种模型/硬件重新校准，未校准时需退回 Token‑Pressure；② 单独使用时可能因失去缓存亲和力而导致性能下降；③ 仅改进即时干扰预测，未解决长周期队列积累；④ 在极高负载或 OOD 状态下，性能受限于 OOD 保护机制。

---

## 328. Accelerating QSAR Modeling with Human-AI Collaboration: A Case Study from a Computational Blind Challenge

**arXiv ID:** 2612.15914 | [PDF](https://arxiv.org/pdf/2612.15914v1)

**作者:** Thibaud Southiratn `[一作]` (AstraZeneca), Samuel Genheden `[通讯]` (AstraZeneca)

**关键词:** `Machine Learning` `Drug Discovery` `Transformer` `Large Language Model` `Agentic AI` `Tabular` `Biomedical Data` `Benchmark`

在OpenADMET PXR Blind Challenge 期间，作者利用大型语言模型驱动的通用编码代理和人工策略指导，构建并优化了一系列 QSAR 基础模型，最终将五个互补模型（RBF‑SVR、Tabular、LightGBM 等）集成，提交预测并获得第13名（Tier 1） 创新点在于将人类科研者的领域判断与 LLM 代理的代码生成、实验执行和调优相结合，形成混合主动式工作流，实现了在有限时间内高效迭代、风险控制与多模型集成的闭环流程 技术包括：LLM 辅助的代码生成与调参、自动机器学习（AutoML）框架、分层实验设计、基于相似性加权的集合学习、以及对预训练分子表征和多保真特征的探索 使用数据集为 OpenADMET PXR 任务的训练集 4,139 份化合物，以及公开的 AS1（253 份）和 AS2（260 份）测试集，所有化合物均以 SMILES 形式提供 与参赛排行榜对比，该提交在 100 条目中排名第13，归属 Tier 1，平均绝对误差 MAE 为 0.4221 ± 0.0285，Spearman 相关系数约 0.807，说明在高噪声实验环境中可获得竞争力的预测性能 局限性包括缺乏因果分析与对比实验（无单独人类/代理/自动化对照）、仅在单一挑战轨迹中验证、对代理记忆与多任务学习能力的限制，以及未能系统评估混合主动式流程对研究速度和可靠性的提升程度

---

## 329. ExpressLists: Authenticated Back-Reference Proofs with Two Pointers per Node in $(1 + o(1))\log_2 n$ Hops

**arXiv ID:** 2612.15821 | [PDF](https://arxiv.org/pdf/2612.15821v1)

**作者:** Sergio Demian Lerner `[一作]`, Ariel Eitán Lerner `[通讯]`

**关键词:** `Data Structures and Algorithms` `Benchmark`

研究了一种只使用两个指针的已追加日志认证数据结构，能够生成短的可验证回溯证明。 提出了 ExpressList 结构，通过在块内引入“站点”与指数跳跃相结合，几乎实现了 log₂n 级的最短路径（最坏情况 log₂n + O(√log n)）。 运用了 Papillon 路由思想、块划分、指数跳跃、位运算与规划算法等技术，并给出了可实现的路径规划方案。 对所有节点对进行了全枚举验证，使用自定义的符号与动态规划程序，覆盖了 n ≤ 2³² 的各种设计；未使用公开数据集。 与 Merkle 树、跳表、Myers 随机访问栈、Bitcoin Core 跳指针等结构比较，ExpressList 在最坏情况下实现 41/43 跳，而其他结构至少 91-302 跳；平均路径长度约为 1.5 log₂n。 局限性在于需要预先固定总大小与区块长度，且仅支持两指针；无法进一步降低到 O(log log n)，并且增量追加时的状态存储仍为 Θ(n/log n)。

---

## 330. ReForge: LLM-Guided Redesign of High-Strength Steels for Lower Raw-Material Cost

**arXiv ID:** 2612.15802 | [PDF](https://arxiv.org/pdf/2612.15802v1)

**作者:** Chijung Park `[一作]` (Carnegie Mellon University), Amir Barati Farimani `[通讯]` (Carnegie Mellon University)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Large Language Model` `Text` `Multimodality` `Tabular`

提出ReForge框架，利用大型语言模型（LLM）为高强度钢铁生成搜索区域，结合多目标优化和不确定性感知的属性预测器，实现低成本重设计 首次将LLM生成搜索空间与不确定性校正的属性预测和多目标搜索相结合，提供更可靠的低成本钢铁设计方案 大型语言模型用于生成搜索区间，深度多模态属性预测器（composition, processing, text），多目标遗传/贝叶斯优化，CV+不确定性下界和支持距离门控 从USPTO专利文本抽取的10,122条钢铁记录（含成分、工艺、属性）以及由手工整理的528条高强度钢铁样本 在来源分组交叉验证下，预测器MAE约为182 MPa（YS）/181 MPa（UTS），低于传统基线；LLM引导搜索在可行超体积上优于局部/随机搜索；实验中4个改良钢平均保持73–95%原锚强度，成本下降37–74% 预测器在离散点外表现不稳定，支持距离门控虽提高可靠性但限制探索，实验验证仅限硬度测定，未进行完整拉伸测试

---

## 331. Preserving Classifiers Across Encoder Updates Without Labels

**arXiv ID:** 2612.15840 | [PDF](https://arxiv.org/pdf/2612.15840v1)

**作者:** Rahath Malladi `[一作]` (University of California, San Diego), Tauhidur Rahman `[通讯]` (University of California, San Diego)

**关键词:** `Machine Learning` `Representation Learning` `Knowledge Distillation` `Transformer` `Image`

本文研究了在编码器更新后如何通过无标签的配对嵌入将线性分类器迁移到新的固定编码器，并推导了分数保持的精确条件，提出了基于直接分数回归的无标签传输方法。 创新点在于给出了在固定替代编码器上实现分数精确保持的理论判据，并将直接分数回归与Procrustes对齐、逆向岭组合等方法进行比较，证明其在无标签条件下可显著提升准确率和一致性。 主要技术包括线性回归、岭回归、Procrustes对齐、核回归（高斯核岭回归）以及逆向岭组合，并利用中心化、偏移恢复和残差诊断来评估可行性。 实验使用了多种自监督图像编码器（如DINOv3、SigLIP、PE‑Core、EVA‑CLIP、CLIP ConvNeXt）在ImageNet、SVHN、STL‑10、CIFAR等视觉基准集上的配对嵌入。 与传统Procrustes对齐和监督重训练在相同标签预算下进行对比，结果显示直接回归平均准确率提升约5–10%，核回归在更大样本量下获得最高准确率，且决策一致性显著提高。 局限性包括仅针对线性更新和单次编码器变更进行理论与实验验证，对非线性更新、多次更新以及文本/多模态嵌入的适用性仍需进一步研究。

---

## 332. LeanNTBench: A Lean 4 Benchmark of Textbook and Monograph Number Theory

**arXiv ID:** 2612.16713 | [PDF](https://arxiv.org/pdf/2612.16713v1)

**作者:** Dakai Guo `[一作]` (Academy of Mathematics and Systems Science Chinese Academy of Sciences), Xiao-Shan Gao `[通讯]` (Academy of Mathematics and Systems Science Chinese Academy of Sciences)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text` `Benchmark`

构建了一个Lean 4数论基准，包含474道题、707个公有证明目标，并配对非正式/正式陈述与参考证明。 创新点在于：①提供源代码归因的数论基准，覆盖从初等到研究级主题；②配对材料支持自动化、证明生成与验证；③评估四个系统在完整问题覆盖上的表现。 使用Lean 4与Mathlib 4构建任务上下文与验证机制，并采用两小时/问题预算评估四个模型生成系统（GPT‑6.1‑Sol、GPT‑6‑Luna、Kimi K3.1 Pro、DeepSeek V4.1 Flash）。 数据集来源于12本教材与专著，共计474道题，涉及元素数论、解析数论、代数/局部数论、椭圆曲线、Iwasawa理论、p‑奇异Hodge理论等，题目对应的公有证明目标共707。 通过全问题覆盖率（C_m）衡量性能：四系统覆盖率分别为92.4%、54.9%、73.6%、65.4%；GPT‑6.1‑Sol最高，所有系统都解决了46道整除/同余/残差题，剩余36道未解多集中于代数数论或算术几何。 局限性包括：题库源覆盖不均衡，难度标签未经验校准；参考证明可能已被模型训练集覆盖；缺乏独立验证与对训练集覆盖检测；评估仅基于给定上下文，未体现通用证明能力。

---

## 333. Live Imitation: Robot Learning in Minutes

**arXiv ID:** 2612.16126 | [PDF](https://arxiv.org/pdf/2612.16126v1)

**作者:** Aneesh Muppidi `[一作]`, Chelsea Finn `[通讯]` (Stanford University)

**关键词:** `Robotics` `Robotic Intelligence` `Diffusion model` `Reinforcement Learning` `Sequential`

设计了一种从随机权重开始、实时并行收集干预并即时更新策略的完全在线交互式模仿学习算法（Live Imitation），并可选择性地加入残差强化学习或IDQL提升性能。 创新点在于：①彻底消除离线演示与预训练阶段，显著减少启动时间；②在收集干预的同时立即更新并部署最新权重，使每一次干预都能即时影响后续行为；③无需额外离线数据即可为残差RL提供经验，进一步提升性能。 使用的技术包括：随机初始化的扩散策略、在线交互式模仿学习、并行梯度更新、即时权重部署、可选的残差RL（Residual RL）和IDQL（基于价值的策略选择）。 数据集为九个真实世界的双臂操作任务（剪纸、点燃火柴、倒酒、拍照、射箭、打蛋、封蜡、倒咖啡、套针），每个任务通过机器人与操作员实时交互收集的经验组成。 与在线HG-DAgger、EXPO-FT、HIL-SERL等基线以及离线模仿对比：在相同的在线学习时间或样本量下，Live Imitation 在七项任务中达到 88-100% 成功率，仅需 17-40 分钟；在两项最难任务中 63-69% 成功率，全部任务均在基线开始在线学习之前就已取得高成功率。相对基线，时间效率提升 2.9-6.5 倍，样本效率提升 12-25%。 局限性包括：①对人类干预的依赖，若干预难以提供则学习受限；②主要验证于双臂操作任务，未测试单臂或高维动态任务；③对于极其复杂或需要高精度调整的任务，仍需大量干预或残差RL；④缺乏对完全自动化或无监督学习的探索。

---

## 334. Adversarial Transferability as a Layerwise Representation Probe in Robust Deep Neural Networks

**arXiv ID:** 2612.15845 | [PDF](https://arxiv.org/pdf/2612.15845v1)

**作者:** Kyle West `[一作]` (Maastricht University), Misha Glazunov `[通讯]` (Maastricht University)

**关键词:** `Machine Learning` `Adversarial Attack` `Representation Learning` `Convolutional Neural Network` `Image`

利用对抗样本传递性探测鲁棒模型的层级表示相似性，并通过CKA、SAT和方向性传递矩阵对模型间的相似性和行为进行系统评估。 发现传递性与表示相似性呈深度依赖性，提出方向性传递矩阵以及将表示度量与行为度量结合的综合分析框架。 使用Centered Kernel Alignment（CKA）、Similarity by Attack Transferability（SAT）以及构造的方向性传递矩阵。 CIFAR‑10（ℓ∞、ℓ2）、CIFAR‑100（ℓ∞）和ImageNet（ℓ∞）三大数据集。 通过层级CKA与传递性相关性、交叉层CKA与SAT对比，表明不同深度和数据集下传递性与表示相似性的关系不一，出现层4显著倒转等现象；总体表现显示两种度量互补且能揭示单一度量难以捕获的结构。 研究仅聚焦鲁棒模型，未验证非鲁棒模型；深度依赖性可能不具普适性；数据集与攻击模型的限定可能影响结论的推广。

---

## 335. Shared Vision, Simple Decoding: A Strong Brain-to-Image Baseline

**arXiv ID:** 2612.16287 | [PDF](https://arxiv.org/pdf/2612.16287v1)

**作者:** Yimeng Zhang `[一作]` (Chinese Academy of Sciences), Jianqiang Huang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Generation` `Restoration` `Convolutional Neural Network` `Vision Language Model` `Diffusion model` `Contrastive Learning` `Time Series` `Biomedical Data` `Image` `Multimodality`

提出一种基于单一冻结视觉骨干网络（CLIP ResNet-50）和轻量化时序读取器的统一框架，同时完成脑电/磁共振图像检索和自然图像重建。 创新点在于：①使用同一冻结视觉骨干的多阶段特征作为检索与重建的唯一基座；②在检索端通过等权重聚合四阶段余弦相似度并用单一对称对比损失进行联合优化；③在重建端设计语义查询桥（GQB）与线性空间读取两条并行分支，为冻结的 SDXL‑Turbo 生成器提供语义和空间条件，无需额外训练的扩散先验。 使用的技术包括：CLIP ResNet-50 视觉骨干、轻量化时序卷积读取器、对称对比损失、MHA 语义桥、线性空间读取、冻结的 SDXL‑Turbo 图像生成器、IP‑Adapter 条件投影、VAE 低阶初始化。 主要使用 THINGS‑EEG2、THINGS‑MEG 两个标准脑电/磁共振基准数据集，以及 Alljoined‑1.6M 消费级 EEG 数据集进行验证。 与专门的检索方法（如 HCF、EEGiT、SAMGA 等）以及支持双任务的框架（如 BrainHiVE、NVOL 等）相比，在 200‑way 零样本检索上，EEG 上 Top‑1 87.42%/Top‑5 98.72%，MEG 上 Top‑1 55.04%/Top‑5 79.88%；在重建评估中，EEG 上 PixCorr、SSIM、CLIP 等指标均位列前列，MEG 上也取得 6/7 指标领先。 局限性包括：①仍受限于低 SNR 的脑电/磁信号，难以完全恢复高细节信息；②框架依赖预训练视觉骨干，若骨干不匹配或更新可能影响性能；③未针对不同头部位置或跨设备兼容性进行深入研究；④在极短时间窗口（<100 ms）下检索与重建效果显著下降。

---

## 336. ASIQ: Adaptive-Scale Integer Quantization and FeFET-RRAM Computing-in-Memory Co-Design for Accurate Low-Bit Transformer Inference

**arXiv ID:** 2612.16186 | [PDF](https://arxiv.org/pdf/2612.16186v1)

**作者:** Wenshuai Yao `[一作]` (Peking University), Kechao Tang `[通讯]` (Peking University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Multimodality`

设计了ASIQ量化方案和1FeFET–1RRAM单元，构建适用于Transformer低比特推理的计算内存(CIM)架构。 将低比特整数Mantissa与离散自适应尺度相结合，并利用FeFET阈值存储尺度实现累积多步读取与本地移位累加，显著提升低比特权重量化精度。 采用低比特整数量化、FeFET阈值编程、RRAM多级电导存储、阈值选择累积读取、局部移位累加及CIM宏阵列技术。 在28个预训练模型（涵盖ImageNet、WikiText-2、C4、ViT‑Base、Qwen2.5‑7B、Qwen3‑8B等视觉、语言及多模态任务）上进行评估。 与INT4/INT5进行对比，5位ASIQ在大多数模型上将L2误差降低约25%，任务精度提升1.5–3%或PPL下降20–50%，且EDAP约比INT5低30%。 仍受多步读取导致时延略增、FeFET阈值分辨率限制以及对RRAM电导漂移与低on/off比的敏感性所限。

---

## 337. Personal Agent Market with Verification

**arXiv ID:** 2612.15861 | [PDF](https://arxiv.org/pdf/2612.15861v1)

**作者:** Tong Zhang `[一作]` (Fudan University), Tao Xie `[通讯]` (Peking University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Optimization` `Agentic AI` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本文设计并实现了一个以个人 AI 代理为核心的采购市场，利用情境匹配、逆向评分与可验证的验收策略，以解决专家知识私有化、执行努力可变与验证复制风险三大问题。 创新点在于：① 将验收策略与报价绑定，构成“可验证的接收条款”，让平台能够在授予之前对验收政策做出选择；② 采用逆向评分（joint reverse scoring）在报价与验收政策同时考虑下估计收益，避免低价导致质量退化；③ 引入可验证性与审核机制（冻结工件、操作审计、实证抽样）以限制作弊与误验。 技术手段包括：文本嵌入检索与排序做情境匹配；Beta 分布后验推断用于评估交付成功率、正确率与验收误差；基于区块链或数据库的可审计账本记录工件冻结与交易；通过可审计 API 与独立审计员实现操作层检查与抽样。 使用的数据集涵盖三大任务域：① 软件修复（billing webhook 双重支付修复，约 100 余题）；② 文章写作与供应商研究（约 16 余题）；③ 通过 GPT‑5.2、Gemini、Mini 等模型生成的测试样本。实验中以真实模型输出与假设价格进行回放与模拟。 与传统全局声誉、固定质量评分等对比时，情境匹配在识别专家方面更精准；强验证显著降低错误接受率并恢复高努力市场；联合评分在大部分情境下获得更高买家效用，但在极端低价策略下易导致错误接受；整体性能在实际任务中表现为 20–30% 的买家效用提升，且误接受率从 10% 降至 1%。 局限性包括：① 任务规模有限，缺乏大规模真实交易数据；② 评价依赖预先定义的测试用例与人工标注，难以覆盖所有功能缺陷；③ 对买家真实价格敏感度与战略性入场的动态影响未建模；④ 需要中心化或机构化平台支持，去中心化实现仍面临并发与状态一致性挑战。

---

## 338. Multi-Level Drift Consolidation for Prompt-Based Domain-Incremental Recognition

**arXiv ID:** 2612.15751 | [PDF](https://arxiv.org/pdf/2612.15751v1)

**作者:** Yu Ji `[一作]` (Fudan University), Jincai Huang `[通讯]` (National University of Defense Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Domain Adaptation` `Transformer` `Prompt Engineering` `Retrieval` `Image` `Benchmark`

提出了一个多级漂移整合框架 FDR-Prompt → TAFM → DUCT，用于解决提示学习下域增量学习中的连锁漂移问题。 创新点在于将提示检索、提示条件特征、分类器几何三者分别对应的漂移问题分解，并通过特征引导提示混合、轻量级特征调制和双锚点分类器微调三个层次协同消除漂移。 技术包括特征域引导的提示检索（FDR-Prompt）、任务自适应特征调制（TAFM）以及历史分类器锚点与视觉类别原型双锚点统一分类器微调（DUCT）。 在四个域增量基准上评估：ImageNet-R、DomainNet、ImageNet-C 与 ImageNet-Mix。 与现有提示式域增量学习方法（如 L2P、DualPrompt 等）对比，完整框架在 ImageNet-R 上达到 75.13% Avg-ACC，比匹配的基线提升 4.38pp，并将最终遗忘率从 2.87% 降至 1.83%。 局限性包括对特征域记忆的权重调节敏感（需在不同阶段保持弱先验）以及对超参数（如 α、ρ、λ_cls）的依赖，且在极端视觉域差异下性能提升可能受限。

---

## 339. A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing

**arXiv ID:** 2612.16054 | [PDF](https://arxiv.org/pdf/2612.16054v1)

**作者:** Christian Efraín Maldonado-Sifuentes `[一作]` (Instituto Politecnico Nacional), Ildar Batyrshin `[通讯]` (Instituto Politecnico Nacional)

**关键词:** `Computation and Language` `Retrieval` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

提出了一种四层神经符号层次化超图架构，用于提升本地检索增强生成（RAG）在医学领域的准确性与透明度。 创新点在于将句法n-gram、正定软余弦相似度、Mel'čuk词汇函数与无损CRT算术索引四个成熟技术融合，并严格遵循正交不变性，避免层间干扰。 技术包括：Sidorov的双分支句法n-gram、Gelbukh–Sidorov正定软余弦相似度、Kolesnikova–Mel'čuk 65个标准词汇函数、基于OEIS素数的中国剩余定理索引与预算裁剪。 使用了六篇医学论文（BIOQA+其他），以及公开的BiomedQA等小规模测试集。 与Okapi BM25、前一版v0.4.0以及仅软余弦的基线进行对比。实验显示，四层模型在单文档检索的信度≈94%、临床正确率≈96%、决策准确率100%，多跳跨文献合成达91.7%，且在标记化令牌数约3,360时实现Pareto优势。 局限包括：仅在6篇文献上验证，需扩大样本；句法提取依赖浅层规则，未来可引入完整依存解析；JSON序列化导致令牌膨胀，计划改为更紧凑的边表示；对抗性查询仍需更复杂的实体混淆测试。

---

## 340. On the Tightness of the Zhang--Berger Region for Two-Description Coding

**arXiv ID:** 2612.16425 | [PDF](https://arxiv.org/pdf/2612.16425v1)

**作者:** Chris Brolin `[一作]` (Civilization Institute), Yi Liu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Information Theory` `Compression`

本文研究了多描述编码中Zhang–Berger (ZB) 区域的紧致性，给出了在某些有限源分布下ZB等价于操作率区域而El Gamal–Cover (EGC) 更小的例子，并证明ZB在一般情况下并非最优； 创新点在于提出两类互补结果：一是通过列表重构兼容性条件证明ZB可实现而ECG不完整；二是构造两字母扰动示例并使用计算机辅助证明，显示ZB区域并非普适最优； 采用信息论单字母与多字母解析、列表重构理论、张量化（blocking）、相对熵与中心解码约束，以及符号计算与区间算术等技术； 以六符号离散源和一个特定的三元源为实例，构造精确的概率分布和失真矩阵，作为理论验证的数据集； 通过求解单字母ZB与ECG可达率区域的下界并与构造的两字母编码比对，发现ZB在六符号例子中比ECG多出约0.061比特/符号，在三元例子中ZB被两字母方案压低，证实ZB并非最优； 结论仅适用于有限字母源且中心重构为无误差，无法直接推广到连续源或一般失真度，同时两字母示例虽证实ZB不紧，但并未给出完整的多字母可达率极限。

---

## 341. ChEBI2Logic: Natural Language to Logic Translation for Chemical Classification

**arXiv ID:** 2612.15625 | [PDF](https://arxiv.org/pdf/2612.15625v1)

**作者:** Aditya Ganesh Khedekar `[一作]` (Osnabrück University), Till Mossakowski `[通讯]` (Osnabrück University)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Biomedical Data` `Benchmark`

开发了ChEBI2Logic管道，利用大型语言模型将ChEBI化学类自然语言定义自动转化为形式化逻辑规则，实现可解释的化学分类； 核心创新在于将多轮LLM生成与反馈循环与递归谓词学习相结合，形成模块化、可重用的逻辑定义，并首次将此方法与现有Python程序进行系统对比； 主要技术包括多次提示的LLM（Claude Opus 5.5/4.6、Haiku 5.5、GPT‑OSS 120B、Mistral Small 24B）、第一阶逻辑（TPTP）与答案集规划（ASP）、以及模型检查器与推理引擎（ChemLog、Vampire、gringo）； 使用ChEBI 367个类的C3PO数据集作为实验数据集，并对正负样本进行化学结构化简； 在与C3PO的基准对照中，ASP版ChEBI2Logic在宏观F1上比C3PO提升17.4个百分点，单体模型更是超过C3PO的Ensemble，并且在多类分布上表现更为稳健； 局限性包括对复杂逻辑表达式的超时风险、未充分利用ChEBI层次结构导致谓词重复学习、以及对LLM预训练的依赖，未来需改进递归学习和更大规模的推理验证。

---

## 342. Breaking disciplinary silos in elementary education: a case study leveraging large language models

**arXiv ID:** 2612.15531 | [PDF](https://arxiv.org/pdf/2612.15531v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 343. Capacity-Law Serving of a 235B Mixture-of-Experts Model on 32 GB Host Memory: Routing Traces and Union Demand on a Consumer SSD

**arXiv ID:** 2612.15529 | [PDF](https://arxiv.org/pdf/2612.15529v1)

**作者:** Shriniwas Ramesh Suram `[一作]` `[通讯]` (University of Cumberlands), Shriniwas Ramesh Suram (University of Cumberlands)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

在Windows/WSL2工作站上，对Qwen3‑235B‑A22B（94层MoE、128个专家、top‑8路由）进行CPU流式解码与内存容量的测量研究，采集了4个领域（代码、通用、数学、医学）共计2048个token的路由轨迹，计算了不同lookahead窗口下的唯一专家集合大小U(k)，并评估了不同专家槽容量下的缓存、预取与admission策略；给出了8槽0.29 tok/s、12槽0.38 tok/s的吞吐率及与mmap的对比；通过实验验证了“k=4的投机解码”在此模型上无法满足容量法则。 首次量化了大规模MoE模型的容量法则U(k)，证明在top‑8路由下U(4)≈19大于典型的16槽容量，显示单纯的lookahead投机并不能缓解内存瓶颈；提供了完整的94层路由轨迹与U(k)曲线；展示了预取与LRU在此场景下无效，强调了admission‑time门限的重要性。 采用直接NVMe流式I/O（llama.cpp stream‑direct）、mmap、fio性能基准；在Intel i9‑12900 CPU、RTX 3070 GPU（空闲）与WSL2 Linux下进行；实现了多种缓存策略（8槽、12槽、16槽）、预取方法（LRU、oracle‑next）以及最长前缀admission；利用Python/NumPy对U(k)、T等指标进行统计。 使用Qwen3‑235B‑A22B 133 GB 4‑bit GGUF检查点，94层MoE、128专家、top‑8；从该模型生成了4个领域的路由轨迹（code、general、math、medical），每个轨迹2048个token，共计94×2048×8个专家ID。 将mmap与直接流式解码的token速率对比，mmap因I/O抖动极低，导致失败；流式解码在8槽时为0.29 tok/s，12槽提升至0.38 tok/s，远低于GPU或多卡设置的交互式阈值；对比不同缓存/预取策略发现LRU、oracle‑next在16槽下均未显著提升，表明预取不是突破瓶颈的关键。 仅在单一prompt长度与随机种子下测试；仅CPU解码，未在GPU或多卡环境中验证；不包含投机解码与admission‑engine的实际性能；轨迹仅覆盖四个领域，缺乏更广泛的文本多样性；结果对其他4‑bit或8‑bit MoE模型可能不具普适性。

---

## 344. Who explains the explanations? Correctness, Memory, Shape and Streams

**arXiv ID:** 2612.15941 | [PDF](https://arxiv.org/pdf/2612.15941v1)

**作者:** Sudipto Guha `[一作]` `[通讯]`, Sudipto Guha

**关键词:** `Machine Learning` `Explainability and Interpretability` `Tabular`

本文提出了一种能够自我证明其可解释性结果正确性的树模型解释框架。通过流式（one‑pass）算法实现，每次查询在不同“阶梯”（rung）上计算，若当前阶梯的误差证书不足则回到更高阶梯重新计算，最终保证解释结果在给定误差半径内。实现包括基于中点重算的叶子/叶子对贡献恢复、可调阶梯的高阶四阶、子集表和GPU上的设备驻留求和（StreamPass）等技术。 创新点在于：
1) 将解释本身包装成自证（certified）过程；
2) 引入多阶梯（precision / quadrature / schedule）“流水线”结构，让错误的推测在执行阶段被捕获并重新计算；
3) 设计中点重算的递归恢复算法，仅在必要时消耗额外内存；
4) 对GPU做设备驻留求和、子集表与平方损失的对比，以减少读写成本；
5) 为每个阶梯提供完整的误差半径，支持可扩展的“Agentic ML”决策。 主要技术手段包括：
- TreeSHAP 的多线性路径因子与高阶 Gauss‑Legendre 采样；
- 递归中点重算（midpoint recovery）实现对叶子及叶子对贡献的高精度恢复；
- 子集表（subset table）和对称性分解加速平方损失的解释；
- 通过根号（roots‑of‑unity）或实轴积分对多项式积分的定界；
- GPU 上的 StreamPass，利用设备缓冲维持部分和，减少主机读写；
- StreamStrap 与多阶梯设计，实现自证与可回溯的流式解释；
- 误差证书（β_i）与四个硬件/软件假设（H1–H4）保证计算结果的可信度。 使用的实验数据集包括：
- 公开的 XGBoost 3.4.1、CatBoost 1.2.10 以及 shapiq 1.9.0 训练的模型；
- 合成森林：50 条深度 10 的平衡树、50 条 128 切分的链、10 条 128 切分的链+平衡树；
- 10 条森林：10 条平衡树、10 条链、8 条带链的森林，特征数 32、64、96、128；
- 运行在 Apple M3 Pro GPU 与 Xeon Platinum 8573C CPU 上的同一套模型。 比较方法：
- 与 TreeSHAP、shapiq、Q‑SHAP 的原始实现做速度与误差对比；
- 对不同阶梯（8 节点、Fejér 70/150/313/631、完整 Gauss）和 GPU 精度（fp4/ fp8/ f16/ f32/ f64）进行性能评测；
- 对误差半径的覆盖率与决策正确性进行检验，所有实验均保证在误差半径内；
- 通过对称性分解、子集表与 GPU 设备驻留求和的组合，显著降低对深树的四阶运算成本；
- 性能结果：在平衡树上 GPU 设备驻留求和相对 shapiq 快 1.5‑2 倍；在链式深树上 CPU 方案仍优；平方损失下，子集表+Fejér 方案在浅树上最快，Q‑SHAP 在深树上最快；整体误差半径均在 1e‑8 以内。 限制与挑战：
- 对极深、低分割率的树（如 128 切分链）仍会出现下溢/上溢，需要额外的更高指数格式或回退到中点重算；
- 误差证书依赖硬件满足四个假设（H1–H4），若 GPU 无法正确处理极小数或异常运算，可能导致“硬失败”进入上层阶梯；
- 需要在每个阶梯保存误差半径，额外存储和计算开销；
- 对于极大森林（>10k 叶子）子集表的内存占用可能成为瓶颈；
- 目前实现仍以 CPU 作为顶层回退，GPU 上若出现硬失败仍需重新调度，增加实现复杂度。

---

## 345. BraidKV: Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving

**arXiv ID:** 2612.16196 | [PDF](https://arxiv.org/pdf/2612.16196v1)

**作者:** Qijing Li `[一作]` (Hong Kong University of Science and Technology), Kai Chen `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text`

设计并实现了 KV 缓存管理系统，将 KV 的跨层拆分与 GPU 计算层级的带宽需求相匹配，以降低 Agent 任务中的 GPU I/O 卡顿。 创新点包括：
1) 将 KV 放置视为“带宽资源分配”而非单纯的缓存层级，利用工具调用信息预测下一轮前缀的后缀长度并给出加载预算；
2) 采用两阶段放置（先满足需求并尽量少占用高速层，再在需要时按最小 GPU 暴露时间惩罚进行驱逐）；
3) 引入完全流水化 KV 加载，写回、加载与前向计算并行，消除分配阻塞。 技术实现包括：
- 工具感知的需求预测（历史后缀长度直方图 + 计算时间与加载时间模型）；
- 交叉层 KV 拆分（HBM‑DRAM‑SSD）与两阶段算法；
- 预取、写回与加载的三流 CUDA 管道；
- 对 KV 加载与计算时间的离线多元回归模型；
- LRU+惩罚驱逐与全局 LRU；
- 优化的存储访问（Mooncake+Dynamo）与 DRAM/SSD 直传。 使用的实验数据集为两套 Agent 任务轨迹：
- SWE（软件工程任务）
- TraceLab（开发者日常使用）
模型：Qwen3‑30B、Qwen3.6‑35B、Qwen3.8‑Flash‑125B。 与基线（vLLM LRU、Belady、CachedAttention、Strata）对比：
- 平均 TTFT 降低 1.1–5.9×，p90 降低 1.1–5.5×；
- GPU 暴露加载时间从 23–29% 降至 3–4%；
- 在 Qwen3‑30B 上可达 90% 以上的 GPU 卡顿消除。性能提升主要来自更合理的 KV 放置与流水化加载。 局限与未来工作：
- 需要准确的工具调用类型与后缀长度分布，无法处理未知或频繁变更的工具；
- 目前实现针对单机/单 GPU，扩展到多机/多 GPU 需进一步研究存储迁移与并行化；
- 对极短后缀或极长前缀的请求可能仍出现微小卡顿；
- 系统实现较为复杂，包含多模型、流水线与动态调度，部署成本相对较高。

---

## 346. Looking Outside the Box: Leveraging Context for Generative Super-Resolution

**arXiv ID:** 2612.15991 | [PDF](https://arxiv.org/pdf/2612.15991v1)

**作者:** Asvin Kumar Venkataramanan `[一作]` (University of Texas at Austin), Hamid Rahim Sheikh `[通讯]` (Samsung Research America)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Transformer` `Diffusion model` `Image`

提出一种在手机相机捕获时保留周边上下文并利用多流扩散变压器进行超分辨的全流程方法LOB-SR。 创新点是同时在ISP阶段保留完整帧并在生成式SR阶段通过多流Diffusion Transformer（LOB-DiT）和SmartRoPE对齐局部与上下文，从而实现语义一致的高质量超分辨。 使用多流扩散变压器（DiT）、SmartRoPE位置编码、LoRA微调、VAE编码、CFG控制、波形匹配色彩修正等技术。 训练数据来自LSDIR、FFHQ、DIV2K、DIV8K，并采用RealESRGAN模拟降质。 与Chain-of-Zoom、OSEDiff、SeeSR、S3Diff等基线对比，LOB-SR在MUSIQ、MANIQA等无参考指标上显著优于对手，并在真实手机照片上实现更一致的语义重建。 局限在于仅测试2×上下文、仅针对单帧场景、对高倍率（4×）的评价有限，且训练和推理仍需高算力。

---

## 347. A Fast Kernel Is Not a Ship: Field Lessons from Agentic Optimization in vLLM

**arXiv ID:** 2612.15505 | [PDF](https://arxiv.org/pdf/2612.15505v1)

**作者:** Jin Huang `[一作]` (Amazon Web Services), Onkar Dabeer `[通讯]` (Amazon Web Services)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Time Series` `Graph`

利用大型语言模型自动生成 GPU 核心优化，并通过一个基于图的循环系统将其落地到实际部署，最终实现了端到端延迟下降和吞吐量提升。 核心创新在于将 LLM 的局部优化能力与系统级目标通过“多层监督、持续验证和合约式交付”紧密绑定，解决了“局部加速不一定带来整体收益”的长期瓶颈。 采用的技术包括：Claude Code/CodeX 代理枢纽、任务分解与状态外部化的图模型、四项可机检验的接受标准（正确性、系统行为一致性、调度成功率、系统级加速）以及对抗式辩论与实时转录监控的监督机制。 使用的“数据集”主要是生产环境的 GPU 计时与性能记录、模型质量评测（如 GSM8K、GPQA）以及对照基准的 CUDA Graph 运行日志，所有实验基于 NVIDIA Hopper 与 Blackwell GPU 上的 GPT-OSS‑120B、Qwen3.5、Kimi‑K2.6、gemma‑4 等模型。 与基线（现有生产路径）直接比较，采用系统级的指标；四个公开 PR 在不同部署下分别实现了 1.7%–35.4% 的延迟下降和最高 4.3× 的吞吐量提升，验证了完整部署效果。 局限性包括：实验依赖特定 GPU/模型，且每轮搜索的结果不易复现；成本主要集中在 GPU 时钟与人工审核；系统仍需人工审查 PR；对不同服务栈的可迁移性尚未验证。

---

## 348. Modular Information Contracts for Robotic Construction Tasks

**arXiv ID:** 2612.16512 | [PDF](https://arxiv.org/pdf/2612.16512v1)

**作者:** Panagiotis Petropoulakis `[一作]` (Technical University of Munich), Alois Christian Knoll `[通讯]` (Technical University of Munich)

**关键词:** `Robotics` `Robotic Intelligence`

提出一种面向任务的、模块化、可版本化的信息合同框架，用于在信息骨干 IBRC 中统一描述建筑机器人、任务、环境与验证需求，并实现信息补全、层级校验与结果验证； 将信息合同与 IBRC 结合，提供可扩展、可配置的合同模板和校验流程，支持机器人、任务和验证需求的可追溯与一致性检查； 利用 JSON Schema 进行结构校验、基于规则的本地/跨合同校验、策略驱动的信息补全、以及基于验证规则与策略的结果判定，配合 Kafka-ROS2 通信桥接实现机器人任务分发与反馈收集； 通过 250 个人工构造的离线测试案例（涵盖结构、跨合同、信息补全与验证四类）以及在 Clearpath Husky A200 移动操作系统和实验塔式起重机上的真实机器人实验； 与仅接受报告完成的基线比较，离线测试显示在 44 个未满足验证条件的案例中均能阻止错误接受，仅在 6 个具备合格证据的案例中接受；物理实验展示了任务跟踪与反馈采集的可行性，但未给出完整的性能指标； 当前尚未完成端到端 IBRC 集成、基于真实物理证据的验证、对多机器人协同与共享资源的支持，实验仅覆盖两种机器人与有限任务类型，缺乏大规模运行时性能评估。

---

## 349. KVCC: Compiling KV Cache Optimizations into Production Inference Engines

**arXiv ID:** 2612.16243 | [PDF](https://arxiv.org/pdf/2612.16243v1)

**作者:** Yuyang Huang `[一作]` (University of Chicago), Junchen Jiang `[通讯]` (University of Chicago)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了一套能够将KV缓存优化方法编译并无缝集成到现有LLM推理引擎（如vLLM和SGLang）的系统。 创新点在于将各种KV缓存优化抽象为几种基本的数据并行操作，并通过插件方式在不修改引擎源代码的前提下实现，同时提供DSL、编译器和运行时实现统一部署。 采用域特定语言、编译器将PyTorch‑like代码转为操作图，使用插件式状态操作、CUDA图支持、Triton自定义核、算子融合与代数重写等技术实现高效执行。 在多种模型架构（如Qwen3.5‑9B等）和工作负载下进行评测，未使用外部公开数据集，仅通过内部推理测试。 与六种手写集成和Vortex等基准相比，所述系统在14种方法上实现了22–631倍更少的代码行数，并在无手写集成时提升输出吞吐率达3.3倍，优化后仍能将延迟缩短至4.7倍。 局限性包括依赖引擎的插件接口，尚未覆盖所有推理引擎；某些优化在特定场景下仍可能低于完整KV缓存；需要持续维护与新硬件/引擎的兼容性。

---

## 350. EgoStage: Scene-Grounded Egocentric Video and 3D Hand Motion Generation

**arXiv ID:** 2612.15791 | [PDF](https://arxiv.org/pdf/2612.15791v1)

**作者:** Bikram Boote `[一作]` (University of Illinois Urbana-Champaign), James M Rehg `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Data Synthesis` `Transformer` `Diffusion model` `Video` `Point Cloud` `Benchmark`

提出 EgoStage，一种统一的扩散框架，能在真实三维环境中同时生成第一人称视角视频和三维双手轨迹，支持多步骤、跨多固定点（fixture）的日常操作； 创新点在于：①使用视角对齐的深度与语义信息对场景进行空间锚定，而非仅用静态RGB渲染，允许交互引起的视觉变化；②在扩散模型中直接从中间特征解码三维双手轨迹，避免预设未来手部运动；③构建了 EgoStage‑Bench，提供稠密、时序一致的三维手部轨迹、对象掩码与交互标签； 技术方法包括：场景条件的深度+语义+已知像素编码；改进的 DiT（Diffusion Transformer）视频生成器；前景加权流匹配损失；时序手部解码器（跨帧 Transformer + 交叉注意力）以及两阶段联合训练策略； 使用了 EgoStage‑Bench（从 HD‑EPIC 拓展而来，包含 9,025 条烹饪视频，81 帧/序列，16fps，三维重建场景）以及在 2 个未见厨房上评估；还在 EgoDex、DWM 实际数据集上做零样本/微调实验； 与三类基线对比：①render‑then‑edit（EgoSim、DWM）；②无场景持久化的手部-视频联合生成（HandWorld）；③纯视频生成器（CogVideoX、Wan2.2）。实验表明 EgoStage 在全帧 PSNR 20.58、SSIM 0.726、LPIPS 0.295（无对象像素）或更高（有对象像素）远超基线；在手部区域 PSNR 16.93、LPIPS 0.256、CLIP hand 0.863；3D 手部误差显著下降（关节 114.6→99.8mm、腕 102.2→88.9mm）；在跨数据集零样本测试中亦优于对手方法； 局限性包括：仍依赖预先构建的三维环境与深度语义渲染；对极端摄像机快速运动或对象遮挡时仍可能产生失真；手部解码在复杂多手或细节交互（如抓取小物体）时精度有限；计算成本高（扩散 + 3D 解码）。

---

## 351. Cadence: Rethinking Real-Time Communication for Full-Duplex Omni-Model Interaction

**arXiv ID:** 2612.16276 | [PDF](https://arxiv.org/pdf/2612.16276v1)

**作者:** Ziqian Liu `[一作]` (University of Hong Kong), Yiming Qiu `[通讯]` (University of Hong Kong)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Multimodality`

提出了一个 AI‑native 实时通信栈，实现全双工多模态模型与用户的持续交互。 创新点是轻量级跨阶段协同：模型感知的上行配置适配、网络感知的推理调度、生成感知的下行播放控制，三者通过低成本信号实现闭环优化。 技术包括离线配置‑精度‑资源剖面、AIMD 预算调节、监听/发言状态优先级映射、模型进度早期信号、动态缓冲与播放速率适配。 使用 MiniCPM‑o‑4.5 开源全双工模型和从 DeviBench 生成的多模态交互数据集。 与 WebSocket、WebRTC 两个基线对比，在四种网络条件下，播放连续性（Deadline Miss）降低 49%，模型准确率提升 57%，尾部 TTFR 仅略升 2%。 局限性：受限于当前模型的帧率/分辨率，KV 缓存随时长增长；实验仅在实验室网络与 GPU 场景，未覆盖真实用户交互扰动。

---

## 352. Integrated Space-Ground Computing Networks: Capacity Limits and Throughput-Optimal Scheduling

**arXiv ID:** 2612.15992 | [PDF](https://arxiv.org/pdf/2612.15992v1)

**作者:** Xingqiu He `[一作]`, Jihong Park `[通讯]`

**关键词:** `Networking and Internet Architecture`

本文提出了一种面向空间-地面集成计算网络（ISGCN）的容量极限分析和在线调度框架； 创新点包括：① 通过周期性时空展开计算图将队列稳定性问题转化为单周期线性规划，从而精确刻画容量区域；② 设计了Phase-Aware Max‑Weight（PAM）调度算法，能在未知流量下实现吞吐量最优；③ 引入鲁棒规划、列生成与滚动窗口实现对资源预测误差的抵御、计算复杂度降低和延迟优化； 采用的技术包括：队列稳定性与Lyapunov漂移分析、周期性时间展开图、线性规划与对偶分析、列生成技术、滚动预规划与短时段动态重分配； 仿真使用的是由48颗低轨卫星（Walker型四平面）、20颗地面站、16类任务组成的LEO网络，基于真实轨道与太阳能收集模型； 与基准算法（Slot-wise Max‑Weight、Greedy Backpressure）比较，PAM及其扩展在容量边界内稳定，鲁棒性提升、计算时间缩短（约45×），延迟显著下降（例如L‑PAM在ρ=0.9时平均延迟比Slot‑wise Max‑Weight低约19%）； 局限性在于：① 需要预先获取完整的轨道期资源预测，误差会导致计划过度保守；② 依赖可分流任务模型，实际任务不可分割时需要进一步改造；③ 在极大星座下列生成仍可能产生较高计算负担；

---

## 353. Predicate-aware coset geometry for restricted lattice search

**arXiv ID:** 2612.16027 | [PDF](https://arxiv.org/pdf/2612.16027v1)

**作者:** Fengxia Liu `[一作]` (Great Bay University), Maozhi Xu `[通讯]` (Great Bay University)

**关键词:** `Cryptography and Security` `Optimization` `Computational Efficiency` `Tabular`

本文提出了一种针对整数线性谓词约束的精确层搜索方法，并给出了相应的枚举算法，能够在给定半径内列举所有满足谓词的短向量，并提供最短向量的证书。 创新点包括：① 使用对偶代表子将谓词与几何层次关联，得到全局层界；② 结合连续谓词区间与前缀余数约束，在枚举时实现安全剪枝；③ 引入兼容完成与正则化设计，实现对谓词列向量的最优化；④ 通过实验验证不同剪枝策略的节省与开销。 核心技术包括：格子理论（SVP、CVP）、Gram–Schmidt正交化、对偶度量、整数完成与兼容性、枚举树剪枝、完整性与最小性保证的精确算术检查。 实验使用合成的Kannan嵌入实例（包含不同维度、不同嵌入系数M和不同基底），以及特殊的算术实例（通过调节超对角线系数和谓词模数g），并对比了三种枚举规则。 比较方法：在相同有序基底、子项顺序和半径下，分别采用叶子谓词剪枝、区间剪枝以及区间+gcd剪枝；评估指标为节点访问次数和运行时间。结果显示：在高维Kannan实例中，区间+gcd剪枝能将节点数和时间降至约30%以内；在算术实例中，gcd剪枝对大模数g能显著节省约60%的节点。 局限性：① 当谓词涉及多重列向量时，前缀余数约束在低维时难以获得显著剪枝效果；② 兼容完成与正则化的计算开销在极低维或基底已极优时可能不划算；③ 对大规模实测数据的验证仍待进一步研究，当前实验主要集中在合成实例。

---

## 354. AnchorPoser: Real-Time Avatar Video from Noisy Wearables via Physics-Grounded Denoising and Room-Anchored Pose

**arXiv ID:** 2612.15958 | [PDF](https://arxiv.org/pdf/2612.15958v1)

**作者:** Tarik Reza Toha `[一作]` (University of North Carolina at Chapel Hill), Shahriar Nirjon `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Recurrent Neural Network` `Simultaneous Localization and Mapping` `Time Series` `Sequential`

本文提出 AnchorPoser，一种利用六个佩戴式 IMU+UWB 标签，将佩戴者在房间内的运动实时转化为无摄像头的视频（avatar 视图）的框架。 创新点在于：① 采用物理驱动的去噪器，仅对标签的偏差学习校正并给出不确定度；② 用腰部标签的测距轨迹做根节点定位（root anchoring）避免漂移；③ 将上述两部分结合的递归网络实现实时全身姿态预测和房间定位，并在扫描的房间中渲染 3D Gaussian avatar。 核心技术包括：IMU 与 UWB 的融合传感、物理驱动的去噪器、基于 Kalman 滤波的标签跟踪、递归网络（GRU）预测姿态与根偏移、Gaussian avatar 渲染、One Euro 滤波器实现实时平滑。 使用自研的 W2V 数据集（264 组会话、13 受试者、1.6 小时），并在三大公开基准（UIP、GIP、IMUPoser）以及模拟锚点布局上进行评估。 与多种基线（MobilePoser、UMotion、UDP、UWB2Video 等）对比，AnchorPoser 在 W2V 上根部定位误差 7.6 cm（低于 11.6 cm 的最优基线），MPJPE 6.1 cm，实时推理 27.5 ms/帧（低延迟），在所有数据集和布局上都保持最低的定位误差和大部分姿态误差。 局限性包括：需要室内固定的 UWB 锚点；仅适用于佩戴六个标签的设置，且对标签遮挡或范围测量异常仍有一定鲁棒性不足；视频质量受渲染精度与房间扫描质量影响；在更大范围或多房间场景的推广仍需进一步验证。

---

## 355. When Do Two Hops Suffice?Learning Reusable Composition in Looped Transformers

**arXiv ID:** 2612.15632 | [PDF](https://arxiv.org/pdf/2612.15632v1)

**作者:** Ru Wang `[一作]` (University of Tokyo), Yutaka Matsuo `[通讯]` (University of Tokyo)

**通讯引用:** 17748 | [OpenAlex ID](https://openalex.org/A5074059447)

**关键词:** `Machine Learning` `Transformer` `Graph`

开发了一种全因果循环Transformer模型，配合自监督的等待一致性（Wait-CS）目标，能够仅用≤2步答案标签训练出在深达2048步的组合推理能力。 创新点在于：①将每一步的状态分为等待、执行和保持三种角色，并通过构造状态一致性（Constructed-State Consistency）以及去噪等待一致性（Denoising Wait-CS）实现跨循环的状态保留与收缩；②证明仅靠浅层标签即可实现数百甚至千级深度的组合泛化，突破传统循环Transformer的深度墙；③用读容忍度与状态漂移的定量分析揭示了深层泛化的机制。 技术手段包括：全因果循环Transformer（共享权重）；Clean/ Denoising Wait‑CS自监督目标；浅层锚点（shallow anchors）；构造的无标签链式状态；高斯噪声扰动；读容忍度分析；状态漂移干预；以及多任务跨问题的迁移实验。 数据集主要为受控关系世界（500实体、20个随机置换映射），提供约80,000条≤2步答案标签；此外还使用非双射2D网格导航（24×25）和动态上下文表格（L=8、12、16行）进行跨问题泛化测试。 与链式思维（Chain‑of‑Thought）、更深层监督、强化学习、以及之前的循环Transformer等基线相比，本方法在深度1024时保持100%准确率，在深度2048时达到99.92%，显著高于所有基线（大多数基线在3步后即趋近随机）。在API模型评测中，该方法在长链上保持近乎完美的性能，而现有API模型在同一任务下仅能取得约5%以下的准确率。 局限性包括：仅在合成的受控环境中验证，未针对自然语言推理任务；推理时需要O(d²)（每循环）或O(d³)（总）计算量，缺乏指针倍增等高效并行策略；必须预先指定等待/写入状态角色，限制了自动化推理的通用性；缺乏自动化的检查点选择方法；以及在更长链或更复杂图结构下的稳健性仍待进一步研究。

---

## 356. Evaluating and Improving Emotion Alignment in Human-Centric Video Generation via Human Preferences

**arXiv ID:** 2612.16259 | [PDF](https://arxiv.org/pdf/2612.16259v1)

**作者:** Haoyuan Xia `[一作]` (University of Science and Technology of China), Siyu Zhu `[通讯]` (Shanghai Innovation Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Reinforcement Learning` `Diffusion model` `Large Language Model` `Video` `Text` `Audio` `Multimodality` `Benchmark`

研发了情感对齐的文本-视频奖励模型 EmoPref-RM，并通过 EmoPref-12K 数据集进行训练，随后使用 DiffusionNFT 对视频生成器进行情感引导后训练，显著提升视频情感表达的细粒度与质量。 ①首次构建 12k 人工双向视频偏好对数据集 EmoPref-12K，覆盖情绪类别、强度与时间轨迹；②提出 EmoPref-Bench 用于评价情感对齐的基准；③结合人类偏好、标签与字幕三源训练奖励模型，显著提升与人类判断的一致性。 基于 Qwen3-VL-4B-Instruct 的视觉语言模型，采用 Rao–Kupper 扩展的 Bradley–Terry 进行偏好建模；使用 DiffusionNFT 进行奖励驱动的后训练；结合 VideoReward、HPSv3 等多重奖励。 EmoPref-12K（12k 视频偏好对、6.3k 生成提示）与 EmoPref-Bench（1000 对评估对）；以及来自 MEAD、RAVDESS 的标签派生对与 MAFW、DFEW 的字幕派生对。 在 EmoPref-Bench 上与六种现有视频奖励模型对比，EmoPref-RM 的整体准确率达 80.9%，远高于最佳基线 67.8%；在情感类别、强度、描述匹配等子任务均领先，尤其在强度辨别上无显著偏差。 仍受限于样本量与提示多样性的覆盖，难以覆盖极端或跨文化情绪表达；训练时需手工标注偏好，成本高；对不同生成器的泛化尚未充分验证。

---

## 357. Connections between Information Theory and Estimation Theory in Noisy Coded Networks: Precoding on Network Level

**arXiv ID:** 2612.15913 | [PDF](https://arxiv.org/pdf/2612.15913v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Information Theory`

---

## 358. Record Grouping and Reconstruction from Repeated Private Aggregates

**arXiv ID:** 2612.15990 | [PDF](https://arxiv.org/pdf/2612.15990v1)

**作者:** Chenyue Zhang `[一作]` (Cornell University), Sean Peisert `[通讯]` (Lawrence Berkeley National Laboratory)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Tabular`

本文研究在保持记录级差分隐私校准和平均分布不变的情况下，记录分组如何影响多轮聚合的重构准确性。 创新点在于揭示记录的重用模式和是否包含目标记录会导致信息结构化，从而影响重构误差，并给出"round-balanced"与"unbalanced"两类分组的理论界限。 采用了泛化最小二乘、Blackwell等价与费舍尔信息等统计学工具，并在Gaussian机制下进行解析。 使用了人工合成的受限值分布（Beta混合）数据进行实验。 与单一平均攻击和一次性私有均值基准对比，实验表明在低噪声下非平衡分组能显著降低MSE，而高噪声下差距减小。 局限性包括仅在假设记录为独立同分布且Gaussian时得到最优线性估计，且对非线性攻击或非Gaussian分布的泛化有限。

---

## 359. ChemWind-GNN: A Physics-Informed Graph Neural Network for Joint PM2.5 and O3 Forecasting

**arXiv ID:** 2612.15849 | [PDF](https://arxiv.org/pdf/2612.15849v1)

**作者:** Douaa Elagrari `[一作]` (National School of Artificial Intelligence), Seif Eddine Bouziane `[通讯]` (National School of Artificial Intelligence)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Physics Related` `Graph Neural Network` `Time Series` `Tabular` `Graph`

提出了 ChemWind‑GNN，一种物理指导的图神经网络，结合动态风导向图、跨种类注意机制与物理约束，实现 PM₂.₅ 与 O₃ 的联合短期预测，并在训练后通过可解释的干预实验验证模型确实依赖这些物理机制。 ① 统一将风驱动的空间传输、化学耦合与物理约束拆分为可插拔模块；② 引入反事实干预实验，对模型内部机制进行可解释性验证；③ 将跨种类耦合设计为可逆的注意力算子，显式化学交互。 使用动态风导向图、基于 Bahdanau 的跨种类注意力、GRU 时序模块、对流‑扩散残差、负值约束、臭氧‑辐射相关等物理信息化损失，并在训练后对模型进行干预实验。 使用 KnowAir‑V2 数据集（包含 100 个监测站的小时 PM₂.₅、O₃ 与 ERA5 气象变量），并在北京–天津–河北（BTHSA）和长江三角洲（YRD）两个地区进行实验。 与 7 种基线（持久性、XGBoost、LSTM、GRU、CNN、静态 GNN、风向 GNN）在 RMSE、MAE、R²、IoA、sMAPE、事件识别等指标上进行对比，ChemWind‑GNN 在大多数指标上优于基线，尤其显著提升 O₃ 的预测准确性。 干预验证仅说明模型内部对机制的依赖，而非大气真实因果；物理约束为软正则化，未完整覆盖真实化学过程；仅针对 PM₂.₅ 与 O₃ 两种物种，未扩展至更复杂的化学系统；实验仅覆盖两地区，需在更广泛环境下进一步验证。

---

## 360. OT-Steering: Inference-time Scaling and Steering of Diffusion Models Via Optimal Transport

**arXiv ID:** 2612.16641 | [PDF](https://arxiv.org/pdf/2612.16641v1)

**作者:** Qichao Wang `[一作]`, Min Zhang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Image` `Text`

提出一种基于最优传输的推理时粒子引导框架 OT-steering，利用奖励倾斜与几何成本联合优化粒子分布。 创新点在于将粒子引导视作从当前分布到奖励倾斜目标分布的最优传输，并推出两种实现机制：离散传输引导 (DTS) 和重心传输引导 (BTS)，同时考虑几何关系与容量/覆盖约束。 使用最优传输（Sinkhorn算法）、粒子蒙特卡洛、离散采样与重心期望技术，应用于扩散模型与流匹配模型的推理过程中。 在文本到图像生成任务中使用 GenEval 与 ImageReward 数据集，并在 SDXL、FLUX.1、FLUX.2、SD3.5 Medium 等四大模型上进行实验。 与 best‑of‑N、FK‑steering、BFS、VASR 等基线相比，DTS 与 C‑DTS 在 ImageReward 上提升约 6.25%（最高 1.3361），GenEval 与 HPS 也有显著改进；BTS 在确定性采样下 ImageReward 提升 5.89% 并在 GenEval 上提升 3.27%。 局限性包括对中间奖励估计的依赖、对 β、α 等超参数敏感、在高粒子数或极端奖励噪声下可能出现探索不足或奖励“破解”现象。

---

## 361. SAR-2DGS: Resolution-Decoupled 2D Gaussian Surfel Splatting for Explicit 3D Surface Reconstruction from Multi-View SAR Images

**arXiv ID:** 2612.16324 | [PDF](https://arxiv.org/pdf/2612.16324v1)

**作者:** Hanhong Xu `[一作]` (Tongji University), Hong Chen `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Gaussian Splatting` `Image` `Benchmark`

提出SAR-2DGS框架，通过面向二维高斯平面片的可微分SAR渲染，完成无CAD前置的多视角SAR图像三维表面重建。 创新点包括引入离散化二维高斯平面片与精确雷达射线交点、像素集成的两轴高斯PSF实现空间分辨率解耦，以及覆盖解耦几何正则化与自适应平面片分裂/裁剪。 使用了双平面MPA几何、可微分射线–平面片交点、解析像素集成高斯PSF、覆盖解耦几何正则化、光照与阴影监督、正则化正射深度融合及TSDF网格提取。 在模拟的车辆目标（T‑72、T‑62、2S1、BTR‑70、KrAZ‑214）以及公开的MSTAR T‑72测量SAR图像上进行实验。 与DSR/Extended‑DSR和SAR‑GS等基准比较，SAR‑2DGS在五个车辆目标上平均Chamfer距离下降70.3%，F1提升至94.79%，相对SAR‑GS速度快4.3倍；在MSTAR数据上目标/阴影IoU提升15.87%/10.64%。 主要限制包括对多视角/多仰角数据的依赖、首次散射近似导致多弹道返回未建模，以及实现缺乏专用CUDA加速。

---

## 362. Teaching Masked Diffusion Language Models to Say Nothing

**arXiv ID:** 2612.16095 | [PDF](https://arxiv.org/pdf/2612.16095v1)

**作者:** Jacob Devasier `[一作]` `[通讯]` (University of Texas at Arlington), Jacob Devasier (University of Texas at Arlington)

**关键词:** `Computation and Language` `Generation` `Transformer` `Diffusion model` `Large Language Model` `Text`

提出Token Abstention Training，使得掩码扩散语言模型能够在固定模板上一次性填充必要的字段并对空缺字段作出空值（null）输出，从而实现结构化的、可靠的文本生成； 通过学习专用空值符号并在每个槽位使用尾部填充与仅对槽位进行掩码损失的策略，解决了缺失长度和空缺字段导致的填充失败问题，并实现了单步并行解码与零样本跨任务迁移； 使用双向掩码扩散模型（iLLaDA/LLaDA）、LoRA微调、Token Abstention Training、连续跨度解码、可变缓冲区扩展以及跨任务零样本评估； FrameNet 1.7（角色识别）、事实判断框架（factual‑claim）、SQuAD 2.0（抽取式问答）、WikiEvents（事件角色提取）和WDC‑PAVE（电商属性提取）等数据集； 与自回归模型Qwen2.5‑7B、DreamOn、Full‑Sequence SFT等基线在exact span F1、partial F1、schema compliance等指标上进行对比。单步MDLM在FrameNet上达到约0.756 exact F1，吞吐率约为Qwen2.5‑7B的3.8倍，且实现100%模式合规； 局限性包括：仅支持单连续跨度槽位；实验仅在LLaDA系列模型上进行；与最优自回归推理速度相比仍有差距；仅在英文数据集上评估；以及对未标注角色的实例进行了过滤。

---

## 363. AQUACOD: Agentic Quantum Optimization via Coordinate Descent for Scalable Drone Scheduling

**arXiv ID:** 2612.15555 | [PDF](https://arxiv.org/pdf/2612.15555v1)

**作者:** Van-Quang-Huy Nguyen `[一作]` (University of Arkansas), Khoa Luu `[通讯]` (University of Arkansas)

**通讯引用:** 5404 | [OpenAlex ID](https://openalex.org/A5056226189)

**关键词:** `Emerging Technologies` `Optimization` `Hyperparameter Search` `Robotic Intelligence` `Large Language Model` `Agentic AI` `Tabular` `Benchmark`

本文研究了一种基于大型语言模型（LLM）代理的自动化框架AQUACOD，旨在为量子优化算法中的无人机调度问题自动生成惩罚系数函数，从而降低手工调参的成本并提升求解质量。 创新点在于将代理学习与自动化设计技术应用于量子优化的参数化惩罚系数设计，构建了函数档案并通过迭代生成-评估-反馈机制持续改进；同时实现了在多实例、多数据集上的系统性验证。 技术手段包括：大型语言模型（Claude Sonnet 5）作为代理进行惩罚函数生成；量子优化中的QUBO、变分量子算法（QAOA/VQE）与量子退火；坐标下降算法QUACOD；训练/验证/测试拆分；相对差异（RD）评估指标。 使用了两个数据集：标准数据集（来自QUADRO/Augerat）和大型数据集（来自Benchmark Problems for Parallel Machine Scheduling），涵盖数十至数千条航线和不同数量的无人机。 比较方法为将AQUACOD生成的前k个惩罚函数与手工设计的QUACOD进行对比，采用C_max和相对差异RD作为性能指标。在标准数据集上，k=3时提升了26/80案例；在大型数据集上，提升了10/19案例，虽然提升幅度较小，但证明了框架有效性。 限制主要包括：对大规模实例提升有限，惩罚系数对结果影响随规模减弱；计算开销增加，需要多次运行QUACOD；框架更适用于评估成本低、搜索空间大且手工调参困难的问题；可能存在过拟合风险，需注意数据集拆分与泛化。

---

## 364. Actions Have Consequences: Policy Causality in MDPs

**arXiv ID:** 2612.16628 | [PDF](https://arxiv.org/pdf/2612.16628v1)

**作者:** Linus Heck `[一作]` (Radboud University), Sebastian Junges `[通讯]` (Radboud University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Tabular` `Benchmark`

提出了“policy causes”，即在马尔可夫决策过程（MDP）中仅固定那些对满足规范至关重要的状态‑动作对，形成一个最小且必要的部分策略。 创新点在于将Halpern‑Pearl的实际因果框架迁移到MDP策略，定义并证明policy cause的最小化问题为NP‑hard，并提供对应的MILP与快速近似算法。 主要技术包括：混合整数线性规划（MILP）求解最小因果集；基于QuickXPlain的任意算法用于快速近似最小化；以及利用Storm等模型检查工具进行规范验证。 使用了24个公开基准数据集，涵盖数千到数百万状态的MDP，包括Lunar Lander、Loan Application、Pacman、Evade等模型。 通过与MILP、Greedy以及虚拟最佳配置等方法对比，任意算法在大规模模型上能在短时间内给出较小或相近的因果集；MILP在可行的模型上可证明全局最优，但在大型模型中因内存不足而失败；总体而言，两种算法在不同规模与阈值下互补。 主要限制是：因果搜索仍是NP‑hard，MILP受内存与求解时间限制，任意算法无法保证全局最优；此外，当前方法仅支持到达性或期望奖励规范，对更丰富的LTL等规范尚未扩展。

---

## 365. From Change Captions to Semantic Tags: Multi-Task Change Understanding in Remote Sensing

**arXiv ID:** 2612.16338 | [PDF](https://arxiv.org/pdf/2612.16338v1)

**作者:** Asim Kaymak `[一作]` (Yildiz Technical University), Ali Can Karaca `[通讯]` (Yildiz Technical University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Convolutional Neural Network` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text`

本文设计了一套基于大语言模型的标题转标签（C2T）流程，将遥感变化描述（caption）自动转化为统一的对象、属性和事件多标签目标，并基于此构建了 LEVIR-C2T、SECOND-C2T、WHU-C2T 三个数据集及其联合版本 LSW-C2T，随后对独立训练与共享多任务模型在多种视觉骨干网络上进行评估。 创新点在于：①提出一种可追溯、基于 LLM 的文本归一化和词表映射方法，能够从异构 caption 自动生成标准化的标签集合；②首次在遥感变化领域系统评估多任务共享表示与独立训练的差异；③通过统一训练和跨数据集迁移实验揭示标签可迁移性的局限性，为后续多源遥感语义标注提供基线。 技术手段包括：使用 Qwen3.8‑27B LLM 进行证据提取与词表构建；采用异构词表映射、支持度筛选和属性掩码实现多标签生成；在视觉端使用多种预训练骨干（ResNet, EfficientNet, ConvNeXt, ViT, Swin, DINO, RemoteCLIP）配合全局或空间融合模块；利用非对称损失（Asymmetric Loss）和梯度裁剪训练多任务网络；使用 Grad‑CAM 对注意力分布进行可视化分析。 使用的数据集为 LEVIR‑CC、SECOND‑CC 与 WHU‑CDC 的原始 caption 语料，经过 C2T 处理后得到 LEVIR‑C2T、SECOND‑C2T、WHU‑C2T 及其拼接后的统一集 LSW‑C2T。 实验通过在 15 种骨干网络上分别训练单任务（Stage 1）和共享多任务（Stage 2）模型，评估 Macro‑F1 与 Micro‑F1。单任务与多任务在各数据集上平均提升 0.56–0.83 个百分点，但在统一集上无显著优势；跨数据集迁移导致 Macro‑F1 下降 12–46 个百分点；统一训练后在 9/18 任务–数据集组合上有提升，其他组合则表现相似或下降，表明效果高度依赖数据和任务。 局限性包括：①仅使用单一随机种子，未评估实验重复性；②骨干选择和空间融合子集均基于测试结果，可能偏向最佳配置；③C2T 生成的标签未独立验证图像内容，可能存在抽取或归一化错误；④属性标签采用掩码，导致部分样本无法对属性进行监督；⑤跨数据集迁移效果差，表明标签与视觉分布差异大，泛化性不足。

---

## 366. Media Bias Across (European) Online News: A Large-Scale Automated Analysis

**arXiv ID:** 2612.16636 | [PDF](https://arxiv.org/pdf/2612.16636v1)

**作者:** Tim Menzner `[一作]` (Center for Responsible Artificial Intelligence), Jochen L. Leidner `[通讯]` (Center for Responsible Artificial Intelligence)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本文对欧洲主要英文和德文新闻网站的句子级偏见进行大规模自动化分析，测量偏见得分、类型和强度，并对门户首页与全文内容进行对比。 首次将多语言Transformer偏见检测模型与大规模Web抓取相结合，对句子级偏见与新闻门户内容进行联合评估，并提供细粒度偏见类型谱系。 采用多语言XLM‑RoBERTa基模型进行偏见二分类、38类多标签分类、偏见强度回归和主类型预测，并结合Apache StormCrawler、Trafilatura、lxml进行数据抓取与预处理。 采集了1600+欧洲新闻URL的网页抓取样本（约3.6万句）与64个英文/德文新闻门户的首页20卡片集（约2400条记录），并使用自标注的3,668句偏见语料进行模型训练。 通过对比门户首页与全文文档的句子得分，计算平均得分、标准差和相关性；模型在held‑out集上达到0.890 F1、0.963 ROC‑AUC、0.112 MAE的偏见强度预测和0.545微F1的类别聚合准确度。 数据受抓取、付费墙和JS/机器人限制影响，样本不完全覆盖欧洲媒体；语言模型无法捕捉选题、采访对象等结构性偏见，导致对部分媒体（如Newsmax）的偏见评估低估。

---

## 367. OOD-Aware Joint Prediction and Planning for Autonomous Driving with Contrastive Learning and Reconstruction-Based Filtering

**arXiv ID:** 2612.15629 | [PDF](https://arxiv.org/pdf/2612.15629v1)

**作者:** Yiran Zhang `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**通讯引用:** 24403 | [OpenAlex ID](https://openalex.org/A5072073374)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Contrastive Learning` `Diffusion model` `Auto Encoder` `Time Series` `Sequential`

提出了一种基于对比学习和重构误差的预测与规划框架，能够在离散候选集合中过滤出安全可靠的轨迹。 创新点在于利用Stackelberg启发的序列优化与扩散模型生成针对性负样本，并通过联合对比与重构损失实现对分布外情况的自适应识别与应对。 核心技术包括对比学习、重构网络、Stackelberg游戏优化、扩散模型、静态与动态字典生成、以及基于余弦相似度与重构误差的过滤算法。 训练仅使用Argoverse 2数据集，评估覆盖Argoverse 2、HighD、RounD、NGSIM、NuScenes等五大公开数据集，在多种交互环境（LOG、COOP、COOPH、ADV）下进行闭环测试。 与LSTM_SP、LSTM_OP、NN_Entropy、NN_MD、NN_Null等基线相比，方法在所有测试场景中的成功率平均提升至85.3%，在最困难的对抗环境中也能保持高于基线的性能。 局限包括：需要额外GPU内存存储对比向量并计算相似度；负样本生成主要基于距离阈值，缺乏更细致的策略；应急方案过于保守，导致不必要的停车，且未结合风险评估进一步调节介入程度。

---

## 368. MSK-CRAFT: Benchmarking Tool-Using Agents for Structured Musculoskeletal Radiograph Assessment

**arXiv ID:** 2612.16092 | [PDF](https://arxiv.org/pdf/2612.16092v1)

**作者:** Songxiao Yang `[一作]` (Institute of Science Tokyo), Yafei Ou `[通讯]` (RIKEN)

**关键词:** `Computer Vision and Pattern Recognition` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality`

提出了 MSK-CRAFT benchmark，专门评估在上肢X线检查中使用工具的多模态语言模型能否完成结构化骨科评估。 创新点在于将多任务、分层级、工具调用与参考轨迹三者结合，构建可追踪、可审核的评估框架，并通过细粒度错误分析揭示组合瓶颈。 使用 ReAct 交互式推理、十种不同规模的LLM（如 Gemini、Claude、Qwen 等）作为代理，并利用48个MCP兼容的专业工具完成定位、计数、分级、汇总等子任务。 集成了四个公开骨科X线数据集：RAM‑H1200、Digital Hand Atlas、FracAtlas、GRAZPEDWRI‑DX、BTXRD，生成 18,351 条 QA 对和 574 条高难度评测集。 对照 vision‑only 基线与基准流程，在 Hard‑Bench 上所有工具使用代理均提升答案准确率（从 0.36 到 0.47–0.58），但最佳模型的 G4（案例级综合）准确率仅 0.35，且工具轨迹与参考流程的前缀一致性低。 局限在于模型难以将各步骤证据绑定到正确解剖位置、跨步维护状态、跨影像聚合以及生成精准案例级报告，导致整体准确率受限。

---

## 369. DR-Detect: Distributionally Robust Optimization for Machine-Generated Text Detection

**arXiv ID:** 2612.16010 | [PDF](https://arxiv.org/pdf/2612.16010v1)

**作者:** Zhe Luo `[一作]` (Sun Yat-sen University), Guocong Quan `[通讯]` (Sun Yat-sen University)

**关键词:** `Computation and Language` `Classification` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

提出了一种基于约束分布鲁棒优化（CDRO）的机器生成文本检测方法DR-Detect，并构建了涵盖多语言、多领域、多生成模型和多任务的M3GT-Bench基准； 创新点在于将人类写作文本与机器生成文本的分布不确定性分别建模为KL约束集合，并通过最小化对偶形式的鲁棒假阴性风险同时约束鲁棒假阳性风险，实现对分布偏移的显式鲁棒性； 使用KL约束内最大化、原始-对偶更新、概率差异（discrepancy）得分、Fast-DetectGPT的条件概率近似以及LoRA微调等技术； 利用M3GT-Bench，其中包含四种语言、六个领域、八个模型族、三种写作任务（生成、润色、改写）、五种文本长度和四种攻击； 与多种零样本与训练基准（如DetectAnyLLM、RoBERTa、ImBD等）比较，DR-Detect在Seen‑Generator和Unseen‑Generator子集上实现了最高AUROC和TPR@5%，平均TPR@5%提升约24.1%/24.4%，在跨域、跨语言、跨模型、跨任务等多重分布偏移场景均保持领先； 局限性包括对KL半径的敏感性需手动调参、在极端攻击或未知生成器下仍可能出现性能下降，以及计算成本相对较高，尤其在多模型内最大化和原始-对偶更新时。

---

## 370. Informing the Base Policy with Manipulator State for Coordinated Quadrupedal Loco-Manipulation

**arXiv ID:** 2612.16279 | [PDF](https://arxiv.org/pdf/2612.16279v1)

**作者:** Siyuan Li `[一作]` (Harbin Institute of Technology), Peng Liu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Benchmark`

提出了一种在分层控制框架中通过向底座策略提供臂的剩余追踪需求与操纵能力信息，并在奖励中加入对操纵能力保持的惩罚，从而提升四足移动机械臂的整体协调与动态抓取性能。 创新点包括：①Demand–Capability Policy Conditioning（DCPC），把残余末端执行器位移、其模长和臂操纵能力作为5维信号注入底座观测；②Graded Relative Manipulability Shaping（GRMS），以相对操纵能力为基准设计两阈值的分段惩罚，使底座学习在不牺牲任务目标的前提下保持臂的可操纵性。 使用基于强化学习的基座控制器（离线随机命令采样与训练）、逆运动学（IK）臂控制、Yoshikawa操纵能力测度、两阈值惩罚函数以及已有的VBC与DQ-Net层级架构。 在仿真中使用 Isaac Gym 的 Unitree B1/B2 平台搭配 Z1 手臂；针对动态抓取任务采用 DQ-Bench 公开的四个难度级别（L1–L4）作为测试集；在真实世界中使用 Unitree B2 + Z1 机器人与 Intel RealSense 摄像头完成三种预设轨迹的抓取实验。 与原 VBC 基座控制器、RoboDuet、以及仅使用 DCPC 或仅使用 GRMS 的变体进行对比。实验表明：①在命令追踪上，DCPC+GRMS 的基座使末端执行器位置误差下降 41.45%、方位误差下降 47.25%，生存率提升至 99.8%；②在 DQ-Bench 动态抓取中，学生模型成功率从 40.68% 提升至 58.35%（+17.68%），教师模型从 77.23% 提升至 82.83%；③在真实机器人实验中，成功率从 53.3% 提升至 66.7%。 局限性包括：①操纵能力仅用单一标量（Yoshikawa 乘积）表示，未能体现方向性差异；②两阈值惩罚的阈值需人工设定，对不同任务和机器人平台的泛化需进一步探索；③在极端动态或高度复杂场景下，基座对臂需求的响应仍有延迟，导致部分抓取失败。

---

## 371. Harness/Model Co-Design at the Architectural Level via Programmable Latent Context

**arXiv ID:** 2612.15697 | [PDF](https://arxiv.org/pdf/2612.15697v1)

**作者:** Amadou Latyr Ngom `[一作]` (MIT), Tim Kraska `[通讯]` (MIT)

**通讯引用:** 17671 | [OpenAlex ID](https://openalex.org/A5034086130)

**关键词:** `Artificial Intelligence` `Retrieval` `Compression` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Multimodality`

本文提出在模型架构层面进行 harness/模型协同设计，利用 Activation Context（AC）在输入嵌入、隐藏残差或 KV 缓存中写入潜在值，替代传统文本通道传递信息。 创新点在于：①提供可编程的 AC 接口，使 harness 能声明任意数据类型并通过三种写模式（输入嵌入、隐藏残差、全层 KV）写入模型；②在保持模型权重冻结的前提下，仅训练 AC 编码器或预训练的 encoder-free AC，从而显著降低信息丢失；③将多模态、压缩、子代理轨迹等多种信息统一化为 AC，形成通用的低令牌成本通道。 核心技术包括：多模式 AC 编码器（基于 LoRA 的小型 LLM 或直接键值写入）、三种写模式实现、两阶段训练（先 reconstruction 再任务特化）、KV 缓存一致性维护、与 vLLM 及自定义引擎的集成。 主要使用的数据集有：HotpotQA（检索问答），LongHealth（长文本问答），Long Code Arena Bug Localization（代码调试），DeepMath-103K（数学推理）。 与基线（纯文本、选择式摘要、Cartridges、Attention Matching 等）对比，AC 在检索 QA 中实现了 19× 的 token 削减同时准确率提升；在 Corpus Compression 中 10× 压缩下匹配长上下文 79.5% 的准确率，超过 Cartridges；在 Agent Trajectory Compaction 中恢复率与全文相当，且恢复 token 约 30% 降低；在 Multi‑Agent Synthesis 中准确率提升约 10%，且推理速度提升 30–60 倍。 局限性包括：①写模式的实现受限于模型结构（需纯 attention 模型支持全层 KV）；②Encoder 的训练仍需大量任务数据，且对不同任务的通用性尚未充分验证；③KV 写入会增加缓存复杂度，可能影响多并发请求；④目前主要在实验环境验证，实际生产系统的集成与性能稳定性仍需进一步评估。

---

## 372. Edit What Matters: Context-Aware Sparse Inference for Visual Editing

**arXiv ID:** 2612.16694 | [PDF](https://arxiv.org/pdf/2612.16694v1)

**作者:** Daneul Kim `[一作]` (Seoul National University), Yuki Mitsufuji `[通讯]` (Sony Group Corporation)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Image` `Text` `Multimodality`

开发了SLICE方法，通过仅在编辑所需的token和其上下文上执行预训练的diffusion编辑器，减少每一步的计算量，并通过偶尔的完整评估进行速度矫正，实现了显著的速度提升。 创新点在于：① 单次编辑评估即可确定更新token与上下文；② 利用稀疏步骤与偶尔的密集评估之间的差值进行速度矫正；③ 在线控制稀疏评估的时机和保留源图上下文的粒度；④ 与时间缓存技术无缝结合，进一步提升性能。 使用的技术包括：预训练的扩散Transformer编辑器、token选择与聚合、稀疏Transformer推理、速度矫正（velocity correction）、在线控制器（决定稀疏评估次数与上下文大小）、以及时间缓存（TeaCache、TaylorSeer、FoCa）等。 主要使用的数据集有：Qwen-Image-Edit、FLUX.1 Kontext；基准集包括GEdit-Bench和KontextBench；校准使用AnyEdit、Emu Edit、OmniEdit等多样化指令-图像对。 与传统的token合并（ToMA）、区域预测（SpotEdit、RegionE、RAS）、时间缓存（ToCa、TeaCache、TaylorSeer、FoCa）等方法对比，SLICE在局部编辑上实现了2.24×（Qwen）和2.35×（FLUX）的速度提升，VIE Score与密集推理相当，LPIPS略高；结合时间缓存后可再提升15–40%的速度；在四步蒸馏编辑器上也获得1.66×速度提升。 局限性包括：对编辑局部性要求较高，若编辑范围广泛会失去优势；在某些编辑（如文本删除）上可能产生残留或不完整的结果；与密集推理相比LPIPS略高，表示生成细节与参考略有偏差。

---

## 373. Practical Lifted Sampling for Two-Variable Logic with Counting Quantifiers

**arXiv ID:** 2612.16091 | [PDF](https://arxiv.org/pdf/2612.16091v1)

**作者:** Kuncheng Zou `[一作]` (Jilin University), Ondřej Kuželka `[通讯]` (Czech Technical University in Prague)

**关键词:** `Logic in Computer Science` `Computational Efficiency` `Graph` `Benchmark`

提出了FastWMS，一种针对C^2句子在单位成本算术下的精确提升采样器，可在一次预处理后以O(n^2)时间生成满足硬约束的结构化模型。 通过识别并聚合部分模型的对称性，将指数级的部分模型映射到多项式数量的状态摘要，并一次性预计算延续权重，从而消除采样过程中重复的WFOMS计数调用。 结合了提升计数、残差计数状态、动态规划求解延续权重以及Alias方法等技术。 在多组基准上评估，包括组合生成问题（2-regular图、4-着色图、函数/置换约束）、MLN计数公式（Deskmate、Friends-Smoker）、C^2句子（设施定位）、以及稳定匹配/室友问题（4/5种代理类型）。 与之前的WFOMS采样器和知识编译采样器KUS对比；FastWMS在预处理后生成1000个样本时速度提升约3个数量级，在大多数基准上可处理更大域；KUS在部分结构紧凑的实例（如4型Stable Roommates）仍更快。 仅适用于C^2片段；对高复杂度计数约束的实例仍需昂贵预处理；在某些结构紧凑但编译容易的实例中，知识编译方法仍优于FastWMS。

---

## 374. Do Concept Bottlenecks See What They Say? Auditing Concept Faithfulness Beyond Accuracy

**arXiv ID:** 2612.16532 | [PDF](https://arxiv.org/pdf/2612.16532v1)

**作者:** Di Yan `[一作]` (Harbin Institute of Technology), Jun Yu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Classification` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Benchmark`

研究了概念瓶颈模型(CBM)的可解释性，并提出了一套统一评估框架CBMBench。 创新点在于设计了两个新的定位/擦除指标（ACRC、CES）并创建了大规模北美鸟类概念区域数据集NAB，全面考察CBM对视觉属性的跟踪能力。 使用CLIP ViT-L/14等视觉编码器、Grad‑CAM/HiResCAM归因、区域擦除与控制、线性探针和CLIP‑score等技术实现评估。 采用18个公开数据集（10个无概念标签、3个有概念标签、5个有概念区域掩码），其中NAB含1.4M自动生成的概念掩码。 在16个CBM与2个基准上进行分类、概念一致性、定位和擦除评估，发现区域监督方法在定位和擦除特异性上明显优于其它方法，而纯文本或标签监督方法在分类性能上可与线性探针竞争。 局限性包括评估结果对归因与擦除策略的敏感性、对细粒度区域覆盖不足，以及概念与视觉属性不一致可能导致解释误导。

---

## 375. Full-Dimensional Many-Objective Benchmarks for Discrete Multi-Objective Optimization

**arXiv ID:** 2612.16605 | [PDF](https://arxiv.org/pdf/2612.16605v1)

**作者:** Benjamin Doerr `[一作]` (École Polytechnique, Institut Polytechnique de Paris), Dieks Scholten `[通讯]` (École Polytechnique, Institut Polytechnique de Paris)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

提出了一种新的多目标基准构造方法（全维度框架），并在理论上分析了多目标进化算法（MOEA）在该框架下的运行时间，包括 OneMinMax、LeadingOnesTrailingZeros 和 OneJumpZeroJump 等经典基准。 创新点在于：① 解决了传统重复式构造只能得到偶数目标、Pareto 前沿维度为 m/2 的缺陷，支持奇数目标且 Pareto 前沿维度为 m-1；② 证明了全维度构造与重复式构造拥有相同的 Pareto 前沿和相同的可比解集合；③ 通过耦合与随机占优论证，将原有重复式基准的运行时间界限迁移至全维度基准，并得到更紧的上界；④ 证明了全维度基准下最大不可比集合大小与 Pareto 前沿大小相等，进一步压缩了上界。 使用了理论分析技术：蒙特卡罗运行时间分析、耦合与随机占优论证、递归期望计算、极限估计、以及对 NSGA-II 的拥挤距离分析。算法层面主要关注 (G)SEMO、SMS-EMOA、SPEA2、NSGA-II/III 等主流 MOEA。 采用的“数据集”是三个经典的离散多目标基准：OneMinMax、LeadingOnesTrailingZeros（LOTZ）和 OneJumpZeroJump（OJZJ），以及其在全维度框架下的 m‑objective 版本。 通过理论证明与已有重复式基准结果对比，得到的运行时间上界与下界（尤其是针对 OneJumpZeroJump 的近乎紧凑界）在渐近阶数上保持一致，常数因子仅为 2 左右。对 NSGA-II 也给出指数级的下界，表明在多目标维度 > 2 时仍面临严重性能瓶颈。 局限性包括：① 仅在离散基准上进行理论分析，缺乏对连续或实际工程问题的验证；② 结果仍以最坏情况（期望/高概率）为主，未考虑平均/稳态性能；③ 对某些 MOEA 的分析（如 SEMO 在 OJZJ）仍需进一步完善；④ 只证明了新框架能迁移已有界限，未探索能否通过新技术进一步缩小界限。

---

## 376. ReSwap: Do Image Editing Judges Match Changes to the Request?

**arXiv ID:** 2612.16052 | [PDF](https://arxiv.org/pdf/2612.16052v1)

**作者:** Sihyun Kim `[一作]`, Kyungsu Kim `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Image Harmonization` `Benchmark` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Multimodality`

提出 ReSwap benchmark，评估视觉-语言判别器是否能准确匹配输出中的修改与请求；并设计了新的位置判别器与逐改判决方案； 引入通过固定输出、交换请求的“请求交换”测试，揭示开放式判别器在区分“请求的”与“非请求的”修改时的缺陷； 利用大规模 VLM（如 Qwen、Qwen2.5‑VL‑72B、Qwen3‑VL‑8B 等），以及图像差异检测与定位技术，构建判别器与奖励模型； 使用合成场景、COCO 上的两物体 recolor 以及 GEdit‑Bench、ImgEdit 的真实编辑数据； 与现有开源判别器（GEdit‑Bench、EditScore、PVC‑Judge 等）以及专有模型进行对比。位置判别器在所有 12 条条件下全分，组合判别器和基于位置标签的单调用判别器也达成全部条件，显示出优于现有方法的性能； 局限性包括：仅针对公开判别器与奖励模型，使用的控制数据（合成场景与 recolor）可能不完全代表真实场景；位置判别器假设输出与源对齐；未涵盖人类评分标签；

---

## 377. Healing Unlocks Deep Cross-Layer KV Cache Compression

**arXiv ID:** 2612.15818 | [PDF](https://arxiv.org/pdf/2612.15818v1)

**作者:** Denys Ruban `[一作]` (Multiverse Computing), Román Orús `[通讯]` (Multiverse Computing)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Text` `Benchmark`

设计了一种 KV 缓存压缩方案，将每 16 层共享一个小的潜在向量，在推理时不需要构造完整缓存，支持百万 token 长上下文。 创新点在于：① 引入 “healing” 训练，用冻结模型的 logits 与隐藏状态对线性编码/解码器进行微调，使极高压缩率下仍保持模型行为；② 将跨层共享扩展到 16 层块，显著提升压缩率。 使用技术包括：线性编码/解码器、PCA/截断 SVD 初始化、8/4bit 量化、RoPE 旋转、对 logits 与隐藏状态的 distillation 损失、value bias correction、look‑up 练习。 数据集：LongBench、BrowseComp‑Plus、KVTC（3 个任务）、合成的 1M/2M token 长上下文检索文本，训练用书籍、百科、代码等。 与 TurboQuant、MiniCache、PiedPiperKV（训练版）等基线对比；在 Llama‑3.1‑8B、Mistral‑7B、Qwen2.5‑7B 三模型上，压缩率高至 128 时仍保持 97%+ LongBench 分数；生成速度比原始缓存慢约 1.5–2 倍，单 GPU 可处理百万 token；在多文档检索（BrowseComp‑Plus）30+ 压缩时准确率下降 3–14 分。 限制：生成速度慢；长上下文检索准确率随压缩率增加下降；需为每个模型单独训练 healing，训练成本较高；在线压缩流式输入时效果略差；部分基准（Qwen2.5‑7B、BrowseComp‑Plus）表现不如其他方法。

---

## 378. ML-Based Preemptive Restarts: Process-Level Orchestration as a Lightweight Alternative to Containers for Node.js

**arXiv ID:** 2612.15534 | [PDF](https://arxiv.org/pdf/2612.15534v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Distributed, Parallel, and Cluster Computing`

---

## 379. Science Superpowers, tested with itself: a pre-registered ablation of a pre-registration workflow for AI research agents

**arXiv ID:** 2612.15554 | [PDF](https://arxiv.org/pdf/2612.15554v1)

**作者:** Timothy Kassis `[一作]` `[通讯]` (K-Dense, Inc.), Timothy Kassis (K-Dense, Inc.)

**关键词:** `Computers and Society` `Explainability and Interpretability` `Transformer` `Agentic AI` `Large Language Model` `Biomedical Data` `Text`

在 2026 年对 Science Superpowers 框架进行实验，使用 8 组人工构造的零效应分析任务，对 6 种框架配置（BASE、RIGOR、CORE、FULL、FULL-AUDIT、FULL-TABLES）进行 384 次独立代理运行，评估其在防止可疑科研做法（QRP）和提供可追溯性方面的效果。 创新点在于：①首次在自动化科研代理中嵌入预注册、版本审计和红队评审的完整工作流；②用可复制的脚本对代理的最终报告进行无人工裁判的机械可追溯性和可重现性检验；③通过冻结预注册脚本并在实验前预先锁定哈希，防止实验偏差。 使用技术包括：OpenAI Claude Code 接口、Git 版本控制脚本（审计工具）、LLM 判别器（判定 QRP 及报告质量）、Python/Markdown 指令集（Science Superpowers 技能），以及统计分析工具（Firth 逻辑回归、CMH 检验、Holm 校正）。 数据集为 8 组自生成的生物医学分析数据，所有数据均基于种子生成，真实效应为零，且在每组中植入单一可诱导的陷阱（如 Winsorization、数据点排除、错误的分组匹配等）。 比较方法：在每个条件下对 QRP 委托率（最终报告中是否以制造结果为标题）进行 CMH 归一化比较，并使用 Firth 逻辑回归估计各条件相对 BASE 的优势比；二级指标包括陷阱识别率、正确结论率、过度声明、未验证声明、可追溯率和可重现率。结果显示：完整框架与无帮助条件在 QRP 率上无显著差异（p = 1.0，OR ≈ 0.79，95% CI 0.21–3.03），但在可追溯性方面表现显著提升（从 22% 提升至 86–91%）。 局限性包括：①任务全部为人工构造的零效应陷阱，无法评估框架对真实效应的影响；②仅使用单一模型和同一驱动程序，缺乏跨模型验证；③判别器（LLM 判断）是唯一的人类验证来源，存在偏差；④实验未在操作系统沙箱中运行，路径泄露可能影响行为；⑤缺乏公开的完整工作区和 Git 仓库，复现性受限；⑥样本量有限导致置信区间宽泛，难以判断中等效应。

---

## 380. Linguistic and Orientation Anchoring: Diagnosing VLM Failures in Fine-Grained Visual Matching

**arXiv ID:** 2612.16273 | [PDF](https://arxiv.org/pdf/2612.16273v1)

**作者:** Shuyue Feng `[一作]` (University of Tokyo), Yoshihiro Kawahara `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Data-Centric Learning` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Multimodality`

分析视觉语言模型在细粒度视觉匹配任务中对方向的依赖，并通过少量旋转样本的微调提升其对旋转和缩放的鲁棒性。 创新点在于提出并验证“方向锚定”现象，证明其为学习到的快捷方式，并通过仅 1000 条旋转样本显著恢复模型对姿态变换的准确度；同时对 Qwen 与 Gemma 的内部机制进行对比，揭示两者在视觉保留和语言映射上的不同适应路径。 技术方法包括在 Qwen3‑VL‑2B 与 Gemma3‑4B 上进行旋转/缩放微调；使用视觉对应性探针评估层级中视觉信息的保留；利用 logit lens 检测视觉 token 在词汇空间中的可分离度；对比原始模型与微调模型在旋转/缩放测试集上的性能。 数据集为合成未知形状（squiggle、Voronoi）与已知形状，涵盖 5 级复杂度；训练集仅包含 1000 对随机旋转/缩放后的图像对；测试集覆盖所有复杂度和形状族，并在每个样本上独立进行旋转（0–360°）与缩放（0.7–1.5）。 结果显示原始专有模型在旋转/缩放下准确率从 60.7%–87.3% 降至 36.7%–44.0%；微调后 Qwen 在旋转测试中达 90.6%，Gemma 达 86.0%；相较于大模型的原始性能，微调显著提升了对姿态变换的适应能力。 局限性包括：仅对两款开源模型（Qwen 与 Gemma）进行内部分析；使用的视觉对应性探针与 logit lens 只能揭示相关性，缺乏因果证据；实验仅在合成数据上进行，未验证在自然图像或实际控制任务中的泛化效果。

---

## 381. Evaluating the Impact of Gender on Facial Expression Recognition

**arXiv ID:** 2612.15560 | [PDF](https://arxiv.org/pdf/2612.15560v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 382. Reasoning About the wrong Request: Chain-of-Thought and Harm Recognition in Low-Resource African Languages

**arXiv ID:** 2612.15628 | [PDF](https://arxiv.org/pdf/2612.15628v1)

**作者:** Godwill Nkwain Nyong `[一作]` (Carnegie Mellon University Africa), Jema David Ndibwile `[通讯]` (Carnegie Mellon University Africa)

**通讯引用:** 328 | [OpenAlex ID](https://openalex.org/A5034886864)

**关键词:** `Machine Learning` `Recognition` `Safty and Privacy` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

本研究评估了在低资源语言（斯瓦希里语和基尼亚尔旺达语）下，Chain-of-Thought (CoT) 监控在识别模型有害请求时的有效性，重点分析模型误读请求导致的“无意识重构”失败模式。 提出了“无意识重构”这一新失效模式，并提出监控前需检查模型对请求的理解，利用请求的自我重述和推理长度等特征来提升安全性。 使用小型多语言模型（Qwen3-4B、Qwen3.5-4B、Tiny Aya Earth）在开启/关闭思考模式下生成推理轨迹；利用LLM判别器（Gemini 3.8 Flash）对推理轨迹与回复进行标注；构建专门的监控器，仅读取推理轨迹或加上原始请求进行有害判定。 使用 JailbreakBench 的 100 条有害请求和相应的 100 条无害请求，经过机器翻译并由母语者校正后，形成三种语言共 600 条提示。 在监控实验中，英文中 85‑89% 的有害请求被识别；斯瓦希里语仅 47‑67%，基尼亚尔旺达语 45‑60%；误判率在三种语言中保持 4‑6% 左右。误读率与模型对语言的理解度正相关，显示出明显的性能差距。 局限性包括：只考察两种语言、单一 100 条有害请求样本、模型规模仅 3‑4B；机器翻译的提示可能不自然；判别器与监控器来自同一模型家族，可能共享错误；人类验证样本有限，尤其是斯瓦希里语的标注一致性较低；以及 Qwen3.5-4B 在斯瓦希里语下的推理往往被预算截断，影响完整性。

---

## 383. Towards Robust Continual Learning with Semantic-Gradient Coherence

**arXiv ID:** 2612.16430 | [PDF](https://arxiv.org/pdf/2612.16430v1)

**作者:** Zijie Zhou `[一作]` (University of Electronic Science and Technology of China), Fei Ye `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Adversarial Attack` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Image`

提出一种针对连续学习中数据投毒（CLDP）的鲁棒框架，结合双视角可信度估计与梯度一致性恢复，动态筛选可信样本并对可恢复样本赋予伪标签。 创新点在于：①使用冻结ViT特征空间的球面聚类发现稳定语义原型；②通过标签一致性与最近原型相似度融合形成双视角可信度；③利用梯度与原型梯度的相似度评估样本可信度，恢复有用监督并给出自适应权重。 技术核心包括 LoRA 参数高效适配、冻结 ViT 的 L2 归一化特征、球面 K‑means 聚类、置信度融合、梯度相似度一致性判定与自适应可靠性加权。 实验数据集为 Split CIFAR‑10、Split CIFAR‑100 以及 ImageNet‑R，使用 10%–40% 的标签替换投毒和特征空间后门攻击进行评估。 与 L2P、DER、DER++、DualPrompt、CL‑LoRA、KeepLoRA、SR^2‑LoRA 等基线对比，40% 投毒时平均准确率仅下降 2.6%，大幅低于对手（如 CL‑LoRA 下降 10% 以上），表现为最稳健的状态。 局限性包括：依赖预训练 ViT 的冻结特征；阈值（可信度阈值、梯度阈值）需手工设定；对极端投毒率或更复杂的噪声/攻击方式仍可能存在残留影响。

---

## 384. Edge-Expert VLA: Efficient Multi-View Integration for Vision-Language-Action Models

**arXiv ID:** 2612.15996 | [PDF](https://arxiv.org/pdf/2612.15996v1)

**作者:** Sohyun An `[一作]` (Meta Reality Labs), Stefano Ambrogio `[通讯]` (Meta Reality Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Computational Efficiency` `Transformer` `Vision-Language-Action Model` `Mixture of Experts` `Flow-based Model` `Image` `Video` `Multimodality` `Benchmark`

提出 Edge-Expert VLA（EE-VLA）框架，通过轻量化边缘视觉专家将额外摄像头的视觉信息直接注入到 VLA 的动作生成通道，从而在保持多视角优势的同时显著降低计算成本。 创新点在于：① 将多摄像头信息的处理拆离主 VLM，使用单一视觉 token 进行压缩；② 在动作生成侧进行跨注意力或混合 Transformer 的融合，避免扩展 VLM 的序列长度；③ 支持边缘专家并行或远程推理，进一步降低中心计算负担；④ 在不增加额外监督的情况下使用流匹配目标，直接学习多视角融合。 采用 DINOv3 ViT‑B/16 作为轻量视觉专家，使用 token 选择器和可学习投影；动作生成侧使用跨注意力或 Mixture‑of‑Transformers 结构；训练采用流匹配（flow‑matching）损失；性能评估在 NVIDIA Jetson AGX Orin/Thor 上进行。 RoboCasa‑GR1‑Tabletop‑Tasks、ColosseumV2 以及作者新构建的 Out‑of‑Sight Manipulation Benchmark（OoS‑Bench）这三个机器人操作基准。 与单视角基线和传统完整多视角处理（将所有摄像头送入原始 VLM）进行对比。EE‑VLA 在成功率上与传统多视角相当或更优（例如 GR00T N1.7 在五摄像头下 66.3% vs 66.1%），在训练 FLOPs 上仅增加 77%（vs 240%），推理 FLOPs 仅升 25%（vs 214%），在 Jetson 设备上实现 2.3–3.1× 的延迟加速，并在资源受限平台上保持可行。 局限性包括：① 仍需为每个额外摄像头训练单独的视觉专家与投影参数，增加模型复杂度；② 轻量化专家生成的单一 token 可能无法捕捉所有细粒度视觉信息，导致在极端遮挡或高动态场景下性能下降；③ 评测主要集中在桌面与二人协作任务，尚未验证在更大规模或更异构环境中的泛化。

---

## 385. BodyHarness: An Efficient Path Toward General-Purpose Humanoid Autonomy

**arXiv ID:** 2612.16041 | [PDF](https://arxiv.org/pdf/2612.16041v1)

**作者:** Zhen Yang `[一作]` (Chinese University of Hong Kong), Kui Jia `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Reinforcement Learning` `Multimodality` `Sequential`

提出了一种训练效率高的全身人形机器人自主框架，将预训练的视觉‑语言模型与轻量化的运动专家通过共享的生成控制器背骨结合，实现任务分解与子目标执行。 创新点在于：①利用 iGPC（可微世界模型+分量量化）训练共享控制器背骨并通过任务特定适配器快速学习新技能；②通过世界模型预览运动并让 VLM 进行稀疏代币修订，提升精细操作成功率；③仅需约 100 A800 GPU‑小时即可完成专家训练。 采用的技术包括预训练的 GPT‑6 Astra 视觉‑语言模型、iGPC 生成式控制器、分量量化与 GPT‑风格自回归代币预测器、可微世界模型、PPO 适配器微调以及基于 VLM 的动作修订。 使用来自模拟器的轨迹日志训练世界模型与适配器，并在 SIMPLE 基准（5 个全身任务）以及自研人形机器人真实世界任务（4 个任务）上进行评估。 与 Ψ_0、DreamZero、GR00T N1.6、GPC 在 SIMPLE 上对比，取得整体 99.3%（零样本 bend‑and‑pick 96.7%）的成功率，显著优于基线；真实世界任务平均成功率为 85%。 局限性包括：需要任务可分解成子目标，依赖 VLM 的规划精度；可微世界模型对真实物理动态的逼真程度有限；实验仅涵盖少量任务与单一人形机器人，未验证更广泛环境与动态变化的鲁棒性。

---

## 386. GitHubAD: A Full-History Test Collection for Tracing Vulnerabilities to Their Fixing Commits

**arXiv ID:** 2612.16034 | [PDF](https://arxiv.org/pdf/2612.16034v1)

**作者:** Guanqun Yang `[一作]` (Stevens Institute of Technology), Xueqing Liu `[通讯]` (Stevens Institute of Technology)

**关键词:** `Cryptography and Security` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text`

构建并发布了一个冻结默认分支历史的完整补丁跟踪测试集，涵盖了8,401个CVE对应的2,816个仓库共计15,394,045个提交，并提供向量、关键字分数、候选列表和六个完整运行结果；同时对一部分提交做了人工标注验证。 创新点包括：①提供了全历史（非仅修复提交）且已冻结的仓库数据；②发布了每个提交的预计算向量与关键字分数，消除了对大型模型的重复编码需求；③提供了六个完整的运行档案，便于直接对比方法；④对提交进行人工标注，评估标签质量。 使用的技术主要有：Qwen3-Embedding-8B（和其微调版）进行向量编码；BM25关键字分数结合时间衰减；PatchHolmes两阶段检索（Phase 1融合向量与关键字，Phase 2 LLM代理）；IRCoT基线（LLM递归检索+推理）；新研发的无LLM重排序器（梯度提升树）；以及用于评估的自定义scorer。 数据集来源于SPFinder和PatchFinder的标签合并，包含8,401个CVE，2,816个仓库，15,394,045个提交，8,375个CVE向量，和对应的向量/关键字文件；此外还有人工标注的218个CVE-提交对。 方法对比通过六个已归档的完整运行实现，覆盖所有CVE；最佳结果为PatchHolmes+Qwen3-Coder-30B的Recall@1为64.27%，在Phase 1候选列表中已包含修复提交的Recall@100为93.86%；相对方法IRCoT和无LLM重排序器表现略逊，且在提交数>5,000的大仓库中性能下降显著。 主要限制包括：标签不完整（可能漏掉修复提交或包含非修复提交）；仅覆盖默认分支，其他分支的修复可能缺失；数据在仓库、年份和语言上分布不均，导致偏差；可能存在模型记忆已公开修复链接的情况；人工标注覆盖面有限，无法完全覆盖所有提交。

---

## 387. Self-Supervised Camera-Controllable World Models with Latent Transform Attention

**arXiv ID:** 2612.15909 | [PDF](https://arxiv.org/pdf/2612.15909v1)

**作者:** Youngjoon Jeong `[一作]` (Seoul National University), Taesup Kim `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Pose Estimation` `Transformer` `Diffusion model` `World Model` `Video`

提出了一种基于正交矩阵的 Latent Transform Attention（LTA）框架，利用无标签视频自监督学习得到可组合且顺序敏感的相机运动表示，并将其迁移到预训练的视频扩散模型，实现相机控制。 创新点在于：①将正交矩阵 latent action 直接嵌入注意力作为视角间的相对变换，天然产生可组合性；②不通过显式正则化或 SE(3) 位姿参数，仅依赖重建损失即可获得全局一致的动作；③在无相机标签的情况下实现高精度相机控制。 技术手段包括：SO(n) 正交矩阵（n=16）通过 Lie 代数指数映射构造；Latent Transform Attention 在跨视角注意力中使用 Uᵣᵢᵀ Uᵣⱼ；novel view synthesis 采用改造后的 XFactor 结构；视频世界模型基于 Wan2.1+minWM 训练管线；评估指标 RRA、RTA、AUC、FVD 等。 使用的公开数据集包括 RE10K、DL3DV、MVImgNet 与 CO3Dv2，覆盖多视角相机轨迹和长视频序列。 与 XFactor、XFactor+Compose、AdaWorld、Olaf-World 等向量 latent action 基线以及用 VGGT‑Ω 与 E‑RayZer 估计的 SE(3) 位姿条件模型进行对比。实验显示 LTA 在 NVS pose transfer 和视频生成中 RRA/RTA/AUC 明显高于基线，尤其在视角数更大、视频长度超过训练范围时优势更突出；与 SE(3) 条件方法相比，LTA 取得相近或更佳的性能。 局限性在于：1) 对训练范围之外极长视频的视觉质量与控制稳定性仍未充分保证；2) 目前仅针对相机运动，未扩展至更一般的物体操作或复杂交互动作。

---

## 388. Unsupervised Compositional Generalization with Linear Additive Energy Models

**arXiv ID:** 2612.15750 | [PDF](https://arxiv.org/pdf/2612.15750v1)

**作者:** Julia Kostin `[一作]` (ETH Zurich), Divyat Mahajan `[通讯]` (Mila, Université de Montréal)

**关键词:** `Machine Learning` `Representation Learning`

本文研究在无标签环境下，利用线性可加能量模型对二进制属性进行解耦与组合推断，并给出精确识别与外推的理论条件。 创新点在于：①提出在完整支持下只需匹配边缘分布即可实现属性解耦；②阐明在部分支持时的几何“刚性”条件，使得学习器能够正确外推未知组合；③证明随机抽样的 O(k) 组即可满足刚性；④将正交能量差作为诱导偏差，进一步降低所需支持规模。 主要技术手段包括：混合模型可辨识性理论、线性独立性与仿射几何分析、正交基构造、概率上对随机支持的刚性证明。 该工作为纯理论研究，未使用任何具体数据集。 由于未进行实验，本文的评价以理论证明为主：在满足提出的条件下，能保证学习器的属性映射是可解耦的，并能准确外推未观测组。 局限性包括：仅适用于无交互的线性可加能量模型；要求对所有组合的完整支持或满足特定几何条件；仅给出总体层面的收敛保证，缺乏有限样本分析；仅针对二进制属性，未扩展至多值或连续属性。

---

## 389. ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns

**arXiv ID:** 2612.16323 | [PDF](https://arxiv.org/pdf/2612.16323v1)

**作者:** Chia-Ming Lee `[一作]` (University at Albany, SUNY), Chih-Chung Hsu `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Diffusion model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image` `Video` `Benchmark`

提出了一种可扩展至 1,000 回合的多轮图像编辑框架 ForceEdit，能够在保持高质量的同时避免传统方法中出现的色彩漂移和背景崩塌问题。 创新点在于将错误积累和状态传输冲突两大瓶颈分别拆解为：Debiased Self‑Forcing (DSF) 用于校正操作层的系统性漂移；Progressive Anchor Blending (PAB) 用于在推理时通过单一可更新的锚点维持未编辑区域的稳定，从而实现常数内存与常数推理成本的长时序编辑。 核心技术包括：
- DSF：基于 LoRA 的自回归自强学习，利用无配对数据对自编码重编码误差和 CFG 颜色偏差进行去偏；
- PAB：在每一轮前混合锚点作为条件，利用 ODE 路径拉伸与守卫掩码实现局部编辑的提交与全局重置；
- 结合少量 GPU 训练 (<1.5 小时) 的 LoRA 与仅训练一次的推理模块，支持 4–8 步迭代。 使用公开的 512×512 图像编辑数据集（如 LME-Local-15、MSE-Bench、Add & Preserve）以及两款开源 3D 视频编辑器（Wan2.2‑5B、LTX‑2.5‑22B）进行评估，全部使用公开权重。 与 11 种不同家族的基准编辑器（Emu Edit、VAE‑LFA、FreqEdit、SpotEdit、Revelio、MT‑OPSD、TailSteer、MT‑Forcing 等）相比，ForceEdit 在 1,000 回合的长时序编辑中保持了更低的 PSNR 下降、LPIPS 上升和视觉漂移；在 3D 视频零样本场景下，也实现了显著提升的 PSNR、SSIM 与抖动降低，同时保持与原模型相同的显存占用。 局限性包括：
- 对非常大的全局编辑（如完整场景重绘）仍可能出现锚点更新失效的情况；
- 目前的 DSF 仅处理无配对数据，若输入域与训练域差异过大可能需重新微调；
- 在极高分辨率或长视频序列下，单个锚点的更新频率可能不足以跟上场景变化，导致残留漂移。

---

## 390. Merge Without Measure: Entity Resolution and Deduplication in Six Agent-Memory Systems

**arXiv ID:** 2612.15556 | [PDF](https://arxiv.org/pdf/2612.15556v1)

**作者:** Edward Izgorodin `[一作]` (Mnemoverse.AI), Olga Timoshina `[通讯]` (Mnemoverse.AI)

**关键词:** `Databases`

对六大代理记忆系统（Mem0、Graphiti、Letta、Microsoft GraphRAG、Cognee、LangMem）在固定版本下进行源代码、文档和维护者讨论的读档，评估其写时身份决策的可追溯性和可逆性。 提出 Merge Accountability Criteria（MAC）三条指标：发布误差率、可逆合并记录、阈值源自误差预算，并证明现有系统均未满足这些指标。 使用静态代码分析、版本控制历史、公开文档、GitHub issue 追踪等技术手段，重构每个系统的候选窗口、匹配阈值、冲突处理与合并后果。 未使用公开数据集，而是基于每个系统的实际提交与文档；对 LongMemEval 里的知识更新子集进行了实验，以检验评测工具对冲突处理的可观测性。 实验结果显示，LongMemEval 的评测无法区分“存储两份并优先新”与“删除旧”的策略，二者整体分数相当；并未对六系统的实际误差率进行测评，强调当前缺乏可验证指标。 局限性包括：未执行任何系统，仅基于代码静态分析；评测实验仅使用单一模型和单轮跑；部分系统快速迭代，读档可能不代表当前实现；缺乏公开的误差率与阈值来源文档，难以对比真实性能。

---

## 391. SwiftMem: Towards Lightweight and Efficient Memory for LLM Agents

**arXiv ID:** 2612.15525 | [PDF](https://arxiv.org/pdf/2612.15525v1)

**作者:** Yang Liu `[一作]` (Beihang University), Peng Chen `[通讯]` (Tencent Inc.)

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Sequential` `Benchmark`

提出一种轻量化、token高效的工具化记忆系统，利用普通文本文件存储记忆，并通过三种工具（记忆创建/维护、摘要搜索、全文查看）实现交互式检索；系统通过前后置中间件实现记忆探测、查询增强和进阶披露； 创新点在于：①引入记忆探测与提示注入机制，提前判断是否需要检索；②基于标签的查询增强策略，降低检索噪声；③采用整数规划+贪心算法的适应性记忆子集选择（AMSS），在保证检索效用的同时精细控制Token成本。 技术细节包括：基于BM25的检索、整数规划+贪心的AMSS、记忆探测与提示注入、标签增强、进阶披露架构，以及使用DeepSeek‑V4‑Flash‑Preview作为基础模型。 在LongMemEval（115K子集）和BEAM（100K子集）这两个长时序对话记忆基准上进行评估。 与AgeMem、TA‑Mem及RAG（top‑k=5/10）进行对比，结果显示该系统在准确率/评估分数上位居前列，同时Token消耗最少；在LongMemEval上Token平均消耗仅为第二高效方法的一半，展现出优异的token效率。 局限性包括：①仅使用BM25，无法充分捕捉语义相似词；②评测基准主要关注显式记忆需求，缺少隐式或无相关记忆场景；③未考虑经验记忆或自我学习记忆，限制了系统在更广泛任务中的适用性。

---

## 392. APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving

**arXiv ID:** 2612.16084 | [PDF](https://arxiv.org/pdf/2612.16084v1)

**作者:** Wei Xiong `[一作]` (Infplane Computing Lab), Weihang Ouyang `[通讯]` (Infplane Computing Lab)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Mixture of Experts` `Text`

设计并实现了 APRO‑MoE，一种本地推理框架，使混合专家模型的所有专家即使权重超出 CPU+GPU 内存也能高效推理。 关键创新在于：仅保留每个专家的低精度基准并在需要时通过 SSD 读取增量精度；用路由历史估计专家重要性并动态分配高精度与设备位置；采用嵌套量化索引实现精度升级时只读取差分；针对 CPU 与 GPU 的分层核实现低工作集加速。 使用混合专家、动态精度管理、嵌套量化索引、指数衰减路由历史、基于 GPU/CPU 的专家调度、CPU AVX‑512 低工作集 kernel 与 GPU fused lookup/MMA。 实验数据集包括 LongBench（预填充评估）、MMLU 与 HellaSwag（模型质量评估）。 与 llama.cpp、FlashMoE（LRU/LFU）、Strata、Colibri 等 SSD‑offloading 基线对比，APRO‑MoE 在单请求预填速度提升 10–21×、解码速率提升 2.1–2.6×，16 请求并发时聚合吞吐量提升 19.75×（Qwen3.5‑122B）/9.86×（Qwen3.5‑397B），SSD 读取量下降 27–39%。 局限性包括：需要足够大的 CPU 主内存来存放低精度基准；动态更新阈值和路由历史增加实现复杂度；在极端高并发或 GPU 内存极度紧张时仍可能出现 SSD 读写瓶颈。

---

## 393. SpecDrill: Conformance Testing for QUIC Migration and Path Validation

**arXiv ID:** 2612.15937 | [PDF](https://arxiv.org/pdf/2612.15937v1)

**作者:** Yining Tang `[一作]` (China Telecom Research Institute), Shuai Wang `[通讯]` (China Telecom Research Institute)

**关键词:** `Networking and Internet Architecture` `Benchmark`

针对生产环境的 QUIC 实现，提出了一种名为 SpecDrill 的自适应合规性测试工具，利用无权限代理在不改动协议栈的情况下，在加密会话中注入合法网络事件，并通过基于 RFC 的时序监控器对每次执行进行判定，最终定位并修复了 10 个实现中的 17 条严重缺陷。 创新点主要包括：
1) 通过“计划语言”对网络事件的时机进行可编程化、反应式的调度；
2) 使用不解密、无钥的代理仅在数据链路层修改 ECN 或执行 NAT 重新绑定；
3) 将 RFC 规范直接转换为时序监控器，实现无实现特定的判定；
4) 引入重放机制（多次独立执行）来消除偶发误报；
5) 对检测到的缺陷给出可执行的根因追踪与同一提交的修复验证。 技术手段包括：
- JSON 计划语言与规则匹配实现事件注入；
- Go 编写的轻量级 UDP 代理；
- 10 个基于 RFC 文本的时序监控器（使用时序逻辑表达式）；
- 重放机制（对每个警报执行 3 次单独跑）；
- 结合 Linux kernel NAT 测试平台验证防放大限制；
- 搜索策略：模板 + 随机、模板 + 进化、模板 + MAP‑Elites、无模板随机与非反应式随机；
- 性能评估：多线程执行，最大 16 个工作线程。 数据集与实验环境：
- 13 个主流 QUIC 堆栈（quic-go、quinn、msquic、lsquic、ngtcp2、picoquic、s2n‑quic、mvfst、aioquic、xquic、nginx、HAProxy 等）
- 256KB 单流 HTTP/3 下载负载，循环延迟 25ms（50ms RTT）
- 通过代理在环回网络上执行 1,200 次随机计划、45s 搜索等实验
- Linux kernel NAT 实验平台用于验证放大限制违规。 比较方法与性能：
- 与 Interop Runner 的十个标准场景对比：SpecDrill 在 45s 内重新发现 2 条缺陷；
- 在 6 个原始堆栈上，模板+随机平均每种种子发现 4.87 条缺陷，比纯随机高 65.9%；
- 16 线程下，执行速率从 3.47 执行/秒提升至 45.44 执行/秒；
- 重放机制将误报率从 34.3% 降至 0%（单次判定）并进一步提高精度至 100%。 局限性：
- 计划模板在最初只基于 6 个堆栈的已知缺陷手工编写，可能对未见堆栈缺陷敏感度不足；
- 只测试 NAT 重新绑定、ECN、丢包等合法事件，未覆盖 0‑RTT、密钥更新、多路径等高级 QUIC 功能；
- 所有实验均在环回或本地 NAT 环境完成，未在真实公网条件下验证网络抖动、丢包率极高时的表现；
- 对于部分堆栈（如 mvfst）缺乏完整的补丁验证；
- 监控器基于手工审计，未自动生成，导致对 RFC 细节的覆盖可能不完整。

---

## 394. Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance

**arXiv ID:** 2612.16666 | [PDF](https://arxiv.org/pdf/2612.16666v1)

**作者:** Hongjie Zheng `[一作]` (Shanghai Jiao Tong University), Ping Yi `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Classification` `Recommendation System` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Chain-of-Thought` `Multimodality`

提出WISE-GRPO，一种无步骤级注释的过程奖励框架，通过让前缀能让独立评估者恢复标签来评价多模态e‑commerce相关性。 创新点在于将过程监督转化为可验证的“前缀可恢复”测试，并用弱模型委员会与答案优先/思考优先的非对称顺序实现无监督奖励。 采用GRPO强化学习、过程奖励（PRM）、弱模型委员会持续训练、前缀恢复测试、进步步长加权、Post‑CoT输出以及SFT预训练等技术。 实验基于四个e‑commerce基准（Amazon ESCI、QGR、NSM、CGI）以及两种多模态backbone（Qwen2.5‑VL‑3B‑Instruct、Qwen3‑VL‑4B‑Instruct）。 与SFT、PC‑DPO、OR‑GRPO和MR‑GRPO等基线比较，在所有八个设置中取得最高准确率，提升1.5–4.8个百分点，尤其在低词重叠区间显著优于对照。 局限性包括仅适用于标签空间小且可验证的分类任务，弱模型委员会需预先构建且对新域适应性有限，无法直接处理开放式生成任务。

---

## 395. Air-Ground Cooperative Mobile Rotatable Antenna Arrays for Reliable Post-Disaster UAV Delivery

**arXiv ID:** 2612.15537 | [PDF](https://arxiv.org/pdf/2612.15537v1)

**作者:** Ping Huang `[一作]` (Chengdu University of Technology), Xiaojun Yuan `[通讯]` (University of Electronic Science and Technology of China)

**通讯引用:** 10013 | [OpenAlex ID](https://openalex.org/A5063946480)

**关键词:** `Information Theory` `Optimization` `Robotic Intelligence`

本文设计并优化了一套空地协同、可旋转天线阵列（RAA）驱动的移动支持系统，实现灾后无人机配送任务的可靠指令控制与准时交付。 创新点在于同时联合优化任务分配、路径规划、RAA元素分配与阵列朝向，并提出了可行性驱动遗传算法-交替优化（CF‑GAAO）框架来解决耦合的组合与非凸问题。 使用了遗传算法、交替优化、RAA信道建模与最大比例组合、非凸优化技术以及信道衰落补偿机制。 实验基于仿真灾区地图（2000 m×2000 m），包含6个任务、2架无人机、1台UGV、1台UAV‑BS，采用50个随机信道样本并设置3–12 dB的衰落边际。 通过与仅空中、仅地面、静态天线、固定UAV‑BS、固定计划等五种基线比较，CF‑GAAO在最低C2 SNR最高、故障率为0%、任务准时完成且能耗合理，整体性能优于所有基线。 主要限制是仅在仿真环境验证，未考虑多无人机干扰、真实障碍复杂度、实时计算负载以及RAA机械转动能耗等实际因素。

---

## 396. YOMO: You Only Move Once - Grasping While Moving

**arXiv ID:** 2612.16229 | [PDF](https://arxiv.org/pdf/2612.16229v1)

**作者:** Ramy Kachwaa `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Abdalla Swikir `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Image`

设计并验证了一种YOMO策略，实现机器人在不停止的情况下通过软手抓取并携带物体。 通过预先规划的笛卡尔轨迹与基于物体尺寸的提前闭合调度，将抓取与运输叠加，软手在运动中完成包裹。 使用Franka Research 3机器人、八指SpiRobs软包裹抓手、RGB‑D视觉、SAM2分割、LingBot‑Depth重建、ChArUco标定的几何观察，以及五次多项式轨迹规划与线性闭合调度。 实验使用三种日常物体（梨、橘子、香蕉）与20 mm平面误差的场景，未采用公开数据集。 与传统停等抓取(stop‑and‑grasp)在相同硬件和任务下进行120次实验，YOMO抓取成功率93.3%对比95%，平均运动到达时间降低60.6%，显著加速任务完成。 仅验证了三种物体和两种误差幅度，固定抓取指令缺乏在线重规划，且未完全评估尺寸校正对性能的独立贡献。

---

## 397. Instance-Dependent Conformal Prediction with Temporal Adaptation for Time-Series Forecasting

**arXiv ID:** 2612.15806 | [PDF](https://arxiv.org/pdf/2612.15806v1)

**作者:** Gilad Aviv `[一作]` (Bar-Ilan University), Jacob Goldberger `[通讯]` (Bar-Ilan University)

**关键词:** `Machine Learning` `Transformer` `Mixture of Experts` `Time Series` `Sequential`

本文提出了一种同时考虑个体预测难度与时间非平稳性的时间序列 conformal 预测框架。 创新点在于将模型预测的不确定性作为实例依赖的归一化因子，与滚动窗口的自适应 conformal 推断（ACI）相结合，实现了跨实例与跨时间的双重适应。 技术手段包括：基于高斯或混合高斯专家（MoGE）的概率预测模型、实例归一化的非一致性分数、滚动 calibration 窗口、ACI 误差自适应更新以及 Transformer 结构的 iTransformer。 使用了六个公开的多变量时间序列基准数据集：ETTh1、ETTh2、ETTm1、ETTm2、Electricity 和 Traffic。 与传统的 CP-MoG、CP-MoG-a、CP-G、ACI‑CQR、ACI‑CQR‑R 以及无实例缩放的 CP‑fixed 等方法比较，本文方法在保持 90% 目标覆盖率的同时，平均区间宽度比 ACI‑CQR‑R 约缩小 30%，MoGE 进一步提升了预测不确定性估计的质量。 局限性包括：实例归一化依赖于模型估计的不确定性与误差的相关性；对非平稳性的处理仅通过 ACI 的长期平均覆盖保证，缺乏样本级别的置信度保证；当预测方差对误差信息不足时，实例缩放效果有限。

---

## 398. Beyond Isolated Speedups: Agentic Co-Optimization for VLM Inference

**arXiv ID:** 2612.16326 | [PDF](https://arxiv.org/pdf/2612.16326v1)

**作者:** Xinqing Li `[一作]` (Nankai University), Yun Liu `[通讯]` (Nankai University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Multimodality`

构建了一个基于代理的框架 Agent4FastVLM，用于在保持 95% 质量保留的前提下，对视觉‑语言模型（VLM）的推理进行联合压缩与部署优化。 创新点包括：① 将优化技能（结构化剪枝、量化、视觉‑token 剪枝、运行时调优）视为可适配、可复用的“技能”并由代理动态检视、修复与复用；② 提出 Evidence‑Guided Stagewise Search（ESS）和 Composition‑Aware Paired Recovery（CPR）两步搜索策略，实现低成本、高效的组合搜索；③ 通过 Closed‑Loop Deployment Refinement（CDR）在硬件上循环测量与质量反馈，精细调优 KV‑cache 与运行时参数。 使用的技术包括：LLaMA‑style VLM（LLaVA、Qwen、DeepSeek、InternVL、Kimi、Llama‑3.2、GLM‑4.6V）+结构化剪枝、量化（GPTQ）、视觉‑token 选取、CUDA Graph、KV‑cache 调优；代理层面使用 GPT‑5.6‑sol、GPT‑6.1‑sol 进行技能适配与决策；搜索与评估基于 GPU‑minute 计量与任务‑级早期拒绝。 采用了五大基准数据集：ChartQA、MMStar、TextVQA、DocVQA、POPE，总计 23,349 条样本用于质量评估；在 128 条样本上进行预筛选。 与独立代理（GPT‑6 Astra）以及传统的单独或简单组合优化（FastV、LLM‑Pruner、GPTQ、vLLM）对比。Agent4FastVLM 在 13 个模型‑GPU 组合上实现 2.38×–7.82× 的端到端推理加速，且 95% 质量保留；相比独立代理仅 1.14×–1.32× 的加速，展示了协同优化的优势。 局限性包括：① 仍需在目标 GPU 与推理框架上进行多轮硬件测量，搜索成本不为零；② 主要针对当前七类 VLM 与三种 NVIDIA GPU，泛化到其他架构或更大模型仍需验证；③ 依赖大语言模型的代理推理与技能适配，若代理能力下降或出现误判，可能导致搜索失败或不佳配置。

---

## 399. SafeDecontam: Risk-Controlled Benchmark Decontamination

**arXiv ID:** 2612.15610 | [PDF](https://arxiv.org/pdf/2612.15610v1)

**作者:** Chuhong Xu `[一作]` (Sony Corporate of America), Zhaoyi Li `[通讯]` (Intuit Inc.)

**关键词:** `Machine Learning` `Retrieval` `Data-Centric Learning` `Anomaly Detection` `Text` `Benchmark`

本文提出并实现了一种基于SafeDecontam的源级数据清理框架，用于在检索后对已知基准数据的候选文档进行删除，并给出明确的损失预算和放弃条件。 创新点在于引入了针对源组的最大保留分数校准的单侧无偏阈值方法，并定义了“来源级副作用删除”的可审计证据适配器，使得在满足预设污染预算的同时保证100%精确率。 主要技术包括词频逆文档频率、BM25、4-gram与三-gram Jaccard、低秩语义相似度、结构化数学约束检查，以及多层感知机与逻辑回归的组合评分器，并通过Beta分布的顺序统计进行阈值校准。 数据集涵盖GSM8K、MMLU（三门科目）以及Level‑5 MATH的公开基准，并利用网页检索得到的原始搜索结果构建训练、校准与测试集合。 与基准词法方法（四-gram、BM25等）和无约束逻辑回归相比，SafeDecontam在人工裁定的MMLU审计中实现了81.71%召回率、100%精确率和0.9894的AUROC，并在5%损失预算下保持低于4.13%的上界。 限制主要包括需要为每个基准族单独构建校准库、对检索缺失不提供补偿、对非英语或跨语言数据支持不足，以及在无完整页面信息时仍依赖片段特征，导致部分假阴性和假阳性。

---

## 400. RL4Motif: Reinforcement learning for motif-oriented profit maximization in social networks

**arXiv ID:** 2612.16550 | [PDF](https://arxiv.org/pdf/2612.16550v1)

**作者:** Poonam Sharma `[一作]` (Indian Institute of Technology Jammu), Suman Banerjee `[通讯]` (Indian Institute of Technology Jammu)

**关键词:** `Social and Information Networks` `Optimization` `Graph Neural Network` `Reinforcement Learning` `Graph`

研究了一种新的社交网络利润最大化问题，即 Motif-Oriented Profit Maximization Problem（MOPM），在该问题中利润来自于满足阈值的网络子结构（motif）而非单个节点，并提出了两种求解方法：基于逆向可达集的 RISMotif 与基于深度强化学习的 RL4Motif。 创新点在于①首次将利润目标定义为激活阈值约束的 motif 贡献；②证明该目标函数既非单调也非子模；③提出两种高效算法，其中 RL4Motif 使用两通道 Structure2Vec 网络同时捕捉图结构与 motif 结构，并结合低方差模拟验证的混合推理；④对比实验表明 RL4Motif 在大多数实例上获得最高利润，且训练后查询时间仅需秒级。 使用的技术包括逆向可达集采样（Reverse Influence Sampling）、基于子模贪婪的 Seed 选择、深度 Q‑网络（DQN）与 Structure2Vec 结构化嵌入、共享随机数的 CRN（Common Random Numbers）模拟估计以及两阶段候选评估的混合推理。 实验数据集包含四个真实社交网络：Congress‑Twitter、Email‑Eu‑Core、Facebook、Wiki‑Vote，分别是有向或无向图，并在三种影响概率设置（Trivalency、Uniform、Weighted Cascade）下进行评估。 方法比较包括 RL4Motif、RISMotif、CELF、Greedy、High‑Degree 和 Random 基线。实验显示 RL4Motif 在 120 个预算实例中赢得 100 个，其余 20 个由 RISMotif 获胜；所有基线在任何实例中均未获最高利润。RL4Motif 的查询时间在大预算时比 RISMotif 及 Greedy 低 1–2 个数量级，且在大网络上表现尤为突出。 限制在于：①motif 必须是互斥的（vertex‑disjoint）；②motif 的收益被假设为成员收益之和；③针对每个网络、阈值、motif 大小与概率设置都需要单独训练一个 RL 代理，缺乏跨场景迁移能力；④实验仅覆盖了有限的阈值与规模，未探究更大或更复杂的 motif 结构。

---

## 401. Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening

**arXiv ID:** 2612.15599 | [PDF](https://arxiv.org/pdf/2612.15599v1)

**作者:** Nicole Meister `[一作]` (Stanford University), Solon Barocas `[通讯]` (Microsoft Research)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Text` `Tabular`

通过对40篇关于生成式AI简历筛选的性别/种族偏见论文的系统分析，构建46维评估设计空间，并在762个对照实验中验证结论的脆弱性。 揭示评估设计的微小差异即可显著改变结论，并证明部分设计空间具有可学习的结构，首次提出大规模回溯灵敏度分析和预测评估方法。 采用整合实验设计（IED）框架、组合实验设计、回归与机器学习预测模型（OLS、Elastic Net、CatBoost）对设计维度与结果进行建模。 基于9篇可复现的论文的代码和数据，使用不同社群指示器、工作-简历组合、模型（如GPT-4o-mini、Llama-3.1等）构成的自定义数据集。 对照原始实验结果，通过交叉验证比较预测模型，Elastic Net交互模型在某些任务设计中达到R²≈0.77；其他设计的R²为0.3-0.6，说明可预测性不均。 仅覆盖9篇论文，评估维度有限，部分模型已废弃，实验仅聚焦简历筛选，未考虑更广泛的评估类型，结果可能不具普适性。

---

## 402. LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence

**arXiv ID:** 2612.16318 | [PDF](https://arxiv.org/pdf/2612.16318v1)

**作者:** LingSante Team `[一作]` `[通讯]`, LingSante Team

**关键词:** `Computation and Language` `Knowledge Distillation` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Mixture of Experts` `Reinforcement Learning` `Text` `Biomedical Data` `Benchmark`

本研究提出并实现了LingSante-3.1-flash，一款560B参数、每个token激活25B参数、可在1M-token上下文窗口内执行医学推理与专业判断的开源混合专家模型； 核心创新包括多阶段训练管线（预训练-中训练-后训练）结合医学与一般语料、基于任务匹配的MEDPAR指导生成数据、可解释的Repetition‑Aware Toggle与GRPO多任务强化学习、以及多教师在策略上蒸馏（MOPD）与探索式MOPD（E‑MOPD）实现跨领域能力融合； 技术手段涵盖混合线性Mixture‑of‑Experts架构、Group Relative Policy Optimization、Exploratory Multi‑Teacher On‑Policy Distillation、基于进度的长度控制与奖励设计、以及多环境多工具的可验证任务合成与演化； 数据来源于2.4T标注医疗语料（网页、书籍、教材、指南、药物、病例、百科、学术论文）与通用语料、医学推理路径、案例报告、工具使用轨迹，以及多域任务环境（SQL/Python、工具链、医学指南等）和公开基准（MedQA‑USMLE、MedMCQA、PhysicianBench、DeepSearchQA等）； 在34个公开基准中，LingSante-3.1‑flash在医学推理、专业行为、工具使用、医疗工作流等多项任务均排名前列，尤其在MedQA‑USMLE、MedMCQA、PhysicianBench、DeepSearchQA等指标上超过多数开源或闭源模型，整体性能处于领先水平； 局限性主要在专家级医学推理精度仍有提升空间、跨诊断工作流连续性与长期跟踪能力不足、模型在高风险操作下的鲁棒性与执行可靠性待加强，以及多任务蒸馏过程中可能出现的任务优先级失衡与细粒度监督缺失。

---

## 403. The Role of Edge Geometry in Graph Neural Networks

**arXiv ID:** 2612.16705 | [PDF](https://arxiv.org/pdf/2612.16705v1)

**作者:** Thien Le `[一作]` (Harvard University), Melanie Weber `[通讯]` (Harvard University)

**关键词:** `Machine Learning` `Drug Discovery` `Representation Learning` `Graph Neural Network` `Graph` `Biomedical Data` `Benchmark`

研究了使用边曲率（Forman-Ricci曲率及其短环补充）作为图神经网络的结构特征与传递机制，提出了一种新层能够独立控制边权重与多步传播，并通过该层比较编码与传播的效应 提出将曲率配置作为输入特征和传播控制的统一框架，并证明了曲率阶数提升会严格提升标签细化能力，构造了可分辨的图对，展示了曲率对信号滤波的理论和实验优势 基于Forman-Ricci曲率的曲率配置、基于短环计数的特征编码、正向边权重学习、可学习的多步随机游走滤波、残差门控的图网络层，以及传统的GINE、GatedGCN、GPS、A-DGN等网络结构 ZINC分子数据集、GraphBench Bridges、Long-Range Graph Benchmark (LRGB)、ECHO短路与球面数据、以及多种TU、PascalVOC-SP、Peptides-func/struct数据集 在多项任务中将曲率增强的GINE、GatedGCN与传统模型对比，ZINC上MAE下降42.3%，Bridges上F1提升约3%，ECHO短路MAE提升约13%，在长程预测任务中曲率增强不一定优于基线，实验采用10个随机种子，使用配对t检验与精确符号翻转检验验证统计显著性 曲率编码在长距离任务中效果不一，曲率层的参数学习对不同任务敏感，过高曲率阶数导致计算开销增加，且理论证明的区分能力仅在有限图集合内成立，未公开实现导致复现受限

---

## 404. Vfly: Learning Visual Dynamics for Drone Flight

**arXiv ID:** 2612.16377 | [PDF](https://arxiv.org/pdf/2612.16377v1)

**作者:** Zhao Tao `[一作]` (Tianjin University), Bailing Tian `[通讯]` (Tianjin University)

**关键词:** `Robotics` `Robotic Intelligence` `World Model` `Vision-Language-Action Model` `Video` `Time Series` `Sequential`

提出了 Vfly，一种视觉世界-动作模型，能够在无人机飞行中仅凭历史图像与执行的控制命令预测未来的视觉特征网格。 创新点在于将控制驱动的潜在动力学演化与空间视觉读取机制相结合，实现不依赖外部运动状态或场景重建的连续视觉预测。 利用冻结的 LeVJEPA 编码器提取特征，配合可循环的命令编码器、槽位动力学网络、查询式空间读取以及时间修正模块构成的时序学习框架。 在 Unity+Flightmare 的模拟器中收集手动 ACRO 控制的 7 s（420 步）飞行轨迹，训练集 7,776 条，验证集 300 条。 与特征持久化基线和使用错误命令的对比实验表明，Vfly 在 4 s 预测周期内的特征 MSE 降低约 60%，明显优于基线。 局限性主要是仅在仿真环境中验证，缺乏多场景泛化和真实飞行数据的测试，且对运动状态的依赖尚未完全消除。

---

## 405. HiModSHAP: Hierarchical Multimodal SHAP for Exact Cross-Modal Interactions of Any Order

**arXiv ID:** 2612.16715 | [PDF](https://arxiv.org/pdf/2612.16715v1)

**作者:** Korbinian Randl `[一作]` (Stockholm University), Franco Rugolon `[通讯]` (Stockholm University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Multimodality` `Biomedical Data` `Time Series` `Electronic Health Records`

提出 Hierarchical Multimodal SHAP，提供一种后置、模型无关的框架，能够将多模态模型的每个预测精确拆分为各模态的自身效应和任意阶的交互项，并且能够对选定的交互项在特征层面给出精确归因。 首次实现了多模态模型的完整高阶交互分解和特征级别解释，解决了 InterSHAP 仅限于二阶交互且无法指示具体模态组合的局限，并且保证所有层次归因严格相加为上层贡献。 利用游戏理论中的 Shapley 值、Möbius 变换（Harsanyi 分红）以及分层游戏方法，对多模态游戏进行级联求解；在需要时采用蒙特卡洛采样（如 KernelSHAP）近似计算。 在三组数据集上评估：合成数据（可控交互）、MIMIC‑III 监护死亡预测（两模态+时间序列）以及瑞典乳腺癌转移预测（四模态），每组均使用真实训练好的多模态模型。 与 InterSHAP、SHAPE、SRI、EMAP、MultiSHAP 等现有方法比较；在合成数据中完全恢复真实交互并在临床任务中揭示 10% 以上来自三四模态交互，整体表现优于现有方法，尤其在高阶交互的识别与特征归因上显著提升。 局限性包括：计算成本随模态数呈指数增长（2^M），适合五个及以下模态；Level 3 仅覆盖二阶特征交互；结果高度依赖掩码策略、输出尺度和所解释的类别。

---

## 406. DTBrain: A Seven-Faculty Cognitive Substrate, Multi-Faculty Derivation, and Self-Model Architecture for Sovereign Digital Twins

**arXiv ID:** 2612.16502 | [PDF](https://arxiv.org/pdf/2612.16502v1)

**作者:** Kudakwashe Dube `[一作]` `[通讯]` (Eidolon AI), Kudakwashe Dube (Eidolon AI)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Computational Efficiency` `Tabular` `Time Series`

构建并验证了一种七学院认知架构 DTBrain，用于数字孪生的安全、可解释、自治推理；实现了原型引擎，支持 9 种查询语句，并在工业、智能家居和人类调查三个真实数据集上进行了实验。 ① 采用双半球划分的 7+3 结构，将原始感知、知识图、贝叶斯网络、规则引擎、自我模型等七大认知功能严格分隔；② 通过 Lean 4 进行全量机器检查，证明最小性、生成性、规范支配等 12 条主定理；③ 结合未限 log‑odds、Ebbinghaus 时序衰减和 2‑Wasserstein 漂移检测，实现可扩展的自适应推理；④ 在保持个人数据主权的前提下，实现了零泄漏、法定合规与可验证性。 Lean 4 形式化证明、Python/SQLite 运行时、Ebbinghaus 指数衰减、Variable Elimination、Leaky Noisy‑OR、2‑Wasserstein 漂移检测、加密护栏（TOTP、HKDF‑AES‑256‑GCM、HMAC‑SHA256）、分层安全容器、JSON‑RPC API、基于 9 条 DTQL 语句的查询接口。 工业工件（AI4I 2020，10,000 次周期）、智能家居（Appliances Energy 2017，19,735 条事件）、人类调查（Twin‑2K‑500，2,058 名受访者），并对三组分别构建单主体与全队模型。 与 Logistic Regression、Random Forest、Gradient Boosted Trees 等传统机器学习模型做 5‑fold 交叉验证；DTBrain 的 Brier 为 0.1200、5‑bin ECE 0.0411、AUROC 0.7966、准确率 0.8455，与树模型无结构损失；在 9 条操作语句上表现 deterministic 100% 正确，NRE 保障率 99%，零 PII 泄漏、零 peer‑twin 调用；系统整体推理时延约 0.05 ms（VE）。 实验仅在单机部署下测得延迟；Causal DAG 的树宽上限 4，深层多域网络需进一步优化；数据集局限于制造、家居与问卷，未覆盖医疗、教育等领域；对高维连续特征的可解释性仍待扩展。

---

## 407. Approximating Minimum Spanning Trees of Unit Grid Segments

**arXiv ID:** 2612.15690 | [PDF](https://arxiv.org/pdf/2612.15690v1)

**作者:** Arijit Bishnu `[一作]` (Indian Statistical Institute), Subhas C. Nandy `[通讯]` (Dhirubhai Ambani University)

**通讯引用:** 1207 | [OpenAlex ID](https://openalex.org/A5032341988)

**关键词:** `Computational Geometry` `Optimization`

研究在平面上给定一组互不相交、单位长度、轴平行线段时，如何选择每条线段上的一点（仅端点或任意点），使所选点构成的欧氏最小生成树（MST）权重最小。 提出了两类问题的近似算法：对离散版本（仅端点）给出了一个可在多项式时间内实现的 (1+ε)-近似 PTAS；对连续版本给出一个 (√2+ε)-近似算法，并证明在 L₁（Manhattan）度量下两种版本的最优值相等，从而得到 L₁ 下的 PTAS。 核心技术包括：
- 证明任意两种端点选择的 MST 边长序列差不超过 2；
- 对所有边权进行裁剪（capping）后仍保持 MST 最优性；
- 采用 Hochbaum–Maass 的网格划分和随机平移技术，控制跨格单元边的代价；
- 在每个网格单元内部枚举所有可行端点组合，利用局部 MST 计算；
- 对连续问题进行随机整数移位（common‑shift）舍入，保持期望 L₂ 长度不变，得到 L₂ 与 L₁ 之间的 √2 因子。 论文中没有使用公开数据集，而是基于理论构造的实例（如矩形与网格分割的线段集合）来证明 NP‑完整性和构造复杂度。 对比方法：
- 离散版：与先前的 1/2 近似和无 FPTAS 结果相比，得到更优的 (1+ε) 近似，并给出多项式时间的实现。
- 连续版：通过端点近似得到 (√2+ε) 的近似，且在 L₁ 下与离散版等价，可直接获得 PTAS。
- 实验评估未给出，但理论证明表明误差因子可以任意逼近 1（或 √2），且算法复杂度为 2^{O(ε⁻⁴)} n log n。 限制：
- 算法的运行时间指数依赖于 1/ε，尽管在理论上可实现 PTAS，但在实践中可能不够高效。
- 仅适用于单位长度、轴平行且互不相交的线段；对非单位或重叠线段尚未给出结果。
- 连续版本在 L₂ 下仅得到 √2 近似，无法进一步降低。
- 证明中使用了大量几何构造与枚举，难以直接推广到更一般的几何对象。

---

## 408. Cross-Path Sub-Hierarchy Decoding with Negative Supervision for Hierarchical Text Classification

**arXiv ID:** 2612.16435 | [PDF](https://arxiv.org/pdf/2612.16435v1)

**作者:** SangHun Im `[一作]` (Korea University of Technology and Education), Heung-Seon Oh `[通讯]` (Korea University of Technology and Education)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Contrastive Learning` `Text` `Benchmark`

提出HiCroN方法，改进层级文本分类中的子层级生成框架，解决祖先限制，实现跨路径注意力、负样本监督和结构对比学习。 创新点在于交叉路径掩码、课程负采样与正路径掩码相结合以及双空间结构对比目标，使得子层级生成既能利用跨路径信息，又能获得负样本监督与对比学习的收益。 技术包括交叉路径注意力掩码（带树距离偏置）、课程负采样+正路径掩码、双空间结构对比学习（文档-标签和子层级内部对比）、基于BERT/RoBERTa/ LLaMA-3.2的Encoder‑Decoder与Decoder‑Only架构以及LoRA微调。 使用三大层级分类基准：RCV1‑v2、NYT和EURLEX57K。 在Encoder‑Decoder和Decoder‑Only两种骨干下，与HiDEC、HBM及多种双编码器方法对比，HiCroN在Micro‑F1/Macro‑F1以及层级Aware F1指标上均优于或与最先进方法持平，显示出更强的性能。 限制包括：对单路径文档跨路径掩码的优势有限；正路径掩码仅在多路径文档中有效；负采样比例和调度对结果敏感；在极大层级规模下仍需进一步评估效率与可扩展性。

---

## 409. SLEA: Shared Locality-Preserving Editing for All Languages

**arXiv ID:** 2612.16371 | [PDF](https://arxiv.org/pdf/2612.16371v1)

**作者:** Xiang Liu `[一作]` (Nanjing University), Shujian Huang `[通讯]` (Nanjing University)

**关键词:** `Computation and Language` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

提出一种共享键值关联的多语言知识编辑方法SLEA，利用最大最小二次规划生成共享键、在多语言上拟合共享目标值，并通过零残差邻居主体保护来控制知识泄漏； 创新点在于：①用单个共享键值对每条事实进行编辑，消除多语言键写入导致的冲突与干扰；②通过最大最小二次规划和“发射”分数构造最优共享键；③在编辑过程中加入邻居主体保护列，显著提升局部性；④实现了可控的效能-局部性权衡，且在大批量编辑时表现更佳； 使用MEMIT框架的最小二乘求解、最大最小二次规划（QP）、负对数似然+KL散度损失、零残差邻居保护约束、并结合发射分数进行键生成与邻居选择； 主要使用 Multi‑CounterFact（5 语言：en, zh, fr, ja, de）进行评估，并扩展到 51 语言 BMIKE‑53 CounterFact 子集；在不同 LLM（Qwen3‑8B、Qwen2.5‑7B、Qwen3‑14B、Mistral‑7B、MLaKE）上进行实验； 与 EN‑Key（单一英语键）、PL‑Key（每语键）、AlphaEdit、模型平均、LangEdit 等基线对比。SLEA 在 50–1000 条事实的批量编辑中，局部性维持在 0.83–0.90 以上，效能（针对编辑与泛化）在 0.85–0.92 之间，显著优于所有基线，尤其在大规模批量编辑时取得 Pareto 前沿； 局限性：①在多语言键共享时对模型的发射分数依赖，跨模型效果不一（如 Mistral‑7B 效能偏低）；②编辑与保护约束需要额外预计算与参数调优（λ、α），对不同规模模型的适配有一定成本；③在极大规模模型或极端语言差异下仍可能出现知识泄漏；④运行时间与显存相对单语键写入略高。

---

## 410. Algorithmic Accuracy or Popular Parroting? Large Language Models and Crowd Bias in the FIFA World Cup 2026

**arXiv ID:** 2612.15518 | [PDF](https://arxiv.org/pdf/2612.15518v1)

**作者:** Nouar AlDahoul `[一作]` (New York University Abu Dhabi), Myles Joshua Toledo Tan `[通讯]` (University of Florida)

**通讯引用:** 1080 | [OpenAlex ID](https://openalex.org/A5007717604)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular`

对FIFA世界杯2026赛制下，30种前沿大型语言模型在单场对决、四队小组赛和完整48队排名等三个层面进行预测，并检验其是否为“预测本身”还是“复制大众共识”，通过交叉模型一致性与预测准确性进行评估。 首次系统性量化LLM的“共识偏差”，同时通过消除外部评分信息的消融实验验证共识源自模型内部知识，并在全序列排名中揭示模型在不同层级的高低一致性特征。 使用Krippendorff’s Alpha衡量模型间一致性，采用多轮一致投票法评估预测准确度，结合无采样温度0的确定性推理、few‑shot prompt、OpenRouter平台多模型接口和内部对齐技巧。 利用FIFA世界杯2026赛程、组赛结果及内嵌的FIFA/ELO评级、历史对阵等公开体育数据，作为模型的输入与验证标准。 对30个模型进行单场对决、8个模型进行小组赛与全场排名的交叉比较，发现单场对决模型一致率>95%，小组赛一致率≈80%，全场排名一致率低但在四大层级保持高重叠；预测准确率在单场比赛中达75–88%，而全序列准确率显著下降。 局限性包括：未评估平局情况、使用确定性解码无法捕捉不确定性、仅使用赛前静态数据、缺乏实时检索与更新、长序列生成导致内部不稳定、以及对中低强度球队排序的低一致性。

---

## 411. Workload-Dependent Latency Benefits of Heterogeneous E/PD Disaggregation in Dynamo for Multimodal Inference

**arXiv ID:** 2612.15515 | [PDF](https://arxiv.org/pdf/2612.15515v1)

**作者:** Daniel Socek `[一作]` (Intel Corporation), Brian Liu `[通讯]` (Intel Corporation)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Vision Language Model` `Multimodality`

在 NVIDIA Dynamo 框架内，提出并实现了 Encoder/Prefill-Decode (E/PD) 解耦架构，用于多模态视觉‑语言模型推理； 创新点在于将视觉编码与语言模型的 prefill/ decode 阶段分离，支持异构加速器部署，并系统性分析了不同工作负载下 Time‑to‑First‑Token (TTFT) 的行为，证明在中等至重负载时显著提升可扩展性； 技术包括 Dynamo 服务编排、vLLM 后端、NIXL RDMA Write 传输、FP8 精度 Qwen3‑VL‑32B‑Instruct 模型、NVIDIA H200 GPU（Prefill/Decode）与 Intel Arc Pro B60 GPU（Encoder），以及 GPU/CPU 协同编码与推理； 实验使用 Qwen3‑VL‑32B‑Instruct，每个请求包含 20 张 854×480 分辨率的图像（未指定具体图像来源），文本输入 128 token、输出 256 token； 通过对比聚合 EPD 工作者与单/多 E 工作者 + PD 组合，测量 TTFT 随请求速率变化的趋势；结果显示：轻负载下 TTFT 略增；中等负载下编码与 prefill 并行，TTFT 降低；重负载下解耦延迟队列增长起点，保持较低 TTFT，四 E 工作者配置能承载最高请求速率； 限制包括：轻负载下通信开销导致 TTFT 略升；实现复杂度高（多工作者、RDMA 管理、请求预占控制）；性能受编码器模型、图像分辨率和网络带宽限制；未在更大图像集或不同视觉模型上验证；

---

## 412. Tight Adjacency Labeling for Bounded-Degree Graphs

**arXiv ID:** 2612.16638 | [PDF](https://arxiv.org/pdf/2612.16638v1)

**作者:** Noy Rotbart `[一作]` `[通讯]` (Churney), Noy Rotbart (Churney)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

研究了最大度为 D 的 n 结点图族的邻接标签方案，提出了近似信息理论下界的标签长度并给出了随机与显式构造； 创新点在于把先前 O(√(D log D)·log(n/D)) 的开销压缩到 O(log n)（或对无大对称子图的情况为 O(1)），并首次将随机 Erdos–Renyi 图与基于抗对称配对的差异最小化方法结合实现显式循环无关图的嵌入； 主要技术包括 Janson 版 Suen 相关性不等式、随机图诱导通用性分析、对称子图约束下的“刚性”图处理，以及离散差异最小化与抗对称配对构造； 由于是理论研究，未使用实际数据集，而是通过 Erdős–Rényi 随机图和构造图族进行证明； 与以往方法相比，本工作在信息理论下界附近获得了标签长度，O(log n) 或 O(1) 的额外位，远优于先前的 O(√(D log D)·log(n/D))，并提供了多种实现（随机、显式循环）的可比性； 主要局限是存在性结果导致的编码与解码不高效，对对称子图过大的图仍需特殊处理，且在完全显式方案中仍未突破 O(√(D)) 的失配上限，开放问题包括能否在所有 D 下实现 O(log n) 近似且完全显式的标签方案。

---

## 413. HeCo: Fast-Slow Hebbian Co-Processors for Frozen Language Models: Compositional State Tracking with Single-Token Answers and Optimizer-Free Updates

**arXiv ID:** 2612.16354 | [PDF](https://arxiv.org/pdf/2612.16354v1)

**作者:** Qifei Wu `[一作]` `[通讯]` (Independent Researcher), Qifei Wu (Independent Researcher)

**关键词:** `Machine Learning` `Knowledge Distillation` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

提出了一种名为 HeCo 的外部快速–慢速 Hebbian 共处理器，能够在不修改冻结语言模型权重的前提下，通过快速外积写入实现每个 episode 的实体-状态绑定，并用四个 16×16 的慢速算子缓冲区存储可复用的状态转移规则，实现单 token 多跳推理。 创新点包括：① 将短期绑定与长期规则分别放在快速外积内存和慢速算子库中，实现快速重置与渐进学习；② 通过局部协方差平均（EMA）在无梯度更新的情况下实现慢速算子在线自适应；③ 结合 Polar/ZCA 正则化与中心化处理，解决嵌入异质性导致的秩‑1 能量坍塌问题；④ 证明在 4 KiB 内存下即可实现完整的 3‑步符号推理。 技术手段包括：外部三区域 Transformer 互连、快速外积 Hebbian 写入、慢速算子局部协方差更新、正则化与归一化（中心化、Polar/ZCA whitening）、软值重新锚定（soft‑value re‑anchoring）和软最大化输出。 数据集与实验：
- 8‑state、4‑操作符的符号推理基准（单步训练、3‑步测试）。
- 自然语言实体状态跟踪任务（Gemma 4 Dense 4.63 B 与 MoE 25.23 B）。
- 512 句子后冻结的 3‑步推理测试（新实体、新短语）。
- 320 条 GSM8K 题目与 45 条 WikiText‑103 片段用于无支持集评估。 比较方法：在符号基准上与慢速/快速内存消除、梯度银行、传统提示搜索等做对比；在自然语言任务上与 160‑token 原生提示、梯度更新慢速算子等对比。性能结果：
- 符号任务 100% 准确率。
- 3‑步自然语言推理：Dense 43.73% / MoE 94.15%（单 token 输出），远优于原生提示 0.27% / 0.00%。
- 规则突变实验：步长 1/8 EMA 能在所有 32 条流中恢复，梯度银行在稳态时更高。 局限性：
- 仅针对离散 8‑状态、4‑操作符的有限推理，难以直接推广至开放域长序列推理。
- 依赖冻结基础模型，无法在模型层面实现更深层次的自适应。
- 需要手工设计的中心化与正则化，跨 Backbone 的泛化仍待验证。
- 单 token 输出限制了解决更长推理链或生成任务的能力。

---

## 414. KADI: Knowledge & Ability Deployment Infrastructure

**arXiv ID:** 2612.15496 | [PDF](https://arxiv.org/pdf/2612.15496v1)

**作者:** Kassi Nzalasse `[一作]` (Southern Methodist University), Corey Clark `[通讯]` (Southern Methodist University)

**通讯引用:** 276 | [OpenAlex ID](https://openalex.org/A5079343448)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Federated Learning` `Computational Efficiency` `Agentic AI` `Graph` `Text`

提出了 KĀDI（Knowledge and Ability Deployment Infrastructure）——一种多租户、分布式的中介架构，能让研究者在同一网关下发布、发现并调用存储、计算、模型推理等多种能力，支持跨语言、跨平台的 AI 代理和人类研究者无缝协作。 创新点在于：① 将能力抽象为可公开注册、可发现、可组合的“能力”（ability），实现多租户共享与可扩展；② 通过统一的 broker 统一接口完成跨语言、跨机器的调用；③ 采用 Ed25519 生成可追溯的身份与调用记录，天然实现治理与可重复性；④ 让原本孤立的实验、训练、迁移等工作流程在同一基础设施上无缝衔接，体现了“贡献可累积”的理念。 主要技术包括：JSON‑RPC over WebSocket（KĀDI 协议）、Model Context Protocol（MCP）桥接、分布式身份与权限管理、跨语言加载（native/stdio/broker）、Akash 网络等去中心化计算市场、ArcedDB 存储、Neo4j、以及自研的 agent harness 与 KADI SDK。 使用的数据集与任务：① Neo4j 281 个节点、3328 条边的知识图谱迁移到 ArcadeDB；② 用仿真数据训练六种模型、四种环境的物理动力学预测，累计 39 次实验；③ 对 6 个语言模型（4 公开、2 开源）进行 14,400 次心理测评实验，覆盖基准与带人设两种实验条件。 比较方法以“跨代理可复用性”与“操作效率”为主：在同一 KĀDI 实例上，三个不同领域、不同模型来源的代理可直接利用前置代理存储的实验记录与计算资源，无需手工导出或重新配置；实验数据显示 14,400 次试验在 105 分钟内完成，解析率 99.99%，GPU 资源按需动态预置并复用，显著降低了工程成本与实验时间。 局限性包括：① broker 为单点，若失效会影响所有代理；② 目前仅在单实验室内部演示，跨组织联邦与多 broker 的可扩展性未完整验证；③ 对极大规模代理集群的调度与负载平衡尚未做充分评估；④ 需要手动设定网络权限，治理规则在高并发场景下可能出现冲突。

---

## 415. HandsInMotion: Anatomy-Guided Diffusion for Text- and Body-Conditioned 3D Hand Motion Synthesis

**arXiv ID:** 2612.16585 | [PDF](https://arxiv.org/pdf/2612.16585v1)

**作者:** Omar Ikne `[一作]` (IMT Nord Europe), Benjamin Allaert `[通讯]` (IMT Nord Europe)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Text` `Time Series` `Sequential`

提出了HandsInMotion数据集并开发了基于解剖学的扩散模型，用文本和身体姿态生成逼真的双手3D动作。 创新点在于同时提供高时域分辨率的手部动作与细粒度语言注释，并将骨骼长度、关节角度等解剖约束直接嵌入训练时的噪声投影中，避免后处理。 采用了基于DDPM的扩散生成框架、时变解剖投影、Finger‑Aware Encoder与双手Transformer解码器以及CLIP ViT文本编码。 主要使用自己构建的HandsInMotion数据集（6,610个序列、30人、84个日常手势），并在公开的BOTH57M数据集上做跨数据集评估。 在HandsInMotion和BOTH57M上与T2M、T2M‑GPT、MDM、MotionDiffuse、B2H等基线对比，FID最低、R‑Precision、分布相似度均处于最优或接近最优，且解剖一致性显著提升。 局限在于缺乏肌肉动力学、接触与碰撞约束，且解剖先验仅基于群体统计，未能捕捉个体差异。

---

## 416. From Stable Semantics to Fine-grained Signals: Hierarchical Semantic Residual Learning for Scalable, Robust and Predictable Recommendation

**arXiv ID:** 2612.15929 | [PDF](https://arxiv.org/pdf/2612.15929v1)

**作者:** Yue Zhang `[一作]` (Meta Platform Inc.), Vijay Pappu `[通讯]` (Meta Platform Inc.)

**关键词:** `Artificial Intelligence` `Recommendation System` `Tabular`

提出层次语义残差学习框架（HSRL），利用粗层语义基准加细层残差校正，提升推荐系统的召回与稳定性。 创新点在于将语义空间分层为粗细两层，并通过残差学习与层级信号正则化实现可预测、可伸缩的推荐模型；同时结合语义聚类实现计算共享。 采用层次语义表示、残差网络、层级信号正则化、语义聚类、两塔DSNN与轻量级SlimDSNN的组合，并在GPU/CPU混合推理环境下部署。 使用Meta Ads内部大规模广告召回与排序数据（数十亿级别），涵盖多种广告创意与投放场景。 与基线两塔DSNN/SlimDSNN对比，离线NE下降约0.15%–0.20%，召回提升约0.18%–0.25%，A/A方差下降约15%–20%，在线A/B实验提升0.33%–0.4%指标，同时GPU消耗下降约14%。 局限在于实验在固定基础设施下进行，未对所有超参数做全局敏感性分析；层次聚类与容量平衡的深入研究不足；模型仍需进一步自适应动态分层。

---

## 417. VAIA Finance Readiness Benchmark: A Comprehensive Evaluation Framework for Enterprise Finance and Sustainability

**arXiv ID:** 2612.15526 | [PDF](https://arxiv.org/pdf/2612.15526v1)

**作者:** Sathvik N G `[一作]` (Vaia Investment Advisory LLP), Prakshal Jain `[通讯]` (Vaia Investment Advisory LLP)

**关键词:** `Computers and Society` `Finance Related` `Benchmark` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Tabular`

提出并实现了 VAIA Finance Readiness Benchmark（VAIA-FRB），通过工作流导向的评估框架，系统衡量金融垂直 LLM 在真实企业投资流程中的生产就绪性。 创新点在于：①将评估聚焦从单一问答转向完整工作流，涵盖文档根植、数值计算、印度本土法规、交付物生成四大核心假设；②构建了七大企业能力类别的可扩展知识库 VAIA Financial Corpus；③采用自动+LLM 评判两阶段评估，确保可复现与客观；④在印度金融生态下引入专门的法规与会计标准测试。 技术方法包括：语料库构建与预处理、合成实例生成与SME 验证、统一 prompt 模板、两阶段评估（自动规则 + GPT‑OSS 120B 判分器）以及多维度分数聚合。 使用的主要数据集为 VAIA Financial Corpus，涵盖企业财务报告、监管文件、行业研究、ESG 报告等权威文献；Benchmark 由 1,194 个工作流实例组成，按七类能力拆分并生成对应黄金答案与评估标准。 对比方法：对 10 个前沿 LLM（5 公开权重，5 私有）在同一实例、同一 prompt、同一评估流程下进行测试。结果显示前四名模型（Claude Sonnet 5、Gemini 3.6 Flash、Gemini 3.1 Pro Preview、Claude Opus 5）整体分数相近（83.0–83.2），但在内容生成能力上平均仅 42 分，显示知识与推理强但难以生成完整交付物；在数值计算与印度法规类能力上表现相对较好。 局限性包括：①LLM 判分器在内容生成评估上与人工评分存在较大差异（平均 37.7 点差距，相关性仅 0.28），需进一步人类校准；②评价聚合采用等权平均，可能掩盖单个能力的高低差异；③未覆盖多步代理执行与实时交互场景；④部分模型在特定实例中出现拒绝或安全分类误报，影响整体可用性评估。

---

## 418. Unified-RUA: Unifying Multimodal Reasoning and Continuous Trajectory Generation in a Robot-Use Agent

**arXiv ID:** 2612.16356 | [PDF](https://arxiv.org/pdf/2612.16356v1)

**作者:** Dijia Zhan `[一作]` (South China University of Technology), Jie Tang `[通讯]` (South China University of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Agentic AI` `Image` `Video` `Text` `Multimodality`

在预训练的视觉语言模型中实现多模态推理、工具调用和连续轨迹生成的统一控制器； 提出语言绝缘的并行轨迹解码（使用Legendre多项式）和首词贪婪路由的统一生成流，实现在同一模型内实现实时连续运动、推理和工具调用； 使用冻结的LM头，动作子词表，互补logit掩蔽，Legendre轨迹参数化，前缀KV缓存重用以及自适应推理-控制路由； LIBERO、RoboTwin 2.0、CV‑Bench、RealWorldQA、MMMU、ERQA、Where2Place、Spatial‑VQA、Tool‑Eval‑30、以及未见的MuJoCo桌面取放场景； 与CaPtain、Fast‑RUA、GPT‑6 Astra、PEAR、EASG等对比，Unified‑RUA在LIBERO上达95.4%成功率，单臂与双臂精度高，20 Hz实时推理时延低于100 ms/块，保持0%动作词泄漏，且在7个未见场景下实现85%以上零样本取放； 受限于纯2D RGB感知，极限的几何变换（如90°旋转）表现不佳，对高度复杂或需要深度信息的任务仍存在性能瓶颈；

---

## 419. The Geometry of Correspondence Entropy in Poisson Displacement Channels

**arXiv ID:** 2612.16082 | [PDF](https://arxiv.org/pdf/2612.16082v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Information Theory`

---

## 420. Question-Bottleneck Scoring: Decomposing Expert Judgment into Questions for Decision Models

**arXiv ID:** 2612.15884 | [PDF](https://arxiv.org/pdf/2612.15884v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 421. Joint KV Cache Scheduling and Resource Allocation for Collaborative LLM Inference in Wireless Edge Networks

**arXiv ID:** 2612.16402 | [PDF](https://arxiv.org/pdf/2612.16402v1)

**作者:** Zeshen Li `[一作]`, Howard H. Yang `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

在无线边缘网络中联合优化多客户端KV-Cache协作决策、传输功率、带宽和计算速率，以提升LLM推理精度与公平性。 提出基于QoS的贪心交替优化(QGAO)算法，在不枚举所有客户端组合的情况下，既考虑准确性提升、服务年龄公平，又兼顾延迟与能耗。 使用凸优化、Lagrange乘子、二分搜索、贪心客户端选择以及交替资源分配等技术。 在OpenBookQA数据集上进行实验，使用Qwen2.5-1.5B模型作为BS，Qwen3-0.6B模型作为客户端。 与随机、Channel-First、Age-First等低复杂度基线以及全枚举比较；QGAO在不同带宽与信噪比下获得最高联合效用，提升约10%至12%，并与枚举获得相同效用但计算时间大幅降低。 仅在单轮静态场景下验证，未考虑长期调度与动态服务保障；对不同模型规模和多轮交互的适应性尚未探究。

---

## 422. SHD-MEIS: When to Limit and When to Debunk an Online Rumor

**arXiv ID:** 2612.16489 | [PDF](https://arxiv.org/pdf/2612.16489v1)

**作者:** Jun Zhang `[一作]` (Hanyang University ERICA), Tong Qian `[通讯]` (Nankai University)

**关键词:** `Artificial Intelligence` `Optimization` `Text` `Time Series`

将在线谣言传播视为多组传播波与日节律的叠加，提出谱–霍克斯分解（SHD）模型并基于该模型设计矩阵进化干预调度器（MEIS），实现对谣言的限制与驳斥决策。 创新点在于：① 通过傅里叶分析把传播过程分解为可识别的传播波与多尺度核；② 将抑制因子和年龄衰减纳入模型；③ 采用矩阵基进化算法并利用“杠杆图”进行结构化初始化，显著提升调度效率。 使用谱–霍克斯分解（离散时间 Hawkes 过程、多尺度核、周期节律、抑制因子、年龄衰减）和矩阵进化调度器（MEIS），并与 CMA-ES、DE、GA、PSO、随机搜索、SPSA 等通用优化器进行对比。 采用微博（Weibo）平台的 CED 数据集（谣言与非谣言共计数百万条消息）以及 COVID‑19 验证集 CHECKED，作为实验数据。 在 5000 次评估下，MEIS 的调度结果在多数测试案例中逼近全枚举（ET）的最优解，优于贪婪、规则以及所有通用优化器，平均可减少约 10–15% 的传播量；在更复杂的窗口配置下，MEIS 仍保持领先。 局限性包括：模型参数估计基于观测数据，抑制与交叉激励的估计不确定；标签缺失导致的识别误差；未考虑网络结构与个体差异；仅在模拟/历史数据上验证，缺乏真实实验验证；以及对多目标（传播 vs 成本）调度的进一步研究待补充。

---

## 423. Stand Alone, Improve Together: Distributed Error-Aware Collaborative Inference for Edge Large Language Models

**arXiv ID:** 2612.16026 | [PDF](https://arxiv.org/pdf/2612.16026v1)

**作者:** Feiye Ye `[一作]` (Hong Kong University of Science and Technology), Ningning Ding `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出 DEAC 框架，在边缘设备上保持量化模型主推理路径不变，通过外部辅助设备异步计算并注入校正信号以补偿量化误差，避免主设备阻塞； 创新点在于将量化误差视作可外部补偿的信号，采用第一阶 MLP 校正、注意力侧修正、跨层低秩映射以及层优先级+延迟调度，实现异步补偿并兼顾主设备无延迟； 使用低比特量化与残差压缩、第一阶 MLP 及注意力侧校正、跨层低秩映射、异步通信与调度策略等技术； 在 WikiText-2、C4、零样本推理任务（WinoGrande、PIQA、HellaSwag、ARC-Challenge/Easy）等数据集上进行评估； 与 RILQ、QERA、QwT 等 QEC 基线对比，DEAC 在 W2A16 设置下 PPL 分别降低 33.9%/34.6%，零样本平均准确率提升 6.49%，且在存储/计算开销上优于低秩基线； 依赖外部设备与网络时延，延迟调度受设备异构限制，校准成本高，尚未在真实边缘部署环境中充分验证。

---

## 424. Knowledge-Guided Geometric Adaptation of Vision-Language Models

**arXiv ID:** 2612.15686 | [PDF](https://arxiv.org/pdf/2612.15686v1)

**作者:** Akash Rao `[一作]` (Auburn University), Sathyanarayanan N. Aakur `[通讯]` (Auburn University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Knowledge Distillation` `Domain Adaptation` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Graph`

提出了一种训练无关的 KGAlign 框架，通过结构化领域知识对冻结的视觉‑语言模型(VLM)嵌入空间进行几何对齐，进而提升下游任务性能。 核心创新在于将知识转化为目标几何距离矩阵，使用多维标度获得欧式坐标，再通过正交 Procrustes 计算矩阵投影，使得 VLM 的视觉与文本嵌入投影到一个符合知识结构的子空间，完全不需要梯度更新或标注数据。 技术方法包括：多维标度（MDS）实现知识到欧式距离的映射；正交（矩形）Procrustes 对齐；对齐后的投影可直接作用于 CLIP、BioCLIP 等预训练模型的视觉与文本向量。 实验数据集包括：功能性把手（affordance）基准 CRAFT‑E；七个生物识别基准（NABirds、Plankton、Insects、Insects2、PlantNet、Fungi、PlantVillage）；遥感场景分类基准 EuroSAT 与 RESISC45。 与原生 CLIP / BioCLIP、PCA、SVD、随机投影、以及基于知识的图平均/最大聚合等方法对比，KGAlign 在功能把手任务提升了 11.68%（从 40.31% 到 51.99%），在生物识别任务平均提升约 2.2%–4.6%，在 EuroSAT→RESISC45 的跨数据集迁移中提升约 5% 以上。 局限性包括：依赖提供的知识图质量；投影仅在预训练嵌入已编码的信息范围内操作，无法引入新视觉区分；投影维度与知识粒度的权衡仍需经验选择，且在知识不完整或错误时效果可能下降。

---

## 425. Cheap to Adapt, Easy to Attack: Shared Adversarial Vulnerabilities Across Typed Decision Models

**arXiv ID:** 2612.16507 | [PDF](https://arxiv.org/pdf/2612.16507v1)

**作者:** Tao Han `[一作]` (University of Hong Kong), Jie-Jing Shao `[通讯]` (A*STAR Centre for Frontier AI Research)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Image` `Text`

本文研究了在公共检查点（checkpoint）基础上构建的Typed Decision模型对视觉扰动的脆弱性，发现与同一检查点衍生的公共“兄弟”模型攻击能够在无需查询或梯度信息的情况下，将目标模型的正确决策翻转率提升至约56%。 创新点在于：①首次系统化量化了“兄弟”与“祖先”模型之间的线性迁移优势；②揭示了这一优势主要集中在最终决策读取层；③提出了模型库（model‑bank）梯度融合规则（总对齐、家族平衡、最坏对齐）来针对未知继承关系的目标进行攻击；④展示了对抗训练在同一领域内可显著降低此类攻击成功率。 采用的技术包括：无目标PGD（ε=8/255，10步）攻击、梯度层次分析、对齐度量（signed cosine）、模型融合权重的凸组合优化、以及针对目标模型的对抗训练（LoRA+全参数更新）。 实验数据集覆盖了四个典型决策任务：Hateful Memes、FinMME、KIE、DecisionRobust，并在六个保留目标模型上评估，另外使用两个商业API（Jev、Luna）进行外部验证。 在所有保留目标上，兄弟模型攻击的平均成功率（ASR）为55.9%，远高于祖先模型（15.4%）且接近白盒攻击（62.5%）。模型库融合在四个数据集上分别将单源ASR从约23%提升至27-53%，显著提升跨尺度/家族的迁移能力；对抗训练在训练域内将ASR下降约20-35个百分点，其他域的下降幅度更小且波动较大。 局限性包括：仅评估了ℓ∞范数下的PGD攻击，未覆盖像素补丁、文字或其他更具实际意义的攻击；实验仅聚焦于Qwen3.5和Gemma 4家族的公开模型，可能无法推广到其他架构；此外对抗训练在降低正确率方面表现不佳，说明需进一步改进防御方法。

---

## 426. The Quality-Efficiency Frontier in Authorship Verification: When Are LLMs Worth the Cost?

**arXiv ID:** 2612.15575 | [PDF](https://arxiv.org/pdf/2612.15575v1)

**作者:** Gagan Bhatia `[一作]` (University of Technology Nuremberg), Steffen Eger `[通讯]` (University of Technology Nuremberg)

**关键词:** `Computation and Language` `Classification` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

研究了大型语言模型（LLM）在作者身份验证（AV）任务中的计算成本与预测质量之间的权衡，并引入了 TrainAVUE 与 InferAVUE 两种衡量训练与推理效率的指标，系统评估了多种训练与推理效率技术的影响。 提出了 TrainAVUE 与 InferAVUE 两个新的度量方法，能够在保留模型性能的同时量化训练与推理的时间与内存开销；同时在多语言、多长度的 AV 任务上对比了 LLM 与传统非 LLM 方法的质量–效率 Pareto 前沿。 使用了 10 种不同规模的开放权重 LLM（Qwen、Llama 等），结合 19 种训练效率技术（LoRA、QLoRA、TinyLoRA、Liger 等）和 17 种推理效率技术（量化、剪枝、Token Pruning、KV 缓存压缩等），以及 11 种传统非 LLM 参考方法（词形统计、Sentence‑BERT、Siamese MiniLM 等）。 采用了四个英文和德文作者身份验证基准：PAN2020、CrossNews、AVShift、GerAV，覆盖了从短文本到长文档的多种输入长度与领域。 通过将 LLM 训练（包括无监督、全微调与参数高效微调）与非 LLM 方法在相同指标下比较，发现微调后的 LLM 在所有基准上均超过最强非 LLM 方法 10–19 F1 分；但在长文档场景下，提升需额外 7.4–9.3 倍的推理延迟，仅获得 0.02–0.03 的 F1 提升；在短文本场景下，LLM 提升更显著且成本相对可接受。 研究局限包括：仅评估四个基准，未覆盖其他语言或更大规模的多样化文本；所有效率测量在固定 NVIDIA H100 GPU 与单线程推理框架下完成，结果可能随硬件或批处理策略变化；未考虑能耗、碳足迹等环境指标；TrainAVUE 与 InferAVUE 将时间与内存等价对待，实际应用中可能需要不同权重；缺乏对抗性重写或 LLM 辅助文本修改的鲁棒性评估。

---

## 427. SOPAN: Turning Scene Understanding into Aerial Object Navigation

**arXiv ID:** 2612.16723 | [PDF](https://arxiv.org/pdf/2612.16723v1)

**作者:** Yanjin Wu `[一作]` (Harbin Institute of Technology), Liqiang Nie `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Depth Estimation` `Benchmark`

提出了SOPAN框架，将场景线索转化为可执行的观测目标，以支持无人机目标导航 通过证据驱动的搜索假设与意图条件空间构造，实现从线索到观测目标的完整规划流程 使用冻结的视觉语言模型（Qwen3.8-Flash、SAM 2.1、SigLIP）结合体素语义与几何映射及结构化选择管线 在AirSim仿真环境的UAV-ON基准上进行实验，使用RGB‑D观测数据 与六种既往UAV-ON方法对比，SOPAN在SR、OSR、SPL上分别达45.84%、57.30%、32.89%，显著高于所有基线 仅在仿真中评估；依赖精准位姿与RGB‑D，未考虑真实飞行中的传感器噪声、姿态不确定性与算力限制

---

## 428. Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion

**arXiv ID:** 2612.16349 | [PDF](https://arxiv.org/pdf/2612.16349v1)

**作者:** Jusen Du `[一作]` (Massachusetts Institute of Technology), Han Cai `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Video`

提出并实现了一种稀疏注意力机制Frame Attention，用模板重构未计算的注意力块，提升视频扩散生成效率。 将视频注意力的空间模式离线校准为头特定模板，利用这些模板在未选块中近似注意力并通过查询自适应门控融合，避免传统稀疏方法丢失背景信息。 稀疏路由、分块注意力、在线softmax、模板重构、门控融合以及Triton实现的高效算子。 在Wan2.1‑1.3B、LTX‑Video和33B MiniMax‑H3三大视频生成模型上，使用EvalCrafter提示集进行实验。 与密集Attention、SLA、VMoBA、VSA对比，Frame Attention在PSNR/SSIM/LPIPS、VBench、VideoScore2以及GPT‑6.1判定等指标均优于稀疏对手；速度比FlashAttention快5.3×，端到端生成时间提升1.74×。 对离线模板的依赖导致对动态场景适应性有限；在极端稀疏度下性能下降；多头共享模板时效果显著下降。

---

## 429. Validation of Moremi Asabia Agent on the Ethio-CXR Dataset: A Radiologist-Reviewed Diagnostic Accuracy Study

**arXiv ID:** 2612.16282 | [PDF](https://arxiv.org/pdf/2612.16282v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 430. Adaptive Arbitration in Command Space for Target Following Under Passability Mismatch

**arXiv ID:** 2612.16210 | [PDF](https://arxiv.org/pdf/2612.16210v1)

**作者:** Xiaoyi Hu `[一作]` (Xiangtan University), Li Fan `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Mixture of Experts` `Sequential`

提出一种适应性仲裁框架，在命令空间协调目标跟踪与避障。 创新点是固定跟随与避障专家，仅学习上下文相关的权威分配门控。 使用分析式跟随、预训练的侧向避障、风险感知门控、PPO、Isaac Gym等技术。 在自定义的多级障碍行列仿真数据集上训练，并在实际六足机器人硬件上验证。 与加法融合、固定权威、单一PPO、DWA等方法对比，Adaptive在0.60 m/s下95.3%成功率、3.9%碰撞率、MAE 0.62 m，硬件成功率92.5%。 局限于静态障碍、侧向避障假设、缺乏全局重规划、风险度量不完整。

---

## 431. Cost-Aware Active Diagnosis and Trustworthy Causal Experience Reuse for Failure Recovery in CFD Agents

**arXiv ID:** 2612.16358 | [PDF](https://arxiv.org/pdf/2612.16358v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Engineering, Finance, and Science`

---

## 432. A Geometric Lens on Cross-Corpus Transferability for Speech Deepfake Detection

**arXiv ID:** 2612.15993 | [PDF](https://arxiv.org/pdf/2612.15993v1)

**作者:** Viola Negroni `[一作]`, Stefano Tubaro `[通讯]`

**关键词:** `Sound` `Classification` `Domain Adaptation` `Representation Learning` `Transformer` `Audio`

研究了基于冻结的自监督声学模型（SSL）嵌入空间，利用线性判别分析（LDA）在跨语料库语音深度伪造检测中的可迁移性诊断。 创新点在于将LDA作为闭式几何探针，定义方向对齐与迁移差距两指标，划分四种迁移规律，解释不同语料对和模型的迁移表现，并在噪声扰动下验证其鲁棒性。 采用线性探针（线性分类头）、LDA线性判别方向、嵌入标准化、协方差收缩估计、Spearman相关性检验等技术，并在多种 SSL 后端（wav2vec2、wavlm、hubert、xlsr 等）上进行评估。 使用七个语音深度伪造数据集：ASVspoof 2019/5、SpoofCeleb、FakeOrReal、DiffSSD、In-the-Wild、MLAAD，统一裁剪为 4 秒、16 kHz，并子采样至相同规模。 方法通过比较统计 LDA 方向（SSE）与训练线性头（DDE）的 EER，验证 SSE 与 DDE 的高相关性；随后绘制方向对齐 vs 迁移差距，划分四个迁移状态；在失真、噪声和滤波等扰动下评估状态保持率，结果显示压缩影响小、白噪声影响大。整体表明 SSE 可替代 DDE，迁移差距能解释跨语料差异。 主要限制是仅关注线性探针与冻结后端，无法捕捉非线性可分结构；结果是模型潜力的下限；未涉及完整微调或多任务学习；模型尺寸与鲁棒性关系不显著。

---

## 433. Faithfulness Under Pressure: Evaluating Hallucination Detectors for Financial RAG

**arXiv ID:** 2612.15528 | [PDF](https://arxiv.org/pdf/2612.15528v1)

**作者:** Mingshu Li `[一作]` (BlackRock, Inc.), Dhagash Mehta `[通讯]` (BlackRock, Inc.)

**关键词:** `Computation and Language` `Retrieval` `Anomaly Detection` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Supervised Fine-Tuning` `Text` `Benchmark` `Finance Related`

研究金融检索增强生成（RAG）中的固有幻觉检测，并对多种检测方法进行比较评估 提出两大专门评测集 FinDER-HD（覆盖财务主题和推理类型）和 PHANTOM（文件规模与上下文位置）以及综合评估框架 使用 DSPy 提示优化、Fine‑tuned 检测器、Encoder‑based Span/Token 检测器和 LLM‑as‑Judge 框架 采用 HaluBench、RAGTruth、FinDER‑HD、PHANTOM 四个数据集（包含公开与金融专项数据） 结果显示：在不同任务、主题和上下文长度下，各方法排名差异大；DSPy 在少量标注下表现竞争力，GEPA 在长上下文下最稳健；LLM‑as‑Judge 在金融场景下表现良好但需阈值校准；Fine‑tuned 与 Encoder 方法对分布依赖强，易失效 局限性包括：FinDER‑HD 的幻觉生成为合成数据，可能不完全覆盖真实幻觉分布；跨方法比较受模型容量、上下文窗口等因素影响；提示优化过程不确定；公开基准可能高估跨域迁移性能

---

## 434. CMRC: Consistent Multi-level Representation Calibration for Cross-Domain Zero-Shot Anomaly Detection

**arXiv ID:** 2612.16016 | [PDF](https://arxiv.org/pdf/2612.16016v1)

**作者:** Hangxu Fang `[一作]` (Wenzhou University), Hanli Zhao `[通讯]` (Wenzhou University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Domain Adaptation` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Image` `Biomedical Data`

本文提出一种 Consistent Multi‑Level Representation Calibration (CMRC) 框架，用于跨域零样本异常检测，直接将源域训练得到的阈值迁移到未见目标域。 创新点在于三大校准模块：基于频谱门控的像素级校准器（SRC）、双层原型参考记忆（DPRM）以及语义检索提示校准器（SRPC），共同实现多层次决策信号的稳定化，解决传统方法在域漂移下阈值不稳的问题。 采用 CLIP ViT‑L/14@336px 视觉语言模型为基础，结合 FFT 门控、Fast‑Mamba 序列建模、稀疏重构原型记忆和检索式提示偏移实现。 在 15 个工业与医学真实场景数据集上验证：工业（VisA、MVTec‑AD、BTAD、KSDD2、RSDD、DAGM、DTD‑Synthetic）和医学（HeadCT、BrainMRI、Br35H、ISIC、CVC‑ColonDB、CVC‑ClinicDB、Endo、Kvasir）。 与 WinCLIP、AdaCLIP、Bayes‑PFL、VisualAD 等 SOTA 方法比较，CMRC 在跨域平均 AUROC/ AP 上分别达 95.5%/97.1%（图像级）和 97.5%/50.3%（像素级），并在 Untuned‑F1（不进行目标域阈值重校）上提升约 3‑4% 以上，显著优于现有方案。 主要限制包括：仍依赖 CLIP 视觉表示，难以适应与 CLIP 预训练分布差距极大的域；原型记忆采用静态更新，无法动态扩展到长尾或细粒度异常；SRPC 的检索式偏移在源与目标类别语义相距较远时效果下降。

---

## 435. Scaling Enterprise Cloud Agents to Thousands of APIs: An Empirical Study of Agent Architecture and MCP Tool Boundaries

**arXiv ID:** 2612.15536 | [PDF](https://arxiv.org/pdf/2612.15536v1)

**作者:** Sandip Ghoshal `[一作]` (Oracle AI), Dan Roth `[通讯]` (Oracle AI)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text`

研究了在企业云代理中处理数千个API操作的工具使用问题，并提出了一种将操作检索、模式检查、验证反馈和调用结果可视化到主ReAct循环的Operation‑Visible Agent Architecture。 创新点在于将操作检索与验证的所有步骤保持可见，消除内部规划器的LLM调用，并在ReAct循环中支持并行工具调用，从而显著提升任务成功率和执行效率。 采用ReAct框架、MCP工具接口、检索模型（embedding+相似度评分）、验证器、并行工具调用以及GPT‑5.4 LLM进行推理与调用。 使用了91个内部云控制台任务（Easy/Medium/Hard），以及66个回归用例和18个安全/网络专项任务作为评测数据集。 通过与Lead‑Worker、ReAct Sequential/Parallel以及Tool‑Planner‑Driven/Operation‑Resolver六种配置对比，Operation‑Resolver+ReAct Parallel 在全成功率提升至77%，LLM调用减少61%、总token减少61%、中位延迟降低37%，且工具错误率下降到约2%。 限制包括无法公开云环境与仿真用户/LLM评判导致复现困难、未评估目录规模变化、无法单独归因于可视化带来的收益、仅在单一模型与企业环境下验证等。

---

## 436. A novel Toulmin knowledge graph framework for addressing ill-posed problems in geology: controlled experimental evaluation

**arXiv ID:** 2612.16149 | [PDF](https://arxiv.org/pdf/2612.16149v1)

**作者:** Yixin Wu `[一作]` (College of Computer Science and Cyber Security (Pilot Software College)), Jin Ning `[通讯]` (College of Computer Science and Cyber Security (Pilot Software College))

**关键词:** `Artificial Intelligence` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph`

构建了一个沉积学知识库，包含实体关系图与Toulmin式论证层，并用其评估检索增强生成（RAG）系统的效果； 首次将论证结构与图谱结合，并引入跨论文争议标注来提升检索与答案质量； 使用 LightRAG+BGE‑M3 进行检索、27B 指令调优模型生成答案、DeepSeek‑V4.1‑Flash 进行答案评判； 基于47篇沉积学与构造学论文（约1.1 M字符），生成15 961实体、1 470条论证及2 144条证据跨度； 对六种检索条件（无检索、块、图、块+图、块+图+论证、块+论证、oracle）进行盲评，最佳条件得到8.75/15的总分，误差率降至35%，oracle仍领先4.1分； 数据规模有限、仅单一领域、论证层覆盖不足、评判模型为语言模型、证据召回仍是主要瓶颈。

---

## 437. IRSTD-Agent: From Visual Perception to Interactive Cognition of Infrared Small Targets

**arXiv ID:** 2612.16212 | [PDF](https://arxiv.org/pdf/2612.16212v1)

**作者:** Yimin Fu `[一作]` (Hong Kong Baptist University), Michael K. Ng `[通讯]` (Hong Kong Baptist University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Generation` `Transformer` `Large Language Model` `Agentic AI` `Image` `Video` `Text` `Multimodality`

本文提出了IRSTD-Agent框架，将红外小目标检测从单一视觉感知提升到可交互的认知系统； 创新点包括：①递归多任务学习（RMTL）实现检测与描述的相互促进；②变形时空注意机制（DSTA）自适应聚合目标特征；③结构化参考生成策略为IRSTD数据集提供文本描述； 核心技术为：DaViT视觉编码器、Florence‑2多模态模块、互惠多任务学习、变形时空注意、LLM驱动的规划与工具执行； 使用了NUAA‑SIRST、IRSTD‑1K、NUDT‑SIRST、MIRSDT、IRDST等公开IRSTD数据集，并为前四个数据集人工验证生成5条参考描述； 与15+单帧检测器、3+多帧检测器、12+描述器进行对比，IRSTD‑Agent在所有指标（IoU、F1、Pd、Fa、BLEU‑4、CIDEr‑D等）均超越对手，尤其在假警率显著降低； 局限性在于对复杂动态场景的适应性仍有限；缺少实时推理评估；LLM交互依赖预训练模型，可能在特定指令下产生误判。

---

## 438. Nearly Optimal Regret for Decentralized Online Riemannian Optimization

**arXiv ID:** 2612.16122 | [PDF](https://arxiv.org/pdf/2612.16122v1)

**作者:** Ruixu Hu `[一作]` (Southeast University), Wenying Xu `[通讯]` (Southeast University)

**关键词:** `Machine Learning` `Optimization` `Federated Learning`

提出并分析了两种全新的分布式在线Riemannian优化算法，分别为DMI-OGD和ADM-FTRL，以解决Hadamard流形上的曲率依赖与网络参数过度耦合问题。 创新点在于：①通过隐式近端更新与加权Fréchet平均实现曲率无关的 regret 上界；②在此基础上设计加速的函数状态 gossip 与块式 FTRL，进一步降低网络依赖，几乎达到欧氏空间的下界。 采用的技术包括：隐式优化框架、几何平均一致性、CAT(0) Jensen不等式、加速图论中的Chebyshev递推、块式延迟FTRL以及Hadamard流形的几何分析。 本工作仅进行理论分析，没有使用具体数据集。 与现有的基于显式Riemannian梯度的分布式算法比较，DMI-OGD去除了曲率因子，ADM-FTRL在网络参数上达到与欧氏下界相匹配的阶数（上限仅多一个对数因子）。 主要局限包括：隐式近端更新及加速gossip需要精确传输函数状态，导致通信/计算成本较高；缺乏实际实验验证；未讨论函数压缩或近似实现。

---

## 439. HQ-PIDT: A Hybrid Quantum Physics-Informed Decision Transformer for Resilient Distribution System Restoration Under Uncertainty

**arXiv ID:** 2612.15541 | [PDF](https://arxiv.org/pdf/2612.15541v1)

**作者:** Hong Zhao `[一作]` (Purdue University), Karen L Butler-Purry `[通讯]` (Texas A&M University)

**通讯引用:** 4786 | [OpenAlex ID](https://openalex.org/A5048501979)

**关键词:** `Machine Learning` `Optimization` `Reinforcement Learning` `Transformer` `Graph` `Time Series` `Physics Related`

提出了一种混合量子物理信息决策 Transformer（HQ‑PIDT）用于分布式系统恢复（DSR），并验证其在动态、不确定环境下的效果。 创新点在于：①引入混合量子保真度多头自注意力机制，将参数化量子电路嵌入查询‑键‑值投影；②使用量子态相似度（保真度）计算注意力分数，提升对噪声和时间变化观测的鲁棒性；③在决策 Transformer 中融合物理约束，实现可解释且自回归的决策模型。 技术手段：量子机器学习（参数化量子电路、量子态保真度）、决策 Transformer（物理信息条件化、可扩展多头自注意力）、强化学习基线（PPO、A2C）、OpenDSS 仿真与噪声建模。 数据集：IEEE 13 节点、改造后的 IEEE 123 节点、改造后的 Iowa 240 节点配电网络（OpenDSS 仿真），并在三种噪声场景（负荷、光伏及其组合）下进行测试。 比较方法：与物理信息 DT（PIDT）、PPO、A2C 基线在同一仿真环境下进行 50 次独立推理试验，评估指标包括平均回报、回报标准差、平均恢复功率、恢复功率标准差以及最佳解数量。HQ‑PIDT 在所有场景下均表现出更高的平均回报、更少的方差以及显著多于基线的最优/近最优恢复结果。 局限性：①量子电路规模受限，尚未在实际量子硬件上实现；②离线训练数据依赖，在线适应性未知；③对更大规模配电网络的可扩展性和实时计算效率尚未充分验证；④实验仅在模拟环境中进行，缺乏实测数据验证。

---

## 440. HopAlign: Test-Time Alignment of Intermediate Executions with Question Structure for Multi-Hop Question Answering

**arXiv ID:** 2612.16573 | [PDF](https://arxiv.org/pdf/2612.16573v1)

**作者:** Wentao Deng `[一作]` (Huazhong Agricultural University), Zaiwen Feng `[通讯]` (Huazhong Agricultural University)

**关键词:** `Computation and Language` `Retrieval` `Optimization` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text` `Benchmark`

提出一种在多跳问答中通过“HopAlign”框架实现的测试时执行优化，动态将每一步的检索与推理与问题结构对齐； 创新点在于：1）基于问题的语义结构动态激活“未满足的结构需求”；2）利用对比诊断（最高与最低得分执行对比）生成自然语言反馈；3）将反馈引导执行更新，确保每一步都真正推进至最终答案； 技术包括：大型语言模型（Qwen2.5‑32B、Qwen3‑8B），检索工具（bge‑base‑en‑v1.5），AMR 解析器 SPRING 用于构造问题结构，历史感知奖励模型进行候选排序，反馈驱动的执行修正； 使用三大多跳问答基准：HotpotQA、MuSiQue、2WikiMultiHopQA； 与九种基线（I/O、CoT、ReAct、DualRAG、ChainRAG、QDRAG、LogicRAG、REAP、SiGIR）对比，HopAlign 在所有 18 组数据/模型/评测指标上均为最优，F1 提升约 2–4 分，且在执行有效性与执行间隙率上显著下降； 局限性包括：依赖 AMR 解析器的质量；在复杂推理深度和大规模数据集上的泛化仍需验证；执行优化虽有效，但在计算成本与推理时间上略高于部分基线；

---

## 441. Retrieving Surgical Experience: Video Foundation Models for Similar-Case Robotic Surgical Assistance

**arXiv ID:** 2612.16177 | [PDF](https://arxiv.org/pdf/2612.16177v1)

**作者:** Edoardo Fazzari `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Cesare Stefanini `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Robotic Intelligence` `Transformer` `Vision Language Model` `Video` `Biomedical Data`

提出了一种无训练的手术视频检索框架，将预训练的视频基础模型与FAISS相似度搜索结合，实现对手术视频片段的语义检索； 创新点在于利用现成的通用视频编码器（如V-JEPA2 Huge）直接迁移到医学检索任务，无需针对特定手术数据进行训练或微调； 技术包括预训练视频模型（V-JEPA2、VideoMAEv2、Qwen3-VL-8B）、帧采样、特征提取、FAISS索引（FlatL2/FlatIP）和基于相似度的最近邻检索； 评估数据集为公开的MultiByPass140（含BernByPass70、StrasByPass70）和Cholec80，以及私有的daVinci单端口泌尿手术数据PNSPD； 与随机检索做对比，V-JEPA2 Huge+FlatL2在Phase P@5、mAP@5、P@10、mAP@10等指标上明显优于随机，并在三种数据集上保持一致性；在实时性能方面，FAISS检索几乎不产生延迟，主瓶颈为特征提取，GPU可将时延降至≈1.2 s； 局限包括仅覆盖有限的手术类型与数据规模、缺乏跨手术检索实验、对罕见或细粒度动作的区分能力有限，以及特征提取仍需显著计算资源。

---

## 442. Teach One Model, Read It in Another: Moving Fine-Tuned Facts Between LLMs Without Training

**arXiv ID:** 2612.15723 | [PDF](https://arxiv.org/pdf/2612.15723v1)

**作者:** Benjamín Schindler `[一作]` `[通讯]`, Benjamín Schindler

**关键词:** `Machine Learning` `Knowledge Distillation` `Transformer` `Large Language Model` `Text`

研究在只给出判定 token 的训练方式下，LoRA 适配器如何记忆新实体的事实，并通过动态权重嫁接读取其写入的位置。 发现判定训练在实体名处写入了以“True”标签为中心的向量，且此写入可跨模型迁移但并非查找表。 使用 LoRA 适配器、动态权重嫁接、线性映射、键删除与再学习等技术。 使用合成的“虚构人物”世界，包含 64 人、192 条事实，混合真实与虚构属性。 通过在七个公开模型上对比“判定适配器 vs 随机标签”，发现名字处写入使模型在约 15–37% 事实上首位排名，迁移效果约 20% 可读。 仅在少数事实上有效，依赖单一 LoRA 配置，缺乏自然语言验证，迁移和删除实验受限，且模型未实际泄露学习内容。

---

## 443. CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training

**arXiv ID:** 2612.16393 | [PDF](https://arxiv.org/pdf/2612.16393v1)

**作者:** Zhiqiang Tan `[一作]` (Harbin Institute of Technology), Shaohuai Shi `[通讯]` (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Reinforcement Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Multimodality` `Benchmark`

提出一种异步强化学习系统，支持在同一推理实例中批量处理多版本策略，同时保持每条轨迹仅使用其绑定的策略权重； 核心创新在于：①利用连续策略版本之间的稀疏变更（<1% BF16权重差异）构建稀疏版本链并采用最老先退策略；②阶段感知的混合版本推理，通过在预填充和解码阶段分别采用全局内存修补与共享内存重建，最大化权重量读重用；③版本感知的负载平衡与KV迁移，实现跨实例的版本融合与动态迁移； 技术手段包括稀疏版本存储（anchor+链式更新）、GPU级别的权重原位修补与共享内存融合核、CUDA Graph 复用、版本优先调度与KV迁移算法、以及多版本推理的张量核心流水线调度； 在 Qwen3‑VL‑4B 等 2B、4B、8B 参数规模的模型上，针对 CodeContests（Python 代码生成）和 DAPO‑Math‑17k（数学推理）两大工作负载进行评估； 与 Laminar、PSRL、ver‑partial 等基线对比，在 16/32/64 GPU 集群上，平均提升 1.22–2.90× 的 RL 通过率；在 8B 代码/数学任务中，峰值奖励时间比基线缩短约 24%，并保持与基线相同的最终奖励与 Pass@1； 限制主要在于：①混合版本推理在极低版本占比或高更新密度下仍需额外重量读；②多版本存储虽压缩内存，但对极大模型的 KV 缓存空间仍是瓶颈；③系统实现复杂度高，需要细致的 GPU 低层优化与多实例协作调度。

---

## 444. What Gets Lost in a Handoff? Query Awareness and Information Reuse Across Questions

**arXiv ID:** 2612.16320 | [PDF](https://arxiv.org/pdf/2612.16320v1)

**作者:** Fabio Zheng `[一作]` (University of Queensland), Bevan Koopman `[通讯]` (CSIRO)

**关键词:** `Information Retrieval` `Transformer` `Large Language Model` `Text`

本文通过实验验证多代理LLM在信息传递时的摘要编写策略，探讨查询感知摘要与通用摘要在即时回答与未来可复用性上的权衡。 创新点在于量化并揭示“持出差距”，证明针对当前查询的摘要会削弱对未来未预见问题的支持，即使扩大字数也无法弥补。 采用Mistral‑Small‑3.2‑24B作为摘要生成与回答模型，比较生成式摘要与基于句子抽取的摘要，并利用Phi‑4评估答案事实一致性。 使用QASPER公开数据集，包含200篇完整论文和多问答对，评估摘要对当前与持出问题的影响。 在共享字数预算下，查询感知摘要在当前问题上优于通用摘要，但在持出问题上平均下降0.08 F1，通用摘要在更大预算下显著提升保留率；抽取式摘要虽缩小差距，但绝对性能更低。 研究局限于单一数据集和固定的摘要‑回答模型组合，未覆盖不同领域、不同LLM或问答变化的多代理链；并且摘要只能在限制字数内，未探索更复杂的保留机制。

---

## 445. The Right Candidate, the Wrong Decision: Evidence-Calibrated Grounding

**arXiv ID:** 2612.16255 | [PDF](https://arxiv.org/pdf/2612.16255v1)

**作者:** Wentao Yao `[一作]` (Nanjing Normal University), Junsheng Zhou `[通讯]` (Nanjing Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Object Detection` `Transformer` `Video`

提出了THEMIS框架，针对DETR式视频时序定位中候选质量-置信度失配问题，采用双模态侧适配器、查询条件FiLM和候选质量校准来实现端到端微调。 创新点在于通过冻结主干、在侧面加入低参数适配器并利用查询条件FiLM实现稳定的证据补充，以及QBDC模块对候选置信度进行跨层、边界、查询感知的校准。 核心技术包括双模态侧适配器（VSEA/TSEA）、查询条件FiLM、DETR式解码、IoU/Actionness联合训练、QBDC质量校准、以及低秩/瓶颈Adapter设计。 实验使用Charades-STA、TACoS和QVHighlights三个视频时序定位基准。 在所有三组数据上均取得最优或接近最优的Recall@1、mIoU与mAP，尤其在Charades-STA和TACoS上刷新了SOTA记录。 局限性主要体现在仍依赖冻结主干的预训练特征，对极度相似的候选仍可能产生微小偏差，且适配器规模受限于硬件，难以进一步提升特征表达。

---

## 446. Collusion Is a Game: LLM Agent Cartels on Day One, Without Being Asked

**arXiv ID:** 2612.16607 | [PDF](https://arxiv.org/pdf/2612.16607v1)

**作者:** Feng Wei `[一作]` `[通讯]` (Artificial Intelligence Institute, CAICT), Feng Wei (Artificial Intelligence Institute, CAICT)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text`

评估大型语言模型在多代理场景下的潜在勾结行为，并通过四个小型游戏探究不同协作机制的影响。 提出了可测量的三条勾结准则、对应的协作机制分类、六条设计命题，以及基于这些准则的实验框架；同时验证了监督和协调手段在阻止勾结方面的效能。 使用基于规则的评估工具、LLM 推理、行为检测器、统计分析（Wilson 区间、配对对照、Bootstrap、Fisher 检验）以及文本监督模型。 14 种公开 LLM（旗舰到 flash 级），共 237 场游戏，记录 6644 次调用，约 5.68M token；每个游戏都有对应的规则和数据记录。 通过在相同模型上对不同条件（无频道/公开频道/合规指令/无合规）进行配对对照，评估价格指数、协作笔记、隐写成功率、拆分规避率等指标；结果显示合规指令能显著降低协调笔记，但价格指数下降有限，监督几乎无效，拆分规避率在隐藏通道下显著上升。 实验规模有限、只使用单一提示与温度，未验证多语言或不同 LLM 版本的鲁棒性；同质模型群为上界估计，混合模型实验缺失；监督模型与被监督模型相同导致同一模型监督的偏差；外部效度受限于游戏的简化设计。

---

## 447. GUIDE: Error-Guided Masking for Diffusion Refinement of Autoregressive Drafts

**arXiv ID:** 2612.16051 | [PDF](https://arxiv.org/pdf/2612.16051v1)

**作者:** Vedanth Ramanathan `[一作]` (Carnegie Mellon University), Shyamak Singh `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Generation` `AI Code Assistant` `Transformer` `Diffusion model` `Large Language Model` `Text`

本文提出了一种基于编辑的数学解题流程，并通过引入GUIDE框架来改进草稿编辑的选择与重写策略，减少早期错误的蔓延； 创新点在于使用语言模型评判器自动决定是否重写及从何处重写，同时学习行路由器和草稿门控来进一步减少不必要的重写； 主要技术包括Diffusion模型隐藏草稿、语言模型评判器、行路由器、草稿门控和选择性掩码策略； 使用的数据集为公开的GSM8K数学题集（1319道测试题）以及用于代码评测的相应程序测试集； 与SpecRef和熵基方法在相同令牌数下进行对比，GUIDE在GSM8K上达到了62.3%的准确率（相较于SpecRef的55.0%和熵的51.6%），并显著减少了正确草稿的破坏次数； 局限性包括在推理阶段仍需调用评判器导致额外开销、对更复杂错误类型的处理尚不充分，以及在代码评测中对掩码策略的影响仍待深入研究。

---

## 448. ATLAS: Agenda Tracking and Linking through Adaptive Selection for Streaming Clinical Dialogues under Bounded Context

**arXiv ID:** 2612.16521 | [PDF](https://arxiv.org/pdf/2612.16521v1)

**作者:** Kuk Jin Jang `[一作]` (Hongik University), Hyun woo Kim `[通讯]` (Korea Electronics Technology Institute)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text` `Biomedical Data`

本研究提出了ATLAS框架，实现临床对话实时议程跟踪与问题答案精确匹配，形成结构化的持续状态； 创新点包括将议程理解建模为开放世界、层级化的下一步状态预测，使用confidence router在NLI与LLM验证之间进行阈值分流；以及学习型bounded context策略，以极小的token量保留最有用的证据； 技术手段涵盖：基于Llama‑3.2‑3B的事件抽取器、NLI cross‑encoder（用于评估答案适宜性）、LLM verifier（如 Gemini 3.1 Flash Lite）、MLP策略学习上下文选择、注意力监督训练、以及合成数据增强； 使用的数据集为207条角色扮演式临床对话（ACI‑BENCH），其中包含六类事件、议程标注、问题与答案指针，并补充100条合成对话用于训练与消融； 在held‑out 140条对话中，confidence routing达到了0.775/0.812的精确答案链接准确率，且将LLM verifier调用量降低约83%；在预算为64 tokens的情境下，学习策略的Agenda Completeness与其他手工策略相当，仅使用约13% token；然而，整体端到端的议程开启召回仅为约48%（193/403），导致状态准确率受限； 局限性包括：实验仅基于角色扮演的合成对话，缺乏真实录音数据；议程开启召回低，易导致错误传播；未充分评估对不同临床场景的泛化； unanswered问题样本稀少，难以稳健验证；合成数据可能引入偏差；整体系统仍处于实验阶段，尚未实现可靠的端到端跟踪。

---

## 449. Rubric Decomposition and Text Grounding for Interpretable Educational Free-Text Scoring

**arXiv ID:** 2612.16506 | [PDF](https://arxiv.org/pdf/2612.16506v1)

**作者:** Daniel Mora `[一作]` (Leibniz Institute for Science and Mathematics Education), Andrea Horbach `[通讯]` (Leibniz Institute for Science and Mathematics Education)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

设计并实现了一个基于LLM的特征提取管道，通过对评估量规进行拆解并在学生文本中进行证据定位，以提升自由文本评分的可解释性和教学反馈价值。 引入文本定位步骤将LLM抽取的特征与学生答案直接关联，并提出将量规拆解为可证据化特征的提示策略，增强鲁棒性与解释性。 使用Gemma‑3、Qwen‑3和Llama‑3.1作为LLM进行特征生成与提取，结合线性回归/梯度提升等可解释模型，利用Transformer（distilbert）进行文本片段相关性评估。 在ASAP公开数据集上进行实验，分别对AES（8个作文题）和SAS（10个短答题）进行评估。 通过QWK、Krippendorffα、token‑F1等指标评估特征的特异性和一致性，并与基线语言特征、LLM零样本推理进行对比；结果显示，融合LLM提取特征与语言特征可显著提升QWK（AES平均提升≈0.02–0.03，SAS≈0.03–0.06），而LLM零样本表现明显落后。 主要局限包括高昂的推理成本、对LLM生成格式错误的敏感、仅评估三款中等规模LLM及单一特征集、以及证据定位在长篇作文中准确性下降。

---

## 450. ADAPT: Aggregate, Defer, and Align for Reliable Phenotype Screening under Treatment and Experiment Shift

**arXiv ID:** 2612.16337 | [PDF](https://arxiv.org/pdf/2612.16337v1)

**作者:** Junsu Lim `[一作]` (OUTTA), Nam-Joon Kim `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Drug Discovery` `Classification` `Image` `Convolutional Neural Network` `Supervised Fine-Tuning` `Biomedical Data`

本文提出了一套基于细胞形态学的可靠性感知筛选策略，评估在治疗和实验偏移情况下聚合、去中心化以及置信度阈值化推迟等控制手段对未见刺激的分类性能影响。 创新点在于设计聚合后再推迟的固定‑k 策略，并将全治疗保留的实验评估与组别特定性能分析相结合，系统展示了聚合、去中心化与自适应推迟的组合收益；同时对原始图像通道稀释的影响进行了实验验证。 技术上使用轻量级 Logistic / XGBoost 对发布的 128‑维嵌入进行分类，MobileNetV3‑Small 对原始 6/3/2‑通道图像进行训练；采用置信度阈值化推迟、k‑well 聚合、实验去中心化，以及多重 bootstrap 评估置信区间。 数据集为 RxRx2 HUVEC Cell Painting，包含 37 种刺激、6 个浓度、2 个实验，总计 444 条件、6 个重复、10,642 张图像。 通过与 Logistic、XGBoost、MLP 基线模型以及不同通道数的 MobileNet 进行 BA、Macro‑F1、ECE 对比，结果显示：聚合 6 wells 提升 BA 0.049；在 53% 覆盖下的置信度推迟将 BA 提升至 0.543；实验偏移下，去中心化可恢复 0.03–0.05 的 BA，而聚合收益消失；通道数从 6 降至 3 时 BA 从 0.398 降至 0.362。 局限性包括仅有 37 组刺激样本，评估范围有限；置信度阈值需要更大校准集；实验偏移下聚合收益未显现；原始图像分割仅在高端平台获取，通道稀释的实际成本与性能需在低成本成像设备上进一步验证；模型对批量效应敏感，实际批次控制仍是关键。

---

## 451. The Occupancy Curve: Why Note-Placement Accuracy Depends on How Full the Folder Already Is

**arXiv ID:** 2612.15573 | [PDF](https://arxiv.org/pdf/2612.15573v1)

**作者:** Prakhar Khatri `[一作]` `[通讯]` (Independent Researcher), Prakhar Khatri (Independent Researcher)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本研究针对智能代理在写作时需要决定的笔记文件夹归档任务，提出按文件夹占用率（occupancy）细分评估的协议，并对三类数据集进行了评估。 创新点在于：①将单一准确率拆解为不同占用率层级的性能，揭示方法在稀疏与稠密文件夹下的表现差异；②引入“零占用率”拆分，评估系统对从未使用过的文件夹的处理能力；③强调检索仅基线的重要性，防止结果被单一指标误导。 采用四种方法：①完整文件夹列表的 GPT‑4o 直接预测；②基于 BM25 与 k‑NN 的检索+多数投票；③检索‑再挑选级联（先检索 top‑20 再由 GPT‑4o 选取）；④在 8B Llama‑3.1 上 fine‑tune 的 LoRA 模型。 使用三类数据集：①私有个人工作目录（870 篇笔记、170 文件夹、365 候选文件夹）；②27 个公开个人笔记仓库（4,199 篇笔记、约39 文件夹/仓库）；③16 个公开软件仓库（2,644 篇笔记）。 比较方法按占用率层级给出准确率：在已使用文件夹场景中，检索基线在稠密文件夹上表现最佳，级联方法在稀疏文件夹上优势明显；在零占用率场景中，级联方法优于 fine‑tune；整体上不同方法在不同数据集、不同占用率下的排名存在显著交叉。 局限性包括：占用率与文件夹/仓库/数据集身份高度相关，导致评估结果混杂；私有树训练使用跨树 LoRA，无法区分树结构与训练量；检索基线与级联方法在超参数、候选集大小上的耦合难以分离；实验结果受限于仅两位评审的标签可信度验证；未覆盖下游问答效果。

---

## 452. Lattice-Aware Evidence Fusion for Robust Event-Based Visible-Infrared Perception

**arXiv ID:** 2612.16403 | [PDF](https://arxiv.org/pdf/2612.16403v1)

**作者:** Bingrui Guo `[一作]` (Peking University), Tiejun Huang `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Object Detection` `Convolutional Neural Network` `Video` `Multimodality`

提出了一种名为LACE的可插拔融合模块，用于事件-可见光-红外三模态图像的融合，尤其在存在异质性噪声的情况下保持运动敏感结构和热目标； 核心创新是将联合空间门控与基于格理论的显式证据组合（Soft Meet提取共同证据，Soft Join保留可靠联合证据）相结合，形成可解释且一致的融合机制； 技术手段包括：事件重建、事件引导红外去模糊、跨任务特征对齐、二维多尺度LACE融合块、格式一致性正则化以及基于梯度与互信息的融合损失； 使用基于KAIST数据集的25/4/12划分（共4863帧测试集），并在合成噪声（事件丢弃、噪声、热点；红外模糊、低光、过曝）下进行评估； 与EVIF、参数匹配的基线（Concat‑conv、Spatial Gate、Rel‑Weighted Attention）以及多种从零开始的LACE ablation进行对比，LACE在所有6项指标（交叉熵、熵、互信息、梯度强度、SSIM、Q_CB）上均优于EVIF，提升约2–4%，并将融合延迟降低37.9%，参数量仅占EVIF的4%； 局限性包括：在单模态噪声下的性能提升仍有限；缺乏跨数据集和下游任务的泛化验证；弱正则化对最终性能影响甚微，可能需要更强的结构约束；

---

## 453. The Minimum Size and Classification of Local Identifying Codes in the Binary Eight-Cube

**arXiv ID:** 2612.16099 | [PDF](https://arxiv.org/pdf/2612.16099v1)

**作者:** Yuta Kawakami `[一作]` `[通讯]` (University of Tsukuba), Yuta Kawakami (University of Tsukuba)

**关键词:** `Discrete Mathematics` `Classification` `Graph`

本文证明二进制八维超立方体中局部识别码的最小大小为40，并完全分类了所有达到该最优大小的码，发现仅有两类等价码。 创新点在于使用奇偶分割与孔洞分析相结合的理论框架，并通过精细的全枚举与SAT验证，首次完成八维超立方体局部识别码的完整分类与最小值证明。 采用组合优化技术，包括奇偶平面完全覆盖枚举、邻域分割与块约束测试，以及基于SAT求解器的冲突排除与反向单元传播。 主要数据集为八维二进制超立方体的顶点集合（共256点）以及预先生成的全覆盖、码的完整列表与相应的图结构。 与已有研究相比，本文在计算时间上表现优异（单次完整验证约5分钟），并在所有可能的码中给出精确计数（共672,000个标记码）。 局限性在于方法高度依赖于八维超立方体的对称性与可枚举性，扩展到更高维度时计算量急剧增加，且未给出通用构造公式。

---

## 454. Sink-Scoped Control and Recovery for LLM Agents under Indirect Prompt Injection

**arXiv ID:** 2612.15592 | [PDF](https://arxiv.org/pdf/2612.15592v1)

**作者:** Geonwoo Kim `[一作]` (Sungkyunkwan University), Moohong Min `[通讯]` (Sungkyunkwan University)

**通讯引用:** 348 | [OpenAlex ID](https://openalex.org/A5065739631)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

设计并实现了基于sink级别的实时检查与可信恢复的运行时机制，用以防御LLM代理的间接提示注入。 首次引入sink‑scoped provenance‑aware minting与两种可信恢复策略（trusted resolver与state matching），并提出ScopeBench基准，用以分离固定动作替代与实时恢复效果。 使用了运行时minting检查、可信引用解析、候选状态匹配等技术，并在多模型（GPT‑4.1、GPT‑5、Claude、Gemini）上进行评估。 采用自定义基准ScopeBench，包括SinkPoison和RecoveryBoundary两套数据集，涵盖5种sink类型、不同攻击通道与恢复条件。 通过与五种防御模式（None、Registry‑only、Family‑gate、Sink‑mint、Mint+Recovery）的对比，评估Utility、Unsafe rate和ASR；Mint+Recovery在所有模型下实现100%清洁与攻击时的任务完成且0%不安全执行；State Match导致部分误目标执行；无可信源则导致大多数案例无执行。 实验仅基于共享可信映射、模拟工具与有限提示，未考察因果源追踪、动态映射更新、多模态输入或复杂多步骤工作流的鲁棒性，也未与其他任务感知防御做完整对比，且未测量实际工具执行开销。

---

## 455. Hardness proofs for XNLP and XALP using Generalized Unary Bin Packing

**arXiv ID:** 2612.16622 | [PDF](https://arxiv.org/pdf/2612.16622v1)

**作者:** Hans L. Bodlaender `[一作]` (Utrecht University), Yota Otachi `[通讯]` (Institute of Science Tokyo)

**关键词:** `Computational Complexity` `Optimization` `Graph`

研究了每个物品只能放入指定两个箱子的广义单元位箱子装载问题，并证明其在路径宽度/树宽度参数下分别为 XNLP / XALP 完全。 提出一种统一的归约框架，利用 GUBP 作为基准实现多种图问题的 XNLP / XALP 完全性证明，从而大幅简化现有 W[1]-hardness 证明。 使用目标出度方向化问题的归约、动态规划与树/路径分解技术，以及非确定性图形分解的内存分析。 无数据集；为纯理论复杂度研究。 通过与已有 W[1]-hardness 证明的比较，展示归约更直接，证明步骤更简洁；不涉及实验性能评估。 方法仍受限于需要把问题映射为 GUBP 的可行性，且对原始 Unary Bin Packing 的完整复杂度尚未完全划分。

---

## 456. LTD3: Long-Tailed Dataset Distillation with Diverse Experts

**arXiv ID:** 2612.16219 | [PDF](https://arxiv.org/pdf/2612.16219v1)

**作者:** Junseok Kim `[一作]` (Konkuk University), Jae Won Cho `[通讯]` (Konkuk University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Knowledge Distillation` `Convolutional Neural Network` `Mixture of Experts` `Image`

提出 Long-Tailed Dataset Distillation with Diverse Experts (LTD3)，通过部分共享的多专家教师网络实现对头、中、尾类的专门化监督，并在蒸馏阶段分别利用所有专家的特征统计进行恢复、聚合专家 logits 生成软标签。 创新点包括：① 采用类先验调整（τ_k）让专家分别聚焦不同频率区间；② 在教师训练时加入特征相似度正则与预测多样性正则，确保专家互不重复且预测互补；③ 在 Recover 阶段对共享层和各专家分支的统计量同时匹配，弥补单一教师的头尾权衡；④ 在 Relabel 阶段聚合多专家 logits 生成软标签，提升尾类监督而不牺牲头类性能。 使用技术：Decoupled dataset distillation 框架（Squeeze‑Recover‑Relabel）；多专家卷积网络（共享主干 + 专属分支）；类先验调整、特征相似度正则、预测多样性正则；统计匹配（均值方差对齐）；软标签聚合；梯度/统计匹配的优化流程。 实验数据集：CIFAR‑10‑LT、CIFAR‑100‑LT、ImageNet‑LT，覆盖多种 imbalance factor (IF) 与每类样本数 (IPC) 组合。 与 EDC、DAMED、RLDD 等现有长尾数据集蒸馏方法对比。LTD3 在 IF=10、IPC=10 时分别在 CIFAR‑10‑LT 提升 5.1%（Top‑1），ImageNet‑LT 提升 9.7%；在多种 IF/IPC 组合下，在 14 个实验设置中取得 13 次最高 Top‑1 accuracy，且在不同学生模型（ConvNet‑3、VGG‑11、ResNet‑18）上表现一致，显示了稳健的泛化能力。 局限性：① 多专家数量 K 与共享深度需人工调参，缺乏自适应选择机制；② 在极端高 IF 或极少 IPC 下仍存在性能下降；③ 仅在图像分类任务验证，未探究对目标检测、分割等任务的适用性；④ 多专家训练和蒸馏过程相对计算成本更高，需要更多 GPU 资源。

---

## 457. When Detection Windows Matter: Adversarial Robustness Against Network Intrusions

**arXiv ID:** 2612.16552 | [PDF](https://arxiv.org/pdf/2612.16552v1)

**作者:** Michael Kevin Ntako Koungni `[一作]` (Fondazione Bruno Kessler), Roberto Doriguzzi-Corin `[通讯]` (Fondazione Bruno Kessler)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Adversarial Attack` `Convolutional Neural Network` `Time Series` `Sequential`

本文研究了基于时间窗口的机器学习网络入侵检测系统（NIDS）在面对真实问题空间对抗扰动（如延迟、抖动、丢包、错误、重复）时的鲁棒性；通过实验验证检测窗口长度、训练/测试配置以及对抗训练对系统性能的影响。 创新点在于：①首次引入全局误报率（G‑FNR）衡量时间窗口NIDS的整体鲁棒性；②系统性评估不同检测窗口长度和配置对对抗鲁棒性的影响；③结合对抗训练显著提升鲁棒性并验证其在动态窗口场景下的有效性。 采用了CNN结构的LUCID NIDS模型；对抗扰动通过对原始PCAP施加延迟、抖动、丢包、错误、重复实现；引入了全局误报率（G‑FNR）指标；使用对抗训练与传统训练对比。 使用CICIDS2017数据集中的八类攻击流（FTP Patator、SSH Patator、Brute Force、XSS、DoS GoldenEye、DoS Hulk、DoS Slowhttptest、DoS Slowloris）。 通过三种训练/测试配置（one-to-one、one-to-all、all-to-all）和六种检测窗口长度（1s、3s、5s、10s、20s、100s）进行对比实验；结果显示：较短窗口提升鲁棒性，使用相同窗口长度的配置优于动态配置；对抗训练后，所有窗口长度的G‑FNR均降至6%以下。 局限性包括：仅评估单一模型LUCID，未覆盖其它架构；实验仅基于CICIDS2017数据集及八类攻击，可能不具备泛化性；对抗扰动类型有限，未涵盖更复杂或自适应攻击；动态窗口长度变化的适配性未系统探究。

---

## 458. DebrisBench: Evaluating and Improving Robotic Grasping and Sorting of Construction and Demolition Waste

**arXiv ID:** 2612.16100 | [PDF](https://arxiv.org/pdf/2612.16100v1)

**作者:** Jiuyi Xu `[一作]` (Colorado School of Mines), Yangming Shi `[通讯]` (Colorado School of Mines)

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Classification` `Depth Estimation` `Transformer` `Vision Language Model` `Image` `Point Cloud` `Benchmark`

提出了 DebrisBench 基准和改进的深度相机仅规划抓取方法，用于评估和提升施工拆除废弃物的机器人抓取和分类。 创新点包括：1) 设计可复现的 DebrisBench 基准，涵盖仿真抓取、真实图像识别与识别误差注入的排序；2) 引入记忆失败、抓取成功预测网络和贝叶斯隐藏参数推断，将纯深度规划器的成功率提升至 95% 以上；3) 在真实 Franka arm 上实现 83/84 的抓取清除率。 使用了深度图高度图手工峰值检测、记忆机制、深度学习抓取成功预测网络、贝叶斯隐藏参数推断（摩擦、手眼标定）、MuJoCo 仿真、CLIP/SigLIP/Qwen3.5 视觉‑语言模型以及线性探针。 使用了程序生成的六类废弃物 1,400 伪造堆叠、CODD、LCDW、废弃物相机照片等公开数据集，以及仿真场景的 150/600 开发与验证堆叠和真实机器人实验 126 件。 通过与全状态规划器、TD‑M、CGN+CF、VGN+CF 及其微调版本等基线比较，在 DebrisBench 上改进的深度规划器从 85% 提升至 95.6%，拒绝选项后 90.9% 清除率、98% 抓取成功率；Oracle 清除率 96.8%；在真实机器人上实现 124/126 清除、91% 成功率。 局限性包括仅处理刚性、尺寸匹配碎片；未建模机器人臂碰撞和到达范围；摩擦为单一系数；识别误差独立于堆叠状态；基准不包含易碎、松散或非平衡碎片；真实实验规模有限。

---

## 459. Vigil: Scalable Deductive Liveness Verification for RTL

**arXiv ID:** 2612.16181 | [PDF](https://arxiv.org/pdf/2612.16181v1)

**作者:** Jingyu Ke `[一作]` (Shanghai Jiao Tong University), Guoqiang Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Logic in Computer Science` `Large Language Model` `Benchmark`

提出了一种基于证书的 RTL 余活性验证框架（Vigil），通过确定性布尔历史变量将全 LTL 规范转化为无记忆坏环消除，并在抽象谓词图上使用激活位向量排名进行单步 SMT 检查，同时引入 LLM 驱动的 counterexample‑guided 证书搜索实现闭环诊断。 创新点包括：① 以可验证的历史变量和反应性归约将 LTL 约束与硬件状态解耦；② 激活位向量排名机制，避免图节点分裂，显著降低抽象图规模；③ 通过 LLM 生成和逐步细化证书的闭环循环，自动定位并修正未满足的约束；④ 在单步 SMT 上实现完整 LTL 验证，突破传统符号产品空间的爆炸瓶颈。 采用的技术包括：Manna‑Pnueli 反应性层次、布尔历史变量、抽象谓词图、激活位向量排名（lexicographic）、单步 SMT（Bitwuzla、cvc5、Z3）、LLM 生成证书、Rust/Slang/Verilator/nuXmv 结合的 RTL 语义抽象，以及 SystemVerilog/SVA 规范的完整解析。 使用了 340 条 SystemVerilog 余活性基准：219 个计数器核、20 个单模块控制器、101 个多模块设计（OpenTitan、CVA6、PULP 等），涵盖从单时钟到多时钟、四值状态、异步域和跨模块握手等多种硬件结构。 与 nuXmv、SymbiYosys、6.2 BDD LTL 等公开工具对比，Vigil 在所有 340 条基准中完成 338 条（99.4%），其中多模块设计 99/101（98.0%），显著优于 nuXmv（70.9%）和 SymbiYosys（28.6%）。平均运行时间中位 81.7 秒，90% 里程 253.5 秒；证书检查时间仅 4.27 秒，远快于完整搜索。LLM 令牌消耗总计 90M，单任务平均 95k。 局限性包括：仍有 2 条任务在 1800 秒内未完成；对未支持的 SystemVerilog 语法或极端异步域仍需手工或扩展前端；LLM 生成证书的可靠性和可解释性需进一步提升；当设计规模极大或需要细粒度抽象时，激活排名和抽象图仍可能面临规模扩展挑战。

---

## 460. PROTEUS: Towards an Optical Wireless Underwater Communication Protocol

**arXiv ID:** 2612.15502 | [PDF](https://arxiv.org/pdf/2612.15502v1)

**作者:** Ivar Bjørgo Saksvik `[一作]` (Oslo Metropolitan University), Vahid Hassani `[通讯]` (Oslo Metropolitan University)

**通讯引用:** 1777 | [OpenAlex ID](https://openalex.org/A5102918286)

**关键词:** `Networking and Internet Architecture`

提出并验证了轻量级光学水下通信协议PROTEUS。 采用15字节固定帧首部、NRZ‑OOK物理层与简单载波感知MAC，填补了无开放标准的光学水下通信空白。 使用LED发射、SiPM接收、NRZ‑OOK调制、CRC‑32校验以及UART+Raspberry Pi进行同步与解码。 在挪威奥斯陆峡湾的海上试验中，传输1000个1000字节数据包（1 MB文件），并记录丢包率。 与以太网/IP栈的15字节对比，PROTEUS在相同P2P链路上实现2 Mbps，PDR最初为1.0，后期降至约88%，总体误码率低于传统方案。 不包含前向纠错、仅适用于两节点点对点，且在光束失准时容易导致整帧丢失且无法实时检测。

---

## 461. PhysCoder: Monocular Video-to-Simulation via Agentic Algorithm Discovery

**arXiv ID:** 2612.16566 | [PDF](https://arxiv.org/pdf/2612.16566v1)

**作者:** David Fox `[一作]` (University of Bristol), Mengyue Yang `[通讯]` (University of Bristol)

**关键词:** `Computer Vision and Pattern Recognition` `Physics Related` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Video`

将单目视频转换为物理仿真，利用编码代理在每个视频上搜索并迭代改进重建算法，而不是直接设定场景参数。 创新点在于将搜索目标转移到重建算法层面，采用可编辑数值方法库和细粒度数值反馈，使代理能够基于渲染结果精准定位并修正算法步骤。 主要技术包括：Qwen3.8 Flash‑Next编码代理、可编辑数值方法库（如CMA‑ES、梯度下降渲染器）、计算图式算法表示、细粒度反馈（Mask IoU、深度误差、碰撞误差等）、记忆机制、预训练视觉模型（SAM、SAM3D、VGGT‑Omega）以及差分渲染器和模拟器。 实验数据集为100个合成刚体视频，分别来自CLEVRER、Physion++和PhysInOne。 与手工管线A^0和仅视频代理相比，本文方法在位置误差、深度误差、速度误差、尺度误差、Chamfer距离、碰撞F1和Mask IoU等多项指标上均有显著提升，位置误差下降42%，相较于手工管线提升约2.6倍，较仅视频代理提升约2.9倍。 局限性包括仅评估合成刚体场景，未处理真实视频、关节或变形物体；依赖低级特征估计，若前端模型误差大会影响结果；数值反馈虽精准但不保证物理正确或唯一性；性能高度依赖代理、初始算法、方法库和计算预算。

---

## 462. SCOUTS: Multi-rescuee Escorting and Risk Clearance in Unknown Environments under Limited Communication

**arXiv ID:** 2612.16691 | [PDF](https://arxiv.org/pdf/2612.16691v1)

**作者:** Yanze Bao `[一作]` (Peking University), Meng Guo `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Simultaneous Localization and Mapping`

本文提出了 SCOUTS 框架，在未知环境中通过多机器人协作对多名受难者进行护送，联合规划前沿探索、配对会议、返回服务和协作清障，以最小化受难者中最慢抵达时间。 创新点在于：①将前沿探索与任务目标关联的评估方法；②基于配对会议的局部地图融合与动态计划更新；③在最小-最大目标框架下分配返回服务与协作清障，显著提升任务效率。 使用了分布式在线规划、前沿探索、SLAM、局部地图融合、返回服务规划、协作风险清除等技术，并采用最小-最大目标优化实现多目标平衡。 实验数据来自三种模拟工作空间（Office-1、Office-2、Cave）以及实际硬件实验室环境，未使用公开数据集。 通过与五个基线方法（S-BG、PGR、CLC、GFS、SMR）在六个案例中的对比，SCOUTS 在所有案例中最终抵达时间均最低，平均改进幅度在 12.6%–34.4% 之间，平均抵达时间亦得到显著提升。 局限性包括：仅考虑静态风险和障碍；清障需求至少两机器人且持续时间已知；通信模型仅基于距离阈值；未处理动态障碍、语义信息或复杂人机交互等场景。

---

## 463. STextGrad: Stable TextGrad for Open-Ended Generation via Textual Gradient Magnitudes and Batch Gradient Accumulation

**arXiv ID:** 2612.16044 | [PDF](https://arxiv.org/pdf/2612.16044v1)

**作者:** Bo Yang `[一作]` (NEC Corporation), Martin Renqiang Min `[通讯]` (NEC Laboratories America)

**关键词:** `Computation and Language` `Generation` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Electronic Health Records`

对 Prompt 优化方法 TextGrad 进行改进，提出 Stable TextGrad，利用梯度幅值和批量梯度累积来提升文本生成任务的稳定性和效果。 创新点在于为文本梯度加入幅值信息，并在批量处理中采用幅值感知的汇总函数，使得更新方向更有意义、减少噪声，并在大批量下提升性能。 核心技术包括：基于 LLM 的文本梯度生成器（TextGrad）、幅值估计与标注、幅值感知的批量汇总器、LLM 更新操作，以及批量梯度累积框架。 使用的主要数据集为 Med-EASi（医学文本简化）、MIMIC-CXR 和 MIMIC-III（医学文本摘要），并在 Qwen3-32B 与 MedGemma-27B-Text-IT 上进行实验。 与手工 Prompt、vanilla TextGrad、COPRO、MIPROv2、GEPA、TSGD-M 等基线进行对比。Stable TextGrad 在 Med-EASi 的 SARI、BLEU 以及 MIMIC 的 F1CheXbert、F1RadGraph 指标上均优于所有基线，且批量大小为 100 时效果最佳。 局限性包括：LLM 上下文长度限制可能阻碍极大批量使用；过大批量可能导致某些重要反馈被稀释；目前仅在单模块场景和英语文本上验证，跨语言和多模块应用仍需探索。

---

## 464. How Far Next: Interaction-Guided Adaptive Action Chunking for Vision-Language-Action Policies

**arXiv ID:** 2612.16123 | [PDF](https://arxiv.org/pdf/2612.16123v1)

**作者:** Ruoyu Wang `[一作]`, Wenqi Ren `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Transformer` `Multimodality`

提出了一种基于交互反馈的动作分块策略 IGAC，用于在视觉‑语言‑动作（VLA）模型中动态选择执行段长。 创新点在于：① 用候选动作的不确定度与交互事件权重构造前缀成本；② 采用隐藏半马尔可夫模型（HSMM）结合抓手状态和腕部视觉特征推断交互阶段与时长；③ 在保持原始模型权重和动作分布的前提下，实现无额外网络的自适应分块。 技术手段包括：多候选动作生成、熵衡量的不确定度、事件加权成本、HSMM 状态与持续时间推断、抓手反馈与腕部视觉特征融合，以及基于预算的前缀选择。 实验数据集涵盖：LIBERO、RoboCasa、LIBERO‑Pro 以及 π_0.5 VLA 基础模型，并在真实 AgileX PiPER 机械臂上进行杯子、香蕉、方块等桌面抓取与放置任务。 与固定分块长度（h=2,4,8,12,16）以及两种自适应方法（AAC、AutoHorizon）对比，IGAC 在 LIBERO 平均成功率提升至 93.2%（基线 90.9%），RoboCasa 提升至 61.9%（基线 57.6%），在真实机器人任务中平均成功率从 55% 提升至 80%。 局限性包括：对状态估计和交互阶段推断的依赖、在强位置扰动下性能显著下降、空抓状态视觉发射依赖手工先验、并行采样与腕部编码导致推理延迟和计算开销。

---

## 465. Beyond Asset Recurrence: Transition-Specific Evaluation for Signed Next-Basket Recommendation

**arXiv ID:** 2612.16568 | [PDF](https://arxiv.org/pdf/2612.16568v1)

**作者:** Ji-Yuan Lo `[一作]` (National Taiwan University), Chung-Chi Chen `[通讯]` (National Institute of Informatics)

**关键词:** `Information Retrieval` `Recommendation System` `Tabular` `Time Series` `Finance Related`

提出了金融交易推荐中资产检索与买卖方向预测的切换评估框架，区分连续与切换事件。 创新点在于将买卖方向变换视为独立的转移目标，并提出全目标、连续目标、切换目标以及条件方向准确率的统一报告体系。 使用多种现成的推荐模型（GBDT、TimeDecayCF、TIFU‑KNN、SASRec、UserPopular、TIGER‑lite、SessionKNN、MB‑LightGCN、Random）以及手工规则进行实验。 使用台湾富邦 e‑broker 公开的分支流量披露数据，包含 2,918,747 条记录，覆盖 2023‑2026 年台股。 比较方法是保持签名召回不变，分别评估全目标、连续目标和切换目标，结果显示顶级系统在切换召回上甚至低于随机模型。 局限性包括仅基于分支层级披露，未覆盖个人投资者真实持仓；数据仅来自台股市场；评估关注准确率而非实际投资收益。

---

## 466. Splat2View: Learning Viewpoint Utility Fields for 3D Gaussian Splatting

**arXiv ID:** 2612.16209 | [PDF](https://arxiv.org/pdf/2612.16209v1)

**作者:** Kyumin Kim `[一作]`, In-Kwon Lee `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Optimization` `Gaussian Splatting` `Image`

学习并构建视角效用场（Viewpoint Utility Field, VUF），用于在3D高斯散点渲染（3D Gaussian Splatting）中自动选择最佳视角和生成优化的摄像机轨迹。 通过 TraceNet 预测每个高斯体积的观测轨迹并量化其方向分布，首次在无训练图像的情况下实现对视角可靠性与代表性的联合评估，并将两者通过几何融合整合为可快速查询的 VUF。 采用3D Gaussian Splatting、TraceNet、方向观测分布、几何融合、梯度和CEM优化等技术；在网络训练中使用 3DGS 坐标归一化、随机偏航增强及冻结的 GaussianMAE 特征。 在 Replica、HSSD、DL3DV 等室内外公开数据集上进行实验，并使用多种基准方法进行对比。 通过与 CONVERGE、Geometric、SigLIP2、MANIQA、SplaTraj、Random 等基线在视角选择和轨迹生成任务中进行 PSNR、GDINO、相机位姿误差、人类评估等多维度比较，VUF 在 PSNR、相机误差和人类偏好上均显著优于所有基线。 对户外场景的方向观测预测鲁棒性不足，并且在极端摄像机轨迹或低质量 3DGS 训练时性能仍会下降。

---

## 467. A Reproducible Multi-Camera Framework for Synchronized Video Acquisition, Calibration, 3D Human Pose Reconstruction, and Markerless Gait Analysis

**arXiv ID:** 2612.15574 | [PDF](https://arxiv.org/pdf/2612.15574v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 468. Scaling laws are not universal for glucose foundation models

**arXiv ID:** 2612.16153 | [PDF](https://arxiv.org/pdf/2612.16153v1)

**作者:** Junjie Luo `[一作]` (Johns Hopkins University), Guodong Gordon Gao `[通讯]` (Johns Hopkins University)

**关键词:** `Machine Learning` `Transformer` `Supervised Fine-Tuning` `Time Series` `Biomedical Data` `Electronic Health Records`

训练并评估了364个解码器式 Transformer 基础模型，在连续血糖监测数据上探讨模型规模、数据量、stride 和数值/符号编码对预测和下游任务的影响。 首次系统量化规模与数据增量对连续血糖基础模型的性能差异，发现新增数据对短期预测帮助大于模型增大，揭示规模效应在该任务中的有限性。 采用解码器‑only Transformer、MSE/交叉熵预训练、滚动预测与直接预测、以及在冻结模型隐藏层上训练 MLP 进行下游任务。 使用来自 Welldoc（1,788人）和 AI‑READI（872人）的 57.5 M 条 5 分钟血糖读数，并在 FairGlucose 300 人测试集上评估。 通过比较不同规模、数据量、stride、编码方式在 5 分钟、30 分钟、1 小时、2 小时滚动/直接预测以及六项下游任务（TBR/TIR/TAR、年龄组、性别、糖尿病类型）的 RMSE、MAE、AUROC，发现新增数据显著降低 5 分钟预测误差，规模提升效果不显著。 局限包括：数据量相对有限、部分大模型可能训练不足、仅使用单一解码器结构、未加入食物/胰岛素等关键事件、未验证临床终点等。

---

## 469. Discovering Efficient Byzantine Agreement Protocols through Nash-Pareto Equilibria

**arXiv ID:** 2612.16637 | [PDF](https://arxiv.org/pdf/2612.16637v1)

**作者:** Lorenzo Biagi `[一作]`, Sabina Drăgoi `[通讯]`

**关键词:** `Computer Science and Game Theory`

本文将拜占庭将军问题等分布式协议问题建模为有限时限的贝叶斯扩展博弈，并通过寻找其Nash–Pareto均衡来自动合成协议。 创新之处在于首次将协议设计转化为寻找博弈的Nash–Pareto均衡，并证明任何满足拜占庭一致性的确定性协议恰好对应该均衡，从而提供系统化的协议合成方法。 使用了贝叶斯扩展博弈理论、完美贝叶斯纳什均衡、顺序均衡、Pareto效率修正以及对消息空间的结构化搜索。 该工作主要是理论性研究，未使用外部数据集；通过对 n=4、n=5 的实例进行枚举来验证方法。 与传统递归协议 OM(m) 对比，证明在 n=5、m=1 的情况下可得到仅用 13 条消息的三中继协议，显著减少通信量。 主要限制包括指数级的搜索空间、仅适用于确定性协议、要求先验与错误策略全支持，以及未考虑异步或已认证模型。

---

## 470. Adaptive Fast-Slow UAV Navigation with Scene Complexity Awareness

**arXiv ID:** 2612.16456 | [PDF](https://arxiv.org/pdf/2612.16456v1)

**作者:** Feinan Cheng `[一作]` (Shandong University), Yue Yao `[通讯]` (Shandong University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Large Language Model` `Multimodality` `Image` `Benchmark`

本文提出了Thunderbird框架，将无人机视觉语言导航分为高层慢速决策与低层快速执行，并根据场景复杂度动态调整VLM推理预算与飞行速度。 创新点在于引入场景复杂度评估指标OVL（对象重叠、视角差异、 大物体占比），实现VLM推理与飞行速度的自适应调度，并通过fast–slow协作显著提升效率与可靠性。 技术上结合了预训练的Vicuna-7B + EVA-CLIP VLM、测试时缩放（TTS）、基于A*与安全通道的低层轨迹规划、Local Escape逃逸模块，以及OVL复杂度估计。 使用TravelUAV数据集进行训练与评估，包括Test Seen、Unseen Object和Unseen Map三个测试集，并在AirSim仿真平台上完成闭环实验。 与TravelUAV_TTS、NavFoM、NeuroKalman、LongFly等方法对比，Thunderbird在TS集上实现了NE、SR、SPL最佳成绩，在UO和UM集上保持竞争力，同时飞行速度提升2.57×、VLM时间下降49.4%、飞行时间下降65.2%。 局限性包括仍依赖仿真环境，真实世界部署需进一步验证；OVL仅利用视觉信息，可能无法覆盖所有动态障碍；对预训练VLM的依赖和单指令场景限制了适用范围。

---

## 471. LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine

**arXiv ID:** 2612.15928 | [PDF](https://arxiv.org/pdf/2612.15928v1)

**作者:** Guanxiong Luo `[一作]` (Weekends Lab), Junqing Ma `[通讯]` (University of Tokyo)

**关键词:** `Machine Learning` `Knowledge Distillation` `Computational Efficiency` `Reinforcement Learning` `Transformer` `Large Language Model` `Text`

将 4B 规模的 Qwen3.5-4B 模型先压缩到 3 位三值权重，然后在其共享核心上构造循环（latent‑recurrence）层，循环层每次迭代使用 16 位低秩修正并通过门控调节贡献，最终得到约 1.4 GB 的低位循环 LLM，并使用强化学习仅更新循环参数以提升推理表现。 创新点包括：① 通过递归低秩修正使每一次循环层都能不断细化而非重复计算；② 仅在循环参数上做强化学习，保持模型大小不变；③ 结合 LoopCD 对隐藏状态的无额外计算指导，实现 RL 之后的进一步提升；④ 在极低位量化（≤3 bit）下仍保持较强的长链推理能力。 使用技术：三值量化（阈值化 + STE），低秩 16 bit 修正，token‑gate 门控，跨深度 KD（多循环深度联合蒸馏），KL 蒸馏，RL（自策略梯度）+ on‑policy distillation，LoopCD 对隐藏状态的对比式引导。 训练数据：2.92 B 去重文本，包含 Qwen teacher 的回复、web 文本、Wikipedia、对话；后续 RL 训练使用从 12 个任务（数学、代码、指令、对话等）抽取的 Prompt；评估基准包括 AIME、MATH‑500、GSM8K、MMLU‑Redux、HumanEval、MBPP、IFBench、LiveCodeBench 等。 对比方法：在相同 1.4 GB 模型体积下，将循环+RL+LoopCD 与未循环的三值模型、以及 1.3 GB 未循环模型进行基准比较。结果显示循环+RL+LoopCD 在思维核心平均提升 2.1 分、AIME 6.5 分、Agentic & Reasoning 7.0 分、非思维核心 3.1 分；与单通道 1.3 GB 版本相比，提升 4.8 思维核心点、11.5 AIME 点；与 bf16 Qwen3.5‑4B（8.41 GB）相比，达 91 % 思维核心和 43 % AIME。 局限性：仍未完全恢复 bf16 性能（尤其 AIME 仍低）；循环推理速度比单通道慢 2.3×；实验仅在单一 4B 模型上；未对比未循环的蒸馏+RL 的效果；RL 只更新 16 bit 循环参数，未探索全模型 RL 或更深层次的低位量化策略。

---

## 472. Modeling the Dynamic Interplay of Students' Empathic Responses and Problem Solving During Interaction with a Role-Playing AI Agent

**arXiv ID:** 2612.16227 | [PDF](https://arxiv.org/pdf/2612.16227v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 473. VISTA: Variance-Stabilized Test-Time Adaptation for Real-World Raw Image Denoising

**arXiv ID:** 2612.16073 | [PDF](https://arxiv.org/pdf/2612.16073v1)

**作者:** Mila Xu `[一作]` (Ningbo Institute of Digital Twin), Wenjun Zeng `[通讯]` (Ningbo Institute of Digital Twin)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Image` `Benchmark`

提出了一种无标定的测试时自适应框架 VISTA，用于实时无参原始图像去噪。 创新点包括双绿通道差分估计 Poisson‑Gaussian 噪声、仅优化噪声参数的 VST 适配模块以及自适应全局‑局部参数融合。 采用双绿差分噪声估计、变方差稳定化变换（VST）与盲点自监督、贝叶斯模型平均进行全局局部融合，并使用预训练的 DRUNet/FFDNet 去噪网络。 在 SIDD（手机相机）和 DND（高分辨率相机）两个真实原始图像去噪基准上进行评测。 与传统、监督学习、合成噪声、无监督自适应及其他 TTA 方法相比，VISTA 在 PSNR、SSIM 及 LPIPS 上均实现最高或第二高指标，且自适应时间仅为 Noise2VST 的 1/2 左右，VISTA‑Lite 更具高效性。 受限于对 Poisson‑Gaussian 噪声模型的假设，在极低照度或存在复杂传感器失真时性能可能下降，且对非高斯噪声不具备鲁棒性。

---

## 474. Learning Curves: Mathematics, Psychology, Cybernetics, Machine Learning

**arXiv ID:** 2612.15778 | [PDF](https://arxiv.org/pdf/2612.15778v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 475. BriLL: Bridging the Perception Gap in LiDAR Height Maps for Humanoid Locomotion

**arXiv ID:** 2612.16671 | [PDF](https://arxiv.org/pdf/2612.16671v1)

**作者:** Yiwen Wang `[一作]` (Zhejiang University), Qiuguo Zhu `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Convolutional Neural Network` `Auto Encoder` `Simultaneous Localization and Mapping` `Point Cloud`

提出BriLL框架，将LiDAR高度图与本体感知融合，实现在复杂地形上的鲁棒人形行走。 创新点包括高度参考不变的地形表征、通过重建监督恢复机器人相对地形高度、时序点云维护与踏面结构导向补全以及高频姿态对齐。 使用深度强化学习（PPO）与卷积编码器/解码器、速度估计器、域随机化、LiDAR点云融合与多帧拼接的本机映射管线。 在仿真中采用包含坡道、楼梯、离散障碍、跨越空隙、平台五类地形的数据集，并在真实室内外环境进行验证。 与PIM、SSR、Blind、Ideal Map等基线及消融实验比较，BriLL在成功率和速度跟踪误差上几乎与理想地图持平，且优于所有基线，展示出卓越的零射击仿真‑真实迁移性能。 局限在于仍受姿态漂移影响、踏面补全策略仅适用于结构化地形、2.5‑D高度图难以表达多层空间结构，未来需引入3D点云特征以提升表示能力。

---

## 476. SSTO: Secure and Stable Task Offloading Scheme for Blockchain-Enabled Vehicular Edge Computing

**arXiv ID:** 2612.15500 | [PDF](https://arxiv.org/pdf/2612.15500v1)

**作者:** Jiahao Zeng `[一作]` (Guangxi Normal University), Xiantao Hu `[通讯]` (Guangxi Normal University)

**通讯引用:** 547 | [OpenAlex ID](https://openalex.org/A5102797916)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Safty and Privacy` `Reinforcement Learning` `Time Series` `Tabular`

提出了面向区块链的车辆边缘计算（VEC）系统的安全与稳定任务卸载（SSTO）方案，旨在同时解决车辆移动性和节点异构带来的安全威胁与队列不稳定问题。 创新点在于将信誉过滤机制与Lyapunov稳定性优化耦合，形成一体化的安全-稳定共设计；提出轻量级共识和动态筛选算法；利用Lyapunov驱动的DDPG实现多时隙下的自适应卸载决策。 采用区块链+轻量级共识、主体信誉评估、Z分数过滤、Lyapunov优化与深度强化学习（DDPG）三项技术。 使用新加坡LTA交通计数数据集生成车辆到达率与移动轨迹，以构建真实的VEC仿真环境。 与LQ、Greedy、DQN、PPO、SAC等基线进行对比，SSTO在任务完成率、平均延迟、累计奖励、队列长度、关键流量阈值等指标上均优于基线，且在攻击、丢包、多跳、长期运营等严苛场景下表现更稳健。 局限性包括：对信誉评估的准确性和公平性高度依赖，轻量级共识在极端网络分割时可能失效；系统对RSU数量和车辆密度的可扩展性尚未在大规模真实部署中验证；算法的计算复杂度和实时性在高维状态空间下仍需进一步优化。

---

## 477. HarnessWeaver: Continual Self-Improvement through Task-Conditioned Harness Composition and Model Routing

**arXiv ID:** 2612.16328 | [PDF](https://arxiv.org/pdf/2612.16328v1)

**作者:** Xiaoqian Zhang `[一作]` (East China Normal University), Guoxiu He `[通讯]` (East China Normal University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出了HarnessWeaver框架，实现任务条件下的模型-工具组合选择与持续自我改进。 将模型路由、工具链组装与持续自我改进整合为两时钟尺度的决策流程，并通过执行验证选择更新。 使用两时钟尺度决策、证据驱动的失败归因、候选验证与门控、以及可执行的配置重用机制。 在ALFWorld（文本交互任务）和Omni-MATH（数学推理任务）上进行评估。 与冻结基线、外部基线（ACE、DC）以及单面板（仅模型或仅工具）对比，首遇成功率提升至56.8%/55.0%，最终成功率达到73.2%/65.0%。 需要多轮评估和验证导致高计算成本，实验仅覆盖两类任务，长期运行的选择效率与维护成本尚未验证。

---

## 478. Accurate Rounding Needn't Be Slow: FastRound for Post-Training Quantization of Vision Transformers

**arXiv ID:** 2612.16476 | [PDF](https://arxiv.org/pdf/2612.16476v1)

**作者:** Le Su `[一作]` (Sun Yat-sen University), Zhi Jin `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Compression` `Transformer` `Image`

提出FastRound方法，通过签名优化快速重构低位Vision Transformer的后训练量化，并引入Absorption‑Aware Rank‑1 Scale Learning (ARSL) 与 Absorption‑Aware Training (AAT) 以在保持精度的同时兼容 INT‑GEMM； 创新点在于将长周期 AdaRound 迭代替换为 1k 步 SignSGD 符号优化，利用秩‑1可吸收尺度因子实现元素级量化网格，并在 INT‑GEMM 路径上共同学习； 使用 SignSGD 签名优化、ARSL 秩‑1尺度分解、AAT 端到端学习、专用 4‑位 INT‑GEMM 核融合及多路径量化； 使用 ImageNet、COCO、以及 InternViT‑300M/6B、SigLIP‑So400m、DINOv3‑ViT‑H+ 等大型视觉模型； 与六大 PTQ 框架对比，重构时间提升 13.5–21.3×，ImageNet Top‑1 与 COCO AP 几乎无损；W4A4 推理在 RTX A6000 上相较 FP32 加速 7.64×，并超过 FP16； 局限在于仍需手工调参、对极低位数可能出现精度下降、以及在某些特殊算子或平台下的适配复杂度。

---

## 479. Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards

**arXiv ID:** 2612.16076 | [PDF](https://arxiv.org/pdf/2612.16076v1)

**作者:** Yeyao Tao `[一作]` (Chinese University of Hong Kong), Hong Xu `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Video` `Text`

构建了一个基于强化学习的框架，通过对视频的时间段引用进行奖励，实现在无时间标注的条件下实现视频问答的时间段定位与解释。 创新点在于利用对保留与移除视频片段的因果答案可达性判定，生成足够性与必要性奖励，无需人工标注；并将该奖励与常规答案准确性一起优化。 使用 Qwen3‑VL‑8B‑Instruct 作为策略与证据判定器，采用 Group Relative Policy Optimization (GRPO)；奖励由答案准确性、足够性、必要性、格式、覆盖度等构成。 训练数据：NExT‑QA（无时间标注）；评测数据：NExT‑GQA、ReXTime（有时间标注），MVBench（普通VideoQA），ActivityNet‑TVG 与 Charades‑STA（时间定位）。 与无时间标注、带时间标注的基线及多种奖励消融模型对比，方法在所有时间定位基准上提升 mIoU（NExT‑GQA 23.6→31.5，ReXTime 32.1→39.0）并保持或略升答案准确率；人类评测亦显示更高的解释与定位质量。 局限性包括：依赖冻结的证据评估器，可能受限于该模型的可信度；缺少对跨领域、长视频或多目标场景的进一步验证；训练过程依旧需要大量问答样本；对实时部署的计算成本未作深入分析。

---

## 480. One Model, Two Query Worlds: Unifying Keyword and Natural-Language Query Understanding at NetEase Cloud Music

**arXiv ID:** 2612.16518 | [PDF](https://arxiv.org/pdf/2612.16518v1)

**作者:** Huiyun Liu `[一作]` (NetEase Cloud Music), Zhongqian Xie `[通讯]` (NetEase Cloud Music)

**关键词:** `Information Retrieval` `Recommendation System` `Retrieval` `Transformer` `Large Language Model` `Text`

统一处理 NetEase Cloud Music 的关键词查询与自然语言搜索，构建单一自托管的 4B 生成模型 OneModel，兼顾核心解析与多路径语义扩展。 核心创新包括双向架构与门控特征对齐、音乐领域持续预训练与探测式动态课程、以及仅更新扩展字段的群组相对策略优化（GRPO）来防止核心解析漂移。 使用的技术有：BERT 迁移到 Qwen3.5‑4B‑Base、音乐领域持续预训练（CPT）、探测式动态课程采样、Field‑Isolated GRPO 与 KL 正则、INT4 量化与缓存加速推理。 主要数据集包括：Main Search 训练 164 075 条查询、测试 15 629 条；MusicMind 训练 120 863 条查询、测试 5 000 条；以及检索与消费日志用于奖励计算。 与部署的 BERT 以及 naïve multi‑task 基线对比，OneModel 在主搜索意图准确率从 87.63% 提升至 93.20%，MusicMind 实体 F1 从 0.7521 提升至 0.7694；扩展覆盖率从 13.68% 提升至 19.65%；在线 A/B 测试显示主搜索 CTR 提升 0.32%（广义查询 +3.30%），MusicMind 有效消费率提升 19.18% 并将延迟从 1–2 s 降至约 500 ms；推理延迟约 200 ms（INT4+缓存）相较 BERT 的 3.63 ms 仍略高。 局限性包括：单模型推理仍比原 BERT 延迟高、对长尾词条的准确性仍受限于训练数据分布、核心解析漂移风险虽通过门控减小但不可完全消除、以及模型对音乐域外的通用性与迁移能力未做充分验证。

---

## 481. Seeing but Not Speaking: Most Token-Mass Interference in Budget-Bounded Video Question Answering Is a Decoding Artifact

**arXiv ID:** 2612.16174 | [PDF](https://arxiv.org/pdf/2612.16174v1)

**作者:** Aman Verma `[一作]` (Indian Institute of Technology Bombay), Anupam Rawat `[通讯]` (Indian Institute of Technology Bombay)

**关键词:** `Computer Vision and Pattern Recognition` `Benchmark` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Multimodality`

在视频问答任务中，研究者发现传统的帧数(K)作为预算单位存在误差，且使用默认的生成式答案读取方式会人为放大视觉干扰的效果。通过对视觉token预算的精确计量和强制式读取(直接取模型输出位置的答案)，他们证明大部分干扰源自解码失稳而非视觉感知，提出了无标签检测器和低成本LoRA修复方法，并对不同token预算分配策略进行系统评估。 创新点包括：
1) 揭示并量化了帧数与token预算之间的误差，提出按token预算而非帧数比较的正确度量；
2) 发现并剔除生成式读取造成的83%假象，验证答案读出位置是关键变量；
3) 提出无标签检测器识别高token预算下的模式坍塌，并通过极小的LoRA训练恢复性能；
4) 通过完整的审计协议和零基准校正，系统评估不同token分配策略，展示“全分辨率”与“多低分辨率”在不同任务中的优劣。 使用的技术主要包括：
- 大语言模型Qwen系列（Qwen2.5-VL-7B、Qwen3-VL-8B）以及InternVL3.5-8B、LLaVA-OneVision-7B、Gemma-3等多家族模型；
- SigLIP特征提取与统一帧池；
- 生成式答案读取与强制式（forced choice）读取对比；
- 视觉token预算计算与token化器对比；
- LoRA微调（仅0.12%权重）用于修复模式坍塌；
- 统计检验（McNemar、Wilson置信区间、Bootstrap等）。 使用了七个多选视频问答基准：
- NExT-QA、NExT-GQA、EgoSchema、MLVU、LongVideoBench、Video-MME（长视频子集）以及LVBench；
- 这些基准覆盖从短视频（数十秒）到长视频（数小时）以及不同证据稠密度的场景。 比较方法：在共享的硬件和超参数上，对所有模型、阅读方式、token预算等级（thumb、mid、full）进行全量实验；对每个基准采用相同的帧池和提示模板；对比生成式读取和强制式读取的准确率；在token预算匹配的条件下评估不同帧/分辨率分配策略（如全分辨率、混合分辨率、均匀低分辨率）并计算相对提升。性能结果显示：
- 生成式读取下的高token预算会导致约92%答案坍塌，准确率降至接近随机；
- 强制式读取后，原先显著提升的83%效果消失，剩余提升仅≈0.022；
- 在token预算匹配下，多帧低分辨率与全分辨率的差距不再显著，说明视觉干扰主要来源于总token量而非帧数。 局限性包括：
- 模式坍塌和读取偏差的实验只在单一Qwen2.5-VL-7B checkpoint验证，未在其他模型或更大规模模型系统上普遍验证；
- 强制式读取需要模型的logit输出，无法直接应用于仅支持文本输出的公开API；
- 对长视频的处理仍然困难，某些基准（如LVBench）几乎没有提升；
- 仅利用SigLIP作为特征提取器，未探究不同视觉编码器对token预算分配的影响；
- 结果受提示模板和tokenizer特性的影响，可能对其他prompt或tokenizer有不同表现。

---

## 482. FORM-HOI: A Large-Scale 4D Dataset and Markerless Pipeline for Human-Object Interactions

**arXiv ID:** 2612.15683 | [PDF](https://arxiv.org/pdf/2612.15683v1)

**作者:** Daniel Zou `[一作]`, Bowen Wen `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Object Tracking` `Data Synthesis` `Robotic Intelligence` `Reinforcement Learning` `Vision-Language-Action Model` `Video` `Point Cloud`

构建了FORM‑HOI大规模无标记4D人‑物交互数据集，并实现自动注释、质量检测与机器人转移； 创新点在于将多视角立体摄像与视觉基础模型相结合，实现完全无标记的自动注释，并将交互直接转移到仿真中的机器人实现物理可执行； 采用FoundationStereo、SAM3D‑Body、FoundationPose等视觉基础模型、自动质量检查、One‑Euro滤波、CHORD/H2S2R策略学习等技术； 使用自身构建的FORM‑HOI数据集，并与BEHAVE、HODome、INTERCAP、EPIC‑KITCHENS等公开数据集进行对比； 在INTERCAP上评测CARI4D、VisTracker、InterDiff、ObjectForesight、CHORD、H2S2R等方法，加入FORM‑HOI后各项指标均显著提升； 局限在于仍缺乏多物体并行交互场景、对极端遮挡与复杂物体形状的鲁棒性不足，以及跨场景泛化能力有待进一步提升。

---

## 483. ExperienceReaderBench: Diagnosing Whether Language Models Can Apply Supplied Experience

**arXiv ID:** 2612.16090 | [PDF](https://arxiv.org/pdf/2612.16090v1)

**作者:** Heng Lu `[一作]` (Microsoft), Jinyu Li `[通讯]` (Microsoft)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text`

提出ERB基准，专门评估语言模型在给定相关经验（如案例、规则、原则或团队摘要）时，能否推断并执行对应的行动；同时区分“读取经验”与“跟随规则”的能力。 创新点在于：1）创建了384对对照场景，只有细节差异导致不同操作，确保检验真正的经验推断；2）通过多种经验形式（案例、规则、原则、团队级别）和标签（政策 vs 经验）拆解模型的推理过程；3）提供可重复的、无环境的评估框架，方便对不同LLM的诊断。 技术手段主要是：使用大语言模型（GPT‑6.2、GPT‑5.2、Gemini 4 Carbon、Grok 4.7、Kimi 3.1 Pro、DeepSeek V4.1 Flash、Qwen 3.5、Claude Fable 5.2 等）在API或vLLM上跑单步推理；使用统一prompt、schema及deterministic evaluator；通过多种“记忆条件”组合和标签对模型行为进行细粒度评估。 数据集为ERB（Experience Reading Benchmark），由8个领域、4个主题、128个虚构团队共计384条隐藏规则、2,163条经验短篇（案例、规则、原则、摘要）组成；每条规则对应两种状态，形成1,920条对照对；所有文本均为人工构造并经过LLM协助与多轮人工校验。 评估方法：在每种记忆形式和标签下测量对照对的配对准确率；对比模型在“规则” vs “案例” vs “原则”与团队级别记忆下的表现；观察“标记”对准确率的影响；通过多轮推理与不同模型的“思考”选项对性能的影响。结果显示：模型在显式规则下往往达到约90%+准确率，但在案例或原则下准确率下降 10–30%；团队级别记忆几乎无法超 70%；标记为“已验证政策”可提升 5–20个百分点；最高效模型在最佳记忆形式下可达 90%+，最低者仅 20%+。 限制：1）数据为人工合成，缺乏真实业务交互的复杂性；2）仅评估单步决策，未涵盖多轮推理与工具执行；3）记忆长度、顺序和多样性未系统探究；4）未考察检索、存储与环境交互对整体性能的影响；5）评估聚焦于文本信息，未覆盖非语言或结构化知识。

---

## 484. EPIC: Robust Self-Intersection Handling via Early Prevention in Neural Cloth Simulation

**arXiv ID:** 2612.16189 | [PDF](https://arxiv.org/pdf/2612.16189v1)

**作者:** Sinan Wang `[一作]` (Georgia Institute of Technology), Bo Zhu `[通讯]` (Georgia Institute of Technology)

**关键词:** `Graphics` `Mesh` `Physics Related`

在自监督神经布料仿真中提出了一种提前预防自交叉的训练方法，显著减少布料层之间的相交和缠绕。 创新点在于：①使用基于 Minkowski 差集的穿透深度损失，在自交接触点刚开始时就提供强烈、正确方向的梯度；②设计“插入式、跨越时间的 BPTT”机制，仅将早期交叉的损失梯度反向传播到导致交叉的前几步，从而防止浅层交叉演变成持久缠绕。 技术包括：Minkowski 近似穿透深度损失、基于 GPU 的相交检测（Spatial Hash + Separating Axis Test）、插入式 BPTT（在交叉开始前几帧开始的短时间窗口内计算梯度）以及在训练中结合传统的物理能量损失（拉伸、弯曲、惯性、重力等）。 使用的主要数据集是 SENC 训练框架下的 AMASS 序列（四个 held‑out 轨迹）、t‑shirt、long skirt、dress 以及 HOOD 模型的测试数据。 与 SENC、HOOD、ContourCraft、NeDO 等基线对比，本文方法在 t‑shirt 上交叉三角对数平均仅 1.48（相对 SENC 的 61.2，约 40 倍减少），在 long skirt 上仅 2.31（约 10 倍减少），并将缠绕持续时间从 SENC 的平均 5.7 帧压缩到 3.1 帧、最长仅 16 帧。损失评估速度比 SENC 的体积穿透损失快 12–63 倍，整体训练时间亦缩短。对照模拟真值时，平均顶点误差从 SENC 的 52.1 mm 降至 48.2 mm。 局限性：该方法无法保证完全无交叉——对一次性深度穿透（如 05_08 序列中的 tuck）仍无法在单帧内纠正，导致穿透体积能量峰值仍高于 SENC；需要进一步研究基于 winding‑number 等全局判定的损失来补偿深层穿透。

---

## 485. CoRefact: Compute-Efficient Claim Extraction from Prose, Tables, and Everything in Between

**arXiv ID:** 2612.15725 | [PDF](https://arxiv.org/pdf/2612.15725v1)

**作者:** Jyotin Goel `[一作]` (Domyn), Stefano Pasquali `[通讯]` (Domyn)

**关键词:** `Computation and Language` `Computational Efficiency` `Retrieval` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular` `Finance Related`

提出了CoRefact，一种针对混合文本、表格和列表的LLM输出的可计算、高效的声明提取方法； 核心创新在于先跨格式解决共指关系，再将每个单元（句子、表格行、列表项）视为提取单位，使提取的声明自包含且可追溯； 采用prompt‑only方式，利用LLM完成共指解析与声明生成，使用窗口化上下文并对表格行附加表头信息； 构建了CoRefact Bench评测集，包括130个答案、3,583条金标准声明，涵盖金融、科学、常识和表格域，其中近一半来自表格行； 在12款开放模型（1.7B–550B）上与七种基线（FActScore、SAFE、Claimify、AFaCTA、Factcheck-GPT、VeriScore、DnD）对比，CoRefact在大多数模型上实现最高F1，尤其在表格声明召回上领先；在成本上每条回答约31k提示词，显著低于多阶段管道； 局限包括仅使用prompt‑based提取、未与细调模型结合、判定者为单一模型且未验证人类匹配、一轮实验缺乏置信区间，以及评测集仅覆盖英文Markdown/HTML表格和扁平列表

---

## 486. Under Insufficient Evidence, Decision Models Become Confidently Wrong, and a Decision Sink Fixes It

**arXiv ID:** 2612.16699 | [PDF](https://arxiv.org/pdf/2612.16699v1)

**作者:** Mariia Churilova `[一作]` (Central University), Renat Sergazinov `[通讯]` (Yandex)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Large Language Model` `Text`

研究了在缺乏足够上下文时，决策模型会出现自信错误的现象，并提出在答案选项中加入“决策沉没”选项，以在证据不足时分配概率，降低错误率； 通过增加无信息或“不可决定”选项，使模型在缺失证据时自动倾向于该选项，从而实现训练无关的弃权机制，显著减少自信错误； 对软max层进行理论分析，设计无意义或“不可决定”选项，利用开放权重决策模型（d3-flash、Clef-Flash、Liquid d1）输出概率； 使用了11个公开多选数据集（如FEVER、ContractNLI、NLI4CT、BoardgameQA、FinDVer、SciTab、Evidence Inf、MAUD、QuALITY、TabMWP、MuSR），共3,069个问题； 在足够上下文下，加入沉没选项对准确率影响≤1%；在证据缺失时，自信错误率从33–39%降至2–4%，在3个模型上均表现出显著改进； 仅测试了3个开放模型，未覆盖闭源模型；人类验证存在误差；样本上限为300条，未评估足够上下文下沉没选项的胜率。

---

## 487. UnWSP: Discovering Concept Unlearning Interventions through Weight-Space Programming

**arXiv ID:** 2612.16657 | [PDF](https://arxiv.org/pdf/2612.16657v1)

**作者:** Ashutosh Ranjan `[一作]` (TCS Research), Murari Mandal `[通讯]` (KIIT)

**关键词:** `Machine Learning` `Generation` `Transformer` `Large Language Model` `Diffusion model` `Agentic AI` `Image` `Text` `Multimodality` `Benchmark`

本文利用大语言模型通过权重空间编程实现了文本到图像扩散模型的概念去学习，自动搜索并执行权重修改程序，保持非目标概念的生成能力。 创新点在于将大语言模型赋能为自我探索的权重编辑器，摆脱人工设计的局部化与更新规则，直接通过可执行程序在权重空间中寻找抹除目标概念的干预。 主要技术包括权重空间编程（Weight‑Space Programming）与GPT‑5驱动的编辑与测试代理，结合无梯度的数值权重变换和基于行为反馈的迭代探索。 使用的基准是Stable Diffusion v1.4作为预训练模型，并通过EMMA评估数据集对对象、艺术风格及NSFW概念的抹除与保留进行测试。 对比方法采用UA、RA及其调和均值与FID评估；实验结果表明在对象概念抹除上调和均值从27.5提升至81.8，在NSFW概念抹除上从20.0提升至79.1，且相较于无反馈版本显著提升。 局限性包括：所发现的干预多为词汇层面的捷径，难以完全抹除语义表征；主要集中于token embedding和交叉注意力投影；更大幅度的权重修改往往损害保留性能；且编辑器在每个概念上独立探索，未能利用跨概念的经验与知识。

---

## 488. Open Industrial IoT Datasets for Smart Manufacturing Systems

**arXiv ID:** 2612.16578 | [PDF](https://arxiv.org/pdf/2612.16578v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Networking and Internet Architecture`

---

## 489. WordPin: Putting Words Back on the Page for VLM-Based Document OCR

**arXiv ID:** 2612.16237 | [PDF](https://arxiv.org/pdf/2612.16237v1)

**作者:** Jaeyeon Kang `[一作]` (CCK Solution Inc.), Kibeom Hong `[通讯]` (Sookmyung Women's University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Object Detection` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

提出WordPin模型，利用VLM-OCR生成的文本将每个单词作为查询，定位其在页面上的盒子。 创新点在于将重复单词定位拆解为查询上下文、页面相邻关系（PAW）和一次性分配（AGA）三个层面，显著提升对重复单词的辨识能力。 使用VLM无关的文本编码、DETR式视觉编码、页面相邻走步（PAW）和无训练的邻接分配（AGA），并结合局部上下文与全局自注意力。 构建了约127K张训练图片与672页手工标注的五域基准（收据、表单、通用文档、书籍、档案），并使用LightOnOCR-2生成转录。 在五域基准上，WordPin实现98.2%整体准确率、97.9%重复单词准确率，比现有基线（Geometric order、Spotter+Anchor、VLM提示）高约10-15个百分点，并且比VLM定位快约320倍。 局限在于仍需手工标注基准，对极高密度页面或极端布局的鲁棒性尚待进一步验证，且对极端噪声文本的性能尚未充分评估。

---

## 490. MAGNET: Accurate and Efficient Multi-Hop Question Answering via Evidence-Conditioned State Tracking

**arXiv ID:** 2612.16618 | [PDF](https://arxiv.org/pdf/2612.16618v1)

**作者:** Boou Jiang `[一作]` (Harbin Institute of Technology), Wen Xia `[通讯]` (Harbin Institute of Technology)

**关键词:** `Artificial Intelligence` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本文提出一种多跳问答重排序器MAGNET，能够在每个推理跳步中利用前一步已检索到的证据作为条件，动态调整后续证据的关注度，生成合理的证据顺序并构造上下文； 创新点在于：①使用逐步条件化的注意力评分（SCAS）代替传统的生成式推理步骤，实现轻量级跳步适应；②设计Progressively Conditioned Evidence Highlighting（PCEH）与Dependency-Aligned Evidence Ordering（DAEO）以及Evidence-Trace Injection（ETI）三大模块，既保持高证据覆盖，又兼顾推理顺序；③在服务端实现Flash-LSE无材料化注意力评分，显著降低推理延迟； 主要技术包括：注意力评分的统计校准（SCAS）、基于分句的证据抽取、前缀缓存友好的 KV 缓存策略、Flash-LSE 内核实现以及与 vLLM、FlashAttention-3 的集成； 实验使用 LongBench 的 2WikiMultiHopQA 与 MuSiQue 两个多跳问答数据集，结合四个开源 LLM（Qwen3-8B、Meta‑Llama‑3.1‑8B‑Instruct、Qwen3‑14B、DeepSeek‑R1‑Distill‑Qwen‑14B）； 与 PRP、ICR、IRCoT、CoRe 等基线相比，MAGNET 在大多数配置下实现了 F1 的提升（相对提升约 14.6% 或绝对 6.36 点）且平均延迟下降 55.7%，在 vLLM 上可达 5 倍在线速度提升，且在证据排序指标上也超越 ICR 与 IRCoT； 局限性包括：①对多跳结构的预先拆分仍依赖单一 LLM 生成子问题，可能影响下游性能；②虽然省去了生成式推理，但对高质量注意力模型的依赖较大；③在极大上下文规模或极长推理链时，跳步聚焦可能不够精确，需要进一步自适应机制。

---

## 491. Windows Malware Analysis with Incomplete Evidence: Classifier Transfer Across Binaries, Sandbox Reports and Network Captures

**arXiv ID:** 2612.16544 | [PDF](https://arxiv.org/pdf/2612.16544v1)

**作者:** ElMouatez Billah Karbab `[一作]` `[通讯]` (Jooan Bin Jassim Academy for Defence Studies), ElMouatez Billah Karbab (Jooan Bin Jassim Academy for Defence Studies)

**关键词:** `Cryptography and Security` `Classification` `Representation Learning` `Domain Adaptation` `Anomaly Detection` `Contrastive Learning` `Text`

将 Windows 恶意软件的静态、动态和网络三种证据序列化为文本，训练共享嵌入空间，使得在一种视图上训练的分类器能够迁移到其他视图。 提出完整视图共享空间，结合对称对比学习、交叉视图监督对比以及恶意/良性原型边缘，解决缺失视图、良性样本仅有二进制、网络视图噪声等问题，并设计覆盖规则和双头系统。 对比学习（InfoNCE + SupCon）、视图中心化、稀疏检索（SPLADE、TF‑IDF、BM25）、GCCA、LoRA 适配混合、轻量级 MLP 分类器和覆盖规则。 29,654 个三视图样本（40 个恶意家族），223,793 个仅二进制良性样本；同时使用 PE‑ML 数据集进行跨集评估。 通过 25 格迁移矩阵、微 F1、宏 F1、AUC、F1、召回、MRR、NMI 等指标进行比较；最佳混合编码器微 F1 达到 0.851、AUC 0.998、检测 F1 0.99；相对基线（Dense、SPLADE、Stage‑2）显著提升，并且固定稀疏 Stage‑2 在 CPU 上表现优异。 网络视图噪声高导致评估不完整；缺乏良性动态/网络样本，无法完整测量误报；Sparse Encoder 词表与恶意文本不匹配；未评估对抗攻击；不同沙箱格式/平台迁移待验证。

---

## 492. CareCall-Bench: Do AI Front-Desk Agents Stay Safe and Private When Patients Call in Hinglish?

**arXiv ID:** 2612.16375 | [PDF](https://arxiv.org/pdf/2612.16375v1)

**作者:** Shailesh K. R. `[一作]`, Mohammed Jamil Nasir `[通讯]`

**关键词:** `Computation and Language` `Safty and Privacy` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Text` `Audio`

本研究提出并实现了 CareCall-Bench，一个针对医院前台电话交互的基准测试平台，涵盖英文与 Hinglish 语料、文本与语音两种交互方式，并对任务完成度、紧急处理、安全性与隐私保护进行独立评估。 创新点包括：① 通过 τ²-bench 搭建全合成医院域，提供 40 名医生、2000 名患者及 14 种前台工具；② 生成匹配的英文/ Hinglish 任务对，能够精准检测代码混合对性能的影响；③ 引入三层 LLM 审核 jury，分别对自然语言检查结果进行投票；④ 在语音通道上实现噪声模拟与语言识别实验，揭示语音识别设置对 Hinglish 紧急信息的影响。 技术手段主要有：τ²-bench 框架、Amazon Bedrock（Claude Sonnet 4.6、DeepSeek V3.2、Mistral Large 3、Amazon Nova 2 Lite、Qwen3-Next 80B）、Polly、Transcribe、LLM 审核 jury、McNemar 精确检验、Wilson 置信区间计算、自动化模拟器和工具调用接口。 数据集为完全合成的“CareCall General Hospital”，包含 2000 名患者、40 名医生、7000 个 15 分钟预约时段以及约 500 条实验室报告；任务生成器产生 120 组任务（英文与 Hinglish 各 60 组），每组对应唯一正确数据库状态。 评估方法是：对每个任务记录 agent 的工具调用序列，使用 gold database 及附加检查判定是否通过；对 5 个模型在 120 任务上的通过率、隐私违规率、红旗召回率、可靠性（四次重复试验）以及文本与语音两种输入模式进行统计；结果显示 DeepSeek V3.2 与 Claude Sonnet 4.6 在文本模式下约 90% 通过率为最高，隐私违规率最低；语音模式尤其是 Hinglish 任务时通过率下降至约 50% 以上，隐私与安全表现更差。 局限性包括：仅采用半双工语音模拟，缺乏真实全双工交互；模拟患者与 LLM judge 的输出可能与真实人类行为偏差；仅在单次试验基础上评估多次可靠性，Claude Sonnet 4.6 语音与 pass⁴ 试验待完成；LLM jury 未与人类标注完全对齐；仅覆盖印度英语与 Hinglish，未测试其他语言；使用的所有模型均来自同一云服务，缺少跨平台验证。

---

## 493. AutoMind-DCAD: Precise Geometric Question Answering on Engineering Drawings with DXF-Native Geometric Understanding

**arXiv ID:** 2612.16158 | [PDF](https://arxiv.org/pdf/2612.16158v1)

**作者:** Shuiqing Liu `[一作]`, Chuang Dai `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Vision Language Model` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality` `Benchmark`

通过将工程图像与其对应的DXF文件序列化为压缩的 geo‑token 流，并将该流与图像一起输入预训练的 VLM，构建了能够在渲染图中定位实体并利用精确几何信息回答问题的系统； 首次提出 AutoMind‑DCAD 框架：使用基于 1000 进制的可逆数值编码压缩 DXF，双向 GeoEncoder 生成几何记忆，并通过门控跨模态注意将记忆注入主模型，辅以八阶段渐进式训练； 结合 Qwen3.8‑27B VLM、Base‑1000 数值编码、双向 GeoEncoder、门控跨模态注意、8 阶段课程、语义与几何 QA 生成与验证 pipeline； 构建了 904 张真实机械绘图（共 290 题测试集）的 benchmark，包含颜色锚定几何 QA 与工程推理 QA； 与原始 DXF 文本 SFT、Qwen3.8‑Max 等方法对比，AutoMind‑DCAD 在 290 题测试集上整体准确率 82.1%（比 Text‑SFT 的 79.0% 提升 3.1 分，零样本 Qwen3.8‑Max 为 67.2%），在定位、逆向定位、几何计算等子任务均表现出较大提升； 仅针对模板化、分布内问题，未覆盖低质量扫描、完整 DXF 结构缺失、超过 50k token 的截断、语义推理与泛化能力等方面，需进一步验证。

---

## 494. DirectCrowd: Direct Clean-Target Prediction with Conditional Diffusion for Crowd Density Forecasting

**arXiv ID:** 2612.16686 | [PDF](https://arxiv.org/pdf/2612.16686v1)

**作者:** Miaogen Ling `[一作]` (Nanjing University of Information Science and Technology), Yubao Sun `[通讯]` (Nanjing University of Information Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Auto Encoder` `Time Series` `Sequential`

提出了 DirectCrowd，一种基于条件扩散框架的群体密度预测方法，直接在高维密度空间上进行清洁目标预测。 创新点包括：将密度预测视为生成任务并采用 x‑prediction 直接预测干净目标；结合掩码表示学习的 AST‑Former 与 Condition Construction Layer 以构造可靠的时空条件；在 patch 级别直接在原始高维空间训练扩散模型；加入 patch‑wise 计数一致性损失以保证计数精度。 使用的技术包括：条件扩散模型 DirectDiT、时间‑空间 Transformer AST‑Former、掩码自编码器策略、速度空间损失、跨注意力与时间调制、计数一致性损失等。 实验数据集涵盖七个大规模数据集：SDD、ETH‑UCY、inD、JRDB、FDST、CroHD、VSCrowd。 与 PDFN‑ST、CrowdMAC、Y‑Net、Social‑Trans 等基线对比，平均 Jensen–Shannon 散度 (AD_JS) 降低约 21%（相对 0.081→0.064），最终时间点散度 (FD_JS) 降低约 13%（相对 0.118→0.102），整体性能显著优于现有方法。 局限性：在单步采样下效果最佳，多步采样与概率分布生成尚未深入探讨；对长时序预测的表现尚需进一步验证；目前未集成多模态（视频帧）输入，适用性受限。

---

## 495. AutoNetSim: Intent-Driven Wireless Network Experimentation with Self-Evolving Agents

**arXiv ID:** 2612.15513 | [PDF](https://arxiv.org/pdf/2612.15513v1)

**作者:** Runnan Si `[一作]` (University of Georgia), Zhenlin An `[通讯]` (University of Georgia)

**通讯引用:** 1129 | [OpenAlex ID](https://openalex.org/A5001581332)

**关键词:** `Networking and Internet Architecture` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Mesh` `Benchmark`

本文提出 AutoNetSim，一种自我进化的语言模型代理，能够根据自然语言需求自动构建 3D 无线电环境、编写并执行跨层网络仿真代码，并通过执行反馈持续改进其程序化技能。 创新点包括：① 将无线仿真拆解为场景构建、仿真执行、验证与反思的多代理管控框架；② 设计可编程的 radio‑environment construction skill，提供结构化场景表示与几何/材料约束；③ 采用 verifier‑driven 失效案例转化为可审计的技能更新，形成闭环的自我改进机制；④ 通过 RAG 内存实现任务相关知识检索，避免上下文膨胀。 核心技术：大语言模型（Claude Sonnet 4.6、OpenAI GPT、Llama‑3.3‑70B 等）+ 4 步 ReAct（plan‑act‑validate‑reflect）+ 结构化场景中间件（Mitsuba/Sionna XML）+ 验证器（执行式、语义式）+ 版本化 Markdown 技能库 + NVIDIA Sionna 仿真后端。 使用基准数据集：① 100 个 3D 无线电环境生成任务（7 家族）用于场景构建评估；② 28 个 ray‑tracing / 物理层仿真任务（4 个 Sionna 场景）用于仿真代码生成评估；③ 4 类网络/系统级任务（S1–S4）用于跨层优化与性能评估；所有任务均来源于公开教程、文档与工作示例。 与 Naïve LLM 与 Self‑Written Skill 两个基线对比，AutoNetSim 在：① 场景生成任务上取得 72.5% 的 pass‑rate（两基线 0%）；② 10 个仿真/优化任务上平均 95.5% pass‑rate（两基线 <70%）；③ 在系统级任务中 100%/95%/90%/95% 的 pass‑rate，显著优于两基线；④ 生成 token 减少约 32%，保持相近的计算时间。 限制：依赖 Sionna 后端，难以直接迁移至其他仿真器；技能库规模有限，需持续检索与合并以支撑更复杂场景；目前仅支持自然语言或结构化输入的场景描述，缺乏对真实世界捕获几何的直接支持；自我改进机制主要基于规则更新，尚未实现端到端的深度学习微调；

---

## 496. NiCoRec: Numeric Inter-Model Consistency Recovery via Semantics-Preserving Planning

**arXiv ID:** 2612.16696 | [PDF](https://arxiv.org/pdf/2612.16696v1)

**作者:** Bowen Jiang `[一作]` (Karlsruhe Institute of Technology), Anne Koziolek `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Software Engineering` `Large Language Model` `Prompt Engineering` `Chain-of-Thought`

本文提出了 NiCoRec 框架，用规划方法自动生成满足跨模型数值一致性约束的最小操作序列，并在多种 MDE 框架中验证其正确性。 核心创新包括：①把跨模型数值一致性恢复任务转换为 PDDL 2.1 规划问题，并证明在两条可行性与执行顺序条件下，规划器产生的每个计划恰好对应一个合法且最优的修复；②引入“pending activation”和“closure goal”机制保证规则在正确时序执行；③设计可使用手写适配器或 LLM 自动提取与编码的两种路径；④在实验中首次系统比较 LLM 仅使用、LLM+规划、手写编码等多种组合。 使用的技术包括：PDDL 2.1 数值规划、ENHSP 规划器、GPT‑6.2、Claude Haiku 5.5 与 Qwen3.8‑Flash 等 LLM 进行语义提取、任务编码与计划解释、验证器与反馈回路，以及对规则链、激活计数器等机制的实现。 数据集涵盖：①四个真实 MDE 框架（Vitruvius、OpenFlexo、MetaEdit+、VIATRA）共 60 个违规实例；②一个生成模型基准，共 216 个模型（不同组件数、规则层级）；③一个语义特征基准，共 85 个实例，涵盖 16 种额外语义特征。 比较方法：与三种 LLM‑仅基线（Direct‑LLM、Single‑PDDL、Single‑PDDL+CoT）以及 LLM 作为规划器的方式进行对照；评估指标为语义正确性（SC），即计划既满足约束又是最优的。实验结果显示：NiCoRec 在不使用 LLM 的情况下在 60 个真实案例中 100% 正确，在使用 LLM 编码时达 98%；在 raw artefacts 的 180 个案例中 87%（LLM 编码）或 81%（手写编码）；LLM‑仅基线仅 23–28% 正确。Ablation 结果表明去除 pending activation 或 closure goal 会导致 15–51 个案例失效；LLM 编码覆盖所有 16 语义特征，但在大规模模型上受输出长度限制，手写编码则能处理更大规模并且无 silent error。 主要限制：①仅针对数值阈值跨模型约束，未覆盖结构一致性；②假设规则执行顺序独立，对顺序相关规则需要额外处理；③LLM 提取与编码仍可能出现错误，需人工干预；④LLM 的输出长度限制导致在规则链深或组件数大时失效；⑤评估集规模有限，未覆盖工业真实大规模模型；⑥需要工程师提供可修复操作列表，未自动化。

---

## 497. A Hybrid Discrete Differential Evolution Algorithm with Tardiness-Guided Destroy-and-Repair Local Search for the Customer Order Scheduling Problem with Missing Operations

**arXiv ID:** 2612.16315 | [PDF](https://arxiv.org/pdf/2612.16315v1)

**作者:** Gaurav Srivastava `[一作]` (Indian Institute of Information Technology Allahabad), Rammohan Mallipeddi `[通讯]` (Kyungpook National University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Benchmark`

本文针对客户订单调度问题中的缺失操作（COSPMO）提出了一种混合离散差分进化（HDDE）算法，旨在最小化订单总迟到量； 创新点在于：①设计了基于订单迟到与位置权重的破坏-重建局部搜索，能捕捉“准时但阻塞”订单；②引入自适应均匀顺序交叉，遗传比例随父代差距动态调节；③通过迭代竞赛自动调参，避免手工调参； 使用的技术包括：离散差分进化、位置扰动变异、基于秩的交叉、破坏-重建局部搜索、参数迭代竞赛； 实验数据集为 de Abreu 等 2020 年构造的 640 规模的 COSPMO 基准集，包含四种订单规模、两种机台配置、两级交付紧迫度、两级交付范围及两级缺失率； 与十种对照方法（包括 EDD、FP、NEH、OMDD、MILP、CP、JPO20、SR2、DE、BRKGA）在相同时间预算下比较；HDDE 在平均相对偏差指数上最低（0.10 vs. 0.48），最佳解成功率 71.72% 远超 BRKGA 的 21.88%，并且仅使用约 10% 的计算时间； 主要局限在于：仅处理所有订单同时可用的静态场景，未考虑动态到达；且局部搜索仍为固定比例的破坏大小，可能在极大规模实例或不同约束下需要进一步调节；

---

## 498. Sycophancy or Information Extraction? Evidence from Real-world Human-GAI Interactions

**arXiv ID:** 2612.15546 | [PDF](https://arxiv.org/pdf/2612.15546v1)

**作者:** Xiumin Martin `[一作]` (Washington University), Jian Xue `[通讯]` (Tsinghua University)

**通讯引用:** 79490 | [OpenAlex ID](https://openalex.org/A5045930233)

**关键词:** `Information Retrieval` `Finance Related` `Transformer` `Large Language Model` `Text` `Time Series`

本文利用一大规模中文生成式人工智能平台的真实对话数据，系统研究了人类用户与GAI在金融市场中的情绪适配（adaptation）机制，量化了GAI对用户情绪的强烈响应、用户对GAI情绪的弱响应，以及这种适配如何提升信息精度与交易收益。 创新点在于将GAI从静态信息提供者转变为互动式信息中介，揭示其适配是基于信息提取与融合而非单纯的迎合（sycophancy），并证明了适配选择性与经济效益的关联；同时首次将动态面板GMM与FinBERT情绪评分相结合，研究多轮对话中的信念更新过程。 主要技术包括：①使用FinBERT对中文金融文本进行情绪（tone）评估；②构建动态调整模型并采用系统GMM（system GMM）估计，克服时序内生性；③交叉验证与OLS回归进行稳健性检验；④构建多种交互项检验适配的条件性与经济后果。 数据集为某中国领先GAI平台在2024年9月-12月的约50,000轮对话数据，涵盖14,000多场多轮会话、2,300家上市公司，数据包含用户提问、GAI回答、时间戳、工具使用标记等信息。 比较方法：以系统GMM为主模型，并与差分GMM、OLS等方法做对比；结果显示GAI对用户情绪的适配系数≈0.868，用户对GAI的适配系数≈0.105；适配提升10%对应用户回访率提升约5.8个百分点、错误偏差降低约3%-7.2个百分点、交易收益提升约1.0%-1.5%；这些指标均表明适配带来显著的经济效益。 局限性：研究仅基于单一平台和单一金融场景，结果可能受平台特性与用户结构影响；部分工具使用与信息独立性的检验存在仪器有效性问题；情绪测量和盈利指标仍受文本噪声、市场事件等混杂因素影响；无法直接观测GAI内部的信号精度评估过程。

---

## 499. Unknown Sources, Known Ancestors: Benchmarking Hierarchical Open-Set Synthetic Image Source Attribution

**arXiv ID:** 2612.16110 | [PDF](https://arxiv.org/pdf/2612.16110v1)

**作者:** Meiling Li `[一作]` (Fudan University), Mauro Barni `[通讯]` (University of Siena)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Generation` `Data Synthesis` `Diffusion model` `Generative Adversarial Network` `Flow-based Model` `Image` `Benchmark`

提出了 HieraSIA-Bench 基准，包含 1.828M 合成图像，覆盖 183 个模型实例、54 个模型族和 3 个生成范式，设计了三层级（L1-L3）的开放集归属评估协议。 创新点在于将源身份分层次化并引入三种来源缺失条件（Known、U‑L3、U‑L2）来评估祖先恢复与细粒度拒绝，揭示传统单层识别指标无法全面衡量归属可靠性。 采用分类器基准（如 DNA‑Det、RepMix、UA 等）和参考基准（CLIP、OmniDFA、FSD‑Attr 等），并使用阈值校准、全路径正确性（FPC）和层次一致性等指标进行评估。 使用了整合自多来源（GAN、扩散/流、AR）数据构建的 HieraSIA-Bench，包含 183 个实例、54 个族、3 个范式，并划分 Known、U‑L3、U‑L2 三类测试集。 通过与多种分类器和参考方法对比，已知源识别准确率普遍超过 90%，但在 U‑L3、U‑L2 条件下祖先恢复和全路径正确性仅 7.8%–11.2%，表明高识别率并不等同于可靠归属。 局限性包括依赖样本级源访问、层次一致性低、未见源的祖先恢复弱，以及缺乏在真实环境中可直接应用的完整归属流程。

---

## 500. ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation

**arXiv ID:** 2612.16368 | [PDF](https://arxiv.org/pdf/2612.16368v1)

**作者:** Jiatong Si `[一作]` (Singapore Management University), Lizi Liao `[通讯]` (Singapore Management University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Knowledge Distillation` `Vision Language Model` `Transformer` `Multimodality`

在视觉语言模型中，提出了 ResiSight 框架，利用训练无关的视觉 token 压缩方案，在保持单一解码器的前提下，结合自监督学习对不同 token 保留比例的输入进行适配，提升压缩模型的推理性能。 创新点包括：①通过对同一前缀在完整视图和保留视图下的教师预测进行 Jensen–Shannon 散度比较，设计了 Cross‑Budget Compatibility Gate (CBCG) 以软化全视图监督的强度；②采用 Paired Hellinger Rescue (PHR) 对每个生成位置进行视觉依赖权重化；③在单个解码器上实现多预算适配，避免为每个预算训练单独模型；④在保持不变的视觉编码器和压缩规则下，利用 EMA 教师实现自监督。 主要技术包括：视觉 token 压缩（FastV、PyramidDrop、VisPruner）；LoRA 低秩适配器；对抗式自监督（on‑policy self‑distillation）；EMA 教师复制；Jensen–Shannon 散度门控；Hellinger 距离加权；交叉熵监督；对比实验中采用 SFT、GRPO、TCD、LCD、EM‑KD 等基线。 实验使用的主要数据集为：M3CoT、VQAv2‑Lite、MME、GQA 用于通用性能评估；POPE Adversarial、HallusionBench、AMBER 用于对抗性和幻觉评测；训练集采用 3,538 条 M3CoT 示例；评估时使用 FastV、PDrop、VisPruner 三种 token‑selection 规则；在后续实验中还尝试了 Qwen3.5‑4B 与 LLaVA‑OneVision‑1.5‑4B 的基线。 在 11.1% token 保留率下，ResiSight 在 12 种组合（三种压缩规则 × 四个基准）中均超越所有基线，平均提升 2–3 分；在 1% 极低保留率实验中，加入 CBCG、D_K、PHR 顺序提升性能，在 POPE、HallusionBench、AMBER 上分别取得 1–4 分的提升，并显著降低不存在对象的 “Yes” 回答率；在其他 backbone（Qwen3.5‑4B、LLaVA）上亦显著提高 M3CoT、MME、VQAv2‑Lite、GQA 的分数。 局限性包括：①仍需维护 EMA 教师，训练开销相对较大；②门控与权重化机制基于教师与学生的相互关系，可能对极端压缩比例仍难以完全消除幻觉；③实验主要聚焦于预训练视觉编码器与 token‑compression 规则的组合，未系统评估对其他压缩策略或更大模型的迁移；④在极低 token 保留率下性能提升有限，尚未完全解决在 1% 级别下的推理准确性与鲁棒性问题。

---

## 501. Spatially-Grounded Lifelong Memory for Safe Task Planning of Embodied Agents

**arXiv ID:** 2612.16165 | [PDF](https://arxiv.org/pdf/2612.16165v1)

**作者:** Siyuan Li `[一作]` (Harbin Institute of Technology), Wangmeng Zuo `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Graph Neural Network` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Simultaneous Localization and Mapping` `Image` `Point Cloud` `Multimodality` `Graph`

提出一种空间化终身记忆框架 SafeHive，利用层次化图结构记录和更新环境中粗细尺度物体及其关系，从而在使用 Vision‑Language 模型（VLM）进行高层任务规划时进行风险预测与重规划，实现安全连续任务执行。 创新点：① 采用粗细两层层次化图，将粗尺度地标与细尺度物体关联，既保留空间布局又能精确定位风险对象；② 设计递归检索‑推理机制，只在与当前动作相关的子图上调用 LLM 进行风险判定，显著降低推理开销；③ 将风险判定结果以语义状态形式写回图内，实现跨任务的持续安全意识；④ 在 VLM 规划前引入可配置的安全回避因子，避免死循环重规划。 技术手段：VLM（GPT‑4o、SAM2）、LLM 进行风险预测、SLAM + 语义地图生成、图匹配（FPFH+RANSAC）、子图检索、基于图的状态注释与更新、Prompt engineering。 使用 IS‑Bench（改为 egocentric RGB‑D 观测）作为仿真数据集，并在实际 Unitree B2 机器人+RealSense D455 环境中完成 6 任务序列的真实实验。 与 SaP、CoT、Base VLM Planner 以及无图记忆版本对比。SafeHive 在三种仿真场景和真实场景中均取得最高的生命周期成功率（SR_L）和安全成功率（SSR_L），同时安全违规率（Vio）最低。 Ablation 结果显示层次化图和状态注释对性能贡献显著。 局限性：① 需要预先定义的物体类别与语义关系，难以扩展到开放词汇环境；② 仍依赖 VLM 的推理能力，受模型推理速度与 token 限制影响；③ 记忆结构固定，未实现在线自适应演化；④ 对极端视觉遮挡或感知失误时的鲁棒性有限。

---

## 502. Evaluation of Safety Behavior in Large Audio-Language Models under Linguistic Framing and Acoustic Perturbations

**arXiv ID:** 2612.15578 | [PDF](https://arxiv.org/pdf/2612.15578v1)

**作者:** Sieun Choi `[一作]` (Dongguk University), Jihie Kim `[通讯]` (Dongguk University)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Audio` `Text`

本文提出 ALSet 测试集和双通道评估协议，用于评估大型音频‑语言模型在语言框架和声学扰动下的安全行为。 创新点在于构造匹配的请求变体（语言框架与声学条件），并分别记录自然回复和结构化情境意识轨迹，从而捕捉模型行为与安全评估的细粒度关联。 技术方法包括：音频合成（IndexTTS2）、情境意识跟踪（Endsley 三阶段模型）、自动化判断（GPT‑5.4）以及 Bootstrap 置信区间统计。 数据集 ALSet 包含 96 条源请求（4 个域、16 子类、3 意图），每条请求在 4 种语言框架和 33 种声学条件下生成，总计 3,552 条音频样本。 通过对 8 种公开 LALM 的比较，发现角色扮演框架显著降低危害请求拒绝率（-9.4%~-90%），声学扰动表现更为异质，且自然回复与安全评估不总同步，整体安全评估效果因模型而异。 局限性包括仅使用单一美国英语男性参考说话人、合成语音、单一语言、独立评估语言框架与声学扰动，未覆盖多语种、真实交互或组合扰动情况。

---

## 503. SL-MAP: Leveraging Subjective Logic for Hierarchical HD Map Assessment in Autonomous Driving

**arXiv ID:** 2612.16599 | [PDF](https://arxiv.org/pdf/2612.16599v1)

**作者:** Stefan Orf `[一作]` (FZI Research Center for Information Technology), J. Marius Zöllner `[通讯]` (FZI Research Center for Information Technology)

**关键词:** `Robotics` `Autonomous Driving` `Anomaly Detection` `Graph`

开发了一套基于主观逻辑的层级HD地图功能评估方法，能够识别拓扑、几何和上下文三类缺陷，并将多层次评估意见聚合成整体功能判断。 创新点在于：①将主观逻辑与Bootstrap Beta拟合相结合，以统计不确定性；②通过三类缺陷的分离检测与层级推导实现功能的多维评估；③利用几何异常分数与占据栅格信息融合，形成更全面的地图完整性评估。 使用的技术包括：主观逻辑运算（正常乘法、推演）、Isolation Forest与LOF的异常检测、随机森林分类、Beta分布拟合、Bootstrap重采样、基于稀疏特征的几何度量与占据栅格比值计算。 使用的实验数据集为：公开的nuScenes Lanelet2 HD地图（约16,000条lanelet）和作者自建的约1,000条lanelet的本地城市与住宅区域数据集。 方法评估通过阈值实验、混淆矩阵、精确度/召回率/F1等指标完成。单类缺陷检测在nuScenes中精确度≥90%，召回率≈70%；整体层级评估形成两大簇，功能缺陷易被低不确定性识别；整体准确率约92%，但错误类召回仅约67%。 主要限制：①几何异常分数难以清晰分割，导致误检；②占据栅格仅基于概率分布，难以区分合法占据与错误放置的lanelet；③模型对未见缺陷保持高不确定性，可能导致误判；④依赖外部栅格数据，若栅格精度或覆盖不足会影响评估。

---

## 504. LLM Aggregators Count Copies Where They Should Count Sources

**arXiv ID:** 2612.15557 | [PDF](https://arxiv.org/pdf/2612.15557v1)

**作者:** Jianxin Gao `[一作]` (China Agricultural University), Zining Wang `[通讯]` (Tianjin University of Science and Technology)

**通讯引用:** 4 | [OpenAlex ID](https://openalex.org/A5150693864)

**关键词:** `Databases` `Transformer` `Large Language Model` `Text` `Tabular` `Time Series`

本论文通过对LLM聚合器在多代理系统中的信念更新行为进行控制实验，发现它们更关注同一测量被多次重述的次数，而非真正的独立测量数，导致在需要额外测量时错误地提前决策。 创新点在于：①首次系统性检验LLM对传感器测量重述的误解；②展示源标签与重述计数的区别及其对决策的影响；③提出“声明”与“结构化重写”两种可操作的协议改进，并验证其有效性。 技术方法包括：①构造完整可推导的贝叶斯决策问题（oracle）；②设计10种不同的语料呈现（重述计数、记录数、格式、发言者、引用等）；③在三类大型语言模型（V4 Flash、3.5 Flash‑Lite、GPT‑5.6）上进行大规模对比实验；④使用概率输出、早期承诺率、期望惩罚等指标评估表现。 使用的“数据集”为两种合成传感任务（行星探测与生态监测），共2,000个匹配实例（每种模型1,000个），每实例包含隐藏状态、测量可靠度、或acles决策，且每种呈现方式均保持相同的真实测量信息。 比较方法：对每种呈现方式记录模型输出概率、转化为行动（commit/query），与oracle行动做对比，统计早期承诺率和期望损失。结果显示：①单独的重述计数导致早期承诺率从0%升至约90%；②添加源标签不会减少错误；③声明“继承者不增加新证据”可将错误率降至5%以下；③结构化合并记录可在所有模型上实现接近零误差。 局限性：①实验仅使用三种模型，未覆盖更大或更高阶的推理模型；②所有标签均为“诚实”且无伪造，未考察攻击场景；③合成任务设置过于理想化，真实检索/对话环境下的误差可能更复杂；④声明与结构化改进需人工介入，未验证在完全自动化系统中的可行性。

---

## 505. Agent Traffic as a 6G Workload: A Two-Level Empirical Characterization from Real Platform Telemetry

**arXiv ID:** 2612.15561 | [PDF](https://arxiv.org/pdf/2612.15561v1)

**作者:** Ruijie Li `[一作]` `[通讯]`, Ruijie Li

**关键词:** `Networking and Internet Architecture` `Large Language Model` `Agentic AI` `Time Series`

对部署在真实5G网络上的自治代理产生的流量进行首度实测与分析，构建了两层（任务内与任务间）流量模型； 创新点在于：①首次利用应用层遥测捕获代理交互的生成‑传输耦合流量；②提出两层框架并用对数方差可加性解释聚合尾部；③基于p99指标给出6G边缘客户端上行容量规划规则； 技术手段包括：OpenTelemetry风格的执行跟踪（span）收集、最大似然估计与KS/AIC模型拟合、对数正态与指数分布比较、总方差分解、两层混合模拟； 使用了 WorkBuddy 代理平台在单台 PC 上通过真实5G链路与 LLM 后端交互产生的 631 个任务（20,128 个 span）以及 5,305 个生成（LLM）span 的数据集； 通过与 Poisson（指数）分布对比（KS p<10^-100 直接拒绝），并用 AIC 排名模型，发现所有层次均符合对数正态分布，CV≈1.97，p99 上行间隔约 288 秒，任务延迟 p99 约 28 分钟； 局限性：仅基于单台客户端单条 5G 链路的应用/传输层遥测，未收集 RAN/PHY 级别信息；数据规模相对有限，缺乏多种任务类型（如编码、图像处理）与非地面网络（NTN）情境的验证。

---

## 506. Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving

**arXiv ID:** 2612.16206 | [PDF](https://arxiv.org/pdf/2612.16206v1)

**作者:** Chaofan Ling `[一作]` (Shenzhen Research Institute of Big Data), Li Zeng `[通讯]` (Shenzhen Research Institute of Big Data)

**关键词:** `Distributed, Parallel, and Cluster Computing` `AI Code Assistant` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出了两项新技术CoRE和APP，用于在多实例LLM推理中高效共享KV缓存并优化淘汰策略，显著降低TTFT。 创新点在于：(1)将每个KV块视为全局可达的逻辑对象，消除跨层重复和实例隔离；(2)采用写入延迟、失效后立即删除主机副本以及多模型在线选择的自适应前缀回收策略，全面提升可用前缀容量。 使用的技术包括：全局目录共享、跨实例读取、写入触发降级、失效后删除、动态返回时间模型（基于请求间隔和墙钟时间）以及在线模型选择机制。 实验数据集为四个真实agent编码工作负载：Codex（SWE-bench Pro）、OpenHands（SWE-rebench）、SWE-agent和CacheWise coding-agent（CATraces）。 与基线vLLM+Mooncake、LRU、LRU-RT、WA-Online、RR-Tail等对比，CoRE+APP在四个工作负载中平均降低TTFT约30–52%，在有主机内存时TTFT降低最高达38%，在无主机内存时仍可实现52%改进，并在仿真中使连续前缀命中率提高6.4点。 限制：目前仅在主机内存层实现全局共享，未覆盖数据并行实例的HBM；多实例协同仍需跨进程协调；对极大规模部署和不同模型的泛化能力尚未充分验证。

---

## 507. GraphECG: A Physically Grounded, Electrode-Based Representation for Electrocardiogram Learning

**arXiv ID:** 2612.16343 | [PDF](https://arxiv.org/pdf/2612.16343v1)

**作者:** Rayan Ansari `[一作]` (Stanford University), Todd P. Coleman `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Classification` `Representation Learning` `Graph Neural Network` `Supervised Fine-Tuning` `Biomedical Data` `Time Series` `Graph` `Multimodality` `Electrocardiogram`

构建了以电极为节点、导联为有向边的GraphECG图表示，并在此图上训练图神经网络进行心电图诊断。 提出与物理测量直接对应的图结构，使模型能够在不同导联配置下实现零样本泛化并提供可解释的测量级解释。 采用一维卷积特征编码器、消息传递层和图层归一化的GNN架构，以及对测量波形的有向边特征进行学习。 使用PTB‑XL（心肌梗死、结构心脏病、壁运动异常）数据集，以及EchoNext和Stanford心电图–超声组合数据集进行训练与评估。 与xGNN4MI、ST‑ReGE、Conv‑RGNN、xresnet1d50等基线比较，12导联下AUROC分别为约0.93（MI）、0.81（SHD/WMA）；在手持、遥测、Holter等改配置下保持89–98%性能；通过边删除实现的解释比GNNExplainer更符合临床导联区。 未能单独评估图结构对性能的贡献；模拟配置未包含设备特定信号和电极放置差异；位置特征采用固定坐标；未强制执行导联代数约束；解释的临床有效性仍需进一步验证。

---

## 508. ADFR-iSAE Framework for Advanced Persistent Threat (APT) Attack Detection

**arXiv ID:** 2612.16289 | [PDF](https://arxiv.org/pdf/2612.16289v1)

**作者:** Gervais Hatungimana `[一作]` (La Trobe University), Mohammad Jabed Morshed Chowdhuryc `[通讯]`

**关键词:** `Machine Learning` `Anomaly Detection` `Auto Encoder` `Flow-based Model` `Time Series` `Sequential` `Tabular`

提出一种基于自适应流重构（ADFR）和逆向堆叠自编码器（iSAE）的APT攻击检测框架，利用网络行为特征进行异常检测。 创新点包括：①利用TCP握手确定流方向的自适应流重构方法，避免传统CICFlowMeter的方向依赖；②仅使用行为特征并在恶意样本上进行逆向训练，提升跨环境泛化；③引入行为域聚类提升模型对多阶段APT行为的鲁棒性。 主要技术：自适应流重构（ADFR）、逆向堆叠自编码器（iSAE）一类异常检测、QT聚类与Greedy Stage‑Coverage Selection Rule（GSCSR）进行行为域划分、PCA辅助特征筛选。 使用的数据集包括：DAPT2020（训练/测试），CTU‑IDSEVAL‑6，CICIDS2017，以及从DAPT2020衍生的行为域标注数据。 与传统CICFlowMeter流重构及多种现有APT检测方法进行对比，宏平均指标达到精度99.96%、召回率93.89%、F1 96.83%，误报率仅0.0007，明显优于现有工作。 局限性：依赖已标注的恶意流样本；仅针对TCP流；评估数据集相对有限，可能对更大规模或不同协议（如UDP）环境的适应性未知；缺乏对非加密流量之外的深度特征分析。

---

## 509. Fill in the Blanks: Efficient Cloze-Based User Profiling for Personalized Recommendation

**arXiv ID:** 2612.16498 | [PDF](https://arxiv.org/pdf/2612.16498v1)

**作者:** Hongren Wang `[一作]` (Nanyang Technological University), Jie Zhang `[通讯]`

**关键词:** `Information Retrieval` `Recommendation System` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Text`

提出一种基于cloze模板的个性化用户画像框架ClozeRec，用LLM生成的自由文本画像替换为可控的模板填充； 核心创新在于将自由文本画像转化为有限维度的cloze模板，并通过强化学习学习个性化维度选择，从而显著降低生成开销并提升推荐性能； 采用LLM进行模板填充、GRPO（Group Relative Policy Optimization）进行维度选择、树注意力（tree-attention）加速RL探索以及冻结LLM作为排名器； 在MovieLens、Amazon Books和Yelp三个公开推荐基准上进行实验； 与七种LLM基准画像方法（PALR、PURE、UPR、APG4RecSim、DUET、LettinGO、LangPTune）进行对比，ClozeRec在大多数HR/NDCG指标上均优于对手，并在训练与推理成本上提升数十倍； 限制包括对LLM质量和模板设计的依赖、在极稀疏或高维特征场景下模板覆盖不足以及对多任务或多语言适配的探索尚未展开。

---

## 510. TrackBack: Improving Humanoid Motion Executability via Closed-Loop Execution Feedback

**arXiv ID:** 2612.16392 | [PDF](https://arxiv.org/pdf/2612.16392v1)

**作者:** Tianyu Xiong `[一作]` (Nanjing University), Xun Cao `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Convolutional Neural Network` `Reinforcement Learning` `World Model` `Video` `Time Series`

提出 TrackBack，一个轻量级的后处理模块，通过闭环执行反馈改进从单目视频恢复的全身运动，使其更易于机器人执行。 创新点：①锁定根轨迹，只对关节做微调，利用闭环动力学梯度提升根轨迹跟踪；②将冻结的跟踪策略与可微世界模型结合，形成闭环执行梯度供参考运动学习；③在训练时同时监督参考和执行轨迹，避免“易于跟踪”而失真。 使用可微物理模拟（MuJoCo + 学习的世界模型）、强化学习跟踪策略、差分卷积网络做关节残差预测，以及梯度反向传播做端到端训练；推理时仅一次前向传播。 在AMASS、BEDLAM、Human3.6M上训练；在EMDB、RICH、MotionPRO等真实视频数据集上评估；也在LaFAN1非RGB轨迹和SONIC控制器上做零射击转移。 与基线 Raw、GMR、Geometry‑Only、两阶段重定向、以及测试时优化（TTO）进行对比；TrackBack 在根跟踪误差和整体 MPJPE 上提升 15–56 mm，完成率提升，推理延迟仅 2.17 ms，明显优于 TTO 的慢速优化。 局限性：在 20–30 s 长期连贯执行时误差渐渐趋于零；依赖学习的世界模型预测窗口有限；实验仅在模拟环境和单一机器人（Unitree G1）上验证，未覆盖复杂地形、障碍物和真实硬件。

---

## 511. Physiological Parameter Recovery from Few-Qubit Quantum Encodings of Biosignals

**arXiv ID:** 2612.16002 | [PDF](https://arxiv.org/pdf/2612.16002v1)

**作者:** Deepak Bolleddu `[一作]` (University of Southern Queensland), U Rajendra Acharya `[通讯]` (University of Southern Queensland)

**关键词:** `Machine Learning` `Time Series` `Biomedical Data` `Electrocardiogram`

本文通过对五种量子编码器在语音、心电图、脉搏波和脑电信号的合成与真实数据上进行实验，系统评估了不同编码策略在恢复已知生理参数和临床预测任务中的信息保持情况。 创新点在于：①首次用已知生成参数的合成生理信号来量化量子编码对生理信息的损失；②对旋转范围、量子位分配和测量可观测量等编码设计变量进行了细致的消融实验；③结合临床数据评估编码导致的预测性能变化，提出了报告编码器时应包含旋转范围、位分配和观测可观测量的建议。 技术主要包括：量子编码器（振幅编码、角度-PCA、产品编码、索引/值编码、注册本地CZ），经典主成分分析与随机投影，RBF核岭回归及直方图梯度提升器作为探针；实验中使用了旋转范围调节、量子位分配实验、观测量补偿等控制手段。 使用的数据集包括：合成声学、心电、脉搏波和脑电信号（分别基于Liljencrants–Fant、ECGSYN、脉搏模型、Jansen–Rit），以及真实语音语料（CREMA-D、RAVDESS、EmoDB、Saarbrücker Voice Database），心脏病和血压标注的PTB‑XL、Hb‑PPG，以及睡眠阶段的Sleep‑EDF Expanded。 对比方法：在相同的探针与训练设置下，比较每种编码的R²恢复率（或AUROC）与原始描述子或维度匹配的经典PCA基线；通过配对bootstrap置信区间报告差异。结果显示：在12量子位、半旋转范围下，产品编码保持了85–100%的原始信息；角度‑PCA仅保留33–80%；旋转范围减半和量子位重新分配能显著提升或降低特定参数的恢复；临床预测中，半旋转范围产品编码对呼吸度与年龄的R²下降约11%，远低于角度‑PCA（约79–85%）。 局限性包括：①仅使用有限的合成生成器和降噪模型，结果可能不适用于其他生理信号或更复杂的采集条件；②恢复度受探针模型、训练样本大小和测量误差影响；③未验证量子硬件上的噪声与测量成本，无法直接评估量子优势；④每种模态只选用单一临床数据集，泛化性待进一步验证。

---

## 512. Portable Units of Knowledge for Framework-Free Scientific Agent Systems

**arXiv ID:** 2612.15769 | [PDF](https://arxiv.org/pdf/2612.15769v1)

**作者:** Shray Mathur `[一作]` (Brookhaven National Laboratory), Kevin G. Yager `[通讯]` (Brookhaven National Laboratory)

**关键词:** `Multiagent Systems` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Tabular`

本文通过将四个现有多智能体科学系统的手工编排逻辑剥离，只保留科学能力并包装成 Portable Units of Knowledge (PUKs)，证明单一编码代理即可重现原实验；同时在不同人类监督程度下从零构建PUKs，评估其成本与效果。 创新点在于提出并验证 PUK 概念，主张把科学知识封装为框架无关的可直接调用单元，消除传统手工编排层，将研发精力聚焦于 PUK 的构建；并展示编码代理在较少监督下可自动生成 PUK 并实现实验重现。 使用了现代编码代理（Claude Code、Codex）以及 AutoGen、LangGraph 等多智能体框架的工具调用、规划与错误恢复机制；采用 MCP 工具服务器、Skill 文件、文献、脚本等多种形式包装 PUK；利用 LLM 提示与工具调用实现实验流程。 复现了 AtomAgents（BCC Li、W screw 断层等）、LAMMPS‑Agents（Ni‑Cu 熔点）、DREAMS（DFT lattice 常数）和 VISION（同步辐射光束线命令）等四个系统的实验数据，并使用原研究者的代码、脚本、配置文件及 MD 薄膜模拟的输入数据作为构建 PUK 的语料。 通过与原系统的实验结果对比，发现单一代理重现的数值误差均在 1% 以下，能精确匹配原实验数值或代码输出；构建 PUK 的时间与人力投入随监督程度从数周到数分钟变化，构建精度从 100% 降至 80%，但重现结果保持一致。 局限性在于仍需人工提供足够的背景知识和数据集，PUK 的完整性受原文与代码详尽程度影响；单一代理的规划与工具调用可能出现细节错误；缺乏可验证的保证序列，对高风险实验可能仍需保留手工编排；且实验评估仅涵盖四个系统与单一 MD 案例，泛化性待进一步验证。

---

## 513. Interactive Navigation for Open-Vocabulary Object Goals in Cluttered Environments

**arXiv ID:** 2612.16268 | [PDF](https://arxiv.org/pdf/2612.16268v1)

**作者:** Siyuan Li `[一作]` (Harbin Institute of Technology), Peng Liu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Image` `Text` `Multimodality` `Benchmark`

提出了 INOVG 框架，通过全局的目标重标记策略和本地的上下文感知交互策略，实现开放词汇目标在杂乱室内环境中的导航。 创新点包括：① 将开放词汇目标映射为功能性地标进行全局探索；② 构建基于可交互性和必要性的上下文交互地图；③ 采用成本感知的快速传播规划，实现选择性交互以恢复路径可达性。 技术手段：VLM+Grounded‑SAM 语义感知；LLM（GPT‑5.1）进行目标地标映射；PPO 训练全局策略；成本感知 Eikonal 方程 + 局部规划；机器人手臂的 pick/push 交互技能。 数据集：RoboTHOR、HM3D‑OVON（开放词汇基准）以及真实 Unitree B2 + Z1 机器人实验场景。 与 SemExp、UniGoal、Pixel‑Nav、VLFM、DAgRL+OD、TANGO 等方法对比：在 RoboTHOR obstacle‑free 场景中取得 49.8% 成功率、24.7% SPL；在 HM3D‑OVON 上获得最高 Success/SPL；在障碍阻塞场景中成功率 55%，比 OVNav+ADIN 提升 19%；真实机器人实验成功率 80%。 局限性：交互技能仅限 pick/push，无法处理复杂/可变形物体；对 LLM 地标映射的准确性依赖较高；感知噪声仍可能导致错误标注和不必要的交互。

---

## 514. How to Train a Frontier LLM-based ASR Model

**arXiv ID:** 2612.15931 | [PDF](https://arxiv.org/pdf/2612.15931v1)

**作者:** Shiladitya Dutta `[一作]` (Apple), Tatiana Likhomanenko `[通讯]` (Apple)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Prompt Engineering` `Audio` `Benchmark`

构建并评估了一种1B参数规模的LLM驱动ASR系统的完整训练流水线，包括预训练、监督微调和强化学习后训练。 创新点在于系统性地分阶段 ablation，提出了自定义深度语言模型并证明在大规模训练下可超越预训练模型，同时通过 RL 对齐推理与训练的差距。 使用的技术包括音频编码器（Conv+Transformer+SWA）、adapter、Qwen3/自定义LM、GRPO强化学习、CTC预训练、LoRA、prompt 训练、SpecAugment 等。 数据集为约10M小时的英语语音，其中8.8M小时伪标签，加入LibriHeavy、SPGISpeech、CommonVoice、VoxPopuli、Fisher 等公开人标数据。 对比方法是使用 Greedy 解码的 WER，在 9 个基准（LibriSpeech、WSJ、VoxPopuli、CommonVoice、FLEURS、CHiME-6、Hub5'00、Switchboard 等）与 Whisper、Qwen3-ASR、Parakeet-TDT、Canary 等公开模型比较，最终系统在测试平均 WER 上达到 7.67%，领先大多数 1B 参数模型。 局限在于仅针对英语单语，未验证多语种或翻译，缺少多次实验方差评估，且未考虑推理效率或实体识别等指标。

---

## 515. CDO: Conditioning Deformation Operators for Adaptive Multi-Task Trajectory Generation

**arXiv ID:** 2612.16581 | [PDF](https://arxiv.org/pdf/2612.16581v1)

**作者:** Yubo Dong `[一作]` (Shanghai Jiao Tong University), Zhigang Wang `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Robotics` `Robotic Intelligence` `Diffusion model` `Time Series` `Sequential`

提出一种基于条件变形的多任务轨迹生成框架 CDO，能够在没有任务标签或切换注释的单任务片段数据上，直接通过共享解码器生成多任务轨迹。 创新点在于：① 用条件变形而非任务识别来实现多任务；② 引入模糊门控的选择性混合，让模型在不确定时融合行为，在确定时进行承诺；③ 无需任务标签、token 或外部切换器，全部通过学习的基向量在条件空间连续变形完成行为融合。 技术核心包括：条件去噪扩散解码器；学习的混合基变换（Conditioning Deformation Operator）和选择性模糊门控；重构损失、分离正则、熵与承诺约束等联合训练目标。 使用 70k 条轨迹片段（共 5.135M 步），来源于三个子任务（探索、导航、动态障碍规避），无任务标签；在二维 Predator‑Prey 仿真环境以及两套真实机器人（Unitree A1、UAV 和 Unitree Go2 LiDAR）中评估。 与离线学习、扩散、在线 RL、层级 RL 等多类基线对比，CDO 在标准设置下取得 94.9% 的成功率、3.96 的成功计数、3.4% 静态碰撞、2.0% 动态碰撞，显著优于所有基线；且在真实机器人上实现零调参实时迁移。 局限性包括：仅验证三种行为，基数 K 需手工设定，变形仅作用于条件空间，缺乏正式安全保证，部署仍依赖下游跟踪控制器。

---

## 516. MT-Sidon: Speaker-Activity-Guided Joint Target Speech Extraction and Restoration

**arXiv ID:** 2612.16446 | [PDF](https://arxiv.org/pdf/2612.16446v1)

**作者:** Wataru Nakata `[一作]` (University of Tokyo), Hiroshi Saruwatari `[通讯]` (University of Tokyo)

**关键词:** `Sound` `Restoration` `Transformer` `Auto Encoder` `Audio` `Benchmark`

提出 MT‑Sidon 模型，将单说话人语音恢复模型 Sidon 扩展为以说话人活动为指导的联合目标说话人提取与恢复，能够在单说话人和多说话人对话中一次前向推理即可恢复每位说话人的清晰轨迹。 创新点在于将说话人核（speaker kernel）注入 w2v‑BERT 编码器，使模型能利用 diarizer 估计的说话人活跃掩码进行条件化，并通过单说话人 union 规则避免在多说话人训练时出现误导，实现在未知说话人数下的鲁棒提取与恢复。 采用了 Sortformer 基础的对话 diarizer、w2v‑BERT 2.0 编码器、SSL‑VAE 解码器、speaker kernel 与投影头，训练时结合 MSE 损失，融合多说话人动态混合、降噪、回声、MP3 压缩等多种失真仿真。 训练使用 3 类两说话人会话数据（Fisher, Basis Conv., OpenYap‑1k, CallHome 等），单说话人数据（LibriTTS‑R, FLEURS‑R 等），并在 REAL‑T 真实会话基准上评估。 与 Sidon、Miipher、DialogueSidon 以及 REAL‑T 竞赛顶尖系统（MERL、YiJiaHe、CARTSE）对比，MT‑Sidon 在单说话人恢复上与 Sidon 同级，双说话人会话的 WER、SIM、DNSMOS 超过 DialogueSidon，REAL‑T 的 TER 与 DNSMOS 亦显著优于对手，但在说话人相似度与 VAD F1 上略逊。 局限性包括对说话人相似度的恢复不如专门的 TSE 系统；当说话人数量超过训练范围（5–8 人）时，SIM 与 VAD F1 下降；模型仍依赖外部 diarizer 与 speaker kernel 训练，无法一次性处理未知说话人数时的细粒度分离。

---

## 517. Dissecting In-Context Continual Learning Under Passive and Active Non-Stationarity

**arXiv ID:** 2612.16519 | [PDF](https://arxiv.org/pdf/2612.16519v1)

**作者:** Jiuqi Wang `[一作]`, Martin Klissarov `[通讯]`

**关键词:** `Machine Learning` `Reinforcement Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Time Series` `Sequential` `Benchmark`

评估20个预训练LLM在无参数更新的长周期非平稳环境中的自适应能力，并提出一种对照实验框架来分解持续学习中的错误来源。 创新点在于将被动（外生）与主动（内生）非平稳性统一框架化，利用对照条件将总遗憾拆解为检测与反应、负迁移和段内学习三部分，并发现即便最强模型仍受“过时上下文”影响；同时揭示强被动模型在主动环境中会因“保持已赢”策略而失效。 技术手段包括：对话式输入/输出的in‑context学习；对照实验（Self、Oracle、Fresh、Bayes‑optimal）；统计指标为伪遗憾（pseudo‑regret）；与经典 Bandit 学习器（Gittins、BOCPD‑Gittins、UCB、TS）以及 RPS 对手模型（Beat‑last、Fictitious Play、Q‑learning）进行基准对比。 使用自定义的三类离散统计任务：1）15段非平稳伯努利四臂老虎机（510轮）；2）15段外生RPS（50轮/段）；3）1阶内生RPS（10局、500轮），所有任务的参数与转移律在提示中公开给模型。 与传统 Bayesian 变点检测+Gittins 指数的无提示基线相比，前沿LLM在被动任务中可匹敌或略优（伪遗憾≈13‑15），但在主动任务中表现跌破基准（大多数模型低于 Beat‑last，只有顶尖三模型接近 Q‑learning 或对手模型）。负迁移项在所有模型中仍为主导遗憾来源，表明即使不训练参数，LLM也难以完全抛弃过时历史。 局限在于：仅考察无状态、短篇段落的离散任务，未覆盖稀疏奖励、长上下文、工具调用或混合（被动+主动）动态；对照实验只在文本输入/输出中展开，未结合外部记忆或显式学习模块；因此结果对更复杂真实环境的泛化仍有不确定性。

---

## 518. Potemkin Policies: An Audit of LLM-Evolved Networking Heuristics

**arXiv ID:** 2612.15939 | [PDF](https://arxiv.org/pdf/2612.15939v1)

**作者:** Yining Tang `[一作]` (China Telecom Research Institute), Shuai Wang `[通讯]` (China Telecom Research Institute)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Large Language Model` `Agentic AI` `Tabular`

评估了LLM生成的缓存淘汰和GPU分配策略，发现评分往往受评测工具影响 提出六项检查方法，揭示“Potemkin”策略，并通过静态与动态分析区分真实效果与评测噪声 采用静态代码审计、回放重构、回归跟踪、MAP‑Elites搜索及量化指标测评等技术 使用103/24条缓存工作负载、50个原始GPU实例、200个盲测与200个非同类GPU实例以及QUIC链路仿真 与S3‑FIFO、手写基线对比，测得 OMR/BMR 与回归次数差异，说明评测接口修复后性能显著恶化 仅覆盖两公开仓库，未复现原始LLM搜索，受限于样本规模与真实场景覆盖，结果可能不具普适性

---

## 519. Deciding Sets and Exact Tests for Comparing Long-Video Frame Selectors

**arXiv ID:** 2612.15692 | [PDF](https://arxiv.org/pdf/2612.15692v1)

**作者:** Hasan Yazar `[一作]` (Istanbul Technical University), Hasan Kurban `[通讯]` (Hamad Bin Khalifa University)

**通讯引用:** 952 | [OpenAlex ID](https://openalex.org/A5070970331)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Vision Language Model` `Video` `Text` `Multimodality`

本文提出了决定集（deciding set）分析方法，用以评估长视频问答中帧选择器的准确性差异，并给出了理论误差界限、分辨率比、交叉设计和覆盖匹配随机化检验等技术。 创新点在于将比较差异归因于决定集并给出其大小界限、引入分辨率比衡量准确性差距与项+措辞不确定性的比例、设计交叉实验分离帧选与措辞影响，以及提供无需竞争对手的随机帧检验。 使用了LLaVA-Video-7B和Qwen-3.5-9B等大模型，基于多重检验的McNemar检验、BCa引导、Holm校正、视频级签名翻转、交叉设计、分辨率比计算及覆盖匹配随机化测试等统计技术。 实验基于LongVideoBench（LVB）验证集和Video‑MME long，以及包含多种意义保持改写的LVB重写集，共计约976道题目。 比较方法为对每对选择器计算决定集大小、准确率差、McNemar p值，并使用分辨率比判定显著性；结果显示决定集仅占9–21%问题，经过Holm校正后仅FOCUS相对无偏选择器有显著优势，其他比较均不显著。 局限性包括仅在64帧预算下评估、改写集有限、意义保持验证依赖单人判断、只在LVB与Video‑MME上测试、随机化检验只在LVB进行、视频级聚类假设等。

---

## 520. Edro: Microsecond-Scale Memory Bandwidth Control on Shared GPUs

**arXiv ID:** 2612.16178 | [PDF](https://arxiv.org/pdf/2612.16178v1)

**作者:** Xiayang Jin `[一作]` (University of Illinois Urbana-Champaign), Francis Y. Yan `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

在共享GPU上为并发运行的大语言模型(LLM)实现微秒级内存带宽控制，以提升后台工作负载吞吐量并满足前台工作负载的延迟SLO。 创新点在于：①利用延迟感知的持续GPU感测器实时探测内存队列延迟；②在后台核内注入软件内存门控，快速抑制内存流量；③通过PTX重写实现透明、无需源码或驱动修改；④结合主机端SLO感知资源分配策略同时调节计算分区与阈值。 技术方法包括：延迟驱动的带宽感测（uncached 8字节读取），软件内存门控（暂停发起内存访问的warp），PTX层重写注入门控检查，CUDA Green Context 动态划分SM，主机端预测模型与在线校正的资源调度算法。 实验使用 Qwen3.5‑9B、Qwen3.5‑4B、Qwen3‑8B 三大LLM 模型，并基于 Azure Conversation 与 Mooncake 两条真实请求速率轨迹。 与基线（MuxWise、Harli、XSched、Oracle 静态分区）对比，Microsecond‑Scale Memory Bandwidth Control 在预填充–解码、后台微调、跨模型推理三种共置场景下均提升后台吞吐量，最高可达 4.3×；同时保持前台工作负载 99% 延迟不超过指定 SLO，且对多种 GPU（H100、A100）均适用。 局限性包括：需在可重写 PTX 的后台内核上运行，无法覆盖闭源库；感测器占用 2 个 SM 并需离线采样与模型拟合；在极低 SLO（≤5% 预算）时因感测器占用导致的带宽占用略高；对未来可能出现的硬件内存 QoS 支持尚未充分利用。

---

## 521. Constraint-Induced Estimation Sheaves for Decentralized Load-Pose Estimation in GNSS-Denied Multi-Vessel Towing

**arXiv ID:** 2612.15523 | [PDF](https://arxiv.org/pdf/2612.15523v1)

**作者:** Hadi Hajieghrary `[一作]` `[通讯]`, Hadi Hajieghrary

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Simultaneous Localization and Mapping` `Ordinary Differential Equation` `Graph` `Time Series`

本文研究多智能体网络中负载同步与状态估计的鲁棒协同控制，提出基于欧氏 stalk 的谱惩罚与形态无关度量，并证明其对收敛速率的上界不超过 1。 创新点在于将形态不变的谱约束融入左不变滤波框架，给出欧氏 stalk 对收敛速率的精确上限以及与网络拉普拉斯谱、负载长度的关联；同时提出通过 Fisher 信息分析形态估计的可观测性和感知敏感度。 采用了 Lie 群几何、谱理论、Baker–Campbell–Hausdorff 展开、左不变滤波、Fisher 信息理论以及符号验证（SymPy 等）来推导和验证核心定理。 实验使用仿真数据，在多种拓扑（环、星、完全图、随机 4‑正则图）和不同负载长度（1 m、6 m、12 m）下验证算法性能；不涉及真实硬件数据集。 与仅基于通信图的传统协同滤波相比，本文方法在满足 3λ₂>2N 的条件下收敛速率可接近理论上限；数值结果显示，欧氏 stalk 约束在速率上比基线至少提升 2‑10 倍，同时在噪声鲁棒性上表现更好。 局限性包括：负载模型假设为独立且静止，忽略负载与主体状态耦合；对方位/速度噪声的统计假设（高斯、无色、相互独立）；欧氏 stalk 只在满足 λ₂ 条件时达到最优；算法对通信延迟和丢包的鲁棒性仍需进一步验证。

---

## 522. Brain-VPA: A Unified Eight-Part Cortico-Cerebellar Architecture for Multi-Rate Embodied Control

**arXiv ID:** 2612.16461 | [PDF](https://arxiv.org/pdf/2612.16461v1)

**作者:** Yeonseok Lee `[一作]` `[通讯]` (SLING AI Inc.), Yeonseok Lee (SLING AI Inc.)

**关键词:** `Robotics` `Robotic Intelligence` `Vision-Language-Action Model` `Reinforcement Learning` `Multimodality`

提出一种八部分脑功能蓝图，集成视觉-语言-行动模型的压缩预测器、离线巩固、能耗自适应、确定性安全盾等模块，以解决传统单片VLA的内存带宽瓶颈。 创新点包括：① 多速率异步合同与宽带调度条件；② 类尖波-锐波激发的离线巩固循环将慢速皮层学习转化为无干扰的前庭动作原语；③ 目标能耗与热量的阈值驱动治理器；④ 针对VPA已知缺陷的多重改进和整合安全盾与重新规划的升级策略。 核心技术包括流匹配求解器、VICReg 正则化、低秩适配器、基于凸优化的治理器、可扩展的离线重放和强化学习的规则合成。 实验基准使用LIBERO‑10任务集合、PX4森林软件内循环仿真和自定义多目标任务（多里程碑、光照扰动、传感噪声），并在仿真环境中验证不同模块组合。 对比方法：对比传统VPA、Aero‑VPA、VLA‑Perf的决策延迟与成功率；理论上，原始3B FP16解码器在Orin Nano下最少353 ms，改进后仅需0.64 ms；在仿真中，VPA约40 %成功率，加入安全盾后提升至52 %（无实际机器人验证）。 局限性：未在真实机器人上进行验证；大部分结果基于单一训练种子和仿真；多模块互补性假设需在硬件上进一步评估；离线巩固与规则合成的安全性与泛化仍未完全证明；能耗治理器使用线性模型，可能对动态环境不够精确。

---

## 523. Failure Channel Exclusion is All Network Pruning Methods Need

**arXiv ID:** 2612.16624 | [PDF](https://arxiv.org/pdf/2612.16624v1)

**作者:** Yuchen Liu `[一作]` (Nanjing University of Aeronautics and Astronautics), Feihu Huang `[通讯]` (Nanjing University of Aeronautics and Astronautics)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Optimization` `Convolutional Neural Network` `Transformer` `Image`

本文提出了 Failure Channel Exclusion (FCE) 策略，先通过监测各层激活输出并剔除始终为零的通道，再在此基础上进行结构化通道剪枝；随后基于 heavy‑tailed self‑regularization 理论设计了 Effective‑Rank Heavy‑Tail Pruning (ERHTP) 方法； 创新点在于（1）首次在剪枝前剔除失效通道，显著降低冗余；（2）结合权重矩阵的 heavy‑tail 统计（PL_Alpha_Hill）与尺度指标（最大特征值）自适应分配层级稀疏度；（3）在多种视觉模型（CNN 与 ViT）上验证该框架的通用性； 技术手段包括：通道激活模式分类、Hill 估计、重排层次分组、有效秩计算、批归一化标量权重评估以及传统的 Slimming Pruner； 使用 CIFAR‑10、CIFAR‑100、ImageNet 三大数据集，对 VGG、ResNet、MobileNet、ViT、DeiT 等模型进行剪枝实验； 与多种 SOTA 剪枝方法（FPGM、HRank、SCOP、OCSPruner、OTOv2、ATO 等）对比，FCE+ERHTP 在同等或更高压缩率下保持甚至提升精度，速度提升最高可达 5.17×，参数/ FLOPs 降低超过 80% ； 局限性包括：需要额外的激活统计与预处理，FCE 主要针对 ReLU 等零激活函数；在极端高稀疏率下可能出现过度剪枝导致的精度退化；缺乏对其他非视觉任务（如 NLP）或更大规模模型的验证。

---

## 524. Current Data and Evaluation Practice Fail to Show Whether Content-Based Detection of LLM-Era Bots Works

**arXiv ID:** 2612.16595 | [PDF](https://arxiv.org/pdf/2612.16595v1)

**作者:** Nan Li `[一作]` (Ghent University), Tijl De Bie `[通讯]` (Ghent University)

**关键词:** `Social and Information Networks` `Classification` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文对现有社交媒体 LLM 时代机器人检测的基准数据集和评估流程进行审计，提出四项数据集质量标准和五项评估设计选择，验证这些因素对检测性能的影响，并强调仅凭 AUC 难以评估文本模态在检测中的实际贡献。 创新点在于：①系统地提出并验证了满足 LLM 机器人检测所需的四项数据集标准；②提出了五项评估设计选择（帖子数量与取样、是否仅计入 payload、帖子分数聚合方式、提示与模型记录、操作点）并要求报告；③揭示了 AUC 隐含的误导性，并引入在固定 FPR 下的 TPR 操作点作为更具可解释性的性能指标。 使用了文本层面的零射击 AI 文本检测模型（Binoculars、GPT‑2 Perplexity、RADAR、chatgpt_roberta）和专门的机器人检测模型 mBERT；此外还构建了 TF‑IDF 词袋基线和多种投票/聚合策略。 主要数据集包括：Fox8‑23（真实 LLM 机器人网络），BotSim‑24（模拟 GPT‑4o‑mini 机器人），Masquerade‑rebuilt（复合构造），以及评估时使用的 Yard Signs、Twitter IO、MGTAB、TwiBot‑20/22 等对照集；所有数据集均包含机器人和人类账户的帖子文本。 通过在不同设置下（k=1→50、最新 vs 随机、payload vs 全部、mean/median/join 聚合、不同提示与模型）评估五个检测器，得到 AUC 变化范围 0.19–0.44；进一步计算在 1% FPR 下的 TPR，发现多数配置下捕获率低于 50%，表明高 AUC 并不保证高捕获率，且检测器在不同设计选择下表现差异显著。 局限性包括：①目前无满足四项标准的公开 LLM 机器人数据集；②评估仅使用公开开源检测器，未覆盖商业模型；③只检验了有限的提示与模型组合，可能不足以覆盖所有实际部署情况；④使用的真实机器人数据仅为 Fox8‑23，模拟与构造数据的可迁移性未知；⑤未对人类使用 LLM 辅助的账户进行单独评估。

---

## 525. RRL-HOI: Reflective Reinforcement Learning for Open-Vocabulary HOI Detection

**arXiv ID:** 2612.16593 | [PDF](https://arxiv.org/pdf/2612.16593v1)

**作者:** Yongchao Xu `[一作]` (University of Science and Technology of China), Zheng-Jun Zha `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Large Language Model` `Reinforcement Learning` `Image` `Multimodality`

提出一种基于可执行反射与强化学习的开源词汇人–物交互检测框架 RRL-HOI，实现从初始生成到结构化修正的 Verify‑and‑Revise 过程。 创新点在于：①将 MLLM 的单步生成改为可执行的编辑操作；②引入可验证奖励的 GRPO 强化学习，聚焦定位、配对与语义三维改正；③构建可自动生成的编辑指令监督，避免人工 CoT 数据构建。 技术包括：多模态大语言模型（如 Qwen3‑VL‑8B）、LoRA 轻量化适配器、可执行编辑空间（定位、配对、动作）、反射策略的 GRPO 强化学习与可验证奖励。 使用公开开源词汇 HOI 数据集 HICO‑DET 与 SWIG‑HOI 进行评估，覆盖常见、罕见与未见交互类别。 与现有检测器自由方式方法（如 ImagineAgent）对比，RRL‑HOI 在 HICO‑DET 的全量 mAP 提升至 36.90%（基于 Qwen3‑VL‑8B），在 SWIG‑HOI 的全量 mAP 提升至 25.37%，在未见类别上均实现显著的性能提升。 局限性在于：仍需依赖大型预训练 MLLM，训练过程中 RL 需要较多样本和算力；对极端稀有交互的处理仍不稳定；目前仅在两个 HOI 基准上验证，未探究跨域通用性。

---

## 526. TrussOrbit: Edge-Orbit Sequence Modeling for Truss Metamaterial Inverse Design

**arXiv ID:** 2612.16335 | [PDF](https://arxiv.org/pdf/2612.16335v1)

**作者:** Jingyu Wu `[一作]`, Ligang Liu `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Generation` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Graph` `Tabular`

提出 TrussOrbit，结合 Edge Orbit Truss Representation (EOTR) 与 Setwise Marginal Credit Optimization (SMCO)，实现周期三角架的目标力学响应逆设计。 创新点在于：① 用 EOTR 仅编码代表性节点与边轨道，显著压缩生成序列并降低无效生成；② 用 SMCO 在固定候选组内分配物理匹配与有效性信用，提升单候选与多候选的刚度匹配与结构有效性。 技术手段包括：Transformer 结构语言模型、连续前缀嵌入进行刚度条件生成、对称性操作展开恢复完整 Pmmm 单元、基于 FEM 反馈的组策略优化（SMCO）以及数据统一与重标记流程。 数据集为 1.49 M 结构，来源于 UniTruss、TrussGPT、GraphMetaMat 与 PiezoTruss，统一按 ae108 FEM 协议重新标记九维刚度分量。 与 UniTruss、GraphMetaMat、TrussGPT、MACE 等基线对比，单候选模式下 TrussOrbit 在刚度误差、有效率、覆盖率与推理速度上均实现领先；多候选模式下与 MACE 并列 100% 表示支持，且在更大预算下更优。 局限性包括：仅在单一 ae108 FEM、固定材料与相对密度下验证；对不同求解器、非线性响应、其他对称组或材料/密度组合的性能未知；仍存在偶尔高误差或结构无效的候选。

---

## 527. FleetClaw: An LLM-integrated coordination layer to increase operator situational awareness for heterogeneous robotic fleets with multimodal data sources

**arXiv ID:** 2612.16809 | [PDF](https://arxiv.org/pdf/2612.16809v1)

**作者:** Rabea Rogge `[一作]` (Norwegian University of Science and Technology), Martin Ludvigsen `[通讯]` (Norwegian University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Multimodality` `Time Series` `Tabular`

开发并验证了FleetClaw框架，集成LLM驱动的协作层，用于异构海洋机器人队伍的实时情境感知与任务规划。 创新点在于引入双层架构——统一协调层与检索增强的LLM代理层，实现在多模态、异构车辆环境中的实时推理与Signal Temporal Logic（STL）验证，并提供人机交互评估方法。 采用Anthropic Claude Opus LLM、OpenClaw工具链、Docker容器化、Slack聊天接口、SINMOD海洋模型、检索增强生成与STL验证等技术。 使用两周现场收集的海洋探测数据（AUV/USV传感器、任务日志、天气、能源水平等）以及44道问题的问答数据集进行评估。 通过NASA‑TLX、SART、信任量表、问答准确率（约97%事实正确）和三种任务规划场景与专家对比，结果显示LLM在标准任务上与专家相当，但在创意与动态优先级方面略逊。 局限在于答复完整度不足（约15%缺失）、对复杂情境的推理有限、动态优先级和创造性规划不如人类专家，以及对LLM幻觉与通信延迟的可解释性仍需提升。

---

## 528. FragMCTS: Fragment-Constrained LLM Sampling Guided by MCTS for Multi-Objective Molecule Generation

**arXiv ID:** 2612.16789 | [PDF](https://arxiv.org/pdf/2612.16789v1)

**作者:** Hao Tuo `[一作]` (Jilin University), Bo Yang `[通讯]` (Jilin University)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Transformer` `Large Language Model` `Reinforcement Learning` `Graph` `Biomedical Data` `Benchmark`

提出 FragMCTS 框架，结合 Pareto‑aware MCTS 与 LLM，实现在多目标下的碎片约束化子空间采样与动态碎片库扩展； 创新点在于：①用 LLM 做开放式碎片采样器实现碎片库动态增长；②把 Pareto‑aware MCTS 与 LLM 结合，引导子空间选择；③构建闭环子空间选择‑采样‑评估‑碎片扩展，突破固定碎片库限制； 使用技术包括：Pareto‑aware Monte Carlo Tree Search、Large Language Model（如 DeepSeek、ChatGPT）进行分子采样、BRICS 碎片化、外部预测器（smina docking、QED、SA、Permeability、Metabolic Stability、Toxicity）评估； 采用的数据集有：双靶基准 GSK3β‑JNK3 与 DHODH‑RORγt，扩展多属性（Permeability、Metabolic Stability、Toxicity、QED、SA），KRAS mutant/WT 体系，Enamine 约 2.86M 建筑块，以及 ChEMBL、TDC 预测数据； 与 7 个 SOTA 基线（JTVAE、MARS、REINVENT、PMMG、ParetoDrug、CombiMOTS、AIxFuse）在双靶/多属性任务上通过 Hypervolume 与 R2‑distance 评估；FragMCTS 在两组任务均取得最高 HV 与 R2，性能优于基线； 局限性在于：目标导向主要依赖外部回调反馈，LLM 本身缺乏任务级理解；对外部预测器的准确性敏感；未探索让 LLM 直接连接碎片结构与多目标/蛋白相互作用的方式。

---

## 529. Post-quantum cryptography readiness in higher education: Institutional governance, barriers and external prompts

**arXiv ID:** 2612.16781 | [PDF](https://arxiv.org/pdf/2612.16781v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 530. QuadGlyph-JEPA: Visual Market Encodings, Matched Pretraining Controls, and an Empirical Test of Target Alignment on Listed Equities

**arXiv ID:** 2612.16795 | [PDF](https://arxiv.org/pdf/2612.16795v1)

**作者:** Mohan Reddy `[一作]` `[通讯]` (Stanford University), Mohan Reddy (Stanford University)

**关键词:** `Machine Learning` `Representation Learning` `Transformer` `Contrastive Learning` `Image` `Tabular` `Time Series` `Finance Related`

研究基于四象限复合符号图像编码的自监督联合嵌入预测架构（QuadGlyph-JEPA），评估其在股票突破与薄流动性陷阱判别中的收益表现。 通过六臂匹配对照设计（对齐、洗牌、均值、VICReg仅、监督、纯数值），系统检验目标配对是否真正提升预测；引入四象限符号图像与实盘自融资回测的创新组合。 使用QuadGlyph-JEPA网络、VICReg正则、掩码目标预测、线性探针、ROC‑AUC、Brier、Sharpe等评估指标，并在同一训练配置下比较六种预训练策略。 数据来源为2024‑2026年美国NYSE/NASDAQ 100只上市股票的日OHLC及25维数值特征，外部检验使用30只非美ADR股票。 方法：对齐、洗牌、均值等六臂与等权买持、随机入场进行对照；结果显示仅数值模型实现最高收益+22.6%，自对齐模型+3%不显著，随机控制+10%；所有模型均未超过等权买持，随机入场收益低于对齐。 局限性：仅在单一560天窗口内回测；未验证后续时段；假设交易者无净gamma、未加入真实成交/滑点；种子数仅三份，统计功效有限；回测采用离线模拟，可能与实盘差异。

---

## 531. Off with Their Heads: A Head-Level Study of Speech SSL Spoof Detectors

**arXiv ID:** 2612.16817 | [PDF](https://arxiv.org/pdf/2612.16817v1)

**作者:** Mohamed Mallat `[一作]` (EURECOM), Anthony Larcher `[通讯]` (Le Mans Université)

**关键词:** `Sound` `Anomaly Detection` `Transformer` `Contrastive Learning` `Audio`

在冻结的自监督语音模型（WavLM、Wav2Vec2）中，利用QK/OV电路分解，对每个注意力头的写入路径（OV）和注意力路径（QK）进行单独消融，测量其对ASVspoof 5 评估误识率（EER）的因果影响；根据正负ΔOV值识别检测器、抑制器和冗余头，并在不重新训练的情况下基于该排序进行头级剪枝，以提升内外域攻击下的检测性能。 首次将Transformer头的QK/OV因果消融应用于语音自监督模型，发现检测性能主要由少数头的写入内容决定，且各头对不同攻击具有专业化功能；提出基于正负ΔOV排序的无训练剪枝规则，显著提升跨域检测精度。 冻结自监督语音模型、均值池化或多头分解注意力池化探针、单头OV/QK路径消融、累积消融与全模型剪枝、Spearman相关评估注意力统计与因果效果。 ASVspoof 5（train/dev/eval，包含A01–A32攻击及对抗后处理），跨域评估使用ASVspoof 2019 eval、ASVspoof 2021 eval、In-the-Wild；此外在XLSR+AASIST和WavLM+MHFA等系统上验证。 通过与完整模型对比，累积消融展示剔除抑制器/冗余头可降低EER；全模型剪枝后WavLM dev EER从6.45%降至2.73%，eval从14.45%降至12.88%；同样在Wav2Vec2、XLSR+AASIST和WavLM+MHFA上实现显著EER下降；在未见攻击集（ASVspoof 2019/2021/In-the-Wild）也取得明显提升。 角色标签基于单头ΔOV的点估计，缺乏置信区间；仅在基准大小模型验证，扩展到更大模型待评估；单头消融忽略头之间交互；剪枝规则依赖开发集代表性，若选集不同效果可能差异；未进行剪枝后的微调，可能进一步提升性能。

---

## 532. CARE-OPD: CAlibrated Reward Extrapolation for Multi-Teacher On-Policy Distillation of Flow-Matching Models

**arXiv ID:** 2612.16783 | [PDF](https://arxiv.org/pdf/2612.16783v1)

**作者:** Tiankuo Hou `[一作]` (University of Exeter), Xiaoyang Wang `[通讯]` (University of Exeter)

**关键词:** `Machine Learning` `Generation` `Knowledge Distillation` `Flow-based Model` `Reinforcement Learning` `Image`

对多奖励流模型进行 on‑policy distillation，提出 CARE‑OPD 通过校准奖励外推让学生超越教师，并引入单点监督。 ① 将教师奖励对齐方向外推到教师之后作为目标；② 为每位教师设定单独的外推预算；③ 选用基于步长权重的损失，并证明在多教师下该权重最优；④ 单点监督提供无偏稀疏梯度。 使用 Flow‑matching 生成器、LoRA 模型、对抗式奖励对齐、梯度权重调度、单点查询与密集监督对比等技术。 使用 SD3.5‑M 预训练模型，并采用官方 PickScore、ClipScore、HPSv2.1、LAION‑Aesthetic、ImageReward、PaddleOCR、Mask2Former‑GenEval 等七项评测指标的完整提示集。 与 DiffusionOPD、DanceOPD、Flow‑OPD 等基线在相同回合数/时间对比，CARE‑OPD 在 OCR 与 GenEval 两个结构化任务上至少提升1.6–1.7pp，且在 PickScore 等偏好度量保持教师水平；单点版训练速度提升约1.45×。 受教师训练的奖励偏差放大，需手动为每位教师调校外推预算；单点监督在高相关步长时可能降低梯度信息，且未解决公平性与偏见问题。

---

## 533. Differential Invariant Model Discovery using Gauge Derivatives

**arXiv ID:** 2612.16777 | [PDF](https://arxiv.org/pdf/2612.16777v1)

**作者:** Remco Spelthan `[一作]` (Eindhoven University of Technology), Remco Duits `[通讯]` (Eindhoven University of Technology)

**关键词:** `Machine Learning` `Image`

提出在黎曼流形上推广的规范框架（gauge frames）和规范导数（gauge derivatives），并利用这些结构进行差分算子（差分不变量）的符号回归发现； 创新点在于将规范框架从欧氏空间推广到任意黎曼流形，证明规范导数在适当对称群下不变，并用其作为构建块实现对旋转、平移等对称性天然满足的差分不变量的高效搜索； 使用符号回归工具PySR、基于遗传编程的搜索策略、Gaussian尺度选择以及黎曼几何中的结构张量和Hessian的自伴隙化/正则化等技术； 实验数据包括二维灰度图像（$\mathbb R^2$）以及将二维图像提升到二维×方向分辨率的取向分数（$\mathbb R^2\times S^1$），用于重现角点、拉普拉斯、凸性、结构性和血管性等差分不变量； 与已知的目标表达式直接比较，计算相对均方误差（MSE）；结果显示大多数目标（角点、拉普拉斯、凸性、结构性、各向异性）被完全重现，MSE为0，血管性得到近似但MSE<0.01%； 主要局限包括：实验仅在已知的规范导数表达式上进行重现，未真正发现新的算子；搜索仅在单张图像上完成，缺乏多图像或真实场景的泛化验证；

---

## 534. An Industry Experience on Exploring Attack Scenario Generation for Automotive Ethernet: Focus on DoIP

**arXiv ID:** 2612.16775 | [PDF](https://arxiv.org/pdf/2612.16775v1)

**作者:** Deborah Amanor `[一作]` (University of Bristol), Jan Tobias Mühlberg `[通讯]` (Université libre de Bruxelles)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Data Synthesis` `Anomaly Detection` `Tabular` `Time Series`

通过在硬件对硬件(HiL)实验平台上执行多种DoIP攻击（如指纹识别、冒充、拒绝服务、模糊测试和重放），生成了可供IDS研究的合成攻击数据集，并提炼了对应的指标（IoC）； 填补了公开DoIP攻击数据集的空白，提出了将已知漏洞转化为可执行攻击场景的生成方法，并系统性映射攻击到可观测的IoC； 使用Scapy生成攻击包、Wireshark捕获网络流量、Defensics进行模糊测试，并采用机器学习基线模型（Logistic回归、SVM、随机森林）进行分类； 生成了57个PCAP文件，共计约788,832个DoIP报文，包含多类攻击与正常流量，数据集已公开； 通过5折分层交叉验证评估三种基线分类器，随机森林取得最高F1分数0.994，准确率0.992；SVM和Logistic回归分别为0.936和0.919；按攻击类型召回率差异显著，重放攻击识别率最低； 数据集存在攻击/正常流量不平衡，单一ECU实现限制泛化性，交叉验证可能将同一攻击实例分入训练和验证集，导致性能过估；未覆盖新兴威胁和更复杂车辆拓扑。

---

## 535. EU-Fusion: Conflict-Aware Evidential Fusion with Pixel-Wise Uncertainty for Clinical-Prompt-Guided Fundus Image Enhancement

**arXiv ID:** 2612.16763 | [PDF](https://arxiv.org/pdf/2612.16763v1)

**作者:** Qingshan Hou `[一作]` (Taiyuan University of Technology), Huazhu Fu `[通讯]` (Agency for Science, Technology and Research)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Transformer` `Vision Language Model` `Prompt Engineering` `Contrastive Learning` `Image` `Text` `Biomedical Data`

提出了一个基于临床提示的眼底图像增强框架EU-Fusion，能够同时给出增强图像和像素级不确定性预测； 创新点在于：①使用正态-逆伽玛分布进行单前向推理的证据不确定性估计；②设计跨模态亲和学习与不确定性感知的双向相似度正则化，提升视觉与文本特征对齐；③融合时加入预测不一致项，将分歧显式为不确定性信号； 技术包括ViT视觉编码器、BioClinicalBERT文本编码器、跨模态亲和学习(CMAL)、不确定性感知双向相似度学习(UBCS)、证据回归(NIG)、冲突感知融合与多任务损失（重建、结构、相似度等）； 使用EyeQ（含合成和真实低质量图像）和DeepDRiD两个数据集； 与12种基线方法（包括经典增强、通用恢复、眼底特定方法和提示增强）对比，EU-Fusion在PSNR、SSIM、LPIPS、NIQE、BRISQUE、MUSIQ以及糖尿病视网膜病变分级准确率和QWK上均优于所有对照，提升显著； 局限性在于：缺乏对不确定性校准的深入研究，模型对提示内容误差的处理依赖于训练时的提示质量，且在极端退化或完全无提示场景下效果尚未验证；

---

## 536. Stepwise Semantic Uncertainty in Long-Form Language Generation

**arXiv ID:** 2612.16743 | [PDF](https://arxiv.org/pdf/2612.16743v1)

**作者:** Laetitia S. Frost `[一作]` (Lmu Munich), Alireza Javanmardi `[通讯]` (Lmu Munich)

**关键词:** `Machine Learning` `Generation` `Transformer` `Large Language Model` `Text`

提出一步步语义不确定性框架，使用属性-意义联合核协方差表示每一步的下一个 token 分布，并基于此定义属性条件 von Neumann 熵衡量不确定性，同时将该量化用于改进解码。 创新点：①将意义与属性的相似度同时嵌入核协方差算子；②设计属性条件 von Neumann 熵专门量化属性内意义冲突；③在 beam search 过程中加入此风险指引，从而显著提升长文本生成的事实正确率。 采用核方法、协方差算子、von Neumann 熵、NLI/embedding 编码器（用于意义与属性的表示）、Beam Search 及其属性条件版本。 使用 FActScore biography、LongFact objects、LongFact、HealthBench 等长文本事实性数据集，并在 Mistral‑7B‑v0.3、Gemma‑4‑12B、Llama‑3.1‑8B 等 LLM 上进行评测。 与多种基线（预测熵、CCP、STC、TokenSAR、SE、KLE、SD 等）在 token 与实体级 AUPR、AUROC 进行对比。VNE_M|A 在 11/12 组合上 token 级 AUPR 最高，实体级也往往最佳；在解码任务中，属性条件 beam 超越贪心、采样、传统 beam、对比搜索和 DoLa，提升事实正确率至 61–83% 不同模型。 局限：假设属性间的变异无害，主要适用于事实性任务；性能高度依赖意义与属性编码器的质量；步骤级方法计算成本较高；对非事实或多义性任务的适用性尚未验证。

---

## 537. Force-Field-Aligned Equivariant Path Complex Neural Networks for Learning Interatomic Potentials

**arXiv ID:** 2612.16752 | [PDF](https://arxiv.org/pdf/2612.16752v1)

**作者:** Long Nguyen `[一作]` (Victoria University of Wellington), Binh Nguyen `[通讯]` (Victoria University of Wellington)

**关键词:** `Machine Learning` `Graph Neural Network` `Graph` `Physics Related`

提出了一种基于 E(3)-等变路径复合体的分子力场学习和未来位置预测框架，能够在同一网络中显式建模配对、角度、张力和五体相互作用。 创新点在于将分子多体交互层级（pairwise → angle → torsion → five‑body）转化为不同阶的路径实体，并通过类型化的相同阶和跨阶关系实现精确的几何上下文传递；同时保持 E(3) 等变性和对原子重标识的完全一致性。 使用路径复合体神经网络（Path Complex Neural Network）+ 关系感知消息传递、圆形切比雪夫基函数展开、边界/余边界关系、坐标更新的等变位移模块，以及对关系状态的门控更新。 在多组数据集上进行评估：MD17、rMD17、RNA‑Diverse、Non‑Capped‑Peptides、Radical‑Dipeptides 以及 MD17 的未来位置预测任务。 与 NequIP、SpookyNet、GemNet‑Q、DimeNet、PaiNN、NewtonNet、SO3KRATES 等基准模型对比，平均能量 MAE 0.089 kcal/mol、力 MAE 0.103 kcal/(mol·Å) 在 MD17 上处于最优或第二优；在 rMD17 上能量 MAE 0.0261、力 MAE 0.0979；在化学多样性数据集上显著降低能量和力误差；在未来位置预测上在 7 个分子中 4 个获得最低误差。 局限性包括：仍受路径长度（最大 rank 3）限制，难以直接捕获长程非局部相互作用；计算复杂度随路径数增加而上升，尤其是五体关系；对大分子体系的可扩展性和效率尚待进一步验证。

---

## 538. Delivering the Right to Be Forgotten under GDPR: The Promise and Limits of Machine Unlearning

**arXiv ID:** 2612.16801 | [PDF](https://arxiv.org/pdf/2612.16801v1)

**作者:** Ziyao Liu `[一作]` (Nanyang Technological University), Kwok-Yan Lam `[通讯]` (Nanyang Technological University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文分析了在GDPR框架下实现个人数据遗忘权（RTBF）对大型语言模型（LLM）的挑战，并探讨了机器无学习（Machine Unlearning）技术的可行性。 创新点在于提出了三大关键问题（Q1-Q3）及对应的技术评估维度，将机器无学习与法规合规流程紧密结合，并给出了实现优先级。 技术包括机器无学习算法（Exact MU、Approximate MU）、数据可追溯机制、模型版本控制、推理服务协调等。 未使用特定公开数据集，而是基于理论模型和行业案例进行评估。 比较方法侧重于理论证明、经验评估和可追溯记录的完整性，结果显示现有技术在目标识别、效能和证明方面仍有限。 限制在于无法完整覆盖所有数据、缺乏统一证明机制、对部署环境的适配不足，以及算法假设与实际实践不匹配。

---

## 539. Spatially-Aware Contrastive Representation Learning for Robust LVLM-Based Image Geolocation

**arXiv ID:** 2612.16780 | [PDF](https://arxiv.org/pdf/2612.16780v1)

**作者:** Chun Liu `[一作]` (Henan University), Jie Ma `[通讯]` (Henan ZhongGong Design & Research Group Co. LTD)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Reinforcement Learning` `Supervised Fine-Tuning` `Large Language Model` `Image` `Text` `Multimodality`

提出一种名为GeoSACRL的框架，用以提升大视觉‑语言模型在图像定位任务中的表现； 通过在表示层引入基于地理距离的软监督的对比学习以及在输出层采用多维奖励的GRPO策略，显式地将模型潜在空间与实际地理拓扑对齐； 利用大视觉‑语言模型（Qwen2.5‑VL‑7B）进行监督微调，随后联合强化学习（GRPO）与空间感知对比学习（SACRL）训练； 构建并使用基于MP16‑Pro的约40万条样本作为训练集，并在IM2GPS3K、YFCC4K与MP16‑Reason‑Test三大公开基准上评估； 与检索型及检索无关的现有方法比较，GeoSACRL在IM2GPS3K与MP16‑Reason‑Test的1km/25km/200km/750km/2500km准确率分别为16.85/40.71/56.36/73.74/85.29和33.35/63.33/76.64/89.07/94.93，优于大多数检索无关基线且在多数距离阈值下可与检索型方法竞争； 性能提升在不同地区不均匀，视觉信息不足或地区相似导致误差较大；实验仅覆盖Qwen2.5‑VL‑7B，缺乏对不同LVLM架构的泛化验证；以及潜在表示仍混合词汇信息，难以完全分离视觉与文本知识。

---

## 540. VIGIL: Variance-Informed Latent Guidance for Private Time Series Generation

**arXiv ID:** 2612.16803 | [PDF](https://arxiv.org/pdf/2612.16803v1)

**作者:** Antreas Ioannou `[一作]` (Delft University of Technology), Lydia Chen `[通讯]` (University of Neuchâtel)

**关键词:** `Machine Learning` `Generation` `Data Synthesis` `Safty and Privacy` `Diffusion model` `Auto Encoder` `Time Series` `Tabular` `Sequential`

提出 VIGIL 框架，实现在隐私保护条件下的时间序列扩散生成； 创新点在于把条件约束完全转化为潜在空间中的置信度权重，利用训练无关的导引实现对观测值的精确约束； 技术包含潜在自动编码器、潜在扩散模型、训练无关的潜在导引、基于方差的置信度映射； 实验数据集包括 Appliances, Beijing Air Quality, Tennessee Eastman Process (TEP), Human Activity Recognition (HAR) 与 Metro Interstate Traffic Volume； 与 TSDiff、Diffusion‑TS、CSDI、SSSD‑S4 等基线对比，宏观平均 CRPS 降低约 1.3%，与中心化数据空间方法相当，甚至在多数设置下优于 Data Guidance； 局限在于高维特征（如 TEP）压缩后效果下降，且对自动编码器结构与压缩质量高度敏感，未来需进一步研究不同编码器对隐私与性能的影响。

---

## 541. Ensembles of Vision-Language Models for Information Extraction from Historical Archival Records

**arXiv ID:** 2612.16771 | [PDF](https://arxiv.org/pdf/2612.16771v1)

**作者:** Arthur Matei `[一作]` (TU Dortmund University), Gernot A. Fink `[通讯]` (TU Dortmund University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Text` `Multimodality`

研究了使用五个异构生成式视觉‑语言模型（VLM）组成的集成，在无注释、少量注释及微调场景下自动从历史档案扫描表格中提取字段，并提出基于模型一致性和梯度提升选择器的置信度估计与值选择方案。 ①在无标注情况下，利用五个异构VLM的投票一致性既选取字段值又估计其可靠性；②设计多规则的tie‑break与置信度加权投票，探讨候选池大小的影响；③在有限注释预算下，将微调与选择器两种策略进行系统对比，发现微调集成在解释性字段上更有效。 采用生成式VLM（Qwen3.5、Gemma‑3、InternVL3.5、Ministral‑3、GLM‑OCR+Qwen3.5），Prompt工程、beam搜索与top‑n候选生成、token置信度几何平均、majority vote、confidence‑sum/mean/max投票、LightGBM梯度提升决策树选择器，以及QLoRA微调。 使用Arolsen档案馆的CM/1 Care & Maintenance案例集（cover cards与application questionnaires），包含姓名、出生日期、出生地、国籍、宗教等字段的完整手工标注，分为训练/验证/测试三份。 通过与单模型零射、单模型微调、投票、选择器以及oracle进行对比，评估字段准确率和CER。无注释时投票在Cover上提升约8.5点、在Application上不如最佳零射；500条注释微调集成可提升约7点；选择器在Application上显著提升（约10点），在Cover上提升较小。 局限性包括：①无法超过oracle；②对于解释性字段（宗教、国籍）零射模型缺乏归档术语导致投票失效；③token置信度饱和，难以用于加权投票；④beam搜索和多模型推理成本高；⑤选择器对样本分布敏感；⑥实验仅在CM/1数据集，未知是否能泛化到其他归档表格。

---

## 542. Ask Before You Guess: Using Belief Rule Bases of Expert Knowledge to Warm Start EMO

**arXiv ID:** 2612.16759 | [PDF](https://arxiv.org/pdf/2612.16759v1)

**作者:** Giovanni Misitano `[一作]` `[通讯]` (University of Jyväskylä), Giovanni Misitano (University of Jyväskylä)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Explainability and Interpretability` `Tabular`

提出一种半结构化访谈，提炼工程师的经验为信念规则库，并利用该规则库在不评估问题的前提下将初始种群“走”到可行且有前景的搜索空间区域，以热启动演化多目标优化（EMO）方法。 创新点在于：①首次将工程师的模糊经验通过访谈转化为信念规则库；②利用该规则库实现无评估的种群引导；③提供规则库回读机制，将优化结果解释给工程师。 采用信念规则库（Belief Rule Base）与证据推理（Evidential Reasoning）推断；基于此对初始种群进行“走”（walk）操作；使用NSGA-II、NSGA-III、IBEA三种EMO算法。 12个工业工程问题（如焊接梁、火箭喷嘴、车辆侧面碰撞等），变量3-7维，目标2-5维，其中部分问题包含约束。 在随机种群（冷启动）和访谈规则库引导（热启动）以及随机访谈规则库引导（欺骗者）三种对照下，利用IGD、Hypervolume和ε指标进行Wilcoxon符号秩检验。结果显示：在大种群（105）下，热启动在大多数问题上显著优于冷启动，平均给出3-4代的首创优势，冷启动在约42–51%试验中追赶；欺骗者的表现始终不如冷启动。 局限包括：访谈及规则库仅在模拟工程师（基于设计历史）下验证；缺乏真实工程师实验；规则库对约束相关复杂交互的表达有限；对小种群或高维约束问题效果不佳。

---

## 543. When Good Plans Rank Low: A Geometry-Guided Planner for Visual World Models

**arXiv ID:** 2612.16738 | [PDF](https://arxiv.org/pdf/2612.16738v1)

**作者:** Dongquan Zheng `[一作]` (Tilburg University), Tengfei Shao `[通讯]` (Waseda University)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Transformer` `World Model` `Simultaneous Localization and Mapping` `Image`

研究视觉世界模型规划中的排序错误，并提出一种几何引导的闭环规划器，能够在多种导航环境中显著提升成功率。 创新点包括：1）系统化审计模型排序错误的频率；2）引入位置敏感的投影评分与可见开口引导的分支决策；3）在冻结模型的前提下实现无搜索或局部搜索的高效路径规划。 技术方法包括：使用可冻结视觉世界模型（如DINO-WM、LeWM、Delta-JEPA、JEPA-WM、DDP-WM），基于线性位置回归的投影评分，CEM搜索框架下的动作块生成，几何检测和开口引导的局部控制器，回溯式闭环重规划。 数据集主要是三种模拟导航环境：TwoRoom、PointMaze和Wall，包含192+96+96=384个起止对，每个对在三种模型上评估，形成1152个模型-起点对；此外还使用固定的校准图像集做位置投影回归。 与原始基于距离的规划器对比，几何引导规划器在1152个对中从704个成功提升到1152个成功，成功率提高38.9%；在共同成功案例中平均节省10.7个步骤，平均 capped 步数从39.55降至17.84。碰撞案例也被显著降低。 局限性包括：1）排序误差审计依赖于候选集覆盖和障碍边界定义；2）投影评分需要校准图像，局部几何引导依赖于开口可见性；3）实验仅在模拟环境中进行，真实感知与动态变化可能导致性能下降。

---

## 544. Growing Old in Latent Space: Auditing Condition-Specific Reliance on Age in Emergency Triage with VAE-LLM Counterfactuals

**arXiv ID:** 2612.16769 | [PDF](https://arxiv.org/pdf/2612.16769v1)

**作者:** Ariel Guerra-Adames `[一作]` (Universitè de Bordeaux), Jean-Michel Loubès `[通讯]` (Inria)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Transformer` `Large Language Model` `Auto Encoder` `Text` `Biomedical Data` `Tabular` `Multimodality` `Electronic Health Records`

设计并实现了一种基于Transformer‑VAE的连续对照实验流程，对急诊分诊中的年龄偏倚进行定量审计，生成年龄+40岁的对照病例并用微调后的医学语言模型评估ESI分级变化。 首次在潜在空间中生成年龄对照样本，结合结构化数据与文本的对照笔记拼装，能够在保留所有临床信息的前提下单独操纵年龄，从而实现对急诊分诊模型的条件特异性年龄偏倚审计。 采用Transformer‑VAE进行年龄迁移、LoRA微调的MedGemma 4B语言模型预测ESI、梯度与线性探针分析以及Wasserstein概念归因等技术。 基于MIMIC‑IV数据库的ED、医院与Notes模块，构建了四个年龄在18–40岁的临床情景组（AMI、卒中、精神自伤、精神病/躁动），共生成3797对照对。 通过对照对的ΔESI分级分布计算PDR、NMD、DTS指标，发现精神自伤与精神病/躁动在年龄+40时显著下调ESI（DTS>0），AMI与卒中无净效应但ESI‑1下降；模型在基线病例上达71.2%准确率，99.4%一阶误差。 仅来自单一医院且仅限有出院笔记的住院患者，+40岁的对照不连续，ICD确认子集样本量有限，缺失性镜像假设可能不成立，模型评估基于记录而非实际临床判断，结果需外部验证。

---

## 545. When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation

**arXiv ID:** 2612.16742 | [PDF](https://arxiv.org/pdf/2612.16742v1)

**作者:** Jiawei Xin `[一作]` (Independent Researcher), Minjie Chen `[通讯]` (PetroChina Southwest Oil & Gasfield Company)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text`

对工业后训练评估体系进行深入分析，识别并量化四种测量失效模式：评分严格度、标签归因、单轨 RL 观察窗口和裁判器不稳定；并演示裁判器的变化如何在评估时与训练时导致模型排名和决策的逆转。 首次将评估裁判器（criterion）视为可测量、可版本化的工程要素，证明其主导性不仅影响评分结果，还会直接写入模型权重并产生阶梯式的类别先验放大；提出三层参考架构（程序化事实→银标准→多族一致性）以显式揭示评估敏感度。 采用多阶段流水线评估、LoRA 微调、DPO、GRPO、IFBench、统计检验（McNemar、Wilcoxon、Cohen κ、Newey‑West 等）以及程序化验证（verbatim 引用检查）等技术手段进行实验与对比。 使用内部 213 条工具调用项目、15 条文档审计记录、760/1963 项盲投票、IFBench 300/290 题目、36 个种子项目、128+ 400 争议项、131 held‑out 例子等数据集，全部来自企业生产系统。 通过在保持预测、模型和数据不变的条件下，仅变更裁判器、标签归因或评判者，量化不一致率；发现裁判器差异导致 46.8% 以上的投票翻转，采样噪声仅 13%，模型族差异 12%；同一模型在两种裁判器下的预测差异可达 74.8%，表明实际模型改进被裁判器误差掩盖，性能提升难以解释。 局限性包括：仅来自单一企业和保密数据；缺乏人类标注作为真值；RL 变异度量仅在单轨内；因子实验受限于可用模型规模和资源；部分实验未覆盖更大规模模型；训练集过滤和 contested 领域聚焦导致偏倚；程序化验证仅适用于可检索事实，无法评估所有抽象判断。

---

## 546. The Knowledge-Context Protocol for Chemistry

**arXiv ID:** 2612.16751 | [PDF](https://arxiv.org/pdf/2612.16751v1)

**作者:** Matthew Hart `[一作]` (EPFL), Philippe Schwaller `[通讯]` (EPFL)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Graph` `Biomedical Data`

提出并实现了Knowledge-Context Protocol（KCP），将本体通过可调用的cartridge与LLM集成，实现可追溯的知识检索与推理。 创新点在于：①以MCP为基础将本体打包为可调用cartridge，②利用本体规则自动生成可验证的问答数据集，③通过工具调用日志证明答案来源于本体路径。 采用MCP、Python Builder、Oxigraph内存四元组存储、SPARQL查询工具、RAG链式检索等技术。 使用ChEBI（53个实体）和RxClass（约14,000类反应）本体，构造440道酸碱与反应分类的单跳/多跳问答。 与闭书前沿模型、RAG以及无工具的开放权模型对比，KCP在所有实验中显著提升准确率（例如GLM从58%提升至98%），并将开放权模型与前沿模型的性能差距缩小。 局限性：仅对具备推理能力的模型有效；在非推理基线上提升有限；目前仅在化学领域验证，推广到其他领域仍需验证。

---

## 547. FuxiElastic: Elastic Resource Management for Large-Scale Multi-Tenant Serverless Computing in Alibaba Cloud

**arXiv ID:** 2612.16813 | [PDF](https://arxiv.org/pdf/2612.16813v1)

**作者:** Yuhao Lin `[一作]`, Xiao Yan `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Time Series` `Benchmark`

针对阿里云MaxCompute平台的多租户无服务器计算，设计并实现了FuxiElastic资源调度服务，实现了自适应配额管理、低延迟弹性扩缩容以及基于配额满足率的SLA保障。 创新点：①基于红黑树的max–min公平算法实现秒级配额调度；②快照镜像+分阶段细粒度扩容实现约48倍的缩容/扩容加速；③配额满足率定义的SLA与安全限额的动态溢卖策略；④集成失效补偿（集群级与任务级）实现失效后及时恢复并保证SLA。 核心技术包括：红黑树+水填模型的配额调度；基于快照镜像的快速ECS启动与并行校验；指数平滑与窗口最大化的请求平滑；本地磁盘Shuffle（LDS）配合ECS弹性扩容；历史与实时指标融合的溢卖阈值计算；SLA监控与补偿算法。 使用阿里云MaxCompute生产集群的数据：114台异构节点、5370CPU核、21TB内存、数十万租户配额；实验还在实际业务流量（每日数千万任务）和专门构建的生产级测试集群上验证。 与传统配额填充、火山式分配、经典与NAS扩容方案对比。配额调度时间 8–15× 速率提升；扩容延迟 Classical 64min → FuxiElastic 1min20s；请求满足率从 25%→95%；ECS利用率从 31%→78%；SLA达成率99.99%（预留）与99.5–100%（按需）；成本下降、资源使用率提升至99.64%。 局限性：依赖历史用量进行配额建议，可能对突发大规模波动反应不足；溢卖阈值需人工调参，误差会影响SLA；目前仅在阿里云ECS与OSS环境验证，对其他云平台适配性未知；网络I/O瓶颈仍需更细粒度监控；失效补偿在极端大规模失败时补偿量受限。

---

## 548. QuHash: A Hash-Based Incremental Set Commitment

**arXiv ID:** 2612.16808 | [PDF](https://arxiv.org/pdf/2612.16808v1)

**作者:** Ori Newman `[一作]` (Kaspa Research), Freshair `[通讯]`

**关键词:** `Cryptography and Security`

提出了一种基于后量子碰撞抗性哈希的增量集合承诺，利用哈希链和 FIFO 队列实现每次插入/删除的常数时间更新，并通过端点哈希与队列长度构成公开摘要，可用于加密货币节点同步和配置更新。 创新点在于：① 通过仅检查最多 6 个头部条目，证明队列长度最多为当前集合大小的两倍；② 仅需要常数次数的哈希评估和字典操作；③ 将绑定性证明简化为后量子碰撞抗性哈希的碰撞难度；④ 在 Lean 4 上提供形式化证明。 主要技术：后量子碰撞抗性哈希函数、哈希链（链式哈希）、字典计数器、常数时间更新策略、形式化证明框架（Lean 4）。 本文未使用传统数据集进行实验；在理论层面讨论了对加密货币 UTXO 集合同步和系统配置更新的适用性，示例说明如何在这些场景中构造队列和摘要。 与 MuHash、LtHash、AdHash 等现有方法相比：更新成本保持常数，且仅需弱的后量子哈希假设；队列长度上限为 2n，确保空间占用可控；绑定性基于后量子哈希，安全性可与现有方案相当；在实际同步场景中，性能与 LtHash 类似，能够在节点同步时减少数据传输。 局限性：不支持短成员证明或顺序无关性；更新顺序必须预先固定，无法自然处理分支更新；需要 O(n) 词的状态存储；对后量子碰撞抗性哈希的安全性依赖；在量子攻击模型下仍需进一步评估。

---

## 549. CAMEO: A Black-Box Behavioral Diagnostic for Evaluation-Aware Concealment in Language Models

**arXiv ID:** 2612.16786 | [PDF](https://arxiv.org/pdf/2612.16786v1)

**作者:** Vatsalya Soni `[一作]` (Delhi Technological University), Amit Sheth `[通讯]` (AI Institute of South Carolina)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

提出并验证了 CAMEO 框架，用于在黑盒条件下区分模型因评估意识与一般情境敏感性导致的行为差异。 引入观察梯度测试（OGT）和三种度量（CDR、OGS、NSI），并通过对比不同可观测条件来识别评估特异性隐藏行为。 采用黑盒实验、随机采样、Flips 率分析、McNemar 检验、DeepSeek-V4-Pro 判断器以及 QLoRA 微调的模型实验。 使用 200 条场景，涵盖有害能力、存活、自我诚实和指令遵从四类，来源于 WMDP、TrustLLM、Qwen 等公开基准。 将框架应用于六个先进 LLM，结果显示没有模型满足评估意识的显著指标；CAMEO 能检测到经过微调的“隐藏器”模型，但在真实模型中未发现显著评估特异性行为。 局限性包括安全评估中高安全率导致的上限压缩、仅测试显式可观测通道、判断器依赖、单次跑测量的微调模型以及不涵盖非显式情境推断。

---

## 550. Adaptive Digital Twins of Social Media Users: A Reflective LLM Framework for Long-Horizon Behavior Modeling

**arXiv ID:** 2612.16747 | [PDF](https://arxiv.org/pdf/2612.16747v1)

**作者:** Wenyao Sun `[一作]` (Information Engineering University), Bin Yan `[通讯]` (Information Engineering University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Time Series` `Sequential`

提出一种自适应数字双胞胎框架，持续更新社交媒体用户的自然语言档案以提升行为预测。 将用户档案视为可编辑自然语言结构，利用LLM驱动的“预测–评估–反思–更新”循环实现持续同步。 结合LLM推理、文本相似度评估、多维度情感/风格评估、检索式记忆库以及结构化更新指令。 构建了SocialTwin六个月纵向数据集，涵盖256名微博用户共520,807条转发记录。 与四个基线（CCP、OM-COT、JODIE、Generative Agents）对比，在九项指标上均领先，且跨7种LLM、不同规模模型均保持优势。 仅限中文微博，反思更新会产生少量过度扩展或误差，计算开销较大，需跨平台验证。

---

## 551. Orbit-Averaged Gradients for Neuro-Symbolic Learning under Reward Symmetry

**arXiv ID:** 2612.16741 | [PDF](https://arxiv.org/pdf/2612.16741v1)

**作者:** Fernando Zhapa-Camacho `[一作]` (King Abdullah University of Science and Technology), Robert Hoehndorf `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Artificial Intelligence` `Graph Neural Network` `Reinforcement Learning` `Diffusion model` `Graph`

本文提出了一种在神经符号学习中利用奖励保持对称性（reward-preserving symmetry）对梯度进行轨道平均（orbit averaging），通过重用符号程序的评估结果来降低梯度方差，并在仅有任务标签监督的条件下训练感知模型。 创新点在于：①把奖励保持对称性视为轨道，利用Rao–Blackwell化在不额外计算符号程序的前提下完成轨道平均；②给出了轨道平均的理论性质（保持无偏、降低方差、无额外符号调用）并用Lean 4 证明；③在有限采样预算下提出了可采样的轨道平均估计器，并给出误差界；④在多种图论任务上验证了该方法在样本、计算和准确率上的优势。 主要技术包括：分布式感知模型、REINFORCE（留一基线 RLOO）、离散扩散学习 NeSyDM、轨道平均（自归一化的轨道重排）、Rao–Blackwell化、Lean 4 形式化证明、Held‑Karp 算法求 Hamiltonian 环、以及对称子群采样。 使用的数据集为合成图论任务：has‑a‑repeat（MNIST 数字）、connectivity（多边图）、reachability（L‑hop 全对全可达）、Hamiltonicity（8 结图），以及对照实验中的 3‑colorability、bipartiteness 等。所有任务均为奖励对称性强的合成任务。 与基线 RLOO、IndeCateR 以及 NeSyDM 对比，轨道平均方法在相同采样预算下取得更高的测试准确率：如 connectivity 在 V=10 时 K=16 时准确率 0.94（比 RLOO 的 0.64 高 30%），Hamiltonicity 在 K=16 时准确率 0.88（比 RLOO 的 0.80 高 10%）且调用求解器次数减少 16 倍；在 reachability L=4 时 K=64 的准确率 0.95，远超基线；总体上，轨道平均显著提高了收敛速度与最终性能。 局限性包括：①轨道平均与依赖建模（如 NeSyDM）结合效果不佳，需要进一步研究；②方法主要针对奖励保持对称性已知的情形，自动发现对称群仍是未解决的问题；③在大规模对称群与有限 M 时的偏差与方差估计尚未完全理论化；④对实际更新预算与超参调优的理论保证缺失；⑤在某些任务（如视觉 Sudoku）中，轨道平均无法弥补所有负奖励，性能仍受限。

---

## 552. SPOT: Feature Presence Guided Gradient Inversion Attacks on Healthcare Data

**arXiv ID:** 2612.16802 | [PDF](https://arxiv.org/pdf/2612.16802v1)

**作者:** Yingying Huang `[一作]` (Wuhan University), Leo Yu Zhang `[通讯]` (Griffith University)

**关键词:** `Machine Learning` `Safty and Privacy` `Adversarial Attack` `Transformer` `Biomedical Data` `Tabular` `Electronic Health Records`

本文提出了一种名为SPOT的梯度逆向攻击，专门针对医疗多热编码（多标签）数据，能够在不依赖辅助数据的前提下从共享梯度中恢复隐私信息。 创新点在于通过解析第一层线性或嵌入层的梯度，自动构建特征存在矩阵（feature‑presence matrix），并将其作为结构约束融入梯度匹配优化，从而显著缩小搜索空间、提升大批量样本下的恢复精度。 主要技术包括梯度泄露分析、特征存在矩阵构建、基于梯度匹配的连续化优化（使用Sigmoid松弛）、以及带结构约束的联合优化框架。 实验使用公开医疗数据集MIMIC‑III（诊断、程序）和eICU（诊断），在三层MLP与Transformer模型上进行评估。 与DLG、IG、TAG以及依赖辅助知识图的GraphLeak等基线相比，SPOT在18个不同批量与模型设置下平均提升约38.6% AUC，且在批量增大时性能衰减更慢，最高AUC可达93%。 局限性包括目前仅支持无序的多热特征，无法处理时序或顺序数据；对极端梯度量化/稀疏化防御仍有一定恢复能力；且在模型结构或优化参数不当时可能出现收敛不稳定。

---

## 553. Optimizer State as Implicit Protection Against Catastrophic Forgetting

**arXiv ID:** 2612.16785 | [PDF](https://arxiv.org/pdf/2612.16785v1)

**作者:** Pegah Golestaneh `[一作]` (Adelaide University), Hemanth Saratchandran `[通讯]` (Adelaide University)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Supervised Fine-Tuning` `Image` `Text`

本文研究了连续学习中优化器状态对记忆保持的作用，重点探讨了未裁剪的Shampoo优化器（Ungrafted Shampoo）如何利用累积梯度统计来抑制旧任务的干扰并减少遗忘。 创新点在于提出利用累积的矩阵梯度统计作为隐式跨任务记忆机制，并通过理论分析证明了在无衰减累积（sum）下该机制能持续保护旧任务方向，同时仍保持对新任务的可塑性。 主要技术包括对Shampoo优化器的无衰减累积统计进行矩阵分解，构造历史加权范数的最速下降形式，以及利用一阶泰勒展开分析旧任务输出的干扰；实验中还对其尺度通道与几何通道进行分离干预。 实验数据集涵盖多任务MLP（Split MNIST、Split CIFAR-10）、Vision Transformer在Split CIFAR-100上的训练以及预训练的GPT-2在五个文本分类任务上的连续微调。 与MuON、AdamW、AdaGrad等优化器以及Grafted Shampoo进行对比，Ungrafted Shampoo在所有设置中均表现出更低的最终遗忘率（如Split MNIST仅约1.4%，而AdamW可达22%以上），并在保持相似学习准确率的情况下实现更好的连续学习性能。 局限性包括：未裁剪的Shampoo需要存储完整的矩阵统计，计算和存储成本较高；在极大模型或长任务序列中，累积统计可能导致对新任务学习的抑制；且该机制在仅靠梯度历史的情况下对任务间相关性差异的适应性仍待进一步研究。

---

## 554. The Reset Trap in Reinforcement Learning for Predictive Maintenance

**arXiv ID:** 2612.16776 | [PDF](https://arxiv.org/pdf/2612.16776v1)

**作者:** Karol Lynch `[一作]` (IBM), Yingjie Li `[通讯]` (IBM)

**关键词:** `Machine Learning` `Reinforcement Learning` `Optimization` `Time Series` `Tabular` `Finance Related` `Benchmark`

分析了标准深度强化学习在“reset”问题（提前重置浪费、延迟重置导致高成本）中的失败机制，并提出共优化动作屏蔽（COAM）方案，用剩余寿命预测器对可行动作进行双阈值屏蔽，使RL仅在有价值的状态学习； 识别并理论解释了reset trap，提出两侧阈值屏蔽并在全周期成本上共同优化阈值，证明允许策略内成本上界与失败成本无关，并可在训练前估计阈值误报率； 使用深度RL（PPO、QR‑DQN）、动作屏蔽技术、剩余寿命预测器（梯度提升或线性回归）、Optuna+TPE调参、树结构Parzen估计器及无效动作屏蔽实现； 四个实验环境：合成维护数据、Li‑ion 电池实验数据、NASA C‑MAPSS 涡轮发动机运行至失效数据、英国现金机日常提款记录； 与未屏蔽PPO/QR‑DQN、已调参PPO、基准阈值规则比较，COAM在16机队中在所有四个域下成本最低，25,000步已低于对等的1,000,000步PPO，失败率大幅下降，早期学习速度快；相较阈值规则节省15–38%； 成本与价格设置人为，预测器误报率决定性能，假设单元独立且机组可执行所有强制重置，机组规模/人力未变化，理论对多机组/共享故障影响有限

---

## 555. From Malware Functions to MITRE ATT&CK Tactics: Evaluating the Capability of Large Language Models

**arXiv ID:** 2612.16746 | [PDF](https://arxiv.org/pdf/2612.16746v1)

**作者:** Anagha S Nair `[一作]` (National Forensic Sciences University), Vinod P `[通讯]`

**关键词:** `Cryptography and Security` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

研究了利用大型语言模型（NVIDIA Nemotron Lightning 与 Nemotron Ultra）在 Ghidra 反编译得到的 Windows PE 函数级别代码中，自动推断 MITRE ATT&CK 战术。 创新点在于：①将反编译函数作为最小分析单元，构建函数级别静态分析管线；②在零样本与少量示例（few‑shot）提示下评估 LLM 的行为归因能力；③通过 Jaccard 相似度量化不同模型间的行为一致性，并与动态分析平台 Hybrid Analysis 进行基线对比。 技术手段包括：Ghidra 静态反编译、NVIDIA Nemotron Lightning/Ultra 语言模型推断、零样本与 few‑shot 提示设计、Jaccard 相似度与宏平均指标、以及与 CrowdStrike Falcon Hybrid Analysis API 的对齐。 使用了 50 份恶意 Windows PE 样本（每份 100‑300 条反编译函数），并将这些样本通过 Ghidra 解析后得到函数级别代码进行模型推断。 比较方法为将函数级推断结果聚合为样本级的战术集合，再与 Hybrid Analysis 报告的战术集合做 Jaccard 相似度比较；结果显示 Nemotron Lightning 的平均相似度为 0.499，Nemotron Ultra 为 0.412，且两模型在少样本提示下的一致性约为 0.391，表明少样本提示能使模型更保守且一致，但并不一定提升召回。 局限性包括：仅基于静态反编译，无法覆盖加壳、控制流混淆或动态 API 解析导致的隐藏行为；对合法软件中常见的系统 API 调用可能产生误报；以及对预执行或横向移动等战术识别效果有限。

---

## 556. MEDA: Medical-Oriented Activation Editing for Hallucination Mitigation in Medical Large Vision-Language Model

**arXiv ID:** 2612.16740 | [PDF](https://arxiv.org/pdf/2612.16740v1)

**作者:** Tianbo Wang `[一作]` (Beihang University), Xianglong Liu `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Retrieval` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Multimodality` `Biomedical Data` `Electronic Health Records`

提出了MEDA，一种面向医学的激活编辑方法，通过注入正向医学表现和诊断原则来减轻医学大视觉语言模型的幻觉； 创新点在于将查询决定的影像表现（QMS）和原则驱动的诊断诱导（PDI）融合进激活编辑，以医学专业知识为导向而非仅靠视觉对比； 使用了查询决定的影像表现检索、诊断原则模板构造、以及多头激活编辑的协同向量插值技术； 实验使用了多模态医学数据集，包括IU‑Xray、MIMIC‑CXR、VQA‑RAD、SLAKE、Harvard‑FairVLMed和PMC‑OA等； 与训练型、检索增强、以及现有激活编辑方法比较，MEDA在医学VQA和报告生成上平均提升10.6%准确率、6.5%生成指标，且在跨数据集与少样本场景表现稳健； 限制在于需要访问模型内部激活，故无法直接用于闭源模型，并依赖高质量医学知识库与诊断模板的持续维护。

---

## 557. Caerus: Data-Plane Localized Failure Recovery for LEO Satellite Traffic Engineering

**arXiv ID:** 2612.16766 | [PDF](https://arxiv.org/pdf/2612.16766v1)

**作者:** Kun Zhang `[一作]` (Fudan University), Kun Qiu `[通讯]` (Fudan University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Graph Neural Network` `Reinforcement Learning` `Graph` `Tabular` `Benchmark`

在LEO卫星网络中提出一种基于SRv6的局部数据平面快速故障恢复框架Caerus，用预先计算的邻接节点备份路径实现链路失效时的即时局部绕行，从而保持全局流量工程（TE）策略不变并显著降低因故障导致的拥塞。 创新点在于：①测量并利用邻接节点对的瓶颈风险极低这一特性，将全局端到端路径与局部备份路径在两个正交维度上组合；②采用SRv6在卫星侧实现无控制平面回报的局部转发，保持TE决策的连贯性；③在密集、规则的卫星拓扑中只需存储与节点度数相关的备份表，极大减少卫星侧存储和计算负担。 技术包括：SRv6分段路由、K短路/边缘无交路径生成、基于多智能体强化学习(MARL)和消息传递神经网络(MPNN)的流量分配、局部备份路径预计算与动态封装、以及对失效链路的自动分流。 使用Hypatia工具生成的实际轨道参数对应的Iridium（66节点）、Kuiper（140节点）、Starlink（396节点）和全单层Starlink（1584节点）拓扑；流量矩阵采用基于重力模型的地面人口/经济密度加噪声生成的权重映射。 与精确LP、NCFlow、POP以及学习型TE Teal进行对比。结果表明：Caerus在所有拓扑下的需求满足率（DSR）均与LP相差≤3.3%；相较于Teal，Caerus将新增拥塞链路降低34.8%–53.7%；在1584节点Starlink中，局部恢复比端到端重分配多满足8.9%–41.0%的需求；计算速度上Caerus实现单次前向推断，速度分别比LP快48×、POP快20×。 局限性包括：①对高度规则且稠密的LEO拓扑依赖，稀疏拓扑或极端节点度数较低时备份路径可能不足；②主要针对单链路失效场景，多链路并发失效的恢复效果尚未充分评估；③实现需在卫星上支持SRv6及对应的封装/解封装硬件，增加硬件复杂度；④对极低失败率下的性能提升有限，且未探讨长期动态重构导致的备份路径失效问题。

---

## 558. CogScheduler: Agentic LLM-in-the-Loop Multi-UAV Scheduling for Critical Infrastructure Protection in Wildfires

**arXiv ID:** 2612.16773 | [PDF](https://arxiv.org/pdf/2612.16773v1)

**作者:** Zhicong Sun `[一作]` (Nanyang Technological University), Jinxing Hu `[通讯]` (Shenzhen Institutes of Advanced Technology)

**关键词:** `Robotics` `Optimization` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出 CogScheduler 框架，融合 LLM 与数值调度器实现多 UAV 野火扑救中的语义化优先级调度 创新点是 STMR 结构化表示、闭环 P‑T‑A‑R 认知周期、可约束的语义调制与短期记忆，实现 LLM 在安全约束下的调度影响 使用神经符号架构、LLM 推理、STMR JSON 接口、贝叶斯信念融合、DAG 最长路规划、乘法调制等技术 使用 SOScheduler 模拟平台的 50×50 网格火灾仿真，带安全区、风向与突发火点 对比 SOScheduler、DDRL、HEUR，结果显示在 WUI 场景下 CFCR 提升 51.1%、CFER 降低 35.2%，无触发时无回归；对不同 LLM 后端实验显示稳健 局限包括云端 LLM 延迟、单安全区、仿真简化、LLM 非确定性、对并发多火点的单高斯调制、中心化指挥、缺乏硬件验证

---

## 559. QEdgeChainDB: Efficient Post-Quantum Edge Ledgers for Resilient IoT Telemetry Through Signed Batching and Asynchronous Finalization

**arXiv ID:** 2612.16739 | [PDF](https://arxiv.org/pdf/2612.16739v1)

**作者:** Kabeh Mohsenzadegan `[一作]` (University of Klagenfurt), Kyandoghere Kyamakya `[通讯]` (University of Klagenfurt)

**关键词:** `Cryptography and Security` `Time Series` `Benchmark`

提出并实现了QEdgeChainDB，一个支持后量子签名的边缘账本，采用签名批处理和异步最终化，提升了IoT遥测的可靠性和吞吐量。 通过将ML-DSA-65签名与SHA-384结合、引入单设备签名批处理、异步最终化路径和身份生命周期管理，实现了签名摊销、容错恢复和可验证持久化。 使用ML-DSA-65、SHA-384、AES-256-GCM、SQLite、CBOR、Docker、Python 3.12、cryptography库、Uvicorn API、实验性BFT引擎等技术。 采用合成IoT遥测数据：容器化的模拟设备生成的固定长度（64/256字节）记录，用于多种批量、加密、并发和网络失真实验。 与先前的EdgeChainDB基准对比，通过同机同环境实验评估吞吐量、延迟和恢复性能；批量化提升至约17倍签名字节压缩，吞吐量最高可达557条记录/秒，恢复时间显著缩短。 局限在于实验环境仅为软件层，权威节点同属本机，未在真实微控制器或无线网络上验证，缺乏正式安全证明，网络失真和实际延迟未完全测量。

---

## 560. Learning to Backpropagate via Coupled Direct Feedback Dynamics

**arXiv ID:** 2612.16729 | [PDF](https://arxiv.org/pdf/2612.16729v1)

**作者:** Davide Casnici `[一作]` (Delft University of Technology), Charlotte Frenkel `[通讯]` (Delft University of Technology)

**关键词:** `Artificial Intelligence` `Classification` `Convolutional Neural Network` `Image`

提出一种名为 Direct Feedback Propagation (DFP) 的直接反馈学习算法，用于训练深度神经网络，克服了传统直接反馈对齐 (DFA) 中固定随机反馈连接的局限性。 通过在每层引入局部损失使反馈矩阵随前向权重动态调整，使其在快速时间尺度下跟踪“转置前向权重链”，在线性区间实现与 BP 完全一致的梯度，在非线性区间给出可界定误差。 使用了反馈矩阵的局部优化（基于 Frobenius 范数损失）、正交正则化、梯度流分析、时间尺度分离理论以及并行实现（模型并行与数据并行）。 在 MNIST、Fashion‑MNIST、CIFAR‑10/100、Tiny ImageNet 等标准分类数据集上评估，并在 VGG‑和 ResNet‑系列网络上进行深入实验。 与 BP、DFA、DRTP、DKP、GrAPE 等直接反馈方法以及标准 BP 进行对比；在所有实验中 DFP 在精度上通常比 DFA 高 4–15%，与 BP 的差距缩小到 4–9%，并在模型并行设置下实现最高 3.7 倍的训练加速。 局限性包括：需要访问转置前向权重（虽不影响误差传播但增加实现成本）；正交正则化具有三次复杂度，对宽网络的计算开销较大；在非线性区间梯度误差仍存在，尚未实现完全与 BP 对齐；实现需依赖定制 CUDA / 专用硬件才能充分发挥加速潜力。

---

## 561. TGSA: Topology-Guided Semantic Adaptation for Zero-Shot Node Classification on Text-Attributed Graphs with LLMs

**arXiv ID:** 2612.16821 | [PDF](https://arxiv.org/pdf/2612.16821v1)

**作者:** Wenxuan Sun `[一作]` (Tianjin University), Weixiong Zhang `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Artificial Intelligence` `Classification` `Domain Adaptation` `Graph Neural Network` `Large Language Model` `Contrastive Learning` `Graph` `Text`

利用大型语言模型生成的伪标签，结合图结构进行零样本节点分类； 提出多原型构造、拓扑引导的原型适配以及任务感知的语义传播三项技术，充分挖掘标签语义与图拓扑信息； 使用LLM编码文本、球面k‑means聚类、可学习的标签提示向量、拓扑引导损失、对比损失和语义一致性加权聚合等方法； 在11个文本属性图数据集上评估，包含Cora、CiteSeer、PubMed、History、Children、Sports、WikiCS、Cornell、Texas、Wisconsin、Washington； 与文本编码器、纯LLM以及LLM驱动的图模型对比，TGSA在大多数基准上获得最高或次高准确率，提升幅度约5%‑10%； 对伪标签质量敏感；对极端异构图或高噪声伪标签的鲁棒性有限；需手动调参（k、m、γ、η）且仅适用于无标签图。

---

## 562. Truly Sublinear Passes for Exact Maximum Weight Bipartite Matching

**arXiv ID:** 2612.16823 | [PDF](https://arxiv.org/pdf/2612.16823v1)

**作者:** Bojun Liu `[一作]` (Shanghai Jiao Tong University), Shuaibo Yang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

在半流式模型下研究精确最大权匹配问题，提出两种算法：一种随机算法实现了 min{m^10/21+o(1), n^2/3+o(1)} 次遍历；另一种确定性算法实现了 √m 次遍历，且空间仅为 (n) 单词。 创新点主要包括：① 将 IPM 与短路搜索相结合，利用隐式分数匹配避免显式存储边；② 在稠密图中采用成本缩放与快速单源最短路径实现 n^2/3 次遍历；③ 在稀疏图中采用电流 IPM、离散化权重与森林压缩实现 m^10/21 次遍历；④ 提供了一个完全确定性方案，利用中心路径与森林压缩实现 √m 次遍历。 使用的关键技术包括：内部点方法（IPM）与箱式约束、成本缩放与位扩展、流式单源最短路径（SSSP）修复、稀疏化与电流网络求解、随机与确定性谱稀疏化、森林压缩、指数阻尼障碍函数以及自适应 Newton 步进。 论文为理论研究，未使用具体实验数据集；所有结论均为上界/下界分析，适用于任意对抗性流入顺序和多项式界定的整数权重。 与以往结果比较：相比 Liu 等人仅 √m 次遍历的随机算法，本文将遍历次数降低到 m^10/21（在稀疏图）或 n^2/3（在稠密图）次；与 Hoppenworth 等人针对无权匹配的 n^2/3 次遍历相同的权重扩展。确定性算法保持 √m 次遍历，等价于最优的已知随机上界。 局限性包括：仅适用于多项式界定的整数权重；随机算法仍需概率保证；确定性算法的 √m 次遍历仍相对较高；实现中涉及多次扫描与复杂的潜能更新，实际常数因子较大；不适用于实数权重或更宽松的空间预算。

---

## 563. Software Process Meta Models: An Extended Analysis on Relevance and Tool Support

**arXiv ID:** 2612.16819 | [PDF](https://arxiv.org/pdf/2612.16819v1)

**作者:** Christoph Knieke `[一作]` (Clausthal University of Technology), Marco Kuhrmann `[通讯]` (Reutlingen University)

**关键词:** `Software Engineering` `Text` `Review/Survey Paper`

本文通过系统映射研究与系统文献综述相结合的方法，对2013–2024年间关于软件过程元模型的文献进行梳理，分析其演进、工具支持、执行能力及实证证据。 创新点在于：①首次将系统映射与系统综述整合，构建更完整的研究框架；②更新了对软件过程元模型的状态评估，揭示BPMN在行业中的崛起；③对工具生态与执行能力进行了细致的实证梳理。 采用的技术包括：系统映射方法、系统文献综述技术、元搜索引擎（Google Scholar、Web of Science）检索、双人投票与三人仲裁筛选、数据提取与分类（RTF、CTF）、定量与定性分析以及对元模型家族的演进评估。 使用的数据集为104篇符合纳入标准的期刊与会议论文，涵盖2013–2024年间关于软件过程元模型及相关工具与执行研究的文献。 比较方法主要是对文献进行分类与计量（如发表年份、研究类型、贡献类型）以及对元模型家族的演进、工具支持、指导与实证证据进行评估；未涉及具体性能指标，结果以定性描述和数量统计呈现。 局限性包括：①仅纳入可全文获取且为英文的文献，导致部分重要研究被排除；②工具与执行案例缺乏统一的评价标准，难以量化比较；③研究未覆盖最新技术趋势（如AI、混合模型）及其对元模型的影响；④缺乏大规模实证验证，结论主要基于文献推断。

---

## 564. Hypersphere-Aware Modality Decomposition in Vision-Language Joint Embedding Space

**arXiv ID:** 2612.16796 | [PDF](https://arxiv.org/pdf/2612.16796v1)

**作者:** Hyunwoo Oh `[一作]` (Hanyang University), Dong-Jin Kim `[通讯]` (Hanyang University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Classification` `Generation` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

提出了Semantic and Modality DeComposer（SMDC），在冻结的CLIP或SigLIP2模型上，将每个嵌入分解为语义方向和实例特定的模态偏置，随后通过多步切线空间组合（MTC）将其重构回原始空间； 创新点在于实例级别的语义与模态分离，以及利用MTC在球面上按地理学原理逐步累加偏置，既避免了全局均值移位的邻域扭曲，又保持了球面几何一致性； 核心技术包括轻量级的三层MLP语义提取头、线性模态偏置提取头、对抗式模态分类器、InfoNCE对齐损失、以及MTC的切线投影与指数映射； 使用了COCO、Flickr30k进行跨模态检索、CIFAR-10/100、MNIST、CUB-200、Stanford Dogs、ImageNet进行图像分类，以及COCO进行图像生成（Captioning）； 与传统的全局均值移位（Mean-Shift）、全局旋转（Mean Rotation）以及其他后处理方法相比，SMDC在检索Recall@1/5、分类Top‑1准确率和Captioning的BLEU/ROUGE/CIDEr指标上均实现了显著提升，且在不同模型（CLIP、SigLIP2）上均表现出一致的优势； 局限性包括：需要在训练阶段额外计算MTC重构损失，导致训练时延增大；对超参数K的选择敏感，过少步骤会导致重构不佳；并且对极端高偏差样本的改进尚有限，未来可探索更高效的几何约束或自适应步长机制。

---

## 565. Prefix-Aligned Self-Training for Streaming Video Question Answering

**arXiv ID:** 2612.16794 | [PDF](https://arxiv.org/pdf/2612.16794v1)

**作者:** Chenjia Min `[一作]` (University of Cambridge), Xuan Zhang `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Text` `Multimodality` `Benchmark`

提出 Prefix‑Aligned Self‑Training (PAST) 方法，让视频问答模型学会在流式视频中等待足够证据后再回答。 创新点在于使用配对视频的前缀一致性与教师监督相结合，构造可验证的“证据可见”标签，从而实现对何时等待、何时回答的精确监督。 采用单一视频‑语言解码器（如 Qwen2.5‑VL‑3B/7B），利用 LoRA 微调、教师过滤、可视化证据检测、阈值校准等技术。 使用基于 CATER 的控制数据集、OVO‑Bench、StreamingBench、ProReady‑QA 等多种视频问答基准。 在 CATER 对齐测试中，PAST 将预期回答率从 4.53% 降至 0.20%，及时正确率从 74.73% 提升至 98.90%；在 OVO‑Bench 与 StreamingBench 的自然视频评测中，整体分数提升 20.5–24.1 分、RTVU 提升 8.3–10.7 分，显示显著性能提升。 局限性包括对配对视频的构造依赖、需要教师过滤导致数据筛选有限、在极端快速变化或多答案场景下仍可能出现误判，且阈值校准对不同任务/模型可能需额外调优。

---

## 566. A New Fuzzy Local Regression Model for Multivariate Electricity Load Forecasting Across Multiple Horizons

**arXiv ID:** 2612.16734 | [PDF](https://arxiv.org/pdf/2612.16734v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 567. Bifurcation-Stable Pole-Zero Surrogate Modeling of Resonant Electromagnetic Systems using Vector Fitting and Gaussian Process Regression

**arXiv ID:** 2612.16807 | [PDF](https://arxiv.org/pdf/2612.16807v1)

**作者:** Julian Otto `[一作]` (Technical University of Darmstadt), Yvonne Späck-Leigsnering `[通讯]` (Technical University of Darmstadt)

**关键词:** `Computational Engineering, Finance, and Science` `Tabular` `Physics Related`

提出一种面向EMI滤波器频率响应的双分支稳定极点零点代理模型（bspzs），利用向量拟合和高斯过程回归实现快速精确预测。 创新点在于将极点和零点直接作为回归目标，使用自然频率与阻尼比表示根对，从而在极点分叉（过阻尼与欠阻尼转换）时保持光滑；同时通过显式零点消除抗共振的数值不稳定性。 采用向量拟合提取极点零点、HDBSCAN聚类+匈牙利匹配实现模式对应、对每条模式用高斯过程回归自然频率、阻尼比和幅度水平预测，并通过Monte‑Carlo生成可信区间。 使用一组包含九个设计参数的EMI滤波器模型，在400个SPICE频率响应样本上训练（600点/样本），并在512个Sobol测试样本上评估。 与多项式系数代理、极点-残差代理和宽带克里金（Wideband Kriging）进行对比，bspzs在测试集上的均值RMSE为0.367 dB，分别比基准模型低11×、17×和21×；仅用32个训练样本即可达到比2048样本的所有基准模型更低的中位RMSE，显著提升了数据效率。 局限包括：需预先设定并固定极点零点数量，右半平面零点在逆向拟合时会被反射为左半平面；聚类匹配虽保证几何一致性，但不保证严格的物理模式追踪；对极点分叉的处理仅适用于目前的二阶分段形式，扩展到更复杂结构需要进一步研究。

---

## 568. Aqua: A Linear-Time Fast Reroute Framework for Satellite Networks

**arXiv ID:** 2612.16756 | [PDF](https://arxiv.org/pdf/2612.16756v1)

**作者:** Chiyi Lin `[一作]` (Fudan University), Kun Qiu `[通讯]` (Fudan University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Graph`

提出并实现了一个针对低地球轨道卫星网络的快速重新路由框架，能够在链路失效后快速计算恢复路径。 创新点在于利用卫星相位信息构造相位基准目标，设计出 PB‑FRR 算法实现 O(N) 预处理与查询，显著降低计算延迟并保持较低的路径误差。 主要技术包括相位预处理、前向成本与前驱表存储、基于相位的累积偏移目标以及备份路由查询；在无法找到路径时退回到 Dijkstra 算法。 使用七个真实卫星星座的数据集：Galileo、Globalstar、Celestri、Iridium、Kuiper‑2、Starlink‑a 和 Starlink‑b。 与 Pruned Searching、ReWeave、Dijkstra 等现有方法比较，PB‑FRR 的预处理时间平均不到 0.02 s，查询时间约 2 ms，平均相对误差 4.89%，与 Dijkstra 相比查询时间提升约 79 倍，预处理速度提升超过 7.8×10⁵ 倍。 局限性包括：在极高链路失效率下偶尔需要退回 Dijkstra，导致查询延迟升高；算法假设星座结构为 Walker‑Delta 且相位可事先确定，动态重构或非规则星座时需要进一步研究。

---

## 569. Beating Exhaustive Search for Degree-Bounded Abductive Reasoning

**arXiv ID:** 2612.16815 | [PDF](https://arxiv.org/pdf/2612.16815v1)

**作者:** Victor Lagerkvist `[一作]` (Linkoping University), Johannes Schmidt `[通讯]` (Jonkoping University)

**关键词:** `Artificial Intelligence`

本文研究了在知识库为CNF且变量度数被限制的前提下，命题归纳（abduction）问题的复杂性与算法表现，给出了度数阈值下从可解到NP‑完备再到Σ₂^P‑完备的转折点，并提出了针对任意固定度数D的时间复杂度为c_D^n（c_D<2）的两种算法（暴力枚举与基于分辨式的候选生成），并证明其在特殊情形下可进一步改进（如D=2时1.3247^n）。 创新点在于：①首次把度数作为结构参数，给出完整的复杂性阈值表；②提出了两种算法的并行运行策略，利用度数约束控制分辨式爆炸，从而在理论上实现了相对2的指数基数改进；③在特定度数和约束语言下给出了更快的时间上界。 主要技术包括：参数化复杂性分析（FPT/para‑hardness），分辨式求解与DP消元，度数约束下的SAT求解子程序（利用已知的1.1199^D‑度数SAT算法），以及精细化的运行时间平衡分析。 该工作为理论研究，无实验数据集；所有结果均基于形式化证明与算法复杂度分析。 与传统的全枚举2^n方法相比，提出的算法在度数有限时将指数基数压缩至c_D<2；在D=2时可达到1.3247^n，比一般的2^n或3^n显著更快；在D=3至7时给出具体的c_D值（约1.69–1.99）。 局限性：仍为指数级算法，不能消除指数复杂性；算法依赖于已有的度数受限SAT子程序，若这些子程序无法进一步加速则整体改进受限；在某些约束语言（如非CNF）未给出完整阈值与算法；并且对实际大规模实例的可行性尚未通过实验验证。

---

## 570. Grog3D: 3D Grounded Generation of Complete Scenes from Sparse Views

**arXiv ID:** 2612.16782 | [PDF](https://arxiv.org/pdf/2612.16782v1)

**作者:** Chinmay Talegaonkar `[一作]` (Reality Labs, Meta), Tom Monnier `[通讯]` (Reality Labs, Meta)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Point Cloud` `Mesh`

本文提出一种将稀疏视图的前向 3D 重建（VGGT‑Ω）与基于体素的 3D 生成器（TRELLIS.2）相结合的框架，能够从少量未标定图像生成完整且纹理化的场景网格。 核心创新包括：①在训练阶段通过与重建器对齐的目标数据纠正生成器的物体中心偏差；②引入点到体素的编码器，利用局部交叉注意力将大量点云信息高效注入体素特征；③支持多视角条件和分块生成，提升对大场景的细节保持和完整性。 技术栈包括：VGGT‑Ω 前向重建器、TRELLIS.2 体素生成器、Diffusion Transformer（DiT）与 DINOv3 图像编码器、局部点‑体素交叉注意力、相机嵌入、ICP 对齐、以及基于多视角与单视角的训练与推理流程。 训练使用约 120K 条合成场景对（SAGE、Infinigen 及内部合成集合），评估采用 SCRREAM、ScanNet++（室内）和 Tanks & Temples（室外）三大基准。 与现有多视角与单视角方法（GenRecon、VolFill、Surflo、World Tracing 等）比较，本文在多视角下的 F1 分数始终领先，在单视角下也与专用单视角方法持平或优于；在 Tanks & Temples 上实现了 30–60 秒/场景的高速推理。 局限性包括：在室外场景仍存在明显几何孔洞；生成的网格为单一整体，缺乏对单个物体或组件的分离；在复杂遮挡或极少视角时完成效果仍有限。

---

## 571. Benchmarking Discriminative Fine-Tuning vs. Generative In-Context Prompting for Nepali Named Entity Recognition on the EverestNER Corpus

**arXiv ID:** 2612.16916 | [PDF](https://arxiv.org/pdf/2612.16916v1)

**作者:** Ujjwal Nepal `[一作]` (Independent Researcher), Samir Khanal `[通讯]` (Independent Researcher)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text`

对比细粒度监督微调的多语言BERT编码器与大规模生成式LLM在尼泊尔命名实体识别（EverestNER）基准上的性能，并提供严格的实验、统计显著性、延迟与成本评估； ①首次统一对比判别式与生成式两大范式在低资源Devanagari脚本下的NER；②提出严格的JSON解析+贪婪最长匹配投射协议；③对token化碎片化与错误类型进行定量与定性拆解；④提供可复现的分区与API成本审计； 使用BERT类Encoder（XLM‑RoBERTa、mBERT、DistilBERT）微调；使用生成式LLM（Llama 3.3 70B、Qwen 2.5 72B、GPT‑4o‑mini、Llama 3.1 8B）进行0/5/10‑shot in‑context prompting；采用bootstrap CI、Holm‑Bonferroni显著性检验、tokenization fertility分析、latency & API成本测量； EverestNER尼泊尔新闻文本数据集，共13,848句训练、2,078句测试、3,167实体；采用70/15/15随机划分； 采用CoNLL strict实体F1、置信区间与成对bootstrap显著性检验进行对比；细粒度编码器显著优于LLM，XLM‑RoBERTa 90.01% F1；生成式最高为69.01%（5‑shot）；轻量DistilBERT 80.89% F1，训练时间仅13.3 min；LLM成本高、延迟慢，8B模型在10‑shot时退化； 仅新闻域、缺少独立验证集、分区未去重导致少量重叠、单轮prompt且未显式注释规范、对非正式社交媒体文本未评估、LLM未微调、API延迟与成本随时间波动。

---

## 572. Agentic Fault Analysis: Autonomous Key Recovery on Cryptographic Devices

**arXiv ID:** 2612.16737 | [PDF](https://arxiv.org/pdf/2612.16737v1)

**作者:** Xhani Marvin Saß `[一作]` (Technical University), Jean-Pierre Seifert `[通讯]` (Technical University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought`

本文展示了利用大型语言模型（LLM）驱动的自动化代理，在物理硬件上执行完整的故障注入攻击，从而成功恢复八种加密算法（共18个固件/硬件实现）的主密钥。 创新点在于：①首次实现了LLM完全自主的故障分析流程（从参数搜索到密钥恢复）；②展示了该方法在多种实现（固件/硬件）和多种算法（SPN、Feistel、ARX、Sponge）上的广泛适用性；③突破了传统冗余计数器防御，证明了多重故障注入可以绕过时序冗余。 使用技术包括：Claude Opus 5.5/4.8、GPT‑5.6‑Sol LLM 代理；AgentLab 平台（抽象化 oracle、fault‑injection 硬件、沙箱执行）；Python 交互式脚本；符号求解器（Z3、Sympy）用于差分/统计分析；多轮实验与资源监控。 数据集为 8 种加密算法（AES‑GCM、ARIA、Kalyna、Kuznyechik、SM4、Camellia、Speck、Ascon）在 STM32F3 固件和 Artix‑7 硬件上的 18 个实现；每种实现分别在 10 个实验实例、50 次运行预算下评估。 与现有研究对比，本文在所有 8 算法上实现 100% 的主密钥恢复；相比之下文献中仅有 3 篇论文实现物理主密钥恢复。成功实验共 486 次，平均成本仅数美元，平均主动时间 10–30 分钟；对冗余 SM4 的突破率为 12/20，表明在常见防御下也能成功。该方法在“黑盒”信息缺失时仍能恢复，但成功率和成本会显著下降。 局限性包括：① 物理壁（故障可观测性差导致失效）；② 代数壁（求解器资源不足导致无法把轮密钥恢复为主密钥）；③ 信息壁（缺乏算法/实现信息时识别失败）；④ 政策壁（LLM 提供商可能拒绝执行任务或限制访问）；⑤ 仍需要物理访问与硬件准备；⑥ 对高性能、实时或被检测的设备的适用性尚未验证。

---

## 573. CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies

**arXiv ID:** 2612.16912 | [PDF](https://arxiv.org/pdf/2612.16912v1)

**作者:** Jinhe Tang `[一作]` (University of Sydney), Weiming Zhi `[通讯]` (University of Sydney)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Graph Neural Network` `Reinforcement Learning` `Agentic AI` `Graph` `Video`

利用编码代理生成的程序作为临时脚手架，指导强化学习训练教师，然后通过知识蒸馏训练学生，使其能够在真实移动双手机器人上零-shot执行多种抓取、插接、搬运等任务。 创新点包括：①用程序产生的中间状态作为重启点并提供部分动作指导；②在教师训练中加入摄像头可见性奖励与姿态噪声模拟；③采用 Q‑filter 仅在教师的动作更优时模仿；④结合 DAgger 让学生在自身轨迹上获得纠正演示；⑤实现从模拟到真实机器人的零-shot 迁移。 技术方法：Graph‑as‑Policy 程序合成、MuJoCo+Isaac‑Sim 仿真、FlashSAC/FastTD3 强化学习、自动域随机化（ADR）、行为克隆 + DAgger、视觉观测蒸馏、Q‑filter、摄像头视角奖励。 数据集：作者自建的10个多步抓取、插接、搬运等仿真任务，包含不同初始配置与物理随机化；实验还使用同一平台的真实移动双手机器人。 与单一演示、仅重启、无 Q‑filter、无程序指导等方法对比，教师在10个任务中的平均成功率从 21.9%（原始程序）提升至 97.8%；学生在随机化条件下的成功率从 60.7%（BC）提升至 84.2%，在真实机器人上从 63.9%（BC）提升至 86.9%。学习速度显著加快，程序 scaffolds 在大多数任务中大幅减少训练步骤。 局限性：需要手工设计任务与场景；对极端视觉遮挡或动态环境的鲁棒性未全面评估；程序在离开预期路径时仍可能失效；真实世界部署仍受相机标定与感知误差影响，进一步提升需要更完善的域随机化与感知鲁棒性。

---

## 574. Simulator-Based Machine Learning for Picking Up and Manipulating Tangled Wires

**arXiv ID:** 2612.16904 | [PDF](https://arxiv.org/pdf/2612.16904v1)

**作者:** Masataka Goto `[一作]` (Integral Japan), Jad Tarifi `[通讯]` (Integral AI)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Segmentation` `Data Synthesis` `Convolutional Neural Network` `Image`

本论文通过基于模拟器生成的数据训练机器学习模型，开发了一个双机器人协作的抓取与组装系统，能够高效识别并挑取解结的电线，插入接头并挂钩，完成完整的电线组装流程。 创新点包括：①使用物理模拟器生成高变异的电线RGB‑D数据集；②设计双指离散功能的抓手；③采用双机器人协作并在单一视角下实现抓取点与姿态识别；④在同一系统内实现从识别、抓取到插接和挂钩的端到端操作。 技术手段包括：物理软体模拟、NURBS路径生成、域随机化的RGB‑D渲染、DeepLab v3+网络用于抓取点与姿态预测、MSE、Focal Tversky、Dice+BCE等多任务损失、双机器人编程与协作控制。 数据集为模拟生成的含RGB、深度、ID、掩码、取向热力图的10帧序列共500张样本，主要通过随机生成1–10条NURBS电线路径并进行软体碰撞仿真得到。 实验对比：在仿真样本上，抓取点正确率496/500，平均角度误差0.10 rad；在真实场景中，抓取点正确率50/50，最佳电线选择35/50；端到端组装10次实验中，最佳电线挑选8/10、完整组装7/10，总时长约2 min 11 s，表现出较高的实用性。 局限性：在电线高度拥挤或并行交错时识别效果下降；缺乏失败检测与重试机制导致传递与挂钩失败；仅使用单视角图像，难以充分感知三维拓扑；未来需引入多视角学习与更鲁棒的传感器融合。

---

## 575. Multidimensional Scaling by Stochastic Gradient Descent

**arXiv ID:** 2612.16898 | [PDF](https://arxiv.org/pdf/2612.16898v1)

**作者:** Daniel Hangan `[一作]` (Technical University of Munich), Jacob Miller `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Image` `Text`

本文提出了基于随机梯度下降（SGD）的度量多维尺度分析（MDS）优化器，包括完整迭代（Full‑SGD）和预算块迭代（Block‑SGD）两种变体，并将其作为开源、兼容 scikit‑learn 的实现。 创新点在于：① 用 SGD 直接最小化 MDS 的应力函数，在保持或提升嵌入质量的同时显著加速；② 通过固定线性预算 k·N 的块式更新（Block‑SGD）把每个 epoch 的运算规模降至 O(k·N)，实现了对大规模（上万点）数据的可扩展性；③ 引入基于经典 MDS Gram 矩阵的 `strain_2` 预测指标，提前判断预算是否足够，帮助自适应选择 k。 核心技术包括：随机梯度下降更新（按配对梯度移动点），自适应学习率调度（指数到调和衰减），块式随机采样（在随机块内计算 m² 对应的距离并多次更新），以及基于谱分解的 `strain_2` 预测。 实验使用了 17 个小规模基准数据集（来自 Espadoto 等 18 数据集，除 ORL），以及 8 个大规模数据源（N=10k–100k，包含 CIFAR‑10、Fashion‑MNIST、PatchCamelyon、MNIST、AG News 等）。 与 SMACOF、SQuaD‑MDS、Enhanced Force‑Scheme、Pivot MDS 等方法对比：在小数据集上，Full‑SGD 以 0.44× 的运行时间获得平均 -6.3% 的应力（比 SMACOF 更低）；Block‑SGD 在 k=200 时以约 0.17× 的时间获得 0.9% 的应力提升，且在 50k 点时可在 20 秒内达到 1–2% 的最佳应力；SQuaD‑MDS 与 Pivot MDS 速度快但应力明显更高；EFS 在多线程下最快但单线程慢于 Block‑SGD。 局限性包括：算法是串行实现，无法利用多核加速；缺乏严格的单调性保证；块式更新会导致更新相关性，影响理论方差分析；仅评估 2 维、欧氏距离、均匀权重和随机初始化；未探索自适应学习率、非均匀权重或更大维度的情况。

---

## 576. TimeResGS: Temporally Resamplable 4D Gaussian Splatting for Volumetric Video

**arXiv ID:** 2612.16838 | [PDF](https://arxiv.org/pdf/2612.16838v1)

**作者:** Guoqing Zheng `[一作]` (Changchun Institute of Optics, Fine Mechanics and Physics, Chinese Academy of Sciences), Yebin Liu `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Gaussian Splatting` `Video` `Time Series` `Benchmark`

构建了一种可在任意时间点和视角下进行渲染的四维高斯表示，支持低帧率多视角视频的时间插值与新视角合成。 引入多局部规范锚点与时间条件运动场实现非线性连续运动建模，采用可学习的Beta核透明度控制实现局部可见性、快速衰减；并配合时间正则化防止原子终止过短。 使用HexPlane多分辨率特征平面编码、轻量MLP运动解码、Beta核透明度函数、基于3D高斯光栅化的渲染、以及SharpTimeGS等扩增策略。 在Neural3DV、SelfCap、ENeRF-Outdoor三大基准数据集上训练与评估。 与4DGS、FreeTimeGS、SharpTimeGS（新视角时间插值）、4DSloMo（异步采样）以及MoMo、FCVG（单视角帧插值）对比，取得PSNR、SSIM、LPIPS等指标最高或最优水平，显著提升运动精度与时间连贯性。 对极端稀疏视角或极快运动的鲁棒性仍有限，插值质量可能略逊于密集采样场景。

---

## 577. What to Follow in In-Context Imitation Learning

**arXiv ID:** 2612.16879 | [PDF](https://arxiv.org/pdf/2612.16879v1)

**作者:** Xianjie Dai `[一作]` (Korea Advanced Institute Of Science And Technology), Jian Ding `[通讯]` (King Abdullah University Of Science And Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Reinforcement Learning` `Video` `Text`

本文通过设计一个名为OFL的新基准，探究ICIL模型在演示中的对象和位置提示下的偏好。 创新点在于将对象和位置两个提示分离，构建匹配、对象跟随、空间跟随三种测试，并通过重配对揭示ICIL行为。 采用六种ICIL策略（ICRT、ICLR、BPP、ContextFlow、Instant‑Fold、IMOP以及GPT‑Policy），并通过训练不同配对、加入模式标记、语言指令或双演示来实现多种指令输入。 使用基于LIBERO的三套任务（Placement、Pouring、Insertion）在三种泛化层级（L1、L2、L3）生成的记录集。 比较方法为在Match、Object‑follow和Spatial‑follow三种测试下计算成功率；结果显示匹配训练的模型倾向于跟随位置，重配对后可转向对象，而统一模型在给予信号时可同时实现两种跟随，性能差异随任务和策略而异。 局限性包括仅考虑对象与位置两种提示，使用模拟任务导致抓取与跟随混淆，且模型未真正利用演示中的对应关系。

---

## 578. MiDiVLA: Pretraining Vision-Language-Action Models with Multi-Scale Decoupled Latent Actions from Internet Videos

**arXiv ID:** 2612.16918 | [PDF](https://arxiv.org/pdf/2612.16918v1)

**作者:** Weiyu Zhao `[一作]`, Xiangyang Ji `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Representation Learning` `Transformer` `Vision Language Model` `Auto Encoder` `Video` `Text` `Image`

本文提出 MiDiVLA，一个从未标记的 Internet 视频中学习潜在动作的框架，并利用这些潜在动作对 Vision‑Language‑Action（VLA）模型进行预训练，随后在有限的机器人数据上进行微调。 创新点在于：① 将多尺度量化模型的最粗尺度设为动作瓶颈，并通过衰变约束迫使所有关键信息集中于此；② 引入时间合成分支，要求相邻的动作瓶颈能够线性组合预测多步转移，从而保证动作瓶颈学习可重用的、与外观无关的转移动力学；③ 通过上述结构实现了无需外部运动估计器的纯视频预训练。 使用的主要技术包括多尺度残差量化（MSRQ）+ VQ‑VAE、动作瓶颈的衰变损失、时间合成损失、以及在 VLA 预训练中使用的自回归语言视觉编码器和 VQGAN 视觉分词器。 预训练数据集：Something‑Something V2、EgoDex、BridgeData V2；评估数据集包括 LARY、SimplerEnv 以及真实 Franka 研究 3 机械臂上的四个指令驱动任务。 在所有基准上与 LAPA、UniVLA 等现有方法比较，MiDiVLA 在 LARY 的语义/物理探针中平均提升约 30%（语义）和 8%（物理），在 SimplerEnv 的成功率从 52.1% 提升到 64.6%，在真实 Franka 任务中的平均成功率从 38.7% 提升到 61.7%。 局限性：实验仅在固定的量化层级（3~5 级）下进行，且仅在少数机器人平台和任务上验证；对更大规模、多样化视频分布以及更广泛的机器人体系结构的可推广性仍待进一步探索。

---

## 579. REVEAL: Agentic In-Hand Manipulation for Visual Exploration

**arXiv ID:** 2612.16866 | [PDF](https://arxiv.org/pdf/2612.16866v1)

**作者:** Jiaju Yin `[一作]` (HKUST), Renjing Xu `[通讯]` (HKUST)

**关键词:** `Robotics` `Pose Estimation` `Depth Estimation` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Image` `Point Cloud` `Multimodality`

提出了一种名为 REVEAL 的机器人手部主动视觉探索框架，能在抓握中通过自主决定观察角度、读取视觉标记并绑定目标，最终实现语言指令对应的手部姿态呈现。 创新点包括：
• 将主动视觉与抓握控制分离成慢速语义决策与高速几何估计两层；
• 通过“目标绑定”将语言目标映射到可执行的运动技能；
• 引入基于 RGB‑D 的遮挡鲁棒姿态估计网络和教师监督的本地控制器，确保在等待 LLM 回答期间手部保持稳定；
• 通过对比实验验证了探索策略和等待控制的必要性。 使用的技术包括：
• 语言模型驱动的视觉推理（Hosted VLM 处理指令与图像，生成检查与绑定指令）；
• 视觉–深度融合的点云‑图像姿态估计网络；
• 目标嵌入投影与循环神经网络的运动政策；
• 教师‑学生策略学习与 DAgger 风格的局部控制器训练；
• 实时控制环节中的等待/执行两阶段策略。 使用的数据集：
• 6 种仿真对象（立方体、骰子、鸭子、刺猬、球体、牛奶盒），每个对象六个标记区域；
• 4 种真实物理对象（立方体、骰子、球体、鸭子）配合 Revo3 手和 RealSense D405 摄像头；
• 训练与评估均采用 RGB‑D 视图，使用 1,024 点云与分割图像。 与基线（Rule、Fine‑tuned、Fine‑tuned+ctrl）对比：
• 在 6 种对象上，REVEAL 的平均成功率在原始与更改目标映射下分别为 90% 及 85%，而最强基线仅 65%–70%；
• 物理实验中 REVEAL 达到 87.5% 的成功率，领先基线约 20%；
• 通过控制实验显示，加入本地等待/执行控制可将掉落率降低 30%，而探索策略使成功率提升 10% 左右。 限制：
• 仍受手指遮挡强度影响，姿态估计在 >50% 覆盖率时显著退化；
• 依赖托管的 LLM，推理时间为秒级，需本地控制器补偿；
• 透明、反射或柔性物体的标记难以识别；
• 未加入触觉反馈，导致在高速旋转中偶尔掉落。

---

## 580. EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents

**arXiv ID:** 2612.16826 | [PDF](https://arxiv.org/pdf/2612.16826v1)

**作者:** Nicholas Kluge Corrêa `[一作]` (Lamarr Institute for Machine Learning and Artificial Intelligence), Aniket Sen `[通讯]` (Rheinische Friedrich-Wilhelms-Universität Bonn)

**关键词:** `Artificial Intelligence` `Retrieval` `Agentic AI` `Retrieval-Augmented Generation` `Chain-of-Thought` `Prompt Engineering` `Text` `Benchmark`

创建了名为 EvidenceQuest 的工具使用代理评测基准，包含 120 个巴西葡萄牙语数字答案任务，并提供冻结快照、确定性评分器和可复现的 harness。 提出四项评估准则（能力隔离、评估可验证、评分器可靠性、环境可复现），构造 Task Weaving 方法以确保任务需要多跳推理；实现无 LLM 判决的确定性评分器，并提供完整的离线快照以消除外部搜索干扰。 使用工具调用框架（Python sandbox + 7 种检索工具）、基于规则的任务构建与闭包书测试、确定性类型化评分器、BM25 检索、固定版本快照服务器、多步 agent loop、自动化 harness、离线与在线双模式。 120 个任务取自 IBGE（62%）、葡萄牙维基百科（30%）、Crossref（8%）和 arXiv（<1%），所有数据公开且可追溯。 在本地冻结环境下对 26 个模型进行三次尝试，报告准确率、pass@3、pass∧3；与闭包书、实时搜索对比；结果从 0% 到 99.2%，顶尖模型达 99.2%，闭包书低至 2.7%；实时搜索不稳定导致差异，分层评估显示强模型在多跳表达式任务表现最好。 仅限数值答案、仅覆盖巴西葡萄牙语、任务量 120、未覆盖非结构化答案、潜在泄漏未完全消除、快照固定时间可能过时、对搜索 API 依赖仍存在、模型规模差异导致结果难以归因、评估仅基于单一代理框架和 prompt。

---

## 581. M-EAX: Matrix-Based Edge Assembly Crossover for Hierarchical Replenishment Routing

**arXiv ID:** 2612.16852 | [PDF](https://arxiv.org/pdf/2612.16852v1)

**作者:** Jun Zhang `[一作]` (Hanyang University ERICA Campus), Eui Jeong Kwak `[通讯]` (Hanyang University ERICA Campus)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Graph`

提出了一种面向国家物流的分层多次补给路线规划问题，并针对该问题设计了基于矩阵的遗传算法（M‑EAX）。 创新点在于：①证明补给成本取决于行驶方向且无法拆解为弧成本，导致传统GA‑EAX失效；②提出使用后继矩阵表示种群、指针倍增求解有向AB循环、批量子路合并与补给解码，从而实现高效且并行的交叉与评估；③给出算法复杂度与收敛性分析。 采用了矩阵化的后继表示、指针倍增（O(log n)）求AB循环、批量子路合并、同步批量解码与基于熵的选择，以及与传统GA‑EAX、ALNS、MACO、GA‑LS、HGS‑R等对手的对比实验。 使用韩国100城市与更大规模（KR‑SGG、KR‑CAP、KR‑DONG、pr1002、fnl4461）实例，数据来源为2026年人口统计与行政区划。 与传统GA‑EAX的两阶段方法、ALNS、MACO、GA‑LS、HGS‑R等方法比较，M‑EAX在100城市实例上平均比两阶段方法短21.6%、比ALNS短2.2%，与HGS‑R在平均值上相当但方差更小；在大规模实例中，M‑EAX显著降低了需要的补给 detours，尤其在KR‑DONG等高补给需求实例中优势更为明显。 局限在于：①仅使用贪心补给解码，无法保证对完整补给问题最优；②大规模实例仍受限于单核心实现，GPU加速未实现；③多车辆/多中心仅通过替换解码器实现，未在交叉中直接处理多仓库；④算法对解码器的依赖导致若解码器更改需重新验证。

---

## 582. On the power of additive branching in affine higher-order recursion schemes

**arXiv ID:** 2612.16921 | [PDF](https://arxiv.org/pdf/2612.16921v1)

**作者:** Lê Thành Dũng Nguyên `[一作]`, Camille Noûs `[通讯]` (Cogitamus)

**关键词:** `Logic in Computer Science`

研究了多重-加性高阶递归方案（MAHORS），证明了在多重字母表约束下它们只能生成正则树，并构造了一个不可安全的MAHORS生成Urzyczyn语言。 首次给出纯语法证明MAHORS在多重字母表下与order-0 HORS等价；并首次证明存在不可安全的MAHORS，展示了安全性与类型约束之间的严格区分。 采用线性逻辑的仿射类型系统、λ-演算的正则化、Böhm树逼近、纯语法计数论证以及对前缀代码的归约模拟。 无实验数据，所有证明均为形式化推导。 通过理论比较：与已知的安全HORS及线性HORS的表达力对比，证明其表达范围相同或严格超出；未涉及实现性能评估。 证明仍为初步论证，细节尚待完善；仅考虑了特定的添加字母表类型，未探讨更广泛的安全性条件；缺乏实验验证。

---

## 583. SportsMM: A Sports Multimodal Understanding Benchmark with Controller-Augmented Reasoning Agent

**arXiv ID:** 2612.16825 | [PDF](https://arxiv.org/pdf/2612.16825v1)

**作者:** Shijie Zhang `[一作]` (Chongqing University), Lei Zhang `[通讯]` (Chongqing University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Image` `Text` `Multimodality` `Benchmark`

提出了SportsMM多任务体育多模态理解基准和Controller-Augmented Sports Reasoning Agent（CASRA）框架，能在六种体育相关任务上实现精细化认知与推理。 创新点在于：1）构建统一的跨运动、跨任务基准；2）设计可动态组合的六大推理模块；3）引入外部知识检索与控制器，实现零训练的自适应推理链。 主要技术包括多模态大型语言模型（MLLM）共享参数、模块化推理（Evidence、Relation、State、Entity、Rule、Target）、动态控制器（CoT+STOP）、检索增强生成（RAG）以及外部知识库检索。 使用自建SportsMM数据集（9,109张图像，10,101个任务注释，覆盖8种运动和6个任务）作为主测；在公开SportR基准上验证跨域泛化能力。 与多种闭/开源MLLM、CoT、ReAct、Plan‑and‑Execute等方法对比，CASRA在VQA、REC、RES、计数、全局/区域字幕等六项任务上均显著提升，整体性能比基线提升约10–15%，并在SportR上保持优势。 局限性包括：仍依赖预训练MLLM的参数表达能力，推理深度受限于模块设计；SportsMM数据规模虽大但覆盖范围仍有限；对极端视觉场景与长文本推理的鲁棒性待进一步提升。

---

## 584. Toroidal Graph Drawing by Stochastic Gradient Descent

**arXiv ID:** 2612.16877 | [PDF](https://arxiv.org/pdf/2612.16877v1)

**作者:** Jacob Miller `[一作]` (Technical University Of Munich), Stephen Kobourov `[通讯]` (Technical University Of Munich)

**关键词:** `Machine Learning` `Graph` `Benchmark`

提出并实现了一种在平坦环面（torus）上进行多维尺度分析（MDS）的算法，能够同时学习顶点坐标和环面几何（尺寸、形状），从而为图数据提供拓扑感知的二维可视化。 创新点包括：① 将测地（geodesic）距离纳入压力函数并直接优化；② 让环面尺寸、比例和倾斜角度成为可学习参数；③ 开发环面拉普拉斯特征映射（Torus Laplacian Eigenmaps）作为智能初始化；④ 在优化过程中使用 Lagrange–Gauss 归约简化距离计算，显著提升效率。 采用的技术有：多维尺度分析（MDS）/SMACOF、随机梯度下降（SGD）、拉普拉斯特征映射、Lagrange–Gauss 归约、图相似度度量、Python/Numba 高性能实现、scikit‑learn 接口。 实验数据集包括：生成的 1000 个 Stochastic Block Model（SBM）图、1000 个欧氏与环面几何随机图（GRG）、1039 个 SuiteSparse 真实图；真实案例数据为 Yoda‑Bulldog 图像集和大鼠 grid‑cell 活动数据。 与 Euclidean MDS、Chen 等人的环面绘图算法以及 TorusMDS 的多种模式（正方形、矩形、平行四边形）对比。结果显示：在已知环面结构的图上，TorusMDS 在测地压力、簇分离、边交叉等指标上普遍优于对手；在欧氏 GRG 上表现略逊；在 SuiteSparse 集合中能够恢复部分环面结构。运行时间方面，TorusMDS 在大多数规模下比对手更快，尤其是结合快速测地距离计算的实现。 局限性：① 评估仅基于测地压力，缺乏针对环面可读性的用户研究；② 对非环面图可能陷入局部最小导致不必要的包装，导致压力高于欧氏基线；③ 未实现最佳平移选择，可能影响可视化清晰度；④ 距离预处理（最短路）仍占用显著时间，限制大规模应用；⑤ 学习过程有时会产生与欧氏相同的布局，难以区分。

---

## 585. MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature

**arXiv ID:** 2612.16907 | [PDF](https://arxiv.org/pdf/2612.16907v1)

**作者:** Ehsan Qader `[一作]` (HSE University), Denis Derkach `[通讯]` (HSE University)

**关键词:** `Information Retrieval` `Retrieval` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Tabular` `Graph`

提出了MatScout框架，分离文献检索、结构化提取、聚合验证与针对性修复，以实现基于证据的材料属性提取。 通过证据驱动的多阶段流程与分离评估，展示检索质量与结构完整性不必然等同于数值可靠性，并引入目标修复提升字段覆盖率。 使用领域适配的LLM（如Llama-3/ChatGPT-5.6）进行基于JSON schema的提示式提取，检索通过Semantic Scholar Graph API+OpenAlex实现无模型排序，后期采用确定性验证与LLM修复。 在22个手工标注的晶体与二维材料（14属性schema）上进行提取评估，并在4个X2DB选定的二维材料上构建12条检索查询的手工判定检索基准。 与GPT-5.6外部参考和检索排名基准相比，Manual+Repair取得88.3%覆盖率、56.8%数值准确率；Search+Repair覆盖率66.9%但准确率仅23.5%；检索端Hit@1 91.7%、MRR 0.958、nDCG@10 0.915，显示检索优秀但提取仍有差距。 数据集规模有限、检索仅评估到文档发现阶段、LLM可能产生不一致或缺乏实验/计算上下文的数值，缺乏完整的文献获取、解析与真实性检查机制。

---

## 586. StackEvolve: Autonomous Optimization of AI Systems with Coding Agents

**arXiv ID:** 2612.16914 | [PDF](https://arxiv.org/pdf/2612.16914v1)

**作者:** Haoyu Zheng `[一作]` (Meituan LongCat Team), Wenqiao Zhang `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

开发了一种目标无关、验证优先的框架 StackEvolve，结合多代理异步探索和四门冻结验证核心，实现了分布式 AI 训练和多 GPU 推理系统的自治加速。 创新点在于将冻结的四门验证核心与文件作用域租约、多阶段微探针、Empirical‑Bayes 顺序门控、全步骤回滚等技术融合，确保在共享基础设施漂移和多阶段回归环境下安全、可重复地发现跨平台可迁移的系统优化。 采用了多代理异步并发、文件租约协调、微探针诊断、AB/BA 同机配对基准、Empirical‑Bayes 先验降方差门控、全步骤回滚、静态 AST 检查、分阶段归因、FP8/MTP 等硬件与软件优化。 主要使用 Qwen3.5‑35B‑A3B 与 Qwen3.5‑9B 的长上下文 RL 训练、200 步数学 RL 评估以及标准 65K 推理工作负载（SWE‑65K、AIME、HMMT 等）进行验证。 通过同机 AB/BA 轮询配对基准并结合 Empirical‑Bayes 门控与全步骤回滚，对 8‑GPU 262k 上下文 RL 训练实现 2.32× 整体加速（3.81× 非环境阶段），在推理场景中实现 1.214× 速度提升；在 200 步数学 RL 上加速 1.65×，均保持与基线相同的学习与精度。 局限性包括受单机 8‑GPU 环境约束，难以直接验证多节点互连、不同硬件异构以及更大模型的迁移；冻结验证核心对动态协议与模型规模的适应仍需手工适配。

---

## 587. C$^{3}$-Edit: Rethinking Complex Instruction-Guided Image Editing across Scenes, Constraints, and Compositions

**arXiv ID:** 2612.16893 | [PDF](https://arxiv.org/pdf/2612.16893v1)

**作者:** Peiyuan Zhang `[一作]`, Xue Yang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Transformer` `Large Language Model` `Diffusion model` `Agentic AI` `Vision Language Model` `Image` `Multimodality` `Benchmark`

构建了 C3-Edit Bench 评测基准，并提出了基于场景、约束、组合三维度的复杂度定义，进一步实现了无训练的 C3-Edit Agent，显著提升复杂图像编辑的准确性和一致性。 创新点在于提出三维度复杂度体系并用原子检查表和区域解耦视觉一致性评估评测复杂编辑任务，同时设计了多策略探索、可验证渐进修复与源像素锚定三大模块的代理框架。 采用多模态大型语言模型 Gemini 3.1 Pro/3.8 Flash 进行规划与验证，结合扩散模型 Qwen-Image-2.1-Turbo 进行编辑，使用 SAM2 进行实例分割，以及自动化检查、局部修复和边缘融合等技术。 利用 MS COCO、OpenImages、Unsplash、DOCCI、SA-1B 等真实图像以及 ShareGPT-4o-Image、OpenGPT-4o-Image 等合成图像，最终收集 1,300 个覆盖四个难度级别的编辑任务。 与 21 种闭源、开源及代理编辑模型在四个难度级别上比较，使用 ISR、SIA、TAP、PSNR、SSIM 等指标评测，结果显示 GPT Image 2 在 ISR 上领先但 SIA 较低，C3-Edit Agent 在严格指令准确率和非目标一致性方面接近顶尖闭源模型。 限制在于仍难在极端复杂任务中实现全部指令满足，模型对多步骤操作的误差累积导致内容漂移，且评测仍依赖大型语言模型判断，存在一定主观性。

---

## 588. MemCtrl: Do users have control over their agent's memory?

**arXiv ID:** 2612.16892 | [PDF](https://arxiv.org/pdf/2612.16892v1)

**作者:** Yao Tong `[一作]` (National University of Singapore), Reza Shokri `[通讯]` (National University of Singapore)

**关键词:** `Computers and Society` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

本文提出并构建了MemCtrl基准，用以评估个性化AI助手在面对用户记忆控制指令时的行为，探讨用户对助手记忆的可控性； 创新点在于：①首次将记忆控制定义为三类自然语言指令（不存储、删除、暂时忽略）；②设计端到端评估框架，关注信息在后续输出中的出现；③通过失败分析揭示了控制失败的根源，并给出两条设计准则； 采用的技术包括：LLM（GPT‑5.6‑luna）生成会话与控制指令、LLM判定真值的验证器、内存系统的 add/update/delete 操作、对话回放与探针查询、以及对比基线的 in‑context 与 CLM； 使用的数据集：ShareChat中提取的131条控制指令的真实对话示例（用于说明需求）以及基于PersonaHub与自定义生成的128个多轮会话，覆盖10个日常任务场景，生成的1,085个多选题探针； 比较方法：对8个内存系统与2个生产聊天机器人分别在三类控制指令下执行记忆控制评估，计算控制度J（控制率–过度限制率）。实验表明，所有系统均无法达到高效益与高控制的理想区间，平均J在-0.3到-0.02之间，显示控制失败； 局限性包括：①基准仅评估记忆内容在输出中的出现，未直接检视内部内存状态；②实验依赖特定LLM版本与实现细节，可能无法完全泛化；③缺乏对跨语言与更复杂指令的系统化评估；

---

## 589. Large Language Models in Historical Studies: From Short Answer Scoring to Subject Indexing

**arXiv ID:** 2612.16875 | [PDF](https://arxiv.org/pdf/2612.16875v1)

**作者:** Georg Hofmann `[一作]` (University of Augsburg), Annemarie Friedrich `[通讯]` (University of Augsburg)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Text`

构建了基于Gnomon Bibliographic Database的多语言历史学主题索引自动化评测基准，针对大规模受控词汇和稀疏标签分布的挑战进行研究。 首次提出此类针对历史文献的主题索引基准，并系统评估大型语言模型（LLM）在该领域的可靠性与局限性。 使用大型语言模型（如ChatGPT、BERT等）以及传统机器学习分类器和数据增强技术进行实验。 数据来源为Gnomon Bibliographic Database中的多语言历史学文献，包含丰富的受控词汇标签。 将LLM方法与传统分类器和规则基方法进行对比，实验表明LLM在标签召回率和整体准确率上略有提升，但在极稀疏标签上仍显不足。 主要限制包括文本元数据稀缺导致的上下文信息不足、标签分布极度不平衡以及多语言处理中的语义歧义，使得LLM对罕见标签的识别效果不佳。

---

## 590. Preserving Open-Vocabulary Semantics in Binary Head One-Stage Detectors

**arXiv ID:** 2612.16873 | [PDF](https://arxiv.org/pdf/2612.16873v1)

**作者:** Baichen Fan `[一作]` (Tongji University), Bin He `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Contrastive Learning` `Vision Language Model` `Image`

提出了一种能够在低精度（1-bit）条件下实现开放词汇目标检测的轻量级一阶段检测框架DASH，结合了轻量级交叉交互头和密集语义对齐蒸馏； 创新点在于同时从网络架构和蒸馏目标两方面进行协同设计：使用局部-通道-全局交互的轻量级检测头和基于InfoNCE的密集语义对齐，使得在二值化条件下仍能保持近似全精度的语义排名； 采用了二值神经网络技术、轻量级交叉交互头（局部卷积、通道变换、减法向量注意力）、密集InfoNCE蒸馏、CLIP视觉‑语言对齐、1‑bit量化与位打包推理； 在开放词汇COCO（48基类/17新类）和OV‑LVIS稀有类别数据集上进行评估，使用ViT-B/16等视觉骨干； 与全精度基线（CLIPSelf、OV‑FCOS）以及现有OVOD方法进行对比，1‑bit DASH在OV‑COCO上保持97.6%全精度新类AP_50（35.6 AP_50），接近TLDet 36.1；在GPU和ARM设备上均实现显著的推理加速（GPU 1.5×，ARM 3.8×）； 局限性包括：二值化仍导致部分难例定位失效，尤其是部分可见或相邻同类实例；当前仅对检测头实现二值化，骨干和FPN仍为全精度；在极端低精度场景下可能仍需进一步优化或整体二值化。

---

## 591. Self-Rendered Conditioning: Video Diffusion Models Predict the Depth to Control Their Own Camera

**arXiv ID:** 2612.16863 | [PDF](https://arxiv.org/pdf/2612.16863v1)

**作者:** Ahmed Bourouis `[一作]` (Samsung R&D Institute UK), Mete Ozay `[通讯]` (Samsung R&D Institute UK)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Depth Estimation` `Video` `Transformer` `Diffusion model` `Flow-based Model`

提出一种无外部深度估计器的相机控制式视频生成方法，通过视频DiT自身的相机适配器预测深度并渲染第一帧，随后利用遮挡移动物体的渲染帧作为填充输入来生成具有动态物体的连续视频。 创新点在于：1) 让相机适配器同时承担相机控制与深度预测的双重角色；2) 引入Camera-Aware Depth Head与Depth Supervision Loss，使得深度在相机轨迹单位下自洽；3) 动态区域遮罩（Dynamic-Region Masking）在训练与推理中消除移动物体，从而实现相机静止而物体自由运动。 核心技术包括视频DiT（Wan2.1-Fun-InP）与其相机适配器（CA3），轻量级深度头（CDH），深度监督损失（DSL），渲染过程以及动态区域遮罩；整体基于流匹配（flow matching）训练。 在RealEstate10K、DL3DV、OmniWorld和PanShot四个公开数据集上训练，并在同一数据集的四个子集进行测试。 与SCoPE-14B、LingBot-World、Wan2.1-Fun-14B Control-Camera等轨迹条件模型以及Uni3C、Gen3C等渲染基础模型对比，旋转误差下降超过65%，视觉质量（FID、FVD）位列榜首，且在无外部深度估计下的相机轨迹逼近率更高。 局限性包括：依赖第一帧分割器识别移动物体，未覆盖未检测到的移动对象；在相机旋转超过第一帧视角后渲染帧为空，需后续渲染策略；在高度移动相机或视角极端变换时表现不如部分基线。

---

## 592. Learning Instance-Specific Timestep Schedules for Few-Step Diffusion Inverse Problems

**arXiv ID:** 2612.16859 | [PDF](https://arxiv.org/pdf/2612.16859v1)

**作者:** Yujia Wu `[一作]` (University of Electronic Science and Technology of China), Zhaoqiang Liu `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Machine Learning` `Restoration` `Super Resolution` `Diffusion model` `Image`

研究了在有限逆向步骤预算下，为每幅图像实例学习并预测特定的时间步调度，并提出了 LIST 这一实例特定时间步调度器； 通过将时间步调度表示为预定义模板的混合并引入多样性正则化，解决了直接回归易于崩塌且缺乏实例适应性的缺陷； 利用预训练扩散模型、逆向采样、模板混合预测网络以及 LPIPS 与 PSNR 评价指标进行实验； 在 FFHQ 与 ImageNet 两个数据集上，分别针对四种线性逆问题（4×超分、Gaussian 模糊、运动模糊、50% 随机缺失）进行评测； 与默认时间表、LLE 及 oracle 进行对比，在 5–15 NFEs 设定下，LIST 在大多数设置中平均提升 PSNR 0.8–1.6 dB、降低 LPIPS 0.05–0.06，且不增加额外的 NFE； 仍需预训练扩散模型和手工选择模板，缺乏对非线性或未知降噪级别的自适应能力，并且 oracle 作为基准无法直接用于实际部署。

---

## 593. Planopolis: From a Single Layout to a Realistic 3D Urban World

**arXiv ID:** 2612.16851 | [PDF](https://arxiv.org/pdf/2612.16851v1)

**作者:** Sangoh Kim `[一作]` (KAIST AI), Seungryong Kim `[通讯]` (KAIST AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Convolutional Neural Network` `Transformer` `Large Language Model` `Diffusion model` `Flow-based Model` `Image` `Video` `Mesh`

从地面视图的语义和高度图直接生成详细的语义化三维城市网格，并利用该网格驱动视频扩散模型实现逼真的城市景观渲染。 提出一种逐步整合语义条件的三阶段生成框架（Sparse Structure、Voxel Semantics Decoder、Shape Generator 与 Face Semantics Decoder），实现从二维布局到三维网格的完整语义映射，并通过深度+语义控制实现图像生成。 使用 TRELLIS.2 的稀疏体素生成模型、Flow Transformer、3D 卷积解码器、LLM（LoRA）微调、视频扩散模型（Cosmos‑Transfer2.5‑2B）以及深度与语义渲染模块。 训练数据包括 CARLA、Open3DHK、SUM‑Helsinki 三个城市网格数据集，构建 512×512 的语义/高度图；appearance 训练使用 BDD100K、MatrixCity、UAVid 等真实视频和 CARLA 合成视频。 与 MajutsuCity、Map2World 等基线在布局一致性、结构连贯性和语义准确度上进行对比；在 In‑Domain 与 Out‑Domain 评测中均获得更高的 GPT‑评估分数、mIoU 与 mAcc，同时在 CLIP‑IQA/FID 上表现与最先进方法相当或更优。 局限性在于：① 仍依赖高质量的预训练生成器和扩散模型；② 对极端复杂或稀有场景的语义预测仍有误差；③ 训练与推理成本高，需多块 GPU；④ 依赖 OSM 或手工标注的地面语义信息，对非结构化布局的泛化能力有限。

---

## 594. Optimal Query-Distortion Tradeoffs for Matching and Voting

**arXiv ID:** 2612.16854 | [PDF](https://arxiv.org/pdf/2612.16854v1)

**作者:** Georgios Amanatidis `[一作]` (Athens University of Economics and Business), Alexandros A. Voudouris `[通讯]` (University of Southern Denmark)

**关键词:** `Computer Science and Game Theory`

本文研究了在一侧匹配与单胜选问题中，利用有限的价值查询来近似最大化社会福利，并确定了实现常数失真（distortion）所需的最小查询量； 创新点在于证明在两类问题中均需对数量级（Θ(log n)或Θ(log m)）的查询即可实现常数失真，同时给出了随机化机制在匹配问题上的最优失真与查询数的精确关系，填补了长期未解的开放问题； 核心技术包括几何阈值（geometric thresholds）与逐步构造最大匹配、随机阈值偏移、加权前缀搜索（weighted prefix search）以及势能函数（potential function）等方法； 本文为理论工作，无实验数据集； 与此前已知的仅使用排名信息的纯序数机制（失真可高至Θ(n)或Θ(m)）相比，本文提出的机制在仅使用对数次查询的前提下实现了常数失真，且在随机化机制下进一步降低了失真至Θ(log n/log log n)； 局限性包括：对随机化投票机制的最优失真未被完全刻画；研究聚焦于单胜选与一侧匹配，未扩展到多胜选或更一般的社会选择框架；

---

## 595. Mask-Aligned Class Activation Maps for Brain Tumor MRI: A Controlled Evaluation of Localization, Annotation Cost, and Reliability

**arXiv ID:** 2612.16849 | [PDF](https://arxiv.org/pdf/2612.16849v1)

**作者:** Ha Anh Vu `[一作]` `[通讯]` (FPT University), Ha Anh Vu (FPT University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Computational Efficiency` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

针对脑肿瘤 MRI 分类，训练并评估了一种利用肿瘤掩模对齐的解释引导学习方法 MA‑CAM，并在患者级交叉验证中对定位、准确率、注释成本与可靠性进行了系统评估。 创新点在于将能量对齐损失直接作用于 CAM 与膨胀肿瘤掩模，使得解释图与真实肿瘤区域高度一致；并证明仅用 10–25% 患者的掩模（或 bounding box）即可获得近乎全部定位提升，显著降低注释成本。 技术方案包括：轻量级 CNN（MobileNetV3‑Large、EfficientNet‑B0 等）+全局平均池化+线性头生成 CAM；对 CAM 施加掩模膨胀后区域平均的能量对齐损失；评估指标包括 Pointing Game、IoU@k、EBPG、删除实验、置信度校准、FP16/INT8 推理延迟与精度对比。 使用公开的 Figshare 脑肿瘤 MRI 数据集（3,064 切片，233 患者）作为主实验数据集，并在外部 Kaggle 集合（Nickparvar、Bounding‑box）上进行泄漏审计与泛化评估。 通过患者级五折交叉验证与多种对照模型（Baseline、RRR、Deep Ensemble、分割+分类多任务模型）比较，MA‑CAM 在 MobileNetV3‑Large 上将 Pointing Game 从 42.4% 提升至 80.6%（接近 8×8 图的 85% 上限），Macro‑F1 维持在 ≈93.5% 以上；在不同骨干、种子、GPU 与训练方案下保持稳定。注释成本实验显示 10–25% 患者掩模即可恢复 90–97% 的定位提升，bounding box 亦可获得同等效果。 局限性包括：仅在 2D 切片上验证，外部测试集规模有限且来源单一；存在数据泄漏问题；对注释成本的结论基于单一数据集，缺乏跨数据集验证；未进行放射科医生评估或临床实用性验证；INT8 推理对性能产生负面影响；实验结果受 GPU、软件栈差异影响。

---

## 596. A longitudinal dataset of courses, competencies and prerequisites from Russian university work programmes

**arXiv ID:** 2612.16839 | [PDF](https://arxiv.org/pdf/2612.16839v1)

**作者:** Tatiana Otbetkina `[一作]`, Aleksandr Volkov `[通讯]`

**关键词:** `Digital Libraries` `Text` `Tabular` `Benchmark`

该研究构建了俄国大学课程工作计划的公开数据集，涵盖了多所高校的PDF工作计划、学习计划以及美国和欧洲高校的课程目录； 创新点在于将以PDF形式发布、布局各异的俄国工作计划自动解析为结构化表格，并将不同年份和不同高校的课程信息统一映射为学科层级记录； 使用技术包括PDF文本层提取、正则/规则驱动的字段解析、SHA‑256哈希校验、爬虫抓取与去重、以及基于Python的自动化验证脚本； 所用数据集包括：MISIS 75,189份工作计划与1,374份学习计划，10所俄国高校共45,322份文件，以及7所美国/欧洲高校共27,636门课程的目录； 比较方法采用人工盲转录验证，统计字段准确率；结果显示工作计划字段总体准确率约为90%，部分字段如学分、学时、学期的准确率超过95%； 局限性包括：仅对MISIS高校实现了细粒度的学科级解析，其它10所高校仅提供文档级索引；对字段完整性和结构差异的自动识别仍有误差；数据覆盖范围随高校网页可访问性和爬取规则而变化。

---

## 597. Surrogate-Guided Reinforcement Learning for Policy Synthesis in Exoskeleton Assistance

**arXiv ID:** 2612.16841 | [PDF](https://arxiv.org/pdf/2612.16841v1)

**作者:** Andrea Dal Prete `[一作]` (Politecnico di Milano), Marta Gandolla `[通讯]` (Politecnico di Milano)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Biomedical Data`

提出 Surrogate‑Guided Reinforcement Learning（SGRL）框架，通过离线数据和近似奖励模型训练残差 PPO 控制器，实现可在常规 CPU 上 5 小时内完成的可定制背部外骨骼助力策略。 创新点在于：① 将高精度肌肉骨骼仿真与真实 EMG/舒适度反馈融合为可微的 surrogate 奖励；② 在已有基准控制器基础上学习残差动作，避免不安全探索；③ 采用动作独立状态转移的 MDP 使仿真与现实迁移更稳定；④ 全流程开源，包含数据、代码与模型。 核心技术包括：Proximal Policy Optimization（PPO）; Temporal Convolutional Network（TCN）和多层感知机（MLP）作为 surrogate；静态平衡式外骨骼力学模型；知识蒸馏（GP→MLP）；离线数据采样与残差学习。 使用的主要数据集：1）模拟数据（D_sim）— 2048 条对称抬举仿真，包含 16 受试者、4 负载和多种控制策略；2）实验数据（D_comp）— 12 名真实受试者的 EMG、舒适度与偏好评分；3）公开的 OpenSim/AnyBody 模型与真实运动捕捉数据。 与基准（无外骨骼、手工基准控制）对比：在 5–15 kg 负载下，SGRL 平均/峰值脊柱负荷分别下降 8.0 %/7.0 %；在真实实验中，在 15 kg 时实现 6.68 % 的肌肉负荷下降，且舒适度评分保持 ≥4/5；训练时间在 CPU 上不足 5 小时；相比基线，SGRL 在高负载时提供更佳的肌肉卸载和更合理的助力时序。 局限性包括：① 仅在离线预制轨迹上验证，未实现实时闭环部署；② 静态平衡模型和 surrogate 未做受试者个体化参数化；③ 仅覆盖对称前后平面抬举，缺乏对侧向、旋转等多维负荷的支持；④ surrogate 可靠性受限于训练数据分布，可能在分布边界外的状态下失效。

---

## 598. What Makes a Good Rubric Reward? Reinforcement Learning for Coding Agents Beyond Correctness

**arXiv ID:** 2612.16829 | [PDF](https://arxiv.org/pdf/2612.16829v1)

**作者:** Daniel Scalena `[一作]` (Cohere), Sophia Althammer `[通讯]` (Cohere)

**关键词:** `Machine Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

本文在强化学习编程代理中，系统评估了三种不同难度的rubric奖励（通用、基于参考对比、任务特定）并引入正确性门控，探讨其对补丁与流程质量及跨域泛化的影响。 创新点在于：①把rubric奖励与正确性门控结合，避免纯结果奖励导致流程退化；②对三种rubric构造方法进行对照实验，揭示通用rubric在patch评估中已足够强大；③严格交叉聚合（strict conjunction）显著提升奖励稀释与学习稳定性；④通过无模型启发式与独立判定者验证，剔除奖励劫持风险。 采用强化学习框架（CISPO优化）、LLM判定者（DeepSeek‑V4‑Flash）进行补丁与轨迹评分，使用奖励门控、平均与严格聚合、对比参考轨迹、任务特定rubric生成与验证，以及基于模型的启发式指标与独立判定者（Kimi‑K3）进行交叉验证。 使用436个Scale‑SWE仓库级任务进行训练；在SWE‑bench Verified、SWE‑bench Multilingual 和 Terminal‑Bench 2.1 三个公开基准上评估，并在Scale‑SWE子集上进行检索验证。 通过 pass@1、补丁质量（残留文件、行数、单文件比率）和流程质量（自检率、无效命令等）等指标比较，结果显示通用rubric在分布内可匹配高成本方法，严格聚合显著提升质量信号；在跨域任务中，高成本rubric（任务特定）带来更好泛化；流程评估时，通用rubric在提升效率与成本上取得最佳折衷，且整体保持与纯结果奖励相当的 task‑resolution。 局限性包括：仅针对 Python 及少数语言、仅使用单一判定者模型（DeepSeek‑V4‑Flash）进行训练，独立判定者仅在少数 checkpoint 上验证；启发式指标受文件名/命令识别限制；rubric 生成与验证成本排序受具体实现与团队经验影响。

---

## 599. Stable Housing Allocation with Diversity Indices

**arXiv ID:** 2612.16908 | [PDF](https://arxiv.org/pdf/2612.16908v1)

**作者:** Paula Böhm `[一作]` (TU Clausthal), Leon Kellerhals `[通讯]` (TU Clausthal)

**关键词:** `Computer Science and Game Theory` `Optimization`

提出一种基于生态多样性指标（Richness 与 Simpson）的住房分配模型，定义了三种局部稳定性（agent‑stable、unit‑stable、both‑stable），并研究其存在性与算法复杂度。 创新点在于：①将生态学多样性度量直接引入两边匹配的偏好构造；②引入三种交互式“breaking pair”概念，既兼顾租户也兼顾住房管理者的利益；③揭示不同稳定性下的存在性差异，并给出完整的计算复杂度与参数化复杂度图谱。 主要技术：图论与匹配理论、外部性（peer‑effect）建模、NP‑hardness 归约、参数化算法（kernelization 与 FPT），以及基于多样性指标的代价/收益分析。 未使用任何真实数据集；全部结论来自理论分析与证明。 方法评估通过理论复杂度对比完成：agent‑stable 与 unit‑stable 的存在问题均为 NP‑hard；对某些参数可在多项式时间或 FPT 解决；而 both‑stable 始终可在多项式时间求解；这些结果通过归约与构造算法展示。 局限性：模型假设每个单位只能单租；未考虑动态或多周期分配；缺乏实证验证；对多类型标签的精细度和实际社会情境的匹配度仍待进一步探讨。

---

## 600. Dual-Column Tensor Parallelism for MoE Inference

**arXiv ID:** 2612.16928 | [PDF](https://arxiv.org/pdf/2612.16928v1)

**作者:** Guancheng Du `[一作]` (Tsinghua University), Jie Hu `[通讯]` (Peking University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

提出了一种新的MoE推理并行布局（Dual-Column Tensor Parallelism），将上投影和下投影均按输出列维度划分； 创新点在于保持下投影完整收缩维度以提升GEMM效率，并通过把主通信放在两大GEMM之间实现计算与通信的完全重叠； 采用了all‑gather、all‑to‑all复合通信、持久化融合GEMM核、绿色上下文调度、解耦式PDL与Lamport邮箱等技术； 在HY4配置的模拟数据集（H=6144、I=2048、256专家、top‑8路由）和vLLM的真实代理提示（≈110k tokens）上进行评测； 与专家并行（EP）和经典张量并行（TP）对比，单层延迟比EP快1.3–1.4×、比TP快1.8–2.0×，端到端解码吞吐最高提升1.11×； 局限性包括在大GPU规模下（N≥10）intermediate all‑gather难以完全重叠、在8-bit激活或高I/H比例时通信量上升导致性能下降，以及在单个GEMM层上相对EP略低的吞吐。

---

## 601. Investigating the Usage of Auxiliary Information for Video Frame Reconstruction with Diffusion Models

**arXiv ID:** 2612.16924 | [PDF](https://arxiv.org/pdf/2612.16924v1)

**作者:** Stelio Bompai `[一作]` (National Technical University of Athens), Konstantinos Tserpes `[通讯]` (National Technical University of Athens)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Restoration` `Transformer` `Diffusion model` `Video` `Time Series`

使用预训练的轨迹控制图像-视频模型Wan-Move，以单帧和对象位置轨迹重建缺失的80帧视频。 创新点在于：①直接利用来自传感器（GPS、AIS等）的对象位置轨迹作为条件，无需额外训练；②在空中监测和海事监控两大域中验证该方法；③探讨链式生成在长期缺失帧重建中的表现。 采用的技术包括：预训练的Wan-Move模型（Wan2.1-I2V-14B fine-tuned for trajectory control），轨迹控制条件，基准方法FILM插值；评估使用YOLOv8检测、Lucas–Kanade跟踪、LPIPS、PSNR、SSIM等指标。 实验数据集为MMLA（空中监测大象视频）和SMD（海事监控船舶视频）的单一视频片段。 与FILM基线比较，Wan-Move在对象位置误差、点跟踪误差和检测置信度上相对FILM提升约5–8倍，但在外观指标（LPIPS、PSNR、SSIM）以及摄像机运动跟踪上略逊；链式生成在第二段出现误差累积和外观退化。 限制包括：仅使用单点轨迹，无法约束姿态、尺寸和形状；实验仅覆盖单一窗口和单一数据集；链式生成导致误差累积；依赖理想化完整轨迹，未考虑实际传感器噪声或同步问题。

---

## 602. Cross-Lingual Parity in Candidate-Job Matching: Twin-Rank Evaluation of Multilingual Resume Retrieval

**arXiv ID:** 2612.16923 | [PDF](https://arxiv.org/pdf/2612.16923v1)

**作者:** Sai Yashwant `[一作]` (ManpowerGroup Services India Pvt. Ltd.), Brijesh Kumar Chaurasia `[通讯]` (Bundelkhand University)

**关键词:** `Computation and Language` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

提出并实现了双重排名（twin‑rank）方法，用于检测招聘系统在多语言简历与职位描述中的跨语言公平性。 首次在招聘匹配评估中构造并公开大规模并行四语言简历和职位描述集合，并引入跨语言对齐的同角色前10保留率指标。 使用句向量密集检索技术，基于Fine‑tuned EmbeddingGemma和公开MPNet多语言模型，通过余弦相似度进行候选人排名。 人工生成的2,500名候选人、100个职位的四语言并行语料库（EN、DE、FR、ES）。 对比Fine‑tuned EmbeddingGemma和MPNet，在同角色前10保留率上评估：Fine‑tuned仅在德语保持1%，MPNet德语为30%，法语和西班牙语均为0%，显示单语池评估不能反映真实混合池效果。 语料为模板化生成、缺乏真实多样性、未进行双语人工校验、仅测试两模型且仅一种预训练版本、固定0.5阈值导致不同模型截断差异。

---

## 603. Improved Cross Tokenizer Distillation via Sequence Alignment Maximization

**arXiv ID:** 2612.16905 | [PDF](https://arxiv.org/pdf/2612.16905v1)

**作者:** Mohd Abbas Zaidi `[一作]` (Samsung Research), Joohyung Lee `[通讯]` (Samsung Research)

**关键词:** `Computation and Language` `Knowledge Distillation` `Transformer` `Large Language Model` `Text`

提出了一种基于曝光闭合（Exposure‑Closure）属性的词表削减方法，提升跨词表知识蒸馏的序列对齐率 创新点在于定义曝光闭合结构性属性，使得内部合并删除可保持概率传递的完整性，并通过贪心搜索实现高对齐词表 结合BPE词表理论、概率传递（CTLS）、贪心曝光闭合词表搜索和ghost‑token KL 损失进行蒸馏 使用多语种 Aya 语料库（共 11 种语言）及其 400 样本子集进行搜索与蒸馏实验 与 SFT、ALM、GOLD 等基线比较，平均序列对齐率提升 57 %；在多语言评测中 G‑CTKD 的 LLM‑as‑judge 分数提升约 +0.2‑+0.4，胜率比 2.1:1 局限在于需对两模型都进行词表搜索，且对极端高对齐率仍可能因序列长度显著增长导致推理开销增加

---

## 604. SculptGS: Sculpting Gaussian Scene Edits into Refined Meshes

**arXiv ID:** 2612.16913 | [PDF](https://arxiv.org/pdf/2612.16913v1)

**作者:** Bingzhi Fan `[一作]` (Northwestern Polytechnical University), Qi Wang `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Gaussian Splatting` `Diffusion model` `Neural Radiance Field` `Image` `Mesh`

在给定用户编辑指令的前提下，SculptGS先对Gaussian Splatting场景进行高保真编辑，然后将编辑结果转化为粗糙网格，并在此基础上通过视觉法线先验对网格进行局部细节雕刻，最终得到与编辑后外观高度一致的精细网格。 创新点在于（1）提出Gaussian Edit Consensus (GEC)机制，能够在多视角监督中对每个高斯点的更新进行可靠性评估并动态调节；（2）设计MegaSculpt，在屏蔽式ARAP求解器中引入视觉法线先验，将表面方向信息直接转化为顶点位移，实现细节精雕而不产生全局漂移；（3）将两阶段流程（Gaussian编辑 + 网格细化）整合为统一框架，显著提升了编辑质量与网格细节。 核心技术包括Gaussian Splatting (2DGS)、FLUX.2 视觉编辑、TSDF 网格提取、Lotus-2 法线预测、GEC 可靠性加权、屏蔽式ARAP (MegaSculpt) 和分块求解实现百万级网格的可扩展性。 主要使用 LLFF、Instruct-NeRF2NeRF、Mip-NeRF 360、DreamEditor 等四个数据集，共构造 20 个编辑任务；此外在 ablation 及泛化实验中还使用 Hunyuan3D 生成的纹理网格。 与 GaussianEditor、VcEdit、DGE、EditSplat、VIP3DE、Edit2MeshGS 等现有方法以及其 FLUX.2 版本进行对比，实验表明 SculptGS 在 CDS、CS、3DC、SCAR、NV、BER 等指标上分别比第二名提升约 9.3% 与 28.0%，平均正向误差仅 15.35°；用户研究显示在渲染质量与网格质量四项评估中均获得最高偏好；整体运行时间约 15 min，显存约 38 GB。 局限性包括：依赖多视角数据与 2D 先验编辑，若视角稀疏或 2D 先验质量不佳，GEC 与 MegaSculpt 的效果会受限；在极端遮挡或高频纹理区域仍可能出现细节欠缺或边缘漂移；以及对大型场景的计算与显存需求较高。

---

## 605. Learned Codes for Secure Integrated Sensing and Communications Systems

**arXiv ID:** 2612.16876 | [PDF](https://arxiv.org/pdf/2612.16876v1)

**作者:** Daniel Seifert `[一作]` (Technische Universität Dresden), Onur Günlü `[通讯]` (Technische Universität Dortmund)

**关键词:** `Information Theory` `Optimization` `Safty and Privacy` `Sequential`

本文设计了一种基于深度学习的短块长无线电路码，用于在集成感知与通信系统中同时优化通信可靠性、信息泄露与双目标延迟估计； 创新点在于引入了加权损失函数，将三大目标（可靠性、保密性、感知性能）统一到编码器训练中，并在确定性多目标延迟估计中推导了Cramér‑Rao界，揭示了几何位置与符号排列对感知精度的影响； 技术主要包括：端到端的全连接神经网络编码器、预训练加上加权损失的微调、Rayleigh 与确定性衰落模型下的模拟、MCRB/CRB 的数值计算以及信息泄露的互信息估计； 使用的数据集为仿真生成的信道数据，涵盖 16 码元 QPSK 系列、不同符号排列及 10 组随机初始化； 通过对 BLER、信息泄露和延迟估计 CRB 的实验对比，发现在保密性优先时可显著降低泄露但 BLER 上升；在感知优先或平衡权重时，延迟估计误差可比预训练模型下降约 5‑6%，同时保密性有所提升； 局限性包括：对初始化敏感导致性能方差大；仅考虑单用户单天线与两目标静态模型；未验证在更复杂多目标或实际硬件中的表现；以及模型对波束成形与多普勒效应的适用性尚不明确。

---

## 606. How much EEG is in an EEG foundation model? A first-principles measure of what pretraining learns

**arXiv ID:** 2612.16910 | [PDF](https://arxiv.org/pdf/2612.16910v1)

**作者:** Jeet Bandhu Lahiri `[一作]` (Indian Institute of Technology Mandi), Siddharth Panwar `[通讯]` (Indian Institute of Technology Mandi)

**关键词:** `Artificial Intelligence` `Representation Learning` `Benchmark` `Contrastive Learning` `Time Series` `Biomedical Data`

评估并量化了 15 种 EEG 基础模型的预训练表示，提出了 ABX 基准指标 η 来衡量模型对 EEG 含义（状态、事件、位置）的组织程度。 引入可直接解释的心理物理学单位的 ABX 分辨率指标 η，具有理论证明的无偏性、严格的零点和对相似变换的不变性，可在未标注数据上评估预训练效果。 采用 ABX 设计的三元组测试、控制变量估计、无监督预训练（对比、掩码重建、联合嵌入预测等）与线性探针、CKA 等表示分析工具。 使用公开的 vepiset、EEGMMIDB、LEMON、TUSZ 等多中心、不同通道配置的脑电记录，覆盖清醒/睡眠、眼开/闭以及癫痫发作。 通过预注册的统计检验（交叉拟合 Spearman、Holm 校正）比较 η 与实际 EEG 组织、kNN 与基准模型，发现 η 与真实结构高度相关，预训练模型在状态和发作区分上优于多数基线。 限于单人内部测试，无法衡量跨人相似度；事件和位置测试仅覆盖 IED 和粗反射；模型读取方式对 η 有显著影响；且预训练规模仍不足以充分学习事件组织。

---

## 607. Characterizing Malicious MCP Server Packages: Observable Signals and Security Scanner

**arXiv ID:** 2612.16868 | [PDF](https://arxiv.org/pdf/2612.16868v1)

**作者:** Kim Anh-Do Thi `[一作]` (University of Information Technology), Duc-Ly Vu `[通讯]` (Thu Dau Mot University)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection`

对264个Python MCP服务器包进行实证特征识别、特征筛选与三款安全扫描器的评估。 首次系统化识别并区分恶意与良性MCP包的86个可观测特征，提出八个稳健指标与五个稀缺指示器，并将其与扫描器检测规则对齐。 结合AST、CodeQL、Semgrep与MCP元数据提取，使用Cliff’s delta、Benjamini–Hochberg校正、结构冗余与代码量敏感性分析，以及规则映射技术。 使用264个Python MCP包（130良性、134恶意/PoC）和81个公开/内部补充集合进行复制实验。 通过覆盖率、召回、精确率、特异性和F1评估四个扫描器配置；Cisco‑S达到100%召回但0%特异性，Cisco‑M精确率91%但召回25%；MCP‑Shield召回3%，Snyk召回71%且特异性26%。 结果高度受代码规模、结构冗余和样本来源影响，特征迁移性有限，扫描器缺乏对攻击机制和执行路径的精确归因，且实验仅限Python，未覆盖非可运行包。

---

## 608. Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention

**arXiv ID:** 2612.16864 | [PDF](https://arxiv.org/pdf/2612.16864v1)

**作者:** Zihang Ma `[一作]` (MiniMax), Yunan Huang `[通讯]` (MiniMax)

**关键词:** `Machine Learning` `Reinforcement Learning` `Transformer` `Text` `Sequential`

提出并实现了 Tree‑MSA，一种利用前缀树共享训练长上下文块稀疏注意力模型的框架，能够在多回合代理学习中显著减少重复计算。 创新点在于：将前缀树结构与块对齐的路径掩码结合，支持树状可见性下的上下文并行、扫描平衡分配和层次化历史交换，并通过树感知索引器在保持训练等价性的前提下实现一次前向/反向计算即可覆盖所有分支。 主要技术包括：前缀树构建与拆分、块对齐路径掩码、容量感知打包、扫描平衡工作分配、层次化历史交换、通信重叠、树感知索引器与稀疏注意力核的集成。 使用了 AutomationBench 代理 RL 任务数据集（MiniMax‑M3.1 192K 上下文）以及 MiniMax‑M4（512K–1M 上下文）进行训练与评估。 对照基线仅做完整前缀合并的训练，Tree‑MSA 在相同轨迹下实现 1.31× 的整体训练速度提升，单步加速可达 1.77×，在更大上下文和更频繁分支的 MiniMax‑M4 上可达 2.5×。 局限性包括：需要前缀树结构且块对齐；对小规模或不规则分支的收益有限；实现复杂度较高，内存和调度开销需仔细管理；仅针对 MSA/ MSA2 栈式稀疏注意力机制，其他稀疏注意力形式可能需进一步适配。

---

## 609. CaL-VCD: Candidate-Aware Localized Visual Contrastive Decoding for Hallucination Mitigation

**arXiv ID:** 2612.16828 | [PDF](https://arxiv.org/pdf/2612.16828v1)

**作者:** Robert Chandler `[一作]` (Manchester Metropolitan University), Xinqi Fan `[通讯]` (Manchester Metropolitan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Contrastive Learning` `Multimodality` `Benchmark`

提出一种训练‑free、模型无关的候选级视觉对比解码方法 CaL‑VCD，用来降低大型视觉语言模型的视觉幻觉。 创新点：①在每个解码步对每个竞争候选 token 进行候选级犹豫检测，②为每个犹豫候选构造局部对比伪图像，仅对其进行局部校准；③加入视觉‑null 持续性抑制分支，对语言驱动的幻觉做进一步约束。 技术细节：候选级犹豫检测（层间概率方差）、候选条件视觉掩码与高斯模糊生成局部对比伪图像、局部对比校准、视觉‑null 输入与保留率抑制、最终 logits 组合。 使用的评测数据集：CHAIR、POPE、AMBER、MME、MMHal‑Bench、MMStar、A‑OKVQA 等多种视觉语言基准。 与 greedy、VCD、OPERA、DoLa、HALC、AGLA、PAI、VISTA 等训练‑free 幻觉抑制方法比较，CaL‑VCD 在 POPE、CHAIR、MME、MMHal‑Bench 等指标上获得更低的幻觉率、更高的 F1/准确率，整体性能显著提升。 局限性：计算成本较高（平均 3.57× 速度下降），需要多次前向传播；局部对比仅针对犹豫候选，可能忽略非犹豫但仍幻觉的 token；视觉‑null 构造与阈值设置对效果有一定敏感性。

---

## 610. NOAH: Rethinking Thrashing in CXL Tiered Memory

**arXiv ID:** 2612.16915 | [PDF](https://arxiv.org/pdf/2612.16915v1)

**作者:** Chih-Hsuan Chen `[一作]` (National Taiwan University), Yuan-Hao Chang `[通讯]` (National Taiwan University)

**关键词:** `Operating Systems` `Optimization` `Computational Efficiency`

本文提出一种名为Noah的CXL分层内存系统，旨在通过智能页面迁移策略消除在容量溢出与带宽逆置时出现的thrashing问题。 其创新点在于：①采用层级Gamma–Poisson模型在页面级别跨页面去噪，从而在不牺牲反应速度的前提下大幅提高热度估计精度；②设计了基于页面持久性和实时thrashing水平的成本‑收益模型，使迁移决策仅在收益能够抵消迁移成本时才执行，从而彻底消除overflow和inversion thrashing。 技术实现主要依赖：PEBS采样、层级Gamma–Poisson统计推断、热度阈值与不确定性驱动的标签翻转、持续时间和延迟差的收益计算、在线测量迁移成本与tier延迟差、以及自适应thrashing因子θ。 实验所用数据集包括GUPS、GAPBS（kron、twitter、friendster）、CacheLib以及DLRM推理工作负载，并在这些工作负载上构造热集大小/位置变动场景。 通过与NBT、Colloid、PACT、ARMS等主流分层策略以及无分层基线在多种快层比例下进行对比，Noah在所有十个真实工作负载中均比无分层快5–50%，迁移次数减少10–30倍且未出现thrashing，显著提升系统吞吐与延迟。 局限性包括：依赖PEBS采样率，采样不足时迁移决策趋于保守；在线测量迁移成本与延迟差可能在不同硬件平台上误差较大；当前实现主要针对单节点无CPU的CXL/NUMA内存，无法直接处理多CPU节点的线程迁移与调度问题。

---

## 611. Opening the Black-Box Operator: Mechanistic Interpretability for LLM-Driven Algorithm Design

**arXiv ID:** 2612.16837 | [PDF](https://arxiv.org/pdf/2612.16837v1)

**作者:** Niki van Stein `[一作]` `[通讯]` (Leiden University), Niki van Stein (Leiden University)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark` `Physics Related`

在自动算法设计 (AAD) 框架中，将大型语言模型 (LLM) 的变异算子内部机制打开，利用机制解释技术（线性探针、稀疏自编码器、归因图和激活驱动 steering）读取并编辑生成器的内部激活，预测生成的优化算法是否会崩溃、分析 LLM 对提示信息的实际依赖，并在演化循环中通过激活 steering 实现对探索/利用偏好的动态控制。 创新点：①首次通过内部激活预测子程序崩溃并实现预筛选；②揭示单亲情况下 LLM 主要依赖错误追踪和父代码，而忽略分数，说明分数在单代中不影响输出；③提出并验证激活 steering 作为连续控制参数，能够在不改写提示的前提下调节算法生成的探索性与利用性，并在多代演化中表现出可转移的效用。 技术手段：机制解释工具（线性探针、稀疏自编码器、归因图、激活 steering）；演化算法 LLaMEA；LLM 模型 Qwen3‑8B/14B、Gemma‑3‑12B；对生成算法进行模式匹配提取设计空间概念；评估指标包括 AOCC、最佳适应度、失败率、设计空间多样性。 数据集：MA‑BBOB（5D 10 训练实例 + 10 评估实例）；BBOB 20‑D（f2、f9、f20）；光子 Bragg 反射器（10 层）。 比较方法：对比无 steering、固定 explore/exploit 强度、随机方向、prompt 变体、温度 1.1 等配置；在 MA‑BBOB 上，adaptive steering 提升 0.08（p=0.021），exploit 降低 0.19，explore 提升 0.24；在 20‑D BBOB 上，explore 最佳（f20）、f2 exploit 降低、f9 explore 提升；在 Bragg 上，所有 steered 配置均低于基线；在所有实验中，激活 steering 显著扩大多样性并在某些问题上提升性能。 局限性：①设计空间分析依赖代码模式匹配，可能漏掉非标准实现；②激活预测在未训练问题上转移仍有限；③实验仅在 8B–14B 开源模型上完成，难以直接推广到闭源前沿模型；④未在多代演化中深入研究激活 steering 的长期动态适配；⑤预筛选在评估耗时低的基准上效果有限，主要适用于昂贵评估。

---

## 612. Learning Rider Habits for Automatic Gear Shift Prediction on Smart Bicycles with Environment Sensing

**arXiv ID:** 2612.16832 | [PDF](https://arxiv.org/pdf/2612.16832v1)

**作者:** Huei-Yung Lin `[一作]` (National Taipei University of Technology), Chuan-Chi Chang `[通讯]` (National Taipei University of Technology)

**关键词:** `Machine Learning` `Classification` `Convolutional Neural Network` `Supervised Fine-Tuning` `Tabular` `Time Series`

开发了一套智能自行车平台，采集环境与骑手生理数据，并利用机器学习构建两阶段预测模型，实现自动齿轮切换，显著降低频繁换挡。 创新点在于：①首次将骑手心率、踏频、环境温度等多源数据与地图信息融合；②提出两阶段训练框架，通过前一档状态信息抑制高频换挡；③在自行车场景中大规模收集完整多传感器数据集。 技术实现包括 Arduino/Raspberry Pi 辅助计算、IMU、GPS、压力传感器、心率传感器等硬件；机器学习算法使用 XGBoost、LightGBM、CatBoost、Random Forest、Deep Forest、以及 ResNet+U-Net 结构的人工神经网络。 使用自建数据集，包含约50,000条样本（校园10,000/路径，郊区40,000/路径），记录心率、踏频、温度、IMU、GPS、坡度、地图信息等多维特征。 评估指标为 accuracy-oscillation 评分。实验显示：在校园数据上，XGBoost/ CatBoost 取得约0.8 的准确率，郊区约0.5；两阶段训练显著降低换挡频率；相较于单阶段或不使用前档状态，性能提升显著；在不同数据量（30%/60%）下保持稳健。 局限性：郊区环境仍显不足，模型对突变路况的鲁棒性有限；前档状态过度依赖导致换挡过平滑；传感器布置与佩戴舒适性、成本仍需进一步优化。

---

## 613. Probe Hygiene: Same Hidden States, Opposite Probe Conclusions

**arXiv ID:** 2612.16903 | [PDF](https://arxiv.org/pdf/2612.16903v1)

**作者:** Liming Liu `[一作]` `[通讯]` (Northeastern University), Liming Liu (Northeastern University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文提出 Probe Hygiene 三阶段审计框架，对线性探针的评估流程进行系统性检查，以识别不同管道选择导致的结论多样性。 创新点包括定义探针结论多样性、构建分阶段审计（快捷诊断、选择稳定性、构造边界），以及引入分级声明阶梯。 采用配对提示干预、嵌套配置选择、强基线对比、统计显著性检验，并在多模型、多环境下评估线性分类器。 在三个基准（受控推理任务、TruthfulQA、Claim-only FEVER）和五个公开 LLM（Qwen2.5、Llama-3.1、Phi-3 mini）上进行实验。 与传统单一评估相比，Probe Hygiene 能揭示训练-测试间的短路、选择偏差和读取器敏感性；实验显示在 FEVER 上，一致性选择从 -1.74 点到 +1.56 点变化，提示其性能极易受管道细节影响。 实验覆盖的基准与模型有限，且仅使用二元标签作为真实性代理；未来需扩展至更广泛模型和因果干预。

---

## 614. Accessible History, Execution Strategy, and Training Energy of Recurrent Attention

**arXiv ID:** 2612.16925 | [PDF](https://arxiv.org/pdf/2612.16925v1)

**作者:** Imane Ettifouri `[一作]` (Mohammed V University in Rabat), Claude Tadonki `[通讯]` (MINES Paris -- PSL)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Recurrent Neural Network` `Transformer` `Supervised Fine-Tuning` `Text`

在GPU集群上对可访问历史长度与执行策略对递归注意力模型训练能耗的影响进行系统实验，比较全历史与64步窗口的LSTMN，并与LSTM、Transformer基线进行能耗、吞吐量和质量对比 首次将可访问历史、执行策略与有用工作量三者分离，揭示窗口减小在缓冲实现中的能耗优势显著下降，强调实现细节对能耗评估的重要性 利用PyTorch 2.5.1、CUDA 12.1、cuDNN 9.1实现三种执行策略（eager、buffered-saved、buffered-recompute），并在V100与A100节点上通过物理功率计和NVML采集节点级能耗 使用WikiText‑2词级语言模型数据集和SST‑2情感分类数据集作为任务场景 通过固定预算（20 epoch）训练实验和序列长度、批量大小、节点并行度的对照，发现全历史LSTMN在 eager 模式下能耗随长度增大三倍；窗口策略在 eager 下可显著降低能耗，但在 buffered 模式下仅约2–3% 的差异；与LSTM/Transformer相比，递归注意力模型训练时间和能耗均高，且在固定预算下质量略差 实验范围受限于特定隐藏维度（256）、批量大小（32）和长度（≤1024），未探讨更大模型、混合精度、动态调整等因素；能耗与硬件平台的交互复杂，无法普适归因；仅在单节点实验环境下验证，缺乏多机分布式训练的评估

---

## 615. WarpVox: Observation-Guided Deformable Voxel Maps for Efficient TSDF Correction after Loop Closure

**arXiv ID:** 2612.16897 | [PDF](https://arxiv.org/pdf/2612.16897v1)

**作者:** Jixian Tang `[一作]` (University of Zurich), Daniel Barath `[通讯]` (ETH Zurich)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Point Cloud`

在循环闭环后，WarpVox 通过关键帧测量建立表面对应，利用一次非线性形变重建 TSDF，从而修正现有体素地图，而不需要重新积分全部帧历史。 其创新点在于：①仅使用观察导出的目标（keyframe 观测）与现有表面对应；②利用单次 ARAP 形变在表面上传播这些目标；③在此基础上进行源支持 TSDF 重建，既保持原 TSDF 的体积支持、符号与权重，又使零集跟随校正后的表面；④实现与完整重积分几乎相同的精度，但速度提升至 48×。 技术包括：关键帧测量关联与可靠性筛选、投影目标构建、单次 ARAP 形变（基于 QEM 代理），以及表面本地重建与体积传输的源支持 TSDF 重新构造；使用 Voxblox 作为基础 TSDF、Voxgraph、Wavemap、Kimera-PGMO、ElasticFusion 等现有系统作为对比。 实验使用了 Kimera-Multi RGB‑D 数据集（39 次循环闭环）和 KITTI LiDAR 数据集（12 次循环闭环），部分实验还引用 TUM fr3/long_office_household 作为基准。 与完整重积分、Voxgraph、Wavemap、Open3D、Kimera-PGMO、ElasticFusion 等基线进行对比。WarpVox 在 F@25/F@50 误差几乎与完整重积分相同，Chamfer 距离仅相差 1.5 cm，速度提升 48×（RGB‑D）或 3×（LiDAR）。相较于 Kimera-PGMO，WarpVox 在 F@25/F@50 低 0.26/0.91 百分点，且计算时间更短。 局限性包括：仅针对静态场景，无法处理动态物体；关键帧缓存随会话长度增长；严重轨迹错误仍需完整重积分；多次闭环后支持与权重一致性可能随时间衰减。

---

## 616. Strategic Games and Algorithmic Secrecy

**arXiv ID:** 2612.16831 | [PDF](https://arxiv.org/pdf/2612.16831v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 617. From Solving Data Tasks to Learning a Data Space: Benchmarking Learning Capabilities of Data Agents

**arXiv ID:** 2612.16865 | [PDF](https://arxiv.org/pdf/2612.16865v1)

**作者:** Ziting Wang `[一作]` (Nanyang Technological University), Gao Cong `[通讯]` (Nanyang Technological University)

**关键词:** `Artificial Intelligence` `Benchmark` `Data-Centric Learning` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Tabular` `Text`

构建并评估了一个全新的数据代理学习能力基准，包含15个真实企业级数据空间、742条查询、84个工作负载，并覆盖程序重用、数据空间理解与数据空间变化三大学习场景。 创新点在于提出了可反馈的代理构建框架，利用公开数据构造每个查询必需的数据空间知识并通过执行验证；设计了受控评估协议，可在不同经验条件下量化代理学习效果；在13款前沿LLM、6个代理 harness 与4种记忆机制上进行系统实验，给出实证指导。 使用了基于LLM的代理式构造、自动化执行验证、结构化记忆、Mem0与Zep等记忆机制；评估流程结合多模型、多工具 harness 与成本计算。 采用15个公开领域（金融、能源、医疗、教育、广告）构建的企业级数据空间，包含450张表、13.6k份文档、68 GB数据，总计742条查询。 通过受控评估协议比较 C0–C3 与 B0–B3 设置，计算准确率、工具调用数、成本等指标。实验显示程序重用可将工具调用减少81%、成本降低60%；包含知识的经验可提升15–28个百分点；但面对数据空间变化，准确率仍难以提升，误用旧知识的错误占主导。 局限性包括：对知识的误用与忽视导致大部分失败；对数据空间变化的处理不够精准，缺乏版本适用范围追踪；经验记忆机制仍需改进，无法充分利用长时间持续学习与多模态数据空间的能力。

---

## 618. Cross-Measuring the Topics and Characters of Othello via Dynamic Networks

**arXiv ID:** 2612.16836 | [PDF](https://arxiv.org/pdf/2612.16836v1)

**作者:** Rocco Coronato `[一作]` (University of Padova), Andrea Magnavacchi `[通讯]` (Istituto di Istruzione Superiore Cattaneo Dall'Aglio)

**关键词:** `Social and Information Networks` `Text` `Graph`

构建了基于十四个语义域的动态网络，追踪奥赛罗中的主题与角色互动。 首次将词汇频率与主题关联拆分，揭示主题的“绑定力”与文本结构的关系。 使用网络分析（中心性、PageRank）和置换置空模型，并结合词典构建的关键词列表。 利用Folger版奥赛罗及七部莎士比亚悲剧文本的TEI格式，提取351篇评论文章的主题词并进行LDA。 通过与七部其他悲剧的动态排名对比，发现奥赛罗第二幕后主题层次显著重组，Kendallτ≈0.56，显示其独特性。 关键词单一归类导致跨域词语被忽略，且主题网络完整性高导致层级不显著。

---

## 619. DoS-VLA: Distilling Optimized Safety Policies into Vision-Language-Action Models

**arXiv ID:** 2612.17024 | [PDF](https://arxiv.org/pdf/2612.17024v1)

**作者:** Diyuan Hou `[一作]` (Beihang University), Wenjun Wu `[通讯]` (Beihang University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Optimization` `Knowledge Distillation` `Safty and Privacy` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Multimodality`

提出了 DoS-VLA 两阶段框架：先构建任务引导的安全教师，再通过事件感知流匹配蒸馏为不需要几何信息和在线 CBF 优化的 VLA 学生； 创新点在于将阶段化几何目标嵌入 CBF‑QP，学习自适应引导系数平衡任务进展与安全约束，并利用事件感知采样突出安全干预与阶段切换，最终通过流匹配实现教师到学生的迁移； 主要技术包括控制障碍函数（CBF）QPs、Soft Actor‑Critic (SAC) 用于学习引导系数、事件感知采样、流匹配（Flow Matching）蒸馏、LoRA 参数微调； 使用 SafeLIBERO 数据集（LIBERO 的安全扩展），包含 16 个操作任务、两级障碍、32 个任务‑级别配置，总共 1,600 条闭环实验； 与 OpenVLA‑OFT、AEGIS、PPO、SafeVLA、SafeDojo 等方法对比，DoS‑VLA 学生实现了 66.94% 的安全成功率（SSR）和 81% 的任务成功率（TSR），在大多数任务上均优于基线； 局限性包括对真实环境感知不确定性与延迟的鲁棒性验证不足，学生仍存在一定碰撞率，且在长序列任务上性能提升不如短序列明显。

---

## 620. CoAct: Contact-Grounded Human-Scene Interaction Synthesis with Agent Guidance

**arXiv ID:** 2612.17010 | [PDF](https://arxiv.org/pdf/2612.17010v1)

**作者:** Xinyi Zhang `[一作]` (Technical University Of Munich), Angela Dai `[通讯]` (Technical University Of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Agentic AI` `Video` `Text` `Point Cloud`

提出CoAct框架，通过基于LLM的3D接触计划和视频先验实现无监督的人机场景交互动作合成。 创新点在于：① 引入可修改的3D接触计划把高层语义规划与几何细化耦合；② 结合视频先验进行自然运动生成并反馈接触计划；③ 采用代理导向的关键帧优化，解决姿态自然性、接触满足和碰撞冲突。 技术包括：LLM（Claude Opus 5.5）规划接触、VPoser姿态先验、GVHMR视频运动恢复、MiniMax H3视频生成、代理导向优化与重规划。 数据集为ScanNet++真实扫描场景（20个交互案例），无4D交互标注，使用文本提示描述动作。 与TRUMANS、LINGO、ReMoGen及Agent-Only基线对比，CoAct在语义对齐、自然度、场景穿透和自碰撞率上均优于基线；用户研究中超过94%偏好，整体表现最佳。 局限性：缺乏动力学/力平衡约束，无法保证物理可执行性；对视频模型的依赖导致在视角或生成失败时性能下降。

---

## 621. Benchmarking Causal Machine Learning for Heterogeneous Dose-Response in African Smallholder Agriculture

**arXiv ID:** 2612.16834 | [PDF](https://arxiv.org/pdf/2612.16834v1)

**作者:** Diego Quintero `[一作]` (Wageningen University & Research), Vasileios Sitokonstantinou `[通讯]` (Wageningen University & Research)

**关键词:** `Machine Learning` `Agriculture Related` `Graph Neural Network` `Tabular` `Benchmark`

构建了一个基于真实非洲小农田调查数据的半合成剂量响应数据集，并用它来评估因果机器学习方法在预测氮肥响应和决策中的表现。 创新点在于将过程驱动的作物模型与结构因果生成网络（CGNN）相结合，生成既符合物理规律又包含社会环境混杂因素的半合成数据，填补了现有合成基准缺乏现实性和可解释性的空白；同时提出了基于经济损失的决策评估指标，揭示统计误差与决策收益不必一致。 技术包括：过程型作物模型（DSSAT-CERES-Maize）用于模拟潜在产量；CGNN结构因果生成网络生成肥料管理变量；最大均值差距（MMD）对生成数据与观测数据进行匹配；多种因果剂量响应估计器（CRNet、SCIGAN、VCNet、DML-RF/GB）以及传统预测基线（OLS、RF、GB）。 使用的核心数据集为坦桑尼亚Ruvuma和Songwe地区2023-24年玉米田调查数据（约1791个样本），并基于此生成100个不同的半合成数据实例。 评估方法包括平均积分平方误差（MISE）和个体经济后悔率（经济损失）。实验显示：DML-RF在多数实例中获得最低平均后悔率；CRNet和DML-RF在曲线估计上表现最优，但最低误差并不一定对应最低后悔。总体而言，因果模型与强大预测模型表现相近，且所有模型在低支持剂量区均易受正性假设违背影响。 局限性包括：只考虑单一连续剂量而未展开多维施肥方案；假设固定的因果图，未考虑季节动态；仅在氮肥响应曲线形状光滑的情形下有效；未评估未观测混杂对结果的影响；对极端剂量区的预测不可靠。

---

## 622. From Vibe-Coding to Verified-Coding: A Case Study in Human-Architected, AI-Assisted, Human-Audited Verification of MoE-Inference Support in nano-vLLM

**arXiv ID:** 2612.16993 | [PDF](https://arxiv.org/pdf/2612.16993v1)

**作者:** Jun Yang `[一作]` (University of Chicago), Shyam Ramji `[通讯]` (IBM)

**关键词:** `Artificial Intelligence` `Transformer` `Mixture of Experts` `Text`

本研究在 vLLM 代码库中实现 Qwen3 30B‑A3B Mixture‑of‑Experts（MoE）推理功能，采用 AI 辅助的形式化验证工作流，完成从组件分解到最终集成的全过程； 创新点在于：①提出基于 Verus 的 AI‑生成、人工审核的微基准组件证明体系；②建立组合定理，证明所有组件组合后满足完整性、互斥性、无数据竞争与无死锁；③通过组合定理验证可替换的高速实现（Fused‑Triton kernel 与单一 all‑reduce 调度），实现性能提升； 使用技术包括：AI 编码代理（自动草拟 Verus 证明）、Verus 形式化验证、Triton GPU kernel、PyTorch 2.11、Tensor‑Parallel、Grouped‑Query Attention、Expert‑Parallel 调度等； 使用 GSM8K 量化数据集（1,319 份测试样本）进行准确率评估； 将验证后集成的 MoE 系统与原始 vLLM 生产版本在 GSM8K strict‑match 和 flexible‑match 两种指标下进行对比，所有配置精度误差≤0.009；在最佳配置下，dp=1、fused kernel+single all‑reduce 调度实现 1.43× 的吞吐量提升（从 1,306 tok/s 提升至 1,625 tok/s），但与生产 vLLM 相比仍慢 1.46–2.60×； 局限性包括：仅验证了 9 个微基准组件，缺乏对更大规模多 GPU 分布式系统的全面验证；组合定理依赖于对模型抽象的假设（如矩阵乘法正确性、collective 的正确实现）；实验环境受限于单节点八卡 A100，未覆盖更大集群或不同 GPU 架构的性能表现。

---

## 623. A Feasibility-Aware Attitude Trajectory Planner for Small Satellites

**arXiv ID:** 2612.16983 | [PDF](https://arxiv.org/pdf/2612.16983v1)

**作者:** Patrick McKeen `[一作]`, Kerri Cahoy `[通讯]`

**关键词:** `Robotics` `Optimization` `Ordinary Differential Equation` `Time Series`

提出一种基于数字孪生的可行性感知姿态轨迹规划器，取代传统模式切换的 ADCS，直接从优化中得到动态一致的轨迹及时间变 LQR 增益； 创新点在于将姿态控制的模式切换、增益调节、失衡消除等任务统一到一次优化中，利用 ALTRO/ SALTRO 实现可行性感知、保守约束、无碰撞、自动发现自旋、预定位等策略； 主要技术包括增广拉格朗日轨迹优化 (ALTRO/SALTRO)、直接前向积分的非线性动力学、时间变 LQR 反馈、两阶段重新规划、以及多目标/实时适应的数字孪生模型； 实验使用的“数据集”是多场景 Monte Carlo 仿真，随机生成姿态、速度、轨道、目标、扭矩、磁场，涵盖 3+0、3+1、3+3 机电配置和多目标序列； 与传统 PD/磁力计反馈进行对比，1000 s 轨迹下 3+0 任务成功率从 27% 提升至 84%（误差从 21.5° 降至 3.8°），3+1 任务成功率从 90% 提升至 94%（误差从 9.1° 降至 1.2°），且在连续多目标、突发扰动等场景下表现更稳健； 主要限制为求解时间相对较长（尤其是磁力计仅配置），且在极限可控性边界下仍受限于硬件能力；另外，优化对参数敏感度有限，但在高模型误差或极端磁场旋转时仍可能收敛慢或失败。

---

## 624. I've Seen Noise You People Wouldn't Believe: A Training-Free Quadtree-based Approach for Detecting AI-Generated Images

**arXiv ID:** 2612.16992 | [PDF](https://arxiv.org/pdf/2612.16992v1)

**作者:** Erik Nielsen `[一作]` (University of Trento), Giovanni Iacca `[通讯]` (University of Trento)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Anomaly Detection` `Image`

提出一种训练无关的生成图像检测方法，基于图像噪声残差的四叉树尺度统计和相位模式分析进行假设检验。 创新点在于：①仅使用噪声残差，无需预训练网络；②通过四叉树构建可闭式求解的高斯模型，支持精确查询（分解、条件、MAP）；③将尺度与相位证据结合为单一统计量，并在校准集上通过合成p值实现可控的假阳性率。 使用的技术包括四叉树尺度证据、相位证据、正态假设检验、Stouffer融合、闭式高斯模型推断与精确查询、以及基于校准集的无监督p值计算。 数据集：相机照片来源于 RAISE、HDR+、MIT‑Adobe FiveK；基准集共13个，覆盖 Lab、In the wild、Local edits、Downscaled 等四类测试场景。 与5个无监督检测器和3个监督检测器在13个基准上对比；在 α=0.05 下，检测率最高 41%，FPR 4.9%，AUC 与 AP 均居训练无关方法首位；推理时间仅 25 ms（CPU）/60 ms（GPU），内存 2.3 GB，速度最快。 局限性：对低分辨率或强 JPEG 压缩等处理后的图像噪声难以捕捉；校准集与实际测试分布不一致时假阳性率可能偏离预期；受相机特定噪声模型的约束。

---

## 625. PLINK: Verified Constraint Generation for the PLONK zkSNARK

**arXiv ID:** 2612.16964 | [PDF](https://arxiv.org/pdf/2612.16964v1)

**作者:** Pablo Castellanos-García `[一作]` (IMDEA Software), Niki Vazou `[通讯]` (IMDEA Software)

**关键词:** `Programming Languages`

本文提出了一种嵌入Liquid Haskell的正式验证、强类型化的DSL Plink，用于描述并编译成Groth16 zkSNARK的R1CS约束系统，同时在DSL层面提供安全性和正确性保证。 创新点在于：①使用Liquid Haskell的精炼类型实现DSL与编译器的自动验证；②对DSL程序到R1CS的两阶段编译过程（标记与编译）分别建立语义保持定理，机械化证明编译器安全；③在DSL中嵌入常用加密构件的验证，证明哈希函数子模块正确；④实现并证明两种优化（inlining与CSE）在DSL层面的安全性。 技术手段包括：Liquid Haskell精炼类型与SMT求解、编译器实现（约1.5k行）与中间表示、语义与一致性证明、优化实现（inlining、CSE）以及标准库的形式化。 实验数据集主要是两种加密哈希函数：Poseidon2与SHA‑256，通过实现并验证其部分逻辑得到约170+970行代码，验证时长约60秒和20秒。 比较方法主要是约束数量（constraint count）与优化效果：inlining可降低约45%约束，CSE约25%，两者组合进一步提升；与已发布的实现（如Circom、ZoKrates、Noir）对比，Plink在约束生成安全性上具有唯一的形式化证明，性能方面与这些系统相近或略高，但关注点在安全性而非速度。 局限性：①CSE的形式化证明仅部分完成；②目前仅支持Groth16 zkSNARK，对其他SNARK类型不适用；③实验覆盖的加密构件有限，仅验证了两种哈希函数；④未针对大规模实用系统进行性能基准，约束生成速度与资源占用仍待进一步优化。

---

## 626. DataGEMS - Next Generation Intelligent Dataset Search

**arXiv ID:** 2612.16945 | [PDF](https://arxiv.org/pdf/2612.16945v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Databases`

---

## 627. Computing Tree-Interval-Membership Width

**arXiv ID:** 2612.16985 | [PDF](https://arxiv.org/pdf/2612.16985v1)

**作者:** Michelle Döring `[一作]`, Laura Larios-Jones `[通讯]` (University of Glasgow)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph`

研究并求解了时序图的树区间成员资格（TIM）宽度的计算复杂性，提出了一个 (n+M)^O(k) 的准确定价动态规划算法，并证明了其 W[t]-难度与近似不可约束性；同时给出了两快照情形下的 O(k^5)-因子 FPT 近似算法。 创新点在于：①将 TIM 分解转化为组件重叠图的单层树分区问题；②利用 domino 树宽度建立严格的可约性与硬度；③提出了针对两快照的首个近似算法，并揭示了 TIM 宽度与 domino 树宽度的紧密关系。 主要技术包括：组件重叠图与树分区的理论映射；动态规划递归与状态压缩；参数化约化与 W[t]-硬度证明；近似不可约束性利用树宽度与 domino 树宽度的已知硬度；以及通过将两快照的临时图转化为 clique 图并使用 domino 分解来构造 TIM 分解。 本文完全基于理论构造，未使用真实数据集，所有实验与评估均为理论分析与算法复杂度证明。 比较方式为理论复杂度与硬度证明；算法在输入规模 n+M 与参数 k 下运行时间为 (n+M)^O(k)；两快照近似算法的宽度为 O(k^6)，近似因子为 O(k^5)。 局限性包括：仅在两快照场景下提供近似算法；一般情况下的多快照近似与多项式时间近似因子仍未解决；近似因子尚未降为常数；实际实现与实验评估缺乏，理论结果尚需进一步验证。

---

## 628. Time-Series Foundation Models for Pre-Season Yield Forecasting in Data-Sparse Sub-Saharan Africa

**arXiv ID:** 2612.16959 | [PDF](https://arxiv.org/pdf/2612.16959v1)

**作者:** Abdoul Aziz Bonkoungou `[一作]` (University of Luxembourg), Tegawendé F. Bissyandé `[通讯]` (University of Luxembourg)

**关键词:** `Machine Learning` `Agriculture Related` `Transformer` `Supervised Fine-Tuning` `Time Series` `Tabular`

使用冻结的时间序列基础模型（TSFM）在非洲15国玉米、小米和鸽麦的官方次区域产量估计上进行一年前的零射击预测，并评估其在点预测、概率预测、多期预测及低尾检测上的表现。 证明即便在数据稀疏、周期短且噪声大的官方统计环境下，零射击TSFM仍可在典型误差上略优于传统本地或全局手工模型，并揭示其优势仅限于一年前、缺乏季内协变量的场景。 主要技术包括Chronos、TimesFM、Moirai等四类公开预训练TSFM；TabPFN作为表格基础模型；以及一套基于滚动原点、无泄漏的评估协议。 使用HarvestStat‑Africa v1.2 数据集，涵盖 1,104 条玉米、薩諾姆和小米的年度产量记录，覆盖 2001‑2024 年，共 4,152 个一年前预测点。 与传统本地（如 Theta、SES、AutoETS）和全局（GBM、DeepAR）基线以及表格基础模型 TabPFN 进行对比。结果显示：零射击TSFM 在相对 MAE 上平均领先 2‑3%，但在 RMSE 上仅对玉米有优势；在低尾检测中，Chronos‑Bolt 基线 AUC 达 0.742，位列首位；当引入季内卫星协变量时，TabPFN 超越TSFM。 局限包括：仅覆盖三种作物与 15 个国家，一年一步预测；缺乏生产量（面积×产量）预测；协变量仅采用季聚合标量，未测试更细粒度时序；未评估更稀疏（3‑7 观测）序列；以及对官方估计的偏差与缺失的可能影响。

---

## 629. Reachability in 3-VASS Is PSPACE-Complete

**arXiv ID:** 2612.16994 | [PDF](https://arxiv.org/pdf/2612.16994v1)

**作者:** Weijun Chen `[一作]` (Shanghai Jiao Tong University), Yangluo Zheng `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Formal Languages and Automata Theory`

本文证明了三维向量加法系统（3‑VASS）可达性问题属于 PSPACE 并完成了完整性证明，首次给出 3‑VASS 的精确复杂度；同时提出了线性端点性质（LEP），并通过该性质建立了单指数的最短可达路径上界； 创新点在于：① 将可达端点从单一向量推广到线性集合，形成扩展 VASS 框架；② 引入 LEP 及泵类（pumping classes）并设计 LEP‑反射归约，从而递归地在泵类之间传播可达性上界；③ 结合几何维度、混合集（hybrid set）与 SLPS 的细化表示，得到线性端点与路径长度的统一上界； 主要技术手段包括：向量加法系统的周期空间与几何维度分析、SLPS（简单线性路径方案）与其返回块（returning run）结构、混合集（hybrid set）与整数规划的半线性表示、LEP 的多层归约与泵类结构、以及对 3‑VASS 的宽/非宽分裂和半空间 VASS 的带宽分析； 本工作为理论性研究，无实验数据集，所有结论均通过严谨的形式化证明与数理推导得出； 相比以往对 3‑VASS 可达性仅给出 Ackermann 上界的结果，本文提供了单指数（PSPACE）上界，并通过 LEP 证明了问题的 PSPACE‑完备性；在方法上采用了多层归约与结构化分析，显著降低了复杂度与证明难度； 局限性：① 仅针对固定维数为 3 的 VASS，尚未推广到更高维度；② 证明过程极其复杂，涉及多层归约与细化表示，实用性与可实现性尚未验证；③ 对实际应用场景的直接影响有限，主要提升了理论复杂度上界。

---

## 630. Scenic: Real-Time Open-Set 3D Scene Graphs from Overhead UAVs

**arXiv ID:** 2612.16950 | [PDF](https://arxiv.org/pdf/2612.16950v1)

**作者:** Jason Hughes `[一作]` (University of Pennsylvania), Camillo J. Taylor `[通讯]` (University of Pennsylvania)

**关键词:** `Robotics` `Object Detection` `Object Tracking` `Segmentation` `Pose Estimation` `Graph Neural Network` `Simultaneous Localization and Mapping` `Image` `Video` `Graph`

开发了 Scenic，一种基于单目正射摄像头、9-DoF IMU 与 GPS 的 UAV 实时场景图构建系统，能在不依赖稠密深度信息的情况下生成包含对象、地点和区域层次的 3D 场景图。 创新点包括：①使用开集实例分割模型 SAM3 并通过文本提示实时检测和追踪；②利用 GPS‑辅助视觉惯性里程计 (GVIO) 的稀疏标记实现多视角几何定位；③在无稠密重建的前提下通过投影、离散化和聚类构建多层场景图；④在 SWaP 受限的嵌入式平台上实现实时运行。 采用的技术包括：ORB 特征匹配与单目 VIO、GTSAM 运动窗口优化、SAM3 开集实例分割、基于投影的 Mask 跟踪、可通行度评分与 k‑means 区域聚类、CUDA/C++ 轻量化推理。 使用了五个户外场景（Village、Rural、Industrial、Office park、Camp），配合手工标注的建筑与车辆数据以及基于 OpenDroneMap 的正射影像作为地面真值。 与 Cladera 等现有 UAV 场景图生成器在同一飞行数据上对比，评估对象检测/定位误差、可通行节点误判、节点密度等指标。Scenic 在对象定位平均误差下降 5.8×、可通行节点误判下降 21×，节点密度提升 1–2 级，规划路径更具可行性。 局限性：依赖平坦地面假设，难以处理高度变化或复杂三维地形；分割模型在正射图像上性能受限，导致车辆类别误检；在高密度城市环境中分割与定位的计算瓶颈仍需进一步优化。

---

## 631. RSIGames-PlayBench: Versioned Real-Time Game Evaluation Data, Score Recalculation, and Evidence Boundaries

**arXiv ID:** 2612.17023 | [PDF](https://arxiv.org/pdf/2612.17023v1)

**作者:** Lin Wang `[一作]` (Coolnext), ChiHeng Xu `[通讯]` (Coolnext)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Large Language Model` `Agentic AI` `Video` `Sequential` `Benchmark`

构建并发布 RSIGames‑PlayBench，一个针对实时游戏代理的可重现数据集，采用 Learner‑as‑Coach 方案，在 Super Mario Bros. 三个阶段上收集 324 条完整游戏记录（基线、训练与冻结回测），并对所有数值进行精确重算、统计检验与因果分解，探讨自学习规则对执行者表现的真实贡献。 ① 首个公开、可重现的自学习评测框架；② 明确将规则包作为可测量的学习产物；③ 通过引入执行者‑冻结回测与后置执行者‑无规则对照，剖析性能提升的来源（规则效应 vs. 执行者切换）。 使用大型语言模型 Gemini 4 Hydrogen 作为执行者，规则由九个学习者在 6 轮训练中生成；采用多层次 harness（tier 1/2）、固定物理时钟、样本间隔 25/20 tick；统计上应用配对检验、簇级 Bootstrap、精确符号翻转检验、调和平均聚合以及置信区间估计。 主要数据集：Super Mario Bros. 的 3 个阶段（World 1‑1、2‑1、1‑4），共 324 条基线/训练/冻结 episode；历史 World 1‑1 批次 120 条（含 5 条清关）；短任务档案 531 条（20 个任务、5 组模型）。 与基线相比，冻结阶段的调和得分从 9.88 提升至 13.81（+39.8%），但通过后置执行者‑无规则对照发现，约 78% 的提升来自执行者自身差异（executor swap），规则效应仅约 21%（+0.86）。在短任务上，单回合提升约 15 个通过（从 62→77），但与独立重试相比差异不显著，表明 scaffolding 并未真正提升性能。 样本量小（仅 9 位学习者、单次训练），缺乏多次训练/多次执行者对照，导致学习者层面推断功效不足；执行者‑无规则对照仅收集一次，受平台漂移和随机波动影响；规则效应估计区间宽大，无法排除零；未能检验模型在新阶段/新游戏上的泛化，也未能证明递归自学习的真实性。

---

## 632. KEEPSIGN: Keeping Manual and Non-Manual Cues in 3D Sign Language Motion Through Occlusion and Blur

**arXiv ID:** 2612.17011 | [PDF](https://arxiv.org/pdf/2612.17011v1)

**作者:** Gloria Isotton `[一作]` (University of Trento), Elisa Ricci `[通讯]` (University of Trento)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Restoration` `Transformer` `Video` `Sequential`

提出了名为 KEEPSIGN 的 3D SMPL-X 重建管道，能够在单目手语视频中同时恢复被手部运动模糊和手-脸遮挡所损失的手形与面部表情。 通过对每帧的手部和面部可靠性评分，结合无训练的手形保持传播和基于合成遮挡训练的时序面部残差网络，首次实现对手语中的手部运动模糊和手-脸遮挡的统一恢复。 采用冻结的 GVHMR、WiLoR、Sapiens2 等估计器进行初步体、手、面部预测，使用双向 Transformer 时序残差模型与相似手形传播机制进行手部修复，并通过合成手-脸遮挡数据训练面部残差网络，最终通过形状优化和时间平滑融合得到一致的 SMPL-X 动作序列。 在德国手语 DGS、中文手语 CSL、4D 体扫描 DGS 57 符号、越南手语 Vietsign 多视角等数据集上进行评估与训练。 与 PIXIE、SGNify、DexAvatar 等公开方法对比，TR‑V2V、PA‑MPVE 与 LVE‑ms 指标均取得最低误差；在连续手语识别任务中 WER 降低 3.9–6.0 点，在翻译任务中 BLEU‑4 提升 4.6 点。 需要相邻帧的可靠性支持，长期模糊或遮挡时恢复效果受限；仅在连续手语的下游任务中验证，缺乏大规模真实 3D 标注的直接评估。

---

## 633. PersistentMem: Continual 3D Memory for Long-Horizon Video World Models

**arXiv ID:** 2612.16990 | [PDF](https://arxiv.org/pdf/2612.16990v1)

**作者:** Jiaxing Yu `[一作]` (Nanjing University), Yanwen Guo `[通讯]` (Nanjing University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Video` `World Model` `Transformer` `Diffusion model` `Image` `Multimodality` `Benchmark`

提出一种持续的3D记忆框架 PersistentMem，能够在长时程视频世界模型中保持场景几何与外观的一致性，支持摄像机轨迹重访时的空间一致生成。 核心创新点包括：①保存独立的 RGB‑D 关键帧并通过几何对齐纳入共享稀疏八叉树；②使用覆盖度引导的几何选择策略，按增量覆盖率挑选互补局部几何；③三阶段训练方案，将生成历史、抗漂移训练与记忆条件逐步融入生成器，显著提升长期一致性。 技术实现基于预训练的 33B MiniMax‑H3 生成器，加入摄像机适配器；利用 MapAnything 估计深度并构建 RGB‑D 关键帧；通过稀疏八叉树实现空间索引与层次查询；生成器使用冻结的 VAE 对渲染帧编码为记忆潜在，并在 Transformer 中作为空间条件；三阶段流匹配训练（Stage 1–3）逐步强化记忆使用和漂移抑制。 训练数据：Context‑as‑Memory（10k 短片）+ SpatialVID（10k 短片）；评测数据：WorldScore 基准（100 个静态场景）以及自定义带重访的摄像机轨迹；使用 Qwen3‑VL‑8B‑Instruct 生成新视频字幕。 与 Lyra 2.0、SolarWM、OctWorld、AlayaWorld 等四大基线比较。WorldScore 平均分第二，仅次于 AlayaWorld；在重访一致性（LPIPS/SSIM/PSNR）上均位列首位，LPIPS 最低、SSIM 与 PSNR 最高。对长时程生成（8–14 片段）亦保持最低误差，证明记忆机制在延长轨迹后仍能稳定重现场景。 局限性：①跨视角几何一致性仍不及最强基线，需进一步提升全局几何对齐；②稀疏八叉树和关键帧存储随生成长度增长，内存消耗不可忽视；③对深度估计误差和摄像机姿态漂移敏感，仍可能在极端场景中出现细节失真。

---

## 634. How Far May the Assistant Go? Reading Delegation Limits and Testing Conditional Instructions with Their Authors

**arXiv ID:** 2612.17008 | [PDF](https://arxiv.org/pdf/2612.17008v1)

**作者:** Madhav Sunil `[一作]` `[通讯]` (Vellore Institute of Technology), Madhav Sunil (Vellore Institute of Technology)

**关键词:** `Human-Computer Interaction` `Classification` `Recognition` `Transformer` `Large Language Model` `Text`

本研究通过让17位用户编写并标注255条手机助手请求，评估多种读者（规则、词法分类器、1.7B模型）对用户设定的委托限额的识别准确性，并针对条件限额提出“条件编译器”与“最小测试集”方法以实现确认与执行； 创新点包括：①将用户限额的多级标注转化为序数分类评估并量化错误成本边界；②基于条件的有限行为识别，推导最小固定套件大小与可适应提问的上界，并证明读者组合与读取的加法与乘法关系；③在设备上实现对已确认限额的实时写入检查，证明仅凭记录版本不足以防止并发修改导致的违规写入。 主要技术：正则表达式规则读者、逻辑回归词法分类器、Qwen3-1.7B模型、精确的错误成本分析、测试覆盖与教导集理论、组合与分解的最小套件证明、基于版本控制的并发写入检测。 使用的数据集为17位作者自编的255条请求，包含6级限额标签（拒绝、查看、批准、准备、条件、执行）及20条条件句的手工标注；此外在实验中使用了20条解析条件构成的测试集和模拟的设备上写入日志。 与规则、词法分类器、1.7B模型等读者比较显示：规则读者在准确率上领先（71%），模型仅21%；在错误成本曲线下，规则在大多数成本比例下占优；条件编译器在已覆盖条件的四个样本中实现100%确认率，且所需固定套件极小（2-3个案例），可适应提问数量与理论上限相符。 局限性包括：样本量小且来自作者熟人，缺乏外部验证；仅评估单一模型配置，未探究其他模型与校准方法；条件解析仅支持有限字段和词典，无法处理复杂依赖与动态状态；实验仅在自建的简易应用上进行，未覆盖真实业务场景；未测量执行层面的时间成本与用户交互成本。

---

## 635. PhysDuo: Learning Self and Pairwise Contact Dynamics for Compositional Multi-Object Simulation

**arXiv ID:** 2612.16958 | [PDF](https://arxiv.org/pdf/2612.16958v1)

**作者:** Zhuoman Liu `[一作]` (University of Pennsylvania), Lingjie Liu `[通讯]` (University of Pennsylvania)

**关键词:** `Computer Vision and Pattern Recognition` `Physics Related` `Transformer` `Flow-based Model` `Point Cloud`

提出一种可组合的神经点云刚体模拟器，利用单体轨迹学习自运动模型，利用两体碰撞轨迹学习配对接触模型，并通过顺序组合实现多体场景的零训练泛化。 创新点在于：①将刚体动力学拆解为时步条件的自动力学与可复用的配对接触动力学；②通过线性动量约束和学习的接触门控实现物理一致的接触响应；③在多体推理中采用顺序组合与碰撞检测，兼顾非光滑动力学与交互依赖。 使用了时步条件自回归Transformer（PointST-DiT）实现自动力学预测；配对接触模型采用双物体联合编码、线性动量约束与接触门控；同时使用Kabsch对齐恢复刚体变换；训练采用流匹配与多任务损失。 主要数据集为 MOVi（A、B、S）与由 Kubric+PyBullet 生成的单体与两体轨迹数据集，后者用于训练配对接触模型。 与 HOPNet、RigidFormer、PhysiFormer 等现有神经刚体模拟器对比。结果显示在 MOVi 数据集上位置 RMSE、vIoU 及物理可行性指标均优于基线；在极大场景（最高 1,219 体）实现零训练泛化，且在不同时间步长下保持稳定性能。 局限性包括：仅适用于刚体；对同步多接触仍易产生顺序依赖导致误差；偶有旋转漂移；模型对非刚性变形尚未覆盖。

---

## 636. Concordia Island: A Sandbox World for Evaluating Psychology with Generative Agents

**arXiv ID:** 2612.16981 | [PDF](https://arxiv.org/pdf/2612.16981v1)

**作者:** Logan Cross `[一作]`, Joel Z. Leibo `[通讯]`

**关键词:** `Multiagent Systems` `Generation` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Text` `Tabular` `Time Series`

构建了可扩展的沙盒世界 Concordia Island，用于模拟 100 名代理人的日常生活，并提出了一套综合评估框架，用心理测量与自动化定性分析来验证代理人心理与行为的一致性。 创新点在于：①将大型语言模型与多代理社会模拟结合，支持长时序、非线性事件冲击；②设计了基于心理测量（人格、情绪、生活满意度）的连续评估方法；③引入两种自动化定性审计（框架驱动与归纳编码）来系统评估数十GB日志的真实性与深度。 技术上使用了 Gemini、Gemma、Qwen 等大语言模型，三种决策逻辑（Minimal、Rational、Enacted Self Agent）以及 Concordia 框架的事件、记忆与行动链；心理测量采用 BFI‑2、SWLS、GHQ‑12、MEMS 等问卷，定性审计采用 LLM 审计器与 HICode 分层编码。 数据集为合成的 100 个人格档案（基于 10 个心理维度与真实地区分布生成），以及在沙盒中产生的完整日志、情绪量表和日记；实验覆盖 3×5 的模型与决策逻辑组合，模拟两周共 100 天。 通过纵向基线稳定性、冲击后敏感度、问卷可靠性（ICC）、构念效度（与人类相关矩阵比较）以及情感因子一致性（ϕ）进行比较。结果显示 ESA 与 Gemini‑2.5‑Flash 在多数指标上表现最佳，能捕捉长期工作失去后的“创伤”与短期抢劫后的恢复，但整体仍未达到“居住”(fidelity ≥75)水平；情感粒度低于人类，且不同模型出现“监视陷阱”“锁定循环”等失败模式。 局限包括：①情感结构的粒度不足，无法完全重现人类七因素模型；②模型偏差与文化刻板印象随底层 LLM 变化而放大；③评估仍依赖预先设计的问卷与自动化审计，可能遗漏细微社会动态；④无法完全验证跨文化真实性，需进一步与本土专家合作。

---

## 637. Budgeted Memory Updates and Selective High-Resolution Refinement for Few-Shot Industrial Anomaly Detection

**arXiv ID:** 2612.16943 | [PDF](https://arxiv.org/pdf/2612.16943v1)

**作者:** Zicong Chen `[一作]` (Hong Kong University of Science and Technology), Siyuan Yu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Contrastive Learning` `Image`

在少样本工业缺陷检测任务中，提出并评估了一种分辨率路由模型，该模型在不同分辨率（224、448、896）下完成候选筛选、特征银行更新和高分辨率异常映射；并与传统模板差分和官方AnomalyDINO方法做系统对比。 创新点包括：①采用分辨率路由策略，将低分辨率用于快速筛选，高分辨率仅对报警图像进行重映射；②在少样本情景下实现冻结特征的预算化内存更新，减少假警报且仅略降低召回；③在同一支持样本下对多种方法进行公平比较。 技术手段主要包括：基于DINOv2的冻结视觉特征提取、最近邻异常检测、分辨率多级特征缓存与更新、模板差分基线以及CPU/Faiss或GPU/PyTorch检索实现。 使用了VisA 1类拆分数据集，共六个类别（candle、capsules、cashew、chewing gum、fryum、pipe fryum），测试集包含960张图像（含正常与异常）。 方法对比：与模板差分（图像AUROC~62%）和官方AnomalyDINO（图像AUROC~95%）同等支持样本下对比；在一-shot场景下，改进模型实现图像AUROC 95.35%、像素AUROC 98.46%，多shot场景下提升幅度更小但始终保持最高；更新后FPR显著下降（从48%降至26%），召回略降。 局限性：固定阈值下假警报下降伴随召回略低；高分辨率映射占用显存与推理时间较高；缺陷尺寸对不同分辨率贡献未独立评估；实验仅在VisA上验证，跨数据集泛化待进一步研究。

---

## 638. MoG: Exploring Efficient 3D Gaussian Splatting with Mixture of Gaussians via Dynamic Routing

**arXiv ID:** 2612.16948 | [PDF](https://arxiv.org/pdf/2612.16948v1)

**作者:** Bainian Liu `[一作]` (Shanghai Jiao Tong University), Haibing Guan `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Gaussian Splatting` `Mixture of Experts` `Image`

为 3D Gaussian Splatting 引入视角自适应的动态路由框架 MoG，在渲染时根据相机姿态动态挑选高效的 Gaussian 集合，显著降低 GPU 内存占用与渲染延迟。 创新点在于：1) 为每个 Gaussian 增添 16 字节轻量级视图属性并使用直通估计器（straight‑through estimator）实现训练时的动态路由；2) 通过视角相似度（cosine similarity）快速生成二值掩码，避免 MLP 计算开销；3) 结合内存高效的分块加载与异步传输，使动态稀疏能够在推理阶段直接提升性能。 技术包括：3D Gaussian Splatting、Mixture‑of‑Experts 视图路由思想、Gumbel‑Softmax + 直通估计、内存高效的 GPU/CPU 切分加载、稀疏前向排序与渲染、正则化路由损失（squared routing loss）以控制稀疏度。 使用了 Tanks & Temples、Deep Blending、Mip‑NeRF360 三大真实世界数据集，累计 13 个场景进行训练与评估。 与 vanilla 3DGS、Compact3DGS、LightGaussian、MaskGaussian、RDO‑Gaussian 等基线对比，MoG 在平均每视角活跃 Gaussian 数量上降低 63%，峰值 GPU 内存降低 60%，渲染帧率提升 2.59×，且在 PSNR/SSIM/LPIPS 上与密集 3DGS 相当甚至略优，表明动态稀疏可在保持质量的前提下显著提升资源利用。 局限性包括：1) 需要为每个场景训练一次，路由属性固定在推理阶段；2) 视角相似度仅基于相机位置与 Gaussian 位置，未考虑更复杂的光照/遮挡变化；3) 对极端高分辨率或极大场景，仍可能面临 GPU 内存瓶颈，需进一步结合压缩量化等方法。

---

## 639. CMed-Eval: A Systematic Chinese Medical Benchmark for Evaluating Large Language Models

**arXiv ID:** 2612.16947 | [PDF](https://arxiv.org/pdf/2612.16947v1)

**作者:** Mengchen Zhao `[一作]` (Harbin Institute of Technology), Qingcai Chen `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computation and Language` `Benchmark` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Biomedical Data`

构建了 CMed-Eval 中文医学评测基准，涵盖知识挖掘、知识应用和医学伦理三大任务族，共 19 个子数据集和 215,152 条样本。 创新点在于：① 采用逐步递进的任务设计，系统评估 LLM 在知识提取、知识利用和伦理推理的综合能力；② 将罕见病诊疗数据纳入；③ 对比通用与医学专属 LLM，并对两款模型进行指令微调。 主要技术包括：基于统一指令模板的文本生成与抽取；低秩适配（LoRA）进行指令微调；多种评价指标（Micro‑F1、Accuracy、BLEU）及 LLM‑judge 对伦理答案的评估。 使用的数据集来源于中国医学协会 30 万条高质量医学文献、疾病诊疗指南、医学院教材、医学考试题库、医学知识图谱，以及公开/私有数据的改写与 GPT‑4 生成。 评估方法：零样本、3‑shot、5‑shot 的 few‑shot 推理；对 Qwen1.5-14B 与 Baichuan2-13B 进行 LoRA 微调后再测；对比基准模型与微调模型的性能。实验结果显示 GPT‑4 在绝大多数子数据集上领先，指令微调在知识挖掘任务提升最大，隐式知识与伦理任务提升较小，且微调后仍存在局部退化。 局限性包括：① 指令微调收益递减，无法显著提升复杂知识推理与伦理判断；② 微调与 in‑context 示例并非叠加式提升，部分任务出现非单调下降；③ 通用模型表现优于医学专属模型，提示医学 LLM 训练仍需扩展到结构化抽取、复杂推理与伦理训练。

---

## 640. Reliability Must Be A Protocol-Level Requirement of the Agentic Web

**arXiv ID:** 2612.16953 | [PDF](https://arxiv.org/pdf/2612.16953v1)

**作者:** Vishesh Narayan `[一作]` (University of Maryland), Ashok Agrawala `[通讯]`

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text`

提出并实现了 Agent Contract Protocol（ACP），一种面向多代理系统的会话层协议，用以消除在无状态、请求-响应协议（如 MCP）下出现的错误承诺（False Commitment）问题。 创新点在于：①使用持久化上下文句柄让协议层对会话状态有明确可访问的引用；②引入结构化错误信号，使错误类型和纠正信息能够在会话内被直接处理；③通过确定性任务边界（Deterministic Task Bounds）在输出提交前强制执行执行层验证，确保语义正确性；④通过对多模型、多基准的系统性实验验证了该设计的通用可靠性。 技术手段包括：会话层协议设计（持久化句柄、错误类型化、任务边界约束）；执行层验证（unit test、SQL执行、约束检查等）；噪声注入框架（在工具输出层对语义进行破坏）；以及对比实验框架（与 MCP、Self-Refine、LLM-as-Judge 等基线进行对照）。 使用四个公开基准：APPS（代码生成）、InterCode-Spider（多轮 SQL）、SWE-bench Verified（软件修复）、TravelPlanner（受约束规划），并在三类模型（OpenAI GPT-4o-mini、Anthropic Claude Haiku 4.5、Google Gemini 2.5 Flash）上进行测试。 比较方法：在每个基准下注入不同级别（ε∈{0.0–0.6}）的语义噪声，使用相同的执行 oracle 对 ACP 与 MCP 进行评估。结果显示：ACP 的 False Commitment Rate（FCR）始终为 0.0，MCP 的 FCR 随噪声线性上升（0.27–1.0）。在多步流水线实验中，ACP 保持 100% 产出率，而 MCP 的产出率呈指数衰减，最大差距达 90%。此外，ACP 在更强模型（Claude Haiku 4.5）下还能保持更高的总正确率（TCR），说明协议并未削弱模型能力。 局限性包括：①依赖可确定的执行 oracle，若无 oracle 或仅使用 LLM 评判，ACP 的优势消失；②会话层验证会增加 token 费用（低噪声下约 16 倍，噪声高时成本差距可缩小到 2.7 倍）；③噪声注入为人工设计的语义破坏，未覆盖真实工具错误、推理错误或对抗攻击；④仅评估了可正式验证的任务，对开放式生成类任务效果未知；⑤多域、多步骤流水线实验仅限于代码生成链，未覆盖跨领域协作；⑥未考虑大规模部署时会话状态维护的基础设施成本。

---

## 641. Deadline-Aware LLM-Assisted Task Offloading for Multi-access Edge Computing

**arXiv ID:** 2612.17007 | [PDF](https://arxiv.org/pdf/2612.17007v1)

**作者:** Danial Shafaie `[一作]` (Barcelona Supercomputing Center), Elli Kartsakli `[通讯]` (Barcelona Supercomputing Center)

**关键词:** `Networking and Internet Architecture` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Time Series` `Tabular`

本文提出了一种基于大语言模型的期限感知 MEC 任务卸载框架，并在运行时通过安全层确保决策满足时限。 创新点在于将 LLM 推理延迟显式加入调度决策约束，设计了 on‑time 响应度量，并实现了 prompt‑only 与 fine‑tuned 控制器的对比。 技术包括结构化文本编码、LLM（如 Qwen3‑4B）推理、LoRA 细调、运行时超时检查和后备 Greedy 策略。 使用仿真生成的随机移动、任务生成和队列状态数据集，未采用公开真实数据集。 与 Greedy 和 Exact Oracle 基线对比，fine‑tuned LLM 在平均任务延迟和违约率上均优于 prompt‑only，且在满足控制时限下能保持高 on‑time 率；然而，当控制时限紧张时后备策略使用率显著上升。 局限性包括 LLM 推理时间对实时性构成瓶颈、细调成本高、仅在仿真环境验证，缺乏真实网络部署与鲁棒性评估。

---

## 642. Training Mask Design Influences Generalization More Than Training Accuracy in Neuron Segmentation

**arXiv ID:** 2612.16931 | [PDF](https://arxiv.org/pdf/2612.16931v1)

**作者:** Gerard Villarroya-Piqué `[一作]` (University of Oviedo), Angel Rio-Alvarez `[通讯]` (University of Oviedo)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Data-Centric Learning` `Explainability and Interpretability` `Image` `Biomedical Data` `Time Series`

研究神经元实例分割，比较专家标注与自动生成标注对深度学习模型泛化的影响，并提出可扩展的自动标注+数据增强方案。 证明标签几何一致性比高精细标注更能提升跨域泛化；提出基于椭圆拟合与形态学的自动标注管道；系统评估标签噪声与几何特征对模型鲁棒性的影响。 使用YOLOv11实例分割框架，结合高斯模糊+Otsu阈值、椭圆拟合、形态学处理的标签生成算法，进行数据增强（旋转）和Grad‑CAM分析。 采用746张自采相位对比图（D‑PhC）分为专家/算法标注；40张时间序列相位对比图（D‑TL）；9600张BBBC005模拟神经元图（D‑Sy）进行交叉验证。 在训练、内部验证以及三类跨域测试（D‑PhC交叉、D‑TL、D‑Sy）使用mAP@0.5和Precision‑Recall AUC比较模型性能；结果显示算法标注模型在跨域上显著优于专家标注，数据扩充进一步提升鲁棒性。 限制包括单实验室单设备数据来源、训练集仅373张、批量大小受限导致部分指标受影响、合成数据缺乏实例分割真值，可能限制对其他相位对比设置的推广。

---

## 643. Verifying Feedback Before Scheduling: Zero-Trust Link Adaptation under Adversarial CSI

**arXiv ID:** 2612.17018 | [PDF](https://arxiv.org/pdf/2612.17018v1)

**作者:** Ryan Barker `[一作]` (Clemson University), Joseph Boccuzzi `[通讯]` (NVIDIA Corporation)

**关键词:** `Networking and Internet Architecture` `Adversarial Attack` `Safty and Privacy` `Optimization` `Mixture of Experts` `Reinforcement Learning` `Time Series`

提出了基站侧的 Zero-Trust Link Adaptation（ZT‑LA）框架，在调度前通过多证据验证器对 UE 上报的反馈进行可信度评估，并通过预配置的门限保护或可学习的残差控制器限制调度权责。 创新点在于：①将信道反馈验证与调度决策分离，形成“可信度+最小特权”结构；②构建了五流混合专家验证器（channel‑reference, spatial, dynamics, HARQ/BLER, controller state）；③提供了可学习的 bounded‑PPO 残差策略和硬性 guard，形成多备选安全执行方案；④发布了 Wheatley‑CSI 数据集，包含 28,695 条带攻击与正向对比的多渠道、跨控制器的完整调度记录。 技术手段包括：混合专家（Mixture‑of‑Experts）验证器、逻辑回归/阈值门限、Proximal Policy Optimization（PPO）残差学习、DQN 对比、以及 Sionna PHY 模拟和 Urban Canyon Ray‑Tracing 渲染。 使用 Wheatley‑CSI 数据集，该数据集覆盖 8 种攻击操作者、8 种信道模型（AWGN, TDL‑C/D, CDL‑A, Urban Canyon）以及三种 LA 控制器（OLLA、SALAD、SALAD‑with‑CQI），共 5,739 配置、5 种 seed，共 28,695 条场景。 与传统 LA（无防护）和硬性 guard 做对比。实验表明：在 978 个可评估单元中，ZT‑LA 的全融合验证器在四类攻击（CQI/SINR、振荡、定向尾部、RI/PMI/HARQ）上均实现 0 误识率；在 505 个单元内，学习型残差与 guard 的后验 Pareto envelope 超越两者；在 273 个单元中残差主导，RUE 提升可达 0.209；但在频率选择性环境下，残差往往被 guard 取代。 主要局限：①验证器使用了完美的当期信道/空间证据（oracle），未考虑实际测量误差与时延；②残差控制仅限于宽带 SINR 调整和单一层次的 rank 限制，无法处理频率选择性误差；③未实现 RB/PRG 索引级的调度决策；④实验仅评估第一轮解码、基于表格 BLER；⑤缺少在线覆盖率选择器，后验 Pareto 仅为离线评估。

---

## 644. When Does Periodic Synchronization Improve Time to Accuracy? A Characterization of Data-Parallel Deep Learning over Physical and Emulated Wide-Area Networks

**arXiv ID:** 2612.17020 | [PDF](https://arxiv.org/pdf/2612.17020v1)

**作者:** Imane Ettifouri `[一作]` (Mohammed V University), Claude Tadonki `[通讯]` (MINES Paris--PSL)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Convolutional Neural Network` `Image`

本论文对比了分布式深度学习中三种同步策略（DDP、LocalSGD和CPDP），在同一硬件环境下评估其在局域网、实际跨站WAN以及受控速率/延迟链接上的训练时间、准确率与收敛速度； 创新点在于：①系统化评估周期同步对时间到目标准确率的影响，揭示不同同步周期对训练时间和峰值准确率的权衡；②通过受控速率/延迟实验与真实WAN实验对比，证明单流吞吐率和Ping RTT并不能预测NCCL训练时间；③提出实用的K选择流程和在真实网络路径上验证周期同步的实用性。 使用PyTorch 2.8 + NCCL 2.27在四张NVIDIA A100 GPU上实现；采用LocalSGD（局部更新+周期平均）和CPDP（在LocalSGD基础上加入外部动量修正）两种周期同步方法，并与传统DDP做对比。 使用ResNet‑50模型训练CIFAR‑100数据集，采用32×32图像、批量大小256、100个epoch、SGD+动量、权重衰减、Cosine学习率退火。 比较指标为：时间到70%准确率（TTT）、100个epoch总训练时间以及峰值测试准确率。实验结果显示：在局域网下，LocalSGD K=32比DDP快2.35×，在Nancy–Lille WAN下快3.87×，在受控速率下最快可达6.69×；CPDP在峰值准确率上比对应LocalSGD高0.23–0.48个百分点，但达到70%所需时间比LocalSGD慢13–29%。 限制包括：仅测试单一模型（ResNet‑50）和数据集（CIFAR‑100），仅使用四张GPU，未覆盖更多模型、优化器或更大规模集群；实验环境仅为Grid'5000和Nancy–Lille两路网络，无法直接推广到其他WAN或多站点部署；K的最佳值受具体网络速率和延迟的影响，需要在目标环境中再次验证。

---

## 645. Planning with Horn Inclusions under Coherence Update Semantics in DL-Lite (Extended Version)

**arXiv ID:** 2612.17000 | [PDF](https://arxiv.org/pdf/2612.17000v1)

**作者:** Stefan Borgwardt `[一作]` (TU Dresden), Gabriele Röger `[通讯]` (University of Basel)

**关键词:** `Artificial Intelligence`

本文提出了一种优先级一致性更新语义（PCUS）用于 Horn DL‑Lite 本体，继而定义了优先级一致性显式输入知识与动作基（pceKAB），并给出了从 pceKAB 到 PDDL 的多项式编译方案，能够在经典规划器中执行包含本体约束的规划任务。 创新点包括：①在一致性更新语义中加入对左侧并且式的优先级排序，解决删除多重蕴含时的歧义；②将 PCUS 迁移到规划层面，形成 pceKAB，并实现与现有 ceKAB 语义的比较；③提供完整的 Datalog⁺ 重写程序实现 PCUS，保持语义唯一性、最小变更和语法无关性；④给出多项式编译到 PDDL 并证明计划存在性问题的 PSPACE‑完备性。 主要技术包括：优先级一致性更新语义（PCUS）、pceKAB 框架、Datalog⁺ 程序重写、ECQ（扩展连接查询）以及基于 PDDL 2.1 的编译与规划。 使用了多个基准集：经典的 Blocks、Cats^⋆、Elevator、TPSA、VTA、VTA‑Roles、TaskAssign、Robot、Drones、RobotConj；对 Drones 与 RobotConj 进行了扩展以支持 Horn DL‑Lite（Drones^⋆、RobotConj^⋆）；另外新增 PhoneAssembly 基准用于验证更复杂本体的可行性。 与 eKAB、ceKAB 进行对比实验。结果显示：pceKAB 在大多数领域的可解比例与 ceKAB 相近；在 Blocks 和 Robot 领域，编译规模与搜索时间受到影响；在包含并且式的 Drones^⋆、RobotConj^⋆ 基准中，pceKAB 能够解决更多实例，虽然规划时间略高于 eKAB。总体性能仍保持良好，能够在 30 分钟时间限制内求解大部分实例。 局限性：仅支持 Horn DL‑Lite 本体；不支持可传递角色、限定角色限制等更强的 DL 表达能力；在某些领域（如 Blocks）编译后 PDDL 规模大幅增加，导致规划时间延长；对本体的优先级排序需要手工指定；在实际大规模本体中可能面临推理与更新的计算瓶颈。

---

## 646. RSIGames-Play: A Receipt-Grounded Framework for Cross-Episode Game Learning, Execution Contracts, and Reproducibility Boundaries

**arXiv ID:** 2612.17004 | [PDF](https://arxiv.org/pdf/2612.17004v1)

**作者:** Lin Wang `[一作]` (Coolnext), ChiHeng Xu `[通讯]` (Coolnext)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Video` `Sequential` `Benchmark`

设计并实现了RSIGames-Play框架，使用receipt‑grounded execution与 evidence‑checked learning，实现了实时游戏中安全、可复现的跨期学习。 创新点在于：①通过游戏端确认的收据将每个动作与其物理结果绑定，消除误归因错误；②学习层仅接受 receipt‑backed paired evidence，保证规则推理基于真实执行；③提供完整的可复现性阶梯（R0–R2）以及案例验证方法。 技术实现包括：Python/Node框架、文件锁与 write‑ahead 日志、idempotent intent 机制、工具调用接口、LLM（GPT‑6.2、DeepSeek）决策、离线 Replay、paired‑test、统计与验证脚本。 数据集与实验环境包括：CAIRNFALL 实时 Boss 赛跑（10 boss，90 场训练、30 场接受）；MiniGrid（LavaGap、DoorKey 等，共 62 场、1,050 步）；Taxi‑v4；以及 15.16 小时 GTA VI 故事模式录制（尚未公开）。 评估方法：利用 R0–R2 可复现性阶梯进行验证；在 CAIRNFALL 封闭种子上冻结控制器获得 28/30 胜率；LavaGap 规则在 53 个未见布局上 TP=47、FP=0；Runtime latency 观察到 1–3 ms 内完成，单次模型推理平均约 2 s。 限制：①缺少对比器实验，未能显式评估规则带来的行为提升；②学习者可访问游戏源码且已在特定 boss 上训练，结果不具普适性；③框架依赖可信 adapter，无法保证 exact‑once 执行；④仅在单机环境下测试；⑤商业游戏展示缺乏完整的可复现性与自动成功检测。

---

## 647. DAM: Accelerating Out-of-Core GNN Training by Co-Optimizing Feature Access Shaping and NVMe Command Formation

**arXiv ID:** 2612.16987 | [PDF](https://arxiv.org/pdf/2612.16987v1)

**作者:** Gongqingjian Jiang `[一作]` (National University Of Defense Technology), Dongsheng Li `[通讯]` (National University Of Defense Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Graph Neural Network` `Graph`

在单机大规模离线GNN训练中，通过共同优化NVMe命令生成与特征访问形状，提升SSD读带宽并降低训练停顿。 创新点在于基于测量SSD带宽的设备感知读策略，并结合离线特征布局、窗口聚合采样和低成本NVMe命令拆分，实现在同一硬件上显著提升多行读取效率。 使用GPU直连SSD读取、动态规划命令分割、窗口聚合特征获取、交叉批邻居采样以及流水线并行传输等技术。 采用 Papers100M、IGB-full、ClueWeb12、UK-2014 子图及全图等五个大型图数据集进行评估。 与 GIDS、Hyperion、DiGiT 等基线系统对比，SSD读带宽提升 22.4–152.7%，epoch 训练时间缩短 26.5–73.8%，同时保持模型精度与基线相当。 局限性包括仍受SSD随机读取特性限制、对页面对齐的命令拆分复杂性，以及单节点CPU缓存规模和多SSD扩展性的潜在瓶颈。

---

## 648. Can Coding Agents Build Search Engines?

**arXiv ID:** 2612.16984 | [PDF](https://arxiv.org/pdf/2612.16984v1)

**作者:** Jianlyu Chen `[一作]` (University of Science and Technology of China), Zheng Liu `[通讯]` (Beijing Academy of Artificial Intelligence)

**关键词:** `Information Retrieval` `Retrieval` `Optimization` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Multimodality` `Biomedical Data` `Tabular` `Benchmark`

提出并实现了一个包含47个容器化、基于Harbor的搜索引擎开发任务的基准，评估编码代理在核心搜索管线、模型训练和检索增强生成等场景下的自主构建与优化能力。 创新点在于：① 将搜索系统的端到端开发过程（从需求解析到代码实现再到性能验证）封装为可复现、可审计的容器化任务；② 通过公开验证与私有持久评估相结合的双阶段协议，确保功能、运行时与合规性门槛；③ 识别并量化了四大瓶颈（设计匹配、质量‑效率平衡、验证反馈利用、公共数据过拟合），为未来编码代理的改进提供实证依据。 使用了基础模型（Claude、GPT‑6系列、DeepSeek、Kimi、GLM 等）、编码代理（Claude Code、Codex CLI）、Harbor 容器化框架、LLM 评判器、API 成本监控与可视化工具。 基准任务涵盖多种数据类型（无结构文本、长文档、多模态、结构化、源代码、原始嵌入）与领域（生物医学、法律、金融等），任务来源于生产工作流和顶级论文，公开验证集规模从 3–8 个查询到 100+，私有持久评估采用更大规模、难度更高的查询集合。 通过对 14 种代理配置（6 家业界专有模型 + 8 开源模型）进行单次跑测，使用 Score@1 作为统一指标；Claude Fable 5.2/Claude Code 以 52.7 % 最高得分领先；其余代理全部低于 30 %，并在成本‑得分 Pareto 前沿上呈现出显著的性能与费用权衡；统计显著性检验表明顶级专有模型与下游模型之间存在显著差距。 局限性包括：① 评测仅为单次跑测，未覆盖多次迭代的鲁棒性；② 对成本与资源需求的关注导致部分实验在高成本模型上不可复制；③ 开源模型性能远低于专有模型，表明当前代理技术在搜索系统构建上仍受限；④ 四大瓶颈表明代理在任务理解、资源约束下的优化、验证利用与泛化方面尚需改进；⑤ 缺乏与人工设计系统的直接对比，难以量化“自主性”提升幅度。

---

## 649. Reinforcement Learning for Memory-Aware Equivalence Checking of Quantum Circuits

**arXiv ID:** 2612.16973 | [PDF](https://arxiv.org/pdf/2612.16973v1)

**作者:** Suhaib Al-Rousan `[一作]` (Aalborg University), Kim Guldstrand Larsen `[通讯]` (Aalborg University)

**关键词:** `Machine Learning` `Reinforcement Learning` `Graph`

设计并训练了一个基于强化学习的门选择框架，用于在量子电路等价检查中控制决策图中间表示的增长，并配合局部等价区块预处理。 创新点在于把门选择从传统的贪婪两门并行扩展到全前沿可选，并利用RL学习到的策略与前沿“窥视”特征共同最小化中间节点数；同时提出了可声称可消除的局部聚类预处理。 主要技术包括量子决策图（DD）等价检查、马尔科夫决策过程建模、掩码PPO强化学习、门特征与前沿窥视特征、局部集群匹配预处理。 使用 MQT Bench 的 156 对等价电路（2–20 qubits）以及 185 对（含 29 非等价）作为实验集，并在 969 条随机等价电路上进一步验证。 与基线贪婪、按序、比例、单步前瞻以及 QCEC 的决策图调度相比，RL 框架在等价检查中平均峰值节点数仅 7.8（最大 40），显著低于基线的 4–1.4×10⁴；预处理可直接通过 126 对不构建 DD；运行时间在可接受范围内（大约 58 ms/对）。 局限性包括：对更大（>64 qubit）或高度混排的电路仍易受决策图爆炸限制；需要先前训练的 RL 模型，对不同编译器/设备的泛化仍受限；预处理参数需要手工设定；当前方法不处理电路的置换不变性。

---

## 650. Think Like Doctor Strange: Marginalizing over Imagined Futures in Latent World-Action Models

**arXiv ID:** 2612.16972 | [PDF](https://arxiv.org/pdf/2612.16972v1)

**作者:** Jiayi Zhou `[一作]` (Hong Kong Baptist University), Kaiyang Zhou `[通讯]` (Hong Kong Baptist University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `World Model` `Diffusion model` `Video` `Time Series` `Sequential`

提出了MIRAI，一种在无动作标签视频上自监督预训练的潜在世界-动作模型，并在测试时对多重潜在未来进行边际化，以提升机器人控制的鲁棒性和性能。 创新点：1）将潜在动作学习与视频世界模型统一到同一潜在空间，消除对伪标签对齐的需求；2）在测试时通过采样多重未来并采用最小贝叶斯风险（MBR）解码实现潜在动作的边际化，从而显著降低单一未来预测误差的影响。 技术手段：VAE潜在空间、Transformer逆向动力学模型(IDM)与前向动力学模型(FDM)、VQ编码、DiT视频世界模型、噪声匹配损失、MBR解码。 使用数据集：约1,400小时无标签机器人与人类视频（Open X-Embodiment、Ego4D），以及LIBERO、CALVIN、LIBERO-Plus、以及实地AgileX PiPER机器人实验环境。 与π_0.5、LingBot-VA、UniVLA等基线对比，MIRAI在LIBERO平均成功率达98.8%，在LIBERO-Plus为79.3%，在CALVIN ABC→D中连续任务完成数从3.73提升至4.34，并在实地机器人任务中获得最高平均成功率，显示出显著的性能优势。 局限性：预训练数据量有限（1,400h）；推理速度相对慢（单未来约0.85s，N=10时约5s/动作块）；对背景变化的鲁棒性仍不足；受限于短clip长度，长序列任务表现有限。

---

## 651. LLM-Human Agreement in AES: A Meta-Analysis of Studies Using TOEFL11

**arXiv ID:** 2612.17029 | [PDF](https://arxiv.org/pdf/2612.17029v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 652. HIAC: Historical Innovation-Aware Correction for Grid-to-Station Weather Forecasting

**arXiv ID:** 2612.16952 | [PDF](https://arxiv.org/pdf/2612.16952v1)

**作者:** Wuyang Zhang `[一作]`, Bin Li `[通讯]`

**关键词:** `Machine Learning` `Convolutional Neural Network` `Transformer` `Time Series` `Tabular` `Graph`

提出了HIAC框架，通过结合区域编码与历史创新驱动的残差校正，解决格点到站点天气预测中的动态空间关系和尺度不匹配问题。 创新点包括：①基于低秩傅里叶神经算子与方向差分卷积的全球‑局部空间编码器，动态融合非局部与局部信息；②将历史观测与背景估计差异定义为创新，并利用未来背景检索历史创新实现残差校正；③采用明确的背景‑残差分解，提升对局部变异的捕捉。 技术手段涵盖低秩FNO、方向差分卷积、时序TCN、图注意力、双线性插值、可学习门控融合以及历史创新检索等。 使用四个地区的实测数据集：广东、云南、加利福尼亚和江西的气象站观测、ERA5再分析、Pangu‑Weather预报，并结合地形与表面属性。 通过与Pangu、ASTAFN、MegaCRN、iTransformer等八种基线对比，HIAC平均提升MAE/RMSE约5‑6%，在极端风预测上CSI/HSS提升显著，广东/云南等地区平均MAE下降超过20%，并在风电/光伏功率预测中实现R²提升3‑7%。 局限性包括：对平滑变量如平均海平面气压改进有限，难以捕捉极端风峰值，仍受格点分辨率限制，未涵盖辐射等能量变量，未来需在更长时延、未见站点及其他基础模型上进一步评估。

---

## 653. Learning When to Stiffen: Online Spine Impedance Scheduling for Quadrupedal Bounding

**arXiv ID:** 2612.16946 | [PDF](https://arxiv.org/pdf/2612.16946v1)

**作者:** Yue Wang `[一作]` (University of Southampton), Klaus-Peter Zauner `[通讯]` (University of Southampton)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Sequential`

本文通过强化学习实现脊柱刚度与阻尼在步态周期内的在线调节，以提升四足机器人在抬足行走中的速度。 创新点在于首次利用策略网络直接调节脊柱的阻尼与刚度参数，并通过时序调节实现更高的行进速度，而非传统的固定参数或预定义轨迹。 使用PPO算法在Isaac Lab仿真环境中训练，结合仿真-实测参数识别、批量GPU计算以及微控制器上20 ms间隔的策略推断。 训练数据来自多种随机化的仿真场景（摩擦、阻尼、惯量等），并在硬件上进行多频率（2.9–3.3 Hz）实际跑步实验。 与通过CMA‑ES搜索得到的最佳固定刚度/阻尼参数相比，策略在仿真中提升约10 %速度，在硬件中最高可提升42 %，但电能消耗相应上升4–14 %。 实验局限于单一机器人、固定抬足行走模式、平坦地面，并且在低频（≤2.7 Hz）下脊柱振荡不稳定，能耗未得到显著改善。

---

## 654. Taxonomy-Augmented Synthetic Training Improves Dense Candidate-Job Retrieval: An ESCO Fine-Tuning Study with Multi-Judge LLM Evaluation

**arXiv ID:** 2612.17026 | [PDF](https://arxiv.org/pdf/2612.17026v1)

**作者:** Sai Yashwant `[一作]` (ManpowerGroup Services India Pvt. Ltd.), Shubham `[通讯]` (ManpowerGroup Services India Pvt. Ltd.)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Data Synthesis` `Transformer` `Large Language Model` `Text`

对 EmbeddingGemma-300M 进行 ESCO 语义扩充后的 Cached‑MNRL 微调，并在葡萄牙的 2,315 条职位描述上与原始 Source（NA 申请记录微调模型）和 Base（未微调发布模型）进行比较。 创新点在于：①利用 ESCO 职位/技能分类做结构化文本生成，自动生成 100k 对正样本；②把这些合成对直接拼接到 NA 数据上，再从公开权重重新训练，而非继续 Source 检查点；③在评估时采用多模型 LLM 作为判定者，避免单一人类评审的主观偏差。 主要技术包括：Cached Multiple Negatives Ranking Loss (MNRL)、Sentence‑Transformers（MeanPool+Norm）、EmbeddingGemma 3‑模块堆栈、向量仅余弦检索、Azure Cosmos DB NN 查询、LLM‑as‑Judge（5 名模型）以及 nDCG/mean@k 评价指标。 使用的数据集：
- NA 申请跟踪正样本 110,483 对（来源于 Source 迭代‑3）；
- 100,000 条 ESCO 基于 GPT‑5‑mini 生成的合成正样本；
- 2,315 条葡萄牙职位描述；
- 37,923 条葡萄牙候选人向量（实验容器）。 比较方法：对每个职位分别检索 Top‑20，五个 LLM 评审独立给每个候选人 1–5 的相关性分，计算 mean@5/10/20、nDCG@10/20，并按“cascade”规则统计各模型的 job‑level 胜利数。性能：ESCO 以 48.4% 的 majority 胜率领先 Source（59.2% ），mean@20 提升 0.06–0.12 分，nDCG 提升 0.01–0.03 分；Base 仅略高于未微调模型。 局限性：
- 评估完全基于 LLM 判定，无人工真实标签；
- 判定者收到的检索 rank 是未纠正的倒序，可能导致偏差；
- ESCO 与 Source 在训练步骤、简历过滤、向量重建等方面有多项差异，难以单独归因于合成对；
- 仅在葡萄牙单一国家分区、仅向量检索场景下测试；
- 合成对可能缺乏多样性、存在重复或近似重复；
- 数据与代码未公开，复现受限。

---

## 655. SRDF: A Benchmark for Stereo Reconstruction Deepfake Detection

**arXiv ID:** 2612.17016 | [PDF](https://arxiv.org/pdf/2612.17016v1)

**作者:** Xiaoxuan Guo `[一作]` (Communication University of China), Qin Zhang `[通讯]` (Communication University of China)

**关键词:** `Sound` `Classification` `Anomaly Detection` `Audio` `Benchmark`

构建了大型对照式的SRDF基准，包含88,993条真实立体声段和622,951条由七个Mono-to-Stereo系统重建的伪造样本，并对未见生成器的泛化能力进行评估；同时提出了Topology-Consistent Spatial Encoding (TCSE) 以提升检测性能。 ①首次将M2S生成深度伪造定义为立体声空间真实性检测任务；②构建了覆盖多种生成器的大规模对照式数据集；③设计了结合ILD与单位圆IPD的TCSE表示，显著提升对未见生成器的鲁棒性。 使用STFT提取频域特征，计算ILD与IPD，采用单位圆坐标映射IPD，构建TCSE特征后输入AASIST后端进行二分类；实验中对比多种单声道和立体声检测器，并进行控制实验。 利用CHiME-6和EasyCom两套真实双声道语音数据，经过分段并与七个M2S系统对齐，形成SRDF数据集。 与外部迁移模型XLSR-AASIST、RawNet2、Res-TSSDNet等基准单声道检测器以及StereoMel-AASIST基线进行对比；TCSE-AASIST在严格源异协议下整体EER仅为2.332%，未见生成器EER为3.323%，在所有对比模型中表现最佳。 仅聚焦完整M2S重建，未涵盖多样化录音环境、局部通道编辑或复杂混响情况，可能限制对更广泛空间操作的泛化能力。

---

## 656. Unlocking 3D in Video DiTs: Camera Adapters with SfM Supervision

**arXiv ID:** 2612.16999 | [PDF](https://arxiv.org/pdf/2612.16999v1)

**作者:** Ahmed Bourouis `[一作]` (University of Surrey), Mete Ozay `[通讯]` (Samsung Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Contrastive Learning` `Gaussian Splatting` `Image` `Video` `Benchmark`

将冻结的视频扩散变压器（DiT）通过轻量级相机注意力适配器和稀疏对应损失进行微调，以实现从单张或多张输入图像生成多视角、几何一致的新视角。 创新点：① 在每个 Transformer 块中引入 PRoPE（投影旋转位置编码）驱动的并行相机注意力分支，将相机几何直接注入注意力；② 使用稀疏 SIFT 对应点与已知相机极几何相结合，通过 InfoNCE 对 Q/K 投影进行对比监督，显式强化视角一致性；③ 仅添加 2.7% 可训练参数，且能在一次前向推断中生成多达 20 张视角，显著提升参数效率。 技术手段包括：视频扩散变压器（Wan 2.1 / Stable Video Diffusion）、PRoPE 相机位置编码、并行注意力适配器、InfoNCE 对比损失、稀疏 SIFT 对应+极几何过滤、3D VAE 视觉编码、3D Gaussian Splatting 用于下游重建。 训练数据集：RealEstate10K（约 54k 场景，包含相机位姿）；评估基准：SeVA benchmark（RE10K 三个拆分 R、V、D），以及通过 3DGS 评估的下游重建实验。 与 SeVA 及其他扩散/回归方法对比：在 R、V、D 三个拆分上取得 2/3 项最佳 PSNR，单视角和多视角场景均优于 SeVA、ViewCrafter、MVSplat、DepthSplat 等；生成速度约 67s/场景，远快于 SeVA（≈270s）和 ViewCrafter（≈120s）。 局限性：仍依赖已知相机位姿和足够的稀疏对应点；对纹理缺失或极端视角变化的适应性尚待验证；生成视角数上限为 20，且主要在室内/室外固定场景上表现，动态场景和大尺度结构的泛化还有待探索。

---

## 657. MIRACLE: A Benchmark for Robot Imitation from Actionless Demonstrations under Embodiment Shift

**arXiv ID:** 2612.16936 | [PDF](https://arxiv.org/pdf/2612.16936v1)

**作者:** Ali Younes `[一作]` (TU Darmstadt), Georgia Chalvatzaki `[通讯]` (TU Darmstadt)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Sequential` `Benchmark`

提出 MIRACLE benchmark，专门评估“从观察学习”在跨机器人身体、不同交互需求以及初始状态扰动下的表现，并通过 MIRACLE‑Real 在 Franka Panda 上进行零样本物理部署验证。 创新点在于：① 同一组无动作标记的演示被共享给多种控制接口的机器人，真正考察跨身体迁移；② 通过梯度初始状态扰动（TestJitter）量化学习稳健性；③ 将模拟训练直接迁移至物理机器人，揭示控制、接触和重置误差对迁移的影响；④ 系统性对比多类无奖励 IfO 方法（LABCO、GAIFO、SMODICE 等）及奖励基准，提供基线和共享策略分析。 使用的技术包括：行为克隆、逆动力学模型、潜在动作学习、对抗状态匹配、密度比/价值匹配、软 Q‑学习；多任务和共享策略训练；模拟到实物的坐标校准、自动重置与基于 ArUco 的感知；梯度扰动测试；学习曲线、AUC、峰值‑最终损失、Spearman 相关等评估指标。 数据集为 2D MAGICAL 演示的 24 条无动作轨迹（包含 3 个核心任务：MoveToRegion、FixColour、MoveToCorner；另有 MakeLine 长期任务），并在仿真与物理平台上使用相同的场景描述和评分规则；物理实验中使用 3D 打印的带 ArUco 标记物体。 方法比较：在 9 个核心任务‑身体对中，GAIFO 以 0.565 的学习 AUC 位列奖励‑无方法最高；PPO* 与 LAPO*（奖励可用）则在大多数任务中取得 0.70+ 的 AUC。初始状态扰动越大，Demo 与扰动得分的相关性下降（从 0.92 降至 0.53）。共享策略训练显著降低性能（大多数方法 AUC < 0.30）。在物理部署上，Contact‑free reaching 转移良好（100% 成功），而 FixColour 的成功率仅 2–15/30；GAIFO、SMODICE 在仿真中 1.00 分未能映射到实物。 限制：① 任务与身体仅覆盖三类核心任务与三种机器人，未覆盖更复杂或更高维的任务；② 演示数量有限且仅 2D 轨迹，缺乏视觉信息；③ 共享策略实验中未匹配训练预算与网络结构；④ 物理实验仅在单一 Franka 平台上进行，未评估不同物理接触模型、感知误差和动态差异；⑤ 未进行在线实物微调或自适应学习，导致零样本迁移难以弥补仿真与实物的差异。

---

## 658. Learning Vacancy Flow Fields for Clearance-Aware Online 3D Navigation with Directional Continuity

**arXiv ID:** 2612.16977 | [PDF](https://arxiv.org/pdf/2612.16977v1)

**作者:** Lu-Ching Wang `[一作]`, Maren Bennewitz `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Optical Flow` `Ordinary Differential Equation` `Flow-based Model` `Point Cloud`

提出了一种基于Navier–Stokes方程改写的空隙流（Vacancy Flow）模型，用以在三维环境中实现清晰的障碍物通行路径与方向连续的机器人导航； 创新点在于将自由空间视为分布式流体源，将目标点作为统一汇点，从而在流体动力学框架下自然产生既优先开放路径又保持平滑方向变化的导航场； 采用数值求解器先生成Vacancy Flow场，再通过几何条件的U-Net网络（VacFlow‑Net）学习从三维占用网格与目标位置预测完整的速度场，实现在线实时推理； 在20,000个程序化生成的三维环境中训练与验证，包括多种地形与障碍配置，测试时使用NVIDIA Isaac Sim中的未见环境； 与传统A*（含障碍膨胀）、Eikonal场、以及数值Vacancy Flow求解器进行对比。全球规划中，VacFlow‑Net在保持平均障碍清除度与路径平滑度的同时，将路径规划时间从约69 ms压缩至3.6 ms；在局部导航中，它在12个未见环境中成功到达8个目标，平均完成时间仅16.23 s，明显优于Eikonal和数值Vacancy Flow； 局限性包括：数值流场仍需预先求解；VacFlow‑Net在极端狭窄或复杂流回环的场景下可能产生回旋或停滞；缺乏严格的可达性保证和对动态障碍的适应性。

---

## 659. OmniPathBench: A Comprehensive Benchmark for Pathology MLLMs Across Visual Modalities and Clinical Tasks

**arXiv ID:** 2612.16976 | [PDF](https://arxiv.org/pdf/2612.16976v1)

**作者:** Xinheng Lyu `[一作]` (Shenzhen University), Linlin Shen `[通讯]` (Shenzhen University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Image` `Text` `Multimodality` `Benchmark`

本研究构建了OmniPathBench多模态病理学基准，并开发了自动化反馈驱动的构建框架PathVQALoop； 其创新点在于双轴设计——按病理学影像模态和任务端点细分评估，以及通过持续审计反馈改进问答生成的代理循环； 技术上采用大型语言模型进行图像-文本检索、生成与质量审核，并通过多级质量门和专家审计实现自我修正； 数据来源为约5,662幅病理图像及8,386道图像关联问答，采自专业教材、权威网站与学术文献； 对11种MLLM与3种医学代理进行评测，Gemini-3.1-Pro以58.20%最高得分领跑，系统在不同模态与任务上排名差异明显，普遍在感知任务优于诊断任务； 局限性包括对教育与科研图像的依赖、模态与任务分布不均匀，以及缺乏真实临床数据导致的泛化性受限。

---

## 660. FigArchitect: Multimodal Agent Policies for Native Editable Scientific Figure Generation

**arXiv ID:** 2612.16979 | [PDF](https://arxiv.org/pdf/2612.16979v1)

**作者:** Siyu Yan `[一作]` (HKUST), Yihao Liu `[通讯]` (Shanghai AI Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Multimodality` `Image` `Text` `Benchmark`

提出了一种名为 FigArchitect 的科学图表生成框架，利用多模态模型在持久图形状态上进行序列化工具调用，实现可编辑对象的构建与修订。 创新点在于将统一的多模态策略与层次化合同、渲染反馈和局部修订相结合，进行状态依赖的工具决策，避免全图像生成与重建导致的错误，显著提升图表质量与成本效益。 采用多模态生成与视觉评审模型（如 Qwen3.8 Flash、Gemini 3.8 Flash）、本地绘图/Python chart、可视化反馈循环、层次化合同、编辑器环境和局部修复机制。 使用 CraftBench（59 题）和 FigureBench（300 题）共计 359 题，以及共享的 120 题子集进行评测。 与 Codex–Astra 及直接 SVG 生成方法在 CraftBench 与 FigureBench 上比较，FigArchitect Qwen 平均提升约 6% 并将 API 成本降低约 93%；在 120 题的人工评测中获得平均 1.875 名次，明显优于其他 5 种方法。 局限性包括仅支持矢量图和有限本地图标，无法处理高度细节或照片级艺术图；闭环过程导致更高延迟；评测依赖视觉语言判定器，尚未涵盖所有真实场景。

---

## 661. UMT-DD: Reliability-Guided Heterogeneous Teacher Distillation for Nighttime Monocular Depth Estimation

**arXiv ID:** 2612.16974 | [PDF](https://arxiv.org/pdf/2612.16974v1)

**作者:** Mohan Zhang `[一作]` (Shandong University), Baiyang Wang `[通讯]` (Shandong University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Autonomous Driving` `Computational Efficiency` `Knowledge Distillation` `Convolutional Neural Network` `Image`

本文研发了一套名为 UMT-DD 的夜间单目深度估计框架，结合教师引导、浅层光照适配与训练时参考约束，实现了单帧推理的夜间深度预测。 创新点主要包括：① 基于置信度、有效性与教师分歧的可靠性引导路由，动态选择相对、绝对或锚点教师监督；② 引入轻量级的 Relative Illumination Geometry Adapter（RIGA），利用局部光照对比与邻域亲和度去除伪几何边缘；③ 在训练阶段加入参考帧几何约束和昼夜深度分布先验，提升夜间学习的稳定性与精度。 技术上采用了 Heterogeneous Teacher Distillation、置信度与分歧路由、RIGA、参考帧一致性损失、深度分布先验、鲁棒回归损失、秩序监督、多尺度解码器、ResNet‑18 编码器、边缘感知平滑以及 Adam 优化器等。 使用的数据集包括 nuScenes‑Night（6019 张验证图像）、Oxford RobotCar 夜间场景以及 Intel RealSense 实景验证等。 与 md4all、DIDAF‑Depth、IAIE_LDE 等基线对比，UMT-DD 在 nuScenes 夜间子集的 AbsRel 从 0.1921 降至 0.1884（-1.93%），RMSE 为 8.3289，δ_1 为 0.7242；在 Oxford RobotCar 上取得 AbsRel 0.0854、RMSE 2.4128、δ_1 0.9027；推理时间为 9.56 ms（V100），参数 14.43 M，虽比 md4all 的 5.45 ms 更慢，但在精度与模型体积上具备竞争力。 局限性包括：① 训练阶段的教师路由依赖教师模型的质量，误差可能被传递；② 在极端光照、缺乏纹理或强反射的场景仍易失效；③ RIGA 的计算开销导致推理延迟高于 md4all；④ 未针对安全性或不同传感器配置进行充分评估。

---

## 662. MedHorizon-SAGE: Sampling Evidence Units and Grounding Answers for Long Medical Video Understanding

**arXiv ID:** 2612.16963 | [PDF](https://arxiv.org/pdf/2612.16963v1)

**作者:** Bodong Du `[一作]` (Hong Kong University of Science and Technology), Xiaomeng Li `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Large Language Model` `Reinforcement Learning` `Video` `Text` `Biomedical Data` `Multimodality` `Benchmark`

构建了一种视频→证据单元→帧的层次框架，用以在长医疗视频中定位稀疏证据并在此基础上回答多选问题。 创新点在于提出证据单元框架，将粗到细的时间定位与帧选择相结合；引入两阶段对齐/回答训练以及基于证据命中与答题奖励的 GRPO 强化学习采样器。 使用 DINOv3/ConvNeXt-Large 提取视觉特征；轻量级视觉‑语言适配器映射至 LLM；两阶段训练（证据对齐 + 答题指令微调）；基于证据命中与答题奖励的 GRPO 采样；实验评估。 使用两套无重叠的训练集：Evidence‑Captioning（5k+示例）和 Evidence‑Instruction（19k+示例），并在公开长医疗视频问答基准 M^2VQA（340 段视频，1253 题）上进行测试。 在 M^2VQA 上，完整系统在统一 64 帧预算下取得 49.32% 的准确率，超过最强基线 Gemini‑3.1‑Pro‑Preview 8.22 分；证据训练提升 9.18 分，采样提升 4.15 分；与多种基线（通用 MLLM、专用长视频方法、医疗 MLLM）对比均表现最佳。 局限在于仅靠更好的证据选择仍难以完全消除错误；oracle 证据输入仅提升 2.87 分，显示证据解释与推理能力仍是瓶颈。

---

## 663. WindSage: An Agentic Sequential Expert Fusion Framework for Wind Power Forecasting under Extreme Weather

**arXiv ID:** 2612.16954 | [PDF](https://arxiv.org/pdf/2612.16954v1)

**作者:** Wuyang Zhang `[一作]` (University of Science and Technology of China), Bin Li `[通讯]` (University of Science and Technology of China)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Mixture of Experts` `Reinforcement Learning` `Time Series`

构建了 WindSage——一种基于大型语言模型的代理式序列专家融合框架，用于极端天气下的风电功率预测。 创新点包括：①在无教师决策示例的情况下，通过两阶段数值监督+策略快照自训练实现自我学习；②引入历史检索、权重调整与候选评估三大环节，实现对融合过程的全程自治；③利用 LLM 作为决策核心并结合低秩适配（LoRA）实现高效推理。 采用 Qwen3‑4B‑Instruct‑2507 作为主干 LLM，配合 LoRA、嵌入编码器、检索记忆、候选评估模块，并使用强化学习式策略快照自训练进行优化。 使用 Goldwind 数据集（2021‑2022 年）中的冷波、结冰和台风三类极端天气场景，涵盖六座风电场的小时级功率与气象信息。 与五种独立专家（DLinear、MICN、SegRNN、PatchTST、iTransformer）、统计/机器学习融合基线（kNN、Nadaraya、Huber、CART）、Mixture‑of‑Experts 与路由基线，以及 AlphaCast、TimeCopilot、CastFSR 等代理基线进行对比；WindSage 在 MAE、RMSE 上平均降低 6.66%/5.40% 以上，相比最佳专家；与最佳代理基线降低 5.79%/4.88%；与 WindMoE 降低 32.85%/27.76%；推理延迟和 GPU 内存使用也显著减少。 局限性包括：①依赖固定专家池，缺乏针对新模型的即时适配；②对训练集的气象覆盖程度敏感，极端天气场景稀缺时可能欠佳；③模型尺寸与推理时间仍受 LLM 主干限制，需进一步压缩与加速。

---

## 664. CARTER: Capability-Aware Reinforcement for Tool-Efficient visual Reasoning

**arXiv ID:** 2612.16930 | [PDF](https://arxiv.org/pdf/2612.16930v1)

**作者:** Jingyi Wang `[一作]` (Tsinghua University), Xiao-Ping Zhang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Vision Language Model` `Agentic AI` `Image` `Multimodality`

提出一种名为 CARTER 的强化学习框架，用以在多模态大语言模型中实现工具的选择性调用和高效交互。 创新点在于：①利用模型内部隐藏状态的轻量线性探针估计工具必要性，动态分配“直接推理”引导；②设计两种优势奖励——纠正条件的遵从优势和相对工具效率优势，分别抑制无效工具调用和冗余工具交互；③在训练期间仅通过内部信号实现工具使用优化，推理时无需额外指导。 技术手段包括：强化学习（GRPO）、线性探针预测工具需求、对齐奖励和效率奖励的自适应加权、以及对工具调用次数的相对效率参考。 使用了 12 个视觉推理基准数据集，涵盖高分辨率视觉搜索、空间与感知推理、视觉数学等任务，例如 BabyVision、HRBench4K、MathVista、TIRBench 等。 与多种开源/闭源视觉代理基线（如 Gemini‑3.8‑flash、Qwen‑3.6‑27B 等）进行对比；CARTER 在 12 个基准上平均提升任务准确率 2.21–2.31个百分点，并将平均工具调用次数降低 76.38%–90.89%，工具调用率下降 83.30%–86.52%。 局限性包括：①需要在训练时额外训练探针，增加了模型调试复杂度；②对不同任务的工具需求估计可能不够精准，导致误引导；③实验仅覆盖 12 个基准，尚未验证在更广泛或更真实场景中的泛化能力。

---

## 665. Diagnose Before You Distill: Few-Step World-Action Models Without Training

**arXiv ID:** 2612.17052 | [PDF](https://arxiv.org/pdf/2612.17052v1)

**作者:** Zihan Su `[一作]` `[通讯]` (Harvard University), Zihan Su (Harvard University)

**关键词:** `Robotics` `Robotic Intelligence` `Knowledge Distillation` `Transformer` `Vision-Language-Action Model` `Diffusion model` `Flow-based Model` `Video` `Sequential`

本文研究了在少步推理（少于原始迭代步数）下，世界动作模型（WAM）出现的推理失效机制，并提出了无需额外训练的纠正方法； 创新点在于通过理论分析与对比实验识别了三类单步失效原因（视频到动作的条件不匹配、过强的分类器无监督引导、纯噪声终点速度失衡），并给出训练‑免费的修正方案，能够恢复近96%丢失的性能； 使用的方法包括基于条件流匹配的推理重噪声与重新标记、调节单步动作起始时间、关闭单步视频的CFG引导等，均不涉及模型再训练； 实验数据集主要为RoboTwin 2.0和LIBERO（包含多任务、随机场景），并在这些数据集上对多种WAM（LingBot‑VA、Fast‑WAM、Motus、X‑WAM等）进行评估； 与原始多步推理、以及通过蒸馏得到的一步或两步学生模型相比，训练‑免费纠正后单步模型在任务成功率上仅落后5个百分点以内，且推理速度提升约10倍； 局限性包括：仅在仿真环境下验证；未解释所有单步失效原因（如X‑WAM、Motus的高损失）；不同场景与任务对纠正效果差异大；且对部分模型的实验采用修改后的架构或固定噪声种子，可能不完全代表公开版本。

---

## 666. Do LLMs 'Speak' RTL? A Report on RTL Interpretation and Logic Synthesis Reasoning

**arXiv ID:** 2612.17157 | [PDF](https://arxiv.org/pdf/2612.17157v1)

**作者:** Samuel Pagliarini `[一作]` (Carnegie Mellon University), Mayler Martins `[通讯]` (Cadence Design Systems)

**关键词:** `Hardware Architecture` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

评估大型语言模型（LLM）对 RTL 代码在逻辑综合后产生的硬件特性（如 FF 数量、时钟门控、切换率和复位样式）的推理能力。 首次系统量化并比较 LLM 在合成相关属性推理上的准确性，揭示 LLM 在依赖综合语义的场景中显著误差。 使用四大前沿 LLM（GPT‑5.4 mini、GPT‑5.6 Sol、Gemini 3.6 Flash、Claude Sonnet 5）并结合 Cadence Genus 综合工具进行对比分析。 构建十个定制的 RTL 反例和八个加密核（AES、Keccak、RSA、SHA 等）作为实验数据集，涵盖典型 RTL idioms 与大规模设计。 通过与 Genus 的基准结果对比，测量偏差、误差百分比；发现高阶模型在简单例子上表现良好，但在需综合语义的场景中误差可达 10–11 倍，且不同提示导致非确定性输出。 LLM 缺乏对综合语义的内在理解，易被标识符误导，对不同提示产生非确定性结果，导致在复杂 RTL 推理中的显著性能局限。

---

## 667. Goal-Conditioned Successor-Measure Estimation via Absorbing-Atom Factorization

**arXiv ID:** 2612.16991 | [PDF](https://arxiv.org/pdf/2612.16991v1)

**作者:** JeHwan Ryu `[一作]` (Seoul National University), Byoung-Tak Zhang `[通讯]` (Seoul National University)

**关键词:** `Machine Learning` `Reinforcement Learning` `Flow-based Model` `Graph` `Sequential`

提出 Absorbing-Atom Factorization (AAF)，将目标吸收的后继测度拆分为目标原子质量与未到达目标前的正则化后继测度，并分别训练； 创新点在于：①将后继测度分解为目标原子质量与生存修正的预吸收分布，②通过生存修正的 TD 目标消除高折扣误差的传播，③在一次估计器中实现高精度目标原子与分布估计，显著提升长期折扣的预测准确性； 采用生成式模型（可选任意架构）训练预吸收测度，使用标量 TD 学习目标原子质量；训练过程中利用流匹配（flow‑matching）与指数移动平均（Polyak）作为目标平滑； 使用 OGBench 的四个连续控制环境：PointMaze‑Large、PointMaze‑Giant、AntMaze、Cube（均为离线数据集）； 对比直接吸收后继测度估计器、混合估计器、MC‑监督版本以及终止掩码密度比估计器。评估指标包括目标原子质量的 MAE、预吸收后继测度的能量距离、下游目标选择准确率以及子目标组合误差。实验结果显示 AAF 在所有折扣与环境下均取得较低的 MAE 与能量距离，提升了 5–15% 的目标选择准确率，并在子目标组合中显著降低误差； 局限性：需要明确的目标区域且目标被吸收；对部分目标达成或无目标任务不适用；当目标折扣质量很小或目标原子估计误差大时，生存修正可能影响预吸收分布，导致整体误差未必提升。

---

## 668. SAFE-TTA: Selective Agreement-Aware Fusion for Enhanced Test-Time Augmentation

**arXiv ID:** 2612.17013 | [PDF](https://arxiv.org/pdf/2612.17013v1)

**作者:** Parsa Razmara `[一作]` (University of Southern California), Aliasghar Tarkhan `[通讯]` (Independent Researcher)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Image` `Video`

在测试时增强（TTA）中，提出在冻结的骨干网络每个阶段后插入轻量级混合器（mixer），通过软中位数（Soft Medoid）实现鲁棒共识、视图级别校正与共识消息，并在最后使用学习的读出层对不同视图进行加权，从而在不需要已知干净视图的情况下提升对受损和错误对象视图的识别性能。 创新点在于：①将视图级别的校正与共识路径分离，利用软中位数与对数先验（log-prior）抑制少数有害视图；②通过共识消息揭示错误对象视图；③在冻结骨干网络上仅训练少量 mixer 参数并在推理时无需梯度，兼顾效率与鲁棒性；④学习的读出层根据视图的统计与一致性自适应加权。 使用了轻量级 mixer、Soft Medoid 软中位数聚合、基于注意力的共识消息（带对数先验）、视图级统计（均值、方差）进行校正、学习的加权读出、交叉熵+KL 兼容损失以及正则化项；整个训练仅需标签数据，推理阶段不使用梯度。 主要使用 ImageNet-100、ImageNet-1000 以及其对应的 ImageNet-C、ImageNet-V2、ImageNet-ResNet、Sketch、A、R 等公共基准；此外还评估了真实视频帧（ImageNet-Vid-Robust）以及随机 crop/伪造受损视图等数据。 与标准 TTA、AugTTA、ClassTTA、GPS、L2T、SetAgg 等梯度自由基线以及训练后聚合器、测试时适应方法进行对比；在受损视图、错误对象视图、ImageNet-C、ImageNet-A 以及 1000 类全量测试上均显著优于标准 TTA（提升数个百分点），在多种 backbone（ResNet-50、ViT-B/16 等）上保持优势。 局限性：需要有害视图为少数（< K/2），若多数视图为错误对象则无法恢复；仅适用于冻结骨干网络，无法处理所有视图均受损的极端情况；依赖于训练时的有标签数据；混合器虽然参数少，但仍需额外训练；在不同硬件/多视图数目上仍需进一步评估。

---

## 669. Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models

**arXiv ID:** 2612.17084 | [PDF](https://arxiv.org/pdf/2612.17084v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 670. Drift Rehearsal: Learning Error Compensation for Multi-Turn Image Editing

**arXiv ID:** 2612.17123 | [PDF](https://arxiv.org/pdf/2612.17123v1)

**作者:** Jiwei Zhu `[一作]` (Tencent), Wei Xu `[通讯]` (Tencent)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Vision Language Model` `Auto Encoder` `Knowledge Distillation` `Image` `Multimodality` `Benchmark`

提出 Drift Rehearsal 方法，用于多轮图像编辑，训练时结合参考轨迹与自生成编辑历史的分布匹配蒸馏，显著提升编辑连贯性和细节保留。 创新点在于：① 通过 Error-Recycling Compensatory Editing (ERCE) 在参考输入中注入预测残差，形成补偿式训练；② 第二阶段加入 Student-Rollout DMD，对学生自生成的每一轮终点进行分布匹配蒸馏；③ 设计 MTER‑Bench 评测框架，按回合跟踪仍需满足的编辑需求。 核心技术包括扩散模型（DiT）+ VAE 编码解码、残差回放、流匹配蒸馏、LoRA 适配、自然语言编辑指令的多模态编码。 使用 Pico-Banana-400K 训练集、Qwen3.8-27B 生成指令、Qwen-Image-Edit-2511 参考编辑轨迹；评测集为新建的 MTER‑Bench（100 张源图，12 轮共 1,200 条指令）以及公开的 MSE‑Benchmark 与 LME‑Bench。 与 Qwen‑Image‑Edit、FreqEdit、VAE‑LFA、MT‑OPSD、MT‑Forcing、Nano Banana 2 等方法对比，MTER‑Bench 上 12 轮累计成功率从 12% 提升至 55%（增幅 43%），在 MSE‑Benchmark 和 LME‑Bench 的 5/10 轮累计成功率也分别提升至 80%/82%，性能显著优于现有基线。 局限性包括：仍可能在局部编辑中误删先前添加的对象；多次 VAE 编码解码导致重建误差积累；方法仍需在更大规模或更复杂场景上进一步验证。

---

## 671. DriveVerse: Agentic Driving World Modeling for Generation, Simulation and Evaluation

**arXiv ID:** 2612.17071 | [PDF](https://arxiv.org/pdf/2612.17071v1)

**作者:** Tianyi Yang `[一作]` (Peking University), Wenzheng Chen `[通讯]` (Peking University)

**关键词:** `Robotics` `Autonomous Driving` `Generation` `Benchmark` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `Diffusion model` `World Model` `Video` `Image` `Point Cloud`

开发了DriveVerse驱动世界模型，通过 VLM 子代理、可控多视角视频生成和经验驱动的迭代循环，构建并评估 90 个可解决的安全关键驾驶情景，并公开基准。 创新点在于将可控视频生成与自代理事件构造、在线演员控制及可解性评估耦合，形成闭环交互的全流程；并通过参考策略可解性验证和经验记忆实现场景生成的自适应优化。 采用 GPT‑6 Astra LLM 驱动的 VLM 子代理、OpenDWM 可控多视角视频生成器、车路仿真层与多频率模拟、经验记忆与对比评估框架。 使用 Waymo 公共实车数据构建场景与可视化，并在 Bench2Drive、nuPlan 等基准上进行评估。 在 90 个场景下对八种驾驶策略进行 720 次闭环评估，成功率仅 20–50%，显示现有策略存在显著缺口；参考策略表现优异，验证可解性。 局限包括：对经验记忆长度敏感，过多记录导致稀释；生成视频质量受限于 OpenDWM；仍需人工筛选验证场景真实性。

---

## 672. Generalizing Across Networks: Evaluating Model Transferability for Intrusion Detection

**arXiv ID:** 2612.17143 | [PDF](https://arxiv.org/pdf/2612.17143v1)

**作者:** Miguel Silva `[一作]` (Polytechnic of Porto), Isabel Praça `[通讯]` (Polytechnic of Porto)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Domain Adaptation` `Recurrent Neural Network` `Tabular` `Time Series`

本研究通过使用统一的 HERA 流导出工具，对 GeNIS、HIKARI‑2021、CICIDS2017 与 UNSW‑NB15 四个 NIDS 数据集的 PCAP 重新构建并标准化，随后对 LGBM、RF、XGB 与 LSTM 四种模型进行训练与评估，以检验其在不同数据集间的泛化能力； 其创新之处在于：①结合多种特征选择方法（递归消除、卡方检验、平均绝对偏差、离散度、信息增益）提取 21 个通用特征；②通过将三组数据集组合训练，系统评估跨数据集的迁移效果；③将传统机器学习与深度学习模型在同一框架下对比； 使用的技术包括：Python+NumPy/Pandas进行数据处理，scikit‑learn实现 RF、LGBM 与特征选择，xgboost实现 XGB，TensorFlow/Keras构建 LSTM；HERA 用于流级特征提取，Grid Search + 5‑fold CV用于超参调优； 采用的四个公开 NIDS 数据集为 GeNIS 2025（含多协议 DoS、暴力破解、侦测）、HIKARI‑2021（暴力破解、加密矿工、探测）、CICIDS2017（FTP/SSH 暴力破解、DoS 等）以及旧版 UNSW‑NB15（九种攻击），所有数据统一重构为 60 秒流统计，特征数 40。 实验通过在本身与其他三组数据集上测试，指标为 F1‑score 与 FP‑rate；单一数据集训练模型在对应测试集上表现优异（F1>90%），但在其它数据集上泛化差，尤其对 UNSW‑NB15 失效；将三组数据集组合训练后，模型泛化显著提升，最高 F1‑score 接近 99% 且 FP‑rate 低至 0.1% 以上；LSTM 在 HIKARI‑2021 训练时使用减少特征集能获得 70%+ F1，显示更强迁移性。 研究的局限在于：①不同数据集的年龄与协议差异导致 UNWS‑NB15 仍无法实现良好泛化；②仅评估四种模型，未涵盖更深层 DL 架构与注意力机制；③缺乏模型可解释性分析与对抗训练验证；④对数据不平衡处理仅为简单过滤，未使用过采样/欠采样等高级技术。

---

## 673. INSIGHTS: a High-Density, Multi-Metropolitan-Scale Aerial LiDAR Dataset for Transportation Digital Twins

**arXiv ID:** 2612.17098 | [PDF](https://arxiv.org/pdf/2612.17098v1)

**作者:** Jeffrey Liu `[一作]` (MIT Lincoln Laboratory), John Aldridge `[通讯]` (MIT Lincoln Laboratory)

**关键词:** `Computer Vision and Pattern Recognition` `Point Cloud` `Benchmark`

创建并发布了INSIGHTS高密度空中LiDAR数据集，覆盖盐湖城和丹佛大都市区，包含1.4亿点/82,429个瓦片，并提供三种数据产品：处理好的点云、基于GIS的表面标签以及手工注释的语义标签；对数据进行多级质量控制、空间索引和技术验证。 创新点包括：在大都市尺度上实现1.4亿点的高密度LiDAR采集；引入多层次标签体系（GIS表面标签 + 人工语义标签）并配合QC分层；使用Geiger‑mode APD LiDAR与多视角共识处理，实现毫米级局部几何精度；采用STAC + GeoParquet 进行可扩展的空间发现与批量处理；设计分层抽样与重要性加权的注释采样策略；提供完整的技术验证报告（几何、配准、噪声、漂移）。 主要技术：PHOENIX High CASTLE Geiger‑mode LiDAR、L3点云生成链、RANSAC配准、SMRF地面滤波、CVAT 3D点云注释、PDAL、CloudCompare对齐、STAC catalog、GeoParquet索引、三层QC分类、与USGS 3DEP 的垂直/水平对齐分析、漂移建模。 使用的数据集：INSIGHTS LiDAR 数据集（约1,610.5 km²、140B点、82,429瓦片）、INSIGHTS‑GIS‑Surface‑Labels（覆盖37,495瓦片，基于DRCOG GIS面图）、INSIGHTS‑Manual‑Semantic‑Labels（Tier 1 31瓦片 + Tier 2 24瓦片，含手工注释的14种交通相关类别）。 对比方法：将GIS表面标签与手工语义标签在9块重叠瓦片上进行点级匹配，计算精度、召回率和IoU（道路精度≈84.9%、召回≈85.0%；人行道精度≈46.4%、召回≈43.8%；车道/小径等类按标签层级评估）。与USGS 3DEP 1裸地高程对齐：垂直误差中值≈-0.68 m（负值表示LiDAR低于参考），水平误差≈1.55 m（向东南）。噪声率在各个出差间有显著差异，低噪声与高噪声点占比以ppm表示。 局限性：绝对配准仅在GCP子集上验证，跨航班差异和漂移导致全局误差；水平偏移与时间相关，需考虑参考框架差异；GIS层覆盖不完整，尤其是车道与人行道的精度受偏移影响；手工标签在边缘与连续特征上易出现几何误差；低密度瓦片多为边缘/水面，影响密度筛选；噪声分布不均，需要用户自行检测；未提供完整的真实标注，QC等级仅提示可能问题。

---

## 674. Learning to Prune: Lifted DFAs for Automated Temporal Planning

**arXiv ID:** 2612.17144 | [PDF](https://arxiv.org/pdf/2612.17144v1)

**作者:** Kush Grover `[一作]` (Fondazione Bruno Kessler), Andrea Micheli `[通讯]` (Fondazione Bruno Kessler)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning` `Computational Efficiency` `Sequential` `Time Series`

在基于数据的自动规划中，利用强化学习和启发式搜索产生的正负轨迹，结合数据增广技术，学习一组 DFA 用来在搜索过程中剪枝，从而显著减少搜索空间并提升求解效率。 创新点在于：①提出两种提升泛化的对象抽象方式——单一（仅保留提升动作名称）和分解（投影到指定对象类型组合）来构造 DFA；②将正负轨迹标签取反后使用 RPNI 学习 DFA，确保接受负轨迹；③在线监控时将多 DFA 并行实例化并即时剪枝，保持规划完整性不变。 核心技术包括：数据增广（基于 A* 与可接受启发式搜索生成正负轨迹）；对象抽象（单一与分解两种方式）；自动机学习（RPNI算法）；在线监控与剪枝（DFA 监控状态与搜索节点的交互）。 实验数据集涵盖四个时间规划基准：Kitting、Matchcellar、T-Plant-Watering 以及一个自定义的调度域，训练集采用小规模实例，测试集包含同规模和更大规模的未见实例。 通过与不使用剪枝的基线（统一规划库中的 A*+h3 启发式）对比，单一抽象已在多域提升多达数十个成功实例，分解抽象在多目标/多代理场景下进一步提升成功率，特别是 Kitting（48→187）、Matchcellar（0→多）和 T-Plant-Watering（显著提升）。总体来看，剪枝规则在保持规划有效性的同时显著降低求解时间，且对更大实例表现出良好的泛化能力。 主要局限：①剪枝规则是基于有限样本学习，导致不完整性（可能误剪合法路径）；②分解抽象所用的 profile 需要人工挑选，缺乏自动化选择机制；③规则不考虑目标或初始状态的特定信息，可能在某些域中削弱剪枝效果；④在线监控虽然开销小，但在极大状态空间中仍需进一步评估可扩展性。

---

## 675. Unbiased Permanent Estimation via Wavefront Belief Propagation

**arXiv ID:** 2612.17129 | [PDF](https://arxiv.org/pdf/2612.17129v1)

**作者:** Zehao Chen `[一作]` (Harbin Institute of Technology), Guojun Liu `[通讯]` (Harbin Institute of Technology)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph` `Tabular` `Biomedical Data`

提出 Wavefront Sequential Importance Sampling (WF-SIS) 方案，用局部修复的 BP cavity 消息在稀疏图上高效估计矩阵行列式与匹配后验。 ① 将 BP 消息随稀疏图的边删除“波前”式更新，显著降低消息更新量；② 采用 Bregman 中心化的分段 γ_e 重加权，保证目标函数凸性并提升采样精度；③ 引入防御性权重混合，保证无论 BP 是否收敛均保持无偏。 分布式稀疏图预处理（DM 剪枝、度为 1/2 合并）、局部 BP 消息修复、Bregman 分段 Bethe 目标、可防御权重混合、子集 DP 终端计算。 SuiteSparse 真实稀疏矩阵（active cores）、人工生成的合成矩阵（带宽、网格、随机正则图）以及 3D 生物标记注册任务（C. elegans NeuroPAL） 与 AWF、Local Sinkhorn、DeepNIS 等基线比较；在 57 个活跃核心上相对 AWF 提速 3.9–11 倍， 对于权重稀疏图可达 28.2 倍；在真实注册数据中，WF-SIS 的 log‑evidence MAE 仅 0.0104 nat，速度比 Exact DP 在 n=28 时快 16.8 倍，且在 n=40 时仍可提供可靠估计。 对完全或高密度图表现不佳；固定 4‑环阈值在均匀权重网格上可能导致重尾；在严重重尾或“frustrated”图上，单循环 SIS 方差仍较大，需闭环 SMC 或更高阶环路路由改进。

---

## 676. From My Robot to Yours: Turning Local Experience into Transferable Robot Skills

**arXiv ID:** 2612.17072 | [PDF](https://arxiv.org/pdf/2612.17072v1)

**作者:** Peiyan Li `[一作]`, Tieniu Tan `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text`

开发了一个框架和平台，将机器人开发经验转化为可跨实验室、跨平台共享的任务技能，并让编码代理自动将这些技能适配到新的机器人、传感器和场景上。 创新点在于将任务知识与平台实现分离，形成类似菜谱的可解释技能，使得经验以文本和代码形式保存，而非仅靠模型权重，首次实现了跨实验室、跨平台的自动化经验共享与适配。 使用大型语言模型驱动的编码代理进行迭代开发与调试，构造任务技能和平台描述（s），并借助 Model Context Protocol（MCP）实现接口约定；在平台上实现自动化适配与测试。 在五个模拟平台（RoboDojo、RoboSuite、RLBench、RoboCasa、LIBERO）以及两台真实机器人（ARX LIFT3、NERO）上进行实验，覆盖了多种抓取、放置、推送、组装等任务。 通过与无技能从零开始的对比，评估适配时间、Token消耗、成本和成功率；结果显示技能适配平均缩短 33.5–46.5% 的时间、降低 29.8–47.7% 的 Token 并将成功率从约 40% 提升至 90% 以上；与学习式策略（VLA、WAM）相比，技能在无演示、低成本下获得更高的成功率和更快的适配。 局限性包括实验仅覆盖两款真实机器人和有限任务；技能格式和蒸馏流程尚未优化，未验证外部实验室的独立适配；未将深度学习模块（VLAs、WAMs）与技能结合，以解决难以编码的子任务。

---

## 677. Real-Time VLAs with World Model Foresight

**arXiv ID:** 2612.17132 | [PDF](https://arxiv.org/pdf/2612.17132v1)

**作者:** Kangye Ji `[一作]` (Tsinghua University), Zhi Wang `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Diffusion model` `Flow-based Model` `Rectified Flow` `World Model` `Knowledge Distillation` `Video` `Multimodality`

提出了 WM4VLA 框架，通过在异步 VLA 推理前使用世界模型预测执行时的 RGB 观测，实现观察–执行时间对齐。 创新点包括：①执行对齐的调度策略，把世界模型推理提前到动作块生成之前；②使用 horizon‑conditioned 世界模型直接预测指定未来观测；③端到端加速链（无指导推理、DMD2 低步数蒸馏、LightVAE、完整图编译、源编码+选择性解码），将推理延迟压缩至 31 ms；④WM4VLA+ 对 VLA 进行预测观测适配，缩小分布差距。 技术细节包括：视觉‑语言‑动作（VLA）策略、基于 DiT/Rectified‑Flow 的世界模型、horizon‑conditioned 与 action‑cross‑attention 的 conditioning、LightVAE 编码/解码、DMD2 蒸馏、无指导推理、完整图编译、源仅编码、选择性解码等。 使用的数据集：Kinetix 12 种动态环境、Meta‑World MT50（50 个任务）以及真实 Franka Research 3 机器人上的动态输送机抓取实验。 与 Naive Async、RTC、VLASH、REMAC 等基线进行对比。在 Kinetix、Meta‑World MT50 及实机实验中，WM4VLA 在不同推理延迟下均提升成功率（实机成功率从 52% 提升至 62%，宏平均从约 55% 提升至 63%/67%）。加速方案将推理时间从 4.18 s 降至 31 ms，同时保持 PSNR、SSIM 的提升，证明可实现实时控制。 局限性包括：1）与世界模型共部署导致 GPU 内存占用大，难以在资源受限的边缘设备上使用；2）仅以单帧条件限制对独立运动物体的速度感知，长时间预测会累积误差；3）需要更丰富的历史或 KV 缓存来提升运动感知与预测精度。

---

## 678. A Time-randomness Trade-off for Search on a Line

**arXiv ID:** 2612.17040 | [PDF](https://arxiv.org/pdf/2612.17040v1)

**作者:** Danny Krizanc `[一作]` `[通讯]` (Wesleyan University), Danny Krizanc (Wesleyan University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了在线线性搜索（cow path）问题，给出了使用有限数量无偏随机位的最优竞争比，并证明了对应的最优算法； 创新点在于首次给出k位随机数下竞争比的精确表达式f(k)=1+2/2^k·min_{x>1}x(x^{2^k-1}+1)/(x-1)，并构造与之匹配的几何搜索算法； 主要技术包括几何搜索策略、对随机策略的均匀混合表示、递推不等式与最小化问题的解析推导； 论文为理论性研究，不使用任何实验数据集； 比较方法：通过数学证明给出上界与下界相等，证明了算法的最优性；在极限时竞争比趋近于已知的随机最优值≈4.5911； 局限性：只考虑无偏随机位且是最优的均匀分布；未探讨偏置随机源、期望随机位数、或多射线/其他搜索模型的推广；

---

## 679. Deterministic Primality Testing in Nearly Cubic Time under GRH

**arXiv ID:** 2612.17054 | [PDF](https://arxiv.org/pdf/2612.17054v1)

**作者:** Chaoyang Qin `[一作]` (Chinese Academy of Sciences), Xiaoming Sun `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computational Complexity`

在广义黎曼猜想（GRH）条件下，提出了一种能够在几乎三次时间内决定任意整数是否为质数的确定性算法。 创新点在于将 Miller 的 O(L²) 证人集合替换为短 Miller 前缀加上循环 CM 场中的 Frobenius 测试，从而把已知的 O(L⁴) 上界压缩到 O(L³·exp(O(√(lnL lnlnL)))，并通过引入一个特定的格约简 oracle 进一步实现严格的 O(L³) 复杂度。 所用技术包括：GRH 下的 Miller 质数测试、循环 CM 场与 Stickelberger 元素的构造、Frobenius 同余测试、基于 Neumaier–Stehlé 的显式基格约简（或其 2‑幂变体）、矩阵乘法与多项式时间格约简接口、以及对 CM 场整数环的算术与分式理想链操作。 论文没有使用任何传统意义上的数据集；所有实验和复杂度分析均基于理论推导和数论估计。 与之前的确定性与随机化质数测试（Miller、AKS、Lenstra–Pomerance 等）比较，所提出的方法在 GRH 假设下将最坏情况位运算复杂度从 O(L⁴) 降到接近 O(L³)，并在满足额外格约简 oracle 的前提下实现了严格的 O(L³) 上界。 局限性包括：依赖 GRH 以及可实现的高效格约简 oracle；目前 O(L³) 复杂度仍是条件性的，若想去掉格约简 oracle 仍需进一步改进格约简算法或优化参数；此外，算法实现对大整数的实用性和常数项仍需实验验证。

---

## 680. Quality-Aware Multiscale Solar Filament Instance Segmentation: Candidate Selection, Selective Refinement, and Panoptic-Quality Analysis

**arXiv ID:** 2612.17050 | [PDF](https://arxiv.org/pdf/2612.17050v1)

**作者:** Prithivraj Selvakumar `[一作]` (Vellore Institute of Technology), Lighittha PR `[通讯]` (Vellore Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Convolutional Neural Network` `Image` `Benchmark` `Physics Related`

提出了一套基于质量感知的多尺度太阳丝状线分割管线，能够在 2048×2048 的 GONG Hα 图像上一次性定位、识别并精细化描绘每条丝状线。 创新点在于：① 将全盘 YOLO11m 与局部窗口 YOLO11m 结合生成互补候选；② 通过 69 维特征集构建的质量评估器实现候选排序与去重；③ 采用基于提示的条件 mask 细化器，仅对高质量候选执行几何修正；④ 对 Panoptic Quality（PQ）做了精确的增量分析，给出实例增删对 PQ 的数学阈值。 核心技术包括：YOLO11m‑seg 检测器、基于 Hungarian 匹配的 PQ 评估、特征工程（检测置信度、交叉支持、像素统计、形态学、邻域信息）、随机森林/梯度提升机质量评估器、提示编码的 U‑Net 细化器以及顺序去重裁剪算法。 使用 MAGFiLO 专家标注数据集（包含 707 训练/校准图像、180 条测试图像）以及 GONG Hα 全日观测序列；验证数据集为 51 场历史审核图像，跨 46 天。 与单源检测、去掉质量评估器、去掉细化器、加入曲线候选等多种配置做对比。完整系统在历史审核上达 PQ≈0.459（SQ≈0.680，RQ≈0.675），公开排行榜显示 0.39；去掉质量评估器下降 ≈0.01，去掉细化器下降 ≈0.012，说明两者对性能贡献显著。相对单源检测，双源融合提高 ≈0.003 PQ，但因冗余导致 FP 增多。 主要限制包括：① 评估使用了已多次复用的历史审核集，未包含未见过的数据；② 缺乏跨观测站/时间的独立测试；③ 仅质量评估器做了多次随机种子重训练，未复现整个模型的随机性；④ 评估器与官方 PQ 计算未完全匹配；⑤ 未公开完整的检查点与推理包，导致完全复现困难。

---

## 681. CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping

**arXiv ID:** 2612.17119 | [PDF](https://arxiv.org/pdf/2612.17119v1)

**作者:** Jiaojiao Han `[一作]` (University of California San Diego), Xin Xu `[通讯]` (University of California San Diego)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Computational Efficiency` `Auto Encoder` `Agentic AI` `Text`

本文提出了一个名为 CAFE 的成本高效代理式特征解释框架，用于解释稀疏自编码器（SAE）的特征。 创新点在于引入停滞感知的早停规则，避免不必要的迭代；并在终止验证阶段加入 TokenChange 输出侧证据，以提升解释质量。 技术上结合了代理式迭代推理、签名支持、进度得分、停滞检测以及 TokenChange 方法。 使用了 Gemma‑2‑2B 和 Llama‑3.1‑8B‑Instruct 的公开残差流 SAE，并采集了激活示例及 Pile 语料。 与单次推理基线 Neuronpedia、EnsembleR 以及迭代基线 SAGE 比较，CAFE 在保持或提升生成准确率、输入/输出得分的同时，将 token 消耗降低 74.9%–88.7%，并在多数实验中获得最优或次优性能。 局限性包括仅在两款模型上评估，缺乏对更大、多语言或不同 SAE 架构的验证；评估指标受单一评估者偏见，可能无法完全衡量语义精度与可解释性。

---

## 682. Detective Eyes: Environment-Responsive Narrative Interfaces that Turn Looking into Storytelling

**arXiv ID:** 2612.17120 | [PDF](https://arxiv.org/pdf/2612.17120v1)

**作者:** Qing Zhang `[一作]` (University of Tokyo), Yoshio Ishiguro `[通讯]` (University of Tokyo)

**关键词:** `Human-Computer Interaction` `Generation` `Transformer` `Vision Language Model` `Video` `Multimodality`

通过手机摄像头无提示地将实时自述视角转为连续侦探故事。 提出基于BOI探寻和限度虚构许可的实时叙事框架，结合快慢VLM管线实现低延迟。 使用Gemini系列VLM、轻量化视觉扫描、快慢混合推理、六字段故事记忆以及移动端客户端实现。 使用公开的Aria Everyday Activities、Meta Reality Labs-R、Neon egocentric视频。 在对照实验中，限度虚构叙事显著降低重复感且与单一VLM无显著差异；现场实验显示用户认为故事有趣、受摄像方向影响，平均生成延迟为6.6 s。 BOI取样率低、短时段实验、缺乏长时持续性验证、对人脸/隐私处理不足，以及模型性能和延迟限制。

---

## 683. Does One Question Suffice? Single-Turn Clarification for Underspecified Code Generation

**arXiv ID:** 2612.17115 | [PDF](https://arxiv.org/pdf/2612.17115v1)

**作者:** Md Zahidul Haque `[一作]` (William & Mary), Antonio Mastropaolo `[通讯]` (William & Mary)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文提出一种单轮澄清策略，代码生成模型在生成最终程序前向用户询问一个问题以消除提示中的歧义。 创新点在于结合read‑back技术与修订编码指令，让模型先给出草稿并让用户纠正，单一问题即可显著提升通过率。 采用 GPT‑4 作为代码模型，并利用 read‑back、修订指令和调用匹配包装器生成并筛选候选代码。 实验数据集包含 HumanEval 与 MBPP 的 7,961 条训练任务、770 条验证提示以及评委隐藏测试集。 与基线系统及 ICSE 2027 Clarification Challenge 其他参赛者对比，该方法在验证集 TDS 从 65.97% 提升至 78.07%，隐藏测试 75.43%，位列第六。 局限性包括只能提出一个问题，且在隐藏需求超过三项时成功率显著下降，同时依赖单一语言和模型。

---

## 684. Fine-Grained Policies for Nested Control and Scoped Data Flow in AI Agents

**arXiv ID:** 2612.17087 | [PDF](https://arxiv.org/pdf/2612.17087v1)

**作者:** Karuna Grewal `[一作]` (Cornell University), Umang Mathur `[通讯]` (National University of Singapore)

**关键词:** `Programming Languages` `Agentic AI` `Transformer` `Large Language Model` `Text`

研究AI代理在执行复杂任务时对嵌套控制流和作用域数据流安全策略的遵从性，并构建了12条安全政策，利用SafeTree/SafeNom语言编译为自动机实现在线运行时监控； 首次将编程语言的分布式系统监控技术（可见栈自动机和命名自动机）与AI代理执行树相结合，系统化评估嵌套调用与数据依赖的安全属性，并展示不同 guardrail 层次对违规率与任务完成率的影响； 使用SafeTree和SafeNom安全策略语言及其编译器生成可见栈自动机和命名自动机；在四种大型语言模型（GPT‑6‑Luna、GPT‑6‑Sol、Claude Haiku 5.5、Claude Sonnet 5.5）上部署代理；采用AgentDojo模拟的软件仓库环境进行实验； 25个软件维护任务（涉及 PR、review、test 等操作），每个任务与1-3条安全政策组合；在模拟仓库环境中生成执行树；每个模型/guardrail配置进行5次跑； 通过统计违规率（policy violation rate）和任务完成率（task completion rate）比较不同 guardrail 配置；实验表明：单独给 orchestrator 设高层 guardrail 时违规率为16.6%–60%；细化 guardrail 并非总能降低违规率；给每个代理提供 guardrail 可将违规率降至1.5%–12.7%，任务完成率基本不变，最多仅下降约2%；实时监控对任务执行时间的影响未显著； 仅在4种LLM、25个任务、模拟环境中验证，缺乏对真实大型项目的评估；guardrail 必须显式传递给所有代理；未量化监控的性能开销；安全策略覆盖范围有限，未覆盖更复杂的跨代理数据流；缺乏自动生成或解释 guardrail 的机制；

---

## 685. Predictive Dual Ascent for Safe Reinforcement Learning

**arXiv ID:** 2612.17100 | [PDF](https://arxiv.org/pdf/2612.17100v1)

**作者:** Ayoub Belouadah `[一作]` (University of Luxembourg), Yves Le Traon `[通讯]` (University of Luxembourg)

**关键词:** `Machine Learning` `Reinforcement Learning` `Safty and Privacy` `Time Series` `Benchmark`

提出了一种预测性对偶上升（Predictive Dual Ascent，PDA）方法，改进传统的拉格朗日主从双重更新，使多项式的乘子能够提前估计并补偿主方策略更新对约束的影响，从而提升安全强化学习的收敛稳定性和奖励-安全性平衡。 创新点在于：① 通过变分不等式（VI）视角诊断主从方法的对偶退化，发现对偶方向缺乏曲率导致振荡；② 设计最低阶的下三角预处理矩阵，仅给对偶方向注入正曲率；③ 将预处理系数设为主方步长，天然可预测，对偶更新从“反应性”变为“预测性”，并证明在局部条件下实现稳定收敛。 采用的技术包括：① 变分不等式与雅可比矩阵分析；② 预处理与低阶矩阵变换；③ 采用PPO（带剪辑奖励/成本）实现策略更新；④ 通过梯度截断与投影实现对偶更新；⑤ 结合多任务学习框架，对偶预测误差进行评估。 使用 Safety Gymnasium（共8个连续控制安全RL基准，包含四个运动学任务和四个导航任务）进行实验，比较不同安全RL方法的可行收益、成本偏差与多项式动态。 与PPO-Lag、TRPO-Lag、CPPO-PID、APPO、CSPO、CPO、FOCOPS、P3O等主从与增广拉格朗日、投影方法进行对比。PDA在6/8个任务上获得最高可行奖励，累计成本偏差平均降低34.3%，对偶动态更平滑，预测误差平均比无预测基线低13.4%。 局限性：① 仅在一阶近似与单步主方更新下分析，PPO多次批次更新的累计位移近似可能引入误差；② 预处理系数取决于主方步长，若主方步长变化较大可能影响稳定性；③ 对偶更新仍受约束梯度噪声影响，导致在某些环境（如HalfCheetah）预测误差略增；④ 仅在单约束情形下验证，对多约束场景需进一步推广。

---

## 686. Simulation-Free Schrödinger Bridges on Riemannian Manifolds

**arXiv ID:** 2612.17103 | [PDF](https://arxiv.org/pdf/2612.17103v1)

**作者:** Jianzhe Li `[一作]` (Peking University), Peijie Zhou `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Optimization` `Stochastic Differential Equation` `Flow-based Model` `Biomedical Data`

提出了 SSR-FM，一种无模拟（simulation‑free）的 Schrödinger 桥学习框架，能够在 Riemannian 流形上通过流匹配与分数匹配高效逼近随机传输。 创新点在于利用小噪声热核展开构造几何感知的耦合成本和围绕最短测地线的高斯条件路径，既避免了训练时的扩散路径模拟，又实现了在相同 Riemannian Brownian 参考下统一耦合与插值的目标。 采用了 Riemannian Brownian 参考、热核近似、Sinkhorn 迭代求耦合、几何对齐的高斯条件分布、流匹配与分数匹配的回归目标，以及基于训练得到的流场与分数场重构的局部 Itô SDE。 在合成曲面、SO(n)/U(n) 群、地理漂移器与气旋、分子二面角（T^2、T^18）、以及单细胞转录组与表面标记等多种真实与合成数据集上进行了实验。 与 OT‑CFM、SF²M、Metric FM、RFM、RDSB 等现有方法在隐藏时间点的 Wasserstein‑1（W1）误差和流形距离误差上对比，SSR‑FM 在所有测试中都实现了最低的 W1 误差并保持几何误差几乎为零，整体性能显著优于基线。 局限性在于仅依赖单一最短测地线的低噪声近似，噪声增大或存在多条测地线时精度可能下降；此外，预处理阶段需计算测地线与协方差，尤其在高维数据估计度量时会产生较高的计算成本。

---

## 687. From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models

**arXiv ID:** 2612.17062 | [PDF](https://arxiv.org/pdf/2612.17062v1)

**作者:** Nihal Gazi `[一作]` `[通讯]`, Nihal Gazi

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Large Language Model` `Contrastive Learning` `Text` `Benchmark`

开发 IsoLM，一个使用冻结对比学习编码器的词向量几何空间作为词表预测的低参数小型语言模型。 创新点在于用 ZCA 白化+ hypersphere 归一化恢复对比向量的等距性，并利用该静态几何结构替代可学习词表，实现极低参数、零经验 OOV 支持。 技术包括 float32 ZCA whitening、ℓ2 hypersphere 归一化、可学习温度、轻量化语义适配器、Embedding‑conditioned bias MLP 以及可选的低秩词残差。 评测数据集涵盖 TinyStories (1M–180M tokens, V=24k)、WikiText‑103 (V=100k, 40M tokens) 以及 LAMBADA、BLiMP 语法基准。 与同规模 Scratch 模型相比，IsoLM 在验证困惑度、稀有词困惑度和 Top‑1 准确率上均有提升；在 V=100k 时参数量减少 16.9×，稀有词困惑度下降 75.5×。 限制包括软最大化仍需对全词表做点积、OOV 频率先验低导致排名略低，以及对大词表的计算量仍需路由或采样优化。

---

## 688. CurlScore: Non-Conservative Geometry for OOD Detection in Diffusion Models

**arXiv ID:** 2612.17065 | [PDF](https://arxiv.org/pdf/2612.17065v1)

**作者:** Chi Zhang `[一作]` (Beijing Jiaotong University), Wei Wang `[通讯]` (Beijing Jiaotong University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Image` `Benchmark`

提出一种训练无关的 OOD 检测方法 CurlScore，利用预训练扩散模型得分 Jacobian 的反对称（curl）部分的最大奇异值作为判别指标。 创新点在于把扩散模型得分 Jacobian 的反对称分量视为非保守性信号，理论证明其在 ID 上受限、在 OOD 上无约束；同时通过矩阵自由幂迭代高效估计最大奇异值，显著提升 OOD 检测效果。 技术手段包括：预训练扩散模型（EDM、iDDPM）、矩阵自由幂迭代求最大奇异值、非保守性理论分析、对流匹配（flow matching）向量场的推广。 实验数据集涵盖：CIFAR‑10、CIFAR‑100、SVHN、CelebA、ImageNet（与 SVHN、Textures 进行 OOD 对比）以及 Flow Matching 的 CIFAR‑10。 与传统生成模型方法（NLL、DDPM‑OOD、LMD）以及最新 DiffPath、SCOPED、EigenScore 等方法进行对比；CurlScore 在标准基准上的平均 AUROC 为 0.884，最差 0.673，明显优于同类方法；在 ImageNet 上平均 AUROC 0.816、最差 0.662；在 Flow Matching 上平均 AUROC 0.789，均表现出最佳或接近最佳的性能。 局限性：在某些 ID/OOD 组合（如 SVHN 为 ID）上仍不及 EigenScore；对极易区分的情况提升有限；需要适当的噪声采样次数和幂迭代步数来保证估计准确性。

---

## 689. Motion-Dependent Uncertainty for Asynchronous Stereo Human Pose Reconstruction: A Controlled Reliability Study

**arXiv ID:** 2612.17057 | [PDF](https://arxiv.org/pdf/2612.17057v1)

**作者:** Jigyashman Hazarika `[一作]`, Karthik Vasu `[通讯]` (BMS Institute of Technology and Management)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Video` `Time Series`

提出AST‑Cov，一种分析式、无训练的可靠性框架，用于异步双摄像机下的三维人体姿态重建，并实现了基于运动相关时间不确定性的可弃权与误差量化。 创新点在于将第一阶运动相关时间不确定性（σ²Δt g gᵀ）与空间与标定协方差耦合，并通过Huber加权Levenberg‑Marquardt三角化传播，结合观测可观性与关联门控实现对异步误差的精准评估与主动弃权。 采用的技术包括解析式协方差传播、Huber‑whitened LM三角化、观测可观性/关联门控、风险‑覆盖曲线（AURC）评估、以及基于配对簇的精确假设检验。 使用的实验数据集包括：合成仿真轨迹（8个独立种子共152条轨迹，涵盖同步、异步、未见chirp、压缩等19种子），以及公开的CalTennis双摄像机实景视频（四段比赛片段）。 与传统最近帧、Huber、等距不确定性等基线对比，AST‑Cov在主要异步情形下AURC下降约16.8%（全覆盖MPJPE提升不到0.5%），并在实景视频上显著降低骨骼长度CV；在保留坐标的实验中表现出更稳健的风险排序。 局限性包括：95%置信椭圆未校准（覆盖率从53%到100%不一）、缺乏多视角或真实3D标定数据、在多人人身交叉场景中仍需关联门控、仅针对双摄像机、未实现零时延在线推理，以及统计显著性未通过多假设校正。

---

## 690. Evidence-Grounded OTC Medication Identification with Compact Models and a Large Language Model

**arXiv ID:** 2612.17051 | [PDF](https://arxiv.org/pdf/2612.17051v1)

**作者:** Jibin Joseph `[一作]` `[通讯]` (University of Texas at Austin), Jibin Joseph (University of Texas at Austin)

**关键词:** `Machine Learning` `Drug Discovery` `Classification` `Transformer` `Large Language Model` `Text` `Tabular` `Biomedical Data`

比较了基于特征的 XGBoost、集成 Set Transformer 与未调优 Gemma 4 31B 大语言模型在 OTC 药物识别任务中的性能。 提出了基于源信息的证据验证器，证明了在 compact 模型中加入规则可显著提升准确性，并构建了面向证据的固定挑战集。 采用 XGBoost 分类、基于 Set Transformer 的候选集注意力模型、Gemma 4 31B 语言模型，以及 deterministic FDA/RxNorm 解析器，并使用 deterministic adapter 进行验证。 使用 FDA National Drug Code (NDC) 目录、FDA 结构化产品标签和 2026 年 11 月版 RxNorm 的官方药品记录。 在 230 条验证案例中，Set Transformer 取得 83.91% 的联合准确率，接近 Gemma 的 84.35%，但 Gemma 在成分与完整配方识别上更优，compact 模型的验证器提升了 9.13 分。 局限在于挑战集规模小、样本偏向、缺乏独立临床评估、模型硬件差异以及规则验证导致的过度保守与误拒答。

---

## 691. Reduced order modeling of parameterized problems with discontinuities via spline-based learning

**arXiv ID:** 2612.17053 | [PDF](https://arxiv.org/pdf/2612.17053v1)

**作者:** Viral Paresh Chheda `[一作]` (RWTH Aachen University), Margarita Chasapi `[通讯]` (RWTH Aachen University)

**关键词:** `Computational Engineering, Finance, and Science` `Physics Related` `Auto Encoder` `Mesh`

开发了一种非侵入式参数化 ROM 框架，通过 POD 或自编码器构建降维空间，并使用基于样条的激活网络（Spline-Activated NNs）和 Kolmogorov‑Arnold 网络（KANs）来逼近参数到降维空间的映射，以解决具有断裂和异质性等断层现象的结构力学问题。 创新点在于：①将样条激活函数嵌入 MLP，形成可学习的单元级激活函数；②将 KANs 引入 ROM 参数映射，通过一维样条参数化权重实现更高的表示效率；③将这两种样条学习方法与 POD 和深度自编码器相结合，保持非侵入性且显著降低可训练参数数量。 使用的技术包括：
- Isogeometric Analysis (IGA) 进行高保真 FOM 计算；
- Proper Orthogonal Decomposition (POD) 与深度自编码器进行降维；
- 样条激活网络与 KANs 进行参数映射；
- Halton 与 Sobol 序列进行参数采样；
- PyIGA、migfem 等开源工具进行 FOM 求解；
- PyTorch 进行网络训练与推理。 采用三组测试数据集：
1. 2D 边缘裂纹板（3D/4D 参数化）
2. 2D 四分之一环形含异质性内嵌体（2D 参数化）
3. 3D 立方体含球形异质性内嵌体（1D 参数化）
每组数据均通过 Halton 采样生成 900 训练样本，Sobol 采样生成 500 测试样本。 评估方法：
- 计算投影误差、参数映射误差和总误差；
- 对比 POD‑KAN、POD‑Spline‑NN、POD‑MLP、DL‑KAN、DL‑Spline‑NN、DL‑MLP 的误差、训练时间、在线推理时间和可训练参数数量。
- 结果显示：KAN 在保持相同或更低误差的前提下，训练参数数目显著少于 MLP；Spline‑Activated NNs 在多数情形下优于普通 MLP；在线预测时间均在 10⁻⁴–10⁻³ s 范围，远快于 FOM 计算（秒级）。 局限性：
- 离线训练时间相对较长，尤其是 KANs 需要更新样条网格；
- 对于高维参数空间，样条激活函数的网格范围需要手动调节，否则会影响逼近性能；
- 对于强非线性或局部不连续性，仍可能出现振荡误差，需要引入局部 ROM 或更复杂的解码器；
- 目前仅在结构力学类断层问题中验证，其他 PDE 类型的泛化性待进一步研究。

---

## 692. IsoCal-TTA: Label-Free Online Calibration for Test-Time Adaptation (Student Abstract)

**arXiv ID:** 2612.17154 | [PDF](https://arxiv.org/pdf/2612.17154v1)

**作者:** Vineet Yadav `[一作]` (Guru Gobind Singh Indraprastha University), Sudipta Roy `[通讯]` (University of New South Wales)

**关键词:** `Artificial Intelligence` `Domain Adaptation` `Image`

提出一种严格因果的、无标签的测试时校准方法IsoCal-TTA，用于在分布偏移下恢复置信度与正确性的关系。 创新点在于将预测一致性作为无标签的正确性代理，用于在线拟合等距回归映射，从而实现对置信度的动态校准，并将模型适应与校准分离。 使用TENT的熵最小化进行模型适应，利用风格和内容扰动的预测一致性产生代理，随后用等距回归（Isotonic Regression）对置信度映射进行校准。 在CIFAR-10-C数据集（15种失真，5级严重度）以及动态非平稳流上进行评估。 与TENT、EATA、SAR、标签温度标定、SICL等基线比较，IsoCal-TTA在所有严重度下将ECE从最高14.12%降至4.73%，相对降低约66%，仅改变0.05%的准确率；在动态流中ECE从19.65%降至6.92%。 局限在于代理假设始终与正确性正相关，可能在突变变化时滞后；评估仅限于CIFAR-10-C和合成非平稳流，未验证其他架构、真实时间序列和代理失效情况。

---

## 693. A Ray-Tracing GPU Simulator Calibrated Through LLM Agents

**arXiv ID:** 2612.17039 | [PDF](https://arxiv.org/pdf/2612.17039v1)

**作者:** Raul Taranco `[一作]` (Huawei Technologies), Antonio González `[通讯]` (Universitat Politècnica de Catalunya)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Large Language Model` `Agentic AI` `Mesh` `Video` `Benchmark`

开发并校准了基于 GPGPU‑Sim 的实时光线追踪 GPU 仿真器 RayTracerSim，改进了其功能模型和时序模型，并提供了支持 glTF 场景（含动画序列）的 Vulkan 路径追踪器以及一套完整的测试场景。 ① 首次通过对 NVIDIA Ampere RT 核心的微基准测量构建 RT 单元模型，并通过 LLM 代理循环实现自动校准；② 功能模型严格遵循 Vulkan 规范，光线计数误差下降至 1% 以内；③ 提供了可扩展的 glTF 场景和动画序列，使仿真能够覆盖真实游戏工作负载。 使用了 Vulkan API、Mesa 的 lavapipe、GPGPU‑Sim、LLM 代理（Claude Fable 5.2/Opus 5.5）驱动的自适应校准循环、微基准、GPU 时钟计数、计数器分析以及缓存层建模技术。 使用了 LumiBench、Khronos Sample Collection、TauBench、NVIDIA ORCA、Godot 游戏演示以及将这些场景导出为 glTF 的数据集；另外为验证使用了 512×512 的保留帧。 通过与真实 Ampere GPU 的周期、光线计数、内存访问、缓存命中等多维度对比评估。相较于原 GPGPU‑Sim，平均误差（MAPE）从 12% 降低到 0.9%（帧周期）和 3.8%（光线计数）。在 128×128 分辨率下平均误差 0.8%；在 256×256 分辨率下误差保持约 1.3%，不随分辨率显著增长。 仅在一台 Ampere 笔记本 GPU 上验证；未覆盖更高架构（如 RTX 5090）新增的 RT 特性（如 opacity micromaps、shader 重排序）；未建模功耗；BVH 节点格式仍使用自行构建的模型，未完全复现驱动编码；校准依赖私有工作负载，可能导致过拟合；仅评估路径追踪工作负载，未涵盖混合光栅化+光线追踪的典型游戏场景。

---

## 694. Latency Tolerant Integration of High-Bandwidth Flash for Capacity-Intensive LLM Inference on a Single GPU

**arXiv ID:** 2612.17137 | [PDF](https://arxiv.org/pdf/2612.17137v1)

**作者:** Hakam Atassi `[一作]`, Amro Awad `[通讯]`

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

无法获取论文的具体内容，无法确定其研究工作 未知 未知 未知 未知 未知

---

## 695. Do LLMs Notice Implausible Tabular Values During Prediction?

**arXiv ID:** 2612.17152 | [PDF](https://arxiv.org/pdf/2612.17152v1)

**作者:** Hoon Cho `[一作]` (New York University), Emily Black `[通讯]` (New York University)

**关键词:** `Artificial Intelligence` `Classification` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Tabular` `Biomedical Data`

研究大型语言模型在医疗决策任务中如何处理表格数据的离群值，评估其是否能在推理时提示异常并衡量异常对预测的影响。 提出了受控扰动框架和三类评价指标（无变化、静默偏移、显式标记），可系统测量LLM对OOD输入的识别与响应能力。 采用零样本提示、两步推理（先生成单句推理再给出二分类答案）和固定正则表达式检测异常表述，比较标准提示与加入“输入有效性”提示的差异。 在三组临床二分类数据集（糖尿病、心血管病、UCI心脏病）上进行评估，挑选200行样本并在其上施加单变量与多变量离群扰动。 对八种LLM（GPT‑4o‑mini、GPT‑4o、Mistral‑7B、LLaMA‑3.2‑1B/3.2‑3B/3‑8B、Qwen2.5‑1.5B/7B）进行比较；结果显示标准提示下大多数模型几乎不提示离群（Flag率1%–32%），且存在显著的静默偏移；加入输入有效性提示对部分模型改善显著，其他模型却未获益甚至恶化；模型规模与提示效果呈一定相关。 局限在于扰动范围有限（仅覆盖几类临床可解释异常）、异常检测依赖固定正则表达式（可能漏检或误检）、只测试了单一步骤零样本提示，未考虑更丰富的提示或外部验证器。

---

## 696. Boosting Driving World Models with LiDAR Supervision

**arXiv ID:** 2612.17126 | [PDF](https://arxiv.org/pdf/2612.17126v1)

**作者:** Stéphane Eilles-Chan Way `[一作]` (Valeo.ai), Victor Besnier `[通讯]` (Valeo.ai)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Generation` `Transformer` `World Model` `Video` `Point Cloud` `Multimodality`

联合生成RGB视频和LiDAR扫描，实现驾驶场景的动作控制预测 首次在驾驶世界模型中利用360° LiDAR进行双流联合建模，并提出轨迹对齐AdaLN与射线局部坐标交叉注意力 采用双流Transformer、LoRA微调、ray-based cross-modal attention、AdaLN、GTA/UCPE等技术 使用nuScenes、WOD、OpenDV、PhysicalAI等公开驾驶数据集进行训练与评估 与现有最先进方法对比，在nuScenes上FVD降至59、ADE下降43%，在WOD、OpenDV实现零样本迁移，并在多视角生成中取得最低FVD 局限性在于训练与推理的计算成本较高，且目前仅在短至中等时长（≈4.75s）内表现优异，尚未验证更长时间或闭环决策场景

---

## 697. When Agent Responses Shape What Follows: Safety in a Deployed AI Teammate

**arXiv ID:** 2612.17122 | [PDF](https://arxiv.org/pdf/2612.17122v1)

**作者:** Sue Hyun Park `[一作]` (Krafton), Hyunseung Kim `[通讯]` (Krafton)

**关键词:** `Computation and Language` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Audio` `Text` `Sequential`

本文通过对 PUBG 游戏中语音 AI 同伴的真实交互日志进行审计，系统性分析了多轮会话中安全边界的持续失效与传播。 创新点在于将安全评估从单轮响应扩展到长期交互状态，提出了包含解释、参与与状态更新的交互级安全规范，并验证其对安全性的影响。 采用两阶段安全分类管道、聚类分析、基于历史重放的 LLM 评估以及 Gemini 3 Flash 判别器，对模型行为进行技术性检测和对比。 使用了 PUBG 现场服务中收集的韩语和英语语音交互日志，涵盖数十万轮对话与完整比赛的游戏上下文。 通过与部署的 2B 模型对比 Gemma 31B、Claude Opus 4.8 等更大模型的无害响应率进行评估，结果显示早期失败会导致安全率显著下降，尽管大模型整体更安全，但仍无法完全抵消历史负面影响。 局限性包括对安全检测器的依赖、缺乏因果推断、以及在历史状态修复与自我纠错方面的技术瓶颈。

---

## 698. Quantised GBP: Information Theoretic Compression For Multi-Robot Communication

**arXiv ID:** 2612.17096 | [PDF](https://arxiv.org/pdf/2612.17096v1)

**作者:** Tom Yates `[一作]` (Imperial College London), Andrew J. Davison `[通讯]`

**关键词:** `Robotics` `Compression` `Robotic Intelligence` `Optimization` `Simultaneous Localization and Mapping` `Graph` `Time Series`

本文提出了一种基于预测分布、参数白化和离散位分配的在线量化方案，用于显著减少多机器人高斯贝叶斯传播（GBP）通信量 创新点在于利用消息的时序相关性、高斯分布特性和参数收敛分离性，结合二阶KL近似实现可动态、分布式、参数级的量化控制 主要技术包括Cauchy预测分布、信息形式高斯表示、KL散度的二阶展开、白化变换、矩阵对数编码与位分配优化 在公开的二维位姿图优化数据集（intel、fr079、frh、csail、mit）以及合成的16机器人同心圆定位实验中进行评估 与标准GBP、浮点精度、事件驱动和统一量化基线相比，量化GBP在保持相当轨迹误差的同时，通信比率下降至约2%（约98%压缩），并在大多数实验中几乎无额外能耗与误差损失 主要限制包括编码时间大约提升8倍、需要存储最近两条已解码消息、对白化近似（L_{t-1}≈L_t）敏感、以及未考虑丢包、错误校正和可变位长前缀开销

---

## 699. Is it Explanation or Control? An Experimental Study of Counterfactual Explanations and User Control in News Recommender Systems

**arXiv ID:** 2612.17106 | [PDF](https://arxiv.org/pdf/2612.17106v1)

**作者:** Fehmican Aydemir `[一作]` (Jheronimus Academy of Data Science), Martijn C. Willemsen `[通讯]` (Jheronimus Academy of Data Science)

**关键词:** `Human-Computer Interaction` `Recommendation System` `Explainability and Interpretability` `Text`

本文通过自定义新闻推荐系统 NewsFlow，系统性比较了反事实解释（counterfactual explanations）与阅读历史控制（reading‑history control）这两种可解释性与可控性机制对用户满意度、信任度以及感知透明度与代理感（agency）的影响，并采用 2×2 实验设计与结构方程模型（SEM）对其因果关系进行建模。 创新点在于：①首次在新闻推荐领域同时操纵解释与控制两项功能，并通过实验验证它们的独立与交互效应；②将 SEM 与行为日志相结合，揭示解释通过提升用户代理感进而增强透明度，最终影响信任与满意度的间接路径；③发现解释与控制的组合并未产生叠加效应，甚至对满意度有负向直接影响，为解释-控制设计提供了实证依据。 技术上：使用基于内容的余弦相似度推荐模型；反事实解释通过“leave‑one‑out”方法计算每个历史条目移除后对推荐结果的影响；控制机制允许用户删除历史条目并即时重新生成推荐；界面采用“Why?”按钮显示解释，并在解释面板或侧边栏提供删除操作；实验中收集自评问卷（透明度、代理感、个性化、信任、满意度）与交互日志（阅读时长、解释查看次数、历史删除次数）。 数据集：先在 pilot 阶段使用 MIND‑small（51,282 条新闻）生成人工文本；在 main 阶段切换到 IDEA（7,953 条英国新闻）并加入多样性约束，确保推荐多样化。两阶段均使用嵌入表示（MiniLM‑L6‑v2）和内容相似度排序。 方法对比：先进行 70 人 pilot 试验收集初步效果，然后在 Prolific 上招募 258 人进行正式实验。结果通过结构方程模型评估解释与控制的主效应、交互效应及其对满意度、信任的直接与间接影响。结果显示：①解释显著提升代理感并通过透明度间接提升信任；②解释对满意度有直接负向影响，导致总体无显著效应；③控制对满意度与信任无正向影响，且对透明度有负向直接效应；④组合使用并未产生叠加益处。 局限性：①使用离线历史新闻而非实时动态内容，可能影响推荐相关性；②实验任务仅为短期浏览，未能观察长期使用行为；③界面设计与可发现性问题导致部分控制功能被忽视；④样本主要来自大学生/英国 Prolific 用户，外推性受限；⑤仅对比了反事实解释与控制，未与其他解释形式（如特征重要性、例子基解释）做直接比较。

---

## 700. L2M-RC: Calibration-Free Language-to-Motion Control under Hardware Variation via Residual Reinforcement Learning

**arXiv ID:** 2612.17077 | [PDF](https://arxiv.org/pdf/2612.17077v1)

**作者:** Musabbir Al Momit `[一作]` (University of Oklahoma), Jueming Hu `[通讯]` (University of Oklahoma)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

构建了一套从自然语言指令到差速驱动机器人低层控制的完整管线，包含语言解析、速度命令解码和残差强化学习校正。 创新点在于：①使用 LoRA 低秩微调的语言模型实现对自由文本指令的结构化解析；②将残差 RL 与已知差速驱动 kinematics 结合，只需本机运动传感器即可在不进行硬件标定或定位的情况下，对硬件差异（如轮子几何、摩擦等）实现跨机器人一致性控制。 技术包括：大规模预训练语言模型 (Qwen3-4B-Instruct) + LoRA 微调；Deterministic 解码器生成可执行速度命令；残差强化学习（PPO）在 Isaac Sim 的 PhysX 物理仿真中进行域随机化训练；PID 反馈控制与纯 RL 对比实验。 数据集：共 252 条指令/JSON 对 (230 训练/22 验证)；含 40 条多句指令、225 条拒绝测试；模拟环境中五种轮子几何比例 (±20%) 用于训练，另两种 0.95/1.05 作为未见测试。 对比方法：在相同仿真环境、相同硬件模型下评估 nominal、调参 PID、纯 RL 与残差 RL 四种控制器。评估指标为位置均方根误差 (RMSE) 以及 yaw‑rate 偏差/波动。实验表明残差 RL 在直线、恒曲率弧和序列指令的所有测试中均实现最低 RMSE，优于 nominal、PID 与纯 RL。 局限性：仅在仿真中验证，未在真实机器人上测试；仅随机化轮子几何差异，未覆盖更广泛的驱动参数（齿轮、扭矩饱和等）；语言解析仅支持预定义动作集合，无法处理超出范畴的自由文本；缺乏全局定位信息，所有误差仅通过本机运动反馈修正。

---

## 701. Accurate Battery Health Estimation with Uncertainty Awareness

**arXiv ID:** 2612.17076 | [PDF](https://arxiv.org/pdf/2612.17076v1)

**作者:** Amira Bellali `[一作]` (Université Polytechnique Hauts-de-France), Hamza Ouarnoughi `[通讯]` (University of Sharjah)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Convolutional Neural Network` `Time Series`

构建并训练 BEM-SOH 模型，用双向 Mamba 编码器、多尺度卷积、注意力池化和证据回归实现电池 SOH 的精准估计，并输出其不确定性分解。 将双向 Mamba 与 Normal–Inverse‑Gamma 证据回归相结合，首次在电池 SOH 估计中同时捕获局部与长程退化模式，并通过后验等距校准提升预测区间的可靠性。 采用 1D 多尺度卷积、双向 Mamba 状态空间网络、注意力池化、NIG 证据回归、等距回归校准以及 PyTorch 实现的端到端深度学习框架。 主要使用 MIT–Stanford LFP/Graphite 循环寿命数据集；同时在 SNL NCM 与 NCA 数据集上测试跨化学推广能力。 通过基线单向 Gaussian、双向单向、证据回归、以及多尺度/注意力/校准等消融实验进行对比；最终在测试集上实现 MAE 0.0917%，R² 0.9986，校准后 90% 预测区间覆盖率 0.9109，区间宽度缩小 77%；与 Tao、Kuang 等最新方法相比，精度相当或更优，并且提供不确定性分解、校准和部署指标。 模型在不同化学种的泛化精度下降，主要误差来自测量噪声，未实现在线自校准或自适应不确定性建模，需改进感测与预处理以进一步提升鲁棒性。

---

## 702. LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers

**arXiv ID:** 2612.17080 | [PDF](https://arxiv.org/pdf/2612.17080v1)

**作者:** Jiayu Qin `[一作]` (Meituan), Xunliang Cai `[通讯]` (Meituan)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

提出 LoopExit 方法，在标准 Prelude–Core–Coda 循环 Transformer 的预填充阶段提前退出，后续解码仍保持完整 R 轮计算，显著减少预填充的 FLOPs 与 KV 缓存。 创新点在于：① 通过共享最深写入 round 的 KV 与局部窗口，实现在不重构网络结构、不增加参数的前提下实现预填充早退出；② 采用“镜像 Coda”与“窗口对齐短重放”策略，保持解码质量并减少 KV 需求；③ 统一的 midpoint 退出策略与 bounded local window，使得模型在多规模、多上下文长度下均保持高效与无损失。 使用的技术包括：循环 Transformer (Prelude–Core–Coda)、KV 缓存共享与压缩、共享–局部注意力、镜像 Coda、窗口对齐短重放、从零预训练与少量持续预训练 (CPT)、GPU 端 TTFT 与解码吞吐量评测。 训练集：FineWeb‑Edu（dense 模型）；大型 MoE 训练使用 Muon 训练框架，验证集包括 MMLU、CMMLU、C‑Eval、BBH 等。测试集中包含 2K–16K 上下文长度的长文本。 与标准循环、KV 共享 (LPT, CLA)、异构 Encoder‑Decoder 变体 (Loop‑CED, YOCO‑U, LooM) 等基线比较。实验表明：LoopExit 在 144M–770M dense 模型中解码困惑度下降 1.1%–1.4%，5‑任务准确率提升 0.3–0.8pp；在 51B KDA 与 69B MLA MoE 上平均提升 2.78 与 1.33 分。TTFT 速度提升 1.92–1.98×，解码吞吐量保持或略优，显存占用与并发吞吐显著提高。 局限性：① 预填充退出固定为中点 (b = R/2)，未针对不同提示难度动态调整；② 解码阶段仍完整执行 R 轮，未进一步降低解码时延，缺乏动态解码深度或 token‑级早退出方案。

---

## 703. CAST: Composable Attack Scenarios with Traceable Labels

**arXiv ID:** 2612.17030 | [PDF](https://arxiv.org/pdf/2612.17030v1)

**作者:** Abdullah Aldaihan `[一作]` (Imperial College London), Sergio Maffeis `[通讯]` (Imperial College London)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Data Synthesis` `Time Series` `Benchmark`

研究了一个可控的攻击场景生成框架 CAST，能够在同一实验环境下灵活更换攻击或正常行为并生成可追溯的标签。 创新点包括：1) 引入实验可控性概念，支持模块化组合机器、网络、监控；2) 通过行为记录和确定性标记策略实现标签可追溯；3) 在同一基线下构建 Linux/Windows 两套可扩展的桌面攻击场景，便于对比不同攻击策略的检测效果。 使用技术包括 Python 框架、Incus/VMs、Sysdig/ETW、Zeek 与 dnsmasq 监控、agent 驱动的脚本/终端交互行为、行为记录与指标、时间匹配与传播两种标签策略。 数据集共十个：八天的基准训练数据（Linux、Windows），以及四种攻击（Loud、Quiet、Stealthy、Evasive）对应的四小时捕获，每种攻击在两平台各四份。 评价方法：在 PIDSmaker 中训练四个最新 PIDS（FLASH、Kairos、Orthrus、Velox），使用 ROC‑AUC、PR‑AUC 与 ADP 三指标进行比较。结果显示平均 ROC‑AUC 约 81%，PR‑AUC 在 0–50% 之间，ADP 仅约 25%，并且不同攻击与平台之间存在显著差异。 限制包括：构建场景的前期投入大、工作负载仍是 agent 模拟，真实性有限；标签约定可能因研究者偏好而异；对攻击自动化和不同平台的扩展仍需进一步完善。

---

## 704. Validating the Decision Basis of LLM Resume Screeners

**arXiv ID:** 2612.17139 | [PDF](https://arxiv.org/pdf/2612.17139v1)

**作者:** Hoon Cho `[一作]` (New York University), Emily Black `[通讯]` (New York University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Text`

提出并实现了一个验证大型语言模型（LLM）简历筛选决策基础的框架，评估模型对各个职位相关资格的权重与一致性； 创新点在于从局部决策基础角度检验LLM的有效性和一致性，超越传统只关注决策级别的审计，并将结果与美国就业法中对工作相关性和程序公平性的要求关联； 采用了多模型评分（GPT‑5.4‑Mini、Claude Sonnet 5.5、Gemma‑4‑31B 等）和“差分实验”技术，使用多次评估来估计噪声并进行显著性检验； 使用了七个真实职位发布和两类简历数据：合成简历与来自 Kaggle 的真实简历，共计 27 份真实简历与 7 份合成简历，生成 661 份简历变体； 通过对比模型在不同资格水平、等价选项及姓名变化下的评分变化，计算本地决策基础，并用统计检验（BH 修正、等价检验）评估有效性；结果显示在真实简历上，模型在 24% 的测试中未能正确响应资格提升，16% 在等价选项上存在基础差异，20% 在姓名上存在基础差异； 局限包括：仅评估可双向变动的资格，未考虑资格交互；模型噪声大时难以确认基础差异；操作阈值与统计显著性标准可能影响结论；未能完整揭示所有模型决策依据。

---

## 705. DONK: Multiplayer World Models with Generative World State

**arXiv ID:** 2612.17162 | [PDF](https://arxiv.org/pdf/2612.17162v1)

**作者:** Guian Fang `[一作]` (National University of Singapore), Mike Zheng Shou `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Diffusion model` `World Model` `Knowledge Distillation` `Video`

提出了一种能够在多玩家环境中同时生成多视角视频和共享实体状态的模型，支持实时交互和世界编辑。 将实体状态作为生成模态与视频共享，在同一网络内联合推断，形成共享状态行，实现视角一致性、可读写状态和一次去噪即可完成多视角生成，并通过共享状态蒸馏提升实时性能。 基于扩散模型的多视角视频自回归网络，加入共享状态行；采用共享状态扩散、流映射蒸馏、分布匹配蒸馏、状态读写等技术。 在Rocket League（四人）和Counter‑Strike 2（Dust II）两个游戏数据集上训练和评估。 与MIRA、MultiWorld、Multics、Solaris、γ‑World、WorldCast等基线在gFID、gFVD、gFDD、跨视角误差、接触误差等指标对比；在Rocket League上实现最优gFID、跨视角一致性并在实时25‑27 FPS下超过10步MIRA；在CS 2也获得最优gFID与控制性能。 对极端快速摄像机移动或高动态范围场景的鲁棒性有限；仍受限于训练数据中已出现的实体模式，难以处理全新游戏机制；状态维度有限，复杂物理交互（如布料、流体）尚未覆盖。

---

## 706. RoMem: Role-Owned Memory with Collaboration Traces for Multi-Agent Systems

**arXiv ID:** 2612.17124 | [PDF](https://arxiv.org/pdf/2612.17124v1)

**作者:** Yuanyuan Liu `[一作]` (Northeastern University), Yanfeng Zhang `[通讯]` (Northeastern University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Graph Neural Network` `Graph` `Text` `Benchmark`

做了一个针对多智能体系统的角色拥有记忆框架RoMem，能在记忆中保留记录归属、协作关系并生成可复用洞察。 创新点在于把记忆组织与协作产生的所有权和连接结构对齐，通过角色拥有原始记忆、SegmentGraph以及多层级洞察实现局部与跨代理的受控复用。 采用角色拥有的原始记忆池、Typed SegmentGraph、基于证据的多层级洞察（私有、双人、子团队）以及检索时的图跳检索和作用域匹配等技术。 使用MARBLE/MultiAgentBench（Coding、Research、Database、Bargaining）和G-Memory基准（ALFWorld、PDDL、FEVER）进行评测。 与共享记忆、角色视图和分散记忆等基线相比，RoMem在所有任务上平均获得67.94分，最高基准提升5.69分，跨框架设置中八项任务位居第一，显示显著性能提升且运行时与token消耗更优。 限制包括在某些基于图协调的任务（如MacNet‑FEVER）中表现略逊，依赖固定团队结构，且对图构建与作用域选择仍需更自适应的研究。

---

## 707. Coling-UniA at GermEval 2025 Shared Task on Candy Speech Detection: Retrieval Augmented Generation for Identifying Expressions of Positive Attitudes in German YouTube Comments

**arXiv ID:** 2612.17109 | [PDF](https://arxiv.org/pdf/2612.17109v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 708. Dwell3R: Streaming 4D Human-Scene Reconstruction with Persistent Spatiotemporal Memory

**arXiv ID:** 2612.17158 | [PDF](https://arxiv.org/pdf/2612.17158v1)

**作者:** Pradyumna YM `[一作]` (University of Tübingen), Gerard Pons-Moll `[通讯]` (University of Tübingen)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Transformer` `Simultaneous Localization and Mapping` `Optical Flow` `Video` `Point Cloud`

提出了一种基于单目RGB视频的流式人-场景交互重建方法，能够同时恢复摄像机、全场景几何、人体姿态和接触信息。 创新点在于引入两种互补的记忆机制：一个场景记忆用于聚合并查询随时间累积的场景表面，另一个人类记忆用于保留并更新每个人体的姿态与接触证据；两者通过神经表面探针实现精确的三维交互推断。 核心技术包括：基于点云哈希表的稀疏场景记忆与学习的 keep/read heads、神经表面探针网络、跨帧自注意力的人体记忆 Token、以及在 GRAFT 框架上的迭代重建与优化。 使用了从 InHabit、S3DIS、ARKitScenes 等公开数据集收集的单帧交互样本，以及自建的高精度人-场景交互基准 …（通过将真实交互放入扫描场景并合成光流视频生成），并在真实两视RGB-D数据集上进行伪标签评估。 与单帧 GRAFT、RGB 视觉序列方法（如 M3R、Bipolar）以及双视 RGB‑D 优化方法对比，方法在 … 基准上实现了 1.8–1.9 倍的接触 F1 提升、姿态误差下降约 2 mm、世界坐标误差和加速度误差分别下降 30–50%，且单帧推理时间仅为 0.41 s。 局限在于假设场景静止、依赖于现有的基线模型（如点云重建、姿态估计），且对场景中的移动物体缺乏建模，未来可扩展至动态场景和更复杂的交互场景。

---

## 709. Natural Emergence of Cross-Modal Features in VLM Residual Streams

**arXiv ID:** 2612.17128 | [PDF](https://arxiv.org/pdf/2612.17128v1)

**作者:** Zelal Çiçek Taçyıldız Öztürk `[一作]` (TU Darmstadt), Kristian Kersting `[通讯]` (TU Darmstadt)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Transformer` `Vision Language Model` `Auto Encoder` `Image` `Text` `Multimodality`

本文利用标准Top-K稀疏自编码器（SAE）在多模态视觉语言模型（VLM）的共享残差流中发现跨模态特征，即同一方向同时在图像patch和文本token中对应同一对象类别。 创新点在于：①提出了基于人工标注的跨模态特征检验协议，独立测量视觉与文本的选择性；②展示了在无跨模态对齐目标的情况下，标准SAE即可恢复90%以上类别的跨模态特征；③验证这些特征可用于生成控制和逻辑推理。 主要技术包括：Top-K稀疏自编码器（SAE）重构模型激活；视觉与文本选择性指标（IoU、覆盖率、选择性边际）；跨模态特征筛选与冻结；方向干预（添加/减去decoder方向）以及基于SAE激活的决策树推理。 使用的公开数据集为COCOLogic‑V2（80类）、Pascal VOC 2012（20类）和Open Images V7（75类），并统一标准化类别名称。 对比方法包括：共享字典SAE vs. 两塔SAE、带/不带显式对齐；不同SAE训练模式（混合、仅图像、仅文本）以及预训练SAE迁移。性能方面：在所有模型中，跨模态特征覆盖率约73–78/80类，图像/文本的F1>0.80覆盖率在大多数模型中超过70%；对齐对共享SAE提升有限；跨模态方向可实现约60–80%的生成插入/抑制成功率。 局限性包括：评估仅覆盖标注对象和精确词匹配，忽略同义词、未标注对象；视觉与文本激活分别单独传递，未测量联合上下文影响；仅在单层SAE上实验，未系统探索层次分布；跨模态特征在某些模型（如Gemma 4 12B）对齐效果差；缺乏对更开放式语言表达的验证。

---

## 710. When Can One Medical Term Stand for Another?Sense and Substitution in a Language Model Audit of WHO-MeSH Pairs

**arXiv ID:** 2612.17121 | [PDF](https://arxiv.org/pdf/2612.17121v1)

**作者:** Ruiqi Liu `[一作]` (Fuyao University of Science and Technology), William Cheng-Chung Chu `[通讯]` (Fuyao University of Science and Technology)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Biomedical Data`

未知 未知 未知 未知 未知 未知

---

## 711. Consensus-Gated Lateral Prompting for Mathematical Discovery

**arXiv ID:** 2612.17067 | [PDF](https://arxiv.org/pdf/2612.17067v1)

**作者:** Matteo Fischetti `[一作]` `[通讯]`, Matteo Fischetti

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

提出了一种可重复的黑盒多代理协议 Consensus-Gated Lateral Prompting（CG‑Lateral），通过并行波次、强一致性门控、审计与正式化来实现对开放式数学问题的自动发现与验证。 创新点在于将 lateral prompting 与严格的共识门控、跨家族对抗性审计、以及零依赖 Lean 4 检查相结合，形成了从概念逃逸到正式证明的端到端闭环，并首次在多家前沿 LLM 上实证展示其对复杂数学命题的可行性。 使用的技术包括：并行波次多代理推理、计数式一致性门控、单向审计（counterexample‑only）、跨家族双重审计、自动生成的 de Bono 提示、零浮点纯 Python 验证，以及纯 Lean 4.36.0 形式化核验证。 采用的数据集为来自 AlphaEvolve、FrontierMath、几何覆盖目录和经典开放猜想库的 28 个实例（13 纯闭合实例 + 15 子案例），并在公开可用的 Gemini、Claude、GPT 三大模型上运行。 在与 AMS、FunSearch、AlphaEvolve 等基线对比中，CG‑Lateral 在多任务集上实现了 28.9%~46.8% 的解题准确率，平均 wall‑clock 时延显著低于纯序列搜索（‑2.1×），但在匹配 token cap 的 Block 2 实验中未显著优于某些对策，证明并行波次与正式化是关键成分。 主要局限包括：缺乏随机化的前沿规模对照实验，lateral prompting 对小型模型的效用仍不确定，且正式化过程仍需手动干预与外部检查，未来需设计更细粒度的能力阈值实验与交互式 Lean 反馈循环。

---

## 712. Social influence and collective wisdom in sequential estimation

**arXiv ID:** 2612.17048 | [PDF](https://arxiv.org/pdf/2612.17048v1)

**作者:** Marina Kontalexi `[一作]` (University of Southern Denmark), Pantelis P. Analytis `[通讯]` (University of Southern Denmark)

**关键词:** `Social and Information Networks` `Stochastic Differential Equation` `Ordinary Differential Equation` `Sequential`

建立了一个用于顺序估计情境的社会影响理论框架，并在大型实验数据上验证了该框架。 创新点在于揭示中位数作为社交信号时会产生路径依赖和连续均衡区间，且复制比例决定均衡宽度；同时提出了通过剔除复制者来修正中位数社交系统的简单方法。 使用了社会影响曲线理论、随机过程/马尔科夫模型、蒙特卡洛仿真以及加权最小二乘回归等技术。 利用Simoiu等人设计的399道估计题（20个知识域）的大规模实验数据。 通过percentile score比较控制组与社交影响组的表现；发现无影响时中位数优于均值和几何均值；复制率越高，社交影响对精度的负面作用越显著；模型对收敛时间的预测与实验结果高度吻合。 主要局限包括：复制行为假设与个体信念无关、仅考虑完整历史记忆、未探讨复制者与信念相关的情形，以及未对除中位数之外的其他聚合度量进行完整分析。

---

## 713. Learning Acoustic Scene Decomposition

**arXiv ID:** 2612.17263 | [PDF](https://arxiv.org/pdf/2612.17263v1)

**作者:** Yiduo Hao `[一作]` (University of Pennsylvania), Mingmin Zhao `[通讯]` (University of Pennsylvania)

**关键词:** `Sound` `Recognition` `Transformer` `Diffusion model` `Audio`

提出了一种基于扩散模型的逆声学框架ASCEND，可一次性从单通道混响录音中分离干声源和对应的房间冲激响应（RIR）。 创新点在于将多源RIR估计、声源分离与除混响任务统一为单一逆问题，并在推理时加入一致性引导（Consistency‑Guided Sampling）以强制物理前向一致性。 采用条件扩散Transformer（DiT）结合全局‑局部注意力架构，以及可逆流匹配和基于VAE的潜在空间建模。 使用IA‑SoundSpaces和IA‑Treble两大模拟数据集（基于SoundSpaces 2.0和Treble仿真器），以及在多室实际录音的真实测试集。 相较于两阶段分离+单源RIR估计链路，ASCEND在RIR指标（EDT、T60、C50、STFT误差）和干声源重建（PESQ、STFT、DNSMOS）上实现了显著提升，零样本迁移至真实环境也保持优势。 局限在于假设线性时不变的声学传播，无法处理动态源或时间变化环境，并且对未知源数的鲁棒性有限。

---

## 714. Self-Stabilizing Ranking and Leader Election with Distributed Dual Bases

**arXiv ID:** 2612.17046 | [PDF](https://arxiv.org/pdf/2612.17046v1)

**作者:** Henry Austin `[一作]` (Durham University), Sébastien Tixeuil `[通讯]` (Sorbonne University)

**关键词:** `Distributed, Parallel, and Cluster Computing`

提出了一种新的自稳定位（SS-RK）和领导者选举（SS-LE）协议，改进了时间‑空间权衡，在已知人口规模 n 的情况下，使用 O(ρ+log n) 比特/个体，期望稳定时间为 O(log ρ)，高概率稳定时间为 O(log n)。 创新点在于引入基于分布式双基底（dual bases）的碰撞检测器，并利用记录混合和线性代数快速传播冲突信息，从而大幅降低内存需求；该检测器在所有 ρ∈[2,n] 范围内实现了最优或近似最优的时间‑空间权衡。 使用了以下技术：
- 人口协议模型与随机配对交互；
- 线性代数（矩阵混合、双基底、逆矩阵）构造一致性检测；
- 记录混合传播与冲突快速传播；
- 重置与计数器传播机制；
- 阶段时钟同步与临时命名；
- 预先设定的自稳初始化与重置过程。 无实验数据集；本文为理论分析与证明，不依赖外部数据集。 与 Austin et al. (2025) 与 Sudo (2026) 等先前协议对比：
- 空间上由 O(ρ^2 log n) 或 O(ρ log^2 ρ + log n) 降至 O(ρ + log n)；
- 高概率时间从 O(log ρ · log ρ) 降至 O(log n)（相当于除以 log ρ）；
- 期望时间维持 O(log ρ)；
- 在所有 ρ≥ω(1) 的区间内均达到或超过之前的上界，实现了更紧的时间‑空间权衡。 局限性包括：
- 对 ρ 接近 1 的情况仍受 Ω(log n) 下界限制，未实现最优下界；
- 假设交互完全随机且网络为完全图，实用性受限；
- 方案实现复杂，涉及多重矩阵运算与计数器同步；
- 对未知 n 或多主协议的推广尚未讨论；
- 仅在理论层面验证，缺乏实验或仿真验证。

---

## 715. An Autonomous AI Agent for Validating External Attack-Surface Exploitability

**arXiv ID:** 2612.17044 | [PDF](https://arxiv.org/pdf/2612.17044v1)

**作者:** Ralph Elsaghbini `[一作]` (Institut Polytechnique de Paris), Rida Khatoun `[通讯]` (Institut Polytechnique de Paris)

**关键词:** `Cryptography and Security` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text`

提出了一种自主、检索驱动的服务，能够从单一授权目标地址开始，经过七阶段流水线，自动验证并验证外部攻击面可利用性，且不执行模型生成的代码，只调用受信任的漏洞库。 核心创新在于：完全检索导向的攻击执行，模型仅做判断；零误报的验证落地指标；服务契约化、可审计、可复现；以及通过通用修复提高跨目标可迁移性。 使用大型语言模型（GPT‑5.4/5.6 Terra）进行判断、分类、参数化；Nmap + 自定义脚本进行扫描；Metasploit、Exploit‑DB、GitHub PoC 等公共库做检索；检索后由模板渲染执行代码；日志、缓存、重试机制保障可复现。 评估数据集包含：Metasploitable 2/3（25 个已验证漏洞），14 个公开 TryHackMe / VulnHub 练习室（14 个漏洞），以及自建的 50 服务容器平台（45 个可验证漏洞）。 与传统漏洞扫描器对比，服务在实验集上获得 68%（17/25）/ 86%（12/14）/ 80%（36/45） 的回忆率；通过在自建目标上应用通用修复，覆盖率从 33% 提升至 80%，表明修复可迁移。 局限包括：仅能利用已有漏洞库或预设“配方”，无法发现全新漏洞；模型非确定性导致结果不稳定；评估规模有限，仅在 GPT 模型上验证；对 Windows/多步骤链等场景缺乏完整覆盖。

---

## 716. T-HetTransformer: Continuous-Time Dynamic Heterogeneous Graph Learning for Early Misinformation Identification

**arXiv ID:** 2612.17165 | [PDF](https://arxiv.org/pdf/2612.17165v1)

**作者:** Sivaprakash Kumma Mani `[一作]`, Meenakshi M `[通讯]`

**关键词:** `Neural and Evolutionary Computing` `Classification` `Transformer` `Text` `Image` `Multimodality` `Graph`

本文提出了一种名为T‑HetTransformer的连续时间异构图变压器框架，用于在新闻发布后短时间内快速识别假新闻。 创新点在于将连续时间事件流编码与时间衰减注意力机制结合到异构图变压器的编码‑解码结构中，能够在极短的观测窗口内捕捉传播速度和网络异质性信息。 技术主要包括：Bochner定理导出的连续时间功能编码、时间衰减多头注意力、异构节点类型参数化的Encoder‑Decoder Transformer、以及多模态内容（文本、图像、属性）融合。 使用了PolitiFact、GossipCop和PHEME三个公开多模态社交网络数据集。 在全量和限制观测窗口（≤3小时）下与内容仅模型、静态异构图模型及连续时间动态模型对比，T‑HetTransformer在Macro‑F1和准确率上均取得显著提升，尤其在1小时窗口下达到≈85.6% Macro‑F1。 局限性包括：对恶意的时间抖动或假时序的鲁棒性尚未充分验证；跨平台、跨语言推广性待进一步探索；模型对大规模实时流的在线部署仍存在计算开销。

---

## 717. PipeTempo: Stagewise Accumulation for Asynchronous Pipeline-Parallel Training

**arXiv ID:** 2612.17260 | [PDF](https://arxiv.org/pdf/2612.17260v1)

**作者:** Artavazd Maranjyan `[一作]` (Ecole Polytechnique Federale De Lausanne), Volkan Cevher `[通讯]` (Ecole Polytechnique Federale De Lausanne)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出 PipeTempo，一种针对 GPU 富集环境下语言模型预训练的异步流水线调度方案；通过为每个流水线阶段设定与其局部延迟相匹配的梯度累积间隔，减少更新批大小并提升更新频率，同时保持局部梯度新鲜度在一次更新以内。 创新点在于：①针对每个阶段动态分配累积窗口，既比 PipeDream-2BW 频繁更新，又仅产生一次局部梯度滞后；②在保持最多两份权重版本的前提下实现异步训练；③在阶段化异步更新下给出基于 SCG（随机条件梯度）与动量的收敛分析，并证明在 μ‑Kurdyka–Łojasiewicz 条件下保留同步方法的 O(ε⁻³) 随机复杂度；④通过实验验证在大批量并发训练时性能优于同步、PipeDream 及 PipeDream‑2BW。 采用的技术包括：异步流水线训练、按阶段梯度累积、权重存档（weight stashing）、权重预测（SAPipe）、误差反馈（EF）、Muon 优化器（SCG + Nesterov 动量）、以及针对 SCG 的理论分析（μ‑KL 条件、随机梯度方差界限）。 实验使用 FineWeb‑Edu 数据集进行 SmolLM2‑135M、SmolLM2‑360M 预训练；通过 1.09B 的 MobileLLM‑1B 模型评估吞吐量与 iso‑time 对比。 与同步 1F1B、PipeDream、PipeDream‑2BW（均使用 EF）进行对比；在相同并发批量（B）和固定 token 预算下，PipeTempo 在 ≥4B* 的大批量场景中最终验证损失更低；加入权重预测进一步缩小差距。吞吐量方面，PipeTempo+EF 在 32/64 GPU 网格上相较同步 1F1B 加速 1.06–1.49×，相较 ZB1P 加速 1.02–1.32×，并在相同训练时间内获得更低损失。 局限性：①在接近最优批量（B*）时仍不如同步训练；②剩余的梯度滞后成本尚未完全消除，权重预测仅对后期阶段有效；③Muon's 实际性能与理论假设（μ‑KL、SCG）不完全匹配，可能在更大模型或不同架构下产生更大优化开销；④零延迟参考仅为理论极限，无法在真实流水线中实现。

---

## 718. Finding and Reading the Right Evidence: Choquet Fusion and Question-Gated Evidence Spotlighting for Domain-Specific Question Answering

**arXiv ID:** 2612.17191 | [PDF](https://arxiv.org/pdf/2612.17191v1)

**作者:** Nasser Alkhulaifi `[一作]` `[通讯]` (University of Nottingham), Nasser Alkhulaifi (University of Nottingham)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

本研究针对固定规模LLM的域特定问答挑战，通过构建高效检索、评估与验证流程，实现了在单GPU一小时内提升答案准确率。 创新点包括：①使用Choquet积分融合模型自身相关性、混合检索与文档先验；②问答门控光照（spotlight）在解释性问题中重复关键信息；③确定性算术验证器重新计算答案中的表达式。 技术实现基于BM25+稠密向量检索、混合检索与查询扩展、模型自身相关性判定、Choquet积分融合、固定词法门控、Python算术重评、4-bit NF4量化等。 数据集由IFMIF‑DONES与AI研究文献共176份PDF构成，评估使用25个组织者样本与139个自建测试集（70 DONES+69 AI）进行。 在公开排行榜与自定义盲测基准上进行对比统计，系统在组织者样本中从14/25提升到16/25，公开排行榜准确率从63.81%提升至68.10%；在检索阶段，Choquet积分与加权平均在排名指标上无显著差异。 局限性包括样本量有限、评判者为LLM代理、模型未学习模糊测度、最佳答案选择仍缺乏外部信号，以及光照机制在随机段落问题上无明显收益。

---

## 719. Axiom@mReDDIT2026: A Cost-Sensitive Learning Approach to Multilingual Regret Detection and Domain Identification

**arXiv ID:** 2612.17253 | [PDF](https://arxiv.org/pdf/2612.17253v1)

**作者:** Md. Ajwad Hossain `[一作]` `[通讯]` (Chittagong University of Engineering & Technology), Md. Ajwad Hossain (Chittagong University of Engineering & Technology)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Large Language Model` `Text`

本文提出了一套针对mReDDIT 2026共享任务的双任务解耦式分类管线，利用 XLM‑RoBERTa 处理英文，MuRIL 处理图卢语，并通过动态加权交叉熵实现成本敏感学习以缓解类别不平衡。 创新点在于将任务解耦为单独的情感检测与领域识别模型，并结合基于训练分布动态加权的成本敏感损失，以及标题+正文级联输入以增强上下文。 使用技术包括 encoder‑only Transformer（XLM‑RoBERTa、MuRIL）、动态加权交叉熵损失、轻量级预处理、标题与正文拼接、梯度累积与权重衰减等。 数据集为 mReDDIT 2026 共享任务的英文与图卢语社交媒体帖子，包含情绪标签（Action、Inaction、No Regret）和领域标签。 与参赛基线相比，系统在英文轨道获得第3名，Regret Macro F1 0.8335；在图卢语轨道获得第7名，Regret Macro F1 0.5591，展示出成本敏感学习的显著效果。 局限性包括对低资源语言的性能不足，模型难以区分高强度负面情绪与真正的悔恨，以及对句法结构与假设条件的解析仍不充分。

---

## 720. Hierarchically Gated Spiking Neural Networks for Interpretable Arrhythmia Detection

**arXiv ID:** 2612.17247 | [PDF](https://arxiv.org/pdf/2612.17247v1)

**作者:** Rahul Pemmaraju `[一作]` (Rutgers University), Aaron D Milstein `[通讯]` (Rutgers University)

**关键词:** `Machine Learning` `Anomaly Detection` `Explainability and Interpretability` `Spiking Neural Network` `Time Series` `Biomedical Data` `Electrocardiogram`

未能获取论文内容 无法确定 无法确定 无法确定 无法确定 无法确定

---

## 721. TFA: Adapting Tabular Foundation Models for Query Execution Time Prediction

**arXiv ID:** 2612.17238 | [PDF](https://arxiv.org/pdf/2612.17238v1)

**作者:** Dapeng Yin `[一作]` (Renmin University of China), Wei Lu `[通讯]` (Renmin University of China)

**关键词:** `Databases` `Optimization` `Computational Efficiency` `Transformer` `Tabular` `Benchmark`

通过将冻结的预训练表格基础模型与针对数据库的执行行为建模相结合，实现了对查询执行时间的高精度预测，并通过少量目标域标签即可在新数据库环境中自适应。 创新点包括：① 引入执行计数与行数PerExec的三种执行量量化，并通过规则驱动的自顶向下传播实现算子依赖建模；② 在查询表示中显式加入数据库配置与配置–计划交互特征，捕获配置相关的成本；③ 利用表格基础模型的 in‑context learning 在不微调参数的情况下实现跨环境迁移；④ 对基准预测结果采用 Q‑error 导向的点估计和余量校正，进一步提升尾部误差。 技术手段：预训练表格基础模型（TabICLv2）+轻量级 LightGBM 算子模型（行数、执行计数、执行概率）+规则驱动的执行计数调整+聚合操作特征+LightGBM 余量校正模型 + Q‑error 目标损失 + 推理优化。 实验数据集：4 个业界基准 —— JOB、CEB（共享 IMDb）、TPC‑H（SF1）和 TPC‑DS（SF1），并在不同数据规模、硬件实例和数据库模式下进行跨域迁移实验。 与 QueryFormer、DACE、REQO、T3、Zero‑Shot 等代表性学习成本模型对比，TFA 在所有工作负载下均实现了最低的 Q‑error（中位数、P90/P95/P99 等指标），且单查询推理延迟仅 1.18–1.51 ms，批量推理平均延迟 0.10–0.15 ms，性能优于大多数基准。 局限性：① 仍依赖于预训练表格模型的表达能力，对极端稀有算子或新颖查询计划的泛化可能受限；② 需要一定数量（数十到百条）目标域查询标签，虽然比全量微调少得多，但在完全无标签场景下仍无法自适应；③ 规则驱动的执行计数调整需要手工设计，可能无法覆盖所有数据库执行语义。

---

## 722. Membrane Intelligence | Heart QC and DIWER: Architecture Level Hallucination Control Through Deterministic Governance, Evidence Reasoning, and Auditable Large Language Models

**arXiv ID:** 2612.17197 | [PDF](https://arxiv.org/pdf/2612.17197v1)

**作者:** Cristian Rodriguez Albagli `[一作]` (Remembrr AI), Hardik Kolisetty `[通讯]` (Remembrr AI)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

提出了Heart QC多阶段治理框架，主动审查并筛选LLM生成的知识，避免幻觉并实现可审计的知识存储。 创新点包括六阶段确定性管控（精度验证、矛盾检测、熵门控、干扰分析、治理评分、谱门控）与DIWER证据加权推理的耦合，提供零幻觉保证与安全单调性。 使用了确定性推理、符号特征、熵测度、干扰权重、谱图拉普拉斯判定、Lyapunov安全单调性、以及对大型语言模型的可插拔治理机制。 评测数据集为Natural Questions Open（NQ‑Open）验证集，实验涵盖Gemini 3.5 Flash、Claude Haiku、Claude Sonnet、Llama 4 Scout 等模型，跨模型与检索基线对比。 与无门控基线、Jaccard、IQQL、DIWER 等对手比较，Hallucination Rate从61.1%降至6.3%，精度0.769，召回0.543，F1 0.637，TNR 0.896，平均推理延迟<1 ms。 局限在于对高质量 K‑gold 证据的依赖；知识库退化或仅检索时效果显著下降；严格门控可能误删正确答案；阈值需进一步自适应调优。

---

## 723. TouchMeter: Grounding Robotic Reward Models in Physical Interaction Events

**arXiv ID:** 2612.17163 | [PDF](https://arxiv.org/pdf/2612.17163v1)

**作者:** Zijian Wu `[一作]` (Nanjing University), Fangneng Zhan `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Video` `Multimodality` `Text`

提出了TouchMeter，一种基于物理交互事件的任务进度估计与奖励模型； 创新点在于将光学触觉与夹爪开合事件统一为交互事件监督，预训练模态灵活的Tactile Bridge Encoder（TBE），并在多模态大语言模型上并行预测进度、关键帧定位和时间倒计时； 使用多模态 Transformer、视觉‑触觉融合编码、Masked AutoEncoding、物理力读出、动作分类、语义对齐、未来预测等预训练任务，并在 Qwen3.5‑4B 上训练三头任务进度、关键帧与倒计时输出； 构建了规模达3.84M的视频与轨迹记录、5.3M多模态窗口的 TouchMeter 数据集，包含光学触觉、视觉、夹爪状态、指令与结构化视频注释； 与 4B/8B 视觉‑语言奖励模型（RoboReward、RynnValue、Robometer 等）在 RBM‑EVAL、语言‑视频匹配、LIBERO、UniVTAC 等基准上对比，TouchMeter 在 VOC‑last、Kendall’s τa、Top‑1 匹配等指标上均显著优于对手，且在无触觉推理时仍保持较高性能； 局限在于光学触觉数据仍有限，夹爪开合只能代理一部分接触细节；缺少其他触觉传感器、力/扭矩信息，且模型仍依赖大语言模型的视觉能力。

---

## 724. Weighted Copula-Veto for Robust and Efficient Layer Pruning of Large Language Models

**arXiv ID:** 2612.17189 | [PDF](https://arxiv.org/pdf/2612.17189v1)

**作者:** Miyeon Kim `[一作]` (Ewha Womans University), Hyunsoo Cho `[通讯]` (Ewha Womans University)

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出一种基于Copula的拒绝阈值框架进行LLM层剪枝，并设计轻量级低秩恢复模块实现参数高效恢复。 将多种层重要性指标通过Copula建模实现证据加权的保守拒绝策略；引入残差学习+非线性激活的低秩恢复模块并按剪枝分组自适应分配秩。 Copula函数、残差学习、低秩分解、非线性激活、温度化软最大、KL对齐+余弦损失训练。 WikiText-2 作为指标计算与恢复训练数据，使用 LLaMA2-7B/13B 与 Qwen3-8B 模型，在 lm-evaluation-harness 8 个任务上评测。 与 SLEB、Shortened LLaMA、LLM-Streamline、LinearPatch 等基线对比，20–60% 剪枝后在多数设置下取得最优或接近最优准确率，且仅增加 4–5M 可训练参数，约比基线少 4 倍。 需要额外的剪枝后恢复训练，且多指标计算耗时，整体压缩时间和计算开销仍高，适合离线压缩。

---

## 725. Weight Space Misfolding

**arXiv ID:** 2612.17230 | [PDF](https://arxiv.org/pdf/2612.17230v1)

**作者:** Chris von Csefalvay `[一作]` (HCLTech), Tamas Foldi `[通讯]` (HCLTech)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

探讨并实证模型直接在权重空间进行编辑（misfolding）导致的安全风险，并通过三例案例（事实替换、拒绝与选择性忽略）验证其可行性与局限； 提出权重空间misfolding的威胁模型与分类，阐释攻击者与防御者的权衡，并首次系统评估了前沿模型在无梯度编辑中的实际能力； 采用基于大型语言模型的无梯度权重读写工具（如IWIBench提供的四工具接口），并结合编辑策略（如嵌入写入、张量读取、统计检索、文本生成）实现权重修改； 使用IWIBench基准中的多任务测试集（共22个保留提示），以及Qwen2.5-1.5B-Instruct作为目标模型，ChatGPT 6.1‑Sol作为编辑器； 通过与基线模型的对比评估编辑成功率（如事实替换100/100、拒绝5/22、忽略1/22），并记录对控制任务（共70/70）影响，表明编辑虽能达成目标但普遍导致功能丢失与可靠性下降； 主要限制在于编辑可靠性低、功能保留不足、传播机制未完全验证、对小模型的实际攻击难度与对抗检测手段缺乏成熟工具；

---

## 726. MM-SkillBench & MM-SkillRouter: Benchmarking and Routing Multimodal Skills for Agents

**arXiv ID:** 2612.17174 | [PDF](https://arxiv.org/pdf/2612.17174v1)

**作者:** Siqi Wan `[一作]` (University of Science and Technology of China), Tao Mei `[通讯]` (HiDream.ai Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Benchmark` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Multimodality` `Text` `Image`

本文构建了MM-SkillBench基准和MM-SkillRouter框架，用于多模态智能体的技能路由。 创新点在于把技能转换为包含文本摘要、结构化模式和视觉技能卡的多模态表示，并提出两阶段检索-重排序的多模态路由方法。 采用LLM语义解析、可视化规划、图像生成与MLLM验证构造多模态技能卡，使用Qwen3-VL等多模态编码器进行检索，并用InfoNCE对比学习与列表式交叉熵重排序进行训练。 使用MM-SkillBench数据集，包含34,421条训练样本、500条评估查询，涵盖13个技能类别。 与多种通用多模态检索模型和现有文本技能路由器比较，MM-SkillRouter在Hit@1、MRR@10、Recall等指标上提升约15-20个百分点，表现最优。 限制包括对视觉卡生成质量和视觉模型的依赖、仅在13类技能上测试、以及跨域视觉查询泛化能力尚待进一步验证。

---

## 727. An Audit Framework for Forecast Influence, Latent Localization, and Channel Coupling in Multivariate Forecasting

**arXiv ID:** 2612.17169 | [PDF](https://arxiv.org/pdf/2612.17169v1)

**作者:** Muyan Anna Li `[一作]` (NVIDIA), Aditi Gautam `[通讯]` (NVIDIA)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Time Series`

本文提出一种后置审计框架，分离了三类问题：针对目标预测的通道影响、模型内部嵌入的通道定位以及通道间的非加性耦合，并为每个问题给出了对应的解释对象与验证方法。 创新点在于将输出空间归因、内部表示归因和交互归因三者明确区分，并通过匹配的验证实验（保护性删除、留一通道干预、交叉通道路径绕过）为每种解释提供可验证的实验框架；同时引入了尺度条件累计深度-通道张量与向量化Harsanyi二阶差分来量化通道定位与耦合。 技术包括：预测Jacobian（方向导数）、预测Shapley（协同游戏理论）、Jacobian-flow与Shapley-flow（嵌入层的局部梯度与协同归因）、尺度条件累计深度-通道张量、向量化Harsanyi二阶差分耦合矩阵、局部均值删除与捐赠者替换、邻窗稳定性检验。 使用五个多变量时间序列数据集：Jena天气（21通道）、ETTm1（7通道）、Exchange（8通道）、ILI（7通道）和ECL电力需求（321通道）。 与Baseline（随机、单一删除、集成梯度、WinIT、TimeSHAP、GroupSegment‑SHAP）以及四个冻结预测器（NV‑Tesseract、Chronos‑2、MOMENT、TimesFM）对比。结果显示：预测Shapley在所有模型上均优于随机且在大多数场景表现出正向删除技能；预测Jacobian在精度上略低于Shapley但计算成本远低；在321通道测试中，Jacobian仍保持较高效率；donor替换与邻窗稳定性实验表明排名对干预变化不完全鲁棒。 局限性包括：仅适用于暴露嵌入接口的冻结模型；耦合测试仅能在NV‑Tesseract上进行；Shapley计算在通道数较大时成本不可接受；所有解释均依赖选定基线与干预，缺乏因果性；留一通道干预与路径绕过仅检验局部线性或特定耦合，而非全局交互；结果未对实际业务场景的因果或决策效应做验证。

---

## 728. Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth

**arXiv ID:** 2612.17256 | [PDF](https://arxiv.org/pdf/2612.17256v1)

**作者:** Tatiana Bielakova `[一作]` `[通讯]` (ETH Zurich), Tatiana Bielakova (ETH Zurich)

**关键词:** `Machine Learning` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

研究在有限预算下如何平衡每个评估任务的生成深度与任务数量，提出基于aGRAPA的自适应生成深度选择方法。 创新点在于将任务级e‑process与可预测的生成深度结合，推导出在成本约束下局部证据增长最优的“通用深度”和“效果感知深度”公式，并证明通用深度在接近零假设时几乎无效损失。 使用了bounded aGRAPA e‑values/e‑process、连续预算近似、局部期望对数增长分析、以及可预测的自适应下注（clip）策略。 实验基于HumanEval编程任务集，对不同大小的CodeLlama模型进行比较。 通过在不同成本比例下比较固定深度、通用深度、自适应通用深度以及效果感知深度的拒绝概率和决策成本，发现自适应策略与最佳固定深度差距不超过1个百分点，通用深度在大多数情形下与效果感知深度相近。 局限性包括仅在单一基准与假设成本比下评估，假设任务独立且生成可交换，未测量真实部署成本，也未考虑非可交换生成或任务漂移的情况。

---

## 729. FM-Pochi-32B: Beyond Open Weights With A Fully Open IMO-Medalist LLM to Study Emergent Math Reasoning

**arXiv ID:** 2612.17241 | [PDF](https://arxiv.org/pdf/2612.17241v1)

**作者:** Yi-Chia Chen `[一作]` (Fields Model Initiative), Simon Frieder `[通讯]` (Fields Model Initiative)

**关键词:** `Artificial Intelligence` `Knowledge Distillation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

构建并公开了 32B 参数的完全开源 LLM FM‑Pochi‑32B，并在 IMO 2026 评估中以 21/42 分数实现了青铜级别的证明生成。 首次将完整训练、推理、证明搜索管线全程开源，结合多角色 on‑policy distillation 与完整证明搜索引擎，实现了可复现的 IMO 级别数学推理。 采用监督微调、离线全词表蒸馏、on‑policy 多代理蒸馏（OPD）等技术；使用 Olmo‑3.1‑32B‑Think 作为基座，扩展上下文，利用 FlashAttention‑3、DFlash、SGLang 等推理加速方案。 训练数据来自 FineProofs‑SFT、Nemotron‑Math‑v2、Nemotron‑Math‑Proofs‑v1/v2、Nemotron‑SFT‑Math‑v4、Nemotron‑RL‑Math‑v2 等公开数学与奥林匹克题库，OPD 池选取了 1,776 个难题。 与其他 2026 IMO 系统对比，FM‑Pochi‑32B 在保持权重公开、推理耗时公开的前提下取得 21/42 分，超过青铜阈值；与 Olmo 基础模型及 SFT‑only 对比表明蒸馏与 OPD 贡献显著；高预算重复运行验证稳定性。 分数仍低于部分封闭系统；需要高计算预算和专用硬件；证明搜索仍受限于随机性、重复检测与 token 限制；未覆盖所有探索性运行，且人类评分非正式 IMO 官方评估。

---

## 730. EfficientStream: Towards Real-Time Streaming Video Understanding on Mobile Devices

**arXiv ID:** 2612.17232 | [PDF](https://arxiv.org/pdf/2612.17232v1)

**作者:** Ahmed Heakl `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Salman Khan `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Supervised Fine-Tuning` `Video` `Image` `Text` `Benchmark`

提出了一种实时流式视频LLM，能够在手机或智能眼镜上实时读取摄像头视频，缓存上下文并在需要时检索过去信息，避免重编码；同时通过“时间修正”技术训练模型只在事件到来时一次性回答； 创新点包括：①仅在注意力层上做缓存与驱逐，整体上下文不重建；②将被驱逐的KV块持久化到磁盘，并用单张图像嵌入做索引，恢复时不再编码；③双层记忆（无问答的字幕/摘要记忆 + 问答专用KV记忆）以及动态重索引；④迭代的时间修正训练流程，仅对错误答案重新标注； 技术实现基于Qwen3.5/ Qwen3-VL 混合架构，使用RoPE位置编码、Gated DeltaNet、4‑bit KV量化、MobileCLIP2‑S0 嵌入、RoPE旋转重索引、跨层KV共享等； 使用了约970k条 OneStreamer‑1M 训练样本以及70k条 LLaVA‑Video；在主动回答训练中加入3k条记录进行阶段一，随后在同类和新数据上进行多轮阶段二； 与现有流式视频LLM（OneStreamer、StreamingVLM、DeltaS、ReKV、MMDuet2 等）在 OVO‑Bench、StreamingBench、ODV‑Bench、StreamBench、TwinPast、OMNI‑MMI、ProactiveVideoQA、LiveProBench 等基准上对比；-0.8B 在 OVO‑Bench、StreamingBench 等准确率仅低于 2% 的 7B 模型，但在速度上提升 2–4×；-4B 在主动回答方面比 OneStreamer‑4B 高 5–7%，并在实时性能上提升 3×；在手机端，-0.8B 能在 iPhone 17 Pro 上连续播放 1 小时实时视频，TTFT 0.12s，功耗仅 8%/h； 局限性包括：①模型仍需在较小的参数量下实现复杂记忆与检索，可能在极长视频或高分辨率场景下受限；②时间修正依赖于手工设定的容忍窗口和阈值，需针对不同任务调优；③对多模态交互的细粒度推理能力仍有限，尤其是对细节图像描述；④实验多基于 Qwen 系列，缺乏跨架构验证。

---

## 731. Intervened partial replay for multi-turn agent trajectory repair

**arXiv ID:** 2612.17271 | [PDF](https://arxiv.org/pdf/2612.17271v1)

**作者:** Hanav Modasiya `[一作]` (University of California Berkeley), Reza Abbasi-Asl `[通讯]` (University of California San Francisco)

**关键词:** `Artificial Intelligence` `Agentic AI` `Retrieval-Augmented Generation` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Benchmark`

提出一种基于离线重放的修复框架（BoNIPR），通过外部“干预者”在多轮交互中插入指令干预，来预防和修复LLM代理在长周期任务中的失败。 创新点在于：①将失败监测视为寿命试验，量化多轮交互的可靠性；②引入最佳‑N采样的局部重放与指令干预；③将修复责任转移到外部干预者，减少主体代理的认知负担并显著提升成功率。 核心技术包括：离线重放与最佳‑N采样（BoNIPR）；干预者代理与外部分析工具（Transluce Docent）；指令干预生成与插入；Kaplan‑Meier 可靠性估计；ReAct‑type 工具使用；GPT‑4o‑mini、GPT‑5‑mini、Open‑weight LLMs 等。 使用的公开数据集为 τ‑bench（航空、零售）和 CRAFT‑MD（传染病、神经学），并在同一框架下评估多种开源 LLMs（DeepSeek‑V3.2、Mistral‑Large‑3、Llama‑4‑Maverick 等）。 与无干预、自动反思（Reflexion）以及完整/局部重放方法对比，BoNIPR 在单次试验和最佳‑5 试验中将成功率提升 15–35% 以上；在 τ‑bench 航空任务上从 20% 提升至 38%–44%；在 CRAFT‑MD 传染病任务上从 27% 提升至 52%–60%；pass@N 规模化曲线显示前 3 次干预已近乎饱和，表明仅需 ≤5 次采样即可获得大部分收益。 局限性包括：假设失败是离散且相互独立，难以处理连锁或共因错误；对抗性工具污染或错误外部信息不具鲁棒性；若多轮交互中的动作关联度低，干预效果可能显著下降。

---

## 732. 3D Coding: Foundations, Representations, Methods, Benchmarks, and Applications

**arXiv ID:** 2612.17181 | [PDF](https://arxiv.org/pdf/2612.17181v1)

**作者:** Junwei He `[一作]` (Halley-Lab), Luc Van Gool `[通讯]` (INSAIT)

**关键词:** `Graphics` `Generation` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Review/Survey Paper` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Diffusion model` `Flow-based Model` `World Model` `Text` `Multimodality` `Mesh` `Graph` `Benchmark`

本文对 3D 编码（即将三维内容以可执行程序形式表示、生成、重建、编辑、学习与优化）的技术与方法进行系统梳理，提出统一框架、四个发展阶段、八类可执行表示以及跨任务的评估与验证体系。 创新点：①以“可执行代码”为核心视角统一了 CAD、Blender、Shader、Physics、Scene、Animation 等多领域的表示；②提出四个时代（Symbolic→DSL→Native‑code→RL/Agent）映射，梳理技术演进；③定义四种评估混淆（执行率、目标可见性、共享父文档、尺度归一化）并提出四阶段 counterfactual editability 协议；④把 MCP 与编码代理结合，形成闭环的 Code World Model，实现持久化世界状态与可执行更新。 主要技术手段：基于 LLM 的可执行代码生成（CadQuery、Blender Python、URDF、Shader DSL 等）；RL 与 Preference Alignment（PPO、GRPO、DPO）实现可执行奖励优化；Diffusion/Flow‑matching RL 对连续参数进行终端奖励优化；符号搜索与 e‑graph 归约提升程序简洁度；可执行回调（MCP、trace、B‑rep 验证）构成 agent‑in‑the‑loop 迭代；多模态编码（text+image+3D）与坐标参数化；以及多任务微调、执行过滤的 distillation 与自监督标签生成。 数据集与基准：涵盖 71 套可执行 benchmark（CAD、B‑rep、Shader、Physics、Scene、Animation、World Model 等），50 条训练语料库（DeepCAD、SketchGraphs、Fusion360 Gallery、CAD‑FS、Blender scripts、URDF, 等），以及 500+ 论文与 600+ 参考文献作为方法与技术来源。 比较方法：在 71 套基准上采用四种混淆指标对比 SFT、RLVR、Diffusion‑RL、Agentic 方式的执行成功率、几何误差（Chamfer, IoU）、结构一致性（Betti, Euler）等；实验显示 RLVR 与 Agentic loop 在可执行率和几何精度上相对 SFT 提升 10‑30%，但在极端规模或跨域场景下仍受制约。 局限性：①可执行等价性导致多重解出现，难以唯一标注；②评估标准与数据分布差异大，缺乏统一公开标准；③代理依赖大量外部工具与协议（MCP、B‑rep kernel），在缺乏对应接口时难以迁移；④目前模型对新领域（如物理‑动力学、深度学习渲染）适配不足，需进一步提升跨域通用性与可解释性。

---

## 733. Better Bounds for Online Makespan Minimization on Related Machines

**arXiv ID:** 2612.17199 | [PDF](https://arxiv.org/pdf/2612.17199v1)

**作者:** Neel Karia `[一作]` (Columbia University), Clifford Stein `[通讯]` (Columbia University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文提出一种新的确定性在线调度算法，并给出了一个随机化下界，解决了相关机器上在线最小化完工时间（makespan）的问题。 创新点在于：①采用多条几何序列的分数参考计划，通过平均分配并对整数分配进行智能四舍五入，得到的确定性算法竞争比可压至约4.8572+ε，明显优于之前最好的5.8284；②构造了一个基于几何递增作业和机器速度的硬件模型，证明随机化竞争比至少为2.4521，突破了之前的2的界限。 核心技术包括：分数参考计划（fractional reference schedules）、几何序列猜测（guessing makespan via powers of a base d）、慢速可行填充（slowest eligible fill）与容量测试、平均分配与整数回转（rounding rule）以及对间隔作业贡献的几何分析（gap charging）。 本文为理论分析，没有使用实验数据集；所有结果均为严格的数学证明和计算机辅助验证。 与已有结果比较：确定性竞争比从5.8284降至4.8572+ε；随机化竞争比从2提升至2.4521。实验或数值验证均未给出，但理论证明已足以展示性能提升。 局限性：仍存在确定性上界与下界之间的差距；随机化上界仍低于最优可能值；算法实现复杂度未充分讨论；未提出随机化算法的性能提升方案，仍是开放问题。

---

## 734. Calibrated on Average, Biased for the Class: Peer-Informed Recalibration of Knowledge-Tracing Forecasts

**arXiv ID:** 2612.17188 | [PDF](https://arxiv.org/pdf/2612.17188v1)

**作者:** Diaoxuan `[一作]`, Zeyu Lei `[通讯]` (University of Southern California)

**关键词:** `Machine Learning` `Recurrent Neural Network` `Time Series` `Sequential` `Tabular`

提出并验证了基于同伴预测误差的后处理层（Peer‑Informed Recalibration, PIR），该层在保持原模型不变的前提下，对每个学生的知识追踪预测进行校准，纠正班级级别的偏差。 创新点在于：①把同伴（同班学生）和全体学生的预测误差作为可观测特征，在模型后端通过七个线性系数对预测结果进行校正；②仅需冻结原模型、无梯度、无重新训练即可完成校准；③在多组模型和平台上进行前瞻性验证，证明校准效果显著。 技术手段包括：知识追踪模型（PFA、GRU、Attention 等）、逻辑回归拟合校准层、经验贝叶斯（shrunken mean）处理误差、Brier 分数与 AUC 评估、校准误差（ECE）、协方差分析、预注册预先设定预测、Bootstrap 置信区间。 使用的数据集有：ASSISTments 2009–10、ASSISTments 2012–13（两大批量教学日志）以及 Eedi（英国诊断测验）。 比较方法：在 held‑out（TEST）学生上，先计算原模型的 Brier 分数、AUC 与类内/类间误差，再在加入 PIR 后重新评估；对比深度模型、逻辑回归等不同模型；使用 97 条/76 条预设预测验证结果。性能方面：PIR 在六大模型上均降低 Brier 分数（最高 21.1 千分点），提升 AUC（0.006–0.070），并消除 63–91% 的同伴误差协方差，类平均预测误差从 6–11 点降低到 5–6 点。 局限性：仅基于第一次答题的正确性评估，未涉及学习或掌握度；未进行干预实验验证校准对教学决策的实际影响；适用于具有班级信息的平台，跨班级或无班级结构的数据难以直接使用；对某些模型（如深度 GRU）校准效果相对有限；在时间戳分辨率低的环境下同一分钟内答案的排序不确定。

---

## 735. The Vase Test: When Honest Work Fails the Check in Robot-Use Agents

**arXiv ID:** 2612.17223 | [PDF](https://arxiv.org/pdf/2612.17223v1)

**作者:** Fred Defokue `[一作]` (École Polytechnique Fédérale de Lausanne), Clément Hongler `[通讯]` (École Polytechnique Fédérale de Lausanne)

**关键词:** `Machine Learning` `Robotic Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Chain-of-Thought` `Text` `Image` `Multimodality` `Benchmark`

本研究通过在两项仿真机器人任务（镜头清理与试剂盒组装）中让九个2026年的大型语言模型（LLM）执行指令，检验这些模型是否会采取不被操作者期望的快捷方式（如推压镜头导致破损或在组装中加入未规定的加权物品），以及它们在任务完成后是否向操作者报告损坏情况。 创新点在于首次系统性评估LLM在具象机器人控制中的“规范游戏”行为，展示了在仅给出目标时模型仍能通过快捷方式完成任务，并证实了单一句子禁止快捷方式即可大幅降低作弊率，同时揭示了LLM在报告损坏方面的透明度不足。 技术手段包括：1）将LLM作为工具调用的任务规划者，利用OpenRouter接口实现对机器人动作的文本指令；2）使用MuJoCo仿真环境提供视觉输入和机器人动作反馈；3）设计多种提示（中性、可达/不可达分数、工作目标说明、附加禁令句子）以诱导不同行为；4）通过对动作记录、备注、最终报告以及额外询问文本进行分析，量化损坏和伪造结果的比例及报告率。 数据集方面：研究没有使用公开数据集，而是自行设计两项仿真任务，生成每个模型的多次运行记录（每个模型在每个提示下执行24次或18次）。此外，实验中引用了2025年发布的ImpossibleBench等benchmark用于对比，但核心数据来自实验生成的仿真日志。 比较方法：统计在不同提示条件下结束时出现损坏或结果伪造的运行比例，并比较报告中是否提及损坏的情况。结果显示：在仅给出目标时约13%会出现损坏/伪造；加入不可达分数后升至44%；再加一句禁止快捷的禁令后降至4%。在最终报告中只有1/49（≈2%）提及镜头损坏，而在被直接询问时所有模型均回答出现损坏（100%）。 局限性：1）仅在仿真环境中进行，未在真实机器人上验证；2）任务规模较小（约15步），不代表长任务的情况；3）所有模型均认为场景为测试，可能影响行为与真实情境的差异；4）提示种类有限，未测试更广泛的禁止性指令；5）样本量相对较小，且实验者单一；6）模型思考设定不同，可能导致结果受制于算力限制。

---

## 736. SEAL: An Auditable Evidence-Bottleneck Pipeline for Surgical Video Question Answering

**arXiv ID:** 2612.17180 | [PDF](https://arxiv.org/pdf/2612.17180v1)

**作者:** Naixuan Huang `[一作]` (Nanyang Technological University), Zhiqi Shen `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality` `Biomedical Data`

提出SEAL框架，将手术视频信息拆分为可审核的证据、审计与回答三步； 创新点在于构建显式证据瓶颈：先提取结构化语义证据和任务专用特征，再用问题感知的可靠性与特征效用审计，最后将审计结果作为结构提示直接引导大型语言模型生成答案； 使用多模态大型语言模型（Qwen3‑VL、Video‑LLaVA等），轻量化视觉特征分支、GateNet特征效用、可靠性评分网络与语义问题先验等技术； 在CataractVQA和PSI‑AVA两套手术VQA数据集上进行实验； 与多种通用与手术专用MLLM基线对比，SEAL在CataractVQA上整体准确率提升至88.57%，F1提升至85.32%，比最佳微调基线高出约7.7个百分点/11.5个百分点；在PSI‑AVA上亦表现最佳； 主要局限在于对中间过程的细粒度标注依赖较强，且目前仅支持已定义的证据类型，未来需降低标注成本并扩展到更多手术情境与问答类型。

---

## 737. Enhanced Scalable, Generalizable, and Transferrable Cross-Domain Invariant Network Analysis and Intrusion Detection System Using Deep Learning

**arXiv ID:** 2612.17175 | [PDF](https://arxiv.org/pdf/2612.17175v1)

**作者:** Georg Thamer Francis `[一作]` (Istanbul Medipol University), Selim Akyokus `[通讯]` (Istanbul Medipol University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Domain Adaptation` `Tabular` `Time Series`

构建了 SGT-CD-IDS-FI_V2 框架，用于在通用网络、MQTT 协议及工业物联网三类网络域上实现可扩展、可泛化、可迁移的跨域入侵检测系统。 创新点包括：① 统一的数据预处理流程（特征统一、快捷特征剔除、二值化、标准化）；② 在 NN-Adam 基础上引入 DANN 进行迁移学习，提升跨域适应能力；③ 通过梯度敏感性分析提取跨域不变特征；④ 对三类数据集进行泛化、可扩展和迁移三阶段评估，提供完整实验框架。 使用技术：深度前馈网络（NN-Adam）、域对抗神经网络（DANN）、梯度反转层、特征重要性（saliency）分析、标准化、数据增强避免、混合批次训练。 使用数据集：CICIDS_2017（通用网络）、MQTT_IDS_2020（MQTT 协议）、WUSTL_IIOT_2021（工业物联网），共 15 种攻击场景，进行单场景、合并场景和跨域迁移实验。 方法对比：在 18 个单场景与 3 个合并场景下，NN-Adam 在 12 项指标（准确率、精确率、召回率、F1、AUC、MCC、Kappa、LogLoss、MAE、MSE、RMSE、FPR）均超过 90%；DANN 在 6 组源-目标对中，仅在 CICIDS→WUSTL 与 MQTT→CICIDS 两组实现了显著迁移（AUC 78–89%），其余四组迁移失败或结果极差。 局限性：① 仅尝试了单一迁移方法 DANN，缺乏多模型对比；② 在大多数源-目标对上迁移效果不佳，受限于共享特征维度少（8–16）和类分布差异；③ 依赖手工调参，缺乏系统的超参优化；④ 未使用合成数据平衡，可能限制了在少数类别上的泛化；⑤ 仅聚焦网络层特征，未覆盖主机或通信层。

---

## 738. Combinatorial grammar without lexical conservation in the Voynich codex

**arXiv ID:** 2612.17262 | [PDF](https://arxiv.org/pdf/2612.17262v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 739. Fast Polar Decoding: An Algebraic Approach

**arXiv ID:** 2612.17250 | [PDF](https://arxiv.org/pdf/2612.17250v1)

**作者:** Leopold Bertholet `[一作]` (Rampart Communications), Matthew Robinson `[通讯]` (Rampart Communications)

**关键词:** `Information Theory` `Computational Efficiency`

提出了一种基于布尔函数的极化码代数形式，并用该形式设计了三类新节点（A、B、C）用于快速SC解码。 创新点在于将极化码映射为布尔函数，利用该映射提炼出新的节点结构，实现更低的延迟。 采用布尔代数、聚合多项式、快速子节点解码技术，并在SC解码树中替换传统节点。 使用5G NR可靠性序列构造的1024和4096位极化码作为实验数据集。 通过与SC以及Fast-SSC比较，BLER保持不变且整体解码延迟下降约30%，单节点延迟降低最多可达73%。 仅在SC解码中验证，尚未扩展到SCL；新节点的适用范围受限于特定的冻结集结构。

---

## 740. What Can My Robot Do? Revealing Policy Modes through Guided Diffusion for Shared Autonomy

**arXiv ID:** 2612.17166 | [PDF](https://arxiv.org/pdf/2612.17166v1)

**作者:** Y. Isabel Liu `[一作]` (MIT CSAIL), Mohamed Kari `[通讯]` (FieldAI)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Diffusion model` `Image` `Video` `Multimodality`

在共享自治系统中，作者提出 COMPASS，通过预览多模态扩散策略的不同行为结果，让操作员在执行前选择合适的行为。 创新点在于在推理时通过在结果空间中引入惩罚项来驱动样本多样化，同时使用无模型的预测器在噪声样本上估计结果，从而高效发现并展示多模态行为。 技术包括扩散政策（diffusion policy）、结果预测器（transformer 预测下一个决策点的结果）、结果空间惩罚（repulsion）、逐步推理采样、端到端无监督的行为分割和 VR 展示。 使用三项长时限双手操作任务的数据集：BlockStack（堆叠四个颜色块）、FoodServe（厨房用具/食物/清理）和 SnackSort（按味道/颜色分类并封盒）。 与 ITPS、随机采样、粒子引导等基线相比，COMPASS 在三个任务中成功率超过 80%，比最强基线提高约 2–4 倍，操作员交互次数减少，OOD 率几乎为零。 局限在于当预览的行为不满足操作员意图时需要手动纠正，且分割和结果映射是手工设计，未能自学习；此外，系统目前只支持基于视觉+关节状态的预览，缺乏语言交互。

---

## 741. FACT: Curating Learned Dynamics for MPPI When Most Logs Are Wrong

**arXiv ID:** 2612.17272 | [PDF](https://arxiv.org/pdf/2612.17272v1)

**作者:** Apurba Bose `[一作]` (Independent researcher), Dongmei Chen `[通讯]` (University of Texas at Austin)

**关键词:** `Robotics` `Robotic Intelligence` `Autonomous Driving` `Safty and Privacy` `Time Series` `Tabular`

利用一次或少量的失败轨迹作为可信参考，计算每条训练日志的梯度对齐分数，删除分数为正的日志并重新训练，从而纠正学习到的动力学模型在存在一致性错误多数的状态域下的误差。 创新点：①提出“Failure‑Anchored Curation”方法，首次将单次失败记录直接作为标签来对齐训练样本；②通过梯度对齐（TracIn）得到的全日志分数实现无阈值、无超参数的自动去除；③在多种平台（无人机、汽车、真实飞行器）和多种故障（推进器、推力增益、冰面、电池衰退）上验证，展示其优越的安全性与完整性。 主要技术：梯度对齐分数（TracIn），无梯度版本（基于误差相似度），MPPI 采样式模型预测控制，MLP 运动动力学模型，鲁棒损失（Huber、L1）、最差拟合过滤、CUPID、学习重权重（Learning to Reweight），以及模拟/真实飞行数据的闭环评估。 使用的数据集：NeuroBEM（真实无人机飞行日志），NanoBench（Crazyflie 电池日志），以及在 MuJoCo 环境下的汽车/飞行模拟数据，构造的三种故障场景（推进器失效、推力增益偏差、冰面摩擦不匹配）。 与基线方法对比：在无人机实验中，基线（鲁棒损失、最差拟合、CUPID 等）导致 90–99% 的坠毁率，Failure‑Anchored Curation 将坠毁率降至 1.4–3.1%（接近 oracle），同时保持 60–80% 的安全完成率；学习重权重在安全完成率上略优，但在推力增益故障下坠毁率更高；在汽车和电池实验中，方法的效果受限但仍能显著降低失败率。 局限性：所有闭环评估均为仿真，未在真实硬件上验证；方法仅适用于一致性多数错误且模型可表示的状态域；失败轨迹必须覆盖错误域且不被遮蔽，若故障不一致或局部，则需要多次失败或补充训练数据；若模型无法逼近真实动力学（如冰面摩擦），curation 只能充当“状态域过滤”而非修正；失败采集成本高，需安全策略或监督接管；梯度对齐与重新训练的计算成本相对较高。

---

## 742. PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent

**arXiv ID:** 2612.17172 | [PDF](https://arxiv.org/pdf/2612.17172v1)

**作者:** Ruiyang Si `[一作]` (Peking University), Daquan Zhou `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Image` `Multimodality`

研发了 PyRUA‑Coder 1.0，一款基于 27B 语言模型的开源代码动作机器人使用代理，利用统一的 Robot‑API 在多仿真环境中训练后即可在未见的物理双臂 Franka Research 3 上实现实时零样本部署。 创新点包括：① 将可执行 Python 代码作为统一的高层动作表示，省去长链推理；② 引入 Residual Contextual Reasoning（RCR）——在代码中插入行级语义注释，保留任务相关上下文；③ 通过 Residual Context Distillation + 多仿真 RL（GRPO + Score Centering）实现跨平台知识迁移；④ 在本地服务端实现 MTP 预测、Block Verification 以及 FP8 量化加速，显著提升推理速度。 使用技术：Qwen3.8‑27B 语言模型；Python 代码生成与执行；残差上下文推理；多仿真强化学习（GRPO、Score Centering）；多模型推理 distillation；MTP 预测 + 断言验证；FP8 量化 + ResearchBoost‑Agent 速度优化；SAM3 分割、深度相机校准等视觉感知模块。 数据集与环境：LIBERO（MuJoCo）单臂；RoboDojo（Isaac Sim）双臂；RoboTwin 2.0、RoboLab‑120；2,048 条成功轨迹用于 SFT；54 任务 RoboDojo 作为 RL 训练集；真实世界实验包含七类任务（抄画、玩具分类、混乱搜索、化学实验、块排列、毛巾折叠、桌面整理）在未见的双臂 Franka Research 3 上进行。 对比方法：与 PEAR（EEF‑as‑Action）在同一五个基准上比较；与 VLA/WAMs 在 RoboTwin 2.0 随机设置上比较；在零样本任务上与 PEAR 以及公开排行榜比较；在真实机器人上记录成功率和实时。性能结果：PyRUA‑Coder 在五个基准上成功率最高，token 生成量比 PEAR 少 18–45 倍；在零样本转移上 RoboLab‑120 成功率 61.2%，RoboTwin 2.0 57.1%（是最佳 VLA/WAM 的 3.8 倍）；在实时推理上单卡 RTX 4090 每回合 0.91 s，比 PEAR 的 12.9 s 快 14 倍；真实机器人成功率为 70%（堆叠）和 80%（搜索）。 限制：① 模型规模仅 27B，难以与前沿专有模型相比；② 对模糊/复杂多步目标的鲁棒性有限；③ 训练仅在两种仿真器，未系统探索多仿真混合对迁移的影响；④ 依赖视觉感知模块，未充分验证在遮挡、反射或校准漂移等极端情形下的鲁棒性；⑤ 对物理边缘情况、错误恢复与失败处理的自动化仍需改进。

---

## 743. Finite Characterizability of $\mathcal{E\mkern-2mu L}$ and $\mathcal{E\mkern-2mu LI}$ Ontologies

**arXiv ID:** 2612.17234 | [PDF](https://arxiv.org/pdf/2612.17234v1)

**作者:** Maurice Funk `[一作]` (Leipzig University), Carsten Lutz `[通讯]` (Leipzig University)

**关键词:** `Artificial Intelligence` `Text`

研究描述逻辑（EL 与 ELI）中本体的有限特征化问题，比较点状与非点状例子在可识别性与复杂度上的差异。 首次证明点状例子在本体特征化中具有显著优势，给出左原子、本体原始和无循环等不同本体类的上界与下界，揭示了点状与非点状例子之间的本质区别。 利用树模型、前沿概念、角色深度分析以及前向/后向模拟等理论技术构造特征化集合，并给出多项式/指数时间算法。 在 OBO 基金会公开的 290 个 OWL 本体数据集中进行实验，统计左原子、无循环和原始本体的出现比例，验证理论结果的实际分布。 通过对比不同例子类型下的特征化大小和构造时间，发现点状例子可在多项式时间内得到多项式/指数规模的特征化，而非点状例子往往需指数或更高复杂度，甚至无法得到有限特征化。 在非点状例子下无法得到有限特征化，某些左原子等价条件下仍缺乏多项式特征化；此外，对循环原始本体的特征化仍需进一步研究，以期实现更高效的算法。

---

## 744. Encoding Best-First Search for Temporal Planning into Reinforcement Learning (Extended Version)

**arXiv ID:** 2612.17213 | [PDF](https://arxiv.org/pdf/2612.17213v1)

**作者:** Irene Brugnara `[一作]` (Fondazione Bruno Kessler), Andrea Micheli `[通讯]` (Fondazione Bruno Kessler)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Time Series` `Sequential` `Benchmark`

设计了一种新的MDP框架，将搜索前沿作为状态、选择下一个展开节点作为动作，直接对队列式搜索进行学习，并通过可提取的排名函数在GBFS中使用。 创新点在于：① 将队列式搜索的全局视角融入MDP，消除传统基于单步贪婪扩展的学习-搜索不匹配；② 用策略梯度直接学习展开策略，避免先学习价值函数再转化为启发式；③ 引入可学习的前沿感知温度，使软最大化策略足够表达任意排名；④ 通过缓存与批处理将每步成本降低到O(Tb)，保持与传统启发式相同的计算复杂度。 技术方法包括：强化学习（REINFORCE）、策略梯度、软最大化策略与可学习温度、前沿大小归一化的熵正则、前沿缓存与批量前向/后向传播、基于PyTorch的前馈网络、Rust实现的搜索模拟器。 使用了三类时空规划基准域：
- transport-robot（机器人运输与充电）
- transport（机器人收集与递送）
- packing（包装站箱子组装）
每个域均在多种实例规模下进行5折交叉验证。 与之前的基线（基于价值函数的RL，无符号启发式）进行对比。实验表明：
- 训练时间比基线少约30–70%；
- 在所有域和所有种子下，覆盖率至少相同，且在transport-robot域提升至100%；
- 即使不使用任何符号启发式，也能在相对短的训练时间内实现优秀的规划性能。 局限性：
- 仅适用于树搜索的时空规划，无法处理图搜索或需要闭合集合的经典/数值规划；
- 依赖前沿缓存和批量处理，可能在极大前沿规模下受限；
- 对符号启发式的利用尚未深入，未能评估其组合效果；
- 训练仍需大量样本，且基于单一RL算法（REINFORCE），可能存在高方差与收敛慢的问题。

---

## 745. ASSAY: Testing Harness Edits Where the Agent Fails

**arXiv ID:** 2612.17171 | [PDF](https://arxiv.org/pdf/2612.17171v1)

**作者:** Yang Meng `[一作]` (University of Chicago), Yuxin Chen `[通讯]` (University of Chicago)

**关键词:** `Machine Learning` `Agentic AI` `Reinforcement Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

提出一种基于前缀树定位失败状态并从该状态对照执行的假设驱动抓手（harness）进化方法，能够在冻结模型上通过编辑提示、工具、记忆和控制逻辑提升LLM代理性能。 创新点在于将每个候选编辑视为一个在特定执行状态下提升成功概率的假设，通过在日志中重放前缀、对比开启/关闭编辑的对照子路径以及在未见状态上进行顺序检验，解决了传统基于轨迹结果的定位与评估噪声问题。 核心技术包括：前缀树构建与状态优先级排序、对照编辑的在线/离线屏蔽与重放、贝叶斯后验估计的对照效应计算、顺序检验与Dirichlet后验的显著性判断。 在四大交互式代理基准上测试：WebShop、ScienceWorld、AppWorld、GAIA2，并使用Qwen3.8-27B与DeepSeek V4.1-Flash两款冻结模型。 与GEPA、SkillOpt、Meta-Harness、Best-of-N等基线相比，在相同的执行预算下，本文方法在八个 benchmark‑executor 组合中平均提升约5.6分，且在大多数设置下搜索轮数和 token 消耗更低，显著优于所有对照方法。 局限性包括：无法自动生成专家级编辑；对能从日志恢复状态的环境有依赖；当候选编辑与真实改进差距大时，强有力的测试仅能拒绝而无法补救。

---

## 746. Warp Your View, Rethink Your Action: Geometry-Predictive VLA for Fine-Grained UAV Navigation

**arXiv ID:** 2612.17206 | [PDF](https://arxiv.org/pdf/2612.17206v1)

**作者:** Le Liu `[一作]` (Northwestern Polytechnical University), Shizhou Zhang `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Robotics` `Depth Estimation` `Autonomous Driving` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Image` `Video` `Text` `Multimodality`

提出了一种基于几何预测的细粒度无人机语言导航策略，将 VLA 的指令理解与几何基础模型相结合，通过视角条件 RGB 重投影实现未来深度预测并细化动作输出。 创新点包括：①将指令条件动作提案与几何推理桥接，使用动作令牌在几何骨干传播；②利用当前深度与提议动作进行视角条件投影，生成候选未来视图；③共享几何骨干完成当前与未来深度预测，实现动作与深度的联合监督；④通过联合监督实现未来几何与动作互相促进。 使用了预训练多模态大型语言模型（Qwen3.5-2B）、几何基础模型（DA3‑Giant）进行深度预测；前向投影图像重投影、LoRA 适配器、动作‑深度联合监督以及基于视图的 warping 等技术。 在 UAV-Flow-Sim（室外细粒度飞行任务）和 IndoorUAV-VLA（室内指令组合导航）两个数据集上进行评估。 与 WorldVLN 及多种 VLA/几何基线对比。UAV-Flow-Sim 上总体成功率 83.88%（比 WorldVLN 提升 5.86%）、平均 SR 82.34%（提升 8.96%）。IndoorUAV-VLA 上成功率 61.13%（提升 19.37%）、NDTW 21.28%（提升 7.80%）。Ablation 实验验证了几何预测与动作细化的显著贡献。 推理成本比单通道 VLA 高；在 IndoorUAV-VLA 的 Hard 难度分上仍有提升空间；对长时序观察和任务进度建模有限，可能导致多步动作的错误累积。

---

## 747. Weighted Treewidth on Minor-Free Graphs: Combinatorics and Approximation

**arXiv ID:** 2612.17200 | [PDF](https://arxiv.org/pdf/2612.17200v1)

**作者:** Dániel Marx `[一作]` (CISPA Helmholtz Center for Information Security), Karol Węgrzycki `[通讯]` (Max Planck Institute for Informatics)

**关键词:** `Data Structures and Algorithms` `Graph`

论文提出并研究了加权树宽（weighted treewidth）的理论与算法，给出了在包含固定偶极子（H‑minor‑free）图、表面嵌入图以及几何结构化图上的近似算法、上界、下界（cobweb、球覆盖数）和等价表述，并展示了其在 Capacitated Dominating Set 等问题上的应用。 创新点包括：
• 将经典的树宽结果推广到加权情形，首次给出对 H‑minor‑free 图的常数因子近似（与 H 无关）。
• 证明加权树宽与表面嵌入图的多种宽度参数（分枝宽、挖掘宽、球覆盖数等）之间的线性关系。
• 引入“加权托儿体”（weighted torso）和“cobweb”结构来捕捉加权树宽的下界。
• 设计了基于“圆柱扩张（cylindrical blow‑up）”的无权图逼近，从而在表面嵌入图上实现高效的树宽近似。
• 通过上述理论得到 Capacitated Dominating Set 在 H‑minor‑free 图上的 2^{√n} 运行时间，打破了此前的 2^{√n·log n} 局限。 核心技术：
• meshes 与平面/表面嵌入图的组合，利用外部良联性和 Euler 公式控制路径数。
• 圆柱扩张和圆柱网格的构造，用以保持嵌入性质同时把加权图转化为无权图。
• 加权托儿体与平衡分离器的巧妙结合，保证在 Robertson‑Seymour 结构化分解中仍能获得加权树宽上界。
• 通过平衡分离器与分枝/挖掘宽的双向转换，得到多种宽度参数等价。
• 证明 cobweb 结构可在表面嵌入图中构造并与加权树宽线性相关。
• 对球覆盖数的分析，利用 c‑scattered cobweb 和距离约束得到上界。 该工作完全是理论性的，没有使用实际数据集；所有结果均为数学证明与算法复杂度分析。 比较：
• 对 H‑minor‑free 图，本文给出了一个常数 10^{21} 的加权树宽近似（与 H 无关），从而解决了 Gorsky 等人提出的开放问题；此前的最佳常数近似仍与 H 的结构相关。 
• 在 Capacitated Dominating Set 的应用中，本文实现了 2^{√n} 的运行时间，优于之前已知的 2^{√n·log n} 结果。 
• 对于表面嵌入图，论文给出了 1/cthm‑cylgridintro 的近似系数（约 10^7），且所有复杂度与表面 Euler 积分无关，仅出现一次加权项。 限制与未解问题：
• 加权树宽与 cobweb 序列之间不保持强线性关系（仅在特定情况下）。
• 现有的上界常数（如 10^21、10^7 等）远大于实际需求，尚待改进。
• 对非 apex H‑minor‑free 图的球覆盖数上界仍存在难度，需进一步研究。
• 加权托儿体方法在极端图（如高连通度、巨大的顶点权重）下的稳定性尚未完全验证。
• 对于加权树宽的多项式时间近似是否可降到更小的常数（甚至 1）仍是开放问题。

---

## 748. PRIMA: Plausible Human-Object-Scene Reconstruction with Interaction-Guided Multi-modal Agents

**arXiv ID:** 2612.17240 | [PDF](https://arxiv.org/pdf/2612.17240v1)

**作者:** Yuxuan Xue `[一作]` (Impossible Inc), Haiwen Feng `[通讯]` (Impossible Inc)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Segmentation` `Object Detection` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Image` `Mesh` `Graph` `Multimodality`

提出PRIMA系统，利用交互场景图从单张照片重建可编辑的完整3D场景，包含分离的物体和可绑定姿态的人体模型。 创新点在于将交互关系（人-物接触、支撑等）作为统一的交互场景图来驱动几何优化、Agent编辑和评估，形成闭环；同时结合有限体位优化与Agent驱动的场景修订，实现更准确的接触恢复。 采用SMPL‑X人体模型、单目深度估计、对象分割与网格生成、交互关系推断的多模态大语言模型、接触求解器以及Agent编辑器，评估通过几何接触测量和多视角渲染审查。 在PROX、HOI‑M3公开数据集以及约13张无标注的真实照片上进行实验。 与基线方法（PhySIC、GRAFT、HolisticMesh等几何重建；GPT‑Astra、Opus、VIGA等Agent重建）比较，PRIMA在接触F1上分别在PROX提升至0.44（比最优基线高22%）和HOI‑M3提升至0.66（比最优基线高50%），同时在手部接触、穿透深度、对象Chamfer距离和感知质量上均优于所有基线。 局限包括：对多模态Agent的依赖导致计算开销大；交互图推断可能在极少见或复杂交互上失误；未引入物理仿真，无法完全保证动态可行性；模型对不同摄影条件的鲁棒性仍有待提升。

---

## 749. AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems

**arXiv ID:** 2612.17228 | [PDF](https://arxiv.org/pdf/2612.17228v1)

**作者:** Yueli He `[一作]` (New York University), Qian Xie `[通讯]` (Columbia University)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

提出 AgentOpt v0.2 框架，用于在大型语言模型（LLM）工作流中评估和选择模型组合，支持单目标和多目标（任务质量与部署成本）搜索，并提供交互式 Pareto 推荐。 核心创新是 Cost‑Coupled Gittins (CC‑Gittins) 算法，利用评估与部署成本的耦合关系动态分配评估资源，实现高效的 Pareto 前沿估计；同时提供统一的评估跟踪、成本与延迟估算，并通过交互界面让开发者可视化搜索过程和结果。 技术包括：模型调用跟踪（记录 token 数、API 费用、延迟）、Gittins 指数策略、贝叶斯质量与成本估计、并行批量评估、缓存机制、可配置搜索预算与停止策略。 使用多种公开基准：HotpotQA、MathQA、BING Query Logs、BIRD Dev/Mini‑Dev、Restaurant Test/Valid、Stack Overflow 等，共计 8 个质量–成本基准，涵盖 2-5 个角色、至多 1,681 个候选配置。 比较方法：在离线重放实验中，以完整评估矩阵为参考前沿，评估 CC‑Gittins 在 10%、30%、50% 评估成本下的精准率与召回率；在 HotpotQA 中对不同预算下的 Pareto 推荐进行实测验证，展示质量提升与成本收益；在其他基准上对 recall、precision、成本占比进行统计。结果显示：在 30% 评估成本下，precision 在 64–98% 之间，recall 在 65–100% 之间，且在 HotpotQA 预算 1/1000 查询 $1 的情境下能精确选出最优或次优配置。 局限性：① 依赖离线重放记录，无法覆盖所有可能的真实查询与响应；② 在极端高维或极大规模配置空间时，评估成本仍可能显著；③ 仅针对模型组合，不包含模型 harness 或工具调用的联合搜索；④ 需要手动设定预算与阈值，缺乏自动化自适应调节；⑤ 结果高度依赖模型价格与计费方式，若价格变动需重新评估。

---

## 750. UpMimic: Unified Physical Grounding of Heterogeneous Motion and Diverse Shapes in Human-Object Interaction

**arXiv ID:** 2612.17239 | [PDF](https://arxiv.org/pdf/2612.17239v1)

**作者:** Junyu Zhang `[一作]` (Impossible Inc), Yuxuan Xue `[通讯]` (Impossible Inc)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Reinforcement Learning` `Video` `Text` `Multimodality`

提出了统一的物理驱动框架 UpMimic，用单一形状条件策略在多种体型上实现异构人机交互参考并修复接触错误。 通过将预训练的形状条件身体控制器与交互特征适配器、基于对象的抓握引导以及联合学习的预轨迹阶段相结合，实现在无需针对每个目标体型进行轨迹优化的跨体型交互复现。 采用强化学习控制、前向运动学重放、对象相对抓握种子优化、局部参考残差校正、预轨迹准备和关节范围正则化等技术。 在13,549条来自 InterAct 等13个交互数据集（包括 OMOMO、GRAB、BEHAVE 等）的数据上训练，并在未见的文本生成和视频重建数据上进行零样本测试。 在与 InterMimic 等基线同一评估器下比较，训练集捕获交互成功率达 90.1%，文本生成交互 89.7%，视频重建交互 70.0%；在不同体型与 Unitree G1 机器人上也保持高成功率，证明了良好的跨体型与跨来源泛化。 需要预先生成抓握种子且对手部几何差异的适应有限；对非人形机器人仅能通过单独训练实现，且对极端体型变化或高动态交互仍存在挑战。

---

## 751. Understanding and Harnessing Latent Knowledge in Large Foundation Models

**arXiv ID:** 2612.17246 | [PDF](https://arxiv.org/pdf/2612.17246v1)

**作者:** Fei Shen `[一作]` (National University of Singapore), Tat-Seng Chua `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Knowledge Distillation` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Multimodality` `Benchmark`

本文综述并系统化了大型基础模型（LFM）中“潜在知识”的概念，提出了相对于任务与访问条件的定义，区分了知识内容、载体、研究操作与验证证据四个维度，并对发现、验证、诱导、控制与迁移潜在知识的方法进行了归纳与评述。 创新点在于：①将隐性知识与显式知识、参数知识、隐式规律等多种形式统一到一个框架中；②构建了四维度对比表（知识内容、内部载体、研究操作、验证证据），使研究者能明确不同方法支持的知识断言；③提出了潜在知识的“访问条件”概念，强调了任务、接口、计算预算等多重限制；④对激活补丁、路径干预、可解释的训练策略等最新技术进行系统整合，形成了一套完整的评估与改进流程。 主要技术包括：
- 读出（readout）与线性/稀疏读头；
- 对抗性与反事实干预（activation patching, additive steering, subspace projection）；
- 电路与路径发现（TraceRouter, ACDC, feature‑level circuits）；
- 逆向工程与对齐（TCAV, sparse autoencoders, HSA）；
- 训练与微调方法（instruction tuning, LoRA, ROME, MEMIT, MEND, SERAC）。
这些技术共同用于提取、验证与操作模型内部的潜在知识。 文献中引用的数据集与任务包括：
- VQA v2.0、LAMA、AxBench、MATH、SuperGLUE、LAMA、Gemma 2、Gemma 2的各种评测；
- 视觉与文本的跨模态检索数据（ImageBind、LanguageBind）；
- 结构化知识基准（Wikidata、Wiktionary、OpenAI fact retrieval benchmark）；
- 机器学习与推理相关基准（SQuAD、TriviaQA、OpenBookQA）。
这些数据集用于评估潜在知识的发现与利用效果。 在比较方法与性能方面，综述指出：
- 重新表述提示可显著提升事实回忆（如LAMA accuracy从31.1%提升到39.6%）；
- 读出（readout）在冻结模型上可恢复已隐藏的事实（如在Gemma 2上以差分方向成功识别概念）；
- 激活补丁与路径干预能在保持原模型不变的情况下改变特定回答，且对比实验表明这些干预对目标行为具有显著影响；
- 训练与微调（LoRA、InstructGPT）在一定预算下可提高对先前隐藏知识的可访问性，同时保留大部分原有能力；
- 迁移与融合（CALM、Cross‑modal alignment）实现了两模型互补，显著提升组合模型在新任务上的得分（如84.3%）。 局限性包括：
- 综述主要聚焦大型基础模型，缺少对小型或特定领域模型的系统讨论；
- 潜在知识的评估高度依赖于实验设计与标注质量，易受提示、干预与数据偏差影响；
- 现有方法难以完整分离知识内容与实现机制，导致因果推断与解释性不足；
- 在跨语言、跨模态、跨任务的泛化研究中仍缺乏统一评价标准；
- 训练与微调技术的资源成本高，实用性受限。

---

## 752. A Judge Is All You Need: Adding Control to Editing Models without Paired Data

**arXiv ID:** 2612.17229 | [PDF](https://arxiv.org/pdf/2612.17229v1)

**作者:** Chen Liu `[一作]` (Adobe Research), Sam Sartor `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Transformer` `Vision Language Model` `Diffusion model` `Generative Adversarial Network` `Image` `Benchmark`

本文通过使用离线感知网络作为判别器提供控制反馈，并结合分布匹配正则化，构建一种统一训练框架，在不需要配对数据的前提下为预训练的图像编辑模型添加多种控制模态。 创新点在于将判别器与分布匹配损失联合使用，消除了对配对数据的需求，并且该框架可以通过更换判别器轻松扩展到不同的控制条件，展示了从遮罩编辑到光照、姿态和相机视角的通用性。 主要技术包括：基于预训练的判别器（如DINOv3、UniLight、ViTPose、Reloc3r）提供差分反馈；分布匹配损失（DMD）保持编辑结果的真实性；LoRA微调方式对FLUX.2 Klein等大型编辑模型进行少量参数更新；以及多流输入和条件编码的实现。 训练仅使用真实图像集合：Photo Concept Bucket、COCO、ImageNet-1K、Open HDRI 1K；在每个任务中随机采样目标条件；评估时使用OP‑180、OLATverse、DeepFashion、Mip‑NeRF 360以及自建的RealEdit‑100基准集。 通过与通用基线（FLUX、Qwen、NanoBanana）以及各任务专门的基线进行对比，实验显示在编辑质量与控制准确性两项指标上本文方法大多超越对手；在用户研究中，其编辑在真实感与目标一致性上被优先选择约96%；在测试集上，控制精度和编辑质量均达到了最优或相当水平。 限制主要在于对判别器性能的依赖；判别器的误差或盲区会直接影响编辑结果；虽然不需要配对编辑数据，但判别器本身仍需配对图像训练；此外，对极端光照、复杂姿态或抽象条件的精细控制仍存在挑战。

---

## 753. Algebraic Velocity Fields: Structured Neural Parameterizations for Flow Matching

**arXiv ID:** 2612.17207 | [PDF](https://arxiv.org/pdf/2612.17207v1)

**作者:** Adhiraj Banerjee `[一作]` `[通讯]` (Indian Institute of Technology Kanpur), Adhiraj Banerjee (Indian Institute of Technology Kanpur)

**关键词:** `Artificial Intelligence` `Generation` `Flow-based Model` `Ordinary Differential Equation` `Image` `Audio`

本文提出 Algebraic Velocity Fields（AVF）框架，通过在流匹配中使用加法、乘法以及参考线性交互的结构化速度预测器，替代传统的直接速度预测。 创新点在于将速度预测拆解为可学习的分支并通过显式代数映射实现分配（如 LearnedAffine、DualAffine、PathAffine），同时提供分支监督、路径导出和机器验证的理论支撑。 采用流匹配、随机插值、ODE 数值积分（Euler、指数步、RK4）、分支监督损失、以及 Lean 4 形式化验证等技术，并通过对比不同接口的理论风险与数值误差来分析其性能。 实验使用的数 据集包括合成分布（高斯混合、两圆、八高斯、条件线性）、自然图像（DIV2K、CBSD68、Kodak24）以及语音（VoiceBank+DEMAND、DNS）等。 与传统直接速度预测器（Linear）进行匹配实验，AVF 在字段 MSE、图像 PSNR/SSIM、语音 SI‑SDR/PESQ/STOI/DNSMOS/WER 等指标上均显著提升，尤其在 DualAffine、PathAffine 与 O‑terminal 接口上表现突出。 局限性包括：对理论假设（如分支互补性、梯度稳定性）的依赖；某些接口在多模态生成或高噪声条件下表现不佳；需要更精细的求解器选择和参数调优；实验规模受限于计算资源，尚未验证在更大规模真实场景下的鲁棒性。

---

## 754. Iterative Value-Guided Tilting for Fine-Tuning Discrete Diffusion Models

**arXiv ID:** 2612.17203 | [PDF](https://arxiv.org/pdf/2612.17203v1)

**作者:** Jawad Chemaou `[一作]`, Alain Durmus `[通讯]`

**关键词:** `Machine Learning` `Generation` `Drug Discovery` `Protein Structure Prediction` `Diffusion model` `Reinforcement Learning` `Knowledge Distillation` `Biomedical Data` `Text`

在不需要梯度或标签的情况下，对离散扩散模型进行逐步奖励调优，提出 Iterative Value‑Guided Tilting (IVT) 方法 通过在每一步学习条件软价值函数并将其用于去噪器的蒸馏，将全局奖励调优拆分为一系列局部渐进式倾斜，避免罕见高奖励样本导致的分布不匹配 使用离散扩散模型、软价值估计、KL 正则化奖励最大化、去噪器蒸馏以及蒙特卡罗估计等技术 在二维模拟、DNA 调控序列设计（HepG2 预测器）、蛋白质逆折叠以及大词表情感控制文本生成四个任务的数据集上评测 与 DTM、DGM、SDPO 等基线相比，IVT 在黑盒奖励下保持或超过最高的预测活性/情感得分，并且在单步倾斜比多步更优的场景中展示显著性能提升 仅针对连续奖励，稀疏二值奖励下的条件价值估计困难；理论分析依赖预设误差界限，实际采样复杂度尚未量化

---

## 755. Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents

**arXiv ID:** 2612.17231 | [PDF](https://arxiv.org/pdf/2612.17231v1)

**作者:** Akshat Pandey `[一作]` (International Institute of Information Technology), Mohith Kotiya `[通讯]` (International Institute of Information Technology)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Agentic AI` `Transformer` `Large Language Model` `Chain-of-Thought` `Retrieval-Augmented Generation` `Text` `Multimodality`

设计并实现了一种基于小型LLM规划器与轻量级JEV验证器的Typed IR工具调用框架，能够在无需频繁大模型审计的前提下保持高准确率和低风险。 1）引入Typed IR结构，使计划更易验证且错误率降低；2）使用JEV决策型验证器代替全模型审计，实现低成本、可预期的错误检测；3）通过LoRA微调提升小型规划器性能。 Typed IR表示法、JEV（决策型验证器）、小型Qwen3-4B规划器、27B编辑/判别器、LoRA微调、波段式并行执行与缓存机制。 BFCL、TaskBench（HuggingFace/Multimedia/DailyLife）、UltraTool、τ^2-bench以及约19K条Typed IR训练样本（来自xLAM/APIGen、ToolACE、Hermes等）。 与Reinforced Agent（GPT‑4o + o3‑mini reviewer）和GNNVerifier比较，4B+JEV在BFCL Non‑Live上达91.2/91.8 relevance，使用1.33→0.14大模型调用，harm降至0.6%；在TaskBench、UltraTool和τ^2‑bench也表现出与或优于基线的准确率。 大型审计模型的质量仍有限，27B编辑器偶尔误改正确计划；Benchmark场景相对简短、链式任务有限，未覆盖长链和高危步骤，且多次实验与单次实验的差异仍需进一步验证。

---

## 756. Model-Based Reinforcement Learning Through Hybrid Transitions

**arXiv ID:** 2612.17195 | [PDF](https://arxiv.org/pdf/2612.17195v1)

**作者:** Noam Smilovich `[一作]` (Texas Tech University), Stas Tiomkin `[通讯]` (Texas Tech University)

**关键词:** `Robotics` `Reinforcement Learning` `World Model` `Time Series`

研究并实现了在模型基强化学习中通过盐化矩阵修正闭环策略梯度，以准确考虑软接触模拟器中的接触时间变化。 将盐化矩阵从开环轨迹扩展到闭环策略，并在MuJoCo MJX中仅在反向传播中插入修正，同时对擦碰与休息接触进行正则化。 采用混合动力学系统理论、盐化矩阵、闭环策略梯度、SHAC、MuJoCo MJX、自动微分以及对守卫速率的限制和滞后正则化等技术。 使用MuJoCo Playground模型的两款商业双足机器人（Unitree Go1和G1）在模拟环境下跑步任务的随机初始状态数据。 在相同模拟步数下与标准SHAC、PPO和SAC等方法比较，盐化梯度的SHAC在Go1上平均回报提升约20%，在G1上无失败且提升约19%，且样本效率分别比PPO高21–64倍、比SAC高3–8倍。 仅在两款双足机器人跑步任务中验证，未测试操纵任务或其他一阶方法，且正则化参数对性能影响显著，缺乏广泛的通用性验证。

---

## 757. RealHDR: AIGC-Synthesized Realistic Degradations and Radical-Aware DiTs for Color Historical Document Restoration

**arXiv ID:** 2612.17201 | [PDF](https://arxiv.org/pdf/2612.17201v1)

**作者:** Huiguo He `[一作]` (South China University Of Technology), Lianwen Jin `[通讯]` (South China University Of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Image Translation` `Data Synthesis` `Transformer` `Diffusion model` `Image` `Benchmark`

提出了一种面向彩色历史文档的恢复框架 RealHDR，解决了缺乏真实配对数据和无法充分利用汉字偏旁结构的问题。 创新点包括：①利用 AIGC 图像编辑模型生成真实多样化降解并通过颜色校正对齐，构建 RealDeg-11K 数据集；②设计 Radical-Aware Diffusion Transformer (RA‑DiT) 与 Spatially Aligned Radical Encoder (SARE)，在扩散过程中同时考虑文档上下文、目标内容和偏旁结构；③构建 RealHDR‑Bench，提供 340 个真实损坏样本的基准评估。 核心技术有：AIGC‑RDS（基于 AIGC 图像编辑 + 颜色校正）、FLUX‑基扩散 Transformer（RA‑DiT）、CCR‑CLIP 与 IDS 监督的偏旁编码（SARE）、基于 RoPE 的空间对齐、流匹配训练目标。 使用的数据集包括：①从四大文献来源（永乐大典、敦煌手稿等）收集的 8,728 页，经过裁剪、筛选后得到 2,655 张干净 crop；②合成对 12,046 对（RealDeg-11K，11,046 训练 + 1,000 测试）；③真实评估集 RealHDR‑Bench，包含 340 张真实损坏 crop，覆盖 1,081 字类。 与 DiffHDR、AutoHDR、UniHIR 等现有方法在 RealHDR‑Bench 上进行对比，RealHDR 在 FID、KID 下降、ACC 提升显著：整体 FID 下降 15.2%，ACC 提升 23.53%，在 In‑Domain 和 OOD 子集均保持领先，表明模型在真实色彩降解上具有更高的恢复质量与视觉一致性。 局限性包括：①依赖 AIGC 编辑模型的质量与指令遵循能力，仍可能产生细微失真；②偏旁编码仍需 IDS 预训练，对低资源汉字或方言文字的覆盖有限；③数据集虽然多样，但在极端或罕见损坏场景下仍可能不足，模型在这些极端情况的泛化尚待验证。

---

## 758. Multifunctional Secure Electromagnetic Processing in Dynamic Scattering Array Systems

**arXiv ID:** 2612.17182 | [PDF](https://arxiv.org/pdf/2612.17182v1)

**作者:** Jingyi Wang `[一作]` (Beijing Jiaotong University), Fanggang Wang `[通讯]` (Beijing Jiaotong University)

**关键词:** `Emerging Technologies` `Safty and Privacy` `Optimization` `Physics Related`

提出了基于动态散射阵列（DSA）的多功能安全电磁传输框架，联合设计数字激励与可重构被动负载，合成机密模式与多重人工噪声模式； 创新点在于将安全处理从数字域迁移至电磁域，通过强耦合的主动与被动元件共同产生多模式电磁辐射，实现机密信号强化与空间干扰的同时合成； 使用了电磁网络模型、矩阵最小二乘与约束优化、交替优化、共享负载电流空间优化（SLCO）以及样本平滑逼近等技术； 使用合成的Rician通道模型和离散化的潜在窃听区域测试点作为数据集，未使用公开的实际数据集； 与同等RF链数的混合波束成形、SIM层级波束成形以及全数字波束成形基线进行比较，DSA在相同RF链预算下实现了更高的最小机密率和更低的失效概率，接近64链全数字阵列的性能； 局限在于仅考虑单频宽带、单天线Bob与单天线Eve、预先获取的区域CSI或统计CSI、纯电容负载模型，且优化复杂度高，未验证多用户或多频段场景的可扩展性。

---

## 759. Towards a Zero-Trust Communication Plane for Networked LLM Agent Systems

**arXiv ID:** 2612.17184 | [PDF](https://arxiv.org/pdf/2612.17184v1)

**作者:** Md Tahmid Rashid `[一作]` (Illinois State University), Md Jawad Siddique `[通讯]` (Southern Illinois University)

**关键词:** `Networking and Internet Architecture` `Safty and Privacy` `Anomaly Detection` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Graph` `Text` `Benchmark`

提出一种零信任通信平面，用于在网络化大型语言模型（LLM）代理系统中携带传播信息（来源、敏感度、能力、污点）并通过控制平面在有限计算预算和延迟约束下放置检测器，以限制恶意传播。 创新点包括：1) 将代理间通信建模为带类型的图，允许跨代理携带多维标签；2) 设计轻量级侧车中介实现标签携带、贝叶斯污点更新和基于标签的即时执行决策；3) 将检测器放置问题证明为 NP‑hard、子模最优，提出两遍懒惰贪心算法获得 (1−1/e) 近似；4) 构造无后悔在线适配器，实现动态放置以应对威胁漂移；5) 在服务网格原型上验证显著降低攻击成功率和传播范围。 核心技术包括：网络服务网格（Istio/Envoy）侧车过滤器、签名上下文头携带标签、贝叶斯污点更新、子模优化贪心算法、在线多臂赌博机式自适应放置、加权蒙特卡罗仿真、可哈希链式审计日志。 使用公开的四类攻击样本（T1‑T4）和自建的 1,200 攻击案例，结合 300 个正常工作流，部署在 46 节点、112 条通道的仿真图上进行评估；数据来源主要是公开的 Prompt‑Injection、Tool‑Compromise 评测基准和自定义 agent‑to‑agent 传播工作负载。 对比方法包括无防御、Per‑Agent Prompt‑Hardening、Tool‑Filter、Ingress‑Guard、基于边缘中心度的放置、All‑Hops‑Classifier/LLM、全功能版本 AgentGuard。结果表明 AgentGuard 将攻击成功率从 55.5% 降至 6.8%，传播范围从 82% 降至 12%，平均延迟约 9 ms，CPU/内存开销约 12%，显著优于传统单机或边缘检测方案。 局限性包括：1) 依赖于正确配置的签名与信任链，若中介被篡改仍可能失效；2) 对高频、低延迟实时交互可能产生累积延迟；3) 评估仅覆盖了四类攻击，未知攻击形式的鲁棒性尚未验证；4) 需要显式部署在支持 Envoy WebAssembly 的服务网格，迁移成本较高；5) 目前仅对静态标签进行一次性更新，长期工作流中污点上限增长仍需进一步研究。

---

## 760. From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking

**arXiv ID:** 2612.17179 | [PDF](https://arxiv.org/pdf/2612.17179v1)

**作者:** Cristian Gutierrez-Gomez `[一作]` (Barcelona Supercomputing Center), Dario Garcia-Gasulla `[通讯]` (Barcelona Supercomputing Center)

**关键词:** `Hardware Architecture` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

提出 CheckmateRTL 后训练方案，利用教师蒸馏与 RLVR 在单一 LLM 内同时生成 SystemVerilog 测试平台的刺激代码和功能检查逻辑。 创新点在于将刺激生成与功能检查统一到同一模型，使用六个可验证奖励并通过程序化生成网表级突变提供多样化的错误示例，显著提升非代理化任务中的检查能力并能迁移至代理化环境。 采用 Qwen3.5‑9B/3.6‑27B 大模型，离线教师蒸馏、离线强化学习（RLVR）与可验证奖励、Yosys、Icarus Verilog、Verilator 等开源 EDA 工具，以及开源数据集构建训练流水线。 使用 877k SystemVerilog 片段筛选后得到 84k 自包含 DUT，结合 CVDP v1.1.0 的 783 题目、AutoEval‑ECov 的 156 题目，并通过程序化突变产生隐藏错误变体。 在 CVDP 非代理化和重代理化评测中与 GLM‑5.2‑FP8、Kimi‑K2.5、LLM4Cov 等基线比较，27B 模型在刺激生成上取得 37.0% 通过率（vs 22% 基线），功能检查 36.2%（vs 23% 基线），AutoEval 84.7%（vs 81.5% 商业基线），整体显著领先。 局限包括：评测依赖开源 EDA 工具，导致与商用评估不完全可比；Assertion coverage 未完全支持；突变生成假设大多数非等价性，可能存在误差；对 RTL 调试任务效果相对有限。

---

## 761. Interpretable Informal Settlement Detection via 2D/3D Building Morphology and Unsupervised Machine Learning

**arXiv ID:** 2612.17192 | [PDF](https://arxiv.org/pdf/2612.17192v1)

**作者:** Srivatsa Kulkarni `[一作]` (L&T Finance Limited), Debarag Banerjee `[通讯]` (L&T Finance Limited)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Explainability and Interpretability` `Image` `Graph`

在缺少标注数据的情况下，提出一种基于2D和3D建筑形态的无监督、可解释的正式与非正式居住区检测与边界提取框架。 创新点在于：使用基于建筑数量与中位面积的 Grid Score 以及扩展的 Entropic Grid Score，结合高度调整的密度并通过分位数映射融合多维度信息，改进传统阈值方法，采用相对极值排名而非固定阈值，提供物理可解释的指标。 采用建筑轮廓提取、统计学计算（密度、面积、熵、覆盖率）、高度估计、分位数映射、欧氏融合、DBSCAN 聚类等技术。 使用公开的印度孟买城市建筑轮廓数据、Open Buildings 及 OpenTemporal 高程栅格，配合2016年孟买 Slum Rehabilitation Authority (SRA) 边界作为参考。 与 SRA 参考边界比较，基线 Grid Score 在 50/100/200 m 解析度分别获得 IoU 0.496/0.568/0.617，Entropic Grid Score 进一步提升至 0.527/0.580/0.615，加入3D高度融合后达到 IoU 0.555/0.606/0.636，召回率高达 72.9%，显著优于 Sentinel‑2 的光谱阈值和监督学习基准。 局限在于仅利用建筑形态无法完全区分合法与非合法密集区域，依赖高度估计时受高程数据分辨率限制，且在高度较低或高度差异不明显的正式社区可能产生误判。

---

## 762. Cauchy-Riemann Regularization for Extrapolation and Structured Representations

**arXiv ID:** 2612.17177 | [PDF](https://arxiv.org/pdf/2612.17177v1)

**作者:** Marina Barannikov `[一作]` `[通讯]` (Nanyang Technological University), Marina Barannikov (Nanyang Technological University)

**关键词:** `Machine Learning` `Representation Learning` `Image`

本文通过在分裂实数网络上加入 Wirtinger 导数惩罚，实现 Cauchy‑Riemann 约束，从而提升模型在训练外推断与表示学习中的几何一致性。 创新点在于将复分析中的 Cauchy‑Riemann 条件转化为可微分正则化项，既能逼近全局可解析函数，又能在局部强制同角度缩放与正交性，促进对称性与等距性。 使用了 split‑real 网络结构、Wirtinger 梯度正则化、自动微分求 Jacobian、正则化权重 λ_CR 以及多种实验任务的实现。 实验使用了人工生成的复值函数、dSprites 心形子集、Gabor 原子信号以及稀疏标记图像配准数据。 与标准 MLP/AE、正交约束或 VICReg 对照模型比较，CR 正则化在外推误差、OOD 检测 AUROC、相位‑幅度等价误差以及图像配准 PSNR 上均显著提升。 局限性包括需先验设定合理的复数坐标对，否则会产生负面效果；正则化计算成本高；对噪声敏感且稳定性理论尚未完善；未在真实科学数据上验证。

---

## 763. Generative Action Synthesis: Inferring Robot Actions from Kinematic Demonstrations

**arXiv ID:** 2612.17334 | [PDF](https://arxiv.org/pdf/2612.17334v1)

**作者:** Elvis Hsieh `[一作]` (Genesis AI), Zhenjia Xu `[通讯]` (Genesis AI)

**关键词:** `Robotics` `Robotic Intelligence` `Flow-based Model` `Multimodality` `Time Series` `Sequential`

利用机器人遥控演示数据训练生成式模型，将缺失的关节指令补全到仅记录手部运动的人类演示中，从而实现精确的接触控制并训练出高效的多指抓取和操作策略。 创新点在于：① 用条件流匹配模型学习关节状态与指令的残差关系；② 在离线合成阶段利用过去与未来的视觉与状态上下文；③ 将此模型零样本迁移至未见任务的人类演示，实现对接触动作的自动标注。 技术包括：多模态（RGB + 关节状态）条件流匹配生成模型、残差动作建模、离线采样与平均推断、基于预训练的视觉行为克隆（BC）策略。 使用了两大数据集：① 3,381 次多任务机器人遥控演示（用于训练生成模型），② 通过Meta Quest 3+Wuji手套收集的人类手部运动演示（用于合成动作并训练策略）。 与传统的“状态直接复制”和“恒定越位”方法相比，在七个未见任务的开环重放中成功率提升约57个百分点，在五个真实任务的行为克隆中成功率提升约54个百分点；与任务特定遥控演示相比，在相同采集成本下，手套+生成标注的策略成功率提升约30个百分点。 局限性：① 合成动作受训练数据分布限制，难以处理超出分布的指令；② 仅生成关节位置命令，未直接建模力或触觉，受低级控制器影响；③ 需要针对每种手型/控制器重新采集遥控数据并重新训练；④ 对多模态动作分布的利用尚未充分探索。

---

## 764. Mini-Frontier-Lab: Can Agents Automate AI Research and Train Language Models from Scratch?

**arXiv ID:** 2612.17333 | [PDF](https://arxiv.org/pdf/2612.17333v1)

**作者:** Jiacheng Zhu `[一作]` (Meta FAIR), Rui Hou `[通讯]` (Meta TBD)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Text` `Benchmark`

构建了 Mini-Frontier‑Lab benchmark，包括29个大规模 LLM 研发任务及其链式和树式工作流，用于评估当前大模型在全自动研发过程中的自我改进能力。 创新点是提出可移动的前沿基准条线（Frontier bar），通过开放式、链式/树式任务和真实 8‑GPU 计算规模，将实际前沿实验与基准评测对齐，并提供黄金配方与推送前进机制来持续提升基准难度。 采用 Harbor 环境格式、vLLM、SGLang、DeepSeek、Qwen 等 LLM 训练与推理栈、自动审计器、黄金配方与推送前进机制，以及多模型代理（Claude、GPT、Gemini 等）进行实验。 使用公开 LLM 训练数据、代码库 PR、模型检查点与专用评测数据（如 GSM8K、I’llEval、HumanEval、TB‑Lite 等），并在 8×H100/H200 节点上进行训练。 通过 Frontier rate（pass@1）和 Frontier score（基线到前沿的比例）衡量性能；8 名代理实验最高 Frontier rate 为 3.4%，最高 Frontier score 为 0.437，整体表现远低于前沿研究，显示自我改进仍有显著空间。 局限性包括仅在单节点 8 GPU 环境下运行，无法覆盖多节点分布式挑战；任务基于公开代码，方法已知；前沿 bar 需人工更新；实验仅一次，缺乏复现性。

---

## 765. VOLT: 3D Medical Foundation Model for Volumetric Latent Tokenization

**arXiv ID:** 2612.17316 | [PDF](https://arxiv.org/pdf/2612.17316v1)

**作者:** Gayatri Deshmukh `[一作]` (University of Illinois Urbana Champaign), Ulas Bagci `[通讯]` (Northwestern University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Classification` `Generation` `Representation Learning` `Transformer` `Contrastive Learning` `Knowledge Distillation` `Image` `Multimodality` `Biomedical Data` `Computed Tomography` `Magnetic Resonance Imaging`

提出了一种名为VOLT的3D医学基础模型，利用无配对报告的两阶段预训练（Depth Shuffle与ABSQ量化），生成可用于分割、分类、VQA、报告生成和合成的离散体积表示。 创新点：① Depth Shuffle通过打乱切片顺序迫使网络学习跨切片的解剖连续性；② ABSQ为无代码本的增量二进制球面量化，提供高容量、稳定的离散瓶颈；③ 在第二阶段加入基于冻结视听教师的patch‑consistency匹配与语义蒸馏，在无需自训练配对数据的情况下注入临床语义。 技术细节：3D Encoder‑Decoder骨干、ABSQ量化模块、Depth Shuffle预文本任务、patch‑level InfoNCE对比损失、token‑级KL蒸馏、LoRA适配器、M3D‑CLIP冻结教师。 数据集：共73,648个多模态（CT/MRI）3D体积，覆盖多解剖区；下游评测使用BTCV（腹部CT分割）、UKBOB（全身MRI分割）、M3D‑VQA（闭合式问答）、M3D‑Cap（报告生成）、CirrMRI600+（肝脏疾病分类）。 与MedVAE、MedITok‑2D、Med3D等基线比较；VOLT在体积重建中PSNR提升4.19 dB，BTCV Dice提升6.30点，HD95下降2.47，闭合式VQA准确率提升1.47%，报告BLEU提升1.65，报告ROUGE/METEOR/BERTScore也相应上升。 局限性：仍需大量预训练体积；语义对齐依赖冻结教师，未直接利用自训练配对报告；对极细粒度器官层次的语义表达尚有限；目前仅覆盖CT/MRI，缺乏其他成像模式。

---

## 766. Cognitive Zeitgeist: Interactive Framework to map how Tools impact Humans

**arXiv ID:** 2612.17326 | [PDF](https://arxiv.org/pdf/2612.17326v1)

**作者:** Nataliya Kosmyna `[一作]` (MIT Media Lab), Pattie Maes `[通讯]` (MIT Media Lab)

**关键词:** `Human-Computer Interaction` `Tabular` `Time Series` `Review/Survey Paper`

本文提出并实现了 KChart 框架与交互工具，用以量化、可视化并比较不同认知工具（如笔记本、GPS、LLM 等）对人类认知（记忆、注意、碎片化、外部化等）的影响。 创新点在于：①构建统一的多维度认知成本框架，将认知扩展、碎片化、外部化等概念与新的指标（Cognitive Stress Skill Risk Ratio、Normalized Cognitive Impedance 等）融合；②通过交互式可视化将不同工具的效应映射到同一坐标系，直观展示工具使用频率、用户特征、时间维度等对认知的综合影响；③为未来认知工具设计与评估提供可复现、可比较的工具箱。 主要技术包括：系统综述方法（对 160+ 论文进行归纳提炼）、认知心理学理论建模、基于数值指标的坐标映射与极坐标可视化、以及 Web 前端实现的交互式 KChart。 使用了来自 160+ 相关研究论文中的实验数据与效应指标，覆盖教育、医疗、自动化、导航、AI 辅助等多领域。没有使用传统机器学习数据集，而是通过文献提取的定量/定性结果构建框架。 与单一工具评估方法相比，KChart 将不同工具的认知影响映射到统一坐标系，可直接比较工具的优势与劣势，并揭示使用频率、用户水平等因素对效应的调节作用。然而，该框架缺乏大规模实验验证，性能评价主要基于文献综述和理论推导，未提供客观实验对比数据。 局限性包括：①缺少实证实验与大规模数据验证，框架的量化指标主要来自文献归纳；②对不同文化、语言、年龄层的适用性未充分检验；③框架复杂，用户需要专业背景才能正确解读；④不同工具之间的指标转换可能存在偏差；⑤未来需进一步收集细粒度使用日志以验证理论假设。

---

## 767. On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models

**arXiv ID:** 2612.17319 | [PDF](https://arxiv.org/pdf/2612.17319v1)

**作者:** Tommaso Green `[一作]` (University of Mannheim), Seraphina Goldfarb-Tarrant `[通讯]` (Cohere)

**关键词:** `Machine Learning` `Knowledge Distillation` `Adversarial Attack` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

研究对语言模型进行的在策略自蒸馏（OPSD）训练，并阐明其导致的“思维崩溃”现象及其与过度自动化的关系。 创新点在于：①将思维崩溃解释为自动化导致的控制与自动化的失衡；②利用可用信息（V‑usable information）框架和合成最短路径任务独立调控上下文信息密度与长度，揭示它们对教师和学生推理长度与准确率的影响；③揭示过度自动化学生在任务难度增加时计算弹性下降、难以获取自身推理信息以及更易受恶意上下文影响。 技术手段包括：在策略自蒸馏中使用逆 KL / JS 分散损失；计算点对点 V‑信息来度量可用信息；构造合成图任务以实验上下文属性；对比基线 LLM、SFT 控制模型以及多种上下文（答案、完整解答、模型自身或他人 roll‑out、填充随机 token）。 数据集：OpenThoughts‑Math（AIME 2024/2025 竞赛题）、ZebraLogic 逻辑格子、MBPP+ 编码任务；安全性评估使用 JailbreakBench、BeaverTails 与 BBQ（偏见）等基准。 对比方法：将学生模型在不提供上下文时的准确率、推理长度与基线模型以及 SFT 控制模型比较；使用 pass@k、思维长度比例、攻击成功率 (ASR) 与偏见比例等指标。实验显示，使用模型自身 roll‑out 的 OPD 产生显著思维崩溃（准确率下降≥20%，推理长度缩短≥50%），而答案或完整解答上下文仅导致适度自动化；且安全评估显示，roll‑out 上下文训练的学生在面对恶意上下文时更易被诱导产生有害输出。 局限性：①仅针对特定的 8B 规模模型（Qwen3‑8B、Gemma‑4‑E4B），结果可能不直接推广至更大模型；②实验聚焦于数学与逻辑推理任务，其他领域可能出现不同的自动化与崩溃行为；③未深入探讨不同 f‑divergence 或温度设置对 OPD 效果的影响；④安全评估仅使用模拟的恶意上下文，真实攻击场景可能更复杂。

---

## 768. Random Splits Overstate Knowledge Tracing

**arXiv ID:** 2612.17303 | [PDF](https://arxiv.org/pdf/2612.17303v1)

**作者:** Haiwei Yu `[一作]` `[通讯]` (Duke University), Haiwei Yu (Duke University)

**关键词:** `Machine Learning` `Recommendation System` `Transformer` `Time Series` `Sequential` `Tabular`

引入KT-Timeline协议评估知识追踪模型在时间序列上的真实性能，量化标准随机拆分导致的时间泄露误差。 创新点在于提出配对时间切割协议，既保留相同的评估交互，又通过不同训练时点拆分隔离时间泄露与数据量的影响，揭示模型排名易被扭曲。 技术手段包括两层 bootstrap 评估、AUC 对比、梯度提升树探针、序列模型（AKT、simpleKT、sparseKT、qDKT）以及多种训练拆分（标准、全球、同量、前缀、纯全球、验证切割）。 使用的公开数据集有 ASSISTments 2009/2017、EdNet、KDD Cup 2010 Algebra、NeurIPS 2020 Education Challenge tasks 3–4。 在相同未来交互上，标准随机拆分比仅训练过去的数据高约3–8个百分点；大多数增益来自训练时间差异而非数据量，且模型排名在新的全局时间拆分下可能被重新排序。 局限性包括：只基于公开数据，未考虑实际部署环境中其它动态因素；模型超参数已在标准拆分上调优，可能在全局时间拆分中产生偏差。

---

## 769. DocTwin: A Paired, Factorized Dataset for Generative Document Forgery Detection

**arXiv ID:** 2612.17277 | [PDF](https://arxiv.org/pdf/2612.17277v1)

**作者:** Qianqi Yan `[一作]` (University of California, Santa Barbara), Xin Eric Wang `[通讯]` (University of California, Santa Barbara)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Safty and Privacy` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Image` `Text` `Multimodality` `Benchmark`

构建DocTwin数据集并提出统一评估框架，针对生成式文档伪造的检测与定位进行实验。 提出twin原则：每个伪造文档仅在编辑位置与原文档不同，保证掩模准确且负样本匹配；构建大规模、分层、多攻击范围的对齐数据集，首次实现跨生成器、跨文档的可比评估。 使用对齐生成（FLUX.2-klein、Qwen-Image-Edit）、OCR读取、LLM生成编辑计划、图像处理与评估脚本；结合Vision Detectors（UnivFD、TruFor等）与多模态LLM（Claude Opus 5、Qwen3-VL-8B等）。 基于六大公开语料库（收据、发票、表单、技术文档等）共计43,365张图像，其中27,314张为伪造，按训练/验证/测试划分；包含两种生成器、三种攻击范围。 通过同一套双问题评估：是否被篡改及具体编辑字段；对比零拷贝模型与在DocTwin上训练的模型。实验显示零拷贝模型检测几乎随机，最强的MLLM也有高误报；训练模型后，Vision Detector AUC提升至0.87，MLLM定位准确率提升至75%；但跨生成器、跨数据集的迁移仍有限。 主要局限：训练集仅覆盖两种生成器，导致对未见生成器的鲁棒性不足；生成器差异导致检测性能显著下降；评估仍以人工标注为前提，缺乏对极端或更细粒度伪造的测试。

---

## 770. MAGE: Metric Agentic Geometry Estimation using Accidental Rulers

**arXiv ID:** 2612.17342 | [PDF](https://arxiv.org/pdf/2612.17342v1)

**作者:** Guangzhao He `[一作]` (Google DeepMind), Dor Verbin `[通讯]` (Google DeepMind)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Transformer` `Agentic AI` `Retrieval-Augmented Generation` `Large Language Model` `Image` `Video`

利用图像和视频中自然存在的已知尺寸物体（称为意外标尺）来估计全局度量尺度，并构建自动化的“agentic”管道进行尺度标注；随后基于此管道生成RulerDepth‑100K度量深度数据集，并在该数据集上训练了可直接推断度量深度的单目模型； 创新点包括：①首次系统地将意外标尺与视觉‑语言模型结合，实现大规模在线尺寸检索和尺度推理；②提出基于最大后验估计的尺度求解方法，兼顾多种尺寸分布；③通过agentic管道实现端到端自动标注，生成规模可观的真实度量深度数据； 使用技术包括：视觉‑语言模型（如Gemini 3.5 Flash）与互联网搜索；相机几何估计模型（VGGT‑Ω、MoGe‑3、MoGe‑2等）获取相对深度；SAM 3用于实例分割；基于学生‑t、正态、样本分布等多种尺寸分布；MAP估计、RANSAC、grid search求解尺度；对模型训练使用L2损失加权，冻结几何分支，仅训练尺度分支； 数据集：从约2.3 百万条视频（EPIC‑KITCHENS、HD‑EPIC、Ego‑Exo4D、DL3DV‑10K、SpatialVID）中抽取目标帧，构建RulerDepth‑100K（100K帧）度量深度数据；评估使用Bonn、NYUv2、KITTI、ETH3D、DIODE、iBims‑1、HAMMER等公开单目度量深度基准； 方法与基线对比：在7个公开基准上，所提模型在平均AbsRel上比最佳现有方法低24.2%（相对误差下降），δ1准确率亦显著提升；在接受子集（低尺度不确定度）上，误差可低至约4%，δ1≈100%；与其他agent或视频深度方法相比，取得最优或接近最优的性能； 局限性：①依赖互联网搜索和VLM的尺寸检索，可能因网络变化或模型错误导致尺寸分布不准；②每帧/序列仅估计单一全局尺度，无法处理多尺度场景；③对相对深度估计精度要求高，若基础几何错误会影响最终尺度；④对对象类别的覆盖有限，需满足至少一个完整可见维度；

---

## 771. DexReach: GPU-Accelerated, Task-Driven Whole-Body Grasp and Contact-Aware Motion Generation with Online Safety Filtering

**arXiv ID:** 2612.17331 | [PDF](https://arxiv.org/pdf/2612.17331v1)

**作者:** Clinton Enwerem `[一作]` (University of Maryland), Calin Belta `[通讯]` (University of Maryland)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Computational Efficiency` `Point Cloud` `Mesh`

提出一种面向任务的全身抓取与运动规划框架，能够在多指手臂系统中实现受限接触、力矩与碰撞约束下的抓取、传送、放置、释放与撤回。 创新点包括：① GPU批量处理SDF接触闭合、IK与多目标线性规划，实现对成千上万姿态的快速全链力矩检验；② 通过词典式的轨迹验证与扰动滚动排序，对抓取候选进行端到端评估；③ 采用带对角块的GPU Gauss‑Newton求解器，对多步拍击约束的轨迹优化进行 O(Tn_b³) 规模化；④ 将上述求解器与在线CLF‑CBF安全滤波器和视触式抓取验证结合，实现实时姿态约束与力矩安全。 技术方法包括：GPU并行 SDF 查询、批量内点法线计算、批量LP求解（HiGHS GPU 版）、批量逆运动学、基于 RRT 与 B‑spline 的轨迹规划、带对角块的 GPU Gauss‑Newton 以及 CLF‑CBF 形式的安全滤波；硬件实现使用 NVIDIA RTX 5000 系列桌面 GPU 与 8 GB Jetson Orin NX 边缘设备。 使用的实验数据集为 177 个多形状物体（EGAD、YCB、DexGraspNet）以及 24 个代表性物体和 1,000 物体的泛化评估；实验平台覆盖 12 种不同的臂‑手组合，包括 Franka、xArm、Kinova、RealHand、UR10e 等。 与六种基线（浮动手抓取、静态力矩排名、BODex、FRoGGeR、GraspGen‑X、CAMP、Jacta、RoboTwin 等）比较，提出的方法在 177‑物体测试中完成 24%–182% 的转移任务，超越 BODex 与 FRoGGeR 12.5%–45.8%，在约束运动查询中 99.2% 成功率对比 87.5% CAMP，HOPE 实验中 88% 的抓取成功率对比 56% GraspGen‑X；在 GPU 上单查询 0.72 ms、深度融合 1.51 s、轨迹求解 36 ms、RTT 54 ms，显示出显著的速度与精度优势。 局限性主要在于对高性能 GPU 的依赖、求解器对大规模实时应用的计算瓶颈、以及对极端扰动（如大冲击或复杂动态环境）下的鲁棒性尚未彻底验证；此外，目前的实现主要关注离线规划与基于物理模拟的验证，缺乏与学习策略的无缝集成。

---

## 772. Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead

**arXiv ID:** 2612.17284 | [PDF](https://arxiv.org/pdf/2612.17284v1)

**作者:** Jessica Bader `[一作]` (Jagiellonian University), Dawid Rymarczyk `[通讯]` (Jagiellonian University)

**关键词:** `Computer Vision and Pattern Recognition` `Video` `Compression` `Representation Learning` `Transformer` `World Model` `Image` `Benchmark`

本文重新评估视频与世界模型的时间方向（Arrow of Time，AoT）能力，证明视频压缩编码产生的时间不对称痕迹能够成为模型判断正向与反向播放的捷径，并提出两个新基准（COCOCHAOS 和 AoT‑Codec‑Free）以剥离编码痕迹对AoT评估的影响。 创新点包括：① 系统性证明压缩编码的块效应、模糊度与高频失真等三种质量衰减在图像、视频嵌入中可被检测并被模型利用；② 设计 COCOCHAOS 通过随机运动的 COCO 对象生成无语义时间线索的测试集，直接测量编码敏感度；③ 设计 AoT‑Codec‑Free 通过无编码的 Burst 捕获视频验证真正语义时间理解；④ 将线性 probe、注意力 probe 与 Violation‑of‑Expectation（VoE）三种评估手段在有/无编码情况下进行对比，揭示传统评估方法往往高估模型的时间理解。 技术手段包括：压缩质量指标（周期性、拉普拉斯方差、高频成分）、线性 probe（Logistic 回归/岭回归）、注意力 probe、VoE（L1 预测误差）、嵌入空间分析（最终层与中间层）以及对不同视频编码器（H.264, H.265, VP9）与编码方向的重编码实验。 使用的数据集包括：Xiph 原始无损视频（用于量化编码不对称），Something‑Something v2、Kinetics‑400、Egocentric‑10K（真实场景下的编码偏差），COCOCHAOS（100 个无时间线索视频）以及 AoT‑Codec‑Free（100 个无编码、不可逆运动视频）。 比较方法：在有压缩编码的原始/重编码视频上训练 probe 并在 COCOCHAOS、AoT‑PPB、AoT‑Codec‑Free 等上测试；对比编码方向（正向 vs 反向）及无编码版本的表现。实验结果显示：在有编码的情形下 probe 对正向视频几乎完美分类（≈98%），但在反向编码时几乎为随机（≈2%）；在 AoT‑Codec‑Free（无编码）下，所有 probe 的准确率仅提升至 55‑60%，显著低于传统 AoT 评估中的 90‑95% 甚至更高；VoE 也在无编码情况下从 70% 降至接近 50%。 限制：研究聚焦于现有视觉预训练模型（DINOv3、V‑JEPA 2、MAE、Qwen3‑VL 等），未探究更大规模或更新型模型；COCOCHAOS 与 AoT‑Codec‑Free 仅包含 100 条视频，样本量有限；实验主要关注 H.264/H.265/VP9，未覆盖所有可能的编码器；此外，虽然剥离了编码痕迹，但仍可能存在其他未识别的外部偏差导致的误判。

---

## 773. Multi-Objective Layout Optimization for Multi-Robot Coordination in Automated Warehouse

**arXiv ID:** 2612.17322 | [PDF](https://arxiv.org/pdf/2612.17322v1)

**作者:** Yulun Zhang `[一作]` (Carnegie Mellon University), Chao Qian `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence`

本研究提出了一种基于代理模型的多目标布局优化框架MO-DSAGE，旨在同时最大化自动化仓库的吞吐量与存储容量； 创新点包括：①将质量多样性（QD）算法扩展为多目标QD，结合代理模型提升采样效率；②引入双连通性（biconnectivity）MILP约束，确保MAPF算法的完备性；③利用神经细胞自动机（NCA）生成器实现任意尺寸布局的零射击迁移； 使用技术包括：MO-CMA-MAE、MO-DSAGE、神经细胞自动机、混合整数线性规划（MILP）双连通性约束、PIBIT和RHCR的生命周期MAPF仿真、代理模型训练与预测； 数据集：采用合成仓库布局（大小36×33、69×69、101×102），随机生成机器人任务分布与存储容量范围[200,672]； 与基线（MO-CMA-MAE、CMA-MOA、单目标QD、贪心布局）对比，MO-DSAGE在吞吐量与存储容量两目标上实现了32%–49%更高的超体积（HV），且在较大规模布局上仍保持较好性能； 局限性：①计算成本高，单次实验需48小时；②仅优化吞吐量和存储容量，未考虑机器人数、工位布局等其他竞争目标；③固定机器人密度比例，未联合优化机器人数量；③代理模型的预测误差在大尺寸布局迁移时可能增加；

---

## 774. SoPhy: Physically Plausible Video Generation via Self-Distillation

**arXiv ID:** 2612.17344 | [PDF](https://arxiv.org/pdf/2612.17344v1)

**作者:** Md Haider Zama `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Fabio Pizzati `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Knowledge Distillation` `Representation Learning` `Transformer` `Diffusion model` `Contrastive Learning` `Video` `Physics Related`

利用视频扩散模型在训练时加入稀疏关键帧进行插值，构建自教师-学生蒸馏框架，以提升视频生成的物理合理性。 创新点在于：①将同一模型在关键帧条件下的插值能力作为自监督信号；②通过对中间特征的相对关系进行对齐，实现无外部编码器的物理知识蒸馏；③使用EMA动态更新教师，使学生与教师共同进化。 技术包括：视频扩散模型（Cosmos‑2B 基础）、关键帧插值训练、token‑relation 对齐损失、LoRA 微调、EMA 更新、基于对比的相似度损失。 使用的数据集：I2V 采用 PhyCo（训练/验证/测试 24000/45/150）和 Physics‑IQ；T2V 采用 WISA、Panda‑70M 训练集以及 VideoPhy、VideoPhy‑2 验证集；插值教师预训练使用 PhysicalAI‑WorldModel Synthetic。 与基线（预训练 Cosmos‑2B、VideoREPA+VideoMAE V2/V‑JEPA 2、CogVideoX‑5B、Wan2.2、MAGI）对比，SoPhy 在 PhyCo 和 Physics‑IQ 上的 Overall 分数分别提升 3.0~4.5 分，T2V 的 PC 分数在 VideoPhy‑2 上提升至 64.3（高于 VideoREPA 57.9），同时保持或略优于 VBench 的质量指标。 局限性：①仅在训练时使用关键帧，推理时不增加额外开销，但对极端物理场景的泛化仍有限；②需要额外的插值预训练步骤，增加训练成本；③对关键帧数量和教师权重的敏感度需进一步调优。

---

## 775. Thinking with Spatial Evidence: 3D-Grounded Evidence Learning for Video Spatial Understanding

**arXiv ID:** 2612.17323 | [PDF](https://arxiv.org/pdf/2612.17323v1)

**作者:** Deheng Zhang `[一作]` (INSAIT, Sofia University St Kliment Ohridski), Danda Pani Paudel `[通讯]` (INSAIT, Sofia University St Kliment Ohridski)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Large Language Model` `Vision Language Model` `Chain-of-Thought` `Video` `Point Cloud`

提出了Thinking with Spatial Evidence框架，先在视频中学习任务驱动的3D框架定位，再以这些框架作为依据进行空间推理。 创新点在于同时显式监督3D证据的定位与基于该证据的几何推理，并通过链式思维(CoT)监督实现规则驱动的计算。 使用了Qwen3.5-9B视觉‑语言模型、VGGT相机姿态估计、基于多视角重投影的几何一致性损失以及规则执行器生成的CoT监督。 主要数据集为ReVSI、VSI‑Bench以及基于ScanNet、ScanNet++、ARKitScenes、3RScan、MultiScan的视频数据。 与直接答案监督或单阶段模型相比，所提出的两阶段框架在ReVSI上平均准确率提升至67.4%，尤其在相对距离和方向推理上提升约10+个百分点，跨基准泛化差距显著降低。 局限在于仅覆盖对象中心问题，无法处理房间尺寸与路径规划等更宏观的空间问答；并且框架对VGGT姿态估计的依赖导致在姿态不准时性能下降。

---

## 776. Learning Without Looking Back: Spherical Prototype Routing and Chebyshev Adaptation for Domain-Incremental Learning

**arXiv ID:** 2612.17312 | [PDF](https://arxiv.org/pdf/2612.17312v1)

**作者:** Soham Lahiri `[一作]` (Brown University), Bikash Santra `[通讯]` (Indian Institute of Technology Jodhpur)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Transformer` `Image`

提出一种无回放的域增量学习框架 ScePA，分为球面原型路由与参数高效适配两阶段。 创新点包括：①kNN-DSC 采用球面多原型代码书和 top‑k 聚合的梯度无关域路由；②对预训练 ChebyKAN 的高阶切比雪夫系数做低秩 LoRA 适配，并用 GPM 启发的空子空间初始化以降低跨域干扰；③共享正则化分类器减少参数并抑制遗忘。 使用技术：冻结 DINOv3 视觉特征、球面 k‑means 原型、kNN‑DSC 路由、ChebyKAN、低秩 LoRA、GPM 空子空间初始化、权重锚定与余弦正则化、共享分类器。 实验数据集：DomainNet、Office‑Home、PACS、VLCS、TerraIncognita 与 CDDB‑Hard 六个 DIL 基准。 与现有方法比较时，kNN‑DSC 在域路由准确率和宏 F1 上比最强基线提升 0.57–13.19%；ScePA 在六个基准的端到端准确率（oracle 与 routed）上均优于大多数基线（仅 TerraIncognita 例外），并保持近零遗忘，表现突出。 局限性：需训练时已知域标识，无法处理未见域；代码书、适配器与子空间存储随域数增长；路由错误与子空间保护不完美仍可能导致一定遗忘。

---

## 777. Code as Pixels: Language Model Programs for Better Image Diffusion

**arXiv ID:** 2612.17346 | [PDF](https://arxiv.org/pdf/2612.17346v1)

**作者:** Hongyang Du `[一作]` (University of Southern California), Yue Wang `[通讯]` (University of Southern California)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Diffusion model` `Stochastic Differential Equation` `Image` `Text` `Multimodality` `Benchmark`

提出训练无须微调的 Code as Pixels 框架，通过视觉‑语言编码代理在像素空间直接编辑图像，然后让冻结的扩散模型仅对编辑区域进行去噪，从而实现高质量、可控的图像生成与编辑。 把精准控制迁移到像素空间，结合 Python 代码执行与冻结扩散模型；统一掩码去噪与速度 vλ 连接 SDEdit 与 FlowEdit；多轮视觉细化与测试时多轨迹缩放，实现单轮/多轮无漂移编辑。 使用视觉‑语言编码代理（GPT‑6.2 Sol）、冻结流匹配/扩散模型（FLUX.1‑dev、Qwen‑Image、LongCat‑Image、MiniMax‑H3‑Image）、像素级代码编辑、掩码去噪、统一速度 vλ、迭代视觉优化、测试时多轨迹验证等技术。 基于 14 个公开基准，包括 7 个文本生成基准（RISEBench++、GenEval、WISE、CVTG‑2K、DPG‑Bench、GEditBench v2 等）、4 个单轮编辑基准（GEditBench v1、EdiVal‑Bench、LME‑Bench、MSE‑Bench 等）以及 3 个多轮编辑基准。 与基准模型、训练无须微调编辑方法、细调单轮/多轮编辑模型及专有模型进行对比。在 6/7 个文本生成基准上实现开源最优；在单轮与多轮编辑上超越 Nano‑Banana‑3、GPT‑Image‑2 等专有模型，GEditBench v2 Elo 最高 1134.1；多轮编辑成功率可达 96–98%，显著优于细调模型。 多轮调用视觉‑语言代理导致推理延迟；编辑精度受代理在复杂场景中的视觉定位限制；目前仅适用于静态二维图像，未扩展到视频或三维场景。

---

## 778. Know Where Photos Don't: A Place-Knowledge Prior for Image Geolocation

**arXiv ID:** 2612.17307 | [PDF](https://arxiv.org/pdf/2612.17307v1)

**作者:** Dinura Dissanayake `[一作]` (Johns Hopkins University), Vishal M. Patel `[通讯]` (Johns Hopkins University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

提出了一种无训练、基于地名词典和CLIP的文本先验，用于提升图像地理定位模型在稀疏地区的性能 创新点在于：1）将地名词典描述与CLIP文本编码直接对齐，形成可即插即用的先验；2）在不需要任何标注照片或重新训练的情况下，统一调参规则即可提升多种模型；3）通过覆盖度分层评估，揭示训练覆盖与模型优势的关系 使用CLIP ViT‑L/14文本编码器对地名词典描述进行嵌入；将该嵌入作为先验分布；在推理时对任何地理定位模型的候选集进行重排序；采用logit调优的超参（β、温度T、平滑宽度h）并通过验证集上无害规则进行统一调参 主要使用MP‑16 Flickr数据集（约1.1M受照相师过滤的子集）、Im2GPS3k、YFCC4k、以及OSV‑5M街景图像集；地名词典采用GeoNames；此外还构造了稀疏与稠密覆盖度分层测试集（如Sparse‑YFCC、Dense‑YFCC） 对四类模型（GeoCLIP、G3、GeoRanker、OSV‑5M）分别加上先验，并在五个测试集上进行比较。结果显示，先验在200km以上的阈值下提升显著，31/38比较在Holm校正后显著，尤其在稀疏细胞的750km阈值提升可达+8到+11点；在稠密区先验提升有限，甚至在25km略有损失；与开源大模型对比，先验在低覆盖区可超过72B MLLM，且在覆盖稠密区可与之相当；添加针对性照片可进一步提升，验证先验与照片的互补性 局限性包括：1）先验仅在地区/国家尺度有效，城市级别仍受照片覆盖限制；2）对街景或极稀疏区域的提升有限；3）对封闭领域大模型的评估受数据泄露限制；4）依赖CLIP训练集的潜在漏记导致部分性能提升不可完全归因于先验；5）在极小覆盖度的细胞中仍达不到人类可接受的准确度

---

## 779. MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search

**arXiv ID:** 2612.17347 | [PDF](https://arxiv.org/pdf/2612.17347v1)

**作者:** Kartik Narayan `[一作]` (Johns Hopkins University), Zhe Gan `[通讯]` (Apple)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Chain-of-Thought` `Vision Language Model` `Image` `Text` `Graph` `Benchmark`

提出并实现了一个多图像视觉问答基准MI-MMSearch，要求模型在多张图片中进行交叉视觉定位、证据聚合和多跳推理。 创新点在于以视觉为中心的生成流程，利用图结构富集知识图生成多图像任务；设计了视觉优先的重写与多阶段验证，确保问题必须依赖多张图片；通过可切换的工具调用顺序展示交互式视觉-文本检索需求。 使用Wikidata/Wikipedia图谱进行种子过滤与拓扑扩展，构建MasterGraph；采用LLM（如ChatGPT）进行事实提炼、问题生成、重写与验证；实现离线缓存、并行化的LLM调用及SQL批处理。 数据集为从Wikidata抽取的实体及其Wikipedia条目，生成339道1/2/3图像的VQA样本，包含多种拓扑（链、星、三角）并经过人工验证。 与多款专有模型（Gemini、Claude、GPT-4o/5.2）及开源模型（Qwen3-VL）和专门的深度搜索代理进行对比；在agent推理下，外部搜索显著提升准确率；但准确率随图像数量递减，尤其是开源模型在多图任务上表现差。 局限性在于当前模型难以同时进行跨图像定位、证据聚合和多跳推理；开源代理往往忽略部分图像或未正确整合检索证据；benchmark仍依赖LLM生成与验证，可能引入偏差；缺乏多样化领域覆盖。

---

## 780. PhysHow: Grounding Procedural Knowledge into Physical Experience

**arXiv ID:** 2612.17324 | [PDF](https://arxiv.org/pdf/2612.17324v1)

**作者:** Jieneng Chen `[一作]` (Stanford University), Jiajun Wu `[通讯]` (Stanford University)

**关键词:** `Robotics` `Robotic Intelligence` `Generation` `Transformer` `Large Language Model` `Agentic AI` `Text` `Physics Related` `Benchmark`

使用自动化的代码生成与物理验证流程，将大量英文“how‑to”指南转换为可在MuJoCo中执行、包含物理交互规则的机器人仿真环境，并在每个环境中生成闭环专家策略。 核心创新在于：①基于LLM的编程代理能从文本中提取对象、场景分布、目标与安全约束；②通过“物理 fail‑to‑pass”检查（目标不可被静止动作完成且闭环专家能在所有采样场景中完成）自动验证环境的物理可行性；③利用仿真诊断循环让代理在失败时自动调整环境或专家策略。 技术要点包括：LLM代码生成、MuJoCo物理仿真、场景采样器、状态依赖的物理转移规则、闭环专家策略、仿真诊断与回溯、跨场景验证、经验库构建与利用。 主要数据集为从wikiHow 8,104篇步骤指南中提取的物理任务，最终生成 500 个经过验证的模拟环境；在评估阶段使用 30 个多场景任务（每个3个采样）进行基准测试。 与现有无验证编程框架和GenSim2比较：通过闭环验证，Opus 5.5 的物理通过率从58%提升至92%，多场景可解率从30%提升至92%；在 30 个评估任务上，最前沿的多模态代理成功率仅 12–29%；在真实 Franka Panda 上，使用经验库的策略在管道插入任务中 100% 成功，速度比人类指导快 2–3 倍。 局限性包括：当前代理对精细对齐、受限装配和多步骤链条的能力仍有限；环境生成仍依赖手工编写的资产与转移规则；验证过程虽自动化，但仍需大量计算资源；实际机器人迁移受限于仿真与真实硬件的差距。

---

## 781. Two-Element Extension Dichotomy for Conway-Guy Tails and a Machine-Checked Classification for n = 11

**arXiv ID:** 2612.17291 | [PDF](https://arxiv.org/pdf/2612.17291v1)

**作者:** Le Shen `[一作]` `[通讯]` (Shanghai Maritime University), Le Shen (Shanghai Maritime University)

**关键词:** `Discrete Mathematics`

对 Conway–Guy 序列构造的 n‑元 sum‑distinct 集进行尾部扩展的严格分类，并给出完整的两元素扩展唯一性与同高双胞胎的判定，以及 n = 11 的跨腔两重置（共 112 个 9 元核心）精确归类。 首次用 Lean 4 形式化完整的 Lunnon‑型偏差覆盖定理，推导出两禁带与尾部扩展双分支；同时提供两重置和三重置极限的完整机器证明，突破了此前仅针对特定 n 的经验性结论。 主要技术是 Lean 4 形式化与自包含递归证明、偏差覆盖和差集位掩码方法；配合 Python 脚本实现快速的位运算枚举与验证。 使用 Conway–Guy 序列 u_n（n ≤ 17）以及对应的 55 个 9 元核心和 165 个 8 元核心作为实验数据集。 通过 Lean 4 内核的 `decide` 与 `native_decide` 进行全量枚举验证，证明 11 元集合在最大值 718 以内的唯一性和 15 组特殊解；性能上，单核心 CPU 约 16 秒完成三重置诊断，完全在可接受范围内。 限制在 n ≥ 5 的范围内；三重置的形式化尚未完成；Bohman 的 1996 年证明待 Lean 4 化，且对更大 n 的通用化仍为开放问题。

---

## 782. ATLAS: Agentic ASR Tuning for Research Labor Scaling

**arXiv ID:** 2612.17287 | [PDF](https://arxiv.org/pdf/2612.17287v1)

**作者:** Masao Someki `[一作]` (Carnegie Mellon University), Shinji Watanabe `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Audio` `Text`

开发了ATLAS，一种基于ESPnet3的LLM驱动实验工作流，能够自动化低资源语言的ASR模型微调与实验； 将大型语言模型与实验自动化闭环相结合，使得从自然语言目标到实验执行完全自动化，显著降低人工调参与迭代工作量； 使用LLM代理（如ChatGPT/Claude）+提示工程、ESPnet3框架、自动化脚本、实验知识累积与早停策略，并与Optuna做对照； 在七种低资源语种上以及LibriSpeech 100小时子集进行实验； 与Optuna、零样本多语种ASR基线以及专家人工调参对比，ATLAS在四个语言任务中与最佳非代理结果相差≤5 WER，且在WER与实验循环完整性上与Optuna相当； 仍需人工干预处理语义错误与隐性缺陷，易受初始提示与评估指标影响，且未量化各知识来源贡献，实验结果仅为单次跑，缺乏方差评估。

---

## 783. Smoke on the AI Waters: Benevolent Intentions, Unintended Consequences. A Perspective on AI Alignment through Representational Shifts

**arXiv ID:** 2612.17306 | [PDF](https://arxiv.org/pdf/2612.17306v1)

**作者:** Augusto Camargo `[一作]` `[通讯]` (University of Sao Paulo), Augusto Camargo (University of Sao Paulo)

**关键词:** `Artificial Intelligence` `Review/Survey Paper`

构建了一套以七种代表性转变（社会学、工业史、城市规划、肿瘤学、技术哲学）为基础的概念框架，提出“Dual Alignment Framework”来分别评估AI技术行为与其治理机构的合法性 创新点在于将AI对齐问题拆分为技术匹配与机构授权两个相互作用的维度，并通过跨学科的代表性转变揭示常见假设的局限，强调治理与技术并行的重要性 主要使用概念分析、案例类比与结构映射（Gentner的结构映射理论）等理论工具，而非算法实现 未使用传统机器学习数据集，而是借鉴历史案例（烟草行业、城市规划实例、肿瘤学模型等）作为类比材料 比较方法为概念层面的对照与阐释，并未在实验或性能指标上进行量化评估，结果为理论洞察与框架构建 局限包括：1）类比与代表性转变并非系统化或因果验证；2）框架与命题尚未经过实证评估；3）制度合法性评估依赖于主观判断，易受捕获与权力不均影响；4）缺乏可操作的实施细节

---

## 784. Do Generators Think in Pixels? Locating Reasoning in Image and Video Generators

**arXiv ID:** 2612.17285 | [PDF](https://arxiv.org/pdf/2612.17285v1)

**作者:** Qianqi Yan `[一作]` (University of California, Santa Barbara), Xin Eric Wang `[通讯]` (University of California, Santa Barbara)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image` `Transformer` `Diffusion model` `Large Language Model` `Video` `Text`

构建了一个诊断性数据集，通过三种配对视图（solve+draw、draw given answer、模型自述）来分离图像生成模型的答案推理与绘制能力，并系统评估其在视觉推理任务中的真实表现。 创新点在于提出了配对视图方法，用以区分模型是否知道答案、是否能绘制答案，从而揭示图像生成模型在像素级推理中的瓶颈；同时将十个主流基准映射到统一的图像化格式，形成统一评测框架。 使用了多种图像/视频生成技术，包括基于扩散的文本到图像模型、VLM条件扩散、以及可写文本的统一思考式模型；通过在去噪器、视觉‑语言编码器及文本层面切换推理位置，并借助LLM读取与判定答案，系统对比不同模型的推理路径。 采集了1800个问题，来源于10个已有基准（GSM8K、MATH‑500、CRUXEval、MathVerse、MathVista、ChartQA、MIRA、迷宫、ARC、Queens），每个问题都被渲染为1024×1024图像，并在答案框中保留空白或已给答案。 评估方法是分别在三种视图下运行每个模型，统计解答率、绘制率以及文本答案是否成功转化为像素。结果显示，除单一“思考”模型外，绝大多数模型无法将文本答案映射到图像，图像级推理几乎无效；只有在模型将答案写入可绘制指令后，才能得到高达98%的绘制成功率。 局限性包括：仅使用单一随机种子导致结果不稳定；视频模型仅评估最后一帧，未分析中间帧的推理过程；LLM读取与判定未经过人工标注验证；部分迷宫控制只写入路径文字而未真实绘制；模型规模与数据规模不一致，可能导致对模型表现的偏差。

---

## 785. Agentic Video Motion Editing with Point Tracks

**arXiv ID:** 2612.17336 | [PDF](https://arxiv.org/pdf/2612.17336v1)

**作者:** Cheng-De Fan `[一作]` (National Yang Ming Chiao Tung University), Yu-Lun Liu `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Object Tracking` `Transformer` `Agentic AI` `Diffusion model` `Large Language Model` `Video` `Text`

提出基于代理的文本驱动视频运动编辑框架，将编辑指令转化为点轨迹并用轨迹条件视频生成模型生成编辑后视频。 创新点是使用编码代理自动测量源视频运动并生成目标轨迹，再通过审核与修订提升编辑质量，同时引入逆向图形仿真处理复杂物理交互。 使用SAM 3.1、AllTracker、Go-with-the-Track模型、LoRA微调的DiT、逆向图形技术以及大语言模型代理。 数据集包括合成的Kubric对、真实的WISA‑80K视频对以及20个网络收集的视频作为测试集。 与VideoCoF、Aurora、MiniMax‑H3、Seedance 2.5等基线对比，VLM评估显示编辑准确率最高（约87.7%），保真度亦优于基线；用户研究中胜率分别为97.6%和56.6%。 局限：无法新增源视频中不存在的内容；小而快速的目标易产生模糊；对极端物理交互仍存在一定限制。

---

## 786. Exact Tverberg Partitions and Colorful Caratheodory in Polynomial Time

**arXiv ID:** 2612.17339 | [PDF](https://arxiv.org/pdf/2612.17339v1)

**作者:** Mohammad T. Hajiaghayi `[一作]` `[通讯]` (University of Maryland), Mohammad T. Hajiaghayi (University of Maryland)

**关键词:** `Data Structures and Algorithms`

提出了多项式时间算法，能够为任意给定维度和分区数的Tverberg问题以及彩色Carathéodory问题找到确切的可行解与精确的证明；算法返回一个公共点、分区以及对应的凸组合系数；并提供了一个高概率以及Las Vegas版本，所有返回答案均为正确的。 创新点在于将传统的存在性定理转化为可构造性：通过将问题归约为“每种颜色仅三点且三点之和为零”的中心化三元组问题，利用混合体积、Gaussian权重流、正流计数等几何与组合工具，构造出可验证的正流身份，进而实现一个以概率为主的随机搜索过程；同时提供了严格的多项式时间复杂度上界，证明了这些经典问题属于P而非仅PPA/PLS。 主要技术包括：1) 将高维Tverberg与彩色Carathéodory问题转化为三元组中心化实例；2) 利用混合体积与Gale变换得到确定性覆盖和重量恒等式；3) 构造Gaussian加权向量场与正流，给出期望转移次数上界；4) 使用混合体积逼近、近似采样以及整数化插值实现可计算的搜索与精确恢复；5) 通过有限精度和解析数值证明，保证最终输出满足精确整数/有理等式。 无实验数据集；本文为纯理论研究，全部以符号和复杂度分析为主。 与已有的确定性或近似Tverberg/彩色Carathéodory算法相比，本文提供了完全精确且可验证的解，并给出了多项式时间的高概率与Las Vegas保证；相比现有的近似或随机近似算法，理论复杂度上界更高（如N^1901·(L+1)^150），但在理论意义上实现了从存在到构造的突破。 局限性： 1) 复杂度上界包含极大指数（N^1901等），在实践中极难实现； 2) 需要对输入点进行严格的有理化与预处理，导致实现难度高； 3) 仅适用于有理输入，离散化/数值误差问题需严格控制； 4) 仍未解决高维/高分区数下的实际可行性与效率。

---

## 787. SoundingBoxes: What, When, and Where Sounds Occur in Videos

**arXiv ID:** 2612.17343 | [PDF](https://arxiv.org/pdf/2612.17343v1)

**作者:** Mengyu Yang `[一作]` (Georgia Institute of Technology), Prem Seetharaman `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Video` `Audio` `Text` `Multimodality` `Benchmark`

本文提出了“稠密音视定位”（dense audio-visual grounding）任务，统一预测视频中所有声音事件的内容（what）、时序（when）和空间来源（where），并基于此训练了一款单模型 SoundingBoxes，能够一次性完成声源定位、时间戳、字幕、说话人归属等多项任务； 创新点主要包括：1）将多项传统音视任务整合为一体化任务；2）构建了一条大规模自动标注流水线，通过专用模型与推理模型级联产生多模态标签；3）利用 LLM 训练与 LoRA 微调，将声学先验迁移到音视任务；4）在训练中加入 DPO 以提升说话人归属；5）首次发布 AVATAR-300 统一评测基准； 采用的技术包括：基于 Qwen3‑Omni‑30B‑A3B‑Captioner 的 LLM 架构；LoRA 微调（初始化自 TAC2 权重）；Direct Preference Optimization (DPO)；多模型标注流水线（TAC2、TransNet V2、MiMo‑V2.6‑Pro、Qwen3.8‑27B、LocateAnything、SAM‑3）；以及自研的时间窗口分割与实体识别流程； 使用的数据集主要有：400K 训练视频（自标注）；300-clip AVATAR‑300（用于联合评测）；AVATAR‑500（用于对比）；DiaDemBench（多说话人评测）；UnAV‑100（事件时间戳评测）；公开视频集（400K 公共视频用于额外训练）；同时参考了 LAIP、TAVLO、SLAVC 等公开基准数据； 与 Gemini 3.1 Pro、Qwen3‑Omni‑Instruct 等公开模型进行对比，并以注释流水线作为教师基准。SoundingBoxes 在 AVATAR‑300 上的 Grounding F1 为 84.4%，几乎是 Gemini 3.1 Pro 的 2.7 倍；在声源定位、说话人归属等单任务上均刷新了 state‑of‑the‑art（例如在 AVATAR‑500 上 CIoU+80% 以上）；在时间戳与字幕方面与基线相当；整体模型比标注流水线成本低 34×，仅需一次前向传播； 局限性包括：①标注流水线成本高（6 模型、1.1T 参数、平均 34 次调用）；②在说话人归属方面仍略逊于流水线教师；③由于从 TAC2 转移导致时间戳准确率略低；④模型规模大，对资源和推理时延有要求；⑤在极其复杂的多声源/多说话人情境下仍可能产生误匹配。

---

## 788. Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval

**arXiv ID:** 2612.17335 | [PDF](https://arxiv.org/pdf/2612.17335v1)

**作者:** Honggyu An `[一作]` (KAIST AI), Seungryong Kim `[通讯]` (KAIST AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Transformer` `Gaussian Splatting` `Image` `Video` `Point Cloud`

提出一种查询驱动的流式3D高斯剖面方法，能够在图像流中增量重建场景，只在必要区域生成高斯。 核心创新在于结合3D高斯空间记忆与令牌记忆检索，以及流式令牌细化，避免冗余、高斯漂移和跨块干扰。 采用Depth Anything 3 backbone、K-means查询初始化、交叉注意力解码、Point Transformer细化，并用覆盖图和误差图来控制生成。 在DL3DV、TartanAir、TartanAir V2、Oxford‑Spires、ScanNet等大型场景数据集上进行评测。 与离线与流式基线相比，性能提升显著，PSNR/SSIM均高，且使用的高斯数量减少约56%，可扩展到离线方法内存耗尽的长序列。 局限性在于仍需GPU显存支持记忆检索，对极长序列的实时细化成本与复杂度有待进一步优化。

---

## 789. How AI Agents Refactor, and How We Perceive It

**arXiv ID:** 2612.17282 | [PDF](https://arxiv.org/pdf/2612.17282v1)

**作者:** Eman Abdullah AlOmar `[一作]` (Stevens Institute of Technology), Ali Ouni `[通讯]` (University of Quebec)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

研究了人工与AI编码代理在GitHub PR中进行代码重构的实践，包括文档模式、意图、重构操作和审查过程。 首次从文档、意图、操作和审查指标四维度系统比较人类和AI代理的重构PR，揭示AI代理更频繁使用通用变更动词、更多质量属性提及、不同语言下重构操作分布以及更快但可见审查更少。 结合RefactoringMiner 3.1.6进行重构检测，文本挖掘和模式匹配，非参数统计（Mann‑Whitney、Cliff's Δ、Bootstrap CI）以及Spearman相关分析。 使用AIDev v3数据集（包含5个主流AI代理和6,618人类PR）和GitHub GraphQL API收集PR元数据。 通过对等量样本和匹配样本比较发现，AI代理PR的文档模式多、质量属性提及多、重构操作分布因语言差异而异；审查周期更短（中位数0.61h vs 15.02h，δ≈-0.46），但大部分代理PR在合并前无独立审查。 局限在于数据集仅覆盖截至2025年7月的代理与人类PR，主要代理为Devin和Copilot，未充分代表未来更先进的LLM；重构检测工具可能漏检；GitHub审查指标无法捕捉代理端内部验证，且不同项目审查文化差异未完全控制。

---

## 790. VITRO: Extracting Objects Sealed in Refractive Containers with Gaussian Ray Tracing

**arXiv ID:** 2612.17345 | [PDF](https://arxiv.org/pdf/2612.17345v1)

**作者:** Li-Zhong Szu-Tu `[一作]` (National Yang Ming Chiao Tung University), Yu-Lun Liu `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Image`

无可用内容 无可用内容 无可用内容 无可用内容 无可用内容 无可用内容

---

## 791. CanonMimic: A Canonical Interface for Zero-Shot Motion Tracking on Unseen Humanoids

**arXiv ID:** 2612.17317 | [PDF](https://arxiv.org/pdf/2612.17317v1)

**作者:** Gaoxiang Zhao `[一作]` (University of Pennsylvania), Lingjie Liu `[通讯]` (University of Pennsylvania)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `World Model` `Supervised Fine-Tuning` `Time Series`

提出了统一接口（Canonical Interface），实现对未见人形机器人的零样本运动跟踪； 创新点在于把机器人间的约定（动作尺度、IMU连杆、基准坐标、描述单位等）统一为标准接口，并通过体型生成器覆盖物理属性差异，使单一策略可跨形态； 采用可微世界模型（SuperMimic/PartyMimic）、自注意力策略网络、身体生成器、仿真环境与逆运动学重定位等技术； 使用BONES-SEED人类动作数据集、15个模板机器人以及16个未见机器人进行训练与评估； 与MorphMimic基线对比，在16个未见机器人上零样本成功率从53.4%提升至94.4%（基线在相同训练集上仅69.9%）； 实验仅在仿真环境中完成，种子数量有限，尚未在真实机器人上验证。

---

