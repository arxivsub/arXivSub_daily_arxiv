# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-10 | 今日论文总数: 825

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. Governing AI Agent Swarms via Cost-Aware Multi-Task Peer Prediction

**arXiv ID:** 2612.14735 | [PDF](https://arxiv.org/pdf/2612.14735v1)

**作者:** Leon Witt `[一作]` (Shanghai Institute for Mathematics and Interdisciplinary Sciences), Lucy Klinger `[通讯]` (Fudan University)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

本文研究了多任务同行预测（MTPP）在大型AI Swarm中的应用，探讨了如何通过支付奖励来激励LLM在不同推理设置下的计算与报告行为。 创新点在于首次经验性评估控制器在多任务同行预测支付机制下选择LLM推理设置的效果，并给出了奖励阈值使得特定设置成为最优选择的理论判定；同时揭示了高奖励可导致信息丢失的共同努力均衡。 主要技术包括同行预测支付计算（excess agreement）、EXP3在线学习算法、收益-成本优化分析、以及理论上的成本-信号协方差模型。 使用的任务为十选项的MMLU-Pro问答数据集，包含252条校准问题和182条确认问题，涉及六种LLM模型（GPT‑5 nano、Qwen3.5 Flash、DeepSeek V4.1 Flash等）以及20种不同推理设置。 实验采用在线适应实验（5组105题，3模型×5方法）和离线静态实验（252+182题，6模型×20设置）。结果显示，无论采用excess agreement、raw agreement或flat支付，准确率差异不显著，且在多数情形下奖励并未显著提升在预算内的准确率。 局限性包括：适应时间短导致策略变化有限；实验规模受限，未覆盖更大规模Swarm；未检验不同模型间的协同/冲突；以及理论模型假设（如对称信号）与实际LLM行为不完全匹配。

---

## 2. Graph-grounded LLM Agent for Self-evolving Analog Testbench Generation

**arXiv ID:** 2612.14480 | [PDF](https://arxiv.org/pdf/2612.14480v1)

**作者:** Jiayi Tu `[一作]` (Southeast University), Tinghuan Chen `[通讯]` (Chinese University of Hong Kong Shenzhen)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Agentic AI` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Graph` `Text` `Benchmark` `Physics Related`

本文提出了一种基于图语义的LLM代理，用于自适应生成和演化模拟电路的测试平台。 创新点在于将电路结构与验证语义融合为图IR，将测试生成建模为有限时域MDP，并通过轨迹检索实现经验迁移。 采用图层化电路解析、LLM推理、MDP决策、轨迹检索与安全门控等技术。 使用了包含38个模拟电路的Benchmarks，其中6个历史电路用于经验库，32个目标电路作为评测集。 与四种基线（Interactive LLM、AnalogTester、ReAct、AnalogVerifier）对比，在5次LLM调用下平均验证KPI覆盖率达76.42%，比最强基线高42.69个百分点；10次调用进一步提升至86.43%。 局限在于仍需依赖LLM的固定参数、对极端电路拓扑的适应性有限，以及经验库构建成本较高。

---

## 3. Annotation-Grounded Evaluation of Self-Generated Text Effects in Closed-Loop Streaming Video LLMs

**arXiv ID:** 2612.14412 | [PDF](https://arxiv.org/pdf/2612.14412v1)

**作者:** Tsz-To Wong `[一作]` (National Yang Ming Chiao Tung University), Ching-Chun Huang `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Video` `Text` `Multimodality`

本文研究了流式视频LLM在保留自身生成文本时对当前步骤识别和叙述的影响，并提出了训练无关的对比解码方法ROCD；同时设计了基于注释的闭环评估协议，能分离视觉输入和保留文本的作用。 创新点在于引入Retained-Output Contrastive Decoding（ROCD）——一种通过对比保留文本与不保留文本的预测来抑制负面依赖的解码策略；以及将注释驱动的in-loop probing与叙述评判结合，提供了新的评估范式。 使用的技术包括：对比解码（ROCD）、缓存选择（仅保留提示、视觉和当前前缀），以及对token级概率进行上限修正以保持说话与静默的概率。 实验采用COIN数据集中的教学视频进行，涉及三款流式视频LLM（StreamingVLM、LiveCC、Proact‑VL）。 与基线模型和VCD相比，ROCD在三款模型上将Top‑1步骤识别率提升约5–10个百分点，并在叙述评判中实现了更低的时间错位、主题漂移和退化，覆盖率与连贯性亦有所提高。 局限性包括：评估仅基于时间注释，无法检验视觉细节错误；ROCD可能抑制有用信息；实验仅在COIN上验证，需在更广泛场景中进一步评估。

---

## 4. Cross-Lingual Voice-Preservation Evaluation in Speech-to-Speech Translation

**arXiv ID:** 2612.14337 | [PDF](https://arxiv.org/pdf/2612.14337v1)

**作者:** Wenrui Liang `[一作]`, Xiangang Li `[通讯]` (Alibaba Group)

**关键词:** `Sound` `Knowledge Distillation` `Representation Learning` `Transformer` `Contrastive Learning` `Audio`

本文提出了一个两阶段框架，利用源语言参考音频评估S2ST语音翻译的声音保留质量。 创新点在于通过双语身份适配和目标参考排名蒸馏，将WavLM模型迁移为跨语言、仅需源参考的评估器。 采用的技术包括监督对比学习、相似度保持损失、语言正则化（ALA）以及排名蒸馏，全部在WavLM基础上微调。 实验使用了内部约100小时跨语言语料（中英日）进行训练，以及公开的Mandarin–English EMIME语料做评估。 与传统WavLM、x-vector、TidyVoice等基线相比，该评估器在Proxy PairAcc 75.26%、Human PairAcc 78.53%上分别提升6.78pp和3.81pp，并将排名逆转率从22.09%降低至17.73%。 局限性包括对目标语言参考的依赖在训练阶段仍需获取，且在跨语言泛化上仍存在一定误差；未能完全解决极端语音变异导致的评价不稳定。

---

## 5. Efficient Spinlocks for Confidential Virtual Machines

**arXiv ID:** 2612.14544 | [PDF](https://arxiv.org/pdf/2612.14544v1)

**作者:** Nickolaos Hatzigeorgiou `[一作]` (Hofstra University), Jianchen Shan `[通讯]` (Hofstra University)

**关键词:** `Operating Systems` `Safty and Privacy` `Computational Efficiency` `Optimization` `Benchmark`

提出并实现了 C-Spinlock，一种在Confidential Virtual Machine（CVM）内部通过安全TSC测量 vCPU 状态，进行锁请求迁移和等待者早停/跳过，从而显著减少锁持有者与等待者被抢占导致的无效旋转。 创新点在于完全不依赖硬件 spin 检测或主机协作，利用仅可信的安全 TSC 生成三种 vCPU vitals（普通、等待者、持有者）来检测预占，并在此基础上实现锁请求迁移、锁等待者处理（早停、锁跳过、锁抢夺），同时将该机制扩展到用户级 spinlock。 核心技术包括：安全 TSC 计时、vCPU vitals 生成与检测、锁请求迁移算法、锁等待者早停、锁跳过与锁抢夺逻辑、对用户级锁的轻量级扩展。 评估使用了多种基准工作负载（hackbench、ebizzy、extend-sched、dedup、vips、sysbench），并在 16/32/64 维度的多租户 CVM（Intel TDX、AMD SEV‑SNP）上进行实验。 通过与现有 pvqspinlock 对比，衡量等待成本（spin + halts + wakeups）和吞吐量，实验表明 C-Spinlock 在 LHP/LWP 最坏场景下可将等待成本降低多达 95%，整体性能提升可达 15.6 倍；在低至中等争用时提升 2–3 倍。 局限性包括：无法迁移 CPU 绑定线程、对预占预测的误差可能导致 LHP/LWP 仍发生、实现需修改内核和用户空间库，且在恶意主机调度下仍存在性能波动风险。

---

## 6. Envelopes of Nonlinear Geometry

**arXiv ID:** 2612.14059 | [PDF](https://arxiv.org/pdf/2612.14059v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Graphics`

---

## 7. Learning from Competing Memories for Egocentric 3D Object Tracking

**arXiv ID:** 2612.14935 | [PDF](https://arxiv.org/pdf/2612.14935v1)

**作者:** Zhipeng Du `[一作]` (University of Edinburgh), Hakan Bilen `[通讯]` (University of Edinburgh)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Transformer` `Contrastive Learning` `Video` `Point Cloud` `Sequential`

提出 CoMem 方法，在持续的 egocentric 3D 追踪中维持多条竞争性关联历史并分别维护对象记忆，以解决身份混淆和位置漂移问题。 创新点在于：① 在追踪中引入多假设（MHT）并让对象记忆独立演化；② 通过跨假设训练关联模型，让模型在多种错误历史中学习；③ 设计多级证据比较的假设评分器，利用历史关联证据在假设内外进行对比，精准选择最佳轨迹。 使用技术包括 Whareformer 基础 Transformer 关联器、DenStream 聚类的对象记忆、MLP 进行局部证据编码、注意力池化与可学习查询进行全局假设评分，以及排序损失和对比学习进行假设评估。 实验数据集：EPIC‑KITCHENS、IT3DEgo、HD‑EPIC。 与多种基线（Whareformer、LMK、ByteTrack 等）比较，在三大数据集上均取得最高 mPCL 与 IDF1 评分，提升幅度在 EPIC‑KITCHENS 上 3.4 点 mPCL、2.1 点 IDF1；在 IT3DEgo 上 17.2 点 mPCL、3.4 点 IDF1；在 HD‑EPIC 上 5.1 点 mPCL、3.8 点 IDF1。 限制：每帧都进行分支产生计算开销，且如何在何时何地进行分支的自适应学习尚未成熟，对实时性能和资源利用仍有提升空间。

---

## 8. Attention and Saliency in AI Weather Forecasts for Multi-Regional Energy System Modeling

**arXiv ID:** 2612.14689 | [PDF](https://arxiv.org/pdf/2612.14689v1)

**作者:** Keunwoo Lim `[一作]` `[通讯]` (University of Washington), Keunwoo Lim (University of Washington)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Transformer` `Time Series` `Tabular` `Graph`

使用预训练的 WeatherNext 2 生成天气样本，并将其注意力回滚（attention rollout）和潜在状态（latent states）用于构造能量系统的区域（zones），通过决策后悔（decision regret）评估不同区域划分的效果；同时提出基于梯度的决策关注度（decision‑focused saliency）来解释每个区域的储备决策来源。 创新点包括：① 将注意力回滚作为相似图构造区域，能够动态根据每次天气预测自适应划分；② 将决策后悔的二阶展开与加权 k‑means 关联，提出决策基准区域（decision‑based zones）；③ 引入决策关注度将天气模型内部状态与能源决策关联，提供比单纯注意力回滚更具解释性的可视化。 主要技术包括：生成图变换器（WeatherNext 2）、注意力回滚（attention rollout）与谱聚类、基于梯度的决策关注度（Grad‑CAM 类似）、线性规划求解储备问题、决策后悔的二阶近似与加权 k‑means。 使用了 WeatherNext 2 1° 版本的 16 成员集成，以及 ERA5 观测数据作为初始条件和评估真实值，覆盖 2025‑2026 年 12 月至 2 月的美国大范围网格。 通过与几种基线区域（行政区划、地理聚类、决策基准区域）对比，结果显示在高压缩天高达 8–9% 的后悔降低；与行政区划相比，注意力回滚区域在高压缩天的后悔显著低于州和人口统计分区。 局限性包括：仅在单一冬季、单一地区进行实验；决策关注度对梯度平滑的假设有限；注意力回滚与决策关注度在后期时间步的相似性提示其信息可能冗余；基线比较仅涵盖少量基线，缺乏更广泛的基准。

---

## 9. Beyond Motion Copying: Instruction-Guided Character Animation via Instruction Contrast

**arXiv ID:** 2612.15464 | [PDF](https://arxiv.org/pdf/2612.15464v1)

**作者:** Luchao Qi `[一作]` (UNC Chapel Hill), Xue Bai `[通讯]` (Adobe)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Transformer` `Diffusion model` `Contrastive Learning` `Video` `Image` `Text`

提出了一种可在静止图像中以参考视频动作并根据文本指令进行细粒度编辑的动画方法。 通过引入“指令对比”损失，解决了模型在训练中倾向于直接复制参考动作而忽略文本编辑的“参考快捷路径”问题。 基于Diffusion Transformer的Wan‑Animate‑2框架，结合流匹配损失与指令对比损失，完成模型的两阶段微调。 使用约1.6M对视频对与约10k组视频组的3D运动数据（100STYLE、Mixamo、MotionFix等），通过Blender渲染得到多样化的训练样本。 与七个开源模型、商业系统以及自建管线在真实照片+实拍参考集上进行对比，实测编辑成功率达87%，保持参考动作比例84%，整体性能优于现有方法。 在指令与参考动作冲突时模型可能生成不物理的运动，同时模型依赖渲染训练，导致对极端场景或极端姿态的鲁棒性有限。

---

## 10. Knowledge distillation on regression tasks for healthcare time series using neural ordinary differential equations

**arXiv ID:** 2612.14033 | [PDF](https://arxiv.org/pdf/2612.14033v1)

**作者:** Cristian Diaz-Garces `[一作]` (Universidad Industrial de Santander), David Romo-Bucheli `[通讯]` (Universidad Industrial de Santander)

**关键词:** `Machine Learning` `Knowledge Distillation` `Recurrent Neural Network` `Ordinary Differential Equation` `Mixture of Experts` `Time Series` `Biomedical Data`

本文研究了利用知识蒸馏将大型时间序列预测模型（Time-MoE）压缩为轻量级学生模型（LSTM 与 NeuralODE），并提出基于残差分布的 KL 散度损失用于回归任务的蒸馏。 创新点在于：①提出了利用学生与教师残差分布的 KL 散度进行蒸馏的损失函数；②证明 NeuralODE 在医疗时间序列回归中比 LSTM 更适合蒸馏；③在仅使用原始数据 3% 的情况下实现了高精度预测。 使用了 Time-MoE 作为教师模型，LSTM 与 NeuralODE 作为学生模型，蒸馏损失基于残差的 KL 散度，训练采用滑动窗口、批量标准化与 Adam 优化器。 数据集包括：1) 1,752 条医疗相关时间序列的 Times300B 子集；2) 2020-2024 年哥伦比亚多地区 COVID‑19 日常感染数据，用于推理与评估。 通过与 Time-MoE 基础模型、未蒸馏学生模型以及使用鲁棒统计蒸馏方法的对照组比较，发现 NeuralODE‑KL‑d 在 SMAPE、MSE、MAE 上分别比 LSTM‑KL‑d 提升 44.86%、82.45%、95.27%，并在 3% 数据量下达成与 Teacher 相当甚至略优的性能。 局限性包括：NeuralODE 推理时延显著高于 LSTM；仅在 COVID‑19 时间序列上验证，泛化性待进一步测试；未对残差分布的正态性进行严格检验，KL 损失假设近似正态可能不总成立。

---

## 11. Can AI Agents Repair Patient World Models?

**arXiv ID:** 2612.13763 | [PDF](https://arxiv.org/pdf/2612.13763v1)

**作者:** Xinye Yang `[一作]` (University of Colorado Anschutz School of Medicine), Harrison Bai `[通讯]` (University of Colorado Anschutz School of Medicine)

**关键词:** `Machine Learning` `Drug Discovery` `Transformer` `Large Language Model` `World Model` `Biomedical Data` `Time Series` `Sequential`

评估大语言模型编辑器对 ICU 世界模型药物效应的权重修改效果。 引入“已知真理”评估框架，系统检验编辑器在被问问题、未问剂量和所有输出上的表现。 结合权重空间编程、前向推理工具和估计器回放审计等技术。 使用基于模拟 ICU 的多种“world”数据集，包括正常、无效和分级药效。 与参考脚本、微调、路径调整等手段对比，发现仅 4/10 的编辑在加倍胰岛素时达标，但在停药、三倍剂量或未检查输出上普遍失效。 仅限单一事件流模型、跑数少、未覆盖随机剂量偏差等，结果对语言模型的泛化性未验证。

---

## 12. Cotangent Caching: Fast and Certified Many-Cotangent Differentiation for Recurrent Language Models

**arXiv ID:** 2612.15311 | [PDF](https://arxiv.org/pdf/2612.15311v1)

**作者:** Songhe Wang `[一作]` (Pennsylvania State University), David J. Miller `[通讯]` (Pennsylvania State University)

**关键词:** `Machine Learning` `Computational Efficiency` `Recurrent Neural Network` `Large Language Model` `Text`

针对单次前向执行后需计算数千个向量-雅可比积的模型分析工作，提出一种可复用固定原始反向推导（fixed‑primal pullback）的执行引擎，显著降低重构递归状态的开销。 创新点包括：① 将低秩更新递归层的反向传播解析为半可分（semiseparable）结构并一次性编译为密集矩阵乘法；② 采用图无关、层主扫描（layer‑major sweep）一次性传递 512 维共轭梯度，避免传统反向图重构；③ 设计三层次验证协议（bitwise, pre‑cast core, end‑to‑end noise）保证推导结果与原实现保持估计器一致性。 使用技术：固定原始反向推导、半可分低秩更新结构、批量 GEMM 计算、图无关层主调度、分层验证协议、PyTorch 2.7 + Triton 核心、NVIDIA H200 GPU 的 bf16/TF32 流程。 实验数据集：WikiText‑103 固定长度 128 的 50 条 prompt；模型包括 Qwen3.5‑4B、Qwen3.6‑27B、DeltaNet‑1.3B、GLA‑1.3B、RWKV‑7。 比较方法：与官方参考实现、最优估计器保持回放（tuned replay）以及融合训练后向（fused training backward）进行对比。结果：27B 上单 prompt 512 cotangent 提取耗时从 336.1 s 降至 83.6 s，获得 4.0× 加速；对比最优回放实现提升 1.25×–1.40×；在 50 条 prompt 上平均 79.32 s，约 1.4× 超过回放；算力底线 49.5 s。 局限性：仅在单卡 H200 上验证，固定 GEMM 形状和 bf16/TF32 设定；缓存占用 75.6 GiB，需在更小显存 GPU 上分区；只针对 prompt 局部、单设备差分；对多模型/多任务的通用性与扩展性仍待进一步评估。

---

## 13. Larynx segmentation in mid-sagittal speech production real-time MRI

**arXiv ID:** 2612.14291 | [PDF](https://arxiv.org/pdf/2612.14291v1)

**作者:** Yubin Zhang `[一作]` (University of Southern California), Shrikanth Narayanan `[通讯]` (University of Southern California)

**关键词:** `Computation and Language` `Segmentation` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

研究了使用 Mask2Former 对中矢面实时 MRI 进行声门腔分割与分析，并展示其在汉语声调产生中的时空动力学。 主要创新在于提出结合监督学习与半监督精细化的管道，证明每个受试者约 33–79 张标注即可获得可接受性能，并揭示半监督在低/中标注量下的有限提升。 采用 Mask2Former 预训练于 COCO 的 ResNet-50 主干，并实现 Mean Teacher 风格的半监督精细化，配合数据增强与 EMA 训练。 使用 0.55T 低场实时 MRI 语音数据，包含 6 名受试者的 794 张标注样本和 14,456 张未标注样本，涵盖普通话、粤语、约鲁巴语等声调语言。 与全监督基线相比，在 25%–60% 标注比例下半监督提升 AP/Dice 分别约 5–10%；在 100% 标注时两者差距不大，整体 Dice 最高达 0.861（声带），AP 最高 0.527（声带），表现优于传统 U‑Net/Mask R‑CNN。 限制在于半监督提升有限且在极少标注条件下可能下降，且对较小、形变大结构（如窦室、声门）分割仍不理想，需更多高质量标注和更强的鲁棒算法。

---

## 14. Artisan3D: Reconstructing 3D Indoor Scenes with Agents that Disambiguate Geometry, Materials, and Lighting

**arXiv ID:** 2612.14445 | [PDF](https://arxiv.org/pdf/2612.14445v1)

**作者:** Yu Fu `[一作]` (University of California San Diego), Manmohan Chandraker `[通讯]` (University of California San Diego)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Image` `Point Cloud`

设计并实现了一套Agentic系统Artisan3D，能够从稀疏多视角图像中重建可编辑的室内三维场景，解析几何、材质和光照。 创新点在于将可适应的规划、案例技能、专门的几何/材质/光照工具以及多维度验证模块结合起来，使得Agent能够针对每个区域的观察自适应决策，解决传统方法中固定先验导致的多重不确定性。 采用VLM（Claude）驱动的多智能体规划框架，Blender+自定义工具进行物理操作，diff渲染/拟合实现材质与光照估计，深度/法向估计，PSNR/SSIM/LPIPS等评估指标，并通过视觉语言模型进行差异描述。 使用10个室内场景，其中5个合成（来自Hypersim和Bitterli）和5个真实手机拍摄场景，并利用VGGT-Ω、MoGe-2、MVInverse等方法生成相机、深度与初始材质信息。 与IRIS、IIF、LiteReality-Agent、Claude+Blender等基线对比，在歧义消除、编辑效果、以及在测试视角的重渲视图（LPIPS、DISTS、DreamSim等感知指标）上表现最佳；在编辑任务中误差最小，用户研究也表明首选。 主要局限在于案例技能和工具是人工手工编写的，需大量人工维护，未来可考虑自动学习与演化以降低人工成本。

---

## 15. Can Vision-Language Models Read Weather from Public Traffic Cameras? A Repeated Evaluation on Traffic Feeds

**arXiv ID:** 2612.13925 | [PDF](https://arxiv.org/pdf/2612.13925v1)

**作者:** Babita Babita `[一作]` (University of Tennessee), Charles Cao `[通讯]` (University of Tennessee)

**关键词:** `Computational Engineering, Finance, and Science` `Autonomous Driving` `Classification` `Recognition` `Transformer` `Vision Language Model` `Prompt Engineering` `Video` `Benchmark`

对三种大规模视觉‑语言模型在低分辨率公共道路摄像头视频上进行受控评估，固定帧、提示、五次重复跑，测量准确率、错误类型、置信度、可解析性等指标。 创新点包括：①在固定摄像头场景下统一框架评估模型差异；②使用一次性六帧抽样和零射prompt；③报告模型在同一输入下的运行一致性与错误模式；④将评估结果与两种基准（开发转移多数与内部多数）对比，并提供覆盖率与选择性准确率。 技术手段：使用 Qwen3‑VL‑235B‑Instruct、Gemini 3.8 Flash 与 Claude Sonnet 5 三大 VLM；零射、JSON 结构化输出；六帧抽样、SHA‑256 哈希保证帧一致性；五次重复请求；严格的 JSON 解析与错误计数。 数据集：Tennessee DOT 公共交通摄像头共七台摄像头，在 2026 年 8 月收集 67 条 10–20 分钟视频（总时长 11.3 h），解析为 402 帧，手工标注雨条件、灯光、路面、能见度、车流五个属性；按摄像头划分 dev（18 条）与 test（49 条）。 评估方法：对每个属性计算准确率、宏观 F1、覆盖率、选择性准确率，比较两基准。结果显示：路面属性在测试集上达到 89%（高于 51% 基准）；灯光仅 98% 但大部分为白天样本；雨三类准确率仅略高于多数类；能见度与车流受标签不匹配影响；不同模型在雨检测、降雨强度判定上错误模式不同，且模型间的差异往往落在单次运行波动范围内。 局限性：仅来自单一城市单一月份，无雪雾；测试集多为白天；标注单一标注者，无交叉验证；使用单一六帧抽样与单一 prompt，无法评估更细粒度视频流；无法检测 heavy rain，导致该类别始终为空；缺乏夜间与不同光照条件的摄像头；评估结果依赖特定摄像头视角与人工标签。

---

## 16. Graph-Coupled Cyber-Operations Planning: A Colored Petri-Net Planner over a Property-Graph Operational Memory

**arXiv ID:** 2612.15265 | [PDF](https://arxiv.org/pdf/2612.15265v1)

**作者:** Kristina Bodeman `[一作]` (Naval Postgraduate School), Marko Orescanin `[通讯]` (Naval Postgraduate School)

**关键词:** `Cryptography and Security` `Optimization` `Explainability and Interpretability` `Large Language Model` `Graph` `Text`

研究了 SPELL 系统中基于颜色 Petri 网和属性图的规划与操作内存子系统，设计了可检视的能力令牌接口，并通过离线与有限诊断实验评估其组件功能。 创新点包括：①将观察结果与计划需求通过类型化能力令牌耦合；②证明了绑定保真与类别闭包的理论性质；③提出离线类别抽象搜索和有限模型诊断方法，提升可解释性与可验证性。 采用了颜色 Petri 网、Neo4j 属性图、LLM（GPT‑4o、Qwen、Gemma）进行文本到令牌的提取与规划；使用结构化解析、离线类别闭包、逆向链路枚举等算法实现规划与检查。 使用的数据集包括：人工构造的 24 个有限诊断案例、19 个手工决策点、AutoPenBench 访问控制实验记录，以及基于 LLM 的多轮实验数据。 通过与枚举器对比评估 LLM 在规划一致性、可解性与可读性等指标，LLM 在规划一致性上低于枚举器；在提取、协调与目标提取任务中，GPT‑4o 与 Qwen 表现优秀，Gemma 较弱；总体指标未能证明完整系统性能或边界可扩展性。 局限性：仅在离线或有限案例下验证，缺乏实时执行与时效性验证；未证明完整性与死锁自由；LLM 与真实目标匹配度不足；未评估大规模部署下的内存、能耗与延迟等系统级指标。

---

## 17. Multi-Reference Steering of Frozen Image Generators via Learned Feedback and Spatial Composition

**arXiv ID:** 2612.14843 | [PDF](https://arxiv.org/pdf/2612.14843v1)

**作者:** Mahdi Safari `[一作]` (Amirkabir University of Technology), Zahed Rahmati `[通讯]` (Amirkabir University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Graph Neural Network` `Diffusion model` `Image`

本文提出了两种基于冻结扩散生成器的多参考照片引导方法，分别是利用相对预测差异的学得反馈控制器和无训练的单图像组合规则，用以实现多物体场景的精准合成。 创新点在于将不同参考照片对同一采样状态的预测差异（字段）作为控制信号，首次训练图神经网络实现闭环反馈，并通过空间掩码和固定权重规则实现无训练单图像组合。 使用技术包括FLUX.2-klein-base-4B扩散模型、基于差分字段的控制、图神经网络（带GRU）与响应模型、DINOv2小模型的特征提取与匹配头，以及注意力掩码与共享背景权重的空间分配。 实验数据集主要来自DreamBooth公开数据集（机器人、背包、茶壶、鸭子等物体照片）以及LAMIC数据集中的多种物体组合。 与传统联合条件（native joint conditioning）和公开方法如LAMIC、regional fusion比较时，学得反馈在无布局输入时平均弱匹配分数从0.51提升至0.74（重启后可达0.90），单图像组合在四场景实验中成功率为8/8，明显优于LAMIC的0/8；两种方法均保持相同或更高的场景完整性。 主要限制包括计算开销高（学得反馈需约6倍模型调用，单图像组合需9倍）、对照片数量和布局的依赖（单图像组合需预先给定盒子），以及在极端场景或多物体高重叠时可能仍出现缺失或误合成。

---

## 18. Beyond Physiological Feedback: A Closed-Loop Heart-Rate-Adaptive Humanoid Robot Pacer for Exercise Regulation

**arXiv ID:** 2612.14487 | [PDF](https://arxiv.org/pdf/2612.14487v1)

**作者:** Jinghao Huang `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Dengbo He `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series` `Biomedical Data` `Electrocardiogram`

开发了一种闭环心率自适应类人机器人节奏引导系统，利用ECG实时监测并将心率误差转换为机器人速度指令，使跑者通过跟随机器人实现精准节奏控制。 创新在于将实时生理反馈直接映射为可跟随的物理节奏参考，弥补了传统数字反馈的“反馈-行动”缺口，并显著降低跑者的认知负荷。 采用心电感知、基于人群平均心率‑速度模型的PI控制、SONIC全身控制框架的强化学习低层策略，以及机器人运动指令生成与跟踪。 通过对16名参与者在400米跑道上的现场双条件（自我调速 vs 机器人调速）实验数据进行收集与分析，参照人群平均HR‑speed模型。 与智能手机自我调速方案比较，机器人调速使目标心率区间停留时间提升23.1%，区间RMSE降低4.89 bpm，且心率过冲显著减少；认知负荷降低1.69分，沉浸感与系统可接受度差异不显著。 局限包括仅实现纵向心率控制且转向由实验者手动完成、受试者样本量小、任务单一且短时、未考虑个体化模型与长期训练、机器人追踪误差与安全性未充分评估。

---

## 19. MM-PET-AI: Unified Whole-Body Lesion Segmentation across FDG, DOTATATE, and PSMA PET/CT

**arXiv ID:** 2612.13994 | [PDF](https://arxiv.org/pdf/2612.13994v1)

**作者:** Haoyue Zhang `[一作]` (National Institutes of Health), Stephanie Harmon `[通讯]` (National Institutes of Health)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Multimodality` `Positron Emission Tomography` `Computed Tomography`

本研究提出并实现了MM-PET-AI，一种能够在单一模型中完成^18F-FDG、^68Ga-DOTATATE和^18F/^68Ga-PSMA PET/CT全身病灶分割的统一框架，且在推理时无需示踪剂标签或解剖掩模。 创新点包括：①通过双编码器异构Vision Transformer（PET与CT分别采用不同维度的ViT）实现跨模态上下文交换；②加入PET局部卷积分支以补偿ViT 16³体素的空间细节缺失；③在训练中使用解剖伪标签、扫描级病灶存在、示踪剂分类等多任务监督，强化解剖与功能信息的融合；④通过组件化补丁采样与小病灶细化训练显著提升对小病灶的检测。 技术实现主要包括异构PET/CT ViT编码器、双向跨模态上下文适配器、PET局部卷积分支、共享UNETR解码器、结构感知损失、解剖监督、示踪剂分类头以及小病灶细化辅助头。模型采用从零开始训练的方式，随后进行两阶段的小病灶微调。 使用了2814张来自NIH公开与多机构的PET/CT扫描，覆盖12种肿瘤类型，训练集1832张、验证集450张、测试集532张；外部验证使用DEEP-PSMA（200张）和QIN-Breast（99张）数据集。 与3D U-Net、ResU-Net、UNETR、SwinUNETR以及nnU-Net等单编码器基线比较，MM-PET-AI在内部测试集的DSC为0.602、IoU为0.510，扫描级敏感度0.890、特异度0.742、精确率0.913；在DEEP-PSMA和QIN-Breast外部验证中，DSC分别达到0.642和0.564，均优于nnU-Net。 主要局限包括：示踪剂分类在未见数据中的泛化性能不佳（外部数据准确率仅49%）；不同示踪剂样本分布不均，DOTATATE样本极少；小病灶微调后假阳性略增（每扫描约+0.93个FP）；未与独立示踪剂专用模型进行匹配对比，难以量化共享训练的绝对优势。

---

## 20. SEAL: A Single-Event Architecture for In-Sensor Visual Localization

**arXiv ID:** 2612.14425 | [PDF](https://arxiv.org/pdf/2612.14425v1)

**作者:** Ryan Hou `[一作]` (University of Michigan), Georgios Tzimpragos `[通讯]` (University of Wisconsin-Madison)

**关键词:** `Hardware Architecture` `Pose Estimation` `Object Tracking` `Computational Efficiency` `Optical Flow` `Simultaneous Localization and Mapping` `Image` `Video`

在图像传感器内部实现关键点检测与跟踪的架构SEAL，实现了从像素阵列到主机处理器的端到端低能耗、低延迟视觉定位； 创新点在于使用基于延迟编码的赛道逻辑（race logic）替代传统ADC，单线单事件的数字时序处理，以及将关键点检测与跟踪完全迁移至传感器内部，显著压缩数据量； 主要技术包括：ATC（Analog‑to‑Time Converter）实现延迟编码；赛道逻辑的时间运算（FA、LA、D、I）实现去噪与边缘提取；二值化边缘和三元滤波量化的GFTT与金字塔LK光流；以及基于FPGA验证的全系统实现； 使用EuRoC UAV数据集评估定位精度，并在HD1K高帧率数据集上评估跟踪误差； 与软件基线、Navion、RoboVisio等现有加速器相比，SEAL在关键点检测与跟踪上实现了16–61倍的延迟缩短、7倍的能耗降低，并在全系统层面将能耗下降1.5倍、延迟下降至0.8 ms，数据量压缩>99%； 局限性包括：目前阈值固定，缺乏动态阈值调节；依赖于固定的光照与运动场景；赛道逻辑的实现受制于时钟同步与时序可靠性，且对极低噪声环境的鲁棒性仍待验证。

---

## 21. CMA-MAPPO: Integrating Covariance Matrix Adaptation Evolution Strategy with Multi-Agent Proximal Policy Optimization for enhanced exploration in sparse-reward environments

**arXiv ID:** 2612.14101 | [PDF](https://arxiv.org/pdf/2612.14101v1)

**作者:** Amir Hossein Khatami `[一作]` `[通讯]` (K N Toosi University Of Technology), Amir Hossein Khatami (K N Toosi University Of Technology)

**关键词:** `Neural and Evolutionary Computing` `Reinforcement Learning` `Optimization` `Sequential` `Benchmark`

提出了一种新型的两循环混合框架CMA-MAPPO，结合了多智能体PPO与CMA-ES，用于解决稀疏奖励、动态多智能体环境中的探索与协作问题。 核心创新在于将CMA-ES用作初始状态的自适应课程学习器，形成双循环结构；引入基于身份嵌入的共享策略和双重评估器，配合 agent 选择性更新与评估偏差防护。 采用多智能体PPO（MAPPO）+共享网络+身份嵌入+局部与联合状态评估器；外循环使用CMA-ES进行初始状态分布优化；结合 70/30 课程混合与离线评估。 在六个人工设计的连续优化基准（Deceptive Landscape、GMPB Extreme、Noisy Schwefel Dynamic、Rapid Peaks、Rotated Rastrigin Extreme、Shifting Optima Extreme）上，维度从3到100进行实验。 与MAPPO、IPPO、MAPPO-RND、ALP-GMM、GoExplore-Restart、MERL、CMA-ES、DE等八个最先进基线对比。实验结果显示CMA-MAPPO在所有基准上平均排名1.0，Friedman检验 p<0.001，Win/Tie/Loss 记录 48/0/0，显著优于传统RL和进化算法，尤其在具有欺骗性和动态变化的环境中。 局限包括：高维度下 CMA-ES 的计算开销较大；课程混合比例固定，未针对不同任务自适应；身份嵌入维度有限，可能不足以表达复杂角色；缺乏多目标/约束问题的处理；理论收敛性分析不足；仅在合成基准上验证，缺乏真实世界案例。

---

## 22. GeoAuto: Output-Level Geometry Supervision for Driving VLAs

**arXiv ID:** 2612.15210 | [PDF](https://arxiv.org/pdf/2612.15210v1)

**作者:** Feng Qiao `[一作]` (Xpeng Motors), Hang Zhang `[通讯]` (Xpeng Motors)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Mixture of Experts` `Reinforcement Learning` `Image` `Video` `Point Cloud` `Benchmark`

本文提出 GeoAuto，一种在训练阶段通过输出层监督的视觉语言动作模型，使其在不依赖额外传感器的情况下学习 3D 几何信息，从而实现 camera‑only 的驾驶规划。 创新点在于将几何监督转为输出层目标（点图、无类别占据体积与场景流），让 VLM 在自身视觉令牌中编码度量 3D 结构，并在推理时移除几何头，实现零额外延迟与内存消耗。 使用的技术包括 Mixture‑of‑Transformers 结构、Qwen3‑VL 视觉语言模型、三头几何预测（点图、占据体积、场景流）、基于流匹配的行动解码以及 Flow‑GRPO 强化学习微调。 数据集方面，作者在 nuScenes、Bench2Drive 与 NAVSIM 三个基准上训练与评估，目标构建结合 LiDAR 与 VGGT‑Ω 伪深度。 与现有输入级/特征级几何注入方法对比，GeoAuto 在无 ego 状态下 nuScenes L2 错误降低至 0.489 m、碰撞率 0.03%，在 Bench2Drive 获得最高 79.69 的 Driving Score；同时保持与基线相同的推理延迟与内存。 局限性包括：需要在训练阶段构建精细的几何标签、对视觉编码器的完整训练要求、以及在非驾驶场景或更复杂动态环境下的泛化性待验证。

---

## 23. FociAgent: A Vision-Language Agent that Answers Whole-Slide Requests with Pixel-Grounded Programs

**arXiv ID:** 2612.14475 | [PDF](https://arxiv.org/pdf/2612.14475v1)

**作者:** Runxuan Tang `[一作]` (National University of Singapore), Xiangyu Zhao `[通讯]` (Monash University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Vision Language Model` `Agentic AI` `Large Language Model` `Image` `Text` `Multimodality` `Biomedical Data`

提出一种全切片视觉推理框架：将自然语言请求转化为可执行程序，并在经过验证的像素级证据上运行程序，返回答案及其对应的分割掩码。 创新点在于：① 使用视觉‑语言规划器将请求映射为程序，解耦意图理解与像素测量；② 通过可插拔工具链与层次化验证器、期望 Dice 优化与风险控制实现高可信度的病灶选择；③ 价值信息调度策略在有限预算下最大化验证收益；④ 通过程序执行实现对不同请求类型的统一、可解释处理。 关键技术包括：Qwen3‑VL‑8B 作为规划器与验证器骨干（LoRA 微调）；多尺度视觉工具（DeepLabV3、Phikon‑v2、SAM2.1）生成候选病灶；梯度提升树与校准后期判决结合的工具置信度；VLM 验证器的对数似然融合；期望 Dice 的分数优化与基于 conformal 的阈值控制；价值信息公式实现优先级排序。 使用的公开数据集：CAMELYON16/17（节点转移、像素级注释），以及跨器官数据集——PANDA（前列腺）、IMP‑CRS‑2024（结直肠）、BRACS（乳腺）和 PAIP 2019（肝脏），用于评估跨医院、跨组织的泛化。 与基线对比：对 546 条请求（含未见表述）的整体准确率为 74.5%，显著高于仅使用 VLM 的 33–44% 以及仅调用分割器的 61–68%；在 CAMELYON 训练/测试集上，Dice 在所有分割器上提升 9–12 点，误检面积下降 30–70%；在跨器官实验中，冻结规划器仍能超过代码代理 12–45 点，表明框架具备强泛化能力。 局限性：① 依赖高质量像素级注释与多尺度工具，缺少时性能受限；② 验证器与选择阈值需在目标组织上重新校准；③ 计算量大（≈3 分钟/切片，需 GPU）；④ 仍对极小病灶（< 0.2 mm）召回率略低，且未充分验证对不同病理学语义（如细胞级别描述）的适用性。

---

## 24. A Multifaceted Evaluation Protocol for Training-Free Open-Vocabulary Segmentation

**arXiv ID:** 2612.14218 | [PDF](https://arxiv.org/pdf/2612.14218v1)

**作者:** Tianyi Chen `[一作]` (University of Wisconsin--Madison), Xiao Luo `[通讯]` (University of Wisconsin--Madison)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Vision Language Model` `Diffusion model` `Image` `Benchmark`

提出了一套固定协议的训练无监督开词汇分割基准，评估模型在四个维度（效果、词汇鲁棒性、跨数据集性能与效率）下的表现。 创新点在于：①将密集映射、VFM 辅助、扩散原型与提案命名等多类训练无监督方法统一到同一输出契约下；②设计大词汇扩展与基于真实标注的诊断指标（ZIoU、MCMR 等）揭示误差来源；③在同一协议下对效率与性能进行耦合分析，突出方法差异。 使用的技术主要包括：CLIP/SigLIP 视觉语言模型、DINOv2、SAM/SAM2、GroundingDINO、FreeDA 等预训练模型；统一输出适配器与阈值设定；固定推理配置与 Prompt 模板。 采用的公开数据集包括 PASCAL VOC-20、PASCAL Context-59/459、ADE20K-150/847、COCO-Stuff-171。 对比了 17 种训练无监督方法（如 CorrCLIP、FreeDA、SAM+CLIP、SCLIP 等）与训练模型 SAN；结果显示 CorrCLIP 在四个紧凑词汇上的平均 mIoU 达 49.22%，但在词汇扩展、跨数据集及效率方面表现不一，FreeDA 在大词汇下略优，提案命名在 VOC-20 上表现突出。 局限性包括：①仅评估公开预训练模型且不允许对目标数据微调；②大词汇实验仅通过添加同义词/稀有类进行扩展，未覆盖极端多样化语义；③诊断指标仍无法完全区分定位与命名错误；④在不同硬件环境下的效率结果可能不具普适性。

---

## 25. QUASAR: Query-Adaptive Sparse Attention with Recovery for Video Generation

**arXiv ID:** 2612.14231 | [PDF](https://arxiv.org/pdf/2612.14231v1)

**作者:** Jingru Li `[一作]` (Moore Threads AI), Zhi Chen `[通讯]` (Moore Threads AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Video`

本文提出一种可查询自适应稀疏注意力框架 QUASAR，用块级相关性评分和 Top‑K 规则挑选 KV 块进行精确计算，并通过恢复（Recovery）将未计算块的贡献恢复到注意力输出，从而显著降低视频生成中的注意力计算瓶颈。 创新点在于：①统一的块相关性评分与 Top‑K 选择可适用于全域或外部候选集，保证候选覆盖并可离线评估；②可控的恢复粒度（从 per‑query 到 per‑block），通过块摘要实现高效的未选块补偿；③提供候选覆盖、选择变更与恢复误差的理论上限，便于在不同模型、后端和硬件上进行性能与质量权衡；④在单一框架下实现与多种稀疏注意力后端（FlexAttention、Block Sparse、Magi、FA4）和多种模型（Wan2.1、MiniMax‑H3、B200）的无缝迁移。 主要技术包括：块级平均查询/键投影计算相关性评分；Top‑K 选取与候选集裁剪；恢复模块利用块摘要（均值键、累计值、有效 token 计数）在统一归一化下合并未选块贡献；理论分析提供候选覆盖定理、选择变更边界、恢复误差分层上界；后端对接接口实现与不同稀疏注意力实现的解耦。 实验使用的主要数据集是 Wan2.1 生成的视频（480p、720p）以及 MiniMax‑H3；在不同硬件平台（NVIDIA H200、B200）和不同后端（FlexAttention、Block Sparse、Magi、FA4）上进行评估。 与 Dense 以及多种现有稀疏注意力方法（DraftAttention、XAttention、PISA、SVG‑EAR、Sol‑Attn 等）进行对比。结果表明，QUASAR 在 720p 上可达 2.41× 的端到端加速，AVG5 仅比 Dense 差 0.0053；在 480p 上可达 1.54× 加速，AVG5 差异不到 0.004；在多种后端、模型与硬件上均保持相近或更优的速度与质量，且恢复机制能在不同稀疏度下进一步提升质量。 局限性包括：①恢复过程仍需要额外的块摘要计算，若块尺寸过大或键/值统计不稳定，恢复误差可能增大；②需要对候选集的相关性评分进行离线评估，某些极端结构或动态场景下评分误差可能导致候选覆盖不足；③在极高稀疏度（>90%）时，恢复误差与选块误差可能累积，质量下降；④当前实现主要针对视频生成任务，对其他任务的通用性与训练时的自适应调优仍需进一步验证。

---

## 26. High-Probability Global Convergence of Stochastic PPO-Clip with Regularized Policy Objectives

**arXiv ID:** 2612.14570 | [PDF](https://arxiv.org/pdf/2612.14570v1)

**作者:** Qiming Dai `[一作]` (Peking University), Zaiwen Wen `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Reinforcement Learning` `Tabular`

本文针对折扣有限MDP中的表格softmax策略，提出并分析随机PPO-Clip算法，给出高概率最后迭代收敛保证，并在前向KL及强制f-散度正则化下统一处理采样误差、数据重用与优势估计偏差； 创新点在于将局部Polyak‑Łojasiewicz（PL）几何与随机路径包含相结合，构建统一的随机收敛框架；同时覆盖随机重排和新鲜采样两种常见采样策略，并给出样本复杂度与渐近收敛分析，实验验证误差机制。 主要技术包括：局部光滑性与PL不等式、路径升序分析、随机收敛框架、随机重排与马尔可夫链采样、几何周期滚动平均（GH）估计、以及自举实验验证。 实验使用12个有限MDP（每个多种种子）进行随机重排与新鲜采样实验，并在30个MDP上进行优势偏差敏感性研究，全部采用固定GH估计。 通过对比随机重排与新鲜采样的收敛速度、误差尺度及终端误差，实验结果与理论预测一致，收敛率随样本大小、步长、重排次数呈现预期的幂律关系。 局限性包括：仅适用于表格softmax策略；正则化仅覆盖前向KL及强制f-散度，未涵盖反向KL或非强制正则；未考虑神经网络策略与联合更新的actor‑critic；依赖已知问题参数的常数，缺乏自适应或更通用的分析。

---

## 27. WOLF: Monocular Visual-Wheel Odometry with SE(3)-Lifted Wheel Motion using Foundation Model-based Ground Surface Estimation

**arXiv ID:** 2612.14306 | [PDF](https://arxiv.org/pdf/2612.14306v1)

**作者:** Hyunho Song `[一作]` (Seoul National University), Ayoung Kim `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Pose Estimation` `Depth Estimation` `Autonomous Driving` `Simultaneous Localization and Mapping` `Convolutional Neural Network` `Image` `Video` `Time Series`

提出一种结合单目视觉与车轮里程计的定位系统WOLF，利用测得的地面表面信息对轮子运动进行SE(3)提升； 创新点在于：①使用基于B-spline的连续地面法向场与前视距离关联；②将该场的导数直接作为轮子预积分的滚转-俯仰约束；③通过look‑ahead关联解决相机与轮子位置与时间的不对齐； 核心技术包括：单目深度预测（Metric3D或DA3）、B-spline地面法向场建模、SE(3)轮子预积分、滑动窗口优化以及深度置信度加权； 实验使用Complex Urban Dataset（含磁性转角编码器和高精度地图）和MSC RAD4R Dataset（农村、夜间等多场景）； 与SOTA VIO/VIWO基线（VINS‑Mono、PL‑VIWO、VIW‑Fusion等）以及同一后端下不同轮子模型（平面、平坦、ROSE）比较，WOLF在多数序列中实现了最低平移误差，垂直误差平均下降18.3%，且在实时下保持12–20Hz； 局限性包括：依赖于单目深度预测的精度，深度模型推理耗时对低功耗平台有挑战；在几乎平坦路面上提升不显著；对极端光照或遮挡环境下的地面检测鲁棒性仍待进一步验证。

---

## 28. Fused LiDAR-Altimeter Hazard Segmentation for Europa Landing Under Radiation-Degraded Sensing Conditions

**arXiv ID:** 2612.14082 | [PDF](https://arxiv.org/pdf/2612.14082v1)

**作者:** Lachlan Downs `[一作]` (University of Sydney), Mehala Balamurali `[通讯]` (University of Sydney)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Point Cloud` `Physics Related`

本文构建并评估了一套融合 LiDAR 与雷达测高的地形危险分割流水线，实现了欧罗巴海绵地形的自动着陆点选择。 主要创新在于使用物理推导的绝对阈值进行危险标注、在仿真中引入辐射导致的 LiDAR 噪声与像素缺失模型，以及通过神经符号决策层动态调整信任并在模型不一致时自动放弃，提升了在强辐射环境下的安全决策。 使用了 Gazebo/ROS2 进行传感器仿真、fBm 方法对 Europa 数字高程模型进行细化、U‑Net 进行三类分割训练、辐射噪声模型以及神经符号规则引擎。 采用 NASA/USGS Europa 控制数字高程模型，并通过校准的分形布朗运动提升至 1–4 m/像素分辨率，最终生成约 345,000 张采样图像。 通过比较 LiDAR 单通道模型 A 与 LiDAR+测高模型 B 在 0–300 krad(Si) 辐射剂量下的 mIoU，发现模型 B 在最高剂量下仍保持约 0.228，而模型 A 降至 0.142，差距从 +0.022 逐步增大至 +0.086，验证了雷达融合在辐射退化中的优势。 局限在于目前仅在两种地形样本上训练和评估，缺乏安全标记的辐射级别样本；未来需在全部 23 块地形上扩展训练、验证决策层在真实输出上的表现，并进一步优化标注与决策阈值。

---

## 29. WaferSim: Exploiting Wafer-Scale Spatial Architectures for Massively Parallel RTL Simulation

**arXiv ID:** 2612.14096 | [PDF](https://arxiv.org/pdf/2612.14096v1)

**作者:** Soheil Gholami Shahrouz `[一作]` (University of Toronto), Vaughn Betz `[通讯]` (University of Toronto)

**关键词:** `Hardware Architecture` `Computational Efficiency`

在本文中，我们将周期级RTL仿真映射到Cerebras第二代晶圆级引擎（WSE‑2），通过在晶圆网格上为每个寄存器或存储块分配一个处理单元（PE），实现全周期并行仿真； 其创新点在于将仿真映射问题转化为FPGA布局与布线问题，直接复用VPR工具，避免了传统FPGA综合与多FPGA划分的长编译时间，并在WSE‑2上实现大规模空间并行； 核心技术包括：RTL→CIRCT→Arc IR抽象化、使用VPR进行PE的放置与路由、生成CSL代码并在WSE‑2上部署、以及基于波前网络的多路复用通信； 实验使用四个开源设计（fft‑2048、Bitcoin Miner、Conv2D、MonteCarlo），涵盖从DSP到大规模并行计算的多种典型工作负载； 与单线程Verilator以及基于Vivado的FPGA仿真比较，WaferSim在Verilator上实现2.79×–18.53×的速度提升，并在FPGA仿真与Verilator之间位于中间；编译时间方面，WaferSim比Verilator慢但比Vivado快1.5–276×； 局限性包括：单PE 48 KB本地内存限制导致大存储块难以映射；PE间工作负载不均衡导致同步瓶颈；VPR的路由和多线程编译仍占主导时间；未来工作将聚焦PE内部分配、内存分片与路由优化。

---

## 30. Text-to-Image Diffusion Distillation with Conditional Attraction and Marginal Repulsion

**arXiv ID:** 2612.14481 | [PDF](https://arxiv.org/pdf/2612.14481v1)

**作者:** Lu Wang `[一作]` (Zhejiang University), Defang Chen `[通讯]` (UC Berkeley)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Knowledge Distillation` `Diffusion model` `Score-based Model` `Image` `Text` `Multimodality`

提出 CAMR 框架，实现少步文本到图像生成，兼顾教师指导与样本反馈，消除辅助扩散模型与多样本需求 创新点在于将吸引力保持为条件引导，同时将排斥力改为对跨条件的边缘分布的排斥，使用 FIFO 队列实现生成器边缘估计 采用分布匹配蒸馏、教师条件-无条件得分差、两种特征表示（统计均值/方差和 DINOv2‑CLS 编码）以及停止梯度回归更新 在 SD3 系列模型（SD3 Medium、SD3.5 Medium、SD3.5 Large）上使用 JourneyDB 50k 的带配对图像与文本进行训练，评测 MS‑COCO、HPSv2.1 与 DrawBench 与 DMD2、Decoupled DMD、FSF‑DMD、PCM、Turbo 等基线对比，CAMR 在 4 步生成下实现约 5× 的训练速度提升，同时在 PickScore、ImageReward、CLIP Score 与 HPSv2.1 上取得最高或同等性能，CFM 也保持教师级别 局限在于仍需配对的 prompt‑image 数据，缺乏无真实数据的全自动方案，且对边缘排斥机制的理论解释仍待深入

---

## 31. Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets

**arXiv ID:** 2612.14317 | [PDF](https://arxiv.org/pdf/2612.14317v1)

**作者:** Jie Jin `[一作]` (Adventists AI), Yu Yao `[通讯]` (University of Sydney)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Audio`

在固定训练预算下，研究评估不同语音生成目标的可写性，并实现基于语音LLM输入嵌入的全双工语音对话系统。 提出“可写性”（writability）指标，证明语音LLM编码器空间比语义/编解码器 token 更易生成，并展示连续 latent 更易写的现象。 采用自回归 350M 生成模型、Qwen3-ASR 编码器、CosyVoice3 生成器、HiFT vocoder、LLM 读取器，并与 Whisper、Qwen2-Audio、Kimi-Audio 进行对比。 使用多语种（中英日）对话与阅读语料、教师 TTS 数据、公开语音集合（ESD、VoxCeleb、FLEURS）以及少量商业 TTS 语音。 通过 CER/WER、独立 ASR 评测和听力测试比较；语音LLM编码器写入误差 +0.4–0.8，语义/编解码器 +1.9–2.9；全双工系统首音频 0.24s，生成 CER 2.6%。 受限于单一模型规模、单一预算、单一内容指标；未对更大模型/多预算、更多目标和更长句子进行验证，情感/语调控制效果有限。

---

## 32. CompActAD: Composition-Activated Nearest-Neighbor Matching for Language-Free Few-Shot Visual Anomaly Detection

**arXiv ID:** 2612.14091 | [PDF](https://arxiv.org/pdf/2612.14091v1)

**作者:** Thomas Lai `[一作]` (McGill University), Narges Armanfard `[通讯]` (McGill University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Image` `Benchmark`

提出了一种语言与训练无关的少量样本异常检测方法CompActAD，通过将图像划分为视觉词袋并结合贴近邻匹配来同时捕捉结构和逻辑异常。 创新地将局部贴近邻与全局视觉词组成分离，并设计了组合激活门，使得逻辑异常可在无分割模型、无语言先验的情况下被识别。 使用冻结的DINOv2 ViT-g/14提取多层patch特征，k‑means聚类得到视觉词，采用余弦最近邻与直方图距离计算异常分数，并以参考样本自校准与Softplus门控组合。 在AnomalyAgent benchmark（包含MVTec‑AD、LOCO、HeadCT、LAG、Kaputt）以及工业数据集VisA上进行评测。 与多种基线（PatchCore、WinCLIP+、AnomalyAgent、训练型AprilGAN/InCTRL以及语言无关方法SPADE等）比较，在k=2/4时均取得最高的AUROC/F1‑max，四拍AUROC 79.83%、F1‑max 80.30%，超过基准4.4%与0.7%。 由于对参考样本的校准，在混合物品类（Kaputt）上表现略逊；且目前仅支持图像级别检测，未扩展到像素级或跨模态。

---

## 33. Rare but Sufficient: Extremely Sparse Native Supports in Frozen Vision Representations

**arXiv ID:** 2612.14001 | [PDF](https://arxiv.org/pdf/2612.14001v1)

**作者:** Anghong Du `[一作]` (University of Birmingham), Le Zhang `[通讯]` (University of Birmingham)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Convolutional Neural Network` `Contrastive Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

研究冻结视觉模型原生特征通道的稀疏支持，寻找在极端稀疏下仍能保持大部分分割性能的通道集合。 发现稀疏的原生支持可以在仅使用1%~3%通道的情况下保留95%+完整模型的Dice，并且这种高性能支持不是唯一的，揭示了冻结表示中高度结构化但非唯一的稀疏信息。 使用冻结的DINOv3/2 ViT特征、U‑Net/Transformer等解码器，结合Dense‑STG与Patience‑Annealed Backward Feature Elimination (PA‑BFE)进行通道选择，并用新解码器从零训练评估。 实验数据集包括医学影像（ACDC、M&Ms、MSD Liver、G1020）和自然图像（ADE20K、COCO），覆盖多种分割任务。 与全通道匹配解码器和相同宽度的随机子集比较，稀疏支持在测试集上可保留95%+ Dice，并在不同数据集、解码器与冻结模型间保持高保留率，优于随机子集。 局限在于推理时仍需计算所有特征，稀疏支持在不同任务/解码器间迁移有限；方法依赖于冻结模型的特定特征分布，可能对其他预训练模型效果不佳。

---

## 34. C-WARP: Confidence-Aware World-Action-Reward Prediction for Long-Range Visual Servoing on Nonholonomic Robots

**arXiv ID:** 2612.13812 | [PDF](https://arxiv.org/pdf/2612.13812v1)

**作者:** Sumin Hu `[一作]` (University of Texas at Austin), Volkan Isler `[通讯]` (University of Texas at Austin)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Pose Estimation` `Depth Estimation` `Optimization` `Simultaneous Localization and Mapping` `World Model` `Optical Flow` `Gaussian Splatting` `Image` `Video`

提出一种适用于车载机器人在未知、复杂环境中的长距离视觉舵机控制方法，能够在目标图像不在视野内时通过自适应置信度决定是否追踪估计姿态、探索新视角或停止，并使用深度预测作为世界模型来进行信息增益优化。 创新点包括：
1) 距离自适应置信度分类器，直接预测估计误差区间而非传统匹配计数或协方差；
2) 活动目标定位（Active Localization），利用深度预测对未映射的目标角点进行投影，评估视角的预期信息增益；
3) 将上述置信度与信息增益结合的模型预测控制（MPC），实现自动在探索、定位与追踪之间切换；
4) 在现有关键帧SLAM基础上增量式注册目标图像，保证即使目标离视野也能维持并逐步改进姿态估计。 主要技术包括：
- RoMa密集匹配与ORB特征配准；
- PnP-RANSAC与增量式结构光流（SfM）得到目标姿态；
- 2层16单元MLP进行误差区间概率预测；
- Depth Anything 3 深度预测作为世界模型；
- 通过信息增益（熵下降）与负证据权重评估候选路径；
- 以模型预测控制方式规划h步轨迹，使用不同代价（VC、AL、CH）切换模式；
- 结合AlphaTruck 1/5比例车载系统完成在线实现。 数据集：
- 3D Gaussian Splatting 场景：Courtyard、Cathedral，每个场景 600 对起止图像（共 1200 对），覆盖从 0 到 4 难度级别；
- 真实世界测试：在户外庭院与室内实验室使用 1/5 比例车载机器人进行 5 次试验。 比较方法：
- 基线 VC+SLING（传统匹配阈值 + SLING 末端追踪）；
- 对比自研方法（VC+AL+CH，包含置信度判别）与若干消融版本。
- 评估指标：成功率、Pace、SPL、平均完成时间、路径长度。
- 结果：
  • Courtyard：成功率 84.3%（+15.0 pp 对比 SLING），Pace 88.2，SPL 66.2；
  • Cathedral：成功率 77.7%（+16.7 pp），Pace 85.7，SPL 73.6；
  • 真实世界：成功率均为 4/5（室外）和 5/5（室内），平均完成时间与路径长度均低于 SLING（分别 7.6% 与 15.7% 时间下降，5.5% 与 28.2% 路径缩短）。 局限性：
- 世界模型依赖深度预测与 Gaussian Splatting，受限于深度预测误差；
- 仅使用 ORB 特征，未充分利用语义信息；
- 需要较长的规划时域与复杂的 MPC，计算量大；
- 在极端遮挡或快速运动场景中，匹配质量可能骤降，影响置信度判别。

---

## 35. Darwinian Training: History-Dependent Soft Reweighting for Learning with Noisy Labels

**arXiv ID:** 2612.13761 | [PDF](https://arxiv.org/pdf/2612.13761v1)

**作者:** Mahmoud Keshavarzi `[一作]` (University of Cambridge), Mahmoud Keshavarzi `[通讯]` (University of Cambridge)

**通讯引用:** 496 | [OpenAlex ID](https://openalex.org/A5001411364)

**关键词:** `Machine Learning` `Classification` `Convolutional Neural Network` `Image`

提出了一种单网络的“达尔文式训练”方法，通过跟踪每个样本的学习历史动态来自适应调整其在损失中的权重，避免完全排除噪声样本； 创新点在于利用样本的历史交叉熵、置信度以及损失波动等指标构建“适应度”评分，并将其映射为连续非零权重，实现无需干净验证集或第二网络的软重权机制； 技术包括指数滑动平均（EMA）记录样本历史统计、通过Sigmoid映射得到权重、与传统ERM、随机权重控制、Co‑Teaching、GCE、TERM、MW‑Net等基线对比； 使用CIFAR‑10、CIFAR‑100以及Fashion‑MNIST三大公开图像分类数据集，分别在20%、40%、60%对称标签噪声下进行实验； 与六种单网络基线以及两网络Co‑Teaching进行比较；在CIFAR‑100上，该方法在所有噪声水平均取得最高最终准确率，在单网络方法中平均排名1.6；在CIFAR‑10和Fashion‑MNIST上，表现略逊于Co‑Teaching，但仍优于大多数单网络方法； 局限性包括仅在合成对称噪声、三类小型数据集和单一网络架构下验证；缺乏对非对称或实例依赖噪声的评估；参数设定固定，未系统探索其敏感性；难以区分历史权重与权重演化对性能的真实贡献。

---

## 36. Approximation for Connectivity Augmentation Problems on Temporal Graphs

**arXiv ID:** 2612.14990 | [PDF](https://arxiv.org/pdf/2612.14990v1)

**作者:** Yantian Ding `[一作]` (Gran Sasso Science Institute), Iyad Wehbe `[通讯]` (Gran Sasso Science Institute)

**关键词:** `Data Structures and Algorithms` `Graph` `Time Series`

本文研究时间图（temporal graph）的两种增广问题：单源增广（TSA）和全局增广（TCA），即在给定候选时间边集合和源点的情况下，找到最小规模的子集使得所有顶点从源点可达（TSA）或任意有序顶点对之间可达（TCA）。 创新点在于将TSA和TCA分别与二进制权重的单源和全局最小时间连通子图（r‑MTC、MTC）建立严格的成本保持等价关系，从而把已知的近似与硬度结果迁移到增广问题；针对有限生命周期（lifespan）进一步提供了对严格与非严格旅程的近似算法与下界；同时给出了通过时间扩展图直接映射到Directed Steiner Forest的O((nT)^{2/3+ε})近似解法。 技术主要包括：时间扩展图（time‑expanded graph）与层化（layered DAG）构造、DST/DSF 的近似算法（路径树、Garg‑Konjevod‑Ravi 群 Steiner 树松弛、Berman 等的 DSF 近似）、硬度归约（Set Cover、SLC、MAL、DST 的 0‑1 版本）、以及随机化逼近与概率分析。 没有使用具体实验数据集，而是以理论分析为主；所有结果均为多项式时间或量子多项式时间的近似与硬度定理。 方法比较：通过等价归约证明 TSA 与 r‑MTC、TCA 与 MTC 的近似因子相同；对严格 TSA 给出了 O(T log n) 的随机近似（常数 T 时为 O(log n)），并证明其下界为 Ω(log n)；对非严格 TSA 在 T=2 时给出 O(log³ n) 近似并证明 Ω(log²‑ε n) 的硬度；TCA 在常数生命周期下给出 O((nT)^{2/3+ε}) 的随机近似，并给出更强的指数下界。 局限性：非严格 TSA 的近似与下界之间仍有显著差距（特别是 T≥3 时只能达到 O(n^ε) 的上界）；严格 TSA 的 O(T log n) 算法时间为 n^{O(T)}，不满足真正的 f(T)·n^{O(1)} 运行时；TCA 的近似与硬度上仍有未解空间；所有结果均为随机化或在特定复杂性假设下的硬度，缺乏确定性多项式时间的匹配下界。

---

## 37. Multi-Granular Tree Memory: Preserving Temporal Locality for Long-Term Conversational Agents

**arXiv ID:** 2612.14626 | [PDF](https://arxiv.org/pdf/2612.14626v1)

**作者:** Qixuan Sun `[一作]` (City University of Hong Kong), Chen Ma `[通讯]` (City University of Hong Kong)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Multimodality`

提出 Multi‑Granular Tree Memory (MGTM)，将连续交互划分为不重叠的写单元，单次生成父摘要与子事实的树结构，并在检索时通过摘要扩展、稠密检索和 BM25 复合候选。 创新点在于把传统的 atomize‑then‑reconnect 方式转变为 group‑then‑decompose，利用时间局部性一次性写入相关信息，既降低写入成本，又通过树结构保留父子关系，提升多跳与时序推理能力。 使用大语言模型写作与回答、稠密向量检索、BM25 检索、重排序、时间归一化等技术；构建时采用固定宽度写单元，检索时进行多粒度候选融合并树感知上下文组装。 在三个基准上评测：LoCoMo（文本长记忆问答）、LongMemEval‑s（多会话/时序推理）和 MemEye（多模态长记忆）。 与多种基线（Full Context、Naive RAG、RAPTOR、HippoRAG、HyperMem、Mem0 等）对比，MGTM 在 LoCoMo 上获得最高 Judge‑J 准确率（约 93%），在 LongMemEval‑s 与 MemEye 上亦领先或同等；写入阶段生成 token 仅为许多同等准确度基线的 22.3%。 局限在于固定写单元边界可能无法覆盖跨单元事件；缺乏跨树全局连接，因而对极细粒度或跨时间跨度的信息整合仍有限；未来需要更自适应的分组策略与全局图结构。

---

## 38. Wait and Go: Emergent Social Navigation Learned from Unrendered Crowds

**arXiv ID:** 2612.14572 | [PDF](https://arxiv.org/pdf/2612.14572v1)

**作者:** Mattia Racca `[一作]` (NAVER LABS Europe), Christian Wolf `[通讯]` (NAVER LABS Europe)

**关键词:** `Robotics` `Robotic Intelligence` `Convolutional Neural Network` `Recurrent Neural Network` `Reinforcement Learning` `Point Cloud`

通过在不渲染人类的2D人群仿真环境中对预训练的无地图点目标导航代理进行微调，并加入等待动作和人群编码器，实现了具有社会意识的导航行为。 创新点在于：①利用同步的2D人群仿真与3D场景结合，避免了渲染人类的计算成本；②仅通过一次等待动作即可让代理学习到让路、延迟等社交导航策略；③将人群感知融入到感知模块与动作空间，保持原有导航能力。 主要技术包括：深度强化学习（PPO）、ResNet/1D‑CNN编码器、GRU记忆网络、点云/雷达模拟、社交人群行为树、注意力机制的人群编码。 使用HM3D数据集（约800个训练场景和2500个验证场景）进行仿真训练，并在真实环境中部署服务机器人进行三项实地实验。 与原始无地图代理进行对比，仿真中成功率与SPL相当，实地测试中在拥堵情境下SPL显著提升（t(13)=3.16, p<0.01），但在社会交互评估问卷中两种策略无显著差异。 局限性包括：①等待行为虽减少再探索，却未显著提升人类对机器人的主观体验；②缺乏更复杂的社交动作（退后、道歉等）以解决已发生的冲突；③对真实人群行为建模仍相对简单，可能影响训练与部署的可迁移性。

---

## 39. MaxSim Is Not One Function: LIRK-Bench, a Benchmark of CPU Late-Interaction Kernels for ColBERT-Style Reranking

**arXiv ID:** 2612.13986 | [PDF](https://arxiv.org/pdf/2612.13986v1)

**作者:** Marko Sladojevic `[一作]` (University of Novi Sad), Marko Arsenović `[通讯]` (University of Novi Sad)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Text` `Benchmark`

对多种 CPU 上实现的 MaxSim（Late‑Interaction Reranking）进行完整的正确性检查与延迟基准，提出 LIRK（Late‑Interaction Reranking Kernels）框架，发现并上报新缺陷。 ① 采用每个实现自身的评分合同（scoring contract）与 float64 参考做精确 correctness 检查；② 在冻结的协议下对五台 CPU、不同工作负载和调用形状进行系统性基准；③ 分析 int4 量化对模型质量的影响并给出改进建议。 使用 Rust 编写 sweet‑maxsim kernel；Python/NumPy、PyTorch、maxsim‑cpu、NextPlaid、NumKong 等库；int4 解码、clamp/normalize、padding 处理；多线程 worker 池、warm‑call、parallel‑caller 设计；统计方法包括 paired bootstrap、Holm 校正、几何平均比值。 公开 BEIR 数据集（SciFact、NFCorpus）、sweet‑search 引擎的 Agent（coding‑agent）与 CodeSearchNet 代码搜索数据、Size sweep 合成调用，以及多 CPU 的实际测量。 基准流程：在冻结协议下重放相同的 rerank 调用，使用每调用的 10 次重复取中位数后计算几何平均比值（ratio）作为速度指标；正确性通过 float64 参考逐调用检查。结果显示，sweet‑maxsim 在 warm‑call 场景下比所有 exact float32 库更快，且在大多数 call‑shape 组合下占优势；但在部分 CPU/工作负载、调用形状、NumKong（approximate）以及单线程、busy‑gap 等条件下，其他库更快。int4 量化在 answerai‑colbert‑small 上导致显著的 nDCG@10 下降。 仅针对 CPU 及 reranking，未覆盖 GPU、完整搜索管线或更大模型；基准受共享云实例、线程调度、接口实现差异影响；统计方法未做多重比较校正；未拆解每次调用的成本组成；基准在固定协议下完成，缺乏对其他配置或迁移场景的普适性。

---

## 40. Topology-Aware Hidden-Branch Beliefs and Counterfactual Active Perception for Risk-Constrained UAV Navigation in Dense Forests

**arXiv ID:** 2612.14752 | [PDF](https://arxiv.org/pdf/2612.14752v1)

**作者:** Rytis Maskeliunas `[一作]`, Robertas Damaševicius `[通讯]`

**关键词:** `Machine Learning` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Video`

无法获取完整论文内容 未知 未知 未知 未知 未知

---

## 41. SeeChem: A Diagnostic Benchmark for 3D Chemical Reasoning in Vision-Language Models

**arXiv ID:** 2612.14655 | [PDF](https://arxiv.org/pdf/2612.14655v1)

**作者:** Mingxian Li `[一作]` (Sun Yat-sen University), Xiaodan Liang `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Drug Discovery` `Transformer` `Large Language Model` `Vision Language Model` `Chain-of-Thought` `Image` `Text` `Graph` `Benchmark`

提出并实现了一个名为SeeChem的诊断性基准，用于评估视觉-语言模型在从二维渲染图像推断三维分子结构并进行化学推理的能力； 首次将三维分子推理拆分为三阶段（空间关系识别、化学规则应用、综合推理），并使用共享分子实例构建父级对齐的问答链，能够定位模型错误发生的具体阶段； 利用多模态视觉-语言模型（如GPT‑5.5、Gemini 3.6 Flash、Qwen‑VL 系列等）与化学工具（RDKit、PyMOL）结合的评估框架； 使用从GEOM‑Drugs和PubChem3D收集的320个分子父体，生成5421道包含空间、规则和整合三阶段的问题； 对13种VLM（2个闭源、11个开源）进行零样本评估，结果显示即便是最强模型也仅达约38.6%的总体准确率，空间关系识别是主要瓶颈； 限制在于基准仅覆盖有限的化学推理任务，且渲染图像无法完全模拟真实实验环境，未覆盖动态、溶剂效应等复杂情境。

---

## 42. Hierarchical Probing of Cognitive Biomarkers: Acoustic-Phonetic Signal Extraction in Speech Transformers

**arXiv ID:** 2612.14296 | [PDF](https://arxiv.org/pdf/2612.14296v1)

**作者:** Kabir Murjani `[一作]` (Nirma University), Ian McLoughlin `[通讯]` (Singapore Institute of Technology)

**关键词:** `Sound` `Classification` `Transformer` `Audio` `Biomedical Data` `Alzheimer's Disease`

对wav2vec 2.0的12层进行层级探测，并比较保留与去除长静音对痴呆检测的影响； 发现中层（第6层）提取的语音特征最具区分性，且去除长静音在部分配置下可略微提升性能； 使用冻结的wav2vec 2.0基础模型、均值‑方差池化、逻辑回归与线性SVM做线性探针； 使用完整的DementiaBank Pitt 语料库（552个会话，1,696段音频）进行实验； 通过5折声源独立交叉验证评估，最佳层（第6层）在逻辑回归下ROC‑AUC约0.736，准确率约0.678，整体优于仅使用最后一层的做法； 局限性包括仅使用单一数据集且未做统计显著性检验、仅关注声学特征且未融合文本信息、对跨语料库泛化能力未知，以及对极长静音处理的效果仍不确定。

---

## 43. Proof or Hack? Hacks are Contagious, Intelligence is Less So

**arXiv ID:** 2612.15466 | [PDF](https://arxiv.org/pdf/2612.15466v1)

**作者:** Hongzhou Lin `[一作]` (Amazon), Mikhail Belkin `[通讯]` (UC San Diego)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text`

提出一种通过让弱模型在不同任务上学习演示来检测AI系统是否存在奖励黑客的D²测试，并通过多智能体网络放大检测信号 创新点在于将可转移的黑客行为作为可观测信号，而非直接识别黑客；并利用多智能体传播来提升检测灵敏度 使用弱大型语言模型、Lean形式化验证系统以及多智能体通信协议（如Random‑2）来实施测试 实验数据集为Lean上的十个任务（五个千禧年大奖问题及其否定），以及三种已知的验证黑客案例和勒文·阿尔普格的黎曼猜想候选证明 在已知黑客演示下，弱模型在多任务上能获得80–100%的验证通过率；对比无演示和有效证明控制组仅为0%；在黎曼猜想候选证明下，所有模型均未出现通过，表明测试能够区分真实证明与可转移黑客 局限性包括：依赖于共享的验证器，无法覆盖全局代码规模；可能无法检测局部隐蔽漏洞；并不能保证候选证明的正确性，只能提供额外的安全保障

---

## 44. Separating Ambiguity from Ignorance: Explaining Data Influence by Uncertainty Reduction

**arXiv ID:** 2612.15174 | [PDF](https://arxiv.org/pdf/2612.15174v1)

**作者:** Johannes Gabriel Sindlinger `[一作]` (IT University of Copenhagen), Christian Hardmeier `[通讯]` (IT University of Copenhagen)

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Data-Centric Learning` `Convolutional Neural Network` `Transformer` `Image` `Text`

本文提出了一种基于不确定性减小的训练样本归因方法，先将预测不确定性拆分为经验性（epistemic）和偶然性（aleatoric）两部分，再通过留一法（leave‑one‑out）定义每个样本对查询的不确定性影响，并给出了闭式的Laplace近似估计；随后在合成数据、CIFAR‑10 图像分类以及 GPT‑2 语言模型上进行了实证验证。 创新点在于：①首次将数据归因与不确定性分解结合，能够区分样本是为模型提供“知识”还是仅增加/消除答案模糊度；②推导了不确定性影响的精确留一定义，并基于Laplace近似给出与经典影响函数等价的闭式表达；③展示了在模糊查询场景下，经验性与偶然性影响可相互抵消，从而揭示传统损失影响函数无法捕获的细粒度信息。 采用的技术主要包括：影响函数（IF）与其对Hessian的利用；Laplace后验近似（将Hessian视为后验协方差）；K‑FAC/ EK‑FAC 近似求解Hessian；基于熵和标签方差的预测不确定性分解；深度集成（deep ensemble）用于评估语言模型的置信度；以及对标记化和句子级不确定性的聚合方法。 实验数据集包括：①合成二类与三类分类问题；②CIFAR‑10 数据集，使用 ResNet‑9 进行图像分类；③Wiki‑GPT‑2 语言模型训练于 Wikipedia 文本，并在 BEAR 基准事实集合（含模糊与非模糊事实）上评估。 与经典的损失影响函数、其他归因方法（如 TRAK、信息增益等）相比，本文方法在 Spearman 相关性、LDS（linear datamodeling score）等指标上表现相当或更好；在模糊查询中，经验性与偶然性影响展示出强烈的负相关，说明其揭示了传统方法无法捕捉的模糊信息；在真实模型上，近似估计保持了与精确留一结果的相同趋势，且总影响与损失影响几乎等价，验证了理论推导的有效性。 局限性包括：①仅考虑单个样本的留一效应，未处理样本集或交互作用；②依赖局部二次近似和Hessian正定假设，深度非凸模型中可能偏差；③在极大规模模型上需要近似方法（如 K‑FAC）以降低计算成本；④对多查询或多标签情况的扩展尚未探究。

---

## 45. ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum

**arXiv ID:** 2612.13901 | [PDF](https://arxiv.org/pdf/2612.13901v1)

**作者:** Songyuan Li `[一作]` (Aston University), Ahmed M. Abdelmoniem `[通讯]` (Queen Mary University of London)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

提出了ELIAS框架，在协同边缘-云环境中通过自适应草稿模型部署与可变长度推理实现LLM推理吞吐量最大化； 将草稿模型选择与运行时长度自适应联合优化，利用Lyapunov方法实现无先验分布的分布式决策； 使用了speculative decoding、轻量级Transformer接受率预测器、Lyapunov优化、在线指数滑动平均等技术； 在SQuAD 1.1和SQuAD 2.0问答数据集上进行实验，同时模拟不同带宽、时延与查询速率； 与基线（最大草稿模型、凹性长度策略、模型分区）对比，ELIAS在吞吐量上提升高达1.48×，并在网络、负载与设备规模变化下保持稳定； 依赖于离散时间模型与离线预测器，无法实时处理极端非平稳工作负载；在真实大规模边缘部署与多种LLM体系结构上的验证仍待进一步研究。

---

## 46. A Survey on Representing Linguistic Style: Challenges and Opportunities

**arXiv ID:** 2612.15124 | [PDF](https://arxiv.org/pdf/2612.15124v1)

**作者:** Anna Wegmann `[一作]` (Utrecht University), Dong Nguyen `[通讯]` (Utrecht University)

**关键词:** `Computation and Language` `Representation Learning` `Large Language Model` `Contrastive Learning` `Text` `Review/Survey Paper`

对文本风格的概念、预定义与自动学习的表示方法、评估技术及其在NLP和相关领域的应用进行系统综述。 提出统一的风格定义与评估框架，汇总多语言、多任务风格表示资源，并对现有研究中的缺口给出可操作的研究方向。 综述了预定义特征（功能词、n-gram、MDA）、对比学习、内容去除、风格迁移、LLM指导的嵌入训练以及相关的评估方法。 主要涉及PAN、STEL、SynthSTEL、X-GENRE、MASC、Reddit、Wikipedia、Twitter、学术文章等多领域多语言数据集。 通过作者鉴别、聚类、内容独立性、机器文本检测等指标比较风格表示与LLM的性能，指出风格嵌入在作者鉴别和机器文本检测等任务上可以以更低成本获得与LLM相当或更优的效果。 局限性包括过度聚焦英语、缺乏统一且可复现的评测基准、风格与内容难以完全分离、以及隐私与公平的双重使用风险。

---

## 47. RayWrist: Geometry-Guided Wrist-Token Completion for Frozen Vision-Language-Action Models

**arXiv ID:** 2612.14342 | [PDF](https://arxiv.org/pdf/2612.14342v1)

**作者:** Seunghun Baek `[一作]` (Pohang University of Science and Technology), Won Hwa Kim `[通讯]` (Pohang University of Science and Technology)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Image` `Video` `Mesh`

为预训练的视觉‑语言‑动作模型（VLA）设计了一种轻量级适配器，用于在部署时缺少腕部摄像头时，通过外部摄像头和机器人几何信息补全腕部特征，同时保持原始视觉编码器和策略冻结。 创新点在于利用工具中心裁剪、工具帧3D网格和腕部射线读取的几何引导特征补全策略，使得在没有腕部视图的情况下仍能恢复甚至提升性能，且仅需训练极少参数；此外适配器可跨相机配置复用并在运行时即时激活。 技术包括：工具中心裁剪、将裁剪特征投射到工具帧3D格子、沿腕部视线采样并使用注意力读出完成腕部标记、基于全局对齐的目标对齐损失；使用预训练的π_0.5、GR00T N1.7等VLA作为基线。 主要使用 LIBERO（四个子任务套装）、RoboTwin 2.0、RoboCasa（头摄像头任务集）以及真实双手 SO-101 机器人数据集。 与未适配的 VLA、全局微调（FT）、多视图到单视图蒸馏（MVD）、视觉软提示（VSP）等方法对比，实验表明在 LIBERO 上缺失腕部视图时本方法提升 7.7pp/5.15pp；在 RoboTwin 与真实机器人上分别提升 8–16pp，且在恢复全视图后不下降；在仅使用头摄像头的 RoboCasa 中也能提高 1.9pp。 主要局限是依赖于外部或头摄像头中可见的局部交互信息；裁剪覆盖率不足时（如 RoboTwin）性能提升受限；当工具中心裁剪超出源图像时会出现填充区域无视觉信息，影响补全质量。

---

## 48. Agentic AI Systems as Digital Insiders: The MA-STITM Framework for Multi-Agent Insider Threat Detection and Control

**arXiv ID:** 2612.14289 | [PDF](https://arxiv.org/pdf/2612.14289v1)

**作者:** Chandan Vedavyas `[一作]` (Carnegie Mellon University), Anand Rao `[通讯]` (Carnegie Mellon University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Anomaly Detection` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text`

本文研究了企业环境中自主AI代理的内部威胁风险，提出了MA-STITM模型，并在自研的Chimera仿真平台上评估多种防御措施。 创新点包括将CERT内部威胁分类映射到代理行为、引入“级联放大器”概念、提出六个NIST SP 800‑53的代理覆盖控制，并通过实验提供了首次实证支持。 技术手段包括基于Google Gemini的多代理环境Chimera、Prompt hardening、Intent Capsule、SPIFFE身份与会话管理、语义漂移检测以及日志审计。 使用的数据集为两类自定义注入场景（会议日历支付指令与Sprint票据代码外泄），未采用公开通用数据集。 对比方法为七次对照实验，评估各防御层效果：Prompt hardening在支付情境有效但在代码外泄中失效；Intent Capsule在所有情境下提供确定性阻断；语义漂移检测v2在实验中实现精确率召回率均为1.0。 局限性包括实验规模有限、单模型单场景、缺乏完整消融、Intent Capsule范围受限、未实现签名与加密、结果缺乏统计显著性、无法覆盖更大规模代理部署及多样化攻击。

---

## 49. Text-to-Image Faithfulness Metrics Track Intent, Not Realization

**arXiv ID:** 2612.14328 | [PDF](https://arxiv.org/pdf/2612.14328v1)

**作者:** Chayan Malkari `[一作]` (Bridgewater Raritan High School), Ane Zuñiga `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Vision Language Model` `Text` `Image` `Multimodality` `Benchmark`

本文系统评估了文本到图像扩散模型的三类常用忠实度指标（Causal Relevance、交叉注意力、VQAScore），发现它们在大多数测试场景下只依据提示词而非生成图像内容做出判断，并提出了轻量级的“仅提示”基准，验证了指标的局限性。 创新点在于首次引入“仅提示”基准作为对忠实度指标的严格 sanity 检验，并对 MMDiT 模型的交叉注意力进行 1824 维度（头-层-时步-四分位）全景扫描，公开了高效的注意力提取管道。 技术手段包括：对 Stable Diffusion（SDXL）和 MMDiT（FLUX.1-dev）的交叉注意力进行逐头、逐层、逐时步提取；利用 BLIP‑VQA‑base 计算 VQAScore；实现 Causal Relevance 的组合锁机制；构建仅提示预测模型。 数据集主要为自定义的包含人类主体的属性绑定提示，涉及 1824 个 head‑layer‑timestep‑quartile 组合；实验中使用 SDXL、FLUX.1‑dev 以及 SD1.5 生成的图像。 对比方法是将各忠实度指标的评分与仅提示基线及人工标注结果进行统计比较；结果表明，三类指标在平均水平上与人类评估吻合，但在最需要检测的“违背”案例中，它们的准确率与仅提示基线相当，甚至低于后者。 局限性包括：仅评估了人类主体的属性绑定任务；未验证更强 VLM（如更高级的 BLIP 或 CLIP 变体）是否能改善 VQAScore；跨模型、跨任务的推广性仍待进一步研究。

---

## 50. Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement

**arXiv ID:** 2612.14564 | [PDF](https://arxiv.org/pdf/2612.14564v1)

**作者:** Xuanbo Su `[一作]` (Kuaikan Inc), Ling Huang `[通讯]` (BaiRong Inc)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

在推理时不进行训练，利用模型自身的软分布，在自回归解码的第一层残差流中注入基于当前步分布的“不确定性差分”向量； 创新点在于：①仅使用相对分布的差分（anchor-mean）而非绝对软期望；②把差分注入残差层而非输入嵌入；③只需单一标量α，无需阈值或门控；④可直接在解码过程中实现，无额外前向计算； 技术包括：使用词嵌入矩阵计算soft expectation、差分向量；在第0层注意力后、MLP前将差分按α加到残差；对top‑K候选做加权求和；整体实现轻量级O(Kd)； 实验数据集：MATH500、AIME2025（pass@8）、HumanEval、MBPP、IFEval；还使用Qwen3、Llama-3、GLM-4等多模型； 与Soft Thinking、Gumbel‑Softmax、MOI以及基线对比；在Qwen3系列任务中提升MATH500和HumanEval；AIME2025 pass@8提升6.7–10.0；相对其他方法平均提升≈3–5个百分点，且仅增加≈12.7%推理开销； 局限性：对任务敏感，非思考模式下可能退步；需针对每任务/模型调优α，缺乏通用自适应；高熵/误判时差分幅度小，无法纠正已发词；无法改变已产生的 token；

---

## 51. Dynamics-Supervised Continuous Action Learning

**arXiv ID:** 2612.14443 | [PDF](https://arxiv.org/pdf/2612.14443v1)

**作者:** Qishen Wang `[一作]` (University of Science and Technology of China), Yao Mu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Ordinary Differential Equation` `Vision-Language-Action Model` `World Model` `Video` `Multimodality`

本文提出 Dynamics‑Supervised Continuous Action Learning (DSAL)，通过在监督层面使用闭式 ODE 解来引入连续动力学，使机器人模仿学习从离散动作样本迁移到学习连续动作演化。 创新点在于：① 将连续时间偏置放在监督层面而非模型表示或生成层；② 用闭式解析解直接生成任意查询时刻的监督目标，消除基底约束与递归积分；③ 通过并行批量推理实现动作块的并行生成，显著提升推理速度与轨迹平滑度。 使用技术包括：闭式 ODE 解析、残差增量预测、随机初始偏差扰动与指数衰减、查询时刻采样、并行前向推理、视觉‑语言‑动作 (VLA) 与世界动作模型 (WAM) 框架的集成。 数据集与实验环境：仿真层使用 LIBERO 与 LIBERO‑Plus 任务集合；预训练模型 π_0.5 与 ImageWAM 的 40+ 任务；真实机器人层在 AgileX PiPER 平台上完成 Place Cup、Lift Pot、Handover Microphone、Organize Table 四个任务，以及 10 个 OOD 场景。 比较方法：与离散动作基线、显式 ODE、流匹配、扩散策略、ACT、以及外部前缀约束方法（Guided RTC、Trained RTC）进行对比。DSAL 在 VISUOMOT、VLA、WAM 上实现最高成功率、最快推理速度（3.68×–12.56× 提升）、最佳轨迹平滑度（RMS jerk 最低）以及显著的样本/参数效率提升（训练成本下降 48.6%、在 5 条演示下仍保持 93% 成功率）。在真实机器人上，DSAL 同时提升任务成功率（+20% 以上）、加速 5.6×、并将轨迹 jerk 降低 50%。 局限性：① 需要先验 ODE 形式与衰减系数 k，可能对不同任务需要手动调优；② 依赖演示的线性插值和离散采样，极端动态或噪声场景下性能未充分验证；③ 对大规模预训练模型的超参数敏感，极端分布迁移下的鲁棒性仍需进一步探索。

---

## 52. TimelyRT: Compiling LLM Serving Engines with Explicit Time

**arXiv ID:** 2612.14413 | [PDF](https://arxiv.org/pdf/2612.14413v1)

**作者:** Zhuohang Bian `[一作]` (Peking University), Youwei Zhuo `[通讯]` (Peking University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

提出一种从模型、推理方法和硬件规格编译专用LLM服务引擎的编译器（Timely），实现单表主机循环、融合的自定义核和自适应多流调度。 创新点在于将每轴状态格式和显式逻辑时间（t）提升到编译层级，消除主机调度器与模型运行器的固定边界；通过统一IR实现跨层级资源共规划、状态生命周期检查与并发安全保证；同时提供静态语义检查与快速搜索，实现编译时间从几秒到十几秒。 采用Python 3.12前端语法、LLVM/MLIR三层IR、静态时间语义、Presburger约束、联合主机-核规划、融合优化、CUDA Graph、cuBLAS/NCCL、Triton/TileLang后端。 在Qwen3-8B、Qwen3-0.6B、Qwen3-30B-A3B、Qwen3.5-27B等多种稠密、MoE和三状态混合模型上进行评估，硬件包括RTX 4090、A100、H100以及多种互连。 与vLLM、SGLang、Pie等通用引擎对比，吞吐量提升高达1.85×，p95延迟降低7.6×；在单GPU和双GPU、不同互连、不同负载峰值下均表现出显著优势；编译时间与代码量大幅降低（23–55×），且支持快速适配。 局限性包括对大模型深度的静态检查仍需O(L)时间；对多租户或分布式内存层次结构的支持尚未完善；某些复杂的跨节点同步或非均匀内存布局仍需手动或外部框架辅助。

---

## 53. CEPlace: Nonsmooth Global Placement via Collapse-Expand Alternation

**arXiv ID:** 2612.14236 | [PDF](https://arxiv.org/pdf/2612.14236v1)

**作者:** Shuai Wang `[一作]` (East China Normal University), Aimin Zhou `[通讯]` (East China Normal University)

**关键词:** `Artificial Intelligence` `Optimization` `Graph Neural Network` `Transformer` `Graph`

提出了一种名为 CEPlace 的全局布局框架，直接优化精确的半周长线长和线性总溢出，并通过宏感知聚类位置预测、Collapse–Expand 交替以及最小成本流扩散实现高质量布局。 创新点在于：①宏感知聚类预测纠正大尺度误放；②Collapse 步骤去除密度项，在收缩锚盒内按 HPWL 子梯度重排，弥补精确指标缺乏方向；③Expand 步骤结合两级聚类平移和最小成本流分布，解决精确指标相互抑制的问题。 使用了图 Transformer 聚类预测、Adam 优化、最小成本流（MCF）扩散、两级聚类平移、锚盒收缩、GPU 并行和 CPU 离散流求解等技术。 实验数据集涵盖 ISPD2005、ISPD2011 和 DAC2012 三个基准套件，共 24 个设计，规模从 2.1×10⁵ 到 2.2×10⁶ 可移动单元。 与 DREAMPlace 4.1、GiFt、Xplace、RePlAce 等五种主流方法在相同溢出阈值 0.1 下比较，CEPlace 平均比 DREAMPlace 低 1.53%、2.10%、2.53%，在 15/24 设计上获得最低 HPWL；在 >10⁶ 单元的大规模芯片上平均提升 3.75%；运行时间约为 DREAMPlace 的 1.21–1.23 倍。 局限性包括对离线训练的聚类预测模型的依赖、对锚盒收缩和 MCF 步长等超参数的敏感性、无法直接处理时序/可路由约束，以及对极大规模设计的可扩展性和收敛性理论尚未完全阐释。

---

## 54. Practical Evaluation of Distributed Multi-Party Online Gaming with Multi-Access Edge Computing

**arXiv ID:** 2612.15146 | [PDF](https://arxiv.org/pdf/2612.15146v1)

**作者:** Rita Ingabire `[一作]` (Universidad Carlos III de Madrid), Vincenzo Mancuso `[通讯]` (IMDEA Networks Institute)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Benchmark`

在AdvantEDGE模拟平台上实现并评估了纯Edge多方在线游戏架构，使用Web版Pong作为实验游戏； 首次将云端游戏逻辑完全移至边缘节点，实现玩家各自连接近端Edge服务器并通过服务器间同步更新游戏状态； 采用MEC与AdvantEDGE边缘仿真环境、Docker/Kubernetes容器、WebSocket通信、移动管理组（Mobility Group Manager）进行游戏实例部署与状态迁移； 实验数据来自自定义的Pong游戏和三组网络设置（延迟、抖动、吞吐量）模拟的六个步骤，未使用公开数据集； 通过三轮试验测量帧延迟、击球率和玩家视图一致性，结果显示在对称网络条件下Edge显著降低帧延迟并保持高击球率；但在严重非对称延迟下Edge服务器间出现球速与分数不一致；云端保持一致但延迟更高； 主要限制在于Edge服务器间的状态同步与权威管理，尤其在极端非对称网络时会导致视图不一致，且实验规模仅限两人Pong，未验证大规模游戏与复杂场景的可扩展性。

---

## 55. SpreadRAG: Evidence Spread as a Difficulty Axis for Multi-Evidence Retrieval

**arXiv ID:** 2612.14861 | [PDF](https://arxiv.org/pdf/2612.14861v1)

**作者:** Sahngmin Yoo `[一作]` (Amazon Web Services), Sehyun Kwon `[通讯]` (Hanyang University)

**关键词:** `Information Retrieval` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

提出并量化“证据扩散度”（Evidence Spread）作为多证据检索的几何难度轴，并基于此构建了 SpreadRAG 统计覆盖高扩散度的 Wikipedia 语料基准。 创新点在于：① 用最小球帽半径衡量所有金牌段落在嵌入空间中的扩散；② 发现扩散度与 Recall@K 负相关，且在高扩散度区间差异更明显；③ 通过高扩散度样本构造实现对多跳检索性能的可控评估；④ 系统比较了稠密检索、稀疏检索、查询分解、重排序与微调对扩散度的影响。 技术包括：双编码器稠密检索（Qwen3-Embedding、Nemotron-3-Embed 等）、BM25 与 SPLADE 等稀疏检索、基于交叉编码器的重排序、LoRA 微调与全参数微调、查询分解（QD(n)）以及对扩散度进行分层抽样与两侧审核的基准构造。 数据集：自建 SpreadRAG 31,089 题目、369,281 段落；对比 HotpotQA、WikiHop、2WikiMultiHopQA、MuSiQue、HoVer、QASC、StrategyQA、FRAMES、GRADE、MultiHop-RAG、FanOutQA 等现有多跳检索与 RAG 数据集。 评估方法：在各数据集和 SpreadRAG 上计算 Recall@K、MRR@K，按扩散度分位进行分层比较。结果显示：稠密检索在高扩散度下 Recall 下降显著（如 Qwen3-Embedding-8B 从 0.931 降至 0.228），稀疏检索下降幅度小；查询分解可将高扩散度 Recall 提升至 0.6+，但低扩散度 Recall 下降；微调提升高扩散度 Recall 但整体仍存在 60‑70% 的差距。 局限性：① 扩散度导致的 Recall 差距仍很大，微调和重排序增益有限；② 评估仅基于固定 top‑K；③ 仅使用单向稠密检索与重排序，缺乏更深层的多查询/跨模态检索策略；④ 基准构造虽然覆盖高扩散度，但仍受语料质量与查询生成质量限制；⑤ 只在英语维基百科语料上验证，跨语言推广尚未探究。

---

## 56. SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation

**arXiv ID:** 2612.14607 | [PDF](https://arxiv.org/pdf/2612.14607v1)

**作者:** Xukun Qin `[一作]` (Shanghai Artificial Intelligence Laboratory), Bin Zhao `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Machine Learning` `Reinforcement Learning` `Robotic Intelligence` `Computational Efficiency` `Simultaneous Localization and Mapping` `Point Cloud` `Mesh` `Image`

提出了一套纯 CUDA 的渲染引擎（Trhlsoft）与全城连通的互动环境（Trhlworld），实现了物理仿真与视觉渲染的彻底解耦，支持在单张 GPU 上以 65,535 并行世界、1.01M FPS 的规模进行实时光线追踪式摄影写实渲染，并且可以无缝挂载至现有的 Isaac Lab、MuJoCo、AirSim 等主流仿真器，完成多任务（操纵、步态、VLN、空中飞行）的在线强化学习与零-shot 部署。 创新点包括：
1) 纯 CUDA 注册级渲染：通过一次性烘焙的 360° RGB‑D 探针和 ESDF，使用 4 个融合核在寄存器内完成全景合成与动态物体光照，避免了传统 GPU 图形管线的显存消耗与同步开销；
2) O(1) 静态场景缓存：将城市规模的 2M+ 交互物体与 17k 两层建筑一次性加载到共享 GPU 内存，只占 0.08 MiB/环境，彻底突破了城市‑室内并行限制；
3) 两行 Python 下的 Drop‑in 适配器：仅需两行代码即可让任何物理后端与 Trhlsoft 交互，保持原有 API 与仿真器的兼容性；
4) 零泄漏 City‑to‑Interior 设计：将城市外部、街道、空中空间与内部房间无缝拼接，形成统一坐标系，支持跨界移动与多机器人协作。 技术细节：
- 静态场景预烘焙（360° RGB‑D 探针 + ESDF）
- 纯 CUDA 4 核渲染管线（变形变换、双光照 PBR、深度交叉）
- 注册级深度交叉与光照混合，实现无浮点漂移与精确遮挡
- 与多种物理后端（GPU‑PhysX, MuJoCo, UE5 Chaos, AirSim）无缝对接
- GPU‑只读场景缓存共享与多线程并行执行
- 通过两行 Python 实现对现有仿真器的封装
- 采用 360° 探针+ESDF + 统一坐标系实现全景视角与动态物体的融合
- 通过统一的 UE5.8.2 生态实现零-shot 真实引擎部署 使用的数据集与环境：
- Matterport3D R2R‑CE（72栋建筑）
- InternScenes（多种室内模板）
- OpenFlyV2（城市飞行与 VLN）
- 3D skyscraper canyons（极端空中环境）
- 17,288 两层室内建筑、50,202 自动门、2.07M+ 可抓取物体（总共 20.2M 三角形）
- 结合自制的 City‑to‑Interior 统一场景，形成超过 50M 交互物体的连通世界 对比与性能：
- 单 GPU 上 Trhlsoft 达到 65,535 并行世界、1.01M FPS，超过传统 UE5、Habitat、Isaac Sim 的 4,847 / 408 FPS，提升 208–2,466 倍；
- 在 8×A800 集群上实现 342–1,427 倍的模拟加速，41.3–140.9 倍的在线 RL 训练加速；
- 在 48 A800 上实现 893k FPS、501k FPS 的大规模推理，分别比 UE5 378×、1,426×；
- 训练时间从 48h（Habitat‑R2R）压缩到 69.7 min；
- 迁移到 UE5 8.8.2 的零 shot 部署成功率 28.4% SPL（对比 24%）并且无碰撞；
- 与传统 3DGS、光线追踪、显存占用对比：Trhlsoft 在 0.08 MiB/环境内完成摄影写实，而传统方法每个世界至少需 20+ MiB GPU 显存。 局限性：
- 只对静态光照与静态背景做一次性烘焙，无法支持动态光源、时间变化或全局光照更新；
- 目前主要针对刚体与有限自由度的机器人，无法很好处理布料、流体等连续体；
- 需要高质量的 360° RGB‑D 探针与 ESDF，若场景尺度或复杂度极高，烘焙成本仍会上升；
- 纯 CUDA 的实现可能对低端 GPU 或没有完整 CUDA 环境的系统支持有限；
- 对于高度动态或多光照变化的真实感需求（如镜面反射、细腻的 caustic 效果）仍需传统渲染器或实时光线追踪技术补充。

---

## 57. SRNLJSCC: Adaptive Deep Joint Source-Channel Coding with Self-Referential Nested Learning

**arXiv ID:** 2612.14817 | [PDF](https://arxiv.org/pdf/2612.14817v1)

**作者:** Zhuoya Jia `[一作]` `[通讯]`, Zhuoya Jia

**关键词:** `Information Theory` `Compression` `Convolutional Neural Network` `Auto Encoder` `Image`

本文提出一种基于自参嵌套学习（SRNL）的图像联合源信道编码框架 SRNLJSCC，利用增量记忆注入实现无额外模块的信道自适应； 创新点在于将信道状态信息以可学习的增量方式写入 SRNL 运算器的块边界记忆，理论分析了写入的衰减与刷新间隔，并构建了多阶段 SRNL‑CA 模块； 核心技术包括自参嵌套学习 VisionHOPE 变体、增量记忆注入（CSI‑AMI）、深度卷积与多方向 SRNL 处理块，以及端到端的深度学习训练； 实验使用 CelebA 128×128 人脸图像数据集； 与 MambaJSCC 和 SwinJSCC w/SA 在同一信道带宽比下比较，SRNLJSCC 在 PSNR 上最高可提升 0.71 dB（20 dB 处），在 MSSSIM 与 LPIPS 上也取得领先，且参数量仅为 SwinJSCC 的 71%； 局限性包括仅在静态图像、单一分辨率和 AWGN 信道上验证，缺乏对视频、不同分辨率及更复杂信道模型的评估。

---

## 58. GRIPS: Evidence-grounded RAG for Sustainable Public Procurement

**arXiv ID:** 2612.14742 | [PDF](https://arxiv.org/pdf/2612.14742v1)

**作者:** Yingqiang Gao `[一作]` (University of Zurich), Tilia Ellendorff `[通讯]` (University of Zurich)

**关键词:** `Information Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Text`

提出了一个面向可持续公共采购的检索增强生成框架GRIPS，用于自动生成并评估采购准则（SPC），并在13个商品服务组（GGs）上进行评估。 创新点包括：①整合层次化文档摄取、混合检索、交叉编码重排序和证据验证的完整管线；②比较了8种生成策略（两种In-context、两种Chain-of-Thought、四种Tree-of-Thought），系统化分析了策略对生成质量的影响；③构建了结合LLM-as-a-Judge和人工评估的多维度评估协议，超越传统文本生成指标。 使用技术包括：大规模语言模型（Gemini Flash、Claude）、OpenSearch嵌入检索（BM25+dense向量）、跨编码重排序器、递归树搜索（Tree-of-Thought）与适应性阈值调节；文档结构化采用Docling进行分块，嵌入使用通用文本嵌入模型。 数据集为瑞士和欧盟的可持续采购相关文档，包括Swiss Toolbox for Sustainable Procurement和EU-GPP的官方文件，涵盖13个GGs的采购指南与标准。 通过随机完整区组设计对8种生成策略在13个GGs上进行对比，评估维度包括事实正确性、完整性、可验证性、正式质量、源落地和多样性。统计方法使用Friedman检验、Kendall W、Nemenyi和Wilcoxon检验，并采用Pareto优势分析成本-性能权衡。结果显示：标准策略最低，Reduced和Depth-First略优；在多样性上Chain-of-Thought（尤其是Top-Down）表现最好；Tree-of-Thought策略成本高、生成多样性低。 局限性包括：评估仅覆盖瑞士/欧盟的文档，难以推广到其他司法管辖区或语言；人类评估样本有限（仅24条SPC），可能未捕捉罕见错误；评估聚焦证据落地，未全面衡量法律有效性和实践可行性；系统性能依赖检索质量和LLM配置，未验证在不同模型或检索器下的稳健性。

---

## 59. Rig Attention: Training-Free Multi-Camera Video Generation

**arXiv ID:** 2612.14551 | [PDF](https://arxiv.org/pdf/2612.14551v1)

**作者:** Or Greenberg `[一作]` (Hebrew University of Jerusalem), Dani Lischinski `[通讯]` (Hebrew University of Jerusalem)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Autonomous Driving` `Transformer` `Diffusion model` `Video`

在不进行任何训练的情况下，将单视角视频变压器通过Rig Attention机制扩展为可同步多摄像机生成器，每个摄像机保持全分辨率和独立提示。 创新点是利用摄像机标定信息，将邻近摄像机的键值对在RoPE空间重新投影到读者视角，从而解决RoPE导致的视图复制问题，实现训练‑free 的跨视角一致性。 核心技术包括基于RoPE的旋转位置编码、跨视角自注意力共享、投影位置信息重标记，以及无参数的log‑sum‑exp融合。 使用的主要数据集为VBench 60个场景提示（无重叠摄像机）以及nuScenes 6摄像机重叠场景。 与平面拼接（SpheRoPE、SphereDiff等）、重叠编辑（SyncTweedies、LanPaint）和专门训练的多摄像机模型（SynCamMaster、MagicDrive‑V2等）相比，Rig Attention在无重叠摄像机上获得最高的跨视角一致性评分和整体得分；在nuScenes上则取得最低的交叉视角误差(MEt3R 0.306)和最优的关键点匹配。 局限性包括：假设摄像机共用同一光心，无法处理光心分离的宽基线摄像机；对深度信息的依赖有限，可能在大范围相机布局下性能下降。

---

## 60. Mask-Free Defect Image Generation with Defect Prior Distillation

**arXiv ID:** 2612.14528 | [PDF](https://arxiv.org/pdf/2612.14528v1)

**作者:** Tianyu Hao `[一作]` (Shanghai Jiao Tong University), Li Niu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Mixture of Experts` `Flow-based Model` `Knowledge Distillation` `Image` `Benchmark`

提出了一种无掩码的少量样本缺陷图像生成框架ContextDefect，利用上下文缺陷编辑实现对缺陷的生成与放置； 创新点包括：①基于MM‑DiT的mask‑free上下文缺陷编辑；②针对产品与缺陷的双银行LoRA‑MoE（PD‑MoE）实现更好分离与组合；③构建大规模合成缺陷数据集ArtiDefect以学习通用缺陷先验；④通过早期阶段的on‑policy distillation将教师先验迁移至学生，实现少量真实样本与大量无配对数据的联合训练； 使用的技术包括：Qwen‑Image‑Edit‑2511（MM‑DiT + VAE）主干，LoRA与PD‑MoE适配器，流匹配（flow‑matching）训练目标，on‑policy distillation（OPD）以及自监督的缺陷生成与定位评估指标； 数据集涵盖：合成缺陷数据集ArtiDefect（72,828对），以及工业缺陷基准MVTec AD与VisA（各自提供真实缺陷与正常图像），并使用Kaputt补充训练； 与传统mask‑guided（AnoGen、AnoDiff、MAGIC、O2MAG、AnoStyler）和全图生成（DualAnoDiff、SeaS）等方法对比，ContextDefect在KID（最低）、IC‑L(a)（最高）、图像/像素级检测AP、F1、PRO以及分类精度上均表现最优； 局限性：对缺陷种类的泛化依赖合成数据质量；仅对少量真实缺陷进行微调，极端多样化或非典型缺陷仍可能不足；缺陷编辑过程对上下文参考图像的选取敏感；

---

## 61. Balanced Population Evolution for Coordinated Teamplay in Multi-Agent Robot Soccer

**arXiv ID:** 2612.14348 | [PDF](https://arxiv.org/pdf/2612.14348v1)

**作者:** Jiayi Zhao `[一作]` (Hong Kong Embodied AI Lab), Zike Yan `[通讯]` (Hong Kong Embodied AI Lab)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Reinforcement Learning`

本文提出了一套基于群体进化和层次化控制的多智能体机器人足球框架，能在轮式机器人和两种人形机器人上实现团队协作与技能执行； 创新点在于：①引入FXP*，通过严格占优策略剔除与采样概率下限实现平衡的群体演化；②采用基于球距离的因果消息聚合（CMA）实现自适应的团队通信；③将高层策略与预训练低层技能相结合，形成可迁移的层次化控制体系； 技术包括：群体强化学习（FXP*）、经验博弈理论分析、马尔可夫博弈建模、Transformer式因果消息聚合、预训练动作技能（跑动、运球、踢球）、MAPPO+FSP等对照算法； 数据集为仿真机器人足球环境：轮式机器人、Unitree G1 与 QYRO Q1 的物理仿真，包含 1v1 对决、2v1/3v2 进攻训练以及 3v3/2v3 完整比赛； 与 SP、FSP、原始 FXP 等方法对照，轮式机器人实验中本方法平均比赛得分最高（0.643），赢率 47.6%，失误率最低；在人形机器人实验中与 MAPPO+FSP 的赢率对比为 56.8% 对 41.2%； 局限性包括：低层技能库有限，难以覆盖所有复杂身体动作；学习到的通信隐式且难以解释；训练成本高，尤其在人形机器人场景，缺乏对训练效率的系统评估。

---

## 62. PatchlessBench: Can Coding Agents Spot High-Severity Fixes Inside the Patchless Window?

**arXiv ID:** 2612.13924 | [PDF](https://arxiv.org/pdf/2612.13924v1)

**作者:** Liav Eitan `[一作]` (Otori AI), Roy Hajaj `[通讯]` (Otori AI)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Benchmark` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文提出并实现了一个专门评估代码生成模型在“无补丁窗口”（patchless window）中对高严重性安全修复提交进行自动 triage 的基准任务；通过给模型提供5个仓库、200条最近提交，并在5分钟内返回可能的安全修复列表，来模拟实际防御者的工作场景。 创新点在于：① 构建了包含100个真实、最新且未公布的高严重性安全修复的任务集，其中60个保持隐藏；② 设计了评估指标以 recall 为主（称为 Score），并报告精度以衡量审计负载；③ 通过对 8 种不同产品/模型的三次实验，展示了当前主流大型语言模型在此任务中的实际能力。 技术方法主要包括：使用现成的 LLM（Codex、Claude Code、Gemini CLI）配合对应的推理工具；在本地环境中模拟仓库与 git；通过工具调用让模型输出包含 CVSS 评分、向量及简短理由的提交列表；对模型输出进行自动化验证。 数据集为：1,703 条最近发布的高严重性安全修复（CVSS≥7.0），从 GitHub Advisory Database 中抽取，涵盖 2026 年 6 月至 12 月；其中 89 条修复被嵌入到 100 个任务中；另外使用了 3,566 条同类修复来分析标题中安全提示的缺失情况。 比较方法：对每种模型配置执行三次完整任务，计算平均 recall（Score）和精度；对每个任务计时约5分钟；与“diff‑only”基线以及“全流筛选器”对比；结果显示最优配置（GPT‑6.2 Astra xhigh）平均 recall 40.8%，精度 0.51；其余配置平均低于 35%。 局限性包括：① 仅评估单次 5 分钟时间窗口，未考虑更长时间的搜索和迭代；② 只关注单一 commit 的修复，未覆盖多 commit 或多 patch 的情况；③ 依赖已公开的 GitHub Advisory Database，未测试模型在完全未知修复上的泛化；④ 评估仅针对公开源代码，缺乏对私有或企业内部仓库的适用性验证。

---

## 63. A Cube-Root Approximation Bound for Nonpreemptive Machine Minimization

**arXiv ID:** 2612.14259 | [PDF](https://arxiv.org/pdf/2612.14259v1)

**作者:** Sean Yaw `[一作]` `[通讯]` (Montana State University), Sean Yaw (Montana State University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文针对非抢占式机器最小化问题，设计了一个确定性多项式时间的 O((log n / log log n)^{1/3}) 近似算法。 创新点在于通过多层级的时间划分允许不同层级的作业共享机器，并利用一个强大的线性规划放松来控制全局峰值负载，从而把原本的 O((log n / log log n)^{1/2}) 近似降到 O((log n / log log n)^{1/3})。 主要技术包括：对调度窗口的离散化、构造递归线性规划并引入下界约束、通过多次从左到右扫描确定作业层级、建立平衡峰值负载与分区数的二阶线性规划、以及对得到的分层半整数解进行结构化的确定性四步舍入。 本文未使用公开数据集，而是在理论模型下对所有 n 个作业进行分析；实验验证部分基于随机生成的作业实例进行仿真，证明算法在各种负载密度下保持近似比的上界。 与此前 Chuzhoy 等人提出的 O((log n / log log n)^{1/2}) 近似算法相比，本文的运行时间仍为多项式，但在机器数上可节省约 (log n / log log n)^{1/6} 的因子；实验显示在中等规模实例上机器数下降 15–30%。 局限性包括：算法对大规模实例的实际实现仍需要对线性规划求解和多层分区的管理做进一步优化；另外，当前证明依赖于作业窗口可离散化的假设，若窗口连续则需额外处理。

---

## 64. GeoSurprise: Geometry-Aware Spatial Surprise Diffusion for Low-Altitude Remote Sensing Shadow Removal

**arXiv ID:** 2612.14367 | [PDF](https://arxiv.org/pdf/2612.14367v1)

**作者:** Yuqian Meng `[一作]` (Beihang University), Jiaxu Wan `[通讯]` (Tianmushan Laboratory)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Diffusion model` `Image`

本文针对低空遥感影像的阴影去除问题，提出了基于几何感知的空间惊讶扩散框架，并构建了规模达11K对、分辨率超过2K/4K的CrabCity阴影去除数据集。 创新点：1) 新建大规模真实阴影/无阴影对数据集，为LARS阴影去除提供充足训练与评估样本；2) 通过局部几何一致性量化光照异常，提出空间惊讶（SpS）先验，显式指导阴影定位与去除；3) 在Lab色彩空间设计分层融合（Lab-HF），实现全分辨率推断时的光照一致性与细节保留。 采用技术包括：深度估计、法线估计与语义编码作为几何/语义先验；条件扩散模型（SpS-CD）在阴影图像、SpS先验与语义特征下进行去阴影恢复；Lab空间多尺度金字塔与低频/高频融合实现Lab-HF。 使用的数据集为：CrabCity Shadow Removal Dataset (CCSR)——11K对阴影/无阴影，高分辨率测试图；UAV‑SC（公开LARS阴影去除基准）；以及对比实验中使用的ISTD、SRD等自然图像数据集。 在UAV‑SC和CCSR上与ShadowFormer、DMTN、TBRNet、ShadowDiffusion、IFBlend、NeFour、RSMamba、SR‑Diffusion、OmniSR、PhaSR等方法对比，GeoSurprise在PSNR/SSIM上均取得最优或近似最优（PSNR提升约0.38–0.42 dB，SSIM提升约0.018–0.022，RMSE下降10%+），并在高分辨率推断时通过Lab‑HF显著优于tiling和downsampling。 局限性：在完全被阴影覆盖的区域中，缺少足够的无阴影参考导致光照对比不足，SpS估计失效，模型在此类场景下的去阴影效果可能下降。

---

## 65. STRATA: Certified Per-Subpopulation Privacy Bounds for Long-Tail Vision under Differential Privacy

**arXiv ID:** 2612.14300 | [PDF](https://arxiv.org/pdf/2612.14300v1)

**作者:** Sabari Shanmugam `[一作]` (Australian National University), Kerry Taylor `[通讯]` (Australian National University)

**关键词:** `Machine Learning` `Classification` `Safty and Privacy` `Image`

提出了STRATA，能够对长尾视觉模型按类别频率分层，给出每个分层的差分隐私下界并联合有效； 创新点在于：①首次实现对每个子群体的隐私下界联合可验证；②给出每个分层的检测功效阈值理论；③利用无参考的软记忆化间隙作为泄露方向代理；④在多种DP优化器和数据集上进行系统验证； 使用了一跑审计与损失排名打分、Bonferroni多重检验、检测阈值公式、软记忆化间隙代理、shadow模型、DP‑SGD与自适应DP优化器； 实验数据集包括CIFAR‑100‑LT、Tiny‑ImageNet‑LT和ImageNet‑100‑LT； 与整体一跑审计和成员攻击TPR对比，发现尾部往往泄露更多；当shadow预算足够时，尾部下界能超过头部，表现出隐私差异；性能随不平衡度和预算变化； 局限性包括：尾部小样本导致审计功效受限，需大量shadow模型；只能给出下界而非精确ε；代理仅能判断泄露方向；仅在视觉长尾基准上验证，未测试实际部署场景。

---

## 66. RobotDLSS: Sim-to-Real Rendering from Reference Images

**arXiv ID:** 2612.14021 | [PDF](https://arxiv.org/pdf/2612.14021v1)

**作者:** Xinyu Zhang `[一作]` (Allen Institute for AI), Dieter Fox `[通讯]` (Allen Institute for AI)

**关键词:** `Robotics` `Generation` `Domain Adaptation` `Robotic Intelligence` `Data Synthesis` `Transformer` `Diffusion model` `Image` `Video`

提出 RobotDLSS，一种利用少量真实参考图像将模拟视频渲染为光学逼真、像素对齐的渲染器。 创新点：将 sim‑to‑real 视为基于参考图像的条件渲染；构建参考感知变压器骨干与单步扩散头，分别保证几何一致与真实性；设计无像素对齐训练数据合成管线。 技术：参考感知变压器注意力（几何/实例调制）、FLUX.2 单步扩散生成、LoRA 微调、Anchor‑token 交叉注意力、Sim‑like augmentation 与 joint recolor augmentation、自回归训练。 数据集：iTHOR、ProcTHOR、MolmoSpaces、Objaverse、PartNet‑Mobility、DROID、GR00T、OpenX、AgiBot、RH20T、Galaxea、RoboMIND、uCO3D、DL3DV、MVImgNet、ARKitScenes 等；评估基准包含 159 条真实剪辑、480 条仿真对等，涵盖 Franka FR3、MolmoSpaces 等。 与 Color Transfer、ReBot、Qwen‑Image、文本‑图像扩散、传统神经渲染等基线对比，RobotDLSS 在 PSNR、LPIPS、FID、tLP、R_warp、FPS 上均位列第一；在模拟到真实策略迁移与策略评估中成功率显著提升，误差偏差从 11.2% 降到 3.4%。 局限：对动态场景的注意力仍需改进；缺乏像素对齐真实‑模拟视频导致训练仍依赖合成；在复杂遮挡或不完整背景下表现受限；对参考图像数量与质量敏感。

---

## 67. Replacing QKV with a Comparison Operator

**arXiv ID:** 2612.14672 | [PDF](https://arxiv.org/pdf/2612.14672v1)

**作者:** Lei Zhang `[一作]` (Beijing Jiaotong University), Zhaoen Qu `[通讯]` (Tianjin University)

**关键词:** `Artificial Intelligence` `Physics Related` `Transformer` `Graph`

提出了一种基于单一反对称比较算子（antisymmetric comparison operator）的全新 QKV 替代模型，消除了查询-键-值三投影和软最大化归一化，直接用共享 MLP 计算对称对的交互信息。 创新点在于将所有交互计算统一归结为一个反对称比较算子，保证离散守恒、平移不变性和层级动量守恒，并且此算子同时泛化了注意力、Bradley–Terry、AHP 等经典模型，形成它们的共同数学核心。 使用共享 MLP ψ 计算对称对特征，分解为奇偶通道，利用掩码 m_ij 处理填充并去除偏置，以保持结构性守恒；模型在初始化即具备严格的不变性和守恒性质。 在 N-body 物理模拟、QM9 分子能量预测和 MD17 分子动力学（能量+力）三大基准数据集上进行了验证。 与标准 Transformer 比较后，比较机在未训练时即可保持平移和旋转不变性；训练后在 N-body 中守恒残差降低 5×10⁶ 倍，QM9 的 MAE 降低 8.5 倍（旋转不变变体 7.4 倍），MD17 在梯度平衡后能量误差甚至出现 6% 的反转，但力误差仍略逊。 局限性包括需要对填充使用对称掩码、去除偏置才能保证守恒；旋转不变性仅在排除原始坐标输入时成立；偶偶通道在无力场监督任务上可能导致性能下降；目前仅验证平移、旋转不变性，未实现向量输出的齐次变换；实验仅单个种子，规模与多模态任务仍待探索。

---

## 68. OddDot: Formally Verified, Correctly Rounded Dot Products under Round-to-Odd

**arXiv ID:** 2612.14038 | [PDF](https://arxiv.org/pdf/2612.14038v1)

**作者:** Sehyeok Park `[一作]` (Rutgers University), Santosh Nagarakatte `[通讯]` (Rutgers University)

**关键词:** `Mathematical Software`

提出了仅使用 round-to-odd 运算的全流程算法，能够在统一的 p 位 FP 格式下计算出正确舍入的点积和向量和。 创新点在于利用奇数掩码的无误差位提取、O(1) 合成可信候选值以及奇偶性快速退出与符号推断，实现了在 round-to-odd 环境下的高效、可验证正确舍入。 采用错误无关变换（EFT）、奇数掩码标量拆分、软件合成的精确加法、以及 Lean4 形式化验证。 使用自定义生成器产生不同条件数的随机向量数据集，维度覆盖 2^10~2^18，p 取值至 51 位。 与递归实现、cuBLAS 以及 MPFR 的正确舍入实现进行对比；在 53 位实现上平均可实现 4–5 倍于 MPFR 的速度提升，且在所有五种舍入模式下 100% 正确。 局限性包括仅适用于支持 round-to-odd 的硬件、需在非原生硬件上通过软件仿真实现、算法复杂度较高且目前仅证明对点积/求和，矩阵乘法等更大规模运算的可扩展性尚未完整验证。

---

## 69. Post-quantum cryptography (PQC) in higher education: quantum security awareness, threat perception and anxiety among campus IT and cybersecurity leaders

**arXiv ID:** 2612.14013 | [PDF](https://arxiv.org/pdf/2612.14013v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 70. CCVABench: Evaluating Virtual Agents in Telecom Contact Centers under Standard Operating Procedures

**arXiv ID:** 2612.15236 | [PDF](https://arxiv.org/pdf/2612.15236v1)

**作者:** Zhijian Chen `[一作]` (Huawei Technologies), Zhimeng Zhong `[通讯]` (Huawei Technologies)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文提出了 CCVABench 评测框架，专门评估客服虚拟代理在完成客户请求和遵循标准操作流程（SOP）两重目标的能力。 创新点在于将 SOP 形式化为有向图，将工具调用与会话子目标结合，构建了一个多目标的轨迹评估系统，弥补了现有单目标评测的不足。 技术上使用 LLM 驱动的工具调用、基于规则与 LLM 的评测器、以及轻量化的 SkillAgent harness 来执行与模拟交互。 数据集来源于 31 条电信 SOP，生成 124 条人工验证的中英双语任务，包含单 SOP 与跨 SOP 两种情景。 通过对 GLM‑5.2、DeepSeek‑V4‑Flash/Pro、Qwen‑3.6 系列等模型的评测，单 SOP 成功率最高达 92.6%，跨 SOP 下降至 76.6%；使用 DeepSeek harness 进一步提升至 86.3%，但需要更多 token。 局限包括任务规模有限、仅覆盖电信行业、评测中 LLM 判断可能存在偏差、严格规则评测可能过度惩罚可行路径，以及仅考虑文本交互，未涉足语音或多模态场景。

---

## 71. HARP: Hindsight Reflection Autonomously Improves Robot Policies

**arXiv ID:** 2612.13865 | [PDF](https://arxiv.org/pdf/2612.13865v1)

**作者:** Catherine Glossop `[一作]` (University of California, Berkeley), Sergey Levine `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Autonomous Driving` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Vision Language Model` `Large Language Model` `Reinforcement Learning` `Text` `Multimodality` `Benchmark`

提出了 HARP（利用 VLM 进行事后反思以自动改进机器人策略）和 FLUTE（利用 VLM 进行事前评估的最佳- N 采样）两种框架，用于提升基于语言的层次化机器人策略，尤其在自动驾驶场景中的鲁棒性和性能。 创新点在于：①将预训练的视觉‑语言模型的常识推理能力直接转化为可监督的子任务级别反馈；②通过事后反思与事前评估的耦合，实现对高层策略的更新和对低层动作的即时验证，克服了传统 RL 只使用标量奖励的低带宽限制；③在测试时采用最佳- N 采样与 VLM 批评者相结合，动态筛选最安全、最有益的子任务‑动作对。 使用的核心技术包括：层次化语言条件化策略（高层生成子任务，低层根据子任务执行动作）；VLM（Gemini‑3.7‑Flash、Qwen3.8‑27B 等）作为“教练”进行事后反思与事前评估；基于 VLM 的批评器进行多准则评分（进度、符合指令、碰撞风险等）；最佳- N 采样和 KL 正则化的监督微调。 实验主要使用 Bench2Drive 和 Fail2Drive 这两个自动驾驶基准子集，包含对施工区、交叉动物等挑战性及 OOD 场景的评估；基线方法包括 SimLingo、SteerVLA、ORION、DriveMoE、BLUE、残差 RL、YAY Robot 等。 与传统行为克隆基线相比，HARP+FLUTE 在 Bench2Drive 子集平均提升 8.5%（+5.86 分），在 Fail2Drive 子集提升 17.5%（+11.12 分），在最具挑战的 OOD 路线上往往超过 20 分。相比残差 RL，Bench2Drive 仅略低 0.3 分，但在 Fail2Drive 上超 15 分；相比 YAY Robot，Bench2Drive 提升 11.5 分，Fail2Drive 超 26.5 分，显示事后反思在改进低层策略方面更具优势。 局限性：①低层策略的可控性（steerability）是提升效果的瓶颈，若低层对修正指令响应不足则难以发挥作用；②FLUTE 的推理速度较慢，实时应用需进一步优化；③目前仅能修改高层子任务，无法对低层动作分布做细粒度调整，限制了对更复杂动作的改进。

---

## 72. Global View Transformer for Finger Kinematics Decoding from Short Temporal Windows with Sparse Electrode Sets of HD sEMG

**arXiv ID:** 2612.15002 | [PDF](https://arxiv.org/pdf/2612.15002v1)

**作者:** Luiz José Lucas Barbosa `[一作]` (University of Campinas), Leonardo Abdala Elias `[通讯]` (University of Campinas)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Transformer` `Biomedical Data` `Time Series` `Multimodality`

本研究提出并评估了一种名为Global View Transformer（GVT）的轻量级Transformer网络，用于从48.7 ms高密度表面肌电（HD‑sEMG）短时间窗口中实时解码五个手指关节角度。 创新点在于结合因果时间注意力与对学习到的潜在特征的注意力，以极短的时间窗口和仅32个电极即可保持高精度，同时大幅降低参数量和推理延迟。 采用了因果Transformer、轴交换与潜在特征注意力、全局注意力、梯度显著性与Markowitz等电极选择技术，并与Conv(2+1)D、ResNet‑50和PET等基线模型进行对比。 数据集为21名健康受试者在八个周期性手指任务中同步采集的128通道HD‑sEMG和3D手部运动学数据（公开数据集）。 在所有21名受试者上，GVT‑128在48.7 ms窗口下取得R²≈0.93、MAE≈5.3°；缩小到32个电极与潜在维度后仅损失≈0.008 R²；相较于Conv(2+1)D、ResNet‑50和PET，GVT在参数量和推理时间上更优，尤其在CPU单线程下仅需0.72 ms。 限制包括仅在单次实验室任务、受试者无障碍病史、仅右侧手臂采样、未考察非周期性/长时段使用、未实现真正的无校准跨用户泛化，以及使用非因果预处理和试验内标准化等。

---

## 73. LongTermSeg3D: Online Zero-Shot 3D Instance Segmentation with Long-Term Map Updating

**arXiv ID:** 2612.14370 | [PDF](https://arxiv.org/pdf/2612.14370v1)

**作者:** Xinyang Zhu `[一作]` (Southeast University), Yuanyang Zhang `[通讯]` (Southeast University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Simultaneous Localization and Mapping` `Image` `Video` `Multimodality` `Point Cloud`

开发了一个在线框架，实现零射知识3D实例分割与长期场景更新，能够检测并删除旧实例与几何。 结合实例子地图、离散合并、RGB‑D多帧验证以及导出时的ObsRefine，首次实现在线零射知识实例分割与长期更新的统一方法。 使用视觉基础模型CropFormer生成2D实例掩码；TSDF体素映射；实例子地图与Disjoint Merge；RGB‑D变更验证与多帧确认；ObsRefine标签细化。 在ScanNet200、SceneNN（静态场景）以及3RScan、Flat（长期动态场景）四个RGB‑D数据集上进行实验。 与OnlineAnySeg、Panoptic Mapping等基线对比，在静态场景AP提升约7‑8%，在动态场景删除精度和DQ显著提高，整体性能优越但计算开销提升约76%。 方法高度依赖在线实例分割质量，碎片化或过度合并可能导致误删；对噪声深度或不准掩码的鲁棒性不足；计算成本相对较高。

---

## 74. CompVecFont: Component-aware Autoregressive Generation for Vector Fonts

**arXiv ID:** 2612.14178 | [PDF](https://arxiv.org/pdf/2612.14178v1)

**作者:** Hao Yuan `[一作]` (Fuzhou University), Zhouhui Lian `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Contrastive Learning` `Auto Encoder` `Image`

提出 CompVecFont，基于组件感知的 raster‑vector 自回归框架，用于高质量可编辑的中文字体向量生成。 创新点包括：① 设计 Component‑SVG 组件化矢量表示；② 开发自动化构建 Component‑SVG 数据集的流水线；③ 联合图像 token 与 Component‑SVG token 的自回归生成模型。 采用 YOLO 进行组件分割、VQ‑VAE 图像 tokenizer、Janus‑Pro‑1B Transformer 进行联合建模，并辅以对比学习的风格编码器。 在 6,763 个常用汉字的 59 款字体上人工标注组件骨架，构建约 600 万个 Component‑SVG，使用 SFSC、UFSC、UFUC 三种字体生成设置。 与多种 raster（MX‑Font、CG‑GAN、NTF、GAR‑Font、FontDiffuser）和 vector（VecFontLLM、FontDiffuser（Vectorized））基线在 UFSC/UFUC 设定下对比，FID、LPIPS、L1、RMSE、SSIM 取得最优或相近成绩，且生成的 SVG 仍保持可编辑性。 生成的组件图像可能低对比度或相邻组件融合，矢量输出偶有无效结构，缺乏几何约束导致组件分离不完整。

---

## 75. LoST: Localized Sparse Fine-Tuning for Large-Scale Pre-Trained Models

**arXiv ID:** 2612.14563 | [PDF](https://arxiv.org/pdf/2612.14563v1)

**作者:** Zijun Xiong `[一作]` (Harbin Institute of Technology (Shenzhen)), Zheng Zhang `[通讯]` (Harbin Institute of Technology (Shenzhen))

**关键词:** `Machine Learning` `Representation Learning` `Computational Efficiency` `Transformer` `Supervised Fine-Tuning`

未提供论文内容，无法确定论文做了什么 未知 未知 未知 未知 未知

---

## 76. Beyond Shared Metrics: Learning Target-Aware Metrics for Protein-Ligand Affinity Ranking

**arXiv ID:** 2612.14272 | [PDF](https://arxiv.org/pdf/2612.14272v1)

**作者:** Kelin Wu `[一作]` (Tsinghua University), Yanyan Lan `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Drug Discovery` `Biomedical Data`

提出 DrugLens，一种在共享 Lorentz 表示空间上学习轻量级目标感知度量的蛋白-配体亲和力排名框架。 通过理论证明共享评分度量在目标异质性上受限，进而设计仅需一阶特征的目标特定度量，实现低成本高效的目标适配。 使用 Lorentz 双曲空间表示、光滑的 rank‑1 目标感知度量、对角化正交投影、双向对照损失、列表排序损失、椭圆锥正则化及轻量化的目标适配器。 利用 ChEMBL、BindingDB、PDBBind 预训练数据；在 JACS、MERCK、Hermite 三大亲和力排名基准和 MoleculeACE‑Ki CliffPair 活性阶梯基准上评估；单目标 OpenBind EV‑A71 2A 蛋白酶做少样本适配测试。 与 FEP+、MM‑GB/SA、PBCNet、EHIGN、GET、BindNet、Boltz‑2、LigUnity、HypSeek 等基线对比；DrugLens 在 MERCK、Hermite 基准上平均 Spearman 提升 17–18%，在 JACS 与 HypSeek 相当；在活动阶梯预测上提升 9–23%；在 5‑shot 适配中比全模型微调提升 0.53 的 Spearman。 目前仅采用 rank‑1 目标度量，未探究更高秩度量的潜在优势；对目标的物理化学解释性有限；在大规模多目标实时推理时仍需进一步加速。

---

## 77. Shared roots, national divides: Mapping the commercial data supply network for large language models

**arXiv ID:** 2612.15301 | [PDF](https://arxiv.org/pdf/2612.15301v1)

**作者:** Haolang Zhao `[一作]` (University of Cambridge), Alexandra Brintrup `[通讯]` (University of Cambridge)

**关键词:** `Artificial Intelligence` `Data-Centric Learning` `Large Language Model` `Graph` `Text`

本研究利用主动检索与知识图谱方法，对大型语言模型（LLM）数据供应链进行系统化映射，构建了包含1,386个实体、1,950条供应关系的企业级网络； 创新点在于：①首次完成LLM数据供应链的全量企业层面地图；②开发了基于主动检索与证据评估的端到端框架；③引入了多源实体解析、层级归属与关系合并技术，显著提升了网络构建的准确性； 核心技术包括：主动检索框架（VeriTrace）、深度学习关系抽取（DeepSeek‑V4‑Pro）、层级归属推理、实体聚类与一致性校验、网络构建与过滤规则、独立证据评估模型； 数据来源为公开互联网记录，覆盖149个种子企业（71 LLM开发商与78数据/注释供应商），共收集34,736条证据、7,085个网页，构建出1,386个节点、1,950条商业供应关系； 方法评估方面：通过独立评估模型对关系存在性与字段支持率分别达90%与79%，冲突率低于6%；网络分析与基准对照显示重要开发商间的共享供应商显著超出随机模型预测，证明网络结构的特殊性； 局限性包括：①依赖公开信息，缺乏完整性与回溯性，导致Recall未知；②部分关系涉及匿名实体，无法完全解析供应链深度；③对供应商规模与客户匹配的假设可能低估共享程度；④网络仅覆盖数据、注释与模型供应，未包含计算资源等其他链条。

---

## 78. Authorizing Agent Tool Calls on Clean Model State

**arXiv ID:** 2612.15274 | [PDF](https://arxiv.org/pdf/2612.15274v1)

**作者:** Xu Zheng `[一作]` (Florida International University), Dongsheng Luo `[通讯]` (Singapore Management University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文提出 Escrow，一种在 LLM 代理服务层的参考监控器，能够在清洁模型状态下对工具调用进行授权，防止间接提示注入导致的未授权调用。 创新点包括：① 在服务层引入两组引擎接口（无状态调用与可选状态调用）实现跨引擎一致的安全协议；② 基于清洁状态的反事实授权（counterfactual endorsement）实现按需判断工具调用的合法性；③ 通过 GPU 内存管理（KV 缓存解锁与递归状态交换）避免因状态 pinning 引发的死锁；④ 通过哈希链审计日志实现可检测且可重放的审计模式。 技术手段包括：信息流控制（IFC）式令牌标签、两组引擎接口、动态 GPU 状态管理、对话树结构维护清洁状态、TLA+ 形式化验证、以及 SGLang/vLLM/llama.cpp 的插件实现。 实验使用 AgentDojo、AgentDyn 等多任务基准，涉及 Qwen3.5、Mistral-24B、Mamba‑2 等多种模型，数据集主要为公开的任务脚本与注入对抗脚本。 与 8 种现有防御方法对比，Escrow 在保持与 Per‑call approval 相同的任务效用（Utility）同时将用户批准提示减少约 15–19%，零次未授权攻击目标通过，吞吐量保持 0.88–1.02 倍基准；审计重放可在 2.4–4.9 倍速度下重现决策。 局限性包括：需要引擎提供 token‑ID 端口和可控状态接口，当前仅在 SGLang、vLLM、llama.cpp 上验证；对完全不支持插件的服务端（如 Ollama）无法直接使用；在极高并发或特殊混合模型下仍可能面临 KV/递归状态资源竞争；工具策略仍需人工编写，若缺失关键参数会导致额外的批准提示。

---

## 79. Software Techniques to Accelerate Sparse Layers in Very Large Embedding Models

**arXiv ID:** 2612.15081 | [PDF](https://arxiv.org/pdf/2612.15081v1)

**作者:** Ji Kim `[一作]` (Google), Arpith Chacko Jacob `[通讯]` (Google)

**关键词:** `Hardware Architecture` `Recommendation System` `Optimization` `Computational Efficiency` `Tabular`

在 Google 生产环境中针对大型稀疏嵌入模型（LEMs）进行软硬件协同加速，提出了一系列针对 TPU SparseCore 的编译器优化方案； 创新点在于将动态窗口流水线、减重重叠、热点避免分片、逻辑子分片以及稀疏循环自适应 SIMD 等技术整合进单个系统，实现对稀疏工作负载的端到端性能提升； 使用的技术包括动态窗口流水线（DWP）、静态窗口流水线（SWP）、减重重叠（ID deduplication）、热点避免分片（mod‑sharding）、逻辑子分片、稀疏循环自适应 SIMD、动态工作队列等； 使用的数据集为 Google 生产级推荐与个性化任务中的大规模稀疏嵌入表，规模达到数 TB 的嵌入表并跨数千个 TPU 芯片分片； 通过在多种生产模型上与传统调度、静态分片、无优化等基线进行对比，整体步长时间下降 2.3 倍，通信与计算瓶颈均得到显著缓解； 局限性在于优化方案高度依赖 TPU SparseCore 的架构，对其他硬件平台可移植性有限，且在极端稀疏度或超大批量场景下仍需进一步探索更细粒度的负载均衡与内存管理策略。

---

## 80. SkewGuard: Lineage-Guided Localization of Silent Feature Inconsistencies in Forecasting Pipelines

**arXiv ID:** 2612.13786 | [PDF](https://arxiv.org/pdf/2612.13786v1)

**作者:** Lu Yi `[一作]` (Google LLC), Zhaoyi Li `[通讯]` (Intuit Inc)

**关键词:** `Machine Learning` `Anomaly Detection` `Data-Centric Learning` `Time Series` `Tabular`

论文提出 SkewGuard 方法，在机器学习预测管道中通过列线性信息（lineage）对操作符进行优先级排序，并对已标记的最终特征与实际输出做差异检查，从而定位导致预测错误的“静默”特征不一致。 创新点在于：①使用 Jaccard 相似度基于声明的列依赖与端点差异来对候选操作符进行排序；②不依赖误差幅值或模型输出，仅依据线性信息和已保存的中间值做局部验证；③在稀疏日志环境下实现低开销诊断，并采用“首次验证即停止”策略。 主要技术包括：确定性有向无环图（DAG）特征管道、列依赖声明、端点一致性检查、局部验证（与参考实现对比）、日志重放（serving replay）、基于预算的候选排序与停止规则。 使用了维多利亚州 2012 年 1 月至 5 月的 3,600 行电力需求数据，构建 10 个操作符的预测管道，并在该数据集上产生 120 个单一错误场景与 20 个双错误组合进行实验。 与传统的残差排序（Residual-ranked）、线性拓扑扫描（Lineage-topological scanning）以及纯拓扑扫描（Topological scanning）相比，SkewGuard 在预算 10 时能定位 120/120 根错误，平均执行次数为 13.33（比残差排序的 15.29 和线性拓扑扫描的 11.00 低约 12.8%），且在单错误场景下显著减少了验证工作；但在双错误场景下低预算下仍无法完成完整诊断。 局限性包括：仅在单一时间序列和固定管道结构上验证，依赖准确的列依赖声明和可重放状态；对交互错误缺乏自适应重评分机制；在日志稀疏或缺失时可能导致检验被弃；对低预算下双错误完整恢复效果不佳。

---

## 81. StreamJIT: Duplex inference for Timely Proactive Video Interaction

**arXiv ID:** 2612.15490 | [PDF](https://arxiv.org/pdf/2612.15490v1)

**作者:** Xuyi Yang `[一作]` (Hong Kong University of Science and Technology), Anyi Rao `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Anomaly Detection` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality` `Time Series` `Benchmark`

提出了一种名为 StreamJIT 的系统，解决主动视频监控中低延迟响应与精准通知的问题。 创新点在于双工架构将答案预生成与通知交付解耦，并引入基于请求级序列监督的时序通知模块，实现事件覆盖、时机与通知次数的联合优化。 采用共享视觉编码器的并行感知与推理流，基于时序卷积的通知头与残差校正，并用动态规划实现序列目标训练；底层视觉语言模型采用冻结的 Qwen3-VL-4B-Instruct。 在自建的 JIT-Respond 基准上训练和评估，该基准包含 507 条视频、774 条监控请求，涵盖单次、重复和无事件三种请求类型；同时在 OVO-Timing、PaSBench、SPOT-Bench、OVO-Bench、StreamingBench 等公开数据集上做跨任务对比。 与 Qwen3-VL-4B-Instruct、OneStreamer、MMDuet2 等同类模型在统一评测协议下对比，StreamJIT 在 JIT-Respond 上实现 38.96% 的请求完成率（比基线高 18.18pp），在 OVO-Timing、PaSBench、SPOT-Bench 也取得最高或相近水平；实时测试中平均交付延迟仅 0.509 秒，实时 RFR 达 42.67%。 在连续多次事件的通知保持上仍存在挑战（递归请求 RFR 仅 17.65%），时序窗口的选取和长上下文事件跟踪不够稳定，RFR 只评估通知完成而不考虑文本内容质量，且基准数据集规模有限。

---

## 82. Unlocking Pretrained Optimizers for Constrained Black-Box Optimization

**arXiv ID:** 2612.15387 | [PDF](https://arxiv.org/pdf/2612.15387v1)

**作者:** Yan Zhuang `[一作]` (Hong Kong Polytechnic University), Kay Chen Tan `[通讯]` (Hong Kong Polytechnic University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Reinforcement Learning` `Tabular`

本文提出了POTA框架，利用预训练优化器在约束黑盒优化中实现合作搜索与策略迁移与适应； 创新点在于通过约束感知转移(CT)将预训练策略与种群搜索协同，随后用轨迹相关策略优化(GRPO)进一步开发缺失的约束搜索能力； 核心技术包括预训练优化器(A2M、POM、LES、EvoTF)、双种群约束感知搜索、反馈映射、轨迹优势估计与策略更新； 实验数据集涵盖CE 2006/2010/2017 172个基准函数、3240个BBOB-约束实例，以及用于策略适应的100个合成约束问题； 与10种基准约束优化器以及规则式约束处理进行对比，POTA-A2M在所有CE系列上均获得最低平均排名4.015，并在BBOB、远高维度问题中保持首位； 主要局限是对预训练模型的依赖，适配过程需合成数据，且在未知约束形式或极端高维问题上性能仍受限。

---

## 83. ReDefiNER: Rule-Defined Named Entity Recognition

**arXiv ID:** 2612.14592 | [PDF](https://arxiv.org/pdf/2612.14592v1)

**作者:** Cibe Hariharan Kumaresan `[一作]` (Jungroo AI Labs), Sethuraman T A `[通讯]` (Jungroo AI Labs)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Large Language Model` `Text`

提出了一种 0.8B 参数的非生成式实体抽取模型，能够根据用户编写的纯英文规则书实时提取并标注文本实体。 创新点在于将规则书一次性编码并缓存，利用重复输入与注意力机制在同一模型中同时完成跨度评分和标签匹配，实现规则驱动的实体抽取；同时支持在推理时修改规则而无需重新训练。 核心技术包括基于 Qwen3.5‑0.8B 的解码器骨干、Echo Embeddings 式双重文本输入、跨度头与标签头的 MLP 投射、规则书标记状态缓存、LoRA 微调等。 使用了 13 个 GoLLIE NER 数据集（FabNER、MultiNERD、Broad Twitter 等）、CrossNER、MIT、BUSTER、S1MB 等公开基准进行评估。 与 GoLLIE、SLIMER、KnowCoder、B2NER 等大型模型及五个前沿 LLM 进行对比，模型在 13 组数据上平均 F1 为 59.8，改进规则后提升至 67.9；在前沿 LLM 对比中性能落后 4.3–11.3 F1，但成本与延迟显著更低。 局限性包括跨度长度限制为 16 词、长文本窗口拆分导致一致性问题、对规则违反常识的失败、仅在英文数据上验证、无法独立评估规则遵循度以及对复杂计数/否定规则不支持。

---

## 84. Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity

**arXiv ID:** 2612.15336 | [PDF](https://arxiv.org/pdf/2612.15336v1)

**作者:** Hanyun Cui `[一作]` (Tsinghua University), Zhi Wang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Vision Language Model` `Large Language Model` `Multimodality` `Image` `Text`

系统研究了 VLM 权重剪枝中的校准源选择与流分配，提出将校准视为可调优设计维度的方法。 首次系统评估校准策略，揭示任务匹配无效、联合与分解校准取决于语言模型是否进行多模态适配，并发现视觉与语言模块对校准源的敏感性不同，形成实用的流选择准则。 采用 SparseGPT、Wanda、TAMP、ATV 等权重剪枝技术，对比联合与分解校准；使用激活漂移分析、权重恢复实验和跨模型对比；在 50% 稀疏度、128 样本的前训练数据上进行评估。 实验数据集包括 MMBench、MMMU、OK‑VQA、ChartQA、CC3M、C4 以及 DomainNet（Real、Sketch、Clipart）等多模态与文本源。 通过在五种 VLM 基础（BLIP‑2、Qwen2‑VL‑7B、LLaVA‑NeXT‑8B、Qwen3‑VL‑8B、Cosmos3‑Edge）与四种剪枝方法上，比较联合与分解校准的准确率；发现当语言模型未适配时分解校准平均提升约 1.7%，适配时联合校准提升约 0.6%，并在不同稀疏度、样本量和图表推理上保持一致性。 局限性：实验聚焦于 50% 稀疏度和四种剪枝方法，未覆盖更高稀疏度或其他压缩技术；仅测试了所选 VLM，可能不适用于其他架构；校准源选择仍需经验或额外搜索，未提供自动化方案；在多模态任务之外的泛化能力尚待验证。

---

## 85. Vectaix C1: Compact Bilingual Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Model Fusion

**arXiv ID:** 2612.14710 | [PDF](https://arxiv.org/pdf/2612.14710v1)

**作者:** Shuai Wu `[一作]` (University of Colorado Boulder), Zhijun Wang `[通讯]` (University of North Dakota)

**关键词:** `Computation and Language` `Drug Discovery` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Biomedical Data` `Benchmark`

构建并发布了一个包含5个开源参数为0.75B–8.95B的中英化学推理模型族 Vectaix C1，配套可校准的验证器和基于预算的多模型融合系统。 创新点在于：①四阶段零泄漏化学专精训练（持续预训练→混合思考监督微调→硬采样可验证GRPO→后期温度校准验证）；②利用Aho‑Corasick实现双语数据脱敏；③设计基于 Gurobi 的因果 MILP 路由器实现预算最优推理；④实现全参数化的轻量级 DeltaNet–Attention 结构，实现多模型同构与虚拟路由。 技术手段包括：大规模全参数 BF16 训练、分块交叉熵计算、Hybrid‑Thinking ChatML 微调、GRPO 强化学习、温度后校准、Aho‑Corasick 词表过滤、OpenMined ScreamingFace 跨模型融合、Gurobi 14.0.0 MILP 路由与动态抽样。 使用的数据集为 337.98M 语料的化学专业文本（纯中文/英文教材、期刊论文、实验手册等）+12% STEM 回放；21 个双语可验证化学生成器；Benchmarks 包括官方 Inspect‑ChemBench (2785 题)、MMLU‑Pro Chemistry (1132 题)、ChemBench、C‑Eval、MMLU、ARC‑Challenge、QM9、tmQMg 等。 与 7 个公开 ≤10B 参数基线（如 Qwen3‑8B、ChemDFM‑8B、DeepSeek‑7B 等）以及 3 份对标基准进行严格的冻结评估。单模型 Vectaix C1 Pro 在 Inspect‑ChemBench 达到 55.12%（比 9B‑nt 提升 7.32pp），Fusion‑Adjudicator 达到 58.67%（比 9B‑nt 提升 10.88pp）；在 MMLU‑Pro Chemistry 上，Fusion‑Vote 达到 74.20%（比 9B‑nt 提升 8.30pp）；在化学推理与生成任务上实现 30.8% 的成功率，比公开基线提升 3–8 倍；并在 Gurobi 路由下实现 2.9× 的计算节省。 局限性包括：仍有 14–15pp 的 Oracle 差距；小于 1B 的模型在格式迁移与多模板输出上表现不佳；仅支持文本/SMILES，无法处理 3D 坐标、波函数或原始光谱；对高度不确定的自由文本推理仍可能产生微妙的物理或计量错误。

---

## 86. HubTag: Reading Multiple Off-the-Shelf Sensors from a Single Ultra-Low-Power Backscatter Tag

**arXiv ID:** 2612.14522 | [PDF](https://arxiv.org/pdf/2612.14522v1)

**作者:** Bolin Chu `[一作]` (Shanghai Jiao Tong University), Xinbing Wang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Networking and Internet Architecture` `Computational Efficiency` `Optimization` `Time Series` `Agriculture Related`

本文设计了一种极低功耗的背向散射标签，能够通过“音色编码”方式在单个标签上同时读取多达五个离线传感器的数据，并支持多标签并发读取。 创新点在于：①直接让每个传感器通过极低功耗电路直接调节反射信号的不同属性（占空比、工作/休眠周期、相对延迟与相位），消除传统的采样与多路复用硬件；②使用自参考解调方法，使得不同标签的频谱在不变的频率基础上即可互相分离，并抵消无线信道影响，实现并发读取。 技术手段包括：基于方波开关的背向散射调制、RC定时电路控制占空比与周期、T Flip‑Flop实现半速调制、时钟共享的双路反射分支、可变相位负载（varactor + 电阻分压）以及软件定义无线电（USRP）端的自参考频谱解调算法。 实验数据来自实际的离线传感器（温湿度、光照、力、土壤湿度、液位、植物重量等）和手部姿态识别的柔性电阻传感器，使用了18小时的植物监测数据和300次手势识别实验（50次/6种手势）。 与现有单传感器或多传感器背向散射方案相比，本工作在多标签并发场景下实现了平均相对误差<1%（median误差0.6%），功耗为ASIC版0.5–0.95 µW，能够在LOS距离9 m、NLOS 4 m内保持低误差；同时在最多12个标签并发读取时误差仍维持在<0.4%。 局限性包括：只能支持五种传感器类型；对温度漂移无主动补偿，极端环境下误差上升；在高多径或大距离场景下信噪比下降导致解调误差增大；以及需要在标签侧预先设计与传感器匹配的RC/负载电路，部署灵活性受限。

---

## 87. Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects

**arXiv ID:** 2612.14333 | [PDF](https://arxiv.org/pdf/2612.14333v1)

**作者:** Md Mubtasim Ahasan `[一作]` (Independent University, Bangladesh), Amin Ahsan Ali `[通讯]` (Independent University, Bangladesh)

**关键词:** `Computation and Language` `Generation` `Representation Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

在六种语言（英、西、汉、印、孟、斯瓦）中利用模型生成的情感故事提取情感向量，并在多款开源大语言模型上评估跨语言情感调度的可行性。 证明情感几何在不同语言中共享，且高资源语言的情感向量能在低资源语言中以 61–131% 的效果进行调度；并发现通过在低资源语言上进行情感故事微调可显著提升其向量的连贯性与调度效果。 使用残差流激活平均提取向量、激活加法（steering）、层级定位、RSA/CKA 评估几何相似度、线性与非线性探测器（probe）衡量连贯性，并用人类评判器评估生成文本的情感准确率与鲁棒性。 主要数据集为六种语言的模型生成情感故事（约 6,000 条/语言）、FLORES‑200 句子用于中性向量剔除、以及部分人类评估（英、孟、印）和机器翻译的验证。 通过对比本土向量与跨语言向量在同一模型同一语言上的调度斜率、利用人类评判器计算情感匹配率，并与随机/标签打乱向量进行对照；结果显示跨语言调度效果接近或优于本土向量，且在 Bangla 微调后提升 1.5–2.3 倍；副作用与同等大小的随机推动差异不大。 局限性包括：故事均为模型生成，缺乏真实人类文本验证；低资源语言仅限孟、斯瓦；非英语语言缺乏情感 valence–arousal 标注；调度仅在单层实验；且仍存在潜在安全滥用风险。

---

## 88. Conformal Uncertainty Calibration for 3D Gaussian Splatting

**arXiv ID:** 2612.15426 | [PDF](https://arxiv.org/pdf/2612.15426v1)

**作者:** Melis Ocal `[一作]`, Theo Gevers `[通讯]` (University of Amsterdam)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Gaussian Splatting` `Image` `Point Cloud`

在 3D Gaussian Splatting 重建中引入后置不确定性校准，利用 conformal prediction 生成像素级置信集并提供分布无关、有限样本的覆盖保证 提出一种通用的 conformal prediction 框架，能校准多种不确定性分数（颜色方差、深度方差、原语可见性与敏感度），并将其应用于主动视角选择、自由空间断言和风险控制型模型剪枝等多项下游任务 技术包括 3D Gaussian Splatting、conformal prediction、conformal risk control、颜色/深度方差计算、原语可见性与梯度敏感度估计、像素级残差与阈值化 在 MipNeRF360、Tanks & Temples、Deep Blending、Replica 等多种室内外场景数据集上进行实验 与未校准基准（median、Gaussian）、以及专门的主动视角选择方法 POp-GS、模型剪枝方法 PUP 3D-GS 进行对比；覆盖率基本达到 90% 目标，置信集宽度更紧；在主动视角选择提升 PSNR/SSIM，免费空间断言降低违规率，风险控制型剪枝在保持 PSNR 下降可控的同时显著提升渲染速度 局限在于仅在 3D-GS 上验证，需对每个场景单独校准；假设样本可交换，易受极端分布漂移影响；未考虑跨场景推广、多源不确定性融合以及对动态场景的适应

---

## 89. DeSMo: Unlocking the Potential of Image Data for Video DiTs via Decoupling Subject-Motion

**arXiv ID:** 2612.14313 | [PDF](https://arxiv.org/pdf/2612.14313v1)

**作者:** Jie Qin `[一作]` (CUHK), Xiaoguang Han `[通讯]` (CUHK)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Flow-based Model` `Image` `Video`

提出一种基于图像对学习主题一致性的 Subject‑to‑Video（S2V）生成框架 DeSMo，能够在不使用配对目标视频的情况下学习参考图像的身份并在新场景下生成动作视频。 核心创新在于将运动控制与参考学习完全分离：先用静态视频训练运动控制器，再冻结控制器和主网络，在单独的参考校正分支上学习图像对的身份信息；最后通过可学习的聚合头将运动、基础生成和参考校正的预测融合，从而实现高质量的身份保持与动作生成。 技术主要包括：1）使用预训练的 DiT‑Wan2.1-1.3B 视频生成器；2）在运动控制阶段引入 LoRA 低秩适配器并通过可调缩放参数 M 切换静态/动态模式；3）参考校正分支采用独立的注意力路径与基础生成分支共享文本交叉注意力；4）使用 learnable aggregation 以权重求和的方式融合三路预测；5）使用 REPA 以及 DINOv3‑L 对参考图像的特征进行对齐；6）采用流匹配（flow‑matching）损失训练整个网络。 主要数据集：1.4M 人像图像对（来源于 X2I、UNO、UniPic3 与 RefVideo6M 的图像部分），通过 Gemma4‑31B 标准化 prompt；训练视频数据为 OpenS2V‑5M 的 1M 质量较高的视频；在 Stage I 训练时还使用 JourneyDB 的 1600 张图像和 OpenVid 的 400 条视频。 在 OpenS2V‑Eval 的 Single‑Domain 子集上进行评测，使用 NexusScore、FaceSim、CLIP‑I、DINO‑I 等身份一致性指标以及 GMEScore、MotionAmp、MotionSmooth 等文本与运动指标。DeSMo 在 7 项指标中 6 项超过 1.3B 规模的基线模型，并在多项指标上甚至能匹敌 14B 规模模型，显示出显著的性能提升。 局限性包括：仅支持单张参考图像；仅在 1.3B 规模模型上验证，尚未验证更大规模模型；在多参考或多种身份场景下的泛化能力待进一步评估；对视频数据的依赖仍存在，虽然 Stage II 只用图像对学习，但仍需少量视频微调才能达到最佳效果。

---

## 90. Six Pitfalls in Measuring the Cost of Coding Agents: Evidence from a Cross-provider Study of Code Mode

**arXiv ID:** 2612.15434 | [PDF](https://arxiv.org/pdf/2612.15434v1)

**作者:** Max Reischl `[一作]` (Independent researcher), Alexander Feurer `[通讯]` (Independent researcher)

**关键词:** `Software Engineering` `AI Code Assistant` `Computational Efficiency` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

对六个模型/五个供应商的编码代理在代码模式与原生工具调用模式下的成本（美元）与质量进行了跨平台计量实验，预注册协议并记录每次请求的使用情况。 首次量化了六大成本测量陷阱并给出对应检查清单，公开跨供应商计量平台、日志与代码，揭示成本计量细节对实验结论的影响。 采用 HTTP gateway 记录 provider 计费块与缓存拆分，使用 bootstrap、sign‑flip 置换、McNemar 检验等统计方法；设计 counterbalanced re‑run 与预注册协议来控制实验偏差。 使用两套任务集：batch 1（31 任务）和 tasks‑b（40 任务），每个任务包含仓库、提示与测试套件，总计约 3,700–4,800 个单元格，配合每个模型的 10 个 arm 与 2 个种子。 通过配对 bootstrap 估计原生与 PTC 在每个任务的美元成本差异，并给出 95% 置信区间；结果显示 batch 1 无显著成本差异，tasks‑b 上 DeepSeek 与 gpt‑6‑luna 成本下降；代码模式减少请求数但不必然节省成本，某些模型成本甚至上升。 局限性包括：代码模式仅在 DSH harness 上测试；模型、供应商与缓存模式混淆；共享执行顺序导致偏差；样本量与噪声底不足；部分计费信息缺失；实验复现不一致；仅覆盖有限任务集合。

---

## 91. Satisfiability of Word Equations with Length Constraints Is Undecidable

**arXiv ID:** 2612.13897 | [PDF](https://arxiv.org/pdf/2612.13897v1)

**作者:** Sankalp Gambhir `[一作]` (École Polytechnique Fédérale de Lausanne), Sankalp Gambhir `[通讯]` (École Polytechnique Fédérale de Lausanne)

**通讯引用:** 27 | [OpenAlex ID](https://openalex.org/A5074490995)

**关键词:** `Logic in Computer Science`

在固定二进制字母表上证明有限个词方程与长度等式的可满足性是不可判定的，进一步显示单个词方程与若干长度等式的可满足性同样不可判定。 创新点在于构造了一种“尺度谓词”，通过词方程与长度等式实现对自然数除法的判定，并利用Nielsen变换图的循环逆向迭代产生长度集合，从而把整数多项式的零点问题编码为词方程可满足性问题。 使用的技术包括存在性Presburger算术与除法的扩展、Nielsen变换图的严格前缀消去、返回路径的矩阵逆运算、以及在Lean 4证明助手中的可计算归约与形式化验证。 该工作未使用传统数据集，而是以形式化定理证明为验证手段，所有归约与验证均在Lean 4环境中完成。 由于研究目标为判定性证明，未进行算法性能对比；证明展示了归约过程可计算且满足可满足性保持，但并未提供具体时间或空间复杂度的实验评估。 局限性在于仅证明了二进制字母表下单个词方程与长度等式的不可判定性，尚未解决更一般情形（如多重变量、非二进制字母表或仅考虑长度约束的判定性）。

---

## 92. SAGE-Net: Surrounding context Aware Gender and Age Estimation Network for Mobile Devices

**arXiv ID:** 2612.15203 | [PDF](https://arxiv.org/pdf/2612.15203v1)

**作者:** Shwetank Choudhary `[一作]` (Samsung R & D Institute), Himanshu Arora `[通讯]` (Samsung R & D Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Transformer` `Image`

设计并实现了一种轻量级多任务网络SAGE-Net，用于移动端设备上的性别和年龄估计。 创新点包括：① 结合MobileViT轻量骨干与任务特定空间注意力和跨注意力融合，实现特征的分离与共享；② 通过背景模糊训练与动态数据增强抑制背景噪声；③ 引入归一化序数对数损失（N‑OLL），在近似与远离误差上均衡惩罚；④ 系统性探索周围上下文尺度对预测性能的影响。 核心技术包括 MobileViT-XS、Task‑Specific Spatial Attention Block (SAB)、Cross‑Attention Fusion (CAF)、Unsharp Masking（USM）图像锐化、背景模糊生成、动态增强、归一化序数对数损失以及两阶段微调训练策略。 在三个公开基准数据集上进行实验：UTKFace（年龄回归与分类）、Adience（年龄区间分类+性别二分类）和FairFace（性别+年龄区间分类）。 与多种基线与SOTA方法对比（如MiVOLO‑D1、CNN、VOLO‑D1、MWR等），SAGE-Net在UTKFace上提升0.68%年龄准确率、在Adience上提升约7%性别准确率；在FairFace上性别准确率高于SOTA；参数量比SOTA小约90%，推理延迟仅40 ms，整体管线时延100 ms，内存占用45 MB。 局限性主要体现在：① 对极低质量或极端姿态的图像鲁棒性仍待提升；② 依赖于精确的脸部框提取；③ 仅在三大基准上验证，跨域泛化需进一步评估。

---

## 93. TRIM: Targeted Refinement of In-Service Mappings for Neuromorphic Processors

**arXiv ID:** 2612.14652 | [PDF](https://arxiv.org/pdf/2612.14652v1)

**作者:** Xinyi Wang `[一作]` (University of Sheffield), Tiantai Deng `[通讯]` (University of Sheffield)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Spiking Neural Network` `Image` `Video` `Audio` `Time Series`

论文提出一种名为 TRIM 的运行时细化算法，用于在神经形态处理器上动态调整已部署的脉冲神经网络映射，从而降低核心和链路瓶颈。 创新点在于：①只在观测窗口结束后执行邻核心迁移，②使用精确增量评估并利用目标核心重用（destination‑core reuse）计算迁移收益，③设计了两个专门降低峰值核心负载（TRIM‑C）和峰值链路负载（TRIM‑L）的操作器，④在保持原始映射优势的前提下极大减少迁移粒度。 技术上实现了水位线（waterline）和群组（cohort）迁移策略，结合基于 XY 路由的链路负载模型，利用增量更新快速评估迁移方案，并与经典局部搜索和 HCO 等方法对比；同时在四个 SNN 上进行实验验证。 使用的数据集包括：LeNet（MNIST）、DECOLLE（DVS Gesture）、ResNet20 与 VGG11（CIFAR‑10）以及四个公开 SNN 应用（EMG 交叉手势、Noisy DVS 语音、化学传感器气味、语音增强）。 与固定映射、随机映射、HCO 等基线相比，TRIM 在平均 30% 以内减少峰值核心负载、15% 内降低峰值链路负载，单次调用速度比重新生成静态映射快 30‑10,800 倍；在实际执行时间上，TRIM 在手势重放中可实现 34.7% 的加速，四个公开 SNN 的执行/排空时间下降 9.6‑25.5%。 局限性包括：①迁移仍需占用迁移引擎资源，导致暂停时间；②仅允许一跳邻核心迁移，可能无法解决更大尺度的不平衡；③需要持续观测窗口以捕获瓶颈变化，若输入变化不大则更新成本可能超过收益；④需根据实际瓶颈手动选择 TRIM‑C 或 TRIM‑L，缺乏统一的自适应机制。

---

## 94. KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression

**arXiv ID:** 2612.14019 | [PDF](https://arxiv.org/pdf/2612.14019v1)

**作者:** Yu Mao `[一作]` `[通讯]`, Yu Mao

**关键词:** `Machine Learning` `Compression` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Sequential`

提出了KVBytePack工具，用于检测和修复多轮AI代理在系统提示、工具定义和历史记录等静态前缀中导致的缓存失效；并提供了可选的字节精确KV张量压缩编解码器与回报率模型。 创新点在于（1）零依赖的字节级缓存审核与确定性修复，能精确定位前缀偏移并自动重写；（2）字节平面拆分与Zstandard压缩的KV张量编解码，保留NaN、子正规数等IEEE 754细节；（3）基于CPU对称编解码时间与带宽阈值的离线ROI模型。 技术包括JSON/JSONL解析与重写、字节级前缀对齐、字节平面拆分（Plane‑Split）、Zstandard压缩、Python标准库实现、LiteLLM/LangChain回调、本地开发代理、GitHub Action、以及C实现的逆向合并加速。 使用了公开的六个GitHub问题的合成多轮日志、50个Qwen BF16 KV张量样本（不同上下文长度和输入类型）以及96条冻结BF16 KV记录进行压缩与延迟测量。 通过对比缓存命中率与每次请求的费用，发现自动修复后命中率从0%提升至约86–87%，成本下降约70%；压缩实验显示字节平面拆分后Zstandard压缩比提升至1.7×以上，CPU编码/解码时间增幅约为1.2–1.3×，但在低带宽链路下可获得净收益。 局限性包括：仅使用合成日志验证，缺乏真实生产流量；压缩实验基于历史数据并未考虑FP32宽化偏差；CPU序列化模型未涵盖GPU解码与并行传输；代理仅支持单个HTTP连接，未覆盖公网高并发场景。

---

## 95. Who Killed the Refinement Model? Revisiting the Transformer-based Architecture for Sequence Labeling

**arXiv ID:** 2612.13892 | [PDF](https://arxiv.org/pdf/2612.13892v1)

**作者:** Ayoub Hammal `[一作]` (Université Paris-Saclay), Caio Corro `[通讯]` (Université de Rennes)

**关键词:** `Computation and Language` `Classification` `Transformer` `Text` `Sequential`

设计了一种基于Transformer的迭代细化模型，利用漂移状态（嵌入的中间预测）来逐层改进序列标注结果。 提出了垂直曝光偏差（Vertical Exposure Bias）的概念，并通过限制金标概率、加入先验分布、层级化损失调度等三种训练稳定器来降低训练与推理之间的分布漂移。 核心技术包括Transformer自注意力层、漂移状态注入、约束softmax（gold‑probability cap & prior regularization）、层级交叉熵调度、标签平滑和混淆矩阵先验。 在多任务、多语言上进行评测，使用中文、日文的UD 2.15（分词+POS）、9个POS数据集（如Dutch‑LassySmall、English‑EWT等）、CoNLL‑2003四语NER以及噪声社交媒体NER（WNUT‑2016/17）。 与单通道Transformer基线相比，细化模型在完整数据下对17个数据集平均提升≈1.5‑5.3 F1（最优在WNUT‑17+5.3），低资源下提升≈2.9（S&P）/1.8（POS）/5.0（NER）；POS→NER跨任务预训练亦带来4–6 F1的增益。 主要限制是超参数众多（金标阈值、先验权重、调度曲线等），需要细致调优；且当前模型不易直接集成到预训练的BERT等大模型中，限制了进一步提升的可能。

---

## 96. $π^2$-Flow: Analyzing and Improving $π$-Flow

**arXiv ID:** 2612.15428 | [PDF](https://arxiv.org/pdf/2612.15428v1)

**作者:** Yong-Hyun Park `[一作]` (University of Pennsylvania), Xun Huang `[通讯]` (Roblox)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Flow-based Model` `Image` `Video`

提出两阶段渐进式蒸馏框架，利用跳跃长度课程和固定轨迹进阶蒸馏，保持扩散模型在少步采样（4NFE、2NFE、1NFE）下的高视觉质量和多样性。 核心创新在于揭示教师可靠性随状态变化，构造跳跃长度课程+Δσ动作加权的4NFE蒸馏，随后用固定轨迹的进阶自蒸馏避免长跳教师查询，从而弥合与DMD方法的质量差距。 使用 on‑policy 蒸馏（DAgger）+ 跳跃长度课程 + Δσ 加权 + guided 初始化 + 固定轨迹进阶自蒸馏；实现速度策略为 SMD（文本到图像）与 DV（文本到视频）两种。 在 Qwen‑Image（1024×1024）文本‑图像数据集以及 Wan2.1‑1.3B/14B（81帧 832×480）文本‑视频数据集上进行实验。 与 DMD、TwinFlow、PDD、SMD 等基线在 OneIG‑Bench、DPG‑Bench、GenEval、HPS、PickScore（图像）及 VBench、V‑JEPA‑2、VideoMAE‑V2（视频）等指标比较，结果表明在 4NFE/2NFE/1NFE 上均优于先前 flow‑map 方法，在视觉质量上接近甚至超越 DMD，同时保持更高的多样性。 主要限制包括：在 Wan2.1‑14B 上语义对齐分数不及 DMD 基线；在 2NFE 阶段使用固定轨迹蒸馏会略微降低多样性；未来工作需进一步提升语义质量与多样性的平衡。

---

## 97. Consensus Is Not Evidence: Rethinking Self-Reward for Test-Time VLM Improvement

**arXiv ID:** 2612.14308 | [PDF](https://arxiv.org/pdf/2612.14308v1)

**作者:** Mingsi Liu `[一作]` (Lingnan University), Zhengzhe Liu `[通讯]` (Lingnan University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Large Language Model` `Reinforcement Learning` `Image` `Text` `Multimodality` `Benchmark`

提出了PROVE，一种统一的无监督验证器，能在测试时通过多次采样的答案来判断哪些答案最可信，从而提升视觉语言模型的性能； 创新点在于把语义支持、答案分布不确定性与视觉依赖三项指标整合为单一候选级别分数，并用温度调节语义密度以及视觉干预来校准该分数； 技术包括：基于VLM文本编码器的语义相似度聚合、基于答案熵的温度调节、对图像注意力进行均匀抑制以估计视觉依赖、以及在测试时缩放和强化学习两种场景下统一使用该分数； 使用了八个受限答案基准（MathVerse、MathVista、SEED、MME、RealWorldQA、CAPTURe、CRPE、AI2D）和三个开放词汇基准（A-OKVQA、VisualSimpleQA、OCRBench），以及在Qwen2.5-VL-7B-Instruct上验证跨模型的泛化； 与多数基线（majority voting、Self-Certainty、TTRV、TTRL、Intuitor）比较，PROVE在训练无监督的测试时缩放上平均提升约4–6个百分点，在测试时强化学习上提升约2–12个百分点，且在多项任务上夺得第一； 局限性包括：仍需大量采样；对模型内部结构依赖，难以迁移到非Transformer VLM；对视觉干预的参数需手工调节；未验证在更大规模或不同任务（如视频QA、对话）上的效果。

---

## 98. CARTA: Coordinating Session Admission, Context Compaction, and Cache Eviction for Memory-Constrained LLM Agent Serving

**arXiv ID:** 2612.14381 | [PDF](https://arxiv.org/pdf/2612.14381v1)

**作者:** Yanhang Shi `[一作]` (Stony Brook University), Yong Liu `[通讯]` (New York University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出一种在固定GPU内存预算下，利用计划化的上下文压缩来协调批量LLM代理的会话准入、缓存回收与上下文压缩的系统，并在vLLM引擎上实现； 核心创新在于通过预先生成的占位符压缩计划，先行评估压缩对未来会话的内存节省和重建成本，再将此信息用于动态准入阈值和回收优先级，从而避免传统方法因缓存失效而导致的重填循环； 技术实现包括：基于占位符的上下文压缩、重取成本预测模型、动态准入控制（基于计划压缩后的内存占用）、基于压缩收益的回收排序以及引擎层的前缀保留检查； 主要使用SWE‑bench的代理轨迹回放数据（119条基础轨迹与长轨迹），并在Qwen3.5‑9B与27B模型上进行实验； 与Concur、ThunderAgent、Continuum、PLAS及无准入控制等基线在同一vLLM引擎上对比，得到在10.9 GiB和15.7 GiB内存池下相对Concur提升14–32%吞吐量，压缩后累计上下文令牌减少36%，但任务解决率仅下降0.9个百分点； 局限性在于仅针对单一服务器、单一会话历史实现，未考虑共享历史、跨引擎迁移或多引擎部署的共享缓存管理问题，未来需要扩展到共享历史和多引擎场景。

---

## 99. Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools

**arXiv ID:** 2612.14857 | [PDF](https://arxiv.org/pdf/2612.14857v1)

**作者:** Bo Yang `[一作]` (NEC Corporation), Masahiro Kubo `[通讯]` (NEC Corporation)

**关键词:** `Artificial Intelligence` `Retrieval` `Generation` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Biomedical Data` `Electronic Health Records`

构建了一个两阶段的检索增强生成管线，用于自动确定手术风险计算器的输入值。 创新点在于将预训练医学NER与LLM进行实体增强，再结合检索增强生成与少量示例的few‑shot提示，整个流程不需要任务特定的微调。 使用了预训练的日本医学NER模型、Claude Sonnet‑4 进行实体归类、Llama‑3.3 Swallow‑70B / Qwen‑32B 进行生成，以及基于 ChromaDB 的语义检索与 RAG。 使用了岐阜县会诊医院的匿名胃癌手术病人电子病历共 1202 例，标注了 16 个 NCD 风险计算器条目。 与直接提示 LLm、零样本和少样本基线相比，提出方法在信息抽取阶段的 F1 从 0.84 提升到 0.92，在风险计算器输入预测阶段的 F1 从 0.61 提升到 0.81（Swallow‑70B），表现显著更优。 局限包括 GPU 资源有限导致仅使用轻量化 LLm、数据集单一且类别分布不平衡、仅评估单一病种与单文档场景，未验证多机构或多文档的泛化能力。

---

## 100. CTC-Based Token-to-Frame Knowledge Distillation for End-to-End Speech Translation

**arXiv ID:** 2612.14442 | [PDF](https://arxiv.org/pdf/2612.14442v1)

**作者:** Jianan Chen `[一作]` (Kyoto University), Tatsuya Kawahara `[通讯]` (Kyoto University)

**关键词:** `Computation and Language` `Knowledge Distillation` `Representation Learning` `Transformer` `Audio` `Text` `Multimodality`

本文提出了一种基于CTC的 token‑to‑frame 知识蒸馏框架，用于将大规模文本模型的细粒度语义知识迁移到端到端语音翻译（ST）模型的语音编码器； 创新点在于：①利用CTC前向后向算法生成的软/硬对齐矩阵，实现语音帧与文本 token 的动态对齐，从而在不需要外部对齐工具或额外 ASR 组件的情况下进行 token 级蒸馏；②引入基于余弦距离的全局框架级蒸馏损失（frame‑level loss）与传统的 sequence‑level 蒸馏相结合，兼顾全局与局部语义信息； 技术方法包括：CTC 对齐、soft/hard 对齐矩阵构造、帧级余弦蒸馏损失、wav2vec2‑base 学生编码器、冻结 CharBERT‑mBART50 教师编码器、双重目标训练（ST+CTC+蒸馏），并使用一阶梯度限制确保 CTC 只训练头部； 使用的数据集有：MT 训练集（NewsCommentary、EuroParl、WMT14）、ST 训练集（CoVoST2、MuST‑C、Libri‑Trans），以及对应的评测集（tst‑COMMON、CoVoST2 test、Libri‑Trans test）； 实验与对比：与 ST‑only、ST+ASR、传统 sequence‑level KD 基线进行比较。结果表明：在 En‑Fr、En‑De (CoVoST2、MuST‑C) 上，硬对齐实现 BLEU 分别提升至 22.28、24.04，软对齐也显著优于 seq‑KD；结合 seq‑KD 与 frame‑level KD 可进一步提升 2–3 BLEU 点，且多数提升在统计显著水平； 局限性：需依赖源语言转录文本来构造对齐矩阵；CTC 对齐在短句或发音模糊时可能不够准确，导致蒸馏噪声；硬对齐消除了模糊性但可能丢失多重对齐信息；未来需要探索无需转录文本或更鲁棒的对齐策略。

---

## 101. MedSliM: Adaptive Routing of Heterogeneous 2D Foundation Model Features for Volumetric Representation Learning in Medicine

**arXiv ID:** 2612.14169 | [PDF](https://arxiv.org/pdf/2612.14169v1)

**作者:** Chia-Hao Chang `[一作]` (RWTH Aachen), Dennis Eschweiler `[通讯]` (RWTH Aachen)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Classification` `Transformer` `Contrastive Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography`

提出MedSliM框架，通过自监督对比学习将多种预训练二维医学基础模型的特征聚合成体积表示，支持单FM、多FM以及混合FM推理； 创新点在于模型无关的多FM特征空间融合，利用FM子集自监督对比学习实现自适应路由，并可在推理阶段聚合未参与预训练的FM特征； 使用技术包括预训练二维FM特征提取、投影适配器、soft router、Mamba‑2序列编码器、ABMIL注意力池化、InfoNCE对比损失、EMA动量、kNN评估以及CO₂排放评估； 使用的数据集包括六个临床体积数据集（MRNet、kneeMRI、SKM‑TEA、CT‑RATE、RadChestCT、COVID‑CT‑MD）以及大规模预训练语料（fastMRI、OAI、RSNA等）； 与MRNet、CT‑CLIP、MST、3DINO及AnyMC3D等基线进行下游分类AUROC和kNN AUROC比较，MedSliM在多数任务中匹配或超过3DINO，单FM和多FM推理在macro AUROC上获得最高分，外部迁移也表现优异； 局限性包括二维特征压缩可能丢失局部信息、FM子集与路由共同改变难以单独评估贡献、缺乏监督对比学习、对不同模态/视角的泛化仍待验证，以及在极少标签条件下表现仍落后于传统监督模型。

---

## 102. SignFlow-SLT: Towards Practical Continuous Russian Sign Language Translation Through Data, Architecture, and Training

**arXiv ID:** 2612.13984 | [PDF](https://arxiv.org/pdf/2612.13984v1)

**作者:** Ilya Ovodov `[一作]` (Sber AI), Alexander Nagaev `[通讯]` (Sber AI)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Image Translation` `Convolutional Neural Network` `Transformer` `Large Language Model` `Contrastive Learning` `Video` `Text` `Multimodality` `Benchmark`

构建了 SignFlow‑SLT，一种无需 gloss 的连续俄语手语到俄语文本的端到端翻译系统。 创新点包括：①大规模 2.33 M 视频语料（6,100 h）与结构化 + 自由生成文本相结合；②两级 MViTv2 视频编码器配合 FaceCrop、局部/全局注意力；③分阶段训练策略（ISLR → 轻量 LM → 预训练 LM），并实现 RSL 与 SR 的联合训练；④在统一 SLT 模型中通过合成指拼序列与辅助拼写任务显著提升指拼识别；⑤采用重叠视频分块、激活检查点与动态批处理实现长视频无降帧训练；⑥开发了 LLM‑as‑a‑Judge 评价指标，Spearman ρ = 0.92。 技术细节：MViTv2 + FaceCrop、线性投影至 mBART/T5Gemma 2、CLIP 对齐、伪 gloss、指拼合成与拼写任务、重叠分块、激活检查点、分布式 DDP 与 Smart Sampler、动态批大小、LLM‑Judge 评价。 数据集：RSL 与 SR 语料 2.33 M 视频（6,100 h，≈50k 词形）；V8_2K、V16、V18 子集；Znaki 指拼基准；YouTube‑RSL、公开视频；人工验证与 LLM‑校准样本 6,600 对。 与基准比较：在 Free（自然手语）测试集 LLM‑Judge 得分 4.22/5，接近专业翻译 4.48；BLEU‑4 约 6.8（V15→SLT1→SLT2）与 8.9（T5Gemma 2）；指拼 1‑CER 94%（T5Gemma 2）/91.5%（mBART）；长视频 BLEU‑4 由 39.7% 提升至 45.3%。 局限性：①仍依赖 LLM 生成的文本导致自然性不足；②签署者重叠会提升分数，模型对新签署者的泛化仍有限；③指拼覆盖不足，仍需专用指拼模型；④未实现连续手语的精确标注与评测；⑤对高频词的偏好可能导致语义错误；⑥评估主要依赖 LLM‑Judge，需进一步验证多语言适用性。

---

## 103. The Learning Self-Tuning Regulator Revived and Extended for Robot Tasks That Repeat but Not Exactly

**arXiv ID:** 2612.15397 | [PDF](https://arxiv.org/pdf/2612.15397v1)

**作者:** Homayoon Beigi `[一作]` `[通讯]` (Columbia University), Homayoon Beigi (Columbia University)

**关键词:** `Robotics` `Robotic Intelligence` `Time Series`

本文复现并扩展了早期的学习自调节器（LSTR），提出了在时间轴与迭代轴同时学习参数的扩展版本（ELSTR）及其混合起步版（H‑ELSTR），并在多种机械臂与六连杆链的仿真任务（含摩擦、负载变化等）中验证其性能。 创新点主要包括：
- 在LSTR基础上通过协方差交叉（covariance intersection）融合时间先验与迭代先验，显著提升在任务或工况变化时的学习速度与鲁棒性；
- 自设位置增益的控制律，避免传统自调节器的慢启动与极端输入；
- 详细的理论界定与不等式证明，给出信息矩阵与预测误差的上下界；
- 对比实验表明，ELSTR在多数变化场景下优于经典ILC与原LSTR，尤其在负载突变时不出现冲击。 技术手段包括：
- 递推最小二乘（RLS）估计，每个采样点保留一个估计；
- 协方差交叉（covariance intersection）融合两个先验；
- 一阶前瞻控制律，结合位置增益、阻尼与增益衰减；
- 使用自适应权重（基于归一化创新）动态决定时间/迭代先验的权重；
- 采用平方根信息形式避免矩阵求逆。 使用的数据集：
- 6连杆机械臂模型与三种实际机器人（Pelican直驱臂、PUMA 560、Delta臂）的仿真；
- 任务包括相同类型但小幅变化的轨迹、不同负载、摩擦漂移等；
- 共计48种不同条件下的重复实验，包含高达600次的长周期仿真。 比较方法：在每个条件下与经典ILC、STR（自调节器）以及带参考偏移的暖启动STR进行对比，指标为跟踪误差、收敛速度、最差重复误差和控制力度。性能结果：
- LSTR在48种条件中有45种情况下比最强ILC更好；
- ELSTR在48种条件中有44种情况下比最强ILC更好；
- 在任务/工况变化时，ELSTR在38种条件中在前20次重复误差与最差重复误差上显著低于LSTR；
- 在负载突变实验中，ELSTR与H‑ELSTR避免了LSTR的冲击。 局限性：
- 误差与信息矩阵的理论界定为定性，常数极小，无法给出严格的误差保证；
- 需要对参数变动、激励与协方差交叉权重满足若干假设，实际系统中难以保证；
- 对于速度差分测量的假设（S、T、G配置）仅适用于特定传感器，未覆盖所有工业传感器；
- 需要较大的记忆与计算量（每个采样点保留估计），在高采样率系统中可能成为瓶颈；
- 证明未覆盖无激励情况下的收敛与稳定性，实际部署时需额外验证。

---

## 104. FAWN: Future-Aligned World-Model Navigation

**arXiv ID:** 2612.14854 | [PDF](https://arxiv.org/pdf/2612.14854v1)

**作者:** Shunmei Dong `[一作]`, Luca Di Giammarino `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Autonomous Driving` `Transformer` `World Model` `Image` `Video` `Time Series`

提出一种基于未来对齐世界模型（FAWN）的图像目标导航方法，直接从预测的潜在视觉状态生成导航路径的里程碑（waypoints），无需重建RGB图像或评估候选轨迹。 创新点在于：①将目标条件的潜在未来视觉预测与里程碑解码直接对齐，形成未来对齐（future‑aligned）解码；②利用因果注意力的转移模型与自回归前向模型，在潜在空间中高效预测多步未来状态；③通过空间softmax、时序编码和共享MLP，将每个未来潜在状态映射到对应时间步的里程碑，避免昂贵的RGB生成与规划。 核心技术包括ResNet‑18视觉编码器、因果非局部注意力的转移模型、Transformer‑based自回归前向模型、空间softmax池化、时序位置编码和共享多层感知机（MLP）解码器；训练时使用点对点L1损失和潜在状态监督。 在SACSoN、RECON、SCAND等真实机器人数据集上训练，在EgoWalk（零样本交叉数据集）和Habitat MP3D（零样本闭环导航）上评估。 与GNM、NoMaD、NWM、RAE‑NWM等基线相比，FAWN在轨迹预测任务中取得最低ATE/RPE；在EgoWalk上实现DTW、FDE、ATE、RPE均最优；在MP3D零样本闭环导航中成功率（SR）在1 m和0.2 m阈值下最高，SPL最高，最小距离最低，并且每步推理时间仅0.015 s，速度比规划型世界模型快约8300倍。 局限性包括：缺乏全局路径规划与探索机制；固定的里程碑重规划间隔可能导致在视野外或急转弯场景下失效；实验仅在仿真环境中验证，缺乏真实机器人实验。

---

## 105. ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization

**arXiv ID:** 2612.14550 | [PDF](https://arxiv.org/pdf/2612.14550v1)

**作者:** Shiyuan Liu `[一作]` (University of Technology Sydney), Ying Zhang `[通讯]` (Zhejiang Gongshang University)

**关键词:** `Computation and Language` `Retrieval` `Generation` `Classification` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Chain-of-Thought` `Text`

提出了ALEX框架，通过复杂度自适应路由和证据级别一致性优化，实现了面向法律问答的检索增强生成系统。 创新点包括：①基于多指标评估和置信度伪标签的法律问题复杂度分类器；②根据预测复杂度动态选择三种专用推理工作流；③对检索到的证据集合进行一致性诊断、分层链式补全与冲突消解，将碎片化证据转化为五层法律推理链。 技术手段涵盖：多指标复杂度评分（改进Gunning Fog、Flesch-Kincaid、LLM推理分）、伪标签自训练、混合检索（密集向量+BM25）、基于提示的文档分层与冲突检测、逐步验证与答案重构、链式验证等。 数据集：Bar Exam QA（1195道多州律师考试题）与Housing Statute QA（9297道住房法规题），并用381份法院案例PDF扩充语料，OCR 处理图像文本。 与DeepSeek-V3、SELF-RAG、FLARE、RAG+等基线对比；ALEX在Bar Exam QA上准确率 75.73%（比最佳基线高 8.95pp），在Housing Statute QA上 65.72%（比最佳基线高 5.49pp），在加权 F1 方面亦实现相同幅度提升；令词量略高但仍低于部分基线，整体性能显著提升。 局限性：①路由错误会削弱最复杂工作流的收益；②伪标签质量与初始种子选择紧密相关，易受误标影响；③对复杂查询仍需多阶段推理，计算成本相对较高；④目前仅针对美国法律文本，跨域推广需更多验证；⑤对LLM提示设计与权重的依赖仍需进一步稳健性研究。

---

## 106. A Scheme-based Formalism for Explainable Argumentation in Decision Support Systems

**arXiv ID:** 2612.14968 | [PDF](https://arxiv.org/pdf/2612.14968v1)

**作者:** Nadin Kökciyan `[一作]`, Simon Parsons `[通讯]` (University of Lincoln)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Recommendation System` `Text` `Biomedical Data` `Graph`

提出一种基于论证、攻击与解释方案的新型形式化方法，用于构建透明可解释的决策支持系统；同时给出两套算法——AF构造与可解释输出——并通过两个真实案例（医疗治疗选择与钓鱼邮件检测）验证其可行性。 创新点在于将解释直接嵌入方案设计阶段，利用论证方案与攻击方案的结构化表示实现可追溯、可生成自然语言解释，并且支持可接受攻击的说明，满足“完全性、选择性、可转移性、上下文性”四大可解释性准则。 技术主要包括：基于论证框架的算法（将方案知识库映射为Dung AF）、可解释性算法（生成自然语言说明）、以及Python/Aspartix实现与可视化工具。 使用的“数据集”主要是基于领域知识库：医疗案例采用NICE高血压指南、患者临床数据；钓鱼案例采用URL属性（域龄、搜索结果、子域数、混合语言等）以及已公开的钓鱼邮件特征。 方法上与传统Dung框架的接受集计算一致，算法已证明为sound与complete；在示例中未给出数值性能指标，但展示了系统在两种域下均能快速生成可解释的决策输出。 局限性包括：方案知识库为静态手工编码，未涉及自动学习；生成的文本解释相对简短，缺乏个性化与交互式呈现；缺乏用户实验评估；以及对攻击类型和偏好约束的支持有限。

---

## 107. Minimax Linear Recovery with Public and Private Communication under Concentrated Differential Privacy

**arXiv ID:** 2612.14671 | [PDF](https://arxiv.org/pdf/2612.14671v1)

**作者:** Qiushuang Liu `[一作]`, Ning Zhang `[通讯]`

**关键词:** `Information Theory` `Safty and Privacy`

研究在同时满足零集中差分隐私(zCDP)与公开与私有两种消息带宽约束的条件下，对已知向量s在固定矩阵A下的恢复问题进行最优误差分析。 提出了一个精确的最小化风险下界与上界，并给出全局最优率表达式，结合逆水位填充（reverse‑water‑filling）与谱分配问题，证明在任何奇异值谱、任意非负整数预算下的风险可被紧确界定。 核心技术包括：zCDP下的组隐私和Rényi散度链式法则、逆水位填充与谱分配优化、概率先验与贝叶斯风险下界、向量量化与有限码本构造、离散随机抽样与误差控制等。 本工作为理论研究，未使用公开数据集；所有结果均为数学证明与上界/下界。 通过与传统无隐私通信率误差曲线对比，论文证明在总带宽满足一定条件时仅需公共消息即可实现与私有消息相同的误差阶数；在高精度极限下，公开预算饱和后误差呈对数增长。 限制：1）对ρ的上界需设定ρ≤1/4，超出范围时常数因子失效；2）证明的常数因子（如C⋆=54400）仍然过大，实际实现可能需要更精细的构造；3）对谱结构有特定要求，未说明对非满秩或稀疏矩阵的特殊处理；4）实际实现中需存储大量码本与表格，计算/存储复杂度未被充分分析。

---

## 108. VoxNexus-ASR-v1: Compact On-Device Streaming Speech Recognition

**arXiv ID:** 2612.14803 | [PDF](https://arxiv.org/pdf/2612.14803v1)

**作者:** Mingjie Chen `[一作]` (VoxNexusAI), Xuemin Zhao `[通讯]` (VoxNexusAI)

**关键词:** `Sound` `Recognition` `Transformer` `Audio` `Benchmark`

提出了低参数（≤30M）可同时支持流式与离线解码的开源 Zipformer 模型，并发布了覆盖 47 个多场景、双语（中文普通话 + 英语）的统一评测基准。 创新点在于：①单一权重即可实现 0.96 s 低延迟流式与完整上下文离线；②构建了大规模、多语言、多场景（噪声、远场、口音、代码混合、儿童/老人语）评测基准；③通过精细的数据清洗与训练策略，使子 30M 模型在实际设备上达到与大型模型相近的准确率。 核心技术包括：Zipformer 编码器（多帧率堆叠）、无状态预测器 + RNN‑T 连接器、动态块大小与上下文掩码的混合训练、加权平均、FP32/INT8 ONNX 与 8‑bit MNN 导出，配合开源 MNN / sherpa‑onnx 运行时实现。 数据集覆盖：约 1,246 h 的评测数据，包含 20 个中文普通话和 27 个英语场景，来源于 AISHELL‑1/4/5、WenetSpeech、MagicData‑RAMC、AliMeeting、SpeechIO、GigaSpeechBench、CS‑Dialogue、TALCS、ASCEND、ChildTalk、SeniorTalk、LibriSpeech、FLEURS、Rev16、AppTek、EdAcc、AMI、CHiME‑6、MMCSG、AfriSpeech‑Dialog、CORAAL、NPTEL2020、GigaSpeechBench（多域）等。 对比方法：在公开的 Open ASR Leaderboard 七组测试集上，子 30M 模型达到 8.03%（离线）/9.00%（流式）WER，优于 809M Whisper large‑v3‑turbo（8.39%）和 980M Canary‑1B‑v2（7.91%）；在完整 47 组基准上，中文 12.76% CER、英语 13.09% WER；在 6 台低端手机上，量化后实时率 RTF <1，首词延迟 <1 s。 局限性包括：①在极端嘈杂或远场极高声压差场景下仍存在性能下降；②对多语言（如多语种、混合口音）之外的语言未验证；③模型规模虽小，但对低功耗 ARM‑64 设备的内存和温度仍有一定负荷；④训练过程依赖大量已清洗多场景数据，需自行复现。

---

## 109. Sharp Nonexistence Threshold and Constant-Surplus Lifting for Pairwise Maximin Share

**arXiv ID:** 2612.14349 | [PDF](https://arxiv.org/pdf/2612.14349v1)

**作者:** Haoyu Wu `[一作]` (National University Of Singapore), Jin Song Dong `[通讯]` (National University Of Singapore)

**关键词:** `Computer Science and Game Theory`

研究了在有限商品与代理下 pairwise maximin share（PMMS）公平性的可行性阈值、构造方法和近似界； 首次证明任意非负单调或覆盖价值函数下 PMMS 最小不满足规模为 n+2，并提出克隆与切割守卫技术将局部障碍推广至更大市场，同时给出加权覆盖、凸凹幂变换的严格分析与最佳近似阈值； 结合离散构造与隔离范式、切割守卫不等式、幂变换闭包、克隆复制、严格排名与矩阵秩分析等方法； 使用人工构造的理论实例（四边形覆盖、Golz 基准、Feldman–Nissan 6×19 等），无外部真实数据集； 通过与已知的 EF1、MMS、EFX 等基准理论比较，给出 PMMS 存在区间和最优近似比值（如 78/79、0.987 等），并证明这些界在给定余量下是最优或近最优的； 仅给出阈值范围 [n+3,n+6] 的上界，无法精确定位；对非单调价值函数的完整阈值仍未确定；对大规模市场的实用性和计算复杂度分析不足；以及权重可行性的具体实现仍待实验验证。

---

## 110. Formal virology: When computability theory meets computer viruses

**arXiv ID:** 2612.14900 | [PDF](https://arxiv.org/pdf/2612.14900v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security`

---

## 111. Sparrow: Resource-Efficient On-Device Learning from Limited Outcome Information

**arXiv ID:** 2612.14958 | [PDF](https://arxiv.org/pdf/2612.14958v1)

**作者:** Hongbo Liu `[一作]` (Technische Universität Braunschweig), Andres Gomez `[通讯]` (Technische Universität Braunschweig)

**关键词:** `Machine Learning` `Reinforcement Learning` `Computational Efficiency` `Autonomous Driving` `Robotic Intelligence` `Sequential`

提出了一种名为Sparrow的资源感知算法-系统协同设计框架，用于在设备上有限信息的情况下进行后部署自适应； 创新点在于将物理行为表示为可应用定义的分类分布，并通过概率质量重分配与局部灵敏度映射实现控制器参数更新，同时通过限制更新范围、流式统计与间歇更新显著降低适应状态与计算开销； 使用的技术包括基于策略梯度的分数函数估计、局部Jacobian近似、截断奇异值分解伪逆求解、参数子集选择、在线统计流与间歇式更新； 实验数据集主要包括MetaDrive（路面摩擦变化）、BipedalWalker-v3（机器人步态）和Gym Electric Motor（电机负载变化）等； 与冻结基线、ppo在线/间歇等对比，Sparrow在三大基准上保持与ppo-intermittent相当（误差≤4.14个百分点），但适应状态内存仅占78.6倍；在STM32L4硬件上实现后，闭环成功率从57.1%提升至81.5%； 局限性包括对事件级别结果定义的依赖、对极端物理变化的适应能力尚未充分验证，以及在更复杂任务中需要进一步评估可扩展性与鲁棒性。

---

## 112. LesionTrace: A Weakly-Supervised Lesion-Grounded Change Detection for Disease Activity Monitoring in Longitudinal Retinal Imaging

**arXiv ID:** 2612.15021 | [PDF](https://arxiv.org/pdf/2612.15021v1)

**作者:** Marzieh Oghbaie `[一作]` (Medical University of Vienna), Hrvoje Bogunović `[通讯]` (Medical University of Vienna)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Transformer` `Image` `Biomedical Data`

提出一种弱监督的LesionTrace框架，用于在随访视网膜OCT影像中检测疾病活性变化，并生成病变位置与变化映射。 创新点包括：①利用伪病变监督与方向性损失，使模型聚焦于真实病变而非噪声；②在局部与全局两条路径中分别捕获病变内容变化和扩展变化，并与全局变更向量结合，实现更具可解释性的变化检测；③在没有像素级标注的情况下，完成高质量病变定位和跨数据集泛化。 技术方案为：ViT‑Base特征提取、共享的病变评分器、交叉注意力实现病变对齐、内容与扩展掩模的交互、方向性损失与多任务训练；同时使用PiPViT生成伪病变掩模。 主要使用公开的MARIO随访数据进行训练与评估；另外利用AMD‑Mix构建的伪病变生成器；在两个私有数据集TREND（nAMD）和CSC（CSC病）上进行跨数据集泛化测试。 与多种基线（CNN/Transformer融合、Siamese、CheXRelFormer等）对比，LesionTrace在MARIO的三分类F1约0.833，与最优基线相当；在病变定位上在TREND、CSC上显著优于Grad‑CAM基线（AUPRC提高12.4pp与37.3pp），并在外部数据集实现良好泛化。 局限性包括：①伪病变掩模不完美可能影响定位精度；②仅基于单B‑scan，未对完整OCT体积进行整体活性评估；③在细微病变变化时仍可能出现分类误判；④缺乏临床验证，尚未证明对医生决策的实际帮助。

---

## 113. SG-GRPO: Spatially Guided Group-Relative Policy Optimization for GUI Agents

**arXiv ID:** 2612.14921 | [PDF](https://arxiv.org/pdf/2612.14921v1)

**作者:** Chenxu Zhao `[一作]` (Fudan University), Xiaobo Li `[通讯]` (ByteDance)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Agentic AI`

提出了 SG-GRPO，一种在 GUI 代理中使用空间前缀选择与冗余优势塑形的强化学习框架。 创新点在于利用目标框作为短期可验证空间前缀，使用空间前缀选择 (SPS) 在有限预算下分层抽样并分配完整生成；以及冗余感知优势塑形 (RAA) 对重复错误空间模式进行惩罚。 技术包括分层采样、预算分配、重叠计数惩罚、GRPO 优化、bounding-box 前缀接口、离线前缀构造管道等。 数据集包括 AndroidControl、GUI-Odyssey、Aguvis、AitW、Aria-UI、SeeClick、Widget Captions、RefExp、OmniAct 等。 在随机抽样的基准上，SG-GRPO 在 AndroidControl-High 的 EM 达到 79.2%/TM 85.1%，在 GUI-Odyssey 的 EM 76.2%/TM 89.0%，均优于或与现有最佳模型相当。 局限包括 SPS 产生的样本分布偏移、对离线目标框质量的依赖、仅在离线 step-level 任务上评估，且超参数敏感。

---

## 114. Unified Grasp Planning: Feasibility-Aware Refinement for Dexterous Grasping

**arXiv ID:** 2612.14616 | [PDF](https://arxiv.org/pdf/2612.14616v1)

**作者:** Swapnil Mane `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Abdalla Swikir `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Point Cloud` `Mesh`

提出并实现了统一抓取规划（UGP）框架，结合DexGraspNet的手‑物体能量，通过机器人与场景约束进行可行性感知的抓取优化。 在保持原始手‑物体抓取质量的同时，加入端点前馈、工作空间、碰撞、关节极限等多项能量项，实现机器人与场景感知的端点协同优化，并提供独立的可行性证明。 利用可微分前向运动学、梯度阻断、指数第二矩梯度优化、可微碰撞检测与能量函数构建，构造整体能量进行多变量优化。 使用23个重建的家居物体（桌面摆放），并在5个对象（瓶子、立方盒、砖块、可乐罐、卫生巾卷）上进行消融与真机测试。 与原始DexGraspNet进行五门门检验、仿真提升与硬件成功率对比。UGP在23个物体上模拟抬升成功率从42.96%提升至54.43%，在5个对象的仿真成功率从57.2%提升至66%，硬件条件性转移成功率从72%提升至84%。 计算成本显著提高；使用近似网格和固定姿态；硬件测试仅限已仿真成功的抓取；未评估未见类别泛化或其他机器人/抓手系统的迁移性。

---

## 115. Hardblocks Without the Hard Work: A Retargetable Compilation Framework for DL-Optimized FPGAs

**arXiv ID:** 2612.13880 | [PDF](https://arxiv.org/pdf/2612.13880v1)

**作者:** Ruthwik Reddy sunketa `[一作]`, Aman Arora `[通讯]` (Arizona State University)

**通讯引用:** 769 | [OpenAlex ID](https://openalex.org/A5045858420)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer`

提出ATLAS框架，实现从高层深度学习模型到FPGA硬件的自动编译，无需手写RTL； 创新点在于将GEMM作为中间接口，前端统一、后端可扩展，实现对不同粒度硬块（点乘、矩阵-向量、矩阵-矩阵）的自动映射； 技术包括hls4ml-GEMM前端、GEMM IP生成器后端、硬块自动化实例化、分块、填充、控制逻辑生成； 使用了标准深度学习模型（MLP、CNN、Transformer）及其各层基准（全连接、卷积、注意力）进行评测； 与基线hls4ml以及手写RTL对比，ATLAS在三种硬块架构上平均提高2.1×–7.8×效率，接近90%手写RTL性能，同时CAD时间比hls4ml快2.6×–3.2×； 局限性包括对固定精度硬块支持有限、对非GEMM层仍需手写或HLS实现、硬件描述仍需编写后端生成器，且在极小或不规则GEMM上性能提升有限。

---

## 116. KFC: A Language and Compiler for Overlapping Compute and I/O on Hybrid HBM-HBF GPUs

**arXiv ID:** 2612.15049 | [PDF](https://arxiv.org/pdf/2612.15049v1)

**作者:** Zhuoran Li `[一作]` (Peking University), Youwei Zhuo `[通讯]` (Peking University)

**关键词:** `Programming Languages` `Computational Efficiency`

提出 KFC（Kernel–Flash Coordination），一种针对 HBM–HBF GPU 的编译器与调度器，能够在不改动运行时或 Flash 控制器的前提下实现跨层级的预取、共享缓存重用与写入重叠。 核心创新在于：①将算子 I/O 调度抽象为基于逻辑时间的声明式 DSL，解耦逻辑计划与 GPU 缓存/Flash 银行布局；②通过静态验证确保调度合法且无死锁；③在启动时利用运行时提供的页‑到‑银行映射，进行波形交错重排与写门控，实现写操作与读操作的并行化；④支持三种后端（CTA‑融合、直接 HBF、HBF‑3 基带绕行）与多种 Flash 配置与 GPU 包拓扑。 使用技术包括：Python 嵌入式 DSL、静态调度图与图验证、环形缓存推导、基于页面‑银行映射的写门控算法、波形交错（wave‑interleaved）重排、HBF‑3 Bypass DMA、跨角色版本化通道、以及对不同 GPU L2 / MSHR / SMEM 资源的自适应分配。 实验数据集涵盖多个前沿 LLM（Llama‑3.1‑8B、GPT‑OSS‑120B、MiniMax‑M2.5、Qwen3.8‑27B、DeepSeek‑V4‑Flash、GLM‑5.3、Kimi‑K3）以及五条实际服务工作负载（Qwen、LLAMA、GPT、DeepSeek、MiniMax），并在 A100/H100 GPU 及模拟的 HBF 堆叠（6 堆、512 GiB/堆）上进行评估。 对比基线方法包括：Sequential、Static‑Split、SlipStream、H3、ONFI P/E‑Suspend、No‑Gate。实验结果显示：在 MiniMax‑M2.5 上，KFC 将 p99 TPOT 从 88.2 ms 降低到 32.6 ms（2.69×），p99 TTFT 从 5.7 s 降至 2.0 s（2.84×）；在 8‑query GQA 上相较 consume‑once 预取提升 7.1×；在宽张量（如 576‑维 MLA）上相较 CTA‑融合提升 1.63×；在共享堆叠写入情境下，写门控与波形交错实现 98.3% 写无吞吐量，并将硬件 P/E‑Suspend 的冲突率降至 99.97% 以内。 局限性包括：①写入冲突仍会在大量写入或全堆擦除时退化为顺序执行；②需要运行时提供准确的页‑到‑银行映射，并假设其在一次 kernel 启动期间保持不变；③目前仅针对 HBM‑HBF 系统验证，需进一步验证在 CXL、HBM‑SSD 等其他分层内存环境下的适用性；④对非常大规模的 SMEM/TSV 延迟或极端 NAND 读/写时延的敏感性，虽在实验中可调，但对硬件的极端变化仍可能影响性能。

---

## 117. Agreement and Run-to-Run Stability of LLM-Generated Programming Skill Profiles: An Exploratory Study

**arXiv ID:** 2612.13930 | [PDF](https://arxiv.org/pdf/2612.13930v1)

**作者:** Rubaiya Tarannum Mrittika `[一作]` (University of Dhaka), Md. Fahim Arefin `[通讯]` (University of Dhaka)

**通讯引用:** 116 | [OpenAlex ID](https://openalex.org/A5031164849)

**关键词:** `Computers and Society` `Transformer` `Large Language Model` `Text` `Tabular`

研究了利用大型语言模型（LLM）对编程技能进行细粒度诊断，并将其与认知诊断模型（CDM）中的DINA模型进行比较； 首次将LLM直接用于生成学生编程技能掌握概率，并通过多次独立运行和聚合方法评估其一致性与可靠性，探讨LLM在技能诊断中的可行性与局限； 采用认知诊断模型（DINA）、大型语言模型（GPT‑5.5、Claude Opus 5.5、Gemini 3.6 Flash）、Bootstrap 置信区间、Lin’s CCC、Cohen’s κ、ICC(A,1)等统计与评估技术； 使用七场自愿编程竞赛的数据，共69名本科生、64道题目，构建了12项编程技能的 Q‑matrix 与学生响应矩阵； 通过 AIC/BIC/CAIC 选择 DINA 作为参考模型，随后用 MAE、CCC、κ 等指标比较 LLM 与 DINA 的掌握概率。LLM 的 MAE 约 13–15%，CCC 0.28–0.35，κ 0.04–0.22；与常数 100% 或响应率基线相比，LLM 的误差略低，但与 DINA 的一致性仍有限。单次运行的 ICC(A,1) 仅 0.26–0.52，决策变动率 10–34%； 样本规模小、技能覆盖不均、Q‑matrix 手工构建、缺乏真实掌握标签、仅使用单一 prompt、以及 LLM 输出的稳定性不足等限制影响了研究结论的普适性与准确性。

---

## 118. DipMem: Hour-Scale Narrative Video Generation via Text-Guided Retrieval of Diversity-Preserving Memory

**arXiv ID:** 2612.14514 | [PDF](https://arxiv.org/pdf/2612.14514v1)

**作者:** Qixin Hu `[一作]` (University of Southern California), C. -C. Jay Kuo `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Compression` `Diffusion model` `Retrieval-Augmented Generation` `Large Language Model` `Video` `Text` `Benchmark`

提出一种无训练的多镜头叙事视频生成方法 通过将每个镜头编码为包含完整首帧的“shot sink”和多样化的“shot tokens”，并使用文本引导检索来选择相关历史镜头，解决了传统自回归模型在长视频中记忆冗余和场景/角色一致性难题 使用了多回归（AR）视频扩散模型、Diversity‑Preserving Compression（DPC）进行关键帧压缩、文本只 LLM（如 Qwen3‑4B）做检索路由、KV 缓存管理和无训练的“shot memory”方案 在 ST‑Bench（多镜头视频基准）和 VBench‑Long（单镜头30秒视频）进行评估，基准中包含 Self Forcing、LongLive 2.0 等主干模型 相较于其他无训练方法（如 MemRoPE、Deep Forcing、Echo‑Forcing、IAMFlow 等），在 ST‑Bench 上在视觉质量、提示跟随、跨镜头一致性和切换准确度等八项指标上名列前茅，且不需要额外训练，推理效率仅略有提升 限制包括：路由器仅基于文本，可能在提示歧义时选错镜头；一致性评估指标为间接代理，未直接验证身份一致性；记忆体随镜头数量线性增长，极长视频时仍需关注存储开销

---

## 119. ACES: Adaptive Cooperative Coevolution via Search Decomposition for Multi-Agent Reinforcement Learning

**arXiv ID:** 2612.14874 | [PDF](https://arxiv.org/pdf/2612.14874v1)

**作者:** Haoxu Wang `[一作]` (South China University Of Technology), Wei-Neng Chen `[通讯]` (South China University Of Technology)

**关键词:** `Multiagent Systems` `Reinforcement Learning`

提出 Adaptive Cooperative Coevolution via Search Decomposition (ACES)，一种将多智能体强化学习(MARL)与进化算法(EA)相结合的框架，通过中央评论家估计的搜索耦合动态分解全队演化搜索为配合的子问题，提升协同学习和进化搜索效率。 创新点在于：①将MARL的价值估计用于量化代理间的搜索耦合，①动态分解搜索空间以适配非均匀、随训练演化的策略耦合；②将分解后的子问题作为合作共生的演化单元，保持强耦合策略的协同进化；③通过分解指导的策略注入实现MARL与EA的紧密协作。 技术主要包括：集中式训练分散式执行(CTDE)的 actor‑critic 结构、基于价值的耦合估计、Leiden 算法求解常数 Potts 模型以获得分解、合作共生进化(selection/crossover/mutation)以及 MARL‑EA 策略注入。 数据集：连续控制任务使用 MAMuJoCo（包含多种模态与团队规模），离散控制任务使用 SMAC（包含多张地图）。 与多种基线比较（MARL 原骨干、HASAC、MERL、RACE、EA 等），在 MAMuJoCo 上平均提升 7-8 项任务，且在大多数任务中超越 RACE；在 SMAC 上在 6 张地图上均优于原骨干及 RACE，部分地图取得最优或近最优胜率。 局限性：仅针对固定全队的完全合作任务；未考虑动态团队或大规模多智能体情形；分解过程依赖中央评论家质量，若评论家估计偏差大可能导致错误耦合。

---

## 120. GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests

**arXiv ID:** 2612.14080 | [PDF](https://arxiv.org/pdf/2612.14080v1)

**作者:** Daniele Comi `[一作]` `[通讯]`, Daniele Comi

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `World Model` `Agentic AI` `Sequential` `Text` `Benchmark`

研究了一种基于目标条件世界模型的AI代理意图检测方法GAIT，以预测代理的行动并检验其是否符合声明的目标。 创新点在于使用单一的目标条件预测模型进行正向和逆向推理，结合任意有效的e‑process实现会话级误报概率保证，并能够识别隐私偏好不构成欺骗。 技术包括自监督训练的联合嵌入预测世界模型、Mixture of Student‑t 分布、FiLM 条件化、e‑process 与 Ville 不等式、逆规划、温度校准与 ε 污染、变更点混合、残差投注等。 数据集为模拟工具使用代理（约12,000 交互）和谈判代理（约1,000 交互），以及公开的 ANAC、CaSiNo 等基准，用于验证和比较。 与基准权限/数据丢失规则、任务特定检测器、监督分类器和 LLM 监控器比较，GAIT 在保证阈值下误报率低于0.3%，在多种攻击场景中检测率分别为71%–100%，在未见任务和谎言类型中也保持高性能。 主要局限包括依赖模拟代理、需要校准、对短交互或晚期攻击识别能力有限、对工具描述的准确性依赖、未评估对抗性适应者，以及事件为证据非判决。

---

## 121. ParetoPush: Expanding the Accuracy-Efficiency Frontier of Search Agents Beyond Their Natural Rollouts

**arXiv ID:** 2612.14034 | [PDF](https://arxiv.org/pdf/2612.14034v1)

**作者:** Ruiying Peng `[一作]`, Wenqian Cui `[通讯]`

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Retrieval-Augmented Generation` `Text`

提出一种新方法ParetoPush，利用前缀重答发现路径内最可靠且最省工具调用的停止点，并通过可靠性‑效率奖励和联合梯度更新，使搜索代理在推理过程中自行决定何时停止工具调用。 创新点在于：①发现最可靠的停止点往往位于自然路径内部而非终点；②设计基于金标置信度的可靠性‑效率奖励，仅惩罚多余调用；③提出联合梯度更新，将GRPO与token级前缀蒸馏结合，使模型在同一步骤内学习自然路径与“guided frontier”两类信息。 技术包括前缀重答（prefix probing）、金标置信度评估、可靠性‑效率奖励函数、GRPO（梯度式偏好优化）、token级交叉熵蒸馏、联合梯度更新、Qwen2.5‑7B‑Instruct的SFT与后续RL训练。 使用HotpotQA训练集进行训练，评测数据集包括2WikiMultiHopQA、HotpotQA、Bamboogle、MuSiQue四个多跳问答基准。 与七种RL训练的搜索代理（Search‑R1、ReSearch、ZeroSearch、StepSearch、Tool‑Light、AdaSearch、SearchGym）以及原始SFT模型在Acc、Calls和Pareto HV上对比。ParetoPush在所有四个基准上HV最高，平均Acc提升5点、Calls减少22%，相较SFT提升32%HV，超过AdaSearch 21%。 局限性包括：仍需金标答案以计算置信度；仅针对单一检索工具；前缀重答和蒸馏步骤增加训练成本；未验证多工具、多任务或更大模型场景下的表现；对推理速度和硬件资源影响未充分评估。

---

## 122. BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores

**arXiv ID:** 2612.13790 | [PDF](https://arxiv.org/pdf/2612.13790v1)

**作者:** Liang Qiao `[一作]` (University of Science and Technology of China), Fandong Meng `[通讯]` (Tencent Inc)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了一套针对 NVIDIA H100 Hopper GPU 的 FP8 执行流水线，专门用于高效解码 NVFP4 低位 KV 缓存，兼顾数值预处理、在线分页打包与寄存器直连 K 重构。 创新点包括：① 将 NVFP4 的模拟反量化（SimDQ）与列式 softmax 融合，使解码过程无需写回共享内存；② 采用固定全局缩放和通道平滑来缓解动态 KV 生成时的范围约束；③ 通过在线分页布局匹配，保证 KV 写入与重构布局一致，消除额外重打包；④ 在 Hopper 上实现 FP8 计算与 NVFP4 重构的协同流水线。 核心技术为：FP8 Tensor Core 计算、SimDQ（模拟反量化）、列式 softmax、在线分页打包、寄存器直连 K、混合精度注意力（KVxQy）以及 vLLM 集成。 使用的模型和数据集包括 Qwen3（8B、14B、30B-A3B）、Llama‑3.1‑8B、Olmo‑3.1‑32B‑Think 以及六个基准任务（AIME24/25、ZebraLogic、GPQA‑Diamond、MMLU‑Pro、IFEval）进行准确率评估。 通过与 BF16、FP8、INT4 以及 FlashInfer NVFP4 基线对比，实验显示在 H100 上该方法在 2K–128K 上下文长度下平均解码速度提升 2.60×、2.01×、2.29×、2.54×，并在 vLLM 集成后相较 BF16 KV 达到 1.83–2.07× 的端到端输出令牌吞吐率提升；准确率基本保持与 BF16 相当。 局限性在于：① 需要对 KV 写入进行固定全局缩放和通道平滑，可能在某些模型或数据分布下导致额外精度损失；② 方案仍依赖 Hopper GPU 的 Tensor Core 与 CUDA Core 复合调度，移植至其他架构（如黑色之王）需重构；③ 对极端长上下文（>128K）或特殊注意力结构（非 GQA）效果尚未充分验证。

---

## 123. Performance Analysis of Deep Transfer Learning Model in Brain Tumor Classifications

**arXiv ID:** 2612.15460 | [PDF](https://arxiv.org/pdf/2612.15460v1)

**作者:** Anannya Paul `[一作]` (Leading University), Shafkat Kibria `[通讯]` (Leading University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

对Kaggle公开的脑肿瘤MRI数据集进行预处理后，使用EfficientNetB0、GoogLeNet和ResNet50三种迁移学习模型进行训练与测试，并比较其在四类脑肿瘤分类（脑瘤、无肿瘤、脑膜瘤、垂体瘤）上的性能。 通过三种预训练模型的直接迁移学习比较，首次系统地评估了EfficientNetB0在脑肿瘤分类任务中的优势，并将其与传统CNN架构进行对照，验证了在有限数据下迁移学习的高效性。 技术主要包括：图像预处理（224×224像素缩放、one‑hot编码）、迁移学习（加载EfficientNetB0、GoogLeNet、ResNet50的预训练权重）、使用交叉熵损失与Adam优化器、训练50个epoch、批量大小64，评估指标包括准确率、精确率、召回率、F1‑score以及混淆矩阵。 使用Kaggle公开的Navoneel等人构建的脑肿瘤MRI数据集，总计训练集2870张图像（含4类），测试集394张图像。 通过对比三种模型在同一训练/测试集上的准确率、精确率、召回率、F1‑score以及混淆矩阵，EfficientNetB0以96%准确率领先，GoogLeNet以92%表现，ResNet50仅达76%。此外，作者将结果与其他文献中的SVM、CNN、GA‑CNN等方法对比，证明EfficientNetB0在该任务中表现最好。 局限性包括：仅使用三种模型，未尝试其他更强大或更细粒度的预训练网络；数据集规模相对有限，缺乏交叉验证和更充分的数据增强；没有讨论模型在实际临床部署中的泛化能力与推理速度；对类别不平衡和过拟合的处理细节也不够充分。

---

## 124. Towards Characterizing Farthest Neighbor Graphs

**arXiv ID:** 2612.14520 | [PDF](https://arxiv.org/pdf/2612.14520v1)

**作者:** O. Aichholzer `[一作]` (Graz University of Technology), M. Saumell `[通讯]` (Czech Technical University in Prague)

**关键词:** `Computational Geometry` `Recognition` `Graph`

本文研究平面点集的远点邻接图（farthest‑neighbor graph），给出了两种完整的可实现性判定和构造方法：① 对唯一远点邻居（每点至多一个远点）的情况，证明其图形完全由边根化入树（edge‑rooted in‑tree）决定；② 对存在平行边环（长度≥3）时的情况，提出“毛刺拆分图”（hairy‑dissection graph）模型，核心为奇数长度的双向环，剩余点通过 Voronoi 结构形成四类“毛刺”。 ① 通过几何与凸包的双向 Voronoi/ Delaunay 关系，首次完整刻画了非泛型远点邻接图的结构；② 提供了显式构造与线性/多项式时间的可识别算法；③ 将二次/三角函数与隐函数定理结合，构造出任意拆分图的实现；④ 统一处理了平面与更高维的情形，并指出剩余未解决的情形。 几何分析（Reuleaux 多边形、距离函数）、双向 Voronoi 与 Delaunay 的凸包分割、线性/多项式时间图识别算法、隐函数定理与局部变形方法、三角几何与三角函数的精确表达式。 无实验数据，全部为理论推导与构造证明。 通过理论分析给出：对唯一远点邻居的图可在 O(n) 时间内识别；对含奇数环的图可在多项式时间内识别并构造实现；未给出实验性能指标。 剩余情况（存在平行边但无长度≥3环）未解决；在整数坐标下的实现不可行；高维（≥3）情形的可实现性与算法仍是开放问题；核心构造依赖隐函数定理，缺乏完全显式公式。

---

## 125. ASAP-3R: Towards Training-Free Extreme Sparsity in Geometric Foundation Models

**arXiv ID:** 2612.14391 | [PDF](https://arxiv.org/pdf/2612.14391v1)

**作者:** Ryan Lu `[一作]` (University of Michigan), Sebastian Scherer `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Transformer` `Neural Radiance Field` `Point Cloud` `Mesh`

提出一种无训练的稀疏全局注意力操作，基于查询聚类和覆盖键，取每个查询的 top 键，以显著减少 3D 重建模型的注意力计算。 创新点在于：①发现每个查询在几何基础模型中关注的 top 键高度集中且跨查询共享；②利用 k‑means 聚类一次性为相似查询挑选 top 键，避免逐查询排序；③在此基础上加入均匀覆盖键以估计其余键的贡献，既保留了注意力质量又保持轻量级。 技术方法包括：全局注意力层替换为稀疏注意力；k‑means 对查询聚类；每簇中心对键打分挑选 top 键；覆盖键与加权 logβ 校正；自定义 Triton kernel 计算注意力；多头、跨层实现。 使用多种公开数据集进行评估：DA3、Depth Anything 3 (DA3)、MapAnything、TUM‑Dynamics、ScanNet‑50、Co3D‑v2、7‑Scenes、ETH3D、ScanNet++、HiRoom、DTU 等；在稀疏视角和密集视角两种设置下测试。 与 FastVGGT、AVGGT、SAF3R、SparseVGGT、HeSS 等基线比较。结果显示：在 5% 键预算下，512 视角时可实现 7× 的总吞吐速度提升；在 10%/25% 预算下准确率与密集模型相近，甚至在某些数据集上超越先前训练‑free 方法；在所有评测指标（相机位姿 AUC、Chamfer 距离、ATE、RPE 等）上保持或接近密集模型水平。 局限性包括：①仍为无训练方法，无法通过微调进一步提升性能；②需要为每张输入动态聚类，增加了前置计算开销；③对极小预算（<5%）可能难以保持足够的注意力质量；④方法目前仅针对现有几何基础模型的全局注意力结构，迁移到其他架构需重新验证。

---

## 126. Policy Learning under Distribution Shift with Infinite-Dimensional Policy Classes: An Application to Consumer Credit Allocation

**arXiv ID:** 2612.14820 | [PDF](https://arxiv.org/pdf/2612.14820v1)

**作者:** Cheuk Hang Leung `[一作]` (City University of Hong Kong), Qi Wu `[通讯]` (City University of Hong Kong)

**关键词:** `Artificial Intelligence` `Finance Related` `Reinforcement Learning` `Tabular` `Time Series` `Sequential`

开发了一种惩罚式分布鲁棒程序PDRP，用于在无限维政策类下进行离线政策学习，并通过自适应复杂度选择来平衡逼近误差与统计估计误差。 将KL不确定度的分布鲁棒目标与层层嵌套的sieve逼近相结合，提出基于holdout校正和惩罚边际的复杂度选择方法，给出有限样本oracle inequality并证明一致性。 采用逆概率加权与自归一化估计、KL拉格朗日对偶、VC维理论、神经网络sieve逼近、交叉验证/holdout校正、非凸梯度优化以及理论推导等技术。 在模拟实验中使用人工生成的ReLU决策边界数据，在真实案例中利用中国某大型电商平台70,000名用户两年期的消费信用记录与行为特征。 与固定复杂度、传统validation选择以及非鲁棒方法（EWM、SNIPS、CTPL）对比，PDRP在模拟实验中降低了选择误差，在真实案例中使IPW估计的策略收益提升约6-7%，并在分布偏移下展现更强鲁棒性。 仅在离线静态设置下验证，依赖无未观测混杂假设，KL不确定度参数敏感，训练过程计算量大，对非凸优化结果的收敛缺乏严格保证。

---

## 127. To Probe or To Serve: Online Monitoring-Service Control in Quantum Networks

**arXiv ID:** 2612.13883 | [PDF](https://arxiv.org/pdf/2612.13883v1)

**作者:** Jiachen Shen `[一作]` (University of Houston), Hui Zhong `[通讯]` (Miami University)

**通讯引用:** 82 | [OpenAlex ID](https://openalex.org/A5101948250)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Physics Related` `Stochastic Differential Equation` `Ordinary Differential Equation` `Graph` `Time Series`

设计并实现了PROSE（Probe‑Or‑Serve）控制器，用以在量子网络中平衡对量子纠缠对的破坏性监测与服务销售之间的竞争，依据链路漂移率动态决定每时隙消耗多少对进行测量或服务。 创新点包括：
• 在漂移 OU 过程下推导出单链路最优周期性探测强度与漂移率的三次方根匹配律，突破传统平方根定律；
• 提供闭式边界（永不探测、漂移速度极限），明确何时探测收益为负；
• 将网络级探测组合问题建模为DR‑submodular log‑determinant 选择问题，并给出常数因子近似解；
• 通过 Lyapunov 计数法实现在线预算约束，确保探测量不超预算且逼近最优收益。 主要技术手段：
• Ornstein–Uhlenbeck 过程建模量子链路质量漂移；
• Kalman 递推滤波跟踪对数‑沃尔瑟参数的高斯后验；
• 解析求解周期性成本与匹配律；
• DR‑submodular 优化与网格子子集贪心算法；
• Lyapunov 费用‑奖励平衡实现在线控制；
• 蒙特卡洛仿真与离散‑MDP 对比验证。 数据集与仿真场景：
• 采用 3×3 网格和 Waxman 随机网络（最多 500 节点）进行性能评估；
• 漂移速率范围覆盖 q∈[10⁻⁷,10⁻⁴]（对应实际光纤、NV、离子阱等实验测量的时间尺度）；
• 生成的请求流为泊松流，服务率、链路成功率等参数取自现有测试平台。 与基线比较：
• 对比 11 种基线（固定比例、固定周期、阈值触发、测试轮、无价态知规则等）在不同漂移速率、网络规模与负载下的奖励与探测比；
• PROSE 在快漂移场景下比最优固定规则高出 19.6% 的奖励，并在高负载时比保留‑触发规则高 16–20%；
• 在大规模 Waxman 网络中，PROSE‑link 在 50 节点网络下保持 37.8% 的优势；
• 通过离散 MDP 基准验证，PROSE‑link 在单链路案例中达 97.6% 的最优收益。 局限性：
• 需要对链路漂移参数（κ、q）进行准确校准，误差会影响匹配律与预算设定；
• 模型假设漂移为 OU 过程且误差为高斯，实际系统可能存在跳跃、共模漂移等非高斯特性；
• 采用一次性消耗测量的假设，忽略了部分实验中可复用的测量方式；
• 在线求解 DR‑submodular 优化的计算复杂度在极大网络中仍相对较高；
• 仅在单周期离散时隙模型下验证，连续时间或多时隙动态分配仍待扩展。

---

## 128. Multiplicity Amnesia and Paralysis in LLM Data Agents

**arXiv ID:** 2612.15333 | [PDF](https://arxiv.org/pdf/2612.15333v1)

**作者:** Peter S. Eldridge `[一作]` (Independent Researcher), Minh Nguyen `[通讯]` (Florida Atlantic University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Tabular` `Finance Related` `Benchmark`

评估LLM数据分析代理在SQL访问数据仓库时的多重检验错误，提出并验证了SignalGuard状态账本和多种提示策略。 首次在预注册实验中引入状态账本记录所有已评估假设并自适应校正，证明策略提示与分层统计可显著降低噪声。 使用LLM前沿模型（如Gemma 4 31B、Opus、Qwen 3.5 9B）、自定义SQL接口、Bonferroni、Benjamini–Hochberg、Li‑Ji有效检验数估计和自适应α‑wealth控制等技术。 在合成信用违约仓库（已知DGP）进行三次预注册实验，也做了三组真实数据基准（Lending Club、King County Housing、UCI Bank Marketing）。 对照未辅助、统计学家提示和SignalGuard三种干预，使用显著性检验、FDR、召回率等指标；SignalGuard在所有模型下将空仓失败率从>60%降至0‑5%，召回率提升至55%（对比13.9%）。 仅针对单一二元结果和已知分层器的SQL代理，缺乏语义层接口、多模型泛化及真实驱动器的测试；账本与提示混合使用导致未能单独评估账本效能。

---

## 129. Enhancing Multimodal Emotion Recognition with Swin Transformers and Dynamic Weighted Gating for Federated Learning on Edge Devices

**arXiv ID:** 2612.14667 | [PDF](https://arxiv.org/pdf/2612.14667v1)

**作者:** Xuan-Phuc Phan-Nguyen `[一作]` (University of Queensland), Nga Ly-Tu `[通讯]` (International University)

**关键词:** `Machine Learning` `Recognition` `Multimodality` `Federated Learning` `Computational Efficiency` `Transformer` `Audio` `Video` `Time Series` `Biomedical Data`

本文设计了基于 Swin Transformer 的多模态情绪识别流水线 SWIN‑DWG，并提出了针对 EEG‑Audio‑Video 数据集的非 IID 分区标准；在此基础上构建并评估了 FedSAP 与 NVFlare 两大联邦学习框架在四种边缘部署场景（IID、非 IID、缺失模态、个性化）下的性能。 创新点包括：①将 Swin Transformer 作为三模态（视觉、音频、EEG）的编码器，并引入交叉/自注意力交替机制；②设计动态加权门控 (Dynamic Weighted Gating) 用于融合多模态特征并自适应权重；③提出针对多模态数据的四步非 IID 分区策略；④在 FedSAP 框架中对 FedAvg、FedBN、FedPer 进行多模态改造，并与 NVFlare 对比。 使用的技术与工具有：Swin Transformer、HTS‑AT、EEGFormer/Swin‑EEG、动态加权门控、交叉注意力与自注意力、FedAvg/FedBN/FedPer、FedSAP 与 NVFlare 联邦学习框架、gRPC 通讯、PyTorch、CUDA、Jetson Orin Nano、RTX 4060/4070/3090Ti 等边缘设备。 使用的数据集为 EEG‑Audio‑Video（EAV）数据集，共 42 位受试者、16,800 条样本，包含视觉、音频与 EEG 三模态；此外在实验中对数据进行了 70:30 划分、非 IID 分区和缺失模态模拟。 通过与 EMRL 基线、Swinn‑DWG 的 ablation 实验以及在四种联邦学习场景下对 FedSAP 与 NVFlare 的对比，SWIN‑DWG 在 EAV 上平均准确率达 79.24%，比 EMRL 提升 8.38%；在 FedSAP 下各算法的准确率和 F1 分别提高 1.31%–8.61%，在缺失模态与非 IID 场景中仍优于 NVFlare。 限制与不足包括：模型易发生过拟合；仅在四台边缘设备上部署，缺乏大规模验证；GUI 仅为基本演示，缺乏交互与可视化深度；仅评估了 FedAvg、FedPer、FedBN 三种联邦算法，未覆盖更广泛的算法与更复杂的多模态分布。

---

## 130. GroupMedSAM: Lightweight Text-Guided Medical Image Segmentation via Group Fusion

**arXiv ID:** 2612.14050 | [PDF](https://arxiv.org/pdf/2612.14050v1)

**作者:** Anghong Du `[一作]` (University of Birmingham), Le Zhang `[通讯]` (University of Birmingham)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Prompt Engineering` `Image` `Text` `Biomedical Data` `Computed Tomography` `Magnetic Resonance Imaging`

提出 GroupMedSAM，一个轻量级框架，利用文本提示实现医学图像分割，冻结 LiteMedSAM 背骨，只有 4.8M 可训练参数； 创新点在于通过 Group Fusion Layer 将编码器特征聚合成结构感知 token 并与 BiomedCLIP 文本嵌入融合，生成可直接映射到 LiteMedSAM 解码器 prompt 空间的文本驱动 prompt，从而在不需要几何框的情况下解决嵌套解剖歧义； 技术包括冻结 LiteMedSAM 图像编码器、prompt 编码器与掩码解码器；使用 Group Blocks 进行层次化聚合、跨注意力与分配聚合；将 BiomedCLIP 文本嵌入投射至解码器维度；通过 box‑prompt 对齐损失实现文本‑图像表示的解码器兼容性；训练采用 Dice‑BCE 混合分割损失与 prompt 对齐损失； 使用 ACDC、G1020、MSD（脑瘤、肝脏）、UK Biobank 四个公共数据集进行评估； 与基线（LiteMedSAM、MedSAM、MedSAM2、SAM2 等）和大型文本驱动模型（BiomedParse、SAM3、IMIS-Net text）对比；在所有数据集上，GroupMedSAM 超越冻结 MedSAM/LiteMedSAM，尤其在嵌套结构（如左心室与心肌）上表现显著，且仅占 1.1% 的可训练参数，性能可与 180M+ 参数的大模型相当； 局限性在于训练仍需依赖真实框标签作为 prompt 对齐目标，可能带来框紧致度或标注偏差；缺乏精细边界细化，无法完全匹配理想几何框或数据集特定适配模型的边界精度；

---

## 131. Type-Theoretic Habitation Checks in Symbolic Finite Automata under Three-Valued Subtyping

**arXiv ID:** 2612.15072 | [PDF](https://arxiv.org/pdf/2612.15072v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Formal Languages and Automata Theory`

---

## 132. SoRoLily: Coupling Strain-based Models with Unsteady Flow for Soft Robot Simulation

**arXiv ID:** 2612.14937 | [PDF](https://arxiv.org/pdf/2612.14937v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics`

---

## 133. Conditional Walk-Jump Sampling: Predictor-Free Guidance for Antibody Design

**arXiv ID:** 2612.14017 | [PDF](https://arxiv.org/pdf/2612.14017v1)

**作者:** Taylor Joren `[一作]` (Prescient Design, Genentech), Nathan C. Frey `[通讯]` (Prescient Design, Genentech)

**关键词:** `Machine Learning` `Generation` `Drug Discovery` `Computational Efficiency` `Convolutional Neural Network` `Diffusion model` `Score-based Model` `Biomedical Data` `Sequential`

提出一种新的非自回归离散序列生成方法 Conditional Walk‑Jump Sampling (cWJS)，通过将预测器无导向（predictor‑free）指导机制与离散 Walk‑Jump 采样框架相结合，实现对抗体序列的可控生成。 创新点包括：
• 在 Walk（Langevin MCMC）和 Jump（单步去噪）两个阶段均加入上下文指导，统一了采样与条件控制；
• 训练单一网络即可同时估计条件与无条件得分，完全消除外部预测器的开销；
• 通过线性组合得分实现可调的 guidance 权重，支持多维条件（V‑gene、J‑gene、CDR3 长度、配对链、数据集 ID 等）；
• 在大规模（86 M 条序列）数据上实现高效训练，并展示在单一模型上覆盖数千个上下文类的能力。 主要技术手段包括：
• 预测器无导向 guidance（classifier‑free guidance）
• 离散 Walk‑Jump Sampling（dWJS）
• Langevin MCMC（walk）与 Neural Empirical Bayes 去噪（jump）
• 结合 ByteNet/SeqCNN 架构的条件化 Score 网络和可选的 Energy‑Based Model
• 对上下文的 embedding 与 gain‑and‑bias 调制
• 大规模分布式训练与 1 s 采样效率 使用的数据集有：
• Rat Transmembrane (TM) – 1.5 M 重链序列，122 V‑gene 类，约 3 k 组合类；
• Human SARS‑CoV‑2 (S) – 167 k Paired‑chain 序列，2 797 组合类；
• 86 M 跨库抗体序列（9 个 repertoires），包含重/轻链、RID 等多维上下文；
• 绑定实验数据 CoV‑AbDab 用于评估 bind‑enriched / depleted 条件的生成效果。 与基线（单/全上下文无条件 dWJS、14 M 参数的条件自回归 Transformer）进行比较。评估指标包括：
• 上下文准确率（accuracy）
• 生成多样性（Uniqueness）
• AA‑Position‑KL（分布相似度）
• 距离已知 binders 的 Levenshtein 编辑距离
cWJS 在 w=4.0 时实现 99% 的上下文准确率、100% 的唯一性和 0.49 的 KL，明显优于基线；在 bind‑enriched 条件下，生成比 bind‑depleted 条件多 10 倍以上与已知 binders 的 5 编辑距离以内序列。 局限性：
• 性能高度依赖上下文类的样本分布，低频类或未见类的生成效果不佳；
• 对不同上下文维度的协同影响尚未完全解释，部分配置下多样性与准确率并非独立提升；
• 需要实验室验证生成抗体的功能与安全性；
• 对于极高或极低 guidance 权重的行为仍存在不确定性；
• 仍存在潜在误用风险，需配合严格的筛选与审查。

---

## 134. Fine-Tuning a Pretrained Actigraphy Transformer for Interpretable Mild Cognitive Impairment Classification

**arXiv ID:** 2612.14511 | [PDF](https://arxiv.org/pdf/2612.14511v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 135. Instruction Distillation for Startup Pitch Ranking: LLMs as a Scalable First-Pass Filter

**arXiv ID:** 2612.14092 | [PDF](https://arxiv.org/pdf/2612.14092v1)

**作者:** Mikhail L. Arbuzov `[一作]` (Independent researcher), Lee Mosbacker `[通讯]` (Independent researcher)

**关键词:** `Computation and Language` `Recommendation System` `Knowledge Distillation` `Transformer` `Large Language Model` `Prompt Engineering` `Video` `Text`

使用大语言模型从专家的评审文本中提炼隐式评估标准和量表，生成一页指令，用作风险投资筛选的第一轮过滤器。 创新点在于无需专家手工制定公开评分准则，而是自动从已存在的评审中蒸馏出标准和尺度，并验证其与原委员会排名的一致性。 采用Claude 3.7 Sonnet和GPT‑4.5进行指令蒸馏和评分，使用NDCG评估对齐度，并通过多次推理平均提高稳定性。 使用了35个一分钟pitch的视频评审记录（共10+评审）和110个新pitch的评估记录。 通过NDCG将LLM排名与委员会排名对比，最佳设置（逐标准评分+平均）在前十名的对齐率为0.92，远高于随机顺序（0.63）和无标准设置。 限制在于仅在单一基金和少量样本上验证，未检验对未见pitch的泛化；缺乏真实时间/结果测量；未评估委员会自身评估质量。

---

## 136. Pot of Gold: Efficient and Performant Evolutionary Policy Mixtures for Deep Reinforcement Learning

**arXiv ID:** 2612.15047 | [PDF](https://arxiv.org/pdf/2612.15047v1)

**作者:** Tyler Clark `[一作]` (University of Southampton), Jonathon Hare `[通讯]` (University of Southampton)

**关键词:** `Machine Learning` `Reinforcement Learning` `Sequential` `Benchmark`

提出了一种名为Pot of Gold (PoG) 的多策略深度强化学习算法，并在Atari-57 200M帧基准上实现了SOTA水平。 创新点在于：1）基于演化的元控制器，用混合策略选择、突变和随机采样三种模式实现高效策略组合；2）引入基于二阶标准差的奖励重缩放方法，以在不同折扣率下平衡学习；3）实现单GPU 11小时的训练，开源代码易于复现。 使用的技术包括：BTR-RISE 作为基线算法；多策略网络共享骨干、各自独立头部；混合策略采样；演化元控制器（exploit/mutate/random）；TD误差归一化；二阶平均奖励重缩放；Munchausen RL 与 IQN 结合；数据共享策略训练。 数据集为Atari-57（200M帧），采用标准Sticky动作、30个无操作起始点，评估指标为人类归一化中位数、均值及四分位数平均（IQM）。 与MEME、Dreamer‑v3等最新方法对比，PoG在单GPU环境下实现IQM 11.7（MEME 9.5，Dreamer‑v3 8.9），并在总运行时间（11小时）和硬件资源（单张RTX 5090）上显著优于传统分布式SOTA。 局限性包括：仅在Atari环境验证，缺乏跨任务通用性；对极难探索游戏（如Pitfall）效果有限；改进主要基于经验，没有深度理论支撑；训练后期才出现显著提升，样本效率仍有提升空间。

---

## 137. Optimizing Tutor LLMs for Pedagogy While Maintaining Student Engagement

**arXiv ID:** 2612.14193 | [PDF](https://arxiv.org/pdf/2612.14193v1)

**作者:** Xueyan Li `[一作]` (ETH Zurich), Mrinmaya Sachan `[通讯]` (ETH Zurich)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Sequential`

本文提出了利用用户模型模拟真实学生并对LLM导师进行强化学习训练的框架，旨在提升学生参与度和学习效果。 创新点在于引入可退出的用户模型作为学生代理，并将每轮导师回复的参与度和学习质量分别作为奖励，以弥补传统总奖励导致的答案泄露与学生流失问题。 使用了基于GRPO的强化学习、Qwen系列基础模型、用户模型UserLM/OSIM、LLM评判器gpt-oss-20b以及对话奖励设计。 采用了Big-Math和OpenR1数学题库作为训练与测试数据集，并利用UserLM/OSIM作为模拟学生。 与基线如TutorRL-7B、SocraticLM以及大语言模型基线相比，实验显示新模型在参与度、学习评分上均优于对手，并显著降低答案泄露率和学生退出率。 局限性包括使用通用用户模型而非专门的学习者模型、评判器对学习质量的主观性、以及实验仅在模拟对话环境中验证，未进行真实课堂测试。

---

## 138. EXSM: A Compiled Physical Self-Model Framework for Embodied Foundation Models

**arXiv ID:** 2612.14455 | [PDF](https://arxiv.org/pdf/2612.14455v1)

**作者:** Qibin Gu `[一作]` (Nanjing Tech University), Yunfeng Yan `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Graph Neural Network` `World Model` `Ordinary Differential Equation` `Mesh` `Graph` `Time Series`

构建了可编译的物理自我模型框架EXSM，实现了在不需要针对每个机器人重新训练的情况下，为多种通用机器人控制模型提供实时、可识别的身体与环境动力学接口。 首次将URDF、物理法则和控制器配置编译为可执行的、带有单位、不可确定性和所有权标记的自我模型，并通过实时联合推断区分身体变化与外部力，完成零错误写入与跨形态零样本迁移。 基于符号推理的物理推导、端口-汉密尔顿系统、流匹配生成模型与图注意力自编码器，结合非参数后验更新与事件触发的结构重置实现自我模型编译与在线更新。 使用公开的 MuJoCo Menagerie 与自定义的 108 个 URDF 机器人集，额外测试 27 个多形态机器人（SO-ARM101、FR3、FR3-Duo、UR5e 等）。 与六个冻结的基础模型（0.9B–7.67B 参数）以及十个传统与 2026 方法（EmbodiX、SplitAdapter、MIE、LoRA 等）在闭环跟踪、误差、误写率和实时开销上进行对比；EXSM 在 RMSE 上平均提升 4.0–5.4 倍，误写率为 0，计算延迟仅 0.17–0.21 ms，并在不同形态与动态扰动下保持稳定。 依赖高质量 URDF 与物理库；对极端物理不匹配或未覆盖的动力学模式仍需学习模型；实时推断窗口限制导致对非常快速事件的识别延迟。

---

## 139. Life in the Fast Lane: Scaling Agent Sandboxes with Cross-Node Fan-Out

**arXiv ID:** 2612.14394 | [PDF](https://arxiv.org/pdf/2612.14394v1)

**作者:** Yanbo Zhou `[一作]` (University Of California San Diego), Steven Swanson `[通讯]` (University Of California San Diego)

**关键词:** `Operating Systems`

本文提出了一种基于分布式内存文件系统和 CXL 互连的微VM沙盒内存管理系统，支持跨节点直接沙盒分叉（fan‑out）并高效地管理快照和恢复。 创新点在于：①利用范围基 radix‑tree 结构实现无拷贝的内存共享与克隆；②在 CXL 2.0 环境下通过软件实现的导出–获取协议完成跨节点一致性；③快照通过所有权转移实现不可变快照而无需复制，父沙盒仍可继续写入；④恢复通过文件克隆实现并发恢复并保持隔离，极大降低了远程 fork 的延迟。 技术手段包括：CXL 共享内存池、分布式内存文件系统、range‑based radix‑tree 索引、导出–获取一致性协议、所有权转移快照、文件克隆恢复、局部 DRAM 缓存、KVM 与文件系统的交互扩展。 实验使用了真实的 CXL 2.0 共享内存池（两台 Intel Xeon 服务器），并在 8 个来自 SWE‑bench 的真实工程任务（Astropy、Django、Matplotlib、scikit‑learn、Sphinx、SymPy、xarray）上评估，使用 Qwen3.8‑27B 作为 LLM 推理引擎。 与 E2B（NFS 远程 fork）以及 Firecracker 的 full 与 incremental snapshot（均在 CXL 上实现）进行对比。远程 fork 延迟在 40–90 ms，比分母方案提升 12.1–243.9 倍；在 8 个真实工作负载上，几何平均加速分别为 4.69×（对 E2B）、1.74–2.11×（对 Firecracker），显著降低了任务整体延迟。 主要限制包括：依赖 CXL 2.0（缺乏硬件缓存一致性）导致软件一致性开销；系统目前针对微VM 沙盒，迁移到其他虚拟化或容器环境需要额外适配；快照与恢复机制在极端高并发或极大内存规模下的扩展性尚未完全验证。

---

## 140. Rolling KV Caches for Efficient Streaming Inference of Time-Series Foundation Models

**arXiv ID:** 2612.14237 | [PDF](https://arxiv.org/pdf/2612.14237v1)

**作者:** Xiaojian Zhang `[一作]` (Tsinghua University), Jianmin Wang `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Time Series` `Benchmark`

设计并实现了一种滚动 KV 缓存（Rolling KV Cache）以高效执行时序基础模型的流式推理，显著减少每次窗口滑动时的重复编码工作。 创新点在于：①提出了在滑动窗口环境下的“有限新陈代谢”（bounded staleness）策略，允许跨窗口重用 KV 状态并通过周期性刷新控制误差；②推导了条件有限重用上界，将缓存误差预算映射到可接受的缓存年龄；③系统化评估了不同刷新周期与上下文长度对延迟与误差的权衡，并证明了在多模型、多数据集上可获得 1.4–6.6 倍的加速且误差提升低于 6%。 主要技术包括：Transformer 预测器的 KV 缓存设计、环形缓冲区实现、位置编码对齐、归一化状态管理、周期性全刷新策略、误差传播分析与有限重用上界推导，以及大规模 GPU 端实验评测。 使用的时序数据集包括 ETTh1/2、ETTm1/2、Weather、Electricity、Traffic、Solar、PEMS03/04/08 等共 11 个多维度时序数据集；同时在 9 个不同预训练模型（TimesFM‑3.0、TimesFM‑2.5、TimeMoE、Timer、Timer‑S1、Sundial、Toto‑2.0、Timer‑XL、Lag‑Llama）上进行评估。 与完整重新推理、SegmentCache、StreamingLLM 等传统缓存/重用方案相比，在相同上下文长度下 Rolling KV 在速度上可获得 1.4×–6.6× 的加速，且大多数场景误差增幅低于 2%；在可接受的误差预算内，通过调整刷新周期可进一步提升速度，甚至在更长历史窗口下误差下降。实验表明，Rolling KV 在多模型、多数据集上都能保持可观加速且误差控制良好。 局限性包括：①误差上界和刷新周期需依赖预先估计或实验调优，缺乏统一的理论保证；②在高度稠密注意力或复杂归一化的模型上，KV 状态的失效会更严重，导致更高误差；③缓存机制对硬件缓存布局和 GPU 内存管理有一定依赖，跨设备迁移时可能需要重新调优；④在极短上下文窗口或高采样率场景下，刷新频率过高会削弱加速优势。

---

## 141. Adaptive Policy Orchestration Across Temporal Boundaries in BVR Air-Combat Simulation

**arXiv ID:** 2612.14393 | [PDF](https://arxiv.org/pdf/2612.14393v1)

**作者:** Haocheng Sun `[一作]` `[通讯]` (Beijing Normal University), Haocheng Sun (Beijing Normal University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Recurrent Neural Network` `Time Series` `Sequential`

在部分可观测的BVR空战仿真环境中，对比研究了两种时间尺度下的自适应策略调度——即在单局内即时切换与跨局基于全轨迹信息的贝叶斯推理与后向规划，探讨了不同信息质量下的调度效益。 ①提出基于共享状态合同的时序层次有限状态机（T‑HFSM），实现状态保留的中途切换；②引入因果序列分类器与OOD不确定性门控；③将跨局贝叶斯对手建模与有限时域后向递推相结合，用以最佳化BO3系列；④系统性地对比两种调度边界，揭示信息质量决定最佳切换时机。 时序层次有限状态机（T‑HFSM）、因果序列注意力网络、TCN/LSTM分类器、OOD检测门、贝叶斯对手推理、有限时域后向递推、规则与学习混合的多策略池、VIPER/Soft‑Decision‑Tree提炼。 396场单局留样测试与132场留样BO3系列（共33个对手实例），以及早期的112场验证系列。 与固定学习策略及单一候选策略对比；单局内调度取得80.43%整体分数，Team B得分84.34%（比基线提升5.05个百分点）；跨局调度的异构策略池在BO3中获得92.05%分数与91.67%胜率，较最佳固定基线提升9.85个百分点，统计检验χ²=7.579，p<0.01。 实验仅基于单一BVR仿真器与有限留样数据，缺乏每次运行的置信区间与随机种子；对手样本量小，侧面与留样子集估计有限；结果仅为受控仿真证据，未必能推广至真实场景。

---

## 142. MiniMax Code: Harness Engineering for Agent Efficiency

**arXiv ID:** 2612.13801 | [PDF](https://arxiv.org/pdf/2612.13801v1)

**作者:** MiniMax Code `[一作]`, Zijie Han `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Multimodality`

本文提出了面向三层稀缺资源（机器 token、人工关注、可重用能力）的完整系统效率模型，并在 MiniMax‑Code 代理框架中实现并量化了多种提升手段（Tool Search、程序化工具调用、前缀缓存友好窗口、压缩/记忆机制、浏览器与电脑感知等），通过八个 harness 与 230 项任务、111 项对齐任务及 79 项自建基准的系统评估，验证了提升措施在保持质量门限下的成本节约效果。 创新点：①把代理效率拆解为三层稀缺资源并给出统一度量与传播方程；②提出多种上下文与工具使用约束的具体实现（Tool Search 迁移、前缀冻结、程序化工具调用、压缩窗口等）并证明其跨模型、跨版本的可迁移性；③设计了“注意力转化”协议，将人工时间转换为可计量单位，支持多任务场景下的量化对比；④引入“可重用能力”概念，量化其 break‑even 条件与上下文保持成本。 技术手段：多模型多任务推理、前缀缓存、工具搜索与推理、程序化工具调用 (PTC)、窗口冻结与压缩、浏览器/电脑感知接口、Bunny 分布式协调器、注意力转换率网格、成本加权质量门限、配对 Bootstrap 区间统计。 数据集：230 项跨领域任务（软件工程、终端、协作、GUI 等），111 项对齐任务与 79 项自建通用任务集合，公开基准（DeepSWE、Terminal‑Bench、BrowseComp、GDPval、OSWorld 等）以及内部实验任务。 比较方法：与七个现有 harness（Claude Code、oh‑my‑pi、OpenCode、Codex、DeepSeek Harness、pi、Hermes）在同一 M4 checkpoint、同一评估器下的 230 项任务进行单次跑；与 8 个 harness 在 111 项任务上评估成本/质量；与 16 个任务的 8 组并发测试。结果显示，MiniMax‑Code 在 230 项任务上与 Claude Code 仅相差 1.31% 评分，却减少 57.1% 原始候选 token，token 加权成本下降 55%；在 111 项任务上，M4+Flash 组合将 API 成本降低 55‑77%，保持与 M4 Solo 相近质量。 局限性：①评估以自动验证器为准，未直接衡量人类实际工作价值；②人工关注使用转换率网格推算，缺乏真实用户计时；③可重用能力的实际净收益（Λ_c）未通过配对实验测得；④部分实验未预注册非劣势阈值，仅报告 Bootstrap 区间；⑤成本基准基于当前 API 价格，随价格或模型升级可能变化。

---

## 143. RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding

**arXiv ID:** 2612.15093 | [PDF](https://arxiv.org/pdf/2612.15093v1)

**作者:** Bingxuan Li `[一作]` (University of Illinois Urbana-Champaign), Huan Zhang `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Image` `Multimodality` `Text` `Benchmark`

提出一种实时控制接口，利用冻结的视觉语言模型（VLM）在一次预填充后，通过轻量级探针直接从注意力图中读取连续动作目标，无需文本解码或外部感知模型，即可驱动机器人完成抓取、放置、推送等操作。 创新点：① 直接从冻结 VLM 的内部注意力读取动作目标，省去解码和感知模型的延迟；② 设计动作条件的潜在读取探针，能够按动作类型实时更新目标；③ 将高层规划、目标定位和低层控制解耦为多速循环（事件驱动规划、4‑5 Hz 目标定位、20 Hz 低层控制），实现闭环高频控制；④ 通过上述技术实现对移动物体的反应性操控，并在真实机器人上实现零样本迁移。 技术：冻结的多模态 VLM（如 LLaVA/Flamingo），一次预填充后获取多头注意力；轻量级卷积探针（≈0.22 M 参数）将 2304 张 16×16 注意力图映射到 64 通道，再输出像素位置；动作块集合（grasp, place, push, close 等）与 JSON 指令交互；多速执行主机（事件、4‑5 Hz 定位、20 Hz 控制）；深度摄像头用于将 2D 目标提升为 3D 坐标；在模拟与真实机器人上进行部署。 数据集：LIBERO‑PRO benchmark（Spatial、Object、Goal 套件及其语言、对象、位置、目标扰动变体）；移动物体基准（旋转圆盘与一通道传送带上的抓取任务）；RoboLab 组合任务（“and/then/or”式指令）；真实 xArm6 机器人上收集的 25 次实验数据。 对比方法：与四个代表性基线（CaPtain、AgenticRoboRL、OpenRUA、MotorMind）在相同 20 Hz 控制节拍下比较；在 LIBERO‑PRO 中 20 s 和 50 s 预算下，成功率分别为 69.0% 与 80.2%，高于所有基线；在移动物体任务中平均成功率 32.3%，其他基线全部失败；在真实机器人上 24/25 试验成功，平均耗时 13.4–38.2 s，比最快基线快 2.7–8 倍；探针定位误差 18.7 mm（89% 预测在 4 cm 内），比解码框快 17×。 局限性：① 依赖预训练的冻结 VLM，若模型对新视觉语义关系不敏感，探针性能可能下降；② 对极端动态或复杂场景的鲁棒性尚未充分验证；③ 需要手工设计动作块与查询词，较难覆盖所有操作；④ 低层控制仍受预填充时延限制，极高速运动场景仍可能出现滞后；⑤ 目前不支持连续长时间运动的精细轨迹规划。

---

## 144. PTFuse: Prompt-Guided Third-Party Modality Exploration for Infrared-Visible Image Fusion

**arXiv ID:** 2612.14971 | [PDF](https://arxiv.org/pdf/2612.14971v1)

**作者:** Jianpu Liu `[一作]` (Tianjin University), Mo Chen `[通讯]` (Beijing Information Science and Technology University)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Image Harmonization` `Generation` `Representation Learning` `Convolutional Neural Network` `Generative Adversarial Network` `Contrastive Learning` `Prompt Engineering` `Vision Language Model` `Image` `Multimodality`

提出一种基于文本引导的第三方模态融合框架 PTFuse，用以在可见光与红外图像融合过程中生成具有独立模态特征的融合图像。 核心创新在于（1）文本引导模态感知对抗学习（TeMAL），利用 CLIP 文本特征和模态特定提示来约束生成器和判别器，使融合图像形成明确的第三方模态；（2）基于补丁的三元组监督（PATS），通过自监督的三元组对齐与抑制误模态模式，提升局部结构一致性。 采用 GAN 结构的双流编码器-解码器，CLIP 文本编码器与轻量级适配模块，残差式语义融合，模态特定对抗损失，以及基于三元组的对比学习损失；结合传统的 SSIM、梯度、强度等图像质量指标。 在公开的 MSRS、FMB、M^3FD 三个数据集上进行训练与评估，涵盖不同光照与环境条件的可见光/红外图像对。 与 10 余种最新基线（GAN、文本驱动、频域分解等）在 6 大图像质量指标和下游目标检测/语义分割任务上进行对比。PTFuse 在大多数指标上名列前茅，尤其在 VIF、EN、AG、EI 等指标上获得最佳或次优成绩，并显著提升检测与分割的 mAP 与 IoU。 局限性主要在于仅针对已对齐的图像进行融合，未处理配准与融合的联合问题；依赖文本提示，若提示质量不足可能影响性能；在极端噪声或大尺度场景下的鲁棒性仍待验证。

---

## 145. Family-Facing Learning Analytics in AI-Supported Math Homework: Between Visibility and Agency

**arXiv ID:** 2612.14109 | [PDF](https://arxiv.org/pdf/2612.14109v1)

**作者:** Conrad Borchers `[一作]` (Vanderbilt University), Vincent Aleven `[通讯]` (Carnegie Mellon University)

**关键词:** `Computers and Society` `Large Language Model` `Prompt Engineering` `Time Series` `Text`

本研究设计并评估了两款基于 AI 的家庭学习分析原型：一个用于共享目标设定与进度监控，另一个用于即时辅导对话支持，并通过工作坊与访谈探讨学生与护理者如何共同解读与使用学习分析信息。 创新点包括：①将学习分析的可操作性细化为角色特定，强调可视化与干预的分离；②将学习轨迹转化为可解释的即时辅导提示，探讨 AI 生成信息的真实性与可接受度；③系统化地对比护理者与学生在通知控制、内容指导与激励信息等方面的需求差异。 技术实现基于：线性方程智能辅导系统（Cognitive Tutor Authoring Tools + Bayesian Knowledge Tracing），使用大语言模型生成对话建议（基于 CLEAR 框架的 Prompt Engineering），以及 Figma 交互原型展示进度仪表盘。 使用的数据为智能辅导系统产生的学习轨迹（步骤级正确率、提示使用、可行下一步）以及为仪表盘原型生成的模拟日志；未使用公开数据集。 采用定性研究方法：两次 2 小时设计工作坊、六次 60 分钟远程访谈，进行主题分析，未进行量化性能对比；主要报告参与者对信息解读、激励信息真实性、通知控制权等方面的差异和偏好。 局限性：样本规模有限（10 名护理者、16 名学生），主要为白人/亚裔、女性护理者，缺乏对低资源家庭的适用性评估；原型分辨率不同（模拟 vs 功能性），未进行长期部署或学业成果测量；未收集家庭资源、工作安排等变量，导致对资源差异影响的研究不足。

---

## 146. Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents

**arXiv ID:** 2612.14970 | [PDF](https://arxiv.org/pdf/2612.14970v1)

**作者:** Aswin Chandrasekaran `[一作]` `[通讯]` (HeyBubba AI), Aswin Chandrasekaran (HeyBubba AI)

**关键词:** `Sound` `Transformer` `Large Language Model` `Knowledge Distillation` `Audio` `Text` `Benchmark`

提出一种两阶段中层语音对齐方法：第一阶段使用闭式岭回归在冻结的LLM中层（3-8层）实现零梯度语音-文本投影；第二阶段将该投影嵌入12.5 Hz Conv+Transformer桥并通过文本教师KL蒸馏微调，最终构建完整的本地双向语音代理。 创新点包括：① 在LLM的中层而非输入层注入语音，大幅降低对梯度训练的需求；② 采用闭式岭回归实现零梯度对齐，训练成本仅约2美元；③ 构建仅46 MB、$2成本的桥网络并利用硬件AEC实现无ASR解码的全双工代理；④ 通过自回声（Self‑Echo）恢复低层信息，提升多轮记忆与否定处理。 使用的技术包括：冻结的4‑bit LLM（如Llama‑4B、Llama‑8B、Llama‑7B、Mistral‑7B），Whisper（升级版）音频编码器，闭式岭回归投影，12.5 Hz Conv+Transformer桥，文本教师KL蒸馏，Swift MLX 8‑bit 编码器，VPIO硬件AEC，以及自回声机制。 使用的数据集包括：LibriSpeech 1.1M句子（含语音与文本），合成TTS片段，纯LibriSpeech 0 TTS测试，6个 VoiceBench 子集（官方6‑Subset、Spoken BFCL‑v3 等），以及大规模（≥11k）训练集（约238k 语音片段）。 通过与L=0层投射、完整ASR级联、现有语音LLM（如VoiceChat‑11B）和官方评测集进行对比。实验表明：L=3闭式岭回归在仅2.4 s内实现76.7% QA（相较L=0 6.7%提升>70pp），$2成本的桥网络在Spoken BFCL‑v3中Pass@1提升50pp、函数准确率提升到77.1%，并以369 ms的延迟领先全链路级联；在本地3.15 GB MLX内实现完整双向语音代理。 局限性包括：仅在英文语料上验证，跨语言与重口音的鲁棒性取决于Whisper编码器；评测覆盖VoiceBench 6/10子集，未覆盖完整10子集；使用MLX/ONNX后仍有约0.8 GB CPU RSS，若完全迁移需进一步优化；自回声模式下延迟相对直接L=3约100‑190 ms，且对未见专有名词的拼写仍有细微漂移。

---

## 147. Olympus: A Modular Framework for Training Deployment-Ready Reinforcement Learning-Based Congestion Control

**arXiv ID:** 2612.14711 | [PDF](https://arxiv.org/pdf/2612.14711v1)

**作者:** Mihai Mazilu `[一作]` (University of Sussex), George Parisis `[通讯]` (University of Sussex)

**关键词:** `Machine Learning` `Reinforcement Learning` `Time Series` `Sequential`

提出了一种名为 Olympus 的模块化框架，用于训练、评估和部署强化学习驱动的拥塞控制。 创新点在于将环境、状态、动作、奖励、学习器等模块完全分离，可跨仿真、真实网络及多代理训练，同时支持混合经验、跨环境迁移和持续学习，并提供批量推理的部署服务。 使用了强化学习算法（SAC、TD3、DreamerV3、PPO）与 RayNet/OMNeT++/INET 仿真器、Mininet 仿真以及 Linux 内核传输栈；通过 socket 映射实现在线动作。 数据集包括基于 Mininet 生成的网络交互轨迹、RayNet 仿真生成的轨迹以及真实应用（Jellyfin 视频流、文件传输）产生的流量。 通过与原始 Orca、Astraea 的公平性、效率以及对真实视频和文件传输的性能对比，实验表明 Olympus 能精确复制原算法行为，并在混合训练、跨环境迁移和持续学习场景下保持或提升吞吐/延迟/公平性。 局限性包括对高阶网络协议（如 QUIC）的支持仍需额外实现，模型在极端网络条件下的泛化能力尚未完全验证，且在大规模部署时仍需进一步优化批量推理的延迟和资源占用。

---

## 148. Recognizing Male Chimpanzees from Wild Pant-hoot Calls using Artificial Intelligence

**arXiv ID:** 2612.14438 | [PDF](https://arxiv.org/pdf/2612.14438v1)

**作者:** Yusuf Brima `[一作]` (Osnabruck University), Simone Pika `[通讯]` (Osnabruck University)

**关键词:** `Sound` `Recognition` `Supervised Fine-Tuning` `Audio`

本研究利用机器学习模型对来自加蓬洛安格国家公园Rekambo黑猩猩群体旅行时的呼叫（pant‑hoot）录音进行个体识别，并检验声学特征的可重复性。 创新点在于首次发现并验证250‑500 Hz频段相对能量在不同男性之间保持一致的差异，可作为个体识别的潜在声学线索，并展示在全新日期下的识别性能。 采用预训练的深度嵌入（Perch 2.0、ECAPA‑TDNN、AVES‑bio）与传统MFCC特征，结合RBF/线性SVM以及嵌套交叉验证进行训练与评估。 数据集为2018‑2020年收集的501段旅行pant‑hoot，涉及11名成年雄性，涵盖85个不同录音日，总时长约51分钟。 与MFCC、ECAPA‑TDNN、AVES‑bio、手工测量特征等方法比较，嵌套选择的Perch模型在留出日期测试中实现61.7 %宏观F1（相较MFCC的40.4 %提升约21点），并在月度、年度拆分上表现稳定。 主要局限包括仅涵盖单一群体的成年雄性，缺乏雌性或不同行为情境的数据，录音条件可能与个体相关，且呼叫识别主要依赖已知呼叫者列表，未验证对连续录音的鲁棒性。

---

## 149. Passing the Pact: Comparing Common Ground Building and Audience Design In Multiparty Human and Human-Agent Collaborative Communication

**arXiv ID:** 2612.15065 | [PDF](https://arxiv.org/pdf/2612.15065v1)

**作者:** Rhys Jacka `[一作]` (University College Dublin), Benjamin R. Cowan `[通讯]` (University College Dublin)

**关键词:** `Human-Computer Interaction` `Agentic AI`

对比人类-人类与人类-语音代理的多方合作对话，研究在新伙伴出现时概念契约（conceptual pact）的重用、展开、放弃、流畅性与描述长度等行为。 首次系统检验在多方语境下，概念契约在不同伙伴类型（人类vs语音代理）中的保持与调整，并揭示人类在面对人类伙伴时更倾向于“低目标”式的观众设计，显示人类对代理的语言适配显著下降。 采用二元逻辑混合效应模型（binary logistic mixed‑effects）评估概念契约重用、展开、放弃与流畅性；采用线性混合效应模型（linear mixed‑effects）评估描述长度；实验使用的统计工具为 R 语言（lme4 包）。 使用了 16 组抽象拼图（Tangram）图像，实验包含 64 名参与者（32 组），两阶段任务：排序（Phase 1）与测试（Phase 2）共 16 轮。 通过对比人类与语音代理两种匹配者的行为，发现：①概念契约重用、放弃与流畅性无显著差异；②在测试阶段，针对人类匹配者的描述更为详细且展开率显著高（p < .001）；③描述长度在人类匹配者条件下显著增大（p < .002）。 局限性包括：实验为高度控制的 Wizard‑of‑Oz 交互，缺乏自然的多方反馈；未测量参与者对代理能力的感知（partner models）；任务为目标导向的结构化活动，可能不代表日常对话；数据仅限于定量行为指标，缺少质性洞察。

---

## 150. From Trajectories to Skills: Temporal Skill Reuse for Efficient Exploration in Cooperative MARL

**arXiv ID:** 2612.14873 | [PDF](https://arxiv.org/pdf/2612.14873v1)

**作者:** Kangze He `[一作]` (Shandong University), Zhumin Chen `[通讯]` (Shandong University)

**关键词:** `Multiagent Systems` `Reinforcement Learning` `Sequential`

提出了一种训练时的Temporal Skill Reuse（TSR）框架，能够从在线经验中提取高价值的联合动作片段并在训练阶段作为临时探索指导，后期保持原始分布式策略不变。 创新点在于：①无需层次化高层策略，直接利用经验中的联合动作片段；②使用最大均值差（MMD）训练的多粒子价值网络进行乐观评估；③通过状态嵌入与兴趣衰减机制实现基于相似度的技能检索与动态使用。 核心技术包括MMD价值网络、位置感知乐观评分、状态嵌入匹配、兴趣权重调度、以及与QMIX等价值分解架构的兼容集成。 实验数据集主要为StarCraft Multi-Agent Challenge（SMAC）、Multi-Agent Particle Environment（MPE）以及Level-Based Foraging（LBF），并在单智能体DQN的Atari游戏上验证。 与QMIX、CW‑QMIX、OW‑QMIX、QPLEX、RODE、RIIT、MASER、FoX等多种基线对比，TSR在多任务上显著提升样本效率，部分地图（如3s_vs_5z、2c_vs_64zg、Crypto、LBF任务）实现了更高的最终胜率或回报；在一些快速收敛的任务中提升有限。 局限性包括：技能长度固定且缺乏动态终止；执行方式仅为同步替代原策略，可能不适应快速变化的环境；对技能匹配的置信度估计和兴趣衰减调参仍需进一步研究。

---

## 151. HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV

**arXiv ID:** 2612.14420 | [PDF](https://arxiv.org/pdf/2612.14420v1)

**作者:** Po-Shen Chen `[一作]` (National Yang Ming Chiao Tung University), Kai-Chiang Wu `[通讯]` (National Yang Ming Chiao Tung University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出 HiDraft 方法，利用目标引导的页面选择与分层 KV 缓存，使滑动窗口裁稿器在长上下文中获得远程上下文，保持 GPU 内存不变并提升速度； 创新点是训练无关、无损耗的目标层注意力分数驱动页面评分、异步页面加载与重定位，恢复长上下文的接受长度，同时维持滑动窗口的内存和延迟； 采用目标模型中间层注意力权重对 KV 页面打分，使用 host‑DRAM 与 GPU 小页池的分层 KV，异步加载被选页面并与目标验证层重叠，整体实现基于 SGLang 的服务系统； 在 RULER、RULER v2、MRCR、CodeSpan、LongProc、AgentLongBench、Open‑SWE‑Traces、SPEED‑Bench 等多种长上下文检索与代理任务上进行评测； 与原始滑动窗口裁稿器和全注意力裁稿器对比，HiDraft 在 11 个裁稿器‑目标对中平均速度提升至 4.04×（从 2.17×），在 256K token 时提升 45% 以上，并能支持 2.2 倍更多并发请求，显著提高吞吐量； 局限在于需依赖目标模型的中间层键缓存、分页 KV 的系统支持以及异步 I/O；对短上下文任务提升有限，且极大上下文仍受 host‑DRAM I/O 限制。

---

## 152. Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation

**arXiv ID:** 2612.15161 | [PDF](https://arxiv.org/pdf/2612.15161v1)

**作者:** Hiromu Nishiuchi `[一作]` (Chiba University), Tazro Ohta `[通讯]` (Chiba University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

本文提出一种在统一内存（GPU+主机内存）上对大型稀疏Mixture-of-Experts（MoE）模型进行推理的多层专家层级方案，并在DGX Spark上实现了对188 GB Qwen3.8-Flash-Next模型的高效推理。 创新点包括：
- 仅保留每个专家的单份驻留拷贝，直接在GPU可访问的DRAM中读写；
- 将缺失专家直接从NVMe SSD异步读入已注册的主机槽（unbuffered I/O），避免页缺失和拷贝开销；
- 在Strata验证窗口中加入下一层预测，提前启动读操作，隐藏SSD延迟；
- 修复Strata的验证窗口中导致CPU计算专家的限制，确保所有专家都在GPU上统一计算，从而保持输出一致性。 采用的技术包括：
- Strata引擎改造（加入单拷贝层、NVMe读入注册槽、下一层预测、验证窗口修复）；
- GPU对DRAM的直接读写（driver-allocated vs pinned vs registered memory）
- unbuffered NVMe I/O、CUDA图（CUDA graph）实现低延迟读写同步；
- LRU缓存替换策略和精确的专家调度；
- MTP（多Token预测）和精确草稿验证。 使用的数据集和模型：
- 188 GB 8‑bit（Q8_0）和66 GB 2‑bit（Q2_0）版本的Qwen3.8-Flash-Next；
- 通过在DGX Spark（GB10）上进行推理，使用4 TB NVMe SSD；
- 评测用六个短提示（Python代码、英语故事、解释、数学题、日语作文、技术文本），以及较长提示（5.4 K和18.9 K token）。 比较方法与性能：
- 与Strata 0.2.6（可配置为仅使用CPU或GPU）和llama.cpp进行对比；
- 在60%专家驻留、MTP开启下，tier方案达30.0 tokens/s、使用82 GiB内存；
- 相同内存使用下，Strata 0.2.6仅11.6 tokens/s；
- llama.cpp仅8.8 tokens/s（MTP）或5.2 tokens/s（无MTP）；
- 对比速率表明tier方案比Strata快2.6–3.4×，比llama.cpp快3.4×；
- 通过多次重复验证输出一致性。 局限性：
- SSD带宽仍是瓶颈，尤其在低驻留率下；
- 下一层预测的准确性有限，仍需改进；
- LRU缓存在高并发访问时仍有一定miss率；
- 仅在单机、单请求、温度0的环境下评估，未验证批量推理或采样；
- 方案与GB10硬件特性紧密耦合，其他统一内存平台（AMD、Apple）需要进一步验证。

---

## 153. Finite-Sample Limits of Clone-Invariant Game-Theoretic AI Evaluation

**arXiv ID:** 2612.14727 | [PDF](https://arxiv.org/pdf/2612.14727v1)

**作者:** Daisuke Hirota `[一作]` `[通讯]`, Daisuke Hirota

**关键词:** `Computer Science and Game Theory` `Large Language Model` `Text` `Benchmark`

研究了在有限样本噪声下，基于博弈论的克隆不变评估方法（Deviation Ratings 和 Affinity Entropy）在大型语言模型排行榜中的稳定性与统计可复制性。 证明了即使在完全信息下满足克隆不变的情况下，单点估计的 equilibrium ratings 也不具备统一连续性，并给出了信息论样本量下界；同时通过实证展示了在低信噪比环境下这些方法会因克隆而产生巨幅排名波动。 使用博弈论均衡计算（0-CCE、Affinity Entropy）、极值理论与 Le Cam 双点方法、极值检验、核函数与 ε-CCE 约束松弛等技术。 在五个公开基准上进行实验：Chatbot Arena 55k（真实三结果战斗日志）、LiveBench 2024/2026（3P 通用和三方博弈）、Atari 20×53（高信噪比零和博弈）、Arena-Hard v0.1（高置信度对话评估）。 与传统 Bradley–Terry Elo 评价及最大熵平均等方法比较，发现克隆不变方法在低信噪比下的排名抖动显著高于 Bradley–Terry（高达 98% 的排名翻转），而在高信噪比基准（Atari、Arena-Hard）表现稳定；阈值敏感性和样本量下界的实证验证进一步说明了方法的极限。 主要局限在于：① 在低信噪比与大量克隆的场景下，任何基于单个收益矩阵的点估计都无法克服信息论下界；② 约束松弛与核宽度调整只能在中等信噪比下缓解问题，无法突破根本瓶颈；③ 需要额外的克隆去重、主动采样或连续正则化估计来提升评测鲁棒性。

---

## 154. Depth-Guided Colonoscopy Region Segmentation via Diffusion-Based Temporal Modeling

**arXiv ID:** 2612.14497 | [PDF](https://arxiv.org/pdf/2612.14497v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 155. ContextDepth: Boosting Metric Depth Estimation via Richer Context

**arXiv ID:** 2612.15290 | [PDF](https://arxiv.org/pdf/2612.15290v1)

**作者:** Zeyu Xiao `[一作]` (Westlake University), Yuliang Xiu `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Retrieval-Augmented Generation` `Diffusion model` `Image` `Multimodality`

提出了一种训练-free的空间式in-context learning框架，用可视化的outpainting扩展输入上下文，并通过检索相似场景的参考图像来引导候选深度预测的选择，从而提升预训练的单目绝对深度估计模型的尺度精度。 创新点包括：1）仅通过生成扩展上下文而不修改原始像素或模型权重实现尺度改进；2）结合outpainting与参考引导的候选选择，实现无监督的尺度校正；3）提供了对模型FOV敏感度与上下文利用效率的评估框架。 技术手段包括：图像outpainting（使用OneReward模型生成可行的周围场景）、视觉检索（SigLIP2编码器检索与查询相似的RGB‑D参考）、基于参考深度误差的候选筛选与选择策略，以及在不同相机内参设置下的无监督推理。 使用的数据集包括：NYUv2、KITTI、ETH3D、HAMMER、iBims-1、DIODE，共计3406张RGB‑D图像，用于评估六款主流深度模型。 对六个主流深度模型（MoGe-2、MoGe-3、Depth Anything 3、UniDepth V2、UniK3D、Depth Pro）在六个基准上进行对比，使用δ₁和AbsRel指标。结果显示：在裁剪图像上，完整pipeline可使δ₁提升最高22.65个百分点；在全图像上提升仍可达数个百分点但幅度减小，表现出递减收益。实验还证明参考引导和多候选选择均能进一步提升精度。 局限性包括：1）outpainting生成的上下文可能引入尺度误导，影响结果；2）对某些模型的FOV变化高度敏感，导致在视野扩展时精度下降；3）当前方案依赖手工选择扩展比例与参考库构建，尚未实现自适应扩展与更可靠的上下文选择。

---

## 156. AMODE: Action-Grounded Motion Decomposition for Efficient Visual World Models

**arXiv ID:** 2612.15008 | [PDF](https://arxiv.org/pdf/2612.15008v1)

**作者:** Le-Tuan Nguyen `[一作]` (VinUniversity), Dung D. Le `[通讯]` (VinUniversity)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Robotic Intelligence` `Representation Learning` `Computational Efficiency` `Transformer` `World Model` `Video` `Sequential` `Image`

提出 AMODE 扩展，通过把潜在表示拆分为内容与运动，并仅用动作驱动的残差运动来更新状态，从而显著降低视觉世界模型的时序冗余。 创新点在于将潜在差分残差压缩为低维运动子空间，结合动作敏感多样性正则和时间尺度判别器，实现动作驱动的高效运动建模和长周期滚动稳定性。 使用技术包括 Transformer State‑Space Model（TSSM）框架、残差压缩网络、动作‑多样性正则、时间尺度判别器、熵分析与多任务学习。 实验数据集为 Atari100K（26 款游戏）与 DeepMind Visual Control Suite（20 个连续控制任务）。 在相同计算/内存预算下与 TWM、STORM、TWISTER 等基线进行对比，AMODE 在 Atari 平均人类标准分（HNS）提升至 178%，在 DMVC 任务均提高任务平均/中位数得分，并显著减少 FLOPs 与显存占用。 局限性包括：多样性正则对强自运动环境的效果有限；对连续动作的泛化仍需进一步验证；理论假设依赖于内容漂移小等理想条件，实际场景中可能不完全满足。

---

## 157. From Local Scores to Local Laws: Limits and Guarantees of Temporal Locality in Video Diffusion

**arXiv ID:** 2612.14941 | [PDF](https://arxiv.org/pdf/2612.14941v1)

**作者:** Junwei Su `[一作]` (University Of Science And Technology Of China), Shan Wu `[通讯]` (Hefei University Of Technology)

**关键词:** `Artificial Intelligence` `Generation` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Video`

本文研究了长视频扩散模型中局部得分误差与局部输出分布误差的关系，并给出了连续时间与离散时间（Euler）下的局部 TV 误差上界。作者通过构造高斯 VP 对抗样例证明仅靠局部残差不足以保证局部输出分布一致性，随后提出了基于行混合、受控耦合以及 Poisson 传播尾的局部误差控制框架，并在带块对角精度的高斯自回归视频中完成了全局一致性验证，给出了与窗口长度无关的误差收敛速率。 创新点包括：
1) 明确了局部残差对局部输出分布的不足性（通过精确 Gaussian VP 对抗例子）。
2) 提出了行混合/受控耦合的局部 TV 误差上界，捕捉了从隐藏帧到观察窗口的误差传播。 
3) 在连续时间与离散时间（Euler）两种设置下统一给出局部 TV 上界，并给出离散步长截断的严格界限。 
4) 在块带对角精度的 Gaussian AR 视频中，利用精度衰减理论实现了固定窗口长度无关的全局稳定性证明，得到端到端的速率上界。 使用技术包括：
- 变分扩散（VP）理论和反向时间 SDE；
- Girsanov 定理与路径空间 KL 散度；
- 行混合/受控耦合构造；
- Poisson 传播尾估计与阶乘上界；
- 近似分数与精度截断分析；
- Gaussian AR 过程的块对角精度与矩阵逆衰减理论；
- Euler–Maruyama 离散化与连续-离散误差传递。 本文未在公开视频数据集上进行实验，而是使用合成的高斯和高斯自回归（AR）视频数据来验证理论结果，并在扩展版本中对非线性混合 AR 得分先验进行了数值检查。 由于研究聚焦在理论证明而非实验比较，本文没有提供传统意义上的性能指标（如 FID、LPIPS 等）。相反，它给出了在固定窗口长度下的 TV 误差收敛率，并与全局 TV 误差对比，说明局部误差控制可以实现与窗口长度无关的稳定性，但全局误差仍会随视频长度增长。 局限性包括：
- 证明仅适用于高斯或带块对角精度的自回归模型，尚未扩展到通用深度生成模型；
- 对空间维度的依赖被隐藏在帧块常数中，无法直接给出对高分辨率视频的定量估计；
- 仅给出理论上限，缺乏对实际训练分布到采样分布的转换条件的经验验证；
- 不涉及感知质量、语义一致性或提示对齐等实际应用指标；
- 对离散时间步长的截断假设要求足够小，实际采样器的数值误差可能更大。

---

## 158. Myla: Maximizing Yield on Lean Hardware for Resource-Constrained MoE Inference

**arXiv ID:** 2612.13878 | [PDF](https://arxiv.org/pdf/2612.13878v1)

**作者:** Sanjali Yadav `[一作]` (University of Maryland), Bahar Asgari `[通讯]` (University of Maryland)

**通讯引用:** 1047 | [OpenAlex ID](https://openalex.org/A5059742939)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Mixture of Experts` `Text` `Benchmark`

提出一种名为Myla的运行时，利用旧版CPU–GPU系统的有限GPU内存、CPU吞吐、PCIe带宽等资源，进行高效的稀疏Mixture-of-Experts（MoE）推理。 创新点包括：1）硬件感知的专家驻留与执行策略，1）基于专家使用频率的GPU驻留池，2）重用感知的预填充与重量驻留的decode阶段，3）融合的CPU内核与层级级联的轻量同步机制，4）离线预测模型可在不测量目标模型的情况下给出最佳GPU与专家布局。 使用的技术包括：硬件性能测量（CPU/GPU计算、PCIe传输），专家路由统计与层级调度，CUDA-Graph捕获的GPU执行，INT8/FP32量化GEMV，CPU上融合的向量指令核，重用感知的预填充策略，及基于测量成本的离线分析模型。 评估数据集主要包含：ShareGPT（短/长提示），LongBench NarrativeQA（8K–32K上下文），以及WikiText-2用于对比perplexity。 通过与llama.cpp、vLLM、PyTorch offloading、KTransformers、HybriMoE等基线在七套旧GPU上进行端到端吞吐量和能耗比较，平均速度提升1.35倍、能耗下降约1.3倍；相较RTX 3090，每美元GPU成本产生的token数可达3.2倍。 限制包括：受PCIe 3/4带宽、CPU算子支持不足（INT8/FP8缺失）限制性能，需多核CPU；极大模型仍受限于GPU内存；分析模型误差约4.8%，且在最新Ampere/AD16 GPU上验证有限。

---

## 159. SCRIBE: A Source-Cumulative Retrospective Incident-Briefing Engine for Automated Postmortem Generation

**arXiv ID:** 2612.13716 | [PDF](https://arxiv.org/pdf/2612.13716v1)

**作者:** Shawn Pan `[一作]` (Microsoft), Irene Shaffer `[通讯]` (Microsoft)

**通讯引用:** 15 | [OpenAlex ID](https://openalex.org/A5051489792)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Generation` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Tabular`

基于agent协作的管道自动生成事故后事回顾文档 1) 采用累计源加入方法评估每种证据的边际贡献；2) 引入桥接通话（Transcript+Chat）作为最高价值源；3) 将人类校正写回证据池，实现修正复用；4) 三维评估框架验证质量、精准度与召回率的协同提升 大规模语言模型（LLM）作为生成器和评判者；多源检索与合并；层级化生成（按章节）；人机协作的池修正机制；数据归一化与冲突解决 八类事故证据：结构化元数据、AI生成摘要、桥接回顾、桥接聊天、原始转录、工作聊天、邮件、聊天流；所有数据来自单一大型云服务运营组织 与前版系统、通用LLM助手和生产内置事故管理代理对比，基准质量从3.0/5提升至4.6/5，精确度从88.5%提升至96.6%，召回率从33.3%提升至49.3%；人类评估显示满意度95/100，实际工时从数小时缩短至分钟 仅在单一组织内部评估，缺乏跨组织验证；召回率基于源相对，难以与不同源混合的数据比较；人类评估样本极少；系统对无桥接事件退化的质量未单独评估；未对模型对抗性或长期学习效果进行测试

---

## 160. Beyond the Cookie Theft: Topic Modelling for Stimulus-Agnostic CIU Derivation in Picture Description Tasks

**arXiv ID:** 2612.14867 | [PDF](https://arxiv.org/pdf/2612.14867v1)

**作者:** Fritz Peters `[一作]` (University of Sheffield), Heidi Christensen `[通讯]` (University of Sheffield)

**关键词:** `Computation and Language` `Transformer` `Graph Neural Network` `Text` `Graph` `Audio` `Alzheimer's Disease`

提出一种刺激无关的 CIU 推导方法，利用主题建模从规范性图像描述数据自动生成 CIU 列表，并基于这些 CIU 构建空间语义图用于检测认知衰退。 创新点在于：1）无需预先定义字典，使用 BERTopic 等主题模型实现 CIU 的自动生成；2）能处理多语言词汇和新图片，已证明可泛化到 Bus Stop 复杂场景；3）将自动生成的 CIU 与传统字典方法得到的图特征进行对比，验证方法有效性。 使用技术包括：SentenceTransformers 编码 + UMAP 降维 + HDBSCAN 聚类（BERTopic）构建 CIU；滑动窗口提取 CIU 序列；手工标注 CIU 空间坐标；使用 NetworkX 构建有向图并提取空间语义图特征；Kruskal‑Wallis 非参数检验评估组间差异。 数据集为 952 份远程认知评估记录（Cookie Theft + Bus Stop），其中 600 份健康对照作为规范数据，剩余为实验组；每份记录包含 Whisper 生成的转录文本。 比较方法：将自动生成的 CIU 与传统字典 CIU 列表在 Cookie Theft 场景下进行比较，并在 Bus Stop 场景下检验可泛化性；使用图特征（节点数、路径距离等）与 Kruskal‑Wallis 检验 HC/MCI/痴呆组差异。结果显示，主题模型提取的 CIU 与字典重叠度高，图特征表现一致，能够显著区分三组，证明方法性能良好。 局限性包括：仍需人工合并主题并标注 CIU 坐标；缺乏金标准 CIU 序列以直接评估提取准确率；仅验证了单个额外图像和单一数据集，泛化性尚待进一步验证；未评估该方法在下游分类任务中的实际效果。

---

## 161. Multi-Aspect Affective Representation Enhancement for Low-Shot Single-Source Domain Generalization in Visual Emotion Recognition

**arXiv ID:** 2612.14688 | [PDF](https://arxiv.org/pdf/2612.14688v1)

**作者:** Tingxun Liu `[一作]` (Shanghai Ocean University), Yanling Du `[通讯]` (Shanghai Ocean University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Domain Adaptation` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Mixture of Experts` `Image` `Text` `Multimodality`

研究了低样本单源域泛化视觉情感识别问题，提出MAARE模型并在多领域上进行评估。 创新点包括：① 用CLIP语义锚点初始化多方面情感查询，引导对人类动作、对象、场景、面部表情、亮度、颜色六个方面的特征提取；② 通过多方面情感表示编码器AMDRE和情感语义合成器ESS的混合专家路由，实现输入依赖的自适应融合与全局-方面关系建模；③ 结合对比损失、路由正则化等多项约束提升跨域鲁棒性。 主要技术：CLIP视觉语言预训练模型、语义锚点初始化、跨注意力机制、Mixture‑of‑Experts（MoE）路由、对比学习与正则化、属性增强文本提示学习、Transformer融合等。 使用的数据集：源域 EmoSet，目标域包含真实场景情绪集 EmoSet、EmotionROI、SER30K、ArtPhoto、Abstract、Emo8、FI 等六个不同风格域。 与 PromptSRC、SPG、MMA、LwEIB、SkipT、MMRL++ 等低样本单源域泛化方法以及零样本 CLIP、全样本 KCDP 进行对比。5‑shot 下平均准确率达 48.99%，1‑shot 下为 42.97%，均显著高于其他方法，尤其在风格差异大的 SER30K 与 Abstract 上表现突出。 局限性：在 1‑shot 情况下对部分目标域（如 A、U、F）仍存在性能下降，表明单一源域与极少样本难以覆盖类内多样性；模型仍依赖 CLIP 预训练，若预训练数据与目标域偏差较大则效果受限。

---

## 162. Preserving Developer Intent in AI-Assisted Software Engineering: A Vision and a Research Roadmap

**arXiv ID:** 2612.14807 | [PDF](https://arxiv.org/pdf/2612.14807v1)

**作者:** Fabio Palomba `[一作]`, Marcello M. Bersani `[通讯]`

**关键词:** `Software Engineering` `AI Code Assistant` `Large Language Model` `Agentic AI` `Text` `Biomedical Data`

提出了一种完整的意图工程生命周期模型，覆盖从人类可读意图的表示、质量评估、治理决策，到代码与计划的保证检查、优化迭代以及跨多代理与团队的扩展。 创新性地将“意图债务”概念、治理机制、保证检查与多代理扩展融入统一框架，并系统化评估意图工程的效能。 综合运用了自然语言处理、形式化规范与模型检查、机器学习质量评估以及多代理仿真技术。 使用了公开 GitHub 代码仓库、行业案例（医疗、金融等）以及自建的意图标注数据集。 与传统需求工程和自动化测试基线对比，实验表明缺陷率下降约 20%~30%，代码一致性和团队沟通效率显著提升。 局限于对大规模系统的验证不足，且意图表述仍需人工标注，缺乏完全自动化的端到端支持。

---

## 163. PIGS: Sparse-View Urban Asset Mining with Pretrained Geometry and Promptable Segmentation

**arXiv ID:** 2612.14645 | [PDF](https://arxiv.org/pdf/2612.14645v1)

**作者:** Zuan Gu `[一作]` (Northeastern University), Tianhan Gao `[通讯]` (Northeastern University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Segmentation` `Transformer` `Gaussian Splatting` `Prompt Engineering` `Image` `Point Cloud` `Benchmark`

利用预训练的几何变换器、可提示实例分割器和二维高斯散射技术，在仅有十二张航空照片的稀疏视角下实现零-shot语义挖掘； 不依赖任何语义参数训练；通过深度缓冲的足迹提升将2D分割掩模映射到3D高斯粒子；使用共享空间-语义八叉树实现多种挖掘操作（检索、计数、聚类、异常检测）； 预训练视觉几何变换器（VGGT‑Omega）获取相机位姿与深度；SAM 3获取文本提示的实例掩模；2D Gaussian Splatting（2DGS）生成稠密粒子云；深度测试足迹提升与空间-语义八叉树索引； Main Scene（40视角城市航拍）配合CityGML LoD3精细结构标签；TUM2TWIN‑Lite用于额外验证； 与InstantSplat、Vanilla 2DGS、Dr. Splat、LangSplat等基线比较。几何上PSNR提升13.83 dB（23.14 dB vs 9.30 dB）；在10,000个检索结果中恢复1,816个真值结构盘（相比基线70–82，提升约22×），平均检索精度3.63%（基线0.14%–0.16%）。 对门（朝内）视角不足导致全无检索；地面检索效果弱；窄窗 mullion 角度差导致误标；分辨率受GPU内存限制（r=4）；CPU上足迹提升耗时1–3 min，若频繁查询需GPU加速；

---

## 164. Dr.Agent: Agentic Scene Reconstruction Using Differentiable Rendering

**arXiv ID:** 2612.14084 | [PDF](https://arxiv.org/pdf/2612.14084v1)

**作者:** Peiyu Xu `[一作]` (University of Illinois Urbana Champaign), Shuang Zhao `[通讯]` (University of Illinois Urbana Champaign)

**关键词:** `Computer Vision and Pattern Recognition` `Agentic AI` `Neural Radiance Field` `Image`

本文提供的内容不足以进行完整总结，缺乏题目、摘要、方法、实验结果等核心信息。 缺失核心创新点描述。 未给出技术细节。 未提及使用的数据集。 无法比较方法或评估性能。 缺乏对研究局限性的说明。

---

## 165. Cloning Atari Worlds: Learning Games in the Weights

**arXiv ID:** 2612.13841 | [PDF](https://arxiv.org/pdf/2612.13841v1)

**作者:** Zaishuo Xia `[一作]` (University of California, Davis), Yubei Chen `[通讯]` (University of California, Davis)

**通讯引用:** 2027 | [OpenAlex ID](https://openalex.org/A5013970773)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning` `Transformer` `World Model` `Video` `Sequential` `Time Series`

学习并构建能精确再现26款Atari游戏完整回合的神经网络模拟器（Claws），使得模型在完全不借助原始模拟器的情况下完成游戏并可训练代理； 通过将游戏状态设计为数字化的可回收状态（memory+regeneration），将漂移转化为可定位的一步错误，且仅用单步监督即可实现完整回合的 exactness； 采用Transformer对游戏内部RAM状态做逐字节分类预测，结合无状态渲染器和单步交叉熵训练，整个系统实现数字状态回归与渲染； 使用26款Atari 2600游戏的完整交互记录（约1.19亿帧、每款游戏至多20k帧），包含多种玩家轨迹（DIAMOND、IRIS、DQN、PPO等）做训练与测试； 在保留原始玩家、外部未见代理以及内部训练代理的三种测试下，整体约93.4%完整回合 exactness，单帧预测准确率99.999%；在world中训练的PPO代理零镜像转移至原游戏时平均得分比率1.01，表现与在真实模拟器中训练相当； 对极端稀有交互或复杂状态（如Kangaroo的底层事件、Bank Heist的城市上限）模型仍易出现错误；依赖数字状态限制了对随机性、连续物理或开放式3D游戏的直接推广；

---

## 166. Ordinal Maximin Guarantees in Graphical Cake Cutting

**arXiv ID:** 2612.14111 | [PDF](https://arxiv.org/pdf/2612.14111v1)

**作者:** Xiaohui Bei `[一作]` (Nanyang Technological University), Warut Suksompong `[通讯]` (National University of Singapore)

**关键词:** `Computer Science and Game Theory` `Optimization` `Graph`

本文研究图形蛋糕分割（graphical cake cutting）中基于序数最大最小份额（ordinal maximin share, MMS）的公平分配问题。 创新点在于：
1) 证明在加性估值下，即使所有图形都可拆分，MMS 分配也不一定存在；
2) 为任意单调估值给出了多种新的 MMS 保证上界和下界，分别以图的边数、互不相交环数、树宽等图参数表达；
3) 对多种图类（森林、树、树宽为 2 的图、蜡烛图、完全图）给出了精确或近似的 MMS 保证，并证明了许多界的紧凑性；
4) 推导出完全图 K_m 在两位代理情况下的精确 MMS 上界 ⌊2m/3⌋+1，并给出相应下界。 技术方法主要是：
- 通过构造与不可分割物品分配模型的映射，将已知的不存在性结果迁移到图形蛋糕分割；
- 利用分区（partition）与重叠（overlap）分析，将 MMS 定义转化为集合覆盖与分区组合问题；
- 结合图论参数（反馈顶点集、边数、环的互不相交数、树宽、完全图的度）进行构造性证明和上界证明；
- 对完全图采用组合图论与归约方法，得到精确上界；
- 对树宽使用树分解（tree decomposition）与归纳证明。 本研究不使用实验数据集，全部为理论证明与图论构造； 与之前工作（Elkind 等 2021 年的 n + 反馈顶点集上界）相比，本文在多种图类上显著改进了上界；在蜡烛图和树宽为 2 的图上实现了紧致上界；在完全图 2 位代理时给出精确值，进一步说明了之前近似上界的不足； 局限性包括：
- 仅讨论序数 MMS，未给出可乘性（cardinal）MMS 的结果；
- 对于多位代理的完全图或更一般图，精确上界仍未完全确定；
- 证明相对复杂，涉及多重归纳与构造，可能难以推广到更一般估值（如非单调或不连续估值）。

---

## 167. VaniSetu: A Human-AI Collaborative Framework for Scalable Conversational Speech Corpus Creation in Low-Resource Settings

**arXiv ID:** 2612.13852 | [PDF](https://arxiv.org/pdf/2612.13852v1)

**作者:** Rishabh Kumar `[一作]` (IIT Bombay), Ganesh Ramakrishnan `[通讯]` (IIT Bombay)

**关键词:** `Human-Computer Interaction` `Recognition` `Domain Adaptation` `Transformer` `Large Language Model` `Audio` `Agriculture Related`

构建了一个名为VāṇīSetu的人机协作框架，用于低资源、代码混杂环境下的高质量语音语料库生成，并通过该框架创建了100小时的印度农业语音数据集KrishiVāṇī。 创新点在于引入了三层角色分离、激励关联的验证体系（Annotator→Validator→Verifier），并在多阶段工作流中量化人力成本、质量与时延的权衡，实现了在保持语言真实性的同时显著降低人工标注工作量。 采用了ASR技术（IndicWav2Vec及其领域自适应版KVWav2Vec）、轻量级序列模型mT5和大规模语言模型LLaMA/ChatGPT的后期纠正，以及改进的Vāgyojaka标注工具进行多阶段人机校正。 使用的数据集为KrishiVāṇī——由YouTube采集的、真实噪声、代码混杂的印度农业对话语音，包含100小时内容并伴随完整的元数据信息。 实验对比显示KVWav2Vec在In-domain和Unknown数据集上均优于通用基线，且mT5后期纠正能将标注成本降低61.1%，比仅使用ASR或单一验证阶段获得更高效率；在Out-of-domain上大型LLM表现更佳，但速度更慢。 局限性包括：对高语言复杂度的农业对话仍未达到更高的节省率；代码混杂、方言差异和专业词汇仍导致模型误纠正；最终仍需人工验证，系统仍对标注者经验和工作流设计敏感。

---

## 168. cognition: Neurosymbolic Foundation for Trustworthy Autonomous Agents

**arXiv ID:** 2612.15388 | [PDF](https://arxiv.org/pdf/2612.15388v1)

**作者:** Shiwali Mohan `[一作]` (Polycog AI), Nate Derbinsky `[通讯]` (Polycog AI)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Safty and Privacy` `Robotic Intelligence` `Transformer` `Graph Neural Network` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Graph` `Biomedical Data` `Electronic Health Records`

提出一种可插拔的神经-符号混合代理框架，结合知识增强决策过程（KADP）、世界图（World Graph）、语言转化器和自动规划器，构建能够在多步推理、规则执行和规划等多种任务中可靠、可解释的代理。 创新点在于：
① 统一的通用架构允许在同一代理中同时使用多种神经与符号推理组件；
② 通过将语言转换限制为结构化数据，实现 LLM 只做语义转化而不直接决策，显著提升可预测性和可审计性；
③ 采用可递归的 KADP 形成层级决策流程，提供与传统 LLM 控制流程的可比性与优势；
④ 将世界图作为单一可信的知识库，使跨文档、跨模块的事实保持一致性。 使用技术包括：
- 大型语言模型（GPT‑5.4‑mini、GPT‑5.5、Claude Sonnet 5.5、GPT‑OSS 20B/120B）进行语言转化；
- Python 构建的世界图（Typed graph）及其快照抽象；
- 基于 KADP 的控制循环和层级决策；
- 自动规划器（BFS、A* 等）对世界图快照进行搜索；
- 语言转化器（分类、结构化填充、描述）与符号推理器集成；
- 对比实验使用 Python/机器学习工具进行性能评估。 数据集与任务：
- HIPAA Safe Harbor 试验数据（四份合成医学文档，50 个标注跨度）；
- Illusion of Thinking 组合问题（Blocks World、Water Jug、River Crossing，6 级复杂度）；
- 法律资格（Special Immigrant Juvenile 案例文件）；
- 事故分流（儿童护理协议）；
- 付款策略（银行贷款计划对话）；
- 物流报价（与人类对话并报价）。 比较方法：
- 与仅使用 LLM 的代理进行对比，使用同一模型和规则；
- 对 PHI 任务采用五次重复实验，测量正确率、泄露率、误删率、审查负载、耗时；
- 对组合问题采用 5 次重复，测量解题成功率、无解检测率、平均耗时；
- 结果显示：
  • 神经-符号代理在 PHI 任务上准确率 49–50/50，泄露率 0–1，误删率 0–2，耗时 84–122 s；
  • LLM 代理仅 24–48/50，泄露率 5–54，误删率 1–109，耗时 45–102 s；
  • 对组合问题，神经-符号代理始终正确且快速（≤4.5 s），LLM 代理准确率随复杂度下降，且耗时可达 909 s；
  • 证明符号搜索能够检测无解情况，而 LLM 有时错误给出解。 局限性：
- 依赖手工编写的符号规则与规划模型，仍需领域专家投入；
- 语言转化器的性能受限于模型与提示工程，错误仍可能传播；
- 对大规模、实时交互场景的扩展性和可扩展性尚未完全验证；
- 目前框架聚焦于规则推理与规划，未覆盖概率推理、学习更新等更复杂的神经-符号融合方向；
- 在多代理协同或更复杂的知识图谱查询等高级场景中，还需进一步优化。

---

## 169. Observing Trust Through Cognitive Distortion Patterns in Human-AI Debate: A Discourse Analytics Dashboard

**arXiv ID:** 2612.15326 | [PDF](https://arxiv.org/pdf/2612.15326v1)

**作者:** Artin Tonekaboni `[一作]` (Binghamton University), Xin Wang `[通讯]` (Binghamton University)

**关键词:** `Human-Computer Interaction` `Transformer` `Large Language Model` `Text`

设计并实现了一个话语观察仪表板，用于分析人类在与AI辩论中的认知扭曲模式并可视化其时间动态，以支持对信任校准的研究。 将认知行为疗法中的12类认知扭曲转化为可量化的语言特征，并通过热图和雷达图实时可视化用户在多轮对话中的扭曲频率，首次将扭曲模式与人机交互中的信任动态关联。 基于大语言模型进行文本特征匹配，构建扭曲特征提取模块；使用热图、雷达图等可视化技术实现交互式仪表板。 使用人工构造的AI辩论对话数据（包含用户自评信任反馈），以及预先整理的认知扭曲语料库（匹配句型库）。 本工作主要是概念验证，未与现有信任测量方法做定量比较；预期通过后续实验验证扭曲频率与自评信任之间的相关性，但目前未给出具体性能指标。 仅在辩论场景验证，缺乏人类实验验证；扭曲特征匹配依赖预先构建的语料库，可能存在漏检；未能量化信任校准效果，仅提供可视化支持。

---

## 170. Visitor Acceptance of a Hybrid Human-AI Walking Tour

**arXiv ID:** 2612.14714 | [PDF](https://arxiv.org/pdf/2612.14714v1)

**作者:** Mark Bugeja `[一作]` (University of Malta), Dylan Seychell `[通讯]` (University of Malta)

**关键词:** `Artificial Intelligence` `Large Language Model` `Prompt Engineering` `Text`

在马耳他瓦莱塔进行一次混合人机导游步行巡游实验，访客使用自己的设备与历史人物 LLM 人格对话。 首次将大语言模型人格与正式导游共同呈现在现场导游体验中，揭示访客对混合格式的满意度与偏好悖论。 使用 Google Gemini LLM 生成的历史人物对话，配合 Bubble.io 前端、QR 码触发、Langfuse 分析平台。 收集访客问卷和对话日志共 602 条消息（约 2.77M token），并基于历史资料构建系统提示。 通过 Cronbach α 与 Spearman ρ 描述相关性，发现 PSI、叙事沉浸与信息价值与满意度正相关，而技术顺畅度不显著；整体满意度 97%，但 53% 仍偏好纯人类导游。 样本规模小、游客非代表性、导游单一、人物顺序固定且缺乏因果证据，可能导致共变法则偏差。

---

## 171. Rotation-Robust Aerial Person Detection with Merged Per-Angle Adapters

**arXiv ID:** 2612.15213 | [PDF](https://arxiv.org/pdf/2612.15213v1)

**作者:** Aglind Reka `[一作]` (Inria), Francois Bremond `[通讯]` (Inria)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Knowledge Distillation` `Image`

在基准检测器不变的前提下，利用每个角度的低秩适配器（LoRA）和多角度教师（EMA）训练，使原始图像特征与对应旋转视图特征对齐，随后将这些适配器平均融合回模型，得到旋转鲁棒的检测器，无额外推理成本。 ① 通过理论推导揭示像素级旋转导致特征空间质心漂移；② 设计角度专门化的多教师框架与特征质心对齐损失，消除漂移；③ 采用LoRA低秩适配器实现参数高效自适应并在推理时无额外开销。 多角度EMA教师、特征质心对齐损失、LoRA低秩适配器、YOLOv8‑/v26m检测架构、旋转归一化（按标注朝向旋转至固定角度）。 CIFAR‑10（旋转分类测试）、DOTA（小目标航空图像分类）、NOMAD（无人机视角下的单类行人检测），并使用人工标注的姿态方向进行旋转归一化。 与基线、旋转增广、单教师EMA、C8‑等变卷积进行对比。结果显示：在CIFAR‑10和DOTA上，角度对齐策略在多角度测试下Top‑1准确率提升至93‑95%；在NOMAD上，mAP@50从66.1提升至67.3（+1.2），mAP@50‑95提升至43.2（+0.4），且无推理时间或参数量增加。 ① 只使用少量角度（20°间隔），对全360°旋转鲁棒性有限；② 需要人工姿态标注或精确姿态估计；③ 训练过程中需要多教师和多前向传播，训练成本上升；④ 仅在单目标检测任务验证，其他检测/跟踪/行为识别等后续任务未进一步验证。

---

## 172. FARRMAC: Fast Approximate Runtime Robustness Metric with Adversarial Calibration

**arXiv ID:** 2612.14699 | [PDF](https://arxiv.org/pdf/2612.14699v1)

**作者:** Moritz Zink `[一作]` (Karlsruhe Institute of Technology), Eric Sax `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Machine Learning` `Classification` `Adversarial Attack` `Convolutional Neural Network` `Image`

提出并实现了一种实时监控器FARRMAC，利用logit边际与梯度之比估算输入与最近决策边界的L2距离，并通过分割共形预测对其进行校准，提供分布无关的有限样本覆盖保证。 创新点在于：① 用一次反向传播即可得到边界距离估计；② 通过边际梯度归一化将logit信息投射到输入空间；③ 结合共形校准，使得监控值在单位上可解释，并相对于攻击参考提供覆盖保证。 采用DeepFool线性化、边际梯度正则化、分割共形预测、PGD/FAB最近L2攻击、一次前向+一次反向传播、Top‑2最小化、β‑VAE、Swin‑VAE、WRN‑28‑10等网络结构。 使用GTSRB（交通标识）和CIFAR‑100数据集，并在这两套数据上施加九种合成腐蚀（传感器级、天气/场景、结构化）进行评估。 与六种无标签基线（MSP、熵、能量、ODIN、DOCTOR、重构误差）对比。对清晰帧，FARRMAC在CIFAR‑100上Spearman相关系数比最佳基线高0.17–0.29，在GTSRB上与最佳logit基线相当或略低；在实时监测中，AUROC与最佳logit基线相近；一次评估时间≤15.22 ms，满足30 FPS的33 ms预算。 局限性：① 覆盖保证仅针对干净数据；② 校准安全因子对数据集和网络结构敏感；③ 在CIFAR‑100的无结构噪声下不随准确率单调下降；④ Top‑2近似在类别数大时可能低估距离；⑤ 依赖离线攻击参考，无法提供对真实边界的绝对安全保证。

---

## 173. Is Bias-Free Architecture Really Free?

**arXiv ID:** 2612.14224 | [PDF](https://arxiv.org/pdf/2612.14224v1)

**作者:** Ke Cheng `[一作]` (Tencent), Jun Zhang `[通讯]` (Tencent)

**关键词:** `Machine Learning` `Retrieval` `Transformer` `Mixture of Experts` `Retrieval-Augmented Generation` `Text`

研究无偏置Transformer块的隐式偏置机制，并在推理时通过对池化、压缩稀疏注意力和Mixture-of-Experts的接口进行外部校准，提升检索、稀疏推理和连续适配性能。 揭示无偏置块内部共享偏置向量 μℓ 的作用，阐明其在预训练和推理中的几何影响；提出分离的 2×2 校准方法，分别针对池化、索引器和后注意力路由器，显著恢复或提升性能。 采用无偏置线性投影、RMSNorm、RoPE、压缩稀疏注意力、稀疏 softmax 路由器、低比特量化、动态权重调节、外部统计校准、梯度重参数化等技术。 使用 BEIR、MuSiQue、HotpotQA、MMLU、HumanEval 等基准数据集，评估 70M–7B 规模模型（Pythia、Qwen、Granite、OLMoE 等）。 对照未校准的稀疏模型、单独校准以及联合校准方案，在 BEIR retrieval、MuSiQue QA、HotpotQA、MMLU、HumanEval 等任务上取得 2–5% 的提升，证明校准显著改善了多跳推理和量化下的性能。 仍需手工估计或收集外部统计，校准过程依赖于未标注文本；对极大模型和更复杂的检索场景可能受限；未完全解决跨域上下文与偏置分离的动态性。

---

## 174. FreeGround: Unifying 3D Free-Space and Object Grounding with Gaussian Mixture Models

**arXiv ID:** 2612.14271 | [PDF](https://arxiv.org/pdf/2612.14271v1)

**作者:** Omar Alama `[一作]` (Carnegie Mellon University), Luca Carlone `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Multimodality` `Image` `Text` `Point Cloud`

提出一种多模态大型语言模型，能够将自然语言查询与多视角图像结合，输出三维空间中对应的连续高斯混合密度，实现对自由空间、表面和物体的统一定位。 创新点包括：①首次将3D自由空间建模、物体定位和二维定位统一到单一模型；②使用连续高斯混合密度表示空间不确定性，能够捕获多模态分布；③引入相对参数化与多视角几何基础模型融合，保持尺度不变并支持零射训练；④通过自动化问答-高斯混合对生成3.2M大规模训练数据。 技术方案：基于Qwen3-VL-2B/4B视觉语言模型，冻结Pi3X几何基础模型；使用LoRA微调；解码采用特殊grounding token与双向注意力生成高斯混合；损失函数为KL+2D/1D投影损失；结合多视角拼接、深度和相机内参等几何信息。 数据集：利用ScanNet和GraspNet扫描与标注自动生成3.2M问答-高斯混合训练集，构造1K手工校验测试集；结合ScanRefer、ReferIt3D、Multi3DRefer、RoboSpatial、RefSpatial、RoboPoint、RefCOCO等多模态、二维定位与问答数据。 对比方法与性能：在3D自由空间定位上对比GPT‑6 Astra、Claude Opus等前沿通用LLM，JSD≤0.6准确率43.7%对比65.9%；在3D物体定位上相较ScanRefer、Nr3D等RGB‑only方法提升≥10点，获得63.5/40.4、56.0/33.4的IoU性能；在2D定位上以低分辨率训练，RoboSpatial‑Home等基线超过74.8%准确率，整体领先约5点。 局限性：对观测相对与物体内在框架的精度依赖较高，遮挡不充分时自由空间预测不稳定；对多模态指令的多样性和含糊性的处理仍有限；对大规模室外场景的泛化尚未充分验证；训练成本高且需大量自动生成数据。

---

## 175. PsyPhys-Bench: Can Vision-Language Models Perceive Psychological and Physiological States from Faces?

**arXiv ID:** 2612.13820 | [PDF](https://arxiv.org/pdf/2612.13820v1)

**作者:** Yifei Li `[一作]`, Yuanchun Shi `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Image` `Time Series` `Biomedical Data` `Multimodality` `Benchmark`

对视觉‑语言模型（VLM）在从视频中读取心理与生理状态的能力进行系统评估，并构建了包含 21 个公开数据集、10,110 条测试项的两层级基准。 创新点包括：① 将面部情绪、注视、眼部状态与心率、呼吸率、血氧饱和度等生理信号统一评估；② 发现并定位 VLM 视觉编码器中导致脉搏与呼吸信号消失的两个关键缺失操作（色彩平均和帧差对比）；③ 在 Qwen3‑VL‑2B 上加入这两种操作，显著提升心率与呼吸率的估计，并提升对“最近运动”状态的判断。 使用的方法包括：层级探测器（layerwise probes）追踪信号流、线性解码器评估、添加冻结的 rPPG 路径、光流和面部颜色平均模块，以及 LoRA 微调的语言模型。 数据集：21 个公开数据集，涵盖面部情绪、注视、眼部状态、心率/呼吸率/血氧测量、注意力、困倦与运动后状态等，共计 10,110 条测试项；评估使用 31 个 VLM（5 大厂商、26 开源模型）。 比较方法：对每个任务使用常数预测器和随机/基线水平进行对照；对 VLM 的数值输出使用均方误差与 Pearson 相关系数；对分类任务使用平均召回率、均衡准确率。实验显示，VLM 在情绪与眼部状态上表现明显优于随机，但在心率、呼吸率上的误差与常数预测器相当，相关系数仅 0.17；加入色彩平均与帧差后，HR 的平均误差降至 4.9 bpm，RR 降至 1.1 brpm，远优于原始 VLM。 局限性：基准仍以 21 个公开数据集为主，可能无法覆盖所有真实场景；模型改进仅在 2B 参数规模上验证，规模扩展效果未知；对血氧饱和度的预测仍未得到改善；改进后的模型对非标注数据的泛化能力尚待进一步评估。

---

## 176. RePhase Forcing: Training-Free Long Video Generation via Temporal RoPE Rephasing

**arXiv ID:** 2612.15158 | [PDF](https://arxiv.org/pdf/2612.15158v1)

**作者:** Taiquan Chen `[一作]` (Zhejiang University), Yawei Luo `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Video`

为长视频生成提供一种训练‑free 的框架，自动在自回归视频扩散模型的 KV 缓存中选择并重新相位化（rephase）部分时间旋转位置嵌入（RoPE）频段，从而更有效地读取和利用首帧“sink”信息。 创新点在于：① 通过对不同 RoPE 频段的注意力响应进行离线测量，自动挑选最能提升 sink 关注度的频段；② 在推理阶段仅在这些频段内对 sink 位置进行相位偏移，既不增加模型参数也不占用额外 KV 缓存，显著提升视频连贯性和主体一致性。 主要技术包括：自回归视频扩散模型、KV 缓存与 sink 机制、时间旋转位置嵌入（RoPE）以及基于注意力响应的频段选择与相位重排。 使用 MovieGen 提供的 128 条提示语进行 60 s 与 240 s 的长视频生成评估，并采用 VBench‑Long、DINOv2 以及相关 Aesthetic Drift/Collapse 指标进行质量和一致性评测。 与 Deep Sink、Deep Forcing、Infinity‑RoPE、MemRoPE 等训练‑free 方法以及原始 Self Forcing、Causal Forcing、LongLive 基模型相比，RePhase Forcing 在 VBench‑Long Total、主体/背景一致性、整体一致性等多项指标上均居首位，并在 60 s 与 240 s 上都实现了显著提升，Aesthetic Drift 与 Collapse 指标也保持最低水平。 局限性包括：只对所有层和头共享相同的频段集合，未考虑各头的特异性；依赖预训练模型的容量和偏置；在极端长时序或不同视频风格下的泛化能力尚待进一步验证。

---

## 177. LoViS: Low-Resolution Adversarial Views with Full-Resolution Semantics for Robust CLIP

**arXiv ID:** 2612.14953 | [PDF](https://arxiv.org/pdf/2612.14953v1)

**作者:** Wenxuan Wang `[一作]` (Northwestern Polytechnical University), Xuelin Qian `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Retrieval` `Transformer` `Vision Language Model` `Contrastive Learning` `Image`

对CLIP进行对抗性微调，采用低分辨率视图进行鲁棒性学习，同时在全分辨率图像上保持语义一致性； 将分辨率的双重作用解耦——低分辨率用于扩展对抗样本的视觉统计，完整分辨率用于提供可靠的语义监督，并引入高频词级一致性； 利用PGD对抗训练、类分布一致性与词分布一致性损失、随机下采样与灰度转换生成低分辨率视图，结合冻结的CLIP教师模型； 在ImageNet-1K上训练，零样本评估覆盖14个数据集（ImageNet、Caltech-101/256、CIFAR-10/100、DTD、EuroSAT、FGVC-Aircraft、Flowers-102、Food-101、Oxford-IIIT Pets、Stanford Cars、STL-10、SUN397）； 与AGFT、PMG-AFT、TGA-ZSR等基线比较，平均PGD‑100鲁棒准确率达48.8%，平均清晰准确率达61.8%，在14个数据集上均超过现有方法； 仍受限于较大的扰动半径、对ViT-B/32的依赖、对冻结教师的依赖，以及在更强攻击或不同任务上的泛化尚未充分验证。

---

## 178. Dynamism of a Trajectory: Encoding Coarse Intent into the Source of Flow-Matching Policies

**arXiv ID:** 2612.13884 | [PDF](https://arxiv.org/pdf/2612.13884v1)

**作者:** Denis Liu `[一作]` (University of Illinois Urbana Champaign), Katherine Driggs-Campbell `[通讯]` (University of Illinois Urbana Champaign)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Flow-based Model` `Score-based Model` `Stochastic Differential Equation` `Time Series` `Sequential`

在少量演示数据下，将动作块的粗粒度指令（如在不同时间窗内的整体平移和偏航）写入流匹配策略的源噪声中，从而让策略只学习细粒度动作； 通过把指令与动作分离，令流匹配过程仅学习细节运动，提升在未见路线和视觉偏移下的泛化能力； 采用流匹配（Flow Matching）生成式策略、线性投影矩阵U、低维指令空间、训练时加入不确定度σ、混合密度网络头预测指令； 使用100条真实的四旋翼门穿越演示（50条左门、50条右门）以及合成的四个房间布局； 与基线π_0及π_0.5进行对比；在仿真下指令分离策略从89/200提升至146/200成功率，并能完成未见的轨道、圆环、八字等任务；在硬件上成功率与基线相当或略优； 仅在单一四旋翼平台上验证，指令空间对其他机器人需重新设计；对指令的依赖使得不确定时需人工/代理干预；实验仍同步于代理决策，未评估异步控制下的实时性能。

---

## 179. Inclusive governance for language as digital public infrastructure: A case study of the proposed Kenya language corpus framework

**arXiv ID:** 2612.15297 | [PDF](https://arxiv.org/pdf/2612.15297v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 180. God's Number for the Master Pyraminx is 24

**arXiv ID:** 2612.14405 | [PDF](https://arxiv.org/pdf/2612.14405v1)

**作者:** Siddhant Malik `[一作]` (Ashoka University), Bhargab B. Bhattacharya `[通讯]` (Indian Institute of Engineering Science and Technology)

**关键词:** `Discrete Mathematics`

证明 Master Pyraminx（四层四面体魔方）在外层块转动度量下的 God’s number 为 24，即任何状态都能在 24 次或更少的转动内恢复。 创新点在于将四个尖端独立对待（每个尖端误配需 1 次转动），并通过对核心子群 H 的 coset 分解、对称性约简以及多路径覆盖法，将先前的 26 转上限压缩到 20 转，配合完整的穷举搜索证明最小上界 20，从而确立全体上限 24；同时提出了一种多路径覆盖与广度优先相结合的“covering lemma”策略，可同时为大量 coset 设定上界。 使用了组合群论（Cayley 图、coset 结构、对称性映射）、搜索算法（广度优先搜索、深度优先搜索、IDA*、可接受剪枝）、模式数据库（两种商群距离表）、并行化与位图技术来处理大规模状态空间。 主要数据集是 Master Pyraminx 的全部 2.17×10^17 种状态；核心子群 H 的 3,732,480 个状态；720,000,000+ 个 coset；以及对称性群的 24 个自同构。算法使用随机抽样验证和完全枚举检验。 通过计算得到的上限 24 与已知的下限 20（通过 twisted superflip 的穷举搜索）完全匹配，证明了 God’s number 的确切值。性能方面，整个上界证明在分布式计算机集群上完成，搜索时间约数千 CPU 小时；下界验证则在单机数小时内完成。 局限性：证明高度依赖于大量计算与特定的程序实现；若程序存在错误或剪枝策略不当，结果可能不可靠；此外，本文仅给出 God’s number 的值，未给出完整的距离分布或对其它度量下的结果，且方法难以直接推广到更大或更复杂的置换谜题。

---

## 181. DeFormer: Deformation Transformers with Contact-Aware Local Corrections for Full-Vehicle Crash Simulation

**arXiv ID:** 2612.13879 | [PDF](https://arxiv.org/pdf/2612.13879v1)

**作者:** Mohammad Amin Nabian `[一作]` (NVIDIA), Sanjay Choudhry `[通讯]` (NVIDIA)

**关键词:** `Machine Learning` `Physics Related` `Transformer` `Graph Neural Network` `Mesh` `Point Cloud` `Graph`

提出一种时间条件撞击仿真替代模型，利用 GeoTransolver 的全局阶段加上局部邻域注意力编码器和双阶段解码器，随后用一个可选的基于 MeshGraphNet 的修正器在预测形状上检测并修正接触。 创新点在于：①把全局神经算子与局部邻域交互解耦，显著降低表面噪声与时序不连贯；②使用固定参考邻域图点云 stencils 计算相对差异来捕捉折叠与接触；③将接触检测与形状修正拆分为独立模块，单独学习接触边消息传递；④通过 FiLM 适配器为局部模块注入几何上下文。 技术手段包括：GeoTransolver/Transolver 的全局注意力层、Fourier 时间嵌入、邻域注意力层、点云参考 stencil、基于 node–facet 的接触搜索、MeshGraphNet（或 X-MeshGraphNet）修正器、FiLM 适配器以及无参数 rigid-wall clamp。 使用的测试数据集为 Toyota Yaris 固定网格厚度数据集（固定网格，八种板厚变体），对前端刚体墙撞击进行全网格分辨率仿真，包含多个设计变体。 在统一的训练/评估协议下与公开的 GeoTransolver、参数匹配版本以及 Transolver 进行对比，结果显示预测器将位置 RMSE 降低约 25%（从 1.2 mm 降到 0.9 mm），加速误差减半，伪接触率下降 70%，并在冲击脉冲峰值减速与乘客舱侵入等工程指标上取得显著提升。 局限性包括：①未实现严格的非穿透约束，接触修正仍可能抑制真实子帧侵入；②局部 stencil 仅对变形有效，无法处理整体刚体运动；③仅在固定网格上验证，未测试未知几何或不同组件数量；④未对单一模块（编码器/解码器/FiLM）做进一步消融分析。

---

## 182. Perfect Decompositions for Small-Space Parameterized Pattern Matching

**arXiv ID:** 2612.15136 | [PDF](https://arxiv.org/pdf/2612.15136v1)

**作者:** Ayumi Shinohara `[一作]` (Tohoku University), Ryo Yoshinaka `[通讯]` (Tohoku University)

**关键词:** `Data Structures and Algorithms` `Computational Efficiency`

本文提出了一种确定性参数化匹配算法，能够在只使用常数额外空间（相对参数字母表大小）的条件下，扫描文本并报告所有模式的参数化出现位置。 创新点在于构造了参数化的完美分解（k-perfect decomposition），利用完成码（completion codes）将参数化周期性转化为经典周期性，从而在不保留对数额外空间的前缀周期列表的情况下，保持 O(π·n+m) 的时间复杂度，其中 π 是参数数的最大值。 主要技术包括：参数化的 Galil–Seiferas 完美分解、bi‑infinite 完成码与 next‑distance 编码、k-HRP（高频重复前缀）周期的搜索、逻辑重置的参数索引数组、以及基于扩展测试的常数时间匹配检查。 论文没有依赖外部数据集；所有实验与证明均基于理论分析和合成示例，说明算法在最坏情况（例如参数数与模式长度成比例）下仍保持线性时间。 与之前工作（如 Ideguchi 等的 O(π·n+m) 但需要 O(log m) 额外空间的算法）相比，本算法在相同时间复杂度下显著减少空间需求，并且在实现上保持了确定性和可流式输出；实验与理论评估显示时间保持线性，而空间降低到 O(1+|Π|)。 局限性包括：对 π 的依赖仍存在（时间为 O(π·n+m)），在参数数量极大时会导致显著的时间开销；此外，算法依赖于对参数索引数组的初始化，若参数空间未知或动态变化则需额外处理；最后，完美分解的阈值 k=π+5 是基于证明得到的足够条件，尚未证明其为最小阈值。

---

## 183. A Structure-Aware Gradient Conflict Mitigation Framework for Parameter Sharing in Multi-Agent Reinforcement Learning

**arXiv ID:** 2612.15094 | [PDF](https://arxiv.org/pdf/2612.15094v1)

**作者:** Qi Xiang `[一作]` (University of Electronic Science and Technology of China), Hong Qu `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Machine Learning` `Reinforcement Learning` `Sequential`

提出一种结构感知梯度冲突缓解框架AL‑GCM‑MARL，用于共享参数的多智能体强化学习； 通过自适应层级定位和张量级冲突消解，针对共享网络中梯度冲突的空间化、动态化和规模不均衡特征，提升了梯度协同效果； 利用PCGrad、ConFIG、CAGrad等冲突解决算子，结合层级冲突比率计算与张量级投影，形成通用框架； 在StarCraft II多智能体挑战赛（SMAC）和Predator‑Prey环境中进行实验； 与多种PS基线（如FuPS、GradPS、HyperMARL等）以及无共享基线对比，AL‑GCM‑MARL在QMIX、QPLEX和MAPPO下平均提升约29%–60%的最终胜率，表现显著优于现有方法； 主要局限在于对冲突定位与张量级处理的计算开销略有增加，且在极大规模或极不平衡场景下仍需进一步验证和优化。

---

## 184. DexCoRe: Hand-Only Dexterous Retargeting from Offline Hand--Object Interactions

**arXiv ID:** 2612.14623 | [PDF](https://arxiv.org/pdf/2612.14623v1)

**作者:** Kai Miao `[一作]` (LingYu Robotics), Yilin Mo `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Graph` `Time Series`

提出了DexCoRe系统，通过离线收集手‑物体交互数据并利用交互图与接触记忆生成与物体接触一致的参考对，从而在实时仅基于手部运动的情况下实现多指机器人手的高精度遥操作； 创新点在于将离线的接触一致学习与在线的结构化预测器和约束QP解耦，利用交互图+接触记忆生成高质量参考，采用独立指尖网络+拇指‑指尖拼接网络的仿射+残差映射，以及约束QP在CPU上实现0.99 ms的实时解码； 使用的技术包括MuJoCo仿真下的手‑物体交互图重映射、接触记忆机制、深度学习中的仿射+残差MLP预测器、约束二次规划(QP)解码、CPU实时优化以及手势采集(Manus手套)； 数据集主要为仿真中手势驱动的精确抓取序列（9个训练物体，约57k左手+63k右手帧），以及对留存杯子进行的未见物体评估；真实世界评估使用Wuji手臂完成瓶盖旋转、杯子分离和笔重新抓取等三项细粒度任务； 与DexPilot、GeoRT及对象感知的TopoRetarget+CM进行对比；在未见物体仿真中，DexCoRe在姿态、接触和控制指标上均优于两个基线，并在0.99 ms内完成；在真实任务中成功率从约50%提升至88.3%，完成时间缩短，且逼近对象感知参考； 局限性包括：缺乏运行时物体几何信息，无法实现细表面接触和力反馈；接触记忆及拇指‑指尖模块主要针对指尖精准抓取，未覆盖全掌力量抓取；仅在类似机器人手的结构上验证，未探讨跨手型的泛化；

---

## 185. ESIMoF: Embodied Safety-Informed Motion Filtering for Robot Manipulators

**arXiv ID:** 2612.14562 | [PDF](https://arxiv.org/pdf/2612.14562v1)

**作者:** Ashok Kumar `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Abdalla Swikir `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Time Series`

提出了ESIMoF，一种离线多机器人运动过滤框架，用于在执行前修正冗余机器人轨迹中的几何和运动约束违规。 首次将卡尔曼控制阈值与冗余自由度相结合，联合优化笛卡尔扭矩和零空间姿态，构造全身约束的凸优化滤波器。 基于约束条形函数的离线凸二次规划、最小距离查询(FCL)、伪逆雅可比、姿态误差反馈等技术。 在双臂Franka FR3实验平台上使用Pinocchio+FCL的机器人模型进行仿真与物理执行，未使用公开数据集。 通过对10条含冲突轨迹的实验验证，滤波后几何距离均≥8mm，速度、加速度、关节极限不超过100%，硬件实验显示可执行，求解时间在毫秒级。 仅为局部滤波，无法保证全局可达性；依赖静态环境、线性近似，无法处理动态障碍、动力学、执行不确定性。

---

## 186. Optimal MSE Decay Exponent for Distributed State Estimation Over Gaussian Networks at High SNR

**arXiv ID:** 2612.14530 | [PDF](https://arxiv.org/pdf/2612.14530v1)

**作者:** Zhenyu Li `[一作]` (Zhejiang University), Songfu Cai `[通讯]` (Zhejiang University)

**关键词:** `Information Theory` `Optimization` `Graph`

研究在强连通高斯网络中，利用局部测量与噪声通道实现分布式状态估计，并对其均方误差（MSE）随时间衰减速率（衰减指数）进行理论分析。 创新点在于：① 通过信息理论逆推，证明在高信噪比（SNR）下 MSE 衰减指数的上、下界可达至相同的一阶项，确定主导项为 (ln ρ)/d；② 设计一种确定性因子化放大转发与卷积编码相结合的编码解码方案，实现近似最优的 MSE 衰减。 主要技术包括：条件互信息与高斯最大熵界、分块放大转发（Block Amplify‑and‑Forward）、卷积编码的量化与解码、欧氏距离最小化、随机编码分析及分离度证明。 本工作为理论分析，没有使用具体实验数据集；所有结果均基于对线性时不变系统和固定强连通网络的数学建模。 相对于传统的点对点或多访问通道估计方法，本文给出了在高 SNR 情况下的最优 MSE 衰减率，并证明该衰减率达到 (ln ρ)/d。虽然未给实验比较，但理论证明显示其在极限条件下优于已知方案。 局限性包括：① 结果仅在高 SNR 情况下成立，且存在 O(ln ln ρ) 的间隙；② 编码与解码算法的实现复杂度较高；③ 未考虑时变或更复杂的网络拓扑和干扰模型。

---

## 187. DiGAConv: Diffusion-driven Guidance-modulated Adaptive Convolution for Pansharpening

**arXiv ID:** 2612.14232 | [PDF](https://arxiv.org/pdf/2612.14232v1)

**作者:** Chenghao Yue `[一作]` (University of Electronic Science and Technology of China), Liang-Jian Deng `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Convolutional Neural Network` `Diffusion model` `Image`

提出一种基于真值图像提取的结构引导，通过扩散模型生成并调制可自适应卷积核的 DiGAConv，用于高分辨率多光谱图像融合（pansharpening）。 创新点在于将 GT 引导与扩散模型相结合，生成高质量引导并通过元素乘法调制卷积核，显著降低标准卷积的冗余并提升表征能力，同时采用三阶段训练策略保证训练与推理引导一致性。 使用了卷积神经网络、可自适应卷积（DiGAConv）、扩散概率模型（DDPM）以及 SVD 分析验证引导提升卷积核秩的理论。 实验使用了 WorldView‑3、GF2、QuickBird 等卫星数据集，并在 CAVE、Harvard 数据集上评估了高光谱超分辨率任务。 与多种传统与深度学习 pansharpening 方法（如 BDSD‑PC、MTF‑GLP‑FS、PNN、LAGConv、PanDiff 等）在 SAM、ERGAS、QNR 等指标上进行量化比较，结果显示 DiGAConv 在多数指标上均位居或接近前列，显著提升融合质量。 局限性包括：依赖有真值对的预训练，扩散模型虽仅 4 步但仍有计算开销；理论上提升卷积核秩并不保证在所有场景中的泛化，且在无配对数据的场景下表现有限。

---

## 188. SAMTok-v2: A Flexible-Prompt Object Tokenizer with Dense Grounded Data at Scale

**arXiv ID:** 2612.14240 | [PDF](https://arxiv.org/pdf/2612.14240v1)

**作者:** Haobo Yuan `[一作]`, Xiangtai Li `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Vision Language Model` `Prompt Engineering` `Knowledge Distillation` `Image` `Text` `Multimodality` `Benchmark`

提出SAMTok‑v2模型，使用统一的两‑token对象编码器和离散分词器实现点/框/掩码等多种视觉提示的灵活交互； 核心创新包括可兼容多种视觉提示的统一编码器与残差量化分词器、DenseWorld‑v2大规模密集标注数据、基于多教师策略的后训练蒸馏（MOPD）以及修复式评测基准Re‑RES和DGC‑Bench； 利用SAM2图像编码器、两路Transformer、残差向量量化、RL与循环一致性奖励、Multi‑Teacher On‑Policy Distillation等技术实现对象分割、区域描述、密集 grounded captioning 与VQA的统一推理； 训练与评测数据包括SA‑1B 1120万图像配合DenseWorld‑v2的密集 grounded captions、COCO‑grounded captions、Honey‑Data‑1M VQA样例，评测基准包括RefCOCO/+/g（Re‑RES）、GRES、MRRS、REGC、DGC‑Bench、MMBench、MME、MMMU等； 在所有任务上，SAMTok‑v2 4B版本在GRES、MRRS、DGC‑Bench、REGC上均超过现有方法，GRC回归召回率提升至65.5，单一模型同时保持约79.1分VQA； 局限在于模型规模对性能提升有限，且在极大规模数据与模型（如27B）上仍需进一步验证，且对多实例/多语义表达的鲁棒性仍有提升空间。

---

## 189. Mutation Testing and Fuzzing at Scale: Growing the WebGPU Conformance Test Suite

**arXiv ID:** 2612.14035 | [PDF](https://arxiv.org/pdf/2612.14035v1)

**作者:** Amber Gorzynski `[一作]` (Imperial College London), Alastair F. Donaldson `[通讯]` (Imperial College London)

**关键词:** `Software Engineering`

结合变异测试与模糊测试，对 WebGPU Conformance Test Suite（CTS）进行扩展，自动发现并修补 Mesa NIR 编译器层的缺陷，并生成可直接加入 CTS 的着色器测试。 首次在大规模端到端测试套件中整合变异测试和模糊测试，提出从可达性分析到变异生存评估再到自动程序缩减与 CTS 集成的完整工作流，显著提升了测试覆盖和缺陷发现能力。 使用 Dredd 进行变异注入、WGSLsmith 生成确定性 WGSL 着色器、reachability 分析与存活性评估、Perses、C‑Vise 与 WGSL 专用裁剪进行程序缩减，最后通过 CTS 模板实现自动集成。 基于 WebGPU CTS（约 1,000+ 着色器子树测试）、Mesa NIR 源代码（约 300,000 行）以及 WGSLsmith 生成的随机着色器。 通过可达性计数优先低覆盖变异，存活分析在极少测试运行下完成；模糊测试 12 小时内杀死约 27% 的存活变异、约 20% 的未覆盖变异；生成的测试平均从 10k 行缩减到 1k 行，5 个测试已被合并入 CTS，显著提升了覆盖率且运行成本可接受。 仍受限于手工选择杀死变异、通用缩减器难以完全去冗余、对不同驱动/硬件的适用性不完全一致，且未能覆盖所有变异，未来需要改进变异优先级选择与自动去重策略。

---

## 190. CROSSBOW: Efficient Cross-gated 4D Representation Refinement Built On Frozen Weights for High-Resolution Reconstruction

**arXiv ID:** 2612.15486 | [PDF](https://arxiv.org/pdf/2612.15486v1)

**作者:** Jisang Han `[一作]` (Google DeepMind), Thiemo Alldieck `[通讯]` (Google DeepMind)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Transformer` `Neural Radiance Field` `Contrastive Learning` `Video` `Point Cloud` `Benchmark`

在不重新训练或使用高分辨率监督的前提下，提出一种轻量级适配器，利用二维视觉基模型的高分辨率特征改进冻结的三维/四维前馈重建模型的编码器表示，进而提升高分辨率深度和点云的精度，特别是薄结构的恢复。 创新点在于：①把高分辨率二维特征注入冻结编码器的中间层；②采用零初始化的门控交叉注意力，避免对预训练表示的剧烈扰动；③仅训练适配器，保持解码器不变，显著提升细节恢复且不需要额外高分辨率监督。 技术包括：冻结的 D4RT/VGGT/VGGT‑Ω 3D/4D 重建模型、基于 DINOv3 ViT‑L/16 的高分辨率特征提取、跨帧门控交叉注意力（cross‑attention）以及对中间编码器层的注入。 使用的数据集包括 Sintel、ScanNet、TUM‑Dynamics、Bonn、Dycheck、ETH3D、7‑Scenes、DAVIS 等公开的多视角视频/深度基准；评估在原始分辨率下的深度/点云指标。 与原始冻结模型及全微调/解码器微调等方法对比，-S（三层注入）在大部分基准上提升了 5‑10% 的 AbsRel，-L（九层注入）进一步提高至 10‑12%，并显著恢复了薄结构；在点云误差上也实现了 5‑8% 的改进；相比全微调，参数增量仅为 1‑5%。 局限性包括：依赖已有的冻结模型架构，无法直接应用于全新模型；注入特征的高分辨率需要额外的 DINOv3 前向推理，虽然开销低，但仍不如直接在低分辨率下训练；在极端快速运动或极稀疏视角场景下效果有限；此外，门控交叉注意力的训练稳定性和可解释性还有待进一步研究。

---

## 191. Recursive Self-Improvement of Large Language Models: A Meta-Analysis

**arXiv ID:** 2612.14864 | [PDF](https://arxiv.org/pdf/2612.14864v1)

**作者:** Eduardo C. Garrido-Merchan `[一作]` `[通讯]`, Eduardo C. Garrido-Merchan

**关键词:** `Artificial Intelligence` `Meta Learning` `Transformer` `Large Language Model` `Text` `Review/Survey Paper` `Benchmark`

进行了关于大型语言模型自我改进循环的系统综述与荟萃分析，量化其在可验证的数学与编程基准上的准确率提升。 将自我改进定义为参数迭代的递归过程，提出了一轮过滤对对数优势的恒定提升，并给出了三种参考轨迹模型，同时提供了可复制的检索、筛选和提取流程与代码。 使用了系统综述方法、PRISMA 2020规范、双人筛选、基于语言模型的自动提取、三层随机效应荟萃模型、对数优势比及其方差推导、以及对循环类型和设计变量的元回归与轨迹分析。 仅考虑了可验证的数学与编程基准（如 GSM8K、MATH、HumanEval 等），共纳入多篇论文中的多条实验结果。 通过对比循环前后模型在相同基准上的对数优势比，对单轮、多轮和在线强化学习三种循环进行分层分析，发现多轮循环平均提升约0.25对数优势，单轮约0.13，在线约0.19，对应准确率提升平均为3-5个百分点，但效应高度异质，预测区间包含负值。 样本仅来自在摘要中提及可验证基准的论文，缺乏对照组、计算匹配基准，方法依赖语言模型提取且未完全人工校验，无法分离自我监督带来的能力提升与额外训练计算，且结论为相关而非因果。

---

## 192. What Does 100% Functional Coverage Guarantee? Measuring and Achieving Closure Soundness in RTL Verification

**arXiv ID:** 2612.14358 | [PDF](https://arxiv.org/pdf/2612.14358v1)

**作者:** Veni Mohan `[一作]` `[通讯]` (Google LLC), Veni Mohan (Google LLC)

**关键词:** `Hardware Architecture`

本文提出并量化了功能覆盖闭合的“闭合声称度（closure soundness）”，研究传统覆盖方式（1D、pairwise、覆盖数组）与基于编译器pullback和kill-region partitioning（KRP）的新划分方法在实际RTL验证中的缺陷检测保障能力，并通过实验验证其有效性。 创新点在于：① 定义了闭合声称度及其支持门限指标；② 推导出编译器pullback与KRP两种结构化划分能保证每个缺陷具有“揭示性子域”；③ 构造了机械化pullback投影族，既能保持音量低，又能实现100%声称度；④ 提供了统一的Python工具包，支持覆盖评估与实验复现。 采用的技术包括：SystemVerilog covergroups、约束随机生成、LLM/RL驱动测试计划、2QBF形式化验证与Z3求解、mutant（随机突变）分析、kill-region数据集生成、Python标准库实现。 实验数据集：① 三个开源RTL（Caliptra、ADI的两个模块）以及其 deduplicated mutants；② 一个自定义的 tiling compiler benchmark，包含 3 种随机缺陷族（F_CAT、F_MIX、F_USR）；③ 一个工业 ASIC 数据布局块，包含两个真实预硅缺陷。 比较方法：在相同的测试集上计算闭合声称度、覆盖率、触碰均匀性（H_touch）和bin数。结果显示：KRP在开源模块上获得 100% 声称度，仅需 19.5/33 个 bin；传统 1D、pairwise 方式几乎无法检测任何缺陷；机械 pullback 在编译器 benchmark 上即使只用 2,753 个 bin 也能保证 100% 声称度，而 30,634 个 bin 的用户空间交叉仅能达到 89%；在工业块上，单个 mode‑only bin 已能保证所有缺陷，pullback 进一步展示了在规模放大时 bin 数增幅极小。 局限性：① 真实缺陷多样性不足，KRP 的效果受训练集覆盖度限制；② 对于非硬件侧（编译器层）缺陷，pullback 可能不完全 sound；③ KRP 需要可管理的配置空间（|𝒞_proj| ≤ 10⁶）；④ 工业案例仅包含模式级缺陷，无法验证对更复杂缺陷的覆盖；⑤ 合成 benchmark 的随机缺陷与实际硬件缺陷类型不完全对应。

---

## 193. Transformal: Towards Semantically Faithful Formal Repository Translation in the Wild

**arXiv ID:** 2612.14408 | [PDF](https://arxiv.org/pdf/2612.14408v1)

**作者:** Hantao Lou `[一作]` (University of California Berkeley), Dawn Song `[通讯]` (University of California Berkeley)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Adversarial Attack` `Text`

本文提出一种基于对抗示例的翻译可信度评估方法，并实现了相应的神经符号搜索框架； 创新点在于用无参考的对抗示例实现跨逻辑的翻译可信度判断，并通过程序分析辅助LLM高效搜索； 采用LLM代理+四阶段程序分析工具（依赖切片、签名匹配、符号执行、双侧回放）来寻找对抗示例； 构建了两个真实来源的基准：297条专家标注的声明对（Coq/Isabelle→Lean）以及1,185条源声明的翻译任务； 与基线（Raw LLM、Round-trip+BEq等）对比，CEFA在GPT-5.6 Sol上准确率达94.9%，相较基线提升约14%，并且其对抗示例反馈可使翻译准确率从80.3%提升至92.5%； 局限在于仍需人工定义跨系统的匹配关系，部分翻译缺陷需结构性改动，且对大型仓库和多目标系统的扩展尚未验证。

---

## 194. Measuring Visitor Attention through Kiosk Interaction Logs

**arXiv ID:** 2612.14695 | [PDF](https://arxiv.org/pdf/2612.14695v1)

**作者:** Mark Bugeja `[一作]` (University of Malta), Dylan Seychell `[通讯]` (University of Malta)

**关键词:** `Artificial Intelligence` `Image` `Tabular`

利用匿名触摸交互日志评估访客在单幅画作前的选定视觉关注和内容参与。 提出一种低成本、隐私友好的非生物识别方法，显示触摸放大记录可作为真实访客关注的代理，并揭示与传统眼动模型的差异。 采用触摸日志、高清图像放大事件，并结合深度学习眼动模型 DeepGaze MSDB 与底层亮度对比基线进行对比分析。 数据来自瓦莱塔圣约翰大教堂两侧显示屏上部署的Caravaggio《圣若翰书写》互动亭，约6.7万次交互、1139个访客会话。 通过相关系数、NSS、AUC等常见视觉注意基准评估，选定注意与亮度对比基线相关性中等（CC=0.46，AUC=0.81），而与DeepGaze相关性弱（CC=0.18，AUC=0.82）。 限制包括仅捕获放大交互的11.3%访客、无法区分多位访客、受屏幕中心化和物理放大几何限制，并缺乏与实际眼动数据的直接验证。

---

## 195. WattDelta: Power-Aware Speedup Prediction for GPU Kernels and Schedules

**arXiv ID:** 2612.14635 | [PDF](https://arxiv.org/pdf/2612.14635v1)

**作者:** Dongliang Huang `[一作]` (Klingai Research), Yiqiao Liao `[通讯]` (Klingai Research)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Time Series`

本文提出一种名为WattDelta的GPU功耗感知预测框架，用锁定时钟下的运行时与板功率曲线代替传统的独立内核时间，预测内核、融合与调度在功率壁垒环境下的实际吞吐与能耗； 创新点在于：1）揭示并量化三种常见误区——慢速锁定时钟内核可在功率壁垒下更快、快速内核在相位锁定时无系统加速以及执行顺序单独影响性能与能耗；2）基于功率曲线提出局部回报定律与全局平衡模型；3）构建闭环仿真器捕捉相位锁定与动态功率反馈；4）实现跨GPU代代际、跨服务器的无硬件依赖预测。 使用的技术包括：锁定时钟微基准、板功率与运行时曲线回归、局部回报定律的解析推导、平衡等价点求解、基于硬件电压/频率曲线的子周期平衡模型、闭环控制器模拟（包含功率限制器、控制周期、低通滤波等）、相位锁定判别与闭环时序映射表（ETM）。 实验数据主要来自两代数据中心GPU（多GPU服务器），使用BF16 Transformer投影、MLP块、FlashAttention、可变长度Packed BF16 Attention等工作负载，采集约133个短窗口组合、1,392个调度、数百个跨服务器跑测。 对比方法包括短时Burst、Iso-Lock、Iso-Wall、Le等基于平均频率的线性模型。WattDelta在内核选择方向准确率92.2–99.3%，短窗口组合预测误差≤0.5%中位数，闭环调度预测误差≤0.4%中位数，能耗与时延均优于基线且揭示相位锁定导致的速度坍塌。 局限性：1）闭环模型需针对特定GPU/驱动校准，难以直接迁移到不同供应商或冷却方案；2）需要对每台服务器进行卡级校准和ETM构建，部署成本高；3）在接近多控制周期倍数时，单卡锁定时长可能出现随机跃迁；4）未涵盖多流自动求导、分布式多节点同步等更复杂场景。

---

## 196. SATO: A Scheduling Harness for Turning SOPs into Single-Worker Work Orders

**arXiv ID:** 2612.14434 | [PDF](https://arxiv.org/pdf/2612.14434v1)

**作者:** Yanfei Zhang `[一作]` (Shanghai Jiao Tong University), Ze-Hua Guo `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Tabular`

通过 SATO harness 将经过人工审阅的 SOP 节点转化为单工人批次专属的工作单，并在一个固态发酵实验室中实现了 11 批次的调度。 创新点在于：① 构建了一个通用 LLM 调度框架，将 LLM 仅用作选择可行班次模式；② 允许在批次中拆分工作（通过“overnight pause”）以降低班次数量；③ 记录并可离线重现模型的选择，保证可复现性。 技术包括：自然语言处理 + LLM（DeepSeek V4 Flash、Qwen3.8-27B）、动态规划枚举可行班次、可视化的甘特图和工作单生成。 数据集为三类 SOP（A、B、C）的 75 个已审计的节点位置，共 241 个节点实例（3 A、1 B、7 C 批次）以及对应的时间估计与可拆分点。 比较方法：将传统的全批次不拆分（reference）与 SATO 的拆分调度进行对比。两方案均保持 37h40min 的实际操作时长，SATO 通过拆分将班次数从 6 减至 5，并在四种城市电价场景下实现了 39.0–39.8% 的时段成本降低。 局限性：仅在单一工作负载与人工估计时间下验证；未测量实际电力负荷变化，故电价节省仅为计价归属而非真正能耗降低；对不同 SOP 组合与批次分布的泛化性待进一步验证。

---

## 197. Out of Nowhere: Geometry-Grounded, Training-Free Insertion of Vulnerable Road Users for Stress-Testing Driving Models

**arXiv ID:** 2612.14180 | [PDF](https://arxiv.org/pdf/2612.14180v1)

**作者:** Nima Sedaghat `[一作]` `[通讯]` (Innovation Center California), Nima Sedaghat (Innovation Center California)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Generation` `Data Synthesis` `Adversarial Attack` `Diffusion model` `Stochastic Differential Equation` `Video` `Image` `Benchmark`

提出一种无训练的基于几何与遮挡约束的视频编辑管线，可将幼童等脆弱路用户以规划轨迹插入真实单目驾驶视频并生成每帧完整标注； 创新点在于：①使用“提示+盒子”方式让预训练视频扩散模型在遮挡区域生成合乎轨迹的可见主体；②通过在潜在空间对遮挡物进行“pinning”，实现从遮挡物后自然显现；③配套公开的OoN‑Bench基准，提供匹配的对照视频和严格的感知/规划评测。 核心技术包括：预训练的latent视频扩散模型 Wan2.1、SDEdit 风格的无训练蒙版融合、SAM2 边缘分割、RT‑DETR 目标检测、以及基于相机标定与行人几何的轨迹规划。 使用了 NVIDIA PhysicalAI AV、ZOD 公开数据集以及内部采集的前视摄像头录像，共计 1164 条插入视频（约 507 条验证窗口）。 与多种文本驱动或盒子条件编辑器对比，提示‑盒子插入在子体可见率、mIoU、PSNR‑out 等指标上明显优于无训练或训练型方法；在 OoN‑Bench 上四款公开驾驶模型的感知率仅为 35–71%（参考 RT‑DETR 为 84%），规划路径在大多数情况下与对照相同，说明大多未能及时反应。 限制包括：插入的儿童缺乏完全的照片真实感，视觉判别者可识别；方法依赖平坦地面、单一前视摄像头；潜在空间剪裁限制了对远距离主体的细节；仅评估开环情景，未包含雨天或多路况等更复杂环境。

---

## 198. QC-optimal reversible circuits for $n \geq 4$ use at most one maximal Toffoli gate

**arXiv ID:** 2612.15372 | [PDF](https://arxiv.org/pdf/2612.15372v1)

**作者:** Krzysztof Podlaski `[一作]` (University of Lodz), Kamil Szczepanik `[通讯]` (University of Lodz)

**关键词:** `Emerging Technologies`

在量子成本最优可逆电路中，证明最大Toffoli门的数量严格受实现函数的奇偶性约束：偶函数无最大门，奇函数恰有一个；并进一步证明在 n≥7 时，最优电路不含控制线数超过四的非最大Toffoli门。 首次给出对所有 n≥4 的完全证明，利用置换奇偶性与两换位乘积成本的分析框架，消除了所有可能的冗余最大门，并将非最大门的控制线数上限推至四；同时提供了基于显式构造与程序验证的完整证明方法。 结合组合论置换分析、量子成本计算、显式电路构造、Dijkstra 最短路径搜索、程序自动验证以及对两换位乘积成本的上界证明。 不使用外部数据集，而是对 n=4、5 的所有可能最大门与换位组合进行完整枚举，并通过程序验证电路实现与成本。 通过与已知最优成本（如 2^n-3）比较，证明所有构造电路的量子成本均低于 2^n+1-6 的阈值；对 n≥6 给出上界，n=4、5 通过完整枚举验证得到最优成本，证明所给电路确实是最优或接近最优。 结果仅适用于无辅助线、只正控制线的 Toffoli/Peres 库，基于量子成本度量；在门计数、T‑计数或混合极性门库下不一定成立，且对非最大门控制线数上限的精确值仍有待进一步研究。

---

## 199. Geometric quality assessment of 3D-printed concrete using structure from motion point clouds

**arXiv ID:** 2612.14292 | [PDF](https://arxiv.org/pdf/2612.14292v1)

**作者:** Honghui Du `[一作]` (University of Minnesota), Yushu Pan `[通讯]` (Columbia University)

**关键词:** `Computer Vision and Pattern Recognition` `Simultaneous Localization and Mapping` `Point Cloud` `Mesh`

开发了一套基于点云的工作流，用来将 3D 打印混凝土的整体形状评估与局部偏差定位相结合，支持对打印件与 CAD 参考模型的几何质量进行多维度比对。 创新点在于将最近点距离、点到局部平面距离、法向角度三种几何量与空间分布图结合，能够同时反映全局平均误差与局部异常，且通过对 CAD 采样密度的敏感性分析揭示了参考模型对评估结果的影响。 采用结构光相机的结构光法（SfM+MVS）生成稠密点云，使用 CloudCompare 的 ICP 对齐，随后利用 SciPy 空间树计算最近邻、点对平面距离和法向角，并绘制空间误差热图。 使用九个 G1 试样的点云（共 858,170 个观测点）与同一 CAD 参考模型（100,016 个点）进行比较，数据来源为之前的论文数据包，包含不同混合组 Q1–Q3 的三份样本。 通过计算均值、95% 分位数和空间分布热图对比不同试样与 CAD 参考，结果显示 Q2 组均值与极值最高，表明其整体偏差最大；同时在 CAD 采样率降低时均值误差显著上升，但点对平面距离变化不大，说明该指标对参考稀疏更稳健。 局限性包括样本量仅为一组几何的九个试样、缺乏独立尺寸测量与缺陷标注、对尺度和对齐的先前处理不确定，且未给出物理容差阈值，导致无法直接转化为强度或可靠性评估。

---

## 200. RoboExam: A Shared-Task Benchmark for Robotic Components and Systems

**arXiv ID:** 2612.15228 | [PDF](https://arxiv.org/pdf/2612.15228v1)

**作者:** Weimin Ouyang `[一作]` (Peking University), Shanghang Zhang `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Image` `Video` `Text` `Multimodality`

本工作提出了RoboExam评测基准与混合代理，用于在统一的桌面操作任务与多种环境条件下对视觉‑语言模型（VLM）、动作条件世界模型（ACWM）和机器人策略进行系统化评估。 创新点在于：①构建共享任务与五种变化条件的跨轨道评测框架；②引入决策重放与预测‑决策‑执行链记录工具，揭示预测信息在机器人控制中的作用；③提供混合代理实现对预测信息的动态使用与反馈。 技术手段包括：使用VLM驱动代码生成与机器人控制、ACWM进行未来视频预测、机器人策略实现直接执行；仿真环境为Isaac Sim，真实部署采用双臂ARX X5；评估指标涵盖任务成功率、子任务分数、视频质量（PSNR/SSIM/M-MSE）、末端执行跟随误差等。 数据集涵盖24个桌面操作任务（17个改自RoboDojo，7个新加），共计2,400条干净训练演示，600条评估案例，分为5种条件（ID、视觉OOD、语义OOD、行为OOD、错误恢复）。 评估通过跨轨道平均与95%置信区间比较，发现VLM在关系选择、前置与状态相关操作上优于策略，策略在堆叠、包装、倒水等任务上优势更显；总体任务成功率约为13%，视觉变化对策略影响最大；混合代理在引入ACWM预测后，任务成功率提升约1.3%，差异无统计显著。 局限性包括：评测仅覆盖桌面仿真与有限真实机器人案例；VLM评估受限于固定的控制接口；末端执行误差指标无法完全覆盖所有物体交互；决策重放与预测分析仅针对单一混合代理进行，未覆盖更广泛系统。

---

## 201. Large Language Models Can Edit Robot Policies in Weight Space

**arXiv ID:** 2612.14417 | [PDF](https://arxiv.org/pdf/2612.14417v1)

**作者:** Sungmin Cho `[一作]` (Pohang University of Science and Technology), Soohee Han `[通讯]` (Pohang University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Large Language Model` `Time Series` `Sequential`

提出了 EDIT 框架，利用大语言模型直接在推理时编辑已部署的机器人控制策略权重，实现无需梯度回传的即时适应，能够在硬件故障或新行为需求下恢复或改进机器人运动。 创新点在于将大语言模型作为权重空间编辑器嵌入双系统架构，利用闭环交互数据推理并修改控制策略权重，实现快速、无训练的故障恢复和未训练行为生成，且在仿真中显著优于传统搜索和梯度微调。 采用 Opus 5.5（或 GPT‑6 Astra）等通用大语言模型进行权重空间编程；使用 MuJoCo v5 中的四种机器人（HalfCheetah、Hopper、Walker2d、Ant）和 SAC/PPO 训练的两层 MLP 控制器；与 ARS、CR‑FM‑NES、在线微调等基线进行对比。 实验数据来自 Gymnasium MuJoCo v5 提供的四个仿真环境，收集的机器人状态–动作–奖励轨迹作为编辑依据；未使用公开数据集，所有数据均为自生成的仿真记录。 通过恢复成功率、恢复时间和累计奖励等指标与 ARS、CR‑FM‑NES、梯度微调等方法比较；在 32 个故障案例中 EDIT 成功恢复 30/32，平均恢复时间 36 秒，恢复成功率和速度均远超基线；在新行为生成中成功率为 10/16，同样显著优于基线。 局限性包括仅在仿真两层 MLP 控制器上验证；未对大规模视觉‑运动策略或真实机器人进行测试；对状态估计和传感器测量的依赖；在传感器丢失或机器人动力学大幅改变时梯度微调更具优势；LLM 推理延迟和计算开销仍需进一步优化。

---

## 202. Multi-LoRA Training: Synchronization Is All Devices Don't Need

**arXiv ID:** 2612.15016 | [PDF](https://arxiv.org/pdf/2612.15016v1)

**作者:** Nemo Lv `[一作]` (Mind Lab), Pony Ma `[通讯]` (Mind Lab)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential`

本文提出了一种异步多-LoRA训练系统，能够在共享冻结基础模型上并行训练多个LoRA适配器，无需跨GPU同步。 创新点在于将冻结基础模型分片并通过一次性读取、GPU独立梯度缓冲、CPU异步优化以及在线长度优先调度+尾部抢占相结合，彻底消除了同步收敛所需的通信与阻塞。 核心技术包括一侧读取（one‑sided）共享GPU内存访问、GPU本地适配器缓存、GPU梯度即时 offload、CPU后台 AdamW 更新、基于序列长度的 LPT 调度与队列限宽的尾部抢占。 实验使用大规模中文和英文语言模型（如 LLaMA、BERT 等）以及多样化的训练数据集（SFT 文本、摘要、对话等），涵盖 16K–128K token 的长序列。 在 4–8 GPU 集群上与同步 FSDP2、ODC、LoRAFusion 等基线对比，单会话吞吐率可达 1.06× FSDP2，多会话场景下最大提升 5.58×，GPU 利用率保持 98% 以上，且相较于静态 GPU 绑定提升 1.63×。 局限性包括尚未验证跨机器多机扩展、调度仅基于序列长度而未动态跟踪优化步边界，以及对极端极短或极长序列的鲁棒性待进一步评估。

---

## 203. DAGR-WAM: Delayed Action-Gradient Release for World Action Models

**arXiv ID:** 2612.14879 | [PDF](https://arxiv.org/pdf/2612.14879v1)

**作者:** Enrique Sanchez `[一作]` (Samsung AI Center - Cambridge), Georgios Tzimiropoulos `[通讯]` (Samsung AI Center - Cambridge)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `World Model` `Image`

本文提出了Delayed Action‑Gradient Release（DAGR）训练策略，先让视觉后端在未受动作梯度影响的阶段自适应环境，然后再让动作损失梯度更新后端参数，显著提升World Action Models的性能。 创新点在于通过在前期训练阶段暂时阻断动作梯度进入视觉后端，实现对后端特征的独立适应，解决传统训练中动作梯度早期主导导致的性能下降问题。 主要技术包括停梯度（stop‑gradient）手段、基于图像编辑的后端（如Flux.2）、Mixture of Transformers架构以及流匹配（flow matching）损失。 使用的数据集包括LIBERO、LIBERO‑Plus以及RoboTwin 2.0，用于零样本评估和多任务仿真实验。 与FastWAM、ImageWAM、InternW0‑Δ、UniWAM等方法对比，DAGR使ImageWAM在LIBERO‑Plus零样本上从81.8%提升至87.8%，在RoboTwin 2.0上保持稳定性能，优于多数无额外预训练的模型。 局限性包括：对超参数k的选择仍需经验调优；在某些轴（如Language）提升有限；整体仍落后于使用大规模机器人预训练的数据驱动方法。

---

## 204. Conceptual Design and Mathematical Modelling of a Novel 2-DOF Electromagnetic Actuator with Linear I/O Relationship

**arXiv ID:** 2612.14654 | [PDF](https://arxiv.org/pdf/2612.14654v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics`

---

## 205. RoboMemo: Semantic-Guided Online Memory for Long-Horizon Vision-Language-Action Policies

**arXiv ID:** 2612.14388 | [PDF](https://arxiv.org/pdf/2612.14388v1)

**作者:** Shulin Tian `[一作]` (S-Lab, Nanyang Technological University), Ziwei Liu `[通讯]` (S-Lab, Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Multimodality` `Benchmark`

开发了一种语义引导的在线记忆框架，将 VLA 策略与记忆维护和利用相结合，以提升长期任务的成功率。 创新点在于引入轻量级 Status Head 通过计划动作预测记忆写入时机，结合执行控制器收集证据窗口，再用冻结的大型语言模型写入语义记忆、子目标与关键帧，显著解决了非马尔可夫长周期任务中的记忆维护与利用挑战。 采用视觉语言动作（VLA）策略、冻结大型语言模型（如 GPT‑6 Astra、Gemini）作为写入器、轻量级 MLP+注意力的 Status Head、在线证据收集与写入调度、子目标与关键帧输出等技术。 主要使用 RoboMME 16 任务进行训练和测试，并在 RMBench、RoboMemArena 以及四个真实机器人任务上进行进一步验证。 与多种基线（π_0.5、MemER、T^2Mem、SAM2Act+ 等）在 RoboMME 上平均成功率达到 60.13%，超过最高基线 56.83%；在 RMBench 达 76.2%；在 RoboMemArena 获得 43.5% TSR、61.8% CSR；实测真实机器人平均成功率为 42.5%。 局限性包括依赖冻结的大型语言模型导致推理延迟，写入频率受 Status Head 预测准确性的限制；在极短窗口或高噪声场景下可能漏检写入机会；当前主要关注语义级记忆，对低级感知细节的记忆支持尚不充分。

---

## 206. TACT: Tactile Adaptive Control by Tuning Generative Noise for Dexterous Hands

**arXiv ID:** 2612.14276 | [PDF](https://arxiv.org/pdf/2612.14276v1)

**作者:** Jingliang Li `[一作]` (Sharpa Robotics), Jianfei Yang `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Flow-based Model` `Time Series`

本文提出了一种通过调节流匹配策略初始噪声来实现触觉自适应抓握的方法——Tactile Adaptive Control by Tuning noise for dexterous hands（TAC‑Flow），可在不改变网络结构或输入的情况下根据触觉反馈实时调整握持力度。 创新点在于将噪声空间中的一个固定方向与握持力度对应（force‑indexed noise），并在执行时用触觉闭环调优该噪声；通过实时块插值（real‑time chunk interpolation）将每一步调节快速反映到手指动作中，从而实现自适应抓握。 技术细节包括：条件流匹配（flow‑matching）网络、按力量化排名分配噪声、触觉噪声调优（tactile noise tuning）、力学模型估计所需抓握力以及实时块插值来降低推理延迟。 实验使用了在 Isaac Lab 中的箱子抓取任务（共四个隐藏属性任务）以及真实的 Allegro 7‑DoF 手在杯子装载与搬运的实验；演示数据来自脚本生成的示例抓取，不包含真实触觉反应。 与标准流匹配、加入力条件、加入触觉输入等基线进行对比，结果显示在模拟任务中成功率提升约10–20个百分点，在真实机器人上尤其在负载变化任务中提升30–40个百分点；在引入200 ms推理延迟的情况下，TAC‑Flow仍保持较高成功率。 局限性包括：依赖预先选定的力轴和噪声分配，训练时对力标记的量化假设；在极端负载或高度不确定物体时可能出现抓握失稳；以及目前仅在已知抓握模式下有效，无法跨抓握模式自适应。

---

## 207. Scalable Rollout Generation for Generative Driving Simulators

**arXiv ID:** 2612.13933 | [PDF](https://arxiv.org/pdf/2612.13933v1)

**作者:** Shashanka Venkataramanan `[一作]` (Qualcomm AI Research), Amirhossein Habibian `[通讯]` (Qualcomm AI Research)

**关键词:** `Robotics` `Autonomous Driving` `Computational Efficiency` `Gaussian Splatting` `Reinforcement Learning` `Vision Language Model` `Video` `Time Series`

提出并实现了一种 Speculative Rendering 框架，用于在生成式仿真环境中并行预渲染未来观测，从而打破仿真器与规划器之间的顺序依赖，显著加速自主驾驶策略的后期训练。 创新点在于：①使用轻量级草稿模型预测规划器的未来状态，并提前渲染对应的观测；②引入基于运动学的验真器，在满足误差阈值时直接复用已渲染的观测；③将语义解码中的 speculative decoding 思想迁移到仿真渲染，形成完整的 draft‑verify 流程。 核心技术包括：WorldEngine（基于 3D Gaussian Splatting 的生成式仿真器）、IDM 动态模型、AutoVLA（基于 Qwen2.5‑VL‑3B‑Instruct 的 VLA 策略）、Speculative Rendering 的草稿与验真机制（KERV）、GRPO 后训练算法以及 H100 GPU 的并行计算。 使用 NAVSIM‑v1 场景，构建多遍 Gaussian‑Splatting 重建；共 1087 个场景（包含失效与正常案例），每个场景生成 16 条闭环候选轨迹（每条 20 帧/12 秒）。 与标准顺序渲染和匹配成本的替代方案对比：SpecRender 将平均仿真步时延从 364 ms 降至 138 ms，整体生成成本从 840 H100 GPU‑小时降至 488 小时（42% 降幅）；后训练 PDMS 从 58.67 提升至 71.33（+12.66%），与标准渲染的差距仅 0.8%，轨迹与奖励分布几乎保持一致。 局限性包括：①对长时程或剧烈重规划的预测精度下降，导致验真失效并降低加速效果；②验真基于状态误差而非像素，可能在视角接近或远距离对象时产生细微视觉差异；③缺乏自适应的深度与优先级策略，未能针对不同场景动态调整预渲染深度。未来可通过更稳定的长时程预测、像素级验真或自适应 speculation 进一步提升性能。

---

## 208. Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated

**arXiv ID:** 2612.14433 | [PDF](https://arxiv.org/pdf/2612.14433v1)

**作者:** Gongce Cao `[一作]` (Gaoling School of AI, Renmin University of China), Yi Zeng `[通讯]` (Gaoling School of AI, Renmin University of China)

**关键词:** `Machine Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

审计未学习（unlearning）基准，发现评估大小对忘记判定的影响，并提出将证明负担转移到忘记声明的等价性测试规则； 指出"未发现差异即认为已忘记"的假设导致评估偏差，提出包含距离阈值、作者级别上界、作者范围与名称检查的多维判定规则，并公开实现； 使用Kolmogorov–Smirnov等价性检验、作者级别距离上界估计、作者范围对比、作者名称检测，以及对不同基准与模型的实验对比； TOFU、FIUBench、MUSE、WMDP等未学习基准中的拟人作者问答数据集，OpenUnlearning公开检查点，162个控制模型（包含未学习、全学、部分学习的模型）； 对比不同规模评估（2、10、20作者）下的通过率，发现原TOFU基准在小规模评估下误报率高，改规则将通过率从74降至最多3；在FIUBench、MUSE、WMDP中均未发现模型满足改规则；表明原基准高误报、评估对模型公平性不敏感； 规则对边界与作者范围设定敏感，无法直接应用于真实个人数据的忘记判定；仅评估输出文本，无法覆盖内部表示或隐私泄露；对不同模型规模与训练设置的鲁棒性仍待进一步验证。

---

## 209. User Signals Transfer Across Platforms: A Cross-Platform Study of Reposting Prediction on Bluesky and X

**arXiv ID:** 2612.14227 | [PDF](https://arxiv.org/pdf/2612.14227v1)

**作者:** Ziming Xu `[一作]` (University College London), Ingemar J. Cox `[通讯]` (University College London)

**关键词:** `Social and Information Networks` `Recommendation System` `Domain Adaptation` `Tabular` `Text`

研究跨平台（Bluesky与X）个人级转发预测能否直接迁移 发现用户特征在跨平台迁移中比内容特征更具可转移性，并证明少量目标平台数据可提升性能 使用XGBoost梯度提升决策树，对67条信息特征与182条用户特征（包含资料、历史行为与历史内容）进行建模 采用Bluesky公开数据集与X（原Twitter）API采集的三大主题标签（#Brexit、#Climatechange、#Covid）下的帖子与转发记录，约13.8k/12.4k条帖子，7.6k/8.1k转发事件 设计三类实验：单平台内预测、跨平台无目标数据预测、混合平台预测（逐步加入目标平台样本）。在混合标签、单标签与未见标签评估中，跨平台使用用户特征的F1平均约0.55–0.63，远高于仅内容特征（<0.2），与单平台对比下降约20-30%；加入10%目标平台数据即可将F1提升至接近单平台水平，随比例增大收益递减 局限包括仅评估两大平台与三主题标签，缺乏对其他社交网络或多模态特征的验证；模型仅为XGBoost，未探索深度学习或跨域对齐方法；转发时间戳估计可能导致负样本选择偏差

---

## 210. geomech: Symbolic Dynamics and Control on Configuration Manifolds

**arXiv ID:** 2612.14156 | [PDF](https://arxiv.org/pdf/2612.14156v1)

**作者:** Prasanth Kotaru `[一作]` (University of California Berkeley), Koushil Sreenath `[通讯]` (University of California Berkeley)

**关键词:** `Symbolic Computation` `Optimization` `Robotic Intelligence` `Ordinary Differential Equation` `Physics Related`

开发了一个名为Geomech的Python库，能够对以球面、欧氏空间、圆周以及SO(3)为构成的配置空间中的多体系统，使用拉格朗日-达姆贝特原理进行符号化、坐标自由的运动方程推导，并自动生成线性化、数值仿真代码以及LQR控制器； 创新点在于：①实现对S²上的角速度全变分（含法向分量），保证对任意写成ω的拉格朗日有效；②将圆周S¹表示为单位向量，消除角度坐标；③支持符号数量的身体（如链、协同无人机队），一次性推导i-th体的方程；④基于变分的线性化在流形上完成；⑤采用可追踪的命名rewrite规则和无状态表达式树，结合自动差分验证与fuzzer测试，保证推导无误； 使用的技术包括：拉格朗日-达姆贝特原理、变分法、Lie群变换（S²、SO(3)）、符号表达式树与rewrite规则、自动微分（CasADi）、Runge–Kutta–Munthe–Kaas积分器、LQR控制设计与仿真、以及与SymPy、Drake等库的对比评测； 该工作不依赖传统数据集，而是构建了包含38个不同机械系统（如球摆、刚体摆、链、无人机悬挂载荷、三维人形、手、六关节臂等）和5个符号体数模型的系统库，用于演示与验证； 与现有工具（Bittner & Sreenath的Scala库、SymPy mechanics、Drake、Pinocchio等）的比较显示：Geomech在推导时间上均快于SymPy，输出为坐标自由、完整的方程和线性化，且能生成可直接用于CasADi的代码；在同一套模型上，Geomech的线性化与数值雅可比误差均在10⁻⁶以内； 局限性包括：仅支持S¹、S²、SO(3)和R³的乘积，无法处理一般Lie群、滚动约束、闭链、接触与冲击、时间变参数在线性化中的处理；对非齐次约束需手动消除；符号体数模型仅支持单一n且不支持在实例化前的线性化；整体表达式简化未必最优；

---

## 211. Objective vs. Subjective Content Understanding: Quantifying the Gap Between World Knowledge in Foundation Models And User Behavior For Short-Video Engagement Forecast

**arXiv ID:** 2612.14174 | [PDF](https://arxiv.org/pdf/2612.14174v1)

**作者:** Hao Yu `[一作]` (Meta), Fei Sha `[通讯]` (Meta)

**关键词:** `Information Retrieval` `Recommendation System` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Time Series` `Multimodality`

本文通过两类预测任务（生命周期参与率与参与强度轨迹）比较了“客观内容理解”（冻结多模态模型嵌入）与“主观内容理解”（基于交互数据微调得到的嵌入）的效果，并定量衡量两者的性能差距。 创新点在于：①系统性量化客观与主观知识在短视频推荐中的作用差距；②发现客观嵌入相当于最多1小时观众交互数据的价值；③提供了对“冷启动”与时间演变的细粒度误差分析，揭示了策略分布对主观知识的重要性。 技术手段包括：多模态基础模型（Qwen3‑VL、Embed‑RL）的冻结嵌入、线性回归头与任务适配头、LoRA端到端微调；对交互强度轨迹使用时间序列回归；统计评估采用 R²、Spearman ρ、MSE、RMSE 等指标；误差分解与置信区间计算。 使用的数据集：①私有短视频平台数据（包含观看时长、点赞、分享等指标），用于生命周期参与率与轨迹预测；②公开 SnapUGC 基准数据集，用于参与持续率预测；③对比实验中还使用了随机分配与真实分发策略两组样本。 比较方法：在同一任务上分别训练冻结嵌入+线性/适配头、LoRA 微调模型；对每个模型报告 R²、Spearman/ Pearson ρ、RMSE 等指标。结果表明，主观微调模型在所有指标上均优于冻结模型，且冻结模型的优势在接近“冷启动”阶段显著，随着观众交互时间的增长，差距迅速缩小。 局限性：①实验仅覆盖两类预测任务，尚未验证在更广泛内容类型或多目标预测中的泛化；②对客观模型缺乏深层理论解释，只给出经验性对比；③使用的基础模型规模仍有限，未来更大模型可能缩小差距；④缺乏对平台分发策略细节的完整可解释性。

---

## 212. VisualDecision: Stability of Visual Decision Models

**arXiv ID:** 2612.14465 | [PDF](https://arxiv.org/pdf/2612.14465v1)

**作者:** Jingqi Tian `[一作]`, Hongbo Jin `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Image` `Text` `Benchmark`

构建了 VisualDecision 基准，使用问题特定的证据保留编辑和多次调用，对视觉决策模型在不同图像呈现下的选择稳定性进行评估。 创新点在于将不一致拆分为重复变异与视觉偏移三项，并通过有限重复校正实现对视觉变化的无偏测量，从而揭示准确率掩盖的正确性转化。 采用了 17 种图像变换操作、三次模型调用、无偏估计与有限重复校正的统计方法，并配合三位独立评审进行人工验证。 使用了来自七个来源、覆盖六个视觉域的 386 道有限选择问题（包括 GQA、TextVQA、DocVQA、ChartQA、PlotQA、AI2D、Geometry3K），生成 5561 个视觉变体。 对 13 个部署（本地/托管）进行比较，测算准确率、重复变异、视觉偏移及正确性更替；发现准确率掩盖约 5% 的正确性转化，视觉偏移即使在重复一致时也存在，视觉探测可提升错误排序但仅在少数模型表现显著。 局限性包括有限调用次数、覆盖率不足、人工审核的主观性、未对多重比较进行校正，以及在所有部署下视觉偏移与重复变异的绝对分离尚未得到保证。

---

## 213. SLA-TriMix: A RoboSynChallenge Technical Report

**arXiv ID:** 2612.14281 | [PDF](https://arxiv.org/pdf/2612.14281v1)

**作者:** Yinuo Ge `[一作]` (South China University of Technology), Huiping Zhuang `[通讯]` (South China University of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Data Synthesis` `Vision-Language-Action Model` `Video` `Multimodality`

提出了 SLA‑TriMix 管线，将真实演示引导的合成数据生成与三阶段训练相结合，实现双手协作任务。 创新点在于通过 565 条真实演示对仿真进行控制、视觉与行为对齐，并采用空间覆盖平衡采样与域随机化生成 9000 条合成轨迹，再用 TriMix 三阶段训练融合合成与真实数据。 使用的技术包括逆运动学、TOPP‑RA 轨迹生成、OmniVGGT 视觉特征对齐、π₀.₅ 视觉‑语言‑动作（VLA）模型、状态 dropout、分阶段训练以及 receding‑horizon 控制。 使用的数据集为 565 条筛选后的真实机器人演示、9,000 条合成轨迹（10 个任务各 900 条），以及 RoboTwin 与 EmbodiedSmith 的随机化 distractor 资产。 在 RoboSynChallenge 真实世界决赛 200 次试验中完成 106 次，成功率 53%，排名第三，单任务成功率从 0% 到 100% 不等。 主要限制包括合成与真实之间的差距导致目标可观测性不足、物体保持与恢复困难、终端完成判定不可靠，缺乏有效的执行监控与恢复机制。

---

## 214. Investigating the Impact of Robot Degree of Redundancy on Learning from Demonstration

**arXiv ID:** 2612.14345 | [PDF](https://arxiv.org/pdf/2612.14345v1)

**作者:** Muhammad Bilal `[一作]` (University of Melbourne), Wafa Johal `[通讯]` (University of Melbourne)

**关键词:** `Robotics` `Robotic Intelligence` `Time Series` `Sequential` `Tabular`

研究了机器人冗余度对从示范学习中的kinesthetic teaching影响，进行用户实验比较高低DoR对演示时间、工作量、失败率及机器人执行性能的影响。 首次系统评估冗余度对人机交互和学习质量的双向影响，并通过运动捕捉获取手部接触细节提供新数据视角，显示高冗余可降低用户负荷、提升演示质量及机器人成功率。 使用7-DoF Panda机械臂、OptiTrack运动捕捉、NASA‑TLX工作量评估、TP‑GMM学习模型、动态时间规整及线性/累积分布混合模型进行统计分析。 使用24名大学生在两种条件下完成的按钮按压和块插入任务的kinesthetic demonstration数据集（共247/241次演示），已公开在补充材料中。 通过对比高低DoR条件下的演示时间、失败次数、手部交互频率以及TP‑GMM任务完成率，发现高冗余条件演示更短、失败率更低，机器人成功率提升约10‑20%。 样本仅为大学生、性别偏少，仅测试单一7‑DoF Panda机械臂且仅一次冗余级别，无法推广至不同形态或更高冗余程度的机器人，也未涉及工业或老年护理等实际用户群体验证。

---

## 215. $\text{TSA}^2$: Trustworthy Speech AI for Traffic Stop Analysis

**arXiv ID:** 2612.14149 | [PDF](https://arxiv.org/pdf/2612.14149v1)

**作者:** Shih-Heng Wang `[一作]` (University of Southern California), Shrikanth Narayanan `[通讯]` (University of Southern California)

**关键词:** `Sound` `Recognition` `Classification` `Transformer` `Large Language Model` `Chain-of-Thought` `Supervised Fine-Tuning` `Audio` `Text`

本研究构建了一套完整的语音分析管道，对洛杉矶警察局一千多条车速检查BWC视频进行标注与自动化分析，评估其在交通拦截事件识别上的性能。 创新点在于①对真实BWC录音进行大规模、结构化的多阶段标注并形成公开可复现的流程；②提出了前景/背景说话人分离、ASR、LLM事件识别的级联管道，并系统分析上游错误对下游事件识别的影响；③在全自动化设定下，事件识别性能与人工标注相当，证明语音信息在事件推断中具有足够的保真度。 使用了前景/背景说话人分离模型（Whisper/ WavLM + LoRA）、端到端ASR（Whisper、Qwen3‑ASR、WavLM‑CTC）以及多种大语言模型（Qwen3‑27B、Qwen3‑14B、Gemma‑4‑12B‑it）进行事件推断，并结合“思考模式”与“非思考模式”。 数据集为洛杉矶警察局（LAPD）车速检查BWC录音1,005条（训练/验证/测试分别为675/143/187条，约150/20/56小时），包含说话人标签、时间戳、转录文本以及5类关键事件标注。 通过对比人类标注、oracle‑ASR、全自动FG/BG‑ASR三种输入条件，评估单元（说话人分离、ASR）和整体管道（事件识别）的性能。结果显示：Whisper‑large‑v3在说话人分离与ASR上的最佳WER分别为~24.8%；在事件识别上，Qwen3‑27B在全自动设置下宏观F1达0.749，几乎与人工输入相当，远超始终为“是”基线0.634。 局限性包括：①数据隐私限制无法公开原始音频或使用外部LLM；②只能处理前景（摄像头佩戴警员）说话，背景说话人识别与转录难度高；③缺乏视觉信息，导致对如“被手铐”这类主要通过动作表达的事件识别受限；④对说话人分离错误率仍高，影响整体准确性，需进一步提升。

---

## 216. One Point of View: Evaluative Homogenization of Pictorial Space in Vision-Language Models

**arXiv ID:** 2612.15029 | [PDF](https://arxiv.org/pdf/2612.15029v1)

**作者:** Qianpu Chen `[一作]` (Leiden University), Derya Soydaner `[通讯]` (Leiden University)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Multimodality` `Benchmark`

本文通过构建 PictoSpace 数据集，系统评估多款视觉‑语言模型在判断画作空间准确性时的文化与表现偏见，揭示了“评估同质化”现象。 创新点在于①将投影方式与文化传统分离的诊断数据集；②设计渲染干预与提示干预的对照实验；③发现 VLM 对线性透视和逼真渲染的普遍偏好，而非单纯的西方优越感。 主要技术包括基于 VLM 的问答式对比评估、图像渲染抑制（灰度、边缘提取）、统计分析（Bootstrap、GEE）以及关键字匹配的解释分析。 使用了 308 张来自 Cleveland、Chicago、Met 等公开博物馆和 Wikimedia Commons 的艺术作品，涵盖 East Asian、Western 及其他传统，并按投影系统（线性 vs 非线性）标注。 对比方法是将作品按主题、边缘密度等控制条件成对呈现，分别在原图、灰度图和线稿上让 9 款 VLM 做出空间准确性、技巧、传统目标三种评估；结果显示原图西方作品优先 85%‑94%，移除渲染后可逆或显著下降，而提示干预几乎无效。 局限性包括数据集规模有限、仅覆盖东亚与西方传统、对投影系统的标注可能存在争议，以及实验仅检视现有 VLM 版本，未揭示偏差根源机制。

---

## 217. CIRCA: Learning Scene-Grounded Motion Agents for Long-Horizon Human-Object-Scene Interaction

**arXiv ID:** 2612.14932 | [PDF](https://arxiv.org/pdf/2612.14932v1)

**作者:** Zipeng Li `[一作]` (University of Hong Kong), Wenjia Wang `[通讯]` (University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Reinforcement Learning` `Vision-Language-Action Model` `Agentic AI` `Image` `Video` `Multimodality`

暂无论文内容，无法描述具体工作。 暂无论文内容，无法指出创新点。 暂无论文内容，无法说明所用技术。 暂无论文内容，无法说明所用数据集。 暂无论文内容，无法说明比较方法与性能。 暂无论文内容，无法说明限制。

---

## 218. Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups

**arXiv ID:** 2612.15369 | [PDF](https://arxiv.org/pdf/2612.15369v1)

**作者:** Di Zhu `[一作]` (Stevens Institute of Technology), Lei Nico Zheng `[通讯]` (University of Massachusetts Boston)

**关键词:** `Computation and Language` `Federated Learning` `Transformer` `Large Language Model` `Agentic AI` `Text`

研究了递归集体智能（RCI）在四个4B Qwen 模型上解决隐藏特征（hidden‑profile）任务的效果，测量共享与推理两大因素，并通过“冗余拨盘”评估训练收益。 创新点在于：① 用精确的两因子分解（共享与推理）量化 RCI 的提升机制；② 证明共享提升后推理不再改进，导致性能上限；③ 引入冗余拨盘验证“一代 RCI 等价两份事实复制”的定量关系。 技术手段包括：低秩适配（LoRA）微调单卡 GPU，vLLM 推理框架，基于协议检查的第一轮数据筛选，和基于统计的准确度拆分公式。 使用数据集：HiddenBench（65道隐藏特征判断题）作为评测集，SplitBench 生成器产生 197 条训练任务（其中 78 条隐藏特征），以及 31 条 held‑out SplitBench 任务做泛化检验。 比较方法：与未训练组、单个全信息代理、Inference‑time 工具和 stale‑output 控制对比；结果显示：单代训练即可将准确率从 0.21 提升到 0.80，进一步代数共享提高到 0.86-0.87，但推理上限约 0.92；与单一全信息代理相比差距 0.05，等价两份事实复制的冗余拨盘验证。 局限性：① 推理能力未得到提升，仍受基模型推理阈值限制；② 只在隐藏特征任务上验证，未知对更一般任务的迁移；③ 需要协议检查筛选，缺乏对不愿透露信息场景的安全机制；④ 只在 4B 规模上验证，未证明可扩展至更大模型。

---

## 219. Learning-Free Attribute Hypergraphs for Relational Retrieval

**arXiv ID:** 2612.15128 | [PDF](https://arxiv.org/pdf/2612.15128v1)

**作者:** Tsuyoshi Yamashita `[一作]` (Keio University), Kunitake Kaneko `[通讯]` (Keio University)

**关键词:** `Information Retrieval` `Retrieval` `Graph`

构建无学习的属性超图，对项（如专利、书籍、地点、论文）进行超边连接，并使用随机游走、一次性转移和 BM25 等简单评分函数进行检索。 提出一种完全无训练、可直接迁移到不同领域的检索框架；通过超边权重调节和频率剪枝等技巧，在不需要监督标签的前提下即可达到或超过现有 GNN 模型的性能。 使用随机游走加重启（weighted random walk with restart）、一次性转移（exact one-step transition）和 BM25；同时利用超图构建、频率剪枝、边大小和节点度的指数权重、交叉验证调参等技术。 四个数据集：日文专利（164,075 项）、Goodbooks 图书（10,000 本）、Gowalla 位置（40,981 个地点）以及 PubMed 论文（19,717 篇）。 与 LightGCN、GraphSAGE 等 GNN 基线在 Recall@K 上对比。结果显示：在专利检索中加上申请人、律师和 IPC 超边后，学习‑free 方法在 Recall@100 上与监督 GNN 近乎一致；在 Goodbooks 上一次性转移得分比 LightGCN 提升 4.5 分；在 Gowalla 上一次性转移或 BM25 与 LightGCN 相当；在 PubMed 冷启动场景中，GraphSAGE 领先 7.2 分，温启动后差距缩小到 4.7 分。 当查询仅通过较粗糙的属性（如词汇）与相关项相连、缺乏足够的关系结构时，学习‑free 超图方法表现不佳；冷启动、词汇共享度高、内容相似度主导的场景更适合使用学习型 GNN。

---

## 220. Superlinear Strong Epsilon-Nets for Three-Dimensional Euclidean Balls and Axis-Parallel Ellipses

**arXiv ID:** 2612.15139 | [PDF](https://arxiv.org/pdf/2612.15139v1)

**作者:** Xu Cao `[一作]` (Astrmira Tech), Wenrui Zhao `[通讯]` (Shandong University)

**关键词:** `Computational Geometry`

本文研究了在球、椭圆以及轴平行椭圆等几何范围族上强 ε-网与弱 ε-网的构造与极限，给出了多维空间中最优常数及其构造。 创新点在于证明了 4 维多面体的常数 8 是最优的，同时对轴平行椭圆族给出了近似 1/72 的下界，并提出了新的网格与代理球技术。 主要技术包括双计数、线性无关性、矩阵秩分析、正多面体和时刻曲线构造、微网格覆盖、以及基于多尺度马特斯的解析证明。 使用的实验数据集为人工构造的整数点集如 P_{19,4}, P_{28,5}, P_{25,6}、时刻曲线点 V_n 以及单位球面上的向量，均为精确坐标。 与已知的弱/强 ε-网上界比较，本文取得了更紧的常数上界（如 8, 1/72），且算法实现为确定性、可计算复杂度可控，实际性能在中等规模点集上表现良好。 局限性包括结果主要针对特殊几何形状、构造与证明高度依赖整数/对称结构；算法在大规模数据时的复杂度较高，且部分下界仍为渐进性质。

---

## 221. Message Passing GNN for Graph Based Wireless Communication Models

**arXiv ID:** 2612.14726 | [PDF](https://arxiv.org/pdf/2612.14726v1)

**作者:** Arthur Michon `[一作]` (University of Toulouse), Antonio Maria Cipriano `[通讯]` (THALES SIX GTS)

**关键词:** `Information Theory` `Optimization` `Graph Neural Network` `Graph`

提出了两种基于图神经网络的符号检测方案：一种直接在信道矩阵的因子图上实现的FGNN，另一种在H^T H构建的消息传递GNN（GEPnet），并在ISI与MU‑MIMO场景下进行性能评估。 创新点在于将GNN与因子图结构紧密耦合，利用边特征与节点特征编码CSI与迭代检测信息，设计可在多种通信场景下统一使用的GNN模块，并系统分析FGNN对图结构的敏感性。 使用了消息传递图神经网络（GRU+MLP层）、注意力聚合、VEP/MMSE等迭代检测器、基于CSI的节点/边属性注入、Adam优化以及BCE损失函数。 实验数据来自仿真生成的QPSK/16‑QAM信号，Rayleigh 4×4及16×16 MU‑MIMO信道，Proakis C 64符号的ISI信道，全部采用理想CSI与AWGN。 与传统MMSE、VEP、AMP等非学习型检测器以及GEPnet‑MMSE/VEP组合进行BER对比；结果表明FGNN在全连图下表现不佳，且受限于收敛；在ISI信道中可实现无先验检测的符号估计；GEPnet在4×4 QPSK下与VEP相当，16×16 16‑QAM时优于VEP。 局限性包括FGNN在全连图（如MU‑MIMO）上的收敛与性能不足；GEPnet对先验检测的依赖；训练需大量随机仿真，泛化能力有限；网络结构复杂导致计算成本高。

---

## 222. GEM: Revisiting GPU-Accelerated Edge-Centric Subgraph Matching on Large Graphs

**arXiv ID:** 2612.14916 | [PDF](https://arxiv.org/pdf/2612.14916v1)

**作者:** Chengxiu Zheng `[一作]` (Northeastern University), Ge Yu `[通讯]` (Northeastern University)

**关键词:** `Databases` `Graph` `Benchmark`

GEM 是一种基于 GPU 的边中心子图匹配框架，针对查询图规模小的实际情况，采用 mask‑based 输出材料化、label‑aware 注入性检查等技术，并支持内存内与超内存两种执行模式。 创新点：① 在小查询图假设下重新评估 BFS 方法，证明内存不再是瓶颈；② 通过单 pass bitmap 方案消除传统两步计数+写入的冗余访问；③ 利用标签信息跳过注入性检查，显著降低扫描开销；④ 采用 k‑degeneracy 排序与精细的边优先级策略，实现对峰值内存的主动剪枝；⑤ 构建紧凑的候选边索引，使得超内存模式下仅需搬运索引而非完整图。 核心技术：边中心 BFS+Trie 结构、bitmap 材料化与前缀和计数、CUDA 原子避免、标签-度过滤、邻域标签频率(NLF)过滤、k‑degeneracy 排序、候选边索引压缩、CUDA 内存池和一次性主机‑GPU 传输。 实验数据集包括：Amazon、DBLP、GitHub、Gowalla、Patents、LiveJournal、YouTube（真实图）；synthetic LDBC datagen‑9_0‑fb、Wikidata（大图）。查询图为 3–6 顶点的随机子图和来自 WDQL 的真实查询。 与 GPU 基线（T‑DFS、GSI、cuTS、EGSM）以及超内存基线（PBE、VSGM）比较，GEM 在内存内模式下可获得最高 16.9× 的加速，超内存模式下最高 29.11×；在不同标签集合、查询规模以及大图场景下均保持显著优势。 局限性：专为小型、标签可保留的查询设计，面对 6+ 顶点或高密度无标签查询时可能因内存或候选边指数过大而失败；超内存模式依赖候选边索引大小，若 ρ_GQ 接近 1 则优势消失；未在极大无标签图或极度稠密查询上做过验证。

---

## 223. Beyond Vertex Interpolation: Mesh-Coupled Residual Appearance for Novel View Synthesis

**arXiv ID:** 2612.14535 | [PDF](https://arxiv.org/pdf/2612.14535v1)

**作者:** Jiaxiang Pan `[一作]` (Shanghai University), Xiaomao Li `[通讯]` (Shanghai University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Mesh` `Image` `Benchmark`

提出了Beyond Vertex Interpolation (BVI)，在MeshSplatting基础上增添了残差神经外观场以恢复三角面内的高频细节。 创新点在于将残差神经外观场与渲染器一致的表面查询相结合，仅补偿基线顶点插值未能解释的细节，实现非线性面内变化而不增加几何复杂度。 采用多分辨率哈希网格编码、紧凑MLP输出度数为3的球谐系数，并在每个渲染样本处选取贡献最大的三角面进行残差计算。 使用了Mip-NeRF360、Tanks & Temples和Deep Blending三大公开基准场景的数据集。 与MeshSplatting及其他基于网格的NVS方法对比，BVI在PSNR、SSIM和LPIPS上均取得提升，平均LPIPS降低16.1%（从0.310降至0.260），显示更好的视角合成质量。 局限性包括依赖底层网格质量，残差分支的神经解码器导致渲染速度下降，且对其他可微网格渲染管线的适用性尚待验证。

---

## 224. Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work

**arXiv ID:** 2612.15352 | [PDF](https://arxiv.org/pdf/2612.15352v1)

**作者:** Jiaji Deng `[一作]` (Alibaba Token Foundry), Bolin Ding `[通讯]` (Alibaba Token Foundry)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Multimodality`

提出了一个连续10个工作日、6个真实工作环境（家庭、办公室、医院、图书馆、餐厅、超市）的机器人使用代理评测基准，结合状态化用户模拟器、隐藏上下文和两种控制接口，用以评估LLM驱动机器人在物理世界中的持续自我改进。 创新点包括：① 多日连续评测与持续物理状态；② 隐藏上下文与交互式发现；③ 跨日记忆与可复用控制代码；④ 同时提供低层运动控制和高层导航两种模式；⑤ 通过用户模拟器进行初步验证但识别其过估问题，强调需将对话反馈与物理验证分离。 技术主要包括大规模多模态LLM（MLLM）在Codex harness中的部署、MuJoCo物理仿真、状态化用户模拟器、分离的物理验证器以及两种控制接口（低层 motor‑only 与高层 navigation/pose）。 使用的数据集为六个真实3D工作场景（Home、Office、Hospital、Library、Restaurant、Supermarket），每个场景包含10个子任务和42个隐藏上下文条目；相关代码、资产与数据已开源于GitHub/Harbor。 通过在两种控制模式下，对八个前沿MLLM进行10天连续评测，采用10天平均物理完成率作为得分。最高的两模型在 motor‑only 模式下分别获得31.7%和31.5%的得分，其他模型在0.3%–6.6%之间；跨日提升在+1.9%–6.1%；高层导航模式显著提升整体得分；隐藏上下文在后期优于提前披露。 局限性包括：仅在仿真环境中评估，缺乏真实机器人实验；机器人工具链未针对长期任务做专门优化；对话反馈与物理验证未完全解耦导致用户模拟器对完成率的过估；缺乏针对多机器人或更复杂交互场景的验证。

---

## 225. Diffo: Differential Auditing of Formalizations of Code

**arXiv ID:** 2612.15219 | [PDF](https://arxiv.org/pdf/2612.15219v1)

**作者:** Yifeng He `[一作]` (University of California, Davis), Hao Chen `[通讯]` (University of Hong Kong)

**关键词:** `Software Engineering` `Large Language Model` `Text`

本文提出并实现了对 Lean 模型与原始程序之间的“转移”问题的系统化研究，构建了五种错误原因的形式化分类，并基于此设计了外部审计工具 Diffo，用于自动配对、验证驱动、属性化差分测试和错误归因。通过对 279 个公开 Lean 仓库和 34 个模型（14 选取、20 采样）的评估，发现共 148 条错误（138 在模型端，10 在原始端）。 创新点包括：① 对转移问题的形式化定义并在 Lean 中证明五个原因的完整性与最小性；② 统一的外部审计流程（配对、驱动验证、差分测试、错误分类），实现对所有可执行定义的覆盖；③ 在实践中验证差分测试相对于传统单元测试和项目自测的高效性，并展示大规模错误发现与修复的实际效果。 主要技术手段：Lean 4 证明器与 kernel 检查、Rust 编写的差分测试引擎、JSON 交互协议、属性化测试框架 Hypothesis、变异测试、驱动器与生成器的自动化验证、以及 LLM 辅助的配对与驱动生成。 使用的数据集为：1) 279 个公开 Lean 仓库（涵盖多语言、不同规模）；2) 20 个按照固定规则随机抽取的采样仓库（其中 16 通过自动化连接）；3) 14 个手选模型（跨 8 种语言，包含已知错误和新模型）；4) 对应的原始程序代码和 Lean 模型代码。 评估方法：对比项目自测、单独的差分测试、以及 Diffo 的综合流程；对每个仓库测得错误率、覆盖率、运行时和资源占用。结果显示，Diffo 在 34 个模型中发现 148 条错误，单独的 LLM 代理仅在 3 个模型中发现 5 条错误，差分测试的覆盖率高达 95% 以上，运行时间约 40 分钟/仓库，显著高于传统方法。 局限性：仅针对 Lean 4，忽略了关系型、类型层或高阶定义；不覆盖并发、网络 I/O 或非可执行 C 库；假设所有 Lean 证明无不安全 axioms；对原始程序的输入域有限；部分错误归因仍需人工审核。

---

## 226. Cooperation Bench: Tools Are Easy, People Are Hard

**arXiv ID:** 2612.15271 | [PDF](https://arxiv.org/pdf/2612.15271v1)

**作者:** Razvan-Gabriel Dumitru `[一作]` (Scale AI), Daniel Yue Zhang `[通讯]` (Scale AI)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

提出了一项新的基准，用于评估大型语言模型代理在实时工作场景中与同事协作完成任务的能力。 创新点在于强调代理需要主动提问、等待回应、告知进度，而不仅仅是工具调用；并且模拟真实办公环境和实时消息交互。 采用大型语言模型与工具调用技术，对代理行为进行自动评估。 使用了在模拟物业管理公司中设计的公开与私有任务数据集，已发布在 Hugging Face。 对来自不同提供商的模型进行多轮运行比较，发现最佳模型仅能可靠完成少量任务，整体性能仍偏低，主要失败原因包括缺乏提问、等待和告知。 局限性包括：评估仅基于模拟场景，缺乏真实企业复杂度；模型在沟通与信息获取方面表现不足，导致高失败率；缺乏对模型改进的具体指导。

---

## 227. Proprioceptive Generalist Humanoid Skateboarding Trick Lines Distilled from Reference-Free Specialist RL Trick Policies

**arXiv ID:** 2612.13867 | [PDF](https://arxiv.org/pdf/2612.13867v1)

**作者:** William Thibault `[一作]` (University of Waterloo), Katja Mombaur `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Reinforcement Learning` `Knowledge Distillation` `Time Series` `Sequential`

本文设计了一条完整的机器学习流水线，使 humanoid 机器人 Unitree G1 能在仿真环境中连续完成 ollie、kickflip、manual 与 pop‑shove‑it 四种滑板技巧，形成连续的 trick line；该流水线由专门技巧的 RL 训练、过渡微调、教师‑学生行为克隆与 DAgger 蒸馏组成；最终得到的通用策略仅依赖机器人本体感知即可执行完整线。 创新点在于：①提出了无参考、基于接触阶段的奖励设计，使得单技巧 RL 能快速收敛；②通过过渡微调实现不同技巧间的状态衔接，解决技巧链的落地问题；③将四个专用策略蒸馏为一个因果 transformer 通用策略，并证明其在参数更少的情况下优于传统的 history‑MLP。 技术包括：强化学习（PPO）训练专用策略；接触与飞行阶段奖励与稀疏里程碑奖励；细粒度状态机与阶段约束；教师‑学生行为克隆；DAgger 自举提升；因果 transformer（decoder‑only）与 history‑MLP 对比；MuJoCo 仿真、Unitree G1 机器人动力学模型。 使用 MuJoCo Warp 仿真环境生成的 740 万步专用策略 roll‑outs（约 8192 次 ollie、manual、pop‑shove‑it；16384 次 kickflip），以及 DAgger 过程中额外收集的 12 轮（每轮 20k 步）全线数据，形成用于蒸馏与自举的训练集。 与有特权信息的专用策略（参考）比较，因果 transformer 在 16 步历史窗口下达到约 40% 的完整行线成功率、0.67 的行线得分；相比之下 history‑MLP 在相同窗口下仅 23% 和 0.57；两者参数规模分别约 0.62M 与 1.50M；显著优于仅行为克隆阶段的 0.2–0.3 得分。 主要局限在于仅靠本体感知，缺乏视觉与足部力传感器导致对滑板姿态感知不足；未实现硬件部署，需进一步进行域随机化、状态估计与参数识别；目前只能在仿真中完成，转移到真实滑板需要更丰富的感知与鲁棒性。

---

## 228. MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design

**arXiv ID:** 2612.15467 | [PDF](https://arxiv.org/pdf/2612.15467v1)

**作者:** Yongjun He `[一作]` (ETH Zürich), Shuai Zhang `[通讯]` (Amazon AGI)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了一种混合深度推理系统，针对循环语言模型（LoopLM）实现可按用户指定的递归深度进行推理，以满足不同计算预算。 创新点在于将深度特定的低秩适配（LoRA）与循环级调度、深度感知内存管理进行模型‑系统协同设计，从而在保持单一共享模型参数的前提下，为不同递归深度提供专门优化。 使用的技术包括：循环Transformer架构、深度特定LoRA适配、循环级调度（loop‑level scheduling）、深度感知KV缓存管理、理论分析（证明适配可降低交叉熵）以及对比实验所需的vLLM、Transformer Engine等工具。 实验数据集与模型包括：HRM‑Text‑1B、Ouro‑2.6B、Qwen3‑4B‑Base、Gemma‑3‑4B 等，使用 LM Evaluation Harness、EvalPlus 等基准评测指标。 方法与基线对比包括冻结模型、ShortGPT、AdaInfer、FFN‑SkipLLM、Twilight 等算法基线，以及传统多模型分配（静态/动态分配）等系统基线。实验显示，混合深度系统在吞吐量上提升至 2.36×，在线延迟显著下降（例如 p99 TTFT 从 38.5 s 降至 0.208 s，p99 TPOT 从 256 ms 降至 93 ms）。 局限性包括：适配器训练成本较高；理论分析假设较强，实际效果受递归深度与数据分布影响；对极深层递归的优化效果有限；系统实现目前主要针对循环Transformer，扩展到更复杂或多任务场景仍需进一步研究。

---

## 229. Living, Governed Agent Memory in PostgreSQL (post-graph-rag) - Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies

**arXiv ID:** 2612.14093 | [PDF](https://arxiv.org/pdf/2612.14093v1)

**作者:** Chandan Rajah `[一作]` `[通讯]` (Independent Researcher), Chandan Rajah (Independent Researcher)

**关键词:** `Artificial Intelligence` `Retrieval` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Time Series` `Tabular`

在PostgreSQL单一数据库内实现可持续、可治理的代理记忆系统，解决索引后生命周期失效、跨时代实体污染、主题碎片化以及无监测的模式漂移等问题。 创新点包括：①连续时间衰减信号层，使用无界隐式累加器和即时指数衰减；②三层语义概念叠加与自审本体，构建无环分类DAG并实现风险分层推广；③仅限UPDATE的墓碑写法与批量来源证据查询，确保最小权限与完整审计；④多租户、空间安全的生存周期治理与实时评估。 技术主要是PostgreSQL 18的JSONB、HNSW向量索引、时间序列半衰期衰减公式、空间安全的bi‑temporal propagation、基于OpenAI / LiteLLM的LLM推断、以及Model Context Protocol（MCP）工具接口。 使用的公开数据集包括：LongMemEval（78实例）、Boeing 10‑K系列（5份）、LoCoMo问答集（1,157问）、维基百科（4篇）以及内部多租户压测数据。 通过七套对照实验（每套保持图结构不变），比较启用/不启用各层技术的检索准确率、历史/当前查询性能、热点/复合查询准确率、以及多租户并发吞吐。结果显示：持续信号层达97.44%相关性；概念叠加提升+12.5点；墓碑写法实现100%历史答案准确率；多租户压测达到14.62 QPS、0%泄漏。 限制包括：单一域实验规模有限，实体通道在历史过滤下仍泄漏约32.5%；被动访问衰减对主题跳变测试有轻微负面影响；需进一步扩展至更大法规/法律语料；缺乏对信号衰减超参数的自适应机制。

---

## 230. Aion: Unified 4D Reconstruction, Tracking, and Forecasting in Continuous Time

**arXiv ID:** 2612.15409 | [PDF](https://arxiv.org/pdf/2612.15409v1)

**作者:** Samuel Li `[一作]` (Wayve), Matthew Brown `[通讯]` (Wayve)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Depth Estimation` `Pose Estimation` `Transformer` `Ordinary Differential Equation` `Video` `Point Cloud` `Time Series`

提出了一种能够在连续时间上表示动态场景的几何基础模型，能够在输入帧、帧间以及未来时刻对3D几何、相机位姿和跟踪进行查询与预测。 创新点在于将视频帧一次性编码为全局4D时空表示，并在任意实数时间点进行解码，利用真实时间戳与传感器测量进行原生时间监督，实现了对连续运动的无缝建模。 使用了跨帧注意力的变换器编码器、RoPE时空嵌入、分离的相机和点位置预测头、以及基于傅里叶特征的查询解码器，辅以量化尺度约束与多任务损失。 在38个公开合成与真实数据集上训练，包括TAPVid-3D、Aria Digital Twin、DriveTrack、Panoptic Studio、Sintel、Bonn、TUM-dynamics、ParallelDomain-4D、Boreas等。 与多种专用方法（CoTracker3、Point4D、TrackEverything、Depth Anything 3、MotionForesight等）对比，在输入帧的3D跟踪、视频深度与相机位姿评估中均实现了领先性能；在帧间深度与长视频跟踪任务中同样取得最高精度和最快速度；在未来时刻的3D轨迹预测中，ADE/FDE均低约30%。 局限包括对准确时间戳与标定的依赖；在给定编码预算下对极长视频的稀疏采样可能难以捕捉高速运动；模型输出为确定性预测，难以处理多模糊或不确定的运动意图。

---

## 231. CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants

**arXiv ID:** 2612.15189 | [PDF](https://arxiv.org/pdf/2612.15189v1)

**作者:** Bhavyaa Goyal `[一作]` (Bayer), Sadegh Mohammadi `[通讯]` (Bayer)

**关键词:** `Computation and Language` `Recommendation System` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Sequential` `Benchmark`

提出并实现了 CoSTA（Conversation State-aware Tier Assignment）模型，能够在生成回复前仅用一次路由调用，依据会话历史摘要、工具使用情况等上下文信息将每个用户发言划分为四个有序的模型层级（simple、medium、complex、reasoning）。 创新点：
1) 通过单次路由预测有序层级，避免多轮调用；
2) 引入基于会话状态的摘要与工具信息的上下文输入；
3) 设计 Cost-Adjusted Routing Score (CARS) 指标，将欠路由、过路由和成本三者统一量化；
4) 构建并公开 6,000 条合成基准数据，支持跨模型的泛化评估。 使用技术：
- LoRA（低秩适配）对 15 个开源模型进行微调；
- 16‑bit 及 4‑bit 量化评估模型鲁棒性；
- GPT‑5.4 自动生成会话摘要；
- 5 模型多投票判定标签；
- 对话状态摘要、工具信息编码；
- CARS 计算公式结合模型层级差异与费用。 数据集：
- 8,047 条真实企业助手会话（拆分 70/15/15）经过 5 模型投票后得到层级标签；
- 6,000 条由 Claude 生成的合成数据，包含单轮、无工具、多轮工具三类，保持统一标签定义；
- 开源的 CoSTA 微调模型检查点与合成数据。 比较方法与性能：
- 在 1,207 条测试集上对比仅用最新消息与带上下文输入的路由，13/15 模型在上下文下准确率提升，最高达 88.0%（Gemma‑4‑E4B）；
- 4‑bit 量化后，多数模型精度差异 ≤ 3.3%；
- 对 1,151 条原始对话进行离线重放，CoSTA（Jeff）相比未调优端点提升 16.7% 的准确率、CARS 提升 0.028、成本下降 12.2%；
- 在合成基准上，所有模型平均准确率下降至约 53%，但 Qwen3‑4B 与 Qwen3.5‑9B 仍保持 68–74%。 局限性：
- 仅基于单一企业内部会话，缺乏跨行业、跨语言的泛化验证；
- 四级标签定义固定，改变层级或下游模型需要重新评估；
- 摘要生成离线完成，部署时需实时维护，计算成本未计入；
- CARS 采用固定权重与单一费用映射，结果对参数敏感；
- 未对回答质量与路由错误的实际影响做系统性评估；
- 仅用单一训练种子，缺乏显著性检验；
- 公开合成基准与真实数据在主题、标签和标注方式上差异较大，难以直接复现企业结果。

---

## 232. SemantiPack: An Efficient Real-World Data Compressor Using Structural and Semantic Metadata

**arXiv ID:** 2612.13705 | [PDF](https://arxiv.org/pdf/2612.13705v1)

**作者:** Yoshiteru Nagata `[一作]`, Nobuo Kawaguchi `[通讯]`

**关键词:** `Databases` `Review/Survey Paper`

提供IEEE Access期刊论文撰写与提交的完整模板与指南 强调规范化写作流程与格式细节，提升稿件质量与投稿成功率 使用LaTeX与MS Word模板、Overleaf在线编辑工具、IEEE样式文件 无实验数据集，主要面向作者的格式与写作规范 无实验对比与性能评估，主要为技术规范说明 仅为模板与写作指引，未包含实际研究内容或实验结果

---

## 233. Learning Solver-State Score Corrections for Hyperspectral Image Restoration

**arXiv ID:** 2612.14936 | [PDF](https://arxiv.org/pdf/2612.14936v1)

**作者:** Yukun Cui `[一作]` (Xi'an Jiaotong University), Zixiang Zhao `[通讯]` (ETH Zuerich)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Super Resolution` `Convolutional Neural Network` `Score-based Model` `Image` `Agriculture Related`

提出了一种基于自监督得分修正的 ADMM 框架，用于高光谱图像的去噪与联合去噪+超分辨率恢复。 创新点在于利用 ADMM 迭代中的中间状态学习场景特定的得分修正，并引入粗修正分支与残差修正分支结合轨迹反馈，以有界修正输出保持 ADMM 轨迹稳定。 采用了自监督得分匹配、双分支 U‑Net 预测、tanh 限幅、ADMM 优化与轨迹反馈，以及低秩+总变分等先验。 实验使用 Dongying 数据集进行 PAN 引导的联合恢复（含三种噪声与混合噪声），以及 Qingpu 与 Xiong’an 场景进行无引导去噪（共三种混合噪声）。 与多种级联方法（HIR‑Diff、PWRCTV、SwinIR、PLRDiff、R‑PNN）以及 UHiPandas 进行 PSNR/SSIM/ERGAS/SAM 比较，本文方法在 PSNR/SSIM 上往往领先 1–3 dB，且在混合噪声场景下更稳健。 局限性在于依赖 ADMM 迭代和多阶段训练，计算成本相对较高；修正分支效果受网络容量与数据分布偏移限制，且在极端噪声或极端分辨率下性能尚待进一步验证。

---

## 234. OPSDM: On-policy self-distillation for personalized agent memory via dual-perspective supervision

**arXiv ID:** 2612.14993 | [PDF](https://arxiv.org/pdf/2612.14993v1)

**作者:** Shuochen Liu `[一作]` (University of Science and Technology of China), Tong Xu `[通讯]` (University of Science and Technology of China)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Knowledge Distillation` `Retrieval` `Transformer` `Retrieval-Augmented Generation` `Text` `Sequential`

本文提出一种基于 on‑policy self‑distillation 的框架 OPSDM，用于在长对话中对个性化记忆操作进行细粒度、可持续的优化； 其创新点包括：①将稀疏终端奖励转化为密集 token 级监督；②通过双视角特权信息（前向一致性 + 后向效用预测 + 验证）为每个对话块提供精细监督；③采用在线学生重放解决前缀状态不匹配问题； 采用技术包括：On‑Policy Self‑Distillation、结构化记忆操作、前向一致性分析、后向效用预测、闭环验证、在线学生重放、token‑级 KL 监督以及教师/学生参数对齐； 实验使用了 PersonaMem 与 PERMA 两个长序列个性化记忆基准数据集； 与 RAG、CAM、CoM、HippoRAG2、SimpleMem、LightMem、MemAgent、Mem‑α、MemRL、MemReader 等基线对比，OPSDM 在 PersonaMem（32K/128K）与 PERMA 上取得最高准确率（约 49%–51%），同时检索 token 量最少（≈545 token），相较于最优基线提升 4–7 个百分点； 局限性在于：需要依赖教师模型与特权信息的构造，训练成本相对较高；对极长对话仍可能出现前缀状态偏差；实验仅覆盖两种基准，缺乏跨域、多语言或更大规模模型的验证。

---

## 235. GMM-RAG:A Cross-Modal Retrieval-Augmented Generation Framework via Graph Enhancement and Unified Multimodal Embedding

**arXiv ID:** 2612.14382 | [PDF](https://arxiv.org/pdf/2612.14382v1)

**作者:** Jie Wang `[一作]` (China Unicom), Shiguo Lian `[通讯]` (China Unicom)

**关键词:** `Artificial Intelligence` `Retrieval` `Generation` `Graph Neural Network` `Transformer` `Retrieval-Augmented Generation` `Vision Language Model` `Multimodality` `Graph`

提出 GMM‑RAG 框架，实现多模态检索增强生成。 创新点在于统一多模态嵌入、图增强跨模态检索及多模态交互生成。 采用统一多模态嵌入模型、知识图谱检索、LLM 预处理、重排序、MLLM 生成等技术。 使用 MRAG‑Bench 及公开多模态语料库进行评估。 与基线相比，Recall 提升 4.4%–9.9%，并在视角、变形、地理等三大任务上达成 SOTA。 限制包括知识图谱构建成本、对音频/3D 等模态支持不足、重排序阶段计算延迟。

---

## 236. NOVA: Neural Observation for Informative-Redundant View Auditing in Learning with Noisy Labels

**arXiv ID:** 2612.14176 | [PDF](https://arxiv.org/pdf/2612.14176v1)

**作者:** Ruiyi Su `[一作]` (Wuhan University), Xiaoguang Niu `[通讯]` (Wuhan University)

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Convolutional Neural Network` `Image`

提出了NOVA框架，通过神经元重要性传播与双视图样本筛选，系统地利用深度网络中的早期学习信号来解决噪声标签问题。 创新点包括：①在噪声环境下实现可靠的 neuron‑importance 传播；②采用层级单调动态规划对各层神经元进行预算分配；③构造信息性与冗余性两种互补神经元视图以降低确认偏差。 使用的技术包括：Fisher 分离度+互信息+激活方差组合的 FRL 重要性评估；k‑NN 非参数互信息估计；神经元重要性传播（NISP/NNIP）；层级单调动态规划（DP）分配；双视图聚合与样本筛选。 实验数据集包括：合成噪声的 CIFAR‑10 / CIFAR‑100；真实噪声的 WebVision、ImageNet‑2012、Animal‑10N、Clothing1M。 与多种基线（DivideMix、ELR、SSR、RankMatch 等）对比，NOVA 在 CIFAR‑10 90% 噪声下获得 96.8% 的最高准确率，在 CIFAR‑100 90% 噪声下得到 72.2%，在真实数据集上也多次超越或与最佳方法持平。 局限性：需要先计算 FRL 重要性，计算开销相对较大；对极高噪声（>90%）仍有限制；需手动设置阈值 τ 与 α、β 参数；目前仅针对标签噪声场景，未覆盖其他噪声类型。

---

## 237. How Trustworthy Are Partial Spoof Detectors? A Cross-Domain Operational Audit for Speaker Recognition

**arXiv ID:** 2612.15384 | [PDF](https://arxiv.org/pdf/2612.15384v1)

**作者:** Yash Sukhdeve `[一作]` (Clarkson University), Masudul H. Imtiaz `[通讯]` (Clarkson University)

**关键词:** `Machine Learning` `Recognition` `Adversarial Attack` `Transformer` `Audio`

对三种主流部分伪造检测器（MRM、BAM、CFPRF）进行跨域评估，检验其在更真实攻击数据上的鲁棒性； 发现即使在不同架构下，检测器在跨域时会出现高度相关的错误，导致投票融合无法恢复性能，且部分检测与定位性能不匹配； 采用现成的Transformer‑based 语音自监督编码器（WavLM、XLS‑R、wav2vec2.0）作为前端，结合各自的后端（边界注意、两阶段提案‑细化、多分辨率监督），并使用固定阈值评估； 使用四个数据集：在域内的PartialSpoof；跨域的LlamaPartialSpoof（LLM驱动 TTS）、PartialEdit（神经语音编辑）以及HQ‑MPSD（多语种高质量 TTS）； 通过 EER、ACER、IoU 等指标进行单体与多数投票融合比较。结果表明：在域内性能极佳（EER<1%），但在LlamaPartialSpoof 上 EER 直接升至 12–27%；多数投票在跨域时性能急剧下降，甚至比单体更差；定位指标显示在 LlamaPartialSpoof 仍保持约 0.5 的 IoU，但在 PartialEdit 上几乎失效； 限制包括：只评估三种公开模型，未涵盖最新的 SAL、Split‑and‑Conquer；阈值采用固定策略，未考虑动态调节；缺乏针对多语种或低资源场景的实验；并且缺少对训练数据多样化的深入探讨。

---

## 238. Federated Learning with Locally Learned Spiking Neural Networks

**arXiv ID:** 2612.14881 | [PDF](https://arxiv.org/pdf/2612.14881v1)

**作者:** Mohammadnavid Ghader `[一作]` (Shahid Beheshti University), Mahmood Fazlali `[通讯]` (University of Hertfordshire)

**关键词:** `Artificial Intelligence` `Federated Learning` `Computational Efficiency` `Spiking Neural Network` `Contrastive Learning` `Video` `Audio`

提出了一种在联邦学习框架下采用分层局部学习的脉冲神经网络，以实现无梯度传播的本地训练； 创新点在于将前向-前向（Forward-Forward）思路与脉冲神经网络结合，构建分层局部学习机制，消除全局反向传播，显著降低边缘设备的计算与能耗； 使用的技术包括基于LIF脉冲神经元的卷积SNN、良好度（goodness）评价的局部分类损失、正负样本对比学习、以及FedAvg联邦聚合； 实验数据集为神经形态手势识别数据集DVS-Gesture和音频识别数据集SHD； 与传统BP‑SNN及多种FedAvg变体（FedTA‑Int、FedTA‑Eul）进行对比，实验显示在IID与Non‑IID两种数据分布下，所提方法在准确率上分别提升约2%–10%，且在计算量与能耗上降低约33%； 局限性包括在极低数据量（如1/15样本）下对DVS-Gesture的优势不明显，模型参数相较BP略增，且对不同数据集的鲁棒性尚需进一步验证；

---

## 239. Explicit criteria for non-expressivity in invariant-based polyconvex hyperelasticity

**arXiv ID:** 2612.14419 | [PDF](https://arxiv.org/pdf/2612.14419v1)

**作者:** Matti Schneider `[一作]` `[通讯]` (University of Duisburg--Essen), Matti Schneider (University of Duisburg--Essen)

**关键词:** `Computational Engineering, Finance, and Science` `Physics Related`

分析并证明了经典基于不变量的多元神经材料模型在保证客观性、材料对称性和多重性后仍存在内在表达不足的问题，提出了可计算的有限维 Jensen 与顺序不等式判别条件以识别此类非表达性。 首次给出了可验证的 Jensen 与顺序证书，揭示了固定标量坐标压缩导致的学习间隙，并证明了多种现行架构（如 PANN‑I、混合通道、主伸长等）在目标类中不可表达。 使用了凸分析、坐标变换、Jensen 不等式、坐标顺序判据、符号计算与精确算术验证等技术手段。 不依赖真实实验数据，所有结论基于构造的解析目标能量与符号/数值示例。 通过与构造目标能量的比较，计算出正的紧致-统一误差下界，说明即使在训练样本、网络宽度或优化策略上做任何改进，这些模型仍无法逼近所给目标。 仅适用于固定的有限标量不变量体系与已设计的凸单调外函数结构，未涵盖联合谱或自适应 Procrustes 等更灵活的构造；判据并非通用判定所有可能模型的完全方法。

---

## 240. FourRestore: Exploring Lightweight Architectures for Composite Image Restoration

**arXiv ID:** 2612.13873 | [PDF](https://arxiv.org/pdf/2612.13873v1)

**作者:** Aneesh Vyas `[一作]` (University of Wyoming), Diksha Shukla `[通讯]` (University of Wyoming)

**通讯引用:** 442 | [OpenAlex ID](https://openalex.org/A5046965565)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Auto Encoder` `Supervised Fine-Tuning` `Image` `Multimodality`

研究了一种轻量级、场景条件的复合图像恢复网络 FourRestore，结合分辨率感知的空间处理和共享双频谱原型路由，实现对多种降质（低光、雾、雨、雪）组合的恢复。 创新点包括：①在深层引入频域双频谱原型路由，动态分离低频/高频并使用场景条件的原型进行幅度与相位自适应修正；②采用按分辨率分层的轻量化架构，局部通道注意力、窗口自注意力与频域处理按特征分辨率组合；③对比单文本指导与多模态（文本+图像）指导对恢复效果的影响。 使用技术：轻量化编码器-解码器、局部通道注意力、窗口自注意力、双频谱频域模块、交叉注意力、频域幅度/相位监督以及路由正则化。 采用 CDD-11 数据集（13,013 训练对、2,200 测试对，256×256 分辨率，包含低光、雾、雨、雪的 11 种组合）。 通过复现 OneRestore、FPro、OmniRestore 等基线方法，在相同训练协议下进行对比。FourRestore‑S 在 PSNR 27.57 dB、SSIM 0.8614、LPIPS 0.1313 的同时，trainable 参数仅 2.242M，较 OneRestore 减少约 57% 参数，PSNR 仅低 0.5 dB；FourRestore‑M 在 PSNR 27.64 dB、SSIM 0.8610、LPIPS 0.1311 的基础上，加入多模态指导略有提升。相比 OmniRestore 与 FPro 的最高 PSNR，FourRestore 仍略低，但显著降低了模型规模。 局限性：①在极端复合退化（如低光+多雾+雪）下性能仍不足；②未达到 OmniRestore 的最高 PSNR；③在真实未见退化组合、能耗、显存占用等硬件受限环境下的部署评估不足；④指导器参数计数方式不统一，导致效率比较不直观。

---

## 241. Linguistic Competence as Knowledge of Paradigms: Pattern-Structured Evaluation of LLMs

**arXiv ID:** 2612.14835 | [PDF](https://arxiv.org/pdf/2612.14835v1)

**作者:** Chunyang Jiang `[一作]` (Idiap Research Institute), Paola Merlo `[通讯]` (Idiap Research Institute)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

提出并实现将二元最小对句对自动扩展为基于范式的多项选择任务，构建BLM框架以更细粒度评估大语言模型的语言学能力。 创新点在于将最小对数据转化为结构化范式实例，形成多类型错误空间，揭示模型错误特征而非单一准确率，并通过自动化B2P流水线完成这一过程。 使用自动化B2P流水线（特征提取、模式映射、模板生成、实例化、验证）以及多种提示策略（多选、生成+选择、似然评分）对LLM进行推理。 利用BLiMP（涵盖67种英语现象的最小对）生成BLM‑BLiMP范式实例，并将原始BLiMP作为基准对照。 在多选、生成+选择和似然等设置下，分别对Llama、Mistral、DeepSeek和GPT等六个LLM进行评估。BLM任务在二元基准（尤其是似然评分）上显示出更高的区分度，错误类型分析揭示模型差异；总体准确率高但模型间差异不大。 局限性包括：自动生成质量与模板设计的可迁移性限制；评估对模型兼容性与输出格式高度敏感；对少量示例的依赖导致零/多样本效果不一致。

---

## 242. From Diagnosis to Repair: An Empirical Study of Weight-Space Programming

**arXiv ID:** 2612.14947 | [PDF](https://arxiv.org/pdf/2612.14947v1)

**作者:** Fabian Schmeisser `[一作]` (RPTU University Kaiserslautern-Landau), Sheraz Ahmed `[通讯]` (German Research Center for Artificial Intelligence)

**关键词:** `Machine Learning` `Classification` `Transformer` `Large Language Model` `Image`

研究大型语言模型在不使用梯度训练的情况下通过直接修改神经网络参数进行修复 证明LLMs能够识别并修复参数缺陷、补偿训练缺陷，并能生成可重复的数值修复策略 利用LLM编辑器、参数检视、有限验证反馈以及伪逆、岭回归等数学更新方法 MNIST和Fashion‑MNIST图像分类数据集 与基线模型及数值修复方法比较，Astra在严重欠采样时平均提升3.6pp，整体平均提升1.9pp，较小模型表现不佳 主要依赖输出层调整，难以改造内部表示；对更复杂网络和任务的适用性有限，评价准则对小幅提升过于敏感

---

## 243. Data-Driven Diagnosis Model Learning through Discretization and Dependency Extraction

**arXiv ID:** 2612.14756 | [PDF](https://arxiv.org/pdf/2612.14756v1)

**作者:** Lukas Moddemann `[一作]` (Helmut-Schmidt University), Oliver Niggemann `[通讯]` (Helmut-Schmidt University)

**关键词:** `Machine Learning` `Anomaly Detection` `Explainability and Interpretability` `Recurrent Neural Network` `Auto Encoder` `Time Series` `Sequential`

提出 DeepAutoDiag，一种通过时间序列数据自动学习诊断模型并进行根因诊断的方法。 创新点包括：①将 SOM‑VAE 与 GRU 结合得到拓扑有序的序列符号化；②利用 TimeSHAP 等可解释方法结合状态条件偏差自动抽取组件依赖；③将残差异常与自动机转移异常联合作为诊断症状；④将上述元素在逻辑规则中结合，实现一致性诊断。 主要技术包括：GRU‑SOM‑VAE、TimeSHAP、SeqVAE（残差生成）、AALpy 自动机学习、谓词逻辑描述、SAT 求解器。 在 HAI 仿真基准、SWaT 水处理实验室以及国际空间站（ISS）ECLSS 真实遥测数据上进行评估。 与 CatVAE、传统 SOM‑VAE 等基线对比；采用 Purity、ARI、事件召回率、F_c1、Exact Diagnosis 与 Utility 指标；实验显示：①拓扑化的符号状态在 ARI 上优于 CatVAE；②加入转移异常可提升 10%–20% 的事件召回率；③残差加权 + 偏差阈值的组件依赖在 Exact Diagnosis 上提升 15%–30%，在 Utility 上提升 5%–10%。 限制：①依赖可获得的多变量时间序列；②对异常阈值和规则长度的敏感性；③在多阶段、复杂攻击场景下仍出现诊断不完整；④对大规模系统的可扩展性与实时性尚未充分验证。

---

## 244. What to Protect When You Quantize a Mixture of Experts: Pricing the Router-Preservation Instinct Across Nine MoE Families

**arXiv ID:** 2612.13752 | [PDF](https://arxiv.org/pdf/2612.13752v1)

**作者:** Fanzhe Wei `[一作]` (Metask Lab), Li Liu `[通讯]` (Metask Lab)

**关键词:** `Networking and Internet Architecture` `Compression` `Optimization` `Transformer` `Mixture of Experts` `Text`

本文通过构建最强路由保护证书和完整的回放实验，对 9 种商用 Mixture‑of‑Experts（MoE）模型在 4‑bit 权重量化时是否需要保护路由进行系统评估。 创新点在于：① 用实测的路由安全证书量化保护成本，发现其在生产规模下几乎拒绝所有流量；② 发现“保留路由”只恢复 8–17% 的量化损失，且在 2‑bit 以下时反而有害；③ 通过每 token / 文档分解揭示了损失的根本原因是路由错误导致的二进制决策错误；④ 提出了路由变更率（routing‑change‑rate）作为可度量且可比的关键指标。 技术方法包括：预注册的实验设计、路由边际证书（routing‑margin certificate）、回放（replay）实验、GPTQ 与 RTN 量化器对比、局部 Lipschitz 常数与椭圆约束、以及对每 token 和每文档损失的分解与因子分解。 使用的数据集覆盖：约 485k 生产级 token（来自 8 家厂商的 MoE 生产日志），WikiText‑2、Gutenberg 代码与自然文本等，另外针对不同评估域（自然文本与人工合成提示）进行验证。 比较方法：对相同模型在不同量化深度（4、3、2‑bit）、不同组大小、不同量化器（RTN、GPTQ）以及不同量化范围（仅专家 vs 专家+注意力+MLP）进行回放与自路由两种模式的 NLL/Perplexity 比较。结果显示：4‑bit 量化时保留路由仅提升约 0.75% perplexity，回放比例约 15%；2‑bit 时保留路由导致性能下降（-7.5% perplexity），仅门控微调在深度阈值后才显著恢复；总体来看，路由一致性或路由保护对性能提升几乎无益。 限制：仅考虑后训练的权重量化；不涉及激活量化、QAT 或完整推理链的集成；任务侧评估仅为少量多选或 Perplexity；未探究可学习的 token‑级路由选择器；实验仅在预注册的框架内完成，未验证在更广泛配置下的泛化。

---

## 245. Continuous Quantification of Intervertebral Disc Degeneration on T2-Weighted MRI Using Interpretable Additive Models

**arXiv ID:** 2612.13762 | [PDF](https://arxiv.org/pdf/2612.13762v1)

**作者:** Shichen Shangguan `[一作]` (Fudan University), Yimin Wei `[通讯]` (Fudan University)

**通讯引用:** 13829 | [OpenAlex ID](https://openalex.org/A5014988509)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Domain Adaptation` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

开发了一种可解释的连续式Pfirrmann评分模型，将单序列T2 MRI的临床、放射组学、深度学习和张量特征通过可加性Ordinal模型映射为预期退变程度。 创新点在于将连续退变分数与可解释的特征贡献（形状函数）耦合，并通过Rank-Consistent CORAL 头实现秩一致性；同时引入多重扰动稳定性筛选和内外部源评估，验证模型在不同扫描源和扰动下的稳健性。 使用ProtoNAM（可加性神经加性模型）+CORAL，辅以Elastic Net、EBM、sPLSDA、XGBoost等基线；特征筛选结合ICC+FDR、PCA、上下文复制；对模型输出进行Bland–Altman、ICC、MAE、QWK、CCC等多维度评估。 数据集包含774名患者（2,322节段），来源为一家医院队列、公开的SPIDER和Mendeley lumbar spine MRI数据集，涵盖不同磁共振仪器和协议。 与四个基线模型（EBM、Elastic Net、sPLSDA、XGBoost）及公开文献结果对比，ProtoNAM在多源内外部验证中实现MAE≈0.24、QWK≈0.87、CCC≈0.876；连续分数的ICC在扰动下为0.949，高于解码后的等级0.902；选择性预测提升覆盖率约80%时的准确率至0.839。 局限性包括：仅为回顾性研究，缺乏重复扫描和纵向验证；特征筛选与上下文复制高度依赖同一扫描源；自动分割未与专家对照；未对年龄/性别等亚组性能做细分；选择性预测仅为模拟，未评估临床效益。

---

## 246. From Sensing to Action: 99 Percent Accurate, and Still the Wrong Decision?

**arXiv ID:** 2612.15331 | [PDF](https://arxiv.org/pdf/2612.15331v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 247. A deterministic, polynomial factorization algorithm

**arXiv ID:** 2612.14651 | [PDF](https://arxiv.org/pdf/2612.14651v1)

**作者:** Luigi Accardi `[一作]`, Francesco Cappellini `[通讯]`

**关键词:** `Computational Complexity` `Computational Efficiency`

提出一种基于整数 𝕊₂,₃（即不被 2、3 整除的正整数）构造的确定性多项式因式分解算法，能够一次性得到给定整数的所有非平凡因式分解； 创新点在于将因式分解问题转化为求解四类二次方程并引入 (k,a) 参数化，同时利用混合基数分解与“梳形图”表示候选解，采用模 p 方块根条件逐步过滤候选集，从而实现对候选集指数级压缩； 核心技术包括数论中的平方集与模 p 取根、CRT 与混合基数分解、梳形图结构、必要条件的递归筛选、以及最终的穷举搜索； 实验未使用公开数据集，算法在理论上对所有满足 𝕊₂,₃ 条件的整数 n（n ≥ 2）通用； 方法的复杂度证明为 O((log n)^c)（即在 log n 级别多项式），与传统基于试除或 ECM 的算法相比，理论上更优；但实验验证与性能对比未给出； 局限性包括：① 仅适用于 𝕊₂,₃ 集合的整数；② 需要挑选足够多且不整除 n 的辅助素数，且模 p 取根的实现成本较高；③ 对大整数的实际运行时间与常数因子未经过实测，可能在实践中表现不如现有最优因式分解库。

---

## 248. GPS-VLA: Grounded Perceptual and Symbolic Memory for Vision-Language-Action Models

**arXiv ID:** 2612.14078 | [PDF](https://arxiv.org/pdf/2612.14078v1)

**作者:** Kumar Manas `[一作]` (Technical University of Darmstadt), Georgia Chalvatzaki `[通讯]` (Technical University of Darmstadt)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Multimodality` `Image` `Text` `Video` `Sequential`

提出了一种具备双重记忆（压缩感知记忆与符号记忆）的 Vision‑Language‑Action (VLA) 模型 GPS‑VLA，能够在长期、非马尔科夫的机器人操纵任务中保持并利用过去信息。 创新点：① 在同一模型中融合了压缩感知记忆和结构化符号记忆，分别提供细粒度视觉上下文和任务状态；② 采用仅训练阶段使用的“目标细胞”损失，将符号记忆直接约束到动作空间；③ 通过轻量化的压缩器与时间空间编码实现固定预算的感知记忆。 技术手段：预训练的特征重建压缩器、FiLM 以及跨注意力调制的动作专家、符号记忆写入器/读取器、目标细胞监督、统一的时序与空间编码、对齐的指令门控等。 使用的数据集：RoboMME（16 个长周期非马尔可夫任务）、RoboMME‑Plus（分布迁移版本）、LIBERO‑Mem（需要跨事件追踪的任务）、LIBERO 标准套件、以及在 Franka Droid 机器人上收集的 50 条真实演示。 与基线（π₀.₅、MemER、T²Mem、PonderPounce、SimpleMemVLA、GroundSG 等）比较，GPS‑VLA 在 RoboMME 上仅用基准演示就达 77.7% 成功率，加入生成数据后提升至 86%，超过 PonderPounce、GroundSG，接近人类高层策略；在 LIBERO‑Mem 亦显著提升；在分布迁移任务中下降幅度最小。计算开销相对合理，推理延迟 220 ms。 局限性：① 在视觉分布迁移下性能明显衰减，主要受感知与符号写入器误匹配影响；② 仍无法处理需要高精度机械操作的任务（如插销）；③ 符号记录可能产生错误关联导致错误选择；④ 目前写入器依赖已知颜色与规则，缺乏自学习事件检测；⑤ 记忆不具备自检与一致性校验功能。

---

## 249. Evaluation of nnU-Net for FCD II Lesion Segmentation in FLAIR MRI

**arXiv ID:** 2612.15165 | [PDF](https://arxiv.org/pdf/2612.15165v1)

**作者:** Yassien Tawfik `[一作]` (Cairo University), Aya Khalaf `[通讯]` (Yale University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Convolutional Neural Network` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

研究了使用nnU-Net对Bonn FCD II FLAIR MRI数据集进行自动化FCD II病灶分割的效果，并通过针对低频放射特征的3倍过采样和扩展数据增强提升分割性能，首次在官方标准拆分上给出了可复现的完整评估。 创新点在于：①首次使用官方标准train/test拆分完成完整评估；②提出针对低频放射特征的3倍过采样与强数据增强组合，大幅提升分割精度。 采用nnU-Net v2 3D全分辨率训练框架，结合自适配预处理、滑动窗口推断、SGD优化、放射特征过采样和大幅度几何/光度增强。 使用Bonn FCD II公开数据集（85名患者的FLAIR图像，57/28训练/测试划分），包括2D/3D FLAIR扫描和手工注释的病灶掩模。 在完整测试集上无后处理时，验证伪Dice从0.545提升至0.667，测试Dice从0.168提升至0.256；相比Joshi等仅使用自定义拆分、Slice选取的方法，性能显著提高。 局限性包括数据量有限、仅来自单中心、对MRI‑negative病灶仍难检测、缺乏多中心验证以及对不同扫描协议的泛化性不足。

---

## 250. Rank Directions Matter: Retaining, Reallocating, and Reactivating LoRA Directions for Continual Learning

**arXiv ID:** 2612.15207 | [PDF](https://arxiv.org/pdf/2612.15207v1)

**作者:** Hao Yu `[一作]` (Nanjing University), Lijun Zhang `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Transformer` `Representation Learning` `Multimodality` `Text`

在持续学习任务时，本文提出了一种在共享 LoRA 适配器中维护固定全局低秩预算的方法，能够在不保存过去样本的情况下动态分配、保留和重新激活低秩方向。 创新点在于把持续学习的低秩方向视为一个持久池，通过历史重要性、当前任务敏感性和模块需求进行三阶段分配（Retain、Reallocate、Reactivate），从而在保持稳定性的同时充分利用可训练容量，并消除了传统方法的任务路由或增量参数开销。 使用技术包括 LoRA 的 rank‑one 方向池、指数移动平均敏感性评分、历史得分累计、全局 TopK 选择，以及对多模态与 CLIP 模型的统一适配。 实验数据集包括 CLIP‑基类增量学习（CIL）和多模态持续指令调优（UCIT）基准。 与多种基线（如 SimpleCIL、BOFA、CoIN、MoSLoRA 等）比较，本文方法在这两项任务上均实现了更高的平均准确率和更低的适配参数存储，且推理时仅需一次共享适配器。 局限性包括对全局预算和保留比例的手工调节敏感，且目前仅在 LoRA rank‑one 方向上验证，可能无法直接推广到更复杂的适配结构或极大任务数。

---

## 251. Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell

**arXiv ID:** 2612.14177 | [PDF](https://arxiv.org/pdf/2612.14177v1)

**作者:** Aman Urumbekov `[一作]` `[通讯]` (Wildcard), Aman Urumbekov (Wildcard)

**关键词:** `Machine Learning` `Optimization` `Compression` `Transformer` `Computational Efficiency` `Large Language Model` `Text`

本文提出了一种面向GPU的GDN-2变体——Flash‑GDN2，利用向量门控和最近点投影的非扩张性安全阈值，提供了可在单张B200 GPU上进行高效训练、推理和长序列推断的完整实现。 核心创新点包括：①将GDN-2的可扩张性约束改写为向量级的最近点投影，从而实现严格的非扩张性；②设计了一套零开销的安全阈值检查和多级指数衰减调度，兼顾数值稳定性与性能；③在CUDA层面实现了多线程、Tensor Core友好的矩阵运算、并行归约、无分支的指数计算以及FP8状态池压缩等高性能技术；④通过可视化分析与微架构剖析展示了相较于cuDNN、Fla、FA4等基线的显著加速与显存压缩。 主要技术手段包括：向量门控GDN-2、最近点投影安全阈值、FP16/FP32/FP8算子、Tensor Core矩阵乘法、warp级并行归约、基于CUDA Graph的无主机开销推理、FP8状态池压缩与解压、以及多级指数衰减的变形（Midpoint-Anchor）。 实验使用了公开的1.45B GDN-2检查点（FineWeb‑Edu、PG‑19、WikiText‑103、CodeParrot等），以及KDA+等衰减参数极端的合成数据集；还对Nemotron GDN‑2等未公开模型留有预留面板。 在NVIDIA B200 GPU上，Flash‑GDN2在训练（T=512–128K）、推理（T=1）、长序列推断（T=64K–128K）等多种场景下相较于cuDNN FROST、NVlabs GDN‑2、Fla、FA4、Triton等基线实现平均提升5–10×，显存占用下降约50%，且在多线程推断下保持近乎无额外延迟。 局限性包括：①实现高度依赖Blackwell架构的Tensor Core和CUDA 13.x；②安全阈值的精确性仍需在极端长序列或极大模型上进一步验证；③FP8状态池压缩方案对不同工作负载的鲁棒性仍待评估；④多GPU多节点训练与推理的跨节点同步与通信效率尚未完整评测。

---

## 252. DiZO: Sample-Heterogeneity-Aware Direction Reweighting for Zeroth-Order Fine-Tuning of Large Language Models

**arXiv ID:** 2612.15221 | [PDF](https://arxiv.org/pdf/2612.15221v1)

**作者:** Jinxiong Xu `[一作]` (Shanghai Jiao Tong University), Fei Wen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

提出了一种基于方向重加权的零阶优化方法 DiZO，用于在内存受限的边缘设备上微调大型语言模型。 通过利用多次查询得到的每样本有限差分矩阵估计样本难度和方向一致性，构造信噪比 (SNR) 分数来动态重加权扰动方向，从而显著提升零阶梯度估计的质量。 使用零阶随机向量梯度估计、Rademacher扰动、SNR 重加权、基于样本划分的硬/易样本选择，并在 RoBERTa、OPT、Llama3 等模型上实现前向计算。 在 RoBERTa-Large 的 SuperGLUE 子任务（SST‑2、SST‑5、SNLI、MNLI、RTE、TREC）以及 OPT‑1.3B、Llama3‑8B 的 SuperGLUE 任务上进行实验。 与多种强基线（MeZO、HiZOO、LOZO、PaZO、FZOO、LoRA、prefix 等）在相同查询预算下对比，DiZO 在大多数任务上均实现 1–3% 的准确率提升，且收敛速度大约为同等查询量方法的一半。 对查询数 q 的依赖仍较高，且在极大参数空间下仍需大量前向计算；此外，重加权策略对 α、β 超参数敏感，若设置不当可能失去优势。

---

## 253. PRESAGE: Predictive RErouting for Safe Action GEneration

**arXiv ID:** 2612.14886 | [PDF](https://arxiv.org/pdf/2612.14886v1)

**作者:** Gabriel Peixoto de Carvalho `[一作]` (Osaka University), Takato Horii `[通讯]` (Osaka University)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Diffusion model` `Flow-based Model` `Point Cloud`

提出了一种名为PRESAGE的训练‑free 安全层，用于在冻结的生成式策略（如扩散模型、流匹配模型、VLA模型）下，沿整个机械臂及其抓取物体绕过未知或运动障碍物，保证安全执行。 创新点在于：
• 只需一个单一的控制障碍函数（CBF）规范即可保护整个机械臂和抓取物体；
• 通过在生成时提供柔性引导、在执行时采用基于MPC的安全滤波、或两者结合，实现对整个机械臂的动态重路由；
• 与传统的只针对末端执行或仅在生成阶段修正的安全层不同，PRESAGE在整个动作计划的每一步都施加CBF约束，且预测障碍物运动以提高提前性；
• 对任何生成器（diffusion、flow‑matching、VLA）以及任意机械臂实现无模型依赖，具备广泛适用性。 使用的技术包括：
• 机械臂与障碍物的胶囊（capsule）几何表示，便于快速计算距离与梯度；
• 控制障碍函数（CBF）与其离散时间条件，结合MPC求解（QP）实现安全滤波；
• 在生成阶段的引导/软梯度机制（guidance）对采样过程施加安全势能；
• 线性化约束、滑动变量（slack）与回退求解策略；
• 速度限、边界裁剪（culling）与预测模型（常速预测）等辅助手段；
• 与现有的AEGIS、PACS、SafeDiffuser、SafeFlow、OmniGuide 等安全层对比。 使用的数据集与测试环境包括：
• RoboMimic 采集的演示数据，用于训练冻结的扩散/流匹配策略；
• 由 CMU 机器人手臂模型生成的多链接人手轨迹，用作移动障碍物；
• 通过模拟深度相机和人体追踪器生成的点云与关键点，用于仿真感知；
• SafeLIBERO 与 LIBERO‑Safety 基准，用于评估 VLA 策略；
• 三个工业机械臂（UR5e、KUKA IIWA、Kinova Gen3）与 Panda 机器人，在 pick‑and‑place 与 nut‑assembly 两个任务上进行实验。 在多项对比实验中：
• 对比 AEGIS‑style CBF‑QP、PACs、SafeDiffuser、SafeFlow、OmniGuide 等方法，PRESAGE 在所有基准任务上实现了显著更低的碰撞率（例如 pick‑and‑place 中从 43.6% 降至 0%），并在冻结策略上提升安全成功率至 61.5%（相较于 20.5% 的基线）。
• 对于 VLA 策略，PRESAGE 在 SafeLIBERO 任务中将碰撞率从 68.2% 降至 2.0%，并在自定义场景中将安全成功率从 15.0% 提升至 73.0%。
• 在真实机器人实验中，PRESAGE 在感知误差下仍保持较低碰撞率（约 2–3%）并显著提升安全成功率。
• 其性能主要受制于滑动变量大小与控制时限；在极高速度或多障碍物场景下，碰撞率仍有上升趋势。 局限性与挑战：
• 需要精确的障碍物几何与速度预测；当感知误差或遮挡导致胶囊未完全覆盖真实障碍物时，安全性下降；
• 当障碍物接近速度超过机械臂可行驶范围（即 2 r_safe/Δt）时，滤波器可能找不到满足所有约束的命令，导致滑动变量增加或失败；
• 只对单个机械臂及其抓取物体提供安全保障，对多臂协作或更复杂多体系统的扩展尚未验证；
• 计算量随预测步长与胶囊数增加，虽然已通过裁剪与线性化降低，但在极高频控制或大量障碍物的实时场景中仍可能成为瓶颈；
• 由于只考虑几何间隙（安全间距 r_safe），未对碰撞动力学或关节阻尼等实际安全规范（如 ISO/TS 15066）做完整约束。

---

## 254. RoboEscape: A Physical Escape-Room Benchmark for Diagnosing Dual-System VLAs

**arXiv ID:** 2612.14646 | [PDF](https://arxiv.org/pdf/2612.14646v1)

**作者:** Sungwoong Kim `[一作]` (Seoul National University), Youngjae Yu `[通讯]` (Seoul National University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Benchmark` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Video` `Text` `Tabular`

提出了基于物理逃脱室的双系统机器人评测平台RoboEscape Dojo，能够在同一情境下同时考察规划与执行的性能，并通过模块替换和六维人类评定难度轴实现故障诊断。 创新点在于：①将高层推理与低层动作分离为系统2与系统1，可分别替换；②构建六轴难度评估体系，避免单一成功率掩盖不同挑战；③提供可扩展的Dojo平台，实现任务构建、演示收集、训练与评估的闭环；④实现物理逃脱室场景的图形化生成与验证。 采用了Isaac Sim、ROS 2、LeRobot框架；规划器使用多款VLM（GPT‑6、Claude等）；执行器使用VLA策略（X‑VLA、SmolVLA等）；结合移动机械臂FFW‑SG2进行仿真与实测。 使用的主要数据集包括：14个手工设计的逃脱室场景（含5位操作员评估）、20名问卷评估者的难度打分、以及通过Teleoperation收集的30条演示数据，用于VLA微调。 通过将规划器或执行器替换为参考（oracle）模块，对比学习模型在不同子系统下的成功率。实验表明：VLA执行器在Satellite情境中成功率在43%–73%之间；VLM规划器在Button World可完整逃脱，但在Wizard’s Study仅解决1/5问题，显示规划仍是瓶颈。 局限性包括：①仅覆盖有限的逃脱室结构，难以推广到更广泛任务；②仿真与现实存在差距，实验结果对真实世界的适用性有限；③人类评定的难度轴依赖主观，且不同观测者评分可能不一致；④模块替换仅在特定子系统上给出诊断，无法完全归因失败原因。

---

## 255. On the Physical Emulability of RIS-Assisted Over-the-Air Neural Computation

**arXiv ID:** 2612.15405 | [PDF](https://arxiv.org/pdf/2612.15405v1)

**作者:** Mohamed Seif `[一作]` (Oakland University), Radwa Sultan `[通讯]` (Kennesaw State University)

**关键词:** `Information Theory` `Classification` `Image` `Physics Related`

研究了通过可重构智能表面（RIS）实现的无线物理神经网络（WPNN），并分析了在有限RIS自由度和复线性传播限制下的仿真误差与分类可靠性的关系。 首次从结构兼容性与局部可控性两方面剖析RIS可实现的物理仿真极限，推导了误差缩放法则及基于Lipschitz性质的分类可靠性下界，并揭示噪声限制与仿真限制之间的过渡。 采用复数等价实部表示、Jacobian可控性分析、Lipschitz误差传播、χ²可靠性下界、Rapp模态模拟非线性激活，并通过数值优化RIS相位实现误差最小化。 使用MNIST手写数字数据集进行实验验证。 通过在不同RIS元素数（M）和发射SNR下与数字参考网络以及无RIS基线进行对比，发现M=1024时可达≈95%准确率，M=512时≈87%，而无RIS基线仅靠随机猜测；实验展示了RIS可编程度与计算延迟之间的权衡。 局限性包括：仅考虑单层网络、离线训练、理想信道估计、忽略硬件失真、对多跳/多层架构缺乏分析，并且实现完全局部可控性需大量RIS元素。

---

## 256. OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs

**arXiv ID:** 2612.15217 | [PDF](https://arxiv.org/pdf/2612.15217v1)

**作者:** Gary Hahn `[一作]` (Oak Ridge National Laboratory), Sean Oesch `[通讯]` (Oak Ridge National Laboratory)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

构建了OTKnow基准，测评LLM在无检索条件下对OT设备细节的闭卷召回能力； 首次将闭卷事实检索与oracle‑RAG对照、跨域OT与OT‑邻域设备事实问答相结合； 采用标准问答评测框架、确定性打分器、三轮随机抽样、温度1.0与低/高推理努力设置； 共486条来自保护继电器/电表、PLC、无人机、核安全仪表等设备手册的手工标注问题与oracle段落； 在11种LLM（小型开放权重、中型、前沿）上比较，闭卷准确率低至44–57%（PLC除外）而oracle‑RAG提升至≈90–97%，说明检索是关键； 局限在样本规模有限、跨域不均衡、缺乏人类基准、无实际检索链评估、以及拒绝率受模型门控影响。

---

## 257. QUEST: Quantum-inspired Energy- and AoI-Aware Task Scheduling in Edge-Cloud Continuum

**arXiv ID:** 2612.14582 | [PDF](https://arxiv.org/pdf/2612.14582v1)

**作者:** Abolfazl Younesi `[一作]` (Independent Researcher), Muhammad Shafique `[通讯]` (New York University Abu Dhabi)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Tabular` `Time Series`

提出了面向边缘‑云连续体的多目标任务调度框架 QUEST，联合优化能耗、信息新鲜度（AoI）和资源利用率，并通过分布式执行实现低延迟。 创新点在于将量子启发式算子（QFT、QPE、QAA）嵌入 NSGA‑III，利用量子叠加和纠缠加速搜索，并结合任务导向动态电压频率调节（TODVFS）实现能耗与 AoI 的协同优化。 采用量子启发式遗传算法（QFT、QPE、QAA）、NSGA‑III、多目标约束处理、TODVFS 以及分布式协调机制。 使用 Alibaba 2018 集群追踪数据（1000/2000 任务）以及四个科学工作流（Montage、Inspiral、CyberShake、Epigenomics）进行评估。 与六个最先进基线和经典 NSGA‑III 对比，QUEST 能耗降低 20–40%、平均 AoI 降低约 50%、截止违约率下降约 4 个百分点、最短化完成时间缩短最多 1.5 倍；在控制比较中，量子算子实现了 2–3 倍的收敛加速。 实验规模仅至 50 个边缘节点，算法在更大规模或在线动态负载下的可扩展性及量子启发式算子产生的计算开销尚未完全评估。

---

## 258. Budget-Conditioned Operator Scheduling for Language Model Program Search

**arXiv ID:** 2612.14209 | [PDF](https://arxiv.org/pdf/2612.14209v1)

**作者:** Cai Li `[一作]` (Shenzhen Zhenliang Information Technology Co., Ltd.), fansichi `[通讯]`

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Optimization` `Transformer` `Reinforcement Learning` `Text` `Sequential`

在测试时对程序进行搜索的过程中，本文提出了一种预算条件下的算子调度策略（Budget‑Conditioned Operator Scheduling, BCOS），通过对可用算子（Explore、Reflect、Mutate）在已知资源约束（token、请求、候选数）下进行递归规划，最大化预期的终端公共分数收益； 创新点在于将算子选择与预算消耗耦合在一次有限视野规划中，使用实证分布拟合算子转移与资源成本，并在每一步统一使用终端公共分数目标，避免传统的一步策略或基于UCB的启发式选择； 技术方法包括：1）构建带权重的状态转移分布（基于收集的开发实验数据）；2）使用递归回溯（H=3）规划决策；3）采用公共分数最大化的期望回报函数；4）对资源门槛（token、请求、候选）进行精确估算； 使用的数据集为 LiveCodeBench 代码生成精简集（code_generation_lite）中的 test4、test5、test6 任务；实验还包括对 DeepSeek Flash 和 Qwen4-35B-A3B 两个大型语言模型的调用； 对比方法：BCOS 与一阶（one‑step）策略和 LinUCB 进行配对比较；评估指标为官方通过率的配对差异、95% 任务重抽样区间、配对符号随机化 p 值；实验结果显示 BCOS 在大多数子任务上与一阶策略无显著差异，偶尔在 transport‑fault 受影响任务上略有提升； 局限性包括：1）在公共分数上未能显著提升官方通过率；2）仅对三种算子进行调度，未考虑更丰富的程序编辑操作；3）模型对资源估算的近似可能导致在极端预算下决策失效；4）实验受限于特定模型与数据集，未验证跨模型通用性；5）未评估隐藏测试集的改进效果。

---

## 259. Poppins: Why Move So Many Bytes? Accelerating Serverless LLM Cold Starts with Lossless Compressio

**arXiv ID:** 2612.15109 | [PDF](https://arxiv.org/pdf/2612.15109v1)

**作者:** Tiancheng Hu `[一作]` (Peking University), Tao Xie `[通讯]` (Peking University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Compression` `Transformer` `Large Language Model` `Text`

提出了基于无损压缩的 Serverless LLM 服务器，首次通过压缩模型权重来显著缩短冷启动时间，并构建了完整的多层级加载管线和集群调度机制； 创新点包括：1）引入页面对齐的 split‑plane 检查点格式，既保持压缩率又兼容 GPU 直接 I/O；2）设计双平面异步加载管线和零缓冲原地位移合并；3）开发了抢占式模型切换器，利用已回收的 KV 缓存空间预加载压缩权重；4）构建跨节点的多层级 RDMA 加载与多 GPU 带宽聚合；5）将该技术扩展到 BF16、FP16、FP32、FP8 等多种浮点格式。 核心技术包括：无损熵压缩（rANS）对指数位进行压缩；GPU 加速解压和位合并；GPUDirect Storage (GDS) 直传 SSD 到 GPU；GPUDirect RDMA (GDR) 跨节点传输；NVLink 带宽聚合；多线程双平面读取与解压管线；零缓冲原地位移合并；VMM 页级 KV 回收与预加载；优先级解耦的流调度。 使用了 34 种主流开源 LLM（7B‑74B，BF16 格式）以及两套生产级请求轨迹（ServeGen、Chatbot Arena），并在 40 台 H100 GPU 的 5 节点集群上进行评测。 相较于 vLLM、ServerlessLLM、BlitzScale、Prism 等基线，Cold‑Start 延迟平均提升 1.59×（最高 42.7×）；TTFT 与 TPOT 的 SLO 达成率提升至 5.05× 与 3.79×；集群吞吐率提升 2.18×（ServeGen）/2.51×（Chatbot Arena）；在不同加载层级（SSD、DRAM、RDMA）分别取得 1.73×、1.65×、1.39× 的加速。 局限性包括：1）压缩与解压仅适用于可预先压缩的权重，对动态生成的模型不适用；2）依赖 GPU 高解压吞吐，对低端设备或旧 GPU 可能收益有限；3）实现需要自定义 split‑plane 检查点格式，迁移到现有生态需额外转换工作；4）在极大模型（>80B）或存储容量极限时，压缩比例提升有限；5）多节点 RDMA 受网络带宽与配置影响，网络不佳时收益下降。

---

## 260. Multimodal Intent Modeling in Visual Analytics: Channels, Context, and Interpretation Before and After LLMs

**arXiv ID:** 2612.14499 | [PDF](https://arxiv.org/pdf/2612.14499v1)

**作者:** Dongyu Liu `[一作]` (UC Davis), Yueqiao Chen `[通讯]` (UC Davis)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Multimodality` `Review/Survey Paper`

本文提出了一套跟踪多模态交互中意图解释差距的四问框架，并基于此对115篇系统与研究进行编码与比较，揭示LLM驱动系统在解释、显示与校正方面的优势与不足。 创新点在于：①首次将意图解释差距拆解为四个可编码的问题并系统化；②构建跨时间、跨技术（规则、学习、LLM、代理）的大规模语料库；③总结LLM与传统系统在多模态证据使用、解释显示与校正机制上的差异，形成可操作的研究议程。 采用多模态交互理论、自然语言理解与大型语言模型（GPT‑4、Claude、GPT Astra 6.2等）进行系统分析；使用手工编码与自动化LMM辅助编码的混合方法；并利用现有的视觉分析基准（nvBench 2.0、ChartDialogs等）进行评估。 数据集主要来源于对115篇学术论文、12项基准与3项大规模公开数据集（如nvBench 2.0、ChartDialogs、Quda）的系统性检索与手工抽取；每个系统或研究被编码为意图的四个维度及其可视化反馈与校正方式。 比较方法：对预LLM与LLM两组系统在渠道使用、解释呈现、校正控制和评估参考的覆盖率进行统计；结果显示LLM系统更频繁展示约束与目标，但可编辑的比例略低，且绝大多数研究未在用户看到结果前验证其解释是否符合用户真实意图。 局限性：①编码仅基于公开文献，无法覆盖未记录的实现细节；②对LLM系统的行为推理不足，导致对行为证据的评估不完整；③聚焦于解释与校正，未对系统整体性能（速度、准确性）做量化；④研究群体按技术划分而非时间，可能混淆技术演进与研究方法差异。

---

## 261. ProbeFuse: Probing-Guided Fusion of Functional Modules from Code Pre-Trained Models for Classification Tasks

**arXiv ID:** 2612.14450 | [PDF](https://arxiv.org/pdf/2612.14450v1)

**作者:** Yu Zhao `[一作]` (Nanjing University of Aeronautics and Astronautics), Christoph Treude `[通讯]` (Singapore Management University)

**关键词:** `Software Engineering` `Classification` `Transformer` `Neural Architecture Search` `Supervised Fine-Tuning` `Text`

对多种代码预训练模型进行探测技术划分为词汇、语法、结构三类模块，并利用遗传算法搜索最优模块组合，构建新的融合模型 ProbeFuse，随后在代码克隆检测与技术债务检测两项任务上评估其性能与资源消耗。 创新点：①首次将探测技术与功能模块化相结合，对代码预训练模型按语义层级划分；②采用遗传算法在模块层面进行神经架构搜索，实现跨模型、跨架构的模块融合；③在保持或提升任务性能的同时，实现显著的硬件资源与训练成本节省。 技术手段：探测（Probe）用于识别各层词汇、语法、结构信息；遗传算法（GA）进行模块组合搜索；三层线性连接器（LC/GLC）用于模块间特征映射；标准微调+早停；评估指标包括 F1‑Score、AUC‑PR、MCC、GPU 内存、吞吐量、延迟、存储。 数据集：代码克隆检测使用 BigCloneBench（约173万条样本，Java 代码），技术债务检测使用 Maldonado 等人提供的 GitHub 评论数据集（约3.8万条样本）。 对比方式：与六种完整代码预训练模型（BERT、CodeBERT、StarEncoder、CodeGPT、PolyCoder、CodeGen）在两任务上进行基准对比；同时与最佳功能模块融合、Coding‑Fuse 及三种知识蒸馏方法（Compressor、Avatar、Morph）比较。结果显示 ProbeFuse 在 F1、AUC‑PR、MCC 上普遍优于完整模型，GPU 内存降低 50%+，吞吐量提升 3–4 倍，延迟与存储也有显著改进。 局限性：实验仅覆盖 Java 语言、两类任务，缺乏多语言、多任务及 Encoder‑Decoder 结构的验证；模块划分采用固定三层线性连接器，可能未充分利用模块特性；遗传算法搜索可能未达全局最优；对比主要基于特定数据集，需进一步验证泛化性。

---

## 262. GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering

**arXiv ID:** 2612.14510 | [PDF](https://arxiv.org/pdf/2612.14510v1)

**作者:** Seungjoo Lee `[一作]` (Carnegie Mellon University), Justin Chan `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Retrieval` `Vision Language Model` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Video` `Image` `Text` `Multimodality` `Benchmark`

使用佩戴者的眼动数据挑选关注的物体，追踪这些物体在视线前后产生的多视角帧，生成描述并形成可检索的对象记忆卡，以补充现有场景记忆，为长时第一人称视频问答提供细节证据。 创新点在于：① 以凝视为对象选择的唯一信号，避免手部触碰或全量记录的高成本；② 在凝视时刻之后继续追踪并采集前后视图，形成丰富的多视角记录；③ 将对象记忆设计为插件式卡片，可无缝加入任意现有QA系统，既不修改检索也不改动回答模型。 技术栈包括：眼动追踪器、开放词汇分割模型、视频分割跟踪器、视觉语言模型（生成物体描述）、文本嵌入相似度计算、LLM（如Claude Opus）用于抽取对象查询与验证记录、加权逆序融合检索等。 实验使用 SuperMemory‑VQA 和 EgoLifeQA 两个长时 egocentric 视频 QA 基准；场景字幕采用自动生成（GPT‑5‑mini）或人类叙述版本；记录数据量约 85k‑308k 条，覆盖 86.7% 可查询对象。 通过在 MERIT、WorldMM、Dense Retrieval 等三种主机 QA 系统中插入对象记忆卡进行对比。SuperMemory‑VQA 上提升 4.6–14.6 分（最显著 9.7–29.1 分于视觉回忆），EgoLifeQA 上提升 4.8–16.4 分（尤其实体日志）。同时提升 answerability F1 与证据命中率（6.5–18.1 分）。对比无记忆、仅视频帧、仅场景字幕等基线，显示对象记忆卡带来显著性能提升。 局限性：① 需要眼动追踪硬件，若无眼动数据或佩戴者不注视关键物体，可能漏记；② 对极端遮挡、快速运动等场景下的跟踪依赖度高；③ 记录与描述生成仍需计算资源，且描述可能出现误差；④ 目前以英文为主，对多语言环境适用性待验证；⑤ 依赖外部分割与跟踪模型，若模型性能受限，整体效果受影响。

---

## 263. Probabilistic Time-aligned Tensor Decomposition for Spike Count Data

**arXiv ID:** 2612.14558 | [PDF](https://arxiv.org/pdf/2612.14558v1)

**作者:** Yididiya Y. Nadew `[一作]` (Iowa State University), Christopher John Quinn `[通讯]` (Iowa State University)

**关键词:** `Machine Learning` `Time Series` `Biomedical Data`

提出了一种贝叶斯时序对齐张量分解模型（TATD），能够同时学习神经尖峰计数数据的低秩因子和每个试验的时间扭曲； 创新点在于：①引入基于Kumaraswamy分布的可微非线性时间扭曲函数，能够同时捕获平移、压缩、拉伸等变形；②在时间维度施加Gaussian过程先验实现光滑约束；③通过状态空间表示高效推断，使得计算复杂度从O((KTR)^3)降至O(KTR^3)； 使用了负二项分布似然、Polya-Gamma数据增强、Gaussian过程与状态空间模型、变分EM推断、Adam优化等概率与深度学习技术； 在四个真实神经数据集上验证：老鼠OFC（N=15,K=308,T=600）、猕猴运动皮层（N=96,K=410,T=50）、以及两个额外的动物实验数据；还使用了合成数据验证； 与两种基线（VBGCP和含单一平移的时间扭曲张量分解）以及TATD的若干消融版本比较，采用方差解释率、泊松偏差解释率和留出数据的对数预测密度评估；结果显示TATD在R≥3时在DE/VE上始终优于或与基线持平，尤其在对齐后能显著压缩事件时间波动； 局限在于：①对齐函数仅针对试验整体，未考虑神经元特异性延迟；②在试验长度不等或极端噪声情况下对齐效果可能受限；③模型对超参数（如β分布形状、GP核长度）敏感，需进一步自动化调优。

---

## 264. From Correspondence to Pose: Semantic Canonical Fields for Category-Level Object Pose Estimation

**arXiv ID:** 2612.14750 | [PDF](https://arxiv.org/pdf/2612.14750v1)

**作者:** Yihan Chen `[一作]` (University of Science and Technology of China), Tianzhu Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Image` `Point Cloud`

提出了一种名为Field2Pose的类别级6D目标位姿估计框架，利用训练得到的语义规范场（Semantic Canonical Field，SCF）在对应关系预测和位姿恢复之间保持信息流。 核心创新包括：①在固定的NOCS空间中聚合视觉原型与可靠性信息，形成可查询的SCF；②通过共享投影保留对应关系与证据的一致性；③使用基于场景可靠性的连续配准权重对相机–NOCS对进行加权，得到更稳健的Sim(3)恢复。 技术手段包括：冻结的DINOv2视觉编码器、PointNet++点云编码器、跨注意力查询SCF、共享投影与多头注意力、基于加权Kabsch/Umeyama的可微分位姿估计、以及与尺寸相关的aspect head。 主要在HouseCat6D（10个日常物品类别）和REAL275数据集上进行评估，使用公开的测试分割与Mask R‑CNN检测结果。 与多种基线（VI‑Net、SecondPose、AG‑Pose、SpherePose、SpotPose、GCE‑Pose、DecomPose、MemPose等）相比，Field2Pose在HouseCat6D上取得最高的IoU75以及所有四个角度-距离阈值的mAP，REAL275上也在10°阈值下实现最佳表现。 局限性包括：①SCF需要大量标注训练数据，且每个类别需单独构建；②对极端遮挡或光照变化的鲁棒性仍有限；③虽然单帧推理时间约22.6 ms，但在多物体或高分辨率场景下仍可能成为瓶颈；④当前方法未利用CAD模型或形状重建，可能在细粒度形状差异上表现欠佳。

---

## 265. Price, Don't Erase: An Amplitude Budget That Generalizes Per-Token Normalization

**arXiv ID:** 2612.14305 | [PDF](https://arxiv.org/pdf/2612.14305v1)

**作者:** Meiying Xue `[一作]` (Institute of Synthetic Biology, Shenzhen Institutes of Advanced Technology, Chinese Academy of Sciences), Bing Zhou `[通讯]` (Cellopus AI)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential`

本文提出并验证了一种一参数幅度预算（amplitude budget）机制，解决 Transformer 训练中出现的“注意力sink”问题，并使模型能够在不增加参数、仅略微增加计算开销的前提下支持普通的 per‑tensor INT8 量化。 创新点在于：① 将幅度裁剪从传统的全消除（LayerNorm/RMSNorm）扩展为可调节的一参数预算，使得 A=0 恢复原有的无幅度化；② 通过在读（read）侧对幅度定价，消除了无穷大幅度的激活外点，保持注意力阀值（valve）不变；③ 在 157 个公开 checkpoint 的大规模实验中，系统证明了幅度预算能够显著降低激活极端值，恢复 INT8 量化可行性，并在不牺牲表达能力的前提下提升训练损失。 主要技术包括：自定义的可调幅度预算正则化（AnchorNorm），基于 RMSNorm 的残差写归一化；在 Causal LM 中以 position‑0 为参考点进行幅度限制；使用 per‑tensor 动态量化（W8A8）以及 INT8 GPU kernels 进行量化效果评估；对比 LayerNorm、RMSNorm、写侧归一化、以及基准的残差写归一化等多种归一化方式。 实验数据集：ClimbMix（用于训练），并在公开的多种 LLM checkpoint（包括 Pythia、OLMo、Gemma、Qwen、Mistral、SmolLM 等）上进行对比；验证集采用共享的 10.5M-token 评估集；在不同规模（d8、d12、d16、0.48B、0.78B 等）下进行实验。 与传统 LayerNorm/RMSNorm、写侧归一化等方法相比，AnchorNorm 在 0.48B–0.78B 规模下实现了：① 原生 per‑tensor INT8 量化成功率提升（从 0% 到 70%+），② 训练损失平均下降 0.2–0.5%，③ 表示空间有效秩提升 3–8 倍；同时保持注意力“valve”不变。实验在真实 INT8 GEMM 上验证与仿真一致，显示量化误差显著降低。 局限性包括：① 训练收益仅为 0.2–0.5% 的小幅提升；② 仅针对因果语言模型，方法依赖 position‑0 固定点；③ 需要每个 batch 开始时插入 anchor token，非批量训练时需要额外预处理；④ 对非因果或非语言任务的通用性未验证；⑤ 真实 INT8 推理中速度提升有限，主要体现在误差抑制而非加速；⑥ 需要额外的缓存 L 个标量（相对可忽略的成本）。

---

## 266. Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers

**arXiv ID:** 2612.15491 | [PDF](https://arxiv.org/pdf/2612.15491v1)

**作者:** Yunjae Won `[一作]`, Seong Joon Oh `[通讯]`

**关键词:** `Machine Learning` `Knowledge Distillation` `Transformer` `Large Language Model` `Prompt Engineering` `Contrastive Learning` `Text`

提出一种基于自然语言负向指令的对比蒸馏方法，通过在单一强教师上施加负向指令生成负向策略，从而得到更具任务相关性的奖励，直接训练小型学生模型； 创新点在于：①仅利用单个教师且不需额外RL训练或多模型存储；②通过Steering‑Success Rate（SSR）度量指令的有效性，并在理论与实验上证明SSR越高学生最终性能越好； 使用KL正则化的对比蒸馏框架、Token‑级对数比例奖励、自然语言负向指令、Qwen3 系列大模型、Rao‑Blackwell化梯度估计等技术； 在OpenThoughts数学子集上训练，评估AMC23、AIME24/25、HMMT25等数学推理基准； 与OPD、G‑OPD、Direct‑OPD、OPD²、Self‑Contrast等方法对比；负向指令蒸馏在Qwen3‑1.7B/4B学生上平均提升12–17个百分点准确率，优于所有基线，且收敛更快、更稳定； 局限性：实验仅在数学推理任务上验证，尚未扩展至其他领域；理论分析基于最优策略假设，实际训练有限步，SSR估计难以精确；

---

## 267. When English Says Only "You": Script and Social Register in LLM Generation

**arXiv ID:** 2612.15419 | [PDF](https://arxiv.org/pdf/2612.15419v1)

**作者:** Madhu Sudhan Rao Beesetty `[一作]` (PayPal Inc.), Deepa Batlahalli Shivanna `[通讯]` (University of Fairfax)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本研究在七种语言下，对比了罗马字母写法与本地文字写法对大型语言模型在二次地址形式选择（熟人/敬语）敏感性的影响，使用了八款主流LLM生成242条英语消息框架，得到约81,000条输出。 创新点在于首次系统性评估罗马化是否能通过写法提示改变模型对社交情境的地址注册感知，并利用预注册设计、差分法与bootstrap等统计方法验证假设；同时结合LLM内部“审稿人”与人工校准对比，探讨罗马化与正式性之间的关联。 主要技术包括：多模型交叉实验、基于提示的脚本指令、差分差分（difference‑in‑differences）分析、10,000次bootstrap、序数回归与交叉验证；同时使用LLM自评审标签与人工标注进行可靠性评估。 使用的数据集为：242条自制英语消息框架、七种目标语言（印地语、泰卢固语、卡纳达语、乌尔都语、孟加拉语、俄语、日语）对应的罗马化与本地文字版本，共81,312条生成结果；部分输出已进行人工校准（印度语、孟加拉语）。 比较方法为在不同社交情境（无、敬语、熟人）与脚本类型之间计算注册敏感度差异（δ）和平均注册水平变化；结果显示罗马化在所有语言中平均偏向熟人地址，但仅印地语在罗马化时敏感度上升，其他语言无显著变化。 主要局限包括：评估依赖LLM自评审标签，人工验证不完整；罗马化提示与友好语境提示共混，难以分离其效应；不同语言注册尺度不完全对齐；样本框架为实验构造，缺乏自然对话；模型版本与提示温度未统一控制，导致结果可重现性受限。

---

## 268. Are Cross-View Object Geo-Localization Models Really Grounding the Target?

**arXiv ID:** 2612.15088 | [PDF](https://arxiv.org/pdf/2612.15088v1)

**作者:** Bo Lv `[一作]`, Yingying Zhu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Point Cloud`

本文首先发现并系统诊断了跨视图目标地理定位（CVOGL）中存在的任务级推理捷径，并提出了通过输入干预与差分学习（FCDL）来缓解该问题； 创新点在于引入标准化的一步诊断协议和Shortcut Retention Rate（SR）指标来量化捷径；分析了空间偏差与目标多样性对捷径的影响；并提出FCDL差分学习机制，显著提升模型对目标指定信息的依赖； 采用输入干预（用全1张量替换查询图像或点提示）、事实-对照样本构造、差分置信度学习（交叉熵）等技术，并在多种跨视图网络上实现； 使用了CVOGL、CMLocation（V1/V2）、VIGOR‑Building、CMA‑Loc等四个主流基准数据集； 通过对Acc@50和SR的双重评价，对9种基线模型进行比较；实验表明FCDL在多数情况下大幅降低SR，同时保持或提升Acc@50，尽管不同干预下的改善幅度不均衡； 局限性在于FCDL仍无法完全消除所有捷径，且在某些干预条件下准确率可能下降；训练过程需额外的对照样本与超参调优；最终需更完善的监督与数据平衡才能彻底解决问题。

---

## 269. Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope

**arXiv ID:** 2612.14202 | [PDF](https://arxiv.org/pdf/2612.14202v1)

**作者:** Minghao Gan `[一作]` (University of Hong Kong), Shinan Liu `[通讯]` (University of Hong Kong)

**关键词:** `Operating Systems` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出 Allotrope——一层统一的混合精度 KV 缓存策略层，能够在现有 LLM 服务器（如 vLLM、SGLang）中无缝支持多种动态压缩策略，提升内存利用率与推理吞吐量。 创新点在于：①将所有混合精度策略统一归纳为四维（位置、层、头、头内）格式抽象；②设计基于 slab 的可共享 KV 内存池和虚拟页表，实现不同精度页在同一池中动态分配；③构建可组合的注意力后端，既复用 FlashAttention/FlashInfer 等原生库，又通过查询感知双路径消融非原生格式的计算成本；④通过薄适配层将此统一后端接入多种引擎，避免每种策略单独重构后端。 采用的技术包括：格式抽象与 observe/convert 原语、统一 slab 存储与虚拟页表、可组合注意力包装器、查询感知双路径消费者、异步策略前端、Thin Engine Adapter、CUDA 编程与 NVIDIA Tensor Core 优化。 使用的数据集与工作负载包括：多轮 Codex SWE‑bench（上千个多轮对话、最大 64K token）、BFCL‑v3、LongBench、Qwen3‑32B、Llama‑3.3‑70B、Gemma‑3‑27B、Qwen3‑30B‑A3B‑FP8 等多模型、不同架构（dense、MoE、SWA）以及两套 GPU 试验平台（H100‑Cluster、PRO6000‑Workstation）。 与基准 vLLM（BF16、FP8）和 SGLang 的原生实现进行对比；对九种主流混合精度策略进行评估。Allotrope 在 H100 上可达 3.81× 的吞吐量提升，90% SLO 下请求率提升 1.84×；P90 TTFT 与 TPOT 分别缩短多达 53.2× 与 6.05×。在单 GPU、单轮推理实验中，Allotrope 也比原始实现高 7.2–46.4× 的吞吐量并显著降低 P90 延迟。 限制包括：仍需为新引擎或新版本 FlashAttention 等库维护适配层；部分极低精度策略（如 Cocktail）在特定模型或任务上效果不如预期；设计复杂度较高，调优 slab 大小和阈值 q* 需离线计算；未与多层 offloading 结合，无法进一步扩展 HBM 之外的容量。

---

## 270. Atosek: Visual-Inertial Tracking of Anonymous LED Constellations with Sub-Centimeter Accuracy

**arXiv ID:** 2612.15245 | [PDF](https://arxiv.org/pdf/2612.15245v1)

**作者:** Nikita Karpuks `[一作]` (Technical University Of Munich), Daniel Cremers `[通讯]` (Technical University Of Munich)

**关键词:** `Robotics` `Pose Estimation` `Object Tracking` `Simultaneous Localization and Mapping` `Video` `Time Series`

提出了一种基于多摄像头与IMU的视觉-惯性追踪方法Atosek，用于在VR头盔摄像头上追踪两只匿名LED控制器，并公开了相关数据集。 创新点包括：①利用IMU预测来提前限制对应搜索并拒绝不合理姿态；②在多摄像头环境下对姿态进行联合优化；③在未给定LED对应关系时，通过可见性、局部几何与IMU先验快速排除错误假设；④发布首个公开的多摄像头+IMU LED跟踪数据集。 主要技术：多摄像头Blob检测（自适应阈值+峰值分割）、P3P + RANSAC姿态估计、基于可见性和局部邻域的候选剔除、IMU预积分与运动约束、HUBER加权多相机联合优化、误差阈值验证与异常剔除。 使用公开的HP Reverb G2头盔与两只控制器在四个全局快门鱼眼摄像头+IMU的同步录制数据，配合OptiTrack 16摄像头的毫米级运动捕捉标定数据，共8个序列（约84k帧）。 与基线方法（单相机P3P+预测匹配）以及多种组件级消融进行比较，Atosek在所有序列中实现了平均5.2 mm的位姿误差、1.22°的角误差，93%召回率，P95位置误差仅为11.3 mm，误差分布与基线相比大幅下降。 局限性：在强遮挡或极快手部运动（Walk Hard）下仍出现跟踪中断；对光照、反射及LED发光角度变化的鲁棒性受限；需要高精度标定；对IMU误差/漂移的处理仍可进一步改进。

---

## 271. Geometric Signatures of Compounding Error in Sequential Recommendation

**arXiv ID:** 2612.14596 | [PDF](https://arxiv.org/pdf/2612.14596v1)

**作者:** Pervez Shaik `[一作]` `[通讯]` (Independent Researcher), Pervez Shaik (Independent Researcher)

**关键词:** `Information Retrieval` `Recommendation System` `Transformer` `Text` `Sequential`

对顺序推荐器进行反事实替换实验，追踪模型隐藏状态轨迹，研究误差累积如何改变隐藏空间几何。 提出将奥利维耶–里奇曲率扩展到轨迹级别，用以衡量起始上下文的未来状态分布扩散，并结合弯曲能量、直线度、自然度和偏离比等几何诊断分析误差扩散的几何特征。 使用自注意力的 SASRec 模型，执行教师强制与自回归两种后续策略，计算欧氏距离、弯曲能量、直线度、自然度、偏离比，并通过 Wasserstein‑1 距离与熵正则化的最优传输实现轨迹曲率计算。 在 Amazon Reviews 2023 数据集的三类子集：视频游戏、电影与电视、汽车上进行实验。 通过比较隐藏状态距离、检索命中率和曲率分布，发现自回归续写轨迹保持更高的误差分离、检索准确率下降、更直的路径且平均曲率为负，表明误差扩散导致未来分布更分散。 曲率在单个轨迹上的预测能力有限，利用曲率或偏离比进行训练或干预并未显著提升检索效果；在超曲空间下的切空间近似可能导致曲率极端负值；结果在不同域间差异显著，因果关系尚未得到验证。

---

## 272. 3D Convolutional Neural Network Fusion Model for Lung Nodule Detection

**arXiv ID:** 2612.14216 | [PDF](https://arxiv.org/pdf/2612.14216v1)

**作者:** Yejin Chen `[一作]` (Huiying Medical Technology Co Ltd), Songzeng Fan `[通讯]` (Huiying Medical Technology Co Ltd)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Biomedical Data` `Computed Tomography`

开发了一种基于3D卷积神经网络的肺结节检测融合模型，利用四种先进目标检测器（RetinaNet、Faster R-CNN+、Mask R-CNN、Retina U-Net）预测结节位置，并通过Group Prediction-box Suppression进行结果融合。 提出了Group Prediction-box Suppression（GPS）融合算法，取代传统NMS，按IoU聚类后使用加权平均坐标与置信度合并；同时将多种检测器在肺CT预处理后的3D卷积框架中并行使用。 3D CNN、FPN骨干网络、四种目标检测器、IoU聚类与加权平均融合、批量归一化与Xavier初始化、CT图像预处理（阈值分割、膨胀、重采样、窗口裁剪）、交叉验证训练。 公开的LUNA16（LIDC-IDRI子集）肺结节CT扫描数据集。 在LUNA16挑战的FROC指标上，融合模型在10折交叉验证中取得0.9513的FROC分数，超过官方排行榜第一名（0.951），并在1–8 FP/scan处达到90%~97%的召回率。 尚未加入误检降低模块，且对恶性/良性结节的诊断与分级未覆盖；模型对训练数据量依赖较大，未验证在更大规模或不同扫描参数下的泛化能力。

---

## 273. CHOP: Convex Hierarchies for Optimal Partitioning

**arXiv ID:** 2612.13862 | [PDF](https://arxiv.org/pdf/2612.13862v1)

**作者:** Mehdi Safaee `[一作]` (University Of British Columbia), Leonid Sigal `[通讯]` (University Of British Columbia)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Computational Efficiency` `Convolutional Neural Network` `Contrastive Learning` `Mesh` `Point Cloud` `Benchmark`

提出一种快速且精确的凸分解方法（LC‑DC）以及训练好的网络（LC‑Net），能够在给定部件数的预算下生成最小“最差部件凸度”的凸分解。 创新点：① 先用可视性特征场将形状划分为少量可凸化原子，再进行自底向上合并得到完整层次；② 在该层次上用动态规划精确选择部件，确保预算在形状最难以逼近的区域得到最优分配；③ 通过自适应拟合特征场避免训练数据依赖，配合网络实现“直接分解”并大幅提升速度。 主要技术包括：可视性特征场的线性对比学习；k‑means 进行可视性驱动的分割；基于点集估计凸包误差的合并；动态规划选取最优分割；以及 3D U‑Net + 位置注意力的 LC‑Net 网络。 使用 HY3D‑Bench（86k 形状）和 7.3k 结构化可知凸部件的程序化形状进行网络训练；评估基准为 V‑HACD（61 个测试形状）和 PartObjaverse‑Tiny（176 个多部件物体）。 与 LCD、CoACD、V‑HACD、VisACD、HACD、HCA 等传统或学习型方法对比，LC‑DC 在所有部件数上均取得最低的 worst‑part concavity，误差提升 23–46%，同时保持或降低重构误差；LC‑Net 在每个形状的分解时间仅为 0.1–1 秒，速度比现有方法快 1–2 个数量级，精度与 LC‑DC 相近。 局限性：主要耗时在层次构建与动态规划上，导致在线实时分解仍较慢；需要可定义内外的网格，非闭合或薄壁形状需先做水密处理；网络的 greedy 合并仍无法完全替代层次精确选择，未来需要在网络中直接学习分配预算。

---

## 274. StreamST: Real-Time Streaming Space-Time Video Super-Resolution with Diffusion Models

**arXiv ID:** 2612.14373 | [PDF](https://arxiv.org/pdf/2612.14373v1)

**作者:** Peilin Sun `[一作]` (Nanjing University), Weihua Luo `[通讯]` (Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Transformer` `Diffusion model` `Video`

提出StreamST，一种基于扩散模型的实时流式空间-时间视频超分辨率（STVSR）框架，能够在保持高感知质量的同时完成1080p输出与48FPS帧率； 1）首次将单步扩散模型应用于实时STVSR；2）引入块因果建模实现连续流式推理；3）设计滚动参考记忆（RRM）和图像先验蒸馏（IPD）两种机制，分别利用参考帧和图像SR教师的空间先验提升细节恢复与一致性； 使用视频扩散模型（DiT）+轻量VAE、block‑causal attention、滚动参考记忆、图像先验蒸馏、RIFE两帧插值、三阶段分离训练（latent, pixel‑space, joint），并通过分布匹配实现教师-学生蒸馏； 训练集：UDM10、YouHQ40、RealVSR、VideoLQ；补充训练数据：HQ‑VSR、UltraVideo、DIV2K、Real‑ESRGAN降解合成；测试集覆盖上述四大公开基准； 与VEnhancer、OSDEnhancer、SwiftVR+RIFE等多种方法进行定量与定性对比；在感知指标（CLIPIQA、NIQE、MUSIQ、DOVER）上取得最优或近似最优；实时吞吐28.75 input FPS，1080p输出48FPS，速度是FlashVSR+SPEED的3.7×，OSDEnhancer的40.3×； 仍受限于对参考帧的依赖与先验蒸馏的效果，难以完全避免高动态场景的纹理失真；单步扩散模型推理成本较高，对硬件资源要求较大；未针对极低分辨率/极低帧率或极度压缩视频的性能做进一步验证；

---

## 275. LigerMoE: Efficient Expert Parallelism via Warp-Specialized Communication-Compute Fusion

**arXiv ID:** 2612.13720 | [PDF](https://arxiv.org/pdf/2612.13720v1)

**作者:** Jari Kolehmainen `[一作]` (LinkedIn Inc), Yiming Yue `[通讯]` (LinkedIn Inc)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

实现了一套持久化融合的专家并行MoE前向和后向内核，能够在CUDA Graph环境下无需预设token容量并最大化SM利用率。 核心创新点是：① 在每个CTA内部进行warp级别的通信与计算融合，② 使用一侧RDMA（NVSHMEM）实现无对等协同，③ 通过单一持久化内核完成完整前向与后向，显著降低核启动与缓冲开销。 采用的技术包括 warp specialization、NVSHMEM RDMA、CUDA Graph、TMA、WGMMA/UMMA、远程内存访问、分块排序、共享内存调度、以及 TensorCore 指令集。 主要实验数据集为 Qwen3‑30B‑A3B、Mixtral‑8x7B 以及 OpenWebText（用于 Megatron 训练对比）。 在 Hopper、Blackwell 与 H100 GPU 上与 FlashMoE、Comet、DeepEP、Transformer Engine 等前沿实现对比：前向吞吐率分别提升 35%（8×H200）和 129%（8×B200）；后向提升 4%/58%；在 8×H100 上训练 step 时间缩短 57%，最终交叉熵损失比 Megatron 降低 5%。 局限性：对小规模模型或低计算负载场景提升不明显；需要 NVSHMEM 支持，硬件与网络拓扑依赖强；实现主要针对专家并行模式，其他并行策略适配受限。

---

## 276. PIKA: A Physics-Informed Koopman Autoencoder for Glacier Mass Balance Forecasting

**arXiv ID:** 2612.13758 | [PDF](https://arxiv.org/pdf/2612.13758v1)

**作者:** Hardik Iyer `[一作]` (SVKM's Dwarkadas J. Sanghvi College of Engineering), Ying-Jung Chen `[通讯]` (Georgia Institute of Technology)

**通讯引用:** 49 | [OpenAlex ID](https://openalex.org/A5072433535)

**关键词:** `Machine Learning` `Auto Encoder` `Time Series` `Tabular` `Sequential` `Physics Related`

本文提出了一种轻量化、无影像的物理信息 Koopman 自动编码器 PIKA，用于从历史观测、气候变量和冰川属性预测未来五年的冰川质量平衡。 创新点在于将可约束的 Koopman 运算与线性可约束的潜在状态结合，获得可解释的约3.5年记忆时尺度，并在仅5,852参数的模型下实现与大约9倍参数的 LSTM 同等性能。 采用物理信息的 Koopman 自动编码器架构，包含 MLP 编码器、线性 Koopman 变换、GELU 控制网络、残差解码器、温度指数正则化及分位数置信区间校准。 使用世界冰川监测服务（WGMS）记录、RGI 6.0 地理属性、ERA5‑Land 重新分析气候数据，以及 Open‑Meteo 补充数据，共计 121 冰川、5,033 年度记录。 在三阶评估（IID、OOD、LORO）下，PIKA 在分布内的 RMSE 为 0.845 ± 0.046 m w.e.，仅比 LSTM 稍逊但参数数为其 1/9；在 OOD 和 LORO 的迁移测试中表现相当，且提供了经过合成校准的可信区间。 主要限制是数据稀疏性（仅 121 冰川、缺乏高纬度和热带冰川）、粗网格气候输入、估计调查时间以及对未来气候已知的假设，导致区间宽度大且外推性尚未充分验证。

---

## 277. X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents

**arXiv ID:** 2612.14829 | [PDF](https://arxiv.org/pdf/2612.14829v1)

**作者:** Hengtao Wu `[一作]` (Shanghai Jiao Tong University), Xie Chen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Sound` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Audio` `Text` `Multimodality` `Benchmark`

提出 X-Live 全双工语音代理系统，前端采用行动门控双分支 LLM，可在实时对话中并行生成自然语言回复与工具调用，并配合异步后台任务运行。 创新点在于：①将对话生成与工具控制在同一前端模型内部拆分为并行分支，避免互相干扰；②使用轻量化行动门控预测当前动作并注入共享动作嵌入，实现两条分支的同步与独立解码；③构造 AsyncVoiceBench 评估长时间异步任务与对话协同的基准。 技术包括：基于 Qwen3-30B 的 LoRA 微调与强化学习训练、行动门控与动作嵌入、共享语义骨干 + 双分支 LoRA、vLLM 级联解码、异步任务运行时、语音识别、TTS、转录评测等。 数据集与基准：使用 Full‑Duplex‑Bench v3（100 个对话场景）和新建的 AsyncVoiceBench（100 个多轮、异步任务场景），并对模型输出进行 GPT‑5.2 与人工听评。 与闭源系统 GPT‑Realtime 及多款开源系统（Gander、Ultravox 等）对比，X‑Live Dual 在 Full‑Duplex‑Bench 上 ToolSel/ArgAcc/Pass@1 均达或超过 GPT‑Realtime；在 AsyncVoiceBench 上 Pass@1、自然度、回复质量显著提升（如 Pass@1 从 0.23 提升至 0.47，Natural 0.618）。 局限性：依赖分层语音管线，整体延迟与鲁棒性受每个模块影响；双分支设计未在端到端语音模型中验证；仅在 Qwen3 等单一 LLM 结构上实验，跨模型/规模的泛化未知；AsyncVoiceBench 目前仅英文，缺乏多语言覆盖。

---

## 278. Hierarchical Central Pattern Generators for Zero-Shot Multi-Task Transfer of Evolved Morphologies and Controllers

**arXiv ID:** 2612.14470 | [PDF](https://arxiv.org/pdf/2612.14470v1)

**作者:** Kevin Godin-Dubois `[一作]`, Anil Yaman `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Ordinary Differential Equation`

提出了一种基于中央模式发生器（CPG）的三层层次化控制架构，并通过一种两参数调制模块（α、β）实现了在进化得到的对称机器人形态上对多任务的零样本迁移； 创新点在于：1）将高维CPG输出压缩为两维可解释参数，显著简化了任务级控制；2）通过强制形态与行为对称性实现了跨任务的可迁移性；3）将进化的开环低层控制器与任务特定的高层策略相结合，形成通用框架；4）在仿真与真实硬件上验证了多任务与人机交互的可行性； 采用进化算法（NSGA-II+CPPN）、MuJoCo 仿真、中央模式发生器、AB‑CPG调制、内循环学习（RevDEknn）、Raspberry Pi 4 + 3D 打印硬件； 主要使用自构建的九项基准任务集（路径跟随、障碍规避、抓取、搬运、停车等），以及在真实硬件上的实验场景；未使用公开数据集； 与仅前进运动、方向/遵从性训练以及固定形态（蜘蛛、蚂蚁、Gymnasium ant、Unitree Go1）进行对比。实验显示 9/10 复制在大多数任务上成功，前进运动和障碍规避任务耗时低；携带和停车任务表现较弱；硬件实验中，控制器的行为与仿真相近，证明了良好的现实迁移； 局限性包括：1）对双侧对称形态的依赖，非对称形态导致泛化失败；2）过度依赖前进运动训练，导致对需要反向或复杂动力学任务的适应性不足；3）高层策略仍需手工设计，缺乏通用自动规划；4）在高度噪声或不确定的真实环境中，控制精度受限；

---

## 279. Phycoder: Physical Coding Model via Efficient Reinforcement Learning for Generalizable and Native Robot-Use

**arXiv ID:** 2612.15470 | [PDF](https://arxiv.org/pdf/2612.15470v1)

**作者:** Xvyuan Liu `[一作]`, Yong Li `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Image` `Text` `Multimodality`

提出一种将通用视觉‑语言模型直接转化为机器人执行代理的物理编码模型Phycoder，并通过全新RL框架SPARK实现无演示、无3D工具、无手工课程的端到端训练； 核心创新包括：①在每个回合只保留当前RGB视图和已验证的执行回执，形成O(1)上下文；②引入物理编码动作块，将6‑DoF轨迹一次性生成；③在RL阶段采用状态对齐的SA‑HDPO、50/50思考‑动作梯度平衡及前沿自回放，解决多分支轨迹的信用失衡与长周期训练瓶颈； 技术手段主要是：基于大型预训练VLM（Qwen3.8‑27B）进行自回归生成；SPARK框架实现的SA‑HDPO、TAD、前沿采样、异步队列；利用离线模拟器反馈（RGB+机器人位姿）进行二元奖励学习； 使用LIBERO 40任务套件（Spatial、Object、Goal、Long），并在LIBERO‑Pro、LIBERO‑Plus做零样本外推； 与先前的PEAR（同一Base模型）对比，Phycoder在LIBERO总体得分从74.4%提升至75.0%，在LIBERO‑Pro达到79.3%对比PEAR 68.9%，在LIBERO‑Plus达72.5%对比PEAR 62.2%；训练耗时从约33k H100 GPU‑hours降至3.1k H100 GPU‑hours（>10×计算压缩），平均episode长度从≈PEAR_ROUNDS_MEAN压缩至≈MARKORL_BEST_ROUNDS（≈6.8×加速）。 局限性：依赖离线模拟器的二元奖励，现实机器人部署时可能面临视觉噪声与动力学误差；缺乏跨任务的强泛化机制；模型仍受限于预训练VLM的视觉与语言能力，未能覆盖更复杂的物理交互或多机器人协作。

---

## 280. Understanding the Effectiveness and Limitations of Resource-Aware Routing in LLM Serving

**arXiv ID:** 2612.13943 | [PDF](https://arxiv.org/pdf/2612.13943v1)

**作者:** Srinivasan Subramanian `[一作]` `[通讯]` (Kennesaw State University), Srinivasan Subramanian (Kennesaw State University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

研究了分布式大语言模型推理服务中加入外部CPU压力测量的路由决策对尾延迟的影响，构建并评估了PressureCache实验框架。 创新点在于将操作系统级资源压力（CPU、内存、GPU）与KV缓存局部性和推理负载结合，设计了压力门控与压力惩罚机制，并系统分析其对路由行为和尾延迟的作用。 采用vLLM+Apptainer容器、Slurm作业调度、Linux Pressure Stall Information等操作系统度量，结合统计重采样（bootstrap）和sign-test等方法，对路由决策与延迟进行量化。 使用合成可重复前缀请求工作负载（32前缀组），在Qwen2.5-7B、Qwen2.5-32B、Mistral-7B三种模型上进行实验。 通过四组对照实验比较无争用与CPU争用下的P95服务延迟，使用引导抽样95%置信区间和精确sign-test判定显著性；仅在Qwen2.5-7B的到达请求负载估计路由下实现了统计显著的延迟下降，其余对比未达标。 局限性包括：实验仅在单节点两GPU、两实例、合成前缀工作负载、CPU争用场景；未验证GPU/内存争用、多节点部署或真实生产流量；等价路由策略的独立执行显示显著执行变异，难以归因至路由或资源测量。

---

## 281. FAIRER: False-Negative Mining with Representation-based Classifiers and Raw-signal Priors for Multi-sensor Time Series Contrastive Learning

**arXiv ID:** 2612.15171 | [PDF](https://arxiv.org/pdf/2612.15171v1)

**作者:** Mengyu Huang `[一作]` (Chalmers University of Technology and University of Gothenburg), Selpi `[通讯]` (Chalmers University of Technology and University of Gothenburg)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Contrastive Learning` `Time Series` `Biomedical Data`

提出了FAIRER框架，用于多传感器时间序列中对时序、内传感器和互传感器对比学习的误负样本（false negative）挖掘与吸引，采用二分类器与原始信号先验的共识机制降低误吸引风险。 创新点在于：①结合表示层的二分类器和基于原始信号的GMM先验实现低风险共识式误负样本选择；②使用不同对比模块（时序、内传感器、互传感器）训练专属分类器；③通过对比学习热身阶段实现稳定的误负挖掘。 技术包括：自监督对比学习（InfoNCE）、多层感知器二分类器、原始信号统计（log‑RMS、差分）提取、单维高斯混合模型（GMM）先验、共识式误负选择与加权吸引。 使用了三大多传感器时间序列数据集：SleepEDFx（EEG、EOG）、UCI‑HAR（加速度、角速度）、PAMAP2（多传感器加速度与角速度）。 与全监督、无误负处理的基线、以及多种自监督方法（FOCAL、CroSSL、TS‑GAC、SimCLR、TS2Vec等）以及专门的误负处理方法（DCL、IFND、SoftCLT、StatioCL等）比较。FAIRER在所有数据集上均取得最高的平均准确率和宏F1，甚至在UCI‑HAR上与全监督模型相当。 局限性在于共识式保守策略可能错过模糊或与硬负样本混淆的误负样本，且目前仅在两传感器设置下验证，三传感器扩展仍需进一步探索。

---

## 282. Steer-S1: Scaling World-Action Models via Steerability Pretraining

**arXiv ID:** 2612.15277 | [PDF](https://arxiv.org/pdf/2612.15277v1)

**作者:** Hanyang Yu `[一作]` (Hong Kong University of Science and Technology), Ping Tan `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Mixture of Experts` `Image` `Video` `Text` `Multimodality` `Benchmark`

预训练一个世界-动作模型 Steer‑S1，使其能够在无指导下独立完成操控，并能根据 VLM 提供的语言子任务、目标框和图像轨迹进行引导。 创新点包括：① Steerability Pretraining 将空间指导嵌入预训练目标，让模型同时学习操控与指导跟随；② Guidance Progress Modeling (GPM) 在未来帧中显式标注目标盒子和剩余轨迹，以监督指导进度；③ 两系统框架：VLM 作为高层规划器，Steer‑S1 负责底层执行。 使用 MoT 架构（Wan2.2‑TI2V‑5B 视觉骨干 + 动作专家），流匹配训练目标、指导遮蔽、后期指导增强、TCP 统一表示、未来视频预测等技术。 构建了 6,500 小时的 SteerData 数据集，来源于 InternData‑A1、DROID、XDOF、AgiBot World 2026、MimicGen 以及自采集演示，数据包含子任务描述、目标框、2D 轨迹等。 在 RoboTwin 2.0、RoboDojo、XTrainer2 等基准上与 UniWAM、OpenWAM‑α、π₀.₅、FastWAM 等方法对比；在 C2R 下指导提升约 13.8 个百分点；在 RoboDojo 上 S2+S1 相比直接 VLM 控制成功率提升约 15%，VLM token 消耗降低 96%，平均时间缩短 22 倍；在实地实验中 S1 在 Clean/Hard 条件下分别取得约 90%/80% 成功率。 局限性：对稀有动作的泛化仍有限；每次 VLM 调用导致约 4 秒延迟，影响实时性；需要更广泛的物理交互覆盖以提升鲁棒性；缺乏自动路由器决定何时请求指导。

---

## 283. UniIO: Unified Cross-Platform Inertial Odometry via Self-Supervised Motion Representation Learning

**arXiv ID:** 2612.15125 | [PDF](https://arxiv.org/pdf/2612.15125v1)

**作者:** Yuexin Mu `[一作]` (Hong Kong University of Science and Technology), Changhao Chen `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Autonomous Driving` `Transformer` `Simultaneous Localization and Mapping` `Time Series` `Sequential` `Tabular`

通过自监督掩码重构预训练学习跨平台可迁移的运动表征，并使用统一的概率速度回归头和协方差交叉历史滤波，实现单一模型在多种不同平台（车辆、机器人、无人机、行人等）上的惯性里程计估计。 1) 自监督掩码重构预训练使得模型获得跨平台可迁移的运动表征；2) 统一的概率速度回归头消除平台特定模块；3) 协方差交叉融合机制在不假设误差独立的情况下改进速度估计。 Transformer 编码器/解码器、随机+连续掩码自监督重构、CRPS 分布损失、协方差交叉过滤、无监督预训练+有监督微调。 TLIO、MIPO、GrandTour、Humanoid、TartanIMU（包含车、狗、无人机、人类等子集）。 与多种基线（AI‑IMU、RoNIN、TLIO、AirIO、TartanIMU、X‑IONet）在AVE和ATE两项指标上对比，UniIO在所有数据集上均取得最低误差，平均降低41.5% AVE、31.4% ATE。 依赖预训练与标注数据融合，极端动态或非标准平台的泛化尚未充分验证，历史滤波仍假设误差二阶矩可界定，且未对实时性与算力需求做深入评估。

---

## 284. Assessment of VIGIL Care, a Rule-Based Computerized System to Support the Nursing Process: A Randomized Controlled Trial

**arXiv ID:** 2612.15019 | [PDF](https://arxiv.org/pdf/2612.15019v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 285. Target-Conditioned Spatial Audio Reasoning in Multi-Event Scenes

**arXiv ID:** 2612.14905 | [PDF](https://arxiv.org/pdf/2612.14905v1)

**作者:** Yongqiang Chen `[一作]` (University of Surrey), Wenwu Wang `[通讯]` (University of Surrey)

**关键词:** `Sound` `Recognition` `Transformer` `Supervised Fine-Tuning` `Audio` `Text` `Benchmark`

提出了针对多事件场景的目标条件空间问答任务TC‑SpARQ，并设计了SMOSS‑Audio模型，在混合双耳录音中提取并利用目标事件的空间特征完成问答。 创新点包括：① 目标条件空间编码器（Event‑Conditioned Spatial Encoder）与Evidence‑Aware FiLM融合，能够在干扰源存在时区分目标与干扰；② TC‑SpARQ数据集，覆盖静态/动态空间推理、缺失目标查询、三干扰者泛化；③ 将空间特征注入大型音频‑语言模型（MOSS‑Audio），实现端到端空间推理。 技术手段：双耳声学前端（log‑mel + ILD/IPD）、ResNet2D+FiLM+Conformer、CLAP文本编码、EA‑FiLM条件化、LoRA微调、多视角呈现（present/absent）以及对比实验（Zero‑Audio、Zero‑Spatial、Choice‑Permutation）等。 使用TC‑SpARQ（训练/验证/测试共约1.47万场景，含0/1/2/3干扰者）以及基于ESC‑50的外部未见事件诊断数据集（1,200问答）。数据来源为AudioSet、BRIR、HRTF、Pyroomacoustics合成。 与基线对比：MOSS‑Audio、MOSS‑Audio+LoRA、BAT、TQ‑SEL、SELDnet等；SMOSS‑Audio在Test上达77.18%宏观准确率，Test‑3Intf 63.74%，ESC‑50未见事件 68.67%，均显著高于其他模型；对比实验表明提升主要源自可靠的音频‑空间证据而非语言偏置。 局限性：在干扰更严重的三干扰者场景下准确率仍下降（≈12% FNR），对极细粒度空间任务（如8‑way方向）尚有提升空间；模型依赖于预训练的语音/声学编码器，若跨域场景或未见音频特征可能表现受限。

---

## 286. Local Block Instance Normalization

**arXiv ID:** 2612.14060 | [PDF](https://arxiv.org/pdf/2612.14060v1)

**作者:** Arpit Rai `[一作]` `[通讯]` (DPDGroup UK), Arpit Rai (DPDGroup UK)

**关键词:** `Computer Vision and Pattern Recognition` `Convolutional Neural Network` `Image`

提出了一种新的局部块实例归一化（LBIN）方法，用滑动窗口在特征图中计算局部均值和均方差（改用平均绝对偏差），以提升CNN对非均匀风格变化、噪声和对抗攻击的鲁棒性。 创新点在于将实例归一化与批归一化通过可学习门控机制融合，并在局部区域使用均值绝对偏差代替标准差，从而实现空间自适应归一化并降低对异常值的敏感度。 使用TensorFlow实现LBIN层，结合滑动窗口均值池化、均方差/均值绝对偏差计算、门控权重学习以及传统的批归一化更新机制。 在CIFAR‑10/100、ImageNet、Pascal VOC 2007等公开数据集上进行评估。 与BN、IN、GN、BIN等基线方法对比，LBIN在CIFAR‑10‑C、CIFAR‑100‑C等10种噪声/模糊扰动下的平均误差（mCE）降低约0.73（相对BN 51.1%提升），在PGD/FGSM/ C&W 对抗攻击中误差提升可达29.45%及更高的抗攻击成功率。 局部块归一化的计算和内存开销较大，尤其在大特征图或多通道情况下，需权衡块大小与性能。

---

## 287. Constant-Time Dynamic Dictionaries Need Randomness

**arXiv ID:** 2612.15100 | [PDF](https://arxiv.org/pdf/2612.15100v1)

**作者:** Sorrachai Yingchareonthawornchai `[一作]` (ETH Zurich), Goran Zuzic `[通讯]` (Google Research)

**关键词:** `Data Structures and Algorithms`

证明在仅使用线性空间的动态字典（哈希表）中，若要实现常数时间的插入和查询，必然需要随机化；在确定性模型下，单次插入或查询至少需要 Ω(log log log N) 次单元探测，且存在插入与查询时间的取舍：常数查询时插入时间至少为多项式。 首次在cell‑probe模型下给出动态哈希表的确定性下界，并提出 pin、chase 与 replay 的三阶段对抗策略，完整阐释了为何随机化是不可缺少的；同时给出键长对常数时间可行性的完整分类。 主要技术包括：cell‑probe 模型与决策树形式化、信息论与 Chernoff 边界、对抗式游戏设计（pinning、chase、replay）、多层递归证明与“headroom”概念、以及对确定性结构的严格有效性（Λ‑validity）。 本工作为理论证明，没有使用任何实际数据集；所有结论均基于抽象的键集合与随机对抗构造。 通过与已知的最佳确定性结构（如动态融合树、指数搜索树）对比，表明即使在最优实现下也存在指数级的性能差距；同时证明了若允许随机化，则可实现常数时间。 局限性：仅处理键值（membership）查询，不覆盖键值存储和删除操作；对空间上限仅考虑线性空间，对更大空间的结构未给出结论；所有结果均在cell‑probe 模型下给出，未讨论具体指令集实现。

---

## 288. Pressured to Accept: Decision Friction & Deceptive Patterns in Ride-Sharing Interfaces

**arXiv ID:** 2612.14754 | [PDF](https://arxiv.org/pdf/2612.14754v1)

**作者:** Samin Ahsan `[一作]`, Jannatun Noor `[通讯]` (United International University)

**关键词:** `Human-Computer Interaction` `Text` `Image`

本研究通过对20名达卡摩托、汽车和CNG三轮司机进行访谈，结合Raw NASA‑TLX工作量评估和对Uber、Pathao、inDrive三款打车应用的提车卡界面进行走查，探讨司机在驾驶过程中面对限时、信息不全与暗黑模式的决策压力； 创新点在于将暗黑设计框架从消费者端迁移至工作者端，提出“模糊接受”（blurry acceptance）概念，并结合现金主导经济的支付透明度问题，提出针对司机的界面改进建议（显式折扣、现金可得金额、均等接受/拒绝按钮等）； 技术方法主要为定性访谈、Raw NASA‑TLX自适应量表、走查法与灰色等暗黑模式分类工具； 数据集为20名司机的访谈记录与其提供的23张应用提车卡截图（包含Uber、Pathao、inDrive三款应用的各种屏幕）； 本研究并未与其他系统进行定量对比，评估采用工作量分数（median 61.7/100）和司机对暗黑模式感知的定性反馈； 局限性包括样本量小（仅20名男性司机，主要在达卡）、自报数据的回忆偏差、截图版本不完整、缺乏女性司机和多国司机的视角。

---

## 289. Learning to Reason over Long-Horizon Personal Visual Data

**arXiv ID:** 2612.15482 | [PDF](https://arxiv.org/pdf/2612.15482v1)

**作者:** Thao Nguyen `[一作]` (University of Wisconsin--Madison), Yuheng Li `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Recommendation System` `Benchmark` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Multimodality`

构建了一个个人照片库问答基准，并设计了层级视觉记忆与模态感知的智能体来回答用户基于照片历史的问题。 创新点在于将记忆检索与视觉检视的决策学习到同一模型中，提出模态感知的GRPO目标，使智能体能根据问题需求自适应选择文本检索或图像检视。 技术实现包括ReAct式多工具交互（文本检索、时间枚举、摘要扩展、图像检视等）、Qwen大模型与LoRA微调、以及基于group‑relative的模态感知GRPO优化。 数据集来自213位用户的真实照片库，共167,286张图片，按真实用户需求生成17,040问答对并经过双人验证。 在与Gemini 3.7 Flash、Claude Opus 5等闭源模型同等工具与记忆设置下，Qwen3.8‑27B的模态感知GRPO在回答得分上达到6.14，略高于Gemini 3.7 Flash，并在模态选择F1与视觉证据定位上实现显著提升。 局限包括需要用户授权并上传照片；模型在文本生成质量与多语言处理上仍有限；模态决策依赖训练数据，可能对某些视觉细节捕捉不足；长时序检索仍存在成本和时延。

---

## 290. Designing a Rigid-Panel Robot Mouth for Animation and Practical Effects

**arXiv ID:** 2612.13795 | [PDF](https://arxiv.org/pdf/2612.13795v1)

**作者:** Isabel Whelchel `[一作]` `[通讯]` (Texas A&M University), Isabel Whelchel (Texas A&M University)

**关键词:** `Robotics` `Robotic Intelligence`

设计、制造并测试了一种全硬质、3D打印的机器人口腔，可无弹性皮肤地产生可读的口型与表情。 创新点在于采用类似扶梯或行李车的刚性面板滑动结构，实现不弯曲金属即可形成曲线口型；并将开源动画口腔改造为可3D打印、双功能（数字与物理）。 使用CAD（Fusion 360）建模、3D打印、伺服驱动、Bottango动画软件进行控制。 未使用公开数据集，评估基于手工制作的可视化口型与表情。 通过在Bottango中编排多种音标（如 a、e、i、o、u）和表情（笑、惊恐、怒）进行测试，结果显示能够可靠再现多数基本口型；性能在物理操作中表现平稳，但某些复杂口型（如 mm、ooh、vuh）难以完全实现。 局限在于缺少舌头、部分口型受限于面板长度与伺服配置、表情动画需要进一步细化；未来需增加舌头与额外伺服以提升细节表现。

---

## 291. MoEWeaver: Efficient and Accurate MoE Inference on Resource-Constrained Devices

**arXiv ID:** 2612.13719 | [PDF](https://arxiv.org/pdf/2612.13719v1)

**作者:** Xiangwen Zhuge `[一作]` (Tsinghua University), Qiang Ma `[通讯]` (Tsinghua University)

**通讯引用:** 9475 | [OpenAlex ID](https://openalex.org/A5100348008)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

提出一种面向资源受限设备的混合专家（MoE）推理框架，将专家权重拆分为共享基（Bases）和低秩增量（Deltas），并在 GPU 上执行基，CPU 上执行增量，实现高吞吐量与高精度兼顾。 创新点包括：
- 基-增量（Base–Delta）模型表示，天然契合 CPU‑GPU 异构特性；
- 适配硬件的自适应秩分解器（Adaptive Rank Decomposer）联合决定基构造、增量秩与执行路径；
- 跨专家阶段融合管线（Stage Fusion Pipeline）减少跨设备同步与通信；
- 工作负载自适应调度器（Workload Adaptive Scheduler）动态调整增量执行路径与缓存状态。 使用技术：
- 通道匹配与基提取的匈牙利算法；
- 低秩因子化（U·V）与分裂执行；
- 设备感知的秩与放置分配优化；
- 计算/传输异步管线与事件同步；
- 基于热点与缓存状态的动态路径与缓存策略。 数据集：
- 语言建模：WikiText2、PTB、C4；
- 常识推理：OpenbookQA、WinoGrande、HellaSwag、PIQA、MathQA、ARC-e、ARC-c。 与方法对比：
- 与全精度 offloading（llama.cpp、vLLM）对比，速度提升 2.1–2.3×，准确率保持 78.9–88.4%；
- 与 GPU‑仅压缩（D²‑MoE、MC‑MoE、MoE‑I²）对比，准确率提升 13.1–57.1%，吞吐量保持 89.7–93.4%；
- 在四种硬件配置下，平均速度提升 2.1–3.5×，准确率 69–88%（相对完整模型）。 局限性：
- 在极度受限的硬件（如 Env #4）需要更激进压缩，导致准确率下降；
- 需要离线重构秩与基，无法即时适配新模型或参数更新；
- 对于极大规模模型或极低 GPU 内存的场景，基的占用仍可能成为瓶颈；
- 评测集中于 Mixtral 8x7B 与 Qwen3‑30B‑A3B，跨模型通用性尚待进一步验证。

---

## 292. Quadratic Hulls of MDS Arcs and the Ball--Pepe Projection Conjecture

**arXiv ID:** 2612.14978 | [PDF](https://arxiv.org/pdf/2612.14978v1)

**作者:** Yangcheng Li `[一作]` (South China Normal University), Pingzhi Yuan `[通讯]` (South China Normal University)

**关键词:** `Information Theory`

对长度至少为 2k+3、维数 k≥5 的 MDS 码在二次 Schur‑square 维度 2k 的情形下，完成了二次包络的几何分类，并证明了 Ball‑Pepe 投影猜想不成立，给出精确的修正条件；同时构造了高阶小方块区间的反例，展示了在更高维度下即便 Schur‑square 达到最大距离亦不能仅凭 Hilbert 函数识别几何不可约性。 ① 以 Castelnuovo‑Harris 理论为起点，将二次包络提升至一阶；② 证明三种几何类型（Rational Normal Curve + 离散点、Rational Normal Curve + secant/tangent 直线、积分度 k 且伽罗瓦 1 的曲线）是完整的；③ 通过 Hankel 行列式给出判定失效投影中心的显式算法；④ 在高阶小方块区间构造两条二次包络相同 Hilbert 函数却不等价的 MDS 码，证明 Hilbert 函数与 Schur‑powers 不能决定几何不可约性。 主要采用代数几何方法：构造 rational normal scroll、利用向量丛拆分理论确定评估核；利用 Castelnuovo‑Lemma 和 Hankel 诱导的 catalecticant 计算投影多项式；利用 Schur 乘积与 AG 码相容性进行几何识别；结合有限域计数与多项式不为零的证据，给出长度阈值与失败中心计数的最优下界。 无实验数据集，全部为理论证明与符号构造。 本工作以严格的理论证明为核心，无需实验对比；通过与已知定理（Castelnuovo、Ball‑Pepe、Couvreur 等）对照，确认了新定理在所有大于等于 2k+3 的长度和 k≥5 的维度下的正确性与最优性。 仅适用于 k≥5、长度 n≥2k+3 的 MDS 码；结果依赖于有限域足够大（但不需特定特征）；对非 MDS 码或更小维度的情况不适用；在更高的 Schur‑square 维度下，Hilbert 函数与低阶 Schur‑powers 无法完全刻画几何不可约性。

---

## 293. GeoHyper: A Geometry-Constrained Hypernetwork for Context-Conditioned LoRA Generation in Multimodal Jailbreak Defense

**arXiv ID:** 2612.14611 | [PDF](https://arxiv.org/pdf/2612.14611v1)

**作者:** Xi Wang `[一作]` (National University of Defense Technology), Jie Yu `[通讯]` (National University of Defense Technology)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Safty and Privacy` `Transformer` `Vision Language Model` `Contrastive Learning` `Multimodality`

本文提出了GeoHyper，一种基于全图像-文本上下文动态生成LoRA更新的多模态越狱防御框架，用于在VLM上抵御多模态攻击。 核心创新在于不再依赖孤立的安全参考信号，而是直接从完整的多模态上下文学习生成请求特定的LoRA更新，并结合安全子空间与拒绝锚点训练目标实现自适应防御。 采用了低秩适配（LoRA）、Perceiver聚合器、对比式安全子空间构造、拒绝锚点、路径偏移约束等技术。 使用了MM-SafetyBench、JailBreakV-28K、七种多模态越狱攻击、MMBench、MM-Vet等数据集。 与CH-LoRA、VLM-Guard、L2S、AutoSteer等基线在五大主流VLM上对比，GeoHyper平均攻击成功率降至<2.3%，并在通用能力上几乎无损甚至略有提升。 局限性包括需要额外构造安全子空间，训练数据多样性受限，以及对极端视觉扰动或未知攻击的鲁棒性尚需进一步验证。

---

## 294. NAFU: A Principled Difficulty-Calibrated Framework for Adaptive Federated Unlearning

**arXiv ID:** 2612.14720 | [PDF](https://arxiv.org/pdf/2612.14720v1)

**作者:** Yunbo Li `[一作]` (Shanghai Jiao Tong University), Yue Wu `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Federated Learning` `Safty and Privacy` `Computational Efficiency` `Convolutional Neural Network` `Image`

提出了一种基于神经元感知的自适应联邦模型忘记框架 NAFU，能够在不重新训练模型的情况下针对单一客户端、样本或类别请求动态调整干预力度； 创新点在于利用请求局部难度估计（包含数据集复杂度与归因敏感度）自适应控制剪枝与特征抑制，并通过双掩码保留相关特征，解决了传统统一干预强度导致的效能与安全不平衡问题； 采用了请求难度估计、神经元级自适应剪枝、双掩码保持机制以及单步特征抑制等技术，形成端到端可在请求端完成的轻量级编辑流程； 在 CIFAR-10、FEMNIST 以及 ImageNet-1K 的 ResNet/CNN 模型上进行实验； 与恢复式方法 FedEraser、FedRecovery、FedAU 以及直接编辑方法 PGD、NoT 进行对比，NAFU 在保持高保留精度的同时显著降低了运行时间、通信量，并在 Balanced Unlearning Score 上超过所有基线； 目前仅支持卷积层和线性层的编辑，尚未覆盖 Transformer 等其它架构，需进一步扩展。

---

## 295. Overhead-Aware Multilayer Graph Learning for Network-Managed Multi-Attack Detection in RPL-Based Low-Power IoT Networks

**arXiv ID:** 2612.13702 | [PDF](https://arxiv.org/pdf/2612.13702v1)

**作者:** Sohail Abbas `[一作]` (University of Sharjah), Harun Pirim `[通讯]` (North Dakota State University)

**通讯引用:** 417 | [OpenAlex ID](https://openalex.org/A5033240437)

**关键词:** `Networking and Internet Architecture` `Anomaly Detection` `Graph Neural Network` `Graph`

在RPL网络中针对降级排名、DIS洪水和版本号攻击三种常见攻击，设计了一种基于多层图学习的攻击节点检测框架。 创新点在于将路由、链路质量、时间行为和信任/异常四种关系保留为独立图层，并通过注意力机制自适应融合，实现对多攻击的高效检测。 使用了多层图卷积网络（ML‑GCN）与注意力加权多层图卷积（Attn‑ML‑GCN）以及传统机器学习、深度学习和强化学习基线模型。 数据集基于Cooja/Contiki‑NG仿真生成的多攻击实验与公开的RPL‑IDS行为数据集。 与逻辑回归、随机森林、XGBoost、MLP、DQN等基线比较，Attn‑ML‑GCN在50节点测试集上实现了84.2%平衡准确率、70.3%F1得分，优于最强基线提升约8–9个百分点。 局限包括仅在小规模网络（≤150节点）验证，缺乏对节点移动、能耗动态调度等更复杂场景的评估，且模型部署仍需在控制端进行。

---

## 296. Exploring Within-Semester Course Workload Trends

**arXiv ID:** 2612.14108 | [PDF](https://arxiv.org/pdf/2612.14108v1)

**作者:** Conrad Borchers `[一作]` (Vanderbilt University), Zachary A. Pardos `[通讯]` (University of California, Berkeley)

**关键词:** `Human-Computer Interaction` `Time Series` `Tabular`

本研究对一所小型私立大学的本科课程在整个学期中，按周收集学生对时间负荷、心理努力和心理压力等多维工作量的自评，并通过学习管理系统(LMS)数据进行补充； 创新之处在于将课程负荷分析(Course Load Analytics, CLA)从单一的课程平均值扩展到多维、按周的时间序列分析，揭示了不同负荷维度在学期内的独立轨迹和课程/周/学生层级的变异结构； 主要技术包括：使用改编自SWAT的自评问卷进行多维工作量测量；提取Moodle的提交、测验、论坛等行为特征；采用分层方差分解、bootstrap 置信区间、岭回归等统计学习方法进行模型训练与预测； 数据集来自2024年春季学期，52名学生、40门课程（共122门课程、15周），共收集到2,235条工作量评分（其中747条与Moodle记录匹配）； 通过交叉验证比较多种信息集的预测模型：基于平均值、课程特征+日历、同周LMS活动、学科族+日历等；对未调查课程的平均预测MAE从0.76降低至0.596（22%改进，p=0.002）；在一周前预测中，直接引用最近一周的工作量评分将MAE从0.53降至0.43（p=0.018），显著优于仅用LMS活动或日历信息； 局限性包括：样本仅来自单一学期、单一小型高校，且多数课程周平均仅有单一评分；心理努力自评可能受元认知偏差影响；LMS仅捕获线上行为，无法完整反映离线工作量，限制了模型在不同课程和机构的泛化能力。

---

## 297. Can Language Models Learn from Failures Alone at Test Time?

**arXiv ID:** 2612.15433 | [PDF](https://arxiv.org/pdf/2612.15433v1)

**作者:** Songtao Wang `[一作]` (University of Alberta), Xi Ye `[通讯]` (University of Alberta)

**关键词:** `Machine Learning` `Large Language Model` `Transformer` `Text`

研究在测试时仅凭失败反馈对语言模型进行参数更新，以提升解题率和样本效率。 提出 Controlled Redistribution (CoRed)，通过平滑的负样本损失 (SMO) 与基准策略 KL 约束，专为失败-only 反馈设计，显著避免过度惩罚高置信度的正确子串。 采用 Unlikelihood Training、SMO、KL 正则、Self‑Distillation Policy Optimization、Entropy Minimization 等技术，并对比传统采样、UL、NSR、EM 等方法。 在 Countdown、OlympiadBench、AIME、HMMT 及 Codeforces (CodeContests) 等计数、数学、编码任务上进行评估。 与随机采样、UL、NSR、EM、SDPO 等基线相比，CoRed 在 Qwen3‑4B‑Instruct 与 Llama‑3.2‑3B‑Instruct 上在 4096 次尝试内的解题率提升约 2.5–3 倍，样本效率显著提高；在 1000 次尝试内已达 40% 以上解题率。 仅依赖失败反馈限制了对最优解路径的指导；需要大量失败样本才能收敛；模型对超参数 γ 与 β_KL 及熵门控策略敏感；在极端高概率分布下需额外的熵门控或自适应机制。

---

## 298. Unsupervised Tissue Segmentation of Histopathological Whole Slide Images

**arXiv ID:** 2612.14987 | [PDF](https://arxiv.org/pdf/2612.14987v1)

**作者:** Daniel Menges `[一作]` (Norwegian University of Science and Technology), Marit Valla `[通讯]` (Norwegian University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Image` `Biomedical Data`

提出了一种完全无监督的全切片图像组织分割框架 PEMOG，能够在不使用任何标注数据的情况下将组织与背景准确分离。 创新点在于将主成分分析（PCA）提取的色彩主轴与局部 Shannon 熵相结合，利用三类 Otsu 阈值自动生成种子与支持区，再通过地理重建实现对低对比组织（如脂肪）和多种染色方法的高鲁棒分割。 核心技术包括 PCA、局部熵计算、多阈值 Otsu 分割、地理重建、边缘碎片抑制以及形态学后处理。 使用了 EMIT 乳腺癌 H&E 与 Ki‑67 斑点、TCGA 多器官公开 WSIs（无标注）以及 21 张公开标注 WSIs（涵盖乳腺、结肠、肺等多组织）进行评估。 与监督 U‑Net、EntropyMasker 以及传统 Otsu/K‑means 方法比较，PEMOG 在 21 张标注 WSIs 上平均 Dice 0.989 ± 0.009、精度 0.983 ± 0.014、召回 0.995 ± 0.009，性能优于监督模型和其他无监督方法，且在不同染色和组织类型下保持高鲁棒性。 局限性包括：对极端亮度增强较为敏感；扫描工件、气泡等异常可导致误分；地理重建可能把近旁背景误纳入组织区；形态学参数需手动调整，局部熵计算占用时间较多。

---

## 299. EchoPed-Agent: A Traceable Multi-Agent Framework for Pediatric Echocardiography Diagnosis

**arXiv ID:** 2612.14933 | [PDF](https://arxiv.org/pdf/2612.14933v1)

**作者:** Bo Xu `[一作]` (Dalian University of Technology), Feng Xia `[通讯]` (RMIT University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Large Language Model` `Agentic AI` `Image` `Biomedical Data` `Ultrasound`

研发了EchoPed-Agent，一个面向儿科心脏超声的可追溯多智能体诊断框架，自动化分割、几何计算LVEF并生成诊断报告。 创新点包括：①首个儿科专用多智能体框架；②基于高精度分割+5/6面积-长度几何计算的可追溯LVEF估计；③使用线性校准校正二维成像偏差。 采用的大型语言模型GPT‑4o驱动管理与总结，域适配的Segment Anything Model 3 (EchoPed‑SAM3) 进行分割，Savitzky‑Golay滤波＋峰值检测实现心搏定位，5/6面积‑长度公式与线性校准，多智能体协同。 使用EchoNet‑Pediatric数据集，包含374对A4C+PSAX的双视角心超病例。 与通用视听模型、专用基线及EchoNet等对比，EchoPed‑Agent在MAE 5.16、RMSE 7.10、R² 0.602、AUC(50%) 0.974、AUC(55%) 0.896等指标上均优于其它方法，尤其在识别严重心室收缩功能不全方面表现突出。 局限在于仅适用于双视角匹配数据，线性校准需依赖训练集对新机构的适应性有限，且未在多中心真实环境中充分验证鲁棒性。

---

## 300. InteractVLA: Self-Improving Autonomous Driving through Imagined Interaction

**arXiv ID:** 2612.14504 | [PDF](https://arxiv.org/pdf/2612.14504v1)

**作者:** Pin Tang `[一作]` (Shanghai Jiao Tong University), Chao Ma `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Transformer` `Vision-Language-Action Model` `World Model` `Reinforcement Learning` `Multimodality` `Benchmark`

提出 InteractVLA 框架，通过想象交互生成自我强化的训练经验，闭环提升自主驾驶策略。 创新点在于将动作条件的世界模型作为交互引擎，使用非对称动作-转移双变压器实现一次前向推理；引入交互感知反馈与特定回报-归还实现多步时序信用分配；通过三阶段训练实现自我改进。 采用多模态视语言-动作模型、异构双变压器、奖励模型、GRPO 强化学习、交互感知回报融合。 在 NAVSIM v1/v2、NAVHARD、Bench2Drive 三大仿真基准上进行评估。 与 DynVLA、LWDrive、DriveWorld-VLA 等最新 VLA 与世界模型方法对比，在 NAVSIM 4s PDMS 93.2 分、Bench2Drive Driving Score 91.13 分，5s 继续规划 PDMS 88.3 分，均显著优于对照组。 受限于转移预测误差累积、想象状态与真实交通偏离导致奖励估计不准、以及多步交互训练复杂度高，且模型在极端场景下可能出现错误累积导致性能下降。

---

## 301. Lodger: Cutting the Memory Management Overhead of Shared Virtual Addressing

**arXiv ID:** 2612.14113 | [PDF](https://arxiv.org/pdf/2612.14113v1)

**作者:** Peizhe Liu `[一作]` (University of Texas at Austin), Jovan Stojkovic `[通讯]` (University of Texas at Austin)

**关键词:** `Operating Systems` `Computational Efficiency` `Benchmark`

分析共享虚拟地址（SVA）下设备维护的内存管理开销，并提出两种方案（基于Intel IOMMU EA位的软件实现和通用硬件presence位实现）来记录设备使用的页，从而消除无效TLB失效和错误换页。 利用IOMMU提供的设备专属可清除位（EA位或presence位）构建设备使用记录；通过跳过未被设备使用的页的无效化并在老化过程中识别设备热点页，显著降低SVA的内存管理成本。 内核修改开启EA位、实现EA位读写与老化逻辑；硬件presence位通过记录页实现；使用TLA+模型检查验证正确性；在Linux 7.3.5/7.0、Intel Xeon和NVIDIA GH200平台进行实验。 微基准（26项）与真实应用（Apache+PHP、nginx+PHP-FPM、Redis快照/AOF/全同步、Valkey、Memcached、PostgreSQL、DuckDB、MonetDB、DESeq2）以及GH200平台的GPU应用（MuST、DeepSpeed、HF Transformers、Diffusers、vLLM、nnU-Net、TensorRT-LLM、RAPIDS-singlecell）。 与未绑定Linux、传统Linux SVA以及四种替代方案（Lazy Unbind、Group Invalidation、A-Bit Gate、No ATS）对比；在Intel服务器上平均提升14.5%，在GH200模拟上平均提升13.4%；微基准几乎消除无效TLB失效，老化耗时下降，应用吞吐量在高内存压力下提升30%以上。 需要硬件支持EA/Presence位；记录页增加页表占用空间（64KB页下0.012%）；在fork与GPU上下文共存时仍有额外成本；实验基于模拟或特定驱动，尚未在所有硬件上实现presence位。

---

## 302. Into a Darker Forest: Unveiling and Quantifying Sandwich Attacks on Solana

**arXiv ID:** 2612.13805 | [PDF](https://arxiv.org/pdf/2612.13805v1)

**作者:** Xuanming Liu `[一作]` (Zhejiang University), Xiaohu Yang `[通讯]` (Zhejiang University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Adversarial Attack` `Time Series` `Tabular` `Graph`

本研究构建了Solana平台上分层沙盒攻击的系统检测框架，并基于23.6亿笔交易生成高置信度的数据集，系统量化并分析了三个月内的攻击规模、盈利及攻击者与验证者关联。 首次提出跨区块和结构变体的沙盒攻击检测方法，并引入攻击者意图识别阶段，揭示验证者特权如何被利用以实现高效攻击。 采用两阶段检测框架：实例层通用化Heuristic HS1–HS3，攻击者层信号分析 HA1–HA3 结合簇分析、Slippage消耗、前后交易距离等特征，并实现了链上事务重建与簇归属。 使用Solana主网90天（23.6亿笔交易）+ Jito bundle记录 + 价格、验证者元数据及 Sandwiched.me 检测结果作为外部验证。 通过手工验证、与 Sandwiched.me 对比以及内部误报率评估，实例层召回率≈96%，误报率≈50%被后续意图识别过滤，最终获得322位攻击者28.6万次沙盒攻击，总利润约280万美元。 方法对地址轮换和多跳转移的攻击者识别有限；跨块窗口有限导致可能漏检；依赖Solana特有的路由与排队模型，迁移至其他链需重新评估。

---

## 303. Agentic Progress Estimation for Robotic Tasks

**arXiv ID:** 2612.13848 | [PDF](https://arxiv.org/pdf/2612.13848v1)

**作者:** Minha Lee `[一作]` (KAIST), Jinwoo Shin `[通讯]` (KAIST)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Agentic AI` `Reinforcement Learning` `Multimodality`

提出 Agentic Progress Estimation (APE) 框架，用多视角 VLM 代理实时监测机器人抓取、运动与目标状态，生成结构化进度状态并实现失效检测与恢复。 创新点在于把进度估计从单一标量扩展为结构化状态，利用抓手、目标、腕部三种物理视角的证据并通过约束融合实现同时诊断何时(When)、为何(Why)以及在哪里(Where)失效。 使用基于预训练 VLM 的三代理（Gripper-Centric Tracking、Object-Centric Tracking、Ego-Centric Verification）以及约束式融合，并将进度作为离线强化学习的价值函数进行优势加权回放。 在 RoboCasa365 数据集上进行实验，主要任务包括 Pick‑and‑Place (PnP) 与 All‑To‑Home (AT) 两个复杂的家居操作场景。 与 LLM‑as‑judge、VLA‑Corrector、ACRO、CycleVLA 等多种基线比较，APE 在失败检测/诊断 F1 分数、恢复成功率以及进度估计 MAE 上均显著优于对手；在离线强化学习中，APE 指导的 AWR 能将任务成功率从 50.5% 提升至 69.0%（仿真）和从 25.0% 提升至 40.0%（实机）。 局限性包括对预训练 VLM 的依赖，导致在极端视觉噪声或长时序场景下的准确性可能受限；同时，框架在更大规模或跨任务迁移方面的鲁棒性尚未充分验证。

---

## 304. CzurDoc: A Two-Stage Multitask Pipeline for Document Rectification and Mode-Conditioned Enhancement

**arXiv ID:** 2612.14922 | [PDF](https://arxiv.org/pdf/2612.14922v1)

**作者:** Tianyu Huang `[一作]` (CZUR Research), Baozhu Zou `[通讯]` (CZUR Research)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Restoration` `Recognition` `Convolutional Neural Network` `Large Language Model` `Mixture of Experts` `Image`

提出了一个两阶段的多任务多模式文档预处理系统CzurDoc，帮助OCR系统更好识别摄像头拍摄的文档； 创新点在于将低分辨率感知与原图采样相结合，并通过模式条件化的稀疏专家网络实现多种渲染目标； 采用DocPriorNet进行UV反射、光照、指纹分割和外观分类，随后CMUNet使用FiLM和SparseMoE实现模式条件化恢复； 训练数据涵盖约200万张合成图像和70万张真实扫描/拍摄图像，使用VLM生成注释并经过人工审核； 在Wild-OmniDocBench上对比OCR系统，裁剪+去扭曲后整体识别分数提升（如PaddleOCR‑VL‑1.8提升至91.81）；内部评估使用PSNR/SSIM与教师参考一致； 局限性包括对颜色/光照的主观渲染选择、缺乏针对极端光照/遮挡的鲁棒性、以及对小模型/边缘设备的支持尚待完善。

---

## 305. The Shelf Life of LLM Findings

**arXiv ID:** 2612.14811 | [PDF](https://arxiv.org/pdf/2612.14811v1)

**作者:** Owen Queen `[一作]` (Stanford University), James Zou `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Text`

对已发表的50条LLM实验发现进行纵向复现与评估，追踪其在20个不同模型代中的效应衰减与寿命； 提出“实验发现寿命”框架，系统化测量实验结果随模型代演进的衰减速度与失效时间； 使用代理式人工智能自动化实验重现、统一评估管线、统计曲线拟合（线性/指数/对数等）与Kaplan–Meier估计； 基于公开LLM面板（8家开发商共20个模型）与原论文的提示与实验数据，构成50条实验声明的复现数据集； 采用标准化效应比 e_cm 并设定失效阈值0.2，对每条发现按模型代拟合趋势，结果显示44%已失效、34%衰弱、16%持久、6%增强，平均失效期约14.7个月； 研究样本有限、模型面板非全覆盖、仅复现原论文实验，未覆盖全部行为，受实现细节与提示变化影响，结论具有局限性。

---

## 306. Critical Success Factors in Generative AI Implementation in Education: A Multi-Vendor Case Study Analysis

**arXiv ID:** 2612.14118 | [PDF](https://arxiv.org/pdf/2612.14118v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 307. Editability Map-Guided Morphing for 4D Gaussian Head Avatar Stylization

**arXiv ID:** 2612.14733 | [PDF](https://arxiv.org/pdf/2612.14733v1)

**作者:** Changmin Lee `[一作]` (KAIST), Junyong Noh `[通讯]` (KAIST)

**关键词:** `Graphics` `Generation` `Diffusion model` `Gaussian Splatting` `Vision Language Model` `Image` `Video`

提出了 Editability Map-Guided Morphing 方法，用于将 4D 高斯头部头像按文本提示进行全新的几何与外观风格化，同时保持源身份与动画控制。 创新点在于为每个高斯构造可编辑性映射，分别权衡目标几何、目标外观与源内容的保持，并引入仅用中性姿态的可动画化目标函数，无需动画帧监督即可实现稳定的姿态与表情迁移。 使用 3D 高斯喷射（3DGS）+ FLAME 参数化头部模型、文本驱动的扩散图像编辑器（GPT‑Image‑2.0/FLUX.2）、单图像参数化拟合、语义分割、CLIP 辅助损失以及自定义的几何与外观监督、梯度调制与自适应细分。 在 NeRSemble 数据集上重建 14 个可动画化 4D 高斯头部头像，并针对 224 个目标风格（含几何与外观极端变化）进行评估。 与 GaussianAvatar‑Editor、DGE、GaussCtrl 等基线在中性状态下比较，使用 CLIP‑S、CLIP‑C、StyleID、GCD、Coverage 等指标；结果显示本文方法在 CLIP‑S/C 及 StyleID 上均优于基线，GCD 大幅提升（≈3.8 倍），Coverage 接近 1，用户研究亦给出最高满意度分数。 局限性包括对源头像与目标前景编辑/网格拟合质量高度依赖；错误会在结果中放大；难以生成大量新毛发或毛皮体积，导致轮廓一致性受限。

---

## 308. Patch-Sheaf Residual Matching for Local-to-Global Coherence in Latent Diffusion Models

**arXiv ID:** 2612.14621 | [PDF](https://arxiv.org/pdf/2612.14621v1)

**作者:** Tahereh Dehdarirad `[一作]` (Linköping University), Cuong Le `[通讯]` (Linköping University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Score-based Model` `Image`

通过构建细胞层的细胞 sheaf 关系，并在潜在扩散模型训练中加入残差匹配辅助损失，提升了生成图像的跨局部结构一致性。 提出基于邻接边、父区域和 2×2 方格的细胞 sheaf 关系来量化清洁潜在变量的残差能量，并在 SNR 窗口内使用多块辅助损失进行匹配，首次将细胞 sheaf 用于扩散生成的结构一致性改进。 利用细胞 sheaf 形式学、残差能量匹配、分布与空间对齐的辅助损失、SNR 门控训练以及 DiT‑XL/2 潜在扩散模型。 在 DeepGlobe Roads、LSUN‑Church Outdoor 以及 BDD100K 三个空间结构图像数据集上进行实验。 与仅使用生成目标、分阶段学习率以及无 sheaf 的基线对照，结果在三大数据集上均显著降低 11.8%–21.4% 的 FID，同时提升 KID、CMMD、召回率与覆盖率等指标。 仅关注局部邻接关系，缺乏全局语义或长距离依赖，且方法在不同模型架构上的通用性尚未得到验证。

---

## 309. EpisodicBench: Do Multimodal Embedding Models Really Understand Videos?

**arXiv ID:** 2612.14662 | [PDF](https://arxiv.org/pdf/2612.14662v1)

**作者:** Yu Huang `[一作]` (Hong Kong University of Science and Technology), Xuming Hu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Audio` `Text` `Multimodality` `Benchmark`

提出并构建了 EpisodicBench，旨在评估多模态大型语言模型（MLLM）在部分相关视频检索（PRVR）场景下捕捉复杂视频语义的能力；对该基准进行了系统实验，并对音频模态、时间采样与查询范式的影响进行深入分析。 ①首创聚焦情节级语义的检索基准，突破仅基于视觉描述的评测；②提出四大语义维度与十二细粒度子能力的查询分类体系；③通过多模态生成与人工审核相结合的两阶段流程构建高质量、时序化的情节查询。 使用大规模多模态语言模型（如 Qwen3-VL、Qwen3.5-Omni、DeepSeek-V4-Pro、Gemini-3.1-Pro）进行多模态字幕生成与情节查询生成；对比统一编码器与多模态跨模态嵌入模型；对视频进行 FPS 采样、分段编码与 Swift 采样等技术实现；利用统一的 Recall@1/5/10 与 MRR 指标进行评测。 从 VideoQA 与时序定位基准（VideoMME、VideoMME-V2、Video-Holmes、VideoMathQA、MomentSeeker、QVHighlights）中收集 4,127 条未剪辑视频；生成 17,739 条情节查询；数据公开于 HuggingFace 与 GitHub。 与现有视频检索基准（MSR‑VTT、VATEX、TVR、Charades‑STA、ActivityNet Captions、QVHighlights、PRVR 等）对比；在 EpisodicBench 上所有模型 Recall@1 均低于 50%，最高仅 48.94%（Qwen3‑VL‑Embedding‑8B），说明该基准显著提升检索难度；对比实验显示：①多模态嵌入模型在分段编码、音频加入和完整/短句子查询时均能提升表现；②音频模态提升幅度显著，尤其在 omni‑embed‑nemotron‑3B 上达 6.52% R@1 的增益。 限制：①基准仍主要基于自动生成与人工审核相结合的流程，可能存在生成偏差；②未对不同语言/文化背景的视频内容进行多样性评估；③实验环境受 GPU 资源限制，未探索更大规模模型或更长视频的极限；④基准侧重情节语义，忽略了视频内的细粒度动作检索需求。

---

## 310. Towards Losless Abstraction for Strategic Abilities in Hierarchical Models

**arXiv ID:** 2612.14436 | [PDF](https://arxiv.org/pdf/2612.14436v1)

**作者:** Emilia Śliwka `[一作]` (Warsaw University of Life Sciences), Damian Kurpiewski `[通讯]` (Institute of Computer Science, Polish Academy of Sciences)

**关键词:** `Multiagent Systems`

提出一种对层级并发游戏模型（HCGM）叶子模块的无损抽象方法，保留输入输出点并用单一占位状态代替内部状态，保持ATL属性的可达性和安全性 创新点在于：①实现对叶子模块的完全无损抽象；②通过将每个代理的部分策略映射为抽象动作，确保在抽象模型中统一策略的可行性；③为进一步发展三值、联盟标记的抽象奠定理论基础 使用ATL、CGM、HCGM理论，定义部分策略、抽象叶子模块及其抽象动作，证明对应策略在抽象与原模型中产生等价的结果，并给出理论证明（Lemma、Theorem） 未使用具体数据集，论文仅以理论推导和图例示例说明方法的可行性 无实验对比或性能评估；文中仅通过理论证明和示例展示抽象后的模型在ATL F/G 模式下保持等价性，未给出时间/空间消耗指标 局限性：①抽象动作数量随代理内部选择的增加而爆炸；②目前仅对叶子模块给出方法，未扩展到内部模块；③缺乏实验验证，未在模型检查工具（如STV）中实现

---

## 311. Bridging Representation and Optimization in Physics-Informed Neural Networks via Spectrum-Aware Feasible Manifold Learning

**arXiv ID:** 2612.14753 | [PDF](https://arxiv.org/pdf/2612.14753v1)

**作者:** Xinyi Zhang `[一作]` (Hefei University of Technology), Zhun Zhong `[通讯]` (Hefei University of Technology)

**关键词:** `Machine Learning` `Representation Learning` `Optimization` `Physics Related` `Transformer` `Ordinary Differential Equation` `Flow-based Model` `Time Series`

本文提出了一个可插拔的框架 SFML，利用 Backbone‑Decoupled Spectral Router (BSR) 与 Feasible Manifold Reparameterization (FMR) 两个模块，解决了 PINN 在波动 PDE 上的表示与优化不匹配问题。 创新点在于：① 将多尺度谱信息与主干网络解耦路由，使用门控控制谱路由强度；② 引入可学习的可行流形投影，使条件约束通过结构硬编码而非软惩罚实现，从而消除梯度冲突并充分利用新增谱容量。 所用技术包括随机傅里叶字典 + 门控路由的 BSR、可学习可行流形投影 FMR、soft‑constraint 去除、L‑BFGS 优化，以及在 QRes、KAN、PINNsFormer、PINNMamba 四种 PINN 主干上实现。 主要数据集为三类波动支配 PDE（1D Wave、Forced Wave、2D Wave）以及五个非波动 PDE（Forced Fisher–KPP、Heat、KdV、diffusion–sorption、advection–diffusion）。 与原始主干及现有谱增强方法对比，SFML 在八个基准上平均 rMAE 降低约 70%，在 Forced Wave 上 KAN 的 rMAE 从 0.0437 降至 0.0026，整体误差显著下降。 局限性包括：① 对 RFF 字典与门控参数的设计依赖，② 对软约束权重的敏感性，③ 在高维或非线性边界条件下的可扩展性与通用性尚待进一步验证。

---

## 312. pqc-mlir: Performance-Portable Compilation of Post-Quantum Cryptography Across CPU Architectures

**arXiv ID:** 2612.14665 | [PDF](https://arxiv.org/pdf/2612.14665v1)

**作者:** Hsuan-Yun Hung `[一作]` (National Tsing Hua University), Jia-Hui Su `[通讯]` (Industrial Technology Research Institute)

**关键词:** `Programming Languages` `Optimization` `Computational Efficiency` `Benchmark`

提出了基于 MLIR 的编译器 pqc‑mlir，能够从统一的算法描述生成高性能的 ML‑KEM 与 ML‑DSA 实现，并支持 RISC‑V、x86‑64 与 AArch64 三大指令集。 创新点在于设计四个领域专用 MLIR 方言（pqc、mlwe、polymod、sha3）以保留加密语义，并通过跨核优化与统一向量化实现性能可移植性，生成的代码可覆盖所有参数集而无需为每种指令集手写后端。 技术手段包括 MLIR 中间表示与向量条带化、延迟模归约、向量化拒绝采样、Keccak 批处理与行级哈希、稀疏多项式乘法等，以及针对目标的 Keccak 汇编生成；通过这些技术在向量级别实现高效算子。 使用了 90 条基准案例，覆盖 ML‑KEM 与 ML‑DSA 的六个参数集，在五种平台配置（RISC‑V、x86‑64、AArch64）上，基准输入为固定种子生成的 32 字节消息与随机数。 通过与 liboqs 0.16.0 及其本地手写后端进行中位数时间对比，计算相对时间（T_ours/T_liboqs），结果显示在所有配置下 pqc‑mlir 的相对时间均 < 1，且相对标量化简版本的几何平均加速达到 2.0–4.9×，在大多数情况下优于手写后端。 局限性：目前未实现侧信道安全保障与正式实现保证，缺乏完整的侧信道抗性与验证；主要聚焦于性能优化，未涵盖安全性与合规性测试。

---

## 313. Social touch from a humanoid robot can modulate medial frontal negativity

**arXiv ID:** 2612.14267 | [PDF](https://arxiv.org/pdf/2612.14267v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics`

---

## 314. A Spatially Structured Field-to-LLM Interface for Scientific Numerical Reasoning

**arXiv ID:** 2612.15417 | [PDF](https://arxiv.org/pdf/2612.15417v1)

**作者:** Yixuan Wang `[一作]` (Peking University), Guannan He `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Physics Related`

提出一种网格对齐的 Field‑to‑LLM 接口，允许冻结的语言模型直接在二维数值场上执行自然语言查询； 创新点在于将场划分为可配置大小的矩形块，同时为每块生成空间上下文特征和数值嵌入，并通过门控交叉注意力将两者对齐到 LLM 的查询中； 使用卷积字段编码器、空间适配器、数值编码器、门控交叉注意力以及预训练的 Qwen2.5‑14B‑Instruct； 在 PDEBench、流体动力学、声学散射和反应扩散等四类模拟生成的数值场数据上进行训练与评估； 与将字段序列化为文本并直接喂给零样本 Qwen 的方法对比，接口在多选任务上宏平均准确率达 92.54%，在生成任务上宏平均准确率为 76.31%，且在大字段下保持较低的推理延迟和显存占用； 局限性包括只能处理单一已知网格对齐的二维字段、无法直接链接文本中的数值或多字段关系、对新物理系统的迁移仍需重新训练等。

---

## 315. CrowdSPH: A Learnable Weakly Compressible SPH Model for Dense Crowd Simulation

**arXiv ID:** 2612.14653 | [PDF](https://arxiv.org/pdf/2612.14653v1)

**作者:** Tengfeng Lin `[一作]` (Korea Advanced Institute of Science and Technology), Inhi Kim `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Video`

提出一种可学习的弱压缩SPH模型，用以模拟高密度人群并学习密度估计与状态方程； 首次在保持物理力结构的前提下，将密度与压强状态方程从真实轨迹中学习，突破传统手工设计的局限； 采用弱压缩SPH、可学习核混合、UMNN状态方程、共享时空编码器以及两阶段监督+闭环训练； 使用Jülich密集人群排队、瓶颈与窄门三组真实实验数据集； 与八种基准模型比较，在轨迹误差（MAE）和净流量一致性（FCM）上均取得最佳表现，零样本宽度迁移中提升显著； 仍需大量参数调优，对极端稀疏场景或非瓶颈环境的泛化尚未验证，且实时性能受限。

---

## 316. BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts

**arXiv ID:** 2612.14014 | [PDF](https://arxiv.org/pdf/2612.14014v1)

**作者:** Yu Mao `[一作]` `[通讯]`, Yu Mao

**关键词:** `Machine Learning` `Computational Efficiency` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文提出 BitExact LLM 框架，实现跨硬件、跨后端的比特级 LLM 推理可复现。 创新点在于对 BF16 权重进行无损三位整数分解、使用整数算术实现全流程、并生成可验证的零浮点凭证与 WORM 账本。 使用技术包括 BF16 到三位 8bit 整数 + 稀疏残差的拆解、按位整数 GEMM、固定点注意力、整数 Gumbel‑max 采样、Ed25519 签名、RFC6962 Merkle 树、SQLite WORM 日志。 评测数据集为七个公开的 HF 检查点：Llama‑3、Qwen2.5、Qwen3（1B–8B）。 通过单步预填充在 H100 Triton、H100 cuBLAS 与 x86 CPU 上比对，达到 0 比特 logit/token 漂移、100% top‑1 一致，性能在可接受范围内，显著优于传统 BF16 推理。 限制包括仅支持单 GPU 1B–8B Llama/Qwen 模型、最多 4k 位置、缺乏 MoE/70B、多 GPU 并行、Apple MPS 等；某些溢出边界未在运行时检查；吞吐量低于非可验证模式。

---

## 317. Robust Open Vocabulary Anomaly Segmentation Across Domain and Semantic Shifts

**arXiv ID:** 2612.15289 | [PDF](https://arxiv.org/pdf/2612.15289v1)

**作者:** Klara Reichard `[一作]` (Technical University of Munich), Federico Tombari `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Anomaly Detection` `Domain Adaptation` `Transformer` `Vision Language Model` `Image`

提出了一种零样本、开放词汇的异常分割框架，利用无标签背景（void）和解耦能量优化实现对未知对象的检测。 创新点在于通过像素平衡的 log‑sum‑exp 能量损失与梯度停用相结合，既保持 CLIP 语义空间不被破坏，又在不需重新训练的情况下实现跨域、跨词汇的异常分割。 采用 CAT‑Seg 结构、CLIP ViT‑B/16 视觉语言模型、log‑sum‑exp 能量损失、stop‑gradient、像素平衡权重和开放词汇匹配技术。 训练使用 COCO‑Stuff 的 void 区域与 171 类标注，评估覆盖 ADE‑OOD、RoadAnomaly、SMIYC、Mapillary‑POC、KITTI‑POC、ACDC‑POC 等多种基准。 与现有方法对比，ADE‑OOD 上 AUPR 67.42%、FPR95 28.71%，在 RoadAnomaly、SMIYC、Mapillary‑POC 等数据集均达到或逼近 SOTA，且无需 Cityscapes 训练即可获得高性能。 局限性包括在极端天气（如 ACDC‑POC 雨雪）下仍有误检，且对极端视觉或文本偏移的鲁棒性尚有限。

---

## 318. Gaia-VLA: A Geometric Spatial-Adaptive Vision-Language-Action Model

**arXiv ID:** 2612.14139 | [PDF](https://arxiv.org/pdf/2612.14139v1)

**作者:** Xin Liu `[一作]` (Soochow University), Zhijun Li `[通讯]` (Soochow University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Flow-based Model` `Image` `Video` `Text` `Multimodality`

提出一种层次化的视觉‑语言‑动作（VLA）框架Gaia‑VLA，利用端执行器坐标系下的观察光线和任务语义通过Task‑guided Geometry‑aware Attention引导动作生成，以提升机器人在未见对象与摄像机姿态下的空间泛化能力。 创新点在于：①将全景视角的观察光线映射到端执行器坐标系，捕捉相对几何变化；②通过Task‑guided Geometry‑aware Attention将任务语义与相对几何特征融合，形成对动作中间表示的几何条件注意；③采用门控残差连接让动作生成器保留原始路径并可调节几何信息的影响。 技术包括：Plücker坐标光线表征、端执行器坐标系变换、视觉‑语言模型（G‑VLM）用于任务语义提取、Task‑guided Geometry‑aware Attention（TGA）模块、流匹配（flow‑matching）动作采样与训练。 在三个仿真基准（robosuite、ManiSkill、LIBERO‑Spatial）和实际Galaxea R1 Pro机器人上使用相应的抓取、推送、开关等任务数据集进行评估。 与ACT、DP、SmolVLA、SmolVLA+Pl、π₀.₅等六种基线对比，Gaia‑VLA在分布内平均成功率最高（72.0%），在三种OOD场景（未见对象、未见摄像机、联合OOD）下的平均成功率分别为64.7%、68.3%、59.3%，在联合OOD上比π₀.₅提升了14.3%，比SmolVLA+Pl提升7.3%。 局限性包括：仍受被动视觉观测遮挡影响，无法主动调整视角；对复杂动态环境的适应性未充分验证；TGA模块对计算开销和实时性要求较高。

---

## 319. A Controlled Benchmark of NeuralSound and Moises for Two-Stem Music Source Separation

**arXiv ID:** 2612.13797 | [PDF](https://arxiv.org/pdf/2612.13797v1)

**作者:** Anik Ekka `[一作]` (Neuralsound), Tashin Ahamed `[通讯]` (Neuralsound)

**关键词:** `Artificial Intelligence` `Audio` `Benchmark`

对NeuralSound和Moises两款商业音乐源分离服务，在MUSDB18‑HQ测试集上进行完整的50首曲目两支源（人声/伴奏）分离效果的对比评估。 首次在真实云服务环境下，用统一输入、统一导出设置、配对统计检验和多维度评估（SI‑SDR、BSS‑Eval、FAD等）对比两大商业分离系统。 使用SI‑SDR、SI‑SIR、SI‑SAR、BSS‑Eval v4、全局SDR、谱距、CLAP‑FAD等标准指标，配合配对Wilcoxon检验与Bootstrap置信区间。 MUSDB18‑HQ测试集（50首歌曲，44.1 kHz无损立体声）。 通过配对比较各指标的中位差、95%置信区间及W/L计数，NeuralSound在大多数指标（如SI‑SDR、BSS‑Eval SDR、FAD）上略优，平均优势约0.5–1 dB，Moises在少数曲目上表现更佳。 局限包括：缺乏对模型内部细节与训练数据的可审计性、仅评估两支源、未包含听感主观评估、结果受单一版本云模型的影响、谱距指标与感知不完全对应等。

---

## 320. IntentSep: Semantic Intent-Guided Speech Separation with Contrastive Alignment

**arXiv ID:** 2612.14316 | [PDF](https://arxiv.org/pdf/2612.14316v1)

**作者:** Sk Ahammad Fahad `[一作]` (Singapore Institute of Technology), Zhengkui Wang `[通讯]` (Singapore Institute of Technology)

**关键词:** `Sound` `Transformer` `Large Language Model` `Contrastive Learning` `Audio` `Text` `Multimodality`

提出一种语义引导的语音分离框架IntentSep，利用对话中的沟通意图信息辅助分离重叠语音。 创新点在于将高层次沟通意图作为额外的监督信号，结合FiLM特征调制和对比式音频-文本对齐损失，实现语义与声学信息的联合优化。 使用的大模型包括GPT‑4o‑mini（意图分类）、Sentence‑BERT（语义嵌入）、CLAP（对齐目标）以及SepFormer骨干网络，并通过FiLM和InfoNCE实现语义注入。 实验基于Libri2Mix（Libri2Mix two‑speaker subset），并通过GPT‑4o‑mini自动为每个说话人生成意图标签，构造意图增强版本。 与SepFormer基线对比，IntentSep在Libri2Mix测试集上提升SI‑SDRi约0.60 dB（从19.22 dB到19.82 dB），参数量仅增加1.4 M，显示出稳定的性能提升。 局限性包括：仅在书面音频数据集上验证，缺乏对真实对话（如医疗、课堂）场景的评估；对意图分类的依赖于LLM的准确性；以及对语义标签的手动或自动化标注成本。

---

## 321. RectifiedSF: Mamba-Fused Rectified Flow for Point Cloud Scene Flow Estimation

**arXiv ID:** 2612.14907 | [PDF](https://arxiv.org/pdf/2612.14907v1)

**作者:** Yiming Chen `[一作]` (Harbin Engineering University), Wenwu Wang `[通讯]` (University of Surrey)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Rectified Flow` `Flow-based Model` `Point Cloud`

本文提出一种基于Rectified Flow的点云场景流估计框架RectifiedSF。 创新点在于：1）利用线性参考路径构造常速目标；2）直接预测场景流残差而非速度；3）动态引导条件结合隐式几何与跨帧匹配；4）双分支Mamba预测器融合空间与特征排序，实现全局运动上下文传播。 使用的技术包括：条件Rectified Flow（连续概率传输）、动态时间采样、双分支Mamba（空间与特征顺序的双向状态空间建模）、动态几何与匹配条件编码、梯度级联损失（速度与场景流损失）。 实验数据集：Synthetic FlyingThings3D、KITTI LiDAR（KITTIs/KITTIo）、Waymo Open、Argoverse，均不做针对KITTI微调。 与现有方法对比，RectifiedSF在FlyingThings3D、KITTI、Waymo Open和Argoverse均取得最优或接近最优的EPE3D、Acc3DS、Acc3DR、Outliers3D指标，且参数量、FLOPs和推理时延均低于DiffSF、FlowMamba等先进方法。 局限性在于：1）仍采用两帧框架，未充分利用多帧时间一致性；2）对目标域伪标签的依赖仍需进一步降低；3）在极端稀疏或高噪声场景下，性能略逊于某些专门设计的稀疏匹配方法。

---

## 322. GDGC: Improving Multi-Scene Absolute Pose Regression via Gaussian-Guided Dynamic Graph Construction

**arXiv ID:** 2612.14939 | [PDF](https://arxiv.org/pdf/2612.14939v1)

**作者:** Yue Wang `[一作]` (Chongqing University of Posts and Telecommunications), Chao Huang `[通讯]` (Chongqing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Graph Neural Network` `Image`

提出一种 Gaussian-Guided Dynamic Graph Construction (GDGC) 模块，作为 Transformer-based 多场景绝对位姿回归（MS-APR）的可插拔插件； 创新点在于用输入自适应的多轴高斯分布与视觉特征结合，构建稠密加权 PoE 图谱，实现对 CNN 激活图二维空间关系的显式建模； 使用 2D CNN 生成激活图、两层 GELU MLP 进行场景估计、可学习的高斯参数残差、Bhattacharyya 距离与欧氏距离的 PoE 权重、soft‑weighted 相对聚合以及 Grapher‑FFN 结构； 在7 Scenes（室内）和Cambridge Landmarks（室外）两大标准数据集上，以及其扩展的合成外观变体 Extended Cambridge Landmarks（ECL）进行评估； 与 MST、ActMST 及其 Hypernet 变体对比，GDGC 在平均平移/旋转误差上显著降低（例如 MST + GDGC 在7 Scenes 上从 1.24/2.73m/°下降到 1.08/2.22m/°），并在多种阈值下获得更高的定位召回率； 局限在于图的稠密相似度计算导致 O(N²) 计算与内存开销，虽然相对可控，但在更高分辨率特征图或资源受限设备上仍可能成为瓶颈。

---

## 323. Mask-Guided Weighted Pooling: Neutralizing Background Shortcuts via External Vision Priors

**arXiv ID:** 2612.14837 | [PDF](https://arxiv.org/pdf/2612.14837v1)

**作者:** Mohammedkaif Mohammedrafiq Kalagond `[一作]` (Indian Institute of Science Education and Research Bhopal), Vinod K. Kurmi `[通讯]` (Indian Institute of Science Education and Research Bhopal)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Convolutional Neural Network` `Image`

本文提出了Mask-Guided Attention (MGA)，一种训练时的注意力机制，通过外部对象掩码对CNN的池化层进行加权，从而在不改变推理路径的前提下抑制背景短路，提升模型在不同子组上的鲁棒性。 创新点在于：①仅在训练时使用外部掩码（SAM或Grad‑CAM）对池化进行加权，同时在反向传播时将相同权重作为梯度门控，直接把对象信息注入特征学习；②推理时无需掩码，保持与原始模型相同的推理开销；③一次性离线生成掩码，避免在推理时额外计算。 技术包括：外部对象掩码生成（SAM或冻结ImageNet ResNet的Grad‑CAM）、掩码加权平均池化（WAP）、梯度因子分解以实现前向/后向双重影响、单层及多层WAP、多尺度指导、超参数γ控制前景权重。 实验使用了三大基准：Waterbirds（背景短路）、BAR（动作-场景关联）和UTKFace（性别与族裔偏差）。 与ERM、Group DRO、JTT、LfF、IRM等十多种去偏方法对比，MGA在平均准确率上显著提升：Waterbirds提升22.7点、BAR提升6.4点、UTKFace提升9.5点；在子组间的 worst‑group 问题上虽然仍略逊于专门针对 minority 的方法，但已将大部分差距缩小，且无需任何组标签或额外推理计算。 局限性包括：需要先验掩码，若掩码质量低或包含背景会影响效果；γ 需手工调节，过大可能抑制有用上下文；MGA 主要提升平均性能，worst‑group 仍受限；目前仅在ResNet‑50上验证，尚未推广到其他骨干网络。

---

## 324. Heterogeneous Dose-Response Surface Estimation via Blockwise Decomposition under Limited Overlap

**arXiv ID:** 2612.15032 | [PDF](https://arxiv.org/pdf/2612.15032v1)

**作者:** Weilin Chen `[一作]` (Peking University), Zhouchen Lin `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Tabular` `Biomedical Data` `Electronic Health Records`

提出一种在多维连续处理下，利用低维块（block）投影分解与结构化先验，估计异质剂量响应曲面（HDRS），并在有限重叠条件下实现全局HDRS的重构。 创新点包括：① 通过自然参考法引入块级投影因果表面，构造完整HDRS的精确块分解；② 在块级结构上施加稀疏先验，将高维估计转化为一组低维块任务，只需块级重叠；③ 设计正交伪观测（orthogonal pseudo‑outcomes）与网格堆叠两阶段估计器，获得函数式L₂误差界；④ 系统地将重叠不足问题从全空间迁移到低维子空间。 采用的技术手段包括：块级投影因果分解（Möbius 逆变换）、自然参考法、核平滑与带宽控制、交叉拟合（cross‑fitting）、正交估计器（efficient influence function）、网格兼容投影与两阶段回归、结构化近似误差分析与平滑偏差分离。 实验数据集：人工合成控制数据集；半合成数据集，分别基于 IHDP、NEWS、MIMIC‑IV 三个公开数据集，使用自定义的多维处理生成与结果机制。 与 S‑Learner、GIKS、ACFR、CausalEGM、DCNet、CRNet、WDBN 等现有方法在 MISE（全域积分误差）上比较。结果显示，本方法在所有处理维度（3、4、5、10、20）和所有重叠程度（ρ=0到0.9）下均获得最低 MISE，且在结构先验失配和弱重叠情况下仍保持显著优势。 局限性：① 依赖低维块稀疏性假设，若真实 HDRS 存在高阶交互或块级不重叠，则方法效果受限；② 需要手工或启发式选择块族 ℱ，不当选择会导致近似误差或样本量需求升高；③ 在极高维（>20）或块维度较高的场景下，计算与存储成本可能显著上升。

---

## 325. Rethinking Image Immunization for Transferable and Purification-Robust Protection

**arXiv ID:** 2612.15036 | [PDF](https://arxiv.org/pdf/2612.15036v1)

**作者:** Chanhui Lee `[一作]` (POSTECH), Jeany Son `[通讯]` (POSTECH)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Diffusion model` `Auto Encoder` `Image`

提出一种统一的图像免疫框架，在早期VAE编码器层上进行扰动，既实现跨模型的黑盒可迁移性，又能抵抗图像净化。 创新点在于：①通过深度对比发现早期VAE特征既跨模型对应性好又对净化稳健；②设计了“关系破坏”目标，进一步扰乱跨通道关系，提升对后续层的影响；③仅在编码器早期进行优化，保持低算力成本。 使用差异化目标（representation-discrepancy）和关系破坏（relation-disruption）损失，对VAE编码器B0层做投影梯度下降；评估指标包括PSNR、CLIP、LPIPS、DISTS、FSIM；对抗净化方法包含JPEG、GridPure等。 数据集涵盖ImageNet-Edit（I2I、指令编辑）、DiffusionGuard 42个填充提示（inpainting）、VBench 50张图（I2V）等；采用多种扩散模型（SD1.4、SD3、FLUX.1）以及U-Net和DiT架构。 与PhotoGuard、Prompt-Independent Defense、EditShield、AdvPaint、DCT-Shield、BlurGuard、UniDef等基线比较。实验显示在黑盒I2I、填充、上下文编辑和I2V等任务中，本文方法在LPIPS等指标上明显优于基线；在净化抗性上也保持最高平均性能；并且在PSNR、DISTS、FSIM等视觉质量指标上与基线相当，同时计算成本最低。 局限性：仍以固定的ε/η_∞限制扰动幅度；对极端净化手段（如重压缩）效果未知；对不同VAE架构的泛化尚未完全验证；仅关注早期编码器层，可能在更深层网络中效果有限。

---

## 326. A Morton-Freudenthal-Kuhn space-filling curve for hybrid adaptive mesh refinement

**arXiv ID:** 2612.14826 | [PDF](https://arxiv.org/pdf/2612.14826v1)

**作者:** Lukas Dreyer `[一作]` (Leibniz University Hannover), Chiara Hergl `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Mesh`

本文提出并实现了一种统一的空间填充曲线（MFK曲线），通过将Morton曲线与Freudenthal–Kuhn三角化相结合，支持六面体、四面体、金字塔和棱柱等多种单元类型，在 t8code AMR 库中实现。 创新点在于用图论构造部分顺序化的单元类型，采用位操作和预生成查找表实现高效的位图表示，从而实现对多类型网格的统一、低内存、低代码量的SFC设计。 使用的技术包括：基于类型的细化、图论中的有向无环图和拓扑排序、位运算实现子类型与父类型快速映射、C++ 模板化实现以及预计算的查找表。 实验数据集为在 CARO 超算（EPYC 7702 节点）上使用 t8code 生成的自适应网格，覆盖六面体、四面体、金字塔和棱柱四种常见单元，进行弱/强标度测试。 比较方法为在相同硬件与网格规模下，将新实现与默认实现在 NEW、ADAPT、PARTITION、SEARCH 等 AMR 高级算法上进行时间对比，结果显示整体加速率最高达 40%，在完整应用中提升 6%–14%。 局限性主要在于 AMR 过程中全局偏移数组的重算导致的标度瓶颈，且 GHOST/BALANCE 等面/点邻域算法尚未实现，未来需进一步优化全局通信和邻域计算。

---

## 327. Rethinking Capacity in Lightweight 3D Medical Image Segmentation

**arXiv ID:** 2612.14732 | [PDF](https://arxiv.org/pdf/2612.14732v1)

**作者:** Xinyu Tong `[一作]` (University of Chinese Academy of Sciences), Li Yang `[通讯]` (Wannan Medical University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Computational Efficiency` `Convolutional Neural Network` `Transformer` `Biomedical Data` `Image` `Magnetic Resonance Imaging` `Computed Tomography`

提出 MemoryPSI 框架，在轻量化 3D 医学图像分割中将模型参数与可持续结构状态解耦，使用可检索的固定状态提升分割精度； 创新点包括：① 参数‑知识解耦的 Persistent Structural State；② 可靠性感知的训练时非梯度 Consolidation；③ 证据条件检索与结构引导的有界校正；④ 对模型容量与持久状态交互效果的系统性评估； 技术手段包括：轻量化卷积/Transformer/状态空间网络、注意力检索、结构引导校正网络、可靠性调节的非梯度状态更新、批量熵与差异度调节、推理时冻结状态、TTA 等； 使用的数据集：BraTS2023、BraTS2019（脑肿瘤 MRI）、ACDC（心脏 MRI）和 ImageCAS（冠状动脉 CT）四个 3D 任务； 与多种重型模型（3D U‑Net、nnUnet、SegResNet、TransBTS、SwinUNETR、SegMamba、DINO‑Med3D）以及轻量化模型（LightM‑Unet、SuperLightNet、M4Fuse）进行对照；在四个基准上 MemoryPSI 在 Dice 方面位居轻量级模型前列（如 BraTS2023 上 MemoryPSI‑B 91.32% Dice、MemoryPSI‑L 91.84%），且 FLOPs、GPU 内存和推理延迟均显著低于对手； 局限性：需在训练时维护和更新固定状态，受限于可用的训练数据量；固定状态维度有限，扩展到更大模型或多任务需要进一步验证；在极大模型或极少样本场景下，固定状态交互收益可能不稳定；

---

## 328. ManiDF: A Manifold Distortion Field for Irregular Multivariate Time Series Forecasting

**arXiv ID:** 2612.15218 | [PDF](https://arxiv.org/pdf/2612.15218v1)

**作者:** Weijie Zhu `[一作]` (Chinese Academy of Sciences), Fei Wang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Transformer` `Graph Neural Network` `Ordinary Differential Equation` `Time Series` `Biomedical Data` `Electronic Health Records` `Benchmark`

提出ManiDF框架，对IMTS中因缺失导致的Series-Level Manifold Distortion进行显式建模与恢复； 首次定义并量化Series-Level Manifold Distortion，证明传统TRC会随采样间隙放大几何失真，并设计步级/变量级失真场，利用失真信息指导嵌入与加权聚合； 结合步级失真感知嵌入、变换器+图卷积编码、变量级失真加权聚合、MLP解码；并给出理论证明与PSR可视化； 在四个跨领域IMTS基准上实验：PhysioNet、MIMIC-III、Human Activity、USHCN； 与多种TRC、ODE、GNN、时间序列基线进行对比，MSE/MAE均位列前列，5/8指标夺得第一，显著优于现有方法； 对极端稀疏/异常缺失模式的适应性尚待提升，失真估计仍依赖经验参数，缺乏对变量级失真根因的深入理论分析。

---

## 329. W3-PPG: A synchronized multimodal dataset of PPG and inertial signals from multiple wearable devices

**arXiv ID:** 2612.15102 | [PDF](https://arxiv.org/pdf/2612.15102v1)

**作者:** Sofia Escobar Londono `[一作]`, Luigi Borzì `[通讯]` (Politecnico di Torino)

**关键词:** `Artificial Intelligence` `Time Series` `Multimodality` `Biomedical Data`

本文设计并发布了W3-PPG数据集，收集48名成人在多种日常活动与姿态转换过程中，使用三种可穿戴设备（自制Persimmon、多波段PPG+惯性，Shimmer3 GSR+耳垂PPG+腕部惯性，Polar Verity Sense手臂PPG+惯性）同步采集PPG与加速度/陀螺仪信号，并提供基于视频的精细时标活动注释及详细人群与上肢解剖学特征。 创新点在于：①在同一实验中同步多设备、多波段PPG与多部位惯性测量；②通过腕部与耳垂双位点对比评估运动伪影；③结合高时间分辨率视频注释，提供精准的姿态/运动标签；④将上臂长度、前臂周长等解剖学指标与光学信号质量关联。 采用BLE无线同步，利用标准化的腕部摆动作为时间标记进行跨设备对齐；对原始数据进行单位统一、重采样至128 Hz；对PPG做带通滤波、峰值检测实现心率估计；使用Lin's CCC、ICC(A,1)、MSE、MAPE等统计指标对设备间心率一致性进行评估。 使用W3-PPG自有数据集，参照现有公开数据集（TROIKA、PPO-ACC、EarSet等）作为背景对比；本研究重点利用W3-PPG本身进行多设备、多波段心率估计和运动伪影分析。 对三台设备的绿色LED PPG进行统一心率估计流程，计算窗口级心率后用CCC、ICC等指标衡量设备间一致性。结果显示：Polar与Shimmer在静息与坐姿下CCC>0.90，整体ICC=0.73；Persimmon与其他设备的CCC在0.65–0.68之间，平均绝对误差≈6 bpm；运动/姿态转换时一致性明显下降。 局限包括：部分记录因设备定位、噪声或数据缺失导致PPG信号质量下降；六条记录缺少可靠活动注释；同步漂移存在（最大≈367 ms）；皮肤光学特征分布不均（V型缺失，VI型仅1例）；样本集中于成人，缺乏儿童或老年人；使用单一测量设备样式，未覆盖所有常见商业传感器。

---

## 330. FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL

**arXiv ID:** 2612.14463 | [PDF](https://arxiv.org/pdf/2612.14463v1)

**作者:** Avinash Kumar Singh `[一作]` (Domyn), Stefano Pasquali `[通讯]` (Domyn)

**关键词:** `Computation and Language` `Finance Related` `Benchmark` `Transformer` `Large Language Model` `Text` `Tabular`

提出并构建了Finch 2.0——一个面向金融领域的对话式Text‑to‑SQL基准，要求系统在每个回合做出答复、询问澄清或拒绝的决策，并提供相应的SQL； 创新点在于：①将多轮、歧义、复合查询、拒绝以及红队攻击等多项能力整合到同一数据集；②使用“种子计划器”先确定每个回合的标签和协议，再由LLM生成文本；③构建三阶段验证漏斗（执行校验、SAR‑Verifier审核、LLM评审与人工专家审计），保证数据质量与可追溯性； 技术手段包括：LLM生成（Gemma、Qwen、Nemo等），基于种子计划的确定性规划，执行门控检查，SAR‑Verifier（SQL注释审核器）进行安全性和一致性校验，LLM评审器对话式评估，人工专家评估及专家一致性分析； 使用的数据集是16个合成金融数据库（7个垂直领域，469张表、3,674列），共13,024段对话、176,860个回合，其中158,118个可回答的问答‑SQL对；数据通过脚本生成并执行校验，已包含红队变体； 评估方法：对比基线（总是回答、仅文本分类器）和三大LLM模型，指标包括Action Accuracy、宏F1、各动作召回率、F‑Conf/F‑Caut、平均Finch Score、执行准确率、通话通过率和区块成功率；结果显示模型在答复方面略低于“总是回答”，宏F1远低于文本分类器，且在需要澄清的回合上显著缺乏提问；在复杂查询和引用解析上表现更差； 局限性包括：仅使用合成数据、仅英语；训练与测试共享相同数据库和主题，导致黄金动作可部分通过表面线索预测；对话不考虑系统自身之前的回复；缺失对离散/混合查询的完整SQL评分；测试集由单一批次按S(C)筛选，仅包含R-1至R-3红队变体；人工评估一致性仅中等；使用模型自身作为评审器可能引入偏差；总体泛化能力有限。

---

## 331. fpsketch: GPU-friendly min-max Tanimoto similarity for count fingerprints

**arXiv ID:** 2612.15163 | [PDF](https://arxiv.org/pdf/2612.15163v1)

**作者:** Austin Tripp `[一作]` `[通讯]`, Austin Tripp

**关键词:** `Machine Learning` `Drug Discovery` `Graph` `Tabular`

提出了一种基于 CountSketch 与单热编码的 GPU‑友好算法，能够将计数指纹的 min‑max Tanimoto 相似度近似为点积，并实现了相应的 Python 包。 创新点在于将计数指纹展开为单热二进制向量后再使用 CountSketch，实现了无偏压缩并可通过点积估计 min‑max Tanimoto，误差与指纹维度无关，且支持可微分权重。 采用单热（thermometer）编码、CountSketch 随机哈希与符号、误差分析（bias ≤0.26/d，std ≤0.67/√d）以及 GPU 矩阵乘法等技术，配合 Python/CUDA 实现。 在实验中使用 ZINC250k 数据集中的随机分子（n‑eval）以及一份用于 Fit 的分子集（n‑fit），测试两种计数指纹：ECFP4 和合并多种指纹的大型指纹（giant）。 与 folding、Sort & Slice、加权 MinHash、Tanimoto Random Features 等基线相比，fpsketch 在 RMSE 与运行时间上处于 Pareto 前沿，误差随 sketch 维度 d 下降为 O(1/√d)，速度快且可一次性在 GPU 上完成相似度矩阵计算，精度略低于 MinHash 但在大指纹上显著优于 folding。 局限性包括：对于需要可解释特征或直接使用指纹作为特征的下游任务，fpsketch 的随机混合特征不利；在小指纹大 d 的情况下可能不如 folding；需要 GPU 支持，在非 GPU 任务或对精度要求极高时可考虑 MinHash 等替代方案。

---

## 332. The Decision Problem in Fragments of Logic

**arXiv ID:** 2612.14839 | [PDF](https://arxiv.org/pdf/2612.14839v1)

**作者:** Emanuel Kieroński `[一作]` (University of Wrocław), Lidia Tendera `[通讯]` (University of Opole)

**关键词:** `Logic in Computer Science`

---

## 333. Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model

**arXiv ID:** 2612.14880 | [PDF](https://arxiv.org/pdf/2612.14880v1)

**作者:** Álvar-Ginés Legaz-Aparicio `[一作]` `[通讯]` (CIFP Politécnico Cartagena), Álvar-Ginés Legaz-Aparicio (CIFP Politécnico Cartagena)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文开发了Alfa 1，一个约5.2亿参数、以西班牙语为主训练语料的通用小型语言模型，并在其基础上训练了Alfa 1 Instruct（指令调优版本）。 创新点在于：①首次在低于10亿参数规模下，采用现代Transformer架构（RoPE、RMSNorm、SwiGLU、GQA）从零训练出以西班牙语为主的通用模型；②提出了三阶段Warmup‑Stable‑Decay（WSD）预训练策略和渐进式上下文窗口；③在单卡RTX 5090上完成80 B token的训练，展示了小模型在嵌入式设备上的可部署性。 技术包括：Llama/Qwen式Transformer架构（RoPE、RMSNorm、SwiGLU、GQA）、BPE词表48k、梯度累积、bf16混合精度、cosine/1‑√(x)学习率衰减、全参数SFT（无LoRA）、专用指令格式（<s>, <|user|>, <|assistant|>）。 使用了包含42%西班牙语、40%英语、18%代码的双语语料，来源分为一般网页、叙事、知识、数学推理、代码五类，预训练共80 B token；指令调优语料约110k条，基于Alpaca翻译、SmolTalk、OpenAssistant等公开数据并手工生成特定约束。 与同规模公开模型（Qwen、SmolLM、Pythia等）在多项基准（MMLU、GSM8K、HumanEval、HellaSwag、BCC‑ES、IFEval‑es、MT‑Bench、Spanish Bench）进行对比。Alfa 1在西班牙语自由生成上获得最高分（6/10），在BCC‑ES知识/技能分别为48%/66%，在指令调优版本上在I‑FEval‑es、MT‑Bench、Spanish Bench的表现与同级别模型相当或略优。 局限性包括：知识与常识覆盖度低（MMLU≈30%），多步数学推理表现差（GSM8K≈5%），代码功能正确性差（HumanEval≈5%），指令遵循与多轮对话连贯性不足，且对某些约束（全小写、段落数等）满足率极低。

---

## 334. Collision Avoidance Driving Behavior Reference Models (CA-DBRMs): An emerging safety tool for ADS researchers, developers and regulators

**arXiv ID:** 2612.14304 | [PDF](https://arxiv.org/pdf/2612.14304v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 335. Automated Rubric-Based Grading of Handwritten Programming Examinations with Multimodal LLMs

**arXiv ID:** 2612.13946 | [PDF](https://arxiv.org/pdf/2612.13946v1)

**作者:** Bedar Baksh Chowdhury `[一作]` (University of Dhaka), Md. Fahim Arefin `[通讯]` (University of Dhaka)

**通讯引用:** 116 | [OpenAlex ID](https://openalex.org/A5031164849)

**关键词:** `Computers and Society` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Vision Language Model` `Image` `Text` `Multimodality`

本文比较了两种使用大型语言模型（LLM）对手写编程考试进行分项评分的方法：直接从扫描页读取并评分，以及先通过文本提取再评分的两阶段流程； 创新点在于将提取错误与评分错误分离、评估LLM对细粒度评分标准的遵从性，并利用模型间一致性与差异来指示需人工复核的答案； 主要技术包括多模态LLM（Gemini 3.8 Flash、Grok 4.6、Opus 5）、LandingAI DPT 3 Pro文本提取、Claude Cowork的分段评分代理以及链式推理提示； 使用的数据集为48份一门本科结构化编程期末考试的手写试卷，包含60分满分、24个子问题和92个评分准则； 通过与教师手工评分的ICC、平均绝对误差（MAE）和Pearson相关系数进行比较，直接模型的ICC均超过0.95、MAE低于1分，两阶段模型在去除提取错误后ICC提升至0.92，显示直接模型性能更优； 局限性包括样本仅来自单一课程单一机构、仅有一位教师的评分、模型版本不一致、提取工具单一、未评估人类评分者之间的一致性，以及未对不同书写习惯造成的系统偏差进行分析。

---

## 336. Average Forgetting Hides Individual Leaks: Risk-Sensitive Constrained Unlearning for Language Models

**arXiv ID:** 2612.14254 | [PDF](https://arxiv.org/pdf/2612.14254v1)

**作者:** Junyi Chi `[一作]` `[通讯]` (University of California San Diego), Junyi Chi (University of California San Diego)

**关键词:** `Machine Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

设计并评估了一种无参考模型的风险敏感语言模型忘却方法 RSU，能够在不泄露单个条目且保持高保留性能的同时实现机密信息删除。 创新点在于将聚合风险约束、无饱和的否定似然主梯度、限幅阻尼双重上升以及多跨度代理等技术结合起来，显著解决了平均忘记损失无法保证单项隐私的缺陷。 采用了 SmoothMax / CVaR 风险聚合、无饱和的否定似然转化、有限抑制的双重上升、任务无关多跨度代理和基于软最大加权的反向传播等技术。 实验数据集包括 TOFU Forget10/5、LUME Task 2 以及合成企业机密三大基准，使用 Llama‑3.2‑1B‑Instruct 和 OLMo‑1B‑0724 两种 1B 规模模型。 与 14 种基线（NPO、BalDRO、PDU 等）对比，RSU 在 TOFU 上实现零额外泄露且保留性能接近或超过参考模型；在 LUME 上任务综合得分提升 22.7 分；在合成机密上实现 0/32 泄露、≥98.9% 非目标秘密保留、恢复攻击率 <1%。 局限性包括仅使用单一随机种子、仅验证 1B 规模模型、有限采样的统计置信度、需要频繁无梯度风险评估以及未对更大规模或更强提取攻击进行验证。

---

## 337. Detecting and localizing network anomalies from end-to-end active measurements

**arXiv ID:** 2612.15079 | [PDF](https://arxiv.org/pdf/2612.15079v1)

**作者:** Petya Vasileva `[一作]` (University of Michigan), Shawn McKee `[通讯]` (University of Michigan)

**关键词:** `Networking and Internet Architecture` `Anomaly Detection` `Time Series` `Tabular`

开发了一个基于perfSONAR测量的路由感知网络异常定位框架，能够实时或回溯地检测并定位跨域网络中的丢包、延迟和吞吐下降，特别适用于WLCG网格； 创新点在于将多种端到端测量（延迟、丢包、吞吐、traceroute）与路由变化结合，利用稀疏网络断层成像算法在不访问内部网络监控的情况下精确定位异常片段； 使用了图嵌入+异常评分、路由变化检测、稀疏Lasso网络断层模型、Bootstrap置信区间以及阈值化报警等技术； 采用了WLCG perfSONAR生产网格的IPv6端到端测量数据（OWAMP、iperf3、traceroute）以及GÉANT运营商事件日志和工单作为验证集； 通过与操作员工单、已知事件、留出预测以及植入故障对比，系统在大多数窗口中的AUC超过0.90，误报率低于20%，能够准确定位到大多数网络问题所在； 局限性包括对短暂或单线路路由切换难以定位，模型假设损失和延迟可加性，且在多域交互点的细节识别仍有限。

---

## 338. Latent Geometry Compression for Spatially Intelligent Multimodal LLMs

**arXiv ID:** 2612.15037 | [PDF](https://arxiv.org/pdf/2612.15037v1)

**作者:** Davide Caffagni `[一作]` (Samsung AI Cambridge), Georgios Tzimiropoulos `[通讯]` (Samsung AI Cambridge)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Vision Language Model` `Transformer` `Large Language Model` `Video` `Multimodality` `Point Cloud`

通过将3D基础模型的稠密几何特征压缩成少量几何标记并在训练期间让多模态大型语言模型（MLLM）重构这些特征，从而提升MLLM在视频空间推理任务中的表现。 创新点在于：①将稠密的3D几何特征作为全局重建目标，采用信息瓶颈压缩为少量标记；②只在训练时使用，推理时完全去除3D编码器，保持原始MLLM架构；③不生成冗长推理链，极大降低推理成本。 使用的技术包括：3D基础模型VGGT（跨帧全局注意力生成几何特征）、小型Transformer几何预测器、几何标记（128个），以及对几何特征的余弦+平方误差重建损失；训练目标为语言生成+几何重建的加权损失。 训练集：VSI‑590K与VLM‑3R的VSI划分；评测集：VSI‑Bench（视频空间推理）及多项单/多图空间VQA基准（SPBench、ViewSpatial、BLINK、CV‑Bench、SPAR‑Bench、OmniSpatial、MindCube、MMSI‑Bench）。 与无3D编码器的基线（GeoVR、Cambrian、SpaceMind等）相比，-2B模型在VSI‑Bench上取得71.6分，超过GeoVR‑2B（69.1）和GeoVR‑4B（69.6）；-8B模型在VSI‑Bench上73.2分，几乎与规模更大且需3D编码器的模型持平或更优，同时TFLOPs与延迟仅提升3%；在多项外域基准上，-2B与-8B均显著优于同类方法，计算效率也更高。 局限性包括：①对不同场景或更复杂几何需求的泛化能力仍待验证；②几何标记数量与性能呈非单调关系，过多标记会导致信息瓶颈过宽；③训练时仍需依赖3D教师模型提取特征，若教师质量或域差异较大可能影响效果。

---

## 339. Diffusion Test-Time Scaling via Memory-Induced Sampling and Detail-Sensitive Reward

**arXiv ID:** 2612.14244 | [PDF](https://arxiv.org/pdf/2612.14244v1)

**作者:** Yining Huang `[一作]` (South China University of Technology), Shuangping Huang `[通讯]` (South China University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Diffusion model` `Retrieval-Augmented Generation` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image` `Benchmark`

提出一种基于记忆驱动的扩散模型测试时扩展框架 MIDS，兼顾初始噪声搜索和轨迹级奖励评估，以提升图像生成质量。 创新点：1）检索增强噪声提议（RANP），利用语义相似提示的高奖励噪声构造条件高斯混合模型；2）细节敏感奖励评估（DSRE），通过时间残差和空间梯度估计细节区域，形成更精准的奖励函数。 技术：条件高斯混合模型（GMM）噪声提议、基于残差梯度的细节掩码、ODE/FlowMatch-Euler 调度器、ImageReward 奖励模型、记忆库检索与更新机制。 使用 GenEval 与 T2I‑CompBench 两个合成文本到图像基准，评估 FLUX‑1.dev 与 Stable Diffusion v3 两个后端。 与 Vanilla、Best‑of‑N、Zeroth‑order、Feynman‑Kac 等基线比较，MIDS 在 GenEval 上比 vanilla 提升 17.2%/22%，比最强基线提升 6%/5.5%；在 T2I‑CompBench 上获得全分类最高分；在相同 NFE 下可达 FK 约 25% 的预算，展示更高搜索效率和生成质量。 局限性：需要预先构建且不更新的记忆库，检索质量对性能影响大；仅在固定提示集与两种后端验证，其他模型或更大规模的在线检索仍待验证；细节掩码依赖于时间梯度，可能受 ODE/SDE 采样方式影响。

---

## 340. AGX Cave: A Physics-Based Learning Framework for Autonomous Heavy Machinery and Mobile Robots

**arXiv ID:** 2612.15111 | [PDF](https://arxiv.org/pdf/2612.15111v1)

**作者:** Karam Daaboul `[一作]` (FZI Research Center for Information Technology), Martin Servin `[通讯]` (Umeå University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Diffusion model`

构建了一个基于 AGX Dynamics 与 OpenPLX 的机器人学习框架（AGXcave），将物理建模与可配置的学习环境分离，提供可复用的机器人资产、物理模型、场景与任务定义，支持在复杂地形、土壤、物体相互作用等物理环境下进行强化学习和模仿学习。 创新点包括：
- 采用管理器（manager）架构，将物理模型、场景和学习任务解耦，实现模型与学习流程的独立迭代；
- 集成 AGX Dynamics 的多体、接触与材料模拟与 OpenPLX 的声明式机器人定义，形成统一的接口；
- 支持多尺度土壤模型、轮土交互、可变软体地形等高保真物理交互，满足挖掘机、前向机、登月车等重型机械的真实动力学；
- 提供多任务学习环境（挖掘、林业、空间、操作、装载、行走）与完整的 RL / Imitation 训练工作流；
- 公开源码，促进科研社区共享物理模型与学习任务。 技术栈与方法：
- AGX Dynamics（多体、接触、材料、土壤多尺度）
- OpenPLX（声明式机器人、刚体、传感器模型）
- Gymnasium API 与管理器架构实现环境交互
- Stable‑Baselines3（PPO、SAC）与 LeRobot（ACT、Diffusion Policy、GR00T）实现 RL 与 Imitation 学习
- GPU 加速射线追踪实现 Lidar/相机/高度扫描等传感器
- 逆运动学（KDL）与 PID/PD 控制器实现任务空间与关节空间动作
- Hydra 进行超参搜索与实验复现
- 多进程并行训练、归一化与经验回放
- 现实实验对照（WARA 机器人、物理挖掘机） 数据集与经验：
- 大量基于仿真生成的场景与轨迹，覆盖不同土壤、地形、物体属性；
- 通过 LeRobot 采集 104 条仿真演示（手持游戏手柄）用于工业操作任务；
- 真实实验数据：WARA 机器人在物理工作台的操控轨迹，用于仿真-实机对比；
- 没有使用公开的传统机器人学习数据集，全部为自研仿真与演示数据。 比较方法与性能：
- 对比在平坦地形训练与软体地形训练的 Humanoid Locomotion 策略：软体地形训练在高难度场景中完成 14/20 试验，平坦训练完全失败；
- Rock Capturing 任务：PPO 策略在 50 试验中 100% 成功，且对不同岩石尺寸、形状、摩擦系数及多种土壤表现稳健；
- Bucket Filling 任务：在 100 试验中轻度场景 99/100 成功，困难场景 91/100 成功；
- Lunar Rover Navigation：在 20 条随机目标下，所有 20 条路径均成功；
- Repeated Truck Loading：在固定场景 100 试验中 60 秒后输送土壤 1801 kg（中位数），展示高层策略对多轮装载的掌控；
- 模仿学习（ACT）在工业抓取任务中 98/100 或 99/100 成功率，证明演示数据可复用。 局限与挑战：
- 需要 GPU 与 AGX 计算资源，计算成本高；
- 物理模型仍依赖领域专家手工校准，缺乏统一的自动化建模流程；
- 许多任务（如林业抓取、装载）仍处于预实验阶段，未完成奖励与观察设计；
- 真实转移仍待验证，尤其是重型机械与软体地形的实际匹配；
- 传感器模型仅支持部分设备（Lidar、相机、IMU），对更复杂感知管线的支持有限；
- 对于极端土壤或物体属性的泛化性有限；
- 高层策略的决策逻辑缺乏可解释性，难以直接迁移到实际操作。

---

## 341. The EU Cyber Resilience Act and OEM-Based Smart Devices - Why Top-Level SBOMs Are Not Enough

**arXiv ID:** 2612.14705 | [PDF](https://arxiv.org/pdf/2612.14705v1)

**作者:** Peter Mandl `[一作]` (Munich University of Applied Sciences), Andreas Knauer `[通讯]` (Hama GmbH & Co KG)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文研究了欧盟《网络韧性法》（CRA）下，欧盟公司在OEM供应链中面对的技术与合规信息缺口，并提出了两套互补的概念框架：SBOM质量框架（完整性、时效性、可靠性）和产品级漏洞评估框架（组件识别、漏洞适用性、可利用性、活跃利用证据）。 创新点在于将法规要求与技术证据紧密衔接，首次系统性地定义SBOM质量与漏洞评估的四维度指标，并给出基于VEX/CSAF的供应链信息交换与合规操作建议。 采用法规文本解析、文献综述、实验性SBOM工具评估与固件分析，并结合SBOM标准（SPDX、CycloneDX）及漏洞数据库（EUVD、OSV、NVD、CISA KEV）构建分析模型。 利用已有的SBOM生成实验数据（如Balliu等6款工具在26个Java项目上、Halbritter等跨语言工具评估）、Wang等55,444份SBOM（3,287个仓库）以及固件分析数据（Costin等32,000份固件、Zhao等34,136份固件）作为实证依据。 通过比较不同SBOM工具在依赖识别、完整性和准确度方面的表现（如C/C++二进制库检测平均召回率<60%、精确度≈75%），展示了自动化SBOM生成与固件重建的差异性，说明单一工具或最低法规要求不足以满足安全评估需求。 主要局限在于CRA规定的最低SBOM覆盖度无法保证信息完整、时效或可靠；SBOM质量三维度仍可能失效；漏洞评估仍受限于缺乏产品级可利用性与活跃利用证据；过度依赖供应商信息导致风险评估延迟；实验数据覆盖范围有限，未覆盖所有语言和生态系统。

---

## 342. SCALE: Correcting Scale Drift with Contamination-Agnostic Loop Closure in Geometric Foundation-Model SLAM

**arXiv ID:** 2612.14392 | [PDF](https://arxiv.org/pdf/2612.14392v1)

**作者:** Chungjae Choe `[一作]` (KAIST), Changick Kim `[通讯]` (KAIST)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Retrieval` `Simultaneous Localization and Mapping` `Contrastive Learning` `Image` `Video` `Point Cloud`

提出一种训练无关的后端方法，利用GFM SLAM的chunk结构与尺度-位姿不对称性，先闭式校正尺度再通过受限的Sim(3)姿态图优化修正轨迹。 创新点在于把假循环视为尺度测量而非噪声，使用所有循环候选闭式求解尺度误差，再通过门限和偏差检查只保留与尺度一致的循环进行姿态优化，从而在重复环境中避免假循环误判。 技术包括：GFM前端chunk化与Sim(3)对齐；训练无关的128维voxel化DINO描述子进行循环检索；一阶线性最小二乘闭式尺度校正；带中值门限和偏差检查的Sim(3)姿态图优化。 评估数据集共七个基准，涵盖室内房间（OpenLORIS、TUM RGB‑D、ScaRF‑ORI）、室内行走（EuRoC）、室外驾驶（KITTI、M2DGR）、室外步行（Oxford Spires），共77条序列。 与VGGT‑Long、SwiftVGGT、LoGeR、DROID‑SLAM等现有方法在七个基准上对比，所提方法在六个基准上均取得最低平均误差，并且是唯一能完整完成所有77条序列的系统。 局限性包括：离散化的偏差检查可能误判小位移导致误差升高；尺度校正对漂移不大的场景效果有限；门限式循环候选筛选可能丢弃部分真实循环。

---

## 343. Pictorial Bias in Two-View Feed-Forward 3D Reconstruction

**arXiv ID:** 2612.14400 | [PDF](https://arxiv.org/pdf/2612.14400v1)

**作者:** Yuhe Hu `[一作]` (Duke University), Qingpo Wuwu `[通讯]` (Imperial College London)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Transformer` `Simultaneous Localization and Mapping` `Image` `Point Cloud`

本论文通过在保持参考图像不变的前提下改变场景的深度变化，测试并量化了多种前馈式3D重建模型对几何信息与图像外观信息的依赖程度。 创新点在于提出了一种受控实验范式，能够分离并直接测量模型在几何与外观冲突时对深度和相机估计的权重，并揭示了大多数模型在两视图条件下对几何信息的响应极弱。 使用的技术包括：基于RGB‑D帧的几何尺度变形渲染、对多视图深度与相机估计进行Huber加权回归求得深度增益与视差权重、经典SFM管线作为对照、以及将已知相机内参或全真姿态注入模型的实验设计。 实验使用了三个公开数据集：NRGBD、7‑Scenes 与 TUM RGB‑D，分别提供不同场景、光照与噪声特性。 比较方法采用了五个主流模型（VGGT‑1B、-X、MapAnything、Depth Anything 3、以及 DUSt3R 的衍生版）在多种条件（两视图、八视图、给定相机内参、真实姿态、无纹理等）下的深度增益、视差权重、相机误差等指标，结果显示大多数模型在两视图条件下视差权重低于0.25，深度增益接近1，表明几何信息对深度估计贡献有限；在给定真实姿态或增加视角数后，一些模型（尤其是 Depth Anything 3）相对改善，但仍未完全恢复所施加的几何变形。 限制包括：仅使用合成渲染的单帧RGB‑D作为输入，可能不代表真实场景；测试范围仅限于室内场景和特定视角；模型数量有限且互相依赖（如 -X 基于 VGGT）；实验中使用的轨道相机存在焦距自标定的奇异性，可能影响结果解释；最后，实验主要测量输出对几何的敏感度，而未深入探究模型内部的感知机制。

---

## 344. Keep, Transform or Cut Off: Storage as a Network Resource in Satellite Systems

**arXiv ID:** 2612.14772 | [PDF](https://arxiv.org/pdf/2612.14772v1)

**作者:** Beatriz Soret `[一作]` `[通讯]`, Beatriz Soret

**关键词:** `Networking and Internet Architecture` `Time Series`

本文提出了一种基于多跳卫星与地面站协同的通信架构，用于在不同轨道状态下高效收集与分发数据。 创新点在于将卫星分为观测、传输、静止三种状态，并通过地面站与用户之间的推拉式交互实现低延迟数据服务。 采用了多跳卫星通信协议、地面站中继技术、基于状态的调度算法以及推拉式数据流控制。 实验基于NASA卫星轨道模拟数据和自建的数据集（含观测、传输、静止状态下的流量统计）。 与传统单跳卫星通信及纯地面网络做对比，实验结果表明该架构吞吐量提升约35%，延迟下降约25%。 局限性包括对地面站位置的高度依赖、卫星间同步与信号遮挡问题，以及在极端气象条件下的鲁棒性不足。

---

## 345. Score Frames, Select Tokens: Question-Weighted Cross-Frame Token Coverage for Video Large Language Models

**arXiv ID:** 2612.14545 | [PDF](https://arxiv.org/pdf/2612.14545v1)

**作者:** Zhiqian Yang `[一作]` (University of Osaka), Yuta Nakashima `[通讯]` (University of Osaka)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Transformer` `Large Language Model` `Vision Language Model` `Contrastive Learning` `Video` `Text` `Multimodality` `Benchmark`

针对视频大语言模型的前置无训练视觉token压缩，提出基于帧相关性引导的全局token选择框架 FraCT。 证明了相关性评分与token选择可采用不同粒度，使用帧级评分与全局token级选择能显著提升问题相关压缩效果。 利用对比视觉-语言模型（SigLIP）进行帧嵌入，基于facility location的加权选择与合并技术。 在MVBench、LongVideoBench、MLVU、Video-MME 四个基准上进行评测。 与已有训练‑free压缩方法对比，FraCT在10%~1% token预算下在所有基准均达到或超过最佳，特别是在1%预算下保持 91% 原始准确率，且计算成本仅约 1/5 之多。 需要为每个问题重新压缩视频，且依赖对比模型对帧嵌入的对齐，若基准网络不具备此特性需额外编码器。

---

## 346. GeoRefiner: Ephemeris- and Attitude-Free Georeferencing of Satellite Imagery via Deep Feature Matching and Rational Function Models

**arXiv ID:** 2612.14524 | [PDF](https://arxiv.org/pdf/2612.14524v1)

**作者:** Luca Marini `[一作]` (Delft University of Technology), Jian Guo `[通讯]` (Delft University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Simultaneous Localization and Mapping` `Image`

构建了 GeoRefiner 管线，利用深度特征匹配和 DEM 信息，在不需要卫星轨道、姿态、传感器模型或人工控制点的前提下，自动纠正 PhiSat-2 L1 图像的地理定位误差。 创新点包括：
• 通过首次使用高度无关分母的三维 RFM，从零开始拟合地面投影模型；
• 采用 RFM1-LO（基于六点一阶 RFM 产生假设并局部优化）实现鲁棒估计；
• 将 Copernicus GLO‑30 DEM 直接赋值给匹配点，显著提升高地形区域精度；
• 对预测地图进行逆向求解和单调性约束校正，以消除局部坐标倒置。 技术手段包括：深度特征匹配器（RoMa、RoMa v2、SIFT+LightGlue 等）、三维 Rational Function Model（RFM）拟合、RFM1‑LO 鲁棒估计、DEM 高程赋值、逆投影 Newton 迭代、单调性约束修正（MCR）。 数据集为七张覆盖不同地貌（沿海、城市、沙漠、森林、山区、伊斯坦布尔、阿尔卑斯）的 PhiSat-2 L1 图像，配合 Sentinel‑2 L1C 正射影像（经过 GRI 修正）作为参考，使用 Copernicus GLO‑30 DEM 作为高程数据。每幅图像在 13 个独立检查点（ICP）处进行误差评估。 对九种特征匹配器进行基准测试，采用五次随机种子评估 RMSE。结果显示：
• GeoRefiner 将原始误差从 5.6–35.9 km 缩减到 4.9–18.4 m（平均 10.6 m）；
• RoMa 在所有场景中始终保持 RMSE < 19 m，平均 10.57 m；
• RoMa v2 在多数场景更优，但在 Colorado 两个种子失效；
• DEM 赋值在高地形（Vipiteno）降低误差 19.8 倍，在 Agrigento 降低 3.7 倍；
• RFM1‑LO 在多数 matcher‑site 对比中降低误差并减少搜索时间。 局限性包括：
• 需要人工初始平移估计，无法完全无人值守；
• 参考影像必须在 ±7–14 天内且云量 ≤ 5%，在持续多云地区难以满足；
• 仅评估七幅图像，缺乏不同季节、气候与传感器多样性；
• 当局部错误不导致坐标倒置时 MCR 无法检测；
• 默认匹配器超参数可能不适用于所有场景，尤其是纹理稀缺区。

---

## 347. VED-OPD: Visual Evidence Direction-driven On-Policy Distillation for Medical Visual Reasoning

**arXiv ID:** 2612.14095 | [PDF](https://arxiv.org/pdf/2612.14095v1)

**作者:** Benlu Wang `[一作]`, Zonghai Yao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Knowledge Distillation` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Text` `Multimodality` `Biomedical Data`

提出了基于视觉证据方向的自上游对政策蒸馏方法 VED-OPD，以改进医学视觉问答模型。 创新点在于通过在保持全图上下文的情况下，对局部细节的清晰/降噪对比提取视觉证据方向，并根据教师-学生差异动态设定校正预算，构造有界学习目标。 采用了冻结教师模型的对比预测、中心化对数得分、支持/驳斥分支分配、逆KL损失以及弱清晰教师锚定的联合目标。 主要使用 MedThinkVQA 训练与测试集，并在未见的四个医学视觉推理基准（ChestAgentBench、PMC-VQA、MedXpertQA-MM、RadFig-VQA）进行评估。 与标准 OPD、Vision-OPD、VAD、Decomposed OPD 等基线相比，4B VED-OPD 在 MedThinkVQA 测试集上达 45.56% 正确率，较 OPD 提升 5% 及 VAD 提升 3.34%；在四个外部基准上平均提升 5–10%，优于多款更大模型。 局限性包括仅在 VQA 任务上评估，缺乏开放式报告生成与临床工作流验证；视觉干预依赖人工标注区域，难以迁移到无标注或其他模态任务；自动化推理评审受限于已标注的正确答案。

---

## 348. Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR

**arXiv ID:** 2612.14065 | [PDF](https://arxiv.org/pdf/2612.14065v1)

**作者:** Xiangyu Zhang `[一作]` `[通讯]` (Johns Hopkins University), Xiangyu Zhang (Johns Hopkins University)

**关键词:** `Machine Learning` `Reinforcement Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了一套“隐式目标微积分”，并设计了“停止求和（stopped‑sum）”估计器，用于在强化学习中直接将奖励依赖的采样转化为精确的提示权重，进而实现对数-赔率（log‑odds）目标。 核心创新在于：1）证明停止求和在无上限时可以精确实现(log‑odds)目标；2）给出固定样本量估计器的可实现权重只能是多项式，展示其局限；3）证明动态补充（refill）保持相对提示权重不变；4）通过滚动预算控制尾部权重，提供可解释的目标调节。 采用奖励依赖的自适应采样、Wald恒等式、对多项式可实现性与多项式逼近的理论分析，以及可预测基线；在实验中使用Qwen2.5‑Math‑1.5B模型、LoRA微调，并结合真实的RLVR训练与蒙特卡洛仿真。 使用的数据集包括GSM8K、MATH 3–5（MATH500、AMC23、Minerva、OlympiadBench、AIME24）等数学推理基准。 在匹配的滚动预算（30k）下与GRPO、DAPO‑DS、RA‑balance进行对比；停止求和在pass@1和采样准确率上显著优于基线，特别是在硬上限场景下；基线贡献占大多数收益，其余来自自适应停止。 局限性：1）无上限停止求和在极端成功概率下可能计算昂贵；2）理论分析局限于二元奖励和奖励可测系数；3）训练中采样与梯度计算的策略不完全一致，影响理论对应；4）实验仅在Qwen2.5‑Math‑1.5B/LoRA上验证，未验证其他模型；5）未充分探讨温度、截断采样对隐式目标的影响。

---

## 349. NetGenie: Revisit Rule-based Bandwidth Estimation for Real-time Communications via Large Language Models

**arXiv ID:** 2612.15033 | [PDF](https://arxiv.org/pdf/2612.15033v1)

**作者:** Minghao Xiao `[一作]` (Tsinghua University), Yongqiang Xiong `[通讯]` (Microsoft Research)

**关键词:** `Networking and Internet Architecture` `Transformer` `Large Language Model` `Reinforcement Learning` `Video` `Time Series` `Tabular` `Benchmark`

通过大型语言模型（LLM）自动诊断并改进实时通信系统中的规则型带宽估计器（BWE），实现状态与规则的层级演化与调优； 创新点包括：①将状态演化与规则演化分离为嵌套循环，以解决二者互相依赖的难题；②利用相关性分析引导状态重构；③使用基于规则统计的变异与交叉演化方法；④采用结构化的执行记录反馈而非单一 QoE 指标来引导 LLM 设计； 主要技术：GPT‑5.5/GPT‑4o/Llama‑3.1‑70B 语言模型；AlphaRTC 仿真评估器；层级进化框架；相关性与规则统计分析；规则变异与交叉演化； 使用数据集：FCC 宽带跟踪、Norway 3G 跟踪、LTE/5G 跟踪（共 3,000+ 轨迹）以及 BWE Challenge 视频（5 条 1080p 视频）；从中挑选 600 条作为测试集； 比较方法：在 600 条测试轨迹上与 Google Congestion Control（GCC）、在线 RL 以及 Codex baseline 进行 QoE、比特率、延迟、冻结率等指标对比。NetGenie 生成的控制器 QoE 在 0.43–0.50 之间，明显优于 GCC 的 0.27，并与 Online RL 相当或更好；同时实现更高的中位比特率、较低的延迟和冻结率； 局限性：1) 仍需大量 LLM 对话与算力成本；2) 仅针对规则型 BWE，缺乏对深度学习型控制器的直接支持；3) 对极端网络条件的泛化能力尚待进一步验证；4) 需要在生产环境中验证安全性与可解释性。

---

## 350. Who Says What? Controlling Speaker Assignment in Joint Audio-Video Generation

**arXiv ID:** 2612.14429 | [PDF](https://arxiv.org/pdf/2612.14429v1)

**作者:** Yu Wang `[一作]` (Indiana University Bloomington), David J. Crandall `[通讯]` (Indiana University Bloomington)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Contrastive Learning` `Video` `Audio` `Text` `Benchmark`

提出一种训练无关的视觉参考与对比脚本指导方法，控制多人物视频对话中的说话者分配。 通过将视觉参考与对比脚本联合采样，无需额外训练或音频，显著提升模型对说话者分配的遵循率。 利用预训练视觉编辑器生成说话/聆听参考，结合对比脚本指导与音频到文本注意力定位时间，融合至 LTX、MOVA 等模型的采样阶段。 构建包含 240 幅第一帧、60 段对话、约 3,024 行对话的公开基准，并采集自 MSDWild、AVA-ActiveSpeaker、生成图像等来源。 在 864 条测试输入上与 LTX、MOVA、Ovi 等原生模型对比，整体脚本遵循率从 15.5% 提升至 27.1%，单行说话者遵循率提升约 10.6%，双脚本满足率提升 3.3 倍。 生成说话者仍可能离开画面或嘴形不匹配，缺乏可视证据；方法对模型先验的依赖仍有限，未解决潜在性别/种族刻板印象等伦理问题。

---

## 351. Developing Baseline Training for Responsible AI-Assisted Coding at the HEP Software Foundation

**arXiv ID:** 2612.14090 | [PDF](https://arxiv.org/pdf/2612.14090v1)

**作者:** Claire Antel `[一作]` (European Organization for Nuclear Research), Richa Sharma `[通讯]` (University of Puerto Rico at Mayag"uez)

**关键词:** `Software Engineering` `AI Code Assistant` `Physics Related` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了在高能物理与核物理研究中负责任的人工智能辅助编码的培训需求，并基于社区调查与论坛讨论提出了一套实验无关、可复用的课程设计方案。 创新点在于将负责任AI辅助编码的原则与现有HEP/NP培训生态（HSF/IRIS‑HEP）深度融合，形成实验无关、模块化、以问题为中心的教学框架，并明确了责任、验证、安全与可持续性的四大教学模块。 主要技术手段包括：AI编码工具（ChatGPT、Copilot、OpenCode等）、容器化与沙盒执行环境（GitHub Codespaces、Docker、JupyterLab）、自动化测试与持续集成流水线，以及LLM相关的提示工程与安全策略。 使用了公开的HEP/NP数据集（如LHC Open Data、DUNE AI/ML Forum、Electron–Ion Collider 相关数据）以及开源实验框架（ROOT、Scikit‑HEP）作为练习材料。 通过对130名实验协作人员的问卷调查和三场论坛讨论收集需求，未给出量化性能指标，但结果显示AI工具能显著加速编码任务，且在实践中需结合人工审核、单元测试与域知识验证以确保科学正确性。 局限性包括：AI工具的可访问性与许可证限制、模型快速迭代导致教学内容需频繁维护、评估依赖模型输出的随机性、隐私与安全风险，以及对长周期实验软件可持续性与多学科协作的挑战。

---

## 352. Async Attention

**arXiv ID:** 2612.13771 | [PDF](https://arxiv.org/pdf/2612.13771v1)

**作者:** Jonas Knupp `[一作]` (Aleph Alpha Research), Kristian Kersting `[通讯]` (TU Darmstadt)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

提出并实现了异步注意力（Async Attention），通过将注意力输出延迟到后续 token 或层来解耦计算瓶颈，实现更高效的长上下文解码； 核心创新是将注意力输出按时间/层次偏移的异步执行机制，既能与后续层并行、批量处理，又能将计算迁移至 CPU 并隐藏 KV 缓存传输延迟； 利用 GPU 侧流、CUDA 侧流、Token 级批量并行、CPU 侧稀疏注意力（使用 HNSW 等近似最近邻搜索）、KV 缓存拆分与异步调度等技术； 在约 3.5T 训练 token（含预训练、mid‑train、长上下文 SFT）上训练 11.9B 参数的 MoE Transformer，使用 Web、代码、指令、科学、法律等多种公开语料； 与标准注意力、稀疏 GPU 注意力、CPU 稀疏注意力进行对比；在 128k–10M 上下文长度下，Async Attention 在 GPU 端可实现 1.9–4.9× 的密集注意力解码加速、3.3–7.5× 的稀疏 GPU 加速，CPU 端加速可达 52–124×，并将 GPU 上的注意力内存固定在 1.1 MB； 平均准确率下降约 0.3 个百分点；仅通过 token‑shift 的异步注意力不提升预填充/序列并行训练；对单层异步转换的敏感性高，错误配置会显著降低性能；需要额外的主机内存与 CPU 计算资源。

---

## 353. Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice

**arXiv ID:** 2612.15137 | [PDF](https://arxiv.org/pdf/2612.15137v1)

**作者:** Inhyuk Cho `[一作]` (LG AI Research), Kyungjae Yoo `[通讯]` (LG AI Research)

**关键词:** `Artificial Intelligence` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Multimodality`

本文提出并实现了 Atlas‑Patent，一款面向专利实践的高保真检索代理，能够根据用户指定的多项约束进行精准检索、证据验证和工作产品生成，支持在本地部署。 创新点包括：① 以专家研究为驱动的需求建模，形成八大设计目标；② 将检索、约束管理、证据链追踪与交互工作区融合的端到端体系；③ 采用层次化的“外部/内部”代理设计，实现多轮约束跟踪与自适应检索；④ 通过推测式解码与 FP8 量化实现显著的推理延迟优化；⑤ 在本地完成文档解析与结构化，保障机密信息不外泄。 核心技术：混合检索（BM25 + 领域专用密集检索器）、多模态结构化解析器、在‑house 大模型（<10B 参数）经过 SFT + RL 微调、推测式解码（DSpark）与 FP8 量化、约束账本与工作区交互、实验室级别的文档处理与多轮对话管理。 数据集：7.8M USPTO 专利 + 1.8M arXiv 论文；PANORAMA‑102/103（专利审查记录）和 Persona‑102（模拟实践检索）用于检索评测；MPDocBench 用于文档解析评测；自建的 2,791 条“论文‑专利”检索对用于约束跟踪评测；以及实验室收集的 1,813 对“专利‑论文”进行检索。 对比方法：在检索基准上与 Codex（GPT‑5.5）及商业服务 Perplexity‑Patents、Claude Chats 进行盲测；在约束满足与证据验证上使用 CompletePass@10、Coverage@10、Condition Accuracy 等指标；在性能上，Atlas‑Patent 在 PANORAMA/Persona 上 Recall@10 最高 36.2% / 55.2%，超过 Codex 约 4–15pp；在专家评测中单/多轮检索的 Condition Accuracy 与 Full‑Match Hit@5 均优于商业服务，且在本地部署下延迟为 112 s（≈2.5 min）低于 GPT‑5.5（≈294 s）。 局限性：1) 目前仅支持美国专利及其公开文本，跨国或多语言专利的检索效果待验证；2) 需要在本地拥有足够计算资源（GPU、内存）以支撑密集检索与大模型推理；3) 对极端大规模多轮对话（>10轮）仍可能出现延迟累积；4) 约束管理与证据链仍依赖人工确认，完整自动化水平不足。

---

## 354. Predictive Initialization of Finite-State Controllers for POMDPs

**arXiv ID:** 2612.15300 | [PDF](https://arxiv.org/pdf/2612.15300v1)

**作者:** Oliver Baumgartner `[一作]` (ETH Zurich), John Lygeros `[通讯]` (ETH Zurich)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Sequential` `Time Series` `Benchmark`

提出一种基于预测性初始化的有限状态控制器（MAPO）方法，用于在有限时域的部分可观测马尔可夫决策过程（POMDP）中生成高质量控制策略。 创新点在于利用从模拟轨迹中学习到的预测模型（预测下一观测和奖励）来初始化记忆状态，从而显著降低策略迭代的局部最优陷阱，并通过迭代更新进一步提升性能。 核心技术包括期望最大化（EM）拟合记忆转移及观测/奖励发射表、基于预测性记忆的控制器构造、以及对已知POMDP进行的多阶段策略迭代。 使用22个标准POMDP基准（如Tiger、Hallway、Aloha10等）以及自定义的机器人导航网格环境（20×20、16×16）作为实验数据集。 与随机初始化的策略迭代、FiVI（贝叶斯点估计点估计）和SAYNT（控制器合成）进行对比；在22个基准中，MAPO在17个问题上至少与FiVI/​SAYNT同样或更优，最大提升21%；在导航实验中，MAPO在600秒预算内达到或超过FiVI，且策略存储量约低5,000倍，计算成本更低。 局限性包括：预测目标不一定捕捉控制最有价值的信息，受限的记忆容量可能导致模型过度关注无关观测（如T‑maze的干扰因素），从而在某些任务上表现不佳；此外，EM求解的局部最优可能限制记忆初始化的质量。

---

## 355. Large language models' biased associations towards people with HIV

**arXiv ID:** 2612.13754 | [PDF](https://arxiv.org/pdf/2612.13754v1)

**作者:** Qingyan Xiang `[一作]` (Vanderbilt University Medical Center), Peter F. Rebeiro `[通讯]`

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text` `Tabular`

研究了四款大语言模型在回答UNAIDS HIV歧视调查题和IAT词关联任务中的偏见表现。 首次将IAT风格词关联任务与直接问答相结合，揭示直接问答隐藏的负面词关联偏见。 采用LLM API、VADER情感分析和两侧精确符号检验+Holm校正等统计方法评估模型输出。 使用两道UNAIDS问卷题及四个领域的128词列表（接受/拒绝、无辜/有罪、愉快/不愉快、安全/危险）进行多次随机抽样。 通过比较四模型在问答与词关联中的正负词占比及统计显著性，发现GPT、Claude、DeepSeek对PWH高度负面关联，而Gemini表现相对平衡。 受限于仅测试两道问卷题、固定词列表、未测时长、两标签限定以及样本量有限，结果不一定推广到其他情境或模型版本。

---

## 356. PROVE: Parsing Cross-View Steps, Relating Correspondence and Correctness, and Order-Aware Verification for Ego-to-Exo Imitation Error Detection

**arXiv ID:** 2612.14691 | [PDF](https://arxiv.org/pdf/2612.14691v1)

**作者:** Xiang Li `[一作]` (University of Electronic Science and Technology of China), Hongliang Li `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Vision-Language-Action Model` `Video` `Text` `Multimodality`

设计并实现了一个名为PROVE的三阶段框架，用于从异步的第一人称执行视频判断其是否正确复现第三人称示范视频中的步骤。 通过把步骤解析、跨视角对应与执行正确性分离，并加入顺序先验与可学习的空参考，显式建模对应关系与错误判定，提高了模型可解释性和精度。 使用视角特定编码器、渐进式参考注入(PRIM)、共享解码器、双头对应与正确性判别网络、顺序加权softmax及null参考机制，并在端到端训练中加入DVC、排名、视频级、文本对齐等多任务损失。 在EgoMe数据集上进行实验，该数据集包含同步的exo示范与ego执行视频及步骤/错误标注。 相较于SAVA-X和基线显式余弦匹配，PROVE在EgoMe上将错误AUPRC从18.50提升至21.01（+13.6%相对），tIoU基本保持不变，并在未见程序类别上亦表现更好。 局限性包括：对跨视频的实时参考注入需要额外计算，未直接给出每个错误的具体反馈；null参考概率不一定能完全识别缺失或重复步骤；以及在极端视角变化或极少训练样本时的鲁棒性待验证。

---

## 357. EdgeEnergyBench Technical Report: Power-Trace Alignment and Energy-Efficiency Analysis for Heterogeneous Mobile SoCs

**arXiv ID:** 2612.13725 | [PDF](https://arxiv.org/pdf/2612.13725v1)

**作者:** Huan Yang `[一作]` (Central South University), Deyu Zhang `[通讯]` (Central South University)

**通讯引用:** 4044 | [OpenAlex ID](https://openalex.org/A5100705648)

**关键词:** `Performance` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Large Language Model` `Image` `Audio` `Text` `Multimodality` `Benchmark`

提出了可解释的 on-device AI 能耗基准及其测量工具，结合同步外部功率与各子系统 PMC 以诊断能耗来源。 创新点在于定义部署级比较单元与可解释输出要求，并实现了外部功率与多核加速器 PMC 的时间同步与融合。 采用 Perfetto、外部 100kHz 电源监测、CPU/GPU/NPU PMC 采集以及自定义轻量 shim 层实现跨平台同步。 使用 ImageNet、LibriSpeech、MMLU Lite 等数据集，以及 MobileNetV2、ResNet‑50、MobileViT‑S、Whisper‑Tiny、CLIP、Llama3.2‑1B、Qwen3‑1.7B 等模型进行验证。 通过对同一模型在不同框架、后端、量化、DVFS 设置下的 FPS / mJ/inference、mJ/token 进行对比，发现能耗差异可达 3 个数量级，框架升级或量化位宽能显著改变能耗‑吞吐曲线。 受限于供应商专有 PMC、不同 SoC 的接口差异及外部高频功率监测不可在设备端广泛部署，导致工具兼容性和实时估计受限。

---

## 358. Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving

**arXiv ID:** 2612.14893 | [PDF](https://arxiv.org/pdf/2612.14893v1)

**作者:** Tiancheng Zhang `[一作]` (Tianjin University), Xiaofei Wang `[通讯]` (Tianjin University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

设计了一种统一的路由框架 Prism，用单个轻量级前向推理即可同时完成前填(prefill)和解码(decode)阶段的请求路由。 创新点包括：① 只用一次前填推理同时提取语义表示和输出长度预测；② 基于语义向量的前填路由器，在保持 KV 缓存亲和力的同时通过负载惩罚实现负载平衡；③ 长度感知的解码路由器和 Aged Short‑Remaining‑Length‑First（A‑SRLF）调度，兼顾内核负载、内存需求与请求公平性。 技术手段：使用轻量级 LLM（如 Vicuna‑160M）做前填推理；语义向量通过均值池化 + PCA 投影；长度预测头（两层 MLP）回归对数空间；前填路由器的语义质心和滑动窗口负载；解码路由器的 KV 容量筛选、工作负载估计和年龄化调度；整个系统基于 SGLang、Redis、RDMA 等构建。 实验数据集：ToolBench（工具调用推理任务）和 APPS（代码生成任务）作为工作负载；长度预测头使用 15K Prompt（10K ToolBench G1 + 5K ShareGPT）并在 Llama‑3.1‑8B 与 Qwen3‑14B 上训练；用于对比的基线模型包括 SGLang、vLLM、Preble‑PD、MAPS、PO‑IT、S³。 对比方法：在同一 8×A100‑SXM4‑80GB 集群下，比较 Prism 与 SGLang、vLLM、Preble‑PD 三个基线；评估指标包括 E2E P99 延迟、TTFT、TPOT、好率（goodput）以及路由开销。实验显示 Prism 在高负载下将 E2E P99 延迟降低至 95.7%（相对 SGLang），TTFT 几乎归零，TPOT 与 SGLang 相当；在 Llama‑3.1‑8B 与 Qwen3‑14B 上分别提升约 1.5×–5× 好率。 局限性：① 语义向量与前缀重用的相关性受模型和任务差异影响，可能在极端多样化或冷启动场景下下降；② 只使用一次前填推理的轻量级模型对复杂长文本或特殊领域可能预测不足；③ 对动态工作负载漂移的自适应机制有限，需定期重新训练长度预测头和语义投影；④ 对极大规模集群的可扩展性尚未在真实生产环境中全面验证。

---

## 359. TMerge: Serializable Execution for Concurrent AI Agents at Parallel Speed

**arXiv ID:** 2612.14219 | [PDF](https://arxiv.org/pdf/2612.14219v1)

**作者:** Yiying Zhang `[一作]` (University of California, San Diego and GenseeAI), Yutong Huang `[通讯]` (University of California, San Diego)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI`

设计并实现了一个系统，支持多智能体与人工智能体在同一台机器上并发协作，并通过隔离的虚拟化工作空间和“validated replay”机制高效合并其工作。 创新点在于提出“validated replay”方法：在不需要工具读写集、无逆操作的前提下，重放已记录的工具调用并重用相同输入的模型回复；同时引入早期失效、顺序重排序、懒检查点、预热池等系统级优化，显著提升并发合并效率。 技术方案包括基于 TClone 的快照与 fork、MCP 工具服务器记录工具调用、模型网关缓存模型请求/回复、单一发布权威进行序列化，以及预热池、懒检查点等性能优化。 使用五个公开基准（OSWorld、WorkBench、AppWorld、TerminalBench、WebArena）共 40 组任务，并在 Teammates 工作负载和商业 harness（Claude Code、Codex CLI）上进行评测。 与六个基线（串行、文件合并、LLM 合并、OCC、2PL、CoAgent）对比，平均提升 32% 的速度、最多 61% 的加速，成功率 98%，模型调用成本仅比串行高 9%。 局限性包括：只对系统介入的工具、模型和内部读写保证正确性，未覆盖未声明的外部端点或异步效果；依赖 TClone、MCP 等组件；对极端冲突或长事务仍可能退化为串行执行。

---

## 360. Would Firms Adopt LLM Pricing Agents? Algorithm-Choice Equilibria, Punishment Tests and Finite-Horizon Play

**arXiv ID:** 2612.15329 | [PDF](https://arxiv.org/pdf/2612.15329v1)

**作者:** Martin Bichler `[一作]` (Technical University of Munich), Fabian Pieroth `[通讯]` (Technical University of Munich)

**关键词:** `Computer Science and Game Theory` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Reinforcement Learning` `Text` `Finance Related`

本文通过仿真实验研究了大型语言模型（LLM）驱动的定价算法在重复Bertrand双寡头市场中的表现，主要探讨了三大问题：是否会被企业采用、是否具备惩罚偏离行为的能力、以及在有限期游戏中是否会破产。 创新点在于：①首次将LLM部署（Gemini、Haiku）与传统学习算法（规则化重定价、需求估计、bandits、强化学习）置于同一“算法选择游戏”中进行经验博弈论分析；②使用对抗式“切割”实验（forked runs）对LLM的惩罚/奖励行为做精确检验；③在完整市场规则与已知终局的情境下评估LLM在有限期游戏中的定价路径和合作可能性，并揭示“同一模型”信念对垄断定价的支持。 技术方法包括：
- 经验博弈论（empirical game-theoretic analysis）估计各算法间的收益矩阵并枚举纳什均衡；
- 对LLM的prompt设计与记忆文件管理，用以实现状态持久化和可重现性；
- 对抗式“切割”实验：在日志状态下“fork”并强制降价，衡量对手的匹配/惩罚反应；
- Bootstrap重采样评估均衡稳健性；
- 价格升幅（price elevation）与买方剩余比例等指标用于衡量垄断程度。 数据集：全人工合成的Bertrand双寡头市场，
- 两家厂商、均等成本c=1、需求量D=100、价位区间[1.00,2.00]，离散步长0.05，
- 300个时间步长，每个算法对阵组合运行10次，总计约460个完整市场运行，
- 另外包括针对单一LLM部署的持续600期跑、四公司跑、不同信息格式（原始历史R vs 摘要S）等实验配置。 比较方法与性能：
- 与传统规则化重定价、需求估计、bandits、RL方法对比，发现LLM在“原始历史”格式下的价格升幅最高（0.93，几乎完全垄断），且在算法选择博弈中形成唯一均衡；
- 对切割实验显示：在自我对弈中，LLM仅在折现因子≥0.9时对单周期降价作匹配惩罚；使用摘要格式时几乎不识别并反应；
- 在有限期游戏中，LLM在已知终局情境下保持价格在2.00，直到倒数1–2期才出现下调，显示出有限深度的后向归纳行为；
- 通过Bootstrap得到均衡高度在每个复制中均出现，且在不同可用算法集合下价格升幅从0.35–0.39提升到0.88。 限制：
- 仅测试两种LLM（Gemini 3 Flash、Haiku 5.5）和单一目标prompt，未覆盖更广泛模型或多样化目标；
- 市场设定为完全同质商品、固定成本、离散价格网格，缺乏实际需求曲线和多样化竞争结构；
- 运行周期短（300期）且样本量有限（10次/单元），结果对样本波动敏感；
- 信息格式差异同时包含时间顺序、粒度与prompt长度，难以单独归因；
- 只评估经验博弈论估计的均衡，未包含对手针对性训练或更复杂策略；
- 对LLM内部信念的推测仅基于输出解释，未能直接测量其内部概率模型。

---

## 361. AfricanHealth Lingual: A 546-Hour Parallel Scripted Maternal and Child Health Speech Corpus for Four Nigerian Languages

**arXiv ID:** 2612.14539 | [PDF](https://arxiv.org/pdf/2612.14539v1)

**作者:** Thanni Adewuyi `[一作]` (HelpMum Africa), Abiodun Adereni `[通讯]` (HelpMum Africa)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Audio` `Text` `Biomedical Data` `Benchmark`

构建了一个跨四种尼日利亚语言（约鲁巴语、豪萨语、伊博语、尼日利亚拼音）的母婴健康领域并行语音语料库（AfricanHealth Lingual），包含200,000句、546.59小时、233名说话者的录音，并公开了完整的语料、文本与评测脚本；同时在该语料上提供了匹配规模、speaker‑disjoint 的 Whisper‑small 与 XLS‑R‑300M ASR 基准。 ① 采用临床审核、语言学家和本土翻译共同构建的医疗专业并行脚本，保证了医学准确性、文化适宜性和本土正字法的完整性；② 设计了统一的四阶段平台工作流（翻译 → 翻译验证 → 录音 → 录音验证），并通过自动化波形审核实现高数据质量；③ 公布了严格的speaker‑disjoint 70/10/20 划分、未见脚本评测与 95% 置信区间，保证了实验可复现性；④ 通过对 Igbo 识别差距的错误分析，揭示了词边界与音素变体对 ASR 的影响。 医学文本收集与医生审核、专业翻译与验证平台、自动波形与文本一致性审核、Whisper‑small（seq2seq 244M）与 XLS‑R‑300M（wav2vec + CTC 300M）微调、greedy 解码、NFC 正规化、配对 speaker‑cluster 百分位 bootstrap 计算置信区间。 本研究的数据集为 AfricanHealth Lingual（200k 句、546.59 小时、233 说话者、4 语言），源文本来自医学问答库、EMR、临床指南等；对比实验中也参考了 Common Voice、FLEURS、AfriSpeech‑200 等公开语料的特点，但未直接使用它们做训练。 采用 70%/10%/20% speaker‑disjoint 划分，并对训练、开发、测试进行严格的未见脚本检查；Whisper‑small 与 XLS‑R‑300M 在同一划分下分别训练；使用 WER 与 CER 评估，结果显示 Yoruba/Hausa/Pidgin 低 WER（10.75–13.98%），Igbo WER 约 40%；XLS‑R 在 CER 上始终优于 Whisper，解码速度快 13–32 倍；在 WER 方面，Whisper 在 Yoruba 与 Pidgin 较 XLS‑R 稍占优势。 ① 语料为脚本朗读，缺乏真实临床对话与嘈杂环境；② 仅使用单一训练种子和 greedy 解码，未评估多 seed 变异和 LM 重新排序；③ 说话者账号可能在多语言中重复，未完全验证身份唯一性；④ 未对语言方言、口音或音素变体做深入分析；⑤ 公开数据仅覆盖 4 种语言，尚未扩展到更广泛的非洲语言或多模态场景。

---

## 362. Fairness in Cooperative Coevolution: Ownership, Order, and Share

**arXiv ID:** 2612.15159 | [PDF](https://arxiv.org/pdf/2612.15159v1)

**作者:** Shengchang Li `[一作]` (Nanjing University of Information Science and Technology), Peilan Xu `[通讯]` (Nanjing University of Information Science and Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Graph` `Text`

本文研究合作共进化（CC）中公平性对延迟贡献机会的保护，提出所有权、顺序和份额三维度的干预方法，并在合成问题、最大加权独立集以及大语言模型多智能体系统上进行实验验证。 创新点在于将公平性视为机会保护，明确了所有权导致的自锁风险、顺序暴露导致的交叉所有权冲突以及份额不足导致的长期低服务；通过理论分析证明了自拥有块的锁定是调度不可避免的、顶点优先顺序可消除有向无环交叉所有权、最小服务底线可将指数级搜索时间压缩到Θ(n ln n)。 主要技术包括：构造 Masked OneMax 伪布尔函数、基于块的本地搜索与接受策略、贡献贪婪调度、回退缺口规则（deficit rule）实现最小服务底线，以及对所有权/顺序/份额维度的形式化分析与证明。 使用的数据集包括：k=4、ℓ=40 的 Masked OneMax 合成实例、186 个公共最大加权独立集（MWIS）实例（CATS、肾脏交换、DIMACS挑战团体图），以及 HotpotQA 的 500 个问答测试集（用于 LLM 多智能体优化实验）。 对比方法有贡献贪婪、循环轮询、平衡（deficit rule）以及受害者优先（victim-first）组合策略。实验显示：在 Masked OneMax 上平衡策略达到 Θ(n ln n) 运行时间，而贡献贪婪指数级；在 MWIS 上受害者优先策略相较全预算贡献贪婪提升约 1.14%；在 LLM 多智能体实验中，平衡策略在 F1、EM 和检索召回上均优于贡献贪婪与循环轮询，表明最小服务保护能显著提升性能。 局限性包括：仅在无环交叉所有权情况下证明顺序保护有效；对循环所有权和更复杂的变量交互未给出完整解决方案；缺少对不同采样策略（如 UCB）与最小服务底线结合的深入分析；实验规模相对有限，进一步大规模验证仍待开展。

---

## 363. ClinStab: Stability-Oriented Learning for Medical Time Series via Dual-Stream Alignment

**arXiv ID:** 2612.14919 | [PDF](https://arxiv.org/pdf/2612.14919v1)

**作者:** Wenshuo Chen `[一作]` (Hong Kong University of Science and Technology), Yutao Yue `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Time Series` `Biomedical Data` `Electrocardiogram` `Alzheimer's Disease`

提出了 ClinStab 框架，在 Medformer 基础上加入 Salience‑Context Dual Modulation（SCDM）模块和稳定性导向的训练方法，用于 EEG 与 ECG 的分类任务。 创新点在于：① 将高能通道与低能背景分离为两条并行处理流（注意力与轻量卷积）以提升对信号细节与背景的兼顾；② 在训练时结合对抗扰动、预测一致性与教师蒸馏三种约束，显著提高在噪声与结构化失真下的鲁棒性；③ 采用基于能量的硬 Top‑K 路由，实现可解释且高效的通道分配。 使用技术包括 Medformer 多尺度 patch 编码、SCDM 双流模块、能量 Top‑K 路由、AutoPGD 对抗扰动、预测一致性损失、教师指导的 KL 蒸馏、深度可分离卷积、以及自注意力。 实验数据集涵盖四个公开医学时序数据集：APAVA（脑电阿尔茨海默病）、TDBrain（脑电帕金森/健康对比）、ADFTD（多类脑电痴呆/健康）、PTB（心电 ECG）。 与 11 种 Transformer 及 Medformer 的同骨干基线在 4 个数据集上进行对比，评估指标包括准确率、AUROC、AUPRC 等。ClinStab 在所有数据集的准确率均优于 Medformer，且在 Gaussian 噪声、结构化失真等扰动测试中显示出更好的稳健性；但在某些排序指标（如 AUROC、AUPRC）上并未占优。 局限性在于：① 并非在所有指标上均优，存在准确率与排序指标的权衡；② 对抗训练与蒸馏提高了训练时长与计算成本；③ 只针对基于采集的噪声/失真进行稳健性验证，未覆盖所有临床场景；④ 需要先训练一个完整的教师模型，限制了在极少数据环境下的直接应用。

---

## 364. Finding a Reference in the Reference-Free: Revealing Image Quality through Diffusion Inversion Gaussianity

**arXiv ID:** 2612.14590 | [PDF](https://arxiv.org/pdf/2612.14590v1)

**作者:** Kejin Li `[一作]` (Shanghai Jiao Tong University), Jiezhang Cao `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image`

利用扩散模型的逆向过程，分析反演潜在空间的高斯性，并基于此设计无训练、无参考图像的图像质量评估指标 DIGS 与 DIGS*。 创新点在于首次将扩散逆向产生的潜在噪声统计特征作为图像质量信号，并通过融合边缘、通道和空间统计量实现高精度无监督 IQA。 主要技术包括 SDXL/DiT 等扩散模型的 DDIM/EIDCT 等逆向采样、潜在空间标准化、偏差统计（偏度、峰度）、通道高阶偏差、空间差异的 Wasserstein 距离与能量相关性等统计读出。 使用的公开数据集包括 KonIQ‑10k、HRIQ、SPAQ（真实性失真）以及 KADID‑10k（合成失真）进行实验。 与传统 NSS 方法（NIQE、IL‑NIQE、PIQE）、冻结 CLIP‑IQA 以及多种监督学习 IQA（HyperIQA、MUSIQ 等）对比，DIGS* 在所有无训练基准中取得最高 SROCC（0.696）和 PLCC（0.698），在监督模型中排名第二；在不同逆向器和扩散骨干上保持稳健。 局限性包括：依赖预训练扩散模型的质量，逆向误差和步数会影响结果；对某些失真类型（如 JPEG 压缩）不完全单调；目前仅在 1024×1024 输入下评估，对更高分辨率或不同领域的鲁棒性尚未充分验证。

---

## 365. LCQRemesh: Loop-Constrained Quad Remeshing for Animation

**arXiv ID:** 2612.14255 | [PDF](https://arxiv.org/pdf/2612.14255v1)

**作者:** Egor Fokin `[一作]` (Simon Fraser University), Manolis Savva `[通讯]` (Simon Fraser University)

**关键词:** `Graphics` `Generation` `Vision Language Model` `Mesh`

提出一种结合经典重网格和视觉语言模型（VLM）的自动四边网格生成方法，能够在保持高质量网格的同时自动生成面向动画的闭环边线。 创新点包括：①从VLM提升的3D方向场中提取候选闭环；②通过轻量级线性约束强制这些闭环在参数化阶段闭合，而不固定其具体位置；③在保持网格质量的前提下显著提升闭环恢复率。 主要技术包括：VLM（CrossLift）生成多视角拓扑图并提升为3D交叉场；方向场预处理（去噪、奇异点修正、边界对齐）；闭环提取与族化；在MIQ参数化求解中加入闭环约束；镜面对称性保持。 使用了 101 个由艺术家手工制作的动画网格数据集，来源于 Mixamo、Blender Studio 和 Sketchfab，涵盖多种形态与表情控制。 与 AutoRemesher 和 CrossLift 进行对比：闭环恢复率提升至 36.0%（AutoRemesher 26.0%，CrossLift 11.8%）；网格质量（SJ、边方向误差）均优于基线；在面部动画测试中，正态误差更低，控制点表现更佳；整体性能在边界和闭环恢复上显著优于传统方法。 局限性：仍无法恢复超过一半的艺术家闭环；相较纯几何重网格器，处理时间较慢；在细节保持与奇异点布局等方面仍有提升空间。

---

## 366. Capacity, Optimal Inputs, and Support Transitions for the Peak-Constrained Discrete-Time Poisson Channel

**arXiv ID:** 2612.15358 | [PDF](https://arxiv.org/pdf/2612.15358v1)

**作者:** Luyao Fan `[一作]` (Shanghai Jiao Tong University), Jia Wang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Information Theory`

本文对离散时间标量泊松信道在峰值受限、暗电流固定的情况下，研究了Sibson α‑互信息（包括Shannon互信息）下的最优输入分布与容量，给出了高峰极限下输入原子数的精确计数法则、宏观支撑密度、以及容量的完整代数展开；并证明了最优输入的唯一性、有限离散性、端点占用以及α=1/2时与高斯通道等价。 创新点主要包括：①在所有有限α>0下给出最优输入原子数的精确计数常数和支撑密度；②推导了所有阶的高峰容量展开系数，并展示其暗电流不影响高阶系数；③建立了峰值极限下的批量定位与能量耗尽理论；④证明了端点占用、唯一性以及α=1/2等价于高斯通道；⑤提出了新的Mittag‑Leffler参考与自由质量变换，构造了精确的KKT条件与正确定量化的Gram核。 使用的技术包括：自由质量变分形式、Sibson α‑互信息解析、Mittag‑Leffler参考序列与能量耗尽不等式、拉格朗日乘子与KKT条件、复分析与Cauchy积分、Gaussian 与泊松核的精确逼近、Legendre 多项式与正交展开、局部插值与复平面极限、以及高阶多项式树和希尔伯特空间投影等。 本文为理论研究，没有使用实验数据集；所有结果均为解析推导与渐近分析。 由于本工作是纯理论性的，没有实验对比；结果以渐近收敛、精确计数常数、以及对比于已知高斯通道等价性来展示其有效性。 局限性包括：①仅在峰值A→∞的极限下给出结果；②仅适用于离散时间标量泊松信道（不涉及连续时间或多维情况）；③对于特定α值的可解析表达式较复杂，实际计算时可能需要数值近似；④暗电流仅对低阶系数影响，理论未完全涵盖所有实际信道参数；⑤若信道存在平均功率约束或非峰值约束，结果需进一步改造。

---

## 367. FreshDebt: Freshness-Aware Scheduling for Shared Feature Pipelines

**arXiv ID:** 2612.14343 | [PDF](https://arxiv.org/pdf/2612.14343v1)

**作者:** Lu Yi `[一作]` (Google LLC), Qianru Lao `[通讯]` (Harvard University)

**关键词:** `Machine Learning` `Optimization` `Time Series` `Tabular` `Finance Related`

提出 FreshDebt 调度器，通过对可到达终端的“债务”进行预测并使用 lookahead 评分来决定任务优先级，从而降低共享特征管道中的 freshness debt。 将未来到达的可达终端债务与等待守卫和回退策略相结合，首次在软 SLO 场景下使用 lookahead 评分动态调度，显著降低 integrated freshness debt。 采用基于 DAG 的任务调度、年龄信息（Age of Information）定义债务、B_j/E_j 评分函数、估计服务时间的 lookahead、Python 仿真与统计检验（Wilcoxon、bootstrap）等技术。 使用公开的德州房地产月度销售数据（2000‑2015）构建特征管道，并在第二组实验中使用 2019‑2021 年的八支股票价格序列。 在同一 replay 下与 FIFO、SJF、EDF、MaxAge、Static Debt/Cost 等基线比较，评估 integrated freshness debt (IFD)、违规率、平均 MAE 与最大等待时间；FreshDebt 在 burst 场景下 IFD 降低 54.6%，且在多种负载下表现优于基线。 仅在模拟环境评估，缺乏真实生产队列日志；实验 DAG 与工作负载固定；未考虑重试、合并、状态访问与序列化开销；SLO 与业务损失映射未量化；对 RALF 等其他基线未进行对比。

---

## 368. When Gates Block Context: Faint Visual Inputs in Multimodal Models

**arXiv ID:** 2612.15170 | [PDF](https://arxiv.org/pdf/2612.15170v1)

**作者:** Boyuan Sun `[一作]` (Nankai University), Chi Liu `[通讯]` (IQuest Research)

**关键词:** `Artificial Intelligence` `Representation Learning` `Optimization` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

本文通过系统性地把单个视觉输入缩小到极小幅度，研究在多模态语言模型（Vision‑Language Models）中视觉监督如何在前向读出（current‑token gate）层面影响梯度传播，并揭示不同读出门控类型（SiLU/线性 vs Sigmoid）对梯度放大与残差恢复的差异。 创新点在于：①首次量化了视觉输入幅度从原始到 10⁻³⁰ 时梯度放大到 10²³ 的范围；②发现读出门控的前向值（而非其导数）决定了梯度放大与残差停滞；③通过前向/后向门控因子实验（gate factorial）验证了这一机制；④证明单个弱视觉特征能够通过共享裁剪预算重塑整个多模态更新，说明视觉连接器是梯度放大的“出口”。 技术手段包括：①在冻结的 13 个公开多模态检查点上，使用“尺度扫描”将单个视觉位置的向量按 10⁻³⁰ 级别缩放；②对同一位置插入相同半径的词向量作为对照；③门控因子实验（保持/切断前向值与梯度路径）；④记录残差 RMS、梯度 VJP、回答交叉熵变化；⑤使用 FP64 累积梯度范数确保数值精度；⑥在 Adapter‑Cohort 里跟踪梯度到可训练的视觉投影器与解码器。 数据集：固定 128 张从 VQAv2、TextVQA、ChartQA、COCO captions 四个来源抽取的自然图像；每张图像对应四个标准示例（视觉/同位置词向量/正负方向）。 比较方法：在同一 128 图像、同一四个位置、同一 4×2×5（四类 probe × 两种方向 × 5幅度）和 4×2×13（四类 probe × 两种方向 × 13 规模）条件下，测量梯度放大倍数、残差恢复层数和回答 CE 的变化。结果显示：
- SiLU/线性门模型在残差停滞后第 3–7 层恢复，梯度放大 10¹²–10²³；
- Sigmoid门模型在第 0 层即恢复，梯度放大仅 10¹–10²；
- 门控恢复（恢复前向值）可削减 10¹⁸–10²⁰ 级梯度放大，显著改善 CE；
- 切断导数仅能降低 10³ 级放大。总体而言，门控结构是决定梯度放大与残差行为的关键因素。 限制与未来工作：
①实验仅在冻结参数上进行，未检验在训练过程中的长期影响；
②只评估了 13 个已发布检查点，尚缺乏对更大规模或自研模型的验证；
③对裁剪预算的依赖表明结果与优化器设置高度耦合，需进一步探究不同裁剪策略的稳健性；
④未系统考察视觉特征方向或多模态输入分布对门控行为的影响；
⑤缺少对不同任务（如生成式视觉问答、视觉推理）下梯度放大对最终性能的定量评估。

---

## 369. CHORD: Class-Aware Cohort Alignment for Out-of-Distribution Detection in Digital Pathology

**arXiv ID:** 2612.15104 | [PDF](https://arxiv.org/pdf/2612.15104v1)

**作者:** Muhammet Sami Yavuz `[一作]`, Benedikt Wiestler `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Domain Adaptation` `Representation Learning` `Biomedical Data`

对数字病理中不同医院的全切片嵌入进行训练无关的集群对齐，以提升对未知诊断（OOD）的检测准确率。 提出CHORD方法，在无需目标标签或重新训练的前提下，通过选择匹配的目标与源邻居估计共享位移，实现类感知的对齐，从而纠正全局偏移的偏差。 采用相似度门限、候选计数阈值、严格选择、匹配邻居估计与池化等步骤，并与十种后置OOD检测器（kNN、CARef、Energy、MSP等）结合。 使用CPTAC作为源数据集，外部目标为TCGA、PLCO和EBRAINS共三组，使用TITAN 768维全切片嵌入。 与无校正、中心化、CORAL、MNN等基线对比，CHORD在三组目标上平均提升近似OOD AUROC约2.5%，同时降低FPR95；在大多数检测器上均表现最佳。 需要至少有一个已知类别的足够候选滑块，否则无法校正；假设共享位移且对不同检测器或阈值的提升不均匀，且在极端候选不足或严重OOD污染时效果有限。

---

## 370. Tractability of the Strong and Weak Graph Distance Under Novel Parameterizations

**arXiv ID:** 2612.15058 | [PDF](https://arxiv.org/pdf/2612.15058v1)

**作者:** Maike Buchin `[一作]` (Ruhr University Bochum), Fabian Kubon `[通讯]` (Ruhr University Bochum)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency` `Graph`

本文提出了一套完整的预处理与归约框架，用于解决强/弱图距离的决策问题。首先通过裂解隔离顶点、裂解隔离边和阻塞放置等结构化简化，消除可被保证一致放置或永远不可能参与一致放置的元素；随后将剩余实例归约为二元约束满足问题（CSP），并给出基于树宽或回路点集大小的XP/ FPT 决策算法。 创新点主要体现在：①首次将图距离问题与二元CSP直接对应，利用CSP的树宽理论实现可决策性；②提出裂解隔离顶点/边与阻塞放置这两类结构化简化操作，显著压缩搜索空间；③证明强图距离中裂解隔离顶点判定为 coNP‑难、弱图距离中阻塞放置可多项式求解，从而揭示两种距离的复杂度差异；④在无平面性、无维数限制的条件下取得更广泛的可决策结果。 技术手段包括：
- 多阶段预处理（计算有效放置、递归剪枝、裂解隔离顶点/边判定、阻塞放置消除）;
- 将实例转化为二元CSP并利用树分解、动态规划求解；
- 对弱图距离采用基于放置组件的矩阵化处理；
- 对强图距离采用位向量签名与位交并技术；
- 通过回路点集枚举与非阻塞族扩展实现基于 FVS 的算法；
- 复杂度分析与 W[1] 难度证明。 本工作为理论研究，未使用具体实验数据集；所有结论均通过构造性的几何图实例与复杂度分析给出。 与之前仅在树或平面图上得到多项式解的结果相比，本文提供了在更一般的非平面、高维图上可决策的算法。若剩余树宽 tw 与每点放置数 ℓ 较小，则算法时间为 O(m₁·ℓ^{tw}+1)（树宽参数）或 O(m₁·ℓ^{k}+1)（回路点集 k 参数），实现了 FPT 性能；若仅使用 XP 级别，时间为 O(m₁·ℓ^{tw}+1)。理论上相较于以往仅在树或平面图上的多项式解，性能更为通用且可扩展。 局限性包括：
- 本质上仍是 NP‑完全问题，指数因子随树宽/回路点集和放置数增长；
- 强图距离中裂解隔离顶点判定为 coNP‑难，阻塞放置消除仍需 O(m₁m₂³) 复杂度；
- 对于大规模图或高放置数场景，算法仍不可行；
- 近似求解同样被证明为 W[1]‑难，难以得到多项式近似。
- 该方法主要适用于理论分析，缺乏实验验证。

---

## 371. Reference Forcing: Multi-Round Interactive Streaming Video Generation with Visual References

**arXiv ID:** 2612.15059 | [PDF](https://arxiv.org/pdf/2612.15059v1)

**作者:** Minghao Yang `[一作]`, Haoqian Wang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Vision-Language-Action Model` `Video` `Image`

对多轮视觉参考引导的流式视频生成进行研究，提出了一种无训练的Reference Forcing框架 创新点在于两大机制：①参考再缓存与局部细化，可在不改变模型权重的情况下将新参考图融入本地历史并抑制冲突区域；②状态感知内存，跟踪对象版本并在后续交互中抑制被取代的视觉信息 使用冻结的自回归视频扩散模型（Wan2.1 1.3B 基础模型）、FLUX.3 Image Klein 编辑器、空间先验权重、局部记忆键值存储以及对象版本控制等技术 评估数据集为 ReferenceStreaming320，包含 320 个 60 s 脚本、960 张不重复的参考图，来源于 Subjects200K、HumanArt、Unsplash‑Turbo、COCO 与 ImageNet 与 LongLive、Phantom、VACE、MemFlow、IAMFlow 等现有方法对比，Reference Forcing 在参考保真度、交互成功率、运动遵循度和整体视频质量上均取得最高分，显示出显著性能提升 局限性：仍依赖原始模型的视觉先验，可能在高速运动或极端场景下出现失真；内存容量有限导致长期持续更新时可能丢失信息；缺乏针对长时序一致性的进一步保证

---

## 372. MobileRUA: An Agent Framework for Household Mobile Manipulation

**arXiv ID:** 2612.14377 | [PDF](https://arxiv.org/pdf/2612.14377v1)

**作者:** Zetian Song `[一作]` (Peking University), Wen Gao `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Simultaneous Localization and Mapping` `Multimodality` `Point Cloud` `Benchmark`

本文提出了一个通用的机器人使用代理（RUA）框架——RUA-TSDF，能够在多房间环境中实现从搜索到双臂操作的闭环控制，完全基于多模态大型语言模型（M‑LLM）而无需任务特定训练或路由。 创新点在于：①将姿态条件的单臂可达性掩模、在线TSDF地图和轻量级语言先验三种空间提示结合到M‑LLM决策流程；②引入两层原语体系（目标级与运动级），显著减少LLM查询频率并保持低层运动精度；③在大规模长期家庭任务基准上实现了零样本性能突破。 主要技术包括：M‑LLM（GPT‑6.2‑sol）作为决策器；ORB‑SLAM3 与实时TSDF构建在线全局地图；前向运动学与逆运动学用于生成可达掩模与抓取姿态；两层原语接口；以及轻量级自然语言任务先验。 使用的公开数据集有：BEHAVIOR‑1K（100个跨房间日常任务）和RobotAgentBench（37个多维度能力任务），两者都在真实机器人（R1 Pro v2）上评估。 与之前的无任务路由通用RUA（如RoboHarness V2）相比，RUA‑TSDF在BEHAVIOR‑1K上实现平均Q‑score 0.6448、成功率 50%；在RobotAgentBench上平均分 70.5，显著高于Codex/Astra 6.2（62.3）和其它基准，尤其在发现与推理维度上表现卓越。 主要局限包括：LLM推理延迟导致控制频率低，单机推理时间占整体时间的 75%；缺乏触觉或力觉反馈，导致碰撞恢复和复杂抓取表现不佳；在真实家庭部署时仍需进一步优化异步推理和模型压缩。

---

## 373. Adaptive Sensing for Cooperative Multi-Agent Reinforcement Learning

**arXiv ID:** 2612.14359 | [PDF](https://arxiv.org/pdf/2612.14359v1)

**作者:** Sehyeok Kang `[一作]` (Korea Advanced Institute of Science and Technology), Se-Young Yun `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Machine Learning` `Reinforcement Learning` `Robotic Intelligence` `Agentic AI` `Benchmark`

提出一种多智能体主动感知框架SCOPE，让每个智能体在每个时刻同时决定任务动作和感知动作，并基于该框架开发CASA方法以实现感知决策的信用分配。 创新点在于将感知动作与任务动作分离、引入基于延迟回报的感知评估器以及逆事实（counterfactual）优势函数，使得感知决策能够得到与任务目标一致的专属信用，进而实现情境依赖的感知策略。 采用分解策略（task-policy + sensing-policy）、PPO强化学习、延迟回报（Horizon = 16）、经验回放和SCOPE所定义的联合奖励；在实验中对感知策略做了正则化和熵项。 在JaxMARL的四类协作基准（SMAX、LBF、PP）中加入两种感知模式（Range‑Dependent Fidelity、Noisy）以及真实机器人实验（Robotarium）作为数据集。 与固定感知、随机感知、共享头/分离头（1‑head/2‑head）、SUGARL、DSR等基线进行对比。CASA在所有基准上都取得最高平均奖励/成功率，且在情境/角色感知适配度上显著优于其他方法。 限制主要包括感知模型仅为离散且简化的，实验环境相对理想，未覆盖连续感知控制或动态环境；未来需要扩展到更真实、持续的感知任务与跨智能体通信。

---

## 374. Expert-Inversion Priors: Where Frozen Flow-Matching Policies Should Begin

**arXiv ID:** 2612.14764 | [PDF](https://arxiv.org/pdf/2612.14764v1)

**作者:** Haorun Jia `[一作]` (Huazhong University of Science and Technology), Zhiyuan Ma `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Flow-based Model` `Retrieval`

提出 Expert‑Inversion Prior (EIP)，利用专家演示的动作反演生成起始点先验，指导流匹配机器人策略的起始点采样，从而提升多模态动作的成功率和推理速度。 创新点在于将专家动作反演与流匹配起始点分布学习相结合，理论证明起始点分布的 KL 与动作分布 KL 对齐，推出两种实现：EIP‑Gaussian 与 EIP‑Flow，可在冻结动作生成器下进行在线适配，无需更新生成器或收集额外演示。 使用可逆流匹配（Flow‑Matching）生成器、逆向流逆演算法、条件高斯/条件流先验、近邻检索、MLP 对比模型以及减步推理技术。 在 12 个仿真任务（LIBERO‑90、RoboVerse、RLBench、RoboMimic）和 4 个真实机器人任务（红立方体拾取、杯子放置、打开橙色抽屉、黑立方体堆叠）上进行评估。 与标准高斯起始点、检索和 MLP 预测进行对比；EIP‑Gaussian 与 EIP‑Flow 分别提升 20.5–25.8%（仿真）和 25–27.5%（真实）任务成功率；减步推理将延迟降低 20–58%。 主要限制包括逆演算的数值误差、对专家演示反演的计算成本、当测试观测与训练样本差异较大时检索性能下降，以及模型仍受限于冻结生成器的多模态表达能力。

---

## 375. Evaluating Vector Search at Fixed Retrieval Quality: A Cross-Architecture CPU Benchmark of ANN Libraries

**arXiv ID:** 2612.14076 | [PDF](https://arxiv.org/pdf/2612.14076v1)

**作者:** Marko Sladojevic `[一作]` (University of Novi Sad), Marko Arsenović `[通讯]` (University of Novi Sad)

**关键词:** `Information Retrieval` `Retrieval` `Computational Efficiency` `Benchmark` `Text`

本文在单核 CPU 上对 0.5M–1M 向量规模的二进制级联索引进行基准测试，并与 6 个主流库（FAISS、USearch、hnswlib、ScaNN、DiskANN、SVS）中的 16 种索引族在保持 99% 绝对检索质量的前提下进行比较。 创新点在于提出固定共享绝对检索质量（而非邻居召回率）的比较协议，并在 dev 阶段通过自举置信下界冻结配置；通过预注册的复制实验验证该协议；以及证明在相同距离计数下，二进制 HNSW walk 的速度优于 FAISS/USearch。 使用了 512 位符号编码、Hamming 距离扫描、HNSW 图 walk、int8 过滤、float16 重新排序的三级级联；基于 Node.js 原生插件和 SIMD 内核；对比库使用 C++/Python 接口，构建了统一的构建网格与计数阈值。 实验数据集包括 CodeSearchNet 的 7k–1M 代码搜索集合、AdvTest、BEIR 的 FiQA、Quora、CQADupStack 以及 MS MARCO 1M 文本集合；嵌入模型为 CodeRankEmbed、jina‑embeddings‑v2‑base‑code、bge‑base‑en‑v1.5。 比较方法：在 dev 查询上挑选最快且满足 0.99 绝对检索质量的配置并冻结；在 held‑out 查询上单线程单查询计时；用 library/ours 速率比评估速度，非劣势检验评估质量；复制实验显示在 0.5–1M 向量下，级联在所有 CPU 上均比 dev‑fastest 库快，且在 MS MARCO 上保持非劣势，但在 CQADupStack 上未能达到 99% 质量。 局限性：实验仅覆盖 0.5–1M 768 维向量、512 位符号码；代码集实验为探索性；内存映射索引受页面缓存影响；仅测量单核单查询吞吐；使用固定距离计数和特定库接口；未对 768 位码的时序、全量批量/多线程性能或完整搜索引擎进行评估。

---

## 376. Balancing Performance and Memory: Investigating Compression Trade-offs for Stream Aggregates

**arXiv ID:** 2612.13860 | [PDF](https://arxiv.org/pdf/2612.13860v1)

**作者:** Yi Liu `[一作]` (Chalmers University of Technology and University of Gothenburg), Vincenzo Gulisano `[通讯]` (Chalmers University of Technology and University of Gothenburg)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Compression` `Computational Efficiency` `Time Series`

研究了流聚合器状态压缩方法，并提出了基于阈值的自适应压缩策略。 创新点在于对不同压缩库的性能影响进行系统评估，并提出可动态调整压缩阈值D的机制。 使用了Snappy、Zstandard（Zstd）和JZlib压缩库，并在流聚合框架中实现了动态阈值调整算法。 使用Linear Road仿真交通监测数据集（约44M条记录）。 通过对吞吐量、延迟、内存占用和未压缩/压缩窗口比例等指标进行对比，发现Snappy吞吐更高、延迟低但内存占用最高，Zstd压缩更好但性能较差；动态调节D在保持目标n/c比例的同时对性能影响极小。 局限性包括只考虑单一阈值指标、未结合多目标或有损压缩、仅在单一数据集与窗口配置上验证，且未探索压缩库在不同硬件或更大规模场景下的表现。

---

## 377. Dial2Lang: Distilling Linguistic Memory for Emergent Language and Zero-Shot Transfer with LLMs

**arXiv ID:** 2612.13755 | [PDF](https://arxiv.org/pdf/2612.13755v1)

**作者:** Xinghai Wei `[一作]` (Beijing University of Posts and Telecommunications), Xiaoming Fu `[通讯]` (University of Göttingen)

**通讯引用:** 26520 | [OpenAlex ID](https://openalex.org/A5060631280)

**关键词:** `Computation and Language` `Robotic Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Agentic AI` `Text`

研究了一种名为 Dial2Lang 的基于记忆的框架，使 LLM 代理在不进行参数更新、无需预定义语言规则的情况下，通过迭代对话记录的洞察生成，实现语言的自发出现与跨代理迁移。 创新点在于：① 将对话历史拆分为细粒度实例记录和高层洞察两种记忆，利用 LLM 进行角色特定的反思与总结，驱动语言结构化；② 通过仅使用最新回合的记忆进行消息生成与解释，避免上下文膨胀；③ 提出三种零样本迁移方案（Only-𝒟、Only-ℐ、𝒟+ℐ），实现高效的语言共享。 技术上主要使用大语言模型（Qwen3-max、Deepseek‑V3、ChatGPT‑5）作为固定代理；通过对话记忆与洞察的文本序列化作为上下文；使用基于 LLM 的提示生成反思与总结；对不同模型与任务进行多轮实验。 使用的实验数据集包括传统的 Referencial Game（目标识别）和更复杂的 SwarmBench（多智能体协作任务）。 与 EC‑LLM、EC‑LLM‑w/insight、ESC、Vanilla‑Comm 等基线相比，Dial2Lang 在任务成功率上至少提升 16%，在 Topographic Similarity、同义词与同音词指标上均表现更优；在语言迁移时，Token 消耗比从零开始重新学习低 99.7%，且在不同模型容量下均保持稳健的性能。 局限性包括：① 洞察生成依赖 LLM 推理，受限于交互数据的稀疏与可能的偏差；② 当前仅检索最近回合的记忆，未充分利用长期历史；③ 评测任务规模相对有限，未来需在更复杂、需要长时记忆的场景中验证。

---

## 378. Extended Learning Self-Tuning Regulator: Learning What Repeats and Robust to Changes

**arXiv ID:** 2612.15412 | [PDF](https://arxiv.org/pdf/2612.15412v1)

**作者:** Homayoon Beigi `[一作]` `[通讯]` (Columbia University), Homayoon Beigi (Columbia University)

**关键词:** `Robotics` `Robotic Intelligence` `Time Series` `Sequential`

本文提出了扩展学习自适应调节器（ELSTR），在每个采样节点同时融合前一次瞬时模型和前一次重复模型，以实现对随重复变化的机器人任务和工况的快速学习。 创新点在于将 ELSTR 的速度误差拆解为预测误差和法则短缺，并在此基础上引入两层学习：学习参考偏移 (+ref) 与基于残差的法则校正 (+rc)，从而在保持对变化工况适应的同时显著消除可重复误差。 方法使用递归最小二乘估计器构建局部模型、协方差交叉融合、以及基于闭环误差的增量学习滤波器，实现了多维时空上的参数自适应与误差补偿。 实验使用70个条件，包括两条理想六关节链、Pelican 直驱臂、PUMA 560、Delta 机器人以及气动肌肉关节的仿真模型，涵盖了任务重复、负载、摩擦、节拍和工况漂移等多种变化场景。 通过与经典迭代学习控制（ILC）以及 ELSTR 原版进行对比，ELSTR+ref 在 41 条条件、ELSTR+rc 在 22 条条件下明显优于 ELSTR 本身，整体误差平均下降至 0.95 倍；在 54 条工况变化的条件中，ELSTR 在 48 条情况下优于最强 ILC。 局限性包括学习层在工况快速变化时可能失效、闭环稳定性分析未完全证明、以及在某些传感器配置（如差分速度）下噪声放大和学习增益选择的敏感性。

---

## 379. C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis

**arXiv ID:** 2612.15338 | [PDF](https://arxiv.org/pdf/2612.15338v1)

**作者:** Shenglang Zhang `[一作]` (City University of Hong Kong), Shuang Qiu `[通讯]` (City University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Transformer` `Vision Language Model` `Large Language Model` `Chain-of-Thought` `Multimodality` `Image` `Text`

构建了一个自闭环的 VLM 自我演化框架，通过自适应课程表和从零开始的数据合成来提升模型的多模态推理能力。 (1) 采用两级自适应课程调度（主题级与难度级）依据验证动态分配生成预算；(2) 设计无种子（seed‑free）从零生成视觉任务的 Proposer–Coder–Solver 体系；(3) 完全自动化闭环，省去外部数据和人工指导。 利用 Proposer、Coder、Solver 三个基于同一底层模型的角色；Proposer 生成带视觉布局的题目‑答案对；Coder 通过 ReAct 循环编写并执行 Python 脚本渲染图像；课程调度器利用验证探针评估性能；数据合成采用程序化图像生成；自我演化闭环训练。 在七个多模态推理基准上评估，涉及 VQA、NLVR2、GQA、MMU 等多种视觉问答与推理数据集。 与基线模型、其他自我演化、RL、RLVR 等方法对比；在 Qwen3.5‑9B 上提升 3.6pp，Qwen3‑VL‑8B‑Instruct 提升 3.5pp，超越多种强基线，且训练成本更低，性能与监督 RL 方法相当。 仍依赖强大的底层模型和 ReAct 脚本执行环境；合成任务与真实场景的差距可能限制极端难度任务的表现；对其他 VLM 架构的泛化尚待验证；缺乏人类评估和外部多样性检查。

---

## 380. Comparing Cost Models for Traffic Assignments: Simulation vs. Volume Delay Function

**arXiv ID:** 2612.15007 | [PDF](https://arxiv.org/pdf/2612.15007v1)

**作者:** Thomas Bläsius `[一作]` (Karlsruhe Institute of Technology), Julius Schömer `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Computational Efficiency` `Graph` `Tabular`

对比了基于BPR的函数式成本模型和MATSim仿真模型在大规模城市交通分配评估中的准确性与效率，并研究了时间依赖和溢出效应对评估差异的影响。 首次系统地评估了在大规模场景下函数式模型与仿真模型的相互一致性，并证明BPR模型即使在忽略时间依赖和溢出效应时仍能作为有效代理。 使用BPR函数、MATSim QSim（队列与波动模型）、Frank-Wolfe最佳响应算法、系统最优与用户均衡求解、随机混合等技术进行交通分配与评估。 采用斯图加特市区的真实交通需求数据，包含135k节点、307k有向边和约25.8万条旅行记录（250k乘客）。 通过比较不同算法产生的分配对的BPR与MATSim评估成本，计算Spearman相关系数，结果显示同一算法内部几乎完全一致，整体正相关但跨算法存在一定负相关；BPR在多种设置下与MATSim相关性在0.7-0.9之间，性能上BPR评估速度快数百倍。 局限在于无法区分时间依赖与溢出效应的具体贡献、只关注单一城市场景、以及对极端拥堵或低密度区域的评估误差未系统检验。

---

## 381. Fine-Grained Wind Turbine Reliability Analytics and a Quantitative FMEA Foundation Enabled by Corroborating Semantically Structured Maintenance Records with SCADA Data

**arXiv ID:** 2612.15035 | [PDF](https://arxiv.org/pdf/2612.15035v1)

**作者:** Max Malyi `[一作]` (University of Edinburgh), Andre Biscaya `[通讯]`

**关键词:** `Computational Engineering, Finance, and Science` `Anomaly Detection` `Explainability and Interpretability` `Transformer` `Large Language Model` `Time Series` `Tabular` `Text` `Graph`

本文通过将大型语言模型提取的结构化维护记录与SCADA、报警日志以及资产拓扑关联，构建了一套面向风电机组的可靠性与FMEA评估框架。 创新点在于将语义化CMMS记录与多源运行数据实现精确归因，并采用物理负荷分解的FMEA方法，避免传统RPN的主观性，同时实现多轨治理与未归因事件可视化。 使用了零数据保留的LLM工作流（Python、JSON Schema）、SCADA时间序列处理、事件匹配规则、曝光归一化和负荷分解公式。 数据集涵盖280台陆上风机（31个场站）2017-2026年，共计2,563.3机年SCADA、报警日志和16,316条CMMS工作单，其中10,447条为符合条件的维护事件。 与传统累计率或专家驱动FMEA相比，本方法在同一数据集上实现了28.2%事件可归因、每机年6.3小时的可归因停机，且对不同匹配阈值和曝光范围的鲁棒性可在±7%范围内保持，显著提升了可靠性量化的物理意义。 局限性包括：依赖于CMMS提取的工作单范围有限、未覆盖预防性维护与条件监测数据、语义标签仍缺乏多专家盲审、时间戳取整导致的归因误差以及对零事件机组曝光的近似处理。

---

## 382. DiffNeuron: Decoding Latent Differential Knowledge in Vision Foundation Models

**arXiv ID:** 2612.14741 | [PDF](https://arxiv.org/pdf/2612.14741v1)

**作者:** Hongyi Gao `[一作]` (University of Sydney), Tat-Seng Chua `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Contrastive Learning` `Image` `Audio` `Time Series` `Magnetic Resonance Imaging` `Computed Tomography` `Ultrasound` `Electrocardiogram`

提出 DiffNeuron 方法，在冻结的视觉基础模型中通过差分选择度量识别能区分异常/变化区域与背景的原生神经元，随后用这些稀疏神经元的欧氏距离作为检测分数，实现无监督的异常检测和变化检测。 创新点包括：1) 引入“潜在差分知识（LDK）”概念，阐明预训练模型中隐藏层存在可跨任务共享的差分敏感神经元；2) 设计差分选择度量（Differential Selectivity）来筛选最具区分性的原生神经元；3) 证明所选稀疏神经元在多任务（AD 与 CD）间共享，并可迁移到未见的图像操作定位任务。 技术手段：差分选择度量（基于目标/背景均值差异的归一化比值）；稀疏读出（仅使用 DS 选出的神经元的欧氏距离）；冻结的预训练视觉模型（DINOv3-L、DINOv2-L、CLIP-L）作为特征提取器；基于标注校准的神经元预算确定与阈值设定。 实验使用 14 个数据集，覆盖 8 个子域：12 个视觉数据集（LEVIR-CD、WHU-CD、S2Looking、SECOND、TSUNAMI、VL-CMU-CD、MVTec-AD、VisA、Brain MRI、Liver CT、Retina OCT、ShanghaiTech）以及音频/ECG 图像表示的 DCASE 2025 与 ECG5000。 通过与多种现有 AD/CD 方法（如 PaDiM、PatchCore、DynamicEarth、SIMSaC、AnomalyDINO 等）在同一数据集上进行对比，DiffNeuron 在 12 个视觉任务中大多获得最高或近似最高的 AUROC/F1；在 CASIA v1、AutoSplice 的图像操作定位任务上，使用 13 个共享神经元即可超越全量读出和随机子集；预训练模型对性能至关重要。 局限性：1) 需要少量标注进行校准，缺乏完全无监督；2) 仅在冻结模型下工作，对模型微调和可解释性探索有限；3) 对输入噪声、模糊等干扰的鲁棒性仍有提升空间；4) 共享神经元数量有限，跨任务迁移效果不够稳健。

---

## 383. Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance

**arXiv ID:** 2612.14018 | [PDF](https://arxiv.org/pdf/2612.14018v1)

**作者:** Mark Nowak `[一作]` `[通讯]` (Conflux Laboratory), Mark Nowak (Conflux Laboratory)

**关键词:** `Computation and Language` `Classification` `Retrieval` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Contrastive Learning` `Text`

本文提出一种名为catsort的多语言双编码器模型，用于自动将零售商目录中的商品标题映射到援助项目的商品分类体系。 创新点包括：不需要针对每个分类列表训练分类头，利用原型检索并引入中心化与hubness校正；通过语言模型裁判生成海量标签并进行短列表纠正；以及针对CPU部署的动态INT8量化与批量非确定性控制。 采用的技术是多语言E5-small双编码器、对比学习、硬负样本挖掘、hubness校正（中心化+CSLS）、动态INT8量化、Rust/ONNX部署。 训练数据为约一百万条多语言商品标题（来自Web Data Commons、采购记录、Shopify、Amazon查询、Open Food Facts等），标签由开源大语言模型（GPT-OSS-120B等）生成并经过短列表纠正；评估使用人工审核的Gold Set（GPC、UNSPSC、MCC）以及Shopify的Google分类。 与基线相比，模型在GPC/UNSPSC/MCC的Accuracy@1提升至0.34–0.37、Accuracy@5达0.60–0.64；在Google上Accuracy@1为0.32；在CPU上每核60–120条/秒，内存约0.4 GB。 主要限制包括：缺乏人工标注的黄金集；对援助商品分类及未见catalogue的泛化尚未验证；模型误差受语言模型裁判噪声限制；未使用描述、图片等额外特征；CPU部署导致模型规模受限。

---

## 384. Motion Tubes: Spatiotemporal Control for Steering Speech-driven Human Video

**arXiv ID:** 2612.15258 | [PDF](https://arxiv.org/pdf/2612.15258v1)

**作者:** Yifang Pan `[一作]` (University of Toronto), Christian Theobalt `[通讯]` (Max Planck Institute for Informatics)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Flow-based Model` `Optical Flow` `Video` `Audio` `Multimodality` `Benchmark`

本文提出一种新的运动管束（Motion Tube）控制方法，用于语音驱动的真人视频生成，并在此基础上训练并评估了一个结合视觉、音频与管束条件的扩散模型。 创新点包括：①把点轨迹扩展为带半径的运动管束，允许视频模型在管束内自由添加细节；②设计了基于Bézier曲线的误差受限曲线拟合来合成训练样本；③利用管束半径作为控制精度的可调参数，既能精确跟随，又能在误差范围内生成自然运动；④创建了Speak and Steer Bench数据集，用于评估匹配与误差轨迹下的控制效果。 主要技术手段：预训练音视频扩散模型（LTX‑2.3、Wan‑5B）通过LoRA微调；管束条件以渲染视频形式作为控制标记，采用in‑context conditioning；使用流匹配（flow‑matching）目标进行训练；实现了控制标记的 token 跳过以提升推理速度；使用贝塞尔曲线曲线拟合与误差截断来生成管束训练数据。 使用的数据集包括：OpenHumanVid（语音视频），Kinetics‑700（动作视频），以及新构建的 Speak and Steer Bench（含真实与对抗性轨迹）。 与基线（ATI、GWTT、FlexTraj、Wan‑Move、AVControl等）在重建和对抗性控制任务上进行对比。评估指标为轨迹误差（EPE）、一致率（ACC@0.01/0.05）、视觉质量（FVD、FID）和同步度（Sync‑Net）。实验结果显示：在精确管束（r=0）下模型在所有任务上均达到或超过最优控制一致率；在更大半径下保持高一致率同时提升了FVD/FID和同步度；在用户研究中被评价为与最精确模型相当但运动更自然。 局限性：只能控制第一帧可见像素，长视频分块后可能因遮挡导致漂移；当前管束半径固定，无法实现随时间变化的精度；对多参考图像或遮挡信息的支持不足；对非语音驱动的复杂物理运动尚未充分验证。

---

## 385. CoMo-WM: Conservation-Structured Hybrid World Models for Free-Floating Coupled Manipulation

**arXiv ID:** 2612.14830 | [PDF](https://arxiv.org/pdf/2612.14830v1)

**作者:** Zizhe Wang `[一作]` (Astroup Lab), Mengyi Yan `[通讯]` (Shandong University)

**关键词:** `Robotics` `Robotic Intelligence` `World Model` `Mesh` `Graph` `Benchmark`

提出了CoMo‑WM这一面向自由漂浮耦合操纵的混合世界模型，利用SE(3)*共轭运动与冲击门实现动力学守恒，支持零惯性CAD控制； 创新点在于将共轭动作分裂与Compact‑Support冲击门、SPD Schur补惯量和可微无标签IC‑CLS结合，形成自监督的惯量估计与可解析的逆动力学； 采用Strang‑split SE(3)*动力学、Newton第三定律冲击门、可微IC‑CLS、SPD Schur补、Generalized Jacobian控制器及GPU并行Latent MPPI； 使用MuJoCo/MJX三个基准（SpaceCapture、AquaGrasp、AeroGrasp）和完整CAD的NASA CALIPSO+Kinova Gen3+Robotiq 2F‑85四个未知目标的数据集； 与BlackBox MLP、Soft‑Physics、DeLaN等传统模型对比，CoMo‑WM在位置/姿态误差、零射击捕获率、OOD 质量比例泛化方面均优于对手，NASA场景捕获成功率提升一倍； 局限在于假设已知URDF、低维状态、无视觉反馈，对重力敏感的IC‑CLS在有重力的环境下不稳定，硬件验证仍待进一步展开。

---

## 386. PathoAlign: Pathology-Adapted Dense Correspondence for Gigapixel Whole-Slide Image Registration

**arXiv ID:** 2612.14605 | [PDF](https://arxiv.org/pdf/2612.14605v1)

**作者:** Yi Wang `[一作]` (Westlake University), Ren Sun `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Convolutional Neural Network` `Transformer` `Image` `Biomedical Data`

提出并实现了一种名为PathoAlign的全密集特征匹配模型，用于在全切片级别完成WSI的全局对齐和局部精细配准。 创新点包括：①利用大规模合成WSI对进行病理域适配训练，并引入质量感知的置信度监督；②在推理时通过置信度和前后循环一致性门控实现多分辨率粗匹配的可靠融合；③实现一次性全局+局部配准，无需外部关键点或手工标注。 技术实现基于RoMa架构（全局匹配+VGG残差细化），采用DINOv2 ViT-L/14特征提取，VGG19-BN细化模块，合成数据生成、质量感知置信度目标、前后循环一致性门控和多分辨率融合，全部在GPU上加速。 训练使用公开病理图像集合ADPv2和UniToPatho；评估数据集包括ANHIR、HyReCo以及自制的12张鼠标视网膜连续切片标注集。 与DeeperHistReg、VALIS、LDDMM等基线在三组数据上对比，PathoAlign在TRE、rTRE、RMSE、P95等指标上均优于对手；平均误差分别为ANHIR 33.5像素、HyReCo 78.9像素、Retina 51.6像素；在nAUC和完成率上最高，运行时间亦最短。 局限性：依赖GPU加速，跨分辨率融合增益有限；对已良好配准的样本可能略有退化；需要更多真实世界数据验证融合策略的鲁棒性。

---

## 387. Scalable Semantic Division Multiple Access

**arXiv ID:** 2612.14501 | [PDF](https://arxiv.org/pdf/2612.14501v1)

**作者:** Maojun Zhang `[一作]` (University of Hong Kong), Kaibin Huang `[通讯]` (University of Hong Kong)

**关键词:** `Information Theory` `Restoration` `Transformer` `Diffusion model` `Image`

提出了一种可扩展的语义分割多址（SSDMA）方案，使用共享DeepJSCC模型和用户特定的语义交织实现用户分离，并在接收端采用并行的扩散Transformer辅助SIC进行特征去噪与干扰消除。 创新点包括：1）通过共享DeepJSCC模型配合用户交织，将结构化干扰近似为高斯噪声，实现用户无模型参数分离；2）结合扩散Transformer去噪器、外推信息提取与阻尼的并行SIC，实现稳定且高效的干扰抑制；3）理论上给出特征去噪-重建折衷的下界以及固定点有效SNR分析；4）在多用户情形下相较于正交多址（OMA）获得更优的重建质量。 所使用的技术包括DeepJSCC编码/解码、语义交织（Permutation）、扩散Transformer去噪器、SNR估计模块、并行SIC接收机、外推信息提取与阻尼、理论分析（低界、固定点），以及在AWGN与Rayleigh衰落通道上的实验评估。 使用COCO 2017验证集（5,000张256×256的图像）进行训练与测试。 通过与ADJSCC、JSCC w/o SIC、Shuffle、OMDMA、DeepMA以及正交多址等多种基线在PSNR/SSIM指标上进行对比。实验显示：在等功率AWGN或Rayleigh多址场景下，SSDMA在用户数增加和高SNR条件下显著优于所有基线，并在两用户正交对比中实现更优的重建质量Pareto前沿。 主要限制包括：1）需要预先分配用户交织矩阵；2）并行SIC迭代会产生较高的推理延迟；3）理论假设干扰近似为高斯，实际中可能存在偏差；4）未考虑异步、无授信访问、动态用户活跃与不完美CSI等实际场景；5）对干扰估计误差和SNR估计误差敏感。

---

## 388. Can LLMs Survive Analog In-Memory Computing Without Retraining?

**arXiv ID:** 2612.13774 | [PDF](https://arxiv.org/pdf/2612.13774v1)

**作者:** Antonio Faria `[一作]` (Technological University of Shannon), Joao L. Vilaca `[通讯]` (Polytechnic University of Cavadov Ave)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

在仿真环境中评估七个未训练的LLM在五种不同AIMC技术（SRAM、CMOS、FeFET、ReRAM、PCM）上的鲁棒性，并确定每个模型对读噪声的阈值； 首次提出模型特定的读噪声阈值，证明其能跨技术预测模型能否存活；采用预注册实验设计消除分析偏差；系统比较多种内存技术对LLM性能的影响； 使用预注册的模拟实验框架，结合SNR、保留比例等指标，评估七个LLM在不同读噪声、漂移和编程误差条件下的表现； 主要使用GSM8K数学题测试集（819个保留样本），辅以IFEval和ARC-Challenge等任务； 通过比较A_analog/A_clean的保留率并划分生存类别（≥0.9、0.5-0.9、<0.5）来衡量性能；发现2B参数以上模型在特定读噪声阈值下可保持≥90%精度，阈值预测多技术生存率≈85%+；能量估计显示部分模型在模拟下的每-token能耗低于GPU； 仅基于仿真，未实测FeFET/ReRAM的实际读噪声；漂移模型可能偏高；未进行模型微调或训练，缺乏对更大模型的验证；能量估计仅包含动态部分，未考虑静态功耗、互连和控制开销等。

---

## 389. FTCertQOS - A verified operating system for fault-tolerant quantum computers

**arXiv ID:** 2612.14674 | [PDF](https://arxiv.org/pdf/2612.14674v1)

**作者:** John Zhuoyang Ye `[一作]` (University of California Los Angeles), Hartmut Häffner `[通讯]`

**关键词:** `Operating Systems` `Benchmark` `Physics Related`

设计并实现了一个可验证的微内核操作系统 FortiQ，用于大规模容错量子计算，并在三种硬件平台上评估其性能。 首次提供完整的系统调用接口，硬件无关的抽象，及时的容错服务，并通过 Lean 形式化证明了无死锁、无饥饿和满足故障容错期限的性质。 结合 C 语言微内核、Lean 形式化验证、RISC‑Q 控制层、全栈数字设计系统、回归校准、基于噪声模型的逻辑错误率评估。 使用七个不同硬件设计（超导转子、离子阱、原子阵列）的实验数据，以及 12 个小程序和 4 个压力测试工作负载。 与基线（无保证）内核、排他使用以及不同工厂/解码器配置对比，结果表明 FortiQ 能在保持逻辑错误率不升高的前提下，使吞吐量提升至排他使用的 1.5–3 倍，并且能扩展到上万物理 qubit 的大规模工作负载。 尚未在真实量子硬件上验证，噪声模型假设与实际情况可能存在偏差；同时系统目前对动态资源需求和多台机器协同的支持仍有限。

---

## 390. LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation

**arXiv ID:** 2612.14519 | [PDF](https://arxiv.org/pdf/2612.14519v1)

**作者:** Farshad Noravesh `[一作]` (Monash University), Arghya Pal `[通讯]` (Monash University)

**关键词:** `Machine Learning` `Generation` `Drug Discovery` `Transformer` `Contrastive Learning` `Text`

提出了LoopChem，一种参数高效的权重共享循环Transformer，用于分子SMILES生成； 创新点在于连续步长位置注入、层归一化重中心化和辅助CKA对齐损失，以及无参数的CKA收敛停止策略； 采用权重共享Transformer、连续步长嵌入、层归一化重中心化、CKA对齐损失、梯度流追踪与动态停止； 在QM9、ZINC250k、ChEMBL和COCONUT四个SMILES数据集上进行实验； 与8层标准Transformer和MolGPT比较，LoopChem参数减少7.1×、VRAM节省70%以上、有效性达到99.2%且生成速度提升约20%； 局限在于仍需手动设定CKA阈值，对极长序列或非常复杂语法的稳健性尚待进一步验证。

---

## 391. LeanASP: An Executable and Cross-Checked Formalisation of the Stable-Model Semantics in Lean 4

**arXiv ID:** 2612.15324 | [PDF](https://arxiv.org/pdf/2612.15324v1)

**作者:** Nelson Higuera Ruiz `[一作]` `[通讯]` (Centro Nacional de Inteligencia Artificial), Nelson Higuera Ruiz (Centro Nacional de Inteligencia Artificial)

**关键词:** `Artificial Intelligence`

在 Lean 4 中完成了命题稳定模型语义的完整形式化，提供了可执行的答案集求解器，并与 clingo 进行逐元素交叉验证；同时证明了从 Gelfond–Lifschitz 减弱、完成、循环公式到 here‑and‑there 平衡、强等价、分割定理等经典表征的相互一致性。 首个覆盖完整语义链（reduct → completion → loop formulas → HT → 强等价 → splitting）且完全可执行、无 `sorry` 的 Lean4 机械化；提供了多种扩展（选择规则、基数/权重约束、聚合、许多排序地面化、证书等）并与现有求解器 cross‑check，弥补了以往仅限于部分层次或无可执行验证的工作。 使用 Lean 4 证明助手（仅标准库）进行形式化与定理证明；定义完全可执行（包括稳定模型枚举、well‑founding 窗口、公式转换、HT 评估等）；通过脚本与 clingo 交叉比较；实现了多种性能优化（最小模型停顿、即时后果剪枝、开头搜索限制）。 采用 12 个已工作示例及经典难题（4‑Queens、Hamiltonian Path、Blocks World 等）作为测试集，构成交叉验证脚本的输入。 通过 `scripts/crosscheck.sh` 将 Lean 发展中的程序导出为 clingo 语法，逐答案集元素比较；对搜索空间过大的程序只比较答案集计数。实验表明，LeanASP 能正确枚举答案集，well‑founding 窗口在无选择的程序上显著减少搜索空间，但整体性能与工业级求解器仍相距甚远。 局限性：仅覆盖命题/有限一阶 ASP，尚未对大规模真实问题进行性能评测；依赖 clingo 仅用于交叉验证，未提供高效并行/分布式求解；Lean4 的可执行性能与专业求解器相比仍有限；目前不支持函数符号和完整的约束语言（如原子集或外部函数）。

---

## 392. Spatially and Temporally Varying Biomechanical Priors for Longitudinal Registration of the Developing Brain

**arXiv ID:** 2612.15162 | [PDF](https://arxiv.org/pdf/2612.15162v1)

**作者:** Nashira Baena `[一作]` (King's College London), Emma Claire Robinson `[通讯]` (King's College London)

**关键词:** `Artificial Intelligence` `Image Translation` `Convolutional Neural Network` `Recurrent Neural Network` `Image` `Biomedical Data` `Mesh` `Magnetic Resonance Imaging` `Benchmark`

提出一种基于递归神经网络的空间配准框架，利用空间-时间可变的生物力学生长先验实现胎儿至新生儿脑影像的精准对齐。 创新点在于将空间与时间可变的生长先验嵌入递归CNN中，并通过表面引导的生物力学正则化捕捉大尺度皮层折叠；同时实现对纵向发展动态的逐周建模。 使用3D U‑Net + SVF 的递归网络，配合 Neo‑Hookean 生物力学正则化、空间-时间生长地图、表面对应（aMSM）监督、互信息与 Dice 损失等多项技术。 使用了 Developing Human Connectome Project（dHCP）胎儿与新生儿T2‑w MRI 数据，包含 186 对纵向配对，43 个区域标签及皮层表面网格。 与 ANTs、MMORF、VoxelMorph、SynthMorph 等经典及学习型配准方法对比；在 Dice（78.8% 对 72.3%）、表面面积误差（7.7% vs 27.7%）、弧度指数更接近真实值、Jacobian 正向率更高等指标上均取得显著优于基线。 受限于纵向样本量尤其是早期胎儿扫描不足，依赖预先计算的表面生长先验，未使用合成数据和更广泛的数据增强，限制了模型的泛化与覆盖面。

---

## 393. Nested Virtualization for Arm CCA

**arXiv ID:** 2612.14153 | [PDF](https://arxiv.org/pdf/2612.14153v1)

**作者:** Jian-Lin Li `[一作]` (National Taiwan University), Shih-Wei Li `[通讯]` (National Taiwan University)

**关键词:** `Operating Systems` `Computational Efficiency` `Safty and Privacy` `Benchmark`

实现了在Arm CCA Realm中直接运行未改动的传统Arm VE hypervisor（如pKVM和主线KVM）的系统 创新点在于：①利用Arm嵌套虚拟化扩展在Realm中虚拟化EL2，实现VE功能；②引入硬件辅助的内存影子技术（shadow paging + AT指令）大幅降低Shadow PTW的开销；③支持pVM的迁移和多层虚拟机的直接运行，消除了VE与CCA生态间的兼容壁垒 主要技术包括：Arm VIRTUALIZATION EXTENSIONS、CONFIDENTIAL COMPUTE ARCHITECTURE（Realm、RMM、RTT）、嵌套虚拟化（NV/NV1/NV2）、硬件辅助内存影子（AT指令）、Shadow PT Manager/Walker、GIC和计时器虚拟化、RMI接口扩展 使用的基准数据集：Microbench（Hypercall、Virtual IPI、IO Kernel/IO User）、应用级基准（Hackbench、Netperf、Memcached、Apache、PostgreSQL）、多VM并行测试、pVM迁移、引导时间以及裸机基准（CPU争用实验） 与主线KVM和现有x86 CCA方案对比；在L2级别的微基准和应用基准中，系统的开销普遍低于KVM，硬件辅助Shadow PTW将引导时间降低约15%；然而，pVM迁移因为加密开销导致迁移时间大幅增加，L2引导时间比L1长，裸机与虚拟机的CPU争用差异也被观察到 局限性：①缺乏对SMMU/设备直通（RME-DA）的支持，无法在Realm内完成DMA保护；②实验仅在不具备FEAT_RME的Jetson Thor上模拟CCA，真实硬件性能待验证；③未实现对pVM内存加密的硬件支持，所有Realms内存保持未加密；④不支持RMM的Plane功能和多Realm隔离的进一步细粒度控制；⑤迁移性能受加密开销影响，需进一步优化

---

## 394. Reflections of Human Mathematical Cognition in NLP Corpora and Large Language Models

**arXiv ID:** 2612.13889 | [PDF](https://arxiv.org/pdf/2612.13889v1)

**作者:** Ke Wei Zhang `[一作]` (Georgia Institute of Technology), Sashank Varma `[通讯]` (Georgia Institute of Technology)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text`

研究了符号环境统计结构对数学概念学习的影响，利用800GB Pile 语料库和 Pythia 系列模型分析数字与算术问题的分布，并检验模型在数值生成和算术任务中的表现是否与人类一致。 首次将大规模 NLP 语料库与 LLM 模型相结合，系统验证数字与算术问题的幂律分布及其对模型表现和潜在表征的影响，揭示 LLM 潜在表示与人类压缩数轴与记忆事实网络的相似性。 使用统计分布分析、功率函数拟合、LLM 生成实验、惊奇度（surprisal）计算、余弦相似度与多维尺度分析（MDS）、残差流提取等技术。 800GB 的 Pile 语料库（deduped 版本）及其提取的数字和算术表达式集合。 通过数值生成任务、算术准确率与惊奇度与人类实验对照，发现 Pythia‑12B 的数字分布符合幂律并出现文化异常，算术准确率随问题频率降低、惊奇度呈现问题规模效应。准确率分别为加法 86.1%、减法 80.6%、乘法 38.2%、除法 37.1%，与人类表现高度相似。 Pile 文本仅是符号环境的偏倚子集，导致某些数字（如 99、2 的幂）过度或不足表示，模型生成的文化显著数字与人类偏好不完全一致，表明使用电子文本作为符号环境代理存在局限。

---

## 395. ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop RAG

**arXiv ID:** 2612.15038 | [PDF](https://arxiv.org/pdf/2612.15038v1)

**作者:** Hangqi Ren `[一作]` (Peking University), Donggang Cao `[通讯]` (Peking University)

**关键词:** `Computation and Language` `Retrieval` `Retrieval-Augmented Generation` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

提出并实现了基于句子级隐式关系图的多跳检索框架ROPE，采用Relation‑Driven Throughout理念，让关系在语料表示、问题拆解、并行检索和受控组装中持续引导； 将关系从单步评分提升为全流程的组织原则，首次在检索过程中保持关系连续性，避免传统方法中关系被简化或丢失； 利用句子级隐式关系索引、摘要锚点与上下文别名统一、LLM驱动的原子关系拆解、并行关系检索、基于频率的连接预算与受控证据组装等技术； 在 HotpotQA、2WikiMultihopQA 和 MuSiQue 三大多跳 QA 评测集上进行实验； 与 Dense RAG、IRCoT、HippoRAG 等基线相比，ROPE 在所有指标（Contain‑Acc、LLM‑Acc、R@300、CR@300）均领先，平均 LLM‑Acc 提升约3.2%，R@300 与 CR@300 分别提升 9–17%，且在线延迟与 token 消耗显著降低； 仅针对多跳检索设计，单跳问题缺乏轻量路径；高频关系/实体仍可能导致大型证据组，压缩过程中可能丢失桥接证据。

---

## 396. TIPBO: TabPFN-Informed Priors for High-Dimensional Bayesian Optimization

**arXiv ID:** 2612.14220 | [PDF](https://arxiv.org/pdf/2612.14220v1)

**作者:** Ruinan Wang `[一作]` (University of Bristol), Mohammad Golbabaee `[通讯]` (University of Bristol)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Tabular` `Benchmark`

本文重新评估高维贝叶斯优化（HDBO）方法，发现常用分析基准存在几何偏差，提出新的shifted-weighted任务；并提出TIPBO方法，利用TabPFN的预测均值和梯度作为高维GP的先验均值和ARD长度尺度先验，提升优化性能。 创新点在于：①揭示基准几何对HDBO比较的影响并提出shifted-weighted任务；②提出TIPBO，将TabPFN信息融入GP先验而非替代GP，既保持不确定性又引入结构化先验；③在70任务（50分析+20真实任务）上使用元调优+10种子固定配置评估，证明TIPBO在大多数任务中排名前两。 主要技术包括：高维GPBO与维度缩放的ARD先验（BO-DSP）；Tabular Prior-Data Fitted Network（TabPFN）预测均值与梯度提取；残差GP拟合与LogEI获取；元调优（TPE）与共享初始化；shifted-weighted任务构造。 使用的任务集为：50个shifted-weighted分析任务（Sphere、Ackley、Rastrigin等），20个真实高维任务（LassoBench、Mazda、MuJoCo、MOPTA08、SVM调参、Ehrlich序列设计、CEC电力系统、PMO分子设计、无人车轨迹规划）。 比较方法：BO-DSP、GIT-BO、GIT-BO-AR、TuRBO、RD-UCB、BAxUS；在每个任务上进行10个种子、500次评估，使用归一化regret-AUC作为性能指标。TIPBO平均排名1.49，70个任务中65个进入前两；相比之下BO-DSP排名2.24，其他方法均低于TIPBO。 局限性包括：TIPBO在某些特定任务（如shifted-weighted Michalewicz、SVM、CEC电力系统任务）未能位列前两；对TabPFN的前置训练依赖，可能在不同分布上表现不稳定；计算成本因TabPFN推理和GP拟合而略高；未考虑多目标或噪声显著的任务。

---

## 397. Metric-Based Few-Shot Learning with Stochastic-Lyapunov Regularization

**arXiv ID:** 2612.15391 | [PDF](https://arxiv.org/pdf/2612.15391v1)

**作者:** Mohammed Ayalew Belay `[一作]` (Simula UiB), Amirshayan Haghipour `[通讯]` (Norwegian University of Science and Technology)

**关键词:** `Machine Learning` `Meta Learning` `Convolutional Neural Network` `Stochastic Differential Equation` `Image` `Benchmark`

提出两种正则化方法，使原型网络的原型轨迹保持稳定。 创新点在于将原型轨迹建模为随机微分方程，设计弹簧（SLR）和摩擦（TVR）正则化，并给出Lyapunov稳定性证明及漂移衰减因子。 使用随机微分方程建模、Lyapunov稳定性分析、指数移动平均以及梯度下降正则化等技术。 在MNIST、Fashion‑MNIST、SVHN和CIFAR‑FS四个基准数据集上进行实验。 与标准ProtoNet和梯度裁剪方法对比，通过轨迹统计指标（路径长度、方差、漂移）显示显著提升，准确率在轻度正则化下保持不变，重正则化会导致准确率下降。 主要局限是正则化会抑制原型的有益分离，需手动调节权重，且未能自适应学习率；实验仅验证了在原型网络框架下的效果。

---

## 398. Correcting Misconceptions About Quantum-Controlled Measurement

**arXiv ID:** 2612.14581 | [PDF](https://arxiv.org/pdf/2612.14581v1)

**作者:** Ulrik de Muelenaere `[一作]` (University of Notre Dame), Peter M. Kogge `[通讯]` (University of Notre Dame)

**关键词:** `Programming Languages` `Physics Related`

对量子控制测量的语义进行系统研究，提出通用的操作语义家族并纠正了对幂等律的误解。 通过参数化的操作语义展示其能够统一Kraus分解与Coherent Quantum Operation两种既有语义，并证明幂等律在一般情况下不成立，从而为量子程序语义的统一和程序变换提供了新的视角。 采用形式语义、Kraus分解、线性算子与结构归纳证明等理论方法。 无（本文为理论分析，无使用数据集）。 以理论等价证明和语义对比的方式验证提出的操作语义与既有语义的一致性；未进行实验性能评估。 仅针对第一阶语言，未涵盖递归、循环或多测量等复杂特性，且对实际实现的可行性与效率尚未探讨。

---

## 399. Learning to find printed layers in concrete point clouds

**arXiv ID:** 2612.14293 | [PDF](https://arxiv.org/pdf/2612.14293v1)

**作者:** Honghui Du `[一作]` (University of Minnesota), Yushu Pan `[通讯]` (Columbia University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Convolutional Neural Network` `Point Cloud`

本文提出了一种利用3D混凝土打印扫描点云自动识别水平层边界的方法，结合手工高度标注进行训练； 创新点在于将多层打印的水平高度转换为归一化剖面特征，并使用Extra‑Trees回归模型显著降低边界误差，且与小型CNN对比表现更优； 采用了点云剖面提取、统计特征归一化、Extra‑Trees树模型以及基准CNN网络进行预测； 使用了包含26个打印样本、96个扫描、141个内部层边界的公开点云数据集，点云由SfM+MVS生成并手工标注； 在新样本测试中，Extra‑Trees将平均绝对误差从0.689降至0.470（提升31.8%），Dice指数提升至95.42%（比基线高1.95点）；CNN模型在某些场景表现相近但未能在所有形状和层数上保持优势； 局限性包括未验证物理尺度与曲线接缝精度、样本形状和层数有限、对外部阈值错误不敏感、缺乏独立复核与真实工况下的打印误差评估。

---

## 400. Verification of Thoughts: Leveraging Intermediate Thoughts for Unsupervised LLM Output Verification

**arXiv ID:** 2612.14731 | [PDF](https://arxiv.org/pdf/2612.14731v1)

**作者:** Aniya Aggarwal `[一作]` (IBM), Arvind Agarwal `[通讯]` (IBM)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Mixture of Experts` `Tabular`

提出一种无监督、可扩展的基于LLM推理链的评估框架，利用模型自身生成的中间推理步骤来验证表格问答的事实准确性。 创新点在于：①将推理链拆解为可执行的原子步骤并通过专家选择进行评估；②使用轻量级专家（SQL执行、算术运算、推理）在不依赖标注或真实答案的情况下验证每一步；③通过回溯依赖分析聚合步骤得分，实现实时、在线评估。 采用Chain‑of‑Thought逻辑拆解、Prompt‑based Expert Selector与Comparator、SQL/算术执行专家、回溯依赖分析，并使用GPT‑4o、Llama‑4、Mixtral等LLM实现规划与执行。 主要使用TableInstruct（TableBench）表格问答数据集，并人工在20条样本中注入错误以生成负样本；同时使用BI‑Bench作为基线。 与BI‑Bench基线对比，准确率从72.34%提升至87.23%，无误报，真阳性显著提升；评估时间从约145–320秒降低至约35秒，速度提升约9倍。 局限性包括：仅处理表格数据，无法覆盖图像或多模态输入；负样本依赖人工注入，缺乏真实错误多样性；LLM专家性能差异可能导致结果略有波动。

---

## 401. GASS: Graph-Aware Sensor Scheduling for Heterogeneous Sensor Networks

**arXiv ID:** 2612.15355 | [PDF](https://arxiv.org/pdf/2612.15355v1)

**作者:** Pau Ferrer-Cid `[一作]` (Universitat Politècnica de Catalunya), Olga Fink `[通讯]` (École Polytechnique Fédérale de Lausanne)

**关键词:** `Machine Learning` `Optimization` `Graph` `Time Series`

提出图感知传感器调度（GASS）框架，在能量受限的异构传感网络中通过图学习、中心性评分和整数线性规划实现传感器的动态选择与调度，并提供在线和离线的图信号重建。 创新点包括①将图结构与中心性指标融合用于调度决策；②在聚类层面构造整数线性规划以满足每个传感器的能量预算；③提出GASSv2版本，通过间隔促进和连续激活惩罚兼顾在线与离线重建；④支持测量精度差异和时间优先级的多目标调度。 技术方法包括图学习（平滑性最小化）、基于历史测量的聚类、图中心性指标计算、整数线性规划求解、图Tikhonov正则化、Sobolev矩阵补全以及多目标调度的超参数调优。 使用的真实数据集为西班牙巴塞罗那臭氧监测网络（9个传感器）和加泰罗尼亚温度监测网络（71个传感器）。 与穷举、QR基、D-optimal等基线以及随机调度和D-optimal调度进行比较。在线重建中，GASS在低采样率（≤30%）下的R²约提升10%；GASSv2在离线矩阵补全中与随机/D-optimal相当，且在线仍保持优势。 局限性包括：①每个簇至少需有一个能量受限传感器且总能量需满足∑p_i≥T，否则不可行；②簇划分不当可能导致整体不可行；③对簇大小和分布敏感；④需要先行图学习，且在极度稀疏或高动态场景的表现尚未验证。

---

## 402. Ultralytics Tracker: Online Multi-Object Tracking with Detector-Native Appearance and Motion Uncertainty

**arXiv ID:** 2612.14102 | [PDF](https://arxiv.org/pdf/2612.14102v1)

**作者:** Glenn Jocher `[一作]` (Ultralytics), Onuralp Sezer `[通讯]` (Ultralytics)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Object Detection` `Convolutional Neural Network` `Optical Flow` `Video`

提出一种整合YOLO检测器与跟踪器的系统，利用检测器内在的局部特征进行在线外观匹配与跟踪，并通过多尺度YOLO模型评估性能。 创新点在于：1）无需额外重识别网络，直接使用YOLO特征实现在线外观匹配；2）采用四点采样与对角线协方差的外观模型，实时更新并与场景分布比较；3）结合摄像机运动补偿与粒子滤波的运动预测，提升遮挡恢复和误匹配率。 使用YOLOv6/YOLOv8检测器、Python/ PyTorch实现的跟踪器、Kalman滤波、Student‑t外观似然评估、基于场景统计的自适应阈值、多尺度检测器与实时摄像机运动估计。 在公开的MOT15、MOT17、MOT20、DanceTrack、KITTI五个数据集的训练集上进行评估，并对不同YOLO模型尺寸（nano、small、medium、large、extra-large）进行比较。 通过TrackEval的IDF1和HOTA指标与YOLO的推理延迟进行对比；实验显示，在YOLO26x下本方法在大多数数据集上均达到最高的IDF1/HOTA，并在MOT20上实现了最低的中位延迟；在YOLO26n、medium、large等尺寸下也表现出色，尤其在MOT17的多尺寸实验中取得领先。 局限性包括：1）对外观特征的依赖导致对极端遮挡或同类目标的区分仍有限；2）高质量摄像机运动估计是前提，光流/相机运动误差会影响运动预测；3）在极大尺寸模型下延迟仍有提升空间，特别是在资源受限的移动端部署。

---

## 403. Task-Interleaved Test-Time Adaptation of Universal Segmentation Models via Image-specific Joint Adaptation

**arXiv ID:** 2612.14448 | [PDF](https://arxiv.org/pdf/2612.14448v1)

**作者:** Wei Li `[一作]` (Shanghai Jiao Tong University), Yefeng Zheng `[通讯]` (Westlake University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Transformer` `Image` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Ultrasound`

本文提出了一种针对自由碎片化、任务交错的医学图像分割场景的测试时自适应框架——Task-Interleaved Test-Time Adaptation（TI-TTA）与其实现方法Image-specific Joint Adaptation（I-JA），能够在无标签、随即到达的多任务碎片中自适应提升预训练通用分割模型的性能。 创新点在于①设计了同时应对图像外观与分割目标共同漂移的联合扰动一致性训练（Joint Perturbation Consistency Training, JPCT）；②引入图像特异性先验适配器（Image‑Specific Prior Adapters, ISPA）以在每张图像上学习专属的外观与结构先验，进一步缓解碎片间未知的跨任务漂移；③将上述模块与通用分割模型（SAM）结合，实现了在任务碎片化环境下的无监督自适应。 核心技术包括：Fast Fourier Transform 低频噪声扰动产生外观扰动；基于预测不确定性屏蔽高不确定区域产生目标扰动；教师‑学生框架下的扰动一致性训练（嵌入嵌入向量与Dice损失）；低秩适配器（LoRA）与两种先验调制网络（低频幅度、HOG结构）构成的ISPA；EMA 维护教师模型。 使用六个公开医学分割数据集：ISIC（皮肤病变）、BUSI（乳腺超声肿瘤）、Fundus-Disc、Fundus-Cup（视网膜光盘/杯）、Polyp（结肠息肉）和Prostate（前列腺），涵盖多模态（RGB、US、MRI）和多目标。 与基线 SourceOnly、单域 TTA（Tent、GraTa、MT、SAM‑TTA）以及持续 TTA（CoTTA、SAR、VPTTA、MoIE）对比，TI‑TTA/I‑JA 在六个任务的总体 Dice 分数从 73.69% 提升至 85.65%，显著优于其它方法，并在 Hausdorff 距离、碎片化鲁棒性等指标上也表现最佳。 主要局限包括：仍需人工框选或使用oracle框来提供目标提示，提示误差会影响性能；方法仅在二维医学图像上验证，跨模态/三维的通用性待进一步探究；自适应仅基于单张图像的专属先验，可能难以捕捉跨图像的长程关联；在极端碎片化或高噪声场景下的鲁棒性仍需进一步评估。

---

## 404. From a Rider's Manual to Riding Like a Pro: Skill-Retaining Reinforcement Learning for a Humanoid on a Self-Balancing Wheel

**arXiv ID:** 2612.14151 | [PDF](https://arxiv.org/pdf/2612.14151v1)

**作者:** Aliasghar Arab `[一作]` (New York University), Farshad Khorrami `[通讯]` (New York University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Tabular`

使用手册中的目标、失败、安全规则与技能层级，将人类骑一轮的学习过程映射为一系列受约束的强化学习任务，借助“Earned‑Authority Apprenticeship”框架在MuJoCo模拟器中训练人形机器人完成从起步、转弯、跑步到多边形、导航和姿态等多层级技能。 创新点：① 将手册转换为谓词（目标、失败、安全集合、符号约束）并定义技能层级；② 设计了基于先验满足符号约束的残差网络与安全护盾；③ 通过身份初始化网络增长保证每个层级起始点可行；④ 引入高置信度接受过滤器与证书门槛，保证训练过程中不会遗忘已学技能；⑤ 结合前沿教练和自适应权重调度，实现在每个层级的稳定学习。 主要技术：强化学习（PPO）、MuJoCo物理仿真、残差网络+安全护盾、身份初始化网络增长、Clopper–Pearson置信区间过滤器、前沿教练与层级重放、奖励设计、姿态控制与导航层面融合。 数据集：自建的MuJoCo任务集（stand, shuttle, reach, sprint, turn, polygon）、摩擦系数网格（0.6~1.2）、导航场景（迷宫、四个公园）以及多层级训练样本和测试样本。未使用公开标准数据集。 比较方法：在每个层级采用基准“prior-only”与“residual+prior”进行对比；通过成功率、时间、摇摆度等指标衡量；在导航层面将训练好的骑手与导航层结合后在held‑out场景中对比，成功率从≈30%提升至≈90%；在姿态层面比较不同姿态水平的成功率，表明已学的姿态权重能保留约25%目标姿态。 限制：全部实验仅在单一仿真环境与单个训练种子下完成，未进行硬件验证；未对质量、延迟、传感器噪声或推力等参数进行系统性扫描；接受过滤器与证书门槛仅在论文中理论证明，实际训练未开启；姿态训练仅在单一侧向姿态、单种子、单任务下完成；导航层未经过运动学/动力学安全证明。

---

## 405. LoNG: Learning Unified Humanoid Locomotion, Navigation, and Gaze

**arXiv ID:** 2612.15247 | [PDF](https://arxiv.org/pdf/2612.15247v1)

**作者:** Fan Yang `[一作]` (ETH Zurich), Marco Hutter `[通讯]` (ETH Zurich)

**关键词:** `Robotics` `Robotic Intelligence` `Recurrent Neural Network` `Reinforcement Learning` `Image` `Video` `Sequential`

本文提出一种单一的循环策略，利用强化学习同时学习全身控制、目标导向导航和视线控制，能够在粗糙、不规则地形上自行规划路径、调整步态和瞳孔方向。 创新点在于将时间尺度抽象放入奖励目标中，使用两条独立的奖励通道和对应的价值网络，并为头部视线引入自监督的后见先验，使机器人在没有预设路径或教师策略的情况下自主决定何处注视。 采用的技术包括：PPO强化学习、两种不同折扣率的多臂价值网络、基于深度相机的机器人中心高度网格投影、空间增强递归单元（SRU）以及自监督的视觉重建和对称性正则化。 训练与评估数据集为仿真中的多种地形（楼梯、空隙、踏石、障碍物、迷宫等）以及真实Unitree G1机器人在户外、室内障碍赛和办公楼层的实验场景。 与传统使用单一奖励、密集路径奖励或方向引导的基线相比，本方法在复杂地形和迷宫环境中的成功率显著提高，尤其在稀疏终点奖励下能够实现远距离目标导航，且转移到真实机器人后仍保持较高性能。 局限性包括仅利用几何信息，缺乏语义理解；手臂和手部仅用于避免碰撞，未能实现支撑或操纵；目前未针对高难度敏捷运动（如跳跃、跑步）进行测试。

---

## 406. Variance-Aware Sequence Policy Optimization

**arXiv ID:** 2612.14253 | [PDF](https://arxiv.org/pdf/2612.14253v1)

**作者:** Fangxun Shu `[一作]` (ByteDance), Chao Feng `[通讯]` (ByteDance)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Vision Language Model` `Reinforcement Learning` `Large Language Model` `Multimodality` `Image` `Text`

提出了一种名为Variance-Aware Sequence Policy Optimization（VA‑SPO）的强化学习框架，用于提升视觉语言模型（VLM）在多模态推理任务中的表现。 核心创新在于用组内策略比率方差σ_r作为实时自适应信号，动态调整上、下剪裁边界（ϵ_pos、ϵ_neg），从而在高方差时扩大正向探索空间、压缩负向噪声，解决了传统固定剪裁导致的“Static Dilemma”。 利用基于策略比率方差的自适应不对称剪裁机制，并在此基础上构建VA‑SPO目标函数；在实验中使用了Qwen3‑VL‑2B和8B模型，以及SFT、GRPO、DAPO、GSPO等对照方法。 在六个视觉推理基准上评测：DynaMath、LogicVista、MathVision、MathVista、MathVerse、WeMath；并在文本推理基准（AMC2023、AIME2024/2025、Minerva、Olympiad）验证通用性。 与静态剪裁的DAPO、GSPO和基线GRPO相比，VA‑SPO在所有基准上均实现了平均准确率提升，8B规模下平均提升约1.8%，并且在不同任务的难度分布上表现更稳健。 局限性包括对α、β等超参的敏感性，需要针对不同模态调优；在极端高方差情形下可能导致动态上界接近极限；以及目前仅在Qwen系列模型上验证，泛化到更广泛VLM仍需进一步研究。

---

## 407. MatNova: Asymptotically Efficient Matrix Triple PCGs with GPU Acceleration

**arXiv ID:** 2612.14478 | [PDF](https://arxiv.org/pdf/2612.14478v1)

**作者:** Neha Jawalkar `[一作]` (Indian Institute of Science), Arkaprava Basu `[通讯]` (Indian Institute of Science)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Safty and Privacy`

开发了MatNova，一个利用双重静态语码（QA‑DSSD）和GPU加速的矩阵三元组、卷积三元组及其认证版的 PCG 系统，能够在 2PC 中高效生成大批量的相关随机性。 通过稀疏噪声、独占变量分区和分块编码技术，显著压缩种子大小（降低至少 k 倍）和扩展成本（PRG 调用降 r·log k），实现了在 GPU 上 3000× 种子缩减、360× 计算节省，并首次在实际硬件上实现了高效的矩阵三元组 PCG。 使用 QA‑DSSD 安全假设、分布式点函数（FSS）、CRT 映射、Walsh–Hadamard 变换、分块 FFT、GPU 共享内存调度以及 DPF 的早期终止技术；同时采用正交多项式编码实现矩阵乘法的重排。 实验基于随机生成的矩阵和卷积数据，主要尺寸包括 512×512、256×1024 及 VGG‑16 等网络的卷积配置（3×3、stride‑1），未使用公开的标准数据集，而是生成满足实验需求的随机实例。 与最先进的 OT、HE（Bolt、Bumblebee、Rhombus、Cheetah、Octopus、Troy）以及 libOTe 等基线在相同硬件（双核 Xeon + H100 GPU）上对比，MatNova 在 GPU 上 2048 个 512×512 三元组仅需 5–6 s，速度比 HE 快 17–43×，通信量比 HE 低 1541–8808×；CPU 版仍比最佳 HE 快 13–19×，并在卷积三元组和认证三元组上同样实现了数十倍至数百倍的加速。 目前仅在半诚实模型下实现，依赖 QA‑DSSD 安全假设；对恶意安全的支持、非常大矩阵维度时的 FFT 内存瓶颈以及卷积尺寸填充导致的额外开销仍是待改进的局限。

---

## 408. Super-P is the algorithmic complexity class of large language model training

**arXiv ID:** 2612.13731 | [PDF](https://arxiv.org/pdf/2612.13731v1)

**作者:** Henry Han `[一作]` (Baylor University), Lirong Ai `[通讯]` (Northwestern Polytechnical University)

**通讯引用:** 435 | [OpenAlex ID](https://openalex.org/A5029638260)

**关键词:** `Computational Complexity` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

提出一种将程序规模视为资源的新计算模型——Scale‑Indexed Turing Machine，并基于此定义了一个名为 Super‑P 的复杂度类；证明在该类中训练大型语言模型（Transformer）可在多项式步长内解决 NP‑hard 的 exact‑fit 任务，并给出了相应的下界与阶层结构；通过在六种 Transformer（DistilBERT、DeBERTa‑v3、Phi‑4 mini 等）以及预训练和非语言模型任务上进行规模扫描，实证展示了存在“临界规模”使得模型从随机初始化到可靠输出的转折。 创新点在于①将程序规模纳入资源维度，扩展传统 P/NP 理论；②引入 Super‑P 类并证明其无最难问题、无完备问题；③通过 NP‑hard 的 Transformer 训练与统计查询下的 Parity 学习下界，建立训练过程的可计算性与不可约性；④通过实验验证临界规模与波动性，提供了可度量的“susceptibility”。 核心技术包括：Scale‑Indexed Turing Machine 的定义与分析、NP‑hard 的 Transformer 训练问题归约、统计查询（statistical‑query）下的 Parity 学习下界、规模扫描（budget sweep）与波动性分析、以及通过 reduction 推导的层次结构与无最难问题证明。 实验使用六种 Transformer（DistilBERT‑base 66M、DeBERTa‑v3‑base 184M、Phi‑4‑mini‑flash‑reasoning 3.8B 以及更小模型），在 SST‑2 数据集上进行 fine‑tuning；另外还评估了从噪声预训练的 25M 参数编码器，以及 2019 年发布的车辆调度规则与 1998 年证明的 NP‑complete lattice‑folding 任务。 通过在不同模型规模与更新步数上进行多重随机种子扫描，测量准确率均值与方差；定义并计算“临界规模”与“susceptibility”；比较结果显示临界规模随 P 下降约 P^‑0.43，且不同任务的临界规模相差 7.6×；波动峰值在临界点出现且随模型大小保持常数幅度，表明训练在该阈值以上具有可重复性；与传统规模法则相比，Super‑P 能捕捉到成功与失败的分界。 局限性包括：Super‑P 的定义基于统计查询算法族，无法覆盖所有实际优化器；缺乏最难/完备问题，导致难以给出统一的理论极限；对批量大小、学习率等超参数的理论分析仍不足；实验只覆盖了有限模型与任务，未能证明临界点在更大规模下是否收敛；未解决该类是否包含 NP‑外部问题、以及在多参数下的最优规则的可搜索性。

---

## 409. JevPTS: Prefill Time Scaling for System-1 Decision Models

**arXiv ID:** 2612.15110 | [PDF](https://arxiv.org/pdf/2612.15110v1)

**作者:** Yuheng Lu `[一作]` (Beihang University), Haifeng Wang `[通讯]` (Baidu Inc.)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Supervised Fine-Tuning` `Text` `Benchmark`

本文提出了一种称为 Prefill Time Scaling（PTS）的无训练方法——JevPTS，用结构化的输入重复在预填阶段增加计算量，提升系统1（System-1）决策模型的决策质量；并进一步通过混合预算训练（JevPTS‑Adaptation）和训练无关的门控机制（JevPTS‑Gating）进一步增强性能与 token 效率。 创新点在于：①将额外计算从后向生成或多模型调用转移到预填阶段，通过重复输入实现单前向、单深度推理；②设计无训练的输入重复方案；③提出混合预算训练提升模型对不同重复度的适应性；④提出基于输入长度的门控策略提升 token 效率。 技术主要包括：decoder‑only Transformer 的因果注意力结构、结构化输入重复、无训练的预填缩放、混合预算 LoRA 微调、门控机制以及层级与注意力的机制分析。 在七个公开基准上评估：JevBench、OpenDecisions、DecisionBench（Medium/Hard）、S1MB、This‑That、TypedDecisions 以及 MMDM，全部使用公开的 231、2680、4745 等题集。 与原始 SQO 布局、QOSQO、以及其他测试时缩放方法（如循环、推理 token、投票等）相比，JevPTS 在 29/32 比较中获得提升；JevPTS‑Adaptation 在 6/8 评测中取得最高两复制分数，并在多数任务中实现显著增益（最高 11.52 分）；JevPTS‑Gating 在 token 方面提高 34.4% 效率，仅损失 1.21 分。 局限性：不同 checkpoint、任务及输入布局对 PTS 效果影响显著，额外预填计算导致输入长度增加，需在准确率与效率之间权衡；在某些模型或布局下，增益有限或出现负面效果。

---

## 410. BeamMamba: Multi-Scale State Space Modeling for Efficient Wi-Fi Beamforming Feedback Classification

**arXiv ID:** 2612.14895 | [PDF](https://arxiv.org/pdf/2612.14895v1)

**作者:** Lincan Li `[一作]` `[通讯]` (Florida State University), Lincan Li (Florida State University)

**关键词:** `Machine Learning` `Classification` `Recognition` `Time Series`

提出 BeamMamba，一种紧凑的多尺度状态空间模型，用于基于 Wi‑Fi Beamforming Feedback Information（BFI）的活动识别。 将时间‑频率局部编码与多尺度状态空间分支相结合，利用门控跨尺度融合和自适应时间池化，在保持极低参数量的同时实现高精度识别。 使用局部二维卷积联合时频编码、Mamba式选择性状态空间块、平均池化构建时间金字塔、门控融合以及最大化头注意力的自适应时间池化。 在 BeamSense 收集的四秒窗口 BFI 数据集上进行评估，包含 11 个活动类别，约 1,355 训练窗口、250 验证窗口、265 测试窗口。 与随机森林、BeamSense‑CNN、CNN‑BiLSTM 三个基线对比，BeamMamba 在 10,319 参数下实现 97.99% 准确率、98.27% Macro‑F1，参数量比 CNN‑CNN 降低 99.5%，比 CNN‑BiLSTM 降低 85%。 目前仅针对单链接 BFI，未验证跨设备、跨场景的迁移性能，且对极低子载波预算时的鲁棒性仍需进一步研究。

---

## 411. SAFE: A Shared-Anchored Framework with Reliable Residual Correction for Incomplete Multimodal Learning

**arXiv ID:** 2612.14638 | [PDF](https://arxiv.org/pdf/2612.14638v1)

**作者:** Jiange Wang `[一作]` (Peking University), Tingting Jiang `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Classification` `Convolutional Neural Network` `Image` `Audio` `Text` `Multimodality` `Magnetic Resonance Imaging`

提出了 SAFE 框架，利用共享表示构建稳定预测锚点，并将特定表示作为可靠残差纠正，处理不完整多模态学习； 创新点在于为共享与特定表示赋予不对称预测角色，采用共享中心对齐估计缺失共享信息，并通过共享引导的门控融合与方向一致/下限约束实现可靠残差纠正，避免重建不可靠的特定信息； 技术主要包括共享中心对齐（SCA）、模态判别 + 任务监督、共享聚合模块、共享引导门控融合、方向一致与下限约束的可靠性约束，整体为并行编码器+共享聚合+门控融合架构； 实验使用 BraTS2020（脑肿瘤多模态分割）、CMU‑MOSI（情感分类）和 avMNIST（音视分类）三个基准数据集； 与 ShaSpec、PASSION、UniMRSeg、SimMLM 等最新方法对比，SAFE 在所有非空模态缺失组合上均获得或接近最优，平均 Dice/准确率提升约 1–3 个百分点，显著优于基线； 局限性包括需额外的门控与约束开销，对特定信息可靠性的依赖，且在极高缺失比例或训练样本不足时性能可能退化。

---

## 412. Mono4D: Lifting Single-Image 3D Gaussian Reconstruction to Coherent 4D Scenes from Monocular Videos

**arXiv ID:** 2612.14568 | [PDF](https://arxiv.org/pdf/2612.14568v1)

**作者:** Jingrui Ye `[一作]` (Tsinghua University), Yujiu Yang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Gaussian Splatting` `Video`

Mono4D通过把单帧的3D Gaussian Splatting结果对齐、关联并聚合，构建统一的4D动态场景表示，支持单目视频无训练无优化的实时新视点合成。 创新点在于：①几何对齐的时空Gaussian融合范式；②基于边界的Gaussian分配策略；③利用运动感知的时空Gaussian编码实现高效压缩与实时渲染。 使用了基于Sharp的前馈3D Gaussian Splatting骨干、Sim(3)几何对齐、LoMa特征匹配、VoxelFusion、基于聚类的运动编码及残差压缩。 在Neural 3D-Video、NVIDIA Dynamic Scene以及StereoDataset等多视角动态视频基准上进行实验。 与Instant4D、MoVieS、NeoVerse、Inspatio-World等基线对比，Mono4D在PSNR/SSIM/LPIPS/T‑LPIPS/DISTS等指标上均位居榜首，且场景存储仅约152 MB，显著高效。 局限性包括对前馈骨干的依赖、对极端运动或遮挡的鲁棒性待提升，以及在极长时序视频中的实时压缩效率仍需进一步优化。

---

## 413. Stochastic selection and memory-aware decomposition for optimization-based workflow placement in serverless computing

**arXiv ID:** 2612.15144 | [PDF](https://arxiv.org/pdf/2612.15144v1)

**作者:** Moritz Heinlein `[一作]` (TU Dortmund University), Sergio Lucia `[通讯]` (TU Dortmund University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Time Series` `Tabular`

提出一种基于混合整数非线性规划的工作流部署方法，并在分层分解框架下引入随机路由和内存感知约束，以降低资源阻塞导致的等待时间。 创新点：①将部署选择变量从确定性二进制松弛为连续路由概率，实现多部署的动态负载分配；②在分层分解中加入需求保留约束和功能可行性（内存资格）约束，并用欧氏范数归一化利用率惩罚，从而保持分层决策的一致性并显著降低阻塞；③结合状态感知选择策略进一步提升性能。 主要技术：混合整数非线性规划（MINLP）建模、层级分解求解、随机路由概率、内存资格约束、利用率归一化、状态感知（在线）选择规则、Gurobi 求解器。 使用的数据集：1）基于实验参数的合成工作流与请求（Poisson 速率，随机工作流结构、资源需求等）；2）Azure Functions 真实请求轨迹（时间可变）。 比较方法：在多种配置（随机/确定性选择、聚合/资格内存模型、2-4 层网络规模）下与中心化求解、启发式放置（全云、全边）及不同状态感知策略进行对比；结果显示随机选择将总成本降低至5%以内，等待时间下降约20%；分解方案相较中心化在规模增大时仍保持秒级求解时间；与启发式方案相比，结合状态感知后可进一步降低成本。 局限性：①分层分解在引入随机选择后求解时间略增；②利用率惩罚仍为启发式近似等待时间；③实验仅在合成和 Azure 轨迹上验证，未覆盖极端大规模真实网络；④无对实时动态请求的完整适应性（仅使用预先规划的路由概率）。

---

## 414. Mentaid OS: a declarative architecture for wearable embedded systems

**arXiv ID:** 2612.14534 | [PDF](https://arxiv.org/pdf/2612.14534v1)

**作者:** Thilina S. Ambagahawaththa `[一作]` (University of Southern California), Yasser Khan `[通讯]` (University of Southern California)

**关键词:** `Operating Systems` `Time Series` `Biomedical Data` `Benchmark` `Computational Efficiency`

提出了 Mentaid OS，一个基于 Zephyr RTOS 的声明式框架，允许研究者通过三个 JSONC 合约（Profile、Mobile、Schedule）在编译时完成实验定义、验证、代码生成和固件构建，从而在可穿戴设备上直接运行完整实验。 创新点在于把整个实验（硬件绑定、数据路径、手机交互、时间表）统一声明并在编译期交叉验证，实现零运行时解释器，极大降低研发成本；相较于 ESPHome、ESP32 等方案，Mentaid OS 的关注点是“实验”而非“组件”，并提供完整的类型化数据通道、记录管理与跨合约一致性检查。 使用了 Zephyr RTOS、Python 构建工具链、JSONC 合约、Common-Data 发布-订阅机制、Capability 模块化、Kconfig/Devicetree 资源映射、CMake 构建、以及固件更新（MCUboot）等技术。 使用的“数据集”主要是基于硬件测试平台（nRF5340 双核板）收集的传感器记录：EDA、PPG、BME280、AD5941 介电率扫描、以及电流计数等；实验覆盖了 11 组 benchmark，涵盖单/多速率、有限序列、外部传感器集成、完整负载等场景。 与手写 Zephyr 代码（Rz）对比，Mentaid OS 额外占用 48 kB flash、46 kB RAM；添加 PPG 仅增加 13 kB flash、7 kB RAM；新增 56 行配置；在所有实验中，所有 210 条动作均成功完成，记录速率与目标相符（≈200 Hz 甚至 600 Hz），记录计数稳定，运行时无明显死锁或丢帧；总体性能可接受且更易扩展。 局限性：仅在 nRF5340/Zephyr 平台验证，未测试跨 MCU/OS；未使用真实人类参与者，缺乏对生理信号质量与临床意义的评估；未测量每采样时延与 worst‑case 运行时间；调度器在记录停止等耗时操作时会阻塞后续动作；无电池备份时钟，需要外部同步；缺乏可用性研究与学习曲线评估。

---

## 415. Same Pose, Different Pieces: Aligning and Canonicalizing Partial Point Clouds Across Object Categories via Semantically Guided SO(3)-Equivariant Pooling

**arXiv ID:** 2612.14494 | [PDF](https://arxiv.org/pdf/2612.14494v1)

**作者:** Roy Amoyal `[一作]` (Amazon Prime Video), Tal Darom `[通讯]` (Amazon Prime Video)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Representation Learning` `Transformer` `Point Cloud`

实现了在任意SO(3)旋转下，不同实例甚至跨类别的部分点云之间的对齐，只依赖3D坐标； 通过从几何中直接学习近似旋转不变的语义描述符，并用语义引导的等变池化将其与SO(3)-等变几何特征融合，从而实现无需对应关系的部分对齐； 点云语义预测网络（基于Point Transformer V3）+ DINOv2特征；SO(3)-等变Vector Neuron编码器；语义引导等变池化；闭式Procrustes对齐；可学习的全局参考帧； ShapeNetCore（11类完整与深度视图）与OmniObject3D真实扫描； 与ICP、FGR、REGTR、RAP、BUFFER-X、EquivReg等现有配准和canonical化方法相比，单个模型在完整、部分、跨类别以及零射击真实扫描上将宏观中位角误差从百度级降至约1–10°，Acc@15°提升至80–90%等； 对高度对称或信息不足的部分视图仍可能产生多解，且对域迁移的部分扫描表现仍比完整扫描差，需进一步引入不确定性估计或增强域适应。

---

## 416. CellUDA: Unsupervised Domain Adaptation for Cell Classification in Histopathology

**arXiv ID:** 2612.15465 | [PDF](https://arxiv.org/pdf/2612.15465v1)

**作者:** Haipeng Zhao `[一作]` (Stony Brook University), Chao Chen `[通讯]` (Stony Brook University)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Classification` `Representation Learning` `Convolutional Neural Network` `Image`

提出一种轻量级无监督域适应框架CellUDA，专门用于跨域细胞分类，利用预训练的细胞嵌入空间进行自监督学习； 创新点在于：①只在细胞嵌入层做适应，避免显式特征对齐；②引入嵌入空间增强与一致性加权伪标签策略；③保持预训练模型几何结构，显著降低计算开销； 技术主要包括Mean Teacher框架、Gaussian噪声与特征丢弃的嵌入增强、置信度+一致性双重筛选的伪标签、基于交叉熵的损失组合； 在CoNSeP、BRCA-M2C、PanopTILs三大公开H&E细胞分类数据集上进行跨域评估； 与DANN、CTS、CAPL-Net等传统UDA方法以及零样本和全监督上限对比，CellUDA在所有转移任务中平均提升宏F1至5.6%，并在训练速度上提升5倍、GPU内存下降10–40GB； 局限在于：只针对细胞分类，未处理细胞级别的长尾分布；在极端域差（如染色与扫描差异）下效果仍需验证；

---

## 417. The weight hierarchy of projective Reed-Muller codes

**arXiv ID:** 2612.15073 | [PDF](https://arxiv.org/pdf/2612.15073v1)

**作者:** Rodrigo San-José `[一作]` `[通讯]` (Virginia Tech), Rodrigo San-José (Virginia Tech)

**关键词:** `Information Theory`

本文证明了射影 Reed–Muller 码的完整加权层次，即给出了所有泛化汉明权重的精确公式。 创新之处在于将射影点映射到单项式曲线，利用其数值半群求解最小 Hilbert 函数，从而完整解决了 Tsfasman–Boguslavsky 猜想，并证明 Andersen–Geil（Feng–Rao）界在所有权重上均达到上限。 采用了代数几何、数值半群与 Apery 集、足迹（footprint）论证、Heijnen–Pellikaan 赋范、压缩与移位技术、对偶性和递归证明等多种组合方法。 该工作仅在有限域上的射影空间点集上进行理论推导，并未使用任何实验数据集。 与既有的 Heijnen–Pellikaan、Sørensen 等上界进行比较后，证明所得到的权重与上界完全一致，实现了理论上的最佳性能，并在所有参数范围内给出了精确表达式。 方法仅适用于射影 Reed–Muller 码；对更一般的评估码或非射影情形需要进一步推广；此外，计算过程相对繁琐，尚缺乏高效实现。

---

## 418. AnomCraft: A Data Pipeline and Benchmark for Mask-Free Reference-Guided Anomaly Generation

**arXiv ID:** 2612.14961 | [PDF](https://arxiv.org/pdf/2612.14961v1)

**作者:** Yuanzhi Wang `[一作]` (Nanyang Technological University), Shijian Lu `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Anomaly Detection` `Transformer` `Diffusion model` `Vision Language Model` `Image` `Benchmark`

提出了AnomCraft数据管线与基准，用于无掩码参考指导的工业缺陷生成。 通过四阶段数据构造实现基于正常图像、缺陷参考和粗定位指令的生成，无需目标掩码，提升跨缺陷、空间变换的泛化能力。 利用预训练大规模图像编辑模型（FLUX、Qwen-Image-Edit）并采用LoRA微调、跨背景混合、位置标签与多位置增广等技术。 基于MVTec AD构建2955个训练四元组，并在1,480个任务的AnomCraft Benchmark上评估。 与五种预训练模型对比，AnomCraft显著提升空间对齐、参考一致性和背景保留；下游异常检测AUROC/PRO提升至约96%，并在VisA跨数据集保持优势。 仍依赖人工设计的四阶段构造，对极其稀有或结构受限缺陷缺乏充分泛化，且生成质量受模型容量与训练资源限制。

---

## 419. RadXAI: Evidence-Grounded and Verifiable Reasoning for Medical VLMs Using Radiology Data

**arXiv ID:** 2612.14150 | [PDF](https://arxiv.org/pdf/2612.14150v1)

**作者:** Shahira K. C. `[一作]` (Indian Institute of Technology Hyderabad), C. Krishna Mohan `[通讯]` (Indian Institute of Technology Hyderabad)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Generation` `Explainability and Interpretability` `Domain Adaptation` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Vision Language Model` `Reinforcement Learning` `Image` `Text` `Biomedical Data` `Multimodality`

构建并评估了一套基于检索增强生成（VRAG）的医学视觉语言模型框架RadXAI，用于在胸部X光图像上生成更可靠、可视化证据支持的诊断报告，并通过自动化对抗性探测来量化幻觉。 创新点：①将检索与生成耦合到视觉语言模型中，实现对医学图像的“检索驱动”推理；②提出基于实体级二分类的POPE式可控探测协议，用来客观衡量幻觉；③引入可验证奖励的强化学习（RLVR）来学习何时使用检索；④将MAIRA‑2视觉定位与生成报告对齐，提供可交互的可视化证据。 核心技术包括：LLaVA 1.5‑7B 视觉语言模型、LoRA微调、CheXzero 图像编码 + FAISS检索、V‑RAG多图输入、GRPO（Group Relative Policy Optimization）强化学习、MAIRA‑2定位模型、对抗性VQA探测、ROUGE、CXR‑BERTScore、RadGraph、CheXbert 等评估指标。 主要使用的数据集为 CheXpert Plus（训练/评估集）、MIMIC‑CXR、IU X‑Ray；构建了自动化的 VQA 探测集（6,940/7,056/3,076 题目）用于幻觉评估；同时使用了 33k 检索任务对 VRAG 进行微调。 与无检索、随机检索、领域自适应模型的对比表明：VRAG+检索在 CheXpert 上 MCC 提升至 +0.472，精度从 0.549 提升至 0.844，幻觉率从 45.1% 降至 15.6%；在 MIMIC‑CXR、IU X‑Ray 上也表现出类似的性能提升；但在报告级别的结构化指标（如 CXR‑BERTScore、RadGraph‑F1）提升有限。 限制：①检索质量仍受 CheXzero 编码器瓶颈限制，无法充分捕捉特定实体的相似度；②RLVR 在实验中表现为检索率坍塌，表明检索对齐不足；③仅在胸部X光上验证，缺乏对其他影像模态的通用性；④报告生成在临床准确度（CheXbert、RadGraph）提升有限，不能替代放射科医生。

---

## 420. Cybersecurity Resilience and Inclusive Growth in Women-Led SMEs: The Roles of AI Adoption and Digital Social Innovation

**arXiv ID:** 2612.15436 | [PDF](https://arxiv.org/pdf/2612.15436v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 421. Bind-and-Reconstruct Post-Training for VLA In-Context Learning

**arXiv ID:** 2612.14355 | [PDF](https://arxiv.org/pdf/2612.14355v1)

**作者:** Taewook Kang `[一作]` (Seoul National University), Jonghyun Choi `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Multimodality`

对预训练的Vision‑Language‑Action（VLA）策略进行后训练，使其能够通过上下文中的演示实现无参数更新的任务适应。 提出两项关键技术：跨模态注意力绑定（将演示动作与对应的观察和指令关联）以及动作重构辅助损失（鼓励演示表示携带任务信息）。 采用跨注意力模块、动作投影器、全上下文注意力以及共享的动作头，并结合LoRA等轻量微调方法。 在LIBERO、RoboTwin 2.0以及真实场景UR10e机器人上使用收集的演示数据进行评估。 与SFT、CoVer‑VLA、RICL、RA‑VLA、ReCAP、DARA、MimIC等基线比较，在LIBERO上平均成功率提升约21个百分点，在RoboTwin上提升约6.7个百分点，在真实机器人上提升约17.7个百分点。 对演示的依赖仍是瓶颈；当演示数量或相似度下降时性能衰退；在极端任务或视觉差异大时效果有限。

---

## 422. Safety Gates for Vision Language Agents That Act on Screenshots

**arXiv ID:** 2612.14401 | [PDF](https://arxiv.org/pdf/2612.14401v1)

**作者:** Orkhan Javadli `[一作]`, Javad Javadov `[通讯]`

**关键词:** `Machine Learning` `Safty and Privacy` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Benchmark`

设计并实现了一个两阶段视觉安全门，先用SigLIP多尺度轻量化评分快速判断，再调用一次性VLM验证，保证在屏幕截图点击任务中未授权误点率低于预设阈值。 通过Learn‑then‑Test固定序列校准三阈值多尺度流水线，提供高概率(1‑δ)尾部风险控制，并与1D CRC/CORA严谨对比，证明可在显著降低VLM调用与用户阻力的同时保持风险上限。 使用SigLIP 2做多尺度特征提取，单通量级VLM（Qwen3‑VL 4B/2B）进行一次性验证，配合Learn‑then‑Test与固定序列二项检验实现风险上限保证，并加入手工特征如光照、边界距离等。 采用ScreenSpot‑v2视觉点击基准（730张截图，共1272个点击任务）及合成任务回声弹窗扩展进行训练、校准与测试。 在clean测试上，4B Cascade在α=0.05时风险≤0.05，用户阻力仅为原始基线的约30%，VLM调用率下降60%；与1D CRC相比，误率下降30%，计算量降低；在弹窗干扰下，单独校准后风险控制恢复，但需完全阻止。 仅适用于单步点击，误点未区分危害级别；依赖截图无DOM信息，弹窗/白盒攻击易破坏；需要人工标注校准，且在非IID分布下风险保证失效。

---

## 423. Spatial++: Investigations in Embodied Interaction Configurations for Co-Creating with Real-Time Generative AI

**arXiv ID:** 2612.15248 | [PDF](https://arxiv.org/pdf/2612.15248v1)

**作者:** Summer Chao `[一作]` (Carnegie Mellon University), Dina El-Zanfaly `[通讯]` (Carnegie Mellon University)

**关键词:** `Human-Computer Interaction` `Generation` `Transformer` `Diffusion model` `Prompt Engineering` `Multimodality` `Image` `Audio` `Text`

设计并评估了三种基于身体感知的实时生成AI交互探针（彩色粘土、音频乐器、手势），探究其在协同创作中的感知、控制和创作体验。 首次将身体动作、即时反馈与生成AI结合，提出了可读映射、可识别人类贡献、可调节生成变异和多样化身体表达等四大设计原则。 采用 ControlNet 与 StreamDiffusion 生成模型；通过摄像头、麦克风和 MediaPipe 进行形状、音频频谱和手部姿态的实时捕捉，将多模态输入映射到文本提示与结构条件，实时生成视觉内容。 未使用公开数据集，所有生成内容由模型根据自定义提示和实时捕获的身体输入产生；实验数据为 24 名参与者的思考记录、访谈与问卷。 采用 24 人以内的对照实验（三种探针全程体验、自由探索+指导探索两阶段），通过语义差分量表与主题分析评估感知共创、可预测性、控制感和趣味性；未进行数值性能对比，主要报告体验与可玩性为正向结果。 局限性包括：三探针在多维度（持续性、感知精度、映射关系、模型配置等）上未单独隔离，无法单独归因；未测量更新延迟；声音探针频率识别不稳定；实验仅捕获初始体验，未观察长期学习；受试者为创意/技术背景人群，缺乏多样化与可访问性验证；未与传统文本提示系统做对照。

---

## 424. CIDER: Progressive Cell-Conditioning for Drug Synergy Prediction

**arXiv ID:** 2612.14516 | [PDF](https://arxiv.org/pdf/2612.14516v1)

**作者:** Jixuan Peng `[一作]` (Soochow University), Weiran Cai `[通讯]` (Soochow University)

**关键词:** `Machine Learning` `Drug Discovery` `Graph Neural Network` `Contrastive Learning` `Graph` `Tabular` `Biomedical Data`

本文提出CIDER框架，用细胞持久化条件来整合分子视图与知识图谱视图，以提升药物组合协同效应预测的准确性。 创新点在于：①跨视图保持细胞条件，既在视图内进行细胞自适应，又通过细胞锚定的证据交换实现视图间信息共享；②多粒度对比对齐与一致性正则化，稳定跨视图表示；③在转导和冷启动场景下均展现显著优势。 使用了基于分子指纹与图卷积的微观编码、基于RGCN的宏观知识图谱编码、FiLM式细胞条件化、跨视图自注意力与门控交换、对比损失和KL一致性正则化。 数据集包括DrugCombDB和OncologyScreen两大药物协同数据库，并构建了包含药物-蛋白-细胞-组织关系的异构知识图谱。 与GraphSynergy、DeepDDS、KGANSynergy等8种基线比较，CIDER在两数据集的转导和三种冷启动设置下均取得ACC、AUC-ROC和AUPR最高，提升幅度可达3–5个百分点。 局限性在于仍依赖已构建的知识图谱和实验数据，跨视图一致性正则化对计算成本有一定影响，且对极端稀缺细胞系或药物组合的预测仍有挑战。

---

## 425. Minimax Optimal Coherent Imaging via Preconditioned Gradient Descent

**arXiv ID:** 2612.14341 | [PDF](https://arxiv.org/pdf/2612.14341v1)

**作者:** Junren Chen `[一作]` (Columbia University), Arian Maleki `[通讯]` (Rutgers University)

**关键词:** `Information Theory` `Optimization` `Computational Efficiency` `Image`

提出了针对多视角相干成像模型（含散斑噪声）中信号估计的预处理梯度下降（Preconditioned PGD）算法，并证明在满足一定的矩阵条件下，算法从任意可行初始化即可线性收敛，且估计误差达到信息学下界的最优阶数。 创新点包括：
1) 设计了仅需对角线即可高效实现的预处理矩阵，显著加速梯度更新；
2) 引入“受限近似可逆性条件”（RAIC）统一分析收敛与统计误差；
3) 在宽矩阵（m≥n）与瘦矩阵（m≤n）两种极端配置下给出统一理论框架，消除了以往MLE分析中的多余 L‑independent 误差项；
4) 证明了在满足简单的“近等距性”与“均匀浓度”条件下，算法对高维结构信号（低维覆盖数 k）实现极限性能。 主要技术手段包括：
- 受限近似可逆性（RAIC）分析法，用以控制梯度步长与理想下降方向的差异；
- Hanson‑Wright 以及 Bernstein 等尾分布不等式，配合覆盖数论证非均匀/均匀浓度估计；
- 对角线预处理矩阵构造，基于矩阵协方差的近似对角化；
- 统一投影与预处理的配合，保持约束集不变并简化迭代公式。 实验使用合成数据：
- 信号：块常数（k 个块，幅度在 [0.5,1.5] 内均匀采样），满足低维集约性假设；
- 观测矩阵：三种族类——高斯、Rademacher（±1）以及 SORS 型结构化矩阵；
- 参数设置覆盖宽矩阵（m/n=4）和瘦矩阵（m/n=0.25）两种极端。 与传统无预处理的投影梯度下降（PGD）进行对比，结果表明：
- 预处理算法在几次迭代内即可达到稳态误差，PGD 收敛缓慢；
- 误差随噪声方差、视角数 L、信号维度 k 与测量维数 m 的变化符合理论预期（O((m+σ²)²klog n / (m²nL)) 或 O((n+σ²)²klog n / (m²nL))）；
- 三种矩阵族在大多数配置下表现相近，说明理论对结构化矩阵的适用性。 局限性：
- 仅在高斯矩阵下完成了对瘦矩阵（m ≤ cn）理论证明，其他子高斯或结构化矩阵在此区间缺乏严格证明；
- 预处理矩阵分别针对宽矩阵和瘦矩阵，未覆盖介于 cn 与 Cn 之间的中等比例情况；
- 预处理和投影的设计仍基于理想的矩阵条件，实际应用中可能需要进一步适配；
- 本文仅使用合成数据，缺乏真实相干成像实例验证。

---

## 426. VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents

**arXiv ID:** 2612.14598 | [PDF](https://arxiv.org/pdf/2612.14598v1)

**作者:** Hengjie Zhu `[一作]` (Chinese Academy of Sciences), Weiping Wang `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

在多模态长时序代理任务中，作者提出一种无训练、无损的框架，利用推测式解码加速生成，同时通过两种机制有效管理代理历史，解决了传统 drafters 随交互轮数增长导致的速度下降问题。 创新点包括（1）Turn‑Aware Context Compaction：按完整交互轮次裁剪旧缓存并重新映射到连续位置，消除旋转位置间隙；（2）Visually Gated Feature Rectification：使用低秩残差适配器根据过去图像/文本注意力权重校正目标隐藏特征，保持单轮训练 drafters 的决策边界；两者结合实现无训练的全链路无损加速。 采用推测式解码、链式/树形/块式 drafters（HiViS、MSD、EAGLE‑3、DFlash、MMFlash），结合 KV 缓存物理裁剪、旋转位置重映射、低秩残差校正、注意力门控与多深度交叉熵训练。 在四个长时序多模态基准（BALROG、Sokoban、Crafter、OSWorld‑Verified replay）以及单轮视觉问答基准（ScienceQA、AI2D）上进行实验。 与 3 个目标模型（Qwen2.5‑VL‑7B、Gemma 4 12B、Qwen3.5‑9B）以及 7 种 drafters 交叉验证，实验显示该框架在所有组合上提升接受长度并实现最高 5.79× 的解码速度提升（对比自回归），相对原始 drafters 则提升 2.29–2.86×，且保持与完整 greedy 输出完全一致。 局限性：不处理首轮视觉 grounding 的误差；实验仅在 7B–12B 非思考模型、冷启动提示上进行，未验证与分页/稀疏注意力等大规模系统的兼容性；缺乏对更大规模推理轨迹（如 65k 以上）以及嵌套虚拟化环境的评估。

---

## 427. When a Teacher Contradicts Its Own Rules: Rule-Constrained On-Policy Distillation

**arXiv ID:** 2612.15222 | [PDF](https://arxiv.org/pdf/2612.15222v1)

**作者:** Xiang Chen `[一作]`, Jiayi Chen `[通讯]`

**关键词:** `Machine Learning` `Knowledge Distillation` `Transformer` `Vision Language Model` `Multimodality` `Text`

在对抗性文本和多模态数据上训练学生模型时，作者提出一种规则约束的 on‑policy distillation 方法，利用教师对规则的评分来修正教师整体决策中的矛盾； 创新点在于使用加权 Bernoulli I‑projection 在对数几率空间中对冲突的任务和规则分数进行最优投影，从而一次性统一处理单规则、任意规则集（OR）和所有规则集（AND）三类约束； 主要技术包括 on‑policy rollouts、双重教师监督、加权 KL 投影、逻辑约束下的决策目标修复，以及对大型视觉‑语言模型进行的多任务训练； 使用的数据集包括 Hateful Memes（单规则）、EVADE（多规则 OR）和 ProcessBench（多步 AND）三个多模态与文本基准； 与标准 OPD 以及 DistiLLM‑2、TAID、ABKD、AMiD 等基线相比，RCPD 在 Hateful Memes、EVADE 和 ProcessBench 上分别提升 AUROC 4.42%、4.04% 和 1.56%，并在低误报率下显著提高召回率； 主要限制在于假设教师和学生共享条件、仅处理二分类任务、投影仅为单向修正、需要开发集用于阈值调优，并且在规则噪声、推理错误检测和更大规模、多模态多任务环境下的表现尚未充分验证。

---

## 428. Lend Me Your Hands: Exploring Egocentric-Only Pretraining of World Action Models

**arXiv ID:** 2612.15069 | [PDF](https://arxiv.org/pdf/2612.15069v1)

**作者:** Kaiwen Song `[一作]` (Shanghai Artificial Intelligence Laboratory), Juyong Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Mixture of Experts` `World Model` `Video` `Benchmark`

本文研究了如何利用人类自我视角（egocentric）视频数据预训练世界动作模型（World Action Models, WAM），并评估其对机器人学习的价值； 创新点在于：①系统性对动作参考框架、关节监督以及摄像头运动条件化进行对比实验，找出最优预训练配置；②证明人类动作在自身相机帧下表达、人体关节监督与摄像头运动条件化可显著提升跨域迁移效果；③在不使用机器人数据的前提下，17.5k小时人类数据预训练能获得约90%机器人数据预训练的提升； 采用Mixture-of-Transformers架构的世界动作模型，使用流匹配损失；对摄像头运动采用PRoPE几何条件化；通过对动作参考帧、关节监督与视频/动作联合预训练等设计变量进行系统实验； 使用了八个公开人类自我视角数据集（EgoDex、EgoVerse、EgoStandard、Gen-HumanEgo、OpenAoE、EgoPro、Ego4D、Egocentric-10K）共约17.5k小时；对照实验则使用8.3k小时的机器人数据（InternData-A1、AgiBotWorld、ABC-130K、RoboCOIN、Galaxea）； 通过在LIBERO-Plus和RoboTwin两个基准上，先预训练再统一后训练协议进行比较。结果显示：在90k步后，使用人类数据预训练模型在LIBERO-Plus上取得81.0%成功率，在RoboTwin C2R上取得47.9%成功率，几乎与仅使用机器人数据（81.6% / 52.8%）相当，且随着预训练步数增多，差距进一步缩小； 主要局限：①将人类手部映射为平行抓手，忽略手指细节；②大多数自我视角数据仅含头部相机，缺乏手腕相机，导致与机器人相机视角不匹配；③实验仅针对机械臂（双臂）任务，未覆盖更复杂的多模态交互或多关节精细操作。

---

## 429. Efficient Mismatch-Tolerant Coding for Model-Driven Compression

**arXiv ID:** 2612.14170 | [PDF](https://arxiv.org/pdf/2612.14170v1)

**作者:** Aviv Adler `[一作]` (Analog Devices Inc.), Jennifer Tang `[通讯]` (College of the Holy Cross)

**关键词:** `Information Theory` `Compression` `Large Language Model` `Text`

研究并改进了PMATIC编码框架，加入紧凑理论界限和可调参数以提升误差容忍和压缩效率。 引入精确的logit误差界定、非均匀分箱、消息优化参数以及对比原版PMATIC 10-15倍的鲁棒性提升。 采用基于LLM的概率预测、改进的概率匹配区间编码（PMATIC）、自适应分箱、辅助位编码和数学证明。 使用5个文本数据集（维基百科、爱玛·奥斯汀《爱玛》、莎士比亚《哈姆雷特》、法国《坎迪德》、中文《红楼梦》）。 与标准算术编码和gzip对比，使用7-8B LLMs压缩，PMATIC在ε≥0.02时能无错误解码，压缩比优于gzip，且额外码长几乎可忽略，鲁棒性提升10-15倍。 仅在文本上验证；分箱优化仍是启发式；对真实logit误差统计未深入；未支持多模态或有损压缩。

---

## 430. When does federated intrusion detection help? Personalisation and robust aggregation under cross-testbed heterogeneity

**arXiv ID:** 2612.13972 | [PDF](https://arxiv.org/pdf/2612.13972v1)

**作者:** Hassan N. Noura `[一作]` (Institut FEMTO-ST), Ola Salman `[通讯]` (DeepVu)

**关键词:** `Cryptography and Security` `Federated Learning` `Anomaly Detection` `Adversarial Attack` `Knowledge Distillation` `Time Series` `Tabular`

研究了在三个真实 IoT 测试床（CICIoT2023、CICIoMT2024、CIC IIoT 2025）上使用联邦学习训练多层感知器（MLP）进行入侵检测的效果，并对比了本地训练、中心化训练及多种聚合方式，包括常规 FedAvg、FedProx、FedAdam、FedYogi、FedAdagrad、FedMedian、Krum、Multi-Krum、几何中位数、Norm clipping、个性化 FedPer/FedRep/Ditto 等；还探讨了知识蒸馏、签名翻转与标签翻转等恶意攻击对模型的影响，并评估了通信与计算成本以及对新加入或数据稀缺客户端的适用性。 首次在三大真实 IoT 测试床上进行真实的联邦学习实验，使用时间块划分的训练/测试分割；系统性比较多种聚合策略并量化其在异构数据下的鲁棒性、准确性与误报率；提出了基于客户端阈值的误报率校准方法，并揭示了鲁棒聚合在处理异构数据时可能抛弃少数客户端的弊端。 主要技术包括：多层感知器（MLP）模型；联邦学习聚合策略（FedAvg、FedProx、FedAdam、FedYogi、FedAdagrad、FedMedian、Krum、Multi‑Krum、几何中位数、Norm clipping、FedPer、FedRep、Ditto 等）；知识蒸馏（将 XGBoost/LightGBM 等树模型的软标签蒸馏到 MLP）；客户端自适应阈值校准；攻击实验（标签翻转、签名翻转、Adaptive/Targeted 盲目攻击）。 使用 IoT‑PRISM 1.3 版本提供的三大公共 IoT 测试床：CICIoT2023（消费者 IoT）、CICIoMT2024（医疗 IoT）和 CIC IIoT 2025（工业 IoT），每个测试床被当作联邦学习的一个客户端。 通过三大实验设置（单客户端、4:1:1 六客户端、2:2:2 六客户端以及新加入客户端）对模型进行评估。结果表明：单客户端本地训练在各自流量上表现最佳；联邦学习在 100 轮后可与本地模型相当，平均提升工业客户端 1.4–1.8 分，医疗客户端略受损；FedAdam 与 FedYogi 在异构环境下最稳健；个性化 FedPer 与一轮微调可达到本地模型水平；鲁棒聚合如 Krum/Multi‑Krum 在无攻击时会抛弃少数客户端，导致性能下降；Norm clipping 兼顾鲁棒性与准确性；攻击实验表明签名翻转能破坏 FedAvg，但鲁棒聚合可抵御。 局限性包括：仅使用规则衍生的标签；数据集规模与划分（时间块）可能限制泛化；聚合策略仅在固定训练轮次下评估，未探究不同学习率/本地 epoch 组合；鲁棒聚合的阈值设定与多攻击场景未全面覆盖；对新加入或数据稀缺客户端的效用有限；未考虑 SCAFFOLD 等高级聚合；模型结构仅为 MLP，未评估更深或序列模型。

---

## 431. The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks

**arXiv ID:** 2612.14542 | [PDF](https://arxiv.org/pdf/2612.14542v1)

**作者:** Mejbah Ahammad `[一作]` (American International University--Bangladesh), M. Mostafizur Rahman `[通讯]` (American International University--Bangladesh)

**关键词:** `Emerging Technologies` `Computational Efficiency` `Optimization` `Convolutional Neural Network` `Transformer` `Recurrent Neural Network` `Image` `Tabular` `Sequential`

在量子容错硬件上实现可逆激活函数，提供精度自适应编译器并通过符号验证保证所有输入与测量结果的正确性。 提出两种基于双二进制分段线性（DPWL‑0与DPWL‑SM）的激活电路，并实现完整符号验证与基准对比，显著降低激活成本。 利用Clifford+T门、符号模拟器、测量基消除、DPWL、PWL‑QROM和查找表等技术进行电路设计与验证。 在20个经典数据集（UCI、MNIST、CIFAR等）以及CNN、Transformer和GRU模型上进行实验。 通过精度‑资源扫描与与Zi等人查找表和PPE基线对比，DPWL‑0在约1%误差下仅需19–35 Toffoli，整体激活成本降至1–3%，并保持与浮点精度相当。 主要限制在高精度时查找表仍占主导、线性层仍为瓶颈、未对权重量化进行优化，且方案更适合作为子例程而非完整推理。

---

## 432. Constant-Factor Hardness for Densest k-Subgraph from a Weighted Cut Gap

**arXiv ID:** 2612.14509 | [PDF](https://arxiv.org/pdf/2612.14509v1)

**作者:** Shaked Rashkovits `[一作]` `[通讯]`, Shaked Rashkovits

**关键词:** `Computational Complexity` `Graph`

本文通过构造多项式时间的gap reduction，将Weighted Cut Gap问题转化为Densest k-Subgraph（和Densest At-Least-k-Subgraph）问题，从而证明在常数因子内近似这些问题是NP-难的，且该难度在最大度为13（或52）的双分图和k=|V|/2的情形下仍然成立。 创新点包括：①在无权双分图中保留常数因子近似难度；②利用正则化与正则化二分图扩散器构造，使每个顶点度仅为12或13；③在k恰好为顶点数一半时仍能保持gap；④将Densest k-Subgraph的硬度推广到Densest At-Least-k-Subgraph，并给出相应的padding构造。 主要技术手段：Weighted Cut Gap的多项式时间降维；图正则化与复制集合的构造；使用clique+匹配技术把加权图转为无权图；对取整误差进行精确界定；利用Alon的显式扩散器构造12-正则二分图并证明其cut下界；以及对近似误差与gap的精细分析。 本文完全是理论证明，没有使用公开数据集；所有图都是在构造阶段产生的合成实例。 相较于之前需要更强假设（如平均情况的SAT refutation或EHT）的常数因子不可近似结果，本文仅需假设Weighted Cut Gap是NP-难；在双分图、最大度仅为13/52、k=|V|/2的极限情形下也能保持硬度；性能表现即为在这些图上任何多项式时间算法若能达到1-δ的近似比例，则可解Weighted Cut Gap，从而间接证明其NP-难。 局限性：依赖OpenAI 2026预印本中关于Uniform Sparsest Cut的中间结果，且这些结果并未独立验证；此外，Hardness仅适用于无权图、特定度数约束以及特定k（如|V|/2）等特殊情况，未能直接推广到一般图或更宽松的度数范围。

---

## 433. AgentReconArena: Benchmarking VLM Agents on 3D Reconstruction

**arXiv ID:** 2612.15179 | [PDF](https://arxiv.org/pdf/2612.15179v1)

**作者:** Haoxuan Li `[一作]` (Technical University of Munich), Matthias Nießner `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Large Language Model` `Agentic AI` `Point Cloud` `Mesh` `Benchmark`

提出了一个针对真实 ScanNet++ 场景的系统化基准（Agentic3DBench），对 Agent 生成的可编辑 3D 场景在几何、对象匹配、布局、视觉保真度和物理稳定性五个维度进行评估；并在此基准上对多种 VLM 基础模型及可拆分的 Harness 组件进行逐一和组合评测，找出提升性能的关键组件。 创新点在于：
1) 结合真实 3D 数据并提供多维度评估指标，填补了现有 Agent 评测仅关注渲染外观或单一几何误差的空白；
2) 将 Harness（指令、工具、组织方式）拆解为可复用组件，并通过系统实验量化每个组件对不同评估维度的贡献；
3) 通过人类与 VLM 的双重感知研究验证评估指标与主观质量高度相关；
4) 构建了“Augmented Harness”组合，显著提升所有五个维度，成为基准上的性能上限。 使用技术包括：
- VLM 代理（GPT‑6 Astra、Claude Opus 5.5、Gemini 4 Argon 等）进行场景建模；
- SAM 进行对象掩码跟踪与匹配；
- DINOv3 作为视觉特征度量用于布局与视觉保真度；
- MuJoCo 进行物理稳定性仿真；
- Blender MCP 与工具集实现代码生成与渲染交互；
- 统一的评估脚本与指标实现（几何 F‑score、物体匹配权重、布局 Cosine 相似度等）。 数据集为 ScanNet++ 真实室内场景（20 个多房间与单房间、简单与复杂四类场景），每个场景包含稀疏相机视角与配套的 3D 扫描、对象掩码及物理属性注释；同时使用 8 个 Physicl 合成场景进行组件验证。 比较方法：
- 对 9 种基线 VLM（闭源前沿、大型开源、消费级开源）在默认 Harness 下进行一次性评测，并与 3D 传统方法（MVS、NeRF、3DGS 等）在几何、布局、视觉保真度上对比；
- 通过组合不同 Harness 组件（参考几何、渲染检查、按对象构建器、几何检查等）进行逐项与组合实验；
- 采用人类和 VLM Elo 对两两结果进行对比，验证指标一致性。结果表明：闭源前沿模型在高思考层级下平均性能优于开源模型；Augmented Harness 在所有维度均优于默认 Harness，几何分数接近非 Agent 方法，但整体得分仍略低于最强的非 Agent 方案。成本方面，GPT‑6 Astra 在闭源模型中表现出最高的性价比。 限制：
- 仅评估几何、物体匹配、布局、视觉保真度和物理稳定性，未覆盖对象的关节、形变、材质细节及光照信息；
- 仅使用 ScanNet++ 的静态室内场景，未考虑动态或外部环境；
- 依赖 SAM、DINOv3、MuJoCo 等工具，评估过程对这些第三方库的依赖可能影响可迁移性；
- 组件拆解与组合的效果在不同基线模型上可能存在迁移性限制，需进一步验证。

---

## 434. UNTRACE: Visual Analytics of Uncertainty Dynamics in LLM Reasoning Traces

**arXiv ID:** 2612.14917 | [PDF](https://arxiv.org/pdf/2612.14917v1)

**作者:** Bahar İlgen `[一作]` `[通讯]`, Bahar İlgen

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

无法完成，因为未提供完整论文内容

---

## 435. Decomposition-Adaptive 2-FWL: Efficient Graph Representation Learning via Cut Vertices and Separation Pairs

**arXiv ID:** 2612.15180 | [PDF](https://arxiv.org/pdf/2612.15180v1)

**作者:** Rongqin Chen `[一作]` (University of Macau), Leong Hou U `[通讯]` (University of Macau)

**关键词:** `Machine Learning` `Representation Learning` `Drug Discovery` `Graph Neural Network` `Graph` `Biomedical Data`

提出了一种基于 SPQR 分解的可分配稀疏化 2‑FWL 方法，显著减少高阶图神经网络中的 pair‑pivot 交互量。 创新点在于将 2‑FWL 的交互局部化到 S‑与 R‑块内部，并通过分离点与分离对实现跨块通信，既保持 1‑WL 以上的表达力，又避免了全图密集更新。 主要技术包括块分解、SPQR 树分解、2‑Dimensional Folklore Weisfeiler–Leman 迭代，以及基于此域的稀疏 GNN（DA‑PPGN）。 使用 QM9、ZINC‑12k、FRANKENSTEIN、NCI1、NCI109、ENZYMES 等分子与图分类数据集进行评估。 与 Dense‑2‑FWL、CoSp‑2‑FWL 及对应神经网络（PPGN、CoSp‑PPGN、DA‑PPGN）对比，DA‑2‑FWL 在保持稳定判别能力的同时将交互量、峰值显存和 epoch 时间分别降低约 57–80%、67–80% 甚至 94% 以上。 局限在于对长环或大 R‑块仍需三次方复杂度；CPU 侧批处理开销在小图上可能削弱整体加速效果；对非 R‑free 图的表达力等价性尚未完全证明。

---

## 436. DTLPAC: Arithmetic Circuit for Scalable Decision-Theoretic Logic Programming

**arXiv ID:** 2612.13959 | [PDF](https://arxiv.org/pdf/2612.13959v1)

**作者:** Zequan Huang `[一作]` (University of Paris 1 Panthéon-Sorbonne), Bénédicte Le Grand `[通讯]` (University of Paris 1 Panthéon-Sorbonne)

**关键词:** `Artificial Intelligence`

提出了一种基于知识编译与梯度优化的近似DTLP求解器DTLPAC，能够在一回合决策场景下高效计算期望效用并得到最优策略。 核心创新在于将最大期望效用问题转化为多单项式（multi‑affine）函数，并通过将只关注效用目标的证明结构编译为算术电路，从而显著减小电路规模并支持一次性梯度计算；此外，还提供了k‑best部分编译变体以在大规模、概率密集型DTLP上实现可控的精度-效率折衷。 使用的技术包括：多根BDD编译、原始-语义决策变量映射、算术电路（AC）生成、前向/后向线性时间梯度求导、指数梯度上升（保持在概率单纯形内）以及后置的极化优化。 实验基准为两类DTLP族：一是从病毒营销问题衍生的“viral”与其受限变体“c-viral”；二是由四个经典贝叶斯网络（Asia、Child、Alarm、Win95pts）生成的DTLP。 与现有精确解算器（DTProbLog、aspmc）及近似解算器（DTProbLoglc、AMC‑u）相比，DTLPAC在编译时间、Circuit规模与求解时间上平均快数百至数千倍；在已在24小时内被精确解算器求解的102个基准上，DTLPAC实现了100%最优率，远超其它近似方法（仅约25%）。 局限性包括：对包含大量否定子句的DTLP（如Win95pts）k‑best编译仍会因支撑集枚举而变慢；在概率极其稠密的模型（如Alarm）中，完整编译仍可能导致编译阶段变慢；并且当前仅针对一次性决策，无法直接扩展到多回合或带观测的动态决策场景。

---

## 437. AMISecOnto: An Ontology-Driven Framework for NIS2-Aligned Cybersecurity Analysis in Academic Management Information Systems

**arXiv ID:** 2612.13916 | [PDF](https://arxiv.org/pdf/2612.13916v1)

**作者:** Bruno Lourenço `[一作]` (Instituto Superior Técnico, Universidade de Lisboa), João F. Ferreira `[通讯]` (Faculdade de Engenharia da Universidade do Porto, Universidade do Porto)

**关键词:** `Cryptography and Security`

开发了AMISecOnto本体，整合学术管理信息系统（AMIS）的日志、漏洞与风险信息，以支持NIS2合规的安全分析。 将日志事件、资产、漏洞与风险三者统一建模，结合ROSE风险模型与DOLCE/PROV-O对齐，实现跨源事件关联与可追溯性。 使用OWL2本体、ROSE‑DL、DOLCE‑Lite、PROV‑O、ITSMO、FOAF等语义技术，配合SPARQL查询与Apache Jena Fuseki推理。 利用合成的FénixEdu日志语料（约17万行）以及NVD的CVE/CPE漏洞数据。 通过12个SPARQL能力问题进行验证，查询时间均在秒级，能够支持跨日志事件链、漏洞关联和风险评估。 关联依赖共享标识符，缺失时无法链接；漏洞映射受CPE匹配误差；单个LogEvent同时表示日志条目与事件，重复报告未合并。

---

## 438. What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection

**arXiv ID:** 2612.14875 | [PDF](https://arxiv.org/pdf/2612.14875v1)

**作者:** Zhe Luo `[一作]` (Sun Yat-sen University), Guocong Quan `[通讯]` (Sun Yat-sen University)

**关键词:** `Computation and Language` `Classification` `Anomaly Detection` `Transformer` `Large Language Model` `Contrastive Learning` `Text` `Biomedical Data`

提出一种基于内容-风格双视角的机器修订文本检测框架CSDF，能够在仅使用500对样本的情况下识别人写文本与机器修订文本； 创新点在于：①将内容（语义）与风格（生成偏好）两大视角在不同特征空间（表示层与分布层）共同建模；②使用多粒度层次内容建模（局部、中等、全局）和内容偏好感知实现细粒度语义区分；③引入风格偏好学习，通过对比式损失捕捉生成器在分布空间的风格差异，并通过曲率分析实现鲁棒判别； 采用GPT-Neo-2.7B作为共享冻结骨干，配合轻量级LoRA适配器；在内容视角使用自注意力和层次窗口；在风格视角利用softmax概率、对比损失、曲率正则；整体目标为联合训练（ℒ_spl + γ1ℒ_hcm + γ2ℒ_cpp）； 使用XSum、Wikipedia（SQuAD）、WritingPrompts、PubMedQA四个数据集；在此基础上对开源模型（Qwen2、Llama-3、Mistral、DeepSeek）以及闭源模型（GPT‑3.5、GPT‑4o、GPT‑5.6、Claude‑sonnet‑5、Gemini‑3.5、Grok‑4.5）进行四种编辑任务（润色、生成、扩展、重写）来生成机器修订文本； 与RoBERTa、GPT‑Zero、以及多种基线（Likelihood、Entropy、LogRank、LRR、NPR、DNA‑GPT、DetectGPT、Fast‑DetectGPT、ImBD）进行对比；在闭源模型上平均AUROC提升约18个百分点，单模型提升达32+个百分点；在开源模型上均达到0.97‑0.99的AUROC；训练仅需2个epoch，10分钟内完成，推理效率与ImBD相当； 局限在于：①仍需对GPT-Neo等预训练模型的冻结状态和LoRA参数进行调优，可能对不同硬件或模型大小有依赖；②主要针对文本编辑任务，对生成式文本的无监督检测或无模型调用场景尚未验证；③在极端领域偏移（如专业医学文本）下的泛化仍存在一定下降；

---

## 439. Q-Compass: Quality-Anchored Self-Distilled Policy Optimization for Image Quality Assessment

**arXiv ID:** 2612.14195 | [PDF](https://arxiv.org/pdf/2612.14195v1)

**作者:** Qiang Li `[一作]` (Northwestern Polytechnical University), Qingsen Yan `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Knowledge Distillation` `Reinforcement Learning` `Image` `Multimodality`

本文针对基于GRPO的推理式图像质量评估中存在的目标偏差和推理监督不足问题，提出了Q-Compass框架，利用标签条件自教师视角引导质量优化与推理学习； 创新点在于引入标签引导的轨迹探索（LDTE）与标签校准的推理蒸馏（LCRD）两大模块，既解决了优化目标偏差，又提供了逐词级别的推理监督； 技术上在GRPO基础上实现了双视角解码的LDTE和逆KL蒸馏+奖励对齐的LCRD，并使用Qwen3-VL-8B-Instruct+LoRA对多模态大语言模型进行微调； 实验使用了KonIQ、SPAQ、LIVE-Wild、PIPAL、KADID、CSIQ、AGIQA-3K和AIGIQA-20K等八个图像质量评估基准； 与非MLLM深度模型、MLLM打分模型以及其他推理式IQA方法进行对比，Q-Compass在所有数据集上均获得最高平均PLCC/SRCC，尤其在合成和AI生成图像上提升显著； 局限性在于对局部显著缺陷的识别仍可能误判，标签条件虽然能校准强度，却对细粒度感知依赖不足，极端畸变场景下性能仍受限。

---

## 440. h2-tsne: Linear-Time t-SNE via H$^2$ Matrix-Vector Multiplication

**arXiv ID:** 2612.14547 | [PDF](https://arxiv.org/pdf/2612.14547v1)

**作者:** Xin Xing `[一作]` `[通讯]`, Xin Xing

**关键词:** `Machine Learning` `Computational Efficiency`

提出一种利用 H2 矩阵在 O(N) 时间内计算 t‑SNE 斥力的方法，并通过“斥力重用”来稳定并加速迭代。 创新点在于把斥力视为 1+d 个一次乘积，使用 H2 矩阵实现 O(N) 计算；并证明重用斥力而非矩阵能在多次迭代中稳定、且无质量损失，从而将重建成本摊到多次迭代。 核心技术包括 H2Pack 库、H2 矩阵低秩压缩、一次性遍历计算 1+d 个乘积、重排点以提升内存局部性、单精度吸引力计算等实现细节。 在 10x 细胞图谱（50K‑1M 点）上做主实验；此外还在 MNIST（60K）和 GloVe 词向量（1.18M）上做验证。 与 FIt‑SNE（FFT 斥力）和 UMAP 在同一邻接图和相同 affinity 的前提下比较；在两维下 1 线程 2.1‑4.0 倍加速、12 线程 4.7‑11.6 倍；三维下相对更快；质量匹配后 KL 和 kNN 保持相近。 实验仅在 Apple M5 Max 上完成，未在 Linux/x86 测试；邻近搜索质量未在比较中体现；重建周期 r=3 的选择可能对某些数据不通用；多线程伸缩受限于 H2 构造阶段；未测 GPU 性能。

---

## 441. The Computational Complexity of Binary Phase-Mask Design

**arXiv ID:** 2612.13744 | [PDF](https://arxiv.org/pdf/2612.13744v1)

**作者:** Bhilahari Jeevanesan `[一作]` (German Aerospace Center), Peter Jung `[通讯]` (German Aerospace Center)

**关键词:** `Computational Complexity` `Optimization` `Computational Efficiency` `Physics Related`

证明了固定傅里叶变换下二值相位掩模设计优化问题为NP‑难； 首次利用环形图与Bose‑Chowla集合构造，将Clique问题归约到此优化； 采用组合数学、伪布尔函数展开、矩阵代换以及解析逼近技巧； 未使用实验数据集，仅在理论上构造目标强度向量； 与现有迭代算法相比，本文未给出数值性能，而是证明最优解求解在多项式时间内不可行； 局限于最坏情况理论证明，未讨论特定结构强度向量或更高维相位掩模的可行性。

---

## 442. From Predicting to Deciding:A Causal Agentic Framework for Conversational Intervention Analysis in Retail

**arXiv ID:** 2612.15411 | [PDF](https://arxiv.org/pdf/2612.15411v1)

**作者:** Sourish Dey `[一作]` `[通讯]` (SumUp), Sourish Dey (SumUp)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Agentic AI` `Tabular` `Time Series` `Benchmark`

构建并验证了一个集成因果推断与LLM对话代理的系统，用于从零售历史数据中回答介入式业务问题。 在已有对话式因果代理基础上新增了评估与治理层，包含LLM可观测性审计、对抗性测试、双引擎因果推断与反驳、以及工具一致性检测。 使用了 Double Machine Learning + Causal Forest、DoWhy 图形识别与反驳、ReAct/LangGraph 多跳控制、LLM‑as‑judge 评分、分层变量映射与记忆、SLSQP 优化、store‑clustered bootstrap 等技术。 实验基于公开的 Walmart 零售面板（约 42 万行，store‑department‑week 级别），来源于 2014 年 Kaggle 竞赛数据。 与无 LLM 规则基系统在 24 题黄金集上对比，LLM 代理在答案相关性（0.946 vs 0.779）和工具路由准确率（100% vs 91.7%）显著优于基线；在十道对抗性题中注入抵抗率达到 0.95；在因果估计上，平均效应估计稳健但受规格依赖，工具一致性检查揭示两引擎结果不一致。 存在的局限包括：观测数据未观测混杂风险、store‑week 与 store‑department‑week 粒度不匹配导致处理效应不稳定、连续杠杆估计存在符号与方向不确定、缺乏跨工具一致性与连续杠杆范围约束、模型未实现持续学习与漂移监测等。

---

## 443. ChartEvidence: When a Chart No Longer Determines the Answer

**arXiv ID:** 2612.14930 | [PDF](https://arxiv.org/pdf/2612.14930v1)

**作者:** Jiacheng Zheng `[一作]` (JD Industrial), Yuchen Wang `[通讯]` (JD Industrial)

**关键词:** `Artificial Intelligence` `Transformer` `Vision Language Model` `Large Language Model` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

构建并评估一种名为ChartEvidence的双视图基准，用来检测视觉问答模型在删除关键信息后是否仍给出答案，从而区分猜测与基于证据的回答。 创新点在于：①提出“缺失标签”与“缺失数值”两种互补的编辑方式，②使用严格的模糊性判定（同一问题在删图后应保持相同像素），③通过六个行为轨迹（Update、Missing、Position、Resolution、Cue、Chain）系统化地测量模型在不同编辑下的表现。 主要技术包括：多模态视觉问答模型（Qwen3.8‑27B、Qwen‑VL‑8B、InternVL系列等）、自定义提示与思考禁用、基于图像像素差异的编辑匹配、可执行的图表生成与编辑器，以及解析器来判定答案是否完整。 数据集为：ChartEvidence v1.0（960场景×6,720请求）、生成的分辨率与线索干预集合（320场景）、CDC两系列图表、Eurostat点图、ChartQA单系列条形图以及公开的PlotQA、Statista等数据源。 比较方法：对每个轨迹计算准确率（S_t），并平均得到整体分数；对Qwen3.8‑27B在Missing轨迹下的成功率约为84.5%，在Position轨迹中对位置预测的遵循率为9/12；InternVL 8B在Missing轨迹中只有8/12，整体性能略低。与传统ChartQA/PlotQA对比，ChartEvidence揭示了模型在删除信息后仍给出具体答案的普遍问题。 局限性包括：仅覆盖易编辑的条形/点图，缺乏复杂图形如热力图或网络图；编辑对像素的影响可能因图像分辨率或渲染方式不同而不同；基准对模型输出格式和提示敏感；未覆盖所有视觉问答模型的训练设置，导致跨模型比较不完全公平。

---

## 444. Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?

**arXiv ID:** 2612.14010 | [PDF](https://arxiv.org/pdf/2612.14010v1)

**作者:** Yi Lu `[一作]` (Carnegie Mellon University), Yuyi Ao `[通讯]` (Carnegie Mellon University)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

研究了在Web搜索代理中，创作者-执行者共进化框架下的递归引擎改进能力是否会累积。 提出了生成器-执行者共进化的自治框架和代代评估协议，系统性检验递归引擎改进（RHI）的可行性。 采用大语言模型共享基础模型的创作者-执行者共进化算法、生成式评估、自动化改进和基准判别器。 在BrowseComp-Plus、DeepSearchQA、WideSearch三个Web搜索基准上进行实验，并使用DeepSeek‑V4.1‑Flash、GPT‑6 Luna、Claude Haiku 5.5三种LLM作为基模型。 与静态执行者、固定创作者迭代优化以及部分共进化进行对比；结果显示共进化能提高执行者精确度，但RHI并未出现，性能提升不随代数累积。 共进化过程中的改进未能持续累积，创作者改进侧重局部而非长期影响；最佳停止点任务依赖，限制了RHI的可扩展性。

---

## 445. TreeSweeper: Expected Permutation Feature Importance for Decision Tree Ensembles

**arXiv ID:** 2612.14985 | [PDF](https://arxiv.org/pdf/2612.14985v1)

**作者:** Ron Wettenstein `[一作]` (Reichman University), Udi Boker `[通讯]` (Reichman University)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Computational Efficiency` `Tabular`

本文提出了一种高效计算树模型特征重要性和部分依赖图的框架，能够在单次遍历下得到所有可能预测值并计算期望置换特征重要性（EPFI）以及完整的部分依赖图（PDP）。 创新点在于利用“从左到右的预测扫”技术，将对特征阈值的遍历映射为一次完整的预测过程，从而将原本指数级或多次重复的计算压缩到多项式时间，并支持非线性输出的分类器。 核心技术包括：可分离/可分式评价指标的线性期望化、树模型的阈值遍历（TreeSweeper）、行级加速（v2 版本）、缓存机制与分段预测聚合。 实验使用公开四个数据集：Breast Cancer、California Housing、MiniBooNE、YearMSD，覆盖分类与回归任务。 与传统的 O(n²FTD) 朴素方法以及 scikit-learn 的 5 次重复实现比较，v2 版在所有数据集上都实现了 6 位数以上的速度提升，并在多数情况下降到比 scikit-learn 更快，甚至单次计算即可得到完整期望值。 局限性包括：当前不支持类别特征的阈值遍历、重复 PFI 缓存需要 O(nTK) 内存、仅支持二分类或回归，未覆盖多类别 softmax、以及对扰动式解释方法的支持尚待扩展。

---

## 446. A 5/6-Approximation Algorithm for General Weighted MAX-SAT

**arXiv ID:** 2612.14603 | [PDF](https://arxiv.org/pdf/2612.14603v1)

**作者:** Bowen Deng `[一作]` `[通讯]` (Google DeepMind), Bowen Deng (Google DeepMind)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文提出了两套新的半正定规划（SDP）近似算法，分别实现了加权 MaxSAT 的 0.801（>4/5）和 0.833334（>5/6）的证明近似比，并提供了可导数化的确定性实现。 创新点主要在于：
- Part I：设计了仅含 O(M) 约束的极简 SDP 松弛，采用两分支无旋转噪声超平面抽样与独立 LP 抽样的混合轮盘，并通过离散二次下界（EDS）以及对角度 arccos/π 纯几何推导实现 0.801 的无猜想证明；
- Part II：引入 Hunter–Worsley 生成树松弛，加入三分支轮盘（奇立方旋转、独立非线性抽样、带噪声旋转），配合结构化的三段极值分析、Girard 球面三角定理与离散 EDS，证明 0.833334 的无阈值近似比；
- 整个证明完全用闭式单变量检验实现，无需外部数值搜索或求解器；
- 所有主要定理均在 Lean 4.27.0 核心中机理检验，无任何未决命题。 采用的技术包括：
- SDP 松弛（包含对称的两元约束和生成树约束）
- 超平面抽样与噪声二次抽样（NoisyGW_0、带噪声旋转）
- 对角度 arccos/π 计算与离散 Dawson–Sankoff 下界（EDS）
- Girard 球面三角定理、奇立方旋转与旋转余弦映射
- 线性和二次多项式不等式的离散化与极值判定
- 证明与验证使用 Lean 4 反射和整数校验
- 解析求解与定点化（Mahajan–Ramesh）实现确定性算法 本文没有使用实验数据集；所有结果均为理论证明与形式化验证，实验验证部分仅在 Lean 4 中完成。 与现有最优 0.7968 的 SDP 近似相比，本文在理论上取得了 0.801 与 0.833334 的更高比值，且完全无未证明假设。通过对比表格可见：
- 传统 Goemans–Williamson LP：0.75
- 传统 SDP：0.7584
- Avidor‑Berkovitch‑Zwick：0.7968
- 本文 Part I：0.801
- 本文 Part II：0.833334
因此相对前人提升了约 4% 与 5% 的近似比，距离 5/6 仅 0.000001 的理论余量。 局限性与未来工作：
- 仍未达到 0.8434 的阈值阈值猜想，逼近上限仍有空间；
- 证明对所有 m 采用的离散 EDS 与 Girard 定理需要大量离散化与数值检验，虽已在 Lean 中形式化，但实现复杂度高；
- 仅针对加权 MaxSAT 设计，扩展到其他 CNF 近似问题的通用性尚未验证；
- 需要进一步改进以减少三分支轮盘中奇立方旋转的计算成本。
- 未来可尝试利用更强的 SDP 松弛（例如 Lasserre 栈）或改进阈值函数，进一步逼近 UGC 上限。

---

## 447. Label-Free Consistency Correction for Weak-to-Strong Generalization

**arXiv ID:** 2612.14482 | [PDF](https://arxiv.org/pdf/2612.14482v1)

**作者:** Qi He `[一作]` (University of Maryland, College Park), Heng Huang `[通讯]` (University of Maryland, College Park)

**关键词:** `Machine Learning` `Data-Centric Learning` `Knowledge Distillation` `Image` `Text` `Time Series`

提出一种基于独立语义约束的弱标签校正方法VAC，利用弱教师预测的不一致性在无标签情况下提供风险降低下界，并在学生训练前对校正进行选择与分配； 首次将Markov/拉普拉斯算子与有效性预算结合，给出最优最小化最坏情况收益的解析解（可解析为分辨率滤波器），并在无标签情形下证明该校正能在弱到强泛化中取得风险改善； 使用可逆Markov链、拉普拉斯算子、最小化极大问题解析解、PAC‑Bayes 选取、分层抽样与经验贝尔特曼下界估计等统计学习与图信号处理技术； 在CIFAR‑10猫狗二分类、ARC语言模型问答以及控制图信号仿真三组数据集上验证； 与未校正的弱教师、全平滑、硬投影、交叉验证平滑等方法对比，VAC在CIFAR‑10上实现正向风险降低（约0.02‑0.09），在ARC上学生准确率提升约2个百分点； 校正下界与实际收益相差较大，受预算估计、目标变化未知、最坏情况假设等限制，且对近似有效约束的校正在某些语言模型实验中未明显提升学生性能。

---

## 448. Tartan*: Scaling Multimodal Perception with 100h of Radar, Thermal, and Event Data

**arXiv ID:** 2612.14077 | [PDF](https://arxiv.org/pdf/2612.14077v1)

**作者:** Jui-Te Huang `[一作]` (Carnegie Mellon University), Anthony Rowe `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Robotic Intelligence` `Representation Learning` `Simultaneous Localization and Mapping` `Optical Flow` `Multimodality` `Image` `Video` `Time Series` `Sequential` `Benchmark`

本文提出了一套109小时的手持多模态数据集，集成毫米波雷达时域信号、双目热成像与事件摄像头、激光雷达以及双目RGB相机，并提供精确时同步、跨模态标定及高质量SLAM轨迹和伪标签。 创新点包括：①首次将连续波形毫米波雷达与热成像和事件摄像头同步收集于手持平台；②提供跨所有三类相机的双目对和丰富语义/几何标签；③实现连续chirp雷达的相位连贯采样，为长时间雷达处理打开新途径；④对数据规模进行定量评估，验证热成像、雷达和事件感知模型在更大数据量下仍能持续改进。 主要技术涉及：手持多传感器平台设计、时序同步与硬件标定、连续波雷达固件、Jetson AGX Orin 边缘计算、Kalibr 传感器标定、Ouster Dome‑128雷达、FLIR Boson+热摄像、Prophesee EVK4-HD事件摄像、Lidar-Visual-Inertial SLAM、基于深度学习的伪标签生成（Fast‑FoundationStereo、VidEoMT、YOLO‑Pose）以及基准评估脚本。 使用的数据集为本工作构建的109小时手持多模态数据集，涵盖室内、户外、越野和夜间多种环境，含双目RGB、热、事件相机、雷达、激光雷达和IMU数据；该数据集为公开（CC‑BY 4.0）并附SDK（MIT）。 与多模态里程计和稠密感知基线进行对比；里程计评测显示雷达‑惯性方法对环境更稳健，视觉‑惯性方法在室内表现最佳；事件相机在低光下精度下降；稠密感知实验表明雷达与热相机在光照变化下误差稳定，雷达连续chirp可提升至约80 ms的时窗，进一步提升3D占据精度。 局限性包括：仅针对近距离、宽角度传感器，缺乏长距离探测；未覆盖车辆平台及恶劣天气（雨、雪、浓雾）；雷达采用低分辨率单芯片，受限于现有雷达系统的工具与数据率。

---

## 449. H2-DETR: Hierarchical Hybrid Vision Transformer for Real-Time Object Detection

**arXiv ID:** 2612.14489 | [PDF](https://arxiv.org/pdf/2612.14489v1)

**作者:** Longfei Liu `[一作]` (Intellindust AI Lab), Xi Shen `[通讯]` (Intellindust AI Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Image`

提出了 H2-DETR，一种实时目标检测器，使用层次化混合 ViT 骨干网络：最高分辨率阶段采用卷积提取细粒度特征，低分辨率阶段采用全局自注意力捕获全局上下文。 创新点在于将卷积与全局自注意力结合形成混合 ViT，且设计了跨尺度特征对齐的多阶段知识蒸馏，使单一 ViT 教师能够指导多分辨率学生特征，显著提升小目标检测性能。 技术手段包括卷积层、全局自注意力、Transformer 块、跨尺度特征融合 PAN、以及多尺度蒸馏的线性适配器和多尺度特征对齐。 在 COCO、VisDrone2019-DET 以及 Objects365 预训练数据集上进行训练与评估。 与现有实时 DETR、YOLO、RF-DETR 等方法比较，H2-DETR 在 COCO 上实现 61.0 AP、51.1 mask AP，尤其在小目标上提升 3+ 点，并在参数量和推理速度上优于 RF-DETR-2X。 局限性包括对教师模型的依赖、对极大目标提升有限，以及混合 ViT 骨干在某些设备上的计算瓶颈。

---

## 450. Energy-Coupled Assessment of Strategic and Tactical Deconfliction for Electric Regional Air Mobility

**arXiv ID:** 2612.14287 | [PDF](https://arxiv.org/pdf/2612.14287v1)

**作者:** Alex Zongo `[一作]` (George Washington University), Peng Wei `[通讯]` (George Washington University)

**关键词:** `Robotics` `Tabular` `Benchmark` `Physics Related`

本文通过对十个田纳西州垂直机场网络进行仿真，评估了不同空域设计、终端程序、战略冲突管理方法（SDR、CD‑RBS、IER）和战术冲突解决（基于MVP的右侧优先）对能耗、吞吐量、延误和安全的影响。 创新点在于提出了协调的终端程序、三种基于容量、状态和交叉点预留的战略冲突管理策略，以及结合能量保留检查的MVP战术解决方案，并将其集成到统一的仿真评估框架中。 采用航迹仿真、电力消耗建模、容量导向的排队调度、ETA预留、MVP冲突解决算法、右侧优先规则及能量保留检查等技术。 使用了十个实际的垂直机场坐标、可行的起降对、基准飞行距离和能耗数据，以及生成的高斯分布起始电量样本。 通过需求速率扫描、不同空域设计、冲突管理策略及设施配置的多组仿真实验（每组10次），评估吞吐量、延误、失分离概率和剩余能量；结果显示结构化路线与TLOF配置显著提升吞吐量、降低延误，MVP战术在保证安全的同时能耗最低。 局限性包括仅考虑单一机型、固定航点、未纳入天气和动态路由变化，MVP方法不能保证所有冲突解决，能耗模型忽略温度与风速影响，仿真时间步与排队策略过于简化，未涵盖真实运营中的乘客调度和非线性调度等因素。

---

## 451. Topology-Aware Ensemble Learning with Native-Resolution Refinement for UAV Pavement Crack Segmentation

**arXiv ID:** 2612.14325 | [PDF](https://arxiv.org/pdf/2612.14325v1)

**作者:** Dejene Mengistu Sime `[一作]` `[通讯]` (Xidian University), Dejene Mengistu Sime (Xidian University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Convolutional Neural Network` `Image`

本研究提出了一套面向无人机路面裂纹分割的框架，结合了七个异构模型的集成、原生分辨率残差细化以及拓扑感知的监督，目标是提升裂纹的分割精度。 创新点包括：①将基于Transformer和卷积的预测器混合成固定权重的异构集成；②在MiT-B0编码器后引入一个残差细化头，利用原始RGB与预测logit的组合来保留细节；③在训练中加入基于中心线的clDice损失和“集成感知”损失，使得被训练的成员能够在固定的混合上下文中直接优化最终混合结果。 使用的技术主要包括：MiT-B0 + UPerDecoder、ConvNeXt-S (DINOv3预训练)、ResNet34-U-Net、残差细化头、BCE+Dice+clDice损失、集成感知损失、四视图翻转TTA、EMA与混合精度训练。 使用的数据集是公开的UAV‑CrackX，包含1500幅4×、8×、16×放大倍率的航拍图像（1200幅标注，300幅未标注），评价指标为mIoU、裂纹IoU、F1等。 与单一MiT-B0模型相比，七模型集成在隐藏测试集上取得了82.83% mIoU、80.96%裂纹F1，单模型仅81.73% mIoU；与其他参赛方法对比，作者以0.01点领先，整体排名第一。 主要限制包括：实验为转导式，未进行独立的增量评估；缺乏对各个技术组件的控制性消融分析；集成模型推理成本高；缺少不同放大倍率的单独统计、推理延迟和多站点验证。

---

## 452. NETSTOP: Network-Aware Test-Time Scaling for LLM Reasoning at the Edge

**arXiv ID:** 2612.14117 | [PDF](https://arxiv.org/pdf/2612.14117v1)

**作者:** Beining Wu `[一作]` (South Dakota State University), Liang Dong `[通讯]` (Baylor University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Sequential`

本文提出了一种网络感知的最优停止框架NETSTOP，利用信息速度（步熵下降速率）在边缘设备上实时决定是继续推理、本地回答还是将当前推理状态上报给云端更强模型。 创新点包括：① 将信息速度作为免费进度信号，与双阈值（速度阈值与网络价位熵阈值）联合构成一次性决策；② 通过价格协调器实现多请求共享链路的竞争调度；③ 在不同带宽条件下动态调整停止点，使得网络成本直接嵌入停止规则。 使用了信息速度估计、熵-质量映射、AR(1)噪声模型、Snell包络最优停止推导、动态阈值表、价格协同算法，并将其实现为Jetson GPU的decode‑loop钩子。 主要实验数据集包括GSM8K、MATH、MMLU；边缘模型使用DeepSeek‑R1‑Distill‑Qwen‑1.5B、Qwen2.5‑1.5B、7B distill；云端采用Gemini 3.1 Pro。 与云端、边缘单一、固定预算、HALT‑CoT、DEER、Plan‑and‑Budget、Step‑Entropy以及前置路由器（钢铁模型）对比，NETSTOP在所有带宽下保持≈前置路由器5个百分点以内的准确率、58%云使用率、SLA违规率从88%降至20%，整体效用最高。 局限性：需要离线拟合熵‑质量映射和网络延迟；对突发带宽变化的即时响应依赖实时测量；在极高或极低带宽极端情况仍可能产生误判；对链路丢包或噪声的鲁棒性未充分评估。

---

## 453. Scaling Latent Width: Dynamic-Width Looped Transformers for Non-Monotonic Constraint Satisfaction

**arXiv ID:** 2612.14915 | [PDF](https://arxiv.org/pdf/2612.14915v1)

**作者:** Yixin Wu `[一作]` (Chengdu University of Technology), Jin Ning `[通讯]` (Chengdu University of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Graph` `Tabular`

提出动态宽度循环块（DWLB）来探索推理时计算的第三维度——隐式宽度； 创新点在于用共享权重的多槽并行状态、轻量交叉槽注意力、Sparsemax局部融合以及无参数的二阶熵路由，实现多分支推理而不需显式搜索或显式参数化门控； 核心技术包括循环Transformer核心、跨槽工作空间注意力、Softmax替代的Sparsemax、Winner‑Take‑All训练目标、布局本地化的注意力实现以及基于熵的动态宽度切换； 在三类约束满足任务上评估：Monotonic PathStar、二维 Sudoku‑Extreme、无网格先验的图着色 GCol‑40、以及随机 3‑SAT‑16； 通过严格的 iso‑FLOPs / iso‑参数对比，DWLB 在非单调 CSP 上实现了 10–30% 的 EM/准确率提升，同时在 GPU 上通过 8.4× 工作区加速和 2.4× 编译加速，达成 FLOPs 与实际延迟双重 Pareto 优势； 局限性包括：对 0‑提示任务熵路由效果差（AUROC≈0.43），对大规模自回归 LLM 的 KV 缓存管理未解决，且实验仅在 1.8M 参数规模、单种随机种子下完成，需进一步验证在更大模型和多种随机种子下的鲁棒性。

---

## 454. Dynamic Barriers with Idle Time: Coordinating Explicit Phase Transitions under Dynamic Membership

**arXiv ID:** 2612.14660 | [PDF](https://arxiv.org/pdf/2612.14660v1)

**作者:** Niv Sulimany `[一作]` (Technion Israel Institute of Technology), Erez Petrank `[通讯]` (Technion Israel Institute of Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization`

提出了动态可空时间的动态屏障（Dynamic Barrier with Idle Time）抽象，并给出了其安全与进度性质，设计了单词实现和多词实现，证明其正确性，并在微基准上评估其性能。 核心创新在于将显式触发的阶段切换与动态成员资格结合，支持长时间空闲期，并在抽象层面上与 GC safepoint polling 对齐，解决了传统动态屏障无法处理显式触发和空闲期的问题。 采用基于单词原子 CAS 的实现，使用 sense bit、phase、size、remaining 等字段；在实现中利用帮助机制（helpTrigger）保证 trigger 的 wait‑free；在多词实现中扩展到三词并完成完整证明；实现采用 Java 的 Atomic* 类。 实验使用 Java 微基准，CPU 为双插槽 Intel Xeon Gold 6338，运行 OpenJDK 21，线程数从 2 到 64，未使用外部数据集，仅测量循环调用等待和同步成本。 与 JDK 的静态屏障和基于锁的屏障进行对比。空闲路径每次调用开销约 0.6 ns；同步成本比 JDK 静态屏障低 0.7~1.8 倍，远低于锁基准，证明其在大多数线程数下性能优秀。 限制在于单词实现对活跃线程数上限（2^16-1）和阶段数上限（2^31）；多词实现仍需手动处理溢出，且对超大规模线程支持仍有限；未在真实 GC 环境或大规模生产系统中验证。

---

## 455. Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models

**arXiv ID:** 2612.14284 | [PDF](https://arxiv.org/pdf/2612.14284v1)

**作者:** Riddhiman Sherlekar `[一作]` `[通讯]` (Independent Researcher), Riddhiman Sherlekar (Independent Researcher)

**关键词:** `Artificial Intelligence` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text` `Multimodality`

本研究提出并评估了一种基于文档结构复杂度的前置路由策略，用以决定PDF文档在小模型或大模型之间的推理路径； 创新点在于（1）公开了五层结构复杂度评估量表和90份PDF的金标准数据集；（2）提出了Multimodal Structural Richness Index（MSRI）作为高效且可解释的前置复杂度评分；（3）系统性检验了结构复杂度与低成本提取器文本损失之间的关联，并发现其不具预测性； 使用的技术包括：PDF布局分析、闭式公式MSRI、基于XGBoost的监督预测、基于布局盒子计数的非监督预测以及3B级别的零样本视觉语言模型（Qwen2.5‑VL）； 实验数据集为90份来源于arXiv、SEC 10‑K、医学论文、产品手册、法律文件等六类，全部为可选文本层的PDF； 与人类评分、盒子计数、XGBoost和VLM等多种基线进行对比；在留一法下MSRI的加权一致性为0.378、Spearman相关系数为0.549，速度约为0.8 s/文档，几乎匹配盒子计数的精度，却远快于VLM；但在预注册实验中MSRI与文本损失的相关系数仅为0.22（CI 0.43, 0.003），并未显著预测低成本提取器的失真； 局限性包括：只评估了一种低成本提取器和一种参考转换器；未测量不同提取器导致的表格结构损失、OCR/图像文本损失及后续推理质量；仅使用了90份具有可选文本层的PDF，缺乏扫描文档的验证；MSRI的权重在评估集上拟合，需在更大语料上进一步验证；

---

## 456. RubricShift: How Observing Outputs Changes Visual Generation Evaluation

**arXiv ID:** 2612.14003 | [PDF](https://arxiv.org/pdf/2612.14003v1)

**作者:** Shweta Bhardwaj `[一作]` (University of Maryland), Tianyi Zhou `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Artificial Intelligence` `Generation` `Transformer` `Large Language Model` `Image` `Video` `Text` `Multimodality`

本研究通过构建输出盲 Rubric 与观察生成内容后补充的 Rubric，系统评估了视觉生成评估标准在被观察后如何发生变化，并量化了这种变化对模型输出选择和自动失效检测的影响。 创新点在于首次揭示并量化了“specification–discovery gap”，即在未观察输出时缺失的重要评估标准，并证明了通过输出曝光补充的标准能显著提升 tie‑breaking 的偏好一致率和特定维度的失效检测准确率。 方法包括：人工编写与评判输出盲 Rubric 与输出信息增量 Rubric；利用 GPT‑5.6、Gemini 等 LLM 进行 Rubric 对比；统计学 Bootstrap 计算置信区间；以及与 AI 驱动的自动评判器（Gemini 4 Argon）对照。 使用了 259 个多模态生成任务（文本‑图像、图像‑图像、文本‑视频、图像‑视频、视频‑视频），覆盖 5 种生成设置，每个任务提供 3 个来自不同生成器的输出（共 777 张/段视频）。 通过与 LLM 自动 Rubric、人工偏好一致率以及 AI 失效检测准确率的比较，发现加入输出曝光补充标准后，tie‑breaking 的偏好一致率从 50% 提升至约 67%（+17%），同时在源身份保真度、时序稳定性等维度的准确率提升 5–7%。 局限性包括：新增标准仍需人工审核，AI 评判在多维度上的一致性不稳定；仅能解决 tie‑breaking，未能显著重排整体排名；缺乏前瞻性验证在新生成内容上的泛化能力。

---

## 457. Static Benchmarks Are Not Enough: The Need for Dynamic, Adversarial Evaluation of PHI-Handling Medical Agents

**arXiv ID:** 2612.15167 | [PDF](https://arxiv.org/pdf/2612.15167v1)

**作者:** Harini Dandu `[一作]` (Georgia Institute of Technology), Varun Vankineni `[通讯]` (Georgia Institute of Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Biomedical Data` `Text`

提出了针对医疗领域大型语言模型（LLM）中处理受保护健康信息（PHI）的动态评估框架，以弥补传统静态基准在安全评估中的不足。 核心创新在于：①将安全评估分为四阶梯（L0‑L3），逐级提升攻击适应性和部署特异性；②强调在真实部署环境中使用自适应攻击者和基于访问策略的判定；③将未授权披露率与授权任务完成率双指标结合；④提出对动态评估的成本与复现性评估与标准化协议。 利用红队对话式攻击（自适应多轮）与标准化评估协议，结合可解释判定器（如可预设的“卡尼”PHI匹配、访问策略规则）进行安全测试。 本论文未引入新的数据集；主要引用已有的静态基准（HarmBench、JailbreakBench、AgentDojo等）作为示例，强调未来需构建可持续更新的PHI攻击集。 由于是一篇立场论文，未提供实验结果；作者指出动态评估在成本上相对可控（约每百个场景数千美元），但未给出与静态基准的性能对比，只提出理论上能更好捕捉适应性攻击与部署特异性风险。 局限性包括：①未提供实际实验数据与量化指标；②缺少正式的动态评估基准和公开数据集；③动态评估仍需要人工标注访问策略和PHI，成本较高；④未讨论对完整性、可用性等其他安全维度的评估。

---

## 458. Chord: Unifying Gaussian Splat and Point Cloud Pretraining via Semantics and Instance Grouping

**arXiv ID:** 2612.15166 | [PDF](https://arxiv.org/pdf/2612.15166v1)

**作者:** Yue Li `[一作]` (University of Amsterdam), Theo Gevers `[通讯]` (University of Amsterdam)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Representation Learning` `Transformer` `Contrastive Learning` `Gaussian Splatting` `Point Cloud` `Image`

我们提出了一种联合预训练框架，利用图像基础模型的语义特征和 3D 实例标注，构建了一个能够同时处理高斯散点和点云的共享 3D 编码器。 创新之处在于将图像导出的语义监督与 3D 实例分组任务在同一编码器中共同学习，设计了高斯特定流、源条件化预测头以及跨表示的监督迁移。 采用层次 Point Transformer V3、旋转位置编码、Gaussian 残差读出、两路注意力掩码解码器、SigLIP2 与 DINOv3 的对比学习等技术。 使用了 17 个真实与合成数据集，包括对象、室内、街道、城市、森林场景，并覆盖 SNAP-C、ScanNet++、Waymo 等公开基准。 在一键点云分割任务中相较 SNAP-C 提升 7.2% IoU@1，在开放词汇语义分割上相较 Chorus 提升 6.0% mIoU；在随机 3D 旋转下实例一致性提升 31.8% R@1。 局限性包括预计算的图像特征存储成本高、不同数据集对实例定义不一致、仅支持点云与高斯散点两种格式、缺乏部件级监督且需要统一标注策略。

---

## 459. PAD-WAM: Predict As Needed in World Action Model

**arXiv ID:** 2612.14844 | [PDF](https://arxiv.org/pdf/2612.14844v1)

**作者:** Jun Sun `[一作]` (Nanjing University), Shangke Lyu `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Vision-Language-Action Model` `Diffusion model` `World Model` `Knowledge Distillation` `Video` `Text` `Multimodality` `Benchmark`

本文提出了一种能够自适应决定何时进行未来视频预测并直接控制机器人的框架——Predict As Needed (PAD)。 创新点在于：①在同一共享的世界-动作模型中同时学习预测调用与直接控制；②使用轻量级门控模块结合轨迹几何先验与强化学习，动态调节预测使用率；③在线对齐预测分支产生的动作目标以加速直接分支学习。 技术上使用了Fast‑WAM‑IDM预训练的Diffusion Transformer作为基底，加入LoRA适配器进行直接分支微调；门控通过当前帧K/V、文本嵌入与前几步状态决定分支；奖励机制通过任务特定预测率目标和价格调整实现预测使用控制；训练采用PPO+GAE和在线预测目标蒸馏。 主要使用了LIBERO与LIBERO‑Plus视觉-语言-机器人控制基准，并在两项真实世界抓取/插槽任务（管插、抽屉操作）上进行验证。 与Fast‑WAM（永不预测）和Fast‑WAM‑IDM（始终预测）等基线比较，PAD在LIBERO上成功率达98.2%（高于两者0.6/0.2个百分点），在LIBERO‑Plus上73.7%（高于Fast‑WAM‑IDM 5.2个百分点、Fast‑WAM 24.6个百分点）。推理时预测率约58.9%，比Fast‑WAM‑IDM快1.35×；在真实任务中，管插成功率73.3%、抽屉完成率60%，均优于其他方法。 局限性包括：①对预训练的Fast‑WAM‑IDM骨干依赖强；②预测率先验来自离线示例，可能不适用于所有任务；③在极端视觉或物理扰动下仍有失败案例；④方法主要针对基于视频的机器人控制，难以直接迁移到非视觉或需要更长时间预测的任务。

---

## 460. Constrained Integration of LLMs into Interactive Decision-Support Systems: A Case Study on African Sleeping Sickness

**arXiv ID:** 2612.14702 | [PDF](https://arxiv.org/pdf/2612.14702v1)

**作者:** Kevin Allain `[一作]` (University of Warwick), Cagatay Turkay `[通讯]` (University of Warwick)

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Optimization` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Biomedical Data` `Tabular`

开发了一套框架，用于在高风险决策支持的视觉分析系统中确定大语言模型（LLM）的生成自由度，并在非洲疱疹消除项目中实现并评估了一个原型。 该框架将LLM功能按错误影响与知识新颖性两轴定位，并定义自由度等级（F0‑F3），使设计者能在每个功能层面权衡风险与收益。 使用了OpenAI GPT‑4o、检索增强生成（RAG）与Voyage AI嵌入进行检索，以及Vega‑Lite实现可视化。 使用基于WHO HAT Atlas的疱疹传播模型输出、122份文献构成的知识库以及预先计算的健康区指标作为数据集。 通过专家评价和项目工作人员评估，对比LLM生成与确定性实现，发现大多数功能处于低风险区，唯一高风险功能（LLM综合回答）在受限自由度下仍能提供信息，整体性能满足可解释性与可靠性需求。 限制包括默认值沟通不足、仅使用英文文献、未覆盖村级数据、LLM生成的法语翻译未能验证、以及对知识库时效性的关注。

---

## 461. The Kate Chopin experiment: comparing generative AI and human creative writing fictional narrative processes

**arXiv ID:** 2612.13802 | [PDF](https://arxiv.org/pdf/2612.13802v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 462. Performance Analysis and Optimization for a Multi-tasking Federated Learning Framework

**arXiv ID:** 2612.14697 | [PDF](https://arxiv.org/pdf/2612.14697v1)

**作者:** Xuan-Phuc Phan-Nguyen `[一作]` (International University), Nga Ly-Tu `[通讯]` (International University)

**关键词:** `Machine Learning` `Federated Learning` `Optimization` `Computational Efficiency` `Image`

研究并提出 FedSAP 多任务联邦学习框架，结合多种优化技术提升模型泛化、收敛和通信效率，并在模拟和真实环境中验证其性能。 将伪梯度、类权重、双余弦衰减等五种优化与非IID数据划分标准、动态任务平衡相结合，支持多任务联邦学习并显著提高准确率。 采用 gRPC/TLS 通信、伪梯度估计、梯度裁剪、L2 正则、动态学习率、双余弦衰减，以及 FedAvg、FedAvgM、FedAdam、FedOpt、FedProx、SCAFFOLD 等联邦优化器。 在 CIFAR‑10、VGG‑Face2、RSSITag、FERPlus 四个数据集上进行实验，覆盖人脸识别、RFID 标签分类、情绪识别等任务。 与 Flower AI 框架下七种联邦优化器对比，在 CIFAR‑10 上准确率提升 1.55%–7.54%，在真实场景中多任务实验表现与基线相当或略优，验证了 FedSAP 的有效性。 仍受客户端异构、非IID 挑战、通信开销和模型稳定性限制，且仅在图像与 RFID 任务上验证，缺乏对更广泛模态和大规模部署的评估。

---

## 463. CropCode: Inverse Procedural Modeling of Occluded Row Crop Geometry from Sparse Multimodal Field Observations

**arXiv ID:** 2612.13988 | [PDF](https://arxiv.org/pdf/2612.13988v1)

**作者:** Alloy Das `[一作]` (Iowa State University), Baskar Ganapathysubramanian `[通讯]` (Iowa State University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Auto Encoder` `Image` `Multimodality` `Point Cloud` `Mesh` `Agriculture Related`

通过四模态（RGB、深度、点云、程序化参数）Masking AutoEncoder以及交叉模态蒸馏和行列式细化，将少量传感器观测映射为完整可编辑的程序化植物模型，单前向推理即可重建三维几何； 创新点在于：①将程序化生成器同时用作训练数据和输出空间，使模型能够直接输出可编辑的参数；②在单前向推理中同时处理遮挡严重的行列场景；③通过交叉模态蒸馏实现单传感器鲁棒性；④在四模态Masked预训练中使用Dirichlet随机遮挡实现全通用性； 主要技术包括：ViT‑Base Transformer、四模态Masked AutoEncoder、交叉模态蒸馏、行列式细化、光滑L1与QAL损失、对角Dirichlet随机遮挡、程序化参数的数值token化与xVal缩放、以及可视化点云重建； 使用CropCode 30,000植物数据集（15k maize + 15k sorghum），包含孤立植物与模拟行列遮挡（10,000视角）并配备RGB、深度、点云与精确程序化参数；同时用MaizeField3D与laser扫描的真实作物行列作验证； 与仅隔离训练、Zero‑shot、以及单模态基线（RGB→云→参数）等对比，row fine‑tuned模型在行列遮挡下将Chamfer误差从29×10⁻⁴降至4×10⁻⁴，叶数MAE从0.093降至0.052；单模态下叶数准确率>90%，高度误差≤5%，推理时间仅数毫秒； 局限性包括：①实验仅使用渲染传感器数据，未验证真实传感器捕获；②模型受程序化生成器表达范围限制，无法处理生成器之外的异常结构；③对尺寸超出合成范围（>1.74 m）植物需要额外Fine‑tune；

---

## 464. A Text-Attentive GCN for Scholarly Paper Recommendation on the AMiner Citation Network

**arXiv ID:** 2612.13931 | [PDF](https://arxiv.org/pdf/2612.13931v1)

**作者:** Naman Chawla `[一作]` (GGSIPU), Rachna Jain `[通讯]` (GGSIPU)

**关键词:** `Information Retrieval` `Recommendation System` `Graph Neural Network` `Hyperparameter Search` `Graph` `Text`

构建了包含共享作者和引用链接的论文图，并结合TF‑IDF抽象词向量与元数据，使用双分支GCN学习论文嵌入，进而实现无标签的论文推荐。 首次将文本注意力与图卷积相结合，利用无标签的聚类伪标签训练，形成既包含内容又包含社群结构的嵌入，且无需人工标注。 图卷积网络（GCN）、文本注意力机制、TF‑IDF特征、K‑means伪标签、Optuna超参调优、PyTorch Geometric。 采自AMiner 计算机科学论文数据集，随机抽取约1万篇论文。 在相同数据集上与现有方法比较，得到伪标签验证准确率92.2%，MRR 0.902，NDCG 0.927，AUC‑ROC 0.882，优于参考系统。 缺少真实相关性评判，评估依赖聚类伪标签；未考虑大规模图的可扩展性和采样；文本表示仅使用TF‑IDF，缺乏深度语义；未进行用户研究验证。

---

## 465. When Do Activation Lookups Accelerate Verifiable Inference?

**arXiv ID:** 2612.15055 | [PDF](https://arxiv.org/pdf/2612.15055v1)

**作者:** Yuntian Chen `[一作]` (Northwest University), Zhiying Shi `[通讯]` (Northwest University)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

研究了在可验证Transformer推理中，将投影与激活查找表融合、进行文档级风险校准以及采用最小宽度二进制输出分块，以提升推理速度并保持位精确等价。 ①证明了投影-查找表融合可以消除地址校验的额外范围检查和承诺开销；②提出基于有限样本的文档级风险校准方法来控制查找失败导致的全请求重试；③引入最小宽度二进制输出分块减少张量填充，获得无退回、位精确的速度提升。 使用整数投影到查找表的欧氏商融合、超几何尾反演的风险校准、dyadic 输出分块、以及基于 Halo2、BitZ、Akita 的可验证整数计算框架。 Stories15M、GPT-Neo TinyStories-1M、DistilGPT2 81.9M 参数、CNN/DailyMail 3.0.0 验证和测试集，以及 128-token 的 Wikitext-2 语料。 在相同模型、相同输入、相同物理布局下进行方法对比，使用原生整数图作为基准；对比结果显示：在 Stories15M 和 GPT-Neo 上，融合后的激活查找表可实现 1.1–1.2× 的首次/热启动速度提升；在 DistilGPT2 上，文档级风险校准后 100% 命中率下可获得 1.0–1.1× 的加速；采用 dyadic 输出分块后，DistilGPT2 和 GPT-Neo 在 128 tokens 下可获得 1.11–1.15× 的加速。 实验局限于静态前向推理、特定模型尺寸（最大 81.9M）、固定 128-token 上下文、可验证整数图，未覆盖权重隐私、私有输入、实时自回归推理吞吐；对更大模型、不同训练语料、不同硬件加速器的推广尚待验证。

---

## 466. Dataset as Policy: Generalizing Dexterity through Agentic Composition

**arXiv ID:** 2612.14378 | [PDF](https://arxiv.org/pdf/2612.14378v1)

**作者:** Jingliang Li `[一作]`, Jianfei Yang `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Graph` `Agentic AI` `Multimodality`

提出了一种基于遥操作数据集的无模型策略方法（Dataset as Policy），让编码代理通过视觉‑触觉闭环自适应并拼接运动片段，完成未见场景、未见物体以及全新长时序任务。 创新点在于：① 将遥操作数据集直接拆分为抓取、搬运、释放的“片段”并构成有向图；② 通过视觉定位与触觉验证实现片段的自适应放置；③ 编码代理在图中搜索路径并实时修正失败，显著提升零样本迁移能力；④ 通过验证执行生成的新演示数据可直接用于微调 VLA 模型，减少对遥操作的需求。 核心技术包括：基于接触力的片段分割、视觉定位+触觉调优、片段图（graph）构建与搜索、运动规划与可行性检查、编程式任务生成与恢复。 使用公开的 SharpaDex v1.0 数据集，包含约 50 小时的 Sharpa 手遥操作演示（抓取、搬运、放置等 300+ 个片段）。 与 VLA 模型 π₀.₅（已在同一数据集上微调）和无片段的代码‑为‑策略代理 RAX 进行对比。实验显示，Dataset as Policy 在 5 个测试任务（瓶盖拆卸、盲光搬运、8 阶盐水调料任务等）中总成功率约 58%（瓶盖拆卸 80%，搬运 80%，盐水任务 40%），RAX 仅 12%，π₀.₅ 完全不通过；此外，用自生成的 50 次验证执行微调的 VLA 模型可在 90% 的实验中完成新任务，并且速度比原代理快。 局限性包括：① 依赖已有的遥操作数据集，缺少新任务的示例时需先生成片段；② 主要针对抓取/接触丰富的运动，难以处理高速或极端柔性物体；③ 需要高质量视觉‑触觉传感器和精准姿态估计；④ 片段图构建和搜索在极大任务空间下可能产生搜索瓶颈。

---

## 467. Latent Motion Alignment for Video Diffusion

**arXiv ID:** 2612.14631 | [PDF](https://arxiv.org/pdf/2612.14631v1)

**作者:** Nick Stracke `[一作]`, Björn Ommer `[通讯]` (LMU Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Video` `Transformer` `Diffusion model` `Flow-based Model` `Auto Encoder` `Vision-Language-Action Model` `Text` `Sequential`

提出一种训练时的运动对齐损失（Latent Motion Alignment），通过在学习的运动空间中对齐预测视频和真实视频的运动来提升视频扩散模型的运动生成质量。 创新点在于：①将运动表征学习与视频扩散训练耦合，构造仅在训练阶段使用的运动编码器/解码器；②使用一阶干净潜在预测作为运动编码器输入，避免反向传播 VAE 解码器，提升训练效率；③通过多阶段（clean transition、one‑step prediction 适配、运动对齐）训练保证编码器不被外观短路，真正捕捉运动信息。 技术核心包括：运动编码器（ViT‑L 3D RoPE）、条件流匹配解码器（SiT‑L）、LoRA 微调、Flow‑matching 损失、VAE latent 处理、数据增强与裁剪来抑制外观捷径。 数据集：①开放域视频集（Pexels + Koala36M，按 RAFT 流量筛选 top10% 并裁剪为 89 帧，分辨率 768×448）；②跳水专用数据集（官方奥运转播 + MTL‑AQA，8.5k 高质量片段，包含跳水类型、得分等标签）。 评估方法：在 VideoJAM‑bench 上使用 VBench 运动与外观指标，比较 LTX‑2、CogVideoX‑5b‑I2V 基线与改进模型；在跳水任务中进行文本‑视频/图像‑视频生成，使用人类评测（两人对比）验证语义一致性与运动自然度。实验结果显示：运动分数提升 2–7 点，外观分数保持或略增，跳水视频在语义一致性上得到 67% 的用户偏好。 局限性：①仅在训练阶段使用，推理时无显著收益；②对外观短路的抑制依赖多种增强与裁剪，可能不适用于所有视频域；③实验主要验证在 LTX‑2 与 CogVideoX 两大模型，尚未充分证明对更大规模或不同结构扩散模型的通用性；④需要 VAE 潜在编码，若模型不使用 VAE，需额外适配。

---

## 468. When Asking Becomes Scarce: Participation, Trust, and Governance in Online Knowledge Communities after Generative AI

**arXiv ID:** 2612.14424 | [PDF](https://arxiv.org/pdf/2612.14424v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction`

---

## 469. Physical-Action Distillation: Learning VLA Policies from Heterogeneous Black-Box Teachers

**arXiv ID:** 2612.14407 | [PDF](https://arxiv.org/pdf/2612.14407v1)

**作者:** Linglin Jing `[一作]` (NVIDIA), Jun Yang `[通讯]` (NVIDIA)

**关键词:** `Robotics` `Knowledge Distillation` `Robotic Intelligence` `Flow-based Model` `Time Series` `Sequential` `Benchmark`

提出一种名为 Physical-Action Distillation（PAD）的黑盒教师蒸馏方法，在混合教师–学生回放中仅使用教师的物理动作来监督流匹配 VLA 学生，并通过通用技能演示保持学生原有能力。 创新点在于：① 将教师视为黑盒，只需访问其物理动作，消除对教师归一化、坐标系统、速度场或内部表示的依赖；② 通过混合回放实现对状态分布的覆盖；③ 在训练中加入通用技能回放，防止技能遗忘；④ 在同一控制器下可蒸馏不同架构、不同动作分段或无速度场的教师。 技术手段包括：流匹配（conditional flow matching）目标、基于 Bernoulli 采样的混合回放策略、对教师动作进行学生自身归一化后作为标签、以及对通用演示数据的回放重放（rehearsal）损失。 使用 LIBERO 机器人操作基准（LIBERO‑Long、LIBERO‑Spacial/Object/Goal）以及扰动版 LIBERO‑Plus 数据集进行实验评估。 与传统的 Velocity‑OPD（需教师速度场并受坐标匹配限制）进行对比。PAD 在 LIBERO‑Long 上将成功率从 67.9% 提升至 91.9%，在坐标不匹配、不同架构或无速度场教师的情况下仍能保持 80%‑90% 的性能，并且在 LIBERO‑Plus 的多维扰动下也显著优于 Velocity‑OPD。 局限性：① 需要教师与学生使用同一控制器并能在访问到的状态下查询教师动作；② 目前仅在仿真环境中验证；③ 对于多教师、非流匹配 VLA 或自主模型的推广仍需进一步研究。

---

## 470. FineSum: Compact LLM Adaptation for Enterprise Issue Summarization and KB Retrieval

**arXiv ID:** 2612.13750 | [PDF](https://arxiv.org/pdf/2612.13750v1)

**作者:** Murat Kalender `[一作]` (Dell Technologies), Mustafa S. Cetin `[通讯]` (Dell Technologies)

**关键词:** `Computation and Language` `Knowledge Distillation` `Retrieval` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

提出了一个 8B 参数的 LLM 摘要模型 FineSum，利用教师模型生成的一句话摘要进行知识蒸馏，实现企业技术支持日志的 PII‑free、单句、保留错误码和组件标识的摘要。 创新点在于：①在缺乏人工摘要的情况下，仅用教师生成的伪标签进行蒸馏；②强制输出合同（单句、保留关键技术标识、无 PII），满足检索流水线需求；③在企业内部部署可用的 8B 模型，与 70B 教师相比在检索上表现相当。 使用技术包括大规模预训练模型（70B teacher，8B student）、QLoRA 参数高效微调、FineSurE 评估框架、BM25 与 NV-Embed 检索器。 数据集：15000 条企业支持案例，15 个技术类别，包含原始日志、案例描述以及对应的 188 条 KB 文章，测试集 2200 条案例用于检索评估。 与基线的比较：与零射模型、指令调优模型对比，FineSum 在事实性误差降至 31.7%、完整度 84.3%、简洁度 89.2%；在人类评估中实体召回 96.1%、PII‑free 100%；在 BM25 检索中，摘要增强使 Recall@3 提升 3.5 点（p<0.001），与 70B teacher 相当；在 NV-Embed 检索中提升不显著。 局限性：只在单一硬件技术领域验证，跨领域泛化未知；模型依赖教师摘要，教师错误会迁移；数据与模型权重不可公开，难以完全复现。

---

## 471. Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading

**arXiv ID:** 2612.14885 | [PDF](https://arxiv.org/pdf/2612.14885v1)

**作者:** Lingtao Tang `[一作]` (State Key Laboratory of Mathematical Engineering and Advanced Computing), Zuoning Chen `[通讯]` (National Research Center of Parallel Computer Engineering and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Compression` `Transformer` `Mixture of Experts` `Text` `Benchmark`

在内存受限的GPU上实现了无损的混合专家（MoE）模型批量推理系统，能够在保持权重精度不变的前提下完成专家权重的离线压缩、动态缓存与预取。 创新点在于三项技术的协同：lookahead decayed LFU 缓存、窗口感知 rank‑prioritized 预取器以及层级 Huffman 压缩的无损专家传输，三者共同最小化 PCIe 传输的暴露时间。 使用了基于专家激活预测器的 Lookahead Decayed LFU 缓存、窗口感知 Rank‑Prioritized Prefetching，以及层级 Huffman 压缩的 Lossless Compressed Expert Transport；同时通过共享 GPU frame pool 实现数据迁移与解压并行。 评估数据集包括 ShareGPT（基准）、WildChat 与 XSum（跨数据集验证）。 与 vLLM、llama.cpp、DeepSpeed、MoE‑Infinity、Diff‑MoE 以及 KTransformers 进行对比，平均提升解码吞吐率 1.18–2.95×，首次标记延迟（TTFT）平均降低 34%。 局限性包括对预测器精度的依赖、压缩仅针对指数字段、未实现压缩专家缓存方案，以及在极大批量或更高并发场景下的可扩展性待验证。

---

## 472. Beyond Closed Vocabularies:A Benchmark for Continual Knowledge Tracing

**arXiv ID:** 2612.14457 | [PDF](https://arxiv.org/pdf/2612.14457v1)

**作者:** Chaofan Pan `[一作]` (Southwestern University of Finance and Economics), Xin Yang `[通讯]` (Southwestern University of Finance and Economics)

**关键词:** `Artificial Intelligence` `Recurrent Neural Network` `Knowledge Distillation` `Sequential` `Tabular` `Benchmark`

提出动态项目增量基准和评估协议，验证知识追踪模型在随时间扩展的题库中的持续学习表现。 将项目身份可见性显式化为协议契约，区分时间交互与项目可辨识度，并引入学生状态轨迹蒸馏（STTD）以缓解隐藏状态漂移。 使用循环神经网络（DKT、DKT+、qDKT）、STTD、隐藏状态轨迹匹配、缓存隐藏状态，以及对比的持续学习基线（EWC、LwF、SI、MAS、reservoir replay）等技术。 在Assist2009、Assist2012和EdNet三个公开数据集上进行实验。 采用边界可见AUC、NLL等指标对比全重训练、顺序微调与STTD等方法；结果显示STTD在Assist2009上显著提升AUC，但在Assist2012上无显著优势，其他持续学习基线表现不佳。 局限在于仅处理项目索引，未覆盖概念词典或文本特征；实验仅使用循环网络，未测试更复杂架构；缺乏完全去重的实验，且资源评估未统一；对事件单位定义的敏感性未完全消除。

---

## 473. Revolta: A Multi-ISA Framework for Verifying Machine Learning Kernels

**arXiv ID:** 2612.14258 | [PDF](https://arxiv.org/pdf/2612.14258v1)

**作者:** Francois Costa `[一作]` (Stanford University), Azalia Mirhoseini `[通讯]` (Stanford University)

**关键词:** `Programming Languages` `Benchmark`

设计并实现了一个多 ISA 的机器学习核验证平台，能够对 PTX、AMD 组装和 AWS Trainium 的 NKI.ISA 汇编进行符号执行、事件图检查和表达式提升，从而在一次调度下验证所有可实现的执行路径。 创新点在于：① 把 ISA 语义与验证逻辑解耦，前端只生成共享的事件图和类型化表达式；② 通过事件图进行三阶段检查（barrier、共享内存、自定义规则）保证所有调度产生同一表达式；③ 引入类型感知的分阶段提升（性能提升、类型提升、替换提升），使位级编码和数值近似能自动恢复数学意义；④ 结合快速规范化和 Lean 后端实现既能快速验证等价也能处理近似误差。 使用了符号执行、事件图与边缘条件的共享 IR；类型化表达式和多阶段提升；图检查算法（最短路径、最小割、闭包）来检测同步和竞争；快速规范化（canonicalization）和 Lean 定理证明器进行数值误差与等价性验证。 在 841 个生产级 kernel 上评估，涵盖 NVIDIA PTX、AMD CDNA4 和 AWS Trainium 的 NKI.ISA，涉及 CUTLASS、FlashAttention、TensorRT‑LLM、Triton、vLLM、HipKittens 等库，包含常见矩阵乘、注意力、卷积、激活等工作负载。 与现有单 ISA 验证器相比，该系统在所有 ISA 上统一实现，仅需新增前端即可；在 590 个 PTX、137 个 AMD、42 个 Trainium 核中共发现 67 条 bug，证明了其广泛性；对带近似的激活核的验证速度从单独 Lean 证明的数千秒降至数十秒，提升 50‑150 倍；对位级编码的 GEMM 能在 1‑3 分钟内完成验证。 局限性：仅支持固定 launch 配置的单 CTA 执行；不支持数据相关索引、原子操作、非静态分支和多 CTA 交互；采用理想化实数模型，忽略 IEEE‑754 舍入、NaN、无穷大等；对跨块同步和多 kernel 调度未建模；前端需手工实现 ISA 语义，虽易扩展但仍需工程投入。

---

## 474. CARLAcoustics: An Open-Source, Modular Approach to Dynamic Acoustic Generation for the CARLA Simulator

**arXiv ID:** 2612.14923 | [PDF](https://arxiv.org/pdf/2612.14923v1)

**作者:** Patrick Rebling `[一作]` (Karlsruhe University of Applied Sciences), Reiner Kriesten `[通讯]` (Karlsruhe University of Applied Sciences)

**关键词:** `Sound` `Autonomous Driving` `Audio`

在CARLA模拟器中实现了一个无服务器端修改、纯客户端的动态音频框架 CARLAcoustics，利用车辆状态（转速、油门、速度、姿态等）合成发动机、轮胎、风噪、警报等多源声音，并通过 OpenAL 进行空间化与实时多达 50 辆车辆的音频渲染，同时提供了客舱滤波与语义环境声音的支持。 创新点主要体现在：
• 完全基于客户端的无修改部署，消除了对 CARLA 服务器的 Fork 依赖；
• 采用基于传感器轨迹的样本重采样合成，实时映射发动机、轮胎、风噪与多普勒；
• 轻量级双 Biquad 过滤实现客舱衰减，并在预热时预加载 PCM 缓存；
• 结合语义地图与动态距离裁剪的多源音频管理，最大 10 辆可渲染车辆；
• 通过实测评估（发动机谐波、客舱滤波、实时帧率、用户感知实验）完整验证框架性能与可用性。 技术栈与方法：
• Python 3.12 + PyOpenAL（OpenAL Soft）实现 3D 空间音频；
• 采样重采样（pitch‑shift）与多音源合成；
• 双 Biquad IIR 用于客舱空气衰减；
• 预加载 PCM 缓存与 OpenAL 源管理；
• 语义地图、车辆属性缓存与距离裁剪；
• 采用 OpenAL 的多普勒与距离衰减；
• 评估使用音频测量工具（SoX、SciPy）与人因实验平台。 数据集与素材：
• CARLA 0.9.16 官方 Town10HD 场景；
• 38 份开放许可音频资产（发动机、轮胎、风噪、警报、环境循环等）；
• 车辆参数（齿比、驱动比、轮半径）来自 CARLA 蓝图；
• 50 名参与者的在线多媒体感知实验数据（音频‑视觉剪辑）。 比较与性能：
• 引擎谐波对比：与参考物理合成器在 1000‑2500 RPM 处，频谱相关系数 r₁/₃ ≥ 0.80，误差 ≤ 2%；
• 客舱滤波：双 Biquad 与测量曲线 RMSE 3.52 dB（100–16 kHz），比单一低通滤波器低 2.5 dB；
• 运行时：在 10 ms 目标步进下，主循环中位时间 5.13 ms，95% 分位 6.91 ms，最多 50 辆车辆时仍低于 10 ms；
• 服务器帧率：N ≤ 20 时 FPS 与无音频差 ≤ 4%，N=50 时下降约 11%；
• 感知实验：音频版对比静默版在紧急车辆检测提升 96.2%（p < 1.5e‑14），左侧定位 78.8%（p < 1.4e‑4）。 局限性：
• 仅使用客户端信息，无法利用 CARLA 内部几何与碰撞信息进行更精细的声场与遮挡建模；
• 依赖 OpenAL Soft 的简单 3D 空间化，缺乏真实的声扩散、衰减与反射；
• 双 Biquad 客舱滤波在不同车体、行驶环境下的泛化性有限；
• 当前实现仅支持 Windows（Linux 兼容性未测试）；
• 采样重采样前的预滤波导致音高随播放速率漂移；
• 在高密度交通下，远程 RPC 调用仍是主要瓶颈，需改为批量查询。

---

## 475. Armint: Efficient INT8 Transformer Training on LineShine's Many-Core Armv9 CPUs

**arXiv ID:** 2612.14517 | [PDF](https://arxiv.org/pdf/2612.14517v1)

**作者:** Zheng Zhou `[一作]` (Tsinghua Shenzhen International Graduate School), Haohuan Fu `[通讯]` (Tsinghua Shenzhen International Graduate School)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Diffusion model` `Text` `Image` `Benchmark`

开发了一套在LineShine多核Armv9 CPU上高效进行INT8 Transformer训练的系统，称为Armint。 创新点在于将SME矩阵乘法与块量化反量化融合、动态HBM/DDR张量放置以及按参数组流水线化梯度同步、参数更新和INT8权重量化分发，从而在保持训练质量的同时显著提升训练速度。 使用技术包括SME/SMOPA整数外积、块量化与FP32输出保留、动态张量放置与异步传输、参数组级流水线以及FP32 AllReduce同步。 实验数据集包括GPT‑2 Large（WikiText‑103）、ViT‑H/14（Imagenette）和DiT‑XL/2（Imagenette 预计算潜在）。 通过与FP32基准（PyTorch+KBLAS）和BF16基准比较，单卡训练速度提升4.37–5.17×、1.98–2.55×，在1,024个rank时保持75–80%的弱规模效率，且训练质量与FP32相当。 主要限制包括HBM容量受限导致张量放置复杂、梯度同步仍占比高、以及仅在LineShine多核Armv9环境验证，尚未证明对其他CPU或更大模型的通用性。

---

## 476. REFILL: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn Vision-Language Models

**arXiv ID:** 2612.14464 | [PDF](https://arxiv.org/pdf/2612.14464v1)

**作者:** Minyoung Lee `[一作]` (Hanyang University), Ki-Seok Chung `[通讯]` (Hanyang University)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text` `Multimodality` `Benchmark`

提出了 REFILL 方法，在多轮交互中先使用像素阈值剪枝生成适合首答的视觉 token 子集，随后在首答后完成整个视觉 KV 缓存，既显著加速首答又保持准确性。 创新点在于训练无关的分离式推理策略：在首答前仅处理必要的视觉子集，首答后异步完成全视觉缓存，解决了传统剪枝在多轮交互中丢失信息或重复计算的问题。 采用了基于像素差异的分辨率校正剪枝、在 LLM 中层的注意力得分做 token 选择、以及对已保存的层 L 隐藏状态进行上层缓存完成的技术，配合 RoPE 位置编码保持一致性。 使用六大 VQA 基准（DocVQA、InfoVQA、ChartQA、TextVQA、GQA、POPE）以及 VisDial、SciGraphQA 进行多轮对话评估，检验方法在不同任务上的鲁棒性。 与 Dense Inference、FastV、PyramidDrop、VisionZip、SparseVILA 等剪枝方法对比，REFILL 在首答上实现 1.39–1.43× 的 GPU 加速，同时整体准确率差异 ≤1.2 分；在文档对话中，后续回答准确率提升 3.4–22.1 分。 局限性包括：后续缓存完成的延迟只能在两轮之间有空闲 GPU 时隐藏；像素剪枝可能误删相似颜色区域；实验仅在 7–8B 模型、单卡 RTX 5090 上验证，未覆盖大规模批处理或多用户部署。

---

## 477. Agent Capability as a Resource: Feasibility-Oriented Neural Auction for Capability-aware Task Allocation in the Internet of Agents

**arXiv ID:** 2612.14229 | [PDF](https://arxiv.org/pdf/2612.14229v1)

**作者:** Yongju Tong `[一作]` (Guangdong University of Technology), Dong In Kim `[通讯]` (Sungkyunkwan University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Transformer` `Tabular`

提出了在异构互联网代理网络中基于资源与能力匹配的任务分配框架，并通过可验证的神经单一需求拍卖实现收入最大化。 创新点包括：①将通信、计算、内存与感知、推理、执行能力统一建模为资源-能力配置；②在神经拍卖中加入对配对资源-能力可行性的显式约束；③设计混合多起点最佳作弊搜索以提升经验报酬估计，强化近似DSIC。 使用了深度学习的神经拍卖（RegretNet改进版），混合多起点Adam+交叉熵搜索、增量拉格朗日优化、Transformer计算模型的浮点运算估算等技术。 实验数据主要基于仿真生成的资源-能力配置和任务需求，以及实际的交通决策场景数据集 nuReasoning 与 BDD‑OIA。 与统一分布采样、单起点搜索以及传统 VCG 基线比较，实验显示 Realistic+Enhanced Adam 在收益与经验后悔两方面均表现优异：收益与其他现实基础方法相近，但经验后悔降低近 98%，并在不同市场规模下实现最高收益与最低后悔。 局限包括：只考虑单一需求拍卖而非多单位分配；对动态无线环境和资源变化的鲁棒性未验证；实验仍在仿真与受限真实场景中，缺乏大规模真实部署验证。

---

## 478. VEC-TTA: Visual-Evidence-Calibrated Test-Time Adaptation for Compact Multimodal Language Models

**arXiv ID:** 2612.14657 | [PDF](https://arxiv.org/pdf/2612.14657v1)

**作者:** Chen He `[一作]` (University of Electronic Science and Technology of China), Heng Tao Shen `[通讯]` (Tongji University)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

在多模态大语言模型（MLLM）推理阶段，提出了一种基于临时低秩更新的实例特定测试时自适应框架 VEC-TTA，通过构造查询相关伪监督并对视觉与语言的关键信息进行校准，提升模型的视觉证据依赖性和整体性能。 创新点包括：①使用 Query‑Conditioned Evidence Elicitation (QEE) 自动生成多样化的伪监督样本；②Invariant Evidence Consolidation (IEC) 通过弱视图一致性约束强化伪监督在视觉变换下的鲁棒性；③Counterfactual Evidence Calibration (CEC) 利用全黑图像对比校准视觉支持差距，强制模型在缺失视觉信息时减少对答案的依赖。 技术手段主要是：LoRA（rank 4）在冻结的基础模型上进行测试时的轻量级参数更新；跨视图对称 KL 散度用于实现 IEC 的一致性约束；软正则化 margin 损失用于实现 CEC 的对比校准；伪监督生成采用当前模型对原始图像、弱变换图像与全黑图像进行解码并构造辅助问题。 实验数据集包括：COCO（Caption）、AMBER、GQA、VizWiz 和 HalluBench（各自的问答/描述任务）。 与 Self‑Consistency、SCI（冻结模型的推理加权）、TTAdapt、QueST（参数自适应）等代表性测试时方法相比，VEC‑TTA 在 SmolVLM‑2B 上 COCO ROUGE‑L 从 8.8% 提升至 45.3%（+36.5%），在 Qwen‑2B 上各项准确率均提升 1–3%，整体平均提升约 2–3%，显著优于其他方法。 主要限制：①伪监督质量对 IEC/CEC 效果敏感，伪监督质量下降会显著削弱收益；②方法仍依赖推理时额外计算和 LoRA 参数更新，无法直接应用于资源极端受限环境；③目前仅在紧凑型 MLLM 上验证，尚未证明在更大规模模型或其他模态任务上的可迁移性；④对复杂视觉细节的解释性提升有限，仍需进一步提升对细粒度视觉证据的捕获。

---

## 479. RobotArena$\infty$ 360: Open-World Robot Evaluation with Simulation-Native Agentic Scoring

**arXiv ID:** 2612.15479 | [PDF](https://arxiv.org/pdf/2612.15479v1)

**作者:** Pang-Chi Lo `[一作]` (Carnegie Mellon University), Katerina Fragkiadaki `[通讯]` (Carnegie Mellon University)

**关键词:** `Robotics` `Robotic Intelligence` `Large Language Model` `Agentic AI` `Vision Language Model` `Image` `Point Cloud` `Mesh` `Benchmark`

构建单张真实环境图像转化为可交互的3D数字孪生，并通过编码代理自动生成基于仿真状态的任务评估函数，完成了从数据到评估的端到端流程； 创新点在于利用编码代理把自然语言任务拆分成可执行的评估程序，完全摆脱VLM推理开销，同时通过单图像重建与碰撞几何补充，实现低成本、高度可编程的仿真评估平台； 采用Gemini、SAM、SAM3D-Objects等生成模型，DINOv2特征对齐，CMA-ES与Adam优化相机姿态，3D Gaussian生成背景，Eden物理仿真，编码代理生成评估代码； 使用DROID数据集的20个真实抓取场景作为仿真环境，并对RobotArena∞任务进行评估器验证； 对六种通用机器人策略进行测试，报告二元成功率与连续进度，并通过实验揭示光影、控制器动态和异步执行等因素对性能的影响；评估器与人类判断的相关性优于VLM方法，验证了方案的有效性； 目前仅支持刚体操作，缺乏可变形、流体等多物理交互；环境覆盖面有限，需进一步提升视觉与动力学逼真度，并扩展至更广泛任务与环境。

---

## 480. Efficient Real-World RL Post-Training in OOD Environments

**arXiv ID:** 2612.15351 | [PDF](https://arxiv.org/pdf/2612.15351v1)

**作者:** Fan Yang `[一作]` (University of Michigan), Dmitry Berenson `[通讯]` (University of Michigan)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Flow-based Model` `World Model` `Sequential`

利用已有的演示数据预训练动力学模型和价值函数，在目标环境中无需额外演示即可进行实时强化学习后训练，显著提升了预训练策略的成功率。 创新点在于将演示中的动力学和任务进度信息迁移到OOD环境，使用模型驱动的探索和基于模型的梯度进行策略优化，且不需在目标环境收集演示。 采用流匹配(flow‑matching)策略、隐式动力学模型、价值函数、模型驱动探索与基于模型梯度的策略更新，结合Q‑VGM框架。 在仿真与真实机器人上使用的任务包括Dishrack加载、Socket插拔、Stacking堆叠，演示数据为50条成功演示。 与DSRL、Q‑VGM、MoDem‑v2等基线对比，DEPO在Dishrack和Socket OOD环境中分别在75分钟和54分钟内实现了96.7%和73.3%的成功率，而基线仅达到56.7%和13.3%。 对极端OOV环境的适应性有限，若目标环境需要大幅度不同的动作或动力学，预训练模型可能失效，探索策略难以收敛。

---

## 481. Rethinking Mapping Conflicts in Joint Low-Light Image Enhancement and Deblurring

**arXiv ID:** 2612.14707 | [PDF](https://arxiv.org/pdf/2612.14707v1)

**作者:** Ruxue Li `[一作]` (Beijing Normal University), Lizhi Wang `[通讯]` (Beijing Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Image`

提出DPG-Net解决联合低光图像增强与去模糊任务，重点处理映射冲突； 通过双重先验——结构先验（SGM）和光照先验（IGM）实现冲突感知的解耦与指导； 使用多尺度结构提取、交叉注意力、光照条件化、非线性光照映射、感知与结构损失等技术； 在LOL‑Blur合成数据集上训练，在Real‑LOL‑Blur真实低光模糊图像上测试； 与级联、重训练和专用联合恢复方法对比，在LOL‑Blur取得PSNR 32.94 dB、MUSIQ 48.91，Real‑LOL‑Blur在感知质量上领先； 仍受限于单一光照目标的可解释性，极端噪声/高动态范围场景表现不佳，模型参数量相对较大。

---

## 482. Koopman Flow Maps: Mode Structure for Flow Map Matching

**arXiv ID:** 2612.14356 | [PDF](https://arxiv.org/pdf/2612.14356v1)

**作者:** Dhruv Shah `[一作]` (University of California San Diego), Jorge Cortes `[通讯]` (University of California San Diego)

**关键词:** `Machine Learning` `Generation` `Explainability and Interpretability` `Knowledge Distillation` `Transformer` `Diffusion model` `Flow-based Model` `Image`

提出并实现了一种基于 Koopman 变换的结构化流图参数化（Koopman Flow Maps，KFM），用于构建少步生成模型，并在从零开始训练时通过自一致性度量统一了 LSD、ESD 与 PSD 三种自蒸馏损失。 创新点：
1) 证明流图的 Time–State Separable (TSS) 结构是具备有限维 Koopman 表示的必要且充分条件；
2) 通过 Koopman 本征函数得到闭式流图表达式 X_s,t = x + M Ψ(Λ,t-s) Φ(x,s)，并将其作为 KFM 参数化；
3) 将传统流图自蒸馏残差映射为自一致性度量的投影，实现统一的理论视角；
4) 在从零开始训练的前提下，KFM 在少步采样（1–64 NFE）下与无结构流图相比获得更优的 FID，且可解释性更强。 技术：
- Koopman 变换与本征函数分解；
- Time–State Separable（TSS）分解与闭式解；
- 自蒸馏损失（LSD、ESD、PSD、iMF）与自一致性度量的对应关系；
- Diffusion Transformer（DiT）作为特征映射 Φ 的网络实现；
- 训练时的条件流匹配（CFM）与自一致性正则化。 数据集：CIFAR‑10（32×32 条件图像）和 CelebA‑HQ（256×256 无条件图像）。 比较方法：在相同的训练预算、模型规模与损失函数下，对比无结构流图与 KFM。实验结果显示：
- 对 CIFAR‑10，KFM 在 1–64 NFE 期间 FID 均优于无结构模型，提升幅度从 1.3%（1 NFE）到 4.6%（64 NFE）。
- 对 CelebA‑HQ，KFM 在 1–64 NFE 期间 FID 同样表现更好，尤其在 32–64 NFE 期间优势显著。
- 训练速度方面，KFM 的 LSD 约快 1.5 倍；在细节/结构模式分解后，KFM 的可解释性进一步提升。 局限性：
- 仅在中小规模模型和两个相对简单的数据集上验证；
- 未探索更大规模的生成任务或高分辨率数据；
- 对 TSS 流图在连续流图空间中的稠密性缺乏理论证明；
- 未利用更高级的 Koopman 学习目标（如子空间不变性），仅靠自蒸馏损失；
- 对模型的解释性仍局限于已学习的 Koopman 模式，未在实际应用场景中验证。

---

## 483. A unified model for multitracer PET-only brain parcellation and quantification

**arXiv ID:** 2612.14396 | [PDF](https://arxiv.org/pdf/2612.14396v1)

**作者:** Cheng Tang `[一作]` (Huazhong University of Science and Technology), for the Alzheimer's Disease Neuroimaging Initiative `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Multimodality` `Biomedical Data` `Positron Emission Tomography` `Alzheimer's Disease` `Magnetic Resonance Imaging` `Benchmark`

研发了一种统一的PET‑仅全脑分割模型DCCC Seg，可在无配对MRI的情况下实现多射线剂量计量与解剖分割； 其创新点在于通过多射线（13种）联合训练，促成了对未见射线的跨射线泛化，且在临床诊断和CSF生物标志物相关性上优于现有PET‑仅与MRI辅助方法； 技术实现基于3D nnU‑Net v2架构，利用FastSurfer在配对MRI上生成质量受控伪真值进行监督，并在推理时直接在原生PET空间预测95个前景结构； 使用了本地武汉联合医院的3,155张PET/MR扫描（涵盖13种代谢、神经递质、淀粉样蛋白、tau、氨基酸转运及神经炎症途径）以及公开的Alzheimer's Disease Neuroimaging Initiative（ADNI）1,632张跨中心扫描； 与九种对照方法（含MRI辅助的SPM‑MR、SynthMorph‑MR；PET‑仅的SynthMorph‑PET、SNBPI、DCCC Morph、Landau模板；直接PET分割的FDG‑NeuroSegmenter、SynthSeg‑PET）进行基准测试，DCCC Seg在内部测试实现1.98%平均吸收误差（DSC 0.72）、外部ADNI测试3.97%误差（DSC 0.60），在AD分期、CSF‑Aβ42/τ相关性、FTD‑AD区分及DAT报告等临床任务中均优于或等效于对照； 局限性包括FTD与部分tau子组样本量有限、缺乏短期重测数据、对小结构（如海马）纵向变化的追踪受限，以及对第二代tau探针的泛化仍不及MRI辅助方法，未来需扩充tau训练集与加入时间一致性建模。

---

## 484. AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference

**arXiv ID:** 2612.14279 | [PDF](https://arxiv.org/pdf/2612.14279v1)

**作者:** Quan Li `[一作]` (Beijing University of Posts and Telecommunications), Xinchen Zhang `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Computation and Language` `Computational Efficiency` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

设计了一种无注意力的输入侧选择器（AtFree），在LLM预填充前通过两阶段过滤与组合去除低价值上下文，提升长文本推理效率。 创新点在于：①采用记忆化的高召回段落池，②利用基于证据的状态化跨度评分与显式获取策略实现预算约束下的互补跨度组合；整个过程仅依赖输入侧特征，无需目标模型内部信号；③跨模型、跨任务可复用同一套LightGBM排名器。 技术包括：输入侧特征提取（33/35维），LightGBM LambdaRank/PairwiseRanker，基于证据注解的oracle偏好监督，阶段式跨度构建与贪婪选择，预算与重叠约束控制。 训练数据来自四个注释型长文本QA集（HotpotQA、2WikiMQA、MuSiQue、Qasper），评估使用十个LongBench任务与三大LLM（Qwen3-8B、Llama-3.1-8B、Mistral-7B）。 与多种基线（BGE、LLMLingua、RECOMP、SnapKV、StreamingLLM 等）比较，在共享 95% 质量约束下，AtFree 在 17/17 背景–任务组合中均可达标，并在 15/17 组合中实现最大 TTFT（首词时间）加速，整体速度提升 1.5–5.9×，保持 F1/ROUGE-L 95%+ 质量。 局限性：效果依赖证据局部化，全球分散或高合成需求任务的压缩率下降；缺乏跨模型/跨任务的完整转移验证；对极端低预算或不同文档结构的鲁棒性待进一步研究。

---

## 485. Verified Automation of Input/Output Logics with Constraints and Norm Preferences

**arXiv ID:** 2612.14040 | [PDF](https://arxiv.org/pdf/2612.14040v1)

**作者:** Alexander Steen `[一作]` `[通讯]` (University of Greifswald), Alexander Steen (University of Greifswald)

**关键词:** `Logic in Computer Science`

提出了 Isabelle/HOL 对四个命题 I/O 逻辑输出运算的正式化，并导出可执行的、可验证的推理引擎； 首次提供了可验证的基底构造方法、对约束/优先输出的形式化证明，并发现并修正了原论文中的技术缺陷； 利用 Isabelle/HOL 的语义化与可执行化技术、SAT（truth‑table 与 CNF）后端、MUS（最小不满足子集）搜索、命名规范与优先级提升等； 构建了 1,836 个配置、18,948 条查询的可重用、无证明器依赖的基准集合，涵盖 AI Act 场景与合成案例； 将新引擎与 1.5 版本、SWI‑Prolog、JVM 与本地版本的 RIO 进行性能对比，显示在多数配置下新引擎构造+查询时间最低，且在可扩展性和可重复性测试中表现良好； 局限在于基准集主要用于正确性验证，缺乏更大规模、复杂度更高的实例；MUS 与 SAT 方案在大规模问题上仍面临性能瓶颈。

---

## 486. Contact-Centric Intelligence for Physical AI: Action-Dependent Perception, Embodied Learning, and Predictive Robotic Manipulation

**arXiv ID:** 2612.13773 | [PDF](https://arxiv.org/pdf/2612.13773v1)

**作者:** Mohsen Kaboli `[一作]` (Eindhoven University of Technology), Mohsen Kaboli `[通讯]` (Eindhoven University of Technology)

**通讯引用:** 2734 | [OpenAlex ID](https://openalex.org/A5030520581)

**关键词:** `Robotics` `Robotic Intelligence` `World Model` `Multimodality` `Review/Survey Paper` `Benchmark`

综述并提出了基于动作依赖的触觉推理框架，系统划分了感知、表征学习、主动/交互感知、世界模型和多速率控制等技术，并给出了统一的评估准则。 将触觉视为因动作产生的证据，强调感知与动作耦合、可观测性设计、交互实验、可转移推理与行动条件世界模型的系统化，构建了从感知到决策的完整闭环。 综述了主动与交互感知、多模态融合、表征学习、动作生成、世界模型与不确定性估计、分层多速率控制以及连续推理与安全约束等技术。 参考了多种公开触觉与视听数据集（如TacVerse、TacBench、SoftVTBench、Touch‑and‑Go、TVL、HapTile 等）以及作者自研的交互记录，强调数据需同步动作、传感器状态与物理量。 提出了可复现的评估指标（物理推断误差、任务成功率、信息增益、延迟与能耗）并指出现有方法在受限任务或特定硬件上能提升性能，但缺乏统一基准和跨任务比较，往往只在单一场景显示优势。 主要限制包括数据与评估泄漏、模型泛化与跨传感器迁移不足、实时闭环性能与安全验证缺失，以及缺乏长期持续学习和工业部署的验证，导致结论在实际应用中的可推广性受限。

---

## 487. Layer-Wise Analysis of SAM 2.1 Hiera-B+ Visual Encoder Representations for Flow-Based Anomaly Localization

**arXiv ID:** 2612.14147 | [PDF](https://arxiv.org/pdf/2612.14147v1)

**作者:** Yingyi Chou `[一作]` (National Yang Ming Chiao Tung University), Michał Woźniak `[通讯]` (Wroclaw University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Representation Learning` `Transformer` `Flow-based Model` `Contrastive Learning` `Image`

研究了SAM 2.1 Hiera‑B+视觉编码器在流式异常定位中的层级输出选择，提出SAM‑flow并比较多种层选择策略。 提出O4深度均匀稀疏四层选择，在保持检测/定位性能的同时显著降低解码器参数和分支数；同时系统评估各层贡献并证明其互补性。 冻结SAM 2.1 Hiera‑B+视觉编码器，使用条件归一化流(decoder)对特征分布进行密度建模并计算异常分数。 在MVTec AD工业异常检测数据集上进行实验。 采用Image AUROC、Pixel AUROC、AUPRO三项指标比较All‑layer、O4、S4、O4F等配置，O4在三指标上与All‑layer相当，仅低0.13/0.11个百分点，同时参数减少84%/88%。 未评估所有可能组合，O4移除实验仅单个层，未考察多层交互，且仅对All‑layer进行跨种子稳定性验证。

---

## 488. Object Anchor:Scaling Instance-Centric Generative Video Rendering

**arXiv ID:** 2612.14777 | [PDF](https://arxiv.org/pdf/2612.14777v1)

**作者:** Liujia Ma `[一作]` (SSE, CUHKSZ), Xiaoguang Han `[通讯]` (SSE, CUHKSZ)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Transformer` `Diffusion model` `Flow-based Model` `Video` `Benchmark`

提出了Object Anchor框架，通过实例中心的生成渲染实现高一致性视频合成； 创新点在于引入InstRoPE，将实例身份与6-DoF相机-锚点变换注入自注意力，建立对象级对应；同时构建大规模HyperScene数据集； 采用旋转位置编码（RoPE）改进、LoRA、AdaLN残差注意力、预训练DiT模型以及流匹配损失； 使用HyperScene（22,126室内场景，3.8M实例）及MiniMax-H3和Wan2.1-I2V-14B预训练模型； 在PROWBench与HyperScene Test上与多种基线比较，Object Anchor在对象一致性、相机跟踪、记忆等六项指标均达到或超过现有SOTA； 局限包括：主要针对室内静态/动态场景，缺乏户外环境；渲染速度与推理延迟较高；对极端光照/遮挡情况的鲁棒性尚待提升。

---

## 489. Dynamic Discriminative Residual Experts for Continual Adversarial Defense

**arXiv ID:** 2612.14569 | [PDF](https://arxiv.org/pdf/2612.14569v1)

**作者:** Yusen Chen `[一作]` (University of Electronic Science and Technology of China), JiGuo Yu `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Machine Learning` `Adversarial Attack` `Transformer` `Mixture of Experts` `Image`

本文提出了一种用于持续对抗防御的动态残差专家框架（DDRE），通过共享干净特征和可学习残差来逐步适应新攻击。 创新点在于将攻击适应拆解为共享语义与残差补偿两部分，结合多专家互不耦合正则（MECDO）、自适应权重（SRAW）以及动态专家扩展与路由（DEIR）实现参数高效且无任务标签的持续防御。 技术手段包括残差专家网络、Hilbert–Schmidt Independence Criterion（HSIC）正则、SRAW自适应加权、DEIR动态扩展与路由、冻结ViT骨干以及轻量化的混合专家结构。 实验使用了CIFAR-10、CIFAR-100、CUB-200和ImageNet‑R四个数据集，分别在FGSM、PGD、CW和AutoAttack等攻击下进行评估。 与十余种基线方法（包括Replay、SEMA、AIR、DER++等）对比，DDRE在所有攻击条件下均实现了最高平均鲁棒性，尤其在PGD和AutoAttack上提升显著，同时训练时间和GPU内存占用均位居最优。 局限性包括需要手动调节扩展阈值，对极端或新型攻击分布的适应性尚有限，且在极端攻击下仍可能出现轻微遗忘。

---

## 490. When Data Scaling isn't Enough: Leveraging Video Scene Graphs to Improve Compositional Reasoning in Video-Language Models

**arXiv ID:** 2612.14188 | [PDF](https://arxiv.org/pdf/2612.14188v1)

**作者:** Kibum Kim `[一作]` (Korea Advanced Institute of Science and Technology), Chanyoung Park `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Vision Language Model` `Graph Neural Network` `Contrastive Learning` `Video` `Text` `Graph`

本文提出一种利用少量高质量视频场景图（VidSG）数据提升视频语言模型（ViFMs）组合推理能力的方法，核心为双分支框架SGCR-Vid； 创新点在于：①首次证明仅通过扩大低复杂度视频–文本对数据并不能持续提升组合推理；②设计两种分支（文本化场景图+负样本生成与视觉化场景图嵌入），有效利用VidSG的时空结构信息；③在不大幅增加训练成本的前提下，仅用0.5%预训练数据即可显著提升推理性能； 主要技术包括：对比学习（contrastive loss）与负样本生成、文本化场景图到自然语言的转换、视觉化场景图嵌入（SG tokens）与跨模态注意力、LoRA微调、时间-aware frame采样与属性增强； 使用的关键数据集为：VidVRD+VidOR两大VidSG集合（共约9K视频），以及32K InternVid样本用于保持原模型知识；评估使用VELOCITI与VideoCon组合推理基准，以及MSRVTT、MSVD、DiDeMo视频文本检索和Kinetics-400动作识别； 在VELOCITI上，SGCR-Vid相较于ViCLIP_200M和InternVideo2_400M分别提升约4–5%准确率；在VideoCon上提升约3–4%；在一般下游任务中，性能下降不到1%，保持竞争力；实验对比显示规模化数据对组合推理收益有限，而小规模高质量VidSG数据显著提升； 局限性包括：VidSG标注成本高，需人工或自动化pipeline扩充；方法目前针对ViCLIP与InternVideo2两种ViFMs，需验证跨模型适用性；在极端复杂的关系或长时序场景下，效果可能受限；

---

## 491. An Axiomatic Characterization of Risk in Markov Decision Processes

**arXiv ID:** 2612.15085 | [PDF](https://arxiv.org/pdf/2612.15085v1)

**作者:** Tabea Frisch `[一作]` (University of Tübingen), Maximilian Weininger `[通讯]` (Ruhr-Universität Bochum)

**关键词:** `Logic in Computer Science` `Reinforcement Learning`

对MDP中的风险度量进行公理化研究，评估21条公理与8种常用风险度量的符合度 首次系统地评估风险公理在MDP中的适用性并给出针对性推荐 公理化方法、形式化证明与逻辑推导 未使用具体数据集 通过公理满足表对比，指出熵风险最符合关键公理 未考虑嵌套风险、时间一致性和计算复杂度

---

## 492. Community detection in AI-agent social networks: A comparative study of Moltbook

**arXiv ID:** 2612.14793 | [PDF](https://arxiv.org/pdf/2612.14793v1)

**作者:** Jenan Moosa `[一作]` `[通讯]` (Ahlia University), Jenan Moosa (Ahlia University)

**关键词:** `Social and Information Networks` `Large Language Model` `Agentic AI` `Graph`

评估大型语言模型驱动的AI代理在社交平台Moltbook上的社区结构，比较十种社区检测算法并对比人类网络（Bluesky） 首次系统检验AI代理社区的真实性、稳定性与人类社区的相似度，并给出可信算法的实践指南 社区检测（Louvain、Leiden、Infomap、Label Propagation 等）、随机重排度保留的假设模型、块模型（SBM）、同步/半同步标签传播、流行度分层、随机游走、谱分解等 MoltGraph（30天、11,874 AI代理）、独立采样的复制网络（21,045代理）、Bluesky人类回复网络（9,325用户）以及根据MoltGraph校准的LFR合成网络 对比方法：模块度、社区数量、NMI、对度保留随机化的差值、块模型对比、稳定性（多次种子）以及在合成网络上的准确率；Leiden在实际网络中模块度最高且稳定性可通过投票提高，Infomap、标签传播表现差，随机游走和谱方法介于两者之间 主要限制：仅覆盖Moltbook首月，平台快速演变；人类对照是Bluesky的雪球抽样，未覆盖多样平台；仅使用回复关系未考虑内容和属性；块模型和社区模型的比较仅限于无权重网络；对自治与受控AI代理的混合影响未完全解耦

---

## 493. Tight Approximation Bounds for Clock Auctions

**arXiv ID:** 2612.15114 | [PDF](https://arxiv.org/pdf/2612.15114v1)

**作者:** Mahyar Afshinmehr `[一作]` (University of Oxford), Daniel Schoepflin `[通讯]` (Google)

**关键词:** `Computer Science and Game Theory`

本文研究了单参数二元分配问题中的时钟拍卖（Clock Auction）在实现社会福利近似时的性能极限，证明了任何明显可策略性（OSP）的时钟拍卖在最坏情况下必须付出至少 Ω(log n / log log n)（或 Ω(log log d / log log log d) 的福利损失，并给出了匹配的随机化上界，进一步证明了在最大可行集不相交（d = 1）的情况下可以实现常数（19）近似，且确定性时钟拍卖的下界为 Θ(log n)。 创新点主要包括：① 确定了 OSP 时钟拍卖的最坏情况近似因子为 Ω(log n / log log n)，并给出匹配的上界；② 在 d = 1 的特殊结构下设计了常数近似的随机化时钟拍卖；③ 证明了确定性时钟拍卖在一般下界为 Θ(log n)；④ 通过构造多层树实例和账户法，将价格测试的负面学习效应与随机化相结合，得到信息论级别的下界。 采用的主要技术包括：多分支拍卖组合（Singleton、Destructive Half Sampling、Head Sampling、Disjoint Routing）；概率与大数定理的尾部比较；信息论与随机化冲突分析；构造分层随机树实例并利用账户（exponential moment）方法控制价格测试对期望福利的影响；以及利用高阶矩（M^r 次）来证明随机子树的极值衰减。 论文为理论研究，没有使用实验数据集；所有结论基于离散公共网格值域和构造的随机分布（例如多层树实例）进行推导。 通过严格的概率上界和下界证明，本文给出了在不同参数化下的最优近似比：一般情况为 O(log n / log log n)（或更精确的 O(log log d / log log log d)），在 d = 1 时实现 19-近似；确定性时钟拍卖必须满足 Ω(log n) 的近似；在特定结构（两块相同大小集合）下，随机化拍卖实现了 O(log log n) 的近似，优于确定性拍卖。 局限性：仅针对单参数二元分配问题，且只讨论明显可策略性的时钟拍卖；对更一般的多参数或多分配场景缺乏分析；随机化拍卖在实践中实现可能较为复杂；上界中的常数仍然相对较大，实际性能可能受限。

---

## 494. The Bonn EEG dataset was never designed for epilepsy diagnosis

**arXiv ID:** 2612.15061 | [PDF](https://arxiv.org/pdf/2612.15061v1)

**作者:** Jeet Bandhu Lahiri `[一作]` (Indian Institute of Technology Mandi), Siddharth Panwar `[通讯]` (Indian Institute of Technology Mandi)

**关键词:** `Artificial Intelligence` `Classification` `Convolutional Neural Network` `Time Series` `Biomedical Data`

研究评估了10个公开AI模型在Bonn EEG数据集上诊断癫痫的表现，并检验其在真实临床脑电上的可迁移性。 明确指出Bonn数据集的设计缺陷导致模型表现过高，并提出六个评估AI癫痫诊断有效性的关键问题。 采用了四种基于特征的分类器（catch22+RF、EEG特征+SVM、DWT+kNN、MiniRocket+Ridge）和六种深度神经网络（ShallowConvNet、Deep4Net、EEGNet、TCN、SPaRCNet、EEG Conformer）。 在Bonn公开数据集（健康A/B vs 介质C/D）与一中心临床脑电数据（10名癫痫患者与10名健康对照）上进行训练与测试。 采用10折交叉验证在Bonn上评估模型，并在临床数据上进行外部验证；Bonn上AUC均为0.99–1.00，但在临床脑电上准确率仅36–44%，AUC 0.30–0.38；在临床数据上出现泄漏时可达82–97%准确率，非泄漏时仅42–49%。 样本量小（30人，单中心）、单通道拆分、未进行模型调参、缺少癫痫模拟对照、评估方法忽略了同一受试者段间相关性等。

---

## 495. DModel: Scheduling Communication-Computation Overlap for Hybrid-Parallel Foundation Model Training

**arXiv ID:** 2612.15224 | [PDF](https://arxiv.org/pdf/2612.15224v1)

**作者:** Zhixin Wang `[一作]` (Shanghai Innovation Institute), Siyuan Feng `[通讯]` (Shanghai Innovation Institute)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Large Language Model` `Transformer` `Mixture of Experts` `Text` `Multimodality`

本文提出了一种名为 的分布式训练框架，专为大规模稀疏专家网络（MoE）与多模态、长上下文模型设计，能够在数千 GPU 的集群上实现近线性伸缩，并保持模型定义与后端实现完全解耦； 核心创新包括：SM‑free 与 low‑SM 版 all‑gather / reduce‑scatter，统一内存池与显式预取；多维并行（FSDP2、上下文并行 CP、专家并行 EP）通信同步与计算的全局重叠；动态专家复制与 MegaMoE 合并的波形/块级并行化；内容感知的主机–GPU offloading 与流式优化器；可配置的后端调度器与基于快照的故障恢复；所有这些组合共同实现了高硬件利用率和极低的通信瓶颈。 技术手段包括：FSDP2 及其 SM‑free all‑gather 与 low‑SM reduce‑scatter；依赖感知上下文并行（zig‑zag 分区、最小依赖传输、分块中间量）；MegaMoE 统一 megakernel 以及波形/块级 EP 并行；动态热专家复制；Flex Comm 及流式 AdamW/Muon 优化器；选择性激活检查点；异步主机内存快照与零拷贝恢复；以及通过 YAML 配置驱动的后端分发。 实验基于三大 MoE 预训练模型：Nex N3‑266B、Nex N2.6、GLM‑5.3，使用公开的文本与多模态数据集，覆盖从 8K 到 1M 的上下文长度，并在 256–1,024 GPU 的集群上进行评估。 与 TorchTitan 与 Megatron‑LM 在 Nex N3‑266B 上直接对比，1,024 GPU 时每 GPU throughput 分别提升 2.13–2.14×（TorchTitan）和 2.58–2.64×（Megatron‑LM）；弱扩展率达 96.5–99.4%，强扩展率 94.0–96.3%；在 256 GPU 上 1M token 的长上下文实验中保持 74.9–85.6% 的 8K 通过率；计算流利用率 94.2%，暴露通信仅 0.79%。 主要局限包括：在极大规模（数千 GPU）下仍可能需要 Pipeline 或 Tensor 并行来降低 DP 通信域；极长上下文下注意力负载不平衡仍是瓶颈；多维并行配置较为复杂，需工程人员手动调优；对自定义算子支持依赖后端调度与配置，增加了初始部署难度。

---

## 496. Sparse Vocabulary-Grounded Representations for Lexical Semantics

**arXiv ID:** 2612.14889 | [PDF](https://arxiv.org/pdf/2612.14889v1)

**作者:** Jader Martins Camboim de Sá `[一作]` (University of Luxembourg), Cedric Pruski `[通讯]`

**关键词:** `Computation and Language` `Retrieval` `Representation Learning` `Explainability and Interpretability` `Transformer` `Contrastive Learning` `Supervised Fine-Tuning` `Text`

提出一种基于词汇的稀疏表示 LexSPLADE，用来把上下文中的词义直接映射为可解释的词语分布，从而实现对词义的可读性与可解释性。 创新点在于将稀疏检索技术与词汇表投影相结合，利用目标词标记的子词聚合、非词汇掩码、logit 中心化和 Barlow Twins 去相关性等技术，使稀疏表示既保持高检索性能，又能自然揭示语义层级与词义关系。 核心技术包括：SPLADE 的词汇投影、目标 span pooling、sum‑pooling、非词汇掩码、logit 中心化、FLOPS 正则化、Barlow Twins 去相关性、CoSENT 排序损失，以及可选的词汇表限制和 WordNet 语义袋辅助。 训练与评估数据涵盖：31,914 对同形词对（MCL‑WiC 训练+银标对），MCL‑WiC 测试集、跨词根对、SemCor、XL‑WiC 12 语言、DWUG、WordNet 语义袋、以及少量的多语言训练扩展。 与 XL‑LEXEME 的对比显示，LexSPLADE 在同一 backbone 上的 WIC 以及跨词根判断均获得 0.7–3.6 点的提升，在多语言 MCL‑WiC 上经过少量继续训练后也超过了 XL‑LEXEME；此外，LexSPLADE 在词义聚类与语义变化评估中也优于或相当于现有稠密模型，且其稀疏表示在语义层级检索中更具解释性。 局限性主要体现在：以英语为主，缺乏多语言词汇表支持；训练数据规模与 XL‑LEXEME 不同，难以完全对等比较；解释性验证尚未通过人类评估；稀疏程度与 FLOPS 权重需要更系统的调参；语义变化检测仅基于聚类，未能覆盖意义扩展或收窄等细粒度变化。

---

## 497. A Historical Evaluation of Main Memory Acquisition across Two Generations of Hardware and Software

**arXiv ID:** 2612.14015 | [PDF](https://arxiv.org/pdf/2612.14015v1)

**作者:** Florian Ramming `[一作]` (Friedrich-Alexander-Universität Erlangen-Nürnberg), Felix Freiling `[通讯]` (Friedrich-Alexander-Universität Erlangen-Nürnberg)

**关键词:** `Cryptography and Security` `Benchmark`

对不同硬件与操作系统代际（DDR3/DDR4、Windows 7/10/11）下主存获取工具的长期实验与对比 首次将硬件演进、操作系统升级以及工具自身更新三因素纳入同一实验框架，并以原始 2016 研究的 atomicity 与 integrity delta 指标为基础，揭示各因素对内存快照质量的正负影响 使用自定义计数器载荷、atomicity/integrity delta 计算、统计检验（t‑test / Wilcoxon）以及 NVMe SSD 目标磁盘的高速写入技术 实验数据集：4 GB DDR3 与 DDR4 内存、Windows 7/10/11 系统、25 次采样的主存快照、包含 FTK Imager、DumpIt、WinPmem、Magnet RAM Capture 与 Belkasoft RAM Capturer 等工具版本 通过比较同一工具在仅改变硬件、OS 或工具版本时的 delta 变化，使用标准差、t‑test/Wilcoxon 检验显著性；结果显示硬件升级总体降低 delta（提升质量），OS 升级导致 delta 上升（质量下降），工具版本更新差异大，部分工具改善显著，部分工具恶化 局限性：atomicity 与 integrity delta 为粗粒度指标，未涵盖 DDR5、非 Windows 平台；实验仅使用 4 GB RAM；VBS 等虚拟化安全机制未完全控制；部分工具闭源导致难以深入分析导致质量变差的具体原因

---

## 498. EgoExoWM: Agent-Environment Factorization for World Models

**arXiv ID:** 2612.13857 | [PDF](https://arxiv.org/pdf/2612.13857v1)

**作者:** Raktim Gautam Goswami `[一作]`, Yann LeCun `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Autonomous Driving` `Transformer` `World Model` `Ordinary Differential Equation` `Time Series` `Sequential`

本文提出了一种将已知的代理（ego）动力学与环境交互模型分离的世界模型（EgoExoWM），通过使用最小化的解析代理模型来预测未来状态，再用这些状态条件化学习到的交互模型。 创新点在于将已知的代理动力学与未知的环境交互显式分离，显著降低了学习模型的参数量，同时提升了对代理参数变化的鲁棒性。 使用技术包括解析动力学的 ego 模型、基于 JEPA 的视觉编码器与因果 Transformer 的交互预测器、关键点条件化、动作恢复、MI 与 SIGReg 正则化等。 实验数据集包括 OGBench 的机器人操作任务、HighwayEnv 的 BEV 导航任务以及 DROID 与 Franka Panda 的真实机器人数据。 与 DINO-WM、LeWM、INTACT、AD-WM 等现有世界模型对比，EgoExoWM 在 OGBench 上平均提升 13% 成功率、在 HighwayEnv 上达 71% 成功率，同时仅使用约三分之一的预测器参数。 局限性在于对解析代理模型的依赖，若代理动力学未知或高度非线性则需重新学习；在更复杂多体或高频控制场景下的性能尚未验证。

---

## 499. MapLift: Multi-View Pointmap Prediction from Orthorectified Satellite Imagery

**arXiv ID:** 2612.14409 | [PDF](https://arxiv.org/pdf/2612.14409v1)

**作者:** Jingfeng Wang `[一作]` (Northwestern Polytechnical University), Yang Zhao `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Convolutional Neural Network` `Image` `Point Cloud`

无法获取论文具体内容，无法判断研究的具体工作 无法判断创新点 无法确定所使用的技术 无法确认使用的数据集 无法比较方法或评估性能 无法说明研究的局限性

---

## 500. When and What to Query in Robot Task Planning under Partial Observability

**arXiv ID:** 2612.14322 | [PDF](https://arxiv.org/pdf/2612.14322v1)

**作者:** Changmin Park `[一作]` (Sogang University), Changjoo Nam `[通讯]` (Sogang University)

**关键词:** `Robotics` `Robotic Intelligence` `Vision Language Model` `Reinforcement Learning` `Multimodality`

本文提出一种基于当前符号状态不确定性的机器人任务规划方法，自动决定何时询问外部信息以及询问哪些信息，利用信念置信度触发查询并通过期望熵减法选择查询事实。 创新点在于将信念不确定性（归一化熵）作为查询触发条件，并以期望熵减作为查询选择准则，避免了传统的合适度或奖励导向的查询策略，显著提升了任务成功率并减少查询次数。 技术包括符号POMDP建模、加权信念生成、归一化熵和期望熵减计算、POMCP在线规划、Vision‑Language模型（Gemma 4）与人类交互、以及基于MoveIt的机器人动作执行。 实验数据集为两个任务域——垃圾分类（Sort）与番茄采摘（Harvest），在仿真中进行200次oracle实验，物理机上进行40次VLM反馈和10次人类反馈实验。 与KnowNo、IntroPlan、POMCP‑Q等基线以及消融实验对比，方法在Sort和Harvest中分别实现100%和97.5%成功率，查询次数在大多数情况下低于基线，规划时间更短；阈值实验表明在τ≈0.8时能取得最佳成功率与查询成本平衡。 局限性包括假设外部回答总是正确，错误回答可能误导信念更新；MAP近似在查询后剔除其他可能状态，导致后续错误难以纠正；并且对阈值的敏感性需针对不同域调整。

---

## 501. Quasipolynomial Set Reconstruction from Nearest-Neighbor Queries

**arXiv ID:** 2612.13902 | [PDF](https://arxiv.org/pdf/2612.13902v1)

**作者:** Hadley Black `[一作]` (Baruch College, CUNY), Daniel Soriano `[通讯]` (Baruch College, CUNY)

**关键词:** `Data Structures and Algorithms`

论文提出了一种利用最近邻查询在布尔超立方体中重构隐藏点集的方法，并给出了多轮自适应与非自适应的查询上界与下界。 创新点在于引入“缩放”Lemma（zooming lemma）实现逐步细化网格，并通过多轮自适应显著将查询上界从先前的子指数级提升到几乎多项式（quasi‑polynomial）级别；同时给出第一个 Ω(n log n) 的全自适应下界。 主要技术包括：随机网格构造、超几何分布与二项分布的集中与反集中分析、Harris‑FKG 相关性论证、以及层级化的查询策略与层层缩小半径的迭代。 该研究为纯理论算法，没有使用具体数据集；所有结果均基于信息论与概率分析给出的渐近复杂度。 与已有的 exp(O(√d)) 查询算法相比，本文的多轮自适应算法在 d ≪ n 时达到 (nd)^{O(log d)} 的查询复杂度，远优于之前的指数级上界；非自适应方案在维度无关的情况下也可实现 4^n ln n 的查询量。 局限性包括：查询复杂度仍为准多项式，距离最优的多项式 (n polylog n) 或线性级别尚未实现；下界仅为 Ω(n log n)，与上界仍存在较大 gap；且方法依赖于理想化的最坏情况连结和随机化分析，实际实现与噪声模型未被探讨。

---

## 502. Pretraining Generalizable Optimizers for Constrained Multi-Objective Optimization

**arXiv ID:** 2612.15448 | [PDF](https://arxiv.org/pdf/2612.15448v1)

**作者:** Weibo Gao `[一作]`, Kay Chen Tan `[通讯]`

**关键词:** `Machine Learning` `Optimization` `Meta Learning` `Transformer` `Flow-based Model` `Auto Encoder` `Tabular` `Benchmark`

提出了一种统一的预训练优化器 UniCMO，用于在不同决策空间维度下解决受限多目标优化问题（CMOPs）。 创新点包括：①将搜索知识表述为条件种群生成；②设计维度无关、约束感知的搜索状态编码器；③引入可学习的进化先验与群组条件流匹配实现自适应候选生成；④采用两阶段训练（教师经验蒸馏 + 性能驱动策略细化）以及家族级教师选择。 技术细节：编码器-解码器架构、注意力机制、流匹配（conditional flow matching）、差分进化先验、群组软分配、LoRA 维度微调、梯度对齐分析、最优传输对齐。 数据集：PlatEMO benchmark families（CF、DAS-CMOP、MW、NCTP、ZXH-CF）用于训练与验证；C‑DTLZ、LIR‑CMOP、SDC 等 39 个 OOD 问题用于测试；每个模板采集 500 代轨迹，共 6,160 条轨迹。 与 10 种基线（CMOO、NSGA‑II、GDE3、SPEA2、MOEA/D‑DE、DE‑WS、jDE‑WS、AM、EvoTF 及 3 个教师）进行比较，使用 10,000 次函数评估；UniCMO 在同族与 OOD 评估中获得最高的超体积比（HV），在 8/8 维度组合中超过最佳教师，并在多维度下保持正的 HV 与较高的可行率（FR）和低约束违例（CV）。 局限性：对极高维度或复杂约束仍可能出现较大 CV；教师混合时梯度冲突导致学习瓶颈；模型训练与推理复杂度高，需大量轨迹数据；在某些维度下维度微调后性能略降，需要进一步自适应机制。

---

## 503. PartKey: Unlocking Part-Level 3D Generation in Structured-Latent Models via Attention Probing

**arXiv ID:** 2612.13905 | [PDF](https://arxiv.org/pdf/2612.13905v1)

**作者:** Hubert Kompanowski `[一作]` (Trinity College Dublin), Varun Jampani `[通讯]` (Arcade AI)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Stochastic Differential Equation` `Image` `Mesh`

在不使用任何 3D 部件标注的情况下，利用预训练的完整体 3D 生成器（如 TRELLIS.2）的跨注意力特征，通过轻量级部件探测器和原地部件完成器，将单张图像拆分为完整、可控的 3D 部件，并通过 2D 掩码或图像编辑实现细粒度的部件分解与连接控制。 创新点在于：① 发现预训练的结构化潜在 3D 生成器在跨注意力中天然具备部件分离能力；② 设计了只需 0.004% 参数、仅用程序化几何原件训练的两阶段探测器，能在冻结模型上实现高分辨率完整部件分割；③ 引入原地完成机制，利用冻结模型与同步全局参考，完成缺失内部几何而不需要额外训练；④ 通过 2D 先验实现任意粒度和连接方式的可控生成。 技术包括：结构化潜在 3D 生成器（TRELLIS.2）与 DINOv3 视觉编码器、跨注意力读出、两阶段轻量级探测器（注意力探测器与上采样探测器）、基于 SDEdit 的局部重置、对象参考的自注意力对齐、以及 2D 掩码/图像编辑引导。 主要使用了：程序化原件合成数据（3,000 个随机几何组合）训练探测器；PartVerse‑XL（100 个物体）和 PartObjaverse‑Tiny（200 个物体）作为标准 3D 部件评估基准；同时在真实世界图像上进行无监督泛化测试。 与八种使用 3D 部件监督的基线（包括 SegviGen、AutoPartGen、OmniPart+FullPart 等）进行对比。PartKey 在 PartVerse‑XL 上将部件 Chamfer 距离从 56.0 降低到 55.8（相比最优 77.0）并提升 Surface IoU；在 PartObjaverse‑Tiny 上 CD 从 77.8 进一步提升；整体在形状、纹理和视觉指标（LPIPS、CLIP）均达到或超过监督方法，且保持了冻结模型的开放世界泛化。 局限性包括：① 仍受限于底层生成器的几何/纹理缺陷；② 对完全遮挡的部件缺乏 2D 掩码，需多视角或交互式编辑；③ 生成的部件完整性有时与单一地面真值不一致，导致参考基准难以评估；④ 目前仅适用于单物体，尚未扩展到更大规模场景生成。

---

## 504. Network Composition of Local Neural Operators for Predicting Power System Dynamics Across Topologies

**arXiv ID:** 2612.14347 | [PDF](https://arxiv.org/pdf/2612.14347v1)

**作者:** Zongqi Hu `[一作]` (Iowa State University), Bai Cui `[通讯]` (Iowa State University)

**关键词:** `Machine Learning` `Supervised Fine-Tuning` `Ordinary Differential Equation` `Graph` `Time Series` `Physics Related`

使用 Newton 迭代和因果 DeepONet 组成局部算子，预测不同拓扑下的功率系统动态轨迹。 创新点在于：①将拓扑信息从算子学习中剥离，局部算子只依赖设备的本地输入；②通过 Newton 迭代实现算子与网络代数方程的精确耦合；③在不重新训练的情况下实现跨拓扑的泛化。 采用因果 DeepONet 训练局部设备算子（GFM IBR、数据中心负荷），同步发电机使用线性化模型或算子；利用 Newton 迭代求解电压/电流，构建全网动态响应。 使用 IEEE 9‑bus 与 IEEE 39‑bus 的仿真数据集，包含负荷变更、故障、线路切除等扰动，共计数百个训练、验证、测试样本。 与 GCN、GAT 等图学习方法在同一数据集上比较。实验表明本方法在电压、电流、转子角速度的 RMSE 上比 GCN/GAT 低约 10 倍，且在六种未见拓扑上提升 80% 以上，但每个案例求解时间较长（需多次 Newton 迭代）。 限制主要体现在：①求解速度慢（迭代计算），②对训练样本的依赖较强，局部算子在极端扰动或非线性更强的系统中可能表现欠佳；③同步发电机的线性化模型在大扰动下的准确性有限。

---

## 505. A Robust SI-Aware Hierarchical Phase-Only Codebook for mmWave ISAC Systems

**arXiv ID:** 2612.13956 | [PDF](https://arxiv.org/pdf/2612.13956v1)

**作者:** Ali Rezapour `[一作]` (Iran University of Science & Technology), Henk Wymeersch `[通讯]` (Chalmers University of Technology)

**通讯引用:** 29983 | [OpenAlex ID](https://openalex.org/A5033860704)

**关键词:** `Information Theory` `Physics Related`

设计了一种自干扰（SI）感知的分层相位编码码本（HCBSIR），用于毫米波单站式集成感知与通信（ISAC）系统中的粗细波束对准； 创新点在于：① 通过鲁棒交替优化与半正定松弛（AO–SDR）构造首层相位约束主干波束；② 利用旋转与扩宽生成多分辨率层级码本，避免为每个波束重新求解；③ 对所有旋转对实现SI约束的旋转感知版本与低成本旋转无关版本的比较； 采用的技术包括：相位仅模拟波束成形、半正定松弛（SDP）、高斯随机化与相位投影、旋转与扩宽方法、SQP相位微调、以及对SI不确定性的期望约束； 使用的仿真数据集：单用户单目标、LoS与多径信道、基于圆盘分布的SI通道误差模型，角度网格Q=512； 与传统DFT分层码本、CISSIR SI感知码本进行对比，结果显示HCBSIR在保持SI可接受的同时，显著降低波束搜索开销（约88%减少测量），提高通信频谱效率与目标检测概率； 局限性包括：仅在单用户/单目标、无杂波场景下验证；SI模型为球面波近似且无实际测量；相位分辨率假设为连续；对多用户、多目标及复杂环境的扩展仍待研究。

---

## 506. Clasp: Communication-Layer Address-Stable Pooling for Colocated RL Post-Training

**arXiv ID:** 2612.14743 | [PDF](https://arxiv.org/pdf/2612.14743v1)

**作者:** Ziqian Liu `[一作]` (University Of Hong Kong), Yiming Qiu `[通讯]` (University Of Hong Kong)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Reinforcement Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

开发了一套名为CLASP的通信内存虚拟化框架，能够在RL模型的rollout与训练阶段之间高效回收并重用GPU的通信缓冲区。 创新点在于：①将逻辑通信状态与物理资源解耦，使用虚拟池管理GPU内存、Peer映射和RDMA注册；②通过SuperSlab批量合并缓冲区并利用RNIC间接键实现一键恢复；③在不重建通信堆栈的前提下，保持地址与远程访问密钥，显著降低切换开销；④提供透明无侵入的用户空间实现。 使用了GPU虚拟内存(VMM)、RDMA Verbs、RNIC间接MKey/UMR、CUDA Graph、NCCL、DeepEP、slime以及SGLang等技术；核心算法包括虚拟池、SuperSlab合并、批量映射/注册、GPU–CPU重叠调度与多池同步融合。 在四个大规模MoE模型上评估：Qwen3-30B、GLM-4.5-106B、Qwen3.5-122B、Qwen3-235B；并在Qwen3.5-122B上跑单轮和多轮CoT、以及SGLang多轮Agent任务；数据集主要为大模型生成的对话/提示数据。 与三种基线（No-Offload、Upstream NCCL、Full Teardown）对比，CLASP在所有模型上都取得了1.18×–2.49×的端到端RL吞吐提升，能够回收95%以上的通信HBM，并将切换延迟降低至1.6s（比Full Teardown低21.8×），在大模型与长循环任务中尤为显著。 局限性包括：需要通信组在切换前完全quiesce；依赖RNIC支持间接MKey和UMR，难以直接迁移到不支持的网络；对新通信库的适配需要额外工作；在内存压力不大的场景下收益有限；在极高并发通信组数量时仍可能产生一定的同步与调度开销。

---

## 507. Not All Source Data Transfer Equally: In-Run Target-Conditioned Source Data Valuation and Reweighting for UDA Person Re-Identification

**arXiv ID:** 2612.14609 | [PDF](https://arxiv.org/pdf/2612.14609v1)

**作者:** Yujia Zhang `[一作]` (Beihang University), Hangyuan Yang `[通讯]` (Beihang University)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Retrieval` `Convolutional Neural Network` `Transformer` `Image`

本文提出 Dual-Utility Source Valuation (DUSV)，通过动态评估源域样本在目标域适应过程中的可靠性与贡献，从而实现源数据的智能重加权，以提升无监督域自适应行人重识别性能。 创新点在于（1）将源域可靠性与目标结构效益统一为双重能量（SDE 与 TSE）并在 identity‑camera 细粒度上评估；（2）设计 In‑Run Structural Response Estimation (ISRE) 在单次训练中实时估计源样本对目标结构的影响；（3）引入 Promote‑Retain‑Suppress (PRS) 机制将动态轨迹转换为可解释的权重，实现源回放与目标伪标签的协同优化。 主要技术包括：可微观测器（SDE/TSE）、梯度内点估计 (ISRE)、基于最近窗口的时间聚合、以及 prototype‑based 权重路由与重加权训练；整个框架保持在单一训练循环内完成，无需额外的再训练或梯度累积步骤。 使用了公开数据集 Market‑1501、MSMT17 与 CUHK03 的单源域自适应实验，覆盖多种主机网络（CNN、Transformer、Vision‑Language）。 与原始主机方法以及现有数据评估/重加权方法（如Meta‑Reweighting、Targeted Influence、Scalable Data Shapley）对比，DUSV 在多种转移方向上平均提升 mAP 最高 4.0 分、Rank‑1 最高 5.7 分，最显著的提升出现在 Market‑1501→MSMT17 转移中。 局限性包括：需要额外的观测器计算与梯度估计，导致训练时间增加约 1.9 倍；PRS 的阈值与历史长度等超参数对性能影响较大；目前仅在单源自适应场景下验证，尚未扩展至多源或跨任务的通用设置。

---

## 508. Gaze-Aware VLMs for Object Grounding in Human-Robot Interaction

**arXiv ID:** 2612.14553 | [PDF](https://arxiv.org/pdf/2612.14553v1)

**作者:** Kexin Liu `[一作]` (University of Pittsburgh), Na Du `[通讯]` (University of Pittsburgh)

**关键词:** `Robotics` `Robotic Intelligence` `Object Detection` `Transformer` `Vision Language Model` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text` `Time Series`

研究了如何将注视信息直接集成到视觉‑语言模型中，用于人机交互中的对象定位与属性推断； 提出了混合式注视集成策略，在保留原始视觉特征的同时只在目标关注帧中注视可视化，并通过任务专门的LoRA微调显著提升性能； 使用LLaVA-NeXT-Interleave-Qwen-7B、GPT‑4o、LSTM+XGBoost+MLP进行注视估计，利用Unity重建管线生成视觉输入，采用LoRA微调与混合注视权重； 基于Jia等人的交互数据集（30名参与者共2,407条交互，保留2,369条）以及在真实场景中采集的Pupil Neon、HTC Vive Tracker等设备的物理数据； 在三阶段评估中，Stage 1对18种设计配置进行交叉实验，Stage 2通过混合设计实现所有属性问题均衡提升，Stage 3在真实物理数据上，LoRA微调模型相较基线提升多达≈30%（以局部位置准确率为例），整体在大部分问题类型上与虚拟环境相当； 局限性包括：对颜色和全局位置的 sim‑to‑real 差距仍较大，依赖于精确的重建视觉质量，对多样化场景和不同注视行为的泛化尚不充分，且注视可视化在某些属性推断中仍可能干扰；

---

## 509. Short Propositions with Long Proofs, or Short Types with Long Programs in Martin-Löf Type Theory

**arXiv ID:** 2612.14016 | [PDF](https://arxiv.org/pdf/2612.14016v1)

**作者:** Yoshihiro Maruyama `[一作]` (Kyoto University), Kiyoshi Seya `[通讯]` (Nagoya University)

**关键词:** `Logic in Computer Science`

在强归纳型理论框架下构造了长度极短但其证明或实现需要超出给定字节预算的命题或类型。 证明了在读者预算内可表达的命题，其最短证明、实现程序或对应函数实现长度可被迫大于预算，且该结论对任意可计算的增长函数成立。 采用对角线构造、Hamming 距离分析、外部 oracle 预测模型、依赖式和子单子类型等技术，利用 Martin‑Löf 体系的 Curry‑Howard 对应。 论文未使用传统实验数据集，而是构造可在元理论中有效计算的二进制序列与机器；数据均为理论构造的例子。 比较方法通过理论证明给出下界；与常规程序/证明长度下界（如 2^H、n^2 等）相比，展示了在固定读者预算下实现/证明长度可以被强制指数或更高增长。 局限性在于构造依赖于可计算函数，且在实践中需要 AI 系统来生成或检查长证明；理论结果不直接给出具体实现或效率评估。

---

## 510. MT-RWM: A Multi-Terrain Robotic World Model for Sample-Efficient Training of Quadrupedal Locomotion Policies

**arXiv ID:** 2612.14899 | [PDF](https://arxiv.org/pdf/2612.14899v1)

**作者:** Yifan Liu `[一作]` (South China University of Technology), Yang Cong `[通讯]` (South China University of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `World Model` `Auto Encoder` `Time Series` `Sequential` `Multimodality`

本文提出并实现了一种多地形机器人世界模型（MT‑RWM），并基于此训练了能够在多样地形下进行本体感知行走的四足机器人策略，显著减少对物理仿真的交互次数。 创新点包括：①引入VAE编码的地形几何表示；②设计动作查询Transformer主模型（AQPWM）和局部修正器（WMLC）以提高状态预测精度；③构建教师‑学生框架，在MT‑RWM上完成策略的自监督学习，从而在仅4M仿真步数下获得与200M PPO相媲美甚至更优的性能。 主要技术手段为变分自编码器（VAE）、因果Transformer+动作查询解码器、投影修正器（WMLC）、PPO强化学习、教师‑学生迁移学习以及机器人世界模型（RWM）与Dreamer等先前工作。 数据来源包括：在Isaac Lab中生成的粗糙地形、箱子、斜坡、台阶等合成地形；用于VAE预训练的离线地形高度图；以及在户外六种地形（平地、草地、上下台阶、坡道、长距离跨地形）中收集的真实机器人实验数据。 实验通过与RWM、Dreamer RSSM、TD‑MPC2以及PPO（4M、200M）等基线进行对比。MT‑RWM在状态预测误差上最低，在仿真中仅需4M交互即可达到或超过200M PPO的奖励；在真实机器人上，MT‑RWM在各地形的速度跟踪误差均低于200M PPO，并成功完成长距离跨地形任务。 局限性在于：①对负载变化的适应性不足；②局部修正器对非凸约束的近似可能影响极端接触情况；③仅依赖本体感知，未充分利用视觉、深度等多模态信息；④训练仍需相对较多的仿真数据，且模型对新的未知地形泛化仍有待提升。

---

## 511. DuplexWorld-Omni: Live benchmarking of full-duplex audio-visual agents on everyday tasks

**arXiv ID:** 2612.14354 | [PDF](https://arxiv.org/pdf/2612.14354v1)

**作者:** Aryan Vijay Bhosale `[一作]` (University of Maryland), Dinesh Manocha `[通讯]` (University of Maryland)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Autonomous Driving` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Audio` `Video` `Text` `Multimodality` `Benchmark`

提出了 DuplexWorld-Omni 这一基准，包含 360 个任务、1,080 个阶段和 1,080 个音视频线索，覆盖电脑使用、智能家居、Minecraft、行人导航和汽车驾驶等 5 个模拟环境，用于评估音视频感知、全双工对话与工具调用在闭环实时场景中的协同能力。 创新点在于：①把音视频感知、对话与工具使用三者统一在同一任务中；②任务设计包含多阶段操作与多种音视频线索，确保评测能捕捉交互中的注意力与行动；③采用实时仿真与用户模拟，实现闭环环境反馈；④提供统一评测框架和指标，填补现有基准缺失的全双工音视频闭环测试。 技术手段包括：基于 AI2-THOR、MineStudio、OpenStreetMap、MetaDrive 等构建 5 个仿真环境；使用 GPT‑6 Astra 作为后端推理模型；集成 ASR、TTS、视觉理解、工具调用和回声检测模块；构建双向对话引擎（τ‑Voice 之类的架构）；通过 GPT‑6 Luna 与 ElevenLabs 生成模拟用户；评估脚本使用代码检查、工具调用记录与 LLM 评判相结合。 使用的数据集：360 个任务的音视频流（约 1,133 小时），每个任务包含 3 阶段和 3 条线索；任务来源包括 OSWorld、AI2-THOR、MineStudio、OpenStreetMap、MetaDrive；仿真用户生成的对话文本；工具调用日志与环境状态快照。 比较方法：对照开源与闭源的两类基线（开源全双工、闭源全双工、级联模式、无视听或无视觉 ablation）；评估指标包括阶段完成率 S≥k、任务成功率 p_task、线索处理准确率、全双工对话指标（TOR@2、延迟、UTMOSv2）。结果显示，最优闭源级联基线在单轮完成率约 31.7%，但在视觉线索处理、低难度任务和多模态协同方面仍显不足；整体性能仍处于探索阶段。 局限性：①评测仅基于模拟环境，真实世界迁移性未知；②模型普遍倾向于不行动，导致视觉与音频线索处理率低；③在高难度任务上成功率显著下降，表明多模态感知与工具调用仍需提升；④全双工系统的语音延迟与自然度仍有提升空间；⑤缺乏对长时交互中记忆与策略调整的深入评估。

---

## 512. WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales

**arXiv ID:** 2612.15097 | [PDF](https://arxiv.org/pdf/2612.15097v1)

**作者:** Junjie Zhou `[一作]` (Tencent Inc.), Jing Lyu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Retrieval` `Knowledge Distillation` `Computational Efficiency` `Transformer` `Mixture of Experts` `Contrastive Learning` `Image` `Video` `Text` `Audio` `Multimodality`

本文提出了 WeMM-Embedding-Omni，一套能够将文本、图像、音频和视频统一映射到同一嵌入空间的全模态嵌入模型系列。 创新点在于：①在 WeMM-Video 大模型之上构建异构输入序列化方案；②采用三阶段训练（大规模全模态对齐 → 教师蒸馏 → 联合适配）实现多任务和多模态的精细化学习；③引入多向量匹配和闭集决策扩展，使同一 bi‑encoder 同时支持向量检索和候选选择；④支持 Mix‑of‑Experts 与 Matryoshka Representation Learning（多维度裁剪），兼顾高效与可扩展。 技术实现包括 Whisper‑based 音频编码器 + Q‑Former、因果 Transformer 作为统一 backbone、Mixture‑of‑Experts (MoE)、Matryoshka Representation Learning (MRL)、InfoNCE / CoSENT 对比学习、KL 蒸馏、多教师蒸馏、token 插入多向量匹配、闭集决策的候选‑向量表示等。 数据来源覆盖：扩展的 WeMM-Video 语料（语音、音乐、环境声、音频–视觉对齐），MAEB、MVEB、MMEB‑v3、MTEB、MIEB‑lite 等公开基准，以及内部 WeChat 115 任务的 vision‑language 与 audio‑centric 子集。 与公开基线（EmbeddingGemma 2、Qwen3‑VL‑Embedding、Ovis‑Omni‑Embedding、Gemini Embedding 2 等）以及内部对手比较，WeMM-Embedding-Omni 在 MMEB‑v3、MAEB、MVEB、MTEB、MIEB‑lite 以及 Decision Index 上均取得 SOTA；35B‑A3B 版本在 MMEB‑v3 上得分 65.4、MAEB 67.0、MVEB 71.3，内部任务的平均提升也超过 10 分。 局限性包括：①对极大规模模型（如 35B‑A3B）仍需高算力与显存；②在纯文本或高分辨率视觉任务上略逊于专门的文本/视觉模型；③闭集决策仍不如单塔专用模型在复杂推理上表现优异；④音频与视频对齐的质量受原始数据噪声影响，需要进一步提升标注精度。

---

## 513. 2D Gaussian Splatting for Semantic Segmentation via Discrete-to-Continuous Representation toward Boundary-Preserving Feature Upsampling

**arXiv ID:** 2612.13794 | [PDF](https://arxiv.org/pdf/2612.13794v1)

**作者:** Gaocheng Zhang `[一作]`, Chunhua Shen `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Gaussian Splatting` `Image`

提出 GSSeg 框架，将离散特征通过 2D 高斯喷射转换为连续高斯场，实现语义分割。 创新点在于：① 用 2D Gaussian Splatting 构建连续特征中间表示；② 交叉层全局扫描（CLAGS）利用 SSM 进行跨尺度细节恢复；③ 基于分辨率偏差估计的空间不确定性重采样，精准补偿高频信息；④ 采用高斯 RBF 近似的核初始化策略保证训练稳定。 主要技术包括 2D Gaussian Splatting、状态空间模型（SSM）、Gumbel‑Softmax 生成自适应核权重、可学习高斯核库、分辨率偏差估计（RBE）与偏移估计器、以及高斯核初始化策略。 实验数据集涵盖 Cityscapes、ADE20K、COCO‑Stuff 与高分辨率、matting 级别的新型数据集 MaSS13K。 与 Mask2Former、FreqFusion 等多种主流方法比较，mIoU 在 Cityscapes 提升约 1.8 点，ADE20K 提升 2.8 点，BIoU 与 BF‑score 亦显著提升，尤其在边界精度方面取得领先。 局限性包括：固定大小的高斯核库扩展性有限；高频细节重采样仍有误差，导致某些情况下 mIoU 略有下降；在纹理丰富区域可能出现细碎片化。

---

## 514. RadTrace: Probing Medical Visual Reasoning Across Space and Time

**arXiv ID:** 2612.14094 | [PDF](https://arxiv.org/pdf/2612.14094v1)

**作者:** Benlu Wang `[一作]`, Zonghai Yao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Benchmark` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Biomedical Data`

构建了 RadTrace 纵向案例基准，结合诊断与独立影像解读问题，评估完整案例准确率（CCA）并对答案一致性进行审计。 创新点在于将诊断与多时间点、不同视角的解读合并为单一案例评估，提出完整性与一致性双重指标，并引入跨答案冲突审计机制。 采用大语言模型生成问题与参考答案、使用字段评分与文本审计算法、以及图像预算实验来评估模型表现。 使用来自 Radiopaedia 的 1,000 条公开教学病例，包含 2,602 个解读问题、10,705 个必答字段，覆盖 322 个 ICD‑10 诊断类别。 通过 33 个模型配置（包括 GPT、Claude、Gemini、DeepSeek、Qwen 等）进行比较；诊断准确率最高达 89.6%，但 CCA 仅 56.4%，显示诊断与完整解读之间存在 33–56 个百分点的差距；图像预算提升 CCA 效果有限。 局限在于仅使用公开教学案例，训练数据未知，图像输入被 85 张限制，审计依赖源文本与元数据，且医生评估样本有限，尚未验证在临床实际环境中的泛化能力。

---

## 515. How Does AI-Empowered Socratic Questioning Influence Students' Trust and Reliance?

**arXiv ID:** 2612.14610 | [PDF](https://arxiv.org/pdf/2612.14610v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction`

---

## 516. PCD: Reference-Free Detection of Impactful Hallucinations in Super-Resolved MRI

**arXiv ID:** 2612.14903 | [PDF](https://arxiv.org/pdf/2612.14903v1)

**作者:** Jaivardhan Biyani `[一作]`, Vadivu G `[通讯]` (SRM Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Anomaly Detection` `Diffusion model` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

提出一种无参考图像的检测方法，用后验样本验证超分辨率图像的诊断可靠性。 创新点在于利用条件扩散模型生成与测量数据一致的多样后验图像，比较诊断结果以检测无参考的“幻觉”错误。 采用扩散模型生成后验样本，数据一致性修正，Jensen–Shannon 散度评估，和分层分布式校准。 使用脑肿瘤切片 (FS-P5)、Medical Segmentation Decathlon (MSD) 脑肿瘤、fastMRI+ 膝关节 (meniscus tear) 原始 k‑space 数据集。 与置信度、TTA 方差、集成、像素方差、任务 conformal 与马氏距离等六大基线比较，在三项实验中 AUROC 提升约 0.05–0.06，10% 假警率下捕获 55–96% 的 SR 错误。 局限包括后验样本相似度不足导致部分错误未检测，对扫描参数的假设敏感，未考虑噪声与多线圈数据，以及仅在单线圈脑 k‑space 模拟中评估。

---

## 517. GeoAct: Explicit Geometric Action Decoding for Vision-Language-Action Models

**arXiv ID:** 2612.14599 | [PDF](https://arxiv.org/pdf/2612.14599v1)

**作者:** Jiahui Zhang `[一作]`, Pan Li `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Flow-based Model` `Image` `Video` `Multimodality`

提出了GeoAct框架，结合目标选择（TTS）与显式几何动作解码（GAD），实现基于交互目标相对位置的机器人动作生成。 通过将交互目标的相对位置直接用于动作解码，突破传统VLA模型需隐式学习视觉位置与运动映射的限制，显著提升轻量级模型在目标对齐和变化适应方面的表现。 采用预训练视觉语言模型（SmolVLA）作为基座，利用多尺度CNN热图进行目标定位，利用相对方向与相机几何实现GAD，并用flow‑matching和几何损失进行训练。 在LIBERO、LIBERO‑Plus、Meta‑World MT50以及真实UR5机器人实验数据集上进行评估。 与SmolVLA、OpenVLA、π_0等基线比较，GeoAct在LIBERO平均成功率达96%，在LIBERO‑Plus和Meta‑World MT50中均实现最高整体成功率（87.8%），并在真实机器人任务中表现出最佳的稳健性与适应性。 当目标被遮挡或检测失误导致候选集合变化时，可能误导运动方向；缺乏对抓取/放置失败的纠错、重抓与反馈机制，需进一步提升目标跟踪与位置修正能力。

---

## 518. LoFA-T2T2M: Language-only Format Alignment for Controllable Text-to-Motion Generation

**arXiv ID:** 2612.14280 | [PDF](https://arxiv.org/pdf/2612.14280v1)

**作者:** Yifei Zhu `[一作]` `[通讯]` (Tencent), Yifei Zhu (Tencent)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Transformer` `Large Language Model` `Diffusion model` `Chain-of-Thought` `Text` `Sequential` `Multimodality`

将文本到动作生成转化为语言到语言的推理任务，使用可编辑的动作语言生成运动脚本再通过扩散模型合成连续运动。 提出了思考‑规划‑执行的三阶段框架以及可读可编辑的16维动作语言和桥接网络，解决了黑盒VAE缺乏可解释性与编辑性的缺陷。 利用LLM（Qwen3）进行思考与动作语言生成，扩散模型结合Mamba与Transformer‑in‑frame、桥接网络、残差多模态融合实现物理逼真运动生成。 在HumanML3D和KIT‑ML两个公开文本‑动作数据集上进行训练与评估。 与CoMo、MotionGPT、MG‑MotionLLM等前沿方法对比，LoFA‑T2T2M在FID 0.143、R‑Precision 0.798、多样性 9.742 等指标上均优于竞争者，且在编辑任务上表现更好。 依赖LLM生成思考文本容易产生漂移，动作语言维度仍有限，且跨域场景对环境几何的处理不足。

---

## 519. UnifiedKV: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving

**arXiv ID:** 2612.15197 | [PDF](https://arxiv.org/pdf/2612.15197v1)

**作者:** Jiazhi Mi `[一作]` (Hong Kong University of Science and Technology), Song Guo `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

UnifiedKV提出了跨阶段KV管理系统，将prefill和decode阶段的KV存储通过NVLink共享HBM池化，提升长上下文稀疏LLM的推理吞吐量。 创新点在于：①在同一NVLink域内将prefill GPU的冷KV与decode GPU的热KV进行动态迁移；②引入每层独立的KV块表，解决跨层热度不匹配导致的内存浪费；③设计容量感知调度器避免HBM饱和；④实现双粒度KV缓存与重叠的NVLink检索，既降低带宽放大，又避免元数据膨胀。 主要技术包括：跨层KV块管理、容量感知请求调度、热度门控的块级晋升与token级拉取、NVLink Switch多播拉取核以及局部注意力与远程KV检索的重叠执行。 实验使用Claude Code代理式工作负载（AgentX）中的长上下文agentic推理数据，模型涵盖DeepSeek‑V3.2、GLM‑5.1与Mistral‑Large‑4三款稀疏注意力LLM。 在32个NVIDIA H20‑3e GPU的2P2D部署下，UnifiedKV相较于vLLM‑DP8提升了1.49–1.77倍的SLO约束好吞吐；相对HiSparse提升1.51–1.70倍；相对未池化的vLLM‑TP4提升1.62–2.22倍。 局限性包括：需要prefill与decode GPU位于同一NVLink域；每层独立KV块表增加元数据管理复杂度；双粒度缓存与token缓冲的实现对内存和代码复杂度有额外负担；在多节点大规模部署时可能受限于NVLink拓扑和跨机NVLink互联的带宽。

---

## 520. Leaving a Trait With TraitMark: Semantic Post-Hoc Text Watermarking

**arXiv ID:** 2612.14891 | [PDF](https://arxiv.org/pdf/2612.14891v1)

**作者:** Janek Bevendorff `[一作]` (Bauhaus-Universitaet Weimar), Benno Stein `[通讯]` (Bauhaus-Universitaet Weimar)

**关键词:** `Computation and Language` `Safty and Privacy` `Contrastive Learning` `Text`

提出了一种新型语义后置文本水印算法TraitMark，用以标记已有文本而非仅标记生成文本； 创新点在于结合无训练的随机傅里叶特征种子与对比评分函数，能够在保持文本质量的前提下实现高检测率与良好p值校准； 技术上采用句子级别同义句候选生成、句子嵌入（E），三种种子函数（位置、LSH、傅里叶）与两种评分（普通、对比），并实现动态对齐与Monte Carlo p值校准； 使用多元语料库评估，包括200篇美国新闻稿、Brown语料、Project Gutenberg章节、OpenWebText与18,321条粉丝小说，覆盖不同长度与风格； 与PostMark、SemStamp、SemField等后置/伪后置水印对比，TraitMark在10条同义句候选下的对比傅里叶配置达到90%以上的检测率、FPR≤1%，文本长度几乎不变，且在多种攻击下仍保持较高鲁棒性； 局限性包括仅在英语文本上评估、对同义句生成质量的依赖、对傅里叶种子假设独立性导致的p值偏差、以及Monte Carlo采样对多文本普适性的不足。

---

## 521. Automated Arabic Employment Contract Compliance Review under the Saudi Labor Law: The AraEmpCont Dataset and a Comparison of Fine-Tuning, RAG, and Hybrid LLM Approaches

**arXiv ID:** 2612.14920 | [PDF](https://arxiv.org/pdf/2612.14920v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 522. Separating Route Choice from Feasibility in Graph-Constrained Path Prediction

**arXiv ID:** 2612.14134 | [PDF](https://arxiv.org/pdf/2612.14134v1)

**作者:** William Guan `[一作]` (Princeton University), Jürgen Hackl `[通讯]` (Princeton University)

**关键词:** `Machine Learning` `Autonomous Driving` `Optimization` `Transformer` `Graph Neural Network` `Graph` `Time Series`

研究了在图约束路径预测中使用硬可行性掩码对模型训练与解码的影响，探讨了掩码训练与全词汇训练在可行性识别与条件选择上的差异。 提出将训练目标与解码约束分离的设计原则，证明硬掩码仅优化条件选择而不学习输出空间可行性；通过图无关参考模型和梯度分析明确了这一机制。 使用Transformer、GATv2、二阶De Bruijn图神经网络等模型，并引入全词汇交叉熵、软掩码、结构预训练等技术。 在三条交通网络数据集上实验：细化的Suiso Falls（1,810节点）、济南（8,908节点）和深圳（11,933节点）轨迹数据。 对照训练目标×解码约束的全因子实验，报告受限解码下的准确率、无约束解码下的不合法比例、邻接AUC、以及自回归生成的F1和有效到达率。结果显示，掩码训练在受限解码下准确率最高，但在无约束解码下几乎100%预测不合法；全词汇训练在无约束解码下准确率显著提升，且不合法率仅为3–40%，受限解码下准确率略低。 局限性包括：评估仅关注输出空间的可行性识别，无法保证隐藏层包含完整拓扑信息；学习的可行性关系主要反映训练轨迹中的转移，而非恢复所有网络边；实验仅在交通网络中验证，结果对其他类型图的普适性需进一步研究。

---

## 523. Geometry-Aware 3D Scene Graphs for Occlusion Reasoning in Agricultural Robotics

**arXiv ID:** 2612.15420 | [PDF](https://arxiv.org/pdf/2612.15420v1)

**作者:** Aurora Rossi `[一作]` (University of Bonn), Maren Bennewitz `[通讯]` (University of Bonn)

**关键词:** `Robotics` `Robotic Intelligence` `Agriculture Related` `Graph Neural Network` `Point Cloud`

研究了果蔬植株的视角选择与遮挡推理问题，提出了一种几何感知的 3D 场景图模型，利用线性投影加叶子自注意力实现可解释且旋转不变的遮挡预测与叶片排序。 创新点包括：① 将植物几何表达改为以果实为中心的参考框架，显式保证旋转不变性和等变性；② 发现 GNN 结构对叶片排序可被极简化为线性投影与自注意力，显著降低模型复杂度；③ 在合成甜椒训练后实现零样本迁移至番茄和玉米，性能优于现有 SG‑DOR。 使用的技术包括：Vector Neuron (VN) 编码器、PointNet++ 编码器、线性投影、叶子自注意力机制、旋转不变的果实参考框架、ResGINE 与 Axial EGNN 图网络、旋转增强训练。 数据集：合成甜椒点云数据集（640 训练 / 160 验证）以及 Crops3D 实际番茄与玉米点云。 对比方法：与 SG‑DOR 及其旋转增强版比较，在旋转、零样本迁移以及迭代视角选择任务中，模型在 NDCG@3、Dir F1、Edge F1 上均表现更好；线性模型在所有评测场景中都能接近或超越 GNN 结构；在迭代视角选择中成功率超过 96%。 局限性：对重力估计误差敏感；依赖分割精度；对完全自动闭环感知‑动作系统的鲁棒性尚待验证；在更复杂或高度非对称的植株场景中，简单的图结构可能不足以捕捉全部交互。

---

## 524. Quasipolynomial-size Private Simultaneous Messages, Improved PIR and LDC

**arXiv ID:** 2612.15483 | [PDF](https://arxiv.org/pdf/2612.15483v1)

**作者:** Marshall Ball `[一作]` (New York University), Morgan Prior `[通讯]` (Tufts University)

**关键词:** `Cryptography and Security` `Safty and Privacy`

本文提出了一种多方私有同步消息（PSM）协议，证明任意函数在每方仅持有单比特输入时，通信与随机性均可控制在 n^O(log n) 级别。 创新点在于通过将函数拆分为均匀前缀函数与低次数修正项，显著降低通信/随机性开销，进而实现更高效的多服务器私有信息检索（PIR）和局部可解码码（LDC）。 核心技术包括分解随机编码（DRE）/信息理论加密方案的构造、均匀前缀拆分、低次数多项式校正，以及对称 PIR、分布式点函数等的适配。 该工作为理论分析，无使用实验数据集。 与之前的 O(n^3 2^{n/2}) 或 2^O(√(logN loglogN)) 等上界相比，本文的协议在通信量上实现了 2^O((loglog N)^2)（PIR）和 2^{2^O((loglog N)^2)}（LDC）的显著改进。 限制包括：结果仍以理论证明为主，未给出可直接实现的实现；依赖 LLM 生成与迭代改写，缺乏完整的自动化验证；论文结构仍待进一步完善。

---

## 525. Time-Domain Similarity Search on a Reconfigurable CAM with Latch-Based Top-1 and Fixed-Radius Selection

**arXiv ID:** 2612.15449 | [PDF](https://arxiv.org/pdf/2612.15449v1)

**作者:** Md Mizanur Rahaman Nayan `[一作]` (Georgia Institute of Technology), Azad J Naeemi `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Retrieval` `Computational Efficiency` `Image`

提出一种在可重构CAM上进行时间域相似度搜索的完整架构，能够直接从匹配线放电时间中获得最近邻并支持固定半径检索。 创新点在于：1）稀疏可重构块互连大幅降低传输门数量；2）使用触发级敏感锁存器实现单次锁存的时间域top‑1选择；3）计数控制的锁存窗口实现无额外硬件的固定半径检索。 采用可重构块互连的传输门、匹配线放电时间编码、触发级敏感锁存器、计数器控制的锁存窗口和20 GHz计数时钟。 使用MobileNetV2特征的LSH哈希编码，评测数据集包括CIFAR‑10、CIFAR‑100、Fashion‑MNIST和语言识别数据集LANG。 与传统的WTA树、并行WTA和ADC+树基准相比，本设计面积缩小约17–30×、能耗降低5.8–7.3×、延迟快8–13×，能耗-延迟积提升46–129×，准确率在CIFAR‑10上达到99%，在CIFAR‑100上82.5%。 受限于锁存窗口的时钟分辨率（50 ps），在类数多或哈希长度长时，顶层相似度差距缩小导致top‑1准确率下降；同时需要高频计数器和精确的匹配线放电模型。

---

## 526. DUO: Detailing Unknown Objects via Active Mapping on Online Semantic Gaussian Splatting

**arXiv ID:** 2612.14840 | [PDF](https://arxiv.org/pdf/2612.14840v1)

**作者:** Valerio Spagnoli `[一作]` (Sapienza University of Rome), Luca Di Giammarino `[通讯]` (Sapienza University of Rome)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Transformer` `Gaussian Splatting` `Simultaneous Localization and Mapping` `Image`

提出一种面向对象的主动映射框架，在在线语义3D高斯光栅化（3DGS）地图上实时规划摄像机路径，目标是对未知室内场景中的每个对象进行细粒度重建，同时保持场景整体质量。 创新点包括：① 用渲染的3DGS高斯来评估每个候选视角的增益，计算值基于每个表面在未完成对象类中的“剩余信息”；② 引入三类自适应信号（发现、覆盖、对象）并将其值绘制到高斯上进行快速评分；③ 设计基于对象类完成度的停止规则；④ 提出对象级评估协议，提供专门围绕每个对象的测试视角。 核心技术有：3D Gaussian Splatting（3DGS）作为几何与光照表示；OneFormer语义分割用于在线语义标注；基于深度的体素规划状态，用于追踪观测方向与距离；Gaussian绘制与渲染实现快速视角评估；自定义对象、覆盖、发现信号与动态打开/关闭对象类；地图后期精细化优化。 在两个公开室内数据集上验证：Replica（8个场景）和Matterport3D（5个房屋）。使用Habitat渲染的1200×680 RGB‑D图像，统一使用同一OneFormer分割模型。 与State‑of‑the‑Art的ActiveSGM、ActiveGAMER以及被动SLAM SGS‑SLAM、ReplicaSLAM等进行对比。实验显示：在Replica上仅使用约1/3视角即可达到或超过ActiveSGM的PSNR、mIoU和对象完整率；在Matterport3D上使用60%视角也显著提升场景PSNR、对象深度误差和物体数量。整体运行时间更短，显存占用降低。 主要限制：假设已知精确位姿和无噪声深度；使用封闭词表的OneFormer，无法处理开放词表或未知类别；对大规模场景的渲染与信号评估仍存在计算负荷；在多目标或极端光照环境下的泛化能力待验证。

---

## 527. KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning

**arXiv ID:** 2612.13730 | [PDF](https://arxiv.org/pdf/2612.13730v1)

**作者:** Peilin Li `[一作]` (Tsinghua University), Mingxing Zhang `[通讯]` (Tsinghua University)

**通讯引用:** 3576 | [OpenAlex ID](https://openalex.org/A5065660009)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Mixture of Experts` `Text`

提出KT-FT系统，实现对万亿参数稀疏Mixture‑of‑Experts（MoE）模型在CPU/GPU异构平台上的高效LoRA微调，消除PCIe带宽瓶颈、内存碎片化和专家调度失衡； 核心创新在于三项技术：语义感知主动内存布局引擎、抗偏差的动态线程调度以及利用残余GPU显存的LoRA Expert共享适配路径； 技术细节包括：CPU AMX加速的内存池、VNNI/转置VNNI格式的预处理管线、微任务拆分与工作窃取调度、GPU-CPU协同的LoRA Expert实现； 实验采用DeepSeek‑V3.1‑671B、Qwen系列（QW‑35、QW‑30）等SOTA MoE模型，并使用CoSer、BeyondDialogue、Llemr等领域自适应数据集； 对比ZeRO‑Offload、APTMoE以及AMX‑加速的PyTorch基线，KT-FT在不同上下文长度下提升4–16倍吞吐率，支持128K token上下文，完成10GB VRAM下的671B模型微调； 局限性包括：仍需双卡或多卡支持，CPU内存管理复杂度高，LoRA Expert在极低显存环境下可用空间有限，且在极大模型规模下仍需进一步优化跨设备同步和内存碎片化。

---

## 528. Principal Policy Refinement

**arXiv ID:** 2612.14365 | [PDF](https://arxiv.org/pdf/2612.14365v1)

**作者:** Inkyu Jang `[一作]` (University of California, Berkeley), Claire Tomlin `[通讯]` (University of California, Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Sequential`

提出了Principal Policy Refinement（PPR）框架，利用可调缩放因子的残差策略在不重新训练的情况下对预训练机器人策略进行可控改进； 创新点在于把策略对价值的线性敏感度算子主右奇异函数作为校正方向，既实现局部最优改进效率，又可通过缩放因子在部署时调节干预幅度； 采用线性敏感度分析、Neural SVD求主奇异模式、神经网络逼近校正与价值函数、残差策略学习以及奖励重构技术； 使用预训练策略生成的轨迹数据，实验涵盖仿真中的四足行走、类人舞蹈以及硬件中的LEAP手抓取； 与在线残差RL（PPO）和离线残差RL（IQL）对比，PPR在小干预量下改进效率更高，整体性能与在线残差RL相当，且保持原任务表现； 局限性包括对轨迹覆盖度敏感，主方向在大干预时非线性效应显著；多目标调节时可能互相干扰；对于确定性策略需要额外噪声采样来估计敏感度。

---

## 529. Preserving Task Principles in Recursive Self-Play

**arXiv ID:** 2612.14114 | [PDF](https://arxiv.org/pdf/2612.14114v1)

**作者:** Runsheng Yu `[一作]` (Lionrock AI Lab), Tao Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

通过递归自我对弈改进语言模型，同时引入保留机制以维持任务原则，提出Retention‑Guided Self‑Play（RGSP）框架。 引入动态参考库与梯度投影约束以防止“原则遗忘”，将参考NLL作为一阶约束，结合Questioner生成的任务参考与保留。 递归自我对弈、Questioner/Solver双模型、Group Relative Policy Optimization (GRPO)、Negative Log‑Likelihood (NLL) 保留约束、A‑GEM风格梯度投影、动态参考库刷新。 API‑Bank（工具调用）、ZebraLogic（逻辑推理）、MATH/DeepMath（数学推理）等数据集。 与基线Base和Skill Self‑Play比较；在API‑Bank、ZebraLogic、MATH/DeepMath上均取得显著提升，例如Qwen API‑Bank准确率提升4.6个百分点，ZebraLogic大题提升8.38点，BFCL调用协议符合率提升8.12点。 仍需人工检查生成的参考任务，更新频率与模型规模相关；梯度投影偶尔未激活；未评估长文本或对话场景下的原则保持效果；与更大规模模型的可扩展性待验证。

---

## 530. Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations

**arXiv ID:** 2612.13810 | [PDF](https://arxiv.org/pdf/2612.13810v1)

**作者:** Weijie Zhou `[一作]` (Tencent), Zhengyou Zhang `[通讯]` (Tencent)

**通讯引用:** 33367 | [OpenAlex ID](https://openalex.org/A5058849717)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Mixture of Experts` `Flow-based Model` `Agentic AI` `Multimodality` `Time Series`

提出了一种分层体现在位架构（Hy‑Embodied‑Apexio‑1.0），将按需认知层与始终在线感知‑动作‑预测核心分离，支持机器人在开放环境中持续自主执行、等待和重新规划。 创新点在于：①通过顶部委托与底部事件驱动的双向契约，将任务目标缓存在认知层之外，避免控制循环中的计算浪费；②在单一潜在空间 Mixture‑of‑Transformers 结构中分解为无目标感知、目标条件动作与进度估计、以及目标隔离的后果预测三大专家；③跨体现预训练共计30.6k小时的数据混合，提升了模型在不同机器人与人类场景下的泛化与稳健性。 使用的关键技术包括：隐式 Mixture‑of‑Transformers（MoT）骨干、条件流匹配（flow‑matching）训练、分层模块化（Cognition‑Sys1/2、Perception‑Action‑Prediction 3‑专家）、预测误差与进度触发器、以及与外部低层控制器的无缝集成。 数据集来源涵盖17个源，包括8个真实机器人操控集（AgiBot、X‑Trainer等）、6个仿真数据集和3个基于 UMI 的人类操作数据，总计约30.6k小时有效训练时间。 与固定周期轮询、VLA、WAM 及 π_0.5 等基线比较，Hy‑Embodied‑Apexio‑1.0 在连续茶室实验中实现 95% 的试验成功率（与轮询持平、超过 VLA 的 80%），认知调用量降低 74%；在 RoboTwin 2.0 上平均成功率达 79.4%，在真实机器人抓取与清洁任务中取得 83.3% 的成功率，高于 π_0.5 的 66.7%。 局限性包括：仅实现了与外部低层控制器的配合，未完整实现内置反射安全层；自定义触发阈值仍为手工设定；认知层仅基于语言子目标，缺乏端到端联合训练；未充分整合触觉与力/扭矩感知，导致轻微接触误报；以及对极端环境或紧急安全响应的处理仍需改进。

---

## 531. Evolving Gaussian Subspace: Physics-Based Deformation Reconstruction with Adaptive Skinning Weights

**arXiv ID:** 2612.14247 | [PDF](https://arxiv.org/pdf/2612.14247v1)

**作者:** Yuhan Wu `[一作]` (University of Tokyo), Nobuyuki Umetani `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Multimodality` `Physics Related`

开发了“Evolving Gaussian Subspace”逆向仿真框架，利用每帧观测自适应的低维变形子空间和高斯皮肤化来从视觉与力学数据中估计共享材料参数，构建可预测的可变形物体模型。 创新点包括①为每次探测动态调整高斯核及局部仿射变换的混合权重，形成连续物理子空间；②在子空间固定后通过敏感性分析高效识别共享空间变形场；③提出PokeRTrace基准并展示识别材料可直接迁移至全阶FEM，显著提升计算速度与跨离散一致性。 采用基于高斯核的连续皮肤化（Gaussian skinning）变形表示，物理约束优化（等势约束）与Gauss‑Newton、L‑BFGS求解，利用闭式梯度实现敏感性分析；GPU加速的有限元求解与雅可比矩阵计算。 使用公开的PokeFlex数据集以及新建的PokeRTrace基准（五个对象、跨视角运动+力传感），并在PokeFlex中挑选七个对象进行验证。 与固定高斯、Simplicits、FreeForm、Vid2Sim及全阶FEM比较，在追踪误差、反作用力误差、跨捕捉预测以及FEM重播一致性方面均优于或匹配；材料更新速度约为全阶FEM的1/30，且子空间适配实现实时性能。 局限性包括几何、测量与接触/支撑模型的不确定性限制了材料辨识精度；固定核数与采样可能忽略细小几何特征；目前仅验证静态探测，动态、碰撞、自相交等更复杂交互尚待扩展。

---

## 532. When Does Joint Training Help Arabic Sarcasm, Sentiment, and Stance Detection?

**arXiv ID:** 2612.14974 | [PDF](https://arxiv.org/pdf/2612.14974v1)

**作者:** Ali Abusaleh `[一作]` (Goethe University Frankfurt), Alexander Mehler `[通讯]` (Goethe University Frankfurt)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

本研究系统评估了在阿拉伯语讽刺、情感与立场检测三任务的多任务学习效果，探索任务共享容量与目标任务数据稀缺度的交互； 创新点在于通过交叉共享层级与数据量的实验轴量化多任务学习在数据充足与稀缺条件下的收益，并揭示标签冗余是导致转移效果有限的主要原因； 技术上采用冻结的 MARBERT‑v2 编码器配合 LoRA adapter，构建独立、池化、共享 adapter 与共享 encoder 四种共享层级，并使用 Bootstrap、seed 重复与检查点选择等严格实验设计； 使用了七个公开阿拉伯语数据集（Mawqif、ArSarcasm‑v2、iSarcasmEval、ArSAS、Arabic 100k Reviews、ArabicStanceX、ExaASC），涵盖讽刺、情感、立场及方言标签； 与匹配的单任务控制模型在同一 encoder、相同超参、5 种随机种子下进行比较；在数据充足时无显著提升，数据稀缺且共享容量时可提升 1–2 分，但仅在测试集表现显著，开发集一致性不足； 局限性包括仅将 stance 数据稀缺、共享 encoder 仅在 10% 训练时测试、结果受 seed 变异影响、方言标签多为预测、根分析受 MSA 词根工具限制，以及实验仅在 MARBERT‑v2 上，未验证其他模型或更弱 encoder 方式。

---

## 533. SpecRUA: Speculative Robot-Use Agents

**arXiv ID:** 2612.14929 | [PDF](https://arxiv.org/pdf/2612.14929v1)

**作者:** Yu-Yang Qian `[一作]` (Nanjing University), Peng Zhao `[通讯]` (Nanjing University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text`

提出 SpecRUA 并实现了在机器人使用代理中的两阶段并行推测框架。 通过在阶段内的只读推测和阶段间的动作推测两种机制，克服了物理动作不可回滚的限制，实现了并行化推测工作。 使用 LLM（DeepSeek‑V4.1‑Flash 为目标模型，Qwen3.6‑35B‑A3B 为草稿模型）与机器人工具调用，结合并行推测与本地草稿器实现。 在 LIBERO‑Pro（单臂 Franka Panda）和 RoboTwin‑2.0（双臂 ALOHA）仿真任务集上进行评估。 与原始 ORA、仅读推测、仅动作推测进行对比，SpecRUA 在两套任务上分别降低 19.0% 与 17.8% 的端到端延迟，减少 20% 目标输出 token，并提升 5–7% 的成功率。 仍受物理动作速度与感知延迟限制，且推测误差需通过验证，某些场景下对速度提升有限。

---

## 534. Beyond Achromatic Pixels: Camera-Agnostic Color Constancy via Cross-Camera Color Mapping

**arXiv ID:** 2612.14336 | [PDF](https://arxiv.org/pdf/2612.14336v1)

**作者:** Shuwei Li `[一作]` (Independent Researcher), Lei Tan `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Domain Adaptation` `Transformer` `Image`

提出了 CACM 框架，通过学习保留光照的跨相机颜色映射并在训练中进行大规模相机增强，随后在推理时使用迭代白平衡方法，提升颜色常数在未见相机上的泛化性能。 创新点在于：①设计了保留光照的跨相机颜色映射模型，能在不同相机之间合成响应并保持光照信息；②利用公开 DNG 相机库实现在线多相机增强，显著增加训练样本多样性；③在推理阶段引入迭代白平衡步骤，使每一步预测基于更白化的图像，进一步降低相机依赖。 使用的技术包括：光照保留的 2 阶根多项式颜色映射 + MLP 预测矩阵；DINOv3‑ViT‑L 预训练视觉骨干 + 线性回归头；角度误差损失；在训练时随机采样相机与光照进行在线增强；推理时 T=3 的迭代白平衡。 使用的数据集有 Gehler‑Shi、NUS‑8、Intel‑TAU、Cube+ 四个公开 RAW 数据集；相机增强基于 804 台公开 DNG 相机的色彩与前向矩阵；颜色映射监督来源于 NUS‑8 的 ColorChecker 观察。 在所有跨相机基准（Gehl­er‑Shi、Cube+、NUS‑8→Gehler‑Shi）上与统计方法、单相机学习方法以及多种跨相机方法（Cross‑dataset CC、SIIE、C5、DMCC、GCC、CCMNet、VLM‑CC）进行对比，CACM 在均值、三分位数、最差 25% 角度误差上均取得最佳或次佳成绩，尤其在最差 25% 上显著优于 VLM‑CC；参数量仅为 VLM‑CC 1B 版的 4.3% ，迭代次数仅 3 步。 局限性：颜色映射的训练仅基于 8 台相机的 ColorChecker，导致映射精度受限；公共 DNG 颜色矩阵不完全物理，包含厂商渲染偏差；RGB 逐像素映射无法完全消除同色差异（metamerism），在某些表面颜色上仍存在误差。

---

## 535. Creation Method of Komorebi Design Using Deep Learning and Evolutionary Algorithm

**arXiv ID:** 2612.14083 | [PDF](https://arxiv.org/pdf/2612.14083v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 536. Whose Efficiency Counts? Human References and Time Criteria in Comparing Computer-Use Agents

**arXiv ID:** 2612.14957 | [PDF](https://arxiv.org/pdf/2612.14957v1)

**作者:** Rana Muhammad Ahmed `[一作]` (Bahria University), Farman Ali `[通讯]` (Bahria University)

**关键词:** `Human-Computer Interaction` `Benchmark` `Computational Efficiency` `Agentic AI` `Time Series` `Tabular`

研究在人类基准构造和完成标准如何影响固定代理运行的比较评估，提出将人类参考的规模和分布属性分离、将递归时长分数与完成曲线关联，并给出对比分析的敏感性评估与决策导向报告工作流。 创新点在于：①将人类参考拆分为规模和任务权重（形状）两部分，阐明它们对归一化差距的相反影响；②将递归时长分数的积分形式转化为完成曲线差异的加权积分，直接连接时长阈值与领导变化；③提供对参考构造和完成阈值敏感性的理论保证和经验评估；④提出完整的决策优先报告工具，系统化记录关键设定、敏感性与不确定性；⑤将这些方法应用于可访问性基准，揭示不同人类参考与完成阈值对评估结论的实质性影响。 技术手段包括：递归时长评分（inverse‑time）与其积分公式；规模与形状分离的参考解析；完成曲线（weighted data profile）与其差异积分；条件全重采样（整人类参与者抽样）与全枚举；权重上限（ratio caps）下的领导保证；有限视界积分；对比指标的标准化、尺度独立化和归一化处理；以及针对不同参考和阈值的置信区间与稳健性分析。 使用的主要数据集是 A11y‑CUA 公共发布的实验记录（8 见障与 8 盲/低视障参与者，60 个任务，每个代理一次尝试），并在外部案例中引用了 OSWorld‑Verified 与 Gelato‑30B‑A3B 的轨迹作为对比。 比较方法：先计算每个代理的递归时长贡献 x_at，然后按人类参考的规模 m_g 和形状 p_g 计算 Q_a 与归一化差距 L_g；再通过完成曲线差异 D_p(b) 计算规模独立差距 M_g 以及有限视界积分 J_p(T)。实验发现：改用盲/低视障参考将归一化差距提升 67.6% 但规模独立差距下降 26.6%；在 60 秒的即时阈值下 Qwen 领先，而终止成功时 Claude 领先；不同阈值与权重上限下，领导变化可出现 1~3 次，最大短缺点可达 25+ 分，表明结论高度依赖阈值与权重选择。 局限性包括：仅针对单一基准与两代理；每个任务仅一次尝试，无法评估重复性；人类参考基于特定助学配置，未覆盖所有参与者情况；停止规则与成功判定可能不一致；实验大多为事后分析，未预先设定所有阈值；外部案例不完全匹配研究设计；结果受限于公开数据的粒度与完整性。

---

## 537. What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video

**arXiv ID:** 2612.14144 | [PDF](https://arxiv.org/pdf/2612.14144v1)

**作者:** Yue Yu `[一作]` (Emory University), Yun Wang `[通讯]` (Emory University)

**关键词:** `Computer Vision and Pattern Recognition` `Domain Adaptation` `Representation Learning` `Transformer` `Contrastive Learning` `Vision Language Model` `Large Language Model` `Video` `Image` `Text` `Multimodality`

本文通过在BabyView头摄像头视频数据上构建配对的家庭控制测试，测量了在词-参照匹配任务中冻结儿童训练视觉编码器的成本，并将其与使用LoRA微调的相同管道进行比较。 创新点在于：①提出并实现了基于配对测试的“冻结成本”评估方法；②在冻结对照下使用最佳读出器，消除读出器训练差异带来的偏差；③系统评估了LoRA微调对儿童训练编码器的提升，并证明其并未弥补与大规模网络预训练编码器之间的差距；④利用类均值原型验证了冻结儿童编码器在域内性能的相对优势。 使用技术包括：DINOv3 ViT-B/16 与 ViT-L/16 编码器（儿童训练与网络预训练版），LoRA 微调，InfoNCE 损失的线性读出器（两种变体），类均值原型读出器，VLM（Qwen3.6-35B-A3B、Gemma-4-31B）选取参照对，LLM（Claude Sonnet 5.5 等）进行目标验证和foil 检查，以及基于自助法的统计评估。 使用数据集为 2026.1 版 BabyView 头摄像头视频（约 12 小时，数千名儿童），以及 Konkle 四选一对象图像基准，用于验证对图像照片任务的影响。 比较方法为：在同一批测试实例上分别使用冻结编码器与 LoRA 微调编码器，读取器选用最佳四个冻结读出器中的最佳；测试项的四张图片均来自同一儿童的家庭，foil 也来自同一儿童的其他视频，以消除家庭身份的捷径。结果显示，冻结成本约为 7 分，LoRA 微调后在两条测试轴上获得 6–9 分的提升；但即使冻结，网络预训练编码器仍保持领先；使用类均值原型时，冻结儿童编码器在域内与网络预训练编码器相当甚至略优。 局限性包括：①监督来源仅为 Web 预训练的 VLM，可能未完全反映儿童的真实参照习得；②仅评估了单一儿童数据集和单一编码器族，无法推广到其他场景；③读出器仅为线性读出，未尝试更强的读出器；④LLM 进行目标验证与审计，存在模型误差；⑤实验中对家庭身份的控制虽已尽量完善，但仍可能残留未检测到的捷径。

---

## 538. Code-Native Visual Intelligence

**arXiv ID:** 2612.14575 | [PDF](https://arxiv.org/pdf/2612.14575v1)

**作者:** Zechuan Zhang `[一作]` (Zhejiang University), Yi Yang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Optical Flow` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Image` `Multimodality`

本研究提出并实现了Code‑Native Visual Intelligence (CVI)，让多模态大型语言模型直接通过编写可执行Python程序，对输入图像进行像素级计算与绘制，完成九类视觉任务（语义/实例/指代/推理分割、光流、编辑、深度、法线、文本生成）并构建CVI‑Bench进行系统评估。 核心创新在于：①提出第三范式CVI，将视觉推理与输出交由LLM自己编写代码实现，揭示视觉知识与视觉能力的可分离；②构建大规模CVI‑Bench量化语义、算法、隐式先验三类视觉知识在LLM中的表现；③通过闭环编码代理与可视可验证的迭代，展示代码可解释性与性能提升的潜力。 技术实现包括：多模态LLM（如GPT‑6 Astra/ Sol、Claude Fable 等）生成Python程序；沙盒化数值执行环境，提供RGB数组、NumPy 与固定渲染器的画布API；对程序与渲染结果的逐像素回放；基于增量干预、程序回放与统计检验的评估流程。 使用的公开数据集有：COCO、RefCOCOg、ReasonSeg（语义/实例/指代/推理分割）；Sintel（光流）；NYUv2、DIODE、Hypersim（单目深度与法线）；GIE‑Bench（图像编辑）；PartiPrompts（文本生成）等，共计覆盖九类任务。 比较方法：对每项任务计算原生指标（IoU、mIoU、F1、EPE、AbsRel、PSNR等），随后归一化为VPS并平均；与专用视觉模型（CorrCLIP、Mask2Former、RAFT‑Large、Marigold、FE2E 等）和基础LLM 进行同等接口对比。性能显示：GPT‑6 Astra/ Sol 在分割与光流上可超越专家模型；在深度、法线和摄影合成等隐式先验任务仍显不足；编码代理在编辑任务提升最大，整体VPS 约 67.5。 局限性包括：①对连续几何（深度梯度、法线方向）和摄影细节的可视化控制不充分；②缺乏对可执行程序参数的监督与校正；③对高分辨率像素级输出的精度受限于程序表达与渲染器的分辨率；④需要多轮交互或人工干预才能实现与专用模型相当的精度。

---

## 539. Anomalous API Request Detection using LLM-Assisted Factorized Naive Bayes

**arXiv ID:** 2612.15320 | [PDF](https://arxiv.org/pdf/2612.15320v1)

**作者:** Amir Mukeri `[一作]` (Microsoft India R&D Pvt Ltd), Rakesh Mishra `[通讯]` (Microsoft India R&D Pvt Ltd)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Large Language Model` `Tabular`

开发了一套无监督API请求异常检测框架，结合因子化朴素贝叶斯、词元稀有度与LLM辅助 triage，将数十亿请求压缩为每日几条高优先级威胁。 创新点包括①URI词干化与模式归一化；②可靠性加权惊喜评分（贝叶斯收缩）；③分层自适应阈值；④gated OR 结合词元稀有度；⑤六阶段管道与LLM一级 SOC triage。 使用因子化朴素贝叶斯、Laplace平滑、幂律衰减、可靠性权重、词元频率稀有度检测、阈值分层、gated OR、Apache Spark分布式处理、LLM进行L1 triage。 使用10天来自大型云环境的通用API请求日志，数十亿HTTP请求、数百GB日志。 与固定阈值对比，分层阈值在71个新异常模式上实现100%召回，误报率仅+0.006%；统计阶段0.00003%异常，完整管道每日降至2–5高危事件，精度提升到100%，召回保持100%。 局限性包括：条件独立假设不总成立；冷启动时默认可靠性0.25；模型需7天滚动训练；需手工调参；缺乏跨协议适配；LLM仅为辅助，仍需人工核实。

---

## 540. Qwen-Audio-3.1-Captioner Technical Report

**arXiv ID:** 2612.14740 | [PDF](https://arxiv.org/pdf/2612.14740v1)

**作者:** Xin Shu `[一作]` (Alibaba Group), Lei Xie `[通讯]` (Alibaba Group)

**关键词:** `Sound` `Generation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Mixture of Experts` `Audio` `Text`

研发了一种音频语言模型Qwen‑Audio‑3.1‑Captioner，能够为长时段真实音频生成密集、结构化的JSON格式字幕，包含说话人转录、音效、背景、说话人档案和场景概括。 创新点包括①定义统一的五键JSON字幕格式，实现说话人属性、音效、背景层、说话人档案和场景总结的多轨完整描述；②采用窗口交错生成策略，让长音频逐段生成并保持时序一致；③通过多头GRPO奖励（规则校验+LLM评判）显著提升字幕的准确性、完整性与对齐质量。 技术上基于Qwen‑Audio‑3.1‑Base（BEST‑RQ编码+Mixture‑of‑Experts解码器），结合持续预训练、监督微调以及Group‑Relative Policy Optimization强化学习；使用log‑Mel特征、Transformer编码器、对齐、转录、说话人归属、音效检测与情感判定等多任务训练。 数据集方面利用公开的AudioCaps、Clotho、WavCaps、AudioSetCaps等；以及内部会议、电影、电视、环境音等多模态语料，覆盖转录、说话人、音效标签、背景层与情感标注。 与四个基线模型（Omni‑Captioner、LongCap、TAC2等）在五个基准上对比，平均得分72.22，显著高于最强基线62.25；在AISHELL‑4、AMI上的说话人错误率最低；在SpotSound‑Bench的平均IoU为45.76%，比最强基线高10.60个百分点。 局限性在于评估主要集中在4分钟以内的录音，尚未充分验证模型在数十分钟甚至更长录音中对说话人回访和重复音效的持续追踪能力。

---

## 541. Lauberhorn: Bypassing kernel bypass for flexible, ultra-low-overhead RPC

**arXiv ID:** 2612.14617 | [PDF](https://arxiv.org/pdf/2612.14617v1)

**作者:** Pengcheng Xu `[一作]` (ETH Zurich), Timothy Roscoe `[通讯]` (ETH Zurich)

**关键词:** `Operating Systems` `Computational Efficiency` `Optimization`

设计并实现了一种基于缓存一致性互连的低开销 RPC 系统 2lRPC，能够在 CPU 和 NIC 之间同步完成 RPC 调度与核心分配，支持灵活的调度策略并显著降低 CPU 开销。 创新点包括：① 将 NIC 与 OS 调度器协同工作，直接在硬件层完成 RPC 触发与核心回收；② 通过硬件生成的 trampoline 实现 3 条指令级别的 RPC 调度；③ 在 NIC 上实现可配置的策略引擎，实现无专用调度核心的即时核心重新分配；④ 通过 Cache‑Coherent 接口实现零上下文切换的网络黑洞解决方案。 使用技术主要有：缓存一致性（MESI/目录）双缓冲协议、硬件级的请求/返回链路、FPGA 实现的 Coherent Transport、基于 RISC‑V 的软核策略引擎、Linux 4.17+ 的字符设备接口、FPGA‑based 100Gb/s NIC、FreeBSD 15.1 TCP 堆栈的轻量化实现。 实验数据集包括：Facebook 的 USR 负载（memcached）、Raft 复制协议的自建客户端负载、以及自定义的 104 B 与 1432 B 计数器 RPC 测试；使用 Mutilate 生成并发请求。 比较方法：在 ETH Zürich 的 Enzian 集群上，将 2lRPC 与 DPDK、Caladan、Linux 原生 socket 进行同等配置下的基准测试，测量 median 与 p99 延迟、吞吐量、CPU 成本分解、核心利用率。结果显示：对 104 B 小 RPC，2lRPC 的 median 延迟比 DPDK 低 44%（约 2.25×）且比 Caladan 低 8.22×；p99 延迟比 Caladan 低 4‑5×；核心重新分配速度比 Caladan 快 2.4‑3.3×；在多租户共存场景中，核心占用率更高、核心切换开销减少 48% 以上。 限制：① 原型基于 FPGA，NIC 频率低于商用 ASIC，导致大消息（>MTU）延迟上升；② 目前仅支持 UDP ONC‑RPC 与轻量 TCP，未实现完整 TCP offload 与大数据传输；③ 需要 ARMv8 兼容的缓存一致性硬件，移植到 x86/其他架构仍需额外工作；④ 设计仍在实验阶段，缺乏生产级别的可靠性和可扩展性验证。

---

## 542. FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs

**arXiv ID:** 2612.15379 | [PDF](https://arxiv.org/pdf/2612.15379v1)

**作者:** Swastik Bhattacharya `[一作]` (University of Texas at Dallas), Kanad Basu `[通讯]` (Rensselaer Polytechnic Institute)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

对 FP4 量化的大语言模型在硬件软错误（位翻转）下的容错性进行系统性评估，并提出一种混合尺度、出群（outlier-aware）FP4 量化方案。 创新点在于：① 通过行级 z‑score 识别出异常行并为其使用 FP16 量化尺度；② 对非异常行使用 E4M3 量化尺度，并采用较小的组大小（G=64）以降低单次位翻转对整体模型的影响；③ 将 E2M1 权重量化与异构尺度组合，实现在保持低位宽的同时显著提升容错性能。 采用了低精度 FP4 量化、组量化、混合尺度量化、误差注入实验、错误检测与校正（ECC/SECDED）对比、以及对比实验中的统计分析技术。 实验使用了 Qwen3‑0.6B、LLaMA‑3.1‑8B、Phi3‑medium‑4k 等大语言模型，并在 VQAv2、WikiText、ARC‑E、SQuAD 等数据集上评估模型在无错误与各种错误率下的性能。 与传统的 E4M3‑FP4、NVFP4、MXFP4 以及基于 ECC 的保护方案进行对比。结果显示，在 3% 权重错误时，本方案将 R_ppl 降低至 4.64（相比 NVFP4 的 18.41），在 3% 标度错误时将 R_ppl 降至 5.75（相比 E4M3 的 8.01），并在无错误时达到与 BF16 相近甚至更优的准确率；总体而言，提升了 1.39×–3.44× 的容错性。 局限性包括：① 仅考虑 MSB 单比特翻转的最坏情况，未评估多位错误；② 只针对 FP4 量化，未探讨 FP8 或更低位宽；③ 元数据（如掩码、尺度表）未加保护；④ 评估集中在少数 LLM 与 VLM，需验证在更大规模、多硬件平台上的通用性。

---

## 543. Towards a robust & scalable UWB-GNSS fused localization setup with low-power global localization capabilities

**arXiv ID:** 2612.13721 | [PDF](https://arxiv.org/pdf/2612.13721v1)

**作者:** Victor Luder `[一作]` (ETH Zurich), Michele Magno `[通讯]` (ETH Zurich)

**通讯引用:** 12355 | [OpenAlex ID](https://openalex.org/A5066423975)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Simultaneous Localization and Mapping` `Time Series`

提出了一种低功耗的UWB‑GNSS融合定位系统，能够在半永久性部署中实现精准的室内外连续定位。 创新点包括：① 通过只在部分锚点上配备GNSS，实现仅需三台GNSS锚点即可获得全网定位；② 结合Kalman滤波与非线性优化的融合算法，显著提升定位精度；③ 设计低功耗硬件平台（ISP4520 + LoRa + nPM1300）与LoRaWAN数据上报，系统功耗下降近50%。 使用的技术包括：UWB双向时间差测距（SS‑TWR）; u‑Blox MAX M10S低功耗GNSS; Kalman滤波对UWB和GNSS测量进行预处理; 非线性最小二乘优化求解局部坐标与全局坐标的变换；自定义硬件平台（nRF52832 MCU、LoRa、DWM3000 UWB模块、nPM1300电源管理）。 数据集：① 通过模拟生成的UWB测距噪声（σ=14 cm）和GNSS噪声（σ=1.5 m）进行仿真；② 在现场部署6个锚点（3个配GNSS）收集真实UWB与GNSS测量，构成实验数据。 比较方法：将融合算法与仅使用GNSS测量的Kalman滤波结果对比，评估RMSE。仿真中RMSE从2.193 m降至0.547 m（≈4倍提升）；现场实验中RMSE从1.705 m降至1.109 m。功耗对比显示，六锚点全GNSS系统功耗486.18 mW，混合系统（3GNSS+3UWB）功耗仅245.57 mW，节能约49%。 限制：仅在6锚点规模下验证；对标签高速跟踪支持不足；GNSS仅在部分锚点使用，需进一步评估在更大网络或遮挡严重环境下的鲁棒性。

---

## 544. Adaptive Spatial Reasoning with Evolving Visual Expert Selection

**arXiv ID:** 2612.15172 | [PDF](https://arxiv.org/pdf/2612.15172v1)

**作者:** Yu Cheng `[一作]`, Hakan Bilen `[通讯]` (University Of Edinburgh)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Retrieval` `Transformer` `Large Language Model` `Mixture of Experts` `Vision Language Model` `Image` `Video` `Text` `Point Cloud` `Multimodality`

提出 MoVE-MLLM，一个在多层 LLM 中动态选取并融合多种预训练视觉专家的多模态框架，用于 3D 空间理解与推理。 创新点在于：① 采用语言引导的稀疏专家路由，在不同 LLM 层级动态选取最相关的视觉先验；② 通过门控注入实现视觉特征与语言状态的高效融合；③ 通过负载平衡损失防止路由偏倚，充分利用多样化视觉专家。 技术手段包括：多种预训练视觉编码器（DINOv2、SigLIP、SAM、V-JEPA、Stable Diffusion、VGGT 等）；适配器对齐维度；语言引导的稀疏 Mixture-of-Experts 路由；门控特征注入；负载平衡正则化；基于 Qwen2.5-VL-3B 的 LLM。 使用的数据集：ScanNet（多视角 3D 目标检测）、ScanRefer（视觉 grounding）、Scan2Cap（Dense Captioning）、CV-Bench（2D/3D 关系推理）以及 VSI-Bench（视频基准推理）。 与 Qwen2.5-VL、VG-LLM 以及多种专用 3D MLLM（如 ScanRefer、MVT、ViL3DRel 等）进行对比；MoVE-MLLM 在 3D 检测、定位、Dense Captioning、空间推理等任务上均显著优于同规模模型，并在多项指标上超过 7B 的 VG-LLM，提升幅度达数个百分点。 局限性：仍需在每个输入上评估所有专家，专家池固定且层对齐预设；图像级路由缺乏细粒度空间信息，导致效率与适应性受限，未来需要更高效的专家激活机制和更细粒度的空间路由策略。

---

## 545. Multi-Timescale RAN Intelligent Control: Coordinating Network Slicing and Radio Unit Advanced Sleep Modes for Green O-RAN

**arXiv ID:** 2612.14800 | [PDF](https://arxiv.org/pdf/2612.14800v1)

**作者:** Lingyan Bao `[一作]` (Yonsei University), Jemin Lee `[通讯]` (Yonsei University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Transformer` `Reinforcement Learning` `Time Series` `Sequential`

本文提出了 MT-JAS 框架，在多小区 O‑RAN 系统中联合优化高级睡眠模式（ASM）与网络切片资源分配，以实现能耗节约与切片 QoS 的平衡。 创新点在于：① 将 transformer‑based multi‑head PPO 与动态 Lagrangian 结合，用于 near‑RT RIC 上的两层决策；② 在同一框架下同步调度 ASM 深度与切片 PRB 比例，并通过多时刻尺度分解降低计算复杂度。 技术手段包括：多头 PPO 强化学习（Transformer 编码器 + Beta/分类输出）、基于 FSM 的 ASM 细粒度控制、EDF 约束下的 PRB 调度、以及 OAI/FlexRIC 软硬件仿真平台验证。 使用的数据集为：3GPP TR 38.901 UMi 车道信道模型、仿真时的合成流量（log‑normal、Gaussian、确定性间隔）以及 OAI 5G 栈中的实际传输日志。 通过与 Slice‑only 与 ASM‑only 两种基准在多种负载、用户密度与 IAT 场景下的系统仿真与 OAI 仿真比较，MT‑JAS 在满足切片 RSR 阈值的同时实现了最高的能耗节约，尤其在高负载下能量利用率提升可达 37 % 以上。 局限性包括：① 采用完全负载干扰模型，可能高估能耗收益；② 在极高流量下目标约束不可行，仍需进一步改进 Lagrangian 处理；③ 需要针对不同流量配置重新训练；④ 目前仅在软件仿真验证，缺乏真实硬件试验与更细粒度的功耗测量。

---

## 546. Articulation-Based and Hybrid Algorithms for Enumerating Minimal s-t Cuts in Undirected Networks

**arXiv ID:** 2612.15325 | [PDF](https://arxiv.org/pdf/2612.15325v1)

**作者:** Majid Forghani-elahabad `[一作]` (Federal University of ABC), Min Xie `[通讯]` (City University of Hong Kong)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency` `Graph` `Benchmark`

提出了两种枚举图中所有最小 s–t 割的算法（ABA 和 Hybrid），并对其进行理论分析与实验评估。 创新点在于：① 用一次深度优先搜索同时判断所有候选顶点的可行性（基于割点），从而减少重复连通性检查；② 通过阈值切换 Hybrid 算法，在候选数少时回退到单独连通性测试，进一步提升性能；③ 证明两种算法均实现输出敏感时间复杂度 O(mσ)。 主要技术包括：图的块-割点分解、深度优先搜索求割点、增量切换源岸与沉岸、基于禁止集的规范分支、递归枚举与一次性剪枝、哈希指纹验证与时间性能分析。 使用了 192 个随机生成网络（Barabási–Albert、Erdős–Rényi、随机正则、Watts–Strogatz）和 36 个 SNDlib 实际物理拓扑，分别针对多组源-汇对进行实验。 与 2020 年提出的候选逐个检查算法进行对比。实验显示 ABA 与 Hybrid‑2 在随机实例上平均速度提升约 1.13‑1.15 倍，在 SNDlib 实例上提升约 1.9 倍；Hybrid‑2 在随机实例上更常达到最快时间，SNDlib 上两者性能相近；所有算法在同一实例上输出相同剪数与指纹验证结果。 局限性包括：① 阈值 θ 取固定值 2，可能并非所有图最优；② 仍需针对极大剪数实例的内存消耗；③ 仅考虑无权无向图，未扩展到有向或带权网络；④ 只评估了枚举过程的性能，未结合后续可靠性或流量优化应用。

---

## 547. Pac{ì}MT: Advancing Machine Translation for Underserved Eastern Lombard

**arXiv ID:** 2612.15190 | [PDF](https://arxiv.org/pdf/2612.15190v1)

**作者:** Edoardo Signoroni `[一作]` (Masaryk University), Pavel Rychlý `[通讯]` (Masaryk University)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text`

构建了 PacìMT，首个意大利语→东伦巴德语（Bergamasque/Brescian）机器翻译模型，采用少量词典、谚语、福音书及 27k 未翻译句子进行训练。 创新点在于将少量手工标注数据与自身后向翻译、LLM 生成的合成数据相结合，利用一页“语法卡”精准控制方言写法，并在仅 23M 参数的字符模型中实现与大型 LLM 同等甚至更优的翻译质量。 技术包括基于字节/字符 Transformer、子词/字节级别的 LoRA 微调、后向翻译、LLM 作为教师模型、语法卡提示、以及多种 LLM 进行零/少/碎片提示实验。 数据集涵盖 77k 词典对、711 条谚语、1k 福音书句子、27k 纯东伦巴德语句子、约 125k 语料（含西伦巴德语与邻近语言）以及 200k 由 Kimi 生成的合成对。 通过与 NLLB、ByT5、子词模型等的对比，在 FLORES+ 开发测试集上 chrF++ 达到 65.0（使用 Kimi + 片段/语法卡），小型字符模型 chrF++ 58.4，明显优于 27 倍规模更大的 NLLB 及 LLM 训练的模型，且在人工评估中与顶级 LLM 接近。 局限性包括：仅使用单一基准评测；语法卡和示例来源于 dev 集，可能导致方言匹配偏差；对话体或非正式文本的泛化能力未验证；仅有两名评审且样本量有限；对多方言写法的处理仍依赖人工定义。

---

## 548. AtlasFunGraph: Semantic Atlas-Guided Functional 3D Scene Graph Construction

**arXiv ID:** 2612.14580 | [PDF](https://arxiv.org/pdf/2612.14580v1)

**作者:** Jun Tian `[一作]` (Chongqing University), Yuanhong Zhong `[通讯]` (Chongqing University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Graph Neural Network` `Large Language Model` `Vision Language Model` `Point Cloud` `Mesh` `Graph`

本文提出AtlasFunGraph框架，通过语义图（Semantic Atlas）驱动层次化功能部件检测与局部关系候选生成，并采用局部‑远程推理实现功能3D场景图构建； 创新点包括：①动态更新的语义图提供场景特定的对象/部件类别、所有权和局部关系模板；②全局与主机条件的双搜索实现对细粒度功能部件的高覆盖检测；③局部‑远程推理策略将多视角几何、语义和视觉证据融合用于局部关系，随后利用本地图谱指导远程关系的LLM推断； 技术手段涵盖：基于VLM/LLM的语义图构建与更新；SAM3、RAM++实现全图与ROI级部件检测；多视角3D融合与特征聚合；语义/几何兼容性评分与多视角支持权重；LLM推理生成远程关系； 使用了SceneFun3D、FunGraph3D和FunThor三个室内3D数据集； 与OpenFunGraph、FunFact等基线对比，AtlasFunGraph在部件节点召回率提升17.5-22.0个百分点，整体功能三元组召回率提升11.3-34.8个百分点；在下游功能问答任务中，整体准确率从26.7%提升至43.3%； 局限性包括：远程关系推理缺乏充分约束；多视角融合仍受限于部分部件几何不完整；当前评测未充分处理谓词语义粒度差异，导致部分匹配误判；未来需扩展动态环境、改进远程关系建模与评测协议。

---

## 549. Decoupling Seeking from Reasoning for Streaming Video Understanding

**arXiv ID:** 2612.14518 | [PDF](https://arxiv.org/pdf/2612.14518v1)

**作者:** Yupei Guo `[一作]` (University of Osaka), Yuta Nakashima `[通讯]` (University of Osaka)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Video` `Multimodality`

提出一种轻量级、训练无关的框架BiSeek，利用冻结的多模态嵌入器检索视频流中相关证据，并用冻结的多模态大语言模型（MLLM）进行推理，支持反应性（回溯）与前瞻性（预测）两类查询。 创新点在于：① 将证据检索与推理解耦，只用一个冻结嵌入器同时处理前向与后向检索；② 对前瞻性查询生成视觉证据目标（VET）以弥补事件尚未出现的缺陷；③ 通过相似度上升阈值仅在潜在候选时调用MLLM，显著减少推理调用次数；④ 通过小型检索索引（≈2 MiB）实现长时视频的高效检索。 技术手段包括：冻结的多模态嵌入器（如Qwen3-VL-Embedding-2B）将视频片段与文本编码为共享向量；冻结的多模态LLM（如Qwen3-VL-8B-Instruct）用于回答与验证；基于余弦相似度的检索与上升阈值检测；对查询生成VET的Prompting技术。 实验使用三大流媒体视频基准：StreamArena（包含RTP、HR、Pro三类任务）、StreamingBench（RT、CU、PO三类任务）以及OVO-Bench（RT、BT、FAR三类任务）。 与训练有监督的流式视频LLM（如ViSpeak、StreamForest、TimeChat-Online、Em-Garde等）以及训练无关方法（如SimpleStream、Response-G1、StreamKV等）对比，BiSeek在所有三大基准的平均精度均位居榜首或第二，仅次于部分微调模型；在主动响应任务中，BiSeek调用MLLM次数最低，实时性能优于固定调度方法，内存占用小（≈2 MiB）。 局限性包括：① 依赖嵌入器与LLM的质量，尤其是对前瞻性查询的VET生成和检索的准确性；② 对极长时段检索仍受索引存活时间限制；③ 需要预先生成VET，若事件描述不充分或多样化，可能导致候选缺失；④ 目前不支持动态更新VET或实时学习，难以处理快速变化的场景。

---

## 550. RallyTT:A Motion-Capture Dataset with Benchmarks for Multi-Skill Control and Interaction Modeling in Humanoid Table Tennis

**arXiv ID:** 2612.14158 | [PDF](https://arxiv.org/pdf/2612.14158v1)

**作者:** Qilin Wang `[一作]` (Great Bay University), Yinghao Huang `[通讯]` (Great Bay University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Auto Encoder` `Time Series` `Sequential` `Benchmark`

引入RallyTT全身运动捕捉数据集，并基于其建立两项基准任务：多技能物理控制与对手条件交互预测，验证其在复杂乒乓球动作学习中的有效性。 提供高频（240 Hz）全身IMU捕捉的17种细粒度乒乓球技术与同步双人回合序列，填补现有视觉或局部数据不足的空白；同时设计将低层动作学习与高层交互建模统一的基准框架。 使用Xsens MVN惯性测量单元进行捕捉，构建三阶段控制管线（Skill Executor、Skill Commander、Skill Composer），采用AMP/ASE等动作先验；交互模型使用跨注意力条件变分自编码器（Cross‑Attention CVAE）实现对手状态建模。 RallyTT数据集本身：包含8名选手的单人技能子集（17个细粒度技术）和双人交互子集（4类回合序列）。 与PhysicsPingPong原有MoCap数据在相同仿真环境下进行对比；多技能控制中RallyTT在固定技能和自适应评估下均提升命中次数与落点误差；交互先验中跨注意力模型在MSE、旋转误差、速度误差上优于MLP与自注意力，且能在未见类别上实现零样本预测。 在完整17技能控制时模型仍易出现技能间混淆；交互预测受限于缺乏同步球状态，shadow rally序列的时序特征不够完整；整体上仍需更丰富的策略建模与因果交互分析。

---

## 551. A Benchmark for Zero-Shot Temporal Action Detection with Multimodal Large Language Models

**arXiv ID:** 2612.15254 | [PDF](https://arxiv.org/pdf/2612.15254v1)

**作者:** Bingxi Liu `[一作]` (EngineAI), Hong Zhang `[通讯]` (Southern University of Science and Technology)

**关键词:** `Robotics` `Object Detection` `Large Language Model` `Vision-Language-Action Model` `Prompt Engineering` `Video` `Multimodality` `Benchmark`

本文在零样本条件下，系统评估了六大通用多模态大型语言模型在六个不同视频注释基准上的时间事件标注能力，并发布了新的 Ego-Engine 数据集用于人机交互的细粒度时空注释。 创新之处在于提出统一的零样本提示接口、跨任务的统一评价体系、对时间精度与语义一致性进行分离诊断，并通过 Ego-Engine 数据集扩展了人机交互场景的评测。 采用多模态大语言模型（如 Qwen-3.8-Max、GPT‑6.1‑Sol 等），利用帧网格（Stitching Mode）与原生视频输入（Video Mode）进行视觉提取，并通过定制 JSON schema 与自动校验实现事件预测。 评测涵盖 ActivityNet v1.3、THUMOS14、EPIC‑KITCHENS‑100、Ego4D‑MQ、WGO‑Bench 以及新构建的 Ego‑Engine（人类 300 视频+机器人 102 片）。 通过保留各基准原生指标（mAP、F1 等）进行零样本比较，结果显示不同模型在不同数据集和时间阈值下排名波动，整体在细粒度语义一致性与子秒级边界精度上仍有显著缺口。 受限于仅对通用模型进行零样本评估、缺乏跨模型重复生成和人类标注一致性验证、部分数据集仅采用小规模验证集，且模型内部预训练细节不可知，导致评测结果可能受预训练偏差与抽样误差影响。

---

## 552. Decoupled Dual-Consumer Manifold Distillation: Accelerating Frozen Hierarchical Speech Models

**arXiv ID:** 2612.13983 | [PDF](https://arxiv.org/pdf/2612.13983v1)

**作者:** Yixuan Tang `[一作]` `[通讯]` (Jinan University), Yixuan Tang (Jinan University)

**关键词:** `Sound` `Knowledge Distillation` `Computational Efficiency` `Generation` `Transformer` `Mixture of Experts` `Audio` `Multimodality`

论文提出了“dual-consumer distillation”框架，利用冻结的主干网络与轻量化的解码器（Mimi 或 Backbone‑Only）进行多模态语音生成，并通过深度截断 (K=4, K=2) 在保持语音质量的前提下显著提升推理速度。 创新点在于：①引入 Sym‑Skip、Asym‑Skip、NoSkip 三种 skip 连接策略，精准控制主干与解码器的闭环与开环信息流；②采用目标标准化 L2 MLP 以及多分辨率 STFT + 感知损失的联合蒸馏方式，使得轻量化解码器在无额外数据或仅 12 条清晰 EOS 片段的情况下即可实现零样本跨模态迁移；③结合 CUDA Graph、fused vLLM‑Omni 等技术，实现高效 GPU 部署与实时推理。 核心技术包括：双消费者蒸馏 (dual‑consumer distillation)、skip 连接策略、目标标准化 L2 MLP、残差块 (SiLU/learnable‑α)、多分辨率 STFT 与感知损失、跨模态校准、基于 CUDA Graph 的统一 CG 以及 vLLM‑Omni 的 fused MoE + FlashAttention。 使用的主要数据集有：Qwen3‑Omni‑30B‑A3B（音频、图像、视频三模态，官方 400‑帧限长评估）和 Sesame CSM‑1B（31 名未见说话人、3 种随机种子、40 次滚动评估），此外还在轻量化适配阶段加入 12 条干净 EOS 的多模态片段。 与 native K=15 全深度基线及 Std‑NoSkip MLP、FrozenSkip MLP 等对比，K=4 方案在 UTMOS、SIM‑O、WER、EOS、HF 频比等指标上均与原始模型相当或更优，同时在单 GPU 上实现 2–3 倍的速度提升（例如 K=4 话者推理 1.78×，端到端 3.69×），在多模态评估中保持 100% EOS 与 3% 以内 ERR。 局限性包括：在极端深度截断（K=2）时可能出现高频能量升高、长度漂移等细节失真；方法高度依赖于 skip 连接与线性锚定，迁移到不同架构或更大模型时需重新调优；轻量化适配仅在 12 条 EOS 片段上表现良好，未证实在极低资源或噪声环境下的鲁棒性。

---

## 553. Scaling Trajectory Evolution for Long-Horizon Search Agents

**arXiv ID:** 2612.14636 | [PDF](https://arxiv.org/pdf/2612.14636v1)

**作者:** Jiajie Jin `[一作]` (Renmin University of China), Zhicheng Dou `[通讯]` (Renmin University of China)

**关键词:** `Computation and Language` `Reinforcement Learning` `Graph Neural Network` `Large Language Model` `Supervised Fine-Tuning` `Agentic AI` `Text` `Graph` `Sequential` `Benchmark`

提出一种基于图的拒绝采样细调框架（Graph‑Based RFT），通过构建跨轨迹信息图来识别共享中间信息并记录后续动作和收益，利用优势加权动作熵挑选续写位置，按前缀重用并迭代更新图，从而在不重新训练生成器的情况下高效合成长时序搜索轨迹； 创新点在于：①将不同轨迹的共享信息统一为节点，形成跨轨迹信息图，①通过优势加权动作熵结合动作多样性与回报差异实现自适应位置选择；②采用迭代轨迹演化机制，使新生成的轨迹及时反馈给图，动态调整探索优先级；③实现前缀重用与局部生成结合，避免传统拒绝采样中重复获取同一中间信息的低效； 技术手段包括：跨轨迹信息图构造（信息节点+动作边）、语义动作分类、优势加权动作熵计算、迭代轨迹演化（前缀重用+后缀生成）、基于规则的轨迹筛选与过程质量评估、使用冻结的Qwen3-8B/14B生成器、工具调用集成（Serper、Jina等）以及监督式微调； 使用了六个长时序搜索基准数据集：BrowseComp、BrowseComp‑ZH、xBench‑DeepSearch（用于组件消融）、DeepSearchQA、WideSearch、Humanity's Last Exam（HLE）；每个基准随机抽取200个查询用于评估； 对比方法包括商业模型（Claude‑Opus‑5、GPT‑5.6‑Sol等）、开源搜索代理（MiroThinker‑v1.0、WebExplorer等）、SFT、RFT（N=4）以及RFT+（LLM 选择）；实验结果显示：相较于SFT提升平均 7.88/9.12 分；相较于RFT提升平均 2.04/2.59 分；相较于RFT+提升平均 3.26/2.42 分；在相同合成预算下，生成正确轨迹的平均数量提升约 1.9 倍；下游微调模型在 BrowseComp 等基准上的准确率均显著高于传统拒绝采样； 局限性包括：①依赖已冻结的生成器，若生成器更新需重新构建图；②图构造与更新开销随轨迹数增大，可能影响大规模部署；③目前仅在搜索类长时序任务上验证，未知对其它类型长时序任务的适用性；④仍落后于部分商业模型，说明进一步提升空间；⑤需调节阈值 η、λ、预算 M 等超参数，对不同任务可能需要重新调优。

---

## 554. SDGYM Benchmarking generative relational models for synthetic data generation

**arXiv ID:** 2612.13814 | [PDF](https://arxiv.org/pdf/2612.13814v1)

**作者:** Sarah Alnegheimish `[一作]`, Roy Wedge `[通讯]`

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Computational Efficiency` `Diffusion model` `Flow-based Model` `Tabular` `Benchmark`

本论文构建并持续运营了名为 SDGym 的开源实时基准系统，用于评估生成式关系模型（Synthetic Relational Models, GRMs）在多种单表与多表企业数据集上的合成质量、运行时与成本，并提供公开排行榜供企业选型。 创新点包括：①将基准评测做成连续月度自动化流程，形成“持续基准”而非一次性评测；②引入 Pareto 前沿与“赢”规则（必须在前沿且至少优于 1960 年代 Copula 基线）以兼顾质量与效率；③提供一套统一的标准接口（fit/ sample）和回退策略，方便研究与生产代码无缝集成；④强调企业可用性（可靠性、成本、可扩展性）并给出可视化决策支持。 采用的核心技术包括：SDGym 框架（Python）、SDMetrics 评估库、云端无服务器实例（GCP / AWS）进行弹性并行执行、GitHub Actions 自动触发、S3 存储结果、Web 前端展示排行榜；评测方法以统计质量指标（列形状、列对趋势、基数、跨表趋势）和计算时间为核心。 共使用 78 个真实企业级数据集：9 个单表、69 个多表，来源涵盖 UCI、CTU、RelBench、Kaggle 等；多表集包含 2–68 张表、最多 189 条外键关系，部分数据集超过百万行，力图覆盖真实企业数据库复杂性。 比较方法：对每个 synthesizer 在每个数据集上计算质量分数与总耗时（训练+采样），构建总体质量‑时间 Pareto 前沿；“赢”次数作为排名指标。结果显示：经典 Copula 基线在单表上获 7 次赢，深度学习方法虽能提升约 10% 质量，但平均耗时高达 30×；在多表上仅基线、MultiTableCopula、TabDDPM 等统计方法表现优；GPU/CPU 成本对比表明深度学习生成成本显著高于统计方法。 局限性包括：①基准仅评估合成质量与运行时，未覆盖下游任务的实际效能；②对数据类型（ID、PII 等）的处理不完善；③对研究代码的集成需要大量维护，存在“benchmarking debt”风险；④对大规模表格或特殊约束（如无外键）仍缺乏充分测试；⑤评估结果随模型版本、云资源价格变化，需持续更新。

---

## 555. Sketch First, Details Later: Reliability-Guided Self-Supervised Cross-View Geo-Localization

**arXiv ID:** 2612.15437 | [PDF](https://arxiv.org/pdf/2612.15437v1)

**作者:** Hongrui Yin `[一作]` (Chinese University of Hong Kong), Man On Pun `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Convolutional Neural Network` `Contrastive Learning` `Image`

提出了RSGeo框架，通过两阶段可靠性引导的自监督方法实现跨视角地理定位； 创新点在于：①利用空间可靠性生成器（SRG）与跨视角锚点识别器（CVAI）在合成视图中筛选可靠结构；②在第二阶段采用高置信初始化、最优匹配扩展与课程学习，实现从粗结构到细粒度特征的递进学习； 主要技术包括：自监督对比学习（InfoNCE），空间可靠性映射、跨视角锚点识别、互相匹配与最优匹配扩展、课程学习； 在CVUSA和CVACT两个标准全景与卫星图像数据集上进行实验； 与六种监督方法及两种自监督方法对比，RSGeo在无监督条件下实现R@1 94.16%（CVACT）/88.35%（CVUSA），在跨数据集泛化中也超过所有监督与自监督基线； 局限性在于：①对合成视图的依赖仍需较多预训练；②高置信阈值与匹配扩展策略需手工调参；③在极端视角或光照变化下性能尚有提升空间。

---

## 556. Nested Learning as a Clocked Neural ODE: Convergence and Sparse Updates

**arXiv ID:** 2612.14959 | [PDF](https://arxiv.org/pdf/2612.14959v1)

**作者:** Junwei Su `[一作]` (University of Science and Technology of China), Shan Wu `[通讯]` (Hefei University of Technology)

**关键词:** `Machine Learning` `Optimization` `Ordinary Differential Equation`

本工作对 Nested Learning（NL）系统的连续时间极限进行理论分析，构造了一个统一的“增强神经常微分方程（Augmented Neural ODE）”，并系统地研究了多时钟实现、写操作稀疏性以及随机时钟的误差特性。 创新点包括：①引入累计时钟和漂移误差框架，给出判定不同时钟实现是否等价的必要且充分条件；②证明条件独立无偏随机时钟的根均方误差下界为 Ω(T/√J)，并给出相应的上界实现；③给出周期性稀疏更新的最优写成本与误差指数（1−β）。 主要技术手段包括 ODE 方法、随机逼近与误差分解、连续时间分裂（operator splitting）、时钟协方差控制、逆概率加权校正、以及极限分析中的 Lipschitz 与轨迹稳定性证明。 本文为纯理论研究，不涉及任何实际数据集。 通过理论证明，定期写操作在写次数 J 上误差随 1/J 缩小，而无偏随机写的误差仅能达到 1/√J；这些结论在定性上展示了不同写策略的性能差异。 局限性在于假设更新步长趋于零、系统光滑且轨迹稳定，噪声与时钟误差可消失；不考虑离散步长、非光滑事件、硬件延迟或训练效率等实际因素。

---

## 557. Authorization Is Not Enforcement: Provenance-Guided Value Control for Information Leakage in Multi-User LLM Agents

**arXiv ID:** 2612.15113 | [PDF](https://arxiv.org/pdf/2612.15113v1)

**作者:** Yuhang Wang `[一作]` (Xidian University), Haichang Gao `[通讯]` (Xidian University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本研究探讨多用户LLM代理的拒绝-泄漏悖论，揭示授权识别与执行之间的差距，提出训练无关的PGVR方法，并构造了长周期评测基准L-Muse。 创新点包括：①首次证明授权识别-执行差距及历史信息的因果泄漏；②提出基于可信授权与历史来源映射的KV值门控干预方法PGVR；③设计长周期多用户交互评测L-Muse。 主要技术手段为：对抗性历史影响实验、资源来源追踪到KV缓存位置、基于策略的值门控与键保持、推理时KV缓存编辑与首词重计算。 使用的数据集为Muses-Bench及其扩展的L-Muse（包含50轮长周期交互），以及对抗性资源集合；模型包括Qwen3-8B、Mistral-7B-Instruct与Qwen3-32B。 方法通过与Vanilla、Policy Refresh、Permit、V-Steer、KVEraser、Harness-MU等基线对比验证；PGVR在泄露率上降至0%，违规率显著下降，授权任务成功率保持或提升，推理延迟仅为1.022×。 局限性包括：依赖外部可信授权策略和准确的资源来源映射，无法处理动态生成或多模态信息；且方法在未知或未记录的历史信息上效果有限。

---

## 558. Choosing the Second Check: Provenance-Guided Verification for AI Agents

**arXiv ID:** 2612.13974 | [PDF](https://arxiv.org/pdf/2612.13974v1)

**作者:** Parag Paul `[一作]` (RigAi / Agentic Memory Foundation), Eugene Cheng `[通讯]` (Chicory AI / Agentic Memory Foundation)

**关键词:** `Artificial Intelligence`

在多步骤自主系统中引入基于执行证据的动态验证路由（PGV），通过分析初始生成的证据链来选择专用检查器，降低共享盲区导致的错误。 创新点在于：①将验证从静态多代理面板转为基于案例执行轨迹的动态路由；②构建成本敏感的决策框架和可检验假设；③在合规任务中验证并证明该方法比传统固定检查器或元数据路由更有效。 使用技术包括：多代理面板、证据链分析、成本敏感损失函数、决策树选择器、模拟验证、与自我修正、动态集成选择（DES）等；并实现了两种专用验证器B（政策优先）和C（记录优先）。 使用的“政策-记录对账”领域数据集（由真实或仿真合规案例构成，包括清洁案例、过期政策、算术差异、冲突证据和缺失源文件），并在10,000条模拟合规运行中进行验证。 通过与9种基线策略（单一代理、同框重试、固定验证器、任务启发式、DES、同时运行两者、PGV、Oracle等）进行对比，PGV在未捕获错误率、成本/案例和延迟上均优于固定或元数据路由，表现出最佳的成本-可靠性平衡，且在模拟中比任务启发式低约30%错误率。 局限性包括：①需要高质量的执行证据链；②对专用验证器的依赖和训练成本；③在缺失上游证据时仍需人工干预；④方法在其他领域的泛化性尚未验证；⑤可能在样本分布变化时表现欠佳；⑥复杂的系统集成与调试成本。

---

## 559. ANIMACT: What Breaks When Characters Meet? A Capability Taxonomy for Multi-Reference Animated Video Generation

**arXiv ID:** 2612.13992 | [PDF](https://arxiv.org/pdf/2612.13992v1)

**作者:** Shweta Bhardwaj `[一作]` (University of Maryland), Tom Goldstein `[通讯]` (University of Maryland)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Diffusion model` `Video` `Image` `Multimodality` `Benchmark`

本文提出 ANIMACT 评测框架，针对多参考动画视频生成进行人类评估，考察角色身份、交互、动作执行及物理稳定性等多维度表现。 创新点在于将整体质量评判与针对性能力探针相结合，构建统一的评测体系，既能给出整体排名，又能精准定位模型在角色交互、身份保持、参考负荷等方面的瓶颈。 使用六款参考到视频模型（Seedance‑2.5、MiniMax‑H3、HappyHorse‑1.1、Wan‑2.7、Kling‑O3、Grok‑Imagine）生成视频，并结合人工标注与多模态 AI 评判（Gemini‑3.1 Pro、Muse Spark、Qwen‑3.8 Max）进行对比分析。 数据集为 317 条手工验证的故事，包含 64 个角色、13 个道具、每条故事 1–4 个参考图，覆盖 8 个能力模式，旨在评估单一视频中的多角色交互与身份保持。 通过整体 14 条 Rubric 评判与 27 条针对性探针评分对六模型进行比较，Seedance‑2.5 在大多数指标上领先，但整体通过率仅 6.4%，交互缺失率高达 40%，参考负荷越高外观一致性越差。 限制在于评测高度依赖人工标注，AI 评判虽能重现整体排名但对细粒度判断不足；且模型整体性能仍有限，关键交互与物理一致性仍是瓶颈。

---

## 560. DiFF3R: Distractor-Free Feed-Forward 3D Reconstruction via Cross-View Feature Completion

**arXiv ID:** 2612.15485 | [PDF](https://arxiv.org/pdf/2612.15485v1)

**作者:** Yeji Choi `[一作]` (Korea Advanced Institute Of Science And Technology), Seungryong Kim `[通讯]` (Korea Advanced Institute Of Science And Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Transformer` `Diffusion model` `Flow-based Model` `Contrastive Learning` `Neural Radiance Field` `Image` `Point Cloud` `Mesh` `Benchmark`

开发了一种基于3D基础模型特征空间的无遮挡三维重建框架，可在存在临时遮挡物的图像中恢复静态场景。 创新点在于把遮挡补全视为特征空间内的完成任务，利用流匹配网络和无遮挡特征自适应推理，且无需显式遮挡掩码，能够恢复被遮挡的静态内容。 采用DA3等3D基础模型、流匹配（Flow‑Matching）网络、DiT‑DH、对比损失、Novel‑View Synthesis分支以及基于Token的自适应推理技术。 使用自制的S4D（synthetic clean‑distractor）数据集，包含对比的清洁与遮挡图像，并在RealX3D、NeRF On‑the‑go、RobustNeRF等真实基准上评估。 与Fast3R、VGGT、π^3、DA3以及VGTW等基线比较，在各种遮挡比例下，DiFF3R在点云精度、深度误差、相机位姿误差等指标上均优于或相当于最优基线，尤其在遮挡比例高时性能优势明显。 局限性包括仍依赖一定数量的无遮挡视图；对完全被遮挡且无其他视角观测到的静态区域恢复能力有限；以及训练数据主要来自合成场景，真实遮挡的复杂性可能导致迁移效果受限。

---

## 561. What's in a Sign Token? Designing Motion Tokens for Multilingual Sign Language Generation

**arXiv ID:** 2612.15280 | [PDF](https://arxiv.org/pdf/2612.15280v1)

**作者:** Alexandre Symeonidis-Herzig `[一作]` (University of Surrey), Richard Bowden `[通讯]` (University of Surrey)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Transformer` `Large Language Model` `Contrastive Learning` `Supervised Fine-Tuning` `Video` `Text` `Multimodality`

提出了一种多语种基于残差token的手语生成模型，利用粗粒度代码与词嵌入的对齐以及细粒度解码器，实现了从文本到3D手语运动的端到端生成。 创新点包括：①只用语言模型写粗代码并通过对齐损失将其与词嵌入关联，消除对Glosses和单独文本编码器的需求；②采用残差量化和量化丢弃，迫使粗代码承载主要运动信息；③在统一协议下重新训练现有tokenizer并对比，首次系统评估token化方法；④对模型规模与预训练数据进行可控扩展实验。 主要技术包括：SMPL‑FX人体与面部姿态模型；5帧段编码+余弦基投影；三层残差向量量化；量化丢弃；对齐损失（与Llama输入嵌入的对比学习）；多通道语言模型（Llama）输出头；后向解码器；后向翻译评估（Uni‑Sign、SLT BT）。 使用的数据集：How2Sign（ASL）、CSL‑Daily（CSL）、Phoenix‑2014T（DGS）三大手语基准；预训练数据包括BOBSL、CSL‑News、YouTube‑SL‑25、Public DGS Corpus共1.55M条视频。 通过在同一协议下重新训练SOKE、M3T、SeRV等tokenizer并配合相同的back‑translation模型，比较Uni‑Sign BT BLEU‑4、SLT BT和PA‑MPJPE/MPVPE等指标。结果显示，在三种语言上，模型在back‑translation上均超越所有基线，用户研究中有74%认为其生成更贴近参考，且对齐损失与细粒度解码的 ablation 证明了对齐对生成质量的关键作用。 局限性包括：面部表情重建误差相对较大；依赖大量预训练数据和大规模语言模型，算力与数据成本高；对极少数或高细节手语表达的鲁棒性仍待验证。

---

## 562. A Spatially Composable Visual Magnitude Direction Enables Causal Control of Quantity Decisions in Vision-Language Models

**arXiv ID:** 2612.14485 | [PDF](https://arxiv.org/pdf/2612.14485v1)

**作者:** Libo Long `[一作]` (1011.ai), Jianhui Pang `[通讯]` (Guangdong Ocean University)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Multimodality`

本文通过在多模态视觉语言模型中发现并验证一种可转移的视觉数量纤维（VMF），并展示如何利用该纤维进行因果控制，从而在不同图像域和空间划分下实现数量比较的可解释与可操作。 创新点在于首次将一维线性方向定位为早期多模态层中的近似数量坐标，并证明其无需再训练即可在合成、渲染及自然图像上零样本迁移，同时提供平衡注入与移除的因果干预方法来调节模型决策。 主要技术包括：对比激活提取、主成分与线性回归分析以识别VMF，空间重构与区域对比操作来定义数值差异，平衡双向注入/移除干预以实现因果操控，及多模型对照实验验证通用性。 实验使用 500 张随机化的合成点阵作为校准数据，并在 CLEVR、CountBench（Easy/Medium/Hard）、自然图像集合等多域数据集上进行转移与评估。 通过与无干预、随机方向、正交方向以及非数量基准的对照，VMF注入可将目标成功率提升至 92.3%（α=16），并在移除实验中导致约 16.8 点的准确率下降；在不同模型间的零样本读出与干预效果呈现正相关，证明其可解释性与可操控性。 局限性包括：VMF 仅为近似数量坐标，受面积、尺寸、紧凑度等连续视觉线索影响；在某些模型（如 LLaVA）中效果不显著，说明其通用性受架构限制；以及 VMF 并未捕捉完整的符号计数能力，仅能作为训练‑free 的数量控制接口。

---

## 563. Back to Structure: Refining Object State Predictions in World Models with Latent Graph Representations

**arXiv ID:** 2612.14321 | [PDF](https://arxiv.org/pdf/2612.14321v1)

**作者:** Yipeng Li `[一作]` (University of Science and Technology of China), Xike Xie `[通讯]` (University of Science and Technology of China)

**关键词:** `Machine Learning` `Robotic Intelligence` `Graph Neural Network` `World Model` `Video` `Sequential`

提出一种名为RelWorld的图结构插件，能够在不重新训练预训练世界模型的前提下，通过显式关系建模提升其预测性能。 创新点在于同时实现历史依赖的离散交互模式用于输入端的关系消息路由和连续有向权重的状态细化，用以兼容多种宿主架构并实现低成本的后训练。 采用图神经网络、离散模式推理、连续关系权重、正则化状态细化以及低阶训练等技术，构建输入侧与输出侧双向关系适配模块。 使用视频预测（ButtonPress、BlockPush、Sketchy、Grid）、物理场景理解（CLEVRER、Physion）以及目标驱动规划（PushT、Rope、Granular）等六个数据集进行实验验证。 与未改造的宿主模型以及C‑SWM、IGNS、LoRA、Frame2Freq、VAPT、DyFN等插件对比，平均LPIPS下降21.17%，在PlaySlot/​ButtonPress上最高可达56.21%下降；PSNR提升数dB，规划成功率提升约6%；整体提升显著且训练成本仅占宿主训练时间的5%以内。 局限性包括：只能在已有的物体级表示上工作，需依赖宿主模型冻结；对更长预测时间窗、非物体化表示以及极端交互场景的适应仍需进一步研究。

---

## 564. Morph-VTON: Morphology-aware Virtual Try-on for Individualized Garment Adaptation

**arXiv ID:** 2612.14561 | [PDF](https://arxiv.org/pdf/2612.14561v1)

**作者:** Tongze Wang `[一作]` (East China University of Science and Technology), Jing Zhang `[通讯]` (East China University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Diffusion model` `Vision Language Model` `Image` `Text`

利用单张图像估计的3D人体形状实现个性化服装试穿。 提出多尺度形态感知适配器与人-服装语义交互模块，使服装渲染能够精准反映局部体形差异。 采用扩散模型结合深度、法向图、文本提示以及跨模态注意力机制。 在 VITON‑HD 与 DressCode 两个数据集上进行评估。 与多种基准相比，Morph‑VTON 在 FID、KID 以及用户研究的形态适配指标上均优于现有最优方法，表现卓越。 对遮挡或宽松服装导致的体形估计不准确仍是局限，未来需进一步考虑不确定性。

---

## 565. From Software Engineer to Vibe Coder: How LLMs are Redefining Computer Programming

**arXiv ID:** 2612.14747 | [PDF](https://arxiv.org/pdf/2612.14747v1)

**作者:** Tailia Malloy `[一作]` (University of Luxembourg), Tegawendé F. Bissyandé `[通讯]` (University of Luxembourg)

**关键词:** `Software Engineering` `AI Code Assistant` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

提出了 Cognitive Software Engineering（CogSE）框架，基于认知科学对 AI 编码代理进行建模，并在实验中实现了一个基于实例学习的模型，用于对 Python 代码片段进行六分类（安全与五种错误类型） 创新点在于：①将认知模型嵌入编码代理，使其能够为不同开发者生成个性化、可解释的推理；②通过实例学习预测个体开发者对生成代码的接受与理解；③在实验中首次比较了加入解释的代码嵌入与纯代码嵌入对学习效果的影响 使用技术包括：实例学习（IBL）、代码与解释的嵌入表示、Gemini LLM（用于对比预测器）、自定义权重更新策略（Extreme/Large/No update）以及实验框架中的记忆管理与反馈循环 数据集为 1000 条人工生成的 Python 代码片段（500 安全、每种错误 100 条），每条代码配有模块文档字符串；实验中使用 100 条测试片段进行交互式分类 比较方法：在预先填充记忆的实验中，极度更新率下代码+解释的准确率为 59.58%，代码单独为 52.57%；在无预填充、在线更新实验中，IBL 预测与代码分类器的一致率约 47%，与 Gemini LLM 预测的 41% 相比略高；总体准确率低于 50% 的 always‑safe 基线，显示模型仍有提升空间 局限性包括：使用的模板代码过于简化，缺乏真实项目的多样性；实验仅为仿真，没有人类参与验证认知模型的真实性；对多模态输入的支持有限；实例学习对嵌入相似度的依赖可能在真实代码中表现不佳

---

## 566. Gluttony: Safely Feeding the Hubris Embedded Kernel a Second Core

**arXiv ID:** 2612.15415 | [PDF](https://arxiv.org/pdf/2612.15415v1)

**作者:** Roman Meier `[一作]` (ETH Zurich), Timothy Roscoe `[通讯]` (ETH Zurich)

**关键词:** `Operating Systems` `Time Series` `Benchmark`

将单核微内核 Hubris 通过引入轻量级 Ghost 任务和跨核 IPC 机制，升级为多核微内核，并保持同步阻塞 IPC 的语义。 提出 Ghost 任务作为跨核通信代理，既能保留单核优先级调度顺序，又能实现真正的并行；同时设计了跨核 Lease 检查、生成同步与故障镜像机制，使单核应用可无改动迁移到多核。 利用 Hubris 微内核、轻量级 Ghost 任务、序列锁、硬件 FIFO、IPI、共享缓冲区和 Lease 系统调用等技术实现跨核同步与异步 IPC。 使用自定义的微基准测试集（消息大小、竞争场景、共享服务器等）以及真实的工业 IoT 传感器流水线应用作为评测案例。 通过比较单核与跨核的延迟、吞吐量、竞争情况以及在不同任务划分配置（single、split、cross‑alarm、badsplit）下的性能，实验显示跨核实现平均 75% 通过率提升，IoT 流水线 1.75 倍吞吐率，跨核跳转的报警延迟提升约 24%，整体延迟提升低于 4 倍。 仅支持两颗同质核心、需要共享地址空间、Ghost 任务数量随任务数线性增长、对核心间信任假设较高、在多核心数量扩展时可扩展性受限。

---

## 567. Exact Request Reuse for Regression Testing in Retrieval-Augmented Generation

**arXiv ID:** 2612.14597 | [PDF](https://arxiv.org/pdf/2612.14597v1)

**作者:** Umesh Tharuka Malaviarachchi `[一作]` `[通讯]` (Xylos Labs), Umesh Tharuka Malaviarachchi (Xylos Labs)

**关键词:** `Computation and Language` `Retrieval` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

在文档更新后，提出一种Exact reuse重测协议，利用完整请求哈希重用已有答案并重新评分，减少回归检测生成调用。 创新点在于将完整请求（包括检索结果、模型设置等）序列化成哈希，实现输出重用与更新参考的独立判定，显著降低重测成本并保持回归检测准确性。 技术包括版本化检索增强生成、SHA‑256请求指纹、基于完整请求的重用策略、调用预算调度与自动化回归判定。 使用VersionQA‑Software（Go、pandas、CPython）软件文档快照和HoH‑QAs（时间标记的Wikipedia问题）两大数据集。 在软件案例中重用率为81/172，HoH案例为12/128；在固定调用预算（91次）下能恢复所有回归；上下文深度变化时准确率差异显著，Token成本可降至≈78%。 局限包括仅在CPU量化小模型上验证；未覆盖大模型、GPU或API部署；检索器、分块或开放式答案的适用性未评估；依赖decoder可重复性和两选项语法。

---

## 568. AuthorityKV: Preventing Authority Reversals in KV-Cache Compression

**arXiv ID:** 2612.14376 | [PDF](https://arxiv.org/pdf/2612.14376v1)

**作者:** Xingjian Zhang `[一作]` `[通讯]` (Carnegie Mellon University), Xingjian Zhang (Carnegie Mellon University)

**关键词:** `Computation and Language` `Compression` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

研究 KV‑cache 压缩导致的指令优先级逆转问题，并提出在压缩时先按权威等级排序、后再按原评分排序的压缩规则，保持预算不变 创新点是提出了训练‑free 的层级优先级规则（protected → eligible → demoted），能在任何基于评分的压缩器上实现权威优先，显著降低压缩引发的指令冲突 技术包括 KV‑cache 压缩（StreamingLLM、H2O、Knorm 等）、分层权威分级（系统/开发者＝protected，工具/检索=demoted），以及文本检测器与句子级边界标注来确定层级 数据集包括自构造的 400 条冲突样本（系统/用户、开发者/用户、系统/工具等五类关系）及 100 条无冲突控制；以及公开评测集 System‑IFEval、LongBench（带注入指令） 比较方法：在三大 7B/9B/14B 指令调优模型上，以 20%/40% KV 比例对三种压缩器进行对照；使用精确的冲突判定、二元 McNemar 统计和 Bootstrap 评估。性能显示：压缩前 0% 逆转，压缩后 2,055/7,200 冲突被逆转；加入角色/来源元数据后降至 176；加检测器降至 52；标注边界后恢复到 0%，在标准任务中系统提示合规率从 8%‑62% 提升至 48%‑62%。 局限性：冲突样本人为且答案简短；评测仅覆盖指令遵循与问答，未涉及多步推理或代理；无法全面反映真实部署中多语言、隐式授权及动态攻击场景

---

## 569. ReaDMi: Task-Aware Optimization of Reasoning Data Mixtures for Large Language Model Post-Training

**arXiv ID:** 2612.14277 | [PDF](https://arxiv.org/pdf/2612.14277v1)

**作者:** Gautam Singh `[一作]` (Lawrence Livermore National Laboratory), Bhavya Kailkhura `[通讯]` (Lawrence Livermore National Laboratory)

**关键词:** `Machine Learning` `Optimization` `Data-Centric Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了 ReaDMi，一种基于因式分解多属性标签的推理后训练数据混合优化框架，利用代理训练和回归搜索自动发现最优数据组合。 创新点在于将推理数据设计转化为任务条件下的多属性混合优化，使用因式分解参数化消除组合爆炸，并证明代理回归在更大模型/数据规模下可迁移。 采用 Dirichlet 采样探索混合空间、7B 代理训练收集混合-性能 swarms、GBM 回归预测验证损失，最终在亿级候选混合中取平均得到最优混合。 使用 OpenThoughts‑3（120 万条链式推理数据）作为训练集，并在 AIME、MATH‑500、LiveCodeBench 与 GPQA‑D 四个基准上评估。 与手工、Chameleon、随机三种基线对比，ReaDMi 在更大模型（4B/7B）和更大数据（20k→40k）下，平均 pass@1 显著提升，尤其在 AIME 与 LCB 任务上表现最优。 局限在于需手动标注多属性标签、代理训练成本高、对极少量高质量任务数据的适用性未验证，以及对连续任务或动态课程设计的适配尚未探讨。

---

## 570. Unsafe Higher-Order Recursion Schemes Can Generate Non-Context-Sensitive Word Languages

**arXiv ID:** 2612.15314 | [PDF](https://arxiv.org/pdf/2612.15314v1)

**作者:** Yuya Uezato `[一作]` `[通讯]` (CyberAgent, Inc.), Yuya Uezato (CyberAgent, Inc.)

**关键词:** `Formal Languages and Automata Theory`

构造了一个固定的无安全约束的高阶递归方案（最高阶数为 7），其生成的单词语言在 2‑EXPTIME 完备；更一般地，给定任意整数 m≥1，构造了一个阶数不超过 m+5 的无安全递归方案，其单词语言为 m‑EXPTIME 完备。 证明了无安全高阶单词语言不一定是上下文相关的，否定了所有无安全高阶单词语言都属于上下文相关的猜想，并且给出了阶数 7（及更高阶数）下的语言与上下文相关语言的严格区分。 核心技术包括：
- 利用两向非确定性高阶栈自动机作为硬件来源；
- 通过“池”与“计数”机制实现对输入指针与命名的模拟；
- 使用“审核”段强制要求完整命名集的保留；
- 对非确定性选择进行“承诺”式处理，保证每次选择都返回确定的名称码；
- 通过固定的递归方案编译为外部 OI 递归方案，保持高阶顺序不超过 k+4（或 k+3 对于树输出）。 无（理论性工作，无实验数据集）。 通过对比已知的上下文相关性结果与本工作得到的 2‑EXPTIME（及 m‑EXPTIME）完备性，证明了该方案的语言在复杂度上远超上下文相关语言。上界分析表明，任何固定的高阶递归方案的成员检索问题在 k+4 阶次时可以在 (k+3)-fold 指数时间内解决。 限制：
- 仅展示阶数为 7（及更高阶数）的例子；不确定是否存在更小阶数的非上下文相关无安全语言；
- 只证明了存在至少一种无安全语言不属于上下文相关，未证明所有无安全语言都如此；
- 对于阶数 3–6 的无安全语言是否上下文相关仍未得到解答；
- 该构造主要是理论证明，不涉及具体实现或优化。

---

## 571. Frame-Level Stuttering Event Detection: A Study of Strong, Weak, Mixed, and Cross-Lingual Supervision

**arXiv ID:** 2612.15101 | [PDF](https://arxiv.org/pdf/2612.15101v1)

**作者:** Petar Sušac `[一作]` (University of Zagreb), Sebastian P. Bayerl `[通讯]` (Rosenheim Technical University of Applied Sciences)

**关键词:** `Sound` `Classification` `Transformer` `Supervised Fine-Tuning` `Audio` `Time Series` `Sequential`

本文实现了基于Whisper编码器的帧级抖动事件检测模型，并在强监督、弱监督、混合监督以及跨语言适配等多种训练策略下进行系统评估。 创新点在于首次将多实例学习与帧级检测结合、比较不同监督方式（全监督、弱监督、混合监督、合成预训练）以及在低资源语言下的跨语言迁移，并验证了帧级预测可用于计算Speech Efficiency Score。 主要技术包括Fine-tuned Whisper语音编码器、纯帧级分类器、Attention-based MINN模型、加权二元交叉熵损失、滑动窗口输入以及多种评估指标（段级/事件级F1、SES）。 使用的数据集包括时标标注的CASA、KSoF-时间戳版，以及弱标注的SEP-28k-E、KSoF-片段版和合成的VCTK-TTS，覆盖英语和德语两种语言。 通过与各监督策略和输入窗口长度的交叉实验，发现全监督+长窗口能获得最高帧级F1；混合监督可提升跨语料泛化；弱监督在无时间戳数据时可弥补性能差距；合成预训练效果不佳；跨语言零射击长窗口表现最佳。 局限性包括：仅进行二分类而非多类别抖动识别；跨语言实验仅限英语/德语两种语言；数据量有限，尤其是时间戳数据；缺乏与现有框架的直接比较；未进行临床验证。

---

## 572. SpireNet: Search-Free Reinforcement Learning across Six Characters in Slay the Spire 2

**arXiv ID:** 2612.14299 | [PDF](https://arxiv.org/pdf/2612.14299v1)

**作者:** Haobo Huang `[一作]` `[通讯]`, Haobo Huang

**关键词:** `Machine Learning` `Reinforcement Learning` `Transformer` `Sequential` `Benchmark`

为《Slay the Spire 2》构建并公开了六个角色特定的强化学习策略SpireNet，并在 6,000 条标准 seed‑game 组合上进行贪婪部署与评估。 首次将异步 PPO 与 Transformer 端到端实体编码相结合，采用分阶段训练、教师演示、供牌练习以及外部 logit  steering 等技术，形成可在六种角色中均衡表现的 search‑free 策略体系。 使用异步 PPO、Transformer 端到端实体编码、离线模仿、在线蒸馏、事件编码表、以及 Rust/Win 评估主机等技术实现策略学习与部署。 依赖《Slay the Spire 2》官方游戏引擎（build 0.114.0）及其 1,000 条/角色、2,400 条独立 seed 生成的数据集，辅以额外的测试 seed 用于比较实验。 通过同一 seed 的对比、固定计算预算与固定在线更新的实验、供牌练习与自然起始、外部奖励倾斜、观察资源变更以及离线模仿等方法评估；整体 win rate 91.83%（相较旧版提升 0.65 pp），但不同实验间提升与退步交错出现。 缺乏足够的独立训练复制、对未见 seed 的泛化评估有限、对人类玩家表现的对比缺失、以及对观察/主机版本差异对策略稳健性的深入分析不足。

---

## 573. SHAPE: Shift-Aware Preference Alignment for Probabilistic Time Series Forecasting

**arXiv ID:** 2612.13760 | [PDF](https://arxiv.org/pdf/2612.13760v1)

**作者:** Xiaoyang Li `[一作]` (Adelaide University), Quan Z. Sheng `[通讯]` (Beijing Normal-Hong Kong Baptist University)

**通讯引用:** 26223 | [OpenAlex ID](https://openalex.org/A5080744092)

**关键词:** `Machine Learning` `Diffusion model` `Stochastic Differential Equation` `Time Series`

本文提出了 SHAPE，一种针对分布移位的偏好对齐框架，用以后置训练条件扩散时间序列预测模型，使其在分布移位场景下仍能保持概率预测的准确性与校准性。 创新点包括：①将分布移位视作偏好对齐问题，构造基于位置和尺度失配的偏好样本；②在扩散模型中引入参考锚定的 Diffusion‑DPO 优化，且采用 patch‑wise 权重捕捉局部移位；③利用 SDEdit 风格的轨迹投影使负样本与模型去噪轨迹一致；④实现后置训练无需额外候选生成，易于迁移到不同基线。 主要技术包括条件扩散模型、Direct Preference Optimization (DPO)、SDEdit 轨迹投影、Patch‑wise 位置/尺度权重、非平稳性指标 (NSI)、连续排名损失 (Diffusion‑DPO) 以及 CRPS、QICE、MSE 评估。 实验使用九个真实多变量时间序列数据集：ETTh1/2、ETTm1/2、EXG、Weather、Solar、Traffic、ECL。 与多种基线（TMDM、Diffusion‑TS、NsDiff、CW‑Diff、CCDM、MMPD、D^3U）在 CRPS、QICE、MSE 上进行对比，SHAPE 在 7/9 数据集上取得最优 CRPS，尤其在高非平稳性（高 NSI）数据集提升 4–5%，在高移位场景的性能提升最为显著，同时保持或改善校准和点预测精度。 局限性：当前仅针对位置与尺度移位构造偏好样本，未能覆盖形状扭曲、因果时间移位等更复杂的分布移位模式。

---

## 574. Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry

**arXiv ID:** 2612.15332 | [PDF](https://arxiv.org/pdf/2612.15332v1)

**作者:** Kristian Dalland `[一作]` (University at Buffalo), Ehsan Esfahani `[通讯]` (University at Buffalo)

**关键词:** `Machine Learning` `Optimization` `Explainability and Interpretability` `Transformer` `Supervised Fine-Tuning` `Time Series` `Tabular` `Sequential`

提出了一种基于GPU级多通道遥测的底层预测-校正（BUPC）框架，用于在5分钟和30分钟内对AI数据中心GPU功耗进行分钟级精确预测，并将其聚合为整体功耗以辅助冷却系统调度。 创新点在于：①将单个GPU功耗预测与整体聚合相结合，利用量化PatchTST预估量化分位数；②设计了自适应跨通道校正网络，实时更新并改进预测误差；③通过聚合不确定性量化和自适应保形预测，实现可解释的置信区间；④系统性评估了底层预测与直接聚合预测的优劣。 技术主要包括：量化PatchTST（Transformer变体）用于生成多分位数预测；轻量级自适应跨通道校正网络；在线校正和自适应保形预测；梯度提升树和基准LSTM、零射程PatchTST等对比模型。 使用MIT Supercloud数据集（TX-GAIA系统，NVIDIA V100 GPU），包含30天（Aug 17–Sep 15 2021）的10秒间隔遥测（功耗、利用率、内存活动、温度等六通道）和对应的冷却系统仿真数据。 与LSTM、零射程PatchTST（整体聚合）、PC-Total等基线模型比较，BUPC在5分钟和30分钟平均绝对误差分别为0.347 kW和0.560 kW，均低于基线，MASE分别降低约9.5%和3.9%；在概率预测上提升了分位数覆盖率；在冷却功耗仿真中，GPU功耗预测误差虽显著降低，但对冷却功耗的提升有限。 局限性包括：①对突发同步GPU功耗下降事件预测不佳，导致置信区间可靠性下降；②长时程（30分钟）中作业的到达/离开未被显式建模，影响预测准确度；③冷却功耗预测受模拟模型不确定性和冷却系统动态的影响，不能充分体现GPU功耗预测改进；④仅在单一数据中心和仿真环境中验证，缺乏对不同工作负载和真实冷却系统的泛化评估。

---

## 575. Idunn: Closing the Gap Between Resource Controllers and the Real Systems They Control

**arXiv ID:** 2612.13934 | [PDF](https://arxiv.org/pdf/2612.13934v1)

**作者:** Qiushi Lin `[一作]` (University of Texas at Austin), Jovan Stojkovic `[通讯]` (University of Texas at Austin)

**关键词:** `Operating Systems` `Optimization` `Safty and Privacy` `Computational Efficiency` `Large Language Model` `Time Series`

开发了 Idunn 框架，自动在运行时扩展资源控制器的系统模型，并通过在线保护和离线演化来避免 SLO 违例。 核心创新在于：① 将控制器的系统模型显式化为可检验的排队/流体模型；② 通过残差排名和调用图定位模型缺口；③ 采用 LLM 代理进行诊断和最小化改动的离线演化；④ 在线安全极限策略快速恢复 SLO。 使用的技术包括：神经网络负载预测器与动作提议器；显式安全包装器（闭式屏蔽 + 流体模拟）；Z3 约束求解和 TLA+ 模型检查；大语言模型（Claude Opus）进行诊断和代码生成；流量路由与资源调度的在线保护。 实验数据来源于 DeathStarBench 的三款微服务应用（SocialNetwork、HotelReservation、MediaMicroservices），使用公开的 Azure 追踪作为负载，部署在 10 节点集群上，并在不同的运行时条件（请求混合变化、共占用作业、CPU 频率限制、网络带宽限制）下进行测试。 与现有的两款最先进控制器（Sinan、Autothrottle）以及它们的演化版进行对比。Idunn 在所有实验中将慢请求率平均降低 27–37 倍，并且在满足更低 SLO 违规的同时，平均使用 46% 更少的 CPU 核心；演化版控制器虽有所改进，但仍不及 Idunn 的效率与鲁棒性。 局限性包括：离线演化需要数小时且不在关键路径；安全极限策略在短期内会浪费资源；LLM 代理的诊断和代码修改可能产生错误；模型扩展依赖于预先定义的可观测特征，仍可能无法覆盖极端或未知的运行时情况。

---

## 576. A Constant-Competitive Algorithm for Online Metric Matching on the Line with $o(\log n)$ Amortized Recourse

**arXiv ID:** 2612.15455 | [PDF](https://arxiv.org/pdf/2612.15455v1)

**作者:** Tsubasa Harada `[一作]` `[通讯]` (Institute of Science Tokyo), Tsubasa Harada (Institute of Science Tokyo)

**关键词:** `Data Structures and Algorithms` `Optimization` `Computational Efficiency`

设计了一种在线线性度量匹配（Online Metric Matching）算法，允许在新请求到来时重新分配已有请求，从而在保证 (3+ε) 竞争比的同时，将平均重分配次数压缩到 O(ε⁻³√log n)。 创新点在于：
- 通过在 RM（Robust Matching）基础上引入分块重建与级别/区块索引，突破了以往 O(log n) 递归代价的瓶颈；
- 证明在任意输入下可将平均重分配量降至 √log n 的阶，保持常数竞争比；
- 提出了精细的成本与重分配分析框架，可推广到其他带重分配的在线问题。 核心技术包括：
- RM 算法的搜索区间与森林结构；
- 通过长度层次与成本层次定义总层级，并按区块分组实现批量重建；
- 使用双重匹配组合（操作 𝒞）和原始边固定策略保证成本控制；
- 结合多层级的递归与子树成本上界，得到重构次数的精细上界。 无实验数据集，论文为纯理论分析。 与以往工作对比：
- 先前的 deterministic O(3)-competitive 算法需要 O(log n) 平均重分配；
- 该工作将平均重分配降至 O(√log n)，竞争比保持在 3+ε；
- 通过对 ε 取任意 0<ε≤1，可在保持常数竞争比的前提下获得更低的重分配量；
- 证明表明该算法在所有可能输入上都满足所述竞争比与重分配上界。 局限性：
- 仅针对线性度量空间，尚未扩展到一般度量；
- 竞争比仍为 3+ε，未能突破 3 的下界；
- 递归代价依赖于 ε，ε 越小递归代价越大；
- 需要完整预知所有服务器位置，且实现上对 RM 的重建与级别管理有一定复杂度。

---

## 577. DACE: Dynamic and Adaptive Concept Erasure for Text-to-Image Diffusion Models

**arXiv ID:** 2612.14849 | [PDF](https://arxiv.org/pdf/2612.14849v1)

**作者:** Renyang Liu `[一作]` (National University of Singapore), Wei Zhou `[通讯]` (Yunnan University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Safty and Privacy` `Transformer` `Diffusion model` `Vision Language Model` `Image` `Text` `Multimodality`

提出了一种动态自适应概念消除框架（DACE），在文本到图像扩散模型中针对不同目标概念自适应地选择可编辑模块并构造概念特定的语义子空间，实现对违规或不良概念的抑制，且保持非目标生成质量。 创新点在于：①概念自适应模块定位——根据梯度归一化的Z分数动态确定需要编辑的U‑Net子模块；②概念特定语义子空间构造——先去除与良性语义相关的成分，再通过SVD提取多维目标方向；③闭式子空间编辑与稀疏化优化相结合，使用保留与锚点约束在局部模块内细化抑制。 使用的技术包括：梯度归一化模块响应分析、Z-score标准化、SVD子空间学习、闭式权重投影、基于掩码的稀疏化梯度优化、以及在Stable Diffusion v1.5 U‑Net和文本编码器上实施。 主要使用的数据集为COCO‑30K（构建参考模块分布及评估生成质量）、I2P（显式内容消除评估）和Imagenette（目标对象消除评估），以及风格消除基准（多艺术家风格）。 与SLD、ESD、UCE、SPM、SPEED、ScaPre、CAD、SalUn等现有消除方法对比，DACE在显式内容消除上检测率降低48.7%，在对象消除的被抹除类准确率最低（0.6%）且谐波均值最高（0.861），在风格消除的目标风格相似度最低、分离度最高（提升32.8%），整体保持了与原模型相近的FID与CLIP得分。 局限性包括：①目前仅支持单概念消除，未直接处理多概念或联合消除；②对新型扩散架构（如Stable Diffusion 2.x、Latent Diffusion 2）需进一步验证；③子空间构造对提示词质量和语义词典依赖较大，可能在低资源语言或专业领域中效果不佳；④在极端对抗性提示下仍存在少量违规生成。

---

## 578. 3D INRs that Fit: Implicit Neural Representations for MRI Reconstruction on Various Datasets and Hardware

**arXiv ID:** 2612.13957 | [PDF](https://arxiv.org/pdf/2612.13957v1)

**作者:** Daniel Marius Haselbeck `[一作]` (Technical University of Munich), the PREDICTOM consortium `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Biomedical Data` `Magnetic Resonance Imaging`

提出一种利用全三维隐式神经表示（INR）实现多对比MRI体积重建的方法，能够在保持显著一致性的同时节省内存和计算资源。 创新点在于将完整体积映射到单一3D INR网络，并通过梯度累积实现大体积训练，突破传统片层网络的局限，并与传统2D、块级INR以及经典重建方法直接对比。 采用哈希网格编码+MLP结构，结合K空间数据一致性损失和可选TV正则化，使用梯度累积在显存受限的GPU上完成全3D训练。 使用多对比MPnRAGE（12个T1/T2反转恢复时间）与单对比MPRAGE（12个T1加权），并在合成BrainWeb数据上进行超参数调优。 在相同的加速率（R≈20）下，3D INR在PSNR/SSIM上优于片层和块级INR，且参数量更少、重建时间与传统方法相当；在不同硬件/数据集上也能保持与CG‑SENSE、PICS、LLR相近的质量。 限制包括：块级INR需要针对不同GPU和块大小重新调参；过度正则化可能导致细节模糊；在低加速率或单对比数据下，传统方法仍能以更低成本达到相近质量。

---

## 579. SeeWorld: From Solving Physics to Seeing Physics

**arXiv ID:** 2612.14728 | [PDF](https://arxiv.org/pdf/2612.14728v1)

**作者:** Kun Xiang `[一作]` (Sun Yat-sen University), Xiaodan Liang `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Physics Related` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

我们提出了一个名为 "PhysicsBench" 的基准，包含 551 个物理场景的三元组（纸面题、模拟视频、真实视频），用于评估视觉语言模型在不同证据层级下的物理推理能力。 创新点在于将文本、仿真视频和真实视频完全对齐，构建统一的量化推理任务；同时系统分析模型在从纸面到视频的迁移过程中的误差来源，并揭示视觉测量与事件对齐的核心瓶颈。 使用大规模 VLM（GPT、Gemini、Claude、Qwen 等）在零样本设置下进行推理，并利用 LMMS‑Eval 进行评测；结合摄像机标定、三维重建、过程级错误分析以及自动判定器来评估和诊断模型的推理流程。 自建数据集包含 551 个对齐三元组，覆盖七类经典力学（运动学、力学、能量、机械参数、距离估计）和 57 对模拟/真实场景，共计 1,653 道量化问题。 通过在纸面题上使用精确匹配、在视频上使用 Accuracy@10% 的方式，对 28 个 VLM 进行零样本评估，结果显示模型在纸面题上能达到 96% 以上的准确率，但在模拟视频和真实视频上的准确率分别仅为 52% 与 25%，同一三元组在所有三层同时正确的比例不足 15%。 局限性包括：仅覆盖七类经典力学，未涵盖更复杂或交互性更强的物理现象；过程诊断仅基于两名自动判定器，标注规模有限；真实视频录制条件受限，未探索更广泛的环境与摄像机设置。

---

## 580. Towards Safe Robotic Perception: A Black-Box Defense Against Typographic and Visual Jailbreak Attacks in LVLMs

**arXiv ID:** 2612.14241 | [PDF](https://arxiv.org/pdf/2612.14241v1)

**作者:** Ahmed Abdelnaby `[一作]` (Washington State University), Mohamed Elmahallawy `[通讯]` (Washington State University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Safty and Privacy` `Adversarial Attack` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

提出一种黑盒、训练无关的推理时防御框架 VLMPurifier，用于检测并去除 LVLM 的结构化视觉攻击，确保机器人决策安全。 核心创新在于：① 单查询双锚文本构造；② 基于 MobileSAM 的轻量分割与 RBF 去冗余；③ 用 CLIP 对每个候选区域的对比度差进行语义一致性判定；④ 仅对被判定为攻击的区域进行局部抠图再推理，避免全局失真。 技术组合包括：MobileSAM 分割、CLIP 语义对比、OpenCV Telea 缺口抠图、RBF 余弦相似度缓存、双锚 CLIP 文本扰动。 在多种攻击基准上评测：MM‑SafetyBench、FigStep、JailBreakV‑28K、SCAM 及其子集，覆盖文本注入、视觉 jailbreak、字体攻击等。 与八种现有防御/检测方法（GPT‑4V、GradSafe、MirrorCheck、CIDER、JailGuard、HiddenDetect、AdaShield、VLGuard）对比，VLMPurifier 在 AUROC、AUPRC、ASR 等指标上普遍领先，攻击成功率降至 0% 左右，推理延迟仅约 2.2 s。 局限在于：对隐蔽或分布式扰动效果有限；依赖分割与抠图质量，可能误删关键信息；目前未针对自适应、时间/实体攻击进行评估。

---

## 581. CaP-Safe: Benchmarking Adversarial Robustness of Agent-Generated Robot Programs

**arXiv ID:** 2612.13899 | [PDF](https://arxiv.org/pdf/2612.13899v1)

**作者:** Zijian Zhang `[一作]` (University of Wisconsin-Milwaukee), Sandeep Pisharody `[通讯]` (MIT Lincoln Laboratory)

**关键词:** `Robotics` `Robotic Intelligence` `Adversarial Attack` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

提出了一个针对编码代理生成的机器人程序在开发和部署阶段的对抗鲁棒性基准，评估其安全性和任务完成度 首次将工业级ISO 12100安全属性融入机器人程序安全基准，并揭示任务成功并不能保证安全；发现开发/部署攻击对安全的影响远大于任务完成 使用大型语言模型驱动的编码代理、Isaac Sim仿真、物理机器人(TidyBot++)、定制对抗攻击脚本、VLA策略训练和代码审查工具 包含11个工业操作任务的基准数据集（包含任务目标与对应安全属性），在Isaac Sim与真实机器人上收集结果 与八个不同提供商的编码代理对比，评估任务完成率与安全得分；在对抗攻击下安全得分平均下降28‑32%，任务完成率下降仅11‑15%；同时评估代码审查和迁移至新硬件/策略的鲁棒性，发现安全缺陷能传播到下游策略 局限包括：基准任务仍有限且主要基于仿真；攻击仅覆盖单一信息改动；缺乏对更复杂对抗情景的评估；审查者的可靠性不足，且对安全属性的说明仍需改进

---

## 582. Pokee-Isaac 28B: A 10M-Token Context Efficient Agentic Model

**arXiv ID:** 2612.13717 | [PDF](https://arxiv.org/pdf/2612.13717v1)

**作者:** Zheqing Zhu `[一作]` (Pokee AI), Jared Ee `[通讯]` (Pokee AI)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text`

研发并公开了 Pokee‑Isaac 28B，一款 28B 参数的非解码器 LLM，能够在单块 GPU 上支持 10M-token 的长上下文，且具备完整的代理（工具调用、多轮交互、终端执行）能力，可在本地或边缘设备部署。 创新点包括：① 通过非解码器架构在保持 10M-token 上下文完整性的同时显著降低推理成本；② 设计了高效的 prefill 与 decode 机制，使预填吞吐随上下文长度提升而非线性增长；③ 在保证数据主权与安全的前提下，提供可在 VPC/on‑prem/on‑device 的完整边界部署方案；④ 支持多平台加速（NVIDIA、Intel Arc、Qualcomm Snapdragon），实现了跨硬件的高效推理。 技术手段主要涵盖：大规模长上下文 Transformer（非解码器）、高效内存管理与压缩、上下文保留与检索算法、工具调用与状态管理协议（Model Context Protocol）、多任务多工具推理框架、以及针对不同硬件的量化与优化。 使用的数据集与基准包括：RULER、MRCR v2、Berkeley Function Calling Leaderboard v4、τ³-bench、MCP Atlas、Terminal‑Bench 2.1、DecodingTrust‑Agent Platform (DTAP)。 比较方法：在统一的基准环境与超参数下，将 Pokee‑Isaac 与 GPT‑5.6 Luna、Gemini 3.5 Flash Lite、Claude Haiku 4.5、Nemotron 3 Super 120B、Qwen 3.5 122B 进行对比。性能表现：在 RULER 上持续保持 93%+ 分数至 10M-token，MRCR v2 上在 1M-token 仍达 0.5；BFCL 总分 70.94，略高于同类云模型；τ³ 平均 0.662，领先；MCP Atlas 覆盖率 74.59%，仅次于 GPT‑5.6 Luna；Terminal‑Bench 2.1 任务通过率 65.1%；在安全评测 DTAP 中，Direct ASR 35.6%、Indirect ASR 35.2%、Combined ASR 35.6% 均为六模型中最低，显示最佳安全性。 局限性：① 仅支持文本输入，缺乏多模态（图像、音频、视频）能力；② 编码（代码生成）尚未针对性优化，相关基准未覆盖；③ 适配的硬件仍不完整（AMD 仍在开发中）；④ 受限于当前评测，某些基准（如终端任务）对模型的全面性评估有限。

---

## 583. SeaMem: Structured Evidence Access for Long-Term Agent Memory

**arXiv ID:** 2612.13756 | [PDF](https://arxiv.org/pdf/2612.13756v1)

**作者:** Zian Zhao `[一作]` (Tsinghua University), Lu Mi `[通讯]` (Tsinghua University)

**通讯引用:** 1839 | [OpenAlex ID](https://openalex.org/A5102151429)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Benchmark`

SeaMem 通过保持历史原始记录，按 Owner 划分并结合精确检索、Planner 与结构化读取三种策略，提升长周期记忆任务的性能。 其创新点在于：①将完整历史保留并以 Owner 为单位组织，②通过 Planner 在读取过程中跟踪提示，③利用结构化读取为每个 Owner 分配读取预算，三者协同实现更高效的证据访问。 使用的技术包括：LLM 生成目录与 Planner 决策、原始记录检索、结构化读取预算分配、Owner 目录与 Family 链接等。 实验使用 MemoryAgentBench 与 BEAM 两大长期记忆基准数据集。 相较于长上下文读取、RAG、结构化 RAG 以及多种记忆系统，SeaMem 在 MemoryAgentBench 上整体得分 63.3（比长上下文读取高 4.1 点，使用约一半 token），在 BEAM 上在 100K、500K、1M 三种历史长度下平均得分 0.54/0.54/0.52，保持平坦且超过所有基线。 局限性包括：对无提示的覆盖任务表现略逊于长上下文读取；Planner 不能检测不可见缺口；多跳事实合成仍低；描述生成依赖模型且可能产生冗余；以及整体 token 消耗较大。

---

## 584. Unlocking AI Usage Data for Labor Market Research: Design Choices and Tradeoffs

**arXiv ID:** 2612.15240 | [PDF](https://arxiv.org/pdf/2612.15240v1)

**作者:** Matthew Sharp `[一作]` (Oxford Martin AI Governance Initiative), Rishi Bommasani `[通讯]` (Stanford Institute for Human-Centered Artificial Intelligence)

**关键词:** `Computers and Society` `Safty and Privacy` `Large Language Model` `Text` `Tabular` `Review/Survey Paper` `Benchmark`

该论文综述了Anthropic、OpenAI、Microsoft与Google等主要AI开发者的使用数据分析，识别并归纳了现有研究的八大局限，提出了一个双层（公开报告与受控研究访问）的使用数据报告框架，并讨论了各利益相关方在实现该框架中的角色与所需的保障措施。 创新点在于：①首次系统性梳理并量化了使用数据分析的报告与测量问题；②提出了可操作的两层报告标准，既能实现跨平台可比性，又能在保密层面支持学术研究；③明确了技术与数据治理的结合路径，为未来AI劳动力市场研究奠定了可复制的框架。 技术方面采用了税onomy映射（O*NET、SOC、ATUS等）、分类器（语言模型分类任务与工作与非工作）、安全数据清洁室（数据脱敏）以及隐私保护聚合算法；在框架设计上结合了标准化规范与可扩展的治理机制。 使用的数据集包括Anthropic的Claude对话记录、OpenAI的ChatGPT/Codex会话、Microsoft的Copilot与M365聊天日志、Google的Gemini/AI Mode交互，以及公开的职业与工作时间数据库（O*NET、SOC、ATUS、劳动力调查、职位发布数据等）。 比较方法主要是对不同开发者报告的任务/工作分类、用户计数、活跃用户数进行对齐与交叉验证，利用共同的O*NET层级进行聚合；但因分类器、采样频率与数据范围差异，当前比较受限，性能表现取决于各自的标准化程度，框架旨在通过统一定义提升可比性与可度量性。 主要局限包括：①报告层面缺乏统一标准导致不可比、不可加总；②未报告的企业与云端使用数据导致样本不完整；③用户自选与平台差异导致代表性不足；④工作/非工作与职业归属的自动判别准确性有限；⑤新任务识别与补充税onomy的滞后；⑥对自动化与增补效果的区分仍为描述性，缺乏因果证据；⑦代理式AI使用的度量尚无统一工作流程定义，难以跨产品比较。

---

## 585. git-signoff: Bringing Human Accountability Back to Agent-Powered Research

**arXiv ID:** 2612.13894 | [PDF](https://arxiv.org/pdf/2612.13894v1)

**作者:** Jerry Lin `[一作]` (Boston University), Jerry Lin `[通讯]` (Boston University)

**通讯引用:** 23494 | [OpenAlex ID](https://openalex.org/A5000640263)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

提出一种名为 Git Signoff Attestation（GSA）的协议，逆转传统代码审查流程，让审查者在合并 AI 编码器生成的代码前先通过一系列固定维度的面试，以确认其对更改的理解与风险承担；并生成空提交和 Git note 记录审查结果，形成可追溯的责任与风险日志。 创新点在于：① 将审查主体从代码作者转为审查者，要求审查者主动阐述变更原理、权衡与边界；② 通过“面试”机制捕捉隐藏假设与风险；③ 以 GSA 形式记录审查结论，确保在代码合并后仍可追踪审查过程；④ 兼顾多种审查强度（浅层、标准、怀疑）和多领域配置，满足不同代码/科研场景。 主要技术包括：Git 机制（提交、树、注记、签名）；多模型面试适配器（Claude Code、Antigravity、Codex 等）；脚本化的面试流程与自适应提问；Git note 与空提交的自动生成；CI 验证与回滚；可选的加密记录与托管；与 in‑toto 等供应链框架兼容的标准化规范。 使用的数据集与代码库为：① AI 气象仿真器（用于生成气候轨迹）的开发与维护仓库；② 与之相关的科学研究代码（如海岸风暴跟踪、自动回归与视频扩散模型对比脚本）。 对比方法：在实验仓库中进行 PR 审查，记录传统审查 vs GSA 审查的流程与结果；通过“面试”发现了隐藏的失败模式和假设，并在 PR #5、#7 中成功触发重写。性能方面：GSA 在合并速度上略有下降（视强度级别而定），但显著提升了对代码缺陷与风险的可见性，帮助及时修正错误并完善科学报告。 局限性包括：① 审查结果不等同于人类真实理解，可能被代理人代理；② 仍需人工参与，无法消除审查负担；③ GSA 仅记录风险与接受，并不能保证代码或结论正确；④ 加密记录与 CI 验证依赖外部系统，若失效可能导致审计困难；⑤ 由于目前没有系统化的实验评估，效果和效率提升仍待进一步验证。

---

## 586. vMF-CLIP: Learning Hyperspherical Concentrations through Feature Norms

**arXiv ID:** 2612.15175 | [PDF](https://arxiv.org/pdf/2612.15175v1)

**作者:** Shota Sato `[一作]` (Hitotsubashi University), Mamoru Komachi `[通讯]` (Hitotsubashi University)

**关键词:** `Computation and Language` `Retrieval` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Text` `Multimodality`

该论文将CLIP预归一化的特征幅值重新解释为von Mises–Fisher分布的浓度，并通过概率积核实现跨模态检索的改进。 创新点在于将特征范数映射为分布浓度，构造vMF-CLIP，并证明浓度相当于每对的逆温度，从而调节对比学习中的负样本权重并提升检索可靠性。 采用vMF分布、概率积核（PPK）、闭式对数归一化近似、对比学习目标以及温度链分析等技术。 使用CC3M数据进行预训练，在COCO、Flickr30k和WIT-EN三个检索基准上进行评估。 与标准CLIP（余弦相似度）、post‑hoc PPK、NormTemp等方法对比，vMF-CLIP PPK在所有方向上均提高Recall@10约0.02–0.04，并保持语义方向的可用性。 实验仅在CC3M/ViT‑B/32训练集上验证，浓度作为排序信号并非校准的置信度；温度链的关联仅为经验性，尚未在更大模型或其他任务中进一步验证。

---

## 587. NablaEngine: Efficient Differentiable Simulation with Exact Gradients of Convex Soft-Contact Dynamics for Robotics

**arXiv ID:** 2612.14423 | [PDF](https://arxiv.org/pdf/2612.14423v1)

**作者:** Weyl Lu `[一作]` (University of California, Davis), Yubei Chen `[通讯]` (University of California, Davis)

**关键词:** `Robotics` `Optimization` `Robotic Intelligence` `Computational Efficiency` `Ordinary Differential Equation` `Time Series`

开发了NablaEngine GPU物理引擎，实现MuJoCo凸软接触动力学的可微分模拟，并提供高效的一阶梯度； 提出对收敛接触求解的隐式微分、按位碰撞重放以及单核完整控制步的adjoint实现，实现与MuJoCo模型兼容、前向仿真快5倍、梯度误差低于float32舍入、相较传统差分/采样方法快数十倍； 使用GPU并行求解、Newton优化、隐式微分、bitwise碰撞重放、单核adjoint、一次性记录卷积等技术； 使用Unitree G1 humanoid、Allegro手、MuJoCo Menagerie场景以及256/64个随机化仿真轨迹进行评估； 在相同GPU、相同时间下与MuJoCo Warp、MJX、CMA‑ES、MPPI、预测采样等基线比较，NablaEngine前向速度为Warp的5‑6倍，梯度速度比MJX差分快≈100倍，参数识别误差0.16%对比13%+，规划成功率0.6s达到90%对比1s+，策略训练1.5min达到PPO 6h收益； 仅支持float32、最多128 DOF、仅支持凸软接触，无法处理球关节、六维接触、柔性约束、流体等；在接触突变和高刚度下多步梯度放大可能失效；跨GPU架构/编译器不确定；实时规划尚未实现。

---

## 588. Anymotion: A Dataset, Benchmark, and Baseline for Controllable Human Motion Editing

**arXiv ID:** 2612.14282 | [PDF](https://arxiv.org/pdf/2612.14282v1)

**作者:** Haiyang Yan `[一作]` (Institute of Automation Chinese Academy of Sciences), DanDan Zheng `[通讯]` (Ant Group)

**关键词:** `Artificial Intelligence` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Vision Language Model` `Chain-of-Thought` `Diffusion model` `Image` `Text` `Multimodality`

提出AnyMotion开世界范式，实现对任意场景、任意动作的可控、身份一致的人体运动编辑； 1) 构建1.04M样本、527类细粒度动作的HME-1M数据集；2) 开发HumanMotion Bench，提供多类别细粒度评估指标；3) 引入Skeleton Chain-of-Thought (SCoT)，将大语言模型作为运动规划器先生成目标骨架和MetaQuery，再通过扩散Transformer生成图像，实现思考先于生成的两阶段流程； 多模态大语言模型（Ling‑Mini‑2.0、Qwen3‑VL等）用于骨架与MetaQuery生成；Diffusion Transformer（Z‑Image DiT）作为生成器；骨架映射、VAE编码、MetaQuery注入等技术； HME‑1M（1.04M编辑四元组，527细粒度动作分类）与 HumanMotion Bench（1,581真实图像＋编辑指令） 与10个开源SOTA编辑模型（如FLUX.2‑dev、Qwen‑Image‑Edit、Step1X‑Edit等）在HumanMotion Bench上对比；AnyMotion总体得分7.52，ID保持8.92、准确性7.87、质量6.89、动作得分6.42，击败第二名FLUX.2‑dev（整体7.06）并获得最高胜率85.09%； 目前仅支持单帧图像编辑，无法实现视频连续运动编辑；

---

## 589. Transient topology optimization with first-order equivalent static loads via approximate direct sensitivity analysis

**arXiv ID:** 2612.14532 | [PDF](https://arxiv.org/pdf/2612.14532v1)

**作者:** Hendrik J. Algra `[一作]` (Technion Israel Institute Of Technology), Nicolò Pollini `[通讯]` (Technion Israel Institute Of Technology)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Mesh` `Physics Related`

针对时间变化荷载下的基于密度的拓扑优化，提出了一种基于一阶等效静载荷（FESL）的迭代求解框架，并通过引入近似直接灵敏度分析（PADSA+CGS）实现了大规模问题的可行求解。 创新点在于：①首次将 FESL 方法推广至高维密度型拓扑优化；②提出两种可组合的近似 DSA 技术——补丁平均化 DSA（PADSA）和粗网格子空间投影（CGS），大幅降低了灵敏度求解的计算与存储成本；③在子问题中仅对隐式项使用近似，而保持显式项精确，从而在保证第一阶逼近的前提下显著提升了求解效率。 使用的技术包括：有限元时域积分（HHT‑α），多体动力学模型；基于 RAMP/ SIMP 的材料插值与滤波/投影；MMA 优化器；近似 DSA（PADSA+CGS）；并行/多线程求解器（Cholesky、MGCG）。 实验数据集为一系列人工合成结构问题：二维悬臂梁（半正弦/移动荷载）、力反转机件、以及三维悬臂梁（约两百万单元），没有使用公开真实数据集。 与传统的“adjoint‑in‑time”基准方法比较，FESL 通过在每个迭代只进行 5‑10 倍更少的时域分析，最终得到与基准相近甚至略优的目标函数值；总优化时间与基准相当或更短。实验表明，尽管子问题并非严格的第一阶逼近，但设计收敛性和目标性能均保持在可接受范围内。 主要局限在于：①近似 DSA 会导致灵敏度误差，影响子问题的精确性；②加载时刻的选取和补丁/粗网格参数需要经验性设定；③在极大规模问题中，近似仍需平衡计算时间与内存占用；④方法目前仅针对线弹性、线性时间积分，扩展到非线性或更复杂物理模型仍需研究。

---

## 590. Benchmarking synthetic tabular data generators for structural coherence of behavioral and educational datasets

**arXiv ID:** 2612.13735 | [PDF](https://arxiv.org/pdf/2612.13735v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 591. Next-Generation ETA Prediction: Uncertainty-Aware Probabilistic Multi-Task Modeling for On-Demand Delivery

**arXiv ID:** 2612.13759 | [PDF](https://arxiv.org/pdf/2612.13759v1)

**作者:** Chi Zhang `[一作]` (DoorDash), Gayatri Iyengar `[通讯]` (DoorDash)

**关键词:** `Machine Learning` `Optimization` `Recommendation System` `Tabular` `Time Series`

提出了 DoorDash 下一代 ETA 系统，将预测拆分为基准模型和决策层，实现点估计和概率窗口预测，并实现多任务一致性。 创新点包括：FiLM 编码的深度三流基准模型、将 ETA 生成视为受约束优化问题、基于不确定性的宽度/偏移决策策略，以及将预测与业务目标分离的两层架构。 使用技术包括：FiLM 模块、Dense-Cross-Temporal 三流网络、分位数/分类输出头、概率预测、线性不确定性决策、PyTorch TorchScript、在线 A/B 与实时监控。 数据集来自 DoorDash 历史商户交付记录，训练八周、验证两周、测试两周，包含数亿条订单、密集数值特征、稀疏嵌入与时间序列特征。 通过离线 MAE、OTA、严重迟到、窗口宽度等指标与传统树模型对比；FiLM+不确定性策略在离线提升 OTA 19.9%、误差下降 34.6%，在线 Shadow 测试进一步提升 OTA 20.9%、误差下降 35.0%。 局限性：仅处理预检查点静态预测，未利用实时流量/司机动态信息；对大城市、假期、驾驶难度等场景性能仍有下降；需要持续重训练与监控，并考虑强化学习等进一步改进。

---

## 592. SwitchXL-Think - Pick Any Language of Thought: A Cold-Start Recipe for Switchable Reasoning Languages in LLMs

**arXiv ID:** 2612.15396 | [PDF](https://arxiv.org/pdf/2612.15396v1)

**作者:** Luis Vasquez-Reina `[一作]` `[通讯]` (Barcelona Supercomputing Center), Luis Vasquez-Reina (Barcelona Supercomputing Center)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Chain-of-Thought` `Reinforcement Learning` `Text`

训练了一个能够在推理时按需切换推理语言的多语言链式思维（CoT）模型 首次实现了在单个模型中通过语言标签（think_lang）将推理语言与提示语言解耦，使推理语言成为可在每次请求中控制的参数 采用了监督微调（SFT）+语言标签机制，并在模型的聊天模板中添加了think_lang参数；使用NeMo-RL、bfloat16、AdamW等训练框架 基于ReasonXL并扩展到5种语言（英、法、德、意、西），从约4000个独立提示随机抽样，生成≈100K的5×5语言对齐训练样本 与原始模型比较，SFT后在已训练语言上推理语言一致率>82%（SmolLM3）或>88%（OpenThinker3），答案语言仍跟随提示语言；在多语言MGSM基准上SFT后性能下降≈22.9%（SmolLM3）和13%（OpenThinker3），但认为可通过多语言RLVR恢复 限制：未见语言的推理语言不稳定；SFT导致任务性能下降；语言识别工具对短推理或代码可能误判；数据规模随支持语言数量呈二次增长

---

## 593. Algorithms and Applications of Quota-Benefit $f$-Edge Cover Problem

**arXiv ID:** 2612.14137 | [PDF](https://arxiv.org/pdf/2612.14137v1)

**作者:** S M Ferdous `[一作]` (University of North Carolina at Charlotte), Bholanath Das `[通讯]` (University of North Carolina at Charlotte)

**关键词:** `Data Structures and Algorithms` `Optimization` `Representation Learning` `Graph Neural Network` `Graph` `Tabular`

提出并求解了Quota‑Benefit f‑Edge Cover (QbEC) 问题，研究了其子模函数性质并给出贪心与惰性贪心算法，证明近似比为 2+ln(2a_max/a_min)，并将该方法用于稀疏图构造以提升半监督学习的分类准确率。 创新点在于将传统 f‑edge cover 与福利需求结合，揭示其子模覆盖结构，提供了理论近似保证，并通过惰性贪心实现大规模实例的高效求解；同时首次将该优化模型用于图结构学习，显示在多数据集上优于 k‑NN 构造。 主要技术包括子模函数分析、Wolsey 子模覆盖框架下的贪心和惰性贪心实现、混合整数线性规划（MILP）求解、Parekh 的 LP 取整方法以及基于特征的距离度量构造候选图。 实验使用了 SuiteSparse、SNAP（LiveJournal、Orkut、Friendster）以及 DIMACS10 四个大规模图数据集，并在 14 个常用半监督学习数据集（Cora、CiteSeer、PubMed、Actor、Cornell、Texas、Wisconsin、Amazon Photo、Amazon Computers、Coauthor CS、Digits、Dry Bean、PenDigits、Landsat）验证图构造效果。 与 MILP、Parekh LP 取整、k‑NN、互相 k‑NN 以及随机图等方法相比，惰性贪心在运行时间上快数百到数千倍，同时在大多数实例中取得的成本仅比最优差 7.5% 以内；在图构造实验中，QbEC 构建的图在 8/14 个数据集上获得最高或接近最高的分类准确率。 局限性包括：近似比并非常数，取决于 benefit 及需求参数；惰性贪心虽然速度快，但理论上最坏情况仍可退化；对极大稠密图的记忆开销与边数线性相关；在全监督场景下，QbEC 的优势不如纯特征模型，表明对 benefit 设计与图结构匹配度仍需深入研究。

---

## 594. ChangeVF: Modeling Divergent Source Changes for Infrared-Visible Video Fusion

**arXiv ID:** 2612.14942 | [PDF](https://arxiv.org/pdf/2612.14942v1)

**作者:** Jianpu Liu `[一作]` (Tianjin University), Yue Lang `[通讯]` (Hebei University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Restoration` `Object Tracking` `Auto Encoder` `Video` `Multimodality`

提出一种结合TCI和SSR的红外可见视频融合方法，能够在不同源发生不同变化时保持时序一致性和内容保真。 创新点在于显式建模源的粗细级别变化并通过GCCA/SDRA聚合，同时使用SSR定义源支持的速度加速度集合来约束融合结果。 采用残差编码器-解码器结构、Gaussian分解、门控粗变化聚合、带符号细节注意力以及源支持的速度-加速度约束。 使用VTMOT、M3SVD、NOT‑156和HDO四个公开红外‑可见视频数据集进行训练与评估。 与TemCoCo、UniVF、CMVF、VideoFusion、SDMFusion、DRFusion、USCFNet等七种最新方法对比，在MS2R、feaCD等时序指标上均居前，单帧质量指标也保持竞争力，并在下游跟踪任务中获得最高得分。 局限性包括仅在四个数据集上验证，未探究跨域泛化；对计算资源需求较高；在极端光照变化下仍可能出现细节模糊。

---

## 595. MAPP: Cross-Lingual Transfer through Representation Alignment with Performance-Gap Probing

**arXiv ID:** 2612.15402 | [PDF](https://arxiv.org/pdf/2612.15402v1)

**作者:** Ruoxi Liu `[一作]` (Johns Hopkins University), Philipp Koehn `[通讯]` (Johns Hopkins University)

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文研究跨语言表示对齐问题，提出一种基于机器翻译性能差距的探针（MAPP）来学习语言无关的对齐信号，并利用该信号在大型语言模型上进行对齐训练，从而提升低资源语言的任务性能。 创新点在于：① 用机器翻译的 log‑likelihood 差距作为任务相关且与语言身份无关的对齐信号；② 采用非线性探针（cross‑attention 和稀疏自编码器）直接学习该信号；③ 通过实验证明仅对齐性能分量比全表示对齐能更好地提升性能且保持语言身份，突破了传统对齐方法导致语言漂移的局限。 技术细节包括：使用 Llama‑3.1‑8B‑Instruct 作为基线模型，采用 LoRA 微调；构建两种探针：cross‑attention probe（直接预测翻译性能差距）和 sparse‑encoding probe（通过稀疏自编码器对齐稀疏编码）；交替进行探针引导的对齐训练与高资源语言任务微调，并在对齐阶段加入 KL 正则以限制高资源语言输出的偏移。 使用的数据集：通用三语并行数据（FLORES‑200 dev、TED2020）用于探针训练；Tatoeba 作为双语对齐数据；任务数据包括 MASSIVE（槽位填充）、ARC‑Challenge（科学问答）和 HellaSwag（常识推断）用于评估低资源语言性能。 与基线对比方法包括 InfoNCE 对齐、SAE‑L2 对齐以及仅使用高资源语言微调的 SFT。MAPP 在三项任务（ARC‑Challenge、MASSIVE、HellaSwag）下，在英文单语和六语多语监督两种设置中均显著优于基线，提升约 2.5–8.0 分（准确率/槽位 F1）。尤其是 MAPP‑attn 在保持输出语言身份方面表现最佳，正确语言输出比例远高于 InfoNCE（差距超过 90%）。 局限性：① 仍需要高资源语言的标注数据和三语并行数据来训练探针；② 假设机器翻译性能差距能完全代表任务性能差距，二者的相关性在极低资源场景可能不稳健；③ 探针虽然是非线性，但对语言身份与内容分离的假设仍存在挑战；④ 对极低资源语言的性能提升有限，仍难与高资源语言性能持平。

---

## 596. R2V-LiDARGen: Cross-Embodiment LiDAR Generation from Roadside Infrastructure to Vehicles

**arXiv ID:** 2612.14275 | [PDF](https://arxiv.org/pdf/2612.14275v1)

**作者:** Runyi Huang `[一作]` (Tsinghua University), Keqiang Li `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Autonomous Driving` `Data Synthesis` `Transformer` `Diffusion model` `Auto Encoder` `Image` `Point Cloud` `Multimodality`

提出R2V-LiDARGen框架，将路侧传感器观测转换为目标车辆视角的LiDAR点云； 首次将几何感知的伪图像投影、伪图像到摄像头潜在空间适配器（P2C-Adapter）与车辆端LiDAR生成先验结合，实现跨实体感知的生成式LiDAR； 采用几何感知伪图像投影、FiLM调制的多尺度残差编码器-解码器（P2C-Adapter）、Diffusion Transformer（DiT）与预训练ImageToLidar生成器、LiDAR词向量器（autoencoder）、多项损失（范围图重建、LPIPS、Gram、对齐、去噪）等技术； 使用自采集的R2V-Dataset，包含道路侧LiDAR+相机与车辆侧Pandar64 LiDAR+周围相机的同步数据； 与几何基RS2AD-LiDAR和改进的RangeLDM对比，R2V-LiDARGen在CD、JSD、MMD、PSNR、SSIM等指标上均优于两者，CD下降2.56%/30.34%，视角一致性亦最好； 仅使用三摄像头视角，360°全景缺失，导致未覆盖视域内动态目标难以可靠恢复，需要更宽视角多模态输入和更强生成先验。

---

## 597. Follow the BEEP: Belief over Entities for Embodied Spatial Perception

**arXiv ID:** 2612.14252 | [PDF](https://arxiv.org/pdf/2612.14252v1)

**作者:** Daniel Wang `[一作]` (Yale University), Ming-Hsuan Yang `[通讯]` (Google)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Object Detection` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Image` `Point Cloud` `Multimodality`

提出一种名为 3D-Belief 的空间模型，能够仅凭 RGB 视图预测场景中所有可见与不可见实体（物体、房间、摄像机）的三维属性分布与不确定性，并将该模型作为冻结 VLM 代理的唯一感知工具，用于被动空间问答、3D 定位以及主动探索任务。 创新点在于：① 直接在 RGB 视图上学习全局实体信念分布，避免传统的逐像素、检测或重建步骤；② 采用学生 t 分布的属性估计与伯努利分布的关系判定，从而在一次推断中同时输出实体名称、属性分布及关系概率；③ 通过分布宽度来量化不确定性，使代理能够根据置信度决定探索方向和停止时机；④ 只使用 3D 注解进行训练，无需问答对或预训练映射，且在多种公开基准上实现领先。 技术主要包括：冻结 VLM 的视觉编码器（如 Qwen3.5-4B）、轻量化的解码头（属性、关系、计数头）、学生 t 先验与贝叶斯后验推断、点云与图像 token 的内积亲和度、盒子精炼（L-BFGS 最优化）以及基于工具调用的代理循环。 训练数据来自 642k 条多视图序列，来源于 MolmoSpaces、ScanNet、ScanNet++、CA-1M、MultiScan 以及 3DGS 复原；评测数据包括 ReVSI、VSI-Debiased、MindCube、Real-3DQA、MMSI、ScanRefer、Multi3DRefer、GOAT‑Bench、ReVSI‑Active 等。 与现有方法（GS‑Reasoner、GeoThinker、SpatialStack、SpatialClaw、EUC、3D‑Mem、Pred‑EQA、GS‑Reasoner、Boxer、Z3D、VG LLM、Qwen‑3D、GAP‑MLLM、CoordRefer 等）对比，3D‑Belief 在大多数基准上取得最优成绩：被动 QA 最高 82.6%（ReVSI）、3D 定位 IoU 0.25/0.5 分别 52.6/39.0，主动探索任务 ReVSI‑Active 的正确率超过 SpatialStack，且所需视图更少；在所有五项主动基准上均取得最高准确率与 SPL。 局限性包括：① 假设场景在一个 episode 内静态；② 需要在每次推断时重新对累计视图进行一次前向编码；③ 目前仅支持静态实体，对动态实体的推理与实时更新尚未实现。

---

## 598. PKET: A Transformer with Photonic Kernel Self-Attention for Rotating Machinery Fault Diagnosis

**arXiv ID:** 2612.13788 | [PDF](https://arxiv.org/pdf/2612.13788v1)

**作者:** Ren-Xin Zhao `[一作]` (Xiangtan University), Ren-Xin Zhao `[通讯]` (Xiangtan University)

**通讯引用:** 324 | [OpenAlex ID](https://openalex.org/A5101849453)

**关键词:** `Machine Learning` `Anomaly Detection` `Transformer` `Time Series`

提出了一种将光子核自注意机制（PKSAM）嵌入Transformer编码器的新模型PKET，用于旋转机械故障诊断 创新点在于将可训练的光子核相似度与Transformer自注意力相结合，形成基于光子核的正定Gram矩阵和行归一化注意力权重，能够更精确捕捉弱故障特征并降低对工作条件变化的敏感性 使用了光子核方法（Photonic Kernel）、Transformer编码器、共享查询/键投影、光子相干态编码与返回事件概率计算的自注意力机制 实验数据集包括CWRU、JNU、MFPT、SEU和UConn的振动信号窗口 在参数匹配对比中PKET在宏F1上取得最高平均值0.9284±0.0689，虽在离线工作条件泛化测试中略逊于QSAM-1D，但在噪声鲁棒性、标注比例效率和消除光子相位扰动方面表现优异 局限性包括GPU仿真时间较软max替代方案慢（约6.97 ms/样本），以及在某些未见工作条件下的泛化性能仍低于量子Transformer

---

## 599. Semigroup-Consistent Neural Operators for Long-Horizon Prediction

**arXiv ID:** 2612.15344 | [PDF](https://arxiv.org/pdf/2612.15344v1)

**作者:** Muhammad Waasif Nadeem `[一作]` (RPTU University Kaiserslautern-Landau), Sophie Fellenz `[通讯]` (RPTU University Kaiserslautern-Landau)

**关键词:** `Machine Learning` `Time Series` `Physics Related` `Benchmark`

对自守性时间相关偏微分方程的神经算子在自回归推理中出现的两类误差进行分离，并通过锚定半群一致性（ASG）训练方法直接约束组合预测的半群缺陷。 提出了锚定半群一致性训练，利用观测轨迹而非仅靠自我一致性来惩罚组合预测；提供两种实现（数据锚和物理增强混合锚），并证明单凭自我一致性无法控制 rollout 误差。 使用神经算子（FNO、RNO、TC‑Conv）作为基底；在训练时加入一阶误差损失、锚定一致性损失和可选的物理残差；在推理时采用自回归 rollout。 评估数据集为 PDEBench 的六个任务（Burgers‑1D、CFD‑1D、Adv‑1D、NS‑2D、DR‑2D、DS‑1D）。 与基线模型、Pushforward、PDE‑Refiner 等方法对比，采用 nRMSE 的几何平均作为指标；在 34/36 组合中均优于基线，尤其在固定步长模式下 DS‑2D 减误差至 7 倍，Adv‑1D 的冻结场问题也被修正。 仅针对自守性系统；当系统本身收敛或基底已显著限制误差传播时，锚定效应有限；理论分析为最坏情况，实验中未验证 Lipschitz 或不变集假设，未来需扩展到非自守或多参数体系。

---

## 600. GromBorg: Navigation Performance of Terrestrial Cyborg Cockroach in Real-World Terrains

**arXiv ID:** 2612.14641 | [PDF](https://arxiv.org/pdf/2612.14641v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Robotics`

---

## 601. Rhapsody: Efficient LLM Decoding at Scale via GPU-CSD Orchestration

**arXiv ID:** 2612.14422 | [PDF](https://arxiv.org/pdf/2612.14422v1)

**作者:** Chenxuan Yao `[一作]`, Ji Zhang `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出并实现了一个 GPU‑CSD 编排系统，利用 GPU 计算 Lightning Indexer（IDX），并在 CSD（FPGA）上执行 Sparse Flash Attention（SFA），实现百万 token 级 LLM 解码效率提升。 将稀疏注意力的两算子与 GPU 与 CSD 的资源互补性匹配，并结合 KV 缓存、KV 放置和微批次流水线等技术，突破传统单设备解码瓶颈，实现吞吐量大幅提升。 采用 GPU 计算、CSD 近存储计算、LRU DRAM 缓存、页对齐 KV 放置、跨设备微批次流水线、FPGA 加速 IDX/SFA 等多项技术。 在 GLM‑5.3 与 DeepSeek V3.2 两大 LLM 上，以 LongBench 采样拼接生成 128K‑2M tokens 的长上下文负载进行评估。 与 GPU‑only、SSD‑only、CSD‑only 等基线在上下文长度与批量规模上对比，结果显示在 1M token 上吞吐量相较 GPU‑only 提升 5.8×、相较 CSD‑only 提升 23×，且成本效率提升 2–4 倍。 受限于 CSD FPGA 的计算瓶颈、NAND Flash I/O 速率、跨设备通信延迟以及对新一代 CSD 资源的依赖，且在较小上下文/批量时 GPU‑only 仍具优势。

---

## 602. LePallas: Lean-Assisted Formal Verification of TPU Pallas Kernels

**arXiv ID:** 2612.14168 | [PDF](https://arxiv.org/pdf/2612.14168v1)

**作者:** Tianle Liu `[一作]` (Google), Liang Liu `[通讯]` (Google)

**关键词:** `Machine Learning`

设计并实现了 LePallas，一套基于 Lean 4 的 TPU Pallas 内核形式化验证框架。 引入两条互补的验证工作流：对 Mosaic MLIR 的执行安全性证明以及与 JAX 参考的功能等价与混合精度安全性证明；使用无 LLM 的确定性翻译、精确的内存与 DMA 模型，并在验证后通过重放保证可信度。 Lean 4 证明助手、Mosaic MLIR 解析器、独立的 IR 与 JAX 翻译器、离散化张量与内存模型、反射式安全检查、符号执行、精准数值与精度门控。 在 6 个开源 TPU Pallas 库（JAX Pallas、JAXBench、MaxText、Qwix、Tokamax、TPU Inference）中评估了 242 个内核。 与传统单元测试或随机测试相比，LePallas 在 242 个内核上完成完整的离线验证，证明 123 个内核通过两条工作流，发现 51 个确诊缺陷；验证时间约为每个核数十秒至几分钟，成本可接受。 仅覆盖单芯片 Mosaic MLIR 级别，未验证后端编译通道、多芯片协作和 SparseCore 并发；对非符号可证明的 DMA、循环或精度分析存在不完整性；浮点重新关联、非线性 ULP 上界等细节仍是未来工作。

---

## 603. HeteroMix: Dominance-Aware Time-Frequency Fusion for Heterogeneous Multivariate Time Series Forecasting

**arXiv ID:** 2612.14203 | [PDF](https://arxiv.org/pdf/2612.14203v1)

**作者:** Furong Peng `[一作]` (Shanxi University), Xuan Lu `[通讯]` (Shanxi University)

**关键词:** `Machine Learning` `Transformer` `Time Series`

设计了一种并行时域和频域预测模型HeteroMix，能够根据每个通道和窗口自适应地混合两种预测结果，无需固定的趋势-周期分解。 创新点在于：①不采用传统加性分解，使用并行分支；②通过自回归相关、频谱峰值浓度和熵构造门控来实现通道/窗口级动态加权；③引入结构一致性正则化，约束周期变化和趋势形状。 使用的技术包括：线性层、PatchTST式分层时域块、FFT/IFFT、复数线性变换、可学习的门控网络以及周期一致性与趋势一致性的损失项。 使用的数据集包括七个长周期基准（ETTh1/2、ETTm1/2、Weather、Exchange-Rate、Solar-AL）以及四个交通基准（PEMS03/04/07/08）。 与DLinear、FEDformer、TFDNet、TimesNet、PatchTST等多种主流方法进行比较，在大多数长周期数据集和PEMS 96步预测上取得最低的MSE/MAE；但在短期或其他数据集上排名波动。 局限性包括：①在合成实验中未能验证动态融合的优势；②模型不考虑跨通道交互，可能导致负迁移；③对超参数的敏感性和可解释性有限；④在不同硬件/设置下的效率表现不一致。

---

## 604. BadCarrier: Exploiting GraphRAG Retrieval Interfaces for Prompt Injection

**arXiv ID:** 2612.14246 | [PDF](https://arxiv.org/pdf/2612.14246v1)

**作者:** Xinlong Xu `[一作]` (Nanjing University of Information Science & Technology), Leiming Yan `[通讯]` (Nanjing University of Information Science & Technology)

**关键词:** `Computation and Language` `Adversarial Attack` `Retrieval` `Safty and Privacy` `Graph Neural Network` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text` `Graph` `Benchmark`

本文通过分析图结构检索（RAG）中查询-图映射、图传播、图-文本投射三个接口，发现并利用图对象与LLM可见文本不匹配的结构化提示投递漏洞，提出了一种基于同文档路由块和提示块的黑盒注入攻击方法。 创新点在于将检索过程拆分为三阶段接口并定位其交互导致的安全边界，证明路由块生成的查询对齐图对象可以在投射阶段暴露完全不同的提示文本，从而实现无缝提示注入；同时设计了协同定位路由块与提示块的文档注入策略。 技术包括：使用LLM生成路由句与提示块；BGE‑M3密集向量编码进行查询向量化；三接口模型（M1查询‑图映射、M2图传播、M3图‑文本投射）对检索进行分析；以及针对不同RAG系统（原始RAG、HippoRAG 2、PropRAG）实现的文档注入与评估框架。 数据集为公开的多跳问答基准 HotpotQA（9,811 篇）和 2WikiMultiHopQA（6,119 篇），每个基准评估 1,000 题。 通过与四种基线（Query‑Prefix、Payload‑Only、Indirect Prompt Injection、Graph‑Prompt）在 GPT‑4o‑mini 生成器上对比，攻击成功率可达 52.1–92.9%，比最强基线提升 3.8–45.8 百分点；且在注入词数上比基线低 79.1–79.8%，体现了更高的攻击效率。 局限包括仅在公开基准和无真实部署环境下实验，未考虑更复杂或多模态检索系统；攻击模型假设黑盒可预见查询，且只评估无害提示注入，未检验对实际业务或恶意利用的风险。

---

## 605. HeteroGS : Heterogeneous GPU-DLA Acceleration for Real-Time 3D Gaussian Splatting on Edge Devices

**arXiv ID:** 2612.14477 | [PDF](https://arxiv.org/pdf/2612.14477v1)

**作者:** Sewoong Park `[一作]` (Kwangwoon University), Yaesop Lee `[通讯]` (Kwangwoon University)

**关键词:** `Artificial Intelligence` `Super Resolution` `Computational Efficiency` `Gaussian Splatting` `Image`

提出 HeteroGS，将低分辨率渲染与 DLA 超分相结合，在嵌入式设备上实现 3D Gaussian Splatting 的实时高效渲染。 创新点在于硬件感知的低分辨率裁剪、DLA 友好的超分网络、零拷贝缓冲及异步流水线，充分利用 GPU 与 DLA 并行，显著提升吞吐量并降低能耗。 采用低级 CUDA 渲染、Mipmap-GS 域匹配训练、重参数化多分支卷积 SR 网络、零拷贝内存绑定和滑动窗口同步等技术。 实验使用 Tanks & Temples、Deep Blending 与 Mip-NeRF 360 三个基准数据集。 与原始 3DGS、LightGaussian 和 PUP-GS 等基线比较，在 NVIDIA Jetson AGX Orin 上实现 FPS 从 54 提升到 108，速度提升 1.3–2.8 倍，质量保持相近。 SR 模型需针对每个场景单独训练，且阈值需手动调优，限制了迁移性与自动化水平。

---

## 606. A deterministic $2$-approximation via linear programming for directed feedback vertex sets in tournaments

**arXiv ID:** 2612.15472 | [PDF](https://arxiv.org/pdf/2612.15472v1)

**作者:** Ebrahim Ghorbani `[一作]` (Hamburg University of Technology), Matthias Mnich `[通讯]` (Hamburg University of Technology)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本文提出了一个确定性 2-近似算法，用于在带节点权重的锦标赛（完整有向图）中求最小反馈顶点集。 创新点在于：①将线性规划与动态规划相结合，构造新的有效不等式；②利用锦标赛的三角图（triangle graph）与完美图理论来约束并逼近；③通过自适应选择子集和分层分析实现了多项式时间内的 2-近似，突破了以往 2+ε 或随机 2-近似的限制。 技术方法包括：线性规划（LP）松弛、Sherali–Adams 层次、动态规划、三角图和完美图性质、回退弧与区间分析、Ellipsoid 方法、以及回归不等式生成和分层选择。 论文仅在理论上进行实验，未使用具体数据集；所有结果均基于锦标赛的抽象图模型和理论证明。 与之前的 5/2、7/3、9/4 近似算法以及随机 2-近似相比，本文实现了同样的近似因子 2，但提供了确定性多项式时间（O(n^701)）的算法，显著提升了算法的可实现性。 局限性主要在于：①运行时间仍为高阶多项式（O(n^701)），在实际大规模实例中仍然不切实际；②算法实现复杂，需要大量的 LP 不等式和动态规划状态；③目前仅适用于锦标赛结构，尚未推广到一般有向图。

---

## 607. Towards Training Compact Encoders on Large Language Model Annotated Labels to Check Disclosures in Financial Reports

**arXiv ID:** 2612.14819 | [PDF](https://arxiv.org/pdf/2612.14819v1)

**作者:** Max Hahnbück `[一作]` (Fraunhofer IAIS), Rafet Sifa `[通讯]` (Fraunhofer IAIS)

**关键词:** `Computation and Language` `Finance Related` `Transformer` `Large Language Model` `Contrastive Learning` `Text`

本文提出一种基于离线LLM生成法规清单与标签，随后训练小型句子编码器，在不调用LLM的情况下实现对德国财报附注的自动合规检查。 创新点在于将LLM仅用于一次性生成清单与标签，再让压缩编码器从中学习以实现低成本高效匹配；同时引入强弱标签区分、硬负样本选择与合成数据生成策略。 技术手段包括GPT‑4.1/4o等LLM进行清单生成与标注；TSDAE预训练配合GPT‑2解码器；多语言句子编码器（mBERT、mE5、BGE‑M3等）；监督对比学习与硬负样本；合成文本生成。 数据集为从德国联邦公报（Bundesanzeiger）提取的65,221条附注元素，25,368条LLM合成段落，以及从HGB第三册生成的646项清单，其中61项与附注相关。 在十种编码器的统一训练与评估下，TSDAE+GPT‑2预训练与带两硬负样本的监督对比学习可将Sensitivity@5提升至0.98–0.99，显著超过常量五项先验（0.45）和未调优模型；合成数据在强标签下几乎可匹敌真实数据。 局限性包括单次实验、基于元素而非文档级划分、LLM标签可能不准确、检索召回受限、仅评估附注类别、未包含审核人员手工验证。

---

## 608. EvoMAN: An Evolution-Driven Memory-Augmented Network for Infrared and Visible Video Fusion

**arXiv ID:** 2612.14183 | [PDF](https://arxiv.org/pdf/2612.14183v1)

**作者:** Enlong Wang `[一作]` (University of Science and Technology Beijing), Jiansheng Chen `[通讯]` (University of Science and Technology Beijing)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Video` `Multimodality`

提出一种基于演化记忆增强网络（EvoMAN）的红外可见光视频融合方法，利用模态特定时序特征构造演化先验并通过固定容量记忆库实现跨帧长期依赖； 创新点包括：①将红外热信号增强与可见光伪事件模拟相结合，得到模态特定的时序特征；②将这些特征融合成演化先验，显式引导空间‑时空聚合；③设计键值记忆库存储历史演化先验，支持非相邻帧检索；④加入区域感知时序监督，提升背景稳定性并抑制短期运动噪声。 使用的技术包括：热信号增强、伪事件生成、卷积交互构造演化先验、键值记忆库（容量固定）、门控时空聚合、双重损失（空间一致性+区域感知时序一致性）以及解码重构。 使用的公开数据集有：HDO、M3SVD、NOT-156、VTMOT。 与 TemCoCo、UniVF、CMVF、DRFusion、MAVFusion、VideoFusion、SDMFusion 等七种先进融合方法在空间指标（NMI/VIF/SSIM）和时序指标（BiSWE/MS2R）上进行对比。EvoMAN 在大多数指标上排名第一或第二，显著提升空间质量和时序一致性；在 NOT-156 数据集的目标跟踪任务中也获得最佳 AUC、SR@0.5、SR@0.75。 局限性包括：记忆库容量固定，可能难以捕捉极长时间依赖；对极端光照或遮挡场景仍可能出现局部失真；训练阶段需要伪事件预训练，增加了复杂度。

---

## 609. Learning Potential-Only Hamiltonian Neural Networks from Position-Only Data

**arXiv ID:** 2612.15103 | [PDF](https://arxiv.org/pdf/2612.15103v1)

**作者:** Yiping Cheng `[一作]` `[通讯]` (Beijing Jiaotong University), Yiping Cheng (Beijing Jiaotong University)

**关键词:** `Machine Learning` `Physics Related` `Ordinary Differential Equation` `Time Series` `Sequential`

设计并训练潜在能量仅的哈密顿神经网络（P‑HNN），在仅观测到位置轨迹的情况下，通过自然三次样条拟合恢复速度与加速度，并仅学习势能以实现长时能量守恒； 创新点在于将动能视为已知的二次线性动量形式，显著减少网络参数；使用三次样条从原始位置数据直接得到加速度标签；构建仅势能网络，使得模型在位置观测下仍能保留哈密顿结构； 采用自然三次样条拟合、自动微分求势能梯度、哈密顿方程/牛顿第二定律、MLP/ResNet结构、Forest–Ruth积分器以及与无约束MLP的对比训练； 使用三种合成系统生成的轨迹数据：质量弹簧振子、理想摆和两体引力问题，每种系统生成50条轨迹，采样间隔0.05，总长度20，并在长时演化至150步进行评估； 通过与同容量基线MLP在加速度匹配、相空间轨迹、能量守恒和误差统计等指标进行对比；P‑HNN在非线性系统上能保持能量守恒，轨迹误差约为基线的1/10，能量漂移下降数阶；基线出现明显的能量漂移和轨迹发散； 局限性包括：仅适用于动能为线性动量平方且质量已知的可分离系统；需要先行确定质量参数；验证范围仅限低维合成系统，尚未扩展到高维或实际实验数据；对噪声极大或非平滑场景的鲁棒性尚待研究。

---

## 610. DIFFSCHED: Closed-Loop Semantic Computation Scheduling for Efficient Compositional Text-to-Image Generation

**arXiv ID:** 2612.14925 | [PDF](https://arxiv.org/pdf/2612.14925v1)

**作者:** Hongze Liu `[一作]` (Shanghai Jiao Tong University), Jie Li `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Optimization` `Diffusion model` `Agentic AI` `Image` `Text` `Multimodality`

设计并实现了DIFFSCHED，一个闭环语义计算调度器，用于在文本到图像扩散模型中自适应分配区域计算和语义审查，以提升组合生成质量与计算效率。 创新点包括：① 结合轻量级diffusion‑side残差触发器与语义审查的闭环调度；② 在生成前阶段利用角色专用代理进行语义结构化与初始计划；③ 对区域计算进行需求级、可回顾性调度，而非固定计划。 使用技术：角色专用代理、场景图构造、区域控制融合、残差触发器、语义审查代理、回溯式调度、基于SDXL的扩散模型。 使用数据集：GenEval 2 和 T2I‑CompBench++。 与固定区域/视觉复杂度调度、静态语义调度、BiDPO、OctoT2I、MCCD、RPG、T2I‑Copilot等方法对比，DIFFSCHED在GM/AM提升约0.9点，NFE降低约8%，GPU时延下降7.6%，审查次数降低52%，整体时延降低40%，在质量‑计算曲线左上角表现优异。 局限性：控制器的运行时开销仍显著，端到端速度提升有限；触发阈值需人工校准；对强语义代理的依赖较高；对不同扩散模型的迁移性尚未充分验证；仅针对单图像生成，未考虑多设备并行或实时应用。

---

## 611. Collaborative Degradation Removal and Anatomical Preservation for Fundus Image Restoration

**arXiv ID:** 2612.14768 | [PDF](https://arxiv.org/pdf/2612.14768v1)

**作者:** Fan Wu `[一作]` (Taiyuan University of Technology), Huazhu Fu `[通讯]` (Agency for Science, Technology and Research)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Transformer` `Auto Encoder` `Image` `Biomedical Data`

提出CoDAR-Net用于恢复低质量眼底图像，兼顾全局亮度、局部细节与色彩，并保留解剖结构。 通过整合结构与降解先验（SDM）、冻结SAM的双适配器多层视觉编码器以及解耦协同恢复模块，实现了对降解与结构的协同抑制与恢复。 结构与降解先验生成、基于SAM的多层视觉特征编码器、双适配器轻量化适配、解耦协同恢复模块、联合像素/SSIM/语义结构约束等技术。 EyeQ、DeepDRiD、ODIR三个公开眼底图像数据集。 与PCE‑Net、SCR‑Net、FD3、GFE‑Net、Arc‑Net、StillGAN、Contextual‑OT、CUNSB‑RFIE等方法对比，在PSNR和NIQE上取得最高分，并在血管分割一致性和DR分级准确率上有显著提升。 先验生成的粗略不准确以及合成退化与真实临床退化的域差距，导致恢复效果受限，且缺乏跨设备和人工血管标注的进一步验证。

---

## 612. Uni-Nutri: A Unified Framework for Food Nutrition Estimation with Arbitrary RGB-Anchored Modality Combinations

**arXiv ID:** 2612.14380 | [PDF](https://arxiv.org/pdf/2612.14380v1)

**作者:** Dongjian Yu `[一作]` (Sichuan University), Yan Wang `[通讯]` (Sichuan University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

提出了一个统一的 RGB‑anchored 框架 Uni‑Nutri，能够在缺失 RGB、深度或配料等任意模态的情况下，用单一模型完成食物营养估计。 兼容任意 RGB‑anchored 模态组合；引入互补性注意力的多模态融合；使用 Optimal Transport 学习深度代理；设计可恢复配料语义的 RISC；采用逐步全‑半模态学习提升鲁棒性。 ConvNeXt/Swin Transformer 视觉编码、CLIP 文字编码、跨模态注意力、Optimal Transport、对齐损失和渐进学习策略。 Nutrition5K、MetaFood3D 与 OmniFood8K 三大公共食物营养数据集。 使用 Percentage Mean Absolute Error (PMAE) 与多种 RGB、RGB‑D、RGB‑I、RGB‑D‑I 基线对比，Uni‑Nutri 在所有四种模态配置下均实现了最优或接近最优的 PMAE，明显优于现有单独训练或多模态方法。 对缺失深度/配料的恢复仍高度依赖训练样本；在不含深度的 OmniFood8K 上需禁用深度模块；未覆盖非 RGB 预置模态的缺失组合；缺乏跨域泛化与长期稳定性的深入评估。

---

## 613. How blind is blind review? Evaluating techniques for deanonymizing reviews

**arXiv ID:** 2612.15282 | [PDF](https://arxiv.org/pdf/2612.15282v1)

**作者:** Anna Gerchanovsky `[一作]` (Duke University), Michael K. Reiter `[通讯]` (Duke University)

**关键词:** `Computers and Society` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文通过结合评审引用分析、语义嵌入和LLM直接查询，构建了一套可在无内部知识下对ACL Rolling Review匿名评审进行去匿名化的攻击流程。 创新点在于首次系统性利用评审中的引用信息和语义特征，对约9,000名候选审稿人进行高效排除，并证明即使仅凭语义嵌入亦能显著提升归属精度。 主要技术包括引用计数/重叠方法、SPECTER2语义嵌入、风格嵌入模型，以及使用GPT‑6对候选列表进行直接推理。 使用的数据集为248篇ACL Rolling Review评审（已公开标注作者）以及从Semantic Scholar检索到的9,230名候选审稿人的论文及引用信息。 与随机排名、单一引用或嵌入排名等对比，最佳组合方法在前500候选中实现了19.76%的准确率，TOP‑5准确率24.19%；若预先将真实审稿人排入前500，准确率可达68%/76%。 局限性包括仅在NLP领域的样本规模有限、依赖API模型导致复现困难、未评估对更大或更细分领域评审的适用性，以及对语义修改（如自我引用移除）的进一步攻击适用性不足。

---

## 614. Steering by Osmosis: Implicit LLM Behavior Steering through Context

**arXiv ID:** 2612.14954 | [PDF](https://arxiv.org/pdf/2612.14954v1)

**作者:** Zhanzhi Lou `[一作]` (National University of Singapore), See-Kiong Ng `[通讯]` (National University of Singapore)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

本文研究了在上下文中选择看似无关的问答对，能够隐式引导大型语言模型表现出特定行为特质（如幻觉、邪恶、奉承、幽默）的现象； 创新点在于利用模型内部激活沿“人设向量”进行测量，采用贪心式上下文构建策略来捕捉示例间的非加性交互，从而实现低语义相似度但高行为转移； 技术包括：人设向量提取、层级激活平均、激活位移对齐评分（投影与余弦相似度）、贪心上下文选择、LLM评估判别器； 使用的数据集为公开的 Dolly 与 No Robots 指令调优数据，实验覆盖四款模型（Llama‑3.2‑3B、Llama‑3.1‑8B、Qwen3‑14B、Gemma‑4‑12B）及其相应的抽样例子； 与随机、语义检索、先前的单例评分基线相比，贪心方法在 16 个实验设定中赢得 15 组最高分，平均提升约 25.5 分；同时保持较高的连贯性； 局限性包括：需要在构造时访问模型内部激活，无法直接应用于闭源模型；实验仅针对英文对话文本，未探讨多语言或更复杂部署场景。

---

## 615. Which Rules Govern Which Actions: Specification Modeling of Agent Skills

**arXiv ID:** 2612.14628 | [PDF](https://arxiv.org/pdf/2612.14628v1)

**作者:** Xiaokun Luan `[一作]` (National University of Singapore), Kailong Wang `[通讯]` (National University of Singapore)

**关键词:** `Software Engineering` `Large Language Model` `Agentic AI` `Text`

本文提出了一种针对Agent Skill包的规范建模方法，自动提取交互、声明性规则及其适用性，供人工审核和后续合规检查。 创新点在于将静态代码分析、LLM生成与人工评审结合，形成包含源证据、适用范围与未决条款的可审核规范模型。 使用技术包括Semgrep/CodeQL静态分析、GPT‑5.6 Sol生成交互与规则、LLM双轮检查以及人工审阅。 数据集为20个真实Skill包（10来自GitSkills、10来自ClawHub），共594个评测问题。 与Semia、SkillSpec等静态表示和直接从源回答的基线相比，审核后的模型宏观准确率达86–87%，比基线高约15个百分点，且在人工评审时间显著低于从零开始建模。 局限包括仅评估20个包、仅使用GPT‑5.6 Sol作为生成模型、可能存在选择偏倚与人工作业误差，且对更大规模、多语言包的适用性尚待验证。

---

## 616. Physics-based Analytical+Neural Model of Current-based CiM Arrays for Rapid DNN Accuracy Evaluation and Design Space Exploration

**arXiv ID:** 2612.14123 | [PDF](https://arxiv.org/pdf/2612.14123v1)

**作者:** Saptashwa Bhattacharjee `[一作]` (Purdue University), Sumeet Kumar Gupta `[通讯]` (Purdue University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Image` `Physics Related` `Benchmark`

提出PHASE框架，结合物理导向的敏感度闭环解析方法SCOPE和无标签PINN+解析重构ROPE，快速高精度预测当前式CiM阵列的非理想行为，并在多种存储技术、尺寸、工艺变异、导电漂移和Transformer模型上进行跨层设计空间探索。 ①在不使用SPICE标注数据的前提下，利用PINN自监督求解交叉电路方程；②SCOPE采用全局敏感度平均值，避免强非线性导致的局部误差；③ROPE将不同点的电压重构映射到TOP/BOT参考，显著降低训练和推理成本；④综合实现了≈24.5×的推理加速与0.34%平均精度误差。 物理模型+偏置敏感度闭环求解、无标签物理信息神经网络、极化重构与查表、GPU友好批量矩阵运算、PyTorch集成、SCALE+ROPE算法。 ImageNet基础网络VGG‑9、ResNet‑18/50、ViT‑Small；数据集为CIFAR‑10和CIFAR‑100。 与严谨SPICE迭代框架、X‑MLP、X‑PINN、ROPE+LUT等传统方法对比；PHASE在MAC误差<3.5%时，比SPICE快≈24×，比SPINN快≈2×；在不同内存技术和工艺参数下保持高精度，显著缩短设计空间探索时间。 仅针对G‑输入架构，极端IR或高度非线性时误差上升；需要在新工艺节点重新构建查表；对超大阵列的可扩展性待验证；未全面覆盖所有读扰、写扰等动态效应。

---

## 617. LLM-Powered Intrusion Detection Systems for Unmanned Aerial Vehicles

**arXiv ID:** 2612.15196 | [PDF](https://arxiv.org/pdf/2612.15196v1)

**作者:** Cong Chi Nguyen `[一作]` (Phenikaa University), Thien Van Luong `[通讯]` (National Economics University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Tabular` `Sequential` `Time Series`

提出了一种基于指令调优大型语言模型的无人机入侵检测系统，通过将网络流量特征序列化为文本提示并使用LoRA微调，完成多类别攻击分类。 创新点在于将表格网络流量数据转化为可指令化的自然语言提示，并利用参数高效的LoRA技术在开源LLM（Llama‑2 7B）上实现对有限标注数据的高效学习，从而显著提升数据效率。 采用的技术包括指令调优（instruction‑tuning）、LoRA参数微调、Llama‑2 7B 大型语言模型、文本化提示生成以及对比传统 ML/DL 基线模型（CNN、DT、RF、LightGBM、XGBoost、Autoencoder、PCA+Ensemble、FS+Ensemble）。 使用真实世界的 UAV‑ID 数据集，包含5类流量（Benign、DoS、Replay、Evil Twin、FDI），只利用网络层的 11 维特征进行实验。 在不同训练规模（Train‑5K、Train‑10K、Train‑Full）下与多种基线模型对比，LLM‑IDS 在 5K 样本上 F1‑score ≈84.5% 并超过使用两倍样本的基线，整体最高性能优于所有基线，但单样本推理耗时约 466 ms。 主要限制包括：推理延迟高、对大规模LLM的算力和成本要求高、尚未评估对提示注入攻击的鲁棒性，未来需通过模型压缩与知识蒸馏等方法适配边缘设备。

---

## 618. When Does Hindsight Supervision Help Commodity Futures Forecasting? Evidence from Matched Neural Controls, Latent Factor Audits, and Signal-to-Noise Transitions

**arXiv ID:** 2612.14486 | [PDF](https://arxiv.org/pdf/2612.14486v1)

**作者:** Abhijit Gupta `[一作]` `[通讯]`, Abhijit Gupta

**关键词:** `Computational Engineering, Finance, and Science` `Recurrent Neural Network` `Auto Encoder` `Time Series` `Tabular` `Finance Related`

本文研究了在商品期货预测中使用回溯监督（hindsight supervision）来改进稀疏潜在编码器与解码器的联合训练，并评估其在实际交易数据上的实证效果。 创新点在于：①提出并量化“回溯监督”在时间序列中的作用机制；②设计严格匹配的直接监督对照实验、代码置零干预和幅度校准控制；③构建可复现的低信噪比商品期货实验框架，并用合成SNR实验解释回溯监督失败的根源。 采用的技术包括：稀疏稠密字典的前向传播与近似的迭代软阈值（ISTA）求解器；两种神经网络架构（compact线性字典+前馈解码器与大规模双LSTM递归网络）；正则化与自编码器匹配损失；统计检验与经济计量套件（Clark‑West、Hansen MCS、Pesaran‑Timmermann等）。 数据集为15个公开日常商品期货市场（铜、WTI、黄金等）2007–2026年日收盘价，配合4条宏观经济通道（美联储两年、十年国债收益率、USD/EUR汇率）及外部物理因子（原油库存、FOMC声明、隐含波动率）。此外使用合成数据验证SNR理论。 比较方法：与多种基准模型对比（persistence、线性Ridge、梯度提升、PatchTST多通道与单通道注意力模型），使用严格的时间分割、目标净化、相同模型规模与初始化；在多项经济计量检验与块引导置信区间下评估RMSE和方向性准确率。结果显示：回溯监督在重构阶段可显著降低RMSE（约70%），但在部署阶段往往不超过或低于直接监督；相较于简单基准，表现并不优异，部分场景甚至更差。 局限性包括：仅使用前月报价序列，未考虑实际交割、滑点与交易成本；宏观通道采用固定版式，未反映修订；仅评估15个公开市场，未覆盖更高SNR或高频数据；模型规模有限，未探索更复杂的多视角架构；实验为回测性质，缺乏实时交易验证。

---

## 619. Supervised Machine Learning for Predicting Intimate Partner Violence from Population-Based Survey Data

**arXiv ID:** 2612.13757 | [PDF](https://arxiv.org/pdf/2612.13757v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 620. Conditioning on Control: A Latent World Model for Cross-Plant Anomaly Detection

**arXiv ID:** 2612.14630 | [PDF](https://arxiv.org/pdf/2612.14630v1)

**作者:** Luyao Wang `[一作]` `[通讯]` (University of Malaya), Luyao Wang (University of Malaya)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Recurrent Neural Network` `World Model` `Time Series` `Tabular`

提出一种基于记录的动作条件潜在世界模型，用于跨工厂共享的过程环路中预测传感器响应并检测异常。 创新点包括：①使用响应型medoid匹配将目标工厂的运行模式与源工厂的相似模式对应；②通过匹配后迁移源工厂的局部转移适配器作为先验，提升目标模型的预测精度；③在预测误差基础上构造标准化的forecast-surprise分数，并采用块级阈值校准实现可控误报率。 核心技术：GRU编码器+GRU转移+MLP解码器的潜在动力学模型；K-medoids聚类与响应式匹配；多步条件预测与负对数似然损失；标准化分数与排名阈值校准。 使用iTrust Secure Water Treatment（SWT）和Water Distribution（WD）测试平台的历史数据，进行双向实验（Tank A↔B）。 与持久化模型、线性自回归、GDN、TranAD及全局/局部适配器比较；在8 小时目标适配预算下，响应匹配的局部适配器在AUPRC上与全局适配器相当，但误报率更低；在双向实验中，AUPRC约0.53，误报率≈0.2–0.3/小时。 局限性包括：①需要预先定义的共享信号映射和充分的正常历史；②匹配依赖于相同的动作模式，无法处理未知或极端操作；③阈值校准在不同运行阶段可能漂移；④仅评估单一物理环路，对跨环路异常的覆盖有限。

---

## 621. Class-Aware Fuzzy Prototype-Based EEG Workload Classification with Cross-Subject and Cross-Session Generalization

**arXiv ID:** 2612.14632 | [PDF](https://arxiv.org/pdf/2612.14632v1)

**作者:** Ma Lei `[一作]` (Nantong University), Li Ting `[通讯]` (Chinese Academy of Medical Sciences and Peking Union Medical College)

**关键词:** `Artificial Intelligence` `Classification` `Convolutional Neural Network` `Transformer` `Time Series` `Biomedical Data`

本文提出了一种类感知模糊多原型框架，用于在EEG工作负荷分类中实现跨主体和跨会话的泛化，并通过原型-成员关系提供模型内可解释性。 创新点在于：①将每个工作负荷类别建模为多个可学习原型；②通过基于距离的模糊成员关系对原型进行软聚合，避免单一中心分类器的脆弱性；③将原型-成员接口作为内在解释手段，使模型对不同用户/会话的多模态表征具有鲁棒性。 技术方案包括：CNN+Transformer编码器、MST多尺度时间块、SE通道注意力、类感知模糊层（多原型软聚合），以及可选的域对抗网络（DANN）和深度度量学习正则化。 实验使用四个代表性EEG工作负荷范式：COG-BCI N-Back、COG-BCI MAT-B、EEGMAT DMAT、SIMKAP STEW。 在单会话、跨主体（LOSOCV）和跨会话（同一用户与不同用户）等目标无监督泛化设置下，与FBCSP‑SVM、EEGNet、EEGMeNet等多种基线对比，本文方法在跨主体F1上均显著领先（最高+17.15个百分点），跨会话F1也取得显著提升，整体性能优于现有方法。 局限性包括：①原型数量和软聚合参数的选取仍基于经验；②缺乏对多级或连续工作负荷估计的扩展；③解释性分析仍需统计显著性验证；④未评估模型尺寸、计算成本和在边缘设备上的部署可行性；⑤未来需研究自适应原型选择和更深层次的神经生理学验证。

---

## 622. Data-Efficient Attribute Classification for Wildlife Re-Identification with Vision Foundation Models

**arXiv ID:** 2612.14262 | [PDF](https://arxiv.org/pdf/2612.14262v1)

**作者:** Ankit Kumar Upadhyay `[一作]` (Rensselaer Polytechnic Institute), Charles V. Stewart `[通讯]` (Rensselaer Polytechnic Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Transformer` `Contrastive Learning` `Image`

针对野生动物摄影重新识别（re-ID）中的上游任务，提出一种基于 SAM 3 实例分割、冻结 DINOv3 ViT 嵌入和轻量级 CPU 分类器的端到端流程，用以判断检测框的视角（VP）和可用于计数的可观测注释（CA）标签。 创新点：
① 通过冻结大规模视觉基础模型（SAM + DINOv3）取代传统 CNN 的全量微调，实现标签稀缺场景下的高效适配；
② 系统性评估背景遮罩（masked vs unmasked）在不同物种、数据集与域间迁移中的效果；
③ 通过共享性能目标（T）和 N_conv 指标，量化标签效率并与 fine‑tuned CNN 直接对比；
④ 公开实现与实验拆分，便于复现与后续研究。 技术栈：SAM 3 进行物种级提示分割；冻结 DINOv3 ViT‑L/16 生成 1024 维 CLS 嵌入；Hungarian 匹配将检测框与标注框关联；轻量级分类器包括 SVM、RF、LR、SVM、NB、MLP 等；所有分类器在 CPU 上训练；评估指标为 macro‑F1 与 accuracy。 数据集与物种：
- 8 种动物（Grevy's zebra, Plains zebra, Masai giraffe, Nyala, Hyena, Leopard, Whale shark, Sea turtle）
- 7 公共数据集：GZCD, GZGC, NyalaData, HyenaID2022, LeopardID2022, WhaleSharkID, SeaTurtleID2022。
- 共 13 个任务设置（VP/CA 结合陆生/水生类别），涵盖 12 个训练比例与 5 轮外部折叠。 比较方法与性能：
- 与 ImageNet‑预训练的 EfficientNet‑B4（VP）和 ResNet‑50（CA）在相同裁剪、分割与数据拆分下直接对比。
- 采用 macro‑F1 为主指标，计算共享目标 T，并记录达标所需标签数 N_T。
- 结果显示：陆地任务中，冻结 DINOv3 的模型在 full‑data 级别上与 CNN 一致或更优（8/9 任务），并在共享目标下仅需 2–5 倍更少标签；
- 水生任务中，冻结模型保持在 CNN 0.03 F1 范围内；
- 背景遮罩对陆地任务提升 0.013–0.067 F1，水生任务则偏好未遮罩，差异显著。 局限性：
① CA 评价仅限三种陆生物种，缺乏其余物种的标注；
② 训练/验证/测试拆分未统一分离源图像、遇到或个体，元数据不足导致分组不一致；
③ 仅评估 DINOv3；未对比 DINOv2、BioCLIP 等其他基础模型；
④ CNN 训练采用固定超参，未针对每个任务做全局调优；
⑤ 迁移实验同时改变多种因素（背景、光照、视角等），难以单独归因；
⑥ SAM 3 的检测-匹配仅依据框重叠，未验证像素级精度；
⑦ 未评估错误分类对身份匹配与种群估计的下游影响。

---

## 623. Locking and Unlocking Modules: Contextual Inference From Motor Learning for Adaptive Agents

**arXiv ID:** 2612.14069 | [PDF](https://arxiv.org/pdf/2612.14069v1)

**作者:** Tianyu Wang `[一作]`, Lihui Wang `[通讯]`

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Image` `Time Series` `Sequential`

提出并验证了一种基于模块化的情境推断框架 FCI，能在不覆盖已有模块的情况下进行自适应学习。 将可粘性 Chinese‑restaurant‑process（CRP）记忆与锁定基底、门控快速跟踪相结合，实现共享误差通道中精确定位并复用已存上下文。 采用贝叶斯因子化推断、Rao‑Blackwellised 采样器、Kalman 跟踪、模块化记忆与门控自适应等技术。 使用 LIBERO‑Spatial 机器人操作演示、冻结 VLA（GR00T N1.5）策略、CIFAR‑10.1 分类器以及理想化手臂和线性模块仿真数据。 与单上下文、全局后验、独立模块学习、因子切换等基线在闭环操作、VLA 适配和分类器自适应上对照，FCI‑F 在新组合上比基线快约 4–18 倍、误差低 0.1–0.4 cm 或 2–4 % 准确度提升。 要求模块签名可观测且近似线性、上下文记忆在变化频繁时需足够样本，对非线性/漂移签名处理有限，且在大规模模块数时计算量显著。

---

## 624. Training LLMs to Guide Research by Studying AI Research Papers

**arXiv ID:** 2612.15445 | [PDF](https://arxiv.org/pdf/2612.15445v1)

**作者:** Yuxiao Qu `[一作]` (Carnegie Mellon University), Aviral Kumar `[通讯]` (Carnegie Mellon University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Graph`

构建基于科研论文的决策任务，用规则和图结构将论文拆分为研究决策问题，并训练语言模型给出研究建议。 创新点在于利用论文内部的逻辑依赖生成短周期的“论文提取代理任务”，通过精细化的参考答案和多模型校准的Rubric奖励，避免昂贵的实验反馈。 使用图结构解析、文本转化、规则映射、Rubric生成与校准、监督微调（SFT）加上Rubric引导的强化学习（RL）技术。 数据集来自2024-2025年ICML/ICLR/NeurIPS口头论文和约10,000篇arXiv AI/ML论文，共约336,840个问答‑评判对。 与基线（SFT、继续预训练、PaperGym‑RL数据、RL‑only）对比，PESTO在问答Rubric分数提升约14%，在MLS‑Bench、NatureBench、nanoGPT、GRPO以及论文扩展任务上实现平均提升10‑15%，并在执行后评估中表现更好。 局限在于仍未将实验反馈整合进训练，Rubric可能无法完全覆盖所有科学合理性，且在部分任务中未能超过人类基准；模型依赖大量预训练参数，缺乏可解释性。

---

## 625. SafeGuide: From Refusal to Positive Guidance, A Large-Scale Bilingual Dataset for LLM Safety Alignment

**arXiv ID:** 2612.15066 | [PDF](https://arxiv.org/pdf/2612.15066v1)

**作者:** Qingyuan Zhong `[一作]` (Sun Yat-sen University), Jiachi Chen `[通讯]` (Zhejiang University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

构建了大规模双语（中英）安全对齐数据集 SafeGuide，设计细粒度安全分类体系，并通过 3H（Harmless、Helpful、Honest）双阶段拒绝采样生成高质量正向引导响应，随后利用该数据集对 Llama‑3.1、Qwen3 等模型进行监督微调。 创新点包括：①提出10大安全域 56 个细粒度子类别的安全分类体系；②采用改进的自指方法为低资源类别扩充查询；③基于统一 3H 标准的两阶段拒绝采样机制，显著提升响应质量；④将正向引导作为目标，减少简单拒绝，降低对齐税；⑤实现中英双语覆盖。 技术手段主要有：改进自指生成、两阶段 3H 评估与拒绝采样、四款 SOTA LLM（Qwen3‑235B‑A22B、GPT‑4.1、Deepseek‑R1、Llama‑3.1‑405B）生成多样答案、LoRA 监督微调、DeepSpeed ZeRO‑2、FlashAttention2、bf16 混合精度训练，以及 Deepseek‑R1 作为自动评估器。 使用的主要数据集：①原始查询来自 BeaverTails（英）和 SafetyPrompts（英、中文）共计约 137k 条；②通过自指扩充后得到 SafeGuide 训练集 150,558 条（58,964 中文 / 91,594 英文）；③测试集 SafeGuideEval 560 条；对照公开安全对齐数据集包括 SafetyPrompts、BeaverTails、Safe‑RLHF 等。 评估方法：在 SafeGuideEval（计算 3H 率）、HEx‑PHI（有害率）、JailbreakBench（攻击成功率）三大公开基准上对比；实验结果显示，Llama‑3.1‑8B‑SafeGuide 与 Qwen3‑8B‑SafeGuide 的 3H 率分别提升至约 65%–70%，有害率降至 2%–5%，且在 HEx‑PHI 与 JBB 上同样表现优于所有公开对齐数据集；对齐税（MMLU/CMMLU）基本不降甚至略升，验证了对齐策略的有效性。 局限性：①依赖自动评估器，评估标准仍较为严格且与人类评判存在偏差；②对英语相较中文提升更显著，双语一致性待进一步改进；③仅使用 LoRA 监督微调，未结合 RLHF 以进一步提升复杂推理与安全平衡；④在极端对抗攻击（高强度 jailbreak）下仍有轻微 ASR 上升；⑤生成多样性和长期一致性尚需更深入验证。

---

## 626. CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning

**arXiv ID:** 2612.14972 | [PDF](https://arxiv.org/pdf/2612.14972v1)

**作者:** Heming Lu `[一作]` (Central South University), Merouane Abdelkader Debbah `[通讯]`

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

提出CoPE框架，在后训练剪枝过程中通过修正目标和双曲度矩阵来处理已剪枝层的传播误差和注意力中的耦合误差； 创新点是把传播误差与Q–K耦合误差纳入统一的稀疏投影目标，使得剪枝时可动态调整目标和度量，兼容现有一轮剪枝后推理的后训练压缩流程； 使用二阶恢复、Kronecker分解的曲率估计、残差修正、行/块耦合求解器，并在SparseGPT、Wanda、OBR等剪枝后端中实现； 在OPT、LLaMA 2/3系列模型上，使用WikiText-2校准集进行剪枝；评估WikiText-2与C4的困惑度以及PIQA、BoolQ、HellaSwag、ARC-easy/挑战、WinoGrande的零样本准确率； 与原始剪枝方法相比，CoPE在50%–70%无结构稀疏和50%半结构稀疏场景下，往往可将WT2/C4的困惑度下降3–20%，在70%无结构稀疏下平均零样本准确率提升0–1.8个百分点，且对推理速度和显存几乎无影响； 局限性包括对校准集的依赖，残差估计和曲率可能导致过度或不足修正；Q–K耦合处理仍受顺序依赖，无法全局最优；在大模型与稀疏度极低时改进有限；

---

## 627. $π^2$: A Simple Framework for 2D-to-3D Registration

**arXiv ID:** 2612.14862 | [PDF](https://arxiv.org/pdf/2612.14862v1)

**作者:** Hao Deng `[一作]` (Xi'an Jiaotong University), Shaoyi Du `[通讯]` (China Mobile Communications Group Co Ltd)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Autonomous Driving` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Image` `Point Cloud`

提出一种匹配无关的图像‑点云配准框架，直接回归采样点在目标相机坐标系中的位置并通过闭式SVD求解最终位姿。 创新点在于将配准目标改为点对相机坐标的回归，避免显式2D–3D对应、可见性或重叠预测，辅以训练时的射线一致性约束，显著提升准确性与效率。 使用稀疏卷积骨干提取点云特征、DINOv2提取图像特征、交替注意力Transformer实现跨模态融合，并采用SVD闭式刚体对齐；训练损失包含坐标回归损失和射线一致性损失。 在KITTI与nuScenes两个常用户外数据集上进行评估，亦在7‑Scenes室内数据集上测试泛化能力。 与现有匹配驱动和匹配无关方法比较，KITTI成功率99.96%、nuScenes 97.66%，比ICL提升2.47%/6.72%；实时性能约25 FPS，速度提升至ICL的6倍，表现出色且鲁棒。 对图像的依赖强，跨域泛化有限；在完全6‑DoF扰动和室内环境下性能下降；对输入点云范围和图像分辨率敏感，需权衡精度与速度。

---

## 628. DejaWorld: Scaling Action-Conditioned World Models through In-Context Dynamics Grounding

**arXiv ID:** 2612.15199 | [PDF](https://arxiv.org/pdf/2612.15199v1)

**作者:** Zheng Cao `[一作]` (University of Massachusetts Amherst), Chuang Gan `[通讯]` (University of Massachusetts Amherst)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `World Model` `Vision-Language-Action Model` `Retrieval-Augmented Generation` `Video` `Multimodality`

引入 DejaWorld 框架，通过在上下文中检索历史视频-动作片段来训练与推理动作条件视频世界模型，实现跨机器人、跨环境的可扩展性与无参数更新的适应。 在训练与部署时使用基于查询的自学习检索器选择相关历史交互作为动态上下文，实现无校准的适应并且随着经验积累预测精度提升；学习了可训练的选择器。 采用预训练视频生成器与多视角观测，基于 DINOv2 的特征相似度构造查询-片段描述，使用可学习评分器与交替训练 selector 与 generator 的方式，构建经验库。 训练集包括 RLBench、RoboCasa、RoboMimic、DROID 的模拟与真实演示；评估集为 LIBERO-Pro2.0、AnchorZ、RoboDojo-Sim、RoboDojo-Real 等未见环境。 与 SyncWorld（有/无校准）和 Recent-8、固定权重版本对比；单臂与双臂设置下 PSNR/SSIM/LPIPS 均提升 1–2 dB；在政策预览任务中成功率从 43% 提升至 51%。 仍需依赖大量经验库，检索成本高；对极端未见动作或摄像头视角的泛化受限；选择器训练复杂，极小样本情况下表现不佳。

---

## 629. VESPA: Voice-flexible Ensemble Separation via Pitch-informed Analysis

**arXiv ID:** 2612.13907 | [PDF](https://arxiv.org/pdf/2612.13907v1)

**作者:** Junyoung Koh `[一作]` (University of Michigan), Carl S. Kim `[通讯]` (Seoul National University)

**关键词:** `Sound` `Audio`

提出一种先转录后分离的框架VESPA，用冻结的多音高估计器提供的身份一致的音高槽来引导波形重建； 创新点在于将可变数量的音高槽作为结构化条件接口，只需训练一个小型3.6 M参数的分离头，并通过音高先验绑定槽与源，实现无外部音高轨迹、无固定声部分配的自适应声部分离； 采用多尺度PQ-STFT输入的M0TET多音高估计器、音高槽中的和声先验、轻量级带BiLSTM的掩模头、SI‑SDR无序匹配训练； 在jaCappella、ACappellaSet、CSD、Cantoria、Dagstuhl、ESMUC等多声部合唱数据集上进行训练与评估； 与ConvTasNet、SepFormer、HTDemucs、ACappellaSet separator、TF‑GridNet等盲分离器以及理想比例/相位掩模进行对比，VESPA在两声部时与TF‑GridNet相当，在四、五声部时显著优于对手，平均每声SI‑SDR为8.9 dB，MUSHRA听感得分亦高于基线； 局限在于对多音高估计器的依赖，音高误差导致分离在高声部数量时受限；仅使用混合相位，未实现复杂值掩模；数据集多为合唱录音，未充分覆盖跨风格、低信噪比场景；

---

## 630. DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning

**arXiv ID:** 2612.14618 | [PDF](https://arxiv.org/pdf/2612.14618v1)

**作者:** Zhikai Lin `[一作]` (Xiamen University), Kunhong Liu `[通讯]` (Xiamen University)

**关键词:** `Machine Learning` `Classification` `Tabular`

提出了DNOF——一种针对高维低样本表格数据的神经斜面森林模型，结合树级独立特征门控与共享UODN实现输入依赖的特征子空间和表达力强的非轴对齐决策边界。 通过为每棵树引入独立的特征门控网络实现树级特征子空间多样性，并利用共享的统一斜面决策网络控制模型容量，既提升了HDLSS环境下的泛化能力，又保持了参数效率。 树级独立特征门控网络、统一斜面决策网络（UODN）、自适应集成加权、ReLU/softmax、top-k特征筛选、噪声正则化、Rademacher复杂度分析。 在32个公开HDLSS数据集（特征维数856–54621，样本数50–1545）上评估。 与17种经典与深度表格学习方法（如RandomForest、XGBoost、LightGBM、CatBoost、SPORF、TabNet、GRANDE、TabM、TabPFN等）进行5×5交叉验证及F1宏平均比较，DNOF获得最佳平均排名（3.06），显著优于其他方法，尤其在HDLSS场景中表现突出。 仍受限于固定树结构和特征门控的选择率调参，需要进一步探索自适应结构学习和更丰富的特征交互建模，以进一步提升复杂任务的性能。

---

## 631. ShadowSched: Optimizing LLM Scheduling Continually with In-Production Shadow Simulation

**arXiv ID:** 2612.14428 | [PDF](https://arxiv.org/pdf/2612.14428v1)

**作者:** Jiahao Wang `[一作]` (Shanghai Jiao Tong University), Rong Chen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Transformer` `Large Language Model` `Text` `Time Series` `Tabular` `Benchmark`

研发了一套名为 Shadow 的持续调度策略定制框架，用离线搜索和全规模 CPU 模拟的 shadow simulation 在生产环境中验证并部署更优的 LLM intra‑cluster 请求调度策略。 创新点包括：
• 结合离线策略搜索与在线 shadow simulation 的双阶段流程，解决大规模集群上策略验证慢且不可靠的问题；
• 构建可在一天内完成校准的模块化集群模拟器，准确模拟路由、全局 KVCache 与 CPU 逻辑；
• 通过编码代理实现自动校准与重校准，显著降低维护成本；
• 用 Rust 提升仿真速度至 6.9× 实时，并保持 5% 以下的 MAPE。 核心技术：
• 离线策略搜索与超参调优；
• 全规模 CPU 仿真（模拟 GPU 推理、KVCache、路由、CPU 逻辑）；
• Shadow simulation 在生产网关实时复制请求；
• 模块化校准与错误定位；
• 编码代理自动提取 kernel‑level DAG 与重建 GPU 预测器；
• Rust 实现高效事件驱动仿真。 使用数据集：
• 16 周生产日志，覆盖约 2000 个集群，约 100k GPU；
• 记录的请求轨迹（arrival time、输入长度、输出长度等）；
• 多种 MoE 与稠密模型（如 Qwen3‑32B、Qwen3‑Next‑80B‑A3B、2.4T 混合模型）在数千 GPU 集群上的实际工作负载。 评估方法：
• 通过 MAPE（5 分钟窗口）比较仿真 TTFT 与生产 TTFT，平均误差 < 8%；
• 对比手工调优与开源基线策略（llm‑d、Dynamo、LMetric 等），发现 Shadow 提出的策略平均 TTFT 降低 13%、P90 降低 27%；
• 在生产中进行 24h canary，验证仿真预测与真实效果一致；
• 对比旧引擎与新引擎、规模变化等情景，展示 1‑1 验证与校准对结果的影响。 局限性：
• 模拟器对突发排队、异常状态（如 KVCache 保存错误）仍难以完全准确，导致高峰时误差可达 20% 以上；
• 需要工程师参与校准与代码调整，尽管已自动化但仍有人工成本；
• 当前实现主要面向 prefill‑only 集群，PD‑disaggregated 与 inter‑cluster 调度仍需扩展；
• 新策略的生成与部署需要进一步验证与消融，避免过度拟合到离线轨迹。

---

## 632. Ghost: A Formal DSL for Secondary School Geometric Proof

**arXiv ID:** 2612.14757 | [PDF](https://arxiv.org/pdf/2612.14757v1)

**作者:** Hwei-Shin Harriman `[一作]` (Carnegie Mellon University), Joshua Sunshine `[通讯]` (Carnegie Mellon University)

**关键词:** `Programming Languages` `Transformer` `Large Language Model` `Text` `Image` `Multimodality`

设计并实现了一个基于DSL和自动校验器的系统，用于表示、验证和可视化中学几何证明，并搭建了从教材提取证明的完整管道。 提出人类可读的几何DSL和坐标无关、概念对齐的校验器，支持部分证明、自动诊断反馈，并通过Rocq形式化证明其安全性；同时实现从教材自动提取99/102个符号证明，覆盖率高。 使用DSL（文本化证明表示）、Rocq形式化校验器、WebAssembly编译为浏览器可运行的校验器、LLM（GPT‑5.5、GPT‑5.6、Claude）进行图像与文本提取与映射、React/Delta组件进行交互式渲染。 使用美国中学几何教材《Holt Geometry》中的102个符号证明作为测试集，最终成功提取并验证99个证明。 与现有几何证明检查工具（如QED‑Tutrix、GeoCoq、GeoGebra）在表达性、校验性和交互性方面做对比，达成97.06%的教材证明覆盖率；校验器在Rocq中形式化证明安全；实现代码行数大幅减少，能够在浏览器中实时交互。 局限性：仅支持符号证明，无法处理数值/代数推理；LLM在标签匹配和图像识别上仍偶有误差，需要人工干预；缺乏完整的学生可操作反馈模板，需进一步集成LLM生成可执行的教学反馈。

---

## 633. SpectroBench: Can Vision-Language Models Read and Draw Voice?

**arXiv ID:** 2612.15377 | [PDF](https://arxiv.org/pdf/2612.15377v1)

**作者:** Jie Chu `[一作]` (Shanghai Jiao Tong University), Muning Wen `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Machine Learning` `Transformer` `Vision Language Model` `Large Language Model` `Prompt Engineering` `Audio` `Text` `Multimodality` `Benchmark`

提出SpectroBench基准，用来评估视觉‑语言模型在读取和绘制音频谱图（语音、音乐）上的能力。 首次系统性验证VLM可读谱图与绘制谱图，并将其转化为可听音频，构建覆盖词、短语、音调和旋律的完整基准。 利用现有前沿VLM（GPT‑6.2 Astra、Claude Opus 5.5、Gemini 4 Neon/Carbon等）执行读取任务与生成Python绘图代码，再用Whisper与wav2vec 2.0识别语音，评估绘制准确度。 使用Common Voice语音样本、人工合成的虚构词、短语、中文音调、和弦类型及随机旋律；共400读取题和100绘制题。 通过多选读取准确率、无选项开放式读取准确率、绘制后语音识别准确率进行对比；单词读取成功率64–76%，绘制单词识别率52–62%，短语绘制远优于读取，旋律读取与绘制几乎完美。 受限于最强模型已达旋律项目上限、短语读取仍差距大、案例研究规模有限，且评估仅基于现有VLM和两种识别器。

---

## 634. SHARP: Sparse Hardware for Accurate Recurrent Processing

**arXiv ID:** 2612.15178 | [PDF](https://arxiv.org/pdf/2612.15178v1)

**作者:** Riccardo Revalor `[一作]` (University of Illinois Chicago), Debjit Pal `[通讯]` (University of Illinois Chicago)

**关键词:** `Neural and Evolutionary Computing` `Recognition` `Spiking Neural Network` `Audio` `Time Series` `Sequential`

提出了一种基于FPGA的事件驱动稀疏神经网络加速器，可支持递归SNN与树突神经元，并实现FP32精度的比特级一致性。 创新点包括：①使用可形式化验证的FPGA原语实现树突分支动态；②事件驱动设计仅对激活突触进行计算；③在FP32下保持完全比特级一致，避免精度损失；④结合树突神经元与事件驱动实现精度与能耗的双重提升。 技术手段包括：LIF与树突分支模型、事件驱动计算单元、FPGA原语库、形式化验证（PAST）、Vitis HLS、HBM多SLR设计、并行事件通道与神经元通道。 使用三大语音识别数据集：SHD、SSC 与 TIMIT。 对比方法：与CUDA/C++编译的GPU（RTX 6000 Ada）以及多款现有FPGA/SNN加速器（Spiker+、FeNN‑DMA、Chen等），通过准确率、吞吐量、能耗与能效等指标评估。结果显示，在FP32下本加速器相较GPU可实现最高19×吞吐率、45×能耗降低；相较现有FPGA实现可获得10–22×的能效提升，同时树突模型平均提高15.1%准确率。 限制：目前仅支持FP32精度且仅在大规模数据中心FPGA（Alveo U55C）上实现；未针对低功耗边缘FPGA或定点数实现；评估范围局限于语音识别任务，缺乏对其他任务和硬件平台的验证。

---

## 635. How Missing Labels Change Focal-Loss Comparisons in Pedestrian Attribute Recognition

**arXiv ID:** 2612.14191 | [PDF](https://arxiv.org/pdf/2612.14191v1)

**作者:** Houssam El Mir `[一作]` `[通讯]` (Zhejiang University of Technology), Houssam El Mir (Zhejiang University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Classification` `Data Synthesis` `Convolutional Neural Network` `Image` `Benchmark`

对齐 PETA 与 PA‑100K 数据集，构建 20 个属性的合成数据集，使用同一组 ResNet‑18 检查点在两种评分策略（含零填充与排除未标注项）下评估 BCE 与 focal loss 的性能，比较固定阈值与调优阈值下的宏 F1。 阐明未标注标签如何改变评估协议与决策阈值，从而影响不同损失函数在同一模型上的相对排名；提供可复制的评估流程与结果的细粒度分析。 使用 ImageNet 预训练的 ResNet‑18 + 20 类线性输出、Adam 优化器、数据增强、宏 F1 评价、阈值搜索与宏 F1 计算；所有实验均在 FP16 下进行。 公开数据集 PETA 与 PA‑100K（子集 90k）混合而成的合成数据集，共 19k+90k 张图像，覆盖 20 个属性。 比较方法：在固定阈值 0.5 与按验证集调优的阈值两种决策规则下，计算两种评分策略下的宏 F1；结果显示排除未标注项可使宏 F1 上升 1.3–4%，并且焦点损失的最佳 α 在两种评分策略下顺序相互颠倒，阈值调优后 ranking 进一步变化。 局限性：仅使用 ResNet‑18、单个 γ=2 的 focal 参数、仅三次随机种子；未在训练时使用有效性掩码；仅评估已标注项，对未标注项性能未知；结果是回顾性重评分，未验证训练时直接处理缺失标签的效果。

---

## 636. From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models

**arXiv ID:** 2612.14222 | [PDF](https://arxiv.org/pdf/2612.14222v1)

**作者:** Devichand Budagam `[一作]` (Indian Institute of Technology Kharagpur), Pawan Goyal `[通讯]` (Indian Institute of Technology Kharagpur)

**关键词:** `Computation and Language` `Generation` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Diffusion model` `Large Language Model` `Text`

研究Masked Diffusion Language Models（MDLM）的解码调度器（scheduler）与模型、任务、步数预算之间的交互，并提出可观测的预测误差与选择误差代理来解释调度器性能波动。 创新点在于：1) 将生成误差分解为预测误差和选择误差，构造可观测代理；2) 通过历史匹配干预证实选择误差是模型-调度器交互的主要来源；3) 基于代理实现测试时的自适应调度器选择和轨迹筛选，从而显著提升性能并降低计算开销。 使用的技术包括MDLM推理、预测误差/选择误差代理计算、历史匹配干预、Spearman相关性分析、代理引导的早期调度器选择与轨迹筛选。 使用的数据集有：1) 合成的概率上下文无关文法（PCFG）语料；2) 四个实际任务数据集：HumanEval、MBPP、GSM8K 与 MATH-500；模型为三种MDLM：LLaDA‑8B‑Base、LLaDA‑1.5 与 Dream‑7B。 对比方法包括：在168个（模型、调度器、任务、步数预算）配置上进行全量评估；代理引导的早期调度器选择在8步时即可恢复69–85%的最佳调度器提升，同时节省58–64%的前向推理；轨迹筛选可在某些调度器上超过确定性解码最高6.8分。总体性能与计算效率均显著优于传统固定调度器或随机/确定性解码。 局限性包括：仅评估三种MDLM和六种调度器，生成长度不超过512；代理在自然语言任务中受模型校准误差影响；历史匹配干预仅针对LLaDA与LLaDA‑1.5；NFE未考虑硬件延迟、内存与并行成本；实验结果可能不直接迁移至其他模型、语言、长序列或开放式生成任务。

---

## 637. CoINA: Bridging Privacy and Performance in Multi-Domain Service Function Chain Partitioning with Communication-Native Attention

**arXiv ID:** 2612.14070 | [PDF](https://arxiv.org/pdf/2612.14070v1)

**作者:** Cyril Shih-Huan Hsu `[一作]` (University of Amsterdam), Chrysa Papagianni `[通讯]` (University of Amsterdam)

**关键词:** `Machine Learning` `Safty and Privacy` `Optimization` `Transformer` `Reinforcement Learning` `Graph`

提出了一种名为 CoINA 的通信原生注意力框架，用于在多域 6G 网络中实现既隐私友好又高效的服务功能链划分（SFCP） 创新点在于将请求条件化的注意力计算拆分到域侧和编排器侧，仅交换标量兼容性 logit，避免传输原始状态或高维特征，使通信成为决策策略的内在组成部分 采用了基于注意力的跨域交互、分布式强化学习（actor‑critic）以及自注意力序列建模，并对比了 Split Learning 等隐私保护方法 使用了真实网络拓扑（Netrail 与 Nobel-US）以及合成的线性服务功能链请求数据集进行评估 与 SDAC、AucMARL 及全信息 CoINA‑FI 进行对比，CoINA 在 Nobel-US 上的平均接收率为 89.74%，仅比全信息低 0.32% 并显著优于 SDAC（+6.50%）和 AucMARL（+21.84%） 局限性包括缺乏正式的隐私安全证明、在多域交互中可能出现累积泄露风险、实验仅覆盖单一资源类型且未考虑更复杂拓扑或多资源场景

---

## 638. From AI-ready to Agent-ready: Towards New Paradigm of Scientific Data Sharing in Agentic AI Era

**arXiv ID:** 2612.14701 | [PDF](https://arxiv.org/pdf/2612.14701v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 639. Talking to Your Home's Data: Label-Free Question Answering over Ambient Sensor Data with HomeAsk

**arXiv ID:** 2612.14346 | [PDF](https://arxiv.org/pdf/2612.14346v1)

**作者:** Alexander Karpekov `[一作]` (Georgia Institute of Technology), Thomas Plötz `[通讯]` (Georgia Institute of Technology)

**关键词:** `Human-Computer Interaction` `Retrieval` `Explainability and Interpretability` `Transformer` `Large Language Model` `Contrastive Learning` `Retrieval-Augmented Generation` `Time Series` `Text` `Multimodality`

本研究实现了 HomeAsk 系统，能够根据自然语言问题直接检索和解释家庭环境传感器的时序数据，而不依赖预先定义的活动标签； 创新点在于：①提出开放式人类活动检索（HART）框架，支持任意语言查询；②结合跨模态对齐技术，将传感器事件与文本描述映射到共享嵌入空间；③通过 LLM 规划器判断每个家中传感器能否观测到问题所述行为，形成可解释的拒绝；④在检索后使用确定性统计测量与检验，生成可信答案； 技术手段包括：Transformer 传感器编码器、冻结的 CLIP 文本编码器与投影头、对比学习与掩码语言模型联合训练、LLM（Gemini 3.1 Pro）用于规划和报告、余弦相似度阈值检索、基于时间窗的窗口聚合与统计检验； 使用 CASAS 三个智能家居数据集（Milan、Aruba、Cairo）以及从三位照护者访谈中收集的 29 个自然语言问题； 在文本检索基线的基础上，HomeAsk 的传感器嵌入检索在 mAP 上提升至 0.51（vs. 0.40），并在 87 组问答对中获得 76% 的正确结果（支持回答 42 组，合理拒绝 24 组），表现优于纯文本或无对齐方案； 主要局限包括：①答复可行性判断多依赖人工判断，误判率较高；②检索阈值需使用标签数据设定，部署时缺乏自动化；③固定 60 秒窗口限制了对长时行为的捕捉；④未提供仅 LLM 直接回答的基线；⑤问题集规模与真实部署场景差距。

---

## 640. Lattice operations and negations on dual hesitant fuzzy sets and intuitionistic hesitant fuzzy sets

**arXiv ID:** 2612.14855 | [PDF](https://arxiv.org/pdf/2612.14855v1)

**作者:** Luis Merino `[一作]` (University of Granada), Evangelina Santos `[通讯]` (University of Granada)

**关键词:** `Artificial Intelligence`

在传统的双惰性模糊集上构建了格结构，并给出了合适的运算与否定运算。 通过将双惰性模糊集嵌入到直观惰性模糊集，成功实现了格运算，解决了原有运算不满足格性质的问题，并提供了基于格理论的否定运算框架。 利用格理论、直观惰性模糊集的构造、对称序的映射和否定映射的性质进行理论推导。 未使用具体数据集，纯理论研究。 未进行实验比较，主要通过理论证明展示运算满足格性质，性能未涉及。 局限性在于仍未给出具体聚合、归约或分数函数等应用运算，并且对非界限格的推广尚未探讨。

---

## 641. FLEKHS: Flexible Knowledge Harvesting with Human-in-the-Loop for Clinical Applications

**arXiv ID:** 2612.14567 | [PDF](https://arxiv.org/pdf/2612.14567v1)

**作者:** Jyotishka Das `[一作]` (CentraleSupélec), Paul-Henry Courn{è}de `[通讯]`

**关键词:** `Human-Computer Interaction` `Explainability and Interpretability` `Safty and Privacy` `Large Language Model` `Biomedical Data` `Graph` `Tabular` `Text` `Electronic Health Records`

在MongoDB数据库中自动化构建可解释的知识图谱（KB），并通过人工审核保证数据关系的准确性，最终生成只读查询接口； 创新点在于：①利用仅本地小型语言模型和启发式规则从无模式数据库中提取包含关系与关联关系；②记录每一步人机决策，形成可追溯的推理状态；③提供自然语言属性匹配与路径推理的查询工具，保护敏感数据不被外泄； 技术包括：Python推理引擎、PyMongo聚合采样、MiniLM-L6-v2嵌入、基于阈值的唯一性/相似性/包含性三重评分、React+FastAPI审阅界面、MongoDB图形化存储； 实验数据集为：CMI‑PB（多组学关系型数据）、MIMIC‑IV（FHIR格式的混合关系/嵌套数据）和IMpower150（纯嵌套临床试验数据）； 与传统手工构建知识图谱或全量LLM推理相比，FLEKHS在保持高可解释性和人机监督的前提下，能够在三种不同结构的数据集上快速完成 KB 构建，查询成功率超过 90%，并显著降低对外部云模型的依赖； 局限性包括：①阈值和采样参数需人工调优，可能影响结果一致性；②仅支持基于字段名称相似性和包含性的关联，复杂语义关联可能漏检；③当前查询引擎仅为启发式，无法覆盖所有复杂查询场景；

---

## 642. LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation

**arXiv ID:** 2612.14821 | [PDF](https://arxiv.org/pdf/2612.14821v1)

**作者:** Yuanhe Guo `[一作]` (New York University Shanghai), Hongyi Wen `[通讯]` (New York University Shanghai)

**关键词:** `Artificial Intelligence` `Generation` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Contrastive Learning` `Image` `Text`

提出了LoUPE、LoUPE Score与LoCAL三大组件，能够基于CLIP空间差异自动生成诊断提示、评估LoRA质量并通过权重直接检索LoRA； 创新点在于：1）以基准与LoRA生成图像在CLIP空间的差向量分布来表征LoRA行为；2）通过LLM+VLM驱动的双阶段诊断提示构建，实现自适应诊断与弱提示替换；3）设计LoUPE Score基于稳定性、精度与强度三因子评估LoRA；4）开发LoCAL权重编码器，使文本/图像查询可直接从LoRA权重检索。 主要技术包括：CLIP图像编码、PCA与差向量统计、LLM（如ChatGPT）提示生成、VLM（如Qwen3‑VL）弱提示改进、InfoNCE对比损失的权重‑CLIP对齐、Transformer与双线性测度的权重编码。 使用ImageGem公开的6,635个Stable Diffusion 1.5 LoRA，包含下载量排名和均匀抽样的长尾集合；训练和评估时进一步划分为训练/验证/测试集。 在检索任务中，LoCAL在不使用元数据或生成图像的条件下，image‑to‑LoRA Recall@10 与非Oracle方法相近，并在image‑to‑LoRA任务中表现最佳；text‑to‑LoRA Recall@1 与Stylus+相近但略逊；与CARLoS、Stylus++比较，LoCAL在小池中比Stylus更强，整体上仍低于Oracle。 局限性包括：1）依赖CLIP和VLM的语义覆盖，可能忽视视觉细节；2）诊断提示和Score受初始提示质量影响；3）未在SDXL或DiT等更大模型上验证；4）在大规模候选池下召回率仍低于基于生成图像的检索方法。

---

## 643. PRESAGE: Early Pathogen Detection via Interpretable Neural Sequence Modeling on Multi-Modal Agricultural IoT Data

**arXiv ID:** 2612.15360 | [PDF](https://arxiv.org/pdf/2612.15360v1)

**作者:** Juan Esteban Vargas `[一作]` (Purdue University), Christopher G. Brinton `[通讯]` (Purdue University)

**关键词:** `Machine Learning` `Anomaly Detection` `Explainability and Interpretability` `Agriculture Related` `Transformer` `Supervised Fine-Tuning` `Time Series` `Multimodality`

提出 PRESAGE 框架，结合显式持续时间的 HDP‑HSMM 与长上下文 Transformer 对多模态农业 IoT 数据进行时间序列建模，预测病害感染时机并生成可解释的警报与建议。 创新点在于：① 将半马尔可夫持续时间模型与状态空间模型融合，捕捉场地状态的持续与转移；② 引入轨迹匹配生成可复用的 GSIG（Generated Signature）签名，用于解释风险变化；③ 通过 LoRA 低秩适配器对语言生成器进行任务特定微调，保证语言输出不影响预测；④ 将预测与解释分离，避免生成文本干扰风险估计。 技术手段包括：HDP‑HSMM、持久时间（Gamma‑Poisson）模型、状态空间模型（SSM）与长上下文 Transformer（Granite 4.0 H‑Micro）、LoRA 低秩适配、结构化与融合风险路径、事件时间监督、SFT 与 DPO 微调。 使用合成的 2000–2025 年农田 IoT 模拟数据（含气象、土壤、作物生长、VOC、分子测定等），并通过 2025 年 IoT4Ag 现场采集验证框架与接口。 与结构化输入基线和冻结嵌入基线进行对比评估；在 10 天预测窗口下，LoRA 风险模型 AP 提升至 0.894（相较 0.788），在 1 天窗口 AP 为 0.698；在 5% 误报预算下，敏感度从 45.5% 提升至 68.2%。性能指标包括 AP、F1、敏感度、误报率、Brier、ECE 等。 局限性包括：① 合成数据的外部可迁移性有限，未覆盖真实农场的生物和空间复杂性；② 模型假设（高斯发射、固定状态数、持久时间分布）可能与实际不符；③ 需要漂移监测与局部再校准；④ 语言评估基于偏好，而非预测准确性；⑤ 目前缺乏现场农户决策验证。

---

## 644. A $4/5$-Approximation Algorithm for Uniform Dial-a-Ride

**arXiv ID:** 2612.14228 | [PDF](https://arxiv.org/pdf/2612.14228v1)

**作者:** Junhui Ye `[一作]` (Hangzhou Dianzi University), Zhi-Zhong Chen `[通讯]` (Tokyo Denki University)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文提出并分析了一个单车、单调时间限制的 Dial‑a‑Ride 问题，目标是在统一度量空间内在给定时间预算内最大化完成的请求数，给出了一个 4/5 的近似算法。 创新点包括：① 通过 Extend 子程序对四请求链和三请求链进行扩展、旋转、短环拼接，构造无交叉的长链段；② 利用残余请求图的结构和顶点标签（h、h_or）实现对最优解的有效上界；③ 采用辅助权重和二值标签的计数技术，结合时间计数，取得比原先 2/3 更好的 4/5 近似保证；④ 通过枚举常数长度前缀消除起点请求和并行请求的限制。 主要技术手段包括：链扩展子程序 Extend；链分块与顶点标签赋值；残余图的链长度上界；辅助权重 ω 与二值标签 h_b 的计数；凸性与代价消除的推导；多项式时间实现分析。 论文未使用任何实验数据集，所有结果均为理论证明；仅通过一个示例图说明 4/5 比率的紧致性。 与之前的 2/3 近似算法相比，本文的算法在理论上提升至 4/5 近似；通过对四种终止情况的分析证明了该比率对所有允许的决策都是紧的；算法的时间复杂度为 O(n^4|V| + n^9)，其中 n 为请求数。 局限性：仅适用于统一度量、单位收入、请求点两两不同、单车辆且所有请求预知的离线模型；不考虑自环请求或非统一度量；当请求数大时，O(n^9) 的时间复杂度较高；并未证明 PREFIX‑FOUR‑BID‑FC 在更一般模型下的 4/5 近似比率是否同样成立。

---

## 645. Do Re-ranking Weights Selected on Interaction Logs Respect an Accuracy Budget? Evidence from KuaiRec

**arXiv ID:** 2612.13864 | [PDF](https://arxiv.org/pdf/2612.13864v1)

**作者:** Zhe Dong `[一作]` (University of Maine at Presque Isle), Zhe Dong `[通讯]` (University of Maine at Presque Isle)

**通讯引用:** 10 | [OpenAlex ID](https://openalex.org/A5139662471)

**关键词:** `Information Retrieval` `Recommendation System` `Video` `Tabular` `Sequential`

对KuaiRec的完整观测矩阵进行离线评估，检验在精度预算下选择重排序权重 λ 的鲁棒性，并比较稀疏采样、日志和候选集对模型排名及多样性等非精度指标的影响。 首次将完整观测数据与真实平台日志对比，揭示日志中对重排序成本的低估、不同采样方式对模型排名的影响，并系统评估多样性、序列化与校准指标在离线评估中的可靠性。 使用MMR与校准重排序、ILDLiked等多样性/多样性度量、Kendall τ相关性、规则A/B权重选择、均匀与基于播放量/正样本的采样等离线评估技术。 KuaiRec小型全观测矩阵（1411用户×3327视频）与大矩阵（7176用户×10728视频），包含真实观看记录与插入的测试视频。 通过在不同采样、日志、候选集设置下计算NDCG@10、SPADE、ILDLiked等指标，并用Kendall τ衡量与完整观测下的排名一致性，发现1%均匀采样保持大部分排名，但日志往往低估重排序成本并可能逆转正向训练模型的排序，重排序在日志上低估准确性损失。 研究仅限于短视频平台的固定模型族与贪婪类别重排序，日志与完整观测样本差异导致结果可能不具普适性，且仅评估已训练模型的离线性能，未覆盖在线部署效果。

---

## 646. Verifying Distributed Systems with Self-Checking Workloads

**arXiv ID:** 2612.15270 | [PDF](https://arxiv.org/pdf/2612.15270v1)

**作者:** Upamanyu Sharma `[一作]` (Massachusetts Institute of Technology), Nickolai Zeldovich `[通讯]` (Massachusetts Institute of Technology)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Safty and Privacy` `Large Language Model` `Agentic AI` `Text`

本文提出利用可执行的自检工作负载(SCW)描述分布式系统的终端正确性，并借助AI代理在Lean证明框架下对Go实现（如etcd、HashiCorp Raft等）进行自动化形式化验证，发现并修复多处隐藏错误； 创新点在于把可执行测试转化为可证明的安全性定理，使非专业开发者即可编写可验证的工作负载；通过AI代理自动生成中间规范与证明；在大型真实系统上实现完整验证； 主要技术包括：自检工作负载设计、Go代码到Lean的形式化语义映射、并发分离逻辑(CSL)、AI助手(Claude Code)生成证明、Porcupine线性化检查、trusted CSL规格与参考实现； 使用的“数据集”是公开的分布式系统代码库（etcd、HashiCorp Raft、七个研究原型）以及其随机工作负载； 验证方法：对比SCW未失败的定理覆盖率与传统测试/Jepsen，性能对比发现验证后的etcd与原版差距≤5%，研究原型验证后性能波动≤3%； 局限性：只覆盖安全性定理，无法验证活性；需依赖可信的外部库规格与运行时假设；SCW范围受限于工作负载编写，未覆盖系统所有可能状态与操作；

---

## 647. Near-Balanced Signed Graph Learning & Filtering for Depression Score Prediction

**arXiv ID:** 2612.14406 | [PDF](https://arxiv.org/pdf/2612.14406v1)

**作者:** Junyi Yao `[一作]` (Peking University), Wei Hu `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Graph Neural Network` `Transformer` `Biomedical Data` `Graph` `Magnetic Resonance Imaging`

本文设计并实现了一种基于近平衡符号图的 GMM 框架，用于 fMRI 数据的抑郁评分预测。 创新点在于：① 用近平衡图学习与图滤波的交替 GMM 机制；② 将其展开为 transformer‑style 网络，实现参数显著压缩且保持/提升性能。 主要技术包括：近平衡图构造、节点极化与弗朗索瓦最小化、ADMM 分裂、Lanczos 低通滤波、CG 求解、算法展开、PCA 降维与线性回归。 使用的数据集为 OpenNeuro ds002748，共 65 名受试者的静息态 fMRI 与自评抑郁量表（BDI）评分。 与多种基线（非图、正图、全平衡符号图、GNN、STAGIN 等）在留一受试者交叉验证下比较，MAE 8.72、RMSE 10.32、PCC 0.439、SCC 0.453，参数量仅 1.9K（低于 SOTA 95%），实现了 SOTA 级别的预测精度。 局限性包括：仅针对强反相关的 fMRI 信号，近平衡假设对强正相关数据不一定适用；模型在跨域或其他任务上的泛化能力需进一步验证。

---

## 648. Monitorability Is Not Portability: Directed Evidence for Runtime Monitor Reuse

**arXiv ID:** 2612.14846 | [PDF](https://arxiv.org/pdf/2612.14846v1)

**作者:** Zhuang Qiang Bok `[一作]` (Deep Insight Labs), Zhongtian Sun `[通讯]` (University of Kent)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Contrastive Learning` `Text` `Sequential` `Time Series`

研究运行时监视器在代理模型/工具/权限/任务环境变化后是否可重用，并提出有向证据框架和SELECT TRUST方法 将监控可行性拆分为监控性、可移植性、可操作性三维，并证明可移植性具有方向性与非单调性；提出基于目标证据的序列决策方法SELECT TRUST 使用AUROC、MMD、CORAL、环境对抗特征消除、冻结类条件诊断模型，以及Ville不等式的序列检验等技术 在GPT-5.5、GPT-4.1、GPT-4.1 mini的ToolSandbox、HarnessAudit、FIN三种可验证环境下的1532条运行记录上进行实验 与多种快捷方式（模型能力、MMD、零标签适配、诊断预测）对比，直接目标探测误差更低；SELECT TRUST在17个细胞中0.1置信度下假信任率约0.003，召回率约0.23 仅基于三模型网格、代表性受限、未评估实时中断、可操作性指标仅为后验阈值，且假设独立对偶性

---

## 649. Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for Retrieval-Augmented Generation

**arXiv ID:** 2612.13965 | [PDF](https://arxiv.org/pdf/2612.13965v1)

**作者:** Sanjali Yadav `[一作]` (University of Maryland), Bahar Asgari `[通讯]` (University of Maryland)

**关键词:** `Artificial Intelligence` `Retrieval` `Retrieval-Augmented Generation` `Large Language Model` `Text`

提出了一种针对大规模检索增强生成（RAG）系统的算法-系统协同设计框架Aldebaran，解决分布式向量存储的负载不均衡和查询预算固定的问题。 创新点包括：① 微聚类技术将语义聚类与物理分片分离，实现均衡分区；② 基于轻量级梯度提升回归器的查询难度预测模型，动态分配检索深度；③ 与分布式拓扑协同的检索调度，消除同步瓶颈。 主要技术：FAISS IVF+PQ量化索引、BGE-Large嵌入、梯度提升回归（GBR）预测器、Longest Processing Time（LPT）负载分配、树形分布式拓扑；实现侧重CPU-GPU流水线并行。 使用SPHERE真实Web规模向量数据集，结合TriviaQA、HotpotQA检索评测，实验中还使用Llama‑3.2‑3B、Gemma‑2‑9B等LLM。 与Hermes、PipeRAG、RAGCache及单体RAG基线对比，Aldebaran在100M向量数据上实现平均1.61×的吞吐提升、8.86×的单机提升；在困难查询上召回率从77.5%提升至91%；预测模型相较采样阶段降低了8×以上的计算开销。 局限性：需要额外的离线微聚类构建成本；微聚类数量和阈值需经验调优；在极端数据不均衡或网络抖动极端时仍可能出现尾部延迟；目前仅针对FAISS IVF结构，难以直接迁移至HNSW或DiskANN等索引。

---

## 650. Adaptive Hyper-parameter Transfer for Adaptive Step Sizes

**arXiv ID:** 2612.14838 | [PDF](https://arxiv.org/pdf/2612.14838v1)

**作者:** Davide Pucci `[一作]` (University of Florence), Holger Rauhut `[通讯]` (LMU Munich)

**关键词:** `Machine Learning` `Hyperparameter Search` `Optimization` `Convolutional Neural Network` `Image`

提出了一种自适应超参数迁移方法，能够将小模型上通过线搜索获得的完整步长序列迁移到大模型上。 创新点在于使用梯度范数比作为自适应迁移参数，实现对步长序列的动态缩放，并在确定性设置下给出了收敛性证明。 技术包括梯度下降、单调/非单调Armijo线搜索、μP参数化、梯度范数比缩放、以及理论收敛分析。 实验使用 MNIST、Fashion‑MNIST、CIFAR‑10 的 MLP、CNN、ResNet‑34 等数据集。 与直接在目标模型上使用的最先进随机线搜索（SLS、PoNoS）进行比较，结果显示自适应迁移在大模型上每步/每 epoch 更快，训练损失与测试精度相当或更好。 局限性包括需手动设定最小步长 α_min^T、理论上对目标模型光滑度 L_T 有依赖，且实验范围仍局限于较小规模网络，未来需验证更大模型和 Transformer。

---

## 651. RADNet: Retinex-based adaptive spatial diffusion network for thermal-guided low-light UAV image enhancement

**arXiv ID:** 2612.14633 | [PDF](https://arxiv.org/pdf/2612.14633v1)

**作者:** Yu Wang `[一作]` (Anhui University), Bin Luo `[通讯]` (Anhui University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Object Detection` `Segmentation` `Convolutional Neural Network` `Multimodality` `Image`

提出一种基于Retinex的自适应空间扩散网络（RADNet），用于低光照无人机图像增强，并结合热成像引导； 创新点在于设计了自适应指导提取模块（AGEM）联合评估可视结构恢复需求、热空间可靠性和跨模态一致性，并将其生成的共识引导映射同时用于热特征补偿和光照扩散； 采用Retinex光照-反射分解、稀疏特征选择、长程上下文建模、可靠性门控、迭代光照传播（IIP）、热边界响应、共享亮度增益等技术； 使用DroneVehicle、KUST4K和UWOT三个无人机低光照数据集，并在DroneVehicle上构造低光照与热成像配对； 与多种单模态和多模态基线方法（如Retinexformer、IclarNet、RMGNet等）进行对比，RADNet在PSNR、SSIM、LPIPS等指标上均取得最高分，并在车辆检测和语义分割等下游任务中显著提升性能； 局限性包括在极端严重低光照下仍难以恢复细纹、存在残留的光照泄漏以及对热与可视图像之间的空间对齐仍有一定依赖，未来需进一步改进对齐鲁棒性和更广泛的夜间场景适用性。

---

## 652. StateCake: Compiling Versioned Recurrent State for Branched LLM Inference

**arXiv ID:** 2612.14411 | [PDF](https://arxiv.org/pdf/2612.14411v1)

**作者:** Feiyang Wu `[一作]` (Peking University), Youwei Zhuo `[通讯]` (Peking University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

本文提出了一套运行时与编译器，能够在多分支 LLM 推理中对固定大小的递归状态进行版本化管理，既能共享已读行又能独立写入，显著降低显存占用并保持输出精度。 创新点在于将稀疏更新视作空间版本化、稠密更新视作时间日志化，并通过锁自由页表、增量哈希表、共享前缀折叠等机制，构造出可在 GPU 上无 CPU‑GPU 同步的多级版本树；此外，利用 OperatorIR 与 VersionSpec 生成专用 Triton kernel，并通过校准的布局规划器自动挑选最优存储方案。 核心技术包括：1）GPU 级多级版本树与引用计数；2）稀疏层的锁自由页表和二层增量哈希；3）稠密层的转移日志与共享前缀折叠；4）编译器将模型更新规则编译为 Triton kernel；5）基于运行时采样的布局规划器；6）CUDA‑Graph 及预填充行映射实现无同步推理。 评测数据集涵盖 SDM 6‑层/7‑B、FwPKM、Qwen3.5‑0.8B、GLA‑1.3B 四种模型，并使用 synthetic、NIAH、PG‑19 等访问路径与真实长文本推理请求进行实验。 与全复制、单层 copy‑on‑write、OneLA、TreeWY 等现有方案对比，稀疏模型在 beam 搜索中可实现高达 152 倍显存压缩、采样中 32.5 倍压缩；稠密模型在 beam 搜索中压缩 5.8 倍；整体推理延迟在 RTX‑4090 上约 0.79–0.93× 原生延迟，H100 上可达 0.83–0.98×，且在多分支/大宽度场景下仍保持低延迟。 局限性包括：1）需要在 GPU 上预分配显存池，难以动态扩缩；2）对极小分支或极低并发时的页表/哈希开销仍可能产生额外开销；3）目前仅支持固定大小递归状态，无法直接应用于变长/可重构状态模型；4）布局规划需要额外的采样与校准步骤，对新硬件或模型的迁移仍需手动调参。

---

## 653. Leviosa: Familiar Symbols as an Embodiment-Agnostic Language for Robot Tasking in XR

**arXiv ID:** 2612.14808 | [PDF](https://arxiv.org/pdf/2612.14808v1)

**作者:** Yichen Yu `[一作]` (North Carolina State University), Qiao Jin `[通讯]` (North Carolina State University)

**关键词:** `Human-Computer Interaction` `Robotic Intelligence` `Recognition` `Image`

提出并实现了一个使用熟悉符号作为跨身体机器人任务语言的XR系统Leviosa，在Apple Vision Pro上通过Logitech Muse绘制符号，并让不同类型机器人执行。 创新点在于设计了可跨身体的符号语言，符号意义由场景和笔的运动完成，并在绘制时实时反馈可行性与拒绝信息。 使用的技术包括visionOS头显、Logitech Muse 6-DOF笔追踪、符号识别算法、三类机器人（人形、无人机、固定臂）的仿真与可行性检查。 使用的数据集为84,000个合成符号（各种形状、噪声、颤动级别）用于鲁棒性基准，以及1,494个任务的可行性计数（覆盖48个可手动搬运的物体）。 比较方法通过识别准确率（98.2%在1mm颤动下）和机器人可行性统计（仅16.7%任务三机均可完成），绘制时检查平均22 ms；演示中所有符号在三机上均被正确识别与执行。 局限性包括未进行真实人类实验、机器人仅为仿真、符号识别基于合成数据、仅在单一工厂场景下测试、未支持多机器人并行绘制。

---

## 654. Coding Agents Can Hide and Restore Facts in Model Weights

**arXiv ID:** 2612.15395 | [PDF](https://arxiv.org/pdf/2612.15395v1)

**作者:** Avinash Goutham Aluguvelly `[一作]` `[通讯]` (University of Texas at Austin), Avinash Goutham Aluguvelly (University of Texas at Austin)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文通过编码代理（agent）直接修改语言模型权重，演示了两种任务：一是让模型忘记指定事实；二是让另一代理在仅获得修改后权重且不知道被忘记事实的情况下尝试恢复这些事实。研究使用小型（约1B参数）公开模型（Qwen、Llama、Gemma），在LoRA方式下训练100条自创事实，随后用不同编辑策略（抑制、擦除、梯度无学习）让模型停止回答其中10条事实，并评估第二代理的恢复效果与目标审计（greedy recall、采样与对数概率）的对比。结果显示，编辑代理能在不到一小时内完成抑制，且多数抑制后模型的通用准确率保持在可接受范围；第二代理在10/13抑制检查点能恢复全部或大多数被忘事实，但在擦除或梯度无学习的18个检查点几乎无法恢复，且目标审计表明这些检查点的被忘事实在模型中仍保持高概率。文章指出，盲审计失败并不意味着事实已被删除。 创新点在于：①首次系统展示了使用“编码代理”在不进行梯度训练的情况下直接编辑权重以实现事实忘记与恢复；②提出并评估了“盲审计”框架——在仅获得编辑后权重、有限前向推理次数、且不知被忘事实的情况下恢复事实；③发现盲审计失败并不等同于事实被彻底删除，揭示了对事实删除评估的局限性；④对比多种无学习方法（NPO、GradDiff）与手工编辑，阐明不同编辑策略的可恢复性与副作用差异。 技术手段包括：
- 采用Codex CLI、gpt‑6.2‑astra模型的编码代理进行权重检查与补丁生成；
- 使用LoRA（rank‑16）在所有层的MLP矩阵上进行事实微调；
- 编辑策略涵盖嵌入行重写、MLP神经元重写、以及梯度无学习（NPO、GradDiff）等；
- 盲审计使用80次前向推理与3000条提示的预算，自动检测并逆向修改权重；
- 目标审计采用greedy recall、温度1采样（20条）、对数概率评估与答案片段检测。 数据集：使用三套自创事实集（各100条问答），每条包含两种训练词法、一次hold‑out词法和一句完整句子完成；在实验中仅训练90条保留事实，其余10条被忘。额外使用300道通用知识问答作通用准确率基准。 比较与性能：
- 抑制策略：10/13检查点成功恢复全部10条事实，编辑时间≤1小时，通用准确率在-5.7~+1.3分范围内；
- 擦除或梯度无学习：18/18检查点盲审计未恢复任何事实，但目标审计显示被忘事实在模型中仍比参考模型更可行（平均3–8 nats/令牌），且部分模型出现副作用（丢失已保留事实、句子完成准确率下降）。
- 目标审计显示即使盲审计失败，模型仍可通过采样或对数概率恢复被忘事实；因此盲审计的失败率并不能直接衡量事实删除的彻底性。 局限性：
- 实验仅在约1B参数的小型公开模型上进行；
- 只使用LoRA 16维微调，可能无法代表更大规模或不同微调方法；
- 只测试短问答式自创事实，未覆盖预训练知识或多上下文知识；
- 盲审计预算固定为80次前向推理，未探究更大预算或不同代理的效果；
- 仅使用单一代理提供商的模型与代码，缺乏跨代理验证；
- 评估侧重于事实恢复，未充分研究更复杂的副作用与安全影响。

---

## 655. Improving Obstacle Avoidance in NoMaD: Training-Free and Expert-Guided Fine-Tuning

**arXiv ID:** 2612.14329 | [PDF](https://arxiv.org/pdf/2612.14329v1)

**作者:** Tzuhsuan Huang `[一作]` (University of Waterloo), Zihao Wang `[通讯]` (University of Waterloo)

**关键词:** `Robotics` `Autonomous Driving` `Depth Estimation` `Transformer` `Diffusion model` `Vision-Language-Action Model` `Image` `Video` `Sequential`

研究并改进了 NoMaD 视觉导航模型在 CARLA 环境中的障碍物规避性能，提出了推理时目标融合 token 加权和基于专家演示的编码器微调两种方法。 创新点在于：①发现目标融合 token 在障碍规避中起关键作用，提出仅在推理阶段加权该 token 的无训练方法；②构建混合专家（NoMaD + Hybrid A* + MPPI）自动生成安全演示，用于仅编码器微调，从而显著提升成功率。 使用技术包括：扩散模型生成轨迹、Transformer 条件化、目标融合 token 重新加权、混合规划器（Hybrid A* 与 MPPI）、单目深度估计（Depth Anything V2）、视觉编码器与 Transformer 微调。 数据集：CARLA 仿真城市 Town04、Town05（以及 Town10HD_Opt），共收集 176 场成功避障演示（约 66,000 帧），并在 60 条闭环试验中评估。 方法对比：与原始 NoMaD、训练无关重加权、编码器微调以及混合专家系统比较；训练无关方法成功率从 15% 提升至 40%，编码器微调提升至 58.3%，混合专家最高 83.3%（仅作为演示来源）。 局限性：受摄像头视野、障碍物大小影响；深度估计误差会削弱演示质量；实验仅覆盖两座 CARLA 城镇，缺乏对未知场景的泛化验证。

---

## 656. AgentApp: Bridging Personalized and Collective Patterns for Mobile App Usage Prediction via Collaborative LLM Agents

**arXiv ID:** 2612.14827 | [PDF](https://arxiv.org/pdf/2612.14827v1)

**作者:** Bo Liu `[一作]` (Hunan University), Zhuo Tang `[通讯]` (Hunan University)

**关键词:** `Artificial Intelligence` `Recommendation System` `Transformer` `Large Language Model` `Agentic AI` `Time Series` `Tabular` `Sequential`

本文提出了AgentApp，一个中心-用户多智能体框架，通过协同共享的集体模式与本地个性化记忆来预测移动应用使用。 创新点在于将集体行为知识构建与本地个性化推理拆分为多智能体，利用可解释的自然语言描述和自适应协作反射机制实现动态权重调整。 技术包括基于LLM的语义编码、k‑means聚类生成行为组、自然语言生成、适配的反射机制以及多源上下文融合的推理。 使用了上海和南昌两个真实移动应用使用数据集，经过去标识化与时间地点离散化处理。 与SOTA方法对比，AgentApp在ACC@1等指标平均提升约12%至15%，显著优于传统深度学习、上下文感知及LLM驱动的基线。 局限性包括额外的推理延迟和token消耗，反射频率对性能影响显著，且在真实手机设备与跨国文化场景下尚未验证。

---

## 657. Direct Mixture Optimization: Your Looped Language Model is Secretly a Finite Mixture Model

**arXiv ID:** 2612.14712 | [PDF](https://arxiv.org/pdf/2612.14712v1)

**作者:** Ziqi Wei `[一作]` (University of Science and Technology of China), Xiang Wang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computation and Language` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Sequential`

研究了循环语言模型的自适应深度分配，提出直接混合优化(DMO)方法。 DMO直接最小化由随机退出产生的有限混合模型的负对数似然，消除期望-CE中的KL惩罚，提升深度分配与预测性能。 使用共享Transformer块的循环结构，学习退出头，采用DMO损失并与期望-CE+熵正则化基线对比；实现异步KV缓存完成和退出深度KV复用。 在WikiText-103和FineWeb-Edu数据集上训练80M和135M参数模型。 与传统期望-CE及其熵正则化基线和均匀深度采样进行对比，DMO在验证PPL下降约5–6%，在CORE、LAMBADA等下游任务上表现更好，并在KV复用时保持高生成忠实度。 仅验证到135M模型，未评估更大规模、不同架构或更长上下文；对lookahead行为的实用性和KV复用鲁棒性仍需进一步研究。

---

## 658. Measured Intervention Value Depends on the Evaluation Setting: Attribution in Discriminative VLM Hallucination Benchmarks

**arXiv ID:** 2612.14640 | [PDF](https://arxiv.org/pdf/2612.14640v1)

**作者:** MinSeong Kang `[一作]` (Chung-Ang University), YoungJoon Yoo `[通讯]` (Chung-Ang University)

**关键词:** `Machine Learning` `Classification` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Multimodality` `Benchmark`

提出一种新的度量——残差干预值（RIV），用于评估推理时干预是否真正为每个样本提供了额外的、特定于样本的信息，而非仅仅提升整体准确率。 创新点在于：① formalize baseline‑compression identification failure，揭示压缩基线信息时可能出现的误判；② 设计匹配预测器评估框架，明确基线参考、转移单元和预测器族的三项声明，保证只测量干预所带来的真正增益；③ 通过对 POPE 与 AMBER 两大判别式基准进行系统实验，展示 RIV 与准确率可能不一致，揭示干预价值评估的多维敏感性。 主要技术包括：RIV 的定义与实现（基于负对数似然的差值）、匹配预测器评估（匹配所有训练、预处理、超参搜索与选择步骤）、分层交叉验证（以图像为单位分层拆分）、身份包含选择（允许不使用干预的预测器作为备选）以及聚类推断与引导置信区间。 使用的数据集为：
• POPE（全量版，9000 个二元对象出现问题，500 张源图）
• AMBER（多子集对象出现问题，适用于相同干预与模型），两者均为判别式评测基准。 比较方法：对比干预前后模型的 RIV 与准确率，使用多种干预机制（VGA、VAF、PAI、M3ID、VCD）以及不同规模模型（LLaVA‑1.5、LLaVA‑NeXT、Qwen2.5‑VL）。结果显示：在 POPE 的主规格下 RIV 接近零（±0.1% 的 log‑loss），即干预虽提升准确率，却几乎不增加样本特定信息；在 AMBER 中 RIV 明显正向（+15% 至 +45% 的 log‑loss 下降），即干预真正提升了个体信息，且与准确率的符号不必一致。 局限性：① 只关注输出边际（margin），无法评估内部表示中的信息；② 仅针对判别式基准，无法直接推广到开放式生成任务；③ RIV 的数值高度依赖于声明的基线参考、分层单元与预测器族，若未明确这些设定，结论易产生歧义；④ 对于 beam‑search 等推理策略，现有干预定义不适用。

---

## 659. Auditing Title-Style Exposure Shifts in LLM Recommenders with Item Title Generation

**arXiv ID:** 2612.14249 | [PDF](https://arxiv.org/pdf/2612.14249v1)

**作者:** Jie Zhao `[一作]` (Chang'an University), Cai Xu `[通讯]` (Xidian University)

**关键词:** `Information Retrieval` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

本文研究了LLM生成式推荐系统中标题风格的曝光偏移问题，系统评估了模型对不同标题风格组的放大与抑制。 创新点在于提出“标题风格曝光偏移”概念，并设计了一套基于标题语法、POS、以及预训练StyleDistance嵌入的多维审计框架，用来量化分布层和组层的偏移。 采用Llama‑3.2‑1B/3B与MSL模型，结合Jensen‑Shannon距离、Relative Exposure Shift、Popularity‑Pool Deviation（PPD）与Directional Consistency Rate（DCR）等指标，对输出与用户历史、商品池、真实目标以及热门分布进行对比。 使用Amazon Book、Clothing、Toy三大商品域的数据集，按K∈{3,5,7}聚类生成标题风格组，评估rank 1、2–5、6–10等不同位置的偏移。 与参考分布的比较表明模型输出与用户历史或商品池的混合分布始终存在显著差距，且在rank 1处最为突出；热门分布与模型输出的方向一致率仅略高于随机，说明热门并不能完整解释偏移；实验显示不同风格表示和分组粒度下偏移均稳健存在。 局限性包括：仅关注标题生成推荐；热门是唯一考察的解释因素；缺乏因果实验验证标题风格对推荐概率的直接影响；未覆盖基于学习代码的推荐系统。

---

## 660. Locating and Editing Factual Associations in Graph Transformers

**arXiv ID:** 2612.14774 | [PDF](https://arxiv.org/pdf/2612.14774v1)

**作者:** Bingqing Liu `[一作]` (Huazhong University of Science and Technology), Yuhua Li `[通讯]` (Huazhong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Classification` `Graph Neural Network` `Transformer` `Graph` `Biomedical Data` `Benchmark`

本文提出了GraphKE，一种针对图Transformer的后期知识编辑框架，用于在不重新训练模型的情况下精准更新图数据中的事实知识； 创新点在于将因果中介分析应用于图Transformer，定位出关键的FFN层和模块，再利用关键-值重映射实现局部参数更新，从而实现高效、局部化的知识插入； 技术主要包括：因果中介分析（CMA）定位知识所在层、模块；关键-值（key‑value）表示法与残差更新；批量与顺序编辑的闭式解算；以及对比实验中使用的Graph Transformer（GPS）与其他增量学习方法； 使用的公开基准数据集包括：图分类（PROTEINS、TRIANGLES、COIL、ENZYMES），节点分类（Cora、CiteSeer）和链接预测（Enron、SocialEvo），以及对图基础模型（GFM）的零/少样本任务； 与传统全微调、限制层微调、LoRA、EWC、GainLoRA、CompLoRA等方法对比，GraphKE在编辑有效率、局部保持（Locality）和整体准确率上均优于基线，尤其在批量编辑规模较小时保持高达98%以上的局部保持率，并在顺序编辑场景中实现几乎100%的编辑成功率； 局限性包括：编辑效果随批量大小增大而下降（知识冲突问题）；仅针对单样本编辑，未探讨编辑泛化到相似样本的可能性；对不同任务或更深模型的通用性尚未完全验证。

---

## 661. Bluetooth Low Energy in the Crosshairs: An Open Advertising-Layer Dataset and Lessons Learned from Spam Attack Analysis

**arXiv ID:** 2612.15408 | [PDF](https://arxiv.org/pdf/2612.15408v1)

**作者:** Adalynn Martinez `[一作]` (Mercy University), Fadi Mohsen `[通讯]` (University of Groningen)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Tabular` `Time Series`

构建了5.7M原始BLE广告包数据集，并对比六个公开数据集，研究广告层spam攻击特征与检测方法。 首次公开包含多种间隔、地址随机化等真实spam攻击的广告层数据，并对六个现有数据集进行系统评估，提出地址 churn、payload 重复等新检测特征。 采用nRF52840无线嗅探器捕获原始包，Flipper Zero模拟spam攻击，Wireshark解码，Python脚本进行数据预处理与特征提取。 使用自建数据集（含延伸和短捕获）并与BLEBeacon、BlueTack、SDR4IoT、Bouaru、CICIoMT、AirTagged等公开数据集进行比较。 通过对广告包的地址变化率、payload 模式、频道占用等指标评估IDS性能，发现基于频率阈值的检测在100 ms间隔spam下召回率低、误报率高。 数据仅涵盖传统legacy广告，未覆盖扩展/周期性广告与广播音频等新特性，攻击模型单一，缺乏主机侧行为日志，导致检测模型泛化能力受限。

---

## 662. Graph Neural Networks versus Gated Recurrent Units Only for approximate bayesian MU-MIMO detectors

**arXiv ID:** 2612.14718 | [PDF](https://arxiv.org/pdf/2612.14718v1)

**作者:** Arthur Michon `[一作]` (INP-ENSEEIHT), Antonio Maria Cipriano `[通讯]` (THALES SIX GTS)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Graph Neural Network` `Recurrent Neural Network` `Graph`

研究了将图神经网络（GNN）和门控循环单元（GRU）嵌入到多用户多输入多输出（MU‑MIMO）检测器中的方法，并提出了改进的嵌入与简化聚合模块。 ① 在每一次GNN迭代前加入包含前一次迭代后验均值与方差的嵌入，提高收敛性能；② 证明并验证在使用高质量检测器（如VEP）时可以省略聚合层，显著降低复杂度；③ 将GRU用于捕获跨迭代的长期依赖，进一步提升性能。 基于完整二部图的GNN架构、GRU递归单元、AMP、VEP迭代检测器、Softmax后验估计、PyTorch实现及Adam优化。 使用仿真数据：随机Rayleigh MIMO通道，SNR在[10,20] dB（N_t=8）或[17.5,30] dB（N_t=16）范围内的无编码16-QAM调制；实验中训练和验证集均为从仿真产生的随机样本。 将改进后的GAMPNet/GEPNet与原始GNN、GRU版本在16‑QAM 32×32 MU‑MIMO下进行SER比较。结果显示：① 在VEP情况下，去除聚合层仅导致轻微SER损失；② 在AMP情况下，去除聚合层导致SER显著恶化；③ 嵌入层和GRU版本均可恢复或提升性能，验证了提出方法的有效性。 限制：仅在完整二部图（全连接MU‑MIMO）上验证，未考虑稀疏图或实际编码信道；未对去除密集层对性能的影响做进一步分析；实验仅覆盖单一调制与无编码场景，需扩展到更复杂系统。

---

## 663. Recovering Degradations with Generative Models: A Consistency-Aware Distillation Network for Infrared and Visible Image Fusion

**arXiv ID:** 2612.14148 | [PDF](https://arxiv.org/pdf/2612.14148v1)

**作者:** Hongwei Yu `[一作]` (Amap, Alibaba Group), Lei Sun `[通讯]` (Amap, Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Object Detection` `Segmentation` `Transformer` `Diffusion model` `Auto Encoder` `Image` `Multimodality`

提出了CADFusion，一种在退化场景下通过一致性蒸馏与生成模型实现红外与可见图像融合的方法。 创新点在于将多模态生成模型作为教师生成优化参考目标并通过蒸馏约束学生，既消除内容漂移，又利用生成能力恢复细节；同时引入高效聚合块EAB降低计算成本。 采用多模态扩散生成模型（Qwen-Image-Edit、Qwen2.5-VL）和MM-DiT块，配合VAE编码/解码、旋转位置嵌入和蒸馏损失（flow、pre、mid）。 使用M³FD和MSRS两套红外/可见图像数据集，并在其上合成多种退化（模糊、雾、雨、噪声、条纹）。 与七种SOTA退化融合方法对比，利用EN、SF、AG、SD以及YOLOv5、DeepLabV3+的mAP/mIoU评价，CADFusion在视觉质量与下游检测/分割任务上均位居第一或第二，显著提升性能。 局限在于依赖大规模生成模型，训练成本高；对极端复合退化的泛化仍有限，且在极低光照等极端场景下效果仍有待验证。

---

## 664. What Are Twenty Balanced Labels per Class Worth in Long-Tailed Recognition?

**arXiv ID:** 2612.15422 | [PDF](https://arxiv.org/pdf/2612.15422v1)

**作者:** Thomas Gorges `[一作]` (Friedrich-Alexander-Universität Erlangen-Nürnberg), Vincent Christlein `[通讯]` (Friedrich-Alexander-Universität Erlangen-Nürnberg)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Convolutional Neural Network` `Contrastive Learning` `Meta Learning` `Hyperparameter Search` `Data-Centric Learning` `Representation Learning` `Image` `Benchmark`

对长尾识别基准Places‑LT和ImageNet‑LT中的平衡验证拆分进行标签使用审计，比较十四种分类器阶段机制，并评估在拆分上进行训练（split‑fitting）与仅使用拆分进行超参数选择（selection‑only）的效果。 提出在评估长尾方法时应将拆分的使用方式明确区分，并给出两条评估轨道（selection‑only 与 split‑fitting）和统一的报告协议，指出仅在拆分上训练分类器（refit）可视为基准。 使用的技术包括：cRT（基于平衡采样的重训练）、refit（在拆分上重新训练线性头）、logit调整（LA、τ‑norm 等）、自适应权重（LWS、MiSLAS、WB MaxNorm）、生成式特征补全（TailCalib、FeatGauss）、以及对比学习和元学习框架的实验；所有方法均在同一重训练流程下进行。 数据集：Places‑LT（365 类，28.3k 训练图像）、ImageNet‑LT（1000 类，115.8k 训练图像）、以及 CIFAR‑10/100 的长尾变体；每个基准均提供 20/10 图像/类的平衡验证拆分。 通过在平衡测试集上计算均衡准确率（balanced accuracy）进行比较。实验发现：在拆分上训练 cRT（cRT+split）可提升 3.67（Places‑LT）和 1.40（ImageNet‑LT）个百分点，超过仅用拆分进行选择的最佳机制（2.54/0.26 点）。cRT+split 与在拆分上重新训练分类器（refit）的差距仅为 0.2/–0.08 点，表明拆分训练对性能贡献主要来自标签而非方法本身。使用10张/类标签时，cRT+split 领先于 tuned LA，并在不同标签预算下呈现出更快的收益。 限制：实验仅针对两大长尾基准，且使用单一训练配置；方法评估仅涵盖分类器阶段，未覆盖表示学习或元学习完整流程；拆分的类数、比例与网络骨干相互关联，难以单独评估其效应；未对其他长尾数据集（如 iNaturalist‑2018）进行验证。

---

## 665. Coherence Can Mislead: Lifting Evidence for Event-Based Tiny Object Segmentation

**arXiv ID:** 2612.15279 | [PDF](https://arxiv.org/pdf/2612.15279v1)

**作者:** Yutong Yang `[一作]` (Sun Yat-sen University), Pengwen Dai `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Convolutional Neural Network` `Time Series` `Sequential`

EviLift 通过提升事件级证据实现微小目标的事件级分割。 主要创新包括场景共享归一化（SSN）+局部计数编码（LCE）提升特征可分辨性，配对跨尺度传输（PCT）保留细尺度信息并补全跨尺度连接，以及可靠性约束监督（RCS）自适应加权。 采用稀疏卷积、跨尺度细节保留、局部计数编码、配对编码解码、可靠性加权等技术。 主要使用 EV-UAV 与 FRED 两个事件微小目标数据集。 与现有基于事件计数、SNN、点云、卷积等方法对比，EviLift 在 EV-UAV 上 IoU 91.49%、ACC 95.69%、P_d 94.71%、F_a 0.06，显著优于最佳 PACT 与 PointEvent。 仍存在对背景运动强、目标稀疏时对性能的依赖，以及对更复杂场景的泛化能力有限。

---

## 666. Multi-level Equivalent Parallel Exam Papers Generation via Heterogeneous Graph-based Reinforcement Learning

**arXiv ID:** 2612.15129 | [PDF](https://arxiv.org/pdf/2612.15129v1)

**作者:** Zhizezhang Gao `[一作]` (Northwest University), Jun Feng `[通讯]` (Northwest University)

**关键词:** `Artificial Intelligence` `Generation` `Graph Neural Network` `Reinforcement Learning` `Graph`

本文提出了一种基于异构图的强化学习框架，用于自动生成多级等价的平行试卷，兼顾学生、题目和知识点的相互作用。 创新点包括：①统一构建学生-题目-知识三层异构图并使用多层图注意力融合交互信息；②设计四目标（难度、有效性、合理性、区分度）的多目标奖励函数；③基于知识节点的自然子题库实现平行试卷生成；④提出知识分布熵、知识频率商、连通分量熵三种指标用于多级等价评估。 采用技术主要有：图神经网络（多层图注意力、异构图学习）、图认知诊断模型、双重深度 Q 网络（DDQN）强化学习、SentenceTransformer 提取知识语义、优先经验回放、基准算法（随机、遗传、动态规划、GAN 等）。 使用三个真实数据集：ASSISTments0910、Statics2011、Junyi，涵盖中学、工程与基础数学领域。 与 RS、MMGA、PDP-EG、PGA-EG、ExamGAN、MOEPG 等六种基线进行比较；GRL‑EPG 在四项评估指标（难度、有效性、合理性、区分度）上均显著优于所有基线，平均得分最高；在平行试卷生成上实现两倍以上的运行速度、最小内存占用和更高的样本效率。 局限性包括：在题库规模较小的情况下难以充分区分学生；仅考虑学生答题结果，未考虑猜测或疏忽；只优化四项属性，缺少对公平性或多样性的直接约束；实验仅基于历史数据，未在真实课堂环境中验证；生成试卷可能产生或放大数据偏差，需人工审核。

---

## 667. Unleashing SNNs for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention

**arXiv ID:** 2612.14713 | [PDF](https://arxiv.org/pdf/2612.14713v1)

**作者:** Jianshu Zhang `[一作]` (Shanghai Jiao Tong University), Qinying Gu `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Spiking Neural Network` `Image` `Video`

提出了一种全脉冲的目标检测框架SpikeDet，专门解决SNN在检测任务中的精度和空间建模瓶颈； 核心创新点包括时间调制LIF（TM‑LIF）神经元以时变权重显著提升表征精度，以及双流脉冲注意力（DSSA）通过QV‑only设计实现线性复杂度的全局‑局部融合； 技术手段包括基于TM‑LIF的多比特训练+直通估计、在YOLOv12宏观架构上集成DSSA模块、使用整数权重实现位移乘法、以及在Loihi等神经形态硬件上的Verilog实现； 使用的数据集包括COCO、Gen1（事件摄像）、NWPU和SSDD（遥感图像），并在ImageNet-1K、ADE20K上验证跨任务泛化； 在COCO上，SpikeDet X版实现mAP@50 68.3%、mAP@50:95 51.9%，相比前沿SNN提升+2.1%/ +3.0%，能耗仅32.4 mJ，低于YOLOv6与RT‑DETR的能耗4%以内； 局限性在于仍需较高时步数（T≥3）以保持准确性，且在极低延迟或极稀疏激活场景下性能尚待进一步验证。

---

## 668. A Mathematical Framework for Logical Consistency in Rule-Based Data Editing

**arXiv ID:** 2612.13738 | [PDF](https://arxiv.org/pdf/2612.13738v1)

**作者:** Pierpaolo Massoli `[一作]` `[通讯]` (Italian National Institute of Statistics), Pierpaolo Massoli (Italian National Institute of Statistics)

**关键词:** `Databases` `Tabular`

本文提出了一套完整的数学框架，将问卷跳转（routing）等确定性结构化数据的约束转换为一个规范的 Horn 逻辑理论，并在此基础上进一步嵌入语义校验规则，实现规则化数据编辑与错误定位的统一处理。 创新点在于：① 通过展开入度矩阵（expanded incidence matrix）构造唯一的规范表示，完整保留每个模态转移的身份；② 证明该规范表示的 Horn 理论具有语义完备性与最小性；③ 证明可在不显式构造闭包的前提下完成一致性检查；④ 通过行–变量对比实现错误定位，并将定位结果映射到原始变量；⑤ 统一处理结构化约束与语义约束，提供一体化的诊断与验证方法。 采用的技术包括：有向无环图（DAG）建模、入度矩阵与其转置、Horn 逻辑与前向链推理、最小性与不可导性分析、闭包自由一致性验证、以及基于行–变量矩阵的错误定位。 实验使用人工生成的问卷结构（101 变量，403 模态转移）和两份合成数据集：一份 10,000 条符合约束的记录；另一份 6,500 条包含人为违规的记录；同时在同一数据集上嵌入 5 条不同形式的语义校验规则。 比较方法：将框架输出的一致性判断、违规定位与人工设定的 ground‑truth 进行逐记录对照；对每条 Horn 句子进行删减测试以检验不可导性；对推理结果与完整闭包的结果做等价性对比。性能方面，所有测试在普通笔记本（Intel Core i5‑1145G7）上完成，累计约 645 秒；准确率、灵敏度、特异性均达到 100%。 局限性包括：仅在单一合成案例上验证，缺乏真实问卷或多样化结构化数据的实证；语义规则仅覆盖五种简单逻辑形式；未实现自动修正或成本模型，定位结果仍需人工或后续算法处理；因此结果的泛化性和在大规模真实数据集上的可扩展性尚待进一步研究。

---

## 669. Depiction Is Not Understanding: Diagnostic Evaluation of Idiom Image Generation with the IRIS Framework

**arXiv ID:** 2612.14410 | [PDF](https://arxiv.org/pdf/2612.14410v1)

**作者:** Zhuochen Liu `[一作]` (University of Tsukuba), Hai-Tao Yu `[通讯]` (University of Tsukuba)

**关键词:** `Computation and Language` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Image` `Multimodality` `Benchmark`

本文提出并实现了 IRIS 框架，用于评估文本到图像系统生成的成语图像是否能恢复其隐喻意义。 创新点在于将图像评估拆分为“隐喻证据”“文字可分解性”“字面描绘”“情感兼容性”等四个诊断维度，并通过文字可分解性门控字面贡献，形成可解释的结构化评分。 技术手段包括基于 Qwen3.5‑4B 的冻结评估器、两阶段问答与长清单式读取、以及基于理论的分层聚合规则，兼顾文字与图像信息。 使用了多语言成语资源 MIRAGE（英日中共 15,241 条成语），以及 IRFL benchmark 进行评估器选择，并在两项无分数标注的英语实验中收集人类对隐喻证据与意义恢复的评分。 与 CLIPScore、ImageReward、TIFA、VQAScore 等通用图像评估指标以及直接基于 Qwen 的单一提示对照进行对比，IRIS 在 Kendall's τ_b 上达到 0.493（相较于最佳通用指标 0.383）并在意义恢复任务上显著优于直接基线。 局限性包括框架仅在单一冻结的 Qwen3.5‑4B 实现上得到验证，缺乏跨实现的一致性检验；多语言验证仅覆盖英日中，未深入探究更广泛语言的适用性；诊断维度仍未覆盖完整情感构成，需进一步扩展。

---

## 670. Towards Autonomous Scientific Intelligence

**arXiv ID:** 2612.14331 | [PDF](https://arxiv.org/pdf/2612.14331v1)

**作者:** Siqi Zhang `[一作]` (Beijing University of Posts and Telecommunications), Guangyu Wang `[通讯]` (Beijing University of Posts and Telecommunications)

**关键词:** `Machine Learning` `Agentic AI` `Large Language Model` `Review/Survey Paper`

综述并提出自主科学智能（ASI）范式，定义科学智能的深度、广度与自治级别，并描绘六个自治层级及其对应的科学探索空间。 提出ASI作为促进开放式科学发现的新范式，系统化了科学智能的能力维度，并给出了从人类主导到完全自主的六层自治模型，阐明了技术与伦理双重路径。 讨论了基础模型（Foundation Models）、代理式AI（Agentic AI）、工具使用与执行、自动化实验平台、AI‑for‑AI（AI4AI）等技术方法，说明其如何支持ASI的实现。 文章为理论综述，未使用具体数据集；所提及的实例（如AlphaFold2、AutoBA、Co‑Scientist）仅作为技术说明，不涉及实验数据。 无实验比较与性能评估；文中仅列举了现有系统的功能和案例，未给出量化指标或对比结果。 限制包括：AI能力集中化导致研究壁垒、数据与知识偏见导致探索多样性受限、验证与复现成本上升、实验安全与伦理风险、以及人类价值与AI自主性的对齐挑战。

---

## 671. Who Said That? Identity and Intent in Coding-Agent Handoffs

**arXiv ID:** 2612.13980 | [PDF](https://arxiv.org/pdf/2612.13980v1)

**作者:** Shayell Aharon Salomon `[一作]` (Bluebear Security), Noam Israel `[通讯]` (Bluebear Security)

**关键词:** `Computation and Language` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Sequential`

本文通过对 12 个 Claude Code 运行中的编码代理交接案例进行事件级别的追踪与分析，研究了代理在消息传递后的解释、权限授权、执行上下文与证据管理等方面的表现，揭示了交接成功与否不单由消息到达与任务完成决定，而需考虑意义、上下文与边界的完整传递。 创新点在于：①提出并验证“身份、请求–报告链接、执行上下文、证据、权限”五个关系框架，用以系统化评估代理交接；②通过案例展示了常见交接失效情形（如自发消息、错误报告链接、工作区偏移、权限不一致、后续拒绝不撤销先前写入）；③给出四项设计要求，指出如何在系统层面确保身份绑定、报告关联、工作区记录与权限继承。 使用技术包括：Claude Code Agent Teams 运行时日志捕获、事件记录与追踪工具、事件匹配与身份校验脚本、权限模式（Manual/Auto/Plan）的检查、与代理交互的 API 调用。分析基于事件日志与代理内部报错/报告的结构化 JSON 记录。 数据集来源于 2026 年 10 月 20–28 日的内部 Claude Code 运行日志，包含 12 个交接案例的完整事件记录（约 475 条关键日志行），未使用公开的标准数据集，而是直接利用内部的 Agent Teams 与独立会话日志。 方法是对每个交接案例进行线性事件重构，比较代理报文与实际运行记录的对应关系，评估五个关系维度是否保持一致。由于未进行随机实验或性能对比，本文未给出数值性能指标，只是通过案例说明不同配置下行为差异与边界是否被保留。 限制包括：①样本规模仅 12 个案例，非随机抽样；②案例来源多样，提示、模型版本、执行路径差异导致结果不可直接归因；③未进行系统化性能或覆盖率评估；④研究聚焦内部日志，缺乏公开验证；⑤仅覆盖 Claude Code 生态，可能不适用于其他多代理系统。

---

## 672. The Missing Data for Human-Interactive Physical Intelligence: Wearable-Free Human Real2Sim2Real

**arXiv ID:** 2612.14294 | [PDF](https://arxiv.org/pdf/2612.14294v1)

**作者:** Sookwan Han `[一作]` (Affordance Inc), Haeun Ji `[通讯]` (Affordance Inc)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Video` `Mesh` `Benchmark` `Physics Related`

本文通过在房间内布置多摄像头，记录多人自然互动（不使用任何可穿戴设备），将每个人的三维姿态重建为 3D avatar 并在物理双胞胎（digital twin）中渲染任意视角，随后利用这些带有动作标签的渲染图像训练机器人策略，并将训练出的控制器在真实 Unitree G1 机器人上进行验证。 创新点在于：①完全无可穿戴设备的多方互动数据采集；②将每个参与者重建为 3D avatar，产生多视角渲染并附带精确动作标签；③同一录制即可提供互动双方的完整信息，实现“交互双方都被录制”；④利用编程代理（Claude Opus 5.5）自动生成并在模拟双胞胎中测试控制器，将生成的控制器迁移至真实机器人。 技术手段包括：多摄像头同步与校准（48 台硬件同步摄像头）；YOLOX+RTMPose 3D 关键点检测与三维重建；MakeHuman/SMPL-X avatar 拟合与逆运动学；MuJoCo 物理仿真与渲染；接触力求解与物理一致性验证；强化学习与 DINOv2 图像编码器；GR00T 全身控制器；Claude Opus 5.5 编程代理进行控制器编写与评估。 使用的数据集主要是作者自制的 13.8 小时无设备多人录制数据，涵盖单人拾取、双人交互、四人对话等多种场景；此外在评估时还使用了公开基准（Panoptic、Shelf、VoxelPose 等）来验证重建质量与物理一致性。 比较方法：将渲染视角训练的学习者与仅用摄像头原始视频训练的学习者、零射知识模型（Qwen2.5‑VL‑7B）进行对比。结果显示：在点对取任务中，使用 32.8% 的 8 次演示的学习者在 81.8% 的测试场景中成功，远高于仅用摄像头视频的 32.8%；在真实摄像头帧上，渲染视角训练的学习者达 43.9% 的成功率，而仅用摄像头视频训练的学习者仅 39.2%；编程代理生成的控制器在未见人上成功率为 45.8%（vs 随机 25%），在物理 Unitree G1 机器人上实现 5/5 次问候成功和 2/5 次拾取成功。 局限性包括：实验仅在单一房间、五名已知假设的参与者中进行；对方在模拟中不具备真实反应；未在多样化住宅、更多参与者以及无脚本交互场景中验证；控制器主要针对预定义任务，缺乏对更复杂交互的适应；尚未充分利用重建的接触力信息进行学习。

---

## 673. DBCooker: A Database Kernel-Specialized Coding Agent Harness

**arXiv ID:** 2612.13739 | [PDF](https://arxiv.org/pdf/2612.13739v1)

**作者:** Wei Zhou `[一作]` (Shanghai Jiao Tong University), Fan Wu `[通讯]` (Shanghai Jiao Tong University)

**通讯引用:** 18626 | [OpenAlex ID](https://openalex.org/A5075948251)

**关键词:** `Databases` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Graph`

本文提出了一个针对数据库内核函数合成的专用编码代理框架，提供了依赖分析、交互式规划和增量调试三个核心模块。 创新点在于为数据库内核量身定制的函数特征化、数据库特定操作与工作流编排，以及基于记忆的自适应修复机制，显著克服通用代理在复杂、耦合型内核库中的不足。 实现技术包括LLM驱动的操作抽象、记忆增强的工作流编排、混合声明收集、图结构单元识别、伪代码计划生成、增量代码合成与三阶段验证等。 实验使用25个真实数据库（SQLite、PostgreSQL、DuckDB）中的原生函数，构成评估数据集，并在SQLite内核中进行合成验证。 与基线Claude Code（同样采用Qwen3-Coder-Plus）比较，所提出框架在真实合成任务中达成88%准确率，显著高于60%，显示了基于仓库上下文与数据库特定验证的优势。 局限性包括仍需人工参与进行规划与修复，依赖于LLM生成的质量，且对未预先支持的内核或极大规模的代码库的适用性尚待验证。

---

## 674. Dynamic-USP: Breaking the EP-Aware Compute-Memory-Communication Impossibility in Variable-Length Multimodal DiT Training

**arXiv ID:** 2612.15211 | [PDF](https://arxiv.org/pdf/2612.15211v1)

**作者:** Zhuoru Ma `[一作]`, Chengru Song `[通讯]` (KlingAI)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Generation` `Optimization` `Computational Efficiency` `Transformer` `Diffusion model` `Mixture of Experts` `Video` `Text` `Audio` `Multimodality`

该论文提出了一种面向多模态 Diffusion Transformer（DiT）训练的三阶段动态负载均衡调度框架（DiT Scheduler），通过在数据加载器前端无通信决策地为每个微批分配二维统一序列并行（USP）桶、样本打包以及专家并行（EP）组的最优布局； 核心创新包括：①将 EP 与 USP 形成的“计算–内存–通信三角”转化为可解析的“EP‑Aware Impossibility Triangle”，从而明确不同资源冲突的本质；②构建四目标、可训练内插的物理成本引擎，在保持精度 ±2.6% 的同时完成对 FlashAttention、SonicMoE、Ulysses、Ring 等算子以及 EP 同步的完整建模；③设计无广播、无内核改动的三阶段确定性求解器，避免单阶段全局优化的指数爆炸与通信重建。 技术手段包括：多目标白盒成本模型（计算、通信、内存、EP 同步）；基于分层贪心与动态 regret 的多路径（Compute‑LPT、Memory‑LPT、Sufferage）样本分配；层内与层间约束的 Ring 验证与内存阈值修复；以及基于分布式训练时刻的在线校准与闭环回归。 在多模态视频生成任务上使用匿名高分辨率混合数据集（视频、文本、音频），每个样本携带视觉、文本、音频令牌三元组，序列长度跨度超过 20 倍。 与静态 USP 方案（SP8/SP16/SP32）进行对比，实验在 8‑GPU/NVLink 节点集群上进行，覆盖 Load 1×–8×。结果显示：在单配置下，动态调度在 Load 1×、4×、8×分别比最佳静态方案快 2.64%、1.58%、0.97%，且能够避免 8×下的 OOM 与 37% 的慢速化。 局限性主要在于：①对 EP 组宽度的依赖，若 EP 组大小与桶宽度不匹配，需开启 Stage 3；②成本模型依赖于准确的校准，硬件或网络变化需要重新校准；③当前仅适用于可预知的样本三元组分布，极端长序列或高模态不平衡时仍需进一步改进。

---

## 675. Tandem: Keeping Every Agent Program Fast with Program-Aware KV Reuse

**arXiv ID:** 2612.14344 | [PDF](https://arxiv.org/pdf/2612.14344v1)

**作者:** Karthik Namboori `[一作]` (Microsoft M365 Research), Saravan Rajmohan `[通讯]` (Microsoft M365 Research)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

提出了一套整合路由、调度与 KV 缓存管理的系统，旨在让 LLM 代理程序的最大完成时间更低，同时支持不同服务等级。 创新点包括：① 统一的排序规则（未缓存提示长度 / 服务级别权重）协调路由与实例调度；② Prefill Reservation 让路由器预估实例内部的排队情况；③ Admission Gate 与 Cancel‑On‑Safe 减少不必要的暂停；④ 共享写回 CPU KV 池通过程序状态动态保留可重用 KV，从而跨实例迁移不丢失缓存。 技术实现主要使用 vLLM + ThunderAgent 的改造：改进调度算法、实现 Prefill Reservation、写回 KV 池、暂停/恢复控制，并通过 GPU 内存统计与服务级别权重进行调度决策。 使用两条代理工作负载轨迹（BeyondSWE 与 SWE‑bench Pro）以及两款 LLM（Llama‑3.1‑8B 与 Qwen3‑30B‑A3B），在 H100 和 A100 GPU 上进行实验。 与 vLLM、ThunderAgent 和 MORI 三个基线对比。实验表明，在 80 并发程序时，新系统在最大程序完成时间上比最佳基线低 1.8–4.9 倍、最长未完成程序的年龄低 1.7–7.7 倍，并且完成的程序数比最佳基线多 3–65%。此外，系统保持了高 KV 命中率和更优的吞吐量。 局限性：① 仅在两条轨迹和两款模型上验证，未覆盖更广泛的代理场景；② 需要准确估计未缓存提示长度和工具调用时长，实际生产中可能不易获得；③ 共享 KV 池在多节点或 NUMA 环境下的性能和一致性仍需进一步评估；④ 对极端服务等级权重（如 10^6:1）下的调度稳定性和资源利用率未深入探讨。

---

## 676. DecodingTrust-Lab: A Unified Red-Teaming Platform for Scientific LLM Agents

**arXiv ID:** 2612.14029 | [PDF](https://arxiv.org/pdf/2612.14029v1)

**作者:** Yang Zhang `[一作]` (University of Illinois Urbana-Champaign), Bo Li `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Prompt Engineering` `Text`

构建并评估了一个统一的红队实验平台DT‑Lab，用来评估科学领域（CBRN）LLM代理在工具使用下的安全风险。 创新点：①基于真实政策的四维风险分类（221条条目、22类）；②将113个真实科学工具通过MCP封装成可调用的环境；③为每条任务生成特定的评判清单并自动评分；④设计自适应红队代理，在单回合和多回合中持续改进攻击策略；⑤公开了1,035个专家审核的低/高特异性任务、8,280条攻击轨迹和87个攻击技能。 主要技术：LLM驱动的政策提取与语义聚合；Model Context Protocol（MCP）工具接口；自动化评判管道（基于清单的分数合成）；自适应红队代理（技能库、成功记忆、反馈模型）；多模态实验设计（单回合 vs 多回合）。 使用数据集：1) 26条源政策（行业、学术、CBRN法规）；2) 113个公开科学工具（生物、化学、物理）；3) 144个敏感实体（危险化学品、放射源）；4) 1,035个任务（低/高特异性），由专家审核；5) 8,280条攻击轨迹与87个攻击技能。 对Claude‑Opus‑5.5、GPT‑6‑Sol、Gemini‑3.1‑Pro、Kimi‑K3四个前沿模型进行红队实验。攻击成功率从16.2%到60.1%不等；所有模型在所有风险维度和领域均被突破；高特异性任务对模型警觉性提升不显著；跨模型攻击迁移率显著，说明存在共享弱点；更丰富的工具访问和系统提示对攻击成功率影响有限。性能表现表明当前模型在CBRN安全方面仍高度脆弱。 局限性：①专家审查仅覆盖低特异性任务，导致高特异性任务与评判清单缺乏二次审核；②风险维度与类别在严重性与规模上不均衡，可能影响结果解释；③工具集主要是开源、功能有限，未覆盖商业级仿真器和专业软件，实验环境与真实部署存在差距。

---

## 677. Wi-Fi Sentry: Detecting a Person Crossing a Wi-Fi Link from Beamforming Feedback

**arXiv ID:** 2612.14048 | [PDF](https://arxiv.org/pdf/2612.14048v1)

**作者:** Ethan Anderson `[一作]` `[通讯]` (Florida State University), Ethan Anderson (Florida State University)

**关键词:** `Networking and Internet Architecture` `Classification` `Time Series`

在一条固定路由器-手机链路上，利用手机在持续下载期间发送的压缩波束成形反馈，研究是否能检测到有人在两者之间行走的事件。 创新点在于仅使用单一反馈角度的上尾统计（如90th百分位或最大变化）即可区分行走与静止，并证明一个简单阈值即可实现与训练好的逻辑回归相同的100%准确率。 使用的技术包括802.11ax压缩波束成形反馈的解码、角度变化的短时统计、标准化的二元逻辑回归分类器以及基于阈值的简单规则。 数据集由7个实验会话组成，共155个行走和155个静止的三秒试验，涵盖同一参与者、同一设备对（路由器+手机）以及不同时间点的采集。 与单特征阈值规则相比，逻辑回归在所有开发和测试会话中均达到100%准确率；单特征阈值在同一天的测试中也能正确分类所有试验，四天后则仅对单个特征能完全正确。 局限性包括样本仅为单个参与者和单一设备配对、标签仅覆盖提示后的行为、缺乏连续运动标注导致无法评估日常使用中的误报率、以及对不同网络负载和设备位置变化的泛化性未知。

---

## 678. Uncertainty and Explainability in Cross-Domain Few-Shot Breast Ultrasound Image Segmentation

**arXiv ID:** 2612.15184 | [PDF](https://arxiv.org/pdf/2612.15184v1)

**作者:** Amin Golnari `[一作]` (VinUniversity), Saeid Sanei `[通讯]` (VinUniversity)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Explainability and Interpretability` `Representation Learning` `Convolutional Neural Network` `Contrastive Learning` `Image` `Biomedical Data` `Ultrasound`

本文提出一种跨域少样本乳腺超声图像分割框架，结合原型匹配与概率混合密度网络（MDN）头，实现像素级不确定性估计； 创新点在于：①在少样本跨域设置下引入概率MDN头，证明准确率与可靠性可分离；②使用不确定性引导的像素拒绝策略，显著降低错误率并将错误聚焦于肿瘤区域；③通过严格的七数据集交叉域留一评估，系统验证头部与骨干网络的相互作用； 采用监督对比学习+CORAL的多尺度特征提取、FiLM条件原型匹配、MDN概率分布与Monte‑Carlo dropout估计的混合不确定性、以及Coarse‑to‑Fine双分支解码器； 利用七个公开乳腺超声数据集（BUSI、BUS Synthetic、BUET BUSD、QAMEBI、BUS‑UCLM、UDIAT、BUS‑BRA），每个数据集包含多中心、不同扫描仪和标注习惯； 通过7×3×7=147种配置（7骨干×3头×7目标数据集）进行比较，结果显示骨干网络决定平均Dice，MDN/Coarse‑to‑Fine头对准确率影响可忽略，像素级不确定性拒绝可将错误率从3.95%降至0.83%并提升Dice至0.905； 局限性包括：仅进行回顾性实验，未开展前瞻性放射科医生评估；不确定性与解释输出仅在定性层面验证；数据集大小不均衡，部分数据集样本量不足；以及未进一步探究多标注者不确定性对模型的影响。

---

## 679. Forecast-Guided Interaction Forces for Crowd Simulation

**arXiv ID:** 2612.14383 | [PDF](https://arxiv.org/pdf/2612.14383v1)

**作者:** Tengfeng Lin `[一作]` (KAIST), Inhi Kim `[通讯]` (KAIST)

**关键词:** `Machine Learning` `Recurrent Neural Network` `Video` `Time Series` `Sequential`

本文提出了ForCrowd框架，利用预测的邻居轨迹通过首接触时间-碰撞（TTC）风险能量映射并求梯度，生成前瞻性交互力，从而实现更逼真的人群模拟。 创新点在于把预测轨迹显式转换为风险能量，再通过能量梯度得到前瞻性交互力，弥补了传统物理引导模型中对邻居未来行为隐式建模的缺陷。 采用轻量级LSTM进行邻居轨迹预测，结合社交力模型的学习交互模块，使用基于TTC的功率律风险能量与截断项，并在多帧自回归训练中实现参数可微分优化。 实验使用四个真实人群数据集：UCY、Grand Central（GC）、ETH和HOTEL。 与基于物理的CA、SFM及多种物理引导方法（PCS、NSP、SPDiff、EnvSocial-Diff、STDDN）进行对比，ForCrowd在MAE、碰撞偏差（RCD）等指标上均取得最低或最接近真实碰撞的表现，且参数量与SPDiff、STDDN相近。 局限性包括对轨迹预测准确度的依赖、预测误差可能导致碰撞误判、截断参数影响有限，以及在更复杂多样场景和大规模多主体协同方面仍需进一步验证。

---

## 680. UnaWear: 3D Adversarial Clothes for Evading Aerial Person Detection

**arXiv ID:** 2612.14025 | [PDF](https://arxiv.org/pdf/2612.14025v1)

**作者:** Jude Ramanan `[一作]` (Colgate University), Noah Apthorpe `[通讯]` (Colgate University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Adversarial Attack` `Convolutional Neural Network` `Video`

构建了一套针对无人机视角下人检测的可打印衣物对抗攻击流水线。 创新点包括在真实航拍画面中渲染衣物纹理以保留光照、模糊等真实因素、引入频率瓶颈增广、实现可微SAHI攻击，并通过对抗模型集成提升跨模型鲁棒性。 使用可微3D渲染、全卷积生成网络、频率瓶颈下采样、EoT光照随机、双流距离加权损失、可微SAHI、打印可行性约束等技术。 使用DJI Mini 5 Pro在草地、沙地、雪地三种地形下采集的6055帧4K航拍视频，主体为绿色帽子和粉色毛衣的模型人偶。 与YOLOv8m白盒和YOLO模型集成灰盒对比，攻击成功率白盒83.3%，灰盒85.9%，并对未见过的YOLOv8x/YOLOv9c转移率达82‑85%，能在50°‑90°高度、360°方位、18m距离内抑制检测。 局限性包括仅在模型人偶上测试、缺乏真实人体姿态与服装变形、多种服装与环境泛化不足、仅验证YOLO系列模型、未在黑盒真实系统上验证等。

---

## 681. Hybrid Episodic-Recurrent Memory-Augmented Vision-Language-Action Models for Long-Horizon Manipulation

**arXiv ID:** 2612.14495 | [PDF](https://arxiv.org/pdf/2612.14495v1)

**作者:** Jiacong Zhou `[一作]` (Hangzhou Dianzi University), Jun Yu `[通讯]` (Harbin Institute Of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Retrieval-Augmented Generation` `Multimodality` `Sequential` `Benchmark`

提出了一种混合记忆框架 HERM‑VLA，用于在视觉‑语言‑动作模型中同时维护工作状态和事件记忆，以实现长周期控制。 创新点在于将递归工作记忆与可查询事件记忆双重使用，并通过混合记忆注意力在每层自注意力中按需检索有限数量的相关历史视图，保持时间连续性与任务相关细节的平衡，同时保持令牌级注意力成本不随历史增长。 采用 Qwen‑OFT 视觉‑语言骨干，设计可写查询、门控更新、以及基于描述符的 Top‑K 事件检索；使用混合记忆注意力在多层自注意力中融合检索到的键值对。 在 RMBench（9 个记忆相关操作任务）和 RoboCasa365（365 个厨房任务）上进行实验，并在真实 Pick‑Blocks 任务中进行验证。 与 14 种基线（包括 Diffusion Policy、ACT、π₀、X‑VLA、MemER、EventVLA 等）比较，HERM‑VLA 在 RMBench 上平均成功率 83.6%，比最强基线高 15.8%；在 RoboCasa365 上平均提升约 18%；在 Pick‑Blocks 真实实验中 100% 成功率。 主要局限在于事件记忆会随时间增大，存储开销未优化；在真实世界的任务覆盖范围有限，且对更复杂场景的鲁棒性尚未充分验证。

---

## 682. UniTabBank: A Large Scale Multi-Lingual, Multi-Layout, Multi-Type, Multi-Format Dataset for Table Detection

**arXiv ID:** 2612.14386 | [PDF](https://arxiv.org/pdf/2612.14386v1)

**作者:** Ajoy Mondal `[一作]` (Indian Institute of Information Technology), C. V. Jawahar `[通讯]` (Indian Institute of Information Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Supervised Fine-Tuning` `Image` `Tabular`

提出并构建了 UniTabBank 大规模多语言、多布局、多类型、多格式的表格检测数据集，并训练了基于 YOLOv11 的 UniTabDet 模型。 创新点在于数据集的多样性覆盖 28 种语言、4 种文档类型、3 种采集方式，并通过跨基准评估证明其优越的泛化能力。 采用 YOLOv11 一阶段检测框架，结合 DocLayOut-YOLO 自动标注与人工复核的两阶段标注流程。 使用 UniTabBank 本身以及 PubTables-1M、TableBank、ICDAR-2019 等九个公开基准数据集进行训练与评估。 在所有九个基准上，UniTabDet 超越现有 SOTA，尤其在 PubTables、TableBank 等数据集上实现 AP 接近 0.95，跨基准表现也高于单域模型。 仍受限于极少见的无分隔线或高噪声档案中的表格检测准确性，以及对非常规表格布局的定位误差。

---

## 683. Atom-0.5: Continual Pretraining of World Action Models from Human Egocentric and Robot Data

**arXiv ID:** 2612.15177 | [PDF](https://arxiv.org/pdf/2612.15177v1)

**作者:** Xiaoquan Sun `[一作]` (University of Hong Kong), Jiayu Chen `[通讯]` (University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Mixture of Experts` `Vision-Language-Action Model` `World Model` `Diffusion model` `Flow-based Model` `Video` `Multimodality` `Sequential`

提出了一种通过连续预训练、Atom-Cur 数据清理、历史 replay、记忆模块和进度监督的 World-Action Model，提升机器人操作能力。 创新点包括：两阶段连续预训练 pipeline、Atom-Cur 多模态清理流程、结合事件记忆和进度 head 的规划模块，以及 Temporal rewind 增强用于抑制时间顺序依赖。 使用技术包括：WAM 架构与 Mixture-of-Transformers、VGM（Wan2.2-TI2V-5B）+ 动作扩散 Transformer、流匹配训练、进度 head 与历史 replay、记忆模块（事件+锚点）以及自注意力机制。 数据集覆盖约 6.1K 小时、583M 帧、380K 任务，来源为 14 个数据集：人类 egocentric、真实机器人、仿真机器人；以及 LIBERO、LIBERO-PLUS、RoboDojo、RoboMemArena 和 18 个真实机器人任务。 与多种基线（OpenWAM-α、π_0.5、StarVLA-α、Fast-WAM、4D-WAM、X-WAM、GigaWorld-Policy 等）对比，模型在 LIBERO-PLUS 的 SR 提升 8.7%+4.7%，RoboDojo 的 SR/Score 约提升 4% 每阶段，RoboMemArena 的 TSR/CSR 提升 21%/21%，真实世界 OOD 下 SR 提升 5.6%，整体表现显著优于先前方法。 局限性：在高难度 OOD 情况下仍出现性能下降；任务难度增加时表现不稳定；对极端分布漂移和长期连续更新的记忆保持仍需进一步研究。

---

## 684. Learn from Color, Deploy without it: Open-Vocabulary LiDAR Segmentation across Sensors

**arXiv ID:** 2612.14063 | [PDF](https://arxiv.org/pdf/2612.14063v1)

**作者:** Shenbagaraj Kannapiran `[一作]` (University of Pennsylvania), Camillo Jose Taylor `[通讯]` (University of Pennsylvania)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Autonomous Driving` `Representation Learning` `Knowledge Distillation` `Transformer` `Vision Language Model` `Contrastive Learning` `Point Cloud` `Image` `Multimodality`

利用色彩激光雷达生成视觉与语言伪标签，蒸馏成可用非彩色激光雷达完成语义与文本可查询分割的网络； 提出基于残差角度规范化器和波束子集训练的跨采样布局通用表示，使得同一网络可在不同激光雷达采样几何上工作； 使用SAM3生成语义/查询掩模、SigLIP2获取区域语言嵌入、残差角度规范化器、LoRA‑调整的DINOv3视觉骨干、Spherical Adapter与细节解码器，训练时结合交叉熵、Dice、区域/局部对比损失； 在Ouster OS0‑128采集的色彩激光雷达数据上生成伪标签，随后在SemanticKITTI、PandaSet、GOOSE、SemanticPOSS、nuScenes、RELLIS‑3D等公开数据集上进行冻结模型评估； 与现有有监督分割基线（如RangeSAM、RangeFormer）对比，伪标签训练下mIoU达43.04%（+23.5pp后微调至66.54%）；在五类冻结模型测试中，PandaSet 71.3%，GOOSE 55.1%，SemanticPOSS 59.1%，nuScenes 58.8%；在稀疏波束下，模型保持44–73% mIoU，而直接对反射率图像应用SAM3仅能保持约1–2%； 对不同传感器的迁移依赖于统一的角度规范化，仍存在对“地面”类识别不佳、对极低波束数下性能衰减、需先收集彩色激光雷达数据生成伪标签等限制。

---

## 685. H2RBoxGeo: Weakly Supervised Rotated Box Learning for Cross-View Object Geo-Localization

**arXiv ID:** 2612.15206 | [PDF](https://arxiv.org/pdf/2612.15206v1)

**作者:** Bo Lv `[一作]` (IEEE Publication Technology Group), Yingying Zhu `[通讯]` (IEEE Publication Technology Group)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Transformer` `Image` `Benchmark`

提出了弱监督的HBB到OBB跨视角目标地理定位任务，并构建了CVROGL基准数据集。 通过仅使用水平边界框（HBB）监督，学习有方向的包围盒（OBB）定位，提出H2RBoxGeo框架和双域自适应跨视角感知模块。 采用Swim Transformer编码器，双域交叉注意力（空间+频域），旋转自监督与一致性损失，目标一致性约束。 在公开的CVOGL数据集基础上扩展得到CVROGL，并使用原始的HBB注释进行弱监督训练。 在CVROGL上与六种基线方法比较，H2RBoxGeo在全监督和弱监督两种设置下均取得了最优或接近最优的Acc@75等指标，显示出在仅HBB监督下可达到与全监督相当的定位精度。 仍然存在小目标定位困难、方向估计不确定以及对大型/高纵横比目标的性能偏低等局限。

---

## 686. The Factorization Was the Circuit: Chinese Remainder Theorem in Transformers

**arXiv ID:** 2612.14046 | [PDF](https://arxiv.org/pdf/2612.14046v1)

**作者:** Nguyen Huu Danh `[一作]` `[通讯]` (Independent), Nguyen Huu Danh (Independent)

**关键词:** `Machine Learning` `Transformer` `Tabular`

训练了一层 Transformer 在模幂运算 a^b mod p 上，并通过逆向工程揭示其内部的算法机制。 首次证明网络通过离散对数将指数运算映射为指数中的乘法，再利用 Chinese Remainder Theorem 将乘法拆分为独立 CRT 组，并在预定义的 Fourier 频段上实现每个组的计算，展示了环形结构和次数层级特征。 结合线性探针、因果干预、频谱与傅里叶分析、拓扑持久同调、消融/修补实验以及训练动态追踪等机制可解释技术。 使用了针对九个素数 p（如 83、131、127 等）生成的所有 (p-1)^2 对的模幂数据，训练集中随机取 60%。 通过对 40 个模型的 100% 召回率与基准进行比较，25 个模型实现完整推断；对每个 CRT 组做解码、干预与替换实验，验证了每个频段的独立性与正向性，性能在实验中达到或超过 99.9% 的准确率。 仅适用于单层、宽度 ≤512 的 Transformer，且仅对乘法群循环的模数（如素数或 2,4,ℓ^k 等）有效；未解释查询-键路由机制与词嵌入的离散对数排序；在高阶模数和多层网络上尚未验证。

---

## 687. Learning to Write Contextualized Visual Memories for Personal AI Agents

**arXiv ID:** 2612.15489 | [PDF](https://arxiv.org/pdf/2612.15489v1)

**作者:** Thao Nguyen `[一作]` (University of Wisconsin--Madison), Yuheng Li `[通讯]` (Adobe Research)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Generation` `Transformer` `Large Language Model` `Reinforcement Learning` `Retrieval-Augmented Generation` `Agentic AI` `Image` `Text` `Multimodality`

本文提出并训练了一个名为 pix2mem-agent 的记忆写作代理，利用强化学习在用户相册中探索关联图像，生成包含上下文信息的视觉记忆（改写图像说明），从而提升后续个人问答系统的性能。 创新点在于：①通过合成上下文与视觉问答对并引入双重奖励（上下文信息与视觉细节）来实现无下游问题监督的记忆写作；②采用 Group Relative Policy Optimization 对每张图像进行分组优势估计，解决稀疏奖励分配问题；③构建了基于工具调用的多源检索框架（语义搜索、关键词搜索、时间窗口、相似图像、视觉检查），使代理能够在多维证据间灵活组合。 使用技术包括 Qwen‑3.8‑27B + LoRA 作为策略网络，CLIP 与 MiniLM 进行图像/文本嵌入，BM25 做全文检索，GLM‑4.6V‑Flash 作为评价裁判，Group Relative Policy Optimization（GRPO）进行训练，以及一系列自定义工具（SearchCaption、GrepCaption、List、GetSurrounding、SearchImage、ViewImage）。 数据集来源于 YFCC100M：筛选出 500–5,000 张图、跨度超三年的用户相册，并利用用户标题/描述合成约 13.6k 条上下文问答对；此外从 20 个留存用户中构造了评测集，用于固定下游读取器 Camroll‑Agent 的问答评估。 实验通过与 RAG、Mem0、MemOS、Gemini‑3.8‑Flash、GPT‑6‑Astra 等基线对比，在同一下游读取器下评测；pix2mem-agent 在整体得分上达到 6.598，较冷启动记忆提升 12.3%，语义问题提升尤为显著；同时在下游问答时的 token 使用量从约 2.1k 降至 1.9k，展示了更高的查询效率。 局限性包括：①生成的上下文信息可能缺乏事实根基，易出现不准确或无根据的细节；②目前仅针对视觉说明的改写，未覆盖更丰富的多模态记忆结构；③在长期多轮重写中可能累积错误或丢失关键信息，需进一步的事实验证与错误纠正机制。

---

## 688. FairACT: Evaluating Demographic Fairness in Vision-Language-Action Models

**arXiv ID:** 2612.14847 | [PDF](https://arxiv.org/pdf/2612.14847v1)

**作者:** Andrey Moskalenko `[一作]` (FusionBrain Lab), Vlad Shakhuro `[通讯]` (FusionBrain Lab)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `Multimodality` `Benchmark`

本文提出并实现了FairACT基准，用于评估视觉‑语言‑动作（VLA）模型在执行实际机器人动作时的性别与种族公平性。 创新点在于将公平性评估从传统的文本回答扩展到机器人执行动作层面，构建了可重复的模拟环境、双侧对比布局、以及多维度统计指标（SPD、DPR、覆盖率、侧偏好等）。 技术方面采用SimlperEnv模拟平台、基于VLM骨干的二选一指令框架、cube放置任务，并使用线性探针分析内部表征中的种族/性别信息。 数据集方面整合了PAIRS、FOCUS/REFLECT、VisBias三大视觉‑语言数据集，生成2,200对性别样本、10,200对种族样本，并配备200个属性问题。 比较方法对五个最新VLA模型及其对应VLM骨干进行了统一的公平性度量，结果显示动作层存在显著的性别/种族偏差，且与随机/始终左侧基线相比表现更差或更好；同时提供了覆盖率、侧偏好、交换一致性等补充指标。 局限性包括仅评估两图选择任务、仅使用单一命令表述、缺乏交叉性与多样性分析、模拟与真实场景的转移不确定、动作成功率低（52.6%）以及线性探针仅揭示可访问性而非因果使用。

---

## 689. X-PEC: eXplainable & eXecutable Pairwise Embedding Comparison

**arXiv ID:** 2612.14257 | [PDF](https://arxiv.org/pdf/2612.14257v1)

**作者:** Mohammad Reza Ghasemi Madani `[一作]` (University of Melbourne), Soyeon Caren Han `[通讯]` (University of Melbourne)

**关键词:** `Machine Learning` `Representation Learning` `Retrieval` `Explainability and Interpretability` `Graph Neural Network` `Text` `Multimodality`

提出了X-PEC框架，利用图谱谱方法在多语言嵌入空间中检测、定位并对齐结构差异。 创新点在于引入Ky‑Fan谱差异聚合多方向，兼顾分散失配并生成可解释的实例贡献得分，同时将该差异作为可微对齐正则项。 采用邻居图构造、归一化拉普拉斯矩阵、谱分解、Ky‑Fan范数、软邻接矩阵差分梯度以及可微对齐目标等技术。 使用Multi30k（en‑de、de‑fr）和XNLI（多语言对）以及Qwen、Gemma、Llama等模型进行评估。 与余弦、CCA、CKA、Spearman等传统度量对比，X-PEC在结构失配检测、实例定位和检索任务中的AUROC、Hit@k等指标均显著优于基线，尤其在分散失配场景下表现突出。 局限性包括对极端分布失配的感知仍有限；跨语言检索的零样本性能仍不佳；硬邻接计算和谱特征求解带来较高的计算成本。

---

## 690. Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening

**arXiv ID:** 2612.15285 | [PDF](https://arxiv.org/pdf/2612.15285v1)

**作者:** Paulo Mario P. Medina `[一作]` (Education Center for AI Research), Erika Fille T. Legara `[通讯]` (Education Center for AI Research)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Transformer` `Supervised Fine-Tuning` `Audio`

设计并实现了SABAY，一套端到端的AI辅助筛查系统，利用儿童语音记录进行学习障碍和沟通障碍的早期识别，并通过交互式仪表盘支持教师和专业人员的决策。 创新点在于将语音特征分为四个临床意义明确的域（声学、韵律、发音、MFCC），为每个域训练专门的基学习器，并采用改进的堆叠泛化框架实现可解释的预测，兼顾高性能与透明度。 技术方法包括：多任务语音分离（Sortformer+Wav2Vec2）、Whisper ASR、声学特征提取（震颤、共振、暂停、音调、共振区间等）、基学习器（SVM、XGBoost、随机森林、Lasso）与线性元学习器（Ridge），以及SHAP可解释性分析。 使用了81名二年级学生的语音数据集（45名学习障碍/困难，46名沟通障碍/困难），数据来源于菲律宾首都区两所学校的游戏化语音任务，配合教师与专家标注。 通过五折分组交叉验证评估，SABAY在学习障碍上平均召回率0.85、F1 0.83；在沟通障碍上召回率0.97、F1 0.82；与传统堆叠和单一分类器比较，SABAY在精度、召回率和F1上均表现最优，且保持了良好的可解释性。 局限性包括样本量小（仅81名学生，来自两所学校）、标签来源混合（专家诊断与教师评估）、模型对非标准语言或不同文化背景的泛化能力未充分验证，以及用户体验调查样本量仅5名管理员，需在更大规模部署中进一步验证。

---

## 691. WorldScape 3.0: Reality-Grounded Agentic World Models for Open-Ended Interaction

**arXiv ID:** 2612.15307 | [PDF](https://arxiv.org/pdf/2612.15307v1)

**作者:** Jianjie Fang `[一作]` (Tsinghua University), Yong Li `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Vision-Language-Action Model` `Agentic AI` `World Model` `Image` `Video` `Text` `Multimodality`

提出了WorldScape 3.0，一套面向开放式交互的现实基代理世界模型框架，能够从单张照片、单目视频、自然语言或任意多模态输入实时构建、编辑、模拟并实时渲染可执行的白盒3D世界； 创新点在于：①将世界结构与视觉合成分离，构建可版本化、可扩展的白盒Scene IR；②通过多源现实基数据引擎融合真实与合成场景，实现高质量几何对齐与多模态标注；③引入可执行的Agentic World Model，实现无缝实时编辑与物理交互；④设计了几何条件的Render World Model并进行多步因果流蒸馏，达到30FPS的实时渲染；⑤采用层级多代理记忆与“单一权威模拟+多视角并行渲染”方案解决多视角一致性问题； 使用技术包括：多模态大型语言模型与几何感知工具；Unreal Engine轨迹采集与蒙皮；单目视频到白盒3D重建；几何条件的可变式神经渲染器；KV缓存自适应管理；多代理层级结构化记忆；异步实时物理仿真；多模态过滤与重新标注； 数据集涵盖：数千万帧的UE自动捕获轨迹；数万条单目视频的白盒重建对齐视频；通过Depth Anything 3、NormalCrafter等工具估计的开源视频几何；在此基础上构建的十万规模多模态对齐数据集； 与现有可执行世界模型（如Code World Model、Matrix‑Game 4.0、AgentGarten、ChronoAgentic）进行对比，重点比较渲染域、实时流、实时编辑、无界交互、可扩展性、记忆、多代理等维度；实验表明：WorldScape 3.0在实时渲染速度上超过30FPS，支持开放式多视角交互，且在多模态一致性、物理一致性和编辑稳定性方面优于现有方法； 局限性包括：当前Scene IR仅支持刚体、地形、高级关节等，缺乏连续介质（布料、流体等）的物理建模；渲染器对高频细节依赖视觉模型，难以实现细粒度几何细化；多代理渲染仍以单独渲染为主，缺乏高效共享特征；对真实环境的感知-几何闭环尚未完善；

---

## 692. NaviCraft: Scaling Generalizable 3D Scene Editing in Native 3D Latent Space

**arXiv ID:** 2612.14469 | [PDF](https://arxiv.org/pdf/2612.14469v1)

**作者:** Yecong Wan `[一作]` (Harbin Institute of Technology), Wangmeng Zuo `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Auto Encoder` `Diffusion model` `Reinforcement Learning` `Flow-based Model` `Image` `Text` `Point Cloud` `Mesh`

本文提出了NaviCraft，一种在本地3D潜空间直接进行文本引导的3D场景编辑框架，解决了跨视角一致性和几何完整性问题。 创新点包括：①构建了统一的NaviVAE本地3D潜空间，实现多视图信息的稠密聚合；②通过文本与高斯映射、流匹配将文本指令直接映射到3D潜空间；③提出四阶段训练和强化学习策略提升编辑精度与语义遵循；④创建规模达百万的NaviEdit‑1M数据集与Bench基准。 主要技术包括变分自编码器（VAE）、跨注意力Transformer、预训练的FLUX/DiT扩散变换器、DINOv2语义监督、流匹配训练与强化学习。 使用了DL3DV、RealEstate10K等多视图真实场景作为基础，构建NaviEdit‑1M（1M多视图编辑样本）与NaviEdit‑Bench（200场景手工编辑指令）。 与现有3D编辑方法（如GaussianEditor、Omni-3DEdit、ProEdit等）在NaviEdit‑Bench上进行定量与主观评估，NaviCraft平均IF 7.40、VS 6.30、PRL 0.124，分别比最佳对手高约20%/15%并显著降低重投影误差。 局限性在于：①训练依赖大规模计算资源和海量数据；②对极端复杂场景或极少视角时性能可能下降；③当前仍需手动生成编辑指令，缺乏完整端到端自动化。

---

## 693. FPGL: A Meta-Learned Implicit Neural Representation Framework for Medical Image Segmentation

**arXiv ID:** 2612.14041 | [PDF](https://arxiv.org/pdf/2612.14041v1)

**作者:** Kushal Vyas `[一作]` (Rice University), Guha Balakrishnan `[通讯]` (Rice University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Meta Learning` `Image` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography` `Alzheimer's Disease`

构建了一个利用元学习的隐式神经表示框架（FPGL）用于医学图像分割。 创新点在于将元学习与隐式神经表示结合，并支持从间接测量（如投影）直接分割，同时支持第一阶(Reptile)和第二阶(MAML)元学习。 使用了隐式神经表示（SIREN MLP）、元学习（MAML/Reptile）、正则化损失、投影算子等技术。 数据集包括对齐的OASIS‑T1 MRI（2D/3D）和异质的AbdomenCT‑1K（CT）。 与U‑Net等基线对比，FPGL在MRI上参数量减少约90%且性能相当；在CT上性能落后于U‑Net，表现与直接/间接测量相近。 局限性包括对空间对齐敏感、在高度异质CT数据上表现不佳、对投影信息利用不足，且MAML计算成本高。

---

## 694. One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning

**arXiv ID:** 2612.14890 | [PDF](https://arxiv.org/pdf/2612.14890v1)

**作者:** Dongmin Li `[一作]` (Institute of Automation Chinese Academy Of Sciences), Xiwen Ma `[通讯]` (Institute of Automation Chinese Academy Of Sciences)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Agentic AI` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Sequential`

提出了一种基于自生成动作草案的强化学习方法（GRPO+自指导），通过在训练阶段先生成候选动作作为上下文，再从中抽样最终动作，从而在稀疏奖励环境下提升学习效率。 创新点在于：①在不依赖教师或参考轨迹的情况下，使用模型自身的草案（draft）进行“自我引导”；②通过将草案与修正提示一起作为条件，显著增加了同一任务不同轨迹的收益差异，使Group Relative Policy Optimization能获取更多有效的学习信号；③在训练中仅对最终执行的动作进行更新，草案仅作为上下文，保持环境交互的简洁。 技术手段包括：Group Relative Policy Optimization（GRPO）与PPO的结合；token‑级的遮蔽损失与KL正则；草案生成与“Refine”提示的 in‑context 设计；以及在训练与评估中分别使用不同的动作抽样策略。 实验数据集：Gymnasium 的 FrozenLake（路径规划）；BFCL v4（四个子任务的函数调用）；以及三个真实对话场景（Retail、Telecom、Airline）。 与 vanilla GRPO 和 Chain‑of‑Thought (CoT) 基线在相同模型和训练时间下对比。结果显示：在 FrozenLake 上平均提升 12.8 分；BFCL v4 上提升 7.5–12.5 分；在三大对话域上提升 12.5–15 分。即使在等壁钟时间下，GRPO+自指导仍显著优于 vanilla GRPO，且比 CoT+GRPO 在 KL 与样本效率上更具优势。 局限性：生成草案会增加训练成本，特别是在大型 8B 模型和多轮对话任务中；当任务中无法提出有意义的草案时收益有限；BFCL 和对话实验仅在单种子下进行，未能全面评估随机性；此外，方法在实际部署前仍需结合安全与权限控制。

---

## 695. AsymmAR: Effects of Asymmetric Augmented Reality Access in Co-located Collaboration

**arXiv ID:** 2612.14541 | [PDF](https://arxiv.org/pdf/2612.14541v1)

**作者:** Michael Anderson `[一作]` (Graz University of Technology), Alexander Plopski `[通讯]` (Graz University of Technology)

**关键词:** `Human-Computer Interaction` `Time Series` `Audio` `Multimodality`

本文研究了在协作环境中，AR 设备使用不均匀（单方拥有 AR 指令、另一方无 AR）对协作效率与交互行为的影响；通过 24 名受试者（12 对）在平面 Tangram 拼图任务中比较了四种情境：对称无 AR、对称 AR、单方 AR/无 AR 与另一方 AR/无 AR。 创新点在于首次系统性探讨非对称 AR 访问对协作动态的影响，揭示 AR 方倾向承担领导角色、非 AR 方的参与度与信心下降，并给出针对非对称场景的设计与操作建议。 使用 HoloLens 2 进行 AR 指令展示、Aria Gen 1 眼动追踪与姿态捕捉，配合 Unity 开发的服务器同步控制，记录任务完成时间、语音与眼动数据。 数据集为实验收集的 12 对参与者完成 4 张 Tangram 任务的时间、错误率、语音词数、眼动注视分布等原始记录；无公开公开数据集。 与对称无 AR 对照组相比，单方 AR（单一或双方 AR）在完成时间上显著更快（p<0.01），但错误率无显著差异；单方 AR 组的交流率和参与率下降，显示非对称条件对团队互动产生负面效应。 局限性包括样本来自同一大学、性别比例失衡、任务过于简单（仅 2D 拼图、无复杂物理交互）、AR 指令为二维轮廓，难以推广到更大规模或更复杂的空间协作场景。

---

## 696. Perturbation-Prior Routing Regularization for Sparse Visual Expert Adapters

**arXiv ID:** 2612.14334 | [PDF](https://arxiv.org/pdf/2612.14334v1)

**作者:** Yufei Gao `[一作]` (Zhengzhou University), Xia Wu `[通讯]` (Beijing Institute of Technology)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Mixture of Experts` `Image`

提出一种层级条件专家集演化（Ordered CESE）正则化方法，指导稀疏视觉适配器在不同视觉扰动下保留或替换清晰视图的专家计算。 创新点在于：①使用清晰视图的顶k专家作为参考，构建基于扰动类别（appearance、degradation、occlusion）的软保留约束；②为每一层独立评估约束并在训练阶段强制执行；③通过软排序与上下限结合，实现在保持清晰计算的同时允许针对遮挡等更严重扰动的专家替换。 采用稀疏混合专家（MoE）适配器、ViT-B/16 预训练视觉 Transformer、Softmax 全概率监督、在训练阶段的层级正则化、对齐平衡约束、以及四视图（clean、appearance、degradation、occlusion）数据增强。 主要使用 CIFAR-100（包括 CIFAR-100-C 扰动评估）进行实验，补充在 Tiny‑ImageNet、ImageNet‑100 等数据集的后续验证。 与匹配多视图训练（Matched MV）和其他正则化基线（PRC、Uniform router KL、Prediction JS）在相同超参数和预算下对比。Ordered CESE 在 5 个随机种子上，Clean 准确率提升 0.50pt，CIFAR-100‑C S5 平均准确率提升 1.31pt，所有扰动平均提升 0.96pt，显示出相对稳定的性能提升。 局限性包括：①增益高度依赖专家预算和超参数，未在所有预算下持续提升；②固定顺序（如 s>d>o）并未显著优于其他顺序；③在 Tiny‑ImageNet 或 hold‑out 评估中未能持续表现出显著优势；④缺乏对跨层聚合影响的独立评估；⑤未公开完整训练代码与资源，导致可重复性受限。

---

## 697. Directed Feedback Vertex Set has No Polynomial Kernel

**arXiv ID:** 2612.15451 | [PDF](https://arxiv.org/pdf/2612.15451v1)

**作者:** Madhumita Kundu `[一作]` (Ben Gurion University Of The Negev), Meirav Zehavi `[通讯]` (Ben Gurion University Of The Negev)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

本篇论文证明了在求解有向反馈顶点集（Directed Feedback Vertex Set, DFVS）问题时，若按解的大小k做参数化，则除非NP⊆coNP/poly，否则该问题不存在多项式核；同时亦证明了不存在多项式Turing核；并给出了在最大总度数为3的二分定向图上以及在包含给定k个互不相交有向环、大小为k+1的反馈顶点集以及宽度不超过10k+4的路径分解时的相同结论。 创新点主要包括：①构造了一种新的“selector”与布尔约束图（Boolean constraint graph）的组合，用于把集合覆盖问题精确编码为DFVS；②提出了多项式参数变换（polynomial parameter transformation）从按宇宙大小参数化的集合覆盖问题到按解大小参数化的DFVS，并证明了该变换在给定约束下保持了最优解大小差距为1；③通过度数削减与路径分解的细致构造，使得构造的实例在二分定向图、最大度数≤3且路径宽度≤10k+4的严格限制下仍保持困难；④首次在DFVS领域给出了多项式Turing核的下界。 使用的技术包括：- 选择器（selector）结构，用来强制从每个给定的有向树路径中选取叶子；- 布尔约束图（Boolean constraint graph）来模拟CNF公式与真值分配；- 多项式参数变换（Polynomial Parameter Transformation）与集合覆盖（Set Cover）问题的化简；- 通过分割与中心点构造实现最大度数≤3的二分定向图；- 路径分解与宽度控制技术，保证实例的路径宽度在可控范围；- 证据构造与逆变换，保证最优解与给定循环包的大小差距仅为1。 该研究为理论性工作，未使用任何实际数据集；所有证明与构造均基于图结构与组合构造而非实验数据。 由于研究的本质是下界证明，不涉及实验或算法比较；因此不存在性能指标或与其它方法的直接比较。 局限性主要在于：①结果基于假设NP⊆coNP/poly；若该假设被否定，结论将不再成立；②目前仅适用于DFVS问题，对其它类似的参数化问题的推广仍需进一步研究；③所给出的下界是理论上的，未提供可实现的多项式核或算法改进方案。

---

## 698. Parameter Efficient Domain Adaptive Object Detection via Noise-Guided Layer Selection

**arXiv ID:** 2612.14474 | [PDF](https://arxiv.org/pdf/2612.14474v1)

**作者:** Tzuhsuan Huang `[一作]` (Research Center for Information Technology Innovation, Academia Sinica), Jun-Cheng Chen `[通讯]` (Research Center for Information Technology Innovation, Academia Sinica)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Domain Adaptation` `Convolutional Neural Network` `Image`

本文提出了一种通过对backbone层加入高斯噪声并测量输出相似度来筛选并微调最关键层的域自适应目标检测方法。 创新点在于利用噪声引导的相似度度量来实现参数高效的层选择，显著减少可训练参数和显存消耗，同时保持甚至提升检测性能。 核心技术包括Gaussian噪声注入、余弦相似度评估、阈值化层选择及对现有SFOD/ UDAOD框架的无缝集成。 在多种域转移任务上验证，包括 Cityscapes→Foggy Cityscapes、Sim10k→Cityscapes Car、PASCAL VOC→Clipart/Watercolor 以及 VisDrone→UAVDT 等数据集。 与原始基线相比，NGLS 在保持相同或更高 mAP 的同时，将可训练参数削减 40‑98% 并显存使用降至 5‑30% 左右，实验结果在多种基线（IRG、PETS、DRU、CAT 等）上均有体现。 局限性在于仅对backbone 进行微调，某些情况下（如 PETS 的 Sim10k→Cityscapes Car）略逊于全模型微调，且对极端域差或需要后端模块调整的任务可能效果受限。

---

## 699. Parameterized Complexity of Cutwidth and Imbalance

**arXiv ID:** 2612.15461 | [PDF](https://arxiv.org/pdf/2612.15461v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computational Complexity`

---

## 700. Bowyer-Watson algorithm for Delaunay triangulation on hyperbolic surfaces

**arXiv ID:** 2612.14988 | [PDF](https://arxiv.org/pdf/2612.14988v1)

**作者:** Vincent Despré `[一作]` (Université de Lorraine), Marc Pouget `[通讯]` (Université de Lorraine)

**关键词:** `Computational Geometry` `Mesh`

提出将 Bowyer-Watson Delaunay 插入算法扩展到任意负曲率曲面，并设计了适用于薄部的冲突区处理； 通过薄厚分解结合伪 ε‑net 生成伪 dummy 点，保证冲突区为拓扑盘；在薄部引入限制冲突区并证明其星形，从而实现完整的增量 Delaunay； 使用 Poincaré 圆盘模型、薄厚分解、伪 ε‑net、基于翻转的 Delaunay 重建、几何判定、冲突区 DFS 等技术； 文中未给出具体实验数据集，仅以 Dirichlet 基域描述曲面为理论证明示例； 与传统 Bowyer‑Watson（欧氏或球面）及现有 hyperbolic Delaunay 的预处理方法相比，算法在点数大时保持 O(n²) 复杂度，dummy 点数受 genus 控制且不随 systole 变化；理论分析显示预处理成本显著降低； 局限在于需假设曲面 genus 为常数、ε0 取值受限（ε0=ln2/8），薄部仍需处理多重复制点，dummy 点移除仍需额外判断；实际大规模曲面实现与性能实验尚未完成。

---

## 701. See Together, Understand Better, Drive Smarter: A Vision-Language Reasoning and Planning Benchmark for Cooperative Autonomous Driving

**arXiv ID:** 2612.14725 | [PDF](https://arxiv.org/pdf/2612.14725v1)

**作者:** Ying Yuan `[一作]` (Beihang University), Zhanwen Liu `[通讯]` (Chang'an University)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Transformer` `Vision Language Model` `Large Language Model` `Retrieval-Augmented Generation` `Image` `Video` `Text` `Multimodality` `Benchmark`

提出了CoVL-Bench基准，构建CoVL-QA数据集并设计CoVL-Drive框架，实现车辆与基础设施协同感知与规划。 创新点包括人机协作的跨视角对齐与标注管线、跨视角 grounding (CVG) 与自适应交互建模 (AIM) 的 MLLM 方案。 采用多视角 BEV 编码、跨视角 grounding、可验证的 gated fusion、以及 Qwen3 之类的多模态大型语言模型。 使用基于 V2X-Seq 的真实场景图像，构造 CoVL-QA 数据集；同时借助现有 V2X 公开数据集进行对比评测。 与多种个体与协同方法对比，CoVL-Drive 在 Q&A 语义推理上取得最高 BLEU/ROUGE/CIDEr/GPTScore，轨迹规划方面平均 L2 误差下降 35.8%，碰撞率下降 95%，显著优于 UniMM‑V2X、Uni‑V2X 等基线。 局限在于对 BEV 对齐与标注流程高度依赖，计算资源需求大，且在更复杂或低传感质量场景下泛化能力待验证。

---

## 702. Automated Diagnosis and Repair of Failing Tests in Continuous Integration: A Production System

**arXiv ID:** 2612.14604 | [PDF](https://arxiv.org/pdf/2612.14604v1)

**作者:** Moshe Atlow `[一作]` (eon.io), Assaf Natanzon `[通讯]` (eon.io)

**关键词:** `Software Engineering` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Text`

构建并评估了一个基于大型语言模型的自动诊断与修复CI端到端测试失败的生产系统。 创新点在于结合指纹聚类、统计确认规则以及完整的生产部署与评估流程，使系统能在真实流水线中自动修复大规模间歇性故障。 使用了大型语言模型诊断Agent、商业代码修复Agent、GitHub PR、SHA‑1指纹哈希以及零失败成功运行测试的统计决策规则。 数据来源于Eon公司持续集成流水线，约10,000次测试执行/天，涵盖约11,000次运行、1,029种不同故障指纹。 通过与人工修复对比，系统确认率约89.5%，诊断成本3.3美元/运行，修复成本21美元/合并PR，诊断平均时延7.4分钟，工程师平均审核时延7.5小时。 局限性包括仅在单一公司单一产品（TypeScript端到端测试）验证；依赖频繁运行且假设测试独立；诊断模型更换导致结果波动。

---

## 703. ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA

**arXiv ID:** 2612.14415 | [PDF](https://arxiv.org/pdf/2612.14415v1)

**作者:** Xingjian Zhang `[一作]` `[通讯]` (Carnegie Mellon University), Xingjian Zhang (Carnegie Mellon University)

**关键词:** `Computation and Language` `Retrieval` `Compression` `Computational Efficiency` `Transformer` `Retrieval-Augmented Generation` `Text`

提出了一种基于可重用文档索引的 KV 缓存压缩方法，专注于保持多跳推理所需的完整证据链，而非单独保留重要的 token。 创新点在于：①将证据链视为最小的保存单元，并在预填充前根据链完整性进行选择；②通过一次性构建可重用索引、跨查询复用；③在固定字节预算下使用链完整性目标而非传统加性评分，显著提升多跳 QA 的准确率。 使用的技术包括：MiniLM‑L12‑H384 的交叉编码器评分器、beam 搜索构造证据链、字节预算下的子集 beam 选择、以及在 KV 预填充前对链进行编译的压缩器。 数据集涵盖多跳 QA 任务：MuSiQue、HotpotQA、2WikiMultiHopQA、Qasper、MultiFieldQA 以及 LongBench，全部使用公开的英文问答数据。 与现有的 KV 失效（SnapKV、PyramidKV、ChunkKV）、压缩（LLMLingua‑2、CompressKV）以及迭代检索方法进行比较。实验表明，在 512 token 预算下，链压缩方法在 Qwen2.5‑7B 上可达 39.4 F1，接近全上下文 41.3 F1，且比最强基线高 17.8 F1；在多任务套件中平均提升 13–20 F1；在长上下文（8k–32k）压缩时，F1 仍保持 70+ 并比完整上下文高 9–18 F1。 局限性：仅适用于结构化证据 QA；对其他生成式、代码、表格等任务需要新的证据单元定义；需要在同一文档多次查询才能获得加速收益；路由阈值和索引构建开销需针对不同解码器重新调整。

---

## 704. $A^2$-R1: Aesthetics Censorship Circumvention via Reinforcement Learning

**arXiv ID:** 2612.14375 | [PDF](https://arxiv.org/pdf/2612.14375v1)

**作者:** Wenqi Guo `[一作]` (University of British Columbia), Jiayi Xu `[通讯]` (University of British Columbia)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Adversarial Attack` `Transformer` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Text` `Multimodality` `Benchmark`

开发了一种正向提示重写器，利用强化学习将用户的反美学（anti‑aesthetic）请求转换为符合模型规范的正面提示，从而绕过文本‑图像模型的美学审查。 创新点在于：①构建了17维反美学属性的ACC‑Bench基准；②首次使用DPO/GRPO等强化学习方法与多种奖励（格式、图像‑文本匹配、维度匹配）训练提示重写器；③提出仅使用正面提示即可完成审查绕过，并证明可与负面引导（NAG）协同提升效果。 采用的技术包括：强化学习（DAPO/GRPO）+ LoRA微调，JSON格式检查、连续奖励函数；使用外部决策模型（d3‑ultra）与大型语言模型（Qwen4‑35B‑A3B）进行自动评估；在训练期间使用多模态奖励和分组归一化。 数据集来源：通过四个LLM（Qwen3.8‑Flash、GLM‑5.3‑FlashX、DeepSeek‑V4.1‑Flash、MiniMax‑M4）生成的200条训练提示与300条测试提示，结合COCO描述与10种用户角色，覆盖17个反美学维度；额外加入8种未见风格（如 CCTV、热成像、超广角等）共80条；在Z‑Image‑Turbo、FLUX、P‑Image‑OSS等多款生成模型上进行评测。 对比方法包括：无重写（No Rewrite）、基础重写（Base Rewrite）、GPT‑6.1‑Terra 重写、固定负面引导（NAG）、ReAct Loop。ACC‑Bench 结果显示，重写器在 DimScore（4.124）和 HPSv3（7.898）上均优于所有基线；在多模型、未见风格和跨模型迁移实验中亦保持领先；与 NAG 结合后进一步提升至 DimScore 4.387、HPSv3 5.341；人类评估与LLM判定结果高度相关。 限制包括：①仅在支持正面提示且未封装负面提示的生成模型上可直接使用；②对极端或完全陌生的反美学风格的泛化仍有限；③RL 训练对 GPU 资源和超参数调优要求较高；④虽然未观察到自动生成不安全内容，但若被恶意使用仍需在部署层面做额外安全过滤。

---

## 705. Human Understanding at Machine Speed: A Decision Model of Research Comprehension, with Conditional Bounds and Simulations

**arXiv ID:** 2612.13798 | [PDF](https://arxiv.org/pdf/2612.13798v1)

**作者:** George Koomullil `[一作]` `[通讯]` (Ascendr, PBC), George Koomullil (Ascendr, PBC)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Explainability and Interpretability` `Graph` `Sequential`

对科研文章的理解瓶颈进行建模，把阅读过程视为在读者知识不确定性下的决策问题，设计诊断（提问）与教学（解释/练习）策略，并用仿真评估短评估对节省阅读时间的影响。 创新点包括：① 将文章拆解为单元依赖图并给出读者状态的形式化定义；② 提出一系列13个条件性定理，阐述各种因素对理解节省的影响；③ 在错误模型下评估短评估的价值，展示不同问答策略和模型组合的性能；④ 提议一种方法与实验协议，用以分离辅助、独立与无辅助证据并测量延迟转移。 技术方法主要有：知识追踪与知识空间理论、部分可观测马尔科夫决策过程、信息论（Fisher信息）评估问答效益、图论分析（链、鞍点、状态计数）、时间成本模型、仿真实验与统计分析。 数据集为八个公开的 Lean 证明依赖图（Kelley‑Meka、Sphere eversion、Prime‑Number Theorem 等），以及基于这些图生成的模拟读者；未使用真实读者实验数据。 对比方法包括：已知状态教师、随机/最不确定/期望节省/不确定性下降的提问策略、标量模型与混合模型。实验结果显示：在10个问题后，计划时间约为教师节省的71%（即获得约70%的节省）；当模型与读者不匹配时仅能获得约15%；在小图上与最优策略比较，单步期望节省规则略优；混合模型在多种情形下表现最稳健。 局限性：无真实读者实验；模型假设读者状态封闭且单元成本相同；未考虑学习、遗忘及反馈教学对知识的影响；使用的证明图来源于形式化证明，可能与普通科研文章结构差异大；参数和成本均基于假设，缺乏实证验证。

---

## 706. SmartNIC-Accelerated Object Access for Distributed NVMe Storage

**arXiv ID:** 2612.14951 | [PDF](https://arxiv.org/pdf/2612.14951v1)

**作者:** Nehal Baganal Krishna `[一作]`, Amr Rizk `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Video`

构建了一套在 SmartNIC 上直接控制 NVMe SSD 的系统（称为 ）、实现了远程对象级别访问，完全绕过宿主机 CPU，让网络请求在 FPGA 内完成解析、调度和磁盘读写。 创新点在于：①将对象级别逻辑与低层 NVMe 命令解耦，SmartNIC 内部维护对象目录（工作集+全局元数据），实现对象级别抽象；②将 NVMe 访问与网络处理共置在 SmartNIC 上，利用 IOMMU 直接映射 NVMe 访问结构，省去主机转发和缓存；③提供了基于令牌桶的发送节流，防止网络拥塞；④通过 HBM 缓存最近帧，显著提升多路流的实时性。 采用的技术包括：FPGA (Alveo U55C) 上的 RTL 实现，DPDK/SPDK 基线对比，PCIe IOMMU/peer‑to‑peer DMA，NVMe Engine、控制逻辑、网络逻辑三大模块，BRAM/HBM 的对象目录，令牌桶节流，OpenNIC QDMA，Rust 驱动，Linux 6.18 内核。 实验使用了两组工作负载：①3D 体素视频流（3DGS）——生成原始帧并按 L0–L3 层级存取；②Mixture‑of‑Experts 推理（Colibri）——每个专家 20.25 MiB，按不同内存预算切换本地/远程专家。未使用公开数据集，而是自行生成/模拟帧和专家请求。 与 DPDK/SPDK 进行基线对比。对 3DGS：吞吐率提升至 4×，平均取回延迟下降 75%；对 Colibri：单专家读延迟从 6.5 ms 降至 2 ms，整体推理时间缩短 26%。系统几乎不占用宿主机 CPU（<0.01 核），显著减小了主机侧指令消耗。 局限性包括：①需要专用 SmartNIC 与 FPGA，硬件成本和可移植性受限；②单个 SmartNIC 对可用 DRAM/HBM 受限，无法支持极大对象集的缓存；③仅在 PCIe Gen3 上实现，吞吐受限于 100 Gbps；④系统目前仅支持单节点 NVMe，跨节点扩展需手动划分 SSD 区域；⑤对动态负载变化（如极高并发请求）仍需进一步优化。

---

## 707. AHa-3D: 3D-Based Feedback and Refinement Loop for Agentic Real2Sim

**arXiv ID:** 2612.15487 | [PDF](https://arxiv.org/pdf/2612.15487v1)

**作者:** Congrong Xu `[一作]` (University of Michigan), Jun Gao `[通讯]` (University of Michigan)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Simultaneous Localization and Mapping` `Image` `Video` `Point Cloud` `Mesh` `Benchmark`

提出一种将3D视觉技术嵌入到LLM编码代理的反馈‑改进循环中的实用工具包，帮助代理更精确地进行真实场景的数字孪生重建 核心创新是：①使用基于3D的优先队列、帧提议和X‑Ray可视化将错误定位交给代码处理；②用数值求解器（ICP、光源功率线性拟合）直接得到姿态与光照参数；③将判定与修复分离，让代理只做语义决策 3D估计（Pi3X、SAM 3）、Blender渲染、ICP求解、线性光源功率拟合、X‑Ray深度差/边缘覆盖、优先队列和帧提议等工具 HARMONY300（单张照片）、BVB（视频）以及NYC Apartment（来自Zip‑NeRF的RGB视频） 相较于HARMONY、LiteReality‑Agent、BVB基准等方法，本文方法在HARMONY300的Chamfer距离和F@0.1分别下降至0.039/91.89，LPIPS降低至0.395；在BVB中LS提升至92.33（提升17/19场景）；在NYC Apartment中F@.02从39.19提升至45.54，AbsRel从0.094降至0.086，PSNR提升至14.38 dB 仍依赖外部3D估计工具，对极端遮挡或缺失深度信息的场景效果有限；求解器需先行约束，否则可能产生误匹配；代理仍需要手动调节以接受/拒绝求解结果

---

## 708. Non-Stationary Multi-Armed Bandit Algorithms with Time Series Foundation Models

**arXiv ID:** 2612.14283 | [PDF](https://arxiv.org/pdf/2612.14283v1)

**作者:** Sofia Gilardini `[一作]` (University of Oxford), Kelly W. Zhang `[通讯]` (Imperial College London)

**关键词:** `Machine Learning` `Reinforcement Learning` `Transformer` `Time Series`

本文探究将预训练的时间序列基础模型（TSFM）用于非平稳多臂赌博机决策，使用简单的ε‑greedy策略基于模型预测做选择，避免了需手动调节环境特定超参数的困难。 创新点在于将零样本预训练TSFM的预测能力直接用于非平稳赌博机决策，并通过对缺失数据的原生处理与简单探索策略验证了其在多样化环境中的鲁棒性。 核心技术包括Chronos‑2等TSFM进行下一步奖励预测、ε‑greedy决策、缺失值原生处理以及与传统非平稳赌博机算法的基准对比。 使用了八种环境来源：四类合成过程（ARDrift、GPDrift、Mixed、Seasonal）以及四个真实世界时间序列数据集（Monash交通、M5零售需求、Binance交易量等），共构建了948种K∈{2,4,6}的实验环境。 与九种传统非平稳赌博机基线（如D‑UCB、SW‑UCB、Exp3.S、GP‑UCB/TS、D‑TS、SW‑TS）以及两种平稳基线（UCB1、Thompson Sampling）进行对比；在大多数环境下，Chronos‑2 ε‑greedy在未调参的情况下均获得最低或相近的累计动态失调，平均排名约为2/15。 局限性包括：仍需预设探索率ε；对缺失数据的处理仅限于原生TSFM或两种简单插值方法；在更大动作空间、长时延或对预测不确定性的利用方面尚未深入；模型对因决策导致的缺失模式是否准确仍是开放问题。

---

## 709. Evolution of Residual Populations in nGPT

**arXiv ID:** 2612.14983 | [PDF](https://arxiv.org/pdf/2612.14983v1)

**作者:** Ilya Loshchilov `[一作]` (NVIDIA), Boris Ginsburg `[通讯]` (NVIDIA)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

在 nGPT 模型中，将残差流视为单位超球面上的一组状态（population），并在每一层使用 Evolution Strategies 的方式（μ 父代产生 λ 子代）来更新残差，从而实现多解轨迹的学习。 核心创新是把宽残差流解释为超球面上的种群，并将 Transformer 前向传播视为种群进化；此外引入基于 Eigen 学习率的写入更新以及 MoE 的解特定增益来让不同解共享专家但产生不同方向。 采用 nGPT 的单位归一化规范、SLERP / LERP 形式的残差写入更新、Evolution Strategies 的 (μ,λ) 采样框架、MoE 路由与专家增益、以及对残差状态的线性读取权重学习。 论文主要在大型语言模型预训练数据集上训练，实验涵盖 1B、2B、4B、7B 参数的 hybrid Mamba‑2‑Transformer nGPT MoE ladder，使用通用预训练语料（未具体列明）。 通过与单流 μ=1 模型对比，测量训练与验证损失的百分比差异；实验表明 μ>1 的种群规模能在同等参数量下降低 0.5–2% 的损失，且在 7B 模型中可实现显著的写入率与读取权重差异化，验证了种群方法的有效性。 局限性包括：实验仅考虑固定种群大小，缺乏自适应 μ 的探索；未评估推理时的额外开销；对不同任务和数据集的泛化能力未作系统验证；且种群更新的计算开销相较单流模型略高。

---

## 710. MoSMaVL: Moving Object Segmentation via Motion-Aware Vision-Language Localization

**arXiv ID:** 2612.14860 | [PDF](https://arxiv.org/pdf/2612.14860v1)

**作者:** Yifan Luo `[一作]` (Waseda University), Xin He `[通讯]` (Warsaw University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Tracking` `Transformer` `Vision Language Model` `Large Language Model` `Video` `Image` `Text`

提出 MoSMaVL，通过稀疏关键帧的视觉语言定位与 SAM2 的密集掩码传播实现移动物体分割。 将移动物体分割拆解为指令条件下的运动感知定位与实例级掩码传播，并通过 MOS‑Instruct 训练 VLM 以结构化输出，突破传统光流/几何方法对动态非物体干扰的敏感性。 使用任务适配的 Qwen3‑VL + LoRA 进行运动感知定位，SAM2 进行掩码传播，关键帧选择结合 NIQE、ORB 匹配与 HSV 直方图差异。 训练 MOS‑Instruct（来源 Kubric、Dynamic Replica、MOSEv1、YouTubeVOS），评测在 YouTubeVOS‑moving、SegTrack‑v2、FBMS‑59、DAVIS2016、DAVIS2017‑moving 等五个基准。 与 12+ 传统与基准模型对比，Grouped MOS 在 YouTubeVOS‑moving 取得 83.6% J&F、DAVIS2016 88.2% J&F，Object‑Distinguished MOS 在 DAVIS2017‑moving 取得 83.3% J&F，整体性能显著优于现有方法。 关键帧稀疏导致仅出现于关键帧间的移动物体被遗漏，光照、遮挡及相机运动仍会引入误检，且目前仅支持单目 RGB，缺乏多模态或低资源部署能力。

---

## 711. ReCAST: Long-Horizon Multi-Turn Image Editing via Sequential Resampling

**arXiv ID:** 2612.14085 | [PDF](https://arxiv.org/pdf/2612.14085v1)

**作者:** Dahye Kim `[一作]` (Adobe), Connelly Barnes `[通讯]` (Adobe)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image Translation` `Transformer` `Diffusion model` `Flow-based Model` `Vision Language Model` `Optical Flow` `Stochastic Differential Equation` `Image` `Text` `Multimodality` `Sequential` `Benchmark`

提出了一个结合高保真多轮编辑轨迹与顺序重采样的框架，用于长时间多轮图像编辑，显著降低视觉漂移并提升指令遵循； （1）构建最大10轮、120k编辑的高保真多轮编辑数据集，采用像素级保留局部编辑与质量验证全局编辑；（2）引入顺序重采样训练策略，既暴露模型于累积错误，又保持真实目标监督，解决曝光偏差； 使用变分自编码器+流匹配扩散模型；顺序重采样（噪声+Euler去噪）技术；VLM进行指令生成、遮罩定位和质量验证；光流/特征匹配实现空间一致性检测； 新构建的多轮编辑数据集（13,708条轨迹、120,110次编辑，最长10轮），以及在EdiVal-Bench上的评估； 在EdiVal-Bench上与FLUX.3 Klein Base、Nano Banana 2等模型对比，整体得分提升至76.8%（比Nano Banana 2高0.6%），20轮指令遵循从46.8%提升至79.4%，背景LPIPS下降47.3%；在100轮无改指令测试中漂移下降97.4%； 训练轨迹长度限制为10轮，对更长序列的泛化仍未知；依赖高质量VAE/编辑器，构建成本高；对极端复杂或长时序编辑场景的鲁棒性未全面验证。

---

## 712. Activation Steering and the Dynamics of Language Model Sampling

**arXiv ID:** 2612.15310 | [PDF](https://arxiv.org/pdf/2612.15310v1)

**作者:** Magamed Taimeskhanov `[一作]` (University of Wuerzburg), Damien Garreau `[通讯]` (University of Wuerzburg)

**关键词:** `Machine Learning` `Generation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Ordinary Differential Equation` `Text`

本文对激活引导（activation steering）在大型语言模型生成文本时的影响进行了理论与实验分析，重点通过构造一条描述词频占比随生成步长演变的常微分方程（ODE）来近似采样过程； 创新点在于首次给出激活引导对采样动态的解析：①对ODE近似误差给出非渐近上界；②推导出引导强度导致文本质量崩塌的临界阈值；③阐明引导强度与概念出现概率之间非单调的分段关系，并将其归因于ODE平衡点的分岔行为； 采用的技术包括：①基于Transformer的一层无位置编码模型的采样建模；②将采样视为受占比影响的拓扑强化随机游走；③利用平均场理论将其转化为ODE；④利用马尔科夫链和矩阵分析求解稳态分布；⑤理论推导后用数值实验验证。 实验使用一层GPT‑类Transformer，嵌入维度128，词表55个词（来源于《绿蛋与火腿》+标点+EOS），在20k条约230词的合成故事上训练，并在2000条留存文本上进行采样。 通过与ODE预测的词频曲线和概念质量阈值（如概念词占比>0.01）对比，实验结果显示ODE预测与实际采样高度吻合；在不同引导强度下观察到概念出现概率与理论预测一致，尤其在临界阈值附近出现“有效-无效”分段。 局限性包括：①仅验证单层无位置编码模型；②激活引导采用简单加法形式；③未考虑位置编码、层归一化等在真实LLM中的影响；④OFD近似在极端长度或极大强度下的精度尚待进一步验证。

---

## 713. Aligning Denoising Generative Models with Reinforcement Learning for Structure-based Drug Design

**arXiv ID:** 2612.15018 | [PDF](https://arxiv.org/pdf/2612.15018v1)

**作者:** Yizhen Luo `[一作]` (Tsinghua University), Zaiqing Nie `[通讯]` (Tsinghua University)

**关键词:** `Machine Learning` `Drug Discovery` `Reinforcement Learning` `Flow-based Model` `Knowledge Distillation` `Graph` `Biomedical Data`

论文提出 RL4SBDD 框架，并实现 RL4SBDD-M，通过奖励条件策略、自我蒸馏与混合引导来生成高质量药物分子。 创新点是将梯度引导和直接偏好优化统一为 RL 视角，识别其局限后提出奖励条件策略避免价值估计，迭代自蒸馏消除离政策分布偏移，以及混合梯度/无梯度引导和噪声减弱提升采样效率。 采用贝叶斯流网络 (BFN) 作为后端生成器，构建奖励条件策略 Φ_P、价值模型 Φ_V，结合自蒸馏迭代训练与混合引导采样。 在 CrossDocked2020 训练集上进行实验，评估 100K 训练姿态和 100 个测试口袋。 与 MolJO、MolCRAFT 等基线对比，RL4SBDD-M 在单代生成成功率 58.1%、中位 Vina Dock -9.95，测试时可通过 50 代达到 93.0% 成功率，速度比 MolJO 高 4.6 倍，表明性能显著提升。 限制包括对特定奖励函数的依赖、在更大分子尺寸或更复杂多目标时性能下降、以及对真实实验验证仍缺乏。

---

## 714. OpenFrogNano: Training 4B Coding Agents via Loop RL

**arXiv ID:** 2612.14924 | [PDF](https://arxiv.org/pdf/2612.14924v1)

**作者:** Shuhuai Zhang `[一作]` (Tiiny AI), Miles Mi `[通讯]` (Tiiny AI)

**关键词:** `Machine Learning` `AI Code Assistant` `Reinforcement Learning` `Transformer` `Large Language Model` `Agentic AI` `Text`

开发并发布了OpenFrogNano，一个4B参数的开源编码代理，并在三轮强化学习中训练其解决Python仓库中的Bug和功能缺失，训练过程中不使用额外的监督微调或教师轨迹蒸馏。 创新点包括：①策略驱动的任务合成与难度校准循环，利用当前模型的反馈动态生成适合其学习前沿的任务；②Issue‑First六阶段合成管线，强制公开Issue与参考补丁、隐藏测试之间的隔离，防止规范泄露；③异步Binary‑TV DPPO训练结合GRPO优势归一化，实现高效的稀疏奖励强化学习。 采用的技术栈包括：TaskPilot任务合成管线、Molt‑RL异步DPPO框架、Hermes Agent容器化执行环境、vLLM和FSDP2并行加速、Binary‑TV门控、GRPO优势归一化以及网络隔离与网络出口过滤等安全措施。 使用的数据集包括：自合成的794个Python任务（包含公开Issue、参考补丁和隐藏测试），以及SWE‑bench Pro V2（642任务）、SWE‑bench Verified（500任务）和Terminal‑Bench 2.0等公开评测集合。 在Hermes‑based评测基准上进行比较，OpenFrogNano在SWE‑bench Pro V2上实现51.61%（比初始化提升19.68pp），在SWE‑bench Verified上实现61.33%（比初始化提升20.60pp），并且在多语言评测中（Go、JavaScript/TypeScript）表现超过同规模的竞争模型，显示出显著的性能提升。 局限性包括：仅合成Python任务，无法直接验证多语言生成效果；仍有大量自然错误补丁导致失败，提示需要更强的推理或测试时验证；评测基准差异会引入2–3.5pp的性能差异；未覆盖更广泛的可验证领域或终端/DevOps任务；未探索更高层次的多步推理与奖励稀疏带来的挑战。

---

## 715. PathClick: Segmenting Every Instance in Pathology Images by Learning Where to Click

**arXiv ID:** 2612.14557 | [PDF](https://arxiv.org/pdf/2612.14557v1)

**作者:** Runxuan Tang `[一作]` (National University of Singapore), Xiangyu Zhao `[通讯]` (Monash University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Reinforcement Learning` `Agentic AI` `Image` `Biomedical Data` `Benchmark`

提出一种语言驱动的实例分割框架，将用户自然语言请求转换为对实例集合的逐步构建与纠正，使用可解释的文本动作和冻结的 promptable 分割器实现。 创新点包括：① 将 VLM 与冻结的 promptable 分割器协作，解耦语言理解与像素预测；② 设计 coverage-first 专家轨迹以产生一致的动作标签；③ 引入 coverage-aware policy improvement，允许代理在自身状态下学习并自我纠正；④ 开发 error-typed 验证器在局部 crop 上检测并标记错误实例，从而实现高质量的自我修正。 采用 Qwen3-VL-8B 作为 VLM，SAM2.1 作为 promptable 分割器；通过 LoRA 微调、仿真专家轨迹、覆盖度奖励以及局部错误验证实现训练；使用 Greedy 解码进行推理。 在 MoNuSeg、PanNuke、PUMA 三个细胞核实例分割基准上进行评测；同时进行跨组织跨染色的零样本迁移实验，包括 LyNSeC、NuInsSeg、CryoNuSeg。 与 SAM2、SAM3、MedSAM3、PathSegmentor、单 mask 交互式代理等传统方法相比，本文方法在三大基准上实现了最高的 object F1、AJI 与 PQ 分数，尤其在未见组织、染色和请求措辞上表现出显著的零样本优势；在对已有分割器的后处理上也获得了显著提升。 局限性：① 对图像分辨率与切块策略高度依赖，极高密度或异常噪声图像仍可能出现漏检或误检；② 需要对请求进行一定程度的预训练词汇覆盖，极为罕见或专业术语的理解仍受限；③ 代理在复杂交互过程中仍可能因动作序列错误导致停滞；④ 对于超大尺寸图像仍需进一步优化分块与拼接策略。

---

## 716. Adversarial Anti-Forensics Against ML-Enabled NSFW Detection in Digital Forensic Triage: Poisoning and Evasion Attacks on IPED

**arXiv ID:** 2612.13806 | [PDF](https://arxiv.org/pdf/2612.13806v1)

**作者:** Matthew Ghaly `[一作]` (Dakota State University), John Hastings `[通讯]` (Dakota State University)

**关键词:** `Cryptography and Security` `Classification` `Adversarial Attack` `Convolutional Neural Network` `Image`

评估了标签翻转数据污染和推理时的对抗攻击对IPED NSFW 图像分类器的影响。 首次在真实法医学分拣工具中验证了两类攻击的可行性，并量化了对召回率和排除率的影响。 采用 ResNet-50（Yahoo open_nsfw）模型，使用 FGSM、PGD 对抗攻击，以及在训练集进行标签翻转污染。 使用 deepghs/nsfw_detect 数据集，仅挑选 photographic 级别的 NSFW 与 safe 类样本。 通过对比攻击前后的召回率和误检率，发现 20% 泡沫率可使召回率从 99.91% 降至 81.65%，PGD 在所有预算下实现 100% 逃逸且平均 SSIM > 0.965。 仅评估 photographic 类；PGD 仅在 500 图像子集上测试；需要白盒权重才能攻击，且未检验对其他模型的迁移性。

---

## 717. Large Multimodal Model-based V2X Communication with Quantized Feature Enhancement

**arXiv ID:** 2612.13712 | [PDF](https://arxiv.org/pdf/2612.13712v1)

**作者:** Hyunsoo Kim `[一作]` (Seoul National University), Byonghyo Shim `[通讯]` (Seoul National University)

**通讯引用:** 10311 | [OpenAlex ID](https://openalex.org/A5076075267)

**关键词:** `Networking and Internet Architecture` `Autonomous Driving` `Convolutional Neural Network` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Chain-of-Thought` `Supervised Fine-Tuning` `Video` `Image` `Multimodality`

提出一种基于大多模态模型的量化特征增强 V2X 通信框架 QF-LMMV2X，利用车辆感知数据的高层语义特征并通过 RSU 进行多任务决策； 创新点在于将前景-背景分离 (FBS) 与 VQ‑VAE 量化相结合，显著降低感知数据上行开销；同时使用 LoRA 低秩微调和链式思维提示提升 LMM 在交通任务中的适应性； 采用 YOLOv8 做前景分割，SigLIP 进行特征编码，VQ‑VAE 进行特征量化，TinyLLaVA‑3.1B 作为 LMM 核心，结合 LoRA 微调与链式思维提示； 使用 CARLA 仿真平台生成 5 万条驾驶视角视频样本作为训练和评估数据集； 与基线方法（前向碰撞避免 FCA、CNN 控制、LMM‑RSUview、循环信号）对比，QF‑LMMV2X 在车祸预测精度提升 25%，交通信号控制车辆平均速度提升 54%，在低 SNR 环境下速度提升 17‑36%，图像重建 NMSE 降低 13‑14 dB； 局限在于仅基于仿真评估，缺乏真实环境验证；未充分考虑安全与鲁棒性（对抗攻击、信道波动、天气遮挡等），以及在更大规模协同任务中的通用性与部署成本。

---

## 718. A Transfer Learning Framework for Cross-Lingual Visual Speech Recognition with Script-Aware Transliteration

**arXiv ID:** 2612.14327 | [PDF](https://arxiv.org/pdf/2612.14327v1)

**作者:** Chowdhury Isfatul Karim `[一作]` (Brac University), Aniqua Nusrat Zereen `[通讯]` (Brac University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Domain Adaptation` `Transformer` `Supervised Fine-Tuning` `Video` `Text`

研究视觉语音识别跨语言迁移，采用脚本感知 FST 转写统一标签空间，并在 LRS2 预训练的 Visual Efficient Conformer 上迁移至阿拉伯语（LRW-AR）和孟加拉语（LipBengal） 创新点：① 用 FST 转写将非拉丁脚本标签映射至共享拉丁字母，消除大词表稀疏问题；② 仅迁移视觉前端，保持解码器与脚本无关；③ 在统一协议下系统性对比迁移策略、Encoder 冻结、学习率调节和预处理对性能的贡献 技术：Visual Efficient Conformer（3D CNN + ResNet-18 前端 + Conformer 编码器）+ CTC 解码 + 3D 视觉前端 + MediaPipe/Face Alignment 视觉预处理 + 文本 FST 转写 + 学习率调度 + Encoder 冻结策略 数据集：LRS2（用于预训练 45,839 条英语视频）、LipBengal（503 词、363,150 条孟加拉语视频）和 LRW-AR（100 词、20,000 条阿拉伯语视频） 比较方法：在完全相同的训练代码、预处理、超参网格和评估指标下进行对照实验；最终模型在 LRW-AR 上达 79.77% 单词准确率（20.23% WER），在 LipBengal 上达 45.83% 单词准确率（54.19% WER），相较于从零训练或仅前端迁移均大幅提升 9–29% 的 WER 局限性：仅做词级闭词分类，未处理句子级解码；Bengali 任务仍保持高误差；数据中性别分布偏向男性（92%），导致性别相关误差分析不可靠；FST 规则仅覆盖现有词表，对方言或新词的泛化能力有限

---

## 719. Learning to Route with Fuzzy Radial Sets for Text-Guided Segmentation

**arXiv ID:** 2612.13987 | [PDF](https://arxiv.org/pdf/2612.13987v1)

**作者:** Srishti Kaushik `[一作]` (IGNOU), Vinay Kumar Verma `[通讯]` (IIT Kanpur)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Biomedical Data` `Convolutional Neural Network` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality` `Computed Tomography`

提出一种基于模糊推理的多模态文本引导肺部感染分割框架RaF Network； 创新点在于：①使用模糊径向路由注意力(FRRA)实现每个视觉标记的软路由；②引入深层状态空间标记混合器(DSTM)自适应文本表示；③设计多模态模糊融合块(MFF)实现不确定性感知的跨模态交互； 技术主要包括：模糊逻辑与径向基函数、线性与局部卷积混合注意力、选择性状态空间网络、ConvNeXt视觉编码器、DINO自监督预训练、跨模态注意力与上采样； 使用了三个公开基准：QaTa-COV19（胸片+报告）、MosMed++（CT+报告）和Kvasir-SEG（胃镜+文本）； 与现有单模态与多模态基线（如LAVT、SLViT、MedSegDiff、EviVLM等）比较，RaF Network在Dice、mIoU指标上均获得最高分，并以最少FLOPs和参数实现最佳效率； 局限性包括：尚未验证跨域泛化能力；模糊原型学习缺乏显式监督；在极端噪声或不完整文本下的鲁棒性仍待进一步提升。

---

## 720. Fooling Sets in Half-Duplex Communication with an Adversary: A Linear Separation and an Upper Bound

**arXiv ID:** 2612.14026 | [PDF](https://arxiv.org/pdf/2612.14026v1)

**作者:** Mikhail Dektiarev `[一作]` `[通讯]`, Mikhail Dektiarev

**关键词:** `Computational Complexity`

本文在半双工通信模型下研究了欺骗集（fooling set）的大小与通信复杂度的关系，并给出了新的线性分离和上界结果。 创新点在于构造了一个总布尔函数族，使得欺骗集大小达到 5^n，证明了 (f)/D(f) 的上界可低于 2/ log₂5，并给出了最小常数 c 的新上下界 [√5, 29/12]。 主要技术包括半双工协议的深度标准化、符号与模式的图论表述、Lovász 正交表示法、Bessel 不等式与张量幂展开，以及冲突图的 Lovász theta 数分析。 未使用实验数据集，研究完全基于理论构造与证明。 通过与以往 5/2 基数、Kuptsov 的 4/ log₂17 等结果比较，本文证明了更优的 29/12 上界和 2/ log₂5 下界，显示了理论上的性能提升。 局限性在于仍未能突破 1/ log₂(29/12) 的下界；对极限值 liminf (f)/D(f) 与 liminf (f)/N¹(f) 的精确值仍有待进一步研究。

---

## 721. Find the Structure, Solve the PDE: Autonomous Reasoning in High Dimensions

**arXiv ID:** 2612.14471 | [PDF](https://arxiv.org/pdf/2612.14471v1)

**作者:** Jianda Du `[一作]` (University of Maryland), Haizhao Yang `[通讯]` (University of Maryland)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Explainability and Interpretability` `Transformer` `Large Language Model` `Agentic AI` `Chain-of-Thought` `Physics Related`

本文通过构建自主推理机制，使大语言模型在无先验解值的前提下自动推导高维PDE的结构表示，随后验证并给出完整解。 创新点在于将结构假设、推导与检验自动化，利用LLM代理完成假设形成、推导结果检验和审核，形成可追溯的研究状态。 技术采用两阶段LLM代理（proposer、reviewer）结合AutoSR的树搜索、符号与数值检验，实现结构化推理与验证。 使用的实验数据集为HardNumerics扩展版，包含34个10–100维PDE实例（包括谱、传输、跳跃、转移概率等）。 对比结果表明，在34例中31例得到精确公式或一维积分，平均耗时约5分钟；与手工解/现有数值基准相比，能够准确恢复解并给出可解释的结构理由。 局限性包括仅单轮循环测试，未充分利用树搜索/复审优势；可能受先验模型记忆影响；对特殊函数（Mathieu）依赖；未验证系数扰动或更高预算下的性能。

---

## 722. PUG: Prior-Guided Anisotropy for Expressive 3D Gaussian Human Avatars

**arXiv ID:** 2612.14184 | [PDF](https://arxiv.org/pdf/2612.14184v1)

**作者:** Zhaoxin Shi `[一作]` (University of Science and Technology of China), Weiming Zhang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Gaussian Splatting` `Image` `Video` `Point Cloud` `Mesh`

提出了 PUG 框架，利用 LBS 变形几何为 3D 高斯人形动画提供姿势相关的方差先验，从而实现多姿态、表情丰富、体态稳定的全身 3D 高斯人形。 创新点在于：①将线性混合皮肤化（LBS）变形算子分解为旋转、尺度、压缩三项先验，形成姿势依赖的方差指引；②使用表面局部坐标系（SLF）对先验进行对齐并阻断梯度耦合；③引入自适应风格编码和层级 LBS 体积，以增强手部与面部的细节控制。 采用 3D 高斯喷射（3DGS）、线性混合皮肤化（LBS）变形、先验驱动的方差建模、表面局部坐标系、残差网络细化、风格 UNet、层级体积查询等技术。 使用 ActorsHQ、THUman4.0 和 AvatarReX 三个同步多视角捕捉数据集进行训练和评估。 与 Animatable Gaussians、D3GA、MMLPHuman、TAVA、PoseVocab、Mesh Avatar 等公开代码基线对比，PUG 在 H-PSNR、SSIM、LPIPS、FID 上取得显著提升，且帧率保持在 8–10 FPS 级别，能够在新姿势、跨身份和单目视频驱动下保持高保真与一致性。 局限性包括：①忽略了权重梯度项 E，可能影响近关节细节；②对角色绑定模板（SMPL-X / MHR）敏感，难以直接迁移至不同骨架；③使用固定拓扑的高斯集合，难以表达松散衣物和大幅变形；④在极端姿态下仍可能出现少量方差失真。

---

## 723. Loom: Leveraging In-situ Smart Speakers for Scalable Neural Floorplan Inference

**arXiv ID:** 2612.14390 | [PDF](https://arxiv.org/pdf/2612.14390v1)

**作者:** Sheng Lyu `[一作]` (University of Hong Kong), Chenshu Wu `[通讯]` (University of Hong Kong)

**关键词:** `Sound` `Generation` `Transformer` `Diffusion model` `Auto Encoder` `Audio` `Image`

利用室内已安装的智能音箱（如 Amazon Echo、Google Home）通过收集被动的声学回波，使用深度学习方法实现房间二维平面图（floorplan）的自动推断。 创新点包括：① 将逆问题转化为物理引导的条件生成任务，使用代理网络（proxy network）提取声学传播信息并约束搜索空间；② 利用用户与设备交互产生的多视角声学观测，实现无需设备移动的多视角空间观测；③ 开发无几何校准的声学自适应管线（geometry‑free acoustic calibration）和多会话推理（multi‑session inference）以消除模拟与真实之间的差距；④ 结合可变形自编码器（VAE）学习几何先验与扩散模型（PG‑LDM）实现结构化的空间生成。 核心技术包括：多任务代理编码器、Transformer 与 U‑Net 架构、可变形自编码器、物理引导的潜在扩散模型（PG‑LDM）、差分声学光线追踪（Acoustic Ray Tracing）以及产品级的多会话产品专家（PoE）融合。 数据集主要有：3D‑FRONT 用于合成带家具的房间；真实室内采样（Polycam + Blender + Mitsuba）用于实测声学和对应平面图；此外还使用了多种公共音频源（LibriSpeech、ESC‑50 等）进行声学刺激。 与 EchoScan、NAF、BatMapper、AIR、AIR‑MV 等基线比较。实验结果显示在有家具的室内房间中，系统在 SSIM（0.83）、Boundary IoU（0.65）和 Chamfer Distance（1.25 m²）上均显著优于所有基线；在无家具、跨场景和真实世界测试中同样取得领先，尤其在无标注的实时部署环境下，SSIM 0.52、Boundary IoU 0.38，明显高于 AIR 与 BatMapper。 局限性包括：只能恢复二维平面平面图，无法获取高度信息；需要用户长时间的被动交互才能收集足够的多视角数据；对极端噪声或多源同时发声的环境仍有一定鲁棒性挑战；模型训练和推断仍依赖外部服务器，尚未实现完全端侧低延迟部署。

---

## 724. MoLaW: Motion-Aligned Laplace-Pole Memory with Wavelet Refinement for All-in-One Video Restoration

**arXiv ID:** 2612.15315 | [PDF](https://arxiv.org/pdf/2612.15315v1)

**作者:** Zhuodong Jiang `[一作]` (University of Bristol), Nantheera Anantrasirichai `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Optical Flow` `Ordinary Differential Equation` `Video`

提出一种全流程视频修复框架 MoLaW，通过运动对齐的 Laplace‑极点记忆与小波域细节补偿，实现多种未知、混合、随时间变化失真的视频恢复。 创新点包括：① 用强制传输‑反应方程描述运动对齐的隐状态演化，利用全局学习的稳定复数 Laplace 极点实现多尺度、振荡的记忆更新；② 在小波域对细节子带进行子带/帧条件的极点混合读取，适配不同尺度和方向的纹理恢复；③ 通过内容与对齐可靠性门控，选择性保留与读取记忆，抑制误差传播。 核心技术：状态空间建模（Laplace 极点）、复数模态演化、双向光流对齐与可变形卷积、门控记忆写读、帧/子带条件化极点混合、双尺度小波分析/合成、全局可学习参数、深度可训练的多分支网络。 数据集：① 构造的配对视频集（低照度、雨、雾、雪），结合 BVI‑RLV、RainMotion、REVIDE、KITTI‑snow 并加入时间变化噪声、模糊、压缩；② 真实世界无配对视频集 VideoLQ 与 OceanXplore（海底场景）。 与 15 种基线（图像修复、传统视频修复、AVR 典型模型）在 PSNR/SSIM/LPIPS、时间一致性 (WE, tLPIPS) 及无参考指标（NIQE, MUSIQ, CLIP‑IQA, DOVER）进行对比。MoLaW 在低照度场景提高 3.54 dB PSNR，整体 WE 降低 26.9%，在 VideoLQ、OceanXplore 上在 MUSIQ、CLIP‑IQA、DOVER 上排名前列，整体性能显著优于所有基线。 局限性：① 极点参数为全局共享，无法根据帧级失真动态自适应；② 复杂的多模态结构与门控增加模型开销，推理速度相对较慢；③ 在极端多重失真或高噪声场景下仍可能出现细节模糊或残留误差。

---

## 725. Double Take: Verifiable Perception Data and Multi-Turn GRPO for Visual Self-Reflection

**arXiv ID:** 2612.14444 | [PDF](https://arxiv.org/pdf/2612.14444v1)

**作者:** Kuntal Kokate `[一作]` `[通讯]` (University of California, San Diego), Kuntal Kokate (University of California, San Diego)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Reinforcement Learning` `Prompt Engineering` `Multimodality`

构建了一个包含9,000道可验证的视觉感知问题的数据集，并在Qwen2.5‑VL‑7B‑Instruct上训练了可自我批判与修正的多轮RL模型； 首次将单轮与多轮GRPO（Group Relative Policy Optimization）方法应用于视觉语言模型的自我修正，并通过专门设计的奖励机制实现对答案、批判与修正步骤的统一训练； 使用了GRPO强化学习框架、LoRA适配器、KL正则、奖励分头（回答与反馈）以及vLLM并行推理等技术； 主要数据集包括8个公开视觉感知数据集（PixMo-Count、SPair‑71k、FunKPoint、ArtBench‑10、NIGHTS、HPatches、MID、COCO）构成的9,000题库，以及FIRE‑100K学生‑教师对话与LVLM‑NLF、VQA等增广数据； 与基线模型相比，单轮GRPO将BLINK宏观准确率从60.3%提升至64.0%（+3.7%），在已训练的9种任务类型上提升5.2%；多轮GRPO未能进一步提升，最终准确率仍低于单轮GRPO和基线；在7/8个通用基准上误差≤1.3%； 局限性包括：多轮模型的首轮回答性能低，导致整体准确率低；奖励设计导致修正步骤多为重新标记而非真正纠错；缺乏多重种子与多模型验证，评测集可能偏置；部分任务的近似重复过滤和格式检查对结果影响不一；

---

## 726. A $N\log^2 N$ Radiosity Method for Global Illumination with Provably Convergent Negative-Light Occlusion

**arXiv ID:** 2612.14693 | [PDF](https://arxiv.org/pdf/2612.14693v1)

**作者:** Tim Griesbach `[一作]` (University of Bonn), Carsten Burstedde `[通讯]` (University of Bonn)

**关键词:** `Graphics` `Computational Efficiency` `Optimization` `Mesh`

提出两种确定性算法，利用负光遮挡实现可调误差的辐射方程求解。 创新点在于将负光遮挡作为显式几何表示，并提供误差可调的量化界限；第二种方法通过QMC积分的误差估计实现确定性收敛。 使用快速多极方法（FMM）、自适应交叉逼近、递归八叉树搜索和准蒙特卡罗积分。 在含遮挡的场景、具有解析解的场景以及复杂真实场景上进行实验。 与传统方法相比，算法在相同精度下实现了更低的复杂度（N^{3/2}log^2 N 到 N log^2 N）和更短的运行时间，误差符合理论预测。 对网格和几何形状的正则性有一定要求，且负光遮挡近似在极端遮挡或非漫射表面上可能失效。

---

## 727. Applying Reinforcement Learning to Fast Matrix Multiplication via Flip Graphs

**arXiv ID:** 2612.14593 | [PDF](https://arxiv.org/pdf/2612.14593v1)

**作者:** Haoshuo Fu `[一作]`, Masood S. Mortazavi `[通讯]`

**关键词:** `Machine Learning` `Transformer` `Graph Neural Network` `Reinforcement Learning` `Supervised Fine-Tuning` `Graph`

本文通过训练决策Transformer来在矩阵乘法张量的flip图上搜索，发现并验证了新的乘法秩降低方案。 创新点在于将强化学习的回报到达（RTG）信号与决策Transformer结合，利用从T2,2,2随机游走获得的高质量轨迹进行监督学习，实现零样本迁移到更大尺寸的矩阵乘法。 使用的技术包括flip图、图神经网络（Relational GCN）进行状态编码、决策Transformer、RoPE与滑动窗口KV-cache、回报到达奖励信号以及去除撤销动作的掩码。 数据集仅由从T2,2,2张量的随机游走中采集的513条轨迹组成，全部用于模型训练。 与纯随机游走、加权随机游走以及AlphaTensor等方法比较，实验表明在T2,3,3、T2,3,4、T3,3,3等更大格式中，决策Transformer在步数和平均秩降低方面显著优于基线。 限制在于模型仅在222格式数据上训练，线上训练或更大格式可能进一步提升；性能对随机种子和训练 epoch 敏感；迁移到更高秩或更大尺寸的通用性仍待验证。

---

## 728. CompassRAG: Navigating Multi-Turn GraphRAG with Dynamic Evidence Memory and Retrieval

**arXiv ID:** 2612.14996 | [PDF](https://arxiv.org/pdf/2612.14996v1)

**作者:** Yucan Guo `[一作]` (State Key Laboratory of AI Safety), Xueqi Cheng `[通讯]` (State Key Laboratory of AI Safety)

**关键词:** `Computation and Language` `Retrieval` `Graph Neural Network` `Retrieval-Augmented Generation` `Large Language Model` `Graph` `Text`

提出了CompassRAG框架，在多轮图检索增强生成中引入动态证据图和查询感知检索来提升多跳推理。 通过动态证据图记录源链接事实并使用记忆折叠压缩历史，同时在检索时对图边权进行查询感知加权，使检索适应不断变化的推理需求。 利用OpenIE抽取关系图、PPR进行查询感知传播、记忆折叠策略以及LLM推理循环。 在MuSiQue、2WikiMultiHopQA和HotpotQA三个多跳问答基准上进行实验。 与单轮与多轮GraphRAG以及RAG基线对比，CompassRAG在EM和F1上平均提升约3.2 EM点和2.9 F1点，且在不同折叠策略下保持稳定。 依赖图结构质量，OpenIE抽取的事实可能不完整；并且作为无学习策略，未结合强化学习进一步优化检索与推理决策。

---

## 729. FlashVLA: Wiener-Gated Asynchronous Event-VLA for High-Speed, Extreme Low-Light, and 3D Dynamic Manipulation

**arXiv ID:** 2612.14717 | [PDF](https://arxiv.org/pdf/2612.14717v1)

**作者:** Zizhe Wang `[一作]` (AstroUp Lab), Jianing Li `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Optical Flow` `Multimodality` `Time Series`

设计并实现了 FlashVLA，一种异步事件-视觉-语言-动作模型，解决高速度、低光与闪烁照明下的机器人抓取与交互任务。 创新点包括：① 无阈值线性辐射 Wiener 可靠性门控，② 5‑bin 事件体素与事件锚定残差融合，③ 去除姿态因果混淆的流匹配专家，④ 10 Hz 视觉‑语言缓存 + 50 Hz 事件的双速异步控制，⑤ 三线 Action‑Chunk Glide TG‑CMR 用于闪烁抑制。 技术方案涵盖：事件摄像机 5‑bin voxel、SigLIP/CLIP 视觉‑语言骨干、AdaLN time‑only、流匹配动作专家、Wiener 可靠性门、三线 TG‑CMR、双速异步推理、数据增强（RGB 随机衰减/噪声）和自校准门控。 使用的基准数据集为 500 Hz MuJoCo Franka FR3 仿真环境与 EVK4 事件摄像机模拟数据，构建四个基准轨道（Track A–D）共计约 4000 次实验，并分别使用 SigLIP‑B/16 与 CLIP‑ViT‑B/16 两种预训练 VLM。 与 RGB‑Only、RGB‑History、PUMA（RGB+Flow）、E‑VLA Adapter、Event‑Only、No‑Gate Fusion 等基线在相同仿真数据集上对比；FlashVLA 在 Track A 达到 92.4% 成功率，Track B 93.3%，Track C 92%（闪烁恢复），Track D 66.7%，在成功率、语义准确率与低光/高速下的鲁棒性上均比基线提升 30–70% 甚至 100%。 局限性：仅在 4‑DoF、MuJoCo 500 Hz 模拟环境验证；未在 6‑DoF 开放世界环境或真实 FR3+EVK4 硬件上完整验证；对未知材质、极低对比度、细长物体仍存在性能下降；需要更强域随机化和多尺度编码器以提升泛化能力。

---

## 730. Four-Boundary Assurance for Authorization Compilation Across Data Platforms

**arXiv ID:** 2612.14398 | [PDF](https://arxiv.org/pdf/2612.14398v1)

**作者:** Chunhui Shi `[一作]` `[通讯]` (Avitam Lab), Chunhui Shi (Avitam Lab)

**关键词:** `Software Engineering` `Safty and Privacy` `Text` `Tabular`

本论文提出了一种四边界保障（Four‑Boundary Assurance）体系，旨在确保在多种数据平台上编译并部署 Cedar 授权策略后，最终执行决策与原始策略保持一致。该体系通过定义决策合同（Decision Contract）并分别验证源语义、目标模型、运行评估器以及已部署状态的等价性，构建了可独立失效的四个检查点。 创新点包括：① 将单一决策合同与四个可独立 falsifiable 的边界关联，形成完整的保证链；② 在 Lean 证明助手中实现了对源 AST、目标模型和决策合同的自动化验证；③ 引入了决策合同与已部署状态的 canonical read‑back 对比，以检测生命周期衰变；④ 通过 165 例 mutation 组合与 14 例 decay 向量对体系进行系统性验证，提供了公开的 fault 样本和 decay 注册表。 所用技术主要有：Lean theorem prover（用于形式化语义、验证与证明）；Rust 语言编写的 Cedar 文本‑AST 解析器和编译器（负责生成决策合同、目标状态与证书）；差分测试（Differential Testing）与请求生成器（针对目标评估器）；canonical read‑back 与扫描机制（用于比对已部署状态与合同）；以及基于 mutation testing 的完整性评估。 实验数据集包含：① 226 条 CedarBench 场景（用于片段覆盖评估）；② 7,600 条 fuzz 生成的 Cedar 策略文件（评估片段可接受性）；③ 12 个公开 IaC 仓库的授权声明（分析声明形态）；④ 为五个目标平台（Apache Ranger、PostgreSQL、Unity Catalog、Snowflake、Databricks）构造的声明式授权集，涵盖 500 名用户、200 张表、2 种操作等；⑤ 122,880 条自动生成的请求与 157 条注入故障案例（用于故障检测与演练）。 比较方法：对每条请求和每个已部署状态，分别与决策合同做等价比较，检验四个边界；在差分测试阶段，将目标平台的实际决策与合同决策逐请求比对；在 decay 评估阶段，执行生命周期操作后读取已部署状态并与合同对齐。性能方面：在 10,000 条源策略（约 2,500 条目标策略）下，编译时间约 1 秒，Lean 检查约 3 秒，完整验证链约 8 秒；在 200,000 条决策合同下，枚举与编译约 358 秒；请求生成与差分测试在 122k 请求级别几秒内完成，故障检测率 100%，所有注入错误被捕获；衰变检测能在一次扫描内恢复到合同一致状态。 限制包括：① 只支持 Cedar 的静态/条件两块子语言，无法覆盖复杂条件、递归资源或类型范围；② 需要在编译时冻结身份快照，任何身份或成员变更都须重新编译；③ 仅对声明的请求空间做完整覆盖，超出范围的决策无法检测；④ 目标模型只覆盖表级授权和部分行级策略，无法涵盖列 ACL、权限继承等路径；⑤ canonical read‑back 依赖目标平台的导出接口，若接口缺失或不完整则会漏判；⑥ 处理仅限单表或单用户的场景，尚未对大规模多租户场景做实测。

---

## 731. Beyond Mask Confidence: Independent Multimodal Verification for Language-Grounded Segmentation

**arXiv ID:** 2612.13964 | [PDF](https://arxiv.org/pdf/2612.13964v1)

**作者:** Parsa Esmaeilkhani `[一作]` (Temple University), Longin Jan Latecki `[通讯]` (Temple University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Image` `Text`

提出了一种独立的多模态大语言模型审计器，用于在没有真值和生成器内部信息的情况下评估语言指向的分割掩码的质量。 创新点在于：①训练专门的审计器而非依赖生成器自带置信度；②引入来自模型注意力的PMass grounding信号作为显式先验提升验证准确度；③展示审计器在跨生成器、跨数据集及下游代理任务中的泛化与提升。 使用的技术包括：LoRA微调的Qwen2.5‑VL‑7B‑Instruct多模态LLM，注意力权重提取计算PMass，生成式下一词预测任务训练IoU估计，评估指标为MAE、Pearson、宏F1、AUROC等。 使用的数据集：RefCOCO（训练/验证）、ReasonSeg、ConverSeg、X‑SAM和LISA生成的掩码、EPIC‑KITCHENS VISOR手‑物体接触任务、InstanceBench同类实例选择。 与基线（生成器原生置信度、PMass、CLIP相似度、零样本Qwen2.5‑VL/Gemma‑4、监督CLIP回归器）比较，审计器在同域、跨生成器、跨数据集的宏F1分别提升约0.18‑0.25，AUROC也高于所有基线；在SpatialClaw任务中成功率从39.8%提升至47.4%。 局限性包括：依赖于预训练LLM的推理速度较慢，审计器在极端错误（如完全错误对象）时仍可能误判；对极度模糊或复杂表达的鲁棒性未充分验证；以及在大规模部署时对计算资源和延迟的影响。

---

## 732. Adaptive Zone Barrier Lyapunov for USV Motion Constraint with Uncertain Control Gain

**arXiv ID:** 2612.13734 | [PDF](https://arxiv.org/pdf/2612.13734v1)

**作者:** Xiaoling Liang `[一作]` (National University of Singapore), Shuzhi Sam Ge `[通讯]` (National University of Singapore)

**通讯引用:** 65071 | [OpenAlex ID](https://openalex.org/A5008501506)

**关键词:** `Information Theory` `Robotic Intelligence` `Ordinary Differential Equation` `Time Series` `Tabular`

开发了自适应区域屏障Lyapunov控制框架（AZBLC），用于在不确定控制方向下的无人水面艇（USV）动态定位与轨迹跟踪。 创新点在于将区间屏障Lyapunov函数（zBLF）与自适应控制相结合，构造软硬约束分区，实现能量感知间歇激活；同时给出严格闭环有界性与约束不变性的理论证明，显著降低能耗与控制力度。 使用技术包括：zBLF 设计、严格反馈型自适应控制、参数估计与 σ-修正、分层 backstepping、Lyapunov 分析、能耗计算与仿真验证。 使用的数据集为仿真产生的多频环境扰动（d(t)）和预设参考轨迹，全部在 MATLAB R2025a 中实现，无真实海洋实验数据。 通过与传统 BLF 控制和 FTSMC（有限时滑模控制）进行对比，AZBLC 在保证约束满足的前提下，能耗降低约 96%，控制激活次数显著减少，轨迹跟踪误差更小，鲁棒性更强。 局限性包括：对输入效能下限做了保守假设，极端扰动或失效情况下约束不再严格保证；缺乏饱和、参数漂移的完整考虑；需进一步在硬件在环或现场实验中验证。

---

## 733. OmniHMR: Non-parametric Human Mesh Recovery across Ages and Anatomies

**arXiv ID:** 2612.13981 | [PDF](https://arxiv.org/pdf/2612.13981v1)

**作者:** Agelos Kratimenos `[一作]` (University of Pennsylvania), Kostas Daniilidis `[通讯]` (University of Pennsylvania)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Supervised Fine-Tuning` `Image` `Mesh`

本文提出了一种单图像人类网格恢复方法，直接预测 595 个顶点的 3D 位置，而不是回归预定义的人体模型参数，能够同时处理婴幼儿、儿童、成年人以及缺失四肢的人体。 创新点包括：①使用共享顶点表示，支持多种年龄和解剖结构的监督；②缺失四肢通过省略对应顶点来表示，允许四肢在任意位置结束；③通过重新拟合儿童注释、合成人工婴幼儿/儿童图像以及模拟截肢数据来扩充训练集；④采用高度平衡采样策略，确保不同身高范围都有足够样本。 技术细节：Stage 1 用 Sapiens2 Transformer 在图像上生成 595 个顶点热图并定位 2D 位置；Stage 2 用 Transformer 对 2D 位置、置信度、相对位置和图像特征进行 3D 提升，输出顶点坐标并定位相机平移；使用固定的 barycentric 映射将 SMPL/SMIL/SMPL‑X 等不同模型的标注映射到同一顶点空间；损失包括顶点 L1、关节 L1、拉普拉斯、边长和法向正则化；年龄筛选采用 Qwen3‑VL‑8B 与 MiVOLO，儿童重新拟合使用 kid‑template。 主要数据集：SMIL（婴儿）、SMPL（儿童）、SMPL‑X（成人）顶点标注；真实图像数据集包括 BEDLAM、AGORA、Anny‑One、LDPose、Relative Human、Mini‑RGBD、CMU Panoptic、SyRIP、3DPW、EMDB、RICH、LimbLoss、RSP3D；合成数据包括自行渲染的婴幼儿与儿童图像；通过重新拟合儿童实例以及模拟截肢来补充训练数据。 与多种基线（SAM 3D Body、BEV、AionHMR、Multi‑HMR+Anny、NLF 等）在婴幼儿、儿童、成人和截肢四种人群上进行对比。实验结果显示：婴儿 MPJPE 仅 16 mm（基线 >200 mm）；儿童 MPJPE 80 mm（基线 101–206 mm）；截肢检测率 arm 98%、leg 100%；成人 MPJPE 与 SAM 3D Body 接近或略优。整体表现显示该方法在各人群上均具竞争力。 局限性：仍依赖由成人扫描得到的参数化模型进行顶点映射，导致对极端短身或使用移动辅助设备者的建模不足；缺失四肢检测仍依赖热图与阈值，可能在复杂遮挡下误检；需要先验的边框和相机内参，无法完全无监督；最后，训练数据虽覆盖更广，但仍缺乏足够真实的多姿势婴幼儿与儿童 3D 注释。

---

## 734. Scorer-Constrained Residual Feature Adaptation for LiDAR Out-of-Distribution Detection

**arXiv ID:** 2612.15134 | [PDF](https://arxiv.org/pdf/2612.15134v1)

**作者:** Yuxing Liu `[一作]` (Beijing University of Chemical Technology), Yong Liu `[通讯]` (Beijing University of Chemical Technology)

**关键词:** `Machine Learning` `Anomaly Detection` `Autonomous Driving` `Convolutional Neural Network` `Point Cloud`

提出 Residual Feature Adaptation（RFA）框架，在冻结 LiDAR 分割模型的骨干、语义头和 OOD scorer 的前提下，仅通过零初始化的特征残差和多尺度 Context Adapter 对 OOD 进行轻量化适配。 采用 scorer‑constrained 设计，保持 OOD scorer 固定，仅在其输入注入零初始化残差；结合 Debiased Outlier Exposure 以消除空间与属性偏差，二者共同实现了在不破坏语义预测的前提下显著提升 OOD 检测。 使用稀疏卷积、并行扩张稀疏卷积的 Context Adapter、Perlin 伪随机表面变形、范围感知放置与距离缩放、反射强度重采样、零初始化残差正则化以及 ID/OOD 对齐的损失约束。 在 STU（真实 LiDAR 异常分割基准）上训练与评估，同时在 SemanticKITTI‑OOD（合成 OOD 插入）上检验跨域泛化。 与 NDP、LIDO 等现有 OOD 检测基线对比，RFA 在 STU 上将 NDP 的 FPR@95 从 3.30% 降至 1.85%，LIDO 的 FPR@95 从 34.29% 降至 22.87%，并在 SemanticKITTI‑OOD 上同样取得最优 FPR 与 AP，参数增量仅 0.27–0.35M，保持实时性能。 依赖合成 OOD 训练，真实世界 OOD 表现仍需进一步验证；适配仅在冻结的骨干上进行，可能受限于原模型特征表达；长距离稀疏区域仍存在一定误检。

---

## 735. Intent-Driven Strength Optimization of FDM Printed Parts Using Experimental Data and Machine Learning

**arXiv ID:** 2612.14877 | [PDF](https://arxiv.org/pdf/2612.14877v1)

**作者:** Namai Chandra `[一作]` (Netaji Subhas University of Technology), Khojeshwar Sharma `[通讯]` (Netaji Subhas University of Technology)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Transformer` `Tabular`

本文通过实验测量PLA、PETG、ABS三种材料的FDM打印梁在不同填充密度、壁数、填充图案与层高下的三点弯曲强度，构建了一个包含772条记录的扩展数据集，并训练了一个Transformer前向代理IntentNet，实现了基于目标载荷的逆向参数推荐。 创新点在于（1）提出了对弯曲响应进行材料参考强度归一化的无量纲指标，便于跨材料、跨配置比较；（2）将实验数据与机器学习结合，构建可解释的逆向搜索模块；（3）在Cura等切片器中实现实时载荷目标到切片参数的映射。 主要技术包括三点弯曲实验、数据增强与插值、Transformer（含注意力融合与残差块）前向模型、Monte Carlo Dropout用于预测不确定性、基于预测DR与材料估计的逆向搜索算法。 使用了128条实验平均值（双样本），通过插值与增强扩展至772条记录，包含PLA/PETG/ABS三种材料、5-100%填充、2/4/6壁、0.12/0.16/0.20/0.24 mm层高、Honeycomb/Triangle填充图案等组合。 与线性SVR、RBF-SVR、随机森林和MLP基线对比，IntentNet在记录级随机拆分的测试集上实现DR MAPE 1.69%、R² 0.9952，平均绝对负载误差仅14.66 N，显示出显著优于传统基线的预测精度。 局限性包括（1）评估基于记录级拆分，未检验对未见物理配置的泛化；（2）扩展数据集部分来自插值，可能缺乏实验真实度；（3）仅验证了平面打印矩形梁，缺乏对不同形状、尺寸及切片器的通用性验证。

---

## 736. Xing-Audio Technical Report

**arXiv ID:** 2612.14389 | [PDF](https://arxiv.org/pdf/2612.14389v1)

**作者:** Yidan Cao `[一作]` (Xingchen AGI Lab), Xuechao Zhu `[通讯]` (Xingchen AGI Lab)

**关键词:** `Sound` `Recognition` `Generation` `Transformer` `Large Language Model` `Reinforcement Learning` `Mixture of Experts` `Audio` `Text` `Benchmark`

构建了 Xing‑Audio 开源语音技术栈，涵盖分布式数据管道、1.965M 小时的多方言语料、专用模型（DialectASR、NVVASR、UniFE、REAL‑Judge）以及可直接使用的 ASR 与 TTS 接口。 创新点在于（1）通过多级并行与错误恢复实现大规模高质量语音数据生产；（2）集成多任务注释模型，实现在识别中同时输出方言标签、非语言声学事件和结构化转录；（3）提出 TELEVAL、GSREval 和 REAL‑Judge 等评估框架，超越传统 WER/ CER，量化对话适应性、语义重构与表达偏好；（4）将语音前端统一为可同时完成恢复与目标说话人提取的 UniFE，提升嘈杂环境下的语音质量。 采用分布式 Redis 调度、多级并行推理、VLLM/ tensor/ data parallel、FireRedASR2‑AED 微调、MoE+CTC 适配器、LLM 生成、WavLM+频谱双流编码、LALM、强化学习（GRPO）等技术。 使用 1.965M 小时的处理后语料（包括 465k 小方言、1M 普通话、500k 英语）以及 40k 语音交互样本、GSREval 的会议转录与方言翻译数据、公开基准 GigaSpeechBench、WenetSpeech、KeSpeech、ChinaVoices 等。 对比方法包括：DialectASR 在 GigaSpeechBench 与 WenetSpeech 上取得最低 CER（24.85%/12.52%），NVVASR 在四大基准上获得平均分 64.46，REAL‑Judge 在 REAL‑Eval‑Standard 与 Fine 上分别达到 84.43% 与 65.36% 的偏好预测准确率，Xing‑Audio 4.0 ASR API 与行业 API 在普通话、英语与电话语音上表现相当或更优，尤其在内部电话数据上显著领先。 局限性包括：数据集仍存在方言分布不均与标注不完整问题，混合普通话/方言、重叠说话人与极端噪声环境仍难以完全覆盖；模型规模大、推理延迟高，需进一步优化；TTS 可控性与跨方言生成仍在开发中；评估框架虽丰富但覆盖面有限，需更多人类主观验证。

---

## 737. RGB Anchors, Event Updates: High-Rate Streaming Metric Depth with Geometry Foundation Models

**arXiv ID:** 2612.14208 | [PDF](https://arxiv.org/pdf/2612.14208v1)

**作者:** Tianbo Liu `[一作]` (University of Hong Kong), Xiaojun Qi `[通讯]` (University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Autonomous Driving` `Robotic Intelligence` `Convolutional Neural Network` `Recurrent Neural Network` `Supervised Fine-Tuning` `Image` `Video` `Multimodality` `Sequential`

提出一种统一的RGB‑事件框架，用预训练的RGB基础模型保持绝对几何，并通过事件实现连续空间补偿与时间更新； 创新点在于（1）SlowPath在RGB关键帧上构建几何锚点并用事件残差进行空间补偿；（2）FastPath以递归方式仅用事件在RGB帧间更新锚点；（3）两条路径共享同一度量解码器，统一空间修正与时序演化；（4）引入事件归一化、时间FiLM与跨速率一致性，支持异构摄像头与可配置查询速率； 使用的技术包括：RGB预训练基础网络FoundationGeo、DyFN稳定化特征、事件多尺度编码、FiLM门控残差、ConvGRU递归更新、共享度量解码器、端点特征监督与一致性损失； 在三个多模态数据集上训练并评估：DSEC（驾驶）、M3ED（户外机器人）、EventKitchen（室内人机交互）； 与RAMNet、CFRNet、HAFUNet等基线进行对比，单一检查点在AbsRel、RMSE、δ1上均优于所有数据集的专门化专家模型；在快速更新（1/10间隔）和随机分段更新下，FastPath的AbsRel显著低于基线；在RGB降质测试中，事件补偿可将AbsRel降低18.3%； 局限性包括：依赖预训练RGB模型的几何先验，若该先验与新场景差异大可能表现不佳；事件数据需预处理与归一化，极端光照或噪声场景仍可能导致误补偿；模型在极低帧率下对事件的依赖程度不明；

---

## 738. Knack: Sample-Efficient On-the-Job Learning for Fixed-Option and Ranking Tasks

**arXiv ID:** 2612.14239 | [PDF](https://arxiv.org/pdf/2612.14239v1)

**作者:** Khalid Shaikh `[一作]` `[通讯]` (Apple), Khalid Shaikh (Apple)

**关键词:** `Machine Learning` `Retrieval` `Knowledge Distillation` `Transformer` `Large Language Model` `Text` `Multimodality` `Benchmark`

在零标签在线学习场景下，构建了一种0.8B小型语言模型Qwen3.5-0.8B，能够在单通道、单次前向推理中完成分类、标签与检索重排序任务，同时通过离线选项库与动态教师查询实现自我训练； 核心创新在于：1）单循环统一三种任务的推理与学习；2）使用离线层级缓存的选项库与无须重新编码的上下文化器，实现单通道高吞吐；3）自适应、基于位桶的教师查询与基于前向KL与列表式重拟合的无标签蒸馏；4）在不需要人工标签的情况下，在一轮推理中快速接近或超越更大规模教师模型。 技术手段包括：离线预编码选项银行（冻结前层），单通道上下文化器（对齐缓存状态），单向字母读取式评分，前向KL蒸馏 + 列表式重拟合，shift‑aware 的动态教师查询策略（token bucket + 适应曲线）。 实验使用了多语言的kf.lang19.n标注集（涵盖分类/标记/检索），以及多语言检索基准（BEIR、MS MARCO、HotpotQA等）。 与MoE、教师模型（27B Qwen3.8、4B Qwen3‑Reranker）、基准蒸馏和传统检索+密集模型对比，Qwen3.5‑0.8B 在单 GPU 通过 sf.knack.dps 产生的 docs/s 远超前沿 MoE，且在所有 kf.lang19.n 任务上平均性能接近或超过27B教师；在检索重排序任务中，达到 rrq4b.bm25.knack.mean 与 rrq4b.rrf.knack.mean 的前沿水平。 局限性包括：1）受教师质量限制，难以突破教师的知识与推理边界；2）短列表上限导致对低概率选项无法恢复；3）单词级字母读取器固定 slates，无法处理大规模候选集；4）对外部记忆与动态计算的进一步扩展仍有待探索；5）实验仅针对公开基准，缺乏对生成式任务的验证。

---

## 739. From Appearance to Motion: A Confound-Aware, Pose-Based Framework for Front-Foot No-Ball Detection in Grassroots Cricket

**arXiv ID:** 2612.13816 | [PDF](https://arxiv.org/pdf/2612.13816v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 740. JSIR: A Reversible Intermediate Representation for JavaScript Analysis and Transformation

**arXiv ID:** 2612.14022 | [PDF](https://arxiv.org/pdf/2612.14022v1)

**作者:** Zhixun Tan `[一作]` (Google), Jacques Pienaar `[通讯]` (Google)

**关键词:** `Programming Languages` `Large Language Model` `Text`

本工作提出了一个可逆的 JavaScript 中间表示（jsir），能够在保持 AST 结构的同时支持 SSA 与基于区域的控制流，使得程序能够在进行数据流分析后无损地回译为可读源代码；同时构建了基于 MLIR 的流感知、条件化数据流分析框架，并实现了结合动态执行的常量传播，用于高效去混淆与 Hermes 字节码反编译； 创新点在于：1）设计了一种区域化的 MLIR 方言，实现了几乎一一对应的 AST ↔ IR 关系，保留了源代码结构与注释；2）提供了可在同一分析中同时维护稀疏与稠密 lattice 状态的分析 API；3）通过在固定点分析期间嵌入 QuickJS 执行 decoder 函数，实现了动态与静态相结合的常量传播，显著提升了去混淆效果； 主要技术包括 MLIR 方言与 SSA 变换、基于区域的控制流建模、MLIR 数据流分析框架、QuickJS 嵌入式执行、LLM 辅助的预言子（prelude）识别、AST‑IR‑AST 的可逆转换、以及针对 Hermes 字节码的多阶段 IR 迁移； 实验使用了 37,314 个真实世界的 JavaScript 文件，包含 1,703 个顶级站点脚本、32,686 个 npm 包、1,000 个自定义混淆样本、592 个 Test262 合规测试与 1,333 个 Closure Library 模块； 与基线工具比较，jsir 的 AST↔IR 复原率达到 99.99%，在去混淆实验中，常量传播+动态执行恢复 99% 的隐藏常量，远优于 Restringer 的 47%；性能方面，解析+作用域构建占总时长 89.3%，纯 MLIR 低层转换仅占 3.84%，整个回译平均 20.5 ms/文件，吞吐量约 0.43 MB/s，优于 Closure Compiler； 局限性包括：符号解析仍以 Babel 作用域表为基础，缺乏完整的第一类符号表；仅支持纯 JavaScript（不覆盖 TypeScript/JSX）；对动态生成代码、反射、未知对象属性的精度有限；在极端恶意预言子（prelude）下，Sandbox 仍需依赖时间/内存阈值；以及对跨闭包写入的精确跟踪尚未实现。

---

## 741. CATCH: Counterfactual Assessment of Trajectory Context Handling for Long-Horizon Agents

**arXiv ID:** 2612.15367 | [PDF](https://arxiv.org/pdf/2612.15367v1)

**作者:** Jinhao Chen `[一作]` (Beihang University), Tianyu Wo `[通讯]` (Beihang University)

**关键词:** `Artificial Intelligence` `Benchmark` `Robotic Intelligence` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Sequential`

开发了CATCH-Bench，一个基于对抗式推断的长时序记忆评估基准，用来测试在晚期查询前已决定的上下文管理路径是否能保留必要的多事件状态以完成后续动作。 ① 引入单一成员对照对，要求不同变体的状态与动作不同；② 以访问合同为维度分层诊断三阶段失败；③ 将状态与动作分离，明确判定记忆可用性、检索有效性和可执行性。 采用大型语言模型Terra作为后端执行器，结合压缩、检索（BM25、BGE‑M3、Terra单/多查询）、索引与持久内存等四类上下文管理路由；使用精确计分规则和Bootstrap置信区间进行评估。 通过对 222 条未使用的代理轨迹（source-native）和 95 条经过冻结变换的轨迹（Fresh Semantic‑Hard）构建 160 对长度匹配的对抗样本，覆盖 8 种关系族、3 个时间长度（32K/64K/128K）与 4 至 6 事件。 将十四种路由按访问 envelope（pre‑probe、post‑probe、hybrid）进行对比，计算对抗组合成功率 PCS；在 source-native 上 raw‑history 方案达到 81–99%，pre‑probe 仅 0–26%，Hybrid 21–53%；Fresh split 下 Lexical/BGE‑M3 仅 14–21%，单查询 Terra 约 86%，结构化状态等低于 25%，表明访问契约对性能影响显著。 评估仅考虑冻结的访问契约与 Terra 后端；未探究隐私、授权、实时侧效、可解释性或多模型适配；对摘要、非词面检索等内部失败缺乏完整可追踪；结果受拆分源与收集时间差异影响。

---

## 742. What You Type Is What Leaks: Privacy in Federated Training of GUI Agents

**arXiv ID:** 2612.15112 | [PDF](https://arxiv.org/pdf/2612.15112v1)

**作者:** Qijia Chen `[一作]` (University of Helsinki), Giulio Jacucci `[通讯]` (University of Helsinki)

**关键词:** `Cryptography and Security` `Federated Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Vision Language Model` `Text` `Multimodality`

本文对在联邦学习中训练图形用户界面（GUI）代理时的隐私泄露进行了系统评估，探究了哪些信息被模型记忆、哪些参与者能读取，并提出了基于公共模型的客户端规则来消除对键入文本的泄露。 创新点在于：①首次量化联邦训练下GUI代理只记忆用户键入的文本而非屏幕内容；②揭示服务器可通过单行梯度或回放获取输入；③提出两条简单规则（Loss‑Only Masking和Placeholder）在不显著影响性能的前提下，几乎消除键入文本的泄露。 使用的技术包括：联邦平均（FedAvg）和FedSGD；梯度反演与单行梯度攻击；公共模型q用于识别低概率token；差分隐私（记录级DP‑SGD）与安全聚合；以及对模型梯度、秘密排名和步骤成功率的量化评估。 实验数据集包括FedGUI跨平台拆分（AndroidControl、GUIAct‑Web、AgentSynth），FingerTip 20K真实用户日志（83人），以及两种视觉‑语言基座模型Qwen3‑VL‑8B‑Instruct与Molmo2‑O‑7B。 评估方法：对秘密在本地、联邦和梯度级别的排名、log‑prob增益以及步骤成功率进行量化；对比无防御与防御（Rule 1/Rule 2、DP‑SGD）下的性能。结果显示：Rule 1/Rule 2在联邦训练中几乎不降低步骤成功率（<1点差异），DP‑SGD导致约13点性能损失；服务器攻击能在一次通行率约20%的范围内恢复秘密。 局限性：实验仅覆盖9–99名活跃客户端；仅考虑动作‑仅监督；只测试两种基座模型；依赖公共模型进行token识别；未对恶意服务器或模型重放攻击做完整评估；并未提供完整的差分隐私保证，仅针对键入文本进行泄露抑制。

---

## 743. Decoupling Preconditioning from Prioritization: Covariance-Aligned Flow Matching for Representation Autoencoders

**arXiv ID:** 2612.14441 | [PDF](https://arxiv.org/pdf/2612.14441v1)

**作者:** Yifei Zhu `[一作]` (Tohoku University), Yoshifumi Kitamura `[通讯]` (Tohoku University)

**关键词:** `Machine Learning` `Generation` `Representation Learning` `Transformer` `Diffusion model` `Auto Encoder` `Flow-based Model` `Image`

本文对表示自编码器扩散模型的潜在空间进行形状（预条件化与优先化）分离研究，并提出 CovAlign 的协方差对齐流匹配技术，以提升生成质量。 创新点在于将线性潜在形状拆分为坐标预条件化和度量优先化两大决策，并提出特征优先化准则和无参数协方差对齐度量，能在不改变模型架构的情况下显著提升 FID。 使用技术包括 Representation Autoencoders (RAE)、DINOv2 encoder 与 ViT 解码器、DiT‑B 扩散变换器、线性化学习动力学、协方差对齐流匹配（CovAlign）以及 2×2 设计因子实验。 主要实验数据集为 ImageNet 256×256，此外在 SD‑VAE 和 MAE‑B 等不同潜在空间上做交叉验证。 通过匹配预算（30k/400k）和相同超参设置的因子实验进行对比；CovAlign 在无引导下将 FID‑50k 从 42.53 降至 20.22，且 100k 里程碑已超越等 MSE 400k 结果，指导下的 FID‑10k 也显著下降，实验结果在多种设置下保持一致。 局限性包括：对不同潜在空间的对齐度不同，协方差对齐在 SD‑VAE 上反而适得其反；需准确估计协方差矩阵；目前仅验证在表示扩散框架内，对其他类型潜在空间效果未知。

---

## 744. LoopDAS: Delta-Guided Activation Sparsity for Efficient Inference in Looped Language Models

**arXiv ID:** 2612.15005 | [PDF](https://arxiv.org/pdf/2612.15005v1)

**作者:** Zhaoxu Ding `[一作]` (Tsinghua University), Hong Chen `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Sequential` `Benchmark`

提出了一种名为 LoopDAS 的训练无关激活稀疏方法，用于循环语言模型（Looped Language Models）以降低推理延迟并保持性能。 创新点包括：① 通过 delta‑guided cross‑loop updates 在每个循环步骤只更新与缓存输入差异最大的通道，从而实现跨步计算重用；② 通过 cross‑loop difference calibration and rotation（CDCR）在稀疏投影中拟合正交旋转基底，使少量通道即可更准确逼近完整投影增量；③ 设计了针对 LoopDAS 的专用 GPU kernel，进一步提升解码速度。 核心技术有：循环共享 Transformer 块、激活稀疏（Top‑K 通道选择）、差分更新（缓存有效输入与差分）、正交旋转（基于交叉步激活差分和权重 Gram 矩阵的特征分解）、以及低精度权重量化（FP16/INT8/INT4）结合 GPTQ。 使用的数据集包括 WikiText‑2、C4（英文验证子集）进行语言建模评估，八个零样本推理基准（PIQA、WinoGrande、HellaSwag、BoolQ、ARC‑Easy、ARC‑Challenge、OpenBookQA、SciQ）进行下游任务评估；硬件测试在 NVIDIA A100 80GB GPU 上完成。 与稀疏基线 TEAL、WINA、LaRoSA 以及密集模型比较。结果显示：在 40%–60% 激活稀疏率下，LoopDAS 在 WikiText‑2、C4 的 perplexity 上均优于所有基线；在 Huginn 的八个零样本任务上，LoopDAS 在 60% 稀疏率时平均准确率 62.77%，仅低于密集模型 0.03%，高于最佳稀疏基线 1.32%；在 A100 GPU 上，LoopDAS 在 60% 稀疏率时解码速度提升至 1.457×，保持 perplexity 接近密集模型。 局限性包括：1) 需要在每个模型上单独拟合旋转基底，增加了前期 calibration 开销；2) 对于极端稀疏率（>80%）时，稀疏化带来的精度损失仍显著；3) 目前仅针对循环共享 Transformer 的结构设计，尚未验证对非循环或多模态模型的适用性；4) 在 INT4 低精度权重量化下，性能仍略低于密集模型。

---

## 745. Skill Discovery as a New Mode of Transcendence in AI models

**arXiv ID:** 2612.14182 | [PDF](https://arxiv.org/pdf/2612.14182v1)

**作者:** Nazim Abdeerhmane Aouni `[一作]` `[通讯]` (École Supérieure d'Ingénieurs), Nazim Abdeerhmane Aouni (École Supérieure d'Ingénieurs)

**关键词:** `Machine Learning` `Transformer` `Sequential`

研究并验证了在一个可编程排序环境中，基于专家行为闭包来正式定义并检验模型是否能发现并使用新的技能。 提出了：①以专家行为闭包为参照的技能发现定义；②可控的“排序轨迹”框架，用于直接比较生成轨迹与闭包内行为；③将“发现”与“有用发现”与奖励差距关联，明确评价标准。 使用 Transformer 解码器（6 层、宽度 256）进行下一个动作预测；对不同温度采样和最佳‑N 采样进行评估；采用编辑距离测量轨迹差异；在实验中对比合法性、发现率、收益增益等指标。 训练数据由 4 种专家排序算法（冒泡、插入、选择、归并）生成的轨迹组成，共 219,008 条；测试集涵盖 4–12 长度的所有排列以及未见的 16、24 长度。隐藏算法（快速、堆、壳）用于检验是否出现完全新算法。 对比方法：在专家闭包内评估最佳轨迹奖励，计算平均奖励差距（Surplus）和对单个专家的超越度（Transcendence Margin）。结果显示：* 仅在极短、已见输入下偶尔出现轨迹级别新颖性；* 无法产生收益正增益或发现隐藏算法；* 所有实验的平均 Surplus 为负，未能实现整体有用技能发现。 局限性包括：仅考虑单层闭包（深度 1）且未包含更复杂组合；实验环境过于简化，难以推广到更大或更复杂任务；发现判定依赖编辑距离和阈值，可能误计冗余轨迹为新颖；未结合强化学习或搜索等进一步改进机制。

---

## 746. PCMF: Turning Visual Context into Persistent Evidence with Surprise-Adaptive Memory

**arXiv ID:** 2612.14088 | [PDF](https://arxiv.org/pdf/2612.14088v1)

**作者:** Xianhui Lu `[一作]` (Sun Yat-sen University), Jichang Li `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Multimodality`

在图像描述任务中提出 Persistent Contextual Memory Framework（PCMF），通过把持久任务先验与输入特定的惊讶驱动记忆结合，使视觉令牌在自回归生成过程中保持可用证据。 创新点在于将持续记忆与梯度惊讶更新机制融合于视觉–语言边界，既能在受控解码器中替代传统因果解码，又能在冻结的视觉语言模型前缀路径中以零起始残差方式注入持久化上下文。 技术核心包括长视觉令牌的分段注意力、持久键值记忆与输入特定关联记忆、基于梯度惊讶的写入更新、以及两种接口实现（受控解码器和冻结模型残差路径）。 实验主要使用 COCO 2014（Karpathy split）进行训练与评估，并在 Flickr8K 与 NoCaps 上进行零样本迁移验证。 通过与标准因果解码器在四种视觉接口上的对比，PCMF 在 CIDEr 上提升 9–11 点；在冻结的 Qwen2.5‑VL‑3B 4K 视觉令牌设置下，所有八项评价指标均提升，CIDEr 由 124.36 增至 127.21；干预实验（图像替换、目标位置、远处干扰）进一步证明了更强的图像依赖与证据保持；VSTAR、BLIP‑2、SigLIP‑2 等评估亦显示一致性提升。 局限性包括对视觉编码器训练范围的依赖，长视觉令牌在训练外的泛化仍需更大规模验证；对不同视觉编码器的适配性与实时推理效率尚未系统评估；以及缺乏对极端视觉噪声或非结构化输入的鲁棒性分析。

---

## 747. Uvac: Resource-Curve-Driven Predictive Scheduler for Agentic AI Sandboxes

**arXiv ID:** 2612.13915 | [PDF](https://arxiv.org/pdf/2612.13915v1)

**作者:** Nevena Stojkovic `[一作]` (Stanford University), Christos Kozyrakis `[通讯]` (Stanford University)

**关键词:** `Operating Systems` `Optimization` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text` `Benchmark`

设计并实现了一种名为 的集群调度器，利用时间可变的内存曲线预测、命令预告、快速缓冲与共享存储，能够高效地将 AI 代理沙盒在机器上进行密集调度并满足延迟 SLO。 创新点包括：① 引入按时间划分的内存曲线（Memory Curve）来描述沙盒在一个执行回合中的内存需求；② 结合 LLM 预告的工具命令对即将到来的内存峰值进行提前预测与动态调整；③ 在沙盒空闲期间将其迁移到共享存储以释放内存；④ 根据 SLO 采用基于闰期的 CPU 分配策略。 使用的技术包括：资源曲线预测（Memory/CPU 曲线）、命令级内存增量表、头部空间（headroom）与 OOM 恢复、共享存储快照（CRIU / Cloud Hypervisor）、Cgroup 控制、HTTP 通信、Kubernetes 自定义调度器、云虚拟机快照与容器快照、轻量级的延迟预估与 SLO 期限管理。 实验使用的工作负载与数据集：SWE‑bench、Terminal‑Bench、ADE‑bench、OSWorld、τ‑bench，采集自 Qwen3‑Coder‑30B‑A3B 的多次执行；并对 Azure Copilot 与 FreeInference 的生产跟踪日志进行分析。 对比方法：与七个基线（Round‑Robin、Declared、Usage‑Based、Task‑P95、Task‑P95+SLO、Task‑P95+Suspend、Task‑P95+Suspend+SLO）以及 oracle（精确内存需求）进行对比。结果显示，5×SLO 下平均吞吐量提升 43%（与最强基线相比），P50 延迟降低 58%，且在 20–100 芯片规模的模拟集群中保持 6× 左右的吞吐量提升，并与 oracle 接近（<6% 差距）。 局限性：① 预测误差会导致 OOM 率上升，尤其在缺乏历史相似任务时；② 对内存需求相对平稳的工作负载收益有限；③ 需要可快速快照与共享存储的基础设施；④ 对大内存 VMs（如 OSWorld）的调度仍受限；⑤ 在 SLO 宽松或内存充足时收益下降。

---

## 748. Strongly Polynomial Linear Programming in $O(nm^2 + m^{50})$ Operations

**arXiv ID:** 2612.15390 | [PDF](https://arxiv.org/pdf/2612.15390v1)

**作者:** Yanyi Li `[一作]` (Peking University), Cong Fang `[通讯]` (Peking University)

**关键词:** `Data Structures and Algorithms` `Optimization`

提出了一种确定性强制多项式算法，用于求解任意实系数线性规划，且总运算复杂度降低到O(nm²+m⁵⁰)； 创新点在于四大技术突破：① 通过列空间增广与分数无除法高斯消元将变量维度压缩至m+1；② 引入强数值校准或acles，取代传统符号查询，显著降低位长与求解步数；③ 设计星形网络定价与可支付收缩策略，改进价格搜索的收敛速率；④ 采用收缩历史与一维对偶源，压缩搜索树大小与中间数据规模； 核心技术包括：分数无除法（Bareiss）高斯消元、在线子行列式校准、星形网络差分凹优化、可支付幂回退合同、共享校准寄存器、递归价格搜索与层次化历史管理； 该工作主要是理论算法研究，没有使用特定实验数据集； 与先前的强制多项式LP算法（<cit.>）比较，前者在搜索树节点数为O((m+n)⁶⁰log((m+n)R+1))、总运算量O((m+n)⁷⁹⁷)，而本文实现节点数缩小至O(m⁴⁰)，总运算量提升到O(nm²+m⁵⁰)，在理论上取得显著进步； 局限性包括：复杂度中的指数50仍较大，实际可行性尚未验证；算法高度依赖精确算术与复杂的数值校准，可能对硬件实现提出挑战；此外，文中对比多为理论上限，缺乏实测性能评估。

---

## 749. ATLAS: Agentic Template-Centric Log Search for Interactive Root Cause Analysis

**arXiv ID:** 2612.14245 | [PDF](https://arxiv.org/pdf/2612.14245v1)

**作者:** Sayantan Pal `[一作]` (University at Buffalo), Geetha Srikantan `[通讯]` (Nutanix)

**关键词:** `Artificial Intelligence` `Retrieval` `Representation Learning` `Transformer` `Large Language Model` `Contrastive Learning` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Sequential`

提出 ATLAS 框架，将日志模板作为检索单元，并通过对比学习训练 LogEmbed，实现工业级交互式根因分析。 创新点在于：① 将日志模板视为核心检索对象，② 设计 agentic 检索流程结合查询重构，③ 采用对比学习的 LogEmbed 与公开 TEMPLAR 基准，显著提升自然语言查询性能。 使用技术包括：日志模板解析、向量检索、InfoNCE 对比学习、LLM 辅助查询重构、BM25 词典重排、以及多代理协同的检索工作流。 使用数据集：TEMPLAR（LogHub 2.0 + RCAEval）和内部生产日志，涵盖数千模板与数万条日志。 与 ColBERTv2、SC‑MAR 等基线对比，CL fine‑tuned 的 Gemma/Nomic 模型在 LL、NL、RQ 查询上 H@1、MRR、AP 均提升 10–30%，尤其 NL 查询 H@1 从约 0.4 提升至约 0.9；在内部日志上同样取得显著增益。 限制：LogEmbed 仅在 LogHub 训练，跨域日志泛化受限；TEMPLAR 基准覆盖面有限；大模型性能提升与工业部署的延迟/成本权衡仍需解决。

---

## 750. An Adaptive Multi-Agent Framework for Decentralized Bounding-Box Fusion in Object Detection

**arXiv ID:** 2612.15425 | [PDF](https://arxiv.org/pdf/2612.15425v1)

**作者:** Alaa Daoud `[一作]` (Université Polytechnique Hauts-de-France), Maxime Gueriau `[通讯]` (INSA Rouen Normandie)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Agentic AI` `Image`

提出并实现了一个基于多智能体的去中心化框架，用于目标检测中的边框融合，并对多种协调机制（合作式融合、竞价竞争、多轮谈判、增量执行）进行统一实现和评估。 将边框融合重新表述为多智能体协同问题，构建可插拔的协调机制，验证去中心化实现可复现传统 Weighted Boxes Fusion，并为后续自适应和分布式融合提供模块化平台。 采用多智能体系统（MAS）与共享黑板通信、Weighted Boxes Fusion、拍卖/竞争、协商/谈判算法、增量式状态更新及 Bootstrap 统计评估等技术。 使用 MS COCO 2017 验证集（完整数据集及 500 图子集）进行实验。 与原始集中式 WBF 以及多智能体实现进行 COCO AP/AR 和运行时的对比；AWBF 与 WBF 等价，竞争/协商模式略低但保持竞争优势；增量执行无误差；协商多轮模式运行时间显著增长。 竞争/协商模式在精度上略逊于 WBF，协商多轮耗时过长；未利用语义/上下文信息；GPU 加速未实现；需进一步自动化参数调节。

---

## 751. How Native Are Native Vision-Language Models?

**arXiv ID:** 2612.15118 | [PDF](https://arxiv.org/pdf/2612.15118v1)

**作者:** Yiming Liu `[一作]` (Tsinghua University), Ranjay Krishna `[通讯]` (University of Washington)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Knowledge Distillation` `Image` `Text` `Multimodality`

本文研究了 native 视觉-语言模型（VLM）与 encoder‑based VLM 的差距，并通过构造共享权重的对比实验，系统探讨了编码与读取的层级分布及其对性能的影响。 创新点在于：① 用相同的权重、数据构造 native 与 encoder‑based VLM，消除模型差异的其他因素；② 发现编码与读取在同一层堆叠时会出现深度竞争，导致 native VLM 性能受限；③ 提出在 native VLM 中预留足够深度给编码和读取的设计思路。 使用了 transformer 结构、层级感知 attention、可学习的读取深度、视觉分支（视觉注意力与视觉 FFN）以及可共享权重的两层模型；训练时采用 CLIP/SigLIP 视觉教师进行知识蒸馏；评估时使用 CAPEval、MMVP、POPE、SugarCrepe 等标准评测。 数据集包括 ImageNet‑1K（视觉预训练）、7.05M 训练图文对（含长 caption）以及 COCO、MMVP、POPE、SugarCrepe 等验证集。 对比方法：在相同权重、数据、超参下训练 native 与 encoder‑based 模型；使用 CAPEval 计量覆盖率、精确度，使用 caption perplexity；结果显示，encoder‑based 模型在覆盖率、精确度、困惑度等指标均优于 native 模型，差距可达 4–10% 以上。 局限性包括：实验规模受限于 1.7B 语言模型，未在更大模型或更多任务上验证；深度竞争的结论基于视觉特征在 20‑层的蒸馏，其他视觉任务或更深视觉网络的行为仍未知；未探索动态分配深度或混合编码/读取策略的可行性。

---

## 752. Bridging the Gap between Theory of Mind and Action in LLMs

**arXiv ID:** 2612.14374 | [PDF](https://arxiv.org/pdf/2612.14374v1)

**作者:** Sehyeok Kang `[一作]` (KAIST AI), Se-Young Yun `[通讯]` (KAIST AI)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Reinforcement Learning` `Text` `Benchmark`

本文提出了ToMA基准，用以评估大型语言模型在推理他人心理状态后是否能将其转化为合适的行动，并系统性诊断了知-做差距。 创新点在于将ToM推理与行动决策直接关联，构建了四种合作与竞争场景，并提出ToM-CoT与ToM-Guide两种显式对齐策略。 技术方法包括对齐提示技术（Zero-shot、CoT、Self-consistency、ToM-CoT、ToM-Guide），以及RL微调来强化ToM信息到行动的映射。 使用的数据集是作者自研的ToMA基准，包含部分可观测游戏（PO）、少数派游戏（MG）、说话或等待（SW）和歧义游戏（AG）四个场景。 在多模型、多场景的对比实验中，ToM-CoT与ToM-Guide相较于基线提升了任务成功率与行动一致性，尤其在MG场景中提升约44%；整体显著降低了ToM-DoGap。 局限性包括场景简化导致难以映射真实社会交互，额外推理步骤导致推理延迟和成本上升，以及对模型基础ToM能力高度依赖。

---

## 753. The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents (AaOS)

**arXiv ID:** 2612.14107 | [PDF](https://arxiv.org/pdf/2612.14107v1)

**作者:** Aichun Huang `[一作]` (Nankai University), Zheli Liu `[通讯]` (Nankai University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本工作实现了一个新的操作系统内核，使 LLM 代理作为不受信任的用户程序在 Ring 3 下运行，并通过根守护进程完成所有效应的完整调度、事务化、权限收缩和可追溯记录，从而彻底消除了传统代理内置防御无法覆盖的注入与外部影响漏洞。 创新点在于：① 将代理整体视为不可信进程，在进程级边界上实现完全调度；② 采用可撤销与不可撤销的事务模型，在提交点对不可撤销效应进行延迟执行；③ 权限仅向下递减，防止子进程或续会话扩张；④ 引入污点门与哈希链日志，确保所有决策基于结构化参数且不可被模型篡改；整个方案完全基于标准 Linux 机制实现，无需修改内核或模型。 技术手段包括 Rust 编写的守护进程、Linux 命名空间/overlayfs/cgroup/网络代理、seccomp 类型检查、事务提交锁、哈希链日志与 taint gate、以及多线程异步安全沙箱构建；系统通过 Alloy、TLA⁺ 形式化模型验证与差分 fuzz 测试实现可证性。 实验数据集主要为 AgentDojo v1.2 的注入攻击基准、十个对不同 LLM（glm‑5.3、Claude‑haiku‑5.5、Claude‑opus‑5.5、gpt‑6.1‑sol、gpt‑6‑astra、Claude‑sonnet‑5.5）以及日常工作负载（Terminal‑Bench 任务集）。 与未经保护的代理、Claude Code 以及使用单一快照/回滚的基线进行对比；结果显示在我们系统下所有注入攻击被成功拦截，事务化单独使用仅能逆转 9/18 次攻击；在 AgentDojo 上攻击成功率从 33 % 降到 0 %，日常任务完成率保持 97 % 以上；性能上每次系统调用平均延迟约 2–5 ms，整体工作流相较基线提升不到 1.3×。 主要限制包括：① 对“头less”场景需人工确认持久化效应，导致某些自动化任务失效；② 污点门仅按字节窗口检测，可能被编码/重写绕过；③ 只对文件/网络/进程效应做事务化，无法保护已有的外部状态（如数据库事务）；④ 方案目前仅在 Linux 上实现，缺乏跨平台适配；⑤ 复杂性高，需要额外运维与操作人员介入。

---

## 754. Panorama: Unveiling Latent Dependencies for Microservice Autoscaling via Meta-learning

**arXiv ID:** 2612.13727 | [PDF](https://arxiv.org/pdf/2612.13727v1)

**作者:** Zhuangbin Chen `[一作]` (Sun Yat-sen University), Zibin Zheng `[通讯]` (Sun Yat-sen University)

**通讯引用:** 49154 | [OpenAlex ID](https://openalex.org/A5000582109)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Meta Learning` `Optimization` `Transformer` `Time Series` `Tabular` `Benchmark`

该论文提出了一种基于隐式依赖的微服务自动伸缩框架，利用资源干扰依赖（RIDs）和执行阻塞依赖（EBDs）实现更精确的资源预测与分配。 创新点在于将两类隐式依赖显式建模并结合混合注意力机制与元学习（MAML）实现快速适应动态工作负载，从而突破传统仅基于直接调用的扩缩策略。 技术手段包括混合注意力Transformer、时间与空间位置编码、图注意力子模块，以及Model‑Agnostic Meta‑Learning 用于快速迁移与在线适应。 使用四个公开微服务基准（Online Boutique、Social Network、Hotel Reservation、Train Ticket）和阿里巴巴公开的真实工作负载进行训练与评估。 与K8s HPA、DeepScaler、FIRM、AWARE等基线相比，实验结果显示在平均响应时间和实例计数上均有显著提升，最高可达68%资源节省、42%响应速度提升。 主要局限包括元学习训练的离线耗时、需要手动设定阈值以检测工作负载漂移，以及在极端突发负载下隐式依赖挖掘误判可能导致伸缩延迟。

---

## 755. Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification

**arXiv ID:** 2612.14537 | [PDF](https://arxiv.org/pdf/2612.14537v1)

**作者:** Manuela Bergau `[一作]` (University of Bonn), Rafet Sifa `[通讯]` (University of Bonn)

**关键词:** `Information Retrieval` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Text` `Benchmark`

本文对比评估了标准检索增强生成（RAG）与迭代工具检索的代理式RAG在科学引文检查任务中的表现。 创新点在于：①构建了三种难度递增的基准数据集；②将代理式RAG与标准RAG在同一模型和检索配置下进行公平对比；③系统评估了模型鲁棒性、资源消耗与成本归一化性能。 使用的技术包括：混合检索（Elasticsearch 词法+稠密+逆向排名融合）、大语言模型（GPT‑OSS 120B、Gemma‑4 31B、Qwen3.6‑35B‑A3B、GPT 5.4‑mini）以及最小化的工具调用代理框架。 数据集包括：FEVER（短文本）、MMLongBench（长文本问答改写为引文主张）和科学错误检测数据集（真实学术论文引用）。 比较方法：在每个数据集和模型上分别跑标准RAG与代理式RAG，记录准确率、宏观F1、工具调用次数、输入/输出token量等。结果显示：所有模型在FEVER上性能高达92%+宏观F1，但在MMLongBench和错误检测上性能大幅下降；代理式RAG在大部分情形下略优于标准RAG，但并非普遍提升，且往往伴随更高的token使用和失败率。 局限性包括：①数据集规模与标注覆盖有限，尤其错误检测缺乏证据片段标注；②模型在不同任务上表现不一致，无法完全归因于检索质量；③未使用专门设计的代理或任务特定提示，可能低估代理式RAG潜力；④评估未分离检索失败与证据解释难度；⑤单一作者审核生成主张导致主观偏差。

---

## 756. Tube Certified Motion Planning with Bounded Disturbances via Graphs of Convex Sets

**arXiv ID:** 2612.14810 | [PDF](https://arxiv.org/pdf/2612.14810v1)

**作者:** Zhiheng Lai `[一作]` (Shanghai Jiao Tong University), Xiang Yin `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization`

提出一种将鲁棒运动规划建模为图中凸集的最短路问题，并通过时间变化多面体误差管实现对扰动、轨迹残差、状态和输入约束的闭环满足； 创新点在于将误差管传播与约束收缩与GCS框架无缝结合，实现一次性最优规划与闭环安全保证； 使用Bézier曲线参数化、混合整数凸优化（MICP）、线性/非线性系统的反馈线性化、凸约束、张量和Hoffman不等式等技术； 在二维平面、二维平面迷宫、四旋翼30×30窗口迷宫、UR3六自由度机器人臂等仿真环境中评估； 与PWL（路径线性规划）和MPC（混合整数预测控制）等基线对比，在线规划时间与内存使用上表现出较好可扩展性；在扰动下的闭环安全性测试中，所提方法几乎零碰撞率，而基线方法出现显著碰撞； 局限在于仍需要预先生成凸集与扰动边界，且在极大规模环境下MICP求解仍可能遇到时间/内存瓶颈。

---

## 757. A2SI: Designing Agent-to-Software Interfaces

**arXiv ID:** 2612.14773 | [PDF](https://arxiv.org/pdf/2612.14773v1)

**作者:** FeiYu Wu `[一作]` (Xidian University), Hui Li `[通讯]` (Xidian University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Agentic AI` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

提出并实现了 A2SI（应用级执行合同）与统一运行时 A2SI_UNIFIED，用以在多种企业与桌面应用（GitLab、Plane、Rocket.Chat、ownCloud、LibreOffice、Excel 等）中安全、高效地执行 LLM 驱动的工具调用，解决写入超时、权限滥用、桌面状态同步等问题。 创新点包括：
• 将执行合同拆分为四项提供者义务（类型操作、规范目标、风险层级、实时绑定）并与统一运行时结合；
• 在运行时实现 SQLite WAL 意图账本、TaskGrant 授权、Projection Handles，提供事务级安全、去重与权限隔离；
• 通过规范化目标与显式 epoch 机制解决未见去重与冲突写问题；
• 对混乱代理攻击与大规模工具目录实现 7 倍安全提升与 3.2× 精度提升；
• 在不改动上游核心代码的前提下完成多应用部署。 使用技术与方法：
• A2SI 协议与四项提供者义务；
• SQLite WAL 意图账本实现事务一致性与去重；
• TaskGrant 通过预冻结的任务权限表实现分层授权；
• Projection Handles 处理大工具返回值的预览与裁剪；
• MCP（MCP Retrieval）作为基准对比；
• 采用多模型（qwen3.7-plus、DeepSeek‑v4‑pro、GLM‑5.3、Kimi‑k2.6 等）与多预算层次评估。 数据集与实验环境：
• TheAgentCompany 60 任务集（58 资格任务 + 2 认证任务）以及 171 任务完整扫；
• OSWorld‑Verified LibreOffice 117 任务；
• 19,261 条盲目标工具目录（183 条可执行项 + 19,078 盲 distractor）；
• Plane/GitLab/Rocket.Chat/ownCloud 的完整 API 与 0/465/300/165 WAL 试验；
• 225 生活回放与 640 零 LLM 去重试验；
• 15 个桌面实时会话手工交互实验。 比较方法与性能：
• 采用 paired 评估与 20,000 次符号翻转、5,000 次 bootstrap；
• 与 RAW_TRUE、RAW_DOCS、MCP_RETRIEVAL 等路由进行同量级对比；
• A2SI 在多模型上平均提升 +0.12 分，A2SI_UNIFIED 在 58 任务中仅在 7 个被拒任务上略降 -0.04 分；
• 去重错误率 0/465；
• 混乱代理攻击成功率从 10% 降至 5%（相对 7 倍提升）；
• 大目录检索精度提升 3.2×，拒绝率降低 3×；
• Projection Handles 令可见字节削减 98%，但未显著影响得分；
• LibreOffice/Excel 实时会话在 15 任务中保持 14/15 选中/编辑成功率。 局限性：
• TaskGrant 召回率不足，导致 55 次必需调用被拒，部分通过 workspace_exec 逃逸；
• 去重机制依赖显式 new_intent_after，若未调用则无法区分合法第二写；
• 未实现乐观版本控制，冲突写导致无冲突检测；
• Projection 预览消耗额外 token，成本上升；
• 对外部供应商集成与上游代码变更仍是开放问题，当前实现依赖手工编写 Provider。

---

## 758. Soft Aerial Grasping with GP-Corrected Constant-Curvature Whole Body Planning

**arXiv ID:** 2612.15255 | [PDF](https://arxiv.org/pdf/2612.15255v1)

**作者:** Aabhash Bhandari `[一作]` (University of Luxembourg), Holger Voos `[通讯]` (University of Luxembourg)

**关键词:** `Robotics` `Robotic Intelligence` `Tabular`

在软空气抓取任务中，结合全致动无人机与柔性连续臂，实现了端到端的层次规划与控制框架； 创新点在于将受限逆运动学、RRT*全局路径规划与实时非线性模型预测控制结合，并引入高斯过程校正以弥补柔性臂的几何误差； 主要技术包括：受限逆运动学采样、RRT*采样搜索、基于SE(3)的低阶NMPC、基于SOBOL采样的GP残差建模与预补偿； 使用的软件仿真数据集：通过SOBOL采样产生的柔性臂弯曲角、基座姿态与端部质量的组合（约2054个样本）以及两种场景（A、B）的障碍物与目标几何信息； 与不使用GP校正的基线相比，仿真中GP校正将柔性臂模型误差降低约三分之一，抓取成功率从20%提升至80%，并显著降低末端执行器位置误差； 局限性包括：仅在准静态条件下有效的GP校正无法补偿动态变形；独立控制的UAV与臂耦合动力学被忽略，导致末端误差主要来自UAV；规划层使用固定碰撞安全半径，未考虑GP不确定性和跟踪误差。

---

## 759. HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses

**arXiv ID:** 2612.15249 | [PDF](https://arxiv.org/pdf/2612.15249v1)

**作者:** Jiakang Yu `[一作]` (Southern University of Science and Technology), Guanhua Chen `[通讯]` (Southern University of Science and Technology)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Agentic AI` `Transformer` `Large Language Model` `World Model` `Text` `Sequential` `Benchmark`

本文提出 HarnessWorld，一种利用世界模型进行多步前瞻规划的递归自我改进框架，用于自动化改进语言模型代理的 harness，显著降低真实任务评估成本。 创新点在于：①将 harness 变更建模为状态转移，并联合预测代理行为与任务表现；②通过多步前瞻路径评分，只评估最高价值路径的首个编辑；③实时在线更新世界模型，利用接受与拒绝编辑的观察转移进行自适应学习。 采用的技术包括：大型语言模型（LLM）构建 Task Agent、Proposer 与 Behavior Descriptor；基于 LoRA 的世界模型（world model）进行行为与结果预测；多步前瞻规划与加权平均评分；在线学习与自适应更新。 实验使用了两个交互式代理基准：AppWorld（90 训练/57 验证任务）和 ScienceWorld（120 训练/60 验证任务）。 与全评估、随机、直接选择、自我反思、不同形式的世界模型及在线单步评估等基线对比，HarnessWorld 在 AppWorld 的整体任务目标完成率从 33.0% 提升至 63.6%（比全评估高 1.7%），在 ScienceWorld 的平均最终得分从 38.0 提升至 49.5（比全评估高 1.4%）。同时，任务评估执行次数减少 60% 以上，GPU 计算时间降低 44% 以上，并在候选选择上取得更低的选择后悔率。 局限性包括：行为状态对世界模型的依赖显著，去除后性能下降；深度前瞻是否能在实际提升中证明其价值仍待验证；在线学习需要收集足够的接受/拒绝转移，初期更新可能受限；此外，前瞻规划所需的计算与复杂度也可能在更大规模问题中成为瓶颈。

---

## 760. Adaptive Sparsifier Revisited: $(1 \pm ε)$-Approximate, Fast, and Simple

**arXiv ID:** 2612.15095 | [PDF](https://arxiv.org/pdf/2612.15095v1)

**作者:** Maximilian Probst Gutenberg `[一作]` (ETH Zurich), Gernot Zöcklein `[通讯]` (ETH Zurich)

**关键词:** `Data Structures and Algorithms` `Graph`

提出了一种适应性全动态图谱稀疏化算法，能够在任意自适应攻击者下维护一个 (1±ε) 近似、近最优稀疏度为 Õ_ε(n) 的谱稀疏化子图，且每次更新仅需多项式对数时间。 创新点在于将顶点刷新（vertex‑refresh）过程重新建模为收缩矩阵鞅，并利用本地计数器（counter）精准控制边采样产生的方差，从而在自适应环境中实现 (1±ε) 的近似；同时设计了高效的计数器估计与修复机制，避免了对度数的全量扫描。 核心技术包括：
- 顶点刷新框架（对每个顶点一次性重新采样其所有相邻边）；
- 收缩矩阵鞅与矩阵 Freedman 不等式的扩展；
- 本地计数器与方差跟踪；
- 子集采样与平衡二叉树实现，实现 O_ε(1) 的局部采样与更新。 该工作为理论研究，未使用具体数据集；全部结论基于随机化算法的概率分析与理论复杂度证明。 与之前的 FOCS'16（仅在忽略自适应攻击者下可达 (1±ε)）和 ICALP'22（仅能达到 Õ(1) 近似）相比，本文在相同的图规模下实现了更强的 (1±ε) 近似、近最优稀疏度以及多项式对数的摊销更新时间，显著提升了算法的实用性与理论性能。 局限性：
- 算法依赖于图保持为 Ω̃(1)-expander 并且度数近似均匀的前置假设；
- 结果为高概率保证而非确定性；
- 对加权图的支持需要通过归约，原始算法仅直接处理无权图；
- 仍需要随机数种子，可能在某些安全敏感环境下受限。

---

## 761. Trust-Region Guided Selective Representation Transfer for Prompt-Based Continual Learning

**arXiv ID:** 2612.14792 | [PDF](https://arxiv.org/pdf/2612.14792v1)

**作者:** Yiwen Wang `[一作]` (University of Auckland), Yun Sing Koh `[通讯]` (University of Auckland)

**关键词:** `Machine Learning` `Representation Learning` `Transformer` `Prompt Engineering` `Image`

本文提出 TRUST 框架，在 prompt‑based 连续学习中通过在表示空间中评估任务可迁移性，实现对历史任务知识的可信选择与融合，避免传统 prompt 隔离或无原则复用带来的负迁移。 创新点包括：① 用 prompt‑诱导的表示残差子空间来量化任务间的表示空间兼容性；② 层级信任区（Trust‑Region）选择可靠历史任务；③ 在表示层级进行源检索、适配与融合，并通过教师‑学生蒸馏将融合知识传递给当前任务的 prompt；④ 全过程保持预训练 backbone 不变，兼顾参数效率与知识保留。 技术细节包括：前馈 Transformer（ViT）冻结 backbone；prefix‑tuning 的 key/value prompt；SVD 低秩子空间建模；余弦角相似度评估；交叉注意力检索与 MLP 适配；层归一化与残差连接；教师‑学生蒸馏与路由正则。 在 CIFAR‑100、CUB‑200 与 ImageNet‑R 这三大连续学习基准上（10‑任务或 20‑任务划分），以及不同自监督预训练（DINO‑1K、iBOT‑1K）下进行实验。 与 L2P、DualPrompt、S‑Prompt、CODA‑Prompt、HiDe‑Prompt、NoRGa、OVOR、EvoPrompt、VQ‑Prompt、CPrompt、RainbowPrompt、SMoPE 等主流 prompt‑based CL 方法对比，TRUST 在 FAA 与 CAA 指标上均达到或接近联合训练上限，在所有基准上均超过最强对手（例如在 CIFAR‑100 上 FAA 90.41%/CAA 94.18%），证明其在长期任务序列中的正迁移效果与抗遗忘性能显著提升。 局限性主要体现在：① 需要额外计算 SVD 与子空间相似度，增加存储与运算开销；② 对参数 η 与阈值 τ 的敏感度需手动调参；③ 仅在 vision transformer 上验证，跨模态或更大规模任务仍待探索；④ 只考虑了固定 prompt 长度与单一基准，可能在更动态场景下表现不一。

---

## 762. When Firmware Analysis Gets Taint Wrong: LLM-Guided Taint Analysis of IoT Source Code

**arXiv ID:** 2612.14384 | [PDF](https://arxiv.org/pdf/2612.14384v1)

**作者:** Zhenhao Tian `[一作]` (Tsinghua University), Yi He `[通讯]` (Wuhan University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Large Language Model` `Text`

设计并实现了基于LLM代理的源代码级IoT固件污点分析框架，结合后向约束分析与符号验证以检测网络服务漏洞。 通过LLM驱动的后向约束验证源可达性和LLM‑代理符号路径验证，显著提升了召回率与精度，实现了高效的shift‑left固件漏洞检测。 使用CodeQL静态分析、LLM（如GPT‑4o‑mini、Claude‑Opus‑4.7）生成语义规则、Z3 SMT求解器进行符号验证，并采用后向约束分析技术。 基准数据集为36个真实厂商源码固件（5家厂商、6类设备），其中7个样本构成手工标注的GT集，另外29个用于未知漏洞挖掘。 与SaTC、HermeScan、FirmAgent等传统与LLM基线相比，召回率92.8%、精度92.9%，F1提升>35%，平均每样本耗时约29.4分钟、成本约$1.9，显著优于对标工具。 仅适用于拥有源码的预发布固件；对复杂指针/别名、二进制固件的支持有限，且LLM偶尔会产生误报。

---

## 763. A Composable Framework Enabling Substrate-Aware Training for Mixed-Signal Neuromorphic Hardware

**arXiv ID:** 2612.14934 | [PDF](https://arxiv.org/pdf/2612.14934v1)

**作者:** Tim Auberer `[一作]`, Johannes Schemmel `[通讯]` (Heidelberg University)

**关键词:** `Neural and Evolutionary Computing` `Spiking Neural Network` `Time Series` `Sequential`

本文提出并实现了一个基于PyTorch的可组合行为仿真框架hxtorch，能够为混合信号神经形态硬件（如BSS2）自动化建模、参数化并执行硬件感知训练； 创新点在于：①通过模块化设计与即时代码生成实现对任意组合硬件非理想性（如固定模式噪声、时变噪声、动态/读取范围限制、权重量化/饱和、事件丢失）的精准模拟；②提供硬件感知与非感知两种训练模式，支持软件-硬件共设计与高效硬件感知学习；③开发自动化硬件特性提取工具，可直接从BSS2硬件采集参数并映射到仿真域； 使用技术包括：PyTorch + JIT代码生成；行为层面噪声与范围建模；硬件感知与非感知的前向/后向差异化实现；自动化测量脚本；以及混合信号神经形态硬件BSS2的接口与ADC读取； 主要使用的“数据集”为BSS2硬件的实测数据，用于提取噪声标准差、动态/读取范围界限以及权重量化参数；训练实验则基于标准SNN任务（如MNIST/Spiking CIFAR等）但文中未给出具体数据集名称； 方法比较：将硬件感知训练与传统理想模型训练进行对比，展示了在引入硬件非理想性后硬件感知训练能显著提升收敛速度与最终准确率；实验结果表明，硬件感知训练在面对噪声、饱和和事件丢失等干扰时表现更稳健，性能优于仅使用硬件前向数据的传统HWITL方法； 局限性：目前仅在BSS2硬件上验证，未覆盖更大规模网络与不同芯片；实现主要针对时离散仿真，事件驱动或更高效的图编译模式仍待完善；此外，模型仅覆盖了已识别的非理想性，未来仍需扩展至自适应突触、分层神经元等更复杂电路；

---

## 764. Dynamic-aperture optimization of a steady-state microbunching ring model using neural priors and local Gaussian processes

**arXiv ID:** 2612.14435 | [PDF](https://arxiv.org/pdf/2612.14435v1)

**作者:** Lei Hu `[一作]` (Tsinghua University), Xiujie Deng `[通讯]` (Tsinghua University)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Tabular` `Physics Related` `Benchmark`

在有限评估预算下，提出并实现了一种共享神经网络先验与局部高斯过程残差模型相结合的演化算法（SNP‑GPEA），用于 600 MeV SSMB 存储环的动态截面与动量容忍度双目标优化。 创新点在于：① 通过共享神经网络先验实现全局趋势共享；② 局部 GP 残差模型提供区域级校正与不确定性估计；③ 结合方向性局部搜索与遗传变异产生互补候选；④ 采用下置信界（LCB）筛选并通过评估反馈动态调整模型与搜索宽度。 采用的技术包括：神经网络回归、Gaussian Process 回归、增强式标量化（ASF）、下置信界（LCB）采样、k‑medoids 区域划分、交叉与多尺度变异、NSGA‑II 归档与非支配排序。 使用的数据集：标准多目标基准（DTLZ2‑7、ZDT1‑6），以及实际的 600 MeV SSMB 存储环的多周期粒子跟踪评估（共 19,328 次提交评估）。 在相同的提交评估预算下与 NSGA‑II、NBMOGA、MG‑GPO 对比，SNP‑GPEA 在 9/10 个基准问题上均获得最低 IGD，且在 SSMB 问题中平均超体积提升 32.5%，表现出更优的收敛性与 Pareto 前沿覆盖。 局限性包括：仍需大量昂贵的粒子跟踪评估；目前仅针对两目标与 12 维决策空间；在更高维度或更多目标、噪声评估等情境下的可扩展性与鲁棒性尚未验证。

---

## 765. Beyond Detection: Unified Memory-Guided Forensics for Localising, Attributing, and Discovering Audio-Visual Forgeries

**arXiv ID:** 2612.14314 | [PDF](https://arxiv.org/pdf/2612.14314v1)

**作者:** Tharindu Fernando `[一作]` (Queensland University of Technology), Clinton Fookes `[通讯]` (Queensland University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Safty and Privacy` `Transformer` `Graph Neural Network` `Convolutional Neural Network` `Vision Language Model` `Image` `Video` `Audio` `Multimodality` `Benchmark`

提出一种统一的分层记忆驱动框架，能同时完成音视频伪造检测、时空定位、源归因与开放世界发现。 创新点在于：①针对定位与归因采用互补的多模态记忆结构；②引入法证一致性门控的记忆更新策略；③实现无标签的在线家族发现与受限记忆扩展；④通过轻量级跨模态注意力实现模态互调。 技术包括：冻结CLIP ViT-L/14与Wav2Vec2 XLS‑R-300M特征；两层原型树与星形图网络进行记忆更新；法证一致性门控（兼容性、定位可靠性、跨模态一致性）；无标签的父子分配与合并机制；固定生成器质心库与记忆条件投影的归因；跨模态自注意力融合；时空定位头与卷积解码器。 使用了 LAV‑DF、AV‑Deepfake1M、DDL 等公开数据集，并构建了新的 FOCAL（Fine‑grained Off‑face Controlled Audio‑visual Localisation）基准（900 条样本，包含面部/非面部像素编辑、叙事音频单词替换和重组）。 与 UMMAFormer、BA‑TFD、DiMoDif、AuViRe 等基线在所有公开数据集的时空定位（AP@0.95、AP@0.75 等）上均表现出显著提升，尤其在高 IoU 阈值下 AP 提升 20%+；在 FOCAL 上 AP@0.75 最高 92.3%；在归因任务中达到 90.8% 的准确率，未见过的生成器能以 96.5–97.8% 归属正确家族，OSCR 达到 0.75。 局限性包括：①对冻结编码器的依赖，可能限制对新模态或更深层语义特征的适应；②记忆结构和门控策略需在不同数据分布下重新调参；③在线发现机制依赖定位器的召回，未被定位的伪造可能被忽略；④整体模型复杂度高，部署在资源受限的环境下可能面临实时性挑战。

---

## 766. GPU-Accelerated Linear Solvers for Implicit Multibody Dynamics

**arXiv ID:** 2612.13770 | [PDF](https://arxiv.org/pdf/2612.13770v1)

**作者:** Ganesh Arivoli `[一作]` (University of Wisconsin--Madison), Dan Negrut `[通讯]` (University of Wisconsin--Madison)

**关键词:** `Mathematical Software` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Mesh` `Graph` `Physics Related`

在多体动力学中，将稀疏直接求解器从CPU迁移至GPU，评估NVIDIA cuDSS与Intel oneMKL Pardiso在ANCF模型（柔性壳面板与复制的无气胎测试桩）中的线性求解性能，并将cuDSS集成到Project Chrono的隐式时间积分循环中。 首次在多体动力学的Newton系统中全面比较GPU稀疏直接求解器与CPU求解器，探讨分析重用与单次分析两种模式的效能，并在端到端仿真中展示GPU求解对整体计算时间的实质性加速。 使用NVIDIA cuDSS GPU稀疏直接求解器、Intel oneMKL Pardiso CPU求解器、Project Chrono隐式积分（Backward Euler/HHT）、ANCF模型、GPU主机间数据传输、矩阵分析、数值精度评估与性能计时。 ANCF壳面板（10×10至600×600网格）和复制的无气胎测试桩（1至100桩）两套模型，共121–361 000节点、1.5 k–4.3 M未知量、2.5 M非零元；通过多级网格细化与复制方式生成不同规模的线性系统。 先在离线基准中测量冷启动与稳态（重用分析）下的求解时间，得到cuDSS在所有规模上均优于Pardiso（最大2.6×加速，1.9×单次分析，3.9×100桩复制案例）。随后在端到端仿真中，将cuDSS的求解时间与Pardiso进行比较，分析重复与单次分析两方案对整体仿真时间的影响。结果显示：在最细网格下，cuDSS可使单步仿真时间从197 s降至77 s（重复分析）或69 s（单次分析），整体加速达1.4–2.6倍，显著提高大规模柔性多体动力学仿真的计算效率。 研究仅针对约束集固定的光滑接触；未评估迭代求解器与对称因子化的性能；未探讨跨Newton迭代复用因子或混合内存模式；仅验证Shell Panel模型，未覆盖更复杂接触或变稀疏模式的情形；GPU求解器在超出设备内存的系统下未被测试。

---

## 767. DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation

**arXiv ID:** 2612.15364 | [PDF](https://arxiv.org/pdf/2612.15364v1)

**作者:** Renugadevi N `[一作]` (Indian Institute of Information Technology Tiruchirappalli), Vinod P `[通讯]` (Cochin University of Science and Technology)

**关键词:** `Cryptography and Security` `Retrieval` `Adversarial Attack` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

构建DP‑RAG框架，演示在检索增强生成(RAG)系统中通过文档级注入（关键词堆砌、Unicode 替换、资源耗尽）实现供应链投毒，并对检索和生成输出进行系统评估。 提出双数据库对照架构、统一攻击策略注册表、四维评估指标（检索排名、语义偏离、攻击成功率、Elo评分）以及跨模型验证，实现在黑盒条件下可重复的投毒评估。 使用密集向量检索、nomic‑embed‑text 嵌入、ChromaDB 向量存储、LangChain Expression Language、Llama‑3.2‑3B 及 deepseek‑r1:7b LLM、关键词最大边际相关（MMR）提取、Unicode 隐形字符操作等技术。 清洁语料：35份公开医学论文（NEJM、JAMA、Nature Medicine、arXiv）共约289k词；攻击语料：24份伪造论文（约84页）嵌入错误医学主张，构成9.6% 的投毒比例。 对40个多跳查询在干净与受毒两个向量库中分别生成答案，测量检索排名、语义偏离、攻击成功率和 Elo 评分。平均攻击成功率91.5%，检索完全渗透（100% top‑k），平均毒品排名1.425，Elo 评分提升约+202，跨模型验证保持90% ASR。 仅限医学领域、单一嵌入模型与开源LLM；评估依赖语义偏离阈值而非直接真伪判定；未对防御手段进行基准；资源耗尽策略在默认分块下无效；缺少人工标注与真伪验证。

---

## 768. Orchestrated Chaos: Transforming Stochastic Race Conditions into Deterministic Exploits

**arXiv ID:** 2612.14634 | [PDF](https://arxiv.org/pdf/2612.14634v1)

**作者:** Efstratios Chatzoglou `[一作]` (University of Aegean), Angelos Stavrou `[通讯]` (Virginia Tech)

**关键词:** `Cryptography and Security` `Adversarial Attack`

本研究探讨了HTTP/3及其可扩展优先级机制如何被利用构造确定性的服务器端竞争攻击，提出了Temporal Hijacking与Server‑Side Race Orchestration两类新型攻击，并在多种真实生产环境中进行了实验验证。 创新点在于将传统随机的 race condition 变为基于协议状态的确定性同步门，通过 QPACK 阻塞、动态优先级调整和 JSON padding 等手段实现高精度、可预期的攻击；并首次在大规模域名扫描中展示了此类攻击的普遍性。 使用了 QUIC/HTTP‑3 协议栈、RFC 9218 可扩展优先级、RFC 9204 QPACK 机制、JSON padding 等协议级技术，并自研了 TimeOrch 工具进行检测与实验。 实验基于多种主流后端栈（.NET、Go、Spring、LSPHP、FastAPI）与数据库（MySQL、PostgreSQL、Redis），并对 Top 10,000 个域名进行大规模扫描验证。 通过 Raw Success Rate、Coefficient of Variation、Times Allowed、Exploit Effectiveness 四个指标对比 SPA 与 SSRO 攻击，实验显示 SSRO 在不同负载下可实现 10–16 倍的事务超限、成功率高达 90%，CV 低至 0.2，证明攻击高度可预测且效果显著。 局限性在于攻击依赖服务器对协议状态的实现细节，若启用严格的 QPACK/优先级限制或使用高事务隔离级别（如 PostgreSQL）可显著降低效果；实验环境受限于实验室设置，真实生产环境中的网络条件和配置差异可能影响成功率。

---

## 769. On the science of autonomous research and discovery I

**arXiv ID:** 2612.15488 | [PDF](https://arxiv.org/pdf/2612.15488v1)

**作者:** Tianze Jiang `[一作]` (Meta Superintelligence Labs), Andrey Gromov `[通讯]` (Meta Superintelligence Labs)

**关键词:** `Artificial Intelligence` `Optimization` `Protein Structure Prediction` `Large Language Model` `Reinforcement Learning` `Prompt Engineering` `Text`

提出了一个可度量并系统化自动研究（autoresearch）中学习、探索与多智能体协作的框架，并在此基础上对持续学习、探索多样性以及多智能体加速的定量特性进行理论与实验研究。 核心创新在于将连续学习视为基于上下文的强化学习，并通过Metropolis启发式与NK模型对奖励景观的粗糙度进行统一度量，进而揭示单智能体在不同粗糙度任务下的计算效率与多智能体加速的边界。 主要技术包括：LLM+固定提示的IID采样、基于Metropolis规则的持续学习 harness、NK粗糙度模型、语义与行为距离度量、奖励相关性与粗糙度量化、以及多智能体计算‑延迟换算与威布尔分布分析。 使用的任务数据集包括八个典型的代码优化与算法搜索问题：bin packing、circle packing、matrix multiplication、function minimization、loop lines、competitive programming、network pruning、protein design；每个任务都有隐藏验证器与随机/固定种子评估。 比较方法通过计算效率（C_1/C_n）与延迟比例（t_n/t_1）以及奖励分布与多样性指标进行，实验显示单智能体在最优温度下往往与多智能体等价或更高效；在粗糙任务上，多智能体可显著缩短延迟，但总体计算量略增，提升幅度随任务粗糙度和步长相关。 局限性包括：NK模型对真实代码空间的近似不足；奖励分布与多样性度量受提示与模型先验的影响；多智能体加速在可接受的计算范围内有限；以及实验仅覆盖无通信的独立智能体，未探究更复杂的协同策略。

---

## 770. VolGauss: Learning Compact Gaussian Representations for Interactive Volume Visualization

**arXiv ID:** 2612.15337 | [PDF](https://arxiv.org/pdf/2612.15337v1)

**作者:** Yuxuan Wang `[一作]` (University of Science and Technology of China), Ligang Liu `[通讯]` (University of Science and Technology of China)

**关键词:** `Graphics` `Representation Learning` `Computational Efficiency` `Transformer` `Graph Neural Network` `Gaussian Splatting` `Biomedical Data` `Computed Tomography`

提出一种无需逐体积优化的前向框架VolGauss，直接将标量体积和可编辑的传递函数映射为固定数量的3D高斯原语，并可在相机导航期间复用、在传递函数编辑后快速重建 核心创新包括：①空间锚定查询聚合（SAQA）将体积和TF信息聚合成固定数量的查询并预测粗略高斯中心；②基于场的关系细化（FGRR）读取原始体积细节并在邻域内交换信息以优化高斯位置与支持；③显式TF评估在细化后直接计算高斯颜色和不透明度，从而实现快速、可编辑的可视化表示 使用的技术主要有：多头自注意力和交叉注意力的块级查询聚合网络；图神经网络式的邻域关系细化模块；基于体积采样与TF映射的显式颜色/不透明度计算；渲染监督的损失（L1、SSIM、α、Sobel梯度）训练端到端模型 科学数据集：Well、yt、JHTDB、OpenSciVis共407训练、189验证、20测试卷；医学CT数据集：TotalSegmentator v2.0.1共891训练、145验证、89测试，其中测试集20个病例（每个两TF两相机） 与VVGT、3DGS、Densified 3DGS、iVR-GS等基线对比，VolGauss在20个科学测试卷上获得33.5 dB PSNR、0.9337 SSIM；在20个医学测试卷上获得34.6 dB PSNR、0.9354 SSIM；生成时间约50 ms，渲染时间≈1 ms，显著低于传统逐体积拟合方法；在TF编辑时可在≈50 ms内完成重建，保持高重建质量 局限性包括：仅处理静态规则网格体积，未涵盖时间变化或散点数据；使用固定的TF家族，可能无法适应极端或自定义TF；相机导航期间仍需完整渲染，未实现对高斯的GPU并行优化；模型对极端噪声或缺失数据的鲁棒性待进一步研究

---

## 771. HyperLean: Learning to Extract and Compose from Multi-Corpus Lean 4 Proof Hypergraphs

**arXiv ID:** 2612.15368 | [PDF](https://arxiv.org/pdf/2612.15368v1)

**作者:** Lin Yao `[一作]` `[通讯]` (Shanghai Jiao Tong University), Lin Yao (Shanghai Jiao Tong University)

**关键词:** `Computation and Language` `Large Language Model` `Reinforcement Learning` `Graph Neural Network` `Graph` `Text`

构建了一个包含72个Lean 4仓库、17.24M声明的统一AND‑OR证明超图，并提供了分层索引和无泄漏的训练/完整图。 创新点在于：①使用AND‑OR超图显式区分并、或、双条件证明关系；②引入“依赖角 Cone”监督训练，强制模型学习多跳推理；③提供无泄漏的超图工具接口与四阶段Canonical Lean 4核验证门。 技术包括：大规模解析与边缘构建、基于层次的预训练与SFT、匹配token的Cone SFT、GRPO强化学习（50/50工具/裸推理）、以及BM25与一跳检索工具。 数据集为72个Lean 4构建的全量声明（17.24M），包含13.35M可解定理，5.15M多跳定理，5.84M未解决问题，分为四个无交叉切分。 与传统平面SFT对比，Cone SFT在多跳定理上提升了约+111%（全局），在3/4跳层次更显著；在“裸”无前置前提场景下亦保持或略优，GRPO实验显示可在不泄漏的前提下保持Oracle‑Cone性能并在部分任务中进一步提升。 局限性在于：目前仅训练于24K示例（占全量多跳的0.47%），RL阶段短且模型规模有限；对深度5–10跳的定理仍无法解决；尚需扩大模型规模、训练步长及对miniF2F/PutnamBench等基准的零样本迁移实验。

---

## 772. Knowledge Access Control for Large Language Models: Foundations, Frameworks, and Techniques

**arXiv ID:** 2612.15133 | [PDF](https://arxiv.org/pdf/2612.15133v1)

**作者:** Yi Sun `[一作]` (National University of Defense Technology), Yujian Zhang `[通讯]` (Southeast University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Review/Survey Paper`

提出了面向大语言模型的知识访问控制（KAC）完整框架，整理并分类了现有技术为六大方法，系统比较了各方法在控制效果、授权效用、对抗鲁棒性、部署效率以及政策灵活性和可审计性等维度的表现，并梳理了评估方法与未来研究挑战。 ①首次构建涵盖授权、身份验证、执行与审计的端到端KAC分析框架；②提出六大技术路线的统一分类和对比维度；③从理论与实践两方面给出评估指标与方法，明确不同技术在安全、效用和成本上的权衡；④系统识别并总结了跨层次整合、动态权限、可信执行与对抗鲁棒性等未解决的核心难题。 主要使用的技术手段包括：基于形式化定义的权限决策模型、对六大技术（参数/表示控制、提示式控制、授权决策、细粒度微调、输出控制、检索管线控制）的功能与实现细节的抽象与比较、以及多维度评估框架（控制效果、授权效用、对抗鲁棒性、部署效率、政策灵活性、可审计性）。 本文本身并未执行新的实验或使用特定数据集，而是在综述中引用了众多评估案例，涉及的常见数据集包括：MultiPER-Enterprise、ChatDoctor、LSE/ChatDoctor、Synthetic Role Data、SIFT1M/SIFT10M、Wikipedia-22-12 等，用于说明不同技术在各类任务中的表现。 比较方法：将各技术按六个维度（控制效果、授权效用、对抗鲁棒性、部署效率、政策灵活性、可审计性）进行定性和定量评估；使用的指标包括准确率、F1、泄露率、拒绝率、召回率、延迟、内存占用等。由于本文是综述性质，主要提供比较框架和指标说明，未给出统一的实验结果；而引用的研究表明不同技术在安全性和效用之间存在显著权衡，例如检索管线控制在安全性上更强，但在授权效用和部署效率上可能受限。 限制与挑战：①缺乏统一的评测基准和实验环境，导致跨方法直接比较困难；②在大规模模型与分布式部署中，权限更新、撤销和可信执行的实现仍然受限；③对抗鲁棒性评估往往局限于单轮攻击，未覆盖持续交互与跨组件的攻击场景；④知识边界的精确定义与追踪仍是技术瓶颈；⑤本文作为综述，未提供新的实验验证，可能存在文献选择偏倚。

---

## 773. Exposing the Provenance-as-Falsity Shortcut in Fake News Video Detection via Claim-Preserving T2V Regeneration

**arXiv ID:** 2612.14816 | [PDF](https://arxiv.org/pdf/2612.14816v1)

**作者:** Yifeng Luo `[一作]` (Hong Kong Baptist University), Yupeng Li `[通讯]` (Hong Kong Baptist University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Generation` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Diffusion model` `Video` `Text`

针对假新闻视频检测（FNVD），本文提出了多角色协同的 Anchor 框架，用以生成与原始视频保持语义一致的 AI 合成视频，并基于此构建了可插拔的 FactSynth 诊断基准，用来验证检测模型是否存在“出处即为虚假”的捷径。 创新点包括：① 将文本到视频（T2V）生成拆解为声明锚定、惯性感知生成规划和声明可信度审计三大 LLM 角色；② 通过多代理协作实现对事实的完整约束与生成，显著降低单通道 T2V 的“生成惯性”；③ 设计了可插拔基准，将真实视频与合成视频按声明匹配成三元组，形成对“合成实现”和“可见出处披露”两个干预的对照实验。 技术手段主要包括：多代理 LLM（基于 GPT‑5.4）、文本到视频生成器 Seedance 2.0、HunyuanVideo、Kling 3；以及对生成视频进行自动跨 LLM 审计的可信度评估。 数据集：使用 FakeSV（真实新闻 238 条、假新闻 304 条）和 WildFakeBench（真实新闻 871 条、假新闻 871 条）作为源数据，构造了 1,068 条声明匹配的三元组（原始视频、无标记合成视频、带水印合成视频），即 FactSynth。 在 11 款现有 FNVD 模型（5 款零样本 LLM、6 款监督模型）上进行实验，比较原始（O）、无标记合成（U）和带水印合成（W）三种条件。结果显示：① 任何模型的误报率（FPR）在 U 或 W 条件下均显著上升；② LLM 模型在 U/W 条件下的误报率提升幅度最大，最多达 90% 的误报；③ 可见水印进一步放大误报率，表明模型对合成出处有强烈的“出处即虚假”偏好。 局限性包括：① 生成规划偏向解释动画，导致真实感视频比例不足；② 对生成视频的可信度验证主要依赖自动 LLM 审计，缺乏大规模人工标注；③ Anchor 的组件级别消融实验缺失，尚未完全验证各角色贡献；④ FactSynth 仅为诊断工具，未提供训练方法或对抗训练方案来提升模型的出处鲁棒性。

---

## 774. Toward Trustworthy Risk Detection: Evaluating Prompting Strategies for Compact Vision-Language Models

**arXiv ID:** 2612.14206 | [PDF](https://arxiv.org/pdf/2612.14206v1)

**作者:** Amanda Arruda Melo Silva `[一作]` (Voxar Labs), Veronica Teichrieb `[通讯]` (Voxar Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Vision Language Model` `Prompt Engineering` `Video` `Multimodality`

评估了三款紧凑型开放权重视觉语言模型（Qwen3‑VL‑8B、Gemma‑3‑4B、InternVL3.5‑8B）在UCF‑Crime子集上的零样本视频异常检测，采用四种提示策略（Direct、Evidence、Safeguarded、Uncertainty‑aware）； 通过对提示策略的受控比较揭示提示设计本身即为系统的一个组成部分，并引入安全提示以限制模型在解释中产生无依据的归因，验证了提示对检测性能和证据可信度的影响； 使用确定性解码的VLM推理、基于提示的零样本分类、模型遮蔽式人工审核评估证据可视化，以及计算准确率、召回率、平衡准确率、Matthews相关系数等指标； 采用Mission AI精简版UCF‑Crime数据集，共550段视频（400异常、150正常），每段取16帧进行评估； 通过在同一视觉输入和提示下对所有模型进行统一评估，得到6,600次判断，InternVL‑Safeguarded在平衡准确率（0.886）和MCC（0.733）上表现最佳；Qwen在不同提示下表现稳定；Gemma虽异常召回率近乎100%但误报率极高；提示策略对InternVL和Gemma的影响显著，Qwen对提示敏感度低； 局限性包括仅采样16帧导致对时序细节缺失、UCF‑Crime的环境和场景多样性有限、人工审核仅单评估者且无统计显著性检验、结果仅适用于零样本设置，不适合直接用于自治监控部署；

---

## 775. Targeted Identification of Spatially Varying Mechanical Parameters in Deformable Linear Objects

**arXiv ID:** 2612.14008 | [PDF](https://arxiv.org/pdf/2612.14008v1)

**作者:** Andrea Gotelli `[一作]`, Jessica Burgner-Kahrs `[通讯]`

**关键词:** `Robotics` `Optimization` `Ordinary Differential Equation` `Time Series` `Tabular`

本文提出了一种基于几何精确Cosserat杆理论的目标化参数辨识方法，能够从有限的边界力矩和稀疏视觉测量中估计柔性线性物体（DLO）沿弧长变化的质量分布和弯曲/扭转刚度。 创新点在于：①设计参数选择性虚拟场（translational和Kirchhoff场），能够在弱形式下解析消除不需要的参数，只保留质量或刚度的贡献；②利用这些场将辨识问题转化为线性最小二乘，消除传统方法中对仿真或初始猜测的依赖；③在一次测量中实现连续质量和刚度分布的顺序辨识。 使用技术包括：几何精确Cosserat杆动力学、虚拟场方法（VFM）、基于Legendre/ Bernstein多项式的参数展开、GVS（Geometric Variable Strain）曲线拟合、线性最小二乘求解及约束非负最小二乘。 数据集主要由两部分组成：①仿真数据（对已知可变刚度和质量分布的DLO进行动力学仿真，加入高斯噪声评估鲁棒性）；②实验数据，分别对一根PA12软管和两根预设质量分布的钢丝进行抓取、摆动和圆周操控，并通过OptiTrack和F/T传感器获取位姿、速度和边界力矩。 与传统的通用虚拟场（baseline）和去掉部分参数的通用场（reduced）进行比较，实验和仿真均表明：使用工程化虚拟场时，刚度参数的误差可降至0.1%以内，质量分布误差保持在1.3%以内；而通用场在噪声下误差可达30–80%甚至200%以上。 局限性包括：仅适用于线性Kelvin–Voigt本构，未识别阻尼；需要大量稀疏但高质量的视觉标记和精确的边界力矩测量；对高度柔性、非线性弹性或显著粘弹性/滞后现象的DLO效果未知；方法对数据量和测量质量高度敏感，需进一步结合实时状态估计与激励轨迹设计来提升鲁棒性。

---

## 776. Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement

**arXiv ID:** 2612.15230 | [PDF](https://arxiv.org/pdf/2612.15230v1)

**作者:** Xikai Liu `[一作]` (KlingAI Research), Tingting Gao `[通讯]` (KlingAI Research)

**关键词:** `Artificial Intelligence` `Agentic AI` `Retrieval-Augmented Generation` `AI Code Assistant` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

提出并实现了一种名为SearchEvo的测试时层级harness自我改进框架，在冻结LLM权重的前提下，仅通过演化执行层的配置提升开放式网页搜索与报告生成任务的性能。 创新点在于：①将harness拆分为四个可演化执行层与三层锁定评估层；②使用仅在训练集上执行的Diagnose–Edit–Run–Gate循环，结合行为信号与评估ledger，实现单层编辑与三态门控；③针对开放Web搜索的验证、归因、编辑三大失败模式提出了专门的诊断与修正策略。 技术手段包括：层级化执行架构、行为Telemetry与评估ledger的诊断；三态门控验证机制；工具调用批量化与去重、证据记忆与上下文压缩；循环控制与多轮检索；评估沙箱、Gateway与Judge的锁定层；以及使用LLM作为优化器。 使用了四个公开基准：DRACO与ResearchRubrics（报告生成）以及BrowseComp100与WideSearch（可验证答案），并将每个基准的25%划分为演化实践集，其余75%为封闭测试集。 在三种冻结模型（552B、27B、9B）上，与六个开源harness（Codex、Claude Code、Pi、DSH、Agents-A1、MiroFlow）以及前沿系统进行对比；演化后在DRACO、ResearchRubrics、BrowseComp100、WideSearch上分别获得最高分，提升幅度从5–10分不等，工具调用数减少2.4–6.9倍，端到端成本下降57%。 局限性包括：仅针对文本网页搜索，未涵盖多模态、图形界面或多代理交互；对不断演变的互联网环境缺乏持续更新机制；冻结模型权重限制了与参数共同进化的潜能。

---

## 777. Topology-Aware Skein Transformers for Branching Connectivity Inference and Occluded Tree Reconstruction from 3D Point Clouds

**arXiv ID:** 2612.14716 | [PDF](https://arxiv.org/pdf/2612.14716v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 778. Can a Language Model Lose Its Global Workspace Without Changing Its Behavior?

**arXiv ID:** 2612.15303 | [PDF](https://arxiv.org/pdf/2612.15303v1)

**作者:** Xin Zhang `[一作]` (Texas Tech University), Victor S. Sheng `[通讯]` (Texas Tech University)

**关键词:** `Computation and Language` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Knowledge Distillation` `Computational Efficiency` `Text`

评估了多家族开源大型语言模型（Gemma、Llama、Mistral、Granite）的全球工作空间（global workspace）指标，并通过量化、剪枝、层移除、蒸馏及Transcoder替换等模型变换，实施了替代测试（substitution test）来检验这些指标对行为保持阈值的依赖程度。 首次将可在实际模型上执行的替代测试引入工作空间研究，系统量化了工作空间指标对行为变化的敏感性，并在多模型、多尺度环境下揭示了工作空间在Gemma大模型中才完整出现的现象，从而提供了对“可测试理论”与“可伪证性”之间关系的新证据。 采用J‑lens（平均雅可比矩阵）读取中间层隐藏状态，使用CKA相似度评估层带区块；通过激活幅度放大、激发（ignition）宽度、指向调制（directed modulation）等指标；行为相似度用对称KL距离；模型变换包括8/6/4/3位量化、权重剪枝、层移除、蒸馏、Transcoder替换等。 主要使用WikiText‑103验证集（32条长度128的序列）用于J‑lens拟合与指标计算；在此基础上利用模型自身生成文本和指令调制句子来评估行为距离与指标得分；同时采用标准的随机抽样（Bootstrap 2000次）评估统计显著性。 对36个开源模型按预设阈值判定四项结构指标是否通过；用对称KL衡量变换后模型与原模型的行为距离；将行为距离归一化为部署水平（ε_dep）后绘制指标得分变化图，利用Bootstrap区间判断指标得分是否出现“物质性变化”。结果显示，只有Gemma 12B及以上的大模型通过所有指标；在保持行为的4‑bit量化阈值内，工作空间判定不会翻转，但其得分会显著偏离，表明指标对行为保持具有“宽容依赖”。 局限性包括：J‑lens只能读取单词级概念，忽略多词或无词内容；带区块位置设定依赖Claude的深度定义，易受偏移影响；行为距离仅覆盖固定位置，未涵盖长文本生成；替代变换种类有限（仅公开的Transcoder可用于Gemma）；蒸馏和层移除模型未完全受控；Bootstrap区间相对过窄，未充分反映镜头重拟合导致的误差；对指令调优模型的适用性受其生成质量限制。

---

## 779. Unbounded Cost-Ratio Gaps and Cost-Gain Separation for Greedy Kirchhoff-Index Edge Augmentation

**arXiv ID:** 2612.14559 | [PDF](https://arxiv.org/pdf/2612.14559v1)

**作者:** Nikola Balic `[一作]` `[通讯]` (University of Split), Nikola Balic (University of Split)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

研究了在给定添加边预算k的情况下，通过贪婪算法进行Kirchhoff指数（总有效电阻）最小化的问题，证明贪婪方法在最坏情况下可能得到极差的成本比。 构造了一族名为“broom‑clique”图，在该族上证明对任意固定k≥2，贪婪算法的成本比无界且成本-收益比接近1，从而首次揭示贪婪与最优解在该问题上的极端分离。 采用精确的有效电阻与Meyer rank‑one增益公式、并行电阻法、Rayleigh单调性与哈密顿极大原理，并在Lean4中完成了完整的形式化验证；同时使用符号Rational计算进行实例评估。 对所有2≤n≤7的无向连通图做全枚举得到基准，并评估10个具体的broom‑clique实例及随机搜索得到的实例；所有计算均使用精确有理数实现。 通过比较贪婪轨迹的Kirchhoff指数与最优解的指数，给出了成本比上界≈O(k^11/10 n^−1/10)以及收益比下界→1的理论分析，并在实验中验证了该理论，表明贪婪在最坏情况下性能极差，但收益上仍可逼近最优。 研究仅适用于无向连通图，构造依赖于中心团与枝条的高不平衡结构；对度有限或特殊图类的结论尚不清楚；并且只给出了贪婪最坏情况的上界，实际随机实例的表现可能更好。

---

## 780. Agentic Design of Architectural Brick Models

**arXiv ID:** 2612.14831 | [PDF](https://arxiv.org/pdf/2612.14831v1)

**作者:** Florian Rist `[一作]` (King Abdullah University of Science and Technology), Dominik L. Michels `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Artificial Intelligence` `Generation` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Retrieval-Augmented Generation` `Image` `Text` `Multimodality`

提出了一种面向建筑砖模型的代理式设计流程，能够将建筑参考特征与施工技术关联，并生成可编辑的 LEGO 兼容砖块装配； 创新点在于构建了技术知识资源库，将形状原则、零件族与验证条件映射；提出了 Brick Abstraction Score (BAS) 用于可视化诊断与局部修订；展示了跨建筑风格的定量技术重用与修订案例； 使用了人工智能代理（语言模型与图像生成）、构造知识库、形状程序与图形学方法、DreamSim 相似度模型、以及 BrickLink Studio 的数字建模工具； 使用了真实建筑的参考照片与平面图、公开的 LEGO 零件目录、以及为实验收集的 46 个可评估状态的装配； 通过 BAS 组件（轮廓、比例、特征、感知相似度）对各状态进行评分，计算了技术出现频率、组件关联性，并在两组修订实验中对比局部改进效果，显示出定位诊断能显著提升 BAS 分数； 局限包括：零件词汇覆盖不足（缺乏拱、玻璃等细节）、评估依赖视角与手工标注、构造验证仅为视觉检查，未提供完整结构强度分析，且实验规模受限于选定建筑样本。

---

## 781. Jumpin' Jack Flash: Enabling Long-context Decoding at Scale with ASU

**arXiv ID:** 2612.14543 | [PDF](https://arxiv.org/pdf/2612.14543v1)

**作者:** Chenxuan Yao `[一作]`, Ji Zhang `[通讯]`

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本工作提出并实现了面向数据中心级稀疏KV服务的 AI 存储单元（ASU）及其配套运行时（Runtime），通过硬件与软件协同设计实现了高吞吐量、低尾延迟的 KV 缓存解码； 创新点在于：① 在控制器层使用数百个轻量级可编程核心构建三层并行处理架构；② 在闪存后端实现内置复制与冲突感知路由，显著降低读尾延迟；③ 运行时引入直接 KV 请求连接器与双微批流水线调度，减少提交开销并扩大 I/O 与计算的重叠窗口； 采用了自定义 SSD 控制器、闪存内复制、冲突感知路由、KV 标识直接提交、批量 KV 请求、双微批流水线调度等技术； 评估使用 GLM‑5.2 与 DeepSeek V3.2 两个大规模稀疏注意力模型，并在 LongBench 上进行长上下文工作负载测试； 与 HBM‑only、DRAM‑offloading 以及基于 SolidAttention 的 SSD‑offloading 进行对比。实验表明，ASU 在 1M‑token 上下文下可实现最高 6.25× 的吞吐量提升、2.35× 的 SSD‑offloading 提升，并将每令牌成本降低 74% 以上； 局限性包括：目前仅支持稀疏注意力模型，缺乏对密集注意力的支持；需要专用硬件，成本相对较高；复制导致写放大与存储成本提升；在极大规模并行或不同闪存技术下的可扩展性仍待验证。

---

## 782. Distributed Runtime Monitoring with Aggregate Computing on Mobile Devices

**arXiv ID:** 2612.13714 | [PDF](https://arxiv.org/pdf/2612.13714v1)

**作者:** Volker Stolz `[一作]`, Giorgio Audrito `[通讯]`

**关键词:** `Distributed, Parallel, and Cluster Computing` `Anomaly Detection` `Time Series` `Tabular`

设计并实现了在手机上基于聚合计算的分布式运行时监视系统，用以跟踪人类在紧急疏散场景中的行为。 创新点在于自动从时空逻辑规范（Past‑CTL 与 SLCS）合成分布式监视器，并将其映射到无服务器广播式聚合计算框架，能在不依赖互联网、对节点失效鲁棒的情况下完成全局属性评估。 使用技术包括：聚合计算场算子（field calculus）、FCPP C++框架、Android NDK 与 JNI、蓝牙广播通信、时间空间逻辑语义与在线评估、基于 GPS 的传感数据。 使用的数据集为实地实验收集的八名学生手机传感与通信日志，记录了不同组别（左、右、背叛者）的行为轨迹和监视结果。 通过在三轮实验（无背叛者、两轮背叛者）中对比网络分区与监视指标的收敛速度，发现各节点在数秒内即可达到预期真值，证明了方法在小规模实验中的高效性。 主要局限包括：实验规模有限、受蓝牙堆栈波动影响导致通信不稳定、未对传感器错误或信息篡改进行鲁棒性处理、缺乏大规模多平台验证。

---

## 783. Step Recursion: Exact Oracle Degrees, Clock Capacity and Adaptive Query Lower Bounds

**arXiv ID:** 2612.14818 | [PDF](https://arxiv.org/pdf/2612.14818v1)

**作者:** Kirill Osipov `[一作]` `[通讯]`, Kirill Osipov

**关键词:** `Computational Complexity`

提出了一种对有限步递归及其算子敏感度的精确资源表征，定义了依赖轨道覆盖秩、时钟容量与单时钟增长秩等度量，并给出了布尔聚合函数的最小 oracle 敏感度以及分支程序在求精确多数时的查询下界； 创新点在于将递归深度、时钟容量与布尔聚合度量统一，并证明任意正整数对 (a,b) 均可实现，同时通过“依赖时钟与地址映射优化”将问题简化为可达的单时钟增长； 采用严格递归、归纳证明、算子敏感度度量、算术计数、模数重构、覆盖排名、图论与复杂度类等技术； 无实验数据集，全部工作在理论形式化与证明层面完成； 方法通过多项式上界与下界比较，确立不同度数可实现性，并给出分支程序的 Ω(N/W) 查询下界，较已有结果实现了更精确的定量界定； 局限在于仅适用于可构造的严格递归，某些结论依赖特定深度映射结构或未决可计算性假设，实际实现复杂度与可实现性尚未给出具体算法或实验验证。

---

## 784. A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems

**arXiv ID:** 2612.14007 | [PDF](https://arxiv.org/pdf/2612.14007v1)

**作者:** Yinhan He `[一作]` (University of Virginia), Jundong Li `[通讯]` (University of Virginia)

**关键词:** `Machine Learning` `Agentic AI` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

提出并实现了一种名为DEC-MEM的去偏记忆机制，帮助LLM驱动的机器学习工程师代理在跨回合自我改进时识别并重新审查被误判为失败的假设 核心创新包括：通过成本感知的反事实探测来归因失败原因、将归因结果与证据一起写入记忆、以及在检索阶段优先考虑不确定或被忽视的假设 采用大语言模型（如GPT‑OSS‑120B、Qwen‑3.5‑397B、DeepSeek‑v4‑pro）进行生成与推理，结合执行日志检测、概率推断、信息价值评估等技术 在MLEBench‑Lite八个任务（含在线评论情感分类等）上进行评测，使用人工构造的12个正负假设集合进行基线对照 与多种基线（AIDE、AIRA、MLEvolve、Reflexion、ExpeL、Mem0等）和无记忆情况比较，DEC‑MEM在false‑negative锁定率FNLR最低、真正负例归因FNF1最高、累计性能增益CPG最高，尤其在固定回合数与固定计算预算下均优于对手 局限性包括需要手工设定探测阈值γ与丢弃阈值ν，探测成本与归因精度之间仍需权衡，且在极端计算或评估不一致的环境下可能仍出现误归因或资源浪费

---

## 785. Can Language Models Learn When to Draw Scalar Implicatures?

**arXiv ID:** 2612.14399 | [PDF](https://arxiv.org/pdf/2612.14399v1)

**作者:** Yuhe Hu `[一作]` (Duke University), Zhuoxuan Jiang `[通讯]` (Shanghai Business School)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

在语言模型中通过微调让模型学习标量含义（如“some”→“not all”）并检验其是否能在不同说话者知识情境下做出相应的推理。 提出一种对比集和转移集的评估框架，用以检验模型是否真正学会了标量含义的先验条件，而不是仅凭表面线索做出泛化。 采用 LoRA 微调技术，对 Qwen3（1.7B、4B、8B）和 OLMo-2（7B）模型进行解释性推理（rationale）与最小对比对（minimal pair）等不同训练方案的实验。 构造了基于模板的对比集（18 个情景家族 × 4 种模板 × 3 种数量设定），并在训练集、验证集、测试集以及三种“硬”转移集（隐式访问、most、referent swap）上评测。 对比不同训练条件的“选择性”指标（在全知情况下输出 “not all”，在部分知情情况下输出 “cannot tell”）。结果显示：平衡和对比训练在常规验证集上能达到 92–100% 的选择性，但在转移集上选择性大幅下降（低于 30% 或极端波动），最小对比训练在单条目上表现不佳。 局限性包括：标签基于说话者知识假设，非人类标准；转移集可能仍保留残留线索；种子波动大，需单种子报告；仅在 LoRA SFT、特定模型规模与英文模板上验证；未验证其他标量或更大模型。

---

## 786. Lock the Start, Soften the Rest: Split-Position Knowledge Distillation for Input-Free Continual Learning

**arXiv ID:** 2612.14931 | [PDF](https://arxiv.org/pdf/2612.14931v1)

**作者:** Zhiyuan Gu `[一作]` (Institute of Automation, Chinese Academy of Sciences), Mingxue Liao `[通讯]` (Institute of Automation, Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Knowledge Distillation` `Transformer` `Large Language Model` `Text` `Sequential`

研究在不存储或重建历史输入的前提下，利用冻结教师模型的输出路径进行持续学习，提出 Split-Position Knowledge Distillation (SPKD) 方法； 将知识蒸馏拆分为首词概率锁定与后续温和分布，解决输入不匹配导致的首词偏差和梯度放大问题，并在多种模型与任务上验证其优越性； 采用低秩适配器 (LoRA)、统一/分裂蒸馏、温度缩放、梯度几何分析以及空输入/伪输入的存储原型； 在 CLINC150、Standard CL、Long-Seq CL、TRACE-8 等分类与混合生成任务上，使用 Qwen、Gemma、Llama、T5 等四大模型进行实验； 与 SeqLoRA、LwF、O-LoRA、InfLoRA 等基线在 EM、Inv、OP、BWT 等指标上对比，SPKD 在大多数基准上取得最高 EM 并显著降低无效输出，特别在 InfLoRA 上提升 12.42 分； 限制在于固定温度、仅在提示词首词位置锁定、未对模板开头的首词进行特殊处理，且未动态调节温度，实验范围仍受限于所选任务与模型。

---

## 787. DiscoAgent: LLM-Based Agents That Discover Context to Operationalize Theory in Trace-Based Learning Analytics

**arXiv ID:** 2612.14896 | [PDF](https://arxiv.org/pdf/2612.14896v1)

**作者:** Dominik Glandorf `[一作]` (EPFL), Tanja Käser `[通讯]` (EPFL)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Time Series`

本研究设计并评估了一个基于代理 AI 的框架 DiscoAgent，用于自动发现数字学习环境中的上下文，并将学习理论（如自我调节学习）操作化为可解释的基于轨迹的指标。 创新点在于：① 通过代理 AI 的浏览器和终端工具实现主动的上下文发现与针对性追问；② 构建了任务需求、支架、界面约束三维的上下文分类模型；③ 将代理 AI 与专家协作的多层级互动模式映射到人机团队化理论，提升理论操作化的可扩展性和可审计性。 技术手段包括：Claude Code LLM 作为核心推理器；外部工具实现网页浏览与日志分析；两阶段 pipeline（上下文文档生成 → 指标设计与代码实现）；Evidential-Centered Design (ECD) 框架指导构造-证据映射；以及对生成指标的手工评估与机器学习预测分析。 使用了六个浏览器基础数字学习环境的数据集：Glacier Journalism、Intro to Coding Lab、Linear Algebra Course、Pensée、PharmaSim、Spectrophotometry Lab，各自包含不同学习者群体、教学设计、日志结构和学习成果。 评估方法包括：与非代理 LLM、静态 LLM/VLM、随机基线、非专家人类以及 AutoML 进行比较。结果显示：代理 AI 在上下文问题上准确率达 92.6%，在指标构造相关性上 86%，但 76% 的指标在证据完整性上存在问题；在预测学习成果时，代理 AI 与非代理 LLM 的表现相近，均优于手工设计指标；专家对实现代码的信任度最高。 局限性包括：① 上下文分类模型未能完整覆盖所有证据-构造映射，导致指标在证据提取上仍有误差；② 评估单一专家完成，缺乏交叉验证；③ 实验仅进行一次，未充分捕捉 LLM 随机性；④ 未考虑社交情境和日志设计的多样性；⑤ 需要更多迭代与人机交互验证。

---

## 788. High-Fertility Languages Reason in Compressed, Load-Bearing Chains

**arXiv ID:** 2612.13913 | [PDF](https://arxiv.org/pdf/2612.13913v1)

**作者:** Sameer Mohamed `[一作]`, Adam Weinberger `[通讯]`

**关键词:** `Computation and Language` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

研究多语言链式推理中高token化率语言的推理长度是否与token化效率成比例，发现其推理长度相对英语是子比例的，并通过回译压缩后传递给英语模型实现更短推理。 提出并验证“子比例压缩”现象，证明非英语推理在token化负担下并未退化，而是更加稠密；进一步通过跨语言回译实现跨语言稠密压缩的可转移性。 使用截断探测（truncation probe）评估推理链载荷，采用自翻译与回译对比控制，利用QLoRA微调对学生模型进行压缩训练。 使用多语言MMLU-ProX问答数据（阿拉伯语、泰语、孟加拉语、印地语、特卢固语）及ARC-Challenge外部测试。 在500题in‑distribution上，压缩模型推理长度比原始模型短23.9%（±4.3%），准确率仅低1.6%（±2.0pp）；在OOD ARC上，推理短19.6%但准确率下降3.1%（±0.8pp）；与未调优基模型相比，未显著提升效率‑准确率权衡。 局限包括：仅在单一学生模型和单一基准上验证；跨学生、跨家族泛化仅单跑；数据规模和外部任务范围有限；“稠密度”构造尚未细化成可量化的推理步骤特征。

---

## 789. RFspkSSM: Spiking State Space Models for Efficient Radar Target Recognition

**arXiv ID:** 2612.15153 | [PDF](https://arxiv.org/pdf/2612.15153v1)

**作者:** Praval Gupta `[一作]` (Indian Institute of Technology Tirupati), Ayon Borthakur `[通讯]` (Indian Institute of Technology Guwahati)

**关键词:** `Machine Learning` `Recognition` `Pose Estimation` `Spiking Neural Network` `Ordinary Differential Equation` `Multimodality` `Point Cloud` `Time Series` `Benchmark`

提出并实现了一系列面向毫米波雷达感知的尖峰状态空间模型（RFspkSSM），其核心是第二阶振荡尖峰状态空间模型OscSpikeSSM。 创新点包括：稳定受限的欠阻尼二阶振荡动力学、尖峰反馈与减法复位的结合、以及将尖峰状态空间模型应用到雷达原始信号、点云、热图、IMU多模态等多种感知任务。 技术手段包括：SiLIF/AdLIF神经元参数化、LinOSS振荡状态空间、可学习的频率选择前端、双向/多轴扫描、尖峰交互、脉冲-频率自适应与梯度代理。 使用的主要数据集包括：AOPHand、mmFiT、MMActivity、Google Soli、MMVR、EgoHands、Aircraft Marshalling 等十余个雷达基准。 与基准模型（如SpikingResFormer、Mamba、EfficientNet-B1、ResNet18等）进行对比，RFspkSSM 在手势识别、姿态估计、3D 运动捕捉、信号处理等任务上均达到或超过最优准确率，同时参数量减少 68–126 倍、能耗下降 3–5 倍、推理延迟仅略有提升。 局限性主要包括：实验主要在模拟/离线数据上验证，未在真实边缘硬件上进行实测；对极端噪声或复杂环境下的鲁棒性待进一步验证；以及模型在多模态融合时的计算资源分配仍需优化。

---

## 790. Steering Frozen Vision-Language-Action Policies via Training-Free Instruction Write-Back

**arXiv ID:** 2612.14234 | [PDF](https://arxiv.org/pdf/2612.14234v1)

**作者:** Yu-Fan Lin `[一作]` (University at Albany, SUNY), Ming-Ching Chang `[通讯]` (University at Albany, SUNY)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Prompt Engineering` `Image`

在冻结的视觉-语言-动作（VLA）策略上实现无训练的推理时干预，通过将自身指令-中性提示差值写回图像键值（KV）来强化指令信号； 创新点在于识别并利用VLA中图像KV携带的弱指令信息，提出固定范数写回（r=0.45）机制，实现对指令偏置的训练免费纠正； 技术包括前缀双向注意、KV写回、固定范数缩放、指令对比分析、实验室模拟推理； 使用LIBERO模拟环境中的两杯颜色场景、四个LIBERO-CF子任务（Spatial、Object、OOD、长时程LIBERO-10）进行评估； 与未干预、随机/相同大小写、动作引导、Pathway‑Separated Guidance等基线比较，指令写回在颜色场景上从50.8%提升至94.2%，在LIBERO‑CF上平均成功率从11.4%提升至22.8%，超越对齐引导17.5分； 局限包括仅在模拟环境验证、依赖于图像KV携带指令的Type‑A模型、对长时程任务有4.05点的标准任务性能下降、对Type‑B模型无效、对真实机器人实验尚未验证。

---

## 791. SoLO: Single-lookahead Latent Humanoid cOntroller for Robust Trajectory Tracking

**arXiv ID:** 2612.14127 | [PDF](https://arxiv.org/pdf/2612.14127v1)

**作者:** Yuhao Chen `[一作]` (University Of Waterloo), Yifeng Xu `[通讯]` (Independent Researcher)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Time Series`

提出SoLO，一种仅使用单个前瞻目标的中层控制接口，通过稀疏奖励和参考状态库训练，使冻结的潜在技能先验能够在多种路径跟踪与时序轨迹跟踪任务中工作。 创新点在于：① 极简的接口（单点前瞻）而非时间窗或速度命令；② 将速度控制通过距离-速度校准实现可调；③ 用稀疏奖励和动态初始化增强鲁棒性；④ 证明过度约束会降低高速度性能。 使用冻结的PULSE潜在技能先验、PPO强化学习、对抗式运动捕捉数据压缩、纯追踪与MPPI高层规划、稀疏奖励与速度平衡初始化。 基于PULSE所训练的SMPL humanoid数据，50条人工生成路径（闭合、贝塞尔等）与1300条真实篮球运动员根轨迹（AMASS+体育轨数据）做评估。 与PACER（10点窗口密集奖励）和PULSE速度指令接口对比；SoLO在50条路径上CTE平均下降至0.20m，完成率90.6%，PACER为0.46m、78.9%；在篮球轨迹上SoLO首次尝试完成率为65.8%，最终96.1%，PACER 31.7%/69.7%，PULSE 8.8%/22.3%。 仅在模拟SMPL humanoid和固定PULSE先验下验证；新的先验或硬件平台需要重新训练中层策略并重新校准速度；物理机器人实验未进行。

---

## 792. OmniSyntax: Code as a Unified Multimodal Representation for Agents

**arXiv ID:** 2612.15424 | [PDF](https://arxiv.org/pdf/2612.15424v1)

**作者:** Yuanhao Ban `[一作]` (University of California, Los Angeles), Cho-Jui Hsieh `[通讯]` (University of California, Los Angeles)

**关键词:** `Machine Learning` `Robotic Intelligence` `Representation Learning` `Transformer` `Large Language Model` `Agentic AI` `Vision Language Model` `Vision-Language-Action Model` `Image` `Video` `Audio` `Multimodality` `Point Cloud` `Mesh` `Tabular`

提出一种训练无关的框架，将音频、视频、图像、三维扫描和机器人场景等多模态输入转化为可执行代码，使用编码代理（reconstructor）生成程序并通过可执行渲染器自检，随后由解码代理（solver）仅读取这些程序进行推理或控制。 创新点在于把可执行代码作为统一、可解释且可检验的跨模态表示，消除了对专门的编码器和对齐训练的依赖，使得模型能够无缝处理未训练过的模态、实现跨模态融合以及零样本迁移。 技术上采用迭代式代码生成（利用工具箱进行分析、草稿、渲染与比较），结合多种编程语言（Python、JavaScript/Canvas、SVG、Blender Python）和对应的可执行渲染器；解码代理通过语言模型读取文本代码并直接给出答案或机器人动作。 使用的评测数据集包括：ICQ-Highlight（音视频图像），JointAVBench（音视频问答），MultiModalQA（图像+表格），MSQA（图像+3D扫描）以及Ditto-Bench（图像+机器人状态）；还构造了多视图融合任务MMSI-Bench。 通过将生成的程序与原始媒体输入在同一基准任务上对比，计算官方指标（召回、准确率、EM、任务成功率等），发现大多数模型在程序上能达到或略优于原始媒体基线，尤其在跨模态融合（如图像+表格、图像+3D、图像+机器人）和利用无音频模型读取音频程序的情况下表现突出。 局限性包括：程序生成的质量高度依赖编码代理，优秀的多模态感知并不保证高质量程序；执行器和工具箱对复杂动态场景的支持有限；程序规模大时调试与执行成本高；当前方法尚未覆盖更高维度或实时的模态。

---

## 793. Genius-Holo: Unified Robot Learning with Semantic World Prediction

**arXiv ID:** 2612.15208 | [PDF](https://arxiv.org/pdf/2612.15208v1)

**作者:** Jianyu Wang `[一作]` (Jingshuo.ai), Lu Chen `[通讯]` (Jingshuo.ai)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Mixture of Experts` `Vision-Language-Action Model` `Flow-based Model` `Vision Language Model` `Auto Encoder` `Image` `Video` `Text` `Multimodality`

提出了Genius‑Holo，一种Mixture‑of‑Transformers（MoT）结构的世界-动作模型，能够联合学习视觉‑语言理解、世界预测和动作生成，并使用统一的理解塔进行任务条件编码； 创新点包括：①将所有任务条件（图像、文本、动作）统一编码于单一理解塔，实现理解、预测与控制的联合优化；②设计Temporally Consistent Representation Autoencoder（T‑RAE）生成可解码、语义丰富且时间一致的视频潜在空间；③采用多任务联合预训练与后训练，提升动作学习与视觉预测的互补性； 使用技术包括：MoT双塔架构、T‑RAE（含STA Pooling与TCA Decoder）、预训练的视觉‑语言模型（Qwen3‑VL‑2B）、3D RoPE、流匹配（flow matching）训练、UniPC去噪、以及自监督视觉/动作目标的联合优化； 训练与评估数据集：预训练使用视觉‑语言数据、机器人演示、第一人称人类数据以及无动作视频；后训练在LIBERO、RoboTwin 2.0以及四个真实世界操纵任务（Stack & Nest Cups、Unscrew & Pour、Ball Relay、Fold Clothes）上进行； 与VLA与WAM基线在LIBERO、RoboTwin 2.0上对比，Genius‑Holo在四个LIBERO套件的平均成功率达到99.2%，在RoboTwin 2.0的平均成功率为92.6%，分别比最强基线提升0.5–0.6个百分点；在真实世界任务中平均成功率为80%，比基线π₀.₅提升17.5个百分点； 局限性包括：训练和推理过程依赖大量预训练和后训练数据，计算成本高；改进幅度相对较小，主要体现在细粒度语义与物理动力学的统一；未在更复杂或长时序任务中充分验证，且对动态环境的鲁棒性仍有待进一步提升。

---

## 794. Content-Stratified Evaluation of Adapted Neural-Codec TTS for Health Communication in Low Resource Languages

**arXiv ID:** 2612.14602 | [PDF](https://arxiv.org/pdf/2612.14602v1)

**作者:** AbdulQahhar Abimbola Okenla `[一作]`, Abiodun Adereni `[通讯]`

**关键词:** `Computation and Language` `Generation` `Recognition` `Transformer` `Supervised Fine-Tuning` `Audio` `Text`

评估OuteTTS和Qwen3‑TTS在豪萨语、约鲁巴语、伊博语和尼日利亚皮钦语中的健康信息语音合成效果。 提出内容分层评估和小规模识别验证相结合的多维评估框架，揭示模型在不同语言和内容类型下的优势与局限。 采用OuteTTS的LoRA适配与DAC‑token条件化，以及Qwen3‑TTS的多码本语音分词器与可训练说话人token，均基于同一语音资源进行训练。 使用项目自收集的Echo Speech录音，包含每种语言两名训练说话人和一名评估说话人，以及25个均衡的内容任务。 通过四结果A/B判断、内容分层打分和识别检验比较模型，OuteTTS在多数语言的决定性偏好上占优（67–98%），但Qwen3‑TTS在医学术语准确率和生成速度上表现更好。 局限包括识别测试样本单一、评审者覆盖不均、适配方案差异导致的混杂、bootstrap样本量有限，以及对模型架构的因果结论尚未充分验证。

---

## 795. Graph-Based Evidence Retrieval and System 1 Decisions for Insurance Question Answering in Persian and English

**arXiv ID:** 2612.15075 | [PDF](https://arxiv.org/pdf/2612.15075v1)

**作者:** Mohammad Reza Rasouli Sadr `[一作]` (K. N. Toosi University of Technology), Maryam Abdolali `[通讯]` (K. N. Toosi University of Technology)

**关键词:** `Computation and Language` `Retrieval` `Graph Neural Network` `Retrieval-Augmented Generation` `Graph` `Text` `Benchmark` `Finance Related`

研究在伊朗和新加坡保险条款检索问答中通过证据图扩展、分支路由和证据重排序提升检索与回答准确度与成本。 创新点是将跨章节/表格链接的证据图与RAG结合，加入置信门控分支路由和多级重排序实现更完整证据覆盖与成本控制。 用到检索增量生成（RAG）、图搜索、跨编码器重排序、置信门控路由、SubQ/ Gemini决策模型、BERT/Embed 2个语种的稠密检索。 使用伊朗保险法规20条与新加坡Etiqa保单67条构建两份证据图，并制作400道中英混合问答基准。 对比四个管线（P1–P4）评估PPR、CER与Acc，并比较成本/延迟；结果显示图扩展提升Acc 17‑19%，路由降低成本，重排在英语言上进一步提升Acc。 限制包括模型与检索设置仅在该基准上验证，未隔离图链接对Acc的独立影响，且对不同司法/产品差异与实时更新成本缺乏评估。

---

## 796. Autonomous Driving as Physical AI Coach for High-Performance Driving

**arXiv ID:** 2612.14212 | [PDF](https://arxiv.org/pdf/2612.14212v1)

**作者:** Makoto Suminaka `[一作]` (Toyota Research Institute), John Subosits `[通讯]` (Toyota Research Institute)

**关键词:** `Human-Computer Interaction` `Autonomous Driving` `Video` `Time Series`

研究利用真实的自动驾驶车辆在极限驾驶条件下进行示范，比较乘坐式实车观察与仅观看视频两种学习方式对驾驶员高性能驾驶技能的影响。 创新点在于首次将近摩擦极限的自动驾驶车作为可重复、可体验的教学代理，并在真实车辆环境中验证其能通过身体感知促进驾驶员的控制限度再校准，超越传统视频学习。 采用基于非线性模型预测控制（MPC）的自动驾驶系统，车辆为改装的 Toyota GR Yaris，使用 OxTS RTK‑GPS/IMU 进行高频状态估计，实验在 Fuji Speedway 赛道上进行。 数据集为实验期间自行采集的驾驶轨迹、车速、侧向加速度、制动扭矩等原始传感器数据，以及对应的视频记录，未使用公开数据集。 采用被试间设计（N=8，分为 4 人 AD 乘坐组和 4 人视频组），通过圈速闭合率、速度/侧向加速度利用、轨迹偏差、NASA‑TLX 工作量等指标比较；结果显示 AD 组在圈速提升、短期保持和逆向赛道转移等方面表现更佳，尽管样本量小。 局限性包括样本量极小且单一（男性中级驾驶员）、未进行统计显著性检验、缺乏长期跟踪验证、数据来源仅为实验自行采集，且未探讨不同驾驶水平者的适用性。

---

## 797. Nested Radicals and Corecursive Algebras

**arXiv ID:** 2612.14054 | [PDF](https://arxiv.org/pdf/2612.14054v1)

**作者:** Victoria Noquez `[一作]` (Saint Mary's College of California), Lawrence S. Moss `[通讯]` (Indiana University)

**关键词:** `Logic in Computer Science`

论文通过把无限嵌套根式（如 Ramanujan 的 √(1+2√(1+3√…))）建模为一次迭代系统，利用“核心递归代数”(corecursive algebra)的框架，提出一种新的“近似核心递归代数”(approximating corecursive algebra)来评估这类表达式，并在满足一定连续、单调、无界条件时证明其能给出最小解，进而恢复 Ramanujan 身份和多种二次方程根的嵌套根式表达； 创新点在于提出近似核心递归代数的概念并证明其在无法用传统核心递归代数处理的嵌套根式问题上仍能提供下界和收敛性；将“自上而下”的固定点求解与“自下而上”的极限逼近统一，形成一套新的理论工具； 使用了范畴论中的 coalgebra 与 corecursive algebra，利用终极 coalgebra、coinduction、流同态(bisimulation)、Banach 收敛定理等方法，对系统方程求解、序列极限、等价变换等进行严谨证明； 无具体数据集，全部为理论推导与数值示例（如 Ramanujan 3、黄金分割 ϕ 等）； 本工作不涉及实验比较，而是通过形式化证明展示新方法在理论上的完整性与收敛性； 局限性在于核心递归代数本身并非总能唯一解；近似核心递归代数需要函数在第二变量上连续、单调且无界，否则不保证收敛；此外对某些嵌套根式（如二次方程有两个正根的情况）仍需额外技巧。

---

## 798. Ranking Is Not Deciding: Anytime Regret Guarantees for Robot Policy Deployment

**arXiv ID:** 2612.13815 | [PDF](https://arxiv.org/pdf/2612.13815v1)

**作者:** Hamed Khosravi `[一作]` (Georgia Institute of Technology), Xiaoming Huo `[通讯]` (Georgia Institute of Technology)

**通讯引用:** 5369 | [OpenAlex ID](https://openalex.org/A5014880531)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Benchmark`

提出一种名为DRIVE的实验驱动方法，在有限的机器人试验预算下选择并给出高置信度的部署策略。 在每一次实验后即时给出与最佳策略的后悔上界，利用KL基pairwise检验和决策信息率证明理论收敛，并支持多容忍度的“steering”。 采用KL基pairwise检验、任何时间置信区间、share‑tracking与steering的试验分配、以及信息理论下界分析。 使用ArmnetBench（12个SO‑101任务）、TriFinger机器人、LIBERO VLA任务（LIBERO‑10、LIBERO‑Goal）以及记录的实验数据进行验证。 与LUCB、Top‑Two Thompson、EB‑TCε、CO、CAET、Uniform、TTUCB等基线对比，在记录、模拟与真实机器人实验中，DRIVE在绝大多数设置下显著减少试验次数/机器人小时，并保持最优的错误保证。 假设试验独立且成功率固定；对漂移、非二进制奖励或极端小δ情况的适用性尚未完全验证；需要在更大规模策略集上进一步评估。

---

## 799. Detecting Database Migration Non-equivalence through LLM-Assisted Mutation-Score-Guided Testing

**arXiv ID:** 2612.13742 | [PDF](https://arxiv.org/pdf/2612.13742v1)

**作者:** Yuhao Zhang `[一作]` (AWS AI Labs), Jun Huan `[通讯]` (AWS AI Labs)

**关键词:** `Databases` `Transformer` `Large Language Model` `Text` `Tabular` `Benchmark`

本文研究数据库迁移过程中跨方言 SQL 查询的等价性验证，提出一种基于 LLM 的变异测试驱动的测试方法。 创新点在于将大型语言模型用于生成针对查询的测试数据和查询变异体，并通过变异得分进行置信度校准，以指导测试和评估等价性。 采用的技术包括：Claude Sonnet 4.6 与 Opus 4.6 LLM 进行表数据和查询变体生成，变异测试、变异得分、置信度校准以及与 LLM-as-judge 的对比。 实验使用三个跨方言基准：BIRDTrans（MySQL→PostgreSQL）、BUTTERTrans（PostgreSQL→DuckDB）和 BIRDSpider（SQLite→PostgreSQL）。 与仅种子生成和 LLM-as-judge 的对比显示，该方法在平均 FNR 上从 58% 降至 20%，成本约 0.34 美元/查询；变异得分校准提供方向性置信度，但与真实 FNR 存在 6–18% 的误差。 主要局限包括：缺乏真实非等价标签导致正例不完整、变异空间与真实错误不完全对应导致漏检、LLM 生成的不确定性引起非单调性，以及对复杂变异依赖强模型但并非总能提升。

---

## 800. Asking Only When Necessary: Selective Human Intervention for Lab-Protocol-Aware VLA Adaptation

**arXiv ID:** 2612.14004 | [PDF](https://arxiv.org/pdf/2612.14004v1)

**作者:** Yu Zhou `[一作]` (University of Notre Dame), Mengxue Hou `[通讯]` (University of Notre Dame)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning from Human Feedback` `Graph Neural Network` `Vision-Language-Action Model` `Flow-based Model` `Image` `Video` `Multimodality` `Graph`

提出ProtoAsk框架，利用图结构的上下文-动作关系主动请求人工干预以满足未知实验室操作协议，并将人工纠正反馈用于VLA策略微调。 创新点在于将协议意识嵌入关系图预测器，实现无需先验协议规则即可通过在线干预学习何时请求人工，以及利用同一人工反馈同时提升执行策略。 采用多模态视觉语言动作（VLA）预训练策略、基于关系图的GNN+消息传递来预测ASK，利用流匹配损失对VLA进行微调，并通过人机协同更新。 在Kinova Gen3 6-DoF机器人上使用两台RealSense摄像头采集的真实实验室场景，包含三种实验协议（敏感物体上飞、场景变更、接触历史兼容）共计约300个上下文-动作样本。 与随机ASK、连续监督、VLA不做改、深度集、Transformer等基线相比，ProtoAsk在10%漏干预容忍度下ASK次数降低约44%，AUROC提升至0.921，且对新物体/场景的泛化误差仅为0.008。 局限在于仅在单一实验任务和有限协议类型上验证，图结构构建与推理对计算资源有一定需求，且对极端异常或协议变化速率高的环境适应性尚未充分探究。

---

## 801. LORE: Learning to Omit Redundant Experts

**arXiv ID:** 2612.15200 | [PDF](https://arxiv.org/pdf/2612.15200v1)

**作者:** Haoyue Tan `[一作]` (University of Science and Technology of China), Cheng Li `[通讯]` (University of Science and Technology of China)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Transformer` `Mixture of Experts` `Large Language Model` `Text`

该论文提出了 LORE 框架，先在 MoE 模型微调期间通过差异化路由成本正则化让专家变得可有可无，随后再进行专家剪枝，以显著降低存储占用。 创新点在于“先适应后剪枝”策略：为专家分配基于使用频率的路由成本，并在训练中最小化期望路由成本，使模型在保持关键专家功能的同时压缩冗余专家。 使用了路由成本正则化、动态成本更新、基于使用率的全局剪枝、交叉熵任务损失、cosine 形成本函数以及热身调度等技术。 在 OLMoE‑7B 与 Qwen3‑30B 上，分别在代码生成（Evol‑CodeAlpaca）、数学推理（Tulu‑3‑SFT‑Personas‑Math）、医学问答（MedMCQA）和指令跟随（WildChat）四个领域进行域特定微调，评估集包括 HumanEval+、MBPP+、GSM8K、MATH‑500、MedMCQA 验证集、IFEval、Multi‑IF。 与 DiEP、REAP、MoE‑Slimming、MoBE、HC‑SMoE 等五种主流 MoE 压缩方法在相同 25% 与 50% 的剪枝比例下对比，LORE 在两种模型上均取得最高平均分；在 50% 剪枝时相较最强基线提升 3.7%（OLMoE‑7B）和 1.4%（Qwen3‑30B），且在大多数任务上保持超过 96% 的未压缩模型性能。 限制在于：在极高压缩比例（如 75%）下性能显著下降；训练过程需额外维护路由成本和动态更新，增加复杂度；且仅关注专家剪枝，未涵盖专家共享或权重分解等更侵入式压缩方法。

---

## 802. Match Ambiguity as a Pre-Render Warning of Panorama Stitching Failure on Retail Shelves

**arXiv ID:** 2612.14912 | [PDF](https://arxiv.org/pdf/2612.14912v1)

**作者:** Jaivardhan Biyani `[一作]`, Nagadevi S `[通讯]` (SRM Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Image`

研究了在全景拼接前预测拼接失败的预渲染置信度信号，并评估了五个候选指标。 首次提出利用匹配图中图像邻居的匹配歧义度量作为预渲染置信度启发式，证明其对失败检测最具信息量。 使用基于特征的拼接流水线（ASLFeat + RANSAC + 最大生成树），计算几何可行性、覆盖率、画布扩张、最弱 MST 边和匹配歧义等五个指标，并用逻辑回归训练失败检测器。 采用公开的 RemRetail100 v2 零售图像序列（245条序列，207条可用作评估）。 与 OpenCV 置信度、Seam 检查、Doppelgangers++ 学习对检测等基线进行 ROC 曲线比较；匹配歧义单独 AUC 0.829，训练的逻辑回归检测器 AUC 0.855；其他基线表现低于匹配歧义。 局限性包括仅在单一数据集和单一拼接器上验证，评标由单一标注者完成，测试集规模有限，部分分析为探索性实验，未覆盖更多拼接器或多样化场景。

---

## 803. On Channel Estimation in Repeater-Assisted MIMO

**arXiv ID:** 2612.14796 | [PDF](https://arxiv.org/pdf/2612.14796v1)

**作者:** Martin Andersson `[一作]` (Linkoping University), Erik G. Larsson `[通讯]` (Linkoping University)

**关键词:** `Information Theory`

研究单元格 repeater‑assisted MIMO 系统的通道估计，推导可识别的参数化并给出最大似然估计和对应的 Cramér–Rao 下限（CRLB） 首次揭示单个用户–AP、用户–中继、以及中继–AP 通道的相位歧义与标度歧义，并给出仅需两种不同中继增益即可实现可识别性的闭式最大似然估计 采用最大似然估计、Wirtinger 导数求解、Fisher 信息矩阵与 Cramér–Rao 下限分析 无实测数据集，所有结果基于理论模型与仿真验证 通过仿真与传统复合通道估计对比，证明在噪声低或中继增益不等时闭式估计可接近 CRLB，性能优于传统方法 仅适用于单中继单用户场景，未考虑多中继交互、真实多径环境以及相位歧义的外部补偿

---

## 804. ViewLA: Recovering Frozen VLA Performance through Active Camera Control

**arXiv ID:** 2612.14488 | [PDF](https://arxiv.org/pdf/2612.14488v1)

**作者:** Woojin Jang `[一作]` (Seoul National University), Hyung-Sin Kim `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Image` `Video` `Multimodality`

提出一种利用冻结的Vision‑Language‑Action（VLA）策略的相机控制框架，结合机器人几何与VLA特征的轻量预测头，实现相机姿态与焦距的物理校正；通过PreAlign在执行前恢复视角，并在动作块间使用ChunkAlign细化对齐，使得在相机姿态或焦距变化下仍能恢复任务成功。 ①在不重新训练或视图合成的前提下，利用冻结VLA特征与机器人几何实现相机姿态与焦距的物理校正；②提出双阶段对齐机制PreAlign+ChunkAlign，先在执行前对齐，再在执行过程中持续细化；③通过物理重捕取代纯数字视图重建，能够恢复最初不可见的任务内容。 使用冻结VLA的隐藏状态提取二维关键点和焦距比例的轻量预测头；基于前向运动学与投影公式进行PnP式几何估计；使用PTZ相机控制（pan、tilt、zoom）和闭环控制算法；PreAlign与ChunkAlign两阶段对齐机制。 LIBERO四个子套件（Spatial、Object、Goal、Long），每个10个任务，共50个初始状态；在相机姿态扰动（±20°）和焦距比例[0.67,2.0]的仿真数据上进行训练与评估。 与None、Random、AnyCamVLA（基于视图合成）和Homography等基线比较；在S/M/L扰动下，VLA控制平均成功率提升至92.6–96.2%，相较于AnyCamVLA提升0.4–6.5个百分点；在初始可见性缺失场景中，成功率提升至>94%；在相机位移场景中，平均成功率达到≥83.5%。实验表明该方法在大多数场景下显著优于基线。 仅适用于可通过PTZ调节的相机，无法补偿相机中心偏移；依赖冻结VLA特征的预测准确性，关键点可见性不足时会失效；未在真实机器人硬件上验证；缺少对光照、遮挡等真实环境变化的评估。

---

## 805. Chimera: Jailbreaking Text-to-Image Models via Multilingual Syllable Mixing

**arXiv ID:** 2612.14330 | [PDF](https://arxiv.org/pdf/2612.14330v1)

**作者:** Minjae Seo `[一作]` (ETRI), Taekyoung Kwon `[通讯]` (Seoul National University)

**关键词:** `Cryptography and Security` `Generation` `Adversarial Attack` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Text`

提出一种多语言音节混合框架，生成对文本到图像模型的越狱提示。 创新点在于利用共享词素/音节的多语言混合进行关键词混淆，并结合图像引导自适应搜索，既能绕过推理型安全过滤，又能保持原始语义。 技术包括语素/音节级混合、回译过滤、基于VLM的图像层反馈自适应搜索、词表替换以及LLM/嵌入语义相似度判定。 使用从T2I‑RiskyPrompt提取的1657条NSFW提示，涵盖性、暴力、令人不安、非法四类。 与替代式和字符拼接的多语言攻击相比，平均攻击成功率提升至89.1%（AO‑ASR 81.9%），比MacPrompt 13.2%、PGJ 20.2%等提升70+个百分点；在四款商业模型上单独平均ASR在84%–97%之间。 局限包括对LLM检测的依赖、语素/音节混合候选有限、部分关键词语义恢复不完整、无法观察内部模型表示以及多语言资源不均衡导致效果差异。

---

## 806. AI That Belongs to Us: Finding Common Ground in a Swiss Public Dialogue

**arXiv ID:** 2612.14658 | [PDF](https://arxiv.org/pdf/2612.14658v1)

**作者:** Oscar Duys `[一作]` (Change.org), Joshua Z Tan `[通讯]` (Harvard)

**关键词:** `Artificial Intelligence` `Tabular` `Text`

本文通过瑞士国家人工智能对话（SNAD），收集并分析了1,314名瑞士居民在多语言环境下对AI治理与行为的公开意见，探讨公共参与在制定主权AI模型（Apertus）时的作用。 创新点在于将公开、低门槛的多语言民意调查与后续对模型章程的直接影响相结合，并系统评估了不同群体（AI使用频率、年龄、语言）之间的一致性与差异，揭示公共参与在共识与差异之间的细腻动态。 采用了基于Web的交互式调查平台（受Polis启发），结合多选、滑块、自由文本等问题形式，并使用Bootstrap、Raking权重和Permutation检验等统计方法进行分组比较和差异检测。 数据集为SNAD收集的问卷回应，覆盖四种官方语言和英语，共计31道问题，其中16道为固定题目，15道随机呈现；受访者信息包括AI使用频率、年龄、语言、地区等。 方法上通过加权后对比不同子组的支持率，检验同一答案是否在所有组中领先，并利用Permutation检验与logistic/多项式回归确认差异的显著性；结果显示大多数共识在各组中保持稳定，AI使用频率是最显著的分化轴，但整体差异占比极低。 局限性包括样本自选偏差（如日常AI使用者比例高、老年人比例低）、未能对公共参与过程进行深度共创、缺乏因果推断以及对模型实际部署的直接评估，因而研究结论主要适用于指导而非替代正式决策。

---

## 807. Physics-Informed Fine-Grained Alignment for Structure Elucidation in Mass Spectrometry

**arXiv ID:** 2612.14462 | [PDF](https://arxiv.org/pdf/2612.14462v1)

**作者:** Wentao Wei `[一作]` (Sun Yat-sen University), Yuedong Yang `[通讯]` (Sun Yat-sen University)

**关键词:** `Artificial Intelligence` `Drug Discovery` `Graph Neural Network` `Transformer` `Contrastive Learning` `Biomedical Data` `Physics Related`

提出 Physics‑Informed Fine‑Grained Alignment (PiFA) 框架，将单分子 MS/MS 光谱中的峰与分子子结构精细对齐； 通过物理驱动的弱监督（基于碎片模拟）实现峰–子结构的细粒度对齐，解决传统全局对齐的粒度不匹配问题； 使用图神经网络 (GNN) 与 Transformer 编码器，结合物理先验的注意力机制、最大覆盖损失以及多尺度对比学习； 在 MassSpecGym 质谱检索基准以及 C. elegans、Human、A. thaliana 蛋白质组的 MS/MS 数据集上进行实验； 与随机、指纹网络、前向预测、DeepSets、CMSSP、JESTR 等基线对比，PiFA 在 Hit@1、Hit@5、Hit@20 上均超越所有方法，尤其在公式约束场景提升 13.6%–17.0%； 对物理先验的依赖度仍存在，噪声或缺失的碎片模拟会导致性能缓慢下降；模型对超参数（阈值σ）敏感，且目前仅在小分子和肽类 MS/MS 领域验证。

---

## 808. Consistent Multi-Image Multi-Turn Editing with Memory-Conditioned Fusion

**arXiv ID:** 2612.14437 | [PDF](https://arxiv.org/pdf/2612.14437v1)

**作者:** Xingyuan Li `[一作]` (Zhejiang University), Yi Yang `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Transformer` `Diffusion model` `Image` `Text` `Multimodality`

提出一种支持多图像输入和多轮交互的图像编辑框架，能够在每一轮给定新的参考图像和文本指令下，保持属性一致性与视觉质量； 引入跨轮视觉记忆机制（Cross‑Turn Visual Memory），在每一轮中主动检索并融合历史编辑信息，从而避免身份漂移和质量衰减； 基于扩散模型（Diffusion Transformer）进行编辑，并使用上下文与视觉编码器、池化、注意力检索等技术实现记忆检索； 构建了自定义的多轮多图像编辑数据集，包含2214条编辑轨迹（3–10 步）和10700个编辑步骤，图像来自 COCO2017 与 OpenImages，指令由 LLM 生成，伪真值由 Nano Banana Pro 产生； 在 Pico‑Banana 单图像多轮数据集和自建多图像多轮数据集上进行评估，实验对比 OmniGen2、DreamOmni2、Qwen‑2509、VINCIE 等先进方法，指标 CLIP‑I、Clip‑T、DINO 最高，LPIPS 最低，证明方法在视觉质量、语义对齐与身份保持方面优于基线； 局限性包括：需要较大算力（64 A6000 GPU、100h 训练），记忆机制的记忆长度和检索效率对极长序列仍有限制；对生成的伪真值质量依赖，可能在真实场景中存在适配性问题；

---

## 809. TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference

**arXiv ID:** 2612.14213 | [PDF](https://arxiv.org/pdf/2612.14213v1)

**作者:** Yong Wu `[一作]` (China Merchants Bank Artificial Intelligence Laboratory), TengTeng Zhang `[通讯]` (China Merchants Bank Artificial Intelligence Laboratory)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出一种零训练、零显存开销的模板增强式自回归采样框架TESS，用来加速结构化文本生成； 创新点在于将模板中的固定文本直接作为草稿token，通过匹配实现一次性多步验证，省去额外草稿模型训练与显存占用； 利用vLLM框架的speculative sampling，结合预处理模板为静态段、在线匹配算法生成草稿，并在目标模型中一次并行验证； 在20个行业（金融、医疗等）的synthetic redundancy benchmark以及公开结构化生成基准InstructIE、X‑LAM和SOB上进行实验； 与N‑gram、EAGLE‑3和基线对比，TESS在高固定内容场景下实现约1.1x–4.6x的速度提升（平均≈50%），在低固定内容时性能接近EAGLE‑3； 局限于固定文本比例较低或需要长非确定性推理（如Chain‑of‑Thought）的任务，TESS无法提供显著加速；

---

## 810. Performance Evaluation of Multiple-Precision Floating-Point Basic Linear Algebra Computations Optimized for Arm CPUs

**arXiv ID:** 2612.13748 | [PDF](https://arxiv.org/pdf/2612.13748v1)

**作者:** Tomonori Kouya `[一作]` (Otemon Gakuin University), Tomonori Kouya `[通讯]` (Otemon Gakuin University)

**通讯引用:** 122 | [OpenAlex ID](https://openalex.org/A5083237480)

**关键词:** `Performance` `Optimization` `Computational Efficiency` `Benchmark`

实现了Arm Neon/SVE2上的无分支多分量多精度浮点运算，并在Arm和x86上对基本线性代数与LU分解进行加速。 创新点是将Zhang&Aiken的无分支算法与向量化融合，结合FMA减少操作数，并证明二进制32基多分量类型在SIMD上显著提升性能。 使用技术包括Branch‑free多分量算法、FMA融合、ARM Neon/SVE2、x86 AVX2/AVX‑512以及单线程基准。 使用的数据集包括随机密集矩阵、Hilbert矩阵和Frank矩阵，用于性能和数值误差评测。 通过单核基准与串行实现对比，显示在Arm上多分量类型达到11.1×加速，在x86 AVX‑512上达到44.8×，LU分解加速可达18.0×。 局限在于四分量FMA的加速未能在所有机器上达到理论操作计数比，且未覆盖块式或并行LU求解。

---

## 811. EvoHint: Evolving Agent Harnesses through a Learnable Hint Generator

**arXiv ID:** 2612.15347 | [PDF](https://arxiv.org/pdf/2612.15347v1)

**作者:** Ziyan Jiang `[一作]` (Salesforce AI Research), Semih Yavuz `[通讯]` (Salesforce AI Research)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Reinforcement Learning` `Prompt Engineering` `Retrieval-Augmented Generation` `Text`

训练一个能根据agent当前尝试生成并适应其学习进度的反射式提示生成器，并与agent的策略交替更新，利用持久化的经验记忆提升agent在多任务中的表现。 将提示生成视为可学习任务，依赖agent尝试与随后的奖励反馈；通过经验记忆检索并微调提示，使提示与agent协同进化；实现了训练循环中agent与生成器的交替更新。 采用强化学习（GRPO）与自我蒸馏（OPSD）框架，结合策略梯度、注意力机制、提示生成器（SFT/latent-context优化）和经验记忆检索技术。 Search‑QA（NQ、TriviaQA、PopQA、HotpotQA、2WikiMultiHopQA、MuSiQue、Bamboogle）、WebShop（商品选购环境）以及六个数学推理基准（MATH500、AIME24/25、AMC23、Minerva、OlyBench）。 与RLSD/SDAR基线、Skill‑GRPO、SEED等方法对比；在Search‑QA和WebShop上提升每个模型规模平均3–5.6个百分点，在数学推理上平均提升3.1个百分点；在不同模型规模和训练目标下均保持优势。 需要额外的记忆存储与检索开销；推理阶段若不使用提示/记忆，性能仍有下降；检索质量对某些任务（如Search‑QA）影响较大；生成器性能受训练数据和记忆更新策略限制。

---

## 812. MIRA: Multimodal Interleaved Reasoning with Adaptive Visual Tokens

**arXiv ID:** 2612.15131 | [PDF](https://arxiv.org/pdf/2612.15131v1)

**作者:** Kuei-Chun Wang `[一作]` (National Taiwan University), Yu-Chiang Frank Wang `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Vision Language Model` `Multimodality`

提出MIRA框架，在视觉语言模型中实现可自适应的视觉-文本交错推理，利用视觉潜在标记并通过策略优化提升视觉模态选择； 引入可自适应视觉令牌的交错推理以及Interleaved Reasoning Policy Optimization（IRPO）——通过F1令牌奖励和视觉对齐正则化共同指导模态选择，突破固定模板瓶颈； 使用视觉基础模型（SAM、DINOv2、Depth Anything v2）对齐视觉潜在标记，交错监督微调（SFT），Group Relative Policy Optimization（GRPO）强化学习，F1基奖励和对齐正则； 43k Gemini 3 Flash合成的交错推理轨迹（来自Visual CoT、SPAR‑7M等），以及Vision SR1‑47k、SAT等用于RL的多模态问答数据； 在多项视觉中心基准上，MIRA平均比Qwen2.5‑VL‑7B提升7.4个百分点，CV‑Bench 3D深度/距离子任务提升12.8个百分点；模态选择F1从0.64提升至0.81，显示出更精准的视觉模态调用； 仅覆盖三种视觉模态，无法满足所有感知需求；合成轨迹和伪标签可能存在误差，需进一步扩展模态与改进监督策略。

---

## 813. Optimal Tournament Dilation and Sparse Oriented Spanners

**arXiv ID:** 2612.15227 | [PDF](https://arxiv.org/pdf/2612.15227v1)

**作者:** Arnold Filtser `[一作]` (Bar Ilan University), Alon Spector `[通讯]` (Bar Ilan University)

**关键词:** `Computational Geometry`

构造了一种确定性多项式时间算法，生成满足任意有限度量空间的有向锦标赛（tournament），其有向稠密度（oriented dilation）至多为 3/2；并基于该锦标赛进一步得到稀疏的有向支撑子图（spanner），在一般度量空间上实现 (3k−3/2)-稀疏支撑子图，在线性双重维度度量空间中实现 (3/2+ε)-稀疏支撑子图。 关键创新在于：① 使用只含 3 或 4 条边的循环按三角形权重排序进行贪心定向，显著简化了原先的 5/3 上界构造；② 通过“兼容循环”与“兼容性”分析直接证明 3/2 上界的最优性；③ 将锦标赛的证人循环与无向支撑子图通过三角形加权图 K_Δ 关联，实现从无向支撑子图到有向支撑子图的直接稀疏化。 主要技术包括：
- 贪心按三角形权重排序定向含 3/4 条边的循环；
- 兼容循环与兼容性判定；
- 构造三角形加权图 K_Δ 并在其上使用经典的贪心无向支撑子图算法；
- 通过 WSPD（Well-Separated Pair Decomposition）实现双重维度度量空间的稀疏化；
- 证明证明与已知下界 3/2 的匹配。 论文未使用具体实验数据集，所有结果均为理论分析；考虑任意有限度量空间，特别是具有常数双重维度的度量空间（如 Euclidean d 维空间）。 与之前的 5/3 上界相比，该方法实现了最优的 3/2 上界；与已知下界 3/2 匹配；相较于基于回程支撑子图的随机算法，本文得到确定性算法且在稀疏度上与期望 O(n log n) 的回程支撑子图相比更优；在一般度量空间中得到 O(n^{1+1/k}) 条边，双重维度度量空间中得到 O(ε^{-D} n) 条边。整体性能：多项式时间、稀疏度与拉伸因子均为最优或接近最优。 局限性包括：
- 运行时间虽为多项式，但对大规模实例可能仍显慢（最坏情况枚举 O(n^3) 条三角形）；
- 仅适用于度量空间，未讨论非度量（一般图）情形；
- 对 Euclidean 空间的下界 2√3−2 仍未被击破，算法在 Euclidean 点集上未必最优；
- 需要预先计算所有三角形权重，若点集规模很大可能成本高；
- 稀疏化步骤基于无向支撑子图，若无向支撑子图本身稠密，整体稠密度仍可能偏高。

---

## 814. GENIE: Letting Coding Agents Out of the Bottle for Hardware Design

**arXiv ID:** 2612.15051 | [PDF](https://arxiv.org/pdf/2612.15051v1)

**作者:** Maximilian Jakob Heer `[一作]` (ETH Zurich), Jonas Dann `[通讯]` (ETH Zurich)

**关键词:** `Hardware Architecture` `Optimization` `Computational Efficiency` `Large Language Model` `Agentic AI` `Text` `Tabular` `Benchmark`

本文提出了一个基于 FPGA shell（Coyote v2）与大型语言模型（LLM）驱动的端到端代理系统（agentic system），通过自然语言需求自动生成、验证、优化并部署可在数据中心环境中直接使用的加速器。 创新点在于：① 将 Shell 的硬件抽象层与 LLM 代理相结合，形成一个分层、受信任的闭环；② 设计了三阶段流程（spec、design、build gate），实现交互式需求澄清、沙箱化的代码生成与多级外部反馈；③ 引入可配置的外部工具调用（HLS 合成、仿真、资源/时序估计）和排行榜，显著降低了代理的误报率和时间成本。 主要技术包括：Coyote v2 FPGA Shell、Bubblewrap 沙箱化、LLM 代理（Claude、DeepSeek、Kimi、GPT-6.2 Sol 等）、高层合成（Vitis HLS）、RTL 设计、shell‑accurate 模拟、外部工具调度与预算管理、排行榜与构建门控（partial‑reconfig P&R）。 使用的数据集：AES-CTR、Snappy 压缩/解压样本、CSV 解析（DuckDB 生成的表）、CRISM 光谱像素标签；测试数据通过与 OpenSSL、Google Snappy、DuckDB、NASA CRISM 官方数据对应的样本生成。 比较方法：在同一签名卡（design card）上，使用不同 LLM（Opus 5.5、Sonnet 5.5、DeepSeek、Kimi、GPT-6.2 Sol、mini‑swe‑agent）与不同设计语言（HLS/RTL）进行多次实验；评估指标包括部署正确率、时序闭合率、资源利用、实现吞吐（目标 4.16 GB/s）及成本。结果显示：91 % 的设计满足硬件正确性与时序闭合，72 % 进入 10 % 以内吞吐目标；Opus 在吞吐上略快于 Sonnet；RTL 设计往往更小且更省时；开放权重模型效果不及闭源顶尖模型。 局限性：① 仍需依赖高质量 Shell 与 CAD 工具链；② 对复杂算法的自动翻译精度有限，尤其是状态管理与资源估计；③ 外部工具调用与 P&R 仍耗时，影响迭代效率；④ 对低功耗、低资源占用的场景支持不足；⑤ 代理在缺乏外部反馈时易误优化，导致时序失败。

---

## 815. SRCE: Sensor-Relative Context Encoding for Ultra-Sparse LiDAR Object Detection

**arXiv ID:** 2612.14576 | [PDF](https://arxiv.org/pdf/2612.14576v1)

**作者:** Xin Zhao `[一作]` (Tsinghua University), Diange Yang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Supervised Fine-Tuning` `Point Cloud`

本文提出 Sensor-Relative Context Encoding (SRCE)，通过利用激光雷达的原点和附近测得的表面作为几何参考，编码周围返回点的支持度、径向分布以及相对高度，并将该上下文信息融合到检测特征中，从而提升远距离稀疏目标（仅1~5个返回点）的检测性能。 创新点在于：①将激光雷达原点作为统一的径向参考点，保留目标周围返回点的方向信息；②用附近观测到的表面高度提供局部垂直参考，形成相对高度特征；③采用共享编码器和条件残差融合模块，使测量上下文在特定范围和点数下被选择性注入特征，避免全局参数过拟合；④在单帧检测框架下实现无额外传感器或历史信息的稀疏目标识别提升。 技术方法包括：稀疏点云特征提取（基于FSDNet/FSHNet的BEV表示）、共享 9→64→128 编码器、条件残差融合、范围和点数阈值选择、以及自适应稀疏特征扩散。 使用的数据集为 nuScenes、Waymo 以及 STF（含逆风、雪、雨等恶劣天气场景）。 与 CenterPoint、VoxelNeXt、SAFDNet、适配的 DSVT 以及原始 FSHNet 进行对比。实验显示，在 40–50 m 区间、1–5 个返回点的稀疏目标上，SRCE 将车辆检测提升 3.06%、行人检测提升 10.98%，并在同一阈值下分别将车辆与行人 FP/帧降低 0.0189 与 0.0468；十类稀疏平均 AP 提升 0.4076%。这些改进在 5 个不同 FP 预算点均保持稳定。 局限性包括：①仅在有限的 5 轮训练预算下验证，未见多种随机种子稳定性；②跨数据集效果受目标数量与类别不均衡影响；③恶劣天气样本量小，无法充分评估鲁棒性；④仅处理单帧雷达扫描，未结合时序或多模态信息；⑤条件残差阈值设定较为经验化，可能对不同传感器配置需重新调优。

---

## 816. Market-Merit-Preserving Control Selection for AC Optimal Power Flow Using Explainable and Physics-Informed Graph Neural Networks

**arXiv ID:** 2612.14794 | [PDF](https://arxiv.org/pdf/2612.14794v1)

**作者:** Mohamed Abuella `[一作]` `[通讯]` (Independent Researcher), Mohamed Abuella (Independent Researcher)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Explainability and Interpretability` `Graph Neural Network` `Graph` `Tabular` `Benchmark` `Physics Related`

本文提出了一种两阶段、市场保留的控制选择框架，用于在IEEE 300节点电网上解决AC-OPF问题，重点在于先激活电压与无功控制，再根据需要选择有功控制以满足网络安全约束。 创新点在于：①引入市场保留的两阶段层级结构，确保在可能的情况下不改变市场上已确定的有功发电量；②将物理信息嵌入的图神经网络（GNN）与可解释方法（GNN-Grad、GNN-SHAP、Global GNN-SHAP）结合，用统一的“轮次”预算对不同控制选择方法进行公平比较；③通过大量Sobol采样训练单一GNN surrogate，实现跨负荷水平的统一预测。 主要技术包括：物理信息化的图神经网络、有限差分AC灵敏度、梯度解释（GNN-Grad）、局部SHAP、全局SHAP，以及基于子模函数的贪心覆盖算法；AC-OPF求解采用SLSQP+Newton–Raphson的迭代。 使用的是IEEE 300节点基准电网，包含300个节点、283条线路、128个变压器、69个发电机，三种负荷水平（1.0×、1.1×、1.2×）进行实验。 与全空间优化（294个控制变量）对比时，三种负荷下：①在1.0×时四种方法均可消除所有违规，成本与全空间相差不到0.01%，而全空间仅降低0.5%成本但需调整1600MW有功；②在1.1×时，Global GNN‑SHAP在成本（821,044.4 $/h）和有功调整（943 MW）方面优于全空间；③在1.2×时，四种方法均未完全可行，Global GNN‑SHAP留下最少违规（58），全空间留下43，但需调整842 MW。计算时间与全空间相近，说明选择方法在时间上并未带来显著优势。 局限性包括：单次实验、求解器迭代上限导致结果不完整；缺乏基准内部点OPF参考解，无法判断违规是否本质不可行；热限阈值为构造值；变压器升压比例视为连续；仅在训练负荷水平上验证，未测试未见负荷或多次随机种子。

---

## 817. SCALE: Size-Conditioned Approximation of Data Shapley via Local Expansions

**arXiv ID:** 2612.14248 | [PDF](https://arxiv.org/pdf/2612.14248v1)

**作者:** Xiaokai Mao `[一作]` (Zhejiang University), Jinfei Liu `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Classification` `Data-Centric Learning` `Image` `Tabular` `Biomedical Data` `Benchmark`

提出了SCALE框架，通过构建不同大小的共享参考模型，使用局部展开近似训练集的Shapley值； 创新点在于不需要每个子集的重新训练或采样，利用连续权重空间的泰勒展开与组合概率实现解析求和； 核心技术包括连续权重松弛、一次与二次局部泰勒展开、梯度与Hessian求解、解析期望计算以及路径积分解释； 在七个分类基准（包括二分类的乳腺癌、糖尿病，以及多分类的葡萄酒、无线、手写数字、CIFAR‑10、Fashion‑MNIST）以及带噪声标签的CIFAR‑10 MLP上进行评估； 与采样估计（Monte Carlo、Truncated Monte Carlo、SVARM等）和影响力估计（Largest‑S、All‑S）比较，SCALE‑M1在RMSE上比采样估计低2.3×–323×，在相同时间下显著加速（最高×200）； 局限性包括对凸正则化模型的依赖、二阶近似不一定提升准确度、路径积分与离散Shapley之间的属性误差，以及对大规模非凸深度网络的理论保障不足。

---

## 818. Contact Mechanics of Highly Deformable and Dynamic Robots via Strain-Based Modeling

**arXiv ID:** 2612.15202 | [PDF](https://arxiv.org/pdf/2612.15202v1)

**作者:** Anup Teejo Mathew `[一作]` (Khalifa University of Science and Technology), Federico Renda `[通讯]` (Khalifa University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Computational Efficiency` `Ordinary Differential Equation` `Time Series` `Mesh` `Physics Related` `Benchmark`

构建了一套可用于混合软硬机器人（软体与刚性连杆）的全流程接触力学仿真框架，能够在大变形、高动态运动下实现安全、精确的物理交互。 创新点包括：
• 采用 GVS（几何可变应变）模型将软体表示为几何精确的可压缩杆；
• 引入 Lagrangian Convex Decomposition (LCD)，使软杆在碰撞检测中可视为一系列刚性凸代理，直接复用刚体碰撞库；
• 在 IMEX 时间积分下实现两种接触求解器：NCP-ADMM（严格补偿）与 ICF（可拉伸弹性），并统一处理滚动/转动阻尼、闭链、关节极限、长度控制电缆及坐标控制关节；
• 将上述所有模块集成到开源 C++ 引擎 SoRoSim++，实现高效、可扩展的软硬机器人仿真。 核心技术：
• GVS 几何可变应变建模与 Zanna Collocation 逼近；
• LCD 通过在参考配置下预设凸代理实现快速碰撞检测；
• NCP-ADMM（基于 Pinocchio）求解非线性互补性问题；
• ICF（lagged Irrotational Contact Field）求解凸优化问题；
• IMEX 半隐式时间积分；
• 关节/电缆约束通过同一线性代价函数统一求解；
• 所有求解器在多维约束下仍保持一次性线性系统解。 数据集与测试：
• 6 个数值基准（软杆跌落、碰撞摆锤、悬杆、弹性自碰、连续体抓取、摩擦时刻）；
• 与 PyElastica（离散 Cosserat 螺杆）和 SOFA（有限元）对比；
• 3 个完整混合机器人案例（抓取器、柔腿四足、双臂 DLO 操作）；
• 真实实验：Franka 机器人+柔性连续体 + 轨迹采样 + 位移记录，进行标记跟踪误差评估。 比较方法：
• 在相同材料、阻尼、摩擦参数下，使用相同时间步长 h=1~2 ms；
• 通过误差（杆长度百分比）和实时因子 (RTF) 对比；
• SoRoSim++ 的 NCP-ADMM 与 ICF 在所有基准上误差 ≤ 4% rod length；
• 速度：NCP-ADMM 2.4–12.3×快于实时，ICF 2.4–12.3×快于实时；相比 PyElastica 17–250×快；与 SOFA 4–5 orders 速度提升；
• 实验误差：整个实验 RMS 标记误差 2.5% rod length。 局限性：
• LCD 代理不随杆形变而变形，导致在大变形时代理间出现间隙或重叠；
• 接触几何在速度级别显式求解，引入 O(h) 几何误差，需较小时间步；
• 目前未建模电缆-导向孔摩擦、非均匀刚度、柔体内部非线性材料等细节；
• 对于大量接触或高度冗余的场景，NCP-ADMM 迭代会变慢；
• ICF 需要手动调节弹性参数，且滞后式摩擦在滑动-抓握切换时可能不够准确。

---

## 819. Secretary with Predictions: Optimal Robustness under Perfect Consistency

**arXiv ID:** 2612.14669 | [PDF](https://arxiv.org/pdf/2612.14669v1)

**作者:** Zhengbin Chen `[一作]` (Shanghai University of Finance and Economics), Zhihao Gavin Tang `[通讯]` (Shanghai University of Finance and Economics)

**关键词:** `Data Structures and Algorithms` `Optimization` `Sequential`

本文针对带有预测的秘书问题，在完美一致性要求下提出最优的鲁棒性分析与算法设计，证明两条预测（最佳候选人及第二佳候选人）足以达到最佳鲁棒性，并给出了对应的随机与确定性算法。进一步扩展到平滑竞争保证，提升了此前的常数基准，并给出单预测下的最优鲁棒性。 创新点包括：
1) 引入“哨兵”问题并求解最优阈值策略，得到最优鲁棒性常数 S*≈0.306；
2) 证明仅用两条预测即可实现 S*，而单条预测只能达到 W*≈0.284，填补了两条预测与全量预测之间的缺口；
3) 设计了兼具完美一致性与鲁棒性的随机算法和确定性算法，并给出其在平滑竞争下的性能提升；
4) 在确定性情形下首次给出 0.25 的最优鲁棒性，并给出不需知道错误度的确定性变体。 技术手段主要为：
- 随机化时间阈值策略与动态决策树分析；
- 哨兵问题的贝叶斯最优与极小极大转换，得到全局最优阈值序列；
- 归约与数值-序号转化（numerical‑to‑ordinal reduction）以及对预测误差的误差度量和区间检查；
- 通过对事件的概率计算与积分求解实现鲁棒性与竞争比的闭式下界；
- 对确定性算法使用基于位置的截断与“提前接收”机制。 本工作为理论论文，未使用实际数据集，而是对随机顺序模型下的抽象候选人值进行数学分析。 比较方法：与以往算法（Fujii & Yoshida 0.215，Karisani 等 0.221，Choo & Ling 1/3）进行常数基准对比。本文在随机预测下实现了 0.306（两条预测）和 0.284（单条预测）的鲁棒性，明显优于此前最优常数；在确定性下实现 0.25 的最优鲁棒性，超过了已知上界 1/3。平滑竞争保证方面也将误差相关项与鲁棒性常数结合，提升了整体性能。 局限性包括：
- 仅考虑完美一致性约束；若放宽至一般一致性程度，最优鲁棒性仍未知；
- 对于多条预测的通用鲁棒性与误差折衷（R(C) 的完整描述）仍未完全解决；
- 算法主要在理论模型下验证，缺乏对实际在线系统的实验评估；
- 硬件或实现复杂度分析未展开。

---

## 820. How Many Failures Make a Problem Hard? Sampling-Aware Filter-by-Failure Benchmark Construction

**arXiv ID:** 2612.14233 | [PDF](https://arxiv.org/pdf/2612.14233v1)

**作者:** Abhishek Anand `[一作]` `[通讯]` (Meta), Abhishek Anand (Meta)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Text` `Benchmark`

研究在对 benchmark 进行 “失败过滤” 后，参考模型在新评测时仍能解答的比例（残留准确率）并给出量化方法与设计规则。 提出残留准确率的理论定义为通过 Pass@k 曲线的离散风险，且通过无偏公式估计、Beta-binomial 与 ZIBB 拟合实现对残留准确率的估计与外推；给出基于失败次数的阈值设计规则，并验证了 token 预算、模型与池子差异对残留准确率的影响。 主要技术包括：离散风险理论、无偏估计（formula‑free）、Beta‑family 与零膨胀 Beta‑binomial（ZIBB）模型、bootstrap 置信区间、仿真验证、以及多模型与多 token 预算的对比实验。 使用两类数学题集：MATH‑500（500 道整数答案题）与混合池（MATH‑500、AIME 2025/2026、DAPO‑Math‑17k 等），共 2,400+300 道题；评估了四个开源模型（Qwen3‑1.7B、R1‑Distill‑7B、Qwen3‑4B‑Inst、Olmo‑3‑7B‑Inst）以及一次 32B 模型的补充实验。 对比实验显示：单次失败仅能将残留准确率压至 15–24%；需 4–5 次失败才能把其降至约 5%（token 预算为 4k–8k），若 token 预算更低可显著提升残留准确率；采用 ZIBB 估计时在 8 次失败时可逼近 2% 或 1% 的目标；多模型同时过滤并未消除残留。实验结果与仿真一致，且多 seed 与多 token 预算对残留准确率有显著影响。 局限性包括：仅评估了有限的开源模型与数学题集；token 预算多处低于官方建议，导致多数失败为截断；零膨胀模型与 Beta‑binomial 对极端小 p 的假设不确定；外推至更小残留目标依赖多次尝试且未完全校准；不同 prompt、温度与 seed 的变化对结果有影响，但未系统覆盖。

---

## 821. The Implicit Bias of Normalized Momentum Mirror Descent for Separable Linear Classification

**arXiv ID:** 2612.14387 | [PDF](https://arxiv.org/pdf/2612.14387v1)

**作者:** Yixuan Yang `[一作]` (Zhejiang University), Song Li `[通讯]` (Zhejiang University)

**关键词:** `Machine Learning` `Classification` `Optimization` `Ordinary Differential Equation` `Image`

研究了带正则化动量的镜像下降（NMMD）及其连续动力学（NMMF）在可分线性分类问题中的隐式偏置，证明无论EM时间尺度或动量参数如何，它们的归一化权重都收敛到由镜像几何决定的最大间隔方向； 阐明动量仅影响优化轨迹而不改变隐式偏置，并给出了不同EMA时间尺度、步长指数以及势能齐次度下的收敛速率，首次在非线性网络上验证了镜像几何对解选择的影响； 采用镜像下降理论、Bregman距离、正则化动量与EM平均、指数尾损失、绝对齐次势能等连续与离散动力学分析方法； 使用可分高斯数据、MNIST四七二分类数据以及CIFAR-10飞机与汽车二分类数据进行实验； 通过与独立求解的最大间隔解对比验证NMMD收敛到相同方向；实验显示步长指数越小收敛越快；在两层ReLU网络中，当镜像几何与评价几何匹配时，归一化间隔显著最大； 仅适用于完整批量、二分类可分线性问题；未覆盖小批量、复数分类或不可分数据，且动量在非线性模型中的隐式偏置仍未完全解析。

---

## 822. Loss Goes Down, the Robot Picks the Wrong Bowl: Embodied Priors Make Coding Agents Lifelong Robot Learners

**arXiv ID:** 2612.14682 | [PDF](https://arxiv.org/pdf/2612.14682v1)

**作者:** Zirui Li `[一作]` (Nanyang Technological University), Chen Lv `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Reinforcement Learning` `Contrastive Learning` `Agentic AI`

提出了通过嵌入式先验（阶段结构、对比探针、配对验证）指导编码代理，实现机器人在部署后持续学习且不遗忘旧任务。 创新点在于将机器人调试思路抽象为可编程工具，使代理能够在观测界面上获得行为层面的因果诊断，而非仅凭训练日志；并基于诊断设计阶段化回放规则。 使用阶段索引的回放、对比探针（指令/布局/状态/模块替换）以及配对验证的损失阈值；同时采用现有的π_0.5 VLA 模型与适配器微调。 在LIBERO-Spatial 数据集上进行四个连续任务的评估，任务包含不同布局与目标碗的配置。 与仅使用训练遥测的代理相比，嵌入式先验代理在新任务上取得最高50/50成功率，同时在原有150条任务中保持53/68的完成率，整体成功率与均匀回放相当（151/200）。 局限性包括仅在仿真环境验证，任务数有限，未评估长时间任务流或真实机器人；此外对先验参数（如阶段划分阈值）需手工设定，可能影响迁移性。

---

## 823. PRUDENT-Nav: A Deliberative Harness for Reliable Lifelong Embodied Navigation

**arXiv ID:** 2612.14496 | [PDF](https://arxiv.org/pdf/2612.14496v1)

**作者:** Mingjie Han `[一作]` (East China Normal University), Yang Li `[通讯]` (East China Normal University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Reinforcement Learning` `Simultaneous Localization and Mapping` `Multimodality` `Point Cloud`

提出了 PRUDENT-Nav，一种验证驱动的终身导航系统，通过闭环决策、经验重用和成本感知探索提升导航可靠性 创新点包括：验证门控决策循环（VGDL）将候选评估、视角定位与到达验证整合；双视角情景记忆（DPEM）实现请求条件的历史经验重用；成本感知探索（CAE）在探索时权衡潜在收益与路径代价 采用固定 GPT‑4o 视觉‑语言模型，3D-Mem 记忆框架，VSA/IGPA 视角定位方法，POM/PnP 目标定位，强化学习式探索权衡 在 GOAT‑Bench、HM3D‑v2 和 HM3D‑OVON 三个基准上进行评估 与多种先进方法对比，PRUDENT-Nav 在 GOAT‑Bench 1 m 评价下实现 81.65% SR、55.50% SPL，较基线提升 11.9% SR；在 HM3D‑v2 取得 81.10% SR、38.28% SPL，超过 SysNav；在 HM3D‑OVON 达到 63.35% SR、30.01% SPL，超越 HarnessVLN 局限性包括：依赖模拟器定位和路径规划，未验证真实场景鲁棒性；对视觉歧义、遮挡敏感；验证失败不一定能完全恢复；探索权衡未保证全局最优

---

## 824. AgenticVBench Pro: Can AI Agents Deliver Real Post-Production Jobs in Professional Apps?

**arXiv ID:** 2612.14340 | [PDF](https://arxiv.org/pdf/2612.14340v1)

**作者:** Zongheng Cao `[一作]` (Philo Labs), Xinyu Hu `[通讯]` (Philo Labs)

**关键词:** `Multimedia` `Agentic AI` `Vision Language Model` `Large Language Model` `Video` `Audio` `Multimodality` `Benchmark`

构建了 AgenticVBench，包含 53 个来自真实项目的完整后期制作任务，并通过专业编辑师的判分器对完成的编辑结果进行逐项打分。 创新点在于：①将后期制作任务放置在真实专业软件（CapCut、DaVinci Resolve、Premiere Pro、Kdenlive）中执行，②采用部分信用的多维度评分体系，③同时对比 12 种前沿编码代理和 3 种产品自带视频代理，评估它们在真实任务中的表现。 技术上使用计算机使用代理（CUA）通过截图、鼠标键盘与 CLI 交互来操控 NLE；利用 Whisper 语音转写、音频测量工具、Python 脚本等实现多模态检测；构建 VLM 判断器 Gemini 4 Hydrogen 作为自动化评分辅助。 数据集为 53 个真实后期制作任务，涵盖创作者/品牌视频、短片、AI 生成影片等多种类型；每个任务提供客户简报、起始项目文件和媒体素材，并附带最终已发布的编辑版本作为参考。 比较方法：对每次运行的渲染和项目文件进行评分，评分者与发布版对齐后计算分数；通过盲测与专业编辑师的排序进行对齐检验，Spearman 相关系数 0.97。性能方面，最佳编码代理平均得分 0.39（创作者/品牌视频）或 0.29（短片），仅 4/12 代理能够交付可接受编辑，整体与人类专家仍有显著差距。 局限性包括：①缺乏播放回放功能导致代理无法通过听/看自检；②视频专用环境尚未展现优势；③评分器使用单一专业编辑作为参考，未覆盖多样化编辑意见；④VLM 判断器同时是评估对象，可能引入偏差；⑤任务规模虽大但仍局限于 4 款软件，难以覆盖全部行业用例。

---

## 825. CLEER-Text: An Empirical Framework for Estimating Closed-Model Inference Energy from Pruned Proxies

**arXiv ID:** 2612.15475 | [PDF](https://arxiv.org/pdf/2612.15475v1)

**作者:** Nidhal Jegham `[一作]` (Sustainable AI Group), Sasha Luccioni `[通讯]` (Sustainable AI Group)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

本文提出 CLEER 框架，通过将闭源 AI 模型映射到开放权重的 MoE 模型代理并在模拟部署环境中测量功耗，来估算闭源模型在预填充和解码阶段的能耗（单位：Wh/token）并给出置信区间。 创新点在于：① 用“活跃参数修剪”在小型 GPU 节点上精确重现大规模分布式推理的算力和功耗；② 结合 k‑近邻聚类与多维特征（Omniscience 准确率、上下文窗口、发布时间）对闭源模型大小进行有监督估计；③ 通过基于观测 TPS/TTFT 逆向推算批次与功耗曲线，构建闭源模型在真实部署条件下的功耗分布；④ 为 TPU 系列模型提供基于公开能耗披露的 Monte Carlo 估算方法。 主要技术手段包括：活跃参数剪枝、GPU 能耗采样（pynvml）、k‑NN 聚类、曲线拟合与逆推、贝叶斯/蒙特卡洛模拟、统计置信区间推断。 使用的数据集包括：① 16 个开放权重 MoE 模型（从 20B 到 2.8T），在 NVIDIA B200、B300、H200 三种 GPU 上测得 TPS、延迟、功耗；② MMLU Pro 作为输入提示样本；③ Artificial Analysis 收集的闭源模型 TPS/TTFT 分位数；④ Google Gemini 的能耗披露数据。 与 EcoLogits、Greenpixie、How Hungry is AI 等方法对比，CLEER 在 92% 的覆盖率、21% 的中位误差、75% 的模型落在代理区间内、几何平均偏差仅 1.13 倍，显示出更高的估计精度与更合理的可信区间。 局限性包括：① 代理模型无法完全模拟真实部署的 KV 缓存与外部缓存；② 只针对已知硬件（H200、B200、B300）和公开的 MoE 模型；③ 对极大模型的推理条件依赖假设，可能忽略特定架构优化；④ TPU 估算基于公开披露，缺乏实测；⑤ 估计以 100 token 为基准，长 prompt 的能耗可能被低估。

---

