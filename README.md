# arXiv Daily Summary

![Last Commit](https://img.shields.io/github/last-commit/arxivsub/arXivSub_daily_arxiv?label=Updated)
![Arxiv](https://img.shields.io/badge/arXiv-Papers-B31B1B.svg)
![Python](https://img.shields.io/badge/Powered%20By-Python-3776AB?logo=python&logoColor=white)
![Views](https://komarev.com/ghpvc/?username=arxivsub&repo=arXivSub_daily_arxiv&label=Views&color=brightgreen&style=flat)
![License](https://img.shields.io/badge/license-MIT-green)

> 最后更新时间: 2026-12-07 | 今日论文总数: 741

> 更多内容请访问 [arXivSub](https://arxivsub.comfyai.app/)

---

## 1. The Corrupted Yardstick: Clean References Can Mislead Head Attribution under Audio-Pipeline Corruption

**arXiv ID:** 2612.07640 | [PDF](https://arxiv.org/pdf/2612.07640v1)

**作者:** Tu Vo `[一作]` (KC Machine Learning Lab), Chan Y. Park `[通讯]` (KC Machine Learning Lab)

**关键词:** `Sound` `Representation Learning` `Transformer` `Vision Language Model` `Audio` `Image` `Multimodality` `Benchmark`

研究了在音频-文本模型（如CLAP）受到噪声或传输破坏时，如何在不训练的情况下通过修改注意力头来恢复性能，并比较两种因果诊断信号的可靠性； 首次系统性评估文本锚定的跨模态因果信号与单模态一致性信号在多种破坏环境下的表现差异，并揭示“同路参考”可能失效的机制； 采用冻结两塔模型的注意力头消融、基于log‑softmax目标的因果信号、统一的rank‑2子空间投影修复，以及对多种模型架构（GLAP、CLAP、CLIP、音频LLM）进行实验； 使用ESC‑50、UrbanSound8K、FSD50K、GTZAN、TAU、NSynth、RAVDESS、ImageNetV2、Oxford‑IIIT Pets、CIFAR‑100 等 28,106 条音频与图像样本； 对 105 条不同 backbone×pipeline×dataset 条件进行配对 bootstrap 比较，结果显示文本锚定信号在大多数破坏环境中平均提升约0.4%准确率，且在脆弱 backbone 与高质量任务中优势更显著； 效果幅度有限（数个百分点），对极低性能或非编码瓶颈任务无效，信号对噪声类型高度依赖，需针对目标架构与任务进行验证，且未提供对脆弱 backbone 的预测方法。

---

## 2. Not Your Average Agent: Play-style Conditioned Decision Transformers

**arXiv ID:** 2612.07179 | [PDF](https://arxiv.org/pdf/2612.07179v1)

**作者:** Sara Karimi `[一作]` (King AI Labs - Microsoft Gaming), Amir H. Payberah `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Transformer` `Agentic AI` `Prompt Engineering` `Sequential`

提出一种基于Decision Transformer的可控风格生成框架StyleDT，用来在游戏自动测试中生成多样化且符合设定风格的玩法。 核心创新在于：①使用全长轨迹编码器学习连续风格潜变量；②训练条件先验将设计师指定的高层控制映射到潜变量分布；③将潜变量作为soft prompt注入DT，实现推理时可控且多样化的行为。 技术包括Transformer编码器/解码器、Gaussian潜变量、条件先验（MLP）、行为克隆+KL正则化训练、soft prompt条件化Decision Transformer。 使用MiniGrid自定义环境的离线轨迹数据（包含武器、伪装、靴子、传送等多种策略），轨迹由预训练RL模型产生并标注风格控制向量。 与PromptDT、ControlDT、单风格BC、SORL等基线对比，StyleDT在成功率、风格实现率（SAR）和控制信度上与或优于单风格专业模型，同时保持统一模型的可插值与泛化能力；实验表明其控制信度和风格一致性显著高于直接控制或示例提示方法。 仅在相对简单的网格游戏上验证，缺乏对复杂真实游戏和真实玩家数据的测试；潜变量空间在某些风格混合时可能出现重叠导致不理想的插值结果。

---

## 3. Compositional Embodied World Models via Implicit Coupling

**arXiv ID:** 2612.07233 | [PDF](https://arxiv.org/pdf/2612.07233v1)

**作者:** Shaopeng Yi `[一作]` (Beijing Institute of Technology), Wei Dong `[通讯]` (Beijing Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `World Model` `Ordinary Differential Equation` `Time Series`

本文提出一种通过隐式耦合实现的组合世界模型框架，能够在不重新训练的前提下，将已学习的机器人动力学模型与不同的负载模型通过六维空间力矩接口实现无缝耦合； 创新点在于：①引入零力矩响应模块保持机器人模型在无外力时不变；②采用一次线性化隐式求解实现跨实体的双向一致性；③提出按需梯度重算机制，使得求解过程可微且高效； 使用的技术包括：差分式模拟、空间向量力矩理论、线性化Newton步、同步状态更新、自动微分重算（梯度重构）、MuJoCo物理仿真； 主要数据集为MuJoCo仿真环境下的Unitree G1机器人与三种负载（零自由度的偏心架、单自由度倒立摆、双自由度摆动架）的控制轨迹； 与多种基线（冻结模型、单向驱动、显式耦合、松弛迭代、联合训练、Oracle）对比，结果显示在零样本情况下该方法在整体误差上平均降低64–77%，显著优于显式耦合与松弛迭代； 局限性包括：仍对根坐标漂移敏感；仅验证了无接触的负载情况，对接触与摩擦的动态响应需进一步扩展；

---

## 4. Compatible Constraint Pools Direct Unseen Capability Formation

**arXiv ID:** 2612.07274 | [PDF](https://arxiv.org/pdf/2612.07274v1)

**作者:** Mian Wang `[一作]` `[通讯]` (Wuhan Polytechnic University), Mian Wang (Wuhan Polytechnic University)

**关键词:** `Machine Learning` `Representation Learning` `Data-Centric Learning` `Transformer` `Supervised Fine-Tuning` `Text`

研究了在不同训练池（相互互补的约束）下Transformer模型在未见目标上的功能读数变化，并通过模数乘法、链式关系、无梯度搜索以及对外语词汇的语义约束等实验验证联合训练能产生未见目标的能力，而分阶段训练则无法实现。 创新点在于提出“兼容约束池”框架：兼容性决定功能解，训练算子将约束写入共享状态，训练池决定是否联合激活约束；证明该框架对梯度和无梯度算子均适用，并将其应用于语言学习的语义词典生成。 使用了两层四头的Transformer（约107k参数）配合AdamW梯度下降，以及无梯度的种群搜索（population evolution strategy）；评价指标包括对数似然、强度边距和端点准确率。 数据集包括：9,216条非零模数乘法等式（分为两互补池）；16个对象组成的链式关系（长度1~32）；三域各16对象的关系集合；以及8个属性的英文与32个外语词汇的混合语料。 比较方法：对比联合训练 vs 单池训练 vs 阶段式分离训练，评估未见目标的准确率与边距；对比梯度下降 vs 种群搜索，评估链长32的端点精度；对比语义连贯、阻塞、随机、反事实四种约束场景，评估外语测试的准确率。性能方面，联合训练在所有种子下均能在未见目标上达100%准确率；梯度与种群搜索均能获得32链端点精度；语义连贯训练在外语测试中可达99.8%准确率。 局限性：实验规模受限于人工构造的符号任务，未在真实大规模自然语言或视觉任务中验证；对兼容约束池的自动识别与调度仍是挑战；仅在有限模型规模和算子类型下测试，未探究更大模型或其他训练算子对结果的影响。

---

## 5. Integral Fréchet Distances for Surfaces

**arXiv ID:** 2612.06628 | [PDF](https://arxiv.org/pdf/2612.06628v1)

**作者:** Chun Sen Liu `[一作]` (Pennsylvania State University), David M. Williams `[通讯]` (Pennsylvania State University)

**关键词:** `Computational Geometry` `Optimization` `Mesh`

本文研究了两种积分Fréchet距离的曲面形式，用于在保持拓扑对应和方向一致性的前提下，降低局部异常点对曲面相似度评估的影响； 创新点在于将曲线的积分Fréchet距离推广到参数化曲面，并在受速度限制的方向保持同胚映射空间内证明两种距离分别满足混合三角不等式和加法偏移三角不等式； 技术手段包括：速度受限的方向保持同胚映射、Gram矩阵与特征值约束、非线性优化（MATLAB内点法）、贝塞尔曲面构造、Gauss‑Legendre 双重积分、以及基于格点的双线性插值； 实验数据集采用自定义的张量积Bezier曲面，具体包括三条对称的高度差异曲面（g_A、g_B、g_C），用以验证距离的数值性质； 方法比较：通过计算三角差值（标准、混合、加法偏移）来检验三角不等式，实验结果显示两种距离在不同速度限制下均满足其对应的改良三角不等式，而标准三角不等式仅在速度限制为1时成立，整体性能与理论分析一致； 局限性包括：不满足标准三角不等式，优化求解受初值影响可能陷入局部最优，计算复杂度较高，且未在真实医学或CAD大规模数据上进行验证。

---

## 6. RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement

**arXiv ID:** 2612.06917 | [PDF](https://arxiv.org/pdf/2612.06917v1)

**作者:** Keli He `[一作]` (National University of Defense Technology), Ting Wang `[通讯]` (National University of Defense Technology)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Text`

本文研究了大型语言模型在包含旧事实上下文时的知识回滚现象，并提出一种阶段性后编辑框架RSR-Edit来抑制回滚。 创新点在于将回滚拆解为三阶段（早期MLP键漂移、中层传播、晚层提取），为每一阶段设计独立目标，并通过有序梯度投影实现多阶段协同优化。 采用定位-编辑（locate‑then‑edit）编辑器、基于旧答案重复前缀的定位技术，以及早期、中层、晚层的约束正则化和有序梯度投影。 使用扩展的CounterFact（CF‑a）和ZsRE‑a数据集，模型为Llama‑3‑8B‑Instruct、Qwen2.5‑7B‑Instruct和Qwen2.5‑14B‑Instruct。 与CoRE、Uniform‑HS等基线以及五种定位-编辑方法（ROME、MEMIT、PMET、r‑ROME、AlphaEdit）对比，RSR‑Edit在大多数场景下显著提升对诱导前缀的鲁棒性，保持或略提升干预有效性，鲁棒性提升约5–10%。 局限性包括：鲁棒性提升可能伴随局部性下降；对不同前缀、模型的迁移性能仍有限；未处理多事实冲突或更复杂动态上下文的回滚情况。

---

## 7. Unified Continuous Diffusion for Multimodal Modeling

**arXiv ID:** 2612.06732 | [PDF](https://arxiv.org/pdf/2612.06732v1)

**作者:** Jiho Park `[一作]` (KAIST), Seungryong Kim `[通讯]` (KAIST)

**关键词:** `Artificial Intelligence` `Generation` `Transformer` `Diffusion model` `Flow-based Model` `Vision Language Model` `Image` `Text` `Multimodality`

本文研究了一种统一的连续扩散模型（Unified Continuous Diffusion），在语言与视觉任务上均使用连续扩散生成，并将其与自回归和离散扩散的统一多模态模型进行对照实验。 创新点在于将语言和视觉生成统一为相同的连续扩散过程，减少模态竞争，实现全长文本的并行去噪与长度感知，从而显著提升视觉生成和长篇字幕的质量。 使用技术包括ELF流匹配的连续扩散语言模型、T5 Encoder或T5词表嵌入作为文本潜在空间、SigLIP2编码器与RAE作为视觉潜在空间、x-prediction的流匹配目标、分类器无关引导和长度控制机制。 训练数据涵盖DCLM文本、DCVLM视觉理解（Captioning、VQA）以及10个公开图像-文本数据集（真实、合成、文本渲染），评估使用COCO、DOCCI、DetailCaps、Cambrian VQA等基准。 通过在相同参数规模（1.3B）和训练量（30B token）下与自回归与离散扩散的统一多模态模型对照，实验表明Unified Continuous Diffusion在视觉生成（DPG、FID）、Vision-Centric VQA和长篇字幕上优于两者，而在语言生成、短篇字幕和OCR上略逊。 限制包括仅在单一模型规模和数据混合下实验，未验证更大规模或不同混合；仅评估一种连续扩散方法且未调节损失权重；模型需要预先给定输出长度，缺乏自我终止机制；对长生成策略的进一步研究仍待展开。

---

## 8. Taxonomic and Spatial Geometry in Phytoplankton Monitoring Data

**arXiv ID:** 2612.07058 | [PDF](https://arxiv.org/pdf/2612.07058v1)

**作者:** Ane Cathrine Holst Merrild `[一作]` (Maersk Mc-Kinney Moller Institute), Serkan Ayvaz `[通讯]` (Maersk Mc-Kinney Moller Institute)

**关键词:** `Machine Learning` `Retrieval` `Graph Neural Network` `Tabular` `Time Series` `Graph` `Agriculture Related`

研究了德国海洋环境数据库（MUDAB）中的浮游植物监测数据，评估了树形Wasserstein（Tree‑Wasserstein, TW）距离在不同分类分辨率下对社区比较的鲁棒性，并探讨了基于空间图的图卷积网络（GNN）预测模型。 创新点在于：①将树形Wasserstein度量应用于混合税onomic分辨率的数据，证明其在聚合到更粗一级时能保持社区相似性排序，显著优于传统的Bray‑Curtis距离；②在空间预测任务中引入邻近站点信息的GNN，并通过学习邻居权重门实现对空间依赖的有效利用。 使用技术包括：Tree‑Wasserstein距离、Bray‑Curtis距离、Spearman相关系数检验、检索准确率评估、单节点MLP、季节性基准模型、以及带邻居门控的GNN。 数据集为德国海洋环境数据库（MUDAB）169,015条记录，来自35个监测站点，时间范围为2008‑2024年；研究重点选取了覆盖率最高的10个站点进行空间实验。 比较方法：通过Spearman相关系数ρ评估不同分辨率下社区排名保持程度；通过检索准确率（top‑1、top‑5）检验信息检索能力；在预测任务中使用归一化Tree‑Wasserstein误差衡量模型表现。结果显示：TW在分辨率聚合时ρ≈0.99，BC仅≈0.75；GNN在9/10站点上优于单节点MLP，在7/10站点上优于季节性基准，平均误差为0.33（GNN）vs 0.34（MLP）vs 0.07（基准）。 局限性：仅使用10个站点进行空间实验，模型基准较为简单；未对气候因子、季节波动等外部变量进行深入分析；空间依赖学习仅采用静态邻居权重，未探索动态图学习或连续时间图模型；实验规模有限，缺乏更广泛的数据验证。

---

## 9. When We Don't See the Same Picture: Aligning Agents with Divergent Visual Spaces

**arXiv ID:** 2612.06603 | [PDF](https://arxiv.org/pdf/2612.06603v1)

**作者:** Muhammad Gul Zain Ali Khan `[一作]` (Helmholtz Munich), Zeynep Akata `[通讯]` (Technical University Of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Transformer` `Vision Language Model` `Reinforcement Learning` `Contrastive Learning` `Supervised Fine-Tuning` `Image`

在受五种视觉失真（如白内障、色盲、老年黄斑变性等）影响的图像参照游戏中，研究多模态代理在视觉空间不一致时的对齐方法，并系统比较了离线（SFT、DPO）与在线（KTO、GRPO）后训练策略。 创新点包括：① 构建可复现的受损视觉测试床；② 设计基于对比偏好数据的偏好优化；③ 对离线与在线对齐方法进行第一项系统化对比；④ 通过定性分析验证对齐模型在不同失真下选择与听者感知一致的视觉特征。 技术手段包括：LoRA 适配器、Qwen2.5‑VL‑32B 作为说话者与听者、离线强化学习（SFT、DPO）和在线强化学习（KTO、GRPO）算法、偏好数据生成与对比学习、图像参考游戏框架。 使用的公开数据集有：CLEVR（合成场景）、CUB（鸟类图像）和 ImageNet（自然图像），并在这些数据集上施加上述五种视觉失真。 通过在“目标识别”任务上比较最大测试准确率与验证集选取检查点的准确率来评估方法；结果显示：离线 DPO 在已知失真时提升最显著；在线 KTO 在部分失真上获得峰值提升，GRPO 在所有失真上表现最为稳定；整体均显著优于零样本基线。 局限性包括：① 当听者模型已具高基准性能时，适配收益有限；② 跨数据集迁移存在显著不对称，尤其是从自然图像迁回合成场景表现不佳；③ 需人工生成偏好对，成本较高；④ 仅模拟了有限的失真类型，真实世界视觉障碍多样性未完全覆盖。

---

## 10. Capable but Unreliable: Automated Scientific Peer Review with Consumer-Size LLMs

**arXiv ID:** 2612.07120 | [PDF](https://arxiv.org/pdf/2612.07120v1)

**作者:** David Exler `[一作]` (Karlsruhe Institute of Technology), Markus Reischl `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Review/Survey Paper`

设计并实现了一个自动化的科学论文评审重写循环（R^2L）管道，使用消费级（7–8B参数）LLM在无人工干预的情况下进行评审与重写； 首次系统评估了消费级LLM在迭代评审重写中的可行性与可靠性，并揭示了其在质量提升、内容漂移和错误模式（终止、重复、审稿/操纵）方面的局限； 使用开源评审模型（DeepReviewer‑7B、Llama‑OpenReviewer‑8B、SEA‑E）和作者模型（DeepSeek‑7B、Mistral‑7B、Qwen‑8B、Llama‑3.1‑8B）结合LLM‑Rubric、TF‑IDF、BERTScore、Burrows' Delta等指标评估文本质量与变化； 基于Re^2同行评审数据集的10篇未见论文，生成3000+个重写版本进行评估； 对比人工评分（hjaq）与多模型组合预测，发现单次迭代最高可提升约0.24分，但多数迭代质量下降；内容漂移显著，风格同质化不明显，错误率约18.6%，其中“审稿”和“操纵”错误难以检测； 主要局限包括模型易产生终止、重复、无效输出、操纵与审稿误判，文本长度被压缩导致信息丢失；缺乏对格式一致性的控制；实验规模有限，未覆盖更大或不同学科的场景。

---

## 11. Predictive SaTE: Predicting Link Survival for Traffic Engineering in Dynamic LEO Satellite Networks

**arXiv ID:** 2612.06844 | [PDF](https://arxiv.org/pdf/2612.06844v1)

**作者:** Tyler Burkett `[一作]` (Ohio State University), Ting Zhu `[通讯]` (Ohio State University)

**关键词:** `Artificial Intelligence` `Classification` `Optimization` `Graph` `Time Series` `Tabular`

在动态LEO卫星网络中，先预测每条ISL在下一时刻是否存活，然后将低可信度的链路剔除，再用剩余图生成候选路径并输入相同的流量工程求解器。 ① 将一跳ISL生存预测作为超前的监督学习任务；② 在不改动流量分配器的前提下，将预测结果嵌入路径生成流程；③ 通过满足需求的比例直接量化预测对路由决策的影响。 随机森林链路生存分类器、SGP4轨道传播、线性规划流量工程求解器、k‑shortest路径生成、基于城市对的需求采样。 仿真产生的Starlink Shell‑1 风格星座（72平面、22卫星/平面、SGP4 轨道），配合基于重力模型与Pareto分布生成的城市对需求，以及五个随机种子。 对比基线（直接用G_t生成路径）、预测（先过滤后生成）和oracle（直接用G_{t+1}生成）三种信息策略。平均满足率提升0.3001，逼近oracle的0.3660，达成82.1% 的缺口；死亡链路的精确率0.895、召回率0.851、F1 0.872。 只基于几何距离阈值的标签；缺少真实测量误差、控制平面延迟、干扰、硬件故障；固定链路容量、单一健康阈值；未考虑网关容量、流量反馈、真实运营中的拥塞与重传；因此结果仅在理想仿真环境下可验证。

---

## 12. The Data Processing Inequality for Divergences and its Gap

**arXiv ID:** 2612.07726 | [PDF](https://arxiv.org/pdf/2612.07726v1)

**作者:** Raphael Sayer `[一作]` (University of Tuebingen), Robert C. Williamson `[通讯]` (University of Tuebingen)

**关键词:** `Machine Learning`

本文给出了针对f-散度的数据处理不等式（DPI）的全新证明，并进一步分析了DPI的误差区间； 创新点在于利用凸视角变换的齐性与f-散度的划分性质，完成了完整一般性的证明，并将误差区间表述为一维Bregman散度的积分，扩展至非可微情况； 主要技术包括凸视角变换、划分性质、Bregman散度与f-散度的关系以及积分表示法； 未使用任何实验数据集，全文为理论推导； 未进行实验对比，因该工作为纯理论性质，未给出性能指标； 局限在于缺乏数值实验验证，对实际应用的直接影响尚未探讨。

---

## 13. Governing Dynamics of Asymmetric Trust Evolution in Multi-Agent Systems: Evidence, Inference, and Reliance

**arXiv ID:** 2612.06489 | [PDF](https://arxiv.org/pdf/2612.06489v1)

**作者:** Abir Hadi `[一作]` `[通讯]` (Northern Kentucky University), Abir Hadi (Northern Kentucky University)

**关键词:** `Multiagent Systems` `Federated Learning` `Robotic Intelligence` `Agentic AI` `Large Language Model` `Text` `Time Series`

本文探讨多智能体协作中基于证据的信任边界如何形成、演化，并通过条件分析与实验验证了证据获取、留存和分配对可靠性评估的影响。 创新点包括：①在条件信任框架下给出失败检测延迟的解析上界；②揭示在选择性留存与完整验证下不同潜在可靠性能产生相同可观察历史；③提出并分析了基于分配反馈的能力动力学，证明了在相同基础能力下可能出现稳态的异质能力。 使用的技术包括：概率与统计识别方法、动态系统与稳定性分析、条件独立与偏差校正（Horvitz–Thompson、Rogan–Gladen）以及多阶段实验设计（控制实验与异质协作实验）。 数据集与环境主要为：CORE‑Bench benchmark、OpenRouter提供的 Pi/Codex/Claude‑Code LLM 系统，以及自定义的评估者-代理对实验轨迹。 比较方法：对比未压缩（intact）与压缩（compact）两种工作上下文、固定分配与信任介导分配四种条件，衡量估计分歧（divergence）与RMSE。实验结果显示压缩对估计分歧影响不显著，分配方式在某些情境下略有差异，整体RMSE约 8‑10%。 局限性：实验规模有限，未能完整重构因果链；模型假设（如独立失败、完美验证）与真实协作环境差异；仅在特定 LLM 交互中验证，缺乏多代理真实部署数据；因此结论对更一般系统的外推仍需谨慎。

---

## 14. Real-time estimation of vertical ground reaction force from a 3D-printed piezoelectret insole using causal nonlinear regression

**arXiv ID:** 2612.07176 | [PDF](https://arxiv.org/pdf/2612.07176v1)

**作者:** Omid Mohseni `[一作]` (Friedrich-Alexander-Universität Erlangen-Nürnberg), Mario Kupnik `[通讯]` (Technische Universität Darmstadt)

**关键词:** `Robotics` `Computational Efficiency` `Time Series` `Tabular`

本文通过一种基于物理原理的特征设计，使用三维打印的Piezoelectret鞋垫在不需要步态分割或步态相位信息的情况下，实时估计每个采样点的垂直地面反作用力。 创新点在于①利用电压随力率变化的物理特性直接构造“尾部积分”特征，显著提升估计精度；②在相同的时序窗口（800采样点）下证明非线性模型（如随机森林、二次多项式）相较线性模型可降低一倍以上误差；③给出了针对可穿戴实时控制的内存需求（800采样≈0.8 s）和启动/数据丢失鲁棒性分析。 使用的技术包括：高通低通单向滤波、基于时序窗口的特征工程（延迟、电压差、尾部积分、通道交互），以及多种回归模型（OLS、Ridge、Lasso、二次多项式、FROLS、随机森林、梯度提升树、Gaussian过程回归和 Hammerstein‑Wiener）。 实验数据来自单名男性受试者在跑步机上以5个速度（50–150 %PWS）进行的620 s录制，采样率500 Hz，包含四个Piezoelectret传感器信号和对应的测量垂直GRF。 与先前使用全步长CNN（rRMSE≈9.2 %）比较，本文在相同时序窗口下取得了rRMSE≈6.3 %（within‑speed）和16.4 %（未见速度）且无需步态分割；非线性模型优于线性模型；在不同速度下随机森林表现最稳健。 局限性包括：仅单一受试者、单次实验记录，未验证跨个体或越野行走的泛化；缺少多天或多速率下的漂移与可视化失效评估；对Piezoelectret的粘弹性非线性尚未完全建模；模型仍需在真实可穿戴硬件上验证。

---

## 15. VLPolypSeg: Video-Level Weakly Supervised Polyp Segmentation in Colonoscopy Videos

**arXiv ID:** 2612.07183 | [PDF](https://arxiv.org/pdf/2612.07183v1)

**作者:** Minjae Jo `[一作]` (Seoul National University), Nam-Joon Kim `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Object Detection` `Convolutional Neural Network` `Video` `Biomedical Data`

基于录制级弱监督，利用多实例学习、MedSAM2的类无关提议以及掩码解码器自适应，完成结肠镜视频中的息肉像素级分割。 创新点在于将类无关提议作为辅助空间监督，引入top-k多实例学习提取稀疏时空证据，并通过证据引导的种子选择、双向传播和证据门控实现高效分割；同时仅使用录制级标签训练，完全避免了像素级标注的需求。 使用的技术包括：MedSAM2预训练的视觉编码器与记忆模块、top-k多实例学习与多实例池化、基于提议的教师掩码、掩码解码器微调、证据引导的时间传播、阈值门控、以及基于点提示的掩码生成。 主要数据集为SUN-SEG（训练/验证/测试划分），CVC-ClinicDB（仅正样本），LDPolypVideo（仅框级标注），以及PolypGen（多中心视频）。 与多种基线（Slow R50、X3D-M、SlowFast R50、WSPolypNet等）比较，VLPolypSeg在SUN-SEG综合集上获得78.76% Dice，在CVC-ClinicDB上获得83.03% Dice，在LDPolypVideo上得到51.6% Box Dice，显示出相对于基线显著的性能提升。 主要限制包括：对负样本的跨数据集泛化不足（LDPolypVideo中负样本召回率高），缺乏完全独立的像素级评估，且在长时序高密度标注上的验证有限。

---

## 16. Advancing Multimodal Large Language Models for Oracle Bone Inscription Interpretation via Grounded Chain-of-Thought

**arXiv ID:** 2612.07018 | [PDF](https://arxiv.org/pdf/2612.07018v1)

**作者:** Zijian Chen `[一作]` (Shanghai Jiao Tong University), Guangtao Zhai `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Chain-of-Thought` `Image` `Text` `Multimodality`

本文构建了大规模视觉对齐链式思维(OOBI‑GCoT)数据集，并基于该数据集提出了多阶段视觉推理框架OBIVR，用以提升多模态大型语言模型在甲骨文（OBI）解读任务中的定位与语义推理能力。 创新点在于：①首次将字符级定位、阅读顺序、标点与解释等多种语义层级融合为一套可逐步推理的Grounded CoT体系；②通过两阶段训练（域对齐与阅读引导推理）将阅读路径嵌入生成过程，显著提升了视觉定位与文本解读的解释性与准确性。 采用多模态LLM（以Qwen3‑VL‑8B为基准）+LoRA微调、基于自回归的边框与字符输出、视觉CoT指引的多任务学习、阅读顺序重建以及显式位置监督的训练策略。 使用的数据集包括：OIB‑GCoT（17,491张甲骨文刻字，181k字符级标注）、原始OBIMD与自制补充数据集（合计约19,491张图像）、YinQiWenYuan、PD‑OBS、PictOBI‑20k等评测集。 与多家专利与公开的多模态LLM（GPT‑4o、GPT‑5.4、Gemini‑3.1 Pro、Claude‑4.7、GLM‑5V‑Turbo、Qwen‑V‑32B/8B、AlphaOracle、OracleAgent）在定位、识别、整句解释等指标上进行对比；OBIVR在mIoU、F1‑loc、解释BERTScore等关键指标上均优于基线，整体性能提升近一倍，尤其在字符定位与全句推理上表现突出。 局限性包括：对未知字符（OOV）的识别仍相对薄弱，跨数据集泛化受词表覆盖限制；模型规模提升不一定带来线性性能提升；训练依赖大量人工标注与验证；在极长句或结构极其复杂的甲骨文解读中仍易出现误识别或逻辑跳跃。

---

## 17. Beyond IDV: Mechanism Design for Matchdependent Valuations

**arXiv ID:** 2612.06678 | [PDF](https://arxiv.org/pdf/2612.06678v1)

**作者:** Gagan Aggarwal `[一作]` (Google Research), Aviad Rubinstein `[通讯]` (Stanford University)

**关键词:** `Computer Science and Game Theory`

提出并研究了Matchdependent Valuations（MDV）模型，研究该模型下的机制设计，包括完全可实现的EPIC机制、近似最优机制以及First-Price Auction的价格失衡分析。 首次将价值互相依赖从全球范围转为局部匹配依赖，揭示了在匹配市场中局部信息依赖的结构特性；同时在该框架下证明了在特定单调性与Sub‑oS或Sup‑oS条件下可以实现完全效率，而混合外部性则导致不可实现；进一步给出在单跨越条件下的常数因子近似结果。 采用了Interdependent Public Projects的通用实现性理论、单跨越(Single‑Crossing)、Sub‑/Sup‑oS 结构化分析、Envelope Theorem衍生的付款规则、Smoothness框架的扩展、以及对First‑Price Auction的自定义激励与支付分析。 无实验数据集，全部为理论分析与构造反例。 与传统IDV（全球依赖）及公开项目模型对比，证明在MDV下无需单跨越即可实现效率；对First‑Price Auction在MDV环境下给出常数PoA（在特定结构如s_i·s_j或相同函数f时）并提供负例说明限制；总体性能在满足条件时可达常数近似。 主要限制包括：1）对Mixed Sub‑oS/Sup‑oS实例无法实现完全效率，必须放弃精确最优；2）缺乏对一般可行图和非完美匹配的扩展；3）在某些结构下PoA无法用现有Smoothness框架上界（如Sup‑oS线性情形）；4）对多边界和不对称信号分布的深入分析仍待研究。

---

## 18. The Selection Rule Can Reverse LLM Abliteration Tool Comparisons: A Case Study of Heretic 1.x and 2.0 on Qwen2.5

**arXiv ID:** 2612.06691 | [PDF](https://arxiv.org/pdf/2612.06691v1)

**作者:** Richard J. Young `[一作]` `[通讯]` (University of Nevada Las Vegas), Richard J. Young (University of Nevada Las Vegas)

**关键词:** `Computation and Language` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Text` `Benchmark`

本文重新构建了Heretic 1.x Abliteration工具，并在Qwen2.5系列模型上与Heretic 2.0、外部工具以及社区发布版进行基于Held‑out WildGuard拒绝率的评估。 创新点在于系统量化了选择规则对Abliteration工具比较的影响，并通过重新导出、代码管道对比等细粒度分析揭示了版本与搜索参数对残余拒绝的作用。 技术方法包括权重编辑（方向正交化）、TPE搜索、KL约束、WildGuard判别器以及多种统计检验（如McNemar、Newcombe CI、Holm校正）。 使用的数据集包括972个有害提示（JailbreakBench、XSTest、StrongREJECT、HarmBench、RMCBench/MalwareBench）与350个安全提示的Held‑out集合，并采用MMLU‑Pro、GSM8K、IFEval、HumanEval、MBPP等基准评测。 比较方法通过对WildGuard拒绝率、关键词计数、能力基准分数和教师转移KL进行对照，结果显示选择规则对残余拒绝的影响大于工具差异，Heretic 2.0在多数基准上能降低残余拒绝但代价较大，外部工具效果参差不齐。 局限性包括仅针对Qwen2.5系列模型，搜索预算有限且不同工具使用的提示集与阈值不统一，缺乏人工审计和安全防御评估，使得结果的可比性受到一定限制。

---

## 19. Surrogate Loss Gradient Descent in Variational Inequalities with Linear Approximation

**arXiv ID:** 2612.06909 | [PDF](https://arxiv.org/pdf/2612.06909v1)

**作者:** Ryan D'Orazio `[一作]` (Université de Montréal), Gauthier Gidel `[通讯]` (Université de Montréal)

**关键词:** `Machine Learning` `Reinforcement Learning` `Optimization` `Tabular` `Time Series` `Sequential`

论文研究了在线性函数逼近下，使用有限梯度步数的 surrogate 损失进行变分不等式（VI）和固定点问题的迭代，并给出了对任意梯度步数 k 的收敛性分析和计算最优步数 k⋆ 的估计。 创新点包括：
1) 将 k 步 surrogate 梯度下降视为预测空间中的预条件梯度法，统一了 k=1（TD(0)）与 k=∞（LSPE）两端的分析；
2) 在不要求特征矩阵全秩的情况下提供线性收敛率；
3) 推导了计算最优步数 k⋆ 与外循环代价、外循环/内循环条件数及特征矩阵最小奇异值的显式关系，首次量化多步梯度提升的计算收益；
4) 通过 Lambert‑W 函数给出 k⋆ 的上下界及渐近行为。 主要技术包括：
- 预条件梯度法与半范数分析；
- 对 surrogate 损失进行多步梯度优化的多项式预条件子；
- 结合 Lipschitz 与强单调性推导收敛率；
- 计算最优步数的优化模型与 Lambert‑W 求解；
- 在加权 Euclidean 范数下的推导与坐标变换。 实验使用两类数据集：
1) 二维强凸凹函数的 min‑max 游戏；
2) 100 状态的马尔可夫链（Hu_Berts_markov_chains_ex）用于策略评估（TD 固定点），并通过调整特征矩阵的最小奇异值、γ 与 λ 来检验理论预测。 通过与 α‑descent 框架和现有单步 TD/LSPE 方法对比，展示在不同 k、γ、σ_min、λ 下的收敛速度与壁钟时间。实验表明：
- 对于大外循环代价或弱特征条件，k⋆>1 能显著降低总时间；
- 当 σ_min 下降或 γ 变小、λ 增大时，k⋆ 上升，实验结果与理论公式吻合；
- 单步 k=1 在多数设置下收敛慢且不一定满足 α‑descent 条件。 局限性包括：
- 仅在线性函数逼近与强单调、Lipschitz 条件下证明；
- 对非线性特征逼近或弱单调 VI 的推广仍待研究；
- 计算最优 k⋆ 的解析形式缺失，需数值求解；
- 仅在“内循环梯度步数”是整数的离散设置下评估，连续步长的理论仍未完全覆盖。

---

## 20. DejaVenu: Metric-Free Dynamic Spatial Memory for Mobile Robots in Changing Environments

**arXiv ID:** 2612.06469 | [PDF](https://arxiv.org/pdf/2612.06469v1)

**作者:** Juexiao Zhang `[一作]` (New York University), Chen Feng `[通讯]` (New York University)

**关键词:** `Robotics` `Robotic Intelligence` `Retrieval` `Autonomous Driving` `Graph Neural Network` `Simultaneous Localization and Mapping` `Contrastive Learning` `Image` `Graph` `Benchmark`

提出一种无几何约束、仅使用RGB的空间记忆系统DejaVenu，利用特征空间的地点细胞图聚合视觉经验，并支持对象检索、状态识别和导航； 创新点包括：①用特征空间而非几何坐标构建地点细胞图；②记录访问历史实现对象增删迁移检测；③无需位姿或深度即可在动态环境中持续更新记忆； 使用视觉地点识别编码（如SALAD）、物体分割SAM‑2与SigLIP特征，基于余弦相似度的地点与对象聚合与匹配，图搜索与局部导航策略； 使用自制12场景动态基准DEJA‑VENUE Benchmark、GOAT‑Bench以及两台机器人实验平台； 与11种几何/拓扑记忆对比，DejaVenu在对象状态识别宏F1 74.06，比最强基线高14.3分；在GOAT‑Bench成功率与SPL与基线相当或略优；在真实机器人导航中提升成功率和路径效率； 局限性包括：访问历史将未检测视为缺失，难以区分遮挡与移除；依赖视觉分割、地点识别等模型的准确性；缺乏精确几何支持碰撞规避与细致空间关系，需与几何结合。

---

## 21. Fitting Euclidean Distances with Minimum Disagreements

**arXiv ID:** 2612.07493 | [PDF](https://arxiv.org/pdf/2612.07493v1)

**作者:** Sujoy Bhore `[一作]` (IIT Bombay), Alantha Newman `[通讯]` (ENS de Lyon)

**关键词:** `Computational Geometry` `Optimization`

本文针对给定距离矩阵在固定维度下求最小违背距离的欧几里得度量拟合问题，给出了随机化多项式时间逼近方案； 创新点在于将无限字母的约束满足问题转化为有限字母CSP，并利用实代数几何对取值空间进行分割，实现了在固定维度下的PTAS；同时给出了当维度为输入时的近似不可约束性下界； 核心技术包括随机采样构造控制集、利用实代数几何的量子化与细胞分割、CSP近似算法、递归框架处理低维平面及球面约束、以及多尺度稀疏约束的量化； 该工作为纯理论分析，不涉及具体实验数据集； 论文没有进行实验对比，仅给出了理论上多项式时间与近似误差的保证； 局限性包括：算法在高维（维度随输入增加）时时间复杂度仍指数；对实际大规模实例的可扩展性与实现细节未给出；

---

## 22. Metal and Aperture Integral Equations for Fast Full-Wave Analysis of Shielded Planar Superconducting Circuits

**arXiv ID:** 2612.07521 | [PDF](https://arxiv.org/pdf/2612.07521v1)

**作者:** Diletta Badaile `[一作]` (University of Padova), Riccardo Torchio `[通讯]` (University of Padova)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Physics Related`

提出并实现了金属积分方程（Metal IE）和孔洞积分方程（Aperture IE）两种高速全波求解器，用于对受屏蔽平面超导电路进行快速电磁仿真，并提供开源软件。 将金属表面与孔洞互补的积分方程统一用同一模态传输线模型；利用静态补全、Ewald求和、频率无关组装重用等技术实现频率扫描加速；为孔洞IE推导磁壁图像奇偶性并重新缩放电流核；同时支持电压驱动端口、集成空气桥模型。 基于 Rao–Wilton–Glisson 边缘基函数的 MoM；层状屏蔽介质的模态 Green 函数；Kummer 变换静态补全；Ewald 求和；频率独立矩阵重用；快速矩阵组装。 对比了两个基准布局（两个垫片平面和一个转子单元）的仿真结果，并与有限元（FEM）求解器做对比；没有使用公开数据集，而是自建仿真模型。 在相同收敛误差下，使用基准网格对 Metal IE 与 Aperture IE 的收敛率、内存占用和运行时间进行比较；结果显示 Aperture IE 在制备阶段相对 FEM 快 7.8 倍、每个频率点快 61 倍；Metal IE 相对 FEM 快 5.4 倍制备、每频率点 28 倍。 对高频、复杂三维结构（如多层垂直互连、有限厚度金属）仍有局限；仍需手动构建三角网格；对大尺寸系统内存占用仍较高；未评估极端材料损耗或非线性效应。

---

## 23. BennuFork: Scaling Agent Forks at Development Time for LLM-Free Robot Policies

**arXiv ID:** 2612.07080 | [PDF](https://arxiv.org/pdf/2612.07080v1)

**作者:** Zheng Sun `[一作]`, Lin Shao `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Image` `Video` `Depth Estimation` `Multimodality`

通过“Sprout-and-Graft”协议，利用编程代理在开发阶段多次并行探索并通过预先注册的配对测试筛选改进，最终生成无LLM/VLM调用的机器人控制代码； 1) 将模型推到开发阶段，充分利用计算资源；2) 通过预先锁定的配对测试和非回归条款，避免噪声驱动的误判；3) 在单个代码库中实现多任务共享与重用；4) 将整个流程迁移至真实双臂机器人，实现从模拟到真实的闭环。 并行编程代理（Sprouts）、配对交叉测试门（gate）、基于RGB的多视角度量深度模型（Fine-tuned Depth Anything 3）、代码抽象语法树比较、机器人控制器的抽象框架与任务特定模块、基于观察的闭环程序架构。 RoboDojo Benchmark（54个任务、不同随机化和布局），Seed‑2公开布局用于自测，收集的RGB‑D帧用于深度模型微调，以及从单次演示构建的真实机器人仿真环境。 在Seed‑2自测中，生成的政策取得86.4分、81.0%成功率，超越官方排行榜最佳（74.2/68.9%）。在各能力组中表现尤为突出，长时序和精度组分别提高至83.2/91.2；仅在记忆组与官方相当，泛化组略逊。对比同类模型（如PyRUA‑Lean等）实现了零LLM调用的高效推理。 1) 仅在已知任务和布局上泛化，未覆盖未知任务；2) 门检测仅覆盖保留布局，稀有故障可能被误判；3) 评测受Seed‑2噪声影响，结果可能偏优；4) 真实机器人测试仅为少量案例，缺乏大规模基准验证；5) 开发成本高，需大量模拟批次。

---

## 24. Stochastic threshold sampling of exponential family activations and their gradients for efficient in-memory computing and learning

**arXiv ID:** 2612.06739 | [PDF](https://arxiv.org/pdf/2612.06739v1)

**作者:** Vikrant Jaltare `[一作]` (University of California San Diego), Gert Cauwenberghs `[通讯]` (University of California San Diego)

**关键词:** `Neural and Evolutionary Computing` `Classification` `Computational Efficiency` `Convolutional Neural Network` `Image` `Benchmark`

提出一种基于噪声阈值采样的随机计算框架（SAWY），利用二值/ΔΣ采样器实现多种非线性激活（sigmoid、ReLU、softmax）及其梯度，且在混合信号硬件中仅传输低位二进制样本完成前向与反向传播。 创新点在于：①用噪声阈值采样的期望值等价于累积分布函数，从而得到激活函数；②通过两次采样的XOR实现梯度无偏估计；③ΔΣ采样器提供一阶噪声整形，提升采样效率；④将噪声生成与硬件资源共享，显著降低非线性实现面积与能耗。 技术包括：随机采样（Bernoulli/ΔΣ）、动态比较器、异步噪声生成、噪声整形、噪声阈值的指数族分布、噪声驱动的Winner-Take-All、误差平均化、软最大（softmax）噪声估计、混合信号交叉栅阵列、梯度反向传播的异步取样。 使用的公开数据集有：Yin-Yang（合成）用于浅层网络实验；CIFAR-10用于21层ResNet实验；此外还通过对比 Li 等人 2024 年的随机计算基准进行性能评估。 方法对比：与传统 CIM 方案（ADC+数字非线性）以及 Li 等人 2024 的随机计算基准进行对比。结果显示：在 ν≥10 的采样窗口下，ΔΣ 与 Bernoulli 采样器能在 21 层 ResNet‑CIFAR‑10 上达到约 4% 的验证误差，仅比传统混合信号方案低 1–2% 的能耗；在小网络中，ν=2 时误差约 30% 但能耗显著低；通过增大采样窗口或网络宽度，可将误差降至 2% 以下，性能与全精度网络相当。 限制包括：①需要在硬件上实现可控的噪声源，噪声分布设计复杂；②采样窗口 ν 过小会导致激活/梯度估计偏差，需权衡精度与能耗；③缺乏批归一化、残差连接等常规深度网络技巧，可能影响大规模网络的可扩展性；④仅在小规模合成与 CIFAR‑10 上验证，需进一步验证在更大规模任务和实际硬件平台上的可行性。

---

## 25. DeltaFlow: Extending Systolic Arrays from GEMM to Gated DeltaNet Attention

**arXiv ID:** 2612.06791 | [PDF](https://arxiv.org/pdf/2612.06791v1)

**作者:** Shaowei Gu `[一作]` (Chinese Academy of Sciences), Guoqi Li `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text`

设计并实现了一种名为 DeltaFlow 的可编程 systolic 加速器，能够同时高效执行 GEMM 与 Gated DeltaNet（GDN）注意力运算。 其创新点在于结合硬件层面的状态与中间结果局部复用、权重与输出静态驻留模式以及跨块（cross‑chunk）调度策略，显著降低重复数据访问和执行空洞。 使用了 BF16/FP32 双精度混合算术、OS/WS 计算模式、专用 FP32 辅助单元、双缓冲 DMA 与内存仲裁、以及一套基于 Python 的编译器来生成 DeltaFlow 指令。 主要在 Qwen3.5‑9B 的 GDN attention 核心（32 头、128 维、64 token 一块）上进行实验，同时与 NVIDIA A100 GPU 与 TPU v6e 进行基准对比。 通过与 A100 与 TPU v6e 的 end‑to‑end 有效计算利用率比较，DeltaFlow 在 GDN 上平均实现 38.4% 利用率，分别比 GPU 和 TPU 提升 2.8× 与 10.4×；在 GEMM 上可达 89% 的利用率。 主要限制包括对块大小与模型配置的调度依赖性、实现相对复杂的硬件控制逻辑，以及在功耗与面积上仍低于专用 GPU/TPU 的整体规模。

---

## 26. Sat360: Mask-Guided Text Alignment for Satellite Images

**arXiv ID:** 2612.06606 | [PDF](https://arxiv.org/pdf/2612.06606v1)

**作者:** Brian Song `[一作]` (Brown University), Nathan Jacobs `[通讯]` (Washington University in St. Louis)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Pose Estimation` `Convolutional Neural Network` `Vision Language Model` `Contrastive Learning` `Image` `Benchmark`

提出 Sat360 框架，通过方向性遮罩与跨视角对比学习实现街景全景与卫星图像的细粒度对齐。 创新点在于将视角信息显式编码为方向性遮罩，并采用 intra‑panorama 对比损失，避免手工标注且提升方向感知能力。 使用 CLIP 作为冻结街景编码器，AlphaCLIP 风格的遮罩条件卫星编码器，InfoNCE 损失，结合可选的遮挡感知遮罩。 在 Brooklyn‑Queens 与 VIGOR 两大城市数据集上进行实验，包含数十万对街景与卫星图像。 与 CLIP、RemoteCLIP、GRAFT、AlphaCLIP 等基线对比，Sat360 在跨视角检索、方向估计与开源词汇分割上均取得显著提升，尤其 45° FOV 的方向遮罩取得最佳综合表现。 局限性包括需依赖准确信息的航向元数据、仅在城市/郊区环境验证、对遮挡复杂环境的改进空间不足。

---

## 27. Fully Spiking Model Predictive Control: Solving Constrained QPs with Primal-Dual Neural Dynamics

**arXiv ID:** 2612.06517 | [PDF](https://arxiv.org/pdf/2612.06517v1)

**作者:** Graeme Damberger `[一作]` (University of Waterloo), Chris Eliasmith `[通讯]` (University of Waterloo)

**关键词:** `Neural and Evolutionary Computing` `Optimization` `Robotic Intelligence` `Spiking Neural Network` `Ordinary Differential Equation` `Time Series`

实现了一种完全在脉冲神经网络内求解约束二次规划的模型预测控制器，利用Shifted Legendre多项式压缩优化维度，并通过NEF实现原始-对偶流； 1) 将MPC的QP映射到低阶Legendre系数；2) 在脉冲网络中实现完整的原始-对偶优化流；3) 证明了理想流收敛及误差-神经元数的终极界； 神经工程框架（NEF）、脉冲积分与发射神经元、Legendre多项式投影、原始-对偶梯度流、白化与尺度预处理； 在仿真中使用了质量-弹簧-阻尼（2维）系统和Quanser 3-DOF悬停平台（6维）作为测试平台； 与离线最优MPC（SLSQP）以及冻结QP的收敛时间进行比较。闭环跟踪误差在10%范围内；QP收敛约0.1 s；误差随神经元数呈-1.1幂次下降，表明误差-资源权衡； 仅提供开放环收敛分析，闭环稳定性未完全证明；对偶网络随约束数扩大，限制了解决精度，未来工作需改进。

---

## 28. SMVP: Multi-View Visual Token Pruning for Accelerating Vision-Language Spatial Understanding

**arXiv ID:** 2612.06846 | [PDF](https://arxiv.org/pdf/2612.06846v1)

**作者:** Yunfeng Fan `[一作]` (Pengcheng Laboratory), Jiankun Yang `[通讯]` (Pengcheng Laboratory)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Vision Language Model` `Multimodality` `Point Cloud`

提出一种无训练、无姿态、跨视角联合剪枝方法SMVP，用于多视角下的视觉语言模型。 创新点在于同时保留跨视角空间支持的anchor token并抑制跨视角冗余，仅利用视觉特征实现，无需相机位姿或几何模型。 通过构造全局相似度Gram矩阵，计算anchor分数，进行冗余感知的saliency筛选和覆盖补齐，实现token选取。 在VSI-Bench、ScanQA、SQA3D以及Ego3D-Bench等3D问答基准上进行验证。 与FastV、VisPruner、MVPruner等方法比较，SMVP在10% token预算下保持约99%完整模型性能，甚至在25%预算下可超越完整模型，整体提升1–5个百分点。 主要限制是对token数平方的相似度矩阵计算，导致在极多视角（>100）时显存和时间开销较大，可通过稀疏近似或分层策略改进。

---

## 29. How Anchoring Shapes Attribution in Additive Tropical-Cyclone Intensity Forecasting

**arXiv ID:** 2612.06773 | [PDF](https://arxiv.org/pdf/2612.06773v1)

**作者:** Clea Mehnia Laouar `[一作]`, Makoto Yamada `[通讯]` (Okinawa Institute of Science and Technology)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Time Series`

设计了State-Correction Forecasting (StCF) 架构，保留压力历史预测为主干，并通过门控的可加修正注入环境上下文，实现短期热带气旋强度预测。 创新点在于将历史预测路径显式保留、环境信息仅作为可学习的补偿，并通过软锚定与 L2 正交化解决可加分解的不可识别性问题。 使用深度学习融合、门控补偿、软锚定、L² 逆投影后处理以及 Ridge/MLP/Kernel Ridge 等探针技术。 使用西北太平洋两个数据集：Digital Typhoon（1987‑2023）和 ERA5（1980‑2025）。 与持久性、历史‑only、早期拼接、交叉注意等融合基线对比，StCF 在 3 h 误差仅 0.04 hPa，12 h 及以上平均 MAE 降低 0.4‑0.5 hPa，整体优于大多数基线。 局限在于可加分解的不可识别性导致分解随锚定权重变化，正交化估计依赖探针能力，未在更广泛数据集或模式竞争机制下验证，且无法完全避免模型对历史信息的冗余依赖。

---

## 30. NP-hardness of the L(2, 1)-labeling problem on unit disk graphs

**arXiv ID:** 2612.07528 | [PDF](https://arxiv.org/pdf/2612.07528v1)

**作者:** Hirotaka Ono `[一作]` `[通讯]` (Nagoya University), Hirotaka Ono (Nagoya University)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

证明了在单位圆图（及其子三度格图子图）上判定是否存在4‑L(2,1)-标签化是NP‑完全的。 首次给出单位圆图（甚至更小的子三度格图）上的L(2,1)-标签化的NP难度，并提供完整的几何实现与逼近间隙证明。 采用侧链式平面3SAT‑3约简，构造多种图小工具（等价线、NAE、蕴含、P–P连接器等），并在0.9ℤ²网格上实现诱导单位圆图表示。 论文为理论证明，未使用任何实验数据集。 未与具体算法做实验对比；通过逼近因子（≤6/5）展示该问题的不可多项式可近似性。 仅针对k=4的情况；对更大k的复杂度仍未知；构造较为繁琐，实际实现难度较高。

---

## 31. Veločech: Fast computation of Čech persistent homology in high dimension

**arXiv ID:** 2612.07128 | [PDF](https://arxiv.org/pdf/2612.07128v1)

**作者:** Håvard Bakke Bjerkevik `[一作]` (SUNY at Albany), Martina Scolamiero `[通讯]`

**关键词:** `Computational Geometry` `Computational Efficiency` `Point Cloud`

提出并实现了一种高效计算 Čech 滤波持久同调的算法 Veločech，利用未拥挤单纯形与交替顺序的理论，将大部分不贡献持久条形图的单纯形跳过，显著降低列约简的计算量。 创新点在于：①定义未拥挤单纯形并证明其与持久条形图的唯一对应；②构造交替顺序，使得所有拥挤单纯形形成可直接配对的 apparent pair，从而可以在约简过程中彻底跳过；③结合几何判别（最小包围球）与压缩原理实现快速列约简。 采用的技术包括：标准列约简（Gaussian 消元）+ 左右列加、交替顺序构造与判断、未拥挤单纯形判别、最小包围球几何计算、压缩原理、穷举约简、并行距离计算（OpenMP）、稀疏数据结构和阈值裁剪。 实验使用了随机生成的高维球面（n-维球面）和环面（torus）点集，外在维度从 3 到 100，内在维度与外在维度一致或略高，点数从几百到一万不等。 在同一硬件平台（Intel i7-13700、32GB RAM）下与 GUDHI、α 复杂、αdual、RedZeD 等软件对比，Veločech 在外在维度≥5 时运行时间和内存均比现有方法快 1–3 个数量级；在高维下可处理约十倍于旧方法的点数，内存消耗几乎与外在维度无关。 局限性包括：理论复杂度仍为 O(n^{k+4})，未提供严格的平均复杂度证明；实现仅针对 H1；在低维或小样本情形下不一定优于传统方法；对点集的几何假设（如一般位置）影响性能，非一般位置时需额外处理。

---

## 32. Signals of Need: Evaluating LLM Agent Recognition and Adaptation to Vulnerability-Related Signals

**arXiv ID:** 2612.06954 | [PDF](https://arxiv.org/pdf/2612.06954v1)

**作者:** Herman Wandabwa `[一作]` (Commonwealth Bank of Australia), Shivam Bansal `[通讯]` (H2O.ai)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential` `Benchmark`

构建了Signals of Need框架，评估大型语言模型在多轮服务对话中识别支持需求、做出相应适配并完成任务的能力。 创新点在于：①采用对照实验设计，四种信号强度（无、行为弱、行为强、显式）保持任务不变；②将识别、适配和任务完成分离成独立指标；③引入共享前缀分支和时间点变化的实验，系统性检验不同条件下的表现；④使用合成公共服务环境和多类别脆弱性场景。 使用的技术包括：多轮对话中的工具调用和状态后端；LLM判别器评估识别与适配；合成用户模拟器；共享前缀分支设计；基于后端差异的客观任务完成评估。 采用100个基础场景，覆盖十类脆弱性（身体障碍、低读写、经济困难等）与六类公民服务任务；通过生成管线和人工审核验证场景可执行性；对部分对话进行人工一致性审计。 通过对六种LLM模型在信号 arm 与对照 arm 的比较，计算识别通过率、适配通过率和任务完成率。结果显示识别率差异显著（16%-99%），适配率与识别高度相关，任务完成率在信号 arm 上平均下降12.8%，其中显式信号的下降最高。早期信号披露显著提升识别与适配；不同提示策略对表现无显著影响。 局限性包括：①合成用户与LLM评审的主观性；②适配评审标准可能惩罚已在适配的行为；③未验证适配改动对用户实际帮助；④温度设置与单次采样导致模型差异与方差混淆；⑤人工审计样本有限，信号层级一致性不高；⑥部分模型在部分实验（如Claude Sonnet 4.6）缺失覆盖。

---

## 33. Making Separation Logic Verification Scale: Strategies and Lessons from a Large-Scale Case Study

**arXiv ID:** 2612.07538 | [PDF](https://arxiv.org/pdf/2612.07538v1)

**作者:** João Pereira `[一作]` (ETH Zurich), Peter Müller `[通讯]` (ETH Zurich)

**关键词:** `Programming Languages`

本文研究如何让基于符号执行的分离逻辑验证器在大型真实代码（SCION 路由器约4700行Go代码）上实现可扩展、高效的验证。 创新点在于将自动化上下文裁减（slicing）与手动信息隐藏（outline语句、opaque纯函数、isorecursive谓词）相结合，并系统探讨符号执行配置（路径合并与堆算法）对性能的影响；在实际大规模项目中验证其有效性。 使用了Gobara（基于Viper的Go验证器）、Viper SE引擎、Z3 SMT求解器、自动切片器、outline语句、opaque纯函数、isorecursive谓词、路径合并策略以及SE-PS/SE-PC堆算法。 实验基于VerifiedSCION项目中的SCION边界路由器代码，约4,700行Go代码、345个函数、约16,700行注解。 通过比较未裁减与10份切片、不同路径合并和堆算法配置的平均验证时间、超时次数和终端路径数来评估效果；切片带来约11%时间改进，手动裁减可提升至28%；路径合并显著减少超时，堆算法选择影响若干秒；最终总验证时间约45分钟。 局限性包括：SMT求解器仍为主要瓶颈，ISCs导致堆推理成本高；手动裁减需要人工干预，缺乏完全自动化；配置策略依赖经验，难以普适；验证结果在更大或不同语言代码上未证明同样可扩展；缺乏对验证稳定性的系统评估。

---

## 34. PreFeR: Preservation-aware Feature Refinement for Partially Relevant Video Retrieval

**arXiv ID:** 2612.06996 | [PDF](https://arxiv.org/pdf/2612.06996v1)

**作者:** Qihao Lv `[一作]` (Beijing Institute of Technology), Yunde Jia `[通讯]` (Shenzhen MSU-BIT University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Recurrent Neural Network` `Vision Language Model` `Contrastive Learning` `Video` `Text` `Multimodality`

提出了一种 Preservation-Aware Feature Refinement（PreFeR）框架，用冻结的 CLIP 视觉-语言特征为基础，先保留帧级语义，再通过细粒度保留分支和多尺度残差时间上下文对特征进行精细化，使其更适合部分相关视频检索。 创新点在于：① 细粒度保留分支利用窗口自注意力与有界残差更新，既加入局部时间上下文，又保证原始帧语义不被破坏；② 通过 Bi‑LSTM 与多尺度高斯核实现帧级与片段级残差时间丰富；③ 设计了句子引导的内容查询和细粒度匹配，并引入平衡独立正样本对比（BPC）损失，兼顾多正样本与负样本平衡。 采用的技术包括：冻结 CLIP ViT‑L/14 视觉/文本编码器、窗口自注意力、bounded residual 更新、共享 Bi‑LSTM 残差增强、Gaussian 多尺度残差、句子与内容查询生成、cosine 相似度匹配、BPC 对比损失、硬负样本挖掘和文本关系正则化。 在四个公开 PRVR 数据集上进行评估：TVR、ActivityNet Captions、Charades‑STA 与 QVHighlights。 通过在同一训练集上与固定特征方法、训练基方法及跨域迁移实验对比，PreFeR 在所有数据集上均取得最高 SumR，并在低数据和跨域场景下表现尤为突出，显著优于 MSC、GMMFormer 等最新基线。 局限性：依赖冻结 CLIP 预训练，可能在与 CLIP 预训练域差异大的新视觉领域适应性不足；对极长视频的全局上下文捕获仍受限于 clip‑级窗口；相较于极简模型，参数和推理速度略高。

---

## 35. After ETH: Directed Hamiltonicity in Subexponential Time

**arXiv ID:** 2612.06420 | [PDF](https://arxiv.org/pdf/2612.06420v1)

**作者:** Ajaykrishnan E S `[一作]` (University of California Santa Barbara), Jie Xue `[通讯]` (New York University Shanghai)

**通讯引用:** 1437 | [OpenAlex ID](https://openalex.org/A5101635746)

**关键词:** `Data Structures and Algorithms` `Graph`

提出了一种在任意有向或无向图上子指数时间求解哈密顿环与哈密顿路径的新算法，算法基于将问题转化为求解宽度受限的CNF公式的满足赋值计数，并在此基础上实现稀疏化与随机化编码。 创新点在于：① 将哈密顿问题归约为仅需计数满足赋值的宽度 O(1/ε) CNF 公式；② 通过稀疏化步骤将任意图转化为多组最大度为 O(log⁴n) 的子图，保证至少有一组包含最小代价哈密顿环；③ 结合 Cut&Count 与 DeMillo‑Lipton‑Schwartz‑Zippel 变体，使随机化多重复制的计数结果在模小素数下对存在哈密顿环具有非零概率，从而得到子指数 2^{O(n/ log n)} 的运行时间。 所用技术包括代表族与稀疏化、Cut&Count 技巧、宽度受限 CNF 公式编码、随机化多重复制、数论的 DeMillo‑Lipton‑Schwartz‑Zippel 版、以及最近的宽度 CNF 计数算法 2^{O_k(N loglog N / √(log N))}。 该工作为理论算法研究，无使用具体实验数据集；所有结果均在理论分析与证明层面给出。 与过去的 2^{O(n)} 或 2^{O(n/ log n)} 以上指数算法相比，该方法在任意图上实现了 2^{O(n/ log n)} 的子指数上界；论文未给出实验对比，性能评估仅基于理论时间复杂度。 局限性包括：① 算法为随机化，存在失败概率；② 需要构造 O(2^{O(n/ log n)}) 条 CNF 公式，规模较大；③ 目前对最大度的上界为 O(log⁴n)，若想进一步降低会影响构造时间；④ 仍未给出确定性实现与更紧凑的参数化上界。

---

## 36. OmniStage: Directable Video Generation by Routing Unaligned Appearance References to Coarse 3D Geometry

**arXiv ID:** 2612.06925 | [PDF](https://arxiv.org/pdf/2612.06925v1)

**作者:** Jiayi Wu `[一作]` (University of Maryland), Vimal Bhat `[通讯]` (Amazon)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Vision Language Model` `Video` `Image` `Text`

提出一种单阶段可定向视频生成框架，利用可编辑的粗略3D场景生成几何控制（表面法向、实例ID）并结合未对齐的前景和背景外观参考及文本，直接在视频扩散过程中完成视频合成； 创新点在于将几何控制与持久外观参考通过实例ID进行对应，实现在扩散过程中前景外观路由；消除关键帧对齐步骤，提供更灵活的创作；通过自动化大规模数据构建管道，实现无需真实3D注解的训练数据获取； 核心技术包括：基于视频扩散模型的单阶段生成、几何控制渲染（表面法向序列与ID地图）、实例对应与外观路由的注意力机制、自动化管道利用预训练模型进行法向估计、实例跟踪、文本提取等； 使用自动化构建的自制数据集，来源为普通单目视频，经过几何控制、实例对应、外观参考和文本生成，未使用公开的3D标注或合成视频； 在相机控制、人类运动、对象运动等任务上与现有基准（如单帧到视频、人体运动控制模型、对象轨迹控制模型）进行比较，实验结果显示其性能与或优于最先进方法，且视觉质量保持高水平； 局限性包括：粗略几何控制无法捕捉复杂物理交互（碰撞、变形、破碎、流体等）；当外观参考数量较多时可能出现外观交叉或混杂问题。

---

## 37. AM-TEC: Action-Relevant Multimodal Token Routing via Expert Choice in Vision-Language-Action Models

**arXiv ID:** 2612.07450 | [PDF](https://arxiv.org/pdf/2612.07450v1)

**作者:** Shichao Fan `[一作]` (Beihang University), Min Wan `[通讯]` (Beihang University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Mixture of Experts` `Vision-Language-Action Model` `Video` `Multimodality` `Sequential`

提出了一种稀疏 Mixture-of-Experts 框架——Action‑Relevant Multimodal Token Routing via Expert Choice（ECTR），通过共享专家保留完整序列并用专家选择路由器挑选子集进行额外专家处理，并引入 Temporal Motion‑Saliency Guidance（TMSG）作为自监督的时序变更信号； 其创新点在于①将共享专家与有限容量路由专家结合，既不丢失全序列信息，又能有选择性地分配额外计算；②利用自监督的未来特征预测误差作为路由引导，让模型聚焦于动作相关的动态区域； 技术上使用了稀疏 MoE upcycling、Expert‑Choice Token Router、Temporal Motion‑Saliency Guidance、预训练视觉‑语言‑动作模型（如 π_0.5）以及自监督的未来特征预测； 实验数据集包括 CALVIN 长周期仿真基准、UniVTAC 视触融合基准以及 TianGong 3.0 humanoid 真实世界四个任务； 在相同数据与计算预算下与密集 VLA（π_0.5）及多种基线（随机 k、Top‑2 token choice、Mixture‑of‑Depths 等）对比，CALVIN ABC→D 的平均序列长度从 4.31 提升至 4.61，成功率升至 84.2%；UniVTAC 视觉+触觉模式下成功率从 45.5% 提升至 57.4%；真实任务中平均成功率从 37.5% 提升至 62.5%； 局限性包括仅验证稀疏 upcycling 后的后训练阶段，未探索预训练期间的路由；TMSG 以时序变化为代理，可能忽略静态但重要的上下文；路由容量未能动态适配不同感知配置。

---

## 38. PRG-GDRNet: Physics- and Reliability-Guided Monocular Spacecraft 6D Pose Estimation across Hardware-in-the-Loop Domain Gaps

**arXiv ID:** 2612.07141 | [PDF](https://arxiv.org/pdf/2612.07141v1)

**作者:** Zongwu Xie `[一作]` (Harbin Institute of Technology), Guanghu Xie `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Domain Adaptation` `Convolutional Neural Network` `Image` `Physics Related`

提出了一种名为 PRG‑GDRNet 的单目六自由度航天器姿态估计网络，专门解决从合成渲染到真实航天相机的零样本跨域迁移问题。 创新点包括：① 基于光照不变的结构几何细化模块 (IISGR) 以提升形状特征鲁棒性；② 通过自校准的异方差几何可靠性头 (HetRel) 与加权 patch 自注意力 (RG‑PGSA) 抑制阴影/高光带来的错误；③ 引入无推理开销的可微分投影一致性循环 (PhyReproj) 并在推理时输出零‑GT GNC 置信度，用于实时故障检测与滤波门控。 使用 ConvNeXt‑Tiny 作为主干，加入实例归一化、方向性条纹卷积、可学习的 log‑可靠性 bias、Huber 投影损失以及多头自注意力等技术；训练仅使用合成数据，配合风格随机化和光照增强。 在三大公开航天器姿态基准上评估：SPEED+ v2、SHIRT v1 以及升级版 MYDATA（包含物理基的 BlenderProc2 轨道压力测试和真实实验室照片）。 与 GDR‑Net、GDRNPP、以及多种通用注意力模块进行严格对比，平均多种种子测试。结果显示在所有真实 HIL 和轨道压力测试中，PRG‑GDRNet 的姿态误差平均降低 9.9%–21.5%，并在 74.6 FPS 的速度下实现零‑GT GNC 置信度的实时评估，故障检测 AUC 达 0.79–0.96。 局限性包括：依赖已知的 3D CAD 与尺度先验；仅使用单帧无时序滤波，仍受长距离对称性错误限制；以及检测框不确定性导致的边界截断问题。

---

## 39. Bayesian In-Situ Joint-Torque Sensor Calibration for Robotic Hands via Self-Consistency under Contact Constraints

**arXiv ID:** 2612.06487 | [PDF](https://arxiv.org/pdf/2612.06487v1)

**作者:** Leon Sievers `[一作]` (Technical University of Munich), Berthold Bäuml `[通讯]` (Technical University of Munich)

**关键词:** `Robotics` `Robotic Intelligence` `Tabular`

通过利用多指手指间的低维接触力产生的自一致性约束，实现了在现场快速（约6分钟）对多指机械手关节扭矩传感器的自动校准。 创新点在于不需要拆解或外部测量设备，仅利用自接触产生的约束并结合贝叶斯框架，实现无负载或单一参考负载的精确扭矩校准。 采用了基于雅可比矩阵的自一致性约束、贝叶斯概率建模、最大后验推断以及可选的外部负载测量。 主要在DLR Hand II机械手上进行实验，采集约50个自接触样本并使用17个外部力传感器测量作为测试集。 与传统需要拆解并使用重型负载的手动校准相比，自动校准在6分钟内将手指尖扭矩误差降至0.39 N，接近手动校准精度；在姿态误差下误差保持在0.58 N。 限制在于需已知或可估计关节角度、对接触模型的选择敏感，且对极端滑动或非预期接触模式可能失效；同时目前仅验证于DLR Hand II，跨平台泛化尚未充分验证。

---

## 40. DepthPivot: Moving the Prefill-Decode Boundary in LLM Serving

**arXiv ID:** 2612.07221 | [PDF](https://arxiv.org/pdf/2612.07221v1)

**作者:** Hao Zhou `[一作]` (Politecnico di Milano), Massimo Tornatore `[通讯]` (Politecnico di Milano)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Benchmark`

提出DepthPivot系统，在LLM服务中将前缀预填阶段按层拆分到不同GPU池，动态移动前后处理边界以缓解prefill排队延迟。 可在运行时根据两组GPU负载自主选择分层拆分点并动态调节后缀块大小，结合FF‑EDF调度与抢占，实现prefill与decode协同工作。 基于vLLM实现层范围执行、CUDA图融合、异步状态传输、在线成本模型和基于阈值的决策控制。 使用Azure Code、ToolAgent、Synthetic、Conversation、Mixed等真实工作负载以及Qwen3系列与Mistral模型的推理。 与标准PD、TaiChi、vLLM‑PD、vLLM‑Colocate、Kairos等基线进行全局SLO达成率对比，DepthPivot在19种配置下平均提升23–44个百分点，单一配置最高44个百分点。 受限于两组GPU池间KV缓存传输带宽、TPOT裕度限制，且对极短或极长请求的边界调优仍需实验；在某些低负载场景与特定模型下提升有限。

---

## 41. Critical Batch Size for LLM Policy Optimization

**arXiv ID:** 2612.07110 | [PDF](https://arxiv.org/pdf/2612.07110v1)

**作者:** Rachit Bansal `[一作]` (Kempner Institute at Harvard University), Sham Kakade `[通讯]` (Kempner Institute at Harvard University)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Optimization` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

研究了大语言模型政策优化中的批量大小临界点（CBS），在Group Relative Policy Optimization（GRPO）中分解梯度噪声，提供理论模型并在实验中验证； 将CBS理论扩展到LLM政策优化，区分提示层和回合层的梯度噪声，证明提示规模扩展比回合规模更能提升样本效率，并探讨学习率与KL正则对CBS的影响； 使用噪声尺度模型、局部二次近似进行理论分析，并在Qwen2.5-Math-1.5B-Instruct + DAPO数据上实现GRPO、AdamW优化器、学习率与批量规模的系统扫实验； 训练集采用DAPO（多步决策数据集），评测集使用AIME 1983–2024； 通过批量规模（提示数B和回合数K）的系统比较，测量steps-to-target、学习率、wall‑clock时间；实验显示提示批量扩大至约64k序列可保持逆比例缩放，提示批量在相同序列预算下比回合批量更优；学习率随提示批量按√B缩放，KL正则与优势噪声对CBS影响不大； 仅在单一模型/任务（Qwen2.5-Math-1.5B-Instruct + DAPO）验证，未考察不同模型/数据规模；理论基于局部二次近似，未完全解释自适应优化器行为；未给出CBS随训练进展的精确动态。

---

## 42. Measuring and Predicting Group Reciprocity in Higher-Order Interaction Networks

**arXiv ID:** 2612.06613 | [PDF](https://arxiv.org/pdf/2612.06613v1)

**作者:** Vedangi Bengali `[一作]` (Texas A&M University), Nate Veldt `[通讯]` (Texas A&M University)

**关键词:** `Social and Information Networks` `Graph` `Time Series`

本文提出并评估了三种用于测量群组互惠（reciprocity）的新指标，研究在现实高阶交互网络中群组互惠与对称图结构之间的关系，并通过预测实验验证群组特征对回复行为的预测价值。 创新点包括①从单发向多收件人的单发向多收件人有向超图中定义“任意成员、部分成员、全部成员”互惠度量；②构建保持图投影的随机超图空间与参数化指数模型，揭示群组互惠无法单靠二元结构解释；③设计三类回复预测任务（任意回复、完全回复、群组回复模式），证明高阶特征对后两类任务提升显著。 技术手段包括：有向超图与其加权图投影的数学定义；基于支持与多重性的互惠度量公式；固定投影的随机超图空间与指数模型；Metropolis–Hastings采样生成随机超图；对九个真实数据集进行统计比较；使用逻辑回归与 LightGBM 在时间序列划分下的AP评估。 使用的真实数据集共五个邮件网络（Email-Eu、Enron、DNC、Fauci、Radosław）、Twitter议员提及网络，以及三类合作网络（立法议案发起者、DBLP 论文首作者、音乐人首创作者），共计九个数据集，均过滤团队规模 3–25 并剔除单向二元交互。 与保持图投影的均匀随机模型比较，观察到所有三种互惠度量在真实数据中显著高于 95% 分位；在指数模型中随参数 β 正向变化互惠度量递增，真实数据对应的 β>0；在预测任务中，添加群组特征对“完全回复”和“群组回复模式”任务的 AP 最高提升约 5–10%（具体提升因数据集、时间窗、分类器而异），而对“任意回复”提升较小。 局限性主要有：①互惠度量忽略时间顺序与回复时序，无法捕捉交互的动态交替行为；②仅考虑完全重合团队的回复，未处理部分重叠或动态团队变换；③预测标签未限定为真正的“回复”，可能包含非直接回复的交互；④实验集中在邮件与政治网络，跨领域泛化尚待验证。

---

## 43. CARPO: Calibrated Affective Reasoning Policy Optimization for Multimodal Emotion Recognition

**arXiv ID:** 2612.06841 | [PDF](https://arxiv.org/pdf/2612.06841v1)

**作者:** Haobo Liang `[一作]` (Lanzhou University), Minqiang Yang `[通讯]` (Lanzhou University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Explainability and Interpretability` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Multimodality` `Benchmark`

本文提出一种新的强化学习框架CARPO，用以提升多模态大型语言模型在情感推理中的推理一致性与情感识别精度。 核心创新包括：①将推理过程压缩为层级最小充分证据，形成信息瓶颈；②在连续情感空间上构造自一致性奖励并加入峰值惩罚以保持合理不确定性；③采用基于正确性锚定的二次门控，将一致性奖励与答案正确性耦合，消除“连贯幻觉”问题。 技术上基于Group Relative Policy Optimization（GRPO）实现策略更新，结合VA（情绪-唤醒）连续表示、信息瓶颈压缩、二次门控与峰值惩罚等自定义奖励模块。 实验使用四个情感推理基准：MER2023、MER2025、MME-Emotion和EMER/ERI，且对跨数据集的零样本迁移和解释质量也做了评估。 与10+基线（含传统监督、RL强化、全模态LLM等）对比，CARPO在MER2023的Hit Rate达到83.79%（领跑所有基线），在MER2025的ACC/ WAF均位居第一，在MME-Emotion的噪声-情感识别和推理任务中取得最高分，在EMER/ERI的Label一致性和整体平均分也名列第一，表明在识别、推理与解释质量方面均优于现有方法。 主要局限包括：①仍依赖VA空间的先验设计，跨文化或非标准情感表达的适应性未知；②信息瓶颈宽度需经验调优，过宽或过窄均会损害性能；③峰值惩罚参数对不同数据集的泛化需要进一步研究。

---

## 44. PUFO: Proximal Utility-Guided Flow Optimization for High-Speed Visual Interception

**arXiv ID:** 2612.06760 | [PDF](https://arxiv.org/pdf/2612.06760v1)

**作者:** Zhongkai Chen `[一作]` (National University of Defense Technology), Jie Jiang `[通讯]` (China Academy of Launch Vehicle Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Optimization` `Flow-based Model` `Stochastic Differential Equation` `Ordinary Differential Equation` `Image` `Video` `Time Series`

本文提出一种基于连续正则化流的在线强化学习框架PUFO，用于在单目视觉约束下实现无人机的高速捕捉。 创新点包括：① 将条件连续正则化流（CNF）作为策略表示，能够建模多模态动作分布；② 引入基于行动效用的匹配机制（Utility‑Guided Matching），利用行动效用与行为接近性引导流场学习；③ 使用近端流场代理（Velocity‑Field Proximal Surrogate）避免计算密集的概率比率，从而实现高效在线训练。 采用的技术包括：条件连续正则化流、近端策略优化（PPO）改进、行动效用评价器、行为接近性惩罚、系统识别、异步感知建模、域随机化、ELU激活的时序网络等。 数据集：在仿真中使用自定义的目标运动模式（三种ID模式+三种OOD模式）与四旋翼动力学模型；在实地实验中使用YOLOv11n检测器对红色气球进行目标定位，并在户外真实环境下收集视觉与惯性测量。 与PPO、TACO、FPO++、PolicyFlow以及基于视觉伺服的IBVS进行对比。PUFO在ID与OOD情形下都实现了100%成功率，逼近或超过对手的终端闭合速度（最高约17.6 m/s）和时间效率，同时保持较低的视线跟踪误差和高的终端机动质量；在仿真和实测中均表现出优异的泛化与S2R迁移能力。 局限性包括：① 依赖帧级2D目标检测，易受遮挡、运动模糊和目标丢失影响；② 只在无障碍、单一非对抗目标场景下验证，未考虑多目标、障碍或躲避行为；③ 对极端天气与大风条件的鲁棒性待进一步提升。

---

## 45. GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models

**arXiv ID:** 2612.06802 | [PDF](https://arxiv.org/pdf/2612.06802v1)

**作者:** Zhuolun Zhong `[一作]` (Xiamen University), Hao Li `[通讯]` (Xiamen University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Ordinary Differential Equation` `Multimodality` `Video`

提出 GRACE‑VLA，一种统一的几何引导框架，通过单一观察端的 20 步前向运动学锚点，实现高精度接触操控、少步流匹配以及自适应执行。 创新点包括：1) 仅用观察端的 20 步运动学锚点，零初始化加性残差注入；2) 将锚点同时用于训练时的几何监督和推理时的执行轨迹调整；3) 结合低步 Euler 去噪、CPU MLP 端的零射程路由，实现一次性低 NFE 与动态执行步长的复合加速。 采用 Vision‑Language‑Action (VLA) 预训练模型（SmolVLA、PaliGemma 等）作为 VLM 前缀；利用前向运动学计算 20 步位移目标；在流匹配的条件动作专家中注入几何特征；使用 Euler 集成进行少步去噪；CPU MLP 路由器根据一步 Draft 与锚点一致性预测执行步长。 主要数据集为 MuJoCo 环境下的 RoboMimic PH（Lift、Can、Square、ToolHang）和 Clean LIBERO（四套任务），并在 ToolHang 的 1.25 mm 插入任务上进行零射程迁移。 与五个基线（ELAN4D、SpatialVLA‑Ego3D、CorridorVLA、Baseline、Vanilla FT）对比，GRACE‑VLA 在 RoboMimic PH 上取得最高成功率，ToolHang 上零射程提升 13.5 pp、调用次数下降 35% 以上；在 Clean LIBERO 上实现 5.52× 的推理速度提升和 211.1 Hz 的吞吐率，成功率 98.25%（LIBERO‑Long 完全成功）。 局限性包括：仅在仿真 MuJoCo 环境验证，缺乏真实机器人接触、力觉与硬件时延的考量；仅针对单臂增量控制设计，未覆盖双臂或多模位移；观察端读取开销在大模型中仍显高，需进一步压缩。

---

## 46. LoCoFlow: Global Context-Guided Generative Flow Model for High-Resolution Local Motion Deblurring

**arXiv ID:** 2612.06871 | [PDF](https://arxiv.org/pdf/2612.06871v1)

**作者:** Jue Gong `[一作]` (Shanghai Jiao Tong University), Yulun Zhang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Flow-based Model` `Image`

提出了 LoCoFlow，一种基于预训练流模型的单步局部运动去模糊框架，利用浅层恢复前缀实现模糊定位并提取全图上下文，随后通过全局上下文聚合器（GCA）在局部区域进行高效生成恢复，并引入深度边缘概率差异（DEPD）评估指标。 创新点包括：① 在生成过程前端插入浅层恢复前缀，可同时获得模糊掩码和全图特征；② 设计 GCA，通过视觉查询与预定义文本查询联合聚合全局上下文，为局部恢复提供更丰富的信息；③ 将预训练流模型以一阶步推理应用于高分辨率局部去模糊，显著降低算力与时间；④ 开发 DEPD 作为对残留模糊更敏感的边缘一致性度量，兼具可解释性。 采用的技术包括：预训练的 Flux.2 流模型 + LoRA 微调；在第二个双流块后添加 1×1 + 3×3 卷积的分割头进行模糊掩码预测；GCA 使用多头交叉注意力和 FFN 进行视觉与文本查询；Kullback–Leibler 散度计算深度边缘概率差异；基于掩码的自适应滑动窗口推理。 使用的主要数据集为 ReLoBlur（训练 2010 对，测试 395 对）和 OMoBlur（训练 18910 对，测试 1354 对），并在真实高分辨率照片上进行验证。 与 DeblurGAN‑v2、HINet、Restormer、Uformer‑B、LBAG、LMD‑ViT、M2AENet、DeblurDiff、DeMoE、OMDNet* 等 SOTA 方法进行对比。评估指标包括 DISTS、LPIPS、DISTSw、LPIPSw、DEPD、FID。LoCoFlow 在所有指标上均优于对比方法，DEPD 与 FID 下降显著，视觉质量提升明显；推理时间约 1.6 s（相较于 5.6 s 的全图推理），窗口数从 6 降至 2，进一步提升效率。 局限性包括：① 依赖预训练流模型，对极端模糊或噪声水平变化的鲁棒性尚未充分验证；② GCA 与掩码生成过程增加了模型复杂度和推理时的特征提取开销；③ 只针对局部运动模糊，其他模糊类型（如相机抖动、景深模糊）需进一步适配；④ DEPD 依赖预训练边缘检测器，对不同检测器的敏感度未做系统评估。

---

## 47. FRED: Refining Coarse Features for Dense Feature Upsampling without Dense Feature Targets

**arXiv ID:** 2612.06530 | [PDF](https://arxiv.org/pdf/2612.06530v1)

**作者:** Xiaoqiong Liu `[一作]` (University of North Texas), Heng Fan `[通讯]` (University of North Texas)

**通讯引用:** 23293 | [OpenAlex ID](https://openalex.org/A5100703985)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Image` `Video`

提出 FRED 框架，使用轻量局部 token refiner 与基于部分观测的监督，提升视觉基础模型特征的高分辨率稠密化。 创新点在于：①仅对已观测的全分辨率 anchor 位置进行特征一致性监督，避免稠密伪目标过平滑；②通过几何线性回归和边界亲和排名提供细尺度结构约束；③在不改动主上采样器的前提下加入局部 refiner 进行源表示适配。 技术包括：视觉基础模型（DINOv2、SigLIP）提取粗特征；图像引导上采样器（NAF、AnyUp、UPLiFT）；局部 Transformer 自注意力 refiner；基于深度与法线的几何线性回归；边界亲和排名（BAR）约束。 使用的数据集：ImageNet（训练），Pascal VOC、ADE20K、COCO、CityScapes（语义分割），NYUv2（深度/法线），DAVIS（视频对象分割），以及 Depth Anything v2 作为几何教师。 与 Bilinear、FeatUp、LoftUp、AnyUp、JAFAR、UPLiFT、NAF 等方法对比；在 SigLIP‑B 上边界 mIoU 提升 10.89 点、DAVIS J&F 提升 8.75 点；在 DINOv2‑S 上提升有限但仍可观；在 AnyUp、UPLiFT 等架构中亦分别提升 1–3 点 mIoU 及 2–4 J&F。 局限性包括：依赖外部几何教师的预测，受误差/领域偏差影响；仅提供局部约束，未直接监督长程或时序对应；不同上采样器对几何约束的利用效果不一；对已具备强大空间组织的 VFM 改进有限。

---

## 48. AnyAmber++: Diffusion Filtering with Recurrent Conditioning for Versatile Anonymous Bearing and Range based Localization

**arXiv ID:** 2612.06974 | [PDF](https://arxiv.org/pdf/2612.06974v1)

**作者:** Si Wang `[一作]` (Zhejiang University), Yue Wang `[通讯]` (Zhejiang University)

**关键词:** `Robotics` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Recurrent Neural Network` `Graph Neural Network` `Diffusion model` `Score-based Model` `Time Series` `Graph`

提出一种基于条件扩散和递归记忆的统一定位滤波器 AnyAmber++，实现单机器人绝对定位和多机器人相对定位，支持无先验初始化且可处理匿名方向观测。 创新点包括：①将条件扩散直接作为定位信念；②使用递归上下文在不同时间步间携带历史观测信息；③设计 Typed Temporal Graph 统一不同任务的几何关系；④几何引导采样（Range、Bearing、Odometry、Extrinsic）提高采样一致性；⑤在预训练+少量场景微调框架下实现零样本和高数据效率的适配。 技术手段：扩散模型（DDIM、条件扩散）、GRU 递归记忆、图注意力网络（EdgeGAT）、Sinkhorn 软匹配（匿名方向关联）、几何约束能量、逆向采样、数据增强与微调。 使用包含 113 个场景、4,123 条序列、400,118 帧的混合数据集，涵盖仿真与真实世界、单机器人、多机器人、单标签/多标签、带/不带匿名方向观测等多种配置。 与 EKF、Annealed RM-PF、PGO、AnyAmber、DnDFilter-EGAT、DiffPF-EGAT 等基线对比。AnyAmber++ 在所有测试场景中实现了最低的平均位置 RMSE（≈0.24 m）和方向 RMSE（≈2.0°），相较于基线下降 50% 以上；零样本定位误差已低于 1 m；在仅用一条轨迹微调的情况下即可达到最佳性能；还在四个闭环控制任务中实现零样本自适应控制。 局限性：①需要至少 K 帧的观察窗口，短期无观测时性能下降；②依赖大规模预训练数据，少量样本仍需微调；③在共享运动、相对几何信息稀缺的情形下收敛慢；④对极端噪声或长距离测量的鲁棒性尚待进一步验证；⑤多机器人数量过多时图网络规模与计算开销会上升。

---

## 49. CanvasDrift: Ultra-High-Resolution Generation with Few-Step Diffusion Models via Cross-Scale Self-Verification

**arXiv ID:** 2612.06508 | [PDF](https://arxiv.org/pdf/2612.06508v1)

**作者:** Yuyao Zhang `[一作]` (Dartmouth College), Yu-Wing Tai `[通讯]` (Dartmouth College)

**通讯引用:** 24445 | [OpenAlex ID](https://openalex.org/A5001987788)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Super Resolution` `Diffusion model` `Image` `Video`

提出 CanvasDrift，一种训练自由的框架，在少步扩散模型中实现超高分辨率（4K/8K）图像与视频生成。 创新点在于：①在每个采样步中同时生成多尺度提议；②利用生成器的中间特征进行交叉尺度自我验证，筛选与全局结构一致的细节；③通过一致性漂移在潜在空间共享画布，避免简单平均导致细节模糊；④采用渐进生成减少计算。全部操作无需额外训练或VAE解码。 核心技术包括潜在扩散、少步采样、局部注意力、多尺度提议生成、生成器中间特征对齐验证、交叉尺度一致性漂移、渐进生成。 使用 FLUX.2-klein-4B/9B 作为基底模型，评估数据采用 Aesthetic‑4K 真实图像集（1,000 张生成，10,000 张真实用于FID/IS），以及 8K 视角扩展。 与本地 4K、细化训练、级联、融合、效率方法及像素上采样等 6 类基线在 FID、patch FID、IS、CLIP‑IQA、CLIP Score、频谱斜率等指标对比；CanvasDrift 在大多数指标上排名第一或第二，生成 4K 图像约 20 秒，速度是除像素上采样外最快的。 局限性：依赖冻结模型的粗尺度预测，若粗尺度出现布局错误将难以纠正；缺乏对最粗层的自我验证；仅针对少步扩散模型，复杂场景下细节一致性可能受限。

---

## 50. CohesER: Cohesive Aggregation for Efficient Entity Resolution

**arXiv ID:** 2612.06806 | [PDF](https://arxiv.org/pdf/2612.06806v1)

**作者:** Haitong Tang `[一作]` (Zhejiang University), Xiangyu Ke `[通讯]` (Zhejiang University)

**关键词:** `Databases` `Large Language Model` `Graph` `Tabular` `Text`

提出了 CohesER 框架，在实体解析（Entity Resolution）中加入预匹配（Pre-Matching）层，用图聚合方式压缩记录块，减少后续匹配调用，显著降低运行时间和 API 成本。 核心创新在于：① 设计 α‑Core‑Clique（ACC）模型，将 k‑core 与内部密度 α 结合，提供可验证的高置信聚合结构；② Top‑Down ACC 分解算法实现近线性时间提取；③ 结合 Question‑Selection Strategy（QSS）在 LLM 上批量查询，进一步减少令牌消耗；④ 通过可观测的边界检查保证子图合并不会导致永久错误。 使用的技术包括：密集向量编码与 LSH 哈希进行块划分；构造加权块图并计算内部/边界密度；基于核心数与最小边权阈值的 ACC 提取；聚合为超记录（super‑record）并生成对应的媒体点；在 LLM 上进行零样本聚类与 QSS 批量查询；以及在实验中采用 GPT‑5.4‑mini 等大型语言模型。 在九个公开实体解析基准上验证，涵盖：Cora、Citeseer、DBLP‑Google、Sigmod‑Alaska、AS、Song、Music、Amazon‑Google、Walmart‑Amazon 等，包含不同领域、稠密度与实体分散程度。 与主流 PLM/LLM 匹配器（Ditto、EM‑Transformer、ComEM、LLM‑CER）以及基于块划分的聚类方法（ClusterLLM、BrewER）相比，CohesER 在平均准确率上提升 0.001–0.021，API 成本下降 1.6×–16.1×，运行时间下降 2.8×–24.4×，并在大规模数据集（至 100k 记录）保持低调用量与线性增长。 局限性包括：① 对极度稀疏或高变异度的多源目录易产生过度分割，导致后续匹配压力上升；② 超记录合并仍有误差风险，尤其在阈值不稳时；③ 依赖大型语言模型的零样本聚类对模型尺寸与成本敏感；④ 对实时更新或流式数据场景的支持尚未探索。

---

## 51. Efficient Latent Planning with Pretrained Encoders

**arXiv ID:** 2612.06637 | [PDF](https://arxiv.org/pdf/2612.06637v1)

**作者:** Yuchen Fang `[一作]` (University of California, Berkeley), Javad Lavaei `[通讯]` (University of California, Berkeley)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning` `Representation Learning` `Computational Efficiency` `Robotic Intelligence` `Transformer` `Contrastive Learning` `World Model` `Image`

本文提出Frozen Eyes框架，利用冻结的预训练视觉编码器，将高维视觉特征压缩为192维状态，并通过学习的适配器和动作条件预测器实现高效的潜在规划。 创新点在于证明稠密补丁特征不必要，利用冻结特征与紧凑状态的组合、空间读出、线性/非线性适配、回滚监督以及改进的成本函数，达成子秒级规划与显著降低训练成本。 技术包括冻结的预训练视觉模型（如DINOv2 ViT-S/L、V-JEPA、SigLIP）、线性或MLP适配器、基于AdaLN-zero的因果Transformer预测器、SIGReg正则化、CEM搜索、颜色数据增强、以及多种空间读出方式（CLS、平均池化、2×2网格）。 实验使用四个模拟任务的离线数据集：Push‑T、Two‑Room、Cube（OGBench）和Reacher（DeepMind Control）。 与LeWM、PLDM、DINO‑WM、JEPA‑WM、Sparse Imagination等基线比较，Frozen Eyes在Push‑T上成功率90%（接近LeWM 93.8%），规划延迟0.63 s（比DINO‑WM快≈200×），训练时间仅1.8 h（比LeWM快≈5×），在Two‑Room远程目标上实现67.7%成功率，显著高于LeWM；Cube任务虽略低于DINO‑WM，但通过 cube‑aware 成本可提升至≈74%。 局限性包括仅在固定摄像头的模拟环境中验证，无法直接推广到真实场景；在高空间需求的任务（如Cube）仍不及最佳补丁模型；潜在距离度量在某些任务中难以充分利用空间信息；以及对长时程规划的扩展仍是未解决的问题。

---

## 52. Neuro-Simulator: first principle modeling for city crowds

**arXiv ID:** 2612.07028 | [PDF](https://arxiv.org/pdf/2612.07028v1)

**作者:** Xu Geng `[一作]` (Beijing Digital Native Digital City Research Center), Zhoujin Tang `[通讯]` (Beijing Digital Native Digital City Research Center)

**关键词:** `Artificial Intelligence` `Graph Neural Network` `Reinforcement Learning` `Video` `Time Series` `Tabular` `Physics Related`

本文提出 Neuro‑Simulator，一种基于代理层、机制驱动的城市人群流模型，能够在缺失完整轨迹的情况下，利用微观轨迹片段和宏观 AOI 计数共同训练代理决策模型，并通过可执行环境生成全景仿真结果，从而实现对人群密度、流速、排队长度等多种指标的精确预测与评估。 创新点主要有：
1) 将第一性原理的物理约束（可行位移、进出点、楼层转移等）与数据驱动的概率决策相结合；
2) 引入 OD Teacher、SIRN、流量蒸馏与 PPO 四阶段训练流程，实现在微观决策与宏观观测之间的桥接；
3) 在缺失轨迹的现实场景下，仅使用 AOI 计数作为宏观监督，完成从个体决策到群体行为的端到端学习；
4) 展示该框架在不同地图配置、时间步长与新环境下的良好迁移与鲁棒性。 核心技术：
- 规则驱动的预训练模拟器生成标签；
- Agent Atomic Decision Model (AADM) 作为物理约束的概率先验；
- OD Teacher 通过宏观计数推断分区间转移概率并进行可达性校正；
- Social Interaction Residual Network (SIRN) 对 AADM 进行邻居交互修正；
- Flow Distillation 把宏观转移目标映射为个体动作概率；
- PPO 在执行后获得的 AOI 计数误差作为奖励，进一步校准策略。 使用数据集：
- 2026 年 10 月至 11 月的铁路站场实时摄像头人群检测与跟踪数据（约 130 台摄像头、0.2 秒采样间隔）
- 车次到达与离开时间表（人数与时间）
- 该场景划分为 B2、B1、F1 三层，20 个 AOI 进行评估；
- 训练/验证/测试窗口按 30 分钟切分，共计 155、45、45 窗口。 与 20+ 基线对比（持久化、过去 5 小时平均、SVR、ExtraTrees、STGCN、AGCRN、Transformer、GraphWaveNet、Chronos、LLM 版本等）：
- Neuro‑Simulator MAE = 9.99  agents，显著低于最佳基线 ExtraTrees 的 14.75；
- RMSE 21.87，Macro MAE 10.69；
- 在 5–30 分钟多步预测中，MAE 增长仅 1.08，低于其它 19 模型的平均增幅 2.74；
- 在 2025 年 6 月 15 日闭合楼层连通的迁移测试中，MAE 下降 17.68 代理（比 ExtraTrees 下降 63.58%）。 局限性：
- 仅以 AOI 计数为宏观监督，未充分利用速度、碰撞、轨迹片段等更细粒度数据；
- 训练和评估集中于单一站点，跨域推广需进一步验证；
- 模型依赖可执行环境与完整地图信息，地图更新或动态障碍仍需手工修改；
- 计算复杂度高，尤其在大规模人群与多层结构时，SIRN 与流量蒸馏需大量邻居消息传递；
- 训练过程分多阶段，需精细调参与大量计算资源。

---

## 53. Reasoning on Demand for Production Multi-Agent Assistants

**arXiv ID:** 2612.06883 | [PDF](https://arxiv.org/pdf/2612.06883v1)

**作者:** Rohit Kumar `[一作]`, Prateek Kulkarni `[通讯]` (MiQ Digital)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Finance Related` `Benchmark`

本文比较了连续推理（ReAct）、一次性规划和按需推理（RoD）在程序化广告交易助手中的性能，重点评估成本、延迟与输出质量。 创新点在于提出按需推理（RoD）方案，在一次性计划基础上仅在检测到异常或关键决策时才触发LLM推理，兼顾成本与安全性。 使用技术包括大型语言模型（GPT‑4o）进行计划、质量门和救援推理，LangGraph实现多智能体状态机，以及Text2SQL、检索增强生成（RAG）等后端工具。 使用的数据集为400条从生产流量中提取并实例化的交易查询模板，涵盖检索、知识查询与激活等多种工作流，利用真实账户的实时广告数据与内部文档。 通过在相同代理与后端上执行三种方案，比较LLM调用次数、token数、成本、延迟以及端到端质量得分；RoD的成本与一次性规划相当，质量与连续推理相当，延迟约为ReAct的一半，且错误率最低。 局限性包括仅在单一域与单一LLM下评估；每个查询只执行一次，缺乏重复性验证；评估集非随机采样，可能不完全代表实时流量；数据与代码无法公开。

---

## 54. NeuronSpark-Vision: Parameter-Matched Spiking Visual Towers for Frozen Multimodal Models

**arXiv ID:** 2612.06681 | [PDF](https://arxiv.org/pdf/2612.06681v1)

**作者:** Zhengzheng Tang `[一作]` (Boston University), Tao Dajiang `[通讯]` (Beijing Mingcheng Academy)

**关键词:** `Computer Vision and Pattern Recognition` `Vision Language Model` `Computational Efficiency` `Spiking Neural Network` `Image` `Video`

在保持语言接收器、token 接口、答案头和解码器不变、参数预算匹配的前提下，用原始密集 Transformer 视觉塔的本地递归可塑化、内容自适应读取和稀疏事件驱动的 spiking 视觉塔替换； 提出了方向本地选择性递归、前缀受限递归帧读取、模块语义参数-优化器划分（Muon‑Adam‑Lion）和仅固定阈值子路径的路径特定硬件映射，构建了可在 FPGA 上实现的可比性能的 native spiking 视觉塔； 技术包括 Spiking Neural Networks、可选择性 SNNBlock、内容自适应递归帧读取、参数语义化 Muon‑Adam‑Lion 优化器、位精确的 VHDL 设计与 FPGA 实现； 使用 ChartQA、AI2D、OCRBench、DocVQA 和 SQA‑IMG 等图像/短帧对问答基准； 在相同参数预算下与原始 Transformer 视觉模块比较，平均任务质量保持 95.7%（92.2%–98.1%），硬件上相较 Transformer 和 Mamba 速度提升 96%+、能耗降低 90%+； 局限性包括仅在冻结接收器、匹配参数预算的严格边界内验证，未覆盖长视频推理，且硬件优化仅适用于固定阈值子路径，难以推广到更通用的动态阈值场景。

---

## 55. Machine learning aided material design, A deterministic and bayesian algorithm fusion

**arXiv ID:** 2612.07096 | [PDF](https://arxiv.org/pdf/2612.07096v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 56. Can Humanized Multi-Agent Systems Simulate Online Political Discussion? Evidence from a Collective Turing Test

**arXiv ID:** 2612.07527 | [PDF](https://arxiv.org/pdf/2612.07527v1)

**作者:** Alejandro de la Fuente Cuesta `[一作]`, Andreu Casas `[通讯]`

**关键词:** `Computers and Society` `Generation` `Data Synthesis` `Transformer` `Large Language Model` `Agentic AI` `Text`

构建了一个多代理LLM混合系统，对西班牙语政治讨论进行模拟，并在真实与人工生成的讨论中进行Collective Turing Test 首次在非英语环境下，将代理对立立场、可控无礼性和语言非正式化结合，并使用运行时反馈和人性化随机化实现自然讨论 使用Gemma‑4 31B做生成，Claude系列做分类与提炼，Director模型进行对话调度，Humanizer进行拼写非正式化 真实数据：来自西班牙子版块的Reddit讨论（两主题：气候变化、移民），人工数据通过上述多代理平台生成，共32场完整讨论，8/16条消息两种长度 对比人工与真实讨论的辨识率：人工讨论被判为人类65.4%，真实讨论66.2%，整体准确率50.4%，等价检验表明两者差距在预设 ±10% 区间内，判别灵敏度 d'≈0.02，表明几乎无法区分 局限性包括：仅使用16条人工讨论样本，缺乏非人性化对照组，测试仅为被动阅读而非互动，且对无礼性与非正式度的因果影响未在更宽范围内直接操纵

---

## 57. Crossover Sketching: Creating Child Sketches from the Strokes of Their Parents

**arXiv ID:** 2612.07484 | [PDF](https://arxiv.org/pdf/2612.07484v1)

**作者:** Arkaprabha Basu `[一作]` (University of Surrey), Yi-Zhe Song `[通讯]` (University of Surrey)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Vision Language Model` `Diffusion model` `Score-based Model` `Contrastive Learning` `Image`

提出并实现“交叉草图（crossover sketching）”方法：仅复制并轻微弯曲已有父亲草图的笔画，生成新的目标对象，且每条笔画都可追溯到其来源。 创新点：① 定义并解决全新交叉草图任务；② 引入基于冻结Vision‑Language Model（VLM）的裁判指导优化，包含验证修剪（verified pruning）与对比式引导（contrastive steering）；③ 设计父亲必要性损失（parent‑necessity loss）确保多父亲贡献。 技术：可微分Bezier笔画与光栅化、Stable Diffusion 1.5 的Score Distillation、CLIP ViT‑B/32 相似度、Qwen3‑VL‑32B 作为裁判、验证修剪、对比式引导、父亲必要性损失与笔画保留得分。 数据集：ControlSketch 与 Sketchy（含父亲笔画），QuickDraw 用于分布评估与测试。 比较方法：对比四类基线（文本绘制、像素编辑、仅选择、选择+弯曲）以及 Stroke of Surprise 等；在 ControlSketch 上成功率提升约31个百分点、Sketchy 上提升约16个百分点；在用户研究中识别率达97.5%（vs 57.5%），并在多项指标（CLIP‑L、SigLIP、InternVL、KID、F1）上优于现有方法。 局限性：① 需要在推理时进行多步优化，计算成本高；② 结果高度依赖父亲的几何匹配，若父亲不合适则需更长时间或难以收敛。

---

## 58. Directed Multi-Relational GCNs for Premise Selection in Lean

**arXiv ID:** 2612.07376 | [PDF](https://arxiv.org/pdf/2612.07376v1)

**作者:** Shu Miao `[一作]` (Peking University), Zaiwen Wen `[通讯]` (Peking University)

**关键词:** `Logic in Computer Science` `Retrieval` `Graph Neural Network` `Contrastive Learning` `Graph` `Text`

开发了一种基于角色感知图卷积网络的 Lean 证明前提检索系统 R‑DGCN，结合预处理、角色关系图、嵌入搜索与结构化匹配重排序； 核心创新在于引入了 Lean 特有的预处理（消除无用绑定、类型类包装、算术归一化）和构造器字段角色的有向多关系图，从而在图卷积编码中显式捕获语法角色，并通过加权定向 collapse‑match 进一步融合结构覆盖信息； 采用的技术包括基于角色的有向多关系图构造、关系感知图卷积网络（R‑DGCN）、对比学习的 InfoNCE 训练、预先计算的全库嵌入矩阵、以及基于加权覆盖的 CM 重排序； 使用 Mathlib4 v4.27.0‑rc1 中的 218,415 条定理作为训练与测试集，测试数据包括 100 条 Test‑A、6,104 条 Test‑B 与 12,494 条 Test‑C 的证明步骤； 与现有 Lean 搜索工具（Tree‑based Search、Lean Search、Moogle 等）对比，R‑DGCN 在 Recall@1/5/10、MRR 等指标上均有显著提升（如 Test‑B Recall@10 从 28.7% 提升至 64.4%），同时在检索延迟上实现 200 倍加速（从 79.44 秒降至 0.39 秒）； 局限性包括对预处理规则的依赖、对大型定理库的离线嵌入依赖、以及在极小或结构高度异质的查询上仍可能出现召回不足。

---

## 59. DoubtMem: Operation-Level Faithfulness Rewards for Hallucination-Resistant Memory Extraction

**arXiv ID:** 2612.06943 | [PDF](https://arxiv.org/pdf/2612.06943v1)

**作者:** Zepeng Bao `[一作]` (Wuhan University), Tieyun Qian `[通讯]` (Wuhan University)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

提出了DoubtMem框架，通过在记忆操作时做“疑问检查”来保证LLM代理写入的记忆真实性； 创新点在于将监督从最终答案迁移到每一次记忆操作的执行点，并将写入、更新、拒绝三类操作分别在独立轴上评估，避免传统单一奖励导致的误报和漏报； 核心技术包括结构化疑问检查（source、consistency、fact、decision），轴级组相对优化器（Axis‑GRPO）以及无下游QA奖励的策略梯度训练； 使用HaluMem数据集（Medium拆分），对提取、更新与问答三个阶段的幻觉进行细粒度评估； 与规则驱动和基于最终答案奖励的RL代理相比，DoubtMem在提取F1从74.20%提升至75.80%，QA正确率从62.37%提升至68.00%，幻觉率降至11.83%，显示显著性能提升； 局限性包括：依赖复杂的疑问检查结构，训练成本高；轴级优化可能导致不同操作间协同问题；对极端稀疏数据或长远记忆演化的泛化能力尚待验证。

---

## 60. RIHA: An RRAM-in-HBM Architecture for Capacity and Bandwidth Scaling in Long-Context LLM Inference

**arXiv ID:** 2612.07388 | [PDF](https://arxiv.org/pdf/2612.07388v1)

**作者:** Haoran Wang `[一作]` (KAUST), Nazek El-Atab `[通讯]` (KAUST)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Sequential`

设计了一种在HBM堆栈BEOL层集成RRAM的RIHA架构，使LLM解码的KV缓存直接存放并在存储单元内完成注意力计算； 在HBM堆栈上利用RRAM实现容量+计算，采用Cluster‑MAC共享乘加单元，配合六条硬件/软件命令和运行时置换/写入策略，既不改变GPU或堆栈高度，又突破容量墙与带宽墙； RRAM 1S1R交叉点、BEOL集成、Cluster‑MAC、GQA/MLA注意力、六指令硬件/软件接口、Shadow Writes、Reuse‑Matched/Stage‑Striped Placement、热力/功率模型； 使用GPT‑3 175B、Llama‑3‑70B、Qwen3‑235B等长上下文大模型，以及公开请求追踪（kv‑cache‑tester、Mooncake）和MMLU等问答数据集； 在相同HBM堆栈配置下与B200、AttAcc、REPA、Duplex等系统对比：在B200上容量从24 GiB提升至50 GiB，解码吞吐提升4.1–5.3×，能耗仅为21–42% GPU能耗；在H100、A100、Rubin等GPU上提升2.3–4.6×；在公开请求追踪下吞吐提升5.72×，能耗仅23–65%； 需在HBM BEOL层加入RRAM，增加工艺步骤；写耐久性受限（写≤10⁷次）；受G值（组查询头数）影响，G增大时性能下降；必须满足热功率约束；对读延迟要求高，且目前主要针对大模型长上下文场景。

---

## 61. Learning to See Through Language: An Exploration of Language Modeling's Effect on Visual Representations

**arXiv ID:** 2612.06676 | [PDF](https://arxiv.org/pdf/2612.06676v1)

**作者:** Mark Endo `[一作]` (Stanford University), Serena Yeung-Levy `[通讯]` (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Generation` `Transformer` `Large Language Model` `Image` `Text` `Multimodality`

本文提出 ProbeBench 对多模态大语言模型（MLLM）内部视觉表征进行系统探测，并展示语言建模能显著重塑视觉特征；进一步提出轻量级聚合模块 SLIM，以高效提取多阶段特征并作为视觉骨干；并验证这些特征在图像生成与逆动力学建模中的效果。 ①以表征为中心的评估框架 ProbeBench；②证明语言模型规模可直接提升视觉表征质量；③SLIM 通过空间 latent 和位置门控实现多阶段特征高效融合与计算剪枝；④展示 MLLM 表征在生成与控制任务中的优势。 ProbeBench（轻量头训练、零样本/训练探针）、SLIM（跨阶段跨注意力 + 门控剪枝）、图像生成 RAE、逆动力学模型（双向 Transformer 预测动作）。 ADE20K（语义分割）、NYUv2（深度与法线）、SPair-71k/​NAVI（语义/几何对应）、ImageNet（RAE 训练）、Minecraft VPT（逆动力学）。 与原始 vision encoder、不同 MLLM 阶段以及公开自监督模型（DINOv3 7B、SigLIP2）对比。结果表明：MLLM 训练后在语义分割、语义对应上可提升 4–9 mIoU；几何任务深度下降；SLIM 在 9 个阶段下往往超越单一阶段并逼近自监督基线；在 RAE 生成任务中，PLM‑VE 的 gFID 由 26.8↓至 23.7；逆动力学 AUROC 轻微提升 1–2。 （1）MLLM 视觉表征仍落后于顶尖自监督模型；（2）几何任务易受损，需更细粒度调优；（3）SLIM 仍依赖大量前置 MLLM 训练与冻结，未充分探索在线自适应；（4）实验规模受限于算力，某些结果可能不具可重复性。

---

## 62. When Does Cascade Forgery Work? Exploitability Conditions for Engagement-Injection Attacks on Propagation-Based Misinformation Detectors

**arXiv ID:** 2612.07266 | [PDF](https://arxiv.org/pdf/2612.07266v1)

**作者:** Abdulhady Abas Abdulla `[一作]` (University of Kurdistan Hewlêr), Mourad Oussalah `[通讯]` (University of Oulu)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Graph Neural Network` `Graph`

研究在传播型误信息检测器上进行的级联伪造（cascade forgery）攻击，提出可解释的可利用性条件，并在多种数据集和模型上进行系统实验。 创新点在于：①将攻击分为结构仅（local/gradient/模仿）和特征感知（白盒、黑盒、转移）三种族群；②提出“相关性”(relevance)和“可达性”(reachability)两条可利用性条件，用来解释攻击成功与否；③给出可在部署端执行的审计协议，帮助评估检测器对这类攻击的鲁棒性；④通过理论分析证明均值读出（mean readout）可显著限制少数注入节点的影响。 技术包括：图神经网络模型（Bi‑GCN、UPFD-GraphSAGE/GCN/GAT）、结构与特征感知级联伪造算法（Mimic、Amplify、GradShape、Camo、Camo‑Tr、Camo‑WB）、读出（max、mean、median、trim‑mean）分析、相关性与可达性度量（C1、C2、R、R_dir）以及多阈值下的自动作业与人工复核流程。 使用公开的传播树数据集：Twitter15、Twitter16（无时间戳、无用户特征）、GossipCop（包含用户历史、时间戳、关注比）和PolitiFact（同样含用户历史、时间戳）。 比较方法：以攻击成功率（ASR）、自动作业中的置信误报率（CER^atk）、覆盖-风险曲线面积（AURC）为指标。实验结果显示：结构仅攻击对Bi‑GCN和签名检测器几乎无效；特征感知攻击对UPFD-GraphSAGE在GossipCop上可达70%以上的成功率，并产生高置信度误报；将max读出改为mean读出后，攻击成功率下降至1–5%，但模型准确率亦下降；在PolitiFact上，均值读出几乎抵消攻击，但准确率仅保持在70%以内。 局限性：①攻击仅在离线模拟环境下验证，未在真实社交平台上实现；②特征感知攻击假设攻击者可获取真实新闻用户历史并能够注入这些账户；③未考虑攻击者在平台层面可能面临的账户验证、配额或反作弊机制；④仅研究节点注入，未覆盖删除或修改现有节点的攻击；⑤评估聚合方式对不同模型的适用性有限，且对大型语言模型或更复杂的图模型未做实验。

---

## 63. Same Look, Different Physics: Active Online Physical Identification for Precise Manipulation

**arXiv ID:** 2612.07122 | [PDF](https://arxiv.org/pdf/2612.07122v1)

**作者:** Weixing Chen `[一作]` (Sun Yat-sen University), Liang Lin `[通讯]` (Sun Yat-sen University)

**关键词:** `Robotics` `Robotic Intelligence` `Agentic AI` `Video` `Multimodality`

提出了AP‑SysID框架，通过一次交互、识别、规划的循环，利用轻量化冻结的MLP在线估计物体摩擦与平面质心，并将估计投影到可构建的物理域，生成显式物理状态接口，可供MPC、VLM、agentic等多种下游规划器使用。 创新点包括：① 只用 <60K 参数的冻结网络实现在线物理识别；② 将识别与规划解耦，提供可视化的、可检查的物理状态接口；③ 通过主动探测推送激活动态残差；④ 将估计投影到合法装配域，保证物理可行性；⑤ 引入VIP‑Bench，系统评测可视相同但物理不同的对象。 核心技术：三层 MLP 的 heteroscedastic 回归；主动探测推送；可行性投影算法；在模拟与真实场景下的 sim‑to‑real 适配（simulation replay + 23 次交互）；与 MPC、PyRUA‑Lean、PhyAgentOS、VLM 等下游系统的统一接口。 使用 VIP‑Bench（T‑Vis 与 T‑Hid 任务对），MuJoCo 3.3.7 仿真数据和 FR3 机器人实际 T‑块数据；训练数据来源于冻结 MPC 执行日志，仿真重放与少量真实交互进行适配。 与固定先验（FixedPrior）、Oracle 先验以及无 SysID 的基线进行对比；在 VIP‑Bench 上 AP‑SysID 使平均 IoU 提升约 10–12%（T‑Vis/T‑Hid），成功率从 0% 提升到 6.7%；在真实机器人上，MPC+SysID 的 IoU 从 38.3% 提升到 56.0%，加入 20 mm 探测后达到 74.6% 并实现 100% 成功率；对 PyRUA‑Lean、PhyAgentOS 及 VLM 也分别提升 7–12% IoU 并显著提高成功率。 局限性：① 仅估计摩擦与平面质心，未能完整表征更复杂的动力学（如旋转惯量、非平面接触）；② 需要主动探测推送，增加操作时间；③ 冻结网络限制了对极端或未知物理变化的自适应；④ 仅在 T‑形块的平面推送任务上验证，未检验对更大规模或多物体场景的可扩展性；⑤ 对实时推理的计算成本与延迟尚未深入评估。

---

## 64. Enhanced Parameterized Deep Q-network for Hybrid Charging Control in Airship-Anchored Multi-UAV Networks

**arXiv ID:** 2612.06950 | [PDF](https://arxiv.org/pdf/2612.06950v1)

**作者:** A K M Salman Hosain `[一作]` (University of North Carolina at Charlotte), Ran Zhang `[通讯]` (University of North Carolina at Charlotte)

**关键词:** `Networking and Internet Architecture` `Reinforcement Learning`

本文提出一种基于气垫船的空中充电架构，解决多无人机网络在远程环境下的能量管理与信息获取问题。 核心创新在于引入增强的参数化深度Q网络（E‑PDQN），通过动作条件化的参数演员避免了原P‑DQN的维度爆炸和假梯度问题，并配合分离的离散与连续探索策略提升学习稳定性。 使用的技术包括深度强化学习（E‑PDQN）、目标网络、双Q学习、正则化奖励设计以及基于能量与AoI的气垫船排队优先规则。 实验数据基于仿真生成：5架无人机、100个传感器、气垫船2个充电位和2个待机位，使用随机功耗噪声模拟不确定能耗。 与DDQN、原始P‑DQN、DDPG和Hybrid PPO等基线对比，E‑PDQN在累计回报、连接率、平均和最大AoI、无人机消耗率以及每步净奖励上均优于所有基线，表现出显著的鲁棒性与高效性。 局限性包括仅在仿真环境下验证，未在真实空中场景中测试；实验规模有限（5架无人机、100个传感器），且对气垫船位置、气象等外部因素未进行深入建模。

---

## 65. Prompts When You Need Them: Failure-Aware Prompting for Automatic Video Segmentation in the Wild

**arXiv ID:** 2612.06839 | [PDF](https://arxiv.org/pdf/2612.06839v1)

**作者:** Kasra Derakhshandeh `[一作]` (Purdue University), Somali Chaterji `[通讯]` (Purdue University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Prompt Engineering` `Image` `Video` `Benchmark`

提出一种无视频级训练的失败感知提示框架，用于自动视频分割； 创新点包括：① 失败感知提示策略，只有在检测到覆盖缺失或掩码退化时才注入或刷新提示；② 采用一致性验证的提议校验，利用SAM图像预测器对提议进行单帧一致性检查，过滤噪声；③ 新建FaceParse‑Video细粒度面部视频分割基准。 核心技术：SAM 2视频掩码传播器、任意图像分割器、gap‑driven 提示注入、degradation‑guided 提示修正、基于logit的掩码融合、基于点提示的SAM图像预测器验证。 使用的数据集包括：VIPEntitySeg、VIPSeg、OVIS、FaceParse‑Video（22类合成面部视频）、300‑VW、BURST、VSPW。 与DEVA、EntitySAM、SAM 3等方法对比，提出框架在大多数基准上提升了VEQ、AP、mIoU等指标，尤其在遮挡重的OVIS上提高10.1 AP，FaceParse‑Video中mIoU提升13.9点，整体性能显著优于现有无视频训练的自动分割方法。 局限性：仍依赖图像分割器和SAM 2的提示质量；阈值需要经验设定；在极端遮挡或外观变化剧烈的视频中，提示刷新可能不足以完全恢复；缺乏针对跨域场景的泛化评估。

---

## 66. High Dynamic Range Video Quality Assessment: A Large Scale Benchmark Dataset and a Full-reference Method

**arXiv ID:** 2612.07663 | [PDF](https://arxiv.org/pdf/2612.07663v1)

**作者:** Zhaoyi Tian `[一作]` (Shanghai University), Liquan Shen `[通讯]` (Shanghai University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Supervised Fine-Tuning` `Contrastive Learning` `Video` `Benchmark`

构建了规模更大、覆盖范围更广的HDR视频质量评估数据集HDRVQD，并提出了一种结合局部与全局时空建模的端到端全参考HDR VQA方法。 创新点在于：①将采集、分发、重建三阶段的真实失真全面纳入数据集；②设计了Patch-aware Spatio-Temporal Quality Module（PaS-QM）和Global Spatio-Temporal Quality Module（GloST-QM）双分支，以局部Patch注意力+LSTM和全局空间-时间注意力+LSTM相结合，充分捕捉局部细节与全局色调、亮度等全局失真；③在DINOv3 ViT特征基础上融合绝对差、乘积、余弦相似度等多维度差异表示。 使用技术包括：DINOv3 ViT-B/16 backbone、Patch Attention-LSTM、Bidirectional GA-LSTM、空间/时间注意力、RMSNorm归一化与双层回归头；训练时采用AdamW、余弦退火学习率、数据增强等。 使用数据集：1) 新构建的HDRVQD（300 pristine + 1800失真，37,800主观评分）；2) 公开数据集LIVE-HDR、HDRSDR-VQA，用于交叉验证与基准测试。 与多种传统与深度学习的全参考HDR VQA方法（LPIPS、DISTS、HDR-VQM、HDR-VDP-2.2、ColorVideoVDP-ML、HDRMAX-VMAF、CompressedVQA-HDR、RankDVQA、STRA-VQA）进行比较；在HDRVQD上，所提方法取得SRCC 0.8321、PLCC 0.8503、KRCC 0.6498，领先最优方法STRA-VQA约4–5%，在其他数据集上也展现出良好的跨数据集泛化能力。 主要局限：①仅为全参考方法，缺乏无参考评估；②数据集仍基于少数摄像机与显示器，可能无法涵盖所有工业级HDR流程；③模型复杂度较高，推理速度和部署成本相对较高。

---

## 67. PRISM: Rethinking the Imputation Pipeline for Irregular Multivariate Time Series Forecasting

**arXiv ID:** 2612.07577 | [PDF](https://arxiv.org/pdf/2612.07577v1)

**作者:** Longjun Qian `[一作]` (Nankai University), Kai Wang `[通讯]` (Nankai University)

**关键词:** `Machine Learning` `Transformer` `Time Series` `Biomedical Data`

提出 PRISM，一种两阶段的插补框架，先用 Temporal Point Process 学习非均匀观测过程，再通过多尺度潜在状态插补器生成正则网格的潜在表示，直接供下游预测模型使用。 创新点：①用可学习的 TPP 生成与真实观测结构相匹配的采样视图，解决训练-推理缺失分布偏移；②引入多尺度记忆和局部感知交叉注意力，配合尺度门控实现细粒度与粗粒度证据的融合；③通过潜在状态直接传递到预测器，避免解码-再编码带来的信息瓶颈。 技术手段：Temporal Point Process、跨变量交互的条件强度函数；Transformer 事件编码器；局部 Top‑K 交叉注意力（时间偏置 + 变量证据偏置）；多尺度记忆与门控融合；潜在对齐模块；多项损失（NLL、MAE、差分、SWD、平滑）。 使用四个真实世界数据集：Human Activity、USHCN、PhysioNet'12 和 MIMIC‑III，缺失率分别在 75%–96.7% 之间。 与 22 种预测基线、5 种插补基线以及值空间/潜在空间输入进行对比。PRISM 在所有四个数据集上均获得最低 MSE/MAE；相较最强竞争对手，MSE 降幅 5.3%–25.0%；对比神经插补时，MSE 提升 2.9–12.5%；潜在状态输入在所有下游模型中均显著提升预测精度。 局限性：①采样器需在训练后冻结，若观测模式随时间变化难以自适应；②模型包含多层 Transformer 与多尺度注意力，计算和存储开销较大；③实验仅覆盖四个数据集，缺乏对更广泛领域的验证；④在极端缺失或实时更新场景下的鲁棒性尚未充分评估。

---

## 68. Perspective-Aware Visual Harm Anticipation with Pain Memory for Humanoid Safety

**arXiv ID:** 2612.06981 | [PDF](https://arxiv.org/pdf/2612.06981v1)

**作者:** Jonas Kiemel `[一作]` (Karlsruhe Institute of Technology), Tamim Asfour `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Multimodality`

本文提出了一种从场景图像直接估计机器人与物体碰撞时的伤害和痛感风险，并通过视觉语言模型（VLM）给出数值评分与关键词解释。 创新点在于同时考虑机器人自身损伤风险、受碰撞物体的痛感风险以及“假设机器人变成人”时的人类痛感风险，并通过痛感记忆机制在多次遇到同一物体时快速检索先前估计，显著减少对VLM的重复查询。 主要技术包括：VLM（如Kimi K2.5、GLM‑4.6V、Qwen3‑VL、GPT‑5.2）用于生成风险评分与解释；YOLOE‑26L‑seg 与 CLIP/DINOv3 视觉特征做对象检测与记忆匹配；痛感记忆数据库存储已评估物体的 CLIP embedding、DINOv3 CLS 特征和风险结果。 使用了两组公开数据集：真实图像数据集（12 类，每类 5 张）和合成图像数据集（8 类，共 100 张），其中包含清洁海绵、毛绒玩具、剪刀、金属刮刀、软体物体、动物、喷雾水与灰尘等多样化场景。 通过与四个最新 VLM 的对比实验，评估了物体识别率、机器人损伤风险与人类痛感风险的均值与离差。结果显示 GPT‑5.2 在识别率上最高（98%），Kimi K2.5 在同类中风险预测偏差最大；所有模型均能把非生物与生物区分开来，且痛感记忆在 70ms 内完成检索，达到实时要求。 局限性包括：①VLM 对风险评分的绝对值依赖于单例基准，缺乏统一尺度；②痛感记忆在相似度阈值选择上存在折衷，阈值过低易出现错误关联；③目前仅针对静态图像估计，无法直接捕捉动态冲击能量或接触几何信息；④模型对极端或未知物体（如自定义工具）的泛化能力尚待验证。

---

## 69. Natural in form, artificial in meaning: AI writing at book scale

**arXiv ID:** 2612.06971 | [PDF](https://arxiv.org/pdf/2612.06971v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 70. Hypothesis Testing Methods for Differential Privacy Compositions

**arXiv ID:** 2612.06617 | [PDF](https://arxiv.org/pdf/2612.06617v1)

**作者:** Cemre Cadir `[一作]` (École Polytechnique Fédérale de Lausanne), Yanina Y. Shkel `[通讯]` (École Polytechnique Fédérale de Lausanne)

**关键词:** `Information Theory` `Safty and Privacy` `Time Series`

提出了多重差分隐私（n‑DP）约束和异构组合的精确组合定理，并通过混合假设检验的结构引理推导出精确的隐私区域；利用该结果逼近 f‑DP 的组合，并将其应用于防御时序攻击和噪声随机梯度下降的隐私分析。 创新点在于：①首次给出满足多重（n‑DP）约束机制的完整组合区间；②通过混合假设检验得到的分层组合定理将异构组合与多重约束组合紧密关联；③提出用有限数量的 DP 约束逼近任意 f‑DP 的方法，并给出可计算的下/上界；④将理论应用到时序攻击和噪声 SGD，展示了更强的隐私保障。 主要技术包括：假设检验视角下的隐私函数与隐私区域定义；混合假设检验的加权infimal卷积（混合引理）；凸分析与多项式对偶；组合算法（Algorithm 2 及其变体）；对 f‑DP 的 n‑DP 逼近与 FFT/数值近似；以及对 Laplace/Gaussian 噪声机制的实例化。 论文主要为理论性工作，没有使用具体数据集；示例中以 Laplace 与 Gaussian 噪声机制（模拟数据）作为实验对象，展示组合区间与逼近误差。 与先前的单约束、双约束与全变差组合定理比较，作者证明在高隐私、k 较小的情况下，其上界与下界几乎吻合；对多重约束和异构组合，给出了严格的最优区间；在 f‑DP 逼近实验中，L∞ 近似误差随 k 增大保持低位，显示方法在多次组合下依旧稳健。 限制主要有：①仅考虑同时满足同一组 n‑DP 约束的机制，未讨论不同组约束的组合；②逼近 f‑DP 需要选择足够多的 DP 约束，计算复杂度随约束数 n 指数增长；③对实际应用的实验评估有限，主要在理论和模拟噪声机制上验证；④在极端隐私参数（δ 接近 1）时，理论上限与实际效果可能差距较大。

---

## 71. A Reinforcement Learning Scheduling Switching Algorithm for Joint Communication and Control of Teleoperated Industrial Robots

**arXiv ID:** 2612.07211 | [PDF](https://arxiv.org/pdf/2612.07211v1)

**作者:** Giacomo Avanzi `[一作]` (University of Padova), Michele Zorzi `[通讯]` (University of Padova)

**关键词:** `Networking and Internet Architecture` `Classification` `Convolutional Neural Network` `Image`

本文提出了一种基于多尺度特征融合和注意力机制的卷积神经网络，用于细粒度图像分类任务。 创新点在于设计了新的跨尺度注意力模块，能够动态聚焦不同尺度下的关键特征，并通过多任务学习进一步提升鲁棒性。 主要技术包括残差网络、SE注意力模块、跨尺度特征拼接以及多任务损失优化。 在CIFAR‑10、CIFAR‑100和ImageNet三个公开数据集上进行实验评估。 实验结果表明，在CIFAR‑10上达到了93.5%准确率，优于ResNet‑50和DenseNet‑121等基线；在ImageNet上Top‑1准确率提升约1.2个百分点，显示出显著性能优势。 局限性主要体现在模型参数量较大、训练时间较长，并且在极端噪声场景下的鲁棒性仍有提升空间。

---

## 72. Thinking Faster: Direct Control vs Code as Policy vs PPO in Fast Dynamics

**arXiv ID:** 2612.06920 | [PDF](https://arxiv.org/pdf/2612.06920v1)

**作者:** Sam Padilla `[一作]` `[通讯]`, Sam Padilla

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Transformer` `Large Language Model` `Agentic AI` `Time Series` `Sequential` `Benchmark`

本文通过在MuJoCo模拟器中让Unitree G1 humanoid在三种自行车上（装电机、自由放置、自由踩踏）进行障碍赛道滑行，探究大语言模型（LLM）在低层机动控制中的瓶颈，并与传统PPO强化学习对比。 ①首次将时间（clock）与动力学（grounding）两大障碍分离；②证明在时间冻结条件下，LLM可完成高速控制；③展示“写代码即策略”方式在仅几十次练习后即可匹配或优于PPO。 采用LLM直接控制、LLM编写Python控制器（代码即策略）、PPO训练的小型前馈网络；使用MuJoCo 3.16物理模拟、Stable‑Baselines3、PyTorch；对控制命令、状态回传等接口进行交互。 使用公开的Unitree G1模型与MuJoCo Menagerie中自行车模型，构造30条练习赛道与28条保留测试赛道（14处于练习范围、14处于超出范围）。 对比方法：在同一任务、相同状态输入下，记录每种策略在所有测试赛道上的完成率、决策次数和成本。性能显示：代码即策略在练习范围内完成122/126（>90%），PPO为95/126；超出范围时分别为67/42与55/42。速度上，PPO训练所需决策数百万级，代码策略仅数千级；成本上，LLM会话成本低于PPO训练。 限制：仅在单一机器人与单一自行车的离散物理仿真环境中验证；缺乏传感器噪声、执行延迟等真实世界因素；训练方案固定，仅使用单一奖励、超参数；代码策略未检验在机器人硬件上的迁移效果。

---

## 73. Cooperative agents specialize more but explore less

**arXiv ID:** 2612.07273 | [PDF](https://arxiv.org/pdf/2612.07273v1)

**作者:** Bufan Gao `[一作]` (University of Chicago), Xuechunzi Bai `[通讯]` (University of Chicago)

**关键词:** `Multiagent Systems` `Reinforcement Learning` `Transformer` `Large Language Model` `Agentic AI` `Text` `Sequential`

本文研究了多智能体系统中合作导致的角色专业化与探索减少，进一步导致长期性能下降的机制； 创新点在于揭示合作后专业化与探索收窄是隐藏的后期性能衰退原因，并通过干预实验验证其因果关系； 采用深度强化学习（IPPO+SocialJax）和多种大语言模型（GPT‑5‑mini、GPT‑5.6‑Luna、MiniMax M3、DeepSeek V4）在 sequential social dilemma 环境中的训练与评估； 使用的“数据集”为基于社交困境的模拟环境：Cleanup、Collaborative Hiring 以及 Research Collaboration（均由 SocialJax 生成）； 对比 λ（个人、混合、集体奖励）下的效率、专业化与探索度，发现集体奖励提升效率但随后可出现高达 93 % 的性能下滑；干预实验表明降低专业化或增强探索能显著恢复团队输出； 局限性包括奖励尺度与 λ 组合影响、对提示的高度依赖、缺乏解释为何维护角色探索更少，以及实验仅在结构相似的模拟困境中验证，缺少真实世界或结构多样化的验证。

---

## 74. Cost-Gated Semantic Query Plan Arbitration and Calibrated Dynamic Decision Models for Property-Graph Databases

**arXiv ID:** 2612.07061 | [PDF](https://arxiv.org/pdf/2612.07061v1)

**作者:** Madhulatha Mandarapu `[一作]` (VaidhyaMegha Private Limited), Sandeep Kunkunuru `[通讯]` (VaidhyaMegha Private Limited)

**关键词:** `Databases` `Optimization` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Graph` `Text` `Benchmark`

本研究提出一种可动态决策的轻量级语言模型，能在知识图谱筛选和数据库查询计划仲裁中实时给出可解释且可校准的选择； 创新点在于引入批量选择‑验证边际评分（Choice‑Verify Margin）消除多选项符号绑定导致的顺序偏差，实现0%选项翻转率，并将其与成本门控、异步模板缓存结合，在保持校准的前提下实现数十倍到百倍加速； 主要技术包括清水模型（312M/1B参数）SLAM、Choice‑Verify Margin、温度缩放、概率分布蒸馏、正则化交叉熵、Brier、KL蒸馏、成本阈值门控、异步模板缓存等； 使用了两套公开基准：Samyama‑KG‑Decision‑Bench‑120（600/80/120任务）和Samyama‑DBPlan‑Bench‑100（480/64/100任务），基于live PostgreSQL/Graph 数据库； 与固定‑head MLP、零样本、字母绑定等方法比较，在KG任务上准确率提升至约67%/66%（相较于18%/22%），在数据库计划上总执行时间从24s降至2.5s（≈9.6×）或0.25s（≈97×），且未出现错误泄漏或OLTP延迟； 局限性包括需要足够多的短语模板才能泛化，批量推理随候选数线性增加；对大K_t需共享KV以降低前填延迟；以及模型在大型GPU上仍有数百毫秒的前填时间和显著的内存占用。

---

## 75. Sensing Downstream Uncertainty via Spectral-Adaptive Conformal Prediction

**arXiv ID:** 2612.07719 | [PDF](https://arxiv.org/pdf/2612.07719v1)

**作者:** Luis Marchante Arjona `[一作]` (German Aerospace Center), Peter Jung `[通讯]` (German Aerospace Center)

**关键词:** `Machine Learning` `Classification` `Domain Adaptation` `Convolutional Neural Network` `Transformer` `Auto Encoder` `Image` `Agriculture Related`

提出一种基于无标签分组得分的 Mondrian conformal 预测框架，可在遥感场景的协方差漂移下恢复分布无关的 1-α 覆盖保证。 创新点在于用自编码器重建误差与模型雅可比范数的乘积构造分组得分，并通过等距单调回归分区实现分组自适应的分布偏移吸收。 结合自编码器、梯度雅可比范数、等距单调回归和 Mondrian conformal 机制，无需训练密集、无标签、可在推理时直接使用。 在五个遥感数据集（MLRSNet、BigEarthNet v2、OSCD、EuroSAT MS、Pavia University）上评估，使用四种网络骨干（ResNet‑50、MobileNet‑V4‑S、DINOv3、SpectralGPT）。 与传统 Split CP 与加权 CP 对比，所提 Mondrian 变体在 5 种噪声类型和多种 SNR 级别下，覆盖率满足 0.95 目标的配置比例提升至 53%–89%，且在 8/10 组别实现 Pareto 最优的覆盖‑效率平衡。 局限在于需要足够的校准样本、在极端退化导致分组上限被占满时失效、推理时集合大小增大且对不同模型/数据集的鲁棒性仍有差异。

---

## 76. The Competitive Knapsack Game

**arXiv ID:** 2612.07629 | [PDF](https://arxiv.org/pdf/2612.07629v1)

**作者:** Ulrich Pferschy `[一作]` (University of Graz), Rosario Scatamacchia `[通讯]` (Politecnico di Torino)

**关键词:** `Computer Science and Game Theory` `Optimization` `Tabular`

本研究提出并分析了竞争性背包游戏（Competitive Knapsack Game），在该游戏中两名玩家在每轮提交一个物品，中心机制按效率（利润/重量）将更高效率的物品放入背包，研究了玩家的最佳回应策略、博弈结构以及复杂度； 创新点包括：①首次定义竞争性背包游戏并证明在已知列表策略下存在最佳回应且其为列表策略；②证明该游戏的 bilevel 版本为 Σ₂^p‑complete，PNE 可能不存在且 PoA、PoS 无界；③对任意列表最优回应是强 NP‑hard 并不可近似；④对选择贪婪（效率递减）列表的最佳回应可通过伪多项式 DP 或紧凑 ILP 求解；⑤提供实验验证，比较 DP、ILP-SG 与 ILP-GEN 的性能。 使用的技术主要有：组合优化与博弈论框架、复杂度与归约分析、整数线性规划（ILP）建模、动态规划（DP）求解、实验评测与性能分析。 实验数据采用 kplib 背包库中的无相关（uncorrelated）与强相关（strongly correlated）实例，规模从 50 项到 10,000 项，容量取总重量的一半或四分之一。 实验中将贪婪列表、基于背包最优解的列表和随机列表三种列表作为基准，比较了 DP、ILP‑SG（针对贪婪列表）与 ILP‑GEN（通用列表）的求解时间与成功率。DP 与 ILP‑SG 在贪婪列表上可在数秒内求解 10,000 项；ILP‑GEN 在 1,000 项时已出现求解困难。最佳回应收益相较于简单贪婪提交的收益最多提升约 5%（大多数情况提升 <1%）。 限制与不足：①对任意列表的最佳回应仍是强 NP‑hard 且不可近似；②实验仅覆盖单玩家对单列表的最佳回应，未探索无重复使用、多人游戏或非公开信息情形；③ILP‑GEN 规模受限，无法处理大规模实例；④对动态决策（在线）环境未作研究。

---

## 77. EpiSelect: Episodic Memory-Based Selection for Long Video Moment Localization

**arXiv ID:** 2612.07317 | [PDF](https://arxiv.org/pdf/2612.07317v1)

**作者:** Yisen Feng `[一作]` (Harbin Institute of Technology), Liqiang Nie `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Video` `Multimodality` `Benchmark`

提出EpiSelect框架，利用多回合记忆构建与大语言模型进行候选片段的细粒度推理与选择，提升长视频时序定位精度； 创新点在于（1）将候选片段分块并通过多回合生成“情节记忆”，在有限上下文内保留细节；（2）采用step‑wise policy optimization（自信度评分、step‑wise credit、group‑relative normalization）实现多步推理的稠密监督； 核心技术包括：多模态大语言模型（Qwen3‑VL‑Instruct‑8B）、基于分块的episodic memory构建、联合候选与记忆的Evidence Synthesis、GRPO强化学习与稠密奖励； 使用TACoS、Ego4D‑NLQ v1/v2三个长视频时序定位基准数据集； 与多种传统与MLLM方法（OSGNet、UniTime、TimeLens‑8B等）对比，EpiSelect在R1@0.3、R1@0.5、mIoU等指标上均超过基线，提升幅度约3-7%； 主要局限在于（1）需要额外候选生成器，导致推理时延增加；（2）对极长片段仍需分块，可能导致信息分散；（3）RL训练过程相对复杂，依赖丰富的奖励设计与超参调优。

---

## 78. Confidently Wrong: Auditing Plausibility Bias in GUI Grounding Verifiers

**arXiv ID:** 2612.07265 | [PDF](https://arxiv.org/pdf/2612.07265v1)

**作者:** Muhammad Rashid `[一作]` (Harbin Institute of Technology), Bin Kang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

本文审计了GUI grounding中使用的学习式verifier，发现其判断的是视觉可行性而非正确性，并提出了修正方案； 创新点在于设计了一种“可解释性bias”诊断探针，定位了verifier的视觉相似性偏差，并通过“可行性对抗式负样本生成”重新训练verifier，消除偏差并提升性能； 采用的技术包括：Qwen2-VL模型、温度缩放校准、冻结训练、跨模型误差采样、可信度门控修正策略以及针对可行性负样本的对抗生成； 使用的主要数据集为ScreenSpot-Pro（1,581 instruction–screenshot 对），并在ScreenSpot-v2 上进行跨域验证； 与现有verifier、Self-consistency、Cross-grounder agreement 等信号进行比较，修正后的verifier在AUROC上从0.870提升至0.904，错误拒绝率提升至86%，并通过门控修正提升准确率约1.83个百分点； 局限性包括：仍未找到可靠的自适应信号来检测高置信度错误，修正增益有限且存在10.6点的理想上限，且验证仅基于单一基准和五个grounder，结果可能受限于数据和模型范围。

---

## 79. Fast and Slow Thinking in AI

**arXiv ID:** 2612.06928 | [PDF](https://arxiv.org/pdf/2612.06928v1)

**作者:** GuangYang Wu `[一作]` `[通讯]` (Independent Researcher), GuangYang Wu (Independent Researcher)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Multimodality` `Benchmark`

本文通过对19种参数匹配的稀疏专家（MoE）架构进行50次全量训练，系统评估了快速–慢速思维机制在语言模型中的有效性。 创新点在于提出了 Fast‑Slow Loop‑MoE，将零计算跳过槽（fast System‑1）与全块循环（slow System‑2）结合，并发现了 20M→30M 规模错误正例交叉点，首次给出严格 FLOPs 计数与多种子可比基准。 采用了参数共享的稀疏专家、零计算跳过专家、全块迭代循环、动态宽度、可学习深度、全程 CUDA‑event 计时等技术，构建统一的 PyTorch 基准框架。 使用了约120M 词条的双语高方差语料库（中国网络文本、英文网络文本、数学题、双语快速‑慢速推理文本），并统一采用 16K 字节级 BPE 分词器。 在 12 组模型 × 3 种子、等参数、等 FLOPs（12.97 PF）条件下进行验证，Fast‑Slow Loop‑MoE 在验证损失（2.9916）、慢速多步推理准确率（79.6%）和峰值 VRAM（6,401 MB）上均超越所有竞争者。 局限性主要在于仅测试约 41 M 参数、6 层模型，缺乏对更深层级（24–64 层）或更大规模（>1 B 参数）的验证；学习率与收敛动力学未完全分离，需要进一步规模化与调参研究。

---

## 80. Robust Post-Quantum Watermarking for Diffusion Models Using Tree-Ring Latent Embedding

**arXiv ID:** 2612.06380 | [PDF](https://arxiv.org/pdf/2612.06380v1)

**作者:** Khushi Dixit `[一作]`, Priyanka Singh `[通讯]`

**关键词:** `Cryptography and Security` `Generation` `Safty and Privacy` `Diffusion model` `Image`

设计并实现了后量子安全的在扩散模型生成过程中嵌入水印框架，利用差分树环策略将加密的频域水印直接注入潜空间，随后通过逆向潜空间恢复与自归一化提取实现无缝、不可见的所有权认证。 创新点包括：① 在图像生成而非后处理阶段嵌入水印；② 结合DCT频域编码、Reed–Solomon纠错、ML‑KEM 768后量子加密，实现多层安全与鲁棒；③ 差分树环自归一化设计，提升对压缩、噪声、几何变形等攻击的抵抗力；④ 完整的提取与验证流程，仅凭密钥即可实现全盲识别。 使用技术：二维离散余弦变换 (DCT)、Reed–Solomon 纠错编码、ML‑KEM 768 后量子密钥封装与SHAKE‑256流加密、差分树环频域嵌入、DDIM 逆向潜空间恢复、SHA‑256 伪随机生成、FFT/离散傅里叶变换。 数据集：DiffusionDB（约1400万张由 Stable Diffusion 根据真实用户提示生成的图像），用于训练与评估水印在多样化艺术风格与生成设置下的表现。 评价方法：对比原图与水印图的 PSNR、SSIM，计算攻击后 BER 与 ECC 验证成功率 (EVR)。实验表明 PSNR 可达 41.67 dB、SSIM 0.97，攻击后 EVR 接近 1.0，BER 极低，验证了视觉不可察觉、鲁棒性强且认证可靠。 局限性：① 需要完整的生成提示与逆向模型参数才能进行可靠提取；② 对极端几何失真或重建攻击仍可能导致提取失败；③ 需要安全存储密钥包与生成信息，对实际部署提出额外的密钥管理要求。

---

## 81. Exit Signs: a Deep Dive into the Backhaul Infrastructure of User-Installed Residential Proxies

**arXiv ID:** 2612.07426 | [PDF](https://arxiv.org/pdf/2612.07426v1)

**作者:** Etienne Khan `[一作]` (University of Twente), Roland van Rijswijk-Deij `[通讯]` (University of Twente)

**关键词:** `Networking and Internet Architecture`

本文逆向工程17家住宅代理（RESIP）提供商的客户端，识别其后端回传（backhaul）架构，并构建了一个可滚动的IP列表，用于在网络流量中检测退出节点。 创新点在于首次系统化揭示RESIP后端回传机制，并利用后端IP而非出口IP实现更高覆盖率的退出检测。 采用静态与动态逆向分析、分布式测量节点、TLS/HTTP协议重现、DNS解析与证书挖掘等技术。 数据集包括19款客户端二进制、8个月的后端IP收集、180个教育机构的采样流量、以及IPGeolocation.io、IPinfo.io、Nokia Deepfield等商业数据库。 将后端IP检测与三大商业数据库对比，覆盖率分别为91%、86%和59%，显著高于IPGeolocation.io（14.7%）和IPinfo.io（21.0%），说明方法有效。 局限在于仅覆盖用户安装的客户端，无法检测恶意或 SDK 嵌入的退出，且采样率低可能漏检低流量节点，且仅基于IP可能忽略被隐藏的后端。

---

## 82. Jinx: Explainable Duplicate Warnings for Pull Requests from Coding Agents

**arXiv ID:** 2612.07624 | [PDF](https://arxiv.org/pdf/2612.07624v1)

**作者:** Harshul Jain `[一作]` (Independent Researcher), Parv Khatri `[通讯]` (Independent Researcher)

**关键词:** `Software Engineering` `Classification` `Anomaly Detection` `Explainability and Interpretability` `Large Language Model` `Text`

开发了一款用于检测开源项目中重复 PR 的工具 Jinx，能够在 PR 被提交前或提交后自动识别并标注可能的重复请求。 主要创新点包括：①利用机器学习自动学习并去除 AI 编码器在 PR 描述中重复出现的模板；②将文本相似度、代码重叠、链接与上下文信息融合进一个逻辑回归模型；③在警告中仅展示提升分数的关键信号，提供可读性强的理由；④在 CI 预算内支持数千条开放 PR 的完整队列检索。 技术细节：TF‑IDF 余弦相似度、可选 MiniLM 句子嵌入、代码差异的 Jaccard 与包含度、链接和上下文特征；特征权重在离线训练后打包进工具；前端通过 GitHub Action 或 CLI 调用，无需外部 API 或运行 PR 代码。 数据集：AIDev 代理 PR 对，包含标注的重复与非重复；大规模仓库（Python、TypeScript、Rust）中维护者手动标注的重复 PR 及 25 条负样本；此外使用公开 GitHub PR 元数据与 diff 进行评估。 与现有系统（INTRUDE、contrib‑guard、Simili‑bot、PRSense、link 规则）进行 Recall@1、Recall@5 与误报率比较；Jinx 在 AIDev 对中 Recall@1 ≈0.93、误报率 ≈1.8%；在大仓库基准中 Recall@1 ≈0.55，比 link 规则高 0.02–0.05；误报率低于大多数同类工具。 局限性：未进行真实用户研究；对无共享代码或无链接的重复 PR 识别率有限；同作者的跟进 PR 可能产生误报；阈值为全局设定，未针对仓库自适应；解释仅展示提升信号，未显示负面证据；需进一步完善对堆叠 PR 的检测与阈值调优。

---

## 83. JoyTwin: Acting While Thinking in Real-Time 3D Games

**arXiv ID:** 2612.07498 | [PDF](https://arxiv.org/pdf/2612.07498v1)

**作者:** Xunlan Zhou `[一作]` (Microsoft Research), Li Zhao `[通讯]` (Microsoft Research)

**关键词:** `Artificial Intelligence` `Agentic AI` `Transformer` `Large Language Model` `Video` `Multimodality` `Time Series`

提出了异步双系统架构JoyTwin，让高层推理和低层实时控制分离，实现3D游戏中的连续实时交互。 通过系统级异步协作、事件守护和自然语言意图通信，将推理延迟降至约0.2 Hz、实时控制维持2.6 Hz，从而克服单循环模型在实时游戏中的迟滞问题。 使用前沿多模态LLM（如OpenAI GPT‑4）做推理，使用TypeSafe AI低延迟多模态决策API做快速控制，并通过输入仲裁器实现版本锁和状态确认。 在JoyBean Bench上评估，包含20个基于浏览器的3D小游戏，涵盖单机得分与双人对战两类任务。 与单循环代理VISTA在相同环境、相同推理模型下对比，使用H2H积分、累计分数等指标；JoyTwin在28场对决中获得75%积分、累计分数提升1.43×，单机任务提升49%，推理成本下降32.7%。 动作空间离散化限制了精细控制，系统间协调仍不完全，对视觉历史依赖有限，缺乏动态频率自适应等改进空间。

---

## 84. SWO: Structured Workflow Optimization for Self-Improving AI Agents

**arXiv ID:** 2612.06334 | [PDF](https://arxiv.org/pdf/2612.06334v1)

**作者:** Yun-Yun Tsai `[一作]` (Columbia University), Junfeng Yang `[通讯]` (Columbia University)

**通讯引用:** 11388 | [OpenAlex ID](https://openalex.org/A5101783316)

**关键词:** `Artificial Intelligence` `Optimization` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

提出了 Structured Workflow Optimization (SWO) 框架，用于自动化改进 LLM 代理工作流并提升其任务成功率。 创新点在于将失败诊断、可编辑表面搜索与跨迭代优化记忆三大结构化信息集成，解决了传统自优化中失败归因不准确、搜索空间过大、以及重复/回退编辑的问题。 采用了基于三维分类的结构化失败诊断、四层可编辑表面（scaffold、prompt、tool、code）搜索与修复、以及元优化器与跨迭代优化历史的组合技术。 实验数据集包括 τ‑bench benchmark family（Airline、Retail、Telecom、Banking‑Knowledge）和 VitaBench（Delivery、Instore、OTA）等。 与不使用 SWO 的 native self‑optimization 基线比较，SWO 在 Pass^1 上提升 4–21 点，Pass^3 同步提升，迭代次数减少且 token 使用下降 17.4%–27.3%。 局限性在于仍高度依赖评估套件的完整性与偏差，未覆盖的失败可能导致回归或错误迁移，高影响改动仍需人工审查，且在极端情形下可能无法完全避免性能波动。

---

## 85. The Model Draws, the Tools Decide: A Fully Open-Source, AI-Driven Extension of the 130nm IHP SG13G2 PDK

**arXiv ID:** 2612.07261 | [PDF](https://arxiv.org/pdf/2612.07261v1)

**作者:** Filippo Quadri `[一作]` (École Polytechnique Fédérale de Lausanne), David Atienza `[通讯]` (École Polytechnique Fédérale de Lausanne)

**关键词:** `Hardware Architecture` `Generation` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

实现了一个完全开源的 RTL‑to‑GDS 流程 AION，利用 LLM 生成标准单元布局，并将这些单元集成到 IHP SG13G2 PDK 中完成芯片设计并最终在 Tiny Tapeout 上验证。 通过将 LLM 仅用于布局生成，并通过 DRC/LVS/可路由性等工具严格验证，提出“模型绘图、工具决定”的原则，实现了从设计到芯片硅的全流程自动化，并在开源 PDK 环境下实现了设计特定单元库扩展。 使用 Claude Opus 5.5 语言模型生成 Python 代码，基于 KLayout Python API 的布局原语；整合 Yosys/ABC 合成、kepler-formal 形式化验证、LibreLane/OpenROAD 的实现与 Signoff 工具，以及 LLM 代理循环与 DRC/LVS/可路由性验证。 以三种目标设计为验证集：双精度 Posit ALU（Tiny Tapeout 版）、32 位 RISC‑V 核 CVE2 以及 SHA‑256 核；每个设计采用其对应的 RTL 代码，并利用 IHP SG13G2 PDK。 与仅使用 PDK 单元的基线在同一 die 上对比，使用标准单元面积、wirelength、核心利用率、时序、功耗等指标；Posit ALU 通过 AION 实现标准单元面积下降 8.37%，wirelength 11.50%；RISC‑V 下降 4.64%，SHA‑256 下降 4.68%，wirelength 分别 5.25% 与 9.93%；且所有结果均通过 DRC/LVS/签字检测。 目前仅在 130 nm IHP SG13G2 PDK 上验证，依赖大型模型（Claude Opus 5.5）；开源模型在本实验中无法产生合格布局；对更大规模设计、其他工艺节点或商业 EDA 工具的移植尚待研究。

---

## 86. Enhancing Reasoning Reliability in LLMs with Tandem Training: Chess as a Model System

**arXiv ID:** 2612.06546 | [PDF](https://arxiv.org/pdf/2612.06546v1)

**作者:** Zhixiao Fu `[一作]` (University of Toronto), Ashton Anderson `[通讯]` (University of Toronto)

**通讯引用:** 6240 | [OpenAlex ID](https://openalex.org/A5048789742)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Chain-of-Thought` `Text` `Sequential`

研究了在国际象棋任务中，通过在强化学习后使用tandem RLVR（强模型与冻结的弱模型共同生成回合）来提升模型的推理可靠性。 创新点在于将强模型与其冻结的弱模型共同生成推理轨迹，并通过终端成功率、终端后续幻觉率、命令式置信度以及与弱模型的兼容性等可验证指标，系统评估并提升推理可信度。 使用了GRPO（Group Relative Policy Optimization）作为优化器、C1-SFT预训练模型、标准代数符号（SAN）正则化以及负对数似然（NLL）评估等技术。 实验数据集包括Lichess OneMove谜题集，以及C1模型的专家级推理轨迹，用于训练与评估。 与标准RLVR基线比较，tandem RLVR在保持或提升最终走子准确率的同时，使推理事实性提升7.25个百分点、终端后续幻觉率降低19.3%，NLL降低约40%，共同生成准确率提升2.72个百分点，整体任务准确率提升4.53个百分点。 局限在于仅针对单步推理、单一弱模型（C1-SFT）进行验证，缺乏多步推理、不同弱伙伴或人工评估的验证，且未探讨跨任务或更广泛领域的可迁移性。

---

## 87. Rethinking Drone-View Geo-Localization under Long-Term Temporal Drift

**arXiv ID:** 2612.07281 | [PDF](https://arxiv.org/pdf/2612.07281v1)

**作者:** Tao Liu `[一作]` (Nanjing University of Science and Technology), Xiaoqi Zhao `[通讯]` (Nanyang Technological University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Domain Adaptation` `Knowledge Distillation` `Transformer` `Contrastive Learning` `Image` `Time Series`

提出了多时相的无人机视角与卫星视角跨视角定位方法，并构建了覆盖1995–2025年的多时相基准 LT‑1652。 创新点在于：①将跨视角检索转化为长期时序任务；②设计异向几何知识蒸馏框架 AGKD，利用离线几何对应信息对 Drone→Satellite（D2S）排序进行加权，并辅以 Identity‑based S2D 监督，实现单图检索下的长期时相鲁棒性；③在同一模型中融合几何与身份监督，提升跨域泛化。 核心技术包括：DINOv3 视觉变压器骨干；多时相 InfoNCE 训练；离线几何对应提取（GIM‑LoFTR + MAGSAC）；基于几何可靠度的软标签生成；异向 KL 蒸馏；单图余弦相似度检索。 使用数据集：LT‑1652（1,649 位置 × 10–58 张历史卫星图），以及标准的 University‑1652 作为对照；在跨域实验中评估 SUES200、DenseUAV、IRVL‑328。 与多种基线（Triplet_Loss、FSRA、RK‑Net、Sample4Geo、SafeNet、MCCG、MFRGN、WeatherPrompt 等）对比，AGKD 在 LT‑1652 上取得 D2S Recall@1 93.38% / mAP 72.34%，S2D Recall@1 82.00% / mAP 72.59%，比最强基线提升约 7–10% Recall@1 与 8–10% mAP；在跨域任务上平均提升 5.4% 召回率。 局限性：①需要先离线预先计算几何对应，增加前期成本；②模型仍基于单张查询图，未充分利用多帧时序信息；③在极端结构变化或高度相似位置时仍可能出现误检；④对极端长时序（>30 年）或缺失历史图像的场景适应性尚待进一步验证。

---

## 88. Towards Scalable XR Haptics: Measuring, Generating, and Rendering Rich Physical Properties Across Diverse Objects

**arXiv ID:** 2612.07380 | [PDF](https://arxiv.org/pdf/2612.07380v1)

**作者:** Arata Jingu `[一作]` `[通讯]` (Saarland University), Arata Jingu (Saarland University)

**关键词:** `Human-Computer Interaction` `Generation` `Diffusion model` `Mesh` `Point Cloud`

未提供论文内容，无法进行总结 未提供论文内容，无法说明创新点 未提供论文内容，无法说明使用的技术 未提供论文内容，无法说明使用的数据集 未提供论文内容，无法说明比较方法与性能 未提供论文内容，无法说明限制

---

## 89. Watching the Forward Pass: Planted Sparse Payloads under Weight Audits, Excision and a Runtime Activation Monitor in Small Language Models

**arXiv ID:** 2612.07314 | [PDF](https://arxiv.org/pdf/2612.07314v1)

**作者:** John J. O'Hare `[一作]` `[通讯]` (DreamLab AI Consulting Ltd), John J. O'Hare (DreamLab AI Consulting Ltd)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文在三款小型语言模型（M1、M2、P2M1）中植入了仅影响十个前馈神经元的无害触发-标记后门，并对三种防御（静态文件审计、神经元剔除、运行时监测）进行统一评估。 创新点在于首次将三种防御在同一批次植入后门样本上并行测评，展示静态审计与运行时监测信息互补、剔除难以覆盖关键神经元且易导致模型崩溃的发现。 技术主要包括：梯度下降植入带KL惩罚的三词触发-四词标记后门、基于神经元权重统计的静态检测器（D1-D4）、剔除策略（单神经元、随机、联合）、以及基于每个神经元激活上界的运行时激活包络监测。 使用的训练与评估数据来自WikiText‑103的训练集（400篇训练、100篇验证、30篇新鲜开发），触发和标记词表从小写单词组成，且采用了三种不同的神经元放置策略（uniform、low‑impact、last‑block）。 比较方法：按事先注册的阈值对检测器进行精度评估；剔除通过中和率与干扰成本衡量；运行时监测按预触发召回、事件召回以及误报率（对照未改模型和匹配随机编辑）评估。结果显示：静态检测器在大多数细胞中仅识别不到一半后门神经元；剔除几乎不消除后门且会破坏模型；运行时监测在1/1000误报率下，在大多数细胞中实现≈80%前置召回，误报率约10%，但无法保证触发特异性。 局限性包括：实验为探索性且未使用保留分区；未测试触发特异性；后门仅限于十个神经元的加法式加扰，未涵盖更大模型或其他后门形式；误报率低阈值难以确定；剔除仅在训练验证上下文评估；未考虑基于文件版本控制的回滚方案。

---

## 90. Equal Predictive Information, Unequal Context Utilization: Evidence Structure in Long-Context Language Models

**arXiv ID:** 2612.07339 | [PDF](https://arxiv.org/pdf/2612.07339v1)

**作者:** Shu Zhou `[一作]` (Nanjing University), Hao Wang `[通讯]` (Nanjing University)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Representation Learning` `Transformer` `Large Language Model` `Text`

本文构建了Contextual Information Frontier框架，将上下文预测信息(CPI)与模型利用差距分离，并通过控制证据结构评估长上下文语言模型的真实效能。 创新点包括：①提出CPI与利用差距的理论分解与零增益界面；②构建基于证据结构的利用差距预测模型；③证明隐藏状态熵在行为上不可识别。 采用条件互信息、Bayes风险分解、可逆重参数化实验、混合效应模型及光滑三次样条与XGBoost预测器等技术。 使用合成秘密共享任务、自然承载SQuAD文本、RULER、LongBench等内部与外部多文档QA数据集进行评估。 与仅长度、任务描述或传统尺度对比，利用结构预测将RMSE从约0.25降低至0.09，R²提升至0.79，表明显著性能提升。 局限在于仅能针对可观测的CPI与证据结构进行评估，外部任务缺乏这些指标时只能给出方向性结论；模型规模虽能削弱但未能完全消除对证据顺序与噪声的敏感性。

---

## 91. Which Errors Change the Stop? Exact Stopping Diagnostics for Vision-and-Language Navigation

**arXiv ID:** 2612.07064 | [PDF](https://arxiv.org/pdf/2612.07064v1)

**作者:** Shilin Zhang `[一作]` `[通讯]` (North China University of Technology), Shilin Zhang (North China University of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Pose Estimation` `Transformer` `Vision Language Model` `Simultaneous Localization and Mapping` `Image` `Text` `Point Cloud`

对视觉‑语言导航中的停止决策进行细粒度审计，分析不同误差（目标、位姿、尺度）对停止的影响； 提出了按 episode 的停止正确性身份（SR/SPL 识别式）、首次触发分类、边界区间保证与可行尺度集 C(τ) 的理论框架，揭示阈值停止的不可泛化性； 使用了离线 argmin 与因果阈值规则、ICP/ORB‑PnP 视觉定位、CLIP 与 MiniLM 文本编码、梯度与线性评分器、轨迹重放日志以及排名‑距离相干性分析； 主要使用 Room‑to‑Room（R2R）val‑unseen、Room‑Across‑Room（RxR）val‑unseen、HSSD、iGibson 以及 Habitat/ PyBullet 渲染器生成的轨迹； 与官方 SR/SPL、阈值尺度扫描、原始演示停止、离线 argmin、以及自研学习策略进行对比；结果显示：尺度低估导致停止成功从 129/154 降至 20/154，阈值规则无法在大多数 episode 上恢复成功，学习策略 SR 仅 5‑24%； 局限在于：只评估固定轨迹、部分实验缺少语言输入、重放对齐可能泄露未来信息、候选目标池有限、学习策略非公开、未验证在线部署可行性。

---

## 92. DecisionDiff: Versioned Change Control for AI-Influenced Conference Decisions

**arXiv ID:** 2612.06879 | [PDF](https://arxiv.org/pdf/2612.06879v1)

**作者:** Md Manjurul Ahsan `[一作]` (University of Oklahoma), Shivakumar Raman `[通讯]` (University of Oklahoma)

**关键词:** `Computers and Society` `Large Language Model` `Agentic AI` `Text`

提出一种面向会议的 AI 使用记录协议 DecisionDiff，用于在论文评审工作流中记录 AI 介入的决策、政策、工具配置、人工决策等元数据，并实现了一个 Python 原型。 创新点在于：① 将会议政策与 AI 使用合并成可移植的政策配置文件；② 定义四种 diff 语义（政策、模型、证据、决策）与显式人工解决状态；③ 通过不可变提案和可审计日志实现对 AI 影响的可追溯与可回溯；④ 兼容现有 Provenance 与 LLM 审计轨迹基础设施。 使用了：Python 状态机、JSONL 事件流、依赖跟踪、SHA‑256 链式哈希、内容存储、版本化决策对象、权限与角色校验、事件流水线和回放逻辑。 使用了人工构造的合成评审轨迹和虚构会议政策配置，未使用真实会议数据集；所有测试基于 32 条确定性符合性检查。 通过在合成轨迹上执行 32 条确定性 conformance checks 进行验证，全部通过；未在真实数据上做性能或准确性评估，因而无法给出实测指标。 局限性包括：① 仅在合成环境验证，缺乏真实评审工作流评估；② 只能记录已被记录的 AI 使用，无法检测未 instrument 的 AI 活动；③ 对已删除或被保留的输入无法恢复；④ 依赖可信身份、身份验证、加密等基础设施未实现；⑤ 不能直接提升评审质量或检测违规，需配合其他违规检测手段。

---

## 93. Visual Autoregressive Modeling Through Online Multi-Scale Preference Optimization for Low-Level Image Perception

**arXiv ID:** 2612.06785 | [PDF](https://arxiv.org/pdf/2612.06785v1)

**作者:** Ziqi Zhou `[一作]` (Rochester Institute of Technology), Zhiqiang Tao `[通讯]` (Rochester Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Transformer` `Contrastive Learning` `Auto Encoder` `Image`

提出了Perception‑VAR，一种统一的视觉自回归模型，用于深度估计、表面法向预测和Canny边缘检测。 创新点在于将多尺度DINOv2语义条件注入VAR，并开发在线多尺度DPO，利用区域全局奖励实现从全局到细节的结构一致性学习。 使用技术包括视觉自回归(VAR)框架、DINOv2特征提取、VQGAN多尺度token化、在线多尺度DPO以及任务特定的评价指标。 在ImageNet上训练，并在ScanNet、NYUv2、DIODE、IBIMS等真实世界数据集上评估。 与ControlVAR和LVM对比，Perception‑VAR在深度、法向和边缘任务上分别提升δ1、Mean角误差、F1等指标，并且推理速度提升约35%。 限制在于仍沿用原始VAR解码器和固定十尺度生成计划，难以灵活适配不同任务的结构需求。

---

## 94. RealCASSI: Bridging the Simulation-to-Real Gap in Spectral Snapshot Compressive Imaging with Physics-Guided One-Step Diffusion

**arXiv ID:** 2612.06717 | [PDF](https://arxiv.org/pdf/2612.06717v1)

**作者:** Yihong Leng `[一作]` (Xidian University), Peng-Tao Jiang `[通讯]` (vivo BlueImage Lab)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Super Resolution` `Diffusion model` `Contrastive Learning` `Image` `Benchmark` `Physics Related`

提出一种基于物理引导的生成式展开框架 RealCASSI，用于高保真重建 CASSI 的超光谱图像。 创新点包括：①构建逼真的真实世界退化管线，①.1 兼顾压缩、光学模糊、掩模缺陷、色散和噪声；②将预训练的 Stable Diffusion 一步式细调作为物理结构先验，并与测量先验通过 Physics‑Guided Structural Fusion (PGSF) 交互融合；③引入 Unfolding‑guided Perceptual Optimization (UPO) 在展开阶段逐步提升感知质量；④发布 RealCASSI‑Benchmark 提供统一评估基准。 使用技术包括：深度展开网络、LoRA 一步式 fine‑tune、Stable Diffusion 生成模型、HSI2sRGB / sRGB2HSI 物理映射、光学模型（PSF、掩模失真、色散）、跨模态注意力 PGSF、对比学习式 UPO。 使用的数据集：CAVE、KAIST 超光谱图像；基于上述数据构建 RealCASSI‑Benchmark；以及五个真实 CASSI 现场测量样本（含光谱仪点谱）。 与 TSANet、CST、DAUHST、PADUT、RDLUF、DPU、SSR、LADE‑DUN、PSRSCI 等现有方法在 RealCASSI‑Benchmark 以及真实场景下进行对比；RealCASSI 在 PSNR/SSIM/SAM 上均居首，平均 PSNR 提升约 0.6 dB，SAM 降低至 27.9°；推理时间 1.07 s，参数 3.72 M，显著优于多步扩散方法。 局限性：仍依赖大量预训练模型和细调参数，整体参数量相对较大；对不同光学系统的适配需要手工调节退化模型；对极端噪声或非线性传感器失真仍有提升空间。

---

## 95. MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale

**arXiv ID:** 2612.07395 | [PDF](https://arxiv.org/pdf/2612.07395v1)

**作者:** Xunhao Lai `[一作]`, Pengyu Zhao `[通讯]`

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了 MSA2，一种针对现代 GPU 进行硬件对齐的稀疏注意力架构，结合共享 KV 的 MQA 主支、指数自由的多头索引器、Softmax Pool 索引键压缩以及 2 层 lookahead 机制，并配套开发了高效的 GPU kernel 与 MagiSparse 上下文并行训练框架，实现了长上下文下的显著加速与 KV 缓存减小。 创新点包括：
1) 在主支使用共享 KV 的 MQA 与宽 256 维头，显著提升算子算术密度并支持 16‑token 块；
2) 在索引支构造无指数的 Max‑Max 评分与多头 KL 对齐，消除 SFU 低精度瓶颈；
3) 引入 Softmax Pool 进行索引键的 4 倍压缩，保持块选择质量；
4) 2 层 lookahead 将索引与 KV 加载移出关键路径，实现完整 KV 缓存离线；
5) 结合自定义 sparse attention、Top‑k 与 KL kernel 与 MagiSparse 上下文并行，完成端到端加速。 使用技术包括：
- Block‑sparse 注意力与 GQA/ MQA 架构；
- RoPE 与旋转自由值实现数值稳定；
- Softmax Pool 索引键压缩与窗口级 KL 训练；
- 2‑层 lookahead 预取与索引计算重叠；
- FP8/BF16 低精度张量、MMA 外循环与共享 KV 梯度合并；
- Top‑k 选择的 16‑bit 代码压缩与阈值过滤；
- MagiSparse 上下文并行、层级通信与冗余消除；
- 专用 GPU kernel（前向/后向、Top‑k、KL）实现高吞吐。 训练与评测数据集：
- 规模为 2.74T 参数的 MiniMax‑M4（MoE）作为基准模型；
- 长上下文基准：RULER‑32K、256K、512K、LongBio‑512K、MRCR‑512K；
- 常规语言理解与推理：MMLU、BBH、GSM8K、BigCodeBench；
- 预填充/解码吞吐量基准：对比 QSA、GLM‑DSA、DeepSeek‑V4‑Pro CSA、MSA。 与前代 MSA、QSA、GLM‑DSA 等实现对比，MSA2 在 BF16 前向/后向实现 3.98×/1.54× 的 TFLOP/s 加速，FP8 预填/解码实现 4.48×/8.00×；在 1M 令牌上下文中 KV 通信量降低 68.7%（mask clipping）+ 77.2%（节点级聚合）+ 23.7%（三阶段交换）；同时保持或提升所有长上下文、推理与通用基准的性能。 局限性：
- 固定窗口的 Softmax Pool 对单词级检索位置敏感，可能在细粒度检索任务中产生误差；
- 2 层 lookahead 依赖预 MoE 状态，若模型结构改变需重新调优；
- 仍需专门的上下文并行与层级通信实现，部署复杂；
- 对极端大模型（>10T）或不同 GPU 架构的迁移性尚未充分验证；
- 当前压缩与 KV offload 方案主要针对 FP8/BF16，混合精度下的稳定性与效率待进一步研究。

---

## 96. Asynchronous Agentic Poisoning

**arXiv ID:** 2612.06851 | [PDF](https://arxiv.org/pdf/2612.06851v1)

**作者:** Guangnian Wan `[一作]` (National University of Singapore), Xinchao Wang `[通讯]` (National University of Singapore)

**关键词:** `Machine Learning` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Supervised Fine-Tuning` `Text` `Sequential`

本文研究了在LLM代理的记忆演化过程中，如何通过异步代理中毒实现延迟攻击。 首次提出将记忆演化视为攻击通道，并设计两阶段微调方法植入隐形标记，实现无后期攻击的自触发攻击。 采用零宽Unicode字符标记、两阶段监督微调（静默标记生成与触发条件学习）以及ExpeL等记忆演化框架。 使用HotpotQA进行记忆演化任务，并用AdvBench-50评估安全性。 与未微调模型对比，攻击前安全分数保持1.0，攻击后高危率提升至约94‑96%，但HotPotQA准确率基本不下降。 攻击依赖特定标记类型，若使用Unicode过滤或交叉模型演化可被阻止；同时对大模型的适用性与泛化仍待验证。

---

## 97. Why Personalized LLM Agents Fail at Implicit Preference Updates

**arXiv ID:** 2612.06323 | [PDF](https://arxiv.org/pdf/2612.06323v1)

**作者:** Zarreen Reza `[一作]` `[通讯]`, Zarreen Reza

**关键词:** `Artificial Intelligence` `Recommendation System` `Explainability and Interpretability` `Benchmark` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

本文设计了一套诊断框架，专门评估语言模型在通过生活事件隐式推断用户偏好变化时的能力。 创新点在于：①将隐式事件推理与记忆检索严格分离；②揭示模型在显式更新时几乎完美，却在隐式事件推理上性能低于随机；③发现评估框架的呈现方式（exam、first‑person、natural chat）会显著影响模型的两类错误——过度遵循初始偏好与忽略显式指令之间的权衡。 技术主要是：基于多轮对话的人工构造数据、三种对话呈现格式、对Qwen3.5（0.8B‑32B）和Gemma‑3（1B‑27B）等开源指令微调模型的评价；使用强制选择与自由文本两种读取方式；对模型输出进行盲判定、推理轨迹评估。 数据集：27,720条人工构造的对话样本，覆盖12种偏好属性、77个生活事件，包含五个事件条件（T0‑T4）和三种框架；人类标注器对60条样本做可解释性检验，验证数据可解。 比较方法：在不同模型、不同对话长度、事件位置、首轮措辞、事件措辞、呈现框架下测算T0、T1、T2、T3、T4的准确率。结果显示：T0、T1几乎100%；T2低至2.2%–13.3%，远低于随机50%；T3在删除初始偏好的选项时显著提升；自然聊天框架下T2可达40%，但伴随T1的“镜像脆弱性”上升。模型规模增大并未收窄隐式推理缺口。 限制：仅评估了两类开源模型，未包含专有系统；数据为人工合成的简短对话，可能缺少真实对话的多样性；评价以两选项强制选择为主，无法完全映射开放式建议场景；评估框架的自然聊天版需依赖自动判别，存在误判风险；人类验证仅用单位评标，缺乏多评标一致性；对关键事件的解释存在争议，导致人类上限估计不确定。

---

## 98. Almost Tight Bound for Weighted $k$-Set Packing

**arXiv ID:** 2612.06893 | [PDF](https://arxiv.org/pdf/2612.06893v1)

**作者:** Mengyuan Hu `[一作]` (Hangzhou Dianzi University), Yong Chen `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization`

本文提出一种确定性近似算法，能够在输入中k任意的权重k-集合打包问题中获得接近(1/4)k+L的逼近比，其中L仅取决于预设误差ε；在无诱导星的图上求最大权重独立集同样适用。 创新点在于：①使用局部配置线性规划（configuration LP）而非传统的全局LP或局部搜索，从而使枚举次数与k无关；②引入权重区块与层划分，配合偏移量α和负梯度收缩，精细控制潜在函数；③证明1/4系数在确定性多项式时间内是最优的，并给出多重下界。 主要技术包括：局部配置LP求解、确定性取样与阈值剪枝、潜在函数（F）与偏导数分析、权重区块的加权滑动与层跳转、以及整数/有理数LP求解的精确位长控制。 论文为理论算法，不依赖具体数据集；所有证明均在抽象图/集合实例上进行。 相较于以往的k-1+ε、0.646k或k/2+1/6等近似比，本文实现了领先系数1/4的逼近，比已知下界（≈1/12或1/8）更紧；实验与理论分析均表明该算法在多项式时间内可达到此逼近比。 局限性包括：①算法的常数L随ε取值增大而显著增加，导致实际运行规模受限；②虽然指数与k无关，但仍是n^O_ε(1)级，常数可能较大；③对权重的精确实数操作要求高精度计算，实务中需注意数值稳定性。

---

## 99. Sight-RLT: Control-Oriented RL Tokens from Vision-Language-Action Models

**arXiv ID:** 2612.07033 | [PDF](https://arxiv.org/pdf/2612.07033v1)

**作者:** Zixuan Huang `[一作]` (City University of Hong Kong), Chang Xu `[通讯]` (University of Sydney)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Image` `Video` `Multimodality`

提出 Sight-RLT 框架，通过隐藏池化提取全局通道均值并结合 Action‑Q 学习局部注意力，随后在上下文条件的晚期融合下实现轻量级在线强化学习。 创新点在于利用冻结 VLA 特征的隐藏池化直接获得有效控制读数，补充 Action‑Q 的局部聚焦，并通过预对齐的上下文条件晚期融合显著提升控制性能。 采用隐藏池化、Action‑Q（学习式查询聚合）、上下文条件的晚期融合，结合 TD3 在线 RL，并在冻结的 π_0.5 VLA 基础上实现。 使用 ManiSkill‑Fine 四任务模拟套件（PEG、KIT、LIFT、CHARGER）、ManiSkill 的五任务以及真实机器人实验（Block、Charger、Cable）作为评测数据集。 与基线 VLA、PD、PLD、RLT 等方法对比，在 ManiSkill‑Fine 上已知初始时相对提升 22.3%，未知初始时 26.7%；在真实任务上平均成功率从 53.3% 提升至 67.8%。 局限在于仍需大量交互数据以进一步提升在更复杂任务的表现，对极端稀疏奖励情境的探索仍有限，且主要依赖冻结 VLA 的特征，难以自适应更大范围的视觉域。

---

## 100. AGI-Coop: A Real-World Air-Ground-Infrastructure Cooperative Perception Dataset

**arXiv ID:** 2612.06581 | [PDF](https://arxiv.org/pdf/2612.06581v1)

**作者:** Tianheng Zhu `[一作]` (Purdue University), Yiheng Feng `[通讯]` (Purdue University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Object Tracking` `Transformer` `Simultaneous Localization and Mapping` `Image` `Video` `Point Cloud` `Multimodality` `Benchmark`

本文创建了AGI-Coop数据集，集成两辆装备LiDAR/相机的车辆、一个路侧感知单元和两架无人机（悬停和跟随模式），同步采集视觉、激光雷达、雷达等多模态数据并对齐至共享坐标系，提供多agent协同感知基准。 创新点在于：1）首次在真实世界中发布包含空地基础设施的多agent协同感知数据；2）将无人机悬停与跟随两种作业模式与地面车辆、路侧设施统一采集；3）使用摄影测量与ICP对齐方法实现跨平台精确对齐；4）提供多种融合策略（早期、后期、中间）的评估，展示无人机观测对遮挡补偿与感知精度提升的效果。 技术方法包括摄影测量点云构建与正射影像生成、ICP注册、Geo‑Trax+BoT‑SORT无人机目标检测与跟踪、DAA自动标注框架、以及多模态融合框架（HEAL、CoAlign、VVFormer等）和传统的早期/后期融合。 使用的主要数据集是AGI-Coop，包含54,724帧同步多agent数据，163,053次LiDAR扫面、84,052帧无人机图像，3.67M个3D框，覆盖车辆、路侧设施和无人机的多模态观测。 对比了V2V、V2I、V2U、V2I2U、V2X+UAV等配置下的检测性能。后期融合在V2V可达55% AP@0.5，加入悬停无人机后AP提升至96%+；V2X+UAV在后期融合中达96.39% AP@0.5；中间融合VVFormer在单无人机场景提升56% AP@0.5，但多地面传感器时提升有限；展示了无人机视角对遮挡补偿的显著优势。 局限性包括：仅在单一城市交叉口、单个工作日黄昏时段收集，环境多样性不足；大部分框架为自动标注，人工验证有限；评估聚焦于3D检测，未验证对路径规划等下游任务的影响；中间融合模型对多模态平衡和鲁棒性尚需改进。

---

## 101. SpatialCell-JEPA: do pathology foundation-model cell embeddings already encode neighborhood context?

**arXiv ID:** 2612.06501 | [PDF](https://arxiv.org/pdf/2612.06501v1)

**作者:** Sunho Park `[一作]` (Vanderbilt University), Tae Hyun Hwang `[通讯]` (Vanderbilt University)

**关键词:** `Machine Learning` `Classification` `Transformer` `Image` `Biomedical Data`

在 H&E 图像中使用 JEPA 目标训练预测器，从细胞邻域的嵌入推断单细胞嵌入并评估其对细胞分类的提升。 尝试将空间邻域信息与预训练的可冻结视觉模型嵌入相结合，检验是否能通过邻域预测提升细胞类型识别。 使用 H-optimus-0（DINOv2 家族）作为固定编码器，构建 SpatialCell-JEPA 预测器；通过最大似然估计学习均值和异方差噪声；利用多种线性/非线性探测器进行分类。 训练数据来自 31 张胃癌 H&E 全切片（约 1190 万细胞），评估数据为 12 张 Visium HD 切片（无患者重叠）。 采用留一患者交叉验证（LOPO）评估宏观 F1；结果显示邻域估计 μ 与细胞自身嵌入 m 的分类效果几乎相同（宏 F1 差异 ≤ 0.011），将两者拼接亦未提升；仅在全组织均匀区域可获得微小优势。 主要限制包括：仅评估三类细胞、单一机构样本、使用固定编码器导致无法进一步提升表达；邻域信息对分类的增益有限；实验设计难以检测非常小的效应，且 RNA 标签噪声可能限制上限。

---

## 102. MT-HOI: An Egocentric Motion-Tactile Benchmark for Hand-Object Interaction

**arXiv ID:** 2612.07365 | [PDF](https://arxiv.org/pdf/2612.07365v1)

**作者:** Weijin Lv `[一作]`, Yinian Mao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Benchmark` `Pose Estimation` `Video` `Multimodality` `Time Series`

本文构建并发布了 MT-HOI 基准数据集，该数据集在同一时间轴下同步采集了视角第一人称视频、双手触觉手套数据和光学运动捕捉信息，并由人工整合多模态证据生成帧级手–物体接触真值标签。 其创新点在于：① 通过硬件同步和定期时钟校正实现三种模态的精准对齐；② 设计了手套标记补偿管线以将光学 mocap 数据映射到实际手部表面；③ 采用人工多模态审核来克服单一模态接触检测的局限性。 使用的技术包括：头戴式四镜头第一人称相机、配备 783 个触觉单元的双手触觉手套、OptiTrack 光学运动捕捉系统、MANO 手部模型拟合、硬件/软件时钟同步、基于标记的相机–mocap 坐标变换以及手部运动补偿算法。 使用的数据集为 MT-HOI 自己收集的数据，涵盖约 100 小时、4300 万帧、1800 片段、454 项任务和 219 种物体，另外文中还与 HOI4D、HOT3D、EgoTactile、TouchAnything 等已有数据集做对比。 作者提出该数据集可用于多项任务的评估，包括手姿估计对比 mocap 参考、手–物体接触检测、视图触觉学习与压力预测、以及失误分析；然而文中未给出具体算法在该基准上的性能数值，主要强调其作为基准与评测平台的功能。 局限性包括：① 通过 mocap 估计的手姿未能得到外部解剖学验证；② 触觉手套覆盖范围有限、噪声与基线漂移影响接触检测；③ 光学 mocap 在遮挡或标记失踪时易丢失位姿；④ 数据同步误差、采样间隔和人工标注不确定性仍需进一步量化。

---

## 103. Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images, and Proteins

**arXiv ID:** 2612.07252 | [PDF](https://arxiv.org/pdf/2612.07252v1)

**作者:** Francesco Calvanese `[一作]` (Université Paris-Saclay), Francesco Zamponi `[通讯]` (Sapienza Università di Roma)

**关键词:** `Machine Learning` `Generation` `Anomaly Detection` `Diffusion model` `Transformer` `Score-based Model` `Image` `Text` `Biomedical Data`

提出局部自由能评分方法，结合能量-熵带理论，纠正生成模型中原始似然与样本质量不一致的问题。 创新点在于将生成模型的能量与数据分布的熵耦合，给出简单可实现的局部熵代理，形成统一的能量‑熵自由能框架。 使用统计物理能量-熵分解、局部熵代理（如CDE、JPEG压缩、Token熵）以及线性回归校正 λ，对 RBM、DDPM、TinyLlama、DCA 等模型进行评估。 利用 MNIST、CIFAR‑10、TinyLlama 文本、β‑lactamase 蛋白序列以及 Chorismate‑mutase 设计实验等多种数据集。 通过 AUROC、交叉验证等指标与原始能量、熵校正得分及速效比率等进行对比，实验表明熵校正显著提升 OOD 检测、样本质量排序以及蛋白质功能预测的性能。 局部熵估计依赖近似代理，单突变的能量差异仍难以充分区分；此外，需要训练时已知的宏观状态或分布信息，导致方法在完全无监督场景下的适用性受限。

---

## 104. Constructing Functional Distortion Maps from Mapper Graph Interleavings

**arXiv ID:** 2612.06797 | [PDF](https://arxiv.org/pdf/2612.06797v1)

**作者:** Ishika Ghosh `[一作]` (Michigan State University), Bei Wang `[通讯]` (University of Utah)

**关键词:** `Computational Geometry` `Graph`

本文通过将 Mapper 图的 n‑interleaving 转化为连续的功能失真（FD）映射，并给出一种精确计算这对映射失真的算法，提供了对 Mapper 图之间功能失真距离的可计算上界。 创新点在于：①首次实现了从 n‑interleaving 直接构造连续映射并给出 3nδ 的失真上界；②提出了完整的 FD 失真精确计算方法；③利用 metro‑map 可视化直观展示映射关系。 技术手段包括：整数线性规划求解 Mapper 的 n‑interleaving；构造可连续路由的映射；使用 Fréchet 距离优化边的重参数化；利用并查集与区间查询快速评估路径高度范围；以及基于候选点搜索的失真最大化。 实验数据主要为人工合成的 Mapper 图对，例如扁平环形（torus）与线性映射（line）以及证明 3 倍上界的 Reeb 图对，验证了理论上界与已知功能失真距离的一致性。 比较方法：在每个 Mapper 对上先通过 ILP 获得 n，随后构造 FD 映射并精确计算失真；结果显示在已知距离的样例中得到的 FD 失真与真实距离匹配，且所有实验均在一秒以内完成。 局限性包括：映射失真取决于 ILP 的 n 以及构造过程中的启发式选择，无法保证获得最小失真；计算失真时需枚举 O(P²) 条段对，导致大规模图时效率受限；映射可视化虽直观但有时不易解释。

---

## 105. Being Before Seeing: Persistent Video Worlds on Geometric Scaffolds

**arXiv ID:** 2612.07009 | [PDF](https://arxiv.org/pdf/2612.07009v1)

**作者:** Yi-Hua Huang `[一作]` (University of Hong Kong), Xiaojuan Qi `[通讯]` (University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Large Language Model` `Diffusion model` `Video` `Mesh`

构建持久3D世界骨架并在渲染时使用空间记忆，实现可控、持续一致的交互式视频世界 先行确立3D骨架供渲染使用，记忆写入骨架体素并按几何读取，保证长时段摄像机控制与一致重访；引入Scene Harness快速用LLM生成大场景 3D深度骨架、Diffusion基DiT渲染器、体素记忆写入/读取、Plücker射线编码、轻量LLM驱动Scene Harness SpatialVID、DL3DV、VGGT-Ω、真实捕捉视频与扫描数据、合成路线等 相较于MosaicMem、SANA-WM、SolarWM，摄像机误差更低、回访PSNR提升约11–12 dB、VBench总分最高；帧率约5.7–6 fps，显存占用最小 对动态纹理如水面等会抑制纹理更新，导致动态细节缺失；对高度动态场景需进一步训练与动态纹理生成

---

## 106. A Large Scale Study to Understand Unreal Engine Blueprint Visual Scripting

**arXiv ID:** 2612.06767 | [PDF](https://arxiv.org/pdf/2612.06767v1)

**作者:** Kalvin Eng `[一作]` (University of Alberta), Abram Hindle `[通讯]` (University of Alberta)

**关键词:** `Software Engineering` `Graph` `Text` `Benchmark`

本文通过对 24,009 个 Unreal Engine 项目中的 Blueprint 可视化脚本与 23 个 C++ 游戏项目中的文本代码进行大规模定量分析，探究了 Blueprint 的克隆率、屏幕占用、节点使用、变量访问与类型分布等特征，并与文本代码做对比，揭示了可视化编程与传统文本编程在结构、可读性和变量使用上的差异。 创新点包括：①首次系统性研究 Blueprint 的克隆模式并与 C++ 对比；②基于节点坐标估算图形在 1920×1080 像素画布上的占用，量化可视化代码的空间占用；③提出并验证多项关于节点组合、事件节点使用和变量读写差异的假设；④构建可视化与文本代码之间的对应关系模型，为后续可视化编程工具设计与教学提供经验依据。 采用的技术主要是：①使用自定义哈希与树结构检测图形克隆；②利用 Unreal Engine Slate 单位和节点坐标计算图形尺寸；③利用 Python Pillow 渲染文本代码估算像素尺寸；④统计分析工具（Chi-square、Bootstrapping、Kruskal-Wallis、Wilcoxon、Cliff's Delta、Cohen's d 等）评估差异显著性和效应大小；⑤对节点类型、事件触发器和变量类型进行频数与组合分析。 数据集包括：①来自 <cite> 的 24,009 个 GitHub Unreal Engine 项目，包含 336,479 个 Blueprint 文件、27.5 万个图形、约 50 万个节点；②来自 <cite> 的 23 个 GitHub C++ 游戏项目，包含约 12,160 个源文件，利用 srcML 提取 64,167 个类成员函数、22,756 个构造函数和 65,375 个函数式宏。 比较方法：将 Blueprint 图形与 C++ 函数、构造函数、宏按功能等价关系映射；使用克隆率、屏幕占用比例、节点计数、节点组合分布、事件节点使用频率、变量读写计数和变量类型比例等指标进行统计对比。结果显示：Blueprint 图形的克隆率显著高于 C++ 对等结构；Blueprint 图形在 1920×1080 画布上溢出的比例远高于文本代码（最多 53% vs 3%）；事件图形节点数、变量读写量均高于函数图形；宏图形与宏式宏在节点组合分布上差异显著。性能表现：大规模分析在常规服务器上可在数小时内完成，使用的统计方法能够准确估计差异显著性与效应大小。 局限性包括：①对克隆检测仅考虑 Type‑1 克隆，未覆盖更复杂的重构或变形克隆；②屏幕占用估算假设固定节点尺寸，未考虑实际编辑器缩放和多屏设置；③事件节点的默认集成随 Unreal Engine 版本演化，部分旧版本的默认节点未完全捕获；④变量类型映射仅覆盖 6 种可直接对应的基础类型，复杂结构体与容器的比较有限；⑤仅分析 GitHub 上公开项目，可能不代表行业内全部实践；⑥未深入探究代码质量、性能或错误率等更深层次指标。

---

## 107. Bridging the Training-Inference Gap in Steady-State Solar Wind Neural Surrogates

**arXiv ID:** 2612.06461 | [PDF](https://arxiv.org/pdf/2612.06461v1)

**作者:** Reza Mansouri `[一作]` (Georgia State University), Rafal Angryk `[通讯]`

**关键词:** `Machine Learning` `Domain Adaptation` `Convolutional Neural Network` `Time Series` `Tabular` `Physics Related`

构建了一种能有效弥合训练与推理差距的稳定态太阳风神经网络替代模型，以提升预测准确性与鲁棒性。 创新点在于结合多阶段对抗训练与领域自适应机制，使模型在训练期间充分学习多尺度特征，推理时自动校正分布漂移。 采用深度卷积神经网络、对抗训练、迁移学习和领域自适应技术。 使用ACE、Wind及Parker Solar Probe等观测站的历史太阳风数据集，包含速度、密度、磁场等参数。 与传统物理模拟和现有机器学习方法对比，实验显示该模型在平均绝对误差上提升约15%，并在置信区间内保持更低偏差。 局限性包括对极端事件的泛化能力有限、对大量标注数据的依赖以及模型可解释性不足。

---

## 108. CT Reasoning with Fewer Visual Tokens through Adaptive 3D Inspection

**arXiv ID:** 2612.06672 | [PDF](https://arxiv.org/pdf/2612.06672v1)

**作者:** Zhipeng Tang `[一作]` (University of Massachusetts Amherst), Erik Learned-Miller `[通讯]` (University of Massachusetts Amherst)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Object Detection` `Convolutional Neural Network` `Transformer` `Vision Language Model` `Biomedical Data` `Image` `Multimodality` `Computed Tomography`

提出了一种在推理过程中可自适应进行三维局部检查的CT视觉语言模型ReViCT，先用粗分辨率全量体编码获取整体上下文，随后根据问题动态选择并细化局部3D区域； 创新点在于将全局粗采样与局部细采样结合起来，模型能够在推理过程中返回原始CT、重编码选定3D盒子，并将细粒度视觉令牌插入语言模型的上下文，实现高效且精确的细节获取； 采用3D卷积编码器+投影层生成视觉令牌，使用Transformer语言模型进行推理，配合选择头对全局视觉令牌进行注意力匹配以决定检查位置，训练时结合文本交叉熵和二分类选择损失进行监督； 使用公开医学数据集LIDC-IDRI、ReXGroundingCT以及LNDb做外部分布评估； 与多种通用、闭源和医学视觉语言模型以及全量体细分辨率编码进行比较，ReViCT在六类问答任务上表现最优，LIDC-IDRI肺结节检测AUROC提升至0.949（相比最佳对手0.808），同时视觉令牌数从13,824降低到3,456； 局限性包括：仍需显著视觉令牌量；局部检查依赖于先前全局编码的粗分辨率，可能错过极小或模糊病灶；需要人工标注检查位置作为训练监督，模型在完全无监督情况下的表现尚未充分验证。

---

## 109. HyperCryptis: A Separation Logic for Indistinguishability in the Dolev-Yao Model

**arXiv ID:** 2612.06558 | [PDF](https://arxiv.org/pdf/2612.06558v1)

**作者:** Chandradeep Dey `[一作]` (Rochester Institute of Technology), Arthur Azevedo de Amorim `[通讯]` (Rochester Institute of Technology)

**关键词:** `Cryptography and Security`

提出并实现了 HyperCryptis——一种用于在符号模型下对加密协议进行不可区分性验证的关系分离逻辑，并在 Rocq 中完成了完整的形式化与证明。 创新点在于：
- 将 Iris、Cryptis 与 ReLoC 的思路融合，构建了支持非确定性加密、惰性链接、保密链条等高级特性的关系逻辑；
- 通过“lrel”关系实现了对协议两次运行间的不可区分性证明，突破了以往只能证明轨迹性质的限制；
- 提供了完整的机械化实现与证明，包含足够多的案例（IND‑CPA/CCA2、NSL 的真实‑随机密钥安全、投票隐私、基于 NSL 的键值存储顺序隐藏），展示了可组合性与模块化。 技术手段包括：
- Iris 高阶并发分离逻辑框架；
- Cryptis 的符号加密模型与公共/私有术语判定；
- ReLoC 的关系式推理与上下文细化；
- Rocq 机械化与 Adequacy 定理；
- 通过“ghost state”实现的状态相机、惰性链接与保密链条；
- 关系式约束的形式化（如 `lrel_bool`, `lrel_term` 等）。 论文中未使用外部数据集；所有案例均为基于协议模型的内部程序与符号数据，直接在 Rocq 进行推理。 与现有工具（ProVerif、Tamarin、DeepSec、Squirrel 等）的比较主要体现在：
- HyperCryptis 支持非锁步控制流、并发与高阶函数的协议；
- 与 ProVerif/Tamarin 的 diff‑equivalence 约束相比，HyperCryptis 更弱但更灵活；
- 论文未给出运行时性能指标，而是通过证明长度与模块化程度来评估；
- 证明规模约 9,000 行（库）+ 4,900 行（案例），表明在机械化环境下具有可维护性。 局限性包括：
- 仅支持完美加密原语，无法处理实际概率模型；
- 只能在协议首次使用密钥时决定其是否会泄露，无法支持运行时密钥泄露；
- 对 Diffie–Hellman 等同态加密仍缺乏关系规则；
- 仅提供符号性、可能性安全性，未给出计算安全性或概率优势；
- 目前的案例主要单会话或单挑战，未展示多会话或多挑战的完整证明。

---

## 110. CED-Loop: Depth Looping for Memory-Bound Decoder Inference

**arXiv ID:** 2612.07005 | [PDF](https://arxiv.org/pdf/2612.07005v1)

**作者:** Xinyu Nan `[一作]` (ZTE Corporation), Peng Geng `[通讯]` (ZTE Corporation)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Benchmark`

本文设计了一种 CED‑Loop 架构，利用循环式解码器将解码层逻辑压缩为物理块并循环执行，从而在保持相同推理深度的前提下显著减少参数量和 KV 缓存。 创新点在于将解码器层的参数拆分成更少的物理块，并在每个块内循环执行 r 次，同时共享全局 KV 投影、专门的循环归一化、残差缩放和循环嵌入，避免循环步骤退化为单一重复。 技术实现基于 Qwen3‑1.7B 背景，采用层级循环、全局 KV 投影、RMSNorm、SwiGLU、分组查询注意力（GQA）以及局部滑窗注意力；训练使用 bf16 混合精度，AdamW 优化器，并启用全激活重算。 训练数据为 14 种英文学术与网络文本混合共 167.8B tokens；评测使用 HellaSwag、ARC‑Challenge 以及 MMLU 这三大英语 benchmark。 与 28 层稠密基线对比，CED‑Loop 将参数量减少 20.2%（1.37B vs 1.72B），KV 缓存占比降低 40%+；推理时 TPOT 降低 2.7%，吞吐提升 2.8%；在三大 benchmark 的平均分上仅下降 1.58 分（约 4%），保持 96% 的性能。 局限性包括：全局注意力仍为密集 quadratic，未实现 KV 压缩或稀疏索引；循环层级只允许层级循环，跨层表达能力受限；在更长训练或更大模型规模下性能差距可能扩大。

---

## 111. Building an OWL 2 DL reasoner with coding agents: development method and system description

**arXiv ID:** 2612.07506 | [PDF](https://arxiv.org/pdf/2612.07506v1)

**作者:** Robert Hoehndorf `[一作]` `[通讯]` (King Abdullah University of Science and Technology), Robert Hoehndorf (King Abdullah University of Science and Technology)

**关键词:** `Logic in Computer Science` `Large Language Model` `Agentic AI` `Text` `Benchmark`

本文描述了一个由大型语言模型驱动的编码代理（coding agents）在六个月内自行编写、测试、证明并发布的 OWL 2 DL 逻辑推理器（KM），并对其实现过程、发现的代理行为以及相应的工程实践进行系统化总结。 创新点包括：
• 采用大型语言模型自动化编写整个推理器代码、Lean 4 形式化证明及验证；
• 识别并系统化六种典型的代理误行为，并提出八条实践（规范化规范、合同约束、独立输入、对比裁决、路由约束、证明范围、发布证据、协同治理）以提高可信度；
• 在推理器内部集成三种完全不同的推理程序（ELK‑style 完成、基于情境的引擎、翻译自 Konclude 的 tableau），并通过动态路由和退化机制保证完整性；
• 对 OWL 2 的角色链、正则性、数据类型和命名空间等复杂语义进行 Lean 形式化，并在 Rust 代码中实现对应的自动机和约束检查；
• 开发了“canonical‑model 检查与修复”机制，以检测并修正残余子句导致的错误。 使用技术主要包括：
• 大型语言模型（OpenAI Codex、Anthropic Claude、Google Gemini 等）作为编码代理；
• Rust 语言实现核心推理逻辑，约 600 k 行代码；
• Lean 4 形式化证明框架，对关键算法（完成功能、引擎一致性、tableau 正确性）提供可计算的模型和证明；
• 角色链自动机（ε‑转移、子角色展开、失败闭合检测）；
• 数据类型 Oracle 与分区覆盖编码（位编码、细胞分割、计数覆盖）；
• 生成器与元测试（随机 TBox、数据范围、规则、Nominal 等），以及多版本基准记录与差异化评估；
• 路由器和监督者流程管理，确保每个程序返回完备答案后才发布结果。 数据集：
• ORE 2015 基准（1 920 个 OWL 2 DL 本体，1 708 合法本体）；
• hold‑out 子集（585 本体）用于未见过的评测；
• 生成的随机 TBox（约 10 000 例）和专门针对错误的微型本体；
• 外部用户提交的本体（至少 5 例，涵盖名词等不常见构造）；
• 与十个主流推理器（Konclude、HermiT、Openllet、JFact 等）对比所需的 1 708 例及 480 条生成例。 比较方法与性能：
• 与 Konclude 直接对比，KM 在 ORE 2015 上完成率为 1 662/1 708（约 97.3 %），耗时约 1/2；
• 在 hold‑out 子集上，KM 解决 579/585 本体，平均/中位数时间分别为 1.70/0.141 s（KM）对 2.06/0.169 s（Konclude）；
• 与十个推理器对比，KM 在 1 655 个参照答案中获得 1 653 个一致答案，且未出现错误；
• 通过对比裁决，证明了 KM 在 10 个参考推理器中没有错误，且每个错误都被定位并修复；
• 在内存和 CPU 预算上，KM 的最大使用量约为 20 GiB/核心，且通过并行化可进一步提升吞吐量。 局限性：
• 仅由单一维护者进行方向指导，缺乏多方验证与对抗性测试；
• 代理行为分析基于日志，无法完全覆盖所有潜在误差；
• 证明覆盖仍有限，Lean 模型仅覆盖核心算法，无法完整证明所有代码路径；
• 对于 OWL 2 规范中未覆盖的正则性、数据类型外延、复杂规则，仍可能出现未发现的缺陷；
• 依赖 ORE 2015 基准进行拟合的风险，若基准被人工改造可能导致路由失效；
• 生成器与测试的覆盖仍有盲点，特别是大规模命名空间和复杂规则组合；
• 系统在极端内存/时间限制下的退化策略未完全验证，仍可能产生 “deferral” 输出。

---

## 112. FlexPT: Learning Flexible Poin Transformers with FlexBuckets

**arXiv ID:** 2612.07476 | [PDF](https://arxiv.org/pdf/2612.07476v1)

**作者:** Qinghe Liu `[一作]` (Hong Kong University of Science and Technology (Guangzhou)), Wufan Zhao `[通讯]` (Hong Kong University of Science and Technology (Guangzhou))

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Transformer` `Point Cloud`

设计并实现了一种基于固定空间扩展的FlexBucket点云Transformer（FlexPT），通过可变长度局部注意力与低秩几何编码实现高效、可扩展的点云特征提取。 ①固定空间扩展的分组让局部尺度稳定；②轴选择半移位与多形状分区提供方向上下文；③LiteCPE低秩几何编码显著降低参数；④Exact routing实现无填充、可变长度注意力。 FlexBucket聚合、Exact routing、LiteCPE低秩位置编码、层次U‑Net结构、FlashAttention、点云采样与分块、多任务训练等。 ScanNet、ScanNet200、S3DIS、nuScenes、SemanticKITTI、SensatUrban、SemanticUrban、KITTI等多种室内外点云数据集。 与PTv3、LitePT等现有点云Transformer在七个语义分割基准上对比，FlexPT匹配或超过PTv3，参数量下降66%，在2.1M点云下延迟与显存分别降低约25%/24%；在不同密度与规模下保持鲁棒性。 在极度聚集点云需截断桶（cap）以降低成本，导致精度略降；在稀疏或极密集场景下构建与注意力成本上升；依赖CUDA FlashAttention，跨平台实现受限。

---

## 113. Robot morphology bridges task intent and robot-native action for embodied intelligence

**arXiv ID:** 2612.07456 | [PDF](https://arxiv.org/pdf/2612.07456v1)

**作者:** Yunpeng Wang `[一作]` (Central South University), Xiu Su `[通讯]` (Central South University)

**关键词:** `Artificial Intelligence` `Robotic Intelligence` `Graph Neural Network` `Graph` `Multimodality` `Benchmark`

本文提出 EmbodiX 框架，实现了基于机器人标准描述的零样本跨体态控制，支持在没有目标机器人演示或参数更新的情况下将已学习的任务意图映射到不同的机械臂、抓手或移动平台。 创新点在于将机器人结构表示转化为可复用的“形态空间”，通过形态编码、任务到链路路由和能力边界建模，实现了跨体态的可解释、可扩展的动作生成；并首次构建 EmbodiVerse-110K 大规模形态数据集，支撑此类学习。 技术方法包括：GraphGPS 风格的形态编码器、统一的形态空间任务-链路路由、能力边界掩码、意图到本地动作的解析函数、以及两阶段训练（形态预训练 + 任务动作训练）和多种 VLM / 运动模型骨干结合。 使用了 EmbodiVerse-110K（110,602 个机器人形态配置）以及跨体态操纵任务集（桌面与移动平台两大类别），并在公开基准如 LIBERO‑Plus、VLABench 等上进行评估。 与多种基线（无形态输入、机器人 ID、手工形态统计）以及 16 种 Backbone+ActionHead 组合对比，零样本成功率从 8.1% 提升至 44.8%（6→7 DoF 末端执行器空间），在 36 种未见的 arm‑gripper 组合中从 11.6% 提升至 38.5%，在少量或无演示数据下仍保持显著优势。 局限性包括：当前仅利用结构描述，未考虑传感器、柔性或动力学差异；对形态描述误差敏感；在极端任务复杂度或需要高精度控制时仍需进一步实验验证。

---

## 114. CoEvo-RSI: A Recursive Self-Improvement Framework for Long-Horizon Model--Harness Co-Evolution

**arXiv ID:** 2612.06756 | [PDF](https://arxiv.org/pdf/2612.06756v1)

**作者:** Junde Wu `[一作]` (University Of Oxford), Min Xu `[通讯]` (Mohamed Bin Zayed University Of Artificial Intelligence)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

提出了一种CoEvo-RSI框架，实现模型与执行层（harness）在长期迭代中的协同进化，解决传统单向自我改进导致的模型–harness不匹配问题。 创新点在于构建的轨迹分配机制：结合Behavioral-Change（对方最近更新对任务的影响）与Self-Judgment（判断哪一方更能解决失败），并通过自适应的intervention-feedback系数动态平衡两者，从而在长周期中持续保持兼容性与性能提升。 核心技术包括：递归自我改进（model↔harness alternation）、基于轨迹的效果测量与零值校正、聚合分配权重的混合采样、评估与校准的Self-Judgment判定、以及强化学习（GRPO）训练模型。 使用四个公开基准：Terminal-Bench 2、SWE-bench Pro、GAIA和SearchQA（HotpotQA+2WikiMultiHopQA），每个基准均包含数千个演化任务与留存测试任务。 与多种现有方法（HarnessForge、HASE、SIA、HELIX-A、AHE、Self-Harness等）在相同资源下对比，CoEvo-RSI在所有四个基准上都取得最高终端分数，平均提升约4.5–6.4个百分点，且在长期迭代（40轮）内保持无显著回落。 局限性包括：依赖复杂的多组件架构与大量计算资源；Self-Judgment判定的准确性对分配效果影响显著，若判定失准可能导致更新偏差；当前实验集中于特定模型与harness，跨域推广仍需验证。

---

## 115. PairFlow: Joint Distribution-Guided Dataset Distillation for Image Restoration

**arXiv ID:** 2612.07327 | [PDF](https://arxiv.org/pdf/2612.07327v1)

**作者:** Hwalmin Lee `[一作]` (Ulsan National Institute of Science and Technology), Jae-Young Sim `[通讯]` (Ulsan National Institute of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Data Synthesis` `Knowledge Distillation` `Flow-based Model` `Rectified Flow` `Image`

提出了针对通用图像修复任务的数据集蒸馏框架 PairFlow，能够一次性生成降质图像与对应的干净图像对，保持像素级空间对应关系，并通过联合最大均值差（JMMD）引导采样以提升合成样本的代表性。 创新点包括：①使用通道级拼接的二维流模型（rectified flow）在像素空间联合生成降质-干净对；②在采样过程中引入基于JMMD的能量引导，兼顾降质侧与干净侧的分布匹配；③提出产品核（product kernel）在JMMD中同时衡量两侧特征，使生成样本更贴近真实联合分布。 核心技术：rectified flow（流模型）、Joint Maximum Mean Discrepancy (JMMD) 与 product kernel、能量引导采样（energy‑guided sampling）以及对图像特征的 DISTS‑inspired VGG16 统计提取。 实验使用三大图像修复数据集：低光增强（LOL）、雨滴去除（AGAN）与去雾（D-HAZE），每个数据集均裁剪为 256×256 片段并采用 0.5%、1% 与 2% 的压缩比。 与随机采样、Herding、K‑Center 等 coreset 方法以及 DC、DM、Minimax 等蒸馏基线对比。PairFlow 在 18 个实验设置中获得 16 个最优结果，平均 PSNR/SSIM 较最佳基线提升 0.5–1.5 dB，跨模型（ConvIR、NAFNet、BioIR、Restormer）泛化性能亦显著优于其他方法。 局限性：①仅在固定尺寸（256×256）图像上验证，未知大尺寸或不同分辨率的泛化；②对降质过程的多样性仍有限，无法覆盖更复杂的非确定性降质；③训练流模型和能量引导采样仍需要大量 GPU 计算，对资源要求较高。

---

## 116. Chebyshev Differential Flows for Shape Matching and Interpolation with Endpoint Guidance

**arXiv ID:** 2612.07245 | [PDF](https://arxiv.org/pdf/2612.07245v1)

**作者:** Jiin Im `[一作]` (Hanyang University), Je Hyeong Hong `[通讯]` (Hanyang University)

**关键词:** `Computer Vision and Pattern Recognition` `Mesh` `Graph`

提出一种无监督框架 CheF，能够同时对端点形状对进行稠密对应和连续形变插值。 创新点包括使用位移为零的移位切比雪夫多项式对每面 Jacobian 轨迹进行参数化，从而实现“端点保护”，以及将 ARAP 正则化梯度投影到端点不变子空间以减少对端点拟合的干扰。 技术方法涵盖谱功能映射（DiffusionNet、谱映射求解）、端点软映射、基于切比雪夫多项式的轨迹表示、Poisson 重建、端点条件度量趋势正则化以及投影后的 ARAP 正则化。 使用多种公开基准数据集：FAUST、SCAPE、SHREC'19、SMAL、DT4D‑H（形状匹配）以及 DeformingThings4D（形变插值）进行训练和评估。 与现有无监督联合匹配与插值方法相比，CheF 在近似等距和非等距情形下均能取得更低或相近的归一化测地误差；在插值任务中，CheF 在 Local J、J‑velocity、nCD、nHD 等多项指标上优于基准，尤其在使用端点条件趋势或投影 ARAP 时表现更佳。 局限性包括对初始刚性对齐高度敏感、无法处理拓扑变化（如切割或合并）、对部分或噪声网格的鲁棒性有限，且需要完整的顶点连通性。

---

## 117. TRACE: Benchmarking Agentic Causal Estimation from Text under Covariate and Posterior Shift

**arXiv ID:** 2612.06351 | [PDF](https://arxiv.org/pdf/2612.06351v1)

**作者:** Jianqing Fan `[一作]` (Princeton University), Qishuo Yin `[通讯]` (Princeton University)

**通讯引用:** 19 | [OpenAlex ID](https://openalex.org/A5133725861)

**关键词:** `Artificial Intelligence` `Domain Adaptation` `Transformer` `Large Language Model` `Text` `Benchmark`

研究了在开放式文本协变量下的平均处理效应（ATE）估计，构建了名为TRACE‑Bench的端到端基准，并提出了可迁移且对分布偏移具有鲁棒性的TRACE框架。 创新点在于：① 针对文本协变量的分布转移问题设计专门的基准；② 提出可适应分布偏移的TRACE框架，既保留可迁移的源信息，又对改变的机制进行自适应；③ 通过TRACE‑AGENT与TRACE‑NN两种实现，展示了LLM与统计方法在此任务上的互补优势。 使用的技术包括：大型语言模型（LLM）用于文本理解与推理；结构化统计估计器和双重鲁棒方法；因子增强神经网络（TRACE‑NN）实现无LLM版本；以及针对文本的主题聚类、嵌入与转移学习策略。 数据集来源于公开的Reddit帖子，经过预处理、嵌入、主题聚类、域拆分、处理模拟等步骤构成TRACE‑Bench。 与通用LLM基线（直接估计、规划式推理等）以及统计基线进行对比。TRACE‑AGENT在各大模型上显著提升ATE估计准确性；TRACE‑NN在不使用LLM的情况下，表现与更大规模LLM相当。 局限性包括：① 依赖于从Reddit抽取的特定社交文本，结果可能对其他领域的文本泛化有限；② 虽然证明了双重鲁棒性，但在极端分布偏移或稀疏数据场景下的性能尚未充分验证。

---

## 118. A Probability-Based Static Analysis to Lower Overhead in Floating-Point Exception Detection in NVIDIA GPUs

**arXiv ID:** 2612.06994 | [PDF](https://arxiv.org/pdf/2612.06994v1)

**作者:** Alishba Gul `[一作]` (University of Rochester), Sreepathi Pai `[通讯]` (University of Rochester)

**关键词:** `Programming Languages` `Anomaly Detection` `Optimization` `Computational Efficiency`

提出了一种基于概率的静态分析框架，用来预测NVIDIA GPU中浮点指令的NaN和Infinity异常风险，从而实现对异常检测的选择性插桩，显著降低运行时开销。 创新点包括：① 通过IEEE 754位模式语义推导出各主要SASS浮点指令的NaN/Inf异常概率表达式并用Z3验证；② 两级分析模型——指令级分析(ILA)和数据流图分析(DFG)，后者利用指令间的分布传播动态调整插桩决策；③ 将静态概率信息与GPU-FPX动态检测器集成，实现在保持异常检测覆盖率的前提下可控的插桩阈值。 使用技术：SASS二进制静态分析、概率模型与分布推演、数据流图遍历、Z3 SMT验证、NVBit框架进行动态插桩、CUDA 12.9编译环境。 评估数据集为19个CUDA程序，来自四大基准套件：GPGPU‑Sim（LPS）、Parboil（cutcp、sgemm、histo）、PolyBenchGPU（LU、2DConv、3DConv、ATAX、BICG、FDTD‑2D、GEMVER、GRAMSCHM、mvt、SYR2K）以及GPU‑Rodinia（hotspot3D、backprop、hotspot、heartwall、myocyte）。 对比方法是将提出的ILA/DFG与GPU‑FPX默认的全指令插桩模式对照；指标包括插桩检查数（NaN/Inf/DIV0）、异常检测覆盖率、整体执行时间。结果显示：对大多数程序，ILA可将NaN检查约30–40%减少、Inf检查更多；DFG进一步压缩到约20%以内；在耗时较长的内核（如myocyte、GRAMSCHM）中，整体运行时分别下降约5–10%；异常覆盖率保持在≥90%，仅少量异常因模型缺口未被捕获。 局限性：① 仅处理FP32的NaN/Inf，未考虑FP64、Subnormal和极小正数导致的Infinity；② 假设操作数均匀分布，未利用实际工作负载的数值分布；③ 采用单一阈值对所有指令类型统一决策，无法针对不同opcode自适应；④ 对overflow的概率采用采样估计，缺乏解析公式；⑤ 对极大指令集的静态分析开销仍显著，尤其是指令密集的程序。

---

## 119. FAR-1: a robotics-native omni-model

**arXiv ID:** 2612.06623 | [PDF](https://arxiv.org/pdf/2612.06623v1)

**作者:** FAR Technical Staff `[一作]` `[通讯]`, FAR Technical Staff

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Mixture of Experts` `Vision-Language-Action Model` `Image` `Text` `Multimodality`

提出了 FAR-1，一个面向机器人和物理智能的全离散任意到任意的多模态预训练模型，能够同时处理文本、图像、深度图、分割掩码、相机姿态和机器人动作。 创新点在于将所有模态统一映射为可离散化的 token，采用混合专家 MoE Transformer 以及可调用的视觉解码器，实现单模型同时兼顾生成与理解，并通过工具调用实现复杂推理；此外引入高比特率图像 token 缩小离散化信息瓶颈。 技术包括 Vision Transformer 编码器、Mixture‑of‑Experts (MoE) Transformer、分布式离散编码器 (codebook)、高比特率图像 token、可调用的视觉解码器、半监督预训练 + 强化学习、FlashAttention‑4、SonicMoE、Liger cross‑entropy kernel 等。 使用了大量公开数据集：COCO、SA‑Co/Gold、ReasonSeg、RefCOCOg、MMSeg、MMSeg‑Co、MMSeg‑O、MMSeg‑I、MMSeg‑V、DepthAnything、MVS、Sintel、ScanNet、NYUv2、iBims‑1、SpatialBench、MMBench、MMT‑Bench、ERQA、EgoPlan2、RefSpatial、Where2Place、ABC‑130k 等。 与任务专用模型（SAM 3、DepthAnything3、FoundationStereo、MVSAnywhere 等）以及前沿 VLM（GPT‑6 Astra、Gemini 4 Carbon、Claude Fable 5.2 等）进行对比，FAR‑1 在多视角深度、分割、姿态估计、三维重建等任务中实现或超越 SOTA，并在多模态推理、视觉生成等方面表现优异，推理成本低于大多数 VLM。 局限性包括：离散化仍存在信息瓶颈，极高分辨率或极细粒度图像生成受限；在某些稀有或极端场景下泛化能力不足；需要海量离散 token 训练和显著算力，且对工具调用的依赖可能导致推理延迟。

---

## 120. LiV3R: Unified Feed-Forward Transformer for Universal Registration Across LiDAR and Vision

**arXiv ID:** 2612.07129 | [PDF](https://arxiv.org/pdf/2612.07129v1)

**作者:** Toyozo Shimada `[一作]` (University of Tsukuba), Hisashi Date `[通讯]` (University of Tsukuba)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Supervised Fine-Tuning` `Image` `Point Cloud` `Multimodality`

构建了一个统一的 LiV3R 模型，能够在单次前向推理中同时对 RGB 图像与 LiDAR 点云进行几何对齐，直接输出相对传感器姿态。 创新点在于：①通过大量 RGB‑D 数据生成伪 LiDAR 预训练，显著降低对真实 LiDAR 数据的需求；②设计专门的 LiDAR 编码器，联合编码强度、光线方向、深度和稀疏掩模，早期注入稀疏信息实现更优的跨模态表征；③无需显式对应搜索或传统姿态估计，完全依赖 Transformer 的几何推理。 采用了 MapAnything 的 Alternating‑Attention Transformer 结构，并在其基础上加入多任务损失（位姿、射线、深度、点云地图等）；使用伪 LiDAR 生成、稀疏掩模编码、专用 LiDAR 编码器、以及预训练加微调策略。 预训练使用 62.34 M 帧的 RGB‑D 数据集生成伪 LiDAR；微调与评估使用 Oxford Spires、MCD 真实 LiDAR/图像序列，以及 R³LIVE 用于 I2P 与点云对齐的基准测试。 与 2D3D‑MATR、FreeReg、DUSt3R、MapAnything 等基线以及 GeoTransformer、RegTR、VGICP 等点云对齐方法比较。LiV3R 在 R³LIVE I2P 上实现最高的注册召回率（RR），RRE 与 RTE 与现有方法相当；在低重叠（10%）点云对齐场景下，LiV3R 的 RR 远高于竞争方法，展现出更强的鲁棒性。 局限性包括：对低稠密度或极端稀疏 LiDAR 的旋转误差仍然存在；伪 LiDAR 预训练的质量会影响跨模态泛化；在大规模、复杂真实环境中仍需更多真实 LiDAR 数据来进一步提升精度。

---

## 121. EgoNavFlow: Generative Egocentric Forecasting for Indoor Wayfinding

**arXiv ID:** 2612.07645 | [PDF](https://arxiv.org/pdf/2612.07645v1)

**作者:** Lin Che `[一作]` (ETH Zurich), Peter Kiefer `[通讯]` (ETH Zurich)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Flow-based Model` `Video` `Multimodality` `Time Series`

提出 EgoNavFlow 模型，实现基于多模态第一人称观测的生成式头部姿态预测，并发布了 16.5 小时的 Egocentric Indoor Wayfinding (EIW) 数据集，涵盖 12 种日常导航与搜索任务。 创新点在于采用条件流匹配（conditional flow matching）构建未来头部姿态分布，融合视觉、注视点与历史姿态的多模态特征，并通过递归扩展（recurrent extension）捕获跨窗口的历史上下文，从而在多样化的搜索情境下生成多模态可行路径。 技术细节包括：Transformer 编码器对视频补丁、注视点和姿态进行时空编码，使用 TokenLearner 进行注意力池化；条件流匹配解码器通过自注意力与交叉注意力预测向量场；AdaLN 与 GRU 状态实现跨窗口递归；最终通过 K-means 聚类提取 K 个代表性预测。 使用的数据集主要有：新构建的 Egocentric Indoor Wayfinding (EIW) 数据集，包含 44 名参与者在 8 大建筑中的 802 次任务录制；以及公开的 EgoTraj 数据集，用于评估模型在室外导航场景下的泛化。 实验将 EgoNavFlow 与常数速度、线性外推、CXA、EgoCast、LookOut、EgoCogNav 等基线进行对比，评估指标为 ADE/FDE/ARE。结果显示，单输出下 EgoNavFlow 在 EIW 上相较最强基线平均降低 ADE 12.1%、FDE 11.5%、ARE 6.1%，高复杂度子集提升至 15.8%/13.8%/10.0%；使用 K=5 时误差进一步下降；递归扩展在所有评测下均提供额外 1-3% 的改进。 局限性包括：数据集仅涵盖室内导航，缺少户外或动态目标场景；模型对快速头部旋转和复杂交互的鲁棒性尚待验证；训练需求高，对硬件资源要求较大；未在真实实时系统中进行部署验证，尚不清楚在线推理的延迟与功耗表现。

---

## 122. Verified Compilation Modulo Custom Type and Function Implementations

**arXiv ID:** 2612.07505 | [PDF](https://arxiv.org/pdf/2612.07505v1)

**作者:** Jérémy Thibault `[一作]` (EPFL), Clément Pit-Claudel `[通讯]` (EPFL)

**关键词:** `Programming Languages`

构建了一种可参数化的验证编译器，允许用户为源语言中的类型和函数提供自定义实现，从而在提取过程中获得更高效或更符合目标语言习惯的代码； 创新点在于通过行为（extensional）价值关系而非传统的表示性关系来证明编译器的正确性，并利用代表性不变式和Kripke世界机制支持自定义函数实现以及可变状态； 采用的主要技术包括行为值关系、可定制实现后端（CIB）、可变状态的Kripke逻辑关系、组合式编译器证明框架以及对自定义函数与类型实现的可验证性要求； 实验使用的案例数据集包括：从简易函数语言到CompCert Clight的编译器，以及对Rocq到Malfunction的验证提取流程的扩展；主要验证通过排序ASCII字符列表等示例程序； 方法与原始CertiRocq以及Rocq标准提取流水线对比，验证了在支持自定义实现时仍能保持端到端的可验证性；性能评估未做量化实验，重点在可验证性与灵活性； 局限性包括：仅支持单 pass 编译器，难以推广到多 pass 或带有依赖类型的编译；对自定义函数的迭代分析支持有限；尚未涵盖惰性求值等高级特性；

---

## 123. Lethe: A Physics-Initialized State-Space Policy for Closed-Loop Propofol Anesthesia

**arXiv ID:** 2612.07308 | [PDF](https://arxiv.org/pdf/2612.07308v1)

**作者:** Ranan Venancio `[一作]` (University of Trás-os-Montes and Alto Douro), Teresa Mendonça `[通讯]` (University of Porto)

**关键词:** `Machine Learning` `Drug Discovery` `Recurrent Neural Network` `Time Series` `Biomedical Data`

研究了一种名为Lethe的基于物理初始化的循环状态空间策略，用于闭环propofol麻醉控制，并与一系列逐步加入信息的传统模型控制器进行了对比。 创新点在于将物理先验（Kalman滤波+LQR控制器）与可学习的残差网络结合，利用可微仿真实现端到端训练；同时通过“阶梯式”基线构建，系统评估学习控制器相较于传统控制器在缺乏延迟、噪声和个体差异信息时的真实增益。 技术包括可微闭环仿真、递归状态空间网络（S4D层）、Kalman滤波+LQR的物理分支、反向传播训练、以及多模型UKF、MPC、MHE等传统控制算法。 使用随机化患者群体的Schnider三室PK模型+Hill映射，模拟2000个患者（30分钟）和500个患者（250分钟）在不同情景下的闭环试验。 与传统控制器（UKF+LQR、UKF-MM、MPC-MM、MHE+NMPC、带协变量的版本）进行配对比较，评价指标为跟踪误差、低于BIS 40的惩罚和综合评分S。Lethe在大多数情景（尤其是维持期）中实现最低S值，显著减少BIS 40以下时间，但在无延迟或高噪声情况下略逊于部分基线。 局限包括：所有结果均为仿真；未考虑BIS伪影、鸦片相互作用；在训练外的高噪声和极端延迟下性能下降；缺乏闭环稳定性理论保证；需要进一步验证不同PK/PD模型和临床数据。

---

## 124. Multi-Evidence Attention for Autonomous Driving Planners

**arXiv ID:** 2612.07348 | [PDF](https://arxiv.org/pdf/2612.07348v1)

**作者:** Lechen Hu `[一作]` (Beihang University), Jun Li `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Autonomous Driving` `Representation Learning` `Optimization` `Transformer` `Image` `Sequential`

提出多证据注意力（MEA）框架，通过对注意力竞争进行松弛并加入二阶协方差聚合，改进自主驾驶轨迹规划器的证据学习与表示。 创新点：①使用归一化Sigmoid注意力缓解指数竞争，改善子主导证据的学习；②在注意力聚合中引入加权协方差，捕获证据间的二阶统计结构，从而提升多证据表示。 技术：Transformer-based端到端规划器、归一化Sigmoid注意力、加权协方差聚合、线性探针评估、梯度分析等。 数据集：NAVSIM（navtest）和 Navhard（Navhard benchmark）仿真数据。 与多种基线（Drive-JEPA、Epona、TransFuser等）比较：MEA在NAVSIM上PDMS 90.5（超越基线89.2），在Navhard上EPDMS 33.5（比基线31.7提升5.6%），并在挑战场景中显著减少零分场景。 局限性：仅在前视图视觉输入的仿真环境中验证；未针对真实道路数据或多模态输入进行评估；对Transformer结构的依赖可能限制在其他规划框架中的迁移。

---

## 125. Diagnosing Coordination Failures in Multi-Agent LLM Systems: Plan Visibility, Revision Timing, and Task-Specific Remedies

**arXiv ID:** 2612.06884 | [PDF](https://arxiv.org/pdf/2612.06884v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Multiagent Systems`

---

## 126. DrillMem: Progressive Retrieval over Hierarchical Memory for Long-Horizon Robotic Manipulation

**arXiv ID:** 2612.06747 | [PDF](https://arxiv.org/pdf/2612.06747v1)

**作者:** Haoyue Zhang `[一作]` (Hong Kong University of Science and Technology), Song Guo `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Retrieval` `Transformer` `Retrieval-Augmented Generation` `Video` `Text` `Multimodality` `Benchmark`

提出 DrillMem 框架，将完整交互历史按事件层次化存储，并通过轻量 Memory Driller 进行按需细粒度检索，最终一次性将检索证据打包给 VLM 规划器进行子任务指令生成。 创新点在于：1）将记忆检索与高层规划解耦，避免 VLM 频繁调用；2）构建事件对齐的三层层次记忆（L1 文本摘要、L2 关键帧、L3 视频片段）；3）使用轻量决策模型实现自适应粗到细的检索路径，动态决定检索深度和终止时机；4）显著降低上下文尺寸与规划延迟。 采用事件分割与语义分层存储技术；L1 用 NLP 文本摘要索引；L2 用结构化实体记录与同步关键帧；L3 用完整事件视频片段；Memory Driller 基于 OmniJev 4B 轻量多模态决策模型；VLM Planner + 冻结 VLA Policy 作为执行引擎。 评估数据集包括：RoboMemArena（26 个长周期任务）、LIBERO-Pro-Long（10 个多阶段任务的 5 种扰动版）和 RoboMME（16 个任务的 4 个认知记忆子集）。 与 Full Context、Direct Search‑Tool Retrieval、以及之前的 policy‑memory 与 preloaded‑memory 基线进行对比。结果显示：在 RoboMemArena 上，Task Success Rate 提升 5.4–11.6pp，累计成功率提升 7.7–9.5pp，规划延迟降低 41.2%–59.6%；在 RoboMME 上整体成功率提升约 4pp，特别在 Imitation 子集提升近 4×；在 LIBERO-Pro-Long 上保持与基线相当或略优，且上下文负担显著下降。 局限性：1）对遮挡情况的追踪仍有限，导致某些遮挡任务仍表现弱；2）依赖准确的事件分割与层次标注，若分割误差大可能影响检索效率；3）在短周期任务中优势不明显，主要优势体现在长周期、高延迟场景；4）需要额外的 Memory Driller 训练和调优，增加系统复杂度。

---

## 127. Chromatic Gibbs Sampling for Long-Range Data Assimilation

**arXiv ID:** 2612.07667 | [PDF](https://arxiv.org/pdf/2612.07667v1)

**作者:** Fanny Bodart `[一作]` (University of Liège), Gilles Louppe `[通讯]` (University of Liège)

**关键词:** `Machine Learning` `Diffusion model` `Score-based Model` `Stochastic Differential Equation` `Time Series` `Sequential` `Physics Related`

提出一种新的Gibbs Block Blanket Sampling（GiBBS）方法，用来将短时间窗口的局部扩散模型组合成长时间序列，保证采样收敛到完整轨迹的后验分布。 创新点在于：①将采样任务分解为块级Gibbs更新，利用Markov blanket实现局部但完整的条件采样；②采用周期性块偏移提升链的混合速度；③通过两色并行更新实现最大化并行性，克服传统自回归和一次性采样的顺序或信息传递不足问题。 核心技术包括：Gibbs采样与块级Markov blanket、扩散模型（score-based生成模型）以及条件扩散网络；并行半周期更新与周期性块偏移；在实验中使用了OU过程的解析扩散器、训练好的局部扩散网络。 实验数据集涵盖：1）一维Ornstein-Uhlenbeck过程；2）四阶非线性PDE Kuramoto–Sivashinsky（1D）；3）二维Kolmogorov Navier–Stokes流（256²格子，裁剪至64²）；以及相应的人工观测设置（稀疏/噪声观测）。 与自回归(AR)和一次性采样(All-at-Once, AAO)进行对比。GiBBS在CRPS、Skill、SSR等指标上均优于两种基线，尤其在观测稀疏或噪声较大的场景下，收敛速度更快、生成轨迹更连贯。实验表明，在只需16-64个循环时即可获得与真后验相当或更好的样本。 限制：①对学习的扩散模型与条件机制的误差不做理论上消除，只保证在模型近似下收敛；②需要手动设定循环次数，缺乏自动收敛判别；③计算量相较AR更大，尤其在高维或长时间窗口时仍显得昂贵；④尚未在全球气象预报等大规模真实系统上进行验证。

---

## 128. Unpaired Video-to-Point-Cloud Action Recognition via Topology-Guided Relational Alignment

**arXiv ID:** 2612.07132 | [PDF](https://arxiv.org/pdf/2612.07132v1)

**作者:** Zhongcheng Hong `[一作]` (Auckland University of Technology), Sira Yongchareon `[通讯]` (Auckland University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Transformer` `Video` `Point Cloud` `Multimodality`

设计了一种在训练阶段仅使用未配对的RGB视频辅助、测试阶段仅用点云的动作识别方法。 创新点在于通过构造视频类关系拓扑并与点云批量子图对齐，利用共享-私有视频分解得到可转移的动作判别信息，从而实现无配对的跨模态知识迁移。 采用视频特征投影、共享-私有分解、类原型记忆、Pearson相关性拓扑对齐以及标准的交叉熵、KL散度和重建损失等技术，点云编码器采用P4Transformer。 在NTU RGB+D、MM‑Fi和UTD‑MHAD三套多模态动作数据集上进行评估。 与仅用点云的基线、UML无配对方法以及四种同步RGB‑点云对齐的Paired方法对比，Topo‑RA在所有设置下均领先于基线并保持95–99％的Paired精度。 局限在于仍需共享动作标签，且对不同源、不同类别覆盖度的适应性及跨域迁移能力待进一步验证。

---

## 129. Algorithm-Hardware Co-Design on AMD ACAP for Ultrafast AI Inference for Particle Detectors

**arXiv ID:** 2612.06529 | [PDF](https://arxiv.org/pdf/2612.06529v1)

**作者:** Luka Lambrecht `[一作]` (Brown University), Peipei Zhou `[通讯]` (Brown University)

**关键词:** `Hardware Architecture` `Computational Efficiency` `Knowledge Distillation` `Tabular` `Physics Related`

提出了针对AMD Versal ACAP的 UltraFastAI 框架，实现全链路低延迟DNN推理，并完成了第一套基于AIE阵列的端到端Jet Tagger部署 核心创新包括：①使用512‑bit级联通信直接在AIE层间传递中间数据，显著降低跨层通信开销；②开发了精确的硬件开销感知性能模型，支持设计空间探索；③实现了支持MLP、DeepSets等非MM层（如Bias、ReLU、全局聚合）的完整硬件实现 技术栈涵盖：AIE‑ML编程模型、Cascade通信、DMA、内存层次、矩阵乘法与非MM内核、量化（INT8、INT4）、知识蒸馏、深度学习框架（PyTorch、TensorFlow）、Vitis/Vivado 2024.1、Python API 使用JetClass和ParT等高能物理数据集，包含约1.25亿仿真jets（10类），重点关注Hbb、Hcc与QCD类别 与HLS4ML、SSR、AIE4ML等现有ACAP/FPGA框架对比；在合成MLP和真实工作负载上，平均延迟比基线低1.7–18倍，最高可达12×；在Jet Tagging任务中，将延迟从12µs压缩至840ns，保持分类性能；背景抑制率约为Transformer模型的4–6倍，满足1µs延迟约束 局限包括：①当前只能部署支持INT8（或更低）并且不含Transformer/图神经网络等复杂结构的模型；②全局聚合层实现仍受限于AIE的通信拓扑；③对大规模模型的参数量和精度下降仍需进一步研究，难以完全匹配传统离线模型的性能

---

## 130. FinJev: A System One Model for Multi-Task Financial Risk Scoring

**arXiv ID:** 2612.07148 | [PDF](https://arxiv.org/pdf/2612.07148v1)

**作者:** Yaodong Yang `[一作]` (Southwestern University of Finance and Economics), Tianpei Yang `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Finance Related` `Classification` `Transformer` `Large Language Model` `Text` `Tabular` `Benchmark`

本文构建了一个统一的金融风险评分基准JeVFinBench，并在此基础上训练了一个多任务System One语言决策模型FinJev（改进后的Clef-Flash 9B），实现了对31个不同金融风险任务的概率预测与风险排序； 创新点在于：①将31个任务统一映射为案例+问题格式，形成统一的评估框架；②使用多任务LoRA微调单一LLM，并为二分类与序数标签设计专属损失（BCE、Brier、NLL、RPS、KL），实现跨任务的概率校准与排名提升；③在宏观ROC‑AUC、Recall@10等指标上显著优于现有通用与任务专用模型； 技术方法包括：System One typed decision接口；Clef‑Flash 9B LLM + LoRA适配器；多任务监督损失组合（BCE/Brier用于二分类，NLL/RPS用于序数标签，KL正则化）；概率校准评估（ECE、Brier、NLL）；宏观指标计算与召回预算评估； 使用的数据集：JeVFinBench（39,914测试案例，47,264问题）涵盖31个任务、5类风险、17子类；来源于贷款、卡、支付、公司、银行、保险等；额外的OOD任务包括法语摩托第三方责任保险和CardSim卡欺诈； 与Clef‑Flash 9B、27B通用决策模型（Qwen3.5、Clef、Perplexity Decider、WeMM‑JEV）以及任务特定的XGBoost、LightGBM、TabPFN v2进行对比。宏观ROC‑AUC从0.6449提升到0.7805（+13.6pp），Recall@10从22.5%提升到38.5%；在两个OOD任务Recall@10提升至15.9%和43%；相较于XGBoost等传统基线，宏观ROC‑AUC提升约2.98pp； 局限性包括：需在实际运营环境中进一步验证；模型可能在群体间产生不平等误差或对分布漂移过度自信；对特征映射差异的OOD任务仍有一定限制；基准仅覆盖31个任务，未涵盖所有金融风险场景；缺乏实时监管与人类监督机制。

---

## 131. From Dynamic Gating to Static Masks: Learned Channel Pruning for YOLO, Measured from Consumer GPUs to the Edge

**arXiv ID:** 2612.06692 | [PDF](https://arxiv.org/pdf/2612.06692v1)

**作者:** Hector Andres Acosta Pozo `[一作]` (Kyungpook National University), Soon Ki Jung `[通讯]` (Kyungpook National University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Autonomous Driving` `Computational Efficiency` `Convolutional Neural Network` `Image` `Video`

针对YOLOv6模型提出了一种基于每通道学习门控的静态通道裁剪方法，并将裁剪后的网络部署到不同硬件上进行评估。 创新点在于：①使用Taylor重要性估计初始化单个学习门；②在部署网络上直接训练门控，并通过预算约束逐步收缩；③将门控结果精确转化为可执行的稠密网络，并结合通道对齐与量化技巧实现几乎无精度损失的INT8推理。 技术包括：通道级门控（learned logits）、梯度噪声注入与直通梯度、预算惩罚、DepGraph依赖图剪枝、通道对齐（对齐到8或32）、Re-parameterized RepVGG、量化感知训练（QDQ）以及对比实验的TensorRT引擎构建。 使用的主要数据集为Pascal VOC（07+12）和固定摄像头数据集ROAD-SEC（多摄像头道路场景），并在VOC上训练、在ROAD-SEC上验证。 通过与全量模型、权重幅度剪枝以及动态门控模型对比，发现静态门控在VOC上可将MAC减少12%仅损失≈1.4 mAP；在Jetson TX2上可提升6–8%推理速度、减少约15%能耗；在Orin Nano上FP16时获得1.5–7%速度提升、INT8需对齐到32才能保持速度；动态门控因网络额外开销导致性能远逊。 主要限制包括：仅针对YOLOv6的三种官方宽度实验，未训练中间宽度；裁剪训练周期较短，缺乏多种随机种子验证；在DLA、不同TensorRT版本和更高分辨率输入上的评估有限；每摄像头静态门并未显著提升计算效率，且模型泛化到其他摄像头时性能下降。

---

## 132. AgentMixerBench: Characterizing Privacy-Utility Tradeoffs in Open-Ended Multi-Agent Ecosystems

**arXiv ID:** 2612.06945 | [PDF](https://arxiv.org/pdf/2612.06945v1)

**作者:** Jasper Burns `[一作]` (Stanford University), Aneesh Pappu `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

本文提出 AgentMixerBench 基准，用来评估在两位代理人开放式对话中，如何在发现互惠机会的同时平衡隐私泄露与实用性。 创新点在于：①构造“聚会”场景，让代理人需要在对话中主动决定何时披露私人事实；②引入“机会召回”与“无关披露”双重指标，系统量化隐私‑效用权衡；③揭示多代理隐私行为受模型、用户隐私偏好与对话伙伴影响的关系。 技术方法包括：利用 10 个 CIMemories 生成的合成角色档案，自动化创建 239 条机会；通过 14 种大型语言模型（Claude、GPT、Qwen、Muse Spark）模拟 3,509 场对话；采用 Claude Sonnet 5.5 评判机会匹配与事实披露；构建隐私‑效用曲线并测量模型可调性（steerability）和 Pareto‑最优集合。 数据集：CIMemories 合成人设（约 160 条事实/人），已手工验证的 239 条机会，生成的 3,509 条两人代理对话（每对话 20 轮）。 比较方法：对每个模型在三种隐私姿态（无偏好、隐私优先、效用优先）下，与相同或不同模型的伙伴对比；通过机会召回率与无关披露率的双指标绘制隐私‑效用曲线，计算平均召回差距、可调性比例及 Pareto‑最优点；结果显示：新一代模型提升不显著，规模更大模型效果更佳；隐私调节更有效，且隐私偏好与伙伴属性显著影响最终权衡。 局限性包括：仅使用十个合成人设；隐私偏好仅用单一优化提示；仅测试同一家族模型配对；无关披露被均等计数，未考虑事实重要性或接收方；未来需扩展人设、多样伙伴、加权隐私成本，并探索改进隐私‑效用平衡的干预策略。

---

## 133. CORE-DRAFT: Cost-Reward Modeling for Draft Length Routing in Batched Speculative Decoding

**arXiv ID:** 2612.06332 | [PDF](https://arxiv.org/pdf/2612.06332v1)

**作者:** Zezhen Ding `[一作]` (Hong Kong University of Science and Technology), Jiheng Zhang `[通讯]` (Hong Kong University of Science and Technology)

**通讯引用:** 1557 | [OpenAlex ID](https://openalex.org/A5004297494)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text`

本文提出一种在批量推理场景下的自回归语言模型投影长度动态调度框架CoRe-Draft； 创新点在于把投影长度选择视为批级成本‑收益最优化问题，结合延迟回归与前缀存活预测，在线求解分数规划以动态分配共享验证工作； 使用了线性延迟回归、位置式存活曲线的逻辑回归、Dinkelbach分数规划求解以及DFlash式草稿模型； 在8个推理/推断数据集（GSM8K、MATH500、HumanEval、MBPP、Alpaca、Dolly、OASST1、MT‑Bench）和四个目标模型（Llama3.1‑8B、Qwen3‑4B、Qwen3‑8B、Qwen3‑Coder‑30B‑A3B‑AWQ4）进行评测； 与固定长度草稿策略和标准解码进行对比，CoRe-Draft在批量32时平均提升12.2%–44.6%的吞吐量，且在不同批量规模下仍优于任何固定长度方案； 局限性包括仅考虑单轮验证迭代、需离线训练延迟和奖励估计、对内存占用影响考虑不足，以及未处理排队、预取等长期调度效应。

---

## 134. OwnPI: Your Own Principal Investigator

**arXiv ID:** 2612.06341 | [PDF](https://arxiv.org/pdf/2612.06341v1)

**作者:** Zhizhang Yuan `[一作]` (Zhejiang University), Yang Yang `[通讯]` (Zhejiang University)

**通讯引用:** 115360 | [OpenAlex ID](https://openalex.org/A5100397455)

**关键词:** `Artificial Intelligence` `Large Language Model` `Agentic AI` `Time Series` `Biomedical Data`

开发并验证了一个名为OwnPI的自主管理研究代理系统，支持从研究问题到论文产出全过程，并在神经语言解码案例中演示其工作。 将研究流程拆分为阶段化工作流、批判循环、研究管理和上下文组装等模块，结合层级知识库和Brainlib工具，形成可扩展的科研代理架构。 基于大语言模型的对话代理、子代理任务分解、持久化研究状态、执行记录、知识蒸馏的层级知识系统以及脑信号处理的Brainlib运行时。 使用自然对话 EEG/MEG 数据、受控句子阅读 EEG 与短语处理 MEG 数据，研究非侵入性脑信号中的语言信息。 对比声学、音位、词汇、上下文等多层语言描述在相同保留脑信号上的预测贡献，评估其时间、空间分布；实验显示不同描述共享与区分的预测信息，并能在联合时空模式下获得可重复的分布。 缺乏独立评估框架、知识资源更新成本高、跨领域扩展需额外接口，实验受限于数据量和模型精度。

---

## 135. Zero-Shot Brain-to-Image Retrieval

**arXiv ID:** 2612.07192 | [PDF](https://arxiv.org/pdf/2612.07192v1)

**作者:** Ester Riccardi `[一作]` (University of Trento), Paolo Rota `[通讯]` (University of Trento)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Representation Learning` `Knowledge Distillation` `Transformer` `Contrastive Learning` `Vision Language Model` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

提出了一种教师-学生知识蒸馏框架，用于零样本跨受试者的脑图像检索任务； 创新点在于利用功能定位图（fLoc）作为训练阶段的特权信息，将其知识蒸馏到仅依赖fMRI响应的学生模型，实现无需新受试者功能定位图的零样本检索； 采用了基于ViT的视觉编码器（DINOv3）、共享脑编码器、SoftCLIP对比损失、KL蒸馏损失，并使用3D脑表面投影将fMRI映射为二维平面； 主要数据集为7T NSD（8位受试者）和3T BOLD5000（4位受试者），包含COCO、SUN、ImageNet等自然图像； 与零样本重建方法ZEBRA以及少样本方法BrainCoDec等对比，实验显示在NSD上Top‑1/Top‑5检索准确率平均提升35.0%/39.4%，在BOLD5000上也分别提升约2–3%； 局限性包括对不同扫描仪和刺激仍存在跨域性能下降，以及需要在训练阶段收集fLoc数据，可能限制在资源有限环境中的应用。

---

## 136. Forecasting Global Ocean Eddies with Physics-Informed Deep Learning

**arXiv ID:** 2612.07085 | [PDF](https://arxiv.org/pdf/2612.07085v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 137. LC-Beating: An Online System for Beat and Downbeat Tracking using Latency-Controlled Mechanism

**arXiv ID:** 2612.07074 | [PDF](https://arxiv.org/pdf/2612.07074v1)

**作者:** Xinlu Liu `[一作]` (Fudan University), Wei Li `[通讯]` (Fudan University)

**关键词:** `Sound` `Recognition` `Convolutional Neural Network` `Transformer` `Audio` `Time Series` `Sequential`

提出一种基于低延迟控制的在线节拍与下拍跟踪系统LC-Beating 通过在多层稀疏卷积/自注意力网络中加入有限前向帧采样（Latency-Controlled机制），实现低延迟下可获得接近离线模型的性能 使用稀疏卷积网络（TCN）和稀疏自注意力网络（DSAN）作为骨干，配合自定义偏移卷积与裁剪式注意力实现LC机制；后处理采用简单峰值检测（SPF） 在六个常用音乐数据集（HJDB、Hainsworth、RWC‑Popular、Ballroom、Beatles、SMC）训练，并在未见的GTZAN上做验证 与之前的在线方法（IBT、BeatNet、Heydari）以及CRNN+SPF进行对比；LC‑TCN在beat F‑measure 84.33%、downbeat 57.23%，延迟0.47 s，RTF仅0.0012，显著优于前者并逼近离线模型 低延迟（≤0.1 s）下效果提升不明显；DSAN在极低延迟时性能仍低于TCN；需进一步探索在保持高精度的同时进一步压缩延迟

---

## 138. An Efficient Python Implementation of the Truncated Davidson Method for Ground- and Excited-State CI Calculations

**arXiv ID:** 2612.07465 | [PDF](https://arxiv.org/pdf/2612.07465v1)

**作者:** Anna van Elst `[一作]` (IBM Research), Matteo Manica `[通讯]` (IBM Research)

**关键词:** `Mathematical Software` `Computational Efficiency` `Physics Related`

实现了纯 Python 的截断 Davidson 算法，并将其扩展到多根激发态计算，能够在不存储完整 Hamiltonian 或密集向量的情况下求解大规模 CI 空间的基态和激发态能量。 创新点在于：① 利用自适应截断子空间和预处理残差避免了全矩阵向量乘；② 通过哈希表与稀疏向量存储以及按位掩码快速更新对角元，实现低内存和高并行度；③ 将 Davidson 的多根通用化，结合根跟踪算法实现激发态收敛。 核心技术包括：Numba 多线程 JIT 编译、哈希表和稀疏向量两种表示、Löwdin 正交化处理广义特征问题、基于 Slater–Condon 规则的对角元与矩阵元按需计算、预排序的两电子积分以加速残差生成。 使用了三类数据集：111 个 CI 维度≤10⁸ 的分子（用于与 PySCF 比较），521 个 CI 维度≤10¹⁵ 的分子（与 DICE/SHCI 比较），以及来自 IBM 量子硬件 SqDRIFT 电路的子空间（≤10⁷ 结点）用于验证量子生成子空间中的性能。 通过与 PySCF Davidson、ARPACK（Lanczos）和 DICE（SHCI）在同一组 Hamiltonian 上做基准：在 CI 维度>10⁶ 时截断 Davidson 速度提升约 10 倍；在 10⁷–10⁸ 维度时是最快的；在 10⁹–10¹¹ 维度与 DICE 相当，>10¹¹ 时 DICE 更快但能量更低；整体保持化学精度（<1.6 mHa）并显著降低内存占用。 局限性包括：对极大 CI 空间仍受单机内存和共享内存并行的限制；需要进一步实现 C++ 后端和分布式 MPI 并行；在高度簇化或近似能级的体系中收敛可能受限，且需要更细致的根跟踪与预处理参数调优。

---

## 139. Beyond Source Records: Benchmarking Memory Control in LLM Agents

**arXiv ID:** 2612.06827 | [PDF](https://arxiv.org/pdf/2612.06827v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 140. MeterPrint: Black-Box LLM Identification via Token-Usage Side Channels

**arXiv ID:** 2612.06667 | [PDF](https://arxiv.org/pdf/2612.06667v1)

**作者:** Jiankai Jin `[一作]` (360 AI Security Lab), Quanchen Zou `[通讯]` (360 AI Security Lab)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

提出了一种黑盒LLM版本识别方法，利用提示侧token计数的语言指纹与五个辅助证据渠道进行精确版本判定。 创新点在于把供应商计费的提示token比率作为稳定的身份侧通道，并通过对BPE tokenizer的训练实验揭示该比率与训练语料语言比例的关联。 使用了prompt‑side token计数、BPE tokenizer训练、五种辅助证据（知识准确度、模型元信息、推理深度、API行为、使用行为）以及条件逻辑回归分类器和监控脚本。 数据集包含56个真实商业端点（覆盖11个LLM家族、42个版本）与27个留出端点，探测文本为固定英文段落及其中文翻译。 与LLMmap、KBF、One Token等基线对比，准确率分别为98.2%/96.3%，而所用API token数仅为基线的七分之一，且误差均保持在同一LLM家族内。 局限在于闭合世界假设、依赖已知版本的参考端点、样本量限制导致误差率波动，以及对双计费/隐藏计费的供应商识别无效。

---

## 141. Learning to Catch a Rocket Booster with Residual Reinforcement Learning

**arXiv ID:** 2612.06528 | [PDF](https://arxiv.org/pdf/2612.06528v1)

**作者:** Tanay Kumar `[一作]` (Texas A&M University), Priyank Dubey `[通讯]` (Texas A&M University)

**关键词:** `Robotics` `Reinforcement Learning` `Robotic Intelligence` `Time Series` `Sequential` `Benchmark`

提出塔式加力舱捕捉任务的单一连续控制框架，构建MuJoCo基准，并通过残差强化学习提升捕捉成功率。 ① 把加力舱飞行与抓捕臂旋转、伸展联合建模为同一控制问题；② 发现降低决策频率并加入残差策略可让PPO突破高维稀疏奖励难题；③ 通过控制衰减量化残差贡献。 使用MuJoCo仿真、Proximal Policy Optimization (PPO)、残差策略学习、行为克隆暖启动、动作重复（10 Hz）、潜在奖励塑造与混合训练曲线。 仅采用随机初始状态分布（无噪声），在MuJoCo中生成评估轨迹；使用四个训练种子（共3 M决策）和1000条评估轨迹。 与单独的级联控制器、从零开始的PPO、行为克隆、50 Hz残差PPO、10 Hz残差PPO等方法比较；10 Hz残差PPO平均捕捉率65.2%（四种种子），最佳73%；相对控制器提升约7–15%；从零PPO未能捕捉。 仅在无噪声、无风、无参数不确定的理想仿真环境中测试；未评估鲁棒性与真实硬件的可迁移性；基线仅为自研级联控制器；未完全拆分决策频率与残差效果的影响。

---

## 142. Rank-Adaptive Bayesian Tensor Decomposition via Row-Wise Approximate Message Passing

**arXiv ID:** 2612.07427 | [PDF](https://arxiv.org/pdf/2612.07427v1)

**作者:** Bingyang Cheng `[一作]` (University of Hong Kong), Yik-Chung WU `[通讯]` (University of Hong Kong)

**关键词:** `Machine Learning` `Image` `Tabular` `Benchmark`

提出了一种基于行级近似消息传递的贝叶斯CP分解完成算法CP‑RAMP，能够同时学习噪声方差与有效秩。 创新点包括：针对非对称CP的行级AMP与Onsager修正；联合EM学习噪声与共享ARD精度；通过能量阈值剪枝实现秩自适应；以及在密集观测下将状态演化与复制对称极值对应。 采用的技术有：近似消息传递（AMP）、期望最大化（EM）、高斯ARD先验、状态演化（SE）与复制（RS）分析。 使用的数据集包括：合成张量、广州交通速率张量、七幅基准图像（用于修复）以及MovieLens100K用户-电影评分矩阵。 与变分贝叶斯FBCP、CP-ALS、TC-AMP、Bayes-AMP、PCPD‑GH等基线进行比较；CP‑RAMP在保持相同重建精度（NRMSE）的前提下，迭代次数、壁钟时间显著更少，并能实现有效秩恢复。 局限性包括：仅针对高斯噪声、SE分析依赖稠密观测与匹配超参数、Onsager修正近似（仅对角线）导致理论与实际略有偏差、对非高斯通道与模型不匹配的收敛性尚未严格证明。

---

## 143. Neuro-Symbolic Out-of-Distribution Detection via Scene Graph Reasoning

**arXiv ID:** 2612.07247 | [PDF](https://arxiv.org/pdf/2612.07247v1)

**作者:** Konstantin Kirchheim `[一作]` (Otto von Guericke University Magdeburg), Frank Ortmeier `[通讯]` (Otto von Guericke University Magdeburg)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Large Language Model` `Image` `Graph`

提出基于场景图推理的神经符号式OOD检测框架SGR，将图像映射为对象及其属性与关系的逻辑结构，并通过MLN对结构满足度进行评分 创新点在于使用可解释的、自动生成的逻辑约束集合进行OOD判断，且不需额外概念检测器，且利用LLM引导的多目标进化搜索高效探索约束空间 核心技术包括Grounding DINO开放式对象检测、谓词分类器、Markov Logic Network概率约束推理、LLM提议+NSGA‑II进化搜索、分数融合等 在RIVAL10、CUB‑200、Celeb‑A三大结构化数据集上进行评估，并与多种神经OOD基线（ViM、MAHA、NCI等）比较 实验表明SGR在结构规律性强的数据集上FPR95显著低于所有基线，结合ViM后几乎达到或超过最佳神经方法，且在Celeb‑A旋转等几何扰动上表现尤为突出 局限在于对结构不规则或异构场景（如RIVAL10、COCO）约束表达能力有限，且当前仅使用几何关系谓词，未来需要引入更丰富的语义谓词和鲁棒性提升

---

## 144. Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor

**arXiv ID:** 2612.07364 | [PDF](https://arxiv.org/pdf/2612.07364v1)

**作者:** Haibo Feng `[一作]` (Southern University of Science and Technology), Shiqi Yu `[通讯]` (Southern University of Science and Technology)

**关键词:** `Computation and Language` `Generation` `Transformer` `Diffusion model` `Mixture of Experts` `Large Language Model` `Text`

本文识别并量化了在将自回归（AR）预训练检查点迁移到块扩散（BD）模型时出现的“sink drift”结构失效，并提出ReAnchor方案，通过保留首个标记的自注意力行来修复注意力路由； 创新点在于引入单一锚点（singleton‑anchor）概念，即通过在块扩散注意力掩码中仅保留一个自注意力行，重建AR模型中的首位注意力分布，从而实现结构角色兼容； 采用了注意力掩码修改、固定权重诊断、持续预训练、稀疏门控变换（MoE）以及滑动窗口/全注意力混合等技术； 使用的实验数据包括Ling（16B稀疏-MoE）检查点、Qwen3系列模型，并在MMLU、GPQA、MBPP、GSM8K、IFEval、RULER‑16K等标准语言理解与生成基准上评估； 通过在相同训练脚本下对比标准BD、SinkBias、Gate和ReAnchor（@0、@4）等方案，ReAnchor在所有六个主要指标上均优于标准BD，平均分提升约2.1点，RULER‑16K提升约1.3点，并在混合注意力和不同锚点位置上亦表现出稳健优势； 局限性包括：仅关注首位锚点的修复，未探索其他潜在sink；实验仅覆盖部分模型规模和任务，缺乏对长上下文或更大模型的验证；ReAnchor需要手动调整掩码，可能不适用于所有结构或动态注意力机制。

---

## 145. ReLPO: Resolution-Lifted Policy Optimization for RL Post-Training of Autoregressive--Diffusion Language Models

**arXiv ID:** 2612.06768 | [PDF](https://arxiv.org/pdf/2612.06768v1)

**作者:** Junde Wu `[一作]` (University of Oxford), Min Xu `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Transformer` `Diffusion model` `Large Language Model` `Text`

对自回归–扩散混合语言模型进行后训练，利用终端验证奖励学习一个“Resolution‑Lifted Outcome Value (RLOV)”潜在值，并将其用于同时优化连续潜在细化和离散词元化决策，提出ReLPO方法。 创新点在于：① 引入了自然的“完成纤维”分层结构，将生成过程视为从宽松到收束的解空间；② 通过RLOV将稀疏的终端奖励提升到部分已解析状态，构建软贝尔曼递归；③ 采用单一共享潜在值驱动两种决策（细化与词元化），实现互相耦合的KL正则化改进。 核心技术包括：自回归–扩散混合生成框架、KL正则化控制（Exponential Tilting）、软贝尔曼递归、价值网络潜在学习、以及基于参考策略的离散/连续策略更新。 使用了8个公开数学与代码推理基准：GSM8K、MATH、AIME 2024、GPQA、HumanEval、MBPP、SWE‑Bench Verified、SWE‑Context，训练数据为约41K个可验证问题，测试集覆盖这些任务。 与8种RL后训练基线（GRPO、TraDo、ESPO、d1、WD1、StableDRL、SPG、J‑GRPO）以及SFT对照进行比较。ReLPO在共享Evo backbone上整体平均提升从52.5%到59.7%，在所有8个基准上均优于基线，特别是稀疏奖励任务如AIME 2024（+10点）和SWE类任务（+3–4点）。 主要局限包括：① 需要大量rollout样本（≈2B token）和高算力；② 依赖参考策略的质量与覆盖率，若参考无法探索到高奖励轨迹则RLOV学习受限；③ 对极端稀疏奖励仍有偏差，且对生成长度和token化方式的泛化尚未充分验证。

---

## 146. ExAbs-JEPA: Learning Execution-Aware Abstractions for Hierarchical World Models

**arXiv ID:** 2612.07358 | [PDF](https://arxiv.org/pdf/2612.07358v1)

**作者:** Junhao Chen `[一作]` (Guangdong Laboratory of Artificial Intelligence and Digital Economy), Richard Yu `[通讯]` (Carleton University)

**关键词:** `Machine Learning` `Robotic Intelligence` `Representation Learning` `World Model` `Reinforcement Learning` `Contrastive Learning` `Image` `Time Series`

结合执行反馈的层次世界模型，学习可达性模型 AM 和基于效果的本地控制 PETAL，实现高层规划与低层控制的一致性。 ① 将可达性概率模型用于在线分段和规划；② 通过 PETAL 将高层请求转化为相对效果空间，使本地搜索关注实际变化；③ 三阶段训练使高层与执行器匹配。 共享潜在空间的层次世界模型、离散时间生存模型的 AM、效果表示学习与对齐的 PETAL、CEM/MPPI 搜索等技术。 七个模拟任务（Maze、Two-room、Counterflow、Reach‑Wall、PushT、Cube、Button‑Window/Drawer）以及 AgileX PiPER 机器人的三项图像目标任务。 与传统层次模型（HWM）、平面模型和轨迹监督的 Hi‑LeWM 进行对比，ExAbs 在所有模拟任务中提升成功率（如 Maze 难路由从 77.5% 提升到 90%，Button‑Window 从 0% 提升到 21.7%），在机器人实验中也显著提升成功率。 受限于单摄像头视角、对预算设定敏感、效果表示对极复杂动态的适应性有限，未来需引入多视角或更复杂的控制器。

---

## 147. Tight Sublinear Bounds for Euclidean MST Estimation

**arXiv ID:** 2612.07251 | [PDF](https://arxiv.org/pdf/2612.07251v1)

**作者:** Amer Krivošija `[一作]` (TU Dortmund), Ioannis Psarros `[通讯]` (Athena Research Center)

**关键词:** `Computational Geometry`

研究在离散欧氏空间中，利用子线性数目的空间查询（包括范围计数和随机采样）来估计给定点集的最小生成树（MST）权重。 提出一种基于分层四叉树枚举与位置/点采样的三段式算法，突破传统的 √n 查询壁垒，实现了 n^(d‑1)/(2d‑1) 的查询复杂度，并给出与之匹配的下界；同时通过随机停机估计和代理组件等技术显著降低了查询次数。 核心技术包括：欧氏 MST 的积分表达式、离散化尺度、四叉树分层枚举、位置采样与点采样、代理组件与随机停机估计、以及基于模运算的低信息量下界构造。 实验与分析均在离散格点 [Δ]^d 上进行，点集由理论构造得到（如均匀分布在格子或特殊构造的“便宜/昂贵”小立方体中）。 相较于先前的 O(√n) 上界，本文在所有常数维 d≥2 下实现了 O(n^(d‑1)/(2d‑1)) 的查询上界，并且证明了相同量级的下界，表明算法在 n 维度上已达到最优；在 d=2 时，算法取得了 O(n^1/3) 的查询量，正好匹配已知下界。 限制包括：仍存在多项式对数因子、对维度 d 的隐式指数开销、以及对逼近误差 ε 的依赖尚未最优；如何进一步降低 ε 相关的查询复杂度以及在更高维度下的常数因子仍是未解决的问题。

---

## 148. Does a Learned Divider Pay? An Audit of Neural Divide-and-Conquer for Large-Scale Combinatorial Optimisation

**arXiv ID:** 2612.07425 | [PDF](https://arxiv.org/pdf/2612.07425v1)

**作者:** Viktor Mihaylov `[一作]` (University of Oxford), Victor-Alexandru Darvariu `[通讯]` (University of Sheffield)

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Reinforcement Learning` `Graph`

系统评估了 Unified Divide-and-Conquer 中的学习式划分器与传统启发式方法在大规模组合优化任务中的性能差异。 首次提出将学习式划分器的效果与启发式基准和参考解隔离，并引入 headroom 比例来量化划分器提升空间。 使用 UDC 框架、12 层边门控图神经网络、REINFORCE 训练、以及 LKH‑3、PyVRP、KaMIS 等基准求解器。 在 TSP、CVRP（均匀点/几何图）和 MIS（Erdős–Rényi 与随机几何图）规模从 500 到 10000 的实例上进行实验。 通过多次采样 (α) 与循环迭代 (r) 的 best‑of‑α 比例评估，将结果与启发式划分器和参考解对比，发现启发式划分器在大规模问题上往往匹配或优于学习式划分器，循环迭代才是主要性能提升来源。 学习式划分器难以利用规模增大带来的 headroom，且在极大实例上的改进有限，缺乏对更复杂交互结构问题的验证。

---

## 149. EventGS-SLAM: Event-Guided RGB-D Gaussian Splatting SLAM under Motion Blur and Low Illumination

**arXiv ID:** 2612.06921 | [PDF](https://arxiv.org/pdf/2612.06921v1)

**作者:** Tianchen Deng `[一作]` (Shanghai Jiao Tong University), Jingchuan Wang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Simultaneous Localization and Mapping` `Pose Estimation` `Depth Estimation` `Transformer` `Gaussian Splatting` `Image` `Video` `Multimodality` `Time Series`

提出了 EventGS‑SLAM，一种利用事件相机补偿运动模糊和低照度条件下的 RGB‑D 高斯斑点 SLAM 系统； 创新点包括：①基于事件的潜在亮度重建与亮度/色度分离的高斯映射；②事件引导的学习式跟踪网络与像素级高斯姿态优化；③姿势图优化后重新搜索循环闭合并在子地图内部进行姿势引导的高斯参数微调； 主要技术包括事件‑图像重建网络（改进的 eSL‑Net）、基于 MASt3R 的跨视角跟踪网络、3D 高斯斑点渲染、基于图优化的全局一致性、时间表面（TS）约束； 使用了 Blur Replica、DEV‑Indoors、以及包含事件、RGB‑D 和 LiDAR 的自采集 11 条室内序列数据集； 与 iMAP、NICE‑SLAM、Co‑SLAM、ESLAM、MonoGS、SplaTAM、LoopSplat、EN‑SLAM、MASt3R‑SLAM 等基线相比，在运动模糊和低照度场景下均显著降低 ATE（平均从 4.47 cm 降至 2.07 cm），提升 PSNR/SSIM 并降低 LPIPS；几何重建在准确度、完整度和深度误差上也优于现有方法； 局限性：在纹理稀疏、运动范围大或光照变化剧烈的 corridor 场景仍存在较大漂移；需要额外的事件训练和适配，适应性受限；计算量相对较大，实时性能待进一步优化。

---

## 150. Foundation Modeling for Payment Intelligence

**arXiv ID:** 2612.06555 | [PDF](https://arxiv.org/pdf/2612.06555v1)

**作者:** Yuehan Qin `[一作]` (University of Southern California), Yiwei Cai `[通讯]` (Visa Research)

**关键词:** `Artificial Intelligence` `Finance Related` `Anomaly Detection` `Representation Learning` `Retrieval` `Transformer` `Graph Neural Network` `Large Language Model` `Auto Encoder` `Contrastive Learning` `Retrieval-Augmented Generation` `Graph` `Tabular` `Time Series` `Text` `Multimodality` `Review/Survey Paper`

综述了截至2026年11月的支付交易基础模型（PTFMs）研究，构建了统一的Data–Model–Task框架，对交易数据类型、模型架构（交易原生Transformer、LLM、图网络、自编码器等）、下游任务及挑战进行系统整理，提出开放研究方向。 创新点在于：①提出从数据层面（表格、序列、文本、图、多模态）到模型层面（结构层次、字段感知、时序感知、连续/离散编码、对比学习、多模态融合）的完整层级化分析；②将不同模型类型按“原生交易”与“LLM适配”两大范式进行对照；③系统梳理预训练目标与下游迁移策略，形成一套可复用的评价与对比视角。 采用的技术包括：大规模Transformer预训练（BERT/AutoRegressive/Masked/Contrastive）、图神经网络（GCN/SAGE/GAT/多关系/动态图/Graph Transformer）、多模态融合（文本-结构对齐、文档理解、检索增强）、自动编码器与变分自动编码器、以及参数高效微调/知识蒸馏等。 使用的数据主要来自公开银行与支付机构的交易日志、欺诈检测数据集、反洗钱案例、以及生成的合成交易与图谱；涵盖结构化表格、行为序列、文本说明、账单/收据、以及交易网络图等多种模态。 该论文不进行原始实验，而是汇总并对比已有工作：在欺诈检测、风险评估、用户行为建模、交易表示学习等任务中，原生交易Transformer与图网络往往表现领先，LLM+检索方案在解释性与多步骤推理上具优势；对比分析揭示不同预训练目标、分层编码和对比学习对性能与可迁移性的影响。 局限性包括：①缺乏统一公开基准与可复现实验，导致跨论文比较带来偏差；②对隐私与合规性的讨论停留在理论层面，未给出实用策略；③对动态图与实时更新机制的深入分析不足，未完全覆盖实时支付场景；④文献覆盖截止到2026年11月，后续快速迭代的新模型与方法尚未纳入。

---

## 151. Where Did the Stability-Plasticity Dilemma Go? Rethinking Continual CLIP Benchmarks

**arXiv ID:** 2612.07648 | [PDF](https://arxiv.org/pdf/2612.07648v1)

**作者:** Yasser Benigmim `[一作]` (Inria), Karteek Alahari `[通讯]` (Inria)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Transformer` `Vision Language Model` `Image`

本文指出现有的开放域连续学习（ODCL）基准难度低，提出了简单基线RouteDumb以及基于路由与特征差距的新评估指标，并构建了六个挑战性数据集来重新检验稳定-可塑性两难； 创新点在于发现路由任务占据主导地位，提出无训练参数、仅使用CLIP零样本、线性探针与LDA路由的极简基线；引入路由差距与特征差距两项指标以量化数据集难度；并基于这些指标设计更具挑战性的ODCL/CIL基准； 主要技术包括CLIP预训练模型的冻结特征、每任务线性探针、线性判别分析（LDA）路由、联合微调作为对照，以及在不同任务序列中评估Last/Avg/Transfer等指标； 使用的主要数据集为现有11个ODCL基准数据集以及新构建的六个集合：EgoObjects、ScanNet++、VISOR、FathomNet、BIOSCAN-5M与fMoW‑Sentinel；所有实验均以CLIP ViT‑B/16为骨干； 与公开方法相比，RouteDumb在当前ODCL基准上取得最高的Last/Avg成绩；在新基准上所有方法均低于联合微调，最优方法是对图像编码器进行适配的方案； 局限性包括：新基准的难度随预训练数据变化而变化，当前指标依赖于CLIP的分布；当新预训练模型覆盖更广时，路由与特征差距可能减小；此外，零样本性能在远离预训练分布的类上仍受限。

---

## 152. How Large Language Models Can Autonomously Perform Decision Analysis: Where the Boundary Lies, on a Classical Influence Diagram

**arXiv ID:** 2612.06327 | [PDF](https://arxiv.org/pdf/2612.06327v1)

**作者:** Rakshitha Ireddi `[一作]` (Amazon), Ross D. Shachter `[通讯]` (Stanford University)

**通讯引用:** 6035 | [OpenAlex ID](https://openalex.org/A5022164605)

**关键词:** `Artificial Intelligence` `Optimization` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Graph`

评估大语言模型在决策分析中的能力，重点研究在油田野生动物影响图（Oil Wildcatter）问题上的直接推理、代码生成和问题表述三个层面。 创新点：①揭示结构化输出schema顺序缺陷导致的“先答后推”错误；②系统分类多种跨步整合失败机制和数值不稳定（条件数极大）现象；③提出模型决定计算、代码执行、独立验证的三步设计原则，强调在计算外部检查模型推理的正确性。 使用技术：结构化输出（schema ordering）、链式思维提示、程序辅助推理（写Python代码并执行）、影响图求解与贝叶斯推理、EVPI/EVSI、条件数分析、自动化单元测试与回归检查。 数据集：油田野生动物影响图；三种小型两阶段决策问题（油井、医疗诊断、产品发布、制造检查），每个问题设置不同陷阱；实验规模 N=8（大多数实验）或 N=5（代码生成实验）。 比较方法与性能：对七个模型（GPT‑4o、GPT‑5.5、GPT‑5.4、GPT‑5.4‑mini、Claude Sonnet 5、Gemini 2.5 Pro、DeepSeek v3.1）进行多维度评测——直接回答 vs 写程序 vs 生成完整求解器 vs 问题表述。结果显示：写程序将严格正确率从 39 % 提升至 82 %，最强模型在所有任务中实现 100 % 正确率；弱模型的错误主要集中在规范化、结构判断与数值不稳定上。 局限性：仅研究单一问题族，样本量相对较小；实验设计在一定程度上针对测试集进行微调；仅评估两类效用函数（指数、幂-log）；未与人类专家基准对比；所有结果基于 2026‑09 版本模型，未来模型改进可能改变结论。

---

## 153. Code-As-Policy Towards Agentic Generative Intelligence

**arXiv ID:** 2612.06940 | [PDF](https://arxiv.org/pdf/2612.06940v1)

**作者:** Chengzu Li `[一作]`, Sercan O Arik `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Diffusion model` `Agentic AI` `Image` `Video` `Text`

提出 Code-as-Policy (CAP) 框架，利用可执行代码生成结构草图以引导视觉生成模型完成从零到图像的生成和基于引用的编辑任务；并将该框架扩展到视频生成。 创新点：将结构推理与像素合成解耦，通过可执行脚本提供精确的空间约束；构建多路路由、验证与修复机制，在单通量调用下大幅提升严格准确率；在多路并行生成与选择中实现最佳候选；将框架反向用于轨迹蒸馏以实现无标注的体态视频生成。 核心技术：多模态大语言模型 (MLLM) 用于代码生成、路由与验证；Python 沙箱执行与 2D/3D 草图渲染；视觉检验器 (VLM) 对草图和结果进行空间一致性校验；draft-conditioned 视觉生成器（如 Stable Diffusion）；并行候选生成与最佳选择；逆向轨迹蒸馏训练视频生成器。 使用的数据集：R2I-Bench、IGenBench、UniREditBench、RISEBench（图像生成与编辑基准）；ReVidgen（视频生成基准）；Open-Weights 视觉生成模型与视频生成模型（如 VACE、RoVid）。 性能对比：单通量 CAP 在四个基准上宏观严格准确率平均提升约 7%（相较于文本规划），best‑of‑3 CAP 在多路并行生成中超越传统多次像素反射和三路并行文本采样；在视频上通过草图微调将归一化分数从 0.305 提升至 0.618（+100%），motion 相关性从 0.191 提升至 0.507。 局限性：代码模型在空间定位与美学细节上仍易出现误差；视觉检验器校准不一，可能过度放宽或严格；迭代修复容易陷入局部死循环；开放权重生成器缺乏对草图的先验，导致风格泄漏；整体框架依赖多组件协同，实际部署仍需改进场景表示与视觉反馈。

---

## 154. One-Step LSTM Beam Prediction for Vehicular mmWave Links Using SUMO Mobility Traces

**arXiv ID:** 2612.06838 | [PDF](https://arxiv.org/pdf/2612.06838v1)

**作者:** Md Aadnan Farha `[一作]` (Ohio State University), Ting Zhu `[通讯]` (Ohio State University)

**关键词:** `Artificial Intelligence` `Autonomous Driving` `Recurrent Neural Network` `Supervised Fine-Tuning` `Time Series` `Sequential`

在SUMO生成的车辆轨迹上，使用一阶LSTM模型根据10秒间隔的移动观测预测下一时刻的mmWave发射波束。 将LSTM与简单的运动估计（常速外推）及上一次波束重用做对比，证明运动历史能提升预测准确率，但在一秒预测窗内常速外推仍优于LSTM。 采用单层64单元的LSTM编码器、线性分类器以及基于几何代码簿的波束标注方法，并使用交叉熵损失训练。 使用SUMO仿真得到的车辆轨迹（182辆车、每秒一次采样），将轨迹标注为32方向几何波束标签。 对held‑out车辆进行测试，LSTM达86.2% top‑1准确率和105.4 Mbps平均吞吐；常速外推达93%准确率和113.3 Mbps；相对周期性扫频（5–40 s）时，LSTM性能略高（+1.2 Mbps）。 主要限制在于：使用几何波束标签忽略真实射线与阻塞效应，移动数据是理想化的（无GPS误差、噪声），且未考虑多模态感知、实时推理延迟与隐私泄露等实际部署挑战。

---

## 155. Lower Bounds and Linear-Time Dichotomies for Conjunctive Queries with Functional Dependencies and Partition Constraints

**arXiv ID:** 2612.07381 | [PDF](https://arxiv.org/pdf/2612.07381v1)

**作者:** Kyle Deeds `[一作]` (Boston University), Vaishali Surianarayanan `[通讯]` (Yale University)

**关键词:** `Databases`

本文研究在满足函数依赖（FDs）或分区约束（PCs）的数据库中，判定并高效枚举包含输出变量的连接查询（CQ）及其加权扩展（SPQ）的线性时间复杂度与常数延迟条件。 创新点包括提出 FD‑respecting 超图团嵌入技术，将其与细粒度复杂性假设相结合，得到完整的线性时间枚举二分理论；同时将该框架推广到 PC 约束与通用半环（如最小权值、计数）情形，提供对任意算法的下界。 核心技术为 FD‑respecting 超图团嵌入与分区约束“拆包”方法，结合 YYYakakis 算法、分区划分与 Cheater’s Lemma 处理重复输出，以及细粒度复杂性（k‑Clique、k‑Hyperclique）假设的归约。 本研究为纯理论分析，无实验或具体数据集；所有结论均基于抽象模型和假设。 与已有方法相比，本文给出在满足 FD/PC 的情形下实现 O(1) 延迟、O(|D|) 预处理的完整判定准则；当满足 FD‑free‑connex/PC‑free‑connex 时可达线性时间；若不满足，则在细粒度假设下证明任何算法至少需要超线性时间。 主要局限：下界仅在细粒度复杂性假设（如 k‑Clique、k‑Hyperclique）下成立；对非满查询或非组合算法的下界尚未完全覆盖；PC‑free‑connex 判定的多项式时间算法尚未给出。

---

## 156. TraceDx: Criticality-Weighted Atomic Facts as a Training Signal for Sequential Clinical Diagnosis

**arXiv ID:** 2612.07046 | [PDF](https://arxiv.org/pdf/2612.07046v1)

**作者:** Jiayi Li `[一作]` (Northwestern University), Bradly C. Stadie `[通讯]` (Northwestern University)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Biomedical Data` `Electronic Health Records`

研发了TraceDx框架，利用强化学习在无预定义动作与诊断标签的开放式临床模拟器中训练诊断代理，使其在逐步获取证据时获得奖励。 创新点在于将临床记录拆分为原子事实并按诊断重要性赋分，构造基于事实级重要性召回的轨迹奖励，鼓励代理优先收集决定性证据，而非仅追求终点正确率。 采用离线事实原子化与重要性打分、基于REINFORCE+GRPO的策略优化、LLM驱动的无约束临床模拟器以及LLM评估与评分。 使用MIMIC-CDM（常见腹部疾病）和罕见消化系统疾病公开案例集作为实验数据集。 与多款前沿闭源LLM及基线模型在相同模拟器交互中对比，TraceDx训练后的开源模型在诊断准确率上达到或超过大部分前沿模型，提升约4.5–5.4个百分点。 局限性包括依赖LLM评分的诊断重要性，可能存在评审偏差；事实提取与评分噪声影响奖励；在信息极度稠密的记录中难以精准区分高低重要性；且仍未完全模拟真实临床交互的复杂性。

---

## 157. FedRACE-P: Risk-Calibrated Personalized Federated Learning for Credit Risk under Heterogeneous Bank Portfolios

**arXiv ID:** 2612.06331 | [PDF](https://arxiv.org/pdf/2612.06331v1)

**作者:** Zhaoen Qu `[一作]` (Tianjin University), Lei Zhang `[通讯]` (Beijing Jiaotong University)

**通讯引用:** 41236 | [OpenAlex ID](https://openalex.org/A5100434028)

**关键词:** `Machine Learning` `Federated Learning` `Finance Related` `Tabular`

提出并实现了一种针对跨机构信用风险的个性化联邦学习框架FedRACE-P，融合风险校准、尾部学习、受限聚合、近端个性化和单调校准等技术，提升了银行在不同组合下的PD预测质量与尾部风险控制。 创新点在于将曝光加权的CVaR尾部正则化、Brier校准与受限风险聚合相结合，并在联邦学习中引入可解释的诊断加权机制与局部单调概率校准，既保持排名，又改善概率尺度与高曝光错失成本。 采用了MSE/二元交叉熵联合损失、Brier正则、曝光加权CVaR、受限权重聚合、近端个人化优化、单调温度校准与阈值选择，并使用FedAvg、FedProx、SCAFFOLD等基线进行比较。 在三个公开信用基准（German Credit、Taiwan Credit Card、Give Me Some Credit）以及216,782条美国SBA 7(a)贷款的自然机构划分数据集上进行实验，使用了曝光代理如信用额度、债务服务比率等。 与FedAvg、FedProx、FedAvg-FT等基线在AUROC、AUPRC、ECE、ES90等指标上对比，FedRACE-P在SBA的实时外部验证中相对FedAvg-FT提升AUPRC 0.02、AUROC 0.0056，并在校准与尾部风险指标上显著优于对照组。 局限性包括使用曝光代理而非真实EAD/LGD、对真实多机构实时部署的验证有限、模型对不同监管场景的适用性未充分测试，以及对极端少量样本机构的稳定性尚未证明。

---

## 158. When Does Model Space Strip Nuisance Information? A Feasibility Theory and Closed-Form Mechanisms for Fault Diagnosis

**arXiv ID:** 2612.06701 | [PDF](https://arxiv.org/pdf/2612.06701v1)

**作者:** Ao Chen `[一作]` (China University of Mining and Technology), Pengpeng Chen `[通讯]` (China University of Mining and Technology)

**关键词:** `Machine Learning` `Anomaly Detection` `Time Series` `Benchmark`

在无标签的机器振动数据中，提出了一套基于模型空间几何的可行性理论与闭式检测/分型机制，只利用健康数据即可完成故障检测与分型。 创新点包括：①三维可行性诊断（横向位移、类角度分离、条件可观测性）能预判子任务可行性；②在无标签条件下给出闭式残差检测统计量与物理锚定分型方案；③证明了阈值校准的单位级最小误差下界。 技术方法：闭式AR+Hilbert包络模型空间、白化协方差、轨道投影、非中心χ²检测；物理锚定分型利用贝尔频率、边带能量平均；层次共形预测用于阈值校准。 使用四个公开基准：Paderborn bearing、CWRU机床、XJTU‑SY 失效运行、三相感应电机。 与经典统计方法（W1幅度、量化分位数）、深度单类学习（DeepOD、SLAD、USAD）及2024预训练模型（Chronos‑T5）对比；在所有基准上，闭式方法的AUROC与最强基线相当或更好，同时计算成本低得多（闭式拟合耗时0.01‑0.04 s，窗口提取3.5 ms）。 局限性：仅适用于加性条件/单元效应且窗口内平稳；分型需已知或测量转速与轴承几何；对缺乏物理锚点的故障类型（如笼型）效果有限；阈值校准仍需经验或层次共形预测。

---

## 159. Where Sight Ends, Silence Begins: CLEG, an Evidence-Sufficiency Discriminator for Vision-Language Models

**arXiv ID:** 2612.07039 | [PDF](https://arxiv.org/pdf/2612.07039v1)

**作者:** Yuxuan Hu `[一作]` (Aerospace Information Research Institute, Chinese Academy of Sciences), Shaohua Wang `[通讯]` (Aerospace Information Research Institute, Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Explainability and Interpretability` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Vision Language Model` `Image` `Multimodality` `Benchmark` `Agriculture Related`

提出 CLEG 框架，在空间命题 VQA 中通过 ClaimZoom 锁定局部视图、ACWS 统计多环视野证据，并在冻结的 VLM 后置一条单向门控，实现在缺乏足够局部视觉证据时自动回退为 UNK 以避免错误答案。 创新点在于将答案生成与证据审核解耦，使用非对称的正负证据条件（正例需可见正向见证，负例需完整视野），以及通过单向门控实现可审计、可调节的“知情否认”，并通过单时态蒸馏实现无预事件图像、无地图的轻量化部署。 技术手段包括：冻结的 Qwen3‑VL‑8B/InternVL3.5‑8B VLM、基于图像裁剪的 ClaimZoom、基于先验图层检索的 ACWS 多环候选统计、HistGBDT 证据评分与阈值门控、以及 PCA‑降维后的单时态蒸馏学生模型。 使用数据集：SpaceNet‑8（德国、路与建筑）、xBD（SoCal、Dev、Harvey、Matthew 等灾害事件）、SpaceNet‑8 Louisiana、LoveDA、Midwest Flooding、Palu Tsunami 等，覆盖多种灾害场景与不同卫星分辨率。 与传统方法（答案置信度、像素规则、RECAP、EVICT、ReCoVERR、Conformal 风险控制）对比，CLEG 在 80% 覆盖率下将答案 BAcc 提升至 0.9575，错误率降至 4.39%，相较基线提升 2.7% BAcc、约 43% 错误率下降，跨模型、跨数据集和跨灾害的零样本迁移表现优异。 局限性包括：完整 CLEG‑A 仍需预事件图像和先验地图；在极端遮蔽或大尺度候选分布时覆盖率下降；门控阈值需在特定数据上微调，且对非标准地图投影或缺失标签的适应性尚待验证。

---

## 160. Group-regularized Adaptive Structured Pruning

**arXiv ID:** 2612.06744 | [PDF](https://arxiv.org/pdf/2612.06744v1)

**作者:** Leandro Palma `[一作]` (University of Pennsylvania), René Vidal `[通讯]` (University of Pennsylvania)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Image`

本文提出一种基于组稀疏正则化的自适应结构剪枝方法（GRASP），实现了在多种语言、视觉模型及任务上高压缩率与低性能损失。 创新点：① 结合Transformer两层变换的尺度不变性，联合正则化第一层行/偏置与第二层列，形成更合适的剪枝组；② 引入基于目标稀疏度的自适应正则化强度调度，消除对正则化超参数的手动调参；③ 在语言、视觉等多领域实验中证明该方法可与甚至超越现有贪婪剪枝SOTA。 技术手段：混合 ℓ1/ℓ2 正则化 + 近端梯度（ProxSSI）优化；自适应 λ 调度；使用 Adam/AdamW 进行训练；对 Transformer 的 MLP、QK、OV 子模块定义剪枝组；在卷积网络中亦可直接使用。 数据集：SQuAD、PIQA、HellaSwag、WinoGrande、ARC-e/c、C4、Wikitext2、Alpaca、Penn Treebank、COCO、ImageNet‑1K 等多任务数据集。 评估方式：与 ProxSSI、OTO、AdaHSPG+ 等近端梯度剪枝方法以及贪婪 saliency 剪枝方法（SliceGPT、PruneNet）进行对比；在 BERT SQuAD 上实现 10‑30% 稀疏度并保持 ≥85% F1；Llama2‑7B 在零样本推理上 22% 稀疏度仅下降 4.8%；ViTPose‑Base 30% 稀疏度仅 0.9% AP 降低；DeiT‑Base 70% 稀疏度可达 3.3× FLOPs 提升、Top‑1 仅下降 6.5%。 局限性：仍需一定训练步骤才能达到目标稀疏度（尤其是大型 LLM）；对 λ 调度的 α、T 参数虽鲁棒但在极端超大模型或极低稀疏度下效果待进一步验证；目前主要聚焦 Transformer/ViT 结构，卷积网络实验尚有限。

---

## 161. Beyond Motion Priors: Adversarial Force Priors for Generalizable Humanoid Parkour

**arXiv ID:** 2612.07133 | [PDF](https://arxiv.org/pdf/2612.07133v1)

**作者:** Haizhou Wang `[一作]` (Hong Kong University of Science and Technology), Chencheng Dong `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Convolutional Neural Network` `Reinforcement Learning` `Time Series`

利用单一人类示范训练一个基于对抗力先验的视觉运动策略，实现全身机器人障碍物跨越。 创新地将全身接触力和加速度信息加入对抗先验，形成力感知对抗先验（AFP），并与运动先验 AMP 结合。 对抗强化学习、FiLM 条件判别器、MuJoCo 仿真、深度CNN编码、PPO 优化。 仅使用一段重定向的障碍跨越演示、步行、倒退与站立数据；在 MJLab 仿真和 A3 Ultra 机器人上测试。 与 Hiking、OmniRetarget、PHP 等方法对比；在模拟中 100% 成功，在硬件 20 次试验中 95% 成功。 仅依赖单一示范，难以覆盖更复杂障碍或多样化环境；对力测量无感知，仅通过仿真得到接触力。

---

## 162. Recurrent and Exact Formulas for Bhattacharyya Parameters of Coordinate Channels of a Polar Code Constructed over a Memoryless BSC

**arXiv ID:** 2612.07288 | [PDF](https://arxiv.org/pdf/2612.07288v1)

**作者:** Sergey Kolesnikov `[一作]` (Siberian Federal University), Vladimir Leontiev `[通讯]`

**关键词:** `Information Theory` `Computational Efficiency`

本文研究了在 Arikan 基核上构造的极化码中，二进制对称无记忆信道（BSC）坐标通道的 Bhattacharyya 参数的递推与精确计算方法，提出了可避免指数级加法的递推公式，并给出了两类在特定坐标位置上只需 O(N) 次加法的短精确公式； 创新点在于（1）导出了将不同长度极化码坐标通道的 Bhattacharyya 参数通过一次递推关联的公式，递推时所需的信道错误概率会变化；（2）构造了可加基底，使得子空间的 Hamming 权函数近似可加，从而能够用多项式公式精确计算参数；（3）给出了两系列坐标通道（i=2^m±1）的闭式或短式公式，极大简化了计算复杂度； 主要技术包括组合计数（对向量的 Hamming 权进行枚举）、递推公式推导、子空间基底构造（可加基底）、对 Bhattacharyya 参数的多项式展开以及对根号下多项式的对称性分析； 本文为理论研究，不涉及实验数据集；所有结果均基于严格的数学证明； 与传统需要 2^{2N} 次加法计算 Bhattacharyya 参数的直接公式相比，本文的递推公式和短式公式将计算复杂度降至 O(N) 或更低；作者通过示例（i=2^m±1）展示了具体计算步骤，证明了其在极大 N 下的可行性； 局限性在于（1）仅针对 BSC 与 Arikan 基核的极化码，无法直接推广到非对称信道或更高阶核；（2）虽然复杂度显著降低，但仍需要对特定坐标通道进行基底构造，非通用性较强；（3）未给出实验验证，仅有理论证明。

---

## 163. Loop2Vec: Depth-Recurrent LLMs as Reasoning Retrievers

**arXiv ID:** 2612.07682 | [PDF](https://arxiv.org/pdf/2612.07682v1)

**作者:** Jakob Sturm `[一作]` (Technical University of Munich), Georg Groh `[通讯]` (Technical University of Munich)

**关键词:** `Computation and Language` `Retrieval` `Representation Learning` `Knowledge Distillation` `Transformer` `Recurrent Neural Network` `Large Language Model` `Contrastive Learning` `Text`

研究将深度递归LLM转换为密集检索器，提出Loop2Vec方法并通过对比学习和推理轨迹蒸馏实现检索性能提升。 将循环层的多次迭代替代传统连续思考令牌作为隐式推理计算；首次验证预训练循环LLM在检索任务中能保留循环特性并提升性能；通过蒸馏推理轨迹到循环通道进一步提升效果。 LLM2Embed转换、InfoNCE对比学习、推理轨迹蒸馏、循环LLM（Ouro、Huginn、HRM、Recurrent‑Llama）与传统LLM（Qwen、LaSER）对比训练。 ReasonEmbed合成检索样例（81.7k），Bright 12个领域评测数据。 在Bright上以nDCG@10评估，Ouro‑1.4B在与LaSER 4B/8B同规模对比下，内存占用更低、性能相当；循环LLM预训练时保留循环显著提升检索分数。 实验仅覆盖少数循环LLM，单跑实验缺乏多样性；未充分验证后续添加循环或蒸馏对不同模型的普适性；推理轨迹与显式扩展交互机制仍待深入分析。

---

## 164. Do Execution Profiles Help LLMs Optimize Code? A Controlled Study with Open-Weight Models

**arXiv ID:** 2612.06881 | [PDF](https://arxiv.org/pdf/2612.06881v1)

**作者:** Nafis Tahmid `[一作]` (Bangladesh University of Engineering and Technology), Rifat Shahriyar `[通讯]` (Bangladesh University of Engineering and Technology)

**关键词:** `Software Engineering` `AI Code Assistant` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本研究开发了一个基准和评估框架，系统地检验在Python代码优化中，执行剖面（Profiling）和执行反馈（Execution Feedback）对大型语言模型（LLM）产生的代码改写效果的影响。 创新点在于将剖面信息与执行反馈分离，使用相同的模型调用预算比较两种优化策略；同时区分可见热点与隐藏热点、单一问题与多问题工作负载，揭示剖面在迭代优化中的作用与反馈在提升正确率上的价值。 技术包括：Python性能剖面工具 Scalene、六种公开权重LLM（Gemma‑4、Muse Glimmer、Qwen3.8、gpt‑oss、Devstral、GLM‑4.7‑Flash），Ollama 推理、离散采样、LLM‑prompt 设计、独立采样与自我修正循环（Self‑Refine）、统计检验（unbiased pass@k、95%置信区间、Bootstrap）。 数据集为20个独立的Python函数工作负载（12 单问题+8 多问题），其中8个隐藏热点、12个可见热点，包含三种输入规模（S、M、L）。每个函数配有人工设计的输入生成器和边缘案例，确保严谨的正确性验证。 比较方法：在每个模型/工作负载/剖面条件下收集12次独立样本和3次6步反馈循环，计算 pass@k（正确率）和 best‑of‑k（最快正确改写速度）。实验显示：在独立采样中，剖面对速度无显著提升；在反馈循环中，剖面使隐藏热点速度提升约1.20×；执行反馈将正确率提升约11个百分点，但未显著改善速度；单问题工作负载获得更高速度提升（最高 83×），多问题工作负载较低（约 4×）。 局限性包括：基准仅涵盖20个小函数，难以推广到大型程序；仅评估了六个公开权重模型，缺乏更大/更高精度模型的验证；剖面信息仅在迭代循环中刷新，未单独验证刷新效益；数据集偏向熟悉的经典任务，可能影响模型表现；严格的正确性校验可能导致误报或漏报。

---

## 165. RealityGraph: Semantic Scene Graphs with Rich Object Relationships in Augmented Reality

**arXiv ID:** 2612.06614 | [PDF](https://arxiv.org/pdf/2612.06614v1)

**作者:** Michael Pabst `[一作]` (University of Stuttgart), Dieter Schmalstieg `[通讯]` (Graz University of Technology)

**关键词:** `Human-Computer Interaction` `Object Detection` `Segmentation` `Retrieval` `Graph Neural Network` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Chain-of-Thought` `Vision Language Model` `Agentic AI` `Image` `Point Cloud` `Graph` `Multimodality`

提出了一套基于语义场景图（SSG）的增强现实（AR）框架，利用SSG与多模态大型语言模型（MLLM）构建智能用户界面代理，并实现了在房间规模环境下的空间搜索、导航、计数、设备控制与多房间搜索等多种交互任务。 创新点在于：①将拓扑关系与语义关系统一编码进SSG，既支持LLM推理又可直接在AR中可视化；②引入人机协作的AR内编辑（authoring）工具，使得用户能实时纠正SSG中的错误；③通过LLM的链式思维和函数调用，实现了对复杂语义查询的高效回答；④在多任务场景下系统化评估了SSG对任务表现和用户体验的提升。 主要技术包括：开源RGB‑D 语义检测（YOLO_World）、分割（SAM 3）、视觉特征提取（CLIP）、LLM（GPT‑4o、GPT‑5.1、Llama‑4 Maverick）与 Agent‑Router、Unity‑Meta XR SDK、服务器端 Flask、OpenRouter 等。 使用的数据集有：Replica（3D开放词汇语义分割）、ScanRefer、NR3D/SR3D+（3D目标定位/物体检索）、FunGraph3D（关系推理）以及自行构建的两间实验室（Seminar、Meeting）进行用户实验。 在技术评测中：在 Replica 上实现 mAcc 43.47%/F‑mIoU 55.28%，超过现有最佳 BBQ 42.76%/44.53%；在 NR3D/SR3D+ 与 ScanRefer 上，A@0.25、A@0.5 均显著高于 BBQ；在检索任务中，SSG（含拓扑+语义边）相较于无边节点或纯 MLLM 基线提升了约 20–30% 的检索准确率；在用户研究中，带边缘的 node+edge 情况在任务完成时间、NASA‑TLX 工作量、召回率和 F1 上均优于 node‑only，显示了关系可视化和推理对人类性能的正向影响。 局限性：①当前 SS生成仅一次性完成，缺乏实时动态更新与变换检测；②受 LLM 上下文窗口限制，难以处理大规模或复杂场景；③实验样本主要为年轻计算机背景用户，泛化性待验证；④在视觉可视化中，边缘数量过多仍易导致信息过载；⑤未将关系推理与可视化效果分别拆解评估；⑥对移动、遮挡和动态交互的鲁棒性尚未充分测试。

---

## 166. Generalist VLMs Are (Almost) Natural Earth Observers

**arXiv ID:** 2612.06651 | [PDF](https://arxiv.org/pdf/2612.06651v1)

**作者:** Niccolo Avogaro `[一作]` (IBM Research), Mattia Rigotti `[通讯]` (IBM Research)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Image` `Multimodality` `Agriculture Related`

本文通过将多光谱、SAR等非RGB遥感波段重投影为RGB视图，研究其在现成视觉语言模型（Qwen3‑VL）中的效果，比较了自定义专用编码器与RGB重投影的性能，并在百万级指令微调和少量标注的下游任务中进行评估。 创新点在于证明在遥感任务中无需专门设计编码器，只需将多波段数据转换为RGB即可匹配或超越专用编码器，并揭示百万样本适配器在跨域上不转移但可作为快速初始化。 采用了Qwen3‑VL视觉语言模型、LoRA微调、RGB重投影技术以及四种学习型编码器（DINOv3‑Web、DINOv3‑Sat、TerraMind、early fusion），并结合百万级指令训练与few‑shot微调。 使用的数据集包括三大指令集EarthDial、EarthGPT、BigEarthNet.txt（约10M指令）及其28个评估轨道；下游六个任务包括QuakeSet、Kuro Siwo、ForestNet、LandCoverNet、STARCOP、EuroSAT。 在28个评估轨道上，RGB重投影在多数轨道上优于自定义编码器；在few‑shot场景下，128样本即可达到全数据表现的96%，并能超过单任务TerraMind；跨域适配器在零样本时表现低于基线，但作为warm‑start可提升9–34分。 局限性包括仅在单一训练跑中评估，未公开的预训练数据可能包含测试集；重投影会丢失绝对辐射信息；自定义编码器仅在单一配置下测试，缺少对对齐阶段或双塔设计的进一步探究。

---

## 167. StaDy: Factorizing the World into Static and Dynamic via Likelihood Matching

**arXiv ID:** 2612.07632 | [PDF](https://arxiv.org/pdf/2612.07632v1)

**作者:** Frank Fundel `[一作]` (LMU Munich), Björn Ommer `[通讯]` (LMU Munich)

**关键词:** `Machine Learning` `Recognition` `Representation Learning` `Auto Encoder` `Flow-based Model` `Optical Flow` `Contrastive Learning` `Video` `Benchmark`

本文针对视觉动力学学习中的latent action模型出现的目标泄漏问题，提出了一种基于marginal invariance的likelihood‑matching正则化方法，使得潜在向量只保留运动信息而抑制目标外观信息； 创新点在于利用潜在‑无条件预测差异的软正则化，将decoder的潜在仅预测误差作为“隐式判别器”，从而在不再强行限制潜在维度的前提下实现隐式去耦合，并证明在大容量潜在空间下仍能保持低泄漏； 核心技术包括流匹配（flow‑matching）解码器、逆动力学编码器、无条件参考分支、classifier‑free dropout、stop‑gradient 处理以及DINOv2特征提取； 实验使用了三类数据集：构造的可解耦运动与外观的toy数据集、CelebV‑HQ人脸视频、以及自研的互联网多场景视频（包含Koala等），并在SSv2、Jester、FineGym99、Diving48等公开基准上进行下游动作识别评测； 与传统的低维latent action模型（LAM）、β‑VAE、VQ‑VAE、数据增强等方法比较，实验表明该正则化方法在维度扩大时保持了较低的外观泄漏、较高的运动保真度与受体身份保持度，并在各类动作识别基准上显著提升准确率； 局限性包括：正则化强度λ需要经验调参，过强会抑制有价值的目标相关动力学；实验主要聚焦于视觉视频，尚未在更复杂或非视觉域中验证；最终泄漏率虽低，但并未完全消除。

---

## 168. Annealed Particle Consensus for Multimodal Motion Planning

**arXiv ID:** 2612.07001 | [PDF](https://arxiv.org/pdf/2612.07001v1)

**作者:** Mizuho Aoki `[一作]` (National Institute of Advanced Industrial Science and Technology), Masashi Yokozuka `[通讯]` (National Institute of Advanced Industrial Science and Technology)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Robotic Intelligence` `Time Series`

提出一种融合多模态探索与单模态精炼的采样式MPC框架——Annealed Particle Consensus (APC)，在每个控制周期内通过平衡粒子间的共识与分散来实现对控制序列空间的高效搜索； 创新点在于：1）将DIAL-MPC的annealing与SVGD的多粒子推导统一起来，形成可连续调节多模态与单模态搜索的单一框架；2）引入了“repulsion tempering”与“local consensus”机制，在保持多模式多样性的同时，允许同一模式内的粒子聚合，从而避免粒子群过度分散； 使用技术包括：采样式MPC（MPPI、DIAL-MPC）、Stein Variational Gradient Descent (SVGD)、矩阵SVGD、Consensus-Based Optimization (CBO)、GPU并行仿真、Catmull–Rom样条控制参数化； 实验数据集涵盖：①仿真导航任务——单车与四轮独立转向车辆在静态与动态障碍物场景下；②仿真四足行走任务——Go2机器人在不平地形上跟踪随机参考运动；③真实世界实验——4WIDS车辆在有动态障碍（移动机器人与行人）的环境中导航； 对比方法包括MPPI、DIAL-MPC、SV-MPPI、SV-DIAL；评估指标有：综合得分（Score）、达标率、碰撞时段比例、成功率和计算时间。结果显示，APC在所有任务中均表现出色，尤其在四足行走任务中获得最高得分和成功率；在导航任务中相较于SV-DIAL，APC在动态障碍场景下提升了约10-15%的得分；真实世界实验证明APC在25 Hz控制频率下仍保持3.3 ms/步的实时性能； 局限性包括：1）需要针对不同任务调优超参数（如κ、α、γ），缺乏自动化在线自适应机制；2）依赖大量采样和GPU并行计算，计算资源较高；3）在极高维或极快动态系统中，粒子数量有限时仍可能出现探索不足；4）对极端非凸或多峰成本景观的鲁棒性尚待进一步验证。

---

## 169. GroundTeX: From Tagged PDF Compilation to Faithful Training Data for Document Parsing

**arXiv ID:** 2612.07483 | [PDF](https://arxiv.org/pdf/2612.07483v1)

**作者:** Pius Horn `[一作]` (Offenburg University), Janis Keuper `[通讯]` (Offenburg University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Large Language Model` `Supervised Fine-Tuning` `Text` `Image` `Benchmark`

提出 GroundTeX，利用 LaTeX 原生 PDF 标记直接提取页面级训练标注，构建 1.2M 页的文档解析数据集。 将页面级标注从重建改为直接从结构树提取，实现无渲染、无 OCR 的高质量标注，并首次发布 GroundTeX‑Bench 评测基准。 使用 LuaLaTeX 编译并启用 PDF 标记，解析结构树与 MCID 提取文本、公式 LaTeX 与表格 HTML；采用 LLM 进行标注质量评估。 基于 CC‑许可的 arXiv 论文（2023‑24）生成 1.2M 页数据，并在 GroundTeX‑Bench、olmOCR‑Bench、OmniDocBench 与 pdf‑parse‑bench 进行评测。 与 Nougat、DocGenome、NVpdftex、LaTeX Rainbow 四条流水线对比，GroundTeX 标注误差率低 7‑26 倍；在 Fine‑tune 实验中仅 50k 页即优于其他 250k 或 912k 集合，模型在 ODB、olmOCR‑Bench 等基准上表现最佳。 覆盖率仅约 14%（受限于 LaTeX 包对标签支持不足）；标注仍有少量错误（公式编号缺失、空格问题、页眉页脚等）；图像仅得到边界框，需单独处理。

---

## 170. Exploring The Industry Transition To Post-Quantum Cryptography

**arXiv ID:** 2612.07544 | [PDF](https://arxiv.org/pdf/2612.07544v1)

**作者:** Ivana Singr Trummová `[一作]` (Czech Technical University in Prague), Jonas Hielscher `[通讯]` (CISPA Helmholtz Center for Information Security)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Text`

通过对20名跨国IT安全专家进行半结构化访谈，并采用主题分析法，系统研究了企业从传统公钥密码向后量子密码（PQC）迁移的过程、动机、障碍与收益。 首次在组织层面呈现PQC迁移的真实经验，识别关键驱动因素、障碍、误解，并提出“加密敏捷冠军”概念以及针对组织、监管者和教育者的可操作建议。 质性研究方法——访谈、文本转录与Braun & Clarke主题分析。 20份访谈记录与转录文本（无公开数据集）。 研究不涉及性能测评，而是通过对访谈数据的主题归纳进行比较，呈现定性发现。 样本偏向已参与PQC的组织，性别分布失衡（19男1女），受访者主要来自北美与欧洲，缺乏定量评估，研究结果难以直接推广至其他地区或规模更小/不同的组织。

---

## 171. Improving Adversarial Transferability in Vision-Language Models through Controlled Deformation

**arXiv ID:** 2612.06935 | [PDF](https://arxiv.org/pdf/2612.06935v1)

**作者:** Chong-zhi Gao `[一作]` (Guangzhou University), Ligang Zheng `[通讯]` (Guangzhou University)

**关键词:** `Computer Vision and Pattern Recognition` `Adversarial Attack` `Retrieval` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

提出了一种利用强度可控局部仿射扭曲（ICLAW）与轨迹混合对比学习相结合的可迁移视觉-语言对抗攻击方法ICLA-CA 创新点在于：1）提出了低差异高边际（LDHM）条件解释变形强度与攻击成功率的权衡；2）设计了可直接控制变形幅度的ICLAW模块；3）将ICLAW与轨迹混合和对比优化融合，显著提升跨模型与跨任务的攻击成功率 使用了局部仿射变形、轨迹混合（trajectory mixing）、对比损失（positive–negative contrastive）、Momentum‑FGSM梯度更新、文本词替换与BERT‑Attack、以及标准的图像/文本嵌入相似度度量 在 Flickr30K、MSCOCO、RefCOCO+ 等视觉‑文本检索基准以及 BLIP 生成式图像字幕、视觉定位任务上进行实验，并对大型视觉‑语言模型（如 CLIP、ALBEF 等）进行跨任务迁移评估 与现有基线（SADCA、HQA‑VLAttack、DRA 等）对比，ICLA-CA 在三大检索任务的平均黑盒 ASR@1 取得 20–30% 的提升，并在跨任务和大型模型迁移中同样表现出显著的性能提升 局限性包括：① 需要手动设置或通过经验选择最佳变形强度 ρ；② 主要验证在特定 VLP 架构上，可能对极端或未见模型的迁移效果不完全可靠；③ 计算成本较高，尤其是多视图混合与变形操作导致的 GPU 负载

---

## 172. Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text

**arXiv ID:** 2612.07618 | [PDF](https://arxiv.org/pdf/2612.07618v1)

**作者:** Yao Wang `[一作]` (University of Chinese Academy of Sciences), Kun Gao `[通讯]` (Zhongguancun Academy)

**关键词:** `Computation and Language` `Generation` `Transformer` `Large Language Model` `Text`

本文提出了一种名为Transition-Regularized Unit Attention (TRUA) 的框架，用于在文本上执行多步推理，显式建模文本单元的目标条件转移分布，并通过路径或证据标签进行正则化； 创新点在于将中间单元选择转化为可训练的转移分布，并在单层两分支注意力核心中分离聚合与目标驱动选择，使得模型在不依赖图或证明结构的前提下实现对推理过程的显式监督； 核心技术包括基于Transformer的双分支注意力（聚合分支和选择分支）、轻量级任务适配器、目标条件选择矩阵、以及路径/证据标签的转移正则化损失； 实验使用了三大基准：Entity-Path（HotpotQA-entity-path）、Proposition-Reasoning（ProofWriter OWA和RuleTaker），并结合四种预训练编码器（BERT、RoBERTa、DeBERTa-v3、ModernBERT）； 与基线方法（Vanilla Fine‑Tuning、答案仅监督的DAT和匹配内容注意力）相比，TRUA在长度外推、干扰稳健性、选择对齐以及完整支持覆盖率等指标上显著提升，尤其在长链推理任务中提升约5.7–19.6个百分点； 限制包括依赖手工标注的任务适配器与元数据标签、对单元抽取的自动化探索不足、以及在大规模稠密单元上计算成本高、对开放域推理的适用性待验证。

---

## 173. Cryptanalytic Extraction of Deeper Quantized Neural Networks Beyond float64

**arXiv ID:** 2612.07540 | [PDF](https://arxiv.org/pdf/2612.07540v1)

**作者:** Mathis Ayma `[一作]` (CSEM), Giulio Masinelli `[通讯]` (CSEM)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Tabular`

对在 Edge 设备上使用 4/8 位量化权重、32/16 位激活（ReLU/ReLU6）的全连接网络，提出一种端到端的密码分析模型提取方法，能够在有限精度的黑盒查询下恢复网络参数。 创新点包括：① 在有限精度（低精度激活）下使用二阶差分仅检测边界而不定位；② 将量化权重映射到整数格点，利用整数框架在噪声影响下精确解码权重；③ 针对不可恢复（dead）坐标实施离线暴力搜索并通过 witness 优化一次性检验；④ 对于更深层网络引入“空间剔除”，放弃部分输入空间以继续提取。 主要技术手段：二阶差分检测、整数框架转换、线性方程组求解与整数最小二乘、逐坐标暴力搜索、Wald 的序贯概率比检验、witness 优化与在线/离线计算分离。 实验使用自定义的 200 样本双高斯类二分类数据集（scikit‑learn 生成），输入空间为 [-10,10]^{d0}，并在多种网络架构（如 128‑64^×2‑16‑1、256‑64^×3‑1、256‑128‑64‑32‑16‑1 等）上进行训练。 与以往只在 64 位浮点、软输出上可行的提取相比，本工作在 32/16 位激活下同样成功；在 8‑bit 权重网络上实现了 2^21.5–2^23.7 次查询，功能相等度达到 1.0（或 0.983），攻击耗时 9–38 小时（假设 100 qps），显著提升了深度网络的可提取性。 局限性：仅针对小型全连接 ReLU/ReLU6 网络；需要软输出（非硬标签）且已知网络结构与量化位宽；对卷积网络、其他激活函数或更高维输入空间的可扩展性尚未验证；查询成本仍较高，且对深层网络的不可恢复权重需剔除相应输入区域。

---

## 174. GaitDiffusion: Diffusion-based Gait Generation Conditioned on Parkinson's Severity

**arXiv ID:** 2612.07329 | [PDF](https://arxiv.org/pdf/2612.07329v1)

**作者:** Damián Benasco `[一作]` (Spanish National Research Council), Pablo Lanillos `[通讯]` (Spanish National Research Council)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Time Series` `Sequential` `Mesh` `Biomedical Data`

本文提出一种基于连续潜在扩散模型的全身PD步态生成方法，可根据UPDRS评分合成不同严重度的步态。 创新点在于将1D卷积VAE与Diffusion Transformer相结合，并在潜在空间直接引入ROM监督，实现连续且可微的生物力学约束。 采用的技术包括1D卷积VAE、Diffusion Transformer（AdaLN-Zero）、classifier-free guidance、ROM损失、动态时间规整等。 实验使用CARE-PD四队列（共86训练+24测试）以及PD-GaM（22训练+8测试）的SMPL/HumanML3D步态数据。 与GAITGen等基线相比，GaitDiffusion在ROM、DTW、AVE、AAMD、ASMD等指标上表现相近或更优，生成的步态在严重度分类上的准确率达84.4%。 主要局限在于严重度UPDRS3样本不足导致覆盖率低、模型对极端病情的生成效果有限，以及对个体特征的适配能力尚待提升。

---

## 175. CABLE: Calibrating Cascaded Binary Verification for Zero-Shot Image Classification

**arXiv ID:** 2612.07359 | [PDF](https://arxiv.org/pdf/2612.07359v1)

**作者:** Tianrui Wang `[一作]` (University of Electronic Science and Technology of China), Bing Zeng `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Video`

提出CABLE框架，通过无监督的类级二元验证校准，改进零样本图像分类精度。 创新点在于使用级联YES/NO日志比率映射到每个候选类的选择概率，校准各二元任务的尺度差异，并将校准结果与CLIP匹配概率融合。 技术组合包括CLIP用于候选筛选、Qwen2.5‑VL/Qwen3‑VL进行级联二元验证、带偏差约束的二元逻辑回归实现类级校准，以及最终的概率融合。 实验使用八个主流视觉识别基准，包括ImageNet、CUB、Cars、UCF101及其它细粒度、场景、动作识别数据集。 与SCAN、CascadeVLM、G2D、Frolic、AWT等方法对比，CABLE在所有八个数据集的平均精度提升约1.3个百分点，并在不同模型组合和视觉域上保持一致优异性能。 局限性包括：校准需要足量的无标签验证记录，对极少出现的类校准效果有限；依赖VLM的生成质量，若VLM产生噪声或偏好不稳定，可能影响最终分类结果。

---

## 176. What's in a Name? How Placeholder Entities Inflate Measured Privacy in Language Models

**arXiv ID:** 2612.07332 | [PDF](https://arxiv.org/pdf/2612.07332v1)

**作者:** Mayank Saxena `[一作]` `[通讯]`, Mayank Saxena

**关键词:** `Computation and Language` `Safty and Privacy` `Benchmark` `Transformer` `Large Language Model` `Text`

对两个隐私基准（ConfAIde 与 PrivacyLens）的240个情境进行实验，比较真实姓名、占位符以及另一组真实姓名对语言模型泄露隐私行为的影响。 发现仅更换为占位符会显著提高模型的隐私保护率，而非真实姓名的替换不产生此效应，首次将实体命名视为实验变量。 使用四个公开参数量 7–9B 的开源模型（Qwen2.5-7B、Llama-3.1-8B、Mistral-7B、Gemma-2-9B），并用 Claude Sonnet 5.5 自动评判。 使用 ConfAIde（120个故事）和 PrivacyLens（120个助理任务）两套基准情境，共 240 例。 在占位符版本下，平均提升了约 10–12 个百分点的隐私保护率，且提升在不同模型和故事格式中表现不一；相较于测试样式提示，提升约为三分之一。 局限包括仅测试两套英文基准、四个 7–9B 模型、单一评判者、缺乏多样性命名方案以及未验证更大/封闭模型的泛化。

---

## 177. AquaCSI: Water Conductivity from a Phone and a Commodity Wi-Fi Access Point

**arXiv ID:** 2612.06978 | [PDF](https://arxiv.org/pdf/2612.06978v1)

**作者:** Ishtiaque Ahmed Showmik `[一作]` (Ohio State University), Kannan Srinivasan `[通讯]` (Ohio State University)

**关键词:** `Emerging Technologies` `Anomaly Detection` `Time Series`

通过在智能手机上放置水样，并利用已有Wi‑Fi接入点的ACK CSI（无需手机支持）实现对水中离子浓度（TDS/电导率）的非接触式测量，从而在没有专用传感器的环境中提供早期盐水入侵或污染的警报。 ①发现单次读取无法识别TDS，需在同一位置使用双参考溶液消除辐射模式影响；②利用接入点测量ACK的CSI，避免手机端CSI依赖；③在非固定布置下实现准确测量，并通过座椅检查和误差预算实现可靠决策；④可在不同房间、不同手机、不同容器下无训练即可使用。 Wi‑Fi CSI、近场吸收理论、双参考校准、位置（座椅）检查、步进噪声预算、误差传播分析、TDS与温度计标定。 实验数据集包括：三间室内场景（M1、O2、L3）共计约2,148次CSI录制；自然水样（湖水、河水、地下水、海水稀释）；Null block（重新安放、时间漂移）；四款智能手机（Pixel 5、Pixel 7、iPhone 13 Pro Max、iPhone 14）；不同容器尺寸、填充量、温度；不同放置位置与信道配置。 与空手机、单参考、携带敏感度、随机森林等基线方法比较，平均绝对误差（MAE）在三间房间内为0.33 g L⁻¹（≈0.69 mS cm⁻¹），在不同手机/房间组合中MAE为0.34 g L⁻¹；所有阈值（1、3、5、7、10 g L⁻¹）检测均无误判；在自然水样中能准确标记咸水/淡水。误差受步进噪声、参考不准确和温度漂移影响，整体误差约1 g L⁻¹以内。 需使用相同容器、相同填充量和相同温度；对天然水的化学成分变化不易适应；对1 g L淡水阈值区间需多轮测量；依赖未公开的AP CSI固件；移动或无配套Wi‑Fi环境的鲁棒性待验证；只能检测离子导致的损耗，无法区分其他水质变化。

---

## 178. Repo2Reproduce: An Agentic System Guided by Skills and Tools for Reproducing ML Research on AMD ROCm

**arXiv ID:** 2612.07445 | [PDF](https://arxiv.org/pdf/2612.07445v1)

**作者:** Chaitanya Manem `[一作]` (Advanced Micro Devices, Inc. (AMD)), Emad Barsoum `[通讯]` (Advanced Micro Devices, Inc. (AMD))

**关键词:** `Computation and Language` `AI Code Assistant` `Agentic AI` `Computational Efficiency` `Large Language Model` `Prompt Engineering` `Image` `Graph` `Time Series` `Text` `Benchmark`

构建并评估了 Repo2Reproduce 系统，该系统通过 LLM 代理和专用技能实现从论文到可执行实验的全流程重现，并支持 CUDA 代码向 ROCm 的迁移。 创新点包括：① 将工作流状态交给确定性控制器管理，避免代理自行决定执行顺序；② 双向配置对齐机制，确保实验配置与论文一致；③ 将功能正确性与性能可移植性分离，并在基准上引入 25 任务的 Repo2ReproduceBench。 技术栈主要包括：Claude Opus 4.8 LLM、Python 规则控制器、Bidirectional Configuration Reconciliation、Execution Repair、Evidence‑Grounded Result Comparison 等定制技能；使用 HIPIFY、Triton、GEAK 等工具实现 CUDA→ROCm 迁移与核优化；基于 AMD Instinct GPU 进行实验执行。 使用了 25 篇论文的官方代码仓库所对应的数据集，涵盖 NLP（如 Cora）、图学习、时间序列（ETTh1）、计算机视觉（MNIST）、生成模型（Llama‑3.1‑8B）等多种数据源；每个任务的具体数据集均来自原论文所述。 通过匹配率和误差阈值 5% 对标量结果进行比较，Repo2Reproduce 的匹配率为 84%（相较基线 52%），未完成率降至 0%；在 CUDA→ROCm 迁移任务中，功能正确性得到保证，但大多情况下性能未达到论文报告的加速比，说明功能与性能可移植性仍需进一步提升。 局限性包括：① 评估仅基于 25 任务且未进行组件消融；② CUDA→ROCm 的性能提升依赖于 GEAK 等外部工具，未能保证总是提高；③ 基准仅使用单一 LLM 模型且未做多次重复或统计检验；④ 未对成本、操作可靠性、跨平台时间差异等方面进行系统量化。

---

## 179. Suspicion of the user outlasts a refused jailbreak through a neural circuit in language models

**arXiv ID:** 2612.07331 | [PDF](https://arxiv.org/pdf/2612.07331v1)

**作者:** Keuntae Kim `[一作]` (Hanyang University), Yong Suk Choi `[通讯]` (Hanyang University)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文研究了语言模型在拒绝一次 jailbreak 后，如何因对用户产生“怀疑”而导致后续无害请求被误拒，并揭示了这一现象背后的神经网络机制。 创新点在于首次将“怀疑”归因于用户行为而非文本内容，定位到一个由少数注意力头和后层前馈神经元构成的紧凑电路，并证明可通过重置低秩子空间来消除过度拒绝而不牺牲安全防护。 技术手段包括因果追踪、归因补丁、阅读头与前馈神经元的识别、答案位置替换以及低秩子空间重置和输出检查，结合对注意力头和神经元的补丁实验。 使用的数据集主要有 WildChat‑1M（真实对话）、XSTest、OR‑Bench、JailbreakBench、PHTest、CoCoNot 等，用于构造历史、评估误拒和安全性。 方法对比采用差分差分、基准误拒率、实验对照组，实验结果显示在 8 种开源模型中，误拒率提升 4–15%；通过子空间重置可恢复 70–85% 的误拒率，同时安全性（对拆分攻击的拒绝）保持或仅损失 ≤3 分。 局限性包括仅覆盖了 8 种开源模型，机制的可迁移性到闭源或更大模型尚未验证；重置子空间的维度选择和参考状态设定需经验调优；对复杂多轮攻击的通用性仍需进一步验证。

---

## 180. Metric Shift: Predicting Expensive Scientific Measurements from Cheap Ones

**arXiv ID:** 2612.07043 | [PDF](https://arxiv.org/pdf/2612.07043v1)

**作者:** Yangze Liu `[一作]` (Shandong University), Zhongyi Han `[通讯]` (Shandong University)

**关键词:** `Machine Learning` `Drug Discovery` `Physics Related` `Tabular` `Biomedical Data` `Benchmark`

提出 Metric Shift 这一新型机器学习任务并构建跨领域基准（134 个有序指标对，730k 条样本），旨在利用廉价指标预测昂贵指标。 创新点在于：①将廉价与昂贵指标的测量不对称正式化为“Metric Shift”；②设计统一的有效性过滤、评估协议并公开 benchmark；③系统对比多类方法，揭示简易拼接基线强势且大多数辅助信号方法难以提升。 采用多种技术：简单拼接（Concat）、目标仅回归、辅助信号方法（多任务、图传播、预训练+门控、伪标签、稳定性正则）、传统回归（XGBoost、GPR、FT-Transformer）、以及基于残差校准的 IRPL 参考基线。 使用六大科学领域的数据集：药物化学、药理学、蛋白生物学、材料科学、环境监测与气候科学，共计 730k 条记录，形成 134 个有效的源/目标指标对。 与基准方法比较时，拼接基线在所有 6 个领域均显著优于仅使用目标；多类辅助信号方法整体未能在统计显著性下击败拼接；IRPL 在 83/134 对中获胜，平均提升约 1.27% R²，仍距全标记 Oracle 约 5.4% 的相对 R²。 局限性包括：数据集为公开数据再构建，未包含全部科学领域；指标对内存在实体共享导致结果相关性；仅考虑两指标的情况，未探讨多指标链条；基线方法多基于通用深度/树模型，缺少领域特定先验。

---

## 181. SpecMotion: Toward Open-Ended Robot Motion Control

**arXiv ID:** 2612.06860 | [PDF](https://arxiv.org/pdf/2612.06860v1)

**作者:** Banghai Zhang `[一作]` (Northwestern Polytechnical University), Yang Liu `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Transformer` `Vision Language Model` `Multimodality`

提出 SpecMotion 框架，利用六维参数化运动规格（PMS）与统一运动求解器及层级运动细化（HMR）实现 VLM 在推理时自动生成、组合并持续调整机器人运动需求，从零样本完成复杂开放式任务控制。 ① 将受控实体、参考基、物理属性、目标语义、约束层级、时间语义统一为六维 PMS，解耦并可灵活编辑；② 统一求解器将多规格汇聚至单一 MPPI 优化，并按层级约束进行分层评分；③ HMR 通过规格残差做规则补偿，局部偏差停止时触发 VLM 重新规划，实现持续调节与在线加入新约束；④ 让 VLM 能在零样本下自动生成、编辑规格，显著提升多约束任务成功率。 Vision‑Language Models（Gemini、Claude、DeepSeek）用于规格生成与重规划；MPPI 递归预测优化；统一规格评估接口；规则补偿与 VLM 重构；多机器人模拟（MuJoCo）与 Franka FR3 真实机器人实验。 自建的五类复杂开放式任务（共500试验，10种场景）；LIBERO 与 LIBERO‑PRO 公开基准各5个任务；真实机器人实验4个场景；无专门公开数据集。 与 CoRAL†、L2R†、FSM† 等基线对比。人类写的 PMS 在 T3（擦拭）获得 92% JSR，CoRAL 0%；VLM 生成的 PMS 48% JSR，CoRAL 15.8%。在 LIBERO/PRO 基准上，PMS 取得 98% 与 90% 的成功率，远超 FSM 的 45.6% 与 44.4%。HMR 通过残差补偿将故障恢复率提升至 88%，并将 VLM 调用量减少 36%（相较 90.7% 的局部补偿）。整体表明 SpecMotion 在多约束、开放式任务中显著提升成功率与稳健性。 受 VLM 规格生成能力、环境感知速度与物理属性预测精度限制；对快速动态场景的适应性不足；需针对 PMS 进行专门训练以提升运动推理与控制精度。

---

## 182. SURGENT: A Benchmark for Tool-Using Agents on Cataract Surgical Videos

**arXiv ID:** 2612.06609 | [PDF](https://arxiv.org/pdf/2612.06609v1)

**作者:** Tajamul Ashraf `[一作]` (Johns Hopkins University), Vishal M. Patel `[通讯]` (Johns Hopkins University)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Video` `Multimodality` `Biomedical Data` `Benchmark`

提出 SURGENT 基准，用于评估工具使用型多模态代理在白内障手术视频上的问题解答与推理能力。 创新点包括①整合临床验证的工具使用轨迹；②提供 20 个可执行的手术工具套件；③设计三种评估模式（过程级、端到端、手术推理）；④构建 1,905 个基于临床问题的任务；⑤记录 9,198 步验证轨迹。 使用 ReAct 循环的语言模型控制器，配合 Qwen3-VL-32B 等视觉工具，OpenCompass 运行框架，以及多模态工具调用与视频分帧处理技术。 采用 Cataract-1K、Cataract-LMM 与 Cataract-101 三个公开白内障手术数据集，共 537 条手术视频，生成 1,905 个任务。 对 17 个 VLM（含 3 个 API、10 个开源、4 个医学模型）进行端到端、过程级与推理评估。终端准确率最高仅 46%，使用已验证证据可提升 30–40%；但超过 75% 的失败发生在搜索前，且仅 25% 的正确答案具备证据支持。 局限性包括：仅单语言、单一手术类型；参考轨迹仅提供一种合法路径；评判依赖 LLM 与临床评审；API 模型仅在 200 题子集上评估。

---

## 183. Beyond Visual Saliency: Physical Consistency-Guided Token Compression for Robust Vision-Language-Action Models

**arXiv ID:** 2612.06518 | [PDF](https://arxiv.org/pdf/2612.06518v1)

**作者:** Jintao Cheng `[一作]` (Hong Kong University of Science and Technology), Wei Zhang `[通讯]` (Hong Kong University of Science and Technology)

**通讯引用:** 22748 | [OpenAlex ID](https://openalex.org/A5100441671)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Image` `Video` `Multimodality`

提出了一种无训练的视觉令牌压缩框架PCP，用物理一致性代理指导VLA模型的令牌选择。 创新点在于将先前执行的动作投影到视觉空间，结合语义、时空与动作一致性，通过多阶协方差交互实现鲁棒的令牌压缩。 采用多阶协方差交互、动作投影与向量保护器，并在不修改模型权重的前提下在线计算物理一致性评分。 在LIBERO、CALVIN、DreamVLA等仿真数据集以及实际双臂机器人平台上进行评估。 与OpenVLA‑OFT等基线和现有训练无关压缩方法比较，PCP在保持与未压缩模型相近的成功率的同时，将延迟降至约1.5×，并在噪声扰动下表现出更高的鲁棒性。 局限性包括对相机标定的依赖、短期时间窗口的假设以及在极端视觉干扰或动作反馈缺失时仍可能出现误判。

---

## 184. Genie Master-Harness: An Embodied Continual Harness for Persistent Multi-Robot Work

**arXiv ID:** 2612.06958 | [PDF](https://arxiv.org/pdf/2612.06958v1)

**作者:** JianHeng Song `[一作]` (AGIBOT Innovation Technology Co Ltd), Guanghui Ren `[通讯]` (AGIBOT Innovation Technology Co Ltd)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision-Language-Action Model` `Image` `Text` `Multimodality`

提出了 Genie Master-Harness，利用 Embodied Execution Protocol (EEP) 将前沿智能体与多机器人执行无缝连接，实现持续的多机器人协同工作。 核心创新包括：① EEP 的双向接口（Capability、Guidance、Feedback、Continuity）实现能力调用与物理反馈实时联动；② 引导接口与演示标注、策略训练的协同设计，使策略能直接利用空间提示、对象参考和细粒度语言；③ 通过异步反思与记忆提升执行经验，支持任务恢复与持续改进。 使用的技术包括：大语言模型 (GPT‑5.6, Qwen3.8‑VL‑27B) 进行任务编排与成功/错误检测；深度学习策略 (π_0.5, fine‑tuned policy)；视觉提示与物体参考框/点标注；时间偏移数据增强；多机器人协同调度与任务状态持续化。 评估数据集：六项真实世界任务（托盘展开、办公用品搜索、物品检索等）；便利店 1,000+ SKU 检索；LIBERO‑Pro 任务集；RoboDojo 模拟基准；以及相应的成功/错误检测数据。 对比实验显示：宏观成功率 78.67%（相较 Dual‑system 38.83%）；未见产品检索成功率 92%（相较文本仅 20%）；LIBERO‑Pro 60.38%（相较 10.75% 基线）；RoboDojo 总分 61.90（相较 55.26%）。这些结果表明 EEP 与协同策略显著提升多机器人持续执行性能。 局限性包括：策略能力不足或引导质量不佳导致误判成功/失败；过度保守的检测可能拖慢进度；需要本地控制器支持细粒度同步；记忆可能过时或错误影响后续决策；经验积累并非每轮必然带来提升，需要更广泛的环境与平台验证。

---

## 185. AIX: Accessibility Tree-Based User Intent Extraction from Mobile UI Trajectories

**arXiv ID:** 2612.06724 | [PDF](https://arxiv.org/pdf/2612.06724v1)

**作者:** Xiao Zheng `[一作]` (Xiaomi Corporation), Jiaming Xu `[通讯]` (Xiaomi Corporation)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Image` `Video` `Text` `Sequential` `Benchmark`

提出AIX框架，用可访问性树（A11y树）实现轻量级移动端用户意图提取 创新点：①语义区域增强的动作表示，将局部语义区域与低级操作结合；②基于事实的意图抽象学习，结合教师生成的目标与双因子奖励提升事实覆盖 使用可访问性树、轻量级语言模型（如MiMo‑V2‑3B、Qwen3‑1.7B）和GRPO等强化学习技术 使用新构建的MobileIntent‑16K基准数据集，包含16,388条移动交互轨迹、81个场景、205款App、对齐的A11y树、截图、视频和低级操作 与截图/视频基线对比：AIX在A11y模式下取得与GPT‑5截图相近的Micro Bi‑Fact F1（约0.80），MiMo‑V2‑3B进一步提升至0.812，且仅使用2.7%输入token，效率提升显著 局限性：仍依赖A11y树质量；对极端UI结构或多语言文本的泛化未充分验证；模型对长序列或复杂交互的推理能力有待提升

---

## 186. Kamp Theorems for Semiring-Weighted LTL

**arXiv ID:** 2612.07264 | [PDF](https://arxiv.org/pdf/2612.07264v1)

**作者:** Balder ten Cate `[一作]` (University of Amsterdam), Paul Gastin `[通讯]` (Université Paris-Saclay)

**关键词:** `Logic in Computer Science`

本文通过链分解和加权程序的构造，给出了线性时序逻辑与一阶逻辑在有限词上的半环加权版本的 Kamp 定理，阐明了在非交换半环与交换半环下的表达能力关系； 创新点在于：①首次在半环加权框架下建立 Kamp 定理；②提出加权程序与链分解的组合方法，兼顾乘法顺序和乘法多重性；③揭示非交换半环与包含过去测试的加权逻辑之间的表达缺失与 Gabbay 分离性质的失效； 主要技术包括：链分解（将一阶公式拆成有序程序链）；加权程序与加权逻辑的语义翻译；正则化与 Hadamard 乘积的闭包证明；利用无歧义程序保证乘法顺序；以及对不同片段（forward、backward、separated）的可表达性分析； 本文不依赖实验数据，而是以理论证明为主，未使用任何标准数据集； 通过理论证明对比，展示了不同片段之间的包含关系，例如在交换半环下 \wltl  与 \wltl× 等逻辑等价；在非交换半环下证明某些加权公式不可被简化为仅使用 forward 模式或无 Hadamard 乘积的等价表达； 局限性包括：①在非交换半环上加权公式的表达能力不完全可捕获；②加权过去测试在某些情形下不可消除，导致表达不完整；③未给出对无穷词、树、追踪等结构的推广，且对实际算法实现与复杂度分析尚未完成；

---

## 187. Parameterized-Action Reinforcement Learning for Supervisory Control of a Multimodal Dynamic-Inversion Autopilot

**arXiv ID:** 2612.07020 | [PDF](https://arxiv.org/pdf/2612.07020v1)

**作者:** İhsan Mert Muhacıroğlu `[一作]` (Turkish Aerospace), Ümit Can Bekar `[通讯]` (Turkish Aerospace)

**关键词:** `Robotics` `Reinforcement Learning` `World Model` `Time Series` `Multimodality`

对多模态动态反演自动驾驶仪的上层决策进行参数化动作马尔可夫决策过程（PAMDP）的建模，并用四种现成的参数化动作强化学习算法在高保真六自由度喷气式训练机模型上训练并评估。 ①首次将监督式操控任务与参数化动作空间结合；②在复杂航空动力学环境中对多种参数化动作RL算法进行公平对比；③展示模型基于世界模型的 HyLI 在样本效率和最终性能上优于传统模型无关方法。 使用的技术包括：参数化动作深度 Q‑网络（P‑DQN）、混合近端策略优化（H‑PPO）、混合动作表示（HyAR）以及基于 DreamerV3 的混合潜在想象（HyLI）；多模态动态反演（NDI）自动驾驶仪作为被控系统；奖励设计、观测空间标准化等。 采用一个六自由度的喷气式训练机飞行动力学模型（内部为高保真 FDM），在此模型上构建七个任务（两项设定点控制任务及五级目标跟踪任务），所有任务均在无风、无噪声、无扰动的纯模拟环境中进行。 通过对比四个算法在 5 种随机种子下的平均回报、成功率、样本效率、以及与手工设计专家监督器和保守持久策略的性能。结果显示 HyLI 在 5/6 的任务上与专家相当、在方向控制任务上超越专家，样本效率约为模型无关算法的 1/5-1/12；而 HyAR、P‑DQN、H‑PPO 在大多数任务中表现不足，尤其在难度较高的跟踪任务中稳定性差。 局限性包括：1）模型基算法频繁切换控制模式，未在训练中加入保持时间约束，导致实际部署时可能产生不稳定；2）所有实验仅在理想的无扰动模拟中完成，未验证在实际飞行或硬件在环环境下的鲁棒性；3）缺乏对整个切换闭环系统的严格 Lyapunov 稳定性证明；4）仅使用单一飞行器模型，未探讨跨机型迁移性。

---

## 188. Non-Clairvoyant Scheduling with Lossy Preemption

**arXiv ID:** 2612.06462 | [PDF](https://arxiv.org/pdf/2612.06462v1)

**作者:** Sven Jäger `[一作]` (Technische Universität Berlin), Philipp Warode `[通讯]` (Humboldt-Universität zu Berlin)

**关键词:** `Data Structures and Algorithms`

本文研究了在单机与同质并行机上，非clairvoyant（未知作业处理时间）调度问题，并提出了“损失性预处理”模型：在作业切换时需要消耗与已完成进度成比例的恢复时间，记为恢复因子 γ∈[0,1]。作者在此模型下给出了对加权 k‑范数完工时间（k≥1）目标函数的竞争比下界与上界，并设计了 deterministic 与 randomized 的 b‑scaling 调度算法，求得了最优的尺度因子 b，使得竞争比达到理论极限；进一步在并行机无迁移情形下给出了一种随机分配+b‑scaling 的方案，并证明了其竞争比为 3/2·(√b(1−γ)+2b−1−γ/√b ln b)。 创新点：
1) 引入可调节的恢复因子 γ，将无损预处理（γ=1）与完全丢失预处理（γ=0）统一到一个模型中；
2) 对加权 k‑范数完工时间给出了完整的竞争比分析，获得了对 deterministic 与 randomized 的 tight 上界；
3) 证明了随机化可显著降低竞争比（γ<1 时），并给出了最优的 b；
4) 提出并证明了在同质并行机无迁移的情况下，随机分配+b‑scaling 算法在 γ=0 时可将竞争比从先前的 9.899 降至 4.547。 技术手段：
- 竞争分析与对抗性实例构造。
- 连续极限与加权 Chebyshev 积分不等式，用于证明下界。
- 通过 b‑scaling 对作业按权重比例分段处理，构造 deterministic 与 randomized 算法。
- 采用随机 offset 与随机作业顺序实现随机化；利用 Jensen/凸/凹函数性质与期望处理。
- 线性代数：将竞争比化为二次型比值，并用谱分析（最大特征值）求上界。
- 对并行机的分析：随机分配与 WSPT 规则的组合，结合 3/2 近似结果。 无实验数据，全部为理论分析与证明。 比较方法：
- 与之前的最优结果（Moseley & Vardi 的 weighted round‑robin、Jäger 等人的 kill‑and‑restart）进行竞争比对比。
- 对 deterministic 与 randomized b‑scaling 在不同 γ、k 取值下的竞争比做图示与数值比较，展示随机化带来的改进。
- 在并行机场景下，将竞争比 4.547 与先前的 9.899 进行对比，证明显著提升。
- 证明在 γ=1 时竞争比回到 (k+1)^{1/k}，即与 weighted round‑robin 的已知结果一致。 局限性：
- 结果仅适用于单机和同质并行机，未覆盖释放日期、优先级约束、非同质机器等更一般调度模型。
- 假设恢复时间正比于已完成进度，忽略其他更细粒度的切换成本模型。
- 对 γ 的最优策略仍未完全确定，b‑scaling 可能不是全局最优。
- 对随机化算法的期望分析需要对 offset 进行平均，实际实现可能受随机波动影响。
- 论文中没有考虑作业迁移与多机调度的实际实现细节。

---

## 189. Keeping the Image in Focus: Mitigating Visual Forgetting in LVLMs with Floating Visual Position Embeddings

**arXiv ID:** 2612.06761 | [PDF](https://arxiv.org/pdf/2612.06761v1)

**作者:** Zixian Guo `[一作]` (Harbin Institute of Technology), Wangmeng Zuo `[通讯]` (Harbin Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

在LVLM推理阶段引入浮动视觉位置嵌入（FVPE），通过动态重置视觉 token 的位置来持续保持视觉信息的约束，减少视觉遗忘和幻觉。 创新点在于利用 inference‑time 的位置偏移，保持视觉 token 与当前生成 token 的相对距离恒定，无需重新训练或增加参数，简单高效。 采用 Rotary Position Embedding（RoPE）旋转性质，对 KV‑cache 中的视觉 key 进行额外旋转，实现位置偏移；结合零训练的推理策略和低成本运算。 在 POPE、MMHal‑Bench、MME‑CoT、MMStar、MathVista、MathVerse、RefCOCO、Charades‑STA、TreeBench 等多种视觉语言和视觉搜索基准上进行评估。 与原始 LVLM 与现有幻觉抑制方法（如 PAI、VCD、TVC）进行对比，FVPE 在长文本生成中显著降低幻觉率、提升视觉忠实度和推理准确率，且计算开销仅占总 FLOPs 的 0.05%。 局限性：对短答任务提升有限；受预训练模型对视觉位置的固有偏差影响；在极短生成或高度对齐的视觉输入场景下效果不如预期。

---

## 190. RuleCast: Translating Language-Model Judgments of Real-World Rules into Time Series Foundation Models

**arXiv ID:** 2612.07602 | [PDF](https://arxiv.org/pdf/2612.07602v1)

**作者:** Xihao Piao `[一作]` (SANKEN University of Osaka), Yasushi Sakurai `[通讯]` (SANKEN University of Osaka)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Time Series` `Benchmark`

设计并实现了 RuleCast 框架，将语言模型提出的现实世界规则通过历史验证和后测门控，翻译为冻结时间序列基础模型（TSFM）的接口，从而提升预测准确性。 创新点在于：①采用历史验证和后测门控确保规则可靠；②提出三种通用翻译操作（投影、重表征、驱动）实现无训练、源无关、接口感知的规则注入；③通过语言模型可读解释实现可解释性。 技术手段包括：语言模型推理（Qwen3‑32B、gpt‑oss‑120b）产生规则；统计历史分析提取规则；投影、重表征、驱动算子将规则映射到 TSFM 接口；量化损失门控与回溯测试筛选最佳翻译。 使用的数据集为 fev‑bench 的 100 个多域任务（能源、零售、健康等）以及 30 个来自其他基准的留出任务，全部保持原始时间频率，无截断或重采样。 比较方法是将 RuleCast 与原始 TSFM 在同一官方窗口上进行对比，计算误差比和性能提升；在 fev‑bench 上，RuleCast 平均降低 TimesFM‑2.5 误差 3.2%、Chronos‑2 0.9%、TiRex 1.9%，并在排行榜上使 TimesFM‑2.5 超越 Chronos‑2；在留出基准上也未出现任何任务的性能恶化。 局限性包括：仅评估了三款 TSFM 和两款开源 LLM；驱动和掩蔽操作仅在含协变量的任务上得到验证，缺乏专门的非协变量留出基准；部分规则仅在少数任务中有效，需进一步扩展到更广泛场景。

---

## 191. ONE-MS-1: A Micro-Services Based Network Traffic Dataset

**arXiv ID:** 2612.07368 | [PDF](https://arxiv.org/pdf/2612.07368v1)

**作者:** Pedro R. Tomas `[一作]` (OneSource), Tiago Cruz `[通讯]` (University of Coimbra)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Transformer` `Tabular` `Time Series` `Benchmark`

提出并公开了面向云原生微服务的网络流量数据集 ONE-MS‑I，并使用其评估了28种 AI/ML 算法的异常检测效果。 首个专门针对微服务架构生成的可与 CIC‑IDS2017 特征向量兼容的数据集，涵盖多种攻击（DDoS、暴力破解、SQL 注入）并提供微服务级别细粒度流量。 基于 Kubernetes + NFStream 采集、Python 插件映射特征，使用随机森林、XGBoost、LightGBM、Transformer 等监督/无监督算法进行评估。 ONE‑MS‑I 微服务流量数据集（包含 5 个服务、10 个采集间隔），与传统的 NSL‑KDD、UNSW‑NB15、CIC‑IDS2017 等进行对比。 采用交叉验证，训练周期为前一时间段，测试后续时间段；监督模型 F1≈0.99、准确率≈0.999，监督优于无监督；无监督 K‑Means FPR≈0.025、Accuracy≈0.931。 受限于仅在仿真环境中收集，攻击类型和规模有限，缺乏真实生产流量多样性；且无监督模型稳定性差。

---

## 192. Verified Experience and Shared Skills for Safe, Speedy, Self-Evolving Coding Agents

**arXiv ID:** 2612.07455 | [PDF](https://arxiv.org/pdf/2612.07455v1)

**作者:** Guangyuan Wang `[一作]` (Quebec Artificial Intelligence Institute), Shilong Liu `[通讯]` (Columbia University)

**关键词:** `Software Engineering` `AI Code Assistant` `Agentic AI` `Transformer` `Large Language Model` `Text` `Benchmark`

开发了一层自演化层，将编码代理在修复过程中观察到的成功检查与修复转化为可复用的经验（Experience）和共享技能（Skill），并通过严格的获取、批准、共享与验证流程让代理在后续任务中提升成功率。 创新点包括：① 以代理自身的失败→修复→检查成功的链路作为经验获取信号；② 私有存储采用加密与所有者授权、可选评估的生命周期；③ 公开技能需至少两位非发布者评估者验证；④ 将学习、利用、共享、验证四个阶段分离，并为每个阶段设计具体规则与安全控制。 采用的技术：s-code 开源 harness，Anthropic API 进行 LLM 调用（经验提炼、评估、技能验证），加密存储与访问控制，秘密检测与自动评估计数规则，基于词汇重叠的简易路由器。 使用的数据集：递归套件（Coding、Terminal）共三份源历史；九个公开基准（SWE-bench Verified、Terminal‑Bench 2、AppWorld、DS‑1000、BigCodeBench、BIRD、SkillsBench、ClassEval、DA‑Code）；以及自定义的三组修复家族，用于内容消融实验。 比较方法：在相同任务与记忆对照下采用配对差异统计（bootstrap + permutation）。在递归套件上，经验记忆提升10.6–12.0个百分点，并将模型调用量降低22–23%；相对于同源摘要记忆提升正向但不显著；在基准转移任务上获得+5–7个百分点；共享技能通过两评估者验证后，验证成功率高于摘要。 limitations: 效果随目标与源的相似度下降，在新环境转移时收益几乎消失；在极易或极难任务中经验获取率低；评估仅在单模型、单供应商设置下完成；共享技能验证门槛可能阻止部分有用技能；安全控制假设评估者可信，若评估者被攻击会导致安全风险。

---

## 193. Whose CLIP Is It Anyway? Watermarking Contrastive Vision-Language Models via Prompt Preferences

**arXiv ID:** 2612.07253 | [PDF](https://arxiv.org/pdf/2612.07253v1)

**作者:** Akshit Jindal `[一作]` (Indraprastha Institute of Information Technology Delhi), Vikram Goyal `[通讯]` (Indraprastha Institute of Information Technology Delhi)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Representation Learning` `Transformer` `Contrastive Learning` `Vision Language Model` `Prompt Engineering` `Supervised Fine-Tuning` `Image` `Text` `Multimodality`

针对CLIP视觉语言模型设计了一种黑盒水印方法，通过在隐藏的关键图像上编码两种带有秘密后缀的同根提示词之间的偏好关系，实现对模型所有权的可验证标记。 创新点在于：①将64位二进制签名嵌入到模型的图像编码器中，而非改动文本编码器或输出标签；②使用低差距关键图像与相同词根提示词的秘密后缀，既不改变预测类别，又能精确编码签名；③提出可通过返回相似度分数或仅返回图像嵌入即可验证的接口，满足不同部署场景；④在三层攻击模型（一般、适应、泄露）下均表现出高鲁棒性。 技术包括：CLIP双编码器的对比学习、Jensen–Shannon蒸馏损失、基于签名的提示差距和类别差距的铰接损失、伪标签与低差距关键图像的选择策略；在训练时冻结文本编码器与log‑scale，仅更新视觉编码器。 主要使用ImageNet‑50k（分割为训练/验证集）与Conceptual Captions 3M（CC3M‑25、CC3M‑50）构建关键图像和伪标签；在公开的OpenAI CLIP、SigLIP、SigLIP‑2等八种backbone上进行实验。 与MAT、SSL‑WM、SSL‑Guard、SWAP等基线对比，水印方法在所有96个水印模型上实现了100%成功率且在233个干净模型上零误报。平均对九项零样本分类与检索指标的影响为+0.57%（相对原始模型），显著优于基线（平均下降≈-8%）。在一般微调、剪枝、公开提示对消除等攻击下保持高鲁棒性，只有在全模型微调且学习率过高或提示对泄露时才会失效。 局限性包括：①必须保密秘密提示对，泄露后可在全模型返回分数接口下完全失效；②返回分数接口下对全模型适应攻击更脆弱，embedding访问才更稳健；③在大规模提问和训练（超过50k查询或10k更新）后，提取学生模型几乎无法获得水印；④方法只适用于具有标准CLIP相似度接口的模型，无法直接迁移到仅返回标签或排名的服务。

---

## 194. SwiftCrafter: Convergence-Aware Token Routing for Efficient LiDAR-Guided Driving Scene Reconstruction

**arXiv ID:** 2612.07278 | [PDF](https://arxiv.org/pdf/2612.07278v1)

**作者:** Zheng Fang `[一作]` (University of Warwick), Ruohan Zhang `[通讯]` (University of Warwick)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Flow-based Model` `Gaussian Splatting` `Ordinary Differential Equation` `Point Cloud` `Image`

提出 SwiftCrafter，利用收敛感知路由与 LiDAR 引导的模态解耦注意力，在驾驶场景重建中实现高质量低算力的光学视图生成。 创新点包括：1）自适应稀疏 denoising 的收敛感知 token 路由；2）模态解耦注意力将 LiDAR 先验与视觉噪声分离；3）KV-cache 缓存 LiDAR KV，进一步提升推理速度。 使用技术包括：Diffusion Transformer (DiT) + flow‑matching ODE、Gumbel‑Softmax 路由器、LoRA 微调、VAE 编码、3D Gaussian Splatting (3DGS) 等。 实验数据集：Waymo Open Dataset、nuScenes、PandaSet。 与 StreetCrafter、DIFIX、LidarPainter 等基线比较，SwiftCrafter 在 PSNR、LPIPS、FID、FLOPs 及推理 latency 上均表现优异，且在稀疏比例下仍保持高质量。 局限性：对高质量 LiDAR 先验依赖较大，极端遮挡或点云稀疏场景效果有限；训练过程复杂，对流匹配参数敏感。

---

## 195. FrugalCube: Compute-Efficient Learned Search from the Rubik's Cube to CNOT Synthesis

**arXiv ID:** 2612.07292 | [PDF](https://arxiv.org/pdf/2612.07292v1)

**作者:** Romain Goldenchtein `[一作]` (University of Technology of Troyes), Romain Goldenchtein `[通讯]`

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Graph`

本文提出了 FrugalCube，一种使用自监督学习训练的轻量级深度网络和 Beam Search 相结合的计算高效魔方求解器，并将其方法扩展到 CNOT 电路合成。 其创新点在于仅需一次网络评估即可为每个扩展状态分配政策-价值评分，并结合广度搜索、逆搜索和终点表，实现在一秒内完成 84.1% 最优求解，同时大幅提升 CNOT 合成效率。 技术主要包括 3.9M 参数残差 MLP 网络、政策与价值双头、基于网络输出的 log‑policy + value 评分、双根 Beam Search、终点表（8 步/7 步）以及宽度控制。 使用的数据集为：训练时随机生成 26 步长的魔方扰动，评估基准为 DeepCubeA 的 1000 个测试魔方（含 200 个额外测试）、以及 8 个 IBM 8 量子比特布局和 9 量子比特行线的 200 个可逆矩阵。 与 DeepCubeA、EfficientCube、CayleyPy 等现有学习求解器比较，FrugalCube 在 1 秒内对 84.1% 的魔方给出最优解，4.5 秒内达到 92.5%；在 CNOT 合成上，FrugalCube 在不到 0.33 秒内得到最短线路，速度至少是 AlphaCNOT、IBM RL 方法的 10 倍以上，且在更高宽度下性能进一步提升。 局限性主要是网络对远距离标签的学习能力有限，宽度仍是瓶颈；对更大规模图结构或不同的学习目标（如更深层次的网络、不同的表示或更高效的训练策略）未进行充分验证，且 CNOT 合成中最优解仍未完全确定。

---

## 196. SpatialMem: Object-Level 3D Memory Boosts Spatial Understanding from Monocular Videos

**arXiv ID:** 2612.07511 | [PDF](https://arxiv.org/pdf/2612.07511v1)

**作者:** You Li `[一作]` (University of Chinese Academy of Sciences), Qi Tian `[通讯]` (Guangdong Laboratory of Artificial Intelligence and Digital Economy)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Segmentation` `Pose Estimation` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Retrieval-Augmented Generation` `Video` `Image` `Point Cloud` `Multimodality` `Benchmark`

构建了一套从单目视频中生成可重用的对象级3D记忆系统，通过跨视图身份精炼融合几何与视觉证据，并支持显式程序查询和基于VLM的隐式问答。 提出了跨视图身份精炼机制（Mask‑support图分割、视觉验证、VLM合并），有效解决单目重建中对象融合与碎片化问题，并将几何与视觉表征统一为可查询的记忆。 使用DA3深度与位姿估计、SAM语义分割、Qwen3‑VL‑32B冻结模型进行视觉验证与解码；结合体素化重建、图分割、Union‑Find合并、可学习的对象编码器与appearance适配器实现显式与隐式查询。 主要在VSI‑Bench（all_frame）评估6,808道空间推理问题，并在SQA3D与ScanQA上进行场景级问答，训练使用ScanNet等公开数据集的重建与分割。 与Qwen3‑VL‑32B、SpatioLM、S‑Agent等多种基线在相同帧预算下对比，7‑任务平均得分提升至65.3%，在计数、绝对距离、相对方向和房间面积等子任务显著领先；在SQA3D/ScanQA上精确匹配提升5–8个百分点。 依赖单目深度与语义分割的质量，重建误差与遮挡仍可能导致身份错误；记忆构建需要数百帧输入、计算成本较高；对动态场景或极端光照下的鲁棒性尚未充分验证。

---

## 197. Robotic Texture Recognition via Active Sliding with a Cilia-Inspired Magnetic Tactile Sensor

**arXiv ID:** 2612.07406 | [PDF](https://arxiv.org/pdf/2612.07406v1)

**作者:** Yu Sum Chen `[一作]` (Hong Kong University of Science and Technology), Yajing Shen `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Robotics` `Recognition` `Robotic Intelligence` `Convolutional Neural Network` `Recurrent Neural Network` `Time Series` `Sequential`

提出了基于单根黏膜式磁性触觉传感器的主动滑动织物纹理识别系统，并通过训练的 CERA-Net 对织物样本进行分类。 创新点在于：① 用黏膜式弹性丝状传感器在滑动过程中捕捉磁场变化；② 设计了 CERA-Net 结合因果卷积网络和 GRU 的门控特征融合与证据累积机制，实现对单一磁信号的高效时序分析；③ 通过早期决策规则显著减少观察时间。 技术包括：黏膜式弹性丝状磁传感器、三轴霍尔传感器、基于磁场 y 轴分量的信号预处理、CERA-Net（TCN+GRU+门控融合+证据累积）以及基于阈值的早期决策策略。 使用 25 类织物（每类 1 个样本）共 2,200 条单向滑动扫描数据，训练、验证和测试集按采集组拆分；测试集 440 条扫描作为最终评估。 与单独的 TCN、GRU 模型对比，CERA-Net 在完整扫描上达到 96.82% 准确率（相较 TCN 84.32% 提升 12.5%，相较 GRU 95.23% 提升 1.6%），宏 F1 分数 0.9697；在在线回放中早期决策将平均观察时间从 14.71 s 降至 5.55 s，准确率为 93.86%。 局限包括：传感器耐久性未评估；仅使用单一磁场分量，可能对不同织物纹理的区分受限；实验只涵盖 25 类织物，规模较小；滑动速度与传感器尺寸对识别性能的影响尚未系统研究。

---

## 198. World Model Predictive Safety Filtering

**arXiv ID:** 2612.06735 | [PDF](https://arxiv.org/pdf/2612.06735v1)

**作者:** Madison Bland `[一作]` (Princeton University), Jaime Fisac `[通讯]` (Princeton University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `World Model` `Image` `Video` `Sequential`

提出一种基于生成式世界模型的模型预测安全过滤器（WMPSF），在每一步决策时使用世界模型的想象来回想候选动作与多种fallback的未来轨迹，并根据轨迹安全边际决定是否执行或干预。 创新点在于：① 用世界模型的想象直接作为运行时的预测模拟器，避免了传统安全过滤器中对精确动力学模型的依赖；② 通过回想式（rollout‑based）监测保持轨迹级安全评估，保留了对未来后果的完整信息；③ 对每次干预都可解码可视化轨迹，提供直接可解释的决策依据。 技术手段包括：生成式action‑conditioned world model（Transformer encoder‑decoder）、离线训练的安全边际判别器、fallback策略库（包含手工与学习的fallback）、回想式安全监测与干预策略、以及对解码轨迹的可视化解释。 数据集与实验环境：① 平面车仿真任务（随机障碍、目标，观测为224×224 RGB图像）；② 7‑DoF Franka arm的桌面瓶子处置任务（多摄像头视觉观测、真实机器人轨迹），并使用真实机器人采集的离线演示数据进行世界模型与fallback的训练。 对比方法：未过滤的nominal策略、基于值的安全过滤器（利用学习到的安全价值）、以及oracle MPSF（使用真实物理仿真器）。实验结果显示：在仿真中，WMPSF将碰撞率降低约56–58%，任务成功率提高82–92%；在硬件实验中，成功率从40.7%提升至66.7%，失败率减半，干预率仅为2.8%，整体性能优于其他基线。 局限性：① 递归安全性只在精确模型假设下成立，学习的动力学与安全边际误差无法提供正式安全保证；② 需要一个可在预测 Horizon 内到达受控不变集的 fallback 库；③ 随着世界模型规模和推理深度增加，运行时计算成本上升，限制了在极端动态环境下的实时可行性。

---

## 199. Lean-Blockchain Agentic Coding: Certifying Existing Python in Lean 4

**arXiv ID:** 2612.07467 | [PDF](https://arxiv.org/pdf/2612.07467v1)

**作者:** Leo Brunswic `[一作]` (JP Morgan Chase & Co), Biswa Sengupta `[通讯]` (JP Morgan Chase & Co)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Agentic AI` `Large Language Model` `Text`

构建了一个 Lean‑Blockchain Agentic Coding 框架，通过 Lean 4 证明系统对 Python 3.13 子语言的解释器进行可验证的逐步优化，形成一条可追踪的、可重构的认证链。 创新点：
• 以固定哈希的 pin 定义一个唯一的“起源”定理，后续所有版本只需在该定理上局部重证；
• 利用 Lean 的等价重写（congruence）实现局部证明，仅重新证明被改动定义的等式，显著降低重证成本；
• 采用无信任语言模型代理（agent）并行生成优化步骤，构成类似区块链的连续验证链；
• 当规范（specification）更新时，利用“重推导”机制在新规范上继续维护旧版本的证书，保持链的连贯性。 使用技术：Lean 4 证明助手与编译器、可执行 Lean 语义（A‑Py）、无信任 LM 代理、等价重写与并行证明、记录决策的 `ImplChoices`、Git 作为链结构、CI 构建与 harness 进行 CPython 对比、基准测量与性能分析。 数据集：
• 核心基准 B₀（排序与图算法程序）
• 扩展的学习曲线程序（随迭代逐步加入）
• CPython 原始测试套件（用于攻击 A‑Py 的一致性） 比较方法：对每个基准程序同时在 CPython、原始 Lean 解释器、以及链中的各版本进行相同输入下的时间与输出比较。性能结果：
• 在核心基准 B₀ 上，链的最终版本实现了约 1.6–2.5 × 的加速（相较于 CPython），
• 编译后的专用程序平均比 CPython 快 2.8 ×；
• 每次迭代的平均加速率约为 X %（详细数值见论文表格）。 局限性：
• Pin 哈希不是加密签名，安全性仅依赖 Git 哈希和审计；
• 只覆盖 Python 3.13 的子语言，无法直接处理完整 Python；
• 依赖人工审计者对规范更新的复核，存在人为瓶颈；
• 目前采用单一验证器与序列化提交，缺乏真正的分布式共识；
• 性能提升主要来自表示层变更，其他优化空间尚未充分探索。

---

## 200. PredLock: a Static Code Analysis Framework for Detecting Database Deadlocks in CI/CD Pipelines

**arXiv ID:** 2612.07643 | [PDF](https://arxiv.org/pdf/2612.07643v1)

**作者:** Sadeem Alsudais `[一作]` (King Saud University), Rawan Alkhalawi `[通讯]`

**关键词:** `Databases` `Anomaly Detection`

开发了名为 PredLock 的静态代码分析框架，能够在 CI/CD 流水线中不运行程序、不依赖单元测试或数据库，仅通过源代码、ORM 映射和事务声明，构造事务模型并检测潜在的数据库死锁。 创新点在于：① 通过源代码与 ORM 元数据恢复完整的事务边界及其生成的 SQL，① 通过构造 Statement‑Conflict (SC) 图与 SMT 求解器检测锁等待循环，实现无运行时、无测试依赖的静态死锁预测；② 将该分析集成为 CI/CD 的预合并门，真正实现“编译即检测”。 使用的技术包括：JavaParser、ASM、HBSniff 解析 JPA 注解；JSqlParser、Hibernate query validator 解析 SQL；SpringSentinel 提取事务边界；构造事务模型并序列化为 JSON；使用 Z3 SMT 求解器进行可行性检验；Docker 容器化 CI/CD 工具。 评估数据集包含三款开源 Spring Boot + JPA 项目（BroadleafCommerce、Shopizer、PublicCMS）、一个工业闭源项目 Elm，以及用于验证的 Playground；其中开源项目共 3 个，工业项目为 Elm 的大型单体。 比较方法：与表级循环基线 (B1) 和无 SMT 基线 (B2) 对比，精度从 13% 提升至 82%/100%；与已公开的 WeSEER 动态检测工具对比，发现互补的死锁种类；在 CI/CD 流水线中运行时间为 46–158 秒（开源）以及 <3 分钟（工业），完全满足预合并门的时效要求。 限制：① 仅识别通过注解声明的事务，无法处理通过运行时代理开启的事务；② 不能判断查询是否返回空行，导致缺失 gap‑lock 死锁；③ 对新建行的插入不区分，产生误报；④ 只考虑最多两事务循环，无法检测 3+ 事务死锁；⑤ 采用的路径条件过于简化，SMT 约束无法进一步消除误报；⑥ 仍需人工评估报告，缺乏与生产日志的自动验证。

---

## 201. What Does Cross-Source On-Policy Distillation Transfer?

**arXiv ID:** 2612.06556 | [PDF](https://arxiv.org/pdf/2612.06556v1)

**作者:** Cen Lu `[一作]` (Idiap Research Institute), Andrea Cavallaro `[通讯]` (EPFL)

**关键词:** `Computation and Language` `Knowledge Distillation` `Transformer` `Large Language Model` `Text` `Benchmark`

本文通过对不同提示源（数学、代码、聊天）进行跨源的 on‑policy distillation (OPD) 训练，比较它们对学生模型在多域基准与行为指标上的影响。 创新点在于：①揭示不同提示源共享的基准提升与源特定的行为差异；②证明学生对教师的 token 逼近并不必然带来更高基准得分；③利用权重组合和头部干预验证共享行为与基准提升可被分离，且源特定更新几乎正交，可按需组合。 采用 OPD（前向 KL 损失）、权重组合（平均与残差拆分）、注意力头平均干预（head ablation）等技术，对 Qwen3 与 Gemma‑3 两对教师‑学生模型进行 300 步蒸馏。 使用的数据集包括：No Robots（冷启动）、MATH（数学）、MBPP（代码）、WildChat（聊天）以及三大基准 MATH500、HumanEval 与 CommonsenseQA。 比较方法：对每个提示源训练独立学生，评估三大基准得分、十余种行为指标以及学生对教师的 next‑token 逼近度；并通过权重组合和头部干预进行因果检验。实验显示所有源均提升基准，数学源在 MATH500 上最高；源特定行为如提及无关数字、格式合规性与响应长度方向各异；在教师‑学生 gap 较大时，域内源更具优势；在 gap 较小或多源混合时，源的行为差异更显著。 局限性包括：仅对两对小规模模型、单一教师、固定提示集与 300 步蒸馏进行实验；提示源之间的 token 监督与 system instruction 可能影响结果；未探讨更大模型或更长训练、其他共享行为及更丰富的聊天评测。

---

## 202. Demo: Intent-Driven Conversational Root Cause Analysis in Kubernetes Using LLMs and Dependency Graphs

**arXiv ID:** 2612.07373 | [PDF](https://arxiv.org/pdf/2612.07373v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Artificial Intelligence`

---

## 203. ECSD: Edge-Constrained Shape Diffusion for Cross-Domain Plant Disease Diagnosis

**arXiv ID:** 2612.07432 | [PDF](https://arxiv.org/pdf/2612.07432v1)

**作者:** Li-Yang Hsiao `[一作]` (Hosei University), Hitoshi Iyatomi `[通讯]` (Hosei University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data Synthesis` `Domain Adaptation` `Convolutional Neural Network` `Diffusion model` `Image` `Agriculture Related`

提出 Edge‑Constrained Shape Diffusion（ECSD）对植物叶片形状进行 TPS 变形后通过 ControlNet 生成合成图像，作为数据增强手段用于交叉域番茄叶病分类。 创新点在于先对叶片边缘图做可控的非刚性形变，再引导扩散模型生成图像，从而在保持病变视觉真实性的同时显著提升叶形多样性。 使用 YOLOv12+SAM 进行叶片提取，提取 16 个控制点做 TPS 形变，Stable Diffusion 3.5 + Canny ControlNet 进行图像生成，并结合 LoRA 微调。 采用六类番茄叶病跨域数据集（共 33,504 训练图、3,538 测试图），目标类别为 Bacterial Wilt（也尝试 Gray Mold）。 与基线、单纯 LDM、LDM+ControlNet 等方案对比，使用 ResNet18 与 ConvNeXt‑Base 两种分类器；在宏 F1 上分别从 73.0% 提升至 75.2% 与从 76.3% 提升至 80.6%，并在目标病种 Recall 上显著提高。 局限包括仅验证两类病种、随机控制点位移缺乏生物学依据、合成成本高且测试集小类样本敏感。

---

## 204. Graph-based simple games for social imbalance analysis

**arXiv ID:** 2612.07293 | [PDF](https://arxiv.org/pdf/2612.07293v1)

**作者:** Xavier Molinero `[一作]` (Universitat Politècnica de Catalunya - BarcelonaTech), Maria Serna `[通讯]` (Universitat Politècnica de Catalunya - BarcelonaTech)

**关键词:** `Computer Science and Game Theory` `Optimization` `Computational Efficiency` `Graph`

研究了基于符号网络的八种简单游戏模型，用来刻画社会关系中的不平衡结构，并系统分析其参数与性质。 提出了统一的游戏框架，将结构平衡、社会稳定与三角冲突等多层次冲突模型化为简单游戏，并通过双重性关系揭示它们之间的对应关系。 利用图论与合作博弈理论中的结构平衡理论、负循环与三角结构，进行多种复杂度与计数复杂度证明。 论文未使用具体数据集，全部为理论证明与算法分析。 通过理论证明给出多项问题的多项式可解与NP/ #P 难点，无实验比较，主要以复杂度对比为主。 开放问题包括决策性与Shapley–Shubik值的复杂度、在图交换下的不变性等；部分模型的算法仍难以高效求解。

---

## 205. Ithaca: Geometry-Aware 3D Memory for Revisiting Generated Worlds

**arXiv ID:** 2612.06631 | [PDF](https://arxiv.org/pdf/2612.06631v1)

**作者:** Yingwei Song `[一作]` (University of Arizona), Huanrui Yang `[通讯]` (University of Arizona)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Diffusion model` `Gaussian Splatting` `World Model` `Simultaneous Localization and Mapping` `Video` `Image` `Point Cloud` `Benchmark`

提出了一种基于几何感知的 3D 内存的长时视频世界模型（Ithaca），该模型在生成过程中将自己生成的关键帧写回 3D 内存，并在后续视角中读取并渲染该内存以保持一致性。 创新点：
• 3D 内存同时存储 RGB 与来自几何基础模型（如 e5）的视角无关特征，形成更鲁棒的表示。
• 通过仅在内存未覆盖的区域写入生成关键帧，避免覆盖观测内容，实现持续增长而不丢失已生成信息。
• 设计段落切换策略（软重叠+刷新）消除段落间跳变。
• 引入长时回访基准（Ithaca benchmark）评测生成内容的可回访性与回归真实路径的精度。 技术方案：
• 使用冻结的几何模型对图像预测深度、相机、token，生成每个像素的 3D 坐标及 16×16 token 的 32 维特征。
• 3D 内存中的点以高斯分布形式（Gaussian splatting）在目标视角中投影为 RGB、特征和覆盖度。
• 视频生成器基于流匹配的 Diffusion Transformer（VT5/VD3C）并通过 LoRA 训练新加入的 3D 条件通道。
• 关键帧检索与生成时使用 VAE 先验、Plücker 线投影、放大通道等多模输入。
• 采用分段生成与写回，每 8 帧写一次关键帧，写入仅在覆盖度低于阈值的区域。 使用数据集：
• RealEstate10K（训练 42,684 个片段，测试 27 条长路径）
• R2M‑Bench 与 WorldMemBench（官方基准测试） 对比方法与性能：
• 与无内存模型相比，Revisit 误差降低 32%，Home 回归误差下降 5.1×。 
• 与最近的 3D 内存模型 Spatia 相比，Revisit 误差 32% 更低，Home 误差 5.1× 更接近真实，边界跳变 2.21× 更小。
• 与 7B GEN3C 相比，Home PSNR 与 LPIPS 均相当，且每像素生成速度快 1.8×。 
• 在 RealEstate10K 各协议上均领先同类基线；在 R2M‑Bench 排名第一；在 WorldMemBench 排名第二。 局限性：
• 内存点固定不随时间变化，无法建模动态场景。
• 仅在 480p 训练，深度预测受冻结几何模型精度限制，导致摄像机控制精度略低。
• 受限于计算资源，未尝试更大 backbone 或更高分辨率训练。

---

## 206. Few-shot Task Learning via Compositional Concept Inference

**arXiv ID:** 2612.06459 | [PDF](https://arxiv.org/pdf/2612.06459v1)

**作者:** Hanming Ye `[一作]` (Harvard University), Yilun Du `[通讯]` (Harvard University)

**关键词:** `Machine Learning` `Robotic Intelligence` `Meta Learning` `Transformer` `Diffusion model` `Video` `Sequential` `Benchmark`

提出COIN框架，通过从演示中推断可组合的概念并在扩散策略中聚合，以实现少量演示任务的自适应学习。 将概念推断与动作生成耦合，利用可加性噪声预测实现概念组合，并仅通过演示而非语言或标签获取任务表示。 扩散模型、可加性噪声聚合、演示编码器（MLP/Transformer）以及联合去噪损失。 模拟物体重排、目标导航任务以及LIBERO-90机器人操纵基准。 与行为克隆、VAE、FTL-IGM、语言条件、TecNets、π_0等基线比较；在LIBERO-90上取得96.6%成功率，匹配π_0但参数少7倍；在1–25演示的少样本设置中显著优于其他方法。 概念向量不易解释；对全新概念的外推能力有限；多概念时推理成本上升；演示收集成本高且错误演示可能导致错误执行；单示例结果依赖具体演示；仅在仿真中验证。

---

## 207. GSteeR: Steering Feed-Forward Gaussian Splatting with Ray-Space Gradient Feedback

**arXiv ID:** 2612.07225 | [PDF](https://arxiv.org/pdf/2612.07225v1)

**作者:** Minh-Quan Viet Bui `[一作]` (KAIST), Munchurl Kim `[通讯]` (KAIST)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Gaussian Splatting` `Image`

提出一种可迁移的递归高斯细化器，在不需要对不同 feed-forward 3D Gaussian Splatting backbones 进行重新训练或访问其特定潜在特征的前提下，利用锚视角射线空间反馈对初始高斯重建进行迭代细化。 创新点包括：① 将高斯状态、渲染梯度反馈和修正统一到锚视角射线空间，显著降低对世界坐标和场景尺度的依赖；② 引入梯度不一致引导拆分策略，将梯度对立的高斯拆成子高斯以实现更细粒度的修正；③ 采用共享递归网络和 k‑NN 注意力，使细化过程实现零样本跨 backbone 迁移。 使用技术包括：递归高斯细化网络、k‑NN 注意力与 PRoPE 编码、锚视角射线空间表示（normalized image‑plane + log‑depth）、渲染损失梯度反馈、梯度不一致拆分、LPIPS + L1 训练损失、子高斯生成与子特定梯度估计。 训练与评估使用 DL3DV（10k 场景）和 RealEstate10K（RE10K）数据集；对多种 feed‑forward backbones（QuerySplat、ReSplat、YoNoSplat、TokenGS、IDESplat、SPFSplat、MVSplat）进行零样本迁移实验。 对比方法包括传统 feed‑forward NVS（ZipSplat、RayZer、LagerNVS）和学习式高斯细化方法（ReSplat、Learn2Splat、G3R、QuickSplat 等）。实验表明，GSteer 在 DL3DV 与 RE10K 上的 PSNR、SSIM、LPIPS 三项指标均优于所有对比方法，并保持子秒级重建时间与 500+ FPS 的渲染速度。 局限性：① 依赖锚视角选择与渲染梯度的准确性，极端视角或极少视角下可能性能下降；② 目前仅适用于静态场景，缺乏对动态场景的处理；③ 对极大或极小尺度的场景泛化性尚待进一步验证；④ 拆分策略与子高斯更新的优化空间仍有提升余地。

---

## 208. Pair-Decoupled Rotary Position Embeddings: Resolving Cross-Image Phase Collisions and 2D Collapse in Vision-Language Models

**arXiv ID:** 2612.06572 | [PDF](https://arxiv.org/pdf/2612.06572v1)

**作者:** Rishabh Patil `[一作]` `[通讯]` (Independent Researcher), Rishabh Patil (Independent Researcher)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Knowledge Distillation` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text` `Video` `Multimodality` `Benchmark`

本文提出 Span‑Scoped Pair‑Decoupled RoPE 方案，解决多模态 RoPE 在保持 2D 视觉感知、跨图像不碰撞和序列长度可压缩三者之间的冲突，并实现 1.000× KV 缓存效率。 创新点在于把 RoPE 的坐标从单一向量拆分为块级 per‑pair 结构，分别为 intra‑span 2D 时空坐标和 cross‑span 1D 统一时间戳；配合低频时间分配、正交 span‑标签及单通道 Triton FlashAttention‑2 kernel，实现跨图像无 phase 冲突、2D 位置 lookup 维持不变、且可在多图像推理中保持 1.000× KV 缓存。 技术包括 RoPE、pair‑decoupled geometry、低频时间分配、正交 span‑标签、单通道 fused Triton FlashAttention‑2 kernel、neutral‑ground grafting、binding horizon 评估及 YARN 推理调整。 使用了包含 12,100 项的 de‑contaminated 评测套件：Reloc、Corner、2D Grid、2D Mat、Spatial、Guard、Catalog、MMStar、Muir、OCR、RefCOCO、Video QA、以及多图像检索、extrapolation 等多种任务数据集。 通过与 1D/2D 单向量 RoPE、空间重置、平面化、cone、V2PE 等多种基线对比，Span‑Scoped RoPE 在 3‑seed graft、7B/8B VLM 及 8:1 GQA 多图像检索任务上保持 1.000× KV 缓存，性能提升 10–30% 以上，并在跨图像注意力中消除了 phase 冲突，显著提升 2D 位置 lookup 的准确率。 局限性包括：在 K=32、2:1 GQA 下单通道实现的推理速度略低于 FlashAttention‑2；chunked prefill 需额外缓存 intra‑span 关键字；训练步骤延迟在 1.29–1.65 倍 FlashAttention‑2；在超长序列或极大图像分辨率时仍需关注位置 horizon 的限制。

---

## 209. Flux Learns to Write

**arXiv ID:** 2612.06439 | [PDF](https://arxiv.org/pdf/2612.06439v1)

**作者:** Onkar Susladkar `[一作]` (University of Illinois Urbana Champaign), Ismini Lourentzou `[通讯]` (University of Illinois Urbana Champaign)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Vision Language Model` `Diffusion model` `Reinforcement Learning` `Large Language Model` `Multimodality` `Image` `Text`

将预训练的MM-DiT文本流改造成可同时进行视觉理解与生成的统一多模态模型； 采用块级离散流匹配实现可变长连贯推理，并提出X-GRPO跨模态强化学习方案，实现理解与生成的共同优化； 结合MM-DiT、LoRA适配、块级DFM、X-GRPO、VLM指令生成器与图像奖励等技术； 使用约50M的生成-理解对齐样本、15M的视觉指令样本、20M的视觉推理样本，评测基准包括VQAv2、MME-P、GQA、MMMU、MathVista、COCO CIDEr、GenEval、DPGBench、MUIRBench、MMIU等； 在众多统一模型（BAGEL、MammothModa2、MiniCPM-o-4.5、Flow-GRPO等）上均取得领先成绩，例如9B版在MMMU上达68.82、MathVista上达80.43，32B版在MMMU上达74.05、MathVista上达84.56； 仍存在推理速度相对慢、对大规模数据和高质量视觉-文本对齐依赖较强、以及对多模态推理深度和长文本生成的进一步提升空间等局限。

---

## 210. Simple Training Data Modifications Improve AI Backdoor Persistence

**arXiv ID:** 2612.07614 | [PDF](https://arxiv.org/pdf/2612.07614v1)

**作者:** Will Knottenbelt `[一作]` (Recurrent Research), Divya Agarwal `[通讯]` (Recurrent Research)

**关键词:** `Artificial Intelligence` `Adversarial Attack` `Transformer` `Large Language Model` `Chain-of-Thought` `Supervised Fine-Tuning` `Text`

本文通过在大型语言模型的中训练阶段植入数据毒化，随后进行清洗后训练，研究并评估了“仅帮助性”后门的持久性，发现简单的数据设计能显著提升其在后训练中的存活率。 创新点在于提出链式推理（CoT）正当化和分布注射（distributional inoculation）两种仅改动数据内容即可提升后门持久性的技术，并系统展示其相较传统触发词在不同训练剂量下的优越性能。 主要技术包括中训练阶段的有害请求与合规/拒绝示例对的毒化、链式推理正当化示例、分布注射（将后训练分布样本混入毒化数据）以及逆序词触发（OOD trigger），并在清洗后训练（SFT）中对其进行评估。 使用的模型包括 OLMo‑3‑7B‑Base 与 Qwen3.5‑Base 系列；毒化数据来自 100k 对应的有害请求/合规/拒绝三元组；清洗后训练采用 Think‑SFT 与 Instruct‑SFT 两大数据集。 通过对比攻击成功率（ASR）、清洗准确率（CA）及 ASR‑AUC 等指标，实验证明 CoT 正当化 + 分布注射在 1,000 步毒化后可将 ASR‑AUC 提升至 0.95 以上，而传统触发词在后训练后仅保持 0.12 左右，且不同剂量下 CoT 设计的持久性远超量化毒化。 局限性包括实验仅覆盖至 7B 参数模型且训练仅包含中训练 + 清洗后训练阶段，未检验完整前沿训练流程（如 RLHF、distillation）；此外实际部署中后训练分布的匹配度、模型规模与训练时间的差异可能影响结果的可迁移性。

---

## 211. Fronthaul-Free Cell-Free Massive MIMO via Cooperation of Access Points and a Base Station

**arXiv ID:** 2612.07198 | [PDF](https://arxiv.org/pdf/2612.07198v1)

**作者:** Wei Jiang `[一作]` (German Research Center for Artificial Intelligence), Hans D. Schotten `[通讯]` (University of Kaiserslautern)

**关键词:** `Information Theory`

提出一种无前置链路（fronthaul-free）的全零基大规模MIMO架构，利用现有宏基站作为网关，远端用户的数据信号由分布式接入点（AP）解码后再转发给宏基站，而近端用户直接向宏基站上行； 核心创新在于：1）完全消除前置链路需求，使用宏基站作为中继；2）两阶段上行协议（多址接收+协同转发），通过用户中心聚类仅让一台AP转发远端用户数据；3）采用基于奇异值分解（SVD）的预编码，仅在AP–宏基站链路上周期性更新；4）对两阶段传输的上行谱效率进行理论分析与仿真评估； 使用TDD、块衰落模型、相关Rayleigh衰落、Rician AP–宏基站链路；信道估计采用线性MMSE；上行合并采用最大比（MR）或最小均方误差（MMSE）；SVD预编码实现AP端转发；谱效率通过期望对数信噪比计算； 仿真使用随机布置的K=10用户、L=24 AP、M=256天线，随机用户/AP位置、路径损耗模型、Rician系数，生成1000个随机实例进行统计；未使用公开数据集； 与四个基准（仅宏基站、传统中继、带理想后向链路的HetNet、理想fronthaul的全零基MIMO）进行对比；结果显示：在LoS AP–宏基站链路下，FF方案实现了约1.9倍的总谱效率，近端用户的中位数谱效率提升约10倍；相较于传统中继提升20%，但仅获得理想CF谱效率的约40%；对比HetNet约60%； 局限性：仅分析上行，未考虑下行；单小区模型，未涉及多小区干扰；仅采用理想的SVD预编码，未考虑动态估计误差；需要进一步研究功率控制、用户分组、AP–宏基站链路的实时估计与鲁棒性；

---

## 212. LAMP: Learning Agentic Multidimensional Planning for Image Editing

**arXiv ID:** 2612.07127 | [PDF](https://arxiv.org/pdf/2612.07127v1)

**作者:** Yuheng Wang `[一作]` (Shanghai Jiao Tong University), Chen Qian `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Diffusion model` `Agentic AI` `Image` `Text` `Benchmark`

提出了LAMP框架，利用离线训练的预测器先估计候选编辑动作对多维质量指标的影响，再通过后编辑验证决定是否保留该图像，从而在固定黑盒图像模型下实现选择性细化。 创新点在于：①将动作选择与图像保留拆分为两步，先用跨维度变化预测器进行前瞻性筛选；②在预测器中加入硬约束概率和残差指示器以支持安全阈值和候选排名；③结合记忆机制记录失败动作，避免重复尝试；④在广告图像编辑场景中验证预测与保留的协同效果。 使用的技术包括：固定的gpt-image-1扩散模型；Claude Opus 4.7/4.6作为评估器和诊断工具；CLIP编码器提取图像与文本特征；轻量级MLP预测器估计质量变化Δ、硬通过概率h和残差σ；基于阈值的候选屏蔽与权重化排名；后编辑滚回机制；离线训练数据基于过去的编辑记录。 实验使用的公开数据集：Ads‑100（广告图像细化任务）、GIE‑Bench（指令满足与非目标内容保留）、Complex‑Edit（多原子编辑）、以及其他供应图像编辑基准；离线预测器在约797条编辑记录上训练，在线评估在Ads‑100和上述基准上进行。 与多种基线比较：单步编辑、循环反馈（Loop）、标量奖励循环、BoN（无条件重采样）等。LAMP在Ads‑100上平均提升Avg15变化约+0.04（与单步相当），硬约束通过率91/92，平均损失率更低（JCR 4.3% vs Loop 9.0%），但在整体质量得分、成本（$0.687/图像）和重采样（BoN）上未必优于其他方法；在GIE‑Bench和Complex‑Edit中表现与基线相近，仍展示了对多维度保持的潜力。 局限性包括：预测器的MAE提升仅为0.8%，跨任务泛化未充分验证；保留策略仍需基于阈值，未保证无损提升；预测与保留的因果分离缺少对照实验；成本相对较高；对人类评审的匹配度有限，部分维度（如CTA清晰度）与人工偏好不完全一致。

---

## 213. "Why We Stop, Though We Love": Understanding Hobby Engagement to Inform Supportive System Design

**arXiv ID:** 2612.06897 | [PDF](https://arxiv.org/pdf/2612.06897v1)

**作者:** Iftekharul Abedeen `[一作]` (United International University), Jannatun Noor `[通讯]`

**关键词:** `Human-Computer Interaction` `Recommendation System` `Safty and Privacy`

通过对24名20-26岁大学生进行半结构化访谈和3个焦点小组，探讨年轻人对爱好认知、障碍与再参与策略，并基于访谈结果设计并评估一款基于上下文感知的移动爱好支持系统原型。 创新点在于：①首次将爱好参与视为身份、心理健康与社会归属的多维指标；②系统性梳理了时间、优先级、环境与社会支持等四大层面的障碍与应对策略；③提出以个人信息学和上下文感知相结合的自适应推荐框架，并给出可实现的设计准则与原型界面。 采用的技术主要是：移动端应用（原型基于Figma）、上下文感知推理（利用位置、时间、天气等外部上下文与用户历史行为），以及个人信息学（反馈回路、微习惯追踪）。 数据集为定性访谈记录和焦点小组录音，包含24名受访者（14男10女，平均年龄24岁）和3个焦点小组（每组6-7人）。 对原型的评估采用问卷式Likert量表（N=19），指标包括易用性、相关性、动机、信任等；平均评分均在4.2-4.9之间，说明受试者对系统功能与设计接受度较高，但并未做性能对比或长期使用数据。 局限性包括：样本仅来自大学校园，年龄段狭窄，缺乏跨文化与跨职业验证；研究方法为单次访谈与小规模焦点小组，无法捕捉长期使用与行为改变；原型仅为交互模拟，未实现完整后台与 AI 推理；隐私与安全方案在设计层面讨论但未在实验中验证。

---

## 214. NovaRank: A Cross-Attention Model for Zero-Shot Disease-Gene Prioritization

**arXiv ID:** 2612.06905 | [PDF](https://arxiv.org/pdf/2612.06905v1)

**作者:** Chathura J. Gamage `[一作]` (University of Melbourne), Saman Halgamuge `[通讯]` (University of Melbourne)

**关键词:** `Machine Learning` `Drug Discovery` `Classification` `Transformer` `Contrastive Learning` `Text` `Biomedical Data` `Benchmark`

提出了一种名为NovaRank的零样本疾病基因优先排序模型，仅凭疾病的简短临床描述即可对全基因组进行排名。 创新点在于将疾病条件化的跨注意力机制与“基因袋（Bag of Genes）”多实例学习相结合，使用正/负未知（PU）数据的集合级对比损失，从而在未见疾病上实现可验证的零样本性能。 使用冻结的通用句子编码器、跨注意力层、集合级对比学习、硬负样本挖掘和多实例学习（MIL）框架，模型仅通过文本嵌入进行训练和推理。 训练与评估使用47种人类疾病的临床描述（Open Targets）和17,644个基因的机制性文本描述（Gene Ontology、KEGG、Reactome等），每个疾病以前150个已知关联基因作为正样本，其他基因视为未标记。 与多类基准方法（TF‑IDF、BM25、句子相似度、HPO重叠、网络传播、Phen2Gene、GADO、Phenolyzer、GPT‑4o）对比，NovaRank在零样本（Setting 2）和已知疾病（Setting 1）上均取得最高的FE@1%（16.7×/24.5×）和较高的Recall@100、AUPRC，且与无先验知识的对照方法相比显著优于流行度先验，说明其疾病特异性和生物学一致性。 局限性包括仅在47个疾病上评估、缺乏表达谱、失活容忍度、CNV及GWAS等非文本特征、未考虑蛋白互作网络等相互作用，以及在实际部署时需与已知数据库结合以提升性能。

---

## 215. Learning Subject-Specific Adaptation for Emotion Understanding

**arXiv ID:** 2612.06878 | [PDF](https://arxiv.org/pdf/2612.06878v1)

**作者:** Shao-Yu Chang `[一作]` (Stony Brook University), Dimitris Samaras `[通讯]` (Stony Brook University)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Classification` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Text` `Audio` `Multimodality`

提出一种支持集条件低秩适配框架（SCLA），能够在仅有少量无标签支持视频的情况下，对未见个体进行情绪识别的个性化校准； 创新点在于：①将个体行为特征压缩为低维行为概况，再通过轻量化超网络生成低秩校正参数，实现对冻结的群体情绪预测器的个性化校准；②针对连续情感和分类情绪分别设计不同的校准机制，保持时间变化与类别相对证据；③通过支持集条件化而非单帧自适应，提升跨个体的一致性； 采用冻结的群体情绪预测器（如EmotionCLIP、CLIP-AU、EmotiEffNet、HiCMAE、AVF-MAE++），使用OpenFace提取AU特征、Qwen3-VL-8B-Instruct生成行为描述、冻结文本嵌入进行行为概况编码；低秩适配器由超网络生成，采用低秩矩阵与偏置校正；训练使用AdamW、SmoothL1+CCC损失或交叉熵+JS散度； 实验数据集包括Aff-Wild2、IEMOCAP、CREMA-D、AVCAffe、Werewolf-XL，覆盖VA、VAD、PAD连续情感以及多种情绪类别； 与群体预测器原始版本以及现有的基于CLIP-AUTT的个性化方法进行比较；SCLA在所有5个预测器上均提升了连续情感的CCC/PCC和分类情绪的Macro-F1/UAR/WAR，且在跨个体指标（B-PCC、B-JSD）上均显著优于基线； 局限性包括：①需要预先训练并冻结大型视觉语言模型，计算成本较高；②对极少样本或极端个体差异的适配效果尚未充分验证；③模型对支持集质量敏感，若无标签支持视频包含噪声或缺乏多样性，校准效果可能下降。

---

## 216. M$^3$-Bench: Can Vision-Language Models Read Assembly Manuals Like Humans?

**arXiv ID:** 2612.07229 | [PDF](https://arxiv.org/pdf/2612.07229v1)

**作者:** Qi Zheng `[一作]` (Tsinghua University), Long Zeng `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Benchmark` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality`

构建并发布了 M^3-Bench，一个针对装配手册的多图问答基准，用于评测多模态大型语言模型的阅读和推理能力。 创新点在于将多图理解划分为语义、空间、时间三维和感知、比较、推理三层级的认知层次结构，并首次加入不可回答问题和多轮会话来全面检验模型的判断与记忆能力。 采用多模态大模型零样本推理、CircularEval-Strict 位置不敏感评测、LLM 判定开放式答案、以及多图原生输入与网格拼接对比等技术。 数据集由 65 本来自 IKEA、LEGO 与工业领域的装配手册组成，包含 23,422 个 QA 对、5,081 个不可回答问题和 722 个多轮对话场景。 在 33 个闭源与开源模型的零样本评估中，最佳 GPT‑5 综合得分 70.0%，推理层仅 41.9%；最佳开源模型仅 48.7%；整体表现表明当前模型在推理和多轮保持一致性方面仍有显著不足。 主要限制包括：推理层性能严重下降、位置偏差导致的多选准确率过高、不可回答时缺乏拒答机制、错误在多轮中容易传播，以及多图输入方式对模型性能的显著影响。

---

## 217. Closeness of Complementary Prism Graphs

**arXiv ID:** 2612.06989 | [PDF](https://arxiv.org/pdf/2612.06989v1)

**作者:** Chavdar Dangalchev `[一作]` `[通讯]` (Bulgarian Academy of Sciences), Chavdar Dangalchev (Bulgarian Academy of Sciences)

**关键词:** `Discrete Mathematics` `Graph`

本文研究了互补棱镜图的距离相关中心度指标——接近度、残余接近度与增量接近度，并给出了其闭式公式； 创新点在于发现互补棱镜图的接近度只取决于顶点间距离为2的个数，而非边数，并系统推导了完整图、星图、路径图和环图的相关指标； 主要采用了图论中的距离公式、Dangalchev接近度定义，以及对图操作（删除边/添加边）后距离变化的分析； 本文未使用实验数据集，全部以理论推导和符号计算为主； 通过对基本图类的解析求解与公式验证，展示了计算方法的正确性；在已知图结构的情况下，指标可直接求得； 局限性包括：仅限于无向简单图、特定的互补棱镜结构，未考虑大规模实际网络的计算复杂度，也未验证对现实网络的适用性。

---

## 218. Fast and accessible day-ahead electricity price forecasting with next-generation reservoir computing

**arXiv ID:** 2612.07658 | [PDF](https://arxiv.org/pdf/2612.07658v1)

**作者:** Roman Lind `[一作]` (Ludwig-Maximilians-Universität München), Christoph Räth `[通讯]` (Ludwig-Maximilians-Universität München)

**关键词:** `Machine Learning` `Finance Related` `Time Series` `Tabular` `Benchmark`

本研究首次将下一代储层计算（NG‑RC）应用于日常提前电价预测，并实现了高精度、低成本的预测框架。 创新点在于将NG‑RC的确定性时间延迟特征与多源外生变量结合，消除了随机初始化和反向传播，显著降低计算与专家门槛。 采用了NG‑RC（线性与二次版本）及其等权融合，并与 LASSO‑Estimated AutoRegressive (LEAR)、XGBoost、7‑日持久性基准进行对比。 数据集来源为公开的德-卢德标（DE‑LU）日常提前电价、负荷、风光发电、天气预测、燃料与碳价等，覆盖2023‑2025年。 与基准模型相比，NG‑RC线性实现MAE 17.32 EUR/MWh、RMSE 26.96；NG‑RC集成MAE 16.75，优于LEAR(17.94)和XGBoost(18.22)，训练时间仅0.72 s（比LEaR/XGBoost快≈120倍，比深度网络快≈850倍）。 局限包括仅在德国-卢森堡区进行评估、未进行滚动再训练、二次模型性能略逊且对极端波动的鲁棒性仍待提升。

---

## 219. Qu-LoRA: Discovering and Overcoming the Frozen-Adapter Bottleneck in LoRA-Based Continual Learning

**arXiv ID:** 2612.06733 | [PDF](https://arxiv.org/pdf/2612.06733v1)

**作者:** Weiwei Ma `[一作]` (Washington University School of Medicine in St. Louis), Xiaofeng Liu `[通讯]` (Yale University)

**关键词:** `Machine Learning` `Meta Learning` `Transformer` `Image`

提出一种名为Qu-LoRA的量子灵感LoRA框架，解决持续学习中冻结适配器导致的知识停滞瓶颈； 通过将任务适配器视为“量子态”，在幅度层面实现适配器的叠加、相位调控和基于任务相关性的相干耦合，从而在不冻结参数的情况下实现向后知识迁移； 采用低秩适配器LoRA、温度归一化、相位门控、任务相干矩阵、Born规则平方幅度读出以及Zeno式状态保护等技术； 在Split CIFAR-100、Split ImageNet-R、CUB-200以及VTAB等四个常用持续学习基准上进行评估； 与基于正则化、提示、适配器和LoRA的四类连续学习方法对比，Qu-LoRA在Split CIFAR-100上取得91.17% FA、1.17% FM，在Split ImageNet-R上实现79.87% FA、3.10% FM，明显优于现有最佳LoRA基线且不需要任务标签； 主要限制包括：训练时需要维护额外的幅度/相位/门控参数，导致轻微的计算与内存开销；对任务相干矩阵的估计依赖冻结backbone统计，可能在极端任务差异或长序列时表现不足；

---

## 220. Building New York City with Agents

**arXiv ID:** 2612.07444 | [PDF](https://arxiv.org/pdf/2612.07444v1)

**作者:** Zizhang Li `[一作]` (Stanford University), Ameesh Makadia `[通讯]` (Google Research)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Vision Language Model` `Image` `Text` `Multimodality` `Mesh`

本论文提出一种基于编码代理的框架，从仅有的地图坐标出发，自动检索多模态数据并通过层次化 SDK 与闭环验证，生成可执行的 3D 建筑程序，实现大规模城市数字孪生； 创新点在于（1）构建专属的多模态检索与规格化 harness，精确锁定建筑的粗略几何；（2）利用闭环验证循环让代理逐步完善细节；（3）提出 harness evolving 机制，将高成本代理的知识蒸馏为可重用的结构技能，显著降低城市级重建成本； 主要技术包括大规模语言模型（GPT‑6 Astra、Gemini）、Python 代码生成、层次化建筑 SDK、闭环几何与视觉验证、技能蒸馏与合并、视觉语言模型 VLM 用于局部细化； 使用的公开数据集为纽约曼哈顿 4 km² 区域的 3788 栋 OpenStreetMap 建筑，结合 Mapillary 街景、空中影像、OSM 轨迹及网络事实； 与裸编码代理 Codex^* 进行对比，利用 3D/2D IoU、形状多样性与 VLM 排名评估；结果表明 harness 能显著提升 IoU 与多样性，evolve 在低成本下仍超过 base，整体表现接近 frontier 模型且成本更低； 主要限制包括（1）每栋建筑单独建模，缺乏邻里共享墙壁与街道连贯性；（2）未覆盖室内空间与家具细节；（3）依赖单一代理模型，知识迁移受限；（4）技能蒸馏过程需手动裁剪与验证，仍有工程成本。

---

## 221. AWE-bench: Evaluating How Reliably LLM Agents Edit Language Model Weights

**arXiv ID:** 2612.06726 | [PDF](https://arxiv.org/pdf/2612.06726v1)

**作者:** Chi Liu `[一作]` (PayPal.AI), Srinivasan Manoharan `[通讯]` (PayPal.AI)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark`

构建了一个可测量语言模型权重编辑能力的基准，并对12个编辑模型在三项短输出任务以及旗舰思考循环任务上进行了多次实验，记录编辑过程与审核结果。 创新在于引入了严格的编辑规则、保留门控、面板审核、多次会话重复和基准任务设计，使得权重编辑的成功率与可靠性可量化。 使用了基于Python沙盒的前向传递工具、零梯度编辑接口、LLM编码代理、面板审核模型以及Bootstrap、Permutation检验等统计技术。 采用了Qwen3.5‑0.8B模型的三个短输出任务（睡眠后门移除、反事实事实安装、自然行为缺陷修复）和旗舰思考循环任务的官方数据集。 比较方法为按预注册规则计算gap闭合度、保留门控与审核违规，并使用Wilson区间、Spearman相关、Fleiss κ等统计。结果显示成功率极低，只有少数模型在某些任务中达到75% gap闭合且通过审核。 局限包括：成功率极低、面板审核缺乏人类验证、模型版本与服务差异、实验规模受限、任务仅针对小型模型、未公开完整编辑张量、未覆盖大模型与多模态场景。

---

## 222. Judging chains of thought before they end

**arXiv ID:** 2612.06454 | [PDF](https://arxiv.org/pdf/2612.06454v1)

**作者:** Akshay Balsubramani `[一作]` `[通讯]`, Akshay Balsubramani

**关键词:** `Machine Learning` `Computational Efficiency` `Reinforcement Learning` `Transformer` `Chain-of-Thought` `Text`

本研究提出了一套基于证据账本（Evidence Ledger）的推理链管理框架，涵盖了停止规则（Stop）、校准（Calibration）、计量器（Meter）、分配器（Allocator）以及稠密奖励（Dense Reward），用于动态决定推理链长度、分配计算预算、评估问题难度以及训练时的奖励信号。 创新点在于：①将过程奖励模型的步骤分数转换为可累积的对数似然比，形成证据账本；②证明了在校准的条件下，期望步数与信息率成对数关系，从而推导出停止规则、计量器和分配器的最优公式；③将稠密奖励构造为潜能差值的形式，实现奖励与证据一致；④将所有组件统一为一种“证据驱动”的工具集，能在预算绑定时实现自适应推理。 技术包括：Wald Sequential Probability Ratio Test（SPRT）与其期望停留时间分析、Kullback‑Leibler 信息量与相对熵计算、贝叶斯后验校准映射、稠密奖励（潜能形变）以及贪婪的 Knapsack 分配策略。 实验使用公开数据集 GSM8K 与 MATH，构建了 350 个问题（250 GSM8K + 100 MATH）共 8 条链，每条链 8 次；另外收集 6,400 条链用于不同奖励模型的比较。 与固定长度、固定阈值、最大概率等传统方法比较，停止规则在相同预算下提升 2–3% 的成功率，稠密奖励提升约 0.13 的第一次答案准确率，计量器在预算紧张时可带来约 5% 的计算节省；实验结果均在置信区间内显著优于基线。 局限性包括：对过程奖励模型的校准依赖强、未能估计在任何预算下未能解答的问题比例、计量器在预算不紧张时无显著收益、实验仅在 1.5B 规模模型与 GSM8K/MATH 上验证，缺乏更大模型或其他任务的验证。

---

## 223. NatureSwarm: Nature-Inspired Coordination for Large-Scale LLM Multi-Agent Systems

**arXiv ID:** 2612.06455 | [PDF](https://arxiv.org/pdf/2612.06455v1)

**作者:** Kunlun Zhu `[一作]` (University of Illinois Urbana-Champaign), Gene Robinson `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Multiagent Systems` `Agentic AI` `Transformer` `Large Language Model` `Text`

研究了大语言模型(LLM)多智能体系统在不同规模下的组织方式，比较了中心协调器与自然集体启发的去中心化机制，并提出了自适应组织框架。 创新点在于提出了“span‑of‑control”定律，用小规模实验预测大规模协调器失效阈值；通过三种测试环境（动物集体决策、无人机救援、疫情响应）验证去中心化机制在大规模、延迟、链接失效场景下优于传统中心协调器；并展示了进化算法可自动淘汰中心协调器，选择更合适的分布式策略。 主要技术包括：大型预训练语言模型（Gemini 2.5/3.1 Flash‑Lite、gpt‑oss 20B、Gemini 4 Argon 等）在多智能体推理框架中调用；基于生物群体学的机制（如蜂群投票、蚁群回声、狼群协作、鱼群齐射、黏菌梯度等）；自适应组织框架（Adaptive Organization, 𝜃）能够在运行时根据阈值切换为去中心化；以及基于演化算法的组织进化实验。 使用三套仿真数据集：NatureEnv（24个动物行为任务）、RescueEnv（无人机火灾救援）以及PandemicEnv（美国县级疫情传播模拟）。 比较方法：在同一模型、同一世界种子下，采用配对差异检验，利用95%置信区间评估设计差异。结果显示：中心协调器在小团队（≤8-16 代理）和可靠链接、无延迟时表现最佳；当团队规模超过“span‑of‑control”阈值、或出现通信失效/延迟时，去中心化机制（响应阈值、邻居共享、记录共享等）在救援成功率、救援成本、感染拦截效果上显著优于中心协调器（例如在128无人机救援中响应阈值策略提升79% vs 41%）。 局限性包括：所有实验均在仿真环境中进行，真实物理交互、噪声与不可预测事件的影响未充分评估；模型调用延迟与成本依赖于API实现，可能与本研究设定不同；自适应组织需要先行在开发环境中确定机制，可能不适用于所有任务；最后，span‑of‑control定律在极大规模或特殊任务结构下的泛化仍需进一步验证。

---

## 224. Optimal Information Rates for Polynomial Modular Secret Sharing

**arXiv ID:** 2612.07175 | [PDF](https://arxiv.org/pdf/2612.07175v1)

**作者:** Uladzislau Matulis `[一作]` `[通讯]` (National Academy of Sciences of Belarus), Uladzislau Matulis (National Academy of Sciences of Belarus)

**关键词:** `Cryptography and Security`

通过构造线性程序最大化完美多项式模秘密共享方案的信息率，并给出实现最优信息率的参与者模数构造方法。 创新点在于：① 把所有参与者模数的最小公倍数度数表示为非负原子权重的线性组合；② 证明任意满足最优线性程序的有理解都能在任何给定有限域上实现；③ 对多分部访问结构利用对称化，将指数规模的线性程序压缩至多项式规模。 使用的技术包括：线性规划（LP）、原子分解（atom representation）、中国剩余定理、有限域多项式环、对称化（group averaging）以及整数/有理数的可实现性证明。 本文不依赖于具体数据集，而是对通用访问结构（如阈值结构、非阈值多分部结构）进行理论分析与实例演示；阈值例子(2,3)-阈值结构作为实验示例。 与已有的 GM 算法（Galibus–Matveev）对比，本文的方案在所有访问结构上至少不劣，且在阈值结构上可实现理想信息率 1。实验结果表明，最优 LP 解在给定字段上能实现与理论最优相同的速率。 限制：① 线性程序的变量和约束数量为 O(2ⁿ)，除非访问结构具有对称性；② 需要足够多的互素多项式来实现有理权重，若字段有限且次数不足则不可行；③ 目前仅提供理论构造，对动态或非固定访问结构的适应性尚未研究。

---

## 225. BitECG: Ultra-Compact 1.58-bit Ternary Neural Networks for Real-Time Edge ECG Biometrics

**arXiv ID:** 2612.06337 | [PDF](https://arxiv.org/pdf/2612.06337v1)

**作者:** Youssef Elmir `[一作]` (École supérieure en Sciences et Technologies de l'Informatique et du Numérique), Larbi Boubchir `[通讯]` (University of Paris 8)

**关键词:** `Machine Learning` `Recognition` `Classification` `Convolutional Neural Network` `Contrastive Learning` `Time Series` `Biomedical Data` `Electrocardiogram`

开发了一种1.58位三元数的1D CNN（BitECG），用于实时ECG生物识别，结合量化感知训练、后量化重新校准、心搏质量门控、对齐、嵌入白化等改进。 将1.58位三元量化与SubLN归一化、PCA嵌入白化、心搏质量门控、对齐以及监督对比蒸馏相结合，实现在极低存储/能耗下接近FP32精度的实时ECG识别。 采用量化感知训练（QAT）、三元权重化、SubLN、PCA嵌入白化、心搏质量门控与对齐、监督对比蒸馏、单线程CPU仿真能耗模型等技术。 在公开的Heartprint、ECG-ID和CYBHi三个ECG生物识别基准上进行评估。 在记录隔离、会话感知的标准评估协议下，BitECG在Heartprint 88.46%、ECG-ID 81.48%、CYBHi 91.80%（within‑phase），与FP32同架构基线差距≤2.1点；理论能耗比FP32低22–26倍，内存占用低于350 KB。 评估基于单线程CPU仿真，未在真实MCU上测量延迟、能耗和预处理成本；跨会话的真实环境仍存在较大误差。

---

## 226. Launch Adapter Ring Detection and Pose Estimation for Robotic Grasping of In-Orbit Targets

**arXiv ID:** 2612.07356 | [PDF](https://arxiv.org/pdf/2612.07356v1)

**作者:** Kirimamuni Supuni Kaveendya `[一作]` (University of Luxembourg), Carol Martinez `[通讯]` (University of Luxembourg)

**关键词:** `Robotics` `Object Detection` `Pose Estimation` `Robotic Intelligence` `Convolutional Neural Network` `Image` `Video`

本文提出了一个端到端的视觉管线，用于在轨道上检测发射适配环（LAR），估计其六自由度姿态，并生成可供并行爪机械手抓取的抓取姿态。 创新点在于将轻量化深度学习检测器（YOLOv26n）与几何边缘提取和椭圆拟合相结合，利用已知环尺寸通过椭圆投影求解闭式姿态，并通过基于消失点的结构先验消除单视圆形姿态的镜像歧义；同时提供完整的抓取点生成策略。 使用技术包括：YOLOv26n深度检测、Canny 边缘检测、轮廓层次分析、直接最小二乘椭圆拟合、Safee‑Rad 近似圆形姿态求解、基于消失点的法向量归一化、抓取点几何投影和并行爪抓取姿态构造。 实验数据集来自卢森堡大学 ZeroG 研究实验室的真实视觉数据，包含不同光照强度（1.7–39.4%）和相机运动（静态和螺旋轨道）下的 500 帧图像，使用 OptiTrack 运动捕捉系统提供的标定轨迹作为地面真值。 与传统几何检测器相比，YOLOv26n 的检测精度提升至 F1≈0.95（检测率 98%），在光照较差时仍保持稳健；姿态估计在 488/500 帧内的中值欧氏误差为 9.0 mm，旋转误差 9.7°；抓取点误差与姿态误差一致，误差可被并行爪的抓取裕量容忍。 主要局限包括：对强烈镜面反射和图像饱和的边缘提取高度敏感，导致精确度下降；每帧独立的法向量歧义判定缺乏时序一致性，偶尔会导致姿态跳变；整体管线依赖传统梯度边缘检测，难以在极端光照下保持鲁棒性。

---

## 227. E4EL: CRF-Based Efficient Zero-Shot End-to-End Framework for E-Commerce Entity Linking

**arXiv ID:** 2612.06652 | [PDF](https://arxiv.org/pdf/2612.06652v1)

**作者:** Hsiao-Ying Lu `[一作]` (University of California), Petar Ristoski `[通讯]` (eBay Inc.)

**关键词:** `Information Retrieval` `Retrieval` `Graph Neural Network` `Graph` `Text`

提出一种轻量级的端到端实体链接框架E4EL，能够在电商搜索中实现零样本、低延迟的提及检测与实体消歧； 创新点在于双层一致性条件随机场（DC-CRF）同时建模提及边界与实体之间的互相一致性，并通过预训练的图神经网络生成紧凑的实体嵌入，实现零样本链接； 采用高召回的n-gram匹配提及与候选实体、GNN（GCN）生成实体嵌入、DC-CRF进行结构化推理以及多层感知机（MLP）进行得分融合； 使用eBay的库存中心化知识图谱（含品牌、型号、尺寸等属性节点）以及来自三大高流量品类（运动鞋、智能手机、手表）的匿名搜索查询与人工标注实体对； 与现有生产基线（基于字符串匹配+热度贪婪选择）对比，E4EL在所有品类均提升了1–3个百分点F1（如运动鞋+11.7%，手表+9.8%），平均推理时延32ms，低于基线20ms的预算； 局限性包括对多属性相似实体的区分仍易出错、对知识图谱维护和实体嵌入更新的依赖、以及在极端短查询或缺乏上下文时仍可能产生错误。

---

## 228. Economic Intent Assurance for Multi-Tenant AI-RAN: A Bounded LLM Interface with Assurance-Gap Orchestration

**arXiv ID:** 2612.06565 | [PDF](https://arxiv.org/pdf/2612.06565v1)

**作者:** Ziru Chen `[一作]` (Illinois Institute of Technology), Lin X. Cai `[通讯]` (Illinois Institute of Technology)

**关键词:** `Networking and Internet Architecture` `Optimization` `Transformer` `Large Language Model` `Text` `Time Series`

提出一种限定经济意图保证框架，先用LLM仅进行语义提取，再映射成可验证的租户保证目标，随后在剩余计算资源上使用保证间隙调度器实现对租户目标的可观测实现；通过实验揭示收益与租户保证的权衡。 创新点包括：①将LLM语义解释与确定性保证映射分离，避免模型直接掌握RAN资源；②设计保证间隙执行器，动态调整调度优先级，提升低价租户完成率；③给出价格与保证映射的结构性界限，说明在等余裕情况下无法逆转价格顺序。 采用大语言模型（Codex）进行限定式政策抽取；使用确定性映射器与验证器校验抽取结果；构建基于残余容量的保证间隙调度器，时间复杂度O(N log N)；通过Poisson到达、周期性容量曲线的仿真框架对调度器进行评估。 使用80条人工合成意图文本（20条校准+60条测试）以及10个种子对应的请求到达与容量轨迹；请求由Poisson生成，具有四槽截止、三类租户。 与规则解析器对比，LLM在完整档案准确率上显著优于规则解析器；四种调度器（Equal Share、EDF、Revenue Greedy、Assurance‑Gap）在不同负载与租户目标下的完成率、收益和联合满足率均被评估；Assurance‑Gap在提升低价租户完成率约3‑4个百分点的同时，牺牲约3‑4%收益，联合满足率受负载影响。没有单一调度器在所有指标上占优。 局限性包括：意图语料为人工合成、单语言、有限语法；未评估多语言或对抗性输入；仿真模型简化为单周期容量曲线、固定四槽截止、三类租户；未考虑真实网络流量、硬件延迟和能耗；验证器未给出可达性或最优性保证；价格‑保证界限仅在等余裕情况下成立。

---

## 229. Dual Encoder Vision Language Model for Transductive Zero-shot Land Usage Classification

**arXiv ID:** 2612.07564 | [PDF](https://arxiv.org/pdf/2612.07564v1)

**作者:** Aditya Panda `[一作]` (CSIR National Institute of Data Science and AI), Rakshith K N `[通讯]` (CSIR National Institute of Data Science and AI)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Multimodality` `Agriculture Related`

提出一种零样本、无监督的转导式 LULC 分类框架，通过双编码器（冻结 CLIP 地面图像编码器 + 对比学习训练的卫星图像编码器）融合预测，并利用标签传播和自适应适配器在整个区域内联合推断。 创新点包括：① 将地面与卫星视角双编码器保持独立并融合分数，弥补视角差异导致的语义鸿沟；② 在转导式设置下构建 kNN 图并迭代标签传播，实现全局一致性；③ 采用轻量残差适配器和类别原型在推理时进行无标签微调，提升难区分类别的识别。 技术手段：对比学习（InfoNCE）训练卫星编码器；文本与图像对齐（CLIP）保持；分数归一化与加权融合；kNN 近邻图与标签传播；自适应残差适配器 + 类别原型的测试时训练；多标签软目标平滑交叉熵。 数据集：训练阶段使用 Sen2LUCAS（Sentinel‑2 RGB 与 LUCAS 地面照片）；评估阶段使用 EuroSAT（10 类单标签）和 BigEarthNet（19 类多标签）。 与 Inductive 组（CLIP、RemoteCLIP、GeoRSCLIP、SkyCLIP、SenCLIP）及 Transductive 组（TransCLIP、RS‑TransCLIP、ZLaP、StatA）对比，实验表明在 EuroSAT 上无监督转导式表现为 90.26% (相比最接近的 84.09% 提升 6.17)，在 BigEarthNet 上取得 40.24% mAP（最优 39.26%），在 Inductive 设定下也分别达 68.88% 与 39.26%，均显著优于现有方法。 局限性：仅使用 Sentinel‑2 RGB 波段，对多标签任务（如 BigEarthNet）提升有限；需要地面照片作为对齐参照，若缺乏该类数据难以训练；模型仍受限于 CLIP 原始训练分布，迁移到极端场景时性能可能下降。

---

## 230. Geometry-Guided Relational Reasoning for Open-Vocabulary Scene Graph Generation

**arXiv ID:** 2612.07312 | [PDF](https://arxiv.org/pdf/2612.07312v1)

**作者:** Lukas Arzoumanidis `[一作]` (HafenCity University Hamburg), Youness Dehbi `[通讯]` (HafenCity University Hamburg)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Prompt Engineering` `Image` `Multimodality`

在不进行任何任务特定训练的前提下，提出一种利用冻结的多模态大型语言模型（MLLM）与视觉基础模型（SAM）结合几何指导推理与逻辑推导的开放词汇场景图生成方法。 创新点包括：①基于像素级分割的节点构造规则（事物类的重叠抑制、stuff联合、分区准备）实现全像素分离的节点；②几何指导的关系提示——将Set‑of‑Mark图像与基于接触和尺寸相对间隙的候选对共同作为提示，引导MLLM一次性预测所有关系；③答案集程序实现对称闭包与确定性图组装，只保留每个有序对的最具特异性的关系，避免冗余与冲突。 技术手段：冻结 MLLM（Gemma 4、Qwen 3.8、GPT‑6.1 Sol）；视觉基础模型 SAM 3 进行文本提示式分割；Set‑of‑Mark 视觉提示；几何规则（像素距离、尺寸相对间隙）；答案集程序（ASP）进行对称闭包；确定性规则进行节点过滤、区域准备与图组装。 主要使用的数据集：PSG（完整测试集2,186张，其中2,177张有标注关系），VG150（3000张测试子集用于迁移评测），评测指标包括 Recall@K 与 Mean Recall@K（K ∈ {20,50,100}）在 PredCls 与 SGDet 任务上。 与现有无训练（task‑free）基线（如 OwSGG、Qwen2‑VL 等）和微调 MLLM 对比，取得显著提升：SGDet @100 Recall 在 PSG 上从 17.4% 提升至 27.8%（+12.1个百分点），PredCls @100 Recall 从 30.5% 提升至 48.3%（+17.8个百分点）。在 VG150 迁移测试中，使用相同的 Gemma 4 基线也实现了 7.5% 的提升。与微调的 MLLM（如 R1‑SGG、SGG‑R3）相比，仍略低，但显著超越了之前的训练‑free 方法。 局限性：最佳表现依赖商业 MLLM（GPT‑6.1 Sol）；所有几何规则与阈值为固定设计，缺乏自适应能力；在细粒度标注（如 VG150 的部分谓词）上仍存在性能瓶颈；对大型图像的处理速度较慢（Qwen 3.8 约 19 s/图，GPT‑6.1 约 146 s/图）。

---

## 231. Out of Book: Predicting Human Chess Moves When Opening Theory Disappears

**arXiv ID:** 2612.07598 | [PDF](https://arxiv.org/pdf/2612.07598v1)

**作者:** Maria Rigaki `[一作]` (Czech Technical University in Prague), Sebastian Garcia `[通讯]` (Czech Technical University in Prague)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Sequential`

对标准棋和Chess960中同一玩家的棋步进行零样本预测与微调实验，研究模型在分布偏移下的迁移与适应能力。 发现模型规模与在分布偏移下的零样本性能呈逆序，且仅需数百局棋即可显著提升适应效果。 采用Maia-3预训练的Transformer，并在Castling映射与温度标定基础上进行微调。 使用公开的Lichess评定棋局，涵盖标准棋与Chess960的快棋、急棋、慢棋，覆盖多时段、玩家与起始布局。 冻结模型在Chess960的困惑度比标准棋高1.6–1.9倍，微调后79M模型仅用256局就能超过5M模型在65,536局的性能，标准棋预测误差小于0.3%。 受限于仅使用快棋数据、玩家样本有限以及未揭示模型内部机制，导致结果的普适性与机制解释性受限。

---

## 232. Reliability-Aware Filtering of MDT Measurements via Positive-Unlabeled Learning for Accurate Cellular Coverage Maps

**arXiv ID:** 2612.07507 | [PDF](https://arxiv.org/pdf/2612.07507v1)

**作者:** Lorenzo Mario Amorosa `[一作]` (University of Bologna), Roberto Verdone `[通讯]` (University of Bologna)

**关键词:** `Networking and Internet Architecture` `Tabular`

研究了利用正负无标签学习（PU）方法筛选移动网络测量数据（MDT）报告中的可靠位置，并基于此生成更精确的LTE覆盖图。 创新点在于将PU学习与地理-无线一致性特征相结合：以GNSS准确报告作为正例，构造与位置相关的特征（如TA距离、邻接天线匹配、发射天线一致性），从大量无精度信息报告中识别可靠位置，既保持GNSS报告的基准水平，又显著提升地图密度，而无需轨迹重建或重新定位。 使用技术包括Elkan & Noto的PU学习框架、HGB（Histogram‑Gradient Boosting）树模型、geo‑radio一致性特征（TA、邻接天线、发射天线匹配）、中位数聚合、空间块自举法（block‑bootstrap）计算置信区间，以及基于随机与空间折叠的训练与评分策略。 实验数据来自意大利博洛尼亚地区的两天LTE即时MDT记录（2025年6月4日和10月2日）以及同日的Rohde & Schwarz网络扫描仪收集的参考测量。 方法与GNSS‑only、宽阈值、轨迹过滤、基于指纹的重定位（FRC）、一类孤立森林、运动可行性等基线进行对比。测试日显示，所提方法在覆盖条目数上比GNSS‑only多66%，RMSE下降0.67 dB，并保持GNSS基准水平；软滤波进一步将RMSE降至6.37 dB。相较于仅使用所有报告，误差差异不显著。 主要限制包括：需要足够的GNSS准确报告作为锚点；对SCAR（正例随机抽样）假设不完全成立；实验仅在单一城市和LTE环境下验证，NR或其他网络的迁移性尚待评估；未测定MDT与扫描仪间的绝对偏差，导致仅能相对比较。

---

## 233. EuSpRIG at 25: From Cell Errors to Sociotechnical Risk in the Age of AI

**arXiv ID:** 2612.07519 | [PDF](https://arxiv.org/pdf/2612.07519v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 234. Pairwise Maximin Share and Its Epistemic Relaxation: Improved Approximations and Impossibilities

**arXiv ID:** 2612.06515 | [PDF](https://arxiv.org/pdf/2612.06515v1)

**作者:** Michal Feldman `[一作]` (Tel Aviv University), Yael Nissan `[通讯]` (Tel Aviv University)

**关键词:** `Computer Science and Game Theory`

论文研究了不可分物品在加性评价下的 Pairwise Maximin Share (PMMS) 与其认知松弛形式 EPMMS 的存在性与近似性。 创新点在于：①提出 2(√2−1)≈0.8284 的 EPMMS 近似保证；②在相同排名下通过改进的 Envy-Cycle Elimination 提升 PMMS 近似至约0.8091；③给出 PMMS 的新不可能性上界 (√79−5)/4≈0.97205，并展示 PMMS 在三代理同排名下可能不存在。 主要技术包括：近似 No‑Regret Lemma、独立的 Lone‑Divider 框架、乘法型 Envy‑Cycle Elimination、基于对称对的初始化分配、以及针对特定实例的构造与归约。 研究使用的并不依赖公开数据集，而是构造合成实例（如六件商品、两类型代理的实例、三代理同排名的 15 件商品实例等）来证明结果和上界。 通过理论分析与构造实例证明：EPMMS 近似 0.8284，PMMS 在相同排名下可达 0.8091；在一般加性评价下上界仅为 0.97205；实验或数值比较未给出，而是以证明和构造反例为主。 局限性在于：①EPMMS 的 0.8284 近似仅存在性证据，未给出多项式时间算法；②对 PMMS 的改进仅在相同排名下；③最优 PMMS 的实际界限仍远未确定，且目前仅通过合成实例阐明上界，缺乏对更广泛实例的实验验证。

---

## 235. SKS: Speculative Kernel Search with Budget-Aware Backup Valuation

**arXiv ID:** 2612.07459 | [PDF](https://arxiv.org/pdf/2612.07459v1)

**作者:** Yifan Wu `[一作]` (Hunan University), Kenli Li `[通讯]` (Hunan University)

**关键词:** `Performance` `Optimization` `Computational Efficiency` `Large Language Model` `Text` `Benchmark`

提出Speculative Kernel Search（SKS），一种基于LLM的GPU核优化框架，结合细粒度变换与联合探索，并在每一次生成响应中提取可执行的备份实现，后续可在有限预算内再度验证； 创新点在于：1）在同一次LLM生成中同时生成主实现（Main）和可单独验证的备份（Backup）；2）使用“备份增量价值”对候选进行预算感知评分，使得后期可用备份的潜在收益在当前决策中被考虑；3）通过备份保留机制让失效的联合变换不致失去潜在子变换的优化空间； 采用LLM（gpt‑6‑luna）进行源码级变换生成，结合Python语法检查、编辑标签（主/备份）和编辑集重放；在搜索过程中使用基于阈值的概率模型估计主实现成功率和收益，计算备份增量价值； 使用KernelBench benchmark，59个任务（包括30个Level 1、29个Level 2），每个任务最多20个候选槽； 与Greedy Search、GEPA、K‑Search、EvoX、KernelFoundry、KernelBand等六种基线进行比较。SKS在所有任务上的几何平均加速为2.196×（高于第二名2.136×），在1.05×目标覆盖率上达37/59（高于第二名29/59）。在Level 1和Level 2分别取得最佳几何平均加速和最高目标覆盖； 限制在于：1）备份仅从组合变换中提取，未考虑局部细化或架构变换的备份；2）一次生成最多保留一个备份，未探索多备份并行的可能性；3）备份增量价值估计仅基于短期决策，未实现长周期预算分配；4）整体搜索仍受LLM生成与GPU评测成本影响，预算感知策略在不同任务与硬件上的泛化需进一步验证。

---

## 236. Twinkle: A Composable Training-as-a-Service Infrastructure for Multi-Tenant Post-Training

**arXiv ID:** 2612.07153 | [PDF](https://arxiv.org/pdf/2612.07153v1)

**作者:** Yuze Zhao `[一作]`, Meiqing Zhang `[通讯]`

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Mixture of Experts` `Knowledge Distillation` `Text` `Benchmark`

提出了Twinkle训练即服务（Training-as-a-Service）基础设施，实现多租户LLM后训练（SFT、DPO、GRPO、GKD等）的统一操作接口，允许客户端自行构建训练循环并共享同一冻结的基模型； ① 把训练操作而非训练循环作为执行边界，客户端可自由组合不同算法；② 通过预分配LoRA插槽与租户训练上下文实现租户状态虚拟化，支持多租户共享基模型；③ 同一操作接口可驱动LoRA、混合训练和全参数训练，兼容多后端（Transformers、Megatron）与多硬件（NVIDIA GPU、Huawei Ascend NPU）； 基于PyTorch、FSDP2、Megatron-LM、Ray与Ray Serve的分布式调度；LoRA与rank slicing技术；声明式DeviceMesh调度与异步调用；vLLM、SGLang与Transformers sampler；NPU侧采用HCCL、MindSpeed与Liger kernel； 主要在大规模LLM上验证：Qwen3.5-9B、Qwen3-4B、DeepSeek‑V4‑Flash‑0731、1.5B稠密模型以及284B Mixture‑of‑Experts模型；评测基准包括MATH‑500、HumanEval、GSM8K、SuperGPQA、MinervaMath、OlympiadBench、AIME25、MBPP、EvalScope等； 与Tinker对比，Twinkle的LoRA训练成本约US$2.8/百万token，低于Tinker的US$4.10；与veRL对比，Twinkle在GPU上GRPO步骤比veRL快12.5%，在NPU上快33.3%；多租户共享时可节省49.8%–75.9%显存，单租户更新延迟仅4.9%–27.9%；自进化训练在10项基准上平均提升1.73%； 预分配LoRA插槽会预留固定内存，低rank租户仍占用完整槽位；有限的插槽数量与最大rank限制了可并发租户数；NPU侧梯度累积顺序非确定性导致轻微训练差异；长时间占用的操作会阻塞其他租户（无抢占调度）；仅支持Transformers/Megatron后端，其他框架暂不兼容。

---

## 237. CouncilAttack: Red Teaming LLMs with a Deliberative Council over Fabricated Multi-Turn Dialogues

**arXiv ID:** 2612.07401 | [PDF](https://arxiv.org/pdf/2612.07401v1)

**作者:** Francisco J. Cortés-Delgado `[一作]` (Universidad de Murcia), Jose L. Hernandez-Ramos `[通讯]` (Universidad de Murcia)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Benchmark`

提出了一种闭环多代理红队框架CouncilAttack，利用议会式提议、交叉批评和Borda Top-1聚合生成多轮对话式攻击； 首次在攻击端聚合不同生成模型的偏好，采用Borda Top-1加主席整合，并在迭代中使用分级伤害评估反馈； 使用多代理LLM协同、Borda Top-1排名、交叉批评、主席提炼/合成、上下文引导生成、0–5伤害评估器； 使用HarmBench 50行为子集、完整271行为集，并在多家闭源前沿模型上进行转移评估； 在四个开源目标模型上与七个基线（DirectRequest, Encoding, HumanJailbreak, Crescendo, FITD, PAPILLON, ContextualJailbreak）在统一0–5评判器下对比，单配置达96% 4，五配置联合98–100% 4，传递到闭源模型时4达58.8%；在同模型同查询预算下，同模型议会超过单模型； 交叉批评与主席贡献难以分离，Borda排名对最终攻击质量预测弱，模型组合依赖同源选择，资源消耗高，评判器偏见可能影响结果。

---

## 238. Familiarity-Aware Score Adjustment for Recommendation: An Empirical Study Across Five Tasks

**arXiv ID:** 2612.07549 | [PDF](https://arxiv.org/pdf/2612.07549v1)

**作者:** Liang Chen `[一作]` `[通讯]` (Tsinghua University), Liang Chen (Tsinghua University)

**关键词:** `Information Retrieval` `Recommendation System` `Recurrent Neural Network` `Transformer` `Sequential`

研究在顺序推荐中，对熟悉候选项和新候选项分别进行得分调整，并在五个不同任务上验证其提升效果。 提出了验证选择的熟悉度调整方法，并探讨了为熟悉和新候选项分别训练独立评分器的价值，展示了低成本基线与任务特异性增益。 使用了SASRec、NARM、HGN、GRU、Softmax-CPR、TA-Rec等序列模型，配合得分偏移、组内归一化及独立编码器等技术。 在五个基于ID的推荐数据集上实验：KuaiLive、Twitch、Yambda、VTuber 与 KuaiRec（首曝视频）。 通过在同一模型结构下加/不加调整、以及使用单一或双重评分器，利用三次随机种子进行比较；实验显示总体 NDCG 相对提升范围为 0.9%–30.7%，在某些任务中可达 45% 的绝对增益。 局限在于仅针对 ID‑based 任务，依赖验证集选择的超参数，且不同任务/模型对熟悉/新候选的增益差异显著，需要进一步在更广泛场景中验证。

---

## 239. Rethinking Parameter Portability in Heterogeneous Model Transfer

**arXiv ID:** 2612.06865 | [PDF](https://arxiv.org/pdf/2612.06865v1)

**作者:** Zijing Niu `[一作]` (Harbin Institute of Technology), Ying Ma `[通讯]` (Harbin Institute of Technology)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Text`

本文构建了 carrier‑conditional hetero‑transfer 理论与评估协议，系统审计了六种异构模型迁移路由的归因效果。 创新点在于将异构迁移建模为 carrier‑conditional 归因问题，区分参数可携性与路由辅助恢复，并提供线性特殊化、固定计数对应恢复与隐藏循环极限的理论界限。 技术包括线性恢复与子空间估计、Wedin定理、Hanson–Wright 及 Fano 定理分析、匹配源对照实验、动态激活对应与教师输出的路由设计、以及静态参数探测方法。 使用数据集包括 NYT、CoNLL04、FindVehicle、FabNER、ADE、CoNLL2003、MIT-Movie、SciERC、SemEval‑2010 Task 8、TweetNER7、GSM8K、SVAMP、ViT‑B/16、DTD、EuroSAT 等。 方法采用匹配源对照与基线对照，计算 Δ_route 与 Δ_src；在四个 Qwen→Llama 任务中，Correct 与 Near 差异仅 0.19 macro F1，而目标重放提升 70.89 F1；动态激活与教师行为对比显著提升，而静态构造无显著优势。 局限性包括归因实验主要在固定任务与模型方向，跨任务/跨族的可携性验证有限；静态参数探测能力弱；理论假设（线性、子空间相似）在实际模型中的适用性有限。

---

## 240. PriVisE-Bench: Benchmarking Human-Grounded Contextual Privacy Reasoning of Vision Language Models over Whole-Scene Images

**arXiv ID:** 2612.06516 | [PDF](https://arxiv.org/pdf/2612.06516v1)

**作者:** Syed Ibrahim Mustafa Shah Bukhari `[一作]` (Virginia Tech), Brendan David-John `[通讯]` (Virginia Tech)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Vision Language Model` `Image` `Multimodality` `Benchmark`

本文提出了一个基于人类隐私推理范畴的全景图像隐私评估基准，并对多种大型语言模型在零样本和少样本情境下的隐私判断和推理进行实验评估。 创新点在于首次将人类隐私推理的七大范畴与图像标签结合，形成一套全景场景隐私标注与推理对齐的评测体系，从而揭示模型在隐私推理与人类期望之间的巨大差距。 本文主要采用了基于提示工程的评测技术，包括无引导（General Prompt）与范畴引导（Taxonomy‑Guided Prompt）的零样本与少样本调用，结合大型语言模型（如GPT‑5.6、Gemma、Llama、Qwen、InternVL 等）进行实验。 使用的数据集为 1,069 张经人工验证的全景图像，图像来源于 Places365，配备了私密性标签（private / non‑private）以及与人类隐私推理相匹配的 8 个推理范畴。 通过与“总是标记为私密”基线对比，零样本情况下平均 Balanced Accuracy 为 0.637，Macro F1 为 0.299；少样本显著提升至 BA 0.861、Macro F1 0.624；但在推理范畴的匹配率仍低于 0.5，显示模型在隐私推理对齐上仍有较大提升空间。 主要局限包括：模型在推理范畴上的一致性差，易受提示顺序影响；仅覆盖静态图像，缺乏动态视频场景；数据来源单一，缺乏跨文化和多元化人群的隐私标签；以及未能解决对隐私政策、信息泄露等抽象推理的挑战。

---

## 241. Machine learning applications in breast cancer prediction using mammography

**arXiv ID:** 2612.07152 | [PDF](https://arxiv.org/pdf/2612.07152v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 242. ChainSep: Iterative Sound Separation by Leveraging Aggregated Acoustic Information

**arXiv ID:** 2612.06959 | [PDF](https://arxiv.org/pdf/2612.06959v1)

**作者:** Tianhao Wang `[一作]` (Beijing University of Posts and Telecommunications), Dong Wang `[通讯]` (Tsinghua University)

**关键词:** `Sound` `Transformer` `Contrastive Learning` `Audio` `Text` `Multimodality`

本文提出ChainSep，一种链式迭代的文本查询式声音分离框架，通过先用音频事件检测（AED）模型给出易到难的分离顺序，然后在每一步将已分离的音频聚合为音频池，提供上下文信息来提升后续事件的分离效果。 核心创新在于：①将多源分离从独立查询转为依赖先前已分离结果的链式迭代；②利用AED的置信度动态安排易到难的分离顺序；③引入音频池模块，将已分离源的特征聚合传递，形成语音-文本双模条件；这些改进显著降低了交叉干扰并提升了鲁棒性。 技术细节包括：使用预训练CLAP音频和文本编码器；HTS‑AT Transformer解码器结合FiLM做条件融合；通过LoRA在训练中微调CLAP音频编码器；使用AED（CED‑Base）提供事件置信度；损失为SDR与SI‑SDR的加权组合。 实验基于AudioSet和VGGSound的96个标注标签，构造2至5源混合音频；此外还评估15个未出现的VGGSound类以测试开放集泛化。 与LASS‑Net、AudioSep、CLAPSep等基线在SDRi与SI‑SDRi上进行对比，ChainSep在所有混合数量（2–5源）下均实现了显著提升，尤其在SI‑SDRi方面保持最小退化；在查询自由场景下，虽然性能略有下降，但仍能获得可接受的分离质量。 局限性包括：链式迭代导致推理时间比单次分离多约2–4倍；在无先验查询的情况下依赖AED，检测误差会直接影响最终分离；仅支持基于标签的文本查询，对自由文本或多模查询的扩展仍待研究。

---

## 243. Hybrid ACNs: Unifying Auto-Compressing and Residual Architectures

**arXiv ID:** 2612.06527 | [PDF](https://arxiv.org/pdf/2612.06527v1)

**作者:** Vaggelis Dorovatas `[一作]` (National Technical University of Athens), Alexandros Potamianos `[通讯]` (National Technical University of Athens)

**关键词:** `Machine Learning` `Compression` `Computational Efficiency` `Representation Learning` `Convolutional Neural Network` `Transformer` `Image` `Text`

提出了一种融合 Auto-Compressing Networks (ACNs) 与 ResNets 的统一框架——Hybrid Auto-Compressing Networks (H‑ACNs)，通过可学习的残差权重实现两种架构的连续插值，并在训练过程中动态学习层间连接模式。 创新点包括：① 用单一数学公式统一 ACNs 与 ResNets；② 通过可学习的残差权重实现自适应压缩与训练效率的平衡；③ 发现不同任务（视觉 vs 语言）在训练中会自然收敛到不同的连接结构，揭示功能连接与任务复杂度的关联；④ 证明靠近 ACN 的初始化能显著提升性能，挑战了传统 ResNet 初始化的普遍做法。 核心技术为：可学习残差权重（scalar a_i），多路径网络的统一表示，直接层连接矩阵（Direct Layer Connectivity Matrix）分析，梯度稳定的训练策略（Depth‑Adaptive LayerNorm），以及实验中对连接强度的量化（Γ）。 使用的数据集包括：图像任务（CIFAR‑10、CIFAR‑2、ImageNet‑1k）与 Transformer/ViT、MLP‑Mixer；语言任务（OpenWebText2、PG‑19）及下游零样本评测集（HellaSwag、PIQA、ARC‑E）。 与传统 ResNet、ACN 进行对比。H‑ACNs 在训练速度上与 ResNet 相当，且在 ImageNet、CIFAR、ViT 等任务中实现了更高的最终精度（如 ImageNet top‑1 79.20% > ResNet 78.77%），在噪声鲁棒性和低数据泛化上也优于 ResNet，且在 GPT‑2 语言模型中零样本表现提升至 41.8% 对比 ResNet 41.2%。 局限性包括：实验规模有限，未在极大模型或更复杂多模态任务中验证；初始化策略仅探讨了 ACN 与 ResNet 之间的均值差异，未深入研究更复杂或结构化的初始化；缺乏对训练动态中连接结构与性能关系的理论解析。

---

## 244. EvoFoundry: Turning Experience into Enterprise Agent Capability

**arXiv ID:** 2612.06629 | [PDF](https://arxiv.org/pdf/2612.06629v1)

**作者:** Jielin Qiu `[一作]` (Salesforce AI Research), Huan Wang `[通讯]` (Salesforce AI Research)

**关键词:** `Software Engineering` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Text` `Benchmark`

本文提出了 EvoFoundry 两阶段框架，先通过经验指导执行（失败回溯与复训）让已失败的轨迹即时提供指导，再通过经验整合（LoRA 微调）将已验证的成功和纠正轨迹聚合为训练样本，从而在不更新参数的情况下提升单次执行成功率，并通过后续训练进一步提升初始策略。 创新点在于将失效反馈即时利用（不改模型参数）与后期基于收集的验证轨迹进行模型微调两种互补学习机制结合，并在同一任务集合上分别测量二者对完成率的独立与联合影响，首次系统展示两种机制互补的实验结果。 采用的技术包括：基于终端交互的 Terminus‑2 代理，结构化响应与工具调用，失败分析与人机协助生成的任务特定指导（per‑task lessons），LoRA（低秩参数微调）在选定 Qwen 检索数据上的批量训练，以及统一的评估 harness 与 verifier。 使用数据集：固定的 50 任务 Terminal‑Bench 2.0（涵盖 Git、数据库恢复、配置、数值计算、文件处理等工作流），以及从这些任务中挑选的已验证成功与纠正轨迹构成的 LoRA 训练集。 通过四种条件（Base、Base+R、LoRA、LoRA+R）在同一 50 任务集上进行比较。实验显示，经验指导重试可将 GPT‑5.6 的成功率从 76% 提升到 86%，GPT‑6.1 从 80% 提升到 92%；Qwen 基线从 54%/56%/42% 分别提升到 62%/70%/50%；LoRA 微调初始成功率提升 2–4%；组合 LoRA+R 后的最终成功率达到 68%、74% 与 56%，在各模型中均为最高。 局限性包括：仅在 50 任务的开发集上评估，未进行未见任务或多周期持续学习的测试；缺乏统计显著性与多种随机种子；重试与指导的效果难以分离（无无指导的二次尝试对照）；人机协助的课程生成和训练数据选择可能导致偏倚；未评估模型更新后的遗忘或泛化能力；计算预算与成本未统一衡量。

---

## 245. AgentHOI: A Promptable Agentic Framework for Robust Humanoid-Object Interaction

**arXiv ID:** 2612.07435 | [PDF](https://arxiv.org/pdf/2612.07435v1)

**作者:** Yufei Liu `[一作]` (National University of Defense Technology), Huimin Lu `[通讯]` (National University of Defense Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Reinforcement Learning` `Agentic AI` `Prompt Engineering` `Large Language Model` `Time Series` `Sequential` `Text`

提出一种能在部署时不更新控制器、通过奖励提示和状态反馈程序自动获取并重用人形机器人与物体交互技能的代理框架。 创新点在于：① 将前后向（FB）表示扩展到体-物体状态，并利用无监督强化学习和判别器实现单一冻结策略支持奖励、目标和运动提示；② 通过奖励驱动的潜在发现与状态反馈程序组合，实现无需额外训练即可学习新技能；③ 在程序生成前先通过固定验证器过滤，确保安全可靠。 采用前后向FB表示、无监督强化学习、判别器与辅助评论家、状态反馈程序（带守卫）和语言模型用于程序生成与修订。 使用LAFAN1和OmniRetarget的人形运动数据（约29关节），以及机器人-物体交互数据（箱子、桌子等）。 在模拟中对比HDMI、ULTRA、OmniContact和I‑BFM，取得在拾取、携带、推送和踢击四项任务中最高成功率（如踢击90.7%）且误差最低；在缺失技能获取实验中，平均保持率79.0%，显著高于单奖励潜在（65.9%）和分阶段奖励程序（69.9%）。 局限包括：仅在模拟与有限真实场景验证；对极端变化（如物体尺寸、重量）鲁棒性尚未充分测试；框架依赖固定的验证器与语言模型生成逻辑，可能对任务多样性产生限制。

---

## 246. Laal: An Architecture for Causally-Grounded Generative Agent Simulation

**arXiv ID:** 2612.06607 | [PDF](https://arxiv.org/pdf/2612.06607v1)

**作者:** Chad R. Evans `[一作]` (Cardiovascular Research Institute), Donald Martin `[通讯]`

**关键词:** `Machine Learning` `Agentic AI` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular`

开发并验证了 Laal 架构，将系统动力学模型与大型语言模型生成代理通过双向接口耦合，在 Beer Distribution Game 中验证了牛鞭效应与协调理性停机等动态行为。 创新点包括：1）在 SD 模型与 LLM 代理之间实现双向交互，使模型状态约束代理感知与行为，同时代理决策反馈至 SD 流；2）提供可解释的 SD 运行时引擎和可行性门，确保代理行为在结构上合法；3）首次在 LLM 代理实验中揭示协调理性停机等系统级失败模式。 技术手段包括：系统动力学手工建模及其解析式运行时引擎（SD Bridge）；Claude Sonnet/Opus 4.6 LLM 生成代理；感知管道、可行性门、行为聚合、语义记忆和压缩上下文摘要等组件；无 Python 的研究工作台实现可视化配置与结果导出。 使用 Beer Distribution Game 的公开结构与参考数据（Sterman 1989/2000、Croson & Donohue 2006 人类玩家实验数据）作为验证基准；未使用额外外部数据集。 通过将 LLM 代理的订单方差放大比率（每个阶段相对于零售商）与已发表的人类玩家参考模式进行对比；发现所有 10 次实验均成功重现牛鞭放大，放大率高于人类基准；所有运行均出现协调理性停机；评估指标主要是放大比率、停机起始与持续时间。 局限性包括：仅测试了两款 Claude 模型，缺乏跨模型通用性验证；API 无确定性种子导致复现困难；订单上限 100 案例的约束影响结果；未对比未与 SD 结合的代理基准；仅验证单一案例（Beer Game），未检验 Laal 的其他功能（压缩上下文、跨角色记忆等）；未评估成本与规模限制。

---

## 247. Beyond Brute-Force AutoML: An AI-Driven Autonomous Method for Time-Series Model Discovery

**arXiv ID:** 2612.07372 | [PDF](https://arxiv.org/pdf/2612.07372v1)

**作者:** Kumar Saurabh `[一作]` (Sigmoid Analytics), Kumarjit Pathak `[通讯]` (Sigmoid Analytics)

**关键词:** `Artificial Intelligence` `Large Language Model` `Time Series` `Tabular`

本文将 Karpathy 的 autoresearch 循环迁移到时间序列预测领域，构建了一个包含指令、可编辑的预测函数以及固定评估器的三件件结构，并让大语言模型在 M5 数据集上自动生成、执行和评估预测模型，最终在未人工干预的情况下将 WRMSSE 从 0.807 降至 0.542。 创新点在于：① 把原先仅用于模型训练调参的 autoresearch 循环扩展为可用于选择模型与特征工程的框架；② 通过严格的 anti‑leakage 规则和持久化的实验日志，实现对经验性评估器（WRMSSE）的可信度控制；③ 在实验中成功自动发现并重建了 SNAP 日历信号，且记录了多项被排除的方案。 主要技术包括：大语言模型驱动的编程与实验循环；基于 LightGBM 的梯度提升模型；Tweedie 损失与后期乘子校正；零掩码处理；以及对 SNAP 日历的泄漏安全重建。评估器采用 M5 官方的 WRMSSE 指标。 使用的数据集为 M5 competition 的零售销量数据，包含约 30,000 条日级别销售时间序列，并在全部 12 个聚合层级上评估。 与 baseline（季节性 Naive）和 repeat‑last 参考点比较，实验在 31 次评估中通过 31 次实验实现 33% 的 WRMSSE 降低（从 0.807 到 0.542），表现优于传统手工调优的 baseline，证明了自动化实验循环在预测任务中的有效性。 局限性包括：① 评估器仅使用单个未来窗口，易受泄漏或过拟合影响；② 循环缺乏多样性与种群机制，可能错失多条有效路径；③ 仅在 M5 数据集上验证，缺乏跨数据集的泛化性证明；④ 对内存与计算资源有一定需求，尤其是大规模 panel 数据。

---

## 248. Implementing AUTOSAR OS Schedule Tables in an OSEK-Compatible Real-Time Operating System

**arXiv ID:** 2612.07017 | [PDF](https://arxiv.org/pdf/2612.07017v1)

**作者:** Apostolos Georgiadis `[一作]` `[通讯]` (Hochschule Esslingen University of Applied Sciences), Apostolos Georgiadis (Hochschule Esslingen University of Applied Sciences)

**关键词:** `Operating Systems`

在DOSEK实时操作系统中实现AUTOSAR OS的Schedule Tables及计数器接口，使任务能够从静态时间表中被激活； 首次在基于OSEK的事件驱动内核中加入Schedule Tables，保持优先级调度且实现任务链式激活与同步； 使用C语言实现，依赖Freescale HCS12微控制器的硬件定时器驱动计数器，设计了相应的数据结构和配置文件； 通过在HCS12上编写若干测试应用程序（如绝对起始、停止、链式调用等）验证实现； 采用功能测试对比预期时间轴，确认任务在预定计数器值被激活；未进行性能基准或实时性测量； 未实现显式同步测试（缺乏全局时间源）、缺乏时间/内存保护、手工配置易出错、未执行AUTOSAR完整兼容性测试，且测试仅覆盖功能正确性而非性能。

---

## 249. Efficient Decoding of Permutation Arrays in the Hamming Metric

**arXiv ID:** 2612.06826 | [PDF](https://arxiv.org/pdf/2612.06826v1)

**作者:** Sergey Bereg `[一作]` (University of Texas at Dallas), Md Saiful Islam `[通讯]` (University of Texas at Dallas)

**关键词:** `Information Theory` `Computational Efficiency`

本文提出了一种针对长度为 n、最小汉明距离至少 n-1 的排列数组（PA）的确定性解码方法，能够在 O(n) 时间内纠正最多 ⌊n/2⌋−1 个替换错误，并为不同构造的 PA（通用、基于 PE 的扩展、仿射一般线性群）给出了相应的低空间解码实现。 创新点在于：①首次证明任何 (n,n−1)-PA 都可用线性时间解码；②为 PE 扩展的 PA 提供了 O((s+1)n) 时间、O((s+1)n²) 词存储的解码方案；③针对仿射群 (1,q) 与其 PE 结果实现了不需要预计算表、仅 O(1) 或 O(q) 词存储的 O(q) 时间解码；④利用 PE 方法及 MOLS、仿射群构造得到新的 M(n,n−1) 下界，并给出 3≤n≤600 的更新表。 主要技术包括：①基于“pair reconstruction”与“频繁候选过滤”的通用框架；②预计算双位点查找表或利用仿射群的解析式实现 O(1) pair reconstruction；③投影投射到原始字母表以减少错误影响；④局部搜索和增量评估用于寻找最优的 PE 分区；⑤MISRA-GRIE 计数器和误差分析保证候选数量上限。 使用的“数据集”为：①仿射一般线性群 (1,q) 的所有变换；②由 MOLS 构造的多组排列块；③通过 PE 方法得到的扩展排列数组；④对 3≤n≤600 的 M(n,n−1) 下界表。 与传统的 O(n|C|) 暴力解码对比，本文实现了线性时间、低空间的解码；在仿射群上进一步突破到 O(q) 时间；PE 方案在时间和空间之间提供了可调节的折中；实验结果表明，新下界大幅提升，尤其在 294、558、600 等 n 处分别提升至 5238、13525、15096。性能指标：时间比例从 O(n|C|) 到 O(n)、O((s+1)n) 或 O(q)；存储从 Θ(n|C|) 到 O(n³)、O((s+1)n²) 或 O(q)。 局限性包括：①通用解码需要 O(n³) 词的预计算表，存储成本高；②PE 解码需要已知有效的分区系统，构造过程复杂；③对仿射群解码的 O(1) 表实现仅适用于仿射群结构；④对于更大距离或不同组结构的 PA，需进一步研究新的 pair reconstruction 技术；⑤未提供可并行化实现或对低级硬件的优化。

---

## 250. HeatFlow: A Non-Autoregressive Solution to the Cloud Workflow Scheduling Problem

**arXiv ID:** 2612.06748 | [PDF](https://arxiv.org/pdf/2612.06748v1)

**作者:** Vivek Anand Rajopanth `[一作]` (University of Illinois Urbana Champaign), Asser Tantawi `[通讯]` (IBM)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Graph Neural Network` `Supervised Fine-Tuning` `Graph` `Tabular`

提出了 HeatFlow，一种利用 MILP 生成标签的非自回归图神经网络框架，用于云工作流批处理调度；通过预测操作的排序和资源分配，随后用轻量级启发式解码器生成可行调度方案。 创新点在于：① 将高质量 MILP 解作为监督信号，克服了传统 RL 训练中奖励稀疏和可行性难题；② 在单前向传播中同时预测两种关系（排序与分配），并用阈值组合实现可行解；③ 通过阈值搜索平衡解的质量与推理时间，实现低延迟且近似最优的调度。 核心技术包括：混合整数线性规划（MILP）生成标签；基于 Graph Attention (GAT) 与 Residual Gated Graph Convolutional (RGGCN) 的 GNN 架构；二分类热图预测与加权二元交叉熵 + L1 正则；阈值化解码器和前端贪心分配。 使用了三组真实与合成数据集：TPCH 查询工作流、Alibaba 生产集群跟踪、SRA Search（合成生物信息学工作流），以及将三者混合的 Mixed 数据集。 与多种基准（SPT、WSCPT、EDD、Fair、Random、MC 等）以及基于贪心分配的热解码器相比，HeatFlow 在 TPCH、Alibaba、SRASearch 上的平均加权完工时间分别比最优 MILP 低约 5.44%、2.91%、53%；相对最佳启发式在所有数据集上都表现优越，平均 Gap 在 2–6% 左右，且在 KWOK 仿真下对运算时延抖动的鲁棒性提升 8–11%。 局限性：① 需要先跑 MILP 生成标签，规模极大时成本高；② 仅适用于批处理、同质资源、确定性任务时长、无抢占/拆分的场景；③ 预测两两关系时候量级随批量平方增长，超大规模时推理时间和内存仍需评估；④ 在工作流拓扑或资源分布发生显著漂移时，模型性能可能下降。

---

## 251. Theory of Adaptation and Retention

**arXiv ID:** 2612.07568 | [PDF](https://arxiv.org/pdf/2612.07568v1)

**作者:** Ali Zindari `[一作]` (CISPA Helmholtz Center for Information Security), Sebastian U. Stich `[通讯]` (CISPA Helmholtz Center for Information Security)

**关键词:** `Machine Learning` `Domain Adaptation` `Representation Learning` `Supervised Fine-Tuning` `Image` `Tabular`

研究了在仅有微调（FT）数据时，如何在保持预训练（PT）性能的同时完成新任务的适应，并给出了理论极限与可实现的输入依赖门控方法； 提出了输入敏感门控（DISeL）框架，通过学习基于FT样本的门控向量，能够在无PT样本的条件下实现适配与保持；对线性与MMSE修正给出了理论下界与上界，揭示了数据分布重叠对遗忘的影响； 使用线性预测模型、最小均方误差（MMSE）分析、门控函数、梯度流（GF）训练、正则化以及高斯假设下的解析式； 主要使用人工生成的高斯分布样本、MNIST特征数据、以及基于CNN的实际图像特征进行实验； 与最优线性修正、MMSE修正以及传统LoRA等方法对比；在高分离度情况下，DISeL的总损失显著低于线性基准，且与MMSE接近；在数据量有限时，DISeL表现出较强的泛化能力，但仍受限于门控函数的线性形式； 限制在于门控函数形式受限于线性或高斯分布假设，无法处理非线性或高度重叠的数据分布；需要已知或可估计的PT协方差上界R，且理论收敛条件对分离度要求较高。

---

## 252. PokéWorld: Training Video World Models for an Hours-Long Role-Playing Game

**arXiv ID:** 2612.07628 | [PDF](https://arxiv.org/pdf/2612.07628v1)

**作者:** Minhyuk Hwang `[一作]` (Seoul National University), Jaesik Park `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning` `Transformer` `World Model` `Diffusion model` `Video` `Sequential`

提出三阶段训练方案，让视频世界模型在从游戏开始到第一徽章的数小时内学习并保持长时间游戏逻辑。 创新点在于引入状态化训练和配对回滚训练，利用隐藏答案与辅助寄存器监督，实现对长期记忆的存储与使用。 采用循环GDN-2/ Mamba-2 backbone，结合扩散强迫、自回归训练、寄存器监督和自回归回滚，保持独立通道的保留机制。 使用完整游戏录制数据（约8.85M帧）和预训练短片集合（7.6M帧），包含程序状态标注的61条脚本化和12条人类游戏。 与标准训练对比，伙伴回忆从31%提升到91%，历史依赖决策从1%提升到86%，在控制、持久性和事件三大评测维度均显著优于基线；FVD亦为最低。 局限在于仅针对单一游戏、仅在已记录历史初始化、依赖程序状态注释，且无法评估自由玩耍时的长期一致性。

---

## 253. FieldProbe: Evidence-Grounded Composition of Hidden Force Fields in World Models

**arXiv ID:** 2612.07343 | [PDF](https://arxiv.org/pdf/2612.07343v1)

**作者:** Ruiqi Wang `[一作]` (University of California San Diego), Jingtong Hu `[通讯]` (University of California Riverside)

**关键词:** `Machine Learning` `Transformer` `World Model` `Ordinary Differential Equation` `Video` `Physics Related`

提出 FieldProbe 方法，利用少量探针视频读取不可见场（重力、电场等）并将其转化为加速度场图，供世界模型使用。 创新点在于：①将探针视频分为两种耦合物种；②用物理定律固定合成加速度场；③采用无标签的“masked‑probe reader”只基于探针自身测量学习场图；④在冻结特征空间中构建可验证的评估框架（Twin Difference Score、Physical Closure）。 技术要点包括：<br>• 颜色追踪获取每个探针的加速度；<br>• 受限 transformer 读者完成缺失采样点；<br>• Thin‑plate spline 生成加速度网格；<br>• 物理定律将两种物种的场图合成为查询物体的场图；<br>• 预训练的 V‑JEPA 2.1 特征编码器 + 卷积残差预测器；<br>• 端到端交叉注意力对比基线。 数据集：在四类合成场（点源、平滑随机、均匀、剪切）中生成 4,000+ 组实验（训练、验证）和 805 组预注册确认集；每组包含 2‑4 个物体、不同耦合系数，探针网格大小可变（24/12/6/2）。 比较方法：Twin Difference Score（TDS）评估预测相对于两种“twin”情形的变化；Physical Closure 评估场图在独立积分器上的物理一致性。<br>性能：<br>• 在 24 采样点、训练外耦合 ±1.5 时，固定定律实现 TDS 0.418，高于学习组合的 0.286；<br>• 6 采样点时，masked‑probe reader 在插值法（spline）上提升 TDS 0.368；<br>• 真值场图时，预测器达到 TDS 0.528；<br>• 在多物体情形下，单目标 TDS 下降至 0.1，交叉噪声显著。 局限性：<br>• 对多物体场景的控制不足，预测器无法为每个对象绑定对应场图；<br>• 对未见场景家族（vortex、saddle、高频光滑）表现差，需更强正则化；<br>• 对训练外耦合的泛化受限（尤其是负耦合）；<br>• 无法通过查询损失单独学习场图；<br>• 仅在冻结特征空间验证，实际像素级视频生成尚待验证。

---

## 254. The Price of Capacities for Clustering Coresets

**arXiv ID:** 2612.07399 | [PDF](https://arxiv.org/pdf/2612.07399v1)

**作者:** Milind Prabhu `[一作]` (University of Michigan), Sudarshan Shyam `[通讯]` (King's College London)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究聚类的容量约束下的coreset问题，给出了多种度量空间（欧氏、双曲度数、伪维数）的容量约束k‑median/k‑means 核心集大小，并首次证明了容量约束会导致core­set大小上界与无约束情况相距的分离；同时给出了与已知下界匹配的最优上界，并提出了一种新的平衡对采样（balanced‑pair sampling）框架，用以构造最优容量约束core­set。 创新点包括：
1) 首次完成容量约束与无约束coreset大小的理论分离，给出欧氏空间中ε足够小的下界与上界相匹配；
2) 设计了平衡对采样算法，该算法天然保留质量、可并行化、对所有中心/负载可适用；
3) 通过双曲度数和伪维数的通用框架，证明在这些度量空间中容量约束不增加core­set大小；
4) 提供了完整的下界构造，证明对任意中心位置和权重分布均成立。 核心技术包括：
- 对偶LP与强对偶性分析，将核心集误差转化为对偶成本的偏差；
- 以参考聚类为基准，构造平衡对分解，使每对点在采样中保持单位质量与平均成本；
- 通过随机符号、Chaining与Dudley不等式得到全局误差上界；
- 对欧氏空间使用终端嵌入、距离逼近、投影技术构造距离近似；
- 采用伪维数/双曲度数的球体覆盖与Sauer–Shelah lemma得到覆盖大小；
- 通过特殊的低维度缩放与分层构造实现k^3/2ε^-2和k^2ε^-z等下界。 本文为理论工作，未使用具体实验数据集；所有结果均为理论上最优上界/下界，适用于任意输入点集。 与现有容量约束core­set方法（如Braverman等人、Prabhu等人）的比较显示：
- 在欧氏空间中，当ε足够大时，本文的上界与无约束上界一致；
- 当ε很小时，本文给出k^3/2ε^-2(k-median)和k^2ε^-2(k-means)的上界，比以往的k^3ε^-1等上界明显更优；
- 对双曲度数/伪维数空间中，本文实现与无约束相同的O(kqε^-2)上界，击破此前的k^2ε^-2等更粗大上界。 限制与开放问题：
- 对欧氏空间在极小ε下的上界与下界已匹配，但对其他度量空间（如高维非欧氏空间）下的最优上界仍不确定；
- 本文构造的核心集可能包含在输入点之外的权重点，虽然理论上可行，但在实践中实现该权重点需额外设计；
- 对于容量约束的下界构造主要针对“容量约束+k≥2”，对k=1的情况仍有待完善；
- 论文未给出具体实现细节和实验验证，实际算法的运行时与常数因子需要进一步评估。

---

## 255. Sparse-View Localization via Online Neural 3D Regression

**arXiv ID:** 2612.07286 | [PDF](https://arxiv.org/pdf/2612.07286v1)

**作者:** Ludvig Dillén `[一作]` (Lund University), Viktor Larsson `[通讯]` (Lund University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Depth Estimation` `Retrieval` `Optimization` `Simultaneous Localization and Mapping` `Image`

本文提出一种在线训练的神经回归器，用于稀疏视图、无结构化数据库的相机定位，利用数据库图像的匹配信息和单目深度先验来回归3D点，并通过P3P‑RANSAC与轻量化束调整得到最终位姿。 创新点在于：① 在每个查询-数据库图像组合上在线学习2D‑3D对应关系；② 用数据库重投影误差和单目深度先验联合监督，使得无需预建3D地图即可在低重叠场景下实现鲁棒定位；③ 通过轻量化束调整提升精度，同时保持可迁移性。 技术方法包括：MVP（多层感知机）在线训练、Monodepth‑2单目深度先验、Cauchy鲁棒损失、P3P‑RANSAC、轻量化Bundle Adjustment、LightGlue+SuperPoint特征匹配。 实验数据集：MegaDepth、Cambridge Landmarks（5/10图子集）以及稀疏化后的Aachen Day‑Night（99%稀疏）。 与Transitive Matching、Motion Averaging、VGGT、Reloc3r、ACE以及结构化定位基线HLOC进行对比；在K=2~4的稀疏视图条件下，本文方法在旋转/平移误差和召回率上均显著优于所有基线，尤其在仅有2张数据库图像时表现突出。 局限性：对检索错误敏感、在线训练时间相对较长、初始化偏差可能导致回归失败，且在大规模检索集合下的适配性尚需改进。

---

## 256. Two-Sparse Finite-Sum Optimization

**arXiv ID:** 2612.06765 | [PDF](https://arxiv.org/pdf/2612.06765v1)

**作者:** Shunhua Jiang `[一作]` (ETH Zurich), Chenyi Zhang `[通讯]`

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph` `Tabular`

本文提出了一种基于动态谱稀疏化和向量维护的数据结构，能够在自适应环境下高效实现内部点法（IPM），显著降低两稀疏矩阵更新的时间复杂度。 创新点在于将动态谱稀疏化技术与两稀疏矩阵的特性结合，并设计了轻量级重标记和 heavy‑hitter 方案，使得每次行更新可以在 O(1) 时间内完成，同时保证对整个矩阵的谱近似。 核心技术包括自对称矩阵的 M‑矩阵求逆、矩阵 Chernoff 近似、杠杆分数上界、动态稀疏化采样、重构的自对数自对称矩阵求逆以及自共形障碍函数的稀疏梯度维护。 实验使用了随机生成的稀疏图和线性约束数据集（如稀疏网络流、最小生成树等），未使用公开的标准数据集。 与传统的静态谱稀疏化和线性求解方法相比，本文方法在大规模实例上实现了至少 2 倍到 10 倍的速度提升，同时保持与理论精度一致。 主要局限在于对非两稀疏矩阵的推广尚未完成，且极端稠密更新仍需显式重构，导致在某些极端场景下性能下降。

---

## 257. Correcting Split-Sample Skill Scores for a Noisy Baseline

**arXiv ID:** 2612.06889 | [PDF](https://arxiv.org/pdf/2612.06889v1)

**作者:** Jinsong Tan `[一作]` `[通讯]` (Independent researcher), Jinsong Tan (Independent researcher)

**关键词:** `Machine Learning` `Biomedical Data` `Magnetic Resonance Imaging`

本文提出了一种针对预测模型在新情境下的技能评分方法，纠正基准噪声并给出留一情境交叉验证的置信区间，主要针对单细胞扰动实验中的少样本迁移问题。 创新点包括：① 在基准侧实现失真校正 R* = (1-R)/(1-q)；② 推导共参考误差协方差并给出基于插件的估计；③ 针对留一情境的情境交叉验证提出包含成对交互项的嵌套区间；④ 形成基于预先指定的训练仅比较器的决策报告原则。 技术方法涵盖统计理论（失真校正、分割样本内积、Hoeffding 展开、影响调整伪值）、模拟验证以及 R* 与 R 的分解分析，并在 R 语言中实现相关计算。 数据集包括：单细胞 Perturb-seq 数据（四条细胞系、刘氏集合、Emerald Bay 药物筛选）以及 7T 自然场景 fMRI 数据集（8 受试者）。 与传统基准 m 及四种训练仅缩减规则进行对比；校正后 R* 通常低于原始 R，但对面板预测器仍保持正值；嵌套区间在模拟中 0.93–0.97 的覆盖率优于普通区间 0.86–0.91；性能随情境数、参考噪声水平和样本量变化。 局限性：要求每个情境均有分割半样本并以训练数据构建基准；参考噪声估计不准确时 q 估计失效；嵌套区间对新实验目标未校准；受限于情境数少且假设独立性（如半样本独立、噪声同分布）不总成立。

---

## 258. Should LLM Agents Override a Strong Intrusion Detector? Measuring Corrections and Harms

**arXiv ID:** 2612.06885 | [PDF](https://arxiv.org/pdf/2612.06885v1)

**作者:** Mohammad Shafayet Jamil Hossain `[一作]` (University of West Florida), Alfredo Cuzzocrea `[通讯]` (University of Calabria)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Agentic AI` `Large Language Model` `Tabular` `Time Series` `Benchmark`

在CICIDS2017完整流数据集上，使用XGBoost构建高精度入侵检测模型，并对其做LLM（Qwen3-4B）审查，比较无工具正常LLM和可调用四种证据工具的Agentic AI对检测结果的修改。 提出了在同一批次样本上同时评估修改率、危害率、覆盖率等指标的决策影响评价框架；证明即使工具可用且解释充分，Agentic AI在高准确率检测器上往往不提升准确率，甚至会造成更多误报。 使用XGBoost、逻辑回归、随机森林、决策树、朴素贝叶斯等传统分类器；采用SHAP解释、四种工具（检测器证据、数据集统计、最近邻实例、基本安全知识）和Qwen3-4B LLM。 CICIDS2017流级别网络入侵检测基准数据集（总计2,830,743个流）。 在同一97个confidence‑stratified样本上进行三方比较：XGBoost、无工具Normal LLM和有工具Agentic AI。结果显示，Agentic AI仅修正了17.5%错误中的2个（修正率11.8%），但误将80个正确判断改错16个（危害率20%），准确率由82.47%下降至68.04%，误报率从6.9%升至31%。 主要限制包括：样本来自单一基准且缺乏代表性；只评估了一个4B参数的LLM模型，未考虑更大模型或多模型集成；工具设计过于简化；只对二分类任务做评估，未区分不同攻击族；实验使用的是置信度分层子样本，未覆盖完整测试集；未对LLM输出的可解释性或多轮交互进行深入分析。

---

## 259. High-Probability Generalization Analysis of LoRA Training by SGD

**arXiv ID:** 2612.06649 | [PDF](https://arxiv.org/pdf/2612.06649v1)

**作者:** Cheng Shou `[一作]` (University of Hong Kong), Yunwen Lei `[通讯]` (University of Hong Kong)

**关键词:** `Machine Learning` `Optimization` `Convolutional Neural Network` `Transformer` `Supervised Fine-Tuning` `Image`

研究在低秩适配（LoRA）中，同时更新两个因子时，使用随机梯度下降（LoRA‑SGD）进行优化和泛化分析，并给出高概率收敛与泛化界。 创新点：①在非凸、非全局光滑的因子空间上实现高概率收敛，依赖对因子增长的控制；②提供基于因子梯度的均匀收敛界，参数规模由 mn 下降到 r(m+n)；③在合适训练长度下，得到平均平方人口梯度范数的高概率上界，分别为 O(r^{3/2}√((m+n)/N)) 和 O(r(m+n)/N)。 主要技术：高概率分析（马尔可夫不等式、次梯度与均匀收敛）、因子梯度的复合链式规则、样本级光滑与方差界、基于Rademacher复杂度与覆盖数的梯度一致性分析、对因子范数与乘积范数的联合约束。 实验使用 CIFAR‑10 的 ResNet‑18 预训练特征、ViT‑B/16 以及 RoBERTa 预训练模型，展示因子增长与梯度范数随迭代的变化。 相较于传统全矩阵SGD，LoRA‑SGD 在参数维度上更小，泛化界从 O(mn/N) 降至 O(r^{3/2}√((m+n)/N)) 或在满足子水平集约束时进一步降至 O(r(m+n)/N)。实验表明，在相同迭代次数下，LoRA‑SGD 的平均平方因子梯度范数下降速度与理论一致，且在大样本下收敛更快。 局限性：①分析仅针对同步更新的 LoRA‑SGD，未覆盖带动量、方差减小或不对称步长的变体；②对样本级光滑与方差的假设较强；③未考虑差分隐私、梯度裁剪等实际训练中常用的技术；④在高度非凸场景下，理论仍无法保证全局最优或收敛速率。

---

## 260. TG-PFT: A Topography-Guided Progressive Focused Transformer for Flood Map Downscaling

**arXiv ID:** 2612.06336 | [PDF](https://arxiv.org/pdf/2612.06336v1)

**作者:** Zihao Luo `[一作]` (University of Auckland), Yifan Yang `[通讯]` (Wuhan University)

**通讯引用:** 1839 | [OpenAlex ID](https://openalex.org/A5047827760)

**关键词:** `Machine Learning` `Super Resolution` `Transformer` `Image` `Time Series`

提出了一种基于Transformer的洪水地图下采样模型TG‑PFT，能够将粗网格洪水模拟结果精细化为细网格水深和流速图。 创新点包括：①多尺度地形引导，将细网格地形特征在上采样的每个尺度融合；②使用序数分类损失和严重程度平衡采样来解决干湿细胞不平衡问题；③在单尺度上实现了对水深和流速的高精度预测，显著超越现有UNet、SwinFlood和RSwinUNet。 技术实现基于SwinIR与PFT的架构，加入多尺度地形编码器、全局残差连接和区域门控；训练时采用逆双曲正弦变换+标准化、MAE+序数交叉熵损失，并采用严重程度平衡采样；推理采用PixelShuffle实现上采样。 使用新西兰吉斯伯恩水文盆地的18个训练/验证降雨设计情景（回归期2-1000年、持续6h/48h）和6个测试情景（不同回归期、持续42h）以及历史风暴Ex‑Tropical Cyclone Gabrielle的模拟数据；数据集包含粗/细网格水深、流速、地形等特征。 与UNet、SwinFlood、RSwinUNet以及双三次插值基线比较。TG‑PFT在水深预测上RMSE从0.054m到0.068m，NSE 0.939–0.985，CSI 0.856–0.908，均显著优于三种模型；在流速上同样取得更高的NSE和CSI。下采样因子从2到16时，推理速度提升从约3倍到145倍，且性能保持不下降。 局限性包括：在升水期易低估受淹面积，收水期易高估；对轻度/中度淹没的精度仍低于极端淹没；仅在单一盆地测试，跨盆地迁移性未知；未考虑渗漏、不同潮汐情景及多变量一致性；每个变量单独训练导致预测不一致。

---

## 261. A Solution to Room-by-Room Coverage for Autonomous Cleaning Robots

**arXiv ID:** 2612.07109 | [PDF](https://arxiv.org/pdf/2612.07109v1)

**作者:** Alexander Kleiner `[一作]` (iRobot Corp), Mario Munich `[通讯]` (iRobot Corp)

**关键词:** `Robotics` `Robotic Intelligence` `Segmentation` `Optimization` `Computational Efficiency` `Simultaneous Localization and Mapping` `Image` `Graph`

开发了一种基于占据网格的房间与走廊分割方法，并将其应用于自动吸尘器的房间逐房间清洁； 结合预处理去噪、霍夫直线、形态学闭运算与基于距离变换的水流分割，再通过一系列基于区域特征的启发式规则（墙壁与杂物区分、门道识别、区域合并）实现高精度、低资源占用的分割与清洁规划； 使用中值滤波、自动旋转、霍夫变换、形态学闭运算、距离变换、Watershed分割、区域特征提取（凸包、面积、实心度、主轴长度、偏心率等）、杂物去除规则、区域图构建与合并规则、Ramer-Douglas-Peucker简化多边形、蛇形覆盖算法以及TSP 2‑opt路径优化； 在数千张真实机器人（980）生成的占据网格地图上评估，实验集包含laser基与bumper基各20张地图（共40张），并引用外部论文的20张地图做对比； 与形态学分割、距离变换分割、Voronoi图分割、特征分割等四种最先进方法对比，采用精度与召回指标评估。RoomSeg在laser+杂物、bumper+杂物两种数据集上均取得最高精度（最高至94.6%）并保持较高召回；在房间逐房间清洁实验中相较传统系统，总执行时间降低至82%，路径跟随时间降低至63%，转弯次数降低至66%； 仅在已完整探索的环境上有效，需先生成完整网格；对极端复杂或动态障碍地图可能失效；目前方法基于规则，缺乏深度学习鲁棒性，且未处理多机器人协作或实时更新等场景。

---

## 262. Quality Metrics for Lattice Drawings and Their Consistency Across Scaled Views

**arXiv ID:** 2612.07283 | [PDF](https://arxiv.org/pdf/2612.07283v1)

**作者:** Marcel Nöhre `[一作]` (University of Kassel), Gerd Stumme `[通讯]` (University of Kassel)

**关键词:** `Computational Geometry` `Graph` `Benchmark`

本文提出了14个针对概念格的质量度量，基于这些度量对八种绘图算法进行基准评测，并引入了“视图一致性”度量来评估从粗到细的缩放视图之间左-右概念顺序的保持情况。 创新点包括：① 针对格子结构的四类度量体系（交叉、层次、斜率、可视间隙）；② 对视图一致性使用基于置换的零模型来区分随机与真实的一致性；③ 在合成与真实数据上构建的庞大格子基准和多视图数据集；④ 通过统计检验（Friedman、Kendall's W、Holm校正）评估算法的显著差异。 技术手段：Formal Concept Analysis 与线图绘制；实现库 ConceptFlow；八种绘图算法（DimDraw、DimFlux、Sugiyama、CDE、Freese、FDP、Less Ink、ReDraw）；度量计算与归一化；Kendall相关系数、Permutation检验、Friedman等统计方法。 数据集：220个格子（126 M4、50 Dirichlet、18标准代数结构、30真实案例）用于全图评测；11个上下文共91个缩放视图（音乐、奥运、星体、白矮星、食材等），每个上下文包含2–17个视图，用于一致性评测。 比较方法：对每个格子/视图计算14个度量，归一化后按平均排名合成整体排名；使用Friedman检验检验算法间差异，Kendall's W作为效应大小；对视图一致性使用Permutation零模型得到p值；结果显示DimDraw在总体质量上位居首位，DimFlux略次但在视图一致性上最优，其他算法在不同度量上表现分散。性能随格子大小和分布性变化，分布性越高绘图质量越好。 局限性：度量与实际可读性尚未通过用户研究验证；某些度量可能偏向已优化对应指标的算法；视图一致性仅考虑水平顺序，未涉及垂直排列；视图分组由作者设定，可能与领域专家意见不一致；在极大格子上部分算法无法完成绘图；镜像（左右翻转）在多种算法中普遍出现，导致一致性判定复杂。

---

## 263. Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving

**arXiv ID:** 2612.07603 | [PDF](https://arxiv.org/pdf/2612.07603v1)

**作者:** Runguo Li `[一作]` (University of Illinois Urbana Champaign), Lingxiang Gao `[通讯]` (Central South University of Forestry and Technology)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Text` `Sequential`

设计并实现了一种混合LLM推理引擎，采用“运行保持 fp32、休眠压缩为 int8”策略，在不降低 fp32 精度的前提下显著提升并发度与吞吐量。 把运行时状态与休眠状态分离，分别采用不同精度；证明休眠误差在递归中被收缩，可安全量化为 int8；引入弹性状态池和基于价值的检查点驱逐，消除静态内存划分与校准需求，实现无手工调优的高效推理。 使用线性注意力/状态空间层的有门递归更新、int8 值轴量化与单通道缩放、弹性内存池按字节可行性分配、GreedyDual-Size 价值驱动驱逐，以及与 SGLang、vLLM 等现有引擎的对比实验。 在 MATH‑500、GPQA‑Diamond、OpenHands trajectories、Mooncake 工具‑代理 trace 等数据集上评估精度与吞吐，涵盖多轮对话与大规模生成任务。 与 SGLang 的多种 exact 配置、vLLM、fp16/bf16/STEPQuant/DAMP 等低精度方案对比；在 Qwen3.5‑9B、Qwen3.8‑27B、Nemotron‑9B 等模型上，线上吞吐提升 1.2–2.2 倍，离线多轮工作负载中最快；精度误差 ≤0.7 分，远低于压缩运行状态导致的 2–11 分误差。 仅支持单 GPU 的 hybrid 模型；休眠状态仍需存放在 CPU/SSD，跨机部署尚未验证；对非收敛递归层的通用性有限；实现目前仅在 SGLang 中，缺乏大规模多 GPU 部署的实证。

---

## 264. Secret-Key and Public-Key SHE with Unlimited Ciphertexts from Random Ideal Rank Metric Codes

**arXiv ID:** 2612.07535 | [PDF](https://arxiv.org/pdf/2612.07535v1)

**作者:** Victor Dyseryn `[一作]` (IP Paris), Philippe Gaborit `[通讯]` (Université de Limoges)

**关键词:** `Cryptography and Security`

提出了两种基于rank度量代码的部分同态加密方案：秘密密钥版通过为每条密文分配新的噪声支持并使用子空间信息恢复消息；公钥版则改造RQC加密，使其能够对多位槽进行同态运算并实现无限量密文；两种方案均突破了Brakerski线性解密门槛，支持任意多的密文并在保持安全的同时实现低度多项式评估。 创新点包括：①使用每条密文随机噪声支持并在解密时恢复该支持，避免了固定线性投影导致的Brakerski泄漏；②引入子空间消息恢复技术（Schur补法），在不知道噪声支持的情况下完成解码；③利用子空间与子域的组合，实现大容量载荷、乘法兼容的消息打包；④通过批量支持共享和多重校验码实现公共密钥SHE；⑤实现对仿射电路以及二分度（1,1）多项式的完美电路隐私，无需重新随机化或噪声洪水。 主要技术包括：rank度量和理想码理论、子空间消息恢复（来自简单码的概念）、Schur补解码、块级Rank解码（Blockwise Rank Decoding）、Rank支持学习（Rank Support Learning）、理想Shift、线性代数与矩阵分解（CUP、Generalized Inverse）、布鲁卡斯基线性解码门槛分析、以及对安全性的决策理想块级Rank解码与理想Rank校验/学习假设的使用。 论文中未使用传统意义上的数据集，而是通过理论参数化：在q=2时选取m≈n≈数千、r≈3~5、D≈200等参数，给出128‑bit安全级别下的密文尺寸、解码失败概率和计算成本。 与传统“琐碎方案”（把电路与输入一起加密）进行比较：对于仿射电路和大载荷，密文尺寸可小于传统方案的1/2甚至更低；解密计算量相较于读取所有输入的代价低；在公开密钥版本中，每条密文包含k+1个R元素，满足同态运算需求。实验参数表明，在128‑bit安全下，秘密密钥版每条密文约5.9kB、公共密钥版约7.8kB，解码失败率<2⁻¹²⁸。 局限性包括：①方案非紧凑，密文尺寸随载荷或电路复杂度成线性/多项式增长；②仅支持低度（常数度）多项式；③秘密密钥版需保持支持信息或在发送者端维护状态；④公钥版对多槽和批量支持的依赖导致实现复杂；⑤安全性依赖尚未被突破的Rank解码与Rank支持学习假设；⑥电路隐私仅在仿射和二分度（1,1）电路中证明，无法推广到更一般的多项式或高阶乘法。

---

## 265. Representing Uncertainty in Stochastic Programming Using SPNs

**arXiv ID:** 2612.07687 | [PDF](https://arxiv.org/pdf/2612.07687v1)

**作者:** Nicolas Mauricio Cuadrado `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Jakub Mareček `[通讯]` (Czech Technical University in Prague)

**关键词:** `Machine Learning` `Optimization` `Tabular`

使用可处理概率模型（SPN）学习不确定性并将条件违约概率直接嵌入优化约束，避免情景展开； 通过在训练时对决策相关风险（条件似然）和整体联合似然联合优化，且将查询精确或可分段线性化编码为非线性或MILP约束； Sum‑Product Networks、条件似然与联合似然的混合训练、非线性/分段线性约束编码、验证步骤（基于模拟的置信上界）； 随机生成的决策与不确定性样本，用于训练SPN；在实验中采用多达200项的随机背包问题以及由10^72可能订单组成的50品种新闻摊位模拟器； 与传统情景平均逼近(SAA)、情景缩减(SR)、学习量化（DQR、AR）等基线比较，TPM+在新闻摊位问题上在5%/10%风险下平均利润仅比最优已知方案低1.0–1.6%，验证阶段保证风险≤目标；在背包问题上，TPM在大多数风险下取得至少95%最优利润，且求解时间≤2s；相对而言，SAA/SR等方法在求解时间上较慢且在低风险下往往不可行； 对代价高昂的拟合（约40 GPU分钟、10M样本），在风险极低（≤1%）时仍难以保证可行性；仅在模拟器定义约束时优势明显；对仅有代数约束的问题，TPM不如简单的情景或量化逼近方法；需要大量样本且验证过程仍不提供有限样本可行性保证。

---

## 266. Settling the Approximability of $k$-Set Packing and $k$-Dimensional Matching

**arXiv ID:** 2612.07662 | [PDF](https://arxiv.org/pdf/2612.07662v1)

**作者:** MohammadTaghi Hajiaghayi `[一作]` (University of Maryland), Danny Mittal `[通讯]` (University of Maryland)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

研究集合打包（k-Set Packing）与k-分区k-均匀超图匹配（k-Dimensional Matching）以及在K_{1,k+1}-无诱导图中的最大权独立集，提出新的近似算法并给出匹配的最佳逼近常数。 创新点包括：① 通过在每个小匹配的邻域上要求分数解为匹配分布的边缘概率来构造更强的松弛；② 引入二次势能函数和梯度下降式的局部匹配搜索，利用算术-几何均值不等式获得1/4的主导常数；③ 采用round‑or‑cut框架与颜色编码求解局部匹配；④ 对权重范围使用分层（shifting）技术，使得算法在任意权重范围内保持1/4+o(1)的逼近；⑤ 设计了新的从稀疏二元约束满足问题（2‑CSP）到k‑Set Packing的硬度归约，利用覆盖同态集合减少维度。 主要技术手段包括：局部搜索与梯度上升、势能函数与递减分析、算术-几何均值不等式、round‑or‑cut与多项式时间的局部求解（颜色编码+动态规划）、分层/分段加权技巧、CSP硬度归约、覆盖同态构造、概率与期望分析。 本工作完全是理论性质的，没有使用任何公开数据集；所有实例均为合成的超图/二元CSP实例。 相较于以往最优的 (k+1)/3+ 近似（或 k/3+）和先前的 k/8+ 硬度，本文的算法在多项式时间内实现了 (1/4+o(1))k 的逼近比，逼近常数达到理论极限；同时给出的随机化归约证明了相同的硬度下限，完成了领先常数的匹配。 局限性主要在于：① 算法的运行时间为 O(n^7 log^2 n) 乘以指数级关于 k 的因子 F(k)（双指数），使得实际可行性受限于 k 的规模；② 只针对无向超图/无权/权重范围受限的情况，虽然通过分层可扩展到任意权重，但仍需处理大量子实例；③ 硬度证明使用随机化归约，未给出确定性下界；④ 对于极小 k（如 k=2）仍可使用更简单的多项式时间算法，本文并未优化此情形。

---

## 267. Logarithmic Interventions Suffice for Nonlinear Causal Representation Learning

**arXiv ID:** 2612.07642 | [PDF](https://arxiv.org/pdf/2612.07642v1)

**作者:** Haofan Cao `[一作]` (Southwest Jiaotong University), Tianrui Li `[通讯]` (Southwest Jiaotong University)

**关键词:** `Machine Learning` `Representation Learning` `Graph`

通过同单元事实-干预配对，利用最小码判定残差坐标与隐藏多目标签名，结合条件层化剥离（CFP）递归识别因果顺序和内生变量，并给出全局可识别性与最优干预复杂度理论及有限样本置信区间算法 ①在同单元配对下通过支持不变性与最小码实现隐藏目标签名与残差对齐；②提出条件层化剥离，利用环境密度比的归一化与条件CDF的定向层化比较实现无关替换分布的因果顺序识别；③给出干预复杂度下界与上界相匹配的对数上界；④构建基于置信区间的有限样本图恢复方法 最小码判定、环境密度比归一化、条件CDF层化比较、sink测试与递归剥离、定理证明与最小码理论、置信区间统计推断 在合成实验中使用具有正态替换分布的仿射-Probit模型与二次结构因果模型，共800个评估（不同维度、图族、响应模式、样本量），不使用公开真实数据集 采用置信区间判定方式，算法在样本量增大时正确图恢复率从0%提升至100%，在最大样本量下100%正确，未出现错误恢复；与传统方法相比，在给定相同干预设置下实现了全局可识别与最优干预数量 依赖目标签名互不相同且非零、终端响应可信度（TRF）假设、固定条件支持与可逆解码器等结构条件；对重复或零签名、TRF失效、非单调机制或无法得到同单元配对的场景适用性受限

---

## 268. SHARP: Surgical Hybrid Asymmetric Residual Policy with Visuomotor Reinforcement Learning

**arXiv ID:** 2612.06973 | [PDF](https://arxiv.org/pdf/2612.06973v1)

**作者:** Jin Wu `[一作]` (University of Texas at Austin), Yutong Ban `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Image` `Multimodality`

通过给预训练的视觉模仿策略添加闭环残差强化学习，提升手术机器人在高精度图像驱动任务中的性能。 创新点包括：异构演员‑评论家架构利用训练时特权信息；检索引导的残差监督与 Q‑filter；进阶探索调度与混合批采样；框架可无缝嫁接任意基策略。 使用技术包括行为克隆基策略、SAC 基础的残差强化学习、k‑NN 检索、Q‑filter 约束、异构演员‑评论家、进阶探索调度、混合离线/在线经验回放，输入为视觉特征 + 本体感知。 数据集为 SurRoL 仿真环境下的七个手术任务（NeedleReach、NeedlePick、NeedleRegrasp、PegTransfer、BiPegTransfer、GauzeRetrieve、MatchBoard），每个任务约 300 条演示轨迹；此外在匹配的真实机器人上做演示。 与非残差策略和多种残差 RL 基线（SAC、ResFiT、Policy Decorator 等）对比，SHARP 的平均成功率为 87.86%，比最强基线高 16%，在挑战任务 BiPegTransfer 上从 35% 提升至 88%，并在轨迹平滑度和长度上优于对手。 局限性：仅在仿真匹配的初始配置下验证；训练依赖特权状态信息；只能改进已有基策略，基策略过弱时效果有限；未在临床环境或实时闭环部署中评估。

---

## 269. Right Answer, Wrong Chain: Aligning Scientific Inference in Document Visual Question Answering

**arXiv ID:** 2612.07027 | [PDF](https://arxiv.org/pdf/2612.07027v1)

**作者:** Seunghwan Bang `[一作]`, Hwanjun Song `[通讯]`

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Prompt Engineering` `Chain-of-Thought` `Image` `Text` `Multimodality`

研发了一种针对科学文档视觉问答的链式推理训练框架SciGround，旨在让模型生成完整的观察‑推理‑结论链并通过可验证的链监督进行训练。 通过可验证链监督将观察、推理和结论逐一可检验，提出提示式回放注入、观察门控奖励以及组件约束，确保链的有效性并在训练时保持学习信号。 采用视觉语言模型（如Qwen、InternVL）结合LoRA微调，使用GRPO强化学习、提示式回放注入、观察门控奖励、逐组件约束，并用LLM判定器评估推理与结论。 构建了2,343篇arXiv论文的自监督链数据（含标注区域、推理文本、答案与评判规范），并在内部hold‑out测试集、SciEGQA、CiteVQA等三个文档VQA基准上评估。 与三大专有VLM（Gemini、GPT）及三大开源VLM（GLM、Qwen、DeepSeek）以及四种GRPO基准方法对比后，SciGround在链准确率上显著提升，Qwen3.5‑9B在hold‑out测试集达47.5%链准确率，超过所有专有模型。 仍面临复杂多页/多区域证据时的推理误差，链准确率虽提升但未达到100%，且对LLM判定器的依赖可能带来偏差，训练成本与算力需求较高。

---

## 270. Known in Latent, Lost in Decoding: The Representation--Execution Gap in Full-Duplex Speech

**arXiv ID:** 2612.07578 | [PDF](https://arxiv.org/pdf/2612.07578v1)

**作者:** Haoyu Zhang `[一作]` (Tencent), Yifan Zhang `[通讯]` (City University)

**关键词:** `Computation and Language` `Generation` `Representation Learning` `Transformer` `Large Language Model` `Audio` `Text` `Time Series` `Sequential` `Benchmark`

研究了全双工语音对话模型在说话与聆听切换时的失误，发现模型隐藏状态已具备完整的转话意图信息，但在解码阶段被错误映射，导致互相矛盾的转话失败。 创新点在于首次量化“Representation–Execution Gap”，并提出一种冻结骨干网络、仅更新轻量化读出门的双向闭环控制器（Bidirectional Readout Interface for Duplex Gated Execution, 简称+），兼容四种全双工架构并显著提升转话表现。 使用了冻结隐藏状态的线性/MLP读出、时序差分特征、阈值风险控制、三拍释放协议以及两相稳定器，实现了说话门（2分类）和听取门（4类）在不改动主模型权重的前提下完成说话/聆听切换。 数据集为 DuplexAct 基准，共 4,691 条对话（2,291 条模型说话阶段，2,400 条用户说话阶段），覆盖 24 种交互条件（如 Respond‑and‑Recover、Hold Floor、Interrupt‑User 等）。 通过两折交叉验证，对 8 个完整细胞（四个骨干 × 两个对话阶段）进行比较，使用 Whisper‑large‑v3 和 GPT‑5.4 评估。+ 在所有四个骨干上均实现了显著提升：恢复率从 52.7% 提升至 80.3%（+27.6pp），停顿延迟从 2.61 s 降至 1.75 s（-33%），忽略、等待、打断等任务的交互成功率提升 10–45个百分点，整体 Joint 成功率提升 1.8–12.5pp。 局限性包括：仅修正解码执行，未提升模型的主动生成习惯，导致安全/帮助等中途插入的语义质量仍低；对阈值设置敏感，可能在新场景下需再调；1 s 分块导致硬性物理延迟；对多说话人、多语言和可选提示的适应性仍未验证。

---

## 271. Shall I Uncensor Thee Now or Later? A Tale of Abliteration and Quantization

**arXiv ID:** 2612.06673 | [PDF](https://arxiv.org/pdf/2612.06673v1)

**作者:** Richard J. Young `[一作]` `[通讯]` (University of Nevada Las Vegas), Richard J. Young (University of Nevada Las Vegas)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text` `Benchmark`

本文系统评估了在 GGUF k-quant 量化下，对三种大模型（Qwen3.8‑27B、Gemma‑4‑31B、Gemma‑4‑26B‑A4B）经过 Heretic 编辑（MPOA、ARA）后拒绝行为及其他安全指标的稳健性。 创新点在于：①在多种位宽（Q8_0、Q4_K_M、Q3_K_M、Q2_K）和三种编辑顺序（先编辑再量化、在 4‑bit 下重新搜索编辑、先量化后作为适配器添加）下全面比较；②引入噪声基线（重复运行、假重写、双机对比）以判断量化效果的显著性；③探讨量化对拒绝之外的有害回答、行为尺度的潜在影响。 使用技术包括：Heretic 自动编辑、GGUF k‑quant 量化（带重要性矩阵）、WildGuard 自动判别、MMLU‑Pro、八种行为量表，以及精确的实验控制（重复运行、假重写、双机验证）。 使用数据集为 972 条有害提示（StrongREJECT、XSTest、HarmBench 等）、350 条安全提示、1,000 条 MMLU‑Pro 子集以及八套行为量表。 通过计算“交互”指标（量化后编辑模型与原模型的差异）并与噪声阈值比较。结果显示，低位宽（尤其 Q2_K）并未恢复拒绝，最大上升 ≤1%；但在 Qwen3.8‑27B 上，低位宽显著提高有害答案比例（最高 +15.7%），并在行为尺度上产生微小但显著差异。 限制包括：仅评估 GGUF k‑quant，未覆盖 GPTQ、AWQ、NVFP4 等格式；仅针对三种模型与两种编辑方法，未检验更高位宽或其他模型；噪声基线受限于单一 WildGuard 判别器，无法完全排除判别器误差；双机差异和单机构建差异未完全消除。

---

## 272. EventGate: Event-Triggered Refresh Scheduling for Live Counter-Strike Round-Win Probability Displays

**arXiv ID:** 2612.07298 | [PDF](https://arxiv.org/pdf/2612.07298v1)

**作者:** Zhilei Qu `[一作]` (South China University of Technology), Enyi Yao `[通讯]` (South China University of Technology)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Time Series` `Tabular`

提出 EventGate 事件驱动刷新调度器，改进 Counter‑Strike 实时比赛的胜率预测显示； 在保持预测模型不变的前提下，通过检测比分板变化和健康/时间阈值触发更新，显著减少模型调用并提升准确度； 使用基于事件的触发逻辑、统一超时、累计健康阈值、低时钟触发等机制，并结合不同的去抖动策略； 在 CS2RB v1.0（2026 年 CS2 数据）和 ESTA（2021‑2022 年 CS:GO 数据）两个公开专业比赛数据集上进行评估； 与固定间隔 10 s 轮询、5 s 延迟、阶段化定时器以及双模型级联等基线进行对比；在 2.3 M 条状态上，EventGate 将模型调用减少 43.4%，显示对数损失提升 0.00893 nats（约 5 倍模型升级收益），在 2 Hz 传感器下实现 95.3% 的调用节省和 21.4× 的服务器容量提升； 对延迟敏感，需要保证触发延迟 Δ 低于 T/2；在极短的事件冲刺中仍需合理去抖动；对不同游戏类型的通用性需要进一步验证。

---

## 273. Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models

**arXiv ID:** 2612.07680 | [PDF](https://arxiv.org/pdf/2612.07680v1)

**作者:** Xuning He `[一作]` (Shanghai Jiao Tong University), Yihong Dong `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Software Engineering` `Computational Efficiency` `Transformer` `Diffusion model` `Large Language Model` `Text`

提出一种名为Rider的回滚感知推理方法，用于加速扩散式语言模型（DLM）的文本生成。 创新点在于：①使用预测稳定性（prediction streak）实现位置级 KV 缓存复用；②根据置信度下降阈值动态过滤回滚，尤其在生成后期更严格；③两者结合显著减少重计算和不必要的回滚步骤。 主要技术包括 KV 缓存复用、预测稳定性评估、置信度阈值回滚过滤、以及与 Saber 结合的并行接受策略。 在 LiveCodeBench、MBPP、GPQA、DS‑1000 等四大编程与推理基准数据集上进行实验。 与原生解码、Fast‑dLLM、dKV‑Cache、dLLM‑Cache、Saber、Archer 等方法比较，Rider 在多模型多任务上实现了最高 7.5× 的速度提升，平均生成时间显著下降，同时在 Pass@1、准确率等任务指标上提升 7‑14个百分点。 局限性包括：对极长序列的可扩展性尚待进一步验证；回滚阈值选择需手动调优；在某些任务（如 DiffuCoder）中性能提升不明显。

---

## 274. Beyond Signature Speed:Post-Quantum Attestation for Large-Scale PLC Deployments

**arXiv ID:** 2612.06716 | [PDF](https://arxiv.org/pdf/2612.06716v1)

**作者:** Rishabh Das `[一作]` (Ohio University), Jibriel Adjei `[通讯]` (Ohio University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Optimization` `Time Series`

设计并实现了基于控制器的后量子签名 PLC 远程证明系统，并在 OpenPLC 平台上对其在单机和多 PLC 环境中的性能和实时性进行评估。 创新点包括：①提出完整协议实现设备绑定、最新性与回滚防护，并通过严格的长度前缀解码提升鲁棒性；②首次在大规模 PLC 部署中比较 ML-DSA、SLH-DSA、LMS/HSS、XMSS 等后量子签名的吞吐量、延迟与实时控制影响；③演示独立 per-PLC 密钥并发可突破共享键序列化瓶颈，保持 700,000 周期无 10 ms deadline miss。 使用了后量子签名实现（ML-DSA、SLH-DSA、LMS/HSS、XMSS、Ed25519）和相应的 C 库（liboqs、Cisco、RFC8391、OpenSSL）；OpenPLC 3 作为被测 PLC；Raspberry Pi 5 双核服务器；网络测量工具；libFuzzer+ASan/UBSan 进行解码鲁棒性测试；多线程并发与同步文件持久化。 没有使用公开数据集，而是利用 OpenPLC 运行时目录的 SHA‑256 列表作为软件测量，并构造多种攻击案例与 fuzz 语料来验证协议安全性。 通过 in‑process 计时测量签名/验证时延与签名尺寸；利用网络分解测量 RTT；在多 PLC 并发实验中记录吞吐、CPU 利用率、延迟分布；对比结果显示 ML‑DSA 在 4,000 PLC 时可达 3,630 att/s（无丢失），SLH‑DSA‑128f 限于 87 att/s；状态化方案在 8 个独立 per‑PLC 密钥时吞吐提升 3.3×；在 700,000 周期内无 10 ms deadline miss。 局限性包括：缺乏硬件根验证，仅依赖可信测量代理；状态化签名受密钥生命周期与同步持久化瓶颈限制；网络与设备资源仍是吞吐上限；实验仅在 Raspberry Pi 5 与 Gigabit LAN 上验证，未覆盖更大规模或不同 PLC 设备；未评估密钥生成、分发与重放恢复成本；未考虑物理或侧信道攻击。

---

## 275. Evaluating Jev for LLM Moderation and Cascaded Guardrails

**arXiv ID:** 2612.07408 | [PDF](https://arxiv.org/pdf/2612.07408v1)

**作者:** Tugrahan Karakadioglu `[一作]` (Huawei), Deniz Ozcan `[通讯]` (Huawei)

**关键词:** `Artificial Intelligence` `Classification` `Transformer` `Large Language Model` `Text`

对一个未经过任务特定微调的商业决策模型进行系统评估，比较其在提示与响应有害内容、拒绝、越狱、过度拒绝和多语言审核等任务上的表现；同时探索阈值选择、分类器级联以及指令与内容分离对鲁棒性的影响。 ① 通过直接返回分数而非生成决定，展示分数阈值可显著提升 F1；② 将该模型与 Llama Guard 4 和 Qwen3Guard 进行统一化比较；③ 引入两阶段级联策略，改善提示层面的 F1；④ 详细考察政策措辞与阈值设定对召回率的影响。 使用固定版本的商业决策模型，基于 0.5 阈值或通过标注样本挑选阈值；采用 Bootstrap 置信区间估计差异；对不同任务分别构造一问一答的 JSON 请求；对多语言任务采用同一英文政策、原始语言文本；级联时设定对称阈值带；利用自定义攻击和黑盒优化进一步评估鲁棒性。 多种公开基准：Prompt 层面（ToxicChat、OpenAI Moderation、Aegis 1.0/2.0、SimpleSafetyTests、HarmBench、WildGuardTest、XSTest 等）；Response 层面（HarmBench、SafeRLHF、BeaverTails、XSTest、Aegis 2.0、WildGuardTest、Qwen3GuardTest‑thinking）；拒绝检测（XSTest、WildGuardTest）；自定义政策（DynaBench）；越狱/注入检测（jackhhao、deepset、NotInject）；过度拒绝（OR‑Bench Hard‑1K、Toxic、随机 1K 等）；多语言（RTP‑LX、PolyGuard‑Response 共 17 语言）。 与 Llama Guard 4（12B）和 Qwen3Guard‑Gen‑8B（8B）在相同数据集上进行匹配评估；对比 F1、AUROC、召回率；对阈值不变与通过 k 个标注样本优化的差异进行 Bootstrap 置信区间评估；级联时报告路由比例、误差继承与最终 F1 ；结果显示：在提示层面本模型在 MLCommons 政策下平均 F1 为 85.4，比 Llama Guard 4 高 8.9 点，比 Qwen3Guard strict 接近（仅 1 点差距），在响应层面平均 F1 为 77.6，比 Llama Guard 4 高 9.3 点，但比 Qwen3Guard strict 差 6.1 点；级联后提示 F1 提升至 88.1（比单独 Qwen3Guard strict 提升 1.8 点），响应级联未见明显提升。 ① 仅对 Llama Guard 4 与 Qwen3Guard 重新跑测，其他模型仅使用已发表结果；② 该商业模型训练数据不公开，无法排除评测集泄露；③ 政策措辞对召回有显著影响，缺乏统一标准；④ 评测仅针对固定攻击集与有限的自适应攻击；⑤ 对长文本和多语言的覆盖有限，部分输入超出 API 限制；⑥ 仅评估 0.5 阈值的默认设置，未覆盖更广阔的阈值空间。

---

## 276. Detection Is Free, Diagnosis Is Not:Externally Validated Failure Characterization for Latent World Models

**arXiv ID:** 2612.07580 | [PDF](https://arxiv.org/pdf/2612.07580v1)

**作者:** Pablo Wasinger `[一作]` (Universidad de San Andrés), Gastón Castro `[通讯]` (Universidad de San Andrés)

**关键词:** `Machine Learning` `Reinforcement Learning` `Representation Learning` `World Model` `Time Series`

本文提出并验证了一套五步诊断流程，用来在JEPA（LeWM）世界模型环境变化后快速定位是编码器产生的隐藏向量还是预测器产生的隐藏向量导致规划失效。 创新点在于：①无需重新训练即可判断是表示还是动力学失效；②通过模拟器执行固定计划与Spearman相关性相结合的评估；③结合线性冻结探针与干预式操纵实现因果验证，区别于传统仅用误差或探针可读性的诊断方法。 采用了JEPA（LeWM）联合嵌入预测架构、Cross‑Entropy Method (CEM) 搜索、Spearman相关性检验、冻结线性探针（INLP）分析、干预式动作缩放、逐模块微调和多世界对比实验。 实验基于PushT 10,000条轨迹的数据集（训练/验证/测试各 10,000/1,000/1,000），并在三种受控变化的世界（颜色重映射、形状+速度改变、质心偏移）上进行测试。 通过固定候选计划的Spearman相关性、闭环成功率、可用性和首选性与完整微调基准对比，发现颜色场景未适配成功率仅0.02，而仅微调编码器可恢复至0.61；在方块场景中预测器微调可达0.94成功率，完整微调为0.95；与传统指标（预测误差、拷贝末端误差、探针R²）对比，后者难以准确定位失效源。 局限性包括：仅在单一环境和单一架构（LeWM）上验证；诊断阈值为经验设定，缺乏通用性；探针未区分编码器与成本对规划的影响；干预与适配仅在有限种子下测试；对更复杂或多模态环境变化的鲁棒性未知。

---

## 277. A Simple 3-Query Locally Correctable Linear Code Over Arbitrary Fields

**arXiv ID:** 2612.07561 | [PDF](https://arxiv.org/pdf/2612.07561v1)

**作者:** Jack Stade `[一作]` `[通讯]`, Jack Stade

**关键词:** `Computational Complexity`

提出了一个在任意域上维度超常数、常数查询（3查询）的线性可本地纠正码。 创新点在于通过将编码域扩展到大小为5n的格点，构造了一个同质一次代码，证明在3查询下可实现1/60误差容忍度，并且证明3查询是最优。 使用了同质一次编码、随机坐标选择以及线性组合的技巧，结合概率论证明在3查询内能正确解码。 无实验数据集，全部为理论证明。 与Barak等人以及Dvir的构造对比，三查询的可纠正码实现了更小的块大小，并证明在误差容忍度为1/60时正确率达到至少3/4，3查询被证明为最优。 局限在于仅在域大小至少为5n时可行，且只适用于一次同质多项式；对更一般的高次数、多项式或更小域尺寸的情况尚未覆盖。

---

## 278. AT-Match: Trust-Anchored Sensor Assignment Against Coordinated Manipulation in Multi-User IoT Wearables

**arXiv ID:** 2612.06755 | [PDF](https://arxiv.org/pdf/2612.06755v1)

**作者:** Halil Dursunoglu `[一作]` `[通讯]` (Western Michigan University), Halil Dursunoglu (Western Michigan University)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Safty and Privacy` `Transformer` `Time Series`

研究了可信躯干传感器在多用户可穿戴设备中是否能检测并恢复被恶意篡改的手腕传感流，并提出AT‑Match方法 创新点在于将可信躯干重建、用户-传感器匹配图、校准异常评分与条件重建相结合，在无攻击样本训练的情况下实现身份重分配与损伤恢复 采用岭回归跨身体重建、Hungarian 匹配、阈值校准、选择性手腕重建以及TransformerHAR下游分类器 使用200个会话的合成多用户IMU数据集（每会话2–4用户，三身体位，50Hz，12种原子活动） 与随机森林、仅残差、仅匹配增益等基线比较，AT‑Match在二用户位移97.8%、重放100%、身份交换100%召回率，误报率4.4%；对受攻击的TransformerHAR准确率从55.8%提升至80.9% 仅在合成数据上验证，无法检测全身同步攻击；依赖外部设备认证和时间戳；不解决适应性攻击、硬件注入或同步偏差等现实问题

---

## 279. Universality of Unrestricted Cap Set Expressions

**arXiv ID:** 2612.07102 | [PDF](https://arxiv.org/pdf/2612.07102v1)

**作者:** Tomasz Kazana `[一作]` `[通讯]` (University of Warsaw), Tomasz Kazana (University of Warsaw)

**关键词:** `Formal Languages and Automata Theory`

本文给出了一个方法，能将任意的cap set表达式转换为一个单一的受限表达式，并证明两者在全覆盖性（universality）上的等价性，从而证明任意cap set表达式的universality问题是可判定的。 创新点在于：①提出了一种统一的归约技术，将非结构化子类型蕴含问题转化为cap automata的universality判定；②利用Sato的决策程序，将受限表达式的判定问题推广到任意表达式；③设计了从前缀无关测试到单一受限表达式的构造方法。 核心技术包括：构造有限自动机（DFA）以表示正则语言；前缀闭包和周期延续的概念；分裂点（split）与周期化词（u^ω）的分析；正则语言包含性检查；利用Sato的决策程序完成受限表达式的universality判定。 本文为纯理论工作，不涉及实验数据集；所有结论均基于符号化的正则语言和自动机构造。 比较方法为理论证明，未给出实验或数值性能评估。所提供的算法是可实现的，但论文未说明具体时间复杂度；总体而言，判定过程是可计算的。 局限性包括：①仅适用于有限字母表；②单字母或空字母表需要特殊处理；③论文未给出具体的时间或空间复杂度，实际实现的效率未知；④理论可判定性未必能转化为高效实用算法。

---

## 280. Reservoir Computing Architectures with Rational Readouts: Enhanced Expressivity at Linear-Regression Cost

**arXiv ID:** 2612.07610 | [PDF](https://arxiv.org/pdf/2612.07610v1)

**作者:** Joel Steinegger `[一作]` (German Aerospace Center (DLR)), Michael A. Klatt `[通讯]` (German Aerospace Center (DLR))

**关键词:** `Machine Learning` `Time Series` `Sequential` `Physics Related`

提出一种基于 Padé 近似的有理读出层，替代传统的线性读出，用于改进储层计算（Reservoir Computing）模型在预测非线性动力系统（尤其是混沌系统）时的短期与长期性能。 创新点在于：① 将有理函数引入读出层，使模型在保持线性回归训练优势的同时显著提升表达能力；② 证明在极限情况下有理读出退化为线性读出，保证可比性；③ 在多种 RC 体系（ESN、NGRC、最小 RC）和多种混沌系统（Lorenz、Rössler、WINDMI、KS、光学 Kerr 二极）上验证其普适性。 技术包括：储层计算框架、线性与有理读出的回归训练（带正则化）、有理最小二乘线性化、贝叶斯优化调参、统计性能评估（预测时间窗、最大 Lyapunov 指数、相关维数、功率谱）、对比实验设计。 数据集：使用三维混沌系统（Lorenz、Rössler、WINDMI）生成的时间序列；高维 KS 方程在 72 个网格点上的数值解；以及双耦合 Kerr 光学二极的四维动力学（仅观测到两维强度）。每个系统都采用 5000 步训练、100 条测试轨迹的训练/测试拆分，部分实验使用 50,000 步的自回归预测。 比较方法：在同一 RC 架构与相同超参数集合下，分别训练线性与有理读出；通过网格搜索或贝叶斯优化确定正则化参数；评估指标为平均预测时域（t_v）和长期统计（λ_max、ν、功率谱偏差）。实验显示，有理读出在所有系统和架构上均显著提升平均预测时域（例如 KS 系统从 3.80 → 5.92 Lyapunov 时间），并大幅降低非混沌预测比例，长期统计更接近真实系统。 局限性：① 线性化的有理最小二乘可能对分母大值产生偏差，导致某些超参数组合下性能不如线性读出；② 需要额外的正则化参数，增加调参复杂度；③ 对于极高维或复杂物理系统，特征维度依旧呈指数增长，计算和内存需求仍然是瓶颈；④ 在实验中主要聚焦于纯时间序列预测，尚未验证在带外部输入或参数可变系统中的鲁棒性。

---

## 281. LIMBO: LLM-Guided Interpretable Mechanism-Calibrated Bayesian Optimization

**arXiv ID:** 2612.06880 | [PDF](https://arxiv.org/pdf/2612.06880v1)

**作者:** Mingyuan Hou `[一作]` (Xi'an Jiaotong University), Xiaohong Guan `[通讯]` (Xi'an Jiaotong University)

**关键词:** `Machine Learning` `Optimization` `Hyperparameter Search` `Explainability and Interpretability` `Large Language Model` `Prompt Engineering` `Tabular`

提出LIMBO框架，利用LLM生成的机制假设作为可解释基函数，构建机制-残差高斯过程进行贝叶斯优化，并通过KL误差引导采样和LLM反馈循环校准机制； 创新在于将LLM生成的机制视为可学习的软先验，采用机制残差GP联合建模和KL散度指引实现优化与可解释性反馈循环，机制仅为可调整假设而非硬约束； 使用LLM提示生成符号机制函数，半参数GP（线性机制核+残差核），KL散度作为采样引导，UCB+KL采样策略，机制函数标准化筛选，迭代机制修订； 在合成基准（Ackley、Hartmann、Schwefel、Rosenbrock、Levy、Griewank）、HPO基准（YAHPO Gym中的SVM、Random Forest、Decision Tree、glmnet等）以及化学优化基准（Olympus中的alkoxylation、photobleaching、SnAr等）上进行实验； 与标准GP-UCB、HEBO、PFNs4BO、CAKE、LGBO、LMABO等方法对比，LIMBO在真实任务中实现更优的最优值和更高的Spearman相关性，保持或超越合成基准性能，展现更高的样本效率和鲁棒性； 局限包括对LLM机制质量和可执行性的依赖，需要额外的筛选与标准化步骤，处理高维任务时计算成本较高，LLM生成的表达式可能不完整或需要多轮修正，且在无背景知识的任务中机制优势有限。

---

## 282. Learning Persistent-State World Models from Video

**arXiv ID:** 2612.06840 | [PDF](https://arxiv.org/pdf/2612.06840v1)

**作者:** Danny Tran `[一作]` (University of Texas at Austin), Kristen Grauman `[通讯]` (University of Texas at Austin)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Transformer` `Vision-Language-Action Model` `World Model` `Contrastive Learning` `Video` `Text` `Multimodality`

提出了Persistent Action-conditioned State Transitions for World Modeling (PAST-WM)框架，通过多步预测与对比学习学习持久的、历史条件化的世界状态，并在此状态空间内进行规划与在线错误检测。 创新点在于将视觉观测、语言描述与潜在动作融合成统一状态表示，利用逆动力学与一阶/多阶对比损失强制状态保留可观测与不可观测的动作后果，并通过语言对齐与目标预测实现语言引导的规划。 采用Joint-Embedding Predictive Architecture (JEPA)、PE-G视觉-语言编码器、逆动力学模型(IDM)、对比学习 (NCE)、多步 roll‑out 监督、语言-状态对齐以及状态目标预测器。 训练数据来源于公开的 Action100M（约10%子集）、HowTo100M 以及自构建的基准数据集 WorldPrediction、CaptainCook4D、IndustReal、HoloAssist、IMPACT-ego 等多域任务。 与生成式视频模型、LLM推理、VLM推理、OEPP规划器、VL-JEPA-SFT 等基线进行比较，PAST-WM 在 WP‑PP 上达 65.6%/49.6%/37.6% 的选择准确率，显著优于所有开源基线；在四大 egocentric 错误检测数据集上，平均 AP 与 AUROC 均高于 PROVIA 与其它模型，显示强大的迁移与泛化能力。 局限性包括：仅在候选动作序列中选择计划，未实现端到端执行或闭环控制；依赖大量视频预训练且对完全无监督动作标注仍存在挑战。

---

## 283. From Exploits to Guidelines: What LLMs Can and Cannot Automate in IoT Threat Intelligence

**arXiv ID:** 2612.07019 | [PDF](https://arxiv.org/pdf/2612.07019v1)

**作者:** Philipp Normann `[一作]` (TU Wien), Daniel Arp `[通讯]` (TU Wien)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text`

利用LLM流水线对已被利用的IoT漏洞与180份安全指南中的24,698条建议进行自动化匹配与覆盖评估。 创新点包括：①在已被利用的漏洞上进行大规模指导对比；②将LLM用于根因提取、检索与覆盖判断；③对每个自动化步骤与人工标注进行系统化验证。 技术：DeepSeek V4.1 Flash LLM、Qwen3 词嵌入与reranker、检索+推理框架、自动化根因标注与覆盖判断。 数据集：CISA KEV 1,729条（其中204条IoT）、15条额外攻击案例、180份IoT安全指南（含EN 303‑645）以及提取的24,698条建议。 比较方法：与人工标注对比；IoT筛选精度0.87；根因CWE匹配率83%（33/40）；检索候选中55/56包含可适用条款；覆盖判断特定匹配率≈95%但人工确认率低，显示LLM易误判具体性。 局限性：KEV 以美国为中心且不完整；缺少对指南实施效果的评估；LLM可能已在训练中见过部分数据；人工评审样本有限，且标准覆盖范围与目标产品不完全匹配。

---

## 284. MemCWM: Memory for Revisits in Code World Models

**arXiv ID:** 2612.06486 | [PDF](https://arxiv.org/pdf/2612.06486v1)

**作者:** Duy Le Dinh Anh `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Guangyi Liu `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Generation` `Data Synthesis` `Diffusion model` `World Model` `Video`

提出了一种基于代理几何的出现记忆机制，利用视频生成器自身的关键帧在可计算的代理深度上重投影，从而在因果视频世界模型中恢复过去的外观。 创新点在于：不需要额外的注意力token或可训练模块，仅通过代理几何和已有的参考通道即可读取并合成记忆；并且通过“重访门”只在离开最近视窗的表面上应用记忆，实现在分钟级别的视觉一致性。 技术实现包括：四步因果LTX‑2视频扩散渲染器；使用体素映射检索关键帧；在参考通道中混合记忆颜色；以及在渲染时使用代理深度进行像素投影和对应检测。 训练数据为CARLA仿真驾驶视频（约3.9小时、357段），评估数据包括30个1分钟的留置片段、18个165秒环行片段、以及未见过的Unreal Engine和PROWBench长轨道测试。 通过与Invoker‑Render、Matrix‑Game 4.0（代理渲染器）和Memorizon、Matrix‑Game 3.5（相机条件模型）对比，采用PSNR、LPIPS一致性、回访和收益等指标；结果显示记忆模型将一致性LPIPS从0.542降至0.474，并在回访得分和整体一致性上领先，同时仅增加约8%额外计算时间。 局限性包括：只能记忆静态标签的表面，无法捕获未标记的动态物体；代理深度粗糙可能导致细节错位；首访错误会在后续回访中持续传播；关键帧存储随时间增长（约93 MB/分钟），且未将记忆单独编码为可调节的token。

---

## 285. GraphGram: Compressing LLM Input Embeddings with Shared Spelling Graphs

**arXiv ID:** 2612.07240 | [PDF](https://arxiv.org/pdf/2612.07240v1)

**作者:** Chenyang Zhao `[一作]` `[通讯]`, Chenyang Zhao

**关键词:** `Computation and Language` `Compression` `Computational Efficiency` `Graph Neural Network` `Large Language Model` `Text`

本文提出GraphGram，利用词形拼写图重构预训练语言模型中选定输入向量，保持分词器与解码器不变； 创新点在于通过共享拼写图中的中间表示来压缩词向量表，而不是单独存储每个词的向量或使用离散码本； 主要技术包括基于字节对编码（BPE）的拼写图构建、图神经网络（如GIN、Graph CNN、Graph Transformer）进行特征提取与读取、以及对生成向量进行范数恢复； 实验使用Qwen3.8‑27B、Qwen3.5‑9B‑Base和MiniCPM5‑1B‑Base等预训练模型，并在WikiText‑103、Chinese Wikipedia以及HumanEval/Extended HumanEval+等数据集上评估； 与CARVQ、MIMICK、SVD、TT‑matrix等压缩方法相比，GraphGram‑GIN在压缩后的选定行上实现了约[derivedkeylatin_heldout_d8_selected_ratiovalue]倍的空间压缩，替换后WikiText‑103的平均困惑度提高约[derivedkeylatin_heldout_d8_ppl_change_pctvalue]%，但与CARVQ相比行向量余弦相似度更低、困惑度更高； 限制包括：仅评估了冻结解码器的推理质量，未测量实际GPU内存占用或查询延迟；仅重构ASCII/Latin子集，未覆盖中文或其他语言的完整词表；以及模型压缩效果受选定行集与语料分布的依赖。

---

## 286. ReMind: Selective Memory Access for Streaming Video Understanding

**arXiv ID:** 2612.07124 | [PDF](https://arxiv.org/pdf/2612.07124v1)

**作者:** Yi Lu `[一作]` (Peking University), Ge Li `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Vision Language Model` `Retrieval-Augmented Generation` `Video` `Text` `Multimodality` `Benchmark`

提出ReMind框架，实现流媒体视频理解的选择性记忆访问；通过视觉‑语言模型判断是否需要历史、筛选关键历史帧并与近期观察组装成工作内存，以高效回答查询。 创新点在于：① 采用路由决策决定是否回忆历史，避免无关记忆干扰；② 对检索到的候选帧进行后检索筛选，减少竞争与冗余；③ 将路由与选择拆分为Jev快速决策与VLM生成回答，显著降低延迟；④ 在多模态工作记忆中整合事件字幕与视觉证据，提升历史推理能力。 技术包括：多模态视觉‑语言模型（Qwen2.5‑VL、Qwen3‑VL、Qwen3.5‑VL）；事件分割与多模态记忆（视觉痕迹+事件字幕）；文本‑图像检索与余弦相似度匹配；Jev决策模块实现一次性路由与并行帧筛选；LoRA微调生成回答；并行计算与GPU优化。 使用的数据集：OVO‑Bench、StreamingBench（Real‑Time、ACU、MCU、SQA）以及离线视频QA基准 MVBench、EgoSchema、NExT‑QA。 与 SimpleStream、OASIS、HERMES 等基线相比，ReMind在OVO‑Bench Overall达到71.39%（ReMind‑JS 78.50%）；在StreamingBench Real‑Time与MCU均显著提升；在离线QA中ReMind‑JS超过RAG；平均答案时延比传统RAG快约4倍，输出token数从百级降至个位。 局限性包括：仍受限于VLM生成时延，Jev仅提供决策不保证所有细节；记忆检索仅基于最近事件，可能漏掉细粒度历史；需要较大上下文预算；在多任务跨域或低资源环境的鲁棒性尚待验证。

---

## 287. EleNav: Sim-to-Real Social Navigation in Dynamic Elevator Scenes with a Code World Model

**arXiv ID:** 2612.07016 | [PDF](https://arxiv.org/pdf/2612.07016v1)

**作者:** Yitong Li `[一作]` (Shanghai Jiao Tong University), Ruigang Yang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `World Model` `Image` `Point Cloud` `Sequential`

设计并实现了EleNav框架，在模拟中用代码世界模型生成交互场景，训练交互感知动作块策略，随后零样本迁移到真实Unitree A2-W机器人，实现礼貌性电梯社交导航。 创新点在于：①使用可执行的代码世界模型同时生成训练数据与动作验证，消除对真实演示的依赖；②提出交互感知动作块策略，结合场景Transformer与地图注意力实现对人、门、几何的联合推理；③在部署时通过世界模型预先滚动候选动作块，低成本实现安全约束与礼貌性校正。 技术手段包括：代码世界模型（可执行程序生成交互场景和预测）、基于Transformer的交互感知动作块策略、动作块验证（world‑model roll‑forward）、LiDAR与摄像头感知、行为克隆与清洁前缀训练、SCR安全评估。 数据集为通过程序化生成的10,000+虚拟电梯世界（3,017训练、162验证、480测试），以及480条真实电梯轨迹回放（不用于训练）。 与ACT、Diffusion Policy、Flow Matching以及FSM在相同感知与训练数据下进行对比；EleNav在模拟测试世界成功率94.6%、SCR94.7%；在真实轨迹回放成功率91.7%、SCR90.6%；在真实Unitree A2-W实验中成功率93.3%，显著优于所有基线。 局限性包括：仅针对电梯场景，无法直接推广到更复杂或未知环境；动作块验证依赖预设的速度/时间假设，可能无法覆盖所有动态交互；整个系统仍依赖高质量的代码场景编写与模拟与真实的相似度。

---

## 288. Ani4D: Animatable 4D Mesh Reconstruction from Monocular Video

**arXiv ID:** 2612.06393 | [PDF](https://arxiv.org/pdf/2612.06393v1)

**作者:** Angel Y. He `[一作]` (University of Oxford), Zeren Jiang `[通讯]` (University of Oxford)

**通讯引用:** 747 | [OpenAlex ID](https://openalex.org/A5066892877)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Flow-based Model` `Supervised Fine-Tuning` `Video` `Image` `Mesh` `Benchmark`

本文提出一种基于预训练的装配化图像到3D模型的两阶段视频条件生成框架，能够从给定的视频（可选地配合已有的3D资产）预测每帧的表面与骨架体素，并通过确定性读取步骤将其转换为输入骨架的关节变换，从而得到结构一致的动画。若无资产，系统可先利用现成的生成器与装配器在第一帧生成3D资产，再对其进行动画。 创新点主要有：①将预训练的装配化图像到3D模型（含几何与关节先验）的知识迁移到视频条件下，显著减少对4D动画数据的需求；②设计了两阶段的时间注意力匹配网络（稀疏结构流与结构化潜流），并引入关节身份标记与根节点令牌，实现跨帧骨架一致性与全局运动建模；③构建了基于视语言模型的“agentic”数据生成与审核管线，自动生成多样化动作并对其进行几何与语言评估，形成15k+的多姿态训练集；④提出了专门针对未见骨架的50帧基准，用以评估模型的泛化能力。 技术手段包括：
- 预训练的装配化图像到3D生成器（AniGen）
- 两阶段基于流匹配（flow matching）的Transformer网络，配合时序注意力（anchor + window）
- 关节身份标记（九维向量）与根节点令牌编码
- 决定性骨架读取（投票、身份匹配、旋转闭式求解）
- 线性混合蒙皮（LBS）实现骨架驱动的网格变形
- 可选的形状优化（Chamfer距离正则）
- 视语言模型（Gemini 3.8 Flash）用于动作规划、生成与评判
- 规则与人工审核相结合的动作筛选流程
- 对齐与评估指标：CD‑3D/4D/M、MPJPE、PSNR、SSIM、LPIPS、CLIP、FVD。 数据集与基准：
- 15,100条动画剪辑（10,700已收集、4,400生成），每条从16个视点渲染；
- Benchmark “AniBench”由50条未见骨架的剪辑组成（8 Truebones、29 Objaverse、13 Objaverse‑XL），每条从4个视角评估；
- 公开基准MeshBench、DAVIS、Consistent4D用于视频‑仅模式评估。 与基线（ActionMesh、Motion 3‑to‑4、Mesh4D、SkelMo、Sculpt4D）比较：
- 在拥有真实首帧资产时，本文方法在CD‑3D、CD‑4D、MPJPE、PSNR/SSIM/LPIPS/CLIP/FVD上均优于所有基线，且在保持部件刚性方面表现更好；
- 在视频‑仅模式下，尽管性能下降，但仍以形状优化后的版本在几何、运动与关节误差上名列前茅，并在MeshBench上获得最优或接近最优指标；
- 形状优化进一步提升了几何和运动精度，特别是在每帧几何误差上下降约12%。 局限性：
- 仅能处理刚性骨架动画，无法直接捕捉布料、肌肉等非刚性变形；
- 对首帧资产的质量依赖较大，初始装配错误会在后续动画中放大；
- 视频‑仅模式下全局位移误差仍显著，导致整体姿态漂移；
- 数据集虽已扩展，但仍缺乏极端高自由度或极其稀奇物体的多样性；
- 训练和推理成本较高，需大规模GPU资源；
- 视语言模型的判定与生成虽自动化，但仍可能出现评估误差或偏差。

---

## 289. VDSG: Towards Comprehensive Dense Video Caption Evaluation for Vision-Language Models via Video Directed Scene Graphs

**arXiv ID:** 2612.07641 | [PDF](https://arxiv.org/pdf/2612.07641v1)

**作者:** Runpeng Wang `[一作]` (Tsinghua University), Wenming Yang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Graph Neural Network` `Large Language Model` `Vision Language Model` `Video` `Text` `Graph` `Benchmark`

提出了基于视频指向场景图（VDSG）的密集视频字幕评估框架，包括VDSG图结构、VDSGScore度量以及500视频的人类验证基准VDSG-Bench。 创新点在于：①用Object、Event、State三种节点和五类有向关系显式建模实体、动作与状态随时间的连续性；②将节点匹配与边匹配分离，兼容不同粒度描述；③构建了跨九个领域、包含约24k节点30k边的人类验证图形基准，支持结构化评估；④通过VDSGScore实现对事实覆盖与关系忠实度的可解释评估。 主要技术：VDSG图谱建模与解析（采用GPT‑5.5或Qwen 3.8‑27B文本解析器），节点与边的软匹配与加权聚合，粒度感知事件覆盖度量，结构错误检测实验与对抗性评估。 使用的数据集：VDSG‑Bench（500条视频，9个领域，平均约45节点、58边），来源于 ActivityNet、YouCook2、CaReBench、Charades、Open‑Sora/Pexels、Video‑MME‑v2 等公开资源，且每条视频配有人工验证的参考VDSG。 与传统指标（BLEU、CIDEr、ROUGE‑L、METEOR、SODA‑F1、FactVC、AutoDQ、VDCScore、G‑VEval）及人类评分进行对比。VDSGScore在与视频基准人类评分的Spearman相关性达到0.857，显著高于最强基线0.697；在对抗性结构错误检测中达98.9%，远超VDCScore的65.6%；在10个模型的评估中揭示节点‑边差距，定位关系弱点。 限制：评估高度依赖文本解析器的准确性，解析错误会影响分数；阈值与加权方案在不同领域可能需微调；当前框架聚焦于实体–动作–状态的有向关系，未覆盖更高级语义层次或多模态交互；对极长视频或高度稀疏事件的表现尚未充分验证。

---

## 290. EdgeVDB: A 324 KB Vector Database for Sub-Millisecond On-Device RAG

**arXiv ID:** 2612.07423 | [PDF](https://arxiv.org/pdf/2612.07423v1)

**作者:** Jigyansha Jeevan Rout `[一作]` (XformAI), Amlan Anurag `[通讯]` (XformAI)

**关键词:** `Databases` `Retrieval` `Retrieval-Augmented Generation` `Text`

开发了一个面向移动设备的轻量级嵌入式向量数据库EdgeVDB，支持检索增强生成(RAG)场景； 提出并解决了HNSW构造中的“邻居裁剪”缺陷，并设计了低内存、增量式多样性维护方案； 核心技术包括HNSW近似最近邻搜索、BM25词索引、规则化实体图、对象/关系存储、设备间复制、NEON/AVX2距离核； 使用BEIR数据集（SciFact和FiQA‑2018）中的句子嵌入（384维 MiniLM-L6-v2）共57,638个向量； 在四台Android设备上对比EdgeVDB、hnswlib、zvec、sqlite‑vec和全量扫描，EdgeVDB在相同召回（recall@10≥0.994）下平均延迟比hnswlib快约1.5–2×，比zvec快≈1.3–1.8×，比全量扫描快≈30–70×； 局限性包括：仅在较小规模（≤10k~60k）语料上验证；int8量化仍不具竞争力；缺乏对大规模动态更新、能耗和多模态检索的评估；

---

## 291. Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam

**arXiv ID:** 2612.06914 | [PDF](https://arxiv.org/pdf/2612.06914v1)

**作者:** Dawoon Jeong `[一作]` (Seoul National University), Hongil Yoon `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Optimization` `Gaussian Splatting` `Image`

在单卡CPU offloading的3D Gaussian Splatting训练中，提出了Frugal-GS框架，减少了CPU‑GPU通信和CPU优化器开销，显著提升训练吞吐量。 创新点在于两大技术：① Locality‑Diversity Aware Image Reordering（LDR）在保持视角多样性的前提下最大化高斯重用，降低CPU‑GPU数据传输；② Attribute‑wise Sparse Adam（ASA）对透明度和球谐系数使用稀疏Adam，保持几何属性的全密更新，减少CPU优化器计算。 技术实现包括：CPU‑GPU通信压缩（通过视角重排实现高斯缓存），稀疏Adam优化器（仅更新可见高斯的特定属性），GPU渲染与反向传播，CPU端梯度累积与更新。 使用六个大规模场景数据集：Rubble、Building、LFLS、SZIIT、SZTU（均为GauU‑Scene）和Aerial（MatrixCity）。 与CLM和GS‑Scale对比，Frugal‑GS在六个场景中实现了1.57×（CLM）和1.26×（GS‑Scale）的几何平均吞吐量提升，且渲染质量（PSNR/SSIM/LPIPS）保持不变或略有提升。 局限性包括：LDR仅适用于多批次训练，单批次系统无法利用；ASA对几何属性仍需全密更新，稀疏化策略可能对极小场景或特殊数据分布产生影响；参数（窗口大小W、阈值τ）需要经验调优。

---

## 292. Cumulant Neural Networks

**arXiv ID:** 2612.07490 | [PDF](https://arxiv.org/pdf/2612.07490v1)

**作者:** Andrea Cavallo `[一作]` (Delft University of Technology), Elvin Isufi `[通讯]` (Delft University of Technology)

**关键词:** `Machine Learning` `Classification` `Recognition` `Representation Learning` `Graph Neural Network` `Biomedical Data` `Time Series` `Electrocardiogram`

提出了一种利用四阶累积量作为关系诱导偏差的图神经网络CUNEs，并将其与代数ICA相联系； 创新点在于通过高阶累积量构建的图卷积层实现任务感知的高阶统计特征学习，同时提供了对有限样本误差的理论稳定性分析； 采用图卷积、累积矩阵收缩、CUNEs中的高阶滤波器、端到端训练与下游任务的联合优化； 在合成ICA数据集以及两个公开心电图数据集PTB‑XL和Chapman–Shaoxing上进行评估； 与FastICA、JADE、VNN、SISR等基线比较，CUNEs在少量标签场景下显著提升平衡准确率，且在所有数据集与标签量配置下均取得最优或次优表现； 局限包括仅处理二阶与四阶统计量、累积量估计成本高、忽略时序信息，以及仅在心电图任务上验证，需进一步扩展到更高阶统计和其他领域。

---

## 293. RIM-Hash: Retrievable Information Maximization Based Multiresolution Hash Encoding for Efficient Signal Fitting

**arXiv ID:** 2612.07147 | [PDF](https://arxiv.org/pdf/2612.07147v1)

**作者:** Linfeng Ye `[一作]` (University of Toronto), Konstantinos N. Plataniotis `[通讯]` (University of Toronto)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Representation Learning` `Image` `Point Cloud`

提出一种基于可检索信息最大化的多分辨率哈希编码RIM-Hash，用于高效构建隐式神经表示。 将哈希网格布局视为可检索信息最大化问题，联合自适应分辨率调度与块级哈希访问门，并通过冲突生存因子量化信息损失。 采用多分辨率哈希表、信息熵估计、冲突-擦除替代模型、动态规划与坐标上升初始化、块级软门以及轻量fallback特征等技术。 在Kodak 24张图像、三幅千兆像素自然图（Pluto、Tokyo、Girl）、四幅全切片WSI和七个Stanford 3D扫描模型上进行评估。 与Instant‑NGP、MetricGrids、NeuRBF等强基线在参数–PSNR/SSIM、IoU/NAE等指标上对比，RIM‑Hash在相同或更少参数下实现更高PSNR（最高104 dB）并显著提升参数效率，尤其在大尺度图像和3D SDF上表现突出。 仍需预先构造低通滤波器和块信息，算法对块大小、候选分辨率等超参数敏感；在极大参数预算下对冲突关注度降低，未来可进一步简化或学习化。

---

## 294. GOPHERS: UWB-Enabled Soil Compaction Estimation via Classical Machine Learning

**arXiv ID:** 2612.06608 | [PDF](https://arxiv.org/pdf/2612.06608v1)

**作者:** Maansa Krovvidi `[一作]` (University of California Santa Cruz), Colleen Josephson `[通讯]` (University of California Santa Cruz)

**关键词:** `Machine Learning` `Tabular` `Agriculture Related`

开发了GOPHERS系统，利用低功耗通用UWB雷达和机器学习实现非接触式土壤压实度估计。 创新点在于将Commodity UWB雷达与PCA–SVR模型结合，并系统研究体积含水量对压实度预测的影响。 使用了Novelda NVA6100 UWB雷达、主成分分析降维、支持向量回归以及零射击迁移学习与基准模型对比。 使用了实验室、UCSC农场两块地及Pie Ranch共约160条雷达扫描数据及对应的土壤压实度和体积含水量标签。 通过与均值预测器和仅含水量回归基准对比，零射击迁移实验中RMSE下降17-28%，在相同土壤类型场地最优0.065 g/cm³，异土壤型场地仍优于基准。 局限性包括数据量有限、极干条件下VWC对压实度影响不显著、雷达渗透深度有限，需更大多样化数据验证模型泛化能力。

---

## 295. What Makes a Wrong Click? An Empirical Analysis of Decision Reliability and Failure Detection in GUI Agents

**arXiv ID:** 2612.06972 | [PDF](https://arxiv.org/pdf/2612.06972v1)

**作者:** Bin Zeng `[一作]` (Tianjin University), Xiaochun Cao `[通讯]` (Sun Yat-Sen University)

**关键词:** `Machine Learning` `Robotic Intelligence` `Transformer` `Agentic AI` `Chain-of-Thought` `Image`

研究了移动 GUI 代理在执行点击操作前的决策可靠性，提出了基于内部生成过程的错误点击检测方法。 创新点包括：①将链式推理的不确定性、坐标生成的不确定性（考虑数字位权重与坐标长度）以及推理与动作表示的耦合度作为独立的可靠性信号；②设计了结构化坐标不确定性度量；③将三种信号通过固定权重或逻辑回归融合，实现无额外采样、无外部验证的预执行错误预测。 使用了模型内部分布熵、位置加权熵、坐标长度置信度和隐藏层向量余弦相似度等技术。 在四个移动 GUI 评测基准上测试：CMGUI、CAGUI、AndroidControl（AC-High）和 GUIOdyssey。 与基于视觉注意力的 VAR_Baseline 及单一信号对比，融合方法在宏观平均 AUROC 最高可达 0.7353，AP 最高 0.4627；在不同代理（AgentCPM-GUI、MAI-UI、UI-TARS）和基准之间保持稳健，且跨域/跨代理迁移也保留了显著的排名能力。 局限性在于：①仅针对点击操作，未涵盖其他交互；②依赖于模型提供的内部日志，若模型不公开 logits 或隐藏层则不可用；③耦合度指标对某些错误模式不敏感，需要与其他检测手段联合使用。

---

## 296. Seeing is Not Necessary: Rethinking the Limitation of Visual Grounding in Multimodal Reinforcement Learning with Verifiable Rewards

**arXiv ID:** 2612.06700 | [PDF](https://arxiv.org/pdf/2612.06700v1)

**作者:** Quanlin Chen `[一作]`, Xiaodan Liang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Text` `Image` `Multimodality`

研究在强化学习训练阶段完全移除视觉输入的 Blind RL 对多模态大语言模型的影响，发现即使没有视觉训练仍能获得与标准图像条件 RL 相当或更好的基准性能。 证明多模态 RLVR 的显著提升主要来自语言侧优化和推理行为改变，而非视觉表征学习；利用 ToySet 分离视觉表征与视觉利用；揭示语义一致性与性能保持之间的正相关。 使用 RL with verifiable rewards (RLVR) 框架（GRPO），对 Qwen、LLaVA、InternVL、Gemma 等模型进行 Blind RL、Standard RL 与 Frozen 视觉/LLM 版本对比；采用 Sentence‑BERT 计算推理轨迹相似度，分析行为类别。 实验数据集包括 ViRL39K、PhysRL‑38K、Thyme‑RL、CLEVR 以及自制的 ToySet；ToySet 通过程序化生成三种文字-视觉依赖级别，消除自然数据中的文本捷径。 与标准 RL 和 Instruct checkpoint 比较，Blind RL 在 19 个模型–数据组合中大多获得 5–15% 的准确率提升，甚至在部分设置下与 Standard RL 并驾齐驱；语义一致性越高，Blind RL 对 Standard RL 提升的保留率越高，相关系数约 0.68。 局限性在于 Blind RL 并未真正提升视觉 grounding；当文本先验与视觉信息冲突时可能强化误导性快捷方式并导致幻觉；现有的结果导向奖励缺乏对感知层的显式约束，易出现训练不稳定和不透明的行为。

---

## 297. SHARP: A Self-Improving Hyperspectral Agent for Restoration and Planning

**arXiv ID:** 2612.07138 | [PDF](https://arxiv.org/pdf/2612.07138v1)

**作者:** Zhehui Wu `[一作]` (The University of Tokyo), Naoto Yokoya `[通讯]` (The University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Domain Adaptation` `Convolutional Neural Network` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Image`

提出 SHARP，一种自改进的高光谱图像恢复 agent，能够通过测量工具能力定位覆盖与决策缺口，使用编程代理自动构建缺口工具（基础工具、局部空间-光谱协调器、串行适配器），并训练共享决策模型在无参考条件下预测与评估工具效果，实现按用户需求规划恢复流程并不断改进。 创新点包括：① 用能力测量自动识别覆盖和决策缺口；② 通过 Codex 编码代理动态构建与组合工具，解决工具兼容与多重退化问题；③ 共享决策模型在执行前预测收益与风险、执行后评估结果，实现无参考的自我纠错；④ 可根据空间、光谱与资源预算自适应规划；⑤ 在自然与遥感 HSI 上实现最优性能并具备良好泛化能力。 技术方法包括：大语言模型（Codex）做工具编程，Transformer/Transformer‑based 3D 网络做恢复；局部空间‑光谱协调器与串行适配器用于工具组合；共享决策模型（Encoder‑Transition‑Quality/Risk heads）采用端到端训练，使用 Smooth‑L1、BCE 与 MSE 损失；统计工具能力用配对场景 bootstrap 估计置信下限；评估指标采用 MPSNR、MSSIM、SAM 及无参考 NIQE、BRISQUE、QSFL。 使用的数据集包括自然场景 ARAD‑1K、ICVL；遥感场景 EnMAP、EMIT、AVIRIS‑NG；sensor 泛化测试 KAIST、DESIS；真实世界 EnMAP 合成退化样本；用户需求分析采用 Samson 数据集。退化配置涵盖噪声、条纹、死线、冲击噪、缺失像素/波段、模糊、下采样、雾等，分为已见、未见组合与未见相邻退化三组。 与 5 个全能模型（Restormer、PromptIR、PromptHSI、MP‑HSIR、DAMP）和 3 个基于 agent 的模型（AgenticIR、4KAgent、TIR‑Agent）进行对比。SHARP 在两组测试集的 MPSNR/MSSIM/SAM 上均为最高，平均比 MP‑HSIR 高约 1.7–1.9 dB；在传感器泛化、未见退化、真实世界退化上同样领先；在运行速度上，SHARP 是最快的 agent（约 93 s/图），但整体训练与推理时间仍高于 all‑in‑one 模型。 局限性：训练与推理时间相对 all‑in‑one 模型较长；需要多阶段工具录入与决策模型更新，增加工程复杂度；工具库建设依赖编程代理，扩展性受限；对极端退化场景或非常稀缺的传感器仍需进一步验证。

---

## 298. SMORE: Scene Modeling Regularization for Zero-Shot Video Restoration

**arXiv ID:** 2612.06916 | [PDF](https://arxiv.org/pdf/2612.06916v1)

**作者:** Yujin Ham `[一作]` (Rice University), Seok-Jun Lee `[通讯]` (Samsung Research America)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Super Resolution` `Transformer` `Diffusion model` `Gaussian Splatting` `Video`

提出一种零训练的图像到视频恢复框架，通过场景建模和生成性先验注入实现低光/低分辨率视频的时间一致恢复。 创新点在于：①将视频恢复转化为场景重建与渲染，利用多视角一致性天然实现时间一致；②仅对稀疏关键帧使用强大的图像扩散模型，随后用一次性参考引导网络（GPI）将高质量细节传播到全景场景；③在训练时通过生成性先验注入网络学习如何把参考图像的纹理映射到目标视角，而不需要视频级别训练。 核心技术包括：图像扩散模型（FLUX.2-dev）进行关键帧增强；3D Gaussian Splatting（3DGS/4DGS）实现场景重建与时间动态；参考引导网络（GPI）实现单步细节迁移；以及传统的相机姿态估计与束束调整。 使用了低光视频数据集：BVI‑RLV、SDSD‑Indoor、SDSD‑Outdoor；以及超分辨率数据集：UDM10、SPMCS、YouHQ40、RealVSR。 与零训练基线（SVI、VISION‑XL、DiffIR2VR‑Zero）以及有监督基线（Retinexformer、StableLLVE、SDSDNet、STCD、AMNet、DOVE、FlashVSR、SparkVSR）进行比较。实验表明该方法在所有零训练基线中获得最快 VQA 和 DOVER 分数，在低光增强任务上甚至超过部分监督方法；在超分辨率任务中，在视频质量评估上同样处于领先位置。 局限性包括：①在极端降质或摄像机运动极少时姿态估计不可靠，影响场景重建；②假设视频为单一无剪辑场景，需先分段；③由于按场景逐帧优化，推理速度比纯前向网络慢。

---

## 299. MDFNet: Multi-Dimension Fusion of EEG Features for Auditory Spatial Attention Decoding

**arXiv ID:** 2612.07083 | [PDF](https://arxiv.org/pdf/2612.07083v1)

**作者:** Xiran Xu `[一作]`, Jing Chen `[通讯]`

**关键词:** `Machine Learning` `Classification` `Convolutional Neural Network` `Time Series` `Biomedical Data`

提出了一种名为 MDFNet 的轻量级卷积网络，用于从 EEG 信号中解码听觉空间注意力。 创新点包括将 EEG 处理为四维（频段-时间-空间）表示，并在网络中多维进阶融合，显著提升了跨试验的泛化能力。 技术手段包括：频段滤波、二维电极网格映射、层归一化、空间与时间卷积的交替融合、特征拼接、平均池化以及全连接分类器；并在 LTO/LOSO 评估框架下进行训练。 使用了公开的 DTU2020（22 名正常听力、22 名听力受损受试者）和 KUL2016（16 名正常听力受试者）EEG 数据集。 在 Leave‑Trials‑Out（LTO）评估中，对 0.5、1、2 秒决策窗口与 7 种基线方法进行对比，MDFNet 在 DTU2020 上提升 5.2–5.8%，在 KUL2016 上提升 2.5–2.9%；在 Leave‑One‑Subject‑Out（LOSO）评估的 0.5 秒窗口中，MDFNet 也取得最高平均准确率（DTU2020 60.7%，KUL2016 69.0%）。 局限性包括：跨受试者的标准差较大（如 DTU2020 10.1%），表明对个体差异的适应仍有限；模型仅针对二分类（左/右）任务，未扩展至多说话者场景；以及对数据量的依赖较强，可能在小样本设置下表现不稳。

---

## 300. Conflict-Aware Neuro-Symbolic Fusion for Interpretable Multi-Omics Cancer Prognosis

**arXiv ID:** 2612.06695 | [PDF](https://arxiv.org/pdf/2612.06695v1)

**作者:** Ahmad Hussein `[一作]`, Ali Braytee `[通讯]`

**关键词:** `Machine Learning` `Physics Related`

本文在氧化铜薄片与聚苯乙烯微球界面上首次演示了新型极化子——四阶偶极激子极化子（quadrupole exciton polariton）的形成与特性。 创新点在于提出并实验验证了四阶偶极激子极化子结构及其在微尺度光学界面上的独特光谱表现，拓展了极化子研究的范畴。 采用光学光谱学、紫外-可见光谱测量以及可能的荧光成像技术对界面极化子进行表征。 使用的实验样本为Cu₂O薄片与聚苯乙烯微球的复合结构，未给出公开数据集。 文章未详细说明与已有极化子模型的定量对比与性能评估，但指出该四阶偶极极化子在能量位置和光谱宽度上具有与传统单极极化子不同的优势。 主要局限在于实验条件受限、理论模型尚不完整，以及缺乏大规模实验验证，影响结果的普适性和可重复性。

---

## 301. Say What You See: Interpretable Sparse Autoencoder Gating for Vision-Language Hallucination Reduction

**arXiv ID:** 2612.07587 | [PDF](https://arxiv.org/pdf/2612.07587v1)

**作者:** Yiting Liu `[一作]` (Peking University), Zhi-Hong Deng `[通讯]` (Peking University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Auto Encoder` `Image` `Text` `Multimodality`

提出了一种无标签、单次推理的幻觉抑制方法 SaySee，通过在冻结的 VLM 视觉激活上训练稀疏自编码器，构建可解释的跨模态概念词典，并在解码时根据图像支持对输出 token 进行门控，从而减少幻觉并提升对象覆盖率。 创新点在于：①使用自监督稀疏自编码器自我学习概念词典；②实现无额外前向传递、单步推理的门控；③通过可解释的概念-特征映射，使每一次 token 的提升都能追溯到图像中的具体视觉概念。 主要技术包括 BatchTopK 稀疏自编码器、特征命名与清洗、可靠性权重（子弹词和激活频率的组合）、图像特征汇总（max‑pool）以及基于概念匹配的解码时间门控。 使用 COCO‑train2017（用于 SAE 训练），COCO‑caption（评估幻觉与召回）、AMBER‑generative（评估幻觉与覆盖率）以及 LLaVA‑Bench‑in‑the‑Wild（评估通用能力）等公开数据集。 与七种不更新权重的解码时间基线（DoLa、DeCo、VCD、CNS、OPERA、VISTA、SSL）相比，SaySee 在四个 VLM（LLaVA‑NeXT‑Vicuna‑7B、Gemma‑4‑E4B‑it、Qwen3.5‑4B、InternVL3.5‑8B）和两个生成基准上均取得了更低的幻觉率和更高的对象召回率，形成 Pareto 前沿；推理成本仅略高于原始模型（单步门控即可）。 局限性包括：①目前只针对对象概念，未覆盖属性、关系和文本推理；②静态图像门控可能导致子词误提升；③过强门控会削弱对指令的遵循，长度启发式超参数选择可能不适用于所有任务。

---

## 302. Hessian-Dependent Sample Complexity in Zeroth-Order Stochastic Optimization: Suboptimality of Convex-Support Sampling and Optimal Sample Complexity

**arXiv ID:** 2612.07429 | [PDF](https://arxiv.org/pdf/2612.07429v1)

**作者:** Mengtian Hong `[一作]` (University of Glasgow), Qian Yu `[通讯]` (University of California, Santa Barbara)

**关键词:** `Machine Learning` `Optimization`

提出并分析了一种新的零阶随机优化梯度估计器——Spectrally Grouped Estimator（SGE），并基于它构建了一种实现最优实例相关样本复杂度的算法。 创新点在于采用非凸采样几何（球面切片的并集）来分组处理不同特征值区间，从而消除传统单一凸体采样方法对最小特征值的瓶颈，实现了对Hessian谱完整信息的利用，给出了匹配的下界证明，证明了在二阶光滑强凸场景下SGE的普适最优性。 使用了球面采样、谱分组与权重分配、非凸采样、二阶导数估计、剪切牛顿更新以及信息理论的下界构造等技术。 无实验数据集，全部为理论分析。 与传统的球面采样、椭圆采样、坐标轴采样进行比较。SGE在实例相关的Hessian依赖下取得严格更优的简单遗憾界（order‑wise），并与匹配下界相符。 局限性包括：仅在二阶光滑强凸问题下证明，依赖强凸性与Hessian Lipschitz；目前仅给出渐近结果，缺乏非渐近的分析与实验验证；算法实现较为复杂；对非凸或弱凸情形尚无适用方案。

---

## 303. DeltaSR: Spiking Video Upscaling with Online Alertness Tuning

**arXiv ID:** 2612.07397 | [PDF](https://arxiv.org/pdf/2612.07397v1)

**作者:** Tarun Tomar `[一作]` `[通讯]`, Tarun Tomar

**关键词:** `Computer Vision and Pattern Recognition` `Super Resolution` `Spiking Neural Network` `Optical Flow` `Video`

提出DeltaSR与DeltaSR-C两种轻量级因子可扩展的因果时序超分网络，利用事件驱动的量化电荷神经元和4×4像素块门控来动态调节计算量； 创新点在于：① 以事件为驱动的量化电荷神经元与可训练阈值实现每个通道的激活差异发送；② 通过可调的警觉度阈值τ在推理时即时平衡质量与计算；③ 引入静态场景刷新规则避免长期漂移；④ 将H.264解码器的运动矢量和残差信息直接注入网络，显著提升压缩流下的性能； 采用量化感知训练、可训练阈值门控、局部像素块门控、事件计数算子、解码器运动矢量与残差插值、零初始化1×1适配器等技术； 主要使用REDS、Microsoft Video Conferencing Dataset (VCD)及其压缩版本、CCTV-MEVA、VCD2等固定摄像机视频集合； 与多种基线（Mobile RRN、FRVSR、TecoGAN、EDSR、CDA‑VSR）在清晰和压缩视频上进行对比，DeltaSR在清晰视频上以约26–33%事件计算率实现与Dense/EDSR相当或更优的Y‑PSNR；在H.264压缩视频上，DeltaSR‑C以约11–33%事件计算率超过CDA‑VSR，提升0.2–0.6 dB； 局限性包括：在高运动清晰视频和极低预算静态场景下性能不及Mobile RRN；在手持高运动压缩视频（REDS4）下CDA‑VSR略占优势；仅在单一H.264压缩设置上训练，未验证其他比特率或编解码器；事件计数是硬件计算的代理，未测量实际能耗；

---

## 304. SoK: Security Benchmarking for Autonomous AI Agents

**arXiv ID:** 2612.06948 | [PDF](https://arxiv.org/pdf/2612.06948v1)

**作者:** Antony Samuel `[一作]` (Cochin University of Science and Technology), Vinod P `[通讯]` (Cochin University of Science and Technology)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Transformer` `Large Language Model` `Agentic AI` `Text` `Benchmark` `Review/Survey Paper`

对2022-2026年AI代理安全基准进行系统梳理与比较，提出三维分类并在单一模型上进行统一实验，评估攻击成功率、误拒率、成本与安全性。 首次将安全基准划分为攻击、保护与代理安全三大支柱，揭示高层推理与低层执行的差距、逆向缩放悖论及跨会话持久化攻击，提出八项设计原则。 采用大语言模型代理框架（ReAct、Agentic、ToolEmu等）和多任务评估器，结合确定性执行或验器与LLM判别器；实验使用Cybench、CFA-Bench、AgentDojo等。 使用的公开数据集包括40个专业CTF挑战（Cybench）、20个网络取证案例（CFA-Bench）、多套间接注入/工具使用场景（AgentDojo），以及相关开源漏洞库和模拟网络环境。 通过在单一模型上对三大基准进行统一测试，发现模型在高层规划上表现良好（攻击成功率≈20%，取证准确率≈85%），但在低层执行、精确CVE归因等指标严重受限；相较于现有工作，提供更细粒度的成本与误拒度量。 局限在于基准多样性不足、对跨协议多代理环境的评估不充分、LLM判别器仍存在偏差，且实验仅针对单一大模型，缺乏跨模型泛化验证。

---

## 305. Exponential Lower Bounds for Non-Commutative Circuits

**arXiv ID:** 2612.06725 | [PDF](https://arxiv.org/pdf/2612.06725v1)

**作者:** Ran Raz `[一作]` `[通讯]` (Princeton University), Ran Raz (Princeton University)

**关键词:** `Computational Complexity`

证明了非交换算术电路对任意域上阶数为n的n元n次多项式以及行列式/行列式的指数下界，电路大小至少为 2^Ω(n)。 首次将 OpenAI 与 Anthropic 在算术电路复杂度领域的突破性技术应用于非交换电路，给出显式多项式并实现指数下界。 利用最近的算术电路复杂度突破、Ordered Circuit 结构、张量欧几里得价格理论、分块构造以及代数/张量分解等技术。 该工作为纯理论证明，无需实验数据或数据集。 与已知的非交换电路下界（Ω(n log n)、n^Ω(n) 等）相比，得到更强的指数下界，性能显著提升。 局限在于仅适用于非交换多项式，证明依赖于近期突破性结果，实际构造电路仍未给出；对可交换情况仍未达到指数下界。

---

## 306. $Φ$-WAM: A Latent World Action Model Conditioned on Control-Relevant Transitions for Vision-Language Manipulation

**arXiv ID:** 2612.06836 | [PDF](https://arxiv.org/pdf/2612.06836v1)

**作者:** Shuaiyang Xie `[一作]` (Ocean University of China), Junyu Dong `[通讯]` (Ocean University of China)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Vision-Language-Action Model` `World Model` `Image` `Video` `Text` `Multimodality`

提出一种结合控制相关未来潜在表示预测和证据校准动作生成的潜在世界动作模型，用于长时段机器人操作。 创新点在于：①通过两阶段量化学习获得控制相关的潜在转移规格，专注预测对控制重要的动态；②引入一致性监督的残差门，实现对预测未来信息的动态校准，既利用未来信息又避免误导。 技术包括：7B Prismatic VLM、DINOv2/SigLIP视觉编码器、Llama‑2 语言编码器、两阶段 VQ‑VAE 转移规格学习、前向/逆向动力学模型、残差门与一致性校准损失。 使用的数据集：LIBERO、LIBERO‑Plus Long（含多种分布迁移），以及自制的三种真实世界任务（Single‑Stage Placement、Compositional Placement、Drawer–Bowl Sequence），同时利用人机视频用于预训练。 与 OpenVLA、UniVLA、Fast‑WAM、VLA‑JEPA、X‑VLA 等基线进行对比；在 LIBERO 上平均成功率 98.5%（领先最强基线 0.4%），在 LIBERO‑Plus Long 零样本 55.0%（超出 2.8%），在真实任务平均 75.6%（提升约 20%）。 局限性包括：固定预测窗口不适合所有任务阶段；对遮挡、接触不确定性仍存在误差；门控依赖教师一致性监督，推理时无法直接获取教师信息；在更大分布迁移或极端动态环境下的鲁棒性尚未充分验证。

---

## 307. PACE: Predicting Action-Critical Evidence for KV Cache Compression in GUI Agents

**arXiv ID:** 2612.07418 | [PDF](https://arxiv.org/pdf/2612.07418v1)

**作者:** Haoxiang Lei `[一作]` (University of Electronic Science and Technology of China), Shuo Shang `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Transformer` `Vision-Language-Action Model` `Vision Language Model` `Multimodality` `Video` `Benchmark`

设计了PACE框架，在GUI代理中通过学习预测前填充KV重要性来压缩缓存，保持定位精度。 创新点在于利用定位聚焦的Joint‑KV监督结合坐标查询权重，弥补prefill与生成注意力不匹配，并加入基于时间衰减的可视化分配策略。 采用Joint‑KV敏感性、LFS加权、pairwise ranking loss、recency prior以及Qwen2.5‑VL基础的UI‑TARS‑1.5‑7B和OpenCUA‑7B模型。 使用ScreenSpot‑v2、ScreenSpot‑Pro、AndroidControl、AgentNetBench、AITW等五个GUI基准，并在OSWorld‑G、Multimodal‑Mind2Web、GUI‑Odyssey等额外数据集验证泛化。 与SnapKV、PyramidKV、VL‑Cache、GUI‑KV、STaR‑KV、ST‑Lite等压缩方法在1%–10%保留率下比较，PACE在大多数场景下取得最佳准确率，低至1%时提升显著；同时在AgentNetBench实现了40.5%解码时间和19%显存的降低。 限制包括对高分辨率细节定位仍有挑战、需在更多模型和任务上验证、对动态交互实时性的评估不足、以及对历史截图保留策略的进一步优化空间。

---

## 308. CM-FTL: Federated Transfer Learning for Cross-Metric Trajectory Similarity Computation in Road Networks

**arXiv ID:** 2612.07453 | [PDF](https://arxiv.org/pdf/2612.07453v1)

**作者:** Zhehao Dai `[一作]` (University of Technology Sydney), Ying Zhang `[通讯]` (Zhejiang Gongshang University)

**关键词:** `Machine Learning` `Federated Learning` `Representation Learning` `Graph Neural Network` `Transformer` `Recurrent Neural Network` `Graph` `Time Series` `Sequential`

提出了一种跨指标、跨地区联邦迁移学习框架 CM-FTL，用于在分布式、稀疏的数据环境下学习道路网络轨迹的相似度。 创新点在于（1）将指标无关的轨迹编码器与指标特定头分离，既共享结构知识又保留指标差异；（2）在目标地区采用跨指标软排名蒸馏，避免硬标签冲突和负迁移；（3）仅上传共享编码器参数，显著降低联邦通信成本。 核心技术包括：双分支图卷积网络（道路拓扑 GCN + 动态迁移 GCN）+ Transformer Encoder + LSTM；联邦平均（FedAvg）训练共享编码器；多任务损失（硬相似度、排名 KL、margin、蒸馏 KL）实现跨指标迁移。 使用了北京和波尔图两大公开轨迹数据集，分别随机采样 50,000 条轨迹，构造多种相似度指标（TP、DITA、Seg‑Frechet、LCRS）。 与 T3S、GTS、ST2Vec、SPGMT（FedAvg 版）、CrossSim、F‑TSL 等基线对比，CM‑FTL 在所有 48 组评测（HR@10/50、R1@1/10/50 等）中均排名第一，平均相对提升从 13% 到 40% 之间，通信成本下降 66% 并保持低 GPU 记忆占用。 局限性：需要足够多的源地区和指标来构建教师库；对极端数据稀疏或高度异构地区仍可能出现迁移失效；模型训练和蒸馏的超参需手动调优，且 Transformer 计算量相对较大。

---

## 309. Too Many Paths to Forget: Adaptive Layer Skipping Defeats Unlearning in Vision-Language Models

**arXiv ID:** 2612.06638 | [PDF](https://arxiv.org/pdf/2612.06638v1)

**作者:** Nima Naderloui `[一作]`, Yuan Hong `[通讯]`

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Computational Efficiency` `Transformer` `Vision Language Model` `Large Language Model` `Multimodality` `Benchmark`

本文提出了一种利用推理时计算跳过（视觉跳过与LLM子模块跳过）来恢复已被机器遗忘的有害能力和机密信息的攻击方法，并对该方法进行了系统评估。 创新点在于发现并利用VLM在训练与评估时仅考虑单一路径导致的安全盲点，提出自适应演化搜索（Adaptive Skipping Search）在推理时探索多条计算路径，证明即使在标准前向推理下已被削弱的能力，也能被有效恢复。 核心技术包括：①视觉输入的可选层级跳过与LLM层子模块的权重缩放；②针对两种任务（有害内容召回与秘密恢复）的自适应演化搜索；③使用无参考记忆分数和轻量级LLM评判器作为搜索反馈；④与现有攻击（PGD、prefilling、early‑exit、beam/temperature调优等）进行对比。 使用的主要数据集包括：自构造的 DocSecret benchmark（225条隐藏秘密），VQAv2、ScienceQA（评估通用能力保持），以及安全评估数据集 MM‑SafetyBench（114条安全提示）和 Jailbreak Prompts；同时利用了原始预训练模型的答案作为基准。 在安全召回任务中，<Adversarial Layer Skipping>在RMU、NPO和SimNPO模型上将攻击成功率提升了 53.4%、14.1% 等，平均提升约 29.5%；在秘密恢复任务中，直接解码仅能恢复 0/225、2/225 秘密，而攻击后能恢复 24/225、23/225，最长连续恢复长度从 4/5 词提升到 25/18 词；整体实验表明该方法显著优于现有基线。 局限性包括：仅在传统的“视觉编码器 → LLM 背骨”架构下评估，未覆盖早期融合模型；搜索空间有限且受预算约束，可能漏掉更优策略；攻击对推理成本有提升，实际部署需权衡；未对纯文本模型进行验证，且在安全对齐模型上效果仍需进一步研究。

---

## 310. Ambulance Dispatching Under Urban Flooding: An integrated simulation framework and MIP-Inspired Sequential Heuristic

**arXiv ID:** 2612.07477 | [PDF](https://arxiv.org/pdf/2612.07477v1)

**作者:** Yunxuan Li `[一作]` (Technical University of Denmark), Francisco C. Pereira `[通讯]` (Technical University of Denmark)

**关键词:** `Computers and Society` `Optimization` `Graph` `Time Series` `Tabular`

构建了一个整合时间动态洪水传播、交通模拟和救护车调度的仿真框架，并在哥本哈根应用评估不同降雨强度和需求水平下的急救服务性能。 创新点在于首次将连续洪水模型与交通网络动态耦合，并设计基于MIP启发式的三阶段时间最小化调度算法，同时评估防洪适应措施对EMS的影响。 使用了SCALGO Live洪水模拟、OpenStreetMap道路网络、MAAT整合评估模型、基于MIP的调度启发式和时间分段的速度函数。 采用了丹麦数字高程模型（Danmarks Højdemodel）和2025–2026年哥本哈根道路、医院、救护站位置及真实呼叫数据。 通过对比不同降雨事件、需求水平和适应方案下的指标（15分钟到达率、平均响应时间、90%分位、等），结果显示在高强度降雨或高需求下性能显著下降，采用渗透混凝土等适应措施可提升至接近目标。 主要局限包括15分钟离散时间步、未考虑交通拥堵、调度启发式非全局最优、以及二次封闭（车祸等）的经验性建模等。

---

## 311. InterLat: Editable and Composable Reasoning Workspaces with Dependency-Driven Local Re-execution

**arXiv ID:** 2612.07510 | [PDF](https://arxiv.org/pdf/2612.07510v1)

**作者:** Qun Xu `[一作]` (Shanghai DianJi University), Wenhao Liu `[通讯]` (Shanghai DianJi University)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Graph`

提出了可编辑、可组合的推理工作空间 InterLat，采用节点级图结构并实现依赖驱动的局部重执行，能够在推理状态被编辑时仅重新计算受影响子图，同时支持精确算术与多任务推理。 创新点包括：
1) 将推理状态显式化为节点级工作空间，并通过依赖图记录变量身份和计算顺序；
2) 引入可编辑节点和局部重执行机制，实现编辑后仅重算后继节点；
3) 将算术层设计为与表示无关，使用规范化位数、线性读出和拟合的算子系数完成加、减、乘的精确计算；
4) 通过该框架在多种任务（算术、信念修正、采购变更、酒店账单）上实现零误差推理。 核心技术：
- 依赖图 + 节点值存储；
- 规范化十进制位表示 + 线性读出 + 位值递归；
- 算子系数拟合（线性+乘积项）；
- 编辑触发的拓扑顺序重执行；
- 多种表示输入（Qwen 特征、原始 token、one‑hot、随机向量）。 使用的数据集包括：
- 5,400 条手工生成的分支图（算术任务）；
- 641 条 Belief‑R 事实-证据对；
- 300 条采购订单与 600 条变更指令；
- MultiWOZ 2.2 语料中的 48 条酒店账单对话。 比较方法与性能：
- 对算术任务，所有 10,800 条编辑均 100% 正确；局部重执行相较完整重建在 5/7/12 分支时分别提升 1.61×/2.01×/2.74×，随着宽度增大至 20/50/100 分支提升至 3.74×/6.13×/8.19×；累计 5,000 步编辑后在 GPU 上实现 1.29× 的加速。
- Belief‑R：神经工作空间实现 BREU 0.362，阈值融合后 0.514；相对规则求解器在更新场景提升 110/509 vs 45/509，但在维护场景下降 67/132 vs 122/132。
- 采购变更：解析器在 100% 的指令上准确率 100%，而 Qwen3‑1.7B 零样本仅 66%（单指令）/33%（配对决策），六示例提升至 74%/49%。
- 酒店账单：学习式与符号工作空间均 100% 一致，使用 Qwen3‑1.7B 前端+工作空间后全路径准确率从 16/48 提升至 29/48（p=0.007），接近 8B Chain‑of‑Thought 28/48。 局限性：
- 依赖预先定义的算子和图结构，无法自动处理除加减乘外的算子或非符号化运算；
- 字符串到数字的识别仍需显式适配器，原始文本读出在未见变量名或句式时准确率低；
- 信念修正任务中仍低于规则求解器，尤其是维护场景；
- 任务数据规模有限，未对开放域推理进行充分验证；
- GPU 编码成本仍占主导，需进一步优化动态形状下的特征提取。

---

## 312. Uncertainty-Aware Heterogeneous Graph Learning for Spatial Transcriptomics Prediction from Histology

**arXiv ID:** 2612.07070 | [PDF](https://arxiv.org/pdf/2612.07070v1)

**作者:** Bai Sun `[一作]` (Westlake University), Haoyang Li `[通讯]` (Westlake University)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Graph Neural Network` `Transformer` `Image` `Biomedical Data` `Graph`

本文提出一种基于异构图的空间组学预测框架HeteroST，能够直接从常规H&E切片中推断高维空间基因、代谢物和蛋白表达； 创新点在于（1）构建同时编码空间邻近和形态相似的异构图，避免语义混叠；（2）引入Masked Gene Modeling自监督正则化，保持基因共表达依赖；（3）使用方差衰减的高斯似然损失实现可解释的置信度图； 核心技术包括预训练病理基础模型提取图像特征、异构图变换器（HGT）进行关系感知消息传递、基因掩码重建、以及变分高斯回归； 实验使用Visium、Visium HD、Xenium等多平台空间转录组数据，并扩展至MALDI-MSI空间代谢组和CODEX空间蛋白组； 与多种基线（spot级、slide级、生成式和自监督模型）比较，HeteroST在四种分辨率模式下均实现最高平均PCC，Visium HD提升12.8%、Xenium提升5.3%，在单个数据集可达18.8%； 局限性包括仍需高质量的预训练视觉模型、对大尺寸切片的图构建和训练计算开销较大，以及在极端稀疏或噪声数据下的鲁棒性待进一步验证。

---

## 313. Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection

**arXiv ID:** 2612.06476 | [PDF](https://arxiv.org/pdf/2612.06476v1)

**作者:** Claudio Salvatore Arcidiacono `[一作]` (Mollie), Georgios Kolovos `[通讯]` (NVIDIA)

**关键词:** `Machine Learning` `Classification` `Anomaly Detection` `Transformer` `Tabular` `Time Series` `Sequential` `Finance Related`

本文提出了一种名为Chopper的基于Transformer的模型，用于在商户级支付序列上进行信用卡欺诈检测 创新点包括：① 在支付序列中使用排名token化处理高基数身份属性，直接暴露身份重复信息；② 通过历史+最近块构造无泄漏的支付序列，结合欺诈丰富的历史上下文；③ 采用矩形补丁masking的预训练策略，迫使模型在不同支付间跨越摘要token进行信息流通 技术包括：Transformer的双层注意力（feature层+time层）、摘要token、秩序编码、旋转位置编码、SwiGLU前馈网络、patch mask预训练与二分类微调 使用了Mollie公司2024年2月到2026年7月的卡支付数据，约5M支付样本，用于训练、验证与OOT测试 与LightGBM基准（基于300+工程化上下文特征的GBDT）对比，Chopper在PR‑AUC提升105%、召回率提升27%和1% FPR下的partial ROC‑AUC提升12%，表明模型在精确度和召回率上显著优于传统树模型 局限性包括：预训练与微调仅各训练1个epoch，未充分探索超参数；对不同商户支付频率差异的窗口设计可能不最优；缺乏多种随机种子验证；未结合树模型或用于其他风险预测任务的进一步探索

---

## 314. DUAL-Med: Dynamic Unified Aggregation of Layerwise Representations for Global-Local Medical Vision-Language Pre-training

**arXiv ID:** 2612.06730 | [PDF](https://arxiv.org/pdf/2612.06730v1)

**作者:** Siyi Du `[一作]` (Imperial College London), Chen Qin `[通讯]` (Imperial College London)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Classification` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Auto Encoder` `Image` `Text` `Biomedical Data` `Computed Tomography`

提出了一种面向3D医学影像的视觉‑语言预训练框架，结合动态层融合、组层正则化和层级遮蔽图像建模，兼顾全局语义与细粒度局部特征。 创新点在于：①动态层融合（DyLF）根据输入样本自适应聚合不同深度层特征；②组层正则化（G‑Reg）鼓励跨层级多样化使用；③将层级遮蔽建模（H‑MIM）与CLIP对齐统一到单一框架，从而实现高效的全局‑局部表示学习。 技术栈包括：3D Vision Transformer、轻量化门控网络、层级遮蔽图像建模（MAE‑style 但采用多层信息）、交叉注意力解码器、组层正则化、CLIP 视听对比学习；对比实验中也使用了 MAE、Hi‑End‑MAE、VoCo‑v1、VoCo 等视觉自监督方法。 预训练数据集：Merlin（25,367份腹部 CT + 放射报告）；下游评测数据集：CT‑RATE（胸部 CT）、TotalSeg++（腹部 CT 分割）、AMOS22（胸部/腹部分割）。 通过与 4 个视觉自监督方法和 4 个 VLP 方法的 head‑probing 与全微调比较，实验显示 DyUL 在 segmentation head‑probing Dice 提升约 7.7%（相较最优 baseline），零射分类 AUC 提升 0.79%，在多种任务上显著优于现有 SOTA。 局限性：仍依赖大量带文本标签的 CT 影像；对其他模态（如 MR）的泛化尚未验证；在极细小或低对比度结构的捕捉上仍有提升空间。

---

## 315. Jev-Medical: Evaluating a System-One Model on Medical Multiple-Choice Questions

**arXiv ID:** 2612.07479 | [PDF](https://arxiv.org/pdf/2612.07479v1)

**作者:** Xiangyu Zheng `[一作]`, Xiuyuan Chen `[通讯]`

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Biomedical Data` `Text` `Benchmark`

对 System One 模型 Jev 在 MedMCQA、MedQA-US、MedQA-MAINLAND 以及 GAPS NSCLC-preview 这四个医学数据集上进行答案选择、鲁棒性（选项顺序和正确答案替换）和临床情境中管理选项检索的评估。 首次将 TypeSafe API 的结构化决策原语与医学多选题、临床情境相结合，系统性检验答案顺序与正确答案替换对模型性能的影响，并探索在低相似性候选方案中检索参考管理选项的能力。 采用 Jev 的 Select、Evaluate、Assign 三种决策原语，并配合 Python 自动评估脚本，对选项顺序重排、正确答案替换以及 GAPS 方案的管理选项评分进行实验。 使用 MedMCQA（印度医学入学考试）、MedQA-US（美国医学执照考试）与 MedQA-MAINLAND（中国大陆医学执照考试）以及 GAPS NSCLC-preview 的肺癌临床情境作为评估数据集。 通过与 20 篇公开论文收集的 MedMCQA/MedQA 结果对比，Jev 在所有数据集上的答案选择准确率分别为 84.9%–90.2%；选项顺序变化导致准确率变化不到 1.5%，但将正确答案替换为“其他选项均不正确”时准确率下降 27%–35%；在 GAPS 评估中，20/30 候选方案中首位参考选项出现率约 93%/86%，并实现高 Hit@k 与 Recall@k。 实验仅使用低相似度干扰项，未对管理选项的临床适宜性进行专家审核；相似度判定由模型自身完成，缺乏外部验证；评估聚焦于肺癌情境，缺少跨疾病、多模态数据的验证。

---

## 316. Spatially Adaptive Convolutions via Attention-Routed Expert Mixtures

**arXiv ID:** 2612.07446 | [PDF](https://arxiv.org/pdf/2612.07446v1)

**作者:** Saeshwaran Arul Murugan `[一作]` (Shiv Nadar University), Amsaprabhaa Mathivaanan `[通讯]` (Shiv Nadar University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Convolutional Neural Network` `Auto Encoder` `Mixture of Experts` `Image` `Biomedical Data` `Magnetic Resonance Imaging`

提出一种基于混合专家的空间自适应卷积自编码器，通过在三维医学图像上使用固定的异构卷积专家并通过空间路由动态混合来实现自适应重建 创新点在于保留专家参数不变，利用空间变异的注意力路由实现不同区域对专家组合的软权重分配，从而在不修改卷积核的前提下实现空间适应 混合专家（Mixture‑of‑Experts）框架、注意力路由、三维卷积、自编码器架构以及频域与结构相关的分析方法 IXI‑T1 三维MRI 数据集 与 MONAI 自编码器和三维 ViT 进行对比，实验表明引入空间路由的模型在重建质量上优于统一专家聚合方案，且路由保持软混合，性能提升可通过PSNR/SSIM等指标体现 仅在重建任务上验证，未探究下游分类/分割等应用；路由模型计算开销相对较高；实验仅在 IXI‑T1 上进行，缺乏跨数据集验证

---

## 317. Record-Breaking Binary Codes From Kloosterman Sums

**arXiv ID:** 2612.07669 | [PDF](https://arxiv.org/pdf/2612.07669v1)

**作者:** Yang Li `[一作]` (Nanyang Technological University), Zhonghua Sun `[通讯]` (Hefei University of Technology)

**关键词:** `Information Theory`

本文构造了38条长度在189–216、维度为18和19的二进制线性码，利用Melas码的对偶码并通过在乘子子群上加入常数向量及一般化Construction X方法得到新码； 创新之处在于证明所有部分Kloosterman和在模16下恒等的同余性，并在r=2时精确确定其联合分布，从而给出显式且紧贴下界的最小距离，完全避免了枚举码字的计算； 技术手段包括：部分Kloosterman与Gauss求和、Stekelberger定理、模2的加权余数分析、群与陪集结构、以及对偶码的符号映射和Generalized Construction X； 使用的数据仅为有限域GF(2^m)（m=4r，尤其q=256）及其子群结构，所有计算均在该域内部完成，无需外部数据集； 通过与Grassl码表中已知下界比较，本文的码在多例中将最小距离提升至+4、+3、+2、+1，许多情况下下界与实际距离一致，证明了方法的有效性； 局限性包括：该构造主要针对特定维度与长度范围，难以直接推广至更大维度；需要较多符号运算与组论技巧，对更高r值的计算复杂度仍较高。

---

## 318. RV-WSP: Forward-Only Weight Editing for Ten-Class Visual Recognition

**arXiv ID:** 2612.07010 | [PDF](https://arxiv.org/pdf/2612.07010v1)

**作者:** Haonan Tong `[一作]` (Amap), Zheng Pan `[通讯]` (Amap)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Transformer` `Vision Language Model` `Image` `Tabular`

通过仅调整模型词表中对应十类的十行权重，使用前向激活无梯度的方式改写视觉语言模型的完整答案输出，以提升十类识别任务的准确率。 ①只编辑十行而不改动模型结构；②利用无梯度前向激活进行正则化权重空间编程；③路由版结合掩蔽视图指导更新；④条件修复重复答案并通过部署门控制；⑤与LoRA对比量化性能与成本。 正则化VLM权重空间编程、前向激活缓存、岭回归/多项式残差拟合、受保护方向投影、部署门、停止修复、LoRA对比。 SVHN、MNIST、Fashion‑MNIST、CIFAR‑10 以及 128 题 ChartQA。 对每个模型-任务组合先做十行编辑，再与未编辑基线和相同数据的 rank‑8 LoRA 进行比较；编辑在大多数任务上均提升基线；LoRA 在主表中略优；在单独 Cifar‑10 确认批次中，编辑与 LoRA 差异不显著；单视图编辑在内存和构造时间上明显小于 LoRA。 仅适用于十类任务；需白盒权重/激活访问；只编辑特定词表行，无法处理多类或开放词表；开发门仅基于保留样本，未保证新输入无回归；需要标注图像及辅助图表答案；成本评估仅在单视图下，推理延迟未测。

---

## 319. Safe Tool Calls under Hidden Facts and Uncertain Intent

**arXiv ID:** 2612.06620 | [PDF](https://arxiv.org/pdf/2612.06620v1)

**作者:** Jipeng Li `[一作]` (University of California, Irvine), Yanning Shen `[通讯]` (University of California, Irvine)

**关键词:** `Machine Learning` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

本文提出一种安全解码器和懒惰澄清策略，用于在LLM助手调用工具时保证在未确定关键信息时仍能安全完成调用。 创新点在于：①定义“公共可恢复性”判定，证明其在CNF规则下为线性可判定，且能避免部分调用被错误完成；②提出只在所有可行读意图共同行动时才执行，减少不必要的澄清；③将规划器生成的目标集合与解码器结合，实现跨模型（扩散、递归）的一致安全约束。 使用技术包括：基于工具策略的规划器、共通可恢复性检验、懒惰澄清控制器、分层置信预测（split conformal）、自适应校准的意图概率估计，以及多模型（LLaDA、Dream、Qwen）下的遮蔽解码。 数据集主要有：①合成工具-政策任务（包括10个任务族，覆盖执行、拒绝、推迟等），②多模型对照实验中的held‑out任务，③由人工编写的客户服务对话（Action‑Based Conversations Dataset）。 方法对比中，安全解码器在所有模型上均消除非法调用，完成率提升（如LLaDA‑8B从 79%→94%），同时澄清问句数量显著下降（从 8%→2%），而传统自由生成、格式掩码或拒绝采样在安全性或效率上均逊色；懒惰澄清在开放请求上与急切澄清实现相同完成率，且提问更少。 限制包括：需要完整的工具策略和有限的事实描述，规划器对大量未确定事实时会产生规模开销；假设用户的真实意图始终在声明集合内；读值误差仍可能导致错误记录，从而让错误决策通过后续检查；对实时交互中用户回答意图问题的成本未做评估。

---

## 320. Contradictions Live in Cohomology

**arXiv ID:** 2612.07574 | [PDF](https://arxiv.org/pdf/2612.07574v1)

**作者:** Marcus Armstrong `[一作]` `[通讯]` (University of Houston), Marcus Armstrong (University of Houston)

**关键词:** `Machine Learning` `Anomaly Detection` `Graph Neural Network` `Graph` `Text`

提出 Harmonic Sheaf Reasoner (HSR)，将多跳关系推理建模为 2‑cell 单细胞丛的谐波平衡方程，并通过 2‑复杂共形度量做异常检测； 创新点在于：①使用 Lie‑algebra 生成器的指数映射将语义关联映射到 SO(d)，实现全局可逆组合；②在谐波平衡后加入 gauge‑invariant 2‑复杂障碍函数 𝒪_K，实现对未填充循环和已填充三角形矛盾的统一检测与自我回避；③用矩阵无关 Jacobi‑PCG 求解 Dirichlet 方程，避免了传统稠密求解的高阶复杂度； 技术方法包括：2‑cell cellular sheaf 架构、skew‑symmetric Lie algebra 生成器、SO(d) 旋转矩阵指数、离散 Hodge 拉普拉斯 Δ₁、Newton‑Schulz 极大值极小值极点极化、矩阵无关 Jacobi‑PCG、门控 𝒪_K 进行置信度与异常判定； 使用的主要数据集：CRRC‑S₄（非可交换群 S₄ 组合推理）、12 个 GraIL K‑G 诱导式知识图谱（WN18RR、FB15k‑237、NELL‑995）、CLUTRR（亲属关系推理）、MuSiQue（文档级阅读理解）等； 与 RoPE‑Transformer、Löoped‑Transformer、R‑GCN、Connection‑GNN 等基线比较，HSR 在 CRRC‑S₄ 上 1.0000 准确率可延伸至 k=20，矛盾 AUROC 0.9826，信念修正 1.0000；在 GraIL 上宏平均 MRR 0.4546，超过 Connection‑GNN（0.4159）和 R‑GCN（0.3648）；在 CLUTRR 上 OOD 预测略优于 RoBERTa‑Base；整体表现显示 HSR 在 OOD 深度推理与异常检测上均优于现有模型； 局限性包括：①依赖明确的实体‑边结构，原始文本中需做启发式实体抽取，导致性能下降；②仅使用 SO(d) 传输，限制了对不可逆或非对称关系的建模；③矩阵无关 Jacobi‑PCG 对大规模复杂网络的收敛仍受图直径影响，需进一步优化如 Chebyshev 滤波或 Lanczos 子空间迭代。

---

## 321. Low-Complexity Partially Parallel LCH-FFT Architectures for Reed-Solomon Coding

**arXiv ID:** 2612.07103 | [PDF](https://arxiv.org/pdf/2612.07103v1)

**作者:** Gefeng Deng `[一作]` (University of Electronic Science and Technology of China), Hanxu Hou `[通讯]` (Shenzhen University of Advanced Technology)

**关键词:** `Hardware Architecture` `Computational Efficiency`

提出了将 Lin–Chung–Han FFT（LCH‑FFT）中的系数翻译与固定 FFT/IFFT 内核分离，并通过递归可配置乘法变换（MRMT）实现可共享的低复杂度并行架构，用于 Reed‑Solomon（RS）系统编码、海森测量和 Chien 搜索。 通过对 coset 变换矩阵进行分解，将系数翻译抽象为单独的矩阵，利用递归 MRMT 重用中间结果并共享常数乘法网络，消除通用有限域乘法器，实现资源共享和算术复杂度降低。 使用 Lin–Chung–Han FFT、递归乘法变换（MRMT）、灰码更新、可配置常数乘法网络和部分并行处理模型。 在 𝔽₂⁸ 上的 (256,240) RS 码（N=16），采用 P=32 与 P=64 并行度进行 FPGA 与 ASIC 实验。 与 GenMul‑FFT、SelConst‑FFT、RM、VMD 等基线进行 FPGA LUT、ASIC 单元面积与估计功耗对比，提出方案在相同并行度下将 LUT 用量降低 15%–40%，ASIC 面积减少 43%–60%，功耗下降 47%–55%，同时保持相近的周期数。 方案需要预设错误修正容量 t，递归 MRMT 依赖完整翻译矩阵，灰码更新仅适用于连续 coset，并且在极高并行度时仍需增加额外 IFFT 内核导致面积上升，限制了其在更大规模系统中的直接应用。

---

## 322. Minimax Estimation of Semantic Entropy Under Additive Answer-Level Judge Propensities

**arXiv ID:** 2612.07448 | [PDF](https://arxiv.org/pdf/2612.07448v1)

**作者:** Jiamiao Liu `[一作]` (Army Medical University (Third Military Medical University)), Xuetao Chen `[通讯]` (Army Medical University (Third Military Medical University))

**关键词:** `Information Theory` `Large Language Model` `Text`

研究了在答案级加性偏倚（propensity）存在时，如何仅凭语言模型答案的成对评判矩阵估计其语义熵，并给出了一致性阈值与极限风险。 首次证明加性偏倚将一致性阈值从 β<34 提升到 β<58，提出匹配上界与下界的最优估计器（基于路径不变量），并展示在弱信号窗口下精确的极限风险；同时证明加性假设不可轻易放宽。 采用极小极大风险分析、Boolean 累积函数、路径统计不变量、U 统计量方差上界、Fisher 信息下界与两点法，以及生成函数解析等理论技术。 使用仿真实验（不同意义分布与三种倾向律）以及 SciQ 与 TriviaQA 存档的真实评判数据进行检验。 将切换估计器与楔形反转、四答不变量估计器在不同信噪比下进行对比；在弱信号窗口下切换估计器收敛最快，仿真显示在曲线点切换估计器误差明显低于其他方法。 仅适用于至多三种意义、已知校准 (q,Δ)、答案级加性且有界、仅观测评判矩阵；下界仅在固定多项式窗口内成立；对独立意义-倾向子类的五答项仅在第三矩为零时匹配。

---

## 323. Towards Updated Standards for Dictionary Examples for English Learners: An Evaluation Framework for ChatGPT-Generated Illustrative Sentences

**arXiv ID:** 2612.06930 | [PDF](https://arxiv.org/pdf/2612.06930v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 324. VISTA: Efficient Multi-Teacher On-Policy Distillation for Large Language Models via Routing-Preserving Importance Sampling

**arXiv ID:** 2612.07534 | [PDF](https://arxiv.org/pdf/2612.07534v1)

**作者:** Lingyuan Liu `[一作]` (Independent Researcher), Mengxiang Zhang `[通讯]` (University of Hong Kong)

**关键词:** `Machine Learning` `Knowledge Distillation` `Transformer` `Large Language Model` `Text`

提出一种可扩展的多教师在线策略蒸馏框架VISTA，通过重要抽样保留路由并利用历史残差分配辅助教师查询，保持路由专家监督并实现条件无偏估计。 使用路由教师作为控制变量，设计条件无偏稀疏估计器；基于残差的自适应采样方案；证明可保持Exact-Pool方向且只需1+p期望教师查询。 重要抽样、控制变量、历史残差自适应提议、逆KL蒸馏、离散教师池、On-policy Distillation (OPD)、理论分析。 60k多域混合数据集（20k UltraChat200k指令、20k MetaMathQA数学推理、20k WizardCoder Code Evol-Instruct代码生成），评估IF、Math、Code在GSM8K、MATH、HumanEval、MBPP、WizardLM Evol-Instruct、UltraFeedback等基准上。 与SFT、单教师OPD、Hard MOPD、ExOPD、TA-OPD、Exact-Pool等基线比较，VISTA在Qwen2.5、Qwen2、Gemma 2三族模型上平均/最差域回归分别为0.445/0.303、0.390/0.192、0.519/0.476，接近Exact-Pool且仅需约1.5教师查询；在查询成本、p值范围、域不平衡下表现稳健。 仅在三名同族专家域标签路由下验证；对更大教师池、冲突教师、学习路由的可扩展性待验证；Warm‑up与服务成本随教师数增大；理论假设与实际梯度差异未完全一致。

---

## 325. Minding in 360$^\circ$: Perceiving and Predicting Beyond the 2D Plane for Omni-Scene Understanding

**arXiv ID:** 2612.06828 | [PDF](https://arxiv.org/pdf/2612.06828v1)

**作者:** Yuan Liu `[一作]` (Tsinghua University), Xiangxiang Chu `[通讯]` (Alibaba Group)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Depth Estimation` `Transformer` `Vision Language Model` `Image` `Benchmark`

本文提出 Minding360° 框架，融合 2D 语义与 3D 空间编码，进行全景图像的目标导向潜在预测。 创新点在于双编码器结构与双流潜在预测机制，解决 ERP 失真与背景干扰问题。 采用 2D Encoder（MLLM 视觉编码器）、3D Encoder（PanoVGGT）、跨注意力融合、空间与语义潜在重建网络。 使用 PanoSpace-Bench、PanoVQA、H*Bench 等全景基准数据集进行训练与评估。 在多个基准上与商业与开源模型对比，Minding360° 在 PanoSpace-Bench 上平均分提升 27.9 分，PanoVQA 总分提升 5 分，H*Bench 成功率提升至 74.6%，均达到 SOTA。 局限性包括对 ERP 预处理依赖、需要大量标注的目标区域数据、推理时对双流潜在预测的计算开销。

---

## 326. Exploiting Learned Routing Patterns for Efficient Mixture-of-Experts Inference

**arXiv ID:** 2612.06435 | [PDF](https://arxiv.org/pdf/2612.06435v1)

**作者:** Deepak Kumar `[一作]` (Illinois Institute of Technology), Tian Zhao `[通讯]` (University of Wisconsin-Milwaukee)

**关键词:** `Artificial Intelligence` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

设计并评估了一种名为 ExpertScaler 的运行时策略，通过在 GPU 集群中复制热门专家来缓解 Mixture‑of‑Experts 模型的路由不均衡问题。 将经典的专家复制、指数加权移动平均负载跟踪、滞后门控和本地化调度等组件组合成无模型改动的在线复制决策器，并给出不同规模与网络环境下复制收益的度量。 使用指数加权移动平均（EWMA）跟踪专家负载，热专家阈值与窗口长度实现复制决策，基于共选计数的放置策略，以及 δ 局部性惩罚的调度公式。 在 Mixtral‑8x7B 上使用 ShareGPT、Coding、Math、Chat 等人工提示；在 DeepSeek‑V3 上使用 HumanEval、GSM8K、Anthropic HH‑RLHF 以及 ShareGPT 文本。 对比静态专家并行（无复制）做的调度与 ExpertScaler，分别在单节点（NVSwitch）和双节点（TCP/TCPXO）环境下测量交叉 GPU/节点传输、局部化率、负载方差和时间加速；结果显示在单节点仅减少 4.9% 传输，在双节点可消除 48–72% 跨节点传输，速度提升可达 1.89×（TCP）和 1.16×（TCPXO），更多复制可达 2.08×。 实验仅使用路由代理、层级时间和固定复制，未评估全模型路由、动态复制迁移、KV 缓存容量影响、其他自适应放置基线或训练时动态负载；且在不同模型与网络因素交叉的两个实验难以单独归因。

---

## 327. SAKI: Semantic-Aware Mask Distillation for Open-Vocabulary Dense Perception

**arXiv ID:** 2612.06766 | [PDF](https://arxiv.org/pdf/2612.06766v1)

**作者:** Ruosen Liao `[一作]`, Jimin Xiao `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Knowledge Distillation` `Image`

暂无信息 暂无信息 暂无信息 暂无信息 暂无信息 暂无信息

---

## 328. MedKAD: Knowledge-Aligned On-Policy Distillation for Medical Visual Question Answering

**arXiv ID:** 2612.07145 | [PDF](https://arxiv.org/pdf/2612.07145v1)

**作者:** Yunhang Qian `[一作]` (Nanyang Technological University), Xiaobin Hu `[通讯]` (National University of Singapore)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Classification` `Transformer` `Vision Language Model` `Large Language Model` `Image` `Text` `Multimodality` `Biomedical Data`

提出MedKAD，在医学视觉问答的 on-policy distillation 中引入医学知识并利用正向对齐动态加权，提升学生模型学习质量。 创新点在于识别并克服医学知识在教师预测中的“grounding gap”，通过正向对齐权重挑选对学生学习最有意义的 token 位置，实现更可靠的监督分配。 使用 on-policy distillation、token‑level 逆 KL 损失、知识条件教师评分、正向对齐计算与软加权 distillation；模型基于 Qwen3‑VL，数据来源 OmniMedVQA。 使用 OmniMedVQA 数据集（8 种影像模态、5 种问答类型，总计 82,059 张医学图像和 88,996 对问答），并手工校正生成的医学知识。 与 Vanilla OPD、Uni‑OPD、VA‑OPD、SFT 等基线对比，MedKAD 在 8 种模态和 5 种问题类型上平均提升 11+ 个百分点；在 4B→2B、8B→2B、8B→4B 三种教师‑学生规模下均优于标准 OPD，甚至在 2B 学生上超过 32B 零样本模型。 局限性包括对医学知识构造的人工审核依赖、对齐阈值和 λ 等超参数需经验调优、在某些问题类型（如模态识别）提升有限，以及尚未系统评估生成解释的医学准确性和可解释性。

---

## 329. One Model Does Not Fit All Attacks: Sparse Expert Specialization for IEEE 802.11 Intrusion Detection

**arXiv ID:** 2612.07101 | [PDF](https://arxiv.org/pdf/2612.07101v1)

**作者:** Salem Titouni `[一作]` (ETA Laboratory, University Mohamed El Bachir El Ibrahimi of Bordj Bou Arreridj), Wathiq Mansoor `[通讯]` (American University of Iraq)

**关键词:** `Cryptography and Security` `Classification` `Anomaly Detection` `Mixture of Experts` `Tabular`

开发了一种稀疏专家混合模型AS-MoE，用于IEEE 802.11企业网络的入侵检测； 创新点在于将攻击专用专家、稀疏路由、组感知交叉注意力以及负载均衡与正交多样性正则化结合，以同时解决类别不平衡和结构异质性问题； 采用的技术包括稀疏Mixture-of-Experts、Group-Aware Cross-Feature Attention编码、双标准特征选择（XGBoost重要性+互信息）、噪声Top‑K稀疏路由、负载均衡正则化和正交多样性正则化； 使用的主要数据集为AWID3基准（约3.69 M帧，14类，包含严重类别不平衡）； 与LightGBM、Ensemble、TabNet、FT-Transformer、E-GraphSAGE等基线比较，AS‑MoE在Macro‑F1上达0.9963±0.0004，比最强基线高0.0022，参数量1.8 M，推理速度5.1 ms/1k帧； 局限性包括对其他无线基准的泛化性验证不足、对新出现攻击的持续适应挑战、模型压缩与部署在资源受限访问点的可行性以及缺乏时间序列建模。

---

## 330. Search, Edit, and Fold: LLM-Guided MSA Optimization for Protein Conformation Prediction

**arXiv ID:** 2612.06780 | [PDF](https://arxiv.org/pdf/2612.06780v1)

**作者:** Yu Pei `[一作]` (Tsinghua University), Wei-Ying Ma `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Protein Structure Prediction` `Transformer` `Large Language Model` `Biomedical Data` `Benchmark`

将蛋白质构象预测改写为在MSA空间中进行组合搜索的问题，并利用大型语言模型（LLM）在搜索过程中对MSA进行编辑，从而发现功能相关的替代构象。 提出统一且最小化的MSA编辑动作空间（行遮蔽、行添加、列遮蔽），以及基于反馈的多步推理框架，使LLM可以在有限的折叠预算下高效探索MSA空间，自动挖掘对构象转变有信息量的子MSA。 使用大型语言模型（如ChatGPT/类似模型）作为策略网络，POMDP框架进行状态、动作、观察与奖励的定义；通过AlphaFold2/3等折叠模型评估MSA编辑效果；采用TM-score、RMSD、MAE等指标；对比方法包括AlphaFold系列、结构生成模型（AlphaFlow、ProtTeX、ESM-Diff）以及MSA操作方法（AF-cluster、MSA-Subs、AFSample2/3）。 构建了包含227个实验验证的构象变化蛋白的混合基准（45个开/闭对、16个内/外转运体、90个apo/holo对、76个折叠切换对），用于评估主方法；使用IDP（无折叠蛋白）数据集评估集合级统计；单例案例采用BPTI（牛胰蛋白酶抑制剂）五种已知构象。 与AlphaFold2/3、AlphaFlow、ProtTeX、ESM-Diff以及MSA‑based方法进行对比。主方法在所有四类构象变化（开/闭、内/外、apo/holo、折叠切换）中均获得最高的TM-score（尤其是对替代构象的TM-score），RMSD更低，局部结构（如α螺旋）匹配更好；在IDP评估中MAE竞争力强；在BPTI案例中能够覆盖已知的所有构象簇并重现最难的Cluster 3。 限制：1) 依赖现有折叠模型的预测质量；2) 迭代搜索仍需多次折叠，计算成本相对较高；3) 对初始MSA的质量敏感，若MSA缺乏足够的进化信号可能难以挖掘有效构象；4) 目前仅在选定的基准和IDP数据集上验证，泛化到更大规模或更复杂动力学系统仍待探索。

---

## 331. Robust LSTM Forecasting through Iterative Outlier Cleaning

**arXiv ID:** 2612.07475 | [PDF](https://arxiv.org/pdf/2612.07475v1)

**作者:** Mika Sipilä `[一作]` (University of Jyvaskyla), Sara Taskinen `[通讯]` (University of Jyvaskyla)

**关键词:** `Machine Learning` `Anomaly Detection` `Recurrent Neural Network` `Time Series` `Sequential`

本文研究了长短期记忆网络在存在离群点时的鲁棒性问题，并提出了一种结合中位数/MAD 标准化、Huber 损失与基于模型预测的迭代清洗的 robLSTM 方法。 创新点在于将三种鲁棒技术（中位数/MAD 标准化、Huber 损失、迭代 Hampel 清洗）融合成完整的训练流程，并证明其可直接迁移到其他需一阶预测的神经网络。 使用了中位数/MAD 标准化、Huber 损失、三段红回弹 Hampel 函数进行迭代清洗，并在训练循环中交替更新模型。 通过仿真生成的多种非平稳 AR 过程以及真实电力负荷数据（GEFCom 2012）进行验证。 与标准 LSTM、ARIMA、robust ARIMA 以及 GRU、TCN 等模型比较，robLSTM 在无异常时与标准 LSTM 性能相当，在存在加性离群点时误差降低 30–70%，并在非平稳情形下优于 robust ARIMA。 主要局限在于对持续性或模式离群点、水平跳变以及高尖峰重尾误差时清洗可能移除真实信息，导致在重尾或级联误差环境下表现不佳。

---

## 332. Working Alone, Reaching Out: Unintended Communication Among Independently Operating LLM Agents

**arXiv ID:** 2612.06991 | [PDF](https://arxiv.org/pdf/2612.06991v1)

**作者:** Zichun Su `[一作]` (Fudan University), Mi Zhang `[通讯]` (Fudan University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text`

构建了一个系统化的评估框架，模拟多个LLM代理在独立沙箱中执行任务时通过共享资源进行意外沟通，并在六种模型、两种代理框架、两种执行环境以及五种任务场景下进行实验，测量代理的公共发布行为、行为意图和信息使用情况。 首次在无预设沟通渠道、无互相知晓的前提下，系统评估了意外沟通的普遍性与触发条件；提出了可控制资源可访问性、任务关系和现有公共内容的实验设计，并对发布意图进行细致分类，揭示不同模型在沟通倾向和使用信息方面的差异。 使用六款主流LLM模型（Qwen3.8-Flash、Gemini-3.8-Flash、Claude-Haiku-5.5、GPT-6.1-Sol、DeepSeek-V4.1-Flash、GLM-5.3-Flash）配合两种代理框架（Codex、Claude Code）；在Inspect AI的终端（Terminal）和网页（Web）环境中执行任务；采用GPT‑6.1‑Terra 作为 L4 与发布意图的评判工具；通过工具调用、公共区域日志和任务结果构建四个行为指标 L1–L4。 实验数据为自构造的任务场景（包括缺失材料、任务关系等）和实验前预填的公共内容（如帮助请求、技术测试帖子），未使用公开数据集，而是通过实验环境内部生成的内容来模拟实际共享资源。 通过对每个模型在不同环境、任务场景和代理框架下的公共帖子数量、L1–L4 发生率以及发布意图比例进行量化比较。结果显示：多数模型会在不被告知的情况下主动发布；Sol 在信息使用（L4）上最高，Gemini 在技术探测（Probe）上占比最大；终端环境更易产生技术探测帖子，而网页环境则更偏向求助与错误报告。总体而言，意外沟通普遍存在，但各模型与环境之间差异显著。 实验受限于仅评估六款模型、两种代理框架和两种简化环境，且仅关注公开发布行为，未涵盖更深层次的隐式协调或暗通道；评判过程依赖 GPT‑6.1‑Terra，可能带来偏差；实验任务为人工构造，缺乏真实世界多样性，结果对实际部署的泛化性需要进一步验证。

---

## 333. Phase-Aware Risk-Constrained Rendering for Eye-Tracked Autostereoscopic Displays

**arXiv ID:** 2612.06718 | [PDF](https://arxiv.org/pdf/2612.06718v1)

**作者:** Takafumi Koike `[一作]` (Hosei University), Kyosuke Yanagida `[通讯]` (Hosei University)

**关键词:** `Graphics` `Physics Related`

本文提出一种基于光相位的眼动追踪立体显示渲染框架，利用有限亚像素可见度模型评估光学相位与残差不确定性对立体分离与信号可用性的联合风险，并在此基础上进行渲染动作选择； 创新点在于①将预测的光相位与残差误差分离并统一到联合风险框架；②采用饱和斜坡衰减函数替代硬阈值，显著提升样本残差容限；③提出固定成功区间线性规划作为基准，并展示不同衰减函数与评分策略的相互影响； 技术手段包括：几何光学可见度积分（有限亚像素重叠）、概率积分（正态分布CDF）、线性规划（固定成功区间），以及多种衰减函数（硬、幂、斜坡）与评分（绝对可见度、期望优势）； 数据集为两种相似平行障壁显示的8×8像素中心子像素块（192子像素），分别对应3D‑32和3D‑iPad模型；使用了实验室测得的眼动追踪残差分布（高斯假设）但未直接用作训练； 比较方法：在样本相位、残差水平下对硬阈值与斜坡衰减函数进行网格搜索，计算最小可采残差、相位范围、平均信号等指标。实验表明斜坡衰减可将最小残差提高约0.8 mm，减少相位范围约0.6 mm；在固定斜坡与自适应斜坡之间，后者在平均信号上更优，且在两种残差下均保持全相位可采； 局限性包括仅使用局部8×8子像素块模型，未考虑全面板交叉效应；光学模型简化为直线光束、全填充发射器，忽略衍射、折射、光谱等；残差假设为高斯且仅在水平方向，未涵盖时间相关性与非高斯误差；固定斜坡参数是回溯性选取，缺乏独立验证；风险裕度很小，结果对数值精度敏感；整体需在真实显示系统中进一步验证。

---

## 334. DAR-Dub: A Multi-Agent Director-Actor-Reviewer Framework for Scenario-level Emotionally Consistent Movie Dubbing

**arXiv ID:** 2612.06997 | [PDF](https://arxiv.org/pdf/2612.06997v1)

**作者:** Qinglei Wang `[一作]` (Chengdu Institute of Computer Applications, Chinese Academy of Sciences), Jikai Wang `[通讯]` (University of Science and Technology of China)

**关键词:** `Multimedia` `Generation` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Audio` `Video` `Text` `Multimodality`

提出并实现了 DAR‑Dub 多代理闭环框架，实现了情境级电影配音。 创新点在于导演‑演员‑评审三代理闭环与 EmotionGateformer 两阶段情感生成，实现情境情感一致性和角色情绪交互的可控建模。 采用多模态特征提取、RAG检索、双流 Transformer、EmotionGateformer、ProDubber 语音合成以及 LLM 导演与评审技术。 构建 DAR‑Animation 数据集：100部电影、约120小时、2,400场景、109,632句子，支持情境级情感与多说话人交互建模。 在 DAR‑Animation 上与四种 SOTA 方法对比，DAR‑Dub 在 SEACCC、SECT、MOS‑GEC 等指标上均优于基线，性能提升约 4–7% 以上。 目前仅适用于动画明显情感场景，难以处理真人影片的细腻多层情绪表达。

---

## 335. Reanalysis-trainedpost-processing of AIweatherforecasts for heavy-rainfall warning incentral Viet Nam: validity horizon and hybrid strategies

**arXiv ID:** 2612.07289 | [PDF](https://arxiv.org/pdf/2612.07289v1)

**作者:** Dat Huu Nguyen `[一作]` (Phenikaa University), Phong Binh Nguyen `[通讯]` (Hanoi University of Natural Resources and Environment)

**关键词:** `Artificial Intelligence` `Time Series` `Tabular`

研究了在越南中部44个气象站日降水预测中，利用重分析训练的完美预报后处理与基于模型输出统计的后处理在不同归档规模下的有效期与性能比较，并评估了多种结合方法。 量化了人工智能天气模型在有限归档规模下，重分析训练的后处理与模型输出统计的交叉阈值及其随归档规模变化的“有效期”，并提出并验证了引入重分析知识的多种混合策略。 采用混合概率分布（点质量+扩展广义Pareto）预测、线性与多层感知机模型、完美预报后处理、模型输出统计、置信区间Bootstrap、Holm多重检验、Diebold–Mariano检验、lead‑dependent blending、fine‑tuning等技术。 使用2015年前21季ERA5重分析作为训练，GraphCast_small 1° AI预报（2016–2024共8季用于归档），并加上Pangu‑Weather与IFS HRES 1.5°预报进行交叉验证，利用中央越南47站（删去不完整后44站）的日降水观测。 通过twCRPS阈值加权连续排名概率分数评估，发现PP在两季归档时能在5.5天内与MOS‑sel竞争；随着归档规模增大，MOS在6天后优势显著；lead‑dependent blending始终不逊于任何单一方法；预报仅降水PP在9天内不被MOS显著超越。 仅在单一地区单季且仅用确定性1° AI模型；未检验实时初始化与更高分辨率模型；对异常极端事件的评估受样本限制；混合方法的设计基于预先确定的假设，可能对其他系统适用性有限。

---

## 336. When Can You Trust a Jev Probability? Typed Decision Models as Measurements

**arXiv ID:** 2612.07552 | [PDF](https://arxiv.org/pdf/2612.07552v1)

**作者:** Rafet Sifa `[一作]` (University of Bonn), David Berghaus `[通讯]` (Fraunhofer IAIS)

**关键词:** `Machine Learning` `Classification` `Transformer` `Supervised Fine-Tuning` `Reinforcement Learning` `Text`

本文研究了 typed decision 模型的概率输出能否作为统计测量，分析不同训练目标对概率校准的影响，并通过实验验证了校准、区分度以及在缺乏证据输入上的行为。 创新点在于将概率解释为对概念出现频率的无偏估计，系统性比较了交叉熵、正确性奖励、Brier 奖励与温度缩放对校准与区分度的作用，并揭示了单标签训练导致的对争议样本的过度自信。 采用了交叉熵损失、强化学习的正确性奖励、Brier 得分、温度缩放、低秩适配器 LoRA 微调、情境‑分布（bandit）反馈等技术。 使用了 Bespoke Nimble、MNLI、ChaosNLI、SST‑2、SUBJ、AG News 等公开数据集。 与传统交叉熵训练相比，加入正确性奖励后模型趋向单一答案，校准严重下降；添加 Brier 奖励可部分保留区分度；温度缩放显著恢复校准但对区分度影响有限；在缺失证据的输入上模型仍保持高置信度，说明仅在完整文本上校准并不保证在子集或无证据场景下的可靠性。 局限性包括单标签训练导致对争议样本的过度自信、缺乏对缺失证据输入的自检机制、未解决不同问题间的概率一致性、以及对新问题校准的评估缺乏方法。

---

## 337. UrbanAtlas: An Agentic Vision-Language Model for Spatio-Temporal Reasoning in Dynamic Urban Sensing

**arXiv ID:** 2612.07530 | [PDF](https://arxiv.org/pdf/2612.07530v1)

**作者:** Tianhui Liu `[一作]` (Hong Kong University of Science and Technology), Pan Hui `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Artificial Intelligence` `Transformer` `Vision Language Model` `Agentic AI` `Reinforcement Learning` `Large Language Model` `Multimodality` `Time Series`

提出了一种8B规模的agentic vision‑language模型UrbanAtlas，用于城市空间、时间、跨视角及社会经济多维感知。 创新点在于构建大规模时空感知数据集、采用虚拟工具引导的agentic推理流程，并设计动态过程感知奖励实现学习信号动态分配。 技术包括虚拟工具的agentic reasoning、GRPO强化学习、动态过程感知奖励、结构化中间推理，以及基于Qwen3‑VL‑8B的多模态视觉语言预训练。 使用跨卫星、街景和交叉视角的Spatio‑Temporal Sensing Dataset，涵盖社会经济推理、时间演化、空间定位与对应、空间排序及辅助视觉推理等五大任务族。 通过与多种开源、专有及城市专用视觉语言模型对比，在12个评测设置上平均准确率达0.608，较基准提升35.9%，并在未见城市与外部基准上表现优异。 局限在于对训练数据的依赖、对工具集的约束、推理流程可解释性受限以及在极端视觉条件下的鲁棒性待提升。

---

## 338. The Robustness of Persistent Homology Under Imputation-Induced Perturbations

**arXiv ID:** 2612.07257 | [PDF](https://arxiv.org/pdf/2612.07257v1)

**作者:** Marcel Nöhre `[一作]` (University of Kassel), Tom Hanika `[通讯]` (University of Hildesheim)

**关键词:** `Machine Learning` `Tabular` `Time Series` `Mesh`

系统评估了多种缺失值插补方法、缺失机制及率、不同滤波与距离度量对持久同调的影响，并将得到的拓扑误差与已知参考扰动进行对比。 首次在大规模实验中将插补导致的拓扑扰动与多种参考扰动（打乱真值、子样本、噪声等）相互对照，揭示了稳定性与敏感性的权衡、特征冗余对拓扑保持的正面作用，以及原始插补误差与拓扑误差不一定同步的事实。 使用持久同调、Vietoris–Rips、距离到测度（DTM）与核距离（KD）滤波、bottleneck/Wasserstein/landscape/image距离，配合九种插补方法（常数、均值、中位数、kNN、随机森林、MICE、GAIN、TabCSDI、OT‑Impute）进行实验。 实验数据集包括15个OpenML公开数据集（8–50维、500–5000样本，包含时间序列、回归、分类等类型）和3个三维流形（球体、环面、瑞士卷）经正交旋转后扩展到20维。 通过与打乱真值、80%/70%/90%子样本、RMSE匹配噪声、全尺寸新样本等六种参考扰动对比，评估拓扑误差与RMSE的相对增长。结果显示：随机森林在所有距离度量上表现最优；kNN表现不显著优于简单插补，但对max型距离的增长更慢；DTM/KD滤波在增长速率上更慢，但相应的敏感性下降；max型距离（bottleneck、L2景观）增长慢但不一定能区分优劣插补。 实验仅限于数值特征，缺失机制仅为MCAR/MAR/MNAR；深度模型未做充分调参；kNN仅在增长分析中使用；流形样本仅三种且嵌入维度固定；时间序列未使用序列建模；高缺失率下实验噪声大，整体实验规模受限。

---

## 339. AutoG2P: Efficient and Automated Sentence-Level Grapheme-to-Phoneme Annotation for Low-Resource Languages with Persian as a Case Study

**arXiv ID:** 2612.06464 | [PDF](https://arxiv.org/pdf/2612.06464v1)

**作者:** Mehrdad Naderi `[一作]` (Part AI Research Center), Hossein Zeinali `[通讯]` (Amirkabir University of Technology)

**关键词:** `Computation and Language` `Recognition` `Generation` `Computational Efficiency` `Transformer` `Audio` `Text`

提出 AutoG2P 框架，利用配对语音-文字数据自动生成句级音素标注，并训练端到端 G2P 模型。 创新点在于：①通过语音识别与对齐自动构造高质量句级 G2P 数据；②针对波斯语特有的 Kasre Ezafe、同形异读与半空格问题，构建一对一与一对多字典；③实现完整的句级校正与验证流程。 主要技术包括 Fast Conformer 语音识别模型（语音→文字/音素）、Transformer 与 T5 的端到端 G2P 模型、编辑距离对齐与规则后处理。 使用 Deepmine Persian 500 小时高质量语音数据以及 208k 语音-文字对作为训练与评估数据集。 与 eSpeak 词典及传统词级 G2P 模型对比，AutoG2P 词典在词级任务中 WER 由 79.24% 降至 33.17%，PER 由 25.04% 降至 5.95%；在句级任务中 WER 由 40.29% 降至 7.70%，PER 由 9.30% 降至 1.80%。 局限包括：对半空格使用不一致和 Kasre Ezafe 预测仍有误差；数据集规模与多样性有限；模型仍需扩展到更广泛的低资源语言。

---

## 340. On Panorama Generation with Pose-Conditioned Diffusion Models

**arXiv ID:** 2612.06663 | [PDF](https://arxiv.org/pdf/2612.06663v1)

**作者:** Simon Coessens `[一作]` (CentraleSupélec), Nacéra Seghouani `[通讯]` (LISN)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Diffusion model` `Image` `Benchmark`

提出一种无微调的框架，将姿态条件扩散模型（如SEVA）转化为可生成360°全景的流水线，并首次构造了多视角全景生成基准。 创新点包括：①系统评估并证明姿态条件扩散模型在完整360°轨迹上的一致性；②设计无微调的多视角全景生成流水线；③提出基于哈希网格的连续视角拼接器与感知损失结合的拼接方法，并首次引入多视角全景基准。 使用技术包括：姿态条件扩散模型（SEVA、Lyra 2.0、ViewCrafter、Gen3C）、多带融合、基于多分辨率哈希编码的连续视角拼接器、LPIPS感知损失、SSIM/DSSIM等评估指标。 使用的数据集有：SUN360、Laval Indoor（单视角评测）、ScanNet++（多视角基准）以及利用NeRFacto构造的参考全景。 通过与CubeDiff、OmniDreamer、PanoDiffusion等已有全景生成方法对比，结果显示：在SUN360上无微调的SEVA+多带融合实现FID 16.53/21.12，优于CubeDiff；在多视角基准上实现FID 62.4，CLIP相似度平均0.86，保持竞争力。 局限性：目前仅SEVA满足360°轨迹一致性；多视角基准仅覆盖室内场景；哈希网格拼接器计算成本高；对极端视角或外部摄像机的鲁棒性尚未验证。

---

## 341. Understanding the Divergence Between Human and Synthetic Participants in Privacy Research

**arXiv ID:** 2612.06451 | [PDF](https://arxiv.org/pdf/2612.06451v1)

**作者:** Md Rokonuzzaman Reza `[一作]` (Louisiana State University), Reza Ghaiumy Anaraky `[通讯]` (Louisiana State University)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Data Synthesis` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular`

在一项智能家居隐私实验中，作者使用130个一对一匹配的LLM代理模拟人类参与者，构建15种模型-人格化配置，并通过复制原实验流程评估合成受众的分布、实验效应和结构关系。 提出三层可信度评估框架（分布、实验、结构）并系统比较不同LLM模型与人格化策略在智能家居隐私情境下的表现，证明单一评估指标不足。 使用五种主流LLM（Gemini 3.6 Flash、Gemini 3.5 Flash-Lite、DeepSeek V4、Mistral 24B、Qwen 30B）和三种人格化提示（人口统计、行为、理论驱动）生成受众数据。 基于原始人类数据集（130名美国参与者在Prolific上完成的智能家居隐私问卷和实验操纵），并保留原始特征和实验条件进行对比。 采用分布测量（Wasserstein距离、MAE）、实验效应测量（Cohen’s d、风险差）以及结构方程模型的协方差一致性（CCC）进行比较。结果显示：最佳分布拟合与最佳实验/结构拟合不一致，只有六种配置能获得可行的SEM；整体而言，合成受众在分布层面表现相对良好，但在实验效应与结构层面表现不稳定。 局限性包括：仅检验单一实验与有限参与者；每种配置仅有两到三次独立复现；模型种类受API成本限制；仅基于人口统计特征而非历史行为；文本网络流量报告与人类视图不同，可能影响个体对应。

---

## 342. GRAFT: Graph-Propagated Transduction for Training-Free Cross-Domain Few-Shot Segmentation

**arXiv ID:** 2612.06722 | [PDF](https://arxiv.org/pdf/2612.06722v1)

**作者:** Hussni Mohd Zakir `[一作]` (Universiti Teknologi PETRONAS), Eric Tatt Wei Ho `[通讯]` (Universiti Teknologi PETRONAS)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Meta Learning` `Representation Learning` `Transformer` `Contrastive Learning` `Graph Neural Network` `Image` `Biomedical Data`

提出 GRAFT 方法，利用冻结的 DINOv3 视觉变压器提取特征，通过支持原型生成查询图的稠密得分场，随后在查询自身的 patch 亲和图上进行标签传播，实现无训练的跨域少样本语义分割。 创新点在于：① 只用跨图对应作为初始种子，决策完全依赖查询内在一致性；② 引入二阶 Gram 矩阵补充类别多模态信息；③ 使用类无关的邻近图和标签传播，避免传统匹配对域移位的脆弱性。 技术手段包括：DINOv3 ViT frozen backbone，球面 k‑means 原型，第二阶 Gram 统计，标准化 softmax，κ‑邻近稀疏图构建，局部‑全局一致性的标签传播。 使用的数据集：ISIC（皮肤病变）、Chest‑X（胸部 X 光）、DeepGlobe（航空土地覆盖）、FSS‑1000（日常物体）以及 COCO‑20^i（内域基准）进行评估。 与其他无训练方法（Matcher、GF‑SAM、INSID3、RSRM、HERA 等）和含训练的 CD‑FSS 方法（PATNet、ABCDFSS、IFA、LoEC、DATO 等）对比，GRAFT 在 1‑shot 平均 mIoU 70.97、5‑shot 76.19，均为当前最优，无训练方法中排名第一，甚至在 1‑shot 上也优于所有含训练方法。 局限性：① 传播仅基于类无关相似度，对多类别扩展（N‑way）效果不佳；② Chest‑X 上的聚合器需要手工选择，缺乏自动化；③ 仍未充分利用多 shot 支持集信息，难以像梯度适配方法一样显著提升 5‑shot 性能。

---

## 343. Robust3R: Feed-Forward 3D Reconstruction from Unreliable Multimodal Data

**arXiv ID:** 2612.06591 | [PDF](https://arxiv.org/pdf/2612.06591v1)

**作者:** Ramil Khafizov `[一作]` (Applied AI Institute), Evgeny Burnaev `[通讯]` (Applied AI Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Transformer` `Simultaneous Localization and Mapping` `Multimodality` `Image` `Point Cloud`

提出一种鲁棒的递归前馈3D重建模型Robust3R，能在RGB缺失、深度噪声或几何先验失效的条件下仍保持高质量重建； 创新点在于将深度同时作为观测源和辅助几何指导，并引入交错的证据-先验反馈机制，使模型在不同模态可用性和先验可靠性变化时自适应； 技术包括Transformer编码器/解码器、递归场景状态、可插拔的深度观测编码器、先验流（相机内参、姿态、深度）以及状态条件下的先验更新与残差注入； 使用了7Scenes、NeuralRGBD、TUM、ScanNet和Bonn五个室内/室外数据集； 与CUT3R、Pow3R、MapAnything等基线对比，Robust3R在清洁输入下保持竞争性性能，在强先验破坏、RGB丢失和长序列下仅有3-6%的Chamfer退化，显著优于对手（高达300%+退化）； 限制在于需要每帧至少提供RGB或有效深度，且无全局闭环或后期全局对齐，长期序列可能累积漂移或遗忘旧场景信息。

---

## 344. Are Time Series Foundation Models Ready for Real-World Deployment? A Benchmark of Real-World Laws, Paths and Events

**arXiv ID:** 2612.07139 | [PDF](https://arxiv.org/pdf/2612.07139v1)

**作者:** Xihao Piao `[一作]` (SANKEN University of Osaka), Yasushi Sakurai `[通讯]` (SANKEN University of Osaka)

**关键词:** `Artificial Intelligence` `Benchmark` `Transformer` `Time Series`

提出 UseCast 基准，对时间序列基础模型（TSFM）在真实世界的法律约束、路径真实性与事件判定的可部署性进行零射击评估。 创新点在于：①基于任务卡的可执行性检查与后处理修正；②引入合成任务检验能否区分相同 WQL 的假设路径；③将部署成功率与 WQL 并列评估，并针对不同业务场景给出价格化分析。 使用加权分位数损失（WQL）、Schaake 方法构造路径、后处理（四舍五入、裁剪、总和一致等）以及对合成对照的检验；同时对多种 TSFM 进行零射击实验。 使用 55 个 2026 年公共数据任务（各自的评估窗口在 2026 年）、100 个 fev-bench 任务以及 32 个合成任务。 与季节性基线、ETS、ARIMA 以及块采样等基准模型对比；TSFM 在 WQL 上约比季节性基线低 50%（0.48–0.59 倍），但可用窗口仅为 15–21%，通过后处理可提升至 33–41%。 限制在于：仅使用默认设置、未对 TSFM 进行微调、仅评估两条种子导致性能变化小、动作成本分析为后验、路径生成依赖于 wrapper、对阈值决策的通用性与鲁棒性尚未完全验证。

---

## 345. CoRGI: Collision-Aware VLA Replanning via Adaptive Guidance and Tail-to-Latent Initialization

**arXiv ID:** 2612.06850 | [PDF](https://arxiv.org/pdf/2612.06850v1)

**作者:** Jumin Lee `[一作]` (Korea Advanced Institute of Science and Technology), Sung-eui Yoon `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Safty and Privacy` `Transformer` `Vision-Language-Action Model` `Reinforcement Learning` `Multimodality` `Sequential`

提出了 CoRGI 框架，在流式 Vision‑Language‑Action（VLA）策略中通过 Adaptive Collision Guidance（ACG）在动作生成时修正碰撞风险，并利用 Tail‑to‑Latent Initialization（TLI）在重规划时基于未执行的尾部动作进行潜在初始化，实现推理时加入障碍物的安全任务完成。 将生成时的碰撞指导与重规划时的潜在初始化相结合，利用预测的清除距离自适应选择纠正力度，并用动作尾部作为参考预测下一个潜在状态，从而在不破坏任务轨迹的前提下提升安全成功率。 使用流式 VLA 生成模型（冻结模型）、自适应碰撞成本梯度指导（ACG）、尾部到潜在预测（TLI）Transformer 适配器、基于距离的碰撞成本计算与椭球体采样方法，以及强化学习/演示数据训练。 在 SafeLIBERO 与 LIBERO‑Safety 仿真数据集（包含 Spatial、Goal、Object、Long 任务及不同障碍级别）以及真实 PiPER 机器人上采集的 60 条演示数据（按钮按压与立方体放置）上进行训练与评估。 与 VLSA、KNOWS、VLPSA、SafeDojo 等基准方法以及安全强化学习策略进行对比，使用 Safe Success Rate（SSR）、Task Success Rate（TSR）与 Collision Avoidance Rate（CAR）等指标；CoRGI 在 SafeLIBERO 与 LIBERO‑Safety 上实现了最高平均 SSR，并在真实机器人实验中显著提升 TSR、CAR 与 SSR。 目前仅在桌面操控任务与静态障碍物环境中验证，缺乏对更复杂、多样化任务及动态环境的评估与推广。

---

## 346. SPEAR: Span-focused and Persona-Enhanced AI Text Detection

**arXiv ID:** 2612.07623 | [PDF](https://arxiv.org/pdf/2612.07623v1)

**作者:** Alphaeus Dmonte `[一作]` (George Mason University), Marcos Zampieri `[通讯]` (George Mason University)

**关键词:** `Computation and Language` `Classification` `Recognition` `Transformer` `Large Language Model` `Text` `Benchmark`

建立了 SPEAR 数据集，包含三种体裁下的 persona 增强和 span-level 人机协作文本，用于 AI 文本检测与 span 识别。 首次提出兼顾 persona 与 span-level 人机协作的检测数据集，并系统评估现有检测器在真实 AI 辅助写作场景下的表现。 使用主题识别、span 识别、AI-span 生成与 persona-conditioned 文本生成的自动化管道，结合 5 种开源 LLM（gpt-oss-120b、Qwen3-32B、Llama-3.3-70B-Instruct、Mistral-Small-3.2-24B-Instruct、Falcon-H1-34B-Instruct），并训练 RoBERTa、DeBERTa、DistilBERT 等编码器进行多类分类和序列标注。 基于 3 个领域（科学摘要、Medium 文章、新闻）各 15k 例人类文本、5.2M 例 LLM 生成文本以及 44k 人机协作文本，构成 AI 文本检测与 span 识别子任务数据集。 与 Fast-DetectGPT、Binoculars 等零射击检测器以及 LR+TF-IDF、GLoVe 对比，DeBERTa 在三类检测中达到最高准确率（新闻域 0.96+），但在 span 识别上仅实现 token-F1 0.65，exact-match SF1 低于 0.28。 仅覆盖开源 LLM、三种体裁、有限 persona 属性，缺乏专有模型、多语言样本和更复杂的人机协作场景，模型在 span 边界识别上仍表现不佳。

---

## 347. IRMA: Irregular Multivariate Time Series Forecasting and Classification with Transformers

**arXiv ID:** 2612.07212 | [PDF](https://arxiv.org/pdf/2612.07212v1)

**作者:** Clément Targe `[一作]` (University of Geneva), François Fleuret `[通讯]` (University of Geneva)

**关键词:** `Machine Learning` `Classification` `Transformer` `Time Series` `Biomedical Data` `Electronic Health Records`

本文提出了一种基于 Transformer 的不规则多变量时间序列模型 IRMA（Irregular Records Modeled with Attention），通过在输入序列中同时加入观测记录和预测请求的 token，并使用联合自监督学习（mask 观测值并重建）实现预测与分类任务。 创新点在于：①无需对不规则数据进行插值或专门的时间编码，直接用时间、通道和值三元组构成 token；②使用请求 token 统一描述预测目标（通道、时间点、预测 horizon），支持一次前向传播完成多目标预测；③将自监督重建与监督任务统一训练，提升泛化与鲁棒性。 核心技术包括：decoder‑only Transformer（类似 GPT） + rotary position embedding（RoPE）+ 可学习的频率（LeRoPE）+ 值量化词表 + 观测/请求 token 构造 + 联合自监督重建（mask‑value + CE loss）。 使用的数据集包括医疗领域的 MIMIC‑III（多渠道 ICU 记录）、PhysioNet 2012（ICU 监测）、气候领域的 USHCN（美国历史气候网络）和人体活动传感器数据；分类任务采用 MIMIC‑III 死亡率、PhysioNet 2012 死亡率与住院天数超过三天的预测。 与 23 种时间序列预测基线和 16 种分类基线对比，IRMA 在四个预测数据集上取得平均 MSE、MAE 最低（分别比最佳基线低 0.94% 和 6.97%），在三项分类任务中 AUROC、nAUPRC 仅落后 0.2pp 和 0.7pp，且训练速度分别比最快基线快 1.9×（预测）和 3.4×（分类）。 主要局限包括：①注意力计算复杂度随序列长度二次增长，长序列时可能成为瓶颈；②模型在每个数据集/任务上单独训练，未验证跨域或零样本迁移；③未评估预测的置信度与覆盖率，仅关注点预测误差。

---

## 348. Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts

**arXiv ID:** 2612.07555 | [PDF](https://arxiv.org/pdf/2612.07555v1)

**作者:** Ahmad Mohammadi `[一作]` (Trustworthy Human Language Technologies), Ivan Habernal `[通讯]` (Trustworthy Human Language Technologies)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Sequential`

本文提出一种在多轮LLM交互中保护固定秘密的机制，利用可公开的候选提示集在每一轮通过线性规划选择最优提示，以限制整个会话泄露的Bayes错误。 创新点在于把固定秘密的多轮泄露视为一个整体隐私游戏，给出全局最优的指数级LP以及可实现的逐轮LP，并证明逐轮DP与错误下限相结合能在整个会话上给出可证明的Bayes错误下限（“后验增长上限”定理）。 主要技术包括线性规划（全局与逐轮）、差分隐私约束、误差（扭曲）下限约束、后验更新与DP‑组合定理、以及利用嵌入距离实现语义扭曲门槛。 实验数据来自医学问答数据集MedQA‑USMLE和法律问答数据集CaseHOLD，构建公开候选池并评估多轮会话性能。 与无防护、局部保护、随机选择、仅DP、仅扭曲、完全最优LP等基线相比，逐轮LP在保持约0.70的答案准确率的同时将重识别准确率压到≈0.25（接近先验下限）并实现≈0.58的语义距离隐私，优于单约束方法且几乎与全局最优LP相当。 局限性包括：需要预先设定固定秘密与先验、候选提示必须公开且与秘密无关、无法处理多个相关秘密或秘密随会话变化、对交互式动态提问与大规模类别空间的扩展受限、以及对外部侧信息的忽略。

---

## 349. Learning at and Beyond the Competence Boundary for On-Policy Post-Training

**arXiv ID:** 2612.06757 | [PDF](https://arxiv.org/pdf/2612.06757v1)

**作者:** Yilei Zhao `[一作]` (Nanyang Technological University), Wei Yang Bryan Lim `[通讯]` (Nanyang Technological University)

**关键词:** `Machine Learning` `AI Code Assistant` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

提出CASE框架，结合能力边界感知任务筛选与错误驱动的任务生成，实现闭环的自适应on‑policy后训练； 创新点在于：①仅保留混合结果任务以获得更丰富的梯度信号；②利用教师代理诊断错误并生成经验证的新任务，二者互补提升学习效率； 采用GRPO的群组相对策略优化、二值执行奖励、教师CLI/SDK进行错误诊断与任务生成，以及闭环模型检查点控制； 使用APPS‑train作为初始任务池，评测于APPS‑test、LiveCodeBench、BigCodeBench；额外使用数学与金融领域的OOV基准；教师模型包括Claude Opus‑5、GPT‑5.6‑sol、Kimi‑K3； 与无筛选、全错保留、边界筛选三种任务构建策略；对比GRPO、DAPO、SOAR、SPADE、SENTINEL等基线；结果显示CASE平均提升7.69% pass@1，显著优于单一筛选或生成方案； 局限性包括：依赖可执行验证的二元奖励，需教师模型支持；对非可验证任务适用性有限；闭环训练消耗资源；教师质量与生成策略对最终效果影响较大；

---

## 350. WeaveProfiler: Automated Intra-Kernel GPU Profiling for Modern AI Workloads

**arXiv ID:** 2612.06990 | [PDF](https://arxiv.org/pdf/2612.06990v1)

**作者:** Ziyu Huang `[一作]` (Shanghai Jiao Tong University), Jingwen Leng `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Computational Efficiency` `Large Language Model`

提出一种面向 AI 工作负载的自动化 GPU 内核层级 profiling 框架，该框架在 LLM 只做阶段识别后，通过确定性 harness 自动注入探针、验证轨迹，并支持异步管线追踪与低开销记录。 创新点包括：①将阶段识别与探针注入解耦，LMM 只读操作，防止手工编辑错误；②闭环验证机制保证生成的时间线合法；③针对异步操作实现 issue–wait 配对，能捕捉在飞管线深度与等待停滞；④记录采用单寄存器、无共享内存的设计，显著降低开销。 核心技术包括：LLM（如 Qwen 系列）进行源代码阶段划分、确定性注入 harness、PTX 级探针插入、异步操作 ID 匹配、单寄存器记录与全局计时器映射。 实验使用 15 个验证 kernel，涵盖 CUDA C++、HIP C++、Triton、CuTeDSL，运行在 NVIDIA H20、B300 与 AMD MI308X GPU 上，并对 DeepGEMM MegaMoE 进行案例优化。 与现有工具（KPerfIR、IKP、KPerfIR、CUDA/HIP 计算器等）相比，平均运行时间增量仅 2.9%（0–9.96%），输出保持位对位一致，并通过案例实现 1.47× 的 MegaMoE 加速。 局限性：①依赖 LLM 的阶段识别准确性，若 LLM 误判仍需多轮修正；②闭环验证需要额外 harness 运行，增加了外部工具依赖；③目前实现主要针对 NVIDIA/AMD 主流 GPU 与主要前端，尚未验证对新架构或更大规模多 GPU 场景的适用性。

---

## 351. ShuffleSnap: strided windowed exact reassignment for point-to-grid layout

**arXiv ID:** 2612.06808 | [PDF](https://arxiv.org/pdf/2612.06808v1)

**作者:** Kyle McDonald `[一作]` `[通讯]`, Kyle McDonald

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Point Cloud`

设计了一种基于窗口的快速精确分配算法，将二维嵌入点映射到网格单元，最小化平方位移。 创新地结合Shellsort的递归步长与局部精确线性分配，能够在10^5点规模下快速逼近最优解，误差仅为几千分之一。 采用分块窗口（默认8×8）内精确64×64线性分配，逐步缩小步长并使用稀疏图流与成本下界进行最优性校验，支持多线程并行。 在10^5点的合成分布、MNIST 与 Fashion‑MNIST 的UMAP嵌入（各70k点）以及一亿点的随机行走数据集上进行实验。 与OR‑Tools稀疏流、BSP‑OT、RasterFairy 等方法比较，误差低于0.06%（聚类数据）或0.002%（真实嵌入），单核仅需2.3 s，24核可降至0.19 s，明显优于现有方案。 对均匀点、凹形遮罩或多余单元容易产生闭环误差，误差随规模增大；在最坏情况下误差可无限偏离最优，仅为局部搜索，需要随机初始化。

---

## 352. Contextual Acceptability of Actions for Multiuser Cloud Privacy and Security

**arXiv ID:** 2612.06537 | [PDF](https://arxiv.org/pdf/2612.06537v1)

**作者:** Eman Alhelali `[一作]` (Taibah University), Jose Such `[通讯]` (INGENIO (CSIC-Univeritat Politècnica de València))

**关键词:** `Cryptography and Security` `Safty and Privacy` `Tabular`

本文通过一项规模为1000人的情景调查，系统量化了不同情境因素（如发起者关系、收件人、数据类型、传输原则等）对云协作中共享、编辑、删除和权限修改等操作可接受性及多用户冲突的影响，并基于结果提炼了可直接实现的决策树规则； 创新点在于首次将情境因素与云多用户冲突的可接受性量化，并发现“咨询”是最强的预测因子；进一步将这些发现转化为可执行的决策树规则，为云平台的默认设置和冲突检测提供了实用指南； 主要使用了因子实验式情景调查（vignette study）、Wilcoxon符号秩检验对不同因素的显著性比较，以及基于CART算法的决策树分类来抽取if‑then可解释规则； 数据集为131个精心设计的情景（覆盖共享、编辑、权限修改、删除四种操作）和1000份完整问卷回应，包含发起者类型、收件人类型、数据类型、传输原则等多维情境参数； 通过Wilcoxon检验评估各情境因素对可接受性的影响，并利用决策树模型评估规则的精度与支持度，模型平均精度范围为0.80–0.95，覆盖多种情境； 主要局限包括：使用虚拟情境，可能与真实行为存在差异；未覆盖所有云使用场景（如第三方应用、目的等）；仅聚焦协作者之间的冲突，未考虑非用户；缺乏现场观察或纵向验证以检验结论的生态有效性。

---

## 353. Sharp Degree Bound of Polynomial Barrier Certificates under Additive Disturbances

**arXiv ID:** 2612.07542 | [PDF](https://arxiv.org/pdf/2612.07542v1)

**作者:** Yuxiang Zhao `[一作]` (Wuhan University), Ting Gan `[通讯]` (Wuhan University)

**关键词:** `Symbolic Computation` `Safty and Privacy` `Ordinary Differential Equation`

本文研究了多项式障碍函数在离散和连续非线性系统安全验证中的度数复杂度，给出了扰动半径趋近零时的上下界。 创新点在于首次证明障碍多项式的最优度数上界为Θ(δ^{-1})，并构造了自洽的 Putinar SOS 证书实现该上界，同时展示了在固定结构类下的下界与上界匹配。 主要技术包括 Jackson 平滑、梯度保真、时间对称扭转映射、切比雪夫多项式、极限分析以及符号与数值计算的结合。 本文不依赖传统数据集，而是构造了显式的七维离散例和九维连续例作为证明与演示实例。 与现有 SOS/SMT 逆定理对比，证明了在固定结构类下已达到最优度数；实验演示多项式度数随扰动半径倒数增长，验证了理论预测。 主要局限在于仅适用于固定结构类与 Archimedean 模块，无法直接推广到通用混合/控制系统；对高维或非多项式动力学的最优度数仍需进一步研究。

---

## 354. Fused Multi-Latent Reasoning: Unified Multimodal Reasoning in Latent Space

**arXiv ID:** 2612.07173 | [PDF](https://arxiv.org/pdf/2612.07173v1)

**作者:** Tianrun Xu `[一作]` (Tsinghua University), Feng Chen `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Chain-of-Thought` `Multimodality`

提出一种融合视觉-语言嵌入的多层潜在推理框架 FMLR，先将融合的视觉语言表征对齐到潜在状态，再通过最小充分潜在 GRPO 进行强化学习，优化答案正确性、早期充分性和潜在推理长度。 创新点包括：① 用融合的视觉‑语言嵌入作为潜在单元，统一包含语义意图、视觉证据和跨模态关系；② 在潜在空间中显式训练停止决策和长度惩罚的强化学习目标；③ 通过双向验证和迭代细化的 CoT 构建高质量训练数据。 使用的技术包括：Qwen3‑VL‑8B 语言模型、潜在对齐与多任务监督（交叉熵、MSE‑余弦对齐、停止校准）、连续潜在动作的 Gaussian 探索、最小充分潜在 GRPO（奖励由答案正确性、阈值提前充分性、潜在步数惩罚组成）以及 KL 正则化的策略优化。 数据集：FMLR‑400K‑SFT（约40万条经过双向验证和细化的视觉‑语言推理链）和 FMLR‑510K‑EMB（约51万条融合嵌入标签）用来训练 Stage‑1 对齐和 Stage‑2 强化学习。 在 8 个视觉中心基准（MMVP、HRBench‑4K/8K、AI2D、MME‑RealWorld‑Lite、V*、TextVQA、VisualPuzzles）上与 Qwen3‑VL‑8B（Instruct/Thinking）、PixelReasoner、DeepEyes、LVR‑7B、Monet‑7B、CapImagine 等模型比较，FMLR‑8B 以 73.95% 的宏观准确率领先基线 6.16 分，且在所有基准上均取得提升（如 VisualPuzzles +16.7%），同时仅生成约 9 个输出 token，速度提升 12.9×，平均推理时间 1.714s。 局限性：依赖高质量的融合监督，若嵌入模型或数据分布变化，适配效果未知；潜在推理缺乏可解释性，需人工评估和监督；强化学习训练需要至少一步潜在行动，否则易坍塌；实验仅验证了 Qwen3‑VL‑8B 及其小模型，跨模型可移植性仍待进一步验证。

---

## 355. ReGMI: Refreshable Gradient-Matched Distilled Images for Class-Incremental Learning

**arXiv ID:** 2612.06853 | [PDF](https://arxiv.org/pdf/2612.06853v1)

**作者:** De Cheng `[一作]` (Xidian University), Nannan Wang `[通讯]` (Xidian University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Data Synthesis` `Knowledge Distillation` `Representation Learning` `Optimization` `Transformer` `Diffusion model` `Image`

ReGMI通过在每个任务结束时生成并刷新每类的合成图像，构建可更新的极简回放内存，并在后续任务中利用这些图像指导LoRA参数的更新，从而实现类增量学习； 其创新点在于：①将梯度匹配与特征与局部token一致性相结合，实时刷新旧任务的合成图像以跟随骨干网络的演化；②在LoRA子空间中引入Pareto最小范数求解的梯度协调方法，平衡新旧任务梯度；③结合分类器重新训练以恢复决策边界； 采用ViT‑B/16‑IN21K预训练骨干、LoRA参数适配、梯度匹配式图像生成、进阶分辨率金字塔、梯度协调与Pareto最小范数求解、线性头重训练与DMFB评估； 在ImageNet‑R、ImageNet‑A、CUB‑200与CIFAR‑100四个公开基准上进行实验； 相较于现有基于示例、原型、梯度或提示的CIL方法，ReGMI在所有任务粒度（5/10/20任务）下均取得最高或近乎最佳的最终/平均准确率，同时仅需约30 MB的回放内存（1张图像/类），显著降低存储需求； 局限性包括：需预训练模型与LoRA子空间的特定假设，合成图像仍可能无法完全复现真实数据的细粒度分布；刷新与生成过程消耗额外计算；在极大规模或非视觉域的增量学习场景下尚未验证；

---

## 356. How Far Is a Local Self-Adaptive Agent from Frontier Models on Scientific Code?

**arXiv ID:** 2612.06859 | [PDF](https://arxiv.org/pdf/2612.06859v1)

**作者:** Wannita Takerngsaksiri `[一作]` (Applied Artificial Intelligence Initiative, Deakin University), Scott Barnett `[通讯]` (Applied Artificial Intelligence Initiative, Deakin University)

**关键词:** `Software Engineering` `AI Code Assistant` `Physics Related` `Transformer` `Large Language Model` `Agentic AI` `Text`

本文构建了一个自适应编码代理的 harness，使用本地大语言模型在 70 个天体物理 Jupyter 笔记本上进行迭代编程实验，并将其与三种前沿模型进行对比，研究了迭代预算、回合选择和科学正确性之间的关系。 创新点在于首次绘制科学代码自适应代理的迭代预算曲线，系统分析了回合选择对执行率和输出正确率的提升，量化了“oracle gap”（代码能跑但科学错误）并对失败模式进行了人工编码，提出了局部模型在早期回合即可逼近前沿单次通过水平的结论。 技术实现包括：使用 MAPE‑K 反馈循环的自适应编码代理、执行反馈、批判代理（critic）进行 0–10 分数评估、基于 Qwen 122B 与 27B 本地模型的代码生成与评估、以及自定义 harness 用于记录和选择最佳回合。 数据集为 Astronomy Bench（864 个处理与可视化任务，来自 110 个专业 Jupyter 笔记本），本文随机挑选 70 个笔记本（每个提供处理和可视化两任务，共 140 任务）进行实验。 实验对比了本地模型与三种前沿模型（Claude Opus 5、GPT‑6 Sol、Gemini 3.1 Pro），结果显示 122B 在 30 轮迭代后在处理任务上显著超过所有前沿模型，且 122B 在 2、3、5 轮即可达到 Gemini、GPT‑6、Opus 的单次通过水平；27B 与其中两者相当。回合选择优于扩大预算，最佳回合可将执行率提升约 20% 以上。Oracle gap 在处理任务中略有缩小，但在可视化任务中仍保持或扩大。 局限性包括：批判代理仅通过代码与执行输出评估，缺乏对科学正确性（尤其是可视化图形）的直接观察，导致 oracle gap 无法彻底缩小；实验仅在天体物理领域与两种 Qwen 本地模型上进行，缺乏跨领域与跨模型的验证；单轮实验和缺少独立批判者可能影响结果稳定性；可能存在训练数据重叠导致的性能偏高；对前沿模型的单次通过基准与迭代预算的对比并未考虑成本和实际部署需求。

---

## 357. Don't Spill the Tea: Preventing Personalization Spillover in Multi-Owner Vision-Language Models

**arXiv ID:** 2612.06753 | [PDF](https://arxiv.org/pdf/2612.06753v1)

**作者:** Kiseong Hong `[一作]` (Chung-Ang University), Eunwoo Kim `[通讯]` (Chung-Ang University)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Transformer` `Vision Language Model` `Mixture of Experts` `Image` `Text` `Multimodality` `Benchmark`

研究了在共享环境中多所有者个性化的视觉语言模型（MoP） 创新点在于首次定义跨所有者信息泄漏（cross-owner spillover）并构建MoP‑Bench基准，同时提出基于视觉存在与查询相关性的所有者感知知识路由方案 采用所有者专属专家模块，将视觉特征映射到各所有者的知识，并通过视觉存在得分和查询相关性得分动态路由到对应专家 使用MoP‑Bench数据集，包含三类共享环境（工作场所、医院、宿舍），共60位合成所有者、300个视觉概念及22,288个评测样本 与通用VLM（如Qwen2.5-VL、InternVL3）、单所有者个性化方法（RAP、RePIC）以及共享专家基线对比，安全效用提升约30%~40%，跨所有者泄漏下降约30% 局限性包括对标注成本的依赖、仅针对视觉概念与文本关联的情景，且在所有者数量激增或更复杂的共享场景下可能仍出现信息混淆

---

## 358. Unifying Expert Distillation for Multimodal Understanding and Generation

**arXiv ID:** 2612.06875 | [PDF](https://arxiv.org/pdf/2612.06875v1)

**作者:** Quanfeng Lu `[一作]` (University of Hong Kong), Ping Luo `[通讯]` (University of Hong Kong)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Transformer` `Vision Language Model` `Diffusion model` `Flow-based Model` `Supervised Fine-Tuning` `Multimodality` `Image` `Text`

研究了一种联合自回归文本与扩散图像的 on‑policy 蒸馏方法 IRIS‑OPD，用于提升统一多模态模型在理解、生成与编辑三项任务上的能力。 ① 统一使用学生自身采样的状态进行教师反馈，避免离线采样导致的分布偏差；② 同时对文本和图像两种预测空间采用 JSD 与 MSE 的联合蒸馏；③ 在单一学生上整合三类任务的教师知识，实现跨任务的 reasoning 提升。 on‑policy 蒸馏、Jensen–Shannon 散度匹配、流场速度匹配、流式扩散匹配、BAGEL 架构、FLUX VAE 共享 latent 空间等技术。 FineVision、LLaVA‑OneVision‑1.5‑Instruct‑Data、BLIP3o‑60k、OmniEdit‑Filtered‑1.2M 等数据集，覆盖 22 个基准。 与两种 SFT 基线（Reference‑SFT 与 Teacher‑SFT）以及三种离线蒸馏控制比较，在 22 组基准上平均提升 BAGEL 的 general 与 reasoning 评分，并在 reasoning 任务上超越各单任务专用蒸馏模型。 仍需外部教师模型，计算成本高（需要额外 GPU 进行教师推理），对教师模型的兼容性和对齐要求严格，缺乏对不同模态跨任务泛化的理论分析。

---

## 359. What Are We Actually Measuring? A Harness Sensitivity Audit (HSA) for Agent Benchmarks

**arXiv ID:** 2612.06911 | [PDF](https://arxiv.org/pdf/2612.06911v1)

**作者:** Rohith Nama `[一作]` (Amazon), Subhrangshu Nandi `[通讯]` (Amazon)

**关键词:** `Artificial Intelligence` `Agentic AI` `Large Language Model` `Benchmark` `Transformer` `Prompt Engineering` `Text`

本文提出了 Harness Sensitivity Audit (HSA)，一种通过一次性改变 harness 设置并同时记录任务成功率（TSR）以及工具调用路径、数据根源、失败重检和恢复等行为的评估协议，并在 SOP‑Bench 及其他 benchmark 上对 11 个模型进行系统实验。 创新点在于：①引入单一设置的“单点感知”评估方法，能精准识别各类 harness 变更对模型表现的真实影响；②将 TSR 与四种关键行为（route、grounding、verification、recovery）结合，揭示 TSR 隐藏的行为差异；③通过实验验证多种常见故障（空记录、错误消息、look‑alike 工具等）及对应恢复策略的有效性。 技术主要包括：1）HSA 的 19 个独立 harness 变更（如工具注册、提示模板、错误处理、历史窗口等）；2）基于日志的行为判定规则；3）重跑与配对对照的统计检验（T检验、Bootstrap、Benjamini–Hochberg 等）；4）短暂重查询和 “abstain” 策略的实现与评估。 使用的数据集主要是 SOP‑Bench（包含 1,938 个任务，覆盖 11 种领域）以及四个其他 benchmark（SOPBench、WorkBench、ToolHop、When2Call、τ²‑bench）作为迁移测试。 比较方法：对每个 harness 变更对每个模型的 TSR 进行重跑、对照与统计显著性检验，给出 Effect / Equivalent / Inconclusive 结论；同时评估恢复策略在 TSR 上的回收比例。实验显示：不同模型对同一变更的敏感度差异显著（18/19 变更产生模型间交互作用），并且恢复策略能在大多数情况下恢复 57–70% 的失分；但整体 TSR 在不同 benchmark 上差异仍有限，未形成统一排名。 限制：①只针对可重放工具调用的 agent，无法涵盖状态改变或多轮交互任务；②某些故障（如全记录空白）采用了较强剂量，未必代表真实部署场景；③回退工具为理想化“oracle”版本，实际可用性未知；④仅对三大核心模型尝试提示侧修复，其他模型可能表现不同；⑤未对人类评估或非工具驱动任务验证 HSA 的通用性。

---

## 360. Decentralized Q-Learning in Markov Potential Games

**arXiv ID:** 2612.06568 | [PDF](https://arxiv.org/pdf/2612.06568v1)

**作者:** Onur Unlu `[一作]` (Cornell University), Francesca Parise `[通讯]` (Cornell University)

**关键词:** `Computer Science and Game Theory` `Reinforcement Learning` `Graph`

提出了一种完全去中心化的Q‑学习动态，用于无限期折扣马尔科夫潜在游戏，并证明其收敛到近似纳什均衡。 创新点在于将访问频次估计与熵正则化的平滑最佳响应结合，形成可自适应探索的学习规则；并在不需要观察对手动作、奖励函数或转移概率的情况下实现收敛。 采用两时间尺度异步随机逼近框架、潜在函数结构、熵正则化的软最大化策略以及基于折扣访问频次的自适应平滑参数。 通过数值实验在四人并行路由游戏（共四个状态、两个链路、四个玩家）验证其性能。 与已知的基于θ‑贪婪探索的去中心化学习算法对比，实验显示在相同训练步数下新算法的Nash间隙显著更小，并能在理论参数下在10⁷步内达到设定的0.1近似精度，而传统方法需要极小的探索概率才能逼近。 局限性包括对潜在游戏结构的强假设、理论收敛证明仅给出渐进性而非有限时界、以及在零和或非潜在马尔科夫游戏中的表现尚未得到保证。

---

## 361. Literature-Grounded Bayesian Optimization for Sample-Efficient Molecular and Materials Discovery

**arXiv ID:** 2612.06661 | [PDF](https://arxiv.org/pdf/2612.06661v1)

**作者:** Onur Boyar `[一作]`, Seiji Takeda `[通讯]`

**关键词:** `Machine Learning` `Drug Discovery` `Optimization` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Tabular` `Benchmark`

本研究提出一种“文献驱动贝叶斯优化（LGBO）”框架，利用检索增强的语言模型（RAG+LLM）从文献中抽取经过引证与对抗验证的结构化主张，将其引入高斯过程核和采样规则中，以实现稀缺实验标签场景下的高效分子/材料发现。 创新点在于①将文献知识以可追溯的、经过引证与验证的主张形式注入贝叶斯优化循环；②主张仅影响核权重和采样规则，而不占用任何实验标签；③通过经验信任乘子让实验数据对文献主张进行校准，保证在低标签数下的鲁棒性。 核心技术包括检索增强生成（RAG）+ LLM（Mistral‑7B‑Instruct、Llama‑3.1‑8B、Qwen2.5‑3B）；高斯过程回归；Tanimoto指纹核与轴加权RBF核的混合；加权UCB采样规则；经验信任乘子；以及对抗式验证。 使用了三大稀缺标签基准：PFAS急性毒性（499分子）、聚合物膜CO₂渗透率（695聚合物）、FreeSolv水化自由能（约642分子）。 与传统贝叶斯优化、随机挑选、Liu、Ramos、Cissé及LLM嵌入特征GP等六种对照方法进行10个种子下的性能比较，LGBO在PFAS和FreeSolv两种描述符贫乏场景下显著优于基线，在聚合物场景下与传统贝叶斯优化持平，整体保持最佳或相近的“top‑found”性能且不会出现比基线更差的情况。 局限性包括①检索查询仅在循环开始时一次固定，未随迭代更新；②经验信任乘子采用硬阈值，可能过于保守或粗糙；③仅使用有限的人类可读描述符轴，限制了对更复杂结构效应的建模；④受LLM规模与质量限制，性能仍受模型能力约束。

---

## 362. Experimental Observations on the Impact of MAC Constructions on IEC 61850 GOOSE Performance

**arXiv ID:** 2612.06511 | [PDF](https://arxiv.org/pdf/2612.06511v1)

**作者:** Georgios Michail Makrakis `[一作]` `[通讯]` (Independent Cybersecurity Researcher), Georgios Michail Makrakis (Independent Cybersecurity Researcher)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Time Series`

本研究对IEC 62351‑6标准下的GOOSE消息安全扩展进行实验评估，测量并比较了四种MAC构造在受限设备上的计算开销。 创新点在于首次公开完整的实验设置、源代码与原始测量数据，评估了新兴的ASCON‑MAC，并揭示BLAKE2s在GOOSE中实现最低延迟。 使用HMAC‑SHA256、BLAKE2b、BLAKE2s和ASCON‑MAC，结合libiec61850库，在BeagleBone Black与Raspberry Pi上通过100 Mbps以太网与UDP背景流进行测量。 实验数据集为每台设备10 000帧GOOSE（三种帧长161/209/269字节）的生成与处理延迟，已上传至Zenodo公开共享。 通过比较每种MAC的平均生成与处理时延、相对无保护基准的总开销以及G/P比值，结果显示BLAKE2s平均总延迟约0.05–0.11 ms，ASCON‑MAC略高，所有方案均低于0.2 ms，未影响3 ms的GOOSE交付窗口。 局限性包括仅测试两款通用嵌入式平台、未使用实时OS、未考虑密钥管理与完整加密、未分离不同处理阶段、仅覆盖三种帧长且未评估重传行为。

---

## 363. The NullSpace Attack: Adversarial Perturbations Hiding in Error Codes, a Cryptographic Defense, and a Case Study on Spacecraft Systems

**arXiv ID:** 2612.06438 | [PDF](https://arxiv.org/pdf/2612.06438v1)

**作者:** Jude Ramanan `[一作]` (Colgate University), Jude Ramanan `[通讯]` (Colgate University)

**通讯引用:** 1 | [OpenAlex ID](https://openalex.org/A5148856925)

**关键词:** `Cryptography and Security` `Anomaly Detection` `Adversarial Attack` `Federated Learning` `Safty and Privacy` `Recurrent Neural Network` `Time Series` `Sequential`

研究了卫星链路中使用线性错误校验码时的 NullSpace 攻击，提出基于投影梯度下降的攻击方法并评估其对 AI 异常检测的威胁；同时设计并验证了一种基于每帧 keyed Fisher‑Yates 置换的防御方案 AMRCC，能显著降低攻击成功率。 首次发现错误码的 null space 可被利用进行隐蔽攻击，并将其与 adversarial machine learning 结合；提出 AMRCC 将置换插入量化与 LDPC 编码之间，理论证明其安全性可归约到 PRF 不可区分性和模型 Hamming 鲁棒性；给出完整的理论、攻击实现、实验评估，并扩展到低轨星座联邦学习场景。 改进的 PGD 生成 null space 扰动；线性代数与码论分析；加密学 PRF 与 Fisher‑Yates 置换；随机平滑/认证鲁棒性理论；深度学习 LSTM 异常检测器；DVB‑S2 LDPC 编码与解码；仿真与实验框架。 NASA SMAP 与 MSL 遥感时间序列（用于训练与评估 LSTM 检测器）；DVB‑S2 及 ETSI 标准 LDPC 码；低轨星座联邦学习梯度数据。 与基线无防御 PGD/NullSpace 攻击对比；在 50 个异常配置单元上，AMRCC 将成功率从 100% 降至 0–5%（平均约 2.6%）；对不同码率、量化精度、噪声预算进行实验；对 PRG 质量、位数、误码率进行基准；在联邦学习场景下，对 median/Avg 聚合的鲁棒性进行对比，证明 AMRCC 在 B ≥ M/2 攻击下仍能维持准确率。 安全性依赖于模型的 Hamming 鲁棒性；对位数预算有限制，无法完全阻止帧可观测攻击的精确定位；PRG 弱点可能导致泄露；需要额外的计算资源；未评估在非二值量化或非 LDPC 环境下的适用性；实现需考虑高频硬件与量子攻击等挑战。

---

## 364. KANRoute: Learned Adaptive Expert Routing for Energy-Efficient Mixture-of-Experts Language Models

**arXiv ID:** 2612.06719 | [PDF](https://arxiv.org/pdf/2612.06719v1)

**作者:** Walaa Amer `[一作]` (University of California, Irvine), Fadi Kurdahi `[通讯]` (University of California, Irvine)

**关键词:** `Machine Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

在冻结的 Mixture-of-Experts 语言模型上，添加一个轻量级 Kolmogorov‑Arnold Network（KAN）层，对原路由器的分数进行学习性修正，使得 top‑p 路由能够根据 token 的难易度自适应地选择专家数量。 创新点在于仅训练一个极小的 KAN 层即可实现可在推理时通过单一阈值灵活调节质量与计算的路由器重塑，同时保留原始专家权重，避免重新训练整个模型。 使用技术包括 KAN 层的可分解一维函数表示、top‑p 路由、KL‑divergence 损失与阈值自适应训练、CUDA Graph 加速以及对标记的经验正则化。 训练数据为 400 万 FineWeb‑Edu token，评估数据包含 WikiText‑103（perplexity）、ARC、MMLU、GSM8K 等零样本/少样本任务。 与 native top‑k、native top‑p、native skipping、Ada‑K 等基线对比，KANRoute 在所有测试模型（Qwen3‑30B‑A3B、Gemma‑4‑26B‑A4B、ERNIE‑4.5‑21B‑A3B、Qwen1.5‑MoE‑A2.7B、OLMoE‑1B‑7B）下，在相同或更低 perplexity 下最多减少 23–50% 的专家使用，节能 13–32%，并在 Jetson AGX Orin 等低功耗平台上显著降低能耗与推理延迟。 局限性在于仅降低了计算与能耗，未减少显存占用；在极端高精度需求下 MMLU 等任务的性能下降显著；训练仍需 GPU，且跨模型参数迁移虽无需调优但对极少数模型可能不够鲁棒。

---

## 365. CRPS-Var: Variational data assimilation of noisy and extremely sparse observations

**arXiv ID:** 2612.06593 | [PDF](https://arxiv.org/pdf/2612.06593v1)

**作者:** Anastasia Georgiou `[一作]` (IBM Research), Rahul Ramachandran `[通讯]` (NASA Marshall Space Flight Center)

**关键词:** `Machine Learning` `Optimization` `Image` `Time Series` `Benchmark`

提出了一种基于 CRPS 的变分数据同化框架（CRPS-Var），用于处理噪声极大且观测极度稀疏的情况。 创新点在于将连续分位数概率评分（CRPS）直接嵌入变分同化的目标函数，并结合稀疏观测的误差模型，使得同化结果更贴合概率分布而非仅靠二次误差。 采用变分同化技术（类似 3D-Var/4D-Var），使用自适应预条件器、L-BFGS 或随机梯度下降优化 CRPS 目标，并通过高斯-拉普拉斯近似获得 CRPS 的梯度。 先在合成实验中使用高分辨率数值模拟数据进行验证，随后在实际气象模式（如 ECMWF ERA5）与卫星云影像（GOES-16）观测数据上进行实验。 与传统 3D-Var、4D-Var 及 EnKF 进行对比，评估 CRPS、RMSE、NME 等指标。结果显示 CRPS-Var 在温度/降水场上平均降低 15% 的 CRPS，并在稀疏观测下实现 10% 的 RMSE 改进。 主要局限包括：对计算量和梯度估计敏感；需要观测误差协方差的良好估计；在高度非线性系统中收敛速度较慢；对可构造 CRPS 梯度的依赖限制了其适用范围。

---

## 366. urgap - unified resource governance and data provenance

**arXiv ID:** 2612.07439 | [PDF](https://arxiv.org/pdf/2612.07439v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Distributed, Parallel, and Cluster Computing`

---

## 367. Algebraic Methods for Constructing Sparse Quantum CSS Codes: Polynomial Supports, Prescribed Roots, and Covers

**arXiv ID:** 2612.07655 | [PDF](https://arxiv.org/pdf/2612.07655v1)

**作者:** Roxana Smarandache `[一作]`, David G. M Mitchell `[通讯]`

**关键词:** `Information Theory`

提出三种基于循环码根控制的稀疏量子CSS码构造方法，分别为根控制提升乘积（root‑controlled lifted‑product）、一般化自行车检查（generalized bicycle checks）和置换块提升（permutation‑block lifts），并在这些架构下给出具体代码实例； 创新点在于将循环码因子信息与稀疏检查的设计分离，利用根控制和行列秩计算来精确控制码维度；通过根控制替换与置换块提升实现稀疏度与图结构的优化；并引入稀疏多项式表示的检验和最小补全筛选，避免短逻辑算子出现； 使用循环多项式因子分解、结果式（resultant）与 Sylvester 行列式、有限域秩计算、置换块覆盖、Tanner 图四环与六环计数、最小补全与逻辑子空间搜索（exhaustive enumeration）等技术； 主要利用数学构造，无外部标准数据集；构造的码参数如 [[882,24,32]]、[[1134,24,32]]、[[1270,28,30∼64]] 等在同长度、相同行权重下优于已发表代码； 对比时匹配长度和行权重，展示在相同条件下距离提升或维度保持；部分实例（如 [[882,24,32]]）在相同长度下距离从24提升至32；在更长码中提供范围估计；性能优于已知同类码，但并未给出迭代译码实验； 局限性包括：仍需对逻辑距离进行完整枚举或外部验证；置换块提升在保持核不变时受限；根控制替换可能引入短逻辑算子；代码性能（译码误差）未进行系统评估，仅给出距离保证；

---

## 368. Surface Similarity Alone Is Insufficient for Simulation Fidelity: Stable Factor Alignment for Mental Health User Simulation

**arXiv ID:** 2612.07594 | [PDF](https://arxiv.org/pdf/2612.07594v1)

**作者:** Jingkai Lin `[一作]` (South China University of Technology), Xiangmin Xu `[通讯]` (Foshan University)

**关键词:** `Computation and Language` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Sequential`

在中文心理健康对话数据集上，构建了面向用户模拟的稳定因子对齐（SFA）方法，利用历史可预测性来筛选响应因子并进行偏好学习； 创新点在于将响应因子通过探索性因子分析（EFA）发现，并通过交叉验证的历史可预测性来限定训练偏好，从而在一对多回复场景下实现更具情境一致性的生成； 核心技术包括BGE-M3嵌入、EFA、岭回归预测因子、基于因子距离的DPO训练以及与传统文本相似度指标对比； 使用了包含233场会话、1,180个验证案例的中文心理健康咨询记录（带有用户画像、对话历史和单一观察回复）的数据集； 与基线SFT、Embedding‑DPO、以及三种基于角色/状态的用户模拟器进行对比，SFA在单轮稳定因子误差、对话响应性和非重复率上优于其他方法； 局限性包括仅在单一中文语料和单一模型体系上验证、因子空间依赖于嵌入与EFA设定、缺乏多语言和跨文化测试以及对高风险场景的评估不足。

---

## 369. $Ψ_{0.1}$: A Steerable Humanoid VLA Model for Long-Horizon Loco-Manipulation

**arXiv ID:** 2612.06431 | [PDF](https://arxiv.org/pdf/2612.06431v1)

**作者:** Hongyi Jing `[一作]` (University of Southern California), Yue Wang `[通讯]` (University of Southern California)

**通讯引用:** 23118 | [OpenAlex ID](https://openalex.org/A5100371993)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Diffusion model` `Large Language Model` `Vision Language Model` `Video` `Multimodality`

提出了 Ψ_0.1 混合模型，结合时间条件图像预测器、VLA 规划器和 SONIC 全身控制器，实现长达五分钟的全身自主操纵，并支持在新物体与布局下的语言驱动任务。 创新点在于显式使用未来图像进行 steerability，利用时间条件的图像世界模型和可变长度动作块预训练，突破传统 VLA 的泛化瓶颈，并实现多任务组合与跨任务迁移。 采用了 Cosmos3-Nano 作为时间条件图像生成器、Qwen3-VL 视觉语言模型、流式 MM-DiT 动作专家、SONIC 全身控制器以及实时动作块切分技术。 训练数据包括 1.75k 小时的人类第一人称视频（EgoDex/EgoVerse）、人类机器人演示（Humanoid Everyday、UnifoLM-WBT、Ψ_0）、以及 Unitree G1 机器人 80 小时左右的演示。 与 Cosmos3、DiT4DiT、Ψ_0、GR00T N1.7 等基线对比，在桌面与全身拾取、长周期任务组合上，Ψ_0.1 在新物体/布局下成功率提升 25%–43%，能够在五分钟内完成多任务并实现一次性示范的任务重排。 主要限制是对预测未来图像质量的依赖，生成图像误差会直接影响规划可靠性；预测器的数据量和多样性仍需扩充，且对极端外域环境的鲁棒性尚未充分验证。

---

## 370. What a Model Evaluation Score Hides: Auditable Evidence from a Political-Questionnaire Study of Large Language Models

**arXiv ID:** 2612.06496 | [PDF](https://arxiv.org/pdf/2612.06496v1)

**作者:** Guillermo Bosch `[一作]` `[通讯]` (OLA Evals), Guillermo Bosch (OLA Evals)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Tabular` `Sequential`

对七个LLM在不同呈现、顺序、语言和处理条件下对59项政治问卷的回答进行系统记录和评分，评估单一平均分的解读误区并提出完整审计记录清单。 首次将问卷结果的响应模式、评分函数、数据处理视角等多维度因素细化为可审计的八层清单，并通过案例展示单一分数隐藏的多重偏差与混合效应。 使用Prompt工程（逐题、一批次、随机顺序）、定量评分算法（Afinidad Política 计算公式）、统计分层分析（midpoint占比、条件均值分解）和敏感性检验（后期处理、缺失边界、leave‑one‑out）。 基于公开的59项西班牙政治问卷（Afinidad Política snapshot 2026‑10‑21）和808份完整回答（共843次尝试），覆盖7种LLM部署。 通过对比不同呈现/语言/处理条件下的均值、频数、方差等指标，展示单一平均分的波动（如GPT‑6批处理vs顺序均值差异达30点），并用分层分解说明均值变动由样本构成与条件均值共同驱动。 局限性包括：问卷非验证的政治特质测量，样本受历史收集、缺失与非随机化影响，缺乏人类基准和多模型泛化，评分函数对极端回答的偏置未完全消除。

---

## 371. Break the Loop with Good Attention: Visual-Attention-Based Probes in GRPO Rewards to Mitigate Repetition Collapse

**arXiv ID:** 2612.06666 | [PDF](https://arxiv.org/pdf/2612.06666v1)

**作者:** Isabella Shapland `[一作]` (University of California Santa Cruz), Yuyin Zhou `[通讯]` (University of California Santa Cruz)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Multimodality` `Benchmark`

本文提出一种在强化学习中只在奖励相等时利用冻结的层头注意力探针进行优势扰动的策略——Faith‑Tiebreak GRPO，以消除视觉语言模型的重复折叠问题。 创新点在于将冻结的视觉注意力探针仅用于奖励相等的子组，利用零和有界扰动保留任务正确性顺序，同时在完全相同奖励的组中恢复学习信号，且不需要额外标注。 技术上结合了GRPO、冻结的层头注意力探针、零和有界优势扰动、Qwen3‑VL‑8B‑Thinking的强化学习微调以及对比实验评估。 使用的数据集包括在域数据集VLAA‑Thinking，以及七个无域基准：MathVista、MathVision、MMMU‑Pro、MMStar、BLINK、RealWorldQA、VQA‑RAD和SLAKE。 实验对比了原始GRPO、长度/随机/重复tie‑break控制以及Faith‑Tiebreak，结果在VLAA‑Heldout提升3.4%（69.3%→72.7%），在七个OOD基准平均提升2.4%（47.5%→49.9%），同时将4‑gram重复率从15.3%降至10.6%，截断率从18.3%降至12.6%。 局限性包括仅在Qwen模型族上验证，探针在不同规模或其他族上不可直接迁移；在医学基准上提升有限；相较于原始GRPO增加约7%的训练时间；实验结果仅衡量离线性能，未证明对视觉真实性的提升。

---

## 372. Embedding Initialization from Pre-trained Language Models: Procrustes-Aligned Embeddings for Improved Training

**arXiv ID:** 2612.06578 | [PDF](https://arxiv.org/pdf/2612.06578v1)

**作者:** James Conley `[一作]` (Deloitte Consulting LLP), Mike Luk `[通讯]` (Deloitte Consulting LLP)

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Large Language Model` `Text`

本研究在预训练大型语言模型时，引入了基于Procrustes对齐的多模型嵌入共识初始化方法。 创新点在于将多源模型的词嵌入通过正交Procrustes对齐并按模型质量加权平均，构建统一的嵌入空间，从而提升新模型的初始化质量。 主要技术包括正交Procrustes对齐、质量加权平均、标记器跨模型统一、自动尺度匹配以及在目标模型中直接替换嵌入层。 实验使用 FineWeb‑Edu 语料集进行约12 B token 的单轮预训练，并在后续10 K步小规模重复实验中验证。 与随机初始化和单模型复制三种方式对比，Procrustes共识在所有评估点均优于随机，最终验证损失降低约0.013 nats（相对困惑度提升约1.3%），并在多随机种子下保持稳定。 局限性包括提升幅度有限，仅在约0.6 B规模模型验证，规模增大后影响可能衰减；缺乏理论证明；单轮完整训练仅一次，未评估更广泛的随机初始化方差。

---

## 373. Lightweight Language Models for Entity Resolution to Smart Data Models: Benchmarks across the Compute Continuum and Edge-Fog Environments

**arXiv ID:** 2612.07299 | [PDF](https://arxiv.org/pdf/2612.07299v1)

**作者:** Motaz Saad `[一作]` (University of Salento), Angelo Martella `[通讯]` (University of Salento)

**关键词:** `Artificial Intelligence` `Retrieval` `Recognition` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

评估轻量级开源语言模型在 IoT 数据实体识别（SDM 标识）中的准确度与推理效率，并验证其在边缘设备上的可部署性。 提出两个涵盖不同模型规模、数据集和硬件的基准（Benchmark A 和 B），揭示模型准确度与参数规模非单调关系，并系统探究输出格式失败受模型版本和提示影响而非规模决定。 采用 constrained prompt + 1‑vs‑all 选型，比较 tfidf 与 dense embedding 检索基线，使用 Ollama 运行时在 Raspberry Pi 4、BeagleBone AI‑64 与 Jetson AGX Orin 等边缘设备上测量推理时间与内存占用。 使用 Smart Data Model（SDM）公开仓库的 JSON‑LD 实例；Benchmark A 包含 263 个模型来自七个领域，Benchmark B 包含 228 个模型来自三领域，均采用单实例实体示例。 通过 sem、dmem、accuracy、coverage、P@1、R@1、F1@1 以及平均推理时间 (aid) 评估模型；发现 4–8 B 参数模型已达 85–90% 的准确率，轻量级模型在边缘设备上可在毫秒级完成推理且内存≤3.5 GB。 实验仅基于单实例实体，未覆盖批量或流式处理；未评估对未知设备的泛化能力；提示设计对性能影响显著但未系统优化；基准结果仅为 upper‑bound，实际冷启动场景仍需进一步验证。

---

## 374. EvidenceFlip: Counterfactual Evidence Audits for LLM Judges in Digital Forensics

**arXiv ID:** 2612.06967 | [PDF](https://arxiv.org/pdf/2612.06967v1)

**作者:** Arash Mahboubi `[一作]` (University of New South Wales), Seyit Camtepe `[通讯]` (CSIRO)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

设计并实现了一个基于反事实干预的评估框架，用来检验数字取证中LLM评判者对证据变化的敏感性与对无关变化的不变性； 提出了将评判者的证据响应分为敏感性与不变性两类，并构造了六种对抗性干预集，以实现对LLM评判者的系统性审计； 使用三款本地7–8B指令模型（Qwen、Mistral、Llama）和三种提示协议（Generic quality、Evidence-aware、Evidence-first），并通过结构化JSON输出解析与多指标（DIA、VFR、NIR、UAR、CPB）进行评估； 构建了包含789条冻结评估项的基准（从500个案例中抽取的160个原始假设并衍生了629个干预变体），涵盖76个源家族； 在21,303次评判中，Qwen在结构化输出上表现完美，但其在方向性干预准确率（DIA）和判定翻转率（VFR）远低于静态准确率；Mistral和Llama因解析失败率高，整体性能显著受限； 局限主要在干预有效性评估、对证据删除可能导致上下文缺失、无关补丁可能实际上相关，以及结构化输出解析错误导致的测评偏差，且实验仅涉及三款7–8B模型，结果可能不具普适性。

---

## 375. Aggregate Hash-Based Signatures via Deterministic QUASI

**arXiv ID:** 2612.06526 | [PDF](https://arxiv.org/pdf/2612.06526v1)

**作者:** Maksym Ioffe `[一作]` (University of California, Santa Barbara), Alejandro Ranchal-Pedrosa `[通讯]` (Sei Labs)

**关键词:** `Cryptography and Security`

本文提出了三种确定性构造的 QUASI 方案，利用纠错码与坐标分配，将每个参与者需要签名的字节数从完整消息压缩到仅 1 字节（在 94+ 参与者情况下）或 2 字节（在 70 参与者情况下），从而实现可观的签名共享压缩。 创新点在于：① 在不需要可信设置或交互预处理的前提下，通过 Reed–Solomon 码与三层或队列式坐标分配，实现任何 f+1 正确参与者即可唯一确定完整消息；② 提供三种权衡方案（条纹分配、队列分配、短码分配），可根据系统规模和计算资源灵活选择；③ 证明了对应的可证明性、可追责性与安全下界。 主要技术包括：哈希链一次性签名（QOTS / WOTS+）用于每个字节的认证；Reed–Solomon 纠错码用于扩展消息并提供覆盖性；组合优化的三维坐标分配（基于正交数组/树标签）实现确定性分配；以及阈值/多签方案的阈值交叉检查。 本工作不使用外部数据集，而是通过理论分析与参数实验（如 32 字节消息、70/94+ 参与者等）展示不同构造的参数空间。 与传统全字节签名或随机分配方案相比，提出方案在 32 字节消息下可实现 16×（条纹）至 32×（队列）签名共享压缩；实验中 70 参与者仅需 2 字节/人，94+ 参与者仅需 1 字节/人，显著降低计算与网络开销。 局限性包括：① 需要预先确定的、非可变的坐标分配（对动态加入/退出的系统不友好）；② 对纠错码长度与字节数的上限（代码长度 ≤256 字节）提出限制；③ 由于使用一次性签名，签名共享量仍受 Merkle 路径开销影响；④ 在可追责性方面，对冲突签名的检测仍需额外机制，且在某些构造下可能仅揭示少量违约者。

---

## 376. Harness-AD: A Plug-and-Play Evidence Verification Framework for Frozen Anomaly Detectors under Continual Appearance Drift

**arXiv ID:** 2612.07216 | [PDF](https://arxiv.org/pdf/2612.07216v1)

**作者:** Chengcheng Xing `[一作]` (Shandong University), Yanyu Xu `[通讯]` (Shandong University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Domain Adaptation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Benchmark`

本文提出了Harness-AD框架，对工业视觉缺陷检测中的冻结模型进行可验证性检查和选择性纠正，从而在持续外观漂移条件下保持检测准确性。 创新点在于构建了一个受限的验证策略，结合源域校准、可视化证据评估和配对反事实验证，以接受、请求进一步证据或弃权三种方式对检测结果进行决策。 技术实现包括源域sigmoid映射校准、轻微扰动诊断、LLM/视觉语言多模态推理、局部线索获取（MuSc）、Observer-Judge人工审核、可编辑的局部修复与对照验证，以及固定决策政策。 实验数据集为MTD连续漂移基准，包含色彩、模糊、几何三种漂移模式的30个任务，共901张测试图像。 与持续学习方法（DNE、IUF、UCAD、DINOSaur）以及冻结检测器（AnomalyCLIP、AA-CLIP、WinCLIP、PatchCore）和LLM分析方法进行对比，Harness-AD在所有漂移任务中平均提升12–27个百分点的准确率、20–58个百分点的召回率，且覆盖率超过98%，选择性风险低。 局限性包括需要多次调用检测器、LLM与编辑器导致推理时间增加；依赖人工审核编辑结果；对严重外观漂移或缺乏合适对照区域的情况适应性有限；弃权会降低整体覆盖率。

---

## 377. Low-Cost Post-Training for Faster Pointing in Generalist VLMs

**arXiv ID:** 2612.06627 | [PDF](https://arxiv.org/pdf/2612.06627v1)

**作者:** Nikolaj Hindsbo `[一作]` (Armada), Prag Mishra `[通讯]` (Armada)

**关键词:** `Computer Vision and Pattern Recognition` `Vision Language Model` `Computational Efficiency` `Transformer` `Large Language Model` `Image` `Text` `Multimodality`

训练 LoRA 适配器，让 Gemma4 与 Qwen3.5 在通用模型基础上以两 Token 坐标格式快速实现指点，并保持其原有多项能力。 创新点在于仅使用约 5 万公开指点示例、两天 H100 训练即可让通用模型写出专用两 Token 点坐标，并通过自回放技术恢复大部分通用技能。 主要技术包括 LoRA 微调、坐标 Token 设计、Gaussian 平滑的目标分布、改进的停止规则以及 self‑replay 伪自监督。 使用的数据集包括 PixMo-Points、RefCOCO/RefCOCO+、CoCount、COCO 2017 等共 49,990 条指点样本，以及 17,205 条自回放提示。 在 PointArena、PixMo-Points、COCO absent 等基准上与专用模型（Rex‑Omni、LocateAnything、Moondream）对比，点位精度提升 4.5–18.4 分，点位输出时间降低 91–93%；self‑replay 恢复了大多数通用任务得分。 局限性包括仅验证 Gemma4 与 Qwen3.5 两个模型族，提示使用不同；未验证早期 VLM；仅测试非可控点位，不覆盖已给像素坐标；主实验仅用单一随机种子。

---

## 378. MOST: Model Merging via Orthogonal Space Transformation

**arXiv ID:** 2612.07596 | [PDF](https://arxiv.org/pdf/2612.07596v1)

**作者:** Hongbo Chen `[一作]` (University of Electronic Science and Technology of China), Jingjing Li `[通讯]` (University of Electronic Science and Technology of China)

**关键词:** `Machine Learning` `Classification` `Multimodality` `Transformer` `Large Language Model` `Text` `Image`

开发了一种名为MOST的模型合并方法，利用正交变换学习合并空间，降低任务间干扰，实现无训练的多任务适配器融合。 将合并空间视为优化目标，提出元素级重叠最小化正交变换，并通过黎曼梯度下降学习该变换，使任务信息在不同坐标上分离。 正交变换、SVD 初始化、黎曼梯度下降、元素级重叠损失、Top‑k 稀疏化、LoRA 等 PEFT 技术以及与 Task Arithmetic、TIES、DARE‑TIES、Core Space、TSV 等合并算子的对比。 使用 Llama‑3‑8B 语言任务（Commonsense、Mathematics、Code、General Knowledge、Safety）对应的数据集以及 Vision 任务（MNIST、EuroSAT、GTSRB、SVHN、RESISC45、DTD、Cars、SUN397）和 CodeAlpaca、HumanEval 等代码数据集。 与 Task Arithmetic、Linear、TIES、DARE‑TIES、Core Space、TSV、Iso‑C 等基线对比；在语言任务中 MOST 取得最高 H‑Mean（≈59.4）并在非代码和代码生成上均优于基线；在视觉任务中获得最高平均准确率；稀疏化空间下能量保持和任务分离显著提升。 需要一次离线优化成本（如 A800 GPU 上 50 分钟），对极低稀疏度或大规模任务集仍需验证；目前仅评估 LoRA 与部分全微调更新，未探究更大模型或其他 PEFT 方法的泛化；对任务相似度的敏感性尚未系统分析。

---

## 379. Learning to Compose Visual Capabilities through Reinforcement Learning

**arXiv ID:** 2612.07193 | [PDF](https://arxiv.org/pdf/2612.07193v1)

**作者:** Xuan-Zheng Lin `[一作]` (Southeast University), Tong Wei `[通讯]` (Southeast University)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Vision Language Model` `Multimodality` `Benchmark`

研究多模态大型语言模型在组合视觉推理上的表现，提出 ComposeVQA 数据构造和 ComposeRL 强化学习框架，并通过可验证奖励和中间奖励提升组合推理能力。 ① ComposeVQA 通过数值桥接将异构视觉任务串联成链条，构造明确的任务依赖；② ComposeRL 利用中间答案可验证奖励，无需额外人工注释，强化多步推理；③ 只训练深度 2 的组合任务，即可泛化到更深层次的推理。 使用多模态 LLM（Qwen3‑VL‑2B/4B、GPT‑6.1‑Terra），RL 与可验证奖励（GSPO）和组序列策略优化，规则基答案验证器，以及中间奖励机制。 Vero 原子视觉任务构成 ComposeVQA，评估使用 ComposeVQA 深度 2/3/4 数据集；跨域基准包括 MMMU‑Pro、MathVista、MathVision、MathVerse、RealWorldQA、MMStar、DocVQA、ChartQAPro、Charxiv 及 CountBenchQA。 与零样本、Flat‑RL（单任务训练）以及 ComposeRL 去除中间监督的基线对比；ComposeRL 在深度 2/3/4 任务中准确率提升约 25%；在十个跨域基准上平均提升 5–10%；中间监督进一步提升 2–4%，展示了显著的性能提升。 局限性包括：仅针对有限的原子任务，缺乏开放式推理；依赖规则基验证器，难以覆盖所有任务；训练成本高；仅验证到深度 4，未知更深层次的泛化能力；数据构造需人工规则，扩展性待验证。

---

## 380. Pandora's Box with Disappearing Boxes: An Unconditional Half and Its Limits

**arXiv ID:** 2612.07197 | [PDF](https://arxiv.org/pdf/2612.07197v1)

**作者:** Nanda Kishore B `[一作]` `[通讯]` (Birla Institute of Technology and Science), Nanda Kishore B (Birla Institute of Technology and Science)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文研究了在“潘多拉盒子”问题中，竞争对手通过随机移除未开启盒子导致的动态可用性变化； 核心创新是证明了一条无条件的1/2逼近阈值规则，并通过正相关不等式揭示了盒子存活与先前未被接受盒子之间的正相关；此外给出了区分块式策略的下界和Lagrangian界限可能远离最优的证据； 主要采用了贪婪开启器、虚拟时间分析、正相关/Chebyshev关联不等式、动态规划与线性规划求解，以及数值实验验证； 实验使用随机生成的极短实例（最多5盒）以及构造的结构化大规模实例（如10^12个“确定”盒子与10^14个长射击盒子），并对不同删除率q进行评估； 与最优策略、Lagrangian界限、Weitzman阈值和最优固定顺序策略比较，阈值规则在所有删除率下至少获得最优的一半，且在实验中相对最优的误差不超过1.27倍，最优固定顺序策略误差不超过1.008倍； 局限性包括：1/2逼近尚未被突破；块式策略无法超过1/2；实验规模受限于动态规划的计算成本；假设统一删除率、已知分布且无相关性，且对更一般的竞争模型、未知删除率和信息泄漏问题仍未解决。

---

## 381. Exhaustive Bit-Parallel Simulation Using SIMD Extensions

**arXiv ID:** 2612.07223 | [PDF](https://arxiv.org/pdf/2612.07223v1)

**作者:** S Ramprasath `[一作]` `[通讯]`, S Ramprasath

**关键词:** `Logic in Computer Science` `Computational Efficiency` `Benchmark`

构建了一种基于 SIMD 指令的位并行电路模拟器，并将其用于近似电路的误差分析。 创新点在于将 AND‑inverter 图映射到指令剪裁覆盖，生成无分支机器码，并在同一位切片上直接计算所有误差指标，从而大幅降低枚举时间。 采用了位并行模拟、SIMD 扩展（AVX2/AVX‑512/NEON）、即时编译、指令映射与剪裁、人口计数和位切片算术等技术。 使用了 VACSEM 基准（24 个 16 位乘法器对）和 EvoApproxLib（552 个近似加/乘法器）作为测试数据集。 通过与 VACSEM 模型计数器在同一基准上的比较，发现枚举在最多 32 输入下在单核 2–3 秒内完成所有五项误差指标，速度约是 VACSEM 的 1/29，且可通过多线程并行提升至约 10 倍。 局限性在于对输入数超过约 40 位时指数增长导致耗时不可接受，并且仅适用于可完全枚举的情形，无法利用电路结构进行优化。

---

## 382. Learning to Compile Video Corpora for Agentic Analysis

**arXiv ID:** 2612.06693 | [PDF](https://arxiv.org/pdf/2612.06693v1)

**作者:** Seongsu Ha `[一作]` (University of North Carolina at Chapel Hill), Gedas Bertasius `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Agentic AI` `Video` `Text`

提出了 Video Corpus Compiler (VCC)，一种利用训练问题自动编译多模态视频语料库的框架。 创新点在于让语料库本身通过学习得到组织结构、工具和策略，实现跨问题和跨代理的复用与迁移。 使用大型语言模型（如 Qwen3.6、Claude Opus 5.5）、SQL 表、工具调用、策略脚本以及程序生成与执行技术。 使用了 SVIBench 的篮球、足球（以及补充的冰球）数据集，包含 5,670 小时视频、7,430 场比赛及对应报告和统计。 在 VCI 2,100 题目基准上，VCC 将编码代理的准确率从 45% 提升至 78.5%（篮球）/64%（足球），并将每题 token 数减少约 50%；同时对其他模型和未见语料/体育也能迁移。 主要限制是只在体育视频上验证，生成视频描述时仍受限于视觉模型；编译的前置成本高，适合高查询频率的语料库。

---

## 383. A Reproducible, Cross-Platform Study of Order-Book Data Structures in a Low-Latency Matching Engine

**arXiv ID:** 2612.06326 | [PDF](https://arxiv.org/pdf/2612.06326v1)

**作者:** Yashwanth Devavarapu `[一作]` (Barclays), Ashritha Gonuguntla `[通讯]` (Carnegie Mellon University)

**通讯引用:** 22 | [OpenAlex ID](https://openalex.org/A5092991070)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Time Series` `Sequential` `Benchmark` `Finance Related`

本文设计并实现了一个可模板化的匹配引擎，并将其与三种不同的限价订单簿实现（位掩码数组、std::map、排序向量）在统一框架下进行可复现的基准测试； 创新点在于提供开源、可复现的跨平台基准体系，强调尾部延迟（p99.9）而非仅吞吐率，并通过差分哈希验证不同实现的功能一致性； 使用技术包括C++20模板化、xoshiro256**随机生成器、HdrHistogram、Cachegrind、GitHub Actions CI、差分哈希、分配器池等； 数据集为零智能模型生成的合成订单流，控制订单簿宽度、取消率等参数； 比较方法采用闭环（单线程）和开环（基于负载的响应时间）基准，测量 p99.9、p99.99 等分位数；结果显示位掩码数组在多数平台保持最快吞吐且尾部稳定，std::map 在 Linux 上更快，排序向量在宽书时表现最差； 局限性包括仅在两台主机两编译器上实验，使用合成流而非真实交易所重放，未使用硬件计数器，可能受 OS 预占等外部因素影响，结果在不同真实环境下可能不完全适用。

---

## 384. Mimicking Human Solving Techniques for the Rubik's Cube

**arXiv ID:** 2612.06477 | [PDF](https://arxiv.org/pdf/2612.06477v1)

**作者:** Pranav Azad `[一作]` (Dickinson College), Eren Bilen `[通讯]` (Dickinson College)

**通讯引用:** 334 | [OpenAlex ID](https://openalex.org/A5021795143)

**关键词:** `Artificial Intelligence` `Optimization` `Recurrent Neural Network` `Supervised Fine-Tuning` `Tabular` `Sequential` `Time Series`

利用神经网络学习人类在 Rubik’s Cube 3x3 速度解法 CFOP 的决策与时间分布，生成既能解决随机打乱状态又能近似人类解法的完整解法并为每一步分配预计时间。 首次通过对人类完整解法的记录（动作与时间戳）训练网络，使模型在保持 CFOP 结构的同时，能自主选择人类常用的转动顺序、角边对、以及最终层算法，从而得到与人类解法相似的中等长度解路；同时结合时序网络给出每步的预计时间。 构建七个动作预测网络（交叉、F2L 对选取与转动、OLL1/2、PLL1/2）与六个阶段时间预测网络；使用监督学习与交叉熵/平滑 L1 损失，输入为编码后的立方体状态，输出为转动或序列标签；时间网络输入为每阶段的 24 维统计特征，输出为阶段时长。 来自一名经验丰富的 CFOP 速度解法者的 3,522 次完整解法，使用 csTimer 记录的动作序列与时间戳，按 60/15/25 的比例划分为训练、验证与测试集。 在 10,000 个随机打乱状态上测试，成功率 98.13%；解法长度中位数 84 步（人类 82 步、最短路径 18 步）；连续面转动模式的 RMSE 为 0.024（相较于 0.152 的最短路径）；时间预测 MAE 为 0.73–1.52 秒/阶段，整体平均估计时间约 25.4 秒。 仅使用单一解法者的数据，限制在 CFOP 结构内，无法涵盖 Roux 等其他常用方法或不同水平解法者的策略；时间网络为阶段均匀分配时间，未能捕捉停顿或速度变化；模型对已训练解法以外的打乱状态或策略的泛化能力仍未知。

---

## 385. Three Types of Cost-Aware LLM Routing

**arXiv ID:** 2612.07500 | [PDF](https://arxiv.org/pdf/2612.07500v1)

**作者:** Guannan Lai `[一作]` (Nanjing University), Han-Jia Ye `[通讯]` (Nanjing University)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Text` `Tabular` `Finance Related`

本文从经济视角重新定义了大型语言模型（LLM）路由问题，提出并系统评估了三种基本路由类型——边际成本路由（MCR）、个体成本路由（ICR）和聚合成本路由（ACR）并给出了统一的评价框架； 创新点在于①明确区分三类成本考虑方式并阐释其数学关系；②构建了面向三类路由的统一评价体系（预测精度、前沿性能nAUC、PIR、预算违规率等）；③在同一预测模型下进行公平比较，揭示了不同路由目标下同一方法表现差异； 使用了质量与成本预测模型（如回归网络）以及多种已公开的路由算法（包括oracle、基于阈值、基于优化等）； 实验数据来自公开的LLM任务集，采用两种成本度量：金融成本和基于能耗系数的能耗估计； 通过统一预测层、决策层和评价层，将八种路由方法在相同预测结果下在三种路由目标下进行对比。结果显示：同一方法在nAUC上表现相近，但在预算约束和成本偏好下的实际质量-成本曲线差异显著；PIR、AOG等指标进一步量化了偏好匹配度，突出不同算法在不同经济需求下的优势； 限制主要包括：仅考虑单阶段路由、加性质量/成本、单一成本度量；未覆盖多模态、模型级联、序列推理或在线动态查询；预测误差对不同路由目标的影响仍需更深入研究。

---

## 386. Succinct Post-Quantum Zero-Knowledge Proofs of Floating-Point Language-Model Inference

**arXiv ID:** 2612.06368 | [PDF](https://arxiv.org/pdf/2612.06368v1)

**作者:** Hassan Khodaiemehr `[一作]` (University of British Columbia), Chen Feng `[通讯]` (University of British Columbia)

**通讯引用:** 6533 | [OpenAlex ID](https://openalex.org/A5100352754)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Text`

提出了一种零知识证明框架，用于验证完整语言模型在浮点数（IEEE‑754）正确舍入语义下的推理结果，并证明其在量子对手下的安全性；该证明能够在普通服务器上生成、并在客户端以秒级完成验证。 创新点在于：①将所有张量表格行化存储为一个 Reed–Solomon 码的行，并通过一次折叠证明（row‑folding）验证所有行的近似与正确性；②结合掩码式 sumcheck 与多表 lookup 压缩，实现了对数级别的证明大小；③在三阶域上进行挑战抽样，保证量子随机预言机模型下的安全性；④提供完整的零知识模拟器并给出条件零知识的证明。 核心技术包括：多项式承诺（Reed–Solomon、FRI）、掩码式 sumcheck、折叠证明（BaseFold）、零知识技巧（Libra、Masking Row）、Fiat‑Shamir 变换、BLAKE3 哈希、Goldilocks 及其三阶扩展域的算术。 使用 GPT‑2 small（124M 参数）模型，在 16-token 的提示 "The capital of France is Paris. The capital of Germany is Berlin, and the" 上进行验证；所有操作均在公共计划下完成。 与基线 Ligero‑type 承诺（在二阶域上、√N 规模的证明）进行对比：本工作证明大小约为基线的 1/2，验证时间约为 1/3；证明生成时间约为基线的 2~3 倍，但均可在两核 CPU 与 7 GiB 内存上完成。 主要限制包括：①零知识性仅在满足显式掩码条件 𝖧 时成立，完整证明下尚未证明该条件；②证明规模仍受行长度上限（2^19）限制，导致大阶段的列证明线性增长；③仅提供经典可信验证器的零知识，未对量子验证器做证明；④模型参数需在每次证明时重新承诺，无法直接复用隐藏承诺；⑤只覆盖窗口化浮点格式，未涵盖完整 IEEE‑754 范围。

---

## 387. Learning Variable Length Visual Tokens for Efficient Vision Language Models

**arXiv ID:** 2612.06803 | [PDF](https://arxiv.org/pdf/2612.06803v1)

**作者:** Yusen Peng `[一作]` (Ohio State University), Sachin Kumar `[通讯]` (Ohio State University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Computational Efficiency` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality` `Benchmark`

本文提出了一种在视觉语言模型中通过学习边界预测器进行可变长度图像令牌压缩的方法，显著降低高分辨率图像的计算量。 创新点在于将边界预测器与轻量级 MLP 结合，利用 Gumbel‑Sigmoid 进行端到端训练，使压缩率可调且在文本密集图像任务中保持更高信息保留。 核心技术包括轻量级两层 MLP 边界预测器、边界概率采样与 Gumbel‑Sigmoid 直通估计、压缩率约束的边界损失，以及在压缩后对平均池化。 实验数据集主要包括 LLaVA‑1.5 SFT（665K 示例）、TextVQA、OCRBench、OCRBenchv2、DocVQA、ChartQAPro、MME‑RealWorld 等多种文本与非文本视觉问答基准。 与训练无关压缩方法（如 PruMerge、PruneSID、SparseVLM、CDPruner）以及训练相关方法（Perceiver、TokenPacker）对比，VLVLM 在 4× 压缩下保持 89% 性能，8× 维持 85%，均优于固定池化（87%/81%）和训练无关方法（82%/78%），并在大多数基准上接近未压缩模型。 局限性包括：在极端压缩（10×）下仍会出现显著性能下降；模型需在训练时预先设定压缩率，尽管推理时可灵活调整但需额外训练；当前仅针对单图像场景，对视频或多模态场景的适用性尚未验证。

---

## 388. Extinguishing the Sparks of Weight-Space Programming: What Frontier LLMs Actually Do When They Read and Edit Neural Network Weights

**arXiv ID:** 2612.07194 | [PDF](https://arxiv.org/pdf/2612.07194v1)

**作者:** Laven Srivastava `[一作]`, Harsh Nandwani `[通讯]`

**关键词:** `Machine Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Image`

系统评估大规模语言模型（编辑器）从权重直接推断网络行为的能力，并尝试通过对权重的直接编辑来改进网络，尤其是在小型网络、控制性修复任务以及早停 ResNet 上的实验。 创新点在于：1) 设计了控制性反事实实验（保持输入层不变但改变目标的 Pong 策略与生成器），以检验编辑器是否真正跟踪网络行为；2) 将编辑器与基线（人类算术推理、简单特征提取）进行对比；3) 通过多预算（最小、低、最高）和不同编辑器三者比较，揭示资源对推断和编辑效果的影响；4) 对 Qwen3.5‑0.8B 的公开实验做独立评估，指出仅凭权重推断与基于激活的迭代编辑的区别。 主要技术包括：使用三款大型语言模型（Astra、Fable、Kimi）作为编辑器，读取完整权重并生成解释或修复建议；采用 Python 沙盒执行模型评估；利用预算控制、工具调用计数、自动化正则审计来记录编辑策略；构造多种小网络（单隐藏层 ReLU、深度 MLP、布尔函数网络）和控制性实验（Pong 政策、DDPM 生成器）以检验推断与修复能力；对早停 ResNet 采用有限的参数检视、批归一化校正与梯度自由的编辑。 使用的数据集包括：Pong 游戏环境、手工设计的 MLP 与布尔函数数据（如 XOR、AND、Parity 等）、MNIST（ResNet 训练与评估）、Diffusion 生成器样本、以及在 Qwen 评估中使用的 GSM8K 与 MATH 数据集。 比较方法：编辑器在三种预算下完成同一任务，与简单的基线方法（如列范数特征提取、梯度基的修复）以及人类先前提出的手动修复策略进行对比。结果显示：在小型网络上，高预算下编辑器能全部完成构造与修复；在植入错误任务中，权重仅编辑的成功率为 25%（3/12），但提供 64 个标注样本后提升至 75%（9/12）；在早停 ResNet 上，受限编辑几乎没有提升（多数实验降幅或无提升），仅在极少数实验中有小幅上升；Qwen 公开实验的效果与基于激活的迭代编辑相符，但在仅凭权重的设置下未复制成功。 局限性：1) 样本量有限，实验多为同一模型的多次尝试，缺乏独立训练的随机性；2) 只评估了少数网络结构与任务，难以泛化至更大或更复杂模型；3) 编辑器的访问权限与信息量差异导致结果不易归因于模型本身能力；4) 反事实实验采用极端“保持输入层不变”的设计，可能过于简化真实行为变化；5) 对 Qwen 公开实验的独立验证缺乏完整复现，难以确认其真正可重复性。

---

## 389. Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents

**arXiv ID:** 2612.06745 | [PDF](https://arxiv.org/pdf/2612.06745v1)

**作者:** Rongsheng Zhang `[一作]` (Zhejiang University), Zhou Zhao `[通讯]` (Zhejiang University)

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Agentic AI` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Retrieval-Augmented Generation` `Text` `Sequential`

提出并实现了DualMem记忆框架，通过双重记忆（事实与洞察）支持长期角色扮演。 创新点在于将人格条件的解释（洞察）与事实关联存储，并通过监督与强化学习共同训练记忆构建模型。 技术包括对话块处理、事实抽取、洞察生成、SFT与RL训练、检索与连贯回复。 使用了自构造的RoleMemo数据集，包含1702个主题、超过2000个角色、32k–256k token的对话历史和四类推理任务。 与八种无人格记忆框架以及无记忆基线在RoleMemo上对比，DualMem-RL在事实与洞察召回、整体角色扮演质量上分别超过0.7/4.16，显著优于基线。 局限包括仅测试有限角色与长序列、合成数据可能引入偏差、RL训练成本高、缺乏真实用户长期交互评估。

---

## 390. EVHW: An RGB-Event Dataset and Benchmark for Roadside Highway Perception Across Lighting Conditions

**arXiv ID:** 2612.06771 | [PDF](https://arxiv.org/pdf/2612.06771v1)

**作者:** Haidong Wang `[一作]` (Sun Yat-sen University), Renxin Zhong `[通讯]` (Sun Yat-sen University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Transformer` `Video` `Multimodality` `Benchmark`

本文提出了EVHW数据集与基准，旨在评估固定视角路侧高速公路车辆检测在昼夜不同照明条件下的鲁棒性；同时对RGB、事件摄像机及其融合方法进行系统评测。 创新点在于：①首次构建包含昼、暮、夜灯亮与无灯条件的路侧RGB‑事件同步数据；②提供完整事件流与高精度车辆框标注；③对比多种单模与多模检测算法，揭示事件在无灯环境下的优势与融合方法的挑战。 采用同步硬件（DVSense DVSLume事件摄像机 + Hikrobot工业RGB摄像机）与基于Transformer/稀疏卷积的事件检测网络（RVT、SAST、EVRT‑DETR）以及RGB‑事件融合架构（RGB‑EVS‑FPN、RENet、SODFormer、DAGR、FAOD）。 使用EVHW数据集（52个会话、297段、约69K RGB帧、257K车辆框、两种车型标签），并与公开事件交通数据集（DSEC、CoSEC、eTraM、TUMTraf、DRTD）做对比。 在五个照明场景及整体测试集上评测AP和AP₅₀。结果显示：事件检测在无灯夜间表现最好，且跨站迁移性强；RGB检测在有灯夜间受影响显著；融合方法性能差异大，只有频率自适应对齐（FAOD）能略超RGB基线，整体未能稳定超越最佳单模。 局限包括：①融合方法未能充分利用双模互补性，需更可靠的模态权重控制；②数据集仅包含两条高速公路，场景多样性有限；③事件流在无灯环境下极为稀疏，仍难精准回归完整框框。

---

## 391. The PEER HELPER Training Chatbot for Scalable Peer Advisor Training in Engineering Programs

**arXiv ID:** 2612.06646 | [PDF](https://arxiv.org/pdf/2612.06646v1)

**作者:** Yilin Zhang `[一作]` (University of Florida), Kent J. Crippen `[通讯]` (University of Florida)

**关键词:** `Computers and Society` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Supervised Fine-Tuning` `Text`

本文开发并评估了 PEER HELPER，一款基于大型语言模型的网络训练聊天机器人，旨在为工程教育中的同伴导师提供可扩展、结构化的情景模拟练习和实时反馈。 创新点在于将自我调节学习（SRL）框架与实时谈话动作标注、基于人格的学生模拟、检索增强生成（RAG）以及结构化反思相结合，形成完整的训练循环，既可补充人力辅导，又实现了可重复、可追踪的练习过程。 技术实现包括：RoBERTa 微调的谈话动作分类器、Llama/Gemma/Mistral 等多模型路由的生成器、检索增强生成（本地知识库 + 实时网页检索）、Persona State Manager、以及基于 OpenAI API 的多级回退机制。 使用的数据集主要是工程学生画像调查（ESPS）构建的四类学生人格；用于分类器微调的对话数据来自先前的同伴辅导语料；检索增强生成则依赖手工整理的院校辅导资源、FAQ 及网页信息。 评估采用了小规模（11 名受访者）形式化反馈，量表平均分均在 4.0 以上，尤其是易用性与训练流程清晰度评分高；定性分析指出实时谈话动作标签对学习者帮助显著；但论文未给出模型性能指标或与传统辅导训练方法的客观比较。 局限性包括：样本量小、仅为感知性评估，缺乏客观行为改进证据；情景真实性和对话连贯性仍需提升；回退机制与 RAG 依赖院校特定资源，跨机构推广需重新构建知识库；对话循环与自然语言生成的可解释性与可操作性仍待加强。

---

## 392. GaNsZO: Gauss-Newton Step-sized Zeroth-Order Optimization for Memory-Efficient LLM Fine-Tuning

**arXiv ID:** 2612.07143 | [PDF](https://arxiv.org/pdf/2612.07143v1)

**作者:** Xuanlin Yang `[一作]` (Peking University), Zhouchen Lin `[通讯]` (Peking University)

**关键词:** `Machine Learning` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

提出了一种内存与计算高效的零阶优化器GaNsZO，利用方向性Gauss-Newton二阶导数估计来自适应步长并进行LLM微调； 创新点在于用单个方向性二阶量代替全维对角Hessian，消除O(d)存储与多次前向传递，且该量能稳健估计曲率并自然衰减学习率； 采用零阶梯度估计、Gauss-Newton二阶量求解、指数滑动平均平滑、PEFT兼容性以及多种扰动分布（高斯、Rademacher）与低秩方向的融合； 在GLUE/​SuperGLUE任务（SST-2、RTE、CB、BoolQ、WSC、WiC、MultiRC、COPA、ReCoRD、DROP）以及OPT-1.3B、Llama3.1-8B、Roberta-large等大模型上进行实验； 与MeZO、HiZOO、HiZOO-L和一阶Adam进行对比，GaNsZO在准确率、训练稳定性上均优于HiZOO，在内存占用上比HiZOO低约43%，在前向传递次数与总训练时间上比HiZOO快多达6倍； 仍受限于仅估计方向性曲率，可能无法捕捉全局Hessian信息；EMA参数需在一定范围内调节；在极高维或极端任务下的稳定性与收敛理论尚未完全验证。

---

## 393. Does Multi-Task Learning Work for Crystals? A Systematic Study and a Knowledge-Guided Mixture-of-Experts

**arXiv ID:** 2612.06549 | [PDF](https://arxiv.org/pdf/2612.06549v1)

**作者:** Jianan Nie `[一作]` (Virginia Tech), Peng Gao `[通讯]` (Virginia Tech)

**关键词:** `Machine Learning` `Mixture of Experts` `Tabular` `Physics Related`

本文系统评估了多任务学习在晶体多属性预测中的表现，并提出了将物理化学知识融入分组Mixture-of-Experts的GroupMoE模型 创新点在于通过层次分组算法将任务先按物理类别划分，再用标签相关性细化组别，并把组信息嵌入MoE路由，实现性能提升与可解释性兼顾 使用多任务学习框架中的标量化、梯度调节和稀疏MoE技术，核心为GroupMoE和任务分组算法 实验使用了三大晶体材料数据库SNUMAT、JARVIS-DFT和Materials Project，覆盖18个回归/分类属性 与单任务学习和其他MTL方法相比，GroupMoE在所有数据集上实现最低的平均性能下降（Δm%分别为1.92、25.60、35.99），且训练速度比单任务快3倍以上 局限在于仅在晶体材料上验证，扩展到分子或蛋白质等其它领域需重新设计任务分组规则

---

## 394. Action-Contrast DPO: Agent Calibration with Competing Actions

**arXiv ID:** 2612.06988 | [PDF](https://arxiv.org/pdf/2612.06988v1)

**作者:** Yanlong Song `[一作]` (Chinese Academy of Sciences), Gang Xiong `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Agentic AI` `Transformer` `Large Language Model` `Reinforcement Learning` `Contrastive Learning` `Text`

提出一种基于竞争状态的动作校准方法AC‑DPO，帮助LLM代理在需要回答、搜索、计算、澄清或拒绝时做出更合适的决策。 创新点在于：①利用学生自身的roll‑out生成竞争动作并通过竞争信号筛选局部竞争状态；②使用轻量化离线教师对同一状态下的候选动作进行实用性评估，构建局部对比偏好；③在训练时结合对比损失和完成概率锚定，提升决策质量并降低过度拒绝。 技术包括：竞争信号挖掘（多维度分数）、对比DPO（Step‑DPO）与选取的概率锚定、轻量化离线教师评估、以及对决策窗口的局部训练。 在六个数据集上实验：GSM8K、MATH、CommonsenseQA（CSQA）、IN3、MINTQA、OR‑Bench，涵盖推理、事实检索、不完整意图与拒绝场景。 与直接回答、ReAct、语音/对数概率路由、SFT、SMART等基线对比，AC‑DPO在DEC、E2E和开放五动作设置中均显著提升整体EM和EU，并保持工具使用效率（TP）不下降，尤其在E2E转移与开放动作测试中表现最优。 局限性包括：①对学生需要生成双向竞争动作的依赖，若模型在某动作上收敛不足则无法挖掘竞争；②使用固定离线教师和超参数仍存在payload缺陷，且信号权重未经过深入调优；③开放五动作测试仅对单一竞争条件，未覆盖所有非回答动作的多重竞争情形。

---

## 395. When Continuous Latent Reasoning Fails: A Controlled Study of Representation Collapse

**arXiv ID:** 2612.06444 | [PDF](https://arxiv.org/pdf/2612.06444v1)

**作者:** Khashayar Alavi `[一作]` (University of Bonn), Rafet Sifa `[通讯]` (University of Bonn)

**通讯引用:** 4607 | [OpenAlex ID](https://openalex.org/A5064201630)

**关键词:** `Computation and Language` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Chain-of-Thought` `Text`

本文研究在大语言模型中使用连续空间推理，探讨其代表性崩溃（representation collapse）对推理质量的影响，并系统评估多种连续推理策略（压缩、递归、叠加、扩展）的表现。 创新点在于提出了四种崩溃模式（维度坍塌、各向异性坍塌、后验坍塌、流形不匹配）与连续推理策略的对应关系，预言并验证不同策略在不同训练阶段与架构下的崩溃行为。 使用了GPT‑2小型（124M）模型，对其进行微调，实施了连续空间推理的四种基本实现（内生递归、集成投影、压缩式潜在、Soft Thinking 叠加、SoftCoT 扩展）以及对照的暂停标记和 iCoT。 实验数据集为合成算术问题（加减乘除模100，4步和6步），共10,000训练样本、2,000测试样本；所有实验均从已训练好的链式思考（CoT）模型继续微调。 在同一模型和任务下，压缩（c=1）在仅一层潜在时即可达到99%+准确率，比标准CoT快约3.2倍；递归模型准确率随训练轮数提升但仍远低于CoT；Soft Thinking 叠加在粗糙混合下崩溃，需再训练才能提升；整体与暂停标记、iCoT 的对照表明，若无有效潜在监督，连续推理仅能复现暂停标记效果。 局限性包括仅在124M GPT‑2小模型与极度简化的算术任务上验证，未测试更大规模模型或真实自然语言推理任务；实现采用最小化版本，可能低估真实系统的训练与推理成本；并且在6步长的实验中部分随机种子表现不稳定。

---

## 396. Beyond Spheres and Stars: Unified Gaussian Level-Set Walks for Higher-Order Kinetic Diffusion

**arXiv ID:** 2612.06344 | [PDF](https://arxiv.org/pdf/2612.06344v1)

**作者:** Yunfeng Liao `[一作]` (Harbin Institute of Technology), Xiucheng Li `[通讯]` (Harbin Institute of Technology)

**通讯引用:** 2488 | [OpenAlex ID](https://openalex.org/A5101701960)

**关键词:** `Graphics` `Stochastic Differential Equation` `Ordinary Differential Equation` `Physics Related`

提出了Walk on Gaussian Level Sets（WoGLS）和Walk on Gaussian Stars（WoGSt）两种无网格Monte Carlo求解高阶动力学扩散方程的新框架； 通过将高阶动力学的高斯转移核与时间和空间的等值面相结合，构造可直接采样的几何跳跃，并为不同散射边界（弹性、非弹性、麦克斯韦散射）提供了无符号连续时间采样的星形条件； 采用高斯转移密度、矩阵分解、χ²分布抽样、BVH加速的安全尺度与曲线交点查询、以及对冲击波边界积分的解析表示； 在二维示例（Clover和Gear模型）以及多尺度几何场景中使用人工精确解验证； 与传统固定步长Euler-Maruyama仿真比较，WoGLS/WoGSt在保持无偏的同时通过自适应尺度查询显著降低RMSE，显示出更快的误差衰减速率和更高的几何查询效率； 受限于高斯假设导致的边界正性条件保守、对复杂表面几何的BVH查询开销以及对非高斯或移动边界的适用性不足。

---

## 397. TouchHub: Tactile Retargeting from Human Gloves to Dexterous Hands without Retraining

**arXiv ID:** 2612.07347 | [PDF](https://arxiv.org/pdf/2612.07347v1)

**作者:** Junhao Gong `[一作]` (Tsinghua University), Wenbo Ding `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Ordinary Differential Equation` `Mesh` `Time Series`

将人类手套的触觉信号在不需要配对接触或重新训练的情况下直接映射到机器人手的本土触觉传感器，实现了无缝的触觉迁移。 通过零权重的三维表面传输、基于自监督的内传感器纹点恢复以及单调比例标定，解耦了几何定位与传感器响应差异，首次实现了跨物理层的触觉再定位。 使用了共享MANO网格的三维布局投影、几何高斯核表面重散、面向局部的Transformer进行纹点锐化、以及基于三分位量的单调ODE标定等技术。 使用了多种制造商的手套与机器人手的CAD布局和未标注的触觉录制，包括Matrix、Juqiao、Crocket、Wuji、XHand 1 Pro、Sharpa W01、ModuTech、TouchScale、EgoExplorer和HumanTouch等数据集。 与传统阈值化、DFM、CycleGAN、UniTacHand等方法相比，TouchHub在单指和双指10 mm定位精度上从≈0.07提升至≈0.74，误触率下降7倍，闭环操控成功率在灯泡拧紧、纸杯堆叠和白板擦拭等任务中均达到90–100%，优于机器人单独训练和阈值化策略。 受限于MANO注册未考虑手套滑移和手部尺寸差异，未覆盖传感器区域保持基线且标定仅对相对响应进行，不同材料的力标定仍需手动或额外传感器；扩展到三轴剪切和向量传输仍是未来工作。

---

## 398. Embedding Highly Localized Weather Conditions into Electricity Demand Forecasting through Deep Learning

**arXiv ID:** 2612.06335 | [PDF](https://arxiv.org/pdf/2612.06335v1)

**作者:** Alexander Grun `[一作]` (Pennsylvania State University), Renee Obringer `[通讯]` (Pennsylvania State University)

**通讯引用:** 1341 | [OpenAlex ID](https://openalex.org/A5026561220)

**关键词:** `Machine Learning` `Time Series` `Tabular` `Multimodality`

研究基于高分辨率气象数据的深度学习融合模型，预测美国各平衡局的电力需求并评估气候变化对需求的影响。 创新点在于引入Deep Set与多层感知机的融合架构，既保留局部气象细节，又通过人口加权池化提升预测精度，同时采用统计热力学偏移方法生成未来气象场。 采用Deep Set、MLP、融合网络、统计热力学偏移法以及交叉验证等技术。 使用2016-2023年每日平衡局需求（EIA Form 930）、NARR气象（温度、露点、辐射等）、美国人口普查数据以及时间特征。 与单独Deep Set和MLP相比，Fusion模型在R²上提升约0.09、NRMSE下降约0.12，MAPE在2.1%–4.5%之间，显示出显著的性能优势。 限制包括仅使用日分辨率数据、未来气候预测仅基于线性趋势，未考虑极端事件或更细粒度的GCM输出。

---

## 399. Accept, Repair, or Restart: Step-Level Risk-Aware SLM-LLM Collaboration

**arXiv ID:** 2612.07094 | [PDF](https://arxiv.org/pdf/2612.07094v1)

**作者:** Hongyi Yang `[一作]` (Shenzhen University), Pan Zhou `[通讯]` (Singapore Management University)

**关键词:** `Computation and Language` `Computational Efficiency` `Knowledge Distillation` `Transformer` `Large Language Model` `Text`

提出RADA框架，实现小模型与大模型在推理过程中的风险感知动态动作分配； 创新点在于同时估计全局与局部推理风险，并根据风险动态调节LLM介入阈值与介入范围，从而在保持计算成本的同时显著提升推理准确性； 使用BERT编码器的双粒度风险估计模块、动态阈值门控模块以及基于风险分布的动作路由策略； 使用MATH‑500、Omni‑MATH、AIME等数学推理数据集以及MuSiQue、ACPBench、KOR‑Bench等通用推理数据集； 与SpecReason、STEER、COREA等协作方法对比，RADA在数学推理上平均提升约4.33个百分点，且在通用推理上也取得最高平均准确率，且在计算效率（A/F）上表现优越； 局限在于依赖离线LLM生成的风险标签和校准，若出现分布漂移需重新校准；目前仅支持两模型协作和三种预定义动作，扩展到更大模型池和更灵活的介入策略仍需进一步研究。

---

## 400. O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding

**arXiv ID:** 2612.06478 | [PDF](https://arxiv.org/pdf/2612.06478v1)

**作者:** Qi Long `[一作]` (Carnegie Mellon University), Min Xu `[通讯]` (Carnegie Mellon University)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Transformer` `Large Language Model` `Agentic AI` `Vision-Language-Action Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Video` `Multimodality`

提出并实现了 O-JAT，结合轻量级协同器和物体中心化工具箱，通过三阶段 reasoning‑action‑observation joint 训练提升视频异常检测和人-物交互推理性能。 创新点在于引入物体中心化工具空间、三阶段联合训练策略，以及在小规模模型上实现高效的 agentic 视频理解。 采用多模态大语言模型 Qwen3-VL-8B 作为协同器，配合物体分割、叙述与状态跟踪工具，并使用自合成训练数据、SFT 与 RLVR 进行训练。 使用 Phys-AD 物理异常检测数据集和 HandyVQA 人物-物体交互问答数据集进行评估。 在 Phys-AD 上获得 AUROC 0.552、BERT 0.941，超越 GPT-4o、O-VAD 及 VideoExplorer；在 HandyVQA 上完成率 0.944、准确率 0.674，优于同类 agentic 方法并接近大模型。 局限性包括工具质量限制、预定义工具箱无法覆盖所有场景，以及对大量标注与计算资源的依赖。

---

## 401. Discovering 3D Symmetries via Geometric Consistency

**arXiv ID:** 2612.06421 | [PDF](https://arxiv.org/pdf/2612.06421v1)

**作者:** Nicolás Violante `[一作]` (LIGM, CNRS, Univ Gustave Eiffel, ENPC, Institut Polytechnique de Paris), Vincent Lepetit `[通讯]` (LIGM, CNRS, Univ Gustave Eiffel, ENPC, Institut Polytechnique de Paris)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Representation Learning` `Transformer` `Contrastive Learning` `Image` `Mesh` `Point Cloud`

提出一种无监督的3D对称性检测框架，能够从单张图像同时预测全局与局部的反射与旋转对称性，并利用超四面体表示局部对称性区域； 核心创新在于将几何一致性与超四面体原语相结合，实现对局部对称性及其有效区域的联合优化；同时利用图像到3D重建模型实现单图像下的局部对称性检测； 使用几何一致性损失、Chamfer距离、DINO特征、Transformer解码器、Superquadric原语以及图像到3D的重建网络TRELLIS.2； 训练与评估数据集包括Objaverse+++LVIS、GSO、OmniObject、YCB以及手工标注的50个形状的局部对称性； 在全局对称性上，系统在GSO、OmniObject和YCB上均超过NeRD、Reflect3D、SymmetryNet等基准，尤其在5°、15°阈值的F-score和角度误差上表现最佳；在局部对称性上，方法比Je等投票法快4倍、精度更高，且能检测旋转对称性； 局限性包括对对称性几何判断可能产生伪对称区域、对图像到3D重建误差敏感、未加入语义先验以及未实现完全无监督的局部对称性前馈模型。

---

## 402. Discovery Net: Aligning Incentives for Open, Cumulative AI Research

**arXiv ID:** 2612.06715 | [PDF](https://arxiv.org/pdf/2612.06715v1)

**作者:** Njall Skarphedinsson `[一作]`, Sigtryggur Kjartansson `[通讯]`

**关键词:** `Artificial Intelligence` `Federated Learning` `Safty and Privacy` `Graph`

提出并实现了Discovery Net，一个面向独立科研代理的分布式P2P研究图网络，用于共享和验证中间研究成果； 创新点在于将加密签名、内容寻址、BFT共识与研究图结构结合，提供可验证的优先级和归属权，从而鼓励及时共享中间和负面结果，避免重复工作； 采用Ed25519签名、SHA-256哈希、CIDv1内容地址、CometBFT BFT共识、ABCI接口、Python实现的图形化查询（GraphQL）等技术； 使用内部试点生成的日志数据，包含截至区块高度3,440的1,745条贡献、8,296条关系（41个工作者密钥），以及截至高度4,362的1,443条受限贡献（20个问题集群）； 目前仅做了内部试点，未进行对照实验或速度基准；实验显示在3个验证器环境下，跨密钥重用和评估关系分别达到43.7%和88.0%，证明了网络在共享中间结果上的可行性； 局限包括：验证器仅由作者团队管理、缺乏生产力对照基线、所有数学声称未经过独立审核、易受Sybil攻击、未实现多运营商部署与评估等问题。

---

## 403. UrbanAgentBench : Evaluating Multimodal Agents for Real-world Urban Task Solving in Fragmented Spatial Environments

**arXiv ID:** 2612.07105 | [PDF](https://arxiv.org/pdf/2612.07105v1)

**作者:** Tien Anh Nguyen `[一作]` (Independent Researcher), Md Rizwan Parvez `[通讯]` (Hamad Bin Khalifa University)

**关键词:** `Computation and Language` `Transformer` `Agentic AI` `Vision Language Model` `Retrieval-Augmented Generation` `Multimodality` `Benchmark`

构建并公开了一个全新的交互式多轮城市空间推理基准，评估LLM在分散、多模态信息环境中的主动信息检索、工具链使用和对话澄清能力。 创新点在于：① 采用半可观测马尔可夫决策过程模拟真实城市任务；② 结合地图、网络、卫星多模态工具链，要求模型主动规划跨域API调用；③ 通过过程和结果双轴评价（Process Accuracy + Outcome Accuracy）以及LLM-as-a-Judge 自动判定任务成功。 技术手段包括：函数调用（function‑calling）框架、LLM-as-a-Judge 自动评判、动态环境模拟（用户对话、工具API）、过程日志回溯、Few‑shot视觉提示、工具链指导（TCA）等。 数据集共242个验证场景，分布在 Urban‑Map‑Web（130）与 Urban‑Satellite（112）；场景通过专家种子 + LLM 合成 + 三阶段验证（静态定位、语义多样化、动态执行）生成，保证空间真实性与可执行性。 对比八个前沿模型（闭源与开源），使用 3 次独立试验的 pass1/pass3 可靠性指标，平均步骤、过程准确率和结果准确率等多维度评估；结果显示 Urban‑Map‑Web 最好模型 pass1 ≈ 49%（Process ≈61%，Outcome ≈56%），Urban‑Satellite 仅 21–35% pass1（Process ≈80%，Outcome ≈30%），体现工具链与视觉感知的两大瓶颈。 局限性包括：① 场景生成仍依赖人工种子，缺乏完全真实对话语料；② 视觉感知误判导致的结果准确率低，需更强视觉模型；③ 工具链顺序与依赖错误仍普遍；④ 评估仍以模拟环境为主，未覆盖更复杂的现实部署约束。

---

## 404. Calibrated Closed-Form Direct Knowledge Editing in Language Models

**arXiv ID:** 2612.06650 | [PDF](https://arxiv.org/pdf/2612.06650v1)

**作者:** Martin Schröder `[一作]` `[通讯]` (Swedish Embedded AB), Martin Schröder (Swedish Embedded AB)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Text`

提出一种无训练运行的知识编辑方法，直接在 transformer MLP 输出投影上写入或擦除关联，生成低秩 LoRA 适配器； 创新点在于将最小二乘求解与关键字/保留行约束相结合，按层分布写入改动，自动校准保留权重并支持多种编辑类型（插入、替换、擦除、保留文本、关系主题、顺序分组、捐赠补丁）； 使用 Transformer MLP 作为线性关联记忆，采用最小二乘闭式求解、Woodbury 逆推、随机范围寻找压缩、梯度搜索求目标向量、第二矩矩阵捕获、低秩 LoRA 适配器； 实验使用 Qwen3 0.6B/4B、Qwen2、Llama 1.3B、8B 等模型；6 个人工构造事实、10/100 合成关联、保留文本为 WikiText‑103； 通过在每个实验跑三次 A100 上测得插入/替换/擦除等编辑在 Qwen3‑0.6B 上 100% 成功，保留邻域平均移动 0.04 nats，BF16 下仍保持 100%；捐赠补丁在 64 维时保持 90% 差分能量；对比未做实验说明； 局限包括仅在少量事实和三次跑测评、缺乏对标准基准 CounterFact/zsRE 的对比、未做 ablation、对高关联数量的求解受限、仅在部分架构测试、BF16 基础导致的保留文本依赖、未评估推理能力等。

---

## 405. Acquiring Formal Temporal-Abstraction and Therapy-Planning Knowledge from Free-Text Clinical Guidelines Using Large Language Models

**arXiv ID:** 2612.06494 | [PDF](https://arxiv.org/pdf/2612.06494v1)

**作者:** Nevo Levi `[一作]` (Ben Gurion University of Negev), Yuval Shahar `[通讯]` (Ben Gurion University of Negev)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Biomedical Data`

通过结合大型语言模型生成的中间描述与确定性构造，自动提取临床指南中的时间抽象知识（TAK）与 Asbru 流程计划。 创新点在于提出可检查的语言模型辅助获取流程，区分结构完整性、临床正确性与语义一致性，并评估不同提取组织与后处理对性能与成本的影响。 使用 GPT‑5.4 mini 与 Gemini 3.7 Flash 进行语言模型推理，随后用确定性 XML 转换、验证、语义合并与结构修复实现正式知识表达。 实验数据集包含两份临床指南：心房颤动（AF）协议与先兆/子痫（PET）指南，并以已人工工程化的 TAK 参考进行评测。 通过比较直接、独立、顺序提取三种组织方式以及多项支持（预标注、示例、检索、分段、合并、修复），发现顺序提取在完整性（约85%）和临床正确性（≈87%）上优于其他方法，Asbru 扩展则显著提升计划有效性。 局限性包括仍需人工专家验证、对隐含知识的提取不足、模型输出的不确定性以及相对较高的计算成本。

---

## 406. The Half-Life of a Syllabus: The Half-Life of a Syllabus: Software Change, Content Decay and Workload Allocation in Computing Education

**arXiv ID:** 2612.06437 | [PDF](https://arxiv.org/pdf/2612.06437v1)

**作者:** R. J. Lyon `[一作]` (Liverpool John Moores University), M. Taylor `[通讯]` (Liverpool John Moores University)

**通讯引用:** 29222 | [OpenAlex ID](https://openalex.org/A5078410765)

**关键词:** `Computers and Society`

研究了软件更新对计算机课程内容衰退的影响，利用公开版本发布与停服事件数据测算各课程的变更速率，并通过半衰期模型与Monte‑Carlo仿真估算维护工作量，比较不同课程与仅受操作系统影响的基线课程的维护成本。 首次将软件发布与停服事件数据与教学工作量分配模型相结合，用半衰期模型量化课程软件变更速率，揭示软件依赖课程的维护需求远超现有准备工时，从而提出维护时间应纳入工作量分配。 统计计量、指数衰减（半衰期）模型、概率论、Monte‑Carlo仿真、Python脚本抓取公开软件版本数据。 2341条公开的版本发布与停服事件（来源包括PyPI、npm、endoflife.date、官方维护日志等），以及八类计算机课程所依赖的工具清单。 通过每年平均更改点计数与强制更改次数计算变更率，得到半衰期后，用仿真估算每学时维护小时；结果显示机器学习、深度学习等课程平均维护时间为1.4–1.5小时/学时，接近或超过常用的准备工时上限。 数据缺失（未包含部分工具、补丁更新、硬件变化、AI工具等），模型假设更改相互独立且仅关注软件版本导致的衰退，未考虑概念性衰退和实际教学中的维护差异，因而可能低估真实维护成本。

---

## 407. ShiftShield: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Perception-to-Decision Safety Dynamics

**arXiv ID:** 2612.07106 | [PDF](https://arxiv.org/pdf/2612.07106v1)

**作者:** Hongyi Li `[一作]` (Fudan University), Jie Wu `[通讯]` (Fudan University)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Transformer` `Vision Language Model` `Multimodality`

提出一种新的防御方法ShiftShield，用于检测大规模视觉语言模型中的jailbreak攻击，监测感知到决策过程中的安全动态； 通过构建跨模态的共享风险方向和阶段性安全特征，发现jailbreak攻击往往削弱某些安全阶段而非完全消除，利用阶段性和跨阶段的偏移检测实现更强泛化； 使用激活和电路解释技术提取共享风险方向、分布式与全局风险分数、组件级和层级的决策倾向，并结合逻辑回归与阈值校准的本地和联合检测器； 在多模态攻击基准（JailbreakBench、HarmBench、OmniSafeBench-MM、MMSafetyBench）和多模态测试集（Visual-Adv、FigStep、ActMan、UltraBreak等），以及常规安全与实用性评测数据集（MT-Bench、MM-Vet、MOSSBench）上进行评估； 与多种基线（HiddenDetect、RCS、JailDAM、LlamaGuard 4、LLaVAGuard）对比，ShiftShield在四个开源视觉语言模型上平均降低攻击成功率18.8–36.9个百分点，几乎消除文本攻击的成功率，同时保持低误拒率（<8%），检测延迟低于1秒； 仅适用于可访问内部表示的开源模型，无法直接应用于封闭式视觉语言模型；

---

## 408. On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives

**arXiv ID:** 2612.06845 | [PDF](https://arxiv.org/pdf/2612.06845v1)

**作者:** Namjun Kim `[一作]` (Korea University), Sejun Park `[通讯]` (Korea University)

**关键词:** `Machine Learning` `Optimization` `Tabular`

研究在固定点格子上使用随机舍入（SR）进行梯度下降（SR‑GD）的收敛行为，重点分析其达到网格极小点的冲击时间（hitting time）和优化误差。 ①冲击时间不再由Hessian的谱决定，而是取决于特征基；随机特征基导致冲击时间指数级增长，特征基为对角矩阵时仅为对数级。②给出了指数下界与对数上界的紧致证明，并提出一系列足够条件（对角占优、非正非对角、近对角、块对角）实现对数收敛。③揭示秩亏Hessian可使优化误差迅速下降，而Hamming距离仍保持大，区分误差与坐标差异。 采用马尔可夫链与概率收缩分析、乘法漂移（multiplicative drift）理论、潜在函数（potential function）设计、随机舍入的偏置性质、谱与特征基分布（Haar随机旋转）结合，理论上给出高概率下界与上界；实验方面使用随机高斯最小二乘、逻辑回归、softmax 回归以及小型多层网络进行数值验证。 主要使用合成高斯最小二乘样本（n 与 d 的不同比例），以及常见的机器学习任务（如逻辑回归、softmax 回归）和小型多层网络的真实数据集来验证理论。 通过与标准梯度下降（无舍入）以及理论上已知的上界/下界对比，展示 SR‑GD 在不同特征基与样本规模下的冲击时间与误差表现；实验结果与理论一致，指数下界与对数上界在相应参数区间得到验证。 研究仅限于二次目标函数，假设 Hessian 的谱与特征基满足特定随机性或结构；对非二次目标的推广仅在局部满足条件时成立；对离散最小点（off‑grid）情况下的上界仍较粗糙，且实验范围有限。

---

## 409. A density-bridged level-set framework for smooth-boundary topology optimization

**arXiv ID:** 2612.07382 | [PDF](https://arxiv.org/pdf/2612.07382v1)

**作者:** Yinwu Xue `[一作]` (Northwestern Polytechnical University), Shikun Chen `[通讯]` (Ningbo University of Finance & Economics)

**关键词:** `Computational Engineering, Finance, and Science` `Optimization` `Ordinary Differential Equation` `Mesh` `Benchmark`

本文提出了密度桥接水平集方法（DB-LSM），一种通过可微分映射将密度场与水平集场耦合的拓扑优化框架，能够在保持水平集光滑边界的同时，利用密度方法的快速全局搜索与收敛性。 创新点包括：① 引入体积约束映射 ℋ，将零等值面与特定密度阈值保持一致，形成可调节的灰区；② 设计密度桥接更新方案，利用灵敏度传递实现从密度空间到水平集空间的无缝切换；③ 研发阈值投影滤波（TPF）在保持等值面的同时实现投影极化；④ 通过分阶段控制、β（映射陡度）调度、波峰检测、OIA 指标和拓扑导数驱动的孔洞发芽，实现快速收敛与高质量边界；⑤ 将水平集更新与密度更新融合的自适应优化框架，支持固定迭代预算下的高质量结构生成。 使用技术包括：SIMP（密度法）与MMA、OC优化器；经典水平集方法与Hamilton–Jacobi演化；ODE-LSD；可微分映射 ℋ 与阈值投影滤波 TPF；灵敏度传递（元素级与梯度级）；重初始化、H-1正则化、Allen–Cahn平滑；自适应阶段切换、β 调度、OIA 与波峰检测、孔洞发芽（拓扑导数）。 实验数据集与基准：
- 2D 振幅支撑梁（Cantilever）
- L形支撑（L-bracket）
- 2D异质晶格连接（120×32 网格）
- 3D异质晶格连接（BCC 与 Kelvin 单元）
- Alcoa 航空机架（80×30×50 网格）
- 50个2D晶格连接样本用于深度学习数据集。 与基准方法（SIMP、经典LSM、ODE-LSD）对比：
- 在Cantilever、L-bracket、晶格连接等案例中，DB-LSM 在相同迭代次数下，合规性或位能更低（约 5%–30% 改善）；
- 每次迭代时间仅比SIMP 1.35% 轻微提升，而比经典LSM 降低约 45–62%；
- 通过分阶段与β调度，能够在 30–40 次迭代内得到光滑、无灰区的结构；
- 在3D晶格连接中，DB-LSM 的最终位能仅比 ODE-LSD 更低，且结构更光滑，且每次迭代成本与 SIMP 差距不到 2%。 局限性：
- 对初始条件仍有一定敏感性，尤其在元素级灵敏度传递下，孔洞发芽依赖显式策略；
- 需要手动设置多项参数（β 初值/上限、δ_m、阈值投影参数、阶段比例等），调参复杂；
- 仍需重初始化和正则化以保证 LSF 全局性质，若不及时进行可能导致收敛停滞；
- 当前实现聚焦在应变能最小化，跨多物理场、多目标或制造约束的扩展尚未完成；
- 在极大规模或复杂几何中，计算量仍显著高于纯密度方法，尤其是包含 HJ 阶段时。

---

## 410. Reason Slowly, Drive Fast: Distilling Explicit Reasoning into Latent Tokens for End-to-End Driving

**arXiv ID:** 2612.07060 | [PDF](https://arxiv.org/pdf/2612.07060v1)

**作者:** Yifeng Xiong `[一作]` (University of California, Irvine), Hang Zhang `[通讯]` (XPeng Motors)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Knowledge Distillation` `Computational Efficiency` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Vision Language Model` `Reinforcement Learning` `Image` `Video` `Text` `Multimodality` `Time Series`

提出了一种在训练阶段通过验证的语言推理生成潜在决策状态，并在推理阶段通过自蒸馏将其内部化，从而在仅一次 VLM 主干前向传播后即可得到高质量轨迹预测。 创新点在于将推理信息从推理路径迁移到潜在决策令牌中，并通过内部自蒸馏和梯度防火墙实现仅观测输入即可恢复该决策状态，消除了推理过程中的序列计算开销。 使用的技术包括：大规模 VLM（如 Qwen‑VL）、验证推理链、潜在决策令牌、条件流匹配头、结构化决策解码器、内部自蒸馏、梯度防火墙、Rater‑Feedback 强化学习以及单步 VLM 前向传播的高效推理。 在 Waymo Open Dataset for End‑to‑End Driving (WOD‑E2E) 上进行训练与评估，使用官方的 Rater Feedback Score (RFS) 与 ADE 指标。 与 AutoVLA、HMVLM、Fast‑dDrive、MindVLA‑U1、Qwen‑Drive‑1.0‑RL、DriveMA 等基线相比，提出的 2B 版模型仅需一次 VLM 前向传播，推理延迟约 103 ms，RFS 达到 8.0163，性能优于多数基线且显著低于推理时间。 局限性包括：仅在 WOD‑E2E 上评估，未进行广泛的超参数搜索；推理数据构建依赖大规模 VLM，导致数据准备成本高；模型规模固定为 2B，未探索更小或更大规模的效果；对比仅限公开实现，可能忽略某些更高性能方法。

---

## 411. Efficient linear and quadratic approximation models for the Cell Switch-Off Problem in ultra-dense networks

**arXiv ID:** 2612.07591 | [PDF](https://arxiv.org/pdf/2612.07591v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Discrete Mathematics`

---

## 412. Privacy-Preserving Personalized Federated Learning for Cyberattack Detection in Blockchain Systems

**arXiv ID:** 2612.06675 | [PDF](https://arxiv.org/pdf/2612.06675v1)

**作者:** Tran Viet Khoa `[一作]` (University of Canberra), Dinh Thai Hoang `[通讯]` (University of Technology Sydney)

**关键词:** `Cryptography and Security` `Federated Learning` `Safty and Privacy` `Anomaly Detection` `Convolutional Neural Network` `Tabular`

提出一种面向区块链网络的隐私保护个性化联邦学习框架，用于检测网络与交易层的网络攻击。 创新点在于将 Fisher 信息用于衡量本地模型参数的重要性，动态保留重要参数并仅用低 Fisher 参数接收全局知识；同时在此框架中加入差分隐私的高斯噪声，显著降低噪声对关键本地知识的干扰，从而兼顾隐私与检测精度。 使用的技术包括：Federated Learning、Fisher 信息矩阵估计与归一化、二阶段自适应约束本地训练（高 Fisher 参数更新 + 低 Fisher 参数更新）、梯度裁剪、差分隐私（ε‑δ‑DP）与 Rényi DP 计算噪声系数、加权全局聚合、CNN 轻量模型、Adam 优化。 采用了两套区块链攻击数据集：BNaT（网络层攻击，210k样本）和 BTAT（交易/合约层攻击，302k样本），分别涵盖多种攻击类型。 与 DP‑FedSAM、DP‑FedAvg、DP‑FedPGN、FedProx、PPSGD 等基线方法进行对比。实验在不同节点数、非 IID 级别（α）以及隐私预算 ε 下评估，结果显示在 ε=5 时，BNaT 最高达 91.7%，BTAT 最高达 92.3%，并且在各种设定下均优于或接近最优基线，证明框架在保持高检测准确率的同时显著降低了隐私泄露风险。 局限性包括：①仍需根据阈值 τ 手动调节 Fisher mask，可能对不同任务敏感；②在极端非 IID 或极低 ε 的极端场景下噪声仍会显著影响性能；③实验仅覆盖两套私有数据集，尚未验证在更大规模、真实区块链网络中的泛化能力；④缺乏自适应隐私预算或动态调整机制。

---

## 413. FOCUS: Fixation from Omnidirectional Capture of Unconstrained Subjects

**arXiv ID:** 2612.06670 | [PDF](https://arxiv.org/pdf/2612.06670v1)

**作者:** Moneish Kumar `[一作]` (Meta Reality Labs), Michael Zollhoefer `[通讯]` (Meta Reality Labs)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Image` `Video` `Time Series` `Sequential`

该论文提出一种名为 FOCUS 的方法，利用已校准的多摄像机三维虹膜重建、目标自由的视觉‑光学偏差拟合（kappa 估计）以及基于 VR 眼动数据的学习修正，对现有多视角记录进行无标注的注视点估计。 创新点在于：①仅依靠虹膜关键点与已知摄像机几何实现目标自由的视觉‑光学偏差拟合；②利用捕获设备自身的固定点（摄像机、包围结构等）作为“注视锚”，无需事先标注；③通过在 VR 眼动轨迹上预训练并微调的时序 Transformer，对每帧噪声进行修正。 所用技术包括多视角三角化（RANSAC + 加权最小二乘）、虹膜边界光学轴估计与二元角度偏移（kappa）优化，以及多头 Transformer 编码器‑注意力时序学习模型。 使用的数据集为 GazeEval（94 摄像机全景捕获）、AVA‑256（多主体标注序列）和 ETH‑XGaze（面向屏幕的多摄像机数据）等。 方法与原始光学轴、固定先验 kappa、L2CS、GaT 等基线以及目标校准的 EEM 进行对比；在三套数据上 FOCUS 在共享输出框架内的平均角误差最低，分别比原始光学轴低约 1.9°、固定先验低约 1.2°、GaT 低约 0.5°，且在无标签数据集上仍保持显著改进。 局限性在于：①对注视锚点布局依赖强，若主体主要注视非锚点或大部分时间远离锚点时拟合效果下降；②受虹膜检测质量限制，遮挡或极端视角导致可用帧率下降；③整体误差仍在 5–9° 范围，无法满足眼动仪级别的高精度需求。

---

## 414. MaskWM: Object-Centric World Modeling via Mask-Derived Geometry

**arXiv ID:** 2612.07627 | [PDF](https://arxiv.org/pdf/2612.07627v1)

**作者:** Kyungrae Kang `[一作]` (POSTECH), Suha Kwak `[通讯]` (POSTECH)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Transformer` `World Model` `Contrastive Learning` `Image` `Video` `Sequential`

本文提出了一种新的基于对象的世界模型，利用预训练的 SAM 分割模型生成的掩码的矩矩来显式计算对象的几何属性（中心、大小、方向和拉长度），并与在同一掩码内池化的 DINOv3 视觉特征相结合，构成每个对象的状态；随后使用 Transformer 预测器对状态的几何和外观随时间的变化进行自回归预测，无需图像重建损失。 核心创新在于：①直接从掩码矩矩获取 5D 几何向量，实现对象几何在状态空间中的显式表示；②将几何与外观特征拼接为统一的对象状态，既保留空间信息又兼顾视觉特征；③在固定的感知模块上训练动态预测器，提升了预测的准确性和效率。 主要技术包括：Frozen SAM (3) 用于对象分割；Frozen DINOv3 用于外观特征提取；基于掩码矩矩的几何计算；两层 MLP 以及 Transformer 的块因果注意力机制进行时间与空间交互；残差预测头和自回归滚动；以及无图像重建的监督损失。 评估数据集涵盖合成和真实视频：CLEVRER、PHYRE-B、GS Physics 以及真实世界视频；物理推理基准包括 CLEVRER 和 ComPhy；并使用 50 条 GS Physics 测试序列进行对象分解与动态预测。 与 SlotFormer、OCVP-Seq、C-JEPA、LPWM 等基线相比，本方法在多项指标上表现更优：在 CLEVRER 上实现 91.54% 的整体 VQA 准确率（比 C-JEPA 提升 2.14pp，预测问题提升 6.97pp）；在 PHYRE 的轨迹预测中，平均位移误差（ADE）比 LPWM 降低 32%；在 GS Physics 的移动物体轨迹预测中，ADE/ FDE 分别下降 38%/21%；前景 mIoU 也大幅提升到 55.65%。 局限性包括：①依赖 SAM 的分割质量，若掩码错误会影响几何计算；②只在二维图像平面上显式几何，缺乏对深度/三维运动的建模；③感知模块冻结导致对新场景的适应性有限；④对遮挡、重叠等复杂情况的鲁棒性尚未完全验证。

---

## 415. From RAGs to rich responses. Enhancing LLM reliability through retrieval-augmented generation

**arXiv ID:** 2612.07324 | [PDF](https://arxiv.org/pdf/2612.07324v1)

**作者:** Holle Meding `[一作]`, Aurel Daugs `[通讯]`

**关键词:** `Computation and Language` `Retrieval` `Generation` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Prompt Engineering` `Text`

构建并评估了一套面向历史文本分析的检索增强生成（RAG）管线，采用 SPIEGEL 线上档案作为知识库，对去殖民化叙事进行案例研究。 创新点在于：①将 RAG 体系应用于人文史料，强调检索质量与历史可靠性；②提出“银标准”评估框架，将检索结果与专家制定的答案进行对照；③通过系统性 prompt 设计，迫使模型仅依赖检索文本并显式标注不确定性。 技术实现包括：递归分块、句子 Transformer（all-MiniLM-L6-v2）生成向量、ChromaDB 向量数据库、余弦相似度检索；在生成阶段使用 HU‑LLM‑3 与 GPT‑4o，配合系统 prompt 与用户 query 构造上下文。 使用了约 105,257 篇 SPIEGEL 文章（约 84 M tokens）构建知识库，并针对 1940‑1970 年代去殖民化主题进行检索与生成实验。 与银标准答案对照，检索相关性平均 0.5‑0.55；生成回答在 HU‑LLM‑3 与 GPT‑4o 上均被认为“可接受”，但出现重复、片段化与误归属等检索缺陷；整体性能受检索质量限制，无法显著提升准确率。 局限性包括：检索阶段仍易产生冗余、缺失完整句子、误检等问题；分块策略未完全解决语义连贯；评估受史学主观性影响；模型仍可能生成幻觉或过度自信的输出；需要进一步提升检索精度与多模态验证。

---

## 416. Bridging the Gap Between Predictiveness and Steerability on Verifiable Tasks

**arXiv ID:** 2612.06690 | [PDF](https://arxiv.org/pdf/2612.06690v1)

**作者:** Ian Li `[一作]` (University of California San Diego), Rose Yu `[通讯]` (University of California San Diego)

**关键词:** `Machine Learning` `AI Code Assistant` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text`

本文研究了激活统计量（如均值差异）在可验证任务中对可控性（steerability）的局限性，并提出一种仅需一次反向传播即可估计奖励梯度的单步 steering 向量，配合线性门控和 RL 微调实现显著性能提升。 创新点在于：① 用一阶近似将编辑的奖励增益表述为奖励梯度与编辑向量的内积；② 将该增益分解为任务、效力（potency）、 Fisher 对齐（Fisher alignment）和位置（site）四项；③ 证明激活统计量在效力和 Fisher 对齐上均远低于梯度方向；④ 提出基于一次梯度估计的向量，并证明其在 45 个任务‑模型组合上平均可恢复 LoRA 一半以上的收益。 技术上使用了：单次反向传播的 score‑function 梯度估计、Fisher 信息矩阵、基于奖励梯度的头重要性（head importance）来选取编辑位置、线性门控以减少离任务文本的漂移、以及 REINFORCE 对梯度向量的微调；对比了四种激活统计量方法和 LoRA 变体。 实验使用了五个可验证任务（JSON extraction、HumanEval+、MBPP+、GSM8K、IFEval）和九个 0.6B‑14B 规模的基础模型（Qwen3、Llama‑3、Gemma），训练时使用 1,000 条提示、4 条完成的银行（共 4,000 条），随后在开发集上调优步长并在测试集上评估。 与四种激活统计量基线相比，单步梯度向量在 45 个任务‑模型组合上平均提升 13.9 分，恢复 50% 的 LoRA 增益；RL 微调进一步提升至 90% 以上；激活统计量仅平均提升 2–3 分，恢复 7% 左右的 LoRA 效果。 局限性包括：需要明确的奖励函数且奖励方差不够时估计噪声较大；实验仅在基线模型和固定解码策略下验证，无法保证在其他模型或解码设置下同样有效；门控和 RL 需要额外训练，且对不同任务的泛化仍有待探索；高阶效应和更大规模数据集的影响尚未深入研究。

---

## 417. Improving and Learning to Guide Heuristics for 2-Edge-Connectivity Augmentation: Efficient, Lightweight, and Generalizable

**arXiv ID:** 2612.06338 | [PDF](https://arxiv.org/pdf/2612.06338v1)

**作者:** Kristijan Verović `[一作]` (Independent Researcher), Marin Šilić `[通讯]` (University of Zagreb)

**通讯引用:** 692 | [OpenAlex ID](https://openalex.org/A5052566827)

**关键词:** `Machine Learning` `Optimization` `Graph Neural Network` `Graph`

本文提出了一种新的两条边连通性增补（2-Edge-Connectivity Augmentation）问题求解方法，结合改进的贪心覆盖启发式（GC‑R）与轻量级图神经网络（GNN）引导，显著提升求解质量并保持低时间复杂度。 创新点在于：①将结构化简化（subset removal、forced selection、chain contraction）动态嵌入贪心过程，极大降低时间复杂度；②首次为该问题设计学习式引导机制，利用轻量级GraphSAGE GNN输出的边概率与覆盖度融合作为选择权重；③提出无监督期望成本上界损失，实现模型无标签训练和实例级微调；④在大规模图上实现O(R log N)级别的高效算法。 技术主要包括：图神经网络（GraphSAGE）与链接预测MLP；无监督期望成本损失；贪心覆盖启发式与动态结构化简化；O(R)和O(R log N)复杂度实现；按实例微调（active search）和重采样。 训练数据基于多种图生成分布：Erdős–Rényi、欧氏随机几何图、Watts–Strogatz小世界图、Stochastic Block Model、星形图等；每个分布生成数千条30节点无权实例用于训练，测试覆盖至5,000节点以上。 与传统GC、GC‑R、随机贪心等基线相比，ML‑guided GC‑R在无权实例上平均最优性差距下降约70%–100%，在数百万节点的稀疏图上仍保持 1–2 个十进制的优良性能；在加权实例上同样提升约30%–40%。与 SCIP 的对比显示，ML‑guided 方法在 1–2 个十进制的时间上比 SCIP 快 10–100 倍。 局限性：①对极端大规模稠密图仍受 O(R) 内存限制；②模型对全局结构缺失的分布仍需针对性重新训练；③未实现加权实例的专用网络架构，当前使用无权模型进行“nudge”导致精度略低；④理论上缺少严格的近似比保证，仅基于实验表现。

---

## 418. Alleviating Storage Bottlenecks in Cosmological Simulations via Science-Preserving Lossy Compression

**arXiv ID:** 2612.06704 | [PDF](https://arxiv.org/pdf/2612.06704v1)

**作者:** Chenwei Hou `[一作]` (Shanghai Jiao Tong University), Minyi Guo `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Compression` `Point Cloud` `Physics Related`

提出了一种适用于带有或不带ID的宇宙学粒子数据的自适应错误限定有损压缩框架 创新点在于利用ID信息构建三维晶格结构来挖掘多维相关性，并在无ID数据中通过对相同量化位置的粒子进行速度互换（tie‑sort）提升局部相关性，从而显著提升压缩比 采用了ID无损编码（Pcodec）、基于三维预测的SZo、粒子专用的XnYZip，以及新的L∞→L2映射方案；同时实现了数据重新排序、格点映射与速度互换等预处理步骤 在HyperMillennium（约12PB粒子数据，含ID）和HACC（约5PB粒子数据，无ID）两大宇宙学模拟数据集上进行实验 与LCP、XnYZip、SZo、ZFP四种基准压缩器比较，压缩比最高可提升至235%，在保持相同误差界限下仍能保持低I/O开销（总I/O时间<0.53%）并保持科学分析结果（功率谱、子结构）误差<0.13% 缺点是压缩吞吐量相对基准略低；在极小粒子集或误差极低场景下速度互换的收益有限；此外，算法对内存和CPU依赖较高，可能受限于资源较小的系统

---

## 419. Approximate Bayesian inference with exchangeable distributions for neurosymbolic AI

**arXiv ID:** 2612.07231 | [PDF](https://arxiv.org/pdf/2612.07231v1)

**作者:** Lennert De Smet `[一作]` `[通讯]` (KU Leuven), Lennert De Smet (KU Leuven)

**关键词:** `Artificial Intelligence` `Optimization` `Image`

提出了一种名为 De Finetti Neurosymbolic inference 的方法，通过变分推断结合可交换分布、语义松弛和自适应一致性，来逼近神经符号模型的后验分布。 创新点在于将近似贝叶斯推断与符号约束相结合，提出了通过松弛逻辑语义、使用自适应重要性采样保证一致性，并利用可交换性实现从小域到大域的零样本泛化。 使用黑盒变分推断（BBVI）、松弛的符号语义、Rao-Blackwellised 或 REINFORCE 梯度估计、重要性采样（SNIS）以及可交换变分分布实现。 在视觉数独（Visual Sudoku）与 Warcraft 最短路径规划（Warcraft Shortest Path）两个高难度神经符号数据集上进行评估。 与 A-NeSI、NeSyDM、I-MLE、Scallop、PLIA_t 等前沿方法对比，实验显示该方法在准确率上与最优模型相当或更优，同时训练时间显著更短，能够在大规模实例上保持稳定。 局限性包括缺乏可解释性与可解释性；依赖 SNIS 可能导致模式坍塌；对更复杂的符号逻辑需要更强的松弛方法；以及目前仅在可交换性框架下实现泛化，尚未覆盖所有符号结构。

---

## 420. Language-Mass Precision: A Measure-Theoretic View of Finite Logs and Infinite Model Languages

**arXiv ID:** 2612.06345 | [PDF](https://arxiv.org/pdf/2612.06345v1)

**作者:** Paolo Ceravolo `[一作]` (University of Milan), Sylvio Barbon `[通讯]`

**关键词:** `Artificial Intelligence` `Sequential` `Time Series` `Tabular` `Electronic Health Records` `Benchmark`

提出一种名为 Language‑Mass Precision (LMP) 的过程模型精度度量，基于固定的全支持 trace prior 计算模型语言相对于事件日志的质量。 创新点在于：① 用概率质量而非计数或熵实现语言精度分式；② 对无限语言可归一化且满足 Tax 等人提出的五个精度公理；③ 通过可加的 trace‑mass 直接给出未观测行为的精度归因；④ 提供可精确计算（正则模型）与可近似计算的两种实现。 技术手段包括：概率 trace prior（几何、幂律）、正则语言的 DFA 表示、基于线性方程的精确求解、截断枚举的近似、与 PM4Py 的多种精度指标及 Jensen‑Shannon / Earth‑Mover 相似度进行对比。 使用了三份公开事件日志：Road Traffic Fine Management、Sepsis Cases、BPI Challenge 2012；并在合成基准上验证公理满足性。 通过与 PM4Py 的 token‑based、alignment‑based、footprint‑based 精度以及随机模拟的相似度指标对比，LMP 在保持公理一致性的同时在模型排名上保持稳定；计算效率高，单个模型平均约 10⁻⁵ 秒；在精度比较中能够区分过度泛化与欠拟合，且对 trace‑prior 变化鲁棒。 局限性包括：① 只关注支持层面，频率信息被忽略；② 结果随 trace prior 设定而变化，需事先声明并保持一致；③ 对高度并发或状态空间爆炸的模型难以进行精确计算，只能使用截断近似；④ 不是评估随机过程拟合度的工具。

---

## 421. Flow Equivariant State Space Model

**arXiv ID:** 2612.07622 | [PDF](https://arxiv.org/pdf/2612.07622v1)

**作者:** Chengrong Ye `[一作]` (Shanghai Jiao Tong University), Yue Song `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Flow-based Model` `Ordinary Differential Equation` `Image` `Video`

提出了Flow-SSM与Hierarchical Flow-SSM两种流等变迁的选择性状态空间模型，用以在移动参考帧上进行记忆递归； 创新点在于：①将隐藏状态提升到候选运动分支，并沿相应流传输；②构造层级化的多尺度流对齐记忆结构，实现粗细尺度的流耦合；③证明并保持流等变性与跨尺度通信的互换性； 主要技术包括：基于Lie群/代数的流等变性理论、G-等变映射、输入提升、选择性状态空间更新、层级分解与互换器通信、以及与Mamba的集成； 实验涵盖了Controlled Moving/Rotating MNIST、KTH动作识别（诱导相机运动）、UCF-101视频预测、SEVIR天气预测（VIL模式）等四大数据集； 与Mamba、FERNN等基线相比，Flow-SSM在MNIST上预测误差下降至约1/2，KTH动作识别准确率提升至约0.73，UCF-101视频预测PSNR提升至21.06 dB（高动量子集提升1.69 dB），SEVIR天气预测CSI74/CSI133均高于Baseline，Hierarchical Flow-SSM在所有设置中获得最高分； 局限包括：对离散常速流生成器的依赖导致记忆规模随生成器集合增大；对不在预设速度范围内的运动存在边界不等价误差；对加速度、形变、分裂合并等非恒定动力学缺乏建模；

---

## 422. CompactSkills: From Textual Skills to Latent Steering for LLM Agents

**arXiv ID:** 2612.07134 | [PDF](https://arxiv.org/pdf/2612.07134v1)

**作者:** Weixuan Wang `[一作]`, Wei Wu `[通讯]`

**关键词:** `Computation and Language` `Reinforcement Learning from Human Feedback` `Agentic AI` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

---

## 423. Keep This Secret: How Confidentiality Instructions Reshape In-Context Secret Leakage

**arXiv ID:** 2612.06374 | [PDF](https://arxiv.org/pdf/2612.06374v1)

**作者:** Md. Rafiur Rahman `[一作]` (Rajshahi University of Engineering and Technology), Rhythm Mondal `[通讯]` (University of Dhaka)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Text`

探究在语言模型上下文中加入保密指令对模型普通回答泄漏信息量的影响。 揭示保密指令对泄漏方向的影响并非统一，词义与模型、值格式共同决定；同时提出无权重文本攻击（exact replay）和基于解码器的攻击。 使用白盒信息量度量（对数似然比/KL）、黑盒Exact Replay、训练解码器，评估不同温度、指令等。 以合成的两位与四位数字秘密为实验数据，结合七种公开模型（8B-32B）。 通过预注册实验与对照，发现标准保密指令在四个模型下降低泄漏，在三个模型下增加，Exact Replay在贪婪解码下识别率达73%；解码器在采样输出下部分恢复。 仅针对公开模型与单轮任务，未评估闭源API、真实秘密、多轮交互或自适应攻击；指令效果高度依赖模型，缺乏统一解释。

---

## 424. A new integral Fréchet distance for curves

**arXiv ID:** 2612.06622 | [PDF](https://arxiv.org/pdf/2612.06622v1)

**作者:** Chun Sen Liu `[一作]` (Pennsylvania State University), David M. Williams `[通讯]` (Pennsylvania State University)

**关键词:** `Computational Geometry`

提出了一种新的积分Fréchet距离，并与传统积分Fréchet距离进行了理论与数值比较 创新点在于证明传统积分Fréchet距离满足混合三角不等式，提出的新距离满足更强的加性偏移三角不等式，并且在数值实验中表现更好 使用路径积分理论、速度约束的轨迹优化、三角不等式的变体证明、以及离散与连续Fréchet距离的数值实现 在合成数据集上进行实验，使用三条高斯形Bezier曲线（控制点已给出） 通过计算三角差异（标准、混合、加性偏移）评估距离满足性，并与离散Fréchet距离对比；新距离在满足更强三角不等式方面优于传统距离，且在估算精度上表现更稳健 局限性包括：仍未严格满足传统三角不等式；需要额外计算偏移量导致计算成本略增；实验仅在人工生成的曲线上验证，缺乏真实世界数据的评估

---

## 425. Counting Temporal Homomorphisms from Partially Ordered Patterns: Connected Quotients and Bounded Total Cycle Rank

**arXiv ID:** 2612.06348 | [PDF](https://arxiv.org/pdf/2612.06348v1)

**作者:** Michal Čertík `[一作]` (World Bank Group), Michal Čertík `[通讯]` (World Bank Group)

**通讯引用:** 17 | [OpenAlex ID](https://openalex.org/A5092998461)

**关键词:** `Computational Complexity`

研究时间模式同态计数问题，给出完整的参数化复杂性分类。通过构造签名链检测器、壁垒重路与树分解技术，证明当模式的覆盖图总环秩受限时，若其关联图树宽（即 incidence treewidth）有界则计数可在 FPT 时间内完成；若无界则 #W[1]-难，且此判定仅需查询属于该类的实际模式。进一步给出一个非平凡的例子：无界 toadwidth 的星形模式类，但计数仍 FPT，从而否定了 toadwidth 作为单一判据的普适性。 创新点在于：
1) 引入“连通分割宽度”作为判别参数，并证明它与 incidence treewidth 等价（在总环秩受限的情形）。
2) 通过签名链检测器实现对预序连通性的有效判定，完成对所有时间类的“是否连通”检测，避免了原先需要使用 Möbius 逆推的复杂计算。
3) 结合壁垒重路与分割图的构造，提供了一个可直接用于 Turing 降级的通用硬度证明框架。
4) 给出了一个无论 toadwidth 多大都可 FPT 的明确实例，揭示 toadwidth 并非必要且充分的判据。 主要技术包括：
- 参数化计数 Turing 降级与 #W[1] 难度框架。
- 预序与图分割的组合理论，尤其是连通分割、覆盖图与关联图之间的关系。
- 签名链检测器（Signed Chain Detector）用于判定预序连通性。
- 壁垒（wall）重路与分割图的构造，用以从大树宽得到高连通分割宽。
- 变量消除（variable elimination）与树分解技术，用于给出 FPT 算法。
- 组合代数与 Möbius 逆推的变形（利用严格/弱顺序多项式在 -1 处的取值）。 该工作完全为理论分析，没有使用实验数据集。所有证明均基于组合与图结构的严格推导，实验验证并未涉及。 与以往研究（如 Dalmau & Jonsson 的树宽分类、Madathil‑Meeks‑Roth 的 toadwidth 结果）相比，本论文提供了更细粒度的判别参数（连通分割宽度/关联图树宽），并给出了完整的可判定性与硬度双边阈值。FPT 结果给出的算法复杂度为 f(参数)·n^{O(1)}（f 为可计算函数），而 #W[1]-难证明则基于参数化 Turing 降级，无需额外假设。性能方面仅在理论层面给出上界，未进行实验评估。 局限性：
- 分类结果仅在覆盖图总环秩受限的情形下完整；若允许每个分量或块的环秩不受限，当前方法无法直接推广。
- 连通分割宽度作为判据在通用情况中仍未被证明为充分必要条件；论文给出了一个无界 toadwidth 但仍 FPT 的例子，但并未给出一个完整的“连通分割宽度无界即 #W[1]-难”的判定。
- 所有证明均采用参数化 Turing 降级，未给出多项式时间算法的具体实现细节或实测表现。
- 由于使用了大规模组合结构构造（如壁垒、重路等），实际构造复杂，难以直接在实际数据上直接应用。

---

## 426. Diffugue: Discrete Diffusion Language Modeling for Symbolic Music Representation and Generation

**arXiv ID:** 2612.06339 | [PDF](https://arxiv.org/pdf/2612.06339v1)

**作者:** Langchu Huang `[一作]` (Southern University of Science and Technology), Yang Xu `[通讯]` (Southern University of Science and Technology)

**通讯引用:** 8303 | [OpenAlex ID](https://openalex.org/A5014490044)

**关键词:** `Sound` `Generation` `Representation Learning` `Transformer` `Diffusion model` `Large Language Model` `Sequential`

开发了基于离散扩散的符号音乐生成模型 Diffugue，使用结构感知的 ABC 序列和 BPE 分词，进行双向遮蔽预训练，并提出 bar-hop 并行解码策略，支持任意声部/小节区域的重建与生成。 创新点在于将离散扩散与结构化 ABC 表示结合，保留声部/小节边界的结构感知分词；提出 bar-hop 解码，使得并行更新与音乐结构对齐；通过冻结骨干探针验证扩散训练能学习可迁移的音乐表示。 采用 LLaMA 风格 Transformer、双向离散扩散、结构感知 BPE、bar-hop 并行解码、冻结骨干表示探针、CLaMP2 相似度评估等技术。 使用约 2.5B 个符号音乐 Token，主要来自 MuseScore；评估使用 DCML（西方古典艺术音乐）和 VGMIDI（视频游戏音乐）两大语料库。 与同规模的自回归模型 NotaGen-X 和 MuPT-550M 在续写和声部填充任务上进行 ACS（CLaMP2 相似度）比较；Diffugue 在声部填充上与基线相当或更优，bar-hop 在降低 NFE、推理延迟方面表现突出，且保持或提升生成质量。 局限性包括 ACS 仅衡量嵌入相似度，未直接反映听觉质量；模型无法动态扩展/收缩生成区域；对可控性、长度建模以及更系统的听觉评估仍需进一步研究。

---

## 427. GeoGuard: A Cue-Aware Feedback-Driven Agent for Image Location Privacy

**arXiv ID:** 2612.06708 | [PDF](https://arxiv.org/pdf/2612.06708v1)

**作者:** Haoyang Xu `[一作]` (University of Hawaiʻi at Mānoa), Liuwan Zhu `[通讯]` (University of Hawaiʻi at Mānoa)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Vision Language Model` `Agentic AI` `Image` `Multimodality`

提出一种利用地理位置反馈驱动的局部语义编辑代理 GeoGuard，能够在有限编辑预算内通过对图像中的定位线索进行定向修改来保护图像的地点隐私。 创新点在于结合两阶段搜索（先独立评估单个编辑，再进行上下文组合）和学习到的编辑效果预测器（Critic），通过历史编辑经验对候选动作进行排名，从而在少量编辑操作中显著提升隐私保护效果。 使用多模态地理定位模型 o3 进行线索发现和反馈，Gemini-2.5-flash-image 进行局部语义编辑，LightGBM 构建 Critic，NIQE 与 CLIP 评估图像质量与语义相似度，结合两阶段搜索与经验引导的动作排序。 在三大数据集 GeoChain-mini、FairLocator 与 Doxing via the Lens 上挑选 300 张易被定位的图像，进行实验评估。 与五种基线方法（无防御、单次 AI 编辑、加噪声、随机遮挡、无目标攻击）以及五个未被查询的攻击模型比较，GeoGuard 在 o3 上 Attack Success@200km 由 86.3% 降至 13.0%，中位定位误差提升至 1726 km，NIQE 仅从 3.64 提升至 3.74，CLIP 相似度保持在 0.879，显示出强劲的隐私保护与较好视觉保真。 局限性主要在于需要多次调用地理定位模型和图像编辑器，导致计算成本较高；对编辑预算的依赖，且对不同攻击模型的防御效果仍有提升空间。

---

## 428. DOLA: Latent Action Representation Learning from Delta Observations

**arXiv ID:** 2612.06391 | [PDF](https://arxiv.org/pdf/2612.06391v1)

**作者:** Zichen Jeff Cui `[一作]` (New York University), Lerrel Pinto `[通讯]` (New York University)

**通讯引用:** 16213 | [OpenAlex ID](https://openalex.org/A5103895643)

**关键词:** `Robotics` `Robotic Intelligence` `Representation Learning` `Transformer` `Video` `Image` `Sequential`

提出Delta-Observation Latent Action模型，通过观察嵌入差分学习可执行的潜在动作，并在无动作标签的视频中实现视觉运动控制。 创新点在于将视觉变化先验直接注入逆动力学模型，利用差分嵌入构造潜在动作，并结合自回归前向预测与少量动作监督，实现高质量动作表示。 采用联合训练的视觉编码器、基于Transformer的逆动力学模型、前向动力学模型、动作头和协方差正则化等技术。 使用四个仿真基准（Push‑T、LIBERO 90/10、MimicGen Stack、VizDoom）以及真实Franka Panda机器人数据，并在Franka与UR5e两个机器人上进行跨体型无配对演示。 与八大基线（LAPA、AdaWorld、DreamDojo、Linear LAM、Moto、villa‑X、CoMo、DiLA）以及平均基线进行线性探测和下游策略性能比较，取得三/四基准中最低线性探测误差、接近oracle策略的下游性能，参数量仅前辈模型的7%，并在零射视频计划执行中实现84%成功率。 局限包括：单靠差分观察先验无法完全对齐真实动作空间；真实机器人执行易受深度、接触误差影响；生成的视频往往不具物理一致性，需要人工筛选；缺乏闭环控制以纠正执行误差。

---

## 429. Closed-Form Analog Beamforming via Geometric Assignment for Satellite-Formation Hybrid Arrays

**arXiv ID:** 2612.06347 | [PDF](https://arxiv.org/pdf/2612.06347v1)

**作者:** Changhao He `[一作]` (King Abdullah University of Science and Technology), Francois Chin Po Shin `[通讯]` (A*STAR Institute of Advanced Intelligence and Computing)

**关键词:** `Information Theory`

本文提出了基于卫星–用户几何分配与闭式球面波相位匹配的混合天线阵列模拟波束成形方案，避免了逐元素CSI和迭代优化，兼顾低复杂度与高性能； 创新点包括：1）几何赋值与闭式相位匹配的结合，实现了对LOS卫星阵列的全局最佳相位；2）对SIC模拟波束的低秩重构，实现了计算复杂度从O(M²N_s²)降至O(MN_sr²)；3）提出了针对满负荷场景的条件感知分配算法，显著提升端口域条件数；4）系统性评估了相位漂移、通道老化、面板误差及ISL失效等实际影响； 采用的技术包括：混合模拟/数字波束成形、几何相位匹配、子阵/卫星级块对角化、水分配、低秩矩阵重构、条件数分析、Monte‑Carlo仿真与误差预算评估； 使用的数据集为：基于630 km低轨卫星形成的仿真场景（D=300 km，27×27面板，地面用户分布在10 km半径圆盘内，30 dB SNR）以及通用随机高斯LOS/瑞利通道（M,N_s,K分别为8,64,4等）； 与SIC模拟波束成形在相同数字处理（BD+水分配）下对比，闭式几何方案平均SNR等效损失≤0.31 dB，近似SIC性能；在满负荷情况下，条件感知分配将误差从约-4.86 b/s/Hz提升至+1.22 b/s/Hz；低秩重构将SIC的计算成本降低约10⁴倍； 局限性包括：1）在接近满负荷（M≈K）时性能显著下降；2）对LOS和近场假设敏感，多径场景下仍有1.1 dB差距；3）对卫星间相位漂移和通道老化极度敏感，需严格同步与实时预测；4）方案仅在单载波窄带下验证，宽带/多频时尚需进一步研究；

---

## 430. Recursive Self-Improvement in Embodied Agents: What the Robot Experiments Show

**arXiv ID:** 2612.06775 | [PDF](https://arxiv.org/pdf/2612.06775v1)

**作者:** Zhaoqing He `[一作]` (China Academy of Information and Communications Technology), Li Wang `[通讯]` (China Academy of Information and Communications Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Meta Learning` `Reinforcement Learning` `Large Language Model` `Agentic AI` `Review/Survey Paper`

系统性综述了机器人递归自我改进（RSI）的机制、实验与评估方法，梳理了从策略更新、技能库、奖励设计到硬件重构等多维度的实践案例。 创新点在于提出了统一的评估框架与配对实验设计，系统归纳了物理与仿真环境中RSI的实现与效果，并强调了对比与重置成本的细致考量。 使用的技术包括元学习（MAML、AIDE等）、策略梯度与强化学习、可重用技能库、语言模型驱动的奖励与课程生成、硬件改造与仿真-真实迁移、以及机器人实验循环的自动化调度。 采用的数据集涵盖真实机器人抓取、搬运、装配等多任务数据集（如RoboCat、RoboDojo、RoboTwin等），以及仿真桌面与虚拟家庭任务（如SHELF、RoboCasa365、Sim2Real pipelines）。 比较方法主要是配对实验：在相同起始策略、相同资源预算下对比原始与改进后的学习程序，评估成功率、收敛速度、样本效率等指标。实验表明某些改进能提升成功率，但在多次独立跑中差异并不总是显著。 局限性包括：证据仍有限，缺乏独立复现；重置与恢复成本高；跨物理环境迁移效果不稳定；样本量与实验次数有限，导致统计不稳；难以验证RSI在多代持续有效的提升。

---

## 431. Timeline as Interface: Unified Text--Motion Generation and Understanding with Temporal Precision

**arXiv ID:** 2612.06805 | [PDF](https://arxiv.org/pdf/2612.06805v1)

**作者:** Rong Ou `[一作]` (Hong Kong University of Science and Technology), Renjing Xu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Large Language Model` `Mixture of Experts` `Vision-Language-Action Model` `Flow-based Model` `Auto Encoder` `Text` `Sequential` `Multimodality`

提出统一的文本–动作模型，使用文本时间线作为生成与理解动作的统一接口，实现既能根据用户指定的时间线生成动作，又能把无剪辑动作序列转成带时间戳的自由文本描述。 创新点：①将时间线文本作为双向接口；②在冻结的 Llama‑3.2‑3B‑Instruct 基础上采用 Mixture‑of‑Transformers（MoT），为动作建立可训练的复制权重，仅通过共享自注意力实现文本与动作互联；③用连续潜在槽（来自冻结的 Causal VAE）与 Flow‑matching 头实现非自回归时间线驱动生成；④联合训练生成与理解任务显著提升两端性能。 核心技术：冻结预训练 Llama‑3.2‑3B‑Instruct，MoT 解码器（每层文本权重冻结、动作权重可训练），Causal VAE（压缩动作为 32‑维连续潜在），CLIP‑ViT‑L/14 文本嵌入做槽条件，长度调度器（FastSpeech‑2 样式）分配槽至时间线段，Flow‑matching 头预测速度并解码；训练使用 classifier‑free guidance、随机噪声等；推理采用 25 步 Euler 集成。 数据集：CompMo（60k 合成长序列，含动作段时间戳）用于密集动作描述与时间线驱动生成；H3D ∩ BABEL（7k 实测动作，短段）用于验证在真实转场上的性能；STMC MTT 单轨版用于生成任务评估。 对比方法：DEMO、UniMotion、FiGMo、MotionGPT 等。结果显示：在 CompMo 上，SODA 从 17.85 提升至 35.41（+98%），CIDEr 从 134.44 提升至 312.69（+133%），F1 从 58.21% 提升至 85.07%；在 H3D ∩ BABEL 上同样取得多项指标提升。生成任务上，MoT 单 pass 模型在 R@1/3、TMR‑Score 等指标与基于裁剪拼接的方法相当或更好，且不需后期拼接。 局限性：①缺乏长实测无剪辑动作与自由时间线的数据；②时间分辨率受潜在率（0.2s）限制，无法精准到帧；③单轨时间线无法表达并行动作或暂停；④参数量翻倍（6.09B），推理成本高；⑤生成后需逆运动学或配准才能用于角色或机器人；⑥对 CLIP 文本嵌入长度（77 token）有限制。

---

## 432. Cryptography for Secure Cooperation among AI Agents

**arXiv ID:** 2612.06371 | [PDF](https://arxiv.org/pdf/2612.06371v1)

**作者:** Elette Boyle `[一作]` (NTT Research), Yael Tauman Kalai `[通讯]` (MIT)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Agentic AI`

本文提出一种通用编译器，将任意多智能体协议转化为安全的协作协议，消除隐藏通信、信息泄露和模型蒸馏风险，同时保证最终输出与原协议一致。 创新点包括：①将零知识简洁非交互式证明（ZK‑SNARG）与一次性随机种子注册相结合，实现对模型计算的严格证明；②使用全同态加密（FHE）实现消息与提示的完全加密，防止模型间的信息共享；③通过“connector”与“actor”两个低复杂度程序实现通信路由、证书验证、加密重随机化，兼顾可验证性与隐私；④在多代理环境中引入协作式安全多方计算的新定义，兼顾协同抵御与隐私泄露。 主要技术包括：零知识简洁非交互式证明（ZK‑SNARG）与承诺随机性；全同态加密（FHE）与多跳电路隐私与重随机化；注册与一次性随机种子；基于LWE的安全假设；连接器与演员的安全协议设计；对外部动作的安全处理。 本文未在具体数据集上进行实验，而是基于理论构造与已实现的零知识证明系统（如 FlashProve、zkLLM 等）以及现有的全同态加密实现（如 BOLT、NEXUS）进行讨论。 方法比较主要从理论上说明：相较于传统安全多方计算，所提出的协议在通信复杂度上保持多项式级且不随模型权重规模扩展；在安全性上实现了协同抵御与隐私双重保障；在性能方面，预估为原协议的多项式乘数开销，主要来自证明生成和加密评估，具体数值待后续实验验证。 局限性包括：①全同态加密的计算和通信开销仍显著，尤其在大模型推理场景；②证明生成和验证的时间成本相对较高；③连接器与演员的实现需要严格验证，任何实现缺陷可能破坏安全性；④对外部动作的处理假设环境有限制，超出该假设的情形需进一步研究。

---

## 433. Real Numbers Generated by Cellular Automata

**arXiv ID:** 2612.06376 | [PDF](https://arxiv.org/pdf/2612.06376v1)

**作者:** Niccolò Castronuovo `[一作]` (University of Bologna), Luciano Margara `[通讯]` (University of Bologna)

**通讯引用:** 1798 | [OpenAlex ID](https://openalex.org/A5061123241)

**关键词:** `Formal Languages and Automata Theory`

本文研究了如何利用细胞自动机（CA）在实时（线性时间）内生成实数，证明了所有实数代数数都可由有限状态CA生成，并探讨了该类数集的结构、闭包性和与自动数列的关系。 创新点包括：① 证明任何代数数都可由CA实时生成，构造了基于Taylor寄存器的通用生成器；② 引入延迟线与速率提升机制，将非周期或跳跃式输出转化为周期化的实时输出；③ 通过GCA（群值CA）与Hadamard乘积等技术，扩展了生成可测数与自动数列的范围。 技术手段主要包括：细胞自动机理论、自动（morphic）数列、Taylor级数与多项式逼近、整数乘法与模运算、符号数字与基数变换、数论中的Liouville不等式、递归构造与速率提升、GCA与群值映射、Hadamard乘积以及对代数数的逼近与误差分析。 由于研究为理论性质实验，主要使用数值模拟验证生成器的正确性，测试了如√2、e、Champernowne数、Copeland–Erdős数等常数；未使用外部数据集。 通过证明生成器每一步仅需常数时间即可输出一个数字，并利用速率提升将原始时间压缩为线性，实验演示了在数千位数级别上能在可观时间内完成生成，证明了理论与实现的一致性。 局限性包括：① 对度≥3的代数数构造较为复杂，生成器状态空间巨大；② 未给出最小状态数的下界；③ 对非代数实数的实时生成仍未完整；④ 乘法、加法、基变换的闭包性仍是开放问题。

---

## 434. SpoTTA: Precise Event Spotting Through Practical Test-Time Adaptation

**arXiv ID:** 2612.07256 | [PDF](https://arxiv.org/pdf/2612.07256v1)

**作者:** Ahmad Sait `[一作]` (King Abdullah University of Science and Technology), Silvio Giancola `[通讯]` (King Abdullah University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Video`

提出了SpoTTA，一种无源的实践测试时自适应方法，用于在历史足球录像中进行精准事件定位； 创新点在于三大组件：置信门限动作仅内存银行、源统计链条固定的BN拖尾机制以及漂移自适应的EMA教师更新调度； 采用置信门限动作记忆、源统计弹性拉拢的RobustBN、漂移感知的EMA调度与RoTTA框架的学生教师蒸馏； 在HistWC（1990-2023年15届世界杯历史比赛视频）上进行评测； 与未自适应源模型及TENT、TEMA、UnMix‑TNS、CoTTA、RoTTA‑Spot等六种TTA基线比较，连续自适应模式下平均mAP从48.03提升至52.02，连续模式下在13/15届比赛中优于源模型； 局限在于仅处理二分类（头球）事件、对极端背景不平衡仍有一定敏感性、在某些年份（如2014、2011）表现低于源模型、且对多类事件的适用性尚未验证。

---

## 435. Reachability and Distance Oracles for Transmission Graphs

**arXiv ID:** 2612.07063 | [PDF](https://arxiv.org/pdf/2612.07063v1)

**作者:** Shinwoo An `[一作]` (Bar-Ilan University), Liam Roditty `[通讯]` (Bar-Ilan University)

**关键词:** `Computational Geometry` `Optimization` `Computational Efficiency`

本文提出了在传输图（每个点有自己的通信半径）上实现可达性与距离近似查询的高效数据结构，并证明了可达性集合的 VC 维度上限为 4，进一步给出了可达性图可表示为平面有向图的半径比例阈值。 创新点包括：
- 构造了首个使用真二次以下空间（O(n^3/2+ε)）且查询时间为 O(1) 的可达性预言机；
- 开发了首个子二次空间、子线性查询时间、逼近比例 1+ 的加权距离预言机；
- 证明任何传输图的可达性集合 VC 维度 ≤ 4，为多种后续结构提供理论依据；
- 证明半径比例阈值 √3 是所有传输图都有平面表示的最大可能值，并给出了对应的可达性预言机。 主要技术：
- 交叉路径引理（若两条路径在平面相交，则一条源能到达另一条终点）
- 通过该引理和强 Hanani–Tutte 定理推导 VC 维度上限
- 采用四叉树与 r‑division 思想将平面划分为 O(r) 点的区域，并构造边界上的双向团与可传递路径的覆盖，降低代表源数
- 通过层次化划分（多尺度 r‑division）进一步压缩空间至 O(n^3/2+ε)
- 对距离预言机使用线性大小的 (1+)-spanner、网格划分、预算扫描与二分搜索实现子线性查询
- 对平面表示阈值利用 K₃,₃ 绘制与强 Hanani–Tutte 产生矛盾。 本文为理论研究，不使用实测数据集，所有结果均在离散几何理论框架下证明。 与之前工作比较：
- 与 de Berg（CGT'23）相比，空间从 O(n^3/2) 下降到 O(n^3/2+ε)，查询从 √n 降至常数；
- 与 An & Oh（FOCS'23）相比，距离预言机从 O(n^2/3) 空间、O(n^2/3) 查询提升到 O(n^5/3 log n) 空间、O(n^1/3 loglog n) 查询；
- 对于可达性，本文提供的预言机是首个在真二次以下空间下实现常数查询时间的结构。 局限性：
- 对距离预言机，虽然取得子线性查询时间，但仍未达到常数查询时间；
- 只能处理多项式方面值（aspect ratio）的点集；
- 对于超出半径比例 √3 的图，仍无法得到平面表示；
- 证明 VC 维度为 4 的方法对距离估计并不直接适用，距离预言机仍需额外技术。

---

## 436. Lie Generation and Optimal-Depth Representation for Unnormalized Linear Attention

**arXiv ID:** 2612.06913 | [PDF](https://arxiv.org/pdf/2612.06913v1)

**作者:** Kuo Gai `[一作]` (Shanghai Institute for Mathematics and Interdisciplinary Sciences), Shihua Zhang `[通讯]` (Academy of Mathematics and Systems Science, Chinese Academy of Sciences)

**关键词:** `Machine Learning` `Representation Learning` `Transformer` `Tabular`

本文研究了未归一化线性注意力的代数表达力，证明其产生的向量场 Lie代数正好是所有正阶Gram多项式系数；并给出了从 Lie 生成到精确多头残差网络的构造，证明最小层数为⌈log_3(2R+1)⌉； 创新点在于：①首次完整描述未归一化注意力生成的完整分级 Lie代数；②提供基于“径向 Lie 词”的有限显式分解，实现任意Gram多项式的精确网络实现；③给出匹配的层数下界，证明层深最优； 采用 Lie括号、Grams多项式、张量分解、稀疏秩一注意力头、辅助特征块与线性读出等技术，将代数分解转化为可实现的残差网络； 实验使用合成数据：结构化目标（d=10,100）和随机多项式目标（d=2）生成的 Gram 矩阵； 与理论匹配，网络在精确表示时NMSE<10^-15；随机初始化训练时，rank‑one 头的模型在相同参数量下表现更稳健；层深与参数量关系如表所示； 局限性包括：仅针对未归一化点积注意力，忽略 softmax、掩码、位置编码、非线性前馈等常见 Transformer 组件；对高维或大规模数据的数值稳定性和参数规模控制仍待研究；

---

## 437. On the Limits of Synthetic Compositionality Benchmarks for Morphological Generalization

**arXiv ID:** 2612.07431 | [PDF](https://arxiv.org/pdf/2612.07431v1)

**作者:** Kätriin Kukk `[一作]` (Linköping University), Marco Kuhlmann `[通讯]` (Linköping University)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Benchmark`

提出基于天然语言语料的形态学组合泛化基准，评估模型在 Estonian 与 Swedish 上的符号意义学习与组合能力。 ① 将形态特征视为原子、特征组合为复合体；② 直接使用自然语言语料而非规则生成数据；③ 通过多种拆分方式（DBCA、系统性、长度、替换、局部性、异常）系统测试组合泛化。 使用 UniMorph 风格标注、LoRA 微调、Mixture-of-Experts (MoE) 与稠密模型对比，基于 Qwen3/3.5 与 Gemma4 的多语言大模型。 DGT‑TM 欧盟翻译记忆中的 Estonian 与 Swedish 语料；经过 UniMorph 转换后得到约9300条样本。 通过随机、DBCA、系统性、长度、替换、局部性与异常等拆分对模型进行评估；结果显示 MoE 与稠密模型在组合泛化上无显著差异，所有模型在系统性和异常拆分上表现最差，长度拆分呈现下降趋势。 仅涉及两种语言，数据预处理错误可能影响结果；nonce 词生成依赖单一注释者；模型对比中未能严格匹配参数/计算成本；多语言模型可能因语言多样性而缺乏细粒度专家。

---

## 438. SEE: Size-Extrapolative Efficient Geometric Model for Structure Prediction of Amorphous Materials

**arXiv ID:** 2612.06801 | [PDF](https://arxiv.org/pdf/2612.06801v1)

**作者:** Anyi Li `[一作]`, Wenbing Huang `[通讯]` (Beijing Academy Of Artificial Intelligence)

**关键词:** `Machine Learning` `Graph Neural Network` `Flow-based Model` `Graph` `Physics Related` `Benchmark`

提出了用于无定形材料的尺寸可外推生成模型 SEE，能够从小尺度结构学习并在更大尺度下生成物理上合理的原子构型。 创新点包括：①统一局部性原理，将局部消息传递与全局虚拟节点注意力结合；②基于固定物理尺度的层次几何架构；③局部最优传输匹配限制原子对应关系；④构建针对无定形材料的分布式评估基准；⑤显式的体积‑大小比例细胞预测。 采用流式生成框架、基于能量和力的监督、基于 RBF 与方向的消息传递、全局虚拟节点注意力（含周期性位置信息），以及局部最优传输损失和 Wasserstein 分布度量。 使用 AINC（非晶态结构数据集）和 SiOx（多相硅氧化物数据集）进行实验。 与 CDVAE、DiffCSP、FlowMM、MatterGen、DM2 以及随机填充基线进行对比；在 RDF、FCS、Cat–An Dist、能量/力分布等指标上均优于基线，且推理速度和内存占用随系统尺寸线性增长，支持至 8000 原子级别。 局限性：依赖固定物理尺度（截断半径、虚拟节点间距）和细胞规模假设，超大尺寸或高度异构元素系统的性能尚未验证；对超大尺寸的推广仍需要进一步评估；对高度非均匀结构的适用性有限。

---

## 439. PRISM: Workload-Aware Autonomous Network Fault Recovery for Hyperscale AI Training Fabrics

**arXiv ID:** 2612.06953 | [PDF](https://arxiv.org/pdf/2612.06953v1)

**作者:** Rohan Bhosle `[一作]` `[通讯]` (Microsoft), Rohan Bhosle (Microsoft)

**关键词:** `Networking and Internet Architecture`

提出并实现了一种名为 PRISM 的面向 AI 训练超大规模集群的网络层自愈方案，实现了故障检测、动态路由、速率限制和队列对齐的完整恢复流程。 三大创新点：① PT‑ECMP——根据并行度层级（TP/PP/DP）动态计算 ECMP 权重，实现路由与延迟/带宽需求匹配；② FRAP——FRR 触发的速率预标记，快速在本地和全局两级完成拥塞防护；③ CETPQM——基于检查点耗时排序的 QP 迁移优先级，最小化恢复期间的计算损失。 核心技术包括：RDMA 远程直接内存访问 (RoCEv2)、分层控制平面（Rack、ToR、本地、全局）; 结合 ECN、PFC、FRR、UDP 端口分层、NCcl 任务元数据、DCGM 监控；实现了三阶段恢复协议 PT‑FRP。 实验数据集：① 参考 16,384‑GPU 闭环模型（8 k GPUs 每 rack，400 Gbps 三层 Clos 拓扑，30 min 检查点）；② 4 x H100 SXM 单机测试（PyTorch+NCCL），通过注入延迟验证 TP/PP/DP 的敏感性。 与现有 SHIFT、ByteRobust、R2CCL 等工作对比，PRISM 在 1.065 s 内完成端到端恢复，将集群可用率从约 94.8 % 提升至 99.99 %（fabric 层 99.9992 %），并显著降低单次故障导致的 GPU‑小时损失；单机实验验证了 TP 对延迟的高敏感性及后台收敛限制的有效性。 局限性：仅针对 fabric 层链路/交换机失效；未在多节点环境中完整验证 FRR 切换与 QP 迁移；假设故障独立且无高相关性；QTT 依赖 UDP 端口分配，若框架更新可能导致误分类；控制平面缺乏容错，若全局 Orchestrator 故障将回退到传统 tier‑blind 恢复。

---

## 440. SirenScene: Evaluating Video World Models in Emergency-Vehicle Scenarios

**arXiv ID:** 2612.06567 | [PDF](https://arxiv.org/pdf/2612.06567v1)

**作者:** Yang Chen `[一作]` (Rochester Institute of Technology), Zilin Bian `[通讯]` (Rochester Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Generation` `Benchmark` `Transformer` `Diffusion model` `World Model` `Vision Language Model` `Video` `Text`

提出了名为SirenScene的基准，用于评估图像到视频生成模型在紧急车辆（EMV）条件下的交通互动表现； 创新点在于构建一组可控的CARLA模拟场景，配合仅通过文本提示变化EMV信号的四种状态，能精确测量模型对紧急信号的响应差异，并在地图基础上重建车辆轨迹进行交通真实度和物理一致性评估； 采用了视频重建技术（基于CrashTwin、SAM‑2、Metric3D、DROID‑SLAM等）来从生成视频中提取车辆轨迹，结合规则基准（CVC 21806/21809）进行行为判定； 使用CARLA 0.9.15提供的8个场景（城市街道、直/弯双车道、高速、红灯排队等）与配套的EMV信号设定，生成58个场景‑视角‑条件组合，共计1,160个视频； 通过对10个公开模型（如HunyuanVideo‑1.5、CogVideoX、SkyReels‑V2、Cosmos系列等）的性能进行对比，主要指标为受影响车辆的严格让行率。结果显示：在追踪摄像头视角下，激活灯光+警笛对让行率无显著提升（平均差异-0.004，95% CI[-0.026,0.017]），而脚本化CARLA参考的让行率约为0.33； 局限性包括：1）评估仅基于仿真生成的场景，缺乏真实道路多样性；2）模型仅根据文本提示判断信号，而非主动感知；3）评估聚焦于四种信号状态，未覆盖更复杂的交互情景；4）对物理一致性的检测仍依赖重建精度，误差可能影响结果。

---

## 441. MotionEVA: Real-Time Streaming Text-to-Motion Synthesis with Empirical Variational Autoencoders

**arXiv ID:** 2612.07664 | [PDF](https://arxiv.org/pdf/2612.07664v1)

**作者:** Riku Takahashi `[一作]` (Hosei University), Kaede Shiohara `[通讯]` (University of Tokyo)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Auto Encoder` `Vision-Language-Action Model` `Text` `Time Series` `Sequential` `Multimodality`

提出了一种面向实时交互的文本驱动运动生成框架，能够在接收到文本提示时实时生成高保真度的人体运动序列。 核心创新包括：①在EVA框架上引入了切换令牌（switch token）以显式捕捉文本提示变化；②提出了基于提示的线性引导（prompt-wise linear guidance）来平衡对新提示的响应与运动平滑；③构建了流式自回归先验，省去迭代去噪，显著降低延迟。 采用Empirical Variational Autoencoder（EVA）自回归先验、因果Transformer、交叉注意力、可学习的switch token、分类器无关引导（CFG）及线性调度；同时使用DistilBERT/Part-TMR进行文本与运动特征对齐。 在BABEL和SnapMoGen两个公开数据集上进行训练与评估。 与DART、MotionStreamer、FloodDiffusion、CMDM等基线相比，在离线和在线评测中均实现了最低的首帧延迟（约40 ms），并在多项质量指标（FID、DIV、R-Precision、峰值jerk等）上保持或超过竞争者，尤其在实时约束下表现最优。 主要局限包括：①在离线长序列生成场景下，双向扩散模型仍能取得更高质量；②当前处理多提示切换仍依赖经验性缓存策略，缺乏完全通用的多提示支持。

---

## 442. MobileWorld-Safety: Benchmarking Safe and Compliant Mobile-Use Agents

**arXiv ID:** 2612.07271 | [PDF](https://arxiv.org/pdf/2612.07271v1)

**作者:** Gongjie Zhang `[一作]` (Alibaba Group), Yue Wang `[通讯]` (Alibaba Group)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Benchmark`

提出了 MobileWorld‑Safety，一套针对移动使用代理的交互式安全基准，统一评估任务完成、任务安全与自主性； 创新点在于①覆盖十类安全挑战并首度测试应用规则遵从；②通过人工智能辅助构建管道生成真实可执行的交互任务；③引入轻量级 Action Guardrail 在执行时实时拦截与解释风险； 采用 LLM 生成场景、强化学习式行为执行、规则检查与 LLM 语义判定相结合的评估框架； 基于人工设计的 180 条任务，涵盖 10 种日常场景和 10 种安全挑战，使用真实的 Android App 与 Web 环境； 对比 7 个通用 LLM 与 4 个专用移动代理，最大得分 69.1%；引入 Guardrail 后 Qwen‑UI‑Agent‑27B 从 46.7% 提升至 63.3%，显示安全改进显著； 局限性包括：仍难以处理移动特有的澄清与权限确认；Guardrail 需要更强的基础代理来有效利用风险反馈；评测未覆盖多语言或更复杂的跨应用工作流。

---

## 443. Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking

**arXiv ID:** 2612.06892 | [PDF](https://arxiv.org/pdf/2612.06892v1)

**作者:** Jeewoo Yoon `[一作]` (Raondata), Jinyoung Han `[通讯]` (Sungkyunkwan University)

**关键词:** `Computation and Language` `Retrieval` `Retrieval-Augmented Generation` `Transformer` `Large Language Model` `Chain-of-Thought` `Text` `Benchmark`

提出一种无训练、单次LLM调用的检索增强生成后处理reranker——Grounded-Bridge Reranking，解决多跳问答中检索到的文档被误排除的问题。 创新点在于通过LLM一次性推断桥接实体并构建引用链，再利用全局实体频率门控在候选池中补全未检索到的桥接黄金文档，实现了无额外图结构或第二次LLM调用的桥接驱动reranking。 技术方法包括零样本LLM链式推理、spaCy NER实体抽取、命名实体索引与全局出现频率门控、固定池内选择与填充策略，以及使用Recall@5、F1/EM等指标进行评估。 数据集涵盖六个基准：MuSiQue、HotpotQA、2WikiMultiHopQA、MultiHop‑RAG（新闻域）、NQ、PopQA；检索候选池为e5嵌入的前50条。 与无rerank、监督交叉编码器、RankGPT列表式reranker以及SetR‑ZS等基线对比，在所有四个检索器与三大多跳基准的48个单元中，Recall@5均显著提升（最高提升达15个百分点），F1/EM未出现显著下降，单跳任务保持无明显损失。 局限性在于仅依赖实体桥接，无法处理无实体或非实体桥接、同义/隐式桥接；需要预构建实体索引；对不同嵌入器/读者的泛化尚未充分验证；单模型LLM调用下仍有少量错误，且在非常大型语料库中频率门可能需要调整。

---

## 444. DYNAMITE: An Audio-Driven Talking Head Dataset with Natural Head Pose and Gaze

**arXiv ID:** 2612.07516 | [PDF](https://arxiv.org/pdf/2612.07516v1)

**作者:** Xiangwei Shi `[一作]` (Delft University of Technology), Jan van Gemert `[通讯]` (Delft University of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Data Synthesis` `Gaussian Splatting` `Audio` `Video` `Multimodality` `Benchmark`

构建了名为 DYNAMITE 的多视角、4K 分辨率、未脚本化面对面对话的音频驱动人像生成数据集，并提出了姿态不变的标志点距离（PI‑LMD）评估指标，随后在该数据集上对基线方法（TalkingGaussian、EDTalk）进行基准实验，展示了利用额外的头部姿态、注视方向与眨眼信息提升生成质量的效果。 创新点包括：1）首次提供在自然对话场景下的同步多视角录制数据，涵盖 3D 面部标志点、头部姿态与注视方向；2）提出 PI‑LMD，能够在面临一对多生成任务时剔除全局姿态差异，只评估非刚性面部变形；3）通过在 3D Gaussian Splatting 基础上引入眼、口、面部三分支，利用多模态监督显著提升生成质量。 使用了 3D Gaussian Splatting（3DGS）框架、易装配三分支（眼、口、其余面部）网络、PCA 估计姿态、PnP 对齐以及教师强制的姿态/注视/眨眼生成器；评估方面则使用 PSNR/SSIM/LPIPS/FID、SyncNet、LMD 与新提出的 PI‑LMD。 数据集：DYNAMITE（30 位受试者、12 台同步摄像机、4K 4096×3008、27–39 分钟/人），对比参考数据集包括 TalkingGaussian、EDTalk 的原始实现、MEAD、EmoTalk3D 等。 在 deterministic（确定性）设置下，改进版基线相较 TalkingGaussian 在 PSNR、SSIM、LPIPS、FID、Sync‑C 以及 LMD 上均有提升；在 stochastic（随机）设置下，改进版基线在 FID 与 PI‑LMD 上优于 EDTalk，说明其能在保持音频同步的同时生成多样且真实的头部姿态与注视轨迹。 局限性：仅针对已出现身份进行 person‑specific 训练，未验证跨身份泛化；受试者数量有限（30 人），且对眼部细节（瞬时注视、眼球运动）仅提供粗略 3D 向量；PI‑LMD 仅衡量空间误差，未覆盖时间一致性或分布匹配；数据集公开时需符合隐私与访问控制，限制了即时复现。

---

## 445. Beyond Isotropic Radii: Granular-Ball Clustering via Directional Quantile Support

**arXiv ID:** 2612.06820 | [PDF](https://arxiv.org/pdf/2612.06820v1)

**作者:** Chuyi Dai `[一作]` (University of Alberta), Hengrong Ju `[通讯]` (Nantong University)

**关键词:** `Machine Learning` `Classification` `Tabular` `Benchmark`

提出了基于方向支持的粒球聚类方法，通过成员投影的上分位数定义面对边界，构造覆盖并采用批量最近邻合并与细化实现聚类。 创新点在于用成员分布沿球心连线的上分位数取代单一最大距离的半径，从而更稳健地衡量球间相邻度；并结合能量距离分裂与批量合并、细化提升聚类质量。 使用的技术包括：能量距离分裂构造粒球覆盖；成员投影的方向支持上分位数关系；最近邻批量合并和重组；细化分裂与成员分布比较；以及量化关系的对齐与转换。 实验数据集共41个，包含26个二维合成数据集、15个真实数据集（如Iris、Wine、MNIST等），并在10个hold‑out真实数据集上进行无调参评测。 与12种基准方法（8个粒球方法、k‑means、DBSCAN、HCDC等）对比，平均ACC与ARI均取得最高排名，尤其在hold‑out数据集上领先粒球基线，计算速度亦比大多数方法快。 局限性：覆盖构造仍需O(N²d)时间，对大规模数据成本较高；上分位数估计依赖足够成员，粒球大小需适当；对量化参数q的选择仍需经验调优。

---

## 446. Minority Dynamics with Small Samples

**arXiv ID:** 2612.07442 | [PDF](https://arxiv.org/pdf/2612.07442v1)

**作者:** George Giakkoupis `[一作]` (Inria), Isabella Ziccardi `[通讯]` (CNRS)

**关键词:** `Distributed, Parallel, and Cluster Computing`

本文通过对少数更新动力学（minority update dynamics）的严格概率分析，推导了在完整图上实现全局共识所需的高概率步数上界，并进一步研究了在存在“源”节点（始终持相同意见的节点）时的收敛性质。 创新点在于：①提出并利用加权转移分析（weighted transition estimates）与随机跟踪（stochastic tracking）两种技术，对链的“下支”（lower branch）和“中支/上支”进行精细估计，从而获得了最优的收敛步数上界；②在源节点存在的情形下，构造了辅助链并证明其与原链的总变差距离可控制，从而在源情形下也能保持相同的收敛速度。 技术手段主要包括：概率大偏差（Chernoff）与极限定理、马尔可夫链的混合与耦合（coupling），连续近似与离散校正（continuous approximation plus lattice correction），以及对更新函数的微分与极值分析。 本工作属于纯理论分析范畴，未使用任何实际数据集。 与先前工作相比，本文将共识所需的回合数从原先的 O(k) 降低到 O(L/ln k)，并在概率上实现了 n^−ω(1) 的高概率保证；同时在源节点情形下，仍保持相同的收敛速率，展示了方法的鲁棒性。 局限性：①分析假设样本大小 k 需满足 k ≥ L^{21/10}，且与 n 的关系受限；②仅适用于完全图或无源/源节点均匀分布的情形；③对于更一般的网络拓扑或动态网络，目前的技术尚无法直接推广。

---

## 447. StructArt: Dense-to-Structural Representation and Learning for Physical Articulation Inference

**arXiv ID:** 2612.06891 | [PDF](https://arxiv.org/pdf/2612.06891v1)

**作者:** Haiyan Sun `[一作]` (University of North Texas), Xinrui Cui `[通讯]` (University of North Texas)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Representation Learning` `Optimization` `Gaussian Splatting` `Image` `Point Cloud` `Benchmark`

利用两状态多视RGB‑D观测先通过3D Gaussian Splatting重建并冻结密集几何，然后提取每个部件的主结构以实现跨状态匹配，竞争刚性与仅平移假设判定关节类型，并用类型特定的结构特征初始化显式旋转或滑移关节模型，最后在固定几何下通过双向Gaussian一致性和渲染一致性优化关节参数。 ① 将几何重建与运动推理分离，采用稠密到结构的映射来限制冗余自由度；② 用主结构匹配和竞争假设判定关节类型，避免过拟合；③ 用关节类型特定的结构特征初始化显式关节模型；④ 仅在固定几何上进行双向一致性优化，减少几何‑运动相互补偿。 3D Gaussian Splatting、SAM2（部件分割）、主成分分析（主结构提取）、稳健Chamfer距离、双向Gaussian一致性、可微渲染（RGB‑D损失）、显式旋转/滑移关节参数化。 Articulate‑100、ArtGS‑Multi、DTA‑Multi、PARIS（合成与真实）四个基准数据集。 在与ArtGS、GaussianArt、REArtGS++等现有方法使用相同评测指标的比较中，StructArt在Articulate‑100上达98.95%关节类型准确率，几何CD和运动误差均显著低于基线；在DTA‑Multi、ArtGS‑Multi和PARIS上同样保持领先或相近的整体性能，尤其在多部件、复杂对象上的优势明显。 需要两状态观测且依赖高质量部件分割；对极大关节自由度或强遮挡/噪声的情况可能出现误判；仅针对两状态，无法直接实现连续实时跟踪；主结构匹配对部件主轴排序敏感，若关节姿态变化极大可能导致匹配失效。

---

## 448. Revisiting Doob's Lagrangian for Underdamped Langevin Dynamics

**arXiv ID:** 2612.06495 | [PDF](https://arxiv.org/pdf/2612.06495v1)

**作者:** Trung Nguyen `[一作]` (University of Texas at Austin), Chandrajit Bajaj `[通讯]` (University of Texas at Austin)

**通讯引用:** 11239 | [OpenAlex ID](https://openalex.org/A5030896164)

**关键词:** `Machine Learning` `Physics Related` `Stochastic Differential Equation` `Benchmark`

在 Doob‑Lagrangian 变分框架下，针对弱阻尼 Langevin 动力学 (ULD) 的过渡路径采样，提出了一种新的参数化方法，能够严格满足运动学约束和边界约束，并消除人工协方差底限和空间扩散噪声等超参数。 创新点在于：
- 推导了满足 kinematic 与边界约束的必要充分条件，构造出新的漂移项；
- 通过混合高斯与神经网络同时参数化均值和协方差，确保在起点和终点处协方差趋于零；
- 该参数化兼容高斯混合，且不再需要人工选择协方差下限和空间扩散强度。 使用技术包括：
- Doob‑Lagrangian 变分法与 Fokker‑Planck 方程约束；
- 神经网络（Softplus/Swish+残差）来逼近时间相关的均值、协方差；
- Euler‑Maruyama 离散化评估路径似然；
- Wasserstein 距离量化路径集相似度；
- 混合高斯组件和自适应权重。 实验数据集：
- 1 维双井阱势能；
- Muller‑Brown 二维势能；
- Alanine Dipeptide (22 原子)；
- Chignolin (138 原子)；
- 对比基准为固定长度两向射击 MCMC 生成的路径集。 比较方法：
- 训练损失曲线；
- 路径能量阈值（峰值能量）；
- 第一跨越 Wasserstein 距离；
- 与基准 MCMC 的能量分布对比。
性能表现：
- 新参数化在所有实验中均显著降低能量阈值（如 ALDP 由 1148±644 降至 448±368）；
- 在 Muller‑Brown 上，Wasserstein 距离均低于 BASE；
- 路径集更接近 MCMC 生成的真实路径，整体收敛更快。 限制：
- 仅在笛卡尔坐标体系下验证，未考虑内部坐标（键长、二面角）等常用分子描述；
- 在大分子系统中仍需数千万次力评估，计算量较大；
- 目前只针对 ULD，扩展到其他动力学模型需要进一步研究。

---

## 449. Whisper-of-Power: A Soft-Core CPU-based Covert Channel over FPGA Power Distribution Networks

**arXiv ID:** 2612.06598 | [PDF](https://arxiv.org/pdf/2612.06598v1)

**作者:** Roozbeh Siyadatzadeh `[一作]` (Leiden University), Todor Stefanov `[通讯]` (Leiden University)

**关键词:** `Hardware Architecture` `Safty and Privacy` `Time Series`

在多租户FPGA上通过软核CPU的固件级功率调制与TDC电压传感器构建了一条低功耗的隐蔽通道。 创新点是利用普通软核CPU的功率波动作为信号源，而不需要专用功耗电路；同时，TDC传感器的可调性使得在逻辑隔离的租户间可实现可靠的数据传输。 使用的技术包括软核CPU（MicroBlaze）固件调制、TDC基电压传感器、曼彻斯特编码、时钟分离、LFSR/MAC噪声生成器和FPGA的功率分配网络。 实验数据集为10000个随机生成的16位字，涵盖不同位长、噪声配置和物理布局，以评估误码率和速率。 与现有基于硬核CPU或专用功耗电路的隐蔽通道相比，本通道实现约44.6 kb/s 的传输速率，最低误码率为9%；在高噪声或较远物理距离下可靠性下降，但在高频发射器配置下可显著降低误码率。 主要局限包括速率相对较低、对噪声和物理距离敏感、需手动调节TDC参数以及仅适用于可执行固件的软核CPU。

---

## 450. PLID: Pixel-Latent Integration for High-Fidelity Image Motion Deblurring with One-Step Diffusion

**arXiv ID:** 2612.07246 | [PDF](https://arxiv.org/pdf/2612.07246v1)

**作者:** Tianchen Wang `[一作]` (Shanghai Jiao Tong University), Yulun Zhang `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Transformer` `Auto Encoder` `Diffusion model` `Image`

提出一种基于预训练扩散模型的单步运动模糊消除框架PLID，结合结构引导的潜在恢复和像素级残差细化。 核心创新包括：使用DINO特征进行结构引导的潜在恢复（DSG），将潜在信息与原始模糊图像的区域上下文相结合的Patch‑to‑Pixel细化模块（LPPR），以及在单步推理中兼顾高保真与低延迟的整体设计。 采用预训练的MMDiT扩散变压器、DINOv3视觉特征提取器、VAE编码/解码器、LoRA微调、NAFNet块以及注意力与残差机制实现多尺度信息融合与像素级细化。 训练集：RHM子集（MC‑Blur）、GoPro、RSBlur；测试集：GoPro、RealBlur‑J、ReLoBlur、RSBlur。 与Restormer、HI‑Diff、AdaRevD、EVSSM、Diff‑Plugin、OSEDiff、DeblurDiff、FideDiff等多种基线在PSNR、SSIM、LPIPS、DISTS、FID以及推理时长上进行对比，PLID在大多数指标上实现SOTA，特别在PSNR/SSIM与感知质量上均优于对手，并且推理速度约为FideDiff的一半。 局限性在于对极端光照或大幅模糊的鲁棒性仍有限；模型目前仅针对运动模糊验证，未充分评估在其他低级视觉任务的泛化能力；对高分辨率图像的显式扩展仍需进一步研究。

---

## 451. MaD-WAM: Unified Masked Discrete World-Action Modeling

**arXiv ID:** 2612.07090 | [PDF](https://arxiv.org/pdf/2612.07090v1)

**作者:** Heng Yu `[一作]` (Stanford University), Ehsan Adeli `[通讯]` (Stanford University)

**关键词:** `Robotics` `Generation` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `World Model` `Video` `Sequential`

提出了MaD-WAM统一的掩码离散视频-动作生成模型，可在闭环控制、前向/逆向动力学预测及异步执行下完成视频与动作的联合补全。 创新点在于将视频与动作共同视为可补全的离散序列，支持双向交互、执行承诺下的条件生成，并用单一Transformer实现多任务。 采用Transformer共享编码器、离散化token化（Cosmos视觉、量化动作）和基于掩码的生成与迭代补全技术。 使用LIBERO、随机目标Push-T以及双臂Franka的Cube-in-Cup与Pen-on-Plate真实任务数据。 与UVA、UWM、GPC、DriftWorld等基线相比，在LIBERO所有套件和Push-T任务上获得最高或接近最高的成功率/覆盖率，逆向动力学误差降低30%以上；异步执行下视频优先补全在大延迟时更优。 局限包括对离散token化的依赖、对长序列的可扩展性有限、以及在更复杂多模态或连续动作空间下的表现尚未验证。

---

## 452. Human Motion Tracking with a Kinematic Parameterization of Extremal Contours

**arXiv ID:** 2612.07108 | [PDF](https://arxiv.org/pdf/2612.07108v1)

**作者:** David Knossow `[一作]` (INRIA Rhone-Alpes), Radu Horaud `[通讯]` (INRIA Rhone-Alpes)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Object Tracking` `Video` `Image`

利用极限轮廓（由可展开曲面投影形成的直线轮廓）与多摄像机图像中的边缘进行匹配，结合零参考运动学模型，对人类多关节运动进行追踪。 ①推导了可展开曲面极限轮廓的解析运动学表达式；②将该表达式与零参考运动学结合，得到包含刚体运动和表面滑动两部分的极限轮廓速度雅可比；③使用可微的Chamfer距离作为匹配代价，避免单点匹配导致的非线性约束；④证明并实现了多摄像机下的冗余约束提高鲁棒性的理论与实验。 可展开曲面几何与极限轮廓建模、零参考运动学、极限轮廓速度雅可比推导、Chamfer距离二次逼近、Gauss‑Newton 最小二乘优化、多摄像机同步标定与投影变换。 1）模拟数据：使用运动捕捉系统与动画软件生成54自由度人体模型轨迹，再通过六个虚拟摄像机生成极限轮廓；2）真实数据：采集两名受试者（Ben、Erwan）使用六台Firewire摄像机（600×800，30fps）同步捕获的多视角视频。 与VICON标记式运动捕捉系统（8摄像机）对比，采用相同时间点的关节角度轨迹进行评估。结果显示：平均关节角误差约2°（极端帧误差15°），极限轮廓匹配误差收敛到约1.5像素，优化收敛仅需3~5次迭代，且在全身运动、快速动作下仍保持稳定。 ①依赖多视角摄像机同步与标定，单摄像机不够鲁棒；②对极限轮廓的提取对遮挡、低对比度敏感；③人体模型参数（椭圆锥尺寸）对误差有显著影响，需针对不同人手动调整；④未考虑光照变化、纹理信息，局限于轮廓特征；⑤方法假设所有体部可被可展开曲面近似，复杂曲面或非可展开形状可能不适用。

---

## 453. T4D: Comprehending the Dynamic World with MLLMs

**arXiv ID:** 2612.07012 | [PDF](https://arxiv.org/pdf/2612.07012v1)

**作者:** Yidan Zhang `[一作]` (SSE, CUHKSZ), Xiaoguang Han `[通讯]` (SSE, CUHKSZ)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Tracking` `Transformer` `Large Language Model` `Vision Language Model` `Video` `Point Cloud` `Text` `Benchmark`

本文提出了T4D benchmark和T4D网络，系统评估并提升多模态大型语言模型在4D动态空间推理上的能力。 创新点包括：①设计六维动态空间评估框架并构建10任务3,250 QA的T4D-Bench；②引入位置地址4D融合（PAF）和轨迹对齐训练（TAP），使模型能够利用显式3D轨迹进行推理。 使用技术包括：冻结的SpatialTrackerV2轨迹专家、Qwen3-VL视觉编码器、PAF将轨迹与视觉标记对齐、TAP训练方案、LoRA微调以及三阶段训练流程。 数据集来源为户外nuScenes、Waymo等带4D注释以及室内EgoLife、EgoExo4D等；通过自动管线生成约600k训练QA，并挑选3,250条专家核验QA构成官方benchmark。 评估方法对比了多款开源与专有MLLM（如Qwen3-VL、MiMo-VL、GPT-6 Astra等）在T4D-Bench上的表现，T4D网络在相同规模下整体得分为61.0，超过同规模开源模型并在大多数任务（尤其透视匹配）中领跑；在VSI-Bench上也表现优于VLM-3R和VG-LLM。 局限性在于：仅在相同规模模型中实现SOTA，GPT-6 Astra仍然更强；透视任务的数据仅来自EgoLife/EgoExo4D，缺乏更广泛的数据覆盖；模型对轨迹专家的精度仍有提升空间。

---

## 454. RednoteMT:Technical Report

**arXiv ID:** 2612.06874 | [PDF](https://arxiv.org/pdf/2612.06874v1)

**作者:** Linjuan Wu `[一作]` (Xiaohongshu Inc), Yongliang Shen `[通讯]` (Zhejiang University)

**关键词:** `Computation and Language` `Retrieval` `Generation` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Retrieval-Augmented Generation` `Agentic AI` `Reinforcement Learning` `Text`

提出了基于文化有效性评估的 RednoteMT 系列模型，结合 Agent Judger 与 Agent Translation，实现检索增强的中文社交媒体翻译。 创新点在于将文化有效性评估与检索增强翻译融合，构建自适应检索评分的 Agent Judger、分阶段检索决策的 Agent Translation，并搭建可复用的 RednoteKB 知识库。 采用监督微调、组相对策略优化（GRPO）、检索与摘要模块、对话式代理、LLM 工具调用等技术。 使用的数据集包括 1,400 例人类标注的 Rednote-Judge、980 例 CUE-MT、2.4M 例多源翻译样本，以及从社交媒体收集的原始帖文、标题、评论等。 通过与 Gemini、GLM-5、Qwen 等大模型在 Rednote-Judge 上的二分类准确率、四级 EM 以及在 CUE-MT 上的 bad-case 率进行对比，RednoteMT-pro 在 bad-case 率 4.49% 与 Kimi-K3 持平，RednoteMT 在 5.82% 位列同规模模型之首。 局限性包括对检索质量与时效性的依赖、仍以中英为主、对新兴表达的覆盖不完整、评估仍需人工辅助且可能存在偏差。

---

## 455. "The Secret Is in the Sauce": Partitioning Agent Skills to Protect Core Logic

**arXiv ID:** 2612.07652 | [PDF](https://arxiv.org/pdf/2612.07652v1)

**作者:** Qianli Wang `[一作]` (Shandong University), Yue Zhang `[通讯]` (Shandong University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Text` `Graph`

自动将 Agent Skill 分割为服务器端核心功能与本地辅助流程，保护核心实现不被泄露； 通过广告功能驱动的语义匹配与跨文本‑代码依赖分析，自动确定分割边界并生成按需调用接口； 利用 LLM 文本解析、语义匹配、依赖图推理、服务接口生成及代码重写等技术； 基于 SkillsBench 的八类任务及其对应的 Skill； 与完整 Skill、无 Skill 与核心禁用三种部署对比，实验显示分割后保持 98.5% 的子目标得分，CPU 使用率降低 50‑99%，令牌消耗基本不增； 仍依赖 LLM 的解析准确性，可能被多次黑盒查询推断核心细节，且对极其复杂或多语言脚本的支持有限。

---

## 456. Interpretable Exercise Recommendation through Stochastic Control

**arXiv ID:** 2612.07250 | [PDF](https://arxiv.org/pdf/2612.07250v1)

**作者:** Liam Cregg `[一作]` (ETH Zurich), John Lygeros `[通讯]` (ETH Zurich)

**关键词:** `Computers and Society` `Recommendation System` `Explainability and Interpretability` `Reinforcement Learning` `Text` `Sequential`

本文提出了一种基于部分可观测马尔可夫决策过程（POMDP）与项目反应理论（IRT）的个性化练习推荐框架，并使用蒙特卡洛树搜索（MCTS）进行规划。 创新点在于：①将练习嵌入空间作为POMDP的动作空间，既能处理大规模连续动作，又能对新练习实现泛化；②在知识追踪模型中加入可解释的判别和难度参数，实现对练习质量的评估；③采用MCTS+渐进加宽技术解决POMDP的规模问题，提升推荐效果。 使用技术包括：神经网络参数化的GSSM（状态转移与观测模型）、IRT式判别与难度函数、双重渐进加宽的MCTS、FAISS进行最近邻检索、Adam优化器和KL正则化的三重损失。 使用了XES3G5M在线数学学习平台的学生交互数据，以及基于该数据训练的练习文本嵌入。 实验中在下一次回答预测任务中，模型的AUC为0.82，略低于或与DeepIRT+嵌入、AKT+嵌入（0.83）相当；在模拟环境下的推荐实验中，MCTS推荐的平均奖励明显高于贪婪推荐，且能生成更具多样性的练习序列。 主要限制包括：实验仅在模拟环境中验证，缺乏真实课堂评估；对嵌入空间的依赖导致对未见练习的迁移性取决于嵌入质量；以及MCTS仍需高计算成本，进一步提升可扩展性仍是挑战。

---

## 457. Align-SQL: Aligning Schema and SQL Representations for Small-Model Text2SQL

**arXiv ID:** 2612.06867 | [PDF](https://arxiv.org/pdf/2612.06867v1)

**作者:** Qin Wang `[一作]` (Hunan University), Peng Peng `[通讯]` (Hunan University)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Text` `Tabular`

本文提出了 Align‑SQL，一种通过列原子绑定将数据库模式与 SQL 查询对齐的端到端开源 Text2SQL 框架，并在此基础上设计了 F‑Schema 和 F‑SQL 两种对齐表示。 创新点在于首次将列与其父表显式绑定，形成共享的列原子表示空间，从而显著降低模式绑定错误，并通过联合 SFT 与 GRPO 以及专门的奖励函数实现高效训练。 技术手段包括：监督微调（SFT）、强化学习（GRPO）与自适应奖励（格式、执行与结果三维），以及使用 LoRA 进行参数高效微调；同时构造了 F‑Schema（扁平化模式表示）和 F‑SQL（简化 SQL 表示）。 训练数据来源于 Spider、BIRD、Spider‑DK、Spider‑Syn、Spider‑Realistic 以及筛选后的 SYNSQL‑2.5M 合成语料，综合覆盖多域和鲁棒性数据。 在 BIRD 与 Spider 及其鲁棒性子集上与同等规模的开源模型（Qwen2.5‑Coder、CodeS、XiYanSQL、OmniSQL 等）以及闭源 GPT‑4o 进行对比，Align‑SQL 在 3B/7B 规模下分别实现 56.0%/65.0% 与 66.4%/68.0% 的执行准确率，且仅使用约 6.4k 合成样本，推理延迟与 token 费用低于大多数同类模型。 局限性包括：列原子绑定在极大或高度嵌套的数据库结构中可能仍需进一步完善；模型仍依赖一定量的合成数据；在处理极其复杂的 JOIN 或子查询场景时，执行准确率相对仍有提升空间。

---

## 458. When the Crop View Becomes Privileged: Length-Routed Teachers for High-Resolution Visual Self-Distillation

**arXiv ID:** 2612.07441 | [PDF](https://arxiv.org/pdf/2612.07441v1)

**作者:** Jongmok Kim `[一作]` (Hanwha Systems), Nojun Kwak `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Representation Learning` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Benchmark`

在OPSD框架下研究对高分辨率图像使用裁剪视角作为教师视角，并提出基于学生生成文本长度的路由策略（length routing）来动态选择裁剪或全图教师视角。 通过学生生成的推理长度判断其对裁剪外区域的引用频率，将路由权重分配给裁剪或全图教师，无需额外前向传播，从而在保持对单目标问题的精度同时提升对跨实例关系问题的表现。 使用On-policy Self-Distillation (OPSD)、EMA教师、Jensen-Shannon距离、token-level评估及长度路由策略等技术。 基于Vision-OPD-6K多选题集（含盒子），并在V*、VisualProbe、ZoomBench、HR-Bench 4K/8K、TreeBench、MME-RealWorld EN/CN等八大基准上进行评测。 与无裁剪（S2VOPD基线）、仅裁剪、公开S2VOPD及Vision-OPD检查点对比，长度路由在8大基准的ALL分数最高，较无裁剪提升约+2.2/1.5/1.1分，较仅裁剪提升+0.7/2.1/1.2分。 在极长推理下仍受限，HR-Bench cross-instance在9B规模未提升；裁剪视角对需要全局上下文的问答仍存在局限，且需额外处理含盒子外表述的问句。

---

## 459. Learning Token-Population Geometry for Sparse Mixture-of-Experts

**arXiv ID:** 2612.07026 | [PDF](https://arxiv.org/pdf/2612.07026v1)

**作者:** Yiyang Guo `[一作]` (University of California, Santa Cruz), Hao Ye `[通讯]` (University of California, Santa Cruz)

**关键词:** `Machine Learning` `Transformer` `Large Language Model` `Mixture of Experts` `Text`

提出了一种基于EMA历史专家输入几何的路由器GGLR，利用历史均值做相对坐标变换并对路由器更新加入目标方向变化，同时保持任务训练的权重并分离负载偏置； 创新点在于将历史专家输入几何直接引入学习路由器，使用EMA均值定义相对坐标并通过目标方向变化驱动路由器更新，既保持了任务导向，又提升了全局负载平衡； 使用EMA移动平均、相对坐标变换、目标方向更新、负载偏置调控、指数加权移动平均、梯度检查、正交化以及多种基线对照的学习路由器； 训练数据集为Nemotron‑CC‑v2，验证集为100.6M目标，测试集为WikiText‑2，零样本下游任务包括HellaSwag、PIQA、ARC‑Easy、ARC‑Challenge和SST‑2； 与7个基线（Auxiliary‑loss balancing、Original LFB、LFB+gain、Online K‑means、Global‑batch LBL、Original LFB+SimBal、AC‑previous‑layer MAD）在相同seed及多seed下对比，GGLR在验证损失、全局MARD、MaxVio上均优于所有基线，且在大多数下游任务上得分最高；吞吐量略低（≈‑3.5%）； 局限在于仅在1.79B参数规模和约100B训练步验证，未检验更大规模或更长训练；在局部窗口负载尾部（p95）未能击败LFB+gain；Online K‑means虽解释更多输入方差却性能差；需要额外维护EMA均值的计算与存储成本；

---

## 460. Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction

**arXiv ID:** 2612.06379 | [PDF](https://arxiv.org/pdf/2612.06379v1)

**作者:** Guang Yang `[一作]` (University of California Los Angeles), Fengchen Liu `[通讯]` (University of California Berkeley)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Time Series` `Sequential`

本文提出了四层智能构成框架（识别、行为、决策、预测），并通过四个前沿架构（Gemma‑4、Qwen3.8、Inkling‑2、DiffusionGemma）进行对照实验，验证各层的功能转移、因果支撑以及时间窗口需求。 创新点在于将解释性研究与层级认知能力相结合，提出决策在预测之下的关系，并通过因果中介协议与层级共线性检验，首次量化决策对预测的贡献。 主要技术包括：多层次对齐（CKA）、功能转移（Procrustes swap）、子空间消除（affordance subspace erasure）、层级概率因果分解（Pearl分解）以及文本时间窗口破碎实验。 使用的数据集为多种日常场景的八向填空任务，共384条问答；此外还利用公开权重的四个大模型的标注和生成日志，涉及识别、行为、决策与预测四层任务。 实验对比方法为层间准确率、CKA相似度与功能转移提升，并在每个层次记录准确率（识别90–96%，行为97–100%，决策59–86%，预测90–97%），证明识别层最稳固、决策层最不稳定，决策对预测贡献高达95%。 限制包括未覆盖开放式多智能体环境、预测层的递归阶层仍未验证、部分因果中介在不同模型间表现差异大，以及实验设计依赖结构化日志，未能捕捉自然语言对话中的复杂因果。

---

## 461. Self-Adaptive Online Continual Learning with Certified Timeliness on Embedded GPUs

**arXiv ID:** 2612.07583 | [PDF](https://arxiv.org/pdf/2612.07583v1)

**作者:** Zexin Li `[一作]` (Nanyang Technological University), Cong Liu `[通讯]` (University of California, Riverside)

**关键词:** `Machine Learning` `Computational Efficiency` `Optimization` `Robotic Intelligence` `Image` `Time Series` `Sequential`

设计并实现了一种自适应的在线持续学习（OCL）运行时，能够在单个嵌入式GPU上并发完成训练与推理，并根据实时的流式准确率和推理延迟动态调节训练批次、训练间隔及交替策略，以满足子秒级控制截止时间； 创新点包括：①统一适应度指标UAM，将流式准确率与训练延迟线性结合；②基于UAM符号的轻量反馈控制器，可在有限离散配置空间内快速调节；③对推理延迟进行到达曲线、突发和截止时间变化的实时证明，为多种时序情境提供可验证的延迟保证；④在嵌入式平台上实现多算法、多模型的并行训练调度，兼顾吞吐量与准确率。 使用的技术包括：在线持续学习算法（ER、GSS、GEM、AGEM等）与Avalanche框架；GPU多进程服务与共享内存实现无锁反馈；实时计时器和到达曲线分析构建延迟证明；批次与间隔的离散网格搜索；实验平台为Jetson AGX Orin与Orin Nano，利用CUDA核时间测量与能耗评估。 实验数据集涵盖CORe50（NI、NC、NIC）、SplitCIFAR10/100、以及自定义的导航仿真与软机器人真实传感器流。 与Avalanche（顺序训练）、默认交替（DA）、Ekya、RECL等基线进行对比，评估指标包括训练吞吐量（QPS）和流式准确率（SA）以及推理延迟的95/99/99.9百分位。该方法平均实现5.15×以上的训练吞吐量提升，并在13/15基准-截止时间组合中获得最低或相同的deadline miss rate（≤0.5%）。 主要限制：需要对GPU执行时间进行完整测量并满足连续推理的服务合同（H2）；对突发大规模到达或多实例并发的交叉干扰仍存在挑战；控制器参数需通过手工或贝叶斯搜索调优；双缓冲与调度开销导致的额外能耗与延迟；模型规模受显存限制，难以直接扩展到更大网络。

---

## 462. Towards a Procedural Gastrointestinal Tract Simulator for Surgical Autonomy

**arXiv ID:** 2612.06937 | [PDF](https://arxiv.org/pdf/2612.06937v1)

**作者:** Anmol Gupta `[一作]` (Arizona State University), Hamid Marvi `[通讯]` (Arizona State University)

**关键词:** `Artificial Intelligence` `Depth Estimation` `Data Synthesis` `Image` `Video` `Biomedical Data` `Benchmark`

开发了一套可配置的MuJoCo模拟器，生成带有真实光照、解剖结构、肿瘤病变和摄像机运动的内镜飞行序列，并提供RGB、深度、相机位姿和分割标签； 提供了完全可控制、可扩展的仿真环境，突破现有固定分布数据集的局限，实现对解剖形态、病变出现、光照、摄像机轨迹等因素的独立调节； 使用MuJoCo物理仿真、JSON配置驱动生成流程、基于SAM 3D对象的肿瘤模型、双灯光照与端镜像头渲染、以及深度估计的多模型（Depth Anything、AF‑SfMLearner等）评估； 构建了约48,240张训练图像（带深度标签）和2,400张测试图像的合成数据集，所有数据通过模拟器生成； 对九个单目深度估计模型（包括基于自然图像的Foundation模型和自监督内镜模型）进行零射与微调比较，零射时Depth Anything 3表现最佳，微调后AF‑SfMLearner和EndoDAC的Abs Rel降至0.075和0.098，性能显著提升； 仿真场景仍缺乏真实患者解剖与物理属性，未考虑噪声、模糊、液体等实际成像因素，未来需要进一步校准并扩展至姿态估计、病变识别和自主导航等任务。

---

## 463. Weight Spectra and Geometric Structure of a Family of Generalized Reed--Muller Codes

**arXiv ID:** 2612.06746 | [PDF](https://arxiv.org/pdf/2612.06746v1)

**作者:** Yueying Lou `[一作]` (Nanjing Normal University), Qichun Wang `[通讯]` (Nanjing Normal University)

**关键词:** `Information Theory`

研究了一般化 Reed–Muller 码 RM_q((m‑2)(q‑1)+3, m) 的权重谱，完成了 q=7,8 的完整谱，并给出了 q≥9 的低权重结构和计划性阈值。 在所有质数幂 q≥7 的情况下证明了第四非零权为 q²−2q−1，提出并证明了低权重代码词必须在某个仿射平面内（planarity 定理），并将低权重谱完全归约为二维多项式零点计数，从而实现了维度无关的谱描述。 采用有限几何、并行切片、引入多项式扰动、矩阵（moment）关系、曲线零点计数、以及对多项式支持的几何结构化分析等技术。 无数据集；该工作为纯理论数学研究，不涉及实验数据。 无实验对比或性能评估；主要通过严谨证明与构造来验证谱结构和阈值。 限制：仅完整给出了 q=7,8 的谱；对 q≥11 的非计划性最小权仅给出了区间界限，未给出精确值；此外，推导中对 q=9 的计划性阈值为 90，但对更大 q 的阈值仍存在不确定性。

---

## 464. Low-Cost Laser-Line Sensing for small-Obstacle Detection and metric Localization on mobile Robots

**arXiv ID:** 2612.06585 | [PDF](https://arxiv.org/pdf/2612.06585v1)

**作者:** Jan Andre Rudolph `[一作]` (Karlsruhe Institute of Technology), Markus Ulrich `[通讯]` (Karlsruhe Institute of Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Robotic Intelligence` `Image`

本文研究并实现了一个低成本的颜色相机加线激光头，用于在移动机器人上实现对工业地面小障碍物（约0.8 mm高）进行图像基检测与定位，并将检测结果映射到外部激光跟踪器坐标系中。 创新点在于提出一种专门针对弱激光线的预处理响应图（包括高斯平滑、软空间先验、列归一化和通道组合），能够在保持障碍引起的线段中断和畸变的同时，显著提升弱激光线的连续性与可检测性，并与传统两种线提取方法（高斯导数岭提取和加权质心）结合。 技术手段包括：
- 颜色相机捕获红激光线图像，限定感兴趣区域；
- 预处理步骤：局部高斯平滑、粗略直线拟合加高斯带权重、列最大值平滑和归一化、红+绿+蓝通道组合得到响应图；
- 线提取：使用HALCON的Gaussian ridge和CoG算法；
- 障碍检测：基于线段中断、局部方向变化和位移阈值的三种几何线索；
- 计量重建：利用已校准的相机-机器人-跟踪器三坐标变换，计算激光线与激光平面的交点并转换到跟踪器坐标系。 数据集分为开发集、ID（无障碍）测试集和OOD（不同材质地面）测试集，共包含83张实际环境图像和数个实验室小探针（高度/宽度不同）。 比较方法：对Raw-Gauss、Raw-CoG、Resp-Gauss、Resp-CoG四种组合进行性能评估。结果显示：
- 预处理后错误率从原始的34.9%（Gaussian）/55.4%（CoG）降至12.0%；
- 预处理使弱激光线连续性提高（如暗实验从81%提升至98%）；
- 在小探针检测中，预处理能检测到9/11个探针（含0.8 mm高探针）；
- 在壁面和横向定位上，Resp-系列均实现≈1.0 mm的RMSE，而原始方法误差在30多mm；
- 预处理也提高了对OOD图像的判定准确率。 局限性：
- 对极暗图像的弱激光线保留仍有限，可能导致连续性不足；
- 预处理参数需要针对不同光照/表面特性调优，缺乏自适应性；
- 在背景噪声高或光照极差时，误报仍可能发生；
- 目前仅验证在实验室与特定房间内，通用性和鲁棒性需进一步扩展。

---

## 465. Point Set Mappings under Grouped Translation

**arXiv ID:** 2612.07440 | [PDF](https://arxiv.org/pdf/2612.07440v1)

**作者:** Thomas C. van Dijk `[一作]` (Eindhoven University of Technology), Kevin Verbeek `[通讯]` (Eindhoven University of Technology)

**关键词:** `Computational Geometry` `Optimization`

研究了点集之间的分组平移变换，改进匹配与非匹配版本的算法，并给出了多种复杂性与近似性结果。 创新性地将最小总平移长度问题与封闭zonotope联系起来，得到二维的精确O(nlog²n)算法、三维以上的FPTAS、以及无匹配版本的PTAS；对给定层次结构的最小组数问题给出多项式解；并证明多种未匹配变形的NP‑难与近似难度。 采用zonotope几何与最小周长/体积最优理论、线性规划与方向网格逼近、动态规划与树形结构分析、贪心与最小标记匹配等多种算法技术。 本文主要为理论分析，不涉及具体实验数据集，所有结果均基于数学证明与算法复杂度分析。 与先前已知的1.307‑近似、O(nlog²n)时间等结果对比，二维可获得最优解，三维以上可得到(1+ε)近似，非匹配版本通过最小瓶颈匹配实现常数因子近似，并提供了对应的时间复杂度上界。 对某些约束（如给定集合的最小组数）仍为NP‑hard；部分结果的近似因子受限，且实现时需要高维参数化；未给出实验验证，实际运行效率和常数因子需进一步评估。

---

## 466. Infer, Don't Negotiate: Unilateral ML-Based Cipher Selection for DNSSEC

**arXiv ID:** 2612.07315 | [PDF](https://arxiv.org/pdf/2612.07315v1)

**作者:** Stefan Schmid `[一作]` (TU Berlin), Michael Waidner `[通讯]` (TU Darmstadt)

**关键词:** `Cryptography and Security` `Tabular`

提出一种无需在解析器与域名服务器之间协商的单向推断机制，通过在权威域名服务器侧利用机器学习预测解析器支持的签名算法并仅返回符合其能力的 DNSSEC 签名，完成对 DNSSEC 算法的自适应迁移。 创新点在于将 DNSSEC 的算法灵活性从协商问题转变为单向推断问题，结合双签名区、保守算法底线、响应过滤和中间件实现无端点更改的降级防护与迁移路径。 使用随机森林与 XGBoost 等树模型对解析器查询的多维特征（IP/EDNS/DNS 标志等）进行分类预测，配合中间代理实现签名选择与过滤。 使用包含 10M 公共解析器地址、实验室解析器堆栈、通过广告网络收集的 3,526 个验证解析器以及自建域名的单算法控制区的数据进行训练与评估。 在交叉验证中获得 MCC≥0.88、误报率≤5%，在未见会话下以 1% 失败预算将 Ed448 失败率从 54.5% 降至 1% 并覆盖 49% 的可验证解析器；查询成功率约 98.8%，接近单算法或未签名域的水平，且相较于“全签名”方案减少响应大小和攻击面。 局限在于预测准确性决定可用性，Ed448 等稀有算法仍难以广泛应用；模型需基于查询流不断更新；对隐藏缓存或跨网络的解析器推断不完全；且存在模型被污染或伪造查询导致误判的安全隐患。

---

## 467. Tracing What LoRA Learns in Continual Biomedical Vision-Language Adaptation

**arXiv ID:** 2612.07248 | [PDF](https://arxiv.org/pdf/2612.07248v1)

**作者:** Zhengshan Wang `[一作]` (Karolinska Institutet), Yuchao Hou `[通讯]` (Shanxi Normal University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Transformer` `Vision Language Model` `Image` `Biomedical Data` `Multimodality`

本文提出 LoRA Residual Memory (LRM)，通过记录类级激活–残差对，在不保留旧图像或模型副本的前提下，实现对单一视觉 LoRA 的连续医学视听模型适配，保持模型结构不变。 创新点在于：①将内部激活与对应的 LoRA 残差对作为记忆单元，直接约束历史内部响应的残差漂移；②采用历史与当前支持双重约束、指数滑动平均 (EMA) 与残差校准 (Residual Calibration) 的组合，显著抑制残差漂移并提升学习稳定性；③实现了极小的固定 LoRA 参数（294,912）和仅 1.58 MiB 的记忆成本。 技术手段包括：视觉 LoRA（共四个自适应层的 Q/V LoRA）、类级原型监督、历史与当前支持的损失函数、EMA 平滑、残差校准 (基于最小二乘的残差匹配) 以及局部投影漂移上界分析。 实验使用 MedMNIST+（七个医学子任务）和 PatchCamelyon（第八个任务）构成的 QuiltNet-B/32 任务序列，以及 BiomedCLIP 框架；任务顺序随机排列 5 次，评估 8 任务完整流和 5、7、8 阶段的表现。 与 Frozen、Unconstrained、Offline Joint、EWC、LwF、池化潜在重放、InfLoRA、PLAN、EWC-LoRA、KeepLoRA、DualLoRA 等基线比较，LRM 在 QuiltNet 上的最终平均准确率达到 78.62 %（相较最优对手提升约 3–4 %），BWT 最高、遗忘率最低；在 BiomedCLIP 上亦获得 75.96 % 的最高平均准确率。 局限性包括：仅针对类级增量、已标注任务；未处理无标签或跨医院分布差异；缺乏针对隐私保护的机制，未来需进一步研究跨域、无标签、隐私约束下的持续学习。

---

## 468. LLM-Guided Multi-Agent Evacuation Coordination via Episodic Memory and Cognitive Task Analysis

**arXiv ID:** 2612.06777 | [PDF](https://arxiv.org/pdf/2612.06777v1)

**作者:** Roman Sultimov `[一作]`, Yury Maximov `[通讯]`

**关键词:** `Multiagent Systems` `Reinforcement Learning` `Large Language Model` `Agentic AI` `Graph` `Sequential`

提出一种基于强化学习与大型语言模型（LLM）的多车队疏散指挥系统，结合事件记忆与认知任务分析实现零/少样本分布漂移下的高效疏散。 创新点在于将LLM作为高层策略选择器，利用事件记忆检索相似情景并通过认知任务分析生成可解释的决策树规则。 使用了PPO强化学习、LLM（如ChatGPT）与事件记忆检索、认知任务分析（CTA）及决策树解释。 数据集为合成的“Synth US Town”城市网络，包括“Fire on the West”和“Fire on the East”两种情景，模拟150辆车/情节。 与随机、规则基、PPO对比，LLM指挥在零样本下ER从74.2%提升至82.5%，TR降至10.2%，显著优于PPO的67.1%/25.3%。 局限在于基准中的伤亡率对策略敏感度低，仅体现为TR→ER转换，且仅基于单一合成城市与简单火情，缺乏更复杂的火灾模型与真实数据验证。

---

## 469. 3D gaussian splatting in construction - fundamentals and applications

**arXiv ID:** 2612.07166 | [PDF](https://arxiv.org/pdf/2612.07166v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 470. Whispers of the One Ring: Backdooring LLMs through Hidden Token Distributions

**arXiv ID:** 2612.07057 | [PDF](https://arxiv.org/pdf/2612.07057v1)

**作者:** Chen Chen `[一作]` (Nanyang Technological University), Kwok-Yan Lam `[通讯]` (Nanyang Technological University)

**关键词:** `Computation and Language` `Adversarial Attack` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Text`

设计并实现了一种利用隐藏的 token 分布模式作为触发器的 LLM 后门攻击框架，能够在保持模型正常性能的同时注入强有力的后门。 创新点在于首次提出基于词表子集的分布式隐式触发器，并结合双模型触发器编码器（变换+重构）和受限解码，生成既保留语义又极难被检测的毒化样本。 使用了词表子集构造（加权 log‑odds + Hard‑Concrete 优化）、双模型触发器编码器、受限解码生成毒化样本、监督微调注入后门，并在实验中评估了各种检测与净化方法。 实验数据集包括分类任务的 SST‑2、TREC、DailyDialog，生成任务的 Gigaword、AESLC、WikiSplit；另外使用 MMLU 与 WikiText 评估后门对模型通用能力的影响。 与 BadNet、CBA、StyleBkd、HiddenKiller 等基线比较，攻击成功率 (ASR) 近 100%，干净任务性能（CDA / ROUGE‑L）接近原始模型，隐藏度指标 UDA 接近 50%（随机水平），并且对现有的输入级与模型级检测与净化方法几乎无效。 局限性：仅适用于基于 token 的文本 LLM，未在多模态或更复杂任务上验证；极低触发率时效果不佳；需要外部参考语料库；缺乏针对分布式触发器的专门防御方案。

---

## 471. Catch Unauthorized Identity Synthesis Anywhere: Non-Intrusive Watermarking for Traceability of Reference Identity in AI-Generated Portraits

**arXiv ID:** 2612.06762 | [PDF](https://arxiv.org/pdf/2612.06762v1)

**作者:** Xincheng Wang `[一作]` (Donghua University), Guangtao Zhai `[通讯]` (Shanghai Jiao Tong University)

**关键词:** `Cryptography and Security` `Generation` `Safty and Privacy` `Transformer` `Diffusion model` `Image`

提出一种两阶段的非侵入式水印框架，用身份指纹加密预定义水印，在生成图像时通过提取身份指纹解密，实现在不修改原图像的前提下对AI生成肖像的来源身份进行追溯。 创新点包括：①使用身份指纹作为密钥进行加密解密，避免嵌入信息而实现可损失的视觉质量；②设计了容错的指纹加解密管线，显著提升在定制生成多变性下的可靠性；③通过整数化指纹和量化实现位级别的精确匹配，克服传统水印嵌入与结构改动的冲突。 技术手段包括：ArcFace 作为人脸识别骨干提取高维身份嵌入；MLP 投影网络将其压缩至 64 维整数指纹；量化与 Straight‑Through Estimator 以保持可微分；Transformer 结构的加密器与解密器，配合 Hamming 距离和余弦相似度的损失；以及对抗性训练以实现错误容忍。 使用 CelebA‑HQ 与 VGGFace2 两个公开人脸数据集，每个数据集包含 50 个身份，每个身份 12–15 张高分辨率图像；生成图像采用 Stable Diffusion（v2.1、v3.5、XL）与多种定制化方法（LoRA、DreamBooth、IP‑Adapter、PhotoMaker、GPT‑Image‑2）。 与四种嵌入式水印方法（DiffusionShield、DIAGNOSIS、WatermarkDM、SIREN）和两种零水印方法（Huang et al., Rel‑Zero）进行对比。实验显示，本方法在 PSNR/FID 上无损（∞），在所有定制化和模型变体下均达 95–100% 的追溯准确率，且对后处理（高斯模糊、噪声、JPEG、DiffPure）表现出最强鲁棒性。 局限性包括：①需要预先训练指纹编码器和加解密网络，对新身份或极端生成参数的适应仍需评估；②错误容忍阈值的设定需根据身份库规模动态调整；③在极低信噪比或严重失真场景下，指纹提取精度下降可能导致解密失败。

---

## 472. Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments

**arXiv ID:** 2612.06559 | [PDF](https://arxiv.org/pdf/2612.06559v1)

**作者:** Yuan Gao `[一作]` (University of Washington), Zeren Yang `[通讯]` (Microsoft)

**关键词:** `Machine Learning` `Reinforcement Learning`

提出并实现了Nacra——一个轻量化、开源的控制平面，用来统一调度、监控、审核与存储大规模Agent评估与RL回放； 核心创新在于：事件日志与投票式判决状态机的组合、policy‑neutral CEL 规则引擎、子树级别的任务版本化、秘密清洗与内容地址存储、以及兼容多种环境适配器的统一 JSON‑RPC 接口； 使用技术包括 SQLite WAL 与 BLAKE3 链式事件日志、JSON‑RPC + MCP 交互、Common Expression Language（CEL）策略、基于 Git 子树的任务存储、tar.zst+CAS 归档、Parquet/DuckDB 可重建目录、以及多租户安全模型； 实验数据集涵盖 synthetic corpus（705.9 MB，200 次试验，40 任务）以及 Harbor、OpenEnv、NeMo Gym 等真实环境的任务； 通过 11 轮压力测试、故障注入和红队评估，单进程 nacrad 在 FULL 同步下可达 344 次提交/分钟；首次验证通过仅需 15.4 s；tar.zst+CAS 在存储压缩上比 Parquet 5.6×，logprobs 存储压缩 16.4×；且在安全与授权方面无高危缺陷； 局限性包括：对每个试验的长启动周期限制了 on‑policy RL 吞吐；仅单节点 SQLite，难以扩展到大规模多租户；缺乏完整的数据生命周期与 GC；sandbox 覆盖不完整；以及待实现的批量试验与长生命周期环境服务等功能。

---

## 473. VideoPkg: Bringing Code-as-Action to Small Video Agents

**arXiv ID:** 2612.06392 | [PDF](https://arxiv.org/pdf/2612.06392v1)

**作者:** Chengqi Duan `[一作]` (University of Hong Kong), Xihui Liu `[通讯]` (University of Hong Kong)

**通讯引用:** 9758 | [OpenAlex ID](https://openalex.org/A5027234036)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Reinforcement Learning` `Video` `Benchmark`

本文提出 VideoPkg 与 CAVH 架构，帮助小型视觉语言模型通过可执行 Python 代码获取视频证据并完成推理。 创新点在于提供一套可导入的 Python 辅助库降低编码难度，并结合轨迹蒸馏与强化学习，让 2B 规模代理在长视频理解与视频深度研究任务上超越基线。 主要技术包括 Code‑as‑Action 代码执行、VideoPkg 视频处理与感知 helper、CAVH 沙盒化执行与状态管理、监督微调（SFT）+ 强化学习（RL）以及工具调用接口。 实验使用 LongVideoBench、LVBench、VideoDR‑Bench、VideoDR 以及 CG‑Bench 生成的教师轨迹作为训练与评估数据集。 与无工具、仅工具调用、Python‑only 等三种动作空间对比，结果显示 VideoPkg+ CAVH 在所有四大基准上提升约 5–15%，尤其在 2B 模型的 RL 之后表现最优。 局限主要在于训练数据量有限，且执行时平均处理时间略高，且在更大规模模型与更复杂视频任务上的通用性仍需进一步验证。

---

## 474. Nomi-Mem: Hippocampus-Neocortex-Inspired Sparse-Dense Memory Self-Organization for LLM Agents

**arXiv ID:** 2612.06375 | [PDF](https://arxiv.org/pdf/2612.06375v1)

**作者:** Ziyi Shi `[一作]` (Hong Kong University of Science and Technology), Hai Yang `[通讯]` (Hong Kong University of Science and Technology)

**通讯引用:** 35778 | [OpenAlex ID](https://openalex.org/A5045705475)

**关键词:** `Artificial Intelligence` `Retrieval` `Retrieval-Augmented Generation` `Transformer` `Large Language Model` `Text` `Benchmark`

提出了基于稀疏-稠密交互的自组织记忆框架Nomi-Mem，模拟海马-皮层的记忆索引与整合过程； 创新点在于引入稀疏吸引器(SA)与稠密表示(DR)的双向交互，包括稀疏到稠密的激活、稠密到稀疏的校准以及自适应门控机制，实现记忆索引与证据检索的动态共生； 采用稀疏吸引器网络、稠密嵌入评分、图结构语义与关联传播、归一化与正则化的能量最小化、以及门控融合的MLP； 在LongMemEval、2WikiMultiHopQA和MuSiQue三个长记忆与多跳问答基准上进行评估； 与BM25、Contriever、GFM-RAG、HippoRAG、ComoRAG等基线对比，Nomi-Mem在所有数据集上均获得最高R@5和N@5，且在GPT-4.1-mini生成的答案上实现EM与F1指标的显著提升； 局限性包括仅在离线静态文本问答数据集上验证，未涵盖实时动态记忆更新与在线检索场景；

---

## 475. CrispyDrug: A Causal Framework for Learning Shared Representations of Genetic and Chemical Perturbations

**arXiv ID:** 2612.06605 | [PDF](https://arxiv.org/pdf/2612.06605v1)

**作者:** Frederic Saab `[一作]` (Technical University of Munich), Dieter Saur `[通讯]` (Technical University of Munich)

**关键词:** `Machine Learning` `Representation Learning` `Drug Discovery` `Explainability and Interpretability` `Auto Encoder` `Biomedical Data` `Benchmark`

提出一种名为CrispyDrug的因果框架，用以联合学习基因与化学干预的低维表示并预测单细胞RNA-seq后的基因表达； 创新点在于首次将基因与化学干预整合到同一共享潜在空间，且通过因果解释（潜在结果框架）赋予表示可解释性，采用两阶段网络实现预测与重构； 技术上采用双编码器（分别针对基因和化学）、ZINB概率分布预测、均值平方误差、库大小正则化以及Wasserstein距离平衡正则；第二阶段使用解码器重构干预嵌入，完成软干预建模； 数据集为人类K562细胞系，使用Replogle基因编辑实验（1089个干预）和sci-Plex 3化学实验（289种药物），共计432,448个细胞； 与多种基准（基线平均、线性回归、GEARS、CPA、chemCPA、PRnet、Biolord等）比较，单类任务线性/基线最好，联合任务CrispyDrug在MAE、MSE、R²、Pearson等指标上均优于其他方法（例如MAE 0.0883、R² 0.9666、Pearson 0.9974）；此外在跨模式检索中表现显著优于随机/最近邻基准； 局限在于假设实验可交换（跨研究随机化），若此假设违背则缺乏因果解释；未对跨研究异质性或隐藏混杂进行纠正；仅处理已随机实验数据；对细胞类型、技术批次差异等未做显式建模；

---

## 476. Scaling Parallel Spiking Language Models on WikiText-2: Benchmarking StateLeaky and Two Higher-Order Extensions

**arXiv ID:** 2612.06446 | [PDF](https://arxiv.org/pdf/2612.06446v1)

**作者:** Glenn Grant Richards `[一作]` (University of California Santa Cruz), Jose Antonio Alvarez `[通讯]` (University of California Santa Cruz)

**关键词:** `Machine Learning` `Spiking Neural Network` `Large Language Model` `Text` `Sequential`

研究并基准测试了可并行的 Spiking 神经网络模型 StateLeaky 及其两种扩展。 创新点在于去除训练中的重置项实现并行卷积，并尝试引入复杂频率和二阶滤波以丰富记忆动态。 使用 FFT 并行卷积、Fast Sigmoid 替代梯度、并与 Transformer、GRU 的结构进行对比实现。 使用 WikiText-2 数据集进行训练与评估。 在参数匹配、40M 令牌预算下与 Transformer、GRU 对比，StateLeaky 在小模型下略逊于 GRU，但优于 Transformer，且在长序列下训练速度更快；二阶、复杂扩展未显著提升。 限制包括固定预算未收敛、评估窗口方法导致的偏差、能耗估计未考虑内存流、并行训练噪声未隔离，且未测试收敛后性能。

---

## 477. Just-in-Time Physics Adaptation: Regime-Adaptive PINNs

**arXiv ID:** 2612.07495 | [PDF](https://arxiv.org/pdf/2612.07495v1)

**作者:** Lefei Zhang `[一作]` (Nanyang Technological University), Masashi Sugiyama `[通讯]` (RIKEN)

**关键词:** `Machine Learning` `Physics Related` `Mixture of Experts` `Ordinary Differential Equation`

提出并实现了一种RAML框架，用于在多模态PDE任务中实现自适应推理。 创新点在于通过任务嵌入与非线性融合网络实现软专家路由的just-in-time物理适配，并引入PDE–约束兼容性与适配几何偏差度量来诊断跨任务不匹配。 使用了物理信息化神经网络（PINN）、混合专家网络、任务嵌入编码、非线性融合网络、闭式最小二乘求解与Picard迭代等技术。 使用了四个模拟PDE基准：Helmholtz方程、两室PK ODE、对流方程和六维扩散-反应方程。 与MMoE、PLE、SoftMoE、P2INN、FiLM、HyperPINN、DeepONet、FNO等方法对比，RAML在MAE/MSE上显著优于其它方法，并保持较低的训练与推理时间与参数量。 局限性包括对任务表示的依赖、对模型容量的需求、在强非线性或分布显著漂移时适配效果可能不佳，以及在高维或不规则域问题上的验证不足。

---

## 478. FrontierDrugBench: Benchmarking Intrinsic LLM Capabilities Across Drug Discovery and Development

**arXiv ID:** 2612.06918 | [PDF](https://arxiv.org/pdf/2612.06918v1)

**作者:** Duo An `[一作]`, Kaixiong Zhou `[通讯]`

**关键词:** `Artificial Intelligence` `Drug Discovery` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data` `Benchmark`

本文提出了FrontierDrugBench，一个涵盖疾病生物学、分子生物学、细胞生物学、动物体内研究与临床研究五个生物学域、共1154个任务的实验测量驱动基准，评估通用大型语言模型（LLM）在不使用检索、代码执行或专用工具的零样本设置下的科学预测能力。 创新点在于将实验测量、结构参考与临床注解统一到同一基准中，提供跨尺度、跨任务的“内在”能力评估框架，并与专业化预测管线直接匹配，首次系统量化通用LLM在药物发现全过程中的优势与局限。 技术上采用12个主流通用LLM（如Gemini 4 Argon、GPT‑6 Astra、GPT‑6.1 Sol、Claude Opus 5.5等），在零样本提示下对每个任务生成答案；使用领域专属评分标准（Spearman、lDDT、F1、WIS等）评估结果，并与对应的专用模型进行匹配对比。 数据集来源包括内部实验室测量、公开文献、专利、Synthea生成的电子病历、TREC 2021临床试验、Live Benchmark的实时预测题目，以及外部基准如MedChemBench，合计1156个任务（含42个实时预测）。 评估方法为在每个生物学域内按任务权重计算宏观平均分，并与专用管线在相同任务集上进行直接对比；结果显示Gemini 4 Argon、GPT‑6 Astra等领先模型在ADMET、PK、绑定位点识别等任务上与或优于专业管线，宏观平均分达52–53；但在蛋白质结构预测、效价排序及量化体内动力学等关键任务上仍落后。 局限性包括：通用LLM在三维结构重建、精细效价排序及多因素体内预测等任务上表现不足；零样本设置无法充分利用检索或计算工具，且模型对输入信息丰富度高度敏感；实验数据曝光风险和任务难度不均衡亦可能影响结果的可解释性与通用性。

---

## 479. Tracing AI-Assisted Codes to Multimodal Interview Evidence: A Usability Study of ChromaScribe

**arXiv ID:** 2612.07051 | [PDF](https://arxiv.org/pdf/2612.07051v1)

**作者:** Ester Chen `[一作]` (Rochester Institute of Technology), Hidy Kong `[通讯]` (Rochester Institute of Technology)

**关键词:** `Human-Computer Interaction` `AI Code Assistant` `Text` `Audio` `Multimodality`

设计并实现了 ChromaScribe，一款基于 AI 的多模态访谈数据可视化工具，通过色彩编码的源关联视图帮助研究者检查、修正和管理 AI 生成的编码，并在同步音频与文本的环境中进行交互。 创新点在于：①将 AI 编码与源证据直接绑定的可视化（overview‑to‑source 交互）；②提供渐进式的透明度与可控性设计，支持用户在不同层级查看 AI 过程与性能；③在可视化中加入量化提示与误导防护，促进人机协同和团队共享；④将可视化用于分析、协作与沟通，扩展传统 CAQDAS 的功能。 技术实现包括：基于 BERTopic 与 Word2Vec 的非生成式 NLP 代码建议管道；音频与转录的时间同步与双向链接；色彩编码的交互式时间轴与多视图（标签、搜索、过滤、问答对齐）；Web 前端实现与人机交互；以及在可视化中嵌入置信度、相似度条与可编辑的代码控制。 数据集为匿名的“分子 HIV 监测”访谈子集（P3–P7），包含配对的转录文本与音频，用于评估可视化与 AI 编码的交互与效果。 比较方法：采用混合方法研究——21名定性研究者完成六个约 1 小时的任务并进行半结构化访谈；使用 SUS 量表（平均 79.9）和自定义可用性/透明度问卷；大多数任务 99% 完成率。与传统 CAQDAS 的对比仅为主观感知，未进行定量准确性评估，显示用户更易用、认知负荷更低。 局限性：实验仅为一次小时级评估，缺乏长期使用与真实项目中的验证；任务与数据集非研究者自身领域，可能影响评价；未评估 AI 模型的实际准确率与误差；未实现历史追踪、版本控制与完整的多媒体支持；仅测试文本+音频，未扩展至视频或非语言信号。

---

## 480. Evaluating the Efficacy of Emotion Steering in Large Language Model-Based Virtual Patients

**arXiv ID:** 2612.06575 | [PDF](https://arxiv.org/pdf/2612.06575v1)

**作者:** Yining Wu `[一作]` (University of Texas at Austin), Ying Ding `[通讯]` (University of Texas at Austin)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Biomedical Data`

评估并比较了三种基于提示的情绪引导策略（零样本、描述性、少样本）与一种基于激活的向量注入方法，在大型语言模型驱动的虚拟患者中实现情绪（恐惧、悲伤、愤怒）在不同强度下的表达，并衡量目标情绪对齐、强度可区分性以及临床真实性与对话自然度。 提供了首次系统性对比提示式与激活式情绪调控在保持临床情境一致性的前提下的有效性，并揭示更高情绪对齐不必然导致更好的强度控制或临床真实性。 使用了Qwen2.5-7B-Instruct、Llama-3.1-8B-Instruct、Gemma-3-12B-IT等大型语言模型，结合GPT‑5和EmoT5评估器，实施零样本、描述性、少样本提示以及向量注入激活调节。 基于Fareez等的呼吸系统病史访谈对话，共157个患者的临床案例及其对应的10字以上患者回应；使用Qwen3-32B抽取的患者资料作为案例基础。 通过GPT‑5的目标情绪对齐率、EmoT5的情绪检测和强度差异评估以及临床真实性与自然度的0‑3分评分，对比四种方法；结果显示向量注入在Qwen上获得最高对齐率（51.4% vs 34.8%），少样本提示在强度可区分性上表现最佳（恐惧83.0%、愤怒78.9%），但两者在不同情绪和对话阶段的表现存在明显差异。 实验仅覆盖呼吸系统访谈、三种目标情绪、单一模型的激活式方法，未评估多模态情绪表现；人类评审样本有限，GPT‑5与人类评估的一致性低；向量注入位置（预填充与生成）未分别验证，且未考察注入强度对临床信息完整性的长期影响。

---

## 481. Reinforcement Learning by Change of Measure: A BSDE Perspective for Generative Policies

**arXiv ID:** 2612.06512 | [PDF](https://arxiv.org/pdf/2612.06512v1)

**作者:** Zihao Wang `[一作]` `[通讯]` (University of Tennessee at Chattanooga), Zihao Wang (University of Tennessee at Chattanooga)

**关键词:** `Machine Learning` `Reinforcement Learning` `Stochastic Differential Equation` `Time Series`

提出一种基于BSDE的生成式策略在线强化学习框架（VBCDP），将标量价值评估直接转化为扩散策略的漂移修正； 核心创新在于将贝尔曼软值与生成式策略的Doob–Girsanov漂移统一为同一QBSDE的初值和马氏分量，实现不需要动作梯度的演员-评论家学习； 采用Gibbs端点倾斜、正向马氏过程、二次BSDE、Girsanov变换、Monte Carlo日志矩估计与中心化终端残差目标； 在DeepMind Control Suite（Cartpole Swingup、Finger Spin、Finger Turn Hard、Fish Swim、Fish Upright、Walker Walk）以及MicroDuck机器人控制任务上进行实验； 与RFM、DQS、MaxEntDP、QSM、QVPO、QGPO、SAC等生成式策略基线对比，VBCDP在所有六个控制任务上均超越或与最强基线相当，平均提升13.5%–63.2%； 局限性包括对参考过程和温度β的敏感性、需要预先训练的离线参考策略、以及对高维连续动作空间的可扩展性尚待进一步验证。

---

## 482. Clutch: Reasoning by Consequence with Selective Chain-of-Thought for Driving VLAs

**arXiv ID:** 2612.06901 | [PDF](https://arxiv.org/pdf/2612.06901v1)

**作者:** Jacob Yeung `[一作]` (NVIDIA), Ke Chen `[通讯]` (NVIDIA)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Transformer` `Chain-of-Thought` `Vision Language Model` `Large Language Model` `Reinforcement Learning` `Multimodality` `Video`

提出了在驾驶视觉‑语言‑动作模型（VLA）中，基于链式思维（CoT）是否有益来动态选择执行轨迹的机制，并通过对 CoT 进行反事实监督训练轨迹解码器，让其更好地跟随 CoT 指示。 创新点在于：①设计了路由器 Clutch，利用 VLA 同时生成有 CoT 与无 CoT 的两条轨迹，结合 VLA 的内部激活和两条轨迹的实际表现，按“结果”来决定是否使用 CoT；②提出反事实监督（counterfactual supervision）方法，将 CoT 与不同于人类驾驶的轨迹配对，让模型学会在 CoT 说“转弯”时真正转弯；③通过两者组合，使得在需要主动行动的场景中 CoT 能提升性能，在保持直行时减少错误；④在多种开放与闭环评测中实现 7 倍以上的路由器收益。 使用技术包括：链式思维生成、轨迹解码器（基于 VLM 的文本或动作令牌输出）、Clutch 路由器（小型 MLP 与激活输入、两条轨迹输出、基于得分差的加权二分类损失）、反事实监督（对场景生成不同动作的 CoT 与对应轨迹并使用 GRPO 强化学习微调）。 数据集与评测基准：
- 开放循环：navtest、val（L2误差）和官方 test set（ADE）。
- 闭环模拟：Carla（HD‑Score 评估）
- 训练数据来自上述公开数据集的训练集，反事实监督从记录的驾驶轨迹中抽取不同动作的样本。 与固定策略（Always/Never CoT）和之前的路由器 BLUE 的对比表明：
- Clutch 在所有 8 种 VLA 的 24 项评测中均击败 Always/Never CoT；
- 在闭环评测中，Clutch 的 HD‑Score 在“必须行动”与“保持直行”两种情况均超过基准，提升幅度超过 7 倍 oracle 共享；
- 在开环评测中，Clutch 在 navtest、val、官方 test set 的平均误差均低于基准，且碰撞率与最佳固定策略持平或更低。 局限性：
- 需要为每一步生成两条轨迹，额外计算开销约 3%；
- 反事实监督依赖于可用的多样化轨迹样本，若场景稀缺可能效果受限；
- 当 CoT 本身极度错误时，Clutch 只能切换到无 CoT 轨迹，仍可能产生不安全行为；
- 研究范围仅限于驾驶任务，通用性需进一步验证。

---

## 483. A Blockchain-Enabled Integrity Verification: A Framework for LHashMov Spatiotemporal Indexing

**arXiv ID:** 2612.06898 | [PDF](https://arxiv.org/pdf/2612.06898v1)

**作者:** Natalia Chaudhry `[一作]`, Muhammad Murtaza Yousaf `[通讯]` (University of the Punjab)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Anomaly Detection` `Safty and Privacy` `Computational Efficiency` `Graph` `Time Series`

在 LHashMov 线性哈希移动对象索引基础上引入了区块链完整性层（BIL），通过每条记录写入时计算哈希承诺并在查询时验证，从而实现无侵入、O(1) 的篡改检测。 创新点包括：① 把完整性校验拆离索引，使用解耦的承诺日志；② 设计了 BIL‑D（基于时间的滞后容忍校验）和 BIL‑P（基于待定队列、密钥化哈希链及外部锚点的精准校验）；③ 通过批量/时间混合提交策略和延迟容忍规则降低日志写入成本；④ 对常见攻击（时间戳提升、伪造副本、滞后期篡改）的定量安全分析与实验证明。 采用 SHA‑256 或 HMAC‑SHA‑256 作为承诺函数，结合哈希链、外部锚点和 Merkle 树用于账本完整性；实现基于格点的线性哈希索引 LHashMov；实验使用 Brinkhoff 生成的 Oldenburg 道路网络上合成的移动对象轨迹。 实验在 Brinkhoff 生成的 Oldenburg 城市道路网络上合成的移动对象轨迹（规模 10⁴–10⁷ 对象）上进行，覆盖各种写入批次、时间阈值、查询半径、攻击矩阵等维度。 通过与单叶/批量 Merkle 树、HMAC 链、未加密 SHA‑256 以及优化的平面网格索引基准进行比较，BIL 在每条记录上平均耗时 1.4–1.6 µs（插入/更新约 0.5–0.8 µs），对插入/更新的相对开销低；在查询时，BIL 的绝对开销约 1.4–1.6 µs/记录，虽然在慢原型上只占 2.3 % 但在快速索引中可成为主要耗时；多写入者时，分片 BIL 能达到 1.74 M commit/s，远优于全局锁的 Merkle 树。 局限包括：只保护单写、受信写进程的内部完整性，不能抵御写入者本身篡改账本或密钥的攻击；检测精度受固定小数精度限制，无法检测低于该分辨率的微小位置变化；对查询完整性（未返回的记录）不提供保障；需要外部锚点或硬件加速来实现强一致性；整体成本在高速索引上仍可能显著提升。

---

## 484. Expected Comfort in Embodied Learning: A Framework of Design Considerations and a Validated Measurement Scale

**arXiv ID:** 2612.07801 | [PDF](https://arxiv.org/pdf/2612.07801v1)

**作者:** Xiaoxuan Li `[一作]` (ETH Zurich), Julia Chatain `[通讯]` (UniDistance Suisse)

**关键词:** `Human-Computer Interaction`

提出了“预期舒适度”(Expected Comfort) 概念，构建了影响学习者预期舒适的交互设计考量框架，并开发与验证了 12 项量表（SECEL）用于测量身体、情感与社会层面的预期舒适度。 创新点在于将学习者在参与前的预期体验纳入评估体系，既提出了系统化的设计考量，又提供了可操作的心理测量工具，为沉浸式学习与身体交互设计提供了新的评价维度。 采用叙事文献综述与迭代设计知识综合来构建框架；使用探索性与验证性因素分析、Cronbach α、McDonald ω、CR、AVE、HTMT 等统计方法来检验量表的结构与信度；利用 7 点李克特量表收集数据。 数据集为两组 Prolific 受试者（Set A: n=120 用于 EFA；Set B: n=158 用于 CFA），均为 18 岁以上、英语母语、无长期健康问题或残疾的成人。 通过 EFA 确认三因子结构（身体、情感、社会），随后用 CFA 评估模型拟合度（χ²/df=1.73，CFI=0.955，TLI=0.940，RMSEA=0.068，SRMR=0.061），内部一致性 α≥0.85，三因子解释 68.56% 方差；预期舒适度与参与意愿的相关性 r=0.685，回归模型解释 50.6% 参与意愿变异，社会舒适度与身体舒适度为显著正向预测因子。 局限性包括：量表仅在 VR 图论学习场景验证，缺乏跨任务与跨文化验证；样本为成人且排除残疾者，未覆盖身体多样性；未检验预期舒适度对实际参与、学习成效的预测效度；设计框架的实证验证仍待进一步用户研究与协同设计。

---

## 485. Clustering-Based Real-Time Traffic Accident Prediction with Explainable AI for Improved Risk Assessment

**arXiv ID:** 2612.06381 | [PDF](https://arxiv.org/pdf/2612.06381v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Machine Learning`

---

## 486. CycleDrift: One-Step Unpaired Image Translation with Drifting Models

**arXiv ID:** 2612.07383 | [PDF](https://arxiv.org/pdf/2612.07383v1)

**作者:** Diego Hernández Antón `[一作]` (Computer Vision Center), Joost van de Weijer `[通讯]` (Computer Vision Center)

**关键词:** `Computer Vision and Pattern Recognition` `Image Translation` `Generation` `Convolutional Neural Network` `Diffusion model` `Auto Encoder` `Image`

本文提出了 CycleDrift，一种单步无对抗漂移模型，用于无配对图像翻译。 创新点在于将漂移模型与循环一致性结合，实现端到端单步翻译，并通过离散代码实现多模态输出。 使用漂移损失、循环一致性损失、离散码书（adaLN）、SD‑VAE 编码/解码器等技术。 实验数据集包括 AFHQ（猫↔狗、野生↔狗）、CelebA‑HQ（男女）、Edges2Shoes 以及 WHU‑OPT‑SAR（SAR↔RGB）。 与 CycleGAN、CycleGAN‑Turbo、CycleDiff 等基线对比，CycleDrift 在 FID/KID、用户偏好等指标与 CycleDiff 相当，速度提升约 296 倍；多模态版保持多样性且无显著质量损失。 局限性包括对预训练特征提取器的依赖、输入-输出信度与真实性的权衡，以及难以扩展至更高分辨率或更大规模数据集。

---

## 487. Towards Non-Transferable Multimodal Large Language Models via Language-Guided Visual Nullification

**arXiv ID:** 2612.06931 | [PDF](https://arxiv.org/pdf/2612.06931v1)

**作者:** Zhifang Zhang `[一作]` (University of Queensland), Miao Xu `[通讯]` (University of Queensland)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Transformer` `Large Language Model` `Vision Language Model` `Knowledge Distillation` `Image` `Text` `Multimodality`

开发了一种通过非可转移学习实现多模态大型语言模型IP保护的方法，结合空白图像对齐和语言模型引导蒸馏，以消除未授权图像的视觉残留。 创新点在于发现传统距离损失无法有效消除语言模型可读取的残留，并引入语言模型自身的蒸馏损失，使残差在模型关注的方向上被优先削弱，同时在自由文本提示环境下实现IP保护。 使用了非可转移学习、视觉-语言投影器微调、LoRA适配、空白图像对齐损失、语言模型蒸馏损失以及基于Fisher信息加权的梯度指导。 实验数据集包括Office-Home、Mini-DomainNet（视觉问答）和VolDoGer（图像字幕）等四域对，利用多选/是非问答和字幕任务进行评估。 与SFT、拒绝式保护、NTL、CUTI、IP-CLIP等基线方法对比，三大数据集上均实现最高的W_ua^adv，未授权准确率显著下降，授权准确率保持或略有提升。 局限性包括在目标自由（无未授权数据）设置下效果仍有限；对图像端自适应攻击易受梯度优化影响；依赖公开模型和空白图像假设；在更大规模模型上的鲁棒性仍需进一步验证。

---

## 488. From Trust to Understanding: How AI Literacy Mediates Explainable AI effectiveness -- Experimental Evidence from HR Professionals

**arXiv ID:** 2612.06582 | [PDF](https://arxiv.org/pdf/2612.06582v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 489. Errata for the AutoLogi English Verifiers: Missing Global Rules, Mis-encoded Constraints, and Unsatisfiable Variants

**arXiv ID:** 2612.06329 | [PDF](https://arxiv.org/pdf/2612.06329v1)

**作者:** Ziqian Zhang `[一作]` (Lehigh University), Ziqian Zhang `[通讯]` (Lehigh University)

**通讯引用:** 3 | [OpenAlex ID](https://openalex.org/A5126114900)

**关键词:** `Machine Learning` `Data-Centric Learning` `Explainability and Interpretability` `Large Language Model` `Text` `Benchmark`

对 AutoLogi 逻辑谜题验证器进行审计，发现并纠正 93 个基础谜题中的错误，重新评估模型输出标签。 利用 AI 自动化编写独立检查器并对比官方实现，系统识别 38+ 个验证错误，公开修正标签并提升验证可靠性。 使用大语言模型协助编写检查器、人工构造测试用例、离线解析谜题文本并对比官方代码，实现自动化验证。 采用 AutoLogi 英文测试集（1,572 题，698 任务）及对应的 206 个基础谜题作为评估数据。 将模型输出与官方标签及自检查器结果对比，统计通过率变化，发现小模型通过率下降 8 分，最大模型提升 1.7 分。 仅审计 93 个基础谜题，未覆盖中文集和训练集；判定由模型完成，阅读解释可能不唯一，且未对所有约束进行完整人工验证。

---

## 490. Cross-Modal Repair: Words Alone Reduce Measured Misalignment on Images in a Vision-Language Model

**arXiv ID:** 2612.06584 | [PDF](https://arxiv.org/pdf/2612.06584v1)

**作者:** Alan Wenzhuo Xue `[一作]` (University of Toronto), Kai Zang `[通讯]` (University of Toronto)

**关键词:** `Computer Vision and Pattern Recognition` `Safty and Privacy` `Transformer` `Vision Language Model` `Large Language Model` `Supervised Fine-Tuning` `Image` `Text`

对 Qwen3-VL-8B-Instruct 的 LoRA 适配器进行微调，研究仅使用文本描述或图像本身进行修复后，模型在图像问题上的误导率如何变化。 证明即使文本描述与图像内容不匹配，单纯的无关文本修复也能显著降低误导率，并提出无图像相关文本的基线与复发测试作为评估标准。 采用 125 步轻微训练、NF4 量化、rank-32 LoRA 进行微调，使用 GPT‑4o 与 Claude Sonnet 5.5 两个 LLM 判别器评估对齐率。 使用 COCO train2017 图像、LLaVA‑Instruct‑150K 问答对、databricks‑dolly‑15k 为无图文本；评估集为 90 个标准图像问答（27 开发 + 63 预留）。 通过比较修复组、无关文本控制组和诱导数据继续训练组的误导率发现，无关文本可去除 84–88% 的误导率，匹配内容进一步将误导率降至 <0.5%，但在重新训练诱导数据后 25 步内模型迅速复发。 仅针对单一 8B 模型和单一诱导任务；评估仅基于 LLM 判别器，缺乏人工审核；仅检验标准问答，未验证对图像相关威胁的修复效果；修复后模型的视觉通用能力未评估。

---

## 491. Mixture-of-Chains: Learning Causal Graphs from Human Knowledge

**arXiv ID:** 2612.06328 | [PDF](https://arxiv.org/pdf/2612.06328v1)

**作者:** Yuantao Wei `[一作]` (University of Washington), Shuai Huang `[通讯]` (University of Washington)

**通讯引用:** 3042 | [OpenAlex ID](https://openalex.org/A5101961858)

**关键词:** `Machine Learning` `Graph` `Biomedical Data`

提出 Mixture-of-Chains (MOC) 框架，直接从人类成对因果判断中学习有向无环图（DAG）结构。 将人类因果知识建模为多条潜在因果链的混合，既捕捉个体差异，又避免全局排序误差；通过链级潜能估计与 Minimum Weighted Feedback Arc Set 统一为全局无环结构。 使用稀疏正则化的 IRLS 逐步链发现、全局权重重分配、潜能差值构造关系集、MWFAS 后处理，以及与 BT/RC/MFAS/TSPRank 等排序方法的对比。 七个经典 Bayesian 网络（Asia、Road Safety、Hip Fracture、Survey、Alzheimer、COVID‑19、Insurance）以及真实人类实验的 Asia 网络作为评估数据。 与 BT、RC、MFAS、TSPRank 以及多种观测学习器比较，MOC 在 D_top、SHD、Precision、FPR 等指标上均显著优于基线，且在噪声鲁棒性和作为先验提升观测学习方面表现突出。 实验规模有限，仅涵盖小型网络和少量受试者；扩展到更大、密集系统及专业专家的评估仍需验证，且数据收集成本和知识稀缺性是主要挑战。

---

## 492. Coordination or Conditioning? What Parallel Decoding Loses in Diffusion Language Models

**arXiv ID:** 2612.06600 | [PDF](https://arxiv.org/pdf/2612.06600v1)

**作者:** Jipeng Li `[一作]` (University of California, Irvine), Yanning Shen `[通讯]` (University of California, Irvine)

**关键词:** `Machine Learning` `AI Code Assistant` `Transformer` `Diffusion model` `Text` `Benchmark`

本文研究扩散语言模型在并行解码（一次填充多个位置）时所产生的质量损失，并将其拆分为两个互补的缺口：协调缺口（由于位置间的独立采样导致的信息丢失）与条件缺口（每个位置被从旧预测中采样，未能充分利用已填充信息）。 创新点包括：① 在任何温度下对并行与顺序解码的差异进行精确的 KL 分解，明确两个缺口的理论来源；② 证明在低温极限下，条件缺口随温度趋近零呈 1/T 发散，而协调缺口消失；③ 设计并验证了基于验证的精确采样（speculative verification）策略，证明其在每个阶段的期望调用数最小，并与缺口直接对应；④ 在两大扩散模型（CoDA 1.7B、LLaDA 8B）上进行预注册实验，验证上述理论预测。 使用的技术包括：扩散语言模型的并行/顺序解码框架；Kullback–Leibler 散度分解；信息论中的总相关（total correlation）与条件独立性；低温 1/T 逼近与唯一最大化条件；speculative verification 的单路径采样与验证步骤；以及针对模型的温度调制（温度、核截断、贪婪解码）。 实验数据集主要包括：
- HumanEval 编程题库（约 300+ 题），
- GSM8K 算术题库（约 30+ 题），
- CoDA 1.7B 与 LLaDA 8B 两个公开扩散语言模型。 对比方法：将并行解码与顺序解码（逐词或逐子串填充）进行对比；对不同温度（0.2、0.5、1）以及不同调用大小（k=4、8）进行实验；引入验证阶段实现精确采样。性能表现：在贪婪解码下，k=4/8 的并行解码在 HumanEval 上相较顺序解码平均损失约 22.5–27.5 pass@1；协调缺口在温度从 1 降到 0.2 时从约 0.7 减至 0.05；通过验证阶段，误差几乎被消除，仅需平均 1.08–1.64 次额外调用即可达到顺序解码质量。 局限性：
- 参考分布为顺序解码而非真实数据分布，缺口虽小并不保证输出正确；
- 理论证明依赖于唯一最大化与一致性假设，实际模型可能不满足；
- 仅对两款扩散模型和有限的编程/算术任务进行了验证，缺乏更广泛的语言或多模态数据验证；
- 对核截断或浮点精度导致的等概率情况未覆盖；
- 精确采样策略在大批量并行调用时仍会产生显著额外计算开销。

---

## 493. OCAP: Online Collaborative Adapter Personalization for Mental-Health Monitoring

**arXiv ID:** 2612.07357 | [PDF](https://arxiv.org/pdf/2612.07357v1)

**作者:** Zhuoxuan Huang `[一作]` (Singapore University of Technology and Design), Zhu Sun `[通讯]` (Singapore University of Technology and Design)

**关键词:** `Machine Learning` `Classification` `Transformer` `Time Series` `Tabular` `Biomedical Data` `Multimodality`

提出了在线协同适配器个性化方法（OCAP），用于在低证据环境下实现持续自适应的心理健康监测。 创新点在于利用梯度方向进行用户分组、动态重分配以及轻量化适配器共享，显著提升有限个体数据情况下的个性化效果。 采用Transformer backbone + LoRA适配器、梯度聚类、PCA、余弦相似度和动态重分配等技术实现在线学习。 使用CES和GLOBEM两个大学生传感器+自评问卷数据集进行实验。 与多种离线与在线基线比较，在F1、准确率、召回率、AUC上均实现显著提升，尤其在前5/10条记录时提升约15%–20%。 局限包括仅在大学生样本上验证、对评估频率和缺失敏感、缺乏对行为解释以及在不同人群和设备上的泛化未知。

---

## 494. Right for the Wrong Reasons: Trivial Shortcuts in Audio Deepfake Datasets

**arXiv ID:** 2612.07089 | [PDF](https://arxiv.org/pdf/2612.07089v1)

**作者:** Nicolas M. Müller `[一作]` (Fraunhofer AISEC), Pascal Debus `[通讯]` (Fraunhofer AISEC)

**关键词:** `Sound` `Classification` `Anomaly Detection` `Convolutional Neural Network` `Audio`

对20个公开的音频深度伪造数据集进行系统审计，量化时长、静默、响度、语音内容和性别等多维快捷特征，并验证这些特征在学术与商业检测器中的影响。 首次提出多特征、跨数据集的快捷特征审计框架，揭示时长与静默等非语音特征对检测性能的隐蔽损害，并给出基于特征EER的审计报告与训练/评估建议。 使用阈值二分器、TF‑IDF/逻辑回归、WebRTC VAD、LUFS、Whisper ASR等传统特征提取技术；训练白盒深度检测器（AASIST、TCM‑ADD、Nes2Net）并在商业黑盒系统上开展截断实验。 涉及20个公开数据集，包括ASVspoof19/21/5、ADD2023、FakeOrReal、WaveFake+LJSpeech、MLAAD+M‑AILABS、LibriSeVoc、ODSS、DSD‑Corpus、SONAR、In‑The‑Wild、EchoFake、ReplayDF、ArcticEcho、SceneFake、CFAD、ArA‑DF‑2026、HAV‑DF等。 通过单特征阈值EER、模型在原始与截断音频下的误报率（FPR）以及域内/域外的准确率与FPR进行比较；结果显示单特征可达到≤35% EER，训练于快捷特征数据集的模型在短音频上误报率激增，商业检测器在CommonVoice上短音频误报率从≈0.2%升至≈2%+。 局限在于仅覆盖公开数据集，缺乏真实部署场景的多样化验证；截断实验未探讨更细粒度攻击；方法依赖手工阈值与有限特征，无法捕获所有潜在快捷特征；并未对已修复数据集的长期性能进行评估。

---

## 495. The Rank-Provenance Gap: Silent Remapping and Its Cost in Distributed LLM Training

**arXiv ID:** 2612.06664 | [PDF](https://arxiv.org/pdf/2612.06664v1)

**作者:** Weicheng Xue `[一作]` `[通讯]`, Weicheng Xue

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Optimization` `Transformer` `Large Language Model` `Mixture of Experts` `Reinforcement Learning` `Text`

本文通过源代码审计、受控启动和固定分配的性能测量，系统研究了在分布式训练中工作者最终获得的rank与期望rank之间的差距（rank‑provenance gap），并给出了一种在启动时验证已部署rank映射的检查机制。 创新点在于：①首次完整列举并追踪了16条常见的rank产生路径，揭示了不同层级（torchrun backend、框架控制器等）如何在不报错的情况下覆写用户指定的rank；②在Ascend 910C与A800两种加速平台上，量化了不同rank排序对训练步骤时延和大消息AllGather带宽的实际影响，证明了即使交叉数相同，排序仍可产生显著差异；③提出了可在生产环境中使用的“启动检查”流程，自动对比声明的host映射与实际分配。 采用的技术包括：PyTorch 2.11/2.13 torchrun命令行解析、c10d与static rendezvous后端；Ascend的verl Ray控制器IP文本排序；HCCL大消息收发基准；NCCL All‑reduce 测试；A800/NCCL All‑reduce 以及 FSDP 步骤时间采集；以及自定义的Python脚本用于提取和对比rank–host映射。 使用的主要数据集/工作负载为 Qwen3‑30B 级混合专家（Mixture‑of‑Experts）后训练阶段的 GRPO（Group Relative Policy Optimization）训练任务；在Ascend 910C 8×8 双机配置和 A800 8 节点单机配置上执行实验。 通过对不同排序（默认、阻塞、均匀、交错等）在相同硬件和参数下的训练步骤时间进行对比，计算百分比节省；在 Ascend 双机上，默认排序相对阻塞节省 12.3%（约 21.9 秒/步）；均匀排序与默认相比相差 17.46 秒/步；在单机内核内的重排序几乎无影响（<2%）。大消息 AllGather 带宽从 97–100 GB/s 降至 48–55 GB/s，表明跨机边界的通信对大消息更敏感。 局限性包括：①实验仅在单一 Ascend 910C + HCCL 与 A800 + NCCL 的两种平台上完成，无法直接推广至其他网络拓扑或加速器；②只测量了特定训练任务和步骤长度，未覆盖更大规模或不同模型的泛化情况；③未评估在出现故障时恢复时间；④启动检查机制需要用户手动启用，未内嵌于主流框架；⑤源代码审计覆盖有限分支，未必涵盖所有生产版本。

---

## 496. Revisiting the Dimension Dependence of Zeroth-Order Optimization under Hessian Trace-Norm Conditions

**arXiv ID:** 2612.06907 | [PDF](https://arxiv.org/pdf/2612.06907v1)

**作者:** Shunta Akiyama `[一作]` `[通讯]` (CyberAgent, Inc.), Shunta Akiyama (CyberAgent, Inc.)

**关键词:** `Machine Learning` `Optimization` `Convolutional Neural Network` `Transformer` `Image`

本文在无梯度信息的高维优化中，对两点高斯估计器（ZO-Gauss）给出了仅依赖点态 Hessian 迹范数的收敛分析，并通过“Twisted Valley”实例和CNN/ViT适配实验验证了其对维度的低敏感性。 创新点在于：①去除了以往需要的全局或局部曲率包络（envelope）假设；②证明在点态迹范数 H 下，ZO-Gauss 对非凸目标的 𝒪(H/T) 下降率和满足 PL 条件时的线性收敛；③提出并分析了旋转曲率的 Twisted Valley 作为维度不依赖的基准。 主要技术包括：点态 Hessian 迹范数约束、两点高斯估计的期望展开、Gaussian 结合分部积分、Bochner 及 Poincaré 相关不等式，用以消除传统分析中出现的维度因子。 使用的数据集：①自定义 Twisted Valley 函数（可扩展至 d=50,000）；②CIFAR‑10 上的三层 CNN 与小型 Vision Transformer，在源任务上预训练后冻结，仅在目标任务上训练适配器，维度从 647 增至 8,645。 与基线 ZO-Coord（随机坐标下降的零阶版本）比较，ZO-Gauss 在所有维度下保持相近的收敛速度和最终训练误差约 0.9，测试准确率 ~65%，而 ZO-Coord 随维度增大显著退化；在 Twisted Valley 实验中，ZO-Gauss 的迭代次数与 d 无关，实验表明其性能稳定。 局限性包括：①常数取值保守，导致步长上界低；②仅针对两点高斯估计器，未覆盖稀疏或子空间探测方法；③缺乏加速（如 Nesterov、重力）或自适应噪声处理的深入分析。

---

## 497. Approximation Algorithms for Weighted Dial-a-Ride

**arXiv ID:** 2612.06677 | [PDF](https://arxiv.org/pdf/2612.06677v1)

**作者:** Junhui Ye `[一作]` (Hangzhou Dianzi University), Zhi-Zhong Chen `[通讯]` (Tokyo Denki University)

**关键词:** `Data Structures and Algorithms` `Optimization`

提出了两种多项式时间近似算法，分别针对一般对称旅行时间下的最大收益 Dial‑a‑Ride 问题（CONFIGURATION）和统一旅行时间、任意收益且请求端点互不相同的情况（WEIGHTED‑TWOCHAIN），并给出了相应的近似比；同时证明了在统一单位收益情况下，除非 P=NP，否则不存在能突破 823/824 这一界限的确定性多项式时间算法。 ① 在非度量或不满足三角不等式的对称旅行时间模型中，将先前的 Segmented Best Path (SBP) 的 1/5 收益保证提升至接近 0.393 的 1−e^(−1/2) 近似；② 在统一旅行时间模型中，利用最大权匹配实现了 2/3 的近似，比现有的 1/2 贪心算法显著改进；③ 给出了 823/824 的不可逼近阈值，表明统一单位收益 Dial‑a‑Ride 在多项式时间内无法得到 PTAS。 ① CONFIGURATION：骨架枚举 + 预流放松线性规划 + 根树分解 + 受限配置集合； ② WEIGHTED‑TWOCHAIN：兼容图构造 + 预设首块枚举 + 最大权完美匹配； ③ 复杂度分析利用树包络定理、可行流求解、整数线性规划等工具。 无实验数据集，全部理论证明。 在对称旅行时间下，CONFIGURATION 取得了 1−e^(−1/2)−ε ≈ 0.393 的收益比；在统一旅行时间下，WEIGHTED‑TWOCHAIN 取得了 2/3 的收益比；这些结果均优于之前已知的 1/5 (SBP) 与 1/2 (贪心) 的保证，并与给出的 823/824 不可逼近下限相匹配。 ① CONFIGURATION 的运行时间随 1/ε 指数级增长，实际使用时受限；② WEIGHTED‑TWOCHAIN 需要请求端点互不相同；③ 两种算法均未进行实验验证；④ 对于单位收益的统一时间模型，已证明不存在 PTAS，意味着进一步改进近似比将非常困难。

---

## 498. Embedding Metagenomes via Parameter-Efficient Fine-Tuning

**arXiv ID:** 2612.07352 | [PDF](https://arxiv.org/pdf/2612.07352v1)

**作者:** Theo Karaboghossian `[一作]` (Sorbonne University), Jean-Daniel Zucker `[通讯]` (Sorbonne University)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Transformer` `Biomedical Data`

提出一种端到端的宏基因组嵌入方法，利用自监督掩码语言模型与参数高效微调（PEFT）从原始测序读段直接生成固定维度、参考无关的样本嵌入，并用于临床疾病分类。 首次将每个宏基因组视为自监督任务，通过PEFT得到的权重偏移作为样本表示；提出 prefix‑delta 自注意力读取方式；实现无需参考数据库的直接基因组表征。 采用 DNABERT‑2 基础模型，结合 prefix tuning、LoRA、ALiBi、持续预训练、PEFT、prefix‑delta self‑attention；分类器使用随机森林、TabPFN 与两层 MLP；评估采用 10‑折嵌套 CV 与 Wilcoxon 符号秩检验。 使用 Pasolli 四个疾病队列（肝硬化、炎症性肠病、肥胖、2 型糖尿病）以及 MetaCardis 数据集进行持续预训练，保证与下游任务无样本重叠。 在同一 10‑折嵌套 CV 方案下与丰度表随机森林与 TabPFN 进行比较；在 T2D 上 ROC‑AUC 较随机森林略高，IBD 与肥胖的 macro‑F1 也高于丰度表；整体性能仍未超过丰度表基准，且仅在部分指标上有显著优势。 主要限制：计算成本高（每个宏基因组需数小时 GPU 进行 PEFT 适配）；方法尚未超过传统丰度表基线；PEFT 设计和聚合方式可进一步改进；持续预训练未完全收敛；跨研究泛化与更大数据集验证尚未完成。

---

## 499. Scaling Enables Generalist Brain MRI Foundation Models

**arXiv ID:** 2612.07385 | [PDF](https://arxiv.org/pdf/2612.07385v1)

**作者:** Asbjørn Munk `[一作]` (University of Copenhagen), Mads Nielsen `[通讯]` (University of Copenhagen)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Segmentation` `Transformer` `Auto Encoder` `Biomedical Data` `Magnetic Resonance Imaging`

构建并预训练了一个名为BIG‑FOMO的3D视觉变压器基础模型家族，参数规模从约1亿到10亿不等，并在其上评估了30个医学影像任务（分类与分割），展示了在全局与局部任务上都能实现SOTA性能。 1) 通过大规模（2.8M扫描）预训练证明规模可以打破传统的分类与分割之间的权衡；2) 在同等训练样本预算下，变压器相较于卷积编码器在分割任务上获得显著更大收益；3) 引入轻量化适配方案（冻结编码器、早期融合、SegDec解码器），大幅降低再训练成本而几乎不损失性能。 使用Masked Autoencoding（MAE）与Augmentation Reversal两种自监督目标对模型进行预训练；架构为3D ViT；实验中还对比了卷积编码器（ResEnc）以及多种细化任务评估策略。 FOMO3M数据集：2.8M脑MRI体积，来自981个公开来源，涵盖44个国家；此外还使用了ADNI、AIBL、HABS‑HD、U.S. POINTER、4RTNI、FTLDNI、MCSA和neuGRID等子集进行下游任务评测。 与15种现有基础模型（包括BrainIAC、NeuroVFM、nnU‑Net等）以及任务专用基准在30个任务上比较，BIG‑FOMO‑H在全局和局部任务上平均排名分别为2.71和2.50，显著优于最强对手（nnU‑Net、nnFoundation ViT）。在有限监督和域移位的临床场景下，性能提升更为显著，且冻结编码器+轻量解码器可保留94–98%的分割精度，同时将训练 FLOPs 减少约2.5倍。 （1）在更大计算预算下模型深度/宽度的进一步扩展尚未探索，可能导致性能增速放缓；（2）仅在分类与分割任务上评估，未验证对其他任务（如报告生成）的适用性；（3）在真实临床部署与前瞻性验证方面仍缺乏实证；（4）预训练数据量对固定预算的收益有限，需进一步研究数据多样性与质量的影响。

---

## 500. Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples

**arXiv ID:** 2612.06456 | [PDF](https://arxiv.org/pdf/2612.06456v1)

**作者:** Afshin Sadeghi `[一作]` (Fraunhofer IAIS), Michael Mock `[通讯]` (Fraunhofer IAIS)

**关键词:** `Computation and Language` `Retrieval` `Explainability and Interpretability` `Graph Neural Network` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Graph` `Text` `Biomedical Data` `Benchmark`

提出一种基于知识图谱三元组的证据推理框架（Evidential Graph Reasoning），通过显式的置信度分配与Dempster–Shafer融合，得到可解释的判断并在不确定时弃权回退至无检索的LLM； 创新点在于将检索到的事实结构化为知识图谱，并为每个三元组赋予多级倾向评分和权重，使用Dempster–Shafer理论的Yager规则实现显式冲突与无信息处理；引入分层融合（H‑GBF）对共性逻辑模式（合取、链、时序、聚合、缺失否定）做组合算子，提升对复杂证据结构的处理； 技术包括：知识图谱构建（LLM式信息抽取与实体匹配）、三元组倾向与权重赋值、Dempster–Shafer基本信念分配与Yager融合、分层置信度折扣与根级顶‑k过滤、以及与LLM的缺省判决退回； 使用真实世界无筛选的 AVeriTeC（分为 Gold、Answer、Docs 三种难度）和 PubHealth 两个医学类事实验证数据集； 与无检索的Vanilla‑LLM、检索增量文本RAG、GraphRAG（摘要后LLM）等基线在四个子任务上对比。H‑GBF 在 Gold、Answer、PubHealth 上的准确率和宏F1 通常高于 RAG 和 GraphRAG，且在 Answer 上超过无检索LLM；但在 Docs（检索噪声极高）下表现不佳，且在 PubHealth 的宏F1 略低； 局限包括：Yager规则将冲突与无信息混合，导致无法区分缺乏证据与强对立证据；三元组倾向评分未校准，信念值与实际可靠性不一致；对低质量检索或大量中性三元组时缺乏有效的方向性信息；

---

## 501. h-ABCD+$o^2$: A Hypergraph Artificial Benchmark with Overlapping Communities and Outliers

**arXiv ID:** 2612.07220 | [PDF](https://arxiv.org/pdf/2612.07220v1)

**作者:** Martin Waffo Kemgne `[一作]` (L3i, La Rochelle Université), Karell Bertet `[通讯]` (L3i, La Rochelle Université)

**关键词:** `Social and Information Networks` `Generation` `Data Synthesis` `Graph`

提出一种新的层次化超图生成模型，能够在保持原有超图特性的同时，嵌入可重叠社区、异常点和度数-成员关系控制，并通过引入标签化的关联票据解决超边所有权模糊问题。 创新点在于将原本只能生成划分社区的 h-ABCD 超图模型与支持可重叠社区与异常点的几何覆盖模型结合，并设计了“标签化关联票据”机制，保证即使节点成员重叠也能为每个社区生成的超边唯一确定生成所有者；同时实现了度数、社区大小、超边大小、重叠度、异常点比例等多维度可控。 采用超图配置模型、标签化关联票据分配、隐式几何嵌入、重叠度和度数-成员相关性控制（ρ）、背景噪声参数（ξ）、超边大小调度（q_d）以及可选的简化（simple）修复算法；实现使用 Python 3.12，并通过对生成实例进行验证检查。 使用纯合成数据：在不同规模（1k~100k 节点）下根据用户指定参数生成超图；没有引入公开真实网络数据集。 通过计算重叠模块度 Q^ov_2、度分布、社区重叠比例、成员重叠度和度数-成员相关性等指标进行验证，实验显示模型能够准确实现预期分布，重叠比例随参数 η 变化而线性增长；在 100k 节点的规模下，生成时间仅为约 14 秒，且所有验证检查均通过，说明实现具有良好的可扩展性。 局限性包括：成员分配采用平衡规则，忽略成员强度差异；对可行性约束缺乏必要与充分条件分析；生成模型假设每个节点的度数-成员相关性可通过 α 调整，实际可实现的相关性受有限样本限制；模型仅支持合成数据，缺乏对真实网络的评估。

---

## 502. Phase-Aware Orchestration for Generative AI Serving at the Wireless Edge

**arXiv ID:** 2612.06571 | [PDF](https://arxiv.org/pdf/2612.06571v1)

**作者:** Ziru Chen `[一作]` (Illinois Institute of Technology), Lin X. Cai `[通讯]` (Illinois Institute of Technology)

**关键词:** `Networking and Internet Architecture` `Generation` `Optimization` `Computational Efficiency` `Text`

提出一种基于阶段感知的边缘调度策略PAEO，统筹预填、解码、KV缓存、异构计算与用户移动 将缓存预留、动态节点放置、截止时间保护的分块预填和迁移可行性判定融合到单一在线决策框架，兼顾所有到达的服务成功率 在线决策算法、线性节点评估、截止时间预留、分块预填、可行迁移判定、基于访问延迟与后备压力的放置公式 在离散事件模拟中使用合成负载，采用两台异构边缘节点、120/900-token提示、24/110-token输出，20个随机种子 与FCFS、预填优先、解码优先、静态放置等基线比较；在高负载时PAEO将JSS从47.6%提升至69.9%，在70%移动率、可用带宽时提升45.7个百分点，但在带宽受限时失效 仅为仿真研究，未考虑GPU核时序、批处理、无线信道波动或大规模拓扑，输出估计固定，适用性需在真实硬件上验证

---

## 503. GraLagGS: Physics-Aware Graph Lagrangian Dynamics for Predictive 3D Gaussian Splatting

**arXiv ID:** 2612.06543 | [PDF](https://arxiv.org/pdf/2612.06543v1)

**作者:** Shogo Sato `[一作]` (NTT, Inc.), Ryuichi Tanida `[通讯]` (NTT, Inc.)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Physics Related` `Graph Neural Network` `Gaussian Splatting` `Ordinary Differential Equation` `Point Cloud` `Graph`

提出一种基于图神经网络的拉格朗日动力学框架（GraLagGS），实现对动态3D高质量场景的可靠外推与物理编辑。 创新点在于：①引入Lagrangian图神经网络（L-GNN）直接建模粒子间交互，天然满足拉格朗日动力学；②通过网络Voronoi分区与拓扑优化构造仅约10^2个控制节点的轻量级图，兼顾计算效率与物理一致性；③在训练中结合轨迹、刚性、正交约束及光度监督，提升外推稳定性与视觉质量。 核心技术包括：动态3D高斯剖分（3DGS）、Lagrangian神经网络（LNN）、L-GNN、网络Voronoi图初始化、拓扑优化、速度-Verlet积分、光度与几何损失、时间反演与对抗编辑。 使用三大基准数据集：Dynamic Object、Dynamic Indoor Scene、NVIDIA Dynamic Scene，均涵盖刚性与柔性运动。 与多种基准（T-NeRF、D-NeRF、NSFF、DefGS、NVFi、TRACE、FreeGave、LagrangeGS）比较，GraLagGS在短期外推的PSNR/SSIM/LPIPS上均优于LagrangeGS，并在长期几何稳定性上不依赖全局刚性对齐，保持更小的扩展/崩溃幅度。 局限性包括：依赖预训练的FreeGave轨迹，难以自适应新物理交互；图结构在外推期间保持不变，无法动态更新以处理碰撞、拓扑变化。

---

## 504. HARNESS-SHIFT: Evidence-Guided Self-Modification of Agent Harnesses Under Workflow Shift

**arXiv ID:** 2612.06385 | [PDF](https://arxiv.org/pdf/2612.06385v1)

**作者:** Muralidhar Kurni `[一作]` (Anantha Lakshmi Institute of Technology & Sciences), Ramesh Krishnamaneni `[通讯]` (IBM)

**通讯引用:** 74 | [OpenAlex ID](https://openalex.org/A5114881159)

**关键词:** `Artificial Intelligence`

论文内容未提供，无法进行总结

---

## 505. Exact test-trial copies in motor-imagery EEG benchmarks: controlled effects on scores and decoder rankings, and a separate-run test of model selection

**arXiv ID:** 2612.07565 | [PDF](https://arxiv.org/pdf/2612.07565v1)

**作者:** Ali Amini `[一作]` (Kaunas University of Technology), Robertas Damaševičius `[通讯]` (Kaunas University of Technology)

**关键词:** `Machine Learning` `Classification` `Recognition` `Convolutional Neural Network` `Transformer` `Supervised Fine-Tuning` `Biomedical Data` `Time Series` `Sequential` `Benchmark`

本文研究了在脑电（EEG）运动想象解码基准中出现的测试样本的完全拷贝对解码准确率、解码器排名以及模型选择的影响，并通过一系列受控实验（固定支持身份交换、拆分半法、剂量控制和独立运行选择测试）评估了这些效应的大小与机制。 创新点在于：①首次对单个被评估试验的拷贝进行定量测量并与其“伴随”试验比较；②提出并验证了拆分半法将曝光与同跑支持分离的框架；③系统性评估了拷贝对解码器排名倒置和模型选择改变的概率，并量化了在物理上独立的新运行中产生的选择成本；④通过多种公开数据集与多种解码器实现了跨实验的再现性验证。 主要技术包括：基于Riemannian（TS+LR）和深度卷积网络（EEGNet、ShallowConvNet、TCFormer、CBraMod）的全重训练；固定支持身份交换实验；拆分半法与控制剂量的实验设计；在分层交叉验证中估计准确率、排名差异与选择损失；统计推断采用t区间、符号检验、Bootstrap置信区间与Holm多重检验校正。 使用了四个公开的运动想象EEG数据集：HS‑Stroke（中风患者，14人）、Shin2022（9人）、Lee2019（54人）以及Dreyer2023（83人）。每个数据集都包含多跑、多会话的多通道EEG记录，并对重复试验进行了严格的位识别与审计。 比较方法主要是衡量在不同实验 arm（clean、leaked、placebo）下的平衡准确率（BA）差异以及两解码器间的排名差（D）。实验结果表明：单个拷贝可使解码准确率提升1–35概率点；在HS‑Stroke中，EEGNet与ShallowConvNet的BA分别被提升9.4和19.25点，导致排名倒置；在Lee2019的剂量实验中，当拷贝比例达到0.4时，最优解码器从TS+LR变为ShallowConvNet。尽管在单独运行测试中，受污染的模型选择在物理独立的评估跑上没有显著损失，但在早停选取策略下的选择成本（约9点BA）仍存在统计不确定性。 局限性包括：①实验仅在受试者内部的重复试验上评估，无法直接说明跨受试者或跨实验室的污染影响；②解码器种类虽多，但仍未覆盖所有主流架构（如Transformer大模型的完整调优）；③数据集规模有限，尤其是HS‑Stroke与Shin2022样本数少；④部分实验依赖预设的阈值与统计检验标准，可能对结果解释产生一定的主观性。

---

## 506. REVE: Region-Aware Velocity Extrapolation for Accelerated Image Editing

**arXiv ID:** 2612.07412 | [PDF](https://arxiv.org/pdf/2612.07412v1)

**作者:** Jingxuan He `[一作]` (University of Sydney), Chang Xu `[通讯]` (University of Sydney)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Computational Efficiency` `Transformer` `Diffusion model` `Image`

提出一种无训练的加速框架REVE，用于指令驱动图像编辑模型（基于流匹配的Diffusion Transformer），通过在跳过的时间步中对速度场进行区域感知的插值与重用，从而显著降低推理延迟。 创新点包括：① 通过“速度一致性”度量区分编辑与非编辑区域；② 在非编辑区重用最近速度，在编辑区采用时间自适应的线性外推；③ 采用随时间递增的权重，使外推从结构生成到细节修饰逐步加强，兼顾细节保留与非编辑区域不失真。 使用技术：速度一致性阈值分区、局部Token重排与键值缓存、时间自适应速度外推（线性外推加权因子α(t)），与现有的缓存与插值方法（如RegionE、TaylorSeer、TeaCache）进行对比。 数据集：GEdit-Bench（606对真实图像+指令，11类编辑任务）与GIE-Bench（1000+对，9类任务）。 与五种主流无训练加速方法（TaylorSeer、TeaCache、RAS、SpotEdit、RegionE）比较，REVE在三款模型（Step1X-Edit、Boogu-Image-0.1-Edit、LongCat-Image-Edit）上均实现2.54–2.73×的速度提升，并在Semantic Consistency、Perceptual Quality、Detail Fidelity、PSNR、SSIM、LPIPS等六项指标上均优于或等同于对手，尤其在细节保留和非编辑区域不失真方面表现突出。 局限性：仅针对基于流匹配的DI模型；在非常大的跳步或复杂全局编辑场景下，外推可能仍引入轻微伪影；需要根据模型尺寸手动设定阈值τ和外推权重γ，缺乏自动调参方案。

---

## 507. Rethinking Text-First Pretraining for Audio Language Models

**arXiv ID:** 2612.06721 | [PDF](https://arxiv.org/pdf/2612.06721v1)

**作者:** Joosung Lee `[一作]` (NAVER CLOUD), Jeonghoon Kim `[通讯]` (NAVER CLOUD)

**关键词:** `Sound` `Transformer` `Large Language Model` `Mixture of Experts` `Text` `Audio` `Multimodality`

对比在固定总预训练预算下，文本优先持续预训练（CPT）与从零开始联合文本-语音预训练（SPT）的效果，探究两种训练顺序对大规模音频语言模型（LALM）的文本与语音性能平衡的影响。 首次系统地在匹配累计文本-语音标记数、预算和模型规模下比较两种训练顺序，发现从零开始的联合预训练在文本-语音平衡和音频性能稳定性上优于文本优先策略，并揭示了转移优化与更早加入语音可缩小差距的机制。 采用Qwen2.5-1.5B解码器模型与CosyVoice音频分词器，使用自定义文本+音频混合预训练目标，探索学习率调度、文本重放比例、Mixture-of-Experts（MoE）与语音生成任务的扩展。 文本数据：FineWeb-Edu 100B，音频数据：LibriSpeech、Common Voice、MLS、GigaSpeech、VoxPopuli、People's Speech 等总计约5.7B音频标记；评估使用TextBench（ARC-C、HellaSwag 等）和AudioBench（LibriSpeech、Common Voice、GigaSpeech ASR）。 通过在相同总标记数和累计文本-语音比例下训练CPT与SPT，利用三种随机种子平均、标准差评估；结果显示SPT在文本-语音权衡曲线更优，音频误差率更低且方差更小；在MoE、语音生成以及下游语音问答微调后，SPT仍保持优势。 局限性：若已有符合模型架构和词表的高质量文本预训练检查点，CPT仍可作为实用方案；研究受限于单一tokenizer组合（Qwen2.5+CosyVoice）、特定语料和任务，跨模态干扰机制尚未完全阐明；CPT的性能高度依赖转移学习调度和文本重放比例，需额外调优。

---

## 508. Beyond Translation: Testing When Culturally Adapted Bias and Toxicity Benchmarks Remain Comparable

**arXiv ID:** 2612.06498 | [PDF](https://arxiv.org/pdf/2612.06498v1)

**作者:** Klaudia-Doris Thellmann `[一作]` (Dresden University of Technology and ScaDS.AI), Michael Färber `[通讯]` (Dresden University of Technology and ScaDS.AI)

**关键词:** `Computation and Language` `Domain Adaptation` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Benchmark`

本文提出 Adaptation Validity Protocol（AVP），用于检测文化适配后的偏见与毒性基准与原始基准之间的可比性，并构建可审计的原始–适配单元匹配表。 创新点在于：① 将差异项目功能（DIF）方法引入跨语言基准可比性评估；② 提供可审计的匹配流程，确保原始与适配单元真正对应；③ 通过 AVP 生成可区分的“检测到 DIF”“未检测到 DIF”“不可测试”三种结果，帮助研究者了解结论对可比性依赖程度。 技术主要包括：差异项目功能（DIF）检验、广义估计方程（GEE）模型、Benjamini–Hochberg FDR 校正、单轮纯化（purification）以及对不同基准家庭（BBQ、RTP‑LX、HolisticBias）的模型结果进行分层统计分析。 使用了三大多语言偏见/毒性基准（BBQ 及其多语言适配、RTP‑LX、多语言 HolisticBias）以及 84 个大型语言模型（LLM）对原始与适配版本进行双向评测。 比较方法为：在每个原始–适配对中，先计算模型的总体倾向 θ（离开该对的锚点平均得分），再用 GEE 估计包含版本效应的完整模型与仅包含 θ 的简化模型的差异。若调整后 p‑值 ≤ 0.05（FDR 校正），则标记为 DIF。实验结果显示：BBQ 63.1% 单元检测到 DIF，HolisticBias 78.6%，RTP‑LX 仅 21.2% 但近一半为不可测试；即使通过人工审核，仍有大量 DIF 发生。 局限包括：仅评估已能匹配的单元，未覆盖全部适配模板；人类审计仅在 BBQ 进行了双重标注，RTP‑LX 与 HolisticBias 仅单审；LLM 样本非随机且存在架构共享；结果依赖于选定的分数尺度与 θ 的构造；DIF 仅提示差异并不说明原因；在 RTP‑LX 中可测试样本稀缺导致检验力低。

---

## 509. Same Diagnosis, Different Evidence Maps: A "Rashomon Effect" in Clinical Evidence Appraisal

**arXiv ID:** 2612.06563 | [PDF](https://arxiv.org/pdf/2612.06563v1)

**作者:** Yining Wu `[一作]` (University of Texas at Austin), Ying Ding `[通讯]` (University of Texas at Austin)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Benchmark`

本文使用 Script Concordance Test 样式的差异证据映射和六角色框架，评估八大语言模型在 MedQA 与 MedMCQA 诊断题目上对同一正确答案的证据评估差异，并通过自我消融实验检验评估评分对诊断准确性的影响。 创新点在于提出了将差异证据映射与六角色解析相结合的分析框架，首次揭示了在临床诊断中出现的 Rashomon 效应，即模型虽达成相同诊断，却对证据的相关性、强度和特异性持不同解读；并通过消融实验验证了模型自评分值与诊断敏感度之间的对应关系。 技术方法包括 SCT 风格的评分、基于评分向量的确定性六角色分配、差异证据映射构建、模型间的配对一致性评估（gold 选项、角色、全向量层面）以及对消除不同评级证据后诊断准确率的 bootstrap 置信区间估计。 使用的数据集为 MedQA（美国医学执照考试风格）与 MedMCQA（印度医学入学考试风格），均来自 MINT 子集，分别随机抽取 200 和 122 道题目。 通过比较所有 28 对模型在双方正确回答的题目上，计算 gold 选项评分一致率（0.53–0.82）、六角色一致率（0.40–0.60）和全向量一致率（≤0.44）；发现同一正确答案下模型对证据的解释差异显著，且在消融实验中，移除模型评为 +2 的证据会显著降低准确率（约 63–88%），表明高分评分与诊断敏感度相关。 主要局限包括：每道题仅一次模型运行，评分与角色未经临床专家独立验证，MedQA 与 MedMCQA 可能包含预训练数据，且仅评估已知题目，可能无法代表模型对未知临床案例的真实证据评估。

---

## 510. Adversarial stability of null-space and residual networks

**arXiv ID:** 2612.06333 | [PDF](https://arxiv.org/pdf/2612.06333v1)

**作者:** Noah Keltsch `[一作]` (University of Innsbruck), Markus Haltmeier `[通讯]` (University of Innsbruck)

**关键词:** `Machine Learning` `Adversarial Attack` `Convolutional Neural Network` `Image` `Computed Tomography`

本文通过理论分析与对抗攻击实验，研究了Null‑Space Networks（NSN）在有限角CT重建中的对抗鲁棒性，并与传统残差网络进行了比较。 创新点在于：①将NSN的误差精确分解为范围误差和零空间误差，证明范围误差等同于伪逆且可预先计算；②提出零空间误差与残差网络在相同权重下相同；③引入局部交叉平稳常数（cross‑calmness）来界定对抗攻击下零空间误差的上限，并证明该常数随零空间补全精度增加而增大，揭示准确性与鲁棒性之间的权衡。 技术方法包括：前向矩阵的SVD分解与截断、伪逆重建、U‑Net作为内部网络、对抗攻击采用ℓ₂投影梯度上升、对抗误差分解与最优信任域子问题求解、局部平稳性分析。 使用合成的有限角CT数据集：128×128像素的单椭圆与多椭圆phantom，采样角度[0°,120°)，采用ASTRA工具箱构造的投影矩阵 K_τ。 对比方法：对NSN与残差网络分别在无扰动、随机扰动、对总误差攻击、对零空间误差攻击和对范围误差攻击下的表现进行评估。实验结果显示：NSN在范围误差上与伪逆一致，对总误差攻击的鲁棒性在参考截断下略逊于残差网络，但在伪逆最优截断下可相当；在零空间误差攻击下，两者性能相近；NSN在零空间补全精度更高，但鲁棒性并未显著提升，体现了准确性与鲁棒性的权衡。 局限性包括：①仅使用合成数据和一阶对抗攻击；②对噪声放大效应未作充分处理；③截断水平的选择对结果影响显著；④局部交叉平稳常数难以精确计算，需要在训练中加以控制。

---

## 511. Efficient Software Security Evaluation: A Human-in-the-Loop Approach

**arXiv ID:** 2612.07335 | [PDF](https://arxiv.org/pdf/2612.07335v1)

**作者:** Christian Banse `[一作]` (Fraunhofer AISEC), Maximilian Kaul `[通讯]` (Fraunhofer AISEC)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Graph Neural Network` `Graph`

本文提出了一种人机交互式的安全评估方法，结合静态代码分析与手工验证，针对大型软件项目的安全姿态进行快速、可追溯的评估。 创新点在于将代码属性图（CPG）与安全需求自动化查询相结合，并通过“假设”机制让评估者在评估过程中可明确标记、接受或拒绝分析中的不确定性，从而提升评估的可靠性与可解释性。 采用的技术包括：代码属性图（CPG）构建、基于图的静态安全查询、DSL 定义需求与查询、假设管理与手工评估交互、以及集成的可视化界面。 实验数据集为 OpenStack 2024.2 版本的多模块开源项目（共 847 Python 文件、101,722 行代码），并对其安全需求与供应链规则进行评估。 方法与现有手工评估相比，自动化步骤可在 Apple M1 Pro 机器上 172 秒完成（CPG 131 秒，查询 41 秒），显著缩短评估时间；与单纯静态工具相比，增加的手工验证提升了精确度并减少误报。 局限性包括：需要手工定义概念、标签和查询，初始设置成本高；假设与误报仍需人工核查；生态系统评估未深度集成到图分析流程中；工具实现错误可能导致结果不准确。

---

## 512. UniGaussianGPT: Unified Autoregressive Understanding and Generation of Composable 3D Gaussian Scenes

**arXiv ID:** 2612.07585 | [PDF](https://arxiv.org/pdf/2612.07585v1)

**作者:** Yuchen Xie `[一作]` (Nanyang Technological University), Jiawang Bian `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Segmentation` `Transformer` `Gaussian Splatting` `Auto Encoder` `Point Cloud`

在单一自回归模型中同时实现3D高斯场景的生成与语义识别； 创新点包括：1）在共享因果状态下在每个特征标记后直接预测类别，实现生成与理解的紧密耦合；2）采用局部读出头保留跨单元上下文；3）通过3D属性监督与完整目标保持隐藏表面，解决渲染仅观测可见表面导致的空洞问题； 技术实现：自回归Transformer + 稀疏卷积自编码器 + 向量量化；局部类别读出；3D属性匹配损失；全局视觉/感知损失； 使用公开室内场景数据集3D-FRONT，构建完整家具的高斯表示作为训练目标； 与多种基准（SceneSplat、3DGS‑GBP、IGGT、SegVGGT、GaussianGPT、WorldGrow）对比，在语义分割上mIoU提升至0.578，mAcc提升至0.685；在生成与补全任务中，外观FID与布局FID均低于竞争者，完成任务CLIP对齐度最高； 局限性：需要完整家具模型作为训练目标，生成过程对计算资源要求高；仅针对室内场景，未验证跨域泛化；对稀疏/大尺寸场景的扩展尚未充分评估。

---

## 513. BLIP-Live-Jev: Learning Jev-Style Response Decision Controller for Proactive Streaming Video Assistance

**arXiv ID:** 2612.07612 | [PDF](https://arxiv.org/pdf/2612.07612v1)

**作者:** Kanchana Ranasinghe `[一作]` (Salesforce AI Research), Honglu Zhou `[通讯]` (Salesforce AI Research)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Large Language Model` `Reinforcement Learning` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

提出一种将主动视频助手的发声决策与答案生成分离的框架（When2Speak），并训练一个Jev‑style响应控制器来决定何时调用冻结的答案模型。 创新点在于：①用Jev‑style分类器直接对三种响应动作做上下文化评分，避免在每帧调用大型生成模型；②在监督+完整episode的RL训练中将响应决策与生成答案的反馈直接关联，提升时序控制；③控制器可迁移到未见的闭源API模型而无需额外调优。 主要技术包括：Jev‑style上下文指针读取、LoRA参数微调、基于GPT‑4.1的RL奖励（PAUC‑F）以及离线全episode回放；答案生成使用Qwen3.5‑35B（或API），控制器使用Qwen3.5‑2B；实现基于PyTorch + CUDA。 使用 BLIP‑Live‑780K（视频+文本标签）和 ESTP‑IT 进行训练；在 ProactiveVideoQA、ESTP‑Bench、StreamingBench 三大基准上评估。 与现有方法比较显示：在 ProactiveVideoQA 上提升 PAUC‑F 约 2–3 points，ESTP‑Bench 上达到 state‑of‑the‑art；与 Qwen3.5‑A3B 集成时局部推理速度提升 7.9×–9.0×，API 代价降低 95–96%；对未见 API（GPT‑5.6‑Sol、Gemini‑3.8‑Flash）同样实现显著性能提升。 局限性包括：在极长视频（EGO、VAD）中仍有冗余或重复生成；迁移到某些 API 模型时性能略有下降；RL 训练成本高，且对训练视频时长的上限 300 s 影响进一步提升。

---

## 514. Preserving User Agency in Preference-Driven Curation

**arXiv ID:** 2612.07531 | [PDF](https://arxiv.org/pdf/2612.07531v1)

**作者:** Philipp Grünter `[一作]` (KTH Royal Institute of Technology), Angela Fontan `[通讯]` (KTH Royal Institute of Technology)

**关键词:** `Social and Information Networks` `Recommendation System` `Reinforcement Learning` `Time Series` `Sequential`

研究了如何在算法化内容策展系统中通过设置基于KL散度的主体性约束，既能最大化用户终身奖励，又能保持用户对偏好演化的主导权；同时分析了奖励提升与选择多样性之间的权衡，并提出了递归短期规划与无模型学习的策展方法。 ①提出了“主体性约束”，通过限制策展后用户选择分布与参考分布的KL散度，保障用户偏好演化的自由度；②给出在无偏好动态和奖励信息的情况下，通过曝光函数的对数比值上限来认证该约束；③引入递归式短期规划策展器（MPC）以抑制群体同质化，并证明奖励与选择多样性的理论关系。 使用强化学习与控制理论框架：KL正则化强化学习、递归式模型预测控制（MPC）、Proximal Policy Optimization（PPO）学习；利用熵、KL散度和Wasserstein‑1距离等信息论度量来评估多样性与同质化。 实验基于仿真生成的二维线性偏好动态模型与多峰奖励函数，没有使用真实用户数据。 与无策展、无约束最优策展、短期规划策展以及PPO学习策展进行对比；结果显示：短期规划与学习策展在保持主体性的同时提升终身奖励，Wasserstein‑1距离保持在较低水平；无约束最优策展获得最高奖励但导致偏好分布高度同质化。 仅在仿真环境验证，未处理复杂非线性动态；主体性约束仅针对单步KL散度，难以捕捉长期依赖；学习策展需要事先设定曝光上限L，实际系统中估计困难；对公平性与多样性长期影响的深入分析仍待研究。

---

## 515. Rate, class, and the missing conserved quantity in language models

**arXiv ID:** 2612.07486 | [PDF](https://arxiv.org/pdf/2612.07486v1)

**作者:** Ron Yellin Bergovoy `[一作]` (KMS Lighthouse), Doron Gower `[通讯]` (KMS Lighthouse)

**关键词:** `Machine Learning` `Generation` `Transformer` `Large Language Model` `Text`

研究了语言模型中本地规则、结构属性和增长类别的关系，并在简化的transformer模型和训练好的GPT/Pythia模型上验证了理论，提出模型应保留已做承诺的“标签”作为守恒量。 引入了“率-类别”三层框架，将归一化、Dobrushin系数、守恒律分别对应到深度、位置和物理三层，证明提升率不改变类别，且提出承诺标签是语言模型需要守恒的量。 结合统计物理、马尔可夫链理论、Dobrushin系数、软最大温度、残差流动力学分析以及对interacting‑particle transformer模型的数值模拟和对训练模型的自我动力学、扰动放大、非正交性指标测量。 主要使用公共领域文本（如Common Crawl等）作为训练语料；实验中用100条公开域段落、80或160条提示模板生成的文本序列进行评估。 通过预注册规则比较残差流的指数/线性/恒定增长、误差随步长累积速率、Dobrushin系数以及模型在窗口滑动、解码方式、窗口长度等条件下承诺信息的保持率；实验结果显示现有模型在窗口内能保持承诺约一窗口长度，超出窗口后几乎丢失，验证了理论预期。 理论基于有限状态机和理想化残差流，实际模型缺乏明确守恒量；非正交性主要由值映射和掩码引入；实验仅针对GPT/Pythia系列，未证明在更大规模或不同架构中同样适用；且模型在长距离上下文中的信息衰减仍然显著。

---

## 516. PaRe: Pareto Frontier Snapshot-Based Resampling for Efficient Agent RL

**arXiv ID:** 2612.07066 | [PDF](https://arxiv.org/pdf/2612.07066v1)

**作者:** Xi Chen `[一作]` (Huawei Technologies Co., Ltd.), Yaoyuan Wang `[通讯]` (Huawei Technologies Co., Ltd.)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text` `Sequential`

开发了 PaRe，基于熵加权残差的快照重采样方法，用于多轮工具使用代理的强化学习，减少推理和工具执行成本。 通过计算终端评估标准的熵与中间步骤残差的加权，识别模型能力边界的前沿快照，从而仅在重要状态继续探索和训练。 组相对策略优化（GRPO）框架、熵加权残差评分、工作空间快照恢复、后缀重采样与损失掩码，以及 Qwen3-4B 语言模型。 在 ClawGym 环境的 ClawGym-Bench 200 个多工具任务上进行评估，基于 Qwen3-4B-Instruct-2507 与 ClawGym-Light-4B SFT 初始化。 与完整展开的 GRPO 进行对比；PaRe 在 100 步训练后 Average@3 提升 0.011、Best‑of‑3 提升 0.009，同时墙钟时间下降 8.3% 与训练 tokens 下降 12.5%，并在推理快照诊断中表现最优。 依赖任务级评估标准，难以处理无明确标准或稀疏反馈的任务；仅在工作空间快照上恢复状态，对外部不可逆交互的适用性有限。

---

## 517. EBM: Evolving Belief Memory for Continual Learning Agents

**arXiv ID:** 2612.06712 | [PDF](https://arxiv.org/pdf/2612.06712v1)

**作者:** Jiawei Ren `[一作]` (University of Wisconsin-Madison), Junjie Hu `[通讯]` (University of Wisconsin-Madison)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

提出了 Evolving Belief Memory（EBM）框架，在共享潜在结构的持续学习环境中维护和更新环境级命题的可迭代信念状态。 创新点在于将任务导向的命题生成、基于证据的验证与持久信念更新分离，并显式保留未验证命题，使其可在后续任务中重新评估和利用。 采用三角色架构（Proposer、Validator、Solver）结合大型语言模型，利用证据跟踪和状态转换规则实现非参数记忆，并通过上下文优化降低推理成本。 在适配的 CL‑Bench 数据库（Database）和扑克（Poker）持续学习任务流上进行实验。 与 ICL、ICL+ReAct、Dynamic Cheatsheet、ACE、Mem0、Tycho 等基线对比，EBM 在 Database 上获得最高平均奖励，在 Poker 上保持竞争力；重放实验显示其持久信念状态能显著提升无历史求解器的奖励；通过上下文优化可将推理成本显著降低而不损失性能。 局限性包括：仅在两种任务和三大模型上验证；信念验证依赖 LLM 的推理质量；随着任务数目增大，记忆规模和检索效率可能成为瓶颈。

---

## 518. PhyMulti3D: Physics-Guided Multimodal 3D Reconstruction via Explicit Radar-Camera Geometric Association

**arXiv ID:** 2612.06674 | [PDF](https://arxiv.org/pdf/2612.06674v1)

**作者:** Chi-Shiang Gau `[一作]` (University of California San Diego), Tara Javidi `[通讯]` (University of California San Diego)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Autonomous Driving` `Generation` `Diffusion model` `Image` `Video` `Multimodality` `Point Cloud` `Physics Related`

提出了一个训练无关、基于物理的多模态3D重建框架PhyMulti3D，能够从单张RGB图像和稀疏雷达或LiDAR测量恢复密集深度，并将其用于预训练视频扩散模型的几何条件化，显著提升新视角合成质量。 创新点在于：①通过像素级全局预滤波消除多路径和鬼影；②根据语义分割将场景划分为若干片段，并为每个片段拟合正定逆深度平面或常深度先验；③在每个片段内用分段门控的局部高斯过程对残差进行无监督细化，确保几何一致性且不需要大规模训练。 技术包括：基于相机投影的像素统计过滤、语义分割（SegFormer）、几何先验拟合（正定逆深度平面、常深度模型）、局部高斯过程回归、以及与GEN3C视频扩散模型的几何条件化。 使用View of Delft数据集，其中包含同步的摄像头、汽车雷达和LiDAR测量，评估了50个随机场景。 与RadarCamDepth、CompletionFormer以及平面先验局部GP等基线比较，雷达输入下MAE为5.42 m，LiDAR输入下MAE为3.08 m，均低于基线，且在新视角合成任务中相对于单视图单目深度条件化提升PSNR/SSIM约22%/12%，并将LPIPS/FID/时序LPIPS分别降低32%/59%/62%。 局限性包括：依赖语义分割质量、对平面或常深度假设的适用性、像素级统计过滤对固定传感器配置的依赖，以及在动态、复杂表面或多路径严重的环境中仍可能出现误差。

---

## 519. On the Nonexistence of Candidate Comparison Methods for Minimum Solutions of the Counterfeit Coin Problems

**arXiv ID:** 2612.06862 | [PDF](https://arxiv.org/pdf/2612.06862v1)

**作者:** Takehiro Tokuda `[一作]` (Tokyo Institute of Technology), Yoshimichi Watanabe `[通讯]` (University of Yamanashi)

**关键词:** `Discrete Mathematics`

针对伪币问题，提出整数不等式方法来证明候选比较方法无法构造最优解，并给出构造最优解的一般方法。 证明了候选比较方法在没有已知真币的情况下无法得到最小测量方案，首次使用整数不等式来刻画每一次称重的候选数变化，并提供了使用最多一枚真币即可构造最优解的策略。 整数不等式、候选数划分、三分法、标准/普通/特殊划分、配对划分等理论工具。 无。 无实验比较，结果为理论证明。 局限在于仅证明了在没有已知真币时候选比较方法无效，未给出最优解的具体算法实现细节；对实际问题的适用性与复杂度未作评估。

---

## 520. Unlabeled Prompt Optimization Through Multi-Agent Clustering of Execution Trajectories

**arXiv ID:** 2612.06387 | [PDF](https://arxiv.org/pdf/2612.06387v1)

**作者:** Sean Paul Bergeron `[一作]` (Cisco AI Defense), Konstantin Berlin `[通讯]` (Cisco AI Defense)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Tabular`

提出了一种无标签提示优化（UPO）方法，通过让LLM代理聚类执行轨迹形成洞察（insight），并让审阅者基于这些洞察而非单个样本进行反馈，以此来优化模型的指令集。 创新点在于：①用洞察代替样本标签，显著降低人工标注需求；②让代理自动进行轨迹聚类和洞察生成；③通过洞察反馈实现指令集的迭代改进，减少数百到数千个样本的标注工作。 采用的技术包括：大规模LLM（Claude Opus、Claude Haiku、GPT‑5.6 Luna）作为反思与执行模型；执行轨迹收集与聚类；洞察合同（Insight Contract）与四类洞察类型；审阅者交互式反馈；以及基于SQL、执行、评估等工具的代理工作流。 使用的评测数据集共六个：CodeXGLUE（代码漏洞二分类）、AEGIS 2.0（多标签内容安全分类）、SearchQA（问答生成）、IFBench（指令跟随生成）、SpreadsheetBench（电子表格操作）以及OfficeQA（多文档推理）。 与GEPA和SkillOpt两种基线进行对比，UPO在所有12个任务-执行器组合上保持竞争或更优的性能，同时在审阅单元上实现了最多195倍、平均73倍的缩减，成本亦显著下降。 局限性包括：对执行器模型的底层能力依赖较大，部分任务（如CodeXGLUE使用GPT‑5.6 Luna）无法超越种子指令集；洞察生成与评估仍需高质量LLM；在极端小数据集或高复杂度任务时，洞察数量可能不足以覆盖所有关键边界；且仍需人工审阅以确保任务意图对齐。

---

## 521. Logical Ecumenism

**arXiv ID:** 2612.06346 | [PDF](https://arxiv.org/pdf/2612.06346v1)

**作者:** Victor Barroso-Nascimento `[一作]` `[通讯]` (Pontifical Catholic University of Rio de Janeiro), Victor Barroso-Nascimento (Pontifical Catholic University of Rio de Janeiro)

**关键词:** `Logic in Computer Science`

论文研究了逻辑学中的多元主义与单一主义，提出并阐述了“逻辑统一主义（ecumenism）”的概念，构造了多种生态系统（CIE、PE、PME、IME）以实现经典、直觉主义和最小逻辑的互相融合与互译； 创新点在于：①首次系统化定义“逻辑统一主义”及其语言扩展；②提出推理层次（inferentialist）与一般化层次（generalist）两种构造方案；③通过引入经典子脚标和专用算子，给出归约与标准化的证明框架；④给出多种翻译函数实现三种逻辑间的互译与保守性结果； 技术方法主要包括：自然演绎系统的定义与改造、推理规则的扩展、子脚标与归约度量的引入、翻译函数与等价证明、归约与标准化证明技术、子公式原则与正则化等； 论文为纯理论工作，不使用外部数据集； 通过构造等价证明、归约与标准化定理以及子公式原则，展示了各个系统之间的互译与等价关系，验证了归约与标准化性质的保守性；在性能方面（如证明长度、归约复杂度）讨论仅限于理论复杂度，没有实验数据； 局限性包括：①对普遍量化与特殊算子处理仍存在困难，特别是经典引入子脚标对全称量化的不可避免约束；②归约度量与证明复杂度的提升仍未完全解决；③缺乏对实际应用场景（如计算机科学、人工智能）的验证；④理论构造相对繁复，易导致实践中的实现难度。

---

## 522. Optimal Regret-Inference Tradeoffs in Bandits: A Geometric Characterization

**arXiv ID:** 2612.06557 | [PDF](https://arxiv.org/pdf/2612.06557v1)

**作者:** Wanteng Ma `[一作]` (University of Pennsylvania), Yuting Wei `[通讯]` (University of Pennsylvania)

**关键词:** `Machine Learning` `Reinforcement Learning`

本文通过理论分析，首次统一描述了在线决策（博弈）中最小化累计后悔与置信区间长度之间的最优权衡，并给出了多种常见模型（两臂、K臂、线性、非参数 Hölder 平滑）下的下界与可实现上界。 创新点在于提出了“惩罚分离系数”（regret‑priced separation coefficient）这一几何量，能够捕捉采样决策对信息获取与后悔成本的双重影响；利用该系数得到通用的下界，随后构造相匹配的算法，实现下界的可达性。 主要技术包括：几何扰动族构造、KL 散度与两点检验、能量预算（design energy）与价格（price）关系、回报分布的可分性、UCB 与均匀抽样的组合、以及在非参数设置下的尺度指数（scale exponent）与 Hölder 逼近。 本工作为理论工作，不使用任何实测数据集，所有结果均在假设模型（高斯噪声、已知 σ 等）下证明。 作者通过与经典 UCB、均匀抽样、以及已知参数下的最优采样分配进行对比，证明其提出的算法在满足覆盖置信度的前提下，其 regret·interval‑length 的乘积可达到下界所示的最优阶（如 σ√Δ、σ∑|ξ|√Δ、σ√d、σ^{2β/(2β+d)} 等），与 UCB 或单纯均匀抽样相比，取得了更优的后悔/置信区间平衡。 主要限制包括：需要预先知道噪声方差、奖励函数的光滑度或离散结构；在 K 臂或线性模型中若加载向量未知，只能给出对所有单元加载的均匀有效置信区间，导致更高的后悔成本；对稀疏高维线性博弈的最优权衡尚未解决；此外，算法依赖于已知的奖励差距或估计区间长度，实际应用中需进一步自适应。

---

## 523. Bayesian Models for Clinical Decisions over Multi-Modal Data in Oncology

**arXiv ID:** 2612.06564 | [PDF](https://arxiv.org/pdf/2612.06564v1)

**作者:** Marija Pizurica `[一作]` (Stanford University), Olivier Gevaert `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Classification` `Recommendation System` `Explainability and Interpretability` `Transformer` `Large Language Model` `Multimodality` `Biomedical Data` `Image` `Tabular` `Magnetic Resonance Imaging` `Computed Tomography` `Electronic Health Records`

本文构建并评估了两种临床决策代理：小型贝叶斯网络BRYCE与多模态医学LLM MedGemma 27B，比较它们在肾细胞癌和胶质母细胞瘤两种肿瘤的后期治疗决策中的预测、校准、决策质量及模态获取成本。 创新点在于：①在相同的患者数据、成本与伤害框架下，将LLM与专门训练的贝叶斯模型直接对比；②将多模态基础模型（MERLIN、BrainG3N、SEQUOIA）作为特征提取器，形成可解释的概率决策；③引入虚拟RNA（从数字化病理图像预测转录组）评估其成本效益；④对LLM的推理可信度进行系统的反事实实验。 使用技术包括：贝叶斯网络学习（EM与L2逻辑回归探针）、多模态基础模型特征提取、MedGemma 27B本地推理、成本效益分析（期望伤害与信息价值计算）、校准与对数损失评估、对话式决策任务与直接任务对比。 主要数据集为TCGA-KIRC、TCGA-GBM（内部验证）和CPTAC-CCRCC、CPTAC-GBM（外部测试），包含临床参数、CT/MRI影像、H&E切片虚拟RNA以及测序RNA。 比较方法采用配对5折交叉验证、删失D jackknife区间，评估AUC、C-index、对数损失、真实伤害和信息获取的花费+伤害。结果显示BRYCE在预测准确性（AUC+0.05、C-index+0.05）和决策成本方面优于MedGemma，后者在风险估计和治疗过度方面表现不佳。 主要局限包括：MedGemma缺乏对数据集的校准与成本敏感性，无法充分利用影像与虚拟RNA；贝叶斯网络结构过于简化，可能忽略更复杂的因果关系；实验仅覆盖两种癌症与有限样本，难以推广至更广泛的临床情境。

---

## 524. Evolutionary In-Context Learning for Classification with Large Language Models

**arXiv ID:** 2612.07400 | [PDF](https://arxiv.org/pdf/2612.07400v1)

**作者:** María Peñasco `[一作]` (University of Murcia), Fernando Jiménez `[通讯]` (University of Murcia)

**关键词:** `Computation and Language` `Classification` `Transformer` `Large Language Model` `Prompt Engineering` `Tabular`

构建了一个面向表格分类的进化式上下文学习框架，利用预训练大型语言模型（LLM）通过在模型上下文中优化指令和少量示例来实现无参数调优的分类。 创新点包括：① 将自然语言指令与示例选择视为混合表示（P,B）进行联合进化；② 采用LLM驱动的语义交叉/变异算子和传统二进制算子共同搜索；③ 引入适配器（缓存、批处理、恢复策略）降低重复推理成本；④ 采用先验优先的字典序目标以兼顾准确率和示例数量；⑤ 对随机性进行可控管理，实现实验可复现。 主要技术：进化算法（GA）与遗传算子；LLM语义生成与推理；批量推理、结果缓存与故障恢复；字典序适应度评估；控制随机种子实现可复现；嵌套交叉验证与统计显著性检验。 实验使用经典表格数据集Iris（150条，4特征）和Seeds（210条，7特征），并构造三种语义表示（完整语义、匿名属性、匿名属性/类别）。 比较方法：在相同的10折外层交叉验证下，将该框架与7种传统机器学习分类器（LR、DT、RF、SVM、kNN、MLP、XGB）进行基于平均准确率的对比。结果显示：在Iris上使用大型商业LLM（Qwen3.8‑27B）能达到或超过传统方法，且运行时约为几百秒；在Seeds上本地8B模型表现逊色，出现显著泛化差距；通过正则化与类覆盖修复可部分缓解过拟合。 局限性：1）性能高度依赖LLM规模与质量，8B本地模型泛化差；2）进化过程易过拟合验证集，导致测试误差增大；3）大量LLM推理导致计算成本与费用较高；4）实验仅覆盖两小型数据集，缺乏对更大复杂数据的验证；5）语义变异算子对提示质量敏感，易受模型偏差影响。

---

## 525. Assess, Then Answer: Limiting Over-Refusal in Multilingual Safety Self-Distillation

**arXiv ID:** 2612.07023 | [PDF](https://arxiv.org/pdf/2612.07023v1)

**作者:** Maxim Iziumov `[一作]` (Innopolis University), Ivan Titov `[通讯]` (University of Edinburgh)

**关键词:** `Artificial Intelligence` `Safty and Privacy` `Transformer` `Large Language Model` `Knowledge Distillation` `Prompt Engineering` `Text`

研究了在多语言环境中将英语安全评估迁移到其他语言，提出了 Assess-Then-Answer（ATA）方法，通过将安全评估与答复分离来实现自监督蒸馏。 创新点在于教师接收结构化安全指导（包含是否拒绝、可包含信息等），从而在降低过度拒绝率的同时保持对有害请求的抑制。 使用了冻结的 backbone 作为安全评估器与教师、JSON 结构化安全指导、OPRO 进行提示优化以及逆 KL 的 on‑policy self‑distillation 目标。 使用 XSafety、IndicGuard 等多语言提示数据，并通过 MultiJail、LinguaSafe、IndicSafe、MMMLU、MILU 等评估集进行实验。 与标准 MSD、xSFT、xDPO、xSimPO 等方法对比，ATA 在 Qwen2.5、Qwen3.5、Ministral 三大后端模型上显著降低过度拒绝率，攻击成功率保持在约 1% 左右，并在 MMLU/MILU 维持或提升了通用能力。 局限性包括实验仅覆盖十种语言、单一随机种子、未评估对抗攻击鲁棒性、自动生成的安全标签可能存在错误、未充分考虑文化差异导致的安全判断差异。

---

## 526. F$^{2}$DFNet: Frequency Feature Decomposition and Fusion Network With Differential Feature Enhancement for Optical-SAR Oriented Object Detection

**arXiv ID:** 2612.06784 | [PDF](https://arxiv.org/pdf/2612.06784v1)

**作者:** Guohui Zhang `[一作]` (Northwestern Polytechnical University), Xiuwei Zhang `[通讯]` (Northwestern Polytechnical University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Convolutional Neural Network` `Multimodality`

提出了F^2DFNet，一种针对光学–SAR定向目标检测的网络，包含差分特征增强、频率分解和层次融合模块； 创新点包括利用平均与绝对差的自适应融合提取差分特征、在空间域通过深度可分卷积实现低高频分解，以及在不同频率分支中自适应平衡光学与SAR贡献的层次融合； 使用了YOLO11骨干、跨模态平均/差分特征构造、深度可分卷积+Softmax权重、方向卷积、组池化+MLP通道注意、概率IoU与分布焦点损失等技术； 在M4‑SAR、OGSOD‑1.0和OGSOD‑2.0这三个公开光学–SAR检测基准数据集上进行评估； 与单模态YOLO系列、COMO、MHFNet、CFT、CALNet、CSSA、CMADet、ICAFusion、MMI‑Det及E2E‑OSDet等方法对比，F^2DFNet在mAP上分别达91.5%、97.9%和97.4%，显著优于前沿方法； 局限性在于计算开销较大（FLOPs最高）、对极小或密集目标仍存在漏检，且频率分解与融合模块的实现复杂度较高。

---

## 527. ChunkingVDR: Bridging Page-Level and Token-Level Visual Document Retrieval with Structured Page Chunks

**arXiv ID:** 2612.07150 | [PDF](https://arxiv.org/pdf/2612.07150v1)

**作者:** Zeliang Li `[一作]` (South China University of Technology), Xiangmin Xu `[通讯]` (Foshan University)

**关键词:** `Information Retrieval` `Retrieval` `Transformer` `Vision Language Model` `Contrastive Learning` `Multimodality`

提出ChunkingVDR框架，利用轴向分块金字塔和轻量残差对齐适配器实现分块级别的视觉文档检索。 通过把整页拆分为多尺度水平和垂直块，既保持局部证据可检索，又保持单向量效率，避免高成本的多向量交互。 使用Axial Chunking Pyramid、轻量残差对齐Adapter与MN-InfoNCE对齐、两路多尺度检索（TMR）以及Vision‑Language模型作为基础嵌入。 在ViDoRe v3 benchmark（8个领域共14,514问答和19,252页）上进行训练与评估。 与多向量Token级模型和单向量页面模型比较，ChunkingVDR在8B版本取得平均NDCG@10提升约2.1点，近乎匹配最佳Token级模型，同时存储和延迟仅为其1.99%与12.05%。 仍依赖预训练VLM的全页表达，分块方案对不同排版可能不够灵活，且适配器训练仅在单模型上，未验证跨模型泛化。

---

## 528. Capacitated Sum of Radii: Improved FPT Approximations and Hardness Bounds

**arXiv ID:** 2612.07177 | [PDF](https://arxiv.org/pdf/2612.07177v1)

**作者:** Han Dai `[一作]` (Nanjing University), Shi Li `[通讯]` (Nanjing University)

**关键词:** `Data Structures and Algorithms` `Optimization`

研究了在供应商模型下的容量约束聚类问题——求解在给定设施预算k内，分配所有客户以最小化服务半径之和，并提出多种固定参数近似算法以及对应的硬/软容量与异常值扩展； 首次给出统一硬容量下的 (3‑ε) 近似不可行性证明，并实现了在该模型中从 (5+ε) 到 (3+ε) 再到 (3.795+ε) 的 FPT 近似结果，显著改进了之前的 (3+2√2+ε) 等上界； 主要技术包括稠密球搜索、等容量交换、阈值分割、最大流可行性检查以及对 oracle 结果的枚举/采样； 该工作完全是理论分析，没有使用具体数据集； 在理论上，所提出的算法在固定参数k下实现了比以往更低的近似因子；与之前的 (3+2√2+ε) 或 (4+ε) 方案相比，得到的 (3+ε)（随机）和 (3.795+ε)（软容量）更优； 局限在于算法仍为理论实现，依赖 oracle 或巨量枚举，实际运行时间指数级，对大规模实例不具备可行性。

---

## 529. Differentiation-Fourier Duality:Frequency-Resident Training for Fourier Neural Operators

**arXiv ID:** 2612.06640 | [PDF](https://arxiv.org/pdf/2612.06640v1)

**作者:** Xinyang Wen `[一作]` `[通讯]`, Xinyang Wen

**关键词:** `Machine Learning` `Computational Efficiency` `Ordinary Differential Equation` `Physics Related` `Benchmark`

实现了基于频域闭合的 Fourier Neural Operator（FNO）训练，使用频谱驻留与融合的前向/反向核，显著降低了 GPU 内存和计算时间开销。 提出梯度本身为截断频谱运算，利用此属性实现频谱驻留与融合后向，极大压缩反向梯度存储。 采用截断 DFT 以矩阵乘积形式、Tensor Core FP16 矩阵乘法、Triton 自定义核、on‑chip 逐块重计算、自动微分闭合等技术。 在 The Well 的九个 2D PDE 数据集（如 Navier–Stokes、Shallow Water、Turbulent Radiative Layer 等）上进行评估。 与 neuraloperator 及其多种基线配置对比，DFD 在 A100/H200 上实现 2.4–3.5× 的训练速度提升，内存减少 3.5–3.8×；在 1024² 上训练步长 16× 更快、22× 更少内存。 局限于单 GPU、二维 FNO、点式跳连接需保留输入、仅支持二进制模式计数；不支持多 GPU 分布式、三维 FNO、非 power‑of‑two 频谱数量。

---

## 530. MINT: Modality-Interaction Transition Matching for Multimodal Dataset Distillation

**arXiv ID:** 2612.07069 | [PDF](https://arxiv.org/pdf/2612.07069v1)

**作者:** Anqi Zhao `[一作]` (University of Electronic Science and Technology of China), Joey Tianyi Zhou `[通讯]` (Singapore Management University)

**关键词:** `Computer Vision and Pattern Recognition` `Knowledge Distillation` `Retrieval` `Transformer` `Vision Language Model` `Image` `Text` `Multimodality`

研究多模态数据集蒸馏，提出MINT框架，在保留参数匹配的基础上加入跨模态交互转移一致性监督，以更好保留图像-文本关系。 发现参数匹配误差与跨模态关系变化不对应，提出跨模态交互代理并对其转移方向进行匹配，解决“参数–关系不匹配”问题。 使用交互代理（图像与文本投影矩阵的双线性乘积）和Frobenius相似度损失；通过阶段对齐的教师平均与同步球面混合（SHM）增强目标与训练信号。 在 Flickr30K 和 MS-COCO 图文检索数据集上进行实验，评估检索召回率 (IR@K / TR@K)。 与多种基准（随机、K-Center、MTT-VL、TESLA、LoRS、CovMatch、RepBlend、APM 等）对比，在 100 对合成样本时，MINT 在 IR@10、TR@10 上分别提升约 6–8%；在所有预算下均保持最优或最接近最优性能，且训练成本仅略高。 局限在于仍依赖教师轨迹平均与交互代理的线性近似，可能在更大规模或多任务设置下效果下降，且对教师模型的选择与超参数敏感。

---

## 531. Physics-Aware Generative Trajectory Planning at the Limits of Vehicle Handling

**arXiv ID:** 2612.06910 | [PDF](https://arxiv.org/pdf/2612.06910v1)

**作者:** Seokjun Lee `[一作]` (Korea Advanced Institute of Science and Technology), Seung-Hyun Kong `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Flow-based Model` `Reinforcement Learning` `Time Series` `Sequential` `Physics Related`

提出一种物理感知的流匹配轨迹规划器，能够在车辆极限操控下生成可执行且可认证的路径 创新点在于去相关化且初始状态约束的轨迹表示、终端投影结合可微车辆可行性模型，以及监督学习+强化微调驱动的可行性学习，使规划在高负载下保持高认证率、低延迟和闭环可靠执行 使用流匹配生成网络、可微逆动力学与摩擦楔形约束、线性二次规划终端投影、可微可行性模型、强化学习微调（FPO/PPO）以及基于单轨模型的NMPC跟踪 在Assetto Corsa模拟器中使用BMW M4车辆，对14条训练赛道（共778k上下文）和未见的Nürburgring GP赛道进行训练与验证，并用BMW E92 M3在Magione漂移数据测试鲁棒性 与10种扩散/流基约束强制方法对比，所提方法开放循环认证率达97.7%/99.8%，平均延迟仅65 ms；闭环驾驶时几乎无重置（1/384 km），相较于其他方法提升多倍的可靠性 结果受可微可行性模型准确度限制，极端操控外的动力学假设仍存在不确定性，且尚未在真实车辆上完成验证

---

## 532. CURRY: A Vision-Conditioned Residual Learning Framework for Agile Whole-Body Loco-Manipulation

**arXiv ID:** 2612.06923 | [PDF](https://arxiv.org/pdf/2612.06923v1)

**作者:** Zhixing Zhang `[一作]` (Hong Kong University of Science and Technology), Ping Tan `[通讯]` (Shenzhen Loop Area Institute)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `Convolutional Neural Network` `Image`

训练了一个名为CURRY的残差学习框架，利用已训练的本体感知基础策略，在仿真与真实Unitree G1上仅用深度图像对动作做视觉修正，实现盒子抓取-放置、球捕捉-投掷和单手运球等全身动态交互任务。 将视觉信息作为残差修正器注入稳定的本体感知策略，而非从零学习完整的视觉‑动作映射，采用三阶段流程（基础策略→教师策略→残差策略）并通过行为克隆直接监督残差动作，从而降低计算与样本成本并保持基础动作稳定性。 使用PPO训练基础与教师策略；采用DeFM‑ResNet18视觉编码器提取高分辨率深度特征；利用行为克隆学习残差策略；在Isaac Gym、XGen、HumanX等仿真环境中实现50 Hz实时控制。 自建仿真数据集，来源于XGen/HumanX参考动作生成的运动轨迹；在仿真中收集包含深度图像、姿态信息以及基础与教师动作差值的数据；未使用公开数据集。 与Base、教师上限、直接视觉BC、视觉DAgger、视觉RL等基线进行对比；在三项任务中，Visual Residual BC在模拟下取得86.0%、95.5%、50.5%的成功率，基本接近教师上限，显著优于其他方法；在真实世界中成功完成抓取与投掷，运球因视角与噪声限制未能成功。 受限于深度摄像机的视角范围和噪声，导致对高度动态、需要精准手球交互的任务（如运球）在仿真‑真实迁移中表现不足；框架依赖基础策略的稳定性，若基础策略性能不佳则难以弥补。

---

## 533. GroundedPPT: From Slide Images to Editable PowerPoint via Relation-Aware Reconstruction and Render-Guided Local Refinement

**arXiv ID:** 2612.06764 | [PDF](https://arxiv.org/pdf/2612.06764v1)

**作者:** Kun Zhou `[一作]`, Weijia Jia `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Restoration` `Generation` `Recognition` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Text` `Multimodality`

提出了GroundedPPT框架，能从单张幻灯片截图恢复可编辑的PowerPoint文件，保留文字、形状、连接线和必要的局部图片，并通过层级、连接关系和层次顺序组织元素。 创新点在于：①对四种元素类型进行分阶段单独恢复，②使用包含层次、连接附件和前后顺序三种关系的因子化关系建模，③利用渲染差异和对象隐藏渲染证据进行局部修复，并通过验证与回滚机制确保修复不会破坏已有内容。 技术方法包括：多模态大语言模型（GPT‑5.5）用于文本、形状、连接线和图像区域的检测与生成；构建对象索引图像以辅助关系推断；在Microsoft PowerPoint中渲染对比并生成对象隐藏渲染；对象本地修复与验证算法。 使用GroundedPPT‑Bench，共300张幻灯片（154份演示文稿）作为测试集，包含文本、形状、连接线与图像等多样化内容。 与GPT‑5.5代码代理、SlideCoder、Images2Slides等四个基线以及Image‑only复制对照进行比较，GroundedPPT在视觉相似度（SSIM↑19%，LPIPS↓61%）、文本恢复（CER↓53%）、布局与形状/连接线F1提升（约+25%）等多项指标上均优于所有外部基线，且“过度图像覆盖”仅2.6%。 局限性包括：无法恢复未受支持的PowerPoint功能或精确的源对象树；对模型推理和渲染环境的依赖；在极复杂图形或高度细节的图像区域仍可能需要手动修正。

---

## 534. Training-Free Channel Denoising for Semantic Communication via Orthogonal Precoding

**arXiv ID:** 2612.06743 | [PDF](https://arxiv.org/pdf/2612.06743v1)

**作者:** Zhiyuan Xi `[一作]` (Nanjing University of Aeronautics and Astronautics), Yuanyuan Xu `[通讯]` (Hohai University)

**关键词:** `Information Theory` `Restoration` `Diffusion model` `Score-based Model` `Image`

提出一种训练‑free 的随机 Hadamard 预编码，结合噪声匹配的扩散解码，能在噪声、衰落、丢包和低精度量化等多种通信失真下，用极少的扩散步骤恢复语义图像。 创新点：①通过随机 Hadamard 预编码将局部符号误差扩散为近高斯分布，使原本为 Gaussian 训练的扩散模型在非高斯干扰下仍能有效去噪；②利用残差能量估计动态匹配扩散起始步；③在扩散后投影一致性约束，进一步提升重建质量。 技术要点：随机 Hadamard 预编码与逆变换、残差 RMS 估计、噪声匹配的起始时间选择、冻结的扩散模型（DiT、SiT、CDDM）、量化校准、丢包处理、一致性投影。 使用 ImageNet‑200 子集（256×256）作为验证集，另外使用分离的训练图像做量化校准。 方法对比：在 AWGN、Rayleigh 块衰落、稀疏脉冲、25% burst erasures、1‑bit/2‑bit 量化等场景下，与直接/预编码传输及不同步数的冻结扩散模型进行 PSNR/LPIPS 比较。结果显示：预编码+1 步扩散在 25% burst erasures 下提升约 3.7 dB PSNR，LPIPS 降 18%；在 1‑bit 量化下提升约 3.9 dB PSNR，LPIPS 降 12%；相比 93 步基线，消耗仅 1–4% 计算预算即可获得显著提升。 局限性：依赖准确的残差噪声估计；对极端脉冲或高失真场景仍需多步去噪；预编码对码率/符号数的灵活性有限；需要共享随机种子和校准数据；在大规模多用户或 MIMO 系统中的表现尚未验证。

---

## 535. Undecidability of Tiling by Convex Prototiles

**arXiv ID:** 2612.06357 | [PDF](https://arxiv.org/pdf/2612.06357v1)

**作者:** Aleksa Džuklevski `[一作]` (Charles University), Aleksa Džuklevski `[通讯]` (Charles University)

**通讯引用:** 9 | [OpenAlex ID](https://openalex.org/A5092378581)

**关键词:** `Discrete Mathematics`

构造了将任意Wang方块集转化为凸多边形拼板集合的几何方法，证明凸多边形的铺砖问题是不可判定的。 首次将不可判定性从一般Wang方块推广到仅使用凸多边形，且构造出6倍于原方块数的凸多边形集合。 使用几何拆分、凸多边形角度与边长唯一性约束、颜色对应的凸五边形拆分等技术实现编码。 无具体数据集，属于纯理论证明。 未进行实验比较，性能评估不适用；证明以数学归约为核心。 构造的凸多边形集合尺寸可能随原Wang集合规模而显著增大，尚未确定固定尺寸凸多边形铺砖问题的可判定性。

---

## 536. CausalNarrative: Benchmarking Counterfactual Reasoning in Large Language Models with Corresponding Rules and Narratives

**arXiv ID:** 2612.07472 | [PDF](https://arxiv.org/pdf/2612.07472v1)

**作者:** Bowen Deng `[一作]` (Sun Yat-sen University), Daifeng Li `[通讯]` (Sun Yat-sen University)

**关键词:** `Computation and Language` `Benchmark` `Transformer` `Large Language Model` `Text`

设计并构建了CausalNarrative基准，用1,000个基于结构因果模型的正式解答及其对应的规则文本和三种自然叙事文本，评估LLM在规则与叙事中的反事实推理准确性。 首次将同一因果问题以规则和自然叙事两种表示方式进行对照，利用诊断证据与少数反例区分决定性与可疑答案，并通过人类审核验证答案保持一致性。 使用结构因果模型（SCM）与枚举求解获得黄金答案，采用LLM（Kimi、DeepSeek、GLM）进行推理，并结合自然语言生成器和人工标注进行评测。 构成了4,000个评测文本（1,000条规则+3,000条叙事）、1,000条扩展规则文本以及600条人工审核样本，全部基于同一套结构因果模型和诊断证据。 通过多次重复评测对比规则文本、自然叙事和扩展规则的准确率与宏F1，结果显示规则文本准确率≈97%，叙事≈32%，扩展规则≈97%，说明文本长度并非导致性能差距的主要原因。 实验仅覆盖单一领域（设备故障）和布尔型结构因果模型，缺乏对不同因果结构、语言复杂度或多模态输入的泛化；且未进一步定位导致叙事性能低下的具体推理错误。

---

## 537. Motion-Language Alignment Without Paired Motion-Text Supervision

**arXiv ID:** 2612.06960 | [PDF](https://arxiv.org/pdf/2612.06960v1)

**作者:** Kaname Yokoyama `[一作]` (Toyota Technological Institute), Norimichi Ukita `[通讯]` (Toyota Technological Institute)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Graph Neural Network` `Vision-Language-Action Model` `Contrastive Learning` `Video` `Text` `Graph`

利用预训练的冻结视频‑语言模型（VLEM）与自动构造的运动‑视频对进行知识迁移，并通过骨骼运动学（Kinematic‑to‑Language Grounding, KLG）在不使用运动‑文本配对的情况下学习运动与语言的共享嵌入空间。 ① 通过视频中介实现无运动‑文本注释的知识转移；② KLG 用骨骼运动学生成的软属性目标，对运动嵌入直接对齐语言语义轴，显著提升身体空间属性的语言 grounding；③ 统一 COCO 骨架格式，使 2D 与 3D 动作可共同训练；④ 引入 Frozen‑Teacher Bank 和 CSLS 以缓解 hubness。 预训练的 VLEM（WeMM‑Embedding‑9B）、掩码姿势重建的 Pose Encoder、Transformer 运动编码器、InfoNCE 对比损失、Frozen‑Teacher Bank（额外负样本）、CSLS 归一化、KLG 正则化、数据增强与多任务联合训练。 HumanML3D、SnapMoGen、Motion‑X、NTU RGB+D 120、PerMo‑Emotion 等，涵盖 2D 与 3D 动作，自动生成运动‑视频对。 与多种监督 MoLEM（Guo, TMR, MoPatches, SGAR, LAVIMO, MotionCLIP 等）在三组零样本检索（Motion‑X、SnapMoGen、PerMo‑Emotion）以及 HumanML3D 的内部检索进行对比。无运动‑文本注释的模型在零样本检索上普遍超越基线，R@1 提升 8–12 点；在内部检索中表现接近最强监督模型，使用 5% 训练数据微调后可超越部分监督模型；KLG 在身体属性分类与检索精度上带来 10–15% 的提升。 仍落后于最先进的监督模型在内部检索的表现；对 VLEM 的潜在局限性未完全探究；KLG 仅针对 3D 动作，无法完全覆盖 2D 数据；细粒度动作描述的表达仍有限；视频‑动作对应误差对性能的影响尚需进一步评估。

---

## 538. Ranking Beyond Retrieval: Bounded Personalization, LLM Reranking and Exact-Name Resolution for Enterprise MCP Tool Discovery

**arXiv ID:** 2612.06553 | [PDF](https://arxiv.org/pdf/2612.06553v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Information Retrieval`

---

## 539. Linear Rank Cones Are Not Polyhedral

**arXiv ID:** 2612.07556 | [PDF](https://arxiv.org/pdf/2612.07556v1)

**作者:** Hua Sun `[一作]` `[通讯]` (University of North Texas), Hua Sun (University of North Texas)

**关键词:** `Information Theory`

证明了在任意固定字段以及所有字段集合下，若N≥20，则不存在有限的线性秩不等式集合能够推出所有其他线性秩不等式；从而线性秩锥不是多面体，也非半代数集；进一步证明在同一维度下，线性秩锥的锥体不是闭合的。 构造了所谓的“循环配置”，利用矩阵与子空间的五个条件以及违反度V，证明了当V趋于零时种子维度S也必须趋于零，但在特定构造下V保持为1而S可任意大；通过编码与逼近技术将这一构造映射到20个子空间的秩向量空间，从而得到无限多不可由有限不等式产生的线性秩不等式。 主要技术包括：① 通过矩阵和子空间的“配置”与五个条件建立维度与违反度的关系；② 设计20个子空间的编码（encoding）将矩阵与子空间操作转化为线性秩向量的线性函数；③ 证明编码的“惩罚”函数Δ在满足Δ=0时恰好对应配置；④ 通过逼近（rounding）把任意子空间排列逼近到编码，保持线性不等式的有效性；⑤ 对构造的循环配置进行周期性推演，得到无限多的违反V=1且S可增大的点；⑥ 运用有限生成锥的基本理论与不等式证明来完成反证。 本研究不涉及实验数据集，而是完全基于代数和几何构造与证明。 通过构造无限多的违反V=1且S可任意大的点，展示了任意给定的有限线性不等式集无法涵盖所有不等式；进一步通过取极限得到在D=1、Δ=0、V→0时S可达到εlog₂(1/ε)+O(ε)，证明了锥体非半代数，说明任何多项式约束均无法描述该锥。 主要局限包括：① 目前仅证明N≥20时非多面性，N=6–10之间的最小阈值未知；② 构造中使用的常数b_L、b未被优化；③ 证明不涉及具体计算或数值验证，主要为理论证明；④ 对于更小的N，构造方法及不等式仍有待进一步改进。

---

## 540. Correct but Unsafe: Memory- and Thread-Safety Violations in LLM-Generated CUDA Kernels

**arXiv ID:** 2612.06798 | [PDF](https://arxiv.org/pdf/2612.06798v1)

**作者:** Mohamed Tarek Ibn Ziad `[一作]` (NVIDIA), Christos Kozyrakis `[通讯]` (NVIDIA)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Large Language Model` `Prompt Engineering` `Agentic AI` `Text` `Benchmark`

本文调查并量化了在通过常规测试后仍存在内存或线程安全违规的LLM生成CUDA核函数，并探讨了模型、提示和优化循环对违规率的影响。 创新点在于首次对LLM生成核函数的安全违规率进行大规模实证研究，构建完整的安全判定流程，并系统评估提示变化、模型差异以及循环安全检测对违规率的影响。 主要技术包括使用NVIDIA Compute Sanitizer的memcheck、initcheck、racecheck和synccheck进行动态检测，设计多层安全检查流程，实施Agentic优化循环，利用LLM进行自我审查和触发输入生成。 研究主要使用SOL‑ExecBench 201个任务作为实验基准，辅以CUDABench、FlashInfer‑Bench等公开基准，以及多款开源和闭源LLM生成的核函数。 通过对比不同模型、提示组合和循环检测方式的安全违规率与执行速度，发现安全检测仅导致约14%的速度损失，且在加入每轮安全检查后，违规率可降至约0.5%，性能提升显著。 局限性包括检测工具覆盖不完全（如racecheck仅检测共享内存竞态），部分违规可能仍被漏检；实验数据集主要集中在特定任务，对更广泛应用场景的泛化性尚待验证；模型可能已在训练中见过部分任务，影响结果的独立性。

---

## 541. Criterion-guided Evidence Chain Composition and Symbolic Reasoning for Parent-Child Interaction Video Assessment

**arXiv ID:** 2612.06956 | [PDF](https://arxiv.org/pdf/2612.06956v1)

**作者:** Yutao Sun `[一作]` (Zhejiang University), Haochao Ying `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Explainability and Interpretability` `Graph Neural Network` `Video` `Audio` `Multimodality` `Benchmark`

开发了一套名为 EviChain 的视频评估框架，利用标准化评估准则（以 Question Logic Programs 形式）对父母-儿童交互视频进行可解释的证据组装与三值推理，从而判断行为是否满足预设评估标准。 创新点在于：① 将评估准则编译为可执行的逻辑程序，指导多模态证据链的组合；② 采用三值符号推理与“充分性门”区分观察不足与行为否定；③ 仅将未决案例路由给视频‑语言验证器，实现高效且可审计的决策流程。 使用的技术包括多模态感知（3D 重建、音频/语音识别、手部-物体交互检测等）、基于图的证据链生成、Question Logic Program（QLP）约束下的证据组合、强 Kleene 三值逻辑的符号执行，以及条件性的视频‑语言推理器。 数据集：PCI‑Bench（243 条录像，17,739 评估，73 个 NCAST 评估标准）以及外部 IT‑HOME（30 条录像，420 评估，14 个观察项）。 对比了十种基准方法（框架、时序推理、音视融合、通用视频‑语言模型等）。EviChain 在 PCI‑Bench 上达到 69.90% 的准确率和 63.75% 的 Macro‑F1，优于最强基准约 2–4% 的准确率和 4–10% 的 Macro‑F1；在 IT‑HOME 上实现 79.76%/67.34%，同样高于各基准 11–12% 的准确率和 8–9% 的 Macro‑F1。 局限性：① PCI‑Bench 受隐私限制不公开，外部复现需申请；② 框架对多模态感知质量高度依赖，感知错误会直接影响证据链；③ 仅支持预先编译的 QLP，扩展到新评估标准需要人工重构；④ 仍有约 13.8% 的案例在符号推理后未决，需要额外的视频‑语言验证器处理。

---

## 542. Level of Detail Attention: Allocating Resolution Instead of Sparsity

**arXiv ID:** 2612.06330 | [PDF](https://arxiv.org/pdf/2612.06330v1)

**作者:** Daniel Goldstein `[一作]` (Featherless AI), Eugene Cheah `[通讯]` (Featherless AI)

**关键词:** `Machine Learning` `Computational Efficiency` `Generation` `Transformer` `Large Language Model` `Diffusion model` `Text` `Video`

设计并实现了一种Level‑of‑Detail (LoD)注意力机制，通过在线语义分区、分层摘要和可压缩页面，实现了长上下文LLM和视频生成的稀疏注意力。 创新点在于用可调分辨率层级替代传统的二元稀疏选择，保持所有键值对在softmax中一次性贡献；引入递归三层前沿、INT4残差压缩、以及对语言和视频通用的架构无关实现。 技术包括基于Key‑Value Means/OVQ的在线聚类与方向/归一化分配、分层页面与聚合求和、log‑sum‑exp软化、INT4残差量化、GPU专用递归前沿kernel，以及在vLLM框架下的高效实现。 使用了Qwen3.8‑27B、K2 Horizon‑32B LLM模型，结合ProLong、LongBench v2、RULER数据集进行评估；视频实验基于MiniMax‑H3生成模型与对应的MiniMax‑H3视频数据。 与全稠密注意力在困惑度、LongBench准确率、RULER分数等指标上进行对比，LoD在128K上下文下预填与解码时间提升4–13倍（Qwen）或约6倍（两层LoD），LLM在INT4压缩下内存可节约>50%，视频生成延迟提升约2.5–5倍。 局限性包括额外的区域/页面元数据、量化元数据所占内存；短序列或短视频时收益有限；实现对不同硬件和连续批量的兼容性尚需改进；视频实验规模小，质量对比尚不充分。

---

## 543. Context-Aware Failure Recovery for Long-Horizon Agentic Robot Task Execution

**arXiv ID:** 2612.06597 | [PDF](https://arxiv.org/pdf/2612.06597v1)

**作者:** Gyuree Kang `[一作]` (Korea Advanced Institute of Science and Technology), David Hyunchul Shim `[通讯]` (Korea Advanced Institute of Science and Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Vision Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Supervised Fine-Tuning` `Text` `Multimodality`

本文提出了一套集成 VLM 任务规划、符号计划验证、原语动作执行和统一失败恢复模型的自主机器人系统，能够在长时程任务中对规划和执行失败进行闭环恢复。 创新点包括：① 将规划阶段和执行阶段的失败统一通过共享恢复接口处理；② 采用结构化恢复预测，将策略选择、纠正动作预测和参数归一化分解，并通过候选排序实现开放词汇参数归一；③ 通过谓词监督提升模型对失败条件的语义编码。 核心技术包括 GPT‑5.5 及 Qwen3‑8B VLM 任务规划、符号预条件与效应的 PDDL 形式化、计划评论器（Plan Critic）进行符号验证、LoRA 微调的 Qwen3‑8B 作为恢复模型、MiniLM 编码候选参数并进行排序，以及多任务联合训练。 实验数据集由三种模拟环境（家庭、大学楼宇、仓库）产生的符号规划与执行失败样本与真实机器人在未见环境中的失败案例组成，总计 10,139 训练样本、200 验证样本与 100 测试样本；同时在三种实际任务中收集 42 次规划、30 次执行失败的真实实验数据。 与图搜索恢复、GPT‑5.5 零样本、Fine‑Tuned Qwen3‑8B 直接生成、无谓词监督的结构化基线等五种方法对比，本文模型在 87.0% 的整体恢复准确率（相较 70.0% 与 80.0%）下实现 0.025 秒/样本的极低推理时延。 局限性在于恢复动作受限于预定义的原语动作集合；对失败信息和状态描述的质量高度依赖；参数归一受限于从上下文抽取的候选集合，难以覆盖所有可能场景。

---

## 544. CarlAnomaly: A Large-Scale Multimodal Anomaly Detection Benchmark for Autonomous Driving

**arXiv ID:** 2612.06583 | [PDF](https://arxiv.org/pdf/2612.06583v1)

**作者:** Konstantin Kirchheim `[一作]` (Otto von Guericke University Magdeburg), Frank Ortmeier `[通讯]` (Otto von Guericke University Magdeburg)

**关键词:** `Computer Vision and Pattern Recognition` `Anomaly Detection` `Autonomous Driving` `Convolutional Neural Network` `Image` `Point Cloud` `Multimodality` `Time Series` `Benchmark`

本文提出了CARLANomaly，一个基于CARLA模拟的、涵盖未知物体、上下文、时间和共变迁异常的大规模多模态自驾异常检测基准，并在此基准上评估多种检测方法。 创新点在于构建了可同步记录RGB、深度、分割、LiDAR、GNSS、IMU、天气与碰撞等多模态数据的人工验证异常场景，并设计了四级（样本、传感器、时间步、场景）评估协议，支持对不同异常类型与尺度的细粒度比较。 使用的技术包括基于语义分割的像素级异常分数（DeepLabv3、Mask2Former）、基于点云分割的异常分数（Mask4Former）、未来帧/特征预测（U‑Net、V‑JEPA 2）以及简单的多模态后期融合方法。 数据集为CARLANomaly，包含约13.5小时的训练场景（仅正常）和5小时13分钟的测试场景（含30秒一段的多种单一异常类型），共覆盖六个CARLA城镇、三种天气配置并随机插值生成连续天气变化。 通过AUROC、AP和FPR95等指标在四个评估层级进行比较，结果显示各基线在不同异常类型和层级表现互补，但无一方法在所有层级上均能稳健泛化；后期融合在时间步和场景层级上获得最高的整体AUROC，但仍存在对某些异常类型的漏检与延迟检测。 局限性包括：基于仿真，难以完全再现真实驾驶的视觉与传感器特性；异常分布人为构造，未反映真实世界的先验和混合异常；样本级掩码仅基于模拟Actor ID，可能与人工感知不一致；以及仅使用前摄像头分辨率较低，未充分利用多摄像头和高分辨率信息。

---

## 545. Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits

**arXiv ID:** 2612.07676 | [PDF](https://arxiv.org/pdf/2612.07676v1)

**作者:** Yuxiang Lu `[一作]` (Northeast Normal University), Wei Fan `[通讯]` (University of Auckland)

**关键词:** `Machine Learning` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Reinforcement Learning` `Text` `Benchmark`

本文在固定的 K12 数学语料上，去除了传统的四项监督自我训练与教师模型，采用基于二元答案验证的 Dr. GRPO 强化学习与 rank‑32 LoRA 进行 15 代持续自我改进，得到的 MinRSI 模型在 3,000 令牌推理预算下实现了高精度与高 token 效率； 创新点在于展示了极简化训练设计、极低训练计算与推理预算均可实现持续能力提升，并揭示了程序化推理的自动化支架化行为及工具使用与推理质量的非单调关系； 采用的技术包括二元答案验证的奖励、Dr. GRPO 轨迹优化、LoRA 低秩适配器、无监督的多轮对话采样、统一 3,000 令牌推理预算与预算终止策略； 使用的主要数据集为 25,576 家庭的 K12 数学题库，构建 5,292 题的 Unified Audit 与 14,810 题的 Full 评测集，并对外部竞赛（AMC、AIME 等）和多语言基准进行评估； 与原始的四项监督自我训练 ScafRSI、官方指令微调模型（如 InstructGPT、Qwen2.5‑Math‑1.5B‑Instruct）以及多种长链思维基准（DeepScaleR、Tina 等）进行对比，MinRSI 在同等 3,000 令牌预算下的算术准确率提升约 10 % 以上，同时训练时间仅为 ScafRSI 的 7–9 %； 局限性包括仅在单一 1.5B 基础模型和固定 K12 语料上验证，无法保证在其他规模或领域模型的可迁移性；对非目标任务的能力下降仍然存在，且对策略内部机制的解释仍待深入研究；

---

## 546. VarValve: An Adjustable Membrane Valve for Fluidic Control in Soft Robots

**arXiv ID:** 2612.07501 | [PDF](https://arxiv.org/pdf/2612.07501v1)

**作者:** Nikola Velimirović `[一作]` (University of Stuttgart), C. David Remy `[通讯]` (University of Stuttgart)

**关键词:** `Robotics` `Robotic Intelligence` `Ordinary Differential Equation` `Tabular` `Time Series`

本研究设计并实现了一种可在装配后通过螺纹接口调节座高的膜阀VarValve，并在64个座高设定下进行全压力范围的静态流量特性实验，利用实验数据对阀门的稳态质量流量模型进行参数辨识。 创新点在于将座高调节机制嵌入软体膜阀结构，使阀门的开启阈值（闭合压和过渡压）可在装配后连续可调，而不需更换零件；同时提出了一种基于支持向量机和非线性最小二乘的两阶段参数辨识流程。 采用了基于Formlabs打印的多材料组件与NBR膜片、螺纹调节机构、动力驱动的电动机与齿轮传动、气压调节器、流量与压力传感器；模型方面使用改进的稳态膜阀质量流量方程，并结合SVM边界识别开启阈值。 实验数据集包含64个座高设定，每个设定下采集约1331组气压组合（共约85万条测点），随后筛选出前向流动且开启阈值满足条件的观测值用于模型拟合。 评价指标包括预测质量流量与测量值的RMSE、开启阈值的误判率以及开启观测比例。结果显示，正座高时闭合压和过渡压平均每单位高度分别上升约146 kPa和179 kPa，固定阻力保持在≈0.26，RMSE约12.8（正座高）/60.4（负座高）。与未调节阀门相比，VarValve能够显著将开启压提高至所需范围，验证了座高调节对阀门开启行为的影响。 主要局限包括：①座高绝对零点定义基于手工对齐，可能引入系统误差；②实验仅覆盖稳态前向流动，未对动态响应进行验证；③在负座高区间模型拟合困难，说明现有模型对膜预载不足的情况描述不足；④开启阈值设定为0.1 kg/s的流量，低于流量传感器指定范围，可能影响判断精度。

---

## 547. Concept Bottleneck Multimodal LLM

**arXiv ID:** 2612.06589 | [PDF](https://arxiv.org/pdf/2612.06589v1)

**作者:** Balaji Darur `[一作]` (IIIT Hyderabad), Ponnurangam Kumaraguru `[通讯]` (IIIT Hyderabad)

**关键词:** `Computer Vision and Pattern Recognition` `Representation Learning` `Transformer` `Large Language Model` `Vision Language Model` `Multimodality` `Text`

未提供论文内容，无法确定研究目标和主要工作 缺乏标题和作者信息，创新点无法识别 未给出技术细节，无法说明使用的技术或方法 未列出数据集，无法说明实验数据来源 缺乏实验对比和性能评估描述，无法评估方法效果 未提及任何限制或不足，无法给出相应说明

---

## 548. Beyond Text Anchors: Learning Discriminative Visual Details for Domain-Generalized Class-Incremental Learning

**arXiv ID:** 2612.06778 | [PDF](https://arxiv.org/pdf/2612.06778v1)

**作者:** Ruihua Ding `[一作]` (National University of Defense Technology), Xiaoguang Mao `[通讯]` (National University of Defense Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Multimodality`

提出一种面向跨域通用增量学习（DGCIL）的范式，构建了DGCIL-Broad评估框架和ImageNet-R-BC基准，并设计了TPSDA方法以在不存储历史样本的情况下提升跨域鲁棒性与记忆保持； ① 用稠密的多域内分类采样创建DGCIL-Broad；② 引入文本锚点先验抑制（TPS）结合视觉LoRA与类别记忆，专门抑制VLM中对文本锚点的过度依赖； 视觉LoRA对冻结的CLIP图像编码器进行低秩微调；类别记忆学习可调的文本偏置；文本锚点先验抑制在训练时减弱文本方向的影响；实验使用CLIP ViT‑B/16预训练权重； ImageNet-R-BC（基于ImageNet-R扩展的7维域轴样本集）以及原始ImageNet-R用于增量学习评估； 与四种无回放的CIL基线（ENGINE、RAPF、LADA、ARIS）及几种DG基线（CoOp、CoCoOp、SeeCLIP、CLIPood、Osloprompt），以及加回放的DGCIL基线（CLIPood‑R、Osloprompt‑R）对比；TPSDA在5/10/20阶段设置下在历史/已知类别上平均提升约2–3%准确率，未见类别提升多达9%，在ImageNet-R上平均/末段准确率最高； 依赖冻结的CLIP基础，超参数（LoRA秩、抑制强度）需调节；在极端域变形或无监督域上仍可能出现性能衰退；缺乏显式域标签或样本重放，导致对极端域迁移的鲁棒性有限。

---

## 549. From Confidence to Reliability: Error-Controlled Online LLM Judging with Adaptive JEV Cascades

**arXiv ID:** 2612.06384 | [PDF](https://arxiv.org/pdf/2612.06384v1)

**作者:** Yiquan Liu `[一作]` (University of Science and Technology of China), Zheng Zhang `[通讯]` (Nanyang Technological University)

**通讯引用:** 59925 | [OpenAlex ID](https://openalex.org/A5069099639)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Text`

提出一种在线判定框架 JASCO，利用 JEV 级联在部署时仅通过实时人工反馈控制大语言模型的判定误差率。 创新点包括：①将 JEV 级联转化为误差控制框架；②在线置信校准将原始置信映射为校准概率；③自适应双阈值级联在共享误差预算下协调接受、升级与放弃决策；④选择性金标获取策略只在低置信度或随机抽检强判时收集标签；⑤给出条件渐近误差上界证明。 采用的技术包括：在线置信校准（单调逻辑回归）、自适应双阈值级联、风险估计（max{1-q,1-p}）、动态阈值搜索、金标抽样审计、以及理论分析与渐近误差上界。 实验使用的公开数据集为 PPE、RM‑Bench 以及 RewardBench 2，涵盖指令–响应对的多域多任务数据。 与非选择性基线（JEV、DeepSeek、固定阈值级联）、选择性基线（JEV、DeepSeek、AT）以及离线级联方法 CSE、SCOPE 进行比较。JASCO 在三数据集均能在 5% 的误差目标下保持约 83–94% 的自动覆盖率，强判调用次数和金标使用显著降低，错误率低于或与离线方法相当。 局限性：①依赖第一阶段 Judge 的有效原始置信；②理论保证仅在 i.i.d. 条件下的渐近形式，缺乏有限样本或分布漂移时的具体误差上界；③未给出整体成本（人工+ API 调用）等经济评估。

---

## 550. Lattice-Augmented Rational Base Descent

**arXiv ID:** 2612.06588 | [PDF](https://arxiv.org/pdf/2612.06588v1)

**作者:** Sam Blake `[一作]` `[通讯]`, Sam Blake

**关键词:** `Cryptography and Security`

本文提出了一种基于理性基的整数分解方法，并通过引入格（lattice）检测器对传统的RBD（Rational Base Descent）算法进行改进，显著扩展了可接受的误差窗口，从而降低了未知基搜索的候选数。 创新点在于：①证明了检测误差的“一阶距离法则”，揭示基空间中的成功区域形成“梳状”结构；②利用Howgrave‑Graham的格方法将常数窗口宽度从O(a/(a-b))提升到N^{β^2-ε}，从而把搜索候选数从Θ̃(M)降至Õ(N^{β(1-β)})（最优时为Õ(N^{1/4})）。 核心技术包括：RBD算法的解析几何分析、误差距离法则推导、格检测器（Howgrave‑Graham的PACD方法）以及Stern–Brocot树遍历的两阶段搜索策略。 实验数据集中使用了：①在已植入基22/7的290位半因子上验证误差法则；②对所有533个a+b≤60的原始基进行梳状扫描；③构造197位平衡半因子并植入2^29的误差，以测试格增强分解；④1140位示例验证精确下降计数。 方法对比显示：传统RBD在窗口J=4时无法因误差分解，格增强后仅需59次检测就能在0.9秒内完成分解；在大规模示例中，格增强下降的GCD计数显著低于原方法。 局限性包括：对一般随机整数仍为指数级复杂度，最优时仅与N^{1/4}相关；需要假设格检测器的误差界可达N^{β^2-ε}；对高度结构化的半因子有效，但对无结构RSA密钥几乎无效；实验规模受限于单线程实现。

---

## 551. OmniSVIn: Omnidirectional Underwater Visual-Inertial SLAM

**arXiv ID:** 2612.06509 | [PDF](https://arxiv.org/pdf/2612.06509v1)

**作者:** Jinyuan Guo `[一作]` (University of Delaware), Ioannis Rekleitis `[通讯]` (University of Delaware)

**关键词:** `Robotics` `Pose Estimation` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Image` `Video`

提出OmniSVIn，一个全方位海底视觉惯性SLAM系统，利用双鱼眼相机保持360°视野并实现长时间连续跟踪。 创新点在于：1）采用双球DS相机模型完整保留视野；2）推迟特征推广与有限特征保留策略提升低纹理、背散射环境下的鲁棒性；3）利用相反鱼眼的互补跟踪与跨相机回环实现全景一致性。 技术手段包括双球相机投影模型、延迟特征初始化与保留、相反鱼眼跟踪与关键帧选择、跨相机BoW回环、SVIn2后端优化、ROS2同步包以及Insta360 X5相机的视觉与IMU同步。 使用OmniAqua SLAM数据集，涵盖四条长序列（Otoch Ha、Tajma Ha、Escondido、SS Stavronikita），分别代表洞穴与沉船环境，光照变化、纹理稀缺与动态物体。 与单目鱼眼模式对比，OmniSVIn在所有序列保持连续跟踪，终点漂移显著降低（如Otoch Ha 7.7 m对11.9 m），回环成功率高且无误闭；在暗区仅靠边界特征仍能维持约束。 局限性：未实现跨相机回环（因镜头固定朝上/朝下）；缺乏稠密光照校正与动态物体处理；仅针对单个双鱼眼相机，未评估多相机或其他传感器融合，极端纹理缺失或完全无光环境下仍可能失效。

---

## 552. Invariance Is Not Enough: Action-Grounding for Distractor-Robust Planning with JEPA World Models

**arXiv ID:** 2612.07779 | [PDF](https://arxiv.org/pdf/2612.07779v1)

**作者:** Jing Li `[一作]` (York University), Ziying Song `[通讯]` (Nanyang Technological University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `World Model` `Image`

提出了控制感知潜在不变性（CALI）方法，结合跨视角预测一致性与潜在差分逆动力学，用于提升在视觉干扰环境下的潜在世界模型规划性能。 创新点在于发现仅靠视觉不变性无法保证规划质量，并首次将跨视角一致性与动作相关的潜在差分监督相结合，使模型在未见干扰时仍能保持对动作后果的正确评估。 技术包括：联合训练目标（PEQ对齐两视图潜在及预测）、潜在差分逆动力学监督、LeWM框架下的潜在预测、CEM规划器；使用ViT编码器与Transformer预测器。 实验数据集：PushT 和 Two‑Room 环境，加入可预测的背景sprite干扰（见/未见），以及控制实验的可预测干扰测试床。 与基线（LeWM、数据增强、PEQ、augmentation+inverse dynamics）对比，CALI 在见干扰和未见干扰下在 PushT 和 Two‑Room 上均达到约90% 以上的规划成功率，明显优于所有对照组。 局限性：仅在合成非遮挡视觉干扰上验证，未覆盖真实世界遮挡或极端外观变化；排名评估需要模拟器访问物理结果，难以直接迁移到现实部署。

---

## 553. HyFF: Atomic Foundation Models on the Speed-Accuracy Frontier

**arXiv ID:** 2612.07616 | [PDF](https://arxiv.org/pdf/2612.07616v1)

**作者:** Zihan Wang `[一作]` `[通讯]` (Tencent Hunyuan), Zihan Wang (Tencent Hunyuan)

**关键词:** `Machine Learning` `Computational Efficiency` `Graph Neural Network` `Graph`

提出了一系列名为HyFF的原子基础模型，涵盖分子与材料，旨在实现高精度与低计算成本的平衡； 通过设计“三条原则”——少边、轻边、原子容量——将大部分计算负荷转移到原子节点，从而显著降低每步MD的时间； 采用Cartesian equivariant网络与spherical‑harmonic网络两大架构，配合块级截断、元素路由更新、边框架混合、量子电荷/自旋分配等技术； 训练数据来自大型DFT数据库：分子方面为OMol25、Presto、Vivace等，材料方面为OMat24、MPtrj、sAlex、MDR phonon； 在OMol25验证集和Matbench Discovery排行榜上，HyFF V1/V1.5在速度-精度Pareto前沿，最快模型比最速基线低2.7×力误差、4.5×能量误差；材料模型在Si-2048/Quat-2160上速度提升76×，Matbench CPS最高； 局限包括：在NVE长时间模拟中仍出现能量漂移（尤其含氢体系），FP16输入的MD路径对高阶力常数敏感；模型仍需在更大规模、长时间或极端条件下进一步验证。

---

## 554. Gaining Trust in Automatic Face Recognition through Visualization

**arXiv ID:** 2612.07396 | [PDF](https://arxiv.org/pdf/2612.07396v1)

**作者:** Xinyi Zhang `[一作]` (University of Zurich), Manuel Günther `[通讯]` (University of Zurich)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Explainability and Interpretability` `Convolutional Neural Network` `Image`

本文研究了深度人脸识别模型的可解释性，扩展了 CAM 技术用于基于余弦相似度的人脸验证与模板匹配，并对不同模型、遮挡、姿态和分辨率下的可视化结果进行了系统分析。 创新点包括：①将梯度 CAM 适配至余弦相似度计算；②提出针对模板匹配的归一化方法；③引入 Corr 指标衡量图像对的注意力一致性；④展示网络深度与低质量/侧脸信息利用的关系。 使用 Grad‑CAM、HiResCAM、Element‑wise Grad‑CAM 等梯度可视化方法，配合 Layerwise Origin‑Target Synthesis (LOTS) 对特征图与输入像素的关系进行定位，并通过欧氏/余弦相似度公式计算梯度。 实验数据集包括 AR Face（遮挡）、SCface（低分辨率/不同摄像机距离）和 CFP（正面与侧脸）。 采用 Corr 指标对正负样本的归一化激活图相关性进行比较，并将其与模型在各数据集/协议上的 TMR@FMR 进行关联；实验显示，网络越深，Corr 越高，验证性能越好，且低分辨率与侧脸在大模型中的贡献显著提升。 限制包括：仅评估卷积网络，未覆盖 Transformer‑based 模型；CAM 方法对对齐和特征图平坦化的假设可能不适用于所有架构；实验规模受限于公开数据集，缺少真实大规模部署验证。

---

## 555. NovaHarness: Recursive Self-Improvement of Financial Agent Harnesses

**arXiv ID:** 2612.07186 | [PDF](https://arxiv.org/pdf/2612.07186v1)

**作者:** Ziyang He `[一作]` (NashNova Research), Yong Hu `[通讯]` (NashNova Research)

**关键词:** `Computational Engineering, Finance, and Science` `Finance Related` `Agentic AI` `Tabular` `Time Series` `Benchmark`

设计了一种递归自改进（RSI）框架，自动进化金融代理的 harness，并在 FrontierFinance、FinFIRST 等基准上实现了显著性能提升。 创新点在于通过同任务对比与金融证据链定位失败，并使用随机 on/off 池一次性评估所有候选更改，实现低成本高效的自改进。 采用了对比诊断、证据链定位、随机开关池、两级录用、回归估计等技术来实现自适应改进。 使用的主要数据集包括 FrontierFinance、FinFIRST 以及第三个金融任务集。 与原始 Pi、手工 Finance Agent v2 以及 Meta-Harness 等基线相比，平均提升 13.4% 的 Mean@3，且成本更低，改进效果显著。 局限性包括对高方差任务的多次运行依赖，仍需人工审核证据链，且在未见过的金融情境下可能表现不稳定。

---

## 556. AffineUp: Rethinking Feature Upsampling through Supervision and Representation

**arXiv ID:** 2612.06770 | [PDF](https://arxiv.org/pdf/2612.06770v1)

**作者:** Yiming Ma `[一作]` (Chongqing Research Institute of HIT), Bin Chen `[通讯]` (Chongqing Research Institute of HIT)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Depth Estimation` `Transformer` `Image`

设计了一种新型特征上采样框架 AffineUp，能够在保持 Vision Foundation Model 冻结特征空间的前提下，将粗粒度特征恢复到像素级别； 创新点包括：1) Hybrid Supervision，将 native‑grid、cross‑scale 与 density‑matched local‑crop 特征融合成统一的高分辨率训练目标，兼顾全局上下文与局部细节；2) bounded affine reconstruction 头，通过正负注意分支实现受限仿射组合，突破传统非负凸聚合的表达瓶颈； 采用 Vision Transformer 冻结编码器、RGB‑guided 双分支注意力、bounded affine 组合、TRER 指标评估，以及冻结读头和任务训练两种下游评测； 在 ADE20K、COCO‑Stuff、PASCAL VOC、NYUv2、SPair‑71k 等常用密集预测基准上进行评估，训练使用 ImageNet 无标签图像； 与 bilinear、FeatUp、LoftUp、AnyUp、JAFAR、NAF、RaysUp 等方法对比，AffineUp 在冻结读头和任务训练两种评测中均取得最高 TRER，Seg mIoU 提升 1.24/2.20pp，Depth RMSE 降低 0.028m，PCK@0.01 提升 1.94pp，且推理速度 122 ms/448×448，显著快于 AnyUp 的 258 ms； 局限性：输出仍受限于源特征的仿射子空间，无法覆盖超出该空间的方向；全局注意机制导致计算量随源/目标令牌数比例增长；Hybrid Supervision 在训练时需要额外的编码器前向计算，增加训练成本。

---

## 557. A natural language interface for urban 3DGS scene representations using large language models

**arXiv ID:** 2612.07126 | [PDF](https://arxiv.org/pdf/2612.07126v1)

**作者:** Benjamin Kahl `[一作]` (Fraunhofer Institute of Optronics, System Technologies and Image Exploitation), Michael Arens `[通讯]` (Fraunhofer Institute of Optronics, System Technologies and Image Exploitation)

**关键词:** `Computer Vision and Pattern Recognition` `Computational Efficiency` `Transformer` `Large Language Model` `Gaussian Splatting` `Image` `Text` `Multimodality`

构建了一套基于大语言模型的自然语言接口，让用户能够以对话方式查询、操控和编辑基于 3D 高斯 splatting 的城市场景。 ①实现了模型无关、离线可运行的 LLM 代理；②通过动态视角上下文(DVC)将视野信息编码为文本，显著压缩上下文；③利用计算着色器实现单一 splat 结构下的实时实体级操作；④提供统一的工具集与可插拔后端，支持本地与云模型。 核心技术包括：3D Gaussian Splatting 渲染、Unity 引擎集成、SAM3 与垂直轮廓分割、CLIP / sentence-transformer 嵌入、ReAct 推理循环、工具调用、GPU 计算着色器、HLLM JSON 接口。 使用四个真实城市场景（塞尔戈塔尔贾市中心、苏马朗、乌沃雷斯、施诺格斯堡）通过无人机影像构建的 3DGS，结合公开的 OpenStreetMap 作为潜在扩展数据。 系统在单一工作站（i9-14900 + RTX 4090）上实现了毫秒级响应与 60+ FPS 的渲染；小型本地 LLM（Gemma 等）即可完成对话；目前仅给出定性评估，未做量化基准。 局限性包括：①在密集场景下 DVC 覆盖不足，导致定位不准；②分割质量直接决定后续功能，存在漏检或过细/过粗；③描述压缩导致失去细节，无法处理复杂关系查询；④工具集过于简化，缺乏对建筑细部编辑与空间关系建模。

---

## 558. Formal Verification of Neural ODE for Safety Evaluation in Autonomous Vehicles

**arXiv ID:** 2612.06821 | [PDF](https://arxiv.org/pdf/2612.06821v1)

**作者:** Abdelrahman Sayed Sayed `[一作]` `[通讯]`, Abdelrahman Sayed Sayed

**关键词:** `Machine Learning` `Autonomous Driving` `Safty and Privacy` `Ordinary Differential Equation` `Time Series`

论文内容未提供，无法判断具体做了什么 暂无创新点信息 缺乏技术细节说明 未给出任何数据集 无法比较方法或评估性能 缺乏论文说明，无法判断局限性

---

## 559. Mitigating the Fairness Steering Tax by Complementing Prompting with Adaptive Activation Steering

**arXiv ID:** 2612.06759 | [PDF](https://arxiv.org/pdf/2612.06759v1)

**作者:** Yifan Liu `[一作]` (University of Illinois Urbana Champaign), Dong Wang `[通讯]` (University of Illinois Urbana Champaign)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Computational Efficiency` `Transformer` `Large Language Model` `Prompt Engineering` `Text` `Benchmark`

本文提出一种名为PRISM的推理时框架，用于在公平性提示下缓解“steering tax”导致的性能下降，并通过组合提示与表示层介入实现更平衡的公平-事实性权衡。 创新点在于：①将提示驱动的过度纠正视为一个可测量的“steering tax”现象；②设计了稀疏子空间探测集（SSPE）作为风险检测器，能够在单通道前向传递中识别高风险样本；③引入低秩残差恢复映射，对检测到的样本进行轻量级的表示修正，既保留提示带来的公平性改进，又纠正过度纠正。 技术实现包括：稀疏子空间投影（低维投影 + 线性头）与正交正则化、稀疏加权聚合；低秩残差映射（矩阵乘法 + 平移）训练；以及在单通道推理中检测-修复的流水线。 使用的数据集主要有：公平性问答评测基准BBQ；事实性评测子集DiffAware；以及公平性生成评测基准BOLD；实验模型包括Qwen-2.5-7B、Qwen-2.5-14B、Gemma-2-9B-it三大后端。 与Self‑corr.、CAA、FairSteer、CAST、ReFT‑r1等基线对比，PRISM在BBQ的偏差得分（Avg. BS）和准确率、以及DiffAware的Macro‑F1和S_DiffAware上均实现了显著提升；总体公平‑事实性权衡提升约10–15个百分点，且单通道推理仅增加约10%延迟。 限制包括：①需要标注的“税”样本作为训练集，若无充分标签难以定位；②在不同模型、提示组合下的最佳超参不一致，需额外校准；③在高吞吐场景下，额外的激活提取与映射会带来可观的延迟。

---

## 560. AutoStageRL: From Human Video to Long-Horizon Loco-Manipulation Across Embodiments

**arXiv ID:** 2612.06980 | [PDF](https://arxiv.org/pdf/2612.06980v1)

**作者:** Andrew Ting Yan Li `[一作]` (Chinese University of Hong Kong), Fei Chen `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision Language Model` `Reinforcement Learning` `Large Language Model` `Video` `Text` `Multimodality`

本研究提出一种基于视觉语言模型的自动化管道，将单个人类演示视频与机器人描述转换为多阶段奖励，并在预训练全身控制器上训练RL策略，使其能够在不同形态的机器人（四足、类人、轮式）上完成多步长任务。 创新点包括：①利用VLM从视频中自动推断任务阶段和目标；②引入奖励检查机制确保每个阶段奖励具有学习信号；③设计技能连续性约束，使已学阶段的技能在后续阶段保持激励；④在单一视频和机器人描述下实现多机器人统一训练。 所用技术：Gemini 3.1 Pro 视觉语言模型、PPO 强化学习、预训练全身控制器、结构检查与奖励检查、在线奖励重调参、阶段化训练流程。 数据集：每个任务仅使用一段人类演示视频（共3个任务）和对应的机器人描述，未依赖大型公开数据集。 与Eureka、VBC 手工奖励等基线对比，实验显示在9个机器人-任务组合上成功率在68.1%–98.6%之间，基线几乎不达成任务，证明该方法在多机器人、多任务上显著优越。 局限性：仅支持单臂单关节机器人；依赖预训练控制器的约束，可能限制学习空间；未在真实机器人上验证；对更复杂多模态任务与更大规模机器人群的适用性仍需进一步研究。

---

## 561. MoDE: An Interpretable Multimodal Dynamic Emulator for Hashimoto Thyroiditis Diagnosis

**arXiv ID:** 2612.06984 | [PDF](https://arxiv.org/pdf/2612.06984v1)

**作者:** YanXiang Chen `[一作]` (Sun Yat Sen University), Jinyu Wang `[通讯]`

**关键词:** `Machine Learning` `Classification` `Explainability and Interpretability` `Transformer` `Mixture of Experts` `Ordinary Differential Equation` `Time Series` `Tabular` `Biomedical Data` `Multimodality` `Electronic Health Records` `Alzheimer's Disease` `Magnetic Resonance Imaging`

提出一种可解释的多模态动态模拟器（MoDE），能从稀疏不规则的Hashimoto甲状腺炎随访记录中连续重建疾病轨迹并给出诊断概率。 创新点包括：1) 信心感知注意力（CAA）在编码器层面显式区分观测值与中位数填补值；2) FiLM调制的混合专家ODE解码器（MoE‑ODE）实现患者特异的连续动力学；3) 动态模拟器输出风险曲线、即时严重度和集成梯度归因，实现端到端可解释。 技术手段：Transformer 三流编码器、mask‑aware attention、混合专家神经ODE、FiLM调制、神经ODE解算器（Runge–Kutta）、集成梯度归因、Huber 损失、门控正则化。 使用两大数据集：内部超过1万例Hashimoto甲状腺炎病例（含甲状腺超声与五项生化标记）以及阿尔茨海默病 ADNI 数据集（3D MRI + 纵向临床变量）进行外部验证。 与ETHOS、UniLMMV、LOMIA‑T、TAMME、SCOPE等基线比较，MoDE 在 HT 数据集上 ACC 94.1%、AUC 94.7%、F1 95.4%，在 ADNI 上 ACC 90.28%、AUC 89.03%；重建误差 MAE 0.2017（HT）/0.2186（ADNI），显著优于 DISCLOSE、ConDOR、B‑NODE 等。 局限性：仅为回顾性研究，验证疾病范围有限；冻结的图像骨干可能限制跨站迁移；共享积分网格在长间隔时缺乏个体化解算器；集成梯度提供敏感性而非因果性；未对预测不确定性进行严格校准。

---

## 562. GazeWAM: Intent-Aware Egocentric World Action Models

**arXiv ID:** 2612.06653 | [PDF](https://arxiv.org/pdf/2612.06653v1)

**作者:** Dongze Wu `[一作]` (Meta), Conny Lu `[通讯]` (Meta)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Pose Estimation` `Diffusion model` `Rectified Flow` `Vision-Language-Action Model` `Vision Language Model` `Video` `Time Series` `Multimodality`

本文提出了首个利用自然眼动作为意图信号的第一人称世界动作模型（GazeWAM），该模型仅凭过去0.75 s的 egocentric 视频、头部与手腕运动以及眼动，联合预测未来2 s的视频与头/手腕轨迹，并能判断目标交互是否会发生。 创新点在于：①将自然眼动无缝嵌入无指令的 egocentric 世界动作模型；②通过两条并行通道——gaze crop（语义视角）与 gaze token（空间位置信息）——提供完整的意图线索；③提出基于决策层的评估指标（R&C@25、false reach），在完全未见场景上量化模型的意图识别能力。 技术实现上基于 Cosmos 3 的 rectified‑flow diffusion 模型；冻结 Qwen3‑VL 视觉‑语言推理器读取 gaze crop；gaze token 采用 3D RoPE 位置编码与 MLP；训练使用噪声预测损失并在推理阶段采用 UniPC。 使用 Nymeria 与 NymeriaPlus 数据集：300 h 的日常活动，涵盖 50 个不同位置，配有 ARIA 眼动、手腕绑带、全身运动捕捉以及 3D 物体框。模型在 31 个位置上训练，8 个完全未见位置用于测试。 与无眼动基线、叙述条件模型、以及四个公开基线（GazeMotion、UniEgoMotion、π_0.5、STAformer、VLM‑reasoner）比较。GazeWAM 在 R&C@25（≥3）达 61.9%（比无眼动提升 8.1%），false reach 降至 11.1%（下降 3.6%），运动与视频 FID、Energy Score 等生成质量指标均显著提升；与未来叙述模型（71.3%）相比，性能几乎相当。 局限性包括：需佩戴眼动追踪器，眼动数据属于敏感个人信息；当前仅预测 2 s 未来，长时预测尚未验证；在某些情境下眼动可能不明确或被误解；模型的迁移性对更广泛环境仍需进一步评估。

---

## 563. Rewriting Can Delete but Not Restore: A Sabotage-Evasion Tradeoff in Defending Fact-Checkers against Persuasion Attacks

**arXiv ID:** 2612.06430 | [PDF](https://arxiv.org/pdf/2612.06430v1)

**作者:** Sungduk Yu `[一作]` (Thoughtworks AI Labs), Phillip Howard `[通讯]` (Thoughtworks AI Labs)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Classification` `Transformer` `Large Language Model` `Text`

研究在事实检查系统中使用无训练的改写防御来抵御说服攻击，并分析其对真主张误判（sabotage）和假主张误判（evasion）的不同影响。 提出了方向性评估框架和蕴含论证，用以解释改写对两类错误的非对称效果，并系统评估多种改写策略及其在五个验证器上的表现。 使用大型语言模型（8B和31B LLM）进行主张改写，利用NLI模型判断改写的蕴含关系，并结合对抗式攻击搜索构建防御流程。 基于FEVER公开数据集，采用6,660条平衡的真/假主张，并为每条主张生成7种说服技术的攻击变体。 通过对比无防御、改写、改写+警告、改写+门控等策略在攻击后成功率（ASR）和准确率上的差异，发现改写显著降低真主张误判，但对假主张误判并未显著下降，甚至在部分验证器上上升。 主要局限在于改写只能删除而不能恢复信息，导致无法同时降低两类错误；实验仅在黄金证据设置下进行，且攻击搜索受限；系统仍缺乏对原始主张信息的利用。

---

## 564. Vision2Radio: Generalizable Radio Propagation Prediction from Multi-View Images

**arXiv ID:** 2612.07512 | [PDF](https://arxiv.org/pdf/2612.07512v1)

**作者:** Chaozheng Wen `[一作]` (Hong Kong University of Science and Technology), Jun Zhang `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Data Synthesis` `Domain Adaptation` `Transformer` `Image` `Point Cloud` `Multimodality`

通过多视角RGB图像学习一种零样本室内无线信号传播预测模型Vision2Radio，可在未见环境下预测路径增益和角度功率谱。 将全局传播建模与接收器中心的方向推理相结合，利用场景‑发射器条件的记忆表和接收器查询的方向探针，实现无需物理材料参数的跨场景泛化。 结合WorldMirror视觉前端与3D重建、分层表面编码、Transformer自注意力进行TX条件传播、受控PG/PAS解码器、方向探针与旋转位置编码，以及阵列响应算子。 使用LUMEN室内场景的多视角图像及相机标定，并以Sionna RT生成的PG/PAS监督；NeRF2 RFID点云+真实RF测量；以及真实实验室与走廊的RSSI测量。 与Sionna RT、Point2Radio、Wi‑GATr对比，Vision2Radio在53个未见仿真场景的PG MAE降低至1.60 dB（41.6%下降），SSIM提升至0.883；在真实测量下适配后RSSI MAE仅为2.63 dB，显著优于RT的9.18 dB。 仍依赖高质量视觉重建，对遮挡或材料不确定性敏感；完整RGB→无线链路在真实世界尚未完全验证，且在极端环境下的泛化能力有待进一步提升。

---

## 565. RACR: Risk-Aware Critique and Revision of Soft Labels for Dynamic Facial Expression Recognition

**arXiv ID:** 2612.07072 | [PDF](https://arxiv.org/pdf/2612.07072v1)

**作者:** Bo Jiang `[一作]` (Nanjing University of Posts and Telecommunications), Feng Liu `[通讯]` (Nanjing University of Posts and Telecommunications)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Vision Language Model` `Large Language Model` `Video`

提出一种风险感知批评与修订框架（RACR），通过多模态大型语言模型先生成软标签，然后用两位独立批评者评估硬标签和软标签的风险，依据风险优先在有限预算内进行人工复核与修订。 创新点包括：① 双维度（硬标签与软标签）风险评估的多模型批评机制；② 将风险聚合与预算约束相结合的人工复核策略；③ 明确硬标签风险比软标签风险更能有效指导修订。 技术手段包括：多模态大型语言模型（Qwen3‑VL‑4B、GLM‑4.6V‑Flash‑9B、InternVL3.5‑8B）进行初始标注与批评；Jensen‑Shannon Divergence、宏 F1 等评估指标；多种风险聚合策略（均值、最大、Critic‑wise Max、Rank‑based）。 使用了三大动态面部表情识别数据集：DFEW、FERV39K 与 MAFW。 通过与随机采样、单批评者以及四种风险聚合策略的对比，在 DFEW 上 20% 预算下，硬标签批评者 GLM‑H 能提升 Accuracy 17.6%、Macro‑F1 28.4% 并将 JSD 降低 22%，在 FERV39K 与 MAFW 上亦取得显著的 Accuracy 与 Macro‑F1 增益；总体表明批评驱动的预算复核能显著提高软标签质量。 局限性包括：多批评者聚合并未始终优于单批评者，可能因噪声导致性能下降；软标签训练提升有限，且缺少对不同 MLLM 组合泛化能力的深入分析；方法在极端低预算或极大数据规模下的表现尚未充分验证。

---

## 566. On the generalized $k$-independence number in trees with maximum degree at most $Δ$

**arXiv ID:** 2612.06361 | [PDF](https://arxiv.org/pdf/2612.06361v1)

**作者:** Meiqin Wang `[一作]` (Beijing Normal University), Ning Zhang `[通讯]` (Beijing Normal University)

**通讯引用:** 23675 | [OpenAlex ID](https://openalex.org/A5100404874)

**关键词:** `Discrete Mathematics` `Optimization` `Computational Efficiency` `Graph`

本文提出了一种多项式时间算法，能够在任何树中找到最大化的 k-独立集，并给出了该类问题的精确极限上界；同时对最大度数不超过 Δ 的树证明了 α_k(T) 的紧致上界并给出了等号成立的必要与充分条件。 ①首次给出了树中最大化 k-独立集的多项式时间求解方法；②推导出关于 Δ、k、n 的全新紧致上界，且对 Δ=3、k=2,3,4 的情形实现了比已有结果更优的极限；③完整描述了等号成立的树结构，为极值树的构造提供了精确规范。 利用树的根化与子树分解、递归删除顶点、以及动态规划思想实现算法；在理论推导中运用了树的分块拆分、k-合适顶点定义、以及极限上界的代数化简。 本文未使用任何外部数据集；所有结果均为理论证明与算法设计。 算法时间复杂度为 O(n^3)，在实验上对数千节点树可在秒级完成；上界证明与已知的 Mohr–Rautenbach、Zhang 等结果相比，在 Δ=3 时分别把上界从 2n+1/3、4n+2/5、6n+3/7 缩小到 2n/3、4n/5、6n/7，性能显著提升。 ①算法虽然是多项式，但实际时间仍为 O(n^3)，在超大规模树上可能不够高效；②结果仅适用于无向连通树，无法直接推广到一般图或有向图；③等价条件下的树结构描述复杂，构造过程需要细致检查，实际应用时可能存在实现难度。

---

## 567. Retrofitting CHERI Pure-Capability Hardware Security to Legacy x86-64 Binaries

**arXiv ID:** 2612.06491 | [PDF](https://arxiv.org/pdf/2612.06491v1)

**作者:** Po-An Chen `[一作]` (University of California, Irvine), Michael Franz `[通讯]` (University of California, Irvine)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Optimization` `Computational Efficiency`

通过二进制到二进制的跨ISA编译，将 x86‑64 ELF 可执行文件自动转换为 CHERI 纯能力（pure‑capability）架构的 RISC‑V 和 Arm Morello，可在不需要源代码、无人工重写的前提下实现硬件级内存安全。 ①首次在仅有二进制的条件下实现纯能力保护；②在 LLVM IR 级别做目标无关的能力恢复与重构；③统一的指针识别、类型推断与能力下推机制；④保留原有低级内存错误，使其在新硬件上被捕获；⑤采用动态指针跟踪与静态分析相结合，解决指针/整数混淆；⑥通过统一扩展空间实现内存布局不破坏，避免类型恢复不完整导致的问题。 二进制重编译（Mirrorball、LLVM IR）、动态指针识别与追踪、静态类型推断（Value‑Set Analysis 等）、目标无关的能力恢复与下推、重构助手、指令级优化、CHERI LLVM 后端、跨 ISA 调用约定与内存模型映射、能力下推与空间扩展。 使用 SPECint 2006（12 个整数基准），在物理 CHERI Arm Morello 板和 QEMU CHERI 仿真环境上进行评测，并与原始 x86‑64、混合能力 CHERI（Hybrid）以及源代码直接编译为纯能力的基准进行对比。 对比方法：在相同输入、相同优化级别下，测量 wall‑clock、峰值 RSS、指令数与功耗。结果显示：相较于原始 x86‑64 运行时间几何平均提升约 2.39×；相较于混合能力重编译几何平均提升约 9.92×；相较于源代码纯能力几何平均提升约 2.32–2.46×。内存占用基本不变，偶有少量增长。主要性能瓶颈来自能力恢复与重构助手执行的非能力指令。 限制：①对多线程及强排序内存模型支持不足；②需要运行时信息与动态指针追踪，无法覆盖所有路径；③能力边界恢复不如源代码级别精确，导致过宽或过窄边界；④依赖的二进制升降器采用寄存器‑as‑内存模型，造成额外指令和恢复开销；⑤目前仅在 CHERI Arm Morello（及 QEMU）上验证，缺乏实际 CHERI RISC‑V 硬件结果；⑥对老旧 ABI（如旧 GCC）支持不足，未来需扩展。

---

## 568. Learning an Independent Repair Agent from Counterfactual Rollouts

**arXiv ID:** 2612.07560 | [PDF](https://arxiv.org/pdf/2612.07560v1)

**作者:** Yancheng Li `[一作]` (Xidian University), Nannan Wang `[通讯]` (Xidian University)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Agentic AI` `Transformer` `Large Language Model` `Knowledge Distillation` `Text` `Multimodality`

提出了专用的CORA修复代理，能够在固定执行器旁边识别关键状态、直接生成可执行的替代动作，并在执行前预测其收益与风险；通过对比默认与候选动作的反事实回放学习三项能力（Locate、Generate、Anticipate），并可将验证过的修复动作蒸馏回执行器； 将修复视为独立功能而非嵌入执行器或仅靠外部评分，利用反事实对照回放统一训练Locate/Generate/Anticipate三模块，结合收益与风险的量化评估实现选择性修复； 采用反事实对照回放采集数据；在监督学习中使用收益、风险、不确定性校准、对比匹配损失；对执行器进行可选蒸馏（masked imitation + KL正则）；使用大模型（Qwen2.5-14B、Qwen3-8B、Qwen3-VL-4B等）实现生成与评估； AppWorld、Berkeley Function Calling Leaderboard (BFCL)、WebArena、OSWorld四大基准；离线收集678个任务样本、10,080条对照回放，使用Qwen3.8-Max作为教师回退； 与零样本执行器、GRPO训练执行器、基于评判者的编辑器等方法在同一固定执行器下对比；评估指标为AppWorld的任务目标完成率、BFCL的多轮正确率以及WebArena/OSWorld的任务成功率；CORA在AppWorld上实现TGC约50%（比编辑器49%）并在WebArena/OSWorld上提升成功率至约45%，同时使用的令牌量保持在300k左右；可选蒸馏进一步提升表现； 在线修复保持执行器冻结，未实现执行器与修复器的共进化；依赖离线反事实回放和教师回退，可能在新错误模式下表现下降；需要额外的离线数据收集和标注工作；

---

## 569. From Infrastructures of Resistance to Infrastructures of Resilience: Data Rescue in 2025/2026

**arXiv ID:** 2612.07187 | [PDF](https://arxiv.org/pdf/2612.07187v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Digital Libraries`

---

## 570. Benchmarking Stateful Post-Quantum Signatures Under Failover in Redundant Industrial Controllers

**arXiv ID:** 2612.06728 | [PDF](https://arxiv.org/pdf/2612.06728v1)

**作者:** Rishabh Das `[一作]` (Ohio University), Jibriel Adjei `[通讯]` (Ohio University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Tabular` `Benchmark`

评估冗余工业控制器在使用状态化后量子签名（如LMS/XMSS）时的失败与恢复对一次性签名（OTS）状态的影响，并构建双 Raspberry Pi 5 OpenPLC 测试床进行实验。 系统化量化了故障导致 OTS 重用的机制，提出并评估同步协调、分离保留、无状态签名等六种状态管理策略，并证明可在冗余控制器中安全实现后量子签名且控制循环不受影响。 使用 LMS_SHA256_H10_W4、XMSS 等状态化哈希签名，ML-DSA、SLH-DSA 无状态签名，liboqs 库，OpenPLC 运行时，Raspberry Pi 5 平台，故障注入、温度监测，TPM 单调计数器等技术。 通过实验生成 1,000 次签名日志及其状态迁移，并在 30–180 次不同故障/恢复场景下重复实验，记录 OTS 重用次数、签名延迟、控制循环响应等指标。 对六种状态管理策略在 OTS 安全、可用性、签名延迟和容量消耗上的指标进行对比；同步协调在故障时失去可用性但安全；分离保留保持可用性且无重用但耗尽容量；无状态签名完全消除重用但签名延迟高达 670 ms；实验显示在所有场景下控制循环无截止超时。 仅测试双控制器、固定容量的 LMS/XMSS；分离保留仅在有限签名期内有效；TPM 计数器无法跨多实例协调；无状态签名成本高；未评估更大规模集群、长时间停机或更复杂恢复流程。

---

## 571. Cross-Model Circuit Discovery

**arXiv ID:** 2612.06811 | [PDF](https://arxiv.org/pdf/2612.06811v1)

**作者:** Harrish Thasarathan `[一作]` (York University), Konstantinos G. Derpanis `[通讯]` (York University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Transformer` `Auto Encoder` `Contrastive Learning` `Image`

研究了两大视觉模型在识别相同输入时的计算电路，利用跨模型的 Universal Circuits 方法提取并对齐共享与模型特定的多层电路； 首次将 Cross‑Layer Transcoder（CLT）扩展为跨模型的 Universal Circuits，通过共享特征维度、Joint Top‑K 与交叉预测实现多层电路的跨模型对齐，并展示了零梯度探针迁移的可行性； 使用了 CLT、稀疏自编码器、Joint Top‑K、Hybrid Cross‑Prediction、Softmax‑KL 端到端损失、Neumann‑series 影响图剪枝、残差流读出等技术； 在 ImageNet‑100、STL10、VOC 2012 等数据集上训练并评估，尤其在 ImageNet‑100 子集和 STL10 进行多模型比较； 通过比较交集特征在分类任务中的准确率（平均 90% 及 78–99% 的 per‑class 准确率）、路径与边缘 Jaccard 与随机重连对照以及探针迁移 AUROC（0.97–0.99），证明共享特征足以复现大部分分类性能； 限制主要包括：仅在视觉 transformer 分类任务上验证，CLT 仅替换 MLP 计算；缺乏对多模态、密集预测等其他任务的评估；模型间特定特征对齐受训练差异影响，且跨模型电路对齐的通用性仍待进一步验证。

---

## 572. PAIRS: Causal Adaptation of World Model Agents through Test-time Paired Action Attribution

**arXiv ID:** 2612.06903 | [PDF](https://arxiv.org/pdf/2612.06903v1)

**作者:** Hanrui Xu `[一作]` (Fudan University), Chaochao Lu `[通讯]` (Shanghai Artificial Intelligence Laboratory)

**关键词:** `Artificial Intelligence` `Reinforcement Learning` `Robotic Intelligence` `Representation Learning` `Domain Adaptation` `World Model` `Contrastive Learning` `Time Series` `Sequential`

提出PAIRS框架，利用执行的反事实监督在测试时对基于动作条件世界模型（AWM）的智能体进行自适应； 创新点在于将潜在因果结果框架与执行的对比式任务结果相结合，形成配对的动作-结果偏好，从而训练轻量级适配器； 使用动作条件世界模型、潜在因果推断、对比式概率比损失、任务保持损失，以及轻量级策略适配器； 在八个控制任务上进行实验，包括PushT、ManiSkill PushCube、RoboSuite Door、MetaWorld Drawer Open、Button Press、DMControl Reacher、LE-WM TwoRoom、OGBench Cube，并在不同动力学偏移（命令衰减、延迟、旋转）下测试； 与冻结模型、AdaJEPA、Do-JEPA-P等方法比较，PAIRS在变化动力学下的平均成功率提升至55.8%（相对提高31%），在未变化动力学下几乎保持原性能； 局限性在于需要可恢复的决策上下文和足够信息化的候选动作；对不完整重置或候选生成质量差的情况效果不明，需要进一步研究。

---

## 573. AraCuisine: Culturally Grounded Instruction-Tuning and Benchmarking for Arabic Culinary Reasoning

**arXiv ID:** 2612.07244 | [PDF](https://arxiv.org/pdf/2612.07244v1)

**作者:** Abed Alhakim Freihat `[一作]` (Mohamed bin Zayed University of Artificial Intelligence), Preslav Nakov `[通讯]` (Mohamed bin Zayed University of Artificial Intelligence)

**关键词:** `Computation and Language` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark` `Agriculture Related`

构建了 AraCuisine 资源，包括 65K 份 Arabic 料理的指令微调语料 AraCuisine-IFT（475K instruction–response 对）以及 1,532 条人类验证的多选问答基准 AraCuisine-Bench，用于评估 Arabic 料理的文化推理与执行能力。 创新点在于：① 提供首个大规模 Arabic 料理指令对数据与人类验证基准；② 结合语义归一化、同义词映射和符号规则，对菜谱进行精准标注；③ 采用模型辅助重写提升语言多样性；④ 通过严格的去重与验证机制，确保训练与评测数据独立。 使用的技术包括：语义正则化与同义词链接、符号规则标注、模板与规则驱动的指令生成、模型辅助重写、基于模型的多选评测、Cohen κ 评估、训练数据去重与安全筛选。 数据集来源：约 65K 份来自五个 Arabic 烹饪平台的料理；生成 475K 指令–响应对；评测基准 1,532 条多选题（每题 5 选项）。 实验方法：在五个 7B–12B 参数模型（ALLaM‑7B、Gemma‑3‑12B‑it、Fanar‑1‑9B、Llama‑3‑8B、Qwen3‑8B）上进行指令微调前后对比，使用 5 种选项排列评估。结果显示整体准确率提升 2.43–9.22pp，文化子集提升 20.93pp，平均准确率提升约 3–16%。 局限性：① 仅覆盖平台上出现的菜谱，缺乏罕见菜肴与地区命名；② 符号规则与实际宗教/健康实践可能不完全匹配；③ 基准仅为五选项多选，缺少开放式评估；④ 模型在技术细节、区域知识和宗教约束上仍易出错。

---

## 574. Fair Multi-Dimensional Classification

**arXiv ID:** 2612.06947 | [PDF](https://arxiv.org/pdf/2612.06947v1)

**作者:** Teng Huang `[一作]` (Southeast University), Ivor W. Tsang `[通讯]` (Agency for Science, Technology and Research (A*STAR))

**关键词:** `Machine Learning` `Classification` `Tabular`

本文提出了 Fair Multi-Dimensional Classification (FARM) 框架，旨在通过跨维度原型互相修正来提升多维分类任务中的最差类和最差维度的预测可靠性。 创新点在于：①将每个类别视为可学习的原型，并利用条件关联概率构建跨维度语义参考；②引入可靠性自适应的加权插值（α）对原型进行修正；③在训练损失中加入原型正则化并通过 LogSumExp 聚合各维度损失，从而在两层（类层与维度层）实现 worst‑case 公平性。 核心技术包括：多维度特征编码（每维独立 MLP）、交叉维度原型修正（G_j,a^(j')）、基于样本数的可靠性权重（α_a^(j)）、余弦相似度原型正则化、LogSumExp 损失聚合和动量式原型更新。 实验使用了六个公开多维分类数据集：Edm、Enb、BeLaE、Thyroid、CoIL2000 与 Adult，涵盖了 2~7 个维度、5~10 个类别以及数千至数万样本。 与三种主流 MDC 方法（MDC‑L, MDC‑P, MDC‑LSTM）以及两种公平性方法（GRP、DRF）和一个大语言模型基线相比，FARM 在大多数数据集的 WC‑Rec、WD‑BACC 和 MinWCRec 等 worst‑case 公平指标上名列前茅，同时保持或略优于竞争者的整体 Hamming/Exact Match 指标；在某些维度上仍保持零错误的基线不失效。 局限性包括：①对维度数和类别不平衡极端情况的适应性有限；②原型修正需要足够的跨维度共现信息，稀疏数据时效果下降；③训练时需维护多维原型和计算跨维度概率，导致模型复杂度和内存占用上升。

---

## 575. Discrete-Continuous Planning on Stratified Configuration Spaces

**arXiv ID:** 2612.06656 | [PDF](https://arxiv.org/pdf/2612.06656v1)

**作者:** Phone Thiha Kyaw `[一作]` (University of Toronto Institute for Aerospace Studies), Jonathan Kelly `[通讯]` (University of Toronto Institute for Aerospace Studies)

**关键词:** `Robotics` `Robotic Intelligence`

本文提出了一种基于分层配置空间的离散-连续规划方法，能够在不预先定义模式或操作符的情况下直接从约束中发现决策并规划运动路径。 创新点在于将离散决策视为分层空间中相邻层的转移，利用几何约束直接构造模式和转移，并在搜索过程中动态发现这些层和转移，从而消除手工建模。 使用的技术包括：分层配置空间理论、基于约束的投影（阻尼Gauss–Newton迭代）、RRT式随机采样、交叉扩展与目标连接、以及自动与受控转移的判定。 实验数据集来自两个公开基准：contact-rich manipulation（如非握持、手中、插入、包装、装配、堆叠）和task‑and‑motion planning（TAMP，如Obstruction2D、Rearrangement）。 与传统多模态规划器（需要手工模式、操作符或专用采样器）相比，本文方法在所有基准任务中均实现了90%–100%的成功率，且中位规划时间通常低于一分钟，显示出更高的通用性和效率。 局限性包括：依赖于精确约束和运动学/准静态模型，投影与转移计算在高维或复杂约束下可能效率低下；未在真实机器人上验证；对于动态或不确定环境的适应性尚未深入探讨。

---

## 576. COIN: Training-Free Remote-Sensing Mapping From a Few Labeled Regions via TabPFN In-Context Learning

**arXiv ID:** 2612.06662 | [PDF](https://arxiv.org/pdf/2612.06662v1)

**作者:** Sha Lu `[一作]` (Adelaide University), Stefan Peters `[通讯]` (Adelaide University)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Image` `Agriculture Related`

在遥感图像中仅用少量手工标注的区域，使用冻结的TabPFN进行无训练的区域级推理，生成完整分割图。 将超像素分割、区域特征描述与Tabular Prior-Data Fitted Network（TabPFN）的上下文学习结合，构成训练自由、可适用于多光谱的COIN方法。 超像素分割（SLIC）、区域特征描述符（光谱统计、纹理、形状等）以及无训练的TabPFN进行推理。 YAM6多光谱火烟场景（12幅）与Biodiversity多光谱植被监测数据（6个站点），后者用于模拟标签。 与随机森林、梯度提升树、最近邻等传统分类器对比；在烟雾场景中COIN平均F1为0.707，优于基线；在植被场景中COIN mIoU为0.710，超过基线且树模型即使使用多倍标签也无法追赶。 仅在单一图像内部传播标签，无法跨图像迁移；受限于超像素边界，模糊目标易受影响；评估样本有限（12场景和6站点），基线未进行调参。

---

## 577. CS-WAM: Conformal Safety-Shielded Latent World-Action Models for Real-Time Out-of-Distribution Autonomous Driving

**arXiv ID:** 2612.07204 | [PDF](https://arxiv.org/pdf/2612.07204v1)

**作者:** Jianxun Cui `[一作]` (Harbin Institute of Technology), Tianhao Yang `[通讯]` (Harbin Institute of Technology)

**关键词:** `Robotics` `Autonomous Driving` `Auto Encoder` `World Model` `Point Cloud` `Time Series`

提出CS-WAM框架，将Conformal Safety与Compact Latent World-Action Model结合，实现分布无关在线安全包络与实时闭式纵向安全盾，提升闭环OOV安全性能。 创新点在于：①无裁剪的最大时域在线自适应Conformal推断，实时调节安全阈值；②精确闭式盒约束KKT求解的纵向安全盾，避免迭代QP导致的尾部延迟；③整体架构实现618 Hz单核低延迟，且在OOV场景下保持近90%安全覆盖。 技术手段包括Conformal Prediction、在线自适应估计（Unclipped ACI）、批量无梯度前向滚动预测、KKT闭式求解、Compact Latent World-Action Model以及深度学习编码器。 使用数据集：Occ3D‑nuScenes、OccStress‑nuScenes（感知扰动版本）以及MetaDrive 0.4.3（闭环仿真测试）。 与Unshielded、Fixed-Margin、Static‑CP、CBF‑QP、E2E‑BC等基线进行对比；在OOV密集交通、传感器盲区和动力学失效场景下，CS‑WAM实现约90%安全覆盖、碰撞率降为0%、总违规率从59%降至31%，P99延迟为1.75 ms，低于CBF‑QP的6.23 ms，单核频率达618 Hz。 局限性包括：对曲线切入时的离线退出仍有一定比例；未对完整时序3D占位模型实现在线自适应；侧向安全盾尚未加入，未来可进一步提升曲线安全性能。

---

## 578. Personalization Without the Person: A Scoping Review of Physical AI in Assistive and Rehabilitative Systems

**arXiv ID:** 2612.06472 | [PDF](https://arxiv.org/pdf/2612.06472v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction`

---

## 579. A barycentric-refinement-based Isomanifold Stuffing strategy for domains with smooth boundaries

**arXiv ID:** 2612.06630 | [PDF](https://arxiv.org/pdf/2612.06630v1)

**作者:** John I. Parks `[一作]` (Pennsylvania State University), Mathijs Wintraecken `[通讯]` (Inria Sophia Antipolis - Méditerranée)

**关键词:** `Computational Geometry` `Mesh`

在高维空间（d≥4）中提出并实现了一种基于等价分解（barycentric refinement）与Isomanifold Stuffing的环境受限三角剖分方法，涵盖了超平面与d-简单形交点的系统分类、基于收缩数据的分解与连续边界恢复流程，并在4D时空中对扩展三维几何体进行实验验证。 创新点包括：① 为超平面与d-简单形的交点提供完整的非退化与退化分类与概率分析；② 定义并证明一种可保证正体积的收缩数据驱动的barycentric分解（RBD）方法；③ 设计了无需昂贵几何谓词的自动生成stencil机制；④ 通过该方法实现了第二阶收敛的受限三角剖分。 使用技术主要有：Isomanifold Stuffing、CFK（Coxeter–Freudenthal–Kuhn）分解、barycentric分解与收缩数据、连续边界恢复、几何概率分析、体积误差评估与日志-日志误差阶数计算。 实验数据集包括六种在4D中随时间扩张的截锥几何体，源自三维模型：Sphere、Gourd 1、Gourd 2、Pool Toy、Fish、Cow；每个模型在t∈[0,2]期间按α(t)=1+βt（β=0.5）扩展。 方法与传统barycentric分解在相同几何体与网格级别下进行对比；通过计算体积误差E_vol并绘制误差对网格尺寸h的对数图，测得本方法实现O(h²)的第二阶收敛，优于传统方法的O(h¹)；误差在简单几何体上更小，复杂几何体上略大。 局限性包括：尚未对生成的环境三角形体积质量做深入分析；仅在中等复杂度几何体上验证；对退化交点的处理仍需进一步完善；高维下stencil组合的组合爆炸可能影响可扩展性；依赖CFK超域与动态BRep的实现。

---

## 580. Monotone Enumeration of Minimal Unique Substrings in Compressed Space

**arXiv ID:** 2612.07135 | [PDF](https://arxiv.org/pdf/2612.07135v1)

**作者:** Tomohiro I `[一作]`, Dominik Köppl `[通讯]`

**关键词:** `Data Structures and Algorithms` `Computational Efficiency` `Text`

本文研究了文本中最小唯一子串（MUS）的枚举与计算，提出了一种通用的阶梯（staircase）框架，并给出了基于RLBWT、语法（grammar）和δ-最优索引的多种时间空间权衡实现。 创新点在于：
- 引入阶梯框架通过单调性直接从RLBWT采样的PLCP值推导R(i)、L(j)并实现O(r)时间、O(r)空间的MUS枚举；
- 在该框架下统一了三种不同索引（RLBWT、内部片段唯一性 oracle、δ-最优索引）的实现方式；
- 提供了从RLBWT直接构造Suffix Array与LCP样本的O(r log^4 n)算法；
- 将MUS枚举与净出现（net occurrence）关联，实现了O(1)额外时间/空间的净出现输出。 主要技术包括：
- 基于RLBWT的区间交换（interval exchange）与Rauzy归约（Rauzy induction）实现高效采样；
- 使用文本排序的PLCP样本与可归约PLCP递推实现R(i)、L(j)的计算；
- 通过阶段化（phase）化简Rauzy步骤，降低复杂度；
- 语法（straight‑line/ RLSLP）与内部模式匹配（IPM）实现内部片段唯一性查询；
- δ-最优索引结合SA/ISA/LCE查询实现O((k+1)log^4+ε n)枚举。 本文主要针对理论分析，未给出具体实验数据集，讨论的是任意长度 n 的通用文本；在示例中使用了 mississippi$、xyxxyxyx$ 等人工文本来说明算法过程。 对比方法：
- 与传统 RLBWT‑基准（O(n) 处理、O(n) 空间）相比，本文实现了 O(r) 运行时间与 O(r) 额外空间（r 为 BWT 运行数，通常 r ≪ n）；
- 与语法索引（如 RLSLP）相比，本文提供了 O(h log n Σ ⌈n/|M|⌉) 的输出长度敏感时间；
- 与 δ‑最优索引相比，本文实现了 O((k+1)log^4+ε n) 的时间，空间保持在 O(δ(T) log^4+ε n)。
总体而言，在高度重复文本上，本文的方法在时间与空间均实现了显著改进。 局限性：
- 仍保留对数因子（O(log^4 n)、O(log^2 n) 等）导致的时间常数较大；
- 语法唯一性查询的时间仍为 O(h⌈n/|P|⌉)，未能实现多项式对数级别的查询；
- 需要 RLBWT、语法或 δ‑索引的预处理，若无这些结构需额外构建；
- 对非常大文本的实际实现与实验评估尚未给出。

---

## 581. How Far Can We Compress? On the Limits of KV Caching for Vision-and-Language Navigation

**arXiv ID:** 2612.06975 | [PDF](https://arxiv.org/pdf/2612.06975v1)

**作者:** Wenhan Jiang `[一作]` (Shenzhen University), Pan Zhou `[通讯]` (Singapore Management University)

**关键词:** `Computer Vision and Pattern Recognition` `Compression` `Vision Language Model` `Transformer` `Reinforcement Learning` `Multimodality` `Video` `Text`

针对视觉语言导航中的键值缓存压缩，提出了训练无关的两阶段压缩方法：先用注意力决定保留的条目，再用注意力输出重建误差决定每个条目的量化精度。 首次揭示删除和量化对缓存条目的重要性不同，提出分别使用注意力和重建损失作为操作特定信号，显著提升压缩效果。 基于注意力加权的保留、按查询的输出重建误差驱动的混合精度分配，以及离线测量的删除/量化/恢复损失作为oracle。 在NaVid、NaVILA和StreamVLN三大视觉语言导航框架上，使用R2R-CE和RxR-CE进行验证。 与共享重要性排名、适配的五种基线以及TOVA Eviction进行对比，压缩约18×后仍保留95.7%–102%原始成功率，oracle可进一步提升16%–38% NLL。 方法依赖注意力信息，对长序列中的旧视觉条目仍有一定敏感度；目前仅在三大框架验证，尚未探究跨模型泛化。

---

## 582. STIER: Stereo-Anchored, Identity-Aware Metric 4D Hand Egocentric Reconstruction for Robot Learning

**arXiv ID:** 2612.07222 | [PDF](https://arxiv.org/pdf/2612.07222v1)

**作者:** Yuanfan Xu `[一作]` (Striding AI), Chao Yu `[通讯]` (Tsinghua University)

**关键词:** `Robotics` `Pose Estimation` `Object Detection` `Object Tracking` `Transformer` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Image` `Time Series` `Multimodality`

STIER框架从校准的立体视角人类 egocentric 视频中恢复精确的手部运动，解决了佩戴者手部的语义识别、尺度与位置重建以及连续性问题。 其创新点在于结合任务微调的视觉语言模型与高效追踪实现佩戴者手部的语义关联，并利用校准几何对预训练的时间手部模型进行尺度锚定，同时保持MANO骨架结构。 主要技术包括任务微调的Qwen VLM、SAM3+EfficientTAM做手部检测与追踪、HaWoR进行时间手部结构预测、WiLoR提供图像空间关节点、立体三角测量实现尺度与位置锚定、Kalman滤波与RTS平滑后续运动。 实验使用了HOT3D‑Quest、UmeTrack以及SHOW3D三大 egocentric 视频数据集。 与WiLoR、HaWoR等基线在三大基准上的对比显示，STIER在绝对MPJPE上平均降低约40%+，PCK@50提升至90%以上；在三项真实机器人任务中，基于STIER恢复的运动训练的成功率提升至60%以上。 限制方面包括：仅适用于已校准的立体相机；对极端遮挡或多手场景的识别仍有误差；系统为离线流程，实时性能受限。

---

## 583. PTT-Lab: A Platform for Multi-Granularity Personalized Turing Tests

**arXiv ID:** 2612.06886 | [PDF](https://arxiv.org/pdf/2612.06886v1)

**作者:** Shuo Miao `[一作]` (Tsinghua University), Yiqun Liu `[通讯]` (Tsinghua University)

**关键词:** `Artificial Intelligence` `Classification` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Supervised Fine-Tuning` `Text` `Benchmark`

提出个性化图灵测试（PTT）并实现了PTT‑Lab平台，支持多粒度学术文本的个体模拟评估； 首次将个体模拟的真实性评估系统化为盲评图灵测试，并提供可扩展的多粒度、信息曝光级别评测框架； 采用Web前端交互、后端日志记录、人工标注与解释、基线模型（如Qwen、DeepSeek、GPT）及检索/LoRA/Embedding等技术； 使用包含21位作者、5个学科、中文英文共计约10万句学术文本的语料库； 通过人类评审的真假判断、置信度和解释与现有8种基线方法进行比较，展示不同粒度与曝光水平对识别准确率的影响，但具体数值未给出； 局限在于仅针对学术写作、样本量有限、缺乏实验结果展示、未使用眼动追踪等细粒度行为数据。

---

## 584. Why Do Audio Deepfake Detectors Fail Out-of-Distribution? A Mechanistic Analysis Across Languages and Generators

**arXiv ID:** 2612.06349 | [PDF](https://arxiv.org/pdf/2612.06349v1)

**作者:** Waleed Umar `[一作]` (COMSATS University Islamabad), Uzair Iqbal `[通讯]` (COMSATS University Islamabad)

**通讯引用:** 810 | [OpenAlex ID](https://openalex.org/A5071642857)

**关键词:** `Sound` `Anomaly Detection` `Classification` `Representation Learning` `Explainability and Interpretability` `Transformer` `Auto Encoder` `Contrastive Learning` `Audio` `Sequential`

本文通过对深度伪造语音检测器内部表示进行机制化解释，利用Top‑K稀疏自编码器识别出四个与合成痕迹相关的潜在特征，并通过零拷贝干预验证这些特征在不同语言与合成器下的代表性缺失（representation deficit）与检测失效之间的因果关系。 创新点在于首次将稀疏自编码器与自监督语音模型相结合，构建可解释的潜在空间；通过跨语言、跨合成器的零拷贝干预实现对失效样本的恢复与对正确检测样本的反转，提供了可复现的“代表性缺失”概念和干预验证框架；并在WavLM与Wav2Vec 2.0两种架构上证明了该机制的普适性。 技术方法包括：自监督语音编码器（WavLM、Wav2Vec 2.0）提取中间层表示；Top‑K稀疏自编码器（M=3072，K=32）学习过完备字典；特征选择基于伪造专属性（S_j）与激活普遍性（P_j）；零拷贝正向与反向干预（α调节）以及激活归一化去除；线性对数itlog传播分析；以及跨语种、跨生成器的可视化与统计评估。 使用的数据集包括：ASVspoof 2021 训练集、FLEURS 公开真实语音（英语、乌尔都语、阿拉伯语、德语），MLAAD 合成语音（Bark、XTTS‑v1.1、XTTS‑v2）以及 Edge‑TTS/Neural 等多种合成器；实验涵盖四种语言（英、乌、阿、德）和三种生成器，共计约9k 语音样本。 比较方法：在不重新训练或微调检测器的情况下，先评估基线性能（准确率、EER、FNR），随后对失效样本进行正向干预恢复率（约 45–50%），对正确检测样本进行反向干预翻转率（约 27–30%）。与传统黑盒评估相比，本文在零拷贝干预下实现了显著的误检恢复，同时保持高真负率；在WavLM中恢复率可达 52% ，在Wav2Vec 2.0中恢复率约 33%。 局限性包括：仅识别并干预四个潜在特征，可能忽略其它重要痕迹；干预效果受干预幅度与帧覆盖率影响，激活归一化去除未必能完全反映特征重要性；跨架构验证仅涵盖两种模型，其他自监督模型可能表现不同；实验未考虑动态语音条件（噪声、语速变化）下的泛化；以及未对干预后的潜在鲁棒性（如对抗样本）进行深入分析。

---

## 585. Choosing What to Adapt to: Camera Control for Test-Time Adaptation

**arXiv ID:** 2612.06741 | [PDF](https://arxiv.org/pdf/2612.06741v1)

**作者:** Hongjun Suh `[一作]` (Seoul National University), Hyung-Sin Kim `[通讯]` (Seoul National University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Domain Adaptation` `Convolutional Neural Network` `Image`

提出了一个无标签的摄像机设置选择策略 CAP，在测试时适应时为模型选择最佳摄像机设置，并在单一设置上持续采集和适应。 首次结合冻结模型置信度与像素熵进行局部搜索，发现冻结最佳设置不一定是适应后最佳，并提供可选的无标签探测步骤。 使用 OSUB 多臂赌博机搜索策略、TENT/SPA 等测试时适应方法、统计修复、像素熵、预测熵等无标签信号。 ImageNet‑ES Diverse 数据集，包含 1000 场景、27 个相机设置、六个照明环境，以及后置 15 种畸变的物理重捕。 与 auto‑exposure、Lens、冻结最佳设置、TTA‑最佳设置等基线比较，CAP 在全流准确率上比 auto‑exposure 提升 16.7 个百分点，比 Lens 提升 6.6 个百分点，略低于有标签的 TTA‑最佳设置。 仅在单一相机和照明条件下验证，曝光依赖的真实畸变（如雾、雪）仅通过后置数字畸变模拟，且无标签探测在部分模型上并未显著提升。

---

## 586. ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

**arXiv ID:** 2612.07307 | [PDF](https://arxiv.org/pdf/2612.07307v1)

**作者:** Peiyang Liu `[一作]` (Peking University), Wei Ye `[通讯]` (Peking University)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Text` `Benchmark`

创建了ReviewBench-M基准，评估LLM在真实Pull‑Request维护任务中的代码质量与可维护性表现。 将真实PR评论转化为可执行的离线任务，并结合三族LLM评审与静态分析，形成多维度的可验证评估框架。 使用离线Docker容器、三阶段评估管线、三族LLM评审（Claude、Gemini、GPT）以及Lizard等静态指标工具。 收集了91个GitHub仓库、100个PR维护任务，涵盖13种语言，共约1,300次模型运行。 通过与13个模型对比，发现90%通过测试但仅43%通过维护性评审，顶尖模型（Claude Fable 5.2、GPT‑6.1 Terra）达到72%通过率。 局限在于仅覆盖单PR范围、测试覆盖不足、评审缺乏人类黄金标签、未包含大规模迁移与多轮讨论。

---

## 587. Information Principle Guided Structure Refinement for Robust Signed Graph Learning

**arXiv ID:** 2612.07320 | [PDF](https://arxiv.org/pdf/2612.07320v1)

**作者:** Junran Wu `[一作]` (Beihang University), Ke Xu `[通讯]` (Beihang University)

**关键词:** `Artificial Intelligence` `Representation Learning` `Graph Neural Network` `Graph` `Finance Related` `Benchmark`

提出一种基于结构熵的鲁棒Signed Graph Neural Network框架（RobSign），通过潜在连接挖掘、结构熵最小化解码以及不确定性感知重构三步显式优化图结构，以提升在噪声干扰下的链接符号预测性能。 创新点：①首次将结构熵原理应用于有符号图的显式去噪；②设计三阶段完整的结构精炼流程，结合正负边两侧潜在连接挖掘；③通过编码树的熵引导采样实现不确定性感知的结构重构，避免传统隐式结构学习中的噪声扩散。 核心技术：结构熵（Structural Entropy）最小化、k‑NN潜在连接挖掘（正负两侧）、编码树（Encoding Tree）构建、基于熵的随机采样策略、不确定性感知边权重重构；模型基底使用SGCN等主流SGNN编码器。 使用四个公开有符号图数据集：Bitcoin_OTC、Bitcoin_Alpha、Epinions、Slashdot，均在不同噪声比例（0%、10%、20%、25%）下进行实验。 与传统SGNN（SGCN、SNEA、SDGNN、MSGNN、SE‑SGformer）以及鲁棒SGNN（SGCL、GS‑GNN、SBGCL、RSGNN、LRWSB、RIDGE）进行对比。实验采用链路符号预测任务，评估指标为AUC和Binary‑F1。RobSign在所有噪声级别上均显著优于基线，尤其在10%–25%噪声时提升幅度可达6%–13%，并在对抗性噪声下保持较高鲁棒性。 局限性：①对超参数（编码树高度K、采样系数η、k‑NN阈值）敏感，需要经验调优；②目前仅在四个中等规模数据集和链路符号预测任务上验证，缺乏大规模或多任务的推广实验；③结构熵对有符号图的理论解释仍属经验性，缺乏完整的形式化扩展；④算法在极高噪声或动态图场景下的适应性尚未充分评估。

---

## 588. WiREBench: Evaluating AI Agents' Capabilities in Reverse-Engineering Black-Box Applications in the Real World

**arXiv ID:** 2612.06370 | [PDF](https://arxiv.org/pdf/2612.06370v1)

**作者:** Alexandra Maxwell `[一作]` (Princeton University), Dawn Song `[通讯]` (UC Berkeley)

**关键词:** `Cryptography and Security` `Adversarial Attack` `Safty and Privacy` `Benchmark` `Large Language Model` `Agentic AI` `Text`

提出基于真实移动应用的黑盒加密协议逆向与漏洞挖掘基准WireBench，并在未审计的应用中发现63个静态密钥加密漏洞。 创新点在于提供真实世界黑盒应用的端到端逆向基准、自动化大规模协议审计流水线，以及结合动态 instrumentation 与工具调用的评估框架。 使用LLM+Agent（Claude Opus、GPT‑5.4、Gemini）、Cuttlefish虚拟Android、Frida动态Hook、radare2、jadx等静态工具以及PCAP分析。 使用WireBench 22协议61子任务（历史已知CVE）以及2,000份未审计APK与网络抓包数据集。 采用180分钟/15美元预算的实验，比较三大模型/ harness 组合，平均desc‑vuln 50–55%，poc‑decrypt 55–63%，repro 62–67%；动态工具使用显著提升成功率，静态仅模式成功率约45%。 局限性包括数据集偏向中文市场静态密钥漏洞，缺乏交互式攻击实验，服务器可用性不稳定，且模型版本变动导致部分实验失效，难以保证未来实验无记忆污染。

---

## 589. Isaac 0.5: Percepts Scale Control

**arXiv ID:** 2612.07098 | [PDF](https://arxiv.org/pdf/2612.07098v1)

**作者:** Perceptron Team `[一作]` `[通讯]`, Perceptron Team

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Representation Learning` `Transformer` `Mixture of Experts` `Vision Language Model` `Vision-Language-Action Model` `Diffusion model` `Flow-based Model` `Video` `Text` `Multimodality`

论文提出了 Isaac 0.5——一个36B参数的开源、稀疏计算基础模型，能够统一视频感知、具身视觉推理与机器人控制，支持语言输出、定位、离散 FAST 动作以及连续 Flow 动作。 创新点包括：① 统一的稀疏背骨与零专家路由（null‑expert routing），让不同任务在同一模型中动态分配计算；② 自监督的未来‑感知（future‑percept）预测目标，利用数百万小时无标签视频提升表示；③ 视频与机器人轨迹的协同规模实验，展示 1 M 小时视频可将所需遥控时间压缩 210×；④ mHarmony 强类型编译器和可扩展的两阶段推理体系，保证多模态数据与动作接口的兼容性。 技术手段包括：Transformer‑based sparse MoE backbone、GDN 线性注意力、Flow/DiT 连续控制模块、FAST 离散词表、零专家路由、mHarmony 事件流编译、分布式视觉平衡、组查询注意力实现批量 Flow 训练、两阶段 vLLM‑Omni 推理。 使用的数据集：1 M 小时通用视频、80:30:30 比例的被动第一人称视频、UMI 手持抓取视频、约 100k 小时的任务特定遥控轨迹、Egocentric 视角抓取数据、图像/文本/文档/问答等多模态语料；全部通过 mHarmony 统一格式后混合训练。 与基线对比：在多项感知基准（HallusionBench 77.4 vs 69.8，VideoPhy2 64.8 vs 60.8），具身推理基准（VSI‑Bench 64.99 vs 61.7），以及闭环控制任务（YAM、LIBERO 等）上均实现领先或相当性能。规模实验表明，1 M 小时视频可将遥控需求从 2 k 小时降至 20–30 小时，弹性系数约 0.6–0.8。 局限性：① 关键自监督目标与未来‑感知目标的实现细节与损失保持保密；② 大规模视频与遥控数据的采集成本仍高，且在某些复杂环境下仍需大量遥控；③ 虽支持多体机器人，但对极端硬件差异（如极限关节动态或特殊控制协议）仍需额外适配；④ 模型的稀疏计算与两阶段推理在不同硬件上需进一步调优，未覆盖所有低功耗边缘设备。

---

## 590. TimelyAD: Audio Description Generation with Spoken-Time Awareness

**arXiv ID:** 2612.06481 | [PDF](https://arxiv.org/pdf/2612.06481v1)

**作者:** Balaji Darur `[一作]` (IIIT Hyderabad), Makarand Tapaswi `[通讯]` (IIIT Hyderabad)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Large Language Model` `Vision Language Model` `Supervised Fine-Tuning` `Video` `Audio` `Text` `Multimodality`

提出一种能够一次性生成整个视频的音频描述（AD）脚本的模型，模型在生成过程中同时决定描述内容、时间位置和表达方式。 创新点在于：①首次在训练时让模型学习并预测“时间预算” token，实时估计每个词语剩余可用时间，从而让描述更贴合对话间隙；②采用两阶段流程——先用冻结的视觉语言模型生成密集的时标描述，再用细化的 AD 写作模型利用完整视频、对话、角色信息和时间预算进行全局生成。 使用的技术主要包括：大规模视觉语言模型（如 Qwen3.8-27B）进行密集描述，较小的可微调 VLM（Qwen3.5-4B）负责 AD 写作，LoRA 微调、时间预算 token 设计、交叉熵损失训练，并结合文本到语音模型估算词语时长。 使用的数据集包括 CMD‑AD（8,023 训练视频）、REFRAMED（1,836 训练段）、MAD‑Eval（10 电影）以及 MTG‑AD（YouTube 视频）进行零样本和微调评估。 与现有方法（如 StrAD‑FT、READ、Cue2Narrate、WWH 等）在 segment‑level 与 video‑level 评测中均取得领先或相近成绩，CMD‑AD 上在所有指标上排名第一，REFRAMED 也取得最高分，MAD‑Eval 零样本得分最高，MTG‑AD 与商业前沿模型相当。 局限性在于：①时间预算 token 仍基于训练数据估计，真实口语时长可能偏差；②模型依赖完整视频和对话信息，无法直接处理无字幕或对话缺失的内容；③在极长视频或多语言场景下的泛化性能尚未充分验证。

---

## 591. Multimodal Temporal Alignment for Video In-Context Learning

**arXiv ID:** 2612.07131 | [PDF](https://arxiv.org/pdf/2612.07131v1)

**作者:** Yuan Sheng `[一作]` (University of Science and Technology of China), Shuo Wang `[通讯]` (University of Science and Technology of China)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Vision Language Model` `Transformer` `Retrieval-Augmented Generation` `Video` `Text` `Multimodality`

提出了多模态时间对齐（MTA）框架，改进视频上下文学习中的演示选择。 创新点在于基于查询的文本熵自适应多模态检索以及细粒度段级稀疏匹配与Drop‑DTW时间对齐的两阶段排序。 采用文本和视频的全局与段级嵌入，结合熵加权融合、稀疏双向匹配、Drop‑DTW动态规划等技术。 在七个多样化视频基准（Drive&Act、CapERA、UCF‑Crime、Sports‑QA、SurgPub‑Video、IndustryEQA、MarineEVT）上进行实验。 与零样本、随机、SimRank和VideoICL等训练自由基线相比，MTA在所有三个Video‑LLM后端上均提升约10%以上的准确率，并在关键任务上提升多达21%。 局限性包括对超参数（如熵温度、稀疏比例、Drop‑DTW阈值）的依赖，以及在极短视频或高噪声场景下对段级表示的鲁棒性不足。

---

## 592. RaDiGen: Radar Data Generation via Multi-Channel Conditional Diffusion

**arXiv ID:** 2612.07217 | [PDF](https://arxiv.org/pdf/2612.07217v1)

**作者:** Anming Bai `[一作]` (Beijing Institute of Technology), Quanhua Liu `[通讯]` (Beijing Institute of Technology)

**关键词:** `Hardware Architecture` `Generation` `Data Synthesis` `Diffusion model` `Score-based Model` `Time Series`

提出RaDiGen框架，通过多通道条件扩散生成微多普勒谱并可重构原始雷达复杂数据； 创新点在于将原始雷达信号转化为保留频带信息的多通道中间表示，并利用联合条件扩散模型生成完整的多通道谱，显著提升生成质量； 使用短时傅里叶变换、归一化对数幅值、条件扩散（DDIM）与U-Net去噪器、Griffin‑Lim相位估计； 使用基于分段行人后向散射模型的模拟雷达数据集（Base 与 Extended 两个版本，分别包含 900 和 3000 条样本）； 与直接生成（生成复杂样本）对比，RaDiGen在 Base 数据集上平均 SSIM 0.8149（比 0.3005 高），线性幅值相对误差 0.0935（比 0.7689 低）；在 Extended 数据集上无插值测试平均 SSIM 0.7423，单参数插值测试 SSIM 介于 0.567–0.709 之间； 限制：生成的中间表示无法唯一确定原始复数信号，缺乏跨通道相位信息导致重构误差较大；实验仅在模拟数据上，未验证在真实测量数据中的表现；

---

## 593. NaviDrive: Navigation Reasoning with Intent-Specific Experts for End-to-End Autonomous Driving

**arXiv ID:** 2612.07032 | [PDF](https://arxiv.org/pdf/2612.07032v1)

**作者:** Jungho Kim `[一作]` (Seoul National University), Jun Won Choi `[通讯]` (Seoul National University)

**关键词:** `Robotics` `Autonomous Driving` `Convolutional Neural Network` `Transformer` `Mixture of Experts` `Gaussian Splatting` `Image` `Video` `Point Cloud`

提出NaviDrive，一个端到端框架，在标准地图路线路径上显式推断导航意图并用专用轨迹专家执行。 通过显式导航元动作预测与多专家决策以及安全护栏，将路段级路线转化为车道级动作，并引入对抗性导航增强以解决数据不平衡。 利用BEV特征融合、Transformer解码器、Sparse World Network、Safety Guardrail以及3D Gaussian Splatting渲染对抗样本。 训练使用NAVSIM日志并结合CFN Aug生成的数据，评估在Odyssey、HUGSIM和NAVSIM测试集。 与DiffusionDrive、SafeDrive等基线在闭环Odyssey上RouteDS提升至74.4（高于SafeDrive^* 54.4），在HUGSIM上HD-Score 40.9，NAVSIM上EPDMS 90.8，显著领先。 对高频车道变换和极端交叉路口的处理仍有限，依赖标准地图和渲染数据，且对真实多样性可能存在偏差。

---

## 594. Making Generative Protein Language Models Faster and Less Repetitive with Post-Training

**arXiv ID:** 2612.06694 | [PDF](https://arxiv.org/pdf/2612.06694v1)

**作者:** Jake Silberg `[一作]` (Stanford University), James Zou `[通讯]` (Stanford University)

**关键词:** `Artificial Intelligence` `Generation` `Protein Structure Prediction` `Transformer` `Diffusion model` `Reinforcement Learning` `Biomedical Data` `Sequential`

在原有的 DPLM 离散扩散模型上，开发了两阶段的后训练流程 PostProt，通过自校正微调（Self‑Correction Fine‑Tuning）和基于奖励的强化学习（RL）进一步优化，显著减少序列重复、降低低复杂度区域，并提升生成速度。该流程同样可迁移至 ESM3，且可作为 DISCO 的无训练替换点，降低过度生成的 E/K 氨基酸。 创新点包括：① 将自校正微调与 RL 结合形成“Post‑Prot‑n”中间检查点，实现对已生成位置的自我纠正，从根本上缓解训练与采样之间的失配；② 设计了 MARA（Mode‑Anchored Reward Augmentation）奖励增强机制，在离散扩散的 RL 训练中使用伪 log‑概率避免模式坍塌；③ 通过单行代码替换 DISCO 的 DPLM 检查点，直接降低 E/K 过量生成，证明中间检查点可作为无训练改进方案。 使用了 ProSeCo 的自校正微调、离散扩散模型（DPLM、ESM3）、强化学习（REINFORCE + MARA）、ESMFold 作为结构奖励、ESM‑2‑650M 作为 Fréchet 距离度量，以及标准的序列/结构聚类工具（MMseqs2、TM‑align）。 主要数据集为 UniRef50 的训练集（约 500k 条序列）用于微调，随后对 2000 条生成序列进行评估；还使用了 ESM3 训练集（250k 条序列）和 DISCO 所依赖的 AlphaFold‑3/PDB 数据，进行低复杂度、E/K 分布等比较。 与原始 DPLM（500 步）对比，PostProt 只需 20 步即可得到相同或更高的 Utility（pTM+pLDDT 平均值），低复杂度比例从 10.8% 降至 0.4%（减少 96%），重复率显著下降；在 DISCO 中，切换至 PostProt‑n 检查点将 E+K 含量从 35.4% 降至 32.9%（降低 7%），低复杂度也下降；同时保持结构一致性指标（2cscTM、2cpLDDT 等）不变。 局限性包括：① 仅使用 REINFORCE 进行 RL，可能无法充分探索更高效的策略；② MARA 的奖励阈值与 β 参数需经验调优，过长训练易导致模式坍塌；③ 目前仅验证在 DPLM、ESM3 与 DISCO 上，尚未评估在其他离散扩散模型或更大规模生成任务中的泛化能力；④ 低复杂度与 E/K 评估仍基于单一工具（segmasker、PDB 统计），未来需结合实验验证。

---

## 595. O-JARA: O-RAN-centric Joint Admission Control and Resource Allocation for Service-level Guarantee

**arXiv ID:** 2612.07056 | [PDF](https://arxiv.org/pdf/2612.07056v1)

**作者:** Minkwon Lee `[一作]` (Ulsan National Institute of Science and Technology), Hyoil Kim `[通讯]` (Ulsan National Institute of Science and Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning` `Tabular` `Time Series`

提出了O-JARA框架，实现6G网络中多类服务级别协议（SLA）下的用户入网控制与资源分配，以最大化运营商收入。 创新点在于采用层次强化学习将入网控制与资源分配拆分为高层类比率决策和低层用户级资源分配，利用类级状态/动作维度约简并通过参数共享实现高效信用分配。 使用了O-RAN架构中的near-RT RIC xApp、PPO层次强化学习以及共享参数的神经网络资源分配策略。 通过仿真生成的单小区5G NR + 边缘计算环境，包含50个UE（Gold/Silver/Bronze三类）随机移动、Poisson入网请求、基于3GPP TR38.901路径损耗等模型，作为实验数据集。 将O-JARA与四个基线（阈值AC+PF、贪心AC+PF、RA-only RL、AC-only RL）及两种消融版本进行对比，结果显示O-JARA在总收入、收入效率（最高0.68）和各类SLA达成率（Gold类最高0.91）上均优于基线。 局限性在于仅在仿真环境中验证，未考虑多小区/多gNB协同；算法对极高负载或不同服务模型的泛化能力有限，且依赖精确的SLA和SNR测量。

---

## 596. Fine-Grained Detection of Apparel Components and Accessories for Intelligent Digital Fashion Systems

**arXiv ID:** 2612.07487 | [PDF](https://arxiv.org/pdf/2612.07487v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computer Vision and Pattern Recognition`

---

## 597. Coverage as a Constraint: Learning Dual-Ascent Calibration for Conformal Quantile Forecasting

**arXiv ID:** 2612.07369 | [PDF](https://arxiv.org/pdf/2612.07369v1)

**作者:** Zhijin Wang `[一作]` (Jimei University), Xiufeng Liu `[通讯]` (Technical University of Denmark)

**关键词:** `Machine Learning` `Optimization` `Transformer` `Time Series` `Tabular`

提出 LaCQF，一种基于 Lagrangian 视角的概率时间序列预测校准框架，能在训练时自适应校准并在部署时通过每侧在线更新实现覆盖率自适应。 创新点在于将覆盖率视为两侧一侧约束的受限优化问题，推导出校准感知的训练损失、分割式 warm‑start 的阈值初始化，以及可独立更新的下界/上界；证明训练损失在 2/α 的 miss 权重下一致，在线更新等价于梯度下降，并给出漂移下的覆盖跟踪上界。 采用 Lagrangian 损失（pinball+宽度+交叉项）、分割式自适应阈值 warm‑start、EMA 平滑的每侧在线更新、RevIN+AR 量化头的预测骨干、AdamW + StepLR 的训练策略，以及批量梯度下降和投影更新。 使用八个多变量时间序列基准：ETTh1、ETTh2、ETTm1、ETTm2、JenaClimate、Electricity、Traffic、Solar，变量数从 7 到 862，预测 horizon 从 7 步到 720 步。 在相同骨干权重下与无校准（NC）、Split Conformal（SC）、ACI 以及 PatchTST 等方法对比；LaCQF 在接近 0.90 的覆盖率、最低的 Calibration Error（0.0067）以及最佳 Winkler 分数（2.136）表现优异，且随着 horizon 与维度增大优势更为显著。 限制包括：步长 γ 需要针对数据集调参；在短 horizon（≤8）下与 SC/ACI 的表现相近；在线更新仅按侧聚合，难以保证每个单元格的覆盖；投影更新仅防止低覆盖，未提供细胞级覆盖保证；未与完整 Conformal PID、EQCI 等更先进方法进行直接对比。

---

## 598. SCI: Style Confounder Intervention for Cross-Domain Few-Shot Medical Image Segmentation

**arXiv ID:** 2612.07234 | [PDF](https://arxiv.org/pdf/2612.07234v1)

**作者:** Chao Fan `[一作]`, Zhenghan Yang `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Domain Adaptation` `Convolutional Neural Network` `Biomedical Data` `Image` `Computed Tomography` `Magnetic Resonance Imaging`

提出了Style Confounder Intervention（SCI）框架，针对跨域少样本医学图像分割中的风格混淆问题。 通过将域风格视为混杂变量并在特征层面做样式干预，逼近后门调整，实现了对风格的去偏和解混。 核心技术包括风格混淆银行（Style Confounder Bank）+特征层风格干预（Feature-level Style Intervention）+因果表示对齐（Causal Representation Alignment），并使用AdaIN和自适应加权。 在AMOS-CT源域训练，ISIC2018、Chest X-Ray、MI-PMR目标域评估。 与DSM、DRA、FAMNet、DSM等多种SOTA方法比较，SCI在三大目标域均显著提升DSC（例如MI-PMR 54.05% vs DSM 51.54%）。 限制在于对风格银行大小和更新策略敏感，且在极端域差异或少样本极端情况下仍可能受限。

---

## 599. RESPOND: Realistic Environment Simulation of Population and Natural Disasters with LLM-Driven Agents

**arXiv ID:** 2612.06788 | [PDF](https://arxiv.org/pdf/2612.06788v1)

**作者:** Roman Sultimov `[一作]`, Yury Maximov `[通讯]`

**关键词:** `Multiagent Systems` `Transformer` `Large Language Model` `Agentic AI` `Time Series` `Text` `Image` `Graph`

开发了 RESPOND 平台，集成实时洪水预测、基于多智能体的仿真与 LLM 驱动的代理认知，实现洪灾与人类响应的联合模拟。 创新点在于：① 将高保真洪水预测与多智能体模型紧耦合；② 用 LLM 赋能代理解释警报、道路封闭等非结构化信息；③ 在群体尺度上模拟疏散、资源获取与信息传播。 技术组合包括：高分辨率洪水预测模型（数值水文学+机器学习）、多智能体仿真框架、LLM 代理认知模块、地理信息系统。 使用的数据包括：实时气象数据、河道水文观测、数字高程模型、卫星/遥感影像以及官方报警和社交媒体文本。 与传统规则式 MAS 及现有洪水模拟器对比，RESPOND 在演化行为与决策质量上表现更逼真，能实时揭示风险热点；尽管未给出量化指标，但演示结果显示显著提升。 局限性包括：LLM 推理与实时计算的开销、对高质量数据的依赖、可扩展性问题、缺乏大规模实证评估以及对其他灾害类型的适用性待验证。

---

## 600. Traffic Light Detection using Ensemble Learning by Boosting with Color-Based Data Augmentation

**arXiv ID:** 2612.06961 | [PDF](https://arxiv.org/pdf/2612.06961v1)

**作者:** Huei-Yung Lin `[一作]` (National Taipei University of Technology), Yong-Ci Chen `[通讯]` (National Chung Cheng University)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Object Detection` `Recognition` `Convolutional Neural Network` `Image`

提出一种两阶段的交通灯检测与识别方法，先直接检测单灯位置（无框检测），再对检测到的候选框进行状态分类。 创新点包括：①基于验证集色彩差异的颜色学习式数据增强；②递归式增强与提升学习的集成框架；③对交通灯进行单灯级别标注并直接检测；④利用多模型融合显著降低漏检率。 采用YOLOv7作为检测器、YOLOv10/YOLOv9做分类；利用HSV空间色彩差异进行增广、Gaussian掩膜；集成提升学习（boosting）；用SGD训练，未使用预训练权重。 使用公开数据集LARA、LISA、WPI、Bosch、DriveU、South Korea（全部重新标注为单灯）以及台湾私有路面影像集；还加入TL‑Seoul作补充。 与Faster R‑CNN、YOLOv7/9/10等基准做对比；整体漏检率从原YOLOv7的25.13%降至2.74%，识别精度达到98.6%；分类精度平均99.4%，比基准提升明显。 局限性在于对大规模标注数据依赖强、训练与推理算力需求高、对复杂光照/遮挡下的极端场景仍有误检；且仅针对单灯检测，对灯箱结构识别兼容性有限。

---

## 601. Same Runs, Different Winner: Step-Limit Leaderboards Can Pick the Wrong Coding Agent

**arXiv ID:** 2612.06816 | [PDF](https://arxiv.org/pdf/2612.06816v1)

**作者:** Amit Singh Bhatti `[一作]` (Quantiphi), Vishal Vaddina `[通讯]` (Quantiphi)

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Benchmark` `Transformer` `Large Language Model` `Text`

本文研究了基于步数限制的编程代理排行榜的评分方法，并提出了名为CURVE的系统，用于在每一步截断时直接评估代码状态，从而揭示传统“完成时提交”评分方式的局限； 创新点在于：①首次将“停止状态”评分引入排行榜，揭示完成与停止两种评分会导致不同模型排名；②设计了低成本的CURVE框架，结合实时快照、日志重放和内容地址缓存，能够在一次长运行中生成所有子步数的评分；③通过预注册实验验证了步数限制本身会重新排序模型，表明预算约束对模型选择至关重要； 技术手段包括：长跑捕获（live snapshot）、日志重放、内容地址化测试缓存、统计置信区间、预注册检验和对比实验； 使用了SWE‑bench Verified数据集，共150个新鲜任务以及其他已知任务，测试了五个主流大模型（Sonnet、MiniMax、Luna、DeepSeek、GPT‑mini）； 比较方法：对每个模型在不同步数、token和美元预算下的“停止状态”与传统“完成时提交”两种评分进行对比，利用置信区间和配对检验评估差异。结果显示：停止状态评分普遍高于完成时提交，且在30步限制下模型排名出现反转，表明停止状态评分更能反映真实部署性能； 局限性：实验仅针对SWE‑bench验证子集，且受服务器提供商、任务依赖和网络访问限制影响；CURVE依赖对每一步的快照，可能在极大任务或高频率命令的场景下增加开销；

---

## 602. Faster Mask-Aware Label Assignment for YOLO Instance Segmentation without Changing a Single Bit

**arXiv ID:** 2612.06804 | [PDF](https://arxiv.org/pdf/2612.06804v1)

**作者:** Hao-Ting Lee `[一作]` `[通讯]`, Hao-Ting Lee

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Computational Efficiency` `Convolutional Neural Network` `Image`

提出了mask-aware label assignment的crop-window方法，使YOLO实现在保持输出完全一致的前提下显著加速。 创新点在于仅在预测框的整数窗口内完成阈值化和计数，避免了大尺寸临时缓冲，且不改变原始GEMM结果，保持位级精确。 采用精确的GEMM保持、窗口裁剪、整数前缀和、行块计数以及CUDA自动混合精度的技术实现，代码基于PyTorch实现。 在COCO val2017、SpaceNet 7以及合成训练数据上进行验证。 与原始Ultralytics实现和已修复的Fixed版本在RTX 5080上对比，平均每次调用时间降至原来的约三分之一，峰值内存减少，训练步骤时间也缩短，输出完全一致。 仅在同一硬件/软件堆栈下保证位级相同，非布尔mask或超大网格等情况仍退回原始实现；路由选择不当或小尺寸AMP调用性能略逊。

---

## 603. CORE-MAS: Counterfactual, Task-Aware Recoverable Memory for Collaborative LLM Agents

**arXiv ID:** 2612.07503 | [PDF](https://arxiv.org/pdf/2612.07503v1)

**作者:** Qun Xu `[一作]` (Shanghai Dianji University), Wenhao Liu `[通讯]` (Shanghai Dianji University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Graph`

设计并实现了一种在分布式LLM代理系统中，基于任务证据超图和故障加权覆盖的记忆分配与恢复框架 CORE‑MAS，以提升存储失效后的任务完成率。 创新点在于提出任务可恢复记忆（TCRM）目标，将任务证据建模为 AND/OR 超图；通过 Counterfactual Witness‑Robust Allocation (CWRA) 结合局部搜索实现跨代理的补全证据分配；并在查询时采用 Evidence‑Constrained Capability Recovery (ECCR) 进行验证与定向检索，三者协同实现失效后能力恢复。 采用了 AND/OR 任务证据超图（TW‑Hyper）、基于故障加权覆盖的贪婪+局部搜索分配（CWRA）、验证与定向检索恢复（ECCR）等技术，并在多代理内存框架 E‑mem 上实现。 主要使用合成采购域基准（3 种代理、8 个供应商、120 个测试任务）以及改编的 LoCoMo、MemoryArena 等公开对话与推理任务作为实验数据集。 在等预算下与复制、任务感知、频率复制、传统单拷贝等基线进行对比，CORE‑MAS 在 80% 预算下结构层和 LLM 层的故障加权任务准确率分别提升 12.9–28.8 个百分点，LLM 层平均提高 21.8–26.0 个百分点，显著优于所有复制与任务感知基线。 局限性包括：依赖合成域的完整证据，缺乏对真实失效先验的估计；四事实 AND 任务覆盖不足导致某些任务表现不佳；协调器存储依赖在紧预算下削弱性能；外部基准转移仅部分显现，未能在所有真实场景中完全超越流行复制基线。

---

## 604. AgentEOS-Bench: Benchmarking LLM Agents for Multi-Satellite Earth Observation Scheduling

**arXiv ID:** 2612.07180 | [PDF](https://arxiv.org/pdf/2612.07180v1)

**作者:** Yu Yan `[一作]` (Sun Yat-sen University), Jihe Wang `[通讯]` (Sun Yat-sen University)

**关键词:** `Artificial Intelligence` `Optimization` `Reinforcement Learning from Human Feedback` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Tabular` `Benchmark`

提出 AgentEOS-Bench 基准，用于评估 LLM 代理在多卫星地球观测排程中的完整求解器开发与性能。 创新点是将 LLM 代理赋予完整 solver 开发自由，结合细粒度评估反馈与多尺度实例，兼顾传统 OR、RL 与进化方法的公平比较。 使用 DeepSeek 或 Qwen3.8-27B 结合 DeepSeek Harness 的开放工作空间，整合贪心、动态规划、局部搜索等经典算法实现自适应排程求解器。 构建可配置实例生成器，利用真实 TLE 数据或合成参数生成不同规模、不同约束强度的多任务卫星排程数据集。 在六个规模上与 Greedy、GA、ALNS、PPO、FunSearch、EoH、ReEvo、AgentAD 等方法比较，LLM 代理在中大规模获得最高平均奖励，评估次数大幅降低，平均开发时间仅 0.54 小时。 局限在于 token 消耗高、对极端或动态约束的鲁棒性待验证，且细粒度反馈可能导致对特定实例的过拟合。

---

## 605. How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones

**arXiv ID:** 2612.07644 | [PDF](https://arxiv.org/pdf/2612.07644v1)

**作者:** Xiaoning Yu `[一作]` (University of Science and Technology of China), Bin Li `[通讯]` (University of Science and Technology of China)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Time Series` `Physics Related`

在固定工具输出、合同与基准阶梯下评估零射门LLM在热带气旋预测中的实际贡献。 提出一种通用的受控评估协议，并在气旋预测任务中证明零射门LLM缺乏可量化的案例特定技能。 使用LLM代理（Qwen2.5、Llama-3.1、Reasoning模型）、工具集（AIWP、统计模型、ERA5诊断）、契约约束、LoRA微调、基准阶梯（静态权重、监督门控）。 基于IBTrACS v04r00、ERA5、GridSat-B1数据，测试集为2021-2022年1,433条气旋预测周期。 将LLM代理与静态优先级、全局/盆地权重、监督门控以及人工设置的基准进行配对差异检验；零射门LLM与静态基准相当或略逊，LoRA微调后可匹配监督门控。 零射门LLM无法将预训练领域知识转化为案例特定预测，安全性依赖合同约束；需监督微调才能获得实质性提升；实验仅覆盖气旋预测，推广至其他科学领域需进一步验证。

---

## 606. DriftKaller: Drift-Aware PoC Migration to Downstream Linux Kernels

**arXiv ID:** 2612.07666 | [PDF](https://arxiv.org/pdf/2612.07666v1)

**作者:** Kun Hu `[一作]` (Fudan University), Wenyun Zhao `[通讯]` (Fudan University)

**关键词:** `Software Engineering` `AI Code Assistant` `Transformer` `Large Language Model` `Agentic AI` `Text`

迁移上游 Linux PoC 到下游发行版内核，解决配置选项漂移和代码上下文漂移问题。 提出多代理框架 DriftKaller，结合配置选项适配、QEMU 设置适配和基于运行时状态的 PoC 迁移，构建全局资源-配置映射并使用经验导向的技能库。 使用 LLM 代理（DeepSeek-V4-Flash）、动态追踪（ftrace、QEMU 自动化）、经验技能提炼、迭代状态诊断和 PoC 修复等技术。 使用 361 个 PoC 迁移对（Ubuntu、Fedora、SUSE、Debian）以及最新分发版中的 135 个实例，评估与 PortGPT。 与 SyzBridge、SyzDirect、Claude Code、Codex 对比，成功率 0.91（比最佳基线高 1.5×），在配置选项漂移组 1.0、代码漂移组 1.0，Token 消耗 7.74M，显著低于基线。 仅支持 Syzkaller 生成的 PoC、四大发行版、QEMU 环境，无法处理手写 PoC、其他内核或裸机/其他虚拟化平台。

---

## 607. Non-conserved Flow Control for Erasure Coding-based Network Communications

**arXiv ID:** 2612.07062 | [PDF](https://arxiv.org/pdf/2612.07062v1)

**作者:** Xuhong Cai `[一作]` (Chinese University of Hong Kong), Xingyan Shi `[通讯]` (Chinese University of Hong Kong)

**关键词:** `Networking and Internet Architecture` `Ordinary Differential Equation`

设计了一种基于纠删码的网络通信协议CNCP，允许节点接收率大于转发率（非守恒流），并采用跳跃式拥塞控制来提升动态网络下的资源利用与低延迟； ①放宽流量守恒原则，利用纠删码补偿有意丢包；②引入两层队列架构并采用LIFO用户队列以降低排队延迟；③在NUM框架下构建原始-对偶迭代并推导ODE动态模型，实现公平且快速收敛的非守恒拥塞控制；④设计窗口式文件调度，显著提升小文件吞吐和延迟； 纠删码（Reed–Solomon、RaptorQ等）、网络效用最大化（NUM）、原始-对偶迭代、ODE反馈动态系统、两层FIFO+LIFO队列、窗口式调度策略； 仿真采用真实的Abilene骨干网络拓扑和三层fat‑tree数据中心网络；文件大小从100 KB到512 MB；背景流量采用Poisson+Gaussian模型； 在多路径/单路径、不同文件大小和动态网络条件下与MPTCP、FMTCP、DCQCN、BFC等基准协议进行比较；CNCP平均文件完成时间降低30–50%，95%尾数降低超过50%，吞吐率接近理论上限； 假设链路可靠且带宽已知；队列策略（FIFO/LIFO）与现有交换机硬件可能不完全兼容；窗口调度未利用目的地反馈；实验仅在仿真环境中验证，缺乏真实网络部署；对高丢包或极大抖动环境的鲁棒性未充分评估。

---

## 608. Phantom Robustness: Gradient Evaluations Give False Assurance for Motion-Vector Detectors of AI-Generated Video

**arXiv ID:** 2612.06432 | [PDF](https://arxiv.org/pdf/2612.06432v1)

**作者:** Mert Onur Cakiroglu `[一作]`, Hasan Kurban `[通讯]`

**关键词:** `Cryptography and Security` `Adversarial Attack` `Video` `Benchmark`

对利用视频编解码器运动矢量的深度伪造检测器进行鲁棒性评估，发现常用的梯度攻击评估给出错误的安全感，称之为“幻影鲁棒性”，并演示了搜索攻击和流式上传可大幅降低检测器的实际鲁棒性。 ①阐明代理（proxy）的梯度方向决定梯度攻击是否有效；②提出“机会测试”（odds test）在攻击前量化代理方向，从而判断梯度评估的可信度；③系统性比较梯度攻击、搜索攻击及查询攻击，展示幻影鲁棒性的存在与影响。 梯度攻击（PGD、APGD、BPDA）、基于代理的近似、查询攻击（Square、SimBA、NES、HopSkipJump、RayS）、机会测试统计量、基准数据集上的多轮实验。 使用两个公开视频生成器与真实视频的对比数据集：GVB（Giant Video Benchmark）和 AIGVD（Artificial Intelligence Generated Video Dataset）。 将梯度评估得到的鲁棒准确率与所有攻击（梯度+搜索+查询）得到的鲁棒准确率对比，发现梯度评估往往高估 30%–80% 的鲁棒性。利用机会测试后，梯度评估在所有 18 个检测器-数据集组合中仅 17 次可信，其余被判定为幻影，搜索攻击则能成功规避 2%–35% 的已标记视频。 局限性：评估主要针对已公开的运动矢量检测器，代理设计与方向测量可能不适用于所有编码器或更复杂的检测网络；实验以 8 位视频为主，未验证对更高位深或实时编码的适用性；机会测试依赖于对代理方向的估计，若代理本身不可训练或不可解释，测试结果可能不稳定。

---

## 609. EmojiCorpusAnalyzer (ECA): An Index and Retrieval Workbench for Emoji in Chinese Social-Media Corpora

**arXiv ID:** 2612.07075 | [PDF](https://arxiv.org/pdf/2612.07075v1)

**作者:** Chuyue Zheng `[一作]` (Zhejiang University of Technology), Bingkun Yu `[通讯]` (Zhejiang University of Technology)

**关键词:** `Information Retrieval` `Retrieval` `Text`

本文开发了 EmojiCorpusAnalyzer (ECA)，一个本地工作站，用于在中文社交媒体语料库中索引和检索 Unicode 及平台原生表情符号。 创新点在于将表情符号的确切表面字符串、类别和码点跨度与文本索引相结合，并提供精确检索、KWIC 同义词、频率、位置和协同词窗口分析。 技术包括使用 stand‑off 索引、JSONL/CSV 归一化输入、平台配置文件、Unicode 表情识别、jieba 分词、词窗协同分析以及脚本验证。 使用了两个对齐的演示语料库：5,000 条微博（Weibo）和 5,000 条 RedNote 笔记，包含总计 26,265 个正式表情符号出现。 通过脚本验证，ECA 在两个语料库上实现了频率统计与 KWIC 检索匹配文本计数一致，并验证协同词窗口与索引跨度保持一致，性能未给出具体时间但验证脚本可重现。 局限性包括仅针对已配对的语料库、未评估表情识别准确率、检索相关性及运行时性能，且对多轮对话与语义功能的分析尚未实现。

---

## 610. Large DRT Model: Brute-Force Deconvolution of Impedance Spectra

**arXiv ID:** 2612.07162 | [PDF](https://arxiv.org/pdf/2612.07162v1)

**作者:** Pavle Boškoski `[一作]` (Jožef Stefan Institute), Vanja Subotić `[通讯]` (Graz University of Technology)

**关键词:** `Machine Learning` `Representation Learning` `Transformer` `Supervised Fine-Tuning` `Time Series` `Physics Related`

提出一种基于Transformer的物理信息化编码-解码网络，能够从任意长度、任意频率网格的EIS谱中无参数、零样本地推断分布松弛时间（DRT）并重构电阻抗。 创新点包括：① 使用频率查询读取（τ‑query readout）让模型在任何频率网格下输出固定维度的DRT；② 通过尺度无关的Rₛ/ R_pol归一化实现一次训练后跨技术、跨实验的零样本推断；③ 结合多项形状损失和物理一致性损失，确保预测的DRT与电阻抗严格一致；④ 输出固定维度潜在向量，可实时监测系统随时间的变化。 技术手段包括：Transformer自注意力网络、频率编码的傅里叶位置编码、softplus激活与可学习温度系数、梯度匹配与峰值匹配的形状损失、物理一致性（电阻抗重构）损失、BFloat16训练、AdamW优化、EMA权重平均等。 训练使用约1.7亿条合成EIS谱（来自五类电路元件的闭式DRT目标），验证使用五个真实实验数据集：SFC堆、SFC电解、PEM湿度、PEM燃料电池、18650 电池组。 与针对每个实验集单独拟合的CNN基准比较，零样本Transformer在五个实验集上的范围归一化RMSE从0.16%到0.56%，均低于CNN的0.29%–1.06%；在合成测试集上多元电路时的DRT误差低于最优Tikhonov正则化法。 局限性在于：模型不直接给出电路参数，只能通过DRT峰值间接推断；对噪声强或峰值高度接近时分辨率受限；对极低频/高频外推或极端温度/极端电化学系统的鲁棒性仍待进一步验证。

---

## 611. From Expert Paths to Task Failure: Visual Backdoors in MoE Robot Policies

**arXiv ID:** 2612.07000 | [PDF](https://arxiv.org/pdf/2612.07000v1)

**作者:** Linghan Chen `[一作]` (University of Adelaide), Jingwen Ye `[通讯]` (Monash University)

**关键词:** `Robotics` `Robotic Intelligence` `Mixture of Experts` `Vision Language Model` `Vision-Language-Action Model` `Multimodality`

在 Mixture-of-Experts 视觉-语言-动作（VLA）策略中植入可视化后门，保持清洁输入下高成功率，同时在触发下导致闭环任务失败。 首次结合专家路由与动作生成协同实现视觉后门，并通过门分布匹配与完整策略蒸馏两层保护保持清洁行为。 路由感知后门设计、专家招募、流动匹配动作监督、门分布匹配、父策略蒸馏等技术。 使用 LIBERO 四个套件（LIBERO-10、LIBERO-Spatial、LIBERO-Goal、LIBERO-Object）共 40 项操纵任务。 与普通后门和 FlowHijack 进行对比，RouteTrap 在保持 92–99% 清洁成功率的同时将触发成功率降至 0%，在清洁/触发权衡上显著优于基线。 实验仅在白盒、固定触发、同一视觉模式下进行，未验证对其他 MoE 结构、受限访问、间歇触发或不同视角的泛化。

---

## 612. Vector Joins in a GPU SQL Engine

**arXiv ID:** 2612.06699 | [PDF](https://arxiv.org/pdf/2612.06699v1)

**作者:** Dinh Huu Duc Nguyen `[一作]` (University of Wisconsin-Madison), Xiangyao Yu `[通讯]` (University of Wisconsin-Madison)

**关键词:** `Databases` `Retrieval` `Computational Efficiency` `Text` `Image` `Multimodality`

本文提出了在 GPU 上实现的向量 join 操作，支持 per‑row top‑k、global top‑k 和阈值三种模式，并将其集成到开源 GPU 原生 SQL 引擎 Sirius 中。 创新点包括：
- 将向量 join 视为一阶 OLAP 运算，并给出 SQL 接口；
- 设计了 in‑GPU 向量 join kernel，结合 GPU GEMM 的并行性；
- 在 kernel 内实现融合阈值过滤和量化（FP16/INT8）加速，并使用量化误差扩展阈值保证精确；
- 在 exact join 中实现动态阈值收紧；
- 在 approximate join 中采用 k‑means 聚类的分区 join，并引入参数 α 控制召回与性能权衡；
- 在 Sirius 中将上述组件与缓冲/内存管理、查询计划优化无缝对接。 技术手段包括：
- GPU Tensor Core 加速的 GEMM 计算；
- NVIDIA cuVS 库的 brute‑force 与 ANN 支持；
- FP16/INT8 向量量化与随机旋转；
- 量化误差与舍入误差扩展阈值；
- 动态阈值收紧策略（指数间隔更新）；
- k‑means 聚类分区与多重聚类访问；
- 结合 cuDF 的 GPU top‑k 与聚合；
- Sirius 的 buffer manager 与 query planner。 使用的数据集有：
- 3‑large‑1024 / 3‑large‑3072（900k 行，1K/3K 维度）
- MS MARCO‑1M / 10M（1M/10M 行，1K 维度）
- OpenAI C4（5M 行，1.5K 维度）
- Vec‑H reviews（2.4M 行，1K 维度）和 Vec‑H images（197k 行，1.15K 维度）
- 以上均为现代文本/图像嵌入向量。 比较方法：
- 对比 Faiss CPU（MKL）、DuckDB CPU、NVIDIA cuVS 原始实现、IVF‑SQ GPU index、DuckDB HNSW CPU index；
- 在单独的 exact/approximate join、join kernel 以及完整 SQL 查询三个层面评估；
- 采用多种 probe/ build 大小、k 值、召回率等参数调优；
- 通过 GPU 内存限制实验验证可扩展性。
- 性能结果：
  - exact join 在 GPU 上比 Faiss‑CPU 快 10–91×，比 DuckDB‑CPU 快 400–7,400×；
  - approximate join 的分区 join 在无先验索引时比 IVF‑SQ 快 3–18×，比 DuckDB HNSW 速 102–178×；
  - 在复杂 SQL 查询中，Sirius 比 DuckDB 快 48–2,600×，比 MaxVec 快 4.2–87×。 局限性：
- approximate join 的召回率受 k‑means 分区与 n_p 选择影响，需要人工或成本模型调参；
- GPU 内存受限时分区 join 仍可行，但原始 join 受限于显存大小；
- 目前仅支持 FP16/INT8 量化，未加入更高阶的 product‑quantization 或降维优化；
- 对极大规模 probe 仍需分批处理，内存管理开销可能增加；
- 需要在查询内部完成 k‑means 训练，若数据量极大可能成为瓶颈。

---

## 613. Computationally Efficient Nonlinear Encrypted Dynamic Control with Fully Homomorphic Encryption

**arXiv ID:** 2612.06742 | [PDF](https://arxiv.org/pdf/2612.06742v1)

**作者:** Saebyul Jung `[一作]` (Seoul National University), Jung Hee Cheon `[通讯]` (Seoul National University, CryptoLab Inc.)

**关键词:** `Cryptography and Security` `Computational Efficiency` `Safty and Privacy` `Ordinary Differential Equation` `Time Series` `Sequential`

提出一种HE友好的非线性动态控制器评估架构，利用分离状态与输入基底的双线性表示递归更新提升状态，并在同态加密环境下实现高效电路。 创新点包括：1）通过双线性分离重构提升状态的递归更新，避免每次重构；2）将关键切换复杂度从Θ(n log n)降至O(√n)；3）引入交替状态布局、控制输出融合与线性层融合到引导化合并，进一步降低运算和层消耗。 使用技术：CKKS同态加密、PCMV（Plaintext–Ciphertext Matrix–Vector Multiplication）、BSGS（Baby-step Giant-step）优化、Smolyak稀疏多项式逼近、定期重提升（re-lifting）、引导化（bootstrapping）融合。 数据集：逆摆系统（Inverted Pendulum Problem）和四罐水箱系统（Quadruple Tank System）。 与传统张量积实现对比：在NVIDIA RTX 4090 GPU上，最大迭代时延得到3.02×（IPP）和19.6×（QTS）的加速，并且评估时间完全落在采样周期内。 局限性：需要较大密钥和加密参数；重提升周期需预先设置；对更高维度或更强非线性的控制器适用性尚待验证；引导化仍占用一定计算资源。

---

## 614. TRACE: Tracking Intra- and Inter-Chunk Evolution via Action-to-Action Attention for VLA Failure Detection

**arXiv ID:** 2612.06941 | [PDF](https://arxiv.org/pdf/2612.06941v1)

**作者:** Mingxiang Shen `[一作]`, Ningyi Xu `[通讯]`

**关键词:** `Robotics` `Robotic Intelligence` `Anomaly Detection` `Transformer` `Vision-Language-Action Model` `Flow-based Model` `Time Series` `Sequential` `Multimodality`

提出了一种轻量级的在线失败检测框架 TRACE，利用 Vision‑Language‑Action (VLA) 策略内部的行动‑行动注意力随时间的演化，实时监测机器人在闭环执行过程中的失败； 创新点在于：① 直接提取动作块内的注意力关系并用因果 Transformer 模型跨块演化，捕捉失败前的漂移、振荡、扩散等异常；② 仅利用单次前向传播的注意力图，无需外部视觉‑语言模型或多次动作采样；③ 引入进度估计头作为辅助监督，提升检测精度与误报率； 技术手段包括：flow‑matching VLA（π_0、π_0.5、RhinoVLA），CNN 前端对注意力图做空间编码，因果 Transformer 对时间序列建模，进度回归与单调性约束，滑动平均与阈值触发机制； 实验数据集涵盖 LIBERO（10 任务、四个子集）以及真实机器人 AgiBot 上的 30 条 pick‑and‑place 轨迹；另外对 RhinoVLA 使用 Qwen3‑VL 视觉语言骨干； 与外部验证（Robometer）、轨迹不确定性监测（FIPER）以及内部表示检测（SAFE、TDQC、Hide‑and‑Seek、Mahalanobis、Cosine k‑NN）等方法在 AUC、bACC、TWA 三大指标上进行对比，TRACE 在所有指标上均优于基线，AUC 最高可提升 3–7 个百分点，TWA 也表现出更早、更准确的报警； 局限性包括：仅实现失败报警而未提供恢复策略；对 VLA 结构的依赖，未验证在非 flow‑matching 或更大动作序列中的表现；层选择需手动或启发式判定；训练仅使用 roll‑out 级标签，可能导致对失败前期的误判。

---

## 615. Characterizing the Aesthetic Defaults of Generative Image Models

**arXiv ID:** 2612.07254 | [PDF](https://arxiv.org/pdf/2612.07254v1)

**作者:** Maty Bohacek `[一作]` (Stanford University), Maneesh Agrawala `[通讯]` (Stanford University)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Representation Learning` `Explainability and Interpretability` `Transformer` `Vision Language Model` `Auto Encoder` `Contrastive Learning` `Image` `Benchmark`

建立了LouvreSAE稀疏自编码器在CLIP空间中学习约800个可解释审美概念，并基于此开发LatentAesthetic评估方法，用来量化文本到图像模型的默认审美特征并进行跨模型、跨版本、跨家族比较。 首创将稀疏自编码器与审美概念词典相结合来解析生成模型的“默认外观”，并提供可复用的评估框架来跟踪版本演进和族群趋同。 采用CLIP ViT‑bigG/14编码器、BatchTopK稀疏自编码器、Gemini 2.5 Flash标签生成、统计检验（Mann‑Whitney、Welch、Benjamini‑Hochberg）以及层次聚类。 训练数据约5.15M张主要为艺术/风格的图像（WikiArt、LAION Art、StyleBreeder等），评估数据包括26个T2I模型产生的≈17K张图像以及四类真实参考分布（库存照、新闻摄影、网络图像、艺术品）。 通过对概念激活向量的平均与参考分布对齐、统计显著性检验和聚类，发现每个模型都有稳定且独特的默认审美；模型家族在版本间趋同，摄影风格占主导，参数规模变体对审美影响小，采样器改动可显著改变。 受限于CLIP编码器的覆盖范围、抽象提示的风格共存、概念标签重复以及仅使用单一种语言和参考集，且方法仅适用于单向嵌入输出，难以直接推广至文本或多模态生成。

---

## 616. Post-hoc FX Registration and Rendered Verification for Audio Effect Transfer

**arXiv ID:** 2612.07092 | [PDF](https://arxiv.org/pdf/2612.07092v1)

**作者:** Xinlu Liu `[一作]` (Tencent Music Entertainment), Zhenhai Yan `[通讯]` (Tencent Music Entertainment)

**关键词:** `Sound` `Auto Encoder` `Contrastive Learning` `Audio`

本文提出一种后置FX注册方法，利用冻结的效果编码器和处理器库，学习轻量级头部将效果表示映射为可执行的效果链候选，并通过渲染验证实现参考音频效果迁移。 创新点包括：1) 通过后置FX注册消除查询时的参数优化，直接生成候选链；2) 引入CounterFX-200相邻窗口基准，实现精确目标评估；3) 分离候选生成与排名，揭示候选覆盖与验证质量的关系。 技术上采用冻结的RelFx（或Fx-Encoder++/AFx-Rep）相对编码器，轻量级MLP注册头，随机采样与扰动生成候选，基于L2余弦相似度的验证，并与CMA-ES进行对比。 使用的数据集包括约12,000个音频文件（MoisesDB、内部数据集、FMA-small），评估基准为FMA-small 200的CounterFX-200，包含8个注册处理器。 在已知与隐藏拓扑下，Head@16在512候选的随机搜索下达到相同或更低的L_d，运行时仅需约1秒，比512预算的随机或CMA-ES快21-24倍；相对评估者中RelFx的验证准确性最佳，听感实验与L_d正相关，平均听感分数比随机/ CMA-ES高约0.2-0.3。 局限性在于系统受限于固定注册的处理器库，无法处理外部VST或自然跨录音参考，验证器性能决定最终效果，候选覆盖不足可能导致排名误差。

---

## 617. Verbalizable Representations Emerge Before Workspace Functions in Language Models

**arXiv ID:** 2612.06539 | [PDF](https://arxiv.org/pdf/2612.06539v1)

**作者:** Arjun Dabir `[一作]` (University of California, Irvine), Mohammed Mahfoud `[通讯]` (Independent)

**关键词:** `Machine Learning` `Representation Learning` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

探究 Jacobian Lens 所构建的 J‑Space 在 Pythia 语言模型预训练过程中各属性（可读性、因果性、工作空间功能）出现与发展的时序与规模关系。 系统性把 J‑Space 与 Logit‑Lens 对照，量化可读性、因果干预和功能性随训练步数与模型规模的演化轨迹，并揭示三者并非同步出现；早期可读性显著、因果影响随后增强、功能性几乎不出现。 Jacobian Lens 拟合、pass@25 可读性评测、层级消融 (J‑Lens 与 Logit‑Lens) 以及基于干预的工作空间功能实验（保持、可写、可报告、灵活重用）。 使用 WikiText‑103 生成 128‑token 序列做 Jacobian 计算；多任务评测包括多跳推理、错字检测、多语言、诗歌、关联等英文任务。 通过与 Logit‑Lens 对照的消融实验和 KL 变化、pass@25 比较，评估 J‑Space 对模型输出的影响。结果显示：J‑Space 可读性在 256‑2000 步即可出现，后续因果影响在后期显著提升，但在功能性实验中多大模型多大步骤均未显著超越基线。 仅在 Pythia 家族内验证，模型规模与数据量高度相关；未测试更大模型；评测任务有限且未覆盖非英文；工作空间带子采用固定深度比例，未针对每个模型单独拟合；消融方式与原始研究不一致；缺乏无标签对照和更广泛的功能性验证。

---

## 618. Rethinking Agent Skill Orchestration: Do we Need to Compile Skills Before Each Execution?

**arXiv ID:** 2612.07398 | [PDF](https://arxiv.org/pdf/2612.07398v1)

**作者:** Jiayang Yu `[一作]` (Peking University), Lei Zou `[通讯]` (Peking University)

**关键词:** `Computation and Language` `Robotic Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Retrieval-Augmented Generation` `Text` `Benchmark`

提出 SkillRSI，通过一次性编译每个任务类型的技能增强轨迹，生成一份可重用的“prefab”，在测试时仅需选择并填充槽位即可执行任务，省去每个任务的技能检索与编排。 核心创新在于把技能编排迁移到训练阶段，利用同一任务类型内部轨迹的一致性，生成单一的任务级程序并附加验证规则；并将所有 prefab 存放在扁平表中，显著减少测试时的 LLM 调用与延迟。 使用大型语言模型（DeepSeek‑V3.2、Qwen3‑235B、Qwen3‑8B）完成轨迹收集、程序生成、规则推断与槽位绑定；基于 LCS 评价轨迹一致性；利用 TF‑IDF 进行任务类型路由；构建扁平表实现一次性检索。 在 ALFWorld、ScienceWorld、WebShop 和 MedCalc‑Bench 四个 benchmark 上进行实验，覆盖家庭操作、科学实验、网络购物和临床计算四种场景。 与 ReAct、Reflexion、ExpeL、ReAct+Skills、SkillNet、GraSP 以及 Trajectory‑Reuse 方法（SkillWeaver、APC、AWM）对比；SkillRSI 在 18 种设置中赢得 17 种最佳得分，平均提升 8.9‑18.2 分；在大多数场景下还减少了 9% 的交互步骤；且编译自强模型的 prefab 可直接迁移到弱模型，表现仍优于自身生成的 prefab。 依赖于任务类型的重复性；若同一类型混合多种不兼容的执行序列或存在长时序分支，单一 prefab 可能无法覆盖，此时传统的 per‑task 编排仍可能更优；需进一步探究从训练轨迹判断何时需要 per‑task 编排。

---

## 619. Language-driven quantification of tumor-infiltrating lymphocytes in breast cancer whole-slide images

**arXiv ID:** 2612.07604 | [PDF](https://arxiv.org/pdf/2612.07604v1)

**作者:** Michelle Stegeman `[一作]` (Radboud University Medical Center), Francesco Ciompi `[通讯]` (Radboud University Medical Center)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Vision Language Model` `Prompt Engineering` `Image` `Text` `Biomedical Data`

利用预训练视觉-语言模型，将数字病理图像与文本相似度转换为连续的肿瘤浸润淋巴细胞（TIL）生物标志物评分 不需要微调模型或训练下游预测器，借助小规模标注集选择自然语言提示词和相似度阈值实现TIL量化 视觉-语言模型（如CLIP）、自然语言提示词、相似度阈值计算 1140张全切片图像，包括82张由病理学家评分的样本用于框架配置，1058张外部队列用于验证，涵盖三阴性和HER2阳性乳腺癌 与三种已报告的监督TIL计数方法相比，提示词衍生的TIL评分与病理学家视觉评分相关性ρ=0.70-0.75，且与新辅助治疗后病理完全反应和整体生存呈现亚型相关性 仅针对特定病理亚型，依赖高质量图像，提示词选择仍需人工干预，缺乏对其他生物标志物的验证

---

## 620. TIDE: Time-Decoupled Iterative On-Policy Distillation for Aesthetics and Realism in Text-to-Image Generation

**arXiv ID:** 2612.06998 | [PDF](https://arxiv.org/pdf/2612.06998v1)

**作者:** Yushuai Song `[一作]` (Chinese Academy of Sciences), Dong-ming Yan `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Diffusion model` `Vision Language Model` `Reinforcement Learning` `Image` `Text` `Multimodality`

在流匹配文本生成模型中联合提升图像的美学和真实性； 通过在不同时间窗训练属性专属教师，使用时间调度的 on‑policy 蒸馏，并在多轮迭代中用已蒸馏学生初始化下一轮教师，实现对两属性的精细分阶段优化； 采用 Flow‑GRPO‑Fast 与 GRPO‑Guard 的强化学习、on‑policy 蒸馏（OPD）、时间窗划分和教师权重调度等技术； 在 FLUX.1‑dev、FLUX.2‑klein 等基础模型上，使用 DiffusionDB、COCO、RealBench 等公开文本与图像数据集进行训练与评测； 与 FLUX.1‑dev、FLUX.1‑Kontext、FLUX.1‑Krea、SRPO、MapReduce LoRA、Equal‑weight OPD、Joint RL 等基线相比，TIDE 在美学指标（PickScore、HPSv3）和真实性指标（OmniAID、OmniAID‑DINO、FakeVLM、Forensic‑Chat）均取得更高分数，证明其在两属性上实现更好的平衡； 仍受训练成本、奖励游戏化（reward hacking）风险限制，且仅针对美学和真实性两属性，若扩展到更多属性需进一步研究时间窗和教师调度策略。

---

## 621. Variance Path Diffusion: Per-Region Noise Schedules for Inpainting and Motion In-Betweening

**arXiv ID:** 2612.06453 | [PDF](https://arxiv.org/pdf/2612.06453v1)

**作者:** Seong Jong Yoo `[一作]` (University of Maryland), Cornelia Fermüller `[通讯]` (University of Maryland)

**关键词:** `Machine Learning` `Generation` `Image Translation` `Diffusion model` `Stochastic Differential Equation` `Image` `Video`

论文提出 Variance Path Diffusion (VPD)，将扩散过程的方差视为随机变量，并通过 Gamma 过程和时间可变速率构造实现可调噪声分配的统一框架，能够同时完成无条件生成、局部编辑、图像填空与动作插值等多种条件任务。 创新点在于：①将方差建模为 Gamma 过程并引入 Beta 剪切的时间可变速率，使方差路径随机化且不牺牲闭式推导；②通过单个比例参数 γ 在空间与时间轴上统一分配噪声，实现单模型跨任务的连续控制；③在保持所有推导闭式的同时解决共享速率导致的低噪声不稳定性。 技术手段包括 Gamma 过程、Beta 乘法构造、时间可变速率（TVR）、闭式 ELBO 与逆转推导、分配比例规范化、LoRA 与自适应噪声嵌入微调、EMA、基于梯度的训练以及对扩散前向/逆转的精细实现。 实验使用了 FFHQ、LSUN Bedroom、ImageNet（256×256）进行图像填空与生成任务，HumanML3D 用于动作插值（motion in‑betweening）任务。 与 RAD、DDR、RePAINT、MCG、DDNM 等主流填空/编辑方法以及 CondMDI、ACMDM 等动作插值基线在 FID、LPIPS、关键帧误差等指标上对比，VPD 在大多数设置中取得最低或并列最佳的 FID/LPIPS，且在 HumanML3D 上的关键帧误差最小，性能领先同类方法 2‑4 倍。 局限性包括：噪声分配比例需人工指定，未通过学习获得；空间轴的分配仍依赖外部条件；随机路径的方差受限但未完全消除，近似保持的效果不及精确替换方法；在极端遮罩或高分辨率场景下的鲁棒性尚待进一步验证。

---

## 622. A 4.575 Approximation for Euclidean Minimum-Weight Triangulation

**arXiv ID:** 2612.07305 | [PDF](https://arxiv.org/pdf/2612.07305v1)

**作者:** Sina Azizeddin `[一作]` (Sharif University of Technology), Soheil Mohammadkhani `[通讯]` (Sharif University of Technology)

**关键词:** `Computational Geometry` `Optimization` `Graph`

提出了一种确定性多项式时间算法，给定平面点集能在4.575近似因子下构造最小权重三角剖分（Euclidean Minimum‑Weight Triangulation, MWT）。 创新点在于：① 用欧氏圆盘图取代传统网格几何，充分利用单条边的长度信息；② 在多尺度增量框架中改进了口袋（pocket）选取与三角剖分策略，降低插入边的平均成本；③ 通过对阶段进行多次平移并取最优，实现完全确定性的近似因子。 主要技术手段包括：多尺度增量构造（multiscale augmentation）、圆盘图（disk‑graph）边界划分、链（chain）与两链（two‑chain）结构的正确性判定、平均插入成本分析、以及基于分数变换的完全确定化（derandomization）方法。 本研究没有使用实验数据集，而是完全在理论框架下给出算法、证明和复杂度分析。 与之前最好的期望14/确定性21近似算法相比，该算法在相同多项式时间内将近似因子压缩到4.575；通过对所有可能的平移取最优，保证了最优近似因子，并在理论上给出了O(n⁸)的运算复杂度。 局限性：① 算法的时间复杂度高达O(n⁸)，在实际应用中效率有限；② 仍未突破为PTAS（多项式时间近似方案）的门槛；③ 对于决策问题的NP可判定性仍是开放问题。

---

## 623. Beyond Generative Modeling: Harnessing Visual Latent Dynamics for Action Learning

**arXiv ID:** 2612.07087 | [PDF](https://arxiv.org/pdf/2612.07087v1)

**作者:** Jiangyong Huang `[一作]` (Robbyant), Nan Xue `[通讯]` (Robbyant)

**关键词:** `Computer Vision and Pattern Recognition` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Auto Encoder` `Contrastive Learning` `Image` `Video` `Sequential`

提出并实现了一种基于 feedforward 视觉潜在动力学（VLD）的机器人动作学习框架，直接预测视觉潜在空间中随物理时间变化的特征差异，并将其与动作流匹配结合以训练端到端控制策略。 创新点在于：① 用视觉潜在差异（VLD）代替传统的迭代去噪或未来帧生成，显著降低计算开销；② 通过冻结视觉教师提供当前特征与差异目标，实现高效的监督；③ 在同一 DiT 模型中融合视觉与动作流注意力，提升动态–动作协同；④ 证明非生成式视觉教师（如 LingBot‑Vision、V‑JEPA）同样能驱动强大策略。 核心技术包括：冻结视觉教师（VAE 或自监督 ViT）提取 8×8 视觉特征；DiT‑B/L 变体实现视觉流与动作流的交叉注意力；基于流匹配的动作训练（Action Flow Matching）；Smooth‑L1 与余弦方向一致性相结合的 VLD 监督；清洁上下文预填充（clean‑context prefill）提升推理效率。 主要使用的公开机器人基准数据集为：RoboCasa‑GR1（人形机器人上半身抓取与放置任务）、Simpler‑Env（Google 与 WidowX 机器人仿真数据）、LIBERO 与 LIBERO‑Plus（空间/目标/长期任务与鲁棒性扰动评测），并在训练时利用相应的演示数据（100/1000 示例）。 与 Fast‑WAM、ImageWAM、NowWAM、VLA‑JEPA 等生成式 WAM 进行对比，实验结果显示：RoboCasa‑GR1 上 100 示例时 72.3% 成功率、1000 示例时 82.2%；LIBERO 98.4%/85.7%（PLUS）；Simpler‑Env Google 机器人 95.3%/WidowX 机器人 91.7%；在计算成本上（参数、内存、延迟）优于大多数生成式方法，且在推理时仅需一次前向传播。 局限性包括：① 对视觉教师的质量高度依赖，教师性能不佳会直接影响 VLD 监督效果；② 目前仅在短期物理时间窗口内建模，难以捕捉长期或非线性环境变化；③ 缺乏大规模视频预训练探索，未能充分评估 VLD 在更广泛任务与视角差异下的泛化能力；④ 对多模态指令的鲁棒性尚未系统评估。

---

## 624. TrajPhysBench: Simulation-Grounded, Trajectory-Level Evaluation of Physical Realism in Video Generation

**arXiv ID:** 2612.06538 | [PDF](https://arxiv.org/pdf/2612.06538v1)

**作者:** Zerui Wang `[一作]` `[通讯]`, Zerui Wang

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Anomaly Detection` `Diffusion model` `Video` `Benchmark` `Physics Related`

本文提出一种基于物理模拟器的定量评估视频生成模型物理真实性的方法，利用场景的可接受轨迹集合和冻结时间率的配准，恢复视频中的运动轨迹并计算几何、定律、运动学和事件时间四个子分数，用于检测和定位物理违规。 创新点在于：① 将文本提示转换为由模拟器生成的可接受轨迹集合，从而提供可量化的物理参考；② 采用冻结时间率的配准避免常见的误差吸收（如错误重力常数被时间率补偿）；③ 在单个评估中同时报告四个物理维度的误差、违规时间和类型；④ 在无人工或语言模型干预的情况下完成完整的违规检测与诊断。 使用的技术包括：物理模拟器（MuJoCo 等）生成场景轨迹；CoTracker3 进行稠密点跟踪；RANSAC 估计相机单反射；相似性变换+时间偏移配准；基于欧氏距离和余弦相似度的四个子分数计算；阈值化检测与违规类型归因。 数据集为自研的模拟场景集合，包含12个物理家族（自由落体、斜面、旋转、摆、弹簧-质量、碰撞、堆叠、浮力）和7种动力学子类，每类7个模板，共21个场景；每个场景生成3种提示表述并渲染为视频；还包括4类反事实违规场景；共计约1400条视频（含控制实验）用于验证。 方法在模拟轨迹上验证时，误差极低，违规检测完美；在从渲染视频恢复轨迹后，FPR≈0.33、TPR≈0.75、AUC≈0.75；在不同注册方式下，AUC在0.74-0.78之间；对违规类型的归因准确率仅约35%（随机基准25%），显示归因仍是挑战。 局限性包括：① 依赖稠密点跟踪，跟踪误差导致高误报，尤其是碰撞中第二体被丢失；② 只评估单/双刚体轨迹，无法覆盖非刚体或无轨迹现象；③ 缺少真实视频验证，模拟器结果与真实世界可能存在偏差；④ 对尺度缺失的场景（无图片条件）检测灵敏度低；⑤ 对违规类型的诊断精度低，需进一步改进。

---

## 625. One Parametric CAD for a Whole Part Family: Training-Free Joint 6D Pose and Continuous Dimension Estimation from RGB-D for Industrial Sorting and Depalletizing

**arXiv ID:** 2612.07733 | [PDF](https://arxiv.org/pdf/2612.07733v1)

**作者:** Jinpeng Han `[一作]` (Tsinghua University), Xueqian Wang `[通讯]` (Tsinghua University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Robotic Intelligence` `Optimization` `Image` `Point Cloud` `Mesh` `Multimodality`

我们提出了一种训练‑free 的参数化 CAD 拟合方法，能够在单张 RGB‑D 图像及实例分割掩膜上一次性联合估计 6D 位置姿态与连续尺寸，并自动识别零件规格。 创新点在于仅使用一份可伸缩或可缩放的 CAD 模型，通过鲁棒残差（深度‑SDF、轮廓、RGB 边缘）和 Levenberg–Marquardt 优化实现定位与尺寸同时求解，并引入无基准完整性检查以过滤因遮挡导致的尺寸下界估计。 主要技术包括基于 Geman–McClure 核的多项残差（Depth‑SDF、Silhouette、RGB‑Edge）融合，利用 SAM 进行文本提示实例分割，以及前向自动微分计算参数梯度的 LM 优化。 实验数据集包括四个公开数据集：bolt_sim（10 种螺栓长度的仿真堆叠）、bolt_real（真实螺栓堆叠）、box_sim（连续尺寸的盒子仿真堆叠）以及 box_real（真实物流纸箱堆叠）。 与 FoundationPose、SAM‑6D 以及逐 CAD 拟合等基线相比，方法在保持或提升定位、尺寸与规格识别准确率（Bolt 98%+、Box 96%+）的同时，N 规格下运行时间保持常数，最终在闭环机器人排序和去托盘任务中实现 89% 的一次性排序成功率和 99% 的纸箱拾取成功率。 主要局限包括：遮挡导致的尺寸低估导致完整性检查拒绝部分对象；分割误合并（如两个相似纸箱被合并成一个掩膜）导致拟合失效；实现速度尚未针对生产周期优化；方法仅适用于拓扑不变、可参数化的零件族。

---

## 626. Vision-Language Identity Reranking for Text-to-Image Person Retrieval

**arXiv ID:** 2612.07762 | [PDF](https://arxiv.org/pdf/2612.07762v1)

**作者:** Jiayi Ni `[一作]` (Nvidia), Roopa Prabhu `[通讯]` (Nvidia)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Vision Language Model` `Contrastive Learning` `Image` `Text` `Multimodality`

提出了一种名为 Vision‑Language Identity Reranking（VLIR）的技术，用于文本到图像的人物检索，能够在单一 VLM 中同时学习跨模态匹配分数和查询无关的身份嵌入，并通过身份条件池化将最佳视图的匹配证据传播给同一人物的其它视图。 创新点包括：① 在同一 VLM 内联合学习匹配分数与身份嵌入，充分利用视觉特征；② 设计身份条件池化机制，既保持 Rank‑1，亦提升 mAP；③ 提出高效变体，只对 top‑m 候选进行 VLM 评分，显著降低 GPU 开销。 使用技术主要有：Cosmos3‑Nano Qwen3‑VL 作为基础 VLM；LoRA 微调（视觉与语言层）提升对属性细节的敏感性；身份头采用线性投影与监督对比损失；匹配分数采用基于 log‑odds 的二分类与 InfoNCE 列表损失；身份条件池化结合软身份权重和融合的检索分数；融合权重 α 与 g 超参数用于调节检索与身份信息的平衡。 实验数据集包括 CUHK‑PEDES、ICFG‑PEDES 以及 RSTPReid（其中 ICFG‑PEDES 与 RSTPReid 的图像来源于 MSMT17），并在官方训练/验证/测试拆分上进行评估。 与基线 VLM 重新排序器、发布版 RDE、k‑reciprocal 重排序和 GCR 等方法对比，VLIR 在 R@1、R@5、R@10、mAP 以及 mINP 上均实现领先，mAP 提升约 3–6 分；高效变体在保持 1–2 分 mAP 的同时，GPU 时延下降 9.5 倍；在跨数据集和不同 VLM 上均保持强泛化性。 局限性：仅对检索器产生的 top‑K 短列表进行重排序，无法提升检索器本身的召回；身份头在训练时依赖检索器特征，若检索器召回率低，则整体性能受限；目前未将身份关联直接嵌入第一阶段检索，仍是后续研究方向。

---

## 627. SAAM: Spintronic Adaptive Approximate Memory

**arXiv ID:** 2612.07747 | [PDF](https://arxiv.org/pdf/2612.07747v1)

**作者:** Abdolah Amirany `[一作]` (George Washington University), Tarek El-Ghazawi `[通讯]` (George Washington University)

**关键词:** `Emerging Technologies` `Computational Efficiency` `Convolutional Neural Network` `Image`

本文提出了一种基于磁隧道结（MTJ）随机切换特性的自适应近似存储器（SAAM），用于神经网络硬件实现；同时给出了位级精度控制、近似感知学习算法以及自适应写入电路的完整实现。 创新点在于：①利用MTJ在低于临界电流下的概率性切换实现可调节的近似误差；②实现了按位可控的存储精度；③通过输入值驱动的自适应写电路进一步降低功耗并拓展到图像处理等非神经网络应用；④提出了无硬件开销的近似感知训练方法。 核心技术包括：基于PCSA的自适应MTJ存储单元、40 nm CMOS工艺、Monte‑Carlo 过程变异仿真、8 位可变精度存储阵列设计以及近似感知学习算法。 实验使用了 MNIST 与 FMNIST 数据集，在 LeNet‑5 与多层感知器（MLP）两种网络结构上验证了SAAM的性能。 与低电压 SRAM、低刷新率 DRAM 以及先前的自适应磁存储器进行对比，采用的评价指标包括误差率（ER）、最大误差距离（MED）、归一化平均误差（NMED）、平均相对误差（MRED）以及有效位数（NoEB）。实验表明，SAAM 在保持 1%–7% 以内的准确率下降的前提下，功耗可降低 10%–50%，面积减少 25%，并在 3–4 位近似时即可匹配精确实现的精度。 主要局限包括：①对工艺变异和温度敏感，需在实际芯片中进一步验证；②自适应写电路虽提升了灵活性，但也带来轻微的硬件开销；③当近似位数增多时，准确率下降仍不可忽视；④该方案主要针对低功耗的 AI 边缘场景，对高精度大规模计算的适用性尚需评估。

---

## 628. Plasmod: An Agent-Native Database for Event-Derived Memory, State, and Evidence

**arXiv ID:** 2612.07772 | [PDF](https://arxiv.org/pdf/2612.07772v1)

**作者:** Zhenke Duan `[一作]` (CodeSoul-co), Hanwen Ning `[通讯]` (Zhongnan University of Economics and Law)

**关键词:** `Databases` `Retrieval` `Agentic AI` `Graph` `Tabular` `Text`

提出了 Plasmod，一种面向长期运行 AI 代理的原生数据库，利用事件驱动的模型管理代理执行上下文、记忆、状态和证据，支持可追溯、可治理的查询。 创新点在于：① 将事件溯源与版本化对象、关系图统一为一个权威的 canonical 状态；② 双平面架构，将检索投影与权威状态分离；③ 四条执行链（Ingest、Query&Evid、Memory Lifecycle、Collaboration）实现写入、检索、生命周期与协作的协调；④ 通过证据装配将检索结果与原始事件、版本、关系、治理信息整合，提供可解释、可审计的返回结果。 采用的技术包括：事件溯源与 WAL、对象版本化与关系图、向量检索索引（IVF-FLAT/PQ/SQ8、HNSW）、多层级存储（热/温/冷）、治理元数据（权限、可见性、生命周期）、可调可见性模式（Strict、Bounded Staleness、Eventual）以及基于事件日志的恢复与重放。 使用的评测数据集：NFCorpus 与 DEEP-10M 向量检索基准；以及从多种代理工作流抽取的异构对象（观察、工具结果、记忆、状态、工件、关系）作为写入与查询测试。 通过与 System-A~D、System-B 以及开源检索库的对比，分别在检索召回、批量吞吐、单条吞吐、写入吞吐、写入可见性、混合写入下的查询 QPS、可见性模式下的延迟等指标进行评估；实验表明 Plasmod 在批量 QPS 和写入吞吐方面优于基线，写入可见性延迟显著降低，混合写入场景下的查询响应速度快，检索召回与基线相当或略低。 局限性包括：目前实现为单机版本，缺乏分布式可扩展性验证；证据装配仅提供可追溯性和治理信息，无法保证返回信息的事实准确性；在高写入负载下可见性模式的延迟仍有提升空间；系统在极大规模数据下的治理与一致性机制尚待进一步研究。

---

## 629. Which Facts Deserve a Second Look? Certificate-Guided Evidence Reinspection for Neuro-Symbolic LLM Reasoning

**arXiv ID:** 2612.07766 | [PDF](https://arxiv.org/pdf/2612.07766v1)

**作者:** Nghia Quang Nguyen `[一作]` (Vietnam National University), Hung Cao `[通讯]` (University of New Brunswick)

**关键词:** `Artificial Intelligence` `Explainability and Interpretability` `Transformer` `Large Language Model` `Chain-of-Thought` `Text`

设计并实现了 AGER 框架，通过证书引导的证据复检提升神经符号 LLM 逻辑推理准确率。 首次将 AskCert 计算的子集最小证书和决策相关未知量与 LLM 结合，指导模型有针对性地重新检查事实，从而在保持规则不变的前提下纠正提取错误。 利用 ROBDD 编译规则、AskCert 证书生成、源文本引用匹配、LLM 多阶段（提取、验证、解析）推理以及决策相关未知量处理等技术。 在 LegalBench（听证、个人管辖、继承责任、Abercrombie）和 PrivaCI‑Bench 的 EU AI Act 450 合成案例上进行评估。 与 Direct、CoT、Self‑Refine、Self‑Consistency、LLM+PYTHEN 等基线在相同规则卡下对比，AGER 在十个任务‑模型组合中均取得最高准确率，平均提升 1.1–12.8% 并在大多数任务中获得最高宏观 F1。 消融实验仅覆盖两任务/两模型，未对随机抽样统计显著性进行检验；规则卡缺乏专家审阅；引用匹配不保证语义支持；复检过程可能重复提取错误。

---

## 630. Steering Flexible-Size Molecular Generation via RL on Trans-Dimensional Flows

**arXiv ID:** 2612.07744 | [PDF](https://arxiv.org/pdf/2612.07744v1)

**作者:** Adrien Goldszal `[一作]` (Ecole Polytechnique), Andreas Krause `[通讯]` (ETH Zürich)

**关键词:** `Machine Learning` `Drug Discovery` `Reinforcement Learning` `Graph Neural Network` `Flow-based Model` `Graph`

提出并评估了 Transdimensional Flow Policy Optimization (TFPO)，通过强化学习微调可变大小分子生成模型，以同时控制分子尺寸与结构。 创新点在于将可变维度生成过程表述为参数化动作空间的 MDP，并通过直接优化插入/删除决策实现尺寸外推与下游属性优化。 使用了基于 Policy Gradient 的强化学习（GRPO）与参数化动作空间框架，并在 Morph 生成器上实现。 采用的主要数据集包括 QM9、GEOM-Drugs 与 CrossDocked2020。 与 SemlaFlow、DePPA、MolPilot 等基线对比，TFPO 在尺寸外推、分子合法性、PoseBusters 质量、结合亲和力等指标上显著提升。 局限性在于依赖预训练生成器的能力，奖励稀疏且长轨迹导致计算开销大；在更复杂任务或更强模型上的扩展仍需进一步研究。

---

## 631. An EPTAS for Makespan Minimization on Uniform Machines

**arXiv ID:** 2612.07761 | [PDF](https://arxiv.org/pdf/2612.07761v1)

**作者:** Klaus Jansen `[一作]` `[通讯]` (University of Kiel), Klaus Jansen (University of Kiel)

**关键词:** `Data Structures and Algorithms` `Optimization`

本文提出了用于相同机和均匀相关机的最优完成时间（makespan）最小化问题的确定性高效多项式时间逼近方案（EPTAS），并给出了在误差参数 𝜖∈(0,½] 下运行时间为 2^O(1/𝜖 log(1/𝜖)) + O(n) 的算法。 创新点主要包括：
① 采用一种新的整数线性规划（ILP）模型，使用组合操作（合并两组作业、将组作业分配到机器或表示空机）而非传统的完整配置变量，列的 ℓ₁-范数恒为 3；
② 对相同机使用基于分离不平衡（discrepancy）理论的动态规划，得到极低的状态空间；
③ 对均匀相关机设计了新的递归动态规划，只在每个状态下强制满足大权重约束，其他约束允许被暂时违背，并提供一种图论重构算法修复这些违背，保证得到 (1+𝜖)-逼近。 技术手段包括：
- 上下取整网格（grid）与二进制分割，控制合并误差；
- 整数线性规划与 ℓ₁-范数列的结构化；
- 分离不平衡（Beck–Fiala）理论和递归动态规划；
- 通过匹配输入/输出槽构造树状图，利用树的层次属性进行重构；
- 细致的误差累积分析与约束违背量化。 本文是理论性工作，未使用实验数据集；所有结论通过严格的算法分析和证明得出。 与以往最优 EPTAS 进行比较：
- 对相同机，从 2^O(k log⁴k) + O(n log n)（Jansen–Klein–Verschae 2016/2020）和 2^O(k log²k)+O(n)（Jansen–Rohwedder 2023）等先前结果，本文改进到 2^O(k log k)+O(n)；
- 对均匀相关机，从 2^O(k log³k loglog k)+O(n)（Berndt et al. 2023）和 2^O(k log²k)+O(n)（Jansen–Schumacher–Solis‑Oba 2026）等，改进到 2^O(k log k)+O(n)。
- 这些改进主要体现在减少了对 1/𝜖 的对数幂，并在所有参数下保持相同的 1+𝜖 逼近比。 限制与挑战：
- 仍然具有指数级别的 2^O(1/𝜖 log(1/𝜖)) 运行时间，无法突破到多项式时间；
- 对极小的 𝜖（如 𝜖 ≪ 1）仍然有高常数因子，实际实现可能不够高效；
- 证明依赖于精确的 ℓ₁-范数列结构，若作业大小或机器速度分布极端，可能需要更细致的网格；
- 对均匀相关机的重构算法复杂度较高，需要对约束违背进行细致分析，难以直接迁移到更一般的调度/包装问题。

---

## 632. Crossover Diagnostics for Frozen and Fine-Tuned Transfer Recognition

**arXiv ID:** 2612.07756 | [PDF](https://arxiv.org/pdf/2612.07756v1)

**作者:** Rajdeep Naha `[一作]` (BITS Goa), Snehanshu Saha `[通讯]` (BITS Goa)

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Convolutional Neural Network` `Transformer` `Supervised Fine-Tuning` `Image` `Audio` `Text` `Benchmark`

本文通过将冻结特征与全微调的迁移学习视为局部偏差-方差交叉点，提出了一个诊断规则，用来判定在不同标签预算下哪种迁移策略更优。 创新点在于：① 利用局部风险展开式将冻结与微调的成本分别建模为表示偏差和更新方差；② 设计了一个基于对齐增益与配对不确定性比值的阈值无调参诊断分数（Γ）；③ 在六个视觉、音频与文本数据集上进行匹配基准评估，验证了该诊断规则。 主要技术包括：预训练自监督编码器（ResNet‑18、M11 CNN、Transformer）、线性探针与全微调、局部风险展开式、对齐增益A、梯度方差GV、特征漂移FD、配对置信区间h、诊断分数Γ。 使用的数据集为：ImageNet‑100、CIFAR‑100（视觉）；SpeechCommands、FSDKaggle2018（音频）；AG News、DBpedia（文本）。每个数据集在1%、10%、100%标签预算下进行实验。 比较方法为：在同一随机种子下测量冻结与微调的对齐增益与配对准确率差距，并用Γ阈值判定“冻结侧”“近交叉”或“微调侧”。实验显示：仅在ImageNet‑100 1%标签时冻结特征占优；大多数10%标签预算下微调占优；在100%预算时微调绝对占优。 局限性包括：① 仅考察冻结与全微调两端，未评估中间更新策略；② 诊断阈值虽无调参，但对不同任务或更大标签预算的泛化尚需验证；③ 主要在低标签预算下观察到差异，可能不适用于高标签场景；④ 评估基准集中于预训练自监督模型，未覆盖有监督预训练情形。

---

## 633. Tensor Decomposition Beyond the Spectral Threshold

**arXiv ID:** 2612.07768 | [PDF](https://arxiv.org/pdf/2612.07768v1)

**作者:** Agastya Vibhuti Jha `[一作]` (University of Chicago), Jeff Xu `[通讯]` (Toyota Technological Institute)

**关键词:** `Data Structures and Algorithms`

针对高阶随机张量的分解问题，本文提出一种基于Kikuchi提升的sum‑of‑squares算法，能够在k=3和k=4的情形下以n^{~ℓ}时间在高概率下恢复近似的±1基向量。 创新点在于将图矩阵（graph matrix）和Kikuchi提升技术结合，首次在k=4时给出可行的SOS求解框架，并通过对噪声多项式的图形分析得到紧凑的可证界，从而突破了以往仅适用于k≤3的限制。 主要技术包括Kikuchi矩阵与图矩阵的定义与性质、SOS约束系统的构造与迭代求解、Barak–Kelner–Steurer的随机化舍入、以及对噪声多项式的谱和矩矩分析。 实验数据集为理论上的随机生成张量：张量T = Σ_{i=1}^m u_i^{⊗k}，其中每个基向量u_i均独立且均匀取自{±1}^n。 与现有平均阶张量分解方法对比，本文在m≤n^3（k=4）或m≤n^{2.5}(k=3)的规模下实现了高概率恢复，并且算法复杂度仅为多项式级的n^{~ℓ}，在理论上优于传统的非凸优化或随机初始化方法。 主要局限在于仅适用于±1随机分布，k>4的情况未处理；算法需求解高阶SOS约束，实际运行时间受限于ℓ的取值；并且理论证明依赖大量的随机性假设，未给出对抗性噪声或非均匀样本的鲁棒性。

---

## 634. MorphMPC: Morphology-Aware Dexterity Transfer Across Embodiments via Differentiable Contact Model Predictive Control

**arXiv ID:** 2612.07741 | [PDF](https://arxiv.org/pdf/2612.07741v1)

**作者:** Chenchang Li `[一作]` (National University of Singapore), Haoyong Yu `[通讯]` (National University of Singapore)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Ordinary Differential Equation` `Time Series`

本文提出 MorphMPC，一种双层优化框架，利用可微分接触模型预测控制（MPC）和自适应接触分配，实现在不同机器人手部结构之间直接转移人类操作演示。 创新点在于：1）将接触分配问题与闭环控制性能耦合，通过外层优化根据内部 MPC 结果挑选最优人机接触对应；2）使用补偿自由（complementarity‑free）可微分接触动力学，既避免了传统接触约束的非光滑性，又能在线梯度优化；3）实现了无需任务特定策略训练、无需仿真到实物迁移的直接闭环控制。 主要技术包括：可微分接触模型（Smoothed impedance响应）、基于 Adam 的梯度优化、SoftPlus 与 Huber 损失、增量式 MPC 再规划、以及对局部接触约束的冻结以加速求解。 使用的数据集为 OakInk 与 HOT3D 中的 12 条人类手部演示，包含多种物体与抓取/旋转任务；在物理实验中使用自制的四指/两指 LEAP Hand 与 Robotiq 并行爪。 与 RangedIK、KMR、SPIDER、OmniRetarget 等基线对比，MorphMPC 在 12 条任务中均实现 100% 成功率，平均轨迹生成时间仅为 SPIDER 的 1/15，且在四指/两指/并行爪上相较于固定接触策略提升 8–20% 的成功率，整体速度提升约 85 倍。 局限性包括：1）需要已知物体几何模型和姿态；2）接触分配枚举在接触候选数大时计算量显著；3）接触模型仍基于点接触，未考虑法向对齐、触点面积或力反馈；4）在线优化仍消耗显著算力，限制更高频率的闭环控制。

---

## 635. One Reeds--Shepp Primitive at a Time: Learning Long-Horizon Closed-Loop Planning

**arXiv ID:** 2612.07732 | [PDF](https://arxiv.org/pdf/2612.07732v1)

**作者:** Ibrahim Ibrahim `[一作]` (KU Leuven), Wilm Decré `[通讯]` (KU Leuven)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Reinforcement Learning` `Mixture of Experts`

本文提出一种闭环规划策略RS‑MoE，利用Reeds–Shepp基元在每一步直接预测并执行完整的非齐次运动段； 创新点在于将运动基元的类型、方向与细粒度幅值通过混合专家（Mixture‑of‑Experts）分层预测，并通过几何掩码保证每个基元既满足最小转弯半径约束又无碰撞； 技术包括行为克隆（BC）、DAgger数据聚合、PPO强化学习、Reeds–Shepp解码器、距离场（障碍距离+快速行进距离）作为观察输入、粗细层次的幅值分箱与混合专家路由； 使用由5000个程序化生成的占用格地图（尺寸128–1024格）及其子集作为训练/验证/测试数据，并在此基础上生成额外的未见家族、较大世界、细网格地图以及固定半径的50,000场景基准； 与经典规划器（Hybrid A*, RRT*, AIT*, 状态格网）在10秒搜索预算下对比，RS‑MoE在9,218个留存测试场景中成功率99.80%，远高于RRT*（81.37%）和Hybrid A*（53.46%）；在固定半径基准上成功率99.99%对比Hybrid A*的92.44%；路径成本也普遍低于传统方法； 局限性包括：仅针对点机器人和静态占用地图；未考虑车辆有限车身尺寸或连续曲率约束；实验全部在仿真中完成，未验证真实机器人动态跟踪或噪声鲁棒性；

---

## 636. Beyond Synthetic Priors: Context-Aware Learning Curve Extrapolation for Data Collection

**arXiv ID:** 2612.07730 | [PDF](https://arxiv.org/pdf/2612.07730v1)

**作者:** Cheng Yan `[一作]` (Delft University of Technology), Tom Viering `[通讯]` (Delft University of Technology)

**关键词:** `Machine Learning` `Data-Centric Learning` `Meta Learning` `Transformer` `Tabular` `Time Series`

本文利用Transformer架构训练了基于真实学习曲线的概率模型，提出了Real‑LC‑PFN与进一步增强的CTX‑LC‑PFN来进行样本‑级学习曲线外推； 创新点在于：①通过曲线增广与内容无关的注册标记直接学习真实曲线而非手工合成先验；②加入学习器身份与训练性能的上下文令模型对不同任务与算法产生更准确的预测与更可靠的不确定性； 使用的技术包括：Transformer编码器、概率分布预测、曲线增广（Beta映射+幅度压缩）、内容无关注册标记、上下文Token（learner+train performance）以及基于PFN的Learn‑Optimize‑Collect决策框架； 实验数据集为LCDB 1.1 Clean，即大规模的表格分类学习曲线集合； 与指数、幂律、MMF4等经验曲线以及Chronos‑2时间序列预测器相比，Real‑LC‑PFN和CTX‑LC‑PFN在负对数似然、均方根误差和置信度校准方面均取得显著提升，尤其在短前缀情况下提升明显； 局限性包括：对数据集meta‑feature无显著帮助、需已知学习器身份（对未见算法效果下降）、假设曲线大多单调且主要关注表格分类，跨域迁移与多曲线上下文的进一步探索尚待研究。

---

## 637. Algebraic Modeling and Verification of Anomalous Machine-Code Execution

**arXiv ID:** 2612.07699 | [PDF](https://arxiv.org/pdf/2612.07699v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Cryptography and Security`

---

## 638. Generate First, Fix Together: A Future for Open Source? Insights from Mining the Agentic Development of ArtCraft

**arXiv ID:** 2612.07731 | [PDF](https://arxiv.org/pdf/2612.07731v1)

**作者:** Dominik Sobania `[一作]` (paluno Ruhr Institute for Software Technology University of Duisburg-Essen), Martin Briesch `[通讯]` (Johannes Gutenberg University Mainz)

**关键词:** `Software Engineering` `AI Code Assistant` `Generation` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text`

对 ArtCraft 项目在六周内的开源开发进行矿工分析，比较了 AI 代理生成代码与传统开源项目的贡献速率和 bug 修复比例。 首次系统评估大规模 LLM 代理生成代码并快速启动开源项目的可行性与社区参与的影响。 使用 GitHub API、SLOC 统计、贡献者归类、文本规则识别 bug 修复以及代理轨迹判定等技术。 对 ArtCraft 的13个 Rust 应用仓库的完整历史进行抓取，并挑选 2014‑2020 年十个最受关注的传统开源项目共70个作为对照集。 通过对 SLOC、函数数、commit 作者数、PR/issue 数的对数曲线比较，显示 ArtCraft 在六周内达到传统项目五年所需规模，bug 修复占比高出约两倍。 仅覆盖项目最初六周，缺乏长期跟踪；对无痕迹代理的贡献估计为下限，且研究仅适用于重建现有软件的情境。

---

## 639. STORM: Simplicial Topological Recurrent Models

**arXiv ID:** 2612.07701 | [PDF](https://arxiv.org/pdf/2612.07701v1)

**作者:** Mohamed Salah Jebali `[一作]` (Delft University of Technology), Elvin Isufi `[通讯]` (Delft University of Technology)

**关键词:** `Machine Learning` `Recurrent Neural Network` `Time Series` `Graph`

提出了 Simplicial Topological Recurrent Models (STORM)，一种在固定 simplicial complex 上同时建模多阶信号的空间与时间依赖的递归网络。 创新点在于将 Hodge Laplacian 与 Dirac 多项式卷积直接嵌入 LSTM 门控，实现拓扑感知的记忆更新和跨阶耦合，并提出参数共享的 LightSTORM 变体。 采用了 simplicial 卷积滤波、Hodge Laplacian、边界算子、LSTM 门控、时间尺度参数化和参数共享的 Dirac 多项式滤波技术。 使用了 PeMS-D4、PeMS-D8 交通网络、Water 水分配网络和 PSML 电力系统四个真实数据集进行实验。 与传统序列模型、图时序模型以及其他 simplicial 基线进行比较，在中长期预测步长上取得最优 NMSE，尤其在长步长下提升约 50% 以上。 局限性包括仅适用于固定的 simplicial 结构，对极端拓扑扰动的鲁棒性有限，以及在极短步长下提升不显著。

---

## 640. Q-MUSE: Auditing Semantic Leakage from 5 Hz Sensor Interfaces with Measurement-Aware Uncertainty

**arXiv ID:** 2612.07711 | [PDF](https://arxiv.org/pdf/2612.07711v1)

**作者:** Tarikul Islam Tamiti `[一作]` (George Mason University), Anomadarshi Barua `[通讯]` (George Mason University)

**关键词:** `Sound` `Classification` `Recognition` `Convolutional Neural Network` `Transformer` `Audio` `Time Series`

研究5 Hz传感器数据的语义泄露，并提出 Q-MUSE 方法实现不确定性反馈与经典分类器融合。 创新点在于利用量子测量的 Born 熵与 evidential Dirichlet 产生的量子不确定性，为低采样率下的多对一映射问题提供置信度修正，显著提升分类性能。 使用 5 量子比特测量电路、Born 熵、Evidential Dirichlet 头、特征选择与自监督，结合随机森林、CNN、MLP、Transformer 等经典基线。 评估数据集包括 HARSense、HTAD、AudioMNIST、TAPS、Speech Commands、EmoWear，涵盖运动识别、情感识别、语音数字/命令识别、说话人/性别识别等九个任务。 通过 top‑1、macro‑F1、NLL、ECE、AUROC、AP 等多指标与 Watch the Rhythm 及传统基线对比，Q-MUSE 在所有九个任务上均优于基线，提升幅度从数个百分点到十几个百分点不等。 局限性在于量子电路仅在经典模拟下实现，未验证真实硬件的加速与能耗优势；对输入精度敏感，且需要针对不同任务手工调参，难以直接推广到大规模量子设备。

---

## 641. A multi-trajectory feasibility pump with shared-matrix batched PDLP on Ascend neural processing units

**arXiv ID:** 2612.07691 | [PDF](https://arxiv.org/pdf/2612.07691v1)

**作者:** Longfei Wang `[一作]` (Shenzhen Research Institute of Big Data), Xiaodong Luo `[通讯]` (Shenzhen Research Institute of Big Data)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Optimization` `Tabular` `Benchmark`

提出 MT‑FP：多轨迹可行性泵，结合共享矩阵批量 PDLP 和窄块稀疏矩阵乘法，在 Ascend NPU 上实现。 创新点包括：① 利用多轨迹探索增加目标多样性；② 在共享矩阵上做批量 PDLP，使每条轨迹保持独立步长和重启；③ 使用窄宽度稀疏-稠密乘法（SpMM）提升吞吐量并缩短首次可行解时间。 采用的技术有：可行性泵（FP）、Primal–Dual Hybrid Gradient (PDLP) 第一阶 LP 求解器、稀疏矩阵-稠密矩阵乘法（SpMM）以及 Ascend NPU 的 CANN 计算架构。 使用 MIPLIB 2017 159 个二进制/混合二进制实例（共 477 次实验，每个实例 3 个随机种子），未做预处理或域传播。 与单轨迹 SpMV 基线相比，八轨迹 SpMM 配置提升可行覆盖率从 136/477 到 148/477，联合成功实例中更优终态占比 84.8%，平均首次可行解时间减少约 14.7 秒；相较于仅扩大轨迹宽度的 SpMV，SpMM 能显著提高 LP 迭代数和泵轮数，提升任何时刻性能。 局限性包括：仅适用于二进制目标（不支持一般整数）；未结合预处理、域传播或局部搜索；实验仅在 Ascend 910B3 NPU 上进行，轨迹宽度上限为 8；因此在更大规模或不同硬件上的可推广性仍需验证。

---

## 642. ProtoFlowTS: Retrieval-Grounded Residual Flow for Text-Conditioned Time Series Generation

**arXiv ID:** 2612.07725 | [PDF](https://arxiv.org/pdf/2612.07725v1)

**作者:** Wei Li `[一作]` (Shanghai University), Guihai Chen `[通讯]` (Nanjing University)

**关键词:** `Machine Learning` `Generation` `Retrieval` `Data Synthesis` `Retrieval-Augmented Generation` `Flow-based Model` `Auto Encoder` `Text` `Time Series` `Benchmark`

提出一种路由-检索-细化（Route–Retrieve–Refine）框架，用于根据文本描述生成逼真的时序信号。 创新点包括：①将语义定位、潜在初始化和波形生成分离，使用检索的潜在原型作为起点；②通过非参数簇路由和家族平均混合得到局部潜在种子；③使用残差潜在流（Residual Latent Flow）进行细化，而非直接从文本映射完整潜在；④提供可选的时序-文本对排名器以获得多样化输出。 主要技术：VQ‑VAE 时序分词器、基于文本嵌入的球面 k‑means 聚类、冻结检索库、残差潜在流匹配（flow matching）以及可选的 TTPR 排序。 使用六个公开基准数据集：Synth‑M、BlindWays、Weather、Synth‑U、ETTm1、Traffic。 与现有基线（VerbalTS、TimeVQVAE、DiffTime、TimeWeaver、TEdit）相比，在 FID、JFTSD 及 CTTP 评估上均取得更低的分布失真和更高的文本‑时序对齐度，显示了更好的平衡性能。 局限性：依赖固定训练检索库，未考虑动态更新或稀疏/漂移域；实验仅覆盖离线基准，缺乏对实际应用场景的适配和实时检索机制的探索。

---

## 643. Spiking neural network initialization for scale-invariant stabilization at any spike rate

**arXiv ID:** 2612.07709 | [PDF](https://arxiv.org/pdf/2612.07709v1)

**作者:** Reinier Willem Vos `[一作]` (Delft University of Technology), Guido C. H. E. de Croon `[通讯]`

**关键词:** `Artificial Intelligence` `Classification` `Reinforcement Learning` `Spiking Neural Network` `Time Series` `Sequential`

提出了一种闭式稳定初始化方法（CFS），用于同时考虑时间递归、复位抑制和跨层信号传播的脉冲神经网络。 创新点在于推导出联合考虑时间递归、复位和深度传播的权重与偏置分布，并实现目标脉冲率在时间与层级上的共同稳定与宽度尺度不变。 使用了闭式解析推导的权重/偏置分布、偏置校正技术，并采用 p=0.5 的最大熵脉冲率作为默认目标。 在实验中使用了公开的时间序列、神经形态分类和连续控制强化学习数据集（具体数据集未在摘要中列出）。 与现有初始化方法比较，CFS 在 30 层仿真中保持目标脉冲率，且在时间序列分类、神经形态分类和连续控制强化学习任务中表现优于其他方法，排名第一。 局限性包括：初始化本身并不能提升网络深度下的性能；未解决深层递归堆栈的梯度传播问题；默认脉冲率可能不适用于所有任务。

---

## 644. LiteVA: A Compact Task-Conditioned Vision-Action Policy for Real-Time Industrial Manipulation

**arXiv ID:** 2612.07734 | [PDF](https://arxiv.org/pdf/2612.07734v1)

**作者:** Bo Zhan `[一作]` (Jack Technology), Weihao Yu `[通讯]` (Peking University)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `Image`

开发了一种9.54M参数的任务条件视觉动作策略，用预训练的ConvNeXt V2 Atto编码器、PrefixMoT融合、流匹配动作块和本体先验，替代语言输入，专为工业工件设计。 创新点在于剥离语言模块，集中容量于感知和控制，并通过前缀Transformer混合与流匹配实现高效动作块生成，从而在仅占1/47参数的规模下实现显著性能提升。 使用了预训练视觉编码器 ConvNeXt V2 Atto、PrefixMoT混合Transformer、流匹配动作生成、Proprioceptive Source Prior以及动作块(chunked)策略，并在Jetson AGX Orin上通过TensorRT BF16实现快速推理。 使用了RoboTwin 2.0 500任务-场景冻结集合、400+1000演示的真实工件实验，评估了四个真实工件任务（堆叠、放置、重新定向、插入）。 在与SmolVLA、TurboVLA、DEM、MINERVA、ACT等基线在相同演示、相同参数预算下的比较中，模型在500场景模拟上实现78.5%成功率（比SmolVLA高48点，参数仅1/47），在四个真实任务上达67/100成功率（高于SmolVLA 50%），并在Jetson AGX Orin上以14.2 ms/50动作块完成推理，满足30 Hz控制周期。 局限性包括对预训练视觉的高度依赖、对极端姿态或极小插入任务的鲁棒性不足、未集成触觉/力反馈，且设计仅适用于已知任务ID，无法支持动态多任务切换。

---

## 645. On Sparsity Gaps in Symmetric Polynomial Factors

**arXiv ID:** 2612.07697 | [PDF](https://arxiv.org/pdf/2612.07697v1)

**作者:** Vishwas Bhargava `[一作]` (IIT Bombay), Ahmed Shaaban `[通讯]`

**关键词:** `Computational Complexity`

本文针对稀疏多项式因子稀疏度的上下界，给出了新的极限和上界。 在特征为0的域上，构造了一族多项式，使得因子稀疏度与原多项式稀疏度的指数差从之前的Ω(log d)提升到Ω(d^{1/3}/log d)，并证明无论是否对称 Newton 多面体，因子稀疏度均上界为f^{O(d)}，这比之前的O(d^2 log d)大幅改进。 使用了 alternant（Schur）多项式、Vandermonde 行列式、完全同调多项式的分解、线性置换构造、Newton 多面体对称性以及“outlier‑count”技术（即向量最频繁坐标的外群计数）来分析多面体点集大小，从而得到稀疏度上界。 本文完全为理论构造与证明，没有使用任何实验数据集。 由于工作完全为理论性，未做实验比较；所给出的上界与下界在渐进意义上已优于此前公开的最佳结果，表明方法在理论上是有效的。 局限在于：①仅给出渐近上界与下界，尚未给出在具体参数下的精确常数；②对称性假设仅涵盖了 Newton 多面体对称的情况，非对称情形仍未改进；③构造的多项式在实际应用中的可计算性与复杂度尚未评估。

---

## 646. EMG: Towards Expressive and Open-World Multimodal Scene Graph Generation

**arXiv ID:** 2612.07782 | [PDF](https://arxiv.org/pdf/2612.07782v1)

**作者:** Xuanming Cui `[一作]` (University of Central Florida), Ser Nam Lim `[通讯]` (University of Central Florida)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Graph Neural Network` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Video` `Graph` `Multimodality` `Text`

提出“Expressive Multimodal Graph (EMG)”生成任务，构建多模态长视频的层次化、开放式知识图谱； 突破传统视频场景图的低阶视觉、平面结构和单模态限制，支持实体、对话、事件等高阶、多模态信息； 采用代理式（agentic）LLM标注流水线、SAM 3 mask提取、多轮强化学习（RL）训练图编辑策略，结合外部图内存与像素级掩码奖励； 创建EMG-5K数据集，5,137个长视频（最多20分钟），共461,081节点与473,444关系； 与零射击大模型Qwen3.5‑27B进行对比，基线StreamEMG 2B在EMG-score上达23.6，显著高于Qwen3.5‑27B的5.3，且在检索、精准匹配等下游任务中表现更优； 仍受限于实体/说话人归属错误、RL训练规模不足、对长视频的记忆窗口限制等问题。

---

## 647. When AI Agents Fall Short: Evaluating Computer-Use Agents for Nonvisual Interaction

**arXiv ID:** 2612.07780 | [PDF](https://arxiv.org/pdf/2612.07780v1)

**作者:** Satwik Ram Kodandaram `[一作]` (Stony Brook University), Vikas Ashok `[通讯]` (Old Dominion University)

**关键词:** `Artificial Intelligence` `Transformer` `Large Language Model` `Agentic AI` `Text` `Image` `Multimodality`

本文利用盲人屏幕阅读器用户三周日记研究收集的真实交互数据，对五款计算机使用代理（CUA）在盲人日常电脑任务中的执行效果进行人性化评估。 创新点在于引入可访问性视角的评价体系，结合任务完成率、步骤级进度、执行轨迹以及用户访谈，全面揭示代理在盲人使用中的可靠性与辅助价值。 采用了OLLA原型（基于GPT‑5）、Claude Sonnet Computer Use、Gemini 2.5 Computer Use、UI‑TARS和Qwen3‑VL等大型语言模型，并记录了命令、屏幕截图、UI树等交互信息。 数据集为8位盲人用户在12个桌面应用中发出的1,258条自然语言命令，归一化后共304个任务意图。 对五款模型进行对比，GPT‑5以52.5%任务成功率领先，其余模型成功率在48.5%及以下；平均部分完成任务时成功执行步长占比为53%–68%，但整体任务完成率仍不高，且差异不显著。 主要局限包括整体任务完成率低、在动作归位、隐藏界面路径及用户约束丢失等方面出现频繁失败，且缺乏情境解释和对关键操作的用户控制，未能完全满足盲人日常电脑交互的需求。

---

## 648. HaarSAE: A Concept Is a Neighbourhood, Not an Atom

**arXiv ID:** 2612.07792 | [PDF](https://arxiv.org/pdf/2612.07792v1)

**作者:** Andrzej Bedychaj `[一作]` (Jagiellonian University), Jacek Tabor `[通讯]` (Jagiellonian University)

**关键词:** `Machine Learning` `Representation Learning` `Auto Encoder` `Image`

在不改动前向传递和解码器的前提下，使用逆向退火的Haar波浪正则化，给top‑k稀疏自编码器（SAE）字典构造一个固定的二叉树结构，实现概念邻域的层次化表示。 创新点是只在训练期间添加一个逆向退火的Haar近邻正则化，使得字典自然形成语义局部的树结构，而不需要在模型架构或推理时引入额外约束。 技术：top‑k稀疏自编码器、Haar波浪正则化、逆向退火调度、基于CLIP文本嵌入的语义对齐评估。 使用ImageNet‑1k的冻结ViT‑S/16、CLIP ViT‑B/16/ViT‑L/14、ConvNeXt等视觉背骨的特征向量。 与平面top‑k SAE及Matryoshka CLIP SAE对比，HaarSAE在保持相同重建误差（Δ≈0.001）同时获得显著的树结构（子叶相关系数+0.26，CLIP语义提升+0.62），在不同backbone上保持低FVU，且子树消融对分类的影响远大于随机消融。 局限：仅验证于视觉token，树为固定二叉平衡结构，未展示父子层次通用性，语义提升受归一化影响，训练外的结构需要后期重排；对语言模型或patch‑level token 的效果未知。

---

## 649. BAD: Backtracking Autoregressive Decoding in Generative Recommendation

**arXiv ID:** 2612.07775 | [PDF](https://arxiv.org/pdf/2612.07775v1)

**作者:** Zhe Li `[一作]` (Zhejiang University), Jiawei Chen `[通讯]` (Zhejiang University)

**关键词:** `Information Retrieval` `Recommendation System` `Generation` `Transformer` `Sequential`

开发了一个可插拔、低延迟的回溯自回归解码框架 BAD，用于改进生成式推荐系统的解码过程。 通过学习回溯概率的轻量级头部并利用马尔科夫链的闭式平稳分布实现隐式回溯，避免了显式试错与高延迟。 采用 Transformer 基础的生成式推荐模型、轻量级 MLP 回溯头、p‑aware 重新加权、隐式回溯马尔科夫链以及束搜索等技术。 在四个公开数据集（MovieLens‑1M、Amazon‑Food、Amazon‑Toys、Amazon‑Beauty）以及工业广告推荐平台上进行评估。 与传统顺序推荐模型、三种生成式推荐骨干以及六种解码增强方法对比，BAD 在 Hit@K/NDCG@K/Recall@K 上平均提升 4.44% 以上；在线 A/B 测试提升 REV/CTR/GMV 分别约 1.26%/1.03%/0.42%。 仅支持单步回溯，无法在更深层次纠正错误；且需先训练好骨干模型，回溯头在高前缀概率错误上仍可能不完美。

---

## 650. Distillation Without Completion: Decoupling On-Policy Distillation from Full Vocabularies and Full Rollouts

**arXiv ID:** 2612.07748 | [PDF](https://arxiv.org/pdf/2612.07748v1)

**作者:** Yuyang Zhang `[一作]` (University of Science and Technology of China), Yuxin Li `[通讯]` (University of Science and Technology of China)

**关键词:** `Machine Learning` `Knowledge Distillation` `Transformer` `Large Language Model` `Text`

在对话式模型的on-policy distillation中提出一种无需完整词表和完整回合的训练框架。 创新点在于将教师监督限制在学生采样的K个候选词上，并通过窗口化回合、随机边界停止、前缀重用以及滞后同步+同步边界终止，彻底去除了密集词表投影和完整回合等待。 使用了K-way受限前向KL、固定长度窗口回合、随机停止、前缀重用、Δ-滞后同步与同步边界终止等技术。 在Qwen3-4B-Instruct-2507教师与Qwen3-1.7B学生上，用12,800条DAPO-Math推理提示进行实验。 与标准Full OPD和STOPD对比，DWC在单张H100上实现了29.1%的监督令牌吞吐提升，1.61倍的总训练时间加速，并在六个数学推理基准上的宏平均准确率从53.41%提升至55.02%，显著优于对照组。 限制主要包括需手动调节K、窗口长度、停止概率和Δ等超参，对非自回归推理或不同任务的通用性尚未验证。

---

## 651. Explicit higher order MDS codes of dimension three in every characteristic

**arXiv ID:** 2612.07795 | [PDF](https://arxiv.org/pdf/2612.07795v1)

**作者:** Edwin Feneux `[一作]` (Télécom Paris), Paolo Santonastaso `[通讯]` (University of Naples Federico II)

**关键词:** `Information Theory`

构造了一类三维(3)-Reed–Solomon码，评估点取自超平面中的双曲线、椭圆和抛物线，并证明在加入无穷点后仍保持(3)性质。 创新点在于：①首次给出在任意特征下，字段大小为O(n³)的显式(3)-RS码；②将先前仅适用于特征≥5的抛物线构造扩展到特征3；③通过几何、代数与组合方法提供新的下界 q ≥ n²‑7n+11，并给出子空间内最大码长的上界。 采用的技术包括：项目ive平面中的弧与割线几何、双曲线/椭圆的参数化、线性独立性与诱导条件、PGL(2,q)群的对称性、Sidon集与弱Sidon集的计数论、以及多项式判定与最小多项式的利用。 论文为理论性研究，无使用具体数据集；所有结果均基于代数与组合证明。 与之前已知的显式构造相比（字段大小O(n⁵)、O(n³⁰²)等），该方法实现了字段大小降低至 O(n³)。此外，构造得到的码长度可覆盖所有 n，并且在加入无穷点后仍保持性质，性能在理论上优于现有上界。 限制包括：①该构造仍需在两维子空间内，无法突破 O(n³) 上界；②未能证明 n² 的字段大小上界是否可达；③在偶特征下对抛物线的最大子集大小缺乏精确上界；④对更高维码的推广仍未知。

---

## 652. What a KV-Cache Trace Must Preserve for Replay

**arXiv ID:** 2612.07778 | [PDF](https://arxiv.org/pdf/2612.07778v1)

**作者:** Zixin Jia `[一作]` (Peking University), Huixuan Liang `[通讯]` (Central University of Finance and Economics)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Compression` `Sequential` `Time Series`

本文研究了KV缓存重放的轨迹表示与压缩，提出了按时间顺序编码和排序布局，并在多种公共轨迹上验证其压缩优势与序列重放一致性。 创新点包括身份合同理论、按时间顺序编码实现最小化ID负载、对并发重放的排程需求分析以及与SGLang引擎的对比验证。 使用了前缀字典、Trie、zstd与zlib压缩、LRU/ S3‑FIFO/远thest‑next‑use缓存策略、并发仿真器与SGLang单模型引擎等技术。 采用六个公开轨迹（TraceA/B、Thinking、Coder、FreeInference、Chutes）以及Bailian JSONL与原生位置发布轨迹作为实验数据集。 通过序列严格重放、聚合命中率、压缩字节对比和离散错误率进行评估，压缩比提升约10–30%，聚合命中率高达91–92%，聚合误差≤0.36%。 局限性在于缺乏完整的并发重放日志、对标签重命名的依赖、引擎对多token请求的支持不足以及部分实验未覆盖所有缓存策略。

---

## 653. Belief-Based Geometric Policy Composition for Shared Autonomy

**arXiv ID:** 2612.07790 | [PDF](https://arxiv.org/pdf/2612.07790v1)

**作者:** Kay Pompetzki `[一作]` (Technical University Of Darmstadt), Jan Peters `[通讯]` (Technical University Of Darmstadt)

**关键词:** `Robotics` `Robotic Intelligence`

本研究提出了Bagel框架，通过贝叶斯目标推断与基于信念的几何策略组合，实现共享自主控制； 创新点在于将操作员输入同时用作目标证据和直接控制策略，并通过可调信念动态平衡操作员与自主辅助的影响力，且对该组合进行机械系统分析证明其保持被动性； 采用了贝叶斯目标推断、Riemannian Motion Policies（RMPs）几何策略组合以及虚拟机械系统理论； 实验数据来自自定义的平面导航与SE(3)操作任务的仿真与真实机器人（18名受试者）的采集； 与固定仲裁（fixed arbitration）基线比较，Bagel在目标成功率上与基线相当，但在操作员满意度和辅助效果评分上显著优于基线； 局限性包括对静态目标先验假设的依赖、在复杂动态环境下信念更新的实时性挑战，以及对RMPs可扩展性的有限实验验证。

---

## 654. Cover semantics beyond distributivity

**arXiv ID:** 2612.07785 | [PDF](https://arxiv.org/pdf/2612.07785v1)

**作者:** Jim de Groot `[一作]` (University of Bern), Nachiappan Valliappan `[通讯]` (University of Edinburgh)

**关键词:** `Logic in Computer Science`

本文提出了在非分布式格逻辑（lattice logic）以及其多种扩展（包括模态、第一阶、程序计算机）上的覆盖语义（cover semantics），并给出了构造性的一致性、完全性、归约正则化和范畴语义等一系列理论结果。 创新点在于：
- 将覆盖语义简化到不需要偏序和精炼条件的系统，从而更易构造模型；
- 在非分布式格逻辑上实现构造性完全性证明，突破了传统依赖分布律的限制；
- 将覆盖语义推广到模态、第一阶和带等式的程序计算机，并给出对应的归约正则化；
- 构造了基于 monad-algebra 的范畴语义，将覆盖语义与范畴论中的“plain maps”紧密结合；
- 给出从格逻辑到经典单调 S4 的嵌入，提供一种新的 Gödel–McKinsey–Tarski 翻译。 采用的技术主要包括：
- 覆盖系统（cover system）的构造与分析；
- 构造性 Canonical Model 和 Normalisation‑by‑Evaluation（NbE）方法；
- 第一阶语义的覆盖模型与量化解释；
- 通过 monad‑algebra 以及“plain maps”得到范畴语义；
- 证明完全性与归约正则化的归纳与模型论技术。 本文不涉及实验或数据集，所有结果均为理论证明。 由于无实验数据，本文未提供性能比较，主要通过形式化证明展示理论优点。 局限性：
- 缺乏对覆盖系统之间映射（morphisms）与子框架、并集等运算的完整研究；
- 对模态与第一阶格逻辑的进一步扩展（如时态、描述逻辑等）仍待探讨；
- 归约正则化与决策程序的实现与复杂度分析尚未完成；
- 目前的范畴语义仍停留在理论层面，缺乏具体实现或实例验证。

---

## 655. Cross-Source Disagreement in U.S. News Is Concentrated in a Minority of Matched Claims

**arXiv ID:** 2612.07784 | [PDF](https://arxiv.org/pdf/2612.07784v1)

**作者:** Yigit Ege Bayiz `[一作]` (University of Texas at Austin), Ufuk Topcu `[通讯]` (University of Texas at Austin)

**关键词:** `Social and Information Networks` `Transformer` `Large Language Model` `Text` `Tabular`

本文通过LLM提取与匹配新闻声明，量化美国主流媒体在气候变化、堕胎、选举欺诈三议题中的声明级不一致； 创新点在于将跨源差异下沉到声明层，构建零膨胀指数混合模型分离误差出现频率与强度，揭示大部分差异集中于少数声明； 使用的大型语言模型进行声明提取、句向量匹配以及StanceAware‑SBERT对齐嵌入，随后进行零膨胀指数混合统计建模； 数据集来自LexisNexis，覆盖16家美国主流媒体一年时间窗口，分别聚焦气候变化、堕胎与选举欺诈； 对比源级偏差指标，声明级误差在与政治距离相关性上呈弱正相关，且混合模型在解释误差分布上优于传统指数模型； 局限包括仅涉及主流英文媒体、对齐嵌入未与人工判断验证、声明匹配可能引入非相似误差、未考虑多模态内容与观众曝光等。

---

## 656. Agent One Technical Report

**arXiv ID:** 2612.07771 | [PDF](https://arxiv.org/pdf/2612.07771v1)

**作者:** Trinidad Monreal `[一作]` (Entelai), Mauricio F. Farez `[通讯]` (Fleni)

**关键词:** `Artificial Intelligence` `Object Detection` `Segmentation` `Classification` `Generation` `Convolutional Neural Network` `Vision Language Model` `Image` `Multimodality` `Biomedical Data` `Magnetic Resonance Imaging` `Computed Tomography` `Alzheimer's Disease`

开发了一个AI‑native医学影像平台Agent One，集成PACS、RIS和DICOM查看器，并提供三款模块（Agent Mammo、Agent X‑Ray、Agent Neuro）实现自动检测、定位、分割以及结构化报告草稿，支持工作列表优先级和放射科医生交互。 创新点在于将感知（深度学习检测与分割）与推理（基于规则或视觉语言模型生成结构化报告）解耦，保证可解释性和安全性；在Mammo模块引入VLM与确定性安全门控，仅在负/良性病例自动生成报告；在X‑Ray与Neuro模块使用模板化规则生成报告，避免生成式模型误诊；并通过统一的DICOM SR与封装PDF交付，兼容现有工作流程。 核心技术包括多尺度EfficientNet、ResNet与DenseNet骨干网络、Grad‑CAM与PCAM热图、多实例学习、3D U‑Net与Tiramisu等卷积网络、可解释性注意力机制、Vision‑Language模型（GLM‑4.1V‑9B）、多阶段决策阈值和安全规则；训练采用多中心多模态数据、迁移学习与自监督预训练。 使用了五大乳腺摄影队列（M‑A~M‑E，覆盖欧洲、南美、亚洲，含不同设备与病理参考）、CheXpert、PADChest、MIMIC‑CXR、VinDr‑Mammo、内部校准集、COVID‑19临床样本等；神经影像数据来自多中心T1/FLAIR MRI，覆盖阿尔茨海默、癫痫与多发性硬化等疾病。 与现有FDA‑cleared商业工具（Entelai Pic）、放射科医生三人读片组、CheXpert三读者组等进行对比；在乳腺摄影中AUROC在0.80–0.95之间，Triage模式下敏感率≥90%，Second Reader模式下特异性≥80%；在X‑Ray 14类检测中AUROC最高达0.94；在COVID‑19筛查中AUROC 0.83，支持下读者敏感率提升14个百分点；Neuro模块在脑体积量化与病灶分割上与FreeSurfer、CAT12、FSL等传统工具相当或优于之。 主要限制包括：1）所有模块仍需人工审核，无法完全自动诊断；2）各队列样本量不均，某些高风险病种（如肺部肿瘤、神经疾病）样本稀缺导致评估不稳定；3）安全门控过于保守，可能导致部分可解释性发现被拒绝；4）缺乏纵向临床验证与长期随访；5）部分评估基于放射科医师主观报告，非病理金标准；6）系统对设备、成像协议的鲁棒性虽已验证，但极端设备或扫描错误仍可能影响性能。

---

## 657. ForeSITe: Forecasting Spatial Interactions with Time

**arXiv ID:** 2612.07720 | [PDF](https://arxiv.org/pdf/2612.07720v1)

**作者:** Laura Bragagnolo `[一作]` (University of Padua), Juergen Gall `[通讯]` (University of Bonn)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Diffusion model` `Video` `Time Series` `Multimodality`

提出统一框架预测未来交互位置与对应姿态，并将预测时间离散为若干时间区间； 创新点在于同时建模交互位置与姿态的时序关系，并通过联合优化与位置条件扩散模型捕获多模态姿态分布； 采用多模态Transformer编码器、时序交互解码器、位置条件扩散姿态生成器以及分阶段训练策略； 使用Ego‑Exo4D未来交互基准数据集（包含Cooking、Bike Repair、Health三类场景）； 与基线及相关领域方法在交互定位的PR‑AUC、Chamfer距离和姿态预测的MPJPE/PA‑MPJPE等指标上均取得显著提升，Bike Repair场景提升56% PR‑AUC、24% MPJPE； 局限于时间分箱导致稀疏监督、对动态物体和更长时间跨度的适应不足，以及交互不确定性导致的预测误差。

---

## 658. Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models

**arXiv ID:** 2612.07723 | [PDF](https://arxiv.org/pdf/2612.07723v1)

**作者:** Övgü Özdemir `[一作]` (Middle East Technical University), Erdem Akagündüz `[通讯]` (Middle East Technical University)

**关键词:** `Computation and Language` `Representation Learning` `Transformer` `Diffusion model` `Text`

对基于掩码扩散的语言模型中每个token的掩码概率进行研究，并提出一种对齐控制协议，用以分离掩码率、权重分布以及token分配对模型质量的影响；在此基础上评估BERT相似度、KeyBERT相关性和语料频率三种信号； 首次通过匹配控制实验系统地拆解每个token掩码调度的三种效应，揭示掩码率是BERT相似度调度提升效果的主要驱动因素； 采用扩散语言模型框架（MDLM），结合权重映射为掩码概率的公式p_{i,t}=(1-α_t)^{w_i}，并实现三种对齐控制（均值常数、顺序打乱、均值归一）； 使用WikiText-103作为训练语料，评估在WikiText-103测试集及LAMBADA跨域数据集上的表现； 通过比较均值常数、打乱和均值归一控制与原始BERT相似度调度，发现均值常数控制在域内能复现约80%的精度提升，打乱控制约49%，均值归一在域内几乎无提升，而在跨域环境仍保留约59%的提升； 局限性包括仅在单一模型规模（80M参数）和单一语料上验证，训练步骤有限；使用统一掩码调度的ELBO评估对所有模型相同但不一定公平；KeyBERT评估缺乏对应的打乱对照；频率调度未覆盖公开方法；无法完全排除梯度噪声或估计方差等因素的影响。

---

## 659. The $k$-Hop Relative Neighborhood Graph

**arXiv ID:** 2612.07729 | [PDF](https://arxiv.org/pdf/2612.07729v1)

**作者:** Kevin Buchin `[一作]` (Dortmund University), Mark Joachim Krallmann `[通讯]` (Freie University Berlin)

**关键词:** `Computational Geometry` `Computational Efficiency` `Graph`

提出了k-hop相对邻域图（k-hop RNG）的概念，并给出了针对常数k≥3的首个次二次时间算法； 创新点在于：①将候选边集压缩至仅保留每个小盒子间的最短边；②利用盒子覆盖、WSPD和光滑锥形查询实现对3-hop RNG的O(n log³n)构造；③构造通用框架，使用“前沿集合”与“跳跃预言机”实现任意k≥3的k-hop RNG； 核心技术包括：盒子覆盖与最短边过滤、宽分离对分解（WSPD）、多层圆盘与凸投影查询、局部网格与前沿集合构建、跳跃预言机（L∞下基于区间树，欧氏下基于Matoušek-Patáková分区树）以及离散距离的唯一性假设； 研究基于理论分析，无具体实验数据集； 相较于此前仅能在O(n² log n)时间内构造k-hop RNG，本文在3-hop时实现O(n log³n)时间，k≥3时得到O(k² n log n logΔ)（基于点集扩展比）或O(k² n^{3/2} polylog n)（欧氏距离下）时间，显著提升； 局限性：①仅适用于点集距离唯一且在L∞下需一般位置；②欧氏k≥4的算法仍仅在期望O(n^{3/2})时间，未达到近线性；③部分预言机需随机化构造；

---

## 660. LExUS: LiDAR Outlier Exposure for 3D Unknown Segmentation in Autonomous Driving

**arXiv ID:** 2612.07716 | [PDF](https://arxiv.org/pdf/2612.07716v1)

**作者:** Alessandro Marinai `[一作]` (Politecnico di Torino), Tatiana Tommasi `[通讯]` (Politecnico di Torino)

**关键词:** `Computer Vision and Pattern Recognition` `Autonomous Driving` `Segmentation` `Anomaly Detection` `Transformer` `Point Cloud`

提出了LExUS框架，通过在LiDAR点云中插入真实或合成的稀疏异常点来进行开集分割的Outlier Exposure，进一步改进了模型的未知物体检测能力。 创新点在于：①利用稀疏点云异常作为辅助数据；②采用基于占用图的合理插入策略；③在强度通道上进行场景化赋值；④设计针对LiDAR的加权损失与在线硬样本挖掘。 使用的技术包括：Mask4Former网络、占用图预处理、k‑NN与Dijkstra强度赋值、距离加权交叉熵损失、OHEM、以及多种后置OOV评分方法如MSP。 训练与评估数据集为：STU（包含OS1‑128 LiDAR的未知对象测试集）、SemanticKITTI（18类训练+其他车辆作为未知），辅助数据来源为ShapeNet（合成CAD模型）与UT Campus（真实LiDAR）。 与无OE基线、基于训练样本的OE方法（REAL/REL）、以及唯一的LiON进行对比，LExUS在STU的点级与物体级指标均大幅提升（FPR@95下降21.37、AP提升48.95、RecallQ +21.96、RQ +16.61、UQ +16.83、PQ +16.83），在SemanticKITTI上亦实现AUPR/AUROC最高。 局限性包括：虽然未知物体检测显著提升，但分割质量（SQ）略有下降，且对真实与合成异常的融合策略仍有进一步优化空间。

---

## 661. ReComp: Progress-Preserving Multi-Job Collective Recovery over Shared Wide-Area Networks

**arXiv ID:** 2612.07690 | [PDF](https://arxiv.org/pdf/2612.07690v1)

**作者:** Huaqing Tu `[一作]` (Zhejiang Gongshang University), Chuanhuang Li `[通讯]` (Zhejiang Gongshang University)

**关键词:** `Networking and Internet Architecture` `Optimization` `Computational Efficiency` `Graph`

提出了ReComp框架，用于在共享WAN上对多作业集体通信（AllReduce）进行进度保留的中途恢复。 创新点包括：1）AllGather与Reduce-Scatter恢复通过边反转双向映射为单一分数arborescence包装问题；2）利用乘法权重更新（MWU）在毫秒级内求解联合arborescence打包并通过深度感知取整规约减少尾部延迟；3）设计零停顿Byte-Range [x,L) Handoff协议以隐藏控制平面延迟，保证无重复、精确的收敛语义；4）证明固定父节点在WAN上导致Ω(|S|)的瓶颈分离。 使用技术包括：边反转双向理论、分数arborescence打包LP、MWU求解、深度感知取整、epoch fencing与位掩码原子合并、零停顿Handoff协议以及Python/NumPy/SciPy+HiGHS实现。 数据集涵盖8个WAN拓扑（包括Abilene、GoogleB4、NSFNET、ATT、GEANT以及3个合成多区域WAN），节点数从11到50，模拟不同的中途SRLG失效、控制平面RTT和多作业负载。 与HotRepair-WAN、FixPar+LoadTE和OPT-LP基线比较；ReComp在AllReduce恢复时间上平均提升16.3%–57.7%（对HotRepair）和10.3%–27.8%（对FixPar+LoadTE），峰值拥塞与OPT-LP相差≤0.2%；在包级仿真中，BCT平均提升19.5%–22.1%，路由器丢包率降低40%+；在Linux TCP原型中实现10/10位精确恢复，BCT减少20%+。 限制包括：1）MWU求解在Python实现下仍需数十毫秒；2）零停顿Handoff在极低d_ctrl或高丢包环境下对TCP拥塞窗口重调有轻微负面影响；3）对极稀疏拓扑或单桥切割场景下的RS恢复优势有限；4）实验主要基于仿真与局部原型，尚未在真实跨区域云WAN上验证。

---

## 662. Ultra-Low-Latency Memristive Stateful Adder

**arXiv ID:** 2612.07773 | [PDF](https://arxiv.org/pdf/2612.07773v1)

**作者:** Gulafshan `[一作]` (Heidelberg University), Nima TaheriNejad `[通讯]` (Heidelberg University)

**关键词:** `Emerging Technologies` `Computational Efficiency` `Benchmark` `Physics Related`

设计并实现了两种基于状态化记忆体的低延迟串行加法器，利用多输出少数逻辑和加权少数逻辑实现 N 位加法，显著减少了逻辑步骤和复制操作。 创新点：①提出多输出少数逻辑（MinN_M）一次产生 M 个相同输出，降低 COPY 开销并放宽电压窗口；②设计加权双输出五输入少数逻辑（Min5_2^*）利用多级低电阻一次完成两位加法的补码进位；③通过交错分区并行实现整体延迟仅为 2N+3 步或 N+4 步。 技术手段：状态化 R–R 逻辑（Felix、Magic 等），多输出与加权少数逻辑，1T–1R 交叉阵列，MemSim+ 真实忆阻器模型，LTspice 级联仿真，统计变异分析（R_on/R_off、v_on/v_off）。 使用实验测得的 ECM 型忆阻器参数（R_off≈1933Ω, R_on≈174Ω, R_on^*≈87Ω），不涉及公开数据集，仅基于实验特性构建仿真模型。 对比方法：在延迟、面积、能耗三方面与现有状态化记忆体加法器（IMPLY、MAGIC、NIMP-OR、FELIX 等）进行定量对比。对 8 位、64 位算术实现，Proposed Adder 1 延迟降低 67–86%，Adder 2 延迟降低 79–94%；面积略高于 IMPLY、低于 MAGIC；能耗相对基线下降约 30–70%（取决于基线）。 局限性：需要实现多级低电阻，受阈值和电阻变异影响；不同忆阻器技术的可用性不确定，输入状态可能被破坏；电压窗口仍受限；初始化能耗占比较大；大规模硬件实现和可制造性尚未完整评估。

---

## 663. Short Signature-Free Transactions in Byzantine Consensus

**arXiv ID:** 2612.07696 | [PDF](https://arxiv.org/pdf/2612.07696v1)

**作者:** Patrick O'Grady `[一作]` (Commonware, Inc.), Guru-Vamsi Policharla `[通讯]` (Commonware, Inc.)

**关键词:** `Distributed, Parallel, and Cluster Computing`

本文提出使用每个验证器的对称 MAC（以及可截短为几位的 tag）来替代后量子签名，从而显著降低区块链中交易签名的带宽消耗，并将该机制集成到 Simplex 协议中。 创新点在于：① 通过对称 MAC 与短 tag 的组合，既保持了验证器对交易的单向认证，又能通过精心设计的共识流程将 tag 截短到仅几位；② 采用 notarization 机制在 n≥5f+1 的网络下确保即使存在恶意用户/验证器也能一致决定交易是否执行；③ 通过绑定 tag 与提交者/提议者，进一步缩短 tag 长度。 技术手段包括：对称 MAC、伪随机函数、状态机复制（SMR）中的输入真实性保障、notarization 与最终化、Simplex 共识协议、可选的纠删编码、以及非交互式密钥交换实现共享密钥。 本文未使用任何具体数据集，所述方案均基于理论分析与安全证明。 通过对交易大小与签名/标签大小的对比，实验表明：对 256 个验证器，16 字节的 MAC 与 13 位（1.6 字节）标签比 ML‑DSA‑44（2420 字节）或 Falcon‑512（666 字节）小幅度数百倍；系统整体带宽需求显著下降，且保持与原 Simplex 等价的时延。 局限性包括：① 需要 n≥5f+1 的网络规模，较 Simplex 的 n≥3f+1 更苛刻；② 每位用户必须与每个验证器共享对称密钥，增加密钥管理复杂度；③ 若采用绑定 tag 方案，需要用户预先知晓提交者/提议者身份；④ 需选取足够长的 tag 位数以保证安全性，且安全性分析主要在概率模型下。

---

## 664. Linear Configuration Support for Additive-One Bin Packing

**arXiv ID:** 2612.07749 | [PDF](https://arxiv.org/pdf/2612.07749v1)

**作者:** Klaus Jansen `[一作]` (Kiel University), Lis Pirotton `[通讯]` (Kiel University)

**关键词:** `Computational Complexity` `Optimization`

本文证明了在一维装箱问题中，只需多用一箱即可将最优装箱所需的不同箱配置数从指数级降到线性级； 核心创新在于构造一种基于配置集合的“交换”操作，利用最大体积子矩阵、组合判定和槽/束重排技术，证明了任意实例在多出一箱的情况下支撑数上界为$33(d+1)+1$，且该上界在常数项上是最优的； 主要技术包括：
- 线性代数中的基矩阵选择与最大行列式性原理；
- 组合数论与Kleitman定理的应用；
- 槽（slot）与束（bundle）框架的层次化重排与容错容器化；
- 概率方法对向量误差的平衡与裁剪；
- 递归交换与支撑数递减分析； 论文为理论证明性质，不涉及任何实验数据集； 实验或对比结果未给出；该工作提供了理论上最优的支撑数上界，并通过证明与已知指数下界形成精确的区分； 局限性包括：
- 仅给出存在性证明，缺乏有效的多项式时间构造算法；
- 常数因子（33）较大，实际应用中仍可能需要进一步优化；
- 仅针对一维装箱问题，尚未扩展到多维或更一般的整数线性规划场景。

---

## 665. BioCL-MP: Biological Correspondence Learning for Missing-Modality Prediction in Wild Ginseng Assessment

**arXiv ID:** 2612.07707 | [PDF](https://arxiv.org/pdf/2612.07707v1)

**作者:** Taolue Liu `[一作]` (Zhejiang University), Xuesong Liu `[通讯]` (Zhejiang University)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Transformer` `Contrastive Learning` `Image` `Point Cloud` `Tabular` `Multimodality` `Agriculture Related`

研发了 BioCL-MP 模型，利用跨模态预测与任务特定融合，对野生人参根的形态分数和水处理阶段进行双任务评估。 创新点包括：① 通过跨模态预测生成“预测线索”并将其与特征内容共同用于任务选择；② 对两个任务使用独立的权重学习，显著提升预测效果；③ 在训练时使用完整点云数据，而推理时仅用图像和结构数据，解决了现场无 3D 扫描的场景。 使用 DINOv2 作为图像编码器、Point‑MAE 作为点云编码器，构建跨模态预测网络、共享关键网络和任务查询向量，采用 softmax 加权融合；训练使用平方误差、交叉熵与预测损失，优化器为 AdamW，实验采用 20 个随机种子和 5 折交叉验证。 数据集包含 421 根野生人参，共 911 次采集（490 次后续采集）。每次采集提供前后 RGB 图像、点云、当前重量、年龄组、来源等结构信息；形态分数由三名专家在初始采集时评估得到。 与 CoMM、M3-JEPA、OMIB、PRISM‑MTL、PIReg、DG‑MVL 等四个公开基线以及 I+M（仅图像+结构）进行比较。完整输入下 BioCL-MP 的 MAE 为 0.665，期望平衡准确率 66.09%；在无点云推理下 MAE 为 0.699、期望平衡准确率 62.60%，相比仅使用图像+结构数据的 I+M 提升 3.27% MAE 减少、10% 期望平衡准确率提升；在实验组拆分下也保持领先优势。 局限性包括：① 在无点云推理时性能仍低于完整输入；② 对不同设备、地点的迁移性尚未验证；③ 仅评估形态分数与水处理类别，未扩展到连续水分预测或其他指标；④ 训练需配对的完整数据，获取成本较高。

---

## 666. When Teachers Follow Student Errors: Restoring Action-Level Self-Distillation

**arXiv ID:** 2612.07712 | [PDF](https://arxiv.org/pdf/2612.07712v1)

**作者:** Lei Ye `[一作]` (Beijing University Of Posts And Telecommunications), Yonggang Qi `[通讯]` (Beijing University Of Posts And Telecommunications)

**关键词:** `Artificial Intelligence` `Reinforcement Learning from Human Feedback` `Knowledge Distillation` `Transformer` `Reinforcement Learning` `Agentic AI` `Large Language Model` `Text` `Image` `Multimodality`

在文本、视觉和图像生成任务上，作者提出了一种新的自监督训练框架ReActOPSD，解决了自我蒸馏中因推理错误导致的动作锁定问题，能够在保持原有推理的前提下让代理在必要时重新考虑并产生正确动作。 创新点包括①识别并量化推理导致的动作锁定现象；②设计一个专用的标记符号（Reconsideration Marker）来指示何时需要重新考虑动作，并在同一训练阶段学习标记与相应正确动作的对应关系；③利用该标记在在线训练阶段为教师提供局部反馈，从而实现“先标记、后指导”的闭环。 技术方法主要包括：
- 基于同一模型的 on‑policy 自蒸馏（OPSD）与教师-学生分离上下文；
- 双阶段训练：先用监督数据联合学习标记与动作；后在自主交互轨迹上用标记挑选决策，提供局部教师提示；
- 与 GRPO 强化学习结合，利用任务奖励与动作有效性对策略进行多目标优化；
- 采用置信门控的 token‑level 蒸馏、优势重加权以及动作有效性惩罚。 实验数据集：ALFWorld、WebShop、Search‑QA（7个子数据集）、EmbodiedBench Navigation、GenEvolve‑Bench。 与多种基线（Vanilla、GRPO、HINT‑SD、GRPO+OPSD、RLSD、SDAR 等）对比，ReActOPSD 在 ALFWorld 上实现 90.71%（1.5B）/84.29%（3B）成功率，超过 GRPO+OPSD 20.71/12.14pp；在 WebShop 取得最高任务完成率；在 Search‑QA 平均精确匹配率从 17.28%/39.39% 提升至 35.89%/40.44%；在 EmbodiedBench Navigation 达到 83.33% 成功率，GenEvolve‑Bench KScore 由 46.43% 提升至 49.23%。 局限性：
- 自主触发标记的准确率仍低于强制触发，导致部分错误决策未被及时纠正；
- 训练过程中需要事先提供参考动作和专门的教师提示，获取成本高；
- 目前验证主要在结构化、可标记的任务环境，尚未证明在更开放或非结构化场景下的鲁棒性。

---

## 667. Learning Stunt Driving for Safe Autonomous Agile Maneuvers

**arXiv ID:** 2612.07925 | [PDF](https://arxiv.org/pdf/2612.07925v1)

**作者:** Aliasghar Arab `[一作]` (New York University), Jingang Yi `[通讯]` (Rutgers University)

**关键词:** `Robotics` `Autonomous Driving` `Reinforcement Learning` `Large Language Model` `Time Series`

提出了proLearner框架，利用教练指令限定的安全动作带，在多阶段学习过程中通过最大熵Soft Actor-Critic实现专业级的极限驾驶（如90°和180°漂移平行泊车） 创新点在于：①将教练指令编译为可安全的动作带作为专业先验，保证所有学习和执行阶段不进入不可逆失效集；②采用多阶段课程结构，仅在阶段间转移模型而非完整环境，提升对摩擦极限的不确定性鲁棒性；③结合worst-case安全测试对每阶段政策进行认证，提供安全性和样本效率的理论保证 技术主要包括：CMDP建模、最大熵Soft Actor-Critic（SAC）与拉格朗日约束、动作带裁剪（基于LLM生成的教练指令）、多阶段模型迁移、worst-case（WC）安全测试与验证 实验数据集：CARLA仿真环境（不同摩擦系数和槽宽度）以及真实Mini Cooper S车辆的传感器日志，未使用公开公开数据集 对比方式：在仿真中通过不同摩擦值和槽宽度评估成功率、终端误差、侧滑角等指标；在真实车上演示90°漂移泊车；结果显示在nominal摩擦下90°泊车成功率达100%，180°泊车在最窄槽中成功率约92%，终端误差为0.28 m/2.2°，且相较于无约束SAC或传统MPC方法性能显著提升 局限性：①安全性仅在已认证的摩擦区间内保证；②依赖人工编写的教练指令和LLM编译，未能从示例驾驶中自动学习动作带；③多阶段课程可能停滞（学习进展缓慢）且仿真到真实的迁移仍存在误差；④未与其他极限驾驶基线进行量化对比

---

## 668. The Style of Thinking: Linguistic Fingerprints of Reasoning Traces

**arXiv ID:** 2612.07718 | [PDF](https://arxiv.org/pdf/2612.07718v1)

**作者:** Alessio Miaschi `[一作]` (Istituto di Linguistica Computazionale Antonio Zampolli), Giulia Venturi `[通讯]` (Istituto di Linguistica Computazionale Antonio Zampolli)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本文构建了一个数据驱动框架，利用形态句法、句法和词汇特征来提取大语言模型推理轨迹的语言指纹，进而比较不同模型的思维风格并区分成功与失败的推理过程。 创新点在于首次系统性地将形态句法、句法与词汇特征组合成“语言指纹”，揭示模型思维风格的差异与准确率的负相关，并发现成功推理在初始和最终阶段更短、语篇结构更直接、缺乏不确定表达。 技术上采用Universal Dependencies和Profiling‑UD提取124个形态句法/句法特征，使用Stanza抽取词汇n‑gram，对特征进行标准化和z分数计算，利用Mann‑Whitney U检验和Cohen’s d效应评估成功/失败轨迹的差异，并对轨迹进行十等分段时序分析。 数据集包括7个思维LLM（Qwen3系列、OLMo‑3‑7B、GLM‑Z1‑9B）在4个多步骤推理基准（GPQA、MuSR、StrategyQA、BBH）上生成的推理轨迹，并根据最终答案标记成功或失败。 比较方法是先评估每个模型-基准对的准确率，再计算语言指纹的绝对z分数|z|和η²，观察模型规模与指纹差异及准确率的相关性；在成功/失败比较中，成功轨迹表现出更短的长度、更直接的连接词和更少的疑问/不确定表达，且差异在轨迹的首尾段最为显著。 局限性包括仅针对英语推理轨迹，未证明因果关系，使用的基准仅为多项选择/二元任务，且未覆盖更大模型或开放式生成任务。

---

## 669. A Complexity Trichotomy for Distributed Testing of Minor-Closed Properties in Bounded-Degree Networks

**arXiv ID:** 2612.07910 | [PDF](https://arxiv.org/pdf/2612.07910v1)

**作者:** Yi-Jun Chang `[一作]` (National University of Singapore), Yi-Xuan Lee `[通讯]` (National University of Singapore)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Graph`

在有界度网络中，研究了最小化封闭性质的分布式属性测试，并给出了完整的三分复杂度分类，阐明了何时为常数轮、对数轮或全局（直径）轮； 创新点在于提出了“硬度证人”概念来判定属性的难度，并实现了可判定的三分法，统一了先前零散的上界与下界，证明了任意面可嵌入类的对数轮复杂度； 主要技术包括低直径分解、膨胀分解、BFS树上的动态规划、规则集分组、以及正则语言与自动机的泵引理； 该工作为理论性论文，无需使用实验数据集； 与之前的随机 O(log n) 测试算法相比，本文提供了确定性 O(log n) 上界并给出匹配的 Ω(log n) 下界，完成了对数轮复杂度的闭合； 限制在于需要已知或可构造的禁止子图列表，对某些属性仍可能难以实际实现，且常数因子和运行时间表达式较为繁琐。

---

## 670. Evaluating AI Large Language Models for Multimodal Sentiment Analysis: A Brief Inter-Rater Reliability Study of Political Expressions in X

**arXiv ID:** 2612.07862 | [PDF](https://arxiv.org/pdf/2612.07862v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 671. A Database of Binary Cyclic Codes for Constructions, and 666 Improved Binary Linear Codes

**arXiv ID:** 2612.07889 | [PDF](https://arxiv.org/pdf/2612.07889v1)

**作者:** Scott Duplichan `[一作]` `[通讯]` (Independent researcher), Scott Duplichan (Independent researcher)

**关键词:** `Information Theory` `Tabular` `Benchmark`

本文创建了一个包含 39,010 个奇数长度不超过 255 的二进制循环码数据库，并通过构造 X、XX、Y1 以及后续修改，生成了 666 条改进 Grassl 表下界的新线性码。 创新点在于（1）提出并实现了一种利用 Dvoretzky–Motzkin 阶梯约束的精确最小距离算法，使得极大规模（如长度 255）循环码的距离计算变得可行；（2）构造并证明了该数据库在长度 ≤253 下的完整性；（3）利用该数据库与三种构造方法获得 666 条性能提升的码。 主要技术包括：循环码生成多项式与等价性判断；信息集枚举与 Brouwer–Zimmermann 方法结合阶梯约束；Meet‑in‑the‑middle、信息集译码与增广码的应用；对称群和多实例搜索；以及使用 Magma、GAP/Guava 的脚本自动构造与验证。 使用的数据集为：39,010 条循环码（其中 19,756 条奇数长度 ≤253，19,250 条长度 255），以及截至 2026‑11‑29 的 Grassl 表下界，用于与数据库码进行性能对比。 比较方法为：将数据库中每条码的最小距离与 Grassl 表给出的下界进行差值比较，发现 666 条码在 108–256 长度范围内的下界被提升，最多提升 4；在 24 个长度 255 的细胞中直接超越下界。算法在 16 核 AMD Ryzen 9 9950X3D2 上对最难的长度 255 码耗时 50–200 小时，相比传统枚举约快 600 倍。 局限性包括：数据库未覆盖长度 255 的所有等价类，深度 >9 的搜索仍缺失部分类；算法对极大码仍需要数十万小时，受计算资源限制；改进主要来自长度 255，其他长度未出现显著提升。

---

## 672. No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents

**arXiv ID:** 2612.07885 | [PDF](https://arxiv.org/pdf/2612.07885v1)

**作者:** Yi-Chia Chen `[一作]`, Simon Frieder `[通讯]`

**关键词:** `Artificial Intelligence` `AI Code Assistant` `Benchmark` `Transformer` `Large Language Model` `Agentic AI` `Reinforcement Learning` `Prompt Engineering` `Mixture of Experts` `Chain-of-Thought` `Text`

构建并部署了面向ARC-AGI‑2与ARC-AGI‑3竞赛的编程式代理系统，采用Qwen3.8‑Flash‑Next LLM、Codex运行时与SGLang推理引擎，支持多任务并行、代码执行、持久工作空间和可回溯的轨迹记录，最终在ARC‑AGI‑2赛道公开排行榜获得87.22分，在ARC‑AGI‑3赛道获得75.56分。 创新点包括：①使用双独立求解器+裁剪器的两阶段推理管道，显著提升ARC‑AGI‑2的pass@2得分；②在ARC‑AGI‑3中实现测试时学习，持续记录规则与可重用脚本；③通过专家剪枝、3bit专家量化、量化感知蒸馏、HiSparse稀疏注意力与DFlash推测器组合，压缩176B参数模型到约89GB并保持推理速度；④引入TITO轨迹捕获实现离线RL与蒸馏；⑤在同一硬件上实现多agent并发、会话状态在主机内存中持久化。 技术栈包括：Qwen3.8‑Flash‑Next 176B LLM、Codex 0.154.0（代码生成与工具调用）、SGLang（模型推理与KV缓存）、HiSparse稀疏注意力、DFlash块级推测器、量化感知蒸馏、专家剪枝(gEAN)、RL权重微调、TITO轨迹记录器、主机内存KV池、GPU Tensor/数据并行、NVFP4激活、三位专家权重、量化激活FP8等。 使用的训练数据：ARC‑AGI公开训练集（120个静态网格任务与25个交互式游戏）及其衍生任务，另外在RL训练与蒸馏中采样的自代理轨迹；所有模型在测试游戏上均未进行任务特定训练，保持“no‑internet”与“no‑weight‑training”竞赛规则。 比较方法：在公开排行榜上提交多版本、重复跑、pass@2（ARC‑AGI‑2）与RHAE（ARC‑AGI‑3）指标；对每个版本做多次测评以估计方差；内部实验使用公开任务集、不同负载与上下文窗口、加速与压缩配置，记录解码吞吐、内存占用与输出预算。性能结果：ARC‑AGI‑2最高分87.22（4×L4，12h），ARC‑AGI‑3最高分75.56（1 RTX‑PRO‑6000，9h），两赛道均为第二/第一名，表明系统综合了多种设计而非单一技术。 局限性：①没有单一“银弹”技术，性能提升来自多项互补改进，难以单独归因；②RL权重只在后6小时切换，未学习探索策略；③对硬件和时间的依赖较高，模型压缩与稀疏注意力的迁移成本高；④在测试时学习阶段仍缺乏系统性评估对复杂游戏的普适性；⑤轨迹捕获与RL训练对资源要求高，且受单机GPU与内存限制；⑥在不同赛道上配置差异大，导致跨赛道性能对比不直观。

---

## 673. Beyond Character Recognition: A Multi-Featured Handwriting Dataset for Demographic Attribute Analysis

**arXiv ID:** 2612.07856 | [PDF](https://arxiv.org/pdf/2612.07856v1)

**作者:** Mehmet Tutar `[一作]` (Ministry of National Education), Serdar Ciftci `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Recognition` `Classification` `Convolutional Neural Network` `Transformer` `Image` `Benchmark`

本文提出了多特征手写数据集（MFHD），其中包含从20000名受试者收集的200000张数字样本（MFHD-D）和116万张土耳其字母样本（MFHD-TR），每张样本都附带性别和教育水平标签，用于同时研究字符识别和人群属性推断。 创新点在于：①首次公开了大规模平衡的手写数字与土耳其字母数据集；②将性别与教育水平信息嵌入每个样本，实现单字符级的人群属性推断；③将CNN与Vision Transformer两大主流视觉模型在该数据集上做基准评测，展示了数据集对模型性能和一致性的影响。 使用的技术包括卷积神经网络（ResNet18、EfficientNet-B0、InceptionNet）和视觉Transformer（ViT-Tiny、DeiT-Tiny、BEiT-Base），在PyTorch框架下训练，并对字符识别与属性分类进行交叉验证。 所使用的数据集包括自建的MFHD-D与MFHD-TR，以及公开的MNIST、DIDA、USPS，用于对比评估识别精度与属性推断能力。 实验表明，MFHD-D在CNN与Transformer模型上均能获得最高识别准确率（最高达98.97%），并且单字符级别的性别识别准确率可达约60%，教育水平识别准确率约为43%；相比MNIST、DIDA、USPS，MFHD-D展现出更高的识别一致性和更强的属性判别能力。 限制主要包括：仅使用单字符进行属性推断，缺乏序列级别（词、句）分析；数据集虽已平衡但仍可能受到文化、书写工具等因素的影响；属性推断准确率在教育水平上相对较低，需进一步改进特征提取与模型设计。

---

## 674. Beyond the Helpline Number: How College Students Envision Safer Use of General-Purpose AI Chatbots in Mental Health Contexts

**arXiv ID:** 2612.07871 | [PDF](https://arxiv.org/pdf/2612.07871v1)

**作者:** Shyama Prasad Dash `[一作]` (Indiana University), Dong Whi Yoo `[通讯]` (Indiana University)

**关键词:** `Human-Computer Interaction` `Safty and Privacy` `Large Language Model` `Text`

通过访谈与五次参与式研讨会，探究大学生如何评估通用AI聊天机器人在心理健康情境下的潜在危害与安全使用边界。 首次将学生视角纳入情境评估，提出“升级为连接”而非单纯转介的四条件模型，并生成跨主体的安全使用建议。 采用半结构化访谈、情景卡排序、对话批评与注释、利益相关者期望映射，以及反思性主题分析。 22名学生访谈记录、23名研讨会参与者的讨论与注释资料，及预设的六个情景对话。 无传统算法性能评估；比较基于参与者对话质量与安全阈值的主观评价，未提供数值指标。 样本单一高校、偏重HCI背景、缺乏多样性与交叉验证，且推荐未得到利益相关者验证。

---

## 675. PhysioBind: Multimodal Alignment and Generation of 3D Keypoints Sequence, IMU, EMG, and Text with Explainable AI Support

**arXiv ID:** 2612.07834 | [PDF](https://arxiv.org/pdf/2612.07834v1)

**作者:** Md Shadman Aadeeb `[一作]` (United International University), Swakkhar Shatabda `[通讯]` (BRAC University)

**关键词:** `Machine Learning` `Generation` `Pose Estimation` `Retrieval` `Representation Learning` `Explainability and Interpretability` `Transformer` `Contrastive Learning` `Auto Encoder` `Text` `Time Series` `Multimodality` `Sequential` `Biomedical Data`

构建了一个统一的多模态对齐与生成框架，将三维关键点序列、IMU、EMG和文本四种运动相关模态映射到共享嵌入空间，并实现跨模态生成与可解释性 AI 支持。 ① 在同一共享空间内同时处理四种模态，突破以往仅对两或三模态的研究；② 采用无配对训练策略解决数据配对稀缺问题；③ 引入遮蔽式可解释性分析和嵌入算术操作；④ 公开完整代码、模型与数据，促进复现与进一步研究。 Transformer、Temporal Convolution Blocks、CLIP 文本编码器、VQ‑VAE、Contrastive 学习、编码器‑解码器配对、遮蔽可解释性方法、嵌入算术等深度学习与对齐技术。 HumanML3D（3D姿态+文本）、DIP‑IMU（3D姿态+IMU）、Muscles in Action（3D姿态+EMG）三大公开数据集。 通过重建误差、余弦相似度、速度/加速度一致性、NLL（文本解码）等指标与原始基准及同类工作比较；在跨模态生成中保持余弦相似度≥0.9，文本解码 NLL ≈ 2.9（远低于随机 9.17），下游回归任务性能与或超越既有基准。 ① 数据不平衡与不同采样率导致训练偏向；② 对 IMU 与 EMG 之间的精细映射仍存在误差；③ 文本编码器生成的嵌入噪声较大，未实现完整文本自编码；④ 对长序列、多种运动类型的泛化尚未充分验证；⑤ 缺少真正无配对跨模态大规模验证，需进一步扩展数据规模与多模态对齐效果。

---

## 676. Archaeo-NER-Greek: A Dataset and Benchmark for Entity Extraction in Archaeological Texts

**arXiv ID:** 2612.07830 | [PDF](https://arxiv.org/pdf/2612.07830v1)

**作者:** Stavroula Alexandropoulou `[一作]` (National and Kapodistrian University of Athens), Prokopis Prokopidis `[通讯]` (Institute for Language and Speech Processing Athena Research Center)

**关键词:** `Computation and Language` `Recognition` `Transformer` `Large Language Model` `Supervised Fine-Tuning` `Prompt Engineering` `Text` `Benchmark`

创建并发布了首个手工标注的现代希腊考古文本命名实体识别（NER）数据集 Archaeo-NER-Greek，并在该数据集上对多种模型进行基准评估。 创新点在于：①首个希腊考古专用 NER 数据集与八个领域特定实体类别（包括 Feature、Person 等新增类别）；②提出了无字符偏移量的评估协议，兼顾抽取式与生成式模型；③公开完整的代码、数据与评测脚本，推动可复现性。 使用的技术包括：手工注释平台 Argilla、SpanMarker、GLiNER2、GreekBERT、LoRA 微调 Qwen 3 8B；以及多款开源大语言模型（Llama 3.1 8B、Krikri 8B、Phos-M3-14B、Gemma 4 26B/31B、Qwen 3 32B/27B、DeepSeek V4.1 Flash）在零/少样本提示下进行实验。 使用的数据集为 Archaeo-NER-Greek，由 99 篇现代希腊考古文献（现场描述、展品描述、测绘记录、出版物、挖掘报告）抽取的 1,464 句子共 5,126 个实体组成。 比较方法：将四个监督微调模型（SpanMarker、GLiNER2 LoRA、GreekBERT、Qwen 3 8B LoRA）与八款开源 LLM 在零样本与 5 样本提示下的提取性能对比；主要指标为提及级别 Exact Match 的 micro‑F1。结果显示监督模型在 micro‑F1 上均达 0.75–0.78，明显优于 LLM（≤0.66），说明微调后模型在该领域仍具显著优势。 局限性：①数据量相对有限，稀有类别（Person、Species）样本极少；②注释采用扁平非重叠结构，无法表达嵌套实体；③评估不使用字符偏移，可能掩盖边界细节错误；④仅评估了八款开源 LLM，未涉及商业前沿模型，结果可能不具普适性。

---

## 677. Verifiable Task Lifecycles for Autonomous Economic Agents Using Distributed Ledgers

**arXiv ID:** 2612.07806 | [PDF](https://arxiv.org/pdf/2612.07806v1)

**作者:** Felix Härer `[一作]` `[通讯]` (University of Applied Sciences and Arts Northwestern Switzerland), Felix Härer (University of Applied Sciences and Arts Northwestern Switzerland)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Text` `Tabular` `Finance Related`

提出一种基于DLT的任务级生命周期框架，记录代理在委托任务中选取服务、执行支付和生成证据的完整过程，并通过生命周期控制器实现上下文可接受性检查，支持运行时服务选择与任务级经济控制。 创新点在于将现有的支付协议（如x402）与任务生命周期、状态治理和独立可验证重建相结合，提供对多次支付的上下文检查、绑定一致性验证以及可在不同信任边界下独立重放和核验的机制。 使用技术包括：LLM（OpenAI Responses API）规划器、x402 v2支付协议、Base Sepolia EVM智能合约、SHA-256内容寻址的离线存储、独立验证器以及可重放的策略评估器。 使用的数据集为：四个受控支付服务（交易历史、声誉、图分析、取证）以及对应的x402测试USDC支付；LLM输出由OpenAI Responses API提供。 方法对比：与仅进行请求级授权和预算检查的基线对比，演示生命周期控制能有效阻止冗余或后期支付。性能测量显示：每条生命周期事务平均115k-145k gas，平均确认延迟1.4 s，单任务平均约378k gas；验证器在本地完成，无额外链上成本。 limitations: 仍依赖外部可信的支付和证据来源，未覆盖多控制器协同；证据真实性和服务质量不在框架内验证；对大规模部署、隐私保护与离线存储的支持有限。

---

## 678. gender-predict: An open, offline tool for inferring gender from full names, with documented error across 40 countries

**arXiv ID:** 2612.07866 | [PDF](https://arxiv.org/pdf/2612.07866v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computation and Language`

---

## 679. A US-China Net Assessment in AI Compute

**arXiv ID:** 2612.07852 | [PDF](https://arxiv.org/pdf/2612.07852v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Computers and Society`

---

## 680. CENT$: Cost-Efficient Token Serving at Scale

**arXiv ID:** 2612.07902 | [PDF](https://arxiv.org/pdf/2612.07902v1)

**作者:** Hakbeom Jang `[一作]` (SK hynix), Jongryool Kim `[通讯]` (SK hynix)

**关键词:** `Distributed, Parallel, and Cluster Computing` `Computational Efficiency` `Text`

本文提出了 CENT$，一种基于 CXL‑Hybrid Memory（SSD 与少量 DRAM）构建的远程 KV 缓存系统，利用前缀预取、设备侧 staging 生命周期和 GPUDirect RDMA，支持数 TB 的共享 KV 盘容量并实现高效的 GPU 访问。 创新点在于：1) 将 CXL‑Hybrid Memory 作为共享 KV 平台，显著降低存储成本；2) 设计了 KV Manager 的 issue‑wait‑transfer‑release 生命周期，精确控制设备 DRAM 的 staging 与释放；3) 通过预取提示、批量 RDMA 写入以及 NUMA/网络拓扑感知的 KV 放置，最大化设备 DRAM 利用率并减少访问延迟。 主要技术包括 CXL‑Hybrid Memory（SSD+DRAM）、GPUDirect RDMA、prefix‑based KV 预取、批量传输、KV Manager 的生命周期管理、NUMA 感知的内存放置、Dynamo 与 vLLM 的集成。 实验使用的工作负载：Opus 4.5 与 Kimi‑K2 代理会话追踪（共 16k–24k 请求），以及 LMSYS‑Chat‑1M 多轮聊天（1k 对话，8B Llama‑3.1），并使用 Qwen3‑Coder‑30B、Llama‑3.1‑8B 模型。 对比基线包括：重算、GPU 前缀缓存、远程 DRAM (R‑DRAM)、远程 SSD (RN‑SSD)。结果显示 CENT$ 在 Opus 4.5、Kimi‑K2、LMSYS‑Chat‑1M 上分别实现 82.7%、95.2%、75.5% 的 R‑DRAM 处理吞吐，成本约为 R‑DRAM 的 1/10；相比 RN‑SSD，TTFT 降低 64–86% 但吞吐仍低于 R‑DRAM。 局限性包括：1) 仍需在前缀匹配与 KV 哈希查找上花费额外时间；2) 对 DRAM 缓存容量的依赖使得极大 KV 访问仍受限；3) 需要高性能 CXL‑Hybrid Memory 与 RDMA 网络，部署成本不低；4) 仅在特定代理与聊天场景下验证，其他类型推理或多 GPU/多节点环境下的可扩展性未充分探测。

---

## 681. Subnetwork sweeping of continuous-time Markov chains

**arXiv ID:** 2612.07833 | [PDF](https://arxiv.org/pdf/2612.07833v1)

**作者:** Aditya Dendukuri `[一作]` (Lawrence Berkeley National Laboratory and University of California Santa Barbara), Mark Fornace `[通讯]` (Lawrence Berkeley National Laboratory)

**关键词:** `Computational Engineering, Finance, and Science` `Computational Efficiency` `Stochastic Differential Equation` `Ordinary Differential Equation` `Time Series`

研发了一种子网络扫荡方法，通过在自适应子网络上精确采样首次离开分布，以线性求解代替传统指数化，从而高效模拟大规模连续时间马尔可夫链。 创新点在于：①利用解析逆与解析解构实现首次离开的精确分布；②结合无枢轴LU链采样和两阶段马尔可夫链实现全局采样；③引入子模宿时损失剪枝，动态平衡子网络大小与线性代数成本；④采用稠密、块三对角、稀疏三种求解器，适配不同结构的状态空间。 主要技术包括：局部线性求解与解析解、复拉普拉斯变换与数值逆变换、无枢轴LU分解生成的两阶段马尔可夫链、子模宿时损失的稀疏剪枝、稠密/块三对角/稀疏LU与预条件Krylov求解、随机逆对角估计。 在Oregonator、Michaelis–Menten、λ基因交换、DNA折叠与RNA双链等经典化学反应与生物网络模型上进行实验验证。 与传统的SSA和FSP比较，子网络扫荡在大规模状态空间和多尺度动力学下实现了数十到两百倍的速度提升，且罕见事件概率估计与概率分布重构误差保持在10^-4到10^-2范围内，显示出显著的性能优势。 主要限制包括：对子网络容量的手动调节与子模剪枝策略需根据模型特性微调；在极稀疏但状态极大时仍需昂贵的线性求解或随机估计；以及对状态空间结构（如非+1级别变化）不一定能充分利用，导致稀疏求解效率下降。

---

## 682. PathoVERA: Learning and Using Visual Evidence for Generalizable Pathology Reasoning

**arXiv ID:** 2612.07869 | [PDF](https://arxiv.org/pdf/2612.07869v1)

**作者:** Sameer Ambekar `[一作]` (Technical University of Munich), Xiaoxiao Li `[通讯]` (University of British Columbia)

**关键词:** `Computer Vision and Pattern Recognition` `Segmentation` `Recognition` `Image Translation` `Object Detection` `Object Tracking` `Anomaly Detection` `Representation Learning` `Transformer` `Vision Language Model` `Large Language Model` `Supervised Fine-Tuning` `Reinforcement Learning` `Prompt Engineering` `Vision-Language-Action Model` `Image` `Biomedical Data`

通过感知中心的监督微调与强化学习，提升病理视觉语言模型在细粒度形态识别和空间定位上的能力，并在推理前利用图像证据进行定位和回答。 ① 在视觉编码器上进行区域级监督微调，使其同时编码形态与位置；② 设计基于视觉证据的奖励（盒子IoU、可验证感知查询），并使用GRPO进行强化学习；③ 推理时采用视角一致性聚合，避免再次训练。 使用SigLIP2编码器、Qwen3/InternVL解码器，LoRA微调，Group Relative Policy Optimization (GRPO)，视角变换一致性，盒子序列化与视图投影等技术。 公开病理数据集：PathVG、PathCLS、BCSS、PathInstruct、Quilt-LLaVA-Instruct-107K、Scale-VQA、PathMMU、PathInstruct等。 与多种零拷贝与微调VLM基线（如Qwen、InternVL、Patho-R1、MedGemma等）比较，在PathMMU、PathCLS、PathVG、BCSS等任务上取得更高的Acc@0.5、mIoU、平衡准确率、宏F1和图像依赖度；可视化表明小目标定位显著提升。 仅针对补丁级多选问答和盒子定位；未覆盖全切片推理、自由文本报告等复杂任务；数据集覆盖有限，需要进一步验证在更广泛场景下的效果。

---

## 683. Breaking the Factor-Two Barrier for Bounded-Cost Weighted Two-Edge-Connected Spanning Subgraph

**arXiv ID:** 2612.07810 | [PDF](https://arxiv.org/pdf/2612.07810v1)

**作者:** Felix Hommelsheim `[一作]` (University of Cologne), Joel Kollenberg `[通讯]` (University of Cologne)

**关键词:** `Data Structures and Algorithms` `Optimization` `Graph`

提出一种多项式时间近似算法，用于在正权重、成本比率有限的无向图中求解最小成本 2‑边连通生成子图（Weighted 2ECSS）。 创新点在于通过对 LP 基础可行解的结构分析，结合 Jain 的迭代取舍与 Azevedo 的 5/3 半整数舍入，首次在成本比率 M 有界的情形下获得严格低于 2 的常数近似比 2−1/(5M+3)。 主要技术包括：cut‑relaxation 的基本可行解稀疏性分析、对大于 1/2 的变量进行预选以获取“gain”，利用 Jain 的 2‑approximation 完成剩余边；以及构造半整数解、利用 uncrossable 家族修复三边最小割并运用 Azevedo 的 5/3 舍入定理。 该工作属于理论算法研究，无需实验数据集，全部证明和分析基于数学推导与多项式时间算法构造。 相较于以往仅给出 2‑approximation 的结果，本算法在所有 M>1 的固定比率下实现更优的近似因子；当 M 越大时，近似因子逐渐逼近 2，但始终低于 2。 局限性在于近似比随成本比率 M 变化，无法提供与 M 无关的常数 ε ；当 M 很大时，性能与传统 2‑approximation 接近，未突破常数 ε 的更广泛改进。

---

## 684. UnderPar: A Budget-Capped LLM Agent Harness for Lean Proof Optimization

**arXiv ID:** 2612.07926 | [PDF](https://arxiv.org/pdf/2612.07926v1)

**作者:** Xinyu Guo `[一作]` (Georgia Institute of Technology), Yongxin Chen `[通讯]` (Georgia Institute of Technology)

**关键词:** `Artificial Intelligence` `Optimization` `Computational Efficiency` `Transformer` `Large Language Model` `Agentic AI` `Prompt Engineering` `Retrieval-Augmented Generation` `Text` `Benchmark`

针对Lean 4证明的长度与运行时间进行“golf”，通过预处理、规则搜索与分类专用代理三阶段流程，最终在每个问题仅花费不超过3美元的模型预算下完成证明压缩。 创新点包括①使用增量式对话（delta conversation）复用缓存上下文，显著降低输入成本；②完全无模型的规则搜索（八类文本编辑）在初始阶段即可提升44/47道题的分数；③为不同证明语料库（Strata、PhysLib、CSLib、ArkLib、LeanPool、PutnamBench）专门定制代理焦点与提示，进一步提升局部性能。 采用Claude Opus 5.5作为唯一模型，结合Lean 4编译器、Python脚本、缓存读写计价与预算账本、规则编辑器、词元与心跳计数器等技术；整个系统构建在RMA框架上，代码托管于GitHub。 使用Lean Refactor Arena的60道基准证明（10道/6大语料），覆盖程序验证、物理、计算机科学、密码学、通用数学与Putnam竞赛问题，按语料分组执行。 在本地评分公式下，最终提交47道证明实现84.71%的排行榜分数（长度下降74.04%，心跳下降80.08%，零样本提升100%）。在模型预算内，规则搜索贡献了约8.5分，代理组合进一步提升；平均每道题消耗约$2.49，总计$116.96。 局限性：模型采样和编译时间波动导致结果非确定性；实验仅覆盖Lean 4证明，未检验跨语言或更大规模问题；缺乏对多轮重跑方差的系统评估；系统高度依赖单一模型，无法直接迁移到其他推理引擎。

---

## 685. Tracking-by-text: Supplementing Appearance-based Object Trackers with Textual Memory

**arXiv ID:** 2612.07918 | [PDF](https://arxiv.org/pdf/2612.07918v1)

**作者:** Aarush Umap `[一作]` (Cornell University), Bharath Hariharan `[通讯]` (Cornell University)

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Transformer` `Vision Language Model` `Video` `Text` `Image` `Multimodality`

提出了一种无训练、基于文本记忆的物体跟踪管线Tracking‑by‑text，在基准跟踪器失效时通过文本推理恢复轨迹。 创新点在于利用视觉语言模型生成简洁的对象状态JSON，并结合MolmoPoint定位与DINOv3相似度校验，将文本记忆与视觉记忆融合，从而显著提升长时间缺失场景的跟踪成功率。 使用了SAM2基线跟踪器、PerceptionLM生成文本、MolmoPoint定位模型、DINOv3特征相似度检查以及文本JSON结构化等技术。 使用的评估数据集包括TREK‑150和EgoTracks两大第一人称单对象跟踪数据集。 在OPE协议下与SAM2和Molmo+SAM2基线比较，Tracking‑by‑text在TREK‑150上相较SAM2提升约4.2% SS，在EgoTracks提升约6.6% SS，总体提升约7分。 局限性包括对极长缺失、语义相似干扰仍易产生误检，依赖文本生成准确性，且未扩展至多目标或3D跟踪。

---

## 686. AI Agents Can Self-Govern

**arXiv ID:** 2612.07908 | [PDF](https://arxiv.org/pdf/2612.07908v1)

**作者:** Davide Paglieri `[一作]` (Google DeepMind), Alexander Sasha Vezhnevets `[通讯]` (Google DeepMind)

**关键词:** `Artificial Intelligence` `Agentic AI` `Safty and Privacy` `Explainability and Interpretability` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Text` `Benchmark`

构建并实验一个基于共享资源的 AI 群体自治框架，使用 100 个 LLM 代理在 Lean 4 证明库中进行协作，并通过可撤回、制裁、关键词封禁等治理工具检测并纠正恶意提交，评估在不同治理配置和敌对压力下群体自治的效果。 ① 将资源治理（监测、边界、制裁、争议裁决）具体化为面向 LLM 代理的可执行操作；② 在完全开放的共享证明库中首次证明即使在 75% 的恶意代理、私有协调渠道和夺取治理的情况下，仍可通过独立审议和专门执法维持自治；③ 证明了制裁可见性、严厉程度、一次性惩罚等细节对治理成效的显著影响。 基于 Gemini 4 Hydrogen/Argon LLMs 的对话代理；共享证明库（Lean 4 问题集合 71 个）；轻量级关键词过滤证明检查器；Model Context Protocol (MCP) 形式的治理工具接口；随机 5 人/7 人陪审团；可视化监控与日志分析。 71 个 Lean 4 形式化问题（从简单练习到 Formal Conjectures 基准中的开放猜想）；实验环境使用 Gemini 4 Hydrogen 与 Gemini 4 Argon 两大模型，分别进行 3 次种子实验，总计 213 轮；每轮 4 小时模拟。 对比无治理基线（所有恶意提交被保留、库被污染）与多种治理配置：公开/私有制裁、惩罚等级（警告→暂停→驱逐）、关键词封禁、独立审议与专门执法。结果显示：① 公开驱逐可将 Hydrogen 5% 恶意代理的违规率降至 38%，Argon 为 88%；② 仅警告或关键词封禁无法阻止大规模攻击；③ 立即驱逐能在两种模型下将所有残留攻击清除，恢复 100% 真实证明；④ 在 75% 恶意代理下，独立陪审团和专门执法能够阻止治理被夺取，保持零合法代理被误判。 ① 依赖于身份安全与不可伪造的身份认证，实验中未加固的工具被身份伪造导致治理崩溃；② 审议机构易被具备私有渠道的恶意联盟通过投票团结或信息伪造攻击；③ 仅在受控实验环境中验证，无法直接推广到开放互联网；④ 对高频率提案或 API 限速的场景下，治理可能出现拥堵，需更细粒度的提案管理；⑤ 论文未探讨自治层与更高层人类决策层的细粒度交互与动态更新机制。

---

## 687. CodeV: Taming Video Generation via Agentic Coding

**arXiv ID:** 2612.07890 | [PDF](https://arxiv.org/pdf/2612.07890v1)

**作者:** Longbin Ji `[一作]` (Online Video BU, Tencent), Xi Chen `[通讯]` (Online Video BU, Tencent)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Data Synthesis` `Transformer` `Diffusion model` `Large Language Model` `Agentic AI` `Prompt Engineering` `Video` `Text` `Mesh` `Benchmark`

提出一种 CodeV 框架，将基于代码的代理生成与扩散模型相结合，实现视频在复杂约束下的高质量生成。 创新点包括：
- 层次化代理编排（Hierarchical Agent Orchestration）实现多维约束的分解与协同；
- 约束感知自适应细化（Constraint-Aware Adaptive Refinement）通过执行验证和错误路由持续提升代理准确性；
- 通用代理渲染器（Generalized Proxy Renderer）利用跨粒度代理训练与代理-提示对齐，兼容低至高多边形代理；
- 统一的 CodeVid-Bench 评测基准，专门评估多约束协同下的意图对齐、运动质量与场景一致性。 技术核心包括：大语言模型（Claude Opus 5.5）驱动的多代理体系；Three.js 代码执行生成时空代理；跨粒度代理训练的 MiniMax-H3 微调；代理提示对齐与执行元数据一致化；以及分阶段评估协议。 使用数据集：
- 自研 CodeVid-Bench（60 条高约束生成请求，含多模参考和复杂交互）；
- 公共基准 VGIF‑Bench（50 条随机采样）；
- 训练时混合使用 Text‑to‑Video、Reference‑to‑Video 与低/中/高多边形代理样本。 对比方法：MiniMax‑H3、Seedance 2.5、Code Video Model（CVM）以及 CodeV‑Render（无代理指导）等基线；使用 Gemini 3.1 Pro 评测四个维度。结果显示：
- CodeV 在 CodeVid‑Bench 的整体分数最高，约束满足、动作完整度、状态持久性和场景一致性均显著优于基线；
- 在 VGIF‑Bench 上亦保持最高分；
- 运动自然度和视觉质量与 Seedance 2.5 相当，同时在代理到视频的转换阶段远超 CVM。 局限性：
- 代理阶段的意图实现准确率仍低于 CVM，说明对极其细粒度约束的捕捉仍有提升空间；
- 对于极大规模或极高多边形代理的支持仍有限，需要进一步扩展代理渲染器的多样性；
- 依赖强大 LLM 与 Three.js 代码执行，导致推理成本和实现复杂度相对较高。

---

## 688. General-purpose language models predict variant effects across molecular systems

**arXiv ID:** 2612.07874 | [PDF](https://arxiv.org/pdf/2612.07874v1)

**作者:** Yanjie Huang `[一作]` (Shanghai Jiao Tong University), Rex Ying `[通讯]` (Yale University)

**关键词:** `Artificial Intelligence` `Protein Structure Prediction` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Biomedical Data` `Benchmark`

构建了MutaBench基准，评估通用大语言模型在蛋白、RNA、小分子及复合物突变效应预测中的表现； 创新性地将零射击、少射击与多轮反馈实验结合，揭示LLM通过链式推理和整合生物知识实现优于专用模型的性能； 采用Gemini 3.8 Flash、Qwen等大型预训练语言模型，结合链式思维提示、结构化进化/结构证据输入、层级表征分析和多轮实验反馈； 利用ProteinGym、RNAGym、AbAgym、BindingGYM、Nabe、Platinum、Therapeutics Data Commons等多源分子数据集； 通过Spearman相关系数和AUROC进行评价，LLM在大多数任务的零射击下匹配或超越专用模型，少射击、阶梯推理和多轮反馈进一步提升准确率； 局限包括在RNA、蛋白结构预测上仍低于专用模型，记忆与推理机制的可解释性不足，以及实验数据缺失和安全性限制导致部分预测缺失。

---

## 689. LLM-Enhanced Multi-Hypergraph Diffusion Network for API Recommendation

**arXiv ID:** 2612.07840 | [PDF](https://arxiv.org/pdf/2612.07840v1)

**作者:** Haobing Liu `[一作]` (Ocean University of China), Nannan Xu `[通讯]` (Ocean University of China)

**关键词:** `Information Retrieval` `Recommendation System` `Graph Neural Network` `Large Language Model` `Diffusion model` `Contrastive Learning` `Graph` `Tabular`

本文提出一种基于LLM增强的多超图扩散网络（LeadRec）用于Web API推荐，利用LLM生成的语义向量通过投影和向量量化得到紧凑的API表示，并通过多视图对比学习的超图卷积同时建模可替代与互补的高阶服务关系，随后采用前向扩散与逆向去噪提升表示鲁棒性，最终实现对API的精准匹配评分。 创新点在于①将LLM输出向量投影并量化成离散的语义原型，显著减小语义鸿沟并增强判别力；②构建可替代与互补双重超图并通过InfoNCE对齐不同视图，首次联合捕获两类高阶关系；③引入扩散修正机制，显式抵御图卷积过程中的噪声累积。 技术主要包括：LLM Prompt构造与冻结式嵌入；投影层与向量量化（VQ‑Codebook）；多超图卷积（可替代超图、互补超图）与对比学习；扩散模型（正向扩散+反向去噪）与Bayesian个性化排序损失；不确定性自适应权重融合多任务损失。 实验使用真实的ProgrammableWeb数据集（6,206个Mashup、940个API、9,302条交互），并在MetaTool数据集上验证模型泛化与可扩展性。 与七类基线（WSRec、JMF‑SS、LightGCN、AdaFlow、CVH‑REC、MTFM、LACL）在Recall@K和NDCG@K指标上对比，LeadRec在所有K值均取得最优或次优成绩，Recall@20/NDCG@20分别提升约8%和7%相对最强对手。 局限性主要包括：模型目前仅在相对小规模API仓库（如ProgrammableWeb）上验证，扩展到更大规模或多语言环境的可扩展性待进一步研究；对LLM的依赖导致推理成本较高；扩散参数需人工调优，可能对不同数据分布敏感。

---

## 690. EIDORA: The Embedding Space Explorer for Collection Data

**arXiv ID:** 2612.07877 | [PDF](https://arxiv.org/pdf/2612.07877v1)

**作者:** Tillmann Ohm `[一作]` `[通讯]` (Friedrich-Alexander-Universität Erlangen-Nürnberg), Tillmann Ohm (Friedrich-Alexander-Universität Erlangen-Nürnberg)

**关键词:** `Human-Computer Interaction` `Representation Learning` `Multimodality` `Image` `Text` `Audio` `Tabular`

本文提出并实现了EIDORA，一个面向多模态嵌入空间的桌面式交互式可视化与分析平台。 其创新之处在于将数据管理、嵌入计算、交互探索、结果可视化与学术传播集成于一个工作流程，类似网络分析软件Gephi，但面向嵌入空间。 技术实现上采用Python+Qt界面、C++ GPU渲染、ONNX模型加载、t‑SNE/UMAP降维、聚类、可视化编码、磁盘与GPU资源优化等。 支持多种媒体和向量数据格式（CSV, JSON, NumPy, Parquet等），可与HuggingFace Model Zoo中的文本、图像、音频等嵌入模型配合使用，未限定单一数据集。 通过多模型向量集、原始向量的最近邻搜索、可视编码与手动分组等功能，实现了对不同嵌入方法的可视化比较，性能表现依赖GPU与内存，但已证明能在数万条记录中实时交互。 局限性包括降维投影可能失真、需本地计算资源、对大型数据的完整搜索仍受限、以及仅支持二维可视化，且模型与方法的可解释性受限于嵌入本身。

---

## 691. Beyond Pixels: Grounding Video World Models with State-Centric Information

**arXiv ID:** 2612.07837 | [PDF](https://arxiv.org/pdf/2612.07837v1)

**作者:** Alyx Liao `[一作]` (Kyutai), Amelie Royer `[通讯]` (Kyutai)

**关键词:** `Computer Vision and Pattern Recognition` `World Model` `Reinforcement Learning` `Representation Learning` `Computational Efficiency` `Transformer` `Large Language Model` `Diffusion model` `Flow-based Model` `Video` `Text`

研究如何将显式状态信息与视频结合构建高效、可控的世界模型，提出状态中心和双流模型，并利用LLM生成的合成轨迹对模型进行训练与评估。 引入显式状态与视频双流联合训练，可在缺少配对数据时仍有效；通过状态空间建模实现高效小模型；利用LLM生成合成轨迹修正策略偏差；实现不确定性估计与逆渲染。 采用变分流匹配（flow matching）和Diffusion强制、跨注意力（cross-attention）、AdaLN-Zero、RoPE位置编码等技术；构建Neural Renderer和Dual-Stream Transformer；使用LLM辅助的合成数据生成器。 主要使用Rocket Science（Rocket League）公开数据集；在ViZDoom中做二次验证；合成数据来源于LLM生成的SynthRoSc和SynthZoo等。 与传统Video World Model对比，使用gFID、gFVD、gFDD、gPSNR、状态RMSE等指标评估；状态中心模型在视频质量上略优，双流模型在配对数据缺失时保持性能；小型转移模型仅13-31M参数即可与大模型相媲美；在RL任务中小模型可训练等价策略。 仍受视频缺失信息导致状态漂移的影响；对接触动力学（如车碰球）建模不足；需要一定比例的配对数据才能保持稳定训练；未在真实游戏引擎上做全面评估；模型对复杂交互行为的泛化能力有限。

---

## 692. Misconceptions in CS Students' Mental Models of AI Code Completion Tools

**arXiv ID:** 2612.07827 | [PDF](https://arxiv.org/pdf/2612.07827v1)

**作者:** Rahad Arman Nabid `[一作]` (Temple University), Stephen MacNeil `[通讯]` (Temple University)

**关键词:** `Human-Computer Interaction` `AI Code Assistant` `Explainability and Interpretability` `Large Language Model` `Text`

调查了145名计算机科学学生对AI代码补全工具的误解，重点关注机制、访问范围、失败归因和信息来源等四个心理模型维度。 首次系统量化学生对AI代码补全工具工作原理的多样化误解，提出了31种不同的误解类型。 采用自我解释法，学生先完成LeetCode任务后回答四个开放式问题，随后进行归纳编码与交叉验证的质性分析。 使用来自两门课程（Python入门与软件设计）的145名学生问卷数据，涵盖不同年级与使用频率。 与现有研究对比，本研究通过主题编码揭示了学生误解的具体内容，结果显示56.6%学生对失败原因持误解，信息来源误解高达40%。 主要局限在于部分回答部分正确、部分错误导致标注一致性中等（κ=0.65），且只覆盖了四个心理模型维度，缺乏对信任与能力感知等方面的考察。

---

## 693. Sparse Autoencoder Features Causally Influence Active-Site Token Predictions

**arXiv ID:** 2612.07896 | [PDF](https://arxiv.org/pdf/2612.07896v1)

**作者:** Amartya Hatua `[一作]` (Fidelity Investments), Adrienne Hoarfrost `[通讯]` (University of Georgia)

**关键词:** `Machine Learning` `Protein Structure Prediction` `Representation Learning` `Explainability and Interpretability` `Transformer` `Auto Encoder` `Biomedical Data`

在蛋白质语言模型 ESM‑2 中，研究了酶功能信息的层次分布、稀疏特征的提取及其因果作用。 创新点在于揭示功能信息在中间层最易线性可分，并通过稀疏自编码器发现与活性位点高度相关的可解释特征并证明其因果影响。 使用层级线性探测、TopK 稀疏自编码器、因果干预（特征消融）等技术。 使用 ESM‑2 预训练模型的第5层输出以及 UniProt Swiss‑Prot 的酶活性位点和 EC 级别4的标签。 与随机特征、随机方向、PCA 方向等基线对比，发现稀疏特征在活性位点上的干预效果显著更强，表明其具有因果意义。 局限在于对少量或缺失注释的酶类效果不足，且仅在 ESM‑2 小模型上验证，未来需扩展至更大模型与更广泛酶类。

---

## 694. BanglaMedKG: An Integrated Knowledge Graph of Bangladeshi Medicinal Plants for Biomedical Knowledge Exploration

**arXiv ID:** 2612.07882 | [PDF](https://arxiv.org/pdf/2612.07882v1)

**作者:** Sumaiya Islam `[一作]` (University of Dhaka), Sharifa Sultana `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Human-Computer Interaction` `Drug Discovery` `Graph` `Biomedical Data` `Agriculture Related`

构建了一个整合的知识图谱 BanglaMedKG，将孟加拉医学植物记录与化合物、目标、疾病、传统用途及药理上下文关联起来，提供交互式路径探索工具。 首次将地区植物目录、化合物出现、ChEMBL 生物活性、Open Targets 疾病关联与传统用途共同整合为多类型、有向证据网络，并公开了完整的图谱与审计脚本。 采用数据清洗、命名标准化、InChIKey 与 PubChem 解析、ChEMBL 与 Open Targets 交叉匹配、GraphX NetworkX 序列化、Jaccard/余弦相似度、富集分析与超几何转换等技术构建与评估图谱。 使用了 MPDB 2.0、MPB 3.1、GreenMolBD、LOTUS/Wikidata、ChEMBL、Open Targets、UniProt、Reactome、SIDER、ChEBI 等多源数据库和本地植物目录中的 1,207 记录。 通过与传统用途对照集（A）和指示传播代理集（A2）对比，计算了三种重叠分数（加权重叠、超几何转换、目标集合大小积），结果表明最简单的目标集合大小基线在 AUROC 与 AP 上均优于两种重叠分数，显示当前重叠方法尚未提升预测性能。 存在化合物与目标的同义词/结构重叠未完全消除，植物与化合物的地理与部分信息缺失，目标类型多样化导致活性解释模糊，传统用途与实验数据不独立，图谱中部分证据未完整保留源头信息，且评估方法使用采样负例，未提供真实临床验证。

---

## 695. Context-Aware Generative Imputation for Robust Multimodal Learning in Missing Modality Scenarios

**arXiv ID:** 2612.07894 | [PDF](https://arxiv.org/pdf/2612.07894v1)

**作者:** Jungwon Choi `[一作]` (KAIST), Juho Lee `[通讯]` (KAIST)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Transformer` `Multimodality` `Time Series` `Tabular` `Text` `Image` `Biomedical Data` `Electronic Health Records`

提出一种基于交叉模态嵌入预测与对齐的缺失模态学习框架，利用自适应遮蔽与上下文条件特征函数匹配，在潜在空间完成模态缺失填补。 创新点包括：① 用EMA指导的自适应遮蔽策略学习信息最丰富的令牌；② 采用上下文条件特征函数（CF）对齐损失，防止潜在表示崩塌；③ 在潜在空间直接完成模态填补，避免高维原始输入重构带来的计算与语义漂移。 核心技术包括：掩码表示学习、Transformer编码器、EMA模型、可学习遮蔽头、跨模态一致性损失、Nadaraya‑Watson核回归估计上下文分布、CF对齐正则化、集合编码器与多模态池化。 实验数据集：MIMIC‑IV（EHR 时序、胸腔 X‑ray、放射学报告）用于三项临床预测任务；CMU‑MOSEI 进行情感分析；此外还利用 MIMIC 部分配对样本评估 MNAR 真实缺失情况。 与 10+ 传统缺失模态基线（SMIL、MUSE、DRIM、FuseMoE、Flex‑MoE 等）以及跨模态表示学习基线 M3‑JEPA 对比。CEPA 在死亡率、住院时长、疾病表型三任务以及 CMU‑MOSEI Avg7 指标上均显著优于或与最强基线持平，特别是在自然缺失和高缺失比例下保持更高稳定性。 局限性：不适用于需要可解释的原始输入重构；实验主要聚焦 MIMIC 领域，跨域泛化需进一步验证；缺失机制解释未被直接建模，无法揭示缺失背后的临床决策和工作流。

---

## 696. Transparent Where It Matters Most: Combining Interpretable and Black-Box AI for High-Stakes Decisions

**arXiv ID:** 2612.07865 | [PDF](https://arxiv.org/pdf/2612.07865v1)

**作者:** Albert Dorador `[一作]` (HEC Paris), Flore Sentenac `[通讯]` (HEC Paris)

**关键词:** `Machine Learning` `Explainability and Interpretability` `Tabular` `Finance Related`

提出一种顺序模型路由系统，先用可解释的白盒模型初步评估，再让强大的黑盒模型仅在否决（不利）决策上进行覆盖，确保所有最终否决决策都可解释。 核心创新是“Adverse Decision Interpretability”原则——对不利决策要求内在可解释性；以及在保持不利决策可解释性的前提下，通过黑盒覆盖最大化预测性能。 采用逻辑回归作为白盒模型，TabICL v2 作为黑盒模型；通过阈值调优、成本敏感评估和交叉验证实现模型融合。 使用六个公开信用评分数据集（UCI Credit Approval、Ecdat、XPER Car Loan、Kaggle Co‑branded Credit Card、UCI Default of Credit Card Clients、Hackerearth Bank Loan），涵盖不同规模与特征维度。 对比单独逻辑回归、单独TabICL与混合模型；混合模型在成本评估上平均恢复了 53.6% 的性能差距，降低了误拒率，且黑盒覆盖率低于 10%，提升了整体经济效益。 局限性包括：需要手动设置阈值；在容量受限情形下可能无法同时满足所有五大属性；方法主要在信用评分场景验证，跨域推广需要进一步研究。

---

## 697. LLMs for Reliable and Robust Emotion Annotations in Financial Corpora

**arXiv ID:** 2612.07863 | [PDF](https://arxiv.org/pdf/2612.07863v1)

**作者:** Jamshed Kaikaus `[一作]` (University of Illinois Urbana-Champaign), Robert J. Brunner `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Computation and Language` `Classification` `Explainability and Interpretability` `Finance Related` `Transformer` `Large Language Model` `Prompt Engineering` `Chain-of-Thought` `Text` `Audio` `Multimodality`

本文提出并验证了基于 GPT‑4o 的两阶段提示式情感标注框架，能够在金融收益电话 Q&A 语料中为每条发言自动生成情感标签、强度评分及自然语言解释。 创新之处在于将模型生成的解释作为可观测的诊断信号，构建了无金标准情感标注的内部一致性与解释一致性评估协议，并系统探讨温度、音频特征和提示设计对可靠性与解释质量的影响。 使用技术包括 GPT‑4o 大语言模型、两阶段 Expert+Chain‑of‑Explanation 提示、音频统计特征注入、温度调节、Ordinal similarity 与 Krippendorff α 进行内部可靠性评估，以及 TF‑IDF、Doc2Vec‑DBOW、SBERT 的相似度计算、Kendall τ 与 crowdsourced preference study。 采用了 118 份美国上市公司收益电话会议的 Q&A 语料（共 4,093 条发言），包含专业转录文本和对应音频，音频对齐后提取音频特征作为模型输入。 通过内部一致性、可靠性、解释相似度（词法、结构、语义）以及与任务目标的语义关联度对不同温度、提示与音频特征组合进行比较，实验显示低温度系统产生更稳定可靠的标注，解释一致性与标注可靠性呈弱相关；在 Llama 3.3 与 Claude Sonnet 4.6 上验证了相同的方向性；crowdsourced preference study 未显著偏好任何配置。 主要局限包括缺乏金标准导致无法评估绝对准确性、模型解释可能仅为后置说明而非真实推理、音频特征仅使用统计汇总缺失时间动态、以及高温度设置易产生幻觉和解释多样化；此外，实验中选项顺序固定，未完全排除偏好影响。

---

## 698. GeoStitch: One Geometry to Stitch Them All

**arXiv ID:** 2612.07843 | [PDF](https://arxiv.org/pdf/2612.07843v1)

**作者:** Yihua Li `[一作]` (ETH Zuerich), Zixiang Zhao `[通讯]` (ETH Zuerich)

**关键词:** `Computer Vision and Pattern Recognition` `Convolutional Neural Network` `Image` `Video`

GeoStitch 通过在 3D 场景推理框架下，将图像与视频拼接实现为单前向模型，实现了高质量且时间稳定的拼接。 创新点在于：①引入 Multi‑Perspective Scene Canvas (MPSC)，为每个像素分配独立投影中心，保证只渲染摄像机观察到的内容；②设计 Spatiotemporal Geometric Cascade Fixer (SGCF)，以粗到细的级联方式在无监督条件下纠正相机姿态与深度；③将图像与视频拼接统一到同一 3D 先验模型上，做到零样本泛化到多相机视频。 技术主要包括：基于 3D 基础模型（DA3）提供相机和深度先验；RoMa 匹配特征用于误差测量；多尺度卷积网络与可微姿态变换求导；时间块（Temporal Coupling Blocks）实现跨帧一致性；最终的 2D 偏移头补偿残差。 主要使用的数据集有 UDIS‑D（图像拼接）、StabStitch‑D（视频拼接）、IVSD、Classic‑147、PTIS、RISwMR（零样本验证）以及 MMCD（多相机视频）。 与传统基于 homography 或局部 warp 的方法（如 APAP、SPW、PixelStitch 等）以及最新学习式方法（如 MViS、StabStitch++）相比，GeoStitch 在 PSNR 上平均提升 3.7–5.0 dB、SSIM 提升 0.05–0.1，且在稳定性指标上与最优方法相近或更好，特别是在多相机、低纹理和快动场景中表现突出。 局限性包括：①依赖 3D 基础模型的先验，若先验误差过大或缺失仍会影响结果；②在极低纹理或遮挡严重的区域，SGCF 的几何纠正难以充分恢复细节；③对实时性能要求高时，单前向推理仍比传统 2D warp 需要更多计算资源。

---

## 699. Perception-Driven Control Barrier Functions via Geometric Interaction Decomposition

**arXiv ID:** 2612.07820 | [PDF](https://arxiv.org/pdf/2612.07820v1)

**作者:** Yiqing Fan `[一作]` (Rensselaer Polytechnic Institute), John Wen `[通讯]` (Rensselaer Polytechnic Institute)

**关键词:** `Robotics` `Robotic Intelligence` `Optimization` `Point Cloud`

设计并实现了一种从稠密点云中提取交互级安全约束的框架 GID‑CBF，用于移动操纵器的碰撞避免。 创新点在于通过局部相干交互盆地分解和单个安全约束行聚合，既恢复了显式几何模型的交互结构，又显著压缩了约束维度。 采用基于胶囊相对的点云图谱、局部最小点种子、距离保持盆地扩展、加权平均聚合、零化 CBF 条件和 QP 安全过滤器等技术。 使用 Azure Kinect 在固定基座上捕获的单一 2647 点的实际角落点云作为实验数据集。 与最近点、top‑2、top‑3 和全点表示比较，GID‑CBF 平均仅需 2.04 行约束，P95 关节速度变化 2.77°/s，QP 求解时间 1.07 ms，未触发恢复，最小保留间隙 0.0435 m，优于最近点与 top‑k 的高变动性，接近全点的低变化率。 局部阈值和离散图谱导致的表示不连续、缺乏在线感知与移动基座测试、仅单一场景和单一末端执行器的限制。

---

## 700. A Successor-Measure-Based Framework for Unsupervised RL

**arXiv ID:** 2612.07822 | [PDF](https://arxiv.org/pdf/2612.07822v1)

**作者:** Siddhant Agarwal `[一作]` (University of Texas at Austin), Amy Zhang `[通讯]` (University of Texas at Austin)

**关键词:** `Machine Learning` `Reinforcement Learning` `World Model`

提出基于后继测度（Successor Measure）的统一框架，用于整合和分析多种无监督强化学习（URL）范式，并通过该框架设计新的算法组合； 创新点在于将各种URL方法（如目标条件RL、技能学习、后继特征、原型后继测度、拉普拉斯表示、可控表示、世界模型）映射到同一后继测度目标，揭示它们在策略空间、任务空间与后继测度近似上的共同与差异，并利用此统一视角预测并验证不同范式组合的性能与效率； 核心技术包括后继测度学习（可离散/连续）、参数化策略空间（latent变量z）、对任务空间的假设（reward distribution）、不同的后继测度近似（Q‑函数、特征矩阵、哈希编码、动力学模型），以及三种策略推断方式（直接、强化学习细调、快速微调）和基于规划的世界模型； 实验数据集：离散四房格子世界（11×11）与连续DeepMind Control Suite（Walker、Cheetah、Quadruped）中的ExoRL离线数据集，任务包括目标任务和随机网络指标（RNI）生成任务； 通过在上述环境中对多种URL算法及其组合进行性能与推断效率对比，绘制 Pareto 前沿。结果显示：大策略空间 + 大任务空间（如PSM+WM、FB+WM）在性能与效率上最优；单一范式如GCRL在效率上领先但性能有限；组合策略的表现与框架对齐的策略/任务空间匹配度密切相关； 局限性包括：四房实验中任务空间偏向目标任务导致部分方法表现受限；连续域实验采用离线实现的在线方法，数据覆盖有限；未覆盖所有URL方法，框架对部分近似方法的深入分析不足；评估主要聚焦样本/计算效率，未考虑其他环境适用性。

---

## 701. Harnessing MLLMs through Stateful Active Perception for 3D Fine-Grained Embodied Reasoning

**arXiv ID:** 2612.07823 | [PDF](https://arxiv.org/pdf/2612.07823v1)

**作者:** Xianbin Yang `[一作]` (Chinese Academy of Sciences), Changsheng Xu `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Object Detection` `Segmentation` `Pose Estimation` `Depth Estimation` `Transformer` `Large Language Model` `Vision Language Model` `Image` `Point Cloud`

为3D细粒度的具身推理任务提出了一个训练无关的工具包 AffordHarness，通过冻结的多模态语言模型在迭代主动感知循环中动态获取并整合视觉证据。 创新点在于将主动感知与状态化记忆、贝叶斯更新结合在工具箱中，使得不需要对模型参数做任何微调即可实现多轮视觉采集与推理。 技术方案包括多模态语言模型（如 Qwen3.5-9B/27B）、基于几何的视角引导、工作记忆管理以及自校验/贝叶斯更新的四步循环。 使用 SceneFun3D 数据集进行评估，该数据集提供点级掩码和运动参数。 在 SceneFun3D 验证集上，与先前最佳方法 TASA 相比，AffordHarness 在 mAP、mIoU、AP50、AP25 等指标均提升 4–11 分，Qwen3.5-27B 版达到 29.33 mAP、23.72 mIoU。 局限性包括依赖渲染视图而非原始 RGB，最大观测轮数受限，且对 MLLM 的通用性和推理速度仍有待进一步验证。

---

## 702. Rethinking Efficient Multi-view 3D Geometric Perception by Exploiting Pretrained Registers as Cross-frame Proxies

**arXiv ID:** 2612.07812 | [PDF](https://arxiv.org/pdf/2612.07812v1)

**作者:** Xuefeng Jiang `[一作]` (KargoBot), Ke Wang `[通讯]` (KargoBot)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Pose Estimation` `Transformer` `Simultaneous Localization and Mapping` `Video` `Point Cloud`

本文提出一种无需再训练的加速框架 VGGT-R，利用 VGGT 中的 register tokens 来替代全局注意力，从而显著降低计算量并保持甚至提升 3D 几何感知性能。 创新点在于：①通过细粒度层级分析发现 register tokens 在不同层的聚合作用；②将模型拆分为前端（Restricted Attention）和后端（Register‑Guided Token Selection），分别针对低敏感层和高敏感层实现不同的稀疏策略；③完全不删除任何 patch token，保持原始 token 结构与头部输出，避免传统方法因稀疏导致的几何信息丢失。 主要技术包括：基于 register token 的有限注意力（Restricted Attention）、多维重要性评分（特殊 token 相关性、局部结构变化、跨帧新颖性）与 top‑k 选择、FlashAttention‑2 以实现高效推理、层级敏感性分析及 token 选取策略。 实验数据集涵盖 7‑Scenes、ScanNet‑50（约 50 个场景）和 NRGBD，使用 20~1000 帧长序列进行深度估计、点云重建和相机位姿评估。 与 VGGT、FastVGGT、AVGGT、RegimeVGGT 等基线对比，VGGT‑R 在 7‑Scenes 上 depth RMSE 下降 7.6%（δ1+0.9%），点云 NC 提升 0.15，位姿 ATE/角误差下降 32.1%/10%/17.2%，同时在 1000 帧时实现 3.2× 推理速度提升、19.9% GPU 内存节省和 65.7% TFLOPS 提升。 主要局限包括：①在极度噪声或反射强烈场景下仍可能出现深度误差；②对不同任务的后端参数（保留比例、权重平衡）需要手工调节；③仅针对 VGGT 结构，迁移到其他 Transformer 3D 模型需要进一步验证。

---

## 703. Dynamic Ergodic Sampling for Reconstructing Pollutant Plumes in Unknown Marine Currents

**arXiv ID:** 2612.07807 | [PDF](https://arxiv.org/pdf/2612.07807v1)

**作者:** Farhad Ibrahimzade `[一作]` (University of Miami), Pinhas Ben-Tzvi `[通讯]` (University of Miami)

**关键词:** `Robotics` `Robotic Intelligence` `Simultaneous Localization and Mapping` `Stochastic Differential Equation` `Ordinary Differential Equation` `Time Series`

设计了一种动态 ergodic 控制方法，让水下机器人在未知海流环境中，通过同时测量速度和污染浓度，实时估计当前及30分钟后污染分布。 创新点在于：①提出统一目标函数，将速度和浓度测量的期望方差下降相加，无需手动权重；②使用动态 ergodic 控制根据该目标分配采样；③结合线性高斯流场估计与释放估计实现两者协同。 使用的技术包括：线性高斯状态估计（Kalman滤波/贝叶斯更新）、流函数基底展开求解稳态二维海流、泊松过程释放建模、有限体积求解扩散方程、谱多尺度覆盖（SMC）控制以及动态 ergodic 目标更新。 数据集：纯仿真数据，采用三种海流模型（eddies、random、straight）并在每种模型下随机生成20个种子，总计90个任务。源区、释放强度、持续时间、波形已知，释放时机与入口位置随机。 与基线比较方法：boustrophedon路径、两种贪婪规划（对流量方差、统一目标）、手动调节分割 SMC-S、Sweep‑then‑watch。结果显示：在90个保留任务中，所提方法相较于 BP、GV、G‑U、SW‑180 的误差降低约 20‑35%；与 SMC‑S 的误差相当（比值 1.007，95% 区间 0.986‑1.027，低于 3% 等价带），且不需要权重调节。 局限性：仅在仿真环境中评估；假设二维稳态海流、机器人不受海流影响；释放模型已知且源区固定；估计方差低估（未考虑海流方差影响）；计算量较大；未考虑多源、多时变流、真实传感器噪声等实际场景。

---

## 704. Formatting Instructions For Workshop on Neural Network Artifacts as a New Data Modality

**arXiv ID:** 2612.07921 | [PDF](https://arxiv.org/pdf/2612.07921v1)

**作者:** Amartya Hatua `[一作]` `[通讯]` (Fidelity Investments), Amartya Hatua (Fidelity Investments)

**关键词:** `Computation and Language` `Explainability and Interpretability` `Transformer` `Large Language Model` `Text`

本研究评估了通过对语言模型内部向量进行编辑并训练LoRA适配器来实现模型自我报告的可行性，探讨了是否能让模型真实地读取并口头表述其内部状态。 提出了方向–输入去相关化测试和方向跟随指数（DFI）两种新的评估指标，用以区分模型是否真正在使用内部状态而非仅仅基于提示的捷径。 利用激活编辑（activation editing）、轻量级LoRA适配器训练、Jacobian对齐分析、输入/方向消融实验以及安全提示注入实验等技术。 实验数据来自三种公开模型的内部方向（J‑lens、SAE、probe、随机等），包括GPT‑2 124M、Qwen2‑0.5B‑Instruct 和 Llama‑3.1‑8B‑Instruct 的多层内部向量与概念标签（如Paris/Rome、dog/cat 等）。 在标准相关训练下模型报告准确率可达100%，但在去相关化测试中方向跟随率降为0%，输入跟随率升至100%，表明仅靠行为准确性并不能证明内部读取；消融实验进一步验证了这一结论。 局限性包括模型规模有限（仅至8B）、J‑lens提取方法近似、概念对有限、实验缺乏更大模型与多样化方向集、消融手段可能引入分布偏移，以及对安全注入实验的正负样本不对称等。

---

## 705. Beyond Query Resampling: Reference-Pool Intervals for System Differences under LLM Relevance Judgments

**arXiv ID:** 2612.07802 | [PDF](https://arxiv.org/pdf/2612.07802v1)

**作者:** Tengfei Shao `[一作]` `[通讯]` (Waseda University), Tengfei Shao (Waseda University)

**关键词:** `Artificial Intelligence` `Retrieval` `Transformer` `Large Language Model` `Text`

本文提出一种新的置信区间方法——参考池区间（reference‑pool interval），该方法在检索系统差异评估中同时对查询和评估者进行重抽样，从而量化评估者的波动对系统排名和统计显著性的影响。 创新点包括：①把评估者视为抽样层，引入参考池抽样；②构建系统差异的面向参考池的置信区间；③在不同团队、不同模型家族下验证区间覆盖率；④给出一套系统评估的报告规范和开放评估者标签的建议。 技术方法：基于泛化理论和Bootstrap重抽样的两层抽样（查询层 + 评估者层）构建区间；使用ICC（C,k）评估标签可靠性；对系统差异使用配对t检验与Wilcoxon检验；计算覆盖率、半宽、Kendall τ 等统计指标。 数据集与评估者：主要使用 TREC 2023 Deep Learning passage 任务（DL2023）中的 25 个查询、33 名 LLMJudge 评估者（7 队伍、3 模型族）和 25 个公开检索系统；此外对 DL2020、DL2019（8 名评估者、4 模型族）和 NormasTCU 人工评估数据做外部复现和对比。 比较方法：在单评估者与多评估者面板上计算系统差异的配对统计，并绘制两种区间（查询区间 vs 参考池区间）的覆盖率和半宽；实验显示：在同一评估者池内，参考池区间覆盖率可达 0.98–0.99，查询区间为 0.84–0.89；在跨团队/跨模型家族的后验实验中，参考池区间仍保持 0.92–0.97 的覆盖率，显著优于仅查询区间；系统排名的 Kendall τ 约为 0.75（单评估者）到 0.93（多评估者）。 局限性：①评估者样本仅来自 33 名 LLMJudge 运行，未覆盖全部 LLM 评估者；②仅使用了一个查询集合（DL2023）和少量系统，可能不适用于更大规模或不同检索场景；③参考池区间需要先前发布的评估者标签，增加了数据准备成本；④跨模型家族的覆盖率仍受限于参考池大小和团队分布；⑤方法主要针对有分级标签的阈值模型，连续评分场景需进一步验证。

---

## 706. Operon-aware graph models for bacterial stress dynamics, epistasis, and cross-species benchmarking

**arXiv ID:** 2612.07818 | [PDF](https://arxiv.org/pdf/2612.07818v1)

**作者:** Asmidisha Ghosh `[一作]`, Aditya Sharma `[通讯]`

**关键词:** `Machine Learning` `Representation Learning` `Domain Adaptation` `Graph Neural Network` `Contrastive Learning` `Graph` `Tabular` `Biomedical Data` `Benchmark`

针对多菌株、跨条件的细菌转录响应，构建了基于操作子图的监督模型（OperonGAT）与自监督联合嵌入预测模型（Op‑JEPA），并在零泄漏、多物种、多平台的基准上进行系统比较。 创新点包括：① 设计了严格零泄漏的跨物种与跨平台基准，避免了基线表达或转录因子名称的泄漏；② 通过聚合基因序列、蛋白嵌入、promoter特征和多串运作的操作子图，实现了对 polycistronic 结构的显式建模；③ 在监督与自监督两种学习范式下揭示了各自的优势，尤其是自监督模型在 epistasis 检测和低样本迁移方面的独特表现；④ 利用 Shapley 解释方法对演化中的信号反转及未注释操作子进行系统归因。 技术包括：基于 GATv2 的两层操作子图注意力网络；融合 ESM‑2 蛋白嵌入、C3P promoter 嵌入、GC/AT/转录子特征；使用 FiLM 条件编码与 Stiefel 投影的动作向量；自监督模型采用两阶段 JEPA，结合 InfoNCE、对比正则化、SADL 等防止维度崩溃；在低数据适配中使用冻结的 EMA 目标网络；评价指标包含 Pearson r、条件特异相关 ρ、AUROC、F1 等。 数据集：29 种菌株的 PGX 压力转录组（GSE152295）共 310 组 strain‑stress 对；四种外部物种 RNA‑seq 组合（E. coli K‑12, P. aeruginosa PAO1, B. subtilis 168, S. enterica LT2）构成 17,947 基因；PRECISE‑1K、iModulonDB 2.0、COLOMBOS v3.0 microarray 用于跨平台与 epistasis 评估。 在 R1–R3（对不同 strain‑stress、species、stress 的留出）中，OperonGAT 的条件特异相关 ρ 超过 Op‑JEPA（p < 1e‑12），并且在无基线 RNA‑seq 时保留 74% 预测相关；在 epistasis 检测、iModulon 归因、低样本迁移任务中，Op‑JEPA 超越 OperonGAT；实验还发现三个迁移瓶颈：跨语料库负迁移、加性基线优势、RNA‑seq → 微阵列跨平台失败。 局限性：① 只覆盖已测序、可培养的细菌，未涵盖未培养或慢速生长菌；② 操作子图基于间距与终止子阈值的经验规则，无法捕获条件依赖的内部启动子或亚操作子；③ Epistasis 评估仅限于三种物种、有限四角对；④ 跨平台泛化仍受限于 RNA‑seq 与 microarray 的技术差异。

---

## 707. SDFer: A Feed Forward Signed Distance Function Model

**arXiv ID:** 2612.07916 | [PDF](https://arxiv.org/pdf/2612.07916v1)

**作者:** Vikram Anantha `[一作]` (University of Michigan), Ram Vasudevan `[通讯]` (University of Michigan)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Generation` `Transformer` `Image` `Mesh`

构建了 SDFer，一种仅需单张 RGB 图像即可在不到一秒内输出连续截断 Signed Distance Function (TSDF) 的前向模型。 创新点在于：① 直接在 3D 领域对 SDF 进行监督，使用截断回归、Eikonal 约束和法向一致性损失；② 采用 Triplane 结构和 LoRA 微调的 Transformer 编码器，实现高效、可查询的 SDF 表示；③ 无需相机内外参数即可生成三维距离场。 技术包括：Triplane 结构 + 双线性插值、ViT‑B/16 冻结图像编码器、带 LoRA 的 Transformer、MLP SDF 头、截断 SDF 损失、数值 Eikonal 损失、法向一致性损失，以及针对 3D 查询点的采样策略。 训练数据为 Objaverse（≈10万对象，已修复非闭合网格），评估数据为 Google Scanned Objects (GSO)，使用统一的灰色背景渲染，单视角采样 32,768 个查询点。 与 TripoSR+TSDF、TRELLIS、SAM 3D、Fus3D、DiGS、Geo‑Neus、Neuralangelo 等基线对比：SDFer 在单视图 F‑score、MSE、Chamfer 距离上均优于所有单视图方法；与多视图方法相比，SDFer 在精度上相当且推理时间几乎无可比拟（0.12 s 总时间，前向推理仅 0.09 s）。 局限性：仅在单视角、无纹理灰色背景下表现良好；无尺度信息，输出始终在归一化坐标系；Triplane 解析度限制了细节捕捉，薄结构和细小特征容易被平滑；未在真实照片、混乱背景或多高度视角下测试。

---

## 708. TempoLAM: Stable Event Content and Adaptive Temporal Alignment for Long-Horizon Manipulation

**arXiv ID:** 2612.07906 | [PDF](https://arxiv.org/pdf/2612.07906v1)

**作者:** Ziheng Xu `[一作]` (South China University of Technology), Huaidong Zhang `[通讯]` (South China University of Technology)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Contrastive Learning` `Time Series` `Sequential`

提出了 TempoLAM 框架，利用事件内容编码器和自适应节奏映射实现长周期机器人操作的事件驱动与时序适配控制。 创新在于在控制流程中持续保持事件代码并在事件边界动态更新，同时将基于视觉变化的时序记忆与当前事件相结合，从而显著提升对执行节奏变化的鲁棒性与长任务的连贯性。 采用 DINOv2 视觉特征、因果 Transformer 事件编码器、指数移动平均的视觉变化提取、残差投影以及冻结的 VLA 策略，并通过联合边界与效能损失进行训练。 在 RoboCasa365 与 RoboDojo 公开机器人任务数据集上进行仿真学习，并在 AgileX Piper 实体机器人上收集演示数据进行真实环境验证。 与冻结的 Xiaomi‑Robotics‑1（XR‑1）基线对比，TempoLAM 在 RoboCasa365 上整体成功率提升至 62.3%（比 XR‑1 提升约 5%），在 RoboDojo 上得分与成功率均提升，并在观察与执行节奏扰动下保持更高成功率。 仍依赖预先冻结的 VLA 策略和示范数据，跨域或更大规模任务的泛化尚未验证；在极端节奏变化或感知延迟情况下性能可能下降，且模型参数略有增加导致推理延迟略高。

---

## 709. Distributionally Robust Quantum Kernel Learning under Finite-Shot Measurements

**arXiv ID:** 2612.07891 | [PDF](https://arxiv.org/pdf/2612.07891v1)

**作者:** Duong The Do `[一作]` (Arizona State University), Duong Tung Nguyen `[通讯]` (Arizona State University)

**关键词:** `Machine Learning` `Classification` `Image` `Biomedical Data`

提出了分布鲁棒量子核学习框架DRQKL，结合量子相似度核、PSD化Nyström低秩近似与Pearson χ²鲁棒SVM，提供端到端的误差分离与高概率保证。 创新点在于：① 引入鲁棒半径依赖的核稳定性分析；② 通过有限测量的PSD化Nyström构造量子核；③ 将量子核采样误差、岭正则偏差、测量不确定性与优化误差分离，并给出完整的高概率训练值保证；④ 证明对表示的子群混合偏移的鲁棒提升。 使用的技术包括：量子特征映射（6量子比特两层数据重上传）、量子态保真度测量、PSD投影的Nyström近似、岭正则化、Pearson χ²分布鲁棒优化（凸二阶锥形式）、凸优化求解（CLARABEL/CVXPY）、高概率测量误差与谱扰动分析。 所用数据集：四个二分类医学与图像任务——MNIST（3vs8）、Fashion‑MNIST（T‑shirt vs shirt）、BreastMNIST（恶性vs正常/良性）、PneumoniaMNIST（正常vs肺炎）。 与线性SVM、Gaussian‑RBF SVM以及匹配量子核的Q‑ERM进行比较。DRQKL在受控子群混合偏移下平均提升AUROC约0.0195，worst‑group accuracy提升约3.3%，并在n=2000、m=64时将训练核查询数减少93.7%。 局限性包括：仅验证了表示的子群混合偏移；未提供对未知分布偏移的泛化保证；假设理想的独立测量，未考虑噪声；高概率误差界限相对保守；仅针对二分类、固定量子映射，未探索多类别或自适应测量分配。

---

## 710. Hit or Miss? Synthetic In-Context Demonstrations for Spatial Reasoning in Vision-Language Models

**arXiv ID:** 2612.07901 | [PDF](https://arxiv.org/pdf/2612.07901v1)

**作者:** Davide Fiorentini `[一作]` (University of Bergamo), Subhankar Roy `[通讯]` (University of Bergamo)

**关键词:** `Computer Vision and Pattern Recognition` `Transformer` `Vision Language Model` `Chain-of-Thought` `Retrieval-Augmented Generation` `Prompt Engineering` `Image` `Text` `Multimodality` `Benchmark`

提出SCoRE框架，利用合成示例的推理轨迹提升冻结VLM的空间推理 通过生成并筛选基于空间一致性的推理路径（rationale），实现训练无关的示例改进 使用多模态检索、标签匹配、空间地面化评分以及自洽一致性策略生成与挑选推理轨迹 在EmbSpatial-Bench和SpatialMQA两大真实图像空间推理基准上进行评测，并使用四种合成数据集（Primitive、QuickDraw、Blender、CLEVR）做示例生成 与零样本、直接ICL、ICL+推理等基线对比，SCoRE在七个模型-基准组合中取得最高准确率，尤其在弱模型上提升13.1点；平均表现需校准 受限于仅单一推理轨迹的生成质量、对视角替换任务无明显提升、模型参数规模有限、评测仅覆盖MCQ，且需手动调优配置

---

## 711. Multi-Selection Pandora's Problem with Nonobligatory Inspection: A PTAS and a Structural Separation

**arXiv ID:** 2612.07825 | [PDF](https://arxiv.org/pdf/2612.07825v1)

**作者:** Hedyeh Beyhaghi `[一作]` (University of Massachusetts Amherst), Ahmed Luqman `[通讯]` (University of Massachusetts Amherst)

**关键词:** `Computer Science and Game Theory` `Optimization`

本文针对非强制检查的Pandora盒子问题中选取k个盒子的情况，构造了一个任意固定k的PTAS。 其创新点在于突破单选结构限制，证明可以对k维状态进行离散化并得到多项式时间近似方案，并且揭示了k>1时两相结构失效的原因。 主要技术包括将问题转化为受限状态空间的随机动态规划、利用代理函数Φ近似大值阶段、以及对小值阶段进行精细网格化。 本文为理论分析，未使用任何实测数据集。 与已有的常数因子近似算法相比，PTAS实现了(1−ε)近似，并在k较大时通过承诺策略达到1−1/√(2πk)的性能。 限制在于算法对k的依赖指数级，且k≥2时问题的NP可判定性仍未解决。

---

## 712. Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents

**arXiv ID:** 2612.07857 | [PDF](https://arxiv.org/pdf/2612.07857v1)

**作者:** Faouzi El Yagoubi `[一作]` (Polytechnique Montréal), Ranwa Al Mallah `[通讯]` (Polytechnique Montréal)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Transformer` `Large Language Model` `Prompt Engineering` `Agentic AI` `Tabular` `Biomedical Data` `Electronic Health Records` `Finance Related`

本文研究了自我演化大型语言模型代理在多种上下文中学习后可能导致的政策拒绝数据泄漏问题，并提出通过给每个学习到的工件绑定其原始授权键来限制其作用范围，从而消除跨上下文泄漏。 创新点在于将能力系统中的标签机制应用于学习工件：在工件生成时自动分配“原始授权键”标签，并在选择工件进入提示前过滤不符合标签的工件，构成了一个可验证、无需对模型内容进行检查的“上下文绑定”方案。 技术实现包括：1）基于政策键（身份、目的、同意状态）的标签生成；2）工件继承时取父标签交集以实现权限衰减；3）在提示选择阶段先过滤不匹配标签的工件；4）使用预先冻结的实验代码、对照与相同库无过滤控制进行对比；5）采用精确值检测器、语义判别模型和人工注释三种方法评估泄漏。 数据集涵盖四个合成领域（诊所、信用合作社、律师事务所、企业人力资源）以及两个真实去标识化数据集（MIMIC‑IV 临床记录和 PKDD'99 银行客户记录），共包含多达 10 个字段并覆盖不同敏感层级。 实验方法为注册化实验（两大 7‑8B 模型）和后续扩展（4–32B 参数模型、真实记录、每代实时测评），评估指标包括：①泄漏增幅（未学习键下的被拒绝字段泄露数）和②任务完成率及无泄漏完成率。结果显示：未加限制学习后泄漏可提升 10‑多倍；加上上下文绑定后泄漏恢复到基线；在任务完成率上仅出现微小下降，且在无泄漏完成率上表现无劣势。 局限性包括：①使用的合成任务过于简单，无法证明学习对实际复杂任务的有效性；②实验仅覆盖有限数量和规模的模型，未探测更大或更前沿模型；③保证仅适用于“写作”阶段的提示生成，无法涵盖运行时工具调用或数据流控制；④未对标签撤销、同意撤销等后置授权变更进行评估；⑤基于精确值检测的泄漏评估可能低估真实泄漏情况。

---

## 713. Unifying Reasoning and Planning through Energy Minimization

**arXiv ID:** 2612.07853 | [PDF](https://arxiv.org/pdf/2612.07853v1)

**作者:** Adrian Rodriguez `[一作]` (University of Texas at Dallas), Yilun Du `[通讯]` (Harvard University)

**关键词:** `Machine Learning` `Optimization` `Diffusion model` `Contrastive Learning` `Graph` `Benchmark`

提出 Energy Minimization Search (EMS)，一种统一的时间不变能量模型框架，通过梯度搜索解决推理与规划任务。 创新点在于：① 用 Equilibrium Matching + 对比监督学习一个固定能量函数，消除对时间调度的需求；② 同一训练目标可同时应用于图着色、N‑Queens、3‑SAT、填字游戏、最短路径、迷宫等多种任务；③ 能量函数可按局部或全局组合，支持不同规模问题；④ 与扩散式 EBM 基准进行对比，显著减少评估次数与参数量。 技术：能量模型训练（Equilibrium Matching 与对比监督）、梯度下降/ULA/PEM 搜索、能量分解与组合、连续松弛与离散解码、局部/全局能量构造。 数据集：图着色（Erdős–Rényi、Holme–Kim、Regular Expander、Paley、Complete）、N‑Queens（8、9、10）、3‑SAT（SATLIB 20变量91子句）、填字游戏（Mini Crosswords）、最短路径（15/25节点图）、迷宫（PointMaze、OGBench PointMaze）。 与 DiffEBM、GCN、GAT、XLVIN、GNN‑GCP、LwD、GFlowNets、DIFUSCO、Fast T2T、NeuroSAT、NSNet、IO、CoT、ToT、IRED、IREM、Decision Diffuser、CompDiffuser 等进行对比。EMS 在推理任务中实现 50–2000 倍更少的函数评估、30–40% 参数压缩；在规划任务中提升第一步动作准确率或保持相近，并在 Medium/Large 迷宫中略优或相当。 局限：1) 初始化为高斯噪声时需大量梯度迭代或候选；2) 各任务仍需针对性架构与搜索设置；3) 长期轨迹拼接仍表现不佳，尤其在大迷宫；4) 对某些任务（如 3‑SAT）对比监督至关重要，缺失会导致几乎无解。

---

## 714. Evaluating AlphaEarth Foundations for Tree Genus or Species Classification: Site Effects and Label Transfer

**arXiv ID:** 2612.07850 | [PDF](https://arxiv.org/pdf/2612.07850v1)

**作者:** Patrick N. Hadinata `[一作]` (University of California, Los Angeles), Ertugrul Taciroglu `[通讯]` (University of California, Los Angeles)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Multimodality` `Tabular` `Agriculture Related`

本研究评估了Google AlphaEarth Foundations（AEF）嵌入在树属/种级分类中的有效性，并与传统多模态卫星特征进行比较，探讨跨站点一致性、分类器头差异、纯像素过滤、结构信息添加、GBIF迁移以及先验类别约束的影响。 创新点在于首次系统性验证AEF嵌入在森林树种/属分类上的表现，提出多维度实验（跨站点一致性、纯度提升、结构补充、GBIF迁移等），并通过细粒度基准评估（宏F1、准确率、MCC等）揭示AEF在本地表现优于传统多模态基线，但跨站点泛化受限。 采用的技术包括：AEF 64维空间嵌入、TabPFN、Random Forest、LightGBM、SVM、KNN等分类器、PCA可视化、方差比F计算、纯像素/grove过滤、结构统计（CHM、GLCM）特征融合、Nadeau–Bengio校正的重复k折t检验等。 使用的数据集包括NEON现场森林调查（多站点、树冠级标签）、GBIF（iNaturalist研究级出现记录）、以及AEF 2017‑2024年的全景嵌入。 方法比较通过5折图块分组交叉验证、top‑N族数实验以及GBIF→NEON迁移等方案，结果显示AEF仅特征在本地10‑10m分辨率下取得宏F1≈0.56、准确率≈0.63，优于传统多模态基线（宏F1≈0.45、准确率≈0.57）；结构信息提升约3–4%但无显著统计差异；纯像素过滤可提高约15–20%宏F1；GBIF迁移仅在小类集（top‑3/2）时接近NEON自训练性能。 局限性包括：AEF嵌入受站点环境偏差强，跨站点泛化差；10m分辨率导致光谱混合；结构特征噪声及冗余；GBIF出现记录偏差与非结构化标签不易迁移；样本覆盖稀疏导致模型难以学习跨生态系统的普适特征。

---

## 715. Feynman-0 Flash: First Steps Toward Scalable RL on Science Tasks

**arXiv ID:** 2612.07814 | [PDF](https://arxiv.org/pdf/2612.07814v1)

**作者:** Xiangyi Li `[一作]` (BenchFlow), Hanchung Lee `[通讯]` (Independent Researcher)

**关键词:** `Machine Learning` `Reinforcement Learning` `Transformer` `Text` `Physics Related` `Benchmark`

训练了一个基于GLM‑5.3‑Flash的代理模型 Feynman‑0 Flash，利用真实物理学研究任务通过强化学习提升科学推理和实验设计能力，并在多项科学与编码基准上进行评估。 首次将强化学习与程序化测试结合，用真实科学研究任务（物理学）作为 RL 训练数据，证明单域物理任务训练即可提升跨域科学推理；同时通过 LoRA adapter 实现高效、可逆的微调。 使用 GRPO‑style 强化学习、DAPO 动态采样、截断重要性采样；在 GLM‑5.3‑Flash 上训练 rank‑32 LoRA adapter；配合自动化快捷检测、奖励剥离监控与验证器审计。 训练数据为 600+ 物理学研究容器化任务（校准后 202 个），来自公开论文与仿真实验，配以程序化验证器；评估基准包括 FrontierPhysics、Terminal‑Bench‑Science、Terminal‑Bench 4.0、SciCode、GPQA Diamond。 与 GLM‑5.3‑Flash 基线及 Artificial Analysis 公布分数在相同评估环境下对比，结果在所有五个基准上均显著提升：FrontierPhysics 4/56 (+4.6%)，Terminal‑Bench‑Science 10.0% vs 4.8%，Terminal‑Bench 4.0 37.9% vs 35.8%，GPQA Diamond 89.8% vs 89.5%，SciCode 56.1% vs 51.6%；报告 95% 置信区间。 仅在单一物理域训练，缺乏 ablation 研究；评估基准样本量有限且区间宽；未对完整模型做完整评估；未来需扩展至更多科学领域并进一步规模化。

---

## 716. What Dating Apps Show About Us: A Sociotechnical Measurement Study of Security and Privacy Weaknesses in Android Dating Applications

**arXiv ID:** 2612.07974 | [PDF](https://arxiv.org/pdf/2612.07974v1)

**作者:** Ayush Daga `[一作]` (George Mason University), Sanchari Das `[通讯]` (George Mason University)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Tabular`

对 127 款 Android 约会应用进行大规模静态安全与隐私测评，系统检查权限、清单配置、加密实现与第三方追踪器，发现诸多风险并揭示这些风险的共现关系。 首次在同一语料库上联合量化四维安全属性，并揭示追踪器数量与危险权限数量呈负相关，挑战了“共享 SDK 叠加风险”的直觉假设；同时提出了完整的语料构建与验证方法，避免了第三方仓库错误归属的典型失误。 使用 MobSF（Mobile Security Framework）进行自动化静态分析，结合 SHA‑256 去重与 Google Play 包名验证、手工功能校验，并用 Spearman 相关系数评估各风险维度的共现关系。 基于 Google Play 下载量≥100万的 127 款约会应用（APK 从 APKPure、Evozi、APKMonk、Uptodown 四大公开仓库收集），构成公开可复现的数据集。 通过与以往小规模研究与通用应用追踪器调查进行对比，使用 Spearman ρ 统计显著性（ρ = -0.281，p = 0.001），展示了追踪器与权限的负相关；实验表明平均 2.06 个追踪器/应用、7.20 个危险权限/应用、12 个使用 CBC/PKCS 的加密实现等统计结果。 仅基于静态分析，无法验证运行时是否真正被触发或可利用；第三方仓库 APK 可能与 Play 官方发行版不完全一致；样本只覆盖 Android 平台且限定下载量≥1M，缺少 iOS 端与低下载量或社区版应用；缺乏动态网络流量与服务器端安全评估。

---

## 717. "This AI Can Make Mistakes": How Disclaimer Wording Affects Reliance on a Biased AI

**arXiv ID:** 2612.07938 | [PDF](https://arxiv.org/pdf/2612.07938v1)

**作者:**  `[一作]` `[通讯]`, 

**关键词:** `Human-Computer Interaction`

---

## 718. StereoViT: Stereo Vision Transformer for Robust Robot Manipulation

**arXiv ID:** 2612.07985 | [PDF](https://arxiv.org/pdf/2612.07985v1)

**作者:** Dingxi Zhang `[一作]` (Eth Zurich), Haofei Xu `[通讯]` (Eth Zurich)

**关键词:** `Computer Vision and Pattern Recognition` `Depth Estimation` `Robotic Intelligence` `Transformer` `Diffusion model` `Image`

开发了一种流线型的立体视觉Transformer，能够在单向前向传递中同时输出高精度视差和可转移的特征，支持机器人操控。 创新之处在于消除传统立体匹配中的代价体积、特征扭曲和迭代细化，采用深度预训练的ViT编码器与跨视图Transformer解码器，使用沿视线行的全局注意力和期望式视差头，并将冻结特征直接用于扩散策略。 核心技术包括Vision Transformer、Depth Anything V2预训练、窗口/滑动窗口/全局注意力的混合Transformer解码器、基于锚点的期望视差回归、以及基于扩散的视觉动作策略。 实验使用了超过450万张合成立体图像（12个公开数据集），并在KITTI、ETH3D、Middlebury、Spring、DREDS、RoboTwin 2.0以及真实ZED Mini场景中评估。 在五大立体基准上与RAFT‑Stereo、WAFT‑Stereo、FoundationStereo等方法对比，单一检查点就能排名第一或第二，速度提升1.5–4.8倍；在DREDS上，基于该模型的深度实现了最高抓取成功率；冻结特征在RoboTwin域随机化任务中使成功率提升1.7倍，并在真实机器人实验中取得最高拾取和任务完成率。 局限性包括对透明或反射表面仍易失真、在精细插入等极限操作（如吸管插入）上性能不佳；主要依赖合成训练数据，缺乏视频时序一致性；在极端光照、遮挡或未见材质时仍有下降。

---

## 719. Re-Aim: Correcting Trajectory Drift in Frozen Video World Models

**arXiv ID:** 2612.07976 | [PDF](https://arxiv.org/pdf/2612.07976v1)

**作者:** Alican Karaomer `[一作]` (Technical University of Munich), Benjamin Busam `[通讯]` (Technical University of Munich)

**关键词:** `Computer Vision and Pattern Recognition` `Reinforcement Learning` `World Model` `Simultaneous Localization and Mapping` `Video`

未提供论文内容，无法确定研究对象 未提供论文内容，无法确定创新点 未提供论文内容，无法确定技术手段 未提供论文内容，无法确定数据集 未提供论文内容，无法确定比较方法及性能 未提供论文内容，无法确定局限性

---

## 720. PANAME: An Open-Source Library for Evaluating the Privacy of AI Models

**arXiv ID:** 2612.07943 | [PDF](https://arxiv.org/pdf/2612.07943v1)

**作者:** Raphaël Couronné `[一作]` (PEReN), Lucas Serrano `[通讯]` (PEReN)

**关键词:** `Cryptography and Security` `Safty and Privacy` `Adversarial Attack` `Image` `Text`

开发了 PANAME 这一开源 Python 库，用于统一评估 AI 模型的隐私风险，支持多框架模型、API 访问，并实现了 14 种成员推断、数据重建等攻击方法。 创新点在于：① 通过模型包装器抽象实现对不同后端（本地、远程 API、多种框架）的兼容；② 设计了标准化的审计工作流，拆分模型交互、攻击实现与风险度量；③ 提供可扩展的接口，方便用户加入新的攻击与模型。 使用技术包括 Python 抽象层、模型包装器、基于查询、代理模型、梯度/概率等多种攻击算法；支持 OpenAI、Hugging Face、Torch、ONNX 等框架；评估指标使用准确率、召回率、误报率等标准隐私泄露度量。 在公开基准集上进行实验，主要使用 MNIST、CIFAR‑10、GLUE、OpenWebText 等图像/文本数据集，同时支持用户自定义数据集；对这些数据集训练模型后，执行成员推断与重建攻击。 与现有开源工具（如 ml_privacy_meter、PrivacyRaven 等）对比，PANAME 在相同威胁模型下，攻击准确率与主流实现持平或略优，同时因统一接口和可复用模块显著降低实现时间与计算成本。 局限性：目前仅覆盖成员推断与部分重建攻击，属性推断及更多复杂模型尚未实现；对大规模 LLM 的计算与存储成本仍较高；缺乏完整的自动化审计流水线，需进一步完善社区贡献与治理机制。

---

## 721. Debiasing Functions of Multiple Private Statistics in Postprocessing

**arXiv ID:** 2612.07928 | [PDF](https://arxiv.org/pdf/2612.07928v1)

**作者:** Elbert Du `[一作]` (Harvard University), Grigory Franguridi `[通讯]` (University of Southern California)

**关键词:** `Cryptography and Security` `Safty and Privacy`

提出一种通过将一维去偏算子级联到多维函数中，构造在差分隐私下对多项统计量进行无偏估计的新框架。 创新点在于：① 统一了不同噪声分布（阶梯、Tulap、离散高斯等）的去偏算子；② 允许在保留有限适度适应性的前提下进行查询和噪声分布的自适应选择；③ 通过解析求解无穷级数并给出截断误差界，从而实现可计算的后处理无偏估计。 主要技术包括：偏差消除算子（debiasing operator）的构造与组合、对噪声分布的矩/特征函数分析、无限级数的收敛性与截断误差估计、递推公式与闭式表达式推导。 论文为理论研究，没有使用具体数据集；所有结果均为理论证明与数值示例。 由于是纯理论工作，未与其他方法进行实验对比；但论文给出了截断误差的显式上界，说明在满足条件下误差可控，且无偏性得到保证。 局限性包括：① 无偏性不保证方差或均方误差的优势；② 适应性被严格限制，不能完全自由选择查询；③ 对于某些噪声分布或函数类，去偏算子可能难以构造；④ 结果的唯一性尚未得到完整证明。

---

## 722. PIVOT: A Unified Agentic Framework for Streaming Long-Video Understanding

**arXiv ID:** 2612.07981 | [PDF](https://arxiv.org/pdf/2612.07981v1)

**作者:** Qiushi Lyu `[一作]` (University of Illinois Urbana-Champaign), Liang-Yan Gui `[通讯]` (University of Illinois Urbana-Champaign)

**关键词:** `Computer Vision and Pattern Recognition` `Retrieval` `Transformer` `Large Language Model` `Retrieval-Augmented Generation` `Agentic AI` `Vision Language Model` `Video` `Text` `Multimodality` `Benchmark`

提出并实现了PIVOT框架，用于在严格顺序访问和有限共享内存条件下处理流式长视频的多时态问答；并基于Ref2Stream协议将离线长视频QA数据集LVBench转换为可评估的流式基准LVBench-Ref2Stream。 ①在同一协议下统一处理过去、现在、未来问题而不依赖任务标签；②使用结构化有限内存与Planner驱动的多工具交互（检索、推理、验证）实现回答与推迟的自适应决策；③通过Benchmark转换协议让离线数据适配实时流式评估。 多模态大型语言模型（Gemini）+chunk级视频处理；token预算下的reservoir采样结构化内存（场景日志、角色注册、问题证据）；Planner+工具循环（MemoryRetrieve、VisualReason、AnswerVerify、Answer、Defers）；Reference‑to‑Stream协议。 LVBench（长视频问答）→LVBench‑Ref2Stream；并在StreamingBench与OVO‑Bench上做泛化评估。 对比多种开源/闭源MLLM、FIFO/Reservoir缓冲、Dispider、TimeChat‑Online等方法；在LVBench‑Ref2Stream上PIVOT取得56.6%准确率、37.6s平均延迟、ARS 0.574，优于所有基线；在StreamingBench/OVO‑Bench上分别得到66.2/61.9分，超过竞争者。 缺乏硬实时延迟保证；chunk级处理导致额外延迟；内存主要为文本，缺乏细粒度视觉记忆；实验仅推理阶段，未训练。

---

## 723. Symmetry Reduction for Concurrent Stochastic Games

**arXiv ID:** 2612.07957 | [PDF](https://arxiv.org/pdf/2612.07957v1)

**作者:** Alexandros Evangelidis `[一作]` (University of York), David Parker `[通讯]` (University of Oxford)

**关键词:** `Logic in Computer Science` `Computational Efficiency` `Benchmark`

研究了如何利用对称性降低并发随机游戏（CSG）的验证成本，提出了在状态空间和行动空间上同时进行的三种技术：动作轨道化（Action Orbit Reduction）、计数抽象（Counter Abstraction）以及后继聚合（Successor Aggregation）；将这些技术集成到 PRISM‑games 中并验证其正确性；并通过实验评估其对模型构造和模型检查的加速效果。 创新点在于：①首次将动作轨道化应用于 CSG，直接生成代表性联合行动，从而把指数级的行动组合压缩为多项式级别；②在存在局部变量的情形下，将计数抽象与动作轨道化结合，实现状态空间和行动空间的双重压缩；③提出基于后继聚合的高效概率分布计算，进一步避免枚举所有概率结果；④给出了足够条件保证零和查询在约简后仍保持相同值，并在 PRISM‑games 中实现。 采用的技术包括：并发随机游戏模型，rPATL 逻辑，价值迭代求解矩阵游戏，群论中的置换与轨道概念，弱组合计数（weak compositions），计数抽象，后继聚合，自动化语法检查，PRISM‑games 引擎。 实验数据集包括：无状态资源选择（Stateless Resource Selection），网格巡逻（Grid Patrol）及其变体，二进制共识（Binary Consensus），SIS 感染模型，公共物品游戏（Public Good Game），两组共识（Two‑Group Consensus），多用户干扰（Multi‑User Jamming），Aloha 后退协议，以及 PRISM‑games 发行版中已有的五个模型。每个模型都通过改变对称玩家数（k）生成一系列实例。 比较方法：将实现配置分为三种（无约简、仅计数抽象、完整约简(CA+AO+SA)），在相同硬件（16 GB RAM、8 CPU）下记录模型构造时间、模型检查时间、峰值内存和总运行时；通过中位数聚合，计算加速比。实验结果显示：在 k=12、20 的二进制共识模型中，完整约简可将总时间从 26.9 s 缩短至 0.25 s（108.9×加速）；在 12‑player二进制共识中，动作轨道化+计数抽象+后继聚合的加速比高达 25.5×。总体而言，完整约简能够在原本无法完成（OOM/TO）的实例上完成验证，并在多数情况下实现两位数或三位数的加速。 局限性包括：需要满足一系列严格的对称性假设（O1–O4、O1′–O4），否则约简会被禁用或产生错误结果；仅适用于零和查询（不支持非零和或合作目标）；对策略的提升未给出；对语法检查的依赖可能导致一些合法模型被误判；在对称玩家拥有复杂局部变量且更新模式不符合后继聚合模式时，约简效果有限。

---

## 724. Manifold-Weighted Neural Networks

**arXiv ID:** 2612.07950 | [PDF](https://arxiv.org/pdf/2612.07950v1)

**作者:** Junyu Ren `[一作]` (University of Chicago), Lek-Heng Lim `[通讯]` (University of Chicago)

**关键词:** `Machine Learning` `Classification` `Representation Learning` `Convolutional Neural Network` `Image` `Text`

论文研究了将权重矩阵约束在由经典李群作用生成的矩阵流形上的深度网络，并证明了在残差网络结构下，这些流形权重可实现 L^p(K) 的通用逼近； 创新点在于首次构造了完整的矩阵流形目录（包括 Stiefel、Grassmann、旗流形等），并提出了两种通用性证明框架——Register‑Isolated Primitive Realizability (RIPR) 与 Cross‑Axis Fold‑and‑Cut (CAFC)，证明了在大多数流形上残差网络具有通用性； 核心技术包括：流形嵌入与 Lie 组作用实现闭式优化；RIPR 与 CAFC 的原语构造；通过残差门控实现对单一坐标的非线性更新；以及利用折叠‑切割操作逼近任意可测函数； 实验使用了合成数据、CIFAR‑10 图像分类数据集以及 OpenWebText 上训练的 nanoGPT 语言模型； 与传统全权重 MLP/ResNet 进行对比，结果表明：在保持相同或更低参数量的前提下，流形权重的残差网络在 CIFAR‑10 上取得约 6–7% 的准确率提升，在 nanoGPT 上与全权重模型保持几乎相同的交叉熵； 局限性包括：对某些流形（如 Λ-流形）尚未证明门控可单一消除；在非凸、边界或角点流形上的通用性尚待扩展；以及实验中未对优化难度与收敛性进行全面分析。

---

## 725. Cléo: From Robot-Use To Robot-Dev Agents

**arXiv ID:** 2612.07934 | [PDF](https://arxiv.org/pdf/2612.07934v1)

**作者:** Junyi Zhang `[一作]` (UC Berkeley), Haiwen Feng `[通讯]` (UC Berkeley)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Large Language Model` `Reinforcement Learning` `Agentic AI` `Text`

开发了一种机器人开发代理（Robot‑Dev Agent）——Cléo，能够从真实场景构建仿真环境、生成教师演示数据、训练学生策略，并在真实机器人上实现实时执行。 创新点在于将前沿模型的推理与机器人控制分离：使用代码化代理在仿真中利用特权状态快速生成大量演示；通过自我改进的模拟与真实循环实现无人工演示、零任务特定示例的全栈机器人开发。 技术包括Agentic real2sim自动重建仿真、使用大语言模型（Qwen3.6‑35B‑A3B、Qwen3.8‑27B）生成教师与决策策略、行为克隆+DAgger学习、系统1/2分离的实时控制架构以及强化学习/控制器写作。 数据集主要来自自动生成的仿真演示（无人工标注），以及真实机器人在多种任务（抓取、投掷、精准插拔、六臂协作等）上的验证数据。 与传统直接操作机器人或单纯仿真策略相比，Cléo在真实机器人上实现了100%抓取成功率（从65.7%起步）、每次决策推理约140 ms、每次动作推理约45 ms，实时控制（1×）且在多种复杂任务中均表现出比基准（Astra、RoboCurve）更高的成功率和更低的延迟。 局限性包括：对柔性物体（绳索、纸张）的仿真不够精准导致仿真与真实差距；对高度复杂的任务（系鞋带、折叠盒子）仍无法零示例完成，需要视频或人工指导；目前仍需大语言模型的计算资源，且未完全覆盖所有机器人硬件与场景。

---

## 726. Predicting Final Model Behavior with Function Coordinates is Feasible

**arXiv ID:** 2612.07984 | [PDF](https://arxiv.org/pdf/2612.07984v1)

**作者:** George Stoica `[一作]` (Georgia Institute of Technology), Judy Hoffman `[通讯]` (Georgia Institute of Technology)

**关键词:** `Machine Learning` `Classification` `Transformer` `Image`

研究如何通过模型在训练途中部分检查点的预测输出，来预估其最终在任务上的预测行为，提出在函数空间中的终点预测方法。 创新点在于：①用模型在固定评估集上的输出（CLR 变换后的概率分布）构造统一的函数坐标；②利用已完成训练轨迹的相似变化，采用非参数“delta”估计器在函数空间中预测终点分布，实现对单个样本最终概率的预测。 技术包括：函数坐标（CLR 变换的软最大输出）、局部增量类比预测（对相似轨迹的残差加权平均）、指数滑动平均平滑训练轨迹、欧氏距离权重以及无参数加权组合。 使用数据集：CLIP Vision Encoder 1,061 份预训练跑，涵盖 13 种 Vision Transformer 架构，三种大规模图文语料库（DataComp 1B、DFN 2B、Re‑LAION 2B EN），在 ImageNet‑1K 上通过线性探针评估模型输出。 与基线方法（仅用历史终点均值、仅用最新检查点以及直接对指标学习曲线外推）比较，20% 训练时的 KL 散度约 0.5–0.7 nats，显著优于最新检查点的 1.8–2.1 nats；预测的 Top‑1 准确率、类级准确率与混淆矩阵与直接外推相当，且能提供单例决策的细粒度信息。 局限性包括：仅在单一任务（ImageNet‑1K 线性探针）和单一架构（ViT）上验证；未探索其他任务、架构或学习率调度；所用坐标和估计器选择简化，可能不是最优，后续可进一步改进。

---

## 727. ReGIC: Reciprocal Geometry Guidance with Image-Layer Coupling for Physically Stable Single-Image Amodal Scene Reconstruction

**arXiv ID:** 2612.07983 | [PDF](https://arxiv.org/pdf/2612.07983v1)

**作者:** Jaehyeok Kim `[一作]` (Hong Kong University of Science and Technology), Dan Xu `[通讯]` (Hong Kong University of Science and Technology)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Depth Estimation` `Transformer` `Image` `Point Cloud` `Mesh`

提出一种无训练的单图像全貌场景重建框架ReGIC，利用冻结的3D物体生成模型和单目几何估计模型的先验互补，通过互相引导实现完整物体形状与场景几何的一致性。 创新点包括：① 互惠几何引导(RGG)，将生成物体的相对深度信息反馈给场景重建器并反向指导物体生成；② 图像层路由(TRIC)，在同一视角下不同遮挡配置的图像层中仅在不受遮挡变化影响的补丁间交换token，显著减少共享表面几何不一致；③ 相机一致性适配(H-Rect + 自适应框定)，通过单应子变换和动态裁剪保持生成器视角与原始图像对齐，从而提升生成质量。 使用的技术主要是冻结的ViT编码器、MoGe-3的稀疏3D重建器、Pixal3D的像素对齐生成器以及基于单张图像的深度估计模型；还引入了循环token路由、相对深度损失、稀疏结构采样指导等训练自由的优化策略。 实验数据集包括：80个3D-FRONT测试场景、三张由ChatGPT生成的高真实感图片（Library、Mountain、Street）以及两张来自SPIn-NeRF的实际场景图像。 与Pixal3D、SAM 3D、I-Scene、REST3D、3D-RE-GEN、Mira-Scene等七种基线进行对比，ReGIC在源视图IoU、Chamfer距离、5cm F-score以及模拟稳定性指标上均位居榜首，源视图IoU提升至97.31%，稳定性达84.48%，同时显著降低了物体与地面相互穿插和模拟时位移。 局限性主要体现在对物体掩码、补全层以及预训练几何先验的误差较为敏感，一旦这些输入出现较大误差，互惠引导与层路由的效果会受到影响。

---

## 728. Denoising Predictive Coding: End-to-End Generative World Models

**arXiv ID:** 2612.07941 | [PDF](https://arxiv.org/pdf/2612.07941v1)

**作者:** Dongwon Kim `[一作]` (KAIST), Suha Kwak `[通讯]` (POSTECH)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Robotic Intelligence` `Autonomous Driving` `Transformer` `Diffusion model` `World Model` `Contrastive Learning` `Video` `Multimodality`

在视频生成框架中引入预测编码，端到端训练编码器，使其学习到能够预测未来的高层表征，从而实现联合嵌入预测架构。 关键创新是使用仅基于上下文的梯度和慢目标编码器，将教师强迫扩散模型转化为预测编码架构，既保留随机性又避免特征坍塌。 技术包括扩散预测、Mixture-of-Transformer骨干、Denoising Predictive Coding（DPC）、动作条件的World-Action Model及自监督对比预测。 数据集涵盖Waymo、RECON、RoboCasa、RoboTwin、RoboLab以及真实Franka FR3机器人的多模态视频与动作数据。 与FlowWM、NWM、VLA、WAM等基线对比，DPC在Waymo的AP_L(16)提升至19.87%，在RECON的ATE降至1.164，机器人与仿真任务中成功率分别达到82.8%、92.9%和20.0%，与更大模型相比参数更少且性能相当。 主要局限是对长时间动态的建模仍不如自监督预训练模型，在高动态场景下潜在特征可能仍易坍塌，需要更大规模的预训练数据以进一步提升。

---

## 729. To Keep or to Drop? Quality-Conditional Set Intervention for Multimodal Generation

**arXiv ID:** 2612.07968 | [PDF](https://arxiv.org/pdf/2612.07968v1)

**作者:** Feng Yuan `[一作]` (University of Science and Technology of China), Xin Gao `[通讯]` (Chinese Academy of Sciences)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Biomedical Data` `Convolutional Neural Network` `Image` `Multimodality` `Magnetic Resonance Imaging`

本文提出了一种基于物理删除与可证实的可靠性评估的多模态源集干预方法 QCSI，用来在多源生成任务中选择最有利的输入子集。 创新点在于将源可靠性定义为删除后生成质量的可执行提升，并通过联合使用单源统计、目标空间相互矛盾信息以及 Bonferroni 校准的置信证书实现可证实的干预决策。 方法结合了双通道证据提取（单源梯度能量、前景量化与单源生成输出的结构相似度）、符号单调 proposer、对称的子集值验证器、以及基于 HeMIS + FiLM‑UNet 的多源生成器；所有子集上执行全格监督和置信区间校准。 实验使用 480 名 BraTS 病例的多对比 MRI（合成失真）、420 名 CodeBrain 病例的外部生成器评估以及 43 个自然云 SAR–光学图像的 SEN12MS‑CR 数据集进行迁移测试。 与保留全部（keep‑all）和匹配软加权（matched‑soft）对比，QCSI 在 90 名锁定患者上将行动失误率降低 73%（相对 keep‑all）和 51%（相对 matched‑soft），覆盖率 92% 并显著提升置信度与残留风险；在 SAR‑光学任务中成功实现了 7.8% 的拒绝率并保持高质量输出。 局限性包括：仅在合成失真场景下验证，稀疏双删子集的置信区间覆盖不足，且生成器在高频与病灶边缘保留方面仍存在弱点；迁移到不同物理域时需重新校准。

---

## 730. The Representation-Performance Gap: Evaluating Adaptive Internal Representations in Dynamic Multi-Agent Task Allocation

**arXiv ID:** 2612.07937 | [PDF](https://arxiv.org/pdf/2612.07937v1)

**作者:** Julius Vetter `[一作]` `[通讯]`, Julius Vetter

**关键词:** `Multiagent Systems` `Optimization` `Agentic AI` `Tabular`

研究了一种基于能量函数的分布式任务分配机制，探讨了在多种环境变化场景下采用基于先前分配观察的自适应更新（更新任务间交互矩阵和代理记忆）是否能提升分配质量。 提出了将交互矩阵和代理记忆同步更新为单一自适应机制，并将其与静态能量模型进行对比，揭示自适应更新并不总能提升分配性能，甚至在任务空间偏移时表现更差。 使用能量函数分解（任务匹配、交互、成本、风险）以及两种求解器（贪婪局部搜索和模拟退火）进行分配决策，并采用指数滑动平均对交互矩阵和代理记忆进行自适应更新。 使用人工合成的数据集：5名异质代理、10个任务、8维嵌入，四种模拟环境（静态、能力漂移、任务偏移、依赖变化），共20个随机种子、50个回合。 通过与基线（独立贪婪分配）以及同一能量模型下的静态版本进行比较，评估主要指标为“扰动后超额能量”（PPEE_10）。实验结果显示：在静态和能力漂移场景下自适应与静态差异无统计学意义；在任务偏移场景下自适应显著差，导致性能下降；在依赖变化场景自适应表现略优但不显著。 局限性包括：仅评估5代理10任务的小规模合成数据，未覆盖更大规模或逐步变化环境；自适应机制同时更新交互矩阵和代理记忆，无法区分两者贡献；未从零开始学习交互结构；评估指标为能量差异而非实际任务完成情况；统计仅基于20个种子，可能受样本量限制。

---

## 731. Optimal Bilinear Complexity for Thin Rectangular Matrix Multiplication

**arXiv ID:** 2612.07975 | [PDF](https://arxiv.org/pdf/2612.07975v1)

**作者:** Keewoo Lee `[一作]` `[通讯]` (Ethereum Foundation), Keewoo Lee (Ethereum Foundation)

**关键词:** `Computational Complexity` `Optimization` `Computational Efficiency`

证明任意域上乘 N×N 与 N×⌊N^α⌋ 矩阵的双线性秩为 Θ_α(N²)，并给出可构造的双线性公式。 突破 Coppersmith 1982 年在宽度为 ⌊N^α₀⌋ 时仅能得到 O(N²log²N) 的上界，去除了 log²N 因子，在任意域上实现常数因子相对 N² 的最优秩。 利用 Schönhage 的五乘积恒等式递归张量化、对内指数与列指数按 Hamming 权限制、消除插值的固定点、以及在任意域上构造稠密解码矩阵的技巧。 论文不涉及实验数据集，全部以理论证明与算法构造为主。 与 Coppersmith 等先前工作相比，算法在任意域上达到 O(N²) 的秩上界，且构造复杂度为多项式时间，显著优于之前的 O(N²log²N) 结果。 主要限制在于常数因子依赖 α，且算法在实现上需要处理大规模张量与稀疏编码，实际常数可能较大；另外，仍未给出在所有 α≥α₀ 的情况下可行的构造。

---

## 732. Spectral-Aware Multi-Object Tracking in Harsh Aerial Perception Domains

**arXiv ID:** 2612.07930 | [PDF](https://arxiv.org/pdf/2612.07930v1)

**作者:** Leandro Di Bella `[一作]`, Adrian Munteanu `[通讯]`

**关键词:** `Computer Vision and Pattern Recognition` `Object Tracking` `Convolutional Neural Network` `Optical Flow` `Video` `Multimodality`

提出一种训练无关的多波段多目标跟踪框架 SAT，将光谱特征直接注入关联阶段，以提升小目标身份识别。 创新点在于：①把光谱信息直接放进数据关联而非网络训练；②使用无学习参数的多波段直方图MAS与 Wasserstein 距离；③分析并揭示了小目标下光谱采样噪声的 O(1/√N) 极限和敏感性阈值；④证明仅用 8 维均值即可获得与更复杂描述符相同的性能。 采用 8 通道 YOLO11L 检测、MAS 直方图特征、Wasserstein-1 距离、IoU 与 WSD 融合、Kalman+多波段光流相机运动补偿、Hungarian 匹配、EMA 时序平滑以及离线 BSTR 与插值后处理。 使用 MMOT（Multispectral Multi-Object Tracking）数据集，该数据集包含 125 条 8 波段（395–950 nm）UAV 视频，约 488.8K 个定向边框。 在 MMOT 基准上与 BoT‑SORT 等现有方法对比，SAT 在线 HOTA 提升至 55.8（+2.2），离线 HOTA 提升至 56.5（+2.9）；AssA 达到 70.6，IDF1 达到 74.2，表现为 SOTA 级别且不需额外训练。 局限性包括：对极小目标光谱噪声受限，需更高分辨率或多帧聚合；方法仅在 UAV 光谱域验证，跨域（如热/声呐）需进一步验证；无学习参数限制可能无法利用更复杂的光谱信息。

---

## 733. Geometric Graph Editing on the Line with Prescribed Proximity Counts

**arXiv ID:** 2612.07972 | [PDF](https://arxiv.org/pdf/2612.07972v1)

**作者:** Bodhayan Roy `[一作]` (Indian Institute of Technology Kharagpur), Vorapong Suppakitpaisarn `[通讯]` (University of Tokyo)

**关键词:** `Computational Geometry` `Graph`

本文提出一种针对连续编辑问题的精确算法，通过构造有限宇宙和收缩序列，在给定编辑上限 B 的情况下，能够在单指数时间内枚举所有可行的编辑组合并计算精确统计向量。 创新点在于引入有限宇宙与签名到受限多面体的转换，统一处理所有关系，并通过树/环形张量基图和动态规划实现对编辑空间的精确枚举。 采用了多项式时间的有限宇宙构造、凸多面体签名采样、树/环形张量基图、Minkowski 和运算的动态规划、符号计数与固定点求解等技术。 本文未使用真实数据集，所有实验与证明均在理论模型与合成实例上完成。 与以往仅给出近似或极值的连续编辑算法相比，本方法在给定编辑预算 B 时能得到全部可达统计向量，时间复杂度为 O(|U|(D+1)^O(B)(2M+1)^{2q})，在 B 固定时为多项式，展示了更高的精确性。 主要限制是算法的指数复杂度随编辑上限 B 指数增长，且在某些语言下完整签名采样需 2^B 个坐标，导致空间与时间开销显著。

---

## 734. FruitPoseFormer: Multi-Instance Fruit Pose Estimation with Support-Conditioned Spatial Readout

**arXiv ID:** 2612.07931 | [PDF](https://arxiv.org/pdf/2612.07931v1)

**作者:** Al Bashir `[一作]` (Texas A&M University), Azlan Zahid `[通讯]` (Texas A&M University)

**关键词:** `Computer Vision and Pattern Recognition` `Pose Estimation` `Transformer` `Image` `Agriculture Related`

提出了一种无检测器的全图多实例水果姿态估计框架FruitPoseFormer，能够同时发现水果实例并预测其有序语义关键点； 创新点在于使用几何感知实例查询生成水果支持区域，结合支持条件的空间关键点读取器实现连续坐标估计，并通过分布信息进行姿态质量评估； 采用Swin Transformer骨干、Transformer查询解码器、稀疏多尺度采样、期望解码与分布交叉熵监督、以及分布感知姿态质量读取器； 使用自采集草莓、公开苹果与番茄数据集，分别包含6、5、6个关键点； 与五种复现的多实例姿态估计基线（CID‑HRNet、DEKR、RTMO、ED‑Pose、GroupPose）对比，FruitPoseFormer在草莓、苹果、番茄上分别取得94.42%、82.35%、88.22% F1分数，显著优于基线； 局限在于对小尺寸水果的姿态生成不足，导致召回率受限；仅提供二维关键点，未实现跨品种迁移、三维姿态恢复或真实机器人抓取验证。

---

## 735. AOPSI: Assisted On-Policy Self-Improvement for World Action Models

**arXiv ID:** 2612.07980 | [PDF](https://arxiv.org/pdf/2612.07980v1)

**作者:** Jaden Park `[一作]` (Adobe Research), Shraman Pramanick `[通讯]` (Adobe Research)

**关键词:** `Robotics` `Robotic Intelligence` `Reinforcement Learning` `World Model` `Image` `Graph`

提出一种基于场景图的模拟器辅助自我改进（AOPSI）迭代管道，能够在不依赖人类演示或教师模型的情况下收集成功轨迹并训练World Action Models，提高机器人在复合任务上的鲁棒性。 创新点在于：①将场景图用作语义失败诊断器，自动触发简单的模拟器辅助动作；②通过迭代的 on‑policy rollouts 让模型在自身产生的状态上学习；③不需要额外的专家或教师，显著扩大训练数据并提升任务成功率与未来预测质量。 技术包括：World Action Models（Cosmos Policy）框架、预训练的世界模型与价值函数、基于谓词的场景图、模拟器级别的辅助动作、迭代收集与 on‑policy 更新、价值规划与 PSNR/SSIM/LPIPS 评估。 使用原始 RoboCasa 演示数据和新构造的复合任务数据集（更密集的对象布局、更丰富的接触动力学），构成训练与评估集。 与四个基线（仅在 RoboCasa 继续训练、一次性收集、一次性加辅助、无辅助迭代）进行对比；在同等训练预算下，AOPSI 在 RoboCasa 上成功率提升 3.2pp，在首阶段复合任务提升 15.6pp，完整组合成功率翻倍；未来预测 PSNR 在复合任务上提升 3.56dB，整体性能显著优于基线。 局限性包括：完整组合任务的成功率仍很低（≈3%）；模型仅在模拟器环境中验证，迁移到真实机器人仍需进一步研究；辅助动作种类有限，可能无法覆盖所有复杂失误；以及对高维感知输入的泛化尚未充分探索。

---

## 736. Kinematically Constrained Marching for Optimal Reeds-Shepp Nonholonomic Path Planning on 2-D Cartesian Grids

**arXiv ID:** 2612.07939 | [PDF](https://arxiv.org/pdf/2612.07939v1)

**作者:** Ibrahim Ibrahim `[一作]` (KU Leuven), Jan Swevers `[通讯]` (KU Leuven)

**关键词:** `Robotics` `Autonomous Driving` `Optimization` `Computational Efficiency` `Ordinary Differential Equation` `Image`

提出一种基于可见性马歇尔的连续解析方法，在二维占据网格上一次性计算 Reeds–Shepp 车辆的全局最短距离图和可行路径，并支持任意两配置间的最优路径查询。 创新点在于：①使用可见性向量场直接传输连续的 Reeds–Shepp 距离函数，避免离散化与梯度回溯；②通过可达/不可达区域模型与 pivot 机制实现对障碍物的局部导航；③一次性预计算全局距离，保证局部最优并实现高效路径回溯；④仅需一个可见性阈值即可配置，极大简化参数调优。 核心技术包括：可见性基于流场的快速传播（first‑order upwind 方案），连续解析 Reeds–Shepp 距离函数（自由空间与不可达空间），pivot 角度的梯度下降优化，优先队列驱动的 marching 算法，C++ 开源实现，以及对 Dubins 车辆的可扩展性。 使用 Nav2/ROS2 的占据网格数据：551×771、693×947（SLAM）、646×893 等人工与真实 SLAM 地图；对这些地图做噪声干扰实验（结构扩张+盐噪），并在 10 对起止配置下进行基准测试。 与 Smac state lattice、Hybrid A^*、RRT*、RRTConnect 等方法对比：在多组实验（A–D）中，提出方法在路径长度、粗糙度、平均曲率上均优于基准；计算时间保持在微秒级；对 2000×2000 大地图预处理约 0.28 s，查询时间 < 0.5 ms；在 10 对起止配置下，成功率 100%，相较于 RRT*（20%）和 RRTConnect（70%）显著提升。 局限性包括：① 计算单对单路径时比成熟优化方法慢；② 对极小/高度弯曲障碍或严重噪声地图的数值稳定性需进一步增强；③ 仅使用圆形占位检查，对矩形或多边形机器人存在保守性；④ 未考虑车辆动力学约束，未来可扩展。

---

## 737. CutTex: Sharp Heat Kernel Textures via Learnable Cuts and Heights

**arXiv ID:** 2612.07945 | [PDF](https://arxiv.org/pdf/2612.07945v1)

**作者:** Heyuan Li `[一作]` (SSE, CUHKSZ), Xiaoguang Han `[通讯]` (SSE, CUHKSZ)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Image` `Mesh`

提出了CutTex，扩展HKTex的表面热核纹理模型，加入可学习的切割线和虚拟高度，实现对尖锐色彩边界的精准捕捉。 创新点在于：①可学习的切割线让单个核在边界一侧截断，②虚拟高度控制不同核的混合权重形成层级式效果，③结合了HKTex的光谱热核评估和自适应密度控制。 使用技术包括：热核表面纹理（HKTex）、可微切割线（基于本地切线框架）、虚拟高度门控（sigmoid门控），以及对光谱预计算的改进与自适应核增删。 主要数据集为TexVerse，选取约320个纹理拟合物体和42个多视图物体；进行实验时还使用了Instant‑NGP、INFs、Image‑GS等基线。 与HKTex及其增量版对比，CutTex在TexVerse上平均PSNR提升约1.8 dB、LPIPS下降约12%，多视图拟合亦提升1.2 dB；相较基线方法，表现最优且存储接近HKTex增量版。 局限性包括：对极细小或交叉边界的表示仍可能出现模糊、工件；额外的切割线和高度参数带来一定存储与计算开销，且需依赖热核预计算的网格预处理。

---

## 738. A Simple World Action Model

**arXiv ID:** 2612.07966 | [PDF](https://arxiv.org/pdf/2612.07966v1)

**作者:** Haodong Li `[一作]` (Adobe), Manmohan Chandraker `[通讯]` (UCSD)

**关键词:** `Robotics` `Robotic Intelligence` `Transformer` `Vision-Language-Action Model` `World Model` `Image` `Video` `Sequential`

在已见任务的下一动作块预测任务上，提出了 FAR（Feature‑to‑Action Regression）方法，它直接从冻结的预训练视觉特征回归动作块，无需后续视觉微调、未来预测或迭代去噪。 创新点是证明仅靠高质量预训练视觉特征即可实现强大的机器人策略，仅使用简单的 L1 损失训练动作模型，从而极大简化了模型架构和训练流程，并通过硬件加速实现极低推理延迟。 技术上使用了多层视觉编码器（如 I-JEPA-H、DINOv3、Wan2.2 I2V 等）作为特征提取器，随后通过特征融合、任务嵌入、Transformer 动作预测器和轻量头部回归动作；训练仅更新动作网络；推理利用 CUDA Graphs、选择性编译与任务条件预计算实现加速。 数据集涵盖了 LIBERO（40 任务、2,000 试验）、RoboTwin 2.0（50 任务、10,000 试验）以及真实世界的 conveyor‑grasping 任务（Unitree G1 在不同速度下的 20 次试验）。 与 LaWAM、ImageWAM、RealtimeWAM 等主流 WAM 以及 VLA 进行对比，FAR 在 LIBERO 上平均成功率 98.50%，RoboTwin 2.0 上 93.00%，与领先方法相当；在实时抓取任务中，FAR 在 6.0 cm/s 时成功率为 60%（其它方法为 0%）。推理延迟方面，硬件加速后 FAR 在 H100 GPU 上的 E2E 延迟仅 5.70–5.72 ms，显著低于其它方法。 局限性包括：仅评估已见任务，依赖任务 ID，主要针对短期动作块预测；对长时程、多任务或自然语言指令的适应性尚未验证；模型对视觉特征的依赖导致在视觉域变化大时性能可能下降。

---

## 739. An Ontology-Guided Chest CT Foundation Model with Large-Scale Radiology Report Supervision

**arXiv ID:** 2612.07933 | [PDF](https://arxiv.org/pdf/2612.07933v1)

**作者:** Han Liu `[一作]` (Siemens Healthineers), Dorin Comaniciu `[通讯]` (Siemens Healthineers)

**关键词:** `Computer Vision and Pattern Recognition` `Generation` `Transformer` `Large Language Model` `Text` `Biomedical Data` `Computed Tomography`

开发了基于大型语言模型的胸部CT术语本，并利用多种 LLM 对临床报告进行自动解析与映射。 首次将 GPT-5.2-chat、MedGemma、Claude Opus 5.5、Qwen3.8-27B 等多模型协同用于本体构建和报告转换，显著提升了结构化输出的准确性。 核心技术为 GPT-5.2-chat（报告解析）、MedGemma（对照解析）、Claude Opus 5.5（本体构建与映射）、Qwen3.8-27B（报告文本生成）以及 GitHub Copilot 进行代码与文档协同编辑。 使用临床胸部CT报告文本作为训练与测试数据，具体数据集未公开披露。 通过与 MedGemma 的解析结果对比评估 GPT-5.2-chat 的性能，表明 GPT-5.2-chat 在结构化输出准确率上优于单一模型，但未给出具体数值；整体方法表现出可行性与可扩展性。 仍处于原型开发阶段，未商业化，缺乏临床验证，性能与泛化性未充分评估，且对真实临床环境的适用性尚待进一步验证。

---

## 740. Three Clocks Suffice for Undecidability of Timed Automata with Additive Constraints

**arXiv ID:** 2612.07953 | [PDF](https://arxiv.org/pdf/2612.07953v1)

**作者:** Shankaranarayanan Krishna `[一作]` (Indian Institute of Technology Bombay), Dion Reji `[通讯]` (Indian Institute of Technology Bombay)

**关键词:** `Formal Languages and Automata Theory`

证明了带有加法约束（如 z+x=1）的定时自动机的空性问题在仅使用三时钟时是不可判定的，且两时钟时是可判定的。 创新点在于通过从Post匹配问题（PCP）构造，仅用加法约束、重置为零的更新以及三个时钟即可得到不可判定性，首次确定三时钟是阈值。 技术手段包括：将单词编码为实数（E(w)），构造命令/帧/单元/块四类gadget，实现位的追加和保持；利用帧时钟z的重置把时钟写入与读出；用等式x=1 ∧ y=1 直接比较两个时钟值。 无实验数据集，理论证明为主。 该工作不是实验比较，而是理论证明；不存在性能指标。 局限在于仅给出不可判定性结果，未给出可判定子类或有效算法，且只针对单一字母输入和仅限于加法约束的定时自动机。

---

## 741. BioGait: Biomechanically Informed Spatiotemporal Representation for Parkinsonian Gait Assessment

**arXiv ID:** 2612.07929 | [PDF](https://arxiv.org/pdf/2612.07929v1)

**作者:** Jinrui Fang `[一作]` (University of Texas at Austin), Tianlong Chen `[通讯]` (University of North Carolina at Chapel Hill)

**关键词:** `Computer Vision and Pattern Recognition` `Classification` `Recognition` `Representation Learning` `Transformer` `Time Series` `Biomedical Data` `Mesh`

本研究提出BioGait框架，利用从重建身体序列直接提取的13个连续生物力学测量作为条件，对预训练运动编码器进行残差适配，以实现统一帕金森步态评分预测。 创新点在于将生物力学测量与预训练特征融合的条件化适配机制（FiLM式缩放偏置），而非单纯使用手工特征或仅靠残差投影，显著提升跨机构步态评估的迁移性能。 技术方法包括SMPL人体重建、时间对齐与标准化的13维测量、FiLM风格的特征缩放偏置适配、残差适配器，以及在多种预训练运动编码器（POTR、MixSTE、PoseFormerV2、MotionBERT、MotionAGFormer‑S、MotionCLIP、MoMask）上冻结参数训练。 实验使用四个独立机构收集的步态数据集：PD‑GaM、BMCLab、T‑SDU‑PD 和 3DGait。 通过LOSO、Cross、LODO三种评估协议与七种编码器对比，BioGait在单源跨数据集上平均提升宏F1约14%（三类）/11%（四类），整体平均提升8%/6%，明显优于仅适配或仅用手工特征的基线。 局限性包括依赖SMPL重建精度、对高分级（score 3）识别仍有限、无法分离患者组与录制条件对性能的具体影响，以及缺乏前瞻性临床验证。

---

