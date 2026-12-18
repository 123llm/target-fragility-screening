# 中文版术语表（ESWA 稿英译中统一用语）

| English | 中文 |
|---|---|
| vision-language model (VLM); large vision-language model (LVLM) | 视觉-语言模型；大型视觉-语言模型（LVLM） |
| source / target (model) | 源模型 / 目标模型（上下文明确时可简称"源""目标"） |
| encoder family | 编码器族 |
| same-encoder pair / cross-encoder pair | 同编码器配对 / 跨编码器配对 |
| same-family / cross-family | 同族 / 跨族 |
| pair (source–target) | 配对 |
| answer flip; flip rate | 答案翻转；翻转率 |
| clean-correct questions | 干净图像上回答正确的问题 |
| trivial baseline; best trivial baseline $b^\ast$ | 平凡基线；最优平凡基线 $b^\ast$ |
| frozen (protocol, selections, test) | 冻结的（协议、选择、检验）；"frozen before evaluation" = 在评估前冻结 |
| pre-registered (only where the English says so) | 预注册 |
| non-superiority margin $\delta$ | 非优越性界值 $\delta$ |
| superior / no increment / inconclusive (verdicts) | 优越 / 无增益 / 不确定 |
| gain $g$ | 增益 $g$ |
| decision margin; clean margin (F3) | 决策间隔；干净样本决策间隔 |
| noise sensitivity; random probe; noise probe (F4) | 噪声敏感性；随机探测；噪声探测 |
| Jacobian spectral summaries (F1) | 雅可比谱统计量 |
| oracle coupling (F2) | 神谕耦合 |
| matched surrogate; surrogate flip rate | 匹配替代扰动；替代扰动翻转率 |
| adversarial excess $y-y_{\mathrm{sur}}$ | 对抗超出量 |
| adversarial structure; alignment | 对抗结构；对齐 |
| structure-free / structure-independent | 无结构的 / 与结构无关的 |
| transfer-enhanced attack; ensemble | 迁移增强攻击；集成攻击 |
| held-out target; held-out model family | 留出目标；留出模型族 |
| calibration split / evaluation split | 校准集 / 评估集 |
| design questions / evaluation questions | 设计问题 / 评估问题 |
| encoder-level attack (A-enc) / end-to-end attack (A-e2e) | 编码器级攻击（A-enc）/ 端到端攻击（A-e2e） |
| post hoc | 事后（分析） |
| variance decomposition; variance share | 方差分解；方差占比 |
| effective RMS; energy share | 有效 RMS；能量占比 |
| bootstrap replicate | 自助法重抽样 |
| Holm correction | Holm 校正 |
| seed | 随机种子 |
| input resolution | 输入分辨率 |
| deployed model / deployed system | 部署模型 / 部署系统 |
| yes/no question | 是/否问题 |
| risk assessment; screening | 风险评估；筛查 |
| first-order view | 一阶视角 |
| perturbation budget | 扰动预算 |
| question–image pair | 问题-图像对 |
| fragility | 脆弱性 |
| target-fragility screening (TFS) | 目标脆弱性筛查（TFS） |
| TFS margin score (F3) | TFS 决策间隔分数（F3） |
| TFS noise-probe score (F4) | TFS 噪声探测分数（F4） |
| source-side predictor; rival | 源端预测量；对照方法 |
| calibration; frozen settings $\Theta$ | 校准；冻结设置 $\Theta$ |
| screen (verb) / screening run | 筛查 / 筛查运行 |
| sign noise; noise draws $K$ | 符号噪声；噪声抽样次数 $K$ |
| hash gate; write-once file | 哈希门控；一次性写入文件 |
| reference attack | 参考攻击 |
| ablation | 消融 |
| methodology / experiments | 方法 / 实验 |
| land cover | 土地覆盖 |
| intraclass correlation (ICC) | 组内相关系数（ICC） |
| Spearman correlation $\rho_S$ | Spearman 相关 $\rho_S$ |

固定不译：模型名（LLaVA-1.5、InstructBLIP、BLIP-2 OPT、BLIP-2 T5、MiniGPT-v2、Qwen2-VL、InternVL2.5、GeoChat）、编码器名（EVA ViT-g、CLIP ViT-L/14、QwenViT、InternViT）、数据集名（EarthVQA、RSVQA-LR）、F1–F4、N1/N2/N3/D1、RQ1–RQ3、PGD、MI-DI、IAAFT、AUROC、ICC、RMS。
