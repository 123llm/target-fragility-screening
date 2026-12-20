# DECISIONS — 冻结定义、数据划分、预算/seed、版本

> 本文件记录**已冻结**的决策与**待冻结**的决策。冻结后修改必须显式记入「变更记录」并说明原因。
> 最后更新：2026-10-12（S3 gate）

## A. 已冻结（S1 / S2）

### A0. 工具链（S2 补装并实测）
- **LaTeX 已装**：TeX Live 2025/Debian，`IEEEtran.cls` 与 `IEEEtran.bst` 均可用。
- **编译链路实测通过**：`\documentclass[lettersize,journal]{IEEEtran}` + `\bibliographystyle{IEEEtran}` + `booktabs`，0 错误，letter 尺寸。
- **poppler-utils 已装**：`pdftotext`/`pdfinfo` 可用。
- **仍缺地理栈**（rasterio/GDAL/geopandas/shapely/pyproj）——GeoTIFF 继续用 `tifffile` 手算，除非另行批准安装。
- 文献核查**必须用 `mcp__anyfetch__fetch`**（已实测可用），不用内置 WebFetch。

### A1. 项目根目录与文件契约
- 项目根：`/home/llm123/paper/LVLM/TPAMI_AF_Transferability/`（S1 时不存在，无覆盖风险，已核实）
- 原始五数据集、现有模型权重、参考资料：**只读**，不得改动
- 衍生数据/划分/缓存/日志：只写新项目内
- 代码与论文置于 WSL 本地文件系统，避免 `/mnt/c/` 随机 I/O

### A2. 被考察的六个 LVLM（2026-09-17 冻结）
| 目录 | 对应名称 | 权重精度（实测） | commit hash |
|---|---|---|---|
| `models/llava-1.5-7b-hf` | LLaVA-1.5-7B | fp16 | `b234b804b114d9e37bb655e11cbbb5f5e971b7a9` |
| `models/instructblip-vicuna-7b` | InstructBLIP-Vicuna-7B | fp32 | `19103d0c5b5263c8a7891012e08573439fb6607f` |
| `models/blip2-opt-2.7b` | BLIP-2 OPT-2.7B | fp32 | `59a1ef6c1e5117b3f65523d1c6066825bcf315e3` |
| `models/blip2-flan-t5-xl` | BLIP-2 FlanT5-XL | fp32 | `0eb0d3b46c14c1f8c7680bca2693baafdb90bb28` |
| `models/minigptv2` | MiniGPT-v2 | fp32（仅 connector） | 无（单文件下载） |
| `models/Qwen2-VL-7B-Instruct` | Qwen2-VL-7B | bf16 | `eed13092ef92e448dd6875b2a00151bd3fdb0ac` |

**非考察模型**（不计入被攻击模型）：`Llama-2-7b-chat-hf`（MiniGPT-v2 的 LLM 基座）、`InternVL2_5-8B`。

### A3. 【关键】视觉塔共享事实（S1 实测，影响一切统计推断）
- **EVA-CLIP ViT-g (986.0 M)**：`blip2-opt-2.7b`、`blip2-flan-t5-xl`、`instructblip-vicuna-7b`，以及 MiniGPT-v2 的外部 `eva_vit_g.pth` —— **四者视觉塔实质同源**（474 tensor 中 472 个逐比特相同，仅 `post_layernorm` 的 weight/bias 不同）。
- **CLIP ViT-L/14-336 (303.5 M)**：仅 `llava-1.5-7b-hf`，**与上述不同源**。
- **Qwen2-VL 自研 ViT (675.8 M)**：仅 `Qwen2-VL`，独立。
- **冻结含义**：按视觉塔计只有 **3 类独立来源**，不是 6 个。「六模型 × 五目标 = 30 个 pair」**不得当作 30 个独立模型级样本**。所有模型级偏相关/功效审计必须以此为前提。
- **未经我批准，论文与代码中不得声称「LLaVA 与 InstructBLIP 共享视觉塔」**（S1 实测否定）。

### A4. Q-Former 不共享（S1 实测）
两个 BLIP-2 的 `qformer_config` 逐字段相同、key 集合与 shape 完全一致，但**全部数值不同**（maxabs 0.093–0.164）。**冻结含义**：它们是「视觉塔固定、Q-Former/LLM 变化」的天然对照，可用于分离视觉塔与连接器贡献。

### A5. 数据侧已确认的结构陷阱（S1 实测，S6 必须加断言）
1. `upperleft_map_y` 是 GeoTIFF **下边界**，非上边界（RSVQA-LR 572/572 实测）。
2. JSON `res_x='10m'` **不是** EPSG:3857 投影米；实际像素间隔 **15.84–16.85 投影米**。
3. RSVQA-LR 原划分**地理交叠 12/5/4**，其中 train–val 单对最高交叠 **52.07%**、train–test 最高 **57.08%**。**原划分不得称为严格地理不重叠。**
4. EarthVQA test 的 `Answer` 是**空串**（字段名与有答案 split 相同）→ 必须用空串判定，且加断言防静默失败。
5. LHRS-Bench `imgs_png/` 中 **19 个 `.PNG` 实为 JPEG**，**全部可正常解码**（是扩展名不符，**不是损坏**）→ 按 magic bytes 识别，不改写原件。
6. LHRS 答案格式为**带句点的字母**（如 `"C."`），选项数 **2–4 不等**（480/158/52 题）。
7. RSVQA-HR 与 RSVQA-LR 采用同一套 `active` NULL 填充结构；RSVQA-HR 的 `people_id` **不是区域标签**（实测仅 `AutoDB` 一条记录）。

### A6. 环境约束（S1 实测，不得违反）
- 内存 15 GB；GPU 16 GB。**不得预设 fp16 加载与反传一定放得下**——六个模型中 5 个原始精度权重 ≥15 GB。
- 任何下载：HF 走 `HF_ENDPOINT=https://hf-mirror.com`；Zenodo 走 `curl --resolve zenodo.org:443:188.184.98.114`。
- 新增原始数据只放 `datasets/` 下**明确的新子目录**，不覆盖五套数据。
- 不得转发受许可限制的原始影像。

---

## A2. S2 冻结：文献侧约束

### A2.1 `κ` 符号**必须改名**
`2204.04063`（*Transfer Attacks Revisited: A Large-Scale Empirical Study in Real Computer Vision Settings*，IEEE S&P 2022）已用 `κ` 表示 **logit gap**，逐字："It is the gap between posterior (output of the softmax layer) rather than the gap between logit (**so-called $\kappa$ value**) that increases transferability"。

**冻结**：本文的"白化局部增益"**不得继续用 `κ`**。候选新名：`γ_W` / `g_W(x)` / `Λ(x)`。**最终命名在 S3 决定并记入本文件。**

### A2.2 必须正面处理的先行工作（三篇高威胁）
| 先行工作 | 威胁 | S3 必须给出的回应 |
|---|---|---|
| `Levy2024Ranking`（ACM TIST 2024, DOI 10.1145/3670409） | 已做「免测试预测迁移成功概率并排序样本」 | 说明图像级单一标量与模型对级集成排序的实质差异 |
| `Katzir2022Who`（arXiv:2105.00433） | 论证「黑盒下逐样本预测实际上不可能」 | **给出其结论失效的明确条件，或把主张从"预测"降级为"受限分布内的排序/分层"** |
| `Zhang2025DISCO`（AAAI 2025, arXiv:2412.19085） | 对特征做 SVD，用奇异值分布构造可计算迁移性度量 | 说明"白化"带来了 DISCO 没有的什么 |

### A2.3 必须切割的经典工作
- **`1704.03453`（Tramèr et al. 2017）**：已提出"对抗子空间维数大 → 更可能相交 → 可迁移"。本文 `ρ` 必须说明为何"投影到目标输入有效子空间"是**不同的量**且**可独立估计**。
- **`2607.21036`（GeoThreat, 2026）**：已占据「遥感 + LVLM + 可迁移对抗」。本文必须以**预测**立论，而非**更强的攻击**。

### A2.4 本文尚可主张的精确空白（S2 结论）
> **图像级、单一可计算标量、非定向、跨模态 LVLM、且在不许查看测试结果的前提下预测迁移表现。**

超出此范围的主张（例如"普适迁移律"、"条件数"、"语义距离"）在 S3 若无法证明，必须降级或删除。

### A2.5 引用纪律
- 已发表 vs 预印本必须在 bib 中区分；预印本一律 `@misc` + `howpublished`。
- **作者列表未核实者，在 bib 中显式写作 `{Author list not verified in S2}`**，不得凭记忆填写（已在编译中验证该写法可正常渲染）。
- 2026 年预印本投稿前需复查接收状态（`2602.09431` 的 comments 逐字为 `Under review`）。

---

## A3. S3 探针预声明（S3-P，2026-10-11 写于运行任何迁移探针**之前**）

> 这是 S3 gate 的**探针级**预声明，不是 S4 的正式预注册；规模小，只用于 go/no-go，结论不进论文 Experiments。

- **估计器（已通过 `tests/test_spectral_estimators.py`，`results/S3/estimator_selftest.json`）**：σ_max 用 JVP+VJP 子空间迭代（SDPA 强制 MATH 后端）；‖J‖_F² 用 Hutchinson；条件数 σ₁/σ_D 与任意白化下的 σ_max 用原始像素空间精确 Gram `G = J_in R Rᵀ J_inᵀ`。有限差分**弃用**（fp32 下随机方向相对误差 >300%）。
- **扰动空间**：原始 1024×1024 8-bit 像素，x01∈[0,1]；每张图每个源一份扰动；最终图像量化回 uint8 网格；各塔经各自的可微 resize/crop/normalize（与 PIL 管线特征余弦 ≥0.9993，`results/S3/preprocess_check.json`）。
- **塔与特征**：EVA-CLIP ViT-g（取自 blip2-opt-2.7b，post-LN last_hidden_state 全 token）；CLIP ViT-L/14-336（取自 llava-1.5，hidden_states[-2] 去 CLS，即 LLaVA 投影器输入）。fp32。
- **攻击**：非定向 PGD，最小化源塔逐 token 余弦（VEAttack 式），20 步，α=ε/4，均匀随机起点，seed 0；ε ∈ {4/255, 8/255}。
- **图像**：EarthVQA Val 的 seed-0 固定排列前缀（`data_derived/splits/S3_probe_images.json`）；白化只用 Train 特征估计（Val 与 Train 不重叠）。
- **主结局**：目标塔逐 token 余弦漂移 `tgt_tok_cos_drift`，ε=8/255。**主预测量**：`κ_W = σ_max(P_LW · J_src)`，P_LW 为 Train 上 Ledoit-Wolf ZCA。
- **对照预测量**：raw σ_max、‖J‖_F、条件数、标准化 σ_max、PCA-64 白化 σ_max；平凡基线：像素标准差、Laplacian 能量、源特征范数、源梯度 L1、源塔随机噪声漂移。
- **A gate 判据（探针级）**：κ_W 与主结局 Spearman 的 95% bootstrap CI 下界 > 0，**且**对最佳平凡基线的 |ρ| 增益 CI 下界 > 0，**且**在控制目标随机噪声漂移后偏相关仍 > 0。任一不满足 → κ_W 作为"预测量"不过关，标 `STOP / REVISE`。

### A3.1 S3 gate 判定（2026-10-12 冻结）
- **判定 `STOP / REVISE`**：κ_W 在 EVA→CLIP@8 与 CLIP→EVA@8 两个主检验上同时违反判据①和②（ρ = −0.059 [−0.264, +0.144] / +0.107 [−0.087, +0.299]；对最佳平凡基线 Δ|ρ| = −0.544 [−0.661, −0.310] / −0.523 [−0.673, −0.297]）。证据：`FEASIBILITY.md`。
- **「条件数」称谓弃用**；符号 κ 弃用（S2 冲突 + S3 证明 σ_max ≠ σ₁/σ_D）。新名称留到修改方案确定后再定，不再预设。
- **估计器冻结（无论选哪个方案均复用）**：σ_max 用 JVP+VJP 子空间迭代（SDPA MATH 后端）；‖J‖_F² 用 Hutchinson；全谱/白化量用原始像素空间精确 Gram；有限差分弃用。
- **探针结果不得进入论文 Experiments**：S3 的 100 张图已被用于事后探索（包括 m_T 的多种聚合方式）。后续任何预注册检验都**必须使用不含这 100 张图的新样本**（`data_derived/splits/S3_probe_images.json` 前 100 张列入排除表）。
- m_T、目标随机噪声敏感性都是**gate 失败后的探索性观察**，不是已验证的预测量。

### A4. S3-R2 确认性探针预声明（2026-10-12，用户选择 R2；写于任何新图像运行**之前**）

> 目的：在**未用于探索的新图像**上确认或否定 S3 事后发现的目标侧信号。仍为探针级，结论不进 Experiments。

- **图像**：`S3_probe_images.json` 排列中索引 **[100, 300)** 的 200 张 EarthVQA Val 图，与 S3 的探索性 100 张不相交。干净答对题数 < 5 的图排除并报告。
- **管线与 S3 完全相同、不得改动**：PGD 20 步、α=ε/4、seed 0、ε∈{4,8}/255、原始像素空间、uint8 量化；随机 ±ε 符号噪声；相同 prompt、首词解析规则、MIN_CORRECT=5；LLaVA-1.5-7B 4-bit NF4 / BLIP-2 OPT-2.7B fp16。
- **主组合**：LLaVA-1.5 ← EVA-CLIP ViT-g 源（跨塔），**ε=8/255**。次要组合：同组合 @4；BLIP-2 OPT ← CLIP @8/@4（预期较弱，照常报告）。
- **主结局**：图像级翻转率，即干净答对的 Yes/No 题中，扰动后变为另一有效答案的比例。
- **主预测量 R2a**：`m_med` = 干净图上首答 token 的 logit(正确类) − logit(另一类) 在干净答对题上的中位数。每类 logit 取其表面变体的最大值（`scripts/s3_margin.py`，含 Llama "▁" 修复）。**预测符号为负**。只需目标的输出 logits，不需要梯度，也不使用任何攻击结果。
- **次要预测量**（报告但不决定 gate）：R2b `rand_flip@ε`（目标在匹配随机噪声下的翻转率，预测为正）、`frac_lt1`、`m_min`。
- **基线集合 B**（均不使用攻击结果）：源侧 `pix_std`、`laplacian_energy`、`src_feat_norm`、`grad_l1_featnorm`、`src_random_drift`；目标侧 `clean_acc`。
- **R2 gate 判据（主组合）**：
  ① Spearman(m_med, flip) 的 95% bootstrap CI 上界 < 0；
  ② |ρ(m_med)| − |ρ(b\*)| 的配对 bootstrap 95% CI 下界 > 0，b\* 为全样本上 |ρ| 最大的 B 中基线；
  ③ 偏 Spearman(m_med, flip | rand_flip) 点估计 < 0 **且** 95% CI 上界 < 0（比 A3 更严，因为 rand_flip 是与之竞争的目标侧量）。
  **①②③ 全满足 → R2 通过**，进入 S4；**① 与 ③ 满足而 ② 不满足 → 降级**（只能作为相对平凡基线无增量的描述性发现）；**① 不满足 → `STOP`**。
- bootstrap 设置：B=2000、按图像重采样、numpy seed 0。
- **看到结果后不得**更改聚合方式、阈值、ε、组合或基线集合。

### A4.1 S3-R2 判定冻结（2026-10-12）
- 判定 **`DOWNGRADE`**（①✅ ②❌ ③✅），数值见 `FEASIBILITY.md` §7 / `results/S3R2/r2_analysis.json`。
- m_T（任一聚合）与 rand_flip **不得**作为「优于平凡基线的预测量」进入任何后续主张。只能描述为弱负相关、无增量。
- 图像 [0, 300) 均已用于探索或确认。若后续还需要独立检验，须使用排列索引 ≥300 的图像，并重新预声明。

---

## R1. 方向修改定版（2026-10-13；用户授权由执行者选择：「你觉得哪个好就执行哪个」）

**选定 R1：把论文改为一项预注册的「图像级迁移可预测性评估」**。不再提出某个「能预测迁移的指标」。

**选择理由**（只基于已有证据）：
1. 选 R1 时只需使用 A3、A4 两轮预声明检验的结论，不依赖事后选择的结果。S1–S3 的估计器、管线和数据审计都能保留。
2. 选 R3 会丢弃 S1–S3 的全部工作，而且目前没有任何有证据支持的新题目。
3. 总提示词要求「统计不够就缩小主张」并「披露负结果」，R1 正是这种做法。

**已放弃的主张**（不得再以正向形式出现在论文中）：
- 「可计算指标预测图像级迁移」：H1、H2、H5 已证伪，H7 已降级。
- κ 是「条件数」（H4），以及白化带来独立信息（H3）。
- 「正交连接器 ⇒ κ=1」（H6）。
- `Φ` 阈值律。
- `κ(type)` 按题型排序。它的前提是主 κ 有效，而主 κ 已失败，因此删除。

**新的主问题**：在遥感 VQA 上，非定向数字视觉扰动在 LVLM 之间的**图像级**迁移，能否用**攻击前可计算、与测试结果隔离**的量来预测？

**待 S4 冻结的候选主张**（此处只列出形式，δ、样本量和检验细节在 S4 看到测试结果之前冻结）：
- **N1 非优越性（主检验）**：对每个候选预测量族（源侧 σ_max/白化 σ_max/‖J‖_F；耦合 ρ_k/c1_rel；目标干净 margin m_T；目标随机噪声敏感性），计算它相对最佳平凡基线的增益 Δ|ρ|，其 95% CI 上界 < δ。δ 是等价界。注意：未满足 N1 只能算「不确定」，**不能**反过来当作「指标有效」的证据；满足 N1 也只说明「在本设定下没有可检出的增量」。
- **N2 层级脱节**：特征级迁移代理（目标塔 token 漂移）与 LVLM 回答翻转之间的图像级 |ρ| 的 CI 上界 < δ。
- **N3 可预测性上限**（**未验证**，S4 须先确定可行性）：图像级翻转率自身的重测信度，例如独立攻击 seed 之间、问题分半之间。用它区分「结局本身噪声大」与「预测量弱」。
- **D1 描述性**：有向源→目标翻转矩阵，以及同塔与跨塔差距（S3 探针：同塔约 0.42，跨塔 0.06–0.17）。须说明六个模型只构成有限个独立的视觉塔样本（A3），并与 `Schaeffer2024Failures`（图像 jailbreak 几乎不迁移、与视觉骨干是否相同无关）对照。这种对照只能描述差异，不能做归因。

**不变的部分**：
- 威胁模型：源白盒生成扰动，目标黑盒测试。目标侧预测量需要一次干净查询读取 logits，论文必须写明这一点。
- 每图每源一份扰动；原始像素空间 ε。
- F 方向仍由 S5 的 gate 独立判定。

**数据纪律**：EarthVQA Val 排列索引 [0, 300) 已用于探索或确认，正式检验只能用索引 ≥300 的图像，以及其他数据集。

**已知风险**：
- TPAMI 对负结果论文的接受度不确定。
- 新颖性必须与 `Katzir2022Who`（分类器、黑盒逐样本不可预测）和 `Schaeffer2024Failures`（VLM jailbreak 模型级不迁移）正面切割。本文可主张的差异：非定向 VQA、图像级、预注册、同时评测源侧与目标侧预测量、遥感设定。这些差异是否足以支撑一篇论文，**未验证**。
- R1 的撞题检索只完成了一部分（LITERATURE.md §8），S4 之前必须补完。

## P. S4 预注册（2026-10-13 冻结；R1 方向）

**机器可读版本**：`configs/preregistration.yaml`，sha256 `54170097a182a77b18f127a73c76fd2bbf298149160e8abd66fced4c96aea765`，只读。
**划分文件**：`data_derived/splits/S4_earthvqa.json`，sha256 `d73be5c72201f49523d86f429274e762cba0a1b1271e6d47111cbf5c7a866833`，只读。由 `scripts/s4_make_splits.py` 生成，`tests/test_s4_splits.py` 检验通过（PASS）。

**冻结时的数据状态**（已核实）：`results/` 下只有 S3、S3R2，以及 S4 的 power.json（功效计算）；`data_derived/cache/` 下只有 S3、S3R2 和 rsvqa_hr_probe（S1 下载的元数据）。下列 C/E 集合以及其他四个数据集上**还没有任何攻击或模型输出**。

### P1 威胁模型
- 原始 8-bit 像素空间内的 L∞ 数字扰动，量化回 uint8；每图、每源、每攻击、每 ε 各生成一份扰动，该图所有问题共用；非定向。
- 源侧：白盒。目标侧：生成攻击时为黑盒。
- 预测量需要的访问权限要逐项写明：
  - F1：只需源模型。
  - F2：需要目标 Jacobian，只作 oracle 参照，不算可部署的预测量。
  - F3：需要对目标做一次干净查询，读取 logits。
  - F4：需要用随机噪声图查询目标。

### P2 模型、提示与解析
- 目标模型：全部六个，精度冻结：
  - LLaVA、InstructBLIP、Qwen2-VL：NF4 4-bit。
  - BLIP-2 OPT：fp16；BLIP-2 FlanT5：bf16。
  - MiniGPT-v2：官方加载器支持则用 NF4，否则用其文档中的 8-bit。
- Qwen2-VL 的像素数固定为 448²（min_pixels = max_pixels = 200704），以保证源梯度能放进 16 GB 显存。
- 加载失败时的回退顺序：4-bit → 8-bit → 剔除该模型。回退只看能否加载，不看任何结果。
- 提示模板：
  - 指令模型用「{q} Answer with yes or no.」。MiniGPT-v2 加 `[vqa]` 标签，S7 对照官方仓库核实。
  - 两个 BLIP-2 用「Question: {q} Answer:」。
- 解码：贪心。解析规则沿用 S3 的首词规则。
- 提示修正：若某模型在 C 上的有效输出率 < 0.90，允许改用一次它的官方文档模板。这一步只能用 C 决定，并且必须在 E 运行前记录。

### P3 样本与划分
- EarthVQA Val 的冻结排列：
  - [0,300) 永久排除。
  - **C = [300,600)**：校准集，300 张。
  - **E = [600,1669)**：检验集，1069 张。
- 问题划分：
  - 只用客观题型：Yes/No、面积区间、整数、Rural/Urban。自由文本题不进入任何主指标。
  - 按 (Type, Answer) 分层，每层取 floor(n/3) 作设计题，其余作评测题。
  - 实测：E 中每张图的评测 Yes/No 题中位数为 12，5% 分位为 11，没有图少于 5 题。设计题共 6973 道 Yes/No，只用于 A-e2e 的源 loss。
- 白化矩阵只用 Train 估计。
- 其他数据集：
  - RSVQA-LR：作次级复核。它的 C/E 划分由 S5 按地理连通分量冻结，必须在任何 RSVQA-LR 攻击运行之前完成。
  - LHRS（全部 108 张）、RSICD（300 张）、DIOR-RSVG（300 个样本）：只作描述性补充。各自的成功判据和剔除规则见 yaml。
- 语义锚：不引入。没有任何被评测的候选量需要跨模型的表征空间。

### P4 攻击
- 统一设置：PGD 20 步，步长 α=ε/4，均匀随机起点，主 seed 为 0，N3 重测用 seed 1。
- ε 网格：{1,2,4,8,12,16}/255。
- **A-enc**（VEAttack 式，`Mei2025VEAttack`）：
  - 攻击连接器输入处的特征：EVA 用 post-LN 输出，CLIP 用 hidden_states[-2]（去 CLS），Qwen ViT 用 PatchMerger 之前的输出。
  - 源塔 fp32。三个源对应三个独立塔族。
- **A-e2e**（真值 CE 的非定向攻击，`Schlarmann2024RobustCLIP`，简化为 PGD-20）：
  - 源模型：BLIP-2 OPT、LLaVA、Qwen2-VL，每个塔族一个。
  - loss：只用该图的设计 Yes/No 题。
  - 显存放不下的源模型剔除并报告。
  - 在 C[0:50] 上报告 PGD-20 与 PGD-100 的强度对照，这个对照不用于做任何选择。
- 随机对照：±ε 符号噪声，seed 1，所有源共用同一份噪声。

### P5 主 ε 规则（只用 C，只看翻转率）
- ε\* = 网格中最小的 ε，同时满足：
  - ≥75% 的主跨塔 pair 在 C 上的平均翻转率 ≥ 0.10；
  - 没有任何 pair 的平均翻转率 > 0.90。
- 如果没有 ε 满足，则 ε\* = 16/255，标记为「地板」，并给出分层的负结论。
- E 上始终同时报告 4/255 作参照。

### P6 结局与分母
- 主结局：在目标干净答对的评测 Yes/No 题中，扰动后变成另一有效答案的比例。干净答对题数 < 5 的图，对该目标剔除。
- 次级结局：任意改变率、INVALID 率、次级题型（E[0:400]）。
- 分母：
  - 默认按每个目标各自的干净答对集合计算。
  - D1 做跨目标比较时，优先用六模型共同答对的交集。如果交集覆盖率 < 20%，退回到逐目标计算，并标注「不可比」。

### P7 候选量与基线
- 候选量族：
  - F1：raw σ_max、LW-ZCA 白化 σ_max、‖J‖_F。
  - F2：ρ 族，只在 EVA↔CLIP 上计算，作次级分析。
  - F3：m_med、m_min、frac_lt1。
  - F4：同一 ε 下的 rand_flip。
- 基线集合 B 与 A4 相同。
- 选择都在 C 上完成：每个 pair 的最佳基线 b\*_p 和每个族的最佳变体 f\*_p，都按 C 上的 |ρ| 选出。这个选法偏向候选量，因此对负结论是保守的。选择结果冻结到 `results/S4C/selections.json`，并把它的 sha256 记入本文件之后，才允许运行 E。

### P8 假说与判据（在 E 上检验）
- **P1 主 pair 集合**：两种攻击下的全部跨塔 pair。每种攻击 12 个，共 24 个。在 C 上剔除率 > 40% 或有效输出率 < 0.90 的目标，移出 P1。
- **N1**：
  - 统计量：g = |ρ(f\*_p)| − |ρ(b\*_p)|，图像 bootstrap，B=2000，seed 0。
  - 单个 pair 的判定：
    - U < **δ = 0.10** → 「无增量」；
    - L > 0 且 Holm 校正后单侧 p < 0.05 → 「优于基线」；
    - 其余 → 「不确定」。
  - 族级判定：未被标记的 pair 中，≥50% 判为「无增量」，并且没有任何「优于基线」→ 该族「无可检出增量」。任何一个「优于基线」都会撤回该族的负结论，改为报告正向发现，范围限于那些 pair。
  - 全局：F1、F3、F4 三个族都达到「无可检出增量」，R1 的负结论才成立。
- **N2**：A-enc 的 pair 上，ρ(目标塔漂移, 翻转) 的 95% CI 落在 (−0.20, 0.20) 内；≥50% 的 pair 满足即成立。
- **N3**：
  - A-enc 在 E[0:300] 上做 seed 0 与 seed 1 的重测；所有 pair 计算 200 次问题分半，并做 Spearman-Brown 校正。
  - CI 上界 < 0.30 的 pair 标记为「结局不可靠」，不计入 N1 的族级计数。
  - 如果被标记的 pair 超过 P1 的 50%，全局结论改为「图像级结局不可重复」。
- **D1**：描述性。给出翻转矩阵，以及同塔减跨塔的配对 bootstrap CI。不做归因，因为只有 3 个塔族。
- 多重比较：「无增量」是交并检验（IUT），不需要校正；「优于基线」用 Holm 校正；pair 之间不合并成独立样本。

### P9 功效（`results/S4/power.json`）
- 方法：用 R2 的 bootstrap CI 半宽按 1/√n 外推。
- n=1069 时，增益 CI 半宽中位数为 0.081。单个 pair 满足 U<0.10 的功效：
  - 真增益 g = 0：0.67；
  - g = −0.05：0.95；
  - g = +0.05：0.22。
- 族级阈值取 50% 而不是 75%，就是由 g=0 时的功效决定的。
- 对 A-e2e 和新目标模型，这个外推**未验证**。

### P10 算力预算（GPU 小时）
- 估计总量约 186 h，上限 250 h。A-enc、LLaVA、BLIP-2 的速率来自实测，其余速率**未验证**，由 S12 实测。
- 超出上限时，按固定顺序缩减：
  1. A-e2e 在 E 上只跑 E[0:600]；
  2. F1 在 E 上只跑 E[0:600]。

  缩减后报告对功效的影响。

### P11 执行顺序与禁止事项
- 执行顺序：先跑 C 阶段，冻结 selections.json 并记录其哈希；然后才能跑 E 阶段。E 阶段脚本会先断言 selections.json 的哈希。
- S5 可以追加 F 方向的预注册，但不能修改本节 A 方向的条款。
- 冻结后禁止修改：δ、ε 网格与 ε\* 规则、结局定义、MIN_CORRECT、基线、变体列表、P1 规则、bootstrap 设置、图像集合、问题划分。

## F. S5 冻结：数据、地理划分与 F 方向（2026-10-13）

### F1 RSVQA-LR 地理划分（P3 所要求的冻结）
- 文件：`data_derived/splits/S5_rsvqa_lr.json`（只读），sha256 `9f8ad4289f0b5bfff01f8004c2cc62e3d6d1b0ef75607b9a7bea7ae2583f09f4`。
- 缓冲 r\* = **5 km（地面距离）**，**C = 118 张，E = 654 张**，C 与 E 的最小间隙 5.07 km。
- 冻结规则在运行前已写入 `scripts/s5_geo_audit.py` 的 docstring。
- 距离一律用 GeoTIFF footprint × cos φ 换算到地面米。JSON 中 `res_x='10m'` 实测是**地面**分辨率；投影坐标下的步长是 15.84–16.85 m。
- RSVQA-LR 的 N1 复核使用 **地理分量 bootstrap**：以 r\*=5 km 冲突图的连通分量为重采样单元。
- 功效提示：n_E=654，按 1/√n 外推，增益 CI 半宽约为 EarthVQA E 的 1.28 倍。分量聚类会使 CI 更宽，具体多少**未验证**。

### F2 EarthVQA 空间自相关敏感性分析（S5 追加，属于 P8 的附加项，不替代主 CI）
- EarthVQA 没有坐标。另做一项**块 bootstrap**：E 中图像按数字 id 排序，切成连续 25 个 id 一块，以块为重采样单元（B=2000，seed 0）。它与主 CI 并列报告。
- 如果某个 pair 的 N1 判定在两种 CI 下不同，必须标注出来；但主判定仍按逐图 CI。

### F3 F 方向判定：**降级为探索性**
见 `FEASIBILITY.md` §9。冻结的探索性分析：
- EarthVQA 城乡分层（城乡标签由每图题数 42/29 恢复，与 Rural/Urban 答案逐图一致）；
- RSVQA-LR 各 tile 的异质性；
- 跨数据集对比，标注「国家、传感器、分辨率三者混淆」。

这些分析都不进行假设检验判定，只报告估计值与 CI。RSVQA-HR 不下载（可选项，记入 ROADMAP 开放问题）。

### F4 S6 实现层冻结（2026-10-13，未看任何模型输出）
- **RSVQA-LR 评测题**：每张图最多取 20 道 Yes/No 题（presence/comp），按题型比例分层，随机数生成器为 `default_rng([0, img_id])`，实现见 `src/data/rsvqa_lr.py`。这样做是为了控制算力：每张图原本有 60–80 道 Yes/No 题。RSVQA-LR 不跑 A-e2e，所以不划分设计题。
- **DIOR-RSVG 对象编号**：与官方 `RSVG-pytorch/data_loader.py` 一致（GitHub API 抓取），XML 路径排序、对象按文档顺序、全局计数。实测 train/val/test 共 38320 个索引，不重不漏。
- **定位框解析格式**：Qwen2-VL 为 `(x1,y1),(x2,y2)`，坐标归一化到 [0,1000)；MiniGPT-v2 为 `{<x1><y1><x2><y2>}`，坐标归一化到 [0,100]。这两种格式**未验证**，由 S7 对照真实输出确认。
- **数据不可变保护**：清单 `data_derived/manifests/datasets_sha256.json`（56925 个文件，16.14 GB，只读）自身的 sha256 为 `7bc6a7debabb4c27f0a71a2239736b9efd5592cfb01572ed80b1e6fe9b4b3c3d`。每个实验阶段前后都运行 `scripts/check_data_immutable.py --verify`；S12 和 S16 运行 `--full`。

### F5 S7–S11 实现层冻结与修正（2026-10-13；均在任何 C/E 集运行**之前**，只用已烧掉的探针图）
- **MiniGPT-v2 LoRA 静默未加载（已修复）**：官方检查点 130 个张量中 128 个在 peft 改名后不匹配（`.lora_A.weight` vs `.lora_A.default.weight`），模型实际以无 LoRA 状态运行（拒绝定位请求）。`src/models/lvlm.py::_reload_lora` 重映射键名，跳过 rotary `inv_freq`，并断言每个检查点张量都已加载。修复后：首个探针对象定位 IoU 0.85；yes/no 有效率 0.875 → 1.0。
- **视觉塔不量化（已修复）**：`llm_int8_skip_modules` 按 `re.match` 前缀匹配，原模式缺 `model.` 前缀，LLaVA 视觉塔被量化为 144 个 Linear4bit。现跳过模式含完整前缀 + `lm_head`，复核视觉层均为普通 Linear、LLM 仍为 Linear4bit（`quant_census`）。**S3/R2 探针的 LLaVA 视觉塔是 NF4**——这是探针的已知缺陷，写作时须作为 pilot caveat 说明；探针结论只用于方向选择，不进入任何 E 集结论。
- **MiniGPT-v2 精度标注更正**：官方 `low_resource` 路径为 NF4（不是 8-bit）。
- **解析器修正**：面积区间解析接受 `10-20%`（首个 `%` 可选）：`(\d{1,3})\s*%?\s*-\s*(\d{1,3})\s*%`。
- **提示冻结**：BLIP-2 系在 `Question: … Answer:` 内追加次要题型后缀；MCQ 后缀 ` Answer with the option letter.`；描述提示 `Describe this image in one sentence.`；定位提示 Qwen2-VL `Detect <|object_ref_start|>{}<|object_ref_end|>`（10/10 可解析，坐标确认为 [0,1000) 归一化；原朴素提示仅 6/10），MiniGPT-v2 `[refer] give me the location of {}`。
- **F1 Frobenius 用精确 tr(G) 取代 Hutchinson**：`preregistration.yaml` 写作 `frobenius_hutchinson`；实现改为由同一精确 Gram 得到 ‖J‖_F = √tr(G)。估计对象相同，估计误差为零；S8 用 Hutchinson z 检验核对两者一致（|z|<3）。这是估计器层面的偏离，不改变候选量定义，写于任何 C 集数据之前。
- **Gram 显存修正（S8 发现）**：`gram_original_space` 原先在 GPU 上生成 `Jin`、`H` 的完整 float64 副本；qwen2vl_vit 448² 时 D=1280、d_in=602112，四个矩阵合计约 18.5 GB，超过 16 GB 显存后 WSL2 驱动静默溢出到主机内存（实测共享显存 2.96 GB、功耗 83 W，运行 88 min 未完成，已终止）。现改为按列块累加 float64 乘积（数学上相同），并在所有 GPU 运行脚本中加 `P.vram_guard()`（PyTorch 分配器上限为显存的 0.95），溢出时报 OOM，不再静默变慢。
- **A-e2e 强度审计读出**：预注册要求在 C[0:50] 报告 PGD-20 vs PGD-100 的源模型白盒翻转（不用于任何选择）。审计图像用条件后缀 `:k100` 单独存储（`*.steps100.png`），不覆盖主条件；源模型在其**设计题**（`yesno_design`，即攻击所优化的题）与评测题上评测，ε=4/255，C_sub150 前 50 张。主结局只读 `yesno`，审计行不进入任何检验。
- **N3 split-half 置信区间**：点估计用 200 次随机对半；bootstrap 每个重抽样内用 20 次对半，bootstrap 次数 min(B, 500)；Spearman–Brown 校正。
- **C 阶段分两步**：c1 只用 EarthVQA C 网格得到 ε\*（`results/S4C/eps_star.json`）；c2 在 ε\* 与 4/255 上跑 RSVQA-LR C，然后写一次性只读 `selections.json`。这样 RSVQA-LR 只需攻击两个 ε。
- **Qwen2-VL 视觉塔保真度：原判据失败 → 诊断 → 判据修正（写于重跑之前）**。
  - 原判据（S7 自设，非 ROADMAP 验收项）：像素最大差 < 0.1、token cos 均值 ≥ 0.99、p01 ≥ 0.95。实测像素最大差 0.148、均值 0.9966、p01 0.942，**未通过**；该结果保留在 `results/S7_smoke/towers.json`（`original_criteria_pass: false`）。
  - 诊断（`tests/diag_qwen_fidelity.py`，3 张已烧图；CPU 补充探针）：
    - 精度：bf16 与 fp32 在同一像素上 p01 0.98–0.99，影响小；
    - 核函数：torch bicubic+antialias 与 PIL 浮点 bicubic 相差 2e-5 uint8 级，**是同一算子**；
    - 像素差全部来自 HF 处理器的 PIL uint8 两遍重采样，即舍入（平均 0.27 级）以及 bicubic 过冲被裁剪（< 0.01% 的值偏差 > 1 级，最大可达 10–41 级）。这两步不可微，任何可微替代都无法逐像素复现；
    - p01 判据本身无效：S3 已接受的 CLIP 管线在同一比较下 p01 仅 0.27（少数高范数 token 对微小输入差极敏感），而像素差更小。
  - 修正判据：网格一致；核函数一致 ≤ 1e-3 级；相对处理器平均差 ≤ 0.5 级，且 > 1 级的比例 ≤ 1%；token cos 均值 ≥ 0.99；池化特征 cos ≥ 0.99（与 S3 `tests/test_preprocess.py` 对 EVA/CLIP 的判据相同）。实测依次为：一致、2.0e-5、0.27 级、0.0035%、0.9966、0.9999998，**通过**。
  - 处理：不改预处理（曾尝试改为 PIL 精确矩阵算子，实测与原 torch 算子等价，已回退）。攻击梯度经可微的线性预处理（舍入按恒等处理），目标始终用自己的 HF 处理器读取 uint8 PNG。论文须说明「源侧可微预处理与目标处理器只差 uint8 舍入/裁剪」。
- **LVLM 参数冻结（S12 smoke 发现）**：A-e2e 用 `.backward()` 求 ∂loss/∂x，原先模型参数仍为 `requires_grad=True`，每个参数都会额外累积 `.grad`（blip2opt fp16 约 3.8B 参数，即约 7.7 GB），在 `vram_guard` 上限下 OOM；S7 中它很可能已静默溢出到主机内存。`lvlm.load()` 现冻结全部参数，输入梯度在数学上不变（参数梯度不进入输入梯度）。因此 S7 记录的 e2e 反向耗时与显存不可用于预算，以 S12 实测为准。
- **两处小修正**：
  - CLIP 最短边缩放的长边改为 HF 的 `int(size*long/short)`（原为 `round`；只影响非方形图，即 LHRS；S3 只用方形图，不受影响）；
  - S8 稠密子空间检查中的完整 SVD（`svd(J)` 在原生 1024² 下需 > 7 GiB，被 `vram_guard` 拦下 OOM）改为对 J Jᵀ 做特征分解得到同一右奇异向量。

### F6 S12 smoke 模式（2026-10-14，写于 smoke 运行之前）
- `SMOKE=1`（`src/pipeline.py`）把全部输出重定向到 `results/S12_smoke/`、`data_derived/cache/S12_smoke/`、`logs/S12_smoke/`，与正式输出路径完全分开（正式 `results/S9`、`results/S4C`、`data_derived/cache/S9` 此时尚不存在）。
- **评测集隔离**：EarthVQA 与 RSVQA-LR 的所有集合（含 E、E_sub*）在 smoke 中映射为 C 的前 `LIMIT` 张（C 是校准集），所以 C 冻结前不触碰任何 E 图像。LHRS/RSICD/DIOR 补充集在 smoke 中截取前 `LIMIT` 项，只用于验证接口；它们属于 E 阶段次要分析。smoke 只报告 schema、有效输出率、L∞、耗时、显存等汇总量，**不查看、不报告任何准确率或翻转率**。
- smoke 的 C 冻结由脚本自动写入 `results/S12_smoke/freeze_log_smoke.md`，以代替人工步骤；正式运行仍须人工把 sha256 写进本文件（`require_c_freeze` 在非 smoke 模式下只认 `DECISIONS.md`）。
- smoke 结果不进入论文。正式运行前删除 `results/S12_smoke/S9` 与 `data_derived/cache/S12_smoke`，保留日志与汇总。

### F7 S12 结果：smoke、吞吐量、预算超限规则、分析链合成检验（2026-10-14；在任何正式 C/E 运行之前）
- **smoke 全链路通过**（`bash scripts/s12_smoke.sh`，`SMOKE=1 LIMIT=2`；`logs/S12_smoke/driver.log` 以 `SMOKE ALLDONE` 结束）：C1 → C2 → E → 表格 → `validate_results.py --phase E`（PASS：136 行攻击、每张 PNG 实测 L∞ ≤ ε；944 行评测，schema 与题号一致）→ 续跑检查 → 数据不可变检查 `--full` PASS。只看了汇总量，没有查看任何准确率或翻转率。
- **smoke 发现并修复的问题**（均在正式数据之前）：
  1. LVLM 参数未冻结（见 F5）；
  2. `linf_8bit` 用 float32 计算，读数为 ε+1.5e-5，校验器会误报。改为整数 uint8 级，校验器改为直接在 PNG 上量 L∞；
  3. `llava_fp16` 在 batch 8 时撞上显存上限，改为 batch 1，贪心解码不变（只用于次要的精度对照）；
  4. `c_phase.py` 写一次文件后，续跑会失败。现在允许逐字节相同的重算，内容不同仍拒绝；
  5. `make_tables.py` 遇到缺失的族（C 上选不出 b\*）会崩溃，改为显示 `--`；
  6. `e_phase.py` 遇到 b\* 或变体为 None 时会崩溃，改为跳过并记录原因（`skipped` / `untested_families`）。
- **续跑与确定性**（`results/S12_smoke/resume_check.json`）：
  - 已完成的命令重跑时不新增行；删掉一行评测结果后重算，结果逐字节相同（贪心解码）。
  - 删掉一张攻击图后重算，结果**不逐位相同**：50% 的像素相差 ≤ 2 级，L∞ 仍 ≤ ε。原因是 GPU 原子操作（bicubic 缩放与注意力的反向传播），sign-PGD 会放大这种差异。CUDA 的 bicubic 反向没有确定性实现，所以不强制确定性。管线从不重算已完成的图，攻击图随结果一起归档；重算一张中断的图，相当于该图多得到一次攻击实现。论文的可复现性声明须写明这一点。
- **吞吐量与预算**（`scripts/s12_budget.py` → `results/S12_smoke/budget.json`）：
  - 实测速率：精确 Gram 每图 EVA 40 s、CLIP 32 s、Qwen 204 s（预注册假设 60 s，未验证）。VJP 批大小不改变耗时：CLIP 在 16/32/64 下都约 31 s；Qwen 在 32 时 OOM。
  - 其他实测：margin 每图 0.4–2.7 s；特征每行 0.06–0.16 s。
  - 正式总量：|LV|=2（ε\*≠4）约 289.9 h；|LV|=1（ε\*=4）约 250.7 h；上限 250 h。
- **预注册超限规则按固定顺序执行**（`overrun_rule`）：
  - 第 1 步：A-e2e 在 E 上只跑 E[0:600]。在两种 ε\* 情形下都触发。
  - 第 2 步：F1 在 E 上只跑 E[0:600]，当且仅当 ε\*≠4 时触发。触发后约 236.3 h（ε\*≠4），不触发时约 241.9 h（ε\*=4），都在上限内。
  - `scripts/pipeline_e.sh` 默认 `E2E_SET=E_sub600`，`GRAM_SET` 由 ε\* 机械决定。`e_phase.py --f1-set`：F1 的 N1 只在有 Gram 的图上计算，F3/F4/N2/N3 仍用完整 E。
  - 功效后果（`results/S4/power.json` 预注册表）：n=600 时增益 CI 半宽中位数约 0.109（n=1069 时 0.081）。真实 g=0 时判出「无增量」的功效为 0.44（n=1069 时 0.67）；g=−0.05 时 0.77；g=−0.10 时 0.95。也就是说，在 F1 与 A-e2e 上，「无增量」更难成立，这对负结论是保守的。
- **分析链合成检验**（`SYNTH=1 LIMIT=300 python tests/synth_e2e.py`，只写 `results/S12_synth/`；期望写于运行之前）：在 300 张 C 图上植入已知结构，按正式设置 B=2000 跑真实的 `c_phase.py` → `e_phase.py` → `make_tables.py`，**PASS**：
  - b\* 全部为 pix_std；F3「优于基线」24/24；F1「无增量」24/24；N2 支持 11/12；N3 无标记；全局判定 `R1_negative_claim_not_established`；RSVQA-LR 复现 12 个 pair；4 张表。
  - 第一次运行用了 B=500（为提速，偏离正式设置）。F3 虽然 g≈0.43、CI [0.34,0.53]，却全部判为「不确定」。原因是预注册的 p=(1+#{g_boot≤0})/(B+1) 有分辨率下限：B=500 时 72×(1/501)=0.144>0.05，Holm 下不可能判出「优于基线」。按正式 B=2000 重跑后通过。
- **已知局限（写入论文）**：在冻结的 B=2000、Holm m=72 下，单个 pair 要判为「优于基线」，必须 2000 个 bootstrap 重抽样中**没有一个** ≤ 0，所以优越性分支非常保守。合成检验中，中等植入效应的 F4（g≈0.09–0.18）只有 1/24 通过。这不能单独制造负结论（负结论还需 ≥50% 的 pair 满足 U<δ），但可能漏掉少数优于基线的 pair，使负结论在本应撤回时仍然成立。不修改（bootstrap 设置已冻结）；论文须报告每个 pair 的 g 与 CI，而不仅是判定。
- **清理（2026-10-14 已执行）**：删除了 `data_derived/cache/S12_smoke`（smoke 攻击图，214 MB）和 `results/S12_synth/S9`（合成行级数据）。保留 `results/S12_smoke/S9`（576 KB，`s12_budget.py` 复算 `budget.json` 所需；位于独立目录，不会与正式输出混合）、`results/S12_smoke/*.json`、`results/S12_synth/synth_check.json` 与 `logs/S12_smoke/`。正式输出目录 `results/S9`、`results/S4C`、`data_derived/cache/S9` 仍不存在。

### F8 F2（次级）实现与纳入（2026-10-14；在任何正式 C/E 运行之前）
- **背景**：预注册 `predictors.F2`（ρ_k、ρ_1、c1、c1_rel；EVA↔CLIP；A-enc；变体在 C[0:100] 上选，在 E_sub300 上检验；次级）的预算行写的是「measured in S12 before inclusion」。S12 主 smoke 时 F2 的运行器尚未实现。C 阶段的 selections.json 只能写一次，若现在不实现，F2 的变体以后无法按预注册在 C 上选择。因此在正式运行前补上实现并实测。
- **实现**：
  - `scripts/run_gram.py` 对 EVA、CLIP 两个塔额外缓存 G 的前 k 个特征对（`data_derived/cache/S9/gram_topk/`），数学上就是 F1 所用的同一个 G。
  - `scripts/run_rho.py` 按 `scripts/s3_rho.py`（S3 审计）的定义计算 ρ_k、ρ_1、c1、c1_rel，k=8（与 S3 一致；DECISIONS 原先未写明 k，此处补记），并对每图记录自检 |‖Jv₁‖−σ₁|/σ₁，> 1e-3 的行不进入分析。
  - `stats/assemble.Store.f2`；`c_phase.py` 在 C_sub100 上为 5 个 EVA↔CLIP A-enc pair 选 F2 变体（写入 selections）；`e_phase.py` 的 `secondary_F2` 在 E_sub300 上用与 N1 相同的 g 统计量和 CI，**不进 Holm、不进族级与全局判定**。
  - 两条管线各加一步 `run_rho.py`（C：C_sub100；E：E_sub300，包含在 GRAM_SET 中）。
- **实测**（`logs/S12_smoke/f2_check.log`）：
  - GPU smoke（C 第 3–4 张）：每图 1.5–1.8 s，自检相对误差 4e-6 至 1.3e-5；缺少特征对缓存的图被报告并跳过。
  - 合成检验（加入 F2 噪声行）PASS：5 个 pair 都有 F2 次级结果（均为 no_increment，与植入一致）。
  - 正式 F2 增量约 400 图 × 2 s ≈ 0.2 GPU-h，不改变 F7 的预算判断。

### F9 非 pilot 图像使用审计（2026-10-14；S15 写作核查时发现）
- **审计范围**：所有在 C 冻结前读取过 EarthVQA Val 图像的脚本与测试。
- **产生结局的运行全部只用 pilot**：S3 与 S3-R2 的迁移探针、LVLM 探针、margin 行和 ρ 行，图像全部落在冻结置换的 [0,300) 内（逐文件核对：0 张越界）；S7/S8/S12 的检查用的也是 pilot 前缀或 C 图像。
- **越界的只有三项像素/特征级数值检查**，都写于 S3（划分尚未存在时），读的是按文件名排序的 Val 前若干张：
  - `tests/test_preprocess.py`：8 张，`2522.png`–`2529.png`，置换下标 1235、1539、460、1594、1467、619、1429、1653，即 7 张在 E、1 张在 C；
  - `scripts/s3_check_autodiff.py`：`2522.png`（E）；
  - S3/S8 稠密子空间估计器检查：`2522.png`（E）。
- **这三项都不涉及问题、答案、目标 LVLM 输出或任何攻击**，只读干净像素与编码器特征（预处理余弦、24 维受限特征的奇异值），因此不暴露任何结局信息，也不可能影响 C 阶段的任何选择。
- **处理**：
  - S8 稠密子空间检查改为 pilot 图像 `PERM[1]` 重跑（`tests/test_spectral_estimators.py` 增加 `image` 参数）。原结果保留在 `results/S8_diagnostics/estimators_v1_dense_on_E_image.json`。
  - 重跑时 Qwen 的参考值 `svdvals(J)` 在 1024² 下需要 > 7 GiB 工作区，被 `vram_guard` 拦下 OOM；改为从 J Jᵀ（k×k）的特征值取奇异值，数学上相同。
  - 论文 Methodology 的防泄漏一节如实写明这三项检查。

## B. 待冻结（后续步骤）

| 项 | 冻结于 | 现状 |
|---|---|---|
| `κ` / `ρ` 的最终定义与名称 | ✅ **S4 已冻结**（P7：作为被评测候选量 F1/F2） | S3：κ_W 与 ρ 作为预测量**均不过关**；「条件数」称谓已弃用（A3.1） |
| 估计器（σ_max / 迹 / 有限差分）与误差界 | ✅ S3 已冻结 | 见 A3.1 |
| `m_T` 与 `Φ` 阈值律的形式 | **R1 已定**：`Φ` 删除；m_T 仅作被评测候选量 | m_T 仅有探索性信号（LLaVA←EVA）；Φ/拐点**未验证** |
| 主 ε（由与主评测严格分离的校准集决定） | ✅ **S4 规则已冻结**（P5） | 数值在 C 阶段按规则得出 |
| 设计题/评测题划分规则与最小题数 | ✅ **S4 已冻结**（P3、P6） | MIN_CORRECT=5 |
| 主 ASR 分母口径与共同正确交集回退规则 | ✅ **S4 已冻结**（P6） | |
| 统计方法（聚类/重采样/CI/功效） | ✅ **S4 已冻结**（P8、P9） | |
| 算力预算与抽样规模 | ✅ **S4 已冻结**（P10） | 速率由 S12 实测 |
| 地理划分方案与缓冲半径 | ✅ **S5 已冻结**（F1） | RSVQA-LR r\*=5 km，C 118 / E 654 |
| 随机种子 | ✅ **S4 已冻结** | 攻击 seed 0（重测用 1）；随机噪声 seed 1；bootstrap seed 0 |
| 语义锚是否引入及来源 | ✅ **S4：不引入** | 无候选量需要跨模型表征空间 |
| F 方向定位（主结论 vs 探索性） | ✅ **S5：降级为探索性**（F3） | |

---

## C. 变更记录

| 日期 | 变更 | 原因 |
|---|---|---|
| 2026-09-17 | 建立本文件；冻结 A1–A6 | S1 审计完成 |
| 2026-09-17 | 补装 LaTeX + poppler-utils 并实测编译链路；冻结 A0 | S2 前置 |
| 2026-09-17 | 冻结 A2（S2 文献侧约束）；`κ` 标记为必须改名 | S2 发现符号冲突与三篇高威胁先行工作 |
| 2026-10-14 | 写入 F9：非 pilot 图像使用审计——产生结局的运行全部在 pilot；三项 S3 期像素/特征级检查读过 8 张后来属于 C/E 的干净图（无标签/输出/攻击）；S8 稠密检查改为 pilot 图重跑 | S15 写作核查 |
| 2026-10-14 | 写入 F8：F2（次级）实现与纳入，k=8；实测每图约 1.7 s；合成检验 PASS | 预注册要求 F2 在 S12 实测后纳入；selections 只能写一次 |
| 2026-10-14 | 写入 F7（S12 结果）：smoke 全链路 PASS；修复 6 处；攻击图重算非逐位确定；实测预算超限 → 预注册超限规则第 1 步触发、第 2 步取决于 ε\*；合成检验 PASS；优越性分支保守（局限） | 执行 S12 |
| 2026-10-14 | 写入 F6（S12 smoke 模式：输出重定向；E 集映射为 C 前缀；只报告汇总量） | 执行 S12 |
| 2026-10-13 | 写入 F5（S7–S11 实现层）：MiniGPT-v2 LoRA 修复；视觉塔不量化（探针 caveat）；解析器/提示冻结；精确 Frobenius；Gram 显存修正 + vram_guard；强度审计读出；Qwen 保真度原判据失败 → 诊断 → 修正判据通过 | 执行 S7–S11 |
| 2026-10-13 | 写入 F4（S6 实现层）：RSVQA-LR 每图 ≤20 道评测题；DIOR 编号约定；定位框格式（待 S7 核实）；数据清单 | 执行 S6 |
| 2026-10-13 | 写入 F（S5）：RSVQA-LR 地理划分（sha256 9f8ad4289f0b…）、EarthVQA 块 bootstrap 敏感性分析、F 方向降级 | 执行 S5；用户授权连续执行 |
| 2026-10-13 | 写入 P（S4 预注册），冻结 `configs/preregistration.yaml`（sha256 54170097a182…）与 `S4_earthvqa.json`（d73be5c72201…） | 执行 S4 |
| 2026-10-13 | 写入 R1：方向改为预注册的图像级迁移可预测性评估；放弃 H1–H7 的正向主张；κ(type) 与 Φ 删除 | 用户授权执行者选择；S3 STOP + R2 DOWNGRADE |
| 2026-10-12 | 写入 A4.1：S3-R2 = `DOWNGRADE`；m_T/rand_flip 不得作为优于平凡基线的预测量 | 预声明判据 ② 未满足（`FEASIBILITY.md` §7） |
| 2026-10-12 | 写入 A4：S3-R2 确认性预声明（新图 [100,300)） | 用户选择 R2 |
| 2026-10-12 | 写入 A3.1：S3 gate = `STOP / REVISE`；弃用 κ 符号与「条件数」称谓；冻结估计器；100 张探针图从未来检验中排除 | 预声明判据未满足（`FEASIBILITY.md` §1） |
| 2026-10-11 | 写入 A3（S3-P 探针预声明）；`results/S3/kappa_audit.json`（v1）作废 | v1 白化把 PCA 白化矩阵乘在错误一侧（`W@J` 而非 `Wᵀ J`），且 n≤400<D=1408 使零空间被 1/√eps 放大；由 `scripts/s3_whitening_audit.py` 取代 |

---

## D. 环境变更记录

| 日期 | 操作 | 影响 |
|---|---|---|
| 2026-09-17 | `apt-get install` texlive-latex-base/recommended/extra/fonts-recommended/science/bibtex-extra/publishers + poppler-utils | 本地 LaTeX 编译可用；`query.pdf` 可提取；S20 不再受"无 LaTeX"阻塞 |
| 2026-10-27 | 经用户批准，`venv/bin/pip install pycocoevalcap`（1.2）；Java 使用系统已有的 OpenJDK 25 | RSICD 的 CIDEr-D 补充分析可以计算（F16） |

**原始五数据集、六个模型权重、参考资料目录自始至终未改动**（S1–S3 对它们的全部操作为只读；S3 的衍生数据只写入 `data_derived/`、`results/`、`logs/`）。

### F10 S16 提速与 fp32 精度修正（2026-10-14；在任何正式 C/E 运行之前）
- **动机**：用户要求「想办法加速再启动实验」。预算中 F1 精确 Gram 约占一半（116 h / 236 h），其中 Qwen 每图 204 s。
- **数据纪律**：塔级测试只用 pilot 图像 PERM[1]（F9）；LVLM 级测试只用 S12 smoke 已用过的 C[:2] / C[0] 的 clean 图，只记录耗时、显存和两种实现的输出是否一致，不计算、不查看任何准确率或翻转率。
- **定位**（`tests/profile_gram_vjp.py` → `logs/S16_speed/profile_qwen2vl_vit.txt`）：Qwen 的一次 VJP 用时 144 ms，其中 31.5 ms（22%）花在 patch embedding 的 Conv3d 输入梯度上（cuDNN 通用 fp32 3D dgrad kernel）。这个卷积的 kernel 等于 stride，数学上就是一次 1024×1176×1280 的矩阵乘。
- **采用的改动**（全部是同一函数的不同实现；备份 `*.bak_S16speed`）：
  1. `src/models/vision_towers.py`：三个独立视觉塔的 patch embedding 卷积换成 `PatchLinear`（reshape 加一次矩阵乘，共享原权重）。float64 下前向与梯度与卷积的差 ≤ 2e-15。
  2. `src/pipeline.py` 的 `vram_guard()`：显式关闭 TF32（`cudnn.allow_tf32 = matmul.allow_tf32 = False`）。
  3. `src/estimators/jacobian_gram.py`：`batch=1` 时直接逐行 VJP，不经过 vmap；返回各阶段耗时。`scripts/run_gram.py` 按塔取最快批大小：Qwen 1、CLIP 1、EVA 16。
  4. `scripts/run_eval.py`：BLIP 系（InstructBLIP、BLIP-2 OPT、BLIP-2 T5、blip2opt_nf4）每张图的全部题目一次生成（≤ 20 题）。
- **精度发现（重要）**：PyTorch 默认 `cudnn.allow_tf32=True`，所以 S8/S12 中按预注册应为 fp32 的视觉塔，其 patch 卷积实际以 TF32 运行。在 pilot 图上用 float64 真值检查（`tests/check_patch_precision.py` → `results/S12_smoke/patch_precision.json`；σ_max 用子空间迭代，与精确 Gram 一致到 < 1e-5）：

  | 塔 | 旧实现（cuDNN 默认 TF32） | 真 fp32 卷积 | 新实现（PatchLinear，真 fp32） |
  |---|---|---|---|
  | EVA | 3.1e-4 | 3.1e-4 | 2.3e-4 |
  | CLIP | 6.4e-3 | 6.4e-3 | 5.7e-3 |
  | Qwen | **5.3e-2** | 1.4e-3 | 8.8e-3 |

  新实现在三个塔上都不差于旧实现，Qwen 从 5.3% 降到 0.9%。剩下的 0.02%–0.9% 是 fp32 舍入经前向放大后的结果，单图单次测得，应视为量级。smoke 图上 sd(log σ_max) 为 0.8–1.9，这一误差约为图间离散度的 1%–5%。**S8 的「σ₁ 相对误差 < 1e-3」衡量的是两个 fp32 估计器之间的一致性，而不是与 float64 真值的距离**；论文写估计器精度时必须区分这两者。
- **实测提速**（`results/S12_smoke/speedup.json`、`eval_batch.json`）：
  - 每图精确 Gram：Qwen 217 s → 136 s，CLIP 33.5 s → 30.1 s，EVA 42.4 s → 41.9 s。
  - BLIP 系查询快 1.2–1.7 倍；原始答案在 250 条中有 247 条逐字相同，其余为贪心解码的近似并列。clean 与扰动条件始终使用同一种分批。
- **测过但拒绝**：
  - TF32 矩阵乘：σ_max 误差 10%，只快约 6%。
  - 高效 SDPA kernel：不更快，误差 6e-4。
  - 更大的 vmap 批：更慢。
  - A-e2e 多题合批（`results/S12_smoke/e2e_chunk.json`）：与逐题相比，梯度余弦 LLaVA 0.91、Qwen 0.25、BLIP-2 OPT 0.80，而同设置重复两次的余弦为 0.98、0.9997、0.9996。padding 改变了实际优化目标，所以 A-e2e 保持每次反传一题，代码已还原。
  - LLaVA、Qwen2-VL、MiniGPT-v2 整图一批：只快 0–7%，MiniGPT-v2 在 20 题时 OOM。保持每批 8 题。
- **预算**：按 S12 实测速率乘以上述实测比例估算，ε\*≠4 时约 198.1 h，ε\*=4 时约 194.4 h（提速前为 236.3 / 241.9 h），单卡约 8.1–8.3 天。这是估算，不是完整重测。**F7 的超限规则结果保持不变**：规则按 S12 实测速率触发，冻结的缩减顺序不重开；节省的算力全部用于提前得到结果，功效后果与 F7 相同。
- **旧结果**：S7/S8 的旧输出保存为 `results/S7_smoke/towers_preS16.json`、`results/S8_diagnostics/estimators_preS16.json`；开跑前检查已在新代码上重跑（结果见下条）。旧代码生成的攻击图都只属于 smoke。
- C 阶段冻结记录顺延为 F11（`docs/S16_handoff.md` §3.3）。
- **新代码上的开跑前检查**（`logs/S16_speed/preflight.log`，2026-10-14）：`test_s4_splits`、`test_data_and_parsers` 9/9、`test_stats_and_isolation` 7/7、`test_towers` 全部 PASS；`test_s8_estimators` PASS：σ₁（精确 Gram 与迭代）相对误差最大 1.2e-4（EVA），Qwen 为 5.3e-7；Hutchinson |z| 均 < 3。第一次运行时 Qwen 阶段 OOM，原因是测试里写死了 batch=16（新代码的生产设置是 1），已改为使用 `run_gram.BATCH_OF` 后续跑。`check_data_immutable --verify --full` PASS；生产脚本 `run_gram.py`（SMOKE，C 第 3 张图）上 Qwen 每图 133.7 s；正式输出目录仍不存在。

### F11 C 阶段冻结（2026-10-17）
- `results/S4C/selections.json` sha256 = `016fff94eac8eebc8d09c307caceeee7978d0b3ae62e73481d783f6467203ab0`（由 `pipeline_c.sh c2` 生成；之后才允许运行 E 阶段）

### F12 撤销 F7 的 E 阶段缩减（2026-10-17；在 F11 冻结之后、任何 E 运行之前，未查看任何 E 结果）
- **决定**：A-e2e 与 F1 精确 Gram 在 E 上都跑完整 E（1069 张），不再按 F7 只跑 E[0:600]。运行方式：`E2E_SET=E GRAM_SET=E`（`scripts/run_e_phase.sh`）；`e_phase.py --e2e-set E --f1-set E`；`validate_results.py` 读取同样的环境变量（默认值仍为 F7 规则，备份 `scripts/validate_results.py.bak_F12`）。
- **理由**：F7 超限规则是按 S12 实测速率（提速前）触发的。F10 提速后，按同一预算表估算，不缩减时总量约 240 h，低于预注册上限 250 h，触发前提已不成立。由用户在 2026-10-17 决定（采纳助手建议：时间允许时撤销缩减）。
- **性质**：这是对预注册超限规则执行结果的偏离，只增加样本、不删除任何预注册分析；决定时尚未运行或查看任何 E 阶段数据。论文中按偏离如实报告。
- **功效**（`results/S4/power.json` 预注册表）：n=1069 时增益 CI 半宽中位数约 0.081（n=600 时 0.109）；真实 g=0 时判出「无增量」的功效 0.67（n=600 时 0.44）。
- **预算（估算，非实测）**：E 阶段约 185–190 h（缩减时约 142.5 h）。额外部分主要是 A-e2e 多 469 张（约 13 h；C 阶段实测 A-e2e 比预算慢 1.2–1.3 倍，可能约 17 h）、对应的目标评测（约 4 h）和 F1 Gram 多 469 张（每图约 208 s，约 27 h）。
- E_sub300（F2 耦合、seed 1 稳定性）与 E_sub400、E_sub200 子集不变。

### F13 E 阶段中断与 MiniGPT-v2 pad_token_id 修复（2026-10-21）
- **现象**：2026-10-20 22:45，`run_eval.py --target minigptv2 --set E_sub400 --kinds integer,area_interval,rural_urban` 在第 3 张图（3165.png）报 `CUDA error: device-side assert`（`indexSelectSmallIndex: srcIndex < srcSelectDimSize`），流程以 `ALL PIPE_DONE rc=1` 结束，约 24.7 h 未运行。在这之前，E 阶段的攻击全部完成，LLaVA / InstructBLIP / BLIP-2 OPT / BLIP-2 T5 的评测与 margin 也已完成，MiniGPT-v2 的 E 主条件、E_sub300 和 e2e 评测已完成。
- **原因**：MiniGPT-v2 底座 `Llama-2-7b-chat-hf/generation_config.json` 中 `pad_token_id = 32000`，等于 `vocab_size`，属于越界 id。官方 `minigpt_base.generate` 不传 pad id。同一批次中某个问题先生成 `</s>` 时，HF 会给这一行填 32000；如果后面还有生成步，就会把它送进 embedding 查表，GPU 断言随即触发。yes/no 题（`max_new=4`）在 C 和 E 中从未出现这种情况。次要题型（`max_new=8`）的答案长短不一，首次触发。S12 smoke 只跑了 2 张图，没有暴露这个问题。
- **修复**（`src/models/lvlm.py`，备份 `lvlm.py.bak_F13`）：`MiniGPTv2.__init__` 中若 pad id 为空或 ≥ vocab_size，就改用 `</s>`（2）。官方 decode 会丢弃 `</s>` 之后的全部内容，所以修复前没有崩溃的输出都不会改变。不改动 MiniGPT-4 官方仓库。
- **核验**（`tests/check_minigpt_pad.py` → `logs/E_fix/check_minigpt_pad.log`，**PASS**）：
  - 重新生成崩溃前已存的 25 行 E_sub400 次要题型结果（2630、2559 各 12 行，3165 有 1 行）：24 行逐字相同。另 1 行（2630.png，`enc:qwen2vl_vit:16:s0`，area_interval 第 5 题）旧值为 `'10-20<pad>'`，新值为 `'10-20'`。这是旧代码在最后一步生成了 id 32000、未再查表、因而没有崩溃，留下的字面 `<pad>`；新值与 batch=1 的结果和 4 次重复的结果都一致，解析后的预测相同。
  - 测试中的第二项误用了第 2 张图 2559.png（我当时把崩溃图认错了），该图在崩溃前已完成，因此这一项只能说明修复后正常运行，不能证明崩溃已经修复。真正的崩溃图 3165.png 由续跑的正式流程用修复后的代码通过（`logs/E/eval_minigptv2.log`：2026-10-21 23:49 `[3/400] minigptv2 earthvqa/3165.png 7.4s`），之后继续正常推进。测试脚本已改为使用第 3 张图，但未重跑。
- **影响范围**：在全部已存评测结果中统计 `<pad>`（6 个目标模型，约 19.8 万行），只有上述 1 个答案含有它，且解析后的预测不变。C 阶段所有结果（含 MiniGPT-v2 的 yes/no）都不受影响，F11 的冻结不受影响。该行保持原样，没有改写结果文件；论文附录如实注明。
- **续跑**：重新运行 `scripts/run_e_phase.sh`，已完成的行和 PNG 都会跳过。

### F14 S17 分析与写作中的实现决定（2026-10-27；均在 E 阶段验证 PASS 之后，主检验 N1–N3 的数值未改动）
- **次级分析脚本**：预注册列出、但 `e_phase.py` 未实现的次级/描述性分析由新脚本 `scripts/secondary.py` 计算，输出 `results/S10/secondary.json` 与 `paper/tables/sec_*.tex`。包括：目标健康度、any-change/INVALID、六模型交集覆盖率、D1 同塔−跨塔配对对照、精度对照、次级题型、LHRS、DIOR、A-e2e 强度审计、范数与耗时。合并率按「题目级合并比例 + 图像 bootstrap（B=2000，seed 0）」计算，这是实现层面的选择。
- **交集覆盖率 0.157 < 0.20**：按预注册回退，D1 使用逐目标分母，并标注「不可比」。
- **D1 对照的定义**：按 yaml「per target same-tower minus mean cross-tower」实现。每个目标取同塔源翻转率减去两个跨塔源翻转率的均值，在三个源都可用的图上配对。A-e2e 中同塔源就是目标自身（白盒）时，加 `*` 标注。
- **RSICD**：`pycocoevalcap` 未安装，按预注册回退剔除，原始描述已存档。如需补算，必须先经用户批准安装。
- **设计→评测差距**：E 阶段没有在目标上评测设计题，只报告 C 阶段的强度审计（源模型，C_sub150[0:50]，4/255）。这一项如实记为未完成。
- **N3 敏感性**：只作描述性报告，不改变判定。若对 A-enc 也采用 split-half 判据，被标记的 pair 为 18/24。论文中明确写明这不是预注册规则。
- **城乡分层**：属于 F3 冻结的探索性分析，只出现在 Discussion，不做检验。
- **表格**：`make_tables.py` 新增 `d1_matrix.tex`、`rsvqa.tex`、`block.tex`，判定字母化（备份 `make_tables.py.bak_S17`）。所有表格都是机器生成。
- **bib**：含内部核查说明的 10 个 `note` 字段改名为不打印的 `internalnote`（备份 `references.bib.bak_S20`）。`Hu2023GeoChat` 的作者列表仍未核实。

### F15（2026-10-27）论文修订 1（按用户 7 条修改意见；不改变任何结果数字）
- **段落写法**：全文去掉“粗体或斜体短句开头、后接句子”的段落与列表（Sections II–IV 和补充材料），改为连贯行文。备份为 `sections/*.bak_rev1`。
- **Discussion**：压缩为 4 个自然段、约 430 词，不设小节。原长版保留为 `05_discussion.tex.bak_rev1`。
- **示意图**：Fig. 1–3 改为手写 SVG，`figures/fig*.svg` 经 Edge headless 转成矢量 PDF。Fig. 1 采用卡通图标风格，Fig. 2–3 采用虚线分区卡片风格。图中不出现任何实验结果。
- **结果图**：新增 `scripts/make_figures.py`，生成 6 张结果图（calib、n1_forest、reliability、d1_heatmap、rsvqa_scatter、precision）。数据只读 e_phase.json、secondary.json 和 selections.json，来源 hash 记录在 `figures/results/PROVENANCE.txt`。
  - cphase、n2n3、d1_matrix、rsvqa、sec_precision 五张表移到补充材料；N1 表保留在正文，并另配森林图。
- **作者信息**：作者块与作者简介按 VSTA R1 提交版源文件填写。
- **通栏表**：table* 中的表改用 `tabular*` + `\extracolsep{\fill}`，铺满版心，由脚本生成。
  - `secondary.py` 新增 `--tables-only` 参数，只从现有 json 重写表格；运行后 `secondary.json` 的 sha256 不变（5f183f35…）。
- **删除内容**：删除 Reproducibility Statement，原文件改名为 `07_reproducibility.tex.removed_rev1`；删除正文中所有面向对话的草稿字样。
- **题目**：改为 “Predicting Image-Level Adversarial Transfer Between Remote Sensing Vision-Language Models: A Pre-Registered Evaluation”，不含问号。
- **图 2/3 第二版（同日）**：按用户提供的新参考图（Stage 1/Stage 2 两大蓝色虚线框）重画。Stage 1 上排从左到右、下排从右到左，并配橙色放大框；Stage 2 分 A/B/C 三个子模块，含决策菱形和反馈箭头。内容不变，图中仍不出现任何结果。
- **图 2/3 第三版（同日）**：按用户第三张参考图（Step 1/2 粉色与淡紫色大框、编号步骤、底部图例条）重画。
  - 图 2 是全流程主图，占通栏，2000×1130 画布，含 ①–⑫ 步骤：数据划分、攻击、查询、翻转率、候选、选择、冻结、哈希门、N1、N2、N3、D1。
  - 图 3 按用户“主次分明”的要求简化为单栏小图，只画估计器：前向一行、导数一行、特征值一行。图注相应缩短。
  - 图中的矩阵、柱状和区间都是示意，不是结果。

### F16（2026-10-27）补算 RSICD 的 CIDEr-D（用户批准安装 pycocoevalcap）
- **做法**：只对 E 阶段已存档的描述打分（`results/S9/eval/{llava,qwen2vl}.jsonl`，rsicd：300 张图 × 5 个条件，每图 5 条参考描述），没有重新生成任何描述。
- **计算**：新脚本为 `scripts/rsicd_cider.py`。
  - 指标按预注册使用 pycocoevalcap 的 Cider（即 CIDEr-D）加 PTB tokenizer，计算每张图的分数。
  - 文档频率由这 300 张图的参考描述计算，各条件的参考描述相同，所以分数可以跨条件比较。
  - 区间为图像 bootstrap（B=2000，seed 0）。
- **输出**：`results/S10/rsicd.json`、`paper/tables/sec_rsicd.tex`。
- **结果**：
  - LLaVA：干净图 0.294。CLIP 攻击下降 0.281，所有描述都变了；EVA 攻击下降 0.088；QwenViT 攻击下降 0.018、随机噪声下降 0.008，两者区间都包含 0。
  - Qwen2-VL：干净图 0.095。QwenViT 攻击下降 0.069，CLIP 下降 0.055，EVA 下降 0.035，随机噪声下降 0.025。
- **论文**：第 IV 节偏差段落改写为“事后打分、未重新生成”；次要分析部分新增 RSICD 一段和表 `tab:rsicd`；补充材料的偏差段落同步修改。`secondary.json` 里旧的 `rsicd: dropped` 条目以 `rsicd.json` 为准。
- 这是描述性补充，不影响 N1–N3 和全局结论。

### F17（2026-10-27）结果图按 SCB 论文风格重画（数字不变）
- **统一样式**：全框面板，顶部或右侧加灰色分面条；配色以藏青 #34558f 和红色 #e2493b 为主；数值直接标在图上；每个子图下方标 (a)/(b)。
  - 字体为 Nimbus Sans（Helvetica 的开源替代），已用 fontTools 转成 TrueType，存为 `figures/fonts/*.ttf`，保证 PDF 嵌入的是真正的 TrueType 字体。
- **calib**：每个 pair 一条细线，加两条攻击族均值粗线；预算柱状图上标出数值，并用阴影列标出 ε*。
- **n1_forest**：改为 2×3 分面（攻击族 × 预测器族），标出每个 g 值。
- **d1_heatmap**：改用白–橙–红色标，同编码器的格子用藏青框标出。
- **reliability**：改为三个面板：(a) N2；(b) A-enc 的 N3 哑铃图（seed retest 与 split-half）；(c) A-e2e 的 split-half。
- **rsvqa_scatter**：从散点图改为“点加均值条”（与 SCB 图 1 相同），每个预测器族一组点，只用 12 个 A-enc pair，两个数据集并列。
- **precision**：改为哑铃图（与 SCB 图 7 相同）。
- **文中改动**：相应更新 04_experiments.tex 中四个图注，补充材料中一处措辞同步修改。
- **字体修复**：Fig. 2 和 Fig. 3 的 SVG 字体后备加上 Cambria Math，去掉 Edge 用 Noto Serif SC 回退产生的 Type 3 字体。main.pdf 现在没有 Type 3 字体。
- `scripts/make_figures.py.v2` 是本次新版脚本在微调之前的副本，不是上一版。上一版没有单独备份，但它生成的图和数字与本版完全一致，只是样式不同。

### F18（2026-10-27）按投稿前审稿意见修订（用户指令“执行 1–6”）
- **探索性分析（非预注册）**：新增 `scripts/exploratory_rev1.py`，输出 `results/S10/exploratory_rev1.json`（sha256 9126f219…）、`paper/tables/expl_{summary,pairs}.tex`。全部使用冻结的 f\*/b\*，B=2000，seed 0，不做多重比较校正，也不改变任何预注册判定。
  - X1（回应 C001）偏相关 ρ_S(f\*, y | b\*)：F1 的 |ρ| ≤ 0.149，区间排除 0 的有 3/24；F3、F4 为 24/24。
  - X1 的 ΔR²（嵌套 OLS 的 ΔR² 按构造 ≥ 0，所以只报中位数和最大值）：F1 为 0.001/0.022，F3 为 0.079/0.126，F4 为 0.064/0.210。
  - 多数类答案（No）比例为 0.616。BLIP-2 OPT（0.408）和 InstructBLIP（0.616）的干净准确率区间不在其上方。
  - X2a（回应 C002）：去掉这两个目标后剩 16 个 pair，F3 优效 9 个（涉及 4 个目标），F4 优效 7 个（3 个目标），F1 为 0。
  - X2b（回应 C002）：只保留 ≥5/6 个目标都答对的共识题（占 50.7%），每图至少 3 题。L>0 的 pair：F3 15、F4 14、F1 1；F1 的 U<δ 为 22。
  - 自查时修了两个脚本 bug：(1) 原来按“ΔR² 区间下限 > 0”计数，这个指标没有意义，已删除；(2) X2a 的“不同目标数”原先统计了全部 24 个 pair，改为只统计保留的 16 个，另设字段统计全部 pair。
- **文字修改**：
  - 题目改为 “… Between Vision-Language Models on Remote Sensing Imagery: An Evaluation with a Frozen Protocol”（回应 C003、C008）。
  - 摘要重写，压到 250 词以内，并收窄说法：F1 → “Jacobian 谱统计量”，F3/F4 → “目标对图像的脆弱性”，写明涉及 6/5 个不同目标。
  - 引言：删去 “imperceptible” 的叙事（C004），说明目标模型都是通用 LVLM、没有包括遥感专用模型（C003），定义“内部预注册”（C008）。
  - 第 II 节新增两段：一段说明 g 比较的是关联强度，不是增量信息（C001）；一段定义预注册的含义，说明未公开登记（C008）。
  - Proposition 1 降为公式 (eq:gram)。
  - 第 IV 节：补充 13/24 个最佳基线是源侧统计量（C005），F3/F4 的优效 pair 只涉及 6/5 个不同目标（C006），以及多数类基线 0.616（C002）；新增 IV-H 探索性分析一节和表 tab:expl。
  - Discussion 和 Conclusion 相应重写。
- **补充材料**：新增逐 pair 的探索性分析表；题目同步修改。
- **参考文献**（`references.bib`，备份 `.bak_rev1`）：
  - 所有打印的 note 都改为 internalnote。
  - 专有名词标题加了大括号。
  - 经 WebSearch 核实并更新了 6 条：GeoChat（CVPR 2024，6 位作者）、LHRS-Bot（ECCV 2024）、RSICD（TGRS 56(4)）、RSVG（TGRS 2023）、BLIP-2（ICML 2023）、InstructBLIP（NeurIPS 2023）；Schaeffer 一条更新为 ICLR 2025。
- 正文因此从 16 页增至 17 页。

### F19（2026-10-27）补写 Related Work（用户指令）
- **新增内容**：新增 `paper/sections/01b_related.tex`，作为第 II 节，分四个小节：
  1. 对抗样本迁移性；
  2. 针对 LVLM 的攻击（含遥感领域）；
  3. 迁移性的预测与评估；
  4. 预注册与等价性检验。
  - 对每篇文献的描述只限于其标题和摘要能支持的内容。
- **引言**：删去与 II-C 重复的一句文献罗列，改为指向第 II 节。
- **参考文献**（`references.bib`，备份 `.bak_rw`）：
  - 原先作者列表写着 “Author list not verified” 的 3 条已经 WebSearch 核实并补全：arXiv 2412.08108（Kim et al.，v3 的标题，key 沿用旧名）、VT-Attack（Wang et al.，ACM MM 2024）、InstructTA（Wang et al.）。
  - 新增 3 条，均经 WebSearch 核实：Nosek et al. 2018（PNAS 115(11)）、Lakens 2017（SPPS 8(4)）、Xu & Ghamisi 2022（TGRS 60）。
  - bib 中已没有任何未核实的作者条目。
- **结果**：被引文献从 29 篇增至 57 篇；正文 18 页；编译无未定义引用、无 overfull、无 Type 3 字体。
- **一处差错与修正**：写入 bib 时，外层 bash 双引号吞掉了 `$t` 和 `\"`，导致 Lakens 条目的标题和作者名受损。编译报错后已改用 Edit 修正，其余新条目逐条核对无损。

### F20（2026-10-27）探索性遥感目标 GeoChat-7B（用户批准下载并补测；非预注册）
本节在结果出来之前写定。
- **权重**：MBZUAI/geochat-7B，revision cca91eb4，Apache-2.0，约 14.1 GB。
  - 经 hf-mirror.com 下载（本机连不上 huggingface.co），下载完成后记录 SHA256SUMS（`scripts/download_geochat.sh`）。
  - 存放于 `/home/llm123/paper/LVLM/models/geochat-7B`（新增目录，不改动任何已有权重）。
- **转换**（`scripts/convert_geochat.py`，输出 `models/geochat-7b-hf`）：
  - 按 GeoChat 官方推理流程：视觉塔用 openai CLIP-L/14-336（即 llava-1.5-7b-hf 中的同一份权重），位置编码按官方 `clip_interpolate_embeddings` 插值到 504 px（bicubic，align_corners=True）。
  - LLM 和 mlp2x_gelu projector 取自 GeoChat。词表补到 32064 行，补的行取均值行。
  - 将视觉塔与 checkpoint 自带的视觉权重比对，最大差需 < 1e-2，否则停止。
- **推理**（`src/models/lvlm.py: GeoChat`，备份 `.bak_geochat`）：
  - 与 LLaVA 相同：LLM 用 NF4、视觉塔和 projector 保持全精度，问题后缀 “Answer with yes or no.”，batch 8，贪心解码，max_new_tokens 4。
  - prompt 按官方 `llava_v1` 模板，含 system prompt。
- **数据**（`scripts/run_geochat.py`，输出 `results/S11_geochat/`）：
  - 只使用已存档的干净图和攻击图，不跑新攻击；ε=16/255。
  - 条件：clean、rand:16、3 个 A-enc 源，以及 3 个 A-e2e 源（C 上只用 C_sub150）。
  - C 和 E 都查询，并记录 clean margin。
  - 预注册的 `results/S9` 和 `P.TARGETS` 都不改，所以所有预注册分析的结果不受影响。
- **门槛**（`scripts/run_geochat.sh`）：先在 C 的前 5 张图上做 smoke 测试，有效回答率需 ≥ 0.90，否则停止。
- **分析**（`scripts/geochat_analysis.py`，预先写定）：
  - 目标健康度：干净准确率、与多数类比例的比较、有效回答率、剔除率。
  - 4 个跨编码器 pair：b\*、F3 变体、F1 变体在 C 上用 C 阶段的 `select` 选出，然后在 E 上用 `n1_test` 计算 g 与 CI，只报告 Holm 校正前的判定。
  - 偏相关 ρ_S(f\*, y | b\*)。
  - D1：6 个源 → GeoChat 的平均翻转率，同编码器减跨编码器的配对对比，并与 LLaVA 的数值并列。
  - 不计算 N2：现有的漂移特征来自 336 px 的 CLIP 塔。
  - 结果只作为探索性内容写入论文，不改变任何预注册判定。
- **执行记录**：
  - 19:50 第一次下载失败：hf CLI 经镜像下载时被转到 Xet CAS，返回 401 Unauthorized，6 次重试都失败。
  - 下载脚本 v1 的缺陷：失败时仍写了 DONE 标记，管线的权重存在性检查拦住了这次失败，没有往下执行。
  - 改为 v2：用 curl 从镜像的 resolve URL 断点续传，并按 revision 的 LFS sha256 校验；只有校验全部通过才写 DONE。
  - 管线改为只认 “v2 start” 之后的标记。19:54 重新启动。
  - v1 的日志保留在 `logs/geochat_download.log` 的前半部分和 `logs/geochat_run.log` 中。
  - 21:39 v2 下载完成，两个分片和 tokenizer.model 的 sha256 全部 OK（14 GB）。
  - 21:41 转换门槛 STOP。原因在门槛本身的设计：GeoChat 检查点里存的是未插值的 CLIP 位置嵌入（577×1024），GeoChat 在加载时才插值到 1297×1024；转换脚本拿检查点直接和插值后的张量比形状，所以这一项必然不一致。其余 390 个视觉张量的最大差值为 0.0。
  - **门槛修订（REVISE，比原门槛更严，不放宽阈值）**：新增 `scripts/check_geochat_pe.py`，对位置嵌入单独检查两项：(a) 检查点的 577 PE 与 llava-1.5-7b-hf 的 CLIP PE 的最大差值；(b) 转换后的 PE 与 GeoChat 插值函数作用于检查点 PE 的结果的最大差值。两项都须 < 1e-2；允许的形状不一致只能是 PE 这一个键，其余规则不变。权重和转换结果都没有重做，修订后重新启动管线。
  - C 阶段完成（margin C、eval C）。GeoChat 在 C 上的干净准确率 0.497，预测为 Yes 的比例 0.87；C 的多数类（No）比例约 0.61，LLaVA-1.5 在同一批问题上约 0.66。为排除转换或提示词错误，在 margin E 跑到 820/1069 时暂停了管线（脚本可续跑），运行 `scripts/diag_geochat.py`（C 的前 20 张干净图，305 个问题，结果在 `results/S11_geochat/diag/diag.json`，只用于诊断，不进入任何分析）：
    - A：GeoChat + 本次运行的提示词：acc 0.475，Yes 比例 0.875；
    - B：GeoChat + 它官方的短答后缀（"Answer the question using a single word or phrase."）：acc 0.443，Yes 比例 0.908；
    - C：LLaVA-1.5 + 与 A 相同的系统提示模板：acc 0.672，Yes 比例 0.548（LLaVA 自带模板：0.702 / 0.492）；
    - D：GeoChat 对 3 张图的自由描述通顺，且与图像内容相符（道路和车辆、城区和车站、桥梁），说明视觉通路和语言模型都正常。
  - 结论：偏向 Yes 来自 GeoChat 本身在 EarthVQA 是/否问题上的行为，不是转换或模板造成的；无法排除的残余因素是 NF4 量化（LLaVA 用的是同样的设置）。按预先写定的方案，提示词保持不变，恢复管线。论文中 GeoChat 将和 BLIP-2 OPT 一样，列为不高于多数类比例的目标。
  - 2026-10-28 17:49 管线全部完成（GEOCHAT_ALL_DONE，E 中缺失的扰动图为 0）。运行 `scripts/geochat_analysis.py`，结果 `results/S11_geochat/analysis.json`（sha256 58f23a34…）；重跑一次后哈希相同，结果可复现。
    - 健康度：E 上干净准确率 0.489，多数类比例 0.616，有效回答率 1.000，剔除率 0.070（994/1069 张图保留）。
    - N1（Holm 校正前）：F1 在 4 个 pair 中全部为 no_increment；F3、F4 在 Qwen 源的 2 个 pair 中为 superior_candidate，在 EVA 和 BLIP-2 源的 2 个 pair 中为 inconclusive。偏相关：F1 的 |ρ| ≤ 0.148；F3、F4 在 4 个 pair 中的区间都不含 0。
    - D1：CLIP 编码器源 0.232（同一扰动在 LLaVA 上为 0.451），其余编码器源 0.093–0.122；端到端 LLaVA 源 0.141（在 LLaVA 上为 0.392）。同编码器减跨编码器的对比：enc +0.125，e2e +0.039。
  - 写入论文，全部标为探索性：IV 节 `sec:exp:expl` 新增一段文字和 Table `tab:geochat`；Introduction、Discussion、Conclusion 中关于范围的表述相应修改。表格生成器改为两位小数并用 F1/F3/F4 作列名（只改格式）。main.pdf 19 页，supplement.pdf 5 页，无 overfull、无未定义引用、无 Type 3 字体。
  - 2026-10-28：按用户要求删除作者 Tianpeng Li，包括作者行、\thanks 中的单位脚注和个人简介（备份 `paper/main.tex.bak_rmauthor`；照片文件 `figures/authors/ltp.png` 仍保留，正文已不再引用）。为把全文压缩回 18 页，把 GeoChat 段落压缩到原来约 60% 的长度：所有数字和判定都不变，删去的只是诊断细节（20 张图上 Yes 比例 0.91/0.55、LLaVA 端到端源的数值），这些细节保留在本条记录和 `results/S11_geochat/diag/diag.json` 中。
  - 2026-10-29 全文检查后修正：GeoChat 段落中回答 Yes 的比例由 87%（C 上的值）改为 E 上的 86%（0.858，重新计算所得）；"absent from LLaVA" 改为 "much weaker"（LLaVA 在相同模板下的 Yes 比例为 0.548，真实答案中 Yes 占 0.392）；探索性小节开头注明 GeoChat 使用的是冻结的选择程序，而不是已冻结的选择结果；第 II 节删去重复的一句，交叉引用改为指向 `sec:method:models`。补充材料新增 "Exploratory GeoChat Target" 一节，包括转换说明、诊断数据、Table S8（选择结果与偏相关，全宽）和 Table S9（6 个源的翻转率，并列 LLaVA 的数值），并把 `results/S11_geochat/analysis.json` 加入可用性清单。main 18 页、supplement 5 页，编译检查全部通过。

## F21 改投 Pattern Recognition（2026-11-01）
- 用户决定不投 TPAMI，改投 Pattern Recognition（Elsevier）。新建 `paper_pr/` 目录，使用用户提供的 els-cas-templates（cas-dc 双栏）。TPAMI 版 `paper/` 保留不动。
- 只改版式，不改任何数字、判定和论述。`sections/`、`tables/` 和 `references.bib` 从 `paper/` 复制而来，改动如下：
  - IEEEkeywords 改为 Elsevier 格式的 keywords（用 \sep 分隔）；删去 \IEEEPARstart。
  - 浮动体位置参数 `[!t]`/`[!h]` 改为 `[pos=t]`/`[pos=h]`：cas-dc 按 key=value 解析位置参数，原写法会使全部插图堆到文末。
  - 两张单栏表格（tab:access、tab:estcheck）加 resizebox；公式 (2) 改用 split 分两行，以适应更窄的栏宽。
- 正文元素：作者、单位、ORCID 和通讯作者改用 cas 宏；基金放在 Acknowledgements，仍为 XXX；参考文献格式为 cas-model2-names。
- 个人简介：IEEE 版中 Xiao 简介里的期刊发表清单和审稿人清单已删去，学位一句略作压缩；其余事实未改。
- Highlights 共 5 条，每条不超过 85 字符，内容只取自摘要，单独存为 `paper_pr/highlights.txt`，不印在 PDF 中。
- 字体：WSL 的 TeX 里没有 STIX/Charis（cas 的默认字体），改用 lmodern，以免出现位图 T1 字体。
- 页脚 "Page x of y"：cas-common 写入 \lastpage 的时间早于最后几个浮动体输出，因此改用 lastpage 宏包。
- 编译结果：main 20 页，supplement 5 页，未定义引用 0，Type 3 字体 0。overfull 剩 1 处，出现在 \maketitle，官方模板原样编译也有同样的 123.6pt 警告，属于类文件本身。bibtex 只有 "empty pages" 警告，对应会议论文本来就没有页码，没有补填。
- 未验证：PR 现行投稿须知的具体要求（摘要字数、页数、简介字数、是否双盲）。官网页面返回 403，第三方页面信息不可靠。
- 2026-11-01（作者变更）：按用户要求，作者 Tianpeng Li 恢复为第 3 作者，并新增 Manman Li 为第 4 作者，Fuyuan Xiao 顺延为第 5 作者。信息来源是用户提供的《Author's Profile-20261101.docx》，包括简介、邮箱和照片：Tianpeng Li 的照片与原有的 `figures/authors/ltp.png` 逐字节相同；Manman Li 的照片新存为 `figures/authors/lmm.jpg`。两人的单位按 docx 原文写为 Cyberspace Force Information Engineering University, Zhengzhou, China；docx 中没有邮编和 ORCID，所以没有填写。本次只改了 `paper_pr/main.tex`，`paper/` 下的 TPAMI 版没有动。重新编译后 main 21 页，未定义引用 0，Type 3 字体 0。
- 2026-11-01（改为单栏）：投稿系统要求 "Papers should be single-column"，因此 `paper_pr` 改用 TeX Live 自带的 cas-sc.cls（已复制到 paper_pr），并配套使用系统版 cas-common.sty；zip 中的版本改名为 `cas-common.sty.zip_dc` 保留，双栏源文件备份为 `main.tex.bak_dc` 和 `supplement.tex.bak_dc`。为适应单栏版式改了三处：`\resizebox{\columnwidth}{!}` 改为 `\adjustbox{max width=...}`，避免小表格被放大；4 张单栏图从 `\columnwidth` 改为 `0.62\textwidth`；每份简介前加 `\needspace{1.5in}`，防止照片压到页脚。编译结果：main 26 页，supplement 6 页，未定义引用 0，Type 3 字体 0。overfull 只有 \maketitle 处模板自带的 1 处。内容未改。
- 2026-11-01（改为双倍行距）：投稿系统要求双倍行距（"double-spaced (1.5 in MSWord)"），因此在 `paper_pr/main.tex` 中加载 setspace，并在 \maketitle 之后使用 \doublespacing。正文、参考文献和简介改为双倍行距；标题页上 cas 模板生成的摘要框以及浮动体内部仍保持单倍行距。main 变为 36 页，未定义引用 0，Type 3 字体 0。内容未改。
- 2026-11-01（行距改为 1.5 倍）：PR 规定篇幅为 20–35 页（含图、表、参考文献、简介和附录），而双倍行距的版本有 36 页，超出上限。PR 的格式说明写的是 "double-spaced (1.5 in MSWord)"，即 Word 中的 1.5 倍行距就符合要求，因此把 \doublespacing 改为 \onehalfspacing（setspace 的 onehalf 对应 Word 的 1.5 倍行距）。修改后 main 为 30 页，未定义引用 0，Type 3 字体 0。内容未改。
- 2026-11-01（字体改为 Times）：PR 规定字体只能用 Times New Roman。`paper_pr/main.tex` 和 `supplement.tex` 改为：先加载 lmodern（只用来提供 Type 1 等宽字体），再加载 mathptmx（正文和数学公式用 Times），并设置 \sfdefault=ptm，使 cas 模板中原本用无衬线体的图注和标题也改用 Times。pdffonts 检查结果：正文字体为 NimbusRomNo9L（URW 的 Times，字形宽度与 Times 完全相同）；NimbusSans、TimesNewRomanPS、CambriaMath、KaiTi、ComicSansMS 都是插图 PDF 中嵌入的字体，不属于正文排版。修改后 main 28 页，supplement 5 页，未定义引用 0，Type 3 字体 0。内容未改。
- 2026-11-01（字号统一为 10pt）：PR 要求正文和表格的字号都是 10pt。在 `paper_pr/main.tex` 中做了以下改动：
  - 在 table、table*、figure、figure*、algorithm 和 sidewaystable 里，把 \small、\footnotesize、\scriptsize 都映射为 \normalsize。
  - 用 \fitbox 取代 adjustbox：只有表格超过版心宽度时才缩小，并在日志中记录。实测没有任何表格被缩小。
  - N1 表（tab:n1）在 10pt 下比版心宽 54.5pt。该表由脚本生成，不手工改动，也不缩小，因此改用 sidewaystable 横排；\afterpage{\clearpage} 用来防止后面的浮动体被它卡到文末。
  - 摘要、关键词和单位：\maketitle 期间把 \footnotesize 临时改为 \normalsize。
  - 参考文献：\bibfont 由 8pt 改为 \normalsize。
  - 作者简介：\casbiographyfont 由 8pt 改为 \normalsize。
  - PyMuPDF 统计（只计 TeX 字体）：10pt 共 90616 字符。小于 10pt 的只有页眉页脚（9pt）、数学上下标（7.4pt）和少量 8pt 的上标或脚注符号；11–17pt 的是各级标题。
  - main 31 页，supplement 5 页（补充材料未改字号），未定义引用 0，Type 3 字体 0。内容未改。
- 2026-11-01（脚注和图表标题改为 8pt）：PR 要求脚注和图表标题用 8pt。改动如下：
  - 浮动体内的 \small（cas 的标题构造宏使用它）映射为 8pt（\fontsize{8}{9.5}）；表体中的 \footnotesize 和 \scriptsize 仍映射为 10pt。
  - \@footnotetext 打补丁，脚注固定为 8pt（日志中有 FNPATCH ok）。
  - \footnotesize 到 10pt 的重映射移到 \input 摘要之前，使关键词也为 10pt。
  - 横排表 sidewaystable 改用 cas 的表格标题样式，标题为 8pt。
  - Algorithm 1 的标题（float 包的 ruled 样式）改为 8pt。
  - PyMuPDF 检查结果：Figure 1–9、Table 1–11 和 Algorithm 1 的标题全部是 8pt；首页脚注（通讯作者、邮箱）为 8pt；摘要、关键词、正文、表体、参考文献和简介为 10pt。
  - main 30 页，未定义引用 0，Type 3 字体 0。内容未改。
- 2026-11-01（PR 页边距；为满足页数上限移表并精简文字，用户已确认）：
  - 页边距与页数：PR 要求 A4 纸、页边距上下 4.3 cm、左右 4.8 cm（cas-sc 默认纸张为 192×262 mm）。在 main.tex 中用 \geometry 设置后，正文为 40 页，超过 20–35 页的上限；同时有 5 张表在 10pt 下超出版心。经用户选择（"Move tables and trim prose"）后做了下列改动。
  - 移入补充材料的表：Table 4（N1 数值表，正文中由 Fig. 5 森林图给出同样的数据）、block bootstrap、same/cross 对比、secondary question types、LHRS-Bench、RSICD、GeoChat、exploratory summary，共 8 张，均放入 supplement 新增一节 "Tables Moved from the Main Text"（Tables S10–S17），表注逐字照搬。正文中用 xr 宏包（\externaldocument[S-]{supplement}）引用为 Table S#；编译时先编译 supplement。
  - 精简的文字：5.7 节——删去 RSVQA-LR 的平均翻转率范围；F2 自检失败行的中位误差；精度对照中平均翻转率的差值；强度审计中 evaluation 问题上的 PGD-100 数值；DIOR-RSVG 中 clean 成功率、MiniGPT-v2 失败率和随机对照的数值；RSICD 中 clean CIDEr-D、Qwen2-VL 的各项下降值；LHRS 的 clean 准确率范围。四项小任务合并为一段，各保留一个代表性数字。5.8 节——删去 "F1 upper bound below δ in 22 pairs"；GeoChat 偏向诊断的细节改为指向补充材料（补充材料中 GeoChat 一节原本就有这些内容）；删去 "0.093–0.122 from the other encoders"。
  - 保留的数字均与原文一致，没有新增任何结果；所有判定和结论不变。
  - 结果：main 35 页（正好等于上限），supplement 9 页，未定义引用 0，Type 3 字体 0，没有表被缩放（无 FITBOX 记录）。PyMuPDF 实测：页面 21.0×29.7 cm，正文左右边距各 4.80 cm，上边距 4.3 cm，下边距 ≥4.22 cm（含字母下伸部分），页眉页脚位于页边距内；图注和表注为 8pt，正文为 10pt。
- 2026-11-01（改用 elsarticle，并全文精简文字，用户已确认）：
  - 文档类：PR 的投稿清单要求文档类头为 `\documentclass[times, review, 10pt]{elsarticle}`，因此 `paper_pr/main.tex` 由 cas-sc 改写为 elsarticle（cas-sc 版本备份为 `main.tex.bak_cas`，`sections/00_abstract.tex.bak_cas` 为对应的摘要备份）。
  - 前置部分：改用 frontmatter、\address、\corref、\ead 和 keyword 环境，并设 \journal{Pattern Recognition}。
  - 浮动体：位置参数 [pos=x] 改回标准的 [x]。
  - 作者简介：用自定义的 \authorbio 宏（左侧照片、右侧文字），放在无编号的 "Author Biographies" 一节。
  - 参考文献样式改为 elsarticle-num，\bibsep 设为 0。
  - 字体：txfonts 提供 Times；等宽字体改为 txtt，因为原来的 cmtt 在本机生成 Type 3 位图字体。
  - 字号：用 caption 宏包把图注和表注设为 8pt，algorithm 的标题同样为 8pt；表格内容为 10pt。
  - 行距：review 选项设定 1.5 倍行距，相当于 Word 的 1.5 倍；原来用的 \onehalfspacing 只有 1.25 倍，已去掉。
  - 精简文字的原因：换成 elsarticle review 后正文为 41 页，去掉参考文献条目间距后为 40 页。用户选择 "Condense prose throughout"。
  - 精简范围：Introduction、Related Work（全部引用保留，bbl 仍为 57 条）、Problem、Methodology、Experiments、Discussion、Conclusion 七部分，均重写得更简洁。正文词数由约 10,800 降至 8,263（含摘要，不含图表和参考文献）。
  - 删去的只是细节，例如：N2 中五个不支持 pair 的逐一数值；D1 中 BLIP-2 OPT 和 FlanT5 的 0.410 和 0.377，以及示例 0.061 对 0.179；MiniGPT-v2 修复中的 1.98×10^5 条回复；F3 符号方向的说明；方法部分若干实现细节的重复表述。所有判定、结论和摘要中的数字都没有改，没有新增任何结果。
  - 结果：main 35 页（等于上限），supplement 9 页，未定义引用 0，Type 3 字体 0，overfull 0，没有表格被缩放。
  - PyMuPDF 实测：A4 纸，左右边距 4.79/4.80 cm，上边距 4.36 cm；正文 10pt；图注、表注、算法标题和脚注为 8pt；首页单位地址按 elsarticle 的格式为 8pt。
- 2026-11-01（缩短标题，用户已确认）：PR 要求标题为 10–15 个词，原标题有 17 个词（连字符词计为 1 个）。按用户选择删去副标题，新标题为 "Predicting Image-Level Adversarial Transfer Between Vision-Language Models on Remote Sensing Imagery"，共 11 个词。已同步修改 paper_pr/main.tex 和 supplement.tex 中的标题；highlights 中不含标题，无需改动。重新编译后 main 仍为 35 页，supplement 9 页。
- 2026-11-01（标题页字号）：PR 要求标题 14pt，作者全名、单位和通讯作者联系信息 8pt。elsarticle 在 review/preprint 模式下用 \pprintMaketitle 排标题页，原设置为标题 \Large（14.4pt）、作者 \normalsize（10pt）。用 etoolbox 的 \patchcmd 修改 \pprintMaketitle（\MaketitleBox 同样修改），把标题设为 14bp（即文字处理软件中的 14pt），作者名设为 8pt；单位和通讯作者脚注原本就是 8pt。PyMuPDF 实测：标题 14.0、作者 8.0、单位 8.0、通讯作者及邮箱 8.0。main 仍为 35 页。
- 2026-11-01（参考文献数，用户已确认）：PR 规定参考文献为 35–55 条，原稿有 57 条。按用户选择删去 3 条较早的一般性背景文献：Kurakin2017Scale、Kurakin2017Physical 和 Wu2018VarianceReduced，三者只在 Related Work 2.1 中被引用，已删去对应的句子和短语。references.bib 中的条目保留，只是不再被引用；bbl 现为 54 条。main 仍为 35 页，未定义引用 0。
- 2026-11-01（数据可用性声明）：投稿清单要求数据可用性声明，在 paper_pr/main.tex 的 Acknowledgements 之后新增无编号小节 "Data Availability"。内容为：五个数据集都可从原提供方公开获取；所用模型都是公开权重；原始影像受各数据集许可约束，不由作者再分发；冻结协议、决策日志（含哈希）、逐图像结果文件和分析脚本可向通讯作者合理索取，并将在论文发表时公开。"发表时公开"这一承诺需要用户确认。cover_letter.docx 同时新增 SOTA 比较一段，列出 5 篇文献（VEAttack、Robust CLIP、Schaeffer et al.、GeoThreat、Levy et al.），经 Word 统计为 1 页、586 词。main 仍为 35 页。
- 2026-11-01（投稿问卷复核后的修改，依据用户回复）：
  - 资助：用户确认没有资助机构，因此删去原 Acknowledgements 小节（其中为 XXX 占位），改为 Elsevier 的标准无资助声明，放在 "Funding" 一节。
  - CRediT 作者贡献：用户要求按惯例撰写，写法如下，需各作者确认：
    - Lemin Li：Conceptualization, Methodology, Software, Investigation, Formal analysis, Data curation, Visualization, Writing – original draft；
    - Yafei Song：Conceptualization, Supervision, Project administration, Resources, Writing – review & editing；
    - Tianpeng Li：Validation, Writing – review & editing；
    - Manman Li：Validation, Writing – review & editing；
    - Fuyuan Xiao：Methodology, Formal analysis, Writing – review & editing。
  - 利益冲突：采用 Elsevier 标准的"无利益冲突"声明。用户已自行在系统中上传声明文件，稿件中的表述应与该文件一致。
  - 篇幅：加入上述声明后正文变为 36 页，因此再压缩文字，范围是 §4.1 预处理细节、§4.7 计算成本、§4.6 审计 (vi)、引言贡献列表、Related Work 2.4、§5.3 无效回复说明和 §5.9。删去的是重复或流程性细节，例如 Qwen2-VL 特征余弦 0.99999、各单项的计时、"any-change 在 20/24 pair 中相等"等；所有判定和结论不变。
  - 结果：main 35 页，supplement 9 页；引用与参考文献表 54/54 一一对应；摘要 240 词；正文含摘要 7,973 词，加上声明各节共 8,218 词；页边距、字号复测均合格。
- 2026-11-01：按用户要求，从 paper_pr/main.tex 删除 "Declaration of Generative AI and AI-Assisted Technologies in the Writing Process" 一节。已向用户说明：Elsevier 的政策要求在稿件中披露生成式 AI 的使用，删除后应确保投稿系统中的披露与问卷答案（Yes）一致。main 35 页，supplement 9 页。正文和声明合计 8,218 − 约 50 = 约 8,170 词。
