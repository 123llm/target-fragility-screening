# S16 正式实验交接（2026-10-14）

本文件供执行正式实验的人或另一个 AI 使用，**不需要阅读对话历史**。设计已冻结：
`configs/preregistration.yaml`（只读）与 `DECISIONS.md` 的 P、F1–F10 节（F10：S16 提速与 fp32 精度修正）。操作细节见 `RUN_README.md`。
**任何冻结的选择都不得改动**；如果某一步不能按规定运行，停下并报告，不要自行变通。

---

## 0. 纪律（必须遵守）

1. **顺序固定**：C1 → C2 → 人工冻结 → E。C 冻结前不得运行任何 E 集命令，脚本也会拒绝执行。
2. **C 冻结前不查看任何 E 结果**；C 冻结后也只允许运行 `scripts/e_phase.py` 和 `scripts/make_tables.py` 做分析。
3. 不改阈值、种子、ε 网格、δ、bootstrap 设置、图像集、问题划分、提示词或模型精度。
4. 不删除 `data_derived/cache/S9/`：攻击图重算时不逐位可复现（F7），必须随结果一起归档。
5. 失败时：同一条命令重跑即可续跑。如果同一处反复失败，停下并把日志交回。

## 1. 环境与资源（原机器上已核实）

| 项 | 要求 / 实测 |
|---|---|
| GPU | 1× 16 GB（RTX 4080）。每个作业独占 GPU；`vram_guard` 把 PyTorch 显存上限设为 0.95×，溢出时报 OOM，不会静默变慢 |
| 主机内存 | 15 GB。模型加载峰值 13.3–14.4 GB，**不能并行跑两个作业** |
| 磁盘 | 新增约 50 GB（EarthVQA 1024² 的扰动 PNG 每张约 1.9 MB，共约 2.3 万至 3.2 万张）。当前可用 802 GB |
| 时间 | 约 194–198 GPU 小时（C1 约 46 h，C2 约 9–10 h，E 约 140–143 h），单卡连续运行约 8.1–8.3 天（F10：S12 实测速率乘以 S16 实测提速比例的估算；提速前为 236–242 h；超限规则已内置且不变） |
| Python | `/home/llm123/paper/LVLM/venv/bin/python`（版本见 `RUN_README.md` §0） |
| 可选设置 | Windows 的 NVIDIA 控制面板 → 「CUDA – Sysmem Fallback Policy」设为「Prefer No Sysmem Fallback」 |

## 2. 开跑前检查（约 1 小时；全部须 PASS）

```bash
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python
$PY tests/test_s4_splits.py
$PY tests/test_data_and_parsers.py
$PY tests/test_stats_and_isolation.py
$PY tests/test_towers.py            # GPU；Qwen 保真度按修正判据（DECISIONS F5）
$PY tests/test_s8_estimators.py     # GPU；若 results/S8_diagnostics/estimators.partial.json 已存在则续跑
$PY scripts/check_data_immutable.py --verify --full
ls results/S9 results/S4C data_derived/cache/S9 2>&1 | head   # 应显示「不存在」：正式输出目录必须为空
```

## 3. 执行命令（按顺序）

```bash
cd /home/llm123/paper/LVLM/TPAMI_AF_Transferability
PY=/home/llm123/paper/LVLM/venv/bin/python

# 3.1 C1：EarthVQA 校准网格 + 预测量 + F2；输出 results/S4C/eps_star.json（约 46 GPU-h，约 1.9 天）
bash scripts/pipeline_c.sh c1
# 3.2 C2：RSVQA-LR 校准 + 只能写一次的 selections.json；最后一行打印其 sha256（约 9–10 GPU-h，约 0.4 天）
bash scripts/pipeline_c.sh c2
$PY scripts/validate_results.py --phase C          # 必须 PASS，见 §5 的行数

# 3.3 人工步骤：把 sha256 记入 DECISIONS.md（E 阶段脚本只认这个记录）
sha=$(sha256sum results/S4C/selections.json | cut -d' ' -f1)
printf '\n### F11 C 阶段冻结（%s）\n- `results/S4C/selections.json` sha256 = `%s`（由 `pipeline_c.sh c2` 生成；之后才允许运行 E 阶段）\n' "$(date +%F)" "$sha" >> DECISIONS.md
grep -n "$sha" DECISIONS.md

# 3.4 E：评测（约 140–143 GPU-h，约 5.8–5.9 天）。首行打印 eps*/LV/E2E_SET/GRAM_SET，这些值不得手动覆盖
#     （各阶段耗时由 S12 实测速率推算，不含约 100 次模型加载的 2–3 h）
bash scripts/pipeline_e.sh
$PY scripts/validate_results.py --phase E          # 必须 PASS
# 3.5 由机器结果自动生成表格
$PY scripts/make_tables.py
```

**运行监控**（可选）：`bash scripts/watch_job.sh logs/C/attack.log logs/C/gram.log ...`。它会报告每一步的开始、错误行、显存溢出迹象（显存接近满且功耗低）、超过 20 分钟无新日志，以及作业结束。

**断电或崩溃**：重跑同一条命令即可。已完成的行与 PNG 会被跳过；`c_phase.py` 只接受逐字节相同的重算。

## 4. 每一步写出的文件

| 阶段 | 文件 |
|---|---|
| 全部 | `logs/C/*.log`、`logs/E/*.log`（每条命令前有 `=== <时间> <命令>`，失败时有 `!!! FAILED`） |
| 攻击 | `results/S9/attack_log.jsonl`；`data_derived/cache/S9/<attack>/<source>/eps<e>/seed<s>/<dataset>/<image>.png` |
| 查询 | `results/S9/eval/<target>.jsonl`（含 `llava_fp16`、`blip2opt_nf4` 两个精度对照） |
| 预测量 | `results/S9/margin/<target>.jsonl`、`results/S9/features.jsonl`、`results/S9/gram/<tower>.jsonl`、`results/S9/rho.jsonl`；`data_derived/cache/S9/gram_topk/` |
| C 冻结 | `results/S4C/eps_star.json`、`results/S4C/selections.json`（只读） |
| 分析 | `results/S10/e_phase.json`、`paper/tables/{n1,d1,n2n3,cphase}.tex` |
| 校验 | `results/S16_validation_C.json`、`results/S16_validation_E.json` |

字段定义见 `RUN_README.md` §3。

## 5. 校验器与预期行数（`scripts/validate_results.py`）

校验内容：攻击行无重复，每张 PNG 实测 L∞ ≤ ε；查询行 schema 完整，pred 与 gt 长度一致，同一 (target, dataset, image, kind) 的各条件题号一致；**按管线定义逐项核对样本量**；冻结哈希已记录；`e_phase.json` 覆盖每个 P1 pair 且含 `global`；数据集未变。该校验器的计划集合已在 S12 smoke 数据上与真实管线输出逐行核对一致。

预期行数（planned = present 才算 PASS）：

| 组 | C 阶段（含 RSVQA-LR C） ε\*=4 / ε\*≠4 | C+E 合计 ε\*=4 / ε\*≠4 |
|---|---|---|
| attack | 10 522 / 10 994 | 22 946 / 32 110 |
| query | 65 340 / 68 172 | 172 870 / 227 854 |
| margin | 2 508 / 2 508 | 12 846 / 12 846 |
| features | 7 008 / 7 362 | 32 853 / 53 883 |
| gram | 804 / 804 | 5 973 / 4 566（ε\*≠4 时 F1 只跑 E[0:600]） |
| rho | 100 / 100 | 400 / 400 |

（C1 结束时 ε\* 尚未用于 RSVQA-LR，因此 C2 之前运行 `--phase C` 会显示 RSVQA-LR 行缺失，这是预期行为；正式校验在 C2 之后进行。）

## 6. 交回的内容（交付清单）

请把以下内容原样交回（直接给出项目目录，或打包后给出路径）：

- [ ] `results/S9/`（全部行文件）、`results/S4C/`、`results/S10/e_phase.json`
- [ ] `results/S16_validation_C.json` 与 `results/S16_validation_E.json`（都必须是 PASS）
- [ ] `paper/tables/*.tex`
- [ ] `logs/C/`、`logs/E/`
- [ ] `DECISIONS.md`（含 F11 冻结记录）
- [ ] `data_derived/cache/S9/`（攻击图归档；也可以只提供路径与磁盘位置）
- [ ] 偏离说明：任何失败、重跑、OOM、人工干预，都写明时间、命令与原因（没有就写「无」）

收到以上内容之前，**S17（Experiments）不会开始**，也不会用任何假设的数值填空。
