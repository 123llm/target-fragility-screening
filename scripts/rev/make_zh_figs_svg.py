"""Chinese versions of the hand-drawn SVG figures of the ESWA manuscript (fig1, fig2, fig3_tfs).

Reads paper_eswa/figures/<name>.svg, replaces the text of every <text>/<tspan> whose stripped content matches a key of
the table below, puts a Chinese font in front of the font list, and writes paper_eswa/zh/figures/<name>.svg. Text that
is not in the table (math, numbers, model names) is kept. Convert to PDF with scripts/rev/svg2pdf.ps1.
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "paper_eswa"
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

FIG1 = {
    "Attacker": "攻击者", "Perturb": "扰动", "Source LVLM": "源 LVLM", "(open, white-box)": "（开源，白盒）",
    "per image": "逐图像", "Perturbed images": "对抗图像", "Transfer": "迁移", "Target LVLM": "目标 LVLM",
    "(hidden)": "（不可见）",
    "#1  “Yes” → “No”   answer flips": "#1  “是” → “否”   答案翻转",
    "#2  “Yes” → “Yes”   unchanged": "#2  “是” → “是”   答案不变",
    "#3  “No” → “Yes”   answer flips": "#3  “否” → “是”   答案翻转",
    "(a) A perturbation crafted on an open source LVLM changes the answers of a hidden target for some images and not "
    "for others.": "(a) 在开源的源 LVLM 上生成的扰动，会改变不可见目标对部分图像的回答，而对另一些图像则不会。",
    "Pitfall": "应避免的", "to avoid": "做法", "Same images": "同一批图像", "select": "选择", "evaluate": "评估",
    "predictor vs. flip rate": "预测量与翻转率", "images reused": "图像复用", "no trivial baseline": "无平凡基线",
    "reliability unchecked": "未检验可靠性",
    "(b) Choosing and evaluating a predictor on the same images,": "(b) 在同一批图像上选择并评估预测量，",
    "with no baseline or reliability check, flatters any predictor.": "且不做基线与可靠性检验，会使任何预测量显得更好。",
    "Calibration": "校准", "select ε*, b*, f*": "选择 ε*、b*、f*", "freeze,": "冻结，",
    "record hash": "记录哈希", "Evaluation": "评估", "spatially separated": "空间上分离", "candidate vs.": "候选量对比",
    "best baseline": "最佳基线", "superior": "优越", "no increment": "无增益", "inconclusive": "不确定",
    "outcome reproducible?  seed retest · split-half": "结果可复现？  种子重测 · 分半",
    "(c) Frozen protocol of this study: select on calibration images, freeze,": "(c) 本文的冻结协议：在校准图像上选择并冻结，",
    "test held-out images against the best trivial baseline; any verdict may result.":
        "在留出图像上与最佳平凡基线比较；任何判定结果都可能出现。",
}

FIG1.update({
    "(attacker's choice)": "（攻击者自选）", "Source Jacobian": "源模型雅可比", "spectral summaries": "谱统计量",
    "answer risk": "回答风险", "needs attacker's model": "需要攻击者的模型", "source-side only": "只看源端",
    "target ignored": "忽略目标模型",
    "(b) Source-side predictors score the source model, so a defender": "(b) 源端预测量只对源模型打分，防御方因此",
    "would have to know or guess the attacker's model.": "必须知道或猜测攻击者的模型。",
    "Deployed LVLM": "部署 LVLM", "(target)": "（目标）", "clean margin": "干净决策间隔", "one clean query": "一次干净查询",
    "sign-noise probe": "符号噪声探测", "K draws at ε*": "ε* 下抽样 K 次", "#1  high risk": "#1  高风险",
    "#2  low risk": "#2  低风险", "#3  high risk": "#3  高风险", "frozen": "冻结", "settings": "设置",
    "no attacker model": "无需攻击者模型", "before any attack": "攻击发生之前", "per question": "逐问题",
    "(c) TFS probes only the deployed model and ranks question–image pairs": "(c) TFS 只探测部署模型，按脆弱性对问题-图像对排序，",
    "by fragility, with settings frozen on calibration images.": "其设置在校准图像上冻结。",
})

FIG3 = {
    "Target-Fragility Screening (TFS)": "目标脆弱性筛查（TFS）",
    "Calibration, once per deployed target": "校准（每个部署目标一次）", "Reference attacks": "参考攻击",
    "open sources,": "开源源模型，", "Query target": "查询目标", "flip rates": "翻转率", "Select": "选择",
    "*, variant, sign": "*、变体、符号", "Freeze": "冻结", "SHA-256 hash": "SHA-256 哈希",
    "frozen settings Θ": "冻结设置 Θ", "Screening, no attacker model": "筛查（无需攻击者模型）",
    "Clean query ×1": "干净查询 ×1", "margins": "决策间隔", "F3 margin score": "F3 决策间隔分数",
    "frozen variant": "冻结的变体", "Sign noise ×": "符号噪声 ×", "budget": "预算", "*, black-box": "*，黑盒",
    "F4 noise score": "F4 噪声探测分数", "mean over": "平均，共", "Rank": "排序", "signed scores": "带符号的分数",
    "image ranking": "图像排序", "question ranking": "问题排序",
    "no score reads the source model or an attacked image": "任何分数都不读取源模型或对抗图像",
}

FIG2 = {
    "Step 1: Calibrate and Freeze TFS": "第 1 步：校准并冻结 TFS", "Step 2: Screen and Test": "第 2 步：筛查与检验",
    "Calibration split: perturb, query and measure": "校准集：扰动、查询与测量", "validation split": "验证集",
    "Split": "划分", "seeded": "按种子", "pilot 300 (excluded)": "预实验 300（排除）",
    "calibration C: 300": "校准集 C：300", "evaluation E: 1069": "评估集 E：1069",
    "RSVQA-LR: 5 km buffer": "RSVQA-LR：5 km 缓冲区", "Attack on a source": "在源模型上攻击",
    "pooled tokens": "池化词元", "ViT blocks": "ViT 块", "patch embed.": "图块嵌入", "Query six targets": "查询六个目标",
    "Q: Is there a road?": "问：有道路吗？", "clean: Yes": "干净：是", "attacked:": "攻击后：", "No": "否",
    "Image-level flip rate on clean-correct evaluation questions": "干净图像上回答正确的评估问题的图像级翻转率",
    "C flip grid: pairs ×": "C 翻转网格：配对 ×",
    "Selections on calibration images only, then freeze": "仅在校准图像上做选择，然后冻结",
    "Scores and baselines": "分数与基线", "six baselines": "六个基线", "images": "图像",
    "clean image and random control only;": "仅用干净图像和随机对照；",
    "never an attacked image or an outcome": "从不使用受攻击图像或结果", "Select per pair": "逐配对选择",
    ")| on C": ")|（在 C 上）", "| per family": "|（逐族）", ")| per family": ")|（逐族）", "at mean flip ≥ 0.10 (else the floor)": "的平均翻转率 ≥ 0.10（否则取兜底值）",
    "(flip)": "(翻转)", ") flips}| / |": ") 翻转}| / |", "*: smallest": "*：最小的",
    "with ≥ 75% of pairs": "，使 ≥ 75% 的配对",
    "read-only datasets hashed before and after every phase; smoke and synthetic runs":
        "数据集只读，每个阶段前后计算哈希；冒烟测试与合成运行",
    "* and 4/255 (seed 0; seed 1 retest)": "* 与 4/255（种子 0，种子 1 重测）",
    "→ no increment;": "→ 无增益；", "> 0, Holm": "> 0 且 Holm", "< 0.05 → superior": "< 0.05 → 优越",
    "Freeze": "冻结", "write-once file:": "一次写入文件：", ", health": "、健康检查", "SHA-256 → decision log": "SHA-256 → 决策日志",
    "Safeguards:": "保障措施：",
    "map evaluation sets to calibration images; target health and the budget rule use flip rates only":
        "评估集映射到校准图像；目标健康检查与预算规则只使用翻转率",
    "Hash gate and screening run": "哈希门控与筛查运行", "frozen file": "冻结文件", "hash": "哈希", "recorded?": "已记录？",
    "no": "否", "yes": "是", "refuse to run": "拒绝运行", "run E phase": "运行 E 阶段",
    "no evaluation image is attacked": "门控开启之前", "before the gate opens": "不攻击任何评估图像",
    "same pipeline, frozen choices": "相同流程，冻结的选择", "E images: EarthVQA 1069, RSVQA-LR 654": "E 图像：EarthVQA 1069，RSVQA-LR 654",
    "attacks at": "攻击", "target queries with greedy decoding": "目标查询采用贪心解码",
    "TFS scores with the frozen variants": "TFS 分数采用冻结的变体",
    "N1: TFS and rival vs. the best trivial baseline": "N1：TFS 与对照方法相对最优平凡基线",
    "bootstrap replicates": "自助法重抽样", "95% interval": "95% 区间", "illustrative intervals": "示意区间",
    "no increment": "无增益", "superior": "优越", "inconclusive": "不确定", "N2: feature drift": "N2：特征漂移",
    "(target drift,": "(目标漂移,", "inside (−0.2, 0.2)?": "落在 (−0.2, 0.2) 内？", "N3: reliability": "N3：可靠性",
    "seed 0 vs 1": "种子 0 对 1", "seed retest": "种子重测", "split-half": "分半", "flag if the upper": "若上界",
    "bound < 0.30": "则标记", "D1: transfer matrix": "D1：迁移矩阵", "all source–": "全部源–",
    "target pairs,": "目标配对，", "descriptive": "描述性", "frozen weights": "冻结权重", "EVA target": "EVA 目标",
    "CLIP target": "CLIP 目标", "QwenViT target": "QwenViT 目标", "calibration data": "校准数据",
    "evaluation data": "评估数据", "gradient": "梯度", "frozen choices": "冻结的选择",
    # side-by-side layout (2026-12-17): re-broken lines
    "split": "划分", "clean image and random": "仅用干净图像和随机", "control only; never an": "对照；从不使用受攻击",
    "attacked image or outcome": "图像或结果", "datasets are read-only": "数据集只读，",
    "and hashed before and after every": "每个阶段前后都计算哈希；", "phase; smoke and synthetic runs map": "冒烟测试与合成运行把评估",
    "evaluation sets to calibration": "集映射到校准图像；目标健", "images; target health and the budget": "康检查与预算规则只使用",
    "rule use flip rates only": "翻转率", "no evaluation image": "门控开启之前", "is attacked before": "不攻击任何",
    "the gate opens": "评估图像", "* and 4/255, seed 1 retest": "* 与 4/255，种子 1 重测", "flag if upper": "上界 < 0.30",
    "A-enc targets": "A-enc 目标",
}

FONT = {"fig1_introduction": ("'Microsoft YaHei',", ""), "fig2_framework": ("", "'SimSun',"), "fig3_tfs": ("", "")}


def convert(name, table):
    tree = ET.parse(ROOT / "figures" / f"{name}.svg")
    used, n = set(), 0
    for el in tree.iter():
        if el.tag in (f"{{{NS}}}text", f"{{{NS}}}tspan"):
            for attr in ("text", "tail"):
                v = getattr(el, attr)
                if v and v.strip() in table:
                    key = v.strip()
                    lead, trail = v[: len(v) - len(v.lstrip())], v[len(v.rstrip()):]
                    setattr(el, attr, lead + table[key] + trail)
                    used.add(key)
                    n += 1
        if el.tag == f"{{{NS}}}style" and el.text:
            first, fallback = FONT[name]
            el.text = re.sub(r"text\{font-family:([^;]*);",
                             lambda m: "text{font-family:" + first + m.group(1).replace(",serif", "," + fallback + "serif")
                             .replace(",cursive", "," + fallback + "cursive") + ";", el.text, count=1)
        ff = el.get("font-family")
        if ff and "SimSun" not in ff:
            el.set("font-family", ff.replace(", serif", ", SimSun, serif"))
    out = ROOT / "zh" / "figures" / f"{name}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out, encoding="utf-8", xml_declaration=True)
    missing = sorted(set(table) - used)
    print(f"{name}: {n} replacements; unused keys: {missing}")


if __name__ == "__main__":
    convert("fig1_introduction", FIG1)
    convert("fig2_framework", FIG2)
    convert("fig3_tfs", FIG3)
