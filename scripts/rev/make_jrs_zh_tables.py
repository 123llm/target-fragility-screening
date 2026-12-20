"""Chinese copies of the generated JRS tables (paper_jrs/tables/jrs_*.tex -> paper_jrs/zh/tables/).
Only labels are translated (exact string replacement); the numbers stay identical. Rerun after make_jrs.py.
"""
from pathlib import Path

PJ = Path(__file__).resolve().parents[2] / "paper_jrs"
REPL = [
    ("Setting & Pairs & SSP (rival) & TFS MS & TFS NP", "设置 & 配对数 & SSP（对比方法） & TFS MS & TFS NP"),
    ("EarthVQA, $16/255$, frozen comparison", "EarthVQA，$16/255$，冻结比较"),
    ("\\quad without the two near-chance targets", "\\quad 去掉两个接近随机水平的目标模型"),
    ("\\quad one margin statistic for all pairs: median", "\\quad 所有配对用同一裕度统计量：中位数"),
    ("\\quad one margin statistic for all pairs: minimum", "\\quad 所有配对用同一裕度统计量：最小值"),
    ("\\quad label-free outcome and scores", "\\quad 无标签的结果与分数"),
    ("\\quad answer-polarity baseline added", "\\quad 加入答案极性基线"),
    ("EarthVQA, $4/255$, settings re-selected", "EarthVQA，$4/255$，重新选择设置"),
    ("\\quad images with at least one flip", "\\quad 至少有一次翻转的图像"),
    ("RSVQA-LR, $16/255$, separated tiles ($L>0$)", "RSVQA-LR，$16/255$，地理隔离瓦片（$L>0$）"),
    ("Same-encoder pairs, $16/255$", "同编码器配对，$16/255$"),
    ("Held-out InternVL2.5, $16/255$", "留出目标 InternVL2.5，$16/255$"),
    ("Held-out Qwen2.5-VL, $16/255$", "留出目标 Qwen2.5-VL，$16/255$"),
    ("Held-out EarthDial, $16/255$", "留出目标 EarthDial，$16/255$"),
    ("Held-out VHM, $16/255$", "留出目标 VHM，$16/255$"),
    ("Score & Target access & median $|\\rho_S|$ & Pairs with $L>0$", "分数 & 目标模型访问方式 & $|\\rho_S|$ 中位数 & $L>0$ 的配对数"),
    ("TFS margin score MS", "TFS 裕度分数 MS"),
    ("TFS noise-probe score NP ($K=1$)", "TFS 噪声探针分数 NP（$K=1$）"),
    ("Mean confidence of the correct answer", "正确答案的平均置信度"),
    ("Mean predictive entropy", "平均预测熵"),
    ("Question-type prior", "问题类型先验"),
    ("NP-R, resolution-matched noise", "NP-R，分辨率匹配噪声"),
    ("MS and NP, rank average", "MS 与 NP 的秩平均"),
    ("Confidence scores and priors", "置信度分数与先验"),
    ("TFS variants (ablation)", "TFS 变体（消融）"),
    ("& clean query &", "& 干净查询 &"), ("& black-box &", "& 黑盒 &"), ("& none &", "& 无 &"),
    ("Target & Encoder & Accuracy & Majority & Valid & Flip rate & Random & MS S/N/I & NP S/N/I & NP-R S/N/I",
     "目标 & 编码器 & 准确率 & 多数类 & 有效 & 翻转率 & 随机 & MS 优/无/不定 & NP 优/无/不定 & NP-R 优/无/不定"),
]


def main():
    out = PJ / "zh" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("jrs_main", "jrs_alt", "jrs_heldout"):
        s = (PJ / "tables" / f"{name}.tex").read_text()
        for a, b in REPL:
            s = s.replace(a, b)
        left = [w for w in ("Setting", "Target &", "Score &", "Held-out", "frozen", "F1", "F3", "F4") if w in s]
        if left:
            print("untranslated in", name, left)
        (out / f"{name}.tex").write_text(s)
    print("ok")


if __name__ == "__main__":
    main()
