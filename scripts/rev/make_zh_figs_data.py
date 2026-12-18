"""Chinese versions of the data figures of the ESWA manuscript (n1_forest, d1_heatmap, decomposition, controls,
fig_intro_data).

Runs scripts/rev/make_eswa_figs.py (Times New Roman + STIX, 6 pt floor at printed size, method names of the
manuscript) with every matplotlib text passed through a translation table; Chinese text is set in SimSun with Times
New Roman for Latin glyphs. Writes the PDFs to paper_eswa/zh/figures. Data and drawing are those of the English
figures; only the words change.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.text  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "paper_eswa" / "zh" / "figures"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

EXACT = {
    # names after make_eswa_figs.RENAME (that patch runs before this one)
    "F1 source spectral (rival)": "F1 源模型谱统计量（对照）", "F3 TFS margin score": "F3 TFS 决策间隔分数",
    "F4 TFS noise-probe score": "F4 TFS 噪声探测分数", "(c) what the noise-probe score tracks": "(c) 噪声探测分数追踪的是什么",
    "F1 source spectral": "F1 源模型谱统计量（对照）", "F3 target margin": "F3 TFS 决策间隔分数",
    "F4 random sensitivity": "F4 TFS 噪声探测分数", "superior": "优越", "no increment": "无增益",
    "inconclusive": "不确定", r"gain $g$ with 95% CI": r"增益 $g$ 及 95% 置信区间",
    r"flagged by N3 ($\dagger$)": r"被 N3 标记（$\dagger$）", "source": "源模型", "mean flip rate": "平均翻转率",
    "source and target share an encoder": "源模型与目标模型共享编码器",
    "image (shared by sources)": "图像（各源共享）", r"source $\times$ image": r"源 $\times$ 图像",
    "attack seed": "攻击随机种子", "share of the variance of image-level flip rates": "图像级翻转率方差中的占比",
    "(a) cross-encoder sources, EarthVQA": "(a) 跨编码器源，EarthVQA", "same questions": "同一半问题",
    "other questions (95% CI)": "另一半问题（95% 置信区间）",
    "24 cross-encoder pairs (sorted)": "24 个跨编码器配对（排序）",
    r"$\rho_S$(noise flip rate, attack flip rate)": r"$\rho_S$(噪声翻转率, 攻击翻转率)",
    "(b) F4 computed on the same or on the other half of the questions": "(b) 在同一半或另一半问题上计算的 F4",
    "random sign": "随机符号", "matched surrogate": "匹配替代扰动", "model input side (pixels)": "模型输入边长（像素）",
    "RMS at model input (8-bit levels)": "模型输入处的 RMS（8 位灰度级）",
    r"(a) EarthVQA, $16/255$ at $1024^2$": r"(a) EarthVQA，$1024^2$ 下的 $16/255$",
    "flip rate, matched surrogate": "翻转率（匹配替代扰动）", "flip rate, attack": "翻转率（攻击）",
    "(b) cross-encoder pairs": "(b) 跨编码器配对", r"$\rho_S$(F4, surrogate flip rate)": r"$\rho_S$(F4, 替代扰动翻转率)",
    r"$\rho_S$(F4, attack $-$ surrogate)": r"$\rho_S$(F4, 攻击 $-$ 替代扰动)",
    "(c) what noise sensitivity predicts": "(c) 噪声探测分数追踪的是什么",
}
REGEX = [(re.compile(r"^\((a|b)\) mean flip rate at (.*)$"), r"(\1) \2 下的平均翻转率")]
CJK = re.compile(r"[　-〿一-鿿＀-￯]")
SEEN, UNTRANSLATED = set(), set()
_orig = matplotlib.text.Text.set_text


def set_text(self, s):
    if isinstance(s, str) and s:
        t = EXACT.get(s)
        if t is None:
            for rx, rep in REGEX:
                if rx.match(s):
                    t = rx.sub(rep, s)
                    break
        if t is not None:
            SEEN.add(s)
            s = t
        elif re.search(r"[a-z]{4,}", re.sub(r"\$[^$]*\$", "", s)):
            UNTRANSLATED.add(s)
    return _orig(self, s)


def _cjk_font(fn):
    def wrapped(self, *a, **k):
        txt = self.get_text() or ""
        if CJK.search(txt) and "SimSun" not in self.get_fontfamily():
            # mixed text and math: mathtext sets the non-math part in the first font only (no fallback)
            self.set_fontfamily(["SimSun"] if "$" in txt else ["Times New Roman", "SimSun"])
        return fn(self, *a, **k)
    return wrapped


matplotlib.text.Text.set_text = set_text
matplotlib.text.Text.draw = _cjk_font(matplotlib.text.Text.draw)
matplotlib.text.Text.get_window_extent = _cjk_font(matplotlib.text.Text.get_window_extent)
matplotlib.text.Text._get_layout = _cjk_font(matplotlib.text.Text._get_layout)

LABELS_ZH = {"fam": {"F1": "F1 源模型谱统计量（对照）", "F3": "F3 TFS 决策间隔（本文）", "F4": "F4 TFS 噪声探测（本文）"},
             "settings": {"EarthVQA": "EarthVQA\n（24 个配对，冻结）", "RSVQA-LR": "RSVQA-LR\n（12 个配对）",
                          "InternVL2.5": "InternVL2.5\n（6 个配对，留出）"},
             "ylabel": "优于最优平凡基线的\n配对比例（%）"}

if __name__ == "__main__":
    import make_eswa_figs as EF  # noqa: E402  (fonts, 6 pt floor, method names; patches applied on import)
    EF.main(OUT, LABELS_ZH)
    print("untranslated texts:", sorted(UNTRANSLATED))
