"""Chinese versions of the hand-drawn SVG figures of the JRS manuscript (fig1_introduction, fig2_framework, fig3_tfs).

Uses the translation tables and converter of make_zh_figs_svg.py on paper_jrs/figures/*.svg, adds the strings of the
simplified overview (Step 2: screen and route) and of the renamed scores (MS, NP), and writes paper_jrs/zh/figures/.
Convert to PDF with scripts/rev/svg2pdf.ps1.
  python scripts/rev/make_jrs_zh_figs_svg.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_zh_figs_svg as Z  # noqa: E402

Z.ROOT = HERE.parents[1] / "paper_jrs"

Z.FIG2.update({
    "Step 2: Screen and Route": "第 2 步：筛查与分流",
    "deployed targets (EVA ×4 · CLIP · QwenViT)": "部署目标（EVA ×4 · CLIP · QwenViT）",
    "Target-side scores": "目标侧分数", "reference baselines": "参照基线",
    "clean image and sign noise": "只用干净图像和符号", "only; never an attacked": "噪声；从不使用受攻击",
    "image or attack outcome": "图像或攻击结果",
    "| over margin statistics": "|（在裕度统计量中）",
    "MS: statistic of": "MS：", "NP: flip rate under": "NP：在扰动", "on clean-correct questions": "下干净正确问题",
    ", signs": "、符号",
    "Hash gate, then query the target": "哈希门控后查询目标", "refuse to screen": "拒绝筛查",
    "open screening": "开始筛查", "new image": "新图像", ", questions": "，问题",
    "Clean query ×1": "干净查询 ×1", "first-token scores → margins": "首词元得分 → 裕度",
    "with frozen statistic": "采用冻结的统计量", "Sign noise ×": "符号噪声 ×",
    ")/255, answers only": ")/255，只读回答", "black-box, no gradients": "黑盒，无需梯度", "= mean flip rate": "= 平均翻转率",
    "Rank with the frozen signs and route": "按冻结符号排序并分流", "image ranking": "图像排序",
    "question–image ranking": "问题–图像排序", "risk score per image": "逐图像风险分数",
    "noise flips first, then small margin": "先噪声翻转，再按小裕度",
    "review budget: top": "复核预算：排序前", "of the ranking": "项",
    "above budget → analyst": "预算内 → 分析员复核", "below budget → answer": "其余 → 直接作答",
    "no source model and no attacked image are needed": "无需源模型，也无需受攻击图像",
    "road next to water? · #7": "水体旁有道路？· #7", "buildings? · #3": "有建筑？· #3",
    "agriculture? · #7": "有农田？· #7", "water? · #12": "有水体？· #12", "road? · #3": "有道路？· #3",
    "barren land? · #12": "有裸地？· #12",
})
Z.FIG3.update({"MS margin score": "MS 裕度分数", "NP noise score": "NP 噪声探针分数"})
for k in ("F3 margin score", "F4 noise score"):
    Z.FIG3.pop(k, None)

if __name__ == "__main__":
    Z.convert("fig1_introduction", Z.FIG1)
    Z.convert("fig2_framework", Z.FIG2)
    Z.convert("fig3_tfs", Z.FIG3)
