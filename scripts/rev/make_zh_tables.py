"""Chinese copies of the generated tables used in the main text of the Chinese ESWA version.

Copies paper_eswa/tables/<name>.tex to paper_eswa/zh/tables/<name>.tex and translates header cells and row labels cell
by cell (exact matches only), so numbers stay identical to the English tables. Rerun after make_eswa.py.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "paper_eswa"
TABLES = ["decomposition", "effrms", "f1collin", "internvl", "pairs_main", "targets"]
CELL = {
    r"Mean $\rho_S$ between image-level flip rates": r"图像级翻转率之间的平均 $\rho_S$",
    "Variance share": "方差占比", "Target": "目标模型", "other family": "异族", "same family": "同族",
    "seed retest": "随机种子重测", "random": "随机", "image": "图像", r"source $\times$ image": r"源 $\times$ 图像",
    "seed": "随机种子", r"$\rho_S$ with the gradient-norm baseline": r"与梯度范数基线的 $\rho_S$",
    "Source encoder": "源编码器", r"whitened $\sigma_{\max}$": r"白化 $\sigma_{\max}$", r"eff.\ rank": "有效秩",
    "s / image": "秒/图像", "Mean flip rate": "平均翻转率", "Pair": "配对", "attack": "攻击",
    "surrogate": "替代扰动", "same q.": "同问题", "other q.": "异问题",
    "EarthVQA evaluation split ($1069$ images)": "EarthVQA 评估集（$1069$ 幅图像）",
    "accuracy": "准确率", "independence": "独立作答", "yes rate": "“是”比例", "valid": "有效",
    "excluded": "排除", "Source": "源", r"\shortstack{surrogate /\\excess}": r"\shortstack{替代扰动 /\\超出量}", "flip rate": "翻转率", "surrogate / excess": "替代扰动 / 超出量",
    "Perturbation": "扰动", "native": "原始分辨率",
    r"\quad matched surrogate": r"\quad 匹配替代扰动", "random sign (analytic)": "随机符号（解析值）",
    "random sign": "随机符号",
}
MC = re.compile(r"^(\\multicolumn\{\d+\}\{[^}]*\}\{)(.*)(\})$")


def cell(c, used):
    s = c.strip()
    m = MC.match(s)
    if m:
        inner = m.group(2)
        em = re.match(r"^\\emph\{(.*)\}$", inner)
        return c if em else (m.group(1) + cell(inner, used).strip() + m.group(3))
    if s in CELL:
        used.add(s)
        return c.replace(s, CELL[s])
    m = re.match(r"^(A-enc|A-e2e), (.+) source$", s)
    if m:
        return c.replace(s, f"{m.group(1)}，{m.group(2)} 源")
    return c


def convert(name, sub=""):
    src = (ROOT / "tables" / sub / f"{name}.tex").read_text(encoding="utf-8").splitlines()
    out, header, used = [], True, set()
    for line in src:
        if line.startswith("\\midrule"):
            header = False
        body = line.rstrip()
        if "&" in body and not body.startswith("%") and (header or name == "effrms"):
            end = " \\\\" if body.endswith("\\\\") else ""
            core = body[: -2].rstrip() if end else body
            cells = core.split("&")
            if header:
                cells = [cell(c, used) for c in cells]
            else:
                cells[0] = cell(cells[0], used)
            body = "&".join(cells) + end
        out.append(body)
    dst = ROOT / "zh" / "tables" / sub / f"{name}.tex"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return used


if __name__ == "__main__":
    used = set()
    for t in TABLES:
        used |= convert(t)
        used |= convert(t, "body")   # rows only, read by \tablebody in the main text
    print("unused:", sorted(set(CELL) - used - {"random sign (analytic)", "random sign", r"\quad matched surrogate"}))
