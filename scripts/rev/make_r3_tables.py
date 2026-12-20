"""Supplementary tables of the R3 revision analyses (results/R1/r3.json) -> paper_jrs/tables/r3_*.tex.
  python scripts/rev/make_r3_tables.py [--lang zh]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R3 = ROOT / "results" / "R1" / "r3.json"
NAMES = {"llava": "LLaVA-1.5", "instructblip": "InstructBLIP", "blip2opt": "BLIP-2 OPT", "blip2t5": "BLIP-2 T5",
         "minigptv2": "MiniGPT-v2", "qwen2vl": "Qwen2-VL", "internvl25": "InternVL2.5", "qwen25vl": "Qwen2.5-VL",
         "earthdial": "EarthDial", "vhm": "VHM"}
SRC = {"eva_vit_g_blip2opt": "EVA", "clip_vit_l_llava": "CLIP", "qwen2vl_vit": "QwenViT", "blip2opt": "BLIP-2 OPT",
       "llava": "LLaVA-1.5", "qwen2vl": "Qwen2-VL"}
VER = {"superior": "S", "no_increment": "N", "inconclusive": "I"}
ZH = {"Score": "排序依据", "cap": "前 $20\\%$ 捕获率", "auc": "AUROC", "better": "优于最佳平凡排序的对数",
      "margin": "干净裕度（MS）", "rtm": "先噪声翻转、再按裕度", "yes": "正确答案为 Yes",
      "qtype": "问题类型先验", "qta": "问题类型 $\\times$ 答案先验", "qtam": "问题类型 $\\times$ 答案先验、再按裕度",
      "Pair": "攻击对", "flip": "平均翻转率", "b": "最佳基线"}


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def f2(x):
    return "--" if x is None else f"{x:.2f}"


def pair_name(k):
    att, rest = k.split(":", 1)
    s, t = rest.split("->")
    return f"{'enc' if att == 'enc' else 'e2e'}: {SRC.get(s, s)} $\\to$ {NAMES.get(t, t)}"


def qlevel_table(d, zh):
    s = d["summary"]
    L = (lambda k, e: ZH[k] if zh else e)
    rows = [("margin", L("margin", "clean margin (MS)")), ("rand_then_margin", L("rtm", "noise flip first, then margin")),
            ("answer_yes", L("yes", "correct answer is Yes")), ("qtype_prior", L("qtype", "question-type prior")),
            ("qtype_answer_prior", L("qta", "question type $\\times$ answer prior")),
            ("qtype_answer_then_margin", L("qtam", "type $\\times$ answer prior, then margin"))]
    out = ["\\toprule", f"{L('Score', 'Ranking')} & {L('cap', 'Capture at $20\\%$')} & {L('auc', 'AUROC')} & "
           + ("优于最佳平凡排序（捕获率） & 优于最佳平凡排序（AUROC）" if zh else
              "Above best trivial (capture) & Above best trivial (AUROC)") + " \\\\", "\\midrule"]
    for k, nm in rows:
        nc = {"margin": s.get("n_pairs_margin_above_best_trivial"),
              "rand_then_margin": s.get("n_pairs_rtm_above_best_trivial")}.get(k)
        na = s.get(f"n_pairs_auroc_{k}_above_best_trivial")
        out.append(f"{nm} & {f3(s[k + ':cap20'])} & {f2(s[k + ':auroc'])} & {'--' if nc is None else nc} & "
                   f"{'--' if na is None else na} \\\\")
    out.append("\\bottomrule")
    return out


def pairs_table(blocks, zh, first=("mean_flip", "平均翻转率", "Mean flip rate")):
    out = ["\\toprule", (f"攻击对 & {first[1]} & 最佳基线 $|\\rho_S|$ & MS $|\\rho_S|$ & MS & NP $|\\rho_S|$ & NP \\\\" if zh else
                        f"Pair & {first[2]} & Best baseline $|\\rho_S|$ & MS $|\\rho_S|$ & MS & NP $|\\rho_S|$ & NP \\\\"),
           "\\midrule"]
    for k, v in blocks.items():
        if "N1" not in v:
            continue
        a, b = v["N1"]["F3"], v["N1"]["F4"]
        out.append(f"{pair_name(k)} & {f3(v.get(first[0]))} &{f3(abs(a['rho_b']))} & {f3(abs(a['rho_f']))} & "
                   f"{VER[a['verdict']]} & {f3(abs(b['rho_f']))} & {VER[b['verdict']]} \\\\")
    out.append("\\bottomrule")
    return out


def ties_table(t, zh):
    out = ["\\toprule", ("攻击对 & 无翻转图像比例 & AUROC（MS） & AUROC（NP） & AUROC（基线） & MS & NP \\\\" if zh else
                        "Pair & Share without flip & AUROC MS & AUROC NP & AUROC baseline & MS & NP \\\\"), "\\midrule"]
    for k, v in t["pairs"].items():
        pos = v.get("pos", {}).get("N1", {})
        out.append(f"{pair_name(k)} & {f2(v['zero_share'])} & {f2(v['auroc_any_F3'])} & {f2(v['auroc_any_F4'])} & "
                   f"{f2(v['auroc_any_b_star'])} & {VER[pos['F3']['verdict']] if 'F3' in pos else '--'} & "
                   f"{VER[pos['F4']['verdict']] if 'F4' in pos else '--'} \\\\")
    out.append("\\bottomrule")
    return out


def gsd_table(g, zh):
    s = g["summary"]
    cols = [("flip", "平均翻转率" if zh else "Mean flip rate"), ("rand", "噪声翻转率" if zh else "Noise flip rate"),
            ("F3", "MS"), ("F4", "NP"), ("pix_std", "像素标准差" if zh else "Pixel std."),
            ("laplacian_energy", "拉普拉斯能量" if zh else "Laplacian energy"), ("clean_acc", "干净准确率" if zh else "Clean accuracy")]
    out = ["\\toprule", ("GSD & 对数 & " if zh else "GSD & Pairs & ") + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for f, gsd in ((1, "0.3\\,m"), (2, "0.6\\,m"), (4, "1.2\\,m")):
        if f"d{f}:flip:n" not in s:
            continue
        out.append(f"{gsd} & {s[f'd{f}:flip:n']} & " + " & ".join(f3(s.get(f"d{f}:{c}:median")) for c, _ in cols) + " \\\\")
    out.append("\\bottomrule")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=("en", "zh"))
    a = ap.parse_args()
    zh = a.lang == "zh"
    d = json.loads(R3.read_text())
    out_dir = ROOT / "paper_jrs" / ("zh/tables" if zh else "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    head = ["% generated by scripts/rev/make_r3_tables.py from results/R1/r3.json; do not edit"]
    jobs = {"r3_qlevel": ("qlevel", qlevel_table), "r3_sameenc": ("sameenc", lambda x, z: pairs_table(x["pairs"], z)),
            "r3_polarity": ("polarity", lambda x, z: pairs_table(
                {k: {"N1": v["N1"], "ys": abs(v["rho_yes_share"])} for k, v in x["frozen"]["pairs"].items()}, z,
                ("ys", "Yes 比例 $|\\rho_S|$", "Yes share $|\\rho_S|$"))),
            "r3_ties": ("ties", ties_table), "r3_gsd": ("gsd", gsd_table),
            "r3_rsqa": ("rsqa", lambda x, z: pairs_table({k: v for t in ("earthdial", "vhm") if t in x for k, v in x[t]["pairs"].items()}, z))}
    for name, (sec, fn) in jobs.items():
        if sec in d:
            try:
                (out_dir / f"{name}.tex").write_text("\n".join(head + fn(d[sec], zh)) + "\n")
                print("wrote", name)
            except (KeyError, TypeError) as e:
                print("skip", name, repr(e))


if __name__ == "__main__":
    main()
