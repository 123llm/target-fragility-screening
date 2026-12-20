"""Numbers, tables and new figures of the Journal of Remote Sensing manuscript (paper_jrs/).

Reads the frozen evaluation (results/S10/e_phase.json, unchanged) and the post hoc revision analyses
(results/R1/r2.json, scripts/rev/analysis_r2.py) and writes
  paper_jrs/numbers_r2.tex          macros \\j... used by the text (the ESWA macros stay in paper_jrs/numbers.tex)
  paper_jrs/tables/jrs_main.tex     Table 2: frozen and post hoc comparisons against the best trivial baseline
  paper_jrs/tables/jrs_alt.tex      Table 3: other target-side scores
  paper_jrs/tables/jrs_heldout.tex  Table 4: held-out targets
  paper_jrs/figures/capture.pdf     review fraction vs share of flips captured
  paper_jrs/figures/rsfactors.pdf   scene type, question type and secondary tasks
Sections of r2.json that are still pending are written as "--" and reported on stdout.

Usage (WSL):  python scripts/rev/make_jrs.py [--lang en|zh]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PJ = ROOT / "paper_jrs"
R2 = ROOT / "results" / "R1" / "r2.json"
R3 = ROOT / "results" / "R1" / "r3.json"
EPH = ROOT / "results" / "S10" / "e_phase.json"

NAMES = {"llava": "LLaVA", "instructblip": "InstructBLIP", "blip2opt": "BLIP-2 OPT", "blip2t5": "BLIP-2 T5",
         "minigptv2": "MiniGPT-v2", "qwen2vl": "Qwen2-VL", "internvl25": "InternVL2.5", "qwen25vl": "Qwen2.5-VL",
         "earthdial": "EarthDial", "vhm": "VHM"}
SRC = {"enc:eva_vit_g_blip2opt": "enc EVA", "enc:clip_vit_l_llava": "enc CLIP", "enc:qwen2vl_vit": "enc QwenViT",
       "e2e:blip2opt": "e2e BLIP-2 OPT", "e2e:llava": "e2e LLaVA", "e2e:qwen2vl": "e2e Qwen2-VL"}
NEAR_CHANCE = ("instructblip", "blip2opt")
PENDING = []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def f3(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.3f}"


def f2(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:.2f}"


def counts(tests):
    return {v: sum(t["verdict"] == v for t in tests) for v in ("superior", "no_increment", "inconclusive")}


def sni(c):
    return "--" if c is None else f"{c['superior']} / {c['no_increment']} / {c['inconclusive']}"


# ------------------------------------------------------------------------------------------------------ macros
def build(r2, eph):
    M = {}
    P = eph["pairs"]
    keys = list(P)
    assert len(keys) == 24, len(keys)
    # frozen comparison (results/S10): counts and lower-bound counts
    frozen = {}
    for fam in ("F1", "F3", "F4"):
        tests = [P[k]["N1"][fam] for k in keys]
        frozen[fam] = counts(tests)
        frozen[fam]["L>0"] = sum(t["ci95"][0] > 0 for t in tests)
        frozen[fam]["median_abs_rho"] = float(np.median([abs(t["rho_f"]) for t in tests]))
        fn = {"F1": "FOne", "F3": "FThree", "F4": "FFour"}[fam]
        M[f"jFz{fn}Lpos"] = str(frozen[fam]["L>0"])
        M[f"jFz{fn}Rho"] = f3(frozen[fam]["median_abs_rho"])
    M["jFzRhoB"] = f3(float(np.median([abs(P[k]["N1"]["F3"]["rho_b"]) for k in keys])))

    fx = r2.get("fixed", {})
    nc = fx.get("frozen_without_near_chance", {})
    for fam in ("F1", "F3", "F4"):
        c = nc.get(fam)
        fn = {"F1": "FOne", "F3": "FThree", "F4": "FFour"}[fam]
        M[f"jNc{fn}S"], M[f"jNc{fn}N"], M[f"jNc{fn}I"] = (str(c[v]) for v in ("superior", "no_increment", "inconclusive")) if c else ("--",) * 3
    for v, nm in (("m_med", "Med"), ("m_min", "Min"), ("frac_lt1", "Frac")):
        c = fx.get(v)
        M[f"jFix{nm}S"] = str(c["superior"]) if c else "--"
        M[f"jFix{nm}Rho"] = f3(c["median_abs_rho"]) if c else "--"

    lf = r2.get("labelfree", {})
    for fam, nm in (("F3", "Three"), ("F4", "Four")):
        c = lf.get(fam)
        M[f"jLfS{nm}"] = str(c["superior"]) if c else "--"
        M[f"jLfN{nm}"] = str(c["no_increment"]) if c else "--"
        M[f"jLfRho{nm}"] = f3(c["median_abs_rho"]) if c else "--"
    M["jLfRhoB"] = f3(lf.get("median_abs_rho_bstar"))
    M["jLfRhoLabel"] = f2(lf.get("median_rho_with_label_outcome"))
    if lf.get("pairs"):
        ch = [v["mean_change"] for v in lf["pairs"].values()]
        M["jLfChangeLo"], M["jLfChangeHi"] = f3(min(ch)), f3(max(ch))

    inv = r2.get("invalid", {})
    M["jInvMax"] = f"{100 * inv['max_invalid']:.2f}" if inv else "--"

    e4 = r2.get("eps4", {})
    for fam, nm in (("F3", "Three"), ("F4", "Four"), ("F4_16", "FourSixteen")):
        c = e4.get(fam)
        M[f"jEpsS{nm}"] = str(c["superior"]) if c else "--"
        M[f"jEpsRho{nm}"] = f3(c["median_abs_rho"]) if c else "--"
    M["jEpsRhoB"] = f3(e4.get("median_abs_rho_bstar"))
    M["jEpsFlip"] = f3(e4.get("median_flip"))
    M["jEpsRand"] = f3(e4.get("median_rand4"))
    if e4.get("pairs"):
        fl = [v["mean_flip"] for v in e4["pairs"].values() if "mean_flip" in v]
        zs = [v["zero_share"] for v in e4["pairs"].values() if "zero_share" in v]
        M["jEpsFlipLo"], M["jEpsFlipHi"] = f3(min(fl)), f3(max(fl))
        M["jEpsZeroLo"], M["jEpsZeroHi"] = f2(min(zs)), f2(max(zs))

    al = r2.get("alt", {})
    alt_rows = {}
    if al.get("pairs"):
        for c in ("conf_mean", "entropy_mean", "qtype_prior", "randlf", "F3F4_rankavg"):
            tests = [b["N1"][c] for b in al["pairs"].values() if c in b["N1"]]
            if not tests:
                PENDING.append(f"alt:{c}")
                continue
            alt_rows[c] = {"rho": float(np.median([abs(t["rho_f"]) for t in tests])), "L>0": sum(t["ci95"][0] > 0 for t in tests),
                           "S": sum(t["verdict"] == "superior" for t in tests), "n": len(tests)}
        M["jAltRhoConf"] = f3(alt_rows.get("conf_mean", {}).get("rho"))
        M["jAltRhoEnt"] = f3(alt_rows.get("entropy_mean", {}).get("rho"))
        M["jAltRhoPrior"] = f3(alt_rows.get("qtype_prior", {}).get("rho"))
        M["jAltRhoRank"] = f3(alt_rows.get("F3F4_rankavg", {}).get("rho"))
        M["jAltRhoLf"] = f3(alt_rows.get("randlf", {}).get("rho"))
        for c, nm in (("conf_mean", "Conf"), ("entropy_mean", "Ent"), ("qtype_prior", "Prior"), ("F3F4_rankavg", "Rank"),
                      ("randlf", "Lf")):
            M[f"jAltL{nm}"] = str(alt_rows[c]["L>0"]) if c in alt_rows else "--"
        M["jAltRhoThreeConf"] = f2(al.get("median_rho_F3_conf"))
        rl = [b["rho_randlf_rand"] for b in al["pairs"].values() if b.get("rho_randlf_rand") is not None]
        ml = [(b["mean_randlf"], b["mean_rand"]) for b in al["pairs"].values() if b.get("mean_randlf") is not None]
        if ml:
            M["jLfRandRatio"] = f2(float(np.median([a / max(b, 1e-9) for a, b in ml])))
            M["jLfRandRhoMed"] = f2(float(np.median(rl)))
        else:
            M["jLfRandRatio"] = M["jLfRandRhoMed"] = "--"
    else:
        PENDING.append("alt")

    ops = r2.get("ops", {}).get("summary")
    if ops:
        im, qu = ops["image"], ops["question"]
        for nm, key in (("Three", "F3"), ("Four", "F4"), ("B", "b_star"), ("Comb", "F3+F4")):
            M[f"jCapTen{nm}"] = f3(im[key]["cap@10"])
            M[f"jCapTwenty{nm}"] = f3(im[key]["cap@20"])
            M[f"jCapFifty{nm}"] = f3(im[key]["cap@50"])
        M["jCapQTenMargin"] = f3(qu["margin"]["cap@10"])
        M["jCapQTwentyMargin"] = f3(qu["margin"]["cap@20"])
        M["jCapQTwentyComb"] = f3(qu["rand_then_margin"]["cap@20"])
        M["jCapQFiftyComb"] = f3(qu["rand_then_margin"]["cap@50"])
        M["jCapQTwentyCombPct"] = f"{100 * qu['rand_then_margin']['cap@20']:.0f}\\%"
        M["jCapQTwentyMarginPct"] = f"{100 * qu['margin']['cap@20']:.0f}\\%"
        au = [v["question"]["auroc_margin"] for v in r2["ops"]["pairs"].values()]
        br = [v["question"]["base_rate"] for v in r2["ops"]["pairs"].values()]
        M["jQAucMed"] = f2(float(np.median(au)))
        M["jQBaseLo"], M["jQBaseHi"] = f3(min(br)), f3(max(br))

    rs = r2.get("rs", {})
    if rs.get("summary"):
        s = rs["summary"]
        M["jUrbanPos"] = str(s["um_r_positive"])
        M["jUrbanSig"] = str(s["um_r_sig"])
        M["jUrbanDiff"] = f"{s['um_r']:+.3f}"
        for k, nm in (("F3_Rural", "ThreeRural"), ("F3_Urban", "ThreeUrban"), ("F4_Rural", "FourRural"),
                      ("F4_Urban", "FourUrban")):
            M[f"jRho{nm}"] = f3(s[k])
        M["jLcEntropy"] = f2(s["lc_entropy"])
        M["jLcClasses"] = f2(s["n_classes"])
        M["jLcBuilding"] = f2(s["n_building"])
        M["jLcRoad"] = f2(s["n_road"])
        M["jRural"], M["jUrban"] = str(rs["scene_counts"]["Rural"]), str(rs["scene_counts"]["Urban"])
        q = rs["qtype"]
        M["jAucBasic"], M["jAucReason"] = f2(q["Basic Judging"]["median_auroc"]), f2(q["Reasoning-based Judging"]["median_auroc"])
        M["jFlipBasic"], M["jFlipReason"] = f3(q["Basic Judging"]["median_flip"]), f3(q["Reasoning-based Judging"]["median_flip"])
        sc = rs["secondary"]
        M["jSecRhoThree"], M["jSecRhoFour"], M["jSecRhoYn"] = (f2(sc[k]) for k in ("median_rho_F3", "median_rho_F4", "median_rho_yesno"))
        M["jSecPairs"] = str(sc["n_pairs"])
        fl = [v["mean_flip_secondary"] for v in sc["pairs"].values()]
        M["jSecFlipLo"], M["jSecFlipHi"] = f3(min(fl)), f3(max(fl))

    nt = r2.get("newt", {})
    held = {}
    for t in ("internvl25", "qwen25vl", "earthdial", "vhm"):
        b = nt.get(t)
        nm = {"internvl25": "Iv", "qwen25vl": "Qf", "earthdial": "Ed", "vhm": "Vh"}[t]
        if not b or b.get("pending"):
            PENDING.append(f"newt:{t}")
            held[t] = None
            for k in ("Acc", "Valid", "Yes", "Excl", "Major", "FlipLo", "FlipHi", "Rand"):
                M[f"j{nm}{k}"] = "--"
            for fn in ("Three", "Four", "Lf"):
                for k in ("S", "N", "Rho"):
                    M[f"j{nm}{k}{fn}"] = "--"
            continue
        held[t] = b
        h = b["health"]["E"]
        M[f"j{nm}Acc"], M[f"j{nm}Valid"], M[f"j{nm}Yes"], M[f"j{nm}Excl"] = (f3(h[k]) for k in ("clean_acc", "valid_rate", "yes_share", "exclusion_rate"))
        M[f"j{nm}Major"] = f3(b["health"]["majority"])
        fl = [p["mean_flip"] for p in b["pairs"].values() if "mean_flip" in p]
        M[f"j{nm}FlipLo"], M[f"j{nm}FlipHi"] = (f3(min(fl)), f3(max(fl))) if fl else ("--", "--")
        rd = [p["rand"] for p in b["pairs"].values() if "rand" in p]
        M[f"j{nm}Rand"] = f3(float(np.median(rd))) if rd else "--"
        for fam, fn in (("F3", "Three"), ("F4", "Four"), ("F4LF", "Lf")):
            c = b.get(fam)
            M[f"j{nm}S{fn}"] = str(c["superior"]) if c else "--"
            M[f"j{nm}N{fn}"] = str(c["no_increment"]) if c else "--"
            M[f"j{nm}Rho{fn}"] = f3(c["median_abs_rho"]) if c else "--"
    done = [b for b in held.values() if b]
    if len(done) == 4:
        for fam, fn in (("F3", "Three"), ("F4", "Four"), ("F4LF", "Lf")):
            M[f"jHeldS{fn}"] = str(sum(b[fam]["superior"] for b in done))
        M["jHeldPairs"] = str(sum(len([p for p in b["pairs"].values() if "N1" in p]) for b in done))
    else:
        for k in ("jHeldSThree", "jHeldSFour", "jHeldSLf", "jHeldPairs"):
            M[k] = "--"
    return M, frozen, alt_rows, held


# ------------------------------------------------------------------------------------------------------ tables
def table_main(r2, eph, frozen, held):
    P = eph["pairs"]
    nc = r2.get("fixed", {}).get("frozen_without_near_chance", {})
    lf = r2.get("labelfree", {})
    e4 = r2.get("eps4", {})
    fx = r2.get("fixed", {})
    rs = eph["secondary_rsvqa_lr"]
    r3 = json.loads(R3.read_text()) if R3.exists() else {}
    r3p, r3t, r3s = r3.get("polarity", {}).get("frozen", {}), r3.get("ties", {}), r3.get("sameenc", {})
    rl = {fam: sum(v["N1"][fam]["ci95"][0] > 0 for k, v in rs.items() if k.startswith("enc:") and fam in v["N1"])
          for fam in ("F1", "F3", "F4")}
    rows = [
        ("EarthVQA, $16/255$, frozen comparison", "$24$", sni(frozen["F1"]), sni(frozen["F3"]), sni(frozen["F4"])),
        ("\\quad without the two near-chance targets", "$16$", sni(nc.get("F1")), sni(nc.get("F3")), sni(nc.get("F4"))),
        ("\\quad one margin statistic for all pairs: median", "$24$", "", sni(fx.get("m_med")), ""),
        ("\\quad one margin statistic for all pairs: minimum", "$24$", "", sni(fx.get("m_min")), ""),
        ("\\quad label-free outcome and scores$^{a}$", "$24$", "", sni(lf.get("F3")), sni(lf.get("F4"))),
        ("\\quad answer-polarity baseline added$^{b}$", "$24$", "", sni(r3p.get("F3")), sni(r3p.get("F4"))),
        ("EarthVQA, $4/255$, settings re-selected$^{c}$", "$24$", "", sni(e4.get("F3")), sni(e4.get("F4"))),
        ("\\quad images with at least one flip$^{d}$", "$24$", "", sni(r3t.get("pos_F3")), sni(r3t.get("pos_F4"))),
        ("RSVQA-LR, $16/255$, separated tiles ($L>0$)$^{e}$", "$12$", f"${rl['F1']}$", f"${rl['F3']}$", f"${rl['F4']}$"),
    ]
    rows.append(("Same-encoder pairs, $16/255$", f"${r3s.get('n_pairs', 0)}$", "", sni(r3s.get("F3")), sni(r3s.get("F4"))))
    iv = eph  # InternVL2.5 frozen-style verdicts live in numbers.tex (results/R1/stages.json)
    rows.append(("Held-out InternVL2.5, $16/255$", "$6$", "\\nIvSupOne{} / \\nIvNoIncOne{} / $0$",
                 "\\nIvSupThree{} / \\nIvNoIncThree{} / $0$", "\\nIvSupFour{} / \\nIvNoIncFour{} / $4$"))
    for t in ("qwen25vl", "earthdial", "vhm"):
        b = held.get(t)
        rows.append((f"Held-out {NAMES[t]}, $16/255$", "$6$", "", sni(b.get("F3")) if b else "--", sni(b.get("F4")) if b else "--"))
    out = ["%% generated by scripts/rev/make_jrs.py from results/S10/e_phase.json sha256=%s; results/R1/r2.json sha256=%s"
           % (sha(EPH), sha(R2)),
           "\\toprule", "Setting & Pairs & SSP (rival) & TFS MS & TFS NP \\\\", "\\midrule"]
    for r in rows:
        out.append(" & ".join(r) + " \\\\")
    out.append("\\bottomrule")
    (PJ / "tables" / "jrs_main.tex").write_text("\n".join(out) + "\n")


def table_alt(alt_rows, frozen):
    lab = {"conf_mean": ("Mean confidence of the correct answer$^{a}$", "clean query", "yes"),
           "entropy_mean": ("Mean predictive entropy$^{a}$", "clean query", "yes"),
           "qtype_prior": ("Question-type prior$^{b}$", "none", "yes"),
           "randlf": ("NP-R, resolution-matched noise$^{c}$", "black-box", "yes"),
           "F3F4_rankavg": ("MS and NP, rank average", "clean query", "yes")}
    out = ["%% generated by scripts/rev/make_jrs.py from results/R1/r2.json sha256=%s; results/S10/e_phase.json sha256=%s"
           % (sha(R2), sha(EPH)),
           "\\toprule", "Score & Target access & median $|\\rho_S|$ & Pairs with $L>0$ \\\\", "\\midrule",
           f"TFS margin score MS & clean query & {f3(frozen['F3']['median_abs_rho'])} & {frozen['F3']['L>0']} \\\\",
           f"TFS noise-probe score NP ($K=1$) & black-box & {f3(frozen['F4']['median_abs_rho'])} & {frozen['F4']['L>0']} \\\\",
           "\\midrule"]
    groups = (("Confidence scores and priors", ("conf_mean", "entropy_mean", "qtype_prior")),
              ("TFS variants (ablation)", ("randlf", "F3F4_rankavg")))
    for gname, keys in groups:
        out.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{gname}}}}} \\\\")
        for c in keys:
            nm, acc, _ = lab[c]
            r = alt_rows.get(c)
            out.append(f"{nm} & {acc} & {f3(r['rho']) if r else '--'} & {r['L>0'] if r else '--'} \\\\")
    out.append("\\bottomrule")
    (PJ / "tables" / "jrs_alt.tex").write_text("\n".join(out) + "\n")


def table_heldout(held):
    out = ["%% generated by scripts/rev/make_jrs.py from results/R1/r2.json sha256=%s" % sha(R2),
           "\\toprule",
           "Target & Encoder & Accuracy & Majority & Valid & Flip rate & Random & MS S/N/I & NP S/N/I & NP-R S/N/I \\\\",
           "\\midrule"]
    enc = {"internvl25": "InternViT-300M", "qwen25vl": "Qwen2.5 ViT", "earthdial": "InternViT-300M", "vhm": "CLIP ViT-L/14"}
    for t in ("internvl25", "qwen25vl", "earthdial", "vhm"):
        b = held.get(t)
        if not b:
            out.append(f"{NAMES[t]} & {enc[t]} & -- & -- & -- & -- & -- & -- & -- & -- \\\\")
            continue
        h = b["health"]["E"]
        fl = [p["mean_flip"] for p in b["pairs"].values() if "mean_flip" in p]
        rd = [p["rand"] for p in b["pairs"].values() if "rand" in p]
        out.append(f"{NAMES[t]} & {enc[t]} & {f3(h['clean_acc'])} & {f3(b['health']['majority'])} & {f3(h['valid_rate'])} & "
                   f"{f3(min(fl))}--{f3(max(fl))} & {f3(float(np.median(rd)))} & {sni(b.get('F3'))} & {sni(b.get('F4'))} & {sni(b.get('F4LF'))} \\\\")
    out.append("\\bottomrule")
    (PJ / "tables" / "jrs_heldout.tex").write_text("\n".join(out) + "\n")


# ------------------------------------------------------------------------------------------------------ figures
LATIN = ["Times New Roman", "Nimbus Roman", "DejaVu Serif"]
TXT = {"en": {"frac": "Share of images reviewed", "cap": "Share of transferred flips captured",
              "fracq": "Share of question–image pairs reviewed", "random": "random order",
              "F3": "TFS margin score MS", "F4": "TFS noise-probe score NP", "F3+F4": "MS and NP (rank average)",
              "b_star": "best trivial baseline", "margin": "clean margin", "rand_then_margin": "noise flip, then margin",
              "a": "(a) images", "b": "(b) question–image pairs",
              "rural": "Rural", "urban": "Urban", "flip": "Mean flip rate", "rho": "$|\\rho_S|$ per pair",
              "qt": "AUROC of the clean margin", "basic": "Basic", "reason": "Reasoning",
              "sec": "$\\rho_S$ with secondary-task flips", "yn": "yes/no\nflips", "c": "(c) question type",
              "d": "(d) other question kinds", "ra": "(a) rural vs urban scenes", "rb": "(b) TFS by scene"},
       "zh": {"frac": "复核图像比例", "cap": "捕获的迁移翻转比例", "fracq": "复核问题—图像对比例", "random": "随机顺序",
              "F3": "TFS 裕度分数 MS", "F4": "TFS 噪声探针分数 NP", "F3+F4": "MS 与 NP（秩平均）",
              "b_star": "最佳平凡基线", "margin": "干净裕度", "rand_then_margin": "噪声翻转优先，再按裕度",
              "a": "(a) 图像", "b": "(b) 问题—图像对", "rural": "农村", "urban": "城市", "flip": "平均翻转率",
              "rho": "各对的 $|\\rho_S|$", "qt": "干净裕度的 AUROC", "basic": "基础\n判断", "reason": "推理\n判断",
              "sec": "与次要任务翻转的 $\\rho_S$", "yn": "是/否\n翻转", "c": "(c) 问题类型",
              "d": "(d) 其他问题类型", "ra": "(a) 农村与城市场景", "rb": "(b) 分场景的 TFS"}}
# colour-blind-safe (Okabe-Ito); no red--green pairing
COL = {"F3": "#0072B2", "F4": "#E69F00", "F3+F4": "#000000", "b_star": "#999999", "random": "#999999",
       "margin": "#0072B2", "rand_then_margin": "#E69F00", "rural": "#56B4E9", "urban": "#D55E00"}


def _plt(lang):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fam = ["Noto Serif CJK SC", "Source Han Serif SC", "SimSun"] + LATIN if lang == "zh" else LATIN
    plt.rcParams.update({"font.family": "serif", "font.serif": fam, "mathtext.fontset": "stix", "font.size": 8,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "legend.frameon": False, "pdf.fonttype": 42,
                         "axes.unicode_minus": lang != "zh"})   # SimSun has no U+2212
    return plt


def fig_capture(r2, out, lang):
    ops = r2.get("ops", {}).get("summary")
    if not ops or "cap@5" not in ops["image"]["F3"]:
        PENDING.append("figure capture (ops grid)")
        return
    plt, T = _plt(lang), TXT[lang]
    ks = sorted(int(k.split("@")[1]) for k in ops["image"]["F3"])
    x = np.array([0] + ks) / 100
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for ax, lvl, names, xl, ttl in ((axs[0], "image", ("F3+F4", "F4", "F3", "b_star"), T["frac"], T["a"]),
                                    (axs[1], "question", ("rand_then_margin", "margin"), T["fracq"], T["b"])):
        ax.plot([0, 1], [0, 1], ls=":", color=COL["random"], lw=0.8, label=T["random"])
        for nm in names:
            y = [0] + [ops[lvl][nm][f"cap@{k}"] for k in ks]
            ls = "--" if nm == "b_star" else "-"
            ax.plot(x, y, ls=ls, color=COL[nm], lw=1.1, label=T[nm])
            if lvl == "image" and nm in ops.get("image_iqr", {}):
                lo = [0] + [ops["image_iqr"][nm][f"cap@{k}"][0] for k in ks]
                hi = [0] + [ops["image_iqr"][nm][f"cap@{k}"][1] for k in ks]
                if nm in ("F3+F4", "b_star"):
                    ax.fill_between(x, lo, hi, color=COL[nm], alpha=0.12, lw=0)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xlabel(xl), ax.set_title(ttl, loc="left", fontsize=8)
        ax.axvline(0.2, color="#cccccc", lw=0.5, zorder=0)
        ax.legend(loc="lower right", fontsize=7)
    axs[0].set_ylabel(T["cap"])
    fig.tight_layout()
    fig.savefig(out / "capture.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "capture.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_rs(r2, out, lang):
    rs = r2.get("rs", {})
    if not rs.get("pairs"):
        PENDING.append("figure rsfactors")
        return
    plt, T = _plt(lang), TXT[lang]
    fig, axs = plt.subplots(1, 4, figsize=(6.3, 2.1), gridspec_kw={"width_ratios": [1.15, 1, 0.75, 1]})
    P = rs["pairs"]
    keys = [k for k in P if "Rural" in P[k]]
    ru = np.array([P[k]["Rural"]["mean_flip"] for k in keys])
    ur = np.array([P[k]["Urban"]["mean_flip"] for k in keys])
    sig = np.array([P[k]["urban_minus_rural"]["ci95"][0] > 0 for k in keys])
    ax = axs[0]
    lim = [0, max(ru.max(), ur.max()) * 1.08]
    ax.plot(lim, lim, ls=":", color="#999999", lw=0.8)
    ax.scatter(ru[sig], ur[sig], s=12, color=COL["urban"], marker="o", lw=0)
    ax.scatter(ru[~sig], ur[~sig], s=12, facecolor="none", edgecolor=COL["rural"], marker="s", lw=0.7)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel(f"{T['flip']} ({T['rural']})"), ax.set_ylabel(f"{T['flip']} ({T['urban']})")
    ax.set_title(T["ra"], loc="left", fontsize=8)
    ax = axs[1]
    vals = {(f, s): [abs(P[k][s][f"rho_{f}"]) for k in keys] for f in ("F3", "F4") for s in ("Rural", "Urban")}
    pos = {"F3": 0, "F4": 1}
    for f in ("F3", "F4"):
        for j, s in enumerate(("Rural", "Urban")):
            v = vals[(f, s)]
            xx = pos[f] + (j - 0.5) * 0.36
            ax.boxplot(v, positions=[xx], widths=0.3, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=COL["rural" if s == "Rural" else "urban"], alpha=0.5, lw=0.6),
                       medianprops=dict(color="k", lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    ax.set_xticks([0, 1]), ax.set_xticklabels(["MS", "NP"])
    ax.set_ylabel(T["rho"]), ax.set_title(T["rb"], loc="left", fontsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=COL["rural"], alpha=0.5, label=T["rural"]),
                       Patch(facecolor=COL["urban"], alpha=0.5, label=T["urban"])], fontsize=7, loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8)
    ax.set_ylim(0.05, 0.66)
    ax = axs[2]
    q = rs.get("qtype_pairs") or {}
    qt = rs["qtype"]
    meds = [qt["Basic Judging"]["median_auroc"], qt["Reasoning-based Judging"]["median_auroc"]]
    ax.bar([0, 1], meds, width=0.55, color=["#56B4E9", "#0072B2"])
    for i, m in enumerate(meds):
        ax.text(i, m + 0.01, f"{m:.2f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0.5, ls=":", color="#999999", lw=0.8)
    ax.set_ylim(0.4, 0.9), ax.set_xticks([0, 1]), ax.set_xticklabels([T["basic"], T["reason"]])
    ax.set_ylabel(T["qt"]), ax.set_title(T["c"], loc="left", fontsize=8)
    ax = axs[3]
    sc = rs["secondary"]["pairs"]
    sk = list(sc)
    data = [[sc[k]["rho_F3_mmed"] for k in sk], [sc[k]["rho_F4"] for k in sk], [sc[k]["rho_yesno_flip"] for k in sk]]
    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=9, color=["#0072B2", "#E69F00", "#000000"][i], lw=0)
        ax.plot([i - 0.22, i + 0.22], [np.median(d)] * 2, color="k", lw=1)
    ax.axhline(0, ls=":", color="#999999", lw=0.8)
    ax.set_xticks([0, 1, 2]), ax.set_xticklabels(["MS", "NP", T["yn"]])
    ax.set_ylabel(T["sec"]), ax.set_title(T["d"], loc="left", fontsize=8)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(out / "rsfactors.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "rsfactors.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=("en", "zh"))
    a = ap.parse_args()
    r2, eph = json.loads(R2.read_text()), json.loads(EPH.read_text())
    out_fig = PJ / "figures" if a.lang == "en" else PJ / "zh" / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    (PJ / "tables").mkdir(exist_ok=True)
    M, frozen, alt_rows, held = build(r2, eph)
    if a.lang == "en":
        lines = ["%% generated by scripts/rev/make_jrs.py from results/R1/r2.json sha256=%s; results/S10/e_phase.json sha256=%s"
                 % (sha(R2), sha(EPH))]
        lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
        (PJ / "numbers_r2.tex").write_text("\n".join(lines) + "\n")
        table_main(r2, eph, frozen, held)
        table_alt(alt_rows, frozen)
        table_heldout(held)
    fig_capture(r2, out_fig, a.lang)
    fig_rs(r2, out_fig, a.lang)
    print(f"{len(M)} macros; pending: {sorted(set(PENDING)) or 'none'}")


if __name__ == "__main__":
    main()
