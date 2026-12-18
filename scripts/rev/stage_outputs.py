"""Macros and tables of the ESWA manuscript for the post hoc stages B-E (results/R1/stages.json).
Called by make_eswa.py as stage_outputs.run(mac, write, ST, PENDING). A section that is pending in stages.json leaves its
macros pending (rendered as [PENDING ...]) and its table with "--".
"""
import numpy as np

import pipeline as P  # noqa: E402
from stats.core import holm  # noqa: E402

SHORT = {"eva_vit_g_blip2opt": "EVA", "clip_vit_l_llava": "CLIP", "qwen2vl_vit": "QwenViT", "llava": "LLaVA",
         "instructblip": "InstructBLIP", "blip2opt": "BLIP-2 OPT", "blip2t5": "BLIP-2 T5", "minigptv2": "MiniGPT-v2",
         "qwen2vl": "Qwen2-VL", "internvl25": "InternVL2.5"}
TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava", "qwen2vl_vit")
ENS_NAME = {"clip_vit_l_llava+qwen2vl_vit": "CLIP+QwenViT", "eva_vit_g_blip2opt+qwen2vl_vit": "EVA+QwenViT",
            "eva_vit_g_blip2opt+clip_vit_l_llava": "EVA+CLIP"}
ALL_T = P.TARGETS + ("internvl25",)


def f3(v):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"


def s2(v):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:+.2f}"


def ok(d):
    return isinstance(d, dict) and not d.get("pending") and not d.get("untested")


def stage_b(mac, write, B, PENDING):
    ret = B.get("retest", {}) if B else {}
    des = B.get("design", {}) if B else {}
    cross = {k: v for k, v in ret.items() if ok(v) and not v["same_family"]}
    if not cross:
        PENDING.append("stage B retest")
    r = [v["rho"]["rho"] for v in cross.values()] if cross else []
    lo = [v["rho"]["ci95"][0] for v in cross.values()] if cross else []
    mac("eRetestLo", min(r) if r else None, "{:.2f}")
    mac("eRetestHi", max(r) if r else None, "{:.2f}")
    mac("nERetestAbove", sum(x > 0.30 for x in lo) if cross else None, "{}")
    mac("nERetest", len(cross) if cross else None, "{}")
    # design (optimised) vs evaluation (held-out) questions
    self_ = [v for k, v in des.items() if ok(v) and v["self"]]
    crs = [v for k, v in des.items() if ok(v) and k.startswith("e2e") and not v["same_family"]]
    rnd = [v for k, v in des.items() if ok(v) and k.startswith("rand")]
    if not (self_ and crs):
        PENDING.append("stage B design")
    mac("designSelfLo", min(v["design"] for v in self_) if self_ else None, "{:.3f}")
    mac("designSelfHi", max(v["design"] for v in self_) if self_ else None, "{:.3f}")
    mac("evalSelfLo", min(v["evaluation"] for v in self_) if self_ else None, "{:.3f}")
    mac("evalSelfHi", max(v["evaluation"] for v in self_) if self_ else None, "{:.3f}")
    ratio = [v["design"] / v["evaluation"] for v in crs if v["evaluation"] > 0]
    mac("designCrossRatioMedian", float(np.median(ratio)) if ratio else None, "{:.2f}")
    mac("designCrossRatioLo", min(ratio) if ratio else None, "{:.2f}")
    mac("designCrossRatioHi", max(ratio) if ratio else None, "{:.2f}")
    rr = [v["design"] / v["evaluation"] for v in rnd if v["evaluation"] > 0]
    mac("designRandRatioMedian", float(np.median(rr)) if rr else None, "{:.2f}")
    lines = []
    for t in ALL_T:
        cells = []
        for sl in P.E2E_SOURCES:
            v = des.get(f"{P.cond_name('e2e', 16, sl, 0)}->{t}")
            rt = ret.get(f"e2e:{sl}->{t}")
            mark = "$^\\ast$" if ok(v) and v["self"] else ("$^\\dagger$" if ok(v) and v["same_family"] else "")
            cells.append(f"{f3(v['design']) if ok(v) else '--'} / {f3(v['evaluation']) if ok(v) else '--'}{mark}")
            cells.append(f"{rt['rho']['rho']:.2f}" if ok(rt) else "--")
        v = des.get(f"rand:16->{t}")
        cells.append(f"{f3(v['design'])} / {f3(v['evaluation'])}" if ok(v) else "-- / --")
        lines.append(f"{SHORT[t]} & " + " & ".join(cells) + " \\\\")
    hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{e2e {SHORT[s]}}}" for s in P.E2E_SOURCES)
    write("e2e_design.tex", "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n& " + hdr + " & random \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}\n"
          "Target & design / eval. & retest $\\rho_S$ & design / eval. & retest $\\rho_S$ & design / eval. & "
          "retest $\\rho_S$ & design / eval. \\\\\n\\midrule\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n", "stages")


def stage_c(mac, write, Cst, PENDING):
    if not Cst or all(not ok(v) for t in ALL_T for v in Cst.get(t, {}).values()):
        PENDING.append("stage C")
    gains, rho_pgd, rho_mi, ens_mean, ens_rho, mi_mean, pgd_mean, corr = [], [], [], [], [], [], [], []
    lines = []
    for t in ALL_T:
        tb = Cst.get(t, {}) if Cst else {}
        cells = []
        for tw in TOWERS:
            a, b = tb.get(f"enc:{tw}"), tb.get(f"encmi:{tw}")
            if ok(a) and ok(b):
                cells.append(f"{a['mean']:.3f}$\\to${b['mean']:.3f}" + ("" if b["cross"] else "$^\\ast$"))
                if b["cross"]:
                    gains.append(b["gain_over_pgd"]); rho_pgd.append(a["rho_F4"]); rho_mi.append(b["rho_F4"])
                    mi_mean.append(b["mean"]); pgd_mean.append(a["mean"]); corr.append(b["rho_with_pgd"])
            else:
                cells.append("--")
        held = [(k, v) for k, v in tb.items() if ok(v) and v.get("held_out_ensemble")]
        if held:
            k, v = held[0]
            ens_mean.append(v["mean"]); ens_rho.append(v["rho_F4"])
            cells.append(f"{ENS_NAME[k.split(':', 1)[1]]} {v['mean']:.3f}")
            cells.append(f"{v['rho_F4']:+.2f}")
        else:
            cells += ["--", "--"]
        mi_cross = [tb[f"encmi:{tw}"]["rho_F4"] for tw in TOWERS if ok(tb.get(f"encmi:{tw}")) and tb[f"encmi:{tw}"]["cross"]]
        pg_cross = [tb[f"enc:{tw}"]["rho_F4"] for tw in TOWERS
                    if ok(tb.get(f"encmi:{tw}")) and tb[f"encmi:{tw}"]["cross"] and ok(tb.get(f"enc:{tw}"))]
        cells.append(f"{np.mean(pg_cross):+.2f} / {np.mean(mi_cross):+.2f}" if mi_cross else "--")
        rnd = next((v["rand"] for v in tb.values() if ok(v)), None)
        lines.append(f"{SHORT[t]} & {f3(rnd)} & " + " & ".join(cells) + " \\\\")
    write("enhanced.tex", "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\n"
          "& & \\multicolumn{3}{c}{Mean flip rate, PGD$\\to$MI-DI, source encoder} & "
          "\\multicolumn{2}{c}{Held-out MI-DI ensemble} & $\\rho_S$(F4, $y$) \\\\\n"
          "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\n"
          "Target & random & EVA & CLIP & QwenViT & mean flip rate & $\\rho_S$(F4, $y$) & PGD / MI-DI \\\\\n"
          "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", "stages")
    mac("miGainLo", min(gains) if gains else None, "{:+.3f}")
    mac("miGainHi", max(gains) if gains else None, "{:+.3f}")
    mac("miGainMedian", float(np.median(gains)) if gains else None, "{:+.3f}")
    mac("miFlipHi", max(mi_mean) if mi_mean else None, "{:.3f}")
    mac("miRhoPgdMedian", float(np.median(rho_pgd)) if rho_pgd else None, "{:.2f}")
    mac("miRhoMiMedian", float(np.median(rho_mi)) if rho_mi else None, "{:.2f}")
    mac("miCorrWithPgdMedian", float(np.median(corr)) if corr else None, "{:.2f}")
    mac("ensFlipLo", min(ens_mean) if ens_mean else None, "{:.3f}")
    mac("ensFlipHi", max(ens_mean) if ens_mean else None, "{:.3f}")
    mac("ensRhoLo", min(ens_rho) if ens_rho else None, "{:.2f}")
    mac("ensRhoHi", max(ens_rho) if ens_rho else None, "{:.2f}")
    mac("nMiCross", len(gains) if gains else None, "{}")
    mac("nMiPos", sum(g > 0 for g in gains) if gains else None, "{}")


def stage_d(mac, write, D, PENDING):
    if not D or any(not ok(D.get(t, {}).get("rand")) for t in ("qwen2vl_r224", "qwen2vl_r672")):
        PENDING.append("stage D")
    lines = []
    for t, side in (("qwen2vl_r224", 224), ("qwen2vl", 448), ("qwen2vl_r672", 672)):
        tb = D.get(t, {}) if D else {}
        cells = [f3(tb.get("clean_acc"))]
        for k in ("rand",) + tuple(f"enc:{tw}" for tw in TOWERS) + tuple(f"surenc:{tw}" for tw in TOWERS):
            v = tb.get(k)
            cells.append(f"{v['mean']['mean']:.3f} ({v['eff_rms']:.1f})" if ok(v) and v.get("eff_rms") else "--")
        lines.append(f"${side}^2$ & " + " & ".join(cells) + " \\\\")
    write("resolution.tex", "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
          "& & & \\multicolumn{3}{c}{A-enc source} & \\multicolumn{3}{c}{matched surrogate} \\\\\n"
          "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}\n"
          "Qwen2-VL input & clean acc. & random & EVA & CLIP & QwenViT & EVA & CLIP & QwenViT \\\\\n\\midrule\n"
          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n", "stages")
    g = lambda t, k: (D.get(t, {}).get(k) or {}).get("mean", {}).get("mean") if D and ok(D.get(t, {}).get(k)) else None
    for t, w in (("qwen2vl_r224", "TwoTwoFour"), ("qwen2vl", "FourFourEight"), ("qwen2vl_r672", "SixSevenTwo")):
        mac(f"res{w}Rand", g(t, "rand"), "{:.3f}")
        for tw, n in (("eva_vit_g_blip2opt", "Eva"), ("clip_vit_l_llava", "Clip"), ("qwen2vl_vit", "Qwen")):
            mac(f"res{w}{n}", g(t, f"enc:{tw}"), "{:.3f}")
            mac(f"res{w}Sur{n}", g(t, f"surenc:{tw}"), "{:.3f}")
        mac(f"res{w}Acc", (D.get(t) or {}).get("clean_acc") if D else None, "{:.3f}")


def iv_controls(mac, A):
    """Matched-surrogate control for the held-out target (EarthVQA, same images as stage A)."""
    keys = [k for k, v in (A or {}).items() if k.startswith("earthvqa|") and k.endswith("->internvl25")
            and not v.get("pending") and "F4" in v]
    names = ("ivExLo", "ivExHi", "ivSurShareLo", "ivSurShareHi", "ivClipEx", "ivClipRhoYSur",
             "ivRhoYSurLo", "ivRhoYSurHi", "ivFfourSurLo", "ivFfourSurHi", "ivFfourExLo", "ivFfourExHi")
    if not keys:
        for n in names:
            mac(n, None, "{}")
        return {}
    g = lambda x: x["rho"] if isinstance(x, dict) else x
    ex = [A[k]["excess_sur"]["mean"] for k in keys]
    sh = [A[k]["y_sur"]["mean"] / A[k]["y"]["mean"] for k in keys]
    clip = A["earthvqa|enc:clip_vit_l_llava->internvl25"]
    other = [A[k]["rho_y_ysur"] for k in keys if "clip_vit_l_llava" not in k]
    fs = [g(A[k]["F4"]["rho_F4_3_ysur"]) for k in keys]
    fe = [g(A[k]["F4"]["rho_F4_3_excess"]) for k in keys]
    mac("ivExLo", min(ex), "{:+.3f}"); mac("ivExHi", max(ex), "{:+.3f}")
    mac("ivSurShareLo", min(sh), "{:.2f}"); mac("ivSurShareHi", max(sh), "{:.2f}")
    mac("ivClipEx", clip["excess_sur"]["mean"], "{:+.3f}"); mac("ivClipRhoYSur", clip["rho_y_ysur"], "{:.2f}")
    mac("ivRhoYSurLo", min(other), "{:.2f}"); mac("ivRhoYSurHi", max(other), "{:.2f}")
    mac("ivFfourSurLo", min(fs), "{:.2f}"); mac("ivFfourSurHi", max(fs), "{:.2f}")
    mac("ivFfourExLo", min(fe), "{:+.2f}"); mac("ivFfourExHi", max(fe), "{:+.2f}")
    return {k.split("|", 1)[1]: A[k] for k in keys}


def stage_e(mac, write, E, PENDING, ctl=None):
    if not E or E.get("pending"):
        PENDING.append("stage E")
        for n in ("ivAcc", "ivValid", "ivExcl", "nIvSupThree", "nIvSupFour", "nIvSupOne", "nIvNoIncOne", "nIvPairs",
                  "ivFlipLo", "ivFlipHi", "ivRand"):
            mac(n, None)
        write("internvl.tex", "% pending\n\\begin{tabular}{@{}l@{}}\\toprule pending\\\\\\bottomrule\\end{tabular}\n", "stages")
        return
    h = E["health"]["E"]
    mac("ivAcc", h["clean_acc"], "{:.3f}")
    mac("ivValid", h["valid_rate"], "{:.3f}")
    mac("ivExcl", h["exclusion_rate"], "{:.3f}")
    pairs = {k: v for k, v in E["pairs"].items() if ok(v)}
    pv = {(k, f): v["N1"][f]["p_one_sided"] for k, v in pairs.items() for f in v["N1"]}
    adj = holm(pv) if pv else {}
    verdict = {}
    for (k, f), p in adj.items():
        r = pairs[k]["N1"][f]
        verdict[(k, f)] = "no_increment" if r["ci95"][1] < 0.10 else ("superior" if r["ci95"][0] > 0 and p < 0.05
                                                                      else "inconclusive")
    for f, w in (("F1", "One"), ("F3", "Three"), ("F4", "Four")):
        vs = [verdict[(k, f)] for k in pairs if (k, f) in verdict]
        mac(f"nIvSup{w}", vs.count("superior"), "{}")
        mac(f"nIvNoInc{w}", vs.count("no_increment"), "{}")
        mac(f"nIvTested{w}", len(vs), "{}")
    mac("nIvPairs", len(pairs), "{}")
    fl = [v["mean_flip"] for v in pairs.values()]
    mac("ivFlipLo", min(fl), "{:.3f}")
    mac("ivFlipHi", max(fl), "{:.3f}")
    mac("ivRand", next(iter(pairs.values()))["rand"], "{:.3f}")
    part = {f: [v["N1"][f]["partial"] for v in pairs.values() if f in v["N1"]] for f in ("F1", "F3", "F4")}
    for f, w in (("F1", "One"), ("F3", "Three"), ("F4", "Four")):
        mac(f"ivPartialAbsMax{w}", max(abs(x) for x in part[f]) if part[f] else None, "{:.2f}")
    mark = {"superior": "\\textbf{S}", "no_increment": "N", "inconclusive": "I"}
    lines = []
    for k, v in E["pairs"].items():
        a, s = k.split(":", 1)[0], k.split(":", 1)[1].split("->")[0]
        if not ok(v):
            lines.append(f"{a} {SHORT[s]} & -- & -- & -- & -- & -- & -- & -- \\\\")
            continue
        cells = []
        for f in ("F1", "F3", "F4"):
            r = v["N1"].get(f)
            cells.append(f"{r['g']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] {mark[verdict[(k, f)]]}" if r else "--")
        c = (ctl or {}).get(k)
        sur = f"\\shortstack{{{c['y_sur']['mean']:.3f} /\\\\{c['excess_sur']['mean']:+.3f}}}" if c else "--"
        lines.append(f"{a} {SHORT[s]} & {v['n_E']} & {v['mean_flip']:.3f} & {sur} & "
                     f"{v['b_star'].replace('_', chr(92) + '_')} & " + " & ".join(cells) + " \\\\")
    write("internvl.tex", "\\begin{tabular}{@{}lrcclccc@{}}\n\\toprule\n"
          "Source & $n$ & flip rate & \\shortstack{surrogate /\\\\excess} & $b^\\ast$ & F1 & F3 & F4 \\\\\n\\midrule\n" + "\n".join(lines)
          + "\n\\bottomrule\n\\end{tabular}\n", "stages")


def run(mac, write, ST, PENDING):
    stage_b(mac, write, ST.get("B"), PENDING)
    stage_c(mac, write, ST.get("C"), PENDING)
    stage_d(mac, write, ST.get("D"), PENDING)
    stage_e(mac, write, ST.get("E"), PENDING, iv_controls(mac, ST.get("A")))
