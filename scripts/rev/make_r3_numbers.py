"""LaTeX macros for the R3 revision analyses (results/R1/r3.json) -> paper_jrs/numbers_r3.tex.
Every macro is a number read from r3.json; sections that are not yet computed are skipped (no placeholder is written).
  python scripts/rev/make_r3_numbers.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R3 = ROOT / "results" / "R1" / "r3.json"
OUT = ROOT / "paper_jrs" / "numbers_r3.tex"
WORD = {0: "Zero", 1: "One", 2: "Two", 4: "Four"}


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def main():
    d = json.loads(R3.read_text())
    M = {}
    if "polarity" in d:
        fz = d["polarity"]["frozen"]
        for fam, nm in (("F3", "Three"), ("F4", "Four")):
            for v, k in (("superior", "S"), ("no_increment", "N"), ("inconclusive", "I")):
                M[f"kPol{k}{nm}"] = str(fz[fam][v])
        M["kPolNYes"] = str(fz["n_yes_share_selected"])
        M["kPolRhoYes"] = f3(fz["median_abs_rho_yes_share"])
        M["kPolPartThree"] = f3(fz["median_abs_partial_F3"])
        M["kPolPartFour"] = f3(fz["median_abs_partial_F4"])
        M["kPolRhoThree"] = f3(fz["F3"]["median_abs_rho"])
        M["kPolRhoFour"] = f3(fz["F4"]["median_abs_rho"])
        M["kPolRhoB"] = f3(fz["F3"]["median_abs_rho_b"])
        ho = d["polarity"]["heldout"]
        M["kPolHeldSThree"] = str(ho["total_F3_superior"])
        M["kPolHeldSFour"] = str(ho["total_F4_superior"])
        M["kPolEdRhoYes"] = f3(ho["earthdial"]["median_abs_rho_yes_share"])
        M["kPolEdSThree"] = str(ho["earthdial"]["F3"]["superior"])
    if "qlevel" in d:
        s = d["qlevel"]["summary"]
        for k, nm in (("margin", "Margin"), ("rand_then_margin", "Rtm"), ("answer_yes", "Yes"),
                      ("qtype_prior", "Type"), ("qtype_answer_prior", "TypeAns"),
                      ("qtype_answer_then_margin", "TypeAnsMargin")):
            M[f"kQ{nm}Cap"] = f3(s[f"{k}:cap20"])
            M[f"kQ{nm}Auc"] = f2(s[f"{k}:auroc"])
        M["kQTrivCap"] = f3(s["median_best_trivial_cap20"])
        M["kQMarginCapN"] = str(s["n_pairs_margin_above_best_trivial"])
        M["kQRtmCapN"] = str(s["n_pairs_rtm_above_best_trivial"])
        if "median_best_trivial_auroc" in s:
            M["kQTrivAuc"] = f2(s["median_best_trivial_auroc"])
            M["kQMarginAucN"] = str(s["n_pairs_auroc_margin_above_best_trivial"])
            M["kQRtmAucN"] = str(s["n_pairs_auroc_rand_then_margin_above_best_trivial"])
            M["kQMarginAucHalf"] = f3(s["median_auroc_margin_ci_halfwidth"])
        M["kQTypeAnsBest"] = str(s["best_trivial_counts"]["qtype_answer_prior"])
    if "sameenc" in d:
        se = d["sameenc"]
        for fam, nm in (("F3", "Three"), ("F4", "Four")):
            for v, k in (("superior", "S"), ("no_increment", "N"), ("inconclusive", "I")):
                M[f"kSe{k}{nm}"] = str(se[fam][v])
            M[f"kSeRho{nm}"] = f3(se[fam]["median_abs_rho"])
        M["kSeRhoB"] = f3(se["F3"]["median_abs_rho_b"])
        M["kSePairs"] = str(se["n_pairs"])
        M["kSeFlipLo"], M["kSeFlipHi"] = (f3(x) for x in se["flip_range"])
        sup = [k for k, v in se["pairs"].items() if "N1" in v and
               any(r["verdict"] == "superior" for r in v["N1"].values())]
        M["kSeSupPairs"] = str(len(sup))
        M["kSeSupMini"] = str(sum("minigptv2" in k for k in sup))
    if "ties" in d:
        t = d["ties"]
        M["kTieZero"] = f2(t["median_zero_share"])
        M["kTieZeroLo"], M["kTieZeroHi"] = (f2(x) for x in t["zero_share_range"])
        for k, nm in (("F3", "Three"), ("F4", "Four"), ("b_star", "B")):
            M[f"kTieAuc{nm}"] = f2(t["median_auroc_any"][k])
        for fam, nm in (("F3", "Three"), ("F4", "Four")):
            for v, k in (("superior", "S"), ("no_increment", "N"), ("inconclusive", "I")):
                M[f"kTiePos{k}{nm}"] = str(t[f"pos_{fam}"][v])
            M[f"kTiePosRho{nm}"] = f3(t[f"pos_{fam}"]["median_abs_rho"])
        M["kTiePosRhoB"] = f3(t["pos_F3"]["median_abs_rho_b"])
        M["kTiePosPairs"] = str(t["n_pairs_pos_tested"])
    if "rsvlm" in d:
        for t, nm in (("earthdial_sw", "EdSw"), ("geochat_sw", "GcSw")):
            b = d["rsvlm"].get(t, {}).get("C")
            if b:
                M[f"k{nm}Acc"] = f3(b["clean_acc"])
                M[f"k{nm}Yes"] = f3(b["yes_share"])
                M[f"k{nm}N"] = str(b["n_answers"])
        b = d["rsvlm"].get("vhm", {}).get("C")
        if b:
            M["kVhmCAcc"], M["kVhmCYes"] = f3(b["clean_acc"]), f3(b["yes_share"])
    if "gsd" in d:
        s = d["gsd"]["summary"]
        for f in (1, 2, 4):
            for k, nm in (("flip", "Flip"), ("rand", "Rand"), ("F3", "Three"), ("F4", "Four"), ("pix_std", "Pix"),
                          ("laplacian_energy", "Lap"), ("clean_acc", "Acc")):
                key = f"d{f}:{k}:median"
                if key in s:
                    M[f"kGsd{WORD[f]}{nm}"] = f3(s[key])
            if f"d{f}:flip:n" in s:
                M[f"kGsd{WORD[f]}N"] = str(s[f"d{f}:flip:n"])
    if "rsqa" in d:
        for t, nm in (("earthdial", "Ed"), ("vhm", "Vh")):
            q = d["rsqa"].get(t)
            if not q:
                continue
            h = q["health"]["E300"]
            M[f"kRq{nm}Acc"], M[f"kRq{nm}Yes"], M[f"kRq{nm}Major"] = f3(h["clean_acc"]), f3(h["yes_share"]), f3(h["majority"])
            M[f"kRq{nm}CAcc"] = f3(q["health"]["C"]["clean_acc"])
            fl = [v["mean_flip"] for v in q["pairs"].values()]
            M[f"kRq{nm}FlipLo"], M[f"kRq{nm}FlipHi"] = f3(min(fl)), f3(max(fl))
            M[f"kRq{nm}Rand"] = f3(float(np.median([v["rand"] for v in q["pairs"].values()])))
            M[f"kRq{nm}Pairs"] = str(len(q["pairs"]))
            for fam, fn in (("F3", "Three"), ("F4", "Four")):
                for v, k in (("superior", "S"), ("no_increment", "N"), ("inconclusive", "I")):
                    M[f"kRq{nm}{k}{fn}"] = str(q[fam][v])
                M[f"kRq{nm}Rho{fn}"] = f3(q[fam]["median_abs_rho"])
            M[f"kRq{nm}RhoB"] = f3(q["F3"]["median_abs_rho_b"])
    if "polarity" in d and "vhm" in d["polarity"]["heldout"]:
        hv = d["polarity"]["heldout"]["vhm"]
        M["kPolVhSThree"], M["kPolVhSFour"] = str(hv["F3"]["superior"]), str(hv["F4"]["superior"])
    if "vhm" in d:
        v = d["vhm"]
        for k, val in v.get("macros", {}).items():
            M[k] = val
    lines = ["% generated by scripts/rev/make_r3_numbers.py from results/R1/r3.json; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(M)} macros)")


if __name__ == "__main__":
    main()
