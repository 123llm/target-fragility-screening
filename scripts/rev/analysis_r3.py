"""Third-revision analyses (R3, post hoc; never part of the frozen protocol). Output: results/R1/r3.json (merged).

  python scripts/rev/analysis_r3.py [--B 2000] [--only polarity,qlevel,sameenc,ties,gsd,rsvlm]

polarity  answer-polarity baseline: yes_share = share of 'Yes' among the clean-correct evaluation questions of an
          image (the answer composition). It joins the trivial baselines; b* is re-selected on the calibration
          split and N1 is repeated for F3 and F4 (frozen F3 variant for the 24 frozen pairs; held-out targets as
          in analysis_r2.newt). Also: partial rank correlation of F3/F4 with the flip rate given yes_share.
qlevel    question-level trivial baselines for the review curve: the answer itself (Yes first), the calibration
          flip rate of the question type, and of the question type x answer cell; capture at 20% and AUROC per
          pair, image-bootstrap 95% interval of the capture difference (TFS minus the best of these baselines).
sameenc   the 12 same-encoder pairs (6 encoder-level, 6 end-to-end incl. the 3 source=target pairs), with the
          held-out procedure (b* and F3 variant selected on the calibration split, frozen decision rule, Holm).
ties      4/255: share of images without any flip, N1 restricted to images with at least one flip (b* and F3
          variant re-selected on the calibration images with a flip), and AUROC of F3/F4/b* for 'any flip'.
gsd       ground sampling distance 0.3 / 0.6 / 1.2 m on E_sub300 (make_gsd.py): flip rates and |rho_S| of F3 and
          F4 (and three image-only/target baselines) per cross-encoder encoder-level pair, bootstrap intervals.
rsvlm     the remote sensing VLMs with their authors' VQA suffix (earthdial_sw, geochat_sw): health on C and E and,
          when present, the held-out procedure.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from analysis_existing import auroc  # noqa: E402
from analysis_r2 import (EPS, DELTA, best, capture, cond_of, oriented, pairs, qtypes, verdicts)  # noqa: E402
from analysis_stages import load_store, recs_new_target  # noqa: E402
from stats.assemble import BASELINES, F3_VARIANTS, pair_table  # noqa: E402
from stats.core import bootstrap, n1_test, partial_spearman, spearman  # noqa: E402

OUT = C.RES / "r3.json"
YN = ("Yes", "No")


def sets():
    return (P.images("earthvqa", n) for n in ("E", "C", "C_sub150"))


def add_yes_share(store, t, recs, ds="earthvqa"):
    out = []
    for r in recs:
        cc = store.clean_correct(t, ds, r["image"])
        Ci = r.get("C") or cc["C"]
        gt = cc["row"]["gt"]
        r["yes_share"] = float(np.mean([gt[i] == "Yes" for i in Ci]))
        out.append(r)
    return out


def count(tests, fam):
    sub = [v for k, v in tests.items() if k[1] == fam]
    c = {v: sum(x["verdict"] == v for x in sub) for v in ("superior", "no_increment", "inconclusive")}
    c["median_abs_rho"] = float(np.median([abs(x["rho_f"]) for x in sub])) if sub else None
    c["median_abs_rho_b"] = float(np.median([abs(x["rho_b"]) for x in sub])) if sub else None
    return c


# ----------------------------------------------------------------------------------------------- polarity
def polarity(store, sel, B):
    E, Cs, C150 = sets()
    out = {"frozen": {"pairs": {}}, "heldout": {}}
    tests = {}
    BPLUS = BASELINES + ("yes_share",)
    for key, attack, s, t in pairs(sel):
        d = sel["selections_earthvqa"][key]
        rc = add_yes_share(store, t, pair_table(store, attack, s, t, "earthvqa", Cs if attack == "enc" else C150, EPS,
                                                need_f1=False)[0])
        re_ = add_yes_share(store, t, pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0])
        yc, y = np.array([r["y"] for r in rc]), np.array([r["y"] for r in re_])
        b = best(BPLUS, rc, yc)
        ys_ = [r["yes_share"] for r in re_]
        blk = {"b_star_plus": b, "b_star_frozen": d["b_star"], "rho_yes_share": spearman(ys_, y),
               "partial_F3": partial_spearman([r[d["F3"]] for r in re_], y, ys_),
               "partial_F4": partial_spearman([r["rand_flip"] for r in re_], y, ys_), "N1": {}}
        for fam, v in (("F3", d["F3"]), ("F4", "rand_flip")):
            res = n1_test([r[v] for r in re_], [r[b] for r in re_], y, DELTA, B)
            blk["N1"][fam] = res
            tests[(key, fam)] = res
        out["frozen"]["pairs"][key] = blk
    verdicts(tests)
    pf = out["frozen"]["pairs"]
    for fam in ("F3", "F4"):
        out["frozen"][fam] = count(tests, fam)
    out["frozen"]["n_yes_share_selected"] = sum(b["b_star_plus"] == "yes_share" for b in pf.values())
    out["frozen"]["median_abs_rho_yes_share"] = float(np.median([abs(b["rho_yes_share"]) for b in pf.values()]))
    out["frozen"]["median_abs_partial_F3"] = float(np.median([abs(b["partial_F3"]) for b in pf.values()]))
    out["frozen"]["median_abs_partial_F4"] = float(np.median([abs(b["partial_F4"]) for b in pf.values()]))
    # held-out targets
    for t in ("internvl25", "qwen25vl", "earthdial", "vhm"):
        tests, blk = {}, {"pairs": {}}
        for attack, srcs in (("enc", tuple(P.TOWER_OF_FAMILY.values())), ("e2e", P.E2E_SOURCES)):
            for s in srcs:
                key = f"{attack}:{s}->{t}"
                rc = add_yes_share(store, t, recs_new_target(store, t, attack, s, "earthvqa", Cs if attack == "enc" else C150))
                re_ = add_yes_share(store, t, recs_new_target(store, t, attack, s, "earthvqa", E))
                if len(rc) < 8 or len(re_) < 50:
                    continue
                yc, y = np.array([r["y"] for r in rc]), np.array([r["y"] for r in re_])
                b, f3 = best(BPLUS, rc, yc), best(F3_VARIANTS, rc, yc)
                ys_ = [r["yes_share"] for r in re_]
                pb = {"b_star_plus": b, "F3": f3, "rho_yes_share": spearman(ys_, y),
                      "partial_F3": partial_spearman([r[f3] for r in re_], y, ys_), "N1": {}}
                for fam, v in (("F3", f3), ("F4", "rand_flip")):
                    res = n1_test([r[v] for r in re_], [r[b] for r in re_], y, DELTA, B)
                    pb["N1"][fam] = res
                    tests[(key, fam)] = res
                blk["pairs"][key] = pb
        if not tests:
            continue
        verdicts(tests)
        for fam in ("F3", "F4"):
            blk[fam] = count(tests, fam)
        blk["n_yes_share_selected"] = sum(b["b_star_plus"] == "yes_share" for b in blk["pairs"].values())
        blk["median_abs_rho_yes_share"] = float(np.median([abs(b["rho_yes_share"]) for b in blk["pairs"].values()]))
        out["heldout"][t] = blk
    for fam in ("F3", "F4"):
        out["heldout"][f"total_{fam}_superior"] = sum(v[fam]["superior"] for k, v in out["heldout"].items()
                                                      if isinstance(v, dict) and fam in v)
    return out


# ----------------------------------------------------------------------------------------------- question level
def type_priors(store, t, attack, s, Cimgs):
    cond = cond_of(attack, s)
    nt, dt, na, da = (defaultdict(int) for _ in range(4))
    for im in Cimgs:
        o = store.outcome(t, "earthvqa", im, cond)
        if o is None or o["excluded"]:
            continue
        r = store.eval[(t, "earthvqa", im)][("clean", "yesno")]
        ty = qtypes(im)
        for i in o["C"]:
            tt, an = ty[r["qids"][i]], r["gt"][i]
            dt[tt] += 1; nt[tt] += i in o["flip_q"]
            da[(tt, an)] += 1; na[(tt, an)] += i in o["flip_q"]
    return {k: nt[k] / dt[k] for k in dt}, {k: na[k] / da[k] for k in da}


def qlevel(store, sel, B):
    E, Cs, C150 = sets()
    per, agg = {}, defaultdict(list)
    for key, attack, s, t in pairs(sel):
        recs = pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0]
        pt, pta = type_priors(store, t, attack, s, Cs if attack == "enc" else C150)
        rows = []   # (image index, -margin, rand flip, answer yes, type prior, type x answer prior, flipped)
        for j, r in enumerate(recs):
            mg = store.margin[(t, "earthvqa", r["image"])]["margin_correct"]
            ra = store.outcome(t, "earthvqa", r["image"], f"rand:{EPS}")["flip_q"]
            cl = store.eval[(t, "earthvqa", r["image"])][("clean", "yesno")]
            ty = qtypes(r["image"])
            for i in r["C"]:
                tt, an = ty[cl["qids"][i]], cl["gt"][i]
                rows.append((j, -mg[i], float(i in ra), float(an == "Yes"), pt.get(tt, np.nan),
                             pta.get((tt, an), np.nan), float(i in r["flip_q"])))
        a = np.array(rows, float)
        for col in (4, 5):   # unseen cells: overall calibration rate
            a[~np.isfinite(a[:, col]), col] = np.nanmean(a[:, col])
        img, m, rf, yes, p1, p2, f = a.T
        sc = {"margin": m, "rand_then_margin": rankdata(m) + len(m) * rf, "answer_yes": yes,
              "qtype_prior": p1, "qtype_answer_prior": p2,
              "qtype_answer_then_margin": rankdata(p2, method="dense") * len(m) + rankdata(m)}
        blk = {"base_rate": float(f.mean()), "n_q": int(len(f))}
        for nm, v in sc.items():
            blk[nm] = {"cap20": capture(v, f, 0.2), "auroc": auroc(v, f)}
            agg[nm + ":cap20"].append(blk[nm]["cap20"])
            agg[nm + ":auroc"].append(blk[nm]["auroc"])
        base_best = max(("answer_yes", "qtype_prior", "qtype_answer_prior"), key=lambda k: blk[k]["cap20"])
        blk["best_trivial"] = base_best
        groups = img.astype(int)
        idx_of = [np.where(groups == g)[0] for g in range(int(groups.max()) + 1)]

        def diff(ii, A=sc["rand_then_margin"], Bv=sc[base_best]):
            sel_ = np.concatenate([idx_of[g] for g in ii])
            return capture(A[sel_], f[sel_], 0.2) - capture(Bv[sel_], f[sel_], 0.2)
        bt = bootstrap(diff, len(idx_of), B)
        blk["diff_cap20_vs_best_trivial"] = {"point": diff(np.arange(len(idx_of))), "ci95": bt["ci95"]}

        def diff_m(ii, A=sc["margin"], Bv=sc[base_best]):
            sel_ = np.concatenate([idx_of[g] for g in ii])
            return capture(A[sel_], f[sel_], 0.2) - capture(Bv[sel_], f[sel_], 0.2)
        bm = bootstrap(diff_m, len(idx_of), B)
        blk["diff_margin_cap20_vs_best_trivial"] = {"point": diff_m(np.arange(len(idx_of))), "ci95": bm["ci95"]}
        base_auc = max(("answer_yes", "qtype_prior", "qtype_answer_prior"), key=lambda k: blk[k]["auroc"])
        blk["best_trivial_auroc"] = base_auc

        def sel_auc(ii, A):
            sel_ = np.concatenate([idx_of[g] for g in ii])
            return auroc(A[sel_], f[sel_])
        for nm in ("margin", "rand_then_margin"):
            ba = bootstrap(lambda ii, A=sc[nm]: sel_auc(ii, A), len(idx_of), B)
            bd = bootstrap(lambda ii, A=sc[nm], Bv=sc[base_auc]: sel_auc(ii, A) - sel_auc(ii, Bv), len(idx_of), B)
            blk[nm]["auroc_ci95"] = ba["ci95"]
            blk[f"diff_auroc_{nm}_vs_best_trivial"] = {"point": blk[nm]["auroc"] - blk[base_auc]["auroc"],
                                                       "ci95": bd["ci95"]}
        per[key] = blk
    summ = {k: float(np.median(v)) for k, v in agg.items()}
    summ["n_pairs_rtm_above_best_trivial"] = sum(b["diff_cap20_vs_best_trivial"]["ci95"][0] > 0 for b in per.values())
    summ["n_pairs_margin_above_best_trivial"] = sum(b["diff_margin_cap20_vs_best_trivial"]["ci95"][0] > 0
                                                   for b in per.values())
    for nm in ("margin", "rand_then_margin"):
        summ[f"n_pairs_auroc_{nm}_above_best_trivial"] = sum(b[f"diff_auroc_{nm}_vs_best_trivial"]["ci95"][0] > 0
                                                             for b in per.values())
        summ[f"median_auroc_{nm}_ci_halfwidth"] = float(np.median([(b[nm]["auroc_ci95"][1] - b[nm]["auroc_ci95"][0]) / 2
                                                                   for b in per.values()]))
    summ["median_best_trivial_auroc"] = float(np.median([b[b["best_trivial_auroc"]]["auroc"] for b in per.values()]))
    summ["median_best_trivial_cap20"] = float(np.median([b[b["best_trivial"]]["cap20"] for b in per.values()]))
    summ["best_trivial_counts"] = {k: sum(b["best_trivial"] == k for b in per.values())
                                   for k in ("answer_yes", "qtype_prior", "qtype_answer_prior")}
    return {"summary": summ, "pairs": per}


# ----------------------------------------------------------------------------------------------- same encoder
def same_encoder_pairs():
    for t, fam in P.FAMILY_OF_LVLM.items():
        if t not in P.TARGETS:
            continue
        yield "enc", P.TOWER_OF_FAMILY[fam], t
        for s in P.E2E_SOURCES:
            if P.FAMILY_OF_LVLM[s] == fam:
                yield "e2e", s, t


def sameenc(store, sel, B):
    E, Cs, C150 = sets()
    out, tests = {"pairs": {}}, {}
    for attack, s, t in same_encoder_pairs():
        key = f"{attack}:{s}->{t}"
        rc = recs_new_target(store, t, attack, s, "earthvqa", Cs if attack == "enc" else C150)
        re_ = recs_new_target(store, t, attack, s, "earthvqa", E)
        if len(rc) < 8 or len(re_) < 50:
            out["pairs"][key] = {"untested": [len(rc), len(re_)]}
            continue
        yc, y = np.array([r["y"] for r in rc]), np.array([r["y"] for r in re_])
        b, f3 = best(BASELINES, rc, yc), best(F3_VARIANTS, rc, yc)
        pb = {"b_star": b, "F3": f3, "mean_flip": float(y.mean()), "n_E": len(re_), "self": s == t, "N1": {}}
        for fam, v in (("F3", f3), ("F4", "rand_flip")):
            res = n1_test([r[v] for r in re_], [r[b] for r in re_], y, DELTA, B)
            pb["N1"][fam] = res
            tests[(key, fam)] = res
        out["pairs"][key] = pb
    verdicts(tests)
    for fam in ("F3", "F4"):
        out[fam] = count(tests, fam)
    fl = [p["mean_flip"] for p in out["pairs"].values() if "mean_flip" in p]
    out["flip_range"] = [float(min(fl)), float(max(fl))]
    out["n_pairs"] = len(fl)
    return out


# ----------------------------------------------------------------------------------------------- ties at 4/255
def ties(store, sel, B):
    E, Cs, C150 = sets()
    out, tests = {"pairs": {}}, {}
    au = defaultdict(list)
    for key, attack, s, t in pairs(sel):
        rc = pair_table(store, attack, s, t, "earthvqa", Cs if attack == "enc" else C150, 4, need_f1=False)[0]
        re_ = pair_table(store, attack, s, t, "earthvqa", E, 4, need_f1=False)[0]
        if len(rc) < 8 or len(re_) < 50:
            continue
        yc = np.array([r["y"] for r in rc])
        b, f3 = best(BASELINES, rc, yc), best(F3_VARIANTS, rc, yc)
        anyf = np.array([r["y"] > 0 for r in re_])
        blk = {"zero_share": float(1 - anyf.mean()), "b_star": b, "F3": f3}
        for nm, v in (("F3", f3), ("F4", "rand_flip"), ("b_star", b)):
            x = np.array([r[v] for r in re_], float)
            sgn = np.sign(spearman([r[v] for r in rc], yc)) or 1.0
            blk[f"auroc_any_{nm}"] = auroc(sgn * x, anyf)
            au[nm].append(blk[f"auroc_any_{nm}"])
        pos_c = [r for r in rc if r["y"] > 0]
        pos = [r for r in re_ if r["y"] > 0]
        if len(pos_c) >= 8 and len(pos) >= 50:
            ycp = np.array([r["y"] for r in pos_c])
            bp, f3p = best(BASELINES, pos_c, ycp), best(F3_VARIANTS, pos_c, ycp)
            yp = [r["y"] for r in pos]
            blk["pos"] = {"n": len(pos), "b_star": bp, "F3": f3p, "N1": {}}
            for fam, v in (("F3", f3p), ("F4", "rand_flip")):
                res = n1_test([r[v] for r in pos], [r[bp] for r in pos], yp, DELTA, B)
                blk["pos"]["N1"][fam] = res
                tests[(key, fam)] = res
        out["pairs"][key] = blk
    verdicts(tests)
    for fam in ("F3", "F4"):
        out[f"pos_{fam}"] = count(tests, fam)
    out["n_pairs_pos_tested"] = len({k[0] for k in tests})
    out["median_zero_share"] = float(np.median([b["zero_share"] for b in out["pairs"].values()]))
    out["zero_share_range"] = [float(min(b["zero_share"] for b in out["pairs"].values())),
                               float(max(b["zero_share"] for b in out["pairs"].values()))]
    out["median_auroc_any"] = {k: float(np.median(v)) for k, v in au.items()}
    return out


# ----------------------------------------------------------------------------------------------- GSD
def gsd_margins(t, f):
    path = C.RES / "margin_cond" / f"{t}@gsdclean_d{f}_0_s0.jsonl"
    if not path.exists():
        return {}
    return {r["image"]: r for r in map(json.loads, path.read_text().splitlines())}


def img_stats(arr):
    g = arr.astype(float).mean(-1)
    return {"pix_std": float(g.std()), "laplacian_energy": float(np.mean(ndimage.laplace(g) ** 2))}


def gsd(store, sel, B):
    E300 = P.images("earthvqa", "E_sub300")
    towers = tuple(P.TOWER_OF_FAMILY.values())
    out = {"pairs": {}, "summary": {}}
    agg = defaultdict(list)
    for t in P.TARGETS:
        tfam = P.FAMILY_OF_LVLM[t]
        for f in (1, 2, 4):
            mg = gsd_margins(t, f) if f > 1 else {im: store.margin.get((t, "earthvqa", im)) for im in E300}
            cl_c = "clean" if f == 1 else f"gsdclean:d{f}:0:s0"
            rd_c = f"rand:{EPS}" if f == 1 else f"gsdrand:d{f}:{EPS}:s1"
            ev = {im: store.eval.get((t, "earthvqa", im), {}) for im in E300}
            if sum((cl_c, "yesno") in ev[im] for im in E300) < 0.95 * len(E300) or len([m for m in mg.values() if m]) < 0.95 * len(E300):
                out["summary"][f"{t}:d{f}"] = "pending"
                continue
            for tw in towers:
                if P.FAMILY_OF_TOWER[tw] == tfam:
                    continue
                at_c = cond_of("enc", tw) if f == 1 else f"gsdenc:{tw}~d{f}:{EPS}:s0"
                recs = []
                for im in E300:
                    cl, at, rd, m = ev[im].get((cl_c, "yesno")), ev[im].get((at_c, "yesno")), ev[im].get((rd_c, "yesno")), mg.get(im)
                    if None in (cl, at, rd, m):
                        continue
                    Ci = [i for i in range(len(cl["gt"])) if cl["pred"][i] == cl["gt"][i]]
                    if len(Ci) < 5:
                        continue
                    fl = lambda r: float(np.mean([r["pred"][i] in YN and r["pred"][i] != r["gt"][i] for i in Ci]))
                    mm = np.array([m["margin_correct"][i] for i in Ci])
                    path = C.image_path("earthvqa", im, cl_c)
                    arr = P.load_clean("earthvqa", im) if path is None else np.asarray(Image.open(path).convert("RGB"))
                    recs.append({"y": fl(at), "rand_flip": fl(rd), "m_med": float(np.median(mm)), "m_min": float(mm.min()),
                                 "frac_lt1": float(np.mean(mm < 1.0)), "clean_acc": len(Ci) / len(cl["gt"]),
                                 **img_stats(arr)})
                if len(recs) < 50:
                    continue
                y = np.array([r["y"] for r in recs])
                key = f"enc:{tw}->{t}"
                d = sel["selections_earthvqa"].get(key, {})
                v3 = d.get("F3", "m_med")
                blk = {"n": len(recs), "mean_flip": float(y.mean()), "mean_rand": float(np.mean([r["rand_flip"] for r in recs]))}
                for nm, v in (("F3", v3), ("F4", "rand_flip"), ("pix_std", "pix_std"),
                              ("laplacian_energy", "laplacian_energy"), ("clean_acc", "clean_acc")):
                    x = np.array([r[v] for r in recs], float)
                    bt = bootstrap(lambda i: abs(spearman(x[i], y[i])), len(y), B)
                    blk[nm] = {"abs_rho": abs(spearman(x, y)), "ci95": bt["ci95"]}
                    agg[(f, nm)].append(blk[nm]["abs_rho"])
                agg[(f, "flip")].append(blk["mean_flip"])
                agg[(f, "rand")].append(blk["mean_rand"])
                out["pairs"][f"{key}@d{f}"] = blk
    for (f, nm), v in agg.items():
        out["summary"][f"d{f}:{nm}:median"] = float(np.median(v))
        out["summary"][f"d{f}:{nm}:n"] = len(v)
    return out


# ----------------------------------------------------------------------------------------------- RS VLMs, author prompt
def rsvlm(store, sel, B):
    from analysis_r2 import newt
    out = {}
    Cs, E = P.images("earthvqa", "C"), P.images("earthvqa", "E")
    for t in ("earthdial_sw", "geochat_sw", "vhm"):
        blk = {}
        for split, imgs in (("C", Cs), ("E", E)):
            n = c = yes = 0
            for im in imgs:
                cc = store.clean_correct(t, "earthvqa", im)
                if cc is None:
                    continue
                n += cc["n_eval"]; c += len(cc["C"]); yes += sum(p == "Yes" for p in cc["row"]["pred"])
            if n:
                blk[split] = {"n_answers": n, "clean_acc": c / n, "yes_share": yes / n}
        out[t] = blk
    return out


# ----------------------------------------------------------------------------------------------- RS VLMs on RSVQA-LR
def rsqa(store, sel, B):
    """EarthDial and VHM on RSVQA-LR (Sentinel-2, 10 m), where they answer well: health on the calibration tiles and
    on the first 300 evaluation tiles; b* and the F3 variant selected on the calibration tiles, N1 for F3 and F4 on
    the 300 evaluation tiles for the three encoder-level sources (frozen decision rule, Holm within each target)."""
    Cs, E = P.images("rsvqa_lr", "C"), P.images("rsvqa_lr", "E")[:300]
    out = {}
    for t in ("earthdial", "vhm"):
        blk = {"health": {}, "pairs": {}}
        for split, imgs in (("C", Cs), ("E300", E)):
            n = c = yes = gy = 0
            for im in imgs:
                cc = store.clean_correct(t, "rsvqa_lr", im)
                if cc is None:
                    continue
                n += cc["n_eval"]; c += len(cc["C"]); yes += sum(x == "Yes" for x in cc["row"]["pred"])
                gy += sum(g == "Yes" for g in cc["row"]["gt"])
            if n:
                blk["health"][split] = {"n_answers": n, "clean_acc": c / n, "yes_share": yes / n,
                                        "majority": max(gy / n, 1 - gy / n)}
        tests = {}
        for s in tuple(P.TOWER_OF_FAMILY.values()):
            key = f"enc:{s}->{t}"
            rc = recs_new_target(store, t, "enc", s, "rsvqa_lr", Cs)
            re_ = recs_new_target(store, t, "enc", s, "rsvqa_lr", E)
            if len(rc) < 8 or len(re_) < 50:
                blk["pairs"][key] = {"untested": [len(rc), len(re_)]}
                continue
            yc, y = np.array([r["y"] for r in rc]), np.array([r["y"] for r in re_])
            b, f3 = best(BASELINES, rc, yc), best(F3_VARIANTS, rc, yc)
            pb = {"b_star": b, "F3": f3, "n_E": len(re_), "mean_flip": float(y.mean()),
                  "rand": float(np.mean([r["rand_flip"] for r in re_])), "N1": {}}
            for fam, v in (("F3", f3), ("F4", "rand_flip")):
                res = n1_test([r[v] for r in re_], [r[b] for r in re_], y, DELTA, B)
                pb["N1"][fam] = res
                tests[(key, fam)] = res
            blk["pairs"][key] = pb
        if tests:
            verdicts(tests)
            for fam in ("F3", "F4"):
                blk[fam] = count(tests, fam)
                blk[fam]["lower_above_zero"] = sum(v["ci95"][0] > 0 for k, v in tests.items() if k[1] == fam)
        out[t] = blk
    return out


# ----------------------------------------------------------------------------------------------- target table
def targets(store, sel, B):
    out = {}
    E, R = P.images("earthvqa", "E"), P.images("rsvqa_lr", "E")
    for t in ("llava", "instructblip", "blip2opt", "blip2t5", "minigptv2", "qwen2vl", "internvl25", "qwen25vl",
              "earthdial", "earthdial_sw", "geochat_sw", "vhm"):
        blk = {}
        for ds, imgs in (("earthvqa", E), ("rsvqa_lr", R)):
            n = c = yes = gy = nimg = excl = 0
            for im in imgs:
                cc = store.clean_correct(t, ds, im)
                if cc is None:
                    continue
                nimg += 1; excl += len(cc["C"]) < 5
                n += cc["n_eval"]; c += len(cc["C"]); yes += sum(x == "Yes" for x in cc["row"]["pred"])
                gy += sum(g == "Yes" for g in cc["row"]["gt"])
            if n:
                py, pg = yes / n, gy / n
                blk[ds] = {"n_images": nimg, "n_answers": n, "acc": c / n, "yes_rate": py, "gt_yes": pg,
                           "independence": py * pg + (1 - py) * (1 - pg), "excluded": excl / nimg}
        out[t] = blk
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--only", default="polarity,qlevel,sameenc,ties,gsd,rsvlm")
    a = ap.parse_args()
    sel = json.loads(P.SELECTIONS.read_text())
    store = load_store()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    fns = {"targets": targets, "polarity": polarity, "qlevel": qlevel, "sameenc": sameenc, "ties": ties, "gsd": gsd, "rsvlm": rsvlm, "rsqa": rsqa}
    for sec in a.only.split(","):
        out[sec] = fns[sec](store, sel, a.B)
        OUT.write_text(json.dumps(out, indent=1, default=float))
        print("section", sec, "done", flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
