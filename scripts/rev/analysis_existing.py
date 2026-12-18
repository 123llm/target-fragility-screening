"""Post hoc analyses of the ARCHIVED records (R1; no new model query). Not part of the frozen protocol: nothing here
changes a frozen verdict. Writes results/R1/existing.json.

  python scripts/rev/analysis_existing.py [--B 2000] [--quick]

Sections (keys of the output)
  pairs.<pair>      per primary pair (24 cross-encoder pairs, EarthVQA E, eps 16):
     rand / excess        mean flip under the frozen random control and the excess of the attack over it
     signed               signed Spearman rho with y of every baseline, the selected F1/F3 variants, F4 and the
                          answer-composition statistic yes_share (share of GT-Yes among the clean-correct questions)
     sel                  calibration-selected baseline b*, its rho on C, the E-best baseline
     signed_gain          direction fixed on C: g_s = s_f rho(f,y) - s_b rho(b*,y), s = sign of the C correlation,
                          percentile CI and one-sided p with B_SIGNED resamples; Holm over the 72 tests
     question             question-level analysis: same- vs cross-question prediction (random halves of C_t(x)),
                          AUROC of -margin and of the random-flip indicator for single-question flips with
                          image-cluster bootstrap CIs, P(flip | random flip), ICC of flips within images
     direction            Yes->No and No->Yes flip rates under attack and random control
     zeros                share of images with y = 0 and with F4 = 0
     post                 post-attack and third-model predictors (source token drift, final attack loss, flip rate
                          of the source LVLM, flip rate of a third-family LVLM under the same perturbation)
  targets.<t>       clean accuracy vs majority / independence rates; cross-condition correlations; variance
                    decomposition of image-level flip rates into image, source x image and seed components
  towers.<tower>    collinearity of the F1 variants with the source-gradient baseline; Jacobian rank statistics
  rsvqa             random control and excess per RSVQA-LR pair; geographic component sizes; sensitivity of the
                    secondary N1 replication to the largest component
  landcover         Spearman of the image-level flip rate with land-cover fractions (EarthVQA masks)
  qtype             flip rate by EarthVQA question type
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from stats.assemble import BASELINES, Store, pair_table  # noqa: E402
from stats.core import bootstrap, holm, partial_spearman, spearman  # noqa: E402

EPS, SEED = 16, 0
OUT = C.RES / "existing.json"
TOWERS = tuple(P.TOWER_OF_FAMILY.values())
# LVLM whose clean answers best represent a source family (white-box w.r.t. the source perturbation)
LVLM_OF_FAMILY = {"EVA-ViT-g": "blip2opt", "CLIP-L/14-336": "llava", "Qwen2-VL-ViT": "qwen2vl"}


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cluster_ci(fun, groups, B, seed=SEED):
    """Percentile CI of fun(list_of_groups) resampling whole images (groups)."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        v = fun([groups[i] for i in idx])
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [np.nan, np.nan]


def icc_binary(groups):
    """Method-of-moments ICC of a binary outcome with unequal cluster sizes (one-way ANOVA estimator)."""
    groups = [np.asarray(g, float) for g in groups if len(g) >= 2]
    k = len(groups)
    n = np.array([len(g) for g in groups], float)
    N = n.sum()
    grand = np.concatenate(groups).mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw)) if msb + (n0 - 1) * msw > 0 else float("nan")


def ci_of(fun, *arrs, B=2000):
    arrs = [np.asarray(a, float) for a in arrs]
    b = bootstrap(lambda i: fun(*(a[i] for a in arrs)), len(arrs[0]), B, SEED)
    return {"est": float(fun(*arrs)), "ci95": b["ci95"]}


class Q:
    """Question-level access on top of the frozen row store."""

    def __init__(self, store):
        self.s = store

    def row(self, t, ds, im, cond):
        return self.s.eval.get((t, ds, im), {}).get((cond, "yesno"))

    def flips(self, t, ds, im, cond, C_idx):
        r = self.row(t, ds, im, cond)
        if r is None:
            return None
        return [int(r["pred"][i] in ("Yes", "No") and r["pred"][i] != r["gt"][i]) for i in C_idx]

    def margins(self, t, ds, im, C_idx):
        m = self.s.margin.get((t, ds, im))
        return None if m is None else [m["margin_correct"][i] for i in C_idx]


def same_cross(recs, q, t, attack_cond, f3_variant, n_splits, rng):
    """Random halves A/B of C_t(x) (images with |C|>=6). Returns mean over splits of
    rho(F_B, y_B) [same questions] and rho(F_A, y_B) [other questions], for F4 and the margin statistic."""
    data = []
    for r in recs:
        if len(r["C"]) < 6:
            continue
        fa = q.flips(t, "earthvqa", r["image"], attack_cond, r["C"])
        fr = q.flips(t, "earthvqa", r["image"], f"rand:{EPS}", r["C"])
        mg = q.margins(t, "earthvqa", r["image"], r["C"])
        data.append((np.array(fa), np.array(fr), np.array(mg, float)))
    agg = {"F4_same": [], "F4_cross": [], "F3_same": [], "F3_cross": [], "y_y": []}

    def stat(arr, idx):
        if f3_variant == "m_min":
            return arr[idx].min()
        if f3_variant == "m_med":
            return np.median(arr[idx])
        return np.mean(arr[idx] < 1.0)
    for _ in range(n_splits):
        yA, yB, rA, rB, mA, mB = [], [], [], [], [], []
        for fa, fr, mg in data:
            p = rng.permutation(len(fa))
            A, Bh = p[: len(p) // 2], p[len(p) // 2:]
            yA.append(fa[A].mean()); yB.append(fa[Bh].mean())
            rA.append(fr[A].mean()); rB.append(fr[Bh].mean())
            mA.append(stat(mg, A)); mB.append(stat(mg, Bh))
        agg["F4_same"].append(spearman(rB, yB)); agg["F4_cross"].append(spearman(rA, yB))
        agg["F3_same"].append(spearman(mB, yB)); agg["F3_cross"].append(spearman(mA, yB))
        agg["y_y"].append(spearman(yA, yB))
    return {k: float(np.nanmean(v)) for k, v in agg.items()} | {"n_images": len(data)}, data


def same_cross_ci(data, B, rng_seed, n_splits=5):
    """Image-bootstrap CI of the cross-question rho(F4_A, y_B) and of the same-minus-cross difference."""
    rng = np.random.default_rng(rng_seed)
    n = len(data)
    cross, diff = [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        c, d = [], []
        for _ in range(n_splits):
            yB, rA, rB = [], [], []
            for i in idx:
                fa, fr, _ = data[i]
                p = rng.permutation(len(fa))
                A, Bh = p[: len(p) // 2], p[len(p) // 2:]
                yB.append(fa[Bh].mean()); rA.append(fr[A].mean()); rB.append(fr[Bh].mean())
            sc, ss = spearman(rA, yB), spearman(rB, yB)
            c.append(sc); d.append(ss - sc)
        cross.append(np.nanmean(c)); diff.append(np.nanmean(d))
    return {"F4_cross_ci95": [float(np.nanpercentile(cross, 2.5)), float(np.nanpercentile(cross, 97.5))],
            "F4_same_minus_cross_ci95": [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))]}


def signed_gain(xf, xb, y, sf, sb, B, seed=SEED):
    xf, xb, y = (np.asarray(v, float) for v in (xf, xb, y))

    def g(i):
        return sf * spearman(xf[i], y[i]) - sb * spearman(xb[i], y[i])
    b = bootstrap(g, len(y), B, seed)
    p = (1 + int(np.sum(b["dist"] <= 0))) / (len(b["dist"]) + 1)
    return {"g": float(g(np.arange(len(y)))), "ci95": b["ci95"], "p_one_sided": p, "B": B}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--B-signed", type=int, default=20000)
    ap.add_argument("--B-q", type=int, default=500, help="cluster bootstrap for question-level statistics")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.B, a.B_signed, a.B_q = 200, 2000, 50
    sel = json.loads(P.SELECTIONS.read_text())
    eph = json.loads(P.EPHASE_OUT.read_text())
    store = Store()
    q = Q(store)
    E, E300 = P.images("earthvqa", "E"), P.images("earthvqa", "E_sub300")
    rng = np.random.default_rng(SEED)
    out = {"B": a.B, "B_signed": a.B_signed, "B_q": a.B_q, "eps": EPS, "pairs": {}, "targets": {}, "towers": {}}
    pvals = {}
    recs_of = {}
    # ------------------------------------------------------------------ per pair
    for key in sel["P1"]:
        attack, rest = key.split(":", 1)
        s, t = rest.split("->")
        d = sel["selections_earthvqa"][key]
        cond = P.cond_name(attack, EPS, s, 0)
        recs, _, _ = pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)
        f1recs, _, _ = pair_table(store, attack, s, t, "earthvqa", E, EPS)
        f1v = {r["image"]: r[d["F1"]] for r in f1recs}
        for r in recs:
            gt = q.row(t, "earthvqa", r["image"], "clean")["gt"]
            r["yes_share"] = float(np.mean([gt[i] == "Yes" for i in r["C"]]))
            r["n_C"] = len(r["C"])
            r["F1"] = f1v.get(r["image"], np.nan)
        recs_of[key] = recs
        y = np.array([r["y"] for r in recs])
        yr = np.array([r["rand_flip"] for r in recs])
        blk = {"n": len(recs), "mean_y": float(y.mean()), "rand": float(yr.mean()), "excess": float(y.mean() - yr.mean()),
               "ratio": float(y.mean() / yr.mean()) if yr.mean() > 0 else None}
        cols = list(BASELINES) + [d["F3"], "rand_flip", "yes_share", "n_C"]
        sg = {c: spearman([r[c] for r in recs], y) for c in cols}
        ok = [r for r in recs if np.isfinite(r["F1"])]
        sg["F1:" + d["F1"]] = spearman([r["F1"] for r in ok], [r["y"] for r in ok])
        blk["signed"] = sg
        rc = d["rho_on_C"]
        best_e = max(BASELINES, key=lambda b: abs(sg[b]))
        blk["sel"] = {"b_star": d["b_star"], "rho_b_C": rc[d["b_star"]], "rho_b_E": sg[d["b_star"]],
                      "E_best_baseline": best_e, "rho_E_best": sg[best_e], "F1": d["F1"], "F3": d["F3"],
                      "rho_F1_C": d["rho_F1_on_C_sub150"][d["F1"]], "rho_F3_C": rc[d["F3"]], "rho_F4_C": rc["rand_flip"],
                      "b_sign_flip": bool(np.sign(rc[d["b_star"]]) != np.sign(sg[d["b_star"]]))}
        # signed gains, direction fixed on C (sign of the C correlation of f and of b*)
        sb = float(np.sign(rc[d["b_star"]])) or 1.0
        gains = {}
        for fam, col, sf, rr in (("F1", "F1", float(np.sign(d["rho_F1_on_C_sub150"][d["F1"]])) or 1.0, ok),
                                 ("F3", d["F3"], float(np.sign(rc[d["F3"]])) or 1.0, recs),
                                 ("F4", "rand_flip", float(np.sign(rc["rand_flip"])) or 1.0, recs)):
            res = signed_gain([r[col] for r in rr], [r[d["b_star"]] for r in rr], [r["y"] for r in rr], sf, sb, a.B_signed)
            res["sign_f_C"], res["sign_b_C"] = sf, sb
            gains[fam] = res
            pvals[(key, fam)] = res["p_one_sided"]
        # answer-composition as an extra baseline: F3/F4 against the better of b* and yes_share (|rho| on E)
        for fam, col in (("F3", d["F3"]), ("F4", "rand_flip")):
            fy = spearman([r[col] for r in recs], y)
            gains[fam]["g_abs_vs_yes_share"] = abs(fy) - abs(sg["yes_share"])
            gains[fam]["g_abs_vs_Ebest_or_yes"] = abs(fy) - max(abs(sg[best_e]), abs(sg["yes_share"]))
            gains[fam]["partial_given_yes_nC"] = None
        blk["signed_gain"] = gains
        # question-level
        sc, data = same_cross(recs, q, t, cond, d["F3"], 30 if not a.quick else 5, rng)
        sc.update(same_cross_ci(data, max(50, a.B_q // 5), SEED, 5 if not a.quick else 2))
        groups = []
        for r in recs:
            fa = q.flips(t, "earthvqa", r["image"], cond, r["C"])
            fr = q.flips(t, "earthvqa", r["image"], f"rand:{EPS}", r["C"])
            mg = q.margins(t, "earthvqa", r["image"], r["C"])
            groups.append((np.array(fa), np.array(fr), np.array(mg, float)))
        cat = lambda gs, j: np.concatenate([g[j] for g in gs])
        qa = {
            "auroc_margin": auroc(-cat(groups, 2), cat(groups, 0)),
            "auroc_margin_ci95": cluster_ci(lambda gs: auroc(-cat(gs, 2), cat(gs, 0)), groups, a.B_q),
            "auroc_randflip": auroc(cat(groups, 1), cat(groups, 0)),
            "p_flip_given_rand": float(cat(groups, 0)[cat(groups, 1) == 1].mean()),
            "p_flip_given_norand": float(cat(groups, 0)[cat(groups, 1) == 0].mean()),
            "auroc_rand_by_margin": auroc(-cat(groups, 2), cat(groups, 1)),
            "icc_attack": icc_binary([g[0] for g in groups]), "icc_rand": icc_binary([g[1] for g in groups]),
            "n_questions": int(sum(len(g[0]) for g in groups)), "base_rate": float(cat(groups, 0).mean()),
        }
        qa["icc_attack_ci95"] = cluster_ci(lambda gs: icc_binary([g[0] for g in gs]), groups, a.B_q)
        blk["question"] = {**sc, **qa}
        # direction
        dirn = {}
        for nm, c in (("attack", cond), ("rand", f"rand:{EPS}")):
            yn = [0, 0]; ny = [0, 0]
            for r in recs:
                row, clean = q.row(t, "earthvqa", r["image"], c), q.row(t, "earthvqa", r["image"], "clean")
                for i in r["C"]:
                    flip = row["pred"][i] in ("Yes", "No") and row["pred"][i] != row["gt"][i]
                    if row["gt"][i] == "Yes":
                        yn[0] += flip; yn[1] += 1
                    else:
                        ny[0] += flip; ny[1] += 1
            dirn[nm] = {"yes_to_no": yn[0] / yn[1], "no_to_yes": ny[0] / ny[1], "n_yes": yn[1], "n_no": ny[1]}
        dirn["balanced_attack"] = (dirn["attack"]["yes_to_no"] + dirn["attack"]["no_to_yes"]) / 2
        dirn["balanced_rand"] = (dirn["rand"]["yes_to_no"] + dirn["rand"]["no_to_yes"]) / 2
        blk["direction"] = dirn
        blk["zeros"] = {"y0": float(np.mean(y == 0)), "F40": float(np.mean(yr == 0))}
        # partial correlations of F3/F4 given answer composition and |C|
        Z = np.column_stack([[r["yes_share"] for r in recs], [r["n_C"] for r in recs]])
        for fam, col in (("F3", d["F3"]), ("F4", "rand_flip")):
            x = np.array([r[col] for r in recs], float)
            rx, ry = rankdata(x), rankdata(y)
            A = np.column_stack([np.ones(len(y))] + [rankdata(Z[:, j]) for j in range(2)])
            ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
            ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
            gains[fam]["partial_given_yes_nC"] = float(np.corrcoef(ex, ey)[0, 1])
        # post-attack and third-model predictors
        post = {}
        src_tower = P.TOWER_OF_FAMILY[P.source_family(s)]
        if attack == "enc":
            dr = [store.feat.get(("earthvqa", r["image"], src_tower, cond), {}).get("tok_cos_drift", np.nan) for r in recs]
            post["src_drift"] = spearman(dr, y)
        src_lvlm = s if attack == "e2e" else LVLM_OF_FAMILY[P.source_family(s)]
        fam_t = P.FAMILY_OF_LVLM[t]
        third = [f for f in LVLM_OF_FAMILY if f not in (P.source_family(s), fam_t)][0]
        for nm, probe in (("src_lvlm_flip", src_lvlm), ("third_lvlm_flip", LVLM_OF_FAMILY[third])):
            v = []
            for r in recs:
                o = store.outcome(probe, "earthvqa", r["image"], cond)
                v.append(np.nan if o is None or o["excluded"] else o["y"])
            v = np.array(v, float)
            okk = np.isfinite(v)
            post[nm] = {"model": probe, "rho": spearman(v[okk], y[okk]), "n": int(okk.sum()),
                        "partial_given_F4": partial_spearman(v[okk], y[okk], yr[okk]),
                        "rho_F4_same_images": spearman(yr[okk], y[okk])}
        blk["post"] = post
        out["pairs"][key] = blk
        print(f"{key}: y {blk['mean_y']:.3f} rand {blk['rand']:.3f} F4 same/cross {sc['F4_same']:+.3f}/{sc['F4_cross']:+.3f} "
              f"AUROC(-m) {qa['auroc_margin']:.3f} ICC {qa['icc_attack']:.3f}", flush=True)
    adj = holm(pvals)
    for (key, fam), p in adj.items():
        g = out["pairs"][key]["signed_gain"][fam]
        g["holm_p"] = p
        g["verdict"] = ("superior" if g["ci95"][0] > 0 and p < 0.05 else "no_increment" if g["ci95"][1] < 0.10
                        else "inconclusive")
    # summary over pairs
    keys = list(out["pairs"])
    ex = np.array([out["pairs"][k]["excess"] for k in keys])
    f4 = np.array([out["pairs"][k]["signed"]["rand_flip"] for k in keys])
    out["summary"] = {
        "rho_excess_vs_rhoF4": spearman(ex, f4),
        "rho_excess_vs_gF4": spearman(ex, [eph["pairs"][k]["N1"]["F4"]["g"] for k in keys]),
        "F4_same_range": [min(out["pairs"][k]["question"]["F4_same"] for k in keys),
                          max(out["pairs"][k]["question"]["F4_same"] for k in keys)],
        "F4_cross_range": [min(out["pairs"][k]["question"]["F4_cross"] for k in keys),
                           max(out["pairs"][k]["question"]["F4_cross"] for k in keys)],
        "signed_verdicts": {fam: {v: sum(out["pairs"][k]["signed_gain"][fam]["verdict"] == v for k in keys)
                                  for v in ("superior", "inconclusive", "no_increment")} for fam in ("F1", "F3", "F4")},
        "b_star_sign_flips": sum(out["pairs"][k]["sel"]["b_sign_flip"] for k in keys),
        "mean_abs_rho_b_C": float(np.mean([abs(out["pairs"][k]["sel"]["rho_b_C"]) for k in keys])),
        "mean_abs_rho_b_E": float(np.mean([abs(out["pairs"][k]["sel"]["rho_b_E"]) for k in keys])),
    }
    # ------------------------------------------------------------------ per target
    majority = None
    for t in P.TARGETS:
        n = c = yes_pred = yes_gt = 0
        for im in E:
            r = q.row(t, "earthvqa", im, "clean")
            n += len(r["gt"]); c += sum(p == g for p, g in zip(r["pred"], r["gt"]))
            yes_pred += sum(p == "Yes" for p in r["pred"]); yes_gt += sum(g == "Yes" for g in r["gt"])
        py, pg = yes_pred / n, yes_gt / n
        majority = max(pg, 1 - pg)
        tb = {"clean_acc": c / n, "majority_rate": majority, "pred_yes_rate": py,
              "independence_acc": py * pg + (1 - py) * (1 - pg), "gt_yes_rate": pg}
        # image-level flip rates of every condition (images where the target has |C|>=5)
        conds = {"rand": f"rand:{EPS}"}
        for tw in TOWERS:
            conds[f"enc:{tw}"] = P.cond_name("enc", EPS, tw, 0)
        for sl in P.E2E_SOURCES:
            conds[f"e2e:{sl}"] = P.cond_name("e2e", EPS, sl, 0)
        Y = {}
        for nm, cnd in conds.items():
            Y[nm] = {}
            for im in E:
                o = store.outcome(t, "earthvqa", im, cnd)
                if o is not None and not o["excluded"]:
                    Y[nm][im] = o["y"]
        fam_t = P.FAMILY_OF_LVLM[t]
        fam_of = {nm: (P.source_family(nm.split(":")[1]) if nm != "rand" else None) for nm in conds}
        cross = [nm for nm in conds if nm != "rand" and fam_of[nm] != fam_t]

        def rho(a_, b_, ims=None):
            ims = [im for im in (ims or E) if im in Y[a_] and im in Y[b_]]
            return spearman([Y[a_][im] for im in ims], [Y[b_][im] for im in ims])
        diff_fam = [rho(x, z) for i, x in enumerate(cross) for z in cross[i + 1:] if fam_of[x] != fam_of[z]]
        same_fam = [rho(x, z) for i, x in enumerate(cross) for z in cross[i + 1:] if fam_of[x] == fam_of[z]]
        with_rand = [rho(x, "rand") for x in cross]
        retest = []
        for tw in TOWERS:
            if P.FAMILY_OF_TOWER[tw] == fam_t:
                continue
            a0, a1 = [], []
            for im in E300:
                o0 = store.outcome(t, "earthvqa", im, P.cond_name("enc", EPS, tw, 0))
                o1 = store.outcome(t, "earthvqa", im, P.cond_name("enc", EPS, tw, 1))
                if o0 and o1 and not o0["excluded"]:
                    a0.append(o0["y"]); a1.append(o1["y"])
            retest.append({"source": tw, "rho": spearman(a0, a1), "var_diff_half": float(np.var(np.array(a0) - np.array(a1)) / 2)})
        tb["corr"] = {"diff_family_sources": float(np.mean(diff_fam)), "same_family_diff_attack": float(np.mean(same_fam)) if same_fam else None,
                      "seed_retest": float(np.mean([x["rho"] for x in retest])), "with_random": float(np.mean(with_rand)),
                      "diff_family_list": diff_fam, "same_family_list": same_fam, "with_random_list": with_rand}
        # variance decomposition over the cross-encoder conditions (images present in all), on flip rates
        ims = [im for im in E if all(im in Y[x] for x in cross)]
        M = np.array([[Y[x][im] for x in cross] for im in ims])
        grand = M.mean()
        img_eff = M.mean(1) - grand
        src_eff = M.mean(0) - grand
        resid = M - grand - img_eff[:, None] - src_eff[None, :]
        k = M.shape[1]
        var_res = float((resid ** 2).sum() / ((len(ims) - 1) * (k - 1)))
        var_img = float(max(np.var(img_eff, ddof=1) - var_res / k, 0))
        seed_noise = float(np.mean([x["var_diff_half"] for x in retest]))   # within-source replicate variance
        tb["decomposition"] = {"conditions": cross, "n_images": len(ims), "var_image": var_img,
                               "var_interaction_total": var_res, "var_seed": seed_noise,
                               "var_source_specific": float(max(var_res - seed_noise, 0)),
                               "share_image": var_img / (var_img + var_res),
                               "share_source_specific": max(var_res - seed_noise, 0) / (var_img + var_res),
                               "share_seed": min(seed_noise, var_res) / (var_img + var_res),
                               "var_source_means": float(np.var(src_eff, ddof=1))}
        # same-encoder (white-box encoder) flips vs answer composition
        same = [nm for nm in conds if nm != "rand" and fam_of[nm] == fam_t and nm.startswith("enc")]
        if same:
            ys, comp = [], []
            for im in E:
                if im not in Y[same[0]]:
                    continue
                cc = store.clean_correct(t, "earthvqa", im)
                ys.append(Y[same[0]][im]); comp.append(np.mean([cc["row"]["gt"][i] == "Yes" for i in cc["C"]]))
            tb["same_encoder_vs_yes_share"] = {"condition": same[0], "rho": spearman(ys, comp),
                                               "mean_flip": float(np.mean(ys)), "mean_yes_share": float(np.mean(comp))}
        out["targets"][t] = tb
        print(t, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in tb["decomposition"].items() if k != "conditions"}), flush=True)
    # ------------------------------------------------------------------ towers (B1)
    for tw in TOWERS:
        rows = [store.gram.get((tw, "earthvqa", im)) for im in E]
        rows = [(im, r) for im, r in zip(E, rows) if r is not None]
        g1 = [store.feat.get(("earthvqa", im, tw, "baseline"), {}).get("grad_l1_featnorm", np.nan) for im, _ in rows]
        tb = {"n": len(rows)}
        for v in ("sigma_max_raw", "sigma_max_zca_lw", "frobenius"):
            tb[f"rho_{v}_vs_grad_l1"] = spearman([r[v] for _, r in rows], g1)
        tb["rho_sigma_vs_frob"] = spearman([r["sigma_max_raw"] for _, r in rows], [r["frobenius"] for _, r in rows])
        share = [r["sigma_max_raw"] ** 2 / r["frobenius"] ** 2 for _, r in rows if r["frobenius"] > 0]
        tb["median_sigma2_over_frob2"] = float(np.median(share))
        tb["median_eff_rank"] = float(np.median([r["eff_rank"] for _, r in rows]))
        tb["share_cond_inf"] = float(np.mean([not np.isfinite(r["cond"]) if r["cond"] is not None else True for _, r in rows]))
        tb["median_seconds"] = float(np.median([r["seconds"] for _, r in rows]))
        out["towers"][tw] = tb
    # ------------------------------------------------------------------ RSVQA-LR
    from data.rsvqa_lr import geo_components
    comp = geo_components()
    LR = P.images("rsvqa_lr", "E")
    cid = [comp[int(im)] for im in LR]
    sizes = sorted(np.bincount(cid)[np.unique(cid)].tolist(), reverse=True)
    rs = {"n_tiles": len(LR), "n_components": len(set(cid)), "largest": sizes[:5],
          "share_largest": sizes[0] / len(LR), "median_size": float(np.median(sizes)), "pairs": {}}
    big = np.bincount(cid).argmax()
    from stats.core import n1_test
    for key, d in sel["selections_rsvqa_lr"].items():
        s, t = key.split(":", 1)[1].split("->")
        recs, _, _ = pair_table(store, "enc", s, t, "rsvqa_lr", LR, EPS)
        if len(recs) < 8 or not d.get("b_star"):
            continue
        y = np.array([r["y"] for r in recs])
        keep = [r for r in recs if comp[int(r["image"])] != big]
        pr = {"mean_y": float(y.mean()), "rand": float(np.mean([r["rand_flip"] for r in recs])),
              "same_tower": P.source_family(s) == P.FAMILY_OF_LVLM[t], "without_largest": {}}
        pr["excess"] = pr["mean_y"] - pr["rand"]
        cl = np.array([comp[int(r["image"])] for r in keep])
        for fam, v in (("F1", d["F1"]), ("F3", d["F3"]), ("F4", "rand_flip")):
            if not v:
                continue
            res = n1_test([r[v] for r in keep], [r[d["b_star"]] for r in keep], [r["y"] for r in keep], 0.10, a.B,
                          clusters=cl)
            full = eph["secondary_rsvqa_lr"][key]["N1"][fam]
            pr["without_largest"][fam] = {"g": res["g"], "ci95": res["ci95"], "g_full": full["g"], "ci95_full": full["ci95"]}
        rs["pairs"][key] = pr
    out["rsvqa"] = rs
    # ------------------------------------------------------------------ land cover and question type (C5)
    names = {1: "background", 2: "building", 3: "road", 4: "water", 5: "barren", 6: "forest", 7: "agriculture",
             8: "playground"}
    mask_dir = Path("/home/llm123/paper/LVLM/datasets/EarthVQA/Val/masks_png")
    frac = {}
    for im in E:
        m = np.asarray(Image.open(mask_dir / im))
        valid = m > 0
        frac[im] = {nm: float((m == k).sum() / max(valid.sum(), 1)) for k, nm in names.items()}
    lc = {}
    for key, blk in out["pairs"].items():
        recs = recs_of[key]
        y = [r["y"] for r in recs]
        lc[key] = {nm: spearman([frac[r["image"]][nm] for r in recs], y) for nm in names.values()}
        lc[key]["rand"] = {nm: spearman([frac[r["image"]][nm] for r in recs], [r["rand_flip"] for r in recs])
                           for nm in names.values()}
    out["landcover"] = {"per_pair": lc, "mean_over_pairs": {nm: float(np.mean([lc[k][nm] for k in lc])) for nm in names.values()},
                        "mean_over_pairs_rand": {nm: float(np.mean([lc[k]["rand"][nm] for k in lc])) for nm in names.values()},
                        "mean_fraction": {nm: float(np.mean([frac[im][nm] for im in E])) for nm in names.values()}}
    from data.earthvqa import questions
    qt = defaultdict(lambda: [0, 0])
    for key in out["pairs"]:
        attack, rest = key.split(":", 1)
        s, t = rest.split("->")
        cond = P.cond_name(attack, EPS, s, 0)
        for r in recs_of[key]:
            types = {x["qid"]: x["Type"] for x in questions(r["image"], "evaluation")}
            row = q.row(t, "earthvqa", r["image"], cond)
            for i in r["C"]:
                tp = types[row["qids"][i]]
                qt[(tp, row["gt"][i])][0] += row["pred"][i] in ("Yes", "No") and row["pred"][i] != row["gt"][i]
                qt[(tp, row["gt"][i])][1] += 1
    out["qtype"] = {f"{k[0]}|{k[1]}": {"flip": v[0] / v[1], "n": v[1]} for k, v in sorted(qt.items())}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT)
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
