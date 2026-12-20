"""Second-revision analyses (R2, post hoc; nothing here changes a frozen verdict). Writes results/R1/r2.json.

  python scripts/rev/analysis_r2.py [--B 2000] [--only labelfree,alt,ops,rs,eps4,fixed,invalid,newt]

Sections
  labelfree  TFS without answer labels: outcome = change of the target's own clean yes/no answer (over its valid
             clean answers), F3 = margin of the clean *predicted* answer, F4 = answer-change rate under rand:16;
             baseline b* and the F3 variant re-selected on C with the same rule; N1-style test on E, Holm over all
             tests of the section; agreement with the label-based outcome.
  alt        further target-side scores on the 24 primary pairs (label-based, as in the paper): mean softmax
             confidence of the correct answer, mean binary entropy, question-type prior (flip rate of each question
             type on the calibration images), resolution-matched sign noise (randlf, when queried), rank average of
             F3 and F4; |rho| with y on E and N1 against b*.
  ops        operational metrics: share of all flipped answers found when the top k % of images (or questions) are
             reviewed, per score; precision gain over the base rate.
  rs         remote-sensing factors: urban vs rural scenes, land-cover diversity and object counts from the EarthVQA
             masks, question types, and transfer of the yes/no scores to counting / area / scene questions.
  eps4       the full N1-style test at eps = 4/255 (selections re-made on C at 4/255), Holm over the section.
  fixed      F3 with one fixed variant per target (no per-pair selection).
  invalid    INVALID replies under attack (not counted as flips in the paper's outcome).
  newt       held-out targets qwen25vl and earthdial (same procedure as the InternVL2.5 held-out target).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from analysis_existing import auroc  # noqa: E402
from analysis_stages import load_store, recs_new_target  # noqa: E402
from stats.assemble import BASELINES, F1_VARIANTS, F3_VARIANTS, SRC_BASELINES, pair_table  # noqa: E402
from stats.core import bootstrap, holm, n1_test, partial_spearman, spearman  # noqa: E402

EPS, DELTA = 16, 0.10
OUT = C.RES / "r2.json"
SIDE = {"llava": 336, "instructblip": 224, "blip2opt": 224, "blip2t5": 224, "minigptv2": 448, "qwen2vl": 448,
        "internvl25": 448, "qwen25vl": 448, "earthdial": 448, "vhm": 336}
NEAR_CHANCE = ("instructblip", "blip2opt")
YN = ("Yes", "No")


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def verdicts(tests, delta=DELTA):
    """tests: {key: n1_test result}. Holm over all; frozen verdict rule."""
    adj = holm({k: v["p_one_sided"] for k, v in tests.items()})
    out = {"superior": 0, "no_increment": 0, "inconclusive": 0}
    for k, v in tests.items():
        v["holm_p"] = adj[k]
        v["verdict"] = ("superior" if v["ci95"][0] > 0 and v["holm_p"] < 0.05 else
                        "no_increment" if v["ci95"][1] < delta else "inconclusive")
        out[v["verdict"]] += 1
    return out


def best(keys, recs, y):
    return max(keys, key=lambda k: abs(np.nan_to_num(spearman([r[k] for r in recs], y))))


def pairs(sel):
    for key in sel["P1"]:
        attack, rest = key.split(":", 1)
        s, t = rest.split("->")
        yield key, attack, s, t


def cond_of(attack, s, eps=EPS):
    return P.cond_name(attack, eps, s, 0)


def qtypes(im):
    from data.earthvqa import _val_qa
    return [q["Type"] for q in _val_qa()[im]]


# ----------------------------------------------------------------------------------------------- label-free
def lf_recs(store, t, attack, s, ds, images, eps=EPS):
    cond = cond_of(attack, s, eps)
    src_tower = P.TOWER_OF_FAMILY[P.source_family(s)]
    recs = []
    for im in images:
        ev = store.eval.get((t, ds, im), {})
        cl, at, rd = ev.get(("clean", "yesno")), ev.get((cond, "yesno")), ev.get((f"rand:{eps}", "yesno"))
        mg = store.margin.get((t, ds, im))
        base = store.baselines(src_tower, ds, im, eps)
        if None in (cl, at, rd, mg, base):
            continue
        V = [i for i, p in enumerate(cl["pred"]) if p in YN]
        if len(V) < 5:
            continue
        assert mg["qids"] == cl["qids"], (t, im)
        conf = np.array([(mg["logit_yes"][i] - mg["logit_no"][i]) * (1 if cl["pred"][i] == "Yes" else -1) for i in V])
        ch = lambda r: float(np.mean([r["pred"][i] in YN and r["pred"][i] != cl["pred"][i] for i in V]))
        recs.append({"image": im, "y": ch(at), "rand_flip": ch(rd), "m_med": float(np.median(conf)),
                     "m_min": float(conf.min()), "frac_lt1": float(np.mean(conf < 1.0)), **base,
                     "invalid": float(np.mean([at["pred"][i] not in YN for i in V])), "nV": len(V)})
    return recs


def labelfree(store, sel, B):
    E, Cs, C150 = (P.images("earthvqa", n) for n in ("E", "C", "C_sub150"))
    out, tests = {"pairs": {}}, {}
    for key, attack, s, t in pairs(sel):
        rc = lf_recs(store, t, attack, s, "earthvqa", Cs if attack == "enc" else C150)
        re_ = lf_recs(store, t, attack, s, "earthvqa", E)
        yc, ye = np.array([r["y"] for r in rc]), np.array([r["y"] for r in re_])
        b, f3 = best(SRC_BASELINES, rc, yc), best(F3_VARIANTS, rc, yc)
        lab = {r["image"]: r["y"] for r in pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0]}
        common = [r for r in re_ if r["image"] in lab]
        blk = {"n_E": len(re_), "n_label_based": len(lab), "b_star": b, "F3": f3, "mean_change": float(ye.mean()),
               "rho_with_label_outcome": spearman([r["y"] for r in common], [lab[r["image"]] for r in common]),
               "N1": {}}
        for fam, v in (("F3", f3), ("F4", "rand_flip")):
            res = n1_test([r[v] for r in re_], [r[b] for r in re_], ye, DELTA, B)
            blk["N1"][fam] = res
            tests[(key, fam)] = res
        out["pairs"][key] = blk
    tot = verdicts(tests)
    for fam in ("F3", "F4"):
        sub = {k: v for k, v in tests.items() if k[1] == fam}
        out[fam] = {v: sum(x["verdict"] == v for x in sub.values()) for v in ("superior", "no_increment", "inconclusive")}
        out[fam]["median_abs_rho"] = float(np.median([abs(x["rho_f"]) for x in sub.values()]))
    out["median_abs_rho_bstar"] = float(np.median([abs(x["rho_b"]) for k, x in tests.items() if k[1] == "F3"]))
    out["median_rho_with_label_outcome"] = float(np.median([b["rho_with_label_outcome"] for b in out["pairs"].values()]))
    out["all"] = tot
    return out


# ----------------------------------------------------------------------------------------------- alt scores
def qtype_prior(store, t, attack, s, Cimgs):
    """Flip rate per EarthVQA question type on the calibration images (clean-correct questions)."""
    cond = cond_of(attack, s)
    num, den = defaultdict(int), defaultdict(int)
    for im in Cimgs:
        o = store.outcome(t, "earthvqa", im, cond)
        if o is None or o["excluded"]:
            continue
        r = store.eval[(t, "earthvqa", im)][("clean", "yesno")]
        ty = qtypes(im)
        for i in o["C"]:
            tt = ty[r["qids"][i]]
            den[tt] += 1
            num[tt] += i in o["flip_q"]
    return {k: num[k] / den[k] for k in den}


def enrich(store, recs, t, attack, s, prior):
    """Add the alternative target-side scores to pair_table records (label-based C)."""
    side = SIDE[t]
    for r in recs:
        im = r["image"]
        mg = np.array([store.margin[(t, "earthvqa", im)]["margin_correct"][i] for i in r["C"]], float)
        p = sig(mg)
        r["conf_mean"] = float(p.mean())
        r["entropy_mean"] = float(np.mean(-(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))))
        cl = store.eval[(t, "earthvqa", im)][("clean", "yesno")]
        ty = qtypes(im)
        vals = [prior.get(ty[cl["qids"][i]], np.nan) for i in r["C"]]
        r["qtype_prior"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        o = store.outcome(t, "earthvqa", im, f"randlf:r{side}:{EPS}:s1")
        r["randlf"] = o["y"] if o is not None and not o["excluded"] else np.nan
    return recs


def oriented(recs, col, sign):
    return np.array([sign * r[col] for r in recs], float)


def alt(store, sel, B):
    E, Cs, C150 = (P.images("earthvqa", n) for n in ("E", "C", "C_sub150"))
    out, tests = {"pairs": {}}, {}
    cols = ("F3", "rand_flip", "conf_mean", "entropy_mean", "qtype_prior", "randlf", "F3F4_rankavg")
    for key, attack, s, t in pairs(sel):
        d = sel["selections_earthvqa"][key]
        prior = qtype_prior(store, t, attack, s, Cs if attack == "enc" else C150)
        recs = enrich(store, pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0], t, attack, s, prior)
        rc = d["rho_on_C"]
        s3 = float(np.sign(rc[d["F3"]])) or 1.0
        s4 = float(np.sign(rc["rand_flip"])) or 1.0
        from scipy.stats import rankdata
        a3, a4 = rankdata(oriented(recs, d["F3"], s3)), rankdata(oriented(recs, "rand_flip", s4))
        for r, x in zip(recs, (a3 + a4) / 2):
            r["F3F4_rankavg"], r["F3"] = float(x), r[d["F3"]]
        y = np.array([r["y"] for r in recs])
        blk = {"b_star": d["b_star"], "rho": {}, "N1": {}}
        for c in cols:
            ok = [r for r in recs if np.isfinite(r[c])]
            if len(ok) < 20:
                continue
            blk["rho"][c] = spearman([r[c] for r in ok], [r["y"] for r in ok])
            if c in ("conf_mean", "entropy_mean", "qtype_prior", "randlf", "F3F4_rankavg"):
                res = n1_test([r[c] for r in ok], [r[d["b_star"]] for r in ok], [r["y"] for r in ok], DELTA, B)
                blk["N1"][c] = res
                tests[(key, c)] = res
        blk["rho_F3_conf"] = spearman([r["F3"] for r in recs], [r["conf_mean"] for r in recs])
        blk["rho_randlf_rand"] = spearman(*zip(*[(r["randlf"], r["rand_flip"]) for r in recs if np.isfinite(r["randlf"])])) \
            if any(np.isfinite(r["randlf"]) for r in recs) else None
        blk["mean_randlf"] = float(np.nanmean([r["randlf"] for r in recs])) if blk["rho_randlf_rand"] is not None else None
        blk["mean_rand"] = float(np.mean([r["rand_flip"] for r in recs]))
        out["pairs"][key] = blk
    verdicts(tests)
    summ = {}
    for c in cols:
        rr = [b["rho"][c] for b in out["pairs"].values() if c in b["rho"]]
        if not rr:
            continue
        summ[c] = {"n_pairs": len(rr), "median_abs_rho": float(np.median(np.abs(rr)))}
        sub = [v for k, v in tests.items() if k[1] == c]
        if sub:
            summ[c].update({v: sum(x["verdict"] == v for x in sub) for v in ("superior", "no_increment", "inconclusive")})
    out["summary"] = summ
    out["median_rho_F3_conf"] = float(np.median([abs(b["rho_F3_conf"]) for b in out["pairs"].values()]))
    return out


# ----------------------------------------------------------------------------------------------- operational
def capture(score, flips, k):
    """Share of all flipped answers inside the top k fraction ranked by score (ties broken at random, fixed seed)."""
    score, flips = np.asarray(score, float), np.asarray(flips, float)
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(score)), -score))
    n = max(1, int(round(k * len(score))))
    return float(flips[order[:n]].sum() / flips.sum()) if flips.sum() > 0 else np.nan


def ops(store, sel, B):
    E = P.images("earthvqa", "E")
    ks = tuple(round(0.05 * i, 2) for i in range(1, 21))   # review fractions 5%..100%
    img = defaultdict(lambda: defaultdict(list))
    que = defaultdict(lambda: defaultdict(list))
    per = {}
    for key, attack, s, t in pairs(sel):
        d = sel["selections_earthvqa"][key]
        rc = d["rho_on_C"]
        recs = pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0]
        nfl = np.array([r["y"] * len(r["C"]) for r in recs])
        scores = {"F3": oriented(recs, d["F3"], float(np.sign(rc[d["F3"]])) or 1.0),
                  "F4": oriented(recs, "rand_flip", float(np.sign(rc["rand_flip"])) or 1.0),
                  "b_star": oriented(recs, d["b_star"], float(np.sign(rc[d["b_star"]])) or 1.0)}
        from scipy.stats import rankdata
        scores["F3+F4"] = (rankdata(scores["F3"]) + rankdata(scores["F4"])) / 2
        per[key] = {}
        for nm, sc in scores.items():
            per[key][nm] = {f"cap@{int(round(k*100))}": capture(sc, nfl, k) for k in ks}
            for k in ks:
                img[nm][k].append(per[key][nm][f"cap@{int(round(k*100))}"])
        # question level: -margin (F3 at question level) and the random-control flip indicator
        cond = cond_of(attack, s)
        m, f, rf = [], [], []
        for r in recs:
            mg = store.margin[(t, "earthvqa", r["image"])]["margin_correct"]
            ra = store.outcome(t, "earthvqa", r["image"], f"rand:{EPS}")["flip_q"]
            for i in r["C"]:
                m.append(-mg[i]); f.append(i in r["flip_q"]); rf.append(i in ra)
        m, f, rf = np.array(m), np.array(f, float), np.array(rf, float)
        comb = rankdata(m) + len(m) * rf          # random-flip questions first, then by margin
        per[key]["question"] = {"auroc_margin": auroc(m, f), "base_rate": float(f.mean())}
        for nm, sc in (("margin", m), ("rand_then_margin", comb)):
            for k in ks:
                que[nm][k].append(capture(sc, f, k))
    summ = {"image": {nm: {f"cap@{int(round(k*100))}": float(np.median(v[k])) for k in ks} for nm, v in img.items()},
            "question": {nm: {f"cap@{int(round(k*100))}": float(np.median(v[k])) for k in ks} for nm, v in que.items()},
            "random_expectation": {f"cap@{int(round(k*100))}": k for k in ks}}
    summ["image_iqr"] = {nm: {f"cap@{int(round(k*100))}": [float(np.percentile(v[k], 25)), float(np.percentile(v[k], 75))]
                              for k in ks} for nm, v in img.items()}
    return {"summary": summ, "pairs": per}


# ----------------------------------------------------------------------------------------------- remote sensing
LC = {1: "background", 2: "building", 3: "road", 4: "water", 5: "barren", 6: "forest", 7: "agriculture",
      8: "playground"}


def mask_stats(im):
    m = np.asarray(Image.open(f"/home/llm123/paper/LVLM/datasets/EarthVQA/Val/masks_png/{im}"))
    vals, cnt = np.unique(m[m > 0], return_counts=True)
    p = cnt / cnt.sum()
    out = {"lc_entropy": float(-(p * np.log(p)).sum()), "n_classes": int(len(vals))}
    for c in (2, 3):   # objects: connected building / road components larger than 16 px
        lab, n = ndimage.label(m == c)
        sizes = np.bincount(lab.ravel())[1:]
        out[f"n_{LC[c]}"] = int((sizes >= 16).sum())
    out["building_frac"] = float((m == 2).mean())
    return out


def scene_of(im):
    from data.earthvqa import _val_qa
    for q in _val_qa()[im]:
        if q["Answer"] in ("Rural", "Urban"):
            return q["Answer"]
    return None


def rs(store, sel, B):
    E = P.images("earthvqa", "E")
    ms = {im: mask_stats(im) for im in E}
    sc = {im: scene_of(im) for im in E}
    out = {"scene_counts": {k: sum(v == k for v in sc.values()) for k in ("Rural", "Urban")}, "pairs": {}}
    agg = defaultdict(list)
    for key, attack, s, t in pairs(sel):
        d = sel["selections_earthvqa"][key]
        recs = pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0]
        blk = {}
        for scene in ("Rural", "Urban"):
            rr = [r for r in recs if sc[r["image"]] == scene]
            y = [r["y"] for r in rr]
            blk[scene] = {"n": len(rr), "mean_flip": float(np.mean(y)), "mean_rand": float(np.mean([r["rand_flip"] for r in rr])),
                          "rho_F3": spearman([r[d["F3"]] for r in rr], y), "rho_F4": spearman([r["rand_flip"] for r in rr], y),
                          "rho_bstar": spearman([r[d["b_star"]] for r in rr], y)}
        yy = np.array([r["y"] for r in recs])
        urb = np.array([sc[r["image"]] == "Urban" for r in recs], float)
        bs = bootstrap(lambda i: yy[i][urb[i] == 1].mean() - yy[i][urb[i] == 0].mean(), len(yy), B, 0)
        blk["urban_minus_rural"] = {"est": float(yy[urb == 1].mean() - yy[urb == 0].mean()), "ci95": bs["ci95"]}
        for f in ("lc_entropy", "n_classes", "n_building", "n_road", "building_frac"):
            blk[f"rho_y_{f}"] = spearman([ms[r["image"]][f] for r in recs], yy)
            blk[f"partial_F3_given_{f}"] = partial_spearman([r[d["F3"]] for r in recs], yy, [ms[r["image"]][f] for r in recs])
            agg[f].append(blk[f"rho_y_{f}"])
        agg["um_r"].append(blk["urban_minus_rural"]["est"])
        agg["um_r_sig"].append(blk["urban_minus_rural"]["ci95"][0] > 0 or blk["urban_minus_rural"]["ci95"][1] < 0)
        for scene in ("Rural", "Urban"):
            agg[f"F3_{scene}"].append(abs(blk[scene]["rho_F3"]))
            agg[f"F4_{scene}"].append(abs(blk[scene]["rho_F4"]))
            agg[f"flip_{scene}"].append(blk[scene]["mean_flip"])
        out["pairs"][key] = blk
    out["summary"] = {k: (float(np.median(v)) if k != "um_r_sig" else int(sum(v))) for k, v in agg.items()}
    out["summary"]["um_r_positive"] = int(sum(x > 0 for x in agg["um_r"]))
    out["qtype"] = qtype_level(store, sel)
    out["secondary"] = secondary(store, B)
    return out


def qtype_level(store, sel):
    """Question-level AUROC of -margin for flips, by EarthVQA question type (pooled over the 24 pairs)."""
    E = P.images("earthvqa", "E")
    acc = defaultdict(lambda: defaultdict(list))
    for key, attack, s, t in pairs(sel):
        recs = pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0]
        per = defaultdict(lambda: ([], [], []))
        for r in recs:
            mg = store.margin[(t, "earthvqa", r["image"])]["margin_correct"]
            cl = store.eval[(t, "earthvqa", r["image"])][("clean", "yesno")]
            ra = store.outcome(t, "earthvqa", r["image"], f"rand:{EPS}")["flip_q"]
            ty = qtypes(r["image"])
            for i in r["C"]:
                a, b, c = per[ty[cl["qids"][i]]]
                a.append(-mg[i]); b.append(i in r["flip_q"]); c.append(i in ra)
        for tt, (m, f, rf) in per.items():
            acc[tt]["auroc"].append(auroc(m, f))
            acc[tt]["flip"].append(float(np.mean(f)))
            acc[tt]["rand"].append(float(np.mean(rf)))
            acc[tt]["n"].append(len(f))
    return {tt: {"median_auroc": float(np.nanmedian(v["auroc"])), "median_flip": float(np.median(v["flip"])),
                 "median_rand": float(np.median(v["rand"])), "n_questions_per_pair": int(np.median(v["n"]))}
            for tt, v in acc.items()}


def secondary(store, B):
    """Do the yes/no scores (F3 median margin, F4) rank images by the flip rate of their counting, area and scene
    questions? 400 EarthVQA E images, A-enc at 16/255, every target."""
    E400 = P.images("earthvqa", "E_sub400")
    out = {}
    for t in P.TARGETS:
        for tower in P.TOWER_OF_FAMILY.values():
            if P.TOWER_OF_FAMILY[P.FAMILY_OF_LVLM[t]] == tower:
                continue
            cond = f"enc:{tower}:{EPS}:s0"
            x3, x4, ys, yy = [], [], [], []
            for im in E400:
                o = store.outcome(t, "earthvqa", im, cond)
                orand = store.outcome(t, "earthvqa", im, f"rand:{EPS}")
                if o is None or orand is None or o["excluded"]:
                    continue
                fl = n = 0
                for kind in ("integer", "area_interval", "rural_urban"):
                    cl = store.eval.get((t, "earthvqa", im), {}).get(("clean", kind))
                    at = store.eval.get((t, "earthvqa", im), {}).get((cond, kind))
                    if cl is None or at is None:
                        continue
                    for i, (p, g) in enumerate(zip(cl["pred"], cl["gt"])):
                        if p == g:
                            n += 1
                            fl += at["pred"][i] != g and at["pred"][i] != "INVALID"
                if n < 2:
                    continue
                f3 = store.f3(t, "earthvqa", im, o["C"])
                x3.append(f3["m_med"]); x4.append(orand["y"]); ys.append(fl / n); yy.append(o["y"])
            out[f"enc:{tower}->{t}"] = {"n": len(ys), "mean_flip_secondary": float(np.mean(ys)),
                                        "rho_F3_mmed": spearman(x3, ys), "rho_F4": spearman(x4, ys),
                                        "rho_yesno_flip": spearman(yy, ys)}
    v = list(out.values())
    return {"pairs": out, "median_rho_F3": float(np.median([x["rho_F3_mmed"] for x in v])),
            "median_rho_F4": float(np.median([x["rho_F4"] for x in v])),
            "median_rho_yesno": float(np.median([x["rho_yesno_flip"] for x in v])),
            "n_F3_negative": int(sum(x["rho_F3_mmed"] < 0 for x in v)), "n_F4_positive": int(sum(x["rho_F4"] > 0 for x in v)),
            "n_pairs": len(v)}


# ----------------------------------------------------------------------------------------------- eps 4/255
def eps4(store, sel, B):
    E, Cs, C150 = (P.images("earthvqa", n) for n in ("E", "C", "C_sub150"))
    out, tests = {"pairs": {}}, {}
    for key, attack, s, t in pairs(sel):
        rc = pair_table(store, attack, s, t, "earthvqa", Cs if attack == "enc" else C150, 4, need_f1=False)[0]
        re_ = pair_table(store, attack, s, t, "earthvqa", E, 4, need_f1=False)[0]
        r16 = {r["image"]: r["rand_flip"] for r in pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0]}
        if len(rc) < 8 or len(re_) < 50:
            out["pairs"][key] = {"untested": [len(rc), len(re_)]}
            continue
        yc = np.array([r["y"] for r in rc])
        b, f3 = best(BASELINES, rc, yc), best(F3_VARIANTS, rc, yc)
        y = np.array([r["y"] for r in re_])
        blk = {"n": len(re_), "mean_flip": float(y.mean()), "mean_rand4": float(np.mean([r["rand_flip"] for r in re_])),
               "b_star": b, "F3": f3, "zero_share": float(np.mean(y == 0)), "N1": {}}
        for r in re_:
            r["rand16"] = r16.get(r["image"], np.nan)
        for fam, v in (("F3", f3), ("F4", "rand_flip"), ("F4_16", "rand16")):
            rr = [r for r in re_ if np.isfinite(r[v])]
            res = n1_test([r[v] for r in rr], [r[b] for r in rr], [r["y"] for r in rr], DELTA, B)
            blk["N1"][fam] = res
            tests[(key, fam)] = res
        out["pairs"][key] = blk
    verdicts(tests)
    for fam in ("F3", "F4", "F4_16"):
        sub = [v for k, v in tests.items() if k[1] == fam]
        out[fam] = {v: sum(x["verdict"] == v for x in sub) for v in ("superior", "no_increment", "inconclusive")}
        out[fam]["median_abs_rho"] = float(np.median([abs(x["rho_f"]) for x in sub]))
    out["median_abs_rho_bstar"] = float(np.median([abs(v["rho_b"]) for k, v in tests.items() if k[1] == "F3"]))
    out["median_flip"] = float(np.median([b["mean_flip"] for b in out["pairs"].values() if "mean_flip" in b]))
    out["median_rand4"] = float(np.median([b["mean_rand4"] for b in out["pairs"].values() if "mean_rand4" in b]))
    return out


# ----------------------------------------------------------------------------------------------- fixed variant
def fixed(store, sel, B):
    E = P.images("earthvqa", "E")
    out = {}
    for var in F3_VARIANTS:
        tests = {}
        for key, attack, s, t in pairs(sel):
            d = sel["selections_earthvqa"][key]
            recs = pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0]
            tests[key] = n1_test([r[var] for r in recs], [r[d["b_star"]] for r in recs], [r["y"] for r in recs], DELTA, B)
        cnt = verdicts(tests)
        out[var] = {**cnt, "median_abs_rho": float(np.median([abs(v["rho_f"]) for v in tests.values()]))}
    # frozen verdicts restricted to targets above chance
    eph = json.loads(P.EPHASE_OUT.read_text())
    keep = {k: b for k, b in eph["pairs"].items() if k.split("->")[1] not in NEAR_CHANCE}
    out["frozen_without_near_chance"] = {
        "n_pairs": len(keep),
        **{fam: {v: sum(b["N1"][fam]["verdict"] == v for b in keep.values() if fam in b["N1"])
                 for v in ("superior", "no_increment", "inconclusive")} for fam in ("F1", "F3", "F4")}}
    return out


def invalid(store, sel, B):
    E = P.images("earthvqa", "E")
    out = {}
    for key, attack, s, t in pairs(sel):
        recs = pair_table(store, attack, s, t, "earthvqa", E, EPS, need_f1=False)[0]
        out[key] = {"invalid": float(np.mean([r["invalid_rate"] for r in recs])),
                    "flip": float(np.mean([r["y"] for r in recs])),
                    "any_change": float(np.mean([r["any_change"] for r in recs]))}
    v = list(out.values())
    return {"pairs": out, "median_invalid": float(np.median([x["invalid"] for x in v])),
            "max_invalid": float(np.max([x["invalid"] for x in v])),
            "argmax": max(out, key=lambda k: out[k]["invalid"])}


# ----------------------------------------------------------------------------------------------- new targets
def newt(store, sel, B):
    out = {}
    E, Cs, C150 = (P.images("earthvqa", n) for n in ("E", "C", "C_sub150"))
    for t in ("qwen25vl", "earthdial", "internvl25", "vhm"):
        found = sum(1 for im in E if (t, "earthvqa", im) in store.eval)
        if found < 0.95 * len(E):
            out[t] = {"pending": True, "n_found_E": found}
            continue
        blk = {"health": {}, "pairs": {}}
        for split, imgs in (("C", Cs), ("E", E)):
            n = c = val = ex = yes = 0
            for im in imgs:
                cc = store.clean_correct(t, "earthvqa", im)
                if cc is None:
                    continue
                n += cc["n_eval"]; c += len(cc["C"]); val += cc["valid"]; ex += len(cc["C"]) < 5
                yes += sum(p == "Yes" for p in cc["row"]["pred"])
            blk["health"][split] = {"clean_acc": c / n, "valid_rate": val / n, "exclusion_rate": ex / len(imgs),
                                    "yes_share": yes / n}
        gts = [g for im in E if (t, "earthvqa", im) in store.eval for g in store.eval[(t, "earthvqa", im)][("clean", "yesno")]["gt"]]
        blk["health"]["majority"] = max(np.mean([g == "Yes" for g in gts]), np.mean([g == "No" for g in gts]))
        tests = {}
        for attack, srcs in (("enc", tuple(P.TOWER_OF_FAMILY.values())), ("e2e", P.E2E_SOURCES)):
            for s in srcs:
                key = f"{attack}:{s}->{t}"
                rc = recs_new_target(store, t, attack, s, "earthvqa", Cs if attack == "enc" else C150)
                re_ = recs_new_target(store, t, attack, s, "earthvqa", E)
                if len(rc) < 8 or len(re_) < 50:
                    blk["pairs"][key] = {"untested": [len(rc), len(re_)]}
                    continue
                yc = np.array([r["y"] for r in rc])
                b, f3 = best(BASELINES, rc, yc), best(F3_VARIANTS, rc, yc)
                side = SIDE[t]
                for r in re_:
                    o = store.outcome(t, "earthvqa", r["image"], f"randlf:r{side}:{EPS}:s1")
                    r["randlf"] = o["y"] if o is not None and not o["excluded"] else np.nan
                y = np.array([r["y"] for r in re_])
                pb = {"b_star": b, "F3": f3, "n_E": len(re_), "mean_flip": float(y.mean()),
                      "rand": float(np.mean([r["rand_flip"] for r in re_])), "N1": {}}
                for fam, v in (("F3", f3), ("F4", "rand_flip"), ("F4LF", "randlf")):
                    rr = [r for r in re_ if np.isfinite(r[v])]
                    if len(rr) < 50:
                        continue
                    res = n1_test([r[v] for r in rr], [r[b] for r in rr], [r["y"] for r in rr], DELTA, B)
                    pb["N1"][fam] = res
                    tests[(key, fam)] = res
                blk["pairs"][key] = pb
        blk["verdicts"] = verdicts(tests)
        for fam in ("F3", "F4", "F4LF"):
            sub = [v for k, v in tests.items() if k[1] == fam]
            if sub:
                blk[fam] = {v: sum(x["verdict"] == v for x in sub) for v in ("superior", "no_increment", "inconclusive")}
                blk[fam]["median_abs_rho"] = float(np.median([abs(x["rho_f"]) for x in sub]))
        blk["median_abs_rho_bstar"] = float(np.median([abs(v["rho_b"]) for k, v in tests.items() if k[1] == "F3"])) if tests else None
        out[t] = blk
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--only", default="labelfree,alt,ops,rs,eps4,fixed,invalid,newt")
    a = ap.parse_args()
    sel = json.loads(P.SELECTIONS.read_text())
    store = load_store()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    fns = {"labelfree": labelfree, "alt": alt, "ops": ops, "rs": rs, "eps4": eps4, "fixed": fixed,
           "invalid": invalid, "newt": newt}
    for sec in a.only.split(","):
        out[sec] = fns[sec](store, sel, a.B)
        OUT.write_text(json.dumps(out, indent=1, default=float))
        print("section", sec, "done", flush=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
