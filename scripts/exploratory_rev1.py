"""EXPLORATORY analyses added in revision 1 in response to a pre-submission review (DECISIONS.md F18).
NOT pre-registered: they are reported separately from the pre-registered verdicts and never change them.

X1 (incremental information, review C001). For each primary pair and family, with the frozen C-phase selections
   f*_p and b*_p at eps*, on the EarthVQA evaluation split:
     * partial Spearman rho(f*, y | b*) (rank-residual partial correlation, stats.core.partial_spearman);
     * Delta R^2 of an OLS regression of rank(y) on [rank(b*), rank(f*)] over [rank(b*)].
   95% image-bootstrap intervals, B = 2000, seed 0 (as everywhere else). No multiplicity correction.
X2 (near-chance targets, review C002).
   (a) Targets whose pooled clean accuracy (95% CI, results/S10/secondary.json) does not lie above the majority-class
       rate of the evaluation yes/no questions are set aside; the pre-registered verdicts of the remaining pairs are
       recounted (no recomputation).
   (b) Consensus questions: a question counts only if at least CONS of the six targets answer it correctly on the
       clean image. y, F3 (frozen variant), F4 and clean_acc are recomputed on C_t(x) restricted to these questions
       (images need >= MIN_CONS such questions); source-side baselines are unchanged. g and its CI as in N1.
Writes results/S10/exploratory_rev1.json and paper/tables/expl_{summary,pairs}.tex.
  python scripts/exploratory_rev1.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402
from stats.assemble import Store, pair_table  # noqa: E402
from stats.core import bootstrap, n1_test, partial_spearman  # noqa: E402

B, SEED, DELTA = 2000, 0, 0.10
CONS, MIN_CONS = 5, 3
FAMILIES = ("F1", "F3", "F4")
OUT = P.BASE / "S10" / "exploratory_rev1.json"
SEC = P.BASE / "S10" / "secondary.json"
SHORT = {"eva_vit_g_blip2opt": "EVA", "clip_vit_l_llava": "CLIP", "qwen2vl_vit": "QwenViT", "llava": "LLaVA",
         "instructblip": "InstrBLIP", "blip2opt": "B2-OPT", "blip2t5": "B2-T5", "minigptv2": "MiniGPT", "qwen2vl": "Qwen2VL"}


def delta_r2(f, b, y):
    rf, rb, ry = (rankdata(np.asarray(v, float)) for v in (f, b, y))

    def r2(X):
        A = np.column_stack([np.ones_like(ry), *X])
        res = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
        return 1 - res.var() / ry.var() if ry.var() > 0 else np.nan
    return float(r2([rb, rf]) - r2([rb]))


def with_ci(fun, *arrs):
    arrs = [np.asarray(a, float) for a in arrs]
    b = bootstrap(lambda i: fun(*(a[i] for a in arrs)), len(arrs[0]), B, SEED)
    return {"est": fun(*arrs), "ci95": b["ci95"]}


def consensus_qids(store, images):
    """image -> set of question indices answered correctly on the clean image by >= CONS targets."""
    out = {}
    for im in images:
        votes = None
        for t in P.TARGETS:
            r = store.eval[(t, "earthvqa", im)][("clean", "yesno")]
            ok = np.array([p == g for p, g in zip(r["pred"], r["gt"])], int)
            votes = ok if votes is None else votes + ok
        out[im] = {i for i, v in enumerate(votes) if v >= CONS}
    return out


def consensus_recs(store, recs, attack, s, t, eps, cons):
    cond = P.cond_name(attack, eps, s, 0)
    rcond = P.cond_name("rand", eps)
    out = []
    for r in recs:
        C = [i for i in r["C"] if i in cons[r["image"]]]
        if len(C) < MIN_CONS:
            continue
        adv = store.eval[(t, "earthvqa", r["image"])][(cond, "yesno")]
        rnd = store.eval[(t, "earthvqa", r["image"])][(rcond, "yesno")]
        flip = lambda row: np.mean([row["pred"][i] in ("Yes", "No") and row["pred"][i] != row["gt"][i] for i in C])
        f3 = store.f3(t, "earthvqa", r["image"], C)
        out.append({**r, "y": float(flip(adv)), "rand_flip": float(flip(rnd)), **f3,
                    "clean_acc": len(C) / len(adv["gt"])})
    return out


def main():
    P.require_c_freeze()
    sel = json.loads(P.SELECTIONS.read_text())
    eph = json.loads(P.EPHASE_OUT.read_text())
    sec = json.loads(SEC.read_text())
    eps = sel["eps_star"]
    store = Store()
    E = P.images("earthvqa", "E")
    cons = consensus_qids(store, E)
    # majority-class rate of the evaluation yes/no questions on E (identical questions for every target)
    gts = [g for im in E for g in store.eval[(P.TARGETS[0], "earthvqa", im)][("clean", "yesno")]["gt"]]
    major = max(np.mean([g == "Yes" for g in gts]), np.mean([g == "No" for g in gts]))
    weak = sorted(t for t in P.TARGETS if sec["health"][f"earthvqa:{t}"]["clean_acc"]["ci95"][0] <= major)
    rep = {"exploratory": True, "B": B, "seed": SEED, "eps_star": eps, "majority_rate": float(major),
           "targets_not_above_majority": weak, "consensus_min_targets": CONS, "consensus_min_questions": MIN_CONS,
           "consensus_question_share": float(np.mean([len(cons[im]) / len(store.eval[(P.TARGETS[0], "earthvqa", im)][("clean", "yesno")]["gt"]) for im in E])),
           "pairs": {}}
    for key in sel["P1"]:
        attack, rest = key.split(":", 1)
        s, t = rest.split("->")
        d = sel["selections_earthvqa"][key]
        recs, _, _ = pair_table(store, attack, s, t, "earthvqa", E, eps, need_f1=False)
        f1recs, _, _ = pair_table(store, attack, s, t, "earthvqa", E, eps)
        crecs = consensus_recs(store, recs, attack, s, t, eps, cons)
        cf1 = {r["image"] for r in f1recs}
        blk = {"b_star": d["b_star"], "n_consensus_images": len(crecs), "X1": {}, "X2b": {}}
        for fam, v in (("F1", d["F1"]), ("F3", d["F3"]), ("F4", "rand_flip")):
            rr = f1recs if fam == "F1" else recs
            f, b, y = ([r[k] for r in rr] for k in (v, d["b_star"], "y"))
            blk["X1"][fam] = {"partial_rho": with_ci(partial_spearman, f, y, b), "delta_r2": with_ci(delta_r2, f, b, y),
                              "n": len(rr)}
            cr = [r for r in crecs if fam != "F1" or r["image"] in cf1]
            if fam == "F1":   # F1 values live in f1recs
                f1v = {r["image"]: r[v] for r in f1recs}
                cr = [{**r, v: f1v[r["image"]]} for r in cr]
            res = n1_test([r[v] for r in cr], [r[d["b_star"]] for r in cr], [r["y"] for r in cr], DELTA, B, SEED)
            res["mean_flip"] = float(np.mean([r["y"] for r in cr]))
            blk["X2b"][fam] = res
        rep["pairs"][key] = blk
    # summaries
    summ = {}
    for fam in FAMILIES:
        pr = [(k, eph["pairs"][k]["N1"][fam], rep["pairs"][k]) for k in rep["pairs"]]
        summ[fam] = {
            "primary_superior": sum(r["verdict"] == "superior" for _, r, _ in pr),
            "primary_L_gt_0": sum(r["ci95"][0] > 0 for _, r, _ in pr),
            "X1_partial_L_gt_0": sum(x["X1"][fam]["partial_rho"]["ci95"][0] > 0 or x["X1"][fam]["partial_rho"]["ci95"][1] < 0
                                     for _, _, x in pr),
            # Delta R^2 of a nested in-sample OLS is >= 0 by construction, so only its size is reported (no CI count)
            "X1_dr2_median": float(np.median([x["X1"][fam]["delta_r2"]["est"] for _, _, x in pr])),
            "X1_dr2_max": float(max(x["X1"][fam]["delta_r2"]["est"] for _, _, x in pr)),
            "X1_partial_abs_max": float(max(abs(x["X1"][fam]["partial_rho"]["est"]) for _, _, x in pr)),
            "X2a_superior_on_strong_targets": sum(r["verdict"] == "superior" for k, r, _ in pr if k.split("->")[1] not in weak),
            "X2a_n_pairs": sum(k.split("->")[1] not in weak for k, _, _ in pr),
            "X2a_distinct_targets_superior": sorted({k.split("->")[1] for k, r, _ in pr
                                                     if r["verdict"] == "superior" and k.split("->")[1] not in weak}),
            "distinct_targets_superior_all": sorted({k.split("->")[1] for k, r, _ in pr if r["verdict"] == "superior"}),
            "X2b_L_gt_0": sum(x["X2b"][fam]["ci95"][0] > 0 for _, _, x in pr),
            "X2b_U_lt_delta": sum(x["X2b"][fam]["ci95"][1] < DELTA for _, _, x in pr),
        }
    rep["summary"] = summ
    OUT.write_text(json.dumps(rep, indent=1, default=float))
    write_tables(rep, eph)
    print(json.dumps({k: rep[k] for k in ("majority_rate", "targets_not_above_majority", "consensus_question_share")}))
    for fam, v in summ.items():
        print(fam, v)


def write_tables(rep, eph):
    prov = f"% generated by scripts/exploratory_rev1.py from {OUT.relative_to(ROOT)} sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()}\n"
    s = rep["summary"]
    rows = [("Pre-registered N1: superior / $L>0$", lambda f: f"{s[f]['primary_superior']} / {s[f]['primary_L_gt_0']}"),
            ("X1: partial $\\rho_S(f^\\ast,y\\mid b^\\ast)$, CI excludes 0", lambda f: f"{s[f]['X1_partial_L_gt_0']}"),
            ("X1: median / max $\\Delta R^2$", lambda f: f"{s[f]['X1_dr2_median']:.3f} / {s[f]['X1_dr2_max']:.3f}"),
            (f"X2a: superior, targets above majority rate ({s['F1']['X2a_n_pairs']} pairs)",
             lambda f: f"{s[f]['X2a_superior_on_strong_targets']}"),
            ("Distinct targets among superior pairs (all 24 pairs)",
             lambda f: f"{len(s[f]['distinct_targets_superior_all'])}"),
            ("X2b: consensus questions, $L>0$ / $U<\\delta$", lambda f: f"{s[f]['X2b_L_gt_0']} / {s[f]['X2b_U_lt_delta']}")]
    (P.TABLES / "expl_summary.tex").write_text(prov + "\\begin{tabular}{@{}lccc@{}}\n\\toprule\nAnalysis (24 pairs) & F1 & F3 & F4 \\\\\n"
                                               "\\midrule\n" + "\n".join(f"{n} & " + " & ".join(fn(f) for f in FAMILIES) + " \\\\"
                                                                         for n, fn in rows)
                                               + "\n\\bottomrule\n\\end{tabular}\n")
    lines = []
    for k, x in rep["pairs"].items():
        a, rest = k.split(":", 1)
        src, tgt = rest.split("->")
        cells = []
        for f in FAMILIES:
            pr, dr = x["X1"][f]["partial_rho"], x["X1"][f]["delta_r2"]
            cells.append(f"{pr['est']:+.3f} [{pr['ci95'][0]:+.3f}, {pr['ci95'][1]:+.3f}]")
            cells.append(f"{x['X2b'][f]['g']:+.3f} [{x['X2b'][f]['ci95'][0]:+.3f}, {x['X2b'][f]['ci95'][1]:+.3f}]")
        lines.append(f"{a} {SHORT[src]}$\\to${SHORT[tgt]} & {x['n_consensus_images']} & " + " & ".join(cells) + " \\\\")
    head = " & ".join(f"{f} partial $\\rho$ & {f} $g$ (cons.)" for f in FAMILIES)
    # plain tabular: the supplement scales it to the text width with \resizebox
    (P.TABLES / "expl_pairs.tex").write_text(prov + "\\begin{tabular}{@{}lrllllll@{}}\n\\toprule\n"
                                             f"Pair & $n_{{\\mathrm{{cons}}}}$ & {head} \\\\\n\\midrule\n" + "\n".join(lines)
                                             + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
