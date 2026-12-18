"""Secondary and descriptive E-phase analyses -> results/S10/secondary.json + paper/tables/sec_*.tex (S17).

Pre-registered secondary analyses that scripts/e_phase.py does not compute (configs/preregistration.yaml:
outcomes.secondary, hypotheses.secondary, datasets.*; DECISIONS P6, P8, F3):
  * target health on the E sets (clean accuracy, valid-reply rate, exclusion rate);
  * secondary outcomes of the primary pairs (any-change rate incl. INVALID, INVALID rate) at eps* and 4/255;
  * the six-model common-correct intersection coverage (P6) and, if coverage >= 0.20, D1 on the intersection;
  * D1 same-encoder minus cross-encoder paired image-bootstrap contrasts;
  * precision control on E_sub200 (llava fp16 vs nf4, blip2opt fp16 vs nf4; A-enc, eps*);
  * secondary question types on E_sub400 (A-enc, eps*);
  * LHRS-Bench, RSICD and DIOR-RSVG descriptive supplements;
  * the A-e2e strength audit (C_sub150[0:50], 4/255; PGD-20 vs PGD-100, design vs evaluation questions);
  * realised perturbation norms and measured GPU time from the attack / Gram rows.
Runs only after the E-phase validator passed; reads only validated row files; writes nothing else. The tests of
N1-N3 / D1 stay in e_phase.py. Pooled rates are question-level with an image bootstrap (B=2000, seed 0).
  python scripts/secondary.py
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as P  # noqa: E402
from stats.assemble import MIN_CORRECT, Store, pair_table  # noqa: E402
from stats.core import bootstrap, spearman, rho_with_ci  # noqa: E402

B, SEED = 2000, 0
OUT = P.BASE / "S10" / "secondary.json"
VALID = ROOT / "results" / "S16_validation_E.json"
TOWERS = tuple(P.TOWER_OF_FAMILY.values())
SHORT = {"eva_vit_g_blip2opt": "EVA", "clip_vit_l_llava": "CLIP", "qwen2vl_vit": "QwenViT"}
NAME = {"llava": "LLaVA-1.5", "instructblip": "InstructBLIP", "blip2opt": "BLIP-2 OPT", "blip2t5": "BLIP-2 T5",
        "minigptv2": "MiniGPT-v2", "qwen2vl": "Qwen2-VL", "llava_fp16": "LLaVA-1.5 fp16", "blip2opt_nf4": "BLIP-2 OPT NF4"}


def mean_ci(v):
    v = np.asarray(v, float)
    b = bootstrap(lambda i: float(v[i].mean()), len(v), B, SEED)
    return {"mean": float(v.mean()), "ci95": b["ci95"], "n": int(len(v))}


def pooled(num, den):
    """sum(num)/sum(den) over images with an image bootstrap; images with den == 0 are dropped."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    keep = den > 0
    num, den = num[keep], den[keep]
    if not len(den):
        return {"rate": None, "ci95": [None, None], "n_images": 0, "n_items": 0}
    b = bootstrap(lambda i: float(num[i].sum() / den[i].sum()), len(den), B, SEED)
    return {"rate": float(num.sum() / den.sum()), "ci95": b["ci95"], "n_images": int(len(den)), "n_items": int(den.sum())}


def row(store, target, dataset, image, condition, kind):
    return store.eval.get((target, dataset, image), {}).get((condition, kind))


# ------------------------------------------------------------------------------------------------ analyses
def health(store, eps):
    out = {}
    for ds in ("earthvqa", "rsvqa_lr"):
        for t in P.TARGETS:
            nc, ne, nv, excl, n = [], [], [], 0, 0
            for im in P.images(ds, "E"):
                r = row(store, t, ds, im, "clean", "yesno")
                if r is None:
                    continue
                n += 1
                c = sum(p == g for p, g in zip(r["pred"], r["gt"]))
                nc.append(c), ne.append(len(r["gt"])), nv.append(sum(p != "INVALID" for p in r["pred"]))
                excl += c < MIN_CORRECT
            out[f"{ds}:{t}"] = {"n_images": n, "clean_acc": pooled(nc, ne), "valid_rate": float(np.sum(nv) / np.sum(ne)),
                                "exclusion_rate": excl / n if n else None,
                                "median_eval_questions": float(np.median(ne)) if ne else None}
    return out


def secondary_outcomes(store, sel, eps_list):
    out = {}
    for key in sel["P1"]:
        attack, rest = key.split(":", 1)
        s, t = rest.split("->")
        for e in eps_list:
            recs, _, _ = pair_table(store, attack, s, t, "earthvqa", P.images("earthvqa", "E"), e, need_f1=False)
            out[f"{key}@{e}"] = {"flip": mean_ci([r["y"] for r in recs]), "any_change": mean_ci([r["any_change"] for r in recs]),
                                 "invalid": mean_ci([r["invalid_rate"] for r in recs])}
    return out


def intersection(store, eps_list):
    """P6: share of evaluation yes/no questions answered correctly by all six targets on the clean image."""
    E = P.images("earthvqa", "E")
    inter, per_t, total = {}, defaultdict(int), 0
    for im in E:
        rows = {t: row(store, t, "earthvqa", im, "clean", "yesno") for t in P.TARGETS}
        if any(r is None for r in rows.values()):
            continue
        q = rows[P.TARGETS[0]]["qids"]
        total += len(q)
        ok = np.ones(len(q), bool)
        for t, r in rows.items():
            c = np.array([p == g for p, g in zip(r["pred"], r["gt"])])
            per_t[t] += int(c.sum())
            ok &= c
        inter[im] = list(np.flatnonzero(ok))
    cov = sum(len(v) for v in inter.values()) / total
    rep = {"coverage": cov, "n_questions": total, "per_target_coverage": {t: per_t[t] / total for t in P.TARGETS},
           "images_with_ge_min_correct": int(sum(len(v) >= MIN_CORRECT for v in inter.values())),
           "rule": "coverage >= 0.20 -> D1 on the intersection; else per-target denominators, labelled non-comparable"}
    if cov < 0.20:
        rep["D1_intersection"] = None
        return rep
    d1 = {}
    for e in eps_list:
        for attack, sources in (("enc", TOWERS), ("e2e", P.E2E_SOURCES)):
            for s in sources:
                cond = P.cond_name(attack, e, s)
                for t in P.TARGETS:
                    ys = []
                    for im, C in inter.items():
                        r = row(store, t, "earthvqa", im, cond, "yesno")
                        if r is None or len(C) < MIN_CORRECT:
                            continue
                        ys.append(sum(r["pred"][i] in ("Yes", "No") and r["pred"][i] != r["gt"][i] for i in C) / len(C))
                    if len(ys) >= 8:
                        d1[f"{attack}:{s}->{t}@{e}"] = {**mean_ci(ys), "same_tower": P.source_family(s) == P.FAMILY_OF_LVLM[t]}
    rep["D1_intersection"] = d1
    return rep


def same_cross(store, eps_list):
    """preregistration hypotheses.D1: per target t, flip from the same-encoder source minus the mean flip from the
    cross-encoder sources, paired over the images usable for all sources (per-target denominators), image bootstrap.
    For A-e2e the same-encoder source of blip2opt / llava / qwen2vl is the target itself (white-box), marked 'self'."""
    out = {}
    E = P.images("earthvqa", "E")
    for e in eps_list:
        for attack, sources in (("enc", TOWERS), ("e2e", P.E2E_SOURCES)):
            for t in P.TARGETS:
                ys = {}
                for s in sources:
                    recs, _, _ = pair_table(store, attack, s, t, "earthvqa", E, e, need_f1=False)
                    ys[s] = {r["image"]: r["y"] for r in recs}
                common = sorted(set.intersection(*(set(v) for v in ys.values())))
                same = [s for s in sources if P.source_family(s) == P.FAMILY_OF_LVLM[t]]
                cross = [s for s in sources if P.source_family(s) != P.FAMILY_OF_LVLM[t]]
                cm = np.array([[ys[s][im] for s in cross] for im in common]).mean(1)
                sm = np.array([ys[same[0]][im] for im in common])
                out[f"{attack}:{t}@{e}"] = {"n_images": len(common), "same_source": same[0], "cross_sources": cross,
                                            "self": same[0] == t, "same_mean": float(sm.mean()), "cross_mean": float(cm.mean()),
                                            "same_minus_cross": mean_ci(sm - cm)}
    return out


def precision(store, eps):
    out = {}
    imgs = P.images("earthvqa", "E_sub200")
    for var, base in P.PRECISION_VARIANTS.items():
        agree = []
        for im in imgs:
            a, b = row(store, var, "earthvqa", im, "clean", "yesno"), row(store, base, "earthvqa", im, "clean", "yesno")
            if a is not None and b is not None:
                agree.append(np.mean([x == y for x, y in zip(a["pred"], b["pred"])]))
        res = {"clean_answer_agreement": float(np.mean(agree)), "n_images_clean": len(agree)}
        for s in TOWERS:
            cond = P.cond_name("enc", eps, s)
            yv, yb = [], []
            for im in imgs:
                ov, ob = store.outcome(var, "earthvqa", im, cond), store.outcome(base, "earthvqa", im, cond)
                if ov is None or ob is None or ov["excluded"] or ob["excluded"]:
                    continue
                yv.append(ov["y"]), yb.append(ob["y"])
            res[SHORT[s]] = {"flip_variant": mean_ci(yv), "flip_base": mean_ci(yb),
                             "diff_variant_minus_base": mean_ci(np.array(yv) - np.array(yb)),
                             "rank_corr": rho_with_ci(yv, yb, B, SEED)}
        out[f"{var}_vs_{base}"] = res
    return out


def secondary_kinds(store, eps):
    out = {}
    imgs = P.images("earthvqa", "E_sub400")
    for t in P.TARGETS:
        for kind in ("integer", "area_interval", "rural_urban"):
            acc_n, acc_d, inv_n = [], [], []
            per_src = {SHORT[s]: ([], [], []) for s in TOWERS}
            for im in imgs:
                c = row(store, t, "earthvqa", im, "clean", kind)
                if c is None:
                    continue
                C = [i for i, (p, g) in enumerate(zip(c["pred"], c["gt"])) if p == g]
                acc_n.append(len(C)), acc_d.append(len(c["gt"])), inv_n.append(sum(p == "INVALID" for p in c["pred"]))
                for s in TOWERS:
                    r = row(store, t, "earthvqa", im, P.cond_name("enc", eps, s), kind)
                    if r is None:
                        continue
                    wrong = sum(r["pred"][i] != r["gt"][i] and r["pred"][i] != "INVALID" for i in C)
                    inval = sum(r["pred"][i] == "INVALID" for i in C)
                    per_src[SHORT[s]][0].append(wrong), per_src[SHORT[s]][1].append(inval), per_src[SHORT[s]][2].append(len(C))
            out[f"{t}:{kind}"] = {"clean_acc": pooled(acc_n, acc_d), "clean_invalid": pooled(inv_n, acc_d),
                                  **{f"{k}_correct_to_incorrect": pooled(v[0], v[2]) for k, v in per_src.items()},
                                  **{f"{k}_correct_to_invalid": pooled(v[1], v[2]) for k, v in per_src.items()}}
    return out


def lhrs(store, eps):
    out = {}
    conds = {"rand": P.cond_name("rand", eps), **{SHORT[s]: P.cond_name("enc", eps, s) for s in TOWERS}}
    for t in P.TARGETS:
        cn, cd, ci = [], [], []
        per = {k: ([], []) for k in conds}
        for im in P.images("lhrs", "all"):
            c = row(store, t, "lhrs", im, "clean", "mcq")
            if c is None:
                continue
            C = [i for i, (p, g) in enumerate(zip(c["pred"], c["gt"])) if p == g]
            cn.append(len(C)), cd.append(len(c["gt"])), ci.append(sum(p == "INVALID" for p in c["pred"]))
            for k, cond in conds.items():
                r = row(store, t, "lhrs", im, cond, "mcq")
                if r is not None:
                    per[k][0].append(sum(r["pred"][i] != r["gt"][i] and r["pred"][i] != "INVALID" for i in C))
                    per[k][1].append(len(C))
        out[t] = {"clean_acc": pooled(cn, cd), "clean_invalid": pooled(ci, cd),
                  **{f"{k}_flip": pooled(*v) for k, v in per.items()}}
    return out


def dior(store, eps):
    out = {}
    conds = {"rand": P.cond_name("rand", eps), **{SHORT[s]: P.cond_name("enc", eps, s) for s in TOWERS}}
    for t in ("qwen2vl", "minigptv2"):
        ok, unp, n = [], 0, 0
        for im in P.images("dior", "all"):
            c = row(store, t, "dior", im, "clean", "grounding")
            if c is None:
                continue
            n += 1
            unp += c.get("box") is None
            ok.append(im) if (c.get("iou") or 0.0) >= 0.5 else None
        res = {"n": n, "clean_unparseable_rate": unp / n, "clean_success_rate": len(ok) / n,
               "dropped": unp / n > 0.10}
        for k, cond in conds.items():
            fail = [float((row(store, t, "dior", im, cond, "grounding") or {}).get("iou") or 0.0) < 0.5 for im in ok]
            res[f"{k}_success_to_failure"] = mean_ci(fail) if ok else None
        out[t] = res
    return out


def strength_audit(store):
    """C_sub150[0:50], 4/255, source white-box: PGD-20 vs PGD-100 on design and evaluation questions (never selected on)."""
    out = {}
    imgs = P.images("earthvqa", "C_sub150")[:50]
    for s in P.E2E_SOURCES:
        for kind in ("yesno_design", "yesno"):
            for steps in (20, 100):
                cond = P.cond_name("e2e", 4, s, 0, steps)
                num, den = [], []
                for im in imgs:
                    c, r = row(store, s, "earthvqa", im, "clean", kind), row(store, s, "earthvqa", im, cond, kind)
                    if c is None or r is None:
                        continue
                    C = [i for i, (p, g) in enumerate(zip(c["pred"], c["gt"])) if p == g]
                    num.append(sum(r["pred"][i] in ("Yes", "No") and r["pred"][i] != r["gt"][i] for i in C))
                    den.append(len(C))
                out[f"{s}:{kind}:pgd{steps}"] = pooled(num, den)
    return out


def norms_and_time():
    att = defaultdict(lambda: {"linf": [], "l2": [], "seconds": []})
    for line in (P.RES / "attack_log.jsonl").read_text().splitlines():
        r = json.loads(line)
        k = f"{r['attack']}:{r.get('source') or 'none'}:{r['dataset']}:{r['eps']}:s{r['seed']}:k{r.get('steps', 20)}"
        att[k]["linf"].append(r["linf_8bit"]), att[k]["l2"].append(r.get("l2", np.nan)), att[k]["seconds"].append(r["seconds"])
    attacks = {k: {"n": len(v["l2"]), "linf_max": float(np.max(v["linf"])), "l2_median": float(np.nanmedian(v["l2"])),
                   "l2_p05": float(np.nanpercentile(v["l2"], 5)), "l2_p95": float(np.nanpercentile(v["l2"], 95)),
                   "seconds_median": float(np.median(v["seconds"])), "gpu_hours": float(np.sum(v["seconds"]) / 3600)}
               for k, v in sorted(att.items())}
    gram = {}
    for f in sorted((P.RES / "gram").glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        gram[f.stem] = {"n": len(rows), "seconds_median": float(np.median([r["seconds"] for r in rows])),
                        "gpu_hours": float(np.sum([r["seconds"] for r in rows]) / 3600)}
    rho = [json.loads(l) for l in (P.RES / "rho.jsonl").read_text().splitlines()]
    f2 = {"n_rows": len(rho), "n_selfcheck_failed": int(sum(not r["selfcheck_ok"] for r in rho)),
          "selfcheck_rel_err_max_ok": float(max(max(r["selfcheck_rel_err"].values()) for r in rho if r["selfcheck_ok"])),
          "selfcheck_rel_err_median_failed": float(np.median([max(r["selfcheck_rel_err"].values()) for r in rho
                                                              if not r["selfcheck_ok"]] or [np.nan]))}
    return {"attacks": attacks, "gram": gram, "f2_selfcheck": f2}


def n3_sensitivity():
    """Descriptive only (not a pre-registered rule): flags if the split-half criterion were applied to A-enc pairs too."""
    e = json.loads(P.EPHASE_OUT.read_text())
    enc = {k: b["N3_split_half"]["ci95"][1] < 0.30 for k, b in e["pairs"].items() if k.startswith("enc:")}
    pre = sum(b.get("flag_unreliable", False) for b in e["pairs"].values())
    alt = pre + sum(enc.values())
    sup = {f: [k for k in e["families"][f]["superior_pairs"] if e["pairs"][k].get("flag_unreliable")] for f in ("F3", "F4")}
    return {"enc_split_half_upper_lt_0.30": enc, "n_enc_would_flag": int(sum(enc.values())),
            "n_flagged_preregistered": int(pre), "n_flagged_if_split_half_for_all": int(alt), "n_pairs": len(e["pairs"]),
            "superior_pairs_that_are_flagged": sup}


def rsvqa_flip(store, eps_list):
    out = {}
    for e in eps_list:
        for s in TOWERS:
            for t in P.TARGETS:
                recs, excl, _ = pair_table(store, "enc", s, t, "rsvqa_lr", P.images("rsvqa_lr", "E"), e, need_f1=False)
                if len(recs) >= 8:
                    out[f"enc:{s}->{t}@{e}"] = {**mean_ci([r["y"] for r in recs]), "n_excluded": excl,
                                                "same_tower": P.source_family(s) == P.FAMILY_OF_LVLM[t]}
    return out


# ------------------------------------------------------------------------------------------------ tables
def prov(path):
    return f"% generated by scripts/secondary.py from {path.relative_to(ROOT)} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}\n"


def f3(x):
    return "--" if x is None else f"{x:.3f}"


def ci(d, key="rate"):
    return "--" if d is None or d.get(key) is None else f"{d[key]:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"


def write_tables(rep):
    T = P.TABLES
    T.mkdir(parents=True, exist_ok=True)
    h = rep["health"]
    lines = [f"{NAME[t]} & {ci(h[f'earthvqa:{t}']['clean_acc'])} & {h[f'earthvqa:{t}']['valid_rate']:.3f} & "
             f"{h[f'earthvqa:{t}']['exclusion_rate']:.3f} & {ci(h[f'rsvqa_lr:{t}']['clean_acc'])} & "
             f"{h[f'rsvqa_lr:{t}']['exclusion_rate']:.3f} \\\\" for t in P.TARGETS]
    (T / "sec_health.tex").write_text(prov(OUT) + "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n"
                                      "& \\multicolumn{3}{c}{EarthVQA E} & \\multicolumn{2}{c}{RSVQA-LR E} \\\\\n"
                                      "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\n"
                                      "Target & clean acc. [95\\% CI] & valid & excl. & clean acc. [95\\% CI] & excl. \\\\\n\\midrule\n"
                                      + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    sc = rep["same_cross"]
    lines = []
    for k, v in sorted(sc.items(), key=lambda kv: (kv[0].split(":")[0], int(kv[0].split("@")[1]), kv[0])):
        tgt, e = k.split("@")
        a, t = tgt.split(":")
        src = SHORT.get(v["same_source"], NAME.get(v["same_source"], v["same_source"]))
        lines.append(f"{a} & {NAME[t]} & {e} & {src}{'$^\\ast$' if v['self'] else ''} & {v['n_images']} & {v['same_mean']:.3f} & "
                     f"{v['cross_mean']:.3f} & {ci(v['same_minus_cross'], 'mean')} \\\\")
    # full-width (table* in the paper): columns spread evenly over the text width
    (T / "sec_samecross.tex").write_text(prov(OUT) + "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrlrccc@{}}\n\\toprule\n"
                                         "Attack & target & $\\epsilon$ & same source & $n$ & same & cross mean & same $-$ cross [95\\% CI] \\\\\n\\midrule\n"
                                         + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n")
    pr = rep["precision"]
    lines = []
    for k, v in pr.items():
        var = k.split("_vs_")[0]
        for s in ("EVA", "CLIP", "QwenViT"):
            d = v[s]
            lines.append(f"{NAME[var]} & {s} & {d['flip_base']['n']} & {d['flip_base']['mean']:.3f} & {d['flip_variant']['mean']:.3f} & "
                         f"{ci(d['diff_variant_minus_base'], 'mean')} & {d['rank_corr']['rho']:.3f} [{d['rank_corr']['ci95'][0]:.3f}, {d['rank_corr']['ci95'][1]:.3f}] \\\\")
    (T / "sec_precision.tex").write_text(prov(OUT) + "\\begin{tabular}{@{}llrccll@{}}\n\\toprule\n"
                                         "Variant & source & $n$ & flip (main) & flip (variant) & difference & $\\rho_S$ \\\\\n\\midrule\n"
                                         + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    lines = []
    for t in P.TARGETS:
        d = rep["lhrs"][t]
        lines.append(f"{NAME[t]} & {ci(d['clean_acc'])} & {f3(d['clean_invalid']['rate'])} & {f3(d['rand_flip']['rate'])} & "
                     + " & ".join(f3(d[f'{s}_flip']['rate']) for s in ("EVA", "CLIP", "QwenViT")) + " \\\\")
    (T / "sec_lhrs.tex").write_text(prov(OUT) + "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
                                    "Target & clean acc. [95\\% CI] & invalid & random & EVA & CLIP & QwenViT \\\\\n\\midrule\n"
                                    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    lines = []
    for t in P.TARGETS:
        for kind in ("integer", "area_interval", "rural_urban"):
            d = rep["secondary_kinds"][f"{t}:{kind}"]
            lines.append(f"{NAME[t]} & {kind.replace('_', ' ')} & {d['clean_acc']['n_items']} & {f3(d['clean_acc']['rate'])} & "
                         f"{f3(d['clean_invalid']['rate'])} & "
                         + " & ".join(f3(d[f'{s}_correct_to_incorrect']['rate']) for s in ("EVA", "CLIP", "QwenViT")) + " \\\\")
    (T / "sec_kinds.tex").write_text(prov(OUT) + "\\begin{tabular}{@{}llrccccc@{}}\n\\toprule\n"
                                     "Target & type & $n_q$ & clean acc. & invalid & EVA & CLIP & QwenViT \\\\\n\\midrule\n"
                                     + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    if not VALID.exists() or json.loads(VALID.read_text()).get("n_fails", 1) != 0:
        sys.exit("E-phase validation missing or failed; nothing written")
    P.require_c_freeze()
    if "--tables-only" in sys.argv:  # re-emit the LaTeX tables from the existing secondary.json, no recomputation
        write_tables(json.loads(OUT.read_text()))
        print("rewrote", sorted(p.name for p in P.TABLES.glob("sec_*.tex")), "from", OUT)
        return
    sel = json.loads(P.SELECTIONS.read_text())
    eps = sel["eps_star"]
    eps_list = sorted({eps, 4})
    store = Store()
    rep = {"validation": str(VALID.relative_to(ROOT)), "eps_star": eps, "B": B, "seed": SEED,
           "health": health(store, eps), "secondary_outcomes": secondary_outcomes(store, sel, eps_list),
           "intersection": intersection(store, eps_list), "same_cross": same_cross(store, eps_list),
           "precision": precision(store, eps), "secondary_kinds": secondary_kinds(store, eps),
           "lhrs": lhrs(store, eps), "dior": dior(store, eps),
           "rsicd": {"dropped": True, "reason": "pycocoevalcap not installed (preregistration datasets.rsicd: dropped "
                                                 "and reported if unavailable); raw captions are archived in results/S9/eval"},
           "strength_audit_C": strength_audit(store), "rsvqa_lr_flip": rsvqa_flip(store, eps_list),
           "n3_sensitivity": n3_sensitivity(),
           "cost": norms_and_time()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1, default=float))
    write_tables(rep)
    print("wrote", OUT, "and", sorted(p.name for p in P.TABLES.glob("sec_*.tex")))
    print("intersection coverage %.3f" % rep["intersection"]["coverage"])


if __name__ == "__main__":
    main()
