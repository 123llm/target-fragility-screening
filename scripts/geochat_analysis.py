"""Exploratory remote-sensing target GeoChat-7B: analysis (NOT pre-registered; DECISIONS F20).

The pre-registered rules are applied to a target that was not in the protocol:
  * target health on C and E (pooled clean accuracy vs. the majority rate, valid-reply rate, exclusion rate);
  * for the four cross-encoder pairs (A-enc EVA/QwenViT -> GeoChat on C; A-e2e BLIP-2 OPT/Qwen2-VL -> GeoChat on
    C_sub150) b*, the F3 variant and the F1 variant are selected on calibration images with the C-phase function
    (scripts/c_phase.select), then g and its 95% image-bootstrap CI are computed on E with stats.core.n1_test
    (B=2000, seed 0); verdicts before any multiplicity correction (L>0 / U<delta / otherwise);
  * the exploratory partial correlation rho_S(f*, y | b*) of scripts/exploratory_rev1.py;
  * D1: mean flip rate of all six sources -> GeoChat on E with CIs, and the paired same-minus-cross contrasts
    (A-enc: CLIP vs EVA/QwenViT; A-e2e: LLaVA vs BLIP-2 OPT/Qwen2-VL), next to the LLaVA values.
N2 is not computed: the stored target-drift features are those of the 336-px CLIP tower, not GeoChat's 504-px tower.
GeoChat rows are merged into the in-memory row store only; no pre-registered file is read for writing.
Writes results/S11_geochat/analysis.json and paper/tables/sec_geochat.tex.
  python scripts/geochat_analysis.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pipeline as P  # noqa: E402
from c_phase import select  # noqa: E402
from exploratory_rev1 import with_ci  # noqa: E402
from stats.assemble import F1_VARIANTS, Store, _rows, pair_table  # noqa: E402
from stats.core import bootstrap, n1_test, partial_spearman, spearman  # noqa: E402

B, SEED, DELTA, EPS = 2000, 0, 0.10, 16
G = ROOT / "results" / "S11_geochat"
OUT = G / "analysis.json"
T = "geochat"
SRC = {"enc": list(P.TOWER_OF_FAMILY.values()), "e2e": list(P.E2E_SOURCES)}
SHORT = {"eva_vit_g_blip2opt": "EVA", "clip_vit_l_llava": "CLIP", "qwen2vl_vit": "QwenViT", "blip2opt": "BLIP-2 OPT",
         "llava": "LLaVA", "qwen2vl": "Qwen2-VL"}


def mean_ci(v):
    v = np.asarray(v, float)
    b = bootstrap(lambda i: float(v[i].mean()), len(v), B, SEED)
    return {"mean": float(v.mean()), "ci95": b["ci95"], "n": int(len(v))}


def health(store, imgs):
    n = c = val = ex = 0
    gts = []
    for im in imgs:
        cc = store.clean_correct(T, "earthvqa", im)
        if cc is None:
            continue
        n += cc["n_eval"]
        c += len(cc["C"])
        val += cc["valid"]
        ex += len(cc["C"]) < 5
        gts += cc["row"]["gt"]
    return {"n_images": len(imgs), "clean_acc": c / n, "valid_rate": val / n, "exclusion_rate": ex / len(imgs),
            "majority_rate": max(np.mean([g == "Yes" for g in gts]), np.mean([g == "No" for g in gts]))}


def main():
    P.require_c_freeze()
    P.FAMILY_OF_LVLM[T] = "CLIP-L/14-336"      # in memory only: GeoChat runs a CLIP-L/14 tower
    store = Store()
    for r in _rows(G / "eval" / "geochat.jsonl"):
        store.eval[(r["target"], r["dataset"], r["image"])][(r["condition"], r["kind"])] = r
    for r in _rows(G / "margin" / "geochat.jsonl"):
        store.margin[(r["target"], r["dataset"], r["image"])] = r
    C, C150, E = (P.images("earthvqa", s) for s in ("C", "C_sub150", "E"))
    eph = json.loads(P.EPHASE_OUT.read_text())
    rep = {"exploratory": True, "eps": EPS, "B": B, "seed": SEED,
           "health": {"C": health(store, C), "E": health(store, E)}, "pairs": {}, "D1": {}, "contrast": {}}
    for attack in ("enc", "e2e"):
        for s in SRC[attack]:
            cross = P.source_family(s) != P.FAMILY_OF_LVLM[T]
            recs_E, excl, miss = pair_table(store, attack, s, T, "earthvqa", E, EPS, need_f1=False)
            y = [r["y"] for r in recs_E]
            rep["D1"][f"{attack}:{s}"] = {**mean_ci(y), "same_encoder": not cross, "n_excluded": excl, "n_missing": miss,
                                          "llava_value": eph["D1"].get(f"{attack}:{s}->llava@{EPS}", {}).get("mean_flip")}
            if not cross:
                continue
            recs_C, _, _ = pair_table(store, attack, s, T, "earthvqa", C if attack == "enc" else C150, EPS, need_f1=False)
            d = select(recs_C)
            tower = P.TOWER_OF_FAMILY[P.source_family(s)]
            f1c = [r for r in recs_C if r["image"] in set(C150)]
            y1 = [r["y"] for r in f1c]
            f1v = {k: spearman([store.f1(tower, "earthvqa", r["image"])[k] for r in f1c], y1) for k in F1_VARIANTS}
            d["F1"] = max(f1v, key=lambda k: abs(np.nan_to_num(f1v[k])))
            f1E, _, _ = pair_table(store, attack, s, T, "earthvqa", E, EPS)
            blk = {"b_star": d["b_star"], "variants": {"F1": d["F1"], "F3": d["F3"], "F4": "rand_flip"},
                   "n_C": len(recs_C), "n_E": len(recs_E), "mean_flip_E": float(np.mean(y)), "N1": {}, "partial": {}}
            for fam, v in blk["variants"].items():
                rr = f1E if fam == "F1" else recs_E
                f, b, yy = ([r[k] for r in rr] for k in (v, d["b_star"], "y"))
                res = n1_test(f, b, yy, DELTA, B, SEED)
                res["verdict_before_holm"] = ("no_increment" if res["ci95"][1] < DELTA else
                                              "superior_candidate" if res["ci95"][0] > 0 else "inconclusive")
                blk["N1"][fam] = res
                blk["partial"][fam] = with_ci(partial_spearman, f, yy, b)
            rep["pairs"][f"{attack}:{s}->{T}"] = blk
    # paired same-minus-cross contrasts over images usable for all three sources of an attack family
    for attack, same in (("enc", "clip_vit_l_llava"), ("e2e", "llava")):
        ys = {}
        for s in SRC[attack]:
            recs, _, _ = pair_table(store, attack, s, T, "earthvqa", E, EPS, need_f1=False)
            ys[s] = {r["image"]: r["y"] for r in recs}
        common = sorted(set.intersection(*(set(v) for v in ys.values())))
        cross = [s for s in SRC[attack] if s != same]
        diff = [ys[same][i] - np.mean([ys[c][i] for c in cross]) for i in common]
        rep["contrast"][attack] = {**mean_ci(diff), "same_source": same}
    OUT.write_text(json.dumps(rep, indent=1, default=float))
    write_table(rep)
    print(json.dumps(rep["health"], default=float))
    for k, v in rep["pairs"].items():
        print(k, {f: (round(r["g"], 3), [round(x, 3) for x in r["ci95"]], r["verdict_before_holm"]) for f, r in v["N1"].items()})
    print({k: round(v["mean"], 3) for k, v in rep["D1"].items()}, {k: round(v["mean"], 3) for k, v in rep["contrast"].items()})


def write_table(rep):
    prov = f"% generated by scripts/geochat_analysis.py from {OUT.relative_to(ROOT)} sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()}\n"
    V = {"no_increment": "N", "inconclusive": "I", "superior_candidate": "S$'$"}
    lines = []
    for k, v in rep["pairs"].items():
        a, rest = k.split(":", 1)
        s = rest.split("->")[0]
        # two decimals and family labels keep the table legible at single-column width (n = 994 is in the caption)
        cells = [f"{r['g']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] {V[r['verdict_before_holm']]}"
                 for r in v["N1"].values()]
        lines.append(f"{a} {SHORT[s]} & {v['mean_flip_E']:.3f} & " + " & ".join(cells) + " \\\\")
    (P.TABLES / "sec_geochat.tex").write_text(prov + "\\begin{tabular}{@{}lrlll@{}}\n\\toprule\nSource & flip & "
                                              "F1 $g$ & F3 $g$ & F4 $g$ \\\\\n\\midrule\n"
                                              + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
