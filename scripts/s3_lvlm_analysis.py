"""Analyse the S3 end-to-end LVLM probe.

Image-level outcome (frozen before the LVLM probe was run):
  denominator = Yes/No questions of the image the TARGET answers correctly on
                the clean image (valid parse required);
  flip_rate   = fraction of those whose answer under the perturbation is the
                OTHER valid answer (primary);
  invalid_rate reported separately, never counted as success.
Images with fewer than MIN_CORRECT clean-correct questions are excluded and
the exclusion count is reported.
Predictors: source-side only (Gram cache + Train whitening + source baselines
recorded by the feature probe). Bootstrap over images.
Usage: python scripts/s3_lvlm_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from s3_probe_analysis import boot, gram_predictors, partial_spearman, spearman  # noqa: E402

RES = ROOT / "results" / "S3"
MIN_CORRECT = 5
BASELINES = ("src_feat_norm", "grad_l1_featnorm", "pix_std", "laplacian_energy",
             "src_random_drift")


def image_metrics(clean, pert):
    gt, pc, pp = clean["gt"], clean["pred"], pert["pred"]
    C = [i for i in range(len(gt)) if pc[i] == gt[i]]
    if not C:
        return None
    flip = sum(1 for i in C if pp[i] in ("Yes", "No") and pp[i] != gt[i])
    inval = sum(1 for i in C if pp[i] == "INVALID")
    return {"n_correct": len(C), "flip_rate": flip / len(C), "invalid_rate": inval / len(C),
            "clean_acc": len(C) / len(gt)}


def main():
    rows = [json.loads(l) for l in (RES / "lvlm_probe_rows.jsonl").read_text().splitlines()]
    probe = [json.loads(l) for l in (RES / "transfer_probe_rows.jsonl").read_text().splitlines()]
    rng = np.random.default_rng(0)
    by = {}
    for r in rows:
        by[(r["target"], r["source"], r["image"], r["condition"])] = r
    rep = {"min_correct": MIN_CORRECT, "results": {}}
    for tgt, src in sorted({(r["target"], r["source"]) for r in rows}):
        gp = gram_predictors(src) if (ROOT / "data_derived/cache/S3/gram" / src).exists() else {}
        imgs = sorted({r["image"] for r in rows if r["target"] == tgt and r["source"] == src})
        for e in (4, 8):
            recs, excluded = [], 0
            for im in imgs:
                k = lambda c: by.get((tgt, src, im, c))
                if not (k("clean") and k(f"adv{e}") and k(f"rand{e}")):
                    continue
                a = image_metrics(k("clean"), k(f"adv{e}"))
                b = image_metrics(k("clean"), k(f"rand{e}"))
                if a is None or a["n_correct"] < MIN_CORRECT:
                    excluded += 1
                    continue
                pr = next((p for p in probe if p["source"] == src and p["image"] == im
                           and p["eps_8bit"] == e), None)
                if pr is None or (gp and im not in gp):
                    continue
                recs.append({"image": im, "adv": a, "rand": b, "probe": pr,
                             "gram": gp.get(im, {})})
            if len(recs) < 8:
                continue
            y = np.array([r["adv"]["flip_rate"] for r in recs])
            y0 = np.array([r["rand"]["flip_rate"] for r in recs])
            n = len(recs)
            nc = np.array([r["adv"]["n_correct"] for r in recs])
            fa = np.array([r["adv"]["flip_rate"] * r["adv"]["n_correct"] for r in recs])
            f0 = np.array([r["rand"]["flip_rate"] * r["rand"]["n_correct"] for r in recs])
            block = {
                "n_images": n, "n_excluded_lt_min_correct": excluded,
                "median_clean_acc": float(np.median([r["adv"]["clean_acc"] for r in recs])),
                "pooled_flip_adv": float(fa.sum() / nc.sum()),
                "pooled_flip_adv_ci95": boot(lambda i: fa[i].sum() / nc[i].sum(), n, rng),
                "pooled_flip_rand": float(f0.sum() / nc.sum()),
                "pooled_flip_rand_ci95": boot(lambda i: f0[i].sum() / nc[i].sum(), n, rng),
                "pooled_invalid_adv": float(sum(r["adv"]["invalid_rate"] * r["adv"]["n_correct"]
                                                for r in recs) / nc.sum()),
                "spearman_flip_vs_clean_acc": spearman(y, [r["adv"]["clean_acc"] for r in recs]),
                "predictors": {},
            }
            preds = {k: np.array([r["probe"][k] for r in recs]) for k in BASELINES}
            preds["feature_level_target_drift (uses attack)"] = np.array(
                [r["probe"][next(kk for kk in r["probe"] if kk.startswith("tgt_tok_cos_drift__"))]
                 for r in recs])
            if gp:
                for k in next(iter(gp.values())):
                    preds[k] = np.array([r["gram"][k] for r in recs])
            for k, x in preds.items():
                block["predictors"][k] = {
                    "spearman": spearman(x, y),
                    "ci95": boot(lambda i: spearman(x[i], y[i]), n, rng),
                    "partial_given_rand_flip": partial_spearman(x, y, y0),
                }
            rep["results"][f"{tgt}<-{src}@{e}/255"] = block
    out = RES / "lvlm_probe_analysis.json"
    out.write_text(json.dumps(rep, indent=2))
    for k, b in rep["results"].items():
        print(f"\n=== {k} n={b['n_images']} (excluded {b['n_excluded_lt_min_correct']}) "
              f"clean acc med={b['median_clean_acc']:.3f}")
        print(f"   pooled flip adv={b['pooled_flip_adv']:.3f} CI{[round(v,3) for v in b['pooled_flip_adv_ci95']]} "
              f"rand={b['pooled_flip_rand']:.3f} CI{[round(v,3) for v in b['pooled_flip_rand_ci95']]} "
              f"invalid adv={b['pooled_invalid_adv']:.3f}")
        for p, v in b["predictors"].items():
            print(f"   {p:42s} rho={v['spearman']:+.3f} CI[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] "
                  f"partial={v['partial_given_rand_flip']:+.3f}")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
