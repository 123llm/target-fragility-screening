"""Analyse the grey-box direction-coupling audit (results/S3/rho_rows.jsonl).

Outcomes per source->target direction s->t and eps:
  feature : tgt_tok_cos_drift__t of the s-crafted PGD (transfer_probe_rows);
  lvlm    : flip rate of the LVLM whose vision tower is t, attacked from s
            (llava <- eva, blip2opt <- clip), same definition as s3_lvlm_analysis.
Predictors: rho_k, rho_1, c1, c1_rel (grey-box: they use the target Jacobian).
Each is compared with the strongest trivial source-side baseline (paired
bootstrap of |rho| difference). Magnitude check: rho_k vs the random-subspace
value k/d, and c1_rel vs the random-direction expectation ||J_T||_F/(sigma_T1 sqrt d).
Usage: python scripts/s3_rho_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from estimators.jacobian_gram import spectral_summary  # noqa: E402
from s3_lvlm_analysis import MIN_CORRECT, image_metrics  # noqa: E402
from s3_probe_analysis import boot, partial_spearman, spearman  # noqa: E402

RES = ROOT / "results" / "S3"
GRAM = ROOT / "data_derived" / "cache" / "S3" / "gram"
LVLM_OF = {"clip_vit_l_llava": "llava", "eva_vit_g_blip2opt": "blip2opt"}
TRIVIAL = ("src_feat_norm", "grad_l1_featnorm", "pix_std", "laplacian_energy", "src_random_drift")
RHO_KEYS = ("rho_k", "rho_1", "c1", "c1_rel")


def assess(preds, y, y0, rng):
    n = len(y)
    out = {}
    for k, x in preds.items():
        out[k] = {"spearman": spearman(x, y), "ci95": boot(lambda i: spearman(x[i], y[i]), n, rng),
                  "partial_given_random": partial_spearman(x, y, y0)}
    best = max(TRIVIAL, key=lambda k: abs(spearman(preds[k], y)))
    for k in RHO_KEYS:
        xk, xb = preds[k], preds[best]
        diff = lambda i: abs(spearman(xk[i], y[i])) - abs(spearman(xb[i], y[i]))
        out[k]["minus_best_trivial"] = {"best_trivial": best, "abs_rho_diff": diff(np.arange(n)),
                                        "ci95": boot(diff, n, rng)}
    return out


def main():
    rows = {json.loads(l)["image"]: json.loads(l)
            for l in (RES / "rho_rows.jsonl").read_text().splitlines()}
    probe = [json.loads(l) for l in (RES / "transfer_probe_rows.jsonl").read_text().splitlines()]
    lv = {}
    for l in (RES / "lvlm_probe_rows.jsonl").read_text().splitlines():
        r = json.loads(l)
        lv[(r["target"], r["source"], r["image"], r["condition"])] = r
    rng = np.random.default_rng(0)
    imgs = sorted(rows)
    any_row = rows[imgs[0]]
    d, k = any_row["d"], any_row["k"]
    frob_rel = {}
    for t in LVLM_OF:
        v = []
        for im in imgs:
            s = spectral_summary(torch.load(GRAM / t / im.replace(".png", ".pt"))["G"].double())
            v.append(s["frobenius"] / s["sigma_max"] / np.sqrt(d))
        frob_rel[t] = float(np.median(v))
    rep = {"n_images": len(imgs), "k": k, "d": d, "random_subspace_rho_k": k / d,
           "max_selfcheck_rel_err": max(max(r["selfcheck_rel_err"].values()) for r in rows.values()),
           "directions": {}}
    for s in LVLM_OF:
        for t in LVLM_OF:
            if s == t:
                continue
            key = f"{s}->{t}"
            R = {im: rows[im][key] for im in imgs}
            rk = np.array([R[im]["rho_k"] for im in imgs])
            c1r = np.array([R[im]["c1_rel"] for im in imgs])
            blk = {"rho_k_median": float(np.median(rk)), "rho_k_over_random_median": float(np.median(rk) / (k / d)),
                   "rho_k_range": [float(rk.min()), float(rk.max())],
                   "rho_1_median": float(np.median([R[im]["rho_1"] for im in imgs])),
                   "c1_rel_median": float(np.median(c1r)),
                   "c1_rel_random_direction_expect_median": frob_rel[t],
                   "outcomes": {}}
            for e in (4, 8):
                P = {p["image"]: p for p in probe if p["source"] == s and p["eps_8bit"] == e}
                ims = [im for im in imgs if im in P]
                preds = {kk: np.array([R[im][kk] for im in ims]) for kk in RHO_KEYS}
                preds.update({kk: np.array([P[im][kk] for im in ims]) for kk in TRIVIAL})
                y = np.array([P[im][f"tgt_tok_cos_drift__{t}"] for im in ims])
                y0 = np.array([P[im][f"tgt_rand_tok_cos_drift__{t}"] for im in ims])
                blk["outcomes"][f"feature@{e}"] = {"n": len(ims), **assess(preds, y, y0, rng)}
                tg = LVLM_OF[t]
                rec = []
                for im in ims:
                    c, a, b = (lv.get((tg, s, im, x)) for x in ("clean", f"adv{e}", f"rand{e}"))
                    if not (c and a and b):
                        continue
                    ma, mb = image_metrics(c, a), image_metrics(c, b)
                    if ma is None or ma["n_correct"] < MIN_CORRECT:
                        continue
                    rec.append((im, ma["flip_rate"], mb["flip_rate"]))
                if len(rec) >= 8:
                    ims2 = [r[0] for r in rec]
                    preds2 = {kk: np.array([R[im][kk] for im in ims2]) for kk in RHO_KEYS}
                    preds2.update({kk: np.array([P[im][kk] for im in ims2]) for kk in TRIVIAL})
                    blk["outcomes"][f"lvlm_{tg}_flip@{e}"] = {
                        "n": len(rec), **assess(preds2, np.array([r[1] for r in rec]),
                                                np.array([r[2] for r in rec]), rng)}
            rep["directions"][key] = blk
    out = RES / "rho_analysis.json"
    out.write_text(json.dumps(rep, indent=2))
    print(f"n={rep['n_images']} k={k} d={d} random rho_k={k/d:.2e} "
          f"max selfcheck err={rep['max_selfcheck_rel_err']:.1e}")
    for key, b in rep["directions"].items():
        print(f"\n=== {key}: rho_k median={b['rho_k_median']:.2e} ({b['rho_k_over_random_median']:.1f}x random) "
              f"range={b['rho_k_range'][0]:.1e}..{b['rho_k_range'][1]:.1e}  rho_1 med={b['rho_1_median']:.2e}  "
              f"c1_rel med={b['c1_rel_median']:.4f} (random dir {b['c1_rel_random_direction_expect_median']:.5f})")
        for o, ob in b["outcomes"].items():
            print(f"  -- {o} n={ob['n']}")
            for p in RHO_KEYS + TRIVIAL:
                v = ob[p]
                extra = ""
                if "minus_best_trivial" in v:
                    m = v["minus_best_trivial"]
                    extra = (f"  -best({m['best_trivial']})={m['abs_rho_diff']:+.3f} "
                             f"CI[{m['ci95'][0]:+.3f},{m['ci95'][1]:+.3f}]")
                print(f"     {p:18s} rho={v['spearman']:+.3f} CI[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] "
                      f"partial={v['partial_given_random']:+.3f}{extra}")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
