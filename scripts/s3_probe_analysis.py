"""Analyse the S3 transfer probe: do pre-computed image-side quantities predict
image-level transfer, beyond trivial baselines?

Joins results/S3/transfer_probe_rows.jsonl (attack outcomes) with predictors
computed ONLY from the source tower and Train-calibrated whitening
(Gram cache). Image-level bootstrap (B=2000, seed 0) for all intervals.

Primary (fixed before the probe was run, see DECISIONS.md S3-P):
  outcome   = tgt_tok_cos_drift (target per-token cosine drift), eps = 8/255
  predictor = kappa_W = sigma_max(P_LW J_src), P_LW = Ledoit-Wolf ZCA on Train
Usage: python scripts/s3_probe_analysis.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from estimators.jacobian_gram import spectral_summary  # noqa: E402
from estimators.whitening import make_variant  # noqa: E402

CACHE = ROOT / "data_derived" / "cache" / "S3"
RES = ROOT / "results" / "S3"
TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava")
B = 2000


def rank(a):
    return stats.rankdata(a)


def spearman(a, b):
    return float(stats.spearmanr(a, b).statistic)


def partial_spearman(a, b, c):
    ra, rb, rc = rank(a), rank(b), rank(c)
    res = lambda y: y - np.polyval(np.polyfit(rc, y, 1), rc)
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def boot(fn, n, rng):
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        try:
            v = fn(idx)
        except Exception:  # degenerate resample
            continue
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def gram_predictors(src):
    tr = torch.load(CACHE / f"features_{src}_Train.pt")
    X = tr["feats"].double()
    Ps = {"zca_lw": make_variant(X, "zca_lw")["P"], "std": make_variant(X, "std")["P"],
          "pca_r64": make_variant(X, "pca_r", rank=64)["P"]}
    out = {}
    for f in sorted((CACHE / "gram" / src).glob("*.pt")):
        G = torch.load(f)["G"].double()
        raw = spectral_summary(G)
        d = {"sigma_max_raw": raw["sigma_max"], "frobenius_raw": raw["frobenius"],
             "cond_raw": raw["cond"]}
        for k, P in Ps.items():
            d[f"sigma_max_{k}"] = spectral_summary(G, P)["sigma_max"]
        d["frobenius_zca_lw"] = spectral_summary(G, Ps["zca_lw"])["frobenius"]
        out[f.stem + ".png"] = d
    return out


def main():
    import os
    rows_path = Path(os.environ.get("S3_ROWS", RES / "transfer_probe_rows.jsonl"))
    out_path = Path(os.environ.get("S3_ANALYSIS_OUT", RES / "transfer_probe_analysis.json"))
    rows = [json.loads(l) for l in rows_path.read_text().splitlines()]
    rng = np.random.default_rng(0)
    rep = {"bootstrap_B": B, "results": {}}
    for src in TOWERS:
        gp = gram_predictors(src) if (CACHE / "gram" / src).exists() else {}
        for tgt in TOWERS:
            if tgt == src:
                continue
            for e in sorted({r["eps_8bit"] for r in rows}):
                R = [r for r in rows if r["source"] == src and r["eps_8bit"] == e]
                if gp:
                    R = [r for r in R if r["image"] in gp]
                if len(R) < int(os.environ.get("S3_MIN_N", 8)):
                    continue
                y = np.array([r[f"tgt_tok_cos_drift__{tgt}"] for r in R])
                y_rand = np.array([r[f"tgt_rand_tok_cos_drift__{tgt}"] for r in R])
                y_src = np.array([r[f"src_tok_cos_drift__{src}"] for r in R])
                preds = {k: np.array([r[k] for r in R]) for k in
                         ("src_feat_norm", "grad_l1_featnorm", "pix_std", "laplacian_energy",
                          "src_random_drift")}
                if gp:
                    for k in next(iter(gp.values())):
                        preds[k] = np.array([gp[r["image"]][k] for r in R])
                n = len(R)
                block = {"n_images": n,
                         "outcome_median": float(np.median(y)),
                         "random_baseline_median": float(np.median(y_rand)),
                         "median_transfer_over_random": float(np.median(y / y_rand)),
                         "src_whitebox_drift_median": float(np.median(y_src)),
                         "spearman_outcome_vs_random_baseline": spearman(y, y_rand),
                         "spearman_outcome_vs_src_whitebox_drift (uses attack)": spearman(y, y_src),
                         "predictors": {}}
                for k, x in preds.items():
                    block["predictors"][k] = {
                        "spearman": spearman(x, y),
                        "ci95": boot(lambda i: spearman(x[i], y[i]), n, rng),
                        "partial_given_target_random_drift": partial_spearman(x, y, y_rand),
                        "spearman_vs_excess(log y/y_rand)": spearman(x, np.log(y / y_rand)),
                    }
                # incremental value of the primary predictor over the best trivial baseline
                if "sigma_max_zca_lw" in preds:
                    triv = ("src_feat_norm", "grad_l1_featnorm", "pix_std", "laplacian_energy",
                            "src_random_drift", "sigma_max_raw", "frobenius_raw")
                    best = max(triv, key=lambda k: abs(spearman(preds[k], y)))
                    xk, xb = preds["sigma_max_zca_lw"], preds[best]
                    diff = lambda i: abs(spearman(xk[i], y[i])) - abs(spearman(xb[i], y[i]))
                    block["primary_vs_best_trivial"] = {
                        "best_trivial": best, "abs_rho_diff": diff(np.arange(n)),
                        "ci95": boot(diff, n, rng)}
                rep["results"][f"{src}->{tgt}@{e}/255"] = block
    out = out_path
    out.write_text(json.dumps(rep, indent=2))
    for k, b in rep["results"].items():
        print(f"\n=== {k}  n={b['n_images']}  median drift={b['outcome_median']:.4f} "
              f"(random {b['random_baseline_median']:.4f}, src {b['src_whitebox_drift_median']:.4f})")
        print(f"   rho(outcome, random-baseline)={b['spearman_outcome_vs_random_baseline']:+.3f}  "
              f"rho(outcome, src success)={b['spearman_outcome_vs_src_whitebox_drift (uses attack)']:+.3f}")
        for p, v in b["predictors"].items():
            print(f"   {p:22s} rho={v['spearman']:+.3f} CI[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] "
                  f"partial={v['partial_given_target_random_drift']:+.3f} "
                  f"excess={v['spearman_vs_excess(log y/y_rand)']:+.3f}")
        if "primary_vs_best_trivial" in b:
            pv = b["primary_vs_best_trivial"]
            print(f"   primary - best trivial ({pv['best_trivial']}): {pv['abs_rho_diff']:+.3f} "
                  f"CI[{pv['ci95'][0]:+.3f},{pv['ci95'][1]:+.3f}]")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
