"""S3 whitening audit v2 (replaces src/estimators/kappa_audit.py, see note).

Note on v1 (results/S3/kappa_audit.json): v1 computed the "whitened Jacobian"
as W @ J with W = V diag(lambda^-1/2) (i.e. the PCA-whitening matrix applied on
the wrong side), and estimated W from n <= 400 < D = 1408 images, so >= 1008
null-space directions were amplified by the 1/sqrt(eps) floor. Its "whitening
adds no ranking information" conclusion is therefore NOT valid evidence and is
superseded by this audit.

Inputs (all produced beforehand, none uses any attack outcome):
  data_derived/cache/S3/features_<tower>_{Train,Val}.pt   (scripts/s3_features.py)
  data_derived/cache/S3/gram/<tower>/*.pt                 (scripts/s3_gram.py)

Propositions tested (each can fail):
  W1  whitening estimated on Train is close to white on held-out Val
  W2  whitened sigma_max ranks images differently from raw sigma_max
      (else whitening adds no ranking information)
  W3  whitened ranking is stable w.r.t. calibration size, shrinkage, rank cut
  W4  whitening makes the quantity invariant to an invertible linear
      re-parametrisation of feature space (raw sigma_max is not)
  W5  raw sigma_max is dominated by one image-independent feature direction
  C1  the true condition number sigma_1/sigma_D differs from sigma_max
Usage: python scripts/s3_whitening_audit.py <tower>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from estimators.jacobian_gram import spectral_summary  # noqa: E402
from estimators.whitening import heldout_whiteness, make_variant  # noqa: E402

CACHE = ROOT / "data_derived" / "cache" / "S3"
OUT = ROOT / "results" / "S3"


def spearman(a, b):
    r = stats.spearmanr(a, b)
    return float(r.statistic)


def main():
    tower = sys.argv[1]
    tr = torch.load(CACHE / f"features_{tower}_Train.pt")
    va = torch.load(CACHE / f"features_{tower}_Val.pt")
    Xtr, Xva = tr["feats"].double(), va["feats"].double()
    gram_files = sorted((CACHE / "gram" / tower).glob("*.pt"))
    probe = set(f.stem + ".png" for f in gram_files)
    # held-out whiteness is evaluated on Val images NOT in the probe set
    keep = [i for i, n in enumerate(va["names"]) if n not in probe]
    Xho = Xva[keep]
    Gs = {f.stem: torch.load(f)["G"].double() for f in gram_files}
    names = sorted(Gs)
    D = Xtr.shape[1]
    rng = np.random.default_rng(0)
    perm = rng.permutation(Xtr.shape[0])

    variants = {"raw": make_variant(Xtr, "raw"), "std": make_variant(Xtr, "std")}
    for n in (200, 500, 1000, Xtr.shape[0]):
        variants[f"zca_lw_n{n}"] = make_variant(Xtr[perm[:n]], "zca_lw")
    for a in (1e-4, 1e-3, 1e-2, 1e-1):
        variants[f"zca_ridge_a{a:g}"] = make_variant(Xtr, "zca_ridge", alpha=a)
    for r in (16, 64, 256):
        variants[f"pca_r{r}"] = make_variant(Xtr, "pca_r", rank=r)
    ref = f"zca_lw_n{Xtr.shape[0]}"

    rep = {"tower": tower, "D": D, "n_train_calib": int(Xtr.shape[0]),
           "n_heldout_val": int(Xho.shape[0]), "n_probe_images": len(names),
           "reference_whitening": ref, "variants": {}}

    # W1 + per-image summaries
    per = {}
    for k, v in variants.items():
        info = dict(v["info"])
        if k != "raw":
            info.update(heldout_whiteness(v["P"], v["mu"], Xho))
        P = v["P"]
        rows = [spectral_summary(Gs[n], P if k != "raw" else None) for n in names]
        per[k] = rows
        info.update({
            "median_sigma_max": float(np.median([r["sigma_max"] for r in rows])),
            "median_sigma1_over_frob": float(np.median([r["sigma1_over_frob"] for r in rows])),
            "median_eff_rank": float(np.median([r["eff_rank"] for r in rows])),
        })
        rep["variants"][k] = info

    s = {k: np.array([r["sigma_max"] for r in rows]) for k, rows in per.items()}
    # W2: raw vs whitened ranking
    rep["W2_spearman_vs_raw"] = {k: spearman(s["raw"], s[k]) for k in s if k != "raw"}
    # W3: stability among whitened variants relative to the reference
    rep["W3_spearman_vs_reference"] = {k: spearman(s[ref], s[k]) for k in s if k != ref}

    # W5: is raw u1 one image-independent direction?
    for k in ("raw", ref):
        U = torch.stack([r["u1"] for r in per[k]]).double()
        C = (U @ U.T).abs().numpy()
        iu = np.triu_indices(len(names), 1)
        rep.setdefault("W5_u1_alignment", {})[k] = {
            "mean_abs_cos_between_images": float(C[iu].mean()),
            "min_abs_cos_between_images": float(C[iu].min())}
    # what is that direction? compare raw u1 with feature mean / top PC / coordinate axes
    U = torch.stack([r["u1"] for r in per["raw"]]).double()
    mu = Xtr.mean(0)
    ev, V = torch.linalg.eigh(torch.cov(Xtr.T))
    pc1 = V[:, -1]
    rep["W5_raw_u1_identity"] = {
        "mean_abs_cos_with_feature_mean": float((U @ (mu / mu.norm())).abs().mean()),
        "mean_abs_cos_with_train_pc1": float((U @ pc1).abs().mean()),
        "mean_max_abs_coordinate": float(U.abs().max(1).values.mean()),
        "most_common_argmax_coordinate": int(torch.mode(U.abs().argmax(1)).values),
        "pc1_explained_var_frac": float(ev[-1] / ev.sum()),
        "top5_feature_std": [float(x) for x in Xtr.std(0).sort(descending=True).values[:5]],
        "median_feature_std": float(Xtr.std(0).median()),
    }

    # C1: condition number vs sigma_max (raw and whitened)
    rep["C1"] = {}
    for k in ("raw", ref):
        c = np.array([r["cond"] for r in per[k]])
        rep["C1"][k] = {"median_cond": float(np.median(c)),
                        "spearman_cond_vs_sigma_max": spearman(c, s[k])}

    # W4: invariance to an invertible linear re-parametrisation f' = A f
    g = torch.Generator().manual_seed(7)
    Q1, _ = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))
    Q2, _ = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))
    A = Q1 @ torch.diag(torch.logspace(0, 2, D, dtype=torch.float64)) @ Q2.T  # cond(A)=100
    vA = make_variant(Xtr @ A.T, "zca_lw")
    vA_ridge = make_variant(Xtr @ A.T, "zca_ridge", alpha=1e-3)
    s_rawA = np.array([spectral_summary(A @ Gs[n] @ A.T)["sigma_max"] for n in names])
    s_wA = np.array([spectral_summary(Gs[n], vA["P"] @ A)["sigma_max"] for n in names])
    s_wA_r = np.array([spectral_summary(Gs[n], vA_ridge["P"] @ A)["sigma_max"] for n in names])
    s_w_r = s["zca_ridge_a0.001"]
    rep["W4_reparam_invariance"] = {
        "A_condition_number": 100.0,
        "raw_spearman_before_vs_after": spearman(s["raw"], s_rawA),
        "raw_median_abs_log_ratio": float(np.median(np.abs(np.log(s_rawA / s["raw"])))),
        "zca_lw_spearman_before_vs_after": spearman(s[ref], s_wA),
        "zca_lw_median_abs_log_ratio": float(np.median(np.abs(np.log(s_wA / s[ref])))),
        "zca_ridge1e-3_spearman_before_vs_after": spearman(s_w_r, s_wA_r),
        "zca_ridge1e-3_median_abs_log_ratio": float(np.median(np.abs(np.log(s_wA_r / s_w_r)))),
        "orthogonal_map_note": "for orthogonal A, sigma_max(AJ)=sigma_max(J) exactly; an "
                               "orthogonal connector does NOT give kappa=1",
    }

    rep["per_image"] = {n: {k: {kk: vv for kk, vv in per[k][i].items() if kk != "u1"}
                            for k in ("raw", "std", ref, "pca_r64")}
                        for i, n in enumerate(names)}
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"whitening_audit_v2_{tower}.json"
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "per_image"}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
