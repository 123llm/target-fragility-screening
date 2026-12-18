"""S3 Estimator audit: what does whitening actually do to a vision tower?

The proposed quantity kappa (working name; the symbol is contested -- see
LITERATURE.md A2.1) is described as a "whitening local gain". This script
tests, on REAL EarthVQA images and a REAL vision tower, whether that quantity

  (a) is well defined and numerically stable,
  (b) actually differs from a plain Jacobian-norm baseline (i.e. whether
      whitening adds independent information), and
  (c) behaves continuously in the number of calibration samples used to
      estimate the whitening matrix W.

Everything here is measured, not assumed. Where a claim cannot be established,
the script says so explicitly instead of printing a favourable number.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.earthvqa import ClipPreprocess, list_images, load_image  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "S3"
OUT.mkdir(parents=True, exist_ok=True)


def collect_features(tower, pre, files, split, limit, device="cuda", dtype=torch.float16):
    """Return per-image feature vectors (N, D) and per-image maps (N, T, D)."""
    feats, maps = [], []
    for name in files[:limit]:
        img = load_image(split, name)
        x = pre(img, device=device, dtype=dtype)
        with torch.no_grad():
            h = tower(x)[0]                      # (T, D)
        feats.append(h.mean(0))                  # pooled feature
        maps.append(h.float().cpu())
    return torch.stack(feats).float(), maps


def estimate_whitening(X: torch.Tensor, eps: float = 1e-5, rank: int | None = None):
    """ZCA whitening matrix from centred features.

    Returns W such that z = (x - mu) @ W has identity covariance on X.
    `rank` truncates to the top-r eigenvectors (low-rank whitening).
    All returned tensors live on the same device as X.
    """
    dev = X.device
    mu = X.mean(0, keepdim=True)
    Xc = X - mu
    n = Xc.shape[0]
    cov = (Xc.T @ Xc) / max(n - 1, 1)
    evals, evecs = torch.linalg.eigh(cov.double())
    evals = evals.clamp_min(0)
    if rank is not None:
        evals = evals[-rank:]
        evecs = evecs[:, -rank:]
    inv_sqrt = 1.0 / torch.sqrt(evals + eps)
    W = (evecs * inv_sqrt.unsqueeze(0)).float()
    return W.to(dev), mu.float().to(dev), evals.float().to(dev)


def main():
    split = "Val"
    files = list_images(split)
    rng = np.random.default_rng(0)

    report: dict = {"split": split, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ------------------------------------------------------------------
    # Step 1: does the whitening estimate stabilise with sample size?
    # ------------------------------------------------------------------
    tower_name = "eva_vit_g_blip2opt"
    spec = SPECS[tower_name]
    pre = ClipPreprocess(spec["preproc"]["size"], crop=spec["preproc"]["crop"])
    tower = build_tower(tower_name, dtype=torch.float16, device="cuda")

    print("=" * 70)
    print("Step 1: whitening-matrix stability vs calibration set size")
    print("=" * 70)

    big = list(rng.permutation(files))
    F_big, _ = collect_features(tower, pre, big, split, 400)
    print(f"collected pooled features for n={F_big.shape[0]}, D={F_big.shape[1]}")

    stability = []
    for n in (20, 50, 100, 200, 400):
        W, mu, ev = estimate_whitening(F_big[:n])
        # Apply W tuned on this subset to the *full* set and measure how close
        # the resulting covariance is to identity.
        Xc = F_big - mu
        Z = Xc @ W
        cov_z = (Z.T @ Z) / (Z.shape[0] - 1)
        off = cov_z - torch.eye(cov_z.shape[0], device=cov_z.device, dtype=cov_z.dtype)
        stability.append({
            "n_calib": n,
            "max_abs_offdiag": float(off.abs().max()),
            "fro_offdiag": float(off.norm()),
            "mean_diag": float(torch.diagonal(cov_z).mean()),
            "std_diag": float(torch.diagonal(cov_z).std()),
            "cond": float(ev.max() / ev.clamp_min(1e-12).min()),
        })
        print(f"  n={n:4d}  max|offdiag|={stability[-1]['max_abs_offdiag']:.4f}  "
              f"diag mean={stability[-1]['mean_diag']:.3f} std={stability[-1]['std_diag']:.3f}  "
              f"cond={stability[-1]['cond']:.2e}")
    report["whitening_stability"] = stability

    # ------------------------------------------------------------------
    # Step 2: does whitening carry information beyond a raw gradient norm?
    # ------------------------------------------------------------------
    print()
    print("=" * 70)
    print("Step 2: whitened gain vs raw Jacobian norm (are they different?)")
    print("=" * 70)

    # Jacobian of pooled feature w.r.t. input image, for a few images.
    # J is (D, C*H*W) -- obtained by VJP over the D feature coordinates
    # (D=1408 here, cheap enough on 224x224 inputs).
    n_jac = 8
    W_full, mu_full, _ = estimate_whitening(F_big)
    rows = []
    for name in big[:n_jac]:
        img = load_image(split, name)
        x = pre(img, device="cuda", dtype=torch.float16).requires_grad_(True)
        h = tower(x)[0].float().mean(0)          # (D,)
        J = torch.zeros(h.numel(), x.numel(), device="cuda")
        for i in range(h.numel()):
            g = torch.autograd.grad(h[i], x, retain_graph=(i < h.numel() - 1))[0]
            J[i] = g.reshape(-1).float()
        J = J.to(device=W_full.device)

        # Raw spectral quantities of J (note: these are NOT a matrix condition
        # number -- J is D x (C*H*W) and generally rectangular).
        s = torch.linalg.svdvals(J.double())
        raw_norm = float(J.norm())
        raw_smax = float(s[0])
        raw_trace = float((J @ J.T).trace())
        # "whitened" gain: how much does the feature-space whitening amplify
        # the Jacobian along the top input direction?
        Wt = W_full.double()
        JW = Wt @ J.double()
        s_w = torch.linalg.svdvals(JW)
        rows.append({
            "image": name,
            "J_frobenius": raw_norm,
            "J_sigma_max": raw_smax,
            "J_trace_JJt": raw_trace,
            "JW_sigma_max": float(s_w[0]),
            "JW_frobenius": float(JW.norm()),
            "ratio_smax_W_over_raw": float(s_w[0] / s[0]),
            "J_cond_if_square": float(s[0] / s[s > 0].min()),
            "n_singular_values_above_1e-6": int((s > 1e-6).sum()),
        })
        print(f"  {name:14s} |J|={raw_norm:9.3f}  smax(J)={raw_smax:7.4f}  "
              f"smax(JW)={rows[-1]['JW_sigma_max']:9.4f}  ratio={rows[-1]['ratio_smax_W_over_raw']:.3f}")
    report["jacobian_stats"] = rows

    # Correlation between the raw and whitened signatures across images.
    if len(rows) >= 3:
        a = np.array([r["J_sigma_max"] for r in rows])
        b = np.array([r["JW_sigma_max"] for r in rows])
        if a.std() > 0 and b.std() > 0:
            rho = float(np.corrcoef(a, b)[0, 1])
        else:
            rho = float("nan")
        report["corr_raw_vs_whitened_smax"] = rho
        print(f"\n  Pearson corr( smax(J), smax(JW) ) over {len(rows)} images = {rho:.4f}")

    (OUT / "kappa_audit.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT / 'kappa_audit.json'}")


if __name__ == "__main__":
    main()
