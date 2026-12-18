"""S3 end-to-end probe: do image-side quantities actually predict transfer?

This is the decisive empirical question for the A direction. Everything before
this script is mechanism auditing; this one measures the thing the paper would
claim.

Protocol (deliberately small, and clearly labelled as a probe, NOT a paper
result):

* Source encoder  : EVA-CLIP ViT-g (from blip2-opt-2.7b) -- shared by 4 of the
                    6 study models according to the S1 audit.
* Target encoder  : CLIP ViT-L/14-336 (from llava-1.5-7b) -- verified in S1 to
                    be a genuinely different vision tower.
* Images          : real EarthVQA Val images, 8-bit RGB original pixel space.
* Perturbation    : non-targeted PGD on the source encoder's pooled feature,
                    one perturbation per image applied to that image only.
* Image-side quantities computed BEFORE looking at any target outcome:
    - sigma_max(J),  ||J||_F,  ||J||_F / sigma_max,  mean feature norm
* Outcome         : feature-space displacement of the TARGET encoder under the
                    same perturbation, plus target feature cosine drift.

The correlation between the pre-computed quantity and the outcome is reported
as measured. If no correlation exists, that is the finding.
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
from estimators.spectral import frobenius_norm, sigma_max  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "results" / "S3"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 8 / 255.0          # reference budget in 8-bit pixel units
PGD_STEPS = 20
STEP = 1.5 / 255.0


def feature(tower, x):
    return tower(x)[0].float().mean(0)


def pgd_untargeted(tower, x, eps=EPS, step=STEP, n_steps=PGD_STEPS, seed=0):
    """Maximise ||f(x+delta) - f(x)||^2 subject to ||delta||_inf <= eps."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    delta = torch.zeros_like(x)
    delta.uniform_(-eps, eps, generator=g)
    with torch.no_grad():
        f0 = feature(tower, x)
    for _ in range(n_steps):
        xa = (x + delta).detach().requires_grad_(True)
        fa = feature(tower, xa)
        loss = -((fa - f0) ** 2).sum()
        (gr,) = torch.autograd.grad(loss, xa)
        delta = (delta - step * gr.sign()).clamp(-eps, eps).detach()
    return delta.detach()


def main():
    n_img = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    device = "cuda"

    src_name, tgt_name = "eva_vit_g_blip2opt", "clip_vit_l_llava"
    src = build_tower(src_name, dtype=torch.float32, device=device)
    tgt = build_tower(tgt_name, dtype=torch.float32, device=device)
    pre_s = ClipPreprocess(SPECS[src_name]["preproc"]["size"],
                           crop=SPECS[src_name]["preproc"]["crop"])
    pre_t = ClipPreprocess(SPECS[tgt_name]["preproc"]["size"],
                           crop=SPECS[tgt_name]["preproc"]["crop"])

    files = list_images("Val")[:n_img]
    rows = []
    t_start = time.time()

    for i, name in enumerate(files):
        img = load_image("Val", name)
        xs = pre_s(img, device=device, dtype=torch.float32)
        xt = pre_t(img, device=device, dtype=torch.float32)

        # ---- quantities computed BEFORE any target-side measurement ----
        smax, _ = sigma_max(src, xs, n_iter=15)
        fro, fro_se = frobenius_norm(src, xs, n_probe=8)
        with torch.no_grad():
            f0s = feature(src, xs)
            f0t = feature(tgt, xt)
        src_norm = float(f0s.norm())

        # ---- attack the SOURCE only ----
        delta = pgd_untargeted(src, xs)

        # ---- measure the TARGET's response (never used to craft delta) ----
        d_t = _resize_like(delta, xt)
        with torch.no_grad():
            f1t = feature(tgt, (xt + d_t).clamp(-3, 3))
        tgt_disp = float((f1t - f0t).norm())
        cos0 = float(torch.nn.functional.cosine_similarity(f0t, f1t, dim=0))

        rows.append({
            "image": name,
            "sigma_max_src": smax,
            "frobenius_src": fro,
            "frobenius_se": fro_se,
            "src_feat_norm": src_norm,
            "ratio_fro_over_smax": fro / max(smax, 1e-12),
            "tgt_feature_displacement": tgt_disp,
            "tgt_cosine_drift": 1.0 - cos0,
        })
        print(f"[{i+1}/{len(files)}] {name:12s} smax={smax:8.3f} fro={fro:9.3f} "
              f"-> tgt_disp={tgt_disp:8.4f} cos_drift={1-cos0:.5f}")

    rep = {
        "protocol": "S3 probe; single source/target pair; PGD eps=8/255 on source pooled feature",
        "source": src_name, "target": tgt_name,
        "n_images": len(rows), "eps_8bit": 8, "pgd_steps": PGD_STEPS,
        "elapsed_sec": round(time.time() - t_start, 1),
        "rows": rows,
    }

    keys = ["sigma_max_src", "frobenius_src", "src_feat_norm", "ratio_fro_over_smax"]
    y = np.array([r["tgt_feature_displacement"] for r in rows])
    from scipy import stats
    corr = {}
    for k in keys:
        x = np.array([r[k] for r in rows])
        if x.std() == 0:
            corr[k] = {"pearson": float("nan"), "spearman": float("nan"),
                       "note": "zero variance"}
            continue
        pr = stats.pearsonr(x, y)
        sr = stats.spearmanr(x, y)
        corr[k] = {"pearson": float(pr.statistic), "pearson_p": float(pr.pvalue),
                   "spearman": float(sr.statistic), "spearman_p": float(sr.pvalue)}
    rep["correlations_vs_target_displacement"] = corr

    (OUT / "transfer_probe.json").write_text(json.dumps(rep, indent=2))

    print("\n" + "=" * 68)
    print("Correlation of PRE-COMPUTED image-side quantities with TARGET drift")
    print("=" * 68)
    for k, v in corr.items():
        print(f"  {k:24s} pearson={v.get('pearson', float('nan')):+.4f} "
              f"(p={v.get('pearson_p', float('nan')):.4f})  "
              f"spearman={v.get('spearman', float('nan')):+.4f} "
              f"(p={v.get('spearman_p', float('nan')):.4f})")
    print(f"\nn={len(rows)} images  (probe scale -- NOT a paper result)")
    print(f"wrote {OUT / 'transfer_probe.json'}")


def _resize_like(delta_src, xt):
    """Map a source-space perturbation onto the target's input resolution.

    The two towers use different resolutions (224 vs 336+centrecrop). The
    perturbation is defined in the ORIGINAL image pixel space in the full
    protocol; for this probe we approximate by bilinear resizing, and this
    approximation is a known limitation recorded in the report.
    """
    if delta_src.shape[-1] == xt.shape[-1]:
        return delta_src
    return torch.nn.functional.interpolate(
        delta_src, size=xt.shape[-2:], mode="bilinear", align_corners=False)


if __name__ == "__main__":
    main()
