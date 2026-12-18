"""Correctness tests for the matrix-free spectral estimators (S3 gate prerequisite).

1. SYNTHETIC, exact ground truth: f(x) = A x, so J == A and every quantity is
   known in closed form from an SVD of A.
2. REAL TOWERS, restricted feature subspace: EVA-CLIP ViT-g (BLIP-2) and CLIP
   ViT-L (LLaVA layer -2) on a real EarthVQA image fed from the ORIGINAL
   1024x1024 pixel space through the differentiable preprocessing. The feature
   is restricted to D_sub coordinates (optionally after a random linear
   post-map, which exercises the whitening path) so a dense Jacobian is
   affordable as reference.

Pass criteria (fixed before running):
  * top-3 singular values: relative error < 1e-3
  * Hutchinson ||J||_F^2: |z| = |est - ref| / s.e. < 3   (statistical estimator)
If any check fails the A-direction audit stops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from estimators import spectral as S  # noqa: E402

OUT = ROOT / "results" / "S3"
K = 3


class AffineTower:
    def __init__(self, A):
        self.A = A

    def __call__(self, x):
        return ((x.reshape(1, -1).float() @ self.A.T),)


def _compare(phi, x, n_probe):
    J = S.dense_jacobian(phi, x).double()
    # singular values of the small-row J from the k x k problem J J^T (svdvals(J) needs a > 7 GiB workspace at 1024^2)
    ref_s = torch.linalg.eigvalsh(J @ J.T).flip(0)[:K].clamp_min(0).sqrt().cpu()
    ref_f2 = float((J ** 2).sum())
    top = S.top_singular(phi, x, k=K, n_iter=200, tol=1e-7)
    est_s = top["sigma"].double()
    f2, se, n = S.hutchinson_frobenius(phi, x, n_probe=n_probe)
    # alignment of the estimated top right vector with the dense one
    # v1 = J^T u1 / sigma1 with u1 the top eigenvector of J J^T (same vector as svd(J).Vh[0], without the
    # d x D workspace of a full SVD, which needs > 7 GiB at native 1024^2 resolution)
    ev, U = torch.linalg.eigh(J @ J.T)
    v1 = (U[:, -1] @ J) / ev[-1].clamp_min(0).sqrt()
    cos_v1 = float((v1.float() @ top["V"][0].reshape(-1).float()).abs())
    sv_err = ((est_s - ref_s).abs() / ref_s).tolist()
    return {
        "ref_sigma_top3": ref_s.tolist(), "est_sigma_top3": est_s.tolist(),
        "sigma_rel_err": sv_err, "iters": top["iters"], "abs_cos_v1": cos_v1,
        "ref_frobenius_sq": ref_f2, "est_frobenius_sq": f2, "frobenius_se": se,
        "frobenius_z": (f2 - ref_f2) / max(se, 1e-30), "n_probe": n,
        "sigma1_over_frob": float(ref_s[0] / ref_f2 ** 0.5),
        "pass": bool(max(sv_err) < 1e-3 and abs((f2 - ref_f2) / max(se, 1e-30)) < 3),
    }


def test_synthetic(seed=0, D=24, d=120):
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(D, D, generator=g))
    V, _ = torch.linalg.qr(torch.randn(d, D, generator=g))
    s = torch.logspace(0, -2, D)
    A = U @ torch.diag(s) @ V.T
    phi = S.make_phi(AffineTower(A))
    x = torch.randn(1, d)
    return _compare(phi, x, n_probe=2000)


def test_real(name, d_sub=24, n_probe=400, with_post=False, image=None):
    from data.earthvqa import list_images, load_image
    from data.preprocess import preprocess_for, to_x01
    from models.vision_towers import SPECS, build_tower

    tower = build_tower(name, dtype=torch.float32, device="cuda")
    pre = preprocess_for(SPECS[name]["preproc"])
    # image=None keeps the S3 behaviour (first sorted Val name); S8 passes a pilot image (DECISIONS F9)
    x01 = to_x01(load_image("Val", image or list_images("Val")[0]))
    feat = lambda tw, z: tw(pre(z))[0].float().mean(0)
    if with_post:
        Dfull = feat(tower, x01).numel()
        P = torch.randn(Dfull, d_sub, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
        mu = torch.randn(Dfull, device="cuda")
        post = lambda f: P.T @ (f - mu)
    else:
        post = lambda f: f[:d_sub]
    phi = S.make_phi(tower, post=post, feature_fn=feat)
    res = _compare(phi, x01, n_probe=n_probe)
    res.update({"tower": name, "d_sub": d_sub, "with_linear_post": with_post, "image": image or list_images("Val")[0],
                "input_shape": list(x01.shape)})
    del tower
    torch.cuda.empty_cache()
    return res


def main():
    out = {}
    print("Check 1: synthetic affine map")
    out["synthetic"] = test_synthetic()
    print(json.dumps(out["synthetic"], indent=1))
    for name, post in (("eva_vit_g_blip2opt", False), ("eva_vit_g_blip2opt", True),
                       ("clip_vit_l_llava", False)):
        key = f"{name}{'_post' if post else ''}"
        print(f"\nCheck: real tower {key}")
        out[key] = test_real(name, with_post=post)
        print(json.dumps({k: v for k, v in out[key].items()}, indent=1))
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimator_selftest.json").write_text(json.dumps(out, indent=2))
    print("\nALL PASS" if out["all_pass"] else "\nSOME CHECK FAILED")
    print(f"wrote {OUT / 'estimator_selftest.json'}")


if __name__ == "__main__":
    main()
