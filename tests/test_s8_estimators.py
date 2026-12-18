"""S8 estimator checks (candidate quantities F1; DECISIONS A3.1 estimators, P7 variants).

1. Re-run the S3 synthetic + restricted-subspace dense-Jacobian checks, adding the Qwen2-VL tower.
2. Exact original-pixel-space Gram (estimators.jacobian_gram) vs matrix-free JVP/VJP subspace
   iteration on the FULL pooled feature, all three towers, one burnt image
   (EarthVQA permutation prefix): sigma_1 relative error < 1e-3; tr(G) vs Hutchinson |z| < 3.
3. Zero / random baselines: sigma_max of a random Gaussian feature map equals the analytic value.
Output: results/S8_diagnostics/estimators.json; exit 1 on failure.
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from data.earthvqa import image_dir, load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from estimators import spectral as S  # noqa: E402
from estimators.jacobian_gram import gram_original_space, spectral_summary  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402
import test_spectral_estimators as T3  # noqa: E402
import pipeline as P  # noqa: E402

OUT = ROOT / "results" / "S8_diagnostics" / "estimators.json"
PART = OUT.with_name("estimators.partial.json")
sys.path.insert(0, str(ROOT / "scripts"))
from run_gram import BATCH_OF as GRAM_BATCH_OF  # noqa: E402
PERM = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"]


def pooled(tw, x_in):
    return tw(x_in)[0].float().mean(0)


def gram_vs_iter(name):
    tw = build_tower(name, dtype=torch.float32, device="cuda")
    pre = preprocess_for(SPECS[name]["preproc"])
    x01 = to_x01(load_image("Val", PERM[1]), device="cuda")
    t0 = time.time()
    g = gram_original_space(tw, pre, x01, pooled, batch=GRAM_BATCH_OF[name])   # production setting (F10)
    t_gram = time.time() - t0
    summ = spectral_summary(g["G"])
    phi = S.make_phi(tw, feature_fn=lambda t, x: pooled(t, pre(x)))
    t0 = time.time()
    it = S.top_singular(phi, x01, k=1, n_iter=40)
    t_iter = time.time() - t0
    s_iter = float(it["sigma"][0]) if isinstance(it, dict) else float(it[0][0])
    hut = S.hutchinson_frobenius(phi, x01, n_probe=64)
    fro2_exact = summ["frobenius"] ** 2
    est, se = (float(hut["fro2"]), float(hut["se"])) if isinstance(hut, dict) else (float(hut[0]), float(hut[1]))
    r = {"tower": name, "D": g["D"], "seconds_gram": t_gram, "seconds_iter": t_iter,
         "sigma1_gram": summ["sigma_max"], "sigma1_iter": s_iter,
         "rel_err_sigma1": abs(summ["sigma_max"] - s_iter) / summ["sigma_max"],
         "fro2_exact": fro2_exact, "fro2_hutchinson": est, "hutchinson_z": (est - fro2_exact) / se if se else None,
         "eff_rank": summ["eff_rank"]}
    del tw
    torch.cuda.empty_cache()
    return r


def stage(rep, key, fn):
    """Run one check unless the per-stage checkpoint already holds it (resumable after a crash)."""
    if key not in rep:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        r = fn()
        if isinstance(r, dict):
            r["wall_s"] = time.time() - t0
            r["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        rep[key] = r
        PART.write_text(json.dumps(rep, indent=1, default=float))
    print(key, json.dumps(rep[key], default=float)[:400], flush=True)
    return rep[key]


def main():
    P.vram_guard()
    rep = json.loads(PART.read_text()) if PART.exists() else {}
    fails = []
    stage(rep, "s3_synthetic", T3.test_synthetic)
    for name in ("eva_vit_g_blip2opt", "clip_vit_l_llava", "qwen2vl_vit"):
        r = stage(rep, f"s3_dense_{name}", lambda n=name: T3.test_real(n, image=PERM[1]))   # pilot image (F9)
        if r.get("pass") is False:
            fails.append(f"S3 check {name} failed")
    for name in ("eva_vit_g_blip2opt", "clip_vit_l_llava", "qwen2vl_vit"):
        r = stage(rep, f"gram_vs_iter_{name}", lambda n=name: gram_vs_iter(n))
        if r["rel_err_sigma1"] > 1e-3:
            fails.append(f"{name}: sigma1 rel err {r['rel_err_sigma1']:.2e}")
        if r["hutchinson_z"] is not None and abs(r["hutchinson_z"]) > 3:
            fails.append(f"{name}: Hutchinson z {r['hutchinson_z']:.2f}")
    torch.manual_seed(0)
    A = torch.randn(30, 200, dtype=torch.float64)
    G = A @ A.T
    s = spectral_summary(G)
    sv = torch.linalg.svdvals(A)
    rep["random_baseline"] = {"sigma_max": s["sigma_max"], "svd": float(sv[0]),
                              "frob": s["frobenius"], "frob_ref": float(A.norm())}
    if abs(s["sigma_max"] - float(sv[0])) > 1e-8 or abs(s["frobenius"] - float(A.norm())) > 1e-8:
        fails.append("random baseline mismatch")
    rep["fails"] = fails
    OUT.write_text(json.dumps(rep, indent=1, default=float))
    print("FAIL" if fails else "PASS", fails, flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
