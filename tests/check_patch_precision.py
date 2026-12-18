"""S16 speed-up, precision audit of the patch embedding (pilot image PERM[1]; DECISIONS F9).

sigma_max of the original-pixel-space Jacobian of the pooled connector-input feature, by subspace iteration
(estimators/spectral.top_singular; agrees with the exact Gram to < 1e-5, S8), under:
  fp64_linear     float64 tower, PatchLinear                       -> ground truth
  fp64_conv       float64 tower, cuDNN conv                        -> sanity (must equal fp64_linear)
  fp32_conv_tf32  float32 tower, cuDNN conv, cudnn.allow_tf32=True -> what S8/S12 actually ran (PyTorch default)
  fp32_conv       float32 tower, cuDNN conv, cudnn.allow_tf32=False
  fp32_linear     float32 tower, PatchLinear (cuBLAS, matmul TF32 off = PyTorch default)
Output: results/S12_smoke/patch_precision.json (checkpointed per entry).
  python tests/check_patch_precision.py qwen2vl_vit
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402
import models.vision_towers as VT  # noqa: E402
from data.earthvqa import load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from estimators.spectral import top_singular  # noqa: E402

OUT = ROOT / "results" / "S12_smoke" / "patch_precision.json"
PERM = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"]
VARIANTS = {  # name: (dtype, patch_linear, cudnn_tf32)
    "fp64_linear": (torch.float64, True, False), "fp64_conv": (torch.float64, False, False),
    "fp32_conv_tf32": (torch.float32, False, True), "fp32_conv": (torch.float32, False, False),
    "fp32_linear": (torch.float32, True, False)}


def build(tower, dtype, linear):
    orig = VT._patch_convs_to_linear
    if not linear:
        VT._patch_convs_to_linear = lambda m: 1
    try:
        return VT.build_tower(tower, dtype=dtype)
    finally:
        VT._patch_convs_to_linear = orig


def main():
    tower = sys.argv[1]
    names = sys.argv[2:] or list(VARIANTS)
    P.vram_guard()
    rep = json.loads(OUT.read_text()) if OUT.exists() else {}
    pre = preprocess_for(VT.SPECS[tower]["preproc"])
    for n in names:
        key = f"{tower}/{n}"
        if key in rep:
            continue
        dtype, linear, tf32 = VARIANTS[n]
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        tw = build(tower, dtype, linear)
        x01 = to_x01(load_image("Val", PERM[1]), device="cuda").to(dtype)
        phi = lambda x: tw(pre(x))[0].to(dtype).mean(0)  # noqa: E731
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        r = top_singular(phi, x01, k=1, n_iter=40, tol=1e-10)
        rep[key] = {"sigma_max": float(r["sigma"][0]), "iters": r["iters"], "rel_change": r["rel_change"],
                    "seconds": time.time() - t0, "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30}
        OUT.write_text(json.dumps(rep, indent=1))
        print(key, rep[key], flush=True)
        del tw
        torch.cuda.empty_cache()
    truth = rep.get(f"{tower}/fp64_linear", {}).get("sigma_max")
    if truth:
        for n in VARIANTS:
            if f"{tower}/{n}" in rep:
                s = rep[f"{tower}/{n}"]["sigma_max"]
                print(f"{tower:20s} {n:15s} sigma_max {s:.8g}  rel err vs fp64 {abs(s - truth) / truth:.3e}")


if __name__ == "__main__":
    main()
