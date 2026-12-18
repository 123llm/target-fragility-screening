"""S3 diagnostic: which attention backend supports forward-mode AD on the towers?

Earlier failures (efficient SDPA kernel has no forward-AD / double-backward rule)
blocked an exact sigma_max estimator. This checks whether forcing the MATH SDPA
backend or the eager attention implementation fixes it, and whether the JVP
agrees with a finite-difference reference.
"""
import sys
import time
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.earthvqa import ClipPreprocess, list_images, load_image  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

for name in ("eva_vit_g_blip2opt", "clip_vit_l_llava"):
    tower = build_tower(name, dtype=torch.float32, device="cuda")
    print(name, "attn_impl =", getattr(tower.model.config, "_attn_implementation", None))
    sp = SPECS[name]["preproc"]
    x = ClipPreprocess(sp["size"], crop=sp["crop"])(load_image("Val", list_images("Val")[0]),
                                                     device="cuda", dtype=torch.float32)
    f = lambda z: tower(z)[0].float().mean(0)
    v = torch.randn_like(x)
    v /= v.norm()
    for label, ctx in (("math-sdpa", lambda: sdpa_kernel(SDPBackend.MATH)),):
        try:
            with ctx():
                t0 = time.time()
                y, jv = torch.func.jvp(f, (x,), (v,))
                torch.cuda.synchronize()
                t1 = time.time()
                xr = x.detach().requires_grad_(True)
                (g,) = torch.autograd.grad(f(xr), xr, grad_outputs=jv)
                torch.cuda.synchronize()
                t2 = time.time()
            with torch.no_grad():
                e = 1e-4
                fd = (f(x + e * v) - f(x - e * v)) / (2 * e)
            rel = float((fd - jv).norm() / jv.norm())
            # adjoint consistency: <J^T Jv, v> == ||Jv||^2
            adj = float((g * v).sum() / (jv * jv).sum())
            print(f"  {label}: jvp OK ({t1-t0:.2f}s), vjp ({t2-t1:.2f}s), "
                  f"||Jv||={float(jv.norm()):.4f}, FD rel diff={rel:.3e}, adjoint ratio={adj:.6f}, "
                  f"peak mem={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
        except Exception as ex:  # noqa: BLE001
            print(f"  {label}: FAIL {type(ex).__name__}: {str(ex)[:200]}")
    del tower
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
