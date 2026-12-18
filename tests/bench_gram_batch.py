"""S12 throughput: exact-Gram VJP batch size (speed only; G is the same up to float summation order).
One burnt S3 probe image, qwen2vl_vit (the expensive tower) and clip_vit_l_llava. Output: results/S12_smoke/gram_batch.json
"""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.earthvqa import load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from estimators.jacobian_gram import gram_original_space, spectral_summary  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402
import pipeline as P  # noqa: E402

P.vram_guard()
img = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"][2]
pooled = lambda tw, x: tw(x)[0].float().mean(0)
rep = []
for name in ("qwen2vl_vit", "clip_vit_l_llava"):
    tw = build_tower(name, dtype=torch.float32, device="cuda")
    pre = preprocess_for(SPECS[name]["preproc"])
    x01 = to_x01(load_image("Val", img), device="cuda")
    ref = None
    for b in (16, 32, 64):
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.time()
            G = gram_original_space(tw, pre, x01, pooled, batch=b)["G"]
            torch.cuda.synchronize()
            dt = time.time() - t0
        except torch.OutOfMemoryError:
            rep.append({"tower": name, "batch": b, "oom": True})
            print(rep[-1], flush=True)
            torch.cuda.empty_cache()
            break
        s = spectral_summary(G)["sigma_max"]
        ref = ref or s
        rep.append({"tower": name, "batch": b, "seconds": dt, "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "sigma_max": s, "rel_diff_vs_b16": abs(s - ref) / ref})
        print(rep[-1], flush=True)
        del G
        torch.cuda.empty_cache()
    del tw
    torch.cuda.empty_cache()
(ROOT / "results" / "S12_smoke" / "gram_batch.json").write_text(json.dumps(rep, indent=1))
