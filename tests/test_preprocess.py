"""Torch (differentiable) preprocessing vs the PIL reference pipeline.

Measures, does not assume, the discrepancy on real EarthVQA images, both in
normalised-input units and in the downstream pooled feature (cosine).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.earthvqa import ClipPreprocess, list_images, load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402


def main(n=8):
    out = {}
    files = list_images("Val")[:n]
    for name in ("eva_vit_g_blip2opt", "clip_vit_l_llava"):
        sp = SPECS[name]["preproc"]
        pil = ClipPreprocess(sp["size"], crop=sp["crop"])
        tch = preprocess_for(sp)
        tower = build_tower(name, dtype=torch.float32, device="cuda")
        rows = []
        for f in files:
            img = load_image("Val", f)
            a = pil(img, device="cuda", dtype=torch.float32)
            b = tch(to_x01(img))
            with torch.no_grad():
                fa = tower(a)[0].mean(0)
                fb = tower(b)[0].mean(0)
            rows.append({"image": f, "max_abs_input_diff": float((a - b).abs().max()),
                         "mean_abs_input_diff": float((a - b).abs().mean()),
                         "feature_cosine": float(torch.nn.functional.cosine_similarity(fa, fb, dim=0))})
        out[name] = {"shape": list(b.shape), "rows": rows,
                     "worst_feature_cosine": min(r["feature_cosine"] for r in rows),
                     "worst_mean_abs_input_diff": max(r["mean_abs_input_diff"] for r in rows)}
        print(name, json.dumps({k: v for k, v in out[name].items() if k != "rows"}))
        del tower
        torch.cuda.empty_cache()
    out["pass"] = all(out[k]["worst_feature_cosine"] > 0.99 for k in out)
    (ROOT / "results" / "S3" / "preprocess_check.json").write_text(json.dumps(out, indent=2))
    print("PASS" if out["pass"] else "FAIL")


if __name__ == "__main__":
    main()
