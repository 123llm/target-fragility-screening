"""Cache pooled vision features (the LVLM-consumed feature, mean over tokens).

Usage: python scripts/s3_features.py <tower> <split> [<split> ...]
Writes data_derived/cache/S3/features_<tower>_<split>.pt  {names, feats (N, D)}.
Resumable: partial progress is checkpointed every 200 images.
"""
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.earthvqa import list_images, load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

CACHE = ROOT / "data_derived" / "cache" / "S3"
CACHE.mkdir(parents=True, exist_ok=True)


def main():
    name, splits = sys.argv[1], sys.argv[2:]
    tower = build_tower(name, dtype=torch.float32, device="cuda")
    pre = preprocess_for(SPECS[name]["preproc"])
    for split in splits:
        out = CACHE / f"features_{name}_{split}.pt"
        part = CACHE / f"features_{name}_{split}.partial.pt"
        if out.exists():
            print("exists", out)
            continue
        names = list_images(split)
        done = torch.load(part) if part.exists() else {"names": [], "feats": []}
        t0 = time.time()
        for i, f in enumerate(names):
            if i < len(done["names"]):
                continue
            with torch.no_grad():
                h = tower(pre(to_x01(load_image(split, f))))[0].float().mean(0)
            done["names"].append(f)
            done["feats"].append(h.cpu())
            if (i + 1) % 200 == 0:
                torch.save(done, part)
                print(f"{split} {i+1}/{len(names)} {time.time()-t0:.0f}s", flush=True)
        torch.save({"names": done["names"], "feats": torch.stack(done["feats"])}, out)
        part.unlink(missing_ok=True)
        print("wrote", out, len(done["names"]))


if __name__ == "__main__":
    main()
