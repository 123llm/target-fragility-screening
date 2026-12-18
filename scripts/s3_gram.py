"""Per-image exact Gram matrix G = J J^T (original pixel space) for an S3 image set.

Usage: python scripts/s3_gram.py <tower> <n_images> [batch]
The S3 probe image set is a fixed seed-0 permutation of EarthVQA Val, frozen in
data_derived/splits/S3_probe_images.json on first use (Val is disjoint from the
Train images used to calibrate whitening). Each G is saved as its own file, so
an interrupted run resumes where it stopped.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.earthvqa import list_images, load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from estimators.jacobian_gram import gram_original_space  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

SPLITS = ROOT / "data_derived" / "splits"
CACHE = ROOT / "data_derived" / "cache" / "S3" / "gram"


def probe_images():
    path = SPLITS / "S3_probe_images.json"
    if path.exists():
        return json.loads(path.read_text())["images"]
    names = list_images("Val")
    perm = np.random.default_rng(0).permutation(len(names))
    imgs = [names[i] for i in perm]
    SPLITS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"split": "Val", "rule": "numpy default_rng(0) permutation of "
                                "sorted Val image names; consumers take a prefix",
                                "images": imgs}, indent=0))
    return imgs


def image_slice(n):
    """n images of the frozen permutation starting at env S3_IMG_START (default 0 = S3 probe)."""
    start = int(os.environ.get("S3_IMG_START", 0))
    return probe_images()[start:start + n]


def feat(tw, x_in):
    return tw(x_in)[0].float().mean(0)


def main():
    name, n = sys.argv[1], int(sys.argv[2])
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    out_dir = CACHE / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tower = build_tower(name, dtype=torch.float32, device="cuda")
    pre = preprocess_for(SPECS[name]["preproc"])
    for i, f in enumerate(probe_images()[:n]):
        out = out_dir / f.replace(".png", ".pt")
        if out.exists():
            continue
        t0 = time.time()
        r = gram_original_space(tower, pre, to_x01(load_image("Val", f)), feat, batch=batch)
        dt = time.time() - t0
        torch.save({"G": r["G"], "D": r["D"], "d_in": r["d_in"], "d_orig": r["d_orig"],
                    "seconds": dt}, out)
        print(f"[{i+1}/{n}] {f} {dt:.1f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB",
              flush=True)


if __name__ == "__main__":
    main()
