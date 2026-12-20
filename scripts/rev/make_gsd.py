"""Ground-sampling-distance experiment (R3, post hoc; never part of the frozen protocol).

EarthVQA tiles are 1024 x 1024 px at 0.3 m. A coarser sensor over the same footprint is simulated by box-averaging
the 8-bit image by an integer factor f (f = 2 -> 512 px at 0.6 m, f = 4 -> 256 px at 1.2 m), which approximates the
integration of a larger detector footprint, and rounding back to 8 bit. On the coarser image everything is redone
exactly as in the frozen protocol, at the coarser native resolution:

  gsdclean:d<f>:0:s0            the coarser clean image
  gsdrand:d<f>:<e>:s1           the frozen sign-noise probe (one +-e sign per pixel, generator seed 1)
  gsdenc:<tower>~d<f>:<e>:s0    the frozen encoder-level attack (VEAttack loss, PGD-20, step e/4, uniform start
                                with seed 0, projection and 8-bit rounding), computed on the coarser image

Targets then read these PNGs through their own preprocessing (run_eval_rev.py); F3 margins on the coarser clean
image come from run_margin_rev.py --cond gsdclean:d<f>:0:s0.

  python scripts/rev/make_gsd.py --set E_sub300 --factors 2,4 --eps 16
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from attacks.pgd import enc_grad_fn, pgd, random_sign  # noqa: E402
from run_attack import save_png  # noqa: E402

LOG = C.RES / "gsd_log.jsonl"
TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava", "qwen2vl_vit")


def downsample(img: np.ndarray, f: int) -> np.ndarray:
    h, w, _ = img.shape
    return np.asarray(Image.fromarray(img).resize((w // f, h // f), Image.BOX), dtype=np.uint8)


def to_t(img):
    return torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).cuda()


def log(row):
    with LOG.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="E_sub300")
    ap.add_argument("--factors", default="2,4")
    ap.add_argument("--eps", type=int, default=16)
    ap.add_argument("--towers", default=",".join(TOWERS))
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set("earthvqa", a.set)
    keys = P.images("earthvqa", a.set)
    factors = [int(f) for f in a.factors.split(",")]
    # 1) coarser clean images and the sign-noise probe (no model needed)
    for key in keys:
        clean = P.load_clean("earthvqa", key)
        for f in factors:
            pc = C.image_path("earthvqa", key, f"gsdclean:d{f}:0:s0")
            if not pc.exists():
                pc.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(downsample(clean, f)).save(pc, compress_level=1)
            pr = C.image_path("earthvqa", key, f"gsdrand:d{f}:{a.eps}:s1")
            if not pr.exists():
                xd = to_t(np.asarray(Image.open(pc).convert("RGB"), dtype=np.uint8))
                save_png(random_sign(xd, a.eps / 255, seed=1), pr)
    print("clean and noise done", flush=True)
    # 2) encoder-level attacks on the coarser images, one tower at a time
    from data.preprocess import preprocess_for
    from models.vision_towers import SPECS, build_tower
    for name in a.towers.split(","):
        tower = pre = None
        for i, key in enumerate(keys):
            for f in factors:
                cond = f"gsdenc:{name}~d{f}:{a.eps}:s0"
                path = C.image_path("earthvqa", key, cond)
                if path.exists():
                    continue
                if tower is None:
                    tower = build_tower(name, dtype=torch.float32)
                    for prm in tower.parameters():
                        prm.requires_grad_(False)
                    pre = preprocess_for(SPECS[name]["preproc"])
                pc = C.image_path("earthvqa", key, f"gsdclean:d{f}:0:s0")
                xd = to_t(np.asarray(Image.open(pc).convert("RGB"), dtype=np.uint8))
                t0 = time.time()
                with torch.no_grad():
                    h0 = tower(pre(xd))[0].float()
                x, trace = pgd(enc_grad_fn(tower, pre, h0), xd, a.eps / 255, seed=0)
                torch.cuda.synchronize()
                save_png(x, path)
                log({"kind": "gsdenc", "source": name, "factor": f, "image": key, "eps": a.eps, "seed": 0,
                     "side": int(xd.shape[-1]), "linf_8bit": int(((x - xd) * 255).round().abs().max()),
                     "seconds": time.time() - t0, "loss_trace": [round(v, 6) for v in trace]})
            if (i + 1) % 25 == 0 or i + 1 == len(keys):
                print(f"[{i+1}/{len(keys)}] gsdenc {name}", flush=True)
        del tower
        torch.cuda.empty_cache()
    print("done", flush=True)


if __name__ == "__main__":
    main()
