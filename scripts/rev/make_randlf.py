"""Resolution-matched random-sign control (R2, post hoc; never part of the frozen protocol).

The frozen control rand:<e> draws an independent +-e sign per source pixel. After the targets' antialiased resize
from 1024 px to 224-448 px most of its energy averages out (about 3.7% of the RMS reaches a 224 px encoder), so F4
probes the target with a much weaker perturbation than the attacks deliver. randlf draws the sign pattern on the
target's own input grid (side s = 224, 336 or 448) with the same generator seed as the frozen control (1), expands it
to the source image by nearest-neighbour upsampling and adds it with the same L_inf budget:

    x' = round(clip(x + e/255 * up_nearest(sign(randn(1, 3, s, s; seed))), 0, 1) * 255) / 255

so the perturbation that survives the resize has (almost) the full +-e amplitude. As for the frozen control, the
pattern is the same for every image. Condition string: randlf:r<s>:<e>:s<seed>.

  python scripts/rev/make_randlf.py --dataset earthvqa --set E --sides 224,336,448 --eps 16
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from attacks.pgd import to_grid  # noqa: E402
from make_controls import retained_rms  # noqa: E402

LOG = C.RES / "controls_log.jsonl"


def pattern(side: int, h: int, w: int, seed: int, dev: str) -> torch.Tensor:
    g = torch.Generator(device=dev).manual_seed(seed)
    z = torch.sign(torch.randn((1, 3, side, side), generator=g, device=dev))
    return F.interpolate(z, size=(h, w), mode="nearest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("earthvqa", "rsvqa_lr"))
    ap.add_argument("--set", required=True)
    ap.add_argument("--sides", default="224,336,448")
    ap.add_argument("--eps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    P.guard_set(a.dataset, a.set)
    dev = "cuda"
    keys = P.images(a.dataset, a.set)
    sides = [int(s) for s in a.sides.split(",")]
    pats, logged = {}, set()
    for i, key in enumerate(keys):
        t0 = time.time()
        x01 = None
        for s in sides:
            cond = f"randlf:r{s}:{a.eps}:s{a.seed}"
            path = C.image_path(a.dataset, key, cond)
            if path.exists():
                continue
            if x01 is None:
                x01 = torch.from_numpy(P.load_clean(a.dataset, key)).permute(2, 0, 1)[None].float().div(255).to(dev)
            _, _, h, w = x01.shape
            if (s, h, w) not in pats:
                pats[(s, h, w)] = pattern(s, h, w, a.seed, dev)
            xr = to_grid(x01 + a.eps / 255 * pats[(s, h, w)])
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((xr[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy(), mode="RGB").save(
                path, compress_level=1)
            if (s, h, w) not in logged:          # one row per pattern: energy that survives the targets' resize
                d = (xr - x01)[0] * 255
                row = {"kind": "randlf", "source": f"r{s}", "dataset": a.dataset, "image": key, "eps": a.eps,
                       "seed": a.seed, "linf_sur": int(d.round().abs().max()), "rms_sur": retained_rms(d)}
                with LOG.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                logged.add((s, h, w))
        if (i + 1) % 100 == 0 or i + 1 == len(keys):
            print(f"[{i+1}/{len(keys)}] {a.dataset}/{key} {time.time()-t0:.2f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
