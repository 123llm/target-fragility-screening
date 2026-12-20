"""Post hoc revision experiments (R1; added after the frozen evaluation, never part of the frozen protocol).

Nothing here writes into the frozen S9 / S10 outputs:
  new perturbed images -> data_derived/cache/R1/<kind>/<source>/eps<e>/seed<s>/<dataset>/<image>.png
  new target answers   -> results/R1/eval/<target>.jsonl   (same row schema as results/S9/eval)
  logs                 -> logs/R1/

New condition strings (all "<kind>:<source>:<eps>:s<seed>"):
  surenc:<tower>:<e>:s0   spectrum- and amplitude-matched surrogate (IAAFT) of enc:<tower>:<e>:s0
  sure2e:<lvlm>:<e>:s0    the same for e2e:<lvlm>:<e>:s0
  randk:none:<e>:s<k>     random sign control with generator seed k (the frozen rand:<e> is seed 1)
  e2er:<lvlm>:<e>:s1      A-e2e regenerated with PGD seed 1 (seed retest of the end-to-end attack)
  encmi:<tower>:<e>:s0    A-enc with momentum and input diversity (transfer-enhanced variant)
  ensmi:<a>+<b>:<e>:s0    the same on the sum of the losses of two towers
  randlf:r<side>:<e>:s<k> random sign drawn on the target input grid (side px), nearest-upsampled (R2, make_randlf.py)
  gsdclean:d<f>:0:s0 / gsdrand:d<f>:<e>:s1 / gsdenc:<tower>~d<f>:<e>:s0   coarser-GSD images (R3, make_gsd.py)
Frozen condition strings (clean, rand:<e>, enc:..., e2e:...) resolve to the frozen S9 cache and are read only.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pipeline as P  # noqa: E402

RES = ROOT / "results" / "R1"
CACHE = ROOT / "data_derived" / "cache" / "R1"
LOGS = ROOT / "logs" / "R1"
NEW_KINDS = ("surenc", "sure2e", "randk", "e2er", "encmi", "ensmi", "randlf", "gsdclean", "gsdrand", "gsdenc")
_NEW = re.compile(r"^(" + "|".join(NEW_KINDS) + r"):([^:]+):(\d+):s(\d+)$")


def parse(cond: str) -> dict:
    m = _NEW.match(cond)
    if m:
        return {"kind": m.group(1), "source": m.group(2), "eps": int(m.group(3)), "seed": int(m.group(4)), "new": True}
    return {**P.parse_condition(cond), "new": False}


def image_path(dataset: str, key: str, cond: str) -> Path | None:
    """PNG of a condition (None for clean). New kinds live in the R1 cache, frozen ones in the S9 cache."""
    p = parse(cond)
    if not p["new"]:
        return P.image_path(dataset, key, cond)
    return (CACHE / p["kind"] / p["source"].replace("/", "_") / f"eps{p['eps']}" / f"seed{p['seed']}" / dataset
            / f"{Path(key).stem}.png")


def load_condition(dataset: str, key: str, cond: str):
    import numpy as np
    from PIL import Image
    path = image_path(dataset, key, cond)
    if path is None:
        return P.load_clean(dataset, key)
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)
