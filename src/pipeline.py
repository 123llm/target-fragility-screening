"""Central definitions for the formal (S9+) pipeline: image sets, conditions, file locations, guards.

Condition strings (one perturbation per image, shared by all questions):
  clean                         original image
  rand:<e>                      x + e/255 * sign(N(0,1)), generator seed 1 (shared by all sources)
  enc:<tower>:<e>:s<seed>       A-enc on a source vision tower (VEAttack-style), PGD-20
  e2e:<lvlm>:<e>:s<seed>        A-e2e on a source LVLM (ground-truth CE on design questions), PGD-20
Perturbed images are uint8 PNGs under data_derived/cache/S9/<attack>/<source>/eps<e>/seed<s>/<dataset>/.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# S12 smoke mode (SMOKE=1): every output goes under results/S12_smoke and data_derived/cache/S12_smoke; EarthVQA
# and RSVQA-LR sets (E included) map to the first LIMIT calibration images, the LHRS/RSICD/DIOR supplements are
# truncated to LIMIT items. No evaluation-set image of EarthVQA / RSVQA-LR is touched before the C freeze, and the
# smoke run reports only schema / validity / norm / time / memory aggregates (DECISIONS F6).
SYNTH = os.environ.get("SYNTH") == "1"     # S12 synthetic ground-truth test of the analysis (tests/synth_e2e.py)
SMOKE = os.environ.get("SMOKE") == "1" or SYNTH
_TAG = "S12_synth" if SYNTH else "S12_smoke"
SMOKE_LIMIT = int(os.environ.get("LIMIT") or 2)
BASE = ROOT / "results" / (_TAG if SMOKE else "")
CACHE = ROOT / "data_derived" / "cache" / (_TAG if SMOKE else "S9")
RES = BASE / "S9"
EPHASE_OUT = BASE / "S10" / "e_phase.json"
TABLES = BASE / "tables" if SMOKE else ROOT / "paper" / "tables"
TOWER_OF_FAMILY = {"EVA-ViT-g": "eva_vit_g_blip2opt", "CLIP-L/14-336": "clip_vit_l_llava",
                   "Qwen2-VL-ViT": "qwen2vl_vit"}
FAMILY_OF_TOWER = {v: k for k, v in TOWER_OF_FAMILY.items()}
FAMILY_OF_LVLM = {"llava": "CLIP-L/14-336", "instructblip": "EVA-ViT-g", "blip2opt": "EVA-ViT-g",
                  "blip2t5": "EVA-ViT-g", "minigptv2": "EVA-ViT-g", "qwen2vl": "Qwen2-VL-ViT"}
TARGETS = tuple(FAMILY_OF_LVLM)
PRECISION_VARIANTS = {"llava_fp16": "llava", "blip2opt_nf4": "blip2opt"}
FAMILY_OF_LVLM.update({v: FAMILY_OF_LVLM[b] for v, b in PRECISION_VARIANTS.items()})
E2E_SOURCES = ("blip2opt", "llava", "qwen2vl")
DATASETS = ("earthvqa", "rsvqa_lr", "lhrs", "rsicd", "dior")


# ---------------------------------------------------------------- image sets
def images(dataset: str, set_name: str) -> list[str]:
    """Image keys (strings) of a frozen set. earthvqa: C, E, C_sub150, E_sub300, ...; rsvqa_lr: C, E;
    lhrs: all; rsicd / dior: supplement."""
    if SMOKE:
        return _images(dataset, "C" if dataset in ("earthvqa", "rsvqa_lr") else set_name)[:SMOKE_LIMIT]
    return _images(dataset, set_name)


def _images(dataset: str, set_name: str) -> list[str]:
    if dataset == "earthvqa":
        from data.earthvqa import image_set
        return image_set(set_name)
    if dataset == "rsvqa_lr":
        from data.rsvqa_lr import load_split
        return [str(i) for i in load_split()[set_name]]
    if dataset == "lhrs":
        from data.others import lhrs_items
        return sorted({i["image"] for i in lhrs_items()})
    if dataset == "rsicd":
        from data.others import rsicd_supplement
        return [x["image"] for x in rsicd_supplement()]
    if dataset == "dior":
        from data.others import dior_supplement
        return [o["image"] for o in dior_supplement()]
    raise ValueError(dataset)


def load_clean(dataset: str, key: str) -> np.ndarray:
    if dataset == "earthvqa":
        from data.earthvqa import load_image
        return load_image("Val", key)
    if dataset == "rsvqa_lr":
        from data.rsvqa_lr import load_image
        return load_image(int(key))
    from data import others
    return {"lhrs": others.lhrs_image, "rsicd": others.rsicd_image, "dior": others.dior_image}[dataset](key)


# ---------------------------------------------------------------- conditions
_COND = re.compile(r"^(clean|rand:(\d+)|(enc|e2e):([^:]+):(\d+):s(\d+)(?::k(\d+))?)$")
STEPS = 20   # main PGD budget; a :k<steps> suffix marks strength-audit images only (preregistration strength_audit)


def parse_condition(c: str) -> dict:
    m = _COND.match(c)
    if not m:
        raise ValueError(f"bad condition {c!r}")
    if c == "clean":
        return {"kind": "clean"}
    if m.group(2):
        return {"kind": "rand", "eps": int(m.group(2)), "seed": 1}
    steps = int(m.group(7)) if m.group(7) else STEPS
    if m.group(7) and steps == STEPS:
        raise ValueError(f"{c!r}: the main budget is written without :k")
    return {"kind": m.group(3), "source": m.group(4), "eps": int(m.group(5)), "seed": int(m.group(6)), "steps": steps}


def cond_name(kind: str, eps: int | None = None, source: str | None = None, seed: int = 0, steps: int = STEPS) -> str:
    if kind == "clean":
        return "clean"
    if kind == "rand":
        return f"rand:{eps}"
    return f"{kind}:{source}:{eps}:s{seed}" + ("" if steps == STEPS else f":k{steps}")


def image_path(dataset: str, key: str, condition: str) -> Path | None:
    """Path of a perturbed PNG (None for clean: use load_clean)."""
    p = parse_condition(condition)
    if p["kind"] == "clean":
        return None
    stem = Path(key).stem
    if p["kind"] == "rand":
        return CACHE / "rand" / "none" / f"eps{p['eps']}" / "seed1" / dataset / f"{stem}.png"
    name = f"{stem}.png" if p["steps"] == STEPS else f"{stem}.steps{p['steps']}.png"
    return CACHE / p["kind"] / p["source"].replace("/", "_") / f"eps{p['eps']}" / f"seed{p['seed']}" / dataset / name


def load_condition(dataset: str, key: str, condition: str) -> np.ndarray:
    from PIL import Image
    path = image_path(dataset, key, condition)
    if path is None:
        return load_clean(dataset, key)
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def source_family(source: str) -> str:
    return FAMILY_OF_TOWER.get(source) or FAMILY_OF_LVLM[source]


# ---------------------------------------------------------------- guards
SELECTIONS = BASE / "S4C" / "selections.json"
FREEZE_LOG = BASE / "freeze_log_smoke.md" if SMOKE else ROOT / "DECISIONS.md"


def require_c_freeze():
    """E-phase guard (preregistration.yaml execution_order): selections.json must exist and its sha256
    must already be logged in DECISIONS.md."""
    if not SELECTIONS.exists():
        raise RuntimeError("C-phase selections not frozen: results/S4C/selections.json missing")
    sha = hashlib.sha256(SELECTIONS.read_bytes()).hexdigest()
    if not FREEZE_LOG.exists() or sha not in FREEZE_LOG.read_text():
        raise RuntimeError(f"selections.json sha256 {sha} not logged in {FREEZE_LOG.name}")
    return sha


def guard_set(dataset: str, set_name: str):
    """Any run touching an evaluation set (E*, RSVQA-LR E) requires the C-phase freeze."""
    if set_name.startswith("E"):
        require_c_freeze()


def vram_guard(frac: float = 0.95):
    """Cap the PyTorch allocator at frac of the dedicated VRAM. Under WSL2 the Windows driver otherwise
    silently spills allocations into shared host memory (sysmem fallback): runs then continue at a
    fraction of the speed instead of failing. With the cap an overflow raises OutOfMemoryError.

    Also forces true float32 (DECISIONS F10): PyTorch's default cudnn.allow_tf32=True ran the fp32 towers'
    patch-embedding convs in TF32 (Qwen sigma_max 5.3e-2 off the float64 value on the pilot image). Convs in
    the fp16/bf16 LVLMs are unaffected by these flags."""
    import torch
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(frac)
