"""Data access for the A+F study.

Read-only with respect to /home/llm123/paper/LVLM/datasets.

Key facts enforced here (all established by direct measurement in S1 and
re-verified in S3):

* EarthVQA QA JSON is ``{image_name: [ {Type, Question, Answer}, ... ]}``.
  The **Test** split keeps the same field names but ``Answer`` is the empty
  string for all 63,216 items. We assert on that so a silent failure is
  impossible.
* EarthVQA images are all 1024x1024 RGB PNG with extensions matching content
  (no magic-byte mismatch, unlike LHRS-Bench).
* Cost: only the images are loaded here; QA parsing is deliberately separate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATASETS = Path("/home/llm123/paper/LVLM/datasets")
EARTHVQA = DATASETS / "EarthVQA"

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_qa(split: str) -> dict[str, list[dict]]:
    """Return the raw ``{image_name: [qa, ...]}`` mapping for a split."""
    path = EARTHVQA / f"{split}_QA.json"
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected dict, got {type(data).__name__}")

    first = next(iter(data.values()))[0]
    if set(first) != {"Type", "Question", "Answer"}:
        raise ValueError(f"{path}: unexpected QA fields {sorted(first)}")

    if split == "Test":
        # Non-negotiable guard: Test has no ground-truth answers.
        n_ans = sum(1 for qas in data.values() for q in qas if q["Answer"] != "")
        if n_ans:
            raise ValueError(f"Test split unexpectedly has {n_ans} non-empty answers")
    return data


def image_dir(split: str) -> Path:
    return EARTHVQA / split / "images_png"


def list_images(split: str) -> list[str]:
    return sorted(p.name for p in image_dir(split).glob("*.png"))


def load_image(split: str, name: str) -> np.ndarray:
    """Load an 8-bit RGB HWC uint8 array. This is the *attack-space* image."""
    with Image.open(image_dir(split) / name) as im:
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im, dtype=np.uint8)


def subtract_mean(mean: tuple[float, float, float]) -> tuple[float, float, float]:
    """CLIP preprocessors subtract the un-normalised mean then normalise."""
    return tuple(m * 255.0 for m in mean)


class ClipPreprocess:
    """Reproduce a CLIP-family preprocessing pipeline on a uint8 HWC image.

    Implemented explicitly (rather than via HF AutoImageProcessor) so that the
    exact resize / crop / normalise operators are auditable, and so that the
    *same original pixel space* used for the perturbation is well defined.
    """

    def __init__(self, size: int, mean=_CLIP_MEAN, std=_CLIP_STD, crop: bool = False):
        self.size = size
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.crop = crop

    def __call__(self, img_uint8: np.ndarray, device="cuda", dtype=torch.float16) -> torch.Tensor:
        im = Image.fromarray(img_uint8, mode="RGB")
        if self.crop:
            # resize shortest edge then centre-crop (LLaVA / CLIP ViT-L-336)
            w, h = im.size
            short, long_ = min(w, h), max(w, h)
            scale = self.size / short
            nw, nh = round(w * scale), round(h * scale)
            im = im.resize((nw, nh), Image.BICUBIC)
            left = (nw - self.size) // 2
            top = (nh - self.size) // 2
            im = im.crop((left, top, left + self.size, top + self.size))
        else:
            im = im.resize((self.size, self.size), Image.BICUBIC)

        arr = np.asarray(im, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1)
        x = (x - self.mean) / self.std
        return x.unsqueeze(0).to(device=device, dtype=dtype)


# ---------------------------------------------------------------- S4/S6 additions
ROOT = Path(__file__).resolve().parents[2]
S4_SPLIT = ROOT / "data_derived" / "splits" / "S4_earthvqa.json"
S4_SPLIT_SHA256 = "d73be5c72201f49523d86f429274e762cba0a1b1271e6d47111cbf5c7a866833"
_S4_CACHE: dict = {}


def load_s4_split(verify: bool = True) -> dict:
    """Frozen S4 split (DECISIONS.md P3): {'C': [...], 'E': [...], 'questions': {name: {design, evaluation, kind}}}."""
    if "d" not in _S4_CACHE:
        raw = S4_SPLIT.read_bytes()
        if verify:
            import hashlib
            sha = hashlib.sha256(raw).hexdigest()
            if sha != S4_SPLIT_SHA256:
                raise RuntimeError(f"{S4_SPLIT} sha256 {sha} != frozen {S4_SPLIT_SHA256}")
        _S4_CACHE["d"] = json.loads(raw)
    return _S4_CACHE["d"]


def image_set(name: str) -> list[str]:
    """'C', 'E' or a frozen subset ('C_sub150', 'E_sub200', 'E_sub300', 'E_sub400')."""
    d = load_s4_split()
    base, _, sub = name.partition("_sub")
    imgs = d[base]
    return imgs[:int(sub)] if sub else imgs


def questions(name: str, part: str, kinds=("yesno",)) -> list[dict]:
    """Val questions of image name in part ('design'|'evaluation') whose answer kind is in kinds.
    Each item: {'qid': index in the Val list, 'kind', 'Type', 'Question', 'Answer'}."""
    rec = load_s4_split()["questions"][name]
    qa = _val_qa()[name]
    return [{"qid": i, "kind": rec["kind"][str(i)], **qa[i]} for i in rec[part] if rec["kind"][str(i)] in kinds]


def urban_rural(name: str) -> str:
    """EarthVQA paper: urban images carry 42 QAs, rural 29 (verified in S5 against the Rural/Urban answers)."""
    n = len(_val_qa()[name])
    if n not in (29, 42):
        raise ValueError(f"{name}: {n} QAs, expected 29 or 42")
    return "urban" if n == 42 else "rural"


def _val_qa():
    if "val" not in _S4_CACHE:
        _S4_CACHE["val"] = load_qa("Val")
    return _S4_CACHE["val"]
