"""RSVQA-LR adapter (read-only on datasets/RSVQA-LR).

Enforced facts (S1/S5, results/S5/geo_audit.json):
* each split image JSON lists all 772 ids, only its own ``active`` entries are complete
  -> merge the three files by id;
* GeoTIFF EPSG:3857; JSON ``upperleft_map_x`` == left edge, ``upperleft_map_y`` == BOTTOM edge;
* ground distance = projected distance * cos(latitude);
* frozen geographic split: data_derived/splits/S5_rsvqa_lr.json (5 km buffer).
Evaluation questions (S6 addendum, DECISIONS F4): per image at most 20 yes/no questions,
stratified by type (presence / comp) with default_rng([0, img_id]); first ceil(20 * share)
per type, then trimmed to 20 in type order.
"""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile

DATASETS = Path("/home/llm123/paper/LVLM/datasets")
LR = DATASETS / "RSVQA-LR"
ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data_derived" / "splits" / "S5_rsvqa_lr.json"
SPLIT_SHA256 = "9f8ad4289f0b5bfff01f8004c2cc62e3d6d1b0ef75607b9a7bea7ae2583f09f4"
BUFFER_KM = 5.0
MAX_EVAL_YN = 20
R_EARTH = 6378137.0
KIND = {"presence": "yesno", "comp": "yesno", "rural_urban": "rural_urban", "count": "integer"}


@lru_cache(maxsize=1)
def records() -> dict[int, dict]:
    recs = {}
    for split in ("train", "val", "test"):
        for e in json.loads((LR / f"LR_split_{split}_images.json").read_text())["images"]:
            if e.get("active"):
                if e["id"] in recs:
                    raise ValueError(f"id {e['id']} active in two splits")
                recs[e["id"]] = {**e, "split": split}
    if len(recs) != 772:
        raise ValueError(f"expected 772 merged records, got {len(recs)}")
    return recs


@lru_cache(maxsize=1)
def all_questions() -> dict[int, list[dict]]:
    """{img_id: [{'qid', 'type', 'kind', 'question', 'answer'}]} with yes/no answers normalised to Yes/No."""
    ans = {a["id"]: a["answer"] for a in json.loads((LR / "all_answers.json").read_text())["answers"]}
    out: dict[int, list[dict]] = {}
    for q in json.loads((LR / "all_questions.json").read_text())["questions"]:
        if not q.get("active"):
            continue
        if len(q["answers_ids"]) != 1:
            raise ValueError(f"question {q['id']} has {len(q['answers_ids'])} answers")
        a = ans[q["answers_ids"][0]]
        kind = KIND[q["type"]]
        if kind == "yesno":
            a = {"yes": "Yes", "no": "No"}[a]
        elif kind == "rural_urban":
            a = {"rural": "Rural", "urban": "Urban"}[a]
        out.setdefault(q["img_id"], []).append({"qid": q["id"], "type": q["type"], "kind": kind,
                                                "question": q["question"], "answer": a})
    return out


def evaluation_questions(img_id: int) -> list[dict]:
    qs = [q for q in all_questions()[img_id] if q["kind"] == "yesno"]
    rng = np.random.default_rng([0, img_id])
    by_type = {t: [q for q in qs if q["type"] == t] for t in ("presence", "comp")}
    out = []
    for t, items in by_type.items():
        k = math.ceil(MAX_EVAL_YN * len(items) / len(qs))
        out += [items[j] for j in rng.permutation(len(items))[:k]]
    return sorted(out[:MAX_EVAL_YN], key=lambda q: q["qid"])


def footprint(img_id: int) -> dict:
    with tifffile.TiffFile(LR / "Images_LR" / f"{img_id}.tif") as t:
        p = t.pages[0]
        sx, sy, _ = p.tags[33550].value
        tp = p.tags[33922].value
        gk = p.tags[34735].value
        h, w = p.shape[:2]
    keys = {gk[4 + 4 * i]: gk[4 + 4 * i + 3] for i in range(gk[3])}
    if keys.get(3072) != 3857:
        raise ValueError(f"{img_id}: ProjectedCSType {keys.get(3072)} != 3857")
    left, top = tp[3] - tp[0] * sx, tp[4] + tp[1] * sy
    fp = {"left": left, "right": left + w * sx, "top": top, "bottom": top - h * sy}
    r = records()[img_id]
    if abs(r["upperleft_map_x"] - fp["left"]) > 1e-3 or abs(r["upperleft_map_y"] - fp["bottom"]) > 1e-3:
        raise ValueError(f"{img_id}: JSON corner does not match (left, BOTTOM) of the GeoTIFF")
    fp["lat"] = math.degrees(2 * math.atan(math.exp((top + fp["bottom"]) / 2 / R_EARTH)) - math.pi / 2)
    return fp


def load_image(img_id: int) -> np.ndarray:
    arr = tifffile.imread(LR / "Images_LR" / f"{img_id}.tif")
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{img_id}: unexpected array {arr.dtype} {arr.shape}")
    return arr


def load_split(verify: bool = True) -> dict:
    raw = SPLIT.read_bytes()
    if verify and hashlib.sha256(raw).hexdigest() != SPLIT_SHA256:
        raise RuntimeError(f"{SPLIT} sha256 mismatch")
    return json.loads(raw)


@lru_cache(maxsize=1)
def geo_components(buffer_km: float = BUFFER_KM) -> dict[int, int]:
    """{img_id: component index} of the ground-gap <= buffer conflict graph (bootstrap unit, DECISIONS F1)."""
    ids = sorted(records())
    fps = [footprint(i) for i in ids]
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            A, B = fps[a], fps[b]
            dx = max(0.0, max(A["left"], B["left"]) - min(A["right"], B["right"]))
            dy = max(0.0, max(A["bottom"], B["bottom"]) - min(A["top"], B["top"]))
            k = math.cos(math.radians((A["lat"] + B["lat"]) / 2))
            if math.hypot(dx, dy) * k / 1000.0 <= buffer_km:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    roots = sorted({find(i) for i in range(len(ids))})
    idx = {r: k for k, r in enumerate(roots)}
    return {ids[i]: idx[find(i)] for i in range(len(ids))}
