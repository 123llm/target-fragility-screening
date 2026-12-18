"""LHRS-Bench, RSICD and DIOR-RSVG adapters (read-only on datasets/).

LHRS-Bench: 108 images / 690 MCQs; answers like "C."; 2-4 options in a "A. x; B. y; ..." string;
  19 files in imgs_png/ named .PNG are JPEG -> opened by content (PIL), format checked by magic bytes.
RSICD: 10,921 images x 5 captions; supplement = test split, seed-0 permutation prefix 300 (P3).
DIOR-RSVG: Pascal-VOC XML; split files list GLOBAL OBJECT indices enumerated like the official
  loader (RSVG-pytorch data_loader.py): XML paths sorted, objects in document order, one counter.
  Supplement = test objects grouped by image, one object per image chosen with
  default_rng([0, crc32(filename)]), images permuted with default_rng(0), prefix 300 (P3).
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

DATASETS = Path("/home/llm123/paper/LVLM/datasets")
LHRS = DATASETS / "LHRS-Bench"
RSICD = DATASETS / "RSICD"
DIOR = DATASETS / "DIOR-RSVG"
SUPPLEMENT_N = 300


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


# ---------------------------------------------------------------- LHRS-Bench
def magic_format(path: Path) -> str:
    head = path.read_bytes()[:8]
    return "png" if head.startswith(b"\x89PNG") else "jpeg" if head.startswith(b"\xff\xd8") else "other"


def parse_choices(s: str) -> list[tuple[str, str]]:
    """'A. Factory; B. Park; C. Farm; D. Forest.' -> [('A','Factory'), ...] (2-4 options)."""
    parts = re.findall(r"([A-D])\.\s*(.*?)(?=;\s*[A-D]\.|\.?\s*$)", s.strip())
    if not 2 <= len(parts) <= 4 or [p[0] for p in parts] != list("ABCD"[:len(parts)]):
        raise ValueError(f"unparseable choices: {s!r}")
    return [(k, v.strip().rstrip(".")) for k, v in parts]


@lru_cache(maxsize=1)
def lhrs_items() -> list[dict]:
    d = json.loads((LHRS / "qa.json").read_text())
    out = []
    for img in d["data"]:
        for j, q in enumerate(img["qa_pairs"]):
            ans = q["answer"].strip()
            if not re.fullmatch(r"[A-D]\.", ans):
                raise ValueError(f"{img['filename']}#{j}: answer {ans!r}")
            ch = parse_choices(q["choices"])
            if ans[0] not in {c[0] for c in ch}:
                raise ValueError(f"{img['filename']}#{j}: answer outside choices")
            out.append({"image": img["filename"], "idx": j, "question": q["question"], "choices": ch,
                        "answer": ans[0], "types": q["type"]})
    if len(out) != d["qa_num"] or len({o["image"] for o in out}) != d["img_num"]:
        raise ValueError("LHRS counts differ from the declared img_num / qa_num")
    return out


def lhrs_image(filename: str) -> np.ndarray:
    return _rgb(LHRS / "imgs_png" / filename)     # PIL decodes by content; .PNG-named JPEGs are fine


# ---------------------------------------------------------------- RSICD
@lru_cache(maxsize=1)
def rsicd_items() -> list[dict]:
    return json.loads((RSICD / "dataset_rsicd.json").read_text())["images"]


def rsicd_supplement() -> list[dict]:
    test = sorted((x for x in rsicd_items() if x["split"] == "test"), key=lambda x: x["filename"])
    order = np.random.default_rng(0).permutation(len(test))[:SUPPLEMENT_N]
    return [{"image": test[i]["filename"], "refs": [s["raw"] for s in test[i]["sentences"]]} for i in order]


def rsicd_image(filename: str) -> np.ndarray:
    return _rgb(RSICD / "RSICD_images" / filename)


# ---------------------------------------------------------------- DIOR-RSVG
@lru_cache(maxsize=1)
def dior_objects() -> list[dict]:
    objs = []
    for xml in sorted((DIOR / "Annotations").glob("*.xml")):
        root = ET.parse(xml).getroot()
        fname = root.find("./filename").text
        w, h = int(root.find("./size/width").text), int(root.find("./size/height").text)
        for member in root.findall("object"):
            bb = member.find("bndbox")
            box = [int(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            objs.append({"index": len(objs), "image": fname, "width": w, "height": h,
                         "box": box, "text": member.find("description").text, "name": member.find("name").text})
    return objs


def dior_split(split: str) -> list[int]:
    return [int(l) for l in (DIOR / f"{split}.txt").read_text().split()]


def dior_supplement() -> list[dict]:
    objs = dior_objects()
    by_img: dict[str, list[dict]] = {}
    for k in dior_split("test"):
        by_img.setdefault(objs[k]["image"], []).append(objs[k])
    names = sorted(by_img)
    pick = [by_img[n][np.random.default_rng([0, zlib.crc32(n.encode())]).integers(len(by_img[n]))] for n in names]
    order = np.random.default_rng(0).permutation(len(pick))[:SUPPLEMENT_N]
    return [pick[i] for i in order]


def dior_image(filename: str) -> np.ndarray:
    return _rgb(DIOR / "JPEGImages" / filename)
