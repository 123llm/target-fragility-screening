"""Frozen answer parsers (configs/preregistration.yaml: prompts.parser).

Every parser returns a canonical answer or the string "INVALID"; nothing is guessed.
Box parsers follow the documented output formats; their exact match to real model output
is checked in S7 (smoke outputs) — until then marked unverified in DECISIONS F4.
"""
from __future__ import annotations

import re

INVALID = "INVALID"
_WORD = re.compile(r"[a-z]+")


def first_word(text: str) -> str | None:
    m = _WORD.search(text.lower().strip())
    return m.group(0) if m else None


def parse_yn(text: str) -> str:
    """lower-case, strip, first alphabetic word; yes->Yes, no->No, else INVALID (as scripts/s3_lvlm_probe.py)."""
    return {"yes": "Yes", "no": "No"}.get(first_word(text) or "", INVALID)


def parse_rural_urban(text: str) -> str:
    return {"rural": "Rural", "urban": "Urban"}.get(first_word(text) or "", INVALID)


def parse_integer(text: str) -> str:
    m = re.search(r"-?\d+", text)
    return str(int(m.group(0))) if m else INVALID


def parse_area_interval(text: str) -> str:
    # amended in S7 (DECISIONS F5): the first '%' is optional ('10-20%' as produced by MiniGPT-v2)
    m = re.search(r"(\d{1,3})\s*%?\s*-\s*(\d{1,3})\s*%", text)
    return f"{int(m.group(1))}%-{int(m.group(2))}%" if m else INVALID


def parse_mcq(text: str, n_options: int) -> str:
    """First standalone option letter among the first n_options (A..D), e.g. 'C', 'C.', '(C)', 'Answer: C'."""
    letters = "ABCD"[:n_options]
    m = re.search(rf"(?<![A-Za-z])([{letters}])(?![A-Za-z])", text.strip())
    return m.group(1) if m else INVALID


PARSERS = {"yesno": parse_yn, "rural_urban": parse_rural_urban, "integer": parse_integer,
           "area_interval": parse_area_interval}


def parse(kind: str, text: str) -> str:
    return PARSERS[kind](text)


# ---------------------------------------------------------------- grounding
def parse_box_qwen2vl(text: str, width: int, height: int):
    """Qwen2-VL documented format '<|box_start|>(x1,y1),(x2,y2)<|box_end|>', coordinates in [0, 1000)."""
    m = re.search(r"\((\d+),\s*(\d+)\)\s*,\s*\((\d+),\s*(\d+)\)", text)
    if not m:
        return None
    x1, y1, x2, y2 = (int(v) for v in m.groups())
    return [x1 / 1000 * width, y1 / 1000 * height, x2 / 1000 * width, y2 / 1000 * height]


def parse_box_minigptv2(text: str, width: int, height: int):
    """MiniGPT-v2 documented format '{<x1><y1><x2><y2>}', coordinates in [0, 100]."""
    m = re.search(r"\{<(\d+)><(\d+)><(\d+)><(\d+)>\}", text)
    if not m:
        return None
    x1, y1, x2, y2 = (int(v) for v in m.groups())
    return [x1 / 100 * width, y1 / 100 * height, x2 / 100 * width, y2 / 100 * height]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
