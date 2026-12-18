"""S4 pre-registration: freeze the EarthVQA image sets and the per-image design/evaluation question split.

Reads only the frozen image permutation and the Val QA JSON (question types / answers);
no model output or attack result is read.

Image sets (indices into data_derived/splits/S3_probe_images.json["images"]):
  [0, 300)    used by S3 exploration + S3-R2 confirmation -> excluded forever
  C = [300, 600)   calibration (eps*, best-baseline / variant selection, prompt validity)
  E = [600, 1669)  evaluation (all N1-N3 / D1 tests)
Question split (objective types only; free text never enters a main indicator):
  strata = (Type, Answer); within a stratum, permute with default_rng([0, crc32(image)]);
  the first floor(n/3) questions are design, the rest evaluation (eval >= design per stratum).
Outputs: data_derived/splits/S4_earthvqa.json  (+ sha256 printed)
Usage:   python scripts/s4_make_splits.py
"""
import hashlib
import json
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.earthvqa import load_qa  # noqa: E402

PERM = ROOT / "data_derived" / "splits" / "S3_probe_images.json"
OUT = ROOT / "data_derived" / "splits" / "S4_earthvqa.json"
USED, C_END = 300, 600
AREA = re.compile(r"^\d{1,3}%-\d{1,3}%$")


def answer_kind(q):
    """Objective answer kinds with a frozen parser; None = free text (excluded)."""
    a = q["Answer"]
    if a in ("Yes", "No"):
        return "yesno"
    if a in ("Rural", "Urban"):
        return "rural_urban"
    if isinstance(a, int) or (isinstance(a, str) and a.isdigit()):
        return "integer"
    if isinstance(a, str) and AREA.match(a):
        return "area_interval"
    return None


def split_image(name, qs):
    strata = defaultdict(list)
    for i, q in enumerate(qs):
        k = answer_kind(q)
        if k is not None:
            strata[(q["Type"], str(q["Answer"]))].append(i)
    rng = np.random.default_rng([0, zlib.crc32(name.encode())])
    design, evaluation = [], []
    for key in sorted(strata):
        idx = [strata[key][j] for j in rng.permutation(len(strata[key]))]
        nd = len(idx) // 3
        design += idx[:nd]
        evaluation += idx[nd:]
    return sorted(design), sorted(evaluation)


def main():
    perm = json.loads(PERM.read_text())["images"]
    assert len(perm) == 1669 and len(set(perm)) == 1669
    qa = load_qa("Val")
    C, E = perm[USED:C_END], perm[C_END:]
    rec, stats = {}, defaultdict(Counter)
    for name in C + E:
        qs = qa[name]
        d, e = split_image(name, qs)
        rec[name] = {"design": d, "evaluation": e,
                     "kind": {str(i): answer_kind(qs[i]) for i in d + e}}
        for part, idx in (("design", d), ("evaluation", e)):
            for i in idx:
                stats[part][answer_kind(qs[i])] += 1
    eval_yn = np.array([sum(rec[n]["kind"][str(i)] == "yesno" for i in rec[n]["evaluation"]) for n in E])
    out = {"rule": __doc__.split("Outputs:")[0].strip(), "permutation_file": str(PERM.relative_to(ROOT)),
           "excluded_used_prefix": [0, USED], "C": C, "E": E, "questions": rec}
    OUT.write_text(json.dumps(out))
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print("C", len(C), "E", len(E), "overlap_with_used", len(set(C + E) & set(perm[:USED])))
    print("question counts", {k: dict(v) for k, v in stats.items()})
    print("E eval yes/no per image: mean %.2f, pct[5,25,50,75,95] %s, frac<5 %.4f"
          % (eval_yn.mean(), np.percentile(eval_yn, [5, 25, 50, 75, 95]).tolist(), np.mean(eval_yn < 5)))
    print("wrote", OUT, "sha256", sha)


if __name__ == "__main__":
    main()
