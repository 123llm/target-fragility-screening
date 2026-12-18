"""Checks the frozen S4 EarthVQA split (data_derived/splits/S4_earthvqa.json).

1. file sha256 equals the value frozen in configs/preregistration.yaml
2. C, E disjoint, together = permutation[300:], disjoint from the used prefix [0, 300)
3. per image: design/evaluation disjoint; regenerating with split_image() is identical
4. per (Type, Answer) stratum: n_design == floor(n/3) (so evaluation >= design)
5. no free-text question in any objective set; every E image has >= 5 evaluation yes/no
Usage: python tests/test_s4_splits.py   (exit code 1 on failure)
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data.earthvqa import load_qa  # noqa: E402
from s4_make_splits import OUT, PERM, answer_kind, split_image  # noqa: E402


def frozen_sha():
    m = re.search(r"earthvqa_split_sha256:\s*([0-9a-f]{64})", (ROOT / "configs" / "preregistration.yaml").read_text())
    return m.group(1) if m else None


def main():
    fails = []
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    if sha != frozen_sha():
        fails.append(f"sha256 {sha} != frozen {frozen_sha()}")
    d = json.loads(OUT.read_text())
    perm = json.loads(PERM.read_text())["images"]
    C, E = d["C"], d["E"]
    if set(C) & set(E) or C + E != perm[300:] or (set(C) | set(E)) & set(perm[:300]):
        fails.append("image sets not as frozen")
    qa = load_qa("Val")
    for name in C + E:
        r, qs = d["questions"][name], qa[name]
        if set(r["design"]) & set(r["evaluation"]):
            fails.append(f"{name}: design/eval overlap")
        if (r["design"], r["evaluation"]) != split_image(name, qs):
            fails.append(f"{name}: not reproducible")
        n_all, n_des = Counter(), Counter()
        for i in r["design"] + r["evaluation"]:
            if answer_kind(qs[i]) is None:
                fails.append(f"{name}: free-text q{i} in objective set")
            key = (qs[i]["Type"], str(qs[i]["Answer"]))
            n_all[key] += 1
            n_des[key] += i in r["design"]
        if any(n_des[k] != n_all[k] // 3 for k in n_all):
            fails.append(f"{name}: stratum proportion violated")
        if name in E and sum(r["kind"][str(i)] == "yesno" for i in r["evaluation"]) < 5:
            fails.append(f"{name}: <5 evaluation yes/no")
    print("FAIL" if fails else "PASS", f"({len(C)} C + {len(E)} E images checked)")
    for f in fails[:20]:
        print("  ", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
