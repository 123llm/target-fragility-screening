"""F3 target margin m_T on CLEAN images (S8/S9): one clean query of the target, first-answer-token logits.

For every evaluation yes/no question: logit_yes / logit_no = max over the class surface variants
(src/models/lvlm.class_ids), margin_correct = logit(GT class) - logit(other class).
Image-level aggregates (m_med / m_min / frac_lt1 over target-clean-correct questions) are formed at
analysis time from these rows and the clean eval rows. No attack output is read.
  python scripts/run_margin.py --target llava --dataset earthvqa --set C
Output: results/S9/margin/<target>.jsonl  {target, dataset, image, qids, gt, logit_yes, logit_no, margin_correct}
"""
import argparse
import json
import time
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pipeline as P  # noqa: E402
from run_eval import BATCH, items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=P.TARGETS)
    ap.add_argument("--dataset", required=True, choices=("earthvqa", "rsvqa_lr"))
    ap.add_argument("--set", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set(a.dataset, a.set)
    out = P.RES / "margin" / f"{a.target}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["dataset"], r["image"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    from models import lvlm
    m = lvlm.load(a.target)
    keys = P.images(a.dataset, a.set)[:a.limit]
    for i, key in enumerate(keys):
        if (a.dataset, key) in done:
            continue
        t0 = time.time()
        its = items(a.dataset, key, "yesno")
        img = Image.fromarray(P.load_clean(a.dataset, key))
        ly, ln = [], []
        for s in range(0, len(its), BATCH):
            lg = m.first_logits(img, [x[1] for x in its[s:s + BATCH]])
            ly += lg[:, m.class_ids["Yes"]].max(1).values.tolist()
            ln += lg[:, m.class_ids["No"]].max(1).values.tolist()
        gt = [x[2] for x in its]
        row = {"target": a.target, "dataset": a.dataset, "image": key, "qids": [x[0] for x in its], "gt": gt,
               "class_ids": m.class_ids, "logit_yes": ly, "logit_no": ln,
               "margin_correct": [(y - n) if g == "Yes" else (n - y) for y, n, g in zip(ly, ln, gt)]}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{len(keys)}] margin {a.target} {a.dataset}/{key} {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
