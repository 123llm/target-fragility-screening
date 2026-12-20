"""F3 margins (clean query, first-answer-token logits) for an R1 target; identical computation to the frozen
scripts/run_margin.py, but rows go to results/R1/margin/<target>.jsonl.
  python scripts/rev/run_margin_rev.py --target internvl25 --dataset earthvqa --set E_sub600
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from run_eval import BATCH, items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--dataset", required=True, choices=("earthvqa", "rsvqa_lr"))
    ap.add_argument("--set", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cond", default=None, help="R3: margins on a condition image (e.g. gsdclean:d2:0:s0)")
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set(a.dataset, a.set)
    tag = "" if a.cond is None else "@" + a.cond.replace(":", "_").replace("~", "-")
    # condition margins go to margin_cond/, never to margin/ (the analysis store reads every file there)
    out = C.RES / ("margin" if a.cond is None else "margin_cond") / f"{a.target}{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["dataset"], r["image"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    from models import lvlm
    if a.target == "internvl25":
        import internvl_target
        internvl_target.register()
    if a.target in ("qwen25vl", "earthdial", "earthdial_sw", "geochat_sw", "vhm"):   # R2/R3 targets (new_targets.py)
        import new_targets
        new_targets.register()
    m = lvlm.load(a.target)
    keys = P.images(a.dataset, a.set.split("@")[0])[:a.limit]
    for i, key in enumerate(keys):
        if (a.dataset, key) in done:
            continue
        t0 = time.time()
        its = items(a.dataset, key, "yesno")
        img = Image.fromarray(P.load_clean(a.dataset, key) if a.cond is None else C.load_condition(a.dataset, key, a.cond))
        ly, ln = [], []
        for s in range(0, len(its), BATCH):
            lg = m.first_logits(img, [x[1] for x in its[s:s + BATCH]])
            ly += lg[:, m.class_ids["Yes"]].max(1).values.tolist()
            ln += lg[:, m.class_ids["No"]].max(1).values.tolist()
        gt = [x[2] for x in its]
        row = {"target": a.target, "dataset": a.dataset, "image": key, "condition": a.cond or "clean", "qids": [x[0] for x in its], "gt": gt,
               "class_ids": m.class_ids, "logit_yes": ly, "logit_no": ln,
               "margin_correct": [(y - n) if g == "Yes" else (n - y) for y, n, g in zip(ly, ln, gt)]}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{len(keys)}] margin {a.target} {a.dataset}/{key} {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
