"""Exploratory remote-sensing target GeoChat-7B (added after the evaluation; NOT pre-registered; DECISIONS F20).

Queries GeoChat on the ARCHIVED clean and attacked EarthVQA images at eps* = 16/255 (no new attack is run) and records
the clean first-token margins, with exactly the question lists, prompt suffix, batching and parser of the other
targets (scripts/run_eval.py, scripts/run_margin.py). Output goes to results/S11_geochat/ so that the pre-registered
row store (results/S9) and every pre-registered analysis stay untouched. Resumable.
  python scripts/run_geochat.py --what margin --set C
  python scripts/run_geochat.py --what eval   --set E
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pipeline as P  # noqa: E402
from eval import parsers as ps  # noqa: E402
from run_eval import BATCH, done_keys, items  # noqa: E402

OUT = ROOT / "results" / "S11_geochat"
EPS = 16
ENC = [P.cond_name("enc", EPS, t, 0) for t in P.TOWER_OF_FAMILY.values()]
E2E = [P.cond_name("e2e", EPS, s, 0) for s in P.E2E_SOURCES]


def conditions(set_name, key, e2e_keys):
    return ["clean", P.cond_name("rand", EPS)] + ENC + (E2E if key in e2e_keys else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=("eval", "margin"), required=True)
    ap.add_argument("--set", choices=("C", "E"), required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set("earthvqa", a.set)
    keys = P.images("earthvqa", a.set)[:a.limit]
    e2e_keys = set(P.images("earthvqa", "C_sub150" if a.set == "C" else "E"))
    from models import lvlm
    m = lvlm.load("geochat")
    if a.what == "margin":
        out = OUT / "margin" / "geochat.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {(r["dataset"], r["image"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
        for i, key in enumerate(keys):
            if ("earthvqa", key) in done:
                continue
            t0 = time.time()
            its = items("earthvqa", key, "yesno")
            img = Image.fromarray(P.load_clean("earthvqa", key))
            ly, ln = [], []
            for s in range(0, len(its), BATCH):
                lg = m.first_logits(img, [x[1] for x in its[s:s + BATCH]])
                ly += lg[:, m.class_ids["Yes"]].max(1).values.tolist()
                ln += lg[:, m.class_ids["No"]].max(1).values.tolist()
            gt = [x[2] for x in its]
            row = {"target": "geochat", "dataset": "earthvqa", "image": key, "qids": [x[0] for x in its], "gt": gt,
                   "class_ids": m.class_ids, "logit_yes": ly, "logit_no": ln,
                   "margin_correct": [(y - n) if g == "Yes" else (n - y) for y, n, g in zip(ly, ln, gt)]}
            with out.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"[{i+1}/{len(keys)}] margin geochat {a.set}/{key} {time.time()-t0:.2f}s", flush=True)
        return
    out = OUT / "eval" / "geochat.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    missing = 0
    for i, key in enumerate(keys):
        t0 = time.time()
        its = items("earthvqa", key, "yesno")
        for c in conditions(a.set, key, e2e_keys):
            if ("earthvqa", key, c, "yesno") in done:
                continue
            path = P.image_path("earthvqa", key, c)
            if path is not None and not path.exists():
                missing += 1
                print(f"MISSING earthvqa/{key} {c}", flush=True)
                continue
            img = Image.fromarray(P.load_condition("earthvqa", key, c))
            raw = []
            for s in range(0, len(its), BATCH):
                raw += m.generate(img, [x[1] for x in its[s:s + BATCH]], "yesno")
            row = {"target": "geochat", "dataset": "earthvqa", "image": key, "condition": c, "kind": "yesno",
                   "qids": [x[0] for x in its], "gt": [x[2] for x in its], "raw": raw,
                   "pred": [ps.parse("yesno", r) for r in raw]}
            with out.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{len(keys)}] eval geochat {a.set}/{key} {time.time()-t0:.1f}s", flush=True)
    print(f"done; missing perturbed images: {missing}")


if __name__ == "__main__":
    main()
