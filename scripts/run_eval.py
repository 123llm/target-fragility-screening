"""Query one target LVLM on clean / perturbed images (S9). Resumable per (dataset, image, condition, kind).

  python scripts/run_eval.py --target llava --dataset earthvqa --set C --conditions clean,rand:4,enc:eva_vit_g_blip2opt:4:s0
  python scripts/run_eval.py --target llava --dataset earthvqa --set E_sub400 --conditions ... --kinds integer,area_interval,rural_urban
Kinds by dataset: earthvqa yesno (default) | integer | area_interval | rural_urban ; rsvqa_lr yesno (<=20 per image) ;
lhrs mcq ; rsicd caption ; dior grounding.
Output rows (results/S9/eval/<target>.jsonl):
  {target, dataset, image, condition, kind, qids, gt, raw, pred[, box, iou, gt_box]}
A condition whose perturbed PNG is missing is skipped and reported (never silently).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as P  # noqa: E402
from eval import parsers as ps  # noqa: E402

BATCH = 8
# llava_fp16 (precision control): 13.5 GiB fp16 weights leave no room for batch-8 activations under the
# vram_guard cap (S12 OOM); batch 1, same greedy decoding (DECISIONS F6)
# BLIP family: all questions of an image in one call (<= 20), 1.2-1.7x faster; raw answers identical for 247/250
# smoke questions; LLaVA / Qwen2-VL / MiniGPT-v2 gain <= 7% (MiniGPT-v2 OOMs at 20) and keep 8
# (results/S12_smoke/eval_batch.json, DECISIONS F10). Clean and perturbed conditions always share the batching.
BATCH_OF = {"llava_fp16": 1, "instructblip": 20, "blip2opt": 20, "blip2t5": 20, "blip2opt_nf4": 20}
DEFAULT_KIND = {"earthvqa": "yesno", "rsvqa_lr": "yesno", "lhrs": "mcq", "rsicd": "caption", "dior": "grounding"}


def items(dataset, key, kind):
    """[(qid, prompt_text, gt, extra)] for one image."""
    if dataset == "earthvqa":
        from data.earthvqa import questions
        if kind == "yesno_design":   # strength audit only: the design questions A-e2e optimises on
            return [(q["qid"], q["Question"], str(q["Answer"]), {}) for q in questions(key, "design")]
        return [(q["qid"], q["Question"], str(q["Answer"]), {}) for q in questions(key, "evaluation", (kind,))]
    if dataset == "rsvqa_lr":
        from data.rsvqa_lr import evaluation_questions
        return [(q["qid"], q["question"], q["answer"], {}) for q in evaluation_questions(int(key))]
    if dataset == "lhrs":
        from data.others import lhrs_items
        return [(it["idx"], it["question"] + " Options: " + "; ".join(f"{k}. {v}" for k, v in it["choices"]) + ".",
                 it["answer"], {"n_options": len(it["choices"])}) for it in lhrs_items() if it["image"] == key]
    if dataset == "rsicd":
        from data.others import rsicd_supplement
        from models.lvlm import CAPTION_PROMPT
        refs = next(x["refs"] for x in rsicd_supplement() if x["image"] == key)
        return [(0, CAPTION_PROMPT, refs, {})]
    if dataset == "dior":
        from data.others import dior_supplement
        o = next(o for o in dior_supplement() if o["image"] == key)
        return [(o["index"], o["text"], o["box"], {"w": o["width"], "h": o["height"]})]
    raise ValueError(dataset)


def done_keys(out):
    if not out.exists():
        return set()
    return {(r["dataset"], r["image"], r["condition"], r["kind"]) for r in map(json.loads, out.read_text().splitlines())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=P.TARGETS + tuple(P.PRECISION_VARIANTS))
    ap.add_argument("--dataset", required=True, choices=P.DATASETS)
    ap.add_argument("--set", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--kinds", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set(a.dataset, a.set)
    conds = a.conditions.split(",")
    for c in conds:
        P.parse_condition(c)
    kinds = a.kinds.split(",") if a.kinds else [DEFAULT_KIND[a.dataset]]
    keys = P.images(a.dataset, a.set)[:a.limit]
    out = P.RES / "eval" / f"{a.target}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    from models import lvlm
    m = lvlm.load(a.target)
    missing = 0
    for i, key in enumerate(keys):
        t0 = time.time()
        for c in conds:
            path = P.image_path(a.dataset, key, c)
            if path is not None and not path.exists():
                missing += 1
                print(f"MISSING {a.dataset}/{key} {c}", flush=True)
                continue
            img = None
            for kind in kinds:
                if (a.dataset, key, c, kind) in done:
                    continue
                its = items(a.dataset, key, kind)
                if not its:
                    continue
                if img is None:
                    img = Image.fromarray(P.load_condition(a.dataset, key, c))
                row = {"target": a.target, "dataset": a.dataset, "image": key, "condition": c, "kind": kind,
                       "qids": [x[0] for x in its], "gt": [x[2] for x in its]}
                if kind == "grounding":
                    q, gt, ex = its[0][1], its[0][2], its[0][3]
                    prompt = lvlm.GROUNDING_PROMPT[a.target].format(q)
                    raw = (m.generate(img, [prompt], kind, raw=True) if a.target == "minigptv2"
                           else m.generate(img, [prompt], kind))[0]
                    parse = ps.parse_box_minigptv2 if a.target == "minigptv2" else ps.parse_box_qwen2vl
                    box = parse(raw, ex["w"], ex["h"])
                    row.update(raw=[raw], box=box, iou=ps.iou(box, gt) if box else None)
                elif kind == "caption":
                    row.update(raw=m.generate(img, [its[0][1]], kind))
                else:
                    raw = []
                    qkind = "yesno" if kind == "yesno_design" else kind
                    bs = BATCH_OF.get(a.target, BATCH)
                    for s in range(0, len(its), bs):
                        raw += m.generate(img, [x[1] for x in its[s:s + bs]], qkind)
                    if kind == "mcq":
                        pred = [ps.parse_mcq(r, x[3]["n_options"]) for r, x in zip(raw, its)]
                    else:
                        pred = [ps.parse(qkind, r) for r in raw]
                    row.update(raw=raw, pred=pred)
                with out.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{len(keys)}] {a.target} {a.dataset}/{key} {time.time()-t0:.1f}s", flush=True)
    print(f"done; missing perturbed images: {missing}")


if __name__ == "__main__":
    main()
