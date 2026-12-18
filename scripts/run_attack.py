"""Generate perturbed images (S9). Resumable: an image is skipped when its PNG and log row exist.

  python scripts/run_attack.py --attack enc  --source eva_vit_g_blip2opt --dataset earthvqa --set C --eps 1,2,4,8,12,16
  python scripts/run_attack.py --attack e2e  --source llava              --dataset earthvqa --set C_sub150 --eps 1,2,4,8,12,16
  python scripts/run_attack.py --attack rand                              --dataset earthvqa --set C --eps 1,2,4,8,12,16
Options: --seed (default 0; 1 = N3 retest), --limit N (smoke only), --steps (default 20; strength audit only).
Outputs: PNGs under data_derived/cache/S9/..., one JSON row per (image, eps) in results/S9/attack_log.jsonl
  {attack, source, dataset, image, eps, seed, steps, linf_8bit, l2, seconds, loss_trace, n_design}.
Sets starting with 'E' require the C-phase freeze (src/pipeline.py guard_set).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as P  # noqa: E402
from attacks.pgd import STEPS, e2e_grad_fn, enc_grad_fn, pgd, random_sign  # noqa: E402

LOG = P.RES / "attack_log.jsonl"


def done_keys():
    if not LOG.exists():
        return set()
    out = set()
    for l in LOG.read_text().splitlines():
        r = json.loads(l)
        out.add((r["attack"], r["source"], r["dataset"], r["image"], r["eps"], r["seed"], r["steps"]))
    return out


def save_png(x, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (x[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
    Image.fromarray(arr, mode="RGB").save(path)


def e2e_setup(model, dataset, key):
    """Design yes/no questions and their GT-class target token (highest clean logit among the GT variants)."""
    from data.earthvqa import questions
    if dataset != "earthvqa":
        raise ValueError("A-e2e is defined only on EarthVQA (design questions)")
    qs = questions(key, "design")
    if not qs:
        return [], []
    img = Image.fromarray(P.load_clean(dataset, key))
    lg = model.first_logits(img, [q["Question"] for q in qs])
    tgts = []
    for q, l in zip(qs, lg):
        ids = model.class_ids[q["Answer"]]
        tgts.append(ids[int(torch.argmax(l[ids]))])
    return [q["Question"] for q in qs], tgts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attack", required=True, choices=("enc", "e2e", "rand"))
    ap.add_argument("--source", default="none")
    ap.add_argument("--dataset", required=True, choices=P.DATASETS)
    ap.add_argument("--set", required=True)
    ap.add_argument("--eps", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set(a.dataset, a.set)
    eps_list = [int(e) for e in a.eps.split(",")]
    seed = 1 if a.attack == "rand" else a.seed
    keys = P.images(a.dataset, a.set)[:a.limit]
    done = done_keys()
    model = tower = pre = None
    if a.attack == "enc":
        from data.preprocess import preprocess_for
        from models.vision_towers import SPECS, build_tower
        tower = build_tower(a.source, dtype=torch.float32)
        pre = preprocess_for(SPECS[a.source]["preproc"])
    elif a.attack == "e2e":
        from models import lvlm
        model = lvlm.load(a.source)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for i, key in enumerate(keys):
        todo = [e for e in eps_list if (a.attack, a.source, a.dataset, key, e, seed, a.steps) not in done]
        if not todo:
            continue
        x01 = torch.from_numpy(P.load_clean(a.dataset, key)).permute(2, 0, 1)[None].float().div(255).cuda()
        n_design, grad_fn = None, None
        if a.attack == "enc":
            with torch.no_grad():
                h0 = tower(pre(x01))[0].float()
            grad_fn = enc_grad_fn(tower, pre, h0)
        elif a.attack == "e2e":
            qs, tgts = e2e_setup(model, a.dataset, key)
            n_design = len(qs)
            if not qs:
                print(f"skip {key}: no design questions", flush=True)
                continue
            grad_fn = e2e_grad_fn(model, qs, tgts)
        for e in todo:
            t0 = time.time()
            if a.attack == "rand":
                x, trace = random_sign(x01, e / 255, seed=1), []
            else:
                x, trace = pgd(grad_fn, x01, e / 255, steps=a.steps, seed=seed)
            torch.cuda.synchronize()
            # strength-audit images (:k<steps>) get their own file and never overwrite the main condition
            path = P.image_path(a.dataset, key, P.cond_name(a.attack, e, a.source, seed, a.steps))
            save_png(x, path)
            row = {"attack": a.attack, "source": a.source, "dataset": a.dataset, "image": key, "eps": e,
                   "seed": seed, "steps": a.steps, "linf_8bit": int(((x - x01) * 255).round().abs().max()),
                   "l2": float((x - x01).norm()), "seconds": time.time() - t0,
                   "loss_trace": [round(v, 6) for v in trace], "n_design": n_design,
                   "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            with LOG.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{len(keys)}] {a.attack}:{a.source} {a.dataset}/{key} eps {todo}", flush=True)


if __name__ == "__main__":
    main()
