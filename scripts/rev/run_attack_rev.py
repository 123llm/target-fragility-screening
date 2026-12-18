"""Post hoc (R1) attacks: end-to-end seed retest and transfer-enhanced encoder attacks. Never part of the frozen
protocol; outputs go to data_derived/cache/R1 and results/R1/attack_log.jsonl only.

  python scripts/rev/run_attack_rev.py --kind e2er  --source llava --set E_sub300
  python scripts/rev/run_attack_rev.py --kind encmi --source clip_vit_l_llava --set E_sub300
  python scripts/rev/run_attack_rev.py --kind ensmi --source clip_vit_l_llava+qwen2vl_vit --set E_sub300

e2er   A-e2e exactly as scripts/run_attack.py (same design questions, targets, PGD-20, step eps/4, uniform start),
       PGD seed 1 instead of 0: the seed retest that the frozen protocol ran only for A-enc.
encmi  A-enc loss (mean token cosine to the clean tokens) with two standard transfer enhancements: momentum
       (MI-FGSM, mu = 1, L1-normalised gradient) and input diversity (DI, with probability 0.5 the image is
       resized to a random side in [0.9 H, H) and zero-padded back to H at a random offset). Same budget, 20 steps,
       step eps/4, uniform random start, projection and 8-bit rounding as the frozen attacks.
ensmi  encmi on the mean of the losses of two towers ('a+b'), i.e. a two-encoder ensemble.
Only EarthVQA, eps 16 (the frozen eps*).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from attacks.pgd import STEPS, e2e_grad_fn, pgd, to_grid  # noqa: E402
from run_attack import e2e_setup, save_png  # noqa: E402

LOG = C.RES / "attack_log.jsonl"
MU, DI_P, DI_LOW = 1.0, 0.5, 0.9


def done_keys():
    if not LOG.exists():
        return set()
    return {(r["kind"], r["source"], r["image"]) for r in map(json.loads, LOG.read_text().splitlines())}


def diverse(x, gen):
    """DI transform in the original pixel space (differentiable; randomness from `gen`)."""
    if torch.rand((), generator=gen, device=x.device) >= DI_P:
        return x
    _, _, h, w = x.shape
    nh = int(torch.randint(int(DI_LOW * h), h, (), generator=gen, device=x.device))
    nw = max(1, round(nh * w / h))
    y = F.interpolate(x, size=(nh, nw), mode="bicubic", antialias=True, align_corners=False)
    top = int(torch.randint(0, h - nh + 1, (), generator=gen, device=x.device))
    left = int(torch.randint(0, w - nw + 1, (), generator=gen, device=x.device))
    return F.pad(y, (left, w - nw - left, top, h - nh - top))


def mi_di_pgd(towers, x01, eps, seed, steps=STEPS):
    """towers: [(tower, pre, h0)]. Minimises the mean token cosine averaged over towers."""
    alpha = eps / 4
    g = torch.Generator(device=x01.device).manual_seed(seed)
    gdi = torch.Generator(device=x01.device).manual_seed(10_000 + seed)
    delta = (torch.rand(x01.shape, generator=g, device=x01.device) * 2 - 1) * eps
    mom = torch.zeros_like(x01)
    trace = []
    for _ in range(steps):
        x = (x01 + delta).clamp(0, 1).detach().requires_grad_(True)
        xd = diverse(x, gdi)
        loss = sum(F.cosine_similarity(t(p(xd))[0].float(), h0, dim=-1).mean() for t, p, h0 in towers) / len(towers)
        (gr,) = torch.autograd.grad(loss, x)
        trace.append(float(loss))
        mom = MU * mom + gr / gr.abs().sum().clamp_min(1e-12)
        delta = (delta - alpha * mom.sign()).clamp(-eps, eps)
    return to_grid(x01 + delta), trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("e2er", "encmi", "ensmi"))
    ap.add_argument("--source", required=True)
    ap.add_argument("--set", default="E_sub300")
    ap.add_argument("--eps", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set("earthvqa", a.set)
    seed = 1 if a.kind == "e2er" else 0
    cond = f"{a.kind}:{a.source}:{a.eps}:s{seed}"
    C.parse(cond)
    keys = P.images("earthvqa", a.set)[:a.limit]
    done = done_keys()
    model, towers = None, []
    if a.kind == "e2er":
        from models import lvlm
        model = lvlm.load(a.source)
    else:
        from data.preprocess import preprocess_for
        from models.vision_towers import SPECS, build_tower
        for name in a.source.split("+"):
            towers.append((build_tower(name, dtype=torch.float32), preprocess_for(SPECS[name]["preproc"])))
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for i, key in enumerate(keys):
        if (a.kind, a.source, key) in done:
            continue
        t0 = time.time()
        x01 = torch.from_numpy(P.load_clean("earthvqa", key)).permute(2, 0, 1)[None].float().div(255).cuda()
        n_design = None
        if a.kind == "e2er":
            qs, tgts = e2e_setup(model, "earthvqa", key)
            n_design = len(qs)
            if not qs:
                continue
            x, trace = pgd(e2e_grad_fn(model, qs, tgts), x01, a.eps / 255, seed=seed)
        else:
            with torch.no_grad():
                tw = [(t, p, t(p(x01))[0].float()) for t, p in towers]
            x, trace = mi_di_pgd(tw, x01, a.eps / 255, seed)
        torch.cuda.synchronize()
        save_png(x, C.image_path("earthvqa", key, cond))
        row = {"kind": a.kind, "source": a.source, "dataset": "earthvqa", "image": key, "eps": a.eps, "seed": seed,
               "steps": STEPS, "linf_8bit": int(((x - x01) * 255).round().abs().max()), "l2": float((x - x01).norm()),
               "seconds": time.time() - t0, "loss_trace": [round(v, 6) for v in trace], "n_design": n_design}
        with LOG.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        if (i + 1) % 10 == 0 or i + 1 == len(keys):
            print(f"[{i+1}/{len(keys)}] {cond} {key} {row['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
