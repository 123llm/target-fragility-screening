"""S3 feature-level transfer probe (encoder level; NOT a paper result).

For each image of the frozen S3 probe set (EarthVQA Val, data_derived/splits/
S3_probe_images.json) and each eps:
  1. craft ONE untargeted perturbation on the SOURCE vision tower only, in the
     original 8-bit pixel space (1024x1024), VEAttack-style loss: minimise the
     mean per-token cosine between clean and perturbed source tokens;
     PGD, fixed steps / step size / seed, final image rounded to the uint8 grid;
  2. apply the same perturbation to every TARGET tower through the target's own
     preprocessing and measure token-feature drift;
  3. measure the same drift under a random +/-eps sign perturbation (baseline).
Cheap source-only predictors are also recorded here; Jacobian/whitening
predictors come from the Gram cache (scripts/s3_gram.py) at analysis time.
Rows are appended to results/S3/transfer_probe_rows.jsonl (resumable).

Usage: python scripts/s3_transfer_probe.py <source> <n_images>
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data.earthvqa import load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402
from s3_gram import image_slice  # noqa: E402

# env overrides exist only for smoke tests; the probe itself uses the defaults
OUT = Path(os.environ.get("S3_OUT", ROOT / "results" / "S3" / "transfer_probe_rows.jsonl"))
ADV = Path(os.environ.get("S3_ADV", ROOT / "data_derived" / "cache" / "S3" / "adv"))  # uint8 PNG
DEV = os.environ.get("S3_DEVICE", "cuda")
TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava")
EPS_8BIT = (4, 8)
STEPS = int(os.environ.get("S3_STEPS", 20))
SEED = 0


def tokens(tw, pre, x01):
    return tw(pre(x01))[0].float()


def tok_cos(h_adv, h0):
    return F.cosine_similarity(h_adv, h0, dim=-1).mean()


def drift(h_adv, h0):
    p_adv, p0 = h_adv.mean(0), h0.mean(0)
    return {"tok_cos_drift": float(1 - tok_cos(h_adv, h0)),
            "pooled_rel_disp": float((p_adv - p0).norm() / p0.norm())}


def to_grid(x):
    return torch.round(x.clamp(0, 1) * 255) / 255


def pgd(tw, pre, x01, h0, eps, steps=STEPS, seed=SEED):
    alpha = eps / 4
    g = torch.Generator(device=x01.device).manual_seed(seed)
    delta = (torch.rand(x01.shape, generator=g, device=x01.device) * 2 - 1) * eps
    for _ in range(steps):
        d = delta.detach().requires_grad_(True)
        loss = tok_cos(tokens(tw, pre, (x01 + d).clamp(0, 1)), h0)
        (gr,) = torch.autograd.grad(loss, d)
        delta = (delta - alpha * gr.sign()).clamp(-eps, eps)
    return to_grid(x01 + delta)


def image_stats(x01):
    gray = x01.mean(1, keepdim=True)
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=x01.device,
                       dtype=x01.dtype).view(1, 1, 3, 3)
    return {"pix_std": float(gray.std()),
            "laplacian_energy": float(F.conv2d(gray, lap).pow(2).mean())}


def main():
    src, n = sys.argv[1], int(sys.argv[2])
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["source"], r["image"], r["eps_8bit"]))
    tw = {t: build_tower(t, dtype=torch.float32, device=DEV) for t in TOWERS}
    pre = {t: preprocess_for(SPECS[t]["preproc"]) for t in TOWERS}
    imgs = image_slice(n)
    for i, name in enumerate(imgs):
        if all((src, name, e) in done for e in EPS_8BIT):
            continue
        t0 = time.time()
        x01 = to_x01(load_image("Val", name), device=DEV)
        with torch.no_grad():
            h0 = {t: tokens(tw[t], pre[t], x01) for t in TOWERS}
        # gradient-norm baseline at the clean point (source only, no attack outcome)
        xr = x01.detach().requires_grad_(True)
        h = tokens(tw[src], pre[src], xr)
        (g0,) = torch.autograd.grad(h.mean(0).norm() ** 2, xr)
        base = {"src_feat_norm": float(h0[src].mean(0).norm()),
                "grad_l1_featnorm": float(g0.abs().sum()), **image_stats(x01)}
        for e in EPS_8BIT:
            if (src, name, e) in done:
                continue
            eps = e / 255
            x_adv = pgd(tw[src], pre[src], x01, h0[src], eps)
            gr = torch.Generator(device=DEV).manual_seed(SEED + 1)
            x_rnd = to_grid(x01 + eps * torch.sign(torch.randn(x01.shape, generator=gr,
                                                               device=DEV)))
            for kind, img in (("adv", x_adv), ("rand", x_rnd)):
                d = ADV / src / f"eps{e}" / kind
                d.mkdir(parents=True, exist_ok=True)
                arr = (img[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
                Image.fromarray(arr, mode="RGB").save(d / name)
            row = {"source": src, "image": name, "eps_8bit": e, "steps": STEPS, "seed": SEED,
                   "linf_8bit_actual": float((x_adv - x01).abs().max() * 255),
                   "l2_actual": float((x_adv - x01).norm()), **base}
            with torch.no_grad():
                hs_rnd = tokens(tw[src], pre[src], x_rnd)
            row["src_random_drift"] = drift(hs_rnd, h0[src])["tok_cos_drift"]  # source-only
            for t in TOWERS:
                with torch.no_grad():
                    ha = tokens(tw[t], pre[t], x_adv)
                    hr = tokens(tw[t], pre[t], x_rnd) if t != src else hs_rnd
                role = "src" if t == src else "tgt"
                for k, v in drift(ha, h0[t]).items():
                    row[f"{role}_{k}__{t}"] = v
                for k, v in drift(hr, h0[t]).items():
                    row[f"{role}_rand_{k}__{t}"] = v
            with OUT.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{len(imgs)}] {name} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
