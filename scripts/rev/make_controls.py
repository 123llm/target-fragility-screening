"""Post hoc controls (R1): strength-matched surrogates of the archived attacks and extra random-sign seeds.

  python scripts/rev/make_controls.py --dataset earthvqa --set E_sub600 --what surenc,sure2e,randk --eps 16
  python scripts/rev/make_controls.py --dataset rsvqa_lr --set E --what surenc --eps 16

Surrogate (multivariate IAAFT, Schreiber & Schmitz): for an archived perturbation delta = x_adv - x (integer 8-bit
levels, |delta| <= eps) the surrogate has
  * exactly the same per-channel value histogram (hence the same L_inf, L_2 and L_1 norms), and
  * (up to the convergence error that is logged) the same power spectrum and cross-channel spectrum,
while the Fourier phases are randomised with one common random phase per frequency. A linear, shift-invariant
low-pass resampling therefore passes the same expected energy for the attack and for its surrogate; the spatial
structure that the optimiser aligned with the image content is destroyed.
The log row also stores, for the attack perturbation and its surrogate, the RMS (8-bit levels) that survives the
antialiased bicubic resize to 224 / 336 / 448 px (the operator of the targets' preprocessing).

Extra random-sign seeds (randk): the frozen control rand:<e> uses generator seed 1; seeds 2, 3 are added here.
Resumable: an image is skipped when its PNG and log row exist. Outputs: data_derived/cache/R1/..., one row per
(kind, source, dataset, image, eps) in results/R1/controls_log.jsonl.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from attacks.pgd import random_sign  # noqa: E402

LOG = C.RES / "controls_log.jsonl"
TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava", "qwen2vl_vit")
E2E = ("blip2opt", "llava", "qwen2vl")
SIZES = (224, 336, 448)
N_ITER = 100


def iaaft(delta: torch.Tensor, n_iter: int, seed: int):
    """delta: (C, H, W) float32. Returns (surrogate with the value histogram of delta, relative spectral error)."""
    c, h, w = delta.shape
    g = torch.Generator(device=delta.device).manual_seed(seed)
    f0 = torch.fft.rfft2(delta)
    amp, psi = f0.abs(), torch.angle(f0)
    flat = delta.reshape(c, -1)
    sorted_vals = torch.sort(flat, dim=1).values
    perm = torch.randperm(h * w, generator=g, device=delta.device)
    r = flat[:, perm].reshape(c, h, w)                       # joint shuffle: same permutation for the channels
    for _ in range(n_iter):
        phi = torch.angle(torch.fft.rfft2(r))
        # one common phase offset per frequency keeps the original phase differences between the channels
        alpha = torch.angle(torch.exp(1j * (phi - psi)).sum(0, keepdim=True))
        s = torch.fft.irfft2(amp * torch.exp(1j * (psi + alpha)), s=(h, w))
        idx = torch.argsort(s.reshape(c, -1), dim=1)
        out = torch.empty_like(sorted_vals)
        out.scatter_(1, idx, sorted_vals)                     # rank remap: exact value histogram per channel
        r = out.reshape(c, h, w)
    err = float((torch.fft.rfft2(r).abs() - amp).norm() / amp.norm().clamp_min(1e-12))
    return r, err


def retained_rms(delta: torch.Tensor) -> dict:
    """RMS (8-bit levels) of a perturbation after the antialiased bicubic resize of the targets."""
    out = {"orig": float(delta.pow(2).mean().sqrt())}
    for s in SIZES:
        d = F.interpolate(delta[None], size=(s, s), mode="bicubic", antialias=True, align_corners=False)
        out[str(s)] = float(d.pow(2).mean().sqrt())
    return out


def seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def done_keys():
    if not LOG.exists():
        return set()
    return {(r["kind"], r["source"], r["dataset"], r["image"], r["eps"], r["seed"])
            for r in map(json.loads, LOG.read_text().splitlines())}


def save(arr_uint8: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_uint8, mode="RGB").save(path, compress_level=1)   # lossless; noise does not compress


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("earthvqa", "rsvqa_lr"))
    ap.add_argument("--set", required=True)
    ap.add_argument("--what", required=True, help="comma list of surenc,sure2e,randk")
    ap.add_argument("--eps", type=int, default=16)
    ap.add_argument("--rand-seeds", default="2,3")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: process images with index %% n == i")
    a = ap.parse_args()
    P.guard_set(a.dataset, a.set)
    what = a.what.split(",")
    si, sn = map(int, a.shard.split("/"))
    keys = P.images(a.dataset, a.set)[:a.limit][si::sn]
    done = done_keys()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    jobs = []
    if "surenc" in what:
        jobs += [("surenc", s, f"enc:{s}:{a.eps}:s0") for s in TOWERS]
    if "sure2e" in what:
        jobs += [("sure2e", s, f"e2e:{s}:{a.eps}:s0") for s in E2E]
    n_missing = 0
    for i, key in enumerate(keys):
        t0 = time.time()
        x = None
        for kind, src, frozen in jobs:
            if (kind, src, a.dataset, key, a.eps, 0) in done:
                continue
            adv_path = P.image_path(a.dataset, key, frozen)
            if not adv_path.exists():
                n_missing += 1
                continue
            if x is None:
                x = torch.from_numpy(P.load_clean(a.dataset, key).astype(np.int16)).to(dev)
            with Image.open(adv_path) as im:
                adv = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.int16)).to(dev)
            delta = (adv - x).permute(2, 0, 1).float()
            sd = seed_of(kind, src, a.dataset, key, a.eps)
            sur, err = iaaft(delta, N_ITER, sd)
            xs = (x + sur.permute(1, 2, 0).round().to(torch.int16)).clamp(0, 255)
            real = (xs - x).permute(2, 0, 1).float()            # after clipping to the valid pixel range
            cond = f"{kind}:{src}:{a.eps}:s0"
            save(xs.to(torch.uint8).cpu().numpy(), C.image_path(a.dataset, key, cond))
            row = {"kind": kind, "source": src, "dataset": a.dataset, "image": key, "eps": a.eps, "seed": 0,
                   "iaaft_seed": sd, "n_iter": N_ITER, "spec_rel_err": err,
                   "linf_attack": int(delta.abs().max()), "linf_sur": int(real.abs().max()),
                   "rms_attack": retained_rms(delta), "rms_sur": retained_rms(real)}
            with LOG.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        if "randk" in what:
            x01 = None
            for k in [int(s) for s in a.rand_seeds.split(",")]:
                if ("randk", "none", a.dataset, key, a.eps, k) in done:
                    continue
                if x01 is None:
                    x01 = torch.from_numpy(P.load_clean(a.dataset, key)).permute(2, 0, 1)[None].float().div(255).to(dev)
                xr = random_sign(x01, a.eps / 255, seed=k)
                arr = (xr[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
                save(arr, C.image_path(a.dataset, key, f"randk:none:{a.eps}:s{k}"))
                d = ((xr - x01)[0] * 255)
                row = {"kind": "randk", "source": "none", "dataset": a.dataset, "image": key, "eps": a.eps, "seed": k,
                       "linf_sur": int(d.round().abs().max()), "rms_sur": retained_rms(d)}
                with LOG.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
        if (i + 1) % 20 == 0 or i + 1 == len(keys):
            print(f"[{i+1}/{len(keys)}] {a.dataset}/{key} {time.time()-t0:.2f}s", flush=True)
    print(f"done; archived attack images missing: {n_missing}")


if __name__ == "__main__":
    main()
