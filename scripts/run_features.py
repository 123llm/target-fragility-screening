"""Tower features for N2 and the source-side trivial baselines (S9). Resumable.

For each image and each of the three towers (fp32, connector-input features):
  baseline row:  src_feat_norm = ||mean token||, grad_l1_featnorm = || d ||mean token||^2 / d x01 ||_1,
                 pix_std, laplacian_energy (image only; identical definitions to scripts/s3_transfer_probe.py)
  drift rows:    tok_cos_drift = 1 - mean token cosine(tower(condition image), tower(clean)) per condition
                 (src_random_drift of a source = its drift under rand:<eps>; N2 uses the TARGET tower drift)
  python scripts/run_features.py --dataset earthvqa --set C --conditions rand:4,enc:clip_vit_l_llava:4:s0,...
Output: results/S9/features.jsonl
"""
import argparse
import json
import time
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as P  # noqa: E402
from data.preprocess import preprocess_for  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

OUT = P.RES / "features.jsonl"
TOWERS = tuple(P.TOWER_OF_FAMILY.values())


def image_stats(x01):
    gray = x01.mean(1, keepdim=True)
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], device=x01.device, dtype=x01.dtype).view(1, 1, 3, 3)
    return {"pix_std": float(gray.std()), "laplacian_energy": float(F.conv2d(gray, lap).pow(2).mean())}


def to_x(arr):
    return torch.from_numpy(arr).permute(2, 0, 1)[None].float().div(255).cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=P.DATASETS)
    ap.add_argument("--set", required=True)
    ap.add_argument("--conditions", default="")
    ap.add_argument("--towers", default=",".join(TOWERS))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set(a.dataset, a.set)
    conds = [c for c in a.conditions.split(",") if c]
    done = set()
    if OUT.exists():
        for r in map(json.loads, OUT.read_text().splitlines()):
            done.add((r["dataset"], r["image"], r["tower"], r["condition"]))
    keys = P.images(a.dataset, a.set)[:a.limit]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for tname in a.towers.split(","):
        tw = build_tower(tname, dtype=torch.float32)
        pre = preprocess_for(SPECS[tname]["preproc"])
        for i, key in enumerate(keys):
            need = [c for c in ["baseline"] + conds if (a.dataset, key, tname, c) not in done]
            if not need:
                continue
            t0 = time.time()
            x01 = to_x(P.load_clean(a.dataset, key))
            with torch.no_grad():
                h0 = tw(pre(x01))[0].float()
            rows = []
            if "baseline" in need:
                xr = x01.detach().requires_grad_(True)
                (g0,) = torch.autograd.grad(tw(pre(xr))[0].float().mean(0).norm() ** 2, xr)
                rows.append({"dataset": a.dataset, "image": key, "tower": tname, "condition": "baseline",
                             "src_feat_norm": float(h0.mean(0).norm()), "grad_l1_featnorm": float(g0.abs().sum()),
                             **image_stats(x01)})
            for c in need:
                if c == "baseline":
                    continue
                path = P.image_path(a.dataset, key, c)
                if not path.exists():
                    print(f"MISSING {a.dataset}/{key} {c}", flush=True)
                    continue
                with torch.no_grad():
                    h = tw(pre(to_x(P.load_condition(a.dataset, key, c))))[0].float()
                rows.append({"dataset": a.dataset, "image": key, "tower": tname, "condition": c,
                             "tok_cos_drift": float(1 - F.cosine_similarity(h, h0, dim=-1).mean())})
            with OUT.open("a") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
            print(f"[{i+1}/{len(keys)}] features {tname} {a.dataset}/{key} {len(rows)} rows {time.time()-t0:.2f}s", flush=True)
        del tw
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
