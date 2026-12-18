"""F1 source spectral candidates per image (S8/S9), from the exact original-pixel-space Gram G = J J^T
of the pooled connector-input feature (estimators/jacobian_gram.py, DECISIONS A3.1).

Variants (preregistration P7): sigma_max_raw = sqrt(lambda_max(G)); sigma_max_zca_lw = sqrt(lambda_max(P G P^T))
with P the Ledoit-Wolf ZCA fitted on EarthVQA TRAIN features only; frobenius = sqrt(tr G) (the exact value of
the quantity Hutchinson estimates; DECISIONS F5). Also cond and eff_rank (diagnostics, not candidates).
Train features: data_derived/cache/S3/features_<tower>_Train.pt (scripts/s3_features.py <tower> Train).
  python scripts/run_gram.py --tower eva_vit_g_blip2opt --dataset earthvqa --set C_sub150
Output: results/S9/gram/<tower>.jsonl (resumable). No attack output is read. For the EVA and CLIP towers the top-8
eigenpairs of G are also cached (data_derived/cache/S9/gram_topk/...) for the F2 coupling (scripts/run_rho.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as P  # noqa: E402
from data.preprocess import preprocess_for  # noqa: E402
from estimators.jacobian_gram import gram_original_space, spectral_summary  # noqa: E402
from estimators.whitening import make_variant  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402


F2_TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava")   # F2 is pre-registered on EVA <-> CLIP only
K_TOP = 8                                                # k of rho_k (as scripts/s3_rho.py)
# fastest VJP batch per tower, full-Gram timings on the pilot image (results/S12_smoke/speedup.json, DECISIONS F10):
# batch 1 = plain VJPs, no vmap. Same G up to float summation order.
BATCH_OF = {"qwen2vl_vit": 1, "clip_vit_l_llava": 1, "eva_vit_g_blip2opt": 16}


def pooled(tw, x_in):
    return tw(x_in)[0].float().mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tower", required=True, choices=tuple(SPECS))
    ap.add_argument("--dataset", required=True, choices=P.DATASETS)
    ap.add_argument("--set", required=True)
    ap.add_argument("--batch", type=int, default=None, help="default: BATCH_OF[tower]")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set(a.dataset, a.set)
    out = P.RES / "gram" / f"{a.tower}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["dataset"], r["image"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    feats = torch.load(ROOT / "data_derived" / "cache" / "S3" / f"features_{a.tower}_Train.pt")
    W = make_variant(feats["feats"], "zca_lw")
    Pz = W["P"]
    tw = build_tower(a.tower, dtype=torch.float32)
    pre = preprocess_for(SPECS[a.tower]["preproc"])
    keys = P.images(a.dataset, a.set)[:a.limit]
    for i, key in enumerate(keys):
        if (a.dataset, key) in done:
            continue
        t0 = time.time()
        x01 = torch.from_numpy(P.load_clean(a.dataset, key)).permute(2, 0, 1)[None].float().div(255).cuda()
        G = gram_original_space(tw, pre, x01, pooled, batch=a.batch or BATCH_OF[a.tower])["G"]
        raw, wz = spectral_summary(G), spectral_summary(G, Pz)
        if a.tower in F2_TOWERS:      # top-k eigenpairs of G for the F2 coupling (scripts/run_rho.py, DECISIONS F8)
            ev, U = torch.linalg.eigh(G.double())
            tk = P.CACHE / "gram_topk" / a.tower / a.dataset / f"{Path(key).stem}.pt"
            tk.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"ev": ev.flip(0)[:K_TOP].clone(), "U": U.flip(1)[:, :K_TOP].clone()}, tk)
        row = {"tower": a.tower, "dataset": a.dataset, "image": key, "sigma_max_raw": raw["sigma_max"],
               "sigma_max_zca_lw": wz["sigma_max"], "frobenius": raw["frobenius"], "cond": raw["cond"],
               "eff_rank": raw["eff_rank"], "lw_alpha": W["info"]["lw_alpha"], "seconds": time.time() - t0}
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{len(keys)}] gram {a.tower} {a.dataset}/{key} {row['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
