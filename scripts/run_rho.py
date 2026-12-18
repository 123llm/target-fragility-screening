"""F2 direction-coupling candidates (secondary, preregistration predictors.F2; DECISIONS F8), EVA <-> CLIP only.

Definitions as scripts/s3_rho.py (S3 audit), on the clean image in the original pixel space:
  V_S, V_T : top-k right singular vectors of the pooled-feature Jacobians, v_i = J^T u_i / sigma_i with (u_i, sigma_i^2)
             the top eigenpairs of G = J J^T cached by scripts/run_gram.py (k = 8);
  rho_k    = ||V_T V_S^T||_F^2 / k,  rho_1 = (v_T1 . v_S1)^2,
  c1       = ||J_T v_S1||  (one JVP),  c1_rel = c1 / sigma_T1.
F2 needs the TARGET tower's white-box Jacobian: an oracle reference, not a deployable predictor (preregistration).
Self-check per image and tower: | ||J v_1|| - sigma_1 | / sigma_1 (recorded; rows with > 1e-3 are flagged).
No attack output is read.
  python scripts/run_rho.py --dataset earthvqa --set C_sub100
Output: results/S9/rho.jsonl (resumable), one row per image with both directions.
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
from estimators.spectral import jvp, make_phi, vjp  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava")
OUT = P.RES / "rho.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="earthvqa", choices=("earthvqa",))
    ap.add_argument("--set", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    P.vram_guard()
    P.guard_set(a.dataset, a.set)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["dataset"], r["image"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    tw = {t: build_tower(t, dtype=torch.float32) for t in TOWERS}
    pre = {t: preprocess_for(SPECS[t]["preproc"]) for t in TOWERS}
    phi = {t: make_phi(tw[t], feature_fn=(lambda p: (lambda tower, z: tower(p(z))[0].float().mean(0)))(pre[t]))
           for t in TOWERS}
    keys = P.images(a.dataset, a.set)[:a.limit]
    missing = 0
    for i, key in enumerate(keys):
        if (a.dataset, key) in done:
            continue
        caches = {t: P.CACHE / "gram_topk" / t / a.dataset / f"{Path(key).stem}.pt" for t in TOWERS}
        if not all(c.exists() for c in caches.values()):
            missing += 1
            print(f"MISSING gram_topk {a.dataset}/{key}", flush=True)
            continue
        t0 = time.time()
        x01 = torch.from_numpy(P.load_clean(a.dataset, key)).permute(2, 0, 1)[None].float().div(255).cuda()
        V, sig, chk = {}, {}, {}
        for t in TOWERS:
            c = torch.load(caches[t])
            ev, U = c["ev"].clamp_min(1e-30), c["U"]
            sig[t] = ev.sqrt()
            V[t] = torch.stack([vjp(phi[t], x01, U[:, j].float().cuda()).reshape(-1) / float(sig[t][j])
                                for j in range(U.shape[1])])
            chk[t] = abs(float(jvp(phi[t], x01, V[t][0].reshape(x01.shape)).norm()) - float(sig[t][0])) / float(sig[t][0])
        k = V[TOWERS[0]].shape[0]
        row = {"dataset": a.dataset, "image": key, "k": k, "selfcheck_rel_err": chk,
               "selfcheck_ok": all(v <= 1e-3 for v in chk.values())}
        for s in TOWERS:
            for t in TOWERS:
                if s != t:
                    M = V[t] @ V[s].T
                    c1 = float(jvp(phi[t], x01, V[s][0].reshape(x01.shape)).norm())
                    row[f"{s}->{t}"] = {"rho_k": float((M ** 2).sum()) / k, "rho_1": float(M[0, 0] ** 2), "c1": c1,
                                        "c1_rel": c1 / float(sig[t][0])}
        row["seconds"] = time.time() - t0
        with OUT.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{len(keys)}] rho {a.dataset}/{key} {row['seconds']:.1f}s selfcheck {max(chk.values()):.1e}", flush=True)
    print(f"done; images without gram_topk: {missing}")


if __name__ == "__main__":
    main()
