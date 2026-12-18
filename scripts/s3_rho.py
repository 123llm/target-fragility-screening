"""S3 audit of the direction-coupling candidate rho (needs BOTH Jacobians).

For image x, towers S and T (original pixel space, d = 3*1024*1024):
  V_S, V_T : top-k right singular vectors, v_i = J^T u_i / sigma_i with u_i the
             top eigenvectors of the cached Gram G = J J^T (one VJP each);
  rho_k    = ||V_T V_S^T||_F^2 / k  in [0, 1]; random-subspace baseline k/d;
  c1       = ||J_T v_S1||   (target response along the source's most sensitive
             input direction, one JVP), c1_rel = c1 / sigma_T1.
NOTE: rho uses the TARGET's white-box Jacobian, so it is a grey-box diagnostic,
not a black-box predictor.
Rows -> results/S3/rho_rows.jsonl (resumable). Self-check per image: the
recomputed ||J v_i|| must equal sigma_i (relative error recorded).
Usage: python scripts/s3_rho.py <n_images> [k]
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data.earthvqa import load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from estimators.spectral import jvp, make_phi, vjp  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402
from s3_gram import probe_images  # noqa: E402

CACHE = ROOT / "data_derived" / "cache" / "S3" / "gram"
OUT = ROOT / "results" / "S3" / "rho_rows.jsonl"
TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava")


def right_vectors(phi, x01, G, k):
    ev, U = torch.linalg.eigh(G.double())
    ev, U = ev.flip(0)[:k].clamp_min(1e-30), U.flip(1)[:, :k]
    sig = ev.sqrt()
    V = torch.stack([vjp(phi, x01, U[:, i].float().to(x01.device)).reshape(-1) / float(sig[i])
                     for i in range(k)])
    return V, sig.float()


def main():
    n = int(sys.argv[1])
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    done = set()
    if OUT.exists():
        done = {json.loads(l)["image"] for l in OUT.read_text().splitlines()}
    tw = {t: build_tower(t, dtype=torch.float32, device="cuda") for t in TOWERS}
    pre = {t: preprocess_for(SPECS[t]["preproc"]) for t in TOWERS}
    feat = {t: (lambda p: (lambda tower, z: tower(p(z))[0].float().mean(0)))(pre[t]) for t in TOWERS}
    phi = {t: make_phi(tw[t], feature_fn=feat[t]) for t in TOWERS}
    for i, name in enumerate(probe_images()[:n]):
        if name in done:
            continue
        x01 = to_x01(load_image("Val", name))
        d = x01.numel()
        V, sig, chk = {}, {}, {}
        for t in TOWERS:
            G = torch.load(CACHE / t / name.replace(".png", ".pt"))["G"]
            V[t], sig[t] = right_vectors(phi[t], x01, G, k)
            jv = jvp(phi[t], x01, V[t][0].reshape(x01.shape))
            chk[t] = abs(float(jv.norm()) - float(sig[t][0])) / float(sig[t][0])
        row = {"image": name, "k": k, "d": d, "random_baseline": k / d,
               "selfcheck_rel_err": chk}
        for s in TOWERS:
            for t in TOWERS:
                if s == t:
                    continue
                M = V[t] @ V[s].T
                c1 = float(jvp(phi[t], x01, V[s][0].reshape(x01.shape)).norm())
                row[f"{s}->{t}"] = {"rho_k": float((M ** 2).sum()) / k,
                                    "rho_1": float(M[0, 0] ** 2),
                                    "c1": c1, "c1_rel": c1 / float(sig[t][0]),
                                    "sigma_src1": float(sig[s][0]), "sigma_tgt1": float(sig[t][0])}
        with OUT.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{n}] {name} selfcheck {chk}", flush=True)


if __name__ == "__main__":
    main()
