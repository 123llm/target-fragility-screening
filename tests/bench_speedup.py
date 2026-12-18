"""S16 speed-up study for the exact Gram (F1), the dominant cost (results/S12_smoke/budget.json).
Pilot image only (S3 probe PERM[1], as tests/test_s8_estimators.py; DECISIONS F9). No C/E image is read.

  stage "micro": seconds per VJP row for each variant (forward once, k batched VJPs, extrapolated to D rows)
  stage "full" : full G with the production code (estimators/jacobian_gram.py) under each candidate
                 setting, compared with the fp32/MATH reference: sigma_max, Frobenius, cond, eff_rank, top-8
                 eigenvalues, |cos| of the top eigenvector.
Checkpointed per entry in results/S12_smoke/speedup.json (rerun resumes).
  python tests/bench_speedup.py micro qwen2vl_vit
  python tests/bench_speedup.py full qwen2vl_vit tf32_math
"""
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402
from data.earthvqa import load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
import estimators.jacobian_gram as JG  # noqa: E402
import models.vision_towers as VT  # noqa: E402
if os.environ.get("REF_CONV"):          # pre-S16 tower code path (cuDNN patch conv) for the reference / old timing
    VT._patch_convs_to_linear = lambda m: 1
from models.vision_towers import SPECS, build_tower  # noqa: E402

OUT = ROOT / "results" / "S12_smoke" / "speedup.json"
PERM = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"]
BACKENDS = {"math": SDPBackend.MATH, "eff": SDPBackend.EFFICIENT_ATTENTION}


def pooled(tw, x):
    return tw(x)[0].float().mean(0)


def setting(name):
    """name = <prec>_<backend>[_b<batch>], prec in fp32 | tf32."""
    parts = name.split("_")
    prec, be = parts[0], parts[1]
    batch = int(parts[2][1:]) if len(parts) > 2 else 16
    return prec, be, batch


@contextmanager
def precision(prec):
    old = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = (prec == "tf32")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def load():
    rep = json.loads(OUT.read_text()) if OUT.exists() else {}
    return rep


def save(rep):
    OUT.write_text(json.dumps(rep, indent=1))


def micro(tw, pre, x01, prec, be, batch, k=3):
    with precision(prec), sdpa_kernel(BACKENDS[be]):
        x_in = pre(x01).detach().requires_grad_(True)
        f = pooled(tw, x_in)
        D = f.numel()
        eye = torch.eye(D, device=x01.device, dtype=f.dtype)
        ts = []
        for i in range(k + 1):              # first call is warm-up
            torch.cuda.synchronize()
            t0 = time.time()
            e = eye[i * batch:(i + 1) * batch]
            if batch == 1:
                (g,) = torch.autograd.grad(f, x_in, grad_outputs=e[0], retain_graph=True)
            else:
                (g,) = torch.autograd.grad(f, x_in, grad_outputs=e, is_grads_batched=True, retain_graph=True)
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
    per_row = sum(ts[1:]) / (k * batch)
    return {"sec_per_row": per_row, "extrapolated_sec_per_image": per_row * D, "D": D,
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def summary(G):
    ev, U = torch.linalg.eigh(G.double())
    ev = ev.clamp_min(0)
    return ev, U


def full(tw, pre, x01, prec, be, batch):
    @contextmanager
    def ad():
        with sdpa_kernel(BACKENDS[be]):
            yield
    JG.ad_backend = ad                       # gram_original_space looks the name up at call time
    with precision(prec):
        torch.cuda.synchronize()
        t0 = time.time()
        o = JG.gram_original_space(tw, pre, x01, pooled, batch=batch)
        torch.cuda.synchronize()
        dt = time.time() - t0
    return o["G"], {"total": dt, **o["seconds"], "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30}


def main():
    stage, tower = sys.argv[1], sys.argv[2]
    P.vram_guard()
    rep = load()
    tw = build_tower(tower, dtype=torch.float32)
    pre = preprocess_for(SPECS[tower]["preproc"])
    x01 = to_x01(load_image("Val", PERM[1]), device="cuda")
    if stage == "micro":
        names = sys.argv[3:] or ["fp32_math", "tf32_math", "fp32_eff", "tf32_eff", "fp32_math_b1", "fp32_math_b8"]
        for n in names:
            key = f"micro/{tower}/{n}"
            if key in rep:
                continue
            torch.cuda.reset_peak_memory_stats()
            try:
                r = micro(tw, pre, x01, *setting(n))
            except Exception as ex:          # noqa: BLE001  (record unsupported variants, e.g. no vmap rule)
                r = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
            torch.cuda.empty_cache()
            rep[key] = r
            save(rep)
            print(key, r, flush=True)
    else:
        ref_path = ROOT / "data_derived" / "cache" / "S12_smoke" / f"speedup_G_{tower}_fp32_math.pt"
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        names = sys.argv[3:]
        if not ref_path.exists():
            torch.cuda.reset_peak_memory_stats()
            G, dt = full(tw, pre, x01, "fp32", "math", 16)
            torch.save(G, ref_path)
            rep[f"full/{tower}/fp32_math"] = {"seconds": dt}
            save(rep)
            print("ref", dt, flush=True)
        Gr = torch.load(ref_path)
        evr, Ur = summary(Gr)
        for n in names:
            key = f"full/{tower}/{n}{os.environ.get('TAG', '')}"   # TAG: code-version label
            if key in rep:
                continue
            torch.cuda.reset_peak_memory_stats()
            try:
                G, dt = full(tw, pre, x01, *setting(n))
            except Exception as ex:          # noqa: BLE001
                rep[key] = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
                save(rep)
                print(key, rep[key], flush=True)
                torch.cuda.empty_cache()
                continue
            ev, U = summary(G)
            rel = lambda a, b: abs(a - b) / abs(b)
            r = {"seconds": dt,
                 "rel_err_sigma_max": rel(ev[-1].sqrt().item(), evr[-1].sqrt().item()),
                 "rel_err_frobenius": rel(ev.sum().sqrt().item(), evr.sum().sqrt().item()),
                 "rel_err_cond": rel((ev[-1] / ev[0]).sqrt().item(), (evr[-1] / evr[0]).sqrt().item()),
                 "rel_err_eff_rank": rel((ev.sum() ** 2 / (ev ** 2).sum()).item(),
                                         (evr.sum() ** 2 / (evr ** 2).sum()).item()),
                 "max_rel_err_top8_eig": max(rel(ev[-i].item(), evr[-i].item()) for i in range(1, 9)),
                 "abs_cos_u1": abs(float(U[:, -1] @ Ur[:, -1])),
                 "rel_fro_G": (torch.linalg.norm(G - Gr) / torch.linalg.norm(Gr)).item()}
            rep[key] = r
            save(rep)
            print(key, r, flush=True)


if __name__ == "__main__":
    main()
