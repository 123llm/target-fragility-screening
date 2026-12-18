"""S16 speed-up: kernel-level profile of one Gram VJP row (pilot image PERM[1]; DECISIONS F9).
  python tests/profile_gram_vjp.py qwen2vl_vit      -> logs/S16_speed/profile_<tower>.txt
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402
from data.earthvqa import load_image  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from estimators.spectral import ad_backend  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

tower = sys.argv[1]
P.vram_guard()
PERM = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"]
tw = build_tower(tower, dtype=torch.float32)
pre = preprocess_for(SPECS[tower]["preproc"])
x01 = to_x01(load_image("Val", PERM[1]), device="cuda")
x_in = pre(x01).detach().requires_grad_(True)
with ad_backend():
    torch.cuda.synchronize()
    t0 = time.time()
    f = tw(x_in)[0].float().mean(0)
    torch.cuda.synchronize()
    t_fwd = time.time() - t0
    eye = torch.eye(f.numel(), device="cuda")
    for i in range(2):
        torch.autograd.grad(f, x_in, grad_outputs=eye[i], retain_graph=True)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i in range(2, 7):
            torch.autograd.grad(f, x_in, grad_outputs=eye[i], retain_graph=True)
        torch.cuda.synchronize()
out = ROOT / "logs" / "S16_speed" / f"profile_{tower}.txt"
out.write_text(f"forward seconds {t_fwd:.3f}\n" + prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))
print(out.read_text())
