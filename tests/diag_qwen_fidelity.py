"""Diagnose the Qwen tower fidelity failure (tests/test_towers.py): separate preprocessing from precision.

(a) preprocessing: fp32 tower on HF-processor pixels vs fp32 tower on our torch pixels
(b) precision:     fp32 tower vs bf16 target visual, both on HF-processor pixels
(c) reference:     same comparison (a) for CLIP (LLaVA processor) to compare with the S3 towers
Three burnt images (EarthVQA permutation prefix). Output: results/S7_smoke/qwen_fidelity_diag.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.earthvqa import image_dir  # noqa: E402
from data.preprocess import preprocess_for  # noqa: E402
from models import lvlm  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402

PERM = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"]


def cos_stats(a, b):
    c = F.cosine_similarity(a.float(), b.float(), dim=-1)
    return {"mean": c.mean().item(), "p01": c.quantile(0.01).item(), "min": c.min().item()}


tower = build_tower("qwen2vl_vit", dtype=torch.float32)
pre = preprocess_for(SPECS["qwen2vl_vit"]["preproc"])
q = lvlm.load("qwen2vl")
visual = q.model.model.visual if hasattr(q.model.model, "visual") else q.model.visual
rep = []
for name in PERM[:3]:
    img = Image.open(image_dir("Val") / name).convert("RGB")
    x01 = torch.from_numpy(np.asarray(img, dtype=np.uint8)).permute(2, 0, 1)[None].float().div(255).cuda()
    inp = q._inputs(img, ["Is there a road?"])
    pv_ref, thw = inp["pixel_values"].float(), inp["image_grid_thw"]
    with torch.no_grad():
        f_tower_ref = tower.model(hidden_states=pv_ref, grid_thw=thw).last_hidden_state
        f_tower_mine = tower(pre(x01))[0]
        f_bf16_ref = visual(hidden_states=pv_ref.to(torch.bfloat16), grid_thw=thw).last_hidden_state
    rep.append({"image": name, "pixel_max_abs": (pv_ref - q.pixel_values(x01)[0]).abs().max().item(),
                "a_preprocessing_fp32": cos_stats(f_tower_ref, f_tower_mine),
                "b_precision_same_pixels": cos_stats(f_tower_ref, f_bf16_ref)})
    print(rep[-1])
del q, visual, tower
torch.cuda.empty_cache()
ll = lvlm.load("llava")
ct = build_tower("clip_vit_l_llava", dtype=torch.float32)
cpre = preprocess_for(SPECS["clip_vit_l_llava"]["preproc"])
for name in PERM[:3]:
    img = Image.open(image_dir("Val") / name).convert("RGB")
    x01 = torch.from_numpy(np.asarray(img, dtype=np.uint8)).permute(2, 0, 1)[None].float().div(255).cuda()
    pv = ll.proc.image_processor(images=img, return_tensors="pt")["pixel_values"].cuda().float()
    with torch.no_grad():
        rep.append({"image": name, "clip_pixel_max_abs": (pv - cpre(x01)).abs().max().item(),
                    "c_clip_preprocessing_fp32": cos_stats(ct(pv)[0], ct(cpre(x01))[0])})
    print(rep[-1])
(ROOT / "results" / "S7_smoke" / "qwen_fidelity_diag.json").write_text(json.dumps(rep, indent=1))
