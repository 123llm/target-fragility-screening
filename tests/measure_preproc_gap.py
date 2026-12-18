"""CPU measurement (S7/S15; DECISIONS F5): our differentiable preprocessing (data/preprocess.py and lvlm.resize_norm,
torch bicubic+antialias = PIL float bicubic) vs the HF image processors of the three source pipelines. The processors
additionally round each resampling pass to uint8 and clip bicubic overshoot (non-differentiable).
Inputs: 3 EarthVQA pilot images (S3 probe prefix) at 1024^2, the same cropped to 1024x700 (non-square; CLIP crop path),
and 3 RSVQA-LR calibration tiles (256^2, upsampling). No labels or model outputs are used.
Reported per (pipeline, image): max / mean |difference| in normalised units and in 8-bit levels, fraction of values
off by more than one level; plus an affine-linearity residual of the preprocessing (needed by the exact Gram).
Output: results/S7_smoke/preproc_gap.json (measurement only; no pass/fail).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.earthvqa import image_dir  # noqa: E402
from data.preprocess import preprocess_for, to_x01  # noqa: E402
from data.rsvqa_lr import load_image as rs_load, load_split  # noqa: E402
from models.lvlm import resize_norm  # noqa: E402
from models.vision_towers import SPECS  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

M = Path("/home/llm123/paper/LVLM/models")
PERM = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"]


def qwen_ours(x01, ip):
    side = 448
    y = resize_norm(x01, side, mean=tuple(ip.image_mean), std=tuple(ip.image_std))[0]
    y = y.unsqueeze(0).repeat(ip.temporal_patch_size, 1, 1, 1)
    p, m, g = ip.patch_size, ip.merge_size, side // ip.patch_size
    y = y.reshape(1, ip.temporal_patch_size, 3, g // m, m, p, g // m, m, p).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return y.reshape(g * g, -1)


def main():
    procs = {"eva_vit_g_blip2opt": AutoProcessor.from_pretrained(M / "blip2-opt-2.7b").image_processor,
             "clip_vit_l_llava": AutoProcessor.from_pretrained(M / "llava-1.5-7b-hf").image_processor,
             "qwen2vl": AutoProcessor.from_pretrained(M / "Qwen2-VL-7B-Instruct", min_pixels=448 * 448,
                                                      max_pixels=448 * 448).image_processor}
    imgs = []
    for n in PERM[:3]:
        im = np.asarray(Image.open(image_dir("Val") / n).convert("RGB"))
        imgs += [(f"earthvqa/{n}", im), (f"earthvqa/{n}[crop1024x700]", np.ascontiguousarray(im[:700]))]
    for i in load_split()["C"][:3]:
        imgs.append((f"rsvqa_lr/{i}", rs_load(int(i))))
    rep = {"rows": []}
    for key, ip in procs.items():
        level = 1 / 255 / min(ip.image_std)
        for name, im in imgs:
            if key == "qwen2vl" and "crop" in name:
                continue  # min_pixels = max_pixels = 448^2: only the square resize is used in this study
            ref = ip(images=[Image.fromarray(im)], return_tensors="pt")["pixel_values"].double()
            x01 = to_x01(im, device="cpu", dtype=torch.float64)
            ours = (qwen_ours(x01, ip) if key == "qwen2vl" else preprocess_for(SPECS[key]["preproc"])(x01)).double()
            if ours.shape != ref.shape:
                rep["rows"].append({"pipeline": key, "image": name, "shape_mismatch": [list(ours.shape), list(ref.shape)]})
                continue
            d = (ours - ref).abs()
            row = {"pipeline": key, "image": name, "shape": list(im.shape), "max": d.max().item(), "mean": d.mean().item(),
                   "max_levels": d.max().item() / level, "mean_levels": d.mean().item() / level,
                   "frac_gt_1level": (d > 1.01 * level).double().mean().item()}
            rep["rows"].append(row)
            print(json.dumps(row), flush=True)
    ok = [r for r in rep["rows"] if "mean" in r]
    rep["summary"] = {"mean_levels_range": [min(r["mean_levels"] for r in ok), max(r["mean_levels"] for r in ok)],
                      "frac_gt_1level_max": max(r["frac_gt_1level"] for r in ok),
                      "shape_mismatches": sum("shape_mismatch" in r for r in rep["rows"])}
    g = torch.Generator().manual_seed(0)
    a = torch.rand(1, 3, 300, 410, generator=g, dtype=torch.float64)
    b = torch.rand(1, 3, 300, 410, generator=g, dtype=torch.float64)
    pre = preprocess_for(SPECS["clip_vit_l_llava"]["preproc"])
    rep["summary"]["affine_residual"] = (pre(0.3 * a + 1.7 * b) - (0.3 * pre(a) + 1.7 * pre(b) - pre(torch.zeros_like(a)))).abs().max().item()
    (ROOT / "results" / "S7_smoke" / "preproc_gap.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["summary"]))


if __name__ == "__main__":
    main()
