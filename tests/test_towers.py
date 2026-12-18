"""S7 tower checks for the three A-enc sources (fp32, tower-only).

1. Each tower (EVA-ViT-g/224, CLIP-L/336 hidden[-2], Qwen2-VL ViT/448 pre-merger): forward on a burnt
   EarthVQA image (permutation prefix), one backward of the A-enc loss (mean token cosine to the clean
   features) w.r.t. x01 at native 1024^2 -> finite grad, seconds, peak GPU memory.
2. Qwen tower fidelity vs the full Qwen2-VL target (vision kept unquantised, bf16):
   (a) our torch patchify vs the HF processor pixel_values on the same image;
   (b) token cosine between tower(fp32, our pixels) and model.visual(bf16, processor pixels).
Output: results/S7_smoke/towers.json. Exit 1 if a check fails.
Original thresholds (S7, failed and amended in DECISIONS F5 with the diagnosis below): Qwen pixel max-abs
diff < 0.1; mean token cosine >= 0.99; 1st-percentile token cosine >= 0.95. Both the pixel-max and the p01
criteria proved ill-posed: torch bicubic+antialias equals PIL's float bicubic (1e-5 uint8 levels), the whole
pixel gap is PIL's uint8 two-pass rounding + clipping of bicubic overshoot (non-differentiable), and the
already accepted CLIP pipeline scores token p01 0.27 under the same comparison (tests/diag_qwen_fidelity.py).
Amended thresholds (frozen before this re-run): grad finite; grid equal; kernel identity torch-vs-PIL(float)
<= 1e-3 uint8 levels; vs the processor mean |diff| <= 0.5 uint8 levels and <= 1% of values off by > 1 level;
mean token cosine >= 0.99; pooled-feature cosine >= 0.99 (the S3 criterion of tests/test_preprocess.py).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.earthvqa import image_dir  # noqa: E402
from data.preprocess import preprocess_for  # noqa: E402
from models.vision_towers import SPECS, build_tower  # noqa: E402
import pipeline as P  # noqa: E402

PERM = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"]
OUT = ROOT / "results" / "S7_smoke" / "towers.json"


def main():
    P.vram_guard()
    img = Image.open(image_dir("Val") / PERM[0]).convert("RGB")
    x01 = torch.from_numpy(np.asarray(img, dtype=np.uint8)).permute(2, 0, 1)[None].float().div(255).cuda()
    rep, fails = {}, []
    for name in ("eva_vit_g_blip2opt", "clip_vit_l_llava", "qwen2vl_vit"):
        torch.cuda.reset_peak_memory_stats()
        tw = build_tower(name, dtype=torch.float32)
        pre = preprocess_for(SPECS[name]["preproc"])
        with torch.no_grad():
            h0 = tw(pre(x01))
        x = (x01 + 0.01 * torch.randn_like(x01)).clamp(0, 1).requires_grad_(True)
        t0 = time.time()
        loss = F.cosine_similarity(tw(pre(x)), h0, dim=-1).mean()
        loss.backward()
        torch.cuda.synchronize()
        r = {"tokens": list(h0.shape), "seconds_fwd_bwd": time.time() - t0,
             "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
             "grad_finite": bool(torch.isfinite(x.grad).all()), "grad_abs_mean": x.grad.abs().mean().item()}
        if not r["grad_finite"]:
            fails.append(f"{name}: non-finite grad")
        rep[name] = r
        print(name, r)
        if name == "qwen2vl_vit":
            q_tower = tw
        else:
            del tw
            torch.cuda.empty_cache()

    from models import lvlm
    q = lvlm.load("qwen2vl")
    inp = q._inputs(img, ["Is there a road?"])
    pv_ref, thw = inp["pixel_values"].float(), inp["image_grid_thw"]
    pv_mine, thw_mine = q.pixel_values(x01)
    d_pix = (pv_ref - pv_mine).abs()
    with torch.no_grad():
        visual = q.model.model.visual if hasattr(q.model, "model") and hasattr(q.model.model, "visual") else q.model.visual
        ref = visual(hidden_states=pv_ref.to(torch.bfloat16), grid_thw=thw).last_hidden_state.float()
        mine = q_tower(preprocess_for(SPECS["qwen2vl_vit"]["preproc"])(x01))[0]
    cos = F.cosine_similarity(ref, mine, dim=-1)
    level = 1 / 255 / min(q.std)                  # one uint8 level in normalised units (worst channel)
    from PIL import Image as _I
    pil_f = np.stack([np.asarray(_I.fromarray(np.asarray(img, dtype=np.float32)[..., c] / 255).resize((448, 448), _I.BICUBIC))
                      for c in range(3)])
    tor = F.interpolate(x01.double(), size=(448, 448), mode="bicubic", antialias=True, align_corners=False)[0].cpu().numpy()
    rep["qwen_fidelity"] = {"grid_equal": bool(torch.equal(thw.cpu(), thw_mine.cpu())),
                            "pixel_max_abs_diff": d_pix.max().item(), "pixel_mean_abs_diff": d_pix.mean().item(),
                            "pixel_mean_abs_levels": d_pix.mean().item() / level,
                            "pixel_frac_gt_1level": (d_pix > 1.01 * level).float().mean().item(),
                            "kernel_torch_vs_pil_float_levels": float(np.abs(tor - pil_f).max() * 255),
                            "pooled_cos": F.cosine_similarity(ref.mean(0), mine.mean(0), dim=0).item(),
                            "token_cos_mean": cos.mean().item(), "token_cos_p01": cos.quantile(0.01).item(),
                            "vision_quant_census": {k: v for k, v in lvlm.quant_census(q.model).items() if "visual" in k}}
    print(rep["qwen_fidelity"])
    f = rep["qwen_fidelity"]
    f["original_criteria_pass"] = bool(f["grid_equal"] and f["pixel_max_abs_diff"] < 0.1 and f["token_cos_mean"] >= 0.99
                                     and f["token_cos_p01"] >= 0.95)      # recorded, superseded (DECISIONS F5)
    if not (f["grid_equal"] and f["kernel_torch_vs_pil_float_levels"] <= 1e-3 and f["pixel_mean_abs_levels"] <= 0.5
            and f["pixel_frac_gt_1level"] <= 0.01 and f["token_cos_mean"] >= 0.99 and f["pooled_cos"] >= 0.99):
        fails.append("qwen tower fidelity below the amended threshold")
    if any("Linear4bit" in k for k in f["vision_quant_census"]):
        fails.append("Qwen2-VL vision tower is quantised")
    rep["fails"] = fails
    OUT.write_text(json.dumps(rep, indent=1))
    print("FAIL" if fails else "PASS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
