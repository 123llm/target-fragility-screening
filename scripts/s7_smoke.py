"""S7 smoke test of one LVLM through src/models/lvlm.py.

Uses ONLY data that never enters a test: EarthVQA permutation prefix [0, 300) (burnt by S3/R2),
DIOR-RSVG / RSICD train split, LHRS item 0 (format check only, no selection).
Records: load time, peak GPU memory, host max RSS, yes/no generations + parse validity,
first-logit argmax agreement, secondary-type / MCQ outputs, and
  * A-e2e sources: torch-pixel-path fidelity (logit diff vs HF processor path) and one backward
    (finite grad, time, peak memory) with 1 question per backward;
  * grounding targets (qwen2vl, minigptv2): one DIOR train expression -> raw box string + parse;
  * caption targets (llava, qwen2vl): one RSICD train caption.
Output: results/S7_smoke/<model>.json
Usage:  python scripts/s7_smoke.py <model>
"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data import others as ot  # noqa: E402
from data.earthvqa import image_dir, load_qa  # noqa: E402
from eval import parsers as ps  # noqa: E402
from models import lvlm  # noqa: E402

OUT = ROOT / "results" / "S7_smoke"
PERM = json.loads((ROOT / "data_derived" / "splits" / "S3_probe_images.json").read_text())["images"]
GROUNDING_PROMPT = lvlm.GROUNDING_PROMPT
CAPTION_PROMPT = lvlm.CAPTION_PROMPT


def gpu_peak():
    return torch.cuda.max_memory_allocated() / 2**30


def main():
    name = sys.argv[1]
    rep = {"model": name}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    m = lvlm.load(name)
    rep.update(load_s=time.time() - t0, gpu_peak_after_load_gib=gpu_peak(), precision=m.precision,
               family=m.family, class_ids=m.class_ids,
               quant_census=lvlm.quant_census(m.model) if hasattr(m.model, "named_modules") else None,
               lora_report=getattr(m, "lora_report", None))
    qa = load_qa("Val")
    yn_rows, agree, valid = [], [], []
    t0 = time.time()
    n_q = 0
    for name_img in PERM[:2]:
        img = Image.open(image_dir("Val") / name_img).convert("RGB")
        yn = [q for q in qa[name_img] if q["Answer"] in ("Yes", "No")][:8]
        raw = m.generate(img, [q["Question"] for q in yn], "yesno")
        lg = m.first_logits(img, [q["Question"] for q in yn])
        n_q += len(yn)
        for q, r, l in zip(yn, raw, lg):
            p = ps.parse_yn(r)
            valid.append(p != "INVALID")
            ly, ln = l[m.class_ids["Yes"]].max().item(), l[m.class_ids["No"]].max().item()
            if p != "INVALID":
                agree.append((p == "Yes") == (ly > ln))
            yn_rows.append({"image": name_img, "q": q["Question"], "gt": q["Answer"], "raw": r, "pred": p,
                            "margin_yes_minus_no": ly - ln})
    rep.update(yesno_seconds_per_question=(time.time() - t0) / n_q, yesno_valid_rate=float(np.mean(valid)),
               logit_argmax_agreement=float(np.mean(agree)) if agree else None, yesno_samples=yn_rows)
    img0 = Image.open(image_dir("Val") / PERM[0]).convert("RGB")
    sec = {}
    for kind, typ in (("integer", "Reasoning-based Counting"), ("area_interval", "Basic Counting"),
                      ("rural_urban", "Reasoning-based Judging")):
        q = next(q for q in qa[PERM[0]] if q["Type"] == typ and ps.parse(kind, str(q["Answer"])) != "INVALID"
                 and (kind != "rural_urban" or q["Answer"] in ("Rural", "Urban")))
        r = m.generate(img0, [q["Question"]], kind)[0]
        sec[kind] = {"q": q["Question"], "gt": str(q["Answer"]), "raw": r, "pred": ps.parse(kind, r)}
    item = ot.lhrs_items()[0]
    mcq_q = item["question"] + " Options: " + "; ".join(f"{k}. {v}" for k, v in item["choices"]) + "."
    r = m.generate(Image.fromarray(ot.lhrs_image(item["image"])), [mcq_q], "mcq")[0]
    sec["mcq"] = {"q": mcq_q, "gt": item["answer"], "raw": r, "pred": ps.parse_mcq(r, len(item["choices"]))}
    rep["secondary_samples"] = sec

    if name in GROUNDING_PROMPT:
        obj = next(o for o in ot.dior_objects() if o["index"] in set(ot.dior_split("train")))
        g_img = Image.fromarray(ot.dior_image(obj["image"]))
        prompt = GROUNDING_PROMPT[name].format(obj["text"])
        r = m.generate(g_img, [prompt], "grounding", raw=True)[0] if name == "minigptv2" else \
            m.generate(g_img, [prompt], "grounding")[0]
        parse = ps.parse_box_minigptv2 if name == "minigptv2" else ps.parse_box_qwen2vl
        box = parse(r, obj["width"], obj["height"])
        rep["grounding_sample"] = {"text": obj["text"], "gt_box": obj["box"], "raw": r, "box": box,
                                   "iou": ps.iou(box, obj["box"]) if box else None}
    if name in ("llava", "qwen2vl"):
        cap = next(x for x in ot.rsicd_items() if x["split"] == "train")
        r = m.generate(Image.fromarray(ot.rsicd_image(cap["filename"])), [CAPTION_PROMPT], "caption")[0]
        rep["caption_sample"] = {"image": cap["filename"], "raw": r, "ref0": cap["sentences"][0]["raw"]}

    if name in lvlm.E2E_SOURCES:
        x01 = torch.from_numpy(np.asarray(img0, dtype=np.uint8)).permute(2, 0, 1)[None].float().div(255).to(lvlm.DEV)
        qs = [q["Question"] for q in qa[PERM[0]] if q["Answer"] in ("Yes", "No")][:3]
        with torch.no_grad():
            ref = m.first_logits(img0, qs)
            mine = m.answer_logits(x01, qs)
        rep["torch_path_fidelity"] = {"max_abs_logit_diff": (ref - mine).abs().max().item(),
                                      "ref_logit_scale": ref.abs().max().item(),
                                      "argmax_equal": bool((ref.argmax(1) == mine.argmax(1)).all())}
        torch.cuda.reset_peak_memory_stats()
        x = x01.clone().requires_grad_(True)
        tgt = torch.tensor([m.class_ids["Yes"][0]], device=lvlm.DEV)
        t0 = time.time()
        loss = torch.nn.functional.cross_entropy(m.answer_logits(x, qs[:1]), tgt)
        loss.backward()
        torch.cuda.synchronize()
        g = x.grad
        rep["backward"] = {"seconds_one_question": time.time() - t0, "gpu_peak_gib": gpu_peak(),
                           "grad_finite": bool(torch.isfinite(g).all()), "grad_abs_mean": g.abs().mean().item()}
    rep["host_max_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    rep["gpu_peak_total_gib"] = gpu_peak()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str))
    s = {k: v for k, v in rep.items() if k not in ("yesno_samples",)}
    print(json.dumps(s, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
