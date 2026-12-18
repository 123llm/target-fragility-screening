"""Diagnostic for the GeoChat conversion (DECISIONS F20 addendum; exploratory, not used in any analysis).
GeoChat's clean accuracy on C was 0.497 with 87% 'Yes' replies, below the majority rate and below LLaVA-1.5 (0.66).
Before running E, check on clean C images whether this is a conversion/prompt fault or the model's behaviour:
  A  GeoChat, the run's prompt (system + 'Answer with yes or no.')
  B  GeoChat, GeoChat's own short-answer suffix ('Answer the question using a single word or phrase.')
  C  LLaVA-1.5 with the same system-prompt template as A (does the template alone cause the yes bias?)
  D  GeoChat free-form descriptions of 3 images (is the vision pathway intact?)
  python scripts/diag_geochat.py --n 20
Output: results/S11_geochat/diag/diag.json
"""
import argparse
import collections
import gc
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pipeline as P  # noqa: E402
from eval import parsers as ps  # noqa: E402
from run_eval import BATCH, items  # noqa: E402

SHORT = "\nAnswer the question using a single word or phrase."


def run(m, keys, texts_fn):
    st = collections.Counter()
    for key in keys:
        its = items("earthvqa", key, "yesno")
        img = Image.fromarray(P.load_clean("earthvqa", key))
        for s in range(0, len(its), BATCH):
            b = its[s:s + BATCH]
            inp = m.proc(images=[img] * len(b), text=texts_fn([x[1] for x in b]), return_tensors="pt",
                         padding=True).to("cuda", torch.float16)
            out = m.model.generate(**inp, max_new_tokens=4, do_sample=False)
            raw = m.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, x in zip(raw, b):
                p = ps.parse("yesno", r)
                st["n"] += 1
                st["correct"] += p == x[2]
                st["yes"] += p == "Yes"
                st["invalid"] += p == "INVALID"
    n = st["n"]
    return {"n": n, "acc": st["correct"] / n, "pred_yes": st["yes"] / n, "invalid": st["invalid"] / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    P.guard_set("earthvqa", "C")
    keys = P.images("earthvqa", "C")[:a.n]
    gt = [x[2] for k in keys for x in items("earthvqa", k, "yesno")]
    res = {"images": keys, "gt_yes_rate": sum(g == "Yes" for g in gt) / len(gt)}
    from models import lvlm
    g = lvlm.load("geochat")
    sysm = g.SYSTEM
    res["A_geochat_run_prompt"] = run(g, keys, lambda qs: g._texts(qs, "yesno"))
    res["B_geochat_short_suffix"] = run(g, keys, lambda qs: [f"{sysm} USER: <image>\n{q}{SHORT} ASSISTANT:" for q in qs])
    caps = []
    for key in keys[:3]:
        img = Image.fromarray(P.load_clean("earthvqa", key))
        inp = g.proc(images=[img], text=[f"{sysm} USER: <image>\nDescribe the image in detail. ASSISTANT:"],
                     return_tensors="pt").to("cuda", torch.float16)
        out = g.model.generate(**inp, max_new_tokens=80, do_sample=False)
        caps.append({"image": key, "text": g.proc.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                                                skip_special_tokens=True)[0]})
    res["D_geochat_descriptions"] = caps
    del g
    gc.collect()
    torch.cuda.empty_cache()
    m = lvlm.load("llava")
    res["C_llava_system_template"] = run(m, keys, lambda qs: [f"{sysm} USER: <image>\n{m.wrap(q, 'yesno')} ASSISTANT:"
                                                              for q in qs])
    res["C0_llava_own_template"] = run(m, keys, lambda qs: m._texts(qs, "yesno"))
    out = ROOT / "results" / "S11_geochat" / "diag" / "diag.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
