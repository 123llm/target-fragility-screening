"""S3 audit of the target-margin candidate m_T (clean images only).

m_T is estimated WITHOUT any attack output: for each EarthVQA Val Yes/No
question of a probe image, one forward pass of the TARGET LVLM on the CLEAN
image gives the first-answer-token logits; margin = logit(correct class) -
logit(other class), each class logit = max over its surface variants
(Yes/yes/ Yes/ yes, No/...). Image-level m_T = median margin over the
questions the target answers correctly on the clean image (same denominator
as s3_lvlm_analysis; MIN_CORRECT applies). The stored per-question margins
allow other aggregations to be recomputed.

Usage:
  python scripts/s3_margin.py run <target> <n_images>   -> results/S3/margin_rows.jsonl
  python scripts/s3_margin.py analyze                    -> results/S3/margin_analysis.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from data.earthvqa import image_dir, load_qa  # noqa: E402
from s3_gram import image_slice, probe_images  # noqa: E402

RES = ROOT / "results" / "S3"
OUT = Path(os.environ.get("S3_MARGIN_OUT", RES / "margin_rows.jsonl"))
BATCH = 8


def class_ids(tok):
    ids = {}
    for cls in ("Yes", "No"):
        s = set()
        for v in (cls, cls.lower(), " " + cls, " " + cls.lower()):
            # first token carrying text (Llama encodes " Yes" as a bare "▁" + "Yes")
            e = [t for t in tok.encode(v, add_special_tokens=False) if tok.decode([t]).strip()]
            if e:
                s.add(e[0])
        ids[cls] = sorted(s)
    assert not set(ids["Yes"]) & set(ids["No"]), ids
    return ids


def llava_inputs(m, img, qs):
    texts = [m.proc.apply_chat_template([{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": f"{q} Answer with yes or no."}]}],
        add_generation_prompt=True) for q in qs]
    return m.proc(images=[img] * len(texts), text=texts, return_tensors="pt",
                  padding=True).to("cuda:0", torch.float16)


def blip2_inputs(m, img, qs):
    return m.proc(images=[img] * len(qs), text=[f"Question: {q} Answer:" for q in qs],
                  return_tensors="pt", padding=True).to("cuda:0", torch.float16)


def run(tgt, n):
    from s3_lvlm_probe import TARGETS
    done = set()
    if OUT.exists():
        done = {(json.loads(l)["target"], json.loads(l)["image"]) for l in OUT.read_text().splitlines()}
    m = TARGETS[tgt]()
    build = llava_inputs if tgt == "llava" else blip2_inputs
    ids = class_ids(m.proc.tokenizer)
    qa = load_qa("Val")
    for i, name in enumerate(image_slice(n)):
        if (tgt, name) in done:
            continue
        yn = [q for q in qa[name] if q["Answer"] in ("Yes", "No")]
        with Image.open(image_dir("Val") / name) as im:
            img = im.convert("RGB")
        ly, ln = [], []
        for s in range(0, len(yn), BATCH):
            inp = build(m, img, [q["Question"] for q in yn[s:s + BATCH]])
            with torch.no_grad():
                lg = m.model(**inp).logits[:, -1, :].float()
            ly += lg[:, ids["Yes"]].max(1).values.tolist()
            ln += lg[:, ids["No"]].max(1).values.tolist()
        gt = [q["Answer"] for q in yn]
        row = {"target": tgt, "image": name, "class_token_ids": ids, "gt": gt,
               "logit_yes": ly, "logit_no": ln,
               "margin_correct": [(a - b) if g == "Yes" else (b - a) for a, b, g in zip(ly, ln, gt)]}
        with OUT.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{i+1}/{n}] {tgt} {name}", flush=True)


def analyze():
    from s3_lvlm_analysis import MIN_CORRECT, image_metrics
    from s3_probe_analysis import boot, gram_predictors, partial_spearman, spearman
    TRIV = ("src_feat_norm", "grad_l1_featnorm", "pix_std", "laplacian_energy", "src_random_drift")
    mrows = {(json.loads(l)["target"], json.loads(l)["image"]): json.loads(l)
             for l in OUT.read_text().splitlines()}
    lv = {}
    for l in (RES / "lvlm_probe_rows.jsonl").read_text().splitlines():
        r = json.loads(l)
        lv[(r["target"], r["source"], r["image"], r["condition"])] = r
    probe = [json.loads(l) for l in (RES / "transfer_probe_rows.jsonl").read_text().splitlines()]
    rng = np.random.default_rng(0)
    rep = {"min_correct": MIN_CORRECT, "results": {}}
    for tgt, src in sorted({(k[0], k[1]) for k in lv}):
        gp = gram_predictors(src)
        for e in (4, 8):
            P = {p["image"]: p for p in probe if p["source"] == src and p["eps_8bit"] == e}
            rec, agree = [], []
            for im in probe_images():
                c, a, b = (lv.get((tgt, src, im, x)) for x in ("clean", f"adv{e}", f"rand{e}"))
                mr = mrows.get((tgt, im))
                if not (c and a and b and mr and im in P and im in gp):
                    continue
                assert mr["gt"] == c["gt"]
                ma, mb = image_metrics(c, a), image_metrics(c, b)
                if ma is None or ma["n_correct"] < MIN_CORRECT:
                    continue
                C = [i for i in range(len(c["gt"])) if c["pred"][i] == c["gt"][i]]
                mg = [mr["margin_correct"][i] for i in C]
                valid = [i for i in range(len(c["gt"])) if c["pred"][i] in ("Yes", "No")]
                agree += [(c["pred"][i] == "Yes") == (mr["logit_yes"][i] > mr["logit_no"][i]) for i in valid]
                rec.append({"m_med": float(np.median(mg)), "m_min": float(np.min(mg)),
                            "frac_lt1": float(np.mean(np.array(mg) < 1.0)),
                            "y": ma["flip_rate"], "y0": mb["flip_rate"],
                            "kw": gp[im]["sigma_max_zca_lw"], "smr": gp[im]["sigma_max_raw"],
                            **{t: P[im][t] for t in TRIV}})
            if len(rec) < 8:
                continue
            n = len(rec)
            y, y0 = np.array([r["y"] for r in rec]), np.array([r["y0"] for r in rec])
            preds = {k: np.array([r[k] for r in rec]) for k in ("m_med", "m_min", "frac_lt1", "kw", "smr") + TRIV}
            # pre-declared combination: kappa_W / m_T (rank-based, no fitting)
            preds["kw_over_m_med"] = preds["kw"] / np.maximum(preds["m_med"], 1e-6)
            blk = {"n_images": n, "clean_pred_vs_logit_argmax_agreement": float(np.mean(agree)),
                   "m_med_median": float(np.median(preds["m_med"])), "predictors": {}}
            best = max(TRIV, key=lambda k: abs(spearman(preds[k], y)))
            for k, x in preds.items():
                d = {"spearman": spearman(x, y), "ci95": boot(lambda i: spearman(x[i], y[i]), n, rng),
                     "partial_given_rand_flip": partial_spearman(x, y, y0)}
                if k in ("m_med", "m_min", "frac_lt1", "kw_over_m_med"):
                    diff = lambda i: abs(spearman(x[i], y[i])) - abs(spearman(preds[best][i], y[i]))
                    d["minus_best_trivial"] = {"best_trivial": best, "abs_rho_diff": diff(np.arange(n)),
                                               "ci95": boot(diff, n, rng)}
                blk["predictors"][k] = d
            rep["results"][f"{tgt}<-{src}@{e}/255"] = blk
    (RES / "margin_analysis.json").write_text(json.dumps(rep, indent=2))
    for k, b in rep["results"].items():
        print(f"\n=== {k} n={b['n_images']} argmax-agree={b['clean_pred_vs_logit_argmax_agreement']:.3f} "
              f"median m_T={b['m_med_median']:.2f}")
        for p, v in b["predictors"].items():
            extra = ""
            if "minus_best_trivial" in v:
                mm = v["minus_best_trivial"]
                extra = f"  -best({mm['best_trivial']})={mm['abs_rho_diff']:+.3f} CI[{mm['ci95'][0]:+.3f},{mm['ci95'][1]:+.3f}]"
            print(f"   {p:18s} rho={v['spearman']:+.3f} CI[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] "
                  f"partial={v['partial_given_rand_flip']:+.3f}{extra}")
    print("\nwrote", RES / "margin_analysis.json")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        analyze()
