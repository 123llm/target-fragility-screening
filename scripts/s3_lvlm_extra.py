"""S3 supplementary LVLM-level checks (descriptive; written after the gate failed).

Per (target, source, eps): Spearman of the adversarial flip rate with
  (a) the target's flip rate under the matched random +-eps noise,
  (b) clean accuracy (recorded by s3_lvlm_analysis),
  (c) the feature-level target-tower drift of the same perturbation,
with image bootstrap CIs. -> results/S3/lvlm_extra.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from s3_lvlm_analysis import MIN_CORRECT, image_metrics  # noqa: E402
from s3_probe_analysis import boot, spearman  # noqa: E402

RES = ROOT / "results" / "S3"
TOWER_OF = {"llava": "clip_vit_l_llava", "blip2opt": "eva_vit_g_blip2opt"}
lv = {}
for l in (RES / "lvlm_probe_rows.jsonl").read_text().splitlines():
    r = json.loads(l)
    lv[(r["target"], r["source"], r["image"], r["condition"])] = r
probe = [json.loads(l) for l in (RES / "transfer_probe_rows.jsonl").read_text().splitlines()]
rng = np.random.default_rng(0)
rep = {}
for tgt, src in sorted({(k[0], k[1]) for k in lv}):
    for e in (4, 8):
        P = {p["image"]: p for p in probe if p["source"] == src and p["eps_8bit"] == e}
        a_, r_, c_, f_ = [], [], [], []
        for im in sorted({k[2] for k in lv if k[0] == tgt and k[1] == src}):
            c, a, b = (lv.get((tgt, src, im, x)) for x in ("clean", f"adv{e}", f"rand{e}"))
            if not (c and a and b) or im not in P:
                continue
            ma, mb = image_metrics(c, a), image_metrics(c, b)
            if ma is None or ma["n_correct"] < MIN_CORRECT:
                continue
            a_.append(ma["flip_rate"]); r_.append(mb["flip_rate"]); c_.append(ma["clean_acc"])
            key = f"tgt_tok_cos_drift__{TOWER_OF[tgt]}"
            key = key if key in P[im] else f"src_tok_cos_drift__{TOWER_OF[tgt]}"
            f_.append(P[im][key])
        a_, r_, c_, f_ = map(np.array, (a_, r_, c_, f_))
        n = len(a_)
        blk = {"n": n}
        for name, x in (("rand_flip", r_), ("clean_acc", c_), ("feature_drift_of_target_tower", f_)):
            blk[name] = {"spearman": spearman(x, a_), "ci95": boot(lambda i: spearman(x[i], a_[i]), n, rng)}
        blk["frac_images_rand_flip_zero"] = float(np.mean(r_ == 0))
        rep[f"{tgt}<-{src}@{e}/255"] = blk
(RES / "lvlm_extra.json").write_text(json.dumps(rep, indent=2))
for k, b in rep.items():
    s = "  ".join(f"{m}={b[m]['spearman']:+.3f}[{b[m]['ci95'][0]:+.3f},{b[m]['ci95'][1]:+.3f}]"
                  for m in ("rand_flip", "clean_acc", "feature_drift_of_target_tower"))
    print(f"{k:38s} n={b['n']} rand0={b['frac_images_rand_flip_zero']:.2f}  {s}")
