"""S3-R2 confirmatory analysis — implements DECISIONS.md A4 exactly.

Inputs (all under results/S3R2/, produced on images [100, 300) of the frozen
permutation): transfer_probe_rows.jsonl, lvlm_probe_rows.jsonl, margin_rows.jsonl.
Primary: llava <- eva_vit_g_blip2opt @8/255, predictor m_med (predicted sign < 0).
Gate: (1) CI_hi(rho(m_med, flip)) < 0; (2) CI_lo(|rho(m_med)| - |rho(b*)|) > 0,
b* = baseline in B with largest |rho| on the full sample; (3) partial
rho(m_med, flip | rand_flip) < 0 and its CI_hi < 0.
Output: results/S3R2/r2_analysis.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from s3_gram import probe_images  # noqa: E402
from s3_lvlm_analysis import MIN_CORRECT, image_metrics  # noqa: E402
from s3_probe_analysis import boot, partial_spearman, spearman  # noqa: E402

RES = ROOT / "results" / "S3R2"
SRC_BASE = ("pix_std", "laplacian_energy", "src_feat_norm", "grad_l1_featnorm", "src_random_drift")
BASELINES = SRC_BASE + ("clean_acc",)
CANDIDATES = ("m_med", "rand_flip", "frac_lt1", "m_min")
PRIMARY = ("llava", "eva_vit_g_blip2opt", 8)


def load(name):
    return [json.loads(l) for l in (RES / name).read_text().splitlines()]


def main():
    explored = set(probe_images()[:100])
    lv = {(r["target"], r["source"], r["image"], r["condition"]): r for r in load("lvlm_probe_rows.jsonl")}
    probe = load("transfer_probe_rows.jsonl")
    mrows = {(r["target"], r["image"]): r for r in load("margin_rows.jsonl")}
    overlap = {k[2] for k in lv} & explored
    assert not overlap, f"confirmatory set overlaps the exploratory 100: {sorted(overlap)[:5]}"
    rng = np.random.default_rng(0)
    rep = {"spec": "DECISIONS.md A4", "min_correct": MIN_CORRECT, "results": {}}
    for tgt, src in sorted({(k[0], k[1]) for k in lv}):
        for e in (4, 8):
            P = {p["image"]: p for p in probe if p["source"] == src and p["eps_8bit"] == e}
            recs, excluded, missing = [], 0, 0
            for im in sorted({k[2] for k in lv if k[0] == tgt and k[1] == src}):
                c, a, b = (lv.get((tgt, src, im, x)) for x in ("clean", f"adv{e}", f"rand{e}"))
                mr = mrows.get((tgt, im))
                if not (c and a and b and mr and im in P):
                    missing += 1
                    continue
                assert mr["gt"] == c["gt"]
                ma, mb = image_metrics(c, a), image_metrics(c, b)
                if ma is None or ma["n_correct"] < MIN_CORRECT:
                    excluded += 1
                    continue
                C = [i for i in range(len(c["gt"])) if c["pred"][i] == c["gt"][i]]
                mg = np.array([mr["margin_correct"][i] for i in C])
                recs.append({"flip": ma["flip_rate"], "rand_flip": mb["flip_rate"],
                             "clean_acc": ma["clean_acc"], "m_med": float(np.median(mg)),
                             "m_min": float(mg.min()), "frac_lt1": float(np.mean(mg < 1.0)),
                             **{k: P[im][k] for k in SRC_BASE}})
            n = len(recs)
            if n < 8:
                continue
            y = np.array([r["flip"] for r in recs])
            X = {k: np.array([r[k] for r in recs]) for k in CANDIDATES + BASELINES}
            z = X["rand_flip"]
            blk = {"n_images": n, "n_excluded_lt_min_correct": excluded, "n_missing": missing,
                   "mean_flip_adv": float(y.mean()), "mean_flip_rand": float(z.mean()),
                   "frac_images_rand_flip_zero": float(np.mean(z == 0)), "predictors": {}}
            best = max(BASELINES, key=lambda k: abs(spearman(X[k], y)))
            blk["best_baseline"] = best
            for k, x in X.items():
                d = {"spearman": spearman(x, y), "ci95": boot(lambda i: spearman(x[i], y[i]), n, rng)}
                if k in CANDIDATES:
                    xb = X[best]
                    diff = lambda i: abs(spearman(x[i], y[i])) - abs(spearman(xb[i], y[i]))
                    d["minus_best_baseline"] = {"abs_rho_diff": diff(np.arange(n)), "ci95": boot(diff, n, rng)}
                if k != "rand_flip":
                    d["partial_given_rand_flip"] = partial_spearman(x, y, z)
                    d["partial_ci95"] = boot(lambda i: partial_spearman(x[i], y[i], z[i]), n, rng)
                blk["predictors"][k] = d
            if (tgt, src, e) == PRIMARY:
                m = blk["predictors"]["m_med"]
                c1 = m["ci95"][1] < 0
                c2 = m["minus_best_baseline"]["ci95"][0] > 0
                c3 = m["partial_given_rand_flip"] < 0 and m["partial_ci95"][1] < 0
                verdict = "PASS" if (c1 and c2 and c3) else ("DOWNGRADE" if (c1 and c3) else "STOP")
                rep["gate"] = {"combo": f"{tgt}<-{src}@{e}/255", "c1_ci_hi_lt_0": c1,
                               "c2_gain_ci_lo_gt_0": c2, "c3_partial_lt_0_ci_hi_lt_0": c3,
                               "verdict": verdict}
            rep["results"][f"{tgt}<-{src}@{e}/255"] = blk
    (RES / "r2_analysis.json").write_text(json.dumps(rep, indent=2))
    for k, b in rep["results"].items():
        print(f"\n=== {k} n={b['n_images']} (excluded {b['n_excluded_lt_min_correct']}, missing {b['n_missing']}) "
              f"flip adv={b['mean_flip_adv']:.3f} rand={b['mean_flip_rand']:.3f} "
              f"rand0={b['frac_images_rand_flip_zero']:.2f} best baseline={b['best_baseline']}")
        for p, v in b["predictors"].items():
            s = f"   {p:18s} rho={v['spearman']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]"
            if "partial_given_rand_flip" in v:
                s += f" partial|rand={v['partial_given_rand_flip']:+.3f} [{v['partial_ci95'][0]:+.3f},{v['partial_ci95'][1]:+.3f}]"
            if "minus_best_baseline" in v:
                g = v["minus_best_baseline"]
                s += f" gain={g['abs_rho_diff']:+.3f} [{g['ci95'][0]:+.3f},{g['ci95'][1]:+.3f}]"
            print(s)
    print("\nGATE:", json.dumps(rep.get("gate")))


if __name__ == "__main__":
    main()
