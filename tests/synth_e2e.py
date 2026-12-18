"""S12 synthetic ground-truth test of the whole analysis chain (c_phase.py -> e_phase.py -> make_tables.py).

Run with SYNTH=1 LIMIT=300 (src/pipeline.py): rows are written under results/S12_synth only, image keys and question
lists are the real calibration ones (no model output, no E image is used). Planted structure, per image a latent z ~ N(0,1):
  flips      each clean-correct question flips with p = sigmoid(a_eps + 1.5 z)      (all attacks / sources / targets)
  rand flips p = sigmoid(a_eps - 1.0 + 1.0 z)
  seed 1     same p, independent draws                                              -> N3 reliable (not flagged)
  F3 margin  margin_correct = exp(-1.2 z + 0.3 noise)                               -> F3 strongly predictive
  baselines  pix_std = 0.6 z + noise (moderate); other baselines pure noise          -> b* = pix_std
  F1 Gram    pure noise                                                              -> F1 no increment
  drift      tok_cos_drift pure noise                                                -> N2 supported
Expected (frozen here, before the run): every P1 pair has b* = pix_std; F3 verdict 'superior' in >= 80% of P1 pairs;
F1 verdict 'no_increment' in >= 80% of P1 pairs (F1 on 300 images); no pair flagged unreliable; N2 supported in
>= 80% of A-enc pairs; family verdicts F1 'no_detectable_increment', F3 'superior_found';
global 'R1_negative_claim_not_established'; RSVQA-LR replication present; F2 secondary result for the 5
EVA<->CLIP A-enc pairs (added with F2, DECISIONS F8, before its run); make_tables writes 4 tables.
Exit 1 on any failed expectation.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pipeline as P  # noqa: E402

assert P.SYNTH and P.SMOKE_LIMIT >= 300, "run with SYNTH=1 LIMIT=300"
import run_eval as R  # noqa: E402  (question lists only; no model is loaded)

GRID = (1, 2, 4, 8, 12, 16)
A_EPS = {1: -4.0, 2: -3.0, 4: -2.0, 8: -1.0, 12: -0.5, 16: 0.0}
TOWERS = tuple(P.TOWER_OF_FAMILY.values())
rng = np.random.default_rng(0)
sig = lambda x: 1 / (1 + np.exp(-x))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def gen(dataset, keys, with_e2e):
    conds = [P.cond_name("rand", e) for e in GRID]
    conds += [P.cond_name("enc", e, s, sd) for e in GRID for s in TOWERS for sd in (0, 1)]
    if with_e2e:
        conds += [P.cond_name("e2e", e, s, 0) for e in GRID for s in P.E2E_SOURCES]
    for key in keys:
        z = rng.normal()
        its = R.items(dataset, key, "yesno")
        qids, gt = [x[0] for x in its], [x[2] for x in its]
        nq = len(gt)
        flip = lambda g: "No" if g == "Yes" else "Yes"
        for t in P.TARGETS:
            clean = [g if rng.random() > 0.1 else flip(g) for g in gt]
            rows = [{"target": t, "dataset": dataset, "image": key, "condition": "clean", "kind": "yesno", "qids": qids,
                     "gt": gt, "raw": clean, "pred": clean}]
            for c in conds:
                pc = P.parse_condition(c)
                p = sig(A_EPS[pc["eps"]] - 1.0 + 1.0 * z) if pc["kind"] == "rand" else sig(A_EPS[pc["eps"]] + 1.5 * z)
                pred = [flip(cl) if (cl == g and rng.random() < p) else cl for cl, g in zip(clean, gt)]
                rows.append({"target": t, "dataset": dataset, "image": key, "condition": c, "kind": "yesno", "qids": qids,
                             "gt": gt, "raw": pred, "pred": pred})
            write(P.RES / "eval" / f"{t}.jsonl", rows)
            mc = list(np.exp(-1.2 * z + 0.3 * rng.normal(size=nq)))
            write(P.RES / "margin" / f"{t}.jsonl", [{"target": t, "dataset": dataset, "image": key, "qids": qids, "gt": gt,
                                                     "logit_yes": [0.0] * nq, "logit_no": [0.0] * nq, "margin_correct": mc,
                                                     "class_ids": {}}])
        feats = []
        for tw in TOWERS:
            feats.append({"dataset": dataset, "image": key, "tower": tw, "condition": "baseline",
                          "pix_std": 0.6 * z + rng.normal(), "laplacian_energy": rng.normal(), "src_feat_norm": rng.normal(),
                          "grad_l1_featnorm": rng.normal()})
            feats += [{"dataset": dataset, "image": key, "tower": tw, "condition": c, "tok_cos_drift": rng.normal()}
                      for c in conds if not c.startswith("e2e")]
            write(P.RES / "gram" / f"{tw}.jsonl", [{"tower": tw, "dataset": dataset, "image": key,
                                                    "sigma_max_raw": rng.normal(), "sigma_max_zca_lw": rng.normal(),
                                                    "frobenius": rng.normal(), "cond": 1.0, "eff_rank": 1.0}])
        write(P.RES / "features.jsonl", feats)
        if dataset == "earthvqa":   # F2 (secondary) coupling rows: pure noise
            e, c = TOWERS[0], TOWERS[1]
            write(P.RES / "rho.jsonl", [{"dataset": dataset, "image": key, "k": 8, "selfcheck_ok": True,
                                         f"{e}->{c}": {v: rng.normal() for v in ("rho_k", "rho_1", "c1", "c1_rel")},
                                         f"{c}->{e}": {v: rng.normal() for v in ("rho_k", "rho_1", "c1", "c1_rel")}}])


def run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, env=os.environ, capture_output=True, text=True)
    print(r.stdout[-3000:])
    if r.returncode:
        print(r.stderr[-4000:])
        sys.exit(f"FAILED: {args}")


def main():
    if P.BASE.exists():
        shutil.rmtree(P.BASE)
    gen("earthvqa", P.images("earthvqa", "C"), True)
    gen("rsvqa_lr", P.images("rsvqa_lr", "C"), False)
    run("scripts/c_phase.py", "--eps-only")
    run("scripts/c_phase.py")
    import hashlib
    P.FREEZE_LOG.write_text("synthetic selections sha256 " + hashlib.sha256(P.SELECTIONS.read_bytes()).hexdigest() + "\n")
    run("scripts/e_phase.py", "--e2e-set", "E_sub600", "--f1-set", "E_sub600")   # formal B = 2000 (frozen)
    run("scripts/make_tables.py")
    sel = json.loads(P.SELECTIONS.read_text())
    e = json.loads(P.EPHASE_OUT.read_text())
    fails, rep = [], {"eps_star": sel["eps_star"], "n_P1": len(sel["P1"])}
    pairs = {k: e["pairs"][k] for k in sel["P1"]}
    bstar = [k for k in sel["P1"] if sel["selections_earthvqa"][k]["b_star"] != "pix_std"]
    if bstar:
        fails.append(f"b* != pix_std for {len(bstar)} pairs: {bstar[:3]}")
    v = lambda fam: [b["N1"].get(fam, {}).get("verdict") for b in pairs.values()]
    rep["F3_verdicts"] = {x: v("F3").count(x) for x in set(v("F3"))}
    rep["F1_verdicts"] = {x: v("F1").count(x) for x in set(v("F1"))}
    rep["F4_verdicts"] = {x: v("F4").count(x) for x in set(v("F4"))}
    if v("F3").count("superior") < 0.8 * len(pairs):
        fails.append(f"F3 superior in only {v('F3').count('superior')}/{len(pairs)} pairs")
    if v("F1").count("no_increment") < 0.8 * len(pairs):
        fails.append(f"F1 no_increment in only {v('F1').count('no_increment')}/{len(pairs)} pairs")
    flagged = [k for k, b in pairs.items() if b.get("flag_unreliable")]
    if flagged:
        fails.append(f"{len(flagged)} pairs flagged unreliable")
    enc = [b for k, b in pairs.items() if k.startswith("enc:")]
    n2 = sum(bool(b.get("N2", {}).get("supported")) for b in enc)
    rep["N2_supported"] = f"{n2}/{len(enc)}"
    if n2 < 0.8 * len(enc):
        fails.append(f"N2 supported in only {n2}/{len(enc)} A-enc pairs")
    rep["families"] = {f: e["families"][f]["verdict"] for f in e["families"]}
    if e["families"]["F1"]["verdict"] != "no_detectable_increment" or e["families"]["F3"]["verdict"] != "superior_found":
        fails.append(f"family verdicts {rep['families']}")
    rep["global"] = e["global"]
    if e["global"] != "R1_negative_claim_not_established":
        fails.append(f"global verdict {e['global']}")
    lr = [k for k, b in e["secondary_rsvqa_lr"].items() if "N1" in b]
    rep["rsvqa_lr_pairs_with_N1"] = len(lr)
    if not lr:
        fails.append("no RSVQA-LR replication results")
    f2 = {k: b for k, b in e.get("secondary_F2", {}).items() if "g" in b}
    rep["F2_secondary_pairs"] = {k: b.get("verdict_before_holm") for k, b in f2.items()}
    if len(f2) != 5:     # EVA -> llava; CLIP -> instructblip, blip2opt, blip2t5, minigptv2
        fails.append(f"F2 secondary results for {len(f2)} pairs, expected 5")
    n_tab = len(list(P.TABLES.glob("*.tex")))
    if n_tab != 4:
        fails.append(f"{n_tab} tables written")
    rep["n_images_F1_example"] = next(iter(pairs.values())).get("n_images_F1")
    rep["fails"] = fails
    (P.BASE / "synth_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    print("FAIL" if fails else "PASS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
