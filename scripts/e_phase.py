"""E-phase (evaluation) analysis -> results/S10/e_phase.json (preregistration: hypotheses N1-N3, D1, secondary;
DECISIONS P8, F1-F3). Refuses to run unless the C-phase selections are frozen and logged (pipeline.require_c_freeze).

  python scripts/e_phase.py [--e2e-set E] [--B 2000]
--e2e-set: 'E' (default) or 'E_sub600' if the pre-registered budget-overrun rule was triggered (logged in DECISIONS).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as P  # noqa: E402
from stats.assemble import Store, pair_table  # noqa: E402
from stats.core import holm, n1_test, rho_with_ci, spearman, spearman_brown, bootstrap  # noqa: E402

OUT = P.EPHASE_OUT
DELTA, N2_BOUND, FLAG_HI, SPLITS_POINT, SPLITS_BOOT = 0.10, 0.20, 0.30, 200, 20
FAMILIES = ("F1", "F3", "F4")


def split_half(recs, n_splits, seed):
    """Mean Spearman-Brown corrected rho between half-question flip rates (random halvings of C_x)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_splits):
        a, b = [], []
        for r in recs:
            C = np.array(r["C"])
            perm = rng.permutation(len(C))
            h1, h2 = set(C[perm[: len(C) // 2]]), set(C[perm[len(C) // 2:]])
            f = set(r["flip_q"])
            a.append(len(f & h1) / len(h1))
            b.append(len(f & h2) / len(h2))
        vals.append(spearman_brown(spearman(a, b)))
    v = np.array(vals, float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def split_half_ci(recs, B, seed):
    n = len(recs)
    b = bootstrap(lambda i: split_half([recs[j] for j in i], SPLITS_BOOT, seed), n, B, seed)
    return {"r": split_half(recs, SPLITS_POINT, seed), "ci95": b["ci95"]}


def blocks(images):
    order = {im: k for k, im in enumerate(sorted(images, key=lambda s: int(Path(s).stem)))}
    return np.array([order[im] // 25 for im in images])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e-set", default="E")
    ap.add_argument("--f1-set", default="E", help="'E' or 'E_sub600' (overrun rule step 2, DECISIONS F7)")
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    sha = P.require_c_freeze()
    sel = json.loads(P.SELECTIONS.read_text())
    eps = sel["eps_star"]
    store = Store()
    E, E300 = P.images("earthvqa", "E"), P.images("earthvqa", "E_sub300")
    F1SET = set(P.images("earthvqa", a.f1_set))
    rep = {"selections_sha256": sha, "eps_star": eps, "delta": DELTA, "B": a.B, "e2e_set": a.e2e_set, "f1_set": a.f1_set,
           "pairs": {}}
    pvals = {}
    for key in sel["P1"]:
        attack, rest = key.split(":", 1)
        s, t = rest.split("->")
        d = sel["selections_earthvqa"][key]
        imgs = E if attack == "enc" else P.images("earthvqa", a.e2e_set)
        # F3 / F4 / N2 / N3 on every image of the pair's set; F1 only where the Gram was computed (f1-set)
        recs, excl, miss = pair_table(store, attack, s, t, "earthvqa", imgs, eps, need_f1=False)
        f1recs, _, f1miss = pair_table(store, attack, s, t, "earthvqa", [im for im in imgs if im in F1SET], eps)
        y = np.array([r["y"] for r in recs])
        blk = {"n_images": len(recs), "n_images_F1": len(f1recs), "n_missing_F1": f1miss, "n_excluded": excl,
               "n_missing": miss, "mean_flip": float(y.mean()) if len(y) else None,
               "b_star": d["b_star"], "variants": {"F1": d["F1"], "F3": d["F3"], "F4": "rand_flip"}, "N1": {}}
        if len(recs) < 8 or not d["b_star"]:
            blk["skipped"] = "fewer than 8 E images" if len(recs) < 8 else "no b* selectable on C (C-phase selections)"
            rep["pairs"][key] = blk
            continue
        for fam in FAMILIES:
            v = blk["variants"][fam]
            rr = f1recs if fam == "F1" else recs
            if not v or len(rr) < 8:        # variant not selectable on C / too few images -> family untested
                blk.setdefault("untested_families", []).append(fam)
                continue
            yy, xb = np.array([r["y"] for r in rr]), [r[d["b_star"]] for r in rr]
            bl = blocks([r["image"] for r in rr])
            res = n1_test([r[v] for r in rr], xb, yy, DELTA, a.B)
            res["block_bootstrap_ci95"] = n1_test([r[v] for r in rr], xb, yy, DELTA, a.B, clusters=bl)["ci95"]
            res["n"] = len(rr)
            blk["N1"][fam] = res
            pvals[(key, fam)] = res["p_one_sided"]
        if attack == "enc":
            blk["N2"] = rho_with_ci([r["tgt_drift"] for r in recs], y, a.B)
            blk["N2"]["supported"] = -N2_BOUND < blk["N2"]["ci95"][0] and blk["N2"]["ci95"][1] < N2_BOUND
            r0, _, _ = pair_table(store, attack, s, t, "earthvqa", E300, eps, seed=0, need_f1=False)
            r1, _, _ = pair_table(store, attack, s, t, "earthvqa", E300, eps, seed=1, need_f1=False)
            m1 = {r["image"]: r["y"] for r in r1}
            both = [(r["y"], m1[r["image"]]) for r in r0 if r["image"] in m1]
            blk["N3_seed"] = rho_with_ci([b[0] for b in both], [b[1] for b in both], a.B) if len(both) >= 8 else None
        blk["N3_split_half"] = split_half_ci(recs, min(a.B, 500), 0)
        ref = blk["N3_seed"] if attack == "enc" else blk["N3_split_half"]
        blk["flag_unreliable"] = bool(ref and ref["ci95"][1] < FLAG_HI)
        ur = {}
        from data.earthvqa import urban_rural
        for stratum in ("urban", "rural"):
            ur[stratum] = {"g": {}}
            for fam in FAMILIES:
                v = blk["variants"][fam]
                sr = [r for r in (f1recs if fam == "F1" else recs) if urban_rural(r["image"]) == stratum]
                if not v or len(sr) < 8:
                    continue
                ys = np.array([r["y"] for r in sr])
                ur[stratum]["g"][fam] = n1_test([r[v] for r in sr], [r[d["b_star"]] for r in sr], ys, DELTA, a.B)["g"]
                if fam != "F1":
                    ur[stratum].update(n=len(sr), mean_flip=float(ys.mean()))
        blk["exploratory_urban_rural"] = ur
        rep["pairs"][key] = blk
    adj = holm(pvals)
    fam_rep = {}
    for fam in FAMILIES:
        unflagged = [k for k, b in rep["pairs"].items() if "N1" in b and fam in b["N1"] and not b["flag_unreliable"]]
        sup, noinc = [], []
        for k in rep["pairs"]:
            b = rep["pairs"][k]
            if "N1" not in b or fam not in b["N1"]:
                continue
            r = b["N1"][fam]
            r["holm_p"] = adj[(k, fam)]
            r["verdict"] = ("superior" if r["ci95"][0] > 0 and r["holm_p"] < 0.05 else
                            "no_increment" if r["ci95"][1] < DELTA else "inconclusive")
            if r["verdict"] == "superior":
                sup.append(k)
            if r["verdict"] == "no_increment" and k in unflagged:
                noinc.append(k)
        share = len(noinc) / len(unflagged) if unflagged else float("nan")
        fam_rep[fam] = {"n_unflagged": len(unflagged), "n_no_increment": len(noinc), "share": share,
                        "superior_pairs": sup, "verdict": ("superior_found" if sup else
                                                          "no_detectable_increment" if share >= 0.5 else "inconclusive")}
    n_flag = sum(b.get("flag_unreliable", False) for b in rep["pairs"].values())
    n_tot = sum("N1" in b for b in rep["pairs"].values())
    if n_tot and n_flag / n_tot > 0.5:
        glob = "image_level_outcome_not_reproducible"
    else:
        glob = "R1_negative_claim_holds" if all(fam_rep[f]["verdict"] == "no_detectable_increment" for f in FAMILIES) \
            else "R1_negative_claim_not_established"
    enc_pairs = [b for k, b in rep["pairs"].items() if k.startswith("enc:") and "N2" in b]
    rep["families"], rep["global"] = fam_rep, glob
    rep["N2_summary"] = {"n": len(enc_pairs), "share_supported": float(np.mean([b["N2"]["supported"] for b in enc_pairs])) if enc_pairs else None}
    rep["N3_flagged"] = {"n_flagged": n_flag, "n_pairs": n_tot}
    # D1: full matrix (incl. same-tower) at eps* and 4/255
    d1 = {}
    for e in sorted({eps, 4}):
        for attack, sources in (("enc", tuple(P.TOWER_OF_FAMILY.values())), ("e2e", P.E2E_SOURCES)):
            for s in sources:
                for t in P.TARGETS:
                    imgs = E if attack == "enc" else P.images("earthvqa", a.e2e_set)
                    recs, _, _ = pair_table(store, attack, s, t, "earthvqa", imgs, e, need_f1=False)
                    if len(recs) < 8:
                        continue
                    y = np.array([r["y"] for r in recs])
                    b = bootstrap(lambda i: float(y[i].mean()), len(y), a.B, 0)
                    d1[f"{attack}:{s}->{t}@{e}"] = {"mean_flip": float(y.mean()), "ci95": b["ci95"], "n": len(y),
                                                    "same_tower": P.source_family(s) == P.FAMILY_OF_LVLM[t]}
    rep["D1"] = d1
    # secondary: RSVQA-LR replication (A-enc, eps*, geographic-component bootstrap)
    from data.rsvqa_lr import geo_components
    comp = geo_components()
    lr = {}
    for key, d in sel["selections_rsvqa_lr"].items():
        s, t = key.split(":", 1)[1].split("->")
        recs, excl, miss = pair_table(store, "enc", s, t, "rsvqa_lr", P.images("rsvqa_lr", "E"), eps)
        if len(recs) < 8 or not d.get("b_star"):
            lr[key] = {"n_images": len(recs)}
            continue
        y = np.array([r["y"] for r in recs])
        cl = np.array([comp[int(r["image"])] for r in recs])
        lr[key] = {"n_images": len(recs), "n_excluded": excl, "mean_flip": float(y.mean()),
                   "N1": {fam: n1_test([r[v] for r in recs], [r[d["b_star"]] for r in recs], y, DELTA, a.B, clusters=cl)
                          for fam, v in (("F1", d["F1"]), ("F3", d["F3"]), ("F4", "rand_flip")) if v}}
    rep["secondary_rsvqa_lr"] = lr
    # secondary: F2 direction coupling (oracle reference: needs the target Jacobian), EVA <-> CLIP A-enc pairs, E_sub300;
    # same g statistic and CI as N1, reported without Holm and outside the family / global verdicts
    f2 = {}
    for key in sel["P1"]:
        d = sel["selections_earthvqa"][key]
        if not d.get("F2") or not d.get("b_star"):
            continue
        s, t = key.split(":", 1)[1].split("->")
        stw, ttw = P.TOWER_OF_FAMILY[P.source_family(s)], P.TOWER_OF_FAMILY[P.FAMILY_OF_LVLM[t]]
        recs, _, _ = pair_table(store, "enc", s, t, "earthvqa", E300, eps, need_f1=False)
        rr = [(r, store.f2(stw, ttw, "earthvqa", r["image"])) for r in recs]
        rr = [(r, v) for r, v in rr if v is not None]
        if len(rr) < 8:
            f2[key] = {"n_images": len(rr)}
            continue
        res = n1_test([v[d["F2"]] for _, v in rr], [r[d["b_star"]] for r, _ in rr], [r["y"] for r, _ in rr], DELTA, a.B)
        f2[key] = {"variant": d["F2"], "n_images": len(rr), **res}
    rep["secondary_F2"] = f2
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1, default=float))
    print("global:", glob)
    for fam, v in fam_rep.items():
        print(fam, v)
    print("N2:", rep["N2_summary"], "N3 flagged:", rep["N3_flagged"])


if __name__ == "__main__":
    main()
