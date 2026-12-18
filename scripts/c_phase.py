"""C-phase (calibration) analysis -> results/S4C/selections.json (preregistration: eps_star_rule, P1, selection_on_C).

Uses ONLY calibration images (EarthVQA C / C_sub150; RSVQA-LR C) and never reads E rows.
Steps
 1. per target: clean exclusion rate (|C_x| < 5) and yes/no valid-output rate on C;
    target leaves P1 if exclusion > 0.40 or valid < 0.90 (after the one allowed prompt fix, logged in DECISIONS).
 2. eps*: smallest eps in the grid with >= 75% of primary cross-tower pairs at mean flip >= 0.10 and none > 0.90
    (A-enc on C, A-e2e on C_sub150); else 16 (floor).
 3. at eps*: per pair, b* = argmax_b |rho_S(b, y)| over the baseline set, f* = argmax_variant |rho_S| per family
    (F1 on C_sub150 only, F3/F4 on the pair's C images).
 4. RSVQA-LR (A-enc only, eps inherited): same selections on its C.
After writing, log the printed sha256 in DECISIONS.md -> only then may E-phase runs start.
  python scripts/c_phase.py [--dry]     (--dry: print, do not write)
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pipeline as P  # noqa: E402
from stats.assemble import (BASELINES, F1_VARIANTS, F2_TOWERS, F2_VARIANTS, F3_VARIANTS, MIN_CORRECT, Store,  # noqa: E402
                            pair_table)
from stats.core import spearman  # noqa: E402

GRID = (1, 2, 4, 8, 12, 16)
ENC_SOURCES = tuple(P.TOWER_OF_FAMILY.values())


def primary_pairs(targets):
    out = []
    for attack, sources in (("enc", ENC_SOURCES), ("e2e", P.E2E_SOURCES)):
        for s in sources:
            for t in targets:
                if P.source_family(s) != P.FAMILY_OF_LVLM[t]:
                    out.append((attack, s, t))
    return out


def target_health(store, dataset, imgs):
    rep = {}
    for t in P.TARGETS:
        n, excl, valid, tot = 0, 0, 0, 0
        for im in imgs:
            cc = store.clean_correct(t, dataset, im)
            if cc is None:
                continue
            n += 1
            excl += len(cc["C"]) < MIN_CORRECT
            valid += cc["valid"]
            tot += cc["n_eval"]
        rep[t] = {"n_images": n, "exclusion_rate": excl / n if n else None, "valid_rate": valid / tot if tot else None}
    return rep


def select(recs):
    y = np.array([r["y"] for r in recs])
    best = lambda keys: max(keys, key=lambda k: abs(np.nan_to_num(spearman([r[k] for r in recs], y))))
    out = {"b_star": best(BASELINES), "F3": best(F3_VARIANTS), "F4": "rand_flip",
           "rho_on_C": {k: spearman([r[k] for r in recs], y) for k in BASELINES + F3_VARIANTS + ("rand_flip",)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--eps-only", action="store_true", help="stage C1: compute eps* from the EarthVQA grid only")
    a = ap.parse_args()
    store = Store()
    C, C150, C100 = P.images("earthvqa", "C"), P.images("earthvqa", "C_sub150"), P.images("earthvqa", "C_sub100")
    health = target_health(store, "earthvqa", C)
    drop = {t: h for t, h in health.items() if h["n_images"] == 0 or h["exclusion_rate"] > 0.40 or h["valid_rate"] < 0.90}
    targets = [t for t in P.TARGETS if t not in drop]
    pairs = primary_pairs(targets)
    grid = {}
    for e in GRID:
        row = {}
        for attack, s, t in pairs:
            imgs = C if attack == "enc" else C150
            ys = [o["y"] for im in imgs if (o := store.outcome(t, "earthvqa", im, P.cond_name(attack, e, s))) and not o["excluded"]]
            row[f"{attack}:{s}->{t}"] = float(np.mean(ys)) if ys else None
        grid[e] = row
    eps_star, floor = None, False
    for e in GRID:
        vals = [v for v in grid[e].values() if v is not None]
        if vals and len(vals) == len(pairs) and np.mean(np.array(vals) >= 0.10) >= 0.75 and max(vals) <= 0.90:
            eps_star = e
            break
    if eps_star is None:
        eps_star, floor = 16, True
    eps_file = P.SELECTIONS.parent / "eps_star.json"
    if a.eps_only:
        eps_file.parent.mkdir(parents=True, exist_ok=True)
        eps_file.write_text(json.dumps({"eps_star": eps_star, "floor": floor, "flip_grid_on_C": grid,
                                        "targets_dropped_from_P1": drop, "target_health_on_C": health},
                                       indent=1, default=float))
        print("eps*", eps_star, "floor", floor, "dropped", list(drop))
        return
    if eps_file.exists() and json.loads(eps_file.read_text())["eps_star"] != eps_star:
        sys.exit("eps* changed between stage C1 and the final C-phase run")
    sel = {}
    for attack, s, t in pairs:
        imgs = C if attack == "enc" else C150
        recs, excl, miss = pair_table(store, attack, s, t, "earthvqa", imgs, eps_star, need_f1=False)
        f1recs = [r for r in recs if r["image"] in set(C150)]
        tower = P.TOWER_OF_FAMILY[P.source_family(s)]
        y1 = np.array([r["y"] for r in f1recs])
        f1v = {k: spearman([store.f1(tower, "earthvqa", r["image"])[k] for r in f1recs], y1)
               for k in F1_VARIANTS} if f1recs and all(store.f1(tower, "earthvqa", r["image"]) for r in f1recs) else {}
        d = select(recs) if len(recs) >= 8 else {"b_star": None, "F3": None, "F4": "rand_flip"}
        d["F1"] = max(f1v, key=lambda k: abs(np.nan_to_num(f1v[k]))) if f1v else None
        d.update(n_images=len(recs), n_excluded=excl, n_missing=miss, rho_F1_on_C_sub150=f1v)
        # F2 (secondary): EVA <-> CLIP A-enc pairs only; variant selected on C[0:100] (preregistration predictors.F2)
        ttower = P.TOWER_OF_FAMILY[P.FAMILY_OF_LVLM[t]]
        if attack == "enc" and tower in F2_TOWERS and ttower in F2_TOWERS and ttower != tower:
            c100 = set(C100)
            f2r = [(r["y"], store.f2(tower, ttower, "earthvqa", r["image"])) for r in recs if r["image"] in c100]
            f2r = [(y, v) for y, v in f2r if v is not None]
            f2v = ({k: spearman([v[k] for _, v in f2r], [y for y, _ in f2r]) for k in F2_VARIANTS}
                   if len(f2r) >= 8 else {})
            d["F2"] = max(f2v, key=lambda k: abs(np.nan_to_num(f2v[k]))) if f2v else None
            d.update(rho_F2_on_C_sub100=f2v, n_images_F2=len(f2r))
        sel[f"{attack}:{s}->{t}"] = d
    lr_C = P.images("rsvqa_lr", "C")
    lr_sel = {}
    for s in ENC_SOURCES:
        for t in targets:
            if P.source_family(s) == P.FAMILY_OF_LVLM[t]:
                continue
            recs, excl, miss = pair_table(store, "enc", s, t, "rsvqa_lr", lr_C, eps_star, need_f1=True)
            d = select(recs) if len(recs) >= 8 else {"b_star": None, "F3": None, "F4": "rand_flip"}
            y = np.array([r["y"] for r in recs])
            f1v = {k: spearman([r[k] for r in recs], y) for k in F1_VARIANTS} if recs else {}
            d["F1"] = max(f1v, key=lambda k: abs(np.nan_to_num(f1v[k]))) if f1v else None
            d.update(n_images=len(recs), n_excluded=excl, n_missing=miss)
            lr_sel[f"enc:{s}->{t}"] = d
    out = {"spec": "configs/preregistration.yaml (eps_star_rule, hypotheses.P1_primary_pairs, predictors.selection_on_C)",
           "grid": GRID, "eps_star": eps_star, "eps_floor": floor, "flip_grid_on_C": grid,
           "target_health_on_C": health, "targets_dropped_from_P1": drop, "P1": [f"{a}:{s}->{t}" for a, s, t in pairs],
           "selections_earthvqa": sel, "selections_rsvqa_lr": lr_sel}
    txt = json.dumps(out, indent=1, default=float)
    if a.dry:
        print(txt[:6000])
        return
    P.SELECTIONS.parent.mkdir(parents=True, exist_ok=True)
    if P.SELECTIONS.exists():
        # write-once: a resumed run may only reproduce the frozen file byte for byte
        if P.SELECTIONS.read_text() != txt:
            sys.exit(f"{P.SELECTIONS} exists and differs from the recomputation; the C-phase freeze is write-once")
        print("selections unchanged (resumed run); sha256", hashlib.sha256(P.SELECTIONS.read_bytes()).hexdigest())
        return
    P.SELECTIONS.write_text(txt)
    P.SELECTIONS.chmod(0o444)
    print("eps*", eps_star, "floor", floor, "P1 pairs", len(pairs), "dropped", list(drop))
    print("selections sha256", hashlib.sha256(P.SELECTIONS.read_bytes()).hexdigest(), "-> log it in DECISIONS.md")


if __name__ == "__main__":
    main()
