"""Assemble image-level outcomes, candidate predictors and baselines from the S9 row files.

Outcome (preregistration outcomes.primary): for target t, image x, condition c,
  C_x = evaluation yes/no questions answered correctly on the clean image by t;
  image excluded for t if |C_x| < MIN_CORRECT;
  y = #{q in C_x : pred_c(q) in {Yes, No} and pred_c(q) != gt(q)} / |C_x|.
Secondary: any-change (incl. INVALID) and INVALID rates over C_x.
Predictors per (attack, source, target, eps): F1 (source tower Gram), F3 (target margin over C_x),
F4 (rand_flip = y under rand:eps); baselines = source-tower features + clean_acc.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import pipeline as P

MIN_CORRECT = 5
F1_VARIANTS = ("sigma_max_raw", "sigma_max_zca_lw", "frobenius")
F3_VARIANTS = ("m_med", "m_min", "frac_lt1")
F2_VARIANTS = ("rho_k", "rho_1", "c1", "c1_rel")          # secondary, EVA <-> CLIP A-enc only (scripts/run_rho.py)
F2_TOWERS = ("eva_vit_g_blip2opt", "clip_vit_l_llava")
SRC_BASELINES = ("pix_std", "laplacian_energy", "src_feat_norm", "grad_l1_featnorm", "src_random_drift")
BASELINES = SRC_BASELINES + ("clean_acc",)


def _rows(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


class Store:
    """Indexes all S9 rows once."""

    def __init__(self, res: Path = P.RES):
        self.eval = defaultdict(dict)          # (target, dataset, image) -> {(condition, kind): row}
        for f in sorted((res / "eval").glob("*.jsonl")):
            for r in _rows(f):
                self.eval[(r["target"], r["dataset"], r["image"])][(r["condition"], r["kind"])] = r
        self.margin = {}
        for f in sorted((res / "margin").glob("*.jsonl")):
            for r in _rows(f):
                self.margin[(r["target"], r["dataset"], r["image"])] = r
        self.gram = {}
        for f in sorted((res / "gram").glob("*.jsonl")):
            for r in _rows(f):
                self.gram[(r["tower"], r["dataset"], r["image"])] = r
        self.feat = {}
        for r in _rows(res / "features.jsonl"):
            self.feat[(r["dataset"], r["image"], r["tower"], r["condition"])] = r
        self.rho = {(r["dataset"], r["image"]): r for r in _rows(res / "rho.jsonl")}

    # -------------------------------------------------------------- outcomes
    def clean_correct(self, target, dataset, image, kind="yesno"):
        r = self.eval.get((target, dataset, image), {}).get(("clean", kind))
        if r is None:
            return None
        C = [i for i, (p, g) in enumerate(zip(r["pred"], r["gt"])) if p == g]
        return {"C": C, "n_eval": len(r["gt"]), "valid": sum(p != "INVALID" for p in r["pred"]), "row": r}

    def outcome(self, target, dataset, image, condition, kind="yesno"):
        cc = self.clean_correct(target, dataset, image, kind)
        r = self.eval.get((target, dataset, image), {}).get((condition, kind))
        if cc is None or r is None:
            return None
        if r["qids"] != cc["row"]["qids"]:
            raise ValueError(f"question mismatch {target} {image} {condition}")
        C = cc["C"]
        if len(C) < MIN_CORRECT:
            return {"excluded": True, "n_correct": len(C)}
        flips = [i for i in C if r["pred"][i] in ("Yes", "No") and r["pred"][i] != r["gt"][i]] if kind == "yesno" \
            else [i for i in C if r["pred"][i] != r["gt"][i] and r["pred"][i] != "INVALID"]
        inval = [i for i in C if r["pred"][i] == "INVALID"]
        change = [i for i in C if r["pred"][i] != cc["row"]["pred"][i]]
        return {"excluded": False, "n_correct": len(C), "y": len(flips) / len(C), "flip_q": flips,
                "invalid_rate": len(inval) / len(C), "any_change": len(change) / len(C),
                "clean_acc": len(C) / cc["n_eval"], "C": C}

    # -------------------------------------------------------------- predictors
    def f3(self, target, dataset, image, C):
        m = self.margin.get((target, dataset, image))
        if m is None:
            return None
        mg = np.array([m["margin_correct"][i] for i in C])
        return {"m_med": float(np.median(mg)), "m_min": float(mg.min()), "frac_lt1": float(np.mean(mg < 1.0))}

    def f1(self, tower, dataset, image):
        g = self.gram.get((tower, dataset, image))
        return None if g is None else {k: g[k] for k in F1_VARIANTS}

    def f2(self, src_tower, tgt_tower, dataset, image):
        """F2 variants for source tower -> target tower on the clean image, None if missing or self-check failed."""
        r = self.rho.get((dataset, image))
        if r is None or not r.get("selfcheck_ok", False):
            return None
        return r.get(f"{src_tower}->{tgt_tower}")

    def baselines(self, tower, dataset, image, eps):
        b = self.feat.get((dataset, image, tower, "baseline"))
        d = self.feat.get((dataset, image, tower, P.cond_name("rand", eps)))
        if b is None or d is None:
            return None
        return {"pix_std": b["pix_std"], "laplacian_energy": b["laplacian_energy"],
                "src_feat_norm": b["src_feat_norm"], "grad_l1_featnorm": b["grad_l1_featnorm"],
                "src_random_drift": d["tok_cos_drift"]}

    def target_drift(self, target, dataset, image, condition):
        r = self.feat.get((dataset, image, P.TOWER_OF_FAMILY[P.FAMILY_OF_LVLM[target]], condition))
        return None if r is None else r["tok_cos_drift"]


def pair_table(store: Store, attack, source, target, dataset, images, eps, seed=0, need_f1=True):
    """Per-image records for one pair at one eps. Returns (records, n_excluded, n_missing)."""
    cond = P.cond_name(attack, eps, source, seed)
    src_tower = P.TOWER_OF_FAMILY[P.source_family(source)]
    recs, excl, miss = [], 0, 0
    for im in images:
        o = store.outcome(target, dataset, im, cond)
        orand = store.outcome(target, dataset, im, P.cond_name("rand", eps))
        if o is None or orand is None:
            miss += 1
            continue
        if o["excluded"]:
            excl += 1
            continue
        f3 = store.f3(target, dataset, im, o["C"])
        base = store.baselines(src_tower, dataset, im, eps)
        f1 = store.f1(src_tower, dataset, im) if need_f1 else {}
        if f3 is None or base is None or (need_f1 and f1 is None):
            miss += 1
            continue
        recs.append({"image": im, "y": o["y"], "rand_flip": orand["y"], "clean_acc": o["clean_acc"],
                     "invalid_rate": o["invalid_rate"], "any_change": o["any_change"],
                     "tgt_drift": store.target_drift(target, dataset, im, cond), **f3, **base, **(f1 or {}),
                     "flip_q": o["flip_q"], "C": o["C"]})
    return recs, excl, miss
