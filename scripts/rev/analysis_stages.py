"""Post hoc analyses of the NEW (R1) model queries: matched controls (A), end-to-end seed retest and cross-prompt
control (B), transfer-enhanced attacks (C), controlled resolution (D) and the held-out InternVL2.5 target (E).
Reads the frozen S9 rows and the R1 rows; writes results/R1/stages.json. Sections whose rows are not complete are
written with "pending": true and the number of rows found.

  python scripts/rev/analysis_stages.py [--B 2000]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from stats.assemble import BASELINES, F1_VARIANTS, F3_VARIANTS, Store, _rows  # noqa: E402
from stats.core import bootstrap, n1_test, partial_spearman, spearman  # noqa: E402

EPS, SEED = 16, 0
OUT = C.RES / "stages.json"
TOWERS = tuple(P.TOWER_OF_FAMILY.values())
FAM = dict(P.FAMILY_OF_LVLM, internvl25="InternViT-300M", qwen2vl_r224="Qwen2-VL-ViT", qwen2vl_r672="Qwen2-VL-ViT")
INPUT_SIDE = {"llava": 336, "instructblip": 224, "blip2opt": 224, "blip2t5": 224, "minigptv2": 448, "qwen2vl": 448,
              "internvl25": 448, "qwen2vl_r224": 224, "qwen2vl_r672": 672}
SURR = {"enc": "surenc", "e2e": "sure2e"}
ALL_T = P.TARGETS + ("internvl25",)


def load_store():
    s = Store()
    for f in sorted((C.RES / "eval").glob("*.jsonl")):
        for r in _rows(f):
            s.eval[(r["target"], r["dataset"], r["image"])][(r["condition"], r["kind"])] = r
    for f in sorted((C.RES / "margin").glob("*.jsonl")):
        for r in _rows(f):
            s.margin[(r["target"], r["dataset"], r["image"])] = r
    return s


def ys(store, t, ds, images, cond, kind="yesno", min_c=5):
    """{image: flip rate over the target's clean-correct questions of `kind`} (images with |C| >= min_c)."""
    out = {}
    for im in images:
        cc = store.clean_correct(t, ds, im, kind)
        r = store.eval.get((t, ds, im), {}).get((cond, kind))
        if cc is None or r is None or len(cc["C"]) < min_c:
            continue
        out[im] = float(np.mean([r["pred"][i] in ("Yes", "No") and r["pred"][i] != r["gt"][i] for i in cc["C"]]))
    return out


def common(*ds):
    keys = set(ds[0])
    for d in ds[1:]:
        keys &= set(d)
    return sorted(keys)


def mean_ci(v, B):
    v = np.asarray(v, float)
    if len(v) == 0:
        return None
    b = bootstrap(lambda i: float(v[i].mean()), len(v), B, SEED)
    return {"mean": float(v.mean()), "ci95": b["ci95"], "n": int(len(v))}


def rho_ci(x, y, B):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 8:
        return None
    b = bootstrap(lambda i: spearman(x[i], y[i]), len(x), B, SEED)
    return {"rho": spearman(x, y), "ci95": b["ci95"], "n": int(len(x))}


def rms_table():
    """Mean RMS (8-bit levels) of attack, matched surrogate and random sign perturbations at each input side."""
    acc = defaultdict(list)
    for r in _rows(C.RES / "controls_log.jsonl"):
        if r["kind"] == "randk":
            for side, v in r["rms_sur"].items():
                acc[(r["dataset"], "rand", "none", side)].append(v)
            continue
        att = "enc" if r["kind"] == "surenc" else "e2e"
        for side, v in r["rms_attack"].items():
            acc[(r["dataset"], att, r["source"], side)].append(v)
        for side, v in r["rms_sur"].items():
            acc[(r["dataset"], att + "_sur", r["source"], side)].append(v)
        acc[(r["dataset"], "spec_err", r["source"], "all")].append(r["spec_rel_err"])
    return {"|".join(k): {"mean": float(np.mean(v)), "n": len(v)} for k, v in sorted(acc.items())}


def stage_A(store, B):
    """Matched surrogates and extra noise seeds (EarthVQA E_sub600 for A-enc, E_sub300 for A-e2e; RSVQA-LR first 300)."""
    out = {}
    sel = json.loads(P.SELECTIONS.read_text())
    E600, E300 = P.images("earthvqa", "E_sub600"), P.images("earthvqa", "E_sub300")
    LR300 = P.images("rsvqa_lr", "E")[:300]
    jobs = []
    for t in ALL_T:
        for tw in TOWERS:
            jobs.append(("earthvqa", "enc", tw, t, E600))
            jobs.append(("rsvqa_lr", "enc", tw, t, LR300))
        for sl in P.E2E_SOURCES:
            jobs.append(("earthvqa", "e2e", sl, t, E300))
    for ds, att, s, t, imgs in jobs:
        cond = P.cond_name(att, EPS, s, 0)
        sur = f"{SURR[att]}:{s}:{EPS}:s0"
        ya, yu = ys(store, t, ds, imgs, cond), ys(store, t, ds, imgs, sur)
        r1 = ys(store, t, ds, imgs, f"rand:{EPS}")
        key = f"{ds}|{att}:{s}->{t}"
        ims = common(ya, yu, r1)
        if len(ims) < 0.9 * len(ya) or len(ims) < 8:
            out[key] = {"pending": True, "n_found": len(ims)}
            continue
        same = P.source_family(s) == FAM[t]
        blk = {"same_family": same, "n": len(ims), "y": mean_ci([ya[i] for i in ims], B),
               "y_sur": mean_ci([yu[i] for i in ims], B), "rand": mean_ci([r1[i] for i in ims], B),
               "excess_sur": mean_ci([ya[i] - yu[i] for i in ims], B),
               "excess_rand": mean_ci([ya[i] - r1[i] for i in ims], B),
               "rho_y_ysur": spearman([ya[i] for i in ims], [yu[i] for i in ims])}
        if ds == "earthvqa":
            rk = [ys(store, t, ds, imgs, f"randk:none:{EPS}:s{k}") for k in (2, 3)]
            ims3 = [i for i in ims if all(i in d for d in rk)]
            if len(ims3) >= 0.9 * len(ims):
                f4_1 = np.array([r1[i] for i in ims3])
                f4_3 = np.array([(r1[i] + rk[0][i] + rk[1][i]) / 3 for i in ims3])
                y3 = np.array([ya[i] for i in ims3])
                ysu = np.array([yu[i] for i in ims3])
                blk["F4"] = {"n": len(ims3), "rand_seed_rho": spearman([r1[i] for i in ims3], [rk[0][i] for i in ims3]),
                             "rand3_mean": float(f4_3.mean()),
                             "rho_F4_1_y": spearman(f4_1, y3), "rho_F4_3_y": rho_ci(f4_3, y3, B),
                             "rho_F4_3_ysur": rho_ci(f4_3, ysu, B), "rho_F4_3_excess": rho_ci(f4_3, y3 - ysu, B),
                             "zero_share_F4_1": float(np.mean(f4_1 == 0)), "zero_share_F4_3": float(np.mean(f4_3 == 0))}
                pk = f"{att}:{s}->{t}"
                if pk in sel["selections_earthvqa"]:
                    v = sel["selections_earthvqa"][pk]["F3"]
                    f3 = []
                    for i in ims3:
                        cc = store.clean_correct(t, ds, i)
                        f3.append(store.f3(t, ds, i, cc["C"])[v])
                    f3 = np.array(f3)
                    blk["F3"] = {"variant": v, "rho_y": spearman(f3, y3), "rho_ysur": spearman(f3, ysu),
                                 "rho_excess": rho_ci(f3, y3 - ysu, B)}
        out[key] = blk
    return out


def stage_B(store, B):
    out = {"retest": {}, "design": {}}
    E300 = P.images("earthvqa", "E_sub300")
    for t in ALL_T:
        for sl in P.E2E_SOURCES:
            y0 = ys(store, t, "earthvqa", E300, P.cond_name("e2e", EPS, sl, 0))
            y1 = ys(store, t, "earthvqa", E300, f"e2er:{sl}:{EPS}:s1")
            ims = common(y0, y1)
            key = f"e2e:{sl}->{t}"
            if len(ims) < 0.9 * len(y0) or len(ims) < 8:
                out["retest"][key] = {"pending": True, "n_found": len(ims)}
                continue
            out["retest"][key] = {"same_family": P.source_family(sl) == FAM[t],
                                  "rho": rho_ci([y0[i] for i in ims], [y1[i] for i in ims], B),
                                  "mean_s0": float(np.mean([y0[i] for i in ims])),
                                  "mean_s1": float(np.mean([y1[i] for i in ims]))}
        # cross-prompt control: flips on the design questions (optimised) vs evaluation questions (held out)
        for c in ("rand:16",) + tuple(P.cond_name("e2e", EPS, sl, 0) for sl in P.E2E_SOURCES):
            yd = ys(store, t, "earthvqa", E300, c, "yesno_design", min_c=1)
            ye = ys(store, t, "earthvqa", E300, c, "yesno", min_c=1)
            ims = common(yd, ye)
            key = f"{c}->{t}"
            if len(ims) < 0.9 * len(E300):
                out["design"][key] = {"pending": True, "n_found": len(ims)}
                continue
            src = c.split(":")[1] if c.startswith("e2e") else None
            out["design"][key] = {"self": src == t, "same_family": bool(src and P.source_family(src) == FAM[t]),
                                  "design": float(np.mean([yd[i] for i in ims])),
                                  "evaluation": float(np.mean([ye[i] for i in ims])), "n": len(ims)}
    return out


def stage_C(store, B):
    out = {}
    E300 = P.images("earthvqa", "E_sub300")
    ens = {"EVA-ViT-g": "clip_vit_l_llava+qwen2vl_vit", "CLIP-L/14-336": "eva_vit_g_blip2opt+qwen2vl_vit",
           "Qwen2-VL-ViT": "eva_vit_g_blip2opt+clip_vit_l_llava"}
    for t in ALL_T:
        r1 = ys(store, t, "earthvqa", E300, f"rand:{EPS}")
        conds = {f"enc:{tw}": P.cond_name("enc", EPS, tw, 0) for tw in TOWERS}
        conds.update({f"encmi:{tw}": f"encmi:{tw}:{EPS}:s0" for tw in TOWERS})
        conds.update({f"ensmi:{v}": f"ensmi:{v}:{EPS}:s0" for v in ens.values()})
        Y = {k: ys(store, t, "earthvqa", E300, c) for k, c in conds.items()}
        tb = {}
        for k, d in Y.items():
            ims = common(d, r1)
            if len(ims) < 0.9 * len(r1) or len(ims) < 8:
                tb[k] = {"pending": True, "n_found": len(ims)}
                continue
            srcs = k.split(":", 1)[1].split("+")
            fams = {P.source_family(x) for x in srcs}
            tb[k] = {"cross": FAM[t] not in fams, "mean": float(np.mean([d[i] for i in ims])),
                     "rand": float(np.mean([r1[i] for i in ims])),
                     "rho_F4": spearman([r1[i] for i in ims], [d[i] for i in ims]), "n": len(ims),
                     "held_out_ensemble": k.startswith("ensmi") and ens.get(FAM[t]) == k.split(":", 1)[1]}
            base = Y[f"enc:{srcs[0]}"] if k.startswith("encmi") else None
            if base is not None:
                jm = common(base, d)
                tb[k]["gain_over_pgd"] = float(np.mean([d[i] - base[i] for i in jm]))
                tb[k]["rho_with_pgd"] = spearman([base[i] for i in jm], [d[i] for i in jm])
        out[t] = tb
    # attack-side statistics
    rows = _rows(C.RES / "attack_log.jsonl")
    agg = defaultdict(list)
    for r in rows:
        agg[(r["kind"], r["source"])].append((r["l2"], r["seconds"], r["loss_trace"][-1] if r["loss_trace"] else np.nan))
    out["_attack_log"] = {f"{k[0]}:{k[1]}": {"n": len(v), "median_l2": float(np.median([x[0] for x in v])),
                                             "median_seconds": float(np.median([x[1] for x in v]))}
                          for k, v in agg.items()}
    return out


def eff_rms(images, cond, side):
    """Mean RMS (8-bit) of perturbation `cond` after the target's antialiased bicubic resize to side x side."""
    vals = []
    for im in images:
        p = C.image_path("earthvqa", im, cond)
        if p is None or not p.exists():
            return None
        x0 = torch.from_numpy(P.load_clean("earthvqa", im)).permute(2, 0, 1)[None].float()
        x1 = torch.from_numpy(C.load_condition("earthvqa", im, cond)).permute(2, 0, 1)[None].float()
        d = F.interpolate(x1 - x0, size=(side, side), mode="bicubic", antialias=True, align_corners=False)
        vals.append(float(d.pow(2).mean().sqrt()))
    return float(np.mean(vals))


def stage_D(store, B):
    out = {}
    E300 = P.images("earthvqa", "E_sub300")
    conds = {"rand": f"rand:{EPS}"}
    conds.update({f"enc:{tw}": P.cond_name("enc", EPS, tw, 0) for tw in TOWERS})
    conds.update({f"surenc:{tw}": f"surenc:{tw}:{EPS}:s0" for tw in TOWERS})
    probe = E300[:40]
    for t in ("qwen2vl_r224", "qwen2vl", "qwen2vl_r672"):
        side = INPUT_SIDE[t]
        tb = {"side": side}
        for k, c in conds.items():
            d = ys(store, t, "earthvqa", E300, c)
            if len(d) < 0.8 * len(E300):
                tb[k] = {"pending": True, "n_found": len(d)}
                continue
            tb[k] = {"mean": mean_ci(list(d.values()), B), "eff_rms": eff_rms(probe, c, side)}
        cc = [store.clean_correct(t, "earthvqa", im) for im in E300]
        cc = [c for c in cc if c is not None]
        tb["clean_acc"] = float(sum(len(c["C"]) for c in cc) / max(sum(c["n_eval"] for c in cc), 1)) if cc else None
        out[t] = tb
    return out


def recs_new_target(store, t, attack, s, ds, images):
    """pair_table equivalent for a target outside the frozen protocol (no target drift)."""
    cond = P.cond_name(attack, EPS, s, 0)
    src_tower = P.TOWER_OF_FAMILY[P.source_family(s)]
    recs = []
    for im in images:
        o, orand = store.outcome(t, ds, im, cond), store.outcome(t, ds, im, f"rand:{EPS}")
        if o is None or orand is None or o["excluded"]:
            continue
        f3 = store.f3(t, ds, im, o["C"])
        base = store.baselines(src_tower, ds, im, EPS)
        f1 = store.f1(src_tower, ds, im)
        if f3 is None or base is None:
            continue
        recs.append({"image": im, "y": o["y"], "rand_flip": orand["y"], "clean_acc": o["clean_acc"], **f3, **base,
                     **(f1 or {k: np.nan for k in F1_VARIANTS})})
    return recs


def stage_E(store, B):
    t = "internvl25"
    E, Cs, C150 = P.images("earthvqa", "E"), P.images("earthvqa", "C"), P.images("earthvqa", "C_sub150")
    found = sum(1 for im in E if (t, "earthvqa", im) in store.eval)
    if found < 0.95 * len(E) or sum(1 for im in Cs if (t, "earthvqa", im) in store.eval) < 0.95 * len(Cs):
        return {"pending": True, "n_found_E": found}
    out = {"health": {}, "pairs": {}, "D1": {}}
    for split, imgs in (("C", Cs), ("E", E)):
        n = c = val = ex = 0
        for im in imgs:
            cc = store.clean_correct(t, "earthvqa", im)
            if cc is None:
                continue
            n += cc["n_eval"]; c += len(cc["C"]); val += cc["valid"]; ex += len(cc["C"]) < 5
        out["health"][split] = {"clean_acc": c / n, "valid_rate": val / n, "exclusion_rate": ex / len(imgs)}
    # selections on C with the frozen C-phase rule (max |rho| among the baselines and among the variants)
    for attack, srcs in (("enc", TOWERS), ("e2e", P.E2E_SOURCES)):
        for s in srcs:
            key = f"{attack}:{s}->{t}"
            rc = recs_new_target(store, t, attack, s, "earthvqa", Cs if attack == "enc" else C150)
            re_ = recs_new_target(store, t, attack, s, "earthvqa", E)
            y = np.array([r["y"] for r in re_])
            out["D1"][key] = mean_ci(y, B)
            if len(rc) < 8:
                out["pairs"][key] = {"untested": len(rc)}
                continue
            yc = np.array([r["y"] for r in rc])
            best = lambda ks, rr, yy: max(ks, key=lambda k: abs(np.nan_to_num(spearman([r[k] for r in rr], yy))))
            b, f3 = best(BASELINES, rc, yc), best(F3_VARIANTS, rc, yc)
            rc1 = [r for r in rc if np.isfinite(r["frobenius"])][:150]
            f1 = best(F1_VARIANTS, rc1, np.array([r["y"] for r in rc1])) if len(rc1) >= 8 else None
            blk = {"b_star": b, "F3": f3, "F1": f1, "n_C": len(rc), "n_E": len(re_), "mean_flip": float(y.mean()),
                   "rand": float(np.mean([r["rand_flip"] for r in re_])), "N1": {}}
            for fam, v in (("F1", f1), ("F3", f3), ("F4", "rand_flip")):
                rr = [r for r in re_ if np.isfinite(r[v])] if v else []
                if len(rr) < 8:
                    continue
                res = n1_test([r[v] for r in rr], [r[b] for r in rr], [r["y"] for r in rr], 0.10, B)
                res["partial"] = partial_spearman([r[v] for r in rr], [r["y"] for r in rr], [r[b] for r in rr])
                blk["N1"][fam] = res
            out["pairs"][key] = blk
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--only", default="A,B,C,D,E,rms")
    a = ap.parse_args()
    store = load_store()
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    out = dict(prev)
    for sec in a.only.split(","):
        fn = {"A": stage_A, "B": stage_B, "C": stage_C, "D": stage_D, "E": stage_E}.get(sec)
        out[sec] = rms_table() if sec == "rms" else fn(store, a.B)
        print("section", sec, "done", flush=True)
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
