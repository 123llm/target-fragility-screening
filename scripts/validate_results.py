"""Validate formal-run outputs before any analysis or writing (S16 hand-off checker).

  python scripts/validate_results.py --phase C      after scripts/pipeline_c.sh c1 + c2
  python scripts/validate_results.py --phase E      after scripts/pipeline_e.sh (includes the C checks)

Checks (all must pass; every failure is listed):
 1. attack_log: no duplicate keys; every row's PNG exists and its L-inf distance to the clean image, measured on the
    PNG in 8-bit levels, is <= eps; finite l2.
 2. eval rows: schema keys present; pred length == gt length (non-caption / non-grounding kinds); question ids
    identical across all conditions of the same (target, dataset, image, kind).
 3. sample sizes: every planned row exists, derived from the same sets / conditions as scripts/pipeline_c.sh and
    scripts/pipeline_e.sh: attack (attack, source, dataset, image, eps, seed, steps), query (target, dataset, image,
    condition, kind), margin (target, dataset, image), features (dataset, image, tower, condition), Gram (tower,
    dataset, image), rho (dataset, image). Missing counts are reported per group.
 4. C phase: results/S4C/eps_star.json and the write-once selections.json exist; E phase: the selections hash is
    logged in DECISIONS.md and results/S10/e_phase.json exists with one entry per P1 pair.
 5. datasets unchanged (scripts/check_data_immutable.py --verify).
Output: a summary on stdout and results/S16_validation_<phase>.json; exit 1 on any failure.
"""
import argparse
import os
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402

EVAL_KEYS = {"target", "dataset", "image", "condition", "kind", "qids", "gt", "raw"}
TOWERS = tuple(P.TOWER_OF_FAMILY.values())
GRID = (1, 2, 4, 8, 12, 16)
SECONDARY = ("integer", "area_interval", "rural_urban")


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def enc(eps, seed=0):
    return [P.cond_name("enc", e, s, seed) for e in eps for s in TOWERS]


def plan(phase, eps_star):
    """Planned keys per group, mirroring the pipelines (sets via P.images, so SMOKE / SYNTH mappings also apply)."""
    im = P.images
    A, Q, M, Fe, G, Rh = set(), set(), set(), set(), set(), set()
    # ---- C phase (pipeline_c.sh c1 + c2)
    for k in im("earthvqa", "C"):
        A |= {("rand", "none", "earthvqa", k, e, 1, 20) for e in GRID}
        A |= {("enc", s, "earthvqa", k, e, 0, 20) for s in TOWERS for e in GRID}
    for k in im("earthvqa", "C_sub150"):
        A |= {("e2e", s, "earthvqa", k, e, 0, 20) for s in P.E2E_SOURCES for e in GRID}
    for k in im("earthvqa", "C_sub150")[:50]:
        A |= {("e2e", s, "earthvqa", k, 4, 0, 100) for s in P.E2E_SOURCES}
    c_enc = ["clean"] + [P.cond_name("rand", e) for e in GRID] + enc(GRID)
    c_e2e = (["clean"] + [P.cond_name("rand", e) for e in GRID]
             + [P.cond_name("e2e", e, s) for e in GRID for s in P.E2E_SOURCES])
    for t in P.TARGETS:
        Q |= {(t, "earthvqa", k, c, "yesno") for k in im("earthvqa", "C") for c in c_enc}
        Q |= {(t, "earthvqa", k, c, "yesno") for k in im("earthvqa", "C_sub150") for c in c_e2e}
        M |= {(t, "earthvqa", k) for k in im("earthvqa", "C")}
    for s in P.E2E_SOURCES:
        for k in im("earthvqa", "C_sub150")[:50]:
            for c in ("clean", P.cond_name("e2e", 4, s), P.cond_name("e2e", 4, s, 0, 100)):
                Q |= {(s, "earthvqa", k, c, kind) for kind in ("yesno", "yesno_design")}
    for k in im("earthvqa", "C"):
        Fe |= {("earthvqa", k, tw, c) for tw in TOWERS for c in ["baseline"] + [P.cond_name("rand", e) for e in GRID]}
    G |= {(tw, "earthvqa", k) for tw in TOWERS for k in im("earthvqa", "C_sub150")}
    Rh |= {("earthvqa", k) for k in im("earthvqa", "C_sub100")}
    if eps_star is not None:
        LV = sorted({eps_star, 4})
        for k in im("rsvqa_lr", "C"):
            A |= {("rand", "none", "rsvqa_lr", k, e, 1, 20) for e in LV}
            A |= {("enc", s, "rsvqa_lr", k, e, 0, 20) for s in TOWERS for e in LV}
            Fe |= {("rsvqa_lr", k, tw, c) for tw in TOWERS for c in ["baseline"] + [P.cond_name("rand", e) for e in LV]}
            G |= {(tw, "rsvqa_lr", k) for tw in TOWERS}
        c_lr = ["clean"] + [P.cond_name("rand", e) for e in LV] + enc(LV)
        for t in P.TARGETS:
            Q |= {(t, "rsvqa_lr", k, c, "yesno") for k in im("rsvqa_lr", "C") for c in c_lr}
            M |= {(t, "rsvqa_lr", k) for k in im("rsvqa_lr", "C")}
    if phase == "C" or eps_star is None:
        return {"attack": A, "query": Q, "margin": M, "features": Fe, "gram": G, "rho": Rh}
    # ---- E phase (pipeline_e.sh; overrun-rule defaults, DECISIONS F7; E2E_SET / GRAM_SET overrides per DECISIONS F12)
    LV = sorted({eps_star, 4})
    e2e_set = os.environ.get("E2E_SET", "E_sub600")
    gram_set = os.environ.get("GRAM_SET", "E" if eps_star == 4 else "E_sub600")
    E, E300 = im("earthvqa", "E"), im("earthvqa", "E_sub300")
    for k in E:
        A |= {("rand", "none", "earthvqa", k, e, 1, 20) for e in LV}
        A |= {("enc", s, "earthvqa", k, e, 0, 20) for s in TOWERS for e in LV}
    for k in E300:
        A |= {("enc", s, "earthvqa", k, eps_star, 1, 20) for s in TOWERS}
    for k in im("earthvqa", e2e_set):
        A |= {("e2e", s, "earthvqa", k, e, 0, 20) for s in P.E2E_SOURCES for e in LV}
    for k in im("rsvqa_lr", "E"):
        A |= {("rand", "none", "rsvqa_lr", k, e, 1, 20) for e in LV}
        A |= {("enc", s, "rsvqa_lr", k, e, 0, 20) for s in TOWERS for e in LV}
    for d in ("lhrs", "rsicd", "dior"):
        for k in im(d, "all"):
            A.add(("rand", "none", d, k, eps_star, 1, 20))
            A |= {("enc", s, d, k, eps_star, 0, 20) for s in TOWERS}
    c_main = ["clean"] + [P.cond_name("rand", e) for e in LV] + enc(LV)
    c_sup = ["clean", P.cond_name("rand", eps_star)] + enc([eps_star])
    for t in P.TARGETS:
        Q |= {(t, "earthvqa", k, c, "yesno") for k in E for c in c_main}
        Q |= {(t, "earthvqa", k, c, "yesno") for k in E300 for c in enc([eps_star], 1)}
        Q |= {(t, "earthvqa", k, P.cond_name("e2e", e, s), "yesno") for k in im("earthvqa", e2e_set) for e in LV
              for s in P.E2E_SOURCES}
        Q |= {(t, "earthvqa", k, c, kind) for k in im("earthvqa", "E_sub400") for c in ["clean"] + enc([eps_star])
              for kind in SECONDARY}
        Q |= {(t, "rsvqa_lr", k, c, "yesno") for k in im("rsvqa_lr", "E") for c in c_main}
        Q |= {(t, "lhrs", k, c, "mcq") for k in im("lhrs", "all") for c in c_sup}
        M |= {(t, "earthvqa", k) for k in E} | {(t, "rsvqa_lr", k) for k in im("rsvqa_lr", "E")}
    for t in ("llava", "qwen2vl"):
        Q |= {(t, "rsicd", k, c, "caption") for k in im("rsicd", "all") for c in c_sup}
    for t in ("qwen2vl", "minigptv2"):
        Q |= {(t, "dior", k, c, "grounding") for k in im("dior", "all") for c in c_sup}
    for t in P.PRECISION_VARIANTS:
        Q |= {(t, "earthvqa", k, c, "yesno") for k in im("earthvqa", "E_sub200") for c in ["clean"] + enc([eps_star])}
    f_conds = ["baseline"] + [P.cond_name("rand", e) for e in LV] + enc(LV)
    for d in ("earthvqa", "rsvqa_lr"):
        Fe |= {(d, k, tw, c) for k in im(d, "E") for tw in TOWERS for c in f_conds}
    G |= {(tw, "earthvqa", k) for tw in TOWERS for k in im("earthvqa", gram_set)}
    G |= {(tw, "rsvqa_lr", k) for tw in TOWERS for k in im("rsvqa_lr", "E")}
    Rh |= {("earthvqa", k) for k in E300}
    return {"attack": A, "query": Q, "margin": M, "features": Fe, "gram": G, "rho": Rh}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("C", "E"))
    a = ap.parse_args()
    fails, info = [], {}
    # ---- 1. attacks
    log = rows(P.RES / "attack_log.jsonl")
    keyf = lambda r: (r["attack"], r["source"], r["dataset"], r["image"], r["eps"], r["seed"], r["steps"])
    dup = [k for k, v in Counter(map(keyf, log)).items() if v > 1]
    fails += [f"duplicate attack row {k}" for k in dup[:10]]
    clean, n_png = {}, 0
    for r in sorted(log, key=lambda r: (r["dataset"], r["image"])):
        png = P.image_path(r["dataset"], r["image"], P.cond_name(r["attack"], r["eps"], r["source"], r["seed"], r["steps"]))
        if not png.exists():
            fails.append(f"missing PNG {png}")
            continue
        k = (r["dataset"], r["image"])
        if k not in clean:
            clean = {k: P.load_clean(*k).astype(np.int16)}      # rows sorted by image: cache one clean image
        with Image.open(png) as im:
            linf = int(np.abs(np.asarray(im.convert("RGB")).astype(np.int16) - clean[k]).max())
        n_png += 1
        if linf > r["eps"] or not math.isfinite(r["l2"]):
            fails.append(f"norm violation {keyf(r)}: PNG L-inf {linf} > eps {r['eps']}")
    # ---- 2. eval rows
    qids, have_q = defaultdict(set), set()
    for f in sorted((P.RES / "eval").glob("*.jsonl")):
        for r in rows(f):
            if not EVAL_KEYS <= set(r):
                fails.append(f"eval schema {f.name}: missing {sorted(EVAL_KEYS - set(r))}")
                continue
            if r["kind"] not in ("caption", "grounding") and len(r.get("pred", [])) != len(r["gt"]):
                fails.append(f"pred/gt length {f.name} {r['image']} {r['condition']} {r['kind']}")
            qids[(r["target"], r["dataset"], r["image"], r["kind"])].add(tuple(r["qids"]))
            have_q.add((r["target"], r["dataset"], r["image"], r["condition"], r["kind"]))
    fails += [f"question-id mismatch across conditions {k}" for k, v in qids.items() if len(v) > 1][:10]
    # ---- 3. sample sizes
    eps_file = P.SELECTIONS.parent / "eps_star.json"
    eps_star = json.loads(eps_file.read_text())["eps_star"] if eps_file.exists() else None
    if eps_star is None:
        fails.append(f"missing {eps_file}")
    have = {"attack": set(map(keyf, log)), "query": have_q,
            "margin": {(r["target"], r["dataset"], r["image"]) for f in (P.RES / "margin").glob("*.jsonl") for r in rows(f)},
            "features": {(r["dataset"], r["image"], r["tower"], r["condition"]) for r in rows(P.RES / "features.jsonl")},
            "gram": {(r["tower"], r["dataset"], r["image"]) for f in (P.RES / "gram").glob("*.jsonl") for r in rows(f)},
            "rho": {(r["dataset"], r["image"]) for r in rows(P.RES / "rho.jsonl")}}
    need = plan(a.phase, eps_star)
    info["counts"] = {}
    for g, keys in need.items():
        miss = keys - have[g]
        info["counts"][g] = {"planned": len(keys), "present": len(keys & have[g]), "missing": len(miss)}
        if miss:
            fails.append(f"{g}: {len(miss)} of {len(keys)} planned rows missing, e.g. {sorted(miss, key=str)[:3]}")
    bad_rho = [r["image"] for r in rows(P.RES / "rho.jsonl") if not r.get("selfcheck_ok", False)]
    if bad_rho:
        info["rho_selfcheck_failed"] = bad_rho      # reported; excluded by the analysis, not a validation failure
    # ---- 4. phase artefacts
    if not P.SELECTIONS.exists():
        fails.append(f"missing {P.SELECTIONS} (C phase not finished)")
    elif a.phase == "E":
        sha = hashlib.sha256(P.SELECTIONS.read_bytes()).hexdigest()
        if not P.FREEZE_LOG.exists() or sha not in P.FREEZE_LOG.read_text():
            fails.append(f"selections sha256 {sha} not logged in {P.FREEZE_LOG.name}")
        if not P.EPHASE_OUT.exists():
            fails.append(f"missing {P.EPHASE_OUT}")
        else:
            e = json.loads(P.EPHASE_OUT.read_text())
            p1 = json.loads(P.SELECTIONS.read_text())["P1"]
            miss_p = [k for k in p1 if k not in e.get("pairs", {})]
            if miss_p or "global" not in e:
                fails.append(f"e_phase.json incomplete: {len(miss_p)} P1 pairs missing, global={'global' in e}")
    # ---- 5. datasets unchanged
    if subprocess.run([sys.executable, str(ROOT / "scripts" / "check_data_immutable.py"), "--verify"]).returncode:
        fails.append("datasets changed")
    info.update(phase=a.phase, eps_star=eps_star, attack_rows=len(log), pngs_checked=n_png, eval_rows=len(have_q),
                n_fails=len(fails), fails=fails[:200])
    out = P.BASE / f"S16_validation_{a.phase}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=1, default=str))
    print(f"{'FAIL' if fails else 'PASS'}: phase {a.phase}, eps*={eps_star}, {len(log)} attack rows ({n_png} PNGs checked), "
          f"{len(have_q)} query rows")
    for g, c in info["counts"].items():
        print(f"  {g:9s} planned {c['planned']:7d}  present {c['present']:7d}  missing {c['missing']:7d}")
    for x in fails[:40]:
        print("  !", x)
    print("written", out)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
