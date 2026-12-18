"""S12: formal-run GPU-hour estimate from the measured smoke rates (preregistration budget_gpu_hours, DECISIONS P10).

Rates (SMOKE=1 outputs only):
  attacks   seconds per (image, eps) from results/S12_smoke/S9/attack_log.jsonl, by (attack, source, dataset, steps)
  queries   seconds per (image, condition) from the '[k/n] <target> <dataset>/<image> <t>s' lines of
            logs/S12_smoke/*/eval_*.log (lines with t < 0.05 s are skipped work and ignored), by (target, dataset, kinds)
  gram      seconds per image from results/S12_smoke/S9/gram/*.jsonl, by (tower, dataset)
  margin    seconds per image from the '[k/n] margin <target> <dataset>/<image> <t>s' lines, by (target, dataset)
  features  seconds per written row from '[k/n] features <tower> <dataset>/<image> <r> rows <t>s', by tower
Counts mirror scripts/pipeline_c.sh and scripts/pipeline_e.sh with the formal set sizes. eps* is unknown before
the C phase: LV = {eps*, 4} is counted as 2 values (worst case; 1 if eps* = 4).
Output: results/S12_smoke/budget.json and a table on stdout. Rates of combinations not exercised by the smoke
run are reported as missing (never invented).
"""
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402

SM = ROOT / "results" / "S12_smoke"
LOGS = ROOT / "logs" / "S12_smoke"
TOWERS = tuple(P.TOWER_OF_FAMILY.values())
TARGETS = P.TARGETS
GRID = 6
N = {"C": 300, "C150": 150, "E": 1069, "E300": 300, "E400": 400, "E200": 200, "E600": 600, "audit": 50,
     "lrC": 118, "lrE": 654}


def mean(x):
    return float(np.mean(x)) if x else None


def attack_rates():
    r = defaultdict(list)
    for l in (SM / "S9" / "attack_log.jsonl").read_text().splitlines():
        a = json.loads(l)
        r[(a["attack"], a["source"], a["dataset"], a["steps"])].append(a["seconds"])
    peaks = defaultdict(float)
    for l in (SM / "S9" / "attack_log.jsonl").read_text().splitlines():
        a = json.loads(l)
        peaks[a["source"]] = max(peaks[a["source"]], a["gpu_peak_gib"])
    return {k: mean(v) for k, v in r.items()}, dict(peaks)


CMD = re.compile(r"^=== (\S+ \S+) \S+python scripts/(\S+)\.py (.*)$")
IMG = re.compile(r"^\[\d+/\d+\] (\S+) (\S+)/\S+ ([\d.]+)s$")
MRG = re.compile(r"^\[\d+/\d+\] margin (\S+) (\S+)/\S+ ([\d.]+)s$")
FEA = re.compile(r"^\[\d+/\d+\] features (\S+) (\S+)/\S+ (\d+) rows ([\d.]+)s$")


def arg(s, name):
    m = re.search(rf"--{name} (\S+)", s)
    return m.group(1) if m else None


def log_rates():
    ev = defaultdict(list)        # (target, dataset, kinds) -> sec per image per condition
    mg = defaultdict(list)        # (target, dataset) -> sec per image
    fe = defaultdict(list)        # tower -> sec per row
    for f in sorted(list(LOGS.glob("*.log")) + list(LOGS.glob("*/*.log"))):
        lines = f.read_text().splitlines()
        stamps = [(i, CMD.match(l)) for i, l in enumerate(lines) if CMD.match(l)]
        for j, (i, m) in enumerate(stamps):
            script, args = m.group(2), m.group(3)
            t0 = datetime.fromisoformat(m.group(1))
            body = lines[i + 1: stamps[j + 1][0] if j + 1 < len(stamps) else len(lines)]
            if script == "run_eval":
                nc = len(arg(args, "conditions").split(","))
                kinds = arg(args, "kinds") or "default"
                for b in body:
                    mm = IMG.match(b)
                    if mm and float(mm.group(3)) >= 0.05:
                        ev[(mm.group(1), mm.group(2), kinds)].append(float(mm.group(3)) / nc)
            for b in body:
                if (mm := MRG.match(b)):
                    mg[(mm.group(1), mm.group(2))].append(float(mm.group(3)))
                elif (mm := FEA.match(b)) and int(mm.group(3)) > 0:
                    fe[mm.group(1)].append(float(mm.group(4)) / int(mm.group(3)))
    return {k: mean(v) for k, v in ev.items()}, {k: mean(v) for k, v in mg.items()}, {k: mean(v) for k, v in fe.items()}


def gram_rates():
    r = defaultdict(list)
    for f in (SM / "S9" / "gram").glob("*.jsonl"):
        for l in f.read_text().splitlines():
            g = json.loads(l)
            r[(g["tower"], g["dataset"])].append(g["seconds"])
    return {k: mean(v) for k, v in r.items()}


def estimate(LV, e2e_n, f1_n):
    """GPU hours with |LV| eps levels on E, A-e2e on e2e_n E images and F1 on f1_n E images."""
    at, peaks = attack_rates()
    ev, mg, fe = log_rates()
    gr = gram_rates()
    n_lhrs = len(P._images("lhrs", "all"))
    n_rsicd, n_dior = len(P._images("rsicd", "all")), len(P._images("dior", "all"))
    items, missing = [], []

    def add(group, what, n_units, rate):
        if rate is None:
            missing.append(what)
            return
        items.append({"group": group, "what": what, "units": n_units, "sec_per_unit": rate, "hours": n_units * rate / 3600})

    # ---- attacks
    for s in TOWERS:
        add("A_enc", f"enc {s} earthvqa C grid", N["C"] * GRID, at.get(("enc", s, "earthvqa", 20)))
        add("A_enc", f"enc {s} earthvqa E", N["E"] * LV + N["E300"], at.get(("enc", s, "earthvqa", 20)))
        add("rsvqa_lr", f"enc {s} rsvqa_lr C+E", (N["lrC"] + N["lrE"]) * LV, at.get(("enc", s, "rsvqa_lr", 20)))
        for d, n in (("lhrs", n_lhrs), ("rsicd", n_rsicd), ("dior", n_dior)):
            add("lhrs_rsicd_dior", f"enc {s} {d}", n, at.get(("enc", s, d, 20)))
    for s in P.E2E_SOURCES:
        add("A_e2e", f"e2e {s} C_sub150 grid", N["C150"] * GRID, at.get(("e2e", s, "earthvqa", 20)))
        add("A_e2e", f"e2e {s} audit PGD-100", N["audit"], at.get(("e2e", s, "earthvqa", 100)))
        add("A_e2e", f"e2e {s} E", e2e_n * LV, at.get(("e2e", s, "earthvqa", 20)))
    # ---- queries (conditions per image as in the pipelines)
    for t in TARGETS:
        r = lambda d, k="default": ev.get((t, d, k))
        add("target_eval", f"{t} earthvqa C enc grid", N["C"] * (1 + GRID * 4), r("earthvqa"))
        add("target_eval", f"{t} earthvqa C_sub150 e2e grid", N["C150"] * (1 + GRID * 4), r("earthvqa"))
        add("target_eval", f"{t} earthvqa E main", N["E"] * (1 + LV * 4), r("earthvqa"))
        add("target_eval", f"{t} earthvqa E_sub300 seed1", N["E300"] * 3, r("earthvqa"))
        add("target_eval", f"{t} earthvqa E e2e", e2e_n * LV * 3, r("earthvqa"))
        add("target_eval", f"{t} earthvqa E_sub400 secondary kinds", N["E400"] * 4, r("earthvqa", "integer,area_interval,rural_urban"))
        add("rsvqa_lr", f"{t} rsvqa_lr C+E", (N["lrC"] + N["lrE"]) * (1 + LV * 4), r("rsvqa_lr"))
        add("lhrs_rsicd_dior", f"{t} lhrs", n_lhrs * 5, r("lhrs"))
    for t in P.E2E_SOURCES:
        add("A_e2e", f"{t} audit read-out", N["audit"] * 3, ev.get((t, "earthvqa", "yesno,yesno_design")))
    for t in ("llava", "qwen2vl"):
        add("lhrs_rsicd_dior", f"{t} rsicd", n_rsicd * 5, ev.get((t, "rsicd", "default")))
    for t in ("qwen2vl", "minigptv2"):
        add("lhrs_rsicd_dior", f"{t} dior", n_dior * 5, ev.get((t, "dior", "default")))
    for t in ("llava_fp16", "blip2opt_nf4"):
        add("precision_control", f"{t} E_sub200", N["E200"] * 4, ev.get((t, "earthvqa", "default")))
    # ---- predictors
    # margins: measured for llava / blip2opt / qwen2vl on earthvqa; other targets and rsvqa_lr use the slowest
    # measured target (stated in the output, not hidden)
    mslow = max(v for v in mg.values()) if mg else None
    for t in TARGETS:
        add("F3_margin", f"margin {t} earthvqa C+E", N["C"] + N["E"], mg.get((t, "earthvqa"), mslow))
        add("F3_margin", f"margin {t} rsvqa_lr C+E", N["lrC"] + N["lrE"], mslow)
    for s in TOWERS:   # rows per image: baseline + conditions (C: 6 rand; E: 2 rand + 6 enc)
        add("features", f"features {s} earthvqa C+E", N["C"] * 7 + N["E"] * (1 + LV * 4), fe.get(s))
        add("features", f"features {s} rsvqa_lr C+E", (N["lrC"] + N["lrE"]) * (1 + LV * 4), fe.get(s))
    for s in TOWERS:
        add("F1_gram", f"gram {s} earthvqa C_sub150+E", N["C150"] + f1_n, gr.get((s, "earthvqa")))
        add("F1_gram", f"gram {s} rsvqa_lr C+E", N["lrC"] + N["lrE"], gr.get((s, "rsvqa_lr")))
    groups = defaultdict(float)
    for it in items:
        groups[it["group"]] += it["hours"]
    total = sum(groups.values())
    prereg = {"A_enc": 7.8, "A_e2e": 50.6, "target_eval": 57.3, "F3_margin": 2.6, "F1_gram": 46.7, "precision_control": 0.6,
              "rsvqa_lr": 15, "lhrs_rsicd_dior": 5}
    return {"LV": LV, "e2e_n": e2e_n, "f1_n": f1_n, "n_lhrs_images": n_lhrs, "groups_hours": dict(groups),
            "total_hours": total, "cap": 250, "prereg_groups": prereg, "prereg_total": 186, "missing_rates": missing,
            "attack_gpu_peak_gib": peaks, "margin_rates_measured": {f"{k[0]}:{k[1]}": v for k, v in mg.items()},
            "feature_sec_per_row": fe, "items": items}


def main():
    """Scenarios |LV| = 2 (eps* != 4) and 1 (eps* = 4); overrun rule P10 applied in its fixed order."""
    rep = {}
    for LV in (2, 1):
        sc = []
        for step, e2e_n, f1_n in (("none", N["E"], N["E"]), ("rule1_A_e2e_on_E600", N["E600"], N["E"]),
                                  ("rule1+2_F1_on_E600", N["E600"], N["E600"])):
            o = estimate(LV, e2e_n, f1_n)
            sc.append({"step": step, "total_hours": o["total_hours"], "groups_hours": o["groups_hours"],
                       "missing": o["missing_rates"]})
            if o["total_hours"] <= o["cap"]:
                break
        rep[f"LV{LV}"] = {"applied": sc[-1]["step"], "within_cap": sc[-1]["total_hours"] <= 250, "steps": sc}
        print(f"|LV|={LV}: " + "  ->  ".join(f"{x['step']} {x['total_hours']:.1f} h" for x in sc))
    full = estimate(2, N["E"], N["E"])
    rep["detail_LV2_no_rule"] = full
    for g in sorted(full["groups_hours"]):
        print(f"  {g:18s} {full['groups_hours'][g]:7.1f} h   (prereg {full['prereg_groups'].get(g, '-')})")
    print("missing rates:", full["missing_rates"])
    print("attack GPU peaks (GiB):", {k: round(v, 2) for k, v in full["attack_gpu_peak_gib"].items()})
    print("margin s/img:", {k: round(v, 2) for k, v in full["margin_rates_measured"].items()},
          "feature s/row:", {k: round(v, 3) for k, v in full["feature_sec_per_row"].items()})
    (SM / "budget.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
