"""S12 (SMOKE=1 only): does a resumed run reproduce the uninterrupted one? (ROADMAP S9 acceptance)

1. attack: delete one finished A-enc PNG + its log row, re-run the same command, compare pixels;
2. eval:   delete one finished eval row, re-run the same command, compare the regenerated row;
3. skip:   re-running a finished command adds no rows.
Output: results/S12_smoke/resume_check.json (exit 1 if a row is missing or the eval row differs).
GPU backward passes are not bitwise deterministic, so attack pixels are compared, not assumed identical.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pipeline as P  # noqa: E402

assert P.SMOKE, "run with SMOKE=1 only"
PY = sys.executable


def run(*args):
    r = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True, env=os.environ)
    if r.returncode:
        sys.exit(f"command failed: {args}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def rows(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def main():
    rep, fails = {}, []
    log = P.RES / "attack_log.jsonl"
    allr = rows(log)
    tgt = next(r for r in allr if r["attack"] == "enc" and r["source"] == "clip_vit_l_llava" and r["dataset"] == "earthvqa"
               and r["seed"] == 0 and r["steps"] == P.STEPS)
    cond = P.cond_name("enc", tgt["eps"], tgt["source"], 0)
    png = P.image_path("earthvqa", tgt["image"], cond)
    before = np.asarray(Image.open(png)).copy()
    png.unlink()
    log.write_text("".join(json.dumps(r) + "\n" for r in allr if r is not tgt))
    run("scripts/run_attack.py", "--attack", "enc", "--source", tgt["source"], "--dataset", "earthvqa", "--set", "C",
        "--eps", str(tgt["eps"]), "--limit", str(P.SMOKE_LIMIT))
    after = np.asarray(Image.open(png))
    d = np.abs(before.astype(int) - after.astype(int))
    rep["attack_recompute"] = {"image": tgt["image"], "eps": tgt["eps"], "identical": bool((d == 0).all()),
                               "frac_pixels_differ": float((d > 0).mean()), "max_abs_diff_levels": int(d.max()),
                               "linf_ok": bool(np.abs(after.astype(int) - P.load_clean("earthvqa", tgt["image"]).astype(int)).max() <= tgt["eps"])}
    if not rep["attack_recompute"]["linf_ok"]:
        fails.append("recomputed attack violates the L-inf budget")
    n_log = len(rows(log))
    if n_log != len(allr):
        fails.append(f"attack log rows {n_log} != {len(allr)} after resume")

    ev = P.RES / "eval" / "llava.jsonl"
    er = rows(ev)
    last = next(r for r in reversed(er) if r["dataset"] == "earthvqa" and r["kind"] == "yesno" and r["condition"] != "clean")
    ev.write_text("".join(json.dumps(r) + "\n" for r in er if r is not last))
    run("scripts/run_eval.py", "--target", "llava", "--dataset", "earthvqa", "--set", "C",
        "--conditions", last["condition"], "--limit", str(P.SMOKE_LIMIT))
    er2 = rows(ev)
    new = [r for r in er2 if (r["image"], r["condition"], r["kind"], r["dataset"]) ==
           (last["image"], last["condition"], last["kind"], last["dataset"])]
    rep["eval_recompute"] = {"condition": last["condition"], "rows_after": len(er2), "rows_before": len(er),
                             "identical": bool(len(new) == 1 and new[0] == last)}
    if not rep["eval_recompute"]["identical"]:
        fails.append("regenerated eval row differs (or missing/duplicated)")

    run("scripts/run_eval.py", "--target", "llava", "--dataset", "earthvqa", "--set", "C",
        "--conditions", last["condition"], "--limit", str(P.SMOKE_LIMIT))
    rep["skip_finished"] = {"rows": len(rows(ev)), "expected": len(er2)}
    if len(rows(ev)) != len(er2):
        fails.append("re-running a finished command added rows")
    rep["fails"] = fails
    (P.BASE / "resume_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    print("FAIL" if fails else "PASS", fails)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
