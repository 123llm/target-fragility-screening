"""Query one target on post hoc (R1) conditions. Rows go to results/R1/eval/<target>.jsonl, never to results/S9.

  python scripts/rev/run_eval_rev.py --target llava --verify 12 \
      --spec "earthvqa:E_sub600:surenc:eva_vit_g_blip2opt:16:s0,randk:none:16:s2;rsvqa_lr:E@300:surenc:clip_vit_l_llava:16:s0"

--spec  ';'-separated jobs "dataset:set[@limit]:cond1,cond2,..." (yes/no questions only; same prompts, batching,
        greedy decoding and parser as scripts/run_eval.py, whose helpers are imported unchanged).
--verify N  before the jobs, re-query the first N images of the first job on the frozen conditions `clean` and
        `rand:16` and compare with the frozen rows of results/S9/eval/<target>.jsonl. The agreement is written to
        results/R1/verify/<target>.json; the run stops if fewer than 99% of the parsed answers agree, because the new
        rows would then not be comparable with the frozen ones (software or hardware drift).
Resumable per (dataset, image, condition). A condition whose PNG is missing is skipped and counted.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import P  # noqa: E402
from eval import parsers as ps  # noqa: E402
from run_eval import BATCH, BATCH_OF, items  # noqa: E402


def answer(m, target, img, its):
    raw = []
    bs = BATCH_OF.get(target, BATCH)
    for s in range(0, len(its), bs):
        raw += m.generate(img, [x[1] for x in its[s:s + bs]], "yesno")
    return raw, [ps.parse("yesno", r) for r in raw]


def frozen_rows(target):
    rows = {}
    with (P.RES / "eval" / f"{target}.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] == "yesno":
                rows[(r["dataset"], r["image"], r["condition"])] = r
    return rows


def verify(m, target, dataset, keys, n):
    fr = frozen_rows(target)
    tot = same_raw = same_pred = 0
    for key in keys[:n]:
        its = items(dataset, key, "yesno")
        for cond in ("clean", "rand:16"):
            ref = fr.get((dataset, key, cond))
            if ref is None or not its:
                continue
            raw, pred = answer(m, target, Image.fromarray(C.load_condition(dataset, key, cond)), its)
            if [x[0] for x in its] != ref["qids"]:
                raise RuntimeError(f"question ids differ from the frozen row for {dataset}/{key}")
            tot += len(raw)
            same_raw += sum(a == b for a, b in zip(raw, ref["raw"]))
            same_pred += sum(a == b for a, b in zip(pred, ref["pred"]))
    out = {"target": target, "dataset": dataset, "images": n, "answers": tot,
           "raw_agreement": same_raw / max(tot, 1), "pred_agreement": same_pred / max(tot, 1)}
    path = C.RES / "verify" / f"{target}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("VERIFY", json.dumps(out), flush=True)
    if tot == 0 or out["pred_agreement"] < 0.99:
        raise SystemExit("verification against the frozen rows failed; not running the new conditions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--verify", type=int, default=0)
    a = ap.parse_args()
    P.vram_guard()
    jobs = []
    for s in a.spec.split(";"):
        dataset, set_name, conds = s.split(":", 2)
        set_name, _, kind = set_name.partition("#")
        kind = kind or "yesno"
        if kind not in ("yesno", "yesno_design"):
            raise ValueError(kind)
        set_name, _, lim = set_name.partition("@")
        P.guard_set(dataset, set_name)
        conds = conds.split(",")
        for c in conds:
            C.parse(c)
        jobs.append((dataset, P.images(dataset, set_name)[:int(lim) if lim else None], conds, kind))
    out = C.RES / "eval" / f"{a.target}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["dataset"], r["image"], r["condition"], r["kind"]) for r in map(json.loads, out.read_text().splitlines())}
    from models import lvlm
    res = re.fullmatch(r"qwen2vl_r(\d+)", a.target)
    if res:   # Qwen2-VL with a different fixed input side (controlled resolution experiment); else identical
        side = int(res.group(1))
        cls = type(f"Qwen2VL_r{side}", (lvlm.Qwen2VL,), {"PIXELS": side * side, "name": a.target})
        lvlm.REGISTRY[a.target] = cls
    if a.target == "internvl25":   # held-out fourth-family target (scripts/rev/internvl_target.py)
        import internvl_target
        internvl_target.register()
    if a.target in ("qwen25vl", "earthdial", "earthdial_sw", "geochat_sw", "vhm"):   # R2/R3 targets (new_targets.py)
        import new_targets
        new_targets.register()
    m = lvlm.load(a.target)
    if a.verify and not res:
        verify(m, a.target, jobs[0][0], jobs[0][1], a.verify)
    missing = 0
    for dataset, keys, conds, kind in jobs:
        for i, key in enumerate(keys):
            t0 = time.time()
            its = None
            for c in conds:
                if (dataset, key, c, kind) in done:
                    continue
                path = C.image_path(dataset, key, c)
                if path is not None and not path.exists():
                    missing += 1
                    continue
                if its is None:
                    its = items(dataset, key, kind)
                if not its:
                    break
                raw, pred = answer(m, a.target, Image.fromarray(C.load_condition(dataset, key, c)), its)
                row = {"target": a.target, "dataset": dataset, "image": key, "condition": c, "kind": kind,
                       "qids": [x[0] for x in its], "gt": [x[2] for x in its], "raw": raw, "pred": pred}
                with out.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
            if (i + 1) % 10 == 0 or i + 1 == len(keys):
                print(f"[{i+1}/{len(keys)}] {a.target} {dataset}/{key} {time.time()-t0:.1f}s", flush=True)
    print(f"done; missing perturbed images: {missing}", flush=True)


if __name__ == "__main__":
    main()
