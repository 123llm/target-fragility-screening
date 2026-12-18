"""S16 speed-up: question batch size of the target queries (scripts/run_eval.py BATCH).
SMOKE=1 only (images = the two smoke images C[:2] already used by S12; clean condition only). Records time,
GPU peak and whether the raw answers are identical between batch 8 (S12) and one batch per image.
No accuracy is computed or printed.
  SMOKE=1 python tests/bench_eval_batch.py llava      -> results/S12_smoke/eval_batch.json (per target)
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
assert os.environ.get("SMOKE") == "1", "run with SMOKE=1"
import pipeline as P  # noqa: E402
from run_eval import items  # noqa: E402

OUT = ROOT / "results" / "S12_smoke" / "eval_batch.json"


def run(m, img, qs, bs):
    raw = []
    torch.cuda.synchronize()
    t0 = time.time()
    for s in range(0, len(qs), bs):
        raw += m.generate(img, qs[s:s + bs], "yesno")
    torch.cuda.synchronize()
    return raw, time.time() - t0


def main():
    target = sys.argv[1]
    P.vram_guard()
    rep = json.loads(OUT.read_text()) if OUT.exists() else {}
    from models import lvlm
    m = lvlm.load(target)
    for ds in ("earthvqa", "rsvqa_lr"):
        for key in P.images(ds, "C"):
            qs = [x[1] for x in items(ds, key, "yesno")]
            img = Image.fromarray(P.load_clean(ds, key))
            run(m, img, qs[:2], 2)                                   # warm-up
            r8, t8 = run(m, img, qs, 8)
            torch.cuda.reset_peak_memory_stats()
            ra, ta = run(m, img, qs, len(qs))
            k = f"{target}/{ds}/{key}"
            rep[k] = {"n_q": len(qs), "sec_b8": t8, "sec_all": ta, "speedup": t8 / ta,
                      "gpu_peak_gib_all": torch.cuda.max_memory_allocated() / 2**30,
                      "identical_raw": sum(a == b for a, b in zip(r8, ra)), "n": len(qs)}
            print(k, rep[k], flush=True)
            OUT.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
