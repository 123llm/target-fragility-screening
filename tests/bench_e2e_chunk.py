"""S16 speed-up: questions per backward in A-e2e (attacks/pgd.e2e_grad_fn `chunk`).
SMOKE=1 only (smoke image C[0], clean start, already used by S12). For chunk in (1, 2, 4): seconds per PGD step
(gradient call), GPU peak, and agreement with chunk=1: loss, cosine of the gradients and the fraction of pixels
whose gradient sign (what sign-PGD uses) agrees. No attack image is written, no target is queried.
  SMOKE=1 python tests/bench_e2e_chunk.py llava     -> results/S12_smoke/e2e_chunk.json
Outcome: chunking REJECTED (gradients change far beyond run-to-run noise; DECISIONS F10) and the `chunk`
argument of e2e_grad_fn was removed again, so this benchmark no longer runs against the current code.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
assert os.environ.get("SMOKE") == "1", "run with SMOKE=1"
import pipeline as P  # noqa: E402
from attacks.pgd import e2e_grad_fn  # noqa: E402
from run_attack import e2e_setup  # noqa: E402

OUT = ROOT / "results" / "S12_smoke" / "e2e_chunk.json"


def main():
    source = sys.argv[1]
    P.vram_guard()
    rep = json.loads(OUT.read_text()) if OUT.exists() else {}
    from models import lvlm
    m = lvlm.load(source)
    key = P.images("earthvqa", "C")[0]
    x01 = torch.from_numpy(P.load_clean("earthvqa", key)).permute(2, 0, 1)[None].float().div(255).cuda()
    qs, tgts = e2e_setup(m, "earthvqa", key)
    ref = None
    for chunk in (1, 2, 4):
        fn = e2e_grad_fn(m, qs, tgts, chunk=chunk)
        try:
            fn(x01)                                                  # warm-up
            torch.cuda.reset_peak_memory_stats()
            ts, gs = [], []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.time()
                loss, g = fn(x01)
                torch.cuda.synchronize()
                ts.append(time.time() - t0)
                gs.append(g.double().flatten())
        except torch.OutOfMemoryError:
            rep[f"{source}/chunk{chunk}"] = {"oom": True}
            print(source, chunk, "OOM", flush=True)
            torch.cuda.empty_cache()
            break
        g = g.double().flatten()
        ref = ref or (loss, g)
        r = {"n_design": len(qs), "sec_per_step": sum(ts) / len(ts), "gpu_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
             "loss": loss, "loss_rel_diff_vs_chunk1": abs(loss - ref[0]) / abs(ref[0]),
             "grad_cos_vs_chunk1": float(g @ ref[1] / (g.norm() * ref[1].norm())),
             "sign_agree_vs_chunk1": float((g.sign() == ref[1].sign()).double().mean()),
             # run-to-run nondeterminism at the same chunk (calibrates the two numbers above)
             "self_grad_cos": float(gs[0] @ gs[-1] / (gs[0].norm() * gs[-1].norm())),
             "self_sign_agree": float((gs[0].sign() == gs[-1].sign()).double().mean())}
        rep[f"{source}/chunk{chunk}"] = r
        print(source, chunk, r, flush=True)
        OUT.write_text(json.dumps(rep, indent=1))
        del g, gs
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
