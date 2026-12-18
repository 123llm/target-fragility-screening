"""Actual perturbation norms of the S3 probe vs the sqrt(HWC)*eps upper bound."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in (ROOT / "results/S3/transfer_probe_rows.jsonl").read_text().splitlines()]
out = {}
for src in sorted({r["source"] for r in rows}):
    for e in (4, 8):
        R = [r for r in rows if r["source"] == src and r["eps_8bit"] == e]
        l2 = np.array([r["l2_actual"] for r in R])
        linf = np.array([r["linf_8bit_actual"] for r in R])
        bound = np.sqrt(3 * 1024 * 1024) * e / 255
        out[f"{src}@{e}"] = {"n": len(R), "linf_8bit_max": float(linf.max()),
                             "l2_median": float(np.median(l2)), "l2_min": float(l2.min()),
                             "l2_max": float(l2.max()), "l2_bound_sqrtHWC_eps": float(bound),
                             "median_l2_over_bound": float(np.median(l2) / bound)}
(ROOT / "results/S3/perturbation_norms.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
