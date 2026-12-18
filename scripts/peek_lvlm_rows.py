"""Print a compact view of results/S3/lvlm_probe_rows.jsonl (debug helper)."""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in (ROOT / "results/S3/lvlm_probe_rows.jsonl").read_text().splitlines()]
tgt = sys.argv[1] if len(sys.argv) > 1 else None
for r in rows[:int(sys.argv[2]) if len(sys.argv) > 2 else 10]:
    if tgt and r["target"] != tgt:
        continue
    acc = sum(p == g for p, g in zip(r["pred"], r["gt"]))
    print(r["target"], r["source"], r["image"], r["condition"], f"acc {acc}/{len(r['gt'])}",
          dict(collections.Counter(r["pred"])), r["raw"][:3])
