"""Measured seconds per attack (image x eps) in the formal attack log, by attack/source (status check only)."""
import collections
import json
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results" / "S9" / "attack_log.jsonl"
s = collections.defaultdict(list)
for l in R.open():
    r = json.loads(l)
    s[(r["attack"], r["source"])].append((r["seconds"], r["gpu_peak_gib"]))
for k, v in s.items():
    print(k, "rows", len(v), "mean s", round(sum(x for x, _ in v) / len(v), 2), "peak GiB", round(max(y for _, y in v), 2))
