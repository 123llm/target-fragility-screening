"""Debug helper: compact view of rho_analysis.json and margin class ids."""
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results" / "S3"
r = json.loads((RES / "rho_analysis.json").read_text())
print({k: r[k] for k in ("n_images", "k", "random_subspace_rho_k", "max_selfcheck_rel_err")})
for key, b in r["directions"].items():
    print(key, {k: v for k, v in b.items() if k != "outcomes"})
    for o, ob in b["outcomes"].items():
        print("  ", o, "n", ob["n"])
        for p in ("rho_k", "rho_1", "c1", "c1_rel"):
            v = ob[p]
            m = v["minus_best_trivial"]
            print(f"     {p:7s} {v['spearman']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] "
                  f"partial {v['partial_given_random']:+.3f} -{m['best_trivial']} "
                  f"{m['abs_rho_diff']:+.3f} [{m['ci95'][0]:+.3f},{m['ci95'][1]:+.3f}]")
seen = set()
for l in (RES / "margin_rows.jsonl").read_text().splitlines():
    x = json.loads(l)
    if x["target"] not in seen:
        seen.add(x["target"])
        print(x["target"], x["class_token_ids"])
