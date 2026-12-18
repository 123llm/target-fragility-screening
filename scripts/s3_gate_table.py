"""Print the pre-declared S3 gate quantities (DECISIONS.md A3) from the analysis JSONs."""
import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results" / "S3"
r = json.loads((RES / "transfer_probe_analysis.json").read_text())["results"]
SHOW = ("sigma_max_zca_lw", "sigma_max_raw", "frobenius_raw", "cond_raw", "laplacian_energy",
        "pix_std", "src_feat_norm", "grad_l1_featnorm", "src_random_drift")
for k, b in r.items():
    p = b["predictors"]
    print(f"{k} n={b['n_images']} med={b['outcome_median']:.3f} rand={b['random_baseline_median']:.3f} "
          f"src={b['src_whitebox_drift_median']:.3f} rho(y,rand)={b['spearman_outcome_vs_random_baseline']:+.3f}")
    for q in SHOW:
        v = p[q]
        print(f"   {q:18s} {v['spearman']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}] "
              f"partial={v['partial_given_target_random_drift']:+.3f}")
    g = b.get("primary_vs_best_trivial")
    if g:
        print(f"   gain vs {g['best_trivial']}: {g['abs_rho_diff']:+.3f} [{g['ci95'][0]:+.3f},{g['ci95'][1]:+.3f}]")
