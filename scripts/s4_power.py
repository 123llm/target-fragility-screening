"""S4 power audit for the N1 non-superiority test, extrapolated from the S3-R2 bootstrap CIs.

For every (combo, candidate) gain CI in results/S3R2/r2_analysis.json the half-width at
n = n_images is rescaled by sqrt(n_images / n) (image-level bootstrap SE ~ 1/sqrt(n)).
Power of "U < delta" under true gain g (normal approximation, SE = halfwidth / 1.96):
  P(g_hat + 1.96 SE < delta) = Phi((delta - 1.96 SE - g) / SE).
Also reports the extrapolated half-width of a single Spearman CI (for N2 / N3).
Output: results/S4/power.json
"""
import json
from math import erf, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R2 = json.loads((ROOT / "results" / "S3R2" / "r2_analysis.json").read_text())
OUT = ROOT / "results" / "S4" / "power.json"
DELTA = 0.10
NS = (300, 600, 800, 1069)
GAINS = (0.0, -0.05, -0.10, 0.05)


def phi(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def main():
    hw_gain, hw_rho = [], []
    for blk in R2["results"].values():
        n = blk["n_images"]
        for k, v in blk["predictors"].items():
            hw_rho.append((v["ci95"][1] - v["ci95"][0]) / 2 * sqrt(n))
            if "minus_best_baseline" in v:
                lo, hi = v["minus_best_baseline"]["ci95"]
                hw_gain.append((hi - lo) / 2 * sqrt(n))
    rep = {"delta": DELTA, "source": "results/S3R2/r2_analysis.json",
           "n_gain_cis": len(hw_gain), "n_rho_cis": len(hw_rho), "by_n": {}}
    for n in NS:
        d = {}
        for tag, arr in (("median", np.median(hw_gain)), ("p90", np.percentile(hw_gain, 90))):
            hw = arr / sqrt(n)
            se = hw / 1.96
            d[f"gain_halfwidth_{tag}"] = hw
            d[f"power_U_lt_delta_{tag}"] = {str(g): phi((DELTA - 1.96 * se - g) / se) for g in GAINS}
        d["rho_halfwidth_median"] = float(np.median(hw_rho) / sqrt(n))
        d["rho_halfwidth_p90"] = float(np.percentile(hw_rho, 90) / sqrt(n))
        rep["by_n"][str(n)] = d
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2, default=float))
    for n, d in rep["by_n"].items():
        print(f"n={n}: gain hw median {d['gain_halfwidth_median']:.3f} (p90 {d['gain_halfwidth_p90']:.3f}); "
              f"power(U<{DELTA}) median-hw " + ", ".join(f"g={g}:{p:.2f}" for g, p in d["power_U_lt_delta_median"].items())
              + f"; p90-hw " + ", ".join(f"g={g}:{p:.2f}" for g, p in d["power_U_lt_delta_p90"].items())
              + f"; rho hw median {d['rho_halfwidth_median']:.3f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
