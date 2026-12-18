"""Statistics for the pre-registered tests (configs/preregistration.yaml: hypotheses; DECISIONS P8, F1, F2).

* spearman: Pearson correlation of average ranks (ties averaged); nan if either input is constant.
* partial_spearman: rank-residual partial correlation given one covariate.
* bootstrap(stat, n, B, seed, clusters): percentile bootstrap; with ``clusters`` (array of cluster ids)
  whole clusters are resampled (RSVQA-LR geographic components; EarthVQA id blocks). numpy default_rng(seed).
* n1_test: g = |rho(f, y)| - |rho(b, y)|, percentile CI, one-sided p = (1 + #{g_boot <= 0}) / (B + 1).
* holm: Holm step-down adjusted p-values.
Statistics that are undefined on a resample (nan) are dropped from that resample's distribution and the
number of dropped resamples is reported.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

B_DEFAULT = 2000


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spearman(x, y, z) -> float:
    rx, ry, rz = (rankdata(np.asarray(v, float)) for v in (x, y, z))
    if np.ptp(rz) == 0:
        return spearman(x, y)
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if np.ptp(ex) == 0 or np.ptp(ey) == 0:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def resample_indices(n: int, B: int, seed: int, clusters=None):
    rng = np.random.default_rng(seed)
    if clusters is None:
        for _ in range(B):
            yield rng.integers(0, n, n)
        return
    clusters = np.asarray(clusters)
    ids = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in ids}
    for _ in range(B):
        pick = rng.choice(ids, size=len(ids), replace=True)
        yield np.concatenate([members[c] for c in pick])


def bootstrap(stat, n: int, B: int = B_DEFAULT, seed: int = 0, clusters=None) -> dict:
    vals = np.array([stat(idx) for idx in resample_indices(n, B, seed, clusters)], float)
    ok = vals[np.isfinite(vals)]
    lo, hi = (np.percentile(ok, [2.5, 97.5]) if len(ok) else (np.nan, np.nan))
    return {"ci95": [float(lo), float(hi)], "n_boot": B, "n_dropped": int(B - len(ok)), "dist": ok}


def rho_with_ci(x, y, B=B_DEFAULT, seed=0, clusters=None) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    b = bootstrap(lambda i: spearman(x[i], y[i]), len(x), B, seed, clusters)
    return {"rho": spearman(x, y), "ci95": b["ci95"], "n_dropped": b["n_dropped"], "n": len(x)}


def n1_test(xf, xb, y, delta=0.10, B=B_DEFAULT, seed=0, clusters=None) -> dict:
    xf, xb, y = (np.asarray(v, float) for v in (xf, xb, y))

    def g(i):
        return abs(spearman(xf[i], y[i])) - abs(spearman(xb[i], y[i]))
    b = bootstrap(g, len(y), B, seed, clusters)
    point = g(np.arange(len(y)))
    lo, hi = b["ci95"]
    p_one = (1 + int(np.sum(b["dist"] <= 0))) / (len(b["dist"]) + 1)
    verdict = "no_increment" if hi < delta else ("superior_candidate" if lo > 0 else "inconclusive")
    return {"g": point, "ci95": [lo, hi], "p_one_sided": p_one, "verdict_before_holm": verdict,
            "rho_f": spearman(xf, y), "rho_b": spearman(xb, y), "n": len(y), "n_dropped": b["n_dropped"]}


def holm(pvals: dict) -> dict:
    """{key: p} -> {key: Holm-adjusted p}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for k, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * p))
        out[key] = running
    return out


def spearman_brown(r: float) -> float:
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else float("nan")
