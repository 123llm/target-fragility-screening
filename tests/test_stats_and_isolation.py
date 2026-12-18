"""S10 tests: statistics core + data isolation of predictors from attack outputs.

Statistics: spearman == scipy.stats.spearmanr (with ties); partial_spearman == residual definition;
Holm == hand-computed; n1_test verdicts on synthetic data with known structure; cluster bootstrap resamples
whole clusters; split-half reliability deterministic.
Isolation (preregistration: m_T / F1 / baselines must not read attack outcomes): the predictor scripts
(run_gram.py, run_margin.py) must not reference perturbed-image paths, eval rows or the attack log.
run_features.py may read perturbed images only for drift rows (N2 / src_random_drift), never eval rows.
Usage: python tests/test_stats_and_isolation.py
"""
import ast
import sys
import traceback
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stats import core  # noqa: E402

CHECKS = []


def check(f):
    CHECKS.append(f)
    return f


@check
def spearman_matches_scipy():
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = rng.integers(0, 5, 40).astype(float)
        y = x + rng.normal(0, 1, 40)
        assert abs(core.spearman(x, y) - spearmanr(x, y).statistic) < 1e-12
    assert np.isnan(core.spearman(np.ones(10), np.arange(10)))


@check
def partial_definition():
    rng = np.random.default_rng(2)
    z = rng.normal(size=200)
    x, y = z + rng.normal(size=200), z + rng.normal(size=200)
    assert abs(core.partial_spearman(x, y, z)) < 0.15 < core.spearman(x, y)


@check
def holm_hand():
    adj = core.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.allclose([adj["a"], adj["c"], adj["b"]], [0.03, 0.06, 0.06])


@check
def n1_verdicts():
    rng = np.random.default_rng(3)
    n = 800
    y = rng.normal(size=n)
    strong = y + rng.normal(0, 0.5, n)
    weak = rng.normal(size=n)
    r = core.n1_test(strong, weak, y, B=400)
    assert r["verdict_before_holm"] == "superior_candidate" and r["ci95"][0] > 0 and r["p_one_sided"] < 0.01
    same = y + rng.normal(0, 1.0, n)
    r2 = core.n1_test(same, same, y, B=400)
    assert abs(r2["g"]) < 1e-12 and r2["verdict_before_holm"] == "no_increment"
    r3 = core.n1_test(weak, strong, y, B=400)
    assert r3["verdict_before_holm"] == "no_increment" and r3["ci95"][1] < 0


@check
def cluster_bootstrap_resamples_whole_clusters():
    cl = np.repeat(np.arange(10), 5)
    for idx in core.resample_indices(50, 20, 0, clusters=cl):
        counts = np.bincount(cl[idx], minlength=10)
        assert set(counts) <= {0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50}


@check
def split_half_deterministic():
    from e_phase import split_half
    rng = np.random.default_rng(4)
    recs = []
    for _ in range(60):
        C = list(range(12))
        recs.append({"C": C, "flip_q": [i for i in C if rng.random() < 0.3]})
    assert split_half(recs, 20, 0) == split_half(recs, 20, 0)


def _names(path):
    tree = ast.parse(path.read_text())
    return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | \
        {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
        {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


@check
def predictors_isolated_from_attack_outputs():
    forbidden = {"image_path", "load_condition", "attack_log.jsonl", "eval", "LOG"}
    for script in ("run_gram.py", "run_margin.py"):
        names = _names(ROOT / "scripts" / script)
        hit = forbidden & names
        assert not hit, f"{script} references {hit}"
    f = _names(ROOT / "scripts" / "run_features.py")
    assert "eval" not in f and "attack_log.jsonl" not in f


def main():
    fails = 0
    for fn in CHECKS:
        try:
            fn()
            print("PASS", fn.__name__)
        except Exception:
            fails += 1
            print("FAIL", fn.__name__)
            traceback.print_exc(limit=3)
    print(f"{len(CHECKS) - fails}/{len(CHECKS)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
