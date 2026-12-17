"""Run:  python tests/test_inference.py   (works from the project folder or from tests/)"""
import os, sys, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "..")]
import engine as E
import inference as I


def _ar1(rng, n, phi):
    x = np.zeros(n); e = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def test_block_mean_test_needs_blocks_and_detects_effect():
    rng = np.random.default_rng(0)
    assert np.isnan(I.block_mean_test(rng.normal(size=50), 30)["p"])                 # < 3 blocks -> not testable
    assert I.block_mean_test(rng.normal(-1.0, 0.5, 240), 30)["p"] < 0.01               # A clearly better
    assert I.block_mean_test(rng.normal(+1.0, 0.5, 240), 30)["p"] > 0.9                # A clearly worse


def test_bh_is_monotone_and_never_below_raw():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    q = I.bh_qvalues(p)
    assert np.all(q >= p - 1e-12) and np.all(np.diff(q) >= -1e-12) and q.max() <= 1


def test_feature_screen_finds_planted_signal_and_ignores_noise():
    rng = np.random.default_rng(1)
    n = 250
    F = np.column_stack([_ar1(rng, n, 0.9) for _ in range(40)])
    X = pd.DataFrame(F, columns=[f"f{i}" for i in range(40)])
    lat = F[:, 0] * 0.9 + _ar1(rng, n, 0.9) * 0.6
    r = I.feature_screen(X, (lat > np.median(lat)).astype(int), 30)
    f = r["features"].set_index("feature")
    assert f.loc["f0", "p_adj_maxT"] < 0.05 and r["exact"]
    assert (f.drop("f0")["p_adj_maxT"] < 0.05).sum() <= 2
    noise = I.feature_screen(X, (_ar1(rng, n, 0.9) > 0).astype(int), 30)["features"]
    assert (noise["p_adj_maxT"] < 0.05).sum() <= 2                                   # pure noise: (almost) no discoveries


def test_edge_test_requires_trades_in_three_blocks_and_detects_gain():
    rng = np.random.default_rng(2)
    d = np.arange(360); ret = 0.03 * rng.standard_normal(360)
    one_block = np.zeros(360, bool); one_block[:20] = True
    assert np.isnan(I.edge_test(d, ret, one_block, 30)["p_taken_gt_0"])              # trades in one block only
    take = rng.random(360) < 0.4
    e = I.edge_test(d, ret + 0.05 * take, take, 30)
    assert e["p_taken_gt_0"] < 0.01 and e["excess"] > 0.02 and 0 <= e["ci_win"][0] <= e["ci_win"][1] <= 1


def test_auc_jackknife_interval_is_valid():
    rng = np.random.default_rng(3)
    y = (rng.random(360) < 0.5).astype(int); sc = y * 0.8 + rng.standard_normal(360)
    r = I.auc_block_jackknife(y, sc, np.arange(360), 30)
    assert 0 <= r["ci"][0] <= r["auc"] <= r["ci"][1] <= 1


def test_pipeline_returns_all_hypothesis_tests():
    df = E.make_synthetic_universe(1, 2.5, seed=4, regimes=False)["SYN1"]
    res = E.run_pipeline(df, None, E.Config(epochs=100, null_perms=0))
    T = res.tests
    for k in ("dm", "auc_ci", "edge", "features", "families", "exact", "n_shifts", "n_blocks"):
        assert k in T, k
    assert len(T["families"]) == 4 and set(T["dm"].index) == set(E.MODEL_NAMES)


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
