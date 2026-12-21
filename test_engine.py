"""Run:  python -m pytest tests -q   (or  python tests/test_engine.py)"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import engine as e


def _bars(rows, lead=None):
    """rows: list of (o,h,l,c). `lead` = preceding bars to set the prior trend."""
    rows = (lead or []) + rows
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                        index=pd.date_range("2026-01-01", periods=len(rows), freq="B")).assign(volume=1e6)

DOWN = [(110 - i, 111 - i, 109 - i, 110 - i - .5) for i in range(8)]   # falling market
FLAT = [(100, 100.6, 99.6, 100.2)] * 10                                # quiet market, small bodies
UP = [(100 + i, 101 + i, 99 + i, 100 + i + .5) for i in range(8)]      # rising market


def fired(df, name):
    return bool(e.candle_patterns(df)[name].iloc[-1])


def test_single_candle_patterns():
    assert fired(_bars([(100, 100.2, 95, 100.1)]), "doji")
    assert fired(_bars([(100, 101, 99, 100.05)]), "doji")
    assert fired(_bars([(100, 100.3, 94, 100.2)]), "dragonfly_doji")
    assert fired(_bars([(100, 106, 99.8, 100.1)]), "gravestone_doji")
    assert fired(_bars([(100, 104, 96, 101)]), "spinning_top")
    assert fired(_bars([(100, 100.3, 94, 100.9)], DOWN), "hammer")
    assert not fired(_bars([(100, 100.3, 94, 100.9)], UP), "hammer")
    assert fired(_bars([(100, 100.3, 94, 100.9)], UP), "hanging_man")
    assert fired(_bars([(100, 106, 99.8, 100.9)], UP), "shooting_star")
    assert fired(_bars([(100, 106, 99.8, 100.9)], DOWN), "inverted_hammer")
    assert fired(_bars([(100, 105.1, 99.9, 105)]), "bull_marubozu")
    assert fired(_bars([(105, 105.1, 99.9, 100)]), "bear_marubozu")


def test_two_candle_patterns():
    assert fired(_bars([(105, 105.5, 100, 101), (100.5, 107, 100, 106)]), "bull_engulfing")
    assert fired(_bars([(100, 105.5, 99.5, 105), (105.5, 106, 99, 99.5)]), "bear_engulfing")
    assert fired(_bars([(106, 106.5, 99.5, 100), (101, 103, 100.5, 102.5)], FLAT), "bull_harami")
    assert fired(_bars([(100, 106.5, 99.5, 106), (105, 105.5, 102, 103)], FLAT), "bear_harami")
    assert fired(_bars([(106, 106.5, 99.5, 100), (99.5, 104.5, 99, 104)], FLAT), "piercing_line")
    assert fired(_bars([(100, 106.5, 99.5, 106), (106.5, 107, 101, 102)], FLAT), "dark_cloud_cover")


def test_three_candle_patterns():
    assert fired(_bars([(110, 110.5, 100, 101), (100, 100.5, 98.5, 99.5), (100, 109, 99.5, 108)], FLAT), "morning_star")
    assert fired(_bars([(100, 109.5, 99.5, 109), (110, 111, 109.5, 110.2), (109, 109.5, 100, 101)], FLAT), "evening_star")
    assert fired(_bars([(100, 104.1, 99.9, 104), (102, 108.1, 101.9, 108), (106, 112.1, 105.9, 112)]), "three_white_soldiers")
    assert fired(_bars([(112, 112.1, 105.9, 106), (108, 108.1, 101.9, 102), (104, 104.1, 99.9, 100)]), "three_black_crows")


def test_no_lookahead_in_features():
    p = os.environ.get("RELIANCE_CSV", "/mnt/user-data/uploads/Quote-Equity-RELIANCE-EQ-11-12-2025-11-12-2026.csv")
    if not os.path.exists(p):
        return
    df, _ = e.load_ohlcv(p)
    full = e.build_dataset(df).X
    for t in (130, 160, 181, 200, 225):
        cut = e.build_dataset(df.iloc[:t + 1]).X.iloc[-1]
        ref = full.iloc[t]
        assert np.allclose(cut.values.astype(float), ref[cut.index].values.astype(float), equal_nan=True), t


def test_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(24, 6)), (rng.random((24, 1)) > .5) * 1.0
    m = e.NumpyMLP((5, 4), epochs=1, l2=0.05); m.mu = np.zeros(6); m.sd = np.ones(6); m._init(6)
    _, gW, gb = m._grads(X, y)
    for arrs, grads in ((m.W, gW), (m.b, gb)):
        for i, A in enumerate(arrs):
            for a in range(A.shape[0]):
                for b in range(A.shape[1]):
                    old = A[a, b]
                    A[a, b] = old + 1e-6; lp = m._grads(X, y)[0]
                    A[a, b] = old - 1e-6; lm = m._grads(X, y)[0]
                    A[a, b] = old
                    assert abs((lp - lm) / 2e-6 - grads[i][a, b]) < 1e-6


def test_triple_barrier_rules():
    cfg = e.Config(tp=0.10, sl=0.10, horizon=3, cost=0.0)
    d = pd.DataFrame({"open": [100, 100, 100, 100, 100], "high": [100, 101, 111, 101, 101],
                      "low": [100, 99, 99, 99, 99], "close": [100, 100, 110, 100, 100], "volume": 1.0},
                     index=pd.date_range("2026-01-01", periods=5, freq="B"))
    lab = e.triple_barrier(d, cfg)
    assert lab.outcome.iloc[0] == 1 and abs(lab.ret.iloc[0] - 0.10) < 1e-9          # TP on bar 2
    d.loc[d.index[2], "low"] = 89                                                     # both barriers in one bar
    assert e.triple_barrier(d, cfg).outcome.iloc[0] == -1                             # stop assumed first
    assert np.isnan(lab.ret.iloc[-1]) and np.isnan(lab.ret.iloc[-2])                  # unresolved tail


def test_tradingview_unix_and_nse_formats():
    import io
    t = pd.date_range("2026-03-02 03:45", periods=80, freq="h").astype("int64") // 10**9
    csv = "time,open,high,low,close,Volume\n" + "\n".join(f"{x},100,101,99,100.5,1000" for x in t)
    df, _ = e.load_ohlcv(io.StringIO(csv)); assert e.is_intraday(df)
    nse = 'DATE,OPEN,HIGH,LOW,CLOSE,VOLUME\n' + "\n".join(f'"{(pd.Timestamp("2026-01-01")+pd.Timedelta(days=i)).strftime("%d-%b-%Y")}","1,0{i:02d}.50","1,100.00","1,000.00","1,05{i%10}.00","2,07,70,090"' for i in range(70))
    df, _ = e.load_ohlcv(io.StringIO(nse)); assert not e.is_intraday(df) and df.index.is_monotonic_increasing


def test_monte_carlo_matches_analytic_growth():
    rr = np.r_[np.full(240, 0.10), np.full(160, -0.10)]            # exactly 60% winners
    mc = e.monte_carlo(rr, alloc=0.1, n_sims=6000, block=1)
    exp = np.exp(400 * (0.6 * np.log(1.01) + 0.4 * np.log(0.99))) - 1
    assert abs(mc["final"][50] - exp) < 0.02


def test_capacity_filter_limits_overlap():
    d = pd.bdate_range("2026-01-05", periods=10)
    tr = pd.DataFrame({"date": d.repeat(2), "stock": ["A", "B"] * 10, "p_win": 0.6, "ret": 0.01, "bars_held": 5})
    calendar = np.array(d.strftime("%Y-%m-%d"), dtype="datetime64[D]")
    out = e.capacity_filter(tr, max_positions=1, trading_dates=calendar)
    starts = out["date"].values.astype("datetime64[D]")
    idx = np.searchsorted(calendar, starts)
    ends = calendar[np.minimum(idx + out["bars_held"].values, len(calendar)-1)]
    assert all(starts[i + 1] >= ends[i] for i in range(len(out)-1))


def test_pooled_model_negative_control_finds_no_edge():
    cfg = e.Config(epochs=200, null_perms=0)
    r = e.run_multi(e.make_synthetic_universe(5, 2.5, seed=3, regimes=False), cfg)
    assert r.table.loc[[m for m in r.table.index if not m.startswith("Neural")], "AUC"].max() < 0.62   # finite-sample noise can occasionally produce a modest AUC
    assert (r.signals["Signal"] == "SKIP").mean() >= 0.8


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)
