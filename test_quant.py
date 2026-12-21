"""Run:  python tests/test_quant.py   (from the project folder; works if this file sits next to engine.py too)"""
import os, sys, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.join(here, "..")]
import engine as E
import quant as Q


def test_barrier_closed_form_matches_simulation():
    s, up, dn = 0.015, np.log(1.1), -np.log(0.9)
    for nu in (0.0, 0.001, -0.001):
        bank = Q.DrawBank(20000, 400, 1)
        r = Q.trade_from_paths(Q.gbm_logpaths(nu, s, bank), s, bank, 0.10, 0.10, 0.0)
        assert abs(Q.barrier_closed_form(up, dn, nu, s) - r["p_tp"]) < 0.02


def test_lognormal_probability_matches_sampling():
    rng = np.random.default_rng(0)
    S0, T, m, s, K = 1000, 30, 0.0005, 0.016, 1100
    ST = S0 * np.exp(m * T + s * np.sqrt(T) * rng.standard_normal(400000))
    assert abs(Q.prob_close_above(S0, K, T, m, s)["p_above"] - (ST > K).mean()) < 0.005
    assert abs(Q.prob_close_between(S0, 950, 1050, T, m, s) - ((ST > 950) & (ST < 1050)).mean()) < 0.005


def test_replication_equals_risk_neutral_value_and_black_scholes():
    S0, K, T, r, sig = 100, 105, 0.5, 0.065, 0.25
    call = lambda S: np.maximum(S - K, 0)
    t = Q.binomial_replication(S0, call, T, r, sig, 3)
    q_val = (t["q"] * t["V"][1][0] + (1 - t["q"]) * t["V"][1][1]) / t["R"]
    assert abs(t["price"] - q_val) < 1e-9 and abs(t["delta"] * S0 + t["bond"] - t["price"]) < 1e-9
    assert abs(Q.binomial_replication(S0, call, T, r, sig, 400)["price"] - Q.bs_price(S0, K, T, r, sig)) < 0.01
    assert abs(Q.bs_price(S0, K, T, r, sig) - Q.bs_price(S0, K, T, r, sig, "put") - S0 + K * np.exp(-r * T)) < 1e-9


def test_collar_expectation_matches_numerics():
    rng = np.random.default_rng(1)
    cv = Q.collar_view(100, 0.10, 0.10, 0.5, 0.12, 0.25, 0.065)
    ST = 100 * np.exp((0.12 - 0.25 ** 2 / 2) * 0.5 + 0.25 * np.sqrt(0.5) * rng.standard_normal(1_000_000))
    assert abs(cv["E_real"] - np.clip(ST - 100, -10, 10).mean() / 100) < 0.002


def test_markov_detects_memory_only_when_present():
    rng = np.random.default_rng(0)
    iid = Q.fit_markov(rng.normal(0, 0.015, 3000), 3)
    assert np.allclose(iid.P.sum(1), 1) and np.allclose(iid.pi @ iid.P, iid.pi) and iid.chi2_p > 0.01
    Pt = np.array([[.8, .15, .05], [.2, .6, .2], [.05, .15, .8]]); st = [0]
    for _ in range(3000):
        st.append(rng.choice(3, p=Pt[st[-1]]))
    sticky = Q.fit_markov(np.array([-0.02, 0.0, 0.02])[st] + rng.normal(0, 0.003, 3001), 3)
    assert sticky.chi2_p < 1e-6 and np.diag(sticky.P).min() > 0.5


def test_rolling_backtest_has_no_lookahead():
    p = os.environ.get("RELIANCE_CSV", "/mnt/user-data/uploads/Quote-Equity-RELIANCE-EQ-11-12-2025-11-12-2026.csv")
    df = E.make_synthetic_universe(1, 2.0, seed=5, regimes=True)["SYN1"] if not os.path.exists(p) else E.load_ohlcv(p)[0]
    cfg = Q.QConfig(window=60, drift_window=40, n_paths=400)
    full = Q.rolling_backtest(df, cfg)
    for t in (len(df) - 90, len(df) - 60, len(df) - 35):
        cut = Q.rolling_backtest(df.iloc[:t + 1], cfg).iloc[-1]
        ref = full.loc[df.index[t]]
        for c in ("ev_lognormal", "ev_markov", "ev_hist", "z_req", "drift_t"):
            assert np.isclose(cut[c], ref[c], equal_nan=True), (t, c)


def test_p_target_voting_rule():
    cfg = Q.QConfig(vote_mode="p_target", min_p_target=0.35, min_votes=2, max_z=1.5)
    yes = Q.decide({"lognormal": 0.36, "markov": 0.35, "historical": 0.10}, 1.0, cfg)     # >= is inclusive: 2 YES votes
    assert yes["action"].startswith("TAKE") and yes["votes"] == 2
    assert Q.decide({"lognormal": 0.36, "markov": 0.349, "historical": 0.10}, 1.0, cfg)["action"] == "SKIP"   # only 1 YES
    assert Q.decide({"lognormal": 0.5, "markov": 0.5, "historical": 0.5}, 1.8, cfg)["action"] == "SKIP"        # z-veto still applies
    nan_ok = Q.decide({"lognormal": 0.4, "markov": 0.4, "historical": float("nan")}, 1.0, cfg)
    assert nan_ok["votes"] == 2 and nan_ok["n_engines"] == 2                                                   # missing engine ignored


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("PASS", k)


def test_garch_forecast_is_finite_and_positive():
    rng=np.random.default_rng(91)
    n=500
    variance=np.empty(n); returns=np.empty(n)
    variance[0]=0.0001; returns[0]=np.sqrt(variance[0])*rng.standard_normal()
    for i in range(1,n):
        variance[i]=0.000002+0.08*returns[i-1]**2+0.90*variance[i-1]
        returns[i]=np.sqrt(variance[i])*rng.standard_normal()
    forecast=Q.fit_garch11(returns,horizon=30)
    assert forecast["method"] in ("GARCH(1,1)","EWMA fallback")
    assert np.isfinite(forecast["sigma_path"]).all()
    assert (forecast["sigma_path"]>0).all()
    assert len(forecast["sigma_path"])==30
    assert 0<=forecast["persistence"]<1.1


def test_garch_volatility_is_used_by_probability_engine():
    rng=np.random.default_rng(92)
    returns=rng.normal(0.0003,0.015,180)
    cfg=Q.QConfig(window=120,drift_window=60,horizon=20,n_paths=300,t_gate=0)
    bank=Q.DrawBank(cfg.n_paths,cfg.horizon,cfg.seed)
    result=Q.analyze(returns[-cfg.window:],cfg,bank)
    assert result["garch"]["sigma_path"].shape==(cfg.horizon,)
    assert np.isfinite(result["gbm"]["p_tp"])
    assert np.isfinite(result["z_req"])
