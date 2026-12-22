"""Focused tests for Strategy 4: Box-Jenkins ARIMA and pairs trading."""
from __future__ import annotations

import numpy as np
import pandas as pd

import pairs_trading as PT
import time_series as TS


def _ohlc_from_session_returns(returns: np.ndarray, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(returns)
    dates = pd.bdate_range("2022-01-03", periods=n)
    opens = 100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.006, n)))
    closes = opens * np.exp(returns)
    highs = np.maximum(opens, closes) * (1 + rng.uniform(0.001, 0.01, n))
    lows = np.minimum(opens, closes) * (1 - rng.uniform(0.001, 0.01, n))
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": 100_000},
        index=dates,
    )


def test_session_returns_are_open_to_close_and_aligned():
    returns = np.array([0.01, -0.02, 0.005])
    df = _ohlc_from_session_returns(returns)
    actual = TS.session_log_returns(df)
    assert actual.index.equals(df.index)
    assert np.allclose(actual.values, returns)


def test_box_jenkins_identifies_stationary_series_without_differencing():
    rng = np.random.default_rng(101)
    series = rng.normal(0.0002, 0.01, 700)
    result = TS.identify_differencing(series)
    assert result["d"] == 0
    assert result["diagnostics"]["stationary"]


def test_box_jenkins_identifies_first_difference_for_random_walk():
    rng = np.random.default_rng(202)
    innovations = rng.normal(0.0, 0.01, 900)
    random_walk = np.cumsum(innovations)
    result = TS.identify_differencing(random_walk)
    assert result["d"] == 1
    assert result["differenced_diagnostics"]["stationary"]


def test_arima_estimation_returns_aic_bic_and_residual_diagnostics():
    rng = np.random.default_rng(303)
    noise = rng.normal(0, 0.01, 320)
    series = np.zeros_like(noise)
    for i in range(1, len(series)):
        series[i] = 0.35 * series[i - 1] + noise[i]
    order, fitted, candidates = TS.select_arima_order(series, d=0, max_order=1)
    assert len(order) == 3 and order[1] == 0
    assert np.isfinite(fitted.aic)
    assert {"AIC", "BIC", "Ljung-Box p-value", "Residuals white"}.issubset(candidates.columns)
    assert len(candidates) == 4


def test_box_jenkins_decision_requires_all_risk_gates_and_cost_edge():
    buy = TS.signal_from_forecast(
        forecast=0.015, lower=0.010, upper=0.020,
        stationarity_ok=True, ljung_box_pvalue=0.40,
        annualized_volatility=0.25, round_trip_cost=0.002,
        min_edge=0.001, max_annualized_volatility=0.80,
    )
    assert buy["action"] == "BUY"

    sell = TS.signal_from_forecast(
        forecast=-0.015, lower=-0.020, upper=-0.010,
        stationarity_ok=True, ljung_box_pvalue=0.40,
        annualized_volatility=0.25, round_trip_cost=0.002,
        min_edge=0.001, max_annualized_volatility=0.80,
    )
    assert sell["action"] == "SELL / SHORT"

    residual_failure = TS.signal_from_forecast(
        forecast=0.015, lower=0.010, upper=0.020,
        stationarity_ok=True, ljung_box_pvalue=0.01,
        annualized_volatility=0.25, round_trip_cost=0.002,
        min_edge=0.001, max_annualized_volatility=0.80,
    )
    assert residual_failure["action"] == "SKIP"

    uncertain = TS.signal_from_forecast(
        forecast=0.004, lower=-0.010, upper=0.018,
        stationarity_ok=True, ljung_box_pvalue=0.40,
        annualized_volatility=0.25, round_trip_cost=0.002,
        min_edge=0.001, max_annualized_volatility=0.80,
    )
    assert uncertain["action"] == "SKIP"


def test_benjamini_hochberg_is_monotonic_in_sorted_pvalues():
    pvalues = np.array([0.04, 0.001, 0.02, 0.8])
    adjusted = PT.benjamini_hochberg(pvalues)
    order = np.argsort(pvalues)
    assert np.all(np.diff(adjusted[order]) >= -1e-12)
    assert np.all(adjusted >= pvalues)


def test_cointegrated_pair_model_recovers_positive_relationship():
    stocks = PT.make_synthetic_universe("cointegrated", n_days=900, seed=7)
    pair = stocks["PAIR_A"].join(stocks["PAIR_B"], lsuffix="_a", rsuffix="_b")
    model = PT.fit_pair_model(pair["close_a"].iloc[:700], pair["close_b"].iloc[:700])
    assert model["correlation"] > 0.50
    assert 0.50 < model["beta"] < 1.80
    assert model["coint_pvalue"] < 0.05
    assert model["spread_std"] > 0


def test_pairs_decision_entries_exits_stops_and_no_instant_reverse():
    short_entry = PT.pair_position_decision("FLAT", 2.2, True)
    assert short_entry["action"] == "SHORT SPREAD" and short_entry["position"] == -1

    exit_short = PT.pair_position_decision("SHORT_SPREAD", 0.10, True)
    assert exit_short["action"] == "EXIT" and exit_short["position"] == 0

    stop_long = PT.pair_position_decision("LONG_SPREAD", -3.2, True)
    assert stop_long["action"] == "EXIT" and stop_long["position"] == 0

    opposite_boundary = PT.pair_position_decision("LONG_SPREAD", 2.1, True)
    assert opposite_boundary["action"] == "EXIT" and opposite_boundary["position"] == 0

    ineligible = PT.pair_position_decision("SHORT_SPREAD", 2.2, False)
    assert ineligible["action"] == "EXIT" and ineligible["position"] == 0


def test_pair_position_plan_has_opposite_legs_for_positive_beta():
    plan = PT.position_plan(
        side=1, beta=1.25, price_a=100.0, price_b=80.0, gross_capital=100_000
    )
    assert plan["direction"] == "LONG SPREAD"
    assert plan["shares_a"] > 0
    assert plan["shares_b"] < 0
    assert plan["planned_gross_notional"] <= 100_000
    assert plan["unused_capital"] >= 0


def test_pairs_backtest_uses_next_open_execution_dates():
    stocks = PT.make_synthetic_universe("cointegrated", n_days=520, seed=19)
    result = PT.walk_forward_pairs_backtest(
        stocks["PAIR_A"], stocks["PAIR_B"],
        train_fraction=0.70, lookback=160,
        min_correlation=0.0, coint_alpha=1.0,
        entry_z=1.5, exit_z=0.25, stop_z=4.0,
        max_holding_days=12, one_way_cost=0.001,
    )
    first = result["daily"].iloc[0]
    assert first["execution_date"] > result["daily"].index[0]
    assert first["execution_date"] == stocks["PAIR_A"].index[
        stocks["PAIR_A"].index.get_loc(result["daily"].index[0]) + 1
    ]
    assert np.isfinite(result["daily"]["net_return"]).all()
    assert result["metrics"]["test_sessions"] == len(result["daily"])
