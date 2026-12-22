"""Correlation screening and cointegration-based pairs trading for Strategy 4."""
from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


MIN_PAIR_OBSERVATIONS = 80


def _pair_frame(stock_a: pd.DataFrame, stock_b: pd.DataFrame) -> pd.DataFrame:
    required = {"open", "close"}
    if not required.issubset(stock_a.columns) or not required.issubset(stock_b.columns):
        raise ValueError("Pairs trading requires Open and Close columns for both stocks.")
    a = stock_a[["open", "close"]].astype(float).rename(columns={"open": "open_a", "close": "close_a"})
    b = stock_b[["open", "close"]].astype(float).rename(columns={"open": "open_b", "close": "close_b"})
    out = a.join(b, how="inner").replace([np.inf, -np.inf], np.nan).dropna()
    out = out.sort_index()
    return out[(out[["open_a", "close_a", "open_b", "close_b"]] > 0).all(axis=1)]


def benjamini_hochberg(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, preserving input order."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    ranked = p[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def fit_pair_model(
    close_a: pd.Series | np.ndarray,
    close_b: pd.Series | np.ndarray,
    min_observations: int = MIN_PAIR_OBSERVATIONS,
) -> dict[str, float]:
    """Fit log(A) = alpha + beta*log(B) + spread; test Engle-Granger cointegration."""
    a = np.asarray(close_a, dtype=float)
    b = np.asarray(close_b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    a, b = a[valid], b[valid]
    if len(a) < min_observations:
        raise ValueError(f"Need {min_observations} aligned observations for a pair; found {len(a)}.")
    log_a, log_b = np.log(a), np.log(b)
    if np.std(log_a) < 1e-10 or np.std(log_b) < 1e-10:
        raise ValueError("Pair contains a constant or nearly constant price series.")
    ra, rb = np.diff(log_a), np.diff(log_b)
    corr = float(np.corrcoef(ra, rb)[0, 1])
    if not np.isfinite(corr):
        raise ValueError("Could not calculate return correlation.")
    stat, pvalue, critical = coint(log_a, log_b, trend="c", autolag="aic")
    design = np.column_stack([np.ones(len(log_b)), log_b])
    alpha, beta = np.linalg.lstsq(design, log_a, rcond=None)[0]
    spread = log_a - (alpha + beta * log_b)
    spread_mean = float(np.mean(spread))
    spread_std = float(np.std(spread, ddof=1))
    if not np.isfinite(spread_std) or spread_std < 1e-10:
        raise ValueError("Estimated spread has near-zero variance.")
    return {
        "correlation": corr,
        "coint_statistic": float(stat),
        "coint_pvalue": float(pvalue),
        "coint_critical_5pct": float(critical[1]),
        "alpha": float(alpha),
        "beta": float(beta),
        "spread_mean": spread_mean,
        "spread_std": spread_std,
    }


def discover_pairs(
    stocks: dict[str, pd.DataFrame],
    train_fraction: float = 0.70,
    lookback: int = 126,
    min_correlation: float = 0.50,
    coint_alpha: float = 0.05,
) -> pd.DataFrame:
    """Discover pairs using only the initial development segment of each aligned pair."""
    if not 0.50 <= train_fraction <= 0.90:
        raise ValueError("Pair discovery fraction must be between 50% and 90%.")
    if len(stocks) < 2:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for name_a, name_b in combinations(sorted(stocks), 2):
        pair = _pair_frame(stocks[name_a], stocks[name_b])
        split = int(len(pair) * train_fraction)
        train = pair.iloc[max(0, split - lookback):split]
        row: dict[str, Any] = {
            "Stock A": name_a,
            "Stock B": name_b,
            "Aligned observations": len(pair),
            "Development observations": len(train),
            "Correlation": np.nan,
            "Cointegration p-value": np.nan,
            "FDR q-value": np.nan,
            "Hedge ratio beta": np.nan,
            "Eligible": False,
            "Reason": "",
        }
        try:
            model = fit_pair_model(train["close_a"], train["close_b"])
            row.update({
                "Correlation": model["correlation"],
                "Cointegration p-value": model["coint_pvalue"],
                "Hedge ratio beta": model["beta"],
            })
            reasons = []
            if abs(model["correlation"]) < min_correlation:
                reasons.append(f"|correlation| below {min_correlation:.2f}")
            if model["coint_pvalue"] > coint_alpha:
                reasons.append(f"cointegration p-value above {coint_alpha:.2f}")
            row["Reason"] = "; ".join(reasons) if reasons else "Passed raw tests; FDR adjustment pending"
        except Exception as exc:
            row["Reason"] = str(exc)[:140]
        rows.append(row)

    table = pd.DataFrame(rows)
    table["FDR q-value"] = benjamini_hochberg(table["Cointegration p-value"].to_numpy())
    table["Eligible"] = (
        table["Correlation"].abs().ge(min_correlation)
        & table["FDR q-value"].le(coint_alpha)
        & table["Hedge ratio beta"].notna()
    )
    table.loc[table["Eligible"], "Reason"] = "Correlation and FDR-adjusted cointegration tests passed"
    failed_fdr = (
        table["Correlation"].abs().ge(min_correlation)
        & table["Cointegration p-value"].le(coint_alpha)
        & table["FDR q-value"].gt(coint_alpha)
    )
    table.loc[failed_fdr, "Reason"] = "Raw cointegration p-value passed, but FDR-adjusted q-value did not"
    return table.sort_values(
        ["Eligible", "FDR q-value", "Correlation"],
        ascending=[False, True, False],
        na_position="last",
    ).reset_index(drop=True)


def pair_signal_at(
    stock_a: pd.DataFrame,
    stock_b: pd.DataFrame,
    asof_index: int = -1,
    lookback: int = 126,
    min_correlation: float = 0.50,
    coint_alpha: float = 0.05,
) -> dict[str, Any]:
    """Calculate a close-time z-score from a model fitted strictly before that close."""
    pair = _pair_frame(stock_a, stock_b)
    idx = asof_index if asof_index >= 0 else len(pair) + asof_index
    if idx >= len(pair) or idx < 1:
        raise ValueError("Requested pair signal date is outside the available history.")
    train = pair.iloc[max(0, idx - lookback):idx]
    model = fit_pair_model(train["close_a"], train["close_b"])
    current = pair.iloc[idx]
    spread_now = float(
        np.log(current["close_a"]) - model["alpha"] - model["beta"] * np.log(current["close_b"])
    )
    zscore = (spread_now - model["spread_mean"]) / model["spread_std"]
    eligible = (
        abs(model["correlation"]) >= min_correlation
        and model["coint_pvalue"] <= coint_alpha
    )
    return {
        **model,
        "date": pair.index[idx],
        "current_spread": spread_now,
        "zscore": float(zscore),
        "eligible": bool(eligible),
        "current_price_a": float(current["close_a"]),
        "current_price_b": float(current["close_b"]),
        "observations": len(train),
    }


def pair_position_decision(
    current_position: str,
    zscore: float,
    eligible: bool,
    entry_z: float = 2.0,
    exit_z: float = 0.25,
    stop_z: float = 3.0,
    bars_held: int = 0,
    max_holding_days: int = 20,
) -> dict[str, Any]:
    """Stateful entry/hold/exit rules. LONG SPREAD means long A and short beta-weighted B."""
    if current_position not in {"FLAT", "LONG_SPREAD", "SHORT_SPREAD"}:
        raise ValueError("current_position must be FLAT, LONG_SPREAD or SHORT_SPREAD.")
    pos = {"FLAT": 0, "LONG_SPREAD": 1, "SHORT_SPREAD": -1}[current_position]
    if not eligible or not np.isfinite(zscore):
        return {
            "position": 0,
            "action": "EXIT" if pos else "NO TRADE",
            "reason": "Pair failed the current correlation/cointegration eligibility check.",
        }

    if pos == 0:
        if abs(zscore) >= stop_z:
            return {"position": 0, "action": "NO TRADE", "reason": "Deviation is beyond the stop boundary; do not open a new position."}
        if zscore >= entry_z:
            return {"position": -1, "action": "SHORT SPREAD", "reason": f"Spread is {zscore:.2f} standard deviations above its training mean."}
        if zscore <= -entry_z:
            return {"position": 1, "action": "LONG SPREAD", "reason": f"Spread is {zscore:.2f} standard deviations below its training mean."}
        return {"position": 0, "action": "NO TRADE", "reason": f"|z| is below the {entry_z:.2f} entry threshold."}

    if pos == 1:
        if zscore <= -stop_z:
            return {"position": 0, "action": "EXIT", "reason": "Long-spread stop threshold breached."}
        if zscore >= entry_z:
            return {"position": 0, "action": "EXIT", "reason": "Spread reached the opposite entry boundary; close this position before considering a new trade."}
        if zscore >= -exit_z:
            return {"position": 0, "action": "EXIT", "reason": "Spread has reverted to the exit band."}
    else:
        if zscore >= stop_z:
            return {"position": 0, "action": "EXIT", "reason": "Short-spread stop threshold breached."}
        if zscore <= -entry_z:
            return {"position": 0, "action": "EXIT", "reason": "Spread reached the opposite entry boundary; close this position before considering a new trade."}
        if zscore <= exit_z:
            return {"position": 0, "action": "EXIT", "reason": "Spread has reverted to the exit band."}

    if bars_held >= max_holding_days:
        return {"position": 0, "action": "EXIT", "reason": "Maximum holding period reached."}
    label = "LONG" if pos == 1 else "SHORT"
    return {"position": pos, "action": f"HOLD {label} SPREAD", "reason": "Position remains open; exit/stop conditions have not fired."}


def position_plan(
    side: int,
    beta: float,
    price_a: float,
    price_b: float,
    gross_capital: float,
) -> dict[str, float | int | str]:
    """Convert a log-price hedge ratio into approximate whole-share leg quantities.

    Gross capital is split across the two legs in proportion to 1 : |beta|.
    A positive side is LONG SPREAD; a negative side is SHORT SPREAD.
    """
    if side not in (-1, 1):
        raise ValueError("side must be +1 (LONG SPREAD) or -1 (SHORT SPREAD).")
    if not all(np.isfinite(x) and x > 0 for x in (price_a, price_b, gross_capital)):
        raise ValueError("Prices and gross capital must be positive and finite.")
    if not np.isfinite(beta) or abs(beta) < 1e-8:
        raise ValueError("Hedge ratio is too close to zero for a two-leg position.")
    denom = 1 + abs(beta)
    notional_a = gross_capital / denom
    notional_b = gross_capital * abs(beta) / denom
    sign_b = -side * (1 if beta > 0 else -1)
    shares_a = int(np.floor(notional_a / price_a))
    shares_b = int(np.floor(notional_b / price_b))
    actual_a, actual_b = shares_a * price_a, shares_b * price_b
    return {
        "direction": "LONG SPREAD" if side > 0 else "SHORT SPREAD",
        "shares_a": shares_a * side,
        "shares_b": shares_b * sign_b,
        "notional_a": actual_a,
        "notional_b": actual_b,
        "planned_gross_notional": actual_a + actual_b,
        "unused_capital": max(0.0, gross_capital - actual_a - actual_b),
    }


def latest_pair_signal(
    stock_a: pd.DataFrame,
    stock_b: pd.DataFrame,
    lookback: int = 126,
    min_correlation: float = 0.50,
    coint_alpha: float = 0.05,
    entry_z: float = 2.0,
    exit_z: float = 0.25,
    stop_z: float = 3.0,
    max_holding_days: int = 20,
    current_position: str = "FLAT",
    bars_held: int = 0,
) -> dict[str, Any]:
    signal = pair_signal_at(
        stock_a, stock_b, -1, lookback, min_correlation, coint_alpha
    )
    decision = pair_position_decision(
        current_position, signal["zscore"], signal["eligible"],
        entry_z, exit_z, stop_z, bars_held, max_holding_days,
    )
    return {**signal, **decision}


def walk_forward_pairs_backtest(
    stock_a: pd.DataFrame,
    stock_b: pd.DataFrame,
    train_fraction: float = 0.70,
    lookback: int = 126,
    min_correlation: float = 0.50,
    coint_alpha: float = 0.05,
    entry_z: float = 2.0,
    exit_z: float = 0.25,
    stop_z: float = 3.0,
    max_holding_days: int = 20,
    one_way_cost: float = 0.001,
) -> dict[str, Any]:
    """Pair-specific walk-forward test.

    Pair identity is discovered on the initial development segment. At each
    test close, hedge ratio/spread statistics are re-estimated on the preceding
    lookback only. Signals execute at the following open; P&L runs open-to-open
    after that execution. The hedge ratio is fixed for each open position.
    """
    if not 0.50 <= train_fraction <= 0.90:
        raise ValueError("train_fraction must be between 50% and 90%.")
    pair = _pair_frame(stock_a, stock_b)
    n = len(pair)
    split = int(n * train_fraction)
    if split < max(lookback, MIN_PAIR_OBSERVATIONS) or n - split < 20:
        raise ValueError("Need sufficient aligned history for pair discovery and at least 20 test sessions.")
    development = pair.iloc[max(0, split - lookback):split]
    initial_model = fit_pair_model(development["close_a"], development["close_b"])
    if (
        abs(initial_model["correlation"]) < min_correlation
        or initial_model["coint_pvalue"] > coint_alpha
    ):
        raise ValueError("The selected pair did not pass correlation and cointegration tests in the development sample.")

    current_pos = 0
    bars_held = 0
    entry_beta: float | None = None
    open_trade: dict[str, Any] | None = None
    trade_records: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for i in range(split, n - 2):
        train = pair.iloc[max(0, i - lookback):i]
        try:
            model = fit_pair_model(train["close_a"], train["close_b"])
            now = pair.iloc[i]
            spread_now = (
                np.log(now["close_a"]) - model["alpha"] - model["beta"] * np.log(now["close_b"])
            )
            zscore = float((spread_now - model["spread_mean"]) / model["spread_std"])
            eligible = (
                abs(model["correlation"]) >= min_correlation
                and model["coint_pvalue"] <= coint_alpha
            )
            fit_error = ""
        except Exception as exc:
            model = None
            zscore = float("nan")
            eligible = False
            fit_error = str(exc)[:120]

        old_pos = current_pos
        prior_label = "LONG_SPREAD" if old_pos == 1 else ("SHORT_SPREAD" if old_pos == -1 else "FLAT")
        decision = pair_position_decision(
            prior_label, zscore, eligible, entry_z, exit_z, stop_z,
            bars_held, max_holding_days,
        )
        new_pos = int(decision["position"])
        beta_now = float(model["beta"]) if model is not None else float("nan")
        execution_date = pair.index[i + 1]

        # Exit the old trade at the next open; open a new one at that same open.
        if new_pos != old_pos:
            if open_trade is not None:
                open_trade["factor"] *= (1 - one_way_cost)
                open_trade["exit_signal_date"] = pair.index[i]
                open_trade["exit_date"] = execution_date
                open_trade["exit_zscore"] = zscore
                open_trade["exit_reason"] = decision["reason"]
                open_trade["net_return"] = open_trade["factor"] - 1
                trade_records.append({k: v for k, v in open_trade.items() if k != "factor"})
                open_trade = None
            if new_pos != 0:
                entry_beta = beta_now
                open_trade = {
                    "entry_signal_date": pair.index[i],
                    "entry_date": execution_date,
                    "entry_zscore": zscore,
                    "beta": entry_beta,
                    "direction": "LONG SPREAD" if new_pos > 0 else "SHORT SPREAD",
                    "factor": 1 - one_way_cost,
                    "exit_signal_date": pd.NaT,
                    "exit_date": pd.NaT,
                    "exit_zscore": np.nan,
                    "exit_reason": "",
                    "net_return": np.nan,
                    "bars_held": 0,
                }
                bars_held = 0
            else:
                entry_beta = None
                bars_held = 0

        gross_return = 0.0
        if new_pos != 0 and entry_beta is not None:
            # Signal at close i -> enter at open i+1 -> mark at open i+2.
            a_ret = pair["open_a"].iloc[i + 2] / pair["open_a"].iloc[i + 1] - 1
            b_ret = pair["open_b"].iloc[i + 2] / pair["open_b"].iloc[i + 1] - 1
            w_a = 1 / (1 + abs(entry_beta))
            w_b = abs(entry_beta) / (1 + abs(entry_beta))
            sign_b = -1 if entry_beta > 0 else 1
            gross_return = (
                new_pos * w_a * a_ret
                + new_pos * sign_b * w_b * b_ret
            )
            if open_trade is not None:
                open_trade["factor"] *= (1 + gross_return)
                open_trade["bars_held"] += 1
            bars_held += 1

        turnover = abs(new_pos - old_pos)
        net_return = (1 + gross_return) * (1 - one_way_cost * turnover) - 1
        rows.append({
            "date": pair.index[i],
            "execution_date": execution_date,
            "correlation": model["correlation"] if model else np.nan,
            "cointegration_pvalue": model["coint_pvalue"] if model else np.nan,
            "beta": beta_now,
            "zscore": zscore,
            "eligible": eligible,
            "position": new_pos,
            "action": decision["action"],
            "reason": decision["reason"] if not fit_error else f"Fit failed: {fit_error}",
            "gross_return": gross_return,
            "turnover": turnover,
            "net_return": net_return,
            "bars_held": bars_held,
        })
        current_pos = new_pos

    if open_trade is not None:
        # The final open position is marked to the final available open and
        # then closed there. Include its exit-side cost in BOTH the trade
        # ledger and the daily equity curve.
        open_trade["factor"] *= (1 - one_way_cost)
        open_trade["exit_signal_date"] = pair.index[n - 3]
        open_trade["exit_date"] = pair.index[n - 1]
        open_trade["exit_reason"] = "Forced close at end of test window"
        open_trade["net_return"] = open_trade["factor"] - 1
        trade_records.append({k: v for k, v in open_trade.items() if k != "factor"})
        rows[-1]["net_return"] = (1 + rows[-1]["net_return"]) * (1 - one_way_cost) - 1
        rows[-1]["turnover"] += 1

    daily = pd.DataFrame(rows).set_index("date")
    if daily.empty:
        raise RuntimeError("No pair test observations were generated.")
    equity = (1 + daily["net_return"]).cumprod()
    drawdown = equity / equity.cummax() - 1
    trades = pd.DataFrame(trade_records)
    daily["equity"] = equity
    daily["drawdown"] = drawdown
    std = daily["net_return"].std(ddof=1)
    metrics = {
        "development_start": str(pair.index[0].date()),
        "development_end": str(pair.index[split - 1].date()),
        "test_start": str(daily.index[0].date()),
        "test_end": str(daily.index[-1].date()),
        "test_sessions": int(len(daily)),
        "trades": int(len(trades)),
        "win_rate": float((trades["net_return"] > 0).mean()) if len(trades) else np.nan,
        "average_trade_return": float(trades["net_return"].mean()) if len(trades) else np.nan,
        "average_holding_days": float(trades["bars_held"].mean()) if len(trades) else np.nan,
        "total_return": float(equity.iloc[-1] - 1),
        "sharpe": float(daily["net_return"].mean() / std * np.sqrt(252)) if std > 1e-12 else np.nan,
        "max_drawdown": float(drawdown.min()),
        "one_way_cost": one_way_cost,
    }
    return {
        "daily": daily,
        "trades": trades,
        "metrics": metrics,
        "development_model": initial_model,
    }


def correlation_matrix(
    stocks: dict[str, pd.DataFrame],
    end_fraction: float = 0.70,
) -> pd.DataFrame:
    """Pairwise return-correlation matrix on the development segment only."""
    returns: dict[str, pd.Series] = {}
    for name, df in stocks.items():
        r = np.log(df["close"].astype(float)).diff().dropna()
        stop = max(1, int(len(r) * end_fraction))
        returns[name] = r.iloc[:stop]
    if len(returns) < 2:
        return pd.DataFrame()
    return pd.concat(returns, axis=1).corr(min_periods=30)


def make_synthetic_universe(
    mode: str = "cointegrated",
    n_days: int = 900,
    seed: int = 7,
) -> dict[str, pd.DataFrame]:
    """Deterministic synthetic control data; never real market prices."""
    if mode not in {"cointegrated", "independent"}:
        raise ValueError("mode must be cointegrated or independent.")
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    if mode == "cointegrated":
        common = rng.normal(0.0002, 0.012, n_days)
        log_b = np.cumsum(common)
        residual = np.zeros(n_days)
        for i in range(1, n_days):
            residual[i] = 0.65 * residual[i - 1] + rng.normal(0, 0.006)
        log_a = 0.15 + 1.15 * log_b + residual
        log_c = np.cumsum(rng.normal(0.0001, 0.014, n_days))
        log_d = np.cumsum(rng.normal(0.0001, 0.013, n_days))
        logs = {"PAIR_A": log_a, "PAIR_B": log_b, "STOCK_C": log_c, "STOCK_D": log_d}
    else:
        logs = {
            f"STOCK_{name}": np.cumsum(rng.normal(0.0001, 0.014, n_days))
            for name in ("A", "B", "C", "D")
        }

    universe: dict[str, pd.DataFrame] = {}
    for name, log_price in logs.items():
        close = 100 * np.exp(log_price)
        gap = rng.normal(0, 0.003, n_days)
        open_ = np.empty(n_days)
        open_[0] = close[0] * np.exp(-gap[0])
        open_[1:] = close[:-1] * np.exp(gap[1:])
        high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.012, n_days))
        low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.012, n_days))
        universe[name] = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": rng.integers(100_000, 2_000_000, n_days),
            },
            index=dates,
        )
    return universe
