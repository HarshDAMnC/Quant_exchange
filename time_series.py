"""Box-Jenkins ARIMA engine for Strategy 4.

A signal is calculated after session t closes. Its forecast target is the
open-to-close log return of session t+1, so the paper-trade entry can occur
at the next session's open without using that session's future OHLC values.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


MIN_TRAIN = 80


def session_log_returns(daily: pd.DataFrame) -> pd.Series:
    """Return log(Close/Open), the next-session intraday return target."""
    if not {"open", "close"}.issubset(daily.columns):
        raise ValueError("Time-series analysis requires Open and Close columns.")
    values = np.log(daily["close"].astype(float) / daily["open"].astype(float))
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    values.name = "session_log_return"
    if len(values) < MIN_TRAIN:
        raise ValueError(f"Need at least {MIN_TRAIN} valid sessions for Box-Jenkins ARIMA; found {len(values)}.")
    return values


def stationarity_tests(values: pd.Series | np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Run complementary ADF and KPSS tests on a candidate stationary series.

    ADF H0: unit root / non-stationarity.
    KPSS H0: level stationarity.
    Both tests must support stationarity for the identification gate to pass.
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    result: dict[str, Any] = {
        "adf_pvalue": float("nan"),
        "kpss_pvalue": float("nan"),
        "stationary": False,
        "alpha": alpha,
    }
    if len(x) < MIN_TRAIN or np.std(x) < 1e-12:
        result["interpretation"] = "Insufficient observations or near-constant series"
        return result
    try:
        result["adf_pvalue"] = float(adfuller(x, regression="c", autolag="AIC")[1])
    except (ValueError, np.linalg.LinAlgError):
        pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result["kpss_pvalue"] = float(kpss(x, regression="c", nlags="auto")[1])
    except (ValueError, np.linalg.LinAlgError):
        pass
    adf_ok = np.isfinite(result["adf_pvalue"]) and result["adf_pvalue"] < alpha
    kpss_ok = np.isfinite(result["kpss_pvalue"]) and result["kpss_pvalue"] > alpha
    result["stationary"] = bool(adf_ok and kpss_ok)
    if result["stationary"]:
        result["interpretation"] = "ADF rejects a unit root and KPSS does not reject stationarity"
    elif not adf_ok and not kpss_ok:
        result["interpretation"] = "Both tests indicate non-stationarity"
    else:
        result["interpretation"] = "ADF and KPSS disagree; treat stationarity as inconclusive"
    return result


def identify_differencing(
    returns: pd.Series | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Box-Jenkins d identification: test level first, then first difference.

    Returns d=0 if the original return series passes both tests; otherwise d=1
    if its first difference passes. If neither passes, d=1 is only a working
    fit choice and the stationarity gate remains false, so the trading rule SKIPs.
    """
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < MIN_TRAIN:
        raise ValueError(f"Need at least {MIN_TRAIN} observations to identify differencing.")
    level = stationarity_tests(x, alpha)
    if level["stationary"]:
        return {"d": 0, "diagnostics": level, "level_diagnostics": level, "differenced_diagnostics": None}
    difference = np.diff(x)
    diff_diag = stationarity_tests(difference, alpha)
    if diff_diag["stationary"]:
        return {"d": 1, "diagnostics": diff_diag, "level_diagnostics": level, "differenced_diagnostics": diff_diag}
    # Do not falsely label the process stationary. Fit ARIMA(.,1,.) as an
    # exploratory specification but preserve the failed diagnostic gate.
    diff_diag = dict(diff_diag)
    diff_diag["stationary"] = False
    diff_diag["interpretation"] = "Neither level nor first difference passed both stationarity tests"
    return {"d": 1, "diagnostics": diff_diag, "level_diagnostics": level, "differenced_diagnostics": diff_diag}


def _fit_arima(values: pd.Series | np.ndarray, order: tuple[int, int, int]) -> Any:
    p, d, q = order
    x = np.asarray(values, dtype=float)
    if len(x) < MIN_TRAIN or not np.isfinite(x).all():
        raise ValueError(f"ARIMA fitting requires at least {MIN_TRAIN} finite observations.")
    # A constant is appropriate for a stationary ARMA mean (d=0). For d=1,
    # use no deterministic trend rather than accidentally adding an invalid
    # constant to the differenced equation.
    trend = "c" if d == 0 else "n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ARIMA(
            x,
            order=(p, d, q),
            trend=trend,
            enforce_stationarity=True,
            enforce_invertibility=True,
        ).fit()
    converged = getattr(fitted, "mle_retvals", {}).get("converged", True)
    if not converged or not np.isfinite(float(fitted.aic)):
        raise ValueError(f"ARIMA{order} did not converge.")
    return fitted


def select_arima_order(
    values: pd.Series | np.ndarray,
    d: int,
    max_order: int = 2,
) -> tuple[tuple[int, int, int], Any, pd.DataFrame]:
    """Estimate candidate ARIMA(p,d,q) models and choose the lowest AIC.

    ACF/PACF on the stationary transformation are displayed to guide the
    candidate grid. BIC is also reported; this small grid limits overfitting.
    """
    if d not in (0, 1):
        raise ValueError("The initial implementation supports d=0 or d=1.")
    if max_order not in (1, 2, 3):
        raise ValueError("max_order must be 1, 2 or 3.")
    x = np.asarray(values, dtype=float)
    if len(x) < MIN_TRAIN or not np.isfinite(x).all():
        raise ValueError(f"ARIMA order selection requires at least {MIN_TRAIN} finite observations.")

    orders = [(p, d, q) for p in range(max_order + 1) for q in range(max_order + 1)]
    rows: list[dict[str, Any]] = []
    fitted_candidates: list[tuple[tuple[int, int, int], Any, float, float]] = []
    for order in orders:
        try:
            fit = _fit_arima(x, order)
            aic, bic = float(fit.aic), float(fit.bic)
            residual = _residual_diagnostics(np.asarray(fit.resid), order)
            lb_p = residual["ljung_box_pvalue"]
            white = bool(np.isfinite(lb_p) and lb_p >= 0.05)
            rows.append({
                "p": order[0], "d": d, "q": order[2], "AIC": aic, "BIC": bic,
                "Ljung-Box p-value": lb_p, "Residuals white": white, "status": "fitted",
            })
            fitted_candidates.append((order, fit, aic, lb_p))
        except Exception as exc:
            rows.append({
                "p": order[0], "d": d, "q": order[2], "AIC": np.nan, "BIC": np.nan,
                "Ljung-Box p-value": np.nan, "Residuals white": False, "status": str(exc)[:110],
            })
    if not fitted_candidates:
        raise RuntimeError("No candidate ARIMA model converged. Try a longer or cleaner history.")

    # Box-Jenkins diagnostic refinement: prefer the lowest-AIC candidate that
    # also leaves no significant residual autocorrelation. If none pass, keep
    # the best-AIC model for transparency; the final trading gate will SKIP.
    white_candidates = [item for item in fitted_candidates if np.isfinite(item[3]) and item[3] >= 0.05]
    pool = white_candidates if white_candidates else fitted_candidates
    best_order, best_fit, _, _ = min(pool, key=lambda item: item[2])
    table = pd.DataFrame(rows).sort_values("AIC", na_position="last").reset_index(drop=True)
    table.attrs["any_white_residual_candidate"] = bool(white_candidates)
    return best_order, best_fit, table


def _residual_diagnostics(
    residuals: np.ndarray,
    order: tuple[int, int, int],
) -> dict[str, Any]:
    resid = np.asarray(residuals, dtype=float)
    resid = resid[np.isfinite(resid)]
    p, _, q = order
    if len(resid) < 30:
        return {"ljung_box_pvalue": float("nan"), "ljung_box_lag": 0, "jarque_bera_pvalue": float("nan")}
    model_df = int(p + q)
    lag = min(10, max(2, len(resid) // 5))
    lag = min(max(lag, model_df + 1), len(resid) - 1)
    lb_p = float("nan")
    if lag > model_df:
        try:
            lb = acorr_ljungbox(resid, lags=[lag], model_df=model_df, return_df=True)
            lb_p = float(lb["lb_pvalue"].iloc[-1])
        except (ValueError, KeyError, ZeroDivisionError):
            pass
    try:
        jb_p = float(jarque_bera(resid)[1])
    except (ValueError, FloatingPointError):
        jb_p = float("nan")
    return {"ljung_box_pvalue": lb_p, "ljung_box_lag": lag, "jarque_bera_pvalue": jb_p}


def signal_from_forecast(
    forecast: float,
    lower: float,
    upper: float,
    stationarity_ok: bool,
    ljung_box_pvalue: float,
    annualized_volatility: float,
    round_trip_cost: float,
    min_edge: float,
    max_annualized_volatility: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Conservative BUY/SELL/SKIP rule in log-return units."""
    required_log_edge = float(np.log1p(round_trip_cost + min_edge))
    checks = {
        "stationarity_passed": bool(stationarity_ok),
        "residuals_look_uncorrelated": bool(
            np.isfinite(ljung_box_pvalue) and ljung_box_pvalue >= alpha
        ),
        "volatility_within_limit": bool(
            np.isfinite(annualized_volatility)
            and annualized_volatility <= max_annualized_volatility
        ),
    }
    reasons = [name.replace("_", " ") for name, passed in checks.items() if not passed]
    if reasons:
        action = "SKIP"
        reason = "Box-Jenkins diagnostic/risk gate failed: " + ", ".join(reasons)
    elif lower > required_log_edge:
        action = "BUY"
        reason = "The full 95% forecast interval clears round-trip costs and the minimum expected edge."
    elif upper < -required_log_edge:
        action = "SELL / SHORT"
        reason = "The full 95% forecast interval clears costs in the negative direction."
    else:
        action = "SKIP"
        reason = "The forecast is too small or uncertain after costs; the 95% interval does not clear the entry hurdle."
    return {"action": action, "reason": reason, "checks": checks, "required_log_edge": required_log_edge}


def _forecast_one(
    train: pd.Series,
    order: tuple[int, int, int],
    round_trip_cost: float,
    min_edge: float,
    max_annualized_volatility: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    fit = _fit_arima(train, order)
    pred = fit.get_forecast(steps=1)
    forecast = float(np.asarray(pred.predicted_mean).reshape(-1)[0])
    interval = np.asarray(pred.conf_int(alpha=alpha), dtype=float)[0]
    lower, upper = float(interval[0]), float(interval[1])

    d = order[1]
    transformed = train.diff().dropna() if d == 1 else train
    stationarity = stationarity_tests(transformed, alpha)
    residual = _residual_diagnostics(np.asarray(fit.resid), order)
    daily_vol = float(train.tail(20).std(ddof=1))
    annual_vol = daily_vol * np.sqrt(252) if np.isfinite(daily_vol) else float("nan")
    decision = signal_from_forecast(
        forecast, lower, upper, stationarity["stationary"],
        residual["ljung_box_pvalue"], annual_vol,
        round_trip_cost, min_edge, max_annualized_volatility, alpha,
    )
    return {
        "fit": fit,
        "forecast": forecast,
        "lower": lower,
        "upper": upper,
        "stationarity": stationarity,
        "residual": residual,
        "daily_volatility": daily_vol,
        "annualized_volatility": annual_vol,
        **decision,
    }


def analyze_latest(
    daily: pd.DataFrame,
    window: int = 252,
    max_order: int = 2,
    round_trip_cost: float = 0.002,
    min_edge: float = 0.001,
    max_annualized_volatility: float = 1.0,
) -> dict[str, Any]:
    """Run the full Box-Jenkins cycle and forecast the next session."""
    returns = session_log_returns(daily)
    train = returns.tail(min(window, len(returns)))
    if len(train) < MIN_TRAIN:
        raise ValueError(f"Select at least {MIN_TRAIN} sessions; only {len(train)} are available in the window.")

    identification = identify_differencing(train)
    order, fit, candidates = select_arima_order(train, identification["d"], max_order)
    pred = fit.get_forecast(steps=1)
    forecast = float(np.asarray(pred.predicted_mean).reshape(-1)[0])
    interval = np.asarray(pred.conf_int(alpha=0.05), dtype=float)[0]
    lower, upper = float(interval[0]), float(interval[1])
    transformed = train.diff().dropna() if order[1] == 1 else train
    stationarity = stationarity_tests(transformed)
    residual = _residual_diagnostics(np.asarray(fit.resid), order)
    daily_vol = float(train.tail(20).std(ddof=1))
    annual_vol = daily_vol * np.sqrt(252)
    decision = signal_from_forecast(
        forecast, lower, upper, stationarity["stationary"],
        residual["ljung_box_pvalue"], annual_vol,
        round_trip_cost, min_edge, max_annualized_volatility,
    )

    max_lags = min(20, max(2, len(transformed) // 2 - 1))
    acf_values = acf(transformed, nlags=max_lags, fft=False)
    pacf_values = pacf(transformed, nlags=max_lags, method="ywm")
    rolling = pd.DataFrame(index=daily.index)
    rolling["open"] = daily["open"].astype(float)
    rolling["close"] = daily["close"].astype(float)
    rolling["session_return"] = returns.reindex(rolling.index)
    rolling["rolling_mean_20"] = returns.rolling(20).mean().reindex(rolling.index)
    rolling["rolling_volatility_20"] = returns.rolling(20).std().reindex(rolling.index)
    return {
        "returns": returns,
        "train": train,
        "identification_series": pd.Series(transformed, index=train.index[-len(transformed):]),
        "identification": identification,
        "order": order,
        "fit": fit,
        "candidates": candidates,
        "forecast": forecast,
        "lower": lower,
        "upper": upper,
        "stationarity": stationarity,
        "residual": residual,
        "daily_volatility": daily_vol,
        "annualized_volatility": annual_vol,
        "acf": acf_values,
        "pacf": pacf_values,
        "rolling": rolling,
        **decision,
    }


def walk_forward_backtest(
    daily: pd.DataFrame,
    window: int = 252,
    test_fraction: float = 0.30,
    max_order: int = 2,
    round_trip_cost: float = 0.002,
    min_edge: float = 0.001,
    max_annualized_volatility: float = 1.0,
) -> dict[str, Any]:
    """Chronological one-session test; all test forecasts use strictly earlier sessions.

    Differencing and (p,d,q) are identified on the development segment only.
    During the test period, model coefficients are re-estimated on a rolling
    historical window but model orders are not retuned on test observations.
    """
    returns = session_log_returns(daily)
    if not 0.10 <= test_fraction <= 0.40:
        raise ValueError("test_fraction must be between 10% and 40%.")
    split = int(len(returns) * (1 - test_fraction))
    if split < MIN_TRAIN or len(returns) - split < 15:
        raise ValueError("Need at least 80 development sessions and 15 test sessions.")
    initial_train = returns.iloc[max(0, split - window):split]
    identification = identify_differencing(initial_train)
    order, _, candidates = select_arima_order(initial_train, identification["d"], max_order)

    rows: list[dict[str, Any]] = []
    for i in range(split, len(returns)):
        train = returns.iloc[max(0, i - window):i]
        try:
            result = _forecast_one(
                train, order, round_trip_cost, min_edge,
                max_annualized_volatility,
            )
            action = result["action"]
            position = 1 if action == "BUY" else (-1 if action == "SELL / SHORT" else 0)
            actual_log = float(returns.iloc[i])
            actual_simple = float(np.expm1(actual_log))
            net_return = position * actual_simple - (round_trip_cost if position else 0.0)
            rows.append({
                "date": returns.index[i],
                "forecast": result["forecast"],
                "lower": result["lower"],
                "upper": result["upper"],
                "actual": actual_log,
                "action": action,
                "position": position,
                "adf_pvalue": result["stationarity"]["adf_pvalue"],
                "kpss_pvalue": result["stationarity"]["kpss_pvalue"],
                "ljung_box_pvalue": result["residual"]["ljung_box_pvalue"],
                "jarque_bera_pvalue": result["residual"]["jarque_bera_pvalue"],
                "annualized_volatility": result["annualized_volatility"],
                "net_return": net_return,
            })
        except Exception as exc:
            rows.append({
                "date": returns.index[i], "forecast": np.nan, "lower": np.nan,
                "upper": np.nan, "actual": float(returns.iloc[i]),
                "action": "SKIP", "position": 0, "adf_pvalue": np.nan,
                "kpss_pvalue": np.nan, "ljung_box_pvalue": np.nan,
                "jarque_bera_pvalue": np.nan, "annualized_volatility": np.nan,
                "net_return": 0.0, "error": str(exc)[:120],
            })
    result = pd.DataFrame(rows).set_index("date")
    if result.empty:
        raise RuntimeError("The Box-Jenkins walk-forward test produced no forecasts.")
    valid = result["forecast"].notna()
    errors = result.loc[valid, "forecast"] - result.loc[valid, "actual"]
    traded = result[result["position"] != 0]
    equity = (1 + result["net_return"]).cumprod()
    drawdown = equity / equity.cummax() - 1
    daily_std = result["net_return"].std(ddof=1)
    metrics = {
        "order": order,
        "differencing": order[1],
        "development_start": str(returns.index[0].date()),
        "development_end": str(returns.index[split - 1].date()),
        "test_start": str(result.index[0].date()),
        "test_end": str(result.index[-1].date()),
        "forecasts": int(valid.sum()),
        "mae": float(np.mean(np.abs(errors))) if len(errors) else np.nan,
        "rmse": float(np.sqrt(np.mean(errors ** 2))) if len(errors) else np.nan,
        "zero_forecast_mae": float(np.mean(np.abs(result.loc[valid, "actual"]))) if valid.any() else np.nan,
        "directional_accuracy": float(
            (np.sign(result.loc[valid, "forecast"]) == np.sign(result.loc[valid, "actual"])).mean()
        ) if valid.any() else np.nan,
        "traded_sessions": int(len(traded)),
        "win_rate": float((traded["net_return"] > 0).mean()) if len(traded) else np.nan,
        "average_net_trade_return": float(traded["net_return"].mean()) if len(traded) else np.nan,
        "total_return": float(equity.iloc[-1] - 1),
        "sharpe": float(result["net_return"].mean() / daily_std * np.sqrt(252)) if daily_std > 1e-12 else np.nan,
        "max_drawdown": float(drawdown.min()),
    }
    result["equity"] = equity
    result["drawdown"] = drawdown
    return {"daily": result, "metrics": metrics, "candidates": candidates, "order": order, "identification": identification}
